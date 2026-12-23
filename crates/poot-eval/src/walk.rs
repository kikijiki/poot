//! The one evaluator walk: bind, evaluate each equation in order, gate on the validation packet,
//! publish. One function, one environment (`Value`), admission decided only by an equation's own
//! operands and observers passed via [`EvalOptions`].

use poot_tensor::{DType, HostData, HostTensor};
use std::collections::HashMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::rc::Rc;
use std::sync::Arc;

use poot_graph_ir::TraceLimits;
use poot_graph_ir::decompose::{Decomposition, decompose};
use poot_graph_ir::{
    Atom, ComputedConst, Eqn, Graph, OpClass, OpKind, OperandPrecision, ScanAttrs, ScanOutput,
    TensorType, ValueId, ValueTable,
};

use crate::observer::{EvalObserver, Publication};
use crate::operand::{
    bf16_words, e4m3_tensor, env_tensor, env_value, host_tensor, i32_words, value_i32_words,
};
use crate::ops::elementwise::{I32Operand, LaneOperand, SelectLane};
use crate::{EvalError, Value, ops, resolve};

/// Options for one [`eval`] call. The builder methods take and return `self`, so no field is public.
#[derive(Default)]
pub struct EvalOptions<'a> {
    observer: Option<&'a mut dyn EvalObserver>,
    keep_environment: bool,
    /// The composite equation whose decomposition is being evaluated, if any: every charge made inside
    /// it is attributed to that equation, the one the caller's graph names.
    composite: Option<ValueId>,
    /// Set while one equation of a decomposition evaluates: the decomposition loop has already charged
    /// that equation's output, so an arm's own charge for it is not a second allocation.
    charged_by_composite: bool,
}

impl<'a> EvalOptions<'a> {
    /// Attach an observer that sees each allocation the walk charges.
    pub fn observer(mut self, observer: &'a mut dyn EvalObserver) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Keep the full per-value environment on [`Evaluation::environment`].
    pub fn keep_environment(mut self) -> Self {
        self.keep_environment = true;
        self
    }

    /// Report an allocation the walk makes to the observer. Inside a decomposition the composite's own
    /// intermediate loop reports each output, so an arm's report for it is not a second allocation.
    fn allocated(&mut self, eqn: ValueId, idx: usize, dtype: DType, bytes: usize) {
        if self.charged_by_composite {
            return;
        }
        let eqn = self.composite.unwrap_or(eqn);
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.allocation(idx, eqn, dtype, bytes);
        }
    }
}

/// The result of one [`eval`] call.
#[derive(Debug, Clone)]
pub struct Evaluation {
    /// The graph's output value.
    pub output: Value,
    /// State outputs in [`Graph::state`] order.
    pub state: Vec<Value>,
    /// The full per-value environment, present only when [`EvalOptions::keep_environment`] was set.
    pub environment: Option<ValueTable<Option<Value>>>,
}

/// Evaluate `g`. `inputs` must bind every graph input (consts and slots; a computed constant, such as
/// a folded `Iota`, materializes from its own definition and needs no entry).
///
/// Bind, preflight every input binding ([`preflight_bindings`]), evaluate each equation in
/// declaration order, gate the result against the graph's validation packet, publish. No separate
/// walk for I32, BF16 or E4M3FN: every equation's evaluation depends only on its own operands,
/// never on an unrelated value elsewhere in the graph. Card 555: there
/// is no separate per-equation admission preflight ahead of this loop any more - `infer` already
/// restricts every op's admitted dtype combination to exactly what the match in
/// [`evaluate_equation`] implements for it, so an unadmitted shape fails there, the first time (and
/// only time) that equation is evaluated, not in an earlier, now-vacuous pass.
pub fn eval(
    g: &Graph,
    inputs: &HashMap<ValueId, Value>,
    mut opts: EvalOptions<'_>,
) -> Result<Evaluation, EvalError> {
    preflight_bindings(g, inputs)?;

    let mut env: ValueTable<Option<Value>> = ValueTable::filled(g.values().len(), None);
    bind_inputs(g, inputs, &mut env)?;

    let mut decompositions = Decompositions::default();
    let releases = (!opts.keep_environment).then(|| releases_after_each_equation(g));
    for (idx, eqn) in g.eqns().iter().enumerate() {
        let value = evaluate_equation(g, eqn, &env, idx, &mut opts, &mut decompositions)?;
        let value = store_as_declared(value, g.aval(eqn.out).dtype)?;
        check_published(g, eqn, &value)?;
        if let Some(observer) = opts.observer.as_deref_mut() {
            observer.value(idx, eqn.out, &value);
        }
        env[eqn.out] = Some(value);
        for &dead in releases.iter().flat_map(|releases| &releases[idx]) {
            env[dead] = None;
        }
    }

    validate_environment(g, &env)?;

    let observer = &mut opts.observer;
    notify_published(observer, Publication::Output(g.result()));
    let output = publish_value(&env, g.result())?;
    let state = g
        .state()
        .map(|(state_in, state_out)| {
            notify_published(observer, Publication::State(state_out));
            let value = publish_value(&env, state_out)?;
            check_state_storage(g, state_in, state_out, &value)?;
            Ok(value)
        })
        .collect::<Result<Vec<_>, EvalError>>()?;
    let environment = opts.keep_environment.then(|| {
        notify_published(&mut opts.observer, Publication::Environment);
        env.clone()
    });

    Ok(Evaluation {
        output,
        state,
        environment,
    })
}

/// For each equation, the values nothing reads after it: those it read for the last time and its own result
/// when no later equation reads that. The walk drops them from the environment, so a graph that dequantizes
/// every weight in turn (the CPU oracle over a 27B checkpoint) holds one weight at a time, not all of them. A
/// liveness root (the result, a witness or export, the next value of a carried state) is never released.
pub(crate) fn releases_after_each_equation(g: &Graph) -> Vec<Vec<ValueId>> {
    let mut last_read: HashMap<ValueId, usize> = HashMap::new();
    for (idx, eqn) in g.eqns().iter().enumerate() {
        // A side output is evaluated from its region's operands (`side_output_definition`), so it reads them.
        let definition = side_output_definition(g, eqn);
        for operand in eqn
            .inputs
            .iter()
            .chain(definition.iter().flat_map(|definition| &definition.inputs))
        {
            if let Atom::Value(value) = operand {
                last_read.insert(*value, idx);
            }
        }
    }
    let roots: std::collections::HashSet<ValueId> = g.liveness_roots().collect();
    let mut releases = vec![Vec::new(); g.eqns().len()];
    for (idx, eqn) in g.eqns().iter().enumerate() {
        if !last_read.contains_key(&eqn.out) && !roots.contains(&eqn.out) {
            releases[idx].push(eqn.out);
        }
    }
    for (value, idx) in last_read {
        if !roots.contains(&value) {
            releases[idx].push(value);
        }
    }
    releases
}

/// The definition of a side output (POOT-1456, POOT-1756):
/// - for [`OpKind::FusedRow`], the region computing only that local over the region's own operands;
/// - for [`OpKind::SiblingContraction`] (`Separate`), sibling `index + 1` projected into its single-sibling
///   contraction or contraction epilogue over `[activation, W_{index+1}_sources.., extras_{index+1}..]`.
///
/// The oracle evaluates the definition via `evaluate_equation`. `None` for any other equation, and for a
/// projection the graph check would refuse.
fn side_output_definition(g: &Graph, eqn: &Eqn) -> Option<Eqn> {
    let OpKind::SideOutput { index, .. } = eqn.op else {
        return None;
    };
    let [Atom::Value(result)] = eqn.inputs.as_slice() else {
        return None;
    };
    let producer = g.eqns().iter().find(|candidate| candidate.out == *result)?;
    match &producer.op {
        OpKind::FusedRow(region) => {
            // The region computing only that local: its chain, with that local its one output.
            let definition = poot_graph_ir::RowRegion {
                output: *region.side_outputs.get(index)?,
                side_outputs: Vec::new(),
                ..region.clone()
            };
            Some(Eqn {
                op: OpKind::FusedRow(definition),
                inputs: producer.inputs.clone(),
                out: eqn.out,
                layer: eqn.layer,
            })
        }
        OpKind::SiblingContraction {
            kind,
            prologue,
            output: output @ poot_graph_ir::SiblingOutput::Separate { epilogues },
            precision,
        } => {
            let sibling = index.checked_add(1)?;
            let siblings = output.siblings();
            let pro_ops = poot_graph_ir::ContractionHead::prologue_operands(prologue.as_deref());
            let head_ops = kind.head_operands_with_prologue(siblings, prologue.as_deref());
            let weight_range =
                kind.sibling_weight_range_with_prologue(siblings, sibling, prologue.as_deref())?;
            let extra_range = output.separate_extra_range(head_ops, sibling)?;
            let mut inputs =
                Vec::with_capacity(pro_ops + 1 + weight_range.len() + extra_range.len());
            inputs.extend_from_slice(producer.inputs.get(..pro_ops)?);
            if let Some(ids_pos) = kind.ids_operand_with_prologue(siblings, prologue.as_deref()) {
                inputs.push(*producer.inputs.get(ids_pos)?);
            }
            inputs.extend_from_slice(producer.inputs.get(weight_range)?);
            inputs.extend_from_slice(producer.inputs.get(extra_range)?);
            let op = match (kind, epilogues.get(sibling)?.as_ref(), prologue) {
                (poot_graph_ir::SiblingKind::Dense { weight }, None, None) => {
                    OpKind::DenseContraction {
                        weight: *weight,
                        precision: *precision,
                    }
                }
                (poot_graph_ir::SiblingKind::Dense { weight }, None, Some(pro)) => {
                    OpKind::ContractionEpilogue {
                        head: poot_graph_ir::ContractionHead::Dense {
                            weight: *weight,
                            precision: *precision,
                        },
                        prologue: Some(pro.clone()),
                        region: poot_graph_ir::ContractionHead::identity_epilogue(),
                    }
                }
                (poot_graph_ir::SiblingKind::Dense { weight }, Some(region), pro) => {
                    OpKind::ContractionEpilogue {
                        head: poot_graph_ir::ContractionHead::Dense {
                            weight: *weight,
                            precision: *precision,
                        },
                        prologue: pro.clone(),
                        region: region.clone(),
                    }
                }
                (poot_graph_ir::SiblingKind::Packed { descriptors }, None, None) => {
                    OpKind::PackedContraction {
                        descriptor: *descriptors.get(sibling)?,
                        rows: poot_graph_ir::ContractionRows::Blocks(1),
                        precision: *precision,
                    }
                }
                (poot_graph_ir::SiblingKind::Packed { descriptors }, None, Some(pro)) => {
                    OpKind::ContractionEpilogue {
                        head: poot_graph_ir::ContractionHead::Packed {
                            descriptor: *descriptors.get(sibling)?,
                            rows: poot_graph_ir::ContractionRows::Blocks(1),
                            precision: *precision,
                        },
                        prologue: Some(pro.clone()),
                        region: poot_graph_ir::ContractionHead::identity_epilogue(),
                    }
                }
                (poot_graph_ir::SiblingKind::Packed { descriptors }, Some(region), pro) => {
                    OpKind::ContractionEpilogue {
                        head: poot_graph_ir::ContractionHead::Packed {
                            descriptor: *descriptors.get(sibling)?,
                            rows: poot_graph_ir::ContractionRows::Blocks(1),
                            precision: *precision,
                        },
                        prologue: pro.clone(),
                        region: region.clone(),
                    }
                }
                (
                    poot_graph_ir::SiblingKind::PackedIndexed {
                        descriptors,
                        experts,
                        rows,
                    },
                    None,
                    None,
                ) => OpKind::PackedContraction {
                    descriptor: *descriptors.get(sibling)?,
                    rows: poot_graph_ir::ContractionRows::Indexed {
                        experts: *experts,
                        rows: *rows,
                    },
                    precision: *precision,
                },
                (
                    poot_graph_ir::SiblingKind::PackedIndexed {
                        descriptors,
                        experts,
                        rows,
                    },
                    None,
                    Some(pro),
                ) => OpKind::ContractionEpilogue {
                    head: poot_graph_ir::ContractionHead::Packed {
                        descriptor: *descriptors.get(sibling)?,
                        rows: poot_graph_ir::ContractionRows::Indexed {
                            experts: *experts,
                            rows: *rows,
                        },
                        precision: *precision,
                    },
                    prologue: Some(pro.clone()),
                    region: poot_graph_ir::ContractionHead::identity_epilogue(),
                },
                (
                    poot_graph_ir::SiblingKind::PackedIndexed {
                        descriptors,
                        experts,
                        rows,
                    },
                    Some(region),
                    pro,
                ) => OpKind::ContractionEpilogue {
                    head: poot_graph_ir::ContractionHead::Packed {
                        descriptor: *descriptors.get(sibling)?,
                        rows: poot_graph_ir::ContractionRows::Indexed {
                            experts: *experts,
                            rows: *rows,
                        },
                        precision: *precision,
                    },
                    prologue: pro.clone(),
                    region: region.clone(),
                },
            };
            Some(Eqn {
                op,
                inputs,
                out: eqn.out,
                layer: eqn.layer,
            })
        }
        OpKind::StableRank(attrs) if index == 0 => {
            let k = attrs.top_k?;
            Some(Eqn {
                op: OpKind::ArgTopK { k },
                inputs: vec![Atom::Value(producer.out)],
                out: eqn.out,
                layer: eqn.layer,
            })
        }
        OpKind::Scan(attrs) if index == 0 && attrs.output == ScanOutput::SplitY => Some(Eqn {
            op: OpKind::Scan(ScanAttrs {
                output: ScanOutput::StateOnly,
                ..*attrs
            }),
            inputs: producer.inputs.clone(),
            out: eqn.out,
            layer: eqn.layer,
        }),
        _ => None,
    }
}

/// Tell the caller's observer, if any, what the walk is about to copy out.
fn notify_published(observer: &mut Option<&mut dyn EvalObserver>, publication: Publication) {
    if let Some(observer) = observer.as_deref_mut() {
        observer.published(publication);
    }
}

/// Copy one value out of the completed environment for publication: the one place every output and
/// state value leaves the walk, always after [`validate_environment`] has gated it.
fn publish_value(env: &ValueTable<Option<Value>>, value: ValueId) -> Result<Value, EvalError> {
    env.get(value)
        .and_then(Option::as_ref)
        .cloned()
        .ok_or(EvalError::UseBeforeDef(value))
}

/// The validation-packet gate (ADR-0090/ADR-0101): every declared validation root must be a complete
/// dense F32 tensor of its declared shape; an empty validation set is a no-op.
fn validate_environment(g: &Graph, env: &ValueTable<Option<Value>>) -> Result<(), EvalError> {
    let mut validations = g.witnesses().peekable();
    if validations.peek().is_none() {
        return Ok(());
    }
    let layout = poot_graph_ir::ValidationPacketLayout::for_graph(g);
    let mut bits = Vec::with_capacity(layout.lane_count);
    for validation in validations {
        let not_dense = || EvalError::ValidationValueNotHost {
            value: validation.value,
        };
        let tensor = match env.get(validation.value).and_then(Option::as_ref) {
            Some(Value::Host(tensor)) => tensor,
            _ => return Err(not_dense()),
        };
        let data = tensor.as_f32().ok_or_else(not_dense)?;
        let expected = &g.aval(validation.value).shape;
        if tensor.shape() != expected.as_slice() {
            return Err(EvalError::ValidationShape {
                value: validation.value,
                expected: expected.clone(),
                actual: tensor.shape().to_vec(),
            });
        }
        bits.extend(data.iter().map(|value| value.to_bits()));
    }
    layout
        .validate_f32_bits(&bits)
        .map_err(|error| match error {
            poot_graph_ir::ValidationPacketError::Failure(failure) => {
                EvalError::Validation(failure)
            }
            poot_graph_ir::ValidationPacketError::Length { expected, actual } => {
                EvalError::ValidationPacketLength { expected, actual }
            }
        })
}

fn check_state_storage(
    g: &Graph,
    state_in: ValueId,
    state_out: ValueId,
    value: &Value,
) -> Result<(), EvalError> {
    let expected = g.aval(state_in);
    let carrier_matches = match value {
        Value::Host(tensor) => tensor.dtype() == expected.dtype,
        Value::Packed(_) | Value::PackedStack(_) => false,
    };
    if !carrier_matches || value.shape().as_ref() != expected.shape.as_slice() {
        return Err(EvalError::Input {
            value: state_out,
            expected: expected.clone(),
            got: value.carrier_name(),
        });
    }
    Ok(())
}

/// Store a `Value::Host` F32 result as the equation's declared dtype: every dense op computes in f32,
/// so a BF16/F16-declared result is narrowed once, here, as the GPU kernels do on store. Any other
/// value passes through unchanged.
fn store_as_declared(value: Value, declared: DType) -> Result<Value, EvalError> {
    match value {
        Value::Host(tensor) => Ok(Value::Host(ops::cast::store_as(tensor, declared)?)),
        other => Ok(other),
    }
}

/// A coarse published-value check against the equation's declared `out` aval: shape, and a dtype
/// consistent with the carrier. A host tensor must be of the declared dtype (its payload then holds
/// the declared element count by construction); `debug_assert`s the stronger claim, since a release
/// build should fail closed on a typed error rather than publish a mismatched carrier, but never
/// panic on a build the caller ships.
fn check_published(g: &Graph, eqn: &Eqn, value: &Value) -> Result<(), EvalError> {
    let expected = g.aval(eqn.out);
    let shape_ok = value.shape().as_ref() == expected.shape.as_slice();
    let class_ok = match value {
        Value::Host(tensor) => tensor.dtype() == expected.dtype,
        Value::Packed(_) | Value::PackedStack(_) => false,
    };
    debug_assert!(
        shape_ok && class_ok,
        "eqn {} ({}) published {:?} for declared {expected}",
        eqn.out,
        resolve::op_label(&eqn.op),
        value.shape()
    );
    if shape_ok && class_ok {
        Ok(())
    } else {
        Err(EvalError::Unsupported {
            eqn: eqn.out,
            op: resolve::op_label(&eqn.op),
            detail: format!("published a carrier inconsistent with declared {expected}"),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Bind
// ---------------------------------------------------------------------------------------------

/// Fail-closed checks every bound input must pass before any equation runs: a host tensor must be of
/// exactly the declared dtype and shape (a payload cannot disagree with its dtype, so no narrowing or
/// widening happens at bind), and a packed component binds only an I8-declared input.
fn preflight_bindings(g: &Graph, inputs: &HashMap<ValueId, Value>) -> Result<(), EvalError> {
    for &id in g.inputs() {
        let aval = g.aval(id);
        if let poot_graph_ir::Storage::Computed(_) = g.meta(id).storage {
            continue;
        }
        let value = inputs.get(&id).ok_or(EvalError::MissingInput(id))?;
        if value.shape().as_ref() != aval.shape.as_slice() {
            return Err(EvalError::Input {
                value: id,
                expected: aval.clone(),
                got: value.carrier_name(),
            });
        }
        match (aval.dtype, value) {
            (dtype, Value::Host(tensor)) if tensor.dtype() == dtype => {}
            (_, Value::Host(_)) => {
                return Err(EvalError::Input {
                    value: id,
                    expected: aval.clone(),
                    got: "Value::Host of a different dtype",
                });
            }
            (DType::I8, Value::Packed(_) | Value::PackedStack(_)) => {}
            (_, other) => {
                return Err(EvalError::Input {
                    value: id,
                    expected: aval.clone(),
                    got: other.carrier_name(),
                });
            }
        }
        if let Some(range) = g.meta(id).range() {
            check_declared_range(id, value, range)?;
        }
    }
    Ok(())
}

/// A slot's declared range is a fact its consumers use ([`poot_graph_ir::value_ranges`]), so the bound
/// words are checked against it before any equation runs, the bind check a device executor makes
/// (POOT-726).
fn check_declared_range(
    id: ValueId,
    value: &Value,
    range: poot_graph_ir::IndexRange,
) -> Result<(), EvalError> {
    let words = match value {
        Value::Host(tensor) => crate::operand::host_i32_words(tensor, id)?,
        other => {
            return Err(EvalError::Input {
                value: id,
                expected: TensorType::new(Vec::new(), DType::I32),
                got: other.carrier_name(),
            });
        }
    };
    match words.iter().position(|&word| !range.contains(word)) {
        Some(index) => Err(crate::SlotRangeFault {
            value: id,
            index,
            word: words[index],
            range,
        }
        .into()),
        None => Ok(()),
    }
}

/// Bind every graph input into `env`, exactly as bound: [`preflight_bindings`] has already checked
/// each host tensor's dtype and shape against the graph's declaration.
fn bind_inputs(
    g: &Graph,
    inputs: &HashMap<ValueId, Value>,
    env: &mut ValueTable<Option<Value>>,
) -> Result<(), EvalError> {
    for &id in g.inputs() {
        if let poot_graph_ir::Storage::Computed(computed) = g.meta(id).storage {
            env[id] = Some(Value::Host(computed.tensor()?));
            continue;
        }
        env[id] = Some(inputs.get(&id).ok_or(EvalError::MissingInput(id))?.clone());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Evaluate: one equation
// ---------------------------------------------------------------------------------------------

fn touches_e4m3(g: &Graph, eqn: &Eqn) -> bool {
    g.aval(eqn.out).dtype == DType::E4M3FN
        || eqn.inputs.iter().any(|operand| match operand {
            Atom::Value(id) => g.aval(*id).dtype == DType::E4M3FN,
            Atom::Lit(_) => false,
        })
}

fn evaluate_equation(
    g: &Graph,
    eqn: &Eqn,
    env: &ValueTable<Option<Value>>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
    decompositions: &mut Decompositions,
) -> Result<Value, EvalError> {
    if eqn.op.class() == OpClass::Composite {
        return evaluate_composite(g, eqn, env, idx, opts, decompositions);
    }
    if let OpKind::SideOutput { .. } = eqn.op {
        let definition = side_output_definition(g, eqn).ok_or_else(|| EvalError::Unsupported {
            eqn: eqn.out,
            op: resolve::op_label(&eqn.op),
            detail:
                "the operand is not the result of a multi-output producer with this side output"
                    .into(),
        })?;
        return evaluate_equation(g, &definition, env, idx, opts, decompositions);
    }
    match eqn.op {
        OpKind::QuantizeActivationQ8_1 => {
            let x_id = match eqn.inputs[0] {
                Atom::Value(id) => id,
                Atom::Lit(_) => unreachable!("infer admits value operands only"),
            };
            let x = env_tensor(env, x_id, g.aval(x_id).dtype)?;
            let out_elems = ops::element_count(&g.aval(eqn.out).shape)?;
            opts.allocated(eqn.out, idx, DType::I32, out_elems.saturating_mul(4));
            Ok(Value::Host(ops::evaluate_quantize_activation_q8_1(&x)?))
        }
        OpKind::PackedDequant { descriptor } => {
            let owner = ops::packed_components(g, eqn, env, descriptor)?;
            let [out, k] = descriptor.shape();
            opts.allocated(eqn.out, idx, DType::F32, out * k * 4);
            Ok(Value::Host(ops::evaluate_packed_dequant(
                owner, descriptor,
            )?))
        }
        OpKind::PackedContraction {
            descriptor,
            rows: poot_graph_ir::ContractionRows::Blocks(blocks),
            precision: OperandPrecision::QuantizedActivation(poot_graph_ir::ActivationQuant::Q8_1),
        } => {
            let x_id = match eqn.inputs[0] {
                Atom::Value(id) => id,
                Atom::Lit(_) => unreachable!("infer admits value operands only"),
            };
            let x = env_tensor(env, x_id, DType::I32)?;
            let owner = ops::packed_components(g, eqn, env, descriptor)?;
            let out_shape = g.aval(eqn.out).shape.clone();
            let outputs = ops::element_count(&out_shape)?;
            opts.allocated(eqn.out, idx, DType::F32, outputs.saturating_mul(4));
            Ok(Value::Host(ops::evaluate_packed_blocks_q8_1(
                &x, owner, blocks, &out_shape,
            )?))
        }
        OpKind::PackedContraction {
            descriptor,
            rows: poot_graph_ir::ContractionRows::Indexed { experts, rows },
            precision,
        } => {
            let [x, ids] = [&eqn.inputs[0], &eqn.inputs[1]].map(|operand| match operand {
                Atom::Value(id) => *id,
                Atom::Lit(_) => unreachable!("infer admits value operands only"),
            });
            let (x, ids) = (
                env_tensor(env, x, g.aval(x).dtype)?,
                env_tensor(env, ids, DType::I32)?,
            );
            let stack = ops::packed_stack_components(g, eqn, env, descriptor, experts)?;
            let [out, k] = descriptor.shape();
            let out_shape = g.aval(eqn.out).shape.clone();
            let outputs: usize = out_shape.iter().product();
            opts.allocated(eqn.out, idx, DType::F32, outputs * 4);
            if matches!(
                precision,
                OperandPrecision::QuantizedActivation(poot_graph_ir::ActivationQuant::Q8_1)
            ) {
                return Ok(Value::Host(ops::evaluate_packed_indexed_q8_1(
                    &x,
                    (&ids, rows),
                    stack,
                    &out_shape,
                    eqn.out,
                )?));
            }
            Ok(Value::Host(ops::evaluate_packed_indexed(
                &x,
                (&ids, rows),
                stack,
                &out_shape,
                eqn.out,
                precision,
                // One decoded `[out, K]` expert at a time: charged per expert actually read.
                || opts.allocated(eqn.out, idx, DType::F32, out * k * 4),
            )?))
        }
        OpKind::PackedRowGather { descriptor } => {
            let ids = ops::packed_row_ids(eqn, env)?;
            let owner = ops::packed_components(g, eqn, env, descriptor)?;
            let elements: usize = g.aval(eqn.out).shape.iter().product();
            opts.allocated(eqn.out, idx, DType::F32, elements * 4);
            Ok(Value::Host(ops::evaluate_packed_row_gather(
                ids, owner, descriptor,
            )?))
        }
        OpKind::Cast { to } => evaluate_cast(g, eqn, to, env, idx, opts),
        OpKind::Gather { axis } => evaluate_gather(g, eqn, axis, env),
        OpKind::MatMul { precision, .. } if reads_bf16_weight(g, eqn) => {
            evaluate_bf16_weight_matmul(g, eqn, precision, env, idx, opts)
        }
        _ => {
            if touches_e4m3(g, eqn) {
                return evaluate_e4m3(g, eqn, env);
            }
            evaluate_dense(g, eqn, env)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Composite: evaluated through its decomposition (ADR-0101 tier 1, Card 556)
// ---------------------------------------------------------------------------------------------

/// What the decomposition of one composite equation may construct. The largest a real graph needs is a
/// scan unrolled over its chunks (a few thousand equations for a 4096-token prefill); these caps are far
/// above that and far below what exhausts a host. `max_tokens` is the bound a model trace applies to its
/// step and means nothing to a decomposition, which has no steps.
const DECOMPOSITION_LIMITS: TraceLimits = TraceLimits {
    max_tokens: NonZeroUsize::MIN,
    max_values: NonZeroUsize::new(1 << 20).unwrap(),
    max_eqns: NonZeroUsize::new(1 << 20).unwrap(),
    max_literal_bytes: NonZeroU64::new(1 << 26).unwrap(),
    max_owned_bytes: NonZeroU64::new(1 << 30).unwrap(),
};

/// The decompositions one [`eval`] call has built, by operand types and then op: a qwen2 decode graph
/// holds hundreds of `Fused` equations, most of them one of a few regions over the same types, so each
/// distinct (op, operand types) is decomposed once per call.
#[derive(Default)]
struct Decompositions {
    by_operand_types: HashMap<Vec<TensorType>, Vec<(OpKind, Rc<Decomposition>)>>,
}

impl Decompositions {
    /// The decomposition of `op` over `operands`: `Ok(None)` when the operation has none.
    fn get(
        &mut self,
        op: &OpKind,
        operands: Vec<TensorType>,
    ) -> Result<Option<Rc<Decomposition>>, poot_graph_ir::BuilderError> {
        if let Some(built) = self.by_operand_types.get(&operands)
            && let Some((_, decomposition)) = built.iter().find(|(built_op, _)| built_op == op)
        {
            return Ok(Some(Rc::clone(decomposition)));
        }
        let Some(decomposition) = decompose(op, &operands, DECOMPOSITION_LIMITS)? else {
            return Ok(None);
        };
        let decomposition = Rc::new(decomposition);
        self.by_operand_types
            .entry(operands)
            .or_default()
            .push((op.clone(), Rc::clone(&decomposition)));
        Ok(Some(decomposition))
    }
}

/// Evaluate a composite equation from its decomposition with this same walk: bind the equation's
/// operand values (as they are, so each primitive reads exactly what the replaced chain read) to the
/// decomposition's operand placeholders, evaluate every primitive equation in order, and return the
/// decomposition's output. Each intermediate is reported to the observer, attributed to the composite
/// equation; the observer sees only the composite's own value, which the caller publishes. An error a
/// primitive raises is attributed to the composite equation too ([`attributed_to`]).
fn evaluate_composite(
    g: &Graph,
    eqn: &Eqn,
    env: &ValueTable<Option<Value>>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
    decompositions: &mut Decompositions,
) -> Result<Value, EvalError> {
    let operand_types: Vec<TensorType> = eqn
        .inputs
        .iter()
        .map(|operand| match operand {
            Atom::Value(id) => g.aval(*id).clone(),
            Atom::Lit(scalar) => scalar.ty(),
        })
        .collect();
    let bound = eqn
        .inputs
        .iter()
        .map(|operand| {
            Ok(match operand {
                Atom::Value(id) => env_value(env, *id)?.clone(),
                Atom::Lit(poot_graph_ir::Scalar::F32(v)) => Value::Host(HostTensor::scalar(*v)),
                Atom::Lit(poot_graph_ir::Scalar::I32(v)) => {
                    Value::Host(HostTensor::i32(Vec::new(), vec![*v]))
                }
            })
        })
        .collect::<Result<Vec<_>, EvalError>>()?;
    let outermost = opts.composite.is_none();
    if outermost {
        opts.composite = Some(eqn.out);
    }
    let oversized_block_top_k = match &eqn.op {
        OpKind::BlockTopK(attrs) => attrs
            .layout(&operand_types)
            .ok()
            .filter(|layout| block_top_k_pairs(layout) > MAX_BLOCK_TOP_K_PAIRS),
        _ => None,
    };
    let result = match &eqn.op {
        OpKind::Scan(attrs) => {
            evaluate_scan(attrs, eqn, &operand_types, bound, idx, opts, decompositions)
        }
        OpKind::BlockTopK(_) if oversized_block_top_k.is_some() => Err(EvalError::Unsupported {
            eqn: eqn.out,
            op: resolve::op_label(&eqn.op),
            detail: oversized_block_top_k.map_or_else(String::new, |layout| {
                format!(
                    "the oracle's definition ranks every pair of blocks (quadratic); {} query rows of {} blocks exceed its {MAX_BLOCK_TOP_K_PAIRS}-pair bound",
                    layout.rows * layout.tokens,
                    layout.blocks,
                )
            }),
        }),
        OpKind::SelectedAttention(attrs)
            if attrs.layout(&operand_types).is_ok_and(|layout| {
                selected_block_pairs(attrs, &layout) > MAX_SELECTED_BLOCK_PAIRS
            }) =>
        {
            Err(EvalError::Unsupported {
                eqn: eqn.out,
                op: resolve::op_label(&eqn.op),
                detail: format!(
                    "the oracle's definition compares every selected block id with every block for every query; this selection exceeds its {MAX_SELECTED_BLOCK_PAIRS}-comparison bound"
                ),
            })
        }
        op => decompositions
            .get(op, operand_types)
            .map_err(|source| EvalError::Decomposition {
                eqn: eqn.out,
                op: resolve::op_label(op),
                source: Box::new(source),
            })
            .and_then(|decomposition| {
                decomposition.ok_or_else(|| EvalError::Unsupported {
                    eqn: eqn.out,
                    op: resolve::op_label(op),
                    detail: "the composite has no decomposition for its operand types".into(),
                })
            })
            .and_then(|decomposition| {
                run_decomposition(&decomposition, bound, idx, opts, decompositions)
            }),
    };
    if outermost {
        opts.composite = None;
    }
    result.map_err(|error| attributed_to(eqn, error))
}

/// The most block pairs a `BlockTopK` decomposition may rank at once: its definition compares every block
/// with every other for every query, so its tensors grow with the square of the block count. A graph past
/// the bound is refused rather than allocated (8192 blocks of one query is 2^26 pairs).
const MAX_BLOCK_TOP_K_PAIRS: usize = 1 << 27;

/// The most `(selected id, block)` comparisons a `SelectedAttention` decomposition may make at once: its mask is
/// built from an indicator of every query's `K` ids against every block.
const MAX_SELECTED_BLOCK_PAIRS: usize = 1 << 27;

/// The comparisons the mask of a selected attention makes: `batch * lq * k * blocks`, saturating.
fn selected_block_pairs(
    attrs: &poot_graph_ir::SelectedAttentionAttrs,
    layout: &poot_graph_ir::SelectedAttentionLayout,
) -> usize {
    (layout.batch * layout.lq)
        .saturating_mul(attrs.k)
        .saturating_mul(layout.lk.div_ceil(attrs.ratio))
}

/// The pairs a block top-k ranks: `queries * blocks^2`, saturating.
fn block_top_k_pairs(layout: &poot_graph_ir::BlockTopKLayout) -> usize {
    (layout.rows * layout.tokens).saturating_mul(layout.blocks.saturating_mul(layout.blocks))
}

/// Evaluate `decomposition` over `bound`, the values of its operand placeholders in operand order: every
/// primitive equation in order, each intermediate reported to the observer, the decomposition's output
/// returned.
fn run_decomposition(
    decomposition: &Decomposition,
    bound: Vec<Value>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
    decompositions: &mut Decompositions,
) -> Result<Value, EvalError> {
    let inner = &decomposition.graph;
    let mut inner_env: ValueTable<Option<Value>> = ValueTable::filled(inner.values().len(), None);
    for (&placeholder, value) in decomposition.operands.iter().zip(bound) {
        inner_env[placeholder] = Some(value);
    }
    for inner_eqn in inner.eqns() {
        let declared = inner.aval(inner_eqn.out);
        // Every dense equation computes into a 4-byte-per-element F32 or I32 buffer before the
        // declared-dtype store.
        let elements = ops::element_count(&declared.shape)?;
        opts.allocated(
            inner_eqn.out,
            idx,
            declared.dtype,
            elements.saturating_mul(4),
        );
        opts.charged_by_composite = true;
        let value = evaluate_equation(inner, inner_eqn, &inner_env, idx, opts, decompositions);
        opts.charged_by_composite = false;
        let value = value?;
        let value = store_as_declared(value, declared.dtype)?;
        check_published(inner, inner_eqn, &value)?;
        inner_env[inner_eqn.out] = Some(value);
    }
    inner_env[inner.result()]
        .take()
        .ok_or(EvalError::UseBeforeDef(inner.result()))
}

/// Evaluate a `Scan` one chunk at a time with the state carried between chunks: each window of
/// `attrs.chunk` positions (the last one shorter) is the same scan over that window, seeded with the
/// previous window's `s_out`, through its own decomposition. The oracle holds one chunk body at a
/// time, so it has no sequence-length ceiling and the working set does not grow with the sequence; the
/// packed result is `y` windows followed by the final state, the layout the full scan declares.
fn evaluate_scan(
    attrs: &ScanAttrs,
    eqn: &Eqn,
    types: &[TensorType],
    operands: Vec<Value>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
    decompositions: &mut Decompositions,
) -> Result<Value, EvalError> {
    let layout = attrs
        .layout(types)
        .map_err(|error| EvalError::Unsupported {
            eqn: eqn.out,
            op: "scan",
            detail: error.to_string(),
        })?;
    let packed_op = OpKind::Scan(ScanAttrs {
        output: ScanOutput::Packed,
        ..*attrs
    });
    let sequence = attrs.family.sequence_operands();
    let state_at = attrs.family.operands() - 1;
    let mut state = operands[state_at].clone();
    let mut parts = Vec::with_capacity(layout.len.div_ceil(attrs.chunk) + 1);
    for start in (0..layout.len).step_by(attrs.chunk) {
        let end = (start + attrs.chunk).min(layout.len);
        let mut window_types = types.to_vec();
        let mut window = Vec::with_capacity(operands.len());
        for (position, value) in operands.iter().enumerate() {
            window.push(if sequence.contains(&position) {
                window_types[position].shape[2] = end - start;
                value.slice(2, start, end)?
            } else if position == state_at {
                state.clone()
            } else {
                value.clone()
            });
        }
        let decomposition = decompositions
            .get(&packed_op, window_types)
            .map_err(|source| EvalError::Decomposition {
                eqn: eqn.out,
                op: "scan",
                source: Box::new(source),
            })?
            .ok_or_else(|| EvalError::Unsupported {
                eqn: eqn.out,
                op: "scan",
                detail: "the scan has no decomposition for its chunk window".into(),
            })?;
        let packed = run_decomposition(&decomposition, window, idx, opts, decompositions)?;
        let len = end - start;
        if attrs.output != ScanOutput::StateOnly {
            parts.push(packed.slice(2, 0, len)?);
        }
        state = packed.slice(2, len, len + layout.state_rows)?;
    }
    match attrs.output {
        ScanOutput::Packed => {
            parts.push(state);
            Value::concat(&parts.iter().collect::<Vec<_>>(), 2)
        }
        ScanOutput::SplitY => Value::concat(&parts.iter().collect::<Vec<_>>(), 2),
        ScanOutput::StateOnly => Ok(state),
    }
}

/// `error`, raised inside `composite`'s decomposition, with every equation or value id it carries
/// replaced by the composite equation's: an id from the decomposition's own graph names nothing in the
/// caller's graph. An `Unsupported` keeps the primitive's label in its detail. The remaining variants
/// carry no id a decomposition can raise (decompositions hold no `Cast` the cast authority judges,
/// no packed, BF16-table or E4M3 equation, no validation output).
fn attributed_to(composite: &Eqn, error: EvalError) -> EvalError {
    let eqn = composite.out;
    match error {
        EvalError::Unsupported { op, detail, .. } => EvalError::Unsupported {
            eqn,
            op: resolve::op_label(&composite.op),
            detail: format!("{op} in its decomposition: {detail}"),
        },
        EvalError::Cast(mut fault) => {
            fault.eqn = eqn;
            EvalError::Cast(fault)
        }
        EvalError::Index(mut fault) => {
            fault.eqn = eqn;
            EvalError::Index(fault)
        }
        EvalError::UseBeforeDef(_) => EvalError::UseBeforeDef(eqn),
        EvalError::Input { expected, got, .. } => EvalError::Input {
            value: eqn,
            expected,
            got,
        },
        other => other,
    }
}

// ---------------------------------------------------------------------------------------------
// Cast (X3, X9)
// ---------------------------------------------------------------------------------------------

fn evaluate_cast(
    g: &Graph,
    eqn: &Eqn,
    to: DType,
    env: &ValueTable<Option<Value>>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
) -> Result<Value, EvalError> {
    let input_id = match eqn.inputs.first() {
        Some(Atom::Value(id)) => *id,
        _ => {
            return Err(EvalError::Unsupported {
                eqn: eqn.out,
                op: "cast",
                detail: format!("cast to {to} has a malformed operand"),
            });
        }
    };
    let from = g.aval(input_id).dtype;
    let out_shape = &g.aval(eqn.out).shape;
    // The exact-integer range check every I32/I8 -> float cast shares (X3).
    let check_exact_range = |words: &[i32]| -> Result<(), EvalError> {
        for (index, &value) in words.iter().enumerate() {
            if !(-ops::cast::F32_EXACT_I32_MAX..=ops::cast::F32_EXACT_I32_MAX).contains(&value) {
                return Err(crate::CastFault {
                    eqn: eqn.out,
                    from,
                    to,
                    index,
                    value: crate::CastOperand::I32(value),
                }
                .into());
            }
        }
        Ok(())
    };
    match (from, to) {
        (DType::F32, DType::E4M3FN) | (DType::E4M3FN, DType::F32) => {
            ops::cast::cast_value(from, to, env_value(env, input_id)?.clone())
        }
        // A half-width operand widens exactly, through the carrier's one widening.
        (DType::BF16 | DType::F16, DType::F32) => {
            let tensor = host_tensor(eqn, 0, env)?;
            opts.allocated(eqn.out, idx, DType::F32, tensor.numel() * 4);
            Ok(Value::Host(HostTensor::f32_arc(
                out_shape.clone(),
                tensor.to_f32_arc()?,
            )))
        }
        (DType::I32, DType::F32) => {
            let (words, _) = i32_words(eqn, 0, env)?;
            check_exact_range(&words)?;
            opts.allocated(eqn.out, idx, DType::F32, words.len() * 4);
            let data = crate::operand::initialized_arc_slice(words.len(), |i| words[i] as f32);
            Ok(Value::Host(HostTensor::f32_arc(out_shape.clone(), data)))
        }
        (DType::F32, DType::I32) => {
            let tensor = host_tensor(eqn, 0, env)?;
            let view = tensor.to_f32()?;
            // `i32::MAX as f32` rounds up to 2^31, so the representable range is the half-open
            // `[-2^31, 2^31)`: 2^31 itself would saturate silently.
            const I32_RANGE: std::ops::Range<f32> = -2147483648.0..2147483648.0;
            for (index, &value) in view.iter().enumerate() {
                if !I32_RANGE.contains(&value) || value.fract() != 0.0 {
                    return Err(crate::CastFault {
                        eqn: eqn.out,
                        from,
                        to,
                        index,
                        value: crate::CastOperand::F32(value),
                    }
                    .into());
                }
            }
            let words: Vec<i32> = view.iter().map(|&v| v as i32).collect();
            Ok(Value::Host(HostTensor::i32(out_shape.clone(), words)))
        }
        (DType::I32, DType::I8) => {
            let (words, _) = i32_words(eqn, 0, env)?;
            for (index, &value) in words.iter().enumerate() {
                if !(-128..=127).contains(&value) {
                    return Err(crate::CastFault {
                        eqn: eqn.out,
                        from,
                        to,
                        index,
                        value: crate::CastOperand::I32(value),
                    }
                    .into());
                }
            }
            let bytes: Vec<u8> = words.iter().map(|&word| word as i8 as u8).collect();
            Ok(Value::Host(HostTensor::new(
                DType::I8,
                out_shape.clone(),
                HostData::Bytes(bytes.into()),
            )?))
        }
        (from, to) if from == to => Ok(env_value(env, input_id)?.clone()),
        (DType::F32, DType::BF16 | DType::F16)
        | (DType::BF16, DType::F16)
        | (DType::F16, DType::BF16) => {
            let tensor = host_tensor(eqn, 0, env)?;
            Ok(Value::Host(ops::cast::cast_float(tensor, to)?))
        }
        // I8 -> F32 is an exact widen (I8's range never approaches F32's 2^24 exact-integer bound), and
        // I8 -> I32 is the same words, relabeled.
        (DType::I8, DType::F32) => {
            let (words, _) = i32_words(eqn, 0, env)?;
            let data = crate::operand::initialized_arc_slice(words.len(), |i| words[i] as f32);
            Ok(Value::Host(HostTensor::f32_arc(out_shape.clone(), data)))
        }
        (DType::I8, DType::I32) => {
            let (words, _) = i32_words(eqn, 0, env)?;
            Ok(Value::Host(HostTensor::i32(
                out_shape.clone(),
                words.into_owned(),
            )))
        }
        // I32/I8 -> BF16/F16: via F32 (deval 4), composed from the two single steps already defined:
        // X3's I32->F32 exact-integer range fault, then the half-width narrowing. I8 never approaches
        // the 2^24 bound, so the fault never fires for it.
        (DType::I32 | DType::I8, DType::BF16 | DType::F16) => {
            let (words, _) = i32_words(eqn, 0, env)?;
            check_exact_range(&words)?;
            let values: Vec<f32> = words.iter().map(|&word| word as f32).collect();
            Ok(Value::Host(ops::cast::narrow_f32(
                out_shape.clone(),
                &values,
                to,
            )?))
        }
        // BF16/F16 <-> E4M3FN: via F32 (deval 4), composed from the float-precision widen/narrow above
        // and the E4M3 codec (`poot_tensor::float::{f32_to_e4m3fn, e4m3fn_to_f32}`) `cast_value`
        // already uses for the direct F32 <-> E4M3FN pair.
        (DType::BF16 | DType::F16, DType::E4M3FN) => {
            let tensor = host_tensor(eqn, 0, env)?;
            let bytes: Vec<u8> = tensor
                .to_f32()?
                .iter()
                .map(|&v| poot_tensor::float::f32_to_e4m3fn(v))
                .collect();
            Ok(Value::Host(crate::fp8::e4m3fn_tensor(
                out_shape.clone(),
                bytes,
            )?))
        }
        (DType::E4M3FN, DType::BF16 | DType::F16) => {
            let table = e4m3_tensor(eqn, 0, env)?;
            let values = table.to_f32()?;
            Ok(Value::Host(ops::cast::narrow_f32(
                out_shape.clone(),
                &values,
                to,
            )?))
        }
        (from, to) => Err(EvalError::Unsupported {
            eqn: eqn.out,
            op: "cast",
            detail: format!("cast {from} -> {to} is not wired"),
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Gather: an I32 index over a host table of any dtype, read in the table's own storage class
// ---------------------------------------------------------------------------------------------

fn evaluate_gather(
    g: &Graph,
    eqn: &Eqn,
    axis: usize,
    env: &ValueTable<Option<Value>>,
) -> Result<Value, EvalError> {
    let (data_id, index_id) = match eqn.inputs.as_slice() {
        [Atom::Value(data), Atom::Value(index)] => (*data, *index),
        _ => {
            return Err(EvalError::Unsupported {
                eqn: eqn.out,
                op: "gather",
                detail: "malformed Gather operands".into(),
            });
        }
    };
    let index_shape = g.aval(index_id).shape.clone();
    // Read the index lazily, straight from its I32 words - no intermediate `Vec<IndexValue>` the size of
    // `index` (card 554c allocation bound).
    let (index_words, _) = value_i32_words(index_id, env)?;
    let index_len = index_words.len();
    let index_at_pos = |p: usize| ops::index_rule::IndexValue::I32(index_words[p]);
    match env_value(env, data_id)? {
        Value::Host(table) => Ok(Value::Host(ops::gather::gather_host(
            table,
            index_at_pos,
            index_len,
            &index_shape,
            axis,
            eqn.out,
        )?)),
        Value::Packed(_) | Value::PackedStack(_) => {
            Err(EvalError::Packed(crate::PackedEvalError::WrongConsumer {
                operation: "Gather",
            }))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The mixed-dtype linear: `MatMul(F32 activation, BF16 weight) -> F32`
// ---------------------------------------------------------------------------------------------

fn reads_bf16_weight(g: &Graph, eqn: &Eqn) -> bool {
    let dtype = |position: usize| match eqn.inputs.get(position) {
        Some(Atom::Value(value)) => Some(g.aval(*value).dtype),
        _ => None,
    };
    (dtype(0), dtype(1)) == (Some(DType::F32), Some(DType::BF16))
}

/// The weight is read word by word, so a checkpoint-sized head is never widened ahead of the contraction.
fn evaluate_bf16_weight_matmul(
    g: &Graph,
    eqn: &Eqn,
    precision: OperandPrecision,
    env: &ValueTable<Option<Value>>,
    idx: usize,
    opts: &mut EvalOptions<'_>,
) -> Result<Value, EvalError> {
    let out_shape = &g.aval(eqn.out).shape;
    let activation = host_tensor(eqn, 0, env)?;
    let activation_values = activation.to_f32()?;
    let elements: usize = out_shape.iter().product();
    opts.allocated(eqn.out, idx, DType::F32, elements * 4);
    let mut data = crate::operand::initialized_arc_slice(elements, |_| 0.0f32);
    let (weight, weight_shape) = bf16_words(eqn, 1, env)?;
    let value = |flat: usize| poot_tensor::float::bf16_to_f32(weight.word(flat));
    let out = Arc::get_mut(&mut data).expect("a fresh allocation is uniquely owned");
    if precision.is_exact() {
        ops::contraction::matmul_accumulate(
            activation.shape(),
            &|flat| activation_values[flat],
            weight_shape,
            &value,
            out_shape,
            out,
        );
    } else {
        // A narrowed read rounds every element, so the weight is read once, in full.
        let weight_values: Vec<f32> = (0..weight.len()).map(value).collect();
        ops::contraction::matmul_narrowed(
            (activation.shape(), &activation_values, activation.dtype()),
            (weight_shape, &weight_values, DType::BF16),
            out_shape,
            out,
            precision,
        );
    }
    Ok(Value::Host(HostTensor::f32_arc(out_shape.clone(), data)))
}

// ---------------------------------------------------------------------------------------------
// E4M3FN (storage-only; Cast is handled in `evaluate_cast`)
// ---------------------------------------------------------------------------------------------

fn evaluate_e4m3(
    g: &Graph,
    eqn: &Eqn,
    env: &ValueTable<Option<Value>>,
) -> Result<Value, EvalError> {
    match &eqn.op {
        OpKind::Reshape { shape } => {
            crate::operand::value_operand(eqn, 0, env)?.reshape(shape.clone())
        }
        OpKind::Transpose { perm } => crate::operand::value_operand(eqn, 0, env)?.transpose(perm),
        OpKind::Slice { axis, start, end } => {
            crate::operand::value_operand(eqn, 0, env)?.slice(*axis, *start, *end)
        }
        OpKind::Broadcast { shape } => {
            crate::operand::value_operand(eqn, 0, env)?.broadcast(shape.clone())
        }
        OpKind::Concat { axis } => {
            let values = eqn
                .inputs
                .iter()
                .filter_map(|input| match input {
                    Atom::Value(id) => Some(*id),
                    Atom::Lit(_) => None,
                })
                .map(|id| env_value(env, id))
                .collect::<Result<Vec<_>, _>>()?;
            Value::concat(&values, *axis)
        }
        OpKind::DynamicUpdateSlice { axis } => {
            let (operand_id, update_id, index) = match eqn.inputs.as_slice() {
                [
                    Atom::Value(operand),
                    Atom::Value(update),
                    Atom::Lit(poot_graph_ir::Scalar::I32(index)),
                ] if *index >= 0 => (*operand, *update, *index as usize),
                [
                    Atom::Value(operand),
                    Atom::Value(update),
                    Atom::Value(index_id),
                ] => {
                    let (words, _) = value_i32_words(*index_id, env)?;
                    let Some(&runtime_index) = words.first() else {
                        return Err(EvalError::Unsupported {
                            eqn: eqn.out,
                            op: "dynamic_update_slice",
                            detail: "the runtime index needs an I32 word, checked before execution"
                                .into(),
                        });
                    };
                    let index = crate::fp8::validate_dynamic_update_runtime_index(
                        &g.aval(*operand).shape,
                        &g.aval(*update).shape,
                        *axis,
                        runtime_index,
                        eqn.out,
                    )?;
                    (*operand, *update, index)
                }
                _ => {
                    return Err(EvalError::Unsupported {
                        eqn: eqn.out,
                        op: "dynamic_update_slice",
                        detail: "expected a nonnegative I32 literal or runtime I32 scalar index"
                            .into(),
                    });
                }
            };
            let update = env_value(env, update_id)?.clone();
            env_value(env, operand_id)?.dynamic_update_slice(&update, index, *axis)
        }
        OpKind::ScatterUpdate => {
            let [
                Atom::Value(base_id),
                Atom::Value(src_id),
                Atom::Value(slots_id),
            ] = eqn.inputs.as_slice()
            else {
                return Err(EvalError::Unsupported {
                    eqn: eqn.out,
                    op: "scatter_update",
                    detail: "malformed ScatterUpdate operands".into(),
                });
            };
            let src = env_value(env, *src_id)?.clone();
            let slots = host_tensor(eqn, 2, env)?;
            let _ = slots_id;
            env_value(env, *base_id)?.scatter_update(&src, slots, eqn.out)
        }
        other => Err(EvalError::Unsupported {
            eqn: eqn.out,
            op: resolve::op_label(other),
            detail: format!("e4m3fn value execution is not wired for {other:?}"),
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// Dense (F32 and I32 words over HostTensor; the common case)
// ---------------------------------------------------------------------------------------------

fn evaluate_dense(
    g: &Graph,
    eqn: &Eqn,
    env: &ValueTable<Option<Value>>,
) -> Result<Value, EvalError> {
    let out_shape = g.aval(eqn.out).shape.clone();
    let out_dtype = g.aval(eqn.out).dtype;
    // Every operand keeps its stored dtype and words: an arithmetic op widens what it reads, and a
    // site that only moves elements moves the words, so a NaN payload reaches the output unchanged.
    let get = |operand: &Atom| -> Result<HostTensor, EvalError> {
        match operand {
            Atom::Value(id) => env_tensor(env, *id, g.aval(*id).dtype),
            Atom::Lit(poot_graph_ir::Scalar::F32(v)) => Ok(HostTensor::scalar(*v)),
            Atom::Lit(poot_graph_ir::Scalar::I32(v)) => Ok(HostTensor::i32(Vec::new(), vec![*v])),
        }
    };
    let result = match &eqn.op {
        OpKind::Unary(u) => {
            let x = get(&eqn.inputs[0])?;
            if out_dtype == DType::I32 {
                let operand = I32Operand {
                    shape: x.shape(),
                    words: ops::i32_lane(&x, "unary")?,
                };
                HostTensor::i32_arc(out_shape, ops::elementwise::unary_i32(*u, operand)?)
            } else {
                ops::elementwise::unary_f32(*u, &x)?
            }
        }
        OpKind::Select => {
            let operands = [
                get(&eqn.inputs[0])?,
                get(&eqn.inputs[1])?,
                get(&eqn.inputs[2])?,
            ];
            let condition = I32Operand {
                shape: operands[0].shape(),
                words: ops::i32_lane(&operands[0], "select")?,
            };
            match out_dtype {
                DType::I32 => {
                    let words = ops::elementwise::select(
                        condition,
                        select_lanes(&operands[1], out_dtype)?,
                        select_lanes(&operands[2], out_dtype)?,
                        &out_shape,
                    )?;
                    HostTensor::i32_arc(out_shape, words)
                }
                DType::F32 => {
                    let words = ops::elementwise::select(
                        condition,
                        select_lanes(&operands[1], out_dtype)?,
                        select_lanes(&operands[2], out_dtype)?,
                        &out_shape,
                    )?;
                    HostTensor::f32_arc(out_shape, words)
                }
                half @ (DType::F16 | DType::BF16) => {
                    let words = ops::elementwise::select(
                        condition,
                        select_lanes(&operands[1], out_dtype)?,
                        select_lanes(&operands[2], out_dtype)?,
                        &out_shape,
                    )?;
                    if half == DType::F16 {
                        HostTensor::f16_arc(out_shape, words)
                    } else {
                        HostTensor::bf16_arc(out_shape, words)
                    }
                }
                other => {
                    return Err(EvalError::unsupported(
                        "select",
                        format!("Select has no {other} lane"),
                    ));
                }
            }
        }
        OpKind::Binary(bop) => {
            let a = get(&eqn.inputs[0])?;
            let b = get(&eqn.inputs[1])?;
            if out_dtype == DType::I32 {
                let words = ops::elementwise::binary_i32(
                    *bop,
                    I32Operand {
                        shape: a.shape(),
                        words: ops::i32_lane(&a, "binary")?,
                    },
                    I32Operand {
                        shape: b.shape(),
                        words: ops::i32_lane(&b, "binary")?,
                    },
                    &out_shape,
                )?;
                HostTensor::i32_arc(out_shape, words)
            } else {
                ops::elementwise::binary_f32(*bop, &a, &b, &out_shape)?
            }
        }
        OpKind::Reduce { op, axis, keepdim } => {
            ops::reduce::reduce(*op, &get(&eqn.inputs[0])?, *axis, *keepdim)?
        }
        OpKind::Broadcast { shape } => ops::movement::broadcast_to(&get(&eqn.inputs[0])?, shape)?,
        OpKind::Reshape { shape } => ops::movement::reshape(&get(&eqn.inputs[0])?, shape)?,
        OpKind::Transpose { perm } => ops::movement::transpose(&get(&eqn.inputs[0])?, perm)?,
        OpKind::Slice { axis, start, end } => {
            ops::movement::slice(&get(&eqn.inputs[0])?, *axis, *start, *end)?
        }
        OpKind::Concat { axis } => {
            let parts = eqn.inputs.iter().map(get).collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&HostTensor> = parts.iter().collect();
            ops::movement::concat(&refs, *axis)?
        }
        OpKind::ScatterUpdate => {
            let base = get(&eqn.inputs[0])?;
            // An f32 source written into a two-byte buffer is stored narrowed (`stores_as`).
            let src = ops::cast::store_as(get(&eqn.inputs[1])?, base.dtype())?;
            let slots = get(&eqn.inputs[2])?;
            ops::movement::scatter_update(&base, &src, &slots, &out_shape, eqn.out)?
        }
        OpKind::ArgTopK { k } => ops::index::arg_top_k(&get(&eqn.inputs[0])?, *k, eqn.out)?,
        OpKind::ExpertGroup { experts, block } => {
            ops::index::expert_group(&get(&eqn.inputs[0])?, *experts, *block)?
        }
        OpKind::Iota { len, dtype } => ComputedConst::Iota {
            len: *len,
            dtype: *dtype,
        }
        .tensor()?,
        OpKind::MatMul { precision, .. } => {
            let a = get(&eqn.inputs[0])?;
            let b = get(&eqn.inputs[1])?;
            ops::contraction::matmul_to(&a, &b, &out_shape, *precision)?
        }
        OpKind::IndexedMatMul { rows, precision } => {
            let x = get(&eqn.inputs[0])?;
            let w = get(&eqn.inputs[1])?;
            let idx = get(&eqn.inputs[2])?;
            ops::contraction::indexed_matmul(
                &x,
                &w,
                (&idx, *rows),
                &out_shape,
                eqn.out,
                *precision,
            )?
        }
        OpKind::DynamicUpdateSlice { axis } => {
            let operand = get(&eqn.inputs[0])?;
            // An f32 update written into a two-byte buffer is stored narrowed (`stores_as`).
            let update = ops::cast::store_as(get(&eqn.inputs[1])?, operand.dtype())?;
            let index_t = get(&eqn.inputs[2])?;
            let index_value = match index_t.data() {
                HostData::I32(words) => ops::index_rule::IndexValue::I32(words[0]),
                _ => {
                    return Err(EvalError::Unsupported {
                        eqn: eqn.out,
                        op: "dynamic_update_slice",
                        detail: format!("the runtime index is I32, got {}", index_t.dtype()),
                    });
                }
            };
            let starts = operand.shape()[*axis] - update.shape()[*axis] + 1;
            let index = ops::index_rule::index_at(index_value, 0, starts, eqn.out)?;
            ops::movement::dynamic_update_slice(&operand, &update, index, *axis)?
        }
        OpKind::AllReduce { .. } => ops::collective::single_rank_identity(get(&eqn.inputs[0])?),
        OpKind::AllGather { world, .. } => {
            ops::collective::all_gather(get(&eqn.inputs[0])?, *world, eqn.out)?
        }
        OpKind::RandomUniform { cols } => {
            let seed = get(&eqn.inputs[0])?;
            ops::sampling::random_uniform(&seed, *cols)?
        }
        OpKind::SampleToken { rule } => {
            let logits = get(&eqn.inputs[0])?;
            let mut rest = eqn.inputs[1..].iter().map(get);
            let (noise, params, top_k) = match rule {
                poot_graph_ir::SampleRule::Greedy => (None, None, None),
                poot_graph_ir::SampleRule::Gumbel => (
                    Some(rest.next().unwrap()?),
                    Some(rest.next().unwrap()?),
                    None,
                ),
                poot_graph_ir::SampleRule::GumbelTopK
                | poot_graph_ir::SampleRule::GumbelTopKTopP => (
                    Some(rest.next().unwrap()?),
                    Some(rest.next().unwrap()?),
                    Some(rest.next().unwrap()?),
                ),
            };
            ops::sampling::sample_token(
                *rule,
                &logits,
                noise.as_ref(),
                params.as_ref(),
                top_k.as_ref(),
            )?
        }
        OpKind::Cast { .. }
        | OpKind::Gather { .. }
        | OpKind::SideOutput { .. }
        | OpKind::PackedDequant { .. }
        | OpKind::PackedRowGather { .. }
        | OpKind::QuantizeActivationQ8_1
        | OpKind::PackedContraction {
            rows: poot_graph_ir::ContractionRows::Indexed { .. },
            ..
        }
        | OpKind::PackedContraction {
            precision: OperandPrecision::QuantizedActivation(_),
            ..
        } => {
            unreachable!("handled before evaluate_dense in evaluate_equation")
        }
        OpKind::PackedContraction {
            rows: poot_graph_ir::ContractionRows::Blocks(_),
            ..
        }
        | OpKind::DenseContraction { .. }
        | OpKind::GroupedDenseContraction { .. }
        | OpKind::DenseRowGather { .. }
        | OpKind::ContractionEpilogue { .. }
        | OpKind::SiblingContraction { .. }
        | OpKind::Fused(_)
        | OpKind::FusedRow(_)
        | OpKind::Attention(_)
        | OpKind::Rope { .. }
        | OpKind::Scan(_)
        | OpKind::BlockTopK(_)
        | OpKind::StableRank(_)
        | OpKind::SelectedAttention(_) => {
            unreachable!("a composite evaluates through its decomposition (evaluate_composite)")
        }
    };
    Ok(Value::Host(result))
}

/// A `Select` branch's lanes in the result's lane type, or the typed refusal naming the mismatch.
fn select_lanes<W: SelectLane>(
    tensor: &HostTensor,
    out_dtype: DType,
) -> Result<LaneOperand<'_, W>, EvalError> {
    W::lanes_of(tensor)
        .map(|words| LaneOperand {
            shape: tensor.shape(),
            words,
        })
        .ok_or_else(|| {
            EvalError::unsupported(
                "select",
                format!(
                    "a {out_dtype} Select branch carries {} lanes",
                    tensor.dtype()
                ),
            )
        })
}
