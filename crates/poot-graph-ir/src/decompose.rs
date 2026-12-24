//! Composite ops defined by their decomposition (ADR-0101 tier 1, Card 556).
//!
//! A composite ([`OpClass::Composite`](crate::OpClass)) has no definition of its own: its semantics are
//! the primitive graph [`decompose`] builds, from the same `ops::` functions a tracer calls. The CPU
//! oracle evaluates that graph, so a pass that replaces a primitive chain with the composite preserves
//! the oracle's result bit for bit, and a kernel for the composite is compared with the decomposition at
//! tier 2. `OpKind::class() == Composite` exactly when [`decompose`] returns `Some` for the op's operand
//! types (the consistency row in this file's tests).

use crate::budget::TraceLimits;
use crate::builder::append::BuilderAppendPlan;
use crate::builder::{Builder, Traced};
use crate::error::BuilderError;
use crate::graph::{Atom, Graph, ValueId};
use crate::op::{
    ContractionHead, ContractionRows, FusedOperand, FusedRegion, KeyLayout, KvBound, MaskOperand,
    OpKind, RowRegion, RowStep, ScanFamily, ScanOutput, ScanQkRepeat, SiblingKind, SiblingOutput,
    SinkOperand,
};
use crate::ops;
use crate::packed_source::packed_source_constants;
use crate::precision::OperandPrecision;
use crate::types::{DType, TensorType};
use poot_quant::PackedWeight;

/// A composite's primitive definition: `graph` computes the composite's result as its output from the
/// constants `operands`, one per equation operand, in operand order. An evaluator binds the equation's
/// operand values to `operands` and evaluates `graph`.
#[derive(Debug, Clone)]
pub struct Decomposition {
    /// The primitive graph; its single output is the composite's result.
    pub graph: Graph,
    /// The constants of `graph` standing for the composite's equation operands, one per operand in operand order.
    pub operands: Vec<ValueId>,
}

/// The decomposition of `op` over operands of types `operands`, or `None` when `op` is a primitive or
/// `op` does not type over `operands` (`OpKind::infer` refuses them).
///
/// Every operand is a [`Builder::constant`] placeholder; the composite's parameters are baked into the
/// primitive equations exactly as the tracer's `ops::` function bakes them:
///
/// - `Attention(attrs)`: the one attention composite, `ops::attention_over_keys` (the body of
///   [`ops::masked_attention`] and [`ops::attention_live`]), for every phase, key layout and bound.
/// - `Rope { rot }`: [`ops::rope_partial`] over `x`'s last axis.
/// - `ContractionEpilogue { head, region }`: the head op over its two operands, then the region's steps with
///   local 0 the head's result (the dtype the head declares: a narrow head has already rounded).
/// - `PackedContraction { descriptor, rows: Blocks(blocks) }`: `PackedDequant` of the carriers, then the `MatMul`
///   of `packed_graphs::packed_linear` (`blocks == 1`) or `packed_graphs::packed_block_diagonal_linear` (`blocks > 1`). An
///   `Indexed` one is a primitive: the oracle decodes only the experts the row ids select.
/// - `DenseContraction { .. }`: `MatMul(activation, Transpose([1, 0], w))`, the chain the dense fold replaces.
/// - `GroupedDenseContraction { groups, .. }`: `MatMul(activation, Transpose([0, 2, 1], Reshape([groups, N, K], w)))`,
///   the chain the grouped fold replaces.
/// - `DenseRowGather { .. }`: `Cast { to: F32 }` of `Gather { axis: 0 }`, the pair the row-gather fold
///   replaces.
/// - `Fused(region)` / `FusedRow(region)`: the region's steps as equations, operands in place (a
///   `PackLane` leaf is the unit `Slice` of its packed input, a non-empty `pack` the last-axis `Concat`).
///
/// `Ok(None)` is "this operation has no decomposition (or its operands do not type)". `Err` is a
/// failure to build the one that exists: a decomposition that does not fit `limits`, or a defect of the
/// definition itself.
pub fn decompose(
    op: &OpKind,
    operands: &[TensorType],
    limits: TraceLimits,
) -> Result<Option<Decomposition>, BuilderError> {
    let Ok(out) = op.infer(operands) else {
        return Ok(None);
    };
    let b = Builder::new(limits);
    // A packed carrier is bound by its role-carrying source name, which the evaluator checks.
    let carrier_names: Vec<Option<String>> = match op {
        OpKind::PackedContraction {
            descriptor, rows, ..
        } => {
            let start = rows.leading_operands();
            let names: Vec<String> = packed_source_constants("operand", *descriptor)
                .into_iter()
                .map(|(name, _)| name.as_str().to_owned())
                .collect();
            (0..operands.len())
                .map(|pos| pos.checked_sub(start).and_then(|i| names.get(i)).cloned())
                .collect()
        }
        OpKind::ContractionEpilogue {
            head: ContractionHead::Packed {
                descriptor, rows, ..
            },
            prologue,
            ..
        } => {
            let start = ContractionHead::prologue_operands(prologue.as_deref())
                + rows.leading_operands()
                - 1;
            let names: Vec<String> = packed_source_constants("operand", *descriptor)
                .into_iter()
                .map(|(name, _)| name.as_str().to_owned())
                .collect();
            (0..operands.len())
                .map(|pos| pos.checked_sub(start).and_then(|i| names.get(i)).cloned())
                .collect()
        }
        OpKind::SiblingContraction {
            kind:
                SiblingKind::Packed { descriptors } | SiblingKind::PackedIndexed { descriptors, .. },
            prologue,
            ..
        } => {
            let mut names = vec![None; operands.len()];
            let mut cursor = ContractionHead::prologue_operands(prologue.as_deref());
            for (s, descriptor) in descriptors.iter().enumerate() {
                for (name, _) in packed_source_constants(&format!("operand.s{s}"), *descriptor) {
                    if let Some(slot) = names.get_mut(cursor) {
                        *slot = Some(name.as_str().to_owned());
                    }
                    cursor += 1;
                }
            }
            names
        }
        _ => vec![None; operands.len()],
    };
    let inputs: Vec<Traced> = operands
        .iter()
        .enumerate()
        .map(|(position, ty)| {
            let name = carrier_names
                .get(position)
                .and_then(|entry| entry.clone())
                .unwrap_or_else(|| format!("operand.{position}"));
            b.constant(&name, ty.clone())
        })
        .collect::<Result<_, _>>()?;
    let result = match op {
        OpKind::Attention(attrs) => {
            let Some((&[q, k, v, mask], extra)) = inputs.split_first_chunk::<4>() else {
                return Ok(None);
            };
            let (extra, sinks) = match (attrs.sink, extra.split_last()) {
                (SinkOperand::Absent, _) => (extra, None),
                (SinkOperand::PerHead, Some((&sinks, rest))) => (rest, Some(sinks)),
                (SinkOperand::PerHead, None) => return Ok(None),
            };
            let (extra_key, len) = match (attrs.bound, extra) {
                (KvBound::Capacity, []) => (None, None),
                (KvBound::Capacity, &[operand]) => (Some(operand), None),
                (KvBound::Live, &[len]) => (None, Some(len)),
                (KvBound::Live, &[operand, len]) => (Some(operand), Some(len)),
                _ => return Ok(None),
            };
            // The paged form is the dense one over the views its block table gathers out of the pools. A key or
            // value stored narrower than the query is widened to it where it is read.
            let dtype = operands[0].dtype;
            let (keys, v) = match (attrs.key, extra_key) {
                (KeyLayout::Single, None) => (
                    ops::AttentionKeys::Single(widened(&b, k, dtype)?),
                    widened(&b, v, dtype)?,
                ),
                (KeyLayout::Split { .. }, Some(shared)) => (
                    ops::AttentionKeys::Split {
                        head: widened(&b, k, dtype)?,
                        shared: widened(&b, shared, dtype)?,
                    },
                    widened(&b, v, dtype)?,
                ),
                (KeyLayout::Paged { block }, Some(table)) => (
                    ops::AttentionKeys::Single(widened(
                        &b,
                        ops::paged_view(&b, k, table, block)?,
                        dtype,
                    )?),
                    widened(&b, ops::paged_view(&b, v, table, block)?, dtype)?,
                ),
                _ => return Ok(None),
            };
            // A causal mask is built from the positions over the key axis the scores have.
            let mask = match attrs.mask {
                MaskOperand::Additive => mask,
                MaskOperand::Causal { window } => {
                    let lk = b.aval(v)?.shape[2];
                    ops::causal_mask_from_pos(&b, mask, lk, window)?
                }
            };
            let sinks = sinks.map(|s| widened(&b, s, dtype)).transpose()?;
            ops::attention_over_keys(
                &b,
                ops::MaskedAttention {
                    q,
                    keys,
                    v,
                    mask,
                    n_rep: attrs.n_rep,
                    scale: attrs.scale,
                    attn_logit_softcap: attrs.softcap,
                    sinks,
                },
                len,
                attrs.precision,
            )?
        }
        OpKind::Rope { rot } => {
            let &[x, cos, sin] = inputs.as_slice() else {
                return Ok(None);
            };
            let shape = &operands[0].shape;
            let last = shape.len() - 1;
            ops::rope_partial(&b, x, cos, sin, shape[last], *rot, last)?
        }
        OpKind::SelectedAttention(attrs) => {
            let dtype = operands[0].dtype;
            let (q, k, v, ids, pos) = match (attrs.key, inputs.as_slice()) {
                (KeyLayout::Single, &[q, k, v, ids, pos]) => {
                    (q, widened(&b, k, dtype)?, widened(&b, v, dtype)?, ids, pos)
                }
                (KeyLayout::Paged { block }, &[q, k, v, ids, pos, table]) => (
                    q,
                    widened(&b, ops::paged_view(&b, k, table, block)?, dtype)?,
                    widened(&b, ops::paged_view(&b, v, table, block)?, dtype)?,
                    ids,
                    pos,
                ),
                _ => return Ok(None),
            };
            ops::selected_attention(
                &b,
                ops::BlockSelectedAttention {
                    q,
                    k,
                    v,
                    ids,
                    pos,
                    n_rep: attrs.n_rep,
                    scale: attrs.scale,
                    softcap: attrs.softcap,
                    ratio: attrs.ratio,
                    precision: attrs.precision,
                },
            )?
        }
        OpKind::BlockTopK(attrs) => {
            let &[scores, pos] = inputs.as_slice() else {
                return Ok(None);
            };
            ops::block_top_k_packed(&b, scores, pos, attrs.ratio, attrs.k)?
        }
        OpKind::StableRank(attrs) => match (attrs.masked, inputs.as_slice()) {
            (false, &[scores]) => ops::stable_descending_rank(&b, scores)?,
            (true, &[scores, eligible]) => {
                ops::stable_descending_rank_masked(&b, scores, eligible)?
            }
            _ => return Ok(None),
        },
        OpKind::Scan(attrs) => {
            // The definition unrolls one chunk body per chunk; the CPU oracle never evaluates it whole but one
            // chunk window at a time (`poot_eval`), so the sequence length has no ceiling there.
            let Ok(layout) = attrs.layout(operands) else {
                return Ok(None);
            };
            let expand_qk = |x: Traced| match attrs.qk_repeat {
                ScanQkRepeat::None => Ok(x),
                ScanQkRepeat::Grouped(n_rep) => ops::repeat_kv(&b, x, n_rep),
                ScanQkRepeat::Tiled(n_rep) => ops::repeat_kv_tiled(&b, x, n_rep),
            };
            let packed = match (attrs.family, inputs.as_slice()) {
                (ScanFamily::DeltaRule, &[q, k, v, g, beta, s_in]) => ops::scan_delta_rule_packed(
                    &b,
                    ops::DeltaRuleInputs {
                        q: expand_qk(q)?,
                        k: expand_qk(k)?,
                        v,
                        g,
                        beta,
                        s_in,
                    },
                    attrs.chunk,
                )?,
                (ScanFamily::Kda, &[q, k, v, g, beta, s_in]) => {
                    ops::scan_kda_packed(&b, expand_qk(q)?, expand_qk(k)?, v, g, beta, s_in)?
                }
                (ScanFamily::Ssd, &[x, b_in, c_in, delta, a, d, h_in]) => ops::scan_ssd_packed(
                    &b,
                    ops::SsdInputs {
                        x,
                        b_in,
                        c_in,
                        delta,
                        a_param: a,
                        d_skip: d,
                        h_in,
                    },
                    attrs.chunk,
                )?,
                _ => return Ok(None),
            };
            match attrs.output {
                ScanOutput::Packed => packed,
                ScanOutput::SplitY => b.slice(packed, 2, 0, layout.len)?,
                ScanOutput::StateOnly => {
                    b.slice(packed, 2, layout.len, layout.len + layout.state_rows)?
                }
            }
        }
        OpKind::ContractionEpilogue {
            head,
            prologue,
            region,
        } => {
            let staged = contraction_epilogue(&b, *head, prologue.as_deref(), region, &inputs);
            match ill_typed_is_none(staged)? {
                Some(result) => result,
                None => return Ok(None),
            }
        }
        OpKind::SiblingContraction {
            kind,
            prologue,
            output,
            precision,
        } => {
            let staged =
                sibling_contraction(&b, kind, prologue.as_deref(), output, *precision, &inputs);
            match ill_typed_is_none(staged)? {
                Some(result) => result,
                None => return Ok(None),
            }
        }
        OpKind::Fused(region) => match ill_typed_is_none(fused(&b, region, &inputs))? {
            Some(result) => result,
            None => return Ok(None),
        },
        OpKind::FusedRow(region) => match ill_typed_is_none(fused_row(&b, region, &inputs))? {
            Some(result) => result,
            None => return Ok(None),
        },
        OpKind::PackedContraction {
            precision: OperandPrecision::QuantizedActivation(_),
            ..
        } => return Ok(None),
        OpKind::PackedContraction {
            descriptor,
            rows: ContractionRows::Blocks(blocks),
            precision,
        } => {
            let [activation, carriers @ ..] = inputs.as_slice() else {
                return Ok(None);
            };
            packed_contraction(&b, *descriptor, *blocks, *activation, carriers, *precision)?
        }
        OpKind::PackedContraction {
            rows: ContractionRows::Indexed { .. },
            ..
        } => return Ok(None),
        OpKind::DenseContraction { precision, .. } => {
            let &[activation, weight] = inputs.as_slice() else {
                return Ok(None);
            };
            let activation = widened_activation(&b, activation)?;
            b.matmul_as(activation, b.transpose(weight, vec![1, 0])?, *precision)?
        }
        OpKind::GroupedDenseContraction {
            groups, precision, ..
        } => {
            let &[activation, weight] = inputs.as_slice() else {
                return Ok(None);
            };
            let [rows, k] = b.aval(weight)?.shape[..] else {
                return Ok(None);
            };
            let blocks = b.reshape(weight, vec![*groups, rows / groups, k])?;
            let activation = widened_activation(&b, activation)?;
            b.matmul_as(activation, b.transpose(blocks, vec![0, 2, 1])?, *precision)?
        }
        OpKind::DenseRowGather { .. } => {
            let &[table, index] = inputs.as_slice() else {
                return Ok(None);
            };
            b.cast(b.gather(table, 0, index)?, DType::F32)?
        }
        OpKind::Unary(_)
        | OpKind::Binary(_)
        | OpKind::Select
        | OpKind::Reduce { .. }
        | OpKind::Broadcast { .. }
        | OpKind::Cast { .. }
        | OpKind::Reshape { .. }
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Concat { .. }
        | OpKind::Iota { .. }
        | OpKind::Gather { .. }
        | OpKind::ScatterUpdate
        | OpKind::MatMul { .. }
        | OpKind::PackedDequant { .. }
        | OpKind::QuantizeActivationQ8_1
        | OpKind::PackedRowGather { .. }
        | OpKind::ArgTopK { .. }
        | OpKind::ExpertGroup { .. }
        | OpKind::IndexedMatMul { .. }
        | OpKind::DynamicUpdateSlice { .. }
        | OpKind::AllReduce { .. }
        | OpKind::AllGather { .. }
        | OpKind::RandomUniform { .. }
        | OpKind::SampleToken { .. }
        | OpKind::SideOutput { .. } => return Ok(None),
    };
    // The composite's typing rule and its definition must agree, or the evaluator would publish a value
    // of another type than the equation declares.
    if b.aval(result)? != out {
        return Ok(None);
    }
    Ok(Some(Decomposition {
        operands: inputs.iter().map(|input| input.id()).collect(),
        graph: b.finish(result)?,
    }))
}

/// An attention key or value read as the query's `dtype`: a `Cast` of one stored narrower (a two-byte KV
/// cache, [`crate::op::stored_kv_reads_as`]), the operand itself otherwise.
fn widened(b: &Builder, x: Traced, dtype: DType) -> Result<Traced, BuilderError> {
    if b.aval(x)?.dtype == dtype {
        Ok(x)
    } else {
        b.cast(x, dtype)
    }
}

/// A fragment that does not stage because the composite is ill typed has no decomposition (`Ok(None)`);
/// a request the budget or an allocation refused is a failure the caller must see.
fn ill_typed_is_none(
    staged: Result<Option<Traced>, BuilderError>,
) -> Result<Option<Traced>, BuilderError> {
    match staged {
        Err(
            error @ (BuilderError::Budget(_)
            | BuilderError::Reserve { .. }
            | BuilderError::SizeOverflow { .. }
            | BuilderError::GenerationOverflow),
        ) => Err(error),
        Err(_) => Ok(None),
        Ok(result) => Ok(result),
    }
}

/// A dense contraction's activation as the `MatMul` of its definition reads it: f32, widened exactly from the
/// fragment dtype a narrowed contraction's activation may be stored in (POOT-1448). The narrowed product rounds a
/// value already exact in that dtype to itself, so the definition computes what it computed over the f32 value.
fn widened_activation(b: &Builder, activation: Traced) -> Result<Traced, BuilderError> {
    if b.aval(activation)?.dtype == DType::F32 {
        Ok(activation)
    } else {
        b.cast(activation, DType::F32)
    }
}

/// A packed contraction: the weight dequantized to `[out, k]` F32, then the activation contracted against
/// it. `blocks == 1` is `packed_graphs::packed_linear`'s chain, `MatMul(activation, Transpose([1, 0], w))`.
/// `blocks > 1` states `packed_graphs::packed_block_diagonal_linear`'s semantics: the weight is grouped into
/// `[blocks, out / blocks, k]` before the `[0, 2, 1]` transpose, so each `[blocks, M, k]` activation block
/// contracts only against its own weight block. The dequantized weight is a real intermediate (an
/// `[out, k]` F32 tensor), which the evaluator charges to its budget.
fn packed_contraction(
    b: &Builder,
    descriptor: PackedWeight,
    blocks: usize,
    activation: Traced,
    carriers: &[Traced],
    precision: OperandPrecision,
) -> Result<Traced, BuilderError> {
    let weight = b.packed_dequant(carriers, descriptor)?;
    let [out, k] = descriptor.shape();
    let weight = if blocks == 1 {
        b.transpose(weight, vec![1, 0])?
    } else {
        let grouped = b.reshape(weight, vec![blocks, out / blocks, k])?;
        b.transpose(grouped, vec![0, 2, 1])?
    };
    let activation = widened_activation(b, activation)?;
    b.matmul_as(activation, weight, precision)
}

/// One region local as an equation operand: an input or step result, or a literal kept in place.
fn region_operand(
    plan: &mut BuilderAppendPlan,
    locals: &[Traced],
    operand: &FusedOperand,
) -> Result<Option<Atom>, BuilderError> {
    Ok(Some(match operand {
        FusedOperand::Local(local) => {
            let Some(value) = locals.get(local.index()) else {
                return Ok(None);
            };
            Atom::Value(value.id())
        }
        FusedOperand::Lit(scalar) => Atom::Lit(*scalar),
        FusedOperand::PackLane { input, lane } => {
            let Some(packed) = locals.get(input.index()).map(|value| value.id()) else {
                return Ok(None);
            };
            let Some(ty) = plan.type_of(packed) else {
                return Ok(None);
            };
            let Some(axis) = ty.rank().checked_sub(1) else {
                return Ok(None);
            };
            let slice = OpKind::Slice {
                axis,
                start: lane.index(),
                end: lane.index() + 1,
            };
            Atom::Value(plan.equation(slice, vec![Atom::Value(packed)])?.id())
        }
    }))
}

/// Stage the equations of a region whose steps `stage` emits, then commit them; `Ok(None)` when a
/// region operand names no local.
fn commit_region(
    b: &Builder,
    inputs: &[Traced],
    stage: impl FnOnce(&mut BuilderAppendPlan, &mut Vec<Traced>) -> Result<Option<Traced>, BuilderError>,
) -> Result<Option<Traced>, BuilderError> {
    let mut plan = b.append_plan(0)?;
    let mut locals = inputs.to_vec();
    let Some(result) = stage(&mut plan, &mut locals)? else {
        return Ok(None);
    };
    // A region whose output is one of its inputs has no equation to commit.
    if inputs.iter().any(|input| input.id() == result.id()) {
        return Ok(Some(result));
    }
    plan.declare_result(result)?;
    let mut prepared = b.preflight_append(plan)?;
    Ok(Some(b.commit_append(&mut prepared)?))
}

/// A pointwise region's steps as equations over `locals`, then its output local or its last-axis `pack`.
fn stage_region(
    plan: &mut BuilderAppendPlan,
    locals: &mut Vec<Traced>,
    region: &FusedRegion,
) -> Result<Option<Traced>, BuilderError> {
    for step in &region.steps {
        let mut operands = Vec::with_capacity(step.inputs.len());
        for operand in &step.inputs {
            let Some(operand) = region_operand(plan, locals, operand)? else {
                return Ok(None);
            };
            operands.push(operand);
        }
        locals.push(plan.equation(step.op.kind(), operands)?);
    }
    if region.pack.is_empty() {
        return Ok(locals.get(region.output.index()).copied());
    }
    let mut parts = Vec::with_capacity(region.pack.len());
    for local in &region.pack {
        let Some(part) = locals.get(local.index()) else {
            return Ok(None);
        };
        parts.push(Atom::Value(part.id()));
    }
    let Some(axis) = plan
        .type_of(locals[region.pack[0].index()].id())
        .and_then(|ty| ty.rank().checked_sub(1))
    else {
        return Ok(None);
    };
    Ok(Some(plan.equation(OpKind::Concat { axis }, parts)?))
}

/// A pointwise region's steps as equations, then its output local or its last-axis `pack`.
fn fused(
    b: &Builder,
    region: &FusedRegion,
    inputs: &[Traced],
) -> Result<Option<Traced>, BuilderError> {
    commit_region(b, inputs, |plan, locals| stage_region(plan, locals, region))
}

/// A contraction epilogue: optional single-row prologue, then the head op over its operands, then `region`
/// over the head's result (local 0) and the `extras` (locals `1..`).
fn contraction_epilogue(
    b: &Builder,
    head: ContractionHead,
    prologue: Option<&RowRegion>,
    region: &FusedRegion,
    inputs: &[Traced],
) -> Result<Option<Traced>, BuilderError> {
    let pro_ops = ContractionHead::prologue_operands(prologue);
    let head_ops = head.operands_with_prologue(prologue);
    let Some(pro_slice) = inputs.get(..pro_ops) else {
        return Ok(None);
    };
    let Some(tail_head) = inputs.get(pro_ops..head_ops) else {
        return Ok(None);
    };
    let Some(extras) = inputs.get(head_ops..) else {
        return Ok(None);
    };
    let activation = match prologue {
        None => pro_slice[0],
        Some(pro) => match fused_row(b, pro, pro_slice)? {
            Some(act) => act,
            None => return Ok(None),
        },
    };
    let mut plan = b.append_plan(0)?;
    let mut operands = Vec::with_capacity(head.operands());
    operands.push(Atom::Value(activation.id()));
    operands.extend(tail_head.iter().map(|operand| Atom::Value(operand.id())));
    let mut locals = vec![plan.equation(head.op(), operands)?];
    locals.extend_from_slice(extras);
    let Some(result) = stage_region(&mut plan, &mut locals, region)? else {
        return Ok(None);
    };
    plan.declare_result(result)?;
    let mut prepared = b.preflight_append(plan)?;
    Ok(Some(b.commit_append(&mut prepared)?))
}

/// Decompose one [`OpKind::SiblingContraction`] into primitive equations:
/// - optional single-row prologue producing the shared activation,
/// - `Separate`: sibling `0`'s primitive contraction chain, plus `epilogues[0]` if present.
/// - `Combined`: all `S` siblings' primitive contraction chains, then `region` over `[head_0..head_{S-1}, extras..]`.
fn sibling_contraction(
    b: &Builder,
    kind: &SiblingKind,
    prologue: Option<&RowRegion>,
    output: &SiblingOutput,
    precision: OperandPrecision,
    inputs: &[Traced],
) -> Result<Option<Traced>, BuilderError> {
    let pro_ops = ContractionHead::prologue_operands(prologue);
    let Some(pro_slice) = inputs.get(..pro_ops) else {
        return Ok(None);
    };
    let activation = match prologue {
        None => pro_slice[0],
        Some(pro) => match fused_row(b, pro, pro_slice)? {
            Some(act) => act,
            None => return Ok(None),
        },
    };
    let siblings = output.siblings();
    let head_ops = kind.head_operands_with_prologue(siblings, prologue);
    let stage_head = |s: usize| -> Result<Option<Traced>, BuilderError> {
        let Some(range) = kind.sibling_weight_range_with_prologue(siblings, s, prologue) else {
            return Ok(None);
        };
        let Some(weights) = inputs.get(range) else {
            return Ok(None);
        };
        match kind {
            SiblingKind::Dense { .. } => {
                let &[weight] = weights else {
                    return Ok(None);
                };
                let act = widened_activation(b, activation)?;
                Ok(Some(b.matmul_as(
                    act,
                    b.transpose(weight, vec![1, 0])?,
                    precision,
                )?))
            }
            SiblingKind::Packed { descriptors } => {
                let Some(&descriptor) = descriptors.get(s) else {
                    return Ok(None);
                };
                if matches!(precision, OperandPrecision::QuantizedActivation(_)) {
                    let mut plan = b.append_plan(0)?;
                    let mut ops = Vec::with_capacity(1 + weights.len());
                    ops.push(Atom::Value(activation.id()));
                    ops.extend(weights.iter().map(|w| Atom::Value(w.id())));
                    let res = plan.equation(
                        OpKind::PackedContraction {
                            descriptor,
                            rows: ContractionRows::Blocks(1),
                            precision,
                        },
                        ops,
                    )?;
                    plan.declare_result(res)?;
                    let mut prepared = b.preflight_append(plan)?;
                    Ok(Some(b.commit_append(&mut prepared)?))
                } else {
                    Ok(Some(packed_contraction(
                        b, descriptor, 1, activation, weights, precision,
                    )?))
                }
            }
            SiblingKind::PackedIndexed {
                descriptors,
                experts,
                rows,
            } => {
                let Some(&descriptor) = descriptors.get(s) else {
                    return Ok(None);
                };
                let Some(ids_pos) = kind.ids_operand_with_prologue(siblings, prologue) else {
                    return Ok(None);
                };
                let Some(&ids) = inputs.get(ids_pos) else {
                    return Ok(None);
                };
                let mut plan = b.append_plan(0)?;
                // Canonical PackedContraction { rows: Indexed } operand order: [activation, ids, carriers..].
                let mut ops = Vec::with_capacity(2 + weights.len());
                ops.push(Atom::Value(activation.id()));
                ops.push(Atom::Value(ids.id()));
                ops.extend(weights.iter().map(|w| Atom::Value(w.id())));
                let res = plan.equation(
                    OpKind::PackedContraction {
                        descriptor,
                        rows: ContractionRows::Indexed {
                            experts: *experts,
                            rows: *rows,
                        },
                        precision,
                    },
                    ops,
                )?;
                plan.declare_result(res)?;
                let mut prepared = b.preflight_append(plan)?;
                Ok(Some(b.commit_append(&mut prepared)?))
            }
        }
    };
    match output {
        SiblingOutput::Separate { epilogues } => {
            let Some(head_0) = stage_head(0)? else {
                return Ok(None);
            };
            match epilogues.first().and_then(Option::as_ref) {
                None => Ok(Some(head_0)),
                Some(region) => {
                    let Some(extra_range) = output.separate_extra_range(head_ops, 0) else {
                        return Ok(None);
                    };
                    let Some(extras) = inputs.get(extra_range) else {
                        return Ok(None);
                    };
                    let mut region_inputs = Vec::with_capacity(1 + extras.len());
                    region_inputs.push(head_0);
                    region_inputs.extend_from_slice(extras);
                    fused(b, region, &region_inputs)
                }
            }
        }
        SiblingOutput::Combined { siblings, region } => {
            let mut region_inputs = Vec::with_capacity(region.n_inputs);
            for s in 0..*siblings {
                let Some(head) = stage_head(s)? else {
                    return Ok(None);
                };
                region_inputs.push(head);
            }
            let Some(extras) = inputs.get(head_ops..) else {
                return Ok(None);
            };
            region_inputs.extend_from_slice(extras);
            fused(b, region, &region_inputs)
        }
    }
}

/// A row region's steps as primitive equations: pointwise steps in place, each reduction a keepdim
/// `Reduce` over the region's row axis, and any post-projection reshape, rotary embedding, or state-write
/// sink lowered to its primitive op or `ops::rope_partial`.
fn fused_row(
    b: &Builder,
    region: &RowRegion,
    inputs: &[Traced],
) -> Result<Option<Traced>, BuilderError> {
    if !region.has_post_ops() {
        return commit_region(b, inputs, |plan, locals| {
            for step in &region.steps {
                let (op, step_operands) = match step {
                    RowStep::Pointwise { op, inputs } => (op.kind(), inputs.as_slice()),
                    RowStep::Reduce { op, input } => (
                        OpKind::Reduce {
                            op: *op,
                            axis: region.axis,
                            keepdim: true,
                        },
                        std::slice::from_ref(input),
                    ),
                    RowStep::Reshape { .. }
                    | RowStep::Rope { .. }
                    | RowStep::WriteSlice { .. }
                    | RowStep::ScatterRows { .. } => {
                        unreachable!("checked !region.has_post_ops() above")
                    }
                };
                let mut operands = Vec::with_capacity(step_operands.len());
                for operand in step_operands {
                    let Some(operand) = region_operand(plan, locals, operand)? else {
                        return Ok(None);
                    };
                    operands.push(operand);
                }
                locals.push(plan.equation(op, operands)?);
            }
            Ok(locals.get(region.output.index()).copied())
        });
    }

    // Mark only the steps transitively reachable from `region.output`, so projecting one arm of a
    // multi-arm region emits only that arm's primitive graph.
    let n = region.n_inputs;
    let mut needed = vec![false; region.steps.len()];
    let mut worklist = Vec::new();
    if let Some(step_idx) = region.output.index().checked_sub(n)
        && step_idx < region.steps.len()
    {
        needed[step_idx] = true;
        worklist.push(step_idx);
    }
    let visit_local = |id: crate::op::LocalId, needed: &mut [bool], worklist: &mut Vec<usize>| {
        if let Some(idx) = id.index().checked_sub(n)
            && idx < needed.len()
            && !needed[idx]
        {
            needed[idx] = true;
            worklist.push(idx);
        }
    };
    while let Some(step_idx) = worklist.pop() {
        match &region.steps[step_idx] {
            RowStep::Pointwise { inputs, .. } => {
                for operand in inputs {
                    if let FusedOperand::Local(id) = operand {
                        visit_local(*id, &mut needed, &mut worklist);
                    }
                }
            }
            RowStep::Reduce { input, .. } => {
                if let FusedOperand::Local(id) = input {
                    visit_local(*id, &mut needed, &mut worklist);
                }
            }
            RowStep::Reshape { input, .. } => visit_local(*input, &mut needed, &mut worklist),
            RowStep::Rope {
                input, cos, sin, ..
            } => {
                visit_local(*input, &mut needed, &mut worklist);
                visit_local(*cos, &mut needed, &mut worklist);
                visit_local(*sin, &mut needed, &mut worklist);
            }
            RowStep::WriteSlice {
                base,
                update,
                index,
                ..
            } => {
                visit_local(*base, &mut needed, &mut worklist);
                visit_local(*update, &mut needed, &mut worklist);
                if let FusedOperand::Local(id) = index {
                    visit_local(*id, &mut needed, &mut worklist);
                }
            }
            RowStep::ScatterRows { base, src, slots } => {
                visit_local(*base, &mut needed, &mut worklist);
                visit_local(*src, &mut needed, &mut worklist);
                visit_local(*slots, &mut needed, &mut worklist);
            }
        }
    }

    let mut locals: Vec<Option<Traced>> = Vec::with_capacity(n + region.steps.len());
    locals.extend(inputs.iter().copied().map(Some));
    locals.resize(n + region.steps.len(), None);

    let emit_prim = |op: OpKind, operands: Vec<Atom>| -> Result<Traced, BuilderError> {
        let mut plan = b.append_plan(0)?;
        let res = plan.equation(op, operands)?;
        plan.declare_result(res)?;
        let mut prepared = b.preflight_append(plan)?;
        b.commit_append(&mut prepared)
    };
    let resolve_operand = |operand: &FusedOperand, locals: &[Option<Traced>]| -> Option<Atom> {
        match operand {
            FusedOperand::Local(id) => locals
                .get(id.index())
                .copied()
                .flatten()
                .map(|t| Atom::Value(t.id())),
            FusedOperand::Lit(scalar) => Some(Atom::Lit(*scalar)),
            FusedOperand::PackLane { .. } => None,
        }
    };

    for (j, step) in region.steps.iter().enumerate() {
        if !needed[j] {
            continue;
        }
        let value = match step {
            RowStep::Pointwise { op, inputs } => {
                let mut operands = Vec::with_capacity(inputs.len());
                for operand in inputs {
                    let Some(atom) = resolve_operand(operand, &locals) else {
                        return Ok(None);
                    };
                    operands.push(atom);
                }
                emit_prim(op.kind(), operands)?
            }
            RowStep::Reduce { op, input } => {
                let Some(atom) = resolve_operand(input, &locals) else {
                    return Ok(None);
                };
                emit_prim(
                    OpKind::Reduce {
                        op: *op,
                        axis: region.axis,
                        keepdim: true,
                    },
                    vec![atom],
                )?
            }
            RowStep::Reshape { input, shape } => {
                let Some(x) = locals.get(input.index()).copied().flatten() else {
                    return Ok(None);
                };
                b.reshape(x, shape.clone())?
            }
            RowStep::Rope {
                input,
                cos,
                sin,
                rot,
            } => {
                let (Some(x), Some(cos), Some(sin)) = (
                    locals.get(input.index()).copied().flatten(),
                    locals.get(cos.index()).copied().flatten(),
                    locals.get(sin.index()).copied().flatten(),
                ) else {
                    return Ok(None);
                };
                let shape = b.aval(x)?.shape;
                let Some(last) = shape.len().checked_sub(1) else {
                    return Ok(None);
                };
                ops::rope_partial(b, x, cos, sin, shape[last], *rot, last)?
            }
            RowStep::WriteSlice {
                base,
                update,
                index,
                axis,
            } => {
                let (Some(base), Some(update), Some(idx_atom)) = (
                    locals.get(base.index()).copied().flatten(),
                    locals.get(update.index()).copied().flatten(),
                    resolve_operand(index, &locals),
                ) else {
                    return Ok(None);
                };
                emit_prim(
                    OpKind::DynamicUpdateSlice { axis: *axis },
                    vec![Atom::Value(base.id()), Atom::Value(update.id()), idx_atom],
                )?
            }
            RowStep::ScatterRows { base, src, slots } => {
                let (Some(base), Some(src), Some(slots)) = (
                    locals.get(base.index()).copied().flatten(),
                    locals.get(src.index()).copied().flatten(),
                    locals.get(slots.index()).copied().flatten(),
                ) else {
                    return Ok(None);
                };
                b.scatter_update(base, src, slots)?
            }
        };
        locals[n + j] = Some(value);
    }
    Ok(locals.get(region.output.index()).copied().flatten())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::op::{
        AttentionAttrs, ElementwiseBinOp, ElementwiseUnOp, FusedOp, FusedStep, LaneId, LocalId,
        OpClass, RedOp, SampleRule,
    };
    use crate::types::{DType, Scalar};
    use poot_quant::PackedWeight;
    use poot_quant::WeightFormat;

    fn f32(shape: &[usize]) -> TensorType {
        TensorType::f32(shape.to_vec())
    }

    fn typed(shape: &[usize], dtype: DType) -> TensorType {
        TensorType::new(shape.to_vec(), dtype)
    }

    /// The position of `op`'s variant among every `OpKind` variant. Exhaustive with no wildcard, so a
    /// new variant cannot compile until it is placed here, and [`VARIANTS`] then demands a row for it.
    pub(crate) fn variant(op: &OpKind) -> usize {
        match op {
            OpKind::Unary(_) => 0,
            OpKind::Binary(_) => 1,
            OpKind::Select => 2,
            OpKind::Reduce { .. } => 3,
            OpKind::Broadcast { .. } => 4,
            OpKind::Cast { .. } => 5,
            OpKind::Reshape { .. } => 6,
            OpKind::Transpose { .. } => 7,
            OpKind::Slice { .. } => 8,
            OpKind::Concat { .. } => 9,
            OpKind::Iota { .. } => 10,
            OpKind::Gather { .. } => 11,
            OpKind::ScatterUpdate => 12,
            OpKind::MatMul { .. } => 13,
            OpKind::PackedDequant { .. } => 14,
            OpKind::PackedContraction { .. } => 15,
            OpKind::PackedRowGather { .. } => 16,
            OpKind::DenseContraction { .. } => 17,
            OpKind::DenseRowGather { .. } => 18,
            OpKind::ContractionEpilogue { .. } => 19,
            OpKind::ArgTopK { .. } => 20,
            OpKind::IndexedMatMul { .. } => 21,
            OpKind::DynamicUpdateSlice { .. } => 22,
            OpKind::Fused(_) => 23,
            OpKind::FusedRow(_) => 24,
            OpKind::Attention(_) => 25,
            OpKind::Rope { .. } => 26,
            OpKind::Scan(_) => 31,
            OpKind::BlockTopK(_) => 33,
            OpKind::SelectedAttention(_) => 34,
            OpKind::GroupedDenseContraction { .. } => 32,
            OpKind::AllReduce { .. } => 27,
            OpKind::AllGather { .. } => 28,
            OpKind::RandomUniform { .. } => 29,
            OpKind::SampleToken { .. } => 30,
            OpKind::ExpertGroup { .. } => 35,
            OpKind::SideOutput { .. } => 36,
            OpKind::StableRank(_) => 37,
            OpKind::SiblingContraction { .. } => 38,
            OpKind::QuantizeActivationQ8_1 => 39,
        }
    }

    pub(crate) const VARIANTS: usize = 40;

    /// The epilogue region `(head + bias) + residual`: local 0 the head result, 1 the bias, 2 the residual.
    fn bias_residual_region() -> FusedRegion {
        FusedRegion {
            n_inputs: 3,
            steps: vec![
                FusedStep {
                    op: FusedOp::Binary(ElementwiseBinOp::Add),
                    inputs: vec![
                        FusedOperand::Local(LocalId::new(0)),
                        FusedOperand::Local(LocalId::new(1)),
                    ],
                },
                FusedStep {
                    op: FusedOp::Binary(ElementwiseBinOp::Add),
                    inputs: vec![
                        FusedOperand::Local(LocalId::new(3)),
                        FusedOperand::Local(LocalId::new(2)),
                    ],
                },
            ],
            output: LocalId::new(4),
            pack: Vec::new(),
        }
    }

    /// One instance of every `OpKind` variant over canonical operand types (each row types under
    /// `infer`), the composites in each form the evaluator meets (prefill with and without softcap, a
    /// partial rope, an F32 and an I32 pack-lane region).
    pub(crate) fn canonical_rows() -> Vec<(OpKind, Vec<TensorType>)> {
        let packed = PackedWeight::try_new(WeightFormat::E2m1Row32, [4, 32]).unwrap();
        let sources: Vec<TensorType> = packed
            .sources()
            .iter()
            .map(|role| typed(&packed.source_shape(*role), DType::I8))
            .collect();
        let with_sources = |mut operands: Vec<TensorType>, before: bool| {
            if before {
                operands.splice(0..0, sources.iter().cloned());
            } else {
                operands.extend(sources.iter().cloned());
            }
            operands
        };
        let local = |index: usize| FusedOperand::Local(LocalId::new(index));
        let step = |op, inputs| FusedStep { op, inputs };
        let f32_region = FusedRegion {
            n_inputs: 2,
            steps: vec![
                step(FusedOp::Unary(ElementwiseUnOp::Exp), vec![local(0)]),
                step(
                    FusedOp::Binary(ElementwiseBinOp::Add),
                    vec![local(2), FusedOperand::Lit(Scalar::F32(1.0))],
                ),
                step(
                    FusedOp::Binary(ElementwiseBinOp::Div),
                    vec![local(1), local(3)],
                ),
            ],
            output: LocalId::new(4),
            pack: Vec::new(),
        };
        let lane = |lane| FusedOperand::PackLane {
            input: LocalId::new(0),
            lane: LaneId::new(lane),
        };
        let i32_region = FusedRegion {
            n_inputs: 1,
            steps: vec![
                step(
                    FusedOp::Binary(ElementwiseBinOp::Add),
                    vec![lane(0), lane(1)],
                ),
                step(FusedOp::Unary(ElementwiseUnOp::Not), vec![local(1)]),
            ],
            output: LocalId::new(2),
            pack: vec![LocalId::new(1), LocalId::new(2)],
        };
        let softmax = RowRegion {
            n_inputs: 1,
            axis: 1,
            steps: vec![
                RowStep::Reduce {
                    op: RedOp::Max,
                    input: local(0),
                },
                RowStep::Pointwise {
                    op: FusedOp::Binary(ElementwiseBinOp::Sub),
                    inputs: vec![local(0), local(1)],
                },
                RowStep::Pointwise {
                    op: FusedOp::Unary(ElementwiseUnOp::Exp),
                    inputs: vec![local(2)],
                },
                RowStep::Reduce {
                    op: RedOp::Sum,
                    input: local(3),
                },
                RowStep::Pointwise {
                    op: FusedOp::Binary(ElementwiseBinOp::Div),
                    inputs: vec![local(3), local(4)],
                },
            ],
            output: LocalId::new(5),
            side_outputs: Vec::new(),
        };
        let i32 = DType::I32;
        let decode = vec![
            f32(&[1, 4, 1, 8]),
            f32(&[1, 2, 6, 8]),
            f32(&[1, 2, 6, 8]),
            f32(&[1, 1, 1, 6]),
        ];
        let prefill = vec![
            f32(&[1, 4, 5, 8]),
            f32(&[1, 2, 5, 8]),
            f32(&[1, 2, 5, 8]),
            f32(&[1, 4, 5, 5]),
        ];
        vec![
            (OpKind::Unary(ElementwiseUnOp::Neg), vec![f32(&[2, 3])]),
            (
                OpKind::Binary(ElementwiseBinOp::Add),
                vec![f32(&[2, 3]), f32(&[3])],
            ),
            (
                OpKind::Select,
                vec![typed(&[2], i32), typed(&[2], i32), typed(&[2], i32)],
            ),
            (OpKind::Select, vec![typed(&[2], i32), f32(&[2]), f32(&[2])]),
            (
                OpKind::Reduce {
                    op: RedOp::Sum,
                    axis: 1,
                    keepdim: true,
                },
                vec![f32(&[2, 3])],
            ),
            (OpKind::Broadcast { shape: vec![2, 3] }, vec![f32(&[1, 3])]),
            (OpKind::Cast { to: DType::BF16 }, vec![f32(&[2])]),
            (OpKind::Reshape { shape: vec![3, 2] }, vec![f32(&[2, 3])]),
            (OpKind::Transpose { perm: vec![1, 0] }, vec![f32(&[2, 3])]),
            (
                OpKind::Slice {
                    axis: 1,
                    start: 0,
                    end: 2,
                },
                vec![f32(&[2, 3])],
            ),
            (OpKind::Concat { axis: 0 }, vec![f32(&[2, 3]), f32(&[1, 3])]),
            (
                OpKind::Iota {
                    len: 4,
                    dtype: DType::F32,
                },
                Vec::new(),
            ),
            (
                OpKind::Gather { axis: 0 },
                vec![f32(&[4, 3]), typed(&[2], i32)],
            ),
            (
                OpKind::ScatterUpdate,
                vec![f32(&[4, 3]), f32(&[2, 3]), typed(&[2], i32)],
            ),
            (OpKind::matmul(), vec![f32(&[2, 3]), f32(&[3, 4])]),
            (
                OpKind::PackedDequant { descriptor: packed },
                with_sources(Vec::new(), false),
            ),
            (
                OpKind::PackedContraction {
                    descriptor: packed,
                    rows: ContractionRows::Blocks(1),
                    precision: crate::precision::OperandPrecision::Exact,
                },
                with_sources(vec![f32(&[2, 32])], false),
            ),
            (
                OpKind::PackedContraction {
                    descriptor: packed,
                    rows: ContractionRows::Blocks(2),
                    precision: crate::precision::OperandPrecision::Exact,
                },
                with_sources(vec![f32(&[2, 3, 32])], false),
            ),
            (
                OpKind::PackedContraction {
                    descriptor: PackedWeight::try_new(WeightFormat::Q4_0, [4, 32]).unwrap(),
                    rows: ContractionRows::Blocks(1),
                    precision: crate::precision::OperandPrecision::QuantizedActivation(
                        crate::precision::ActivationQuant::Q8_1,
                    ),
                },
                {
                    let q4 = PackedWeight::try_new(WeightFormat::Q4_0, [4, 32]).unwrap();
                    let mut ops = vec![typed(&[2, crate::precision::q8_1_row_words(32)], i32)];
                    ops.extend(
                        packed_source_constants("q4", q4)
                            .into_iter()
                            .map(|(_, ty)| ty),
                    );
                    ops
                },
            ),
            (OpKind::QuantizeActivationQ8_1, vec![f32(&[2, 32])]),
            (
                OpKind::PackedRowGather { descriptor: packed },
                with_sources(vec![typed(&[2], i32)], true),
            ),
            (
                OpKind::DenseContraction {
                    weight: DType::BF16,
                    precision: crate::precision::OperandPrecision::Exact,
                },
                vec![f32(&[2, 4]), typed(&[3, 4], DType::BF16)],
            ),
            (
                OpKind::DenseContraction {
                    weight: DType::F32,
                    precision: crate::precision::OperandPrecision::Exact,
                },
                vec![f32(&[2, 3, 4]), f32(&[5, 4])],
            ),
            (
                OpKind::DenseContraction {
                    weight: DType::F16,
                    precision: crate::precision::OperandPrecision::Exact,
                },
                vec![f32(&[2, 4]), typed(&[3, 4], DType::F16)],
            ),
            (
                OpKind::GroupedDenseContraction {
                    weight: DType::BF16,
                    groups: 2,
                    precision: crate::precision::OperandPrecision::Exact,
                },
                vec![f32(&[2, 3, 4]), typed(&[10, 4], DType::BF16)],
            ),
            (
                OpKind::DenseRowGather {
                    source: DType::BF16,
                },
                vec![typed(&[5, 4], DType::BF16), typed(&[2], i32)],
            ),
            (
                OpKind::DenseRowGather {
                    source: DType::E4M3FN,
                },
                vec![typed(&[5, 4], DType::E4M3FN), typed(&[2, 3], i32)],
            ),
            (
                OpKind::ContractionEpilogue {
                    head: ContractionHead::MatMul {
                        precision: crate::precision::OperandPrecision::Exact,
                    },
                    prologue: None,
                    region: bias_residual_region(),
                },
                vec![f32(&[2, 3]), f32(&[3, 4]), f32(&[4]), f32(&[2, 4])],
            ),
            (
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense {
                        weight: DType::BF16,
                    },
                    prologue: None,
                    output: SiblingOutput::Separate {
                        epilogues: vec![
                            Some(FusedRegion {
                                n_inputs: 2,
                                steps: vec![step(
                                    FusedOp::Binary(ElementwiseBinOp::Add),
                                    vec![local(0), local(1)],
                                )],
                                output: LocalId::new(2),
                                pack: Vec::new(),
                            }),
                            None,
                        ],
                    },
                    precision: crate::precision::OperandPrecision::Exact,
                },
                vec![
                    f32(&[1, 4]),
                    typed(&[3, 4], DType::BF16),
                    typed(&[5, 4], DType::BF16),
                    f32(&[3]),
                ],
            ),
            (
                OpKind::SiblingContraction {
                    kind: SiblingKind::Packed {
                        descriptors: vec![packed, packed],
                    },
                    prologue: None,
                    output: SiblingOutput::Combined {
                        siblings: 2,
                        region: f32_region.clone(),
                    },
                    precision: crate::precision::OperandPrecision::Exact,
                },
                {
                    let mut ops = vec![f32(&[1, 32])];
                    ops.extend(sources.iter().cloned());
                    ops.extend(sources.iter().cloned());
                    ops
                },
            ),
            (OpKind::ArgTopK { k: 2 }, vec![f32(&[2, 5])]),
            (
                OpKind::ExpertGroup {
                    experts: 4,
                    block: 2,
                },
                vec![typed(&[6], i32)],
            ),
            (
                OpKind::indexed_matmul(),
                vec![f32(&[2, 3]), f32(&[4, 3, 5]), typed(&[2], i32)],
            ),
            (
                OpKind::DynamicUpdateSlice { axis: 0 },
                vec![f32(&[4, 3]), f32(&[1, 3]), typed(&[], i32)],
            ),
            (OpKind::Fused(f32_region), vec![f32(&[3, 4]), f32(&[3, 4])]),
            (OpKind::Fused(i32_region), vec![typed(&[3, 2], i32)]),
            (OpKind::FusedRow(softmax), vec![f32(&[3, 7])]),
            (
                OpKind::SideOutput {
                    index: 0,
                    ty: f32(&[3, 1]),
                },
                vec![f32(&[3, 7])],
            ),
            (OpKind::Attention(AttentionAttrs::new(2, 0.5, None)), decode),
            (
                OpKind::Attention(AttentionAttrs::new(2, 0.5, None)),
                prefill.clone(),
            ),
            (
                OpKind::Attention(AttentionAttrs::new(2, 0.5, Some(30.0))),
                prefill,
            ),
            (
                // A per-head sink: the `[Hq]` logits are the last operand.
                OpKind::Attention(AttentionAttrs {
                    sink: crate::op::SinkOperand::PerHead,
                    ..AttentionAttrs::new(2, 0.5, None)
                }),
                vec![
                    f32(&[2, 4, 1, 8]),
                    f32(&[2, 2, 6, 8]),
                    f32(&[2, 2, 6, 8]),
                    f32(&[2, 1, 1, 6]),
                    f32(&[4]),
                ],
            ),
            (
                // A windowed causal mask: the fourth operand is the `[B, Lq]` I32 positions.
                OpKind::Attention(AttentionAttrs {
                    mask: MaskOperand::Causal { window: Some(3) },
                    ..AttentionAttrs::new(2, 0.5, None)
                }),
                vec![
                    f32(&[2, 4, 1, 8]),
                    f32(&[2, 2, 6, 8]),
                    f32(&[2, 2, 6, 8]),
                    typed(&[2, 1], i32),
                ],
            ),
            (
                // A paged key: two `[S, Hkv, D]` pools read through the `[B, Lk / block]` block table.
                OpKind::Attention(AttentionAttrs {
                    key: KeyLayout::Paged {
                        block: std::num::NonZeroUsize::new(2).unwrap(),
                    },
                    ..AttentionAttrs::new(2, 0.5, None)
                }),
                vec![
                    f32(&[2, 4, 1, 8]),
                    f32(&[9, 2, 8]),
                    f32(&[9, 2, 8]),
                    f32(&[2, 1, 1, 6]),
                    typed(&[2, 3], i32),
                ],
            ),
            (
                OpKind::Rope { rot: 8 },
                vec![f32(&[1, 2, 3, 8]), f32(&[3, 8]), f32(&[3, 8])],
            ),
            (
                OpKind::Rope { rot: 4 },
                vec![f32(&[1, 2, 3, 8]), f32(&[3, 4]), f32(&[3, 4])],
            ),
            (
                OpKind::Scan(crate::op::ScanAttrs::new(ScanFamily::DeltaRule, 4)),
                vec![
                    f32(&[1, 2, 6, 3]),
                    f32(&[1, 2, 6, 3]),
                    f32(&[1, 2, 6, 3]),
                    f32(&[1, 2, 6, 1]),
                    f32(&[1, 2, 6, 1]),
                    f32(&[1, 2, 3, 3]),
                ],
            ),
            (
                OpKind::Scan(crate::op::ScanAttrs::new(ScanFamily::Ssd, 4)),
                vec![
                    f32(&[1, 2, 7, 3]),
                    f32(&[1, 2, 7, 5]),
                    f32(&[1, 2, 7, 5]),
                    f32(&[1, 2, 7, 1]),
                    f32(&[1, 2, 1, 1]),
                    f32(&[1, 2, 1, 1]),
                    f32(&[1, 2, 5, 3]),
                ],
            ),
            (
                OpKind::SelectedAttention(crate::op::SelectedAttentionAttrs {
                    n_rep: 2,
                    scale: 0.5,
                    softcap: None,
                    ratio: 2,
                    k: 2,
                    key: KeyLayout::Single,
                    precision: crate::precision::OperandPrecision::Exact,
                }),
                vec![
                    f32(&[2, 4, 1, 8]),
                    f32(&[2, 2, 6, 8]),
                    f32(&[2, 2, 6, 8]),
                    typed(&[2, 1, 1, 2], i32),
                    typed(&[2, 1], i32),
                ],
            ),
            (
                OpKind::SelectedAttention(crate::op::SelectedAttentionAttrs {
                    n_rep: 2,
                    scale: 0.5,
                    softcap: None,
                    ratio: 2,
                    k: 2,
                    key: KeyLayout::Paged {
                        block: std::num::NonZeroUsize::new(2).unwrap(),
                    },
                    precision: crate::precision::OperandPrecision::Exact,
                }),
                vec![
                    f32(&[2, 4, 1, 8]),
                    f32(&[8, 2, 8]),
                    f32(&[8, 2, 8]),
                    typed(&[2, 1, 1, 2], i32),
                    typed(&[2, 1], i32),
                    typed(&[2, 3], i32),
                ],
            ),
            (
                OpKind::BlockTopK(crate::op::BlockTopKAttrs { ratio: 2, k: 3 }),
                vec![f32(&[2, 1, 3, 6]), typed(&[2, 3], i32)],
            ),
            (
                OpKind::StableRank(crate::op::StableRankAttrs::new(false)),
                vec![f32(&[2, 5])],
            ),
            (
                OpKind::StableRank(crate::op::StableRankAttrs::new(true)),
                vec![f32(&[2, 5]), f32(&[2, 5])],
            ),
            (
                OpKind::AllReduce {
                    op: RedOp::Sum,
                    axis: 0,
                },
                vec![f32(&[2])],
            ),
            (
                OpKind::AllGather {
                    axis: 0,
                    world: std::num::NonZeroU32::MIN,
                },
                vec![f32(&[2])],
            ),
            (OpKind::RandomUniform { cols: 4 }, vec![typed(&[2], i32)]),
            (
                OpKind::SampleToken {
                    rule: SampleRule::Greedy,
                },
                vec![f32(&[2, 5])],
            ),
        ]
    }

    /// Card 556 SC-004: for every `OpKind` variant, `class() == Composite` exactly when `decompose`
    /// returns `Some` for the variant's canonical operand types, and a composite's decomposition is
    /// primitive equations that compute the composite's declared type from one placeholder per
    /// operand. The class is a property of the op, not of which producer built the equation: these
    /// rows build no graph at all.
    #[test]
    fn class_is_composite_exactly_when_decompose_is_some() {
        let rows = canonical_rows();
        let mut covered = [false; VARIANTS];
        for (op, operands) in &rows {
            covered[variant(op)] = true;
            let declared = op.infer(operands).unwrap_or_else(|error| {
                panic!("{}: canonical operands must type: {error}", op.name())
            });
            let decomposition = decompose(op, operands, TraceLimits::for_tests()).unwrap();
            assert_eq!(
                op.class() == OpClass::Composite,
                decomposition.is_some(),
                "{}: class() is {:?} but decompose() is {}",
                op.name(),
                op.class(),
                if decomposition.is_some() {
                    "Some"
                } else {
                    "None"
                }
            );
            if let Some(decomposition) = decomposition {
                let graph = &decomposition.graph;
                assert_eq!(graph.aval(graph.result()), &declared, "{}", op.name());
                assert_eq!(
                    decomposition.operands.len(),
                    operands.len(),
                    "{}",
                    op.name()
                );
                for (placeholder, operand) in decomposition.operands.iter().zip(operands) {
                    assert_eq!(graph.aval(*placeholder), operand, "{}", op.name());
                }
                assert!(
                    graph
                        .eqns()
                        .iter()
                        .all(|eqn| eqn.op.class() == OpClass::Primitive),
                    "{}: a decomposition is primitive equations",
                    op.name()
                );
            }
        }
        let missing: Vec<usize> = (0..VARIANTS).filter(|&index| !covered[index]).collect();
        assert!(
            missing.is_empty(),
            "variants with no canonical row: {missing:?}"
        );
    }

    /// A composite whose operands do not type has no decomposition, rather than a panic in the
    /// tracer: the evaluator turns that into a typed refusal.
    #[test]
    fn an_ill_typed_composite_has_no_decomposition() {
        let rope = OpKind::Rope { rot: 4 };
        assert!(
            decompose(
                &rope,
                &[f32(&[1, 2, 3, 8]), f32(&[3, 6]), f32(&[3, 6])],
                TraceLimits::for_tests()
            )
            .unwrap()
            .is_none()
        );
        let i32_rope = [
            typed(&[3, 8], DType::I32),
            typed(&[3, 4], DType::I32),
            typed(&[3, 4], DType::I32),
        ];
        assert!(
            decompose(&rope, &i32_rope, TraceLimits::for_tests())
                .unwrap()
                .is_none()
        );
        // A bias of width 5 does not broadcast against the head's `[2, 4]` result.
        let epilogue = OpKind::ContractionEpilogue {
            head: ContractionHead::MatMul {
                precision: crate::precision::OperandPrecision::Exact,
            },
            prologue: None,
            region: bias_residual_region(),
        };
        let wide_bias = [f32(&[2, 3]), f32(&[3, 4]), f32(&[5]), f32(&[2, 4])];
        assert!(
            decompose(&epilogue, &wide_bias, TraceLimits::for_tests())
                .unwrap()
                .is_none()
        );
    }
}
