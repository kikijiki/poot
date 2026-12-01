//! The Intel NPU (VPU) arm of the planner (POOT-1159, design npu-targets-1093 sections 4.1 and 4.7).
//!
//! An Intel NPU runs whole graphs a vendor compiler builds, so an equation does not lower to a `Body`: it
//! lowers to one OpenVINO opset op ([`VpuOp`]) with the same semantics, and a region of such equations is
//! one vendor-compiled graph. Support is still decided per equation, here, with typed refusals that name
//! the equation (ADR-0104): [`lower_eqn`] is the one table, and [`plan_vpu_region`] only assembles the
//! lowered equations into a [`VpuRegion`] for `poot-codegen`'s emitter. Nothing here recognizes a composite
//! (attention stays its primitives and the vendor compiler fuses what it can): a recognizer would be a second
//! semantic definition of the op.
//!
//! Numerics (POOT-1178, POOT-ADR-0103). An Intel NPU computes in FP16, and a vendor compiler handed an F32
//! graph narrows it silently. Poot makes that step its own: when the target records a
//! [`NarrowingContract`](poot_target::NarrowingContract), [`narrow_to_device_precision`] rewrites the graph over F16
//! values with a `Cast` to F16 at each F32 region input and one back to F32 at each F32 result, and the
//! contract bounds the error of the region as a whole against its F32 evaluation (interior values are not
//! converted op by op: the graph's F16 types describe the region's interface, and the interior precision is the
//! vendor compiler's at the pinned version, see `NarrowingContract`). The
//! casts are graph equations, so the program's published numerics class carries the narrowing. With no contract an F32 equation is refused
//! with [`Capability::NarrowingContract`], and BF16 or F64 arithmetic, which no contract covers, with
//! [`Capability::Arithmetic`]. Data movement is bit exact in any width the device carries.

use std::collections::{HashMap, HashSet};

use crate::{VpuElem, VpuInput, VpuNode, VpuOp, VpuRegion, VpuScalar, VpuTensor, VpuValue};
use poot_graph_ir::op::{ElementwiseBinOp, ElementwiseUnOp, RedOp};
use poot_graph_ir::{
    Atom, EditError, Eqn, Graph, IndexRange, OpKind, Scalar, Slot, Storage, TensorType, ValueId,
    ValueMeta,
};
use poot_graph_plan::{Capability, NpuRegionRefusal, Region, StorageGap};
use poot_target::{VpuCaps, VpuTargetId};
use poot_tensor::DType;

/// Every equation of `graph` the Intel NPU `caps` refuses, in program order, each with its typed refusal.
/// [`plan_vpu_region`] stops at the first refusal; this plans every equation on its own, so a caller sees
/// the whole list of what stands between a graph and the NPU (the first refusal alone hides every other
/// op class). The graph is the one `compile` plans: narrowed first under a target's contract.
///
/// # Errors
///
/// A planning failure that is not a refusal.
#[cfg(any(test, feature = "test-support"))]
pub fn vpu_refusals(
    graph: &Graph,
    caps: &VpuCaps,
) -> Result<Vec<poot_graph_plan::Refusal>, poot_graph_plan::PlanError> {
    use poot_graph_plan::{NpuTarget, PlanError, Target, plan_eqn_choice};

    let narrowed =
        narrow_to_device_precision(graph, caps).expect("narrowing a valid graph is a valid graph");
    let graph = &narrowed;
    let target = Target::Npu(NpuTarget::Vpu {
        target: caps.target,
        caps: *caps,
    });
    let npu = crate::npu_lowering();
    let mut refused = Vec::new();
    for eqn in graph.eqns() {
        match plan_eqn_choice(
            graph,
            eqn,
            &target,
            &HashMap::new(),
            &poot_graph_plan::test_support::roomy_body_limits(),
            Some(npu.lowering()),
        ) {
            Ok(_) => {}
            Err(PlanError::Refused(refusal)) => refused.push(*refusal),
            Err(other) => return Err(other),
        }
    }
    Ok(refused)
}

/// The float width a VPU part computes in natively. An equation in a wider float is a narrowing of its
/// semantics, not a schedule reassociation, so the lowering computes it narrower only inside a region that
/// carries a [`NarrowingContract`](poot_target::NarrowingContract), and refuses it otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VpuArithmetic {
    /// IEEE binary16 arithmetic (NPU4). F32 and BF16 arithmetic is not native.
    F16,
}

/// What `target` computes in natively (a property of the part, not measured): a closed match, so a new part
/// forces its arithmetic to be stated.
const fn arithmetic(target: VpuTargetId) -> VpuArithmetic {
    match target {
        VpuTargetId::Npu4 => VpuArithmetic::F16,
    }
}

/// The VPU element type of `dtype`, if the device carries it.
const fn elem_of(dtype: DType) -> Option<VpuElem> {
    match dtype {
        DType::F16 => Some(VpuElem::F16),
        DType::F32 => Some(VpuElem::F32),
        DType::I32 => Some(VpuElem::I32),
        _ => None,
    }
}

/// Whether the target computes `dtype` values. An F32 value is not computed: [`narrow_to_device_precision`]
/// has already made every F32 value of a contract-carrying target an F16 one, so an F32 equation that
/// reaches the planner has no contract.
fn computes(caps: &VpuCaps, dtype: DType) -> Result<(), Capability> {
    match (arithmetic(caps.target), dtype) {
        (VpuArithmetic::F16, DType::F16) => Ok(()),
        (VpuArithmetic::F16, DType::F32) => Err(Capability::NarrowingContract { dtype }),
        (VpuArithmetic::F16, DType::BF16 | DType::F64) => Err(Capability::Arithmetic { dtype }),
        (VpuArithmetic::F16, _) => Err(Capability::DtypeLowering),
    }
}

/// The largest integer below which every integer is exact in FP16 (11 significand bits).
const F16_EXACT_INTEGERS: u32 = 2048;

/// The integers FP16 holds exactly, `[-2048, 2048]`: the range a declared integer must be inside for its
/// conversion to FP16 to be exact.
fn f16_exact_integers() -> IndexRange {
    let limit = i64::from(F16_EXACT_INTEGERS);
    IndexRange::new(-limit, limit + 1).expect("a non-empty range of i32 words")
}

/// One operand of a lowered equation: a value, or a scalar constant the region defines for it.
pub(crate) enum LoweredOperand {
    Value(ValueId),
    Scalar(VpuScalar),
}

/// One lowered equation: its opset op, the operands it reads and the type of the value it defines.
pub(crate) struct Lowered {
    op: VpuOp,
    operands: Vec<LoweredOperand>,
    out: VpuTensor,
}

/// An inline literal's value as the float it takes part in arithmetic as.
fn literal_value(scalar: Scalar) -> f32 {
    match scalar {
        Scalar::F32(value) => value,
        Scalar::I32(value) => value as f32,
    }
}

/// The constant an inline literal lowers to when it takes part in arithmetic in `dtype`: the value rounded
/// to the device's arithmetic width. A literal the width cannot hold is refused, not rounded to infinity, and a
/// NaN literal is refused. (The saturation of a mask sentinel is not here: [`narrow_to_device_precision`]
/// brings it into range in the graph.)
fn arithmetic_scalar(scalar: Scalar, dtype: DType) -> Result<VpuScalar, Capability> {
    let value = literal_value(scalar);
    match dtype {
        DType::F16 => {
            let bits = poot_tensor::float::f32_to_f16(value);
            if !value.is_nan()
                && poot_tensor::float::f16_to_f32(bits).is_finite() == value.is_finite()
            {
                Ok(VpuScalar::F16(bits))
            } else {
                Err(Capability::DtypeLowering)
            }
        }
        DType::F32 => Ok(VpuScalar::F32(value.to_bits())),
        _ => Err(Capability::DtypeLowering),
    }
}

/// The constant an inline literal lowers to when it only moves (an index): its own value and dtype.
fn carried_scalar(scalar: Scalar) -> VpuScalar {
    match scalar {
        Scalar::F32(value) => VpuScalar::F32(value.to_bits()),
        Scalar::I32(value) => VpuScalar::I32(value),
    }
}

/// One equation's lowering, or the capability the target lacks for it.
pub(crate) fn lower_eqn(g: &Graph, eqn: &Eqn, caps: &VpuCaps) -> Result<Lowered, Capability> {
    let out = g.aval(eqn.out);
    let out_elem = elem_of(out.dtype);
    let operand_dtype = |operand: &Atom| match operand {
        Atom::Value(id) => g.aval(*id).dtype,
        Atom::Lit(scalar) => scalar.dtype(),
    };
    let tensor = |elem: Option<VpuElem>| {
        elem.map(|elem| VpuTensor {
            elem,
            shape: out.shape.clone(),
        })
        .ok_or(Capability::DtypeLowering)
    };
    // Arithmetic: the output and every value operand compute natively or narrowed under the contract; a
    // literal takes the width the output has inside the region.
    let arithmetic = |op: VpuOp| -> Result<Lowered, Capability> {
        for dtype in eqn
            .inputs
            .iter()
            .filter_map(|operand| match operand {
                Atom::Value(id) => Some(g.aval(*id).dtype),
                Atom::Lit(_) => None,
            })
            .chain([out.dtype])
        {
            computes(caps, dtype)?;
        }
        // The contract's range holds for every literal of a narrowed equation but those of an additive one, which
        // `narrow_to_device_precision` brought into range on purpose (a finite magnitude past it is a mask
        // sentinel; `arithmetic_scalar` refuses a NaN): anything else past the range would narrow to infinity.
        let additive = matches!(op, VpuOp::Add | VpuOp::Subtract);
        if let Some(contract) = caps.narrowing.filter(|_| !additive) {
            for operand in &eqn.inputs {
                if let Atom::Lit(scalar) = operand
                    && !contract.admits(literal_value(*scalar))
                {
                    return Err(Capability::NarrowingRange { dtype: DType::F32 });
                }
            }
        }
        let operands = eqn
            .inputs
            .iter()
            .map(|operand| match operand {
                Atom::Value(id) => Ok(LoweredOperand::Value(*id)),
                Atom::Lit(scalar) => {
                    arithmetic_scalar(*scalar, out.dtype).map(LoweredOperand::Scalar)
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(Lowered {
            op,
            operands,
            out: tensor(out_elem)?,
        })
    };
    // Data movement: bit exact, in any width the device carries; a literal keeps its own value and dtype.
    let movement = |op: VpuOp| -> Result<Lowered, Capability> {
        for operand in &eqn.inputs {
            if elem_of(operand_dtype(operand)).is_none() {
                return Err(Capability::DtypeLowering);
            }
        }
        let operands = eqn
            .inputs
            .iter()
            .map(|operand| match operand {
                Atom::Value(id) => LoweredOperand::Value(*id),
                Atom::Lit(scalar) => LoweredOperand::Scalar(carried_scalar(*scalar)),
            })
            .collect();
        Ok(Lowered {
            op,
            operands,
            out: tensor(out_elem)?,
        })
    };
    let Some((op, class)) = opset_op(&eqn.op) else {
        return Err(unsupported(&eqn.op));
    };
    match class {
        OpClass::Arithmetic => arithmetic(op),
        OpClass::Movement => movement(op),
        OpClass::Convert => {
            // F16 <-> F32 only: a conversion through an integer or BF16 changes the value. Inside a narrowed
            // region both sides are F16 and the conversion is the identity the contract already covers. An
            // integer source is refused with its reason unless the graph declares a range for it inside FP16's
            // exact integers (`[-2048, 2048]`): a position slot is declared below the cache capacity, which makes
            // the cast exact, and a value with no declared range is not bounded by anything the planner reads.
            let source = operand_dtype(&eqn.inputs[0]);
            let exact = match &eqn.inputs[0] {
                Atom::Value(id) => g
                    .meta(*id)
                    .range()
                    .is_some_and(|r| r.within(&f16_exact_integers())),
                Atom::Lit(_) => false,
            };
            if source == DType::I32 && out.dtype == DType::F16 {
                if !exact {
                    return Err(Capability::IntegerToFloat {
                        to: out.dtype,
                        exact_limit: F16_EXACT_INTEGERS,
                    });
                }
                return movement(op);
            }
            let float = |dtype| matches!(dtype, DType::F16 | DType::F32);
            if !float(operand_dtype(&eqn.inputs[0])) || !float(out.dtype) {
                return Err(Capability::DtypeLowering);
            }
            movement(op)
        }
    }
}

/// How an opset op's dtypes are checked.
enum OpClass {
    /// Computes in the device's arithmetic width: the output and every operand must be native.
    Arithmetic,
    /// Moves bits: any width the device carries.
    Movement,
    /// A `Convert`: between F16 and F32.
    Convert,
}

/// The one opset op `op` lowers to, if the table has one. The ops are the design's primitive list; anything
/// else is refused by [`unsupported`], never approximated.
fn opset_op(op: &OpKind) -> Option<(VpuOp, OpClass)> {
    Some(match op {
        OpKind::Binary(ElementwiseBinOp::Add) => (VpuOp::Add, OpClass::Arithmetic),
        OpKind::Binary(ElementwiseBinOp::Sub) => (VpuOp::Subtract, OpClass::Arithmetic),
        OpKind::Binary(ElementwiseBinOp::Mul) => (VpuOp::Multiply, OpClass::Arithmetic),
        OpKind::Binary(ElementwiseBinOp::Div) => (VpuOp::Divide, OpClass::Arithmetic),
        OpKind::Binary(ElementwiseBinOp::Max) => (VpuOp::Maximum, OpClass::Arithmetic),
        OpKind::Binary(ElementwiseBinOp::Ge) => (VpuOp::GreaterEqual, OpClass::Arithmetic),
        OpKind::Unary(ElementwiseUnOp::Exp) => (VpuOp::Exp, OpClass::Arithmetic),
        OpKind::Unary(ElementwiseUnOp::Neg) => (VpuOp::Negative, OpClass::Arithmetic),
        OpKind::Unary(ElementwiseUnOp::Sqrt) => (VpuOp::Sqrt, OpClass::Arithmetic),
        OpKind::Reduce {
            op: RedOp::Sum,
            axis,
            keepdim,
        } => (
            VpuOp::ReduceSum {
                axis: *axis,
                keepdim: *keepdim,
            },
            OpClass::Arithmetic,
        ),
        OpKind::Reduce {
            op: RedOp::Max,
            axis,
            keepdim,
        } => (
            VpuOp::ReduceMax {
                axis: *axis,
                keepdim: *keepdim,
            },
            OpClass::Arithmetic,
        ),
        OpKind::MatMul { .. } => (VpuOp::MatMul, OpClass::Arithmetic),
        OpKind::Gather { axis } => (VpuOp::Gather { axis: *axis }, OpClass::Movement),
        OpKind::DynamicUpdateSlice { axis } => {
            (VpuOp::DynamicUpdateSlice { axis: *axis }, OpClass::Movement)
        }
        OpKind::Iota { len, .. } => (VpuOp::Iota { len: *len }, OpClass::Movement),
        OpKind::Reshape { .. } => (VpuOp::Reshape, OpClass::Movement),
        OpKind::Transpose { perm } => (VpuOp::Transpose { perm: perm.clone() }, OpClass::Movement),
        OpKind::Broadcast { .. } => (VpuOp::Broadcast, OpClass::Movement),
        OpKind::Slice { axis, start, end } => (
            VpuOp::Slice {
                axis: *axis,
                start: *start,
                end: *end,
            },
            OpClass::Movement,
        ),
        OpKind::Concat { axis } => (VpuOp::Concat { axis: *axis }, OpClass::Movement),
        OpKind::Cast { .. } => (VpuOp::Convert, OpClass::Convert),
        _ => return None,
    })
}

/// Why an op [`opset_op`] has no lowering for is refused. Exhaustive over `OpKind`, so a new variant fails to
/// compile until it is assigned one.
fn unsupported(op: &OpKind) -> Capability {
    match op {
        // A collective is a cut between stage programs on every target.
        OpKind::AllReduce { .. } | OpKind::AllGather { .. } => Capability::CollectiveInStage,
        OpKind::Iota { .. }
        | OpKind::Binary(_)
        | OpKind::Select
        | OpKind::Unary(_)
        | OpKind::Rope { .. }
        | OpKind::Reduce { .. }
        | OpKind::Fused(_)
        | OpKind::FusedRow(_)
        | OpKind::SideOutput { .. }
        | OpKind::PackedDequant { .. }
        | OpKind::PackedContraction { .. }
        | OpKind::PackedRowGather { .. }
        | OpKind::ContractionEpilogue { .. }
        | OpKind::DenseContraction { .. }
        | OpKind::GroupedDenseContraction { .. }
        | OpKind::DenseRowGather { .. }
        | OpKind::IndexedMatMul { .. }
        | OpKind::ArgTopK { .. }
        | OpKind::ExpertGroup { .. }
        | OpKind::MatMul { .. }
        | OpKind::Attention(_)
        | OpKind::SelectedAttention(_)
        | OpKind::Scan(_)
        | OpKind::BlockTopK(_)
        | OpKind::StableRank(_)
        | OpKind::Cast { .. }
        | OpKind::RandomUniform { .. }
        | OpKind::SampleToken { .. }
        | OpKind::ScatterUpdate
        | OpKind::Transpose { .. }
        | OpKind::Slice { .. }
        | OpKind::Concat { .. }
        | OpKind::Gather { .. }
        | OpKind::Broadcast { .. }
        | OpKind::Reshape { .. }
        | OpKind::DynamicUpdateSlice { .. } => Capability::VpuOpset,
    }
}

/// Plans every equation of `graph` for the Intel NPU `caps` and assembles them into one region: the graph's
/// equations in program order, every value defined outside them a runtime argument (the values
/// `package` (in `poot-graph-plan`) reads from outside the whole graph: weights, activations and state, in order
/// of first use), and the values the graph publishes or nothing reads its results. The argument and result
/// lists are the program's one [`Region`]'s, so the artifact's ABI and the engine's bindings
/// are the same lists by construction.
///
/// # Errors
///
/// [`NpuRegionRefusal::StepWidth`] for a step of a width the device is not configured for,
/// [`NpuRegionRefusal::Eqn`] for the first equation the table refuses, or [`NpuRegionRefusal::Argument`] when a
/// region argument has a dtype the device does not carry.
pub(crate) fn plan_vpu_region(
    graph: &Graph,
    region: &Region,
    caps: &VpuCaps,
) -> Result<VpuRegion, NpuRegionRefusal> {
    let g = graph;
    // A model step has one width, the elements of its position slot (one position per token row; the token slot
    // may be gone, a hosted embedding gather consumes it); the device compiles one artifact per configured width
    // and refuses any other before it lowers anything. A graph with no position slot is not a model step and has
    // no width.
    if let Some(&(positions, _)) = graph.slots().iter().find(|&&(_, slot)| slot == Slot::Pos) {
        let width = graph.aval(positions).shape.iter().product::<usize>();
        if !caps.step_widths.contains(width) {
            return Err(NpuRegionRefusal::StepWidth {
                width,
                configured: caps.step_widths,
            });
        }
    }
    let lowered = graph
        .eqns()
        .iter()
        .map(|eqn| {
            lower_eqn(g, eqn, caps).map_err(|missing| NpuRegionRefusal::Eqn {
                eqn: eqn.out,
                missing,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Values are numbered inputs first, then each node's output, in order.
    let mut numbering: HashMap<ValueId, VpuValue> = HashMap::new();
    let mut inputs: Vec<VpuInput> = Vec::with_capacity(region.reads().len());
    for &id in region.reads() {
        numbering.insert(id, VpuValue(inputs.len() as u32));
        inputs.push(input_of(g, id)?);
    }
    let mut nodes = Vec::with_capacity(lowered.len());
    for (eqn, lowered) in graph.eqns().iter().zip(lowered) {
        let origin = eqn.out.index() as u32;
        let mut inputs = Vec::with_capacity(lowered.operands.len());
        for operand in lowered.operands {
            inputs.push(match operand {
                LoweredOperand::Value(id) => numbering[&id],
                // A scalar constant is a node of its own, defined just before its consumer.
                LoweredOperand::Scalar(scalar) => {
                    let value = VpuValue((region.reads().len() + nodes.len()) as u32);
                    nodes.push(VpuNode {
                        origin,
                        op: VpuOp::Scalar(scalar),
                        inputs: Vec::new(),
                        out: VpuTensor {
                            elem: scalar.elem(),
                            shape: Vec::new(),
                        },
                    });
                    value
                }
            });
        }
        let value = VpuValue((region.reads().len() + nodes.len()) as u32);
        nodes.push(VpuNode {
            origin,
            op: lowered.op,
            inputs,
            out: lowered.out,
        });
        numbering.insert(eqn.out, value);
    }
    let outputs = region.writes().iter().map(|id| numbering[id]).collect();
    Ok(VpuRegion {
        name: "poot_region".into(),
        inputs,
        nodes,
        outputs,
    })
}

/// The graph transform that makes the narrowing of F32 values to the device's arithmetic width explicit
/// (POOT-1178, POOT-1215). Every F32 value the graph computes becomes an F16 one, each F32 value the region
/// reads from outside (a weight, a slot, carried state) is converted once by a `Cast` placed before its first
/// reader, and each narrowed value the graph publishes (the result, a witness, an export, a carried-state
/// next value) is converted back by a `Cast` and published as the F32 value it was. Nothing in between is
/// converted: the contract bounds the region's error as a whole, so an interior reduction runs in the
/// device's width once. The casts are ordinary equations, so [`implied_numerics`] sees the narrowing a
/// program carries.
///
/// A graph for a target with no contract is returned as it is: its F32 arithmetic is refused by the planner.
///
/// [`implied_numerics`]: poot_graph_ir::analysis::implied_numerics
pub(crate) fn narrow_to_device_precision(
    graph: &Graph,
    caps: &VpuCaps,
) -> Result<Graph, EditError> {
    let Some(contract) = caps.narrowing else {
        return Ok(graph.clone());
    };
    let narrower = match arithmetic(caps.target) {
        VpuArithmetic::F16 => DType::F16,
    };
    // The F32 values the region computes. An F32 `Iota` is not one: its range is its dtype's, so it is
    // read through an entry conversion like a value from outside.
    let narrowed: HashSet<ValueId> = graph
        .eqns()
        .iter()
        .filter(|eqn| graph.aval(eqn.out).dtype == DType::F32)
        .filter(|eqn| !matches!(eqn.op, OpKind::Iota { .. }))
        .map(|eqn| eqn.out)
        .collect();
    let is_f32 = |id: ValueId| graph.aval(id).dtype == DType::F32;
    let published: HashSet<ValueId> = std::iter::once(graph.result())
        .chain(graph.witnesses().map(|witness| witness.value))
        .chain(graph.exports().map(|export| export.value))
        .chain(graph.state().map(|(_, next)| next))
        .filter(|id| narrowed.contains(id))
        .collect();

    let producers: HashMap<ValueId, &Eqn> = graph.eqns().iter().map(|eqn| (eqn.out, eqn)).collect();
    let mut edit = graph.edit();
    let mut eqns = Vec::with_capacity(graph.eqns().len());
    let mut entries: HashMap<ValueId, ValueId> = HashMap::new();
    let mut exits: HashMap<ValueId, ValueId> = HashMap::new();
    for eqn in graph.eqns() {
        let mut eqn = eqn.clone();
        for operand in &mut eqn.inputs {
            let Atom::Value(id) = operand else {
                continue;
            };
            if !is_f32(*id) || narrowed.contains(id) {
                continue;
            }
            let entry = *entries.entry(*id).or_insert_with(|| {
                let narrowed = edit.values_mut().push(ValueMeta::new(
                    TensorType::new(graph.aval(*id).shape.clone(), narrower),
                    Storage::Device,
                    None,
                ));
                eqns.push(Eqn {
                    op: OpKind::Cast { to: narrower },
                    inputs: vec![Atom::Value(*id)],
                    out: narrowed,
                    layer: eqn.layer,
                });
                narrowed
            });
            *operand = Atom::Value(entry);
        }
        if narrowed.contains(&eqn.out) {
            // A finite literal of an additive equation past the contract's range is a mask sentinel acting as
            // an infinity: it saturates to the range's edge. A multiplicative use would change the result
            // (`x * 1e9` is not `x * 65504`), so it stays and the planner refuses it, unless the other factor is a
            // mask factor (comparisons and literals alone fix it to -1, 0 or 1): then the product is exactly 0 or
            // the sentinel `+-L`, the same infinity-acting value, and it saturates like the additive one.
            let additive = matches!(
                eqn.op,
                OpKind::Binary(ElementwiseBinOp::Add | ElementwiseBinOp::Sub)
            );
            let mask_scale = matches!(eqn.op, OpKind::Binary(ElementwiseBinOp::Mul))
                && matches!(
                    eqn.inputs.as_slice(),
                    [Atom::Value(factor), Atom::Lit(_)] | [Atom::Lit(_), Atom::Value(factor)]
                        if flag_values(&producers, *factor)
                            .is_some_and(|values| values.iter().all(|v| [-1.0, 0.0, 1.0].contains(v)))
                );
            if additive || mask_scale {
                for operand in &mut eqn.inputs {
                    if let Atom::Lit(Scalar::F32(value)) = operand
                        && value.is_finite()
                    {
                        let edge = contract.max_magnitude as f32;
                        *value = value.clamp(-edge, edge);
                    }
                }
            }
            edit.values_mut()[eqn.out].aval.dtype = narrower;
            if let OpKind::Cast { to } = &mut eqn.op
                && *to == DType::F32
            {
                *to = narrower;
            }
        }
        let (out, layer) = (eqn.out, eqn.layer);
        eqns.push(eqn);
        if published.contains(&out) {
            let widened = edit.values_mut().push(ValueMeta::new(
                TensorType::new(graph.aval(out).shape.clone(), DType::F32),
                Storage::Device,
                None,
            ));
            eqns.push(Eqn {
                op: OpKind::Cast { to: DType::F32 },
                inputs: vec![Atom::Value(out)],
                out: widened,
                layer,
            });
            exits.insert(out, widened);
        }
    }
    *edit.eqns_mut() = eqns;
    edit.remap_results(|value| exits.get(&value).copied().unwrap_or(value));
    edit.commit()
}

/// The values `id` can take when comparisons and literals alone determine it, or `None` when anything else
/// (an input, a weight, a computed tensor) can reach it: a comparison is 0 or 1, a literal shifts or scales
/// the set, a product of two such values takes the products, a float conversion keeps it. At most four values.
fn flag_values(producers: &HashMap<ValueId, &Eqn>, id: ValueId) -> Option<Vec<f32>> {
    let eqn = producers.get(&id)?;
    let values = match (&eqn.op, eqn.inputs.as_slice()) {
        (OpKind::Binary(ElementwiseBinOp::Ge), _) => vec![0.0, 1.0],
        (OpKind::Cast { .. }, [Atom::Value(source)]) => flag_values(producers, *source)?,
        (
            OpKind::Binary(op @ (ElementwiseBinOp::Sub | ElementwiseBinOp::Mul)),
            [Atom::Value(source), Atom::Lit(Scalar::F32(literal))],
        ) => flag_values(producers, *source)?
            .into_iter()
            .map(|v| {
                if *op == ElementwiseBinOp::Sub {
                    v - literal
                } else {
                    v * literal
                }
            })
            .collect(),
        (OpKind::Binary(ElementwiseBinOp::Mul), [Atom::Value(a), Atom::Value(b)]) => {
            let (a, b) = (flag_values(producers, *a)?, flag_values(producers, *b)?);
            a.iter()
                .flat_map(|x| b.iter().map(move |y| x * y))
                .collect()
        }
        _ => return None,
    };
    let mut distinct: Vec<f32> = Vec::new();
    for v in values {
        if !distinct.contains(&v) {
            distinct.push(v);
        }
    }
    (distinct.len() <= 4).then_some(distinct)
}

/// The region argument for value `id`, typed as the graph stores it.
fn input_of(g: &Graph, id: ValueId) -> Result<VpuInput, NpuRegionRefusal> {
    let aval = g.aval(id);
    let elem = elem_of(aval.dtype).ok_or(NpuRegionRefusal::Argument {
        value: id,
        dtype: aval.dtype,
        gap: StorageGap::VpuDtype,
    })?;
    Ok(VpuInput {
        name: id.to_string(),
        tensor: VpuTensor {
            elem,
            shape: aval.shape.clone(),
        },
    })
}

#[cfg(test)]
mod tests {
    use crate::{VpuRegion, emit_vpu};
    use poot_graph_ir::analysis::Tier2Class;
    use poot_graph_ir::{
        Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, RedOp, Scalar, TensorType, Traced,
    };
    use poot_target::{NarrowingContract, Queried, VendorCompilerId, VpuTargetId};

    use super::*;
    use poot_graph_plan::{
        CompileError, CompileLimits, CompileOptions, NpuTarget, Plan, PlanError, Target, compile,
    };

    use crate::npu_lowering;

    /// [`super::plan_vpu_region`] over the graph's one region, as `compile` assembles it.
    fn plan_vpu_region(graph: &Graph, caps: &VpuCaps) -> Result<VpuRegion, NpuRegionRefusal> {
        super::plan_vpu_region(graph, &Region::whole_graph(graph), caps)
    }

    fn caps() -> VpuCaps {
        // SYNTHETIC: an NPU4 with a made-up driver compiler version, not a device measurement.
        VpuCaps {
            target: VpuTargetId::Npu4,
            compiler: Queried::Known(VendorCompilerId { major: 7, minor: 5 }),
            memory_budget_bytes: Queried::Unknown,
            narrowing: None,
            step_widths: poot_target::StepWidths::NONE,
        }
    }

    /// [`caps`] with the numerical contract F32 values are narrowed under. SYNTHETIC like the rest: the bound is
    /// a placeholder, the planner reads only that a contract exists.
    fn narrowing_caps() -> VpuCaps {
        VpuCaps {
            narrowing: Some(NarrowingContract::new(10_000, 65_504)),
            ..caps()
        }
    }

    fn graph_of(build: impl FnOnce(&Builder) -> Traced) -> Graph {
        let b = Builder::for_tests();
        let out = build(&b);
        b.finish(out).unwrap()
    }

    fn f(dtype: DType, shape: &[usize]) -> TensorType {
        TensorType::new(shape.to_vec(), dtype)
    }

    /// The region the production path plans for `g`: the narrowing transform first, then the region.
    fn narrowed_region(g: &Graph, caps: &VpuCaps) -> Result<VpuRegion, NpuRegionRefusal> {
        let narrowed = narrow_to_device_precision(g, caps).expect("the narrowed graph is valid");
        plan_vpu_region(&narrowed, caps)
    }

    /// A region the table refused: the equation (by the value it defines) and what the target lacks for it.
    struct Refused {
        eqn: ValueId,
        missing: Capability,
    }

    fn refusal(result: Result<VpuRegion, NpuRegionRefusal>) -> Refused {
        match result {
            Err(NpuRegionRefusal::Eqn { eqn, missing }) => Refused { eqn, missing },
            other => panic!("expected a typed refusal, got {other:?}"),
        }
    }

    /// `sum(x * w + x, axis 1)` over F16 `[2, 3]`: the region's IR text, pinned. Every layer is named after
    /// its equation (`v2` is the multiply, `v3` the add, `v4` the reduction), the two runtime arguments are
    /// the constants `v0` and `v1`, the only result is the reduction (the intermediates have none), and the
    /// reduction's axis is an `i64` constant at offset 0 of the weight blob.
    /// Mutation: lower `Multiply` as `Subtract`; the pinned text no longer matches.
    #[test]
    fn an_f16_chain_emits_the_pinned_openvino_ir() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2, 3])).unwrap();
            let w = b.constant("w", f(DType::F16, &[2, 3])).unwrap();
            let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
            let shifted = b.binary(ElementwiseBinOp::Add, scaled, x).unwrap();
            b.reduce(RedOp::Sum, shifted, 1, false).unwrap()
        });
        let region = plan_vpu_region(&g, &caps()).unwrap();
        let ir = emit_vpu(&region).unwrap();
        let expected = concat!(
            r#"<?xml version="1.0"?><net name="poot_region" version="11"><layers>"#,
            r#"<layer id="0" name="v0" type="Parameter" version="opset1"><data shape="2,3" element_type="f16"/><output><port id="0" precision="FP16" names="v0"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="1" name="v1" type="Parameter" version="opset1"><data shape="2,3" element_type="f16"/><output><port id="0" precision="FP16" names="v1"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="2" name="v2" type="Multiply" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="FP16"><dim>2</dim><dim>3</dim></port></input><output><port id="2" precision="FP16" names="v2"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="3" name="v3" type="Add" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="FP16"><dim>2</dim><dim>3</dim></port></input><output><port id="2" precision="FP16" names="v3"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="4" name="aux_4" type="Const" version="opset1"><data element_type="i64" shape="1" offset="0" size="8"/><output><port id="0" precision="I64"><dim>1</dim></port></output></layer>"#,
            r#"<layer id="5" name="v4" type="ReduceSum" version="opset1"><data keep_dims="false"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="I64"><dim>1</dim></port></input><output><port id="2" precision="FP16" names="v4"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="6" name="result_0" type="Result" version="opset1"><input><port id="0" precision="FP16"><dim>2</dim></port></input></layer>"#,
            r#"</layers><edges>"#,
            r#"<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>"#,
            r#"<edge from-layer="2" from-port="2" to-layer="3" to-port="0"/><edge from-layer="0" from-port="0" to-layer="3" to-port="1"/>"#,
            r#"<edge from-layer="3" from-port="2" to-layer="5" to-port="0"/><edge from-layer="4" from-port="0" to-layer="5" to-port="1"/>"#,
            r#"<edge from-layer="5" from-port="2" to-layer="6" to-port="0"/>"#,
            r#"</edges></net>"#,
        );
        assert_eq!(ir.xml, expected);
        assert_eq!(ir.weights, 1i64.to_le_bytes());
    }

    /// BF16 arithmetic is refused with the dtype named, and F32 arithmetic with the missing contract named,
    /// not computed in FP16 (ADR-0103, POOT-1178). A contract does not cover BF16.
    /// Mutation: drop the arithmetic check in `lower_eqn`; the BF16 add lowers and this row fails.
    #[test]
    fn bf16_arithmetic_is_refused_and_f32_arithmetic_names_the_missing_contract() {
        for (dtype, missing, caps) in [
            (
                DType::F32,
                Capability::NarrowingContract { dtype: DType::F32 },
                caps(),
            ),
            (
                DType::BF16,
                Capability::Arithmetic { dtype: DType::BF16 },
                caps(),
            ),
            (
                DType::BF16,
                Capability::Arithmetic { dtype: DType::BF16 },
                narrowing_caps(),
            ),
        ] {
            let g = graph_of(|b| {
                let x = b.constant("x", f(dtype, &[2, 3])).unwrap();
                let y = b.constant("y", f(dtype, &[2, 3])).unwrap();
                b.binary(ElementwiseBinOp::Add, x, y).unwrap()
            });
            let refused = refusal(plan_vpu_region(&g, &caps));
            assert_eq!(refused.missing, missing);
            assert_eq!(refused.eqn, g.eqns()[0].out);
        }
    }

    /// An op outside the lowering table is a typed refusal, never an approximation; an integer conversion is
    /// refused for its own reason.
    #[test]
    fn ops_without_an_opset_lowering_are_refused_by_name() {
        let log = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[4])).unwrap();
            b.unary(ElementwiseUnOp::Log, x).unwrap()
        });
        assert_eq!(
            refusal(plan_vpu_region(&log, &caps())).missing,
            Capability::VpuOpset
        );
        let recip = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[4])).unwrap();
            b.unary(ElementwiseUnOp::Recip, x).unwrap()
        });
        assert_eq!(
            refusal(plan_vpu_region(&recip, &caps())).missing,
            Capability::VpuOpset
        );
        let to_bf16 = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[4])).unwrap();
            b.cast(x, DType::BF16).unwrap()
        });
        assert_eq!(
            refusal(plan_vpu_region(&to_bf16, &caps())).missing,
            Capability::DtypeLowering
        );
    }

    /// The IR layers of `graph` planned for the NPU, as `type/version` in layer order.
    fn layer_kinds(graph: &Graph) -> Vec<String> {
        let ir = emit_vpu(&plan_vpu_region(graph, &caps()).unwrap()).unwrap();
        ir.xml
            .match_indices("<layer ")
            .map(|(at, _)| {
                let rest = &ir.xml[at..];
                let attr = |name: &str| {
                    let start = rest.find(name).unwrap() + name.len();
                    rest[start..start + rest[start..].find('"').unwrap()].to_string()
                };
                format!("{}/{}", attr("type=\""), attr("version=\""))
            })
            .collect()
    }

    /// Each newly lowered elementwise primitive is exactly one opset layer between its parameters and the
    /// result, with the opset's name for it.
    /// Mutation: lower `Sub` as `Add` in `opset_op`; the `Subtract` row fails.
    #[test]
    fn each_elementwise_primitive_lowers_to_its_opset_layer() {
        for (op, layer) in [
            (ElementwiseBinOp::Sub, "Subtract"),
            (ElementwiseBinOp::Div, "Divide"),
            (ElementwiseBinOp::Max, "Maximum"),
        ] {
            let g = graph_of(|b| {
                let x = b.constant("x", f(DType::F16, &[2, 3])).unwrap();
                let y = b.constant("y", f(DType::F16, &[2, 3])).unwrap();
                b.binary(op, x, y).unwrap()
            });
            assert_eq!(
                layer_kinds(&g),
                [
                    "Parameter/opset1".to_string(),
                    "Parameter/opset1".to_string(),
                    format!("{layer}/opset1"),
                    "Result/opset1".to_string(),
                ],
                "{op:?}"
            );
        }
        for (op, layer) in [
            (ElementwiseUnOp::Neg, "Negative"),
            (ElementwiseUnOp::Sqrt, "Sqrt"),
        ] {
            let g = graph_of(|b| {
                let x = b.constant("x", f(DType::F16, &[2, 3])).unwrap();
                b.unary(op, x).unwrap()
            });
            assert_eq!(
                layer_kinds(&g),
                [
                    "Parameter/opset1".to_string(),
                    format!("{layer}/opset1"),
                    "Result/opset1".to_string(),
                ],
                "{op:?}"
            );
        }
    }

    /// `Ge` is poot's `1.0` or `0.0` in the operands' dtype, so it is a boolean `GreaterEqual` followed by a
    /// `Convert` back to F16: the IR text is pinned.
    /// Mutation: spell the `Convert`'s destination type as `f32` in the `GreaterEqual` emission; the pinned text differs.
    #[test]
    fn ge_is_a_comparison_converted_to_the_operand_dtype() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2])).unwrap();
            let y = b.constant("y", f(DType::F16, &[2])).unwrap();
            b.binary(ElementwiseBinOp::Ge, x, y).unwrap()
        });
        let ir = emit_vpu(&plan_vpu_region(&g, &caps()).unwrap()).unwrap();
        let expected = concat!(
            r#"<?xml version="1.0"?><net name="poot_region" version="11"><layers>"#,
            r#"<layer id="0" name="v0" type="Parameter" version="opset1"><data shape="2" element_type="f16"/><output><port id="0" precision="FP16" names="v0"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="1" name="v1" type="Parameter" version="opset1"><data shape="2" element_type="f16"/><output><port id="0" precision="FP16" names="v1"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="2" name="v2_flags" type="GreaterEqual" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim></port><port id="1" precision="FP16"><dim>2</dim></port></input><output><port id="2" precision="BOOL" names="v2_flags"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="3" name="v2" type="Convert" version="opset1"><data destination_type="f16"/><input><port id="0" precision="BOOL"><dim>2</dim></port></input><output><port id="1" precision="FP16" names="v2"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="4" name="result_0" type="Result" version="opset1"><input><port id="0" precision="FP16"><dim>2</dim></port></input></layer>"#,
            r#"</layers><edges>"#,
            r#"<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>"#,
            r#"<edge from-layer="2" from-port="2" to-layer="3" to-port="0"/><edge from-layer="3" from-port="1" to-layer="4" to-port="0"/>"#,
            r#"</edges></net>"#,
        );
        assert_eq!(ir.xml, expected);
    }

    /// `max` over an axis is `ReduceMax` with the axis as an `i64` constant, as `ReduceSum` is.
    /// Mutation: lower `RedOp::Max` as `ReduceSum`; the layer type differs.
    #[test]
    fn a_max_reduction_lowers_to_reduce_max() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2, 3])).unwrap();
            b.reduce(RedOp::Max, x, 1, true).unwrap()
        });
        let ir = emit_vpu(&plan_vpu_region(&g, &caps()).unwrap()).unwrap();
        assert!(
            ir.xml
                .contains(r#"type="ReduceMax" version="opset1"><data keep_dims="true"/>"#),
            "{}",
            ir.xml
        );
        assert_eq!(ir.weights, 1i64.to_le_bytes());
    }

    /// An inline scalar literal is a rank-0 constant of the arithmetic width, defined just before its
    /// consumer: `x * 0.125` over F16 is `Const f16 0x3000` feeding `Multiply`, not a refusal. The IR text and
    /// the weight blob are pinned.
    /// Mutation: lower a literal as `VpuScalar::F32`; the constant would be f32 beside an f16 operand.
    #[test]
    fn a_scalar_literal_lowers_to_a_rank_zero_constant_of_the_operands_width() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2])).unwrap();
            b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.125))
                .unwrap()
        });
        let region = plan_vpu_region(&g, &caps()).unwrap();
        assert_eq!(region.nodes.len(), 2);
        assert_eq!(
            region.nodes[0].op,
            VpuOp::Scalar(crate::VpuScalar::F16(0x3000))
        );
        assert_eq!(region.nodes[1].op, VpuOp::Multiply);
        let ir = emit_vpu(&region).unwrap();
        let expected = concat!(
            r#"<?xml version="1.0"?><net name="poot_region" version="11"><layers>"#,
            r#"<layer id="0" name="v0" type="Parameter" version="opset1"><data shape="2" element_type="f16"/><output><port id="0" precision="FP16" names="v0"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="1" name="aux_1" type="Const" version="opset1"><data element_type="f16" shape="" offset="0" size="2"/><output><port id="0" precision="FP16"></port></output></layer>"#,
            r#"<layer id="2" name="v1" type="Multiply" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim></port><port id="1" precision="FP16"></port></input><output><port id="2" precision="FP16" names="v1"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="3" name="result_0" type="Result" version="opset1"><input><port id="0" precision="FP16"><dim>2</dim></port></input></layer>"#,
            r#"</layers><edges>"#,
            r#"<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>"#,
            r#"<edge from-layer="2" from-port="2" to-layer="3" to-port="0"/>"#,
            r#"</edges></net>"#,
        );
        assert_eq!(ir.xml, expected);
        assert_eq!(ir.weights, 0x3000u16.to_le_bytes());
        // The constant is no layer the compiler is asked about: only the equation's own layers are reported.
        assert_eq!(region.layers().collect::<Vec<_>>(), [("v1".to_string(), 1)]);
    }

    /// A literal the device's width cannot hold is refused, never saturated to infinity; an F32 literal beside
    /// an F32 tensor is still the F32 arithmetic refusal.
    /// Mutation: drop the finiteness check in `arithmetic_scalar`; the F16 row lowers `inf`.
    #[test]
    fn a_literal_the_arithmetic_width_cannot_hold_is_refused() {
        let scaled = |dtype: DType, value: f32| {
            graph_of(|b| {
                let x = b.constant("x", f(dtype, &[2])).unwrap();
                b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(value))
                    .unwrap()
            })
        };
        assert_eq!(
            refusal(plan_vpu_region(&scaled(DType::F16, 1.0e10), &caps())).missing,
            Capability::DtypeLowering
        );
        assert_eq!(
            refusal(plan_vpu_region(&scaled(DType::F32, 2.0), &caps())).missing,
            Capability::NarrowingContract { dtype: DType::F32 }
        );
        assert!(plan_vpu_region(&scaled(DType::F16, 65504.0), &caps()).is_ok());
    }

    /// Under the narrowing contract a finite F32 literal past FP16's range saturates to the largest finite FP16
    /// value in an additive position (`Add`, `Sub`: the mask sentinel); an infinite literal is exact and stays
    /// infinite; a NaN literal is refused.
    /// Mutation: drop the clamp of additive literals in `narrow_to_device_precision`; the `1e9` literal is refused.
    #[test]
    fn a_finite_additive_literal_past_f16_saturates_under_the_narrowing_contract() {
        let lowered = |op: ElementwiseBinOp, value: f32| {
            let g = graph_of(|b| {
                let x = b.constant("x", f(DType::F32, &[2])).unwrap();
                b.binary_scalar(op, x, Scalar::F32(value)).unwrap()
            });
            narrowed_region(&g, &narrowing_caps())
        };
        let constant = |op: ElementwiseBinOp, value: f32| {
            lowered(op, value)
                .unwrap()
                .nodes
                .iter()
                .find_map(|node| match node.op {
                    VpuOp::Scalar(scalar) => Some(scalar),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(
            constant(ElementwiseBinOp::Sub, 1.0e9),
            crate::VpuScalar::F16(0x7BFF)
        );
        assert_eq!(
            constant(ElementwiseBinOp::Add, -1.0e9),
            crate::VpuScalar::F16(0xFBFF)
        );
        assert_eq!(
            constant(ElementwiseBinOp::Add, f32::NEG_INFINITY),
            crate::VpuScalar::F16(0xFC00)
        );
        assert_eq!(
            refusal(lowered(ElementwiseBinOp::Add, f32::NAN)).missing,
            Capability::DtypeLowering
        );
    }

    /// Saturation belongs to a narrowed equation: the same additive literal in an equation that was F16 as traced
    /// is not a mask sentinel the contract covers, and stays refused under the contract.
    /// Mutation: clamp the additive literals of every equation in `narrow_to_device_precision`, not only the ones
    /// it narrowed; the native F16 add lowers and this row goes red.
    #[test]
    fn an_additive_literal_past_f16_in_a_native_f16_equation_is_not_saturated() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2])).unwrap();
            b.binary_scalar(ElementwiseBinOp::Add, x, Scalar::F32(1.0e10))
                .unwrap()
        });
        assert_eq!(
            refusal(narrowed_region(&g, &narrowing_caps())).missing,
            Capability::DtypeLowering
        );
    }

    /// A literal past FP16's range in a multiplicative position is refused even under the contract, because
    /// `x * 1e9` saturated to `x * 65504` is a silent wrong result.
    /// Mutation: clamp the literals of every binary op in `narrow_to_device_precision`, not only `Add` and `Sub`; `Mul` and
    /// `Div` by `1e9` lower.
    #[test]
    fn a_multiplicative_literal_past_f16_is_refused_under_the_narrowing_contract() {
        for op in [ElementwiseBinOp::Mul, ElementwiseBinOp::Div] {
            let g = graph_of(|b| {
                let x = b.constant("x", f(DType::F32, &[2])).unwrap();
                b.binary_scalar(op, x, Scalar::F32(1.0e9)).unwrap()
            });
            assert_eq!(
                refusal(narrowed_region(&g, &narrowing_caps())).missing,
                Capability::NarrowingRange { dtype: DType::F32 },
                "{op:?}"
            );
        }
    }

    /// A multiplicative literal past FP16's range saturates exactly when the other factor is a mask factor (comparisons
    /// and literals alone fix it to -1, 0 or 1), because then the product is 0 or the sentinel: the causal mask's
    /// `((x >= y) - 1) * 1e9` plans with its `1e9` at FP16's largest value, while the same literal on a factor
    /// that data decides (`x`, or `x >= y` times a weight) stays refused.
    /// Mutation: make `flag_values` return `None` for a `Sub`; the mask's scale is refused as `NarrowingRange`.
    /// Mutation: have `flag_values` read a value with no producing equation (an input) as `[1.0]`; the
    /// data-dependent factor plans and the row sees a region where it expects a refusal.
    #[test]
    fn a_mask_scale_saturates_but_a_data_dependent_factor_does_not() {
        let scaled = |build: fn(&Builder, Traced, Traced) -> Traced| {
            let g = graph_of(|b| {
                let x = b.constant("x", f(DType::F32, &[4])).unwrap();
                let y = b.constant("y", f(DType::F32, &[4])).unwrap();
                let factor = build(b, x, y);
                b.binary_scalar(ElementwiseBinOp::Mul, factor, Scalar::F32(1.0e9))
                    .unwrap()
            });
            narrowed_region(&g, &narrowing_caps())
        };
        let mask = scaled(|b, x, y| {
            let visible = b.binary(ElementwiseBinOp::Ge, x, y).unwrap();
            b.binary_scalar(ElementwiseBinOp::Sub, visible, Scalar::F32(1.0))
                .unwrap()
        })
        .unwrap();
        let sentinel = mask
            .nodes
            .iter()
            .filter_map(|node| match node.op {
                VpuOp::Scalar(scalar) => Some(scalar),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(
            sentinel.contains(&crate::VpuScalar::F16(0x7BFF)),
            "{sentinel:?}"
        );
        for data in [
            scaled(|_, x, _| x),
            scaled(|b, x, y| {
                let visible = b.binary(ElementwiseBinOp::Ge, x, y).unwrap();
                b.binary(ElementwiseBinOp::Mul, visible, y).unwrap()
            }),
        ] {
            assert_eq!(
                refusal(data).missing,
                Capability::NarrowingRange { dtype: DType::F32 }
            );
        }
    }

    /// An integer converts to FP16 inside a narrowed region only when the graph declares it inside FP16's exact
    /// integers: a slot declared below 256 positions lowers its conversion, one declared below 4096 (or not
    /// declared at all) is refused with the exact limit.
    /// Mutation: have the exactness check accept any declared range; the 4096 row lowers.
    #[test]
    fn a_declared_integer_converts_to_f16_only_inside_the_exact_range() {
        let converted = |range: Option<IndexRange>| {
            let g = graph_of(|b| {
                let ty = f(DType::I32, &[4]);
                let pos = match range {
                    Some(range) => b
                        .slot_named_ranged(Slot::Activation, "ids", ty, range)
                        .unwrap(),
                    None => b.slot_named(Slot::Activation, "ids", ty).unwrap(),
                };
                b.cast(pos, DType::F32).unwrap()
            });
            narrowed_region(&g, &narrowing_caps())
        };
        assert!(converted(IndexRange::below(256)).is_ok());
        assert!(converted(IndexRange::below(2049)).is_ok());
        for refused in [IndexRange::below(2050), IndexRange::below(4096), None] {
            assert_eq!(
                refusal(converted(refused)).missing,
                Capability::IntegerToFloat {
                    to: DType::F16,
                    exact_limit: 2048
                },
                "{refused:?}"
            );
        }
    }

    /// The contract's range check on literals, at the edge and against POOT-1180's saturation: a literal within
    /// +-65504 plans in any position; past it, a multiplicative or divisive one is a typed `NarrowingRange` refusal, while the additive literals 1180 saturates (`Add`, `Sub`,
    /// finite or infinite) are exempt and plan.
    /// Mutation: drop the `admits` check in `lower_eqn`; 65505 in `Mul` plans (F16 rounds it to 65504). Make
    /// drop the `additive` exemption from the check; the additive rows are refused.
    #[test]
    fn a_literal_outside_the_contracts_range_is_refused_unless_it_saturates() {
        let with = |op: ElementwiseBinOp, value: f32| {
            narrowed_region(
                &graph_of(|b| {
                    let x = b.constant("x", f(DType::F32, &[2])).unwrap();
                    b.binary_scalar(op, x, Scalar::F32(value)).unwrap()
                }),
                &narrowing_caps(),
            )
        };
        for op in [
            ElementwiseBinOp::Mul,
            ElementwiseBinOp::Div,
            ElementwiseBinOp::Add,
            ElementwiseBinOp::Sub,
        ] {
            assert!(with(op, 65_504.0).is_ok(), "{op:?} at the edge");
            assert!(with(op, -65_504.0).is_ok(), "{op:?} at the negative edge");
        }
        for op in [ElementwiseBinOp::Mul, ElementwiseBinOp::Div] {
            for value in [65_505.0, -65_505.0, 1.0e10, f32::INFINITY] {
                assert_eq!(
                    refusal(with(op, value)).missing,
                    Capability::NarrowingRange { dtype: DType::F32 },
                    "{op:?} {value}"
                );
            }
        }
        for op in [ElementwiseBinOp::Add, ElementwiseBinOp::Sub] {
            for value in [65_505.0, -1.0e10, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(with(op, value).is_ok(), "{op:?} {value} saturates");
            }
        }
    }

    /// An integer converts to a float inside a narrowed region only if the integer is exact in FP16, which the
    /// planner cannot show for a position or an index: the refusal names the exact-integer limit.
    /// Mutation: delete the I32-source check in the `Convert` arm; the cast lowers and the refusal is gone.
    #[test]
    fn an_integer_to_float_cast_is_refused_with_its_exact_range() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::I32, &[2])).unwrap();
            b.cast(x, DType::F32).unwrap()
        });
        assert_eq!(
            refusal(narrowed_region(&g, &narrowing_caps())).missing,
            Capability::IntegerToFloat {
                to: DType::F16,
                exact_limit: 2048
            }
        );
    }

    /// An F32 `Iota` under the narrowing contract keeps its F32 range, which FP16 could not hold, and is read
    /// through an entry conversion like a value from outside; the add that reads it computes in F16.
    /// Mutation: drop the `Iota` exclusion in `narrow_to_device_precision`; the retyped range is not a valid
    /// graph and `narrowed_region` fails.
    #[test]
    fn an_f32_iota_under_the_contract_stays_f32_and_is_converted_on_entry() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[4])).unwrap();
            let range = b.iota(4).unwrap();
            b.binary(ElementwiseBinOp::Add, x, range).unwrap()
        });
        let region = narrowed_region(&g, &narrowing_caps()).unwrap();
        let kinds: Vec<_> = region
            .nodes
            .iter()
            .map(|node| (node.op.clone(), node.out.elem))
            .collect();
        assert!(
            kinds.contains(&(VpuOp::Iota { len: 4 }, VpuElem::F32)),
            "{kinds:?}"
        );
        let add = kinds.iter().position(|(op, _)| *op == VpuOp::Add).unwrap();
        assert_eq!(kinds[add].1, VpuElem::F16);
        assert_eq!(
            kinds
                .iter()
                .filter(|(op, elem)| *op == VpuOp::Convert && *elem == VpuElem::F16)
                .count(),
            2,
            "the weight and the range are each converted once on entry: {kinds:?}"
        );
    }

    /// A nullary range is a constant of its element type; the blob holds the values.
    /// Mutation: start the I32 range at 1 in the `Iota` emission; the blob bytes differ.
    #[test]
    fn an_iota_lowers_to_a_constant_range() {
        let g = graph_of(|b| b.iota_i32(4).unwrap());
        let ir = emit_vpu(&plan_vpu_region(&g, &caps()).unwrap()).unwrap();
        assert!(
            ir.xml.contains(
                r#"<layer id="0" name="aux_0" type="Const" version="opset1"><data element_type="i32" shape="4" offset="0" size="16"/>"#
            ),
            "{}",
            ir.xml
        );
        let words: Vec<u8> = (0..4i32).flat_map(i32::to_le_bytes).collect();
        assert_eq!(ir.weights, words);
    }

    /// `DynamicUpdateSlice` is a `ScatterUpdate` at `range + index`: a literal index is a constant beside the
    /// range, a runtime index is a region argument, and the layer sequence differs by exactly that constant.
    /// Mutation: drop the index `Add` and scatter at the bare range; the sequence loses `Add`.
    #[test]
    fn a_dynamic_update_slice_scatters_at_the_range_plus_the_index() {
        let literal = graph_of(|b| {
            let cache = b.constant("cache", f(DType::F16, &[6, 4])).unwrap();
            let row = b.constant("row", f(DType::F16, &[2, 4])).unwrap();
            b.dynamic_update_slice(cache, row, 3, 0).unwrap()
        });
        let literal_region = plan_vpu_region(&literal, &caps()).unwrap();
        assert_eq!(
            literal_region.nodes[0].op,
            VpuOp::Scalar(crate::VpuScalar::I32(3))
        );
        assert_eq!(
            layer_kinds(&literal),
            [
                "Parameter/opset1",
                "Parameter/opset1",
                "Const/opset1",
                "Const/opset1",
                "Add/opset1",
                "Const/opset1",
                "ScatterUpdate/opset3",
                "Result/opset1",
            ]
        );
        let runtime = graph_of(|b| {
            let cache = b.constant("cache", f(DType::F16, &[6, 4])).unwrap();
            let row = b.constant("row", f(DType::F16, &[2, 4])).unwrap();
            let pos = b.constant("pos", f(DType::I32, &[])).unwrap();
            b.dynamic_update_slice_dyn(cache, row, pos, 0).unwrap()
        });
        let ir = emit_vpu(&plan_vpu_region(&runtime, &caps()).unwrap()).unwrap();
        assert_eq!(
            ir.xml.matches("type=\"Const\"").count(),
            2,
            "the range and the axis, no literal: {}",
            ir.xml
        );
        // The range 0..2 is the first blob entry; the axis follows as an i64.
        let mut blob: Vec<u8> = (0..2i32).flat_map(i32::to_le_bytes).collect();
        blob.extend_from_slice(&0i64.to_le_bytes());
        assert_eq!(ir.weights, blob);
    }

    /// POOT-1274: an Intel NPU lowers no stored extent, so it keeps a cache as declared. Under a residency
    /// planned over two GPUs, one of which pads the cache, the NPU's compile is refused, naming the state, the
    /// device and the equation that writes the cache; without the residency the same graph compiles and stores
    /// the declared extent.
    /// Mutation: drop the `check_state_homes` call in `compile_in_homes`; the NPU compile succeeds storing 512
    /// positions under a home of 513.
    #[test]
    fn an_intel_npu_refuses_a_residency_home_that_pads_its_cache() {
        use std::sync::Arc;

        use poot_graph_ir::{Outputs, StateRole};
        use poot_graph_plan::multi_device::{DeviceId, plan_residency};
        use poot_graph_plan::staged::{StagedCompileError, TargetSet};
        use poot_graph_plan::test_support::compile_homed;
        use poot_target::{
            Backend, DeviceCaps, MemoryDomain, MemoryTopology, ShareMechanism, ShareMechanisms,
        };

        let b = Builder::for_tests();
        let shape = vec![1, 2, 512, 128];
        let cache = b
            .state_input(
                "kv.k",
                f(DType::F16, &shape),
                StateRole::Positional { axis: 2 },
            )
            .unwrap();
        let row = b.constant("row", f(DType::F16, &[1, 2, 1, 128])).unwrap();
        let written = b.dynamic_update_slice(cache, row, 0, 2).unwrap();
        let graph = b
            .finish(Outputs::new(written).with_state(&[(cache, written)]))
            .unwrap();

        const SHARE: &[ShareMechanism] = &[ShareMechanism::HostAllocation];
        let memory = |export, import| MemoryTopology {
            domain: MemoryDomain::Host,
            share: ShareMechanisms { export, import },
            staging: Queried::Unknown,
            host_memory_bytes: Queried::Known(64 << 30),
        };
        let gpu = |dram_channels| Target::Gpu {
            backend: Backend::Nvptx,
            caps: DeviceCaps {
                dram_channels,
                memory_budget_bytes: Some(1 << 30),
                ..DeviceCaps::ptx_default()
            },
        };
        let set = |first: Target| {
            TargetSet::new(vec![
                (DeviceId(0), first, memory(SHARE, &[])),
                (
                    DeviceId(1),
                    gpu(poot_target::dram_channels::DramChannels::of_device_name(
                        "gfx1151",
                    )),
                    memory(&[], SHARE),
                ),
            ])
            .unwrap()
        };
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let devices = [DeviceId(0), DeviceId(1)];
        let planned = plan_residency(&graph, &set(gpu(None)), &devices, &options)
            .expect("the two GPUs share a home");
        let home = planned.home_on("kv.k", DeviceId(0)).expect("a home");
        assert_eq!(home.stored.aval.shape, [1, 2, 513, 128]);

        let with_npu = set(Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps: narrowing_caps(),
        }));
        let compiled =
            |residency| compile_homed(&graph, &with_npu, DeviceId(0), residency, &options);
        let own = compiled(None).expect("the NPU compiles the entry on its own");
        let (_, _, stage) = own.stages().next().unwrap();
        let pair = stage.graph().state_pairs().next().unwrap();
        assert_eq!(stage.graph().aval(pair.input).shape, shape);

        let error = compiled(Some(Arc::new(planned))).map(|_| ()).unwrap_err();
        let StagedCompileError::Compile(CompileError::Plan(error)) = error else {
            panic!("expected a planner refusal, got {error}");
        };
        let PlanError::Refused(refusal) = *error else {
            panic!("expected a typed refusal, got {error:?}");
        };
        assert_eq!(
            refusal.missing,
            Capability::StateStorage {
                state: "kv.k".to_string(),
                device: DeviceId(0),
            }
        );
        assert_eq!(refusal.eqn, written.id());
        assert_eq!(
            refusal.target,
            poot_target::TargetId::Vpu(VpuTargetId::Npu4)
        );
    }

    /// POOT-1275: a handoff copies rows exactly or not at all. Under its narrowing contract an Intel NPU rounds
    /// every f32 value it computes to f16, a gathered row included, so a handoff that reads an f32 home there is
    /// refused naming the device. With no contract recorded the NPU moves the f32 rows as they are, and the same
    /// handoff compiles.
    /// Mutation: drop the `InexactStage` check in `compile_handoff`; the narrowing NPU returns a program.
    #[test]
    fn a_handoff_an_intel_npu_would_round_is_refused() {
        use poot_graph_ir::analysis::NumericsProperty;
        use poot_graph_ir::{Outputs, StateRole};
        use poot_graph_plan::handoff::{HandoffCapacity, HandoffError, compile_handoff};
        use poot_graph_plan::multi_device::{DeviceId, plan_residency};
        use poot_graph_plan::staged::{StagedCompileError, TargetSet};
        use poot_target::{Backend, DeviceCaps, MemoryDomain, MemoryTopology, ShareMechanisms};

        let b = Builder::for_tests();
        let carried = b
            .state_input("mix", f(DType::F32, &[4, 8]), StateRole::Recurrent)
            .unwrap();
        let drive = b.constant("drive", f(DType::F32, &[4, 8])).unwrap();
        let next = b.binary(ElementwiseBinOp::Add, carried, drive).unwrap();
        let graph = b
            .finish(Outputs::new(next).with_state(&[(carried, next)]))
            .unwrap();

        let memory = MemoryTopology {
            domain: MemoryDomain::Host,
            share: ShareMechanisms {
                export: &[],
                import: &[],
            },
            staging: Queried::Unknown,
            host_memory_bytes: Queried::Known(64 << 30),
        };
        let gpu = Target::Gpu {
            backend: Backend::Nvptx,
            caps: DeviceCaps {
                memory_budget_bytes: Some(1 << 30),
                ..DeviceCaps::ptx_default()
            },
        };
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let (npu, other) = (DeviceId(0), DeviceId(1));
        let handoff = |caps: VpuCaps| {
            let target = Target::Npu(NpuTarget::Vpu {
                target: VpuTargetId::Npu4,
                caps: VpuCaps {
                    memory_budget_bytes: Queried::Known(1 << 30),
                    ..caps
                },
            });
            let targets =
                TargetSet::new(vec![(npu, target, memory), (other, gpu, memory)]).unwrap();
            let plan = plan_residency(&graph, &targets, &[npu, other], &options)
                .expect("each device homes the state");
            // The narrowing casts around a carried state and leaves its stored dtype alone.
            let home = plan.home_on("mix", npu).expect("a home on the NPU");
            assert_eq!(home.stored.aval.dtype, DType::F32);
            let capacity = HandoffCapacity {
                rows: std::num::NonZeroUsize::MIN,
                pool_slots: None,
            };
            compile_handoff(&plan, npu, other, capacity, &targets, &options)
        };

        handoff(caps()).expect("with no contract the NPU moves the f32 rows as they are");
        let error = handoff(narrowing_caps()).map(|_| ()).unwrap_err();
        let StagedCompileError::Handoff(error) = error else {
            panic!("expected a handoff refusal, got {error}");
        };
        assert!(
            matches!(
                *error,
                HandoffError::InexactStage {
                    device,
                    produced: NumericsProperty::Narrowing,
                } if device == npu
            ),
            "{error:?}"
        );
    }

    /// An Intel NPU's artifact is the whole graph: its vendor compiler takes every equation at once, so
    /// `package` groups nothing and the granularity names no region limits.
    /// Mutation: map `Target::Vpu` to `ArtifactGranularity::Kernel` in `Target::granularity`; this row fails.
    #[test]
    fn an_intel_npu_target_has_whole_graph_granularity() {
        let target = Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps: caps(),
        });
        assert_eq!(
            target.granularity(),
            poot_graph_plan::ArtifactGranularity::Graph
        );
    }

    /// The production entry: `compile` for an Intel NPU target plans every supported equation as a node of the one
    /// graph artifact and refuses the first equation the lowering has no op for, by name.
    /// Mutation: make the VPU arm of the planner's `plan_eqn_policy` skip `NpuLowering::supports_eqn`; the F32 row then
    /// compiles instead of reporting `Arithmetic`.
    #[test]
    fn compile_for_an_intel_npu_plans_one_graph_region_and_refuses_what_it_cannot_lower() {
        let target = Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps: caps(),
        });
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let compiled = |dtype: DType| {
            let g = graph_of(|b| {
                let x = b.constant("x", f(dtype, &[2, 3])).unwrap();
                let y = b.constant("y", f(dtype, &[2, 3])).unwrap();
                b.binary(ElementwiseBinOp::Add, x, y).unwrap()
            });
            compile(&g, &target, &options)
        };
        let program = compiled(DType::F16).unwrap();
        assert_eq!(
            program.regions().len(),
            1,
            "the whole graph is one artifact"
        );
        assert_eq!(program.regions()[0].members(), 0..1);
        assert!(matches!(program.planned().next().unwrap().1, Plan::Graph));
        let Err(CompileError::Plan(error)) = compiled(DType::F32) else {
            panic!("an F32 add must be refused on an NPU");
        };
        let PlanError::Refused(refusal) = *error else {
            panic!("expected a typed refusal, got {error:?}");
        };
        assert_eq!(
            refusal.missing,
            Capability::NarrowingContract { dtype: DType::F32 }
        );
        assert_eq!(
            refusal.target,
            poot_target::TargetId::Vpu(VpuTargetId::Npu4),
            "the planner names the target the lowering refused for"
        );
    }

    /// A scalar-index gather is `Reshape(index -> [1]) -> Gather -> Reshape`, since the NPU faults on a
    /// rank-0 index; a vector-index gather is the bare op. Both define the output shape poot's `Gather`
    /// infers.
    /// Mutation: emit the scalar gather as the bare op; the layer-type sequence differs.
    #[test]
    fn a_scalar_index_gather_is_reshaped_around_the_op() {
        let layers = |index_shape: &[usize]| {
            let g = graph_of(|b| {
                let table = b.constant("table", f(DType::F16, &[5, 4])).unwrap();
                let ids = b.constant("ids", f(DType::I32, index_shape)).unwrap();
                b.gather(table, 0, ids).unwrap()
            });
            let ir = emit_vpu(&plan_vpu_region(&g, &caps()).unwrap()).unwrap();
            ir.xml
                .match_indices(" type=\"")
                .map(|(at, _)| {
                    let rest = &ir.xml[at + 7..];
                    rest[..rest.find('"').unwrap()].to_string()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            layers(&[]),
            [
                "Parameter",
                "Parameter",
                "Const",
                "Const",
                "Reshape",
                "Gather",
                "Const",
                "Reshape",
                "Result"
            ]
        );
        assert_eq!(
            layers(&[3]),
            ["Parameter", "Parameter", "Const", "Gather", "Result"]
        );
    }

    /// Movement ops keep their dtype bit for bit, including F32 and I32, and a Convert is the only way to
    /// change width: F32 -> F16 lowers, and the region's argument stays F32.
    #[test]
    fn movement_and_convert_carry_their_dtypes() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[2, 3])).unwrap();
            let narrowed = b.cast(x, DType::F16).unwrap();
            let t = b.transpose(narrowed, vec![1, 0]).unwrap();
            b.slice(t, 0, 1, 3).unwrap()
        });
        let region = plan_vpu_region(&g, &caps()).unwrap();
        assert_eq!(region.inputs[0].tensor.elem, crate::VpuElem::F32);
        let ops: Vec<_> = region.nodes.iter().map(|n| n.op.clone()).collect();
        assert_eq!(
            ops,
            [
                VpuOp::Convert,
                VpuOp::Transpose { perm: vec![1, 0] },
                VpuOp::Slice {
                    axis: 0,
                    start: 1,
                    end: 3
                }
            ]
        );
        assert_eq!(region.nodes[2].out.shape, [2, 2]);
        assert_eq!(region.nodes[0].out.elem, crate::VpuElem::F16);
    }

    /// `sum(x * w + x, axis 1)` over F32 `[2, 3]` under a narrowing contract: the region's IR text, pinned. The
    /// two F32 arguments are narrowed by a `Convert` each on entry (`v5`, `v6`), the whole
    /// interior (`v2` multiply, `v3` add, `v4` sum) runs in FP16 with nothing converted between, and the F32
    /// result is widened by one `Convert` (`v7`) that is the only layer the `Result` reads.
    /// Mutation: skip the exit `Cast` push in `narrow_to_device_precision`; the result is FP16 and the text differs.
    #[test]
    fn an_f32_chain_is_narrowed_at_the_region_boundary_only() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[2, 3])).unwrap();
            let w = b.constant("w", f(DType::F32, &[2, 3])).unwrap();
            let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
            let shifted = b.binary(ElementwiseBinOp::Add, scaled, x).unwrap();
            b.reduce(RedOp::Sum, shifted, 1, false).unwrap()
        });
        let region = narrowed_region(&g, &narrowing_caps()).unwrap();
        let ir = emit_vpu(&region).unwrap();
        let expected = concat!(
            r#"<?xml version="1.0"?><net name="poot_region" version="11"><layers>"#,
            r#"<layer id="0" name="v0" type="Parameter" version="opset1"><data shape="2,3" element_type="f32"/><output><port id="0" precision="FP32" names="v0"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="1" name="v1" type="Parameter" version="opset1"><data shape="2,3" element_type="f32"/><output><port id="0" precision="FP32" names="v1"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="2" name="v5" type="Convert" version="opset1"><data destination_type="f16"/><input><port id="0" precision="FP32"><dim>2</dim><dim>3</dim></port></input><output><port id="1" precision="FP16" names="v5"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="3" name="v6" type="Convert" version="opset1"><data destination_type="f16"/><input><port id="0" precision="FP32"><dim>2</dim><dim>3</dim></port></input><output><port id="1" precision="FP16" names="v6"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="4" name="v2" type="Multiply" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="FP16"><dim>2</dim><dim>3</dim></port></input><output><port id="2" precision="FP16" names="v2"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="5" name="v3" type="Add" version="opset1"><data auto_broadcast="numpy"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="FP16"><dim>2</dim><dim>3</dim></port></input><output><port id="2" precision="FP16" names="v3"><dim>2</dim><dim>3</dim></port></output></layer>"#,
            r#"<layer id="6" name="aux_6" type="Const" version="opset1"><data element_type="i64" shape="1" offset="0" size="8"/><output><port id="0" precision="I64"><dim>1</dim></port></output></layer>"#,
            r#"<layer id="7" name="v4" type="ReduceSum" version="opset1"><data keep_dims="false"/><input><port id="0" precision="FP16"><dim>2</dim><dim>3</dim></port><port id="1" precision="I64"><dim>1</dim></port></input><output><port id="2" precision="FP16" names="v4"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="8" name="v7" type="Convert" version="opset1"><data destination_type="f32"/><input><port id="0" precision="FP16"><dim>2</dim></port></input><output><port id="1" precision="FP32" names="v7"><dim>2</dim></port></output></layer>"#,
            r#"<layer id="9" name="result_0" type="Result" version="opset1"><input><port id="0" precision="FP32"><dim>2</dim></port></input></layer>"#,
            r#"</layers><edges>"#,
            r#"<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="3" to-port="0"/>"#,
            r#"<edge from-layer="2" from-port="1" to-layer="4" to-port="0"/><edge from-layer="3" from-port="1" to-layer="4" to-port="1"/>"#,
            r#"<edge from-layer="4" from-port="2" to-layer="5" to-port="0"/><edge from-layer="2" from-port="1" to-layer="5" to-port="1"/>"#,
            r#"<edge from-layer="5" from-port="2" to-layer="7" to-port="0"/><edge from-layer="6" from-port="0" to-layer="7" to-port="1"/>"#,
            r#"<edge from-layer="7" from-port="2" to-layer="8" to-port="0"/><edge from-layer="8" from-port="1" to-layer="9" to-port="0"/>"#,
            r#"</edges></net>"#,
        );
        assert_eq!(ir.xml, expected);
        assert_eq!(region.output_names().collect::<Vec<_>>(), ["v7"]);
    }

    /// Only a value the contract narrows crosses the boundary through a conversion: an F16 argument and an F16
    /// result are bound as they are, an F32 argument beside them is narrowed once, and the interior reads each
    /// through the right value (the argument order does not decide which one is converted).
    /// Mutation: convert every region input in `narrow_to_device_precision`; the F16 argument gains a
    /// `Cast` and the op list differs.
    #[test]
    fn a_value_the_contract_does_not_narrow_crosses_the_boundary_untouched() {
        let g = graph_of(|b| {
            let a = b.constant("a", f(DType::F16, &[4])).unwrap();
            let c = b.constant("c", f(DType::F32, &[4])).unwrap();
            let doubled = b.binary(ElementwiseBinOp::Add, a, a).unwrap();
            let c16 = b.cast(c, DType::F16).unwrap();
            b.binary(ElementwiseBinOp::Add, doubled, c16).unwrap()
        });
        let region = narrowed_region(&g, &narrowing_caps()).unwrap();
        let elems: Vec<_> = region
            .inputs
            .iter()
            .map(|input| input.tensor.elem)
            .collect();
        assert_eq!(elems, [VpuElem::F16, VpuElem::F32]);
        let ops: Vec<_> = region.nodes.iter().map(|node| node.op.clone()).collect();
        assert_eq!(
            ops,
            [VpuOp::Add, VpuOp::Convert, VpuOp::Convert, VpuOp::Add]
        );
        // Values 0 and 1 are the arguments, the node values follow: the F16 argument is read as it is, the F32
        // one only through its entry conversion (value 3).
        let reads: Vec<_> = region
            .nodes
            .iter()
            .map(|node| node.inputs.iter().map(|v| v.0).collect::<Vec<_>>())
            .collect();
        assert_eq!(reads, [vec![0, 0], vec![1], vec![3], vec![2, 4]]);
        assert_eq!(region.outputs, [crate::VpuValue(5)]);
        assert!(emit_vpu(&region).is_ok());
    }

    /// The production entry: `compile` for an Intel NPU target that records a contract plans the F32 graph that the
    /// contract-less target refuses, and the graph the loader builds for it carries the boundary conversions.
    /// Mutation: make `computes` ignore the contract (`.ok_or(..)` on `None`); the compile is refused again.
    #[test]
    fn compile_for_an_intel_npu_with_a_contract_narrows_an_f32_graph() {
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[2, 3])).unwrap();
            let y = b.constant("y", f(DType::F32, &[2, 3])).unwrap();
            b.binary(ElementwiseBinOp::Add, x, y).unwrap()
        });
        let target = |caps| {
            Target::Npu(NpuTarget::Vpu {
                target: VpuTargetId::Npu4,
                caps,
            })
        };
        let program = compile(&g, &target(narrowing_caps()), &options).unwrap();
        let region =
            super::plan_vpu_region(program.graph(), &program.regions()[0], &narrowing_caps())
                .unwrap();
        let ops: Vec<_> = region.nodes.iter().map(|node| node.op.clone()).collect();
        assert_eq!(
            ops,
            [VpuOp::Convert, VpuOp::Convert, VpuOp::Add, VpuOp::Convert]
        );
        // The narrowing is graph casts, so the program publishes the class of narrowed storage.
        assert_eq!(program.numerics_class(), Tier2Class::NarrowStorage);
        assert!(matches!(
            compile(&g, &target(caps()), &options),
            Err(CompileError::Plan(_))
        ));
    }
}
