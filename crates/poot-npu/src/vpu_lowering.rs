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
//! The one exception is the RMS norm and the SiLU (POOT-1704). Both end in a divide, and the vendor compiler
//! clamps a computed divisor, so the device cannot be trusted with either as its primitives; it computes them
//! correctly only as its own `RMS` and `Swish` ops, and whether its passes would form those from the chain is the
//! compiler's choice. So a graph transform ahead of the planner (`form_native_ops`, in `vpu_native`) replaces
//! exactly those chains by one composite equation each, whose steps are the primitives it replaced, and the table
//! lowers the two composites to the two ops. Every other divide is admitted only where `vpu_bounds` proves its
//! divisor inside the range the device's divide is correct over.
//!
//! Numerics (POOT-1178, POOT-ADR-0103). An Intel NPU computes in FP16, and a vendor compiler handed an F32
//! graph narrows what it computes silently. Poot makes that step its own: when the target records a
//! [`NarrowingContract`](poot_target::NarrowingContract), [`narrow_to_device_precision`] rewrites what the
//! graph computes over F16 values, with a `Cast` to F16 at each F32 region input the arithmetic reads and one
//! back to F32 at each computed F32 result, and the contract bounds the error of the region as a whole against
//! its F32 evaluation (interior values are not converted op by op: the graph's F16 types describe the region's
//! interface, and the interior precision is the vendor compiler's at the pinned version, see
//! `NarrowingContract`). The casts are graph equations, so the program's published numerics class carries the
//! narrowing. With no contract an F32 equation that computes is refused with
//! [`Capability::NarrowingContract`], and BF16 or F64 arithmetic, which no contract covers, with
//! [`Capability::Arithmetic`].
//!
//! The greedy `SampleToken` lowers to [`VpuOp::GreedyPick`] (POOT-1710); the draws are refused. It picks from
//! the values the device computed, so its token is exact over those and can differ from an F32 device's where
//! two logits are closer than the narrowing error. Because the logits are not published once the pick reads
//! them, the range check of results never sees them: the pick itself takes a magnitude at the contract's range
//! edge or past it as not finite, so a saturated overflow faults the request instead of winning.
//!
//! `I32` sums and products are computed as the words they are (POOT-1711): they wrap, nothing narrows them and
//! no contract is needed. Every other `I32` arithmetic is refused.
//!
//! Data movement is bit exact (POOT-1694): a value the graph only moves is never narrowed, contract or not. For
//! F32 that takes more than leaving its dtype alone, because the vendor compiler converts FP32 tensors it only
//! moves too, so such a value crosses the device as I32 words ([`plan_vpu_region`]).
//!
//! A range (`Iota`) has no lowering. Before the narrowing, `compile` folds each one into a constant the region
//! reads, a value from outside like a weight, and merges equal values, so the narrowing and the planner judge
//! the same values by the same readers (POOT-1702).

use std::collections::{HashMap, HashSet};

use crate::vpu_bounds::admit_divisor;
use crate::vpu_native::{NativeOp, native_op};
use crate::{VpuElem, VpuInput, VpuNode, VpuOp, VpuRegion, VpuScalar, VpuTensor, VpuValue};
use poot_graph_ir::op::{ElementwiseBinOp, ElementwiseUnOp, RedOp, SampleRule};
use poot_graph_ir::{
    Atom, EditError, Eqn, ForwardSlotMap, Graph, GraphEdit, IndexRange, LayerIndex, OpKind, Scalar,
    Slot, Storage, TensorType, ValueId, ValueMeta,
};
use poot_graph_plan::{Capability, NpuRegionRefusal, Region, StorageGap};
use poot_target::{VpuCaps, VpuTargetId};
use poot_tensor::DType;

/// Every equation of `graph` the Intel NPU `caps` refuses, in program order, each with its typed refusal.
/// [`plan_vpu_region`] stops at the first refusal; this plans every equation on its own, so a caller sees
/// the whole list of what stands between a graph and the NPU (the first refusal alone hides every other
/// op class). The graph is prepared as `compile` prepares it: ranges folded into constants and equal values
/// merged, then narrowed under a target's contract.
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

    let narrowed = poot_graph_plan::fold_iota(graph)
        .and_then(|folded| poot_graph_plan::cse(&folded))
        .and_then(|merged| narrow_to_device_precision(&merged, caps))
        .and_then(|narrowed| crate::vpu_native::form_native_ops(&narrowed))
        .expect("preparing a valid graph is a valid graph");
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
/// has already made every F32 value a contract-carrying target computes, or computes on, an F16 one (an F32
/// value the graph only moves keeps its dtype, and no arithmetic reads it), so F32 arithmetic that reaches the
/// planner has no contract.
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
    // I32 sums and products: exact words that wrap, as poot defines them and the device computes them (measured on
    // NPU4, driver compiler 8.3, on operands up to both ends of the range). Nothing narrows them and no contract
    // bounds them: they are the slot addresses a paged KV view computes.
    let words = |op: VpuOp| -> Result<Lowered, Capability> {
        let operands = eqn
            .inputs
            .iter()
            .map(|operand| match operand {
                Atom::Value(id) if g.aval(*id).dtype == DType::I32 => {
                    Ok(LoweredOperand::Value(*id))
                }
                Atom::Lit(scalar @ Scalar::I32(_)) => {
                    Ok(LoweredOperand::Scalar(carried_scalar(*scalar)))
                }
                Atom::Value(_) | Atom::Lit(_) => Err(Capability::DtypeLowering),
            })
            .collect::<Result<_, _>>()?;
        Ok(Lowered {
            op,
            operands,
            out: tensor(out_elem)?,
        })
    };
    // Data movement: in any width the device carries; a literal keeps its own value and dtype. What keeps an F32
    // move bit exact is how `plan_vpu_region` carries its values.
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
    match native_op(g, eqn) {
        Some(NativeOp::Rms { epsilon }) => {
            return arithmetic(VpuOp::Rms {
                epsilon: epsilon.to_bits(),
            });
        }
        Some(NativeOp::Swish) => return arithmetic(VpuOp::Swish),
        None => {}
    }
    let Some((op, class)) = opset_op(&eqn.op) else {
        return Err(unsupported(&eqn.op));
    };
    match class {
        OpClass::Arithmetic
            if out.dtype == DType::I32 && matches!(op, VpuOp::Add | VpuOp::Multiply) =>
        {
            words(op)
        }
        OpClass::Arithmetic => {
            let divides = op == VpuOp::Divide;
            let mut lowered = arithmetic(op)?;
            // The device's bare divide is correct only for some divisors; a proven divisor past `2^14` or with a
            // negative sign lowers to `ScaledDivide`.
            if divides {
                lowered.op = admit_divisor(g, caps, eqn)?;
            }
            Ok(lowered)
        }
        OpClass::Movement => movement(op),
        OpClass::Pick => {
            // The device compares in its arithmetic width, so an F32 operand is picked from only under the
            // contract, as the widening of the value `narrow_to_device_precision` narrowed. The contract's
            // range is the magnitude from which the pick takes a value as not finite: the device saturates
            // overflows to it.
            let Some(contract) = caps.narrowing else {
                return Err(Capability::NarrowingContract { dtype: DType::F32 });
            };
            let &[Atom::Value(logits)] = eqn.inputs.as_slice() else {
                return Err(Capability::DtypeLowering);
            };
            if g.aval(logits).dtype != DType::F32 {
                return Err(Capability::DtypeLowering);
            }
            let edge = VpuScalar::F32((contract.max_magnitude as f32).to_bits());
            Ok(Lowered {
                op,
                operands: vec![LoweredOperand::Value(logits), LoweredOperand::Scalar(edge)],
                out: tensor(out_elem)?,
            })
        }
        OpClass::Write => {
            // The update is stored as it is: a write that narrows on the store is not a movement.
            if operand_dtype(&eqn.inputs[0]) != operand_dtype(&eqn.inputs[1]) {
                return Err(Capability::DtypeLowering);
            }
            if op == VpuOp::ScatterUpdate {
                declared_slots(g, eqn)?;
            }
            movement(op)
        }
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

/// A row write's slot map is declared inside `[-1, pool)`, where `pool` is the leading extent of the tensor
/// written: the lowered graph writes row `slot` of it for every slot but `-1` and checks no index itself, so
/// the lowering takes only a map whose words the host has already held to that range.
fn declared_slots(g: &Graph, eqn: &Eqn) -> Result<(), Capability> {
    let pool_slots = g.aval(eqn.out).shape.first().copied().unwrap_or(0);
    let written = i64::try_from(pool_slots)
        .ok()
        .and_then(|end| IndexRange::new(i64::from(ForwardSlotMap::PADDING), end));
    let declared = match eqn.inputs.get(2) {
        Some(Atom::Value(slots)) => g.meta(*slots).range(),
        _ => None,
    };
    match (declared, written) {
        (Some(declared), Some(written)) if declared.within(&written) => Ok(()),
        _ => Err(Capability::ScatterSlotRange { pool_slots }),
    }
}

/// How an opset op's dtypes are checked.
enum OpClass {
    /// Computes in the device's arithmetic width: the output and every operand must be native.
    Arithmetic,
    /// Moves bits: any width the device carries.
    Movement,
    /// A write of an update into a copy of a tensor: moves bits, and the update has the tensor's dtype.
    Write,
    /// A `Convert`: between F16 and F32.
    Convert,
    /// A pick of an index from float values: its operand keeps its declared dtype, and its result is `I32`.
    Pick,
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
            (VpuOp::DynamicUpdateSlice { axis: *axis }, OpClass::Write)
        }
        OpKind::ScatterUpdate => (VpuOp::ScatterUpdate, OpClass::Write),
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
        OpKind::SampleToken {
            rule: SampleRule::Greedy,
        } => (VpuOp::GreedyPick, OpClass::Pick),
        _ => return None,
    })
}

/// Why an op [`opset_op`] has no lowering for is refused. Exhaustive over `OpKind`, so a new variant fails to
/// compile until it is assigned one.
fn unsupported(op: &OpKind) -> Capability {
    match op {
        // A collective is a cut between stage programs on every target.
        OpKind::AllReduce { .. } | OpKind::AllGather { .. } => Capability::CollectiveInStage,
        // A compile-time constant on every target: `compile` folds it before it plans.
        OpKind::Iota { .. } => Capability::UnfoldedIota,
        OpKind::Binary(_)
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
/// An F32 value the graph only moves ([`moved_values`]) is in the region as I32 words. The vendor compiler
/// converts every FP32 tensor of a graph to FP16, one the graph only moves included, and moves 32-bit integer
/// words bit for bit (measured on NPU4, driver compiler 8.3). So an F32 value an equation moves or an argument
/// carries is FP32 in the region only where a `Convert` reads or writes it. A move of F32 values the graph also
/// computes on cannot be carried either way: [`narrow_to_device_precision`] narrows it under a contract, and
/// with none it is refused here.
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
    let words = moved_values(g);
    let lowered = graph
        .eqns()
        .iter()
        .map(|eqn| {
            let mut lowered = lower_eqn(g, eqn, caps).map_err(|missing| NpuRegionRefusal::Eqn {
                eqn: eqn.out,
                missing,
            })?;
            if words.contains(&eqn.out) {
                lowered.out.elem = VpuElem::I32;
            } else if g.aval(eqn.out).dtype == DType::F32 && moves(g, eqn) {
                return Err(NpuRegionRefusal::Eqn {
                    eqn: eqn.out,
                    missing: Capability::NarrowingContract { dtype: DType::F32 },
                });
            }
            Ok(lowered)
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Values are numbered inputs first, then each node's output, in order.
    let mut numbering: HashMap<ValueId, VpuValue> = HashMap::new();
    let mut inputs: Vec<VpuInput> = Vec::with_capacity(region.reads().len());
    for &id in region.reads() {
        numbering.insert(id, VpuValue(inputs.len() as u32));
        let mut input = input_of(g, id)?;
        if words.contains(&id) {
            input.tensor.elem = VpuElem::I32;
        }
        inputs.push(input);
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

/// Whether `eqn` only moves elements: every element of its output is an element of an operand, unchanged. A
/// row write does when it stores its update in the update's own dtype (an f32 update stored into a two-byte
/// tensor is rounded by the store). No conversion does, a widening one included: the words an F32 value is
/// carried as ([`moved_values`]) are not a value a graph can convert into.
fn moves(graph: &Graph, eqn: &Eqn) -> bool {
    let dtype = |operand: Option<&Atom>| match operand {
        Some(Atom::Value(id)) => Some(graph.aval(*id).dtype),
        Some(Atom::Lit(scalar)) => Some(scalar.dtype()),
        None => None,
    };
    match opset_op(&eqn.op) {
        Some((_, OpClass::Movement)) => true,
        Some((_, OpClass::Write)) => dtype(eqn.inputs.first()) == dtype(eqn.inputs.get(1)),
        Some((_, OpClass::Convert | OpClass::Arithmetic | OpClass::Pick)) | None => false,
    }
}

/// The F32 values of `graph`, inputs and results, that the program only moves. Moves link F32 values into
/// groups (a move's result with each F32 value it reads), and a group is only moved when no value of it is made
/// or read by an equation that is not a move. A group is judged whole because its values cross the device one
/// way: as F32 the graph converts, or as words it moves. So a value the program computes on anywhere is not
/// only moved, and neither is any other move of it.
fn moved_values(graph: &Graph) -> HashSet<ValueId> {
    let mut linked: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut computed: Vec<ValueId> = Vec::new();
    for eqn in graph.eqns() {
        let operands: Vec<ValueId> = eqn
            .inputs
            .iter()
            .filter_map(|operand| match operand {
                Atom::Value(id) => Some(*id),
                Atom::Lit(_) => None,
            })
            .chain([eqn.out])
            .filter(|&id| graph.aval(id).dtype == DType::F32)
            .collect();
        seen.extend(&operands);
        if !moves(graph, eqn) {
            computed.extend(operands);
        } else if graph.aval(eqn.out).dtype == DType::F32 {
            for operand in operands {
                linked.entry(operand).or_default().push(eqn.out);
                linked.entry(eqn.out).or_default().push(operand);
            }
        }
    }
    // What a computation touches takes its whole group with it.
    let mut touched: HashSet<ValueId> = HashSet::new();
    while let Some(value) = computed.pop() {
        if touched.insert(value) {
            computed.extend(linked.get(&value).into_iter().flatten());
        }
    }
    seen.retain(|value| !touched.contains(value));
    seen
}

/// The graph transform that makes the narrowing of F32 values to the device's arithmetic width explicit
/// (POOT-1178, POOT-1215). Every F32 value the graph computes, or computes on, becomes an F16 one; each F32
/// value such an equation reads from outside (a weight, a slot, carried state) is converted once by a `Cast`
/// placed before its first reader, and each narrowed value the graph publishes (the result, a witness, an
/// export, a carried-state next value) is converted back by a `Cast` and published as the F32 value it was.
/// Nothing in between is converted: the contract bounds the region's error as a whole, so an interior
/// reduction runs in the device's width once. The casts are ordinary equations, so [`implied_numerics`] sees
/// the narrowing a program carries.
///
/// A value the program only moves ([`moved_values`]: the rows a handoff gathers and writes) is not narrowed. It
/// keeps its declared dtype and every bit of what it was read from: [`plan_vpu_region`] carries it through the
/// device as words.
///
/// An equation the opset has no op for is left as the graph states it: its output is not narrowed, and a narrowed
/// value it reads is converted back by a `Cast` to F32 before it. An op may require its operands' declared
/// dtypes, and narrowing them would make the graph invalid instead of letting the planner refuse the equation by
/// its op and the missing capability.
///
/// A pick (`SampleToken`) reads F32 logits by its own rule and defines an `I32` result, so its operand stays
/// F32: a narrowed one is widened back as for an op with no opset op, and any other F32 value it reads is
/// narrowed and widened for it. What the pick compares is therefore always a value the device's width holds.
///
/// A graph for a target with no contract is returned as it is: its F32 arithmetic is refused by the planner.
///
/// `graph` is one `compile` prepared: every range folded into a constant, and equal constants and equations
/// merged. A value is judged by what reads it, so one the graph still spelled twice could be judged two ways.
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
    let moved = moved_values(graph);
    let class = |eqn: &Eqn| opset_op(&eqn.op).map(|(_, class)| class);
    let lowers = |eqn: &Eqn| class(eqn).is_some();
    // The F32 values the region narrows.
    let narrowed: HashSet<ValueId> = graph
        .eqns()
        .iter()
        .filter(|eqn| graph.aval(eqn.out).dtype == DType::F32 && !moved.contains(&eqn.out))
        .filter(|eqn| lowers(eqn))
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
    // The F32 values from outside the narrowed set that a pick reads, each narrowed and widened once.
    let mut round_trips: HashMap<ValueId, ValueId> = HashMap::new();
    for eqn in graph.eqns() {
        let mut eqn = eqn.clone();
        let class = class(&eqn);
        let picks = matches!(class, Some(OpClass::Pick));
        // A move of moved values reads its operands as they are.
        let converts_operands = !moved.contains(&eqn.out);
        for operand in &mut eqn.inputs {
            let Atom::Value(id) = operand else {
                continue;
            };
            // A pick and an equation with no opset op read what the graph declares: a narrowed operand is
            // converted back to F32 once, like a published value.
            if class.is_none() || picks {
                if narrowed.contains(id) {
                    let widened = *exits.entry(*id).or_insert_with(|| {
                        cast(&mut edit, &mut eqns, graph, *id, *id, DType::F32, eqn.layer)
                    });
                    *operand = Atom::Value(widened);
                } else if picks && is_f32(*id) {
                    // The device compares in its own width, so what a pick reads is narrowed to it first,
                    // in the graph like every other narrowing.
                    let widened = *round_trips.entry(*id).or_insert_with(|| {
                        let entry = *entries.entry(*id).or_insert_with(|| {
                            cast(&mut edit, &mut eqns, graph, *id, *id, narrower, eqn.layer)
                        });
                        cast(
                            &mut edit,
                            &mut eqns,
                            graph,
                            entry,
                            *id,
                            DType::F32,
                            eqn.layer,
                        )
                    });
                    *operand = Atom::Value(widened);
                }
                continue;
            }
            if !converts_operands || !is_f32(*id) || narrowed.contains(id) {
                continue;
            }
            let entry = *entries.entry(*id).or_insert_with(|| {
                cast(&mut edit, &mut eqns, graph, *id, *id, narrower, eqn.layer)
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
            let widened = cast(&mut edit, &mut eqns, graph, out, out, DType::F32, layer);
            exits.insert(out, widened);
        }
    }
    *edit.eqns_mut() = eqns;
    edit.remap_results(|value| exits.get(&value).copied().unwrap_or(value));
    edit.commit()
}

/// A `Cast` of `source`, which holds the elements of `graph`'s value `of`, to `to`, appended to `eqns`: the
/// narrowing of `of` to the device's width, or the widening of its narrowed value back to what `graph` declares.
fn cast(
    edit: &mut GraphEdit,
    eqns: &mut Vec<Eqn>,
    graph: &Graph,
    source: ValueId,
    of: ValueId,
    to: DType,
    layer: Option<LayerIndex>,
) -> ValueId {
    let out = edit.values_mut().push(ValueMeta::new(
        TensorType::new(graph.aval(of).shape.clone(), to),
        Storage::Device,
        None,
    ));
    eqns.push(Eqn {
        op: OpKind::Cast { to },
        inputs: vec![Atom::Value(source)],
        out,
        layer,
    });
    out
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
        BoundaryId, Builder, ComputedConst, ElementwiseBinOp, ElementwiseUnOp, Graph, Outputs,
        RedOp, Scalar, TensorType, Traced,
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

    /// The narrowing and then the region, as `compile` plans a graph the passes ahead of the narrowing leave as
    /// it is: no range, nothing spelled twice.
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
    /// result, with the opset's name for it; a divide's divisor is a literal here, one the lowering admits.
    /// Mutation: lower `Sub` as `Add` in `opset_op`; the `Subtract` row fails.
    #[test]
    fn each_elementwise_primitive_lowers_to_its_opset_layer() {
        let divide = graph_of(|b| {
            let x = b.constant("x", f(DType::F16, &[2, 3])).unwrap();
            b.binary_scalar(ElementwiseBinOp::Div, x, Scalar::F32(3.0))
                .unwrap()
        });
        assert_eq!(
            layer_kinds(&divide),
            [
                "Parameter/opset1",
                "Const/opset1",
                "Divide/opset1",
                "Result/opset1"
            ]
        );
        for (op, layer) in [
            (ElementwiseBinOp::Sub, "Subtract"),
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

    /// The region of the one graph artifact `compile` builds for `g` on an Intel NPU of `caps`: the production
    /// path, on which every range is a constant the region reads.
    fn compiled_region(g: &Graph, caps: VpuCaps) -> Result<VpuRegion, CompileError> {
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let target = Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps,
        });
        let program = compile(g, &target, &options)?;
        Ok(
            super::plan_vpu_region(program.graph(), &program.regions()[0], &caps)
                .expect("the region of a compiled program plans"),
        )
    }

    /// The element types of the region's arguments and its nodes' ops with the types they define.
    fn typed(region: &VpuRegion) -> (Vec<VpuElem>, Vec<(VpuOp, VpuElem)>) {
        let inputs = region
            .inputs
            .iter()
            .map(|input| input.tensor.elem)
            .collect();
        let nodes = region
            .nodes
            .iter()
            .map(|node| (node.op.clone(), node.out.elem))
            .collect();
        (inputs, nodes)
    }

    /// An F32 range the graph only moves is not narrowed under the contract: FP16 holds no odd integer past
    /// 2048, and the range crosses the device as words.
    /// Mutation: in `front_end` (poot-graph-plan) run no `fold_iota` before the narrowing; the range's equation
    /// counts as a computation and the moves gain `Convert`s to F16.
    #[test]
    fn an_f32_range_the_graph_only_moves_is_not_narrowed() {
        let g = graph_of(|b| {
            let range = b.iota(4096).unwrap();
            let folded = b.reshape(range, vec![64, 64]).unwrap();
            b.transpose(folded, vec![1, 0]).unwrap()
        });
        let region = compiled_region(&g, narrowing_caps()).unwrap();
        assert_eq!(
            typed(&region),
            (
                vec![VpuElem::I32],
                vec![
                    (VpuOp::Reshape, VpuElem::I32),
                    (VpuOp::Transpose { perm: vec![1, 0] }, VpuElem::I32),
                ]
            )
        );
    }

    /// F32 data a move joins with a range is still only moved.
    /// Mutation: in `front_end` (poot-graph-plan) run no `fold_iota` before the narrowing; the data gains a
    /// `Convert` to F16.
    #[test]
    fn f32_data_a_move_joins_with_a_range_is_not_narrowed() {
        let g = graph_of(|b| {
            let data = b.constant("data", f(DType::F32, &[4])).unwrap();
            let range = b.iota(4).unwrap();
            b.concat(0, &[data, range]).unwrap()
        });
        let region = compiled_region(&g, narrowing_caps()).unwrap();
        assert_eq!(
            typed(&region),
            (
                vec![VpuElem::I32, VpuElem::I32],
                vec![(VpuOp::Concat { axis: 0 }, VpuElem::I32)]
            )
        );
    }

    /// An F32 range the graph computes on is a value from outside like a weight: it is bound as F32 and
    /// converted once on entry, and the add that reads it computes in F16.
    /// Mutation: in `narrow_to_device_precision` convert no operand that is a computed constant; the add's
    /// operand dtypes differ and the narrowed graph is invalid.
    #[test]
    fn an_f32_range_the_graph_computes_on_is_converted_on_entry() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[4])).unwrap();
            let range = b.iota(4).unwrap();
            b.binary(ElementwiseBinOp::Add, x, range).unwrap()
        });
        let region = compiled_region(&g, narrowing_caps()).unwrap();
        assert_eq!(
            typed(&region),
            (
                vec![VpuElem::F32, VpuElem::F32],
                vec![
                    (VpuOp::Convert, VpuElem::F16),
                    (VpuOp::Convert, VpuElem::F16),
                    (VpuOp::Add, VpuElem::F16),
                    (VpuOp::Convert, VpuElem::F32),
                ]
            )
        );
    }

    /// `compile`'s region for a graph that exports a reshape of the range `moved` spells and adds F32 data to
    /// the range `computed` spells: two spellings of `0, 1, 2, 3` in F32.
    fn spelled_twice(
        moved: impl FnOnce(&Builder) -> Traced,
        computed: impl FnOnce(&Builder) -> Traced,
    ) -> (Vec<VpuElem>, Vec<(VpuOp, VpuElem)>) {
        let b = Builder::for_tests();
        let moved = b.reshape(moved(&b), vec![2, 2]).unwrap();
        let x = b.constant("x", f(DType::F32, &[4])).unwrap();
        let sum = b.binary(ElementwiseBinOp::Add, x, computed(&b)).unwrap();
        let outputs = Outputs::new(sum).with_export(BoundaryId(moved.id()), moved);
        let region = compiled_region(&b.finish(outputs).unwrap(), narrowing_caps()).unwrap();
        typed(&region)
    }

    /// What [`spelled_twice`] plans: the two spellings are one range argument, which the add computes on, so it
    /// is converted once on entry for both readers and the reshape is narrowed with it.
    fn one_narrowed_range() -> (Vec<VpuElem>, Vec<(VpuOp, VpuElem)>) {
        (
            vec![VpuElem::F32, VpuElem::F32],
            vec![
                (VpuOp::Convert, VpuElem::F16),
                (VpuOp::Reshape, VpuElem::F16),
                (VpuOp::Convert, VpuElem::F32),
                (VpuOp::Convert, VpuElem::F16),
                (VpuOp::Add, VpuElem::F16),
                (VpuOp::Convert, VpuElem::F32),
            ],
        )
    }

    /// A range built twice, one only moved and one computed on, is one value to the narrowing, as it is to the
    /// planner.
    /// Mutation: in `front_end` (poot-graph-plan) run no `cse` before the narrowing; the two are merged after it
    /// and the compile is refused at the reshape, left in F32 over a value the add computes on.
    #[test]
    fn two_calls_of_a_range_are_one_value_to_the_narrowing() {
        let range = |b: &Builder| b.iota(4).unwrap();
        assert_eq!(spelled_twice(range, range), one_narrowed_range());
    }

    /// The same for two declarations of one computed constant.
    /// Mutation: in `front_end` (poot-graph-plan) run no `cse` before the narrowing; the same refusal.
    #[test]
    fn two_declarations_of_a_computed_range_are_one_value_to_the_narrowing() {
        let range = |b: &Builder| b.computed(declared_range()).unwrap();
        assert_eq!(spelled_twice(range, range), one_narrowed_range());
    }

    /// And for a range built by its equation and declared as the constant the equation folds into.
    /// Mutation: in `front_end` (poot-graph-plan) run `cse` before `fold_iota` ahead of the narrowing; the two
    /// are not yet one constant when `cse` looks, and the compile is refused as above.
    #[test]
    fn a_range_call_and_its_declared_constant_are_one_value_to_the_narrowing() {
        assert_eq!(
            spelled_twice(
                |b| b.iota(4).unwrap(),
                |b| b.computed(declared_range()).unwrap()
            ),
            one_narrowed_range()
        );
    }

    /// The constant `iota(4)` folds into.
    fn declared_range() -> ComputedConst {
        ComputedConst::Iota {
            len: 4,
            dtype: DType::F32,
        }
    }

    /// The table has no lowering for a range's equation: `compile` folds it into a constant, and a graph that
    /// reaches the table with one is refused by name, as on every other target.
    /// Mutation: give `unsupported` the opset arm for `Iota`; the refusal names the opset.
    #[test]
    fn an_unfolded_range_is_refused_by_name() {
        for g in [
            graph_of(|b| b.iota(4).unwrap()),
            graph_of(|b| b.iota_i32(4).unwrap()),
        ] {
            let refused = refusal(narrowed_region(&g, &narrowing_caps()));
            assert_eq!(refused.missing, Capability::UnfoldedIota);
            assert_eq!(refused.eqn, g.eqns()[0].out);
        }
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

        const SHARE: &[ShareMechanism] = &[ShareMechanism::DmaBuf];
        let memory = |export, import| MemoryTopology {
            domain: MemoryDomain::Host,
            share: ShareMechanisms { export, import },
            staging: Queried::Unknown,
            visibility_ns: Queried::Unknown,
            completion_wait_ns: Queried::Unknown,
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

    /// POOT-1694: a handoff only moves rows, so an Intel NPU narrows none of it. Under its narrowing contract the
    /// f32 homes hand off both ways: the NPU's stage compiles bit exact, its region holds no conversion, and no
    /// argument of it is under the contract's range. (The decode step that writes these states computes on them,
    /// and is narrowed as any arithmetic is.)
    /// Mutation: make `moved_values` return the empty set; the handoff out of the NPU is refused as
    /// `InexactStage`. Mutation: remove the `ScatterUpdate` arm of `opset_op`; the handoff into the NPU is
    /// refused as `VpuOpset`.
    #[test]
    fn a_handoff_out_of_and_into_a_narrowing_intel_npu_converts_nothing() {
        use poot_graph_ir::analysis::Tier2Class;
        use poot_graph_plan::handoff::{HandoffCapacity, compile_handoff};
        use poot_graph_plan::multi_device::{DeviceId, plan_residency};
        use poot_graph_plan::staged::TargetSet;
        use poot_target::{Backend, DeviceCaps, MemoryDomain, MemoryTopology, ShareMechanisms};

        let graph = f32_state_step();
        let memory = MemoryTopology {
            domain: MemoryDomain::Host,
            share: ShareMechanisms {
                export: &[],
                import: &[],
            },
            staging: Queried::Unknown,
            visibility_ns: Queried::Unknown,
            completion_wait_ns: Queried::Unknown,
            host_memory_bytes: Queried::Known(64 << 30),
        };
        let gpu = Target::Gpu {
            backend: Backend::Nvptx,
            caps: DeviceCaps {
                memory_budget_bytes: Some(1 << 30),
                ..DeviceCaps::ptx_default()
            },
        };
        let caps = VpuCaps {
            memory_budget_bytes: Queried::Known(1 << 30),
            ..narrowing_caps()
        };
        let target = Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps,
        });
        let (npu, other) = (DeviceId(0), DeviceId(1));
        let targets = TargetSet::new(vec![(npu, target, memory), (other, gpu, memory)]).unwrap();
        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let plan = plan_residency(&graph, &targets, &[npu, other], &options)
            .expect("each device homes the states");
        for state in ["mix", "kv.k"] {
            let home = plan.home_on(state, npu).expect("a home on the NPU");
            assert_eq!(home.stored.aval.dtype, DType::F32, "{state}");
        }
        let capacity = HandoffCapacity {
            rows: std::num::NonZeroUsize::new(3).unwrap(),
            pool_slots: None,
        };
        for (from, to, stage) in [(npu, other, 0), (other, npu, 1)] {
            let program = compile_handoff(&plan, from, to, capacity, &targets, &options)
                .unwrap_or_else(|error| panic!("{from:?} to {to:?}: {error}"));
            let (_, device, compiled) = program.stages().nth(stage).unwrap();
            assert_eq!(device, npu);
            assert_eq!(compiled.numerics_class(), Tier2Class::BitExact);
            let region =
                super::plan_vpu_region(compiled.graph(), &compiled.regions()[0], &caps).unwrap();
            let converts: Vec<_> = region
                .nodes
                .iter()
                .filter(|node| node.op == VpuOp::Convert)
                .collect();
            assert!(converts.is_empty(), "{from:?} to {to:?}: {converts:?}");
            // No tensor of the graph is FP32: every f32 argument is taken as its words.
            let ir = emit_vpu(&region).unwrap();
            assert!(!ir.xml.contains("FP32"), "{from:?} to {to:?}: {}", ir.xml);
            let artifact = artifact_of(compiled);
            let f32_arguments: Vec<_> = artifact
                .inputs()
                .iter()
                .chain(artifact.outputs())
                .filter(|binding| binding.storage() == poot_target::BufferStorage::f32())
                .collect();
            assert!(!f32_arguments.is_empty());
            assert!(
                f32_arguments.iter().all(|binding| binding.carries_words()),
                "{from:?} to {to:?}: {f32_arguments:?}"
            );
        }
    }

    /// One step over two f32 states of four sequences: a recurrent matrix that adds a weight, and a KV cache of
    /// eight positions whose first is written with a weight's rows.
    fn f32_state_step() -> Graph {
        use poot_graph_ir::{Outputs, StateRole};
        let b = Builder::for_tests();
        let mix = b
            .state_input("mix", f(DType::F32, &[4, 8]), StateRole::Recurrent)
            .unwrap();
        let drive = b.constant("drive", f(DType::F32, &[4, 8])).unwrap();
        let next = b.binary(ElementwiseBinOp::Add, mix, drive).unwrap();
        let cache = b
            .state_input(
                "kv.k",
                f(DType::F32, &[4, 2, 8, 4]),
                StateRole::Positional { axis: 2 },
            )
            .unwrap();
        let row = b.constant("row", f(DType::F32, &[4, 2, 1, 4])).unwrap();
        let written = b.dynamic_update_slice(cache, row, 0, 2).unwrap();
        b.finish(Outputs::new(next).with_state(&[(mix, next), (cache, written)]))
            .unwrap()
    }

    /// The artifact the NPU's region loader builds for `program`, without a device.
    fn artifact_of(program: &poot_graph_plan::Program) -> poot_npu_artifacts::VpuGraphArtifact {
        use poot_executor::RegionLoader;
        let compiled = crate::region_loader::VpuRegionLoader::new(VpuTargetId::Npu4)
            .compile_region(program, &program.regions()[0], std::num::NonZeroU64::MAX)
            .expect("the region loads");
        let poot_codegen::KernelCode::Vpu(artifact) = compiled.kernel.code() else {
            panic!("an Intel NPU region is a graph");
        };
        artifact.clone()
    }

    /// The equations of `graph` after the narrowing, each as its op and the dtype it produces.
    fn narrowed_eqns(graph: &Graph) -> Vec<(OpKind, DType)> {
        let narrowed = narrow_to_device_precision(graph, &narrowing_caps()).unwrap();
        narrowed
            .eqns()
            .iter()
            .map(|eqn| (eqn.op.clone(), narrowed.aval(eqn.out).dtype))
            .collect()
    }

    /// A value the program only moves keeps its dtype, and nothing converts it: here f32 rows gathered from an
    /// f32 table and transposed into the result. The vendor compiler would round an FP32 tensor, so the region
    /// holds those values, the table argument included, as I32 words.
    /// Mutation: make `moved_values` return the empty set; the chain gains its casts. Mutation: leave the elem
    /// overrides out of `plan_vpu_region`; the region declares the table and the rows FP32.
    #[test]
    fn a_value_the_graph_only_moves_is_not_narrowed() {
        let gathered = graph_of(|b| {
            let table = b.constant("table", f(DType::F32, &[6, 4])).unwrap();
            let ids = b.constant("ids", f(DType::I32, &[2])).unwrap();
            let rows = b.gather(table, 0, ids).unwrap();
            b.transpose(rows, vec![1, 0]).unwrap()
        });
        assert_eq!(
            narrowed_eqns(&gathered),
            [
                (OpKind::Gather { axis: 0 }, DType::F32),
                (OpKind::Transpose { perm: vec![1, 0] }, DType::F32),
            ]
        );
        let region = narrowed_region(&gathered, &narrowing_caps()).unwrap();
        assert_eq!(
            region
                .inputs
                .iter()
                .map(|i| i.tensor.elem)
                .collect::<Vec<_>>(),
            [VpuElem::I32, VpuElem::I32]
        );
        assert!(
            region
                .nodes
                .iter()
                .all(|node| node.out.elem == VpuElem::I32),
            "{region:?}"
        );
    }

    /// What the program computes on is narrowed as before, however it is moved: a move that arithmetic reads
    /// (here also a published carried value), another move of a value arithmetic reads, a move of a computed
    /// value, a row write whose update is computed, and a move of a widened f16 value (a conversion is a
    /// computation). Each is converted on entry and computes in f16.
    /// Mutation: in `moved_values`, drop the loop that spreads `touched` along `linked` (take only the values
    /// the computing equations name); the second move of `s` stays f32 over an operand read as f32 words.
    #[test]
    fn a_value_the_graph_computes_on_is_narrowed_however_it_is_moved() {
        use poot_graph_ir::{Outputs, StateRole};
        let transposed = OpKind::Transpose { perm: vec![1, 0] };
        let add = OpKind::Binary(ElementwiseBinOp::Add);
        let to = |to| OpKind::Cast { to };

        // `moved` is published as it is moved, and the add computes on it.
        let b = Builder::for_tests();
        let carried = b
            .state_input("s", f(DType::F32, &[2, 2]), StateRole::Recurrent)
            .unwrap();
        let moved = b.transpose(carried, vec![1, 0]).unwrap();
        let sum = b.binary(ElementwiseBinOp::Add, moved, moved).unwrap();
        let shared = b
            .finish(Outputs::new(sum).with_state(&[(carried, moved)]))
            .unwrap();
        assert_eq!(
            narrowed_eqns(&shared),
            [
                (to(DType::F16), DType::F16),
                (transposed.clone(), DType::F16),
                (to(DType::F32), DType::F32),
                (add.clone(), DType::F16),
                (to(DType::F32), DType::F32),
            ]
        );

        // The add computes on `s`, so the transpose of `s` the program only publishes is narrowed with it.
        let b = Builder::for_tests();
        let carried = b
            .state_input("s", f(DType::F32, &[2, 2]), StateRole::Recurrent)
            .unwrap();
        let moved = b.transpose(carried, vec![1, 0]).unwrap();
        let sum = b.binary(ElementwiseBinOp::Add, carried, carried).unwrap();
        let apart = b
            .finish(Outputs::new(sum).with_state(&[(carried, moved)]))
            .unwrap();
        assert_eq!(
            narrowed_eqns(&apart),
            [
                (to(DType::F16), DType::F16),
                (transposed.clone(), DType::F16),
                (to(DType::F32), DType::F32),
                (add.clone(), DType::F16),
                (to(DType::F32), DType::F32),
            ]
        );

        // A widening is a conversion, so what moves a widened value computes it.
        let widened = graph_of(|b| {
            let table = b.constant("table", f(DType::F16, &[2, 2])).unwrap();
            let wide = b.cast(table, DType::F32).unwrap();
            b.transpose(wide, vec![1, 0]).unwrap()
        });
        assert_eq!(
            narrowed_eqns(&widened),
            [
                (to(DType::F16), DType::F16),
                (transposed.clone(), DType::F16),
                (to(DType::F32), DType::F32),
            ]
        );

        // The move of a computed value is a computed value.
        let computed = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[2, 2])).unwrap();
            let sum = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
            b.transpose(sum, vec![1, 0]).unwrap()
        });
        assert_eq!(
            narrowed_eqns(&computed),
            [
                (to(DType::F16), DType::F16),
                (add, DType::F16),
                (transposed, DType::F16),
                (to(DType::F32), DType::F32),
            ]
        );

        // A write of computed rows into a stored f32 tensor computes the whole tensor in f16.
        let written = graph_of(|b| {
            let cache = b.constant("cache", f(DType::F32, &[4, 2])).unwrap();
            let row = b.constant("row", f(DType::F32, &[1, 2])).unwrap();
            let row = b.binary(ElementwiseBinOp::Add, row, row).unwrap();
            b.dynamic_update_slice(cache, row, 1, 0).unwrap()
        });
        let eqns = narrowed_eqns(&written);
        assert_eq!(
            eqns.iter()
                .filter(|(op, _)| matches!(op, OpKind::DynamicUpdateSlice { .. }))
                .map(|(_, dtype)| *dtype)
                .collect::<Vec<_>>(),
            [DType::F16],
            "{eqns:?}"
        );
    }

    /// With no contract nothing narrows a move the program also computes on, and the device cannot carry it: an
    /// FP32 tensor of the graph is rounded by the vendor compiler, and words cannot be converted. It is refused
    /// naming the missing contract, where the same move alone lowers as words.
    /// Mutation: drop the `moves` refusal in `plan_vpu_region`; the transpose lowers as an FP32 tensor.
    #[test]
    fn without_a_contract_a_move_the_program_computes_on_is_refused() {
        use poot_graph_ir::{Outputs, StateRole};
        let step = |converted: bool| {
            let b = Builder::for_tests();
            let carried = b
                .state_input("s", f(DType::F32, &[2, 2]), StateRole::Recurrent)
                .unwrap();
            let moved = b.transpose(carried, vec![1, 0]).unwrap();
            let result = if converted {
                b.cast(moved, DType::F16).unwrap()
            } else {
                moved
            };
            b.finish(Outputs::new(result).with_state(&[(carried, moved)]))
                .unwrap()
        };
        let alone = plan_vpu_region(&step(false), &caps()).expect("a move alone lowers");
        assert_eq!(alone.nodes[0].out.elem, VpuElem::I32);
        let mixed = step(true);
        let refused = refusal(plan_vpu_region(&mixed, &caps()));
        assert_eq!(
            (refused.eqn, refused.missing),
            (
                mixed.eqns()[0].out,
                Capability::NarrowingContract { dtype: DType::F32 }
            )
        );
    }

    /// A row write lowers to one node. Its slot map must be declared inside `[-1, rows)`: the graph checks no
    /// index. A write that would round its update on the store is not a movement, and is refused.
    /// Mutation: leave `declared_slots` out of the `Write` arm of `lower_eqn`; the undeclared and the too-wide
    /// maps lower. Mutation: leave the dtype comparison out of that arm; the f32 update into f16 rows lowers.
    #[test]
    fn a_row_write_needs_a_declared_slot_map_and_an_update_of_its_own_dtype() {
        let write = |base: DType, update: DType, declared: Option<usize>| {
            let g = graph_of(|b| {
                let pool = b.constant("pool", f(base, &[4, 2])).unwrap();
                let rows = b.constant("rows", f(update, &[3, 2])).unwrap();
                let slots = match declared {
                    Some(pool_slots) => b.write_map("w", 3, pool_slots).unwrap(),
                    None => b
                        .slot_named(Slot::Activation, "w", f(DType::I32, &[3]))
                        .unwrap(),
                };
                b.scatter_update(pool, rows, slots).unwrap()
            });
            plan_vpu_region(&g, &caps())
        };
        let region = write(DType::F32, DType::F32, Some(4)).expect("a declared map lowers");
        assert_eq!(
            region
                .nodes
                .iter()
                .map(|n| n.op.clone())
                .collect::<Vec<_>>(),
            [VpuOp::ScatterUpdate]
        );
        for undeclared in [None, Some(5)] {
            assert_eq!(
                refusal(write(DType::F16, DType::F16, undeclared)).missing,
                Capability::ScatterSlotRange { pool_slots: 4 },
                "{undeclared:?}"
            );
        }
        assert_eq!(
            refusal(write(DType::F16, DType::F32, Some(4))).missing,
            Capability::DtypeLowering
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

    /// A greedy pick over logits the graph computes reads the narrowed logits widened back to the F32 the pick
    /// declares: the matrix product computes in F16 between its entry casts, one cast widens it, and the pick's
    /// `I32` pairs are not converted. In the region the pick's second operand is the edge of the contract's range,
    /// and the whole graph compiles for the NPU.
    /// Mutation: in `narrow_to_device_precision` leave a pick's narrowed operand as it is (take the branch only
    /// for an equation with no opset op); the narrowed graph is invalid, the pick's logits being F16.
    #[test]
    fn a_greedy_pick_reads_the_narrowed_logits_widened_back() {
        let g = graph_of(|b| {
            let x = b.constant("x", f(DType::F32, &[1, 4])).unwrap();
            let w = b.constant("w", f(DType::F32, &[4, 8])).unwrap();
            let logits = b.matmul(x, w).unwrap();
            b.sample_token(SampleRule::Greedy, logits, None, None, None)
                .unwrap()
        });
        let to = |to| OpKind::Cast { to };
        let pick = OpKind::SampleToken {
            rule: SampleRule::Greedy,
        };
        let eqns = narrowed_eqns(&g);
        assert_eq!(eqns.len(), 5, "{eqns:?}");
        assert_eq!(eqns[0], (to(DType::F16), DType::F16));
        assert_eq!(eqns[1], (to(DType::F16), DType::F16));
        assert!(matches!(eqns[2], (OpKind::MatMul { .. }, DType::F16)));
        assert_eq!(eqns[3], (to(DType::F32), DType::F32));
        assert_eq!(eqns[4], (pick, DType::I32));

        let region = narrowed_region(&g, &narrowing_caps()).unwrap();
        let ops: Vec<_> = region.nodes.iter().map(|node| node.op.clone()).collect();
        assert_eq!(
            ops,
            [
                VpuOp::Convert,
                VpuOp::Convert,
                VpuOp::MatMul,
                VpuOp::Convert,
                VpuOp::Scalar(VpuScalar::F32(65504.0f32.to_bits())),
                VpuOp::GreedyPick,
            ]
        );
        let pick = region.nodes.last().unwrap();
        assert_eq!(
            (pick.out.elem, pick.out.shape.as_slice()),
            (VpuElem::I32, [1, 2].as_slice())
        );
        assert!(emit_vpu(&region).is_ok());

        let options = CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        };
        let target = Target::Npu(NpuTarget::Vpu {
            target: VpuTargetId::Npu4,
            caps: narrowing_caps(),
        });
        let program = compile(&g, &target, &options).unwrap();
        assert_eq!(program.numerics_class(), Tier2Class::NarrowStorage);
    }

    /// F32 logits the graph does not compute are narrowed and widened for the pick, once however many picks
    /// read them: what a pick compares is a value the device's width holds, and that narrowing is in the graph.
    /// Mutation: drop the round trip in `narrow_to_device_precision`; the pick reads the F32 constant.
    #[test]
    fn a_pick_over_logits_the_graph_does_not_compute_narrows_them_first() {
        let g = graph_of(|b| {
            let logits = b.constant("logits", f(DType::F32, &[2, 5])).unwrap();
            let first = b
                .sample_token(SampleRule::Greedy, logits, None, None, None)
                .unwrap();
            let second = b
                .sample_token(SampleRule::Greedy, logits, None, None, None)
                .unwrap();
            b.concat(0, &[first, second]).unwrap()
        });
        let to = |to| OpKind::Cast { to };
        let pick = OpKind::SampleToken {
            rule: SampleRule::Greedy,
        };
        let eqns = narrowed_eqns(&g);
        assert_eq!(
            eqns,
            [
                (to(DType::F16), DType::F16),
                (to(DType::F32), DType::F32),
                (pick.clone(), DType::I32),
                (pick, DType::I32),
                (OpKind::Concat { axis: 0 }, DType::I32),
            ]
        );
        let region = narrowed_region(&g, &narrowing_caps()).unwrap();
        assert_eq!(
            region.inputs[0].tensor.elem,
            VpuElem::F32,
            "the constant is bound as it is stored"
        );
    }

    /// Only the greedy pick lowers, and only under a contract: the device compares in FP16, so without one the
    /// F32 pick is refused for want of it, and a draw is refused by the op whatever the target records.
    /// Mutation: let `opset_op` give the Gumbel draw the pick's arm too; the draw is refused for its dtype, not
    /// for want of a lowering.
    #[test]
    fn only_a_greedy_pick_under_a_contract_lowers() {
        let sampled = |rule: SampleRule| {
            graph_of(|b| {
                let logits = b.constant("logits", f(DType::F32, &[2, 5])).unwrap();
                match rule {
                    SampleRule::Greedy => b.sample_token(rule, logits, None, None, None),
                    _ => {
                        let noise = b.constant("noise", f(DType::F32, &[2, 5])).unwrap();
                        let params = b.constant("params", f(DType::F32, &[2, 3])).unwrap();
                        b.sample_token(rule, logits, Some(noise), Some(params), None)
                    }
                }
                .unwrap()
            })
        };
        let pick = refusal(narrowed_region(&sampled(SampleRule::Greedy), &caps()));
        assert_eq!(
            pick.missing,
            Capability::NarrowingContract { dtype: DType::F32 }
        );
        let drawn = sampled(SampleRule::Gumbel);
        let draw = refusal(narrowed_region(&drawn, &narrowing_caps()));
        assert_eq!(draw.missing, Capability::VpuOpset);
        assert_eq!(draw.eqn, drawn.eqns()[0].out);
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
