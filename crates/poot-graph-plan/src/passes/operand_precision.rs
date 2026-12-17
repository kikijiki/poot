//! `select_operand_precision` (POOT-1430): the one pass that writes a non-exact [`OperandPrecision`].
//!
//! The pass reads the driver's [`MatmulPrecision`] policy, the float dtypes the target's matrix units take
//! ([`FragmentUnits`]), the dtypes of the op's operands, and one question it puts to the planner: does the op run on
//! a matrix unit when it reads its operands narrowed? The policy is a permission, not an obligation: an op narrows
//! only where a matrix-unit schedule is the cheapest one the planner has (POOT-1476, design 5.2). A decode GEMV, a
//! scalar tiling or a streaming attention rounds for no speed, so it stays `Exact` under any policy. The criterion is a
//! property of the schedule, the caps and the planner's cost model, never of a shape, a model, a benchmark or an
//! environment variable. The planner holds to it: it plans a narrowed op only on a matrix unit and refuses
//! otherwise, so a program never reverts silently to the exact schedule.
//!
//! No operand is range-scaled: a value past f16's range rounds to infinity and reaches the logits as a non-finite
//! value, which serving refuses with a typed error (POOT-1471). The one exception is a BF16 weight a contraction
//! narrows to f16: the pass declares it finite in f16 ([`ValueBound::FiniteIn`]) and the binder refuses a weight
//! that is not, before any upload (POOT-1458).
//!
//! A weight keeps its checkpoint dtype in every program (POOT-1535): a narrowed contraction rounds the staged weight
//! in its fragment staging, a priced term of the same argmin that chose the schedule.

use poot_graph_ir::{
    ActivationQuant, Atom, ContractionHead, EditError, Eqn, FragmentDtype, Graph, KeyLayout,
    MatmulPrecision, OpKind, OperandPrecision, Storage, ValueBound, ValueId,
};
use poot_kernelgen::Q8_1Shape;
use poot_target::{AieCaps, DeviceCaps, FragmentShape, MatrixUnits};

use poot_tensor::DType;

use super::quantize_activations_in_edit;

/// The matrix units a target reports, as the pass reads them: it takes a fragment dtype when the target has a
/// config of it in the one shape the target's kernels lower (a GPU's 16x16x16, the AIE core's 4x8x8). A GPU
/// that cannot say what it has (`Queried::Unknown`) has no unit the pass will narrow for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FragmentUnits {
    units: MatrixUnits,
    lowered: FragmentShape,
}

impl FragmentUnits {
    /// The units a GPU's `caps` report.
    pub(crate) fn of_gpu(caps: &DeviceCaps) -> Self {
        Self {
            units: caps.matrix_units.known().unwrap_or(MatrixUnits::NONE),
            lowered: FragmentShape::M16N16K16,
        }
    }

    /// The units an AIE target's cores have.
    pub(crate) fn of_aie(caps: &AieCaps) -> Self {
        Self {
            units: caps.matrix_units,
            lowered: FragmentShape::M4N8K8,
        }
    }

    /// These units cut down to the `dtype` config alone, or to none when the target has no such config.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn only(self, dtype: FragmentDtype) -> Self {
        Self {
            units: MatrixUnits::of(self.units.config(dtype).cloned()),
            ..self
        }
    }

    pub(super) fn takes(self, dtype: FragmentDtype) -> bool {
        self.units
            .config(dtype)
            .is_some_and(|config| config.shape == self.lowered)
    }
}

/// `g` with every contraction and attention equation reading its operands as `policy` says, where `units` admit it
/// and `on_matrix_unit` (the planner's answer for the equation read narrowed) says a matrix unit runs it. The policy
/// `Exact` returns `g` unchanged. No operand is scaled: a value past f16's range rounds to infinity and the step's
/// logits are refused (POOT-1471).
///
/// # Errors
///
/// `on_matrix_unit`'s own error, unchanged, and an edit the graph check refuses.
pub(crate) fn select_operand_precision<E: From<EditError>>(
    g: &Graph,
    policy: MatmulPrecision,
    units: FragmentUnits,
    on_matrix_unit: impl Fn(&Graph, &Eqn) -> Result<bool, E>,
    on_quantized_activation: impl Fn(&Graph, &Eqn) -> Result<bool, E>,
) -> Result<Graph, E> {
    if policy == MatmulPrecision::Exact {
        return Ok(g.clone());
    }
    let mut edit = g.edit();
    let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    let mut finite_in_f16: Vec<ValueId> = Vec::new();
    let mut any_q8_1 = false;
    for eqn in g.eqns() {
        let mut eqn = eqn.clone();
        if eqn.op.operand_precision() == Some(OperandPrecision::Exact) {
            if policy == MatmulPrecision::QuantizedActivation
                && is_q8_1_eligible_packed(g, &eqn)
                && on_quantized_activation(g, &eqn)?
            {
                eqn.op = eqn
                    .op
                    .with_operand_precision(OperandPrecision::QuantizedActivation(
                        ActivationQuant::Q8_1,
                    ));
                any_q8_1 = true;
                eqns.push(eqn);
                continue;
            }
            if let Some(dtype) = fragment_dtype(g, &eqn, units) {
                let narrowed = eqn
                    .op
                    .with_operand_precision(policy.operand_precision(dtype));
                let probe = Eqn {
                    op: narrowed.clone(),
                    ..eqn.clone()
                };
                if on_matrix_unit(g, &probe)? {
                    eqn.op = narrowed;
                    finite_in_f16.extend(weight_to_bound(g, &eqn, dtype));
                }
            }
        }
        eqns.push(eqn);
    }
    if any_q8_1 {
        quantize_activations_in_edit(g, &mut edit, &mut eqns);
    }
    edit.set_eqns(eqns);
    for weight in finite_in_f16 {
        edit.declare_bound(weight, ValueBound::FiniteIn(FragmentDtype::F16))?;
    }
    Ok(edit.commit()?)
}

/// Whether `eqn` is a `PackedContraction` eligible for `QuantizedActivation(Q8_1)` (FR-003):
/// `ValueMap::Integer` + `OperandStorage::Blocks`, `K > 0 && K % 32 == 0`, and a float activation.
fn is_q8_1_eligible_packed(g: &Graph, eqn: &Eqn) -> bool {
    let OpKind::PackedContraction { descriptor, .. } = &eqn.op else {
        return false;
    };
    let [_, k] = descriptor.shape();
    if !Q8_1Shape::is_eligible(descriptor.format(), k) {
        return false;
    }
    matches!(
        value_dtype(g, eqn, 0),
        Some(DType::F32 | DType::BF16 | DType::F16)
    )
}

/// The weight const of the dense contraction `eqn` when narrowing it to `fragment` can round the weight past the
/// fragment's range: a BF16 weight (f32's exponent range) read in f16 (65504). The caller declares that weight
/// finite in f16, which the binder checks. A weight stored in the fragment's own dtype, or one whose range the
/// fragment holds, needs no bound.
fn weight_to_bound(g: &Graph, eqn: &Eqn, fragment: FragmentDtype) -> Option<ValueId> {
    if fragment != FragmentDtype::F16 {
        return None;
    }
    let head = match &eqn.op {
        OpKind::ContractionEpilogue { head, .. } => *head,
        op => head_of(op)?,
    };
    let ContractionHead::Dense {
        weight: DType::BF16,
        ..
    } = head
    else {
        return None;
    };
    match eqn.inputs.get(1)? {
        Atom::Value(weight) if g.meta(*weight).storage == Storage::Const => Some(*weight),
        _ => None,
    }
}

/// The fragment dtype `eqn`'s products run in on `units`, or `None` when no unit admits the equation.
///
/// Every contraction and attention takes f16 where the target has an f16 fragment, else bf16, whatever its operand
/// dtypes: f16 has three more mantissa bits than bf16 (24-41x lower mean KL,
/// POOT-1454) and costs at most 3% of TTFT and TPOT over bf16 on ROCm
/// (POOT-1458). An operand stored as f16 forces f16 (rounding it to bf16
/// would lose bits it holds). An operand past f16's range becomes infinity; nothing scales it.
fn fragment_dtype(g: &Graph, eqn: &Eqn, units: FragmentUnits) -> Option<FragmentDtype> {
    use FragmentDtype::{Bf16, F16};
    let candidates: &[FragmentDtype] = match &eqn.op {
        OpKind::Attention(_) | OpKind::SelectedAttention(_) => {
            let mut operands = key_value_dtypes(g, eqn)?;
            operands.push(value_dtype(g, eqn, 0)?);
            if !operands
                .iter()
                .all(|dtype| matches!(dtype, DType::F32 | DType::BF16 | DType::F16))
            {
                return None;
            }
            if operands.contains(&DType::F16) {
                &[F16]
            } else {
                &[F16, Bf16]
            }
        }
        _ => {
            if contraction_operands(g, eqn)?.contains(&DType::F16) {
                &[F16]
            } else {
                &[F16, Bf16]
            }
        }
    };
    candidates.iter().copied().find(|&dtype| units.takes(dtype))
}

/// The dtypes of the float operands a contraction multiplies: its activation and, where the weight is a graph
/// operand of a float dtype, its weight. A packed weight is decoded inside the kernel and has no dtype of its
/// own. `None` when an operand is not a float, which no matrix unit takes.
fn contraction_operands(g: &Graph, eqn: &Eqn) -> Option<Vec<DType>> {
    let head = match &eqn.op {
        OpKind::ContractionEpilogue { head, .. } => *head,
        op => head_of(op)?,
    };
    let dtypes: Vec<DType> = match head {
        ContractionHead::MatMul { .. } => vec![value_dtype(g, eqn, 0)?, value_dtype(g, eqn, 1)?],
        ContractionHead::Dense { weight, .. } => vec![value_dtype(g, eqn, 0)?, weight],
        ContractionHead::Packed { .. } => vec![value_dtype(g, eqn, 0)?],
        ContractionHead::Indexed { .. } => vec![value_dtype(g, eqn, 0)?, value_dtype(g, eqn, 1)?],
    };
    dtypes
        .iter()
        .all(|dtype| matches!(dtype, DType::F32 | DType::BF16 | DType::F16))
        .then_some(dtypes)
}

/// The dtypes an attention's keys and values are stored in: the key, the value and a split key's shared part
/// (a paged key's operand 4 is its I32 slot map).
fn key_value_dtypes(g: &Graph, eqn: &Eqn) -> Option<Vec<DType>> {
    let shared =
        matches!(&eqn.op, OpKind::Attention(attrs) if matches!(attrs.key, KeyLayout::Split { .. }));
    let positions: &[usize] = if shared { &[1, 2, 4] } else { &[1, 2] };
    positions
        .iter()
        .map(|&position| value_dtype(g, eqn, position))
        .collect()
}

/// The head a bare contraction equation stands for.
fn head_of(op: &OpKind) -> Option<ContractionHead> {
    let precision = op.operand_precision()?;
    Some(match op {
        OpKind::MatMul { .. } => ContractionHead::MatMul { precision },
        OpKind::DenseContraction { weight, .. }
        | OpKind::GroupedDenseContraction { weight, .. } => ContractionHead::Dense {
            weight: *weight,
            precision,
        },
        OpKind::PackedContraction {
            descriptor, rows, ..
        } => ContractionHead::Packed {
            descriptor: *descriptor,
            rows: *rows,
            precision,
        },
        OpKind::IndexedMatMul { rows, .. } => ContractionHead::Indexed {
            rows: *rows,
            precision,
        },
        _ => return None,
    })
}

fn value_dtype(g: &Graph, eqn: &Eqn, position: usize) -> Option<DType> {
    match eqn.inputs.get(position)? {
        Atom::Value(value) => Some(g.aval(*value).dtype),
        Atom::Lit(_) => None,
    }
}
