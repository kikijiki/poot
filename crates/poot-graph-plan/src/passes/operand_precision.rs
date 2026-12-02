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

use poot_graph_ir::graph::{Atom, EditError, Eqn, Graph, Storage, ValueId};
use poot_graph_ir::op::{ContractionHead, OpKind};
use poot_graph_ir::{FragmentDtype, KeyLayout, MatmulPrecision, OperandPrecision, ValueBound};
use poot_target::{AieCaps, DeviceCaps, FragmentShape, MatrixUnits};

#[cfg(any(test, feature = "test-support"))]
use crate::compile::{CompileError, CompileLimits};
#[cfg(any(test, feature = "test-support"))]
use crate::passes::dtype_widen::{fold_dense_bf16_row_gathers, fold_dense_contractions};
#[cfg(any(test, feature = "test-support"))]
use crate::predicates::compute_views;
#[cfg(any(test, feature = "test-support"))]
use crate::{NpuHandle, NpuTarget, Target};
use poot_tensor::DType;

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

/// `g` with every contraction and attention equation reading its operands as `policy` says on `target`: the
/// graph `compile` hands the planner with the precision selected, before the passes that fuse it. It is the
/// graph a CPU oracle evaluates to hold a device that compiled `g` under `policy` to the declared semantics (a
/// program narrowed by the planner is compared with the oracle of the narrowed ops, not of the exact ones). A
/// target with no matrix unit, or the policy `Exact`, returns `g` unchanged. `npu` is the lowering an NPU
/// target's planner answers with (`CompileOptions::npu`); a GPU target takes none.
///
/// # Errors
///
/// What `compile`'s precision selection refuses the graph with.
#[cfg(any(test, feature = "test-support"))]
pub fn with_operand_precision(
    g: &Graph,
    target: &Target,
    policy: MatmulPrecision,
    npu: Option<&NpuHandle>,
) -> Result<Graph, CompileError> {
    let Some(units) = target.fragment_units() else {
        return Ok(g.clone());
    };
    // The planner's answer is a property of the folded graph (`compile` selects the precision after the
    // folds expose the dense readers), so a GPU's oracle graph folds them the same way first. An AIE target
    // plans none of the folded forms, so `compile` keeps its graph as traced.
    let graph = match target {
        Target::Gpu { .. } => exposed_readers(g)?,
        Target::Npu(_) => g.clone(),
    };
    let limits = CompileLimits::STANDARD.body();
    let views = compute_views(&graph, target);
    let npu = npu.map(NpuHandle::lowering);
    select_operand_precision(&graph, policy, units, |graph, eqn| {
        crate::planner::runs_on_matrix_unit(graph, eqn, target, &views, &limits, npu, None)
            .map_err(CompileError::from)
    })
}

/// `g` with the readers `compile` exposes before it selects a precision: the packed contractions and row gathers its
/// recognizers form, and the dense contractions and bf16 row gathers its folds form. The ids of the values that
/// survive are `g`'s, so a CPU oracle keeps binding the fixture's inputs.
#[cfg(any(test, feature = "test-support"))]
fn exposed_readers(g: &Graph) -> Result<Graph, EditError> {
    let packed = crate::passes::recognize_packed_row_gathers(
        &crate::passes::recognize_packed_contractions(g)?,
    )?;
    fold_dense_bf16_row_gathers(&fold_dense_contractions(&packed)?)
}

/// [`with_operand_precision`] for a program compiled with `CompileOptions::declare_precision` (POOT-1476): the
/// graph that declares the precision `policy` gives every contraction and attention the dtype rule admits, whether
/// or not a matrix unit wins, over the same exposed readers `compile` selects on. The oracle of such a program
/// evaluates it.
#[cfg(any(test, feature = "test-support"))]
pub fn declare_operand_precision(
    g: &Graph,
    target: &Target,
    policy: MatmulPrecision,
) -> Result<Graph, EditError> {
    let Some(units) = target.fragment_units() else {
        return Ok(g.clone());
    };
    // The folds that expose the dense readers run first, as in `compile`: a declared precision on a raw
    // matmul over a transposed checkpoint weight would keep the fold from forming the dense contraction.
    let graph = match target {
        Target::Gpu { .. } => exposed_readers(g)?,
        Target::Npu(NpuTarget::Aie { .. } | NpuTarget::Vpu { .. }) => g.clone(),
    };
    select_operand_precision(&graph, policy, units, |_, _| Ok(true))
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
) -> Result<Graph, E> {
    if policy == MatmulPrecision::Exact {
        return Ok(g.clone());
    }
    let mut edit = g.edit();
    let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    let mut finite_in_f16: Vec<ValueId> = Vec::new();
    for eqn in g.eqns() {
        let mut eqn = eqn.clone();
        if eqn.op.operand_precision() == Some(OperandPrecision::Exact)
            && let Some(dtype) = fragment_dtype(g, &eqn, units)
        {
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
        eqns.push(eqn);
    }
    *edit.eqns_mut() = eqns;
    for weight in finite_in_f16 {
        edit.declare_bound(weight, ValueBound::FiniteIn(FragmentDtype::F16))?;
    }
    Ok(edit.commit()?)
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
