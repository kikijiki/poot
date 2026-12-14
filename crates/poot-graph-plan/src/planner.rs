//! Per-equation planning and exhaustive graph-op lowering.
//!
//! `plan_eqn_policy` is one thin dispatch table: it runs the shared dtype/storage guards, routes
//! each op family to its owned function in the sibling `planner/` child modules (each arm body moved
//! verbatim), then applies the shared launch-shaping postamble (`finalize`). Backend coverage and
//! fallback behavior stay auditable because every family keeps one exhaustive match over its ops.
//!
//! The partition of [`OpKind`] into families is written once, as the `*_ops!` pattern macros below. The
//! dispatcher and every family function match exhaustively over them, with no wildcard arm, so a new
//! `OpKind` variant fails to compile until it is assigned a family and that family handles it. A
//! refusal is a typed [`Refusal`], built by `Site::refuse`.

use crate::compile::SlotSchema;
use crate::kernel_mapping::{finalize, finalize_aie};
use crate::npu::{NpuLowering, NpuTarget};
use crate::planner::kg::Layout;
use crate::predicates::GraphTables;
use crate::predicates::Views;
use crate::refusal::{Pins, Site, refusal_at};
use crate::state_commit::{StateCommitPlan, state_commit_from_aliases};
use crate::storage_analysis::{check_kv_head_strides, value_storage_of_plans};
use crate::types::{GraphStorage, SharedBodies};
use poot_kernelgen::BodyLimits;
use poot_target::{AieCaps, AieTargetId, Backend, DeviceCaps};

use crate::passes::dtype_widen::ConstLanes;
use crate::predicates::{LayoutDemand, check_operand_layouts, compute_views};
use crate::{
    Binding, Capability, CompileError, ImportedKernel, Plan, PlanError, ScratchId, Sink, Source,
    Target, numel, value_ids,
};
use poot_graph_ir::Atom;
use poot_graph_ir::ContractionHead;
use poot_graph_ir::ElementwiseBinOp;
use poot_graph_ir::ElementwiseUnOp;
use poot_graph_ir::Eqn;
use poot_graph_ir::FusedOperand;
use poot_graph_ir::FusedRegion;
use poot_graph_ir::Graph;
use poot_graph_ir::OpKind;
use poot_graph_ir::RedOp;
use poot_graph_ir::RowStep;
use poot_graph_ir::Scalar;
use poot_graph_ir::ValueId;
use poot_graph_ir::{ContractionRows, ExpertRows};
use poot_kernel_ir::BinOp;
use poot_kernel_ir::Ty;
use poot_kernelgen as kg;
use poot_kernelgen::CastSpec;
use poot_kernelgen::ContractionSpec;
use poot_kernelgen::KernelRequest;
use poot_kernelgen::MatmulShapes;
use poot_kernelgen::PackedRequest;
use poot_kernelgen::PointwiseForm;
use poot_kernelgen::PointwiseSpec;
use poot_kernelgen::RopeKernelSpec;
use poot_kernelgen::RowSpec;
use poot_kernelgen::TopKSpec;
use poot_kernelgen::ViewOperand;
use poot_kernelgen::WeightLayout;
use poot_tensor::DType;

/// Ops over a packed weight, planned by the descriptor-driven lowering table (`planner::packed_dequant`),
/// never through the per-family `plan_eqn` bodies.
macro_rules! imported_ops {
    () => {
        OpKind::PackedDequant { .. }
            | OpKind::PackedContraction { .. }
            | OpKind::PackedRowGather { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Packed { .. },
                ..
            }
    };
}

/// Ops planned by `planner::packed`.
macro_rules! packed_ops {
    () => {
        OpKind::DenseContraction { .. }
            | OpKind::GroupedDenseContraction { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Dense { .. },
                ..
            }
            | OpKind::DenseRowGather { .. }
    };
}

/// Ops planned by `planner::moe`.
macro_rules! moe_ops {
    () => {
        OpKind::IndexedMatMul { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Indexed { .. },
                ..
            }
            | OpKind::ArgTopK { .. }
            | OpKind::ExpertGroup { .. }
    };
}

/// What a family planner generates for: a GPU backend and the device's measured capabilities, or an AIE
/// core (whose limits are checked by its own finalizer, never read by a request builder). A family that has
/// a sequential schedule takes this instead of a `(Backend, &DeviceCaps)` pair, so it cannot read GPU
/// capabilities for a target that has none.
#[derive(Clone, Copy)]
pub(crate) enum Lowering<'a> {
    Gpu {
        backend: Backend,
        caps: &'a DeviceCaps,
    },
    Aie {
        target: AieTargetId,
        caps: &'a AieCaps,
        npu: &'a dyn NpuLowering,
    },
}

impl Lowering<'_> {
    /// The target identity, for a refusal site.
    pub(crate) fn id(self) -> poot_target::TargetId {
        match self {
            Lowering::Gpu { backend, .. } => backend.into(),
            Lowering::Aie { target, .. } => target.into(),
        }
    }

    /// The workgroup a flat launch of `threads` threads runs at: the narrowest that clears the device's grid
    /// cap. A sequential core has no grid, so it has no wide form.
    pub(crate) fn workgroup(self, threads: usize) -> poot_kernelgen::Workgroup {
        match self {
            Lowering::Gpu { caps, .. } => poot_kernelgen::Workgroup::for_threads(threads, caps),
            Lowering::Aie { .. } => poot_kernelgen::Workgroup::Narrow,
        }
    }
}

/// Ops planned by `planner::elementwise`.
macro_rules! elementwise_ops {
    () => {
        OpKind::Binary(_)
            | OpKind::Select
            | OpKind::Unary(_)
            | OpKind::Rope { .. }
            | OpKind::Reduce { .. }
            | OpKind::Fused(_)
            | OpKind::FusedRow(_)
    };
}

/// Ops planned by `planner::matmul`.
macro_rules! matmul_ops {
    () => {
        OpKind::MatMul { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::MatMul { .. },
                ..
            }
    };
}

/// Ops planned by `planner::attention`.
macro_rules! attention_ops {
    () => {
        OpKind::Attention(_) | OpKind::SelectedAttention(_)
    };
}

/// Ops planned by `planner::scan`.
macro_rules! scan_ops {
    () => {
        OpKind::Scan(_)
    };
}

/// Ops planned by `planner::block_top_k`.
macro_rules! block_top_k_ops {
    () => {
        OpKind::BlockTopK(_)
    };
}

/// Ops planned by `planner::stable_rank`.
macro_rules! stable_rank_ops {
    () => {
        OpKind::StableRank(_)
    };
}

/// Ops planned by `planner::sibling` (POOT-1756).
macro_rules! sibling_ops {
    () => {
        OpKind::SiblingContraction { .. }
    };
}

/// The side output projection (POOT-1456): planned here, as no dispatch, because its region's dispatch writes it.
macro_rules! side_output_ops {
    () => {
        OpKind::SideOutput { .. }
    };
}

/// Ops planned by `planner::cast`.
macro_rules! cast_ops {
    () => {
        OpKind::Cast { .. }
    };
}

/// Ops planned by `planner::sampling` (card 551a).
macro_rules! sampling_ops {
    () => {
        OpKind::RandomUniform { .. } | OpKind::SampleToken { .. }
    };
}

/// Ops planned by `planner::movement`.
macro_rules! movement_ops {
    () => {
        OpKind::ScatterUpdate
            | OpKind::Transpose { .. }
            | OpKind::Slice { .. }
            | OpKind::Concat { .. }
            | OpKind::Gather { .. }
            | OpKind::Broadcast { .. }
            | OpKind::Reshape { .. }
            | OpKind::DynamicUpdateSlice { .. }
            | OpKind::AllReduce { .. }
            | OpKind::AllGather { .. }
    };
}

mod attention;
mod block_top_k;
mod cast;
mod choice;
mod elementwise;
mod gemv_geometry;
mod matmul;
mod moe;
mod movement;
mod packed;
mod packed_dequant;
mod sampling;
mod scan;
mod sibling;
mod stable_rank;

#[cfg(any(test, feature = "test-support"))]
pub use choice::NoDispatch;
pub(crate) use choice::PlannedDispatch;
pub use choice::{AieSchedule, KernelChoice, Planned};
pub(crate) use gemv_geometry::{
    dense_sibling_combined_launch, dense_sibling_separate_launch, packed_sibling_combined_geometry,
    packed_sibling_separate_geometry,
};
pub(crate) use matmul::epilogue_head_lowers;
pub(crate) use moe::grouping_candidate;
pub(crate) use packed_dequant::packed_grouping_candidate;

use std::cell::Cell;

/// Everything [`plan_graph`] decides for one graph, which [`crate::compile`] assembles into a
/// [`crate::Program`].
pub(crate) struct PlannedGraph {
    /// One plan per equation, index-aligned with the graph's equations.
    pub(crate) plans: Vec<Plan>,
    /// The kernel choice behind each plan, index-aligned with `plans`.
    pub(crate) choices: Vec<KernelChoice>,
    pub(crate) storage: GraphStorage,
    pub(crate) slots: Vec<SlotSchema>,
    /// Which state each update writes in place and which the backend commits by copy.
    pub(crate) state_commit: StateCommitPlan,
}

/// What an equation's output buffer holds when its kernel starts: the graph-level donation decision
/// ([`StateCommitPlan::inplace`]) the per-equation planner reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OutputBuffer {
    /// A buffer of its own, whose contents the kernel must write in full.
    Fresh,
    /// The buffer of the state its update's base is, donated in place: it already holds the base, so an
    /// update writes only the positions it changes (POOT-1389).
    HoldsBase,
}

/// Whether an equation's lowering depends on [`OutputBuffer`]: a `DynamicUpdateSlice` writes only its
/// window into a donated base and the whole output otherwise. Such an equation always materializes (it is
/// never an alias or a view), so the donation decision, which reads only aliasing, is made without it.
fn plans_by_donation(op: &OpKind) -> bool {
    matches!(op, OpKind::DynamicUpdateSlice { .. })
}

/// Plan a whole graph for `target`: the one planner entry per graph. The graph-level decisions run in one
/// fixed order: strided views, every equation's plan (kernel, launch grid, alias or view) but the updates,
/// the native state commit (which state each update writes in place, read from those plans' aliasing), the
/// updates under that decision, every value's storage and the slot schema. Each equation is planned once.
/// Only [`crate::compile`] calls it, after the graph passes.
pub(crate) fn plan_graph(
    g: &Graph,
    target: &Target,
    limits: &BodyLimits,
    pins: Pins,
    npu: Option<&dyn NpuLowering>,
) -> Result<PlannedGraph, CompileError> {
    check_kv_head_strides(g, target)?;
    let views = compute_views(g, target);
    check_operand_layouts(g, &views, target, *limits)?;
    // Each equation generates its own bodies; a model repeats every kernel in every layer, so the plan keeps one
    // body per kernel key and the rest are dropped as each equation finishes, not all held until the graph is done.
    let bodies = std::cell::RefCell::new(SharedBodies::default());
    let plan = |eqn: &Eqn, output| {
        let policy = PlanPolicy {
            limits: *limits,
            pins,
            output,
        };
        let mut planned = plan_eqn_policy(g, eqn, target, &views, policy, npu, true)?;
        planned
            .plan
            .share_bodies(&mut bodies.borrow_mut(), eqn.out)?;
        Ok::<_, CompileError>(planned)
    };
    let mut planned: Vec<Option<Planned>> = g
        .eqns()
        .iter()
        .map(|eqn| {
            (!plans_by_donation(&eqn.op))
                .then(|| plan(eqn, OutputBuffer::Fresh))
                .transpose()
        })
        .collect::<Result<_, _>>()?;
    // An update not planned yet materializes its output: it aliases nothing.
    let aliases: Vec<Option<ValueId>> = planned
        .iter()
        .map(|slot| {
            slot.as_ref()
                .and_then(|planned| planned.plan.aliased_source())
        })
        .collect();
    let state_commit = state_commit_from_aliases(g, &aliases)?;
    for (slot, eqn) in planned.iter_mut().zip(g.eqns()) {
        if slot.is_none() {
            let output = if state_commit.inplace.contains_key(&eqn.out) {
                OutputBuffer::HoldsBase
            } else {
                OutputBuffer::Fresh
            };
            let update = plan(eqn, output)?;
            assert!(
                update.plan.aliased_source().is_none(),
                "an update materializes its output, as the state commit was decided"
            );
            *slot = Some(update);
        }
    }
    let (plans, choices): (Vec<_>, Vec<_>) = planned
        .into_iter()
        .map(|slot| {
            let Planned { plan, choice } = slot.expect("every equation is planned");
            (plan, choice)
        })
        .unzip();
    // Storage reads the plans just made: no equation is planned a second time.
    let storage = value_storage_of_plans(g, target, plans.iter().map(Some))?;
    let slots = g
        .slots()
        .iter()
        .map(|&(value, slot)| SlotSchema {
            value,
            slot,
            storage: storage.storage(value),
        })
        .collect();
    Ok(PlannedGraph {
        plans,
        choices,
        storage,
        slots,
        state_commit,
    })
}

thread_local! {
    /// The hook told of every per-equation plan this thread makes, with whether [`crate::compile`] made
    /// it (`plan_graph` and the rewrite-legality probes) rather than a caller planning an equation
    /// itself. Unset in every build that does not install one (a test), so the planner pays one load and
    /// a branch per equation.
    static PLAN_OBSERVER: Cell<Option<fn(bool)>> = const { Cell::new(None) };
}

fn observe_plan(compiled: bool) {
    if let Some(observer) = PLAN_OBSERVER.get() {
        observer(compiled);
    }
}

/// Plan one equation. `caps` is the device's measured [`DeviceCaps`] (a runtime's `device_caps()`,
/// card 522): every device rule (display-watchdog chunk budgets, the RADV tiled-GEMM ceiling, tensor-core
/// support) reads it, never a `Backend`-keyed default. A caller with no measured device yet (a test, the
/// plan-summary corpus) passes a documented fixture.
///
/// A collective (`AllReduce`/`AllGather`) is refused with [`Capability::CollectiveInStage`]: it is a cut
/// between stage programs, never an equation one plans.
#[cfg(any(test, feature = "test-support"))]
pub fn plan_eqn(
    g: &Graph,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    limits: &BodyLimits,
) -> Result<Plan, PlanError> {
    plan_eqn_views(g, eqn, backend, &Views::new(), caps, limits)
}

/// spec 024: map an output storage dtype to the kernel element `Ty`. bf16/f16 bridge to their own
/// 2-byte kernel type (arithmetic still accumulates in f32); I32 is its own element type (POOT-725: no
/// I32 value is computed or stored through f32); everything else runs the plain f32 kernel body. A free
/// function so planners outside the main `match` can build a dtype-correct `Body` too. `None` for a dtype
/// with no scalar kernel element: a packed E4M3FN payload and the checkpoint-storage-only dtypes.
pub(crate) fn fty_ty(d: DType) -> Option<Ty> {
    match d {
        DType::BF16 => Some(Ty::BF16),
        DType::F16 => Some(Ty::F16),
        DType::I32 => Some(Ty::I32),
        DType::F32 | DType::I8 => Some(Ty::F32),
        DType::E4M3FN
        | DType::Bool
        | DType::U8
        | DType::I16
        | DType::U16
        | DType::U32
        | DType::I64
        | DType::U64
        | DType::F64
        | DType::E8M0 => None,
    }
}

/// The watchdog work weight of one member of a fused region, which has no dispatch plan of its own to carry a
/// cost: the member's output element count. It is a proxy, not a bound on the member's work: a contraction's
/// cost grows with its contracted dimension, which this weight leaves out. A planned dispatch carries its own
/// cost ([`crate::Dispatch::work`], [`crate::DispatchPlan::apportion_work`]).
pub fn region_member_work(g: &Graph, eqn: &Eqn) -> u64 {
    numel(&g.aval(eqn.out).shape) as u64
}

/// [`plan_eqn`] generalized to a strided-views map (spec 132 phase 1, `compute_views`). A `views`
/// entry for a Transpose/Slice/Broadcast output routes that eqn to [`Plan::View`] (no dispatch) instead
/// of a materialize copy; a `views` entry for a Binary/Fused/FusedRow operand routes that leaf's
/// kernelgen read through the operand's [`Layout`] instead of assuming a plain row-major buffer. An
/// empty map is a no-op: every arm falls through to the all-copy lowering, byte-identical to
/// [`plan_eqn`]. Reads every device rule
/// (display-watchdog chunk budgets, the RADV tiled-GEMM ceiling) from the caller's `caps`, never a
/// `Backend`-keyed default (card 522: Card 532's `compile` entry point threads a real
/// per-device `DeviceCaps` to every call site; until a caller has one, it passes a documented fixture,
/// e.g. `poot_test_util::device_caps::default_caps_for`). `out_shape`/`out_numel` are graph-derived, not
/// caller-supplied (card 525 R469-019).
#[cfg(any(test, feature = "test-support"))]
pub fn plan_eqn_views(
    g: &Graph,
    eqn: &Eqn,
    backend: Backend,
    views: &Views,
    caps: &DeviceCaps,
    limits: &BodyLimits,
) -> Result<Plan, PlanError> {
    let target = Target::Gpu {
        backend,
        caps: *caps,
    };
    plan_eqn_choice(g, eqn, &target, views, limits, None).map(|planned| planned.plan)
}

/// [`plan_eqn_views`] for any [`Target`], keeping the [`KernelChoice`] the plan was built from: the one
/// per-equation planner entry. A GPU target plans a thread grid, an AIE target the same requests under its
/// sequential one-core schedule; an equation whose lowering reads GPU capabilities is refused for an AIE
/// target with [`Capability::GpuOnly`]. A planner test that asserts on the choice calls it directly.
#[cfg(any(test, feature = "test-support"))]
pub fn plan_eqn_choice(
    g: &Graph,
    eqn: &Eqn,
    target: &Target,
    views: &Views,
    limits: &BodyLimits,
    npu: Option<&dyn NpuLowering>,
) -> Result<Planned, PlanError> {
    let policy = PlanPolicy {
        limits: *limits,
        pins: Pins::default(),
        output: OutputBuffer::Fresh,
    };
    plan_eqn_policy(g, eqn, target, views, policy, npu, false)
}

/// The single-device per-equation plan [`crate::compile`] makes, in [`plan_graph`] and in its rewrite
/// legality probes: `target`, the graph's strided `views` and what the output buffer holds (`output`; a
/// probe plans before any donation is decided, with [`OutputBuffer::Fresh`]).
pub(crate) fn plan_eqn_compiled(
    g: &Graph,
    eqn: &Eqn,
    target: &Target,
    views: &Views,
    limits: &BodyLimits,
    npu: Option<&dyn NpuLowering>,
    output: OutputBuffer,
) -> Result<Planned, PlanError> {
    let policy = PlanPolicy {
        limits: *limits,
        pins: Pins::default(),
        output,
    };
    plan_eqn_policy(g, eqn, target, views, policy, npu, true)
}

/// Whether `select_operand_precision` narrows `eqn`, an op that reads its operands narrowed (POOT-1476): the
/// planner can run it on a matrix unit (`plan_eqn_compiled` succeeds, and it plans a narrowed op only on one, a
/// GEMV, a scalar tiling or a streaming attention being a typed refusal) and, on a GPU, for a contraction the one
/// selection over its exact and narrowed schedules chooses a fragment tiling (`RegisterTiling::select`, POOT-1505):
/// the precision is that choice's output, so narrowing happens only where it is the cheapest schedule of the shape
/// the plan runs, never because the policy permits it. An AIE target has no cost model to ask: its narrowed matmul
/// is the bf16 matrix unit's schedule wherever it plans, and [`matmul::aie_matrix_unit_runs`] says which of the
/// unit's refusals leave it exact.
///
/// A per-row indexed contraction past the Gemv rows is the one op the planner refuses before its rows are grouped by
/// expert (`group_expert_rows`, which runs after the precision is selected): its grouped shape is asked of the
/// selection directly, which costs it at the blocks the grouping can take, as the grouping will plan it.
///
/// # Errors
///
/// An AIE matrix unit's refusal of a matmul that cannot stay exact ([`matmul::aie_matrix_unit_runs`]). A GPU's
/// answer is never an error.
pub(crate) fn runs_on_matrix_unit(
    g: &Graph,
    eqn: &Eqn,
    target: &Target,
    views: &Views,
    limits: &BodyLimits,
    npu: Option<&dyn NpuLowering>,
    feedback: Option<&crate::RegisterFeedback>,
) -> Result<bool, PlanError> {
    let (backend, caps) = match target {
        Target::Gpu { backend, caps } => (backend, caps),
        // An AIE core has one schedule for a narrowed matmul, its matrix unit's, and no cost model to weigh it
        // against the scalar one (POOT-1665, POOT-1696): under `narrow` an F32 matmul is rounded wherever the unit
        // plans it, and `exact` never asks. That is not always the faster choice: each matrix-unit matmul is its own
        // artifact and run, so a long chain of very small matmuls runs about twice as slow as exact (8x8: 2.2x).
        Target::Npu(NpuTarget::Aie { .. }) => {
            return matmul::aie_matrix_unit_runs(g, eqn, || {
                plan_eqn_compiled(g, eqn, target, views, limits, npu, OutputBuffer::Fresh)
            });
        }
        Target::Npu(NpuTarget::Vpu { .. }) => return Ok(false),
    };
    let feasibility = crate::register_feedback::feasibility(feedback);
    let grouped = match &eqn.op {
        OpKind::IndexedMatMul {
            rows: ExpertRows::PerRow,
            ..
        } => Some(grouping_candidate(g, eqn, views, caps, None)),
        OpKind::PackedContraction {
            rows:
                ContractionRows::Indexed {
                    rows: ExpertRows::PerRow,
                    ..
                },
            ..
        } => Some(packed_grouping_candidate(
            g, eqn, *backend, caps, *limits, None,
        )),
        _ => None,
    };
    if let Some(shape) = grouped {
        return Ok(shape.is_some_and(|shape| narrows(shape, None, caps, feasibility)));
    }
    if plan_eqn_compiled(g, eqn, target, views, limits, npu, OutputBuffer::Fresh).is_err() {
        return Ok(false);
    }
    let tables = GraphTables::from(g);
    let shapes = packed::dense_cost_shapes(tables, eqn, caps)
        .or_else(|| packed_dequant::packed_cost_shapes(tables, eqn, *backend, caps, *limits))
        .or_else(|| matmul::matmul_cost_shape(g, eqn, caps).map(|shape| (shape, None)));
    Ok(shapes.is_none_or(|(tiled, gemv)| narrows(tiled, gemv, caps, feasibility)))
}

/// Whether the selection over `shape`'s exact and narrowed schedules (and the exact Gemv `gemv`) chooses its
/// fragment tiling.
fn narrows(
    shape: poot_kernelgen::TiledShape,
    gemv: Option<poot_kernelgen::GemvShape>,
    caps: &DeviceCaps,
    feasibility: poot_kernelgen::Feasibility<'_>,
) -> bool {
    poot_kernelgen::RegisterTiling::select(shape, gemv, caps, feasibility)
        .is_some_and(poot_kernelgen::Selection::narrows)
}

/// Whether `op` can read a BF16 const operand through a packed lane: the `Cast` kernel, and the fused regions
/// whose `Cast` steps widen their narrow inputs in registers.
fn reads_narrow_operands(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::Cast { .. }
            | OpKind::FusedRow(_)
            | OpKind::ContractionEpilogue { .. }
            | OpKind::SiblingContraction { .. }
    )
}

/// The per-compile policy one equation's plan reads besides the graph and the target: the body limits, the pins a
/// caller forces and what the output buffer holds.
#[derive(Clone, Copy)]
pub(crate) struct PlanPolicy<'a> {
    pub(crate) limits: BodyLimits,
    pub(crate) pins: Pins<'a>,
    pub(crate) output: OutputBuffer,
}

/// Everything a per-op planner arm (`plan` of each family module) reads of the equation it plans, built once per
/// equation by [`plan_eqn_policy`] and handed to every arm unchanged: the graph tables, the equation and its
/// output facts, the strided `views`, the body `limits`, the `pins`, the constant `const_lanes` and what the
/// output buffer holds. The device (`backend` and `caps`, or an AIE target) is the dispatch's and stays a
/// separate argument, because the two target kinds differ in it and nothing else.
#[derive(Clone, Copy)]
pub(crate) struct PlanCtx<'a> {
    pub(crate) g: GraphTables<'a>,
    pub(crate) eqn: &'a Eqn,
    pub(crate) out_shape: &'a [usize],
    pub(crate) out_numel: usize,
    pub(crate) odt: DType,
    pub(crate) views: &'a Views,
    pub(crate) limits: BodyLimits,
    pub(crate) pins: Pins<'a>,
    pub(crate) const_lanes: &'a ConstLanes,
    pub(crate) output: OutputBuffer,
}

impl<'a> PlanCtx<'a> {
    /// The context of `eqn` in `graph`: its output facts are the graph's own inferred ones (card 525 R469-019: no
    /// entry point takes a caller-supplied shape that could disagree with them). `out_numel` saturates
    /// ([`out_numel_saturating`]), so the real overflow diagnostic is the planner's own typed refusal.
    pub(crate) fn new(
        graph: &'a Graph,
        eqn: &'a Eqn,
        views: &'a Views,
        const_lanes: &'a ConstLanes,
        policy: PlanPolicy<'a>,
    ) -> Self {
        let g = GraphTables::from(graph);
        let aval = g.aval(eqn.out);
        Self {
            g,
            eqn,
            out_shape: &aval.shape,
            out_numel: out_numel_saturating(&aval.shape),
            odt: aval.dtype,
            views,
            limits: policy.limits,
            pins: policy.pins,
            const_lanes,
            output: policy.output,
        }
    }

    /// The refusal site of this equation on `device`, under this context's limits and pins.
    pub(crate) fn site(&self, device: impl Into<poot_target::TargetId>) -> Site<'a> {
        Site::new(self.g, self.eqn, device, self.limits).pinned(self.pins)
    }
}

/// `numel(shape)` without the panic: a caller-supplied shape (R469-019: now always graph-derived, but
/// `exact_i32_planner_rejects_static_numel_overflow` proves a value's `aval` can itself hold an
/// out-of-range shape) can overflow `usize` on plain multiplication. Saturates instead, so the real
/// overflow diagnostic is `plan_gpu_eqn`'s own `checked_mul` scan over `out_shape` (a typed
/// [`Capability::ElementCountOverflow`]), not a panic in the entry point that derives `out_numel` before that scan runs.
fn out_numel_saturating(shape: &[usize]) -> usize {
    shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .unwrap_or(usize::MAX)
        .max(1)
}

fn plan_eqn_policy(
    g: &Graph,
    eqn: &Eqn,
    target: &Target,
    views: &Views,
    policy: PlanPolicy<'_>,
    npu: Option<&dyn NpuLowering>,
    compiled: bool,
) -> Result<Planned, PlanError> {
    observe_plan(compiled);
    // Card 1011 and POOT-1458: the lane of each BF16 const operand a reader binds: packed `u32` lanes a narrow
    // reader (a `Cast`, or a fused region that widens its input) widens, or the f16 lane a dense contraction that
    // multiplies in f16 reads its weight in. The lane is the storage plan's (`bf16_const_lane`), which needs the
    // whole graph, so it is decided here.
    let const_lanes = if reads_narrow_operands(&eqn.op) || eqn.op.dense_weight().is_some() {
        ConstLanes::of(g, views, eqn, target)
    } else {
        ConstLanes::default()
    };
    let ctx = PlanCtx::new(g, eqn, views, &const_lanes, policy);
    let mut planned = match target {
        Target::Gpu { backend, caps } => plan_gpu_eqn(&ctx, *backend, caps),
        Target::Npu(NpuTarget::Aie { target, caps }) => plan_aie_eqn(
            &ctx,
            *target,
            caps,
            npu.ok_or(PlanError::NpuLoweringMissing {
                target: (*target).into(),
            })?,
        ),
        // An Intel NPU runs whole graphs a vendor compiler builds: an equation launches nothing of its own, it
        // is a node of the program's one graph artifact, so only the NPU's table says whether it lowers.
        Target::Npu(NpuTarget::Vpu { target, caps }) => npu
            .ok_or(PlanError::NpuLoweringMissing {
                target: (*target).into(),
            })?
            .supports_eqn(g, eqn, caps)
            .map(|()| Planned::graph())
            .map_err(|missing| refusal_at(ctx.g, eqn, *target, missing)),
    }?;
    let out_numel = ctx.out_numel;
    if let Plan::Dispatches(dispatches) = &mut planned.plan {
        // The default weight is the output element count. A split attention weighs what its rows walk instead:
        // the runs share the flush unit by their key-value work, so a submit holds one budget's worth.
        let attention_work = match (&planned.choice, target) {
            (
                KernelChoice::Generated(KernelRequest::AttentionRows(run)),
                Target::Gpu { caps, .. },
            ) => crate::predicates::attention_watchdog_work(&run.spec, caps),
            _ => None,
        };
        // An in-place movement (a donated update's window, a paged row scatter) writes only the units it
        // launches over, never the whole output it lands in: it weighs what it writes.
        let in_place_work = match &planned.choice {
            KernelChoice::Generated(KernelRequest::Movement(spec)) if spec.op.writes_in_place() => {
                Some(dispatches.launched_threads())
            }
            _ => None,
        };
        dispatches.apportion_work(attention_work.or(in_place_work).unwrap_or(out_numel as u64));
    }
    Ok(planned)
}

/// An AIE target's per-equation plan. The AIE core runs one sequential loop, and `poot-kernelgen` has a
/// serialized schedule for the elementwise, row (reduction and norm), cast to F32, gather and dense matmul families
/// only, so those are planned (through the same generators every target uses: all but the matmul under
/// [`Lowering::Aie`], a matmul cut into tiles the NPU's lowering chooses) and finalized against the target's own
/// limits. Every other family's lowering reads GPU capabilities ([`DeviceCaps`]) and is refused with
/// [`Capability::GpuOnly`] (a cast with no AIE schedule is refused with [`Capability::DtypeLowering`], a
/// matmul-family equation with [`Capability::GpuOnly`], [`Capability::DtypeLowering`], [`Capability::AieSchedule`] or
/// the limit that stops it);
/// a collective is a cut between stage programs on every target.
fn plan_aie_eqn(
    ctx: &PlanCtx<'_>,
    target: AieTargetId,
    caps: &AieCaps,
    npu: &dyn NpuLowering,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        odt,
        limits,
        ..
    } = *ctx;
    let site = Site::new(g, eqn, target, limits);
    // An AIE core has no E4M3FN storage lane: refused before scalar type selection can reinterpret it.
    let touches_e4m3fn = g.aval(eqn.out).dtype == DType::E4M3FN
        || value_ids(eqn)
            .iter()
            .any(|&id| g.aval(id).dtype == DType::E4M3FN);
    if touches_e4m3fn {
        return Err(site.refuse(Capability::E4m3Storage));
    }
    let aie_lowering = Lowering::Aie { target, caps, npu };
    let planned = match &eqn.op {
        elementwise_ops!() => elementwise::plan(ctx, aie_lowering)?,
        OpKind::Iota { .. } => return Err(site.refuse(Capability::UnfoldedIota)),
        side_output_ops!() => return Ok(plan_side_output(eqn)),
        movement_ops!() => movement::plan_serialized(g, eqn, out_shape, aie_lowering, odt, limits)?,
        matmul_ops!() | OpKind::DenseContraction { .. } => {
            matmul::plan_aie(ctx, target, caps, npu)?
        }
        cast_ops!() => cast::plan_aie(ctx, aie_lowering)?,
        sampling_ops!() => sampling::plan_aie(ctx, aie_lowering)?,
        imported_ops!()
        | OpKind::GroupedDenseContraction { .. }
        | OpKind::ContractionEpilogue {
            head: ContractionHead::Dense { .. },
            ..
        }
        | OpKind::DenseRowGather { .. }
        | moe_ops!()
        | attention_ops!()
        | scan_ops!()
        | sibling_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!() => {
            // Any other op's lowering reads GPU capabilities.
            return Err(site.refuse(Capability::GpuOnly));
        }
    };
    finalize_aie(&planned, g, eqn, target, caps, npu)?;
    Ok(planned)
}

/// A side output's plan (POOT-1456): no dispatch, because its region's dispatch writes the value. The operand is
/// that region's result: a graph only commits a projection the graph check paired with one.
fn plan_side_output(eqn: &Eqn) -> Planned {
    match eqn.inputs.as_slice() {
        [Atom::Value(region)] => Planned::side_output(*region),
        _ => unreachable!("the graph check pairs every side output with a row region's result"),
    }
}

/// The storage dtypes of one equation that decide whether its family can lower it: the output's, and
/// whether any operand is a packed E4M3FN payload (which scalar type selection would otherwise reinterpret
/// as f32/i8/i32).
#[derive(Clone, Copy)]
pub(crate) struct StorageDtypes {
    pub(crate) out: DType,
    pub(crate) reads_e4m3fn: bool,
}

impl StorageDtypes {
    /// Whether the equation's output or any operand is E4M3FN.
    pub(crate) fn touches_e4m3fn(self) -> bool {
        self.out == DType::E4M3FN || self.reads_e4m3fn
    }

    /// Whether the output is a 2-byte float, which the kernel element type must bridge to `Ty::BF16` or
    /// `Ty::F16` rather than fall into f32 over 2-byte storage.
    pub(crate) fn out_is_half(self) -> bool {
        matches!(self.out, DType::BF16 | DType::F16)
    }

    /// The rule of a family with no E4M3FN or 2-byte float body: both are refused by name.
    pub(crate) fn refuse_unwired(self) -> Result<(), Capability> {
        if self.touches_e4m3fn() {
            Err(Capability::E4m3Storage)
        } else if self.out_is_half() {
            Err(Capability::DtypeLowering)
        } else {
            Ok(())
        }
    }
}

/// Ask the family that lowers `op` whether it lowers these storage dtypes on this device. Each family owns
/// its decision (`admits_dtypes` in its module); this only routes, so a family gaining a dtype row changes
/// that family alone.
fn admit_dtypes(op: &OpKind, dtypes: StorageDtypes, caps: &DeviceCaps) -> Result<(), Capability> {
    match op {
        packed_ops!() => packed::admits_dtypes(op, dtypes),
        moe_ops!() => moe::admits_dtypes(dtypes),
        elementwise_ops!() => elementwise::admits_dtypes(op, dtypes),
        matmul_ops!() => matmul::admits_dtypes(dtypes),
        attention_ops!() => attention::admits_dtypes(dtypes),
        scan_ops!() => scan::admits_dtypes(dtypes),
        sibling_ops!() => sibling::admits_dtypes(dtypes),
        block_top_k_ops!() => block_top_k::admits_dtypes(dtypes),
        stable_rank_ops!() => stable_rank::admits_dtypes(dtypes),
        sampling_ops!() => sampling::admits_dtypes(dtypes),
        cast_ops!() => cast::admits_dtypes(dtypes, caps),
        movement_ops!() => movement::admits_dtypes(op, dtypes, caps),
        // An unfolded `Iota` and an imported op are refused (or routed) by their own arms, before any dtype
        // rule applies.
        OpKind::Iota { .. } | imported_ops!() | side_output_ops!() => Ok(()),
    }
}

/// The layout demand of value operand `position` of `eqn` (an index into `eqn.inputs`): the one function behind
/// view promotion ([`compute_views`]), the bar loop, the planner families and the compile invariant
/// ([`check_operand_layouts`]). A literal reads nothing. Like [`admit_dtypes`] it only routes, over the same
/// family partition `plan_gpu_eqn` dispatches on: each family that reads a value through a layout answers in its
/// own module (`layout_demand`, next to the arm that reads it), and every other family reads its operands flat,
/// stated here so a new family is a compile error until it says which it is.
pub(crate) fn operand_demand(g: GraphTables<'_>, eqn: &Eqn, position: usize) -> LayoutDemand {
    let Some(Atom::Value(value)) = eqn.inputs.get(position) else {
        return LayoutDemand::Dense;
    };
    match &eqn.op {
        elementwise_ops!() => elementwise::layout_demand(g, eqn, *value),
        movement_ops!() => movement::layout_demand(g, eqn, *value),
        moe_ops!() => moe::layout_demand(eqn, position, *value),
        // These read their operands flat: a contraction, an attention, a scan, a selection, a cast, a sampler,
        // a packed payload and a side output's region.
        packed_ops!()
        | imported_ops!()
        | matmul_ops!()
        | attention_ops!()
        | scan_ops!()
        | sibling_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!()
        | cast_ops!()
        | sampling_ops!()
        | side_output_ops!()
        | OpKind::Iota { .. } => LayoutDemand::Dense,
    }
}

/// A GPU target's per-equation planner body: one thin dispatch table. It runs the shared dtype/storage
/// guards, routes each op family to its owned function and applies the shared launch-shaping postamble
/// (`finalize`).
fn plan_gpu_eqn(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        odt,
        limits,
        ..
    } = *ctx;
    let site = Site::new(g, eqn, backend, limits);
    if matches!(eqn.op, imported_ops!()) {
        // Card 542a: a block-32 descriptor (the seven GGUF schemes `packed_block_float::
        // PACKED_LOWERING` admits) reaches here through the descriptor-driven lowering table.
        return packed_dequant::plan(ctx, backend, caps);
    }
    let ids = value_ids(eqn);
    let dtypes = StorageDtypes {
        out: odt,
        reads_e4m3fn: ids.iter().any(|&id| g.aval(id).dtype == DType::E4M3FN),
    };
    if let Err(missing) = admit_dtypes(&eqn.op, dtypes, caps) {
        return Err(site.refuse(missing));
    }
    if odt == DType::I32
        && out_shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .is_none()
    {
        return Err(site.refuse(Capability::ElementCountOverflow {
            shape: out_shape.to_vec(),
        }));
    }
    if odt == DType::I32 && matches!(eqn.op, OpKind::Reduce { .. } | OpKind::FusedRow(_)) {
        return Err(site.refuse(Capability::ExactI32Op));
    }

    let mut planned = match &eqn.op {
        // The nullary `Iota` is a pure compile-time constant: the `fold_iota` pass rewrites it into a
        // `Storage::Computed` graph constant before planning, and a graph that reaches the planner with
        // one unfolded is refused here. There is deliberately no iota kernel.
        OpKind::Iota { .. } => return Err(site.refuse(Capability::UnfoldedIota)),
        side_output_ops!() => return Ok(plan_side_output(eqn)),
        // The packed and MoE families run `finalize` at their own tail and return here directly; every
        // other family falls through to the `finalize` below. No arm returns a plan without it.
        packed_ops!() => return packed::plan(ctx, backend, caps),
        moe_ops!() => return moe::plan(ctx, backend, caps),
        elementwise_ops!() => elementwise::plan(ctx, Lowering::Gpu { backend, caps })?,
        matmul_ops!() => matmul::plan(ctx, backend, caps)?,
        attention_ops!() => attention::plan(g, eqn, backend, caps, limits)?,
        scan_ops!() => scan::plan(g, eqn, backend, caps, limits)?,
        sibling_ops!() => sibling::plan(ctx, backend, caps)?,
        block_top_k_ops!() => block_top_k::plan(g, eqn, backend, caps, limits)?,
        stable_rank_ops!() => stable_rank::plan(g, eqn, backend, caps, limits)?,
        cast_ops!() => cast::plan(ctx, backend, caps)?,
        movement_ops!() => movement::plan(ctx, backend, caps)?,
        sampling_ops!() => sampling::plan(ctx, backend, caps)?,
        imported_ops!() => {
            unreachable!("refused above: imported ops never enter the generic planner")
        }
    };
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    thread_local! {
        static PLANS_OUTSIDE_COMPILE: Cell<u64> = const { Cell::new(0) };
        static PLANS_INSIDE_COMPILE: Cell<u64> = const { Cell::new(0) };
    }

    fn count(compiled: bool) {
        let counter = if compiled {
            &PLANS_INSIDE_COMPILE
        } else {
            &PLANS_OUTSIDE_COMPILE
        };
        counter.with(|count| count.set(count.get() + 1));
    }

    /// Start counting this thread's plans. Every reader calls it first, so a test's `before` read is
    /// taken with the hook installed.
    fn observing() {
        PLAN_OBSERVER.set(Some(count));
    }

    /// The number of per-equation plans made on this thread outside [`crate::compile`] so far (card 532
    /// SC-003, [`only_plans_outside_compile_are_counted`](compile::tests::only_plans_outside_compile_are_counted)).
    /// A consumer that has moved onto `compile` reaches the planner only through it, so running its path
    /// leaves this count unchanged; a direct `plan_eqn*` call, or a graph-wide check that plans every
    /// equation again (`storage_analysis`'s test-only `fixture_value_storage`, `state_commit`'s test-only
    /// `commit_for_test`), raises it.
    ///
    /// Card 546b: narrowed from `pub` (gated `any(test, feature = "test-support")`) to `pub(crate)` -
    /// its one cross-crate reader, `poot-wgpu-device`'s own `src/tests/decode_cache_warmth.rs`, moved off
    /// `GpuExecutor::run_resident_kv_cached` and was deleted with it, leaving the `pub` accessor with no
    /// caller outside this crate's own tests (dead-pub has no exemption for an `any(test, ...)` gate); the
    /// remaining caller is this crate's own `compile.rs` test, which needs no more than `pub(crate)`.
    pub(crate) fn per_eqn_plans_outside_compile() -> u64 {
        observing();
        PLANS_OUTSIDE_COMPILE.with(Cell::get)
    }

    /// The number of per-equation plans made on this thread inside [`crate::compile`] so far: the rewrite
    /// legality probes and [`plan_graph`]'s one pass.
    pub(crate) fn per_eqn_plans_inside_compile() -> u64 {
        observing();
        PLANS_INSIDE_COMPILE.with(Cell::get)
    }
}
