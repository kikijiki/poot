//! Typed planner refusals (ADR-0104 decision 2): a refusal names the equation, the op, the dtypes, the
//! target and the missing capability. It is never free text, so a caller matches on it instead of
//! restating the planner's gaps.

use crate::predicates::{GraphTables, value_ids};
use std::fmt;

use poot_kernelgen::BodyLimits;
use poot_target::TargetId;

use crate::PlanError;
use poot_graph_ir::{Atom, Eqn, ValueId};
use poot_graph_ir::{FusedOp, OpKind};
use poot_tensor::DType;

/// One equation the planner cannot lower for one target.
///
/// Built only by the planner (`Site::refuse`), which fills every field from the equation it was
/// planning, so no site can leave one out. Only [`Refusal::missing`] varies by site.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    /// The refused equation, named by its output value (an equation has exactly one output).
    pub eqn: ValueId,
    /// The refused op, with its parameters.
    pub op: OpKind,
    /// The dtypes the equation reads and writes.
    pub dtypes: RefusalDtypes,
    /// The target the equation was planned for.
    pub target: TargetId,
    /// The capability the target lacks for this equation.
    pub missing: Capability,
}

/// The operand and output dtypes of a refused equation. A literal operand carries its scalar's dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusalDtypes {
    /// The dtype of each operand, in operand order.
    pub operands: Vec<DType>,
    /// The dtype of the equation's output.
    pub output: DType,
}

/// A capability a target lacks, with the parameters that make the gap checkable.
///
/// Each variant is a real gap in the planner's lowering table or a precondition of a lowering that the
/// equation violates. None is roadmap wording: the variant says what is missing, and the enclosing
/// [`Refusal`] says for which equation and target.
#[derive(Clone, Debug, PartialEq)]
pub enum Capability {
    /// The equation is a cross-device collective (`AllReduce`, `AllGather`). A collective is a cut point
    /// between stage programs: `compile_staged` places the transfer between them, so no stage program
    /// holds one.
    CollectiveInStage,
    /// The equation's target cannot store a carried state the equation reads or commits in the form of the
    /// home a planned residency gives it on `device` ([`crate::multi_device::ResidencyPlan`]): it cannot
    /// store the home's shape and dtype (the device's channel data refuses the extent, an equation reading
    /// the cache cannot take the extra position, or the state is declared another way).
    StateStorage {
        /// The state's name.
        state: String,
        /// The device whose home it is.
        device: crate::multi_device::DeviceId,
    },
    /// Two devices copy no values to one another. A stage cut between them needs it: the refused equation
    /// produces a value that crosses two that are not peers ([`crate::staged::TargetSet::peers`]), raised
    /// before any stage compile or device call. Opening a multi-device group over a backend whose devices
    /// have no collectives is refused with the same capability.
    PeerCopy,
    /// The op lowers through imported-kernel production planning (the packed-block-float and production
    /// plan routes), never the generic per-equation planner.
    ImportedKernelPlanning,
    /// No kernel lowers this op for this combination of operand and output dtypes.
    DtypeLowering,
    /// A planned kernel reads or writes a buffer through a param whose element type is not the buffer's: it
    /// would reinterpret the stored bytes. The check covers every read and write of every dispatch.
    ParamElement {
        /// The value whose buffer is bound (an alias or view chain's root), or `None` for a plan-local
        /// scratch buffer.
        value: Option<ValueId>,
        /// The storage the buffer is planned in.
        storage: poot_target::BufferStorage,
        /// The kernel param's type.
        param: poot_kernel_ir::Ty,
    },
    /// The op's static operand shapes or attributes violate its own layout rule.
    OpLayout(poot_graph_ir::ShapeError),
    /// An operand has fewer axes than the lowering reads.
    OperandRank {
        /// The operand.
        value: ValueId,
        /// Its rank.
        rank: usize,
        /// The least rank the lowering reads.
        min: usize,
    },
    /// An additive attention mask's head axis is neither 1 (broadcast) nor the query head count (one mask
    /// per head).
    MaskHeadAxis {
        /// The mask's shape, `[B, Hm, ..]`.
        shape: Vec<usize>,
        /// The query head count.
        heads: usize,
    },
    /// The output's element count overflows the host's `usize`.
    ElementCountOverflow {
        /// The output shape.
        shape: Vec<usize>,
    },
    /// The typed packed E4M3FN storage has no lowering for this op on this target.
    E4m3Storage,
    /// A packed E4M3FN kernel over a zero-element operand or output; its packed layout has no words to
    /// address.
    ZeroElementE4m3,
    /// The packed E4M3FN dispatch size overflows the host's accounting.
    DispatchSizeOverflow,
    /// An indexed contraction over rows grouped by expert in tiles of `block` positions, on a device whose cheapest
    /// tiling of it has `tile_rows`-row output tiles (POOT-1451): a tile must be one bucket's.
    GroupedTileRows {
        /// The grouping's positions per tile.
        block: usize,
        /// The tiling's output tile rows.
        tile_rows: usize,
    },
    /// A register-tiled contraction compiled under a tiling pin ([`crate::CompileOptions::tiling_pin`]) whose pinned
    /// tiling this device does not run over this shape (a workgroup, register, LDS or staging limit, or a tile the
    /// shape's grouping rejects). The planner never plans another tiling in its place.
    PinnedTilingNotRunnable {
        /// The schedule of the pinned tiling.
        pinned: poot_kernelgen::Schedule,
    },
    /// An indexed contraction past the Gemv rows whose rows name their experts per row: the tiled schedule reads
    /// rows grouped by expert, which the `group_expert_rows` pass forms (POOT-1451).
    UngroupedExpertRows,
    /// A contraction or attention that reads its operands narrowed whose cheapest schedule on this device is
    /// not a matrix-unit one (POOT-1476): a GEMV, a scalar tiling or a streaming attention rounds for no speed, so
    /// the planner never plans one. `select_operand_precision` narrows an op only where a matrix-unit schedule
    /// wins; this refusal is the contract that no later change reverts it silently.
    NoMatrixUnitSchedule,
    /// A register-tiled contraction none of whose candidate tilings the device's compiler compiles without spilling
    /// (POOT-1505, [`crate::CompileOptions::register_feedback`]).
    NoTilingHoldsItsRegisters,
    /// The packed E4M3FN dispatch needs more x-workgroups than the target's grid allows.
    DispatchGridLimit {
        /// Threads the dispatch needs.
        threads: usize,
        /// X-workgroups those threads make at `workgroup_width`.
        workgroups_x: usize,
        /// Threads per workgroup.
        workgroup_width: usize,
        /// The target's x-grid limit, in workgroups.
        limit: usize,
    },
    /// A planned dispatch needs more workgroups along one grid axis than the target's grid allows. The
    /// two-stage greedy pick puts a row per Y workgroup and a row per X workgroup in its combine stage;
    /// the planner refuses rather than launching a grid the device cannot run.
    DispatchGridAxisLimit {
        /// The grid axis (0 = x) that overflows.
        axis: usize,
        /// Workgroups the dispatch needs along it.
        workgroups: usize,
        /// The target's limit along it.
        limit: usize,
    },
    /// The greedy pick publishes each winner's index as an f32 (the partials scratch and the `[rows, 2]`
    /// pair), and an f32 holds every integer only up to `2^24`: a vocabulary past `limit` has indices the
    /// route would round, so the planner refuses it instead of returning a wrong token id.
    ArgmaxIndexNotExact {
        /// The logits' last-axis extent.
        vocab: usize,
        /// The largest vocabulary whose every index is an exact f32 integer (`2^24`).
        limit: usize,
    },
    /// The op has no I32 kernel (reduction, row fusion, a division without total exact semantics, a unary
    /// that is not an exact integer primitive, a remainder by a literal zero). Every such refusal names a
    /// missing kernel: an I32 value is always stored as I32 words.
    ExactI32Op,
    /// The equation is an unfolded `Iota`. It is a pure compile-time constant: `transform::fold_iota`
    /// folds it to a `Storage::Computed` graph constant before planning (R466-019), so no kernel exists.
    UnfoldedIota,
    /// A row region with no reduction over a row value: its kernel walks the rows its first reduction reads
    /// (POOT-1456), so a region without one has no row to walk.
    RowRegionWithoutReduction,
    /// A step of a fused region cannot be lowered in the region's arithmetic.
    FusedStep(FusedStepGap),
    /// The equation has the wrong number of operands for its lowering.
    OperandCount {
        /// Operands the lowering takes.
        expected: usize,
        /// Operands the equation has.
        actual: usize,
    },
    /// An operand's shape violates the lowering's precondition: `shape` is the offending value's actual
    /// shape, `expected` the shape the lowering required of it.
    OperandShape {
        /// The operand whose shape is wrong.
        value: ValueId,
        /// The operand's actual shape.
        shape: Vec<usize>,
        /// The shape the lowering required.
        expected: Vec<usize>,
    },
    /// An operand is a strided view the lowering cannot read: only the layouts the lowering names are admitted.
    OperandLayout {
        /// The strided operand.
        value: ValueId,
    },
    /// A view binds its root at a byte offset that is not a multiple of the target's binding alignment, which the
    /// device would refuse (or a kernel's aligned loads would mis-read).
    ViewBindingAlignment {
        /// The view.
        value: ValueId,
        /// The byte offset it binds its root at.
        bound: u64,
        /// The alignment the target requires.
        align: u64,
    },
    /// A literal in the first operand position, which the planner's operand grammar does not read.
    LiteralFirstOperand,
    /// The index operand is not a form the lowering reads.
    IndexOperand,
    /// A reduction over an axis other than the last has no kernel on this target.
    NonLastAxisReduce {
        /// The reduced axis.
        axis: usize,
    },
    /// The clustered attention walk's end combine keeps one cluster's running state (`n_rep` heads of `dv` output
    /// channels and two scalars each) in workgroup memory, and not even one cluster's fits the device's
    /// `lds_bytes`.
    AttentionLds {
        /// Output channels of one head's running state.
        dv: usize,
        /// The device's workgroup memory, in bytes.
        lds_bytes: u32,
    },
    /// The clustered attention walk reduces a key's dot product with subgroup shuffles, and the device reports no
    /// subgroup of at least 32 lanes that runs them, or its code generator has no shuffle lowering.
    SubgroupShuffle,
    /// The clustered attention walk holds `needed` registers per lane across its key loop (the heads' query, output
    /// and softmax state, and the key and value runs), and even a full 32-lane cluster exceeds the `budget` the
    /// device's register file allows.
    AttentionRegisters {
        /// Registers a lane needs at the widest cluster.
        needed: u32,
        /// Registers a lane may hold across the loop.
        budget: u32,
    },
    /// No whole-lane run of a clustered attention key walk covers a head of `dk` key and `dv` value channels in at
    /// most 32 lanes: the head widths share no power-of-two run wide enough.
    AttentionHeadWidth {
        /// Key channels.
        dk: usize,
        /// Value channels.
        dv: usize,
    },
    /// The scan kernel keeps one state column (`rows` floats) per lane in workgroup memory, and not even one
    /// lane's fits the device's `lds_bytes`.
    ScanLds {
        /// State rows per lane.
        rows: usize,
        /// The device's workgroup memory, in bytes.
        lds_bytes: u32,
    },
    /// The block top-k kernel is one fixed workgroup of `lanes` lanes (one radix bin each) with `lds_needed` bytes of
    /// workgroup memory, and the device's workgroup, invocation or memory limits are below it.
    BlockTopKWorkgroup {
        /// Lanes the kernel needs in one workgroup.
        lanes: usize,
        /// The device's most invocations per workgroup.
        max_invocations: u32,
        /// Workgroup memory the kernel needs, in bytes.
        lds_needed: u64,
        /// The device's workgroup memory, in bytes.
        lds_bytes: u32,
    },
    /// The stable rank kernel sorts a row in workgroup memory: `lanes` lanes and `lds_needed` bytes (a key word and a
    /// tag word per element, the row padded to a power of two) for a row of `experts` elements, and the device's
    /// workgroup, invocation or memory limits are below it.
    RankExtent {
        /// Elements ranked per row.
        experts: usize,
        /// Lanes the kernel needs in one workgroup.
        lanes: usize,
        /// The device's most invocations per workgroup.
        max_invocations: u32,
        /// Workgroup memory the kernel needs, in bytes.
        lds_needed: u64,
        /// The device's workgroup memory, in bytes.
        lds_bytes: u32,
    },
    /// A plan-local scratch buffer (`DispatchPlan::scratch`) is larger than the device's single-buffer
    /// ceiling. The split-KV attention rule chooses the streaming schedule when its scratch does not fit,
    /// so this is the backstop for a plan that reached validation anyway: a typed refusal, never a failed
    /// device allocation.
    ScratchBytes {
        /// Size of the scratch buffer the plan needs, in bytes.
        needed: u64,
        /// The device's single-buffer limit, in bytes.
        max_buffer_bytes: u64,
    },
    /// The selected generator's own precondition on its shape or count arguments rejected this
    /// equation (card 531b): the planner chose this lowering for the equation's dtypes and target, but
    /// forwarded it a static value the generator itself refuses to build a body for.
    KernelGen(poot_kernelgen::KernelGenError),
    /// The planned kernel's body, launch or declared requirements do not fit the device's measured
    /// [`poot_target::DeviceCaps`], or need a capability the device does not expose.
    KernelResources(crate::device_validation::ResourceRefusal),
    /// No row of `packed_block_float::PACKED_LOWERING` admits this format for this
    /// `PackedKernelOpKind` on this target (card 542a, dquant.md D3): the descriptor-driven packed
    /// kernel generator has not yet staged this format/op/backend combination (K-quants and planar
    /// formats are 542b/542c; a schedule a test table omits is the same gap).
    PackedLowering {
        /// The packed format with no admitting row.
        format: poot_quant::WeightFormat,
        /// The packed op with no admitting row.
        op: crate::packed_block_float::PackedKernelOpKind,
    },
    /// A packed source's word offsets do not fit the `usize` this backend's kernels index with: a kernel
    /// addresses the source by `u32`-word index plus a bounded local bit offset, and `usize` is 32 bits on
    /// SPIR-V for Vulkan, so a source of more than `u32::MAX` words (~16 GiB) would wrap rather than read its
    /// high blocks (POOT-1317). A 64-bit backend (PTX, ROCm) has no such limit; the refusal is scoped to the
    /// one that does.
    PackedSourceAddressing {
        /// The packed format.
        format: poot_quant::WeightFormat,
        /// The uploaded source's size in `u32` words, guard word included.
        source_words: u64,
        /// The most `u32` words this backend's kernels address.
        max_words: u64,
    },
    /// No AIE schedule runs the equation: an AIE core runs one sequential loop, so a plan built from a thread
    /// grid or a shipped GPU template cannot run there, and a contraction needs a shape that some tiling over
    /// cores and runs of `K` fits within the part's limits (POOT-1283).
    AieSchedule,
    /// The equation's lowering reads GPU capabilities ([`poot_target::DeviceCaps`]) and the target is an
    /// AIE target, which has none.
    GpuOnly,
    /// The plan's shape ABI does not fit the AIE target's measured limits (POOT-664): the limit that is
    /// unknown, or the need and the offer.
    AieLimit(poot_npu_artifacts::AieLimitRefusal),
    /// The plan has no AIE shape ABI (the choice is not an AIE sequential schedule, or a binding is
    /// malformed).
    AieAbi(crate::AieAbiRefusal),
    /// The target computes in a narrower float than the equation's `dtype` and the dtype is not one a
    /// [`poot_target::NarrowingContract`] can cover (POOT-1159): BF16 or F64 arithmetic on an Intel NPU, which
    /// computes in FP16, would silently change the equation's semantics.
    Arithmetic {
        /// The float dtype the equation computes in.
        dtype: DType,
    },
    /// The equation touches `dtype` values and the target computes narrower, but its capabilities record no
    /// [`poot_target::NarrowingContract`] for them (POOT-1178): narrowing is a typed, bounded step of the
    /// region, never a conversion the planner makes without a recorded error bound.
    NarrowingContract {
        /// The float dtype that would be narrowed.
        dtype: DType,
    },
    /// An integer converts to a float on a target whose float width holds integers exactly only up to
    /// `exact_limit` (POOT-1180): the conversion changes the value above it, and the target records no bound
    /// on the integer, so the planner cannot show the conversion exact. An Intel NPU's FP16 holds the
    /// integers up to 2048, which a token position or an index exceeds.
    IntegerToFloat {
        /// The float dtype the integer converts to inside the region.
        to: DType,
        /// The largest magnitude below which every integer converts exactly.
        exact_limit: u32,
    },
    /// An inline literal of an equation computed under a [`poot_target::NarrowingContract`] lies outside the
    /// range the contract's bound holds for (POOT-1181): narrowing it would saturate to infinity, so the
    /// planner refuses it instead.
    NarrowingRange {
        /// The float dtype that would be narrowed.
        dtype: DType,
    },
    /// The Intel lowering table has no OpenVINO opset op with this op's semantics (POOT-1159).
    VpuOpset,
    /// An in-place row write (`ScatterUpdate`) on an Intel NPU whose slot map the graph does not declare inside
    /// `[-1, pool_slots)`. The vendor graph checks no index, so the lowering stands on the declared range, which
    /// the host holds a bound write map to ([`poot_graph_ir::Builder::write_map`]).
    ScatterSlotRange {
        /// The rows of the pool being written.
        pool_slots: usize,
    },
    /// A divide on an Intel NPU whose divisor is not one the device's divide is correct for (POOT-1704, POOT-1716):
    /// a literal outside the finite-reciprocal range, or a computed value the graph does not prove inside
    /// `[2^floor_log2, ceiling]` or `[-ceiling, -2^floor_log2]`. The vendor compiler clamps a computed FP16 divisor
    /// from below, so a zero or smaller one returns a wrong finite value, and a value past `ceiling` can saturate an
    /// FP16 overflow.
    DivisorRange {
        /// The least power of two a computed divisor's magnitude is proven at least.
        floor_log2: i32,
        /// The value its magnitude is proven at most, with one proven sign.
        ceiling: u32,
    },
    /// A divide on an Intel NPU by a square root whose operand the graph does not prove inside
    /// `[2^floor_log2, ceiling]` (POOT-1704): the vendor compiler clamps the value under a divisor's root to a range
    /// inside that one, and the device's root of a smaller value can be zero.
    RadicandRange {
        /// The least power of two the value under the root is proven at least.
        floor_log2: i32,
        /// The value it is proven at most.
        ceiling: u32,
    },
}

/// What a fused region step cannot be lowered to, by the region's arithmetic.
#[derive(Clone, Debug, PartialEq)]
pub enum FusedStepGap {
    /// A packed I32 lane read inside an f32 region.
    PackedLaneInFloatRegion,
    /// An f32 literal inside an exact I32 region.
    F32LiteralInExactRegion,
    /// An op an f32 region cannot hold.
    OpInFloatRegion(FusedOp),
    /// An op an exact I32 region cannot hold.
    OpInExactRegion(FusedOp),
}

/// A graph value whose storage a tensor-bound executor entry point cannot represent: those entry points
/// bind every value as four-byte f32 words, so a dtype with its own storage layout would be read at the
/// wrong element width. Unlike a [`Refusal`], this concerns a value, not an equation, and no target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageGap {
    /// An F16 dense-contraction weight is stored packed two elements per `u32` word (Card 1007), so it must be a
    /// const no other equation reads and no output observes.
    F16PackedLanes,
    /// An E4M3FN `DenseRowGather` table is stored packed four elements per `u32` word with padded rows
    /// (POOT-1060), so it must be a const no other equation reads and no output observes.
    E4m3PackedLanes,
    /// The dtype is none of the widths an Intel NPU region carries (F16, F32, I32).
    VpuDtype,
    /// A dense I8 or E4M3FN value has no element lane on any device: only a packed lane holds those bytes
    /// (a packed-weight carrier or a row-gather table), so no equation can compute one and no input, state or
    /// output can be one.
    NoDeviceLane,
    /// A checkpoint-storage-only dtype (`Bool`, `U8`, `I16`, `U16`, `U32`, `I64`, `U64`, `F64`, `E8M0`): a
    /// checkpoint header can carry it, no device buffer holds it.
    StorageOnlyDtype,
}

impl RefusalDtypes {
    pub(crate) fn of(g: GraphTables<'_>, eqn: &Eqn) -> Self {
        Self {
            operands: eqn
                .inputs
                .iter()
                .map(|operand| match operand {
                    Atom::Value(id) => g.aval(*id).dtype,
                    Atom::Lit(scalar) => scalar.dtype(),
                })
                .collect(),
            output: g.aval(eqn.out).dtype,
        }
    }
}

/// The equation being planned, its target and the limits any kernel it generates must fit. Every planner
/// refusal is built through [`Site::refuse`], so the equation, op, dtypes and target are always populated
/// from the equation itself and a site names only the missing capability.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Site<'a> {
    g: GraphTables<'a>,
    eqn: &'a Eqn,
    target: TargetId,
    limits: BodyLimits,
    pins: Pins<'a>,
}

/// The schedule choices a compile fixes for the calibration sweep and the tests that time or inspect one candidate
/// ([`crate::CompileOptions::tiling_pin`], [`crate::CompileOptions::indexed_rows_pin`],
/// [`crate::CompileOptions::gemv_cols_pin`], [`crate::CompileOptions::packed_gemv_pin`]). `Pins::default()` leaves
/// every choice to the cost model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pins<'a> {
    /// The tiling every register-tiled contraction must run.
    pub(crate) tiling: Option<poot_kernelgen::RegisterTiling>,
    /// How every per-row indexed contraction must run.
    pub(crate) indexed_rows: Option<crate::predicates::IndexedRows>,
    /// The columns per workgroup every dense decode Gemv must launch.
    pub(crate) gemv_cols: Option<u32>,
    /// The launch geometry every packed decode Gemv must run.
    pub(crate) packed_gemv: Option<crate::PackedGemvPin>,
    /// The device compiler a tiling's register feasibility is asked of ([`crate::CompileOptions::register_feedback`]);
    /// `None` leaves it to the register model.
    pub(crate) feedback: Option<&'a crate::RegisterFeedback>,
    /// The compile's operand-precision policy ([`crate::CompileOptions::matmul_precision`]): gates
    /// matrix-unit schedules that narrow operands (such as chunkwise `FragmentTiled` delta-rule scans).
    pub(crate) matmul_precision: poot_graph_ir::MatmulPrecision,
}

impl<'a> Site<'a> {
    pub(crate) fn new(
        g: GraphTables<'a>,
        eqn: &'a Eqn,
        target: impl Into<TargetId>,
        limits: BodyLimits,
    ) -> Self {
        Self {
            g,
            eqn,
            target: target.into(),
            limits,
            pins: Pins::default(),
        }
    }

    /// This site planning under `pins`.
    pub(crate) fn pinned(self, pins: Pins<'a>) -> Self {
        Self { pins, ..self }
    }

    /// How this site decides whether a candidate tiling holds its registers: the compile's feedback, or the model.
    pub(crate) fn feasibility(&self) -> poot_kernelgen::Feasibility<'_> {
        crate::register_feedback::feasibility(self.pins.feedback)
    }

    /// The tiling a register-tiled contraction at this site must run, if the compile pinned one.
    pub(crate) fn tiling_pin(&self) -> Option<poot_kernelgen::RegisterTiling> {
        self.pins.tiling
    }

    /// How a per-row indexed contraction at this site must run, if the compile pinned it.
    pub(crate) fn indexed_rows_pin(&self) -> Option<crate::predicates::IndexedRows> {
        self.pins.indexed_rows
    }

    /// The columns per workgroup a dense decode Gemv at this site must launch, if the compile pinned them.
    pub(crate) fn gemv_cols_pin(&self) -> Option<u32> {
        self.pins.gemv_cols
    }

    /// The geometry a packed decode Gemv at this site must run, if the compile pinned one.
    pub(crate) fn packed_gemv_pin(&self) -> Option<crate::PackedGemvPin> {
        self.pins.packed_gemv
    }

    /// The compile's operand-precision policy.
    pub(crate) fn matmul_precision(&self) -> poot_graph_ir::MatmulPrecision {
        self.pins.matmul_precision
    }

    /// The body limits a kernel generated at this site is held to.
    pub(crate) fn limits(&self) -> &BodyLimits {
        &self.limits
    }

    pub(crate) fn refuse(self, missing: Capability) -> PlanError {
        refusal_at(self.g, self.eqn, self.target, missing)
    }

    /// The value the equation produces.
    pub(crate) fn eqn_out(&self) -> ValueId {
        self.eqn.out
    }

    /// The logical dimensions of each value operand of the equation, then of its output: the shapes a
    /// serialized kernel's buffers are bound at.
    pub(crate) fn dims(&self) -> Vec<Vec<u64>> {
        value_ids(self.eqn)
            .into_iter()
            .chain([self.eqn.out])
            .map(|id| self.g.aval(id).shape.iter().map(|&d| d as u64).collect())
            .collect()
    }
}

/// The refusal of `eqn` on `target` for `missing`, with its op and dtypes read from the equation. For a
/// caller that refuses without planning a kernel and so has no [`Site`].
pub(crate) fn refusal_at(
    g: GraphTables<'_>,
    eqn: &Eqn,
    target: impl Into<TargetId>,
    missing: Capability,
) -> PlanError {
    let target = target.into();
    PlanError::Refused(Box::new(Refusal {
        eqn: eqn.out,
        op: eqn.op.clone(),
        dtypes: RefusalDtypes::of(g, eqn),
        target,
        missing,
    }))
}

impl fmt::Display for RefusalDtypes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, dtype) in self.operands.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{dtype}")?;
        }
        write!(f, " -> {}", self.output)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} = {} ({}) is refused on {:?}: {}",
            self.eqn,
            self.op.name(),
            self.dtypes,
            self.target,
            self.missing
        )
    }
}

impl std::error::Error for Refusal {}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Capability::CollectiveInStage => f.write_str(
                "a collective is a cut between stage programs, never an equation inside one",
            ),
            Capability::StateStorage { state, device } => write!(
                f,
                "state {state} cannot be stored in the form of its home on device {device:?}"
            ),
            Capability::PeerCopy => f.write_str(
                "the devices copy no values to one another, so none can cross between them",
            ),
            Capability::ImportedKernelPlanning => f.write_str(
                "the op lowers through imported-kernel production planning, not the generic planner",
            ),
            Capability::ParamElement {
                value,
                storage,
                param,
            } => {
                match value {
                    Some(value) => write!(f, "the buffer of {value}")?,
                    None => f.write_str("a scratch buffer")?,
                }
                write!(
                    f,
                    ", stored as {storage}, is bound to a kernel param of type {param:?}"
                )
            }
            Capability::OpLayout(error) => write!(f, "{error}"),
            Capability::OperandRank { value, rank, min } => write!(
                f,
                "operand {value} has rank {rank}, below the {min} the lowering reads"
            ),
            Capability::MaskHeadAxis { shape, heads } => write!(
                f,
                "the mask head axis must be 1 (broadcast) or {heads} (one per query head), got mask shape \
                 {shape:?}"
            ),
            Capability::ElementCountOverflow { shape } => {
                write!(f, "the output shape {shape:?} overflows usize")
            }
            Capability::DtypeLowering => {
                f.write_str("no kernel lowers this op for these operand and output dtypes")
            }
            Capability::E4m3Storage => {
                f.write_str("no packed E4M3FN storage lowering for this op on this target")
            }
            Capability::ZeroElementE4m3 => {
                f.write_str("no packed E4M3FN kernel over a zero-element operand or output")
            }
            Capability::DispatchSizeOverflow => {
                f.write_str("the packed E4M3FN dispatch size overflows host accounting")
            }
            Capability::GroupedTileRows { block, tile_rows } => write!(
                f,
                "no tiling runs rows grouped in tiles of {block} positions (the cheapest has {tile_rows}-row tiles)"
            ),
            Capability::PinnedTilingNotRunnable { pinned } => write!(
                f,
                "the pinned tiling {pinned:?} does not run over this contraction on this device"
            ),
            Capability::NoTilingHoldsItsRegisters => f.write_str(
                "no candidate tiling compiles without spilling on this device's compiler",
            ),
            Capability::NoMatrixUnitSchedule => f.write_str(
                "an op that reads narrowed operands has no matrix-unit schedule that beats its exact one",
            ),
            Capability::UngroupedExpertRows => f.write_str(
                "a tiled indexed contraction reads rows grouped by expert, not per-row expert ids",
            ),
            Capability::DispatchGridLimit {
                threads,
                workgroups_x,
                workgroup_width,
                limit,
            } => write!(
                f,
                "the packed E4M3FN dispatch needs {threads} threads ({workgroups_x} x-workgroups at width {workgroup_width}), above the grid limit {limit}"
            ),
            Capability::DispatchGridAxisLimit {
                axis,
                workgroups,
                limit,
            } => write!(
                f,
                "the dispatch needs {workgroups} workgroups along grid axis {axis}, above the target's limit {limit}"
            ),
            Capability::ArgmaxIndexNotExact { vocab, limit } => write!(
                f,
                "the argmax route carries token indices as f32, exact only up to {limit}; a vocabulary of {vocab} would round them"
            ),
            Capability::ExactI32Op => f.write_str("no I32 kernel for this op"),
            Capability::UnfoldedIota => f.write_str(
                "iota must be folded to a computed constant before planning (transform::fold_iota)",
            ),
            Capability::RowRegionWithoutReduction => {
                f.write_str("a row region needs a reduction over a row value to walk its rows")
            }
            Capability::FusedStep(gap) => write!(f, "{gap}"),
            Capability::OperandCount { expected, actual } => {
                write!(f, "the lowering reads {expected} operands, got {actual}")
            }
            Capability::OperandShape {
                value,
                shape,
                expected,
            } => {
                write!(f, "{value} has shape {shape:?}, the lowering needs {expected:?}")
            }
            Capability::OperandLayout { value } => {
                write!(f, "{value} is a strided view the lowering cannot read")
            }
            Capability::ViewBindingAlignment {
                value,
                bound,
                align,
            } => write!(
                f,
                "{value} binds its root at byte offset {bound}, not a multiple of the target's binding alignment {align}"
            ),
            Capability::LiteralFirstOperand => {
                f.write_str("a literal first operand is outside the planner's operand grammar")
            }
            Capability::IndexOperand => {
                f.write_str("the index operand is not a form the lowering reads")
            }
            Capability::NonLastAxisReduce { axis } => {
                write!(f, "no kernel reduces over axis {axis}, only the last axis")
            }
            Capability::AttentionLds { dv, lds_bytes } => write!(
                f,
                "the attention kernel needs workgroup memory for one cluster's end combine (at least {} bytes for one head at value dim {dv}), the device has {lds_bytes}",
                4 * (dv + 2)
            ),
            Capability::SubgroupShuffle => f.write_str(
                "the attention kernel reduces with subgroup shuffles, and the device reports no subgroup of 32 or more lanes that runs them",
            ),
            Capability::AttentionRegisters { needed, budget } => write!(
                f,
                "the attention kernel holds {needed} registers per lane across its key loop, the device's register file allows {budget}"
            ),
            Capability::AttentionHeadWidth { dk, dv } => write!(
                f,
                "no run of the attention key walk covers key dim {dk} and value dim {dv} in at most 32 lanes"
            ),
            Capability::ScanLds { rows, lds_bytes } => write!(
                f,
                "the scan kernel needs {} bytes of workgroup memory for one state column of {rows} rows, the device has {lds_bytes}",
                4 * rows
            ),
            Capability::BlockTopKWorkgroup {
                lanes,
                max_invocations,
                lds_needed,
                lds_bytes,
            } => write!(
                f,
                "the block top-k kernel needs a {lanes}-lane workgroup and {lds_needed} bytes of workgroup memory, the device has {max_invocations} invocations and {lds_bytes} bytes"
            ),
            Capability::RankExtent {
                experts,
                lanes,
                max_invocations,
                lds_needed,
                lds_bytes,
            } => write!(
                f,
                "the stable rank kernel sorts a row of {experts} elements with {lanes} lanes and {lds_needed} bytes of workgroup memory, the device has {max_invocations} invocations and {lds_bytes} bytes"
            ),
            Capability::ScratchBytes {
                needed,
                max_buffer_bytes,
            } => write!(
                f,
                "a scratch buffer of {needed} bytes exceeds the device's {max_buffer_bytes}-byte buffer limit"
            ),
            Capability::KernelGen(err) => write!(f, "kernel generator: {err}"),
            Capability::KernelResources(err) => write!(f, "kernel resources: {err}"),
            Capability::PackedLowering { format, op } => {
                write!(f, "no packed lowering admits {format:?} for {op:?}")
            }
            Capability::PackedSourceAddressing {
                format,
                source_words,
                max_words,
            } => write!(
                f,
                "a {format:?} source of {source_words} words is past the {max_words} words this backend's kernels address"
            ),
            Capability::AieSchedule => f.write_str(
                "no AIE schedule runs it (a shipped GPU template, a thread-grid kernel, or a contraction no \
                 tiling fits within the part's limits)",
            ),
            Capability::GpuOnly => f.write_str(
                "the lowering reads GPU capabilities and an AIE target has none",
            ),
            Capability::AieLimit(refusal) => write!(f, "AIE limit: {refusal}"),
            Capability::AieAbi(refusal) => write!(f, "AIE shape ABI: {refusal}"),
            Capability::Arithmetic { dtype } => write!(
                f,
                "the target does not compute in {dtype}; computing it narrower changes the equation's semantics"
            ),
            Capability::NarrowingContract { dtype } => write!(
                f,
                "the target computes narrower than {dtype} and records no numerical contract for narrowing it"
            ),
            Capability::IntegerToFloat { to, exact_limit } => write!(
                f,
                "an integer converts to {to} exactly only up to {exact_limit} and the target records no bound on its value"
            ),
            Capability::NarrowingRange { dtype } => write!(
                f,
                "a {dtype} literal lies outside the range the target's narrowing contract holds for"
            ),
            Capability::VpuOpset => {
                f.write_str("no OpenVINO opset op has this op's semantics")
            }
            Capability::ScatterSlotRange { pool_slots } => write!(
                f,
                "the slot map of a row write into {pool_slots} rows is not declared inside [-1, {pool_slots}), and the target checks no index"
            ),
            Capability::DivisorRange {
                floor_log2,
                ceiling,
            } => write!(
                f,
                "the target's divide is correct only for a finite literal divisor with a finite reciprocal or a divisor the graph proves inside [2^{floor_log2}, {ceiling}] or [-{ceiling}, -2^{floor_log2}], and this divisor is neither"
            ),
            Capability::RadicandRange {
                floor_log2,
                ceiling,
            } => write!(
                f,
                "the target's divide by a square root is correct only where the graph proves the value under the root inside [2^{floor_log2}, {ceiling}], and it does not"
            ),
        }
    }
}

impl fmt::Display for FusedStepGap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FusedStepGap::PackedLaneInFloatRegion => {
                f.write_str("a packed I32 lane cannot appear in an f32 fused region")
            }
            FusedStepGap::F32LiteralInExactRegion => {
                f.write_str("an f32 literal cannot appear in an exact I32 fused region")
            }
            FusedStepGap::OpInFloatRegion(op) => {
                write!(f, "{op:?} cannot appear in an f32 fused region")
            }
            FusedStepGap::OpInExactRegion(op) => {
                write!(f, "{op:?} cannot appear in an exact I32 fused region")
            }
        }
    }
}

impl fmt::Display for StorageGap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageGap::F16PackedLanes => f.write_str(
                "a packed-F16 dense-contraction weight must be a const read only by dense contractions, \
                 not a computed value, an output or a buffer another kernel reads natively",
            ),
            StorageGap::E4m3PackedLanes => f.write_str(
                "a packed-E4M3 row-gather table must be a const read only by dense row gathers, \
                 not a computed value, an output or a buffer another kernel reads as raw bytes",
            ),
            StorageGap::VpuDtype => f.write_str(
                "an Intel NPU region carries only F16, F32 and I32 values",
            ),
            StorageGap::NoDeviceLane => f.write_str(
                "a dense value of this dtype has no element lane; only packed-weight carriers and packed \
                 row-gather tables hold its bytes",
            ),
            StorageGap::StorageOnlyDtype => {
                f.write_str("a checkpoint-storage-only dtype has no device storage")
            }
        }
    }
}
