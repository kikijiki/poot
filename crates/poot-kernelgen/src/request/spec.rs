//! The typed kernel requests and the specs they carry.

use super::{
    AttentionCombineSpec, AttentionRows, AttentionSpec, BinOp, BlockTopKSpec, Body, BufferStorage,
    DeltaChunkSpec, DeltaChunkStage, DenseTiledWeight, DeviceCaps, ELEMENTWISE_2D_WORKGROUP_SIZE,
    ElementKind, Epilogue, FragmentDtype, FragmentOperand, FusedInput, FusedKernel, GemvActivation,
    GemvPrologue, KernelGenError, LaneStorage, Layout, MovementSpec, OperandPrecision,
    PackedKernelSpec, PackedQ8_1Contraction, QuantizeActivationQ8_1Spec, RowKernel, Rvalue,
    ScanSpec, Schedule, SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights, SiblingQ8_1Spec,
    SiblingTiledSpec, SiblingTiledWeights, StableRankSpec, Statement, Ty, WeightFormat,
    WeightLayout, WmmaDtype, WmmaShape, with,
};
use crate::fused::{LeafId, RowOp, RowValue};

/// A launch: the total thread grid `[x, y, z]` and the optional read-only `u32` metadata buffer a body
/// takes between its data inputs and its output (param order `[data inputs.., meta, out]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelLaunch {
    /// Total threads `[x, y, z]`; a caller divides by the body's workgroup size to get dispatch counts.
    pub grid: [u32; 3],
    /// Contents of the read-only `u32` metadata buffer, or `None` when the body takes none.
    pub meta: Option<Vec<u32>>,
}

impl KernelLaunch {
    pub(super) fn flat(threads: usize) -> Self {
        Self::grid([threads as u32, 1, 1])
    }

    pub(super) fn grid(grid: [u32; 3]) -> Self {
        Self { grid, meta: None }
    }
}

/// What [`generate`](crate::generate) returns: the kernel body and the launch that shapes it.
#[derive(Clone, Debug)]
pub struct Generated {
    /// The kernel body.
    pub body: Body,
    /// The launch that shapes it.
    pub launch: KernelLaunch,
}

/// What a kernel needs from the device that its `Body` does not state: declared by the generator (or by
/// the imported-kernel manifest) beside the body and launch. The resources the body does state (static
/// LDS, workgroup shape, matrix fragments) are measured from it by [`BodyUse::measure`], so a declaration
/// cannot understate them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelRequirements {
    /// The subgroup lane count a fragment op's collective is written for; `None` when the body uses no
    /// subgroup collective.
    pub subgroup_lanes: Option<u32>,
}

/// One matrix-fragment shape and operand dtype a body uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentUse {
    /// The operand dtype of the fragment.
    pub dtype: WmmaDtype,
    /// The fragment's matrix shape.
    pub shape: WmmaShape,
}

/// The device resources a [`Body`] states, measured from the body itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyUse {
    /// Static workgroup-local memory, in bytes: the sum over declared arrays of element width times
    /// length. There is no alignment or padding model (every measurable element is 2, 4 or 8 bytes and
    /// arrays are laid out back to back), and the sum saturates, so an overflow reads as "too large" and
    /// is refused, never wrapped.
    pub lds_bytes: u64,
    /// The workgroup size `[x, y, z]` the body declares.
    pub workgroup: [u32; 3],
    /// Every distinct matrix fragment, in first-use order.
    pub fragments: Vec<FragmentUse>,
    /// Whether any local or workgroup-local array of the body holds 64-bit floats, so the device must run the
    /// `Float64` capability.
    pub uses_float64: bool,
    /// Whether the body holds a [`Rvalue::SubgroupShuffleXor`], so the device must run subgroups of at least
    /// [`poot_kernel_ir::COLLECTIVE_LANES`] lanes.
    pub uses_shuffle: bool,
    /// Whether the body holds a [`Rvalue::Dot4I8Signed`], so the device must expose
    /// `ShaderFeatures::integer_dot_product`.
    pub uses_integer_dot_product: bool,
}

/// Whether `ty` is, or is made of, a 64-bit float.
pub(super) fn mentions_float64(ty: &Ty) -> bool {
    match ty {
        Ty::F64 => true,
        Ty::Ref { pointee, .. } => mentions_float64(pointee),
        Ty::Slice(elem) | Ty::Array { elem, .. } | Ty::Vec { elem, .. } => mentions_float64(elem),
        Ty::Unit
        | Ty::Bool
        | Ty::Usize
        | Ty::F16
        | Ty::BF16
        | Ty::F32
        | Ty::I32
        | Ty::U32
        | Ty::Fragment(_) => false,
    }
}

/// A workgroup-local array whose element type has no defined width.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("workgroup-local array {array} has element type {elem:?}, which has no static byte width")]
pub struct UnmeasurableLds {
    /// Index of the workgroup-local array in the body's declarations.
    pub array: usize,
    /// The array's element type.
    pub elem: Ty,
}

impl BodyUse {
    /// Measure `body`; refuses an LDS array whose element type has no static width.
    pub fn measure(body: &Body) -> Result<Self, UnmeasurableLds> {
        let mut lds_bytes = 0u64;
        for (array, decl) in body.workgroup_locals.iter().enumerate() {
            let width = match decl.elem_ty {
                Ty::F16 | Ty::BF16 => 2,
                Ty::F32 | Ty::I32 | Ty::U32 => 4,
                Ty::F64 => 8,
                // No static byte width: a new `Ty` variant must choose a side here to compile.
                Ty::Unit
                | Ty::Bool
                | Ty::Usize
                | Ty::Ref { .. }
                | Ty::Slice(_)
                | Ty::Array { .. }
                | Ty::Vec { .. }
                | Ty::Fragment(_) => {
                    return Err(UnmeasurableLds {
                        array,
                        elem: decl.elem_ty.clone(),
                    });
                }
            };
            lds_bytes = lds_bytes.saturating_add(width * u64::from(decl.len));
        }
        let mut fragments: Vec<FragmentUse> = Vec::new();
        for statement in body.blocks.iter().flat_map(|block| &block.statements) {
            let used = match *statement {
                Statement::WmmaLoad { dtype, shape, .. }
                | Statement::WmmaLoadLds { dtype, shape, .. }
                | Statement::WmmaStoreLds { dtype, shape, .. }
                | Statement::WmmaMma { dtype, shape, .. }
                | Statement::WmmaStore { dtype, shape, .. }
                | Statement::WmmaZero { dtype, shape, .. } => FragmentUse { dtype, shape },
                Statement::WmmaPackS8 { .. } => FragmentUse {
                    dtype: WmmaDtype::S8,
                    shape: WmmaShape::M16N16K16,
                },
                _ => continue,
            };
            if !fragments.contains(&used) {
                fragments.push(used);
            }
        }
        let uses_float64 = body.locals.iter().any(|local| mentions_float64(&local.ty))
            || body
                .workgroup_locals
                .iter()
                .any(|decl| mentions_float64(&decl.elem_ty));
        let uses_shuffle =
            body.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign(_, Rvalue::SubgroupShuffleXor { .. })
                    )
                });
        let uses_integer_dot_product =
            body.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    matches!(statement, Statement::Assign(_, Rvalue::Dot4I8Signed { .. }))
                });
        Ok(Self {
            lds_bytes,
            workgroup: body.workgroup_size,
            fragments,
            uses_float64,
            uses_shuffle,
            uses_integer_dot_product,
        })
    }
}

/// The `(x, y)` workgroup grid that lays `total` workgroups out with X filling up to `max_x` and the
/// remainder spilling onto Y. The one fold every 2-D grid in the planner and in [`generate`](crate::generate) uses.
pub fn fold_groups(total: usize, max_x: u32) -> (usize, usize) {
    let x = total.clamp(1, max_x as usize);
    (x, total.div_ceil(x))
}

/// The workgroup width of a one-thread-per-element body. The width is part of the request, so a request
/// that needs the wide workgroup is a different kernel (a different digest) from one that does not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Workgroup {
    /// [`Workgroup::NARROW_LANES`] lanes: the width of a launch whose flat grid fits the target's X cap.
    Narrow,
    /// [`ELEMENTWISE_2D_WORKGROUP_SIZE`] lanes (the portable Vulkan maximum): a flat launch past the cap at
    /// the narrow width, or any launch folded onto a 2-D grid.
    Wide,
}

impl Workgroup {
    /// The lanes of the narrow workgroup.
    pub const NARROW_LANES: usize = 64;

    /// Logical element/thread count at and above which flat elementwise and movement launches widen to
    /// [`Self::Wide`] (`256` lanes) when the device supports it, avoiding small 64-lane CTAs on large
    /// prefill tensors.
    pub const LARGE_LAUNCH_THREADS: usize = 1_000_000;

    /// The workgroup width for a flat launch of `threads` threads covering `elements` logical elements
    /// on `caps`: [`Self::Wide`] when the narrow width would exceed `caps.max_grid[0]` or when
    /// `elements >= Self::LARGE_LAUNCH_THREADS` and `caps` supports `ELEMENTWISE_2D_WORKGROUP_SIZE`
    /// lanes per workgroup.
    pub fn for_elements(elements: usize, threads: usize, caps: &DeviceCaps) -> Self {
        let exceeds_narrow_grid = threads.div_ceil(Self::NARROW_LANES) > caps.max_grid[0] as usize;
        let fits_wide_wg = caps.max_workgroup_size[0] as usize >= ELEMENTWISE_2D_WORKGROUP_SIZE
            && caps.max_workgroup_invocations as usize >= ELEMENTWISE_2D_WORKGROUP_SIZE;
        if exceeds_narrow_grid || (elements >= Self::LARGE_LAUNCH_THREADS && fits_wide_wg) {
            Self::Wide
        } else {
            Self::Narrow
        }
    }

    /// The workgroup width for a flat launch of `threads` threads on `caps`. Past what the wide
    /// workgroup clears, the launch must fold ([`Fold`]).
    pub fn for_threads(threads: usize, caps: &DeviceCaps) -> Self {
        Self::for_elements(threads, threads, caps)
    }

    /// Lanes per workgroup.
    pub fn lanes(self) -> usize {
        match self {
            Self::Narrow => Self::NARROW_LANES,
            Self::Wide => ELEMENTWISE_2D_WORKGROUP_SIZE,
        }
    }

    /// `body` with this workgroup width.
    pub(super) fn shape(self, mut body: Body) -> Body {
        body.workgroup_size[0] = self.lanes() as u32;
        body
    }
}

/// Who sizes a request's launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchOwnership {
    /// The generator builds the body and the grid that shapes it together (a row- or head-parallel
    /// reduction, a tile, a fixed-width workgroup): its workgroup width is the schedule's, and nothing may
    /// resize it.
    OwnsLaunch,
    /// One thread per element: the workgroup is the request's declared width (`workgroup_x` lanes), chosen
    /// before generation from the target's grid cap, and the body is generated at it.
    Elementwise {
        /// The workgroup's X extent the body is generated at.
        workgroup_x: u32,
    },
}

/// Whether a one-thread-per-element kernel folds past the target's X grid cap onto a 2-D grid of
/// `width`-wide workgroups. The planner decides `two_d` (a policy predicate over the equation and the
/// device); the body's workgroup width, `x_groups` and the launch grid all follow from it here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fold {
    /// Output elements the kernel computes, one thread each.
    pub numel: usize,
    /// Whether the kernel folds onto a 2-D grid; decided by the planner from the device's grid cap.
    pub two_d: bool,
    /// Threads per workgroup: the body is generated at this width. A folded launch is always
    /// [`Workgroup::Wide`].
    pub width: usize,
}

impl Fold {
    /// `threads` threads covering `elements` logical elements on the workgroup width chosen by
    /// [`Workgroup::for_elements`], or folded onto a 2-D grid of wide workgroups when `two_d`.
    pub fn new_for_elements(
        elements: usize,
        threads: usize,
        two_d: bool,
        caps: &DeviceCaps,
    ) -> Self {
        let workgroup = if two_d {
            Workgroup::Wide
        } else {
            Workgroup::for_elements(elements, threads, caps)
        };
        Self {
            numel: threads,
            two_d,
            width: workgroup.lanes(),
        }
    }

    /// `numel` threads on the workgroup width chosen by [`Workgroup::for_threads`], or folded onto a
    /// 2-D grid of wide workgroups when `two_d`.
    pub fn new(numel: usize, two_d: bool, caps: &DeviceCaps) -> Self {
        Self::new_for_elements(numel, numel, two_d, caps)
    }

    /// `numel` threads on the narrow workgroup, launched flat: a launch with no grid cap to clear.
    pub fn flat(numel: usize) -> Self {
        Self {
            numel,
            two_d: false,
            width: Workgroup::NARROW_LANES,
        }
    }

    fn groups(self, caps: &DeviceCaps) -> (usize, usize) {
        fold_groups(self.numel.div_ceil(self.width).max(1), caps.max_grid[0])
    }

    pub(super) fn x_groups(self, caps: &DeviceCaps) -> Option<usize> {
        self.two_d.then(|| self.groups(caps).0)
    }

    pub(super) fn launch(self, caps: &DeviceCaps) -> KernelLaunch {
        if self.two_d {
            let (x, y) = self.groups(caps);
            KernelLaunch::grid([(x * self.width) as u32, y as u32, 1])
        } else {
            KernelLaunch::flat(self.numel)
        }
    }

    /// `body` generated at this fold's workgroup width.
    pub(super) fn shape(self, mut body: Body) -> Body {
        body.workgroup_size[0] = self.width as u32;
        body
    }

    /// A one-thread-per-output contraction `body` launched on this fold with `width`-lane workgroups on the 1-D
    /// and the 2-D grid alike: the contraction owns its whole launch, so nothing reshapes it. The planner folds
    /// onto 2-D before `numel / width` workgroups would pass the X grid cap.
    pub(super) fn contraction(
        self,
        body: Body,
        caps: &DeviceCaps,
    ) -> Result<Generated, KernelGenError> {
        with(self.shape(body), self.launch(caps))
    }
}

/// A shape read through a physical [`Layout`] (a strided view, or the row-major default).
#[derive(Clone, Debug, Hash)]
pub struct ViewOperand {
    /// The logical shape read.
    pub shape: Vec<usize>,
    /// The physical layout the shape is read through (strides and offset).
    pub layout: Layout,
}

/// One generation request. See the module docs.
#[derive(Clone, Debug, Hash)]
pub enum KernelRequest {
    /// A dtype cast between two storage types, one thread per element at the given workgroup width.
    Cast(CastSpec, Workgroup),
    /// A pointwise region over leaves: any number of per-element steps, one thread per output element. A
    /// single unary, binary or scalar-literal op is the region of one step.
    Pointwise(PointwiseSpec),
    /// A row-wise fused region or a last-axis reduction.
    Row(RowSpec),
    /// A matmul or GEMV in one of its schedules.
    Contraction(ContractionSpec),
    /// The online-softmax attention generator, in its streaming or split-KV stage-one schedule.
    Attention(AttentionSpec),
    /// A run of rows of a streaming attention: one watchdog-sized dispatch of a prefill split by rows.
    AttentionRows(AttentionRows),
    /// The combine stage of a split-KV attention ([`AttentionSchedule::SplitKv`](crate::AttentionSchedule::SplitKv)).
    AttentionCombine(AttentionCombineSpec),
    /// A streaming recurrence over the sequence axis (delta rule or SSD).
    Scan(ScanSpec),
    /// A pure index-mapping copy: transpose, slice, broadcast, reshape, gather, concat, update, scatter.
    Movement(MovementSpec),
    /// A packed-weight kernel that is not a contraction.
    Packed(PackedRequest),
    /// Rotary position embedding over the leading `rot` channels of the head dim.
    Rope(RopeKernelSpec),
    /// Batched argtop-k index extraction.
    TopK(TopKSpec),
    /// The permutation that groups MoE rows by expert, and its inverse.
    ExpertGroup(ExpertGroupSpec),
    /// The per-query block selection of a sparse-attention indexer: a radix select over block scores.
    BlockTopK(BlockTopKSpec),
    /// The stable descending rank along the last axis of F32 scores: a bitonic sort of each row in workgroup memory.
    StableRank(StableRankSpec),
    /// Greedy token pick (`SampleRule::Greedy`) over `[rows, vocab] F32 -> [rows, 2] I32`:
    /// `(token_id, non_finite_index)` per row (AIE serialized schedule).
    GreedyPick(GreedyPickSpec),
    /// One stage of the chunkwise `C = 64` UT/WY delta-rule scan pipeline.
    DeltaChunk(DeltaChunkSpec),
    /// Quantize an activation tensor (`F32`/`BF16`/`F16`) into planar-row `I32` `Q8_1` blocks.
    QuantizeActivationQ8_1(QuantizeActivationQ8_1Spec),
}

impl KernelRequest {
    /// What this request's kernel needs from the device beyond its body (see [`KernelRequirements`]).
    pub fn requirements(&self) -> KernelRequirements {
        // A fragment schedule runs matrix-fragment collectives over subgroups of its layout's width
        // (`32` on wave32 WMMA/MMA/coopmat, `64` on wave64 CDNA MFMA); every other generated request uses
        // no subgroup collective.
        let contraction = match self {
            Self::Contraction(ContractionSpec::DenseTiled(spec)) => Some(spec.schedule),
            Self::Contraction(ContractionSpec::Packed(spec)) => Some(spec.schedule),
            Self::Contraction(ContractionSpec::Indexed(spec)) => Some(spec.schedule),
            Self::Contraction(ContractionSpec::SiblingTiled(spec)) => Some(spec.schedule),
            _ => None,
        };
        let subgroup_lanes = match contraction {
            Some(Schedule::FragmentTiled { tile, .. }) => Some(tile.layout.subgroup_lanes()),
            _ => match self {
                Self::Contraction(ContractionSpec::PackedQ8_1(spec)) => {
                    spec.schedule.fragment_subgroup_lanes()
                }
                Self::Attention(spec) => spec.fragment_subgroup_lanes(),
                Self::AttentionRows(rows) => rows.spec.fragment_subgroup_lanes(),
                Self::DeltaChunk(_) => Some(poot_kernel_ir::COLLECTIVE_LANES),
                _ => None,
            },
        };
        KernelRequirements { subgroup_lanes }
    }

    /// A human-readable name for this kernel: family, form and, for a dense contraction, its storage, launch and
    /// `K x N` shape. Display only: the plan key is the request's digest, and two shapes that share
    /// one shape-generic body still get two labels, so per-shape device time survives the key.
    pub fn display_label(&self) -> String {
        match self {
            Self::Contraction(ContractionSpec::DenseGemv {
                weight,
                schedule,
                k,
                n,
                epilogue,
                prologue,
            }) => {
                let launch = schedule_label(schedule);
                let epilogue = epilogue.as_ref().map_or_else(String::new, |epilogue| {
                    format!(":epilogue{}", epilogue.steps.len())
                });
                let pro = prologue.as_ref().map_or_else(String::new, |pro| {
                    format!(":prologue{}", pro.kernel.steps.len())
                });
                format!("contraction:dense_gemv:{weight}:{launch}:{k}x{n}{epilogue}{pro}")
            }
            Self::Contraction(ContractionSpec::Packed(packed)) => {
                let epilogue = packed
                    .epilogue
                    .as_ref()
                    .map_or_else(String::new, |epilogue| {
                        format!(":epilogue{}", epilogue.steps.len())
                    });
                let pro = packed.prologue.as_ref().map_or_else(String::new, |pro| {
                    format!(":prologue{}", pro.kernel.steps.len())
                });
                let shape = match packed.meta.as_slice() {
                    [k, n, ..] => {
                        let n = if packed.rows == PackedRows::Indexed
                            && matches!(packed.schedule, Schedule::Gemv { .. })
                        {
                            let sources = match packed.format.descriptor().storage {
                                poot_quant::OperandStorage::Blocks(_) => 1usize,
                                poot_quant::OperandStorage::Planar(layout) => layout.operands.len(),
                            };
                            let div = packed
                                .meta
                                .get(crate::contraction::META_PACKED_SLAB_WORDS + sources)
                                .copied()
                                .filter(|&d| d > 1)
                                .unwrap_or(1);
                            n / div
                        } else {
                            *n
                        };
                        format!("{k}x{n}")
                    }
                    _ => "?".to_string(),
                };
                format!(
                    "contraction:packed:{:?}:{:?}:{}:{shape}{epilogue}{pro}",
                    packed.format,
                    packed.rows,
                    schedule_label(&packed.schedule)
                )
            }
            Self::Contraction(ContractionSpec::SiblingGemv(spec)) => {
                let weight = match spec.weights {
                    SiblingGemvWeights::Dense(storage) => format!("{storage}"),
                    SiblingGemvWeights::Packed(format) => format!("{format:?}"),
                    SiblingGemvWeights::PackedIndexed {
                        format, experts, m, ..
                    } => {
                        format!("{format:?}:e{experts}:m{m}")
                    }
                };
                let launch = schedule_label(&spec.schedule);
                let pro = spec.prologue.as_ref().map_or_else(String::new, |pro| {
                    format!(":prologue{}", pro.kernel.steps.len())
                });
                match &spec.mode {
                    SiblingGemvMode::Separate { ns, epilogues } => {
                        let ns_label = ns
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join("+");
                        let steps: usize = epilogues.iter().flatten().map(|e| e.steps.len()).sum();
                        let epilogue = if steps > 0 {
                            format!(":epilogue{steps}")
                        } else {
                            String::new()
                        };
                        format!(
                            "contraction:sibling_gemv:separate:{weight}:{launch}:{}x({ns_label}){epilogue}{pro}",
                            spec.k
                        )
                    }
                    SiblingGemvMode::Combined {
                        siblings,
                        n,
                        epilogue,
                    } => format!(
                        "contraction:sibling_gemv:combined{siblings}:{weight}:{launch}:{}x{n}:epilogue{}{pro}",
                        spec.k,
                        epilogue.steps.len()
                    ),
                }
            }
            Self::Contraction(ContractionSpec::PackedQ8_1(packed)) => {
                let epilogue = packed
                    .epilogue
                    .as_ref()
                    .map_or_else(String::new, |epilogue| {
                        format!(":epilogue{}", epilogue.steps.len())
                    });
                let shape = match packed.meta.as_slice() {
                    [k, n, ..] => format!("{k}x{n}"),
                    _ => "?".to_string(),
                };
                format!(
                    "contraction:packed_q8_1:{:?}:{:?}:{}:{shape}{epilogue}",
                    packed.format,
                    packed.rows,
                    packed.schedule.label()
                )
            }
            Self::Contraction(ContractionSpec::SiblingQ8_1(spec)) => {
                format!("contraction:sibling_q8_1:{:?}:k{}", spec.format, spec.k)
            }
            Self::Contraction(ContractionSpec::SiblingTiled(spec)) => {
                let weight = match spec.weights {
                    SiblingTiledWeights::Dense(storage) => format!("{storage}"),
                    SiblingTiledWeights::Packed(format) => format!("{format:?}"),
                    SiblingTiledWeights::PackedIndexed { format, .. } => {
                        format!("{format:?}:Indexed")
                    }
                };
                let launch = schedule_label(&spec.schedule);
                if let Some(combined_ep) = &spec.combined {
                    let siblings = spec.ns.len();
                    let n_0 = spec.ns.first().copied().unwrap_or(0);
                    let steps = combined_ep.steps.len();
                    let epilogue = if steps > 0 {
                        format!(":epilogue{steps}")
                    } else {
                        String::new()
                    };
                    format!(
                        "contraction:sibling_tiled:combined{siblings}:{weight}:{launch}:{}x{n_0}{epilogue}",
                        spec.k
                    )
                } else {
                    let ns_label = spec
                        .ns
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("+");
                    let steps: usize = spec.epilogues.iter().flatten().map(|e| e.steps.len()).sum();
                    let epilogue = if steps > 0 {
                        format!(":epilogue{steps}")
                    } else {
                        String::new()
                    };
                    format!(
                        "contraction:sibling_tiled:{weight}:{launch}:{}x({ns_label}){epilogue}",
                        spec.k
                    )
                }
            }
            Self::Contraction(spec) => format!("contraction:{}", spec.form()),
            Self::DeltaChunk(spec) => {
                let stage = match spec.stage {
                    DeltaChunkStage::WyPrep { .. } => "wy_prep",
                    DeltaChunkStage::StateCarry { .. } => "state_carry",
                    DeltaChunkStage::ChunkOut { .. } => "chunk_out",
                };
                format!("delta_chunk:{stage}")
            }
            other => other.family().to_string(),
        }
    }

    /// Who sizes this request's launch: an elementwise request is generated at the workgroup it declares,
    /// every other request owns its launch.
    pub fn launch(&self) -> LaunchOwnership {
        let elementwise = |lanes: usize| LaunchOwnership::Elementwise {
            workgroup_x: lanes as u32,
        };
        match self {
            Self::Cast(_, workgroup) => elementwise(workgroup.lanes()),
            Self::Pointwise(spec) => match &spec.form {
                PointwiseForm::Float { fold }
                | PointwiseForm::FloatVec4 { fold }
                | PointwiseForm::ExactI32 { fold } => elementwise(fold.width),
                PointwiseForm::ExactI32Packed { workgroup, .. } => elementwise(workgroup.lanes()),
            },
            Self::Row(RowSpec::ReduceLast { workgroup, .. }) => elementwise(workgroup.lanes()),
            Self::Movement(spec) => elementwise(spec.fold.width),
            Self::Rope(spec) => elementwise(spec.workgroup.lanes()),
            Self::TopK(_)
            | Self::Row(RowSpec::Fused { .. } | RowSpec::FusedArms(_))
            | Self::Contraction(_)
            | Self::Attention(_)
            | Self::AttentionRows(_)
            | Self::AttentionCombine(_)
            | Self::Scan(_)
            | Self::DeltaChunk(_)
            | Self::Packed(_)
            | Self::ExpertGroup(_)
            | Self::BlockTopK(_)
            | Self::StableRank(_)
            | Self::GreedyPick(_)
            | Self::QuantizeActivationQ8_1(_) => LaunchOwnership::OwnsLaunch,
        }
    }

    /// How many side outputs the generated body writes, each a param between the reads (and metadata) and the
    /// last write (POOT-1456): a multi-output row kernel's [`RowKernel::side_outputs`], zero for every other request.
    pub fn side_writes(&self) -> usize {
        match self {
            Self::Row(RowSpec::Fused { kernel, .. }) => kernel.side_outputs.len(),
            Self::Row(RowSpec::FusedArms(spec)) => spec.arms.len().saturating_sub(1),
            Self::Contraction(ContractionSpec::SiblingGemv(spec)) => match &spec.mode {
                SiblingGemvMode::Separate { ns, .. } => ns.len().saturating_sub(1),
                SiblingGemvMode::Combined { .. } => 0,
            },
            Self::Contraction(ContractionSpec::SiblingQ8_1(spec)) => match &spec.mode {
                SiblingGemvMode::Separate { ns, .. } => ns.len().saturating_sub(1),
                SiblingGemvMode::Combined { .. } => 0,
            },
            Self::Contraction(ContractionSpec::SiblingTiled(spec)) => {
                if spec.combined.is_some() {
                    0
                } else {
                    spec.ns.len().saturating_sub(1)
                }
            }
            Self::StableRank(spec) => usize::from(spec.top_k.is_some()),
            Self::Scan(spec) => usize::from(spec.split_state),
            _ => 0,
        }
    }

    /// The family name, for diagnostics and the plan summary's `choice` column.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Cast(..) => "cast",
            Self::Pointwise(_) => "pointwise",
            Self::Row(_) => "row",
            Self::Contraction(_) => "contraction",
            Self::Attention(_) | Self::AttentionRows(_) => "attention",
            Self::AttentionCombine(_) => "attention_combine",
            Self::Scan(_) => "scan",
            Self::DeltaChunk(_) => "delta_chunk",
            Self::Movement(_) => "movement",
            Self::Packed(_) => "packed",
            Self::Rope(_) => "rope",
            Self::TopK(_) => "topk",
            Self::ExpertGroup(_) => "expert_group",
            Self::BlockTopK(_) => "block_top_k",
            Self::StableRank(_) => "stable_rank",
            Self::GreedyPick(_) => "greedy_pick",
            Self::QuantizeActivationQ8_1(_) => "quantize_activation_q8_1",
        }
    }
}

/// The schedule as a display label: a GEMV's width, columns, unroll, activation read and (above one) rows and depth, or
/// a tiled form's tiling.
pub(super) fn schedule_label(schedule: &Schedule) -> String {
    match schedule {
        Schedule::Gemv {
            width,
            cols,
            unroll,
            activation,
            rows,
            depth,
        } => {
            let read = match activation {
                GemvActivation::Scalar => "",
                GemvActivation::Vec4 => "v4",
            };
            // The default geometry keeps the label it always had: rows and depth name themselves above one.
            let rows = if rows.get() > 1 {
                format!("r{rows:?}")
            } else {
                String::new()
            };
            let depth = if depth.get() > 1 {
                format!("d{depth:?}")
            } else {
                String::new()
            };
            format!("w{width}c{cols}u{unroll}{read}{rows}{depth}")
        }
        Schedule::RegisterTiled {
            lanes,
            rows,
            cols,
            run,
        } => format!(
            "register_tiled{}x{}x{}r{}",
            lanes.get(),
            rows.get(),
            cols.get(),
            run.get()
        ),
        Schedule::FragmentTiled {
            waves_m,
            waves_n,
            tile,
            run,
            depth,
            pipeline,
        } => {
            let async_tag = match pipeline {
                crate::StagePipeline::Single => "",
                crate::StagePipeline::DoubleAsync => ":async",
            };
            format!(
                "fragment_tiled{}x{}x{}x{}r{}d{depth}{async_tag}",
                waves_m.get(),
                waves_n.get(),
                tile.rows,
                tile.cols,
                run.get()
            )
        }
    }
}

/// A dtype cast between two storage types.
#[derive(Clone, Debug, Hash)]
pub enum CastSpec {
    /// `f32` to `bf16`, one thread per element.
    F32ToBf16 {
        /// Elements converted.
        numel: usize,
    },
    /// `f32` to IEEE half, one thread per element.
    F32ToF16 {
        /// Elements converted.
        numel: usize,
    },
    /// IEEE half to `f32`, one thread per element.
    F16ToF32 {
        /// Elements converted.
        numel: usize,
    },
    /// `bf16` to `f32`, one thread per element.
    Bf16ToF32 {
        /// Elements converted.
        numel: usize,
    },
    /// `i32` to `f32`, one thread per element.
    I32ToF32 {
        /// Elements converted.
        numel: usize,
    },
    /// Pack f32 rows into E4M3FN words; one thread per packed output word.
    F32ToE4m3 {
        /// Logical shape of the `f32` input and the packed output (row-major, the last axis is the row).
        out_shape: Vec<usize>,
        /// Length of a row: the last-axis extent, packed to a whole number of words per row.
        row_len: usize,
    },
    /// Widen packed E4M3FN rows to f32; one thread per output element.
    E4m3ToF32 {
        /// Length of an output row (the last-axis extent); the packed input rows are padded to whole words.
        row_len: usize,
        /// Output elements, one thread each.
        numel: usize,
    },
}

impl CastSpec {
    /// Threads the cast launches: one per element, or per packed E4M3FN word for [`CastSpec::F32ToE4m3`].
    pub fn threads(&self) -> usize {
        match self {
            Self::F32ToBf16 { numel }
            | Self::F32ToF16 { numel }
            | Self::F16ToF32 { numel }
            | Self::Bf16ToF32 { numel }
            | Self::I32ToF32 { numel }
            | Self::E4m3ToF32 { numel, .. } => *numel,
            Self::F32ToE4m3 { out_shape, .. } => LaneStorage::BYTE_LANES.units(out_shape),
        }
    }
}

/// Which element form a pointwise region computes in.
#[derive(Clone, Debug, Hash)]
pub enum PointwiseForm {
    /// Float arithmetic (`fused_views`) on the elementwise 2-D fold, one thread per output element.
    Float {
        /// How the launch folds past the device's x-grid cap.
        fold: Fold,
    },
    /// Vectorized 4-lane F32 float arithmetic (`fused_views_vec4`): one thread per 4 aligned output
    /// elements via 128-bit `VectorLoad`/`VectorStore` (and `VectorSplat` for literals or inner
    /// broadcasts). `fold.numel` is `numel / 4` (vector groups).
    FloatVec4 {
        /// How the launch of `numel / 4` vector groups folds past the device's x-grid cap.
        fold: Fold,
    },
    /// A single exact-I32 step on the elementwise 2-D fold (the `Select` equation).
    ExactI32 {
        /// How the launch folds past the device's x-grid cap.
        fold: Fold,
    },
    /// An exact-I32 region; `pack` (empty for none) lists the lanes a row-folded pack writes, one thread
    /// per packed word.
    ExactI32Packed {
        /// The lanes one packed word is built from; empty for an unpacked region.
        pack: Vec<FusedInput>,
        /// The workgroup the flat launch runs at.
        workgroup: Workgroup,
    },
}

/// A fused pointwise region: its output shape, leaves, steps and the form it computes in.
#[derive(Clone, Debug, Hash)]
pub struct PointwiseSpec {
    /// The output's logical shape.
    pub out_shape: Vec<usize>,
    /// Output elements; a packed region launches one thread per packed word of them.
    pub numel: usize,
    /// The leaves, each with its shape and the layout it is read through.
    pub leaves: Vec<ViewOperand>,
    /// The region's steps and which value is written out.
    pub kernel: FusedKernel,
    /// Which element form the region computes in.
    pub form: PointwiseForm,
}

impl PointwiseSpec {
    /// Whether a pointwise `F32` region with `out_shape`, `leaves`, and `kernel` can run through
    /// [`PointwiseForm::FloatVec4`] (16-byte aligned 4-element vector loads/stores).
    pub fn supports_vec4(
        out_shape: &[usize],
        leaves: &[ViewOperand],
        kernel: &FusedKernel,
    ) -> bool {
        crate::fused::pointwise_supports_vec4(out_shape, leaves, kernel)
    }
}

/// Fast-path schedule knobs for [`RowSpec::Fused`]: whether reductions use a two-level subgroup
/// shuffle + small LDS combine, whether aligned contiguous `f32` leaves are read in 4-element
/// vectors, the per-lane iteration ceiling for register-caching reused input leaves across
/// reduce -> output passes, and whether narrow rows pack multiple independent rows per workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowSchedule {
    /// Reduce within each 32-lane subgroup via `Rvalue::SubgroupShuffleXor` and combine across
    /// subgroups through small LDS (`<= 2` barriers per reduction) instead of a full `log2(width)`
    /// LDS tree. Requires `width` to be a power of two in `32..=1024`.
    pub subgroup_reduce: bool,
    /// Vector width for aligned contiguous `f32` leaves (`1` = scalar, `4` = `Vec4`).
    pub vec_width: usize,
    /// Maximum iterations per lane for which reused input leaves are register-cached across the
    /// first reduction pass and subsequent passes (`0` disables caching).
    pub cache_max_iters: usize,
    /// Multi-row-per-workgroup schedule: each lane of the `width`-thread workgroup owns one whole
    /// row (`row = (gy * x_groups + gx) * width + lane`), executing reductions serially in
    /// registers with zero LDS and zero barriers. Used for narrow reductions across many rows
    /// (`n_cols <= MULTI_ROW_MAX_COLS`, `num_rows >= MULTI_ROW_MIN_ROWS`).
    pub multi_row: bool,
}

impl RowSchedule {
    /// Baseline scalar schedule with LDS tree reduction and no register caching (AIE `width = 1`
    /// and conservative fallback paths).
    pub const SCALAR: Self = Self {
        subgroup_reduce: false,
        vec_width: 1,
        cache_max_iters: 0,
        multi_row: false,
    };

    /// Maximum reduction extent (`n_cols`) eligible for multi-row-per-workgroup scheduling.
    pub const MULTI_ROW_MAX_COLS: usize = 16;

    /// Minimum row count (`num_rows`) required for multi-row-per-workgroup scheduling.
    pub const MULTI_ROW_MIN_ROWS: usize = 64;

    /// Workgroup width (rows per workgroup) for multi-row-per-workgroup scheduling.
    pub const MULTI_ROW_WG_SIZE: usize = 64;

    /// Default per-lane iteration ceiling for register-caching reused input leaves.
    pub const DEFAULT_CACHE_MAX_ITERS: usize = 8;

    /// Vector group width for `Vec4` row loads (four `f32` elements = 16 bytes).
    pub const VEC4_WIDTH: usize = 4;

    /// Whether a leaf with `leaf_shape`/`leaf_layout` and `storage` read against `row_shape` is
    /// guaranteed contiguous along the last axis and 16-byte (`4`-element) aligned at every row
    /// start for `Vec4` row loads.
    pub fn leaf_vec4_aligned(
        row_shape: &[usize],
        leaf_shape: &[usize],
        leaf_layout: &Layout,
        storage: BufferStorage,
    ) -> bool {
        crate::fused::row_leaf_vec4_aligned(row_shape, leaf_shape, leaf_layout, storage)
    }
}

impl Default for RowSchedule {
    fn default() -> Self {
        Self::SCALAR
    }
}

/// Start coordinate of [`KernelRowSink::WriteSlice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelSliceIndex {
    /// Compile-time constant coordinate along `axis`.
    Static(usize),
    /// Runtime 0-D `I32` buffer at bound read parameter index `LeafId`.
    Runtime(LeafId),
}

/// Half-split rotary position embedding applied inside a [`RowArmSpec`].
#[derive(Clone, Debug, Hash)]
pub struct KernelRowRotary {
    /// Even number of leading channels rotated (`2 <= rot <= n_cols`).
    pub rot: usize,
    /// Bound read parameter index of `cos` (`0..n_reads`).
    pub cos_read: LeafId,
    /// Bound read parameter index of `sin` (`0..n_reads`).
    pub sin_read: LeafId,
}

/// Destination write semantics of one [`RowArmSpec`].
#[derive(Clone, Debug, Hash)]
pub enum KernelRowSink {
    /// Dense contiguous row-major write of `num_rows * n_cols` elements in `out_ty`.
    Dense {
        /// Element type of this arm's output buffer (`Ty::F32`, `Ty::F16`, or `Ty::BF16`).
        out_ty: Ty,
    },
    /// In-place single-position `DynamicUpdateSlice` into a donated state buffer of shape `base_shape`
    /// along `axis` (`axis < base_shape.len() - 1`, `post_shape[axis] == 1`).
    WriteSlice {
        /// Element type of the donated state buffer (`Ty::F32`, `Ty::F16`, or `Ty::BF16`).
        out_ty: Ty,
        /// Full logical shape of the donated state buffer.
        base_shape: Vec<usize>,
        /// Updated axis (`< base_shape.len() - 1`).
        axis: usize,
        /// Position along `axis` (static constant or runtime `I32` scalar read parameter).
        index: KernelSliceIndex,
    },
    /// In-place `T = 1` paged `ScatterUpdate` into a donated state pool `[pool_rows, ..rest, n_cols]`
    /// at `slots[0]`.
    ScatterRows {
        /// Element type of the donated state pool (`Ty::F32`, `Ty::F16`, or `Ty::BF16`).
        out_ty: Ty,
        /// Number of rows in the state pool (`base_shape[0]`).
        pool_rows: usize,
        /// Bound `I32` read parameter index of `slots` (`[1]`).
        slots_read: LeafId,
    },
}

/// One independent row arm inside [`RowArmsSpec`]: optional row steps, optional half-split RoPE,
/// and either a dense store or an in-place state-write sink.
#[derive(Clone, Debug, Hash)]
pub struct RowArmSpec {
    /// Pre-post logical row shape of this arm (last axis == `RowArmsSpec::n_cols`).
    pub row_shape: Vec<usize>,
    /// Number of rows owned by this arm (`product(row_shape) / n_cols`).
    pub num_rows: usize,
    /// Steps computing this arm's pre-rotary row value in `f32`.
    pub steps: Vec<RowOp>,
    /// Pre-rotary row value produced by this arm (a read parameter leaf or a step in `steps`).
    pub value: RowValue,
    /// Post-reshape logical shape used for `cos`/`sin` broadcast and sink indexing (same `numel` and last axis `n_cols`).
    pub post_shape: Vec<usize>,
    /// Optional half-split rotary embedding applied in LDS before writing.
    pub rotary: Option<KernelRowRotary>,
    /// Destination buffer write semantics.
    pub sink: KernelRowSink,
}

/// Multi-arm row-wise fused kernel with optional per-arm rotary embedding and in-place state-write
/// sinks. Workgroups partition the concatenated rows of `arms`, with `arms` ordered in write-parameter
/// order (side outputs first, primary output last).
#[derive(Clone, Debug, Hash)]
pub struct RowArmsSpec {
    /// Common last-axis row width `D` across all arms.
    pub n_cols: usize,
    /// Number of bound read parameters (`0..n_reads`; donated sink bases are omitted).
    pub n_reads: usize,
    /// Storage of each bound read parameter (`f32`, `bf16_packed`, or `i32`).
    pub read_storage: Vec<BufferStorage>,
    /// Logical shape and physical layout of each bound read parameter.
    pub read_views: Vec<ViewOperand>,
    /// Arms in write-parameter order: side outputs first, primary output last.
    pub arms: Vec<RowArmSpec>,
    /// Workgroup width `w` (lanes per row).
    pub width: usize,
    /// Whether subgroup shuffle reductions are enabled for reduction arms.
    pub subgroup_reduce: bool,
}

/// A row-wise fused region or a last-axis reduction.
#[derive(Clone, Debug, Hash)]
pub enum RowSpec {
    /// A row-wise fused region: one workgroup of `width` lanes per row.
    Fused {
        /// The shape of the region's rows, `L ++ [kernel.n_cols]`: what every leaf broadcasts into, whatever the
        /// shapes of the values the kernel writes (a row value or a per-row scalar, POOT-1456).
        row_shape: Vec<usize>,
        /// Elements of `row_shape`; the row count is `numel / kernel.n_cols`.
        numel: usize,
        /// The leaves, each with its shape and the layout it is read through.
        leaves: Vec<ViewOperand>,
        /// The region's steps and which value is written out.
        kernel: RowKernel,
        /// Lanes per workgroup, one workgroup per row.
        width: usize,
        /// Fast-path schedule knobs (subgroup reduction, vector read width, register cache ceiling).
        schedule: RowSchedule,
    },
    /// Multi-arm row-wise fused region with optional per-arm rotary embedding and in-place state sinks.
    FusedArms(RowArmsSpec),
    /// A last-axis reduction over `cols`, one thread per output element.
    ReduceLast {
        /// The element type reduced.
        dt: Ty,
        /// The reduction operator.
        op: BinOp,
        /// The input tensor's logical shape and physical layout (strided view or contiguous).
        input: ViewOperand,
        /// The last-axis extent reduced per output element.
        cols: usize,
        /// The `f32` bit pattern of the reduction's initial value.
        init_bits: u32,
        /// Output elements, one thread each.
        numel: usize,
        /// The workgroup the flat launch runs at.
        workgroup: Workgroup,
    },
}

/// The dtype and shapes of a batched matmul.
#[derive(Clone, Debug, Hash)]
pub struct MatmulShapes {
    /// The output's shape: batch dimensions then `[M, N]`.
    pub out_shape: Vec<usize>,
    /// The left operand's shape: batch dimensions then `[M, K]`.
    pub a_shape: Vec<usize>,
    /// The right operand's shape: batch dimensions then `[K, N]`, or `[N, K]` for a checkpoint-order weight.
    pub b_shape: Vec<usize>,
}

/// A contraction request: which schedule and which operand storage computes one matmul or GEMV.
#[derive(Clone, Debug, Hash)]
pub enum ContractionSpec {
    /// The one-thread-per-output reference kernel, with `epilogue` applied to each output before the store.
    Serial {
        /// The element type of the operands and result.
        dt: Ty,
        /// Pointwise steps applied to each output before the store, if any.
        epilogue: Option<Epilogue>,
        /// The matmul's shapes.
        shapes: MatmulShapes,
        /// How the launch folds past the device's x-grid cap.
        fold: Fold,
    },
    /// The `DenseContraction` decode GEMV (`M == 1`): `schedule` (a [`Schedule::Gemv`]) over an `[N, K]` weight
    /// in `weight` storage (`BufferStorage::f32()`, `f16_packed()` or `bf16_packed()`), the shared Gemv loop nest
    /// with the dense operand load, `epilogue` (f32) applied to each column's sum before its store. The body is
    /// shape-generic: `K` and `N` ride in its `[K, N]` metadata; `k` also fixes whether a packed weight row
    /// starts on a word boundary.
    ///
    /// The weight is `[N, K]` by construction: one workgroup per output column over a `[K, N]` weight would read
    /// it at a stride of `N` elements per lane (the pattern card 035 removed), so the variant has no orientation
    /// field and a `[K, N]` Gemv cannot be written down.
    ///
    /// ```
    /// use poot_kernelgen::{ContractionSpec, GemvActivation, GemvRows, LoadDepth, Schedule};
    /// use poot_target::BufferStorage;
    ///
    /// let _gemv_over_n_by_k = ContractionSpec::DenseGemv {
    ///     weight: BufferStorage::f32(),
    ///     schedule: Schedule::Gemv {
    ///         width: 256,
    ///         cols: 4,
    ///         unroll: 4,
    ///         activation: GemvActivation::Scalar,
    ///         rows: GemvRows::ONE,
    ///         depth: LoadDepth::ONE,
    ///     },
    ///     k: 896,
    ///     n: 4864,
    ///     epilogue: None,
    ///     prologue: None,
    /// };
    /// ```
    ///
    /// ```compile_fail,E0559
    /// use poot_kernelgen::{
    ///     ContractionSpec, GemvActivation, GemvRows, LoadDepth, Schedule, WeightLayout,
    /// };
    /// use poot_target::BufferStorage;
    ///
    /// let _gemv_over_k_by_n = ContractionSpec::DenseGemv {
    ///     weight: BufferStorage::f32(),
    ///     layout: WeightLayout::Kn,
    ///     schedule: Schedule::Gemv {
    ///         width: 256,
    ///         cols: 4,
    ///         unroll: 4,
    ///         activation: GemvActivation::Scalar,
    ///         rows: GemvRows::ONE,
    ///         depth: LoadDepth::ONE,
    ///     },
    ///     k: 896,
    ///     n: 4864,
    ///     epilogue: None,
    ///     prologue: None,
    /// };
    /// ```
    DenseGemv {
        /// The weight's planned storage: `BufferStorage::f32()`, `f16_packed()` or `bf16_packed()`.
        weight: BufferStorage,
        /// The Gemv loop nest (a [`Schedule::Gemv`]).
        schedule: Schedule,
        /// The reduction length, the weight row length.
        k: usize,
        /// Output columns, the weight's rows.
        n: usize,
        /// Pointwise steps applied to each column's sum before the store, if any.
        epilogue: Option<Epilogue>,
        /// Optional single-row reduction prologue run into workgroup shared memory before the `K` loop.
        prologue: Option<Box<GemvPrologue>>,
    },
    /// Decode attention `scores @ V`: an LDS-parallel reduction over `cap`, `width` lanes per output.
    AttnScoresVGemv {
        /// Reduction length: the cache capacity.
        cap: usize,
        /// Output width per row.
        d: usize,
        /// Lanes per output, reducing over `cap` through workgroup memory.
        width: usize,
        /// Outputs, one workgroup each.
        numel: usize,
    },
    /// An `M > 1` contraction over a dense weight: the register-tiled loop nest ([`DenseTiledContraction`]).
    DenseTiled(DenseTiledContraction),
    /// A contraction over a packed weight: the descriptor-driven decode of `format` served to the planner's
    /// schedule ([`PackedContraction`]).
    Packed(PackedContraction),
    /// A contraction over a stacked `[E, K, N]` weight whose output row `m` reads expert slab `ids[m]`
    /// ([`IndexedContraction`]).
    Indexed(IndexedContraction),
    /// Horizontal sibling decode GEMV (`M == 1`) over `S` (`2..=8`) separate resident weights sharing one activation
    /// vector ([`SiblingGemvSpec`], POOT-1756).
    SiblingGemv(SiblingGemvSpec),
    /// `C += A @ B` over F32, one thread per output element: one run of `K` of a contraction cut along `K`, adding
    /// to the partial sums `C` holds (an AIE core's streamed tile program, [`crate::aie_contraction_schedule`]).
    Accumulate {
        /// The matmul's shapes: this run's operands and the whole output tile.
        shapes: MatmulShapes,
        /// How the launch folds past the device's x-grid cap.
        fold: Fold,
    },
    /// One run's program of a scalar F32 contraction over a transposed `[N, K]` checkpoint weight on an AIE core
    /// ([`crate::aie_contraction_schedule`]). Only [`crate::serialized_schedule`] builds it.
    AieScalarTransposed {
        /// How the `[N, K]` weight is bound (`F32` or `Bf16`).
        b: FragmentOperand,
        /// This run's operands (`[M, K]`, `[N, K]`) and the output tile (`[M, N]`).
        shapes: MatmulShapes,
        /// Whether the program adds to the partial sums the output tile holds (every run after the first).
        carried: bool,
    },
    /// One run's program of a contraction over an AIE core's bf16 matrix unit, to F32 sums
    /// ([`crate::aie_contraction_schedule`]). Only [`crate::serialized_schedule`] builds it: it is one thread's
    /// loop nest over operands that arrive in the unit's blocks, with no launch of a thread grid.
    AieFragment(AieFragmentContraction),
    /// A `Q8_1` quantized-activation integer contraction over a raw packed-block weight
    /// ([`PackedQ8_1Contraction`], POOT-1762).
    PackedQ8_1(PackedQ8_1Contraction),
    /// Horizontal `Q8_1` sibling contraction (`M == 1`) over `S` (`2..=8`) integer packed weights sharing one
    /// `Q8_1` activation vector ([`SiblingQ8_1Spec`], POOT-1762).
    SiblingQ8_1(SiblingQ8_1Spec),
    /// Horizontal tiled `M > 1` multi-projection sibling contraction over `S` (`2..=8`) separate resident weights
    /// sharing one `[m_rows, K]` activation ([`SiblingTiledSpec`], POOT-1776 / POOT-1779).
    SiblingTiled(SiblingTiledSpec),
}

/// How one run of an AIE core's matrix-unit contraction loads its starting accumulator and stores its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AieFragmentStep {
    /// First (or only) step into an `F32` output buffer (`out: &mut [f32]`): zero accumulator, store `F32` to `out`.
    FirstF32,
    /// Carried step (`k_steps > 1`) into an `F32` output buffer (`out: &mut [f32]`): load `F32` from `out`, store `F32` to `out`.
    CarriedF32,
    /// Single-K-step (`k_steps == 1`) into a `BF16` output buffer (`out: &mut [bf16]`, no scratch): zero accumulator, narrow once to `BF16` into `out`.
    SingleBf16,
    /// First step of a K-streamed (`k_steps > 1`) `BF16` contraction (`out: &mut [bf16], scratch: &mut [f32]`): zero accumulator, store `F32` to `scratch`.
    FirstScratchBf16,
    /// Middle step (`1 .. k_steps - 1`) of a K-streamed (`k_steps > 2`) `BF16` contraction (`out: &mut [bf16], scratch: &mut [f32]`): load `F32` from `scratch`, store `F32` to `scratch`.
    CarriedScratchBf16,
    /// Final step (`k_steps - 1`) of a K-streamed (`k_steps > 1`) `BF16` contraction (`out: &mut [bf16], scratch: &mut [f32]`): load `F32` from `scratch`, narrow once to `BF16` into `out`.
    LastScratchBf16,
}

impl AieFragmentStep {
    /// Whether the body takes a 4th tile-local `F32` scratch parameter (`&mut [f32]`).
    pub(crate) const fn has_scratch(self) -> bool {
        matches!(
            self,
            Self::FirstScratchBf16 | Self::CarriedScratchBf16 | Self::LastScratchBf16
        )
    }

    /// Whether the body loads the starting accumulator from its `F32` accumulator buffer (`out` or `scratch`).
    pub(crate) const fn loads_accumulator(self) -> bool {
        matches!(
            self,
            Self::CarriedF32 | Self::CarriedScratchBf16 | Self::LastScratchBf16
        )
    }

    /// Whether the contraction's host-visible output buffer holds `BF16` elements (vs `F32`).
    pub(crate) const fn is_bf16_output(self) -> bool {
        !matches!(self, Self::FirstF32 | Self::CarriedF32)
    }

    /// The kernel-IR element type of the output buffer parameter (`param 3`).
    pub(crate) const fn out_ty(self) -> Ty {
        if self.is_bf16_output() {
            Ty::BF16
        } else {
            Ty::F32
        }
    }

    /// The host-visible element kind of the output binding.
    pub(crate) const fn out_element(self) -> ElementKind {
        if self.is_bf16_output() {
            ElementKind::Bf16
        } else {
            ElementKind::F32
        }
    }
}

/// One run's program of an AIE core's matrix-unit contraction: its operands as bound, the run's shapes, and
/// its step role (`first` / `carried` / `last`, `F32` or `BF16` output).
#[derive(Clone, Debug, Hash)]
pub struct AieFragmentContraction {
    /// How the left operand's run is bound.
    pub a: FragmentOperand,
    /// How the right operand's run is bound.
    pub b: FragmentOperand,
    /// Whether the right operand is bound in transposed `[N, K]` checkpoint layout (`DenseContraction`).
    pub b_transposed: bool,
    /// This run's operands and the whole output tile.
    pub shapes: MatmulShapes,
    /// How this step starts its accumulator and stores its result.
    pub step: AieFragmentStep,
}

impl ContractionSpec {
    /// Whether this form's generator takes a pointwise epilogue over each output before its store: every form
    /// does but the decode attention `scores @ V` reduction, which has no per-output store to apply one to.
    /// The planner asks it of the head's planned request, so a head fuses an epilogue exactly where its own
    /// schedule carries one.
    pub fn accepts_epilogue(&self) -> bool {
        match self {
            Self::Serial { .. }
            | Self::DenseGemv { .. }
            | Self::DenseTiled(_)
            | Self::Packed(_)
            | Self::PackedQ8_1(_)
            | Self::Indexed(_) => true,
            Self::AttnScoresVGemv { .. }
            | Self::SiblingGemv(_)
            | Self::SiblingQ8_1(_)
            | Self::SiblingTiled(_)
            | Self::Accumulate { .. }
            | Self::AieScalarTransposed { .. }
            | Self::AieFragment(_) => false,
        }
    }

    /// The contraction form's name, for [`KernelRequest::display_label`].
    fn form(&self) -> &'static str {
        match self {
            Self::Serial { .. } => "serial",
            Self::DenseGemv { .. } => "dense_gemv",
            Self::AttnScoresVGemv { .. } => "attn_scores_v_gemv",
            Self::DenseTiled(_) => "dense_tiled",
            Self::Packed(_) => "packed",
            Self::PackedQ8_1(_) => "packed_q8_1",
            Self::Indexed(_) => "indexed",
            Self::SiblingGemv(_) => "sibling_gemv",
            Self::SiblingQ8_1(_) => "sibling_q8_1",
            Self::SiblingTiled(_) => "sibling_tiled",
            Self::Accumulate { .. } => "accumulate",
            Self::AieScalarTransposed { .. } => "aie_scalar_transposed",
            Self::AieFragment(_) => "aie_fragment",
        }
    }
}

/// An `M > 1` contraction over a dense weight: [`Schedule::RegisterTiled`]'s block-diagonal loop nest over `weight`
/// (an `[N, K]` weight in any dense storage, or an f32 `[K, N]` one), with `epilogue` (f32) applied to each output
/// before its store. The body is shape-generic; the planner chooses the tiling and the launch (the tiles folded
/// onto the grid and split into tile ranges, each its own request), so `grid` and `meta` ride in the request.
/// `meta` is `[K, out_per_block, m_per_block, x_groups, tile_offset]`.
#[derive(Clone, Debug, Hash)]
pub struct DenseTiledContraction {
    /// The weight's orientation and planned storage.
    pub weight: DenseTiledWeight,
    /// The loop nest (a [`Schedule::RegisterTiled`]).
    pub schedule: Schedule,
    /// Pointwise steps applied to each output before the store, if any.
    pub epilogue: Option<Epilogue>,
    /// Total threads `[x, y, z]` the planner chose for the launch.
    pub grid: [u32; 3],
    /// The metadata buffer's contents.
    pub meta: Vec<u32>,
    /// How the activation and the weight are read.
    pub precision: OperandPrecision,
    /// The fragment dtype the activation buffer holds its values in, when the planner stored the activation narrow
    /// because every reader narrows it to that dtype (POOT-1448); `None` for an f32 activation.
    pub activation_stored: Option<FragmentDtype>,
}

/// A contraction over a packed weight in `format`: `schedule`'s loop nest over the weight's descriptor-driven
/// decode, with `epilogue` applied to each column's sum before its store. The planner validates and chooses the
/// launch (the schedule's grid, folded and checked against the device's limits with a typed refusal), so `grid`
/// and `meta` ride in the request.
#[derive(Clone, Debug, Hash)]
pub struct PackedContraction {
    /// The weight's format, whose descriptor drives the decode.
    pub format: WeightFormat,
    /// How output rows meet weight rows: one weight (block-diagonal or dense), or an expert-stacked table.
    pub rows: PackedRows,
    /// The loop nest the decode is served to.
    pub schedule: Schedule,
    /// Pointwise steps applied to each column's sum before the store, if any.
    pub epilogue: Option<Epilogue>,
    /// Total threads `[x, y, z]` the planner chose for the launch.
    pub grid: [u32; 3],
    /// The metadata buffer's contents (`K`, `N` and further shape facts, by schedule).
    pub meta: Vec<u32>,
    /// How the activation and the decoded weight are read.
    pub precision: OperandPrecision,
    /// The fragment dtype the activation buffer holds its values in, when the planner stored the activation narrow
    /// because every reader narrows it to that dtype (POOT-1448, POOT-1339); `None` for an f32 activation.
    pub activation_stored: Option<FragmentDtype>,
    /// When `true` on an indexed GEMV, the activation buffer holds one `[1, K]` token row shared across
    /// all `M` routed rows (`strides == [0, 1]`), so every row reads from offset `0`.
    pub broadcast_activation: bool,
    /// Optional single-row reduction prologue run into workgroup shared memory before the `K` loop.
    pub prologue: Option<Box<GemvPrologue>>,
}

/// How a [`PackedContraction`]'s output rows meet the packed weight's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedRows {
    /// One weight: the output column is the weight row (`blocks` of them side by side). Params
    /// `(activation, sources.., [epilogue leaves..], metadata, out)`.
    Blocks,
    /// An expert-stacked table: output row `m` reads the slab of expert `ids[m]` in every source, and an id
    /// outside `0..E` makes that row NaN. Params `(activation, ids, sources.., [epilogue
    /// leaves..], metadata, out)`, metadata `[K, N, E, slab_words per source..]`. A [`Schedule::Gemv`] only.
    Indexed,
}

impl PackedRows {
    /// The index of the first source parameter: after the unit param, the activation, and (indexed) the ids.
    pub(crate) const fn leading_params(self) -> u32 {
        match self {
            Self::Blocks => 2,
            Self::Indexed => 3,
        }
    }
}

/// A contraction over a stacked `[E, K, N]` weight, `out[m, n] = sum over k of x[m, k] * W[ids[m], k, n]`: output
/// row `m` reads expert slab `ids[m]`, and an id outside `0..E` makes that row NaN. `schedule` is
/// [`Schedule::Gemv`] (decode) or [`Schedule::RegisterTiled`], which is segmented here: a tile whose rows select
/// several experts walks them. The activation and output are f32, the ids are `I32`, and the weight is read in `weight` storage (f32 or
/// packed BF16); `epilogue` (f32) runs over each output element's sum before its store. The planner chooses the
/// launch (the grid folded and checked against the device's limits) and the metadata `[K, N, M, x_groups,
/// tile_offset, E]`.
#[derive(Clone, Debug, Hash)]
pub struct IndexedContraction {
    /// [`Schedule::Gemv`] for decode or [`Schedule::RegisterTiled`] for prefill.
    pub schedule: Schedule,
    /// How each expert slab of the weight is stored: [`WeightLayout::Kn`] `[K, N]` or [`WeightLayout::Nk`] `[N, K]`.
    pub layout: WeightLayout,
    /// The weight buffer's planned storage: `BufferStorage::f32()` or `BufferStorage::bf16_packed()`. Part of the
    /// request, so a body built for one storage is never served for another.
    pub weight: BufferStorage,
    /// Pointwise steps applied to each output element's sum before the store, if any.
    pub epilogue: Option<Epilogue>,
    /// Total threads `[x, y, z]` the planner chose for the launch.
    pub grid: [u32; 3],
    /// The metadata buffer's contents: `[K, N, M, x_groups, tile_offset, E]`.
    pub meta: Vec<u32>,
    /// How the activation and the weight are read.
    pub precision: OperandPrecision,
}

/// A generated packed-weight kernel that is not a contraction (a standalone dequantize or a row gather). The
/// planner validates and chooses the launch, so it rides in the request.
#[derive(Clone, Debug, Hash)]
pub struct PackedRequest {
    /// Name the generated body carries.
    pub name: &'static str,
    /// Which packed kernel to generate.
    pub spec: PackedKernelSpec,
    /// Total threads `[x, y, z]` the planner chose for the launch.
    pub grid: [u32; 3],
    /// The metadata buffer's contents.
    pub meta: Vec<u32>,
}

/// Rotary position embedding in half-split (GPT-NeoX) form, over the leading `rot` channels of the head dim.
#[derive(Clone, Debug, Hash)]
pub struct RopeKernelSpec {
    /// The storage element type of `x`, `cos`, `sin` and the output.
    pub dt: Ty,
    /// The shape of `x`, which is also the output's.
    pub x_shape: Vec<usize>,
    /// The shape of `cos` and `sin`, broadcast into `x` over the leading axes.
    pub cos_shape: Vec<usize>,
    /// Channels of the head dim that are rotated; the rest pass through.
    pub rot: usize,
    /// Output elements, one thread each.
    pub numel: usize,
    /// The workgroup the flat launch runs at.
    pub workgroup: Workgroup,
}

/// Batched argtop-k index extraction: `rank [rows, e]` to `out [rows, k]`.
#[derive(Clone, Debug, Hash)]
pub struct TopKSpec {
    /// Entries per row of `rank`.
    pub e: usize,
    /// Indices extracted per row.
    pub k: usize,
    /// Output elements (`rows * k`), one thread each.
    pub numel: usize,
    /// The workgroup the flat launch runs at.
    pub workgroup: Workgroup,
}

/// Which dispatch of an expert-grouping plan a request generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertGroupStage {
    /// Single-workgroup grouping for small row counts (`M < 512`).
    Single,
    /// Multi-workgroup stage 1: count each tile's rows per bucket into `tile_counts[groups * buckets]`.
    Histogram {
        /// Number of row tiles (`ceil(M / EXPERT_GROUP_TILE_ROWS)`).
        groups: usize,
    },
    /// Multi-workgroup stage 2: exclusive prefix sum over buckets and tiles into
    /// `offsets[(groups + 1) * buckets + 1]`.
    Prefix,
    /// Multi-workgroup stage 3: parallel scatter of each tile's rows, per-bucket padding, tile buckets,
    /// and trailing empty tail fill.
    Scatter {
        /// Number of row tiles (`ceil(M / EXPERT_GROUP_TILE_ROWS)`).
        groups: usize,
    },
}

/// The block-aligned grouping of MoE rows by expert (POOT-1451): `ids [M]` to the
/// [`poot_graph_ir::ExpertGrouping`] layout, either in one workgroup (`Single`) or as a 3-stage
/// multi-workgroup parallel plan (`Histogram`, `Prefix`, `Scatter`).
#[derive(Clone, Debug, Hash)]
pub struct ExpertGroupSpec {
    /// The expert count; ids in `0..experts` are valid.
    pub experts: usize,
    /// Positions per tile.
    pub block: usize,
    /// Which dispatch of the grouping plan this request builds.
    pub stage: ExpertGroupStage,
}

impl ExpertGroupSpec {
    /// Workgroup-memory bytes required by [`ExpertGroupStage::Prefix`] for `experts` experts.
    pub const fn prefix_lds_bytes(experts: usize) -> u64 {
        crate::data_movement::expert_group_prefix_lds_bytes(experts)
    }
}

/// Greedy token pick (`SampleRule::Greedy`) over `[rows, vocab]` F32 logits to `[rows, 2]` I32 pairs
/// `(token_id, non_finite_index)`. Only [`crate::serialized_schedule`] builds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GreedyPickSpec {
    /// Flattened leading row count.
    pub rows: usize,
    /// Vocabulary width (last axis of `logits`).
    pub vocab: usize,
}
