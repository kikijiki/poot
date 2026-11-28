//! The one generation seam: [`generate`] turns a [`KernelRequest`] into a kernel `Body` and its launch
//! shape for a target.
//!
//! A request is plain data: the planner picks the family, schedule and widths from shapes and
//! [`DeviceCaps`] (policy lives in `poot-graph-plan`), and the generator implements that selection. It
//! does not choose a performance policy. [`generate`] is a pure function of `(request, caps)`, so
//! the request is the kernel's identity: the planner digests its typed fields (its `Hash`, an `f32` by its bit
//! pattern) into a plan key, and two requests that differ in any parameter are different kernels. How a request
//! prints is not part of that identity.
//!
//! The launch grid is derived here from the request, in threads (`[x, y, z]`; a caller divides by the
//! body's workgroup size to get dispatch counts), so a body and the grid that shapes it come out of one
//! function and cannot disagree.

use poot_kernel_ir::serialize::{Grid, serialize_grid};
use poot_kernel_ir::{BinOp, Body, MathOp, Rvalue, Statement, Ty, UnOp, WmmaDtype, WmmaShape};
use poot_target::{BufferStorage, DeviceCaps, ElementKind, RoundingConversions};

use crate::KernelGenError;
use crate::aie_row::row_contract;
use crate::attention::{
    AttentionCombineSpec, AttentionRows, AttentionSpec, attention_body, attention_combine_body,
};
use crate::block_top_k::{BlockTopKSpec, block_top_k_body};
use crate::contraction::{
    DenseTiledWeight, Epilogue, GemvActivation, Schedule, StagedWeight, TiledExtents, TiledRead,
    dense_contraction, dense_tiled_contraction, indexed_contraction,
};
use crate::data_movement::{
    MovementOp, MovementSpec, Storage, arg_top_k_dt, expert_group, expert_group_lanes,
    movement_body, rope_dt,
};
use crate::elementwise::{
    ELEMENTWISE_2D_WORKGROUP_SIZE, cast_bf16_to_f32, cast_f16_to_f32, cast_f32_to_bf16,
    cast_f32_to_f16, cast_i32_to_f32,
};
use crate::error::BodyStage;
use crate::fp8::{e4m3fn_packed_to_f32, f32_to_e4m3fn_packed};
use crate::fused::{
    FusedInput, FusedKernel, FusedScalarOp, LeafTy, RowKernel, fused_i32_views_grid,
    fused_i32_views_grid_pack, fused_row_parallel_views, fused_views, pointwise_size, row_size,
};
use crate::gemv::attn_scores_v_gemv_lds;
use crate::helpers::{BodyBudget, BodyLimits, BodySize, Layout, WeightLayout};
use crate::matmul::{
    matmul_batched_accumulate_grid, matmul_batched_dt_grid, matmul_batched_epilogue_dt_grid,
};
use crate::packed::{PackedKernelSpec, packed_contraction, packed_kernel};
use crate::reduce::reduce_last_dt;
use crate::scan::{ScanSpec, scan_body};
use crate::stable_rank::{StableRankSpec, stable_rank_body};
use poot_graph_ir::{FragmentDtype, OperandPrecision};
use poot_quant::format::WeightFormat;

/// The entry-point name every generated body but the named ones below carries; the shared name the GPU
/// emitters look up.
const ENTRY: &str = "k";

fn product(shape: &[usize]) -> u64 {
    shape
        .iter()
        .fold(1u64, |n, &dim| n.saturating_mul(dim as u64))
}

/// A launch: the total thread grid `[x, y, z]` and the optional read-only `u32` metadata buffer a body
/// takes between its data inputs and its output (param order `[data inputs.., meta, out]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    /// Total threads `[x, y, z]`; a caller divides by the body's workgroup size to get dispatch counts.
    pub grid: [u32; 3],
    /// Contents of the read-only `u32` metadata buffer, or `None` when the body takes none.
    pub meta: Option<Vec<u32>>,
}

impl Launch {
    fn flat(threads: usize) -> Self {
        Self::grid([threads as u32, 1, 1])
    }

    fn grid(grid: [u32; 3]) -> Self {
        Self { grid, meta: None }
    }
}

/// What [`generate`] returns: the kernel body and the launch that shapes it.
#[derive(Clone, Debug)]
pub struct Generated {
    /// The kernel body.
    pub body: Body,
    /// The launch that shapes it.
    pub launch: Launch,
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
}

/// Whether `ty` is, or is made of, a 64-bit float.
fn mentions_float64(ty: &Ty) -> bool {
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
        Ok(Self {
            lds_bytes,
            workgroup: body.workgroup_size,
            fragments,
            uses_float64,
            uses_shuffle,
        })
    }
}

/// The `(x, y)` workgroup grid that lays `total` workgroups out with X filling up to `max_x` and the
/// remainder spilling onto Y. The one fold every 2-D grid in the planner and in [`generate`] uses.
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

    /// The narrowest workgroup whose flat grid of `threads` clears `caps.max_grid[0]`. Past what the wide
    /// workgroup clears, the launch must fold ([`Fold`]).
    pub fn for_threads(threads: usize, caps: &DeviceCaps) -> Self {
        if threads.div_ceil(Self::NARROW_LANES) > caps.max_grid[0] as usize {
            Self::Wide
        } else {
            Self::Narrow
        }
    }

    /// Lanes per workgroup.
    pub fn lanes(self) -> usize {
        match self {
            Self::Narrow => Self::NARROW_LANES,
            Self::Wide => ELEMENTWISE_2D_WORKGROUP_SIZE,
        }
    }

    /// `body` with this workgroup width.
    fn shape(self, mut body: Body) -> Body {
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
    /// `numel` threads on the narrowest workgroup that clears `caps.max_grid[0]`, or folded onto a 2-D
    /// grid of wide workgroups when `two_d`.
    pub fn new(numel: usize, two_d: bool, caps: &DeviceCaps) -> Self {
        let workgroup = if two_d {
            Workgroup::Wide
        } else {
            Workgroup::for_threads(numel, caps)
        };
        Self {
            numel,
            two_d,
            width: workgroup.lanes(),
        }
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

    fn x_groups(self, caps: &DeviceCaps) -> Option<usize> {
        self.two_d.then(|| self.groups(caps).0)
    }

    fn launch(self, caps: &DeviceCaps) -> Launch {
        if self.two_d {
            let (x, y) = self.groups(caps);
            Launch::grid([(x * self.width) as u32, y as u32, 1])
        } else {
            Launch::flat(self.numel)
        }
    }

    /// `body` generated at this fold's workgroup width.
    fn shape(self, mut body: Body) -> Body {
        body.workgroup_size[0] = self.width as u32;
        body
    }

    /// A one-thread-per-output contraction `body` launched on this fold with `width`-lane workgroups on the 1-D
    /// and the 2-D grid alike: the contraction owns its whole launch, so nothing reshapes it. The planner folds
    /// onto 2-D before `numel / width` workgroups would pass the X grid cap.
    fn contraction(self, body: Body, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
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
    /// The combine stage of a split-KV attention ([`AttentionSchedule::SplitKv`]).
    AttentionCombine(AttentionCombineSpec),
    /// A streaming recurrence over the sequence axis (delta rule or SSD).
    Scan(ScanSpec),
    /// A pure index-mapping copy: transpose, slice, broadcast, reshape, gather, concat, update, scatter.
    Movement(MovementSpec),
    /// A packed-weight kernel that is not a contraction.
    Packed(PackedRequest),
    /// Rotary position embedding over the leading `rot` channels of the head dim.
    Rope(RopeSpec),
    /// Batched argtop-k index extraction.
    TopK(TopKSpec),
    /// The permutation that groups MoE rows by expert, and its inverse.
    ExpertGroup(ExpertGroupSpec),
    /// The per-query block selection of a sparse-attention indexer: a radix select over block scores.
    BlockTopK(BlockTopKSpec),
    /// The stable descending rank along the last axis of F32 scores: a bitonic sort of each row in workgroup memory.
    StableRank(StableRankSpec),
}

impl KernelRequest {
    /// What this request's kernel needs from the device beyond its body (see [`KernelRequirements`]).
    pub fn requirements(&self) -> KernelRequirements {
        // A fragment schedule runs matrix-fragment collectives over subgroups of `FRAGMENT_LANES` lanes
        // (POOT-1436, POOT-1437); every other generated request uses no subgroup collective.
        let contraction = match self {
            Self::Contraction(ContractionSpec::DenseTiled(spec)) => Some(spec.schedule),
            Self::Contraction(ContractionSpec::Packed(spec)) => Some(spec.schedule),
            Self::Contraction(ContractionSpec::Indexed(spec)) => Some(spec.schedule),
            _ => None,
        };
        let fragments = matches!(contraction, Some(Schedule::FragmentTiled { .. }))
            || match self {
                Self::Attention(spec) => spec.uses_fragments(),
                Self::AttentionRows(rows) => rows.spec.uses_fragments(),
                _ => false,
            };
        KernelRequirements {
            subgroup_lanes: fragments.then_some(crate::microtile::FRAGMENT_LANES as u32),
        }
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
            }) => {
                let launch = schedule_label(schedule);
                let epilogue = epilogue.as_ref().map_or_else(String::new, |epilogue| {
                    format!(":epilogue{}", epilogue.steps.len())
                });
                format!("contraction:dense_gemv:{weight}:{launch}:{k}x{n}{epilogue}")
            }
            Self::Contraction(ContractionSpec::Packed(packed)) => {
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
                    "contraction:packed:{:?}:{:?}:{}:{shape}{epilogue}",
                    packed.format,
                    packed.rows,
                    schedule_label(&packed.schedule)
                )
            }
            Self::Contraction(spec) => format!("contraction:{}", spec.form()),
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
                PointwiseForm::Float { fold } | PointwiseForm::ExactI32 { fold } => {
                    elementwise(fold.width)
                }
                PointwiseForm::ExactI32Packed { workgroup, .. } => elementwise(workgroup.lanes()),
            },
            Self::Row(RowSpec::ReduceLast { workgroup, .. }) => elementwise(workgroup.lanes()),
            Self::Movement(spec) => elementwise(spec.fold.width),
            Self::Rope(spec) => elementwise(spec.workgroup.lanes()),
            Self::TopK(spec) => elementwise(spec.workgroup.lanes()),
            Self::Row(RowSpec::Fused { .. })
            | Self::Contraction(_)
            | Self::Attention(_)
            | Self::AttentionRows(_)
            | Self::AttentionCombine(_)
            | Self::Scan(_)
            | Self::Packed(_)
            | Self::ExpertGroup(_)
            | Self::BlockTopK(_)
            | Self::StableRank(_) => LaunchOwnership::OwnsLaunch,
        }
    }

    /// How many side outputs the generated body writes, each a param between the reads (and metadata) and the
    /// last write (POOT-1456): a multi-output row kernel's [`RowKernel::side_outputs`], zero for every other request.
    pub fn side_writes(&self) -> usize {
        match self {
            Self::Row(RowSpec::Fused { kernel, .. }) => kernel.side_outputs.len(),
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
            Self::Movement(_) => "movement",
            Self::Packed(_) => "packed",
            Self::Rope(_) => "rope",
            Self::TopK(_) => "topk",
            Self::ExpertGroup(_) => "expert_group",
            Self::BlockTopK(_) => "block_top_k",
            Self::StableRank(_) => "stable_rank",
        }
    }
}

/// The schedule as a display label: a GEMV's width, columns, unroll, activation read and (above one) rows and depth, or
/// a tiled form's tiling.
fn schedule_label(schedule: &Schedule) -> String {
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
        } => format!(
            "fragment_tiled{}x{}x{}x{}r{}d{depth}",
            waves_m.get(),
            waves_n.get(),
            tile.rows,
            tile.cols,
            run.get()
        ),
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
            Self::F32ToE4m3 { out_shape, .. } => Storage::BYTE_LANES.units(out_shape),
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
    },
    /// A last-axis reduction over `cols`, one thread per output element.
    ReduceLast {
        /// The element type reduced.
        dt: Ty,
        /// The reduction operator.
        op: BinOp,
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
    /// `C += A @ B` over F32, one thread per output element: one run of `K` of a contraction cut along `K`, adding
    /// to the partial sums `C` holds (an AIE core's streamed tile program, [`crate::aie_contraction_schedule`]).
    Accumulate {
        /// The matmul's shapes: this run's operands and the whole output tile.
        shapes: MatmulShapes,
        /// How the launch folds past the device's x-grid cap.
        fold: Fold,
    },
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
            | Self::Indexed(_) => true,
            Self::AttnScoresVGemv { .. } | Self::Accumulate { .. } => false,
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
            Self::Indexed(_) => "indexed",
            Self::Accumulate { .. } => "accumulate",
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
pub struct RopeSpec {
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

/// The block-aligned grouping of MoE rows by expert (POOT-1451): `ids [M]` to the
/// [`poot_graph_ir::ExpertGrouping`] layout, one workgroup.
#[derive(Clone, Debug, Hash)]
pub struct ExpertGroupSpec {
    /// The expert count; ids in `0..experts` are valid.
    pub experts: usize,
    /// Positions per tile.
    pub block: usize,
}

fn leaf_shapes(leaves: &[ViewOperand]) -> Vec<&[usize]> {
    leaves.iter().map(|leaf| leaf.shape.as_slice()).collect()
}

fn leaf_layouts(leaves: &[ViewOperand]) -> Vec<Layout> {
    leaves.iter().map(|leaf| leaf.layout.clone()).collect()
}

fn unsupported(request: &'static str, reason: &'static str) -> KernelGenError {
    KernelGenError::Unsupported { request, reason }
}

fn with(body: Body, launch: Launch) -> Result<Generated, KernelGenError> {
    Ok(Generated { body, launch })
}

/// The bound every [`poot_kernel_ir::Ty::Usize`] value of `req`'s generated body stays under, as a function of the
/// longest element count bound to any of its params (POOT-1405), or `None` for a body that forms an index from a
/// value it reads out of a buffer, or whose index structure no generator here vouches for. The planner narrows a
/// dispatch's index math to 32 bits only under such a bound ([`poot_kernel_ir::IndexWidth::U32`]).
///
/// The decode Gemv over a dense weight or a block-format packed one (`PackedRows::Blocks`) forms every index from
/// its launch, its metadata (`K`, the outputs per block) and its buffers' lengths: an element of the activation,
/// the output or an epilogue leaf, a weight element (`per_word` of them in a dense weight's word) or a packed word's
/// bit (32 per word). Past `scale * n` it overshoots by at most a run that starts beyond `K` (`k0 + unroll` with
/// `k0` below `K + width * unroll`), the last workgroup's columns past the output (below `width`) and a 32-bit
/// window read past the last word's bit (64). A planar packed format (GPTQ act-order reads its group ids from a
/// buffer) and a row-selected (`PackedRows::Indexed`) contraction (it reads expert ids) make no claim.
pub fn index_bound(req: &KernelRequest) -> Option<poot_kernel_ir::IndexBound> {
    let gemv_slack = |width: u32, unroll: u32| {
        width
            .checked_mul(unroll)?
            .checked_add(unroll)?
            .checked_add(width)?
            .checked_add(64)
    };
    match req {
        KernelRequest::Contraction(ContractionSpec::DenseGemv {
            weight,
            schedule: Schedule::Gemv { width, unroll, .. },
            ..
        }) => Some(poot_kernel_ir::IndexBound {
            scale: crate::helpers::WeightLane::of("index_bound", *weight)
                .ok()?
                .per_word() as u32,
            slack: gemv_slack(*width, *unroll)?,
        }),
        KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format,
            rows: PackedRows::Blocks,
            schedule: Schedule::Gemv { width, unroll, .. },
            ..
        })) if matches!(
            format.descriptor().storage,
            poot_quant::format::Storage::Blocks(_)
        ) =>
        {
            Some(poot_kernel_ir::IndexBound {
                scale: 32,
                slack: gemv_slack(*width, *unroll)?,
            })
        }
        _ => None,
    }
}

/// Generate the kernel `req` names.
///
/// A pure function of its arguments. A request the target cannot state returns
/// [`KernelGenError::Unsupported`]; a request that violates a generator's own precondition returns that
/// generator's error. Neither panics.
///
/// `limits` caps the body (instructions and locals). A request whose size follows from its recipe (a
/// fused pointwise or row region, where one graph can ask for any number of steps) is refused from its
/// checked conservative size before a generator builds anything; every other body is measured once built
/// and refused rather than returned. Either way the refusal is [`KernelGenError::BodyLimit`].
pub fn generate(
    req: &KernelRequest,
    caps: &DeviceCaps,
    limits: &BodyLimits,
) -> Result<Generated, KernelGenError> {
    if let Some(size) = recipe_size(req) {
        BodyBudget::new(*limits).reserve(req.family(), BodyStage::Sizing, size)?;
    }
    let generated = build(req, caps)?;
    BodyBudget::new(*limits).reserve(
        req.family(),
        BodyStage::Finished,
        BodySize::of(&generated.body),
    )?;
    Ok(generated)
}

/// The checked size bound of a request whose body grows with its recipe, before it is generated.
fn recipe_size(req: &KernelRequest) -> Option<BodySize> {
    match req {
        KernelRequest::Pointwise(spec) => {
            let pack_lanes = match &spec.form {
                PointwiseForm::ExactI32Packed { pack, .. } => pack.len(),
                PointwiseForm::Float { .. } | PointwiseForm::ExactI32 { .. } => 0,
            };
            Some(pointwise_size(
                &spec.kernel,
                spec.out_shape.len(),
                pack_lanes,
            ))
        }
        KernelRequest::Row(RowSpec::Fused {
            row_shape,
            kernel,
            width,
            ..
        }) => Some(row_size(kernel, row_shape.len(), *width)),
        _ => None,
    }
}

fn build(req: &KernelRequest, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    match req {
        KernelRequest::Cast(spec, workgroup) => cast(spec, *workgroup),
        KernelRequest::Pointwise(spec) => pointwise(spec, caps),
        KernelRequest::Row(spec) => row(spec, caps),
        KernelRequest::Contraction(spec) => contraction(spec, caps),
        KernelRequest::Attention(spec) => attention(spec, 0..spec.workgroups(), caps),
        KernelRequest::AttentionRows(run) => attention(
            &run.spec,
            run.first..run.first.saturating_add(run.count),
            caps,
        ),
        KernelRequest::AttentionCombine(spec) => attention_combine(spec, caps),
        KernelRequest::Scan(spec) => scan(spec, caps),
        KernelRequest::BlockTopK(spec) => block_top_k(spec, caps),
        KernelRequest::StableRank(spec) => stable_rank(spec, caps),
        KernelRequest::Movement(spec) => movement(spec, caps),
        KernelRequest::Packed(spec) => {
            let body = packed_kernel(spec.name, spec.spec)?;
            Ok(Generated {
                body,
                launch: Launch {
                    grid: spec.grid,
                    meta: Some(spec.meta.clone()),
                },
            })
        }
        KernelRequest::Rope(spec) => {
            let body = rope_dt(
                ENTRY,
                spec.dt.clone(),
                &spec.x_shape,
                &spec.cos_shape,
                spec.rot,
            )?;
            with(spec.workgroup.shape(body), Launch::flat(spec.numel))
        }
        KernelRequest::TopK(spec) => with(
            spec.workgroup.shape(arg_top_k_dt(ENTRY, spec.e, spec.k)),
            Launch::flat(spec.numel),
        ),
        KernelRequest::ExpertGroup(spec) => with(
            expert_group(ENTRY, spec.experts, spec.block),
            Launch::flat(expert_group_lanes()),
        ),
    }
}

fn cast(spec: &CastSpec, workgroup: Workgroup) -> Result<Generated, KernelGenError> {
    let body = match spec {
        CastSpec::F32ToBf16 { .. } => cast_f32_to_bf16(ENTRY),
        CastSpec::F32ToF16 { .. } => cast_f32_to_f16(ENTRY),
        CastSpec::F16ToF32 { .. } => cast_f16_to_f32(ENTRY),
        CastSpec::Bf16ToF32 { .. } => cast_bf16_to_f32(ENTRY),
        CastSpec::I32ToF32 { .. } => cast_i32_to_f32(ENTRY),
        CastSpec::F32ToE4m3 { row_len, .. } => f32_to_e4m3fn_packed(ENTRY, *row_len)?,
        CastSpec::E4m3ToF32 { row_len, .. } => e4m3fn_packed_to_f32(ENTRY, *row_len)?,
    };
    with(workgroup.shape(body), Launch::flat(spec.threads()))
}

fn pointwise(spec: &PointwiseSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    let shapes = leaf_shapes(&spec.leaves);
    let layouts = leaf_layouts(&spec.leaves);
    match &spec.form {
        PointwiseForm::Float { fold } => with(
            fold.shape(fused_views(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                fold.x_groups(caps),
                caps.rounding_conversions,
            )?),
            fold.launch(caps),
        ),
        PointwiseForm::ExactI32 { fold } => with(
            fold.shape(fused_i32_views_grid(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                fold.x_groups(caps),
            )?),
            fold.launch(caps),
        ),
        PointwiseForm::ExactI32Packed { pack, workgroup } => {
            let body = fused_i32_views_grid_pack(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                None,
                pack,
            )?;
            let threads = packed_threads(spec.numel, pack.len());
            with(workgroup.shape(body), Launch::flat(threads))
        }
    }
}

/// The threads of an exact-I32 region over `numel` outputs whose row-folded pack builds each word from `lanes`
/// outputs: one per packed word, not one per output element. An unpacked region (`lanes == 0`) launches one
/// per element.
pub fn packed_threads(numel: usize, lanes: usize) -> usize {
    numel.checked_div(lanes).map_or(numel, |words| words.max(1))
}

fn row(spec: &RowSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    match spec {
        RowSpec::Fused {
            row_shape,
            numel,
            leaves,
            kernel,
            width,
        } => {
            // One workgroup of `width` lanes per row, the rows folded onto a 2-D grid past the X cap.
            let rows = (numel / kernel.n_cols.max(1)).max(1);
            let (x, y) = fold_groups(rows, caps.max_grid[0]);
            let body = fused_row_parallel_views(
                ENTRY,
                row_shape,
                &leaf_shapes(leaves),
                &leaf_layouts(leaves),
                kernel,
                *width,
                x,
                caps.rounding_conversions,
            )?;
            with(body, Launch::grid([(x * width) as u32, y as u32, 1]))
        }
        RowSpec::ReduceLast {
            dt,
            op,
            cols,
            init_bits,
            numel,
            workgroup,
        } => with(
            workgroup.shape(reduce_last_dt(
                ENTRY,
                dt.clone(),
                *op,
                *cols,
                f32::from_bits(*init_bits),
            )),
            Launch::flat(*numel),
        ),
    }
}

fn contraction(spec: &ContractionSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    match spec {
        ContractionSpec::Serial {
            dt,
            epilogue,
            shapes,
            fold,
        } => {
            let body = match epilogue {
                Some(epilogue) => matmul_batched_epilogue_dt_grid(
                    ENTRY,
                    dt.clone(),
                    &shapes.out_shape,
                    &shapes.a_shape,
                    &shapes.b_shape,
                    epilogue,
                    fold.x_groups(caps),
                    caps.rounding_conversions,
                )?,
                None => matmul_batched_dt_grid(
                    ENTRY,
                    dt.clone(),
                    &shapes.out_shape,
                    &shapes.a_shape,
                    &shapes.b_shape,
                    fold.x_groups(caps),
                    caps.rounding_conversions,
                ),
            };
            fold.contraction(body, caps)
        }
        ContractionSpec::Accumulate { shapes, fold } => fold.contraction(
            matmul_batched_accumulate_grid(
                ENTRY,
                &shapes.out_shape,
                &shapes.a_shape,
                &shapes.b_shape,
                fold.x_groups(caps),
            ),
            caps,
        ),
        ContractionSpec::DenseGemv {
            weight,
            schedule,
            k,
            n,
            epilogue,
        } => {
            schedule.require_gemv_registers(
                StagedWeight::Dense {
                    bits: crate::dense_value_bits(*weight),
                },
                caps,
                ENTRY,
            )?;
            let body = dense_contraction(
                ENTRY,
                *weight,
                *schedule,
                *k,
                epilogue.as_ref(),
                caps.rounding_conversions,
            )?;
            let threads = schedule.grid_threads(1, 1, *n);
            with(
                body,
                Launch {
                    grid: [threads as u32, 1, 1],
                    meta: Some(vec![*k as u32, *n as u32]),
                },
            )
        }
        ContractionSpec::Packed(PackedContraction {
            format,
            rows,
            schedule,
            epilogue,
            grid,
            meta,
            precision,
        }) => {
            schedule.require_gemv_registers(
                StagedWeight::Packed(*format),
                caps,
                "packed_contraction",
            )?;
            let body = packed_contraction(
                "packed_contraction",
                *format,
                *schedule,
                meta,
                epilogue.as_ref(),
                *rows,
                *precision,
                caps.rounding_conversions,
            )?;
            with(
                body,
                Launch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
        ContractionSpec::AttnScoresVGemv {
            cap,
            d,
            width,
            numel,
        } => {
            let (x, y) = fold_groups(*numel, caps.max_grid[0]);
            with(
                attn_scores_v_gemv_lds(ENTRY, *cap, *d, *width, x),
                Launch::grid([(x * width) as u32, y as u32, 1]),
            )
        }
        ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule,
            epilogue,
            grid,
            meta,
            precision,
            activation_stored,
        }) => {
            let extents = TiledExtents::of_meta("dense_tiled_contraction", meta)?;
            with(
                dense_tiled_contraction(
                    "dense_tiled",
                    *weight,
                    *schedule,
                    extents,
                    epilogue.as_ref(),
                    TiledRead {
                        precision: *precision,
                        activation_stored: *activation_stored,
                        conversions: caps.rounding_conversions,
                    },
                )?,
                Launch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
        ContractionSpec::Indexed(IndexedContraction {
            schedule,
            layout,
            weight,
            epilogue,
            grid,
            meta,
            precision,
        }) => {
            schedule.require_gemv_registers(
                StagedWeight::Dense {
                    bits: crate::dense_value_bits(*weight),
                },
                caps,
                ENTRY,
            )?;
            with(
                indexed_contraction(
                    ENTRY,
                    *schedule,
                    *layout,
                    *weight,
                    meta,
                    epilogue.as_ref(),
                    *precision,
                    caps.rounding_conversions,
                )?,
                Launch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
    }
}

/// The 2-D workgroup fold of `workgroups` onto `caps`' grid, refused when the Y extent it needs is past
/// the device's Y cap (a launch the device cannot make is not a launch).
fn fold_within_grid(
    generator: &'static str,
    workgroups: usize,
    caps: &DeviceCaps,
) -> Result<(usize, usize), KernelGenError> {
    let (x, y) = fold_groups(workgroups, caps.max_grid[0]);
    if y > caps.max_grid[1] as usize {
        return Err(KernelGenError::ExceedsBound {
            generator,
            what: "workgroup rows".to_string(),
            value: y,
            bound: caps.max_grid[1] as usize,
        });
    }
    Ok((x, y))
}

fn attention(
    spec: &AttentionSpec,
    rows: std::ops::Range<usize>,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let lanes = spec.schedule.lanes();
    // One workgroup of `lanes` threads per (batch, head, row[, split]) of the run, folded onto a 2-D grid past
    // the X cap.
    let (x, y) = fold_within_grid("attention_body", rows.len(), caps)?;
    with(
        attention_body(ENTRY, spec, rows, x, caps.rounding_conversions)?,
        Launch::grid([(x * lanes) as u32, y as u32, 1]),
    )
}

fn attention_combine(
    spec: &AttentionCombineSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_within_grid("attention_combine_body", spec.rows, caps)?;
    with(
        attention_combine_body(ENTRY, spec, x)?,
        Launch::grid([(x * spec.lanes) as u32, y as u32, 1]),
    )
}

fn scan(spec: &ScanSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.workgroups(), caps.max_grid[0]);
    with(
        scan_body(ENTRY, spec, x)?,
        Launch::grid([(x * spec.cols) as u32, y as u32, 1]),
    )
}

fn block_top_k(spec: &BlockTopKSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.queries, caps.max_grid[0]);
    let lanes = crate::block_top_k::LANES;
    with(
        block_top_k_body(ENTRY, spec, x)?,
        Launch::grid([(x * lanes) as u32, y as u32, 1]),
    )
}

fn stable_rank(spec: &StableRankSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.rows, caps.max_grid[0]);
    with(
        stable_rank_body(ENTRY, spec, x)?,
        Launch::grid([(x * spec.lanes()) as u32, y as u32, 1]),
    )
}

fn movement(spec: &MovementSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    with(
        spec.fold
            .shape(movement_body(ENTRY, spec, spec.fold.x_groups(caps))?),
        spec.fold.launch(caps),
    )
}

/// How far an AIE op's F32 result may be from the exact (infinitely precise) result, for finite operands
/// whose result is a finite normal number (overflow, underflow and subnormal results are not promised).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrorBound {
    /// The IEEE-754 round-to-nearest-even result, bit for bit.
    Exact,
    /// At most `n * f32::EPSILON * max(|a|, |b|)`. The AIE2p adder does not round to nearest even: its
    /// result is faithful (within one unit in the last place of the result, which is up to two units of the
    /// larger operand), and a cancellation that leaves a small result is exact (Sterbenz). The error is
    /// therefore a bound on the operands, not on the result.
    OperandUlps(u32),
    /// At most `n * f32::EPSILON * sum(|term|)` over the terms a running sum adds. Each addition is faithful
    /// to within two units of its larger operand, and no partial sum or term exceeds the sum of the
    /// magnitudes, so `n` additions err by at most `2 * n` such units; the error is a bound on the
    /// magnitudes, not on the result, because a sum that cancels has no relative bound.
    TermsUlps(u32),
    /// `|got - exact| <= abs + rel * |exact|`.
    Result {
        /// The absolute part of the bound.
        abs: f32,
        /// The relative part of the bound.
        rel: f32,
    },
}

/// The numerical contract of one AIE pointwise op: what its F32 result is promised to be. The AIE2p core has
/// no hardware transcendental unit, so an op is either one the core executes (and rounds in its own way) or
/// a software sequence, and the sequence's accuracy is part of the kernel's identity, not an accident of its
/// lowering. Tier 2 compares a run against the exact result within `bound`, over the inputs in `domain`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalContract {
    /// The contract's name, stated in the kernel's identity.
    pub id: &'static str,
    /// The error the result may have.
    pub bound: ErrorBound,
    /// The inclusive range of the (first) operand the bound is promised over; the core's software sequences
    /// clamp or lose accuracy outside it. Arithmetic is promised over every finite operand.
    pub domain: (f32, f32),
}

/// A contract is part of a kernel's identity, so its `f32` fields hash by bit pattern.
impl std::hash::Hash for ErrorBound {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Exact => {}
            Self::OperandUlps(n) | Self::TermsUlps(n) => n.hash(state),
            Self::Result { abs, rel } => {
                abs.to_bits().hash(state);
                rel.to_bits().hash(state);
            }
        }
    }
}

impl std::hash::Hash for NumericalContract {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.bound.hash(state);
        self.domain.0.to_bits().hash(state);
        self.domain.1.to_bits().hash(state);
    }
}

/// A pointwise op an AIE core runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AieOp {
    /// `a <op> b` over F32.
    Binary(BinOp),
    /// `<op>(x)` over F32: a unary [`FusedScalarOp`] (`Unary`, `Math`, `Recip`, `Tanh` or `Erf`).
    Unary(FusedScalarOp),
}

/// The relative error of the core's software square root over positive normal numbers
/// (`poot-codegen`'s `emit_sqrt_software`: a bit-halving estimate and four Newton steps), measured on an
/// XDNA2 core with margin over the worst error seen.
pub(crate) const SQRT_REL: f32 = 4e-7;

impl AieOp {
    /// The numerical contract the op runs under, or `None` when no lowering is proved for it. An op without a
    /// contract is a typed refusal: it never silently runs under another op's. Each contract was measured on
    /// an XDNA2 core against the exact result (`poot-npu/tests/aie_pointwise.rs`), and the bound has margin
    /// over the worst error seen; an op the real Peano toolchain cannot compile (`sqrt`, `round`, `max`: it
    /// aborts) has none.
    pub fn contract(self) -> Option<NumericalContract> {
        const FINITE: (f32, f32) = (f32::MIN, f32::MAX);
        let exact = |id| NumericalContract {
            id,
            bound: ErrorBound::Exact,
            domain: FINITE,
        };
        let software = |id, domain| NumericalContract {
            id,
            bound: ErrorBound::Result {
                abs: 2e-6,
                rel: 1e-5,
            },
            domain,
        };
        Some(match self {
            AieOp::Binary(BinOp::Add | BinOp::Sub) => NumericalContract {
                id: "f32-add-sub-aie2p-v1",
                bound: ErrorBound::OperandUlps(2),
                domain: FINITE,
            },
            AieOp::Binary(BinOp::Mul) => exact("f32-mul-rne-v1"),
            AieOp::Binary(BinOp::Div) => exact("f32-div-rne-v1"),
            AieOp::Binary(BinOp::Ge) => exact("f32-ge-v1"),
            // A compare and select (the core aborts Peano's `llvm.maxnum`), so the result is one of the
            // operands, exactly. NaN operands are outside the contract.
            AieOp::Binary(BinOp::Max) => exact("f32-max-select-v1"),
            AieOp::Unary(FusedScalarOp::Unary(UnOp::Neg)) => exact("f32-neg-v1"),
            AieOp::Unary(FusedScalarOp::Recip) => exact("f32-recip-rne-v1"),
            // The software sequences (`poot-codegen`'s AIE core lowering): exp clamps its argument to
            // [-88, 88], log is the atanh series, tanh and erf are the devices' shared closed forms.
            AieOp::Unary(FusedScalarOp::Math(MathOp::Exp)) => {
                software("f32-exp-software-v1", (-87.0, 88.0))
            }
            AieOp::Unary(FusedScalarOp::Math(MathOp::Log)) => {
                software("f32-log-software-v1", (f32::MIN_POSITIVE, f32::MAX))
            }
            AieOp::Unary(FusedScalarOp::Math(MathOp::Sqrt)) => NumericalContract {
                id: "f32-sqrt-software-v1",
                bound: ErrorBound::Result {
                    abs: 0.0,
                    rel: SQRT_REL,
                },
                domain: (f32::MIN_POSITIVE, f32::MAX),
            },
            AieOp::Unary(FusedScalarOp::Tanh) => software("f32-tanh-software-v1", FINITE),
            AieOp::Unary(FusedScalarOp::Erf) => software("f32-erf-software-v1", FINITE),
            AieOp::Binary(_) | AieOp::Unary(_) => return None,
        })
    }
}

/// The entry symbol of a serialized body (the AIE core object's C symbol).
const AIE_ENTRY: &str = "poot_aie_kernel";

/// The AIE schedule of an ordinary request (POOT-1161, POOT-1174): the request the GPU planner builds,
/// generated by the ordinary generator with one-thread workgroups, then its thread grid serialized into loops
/// ([`poot_kernel_ir::serialize::serialize_grid`]) because an AIE core runs one scalar thread. No second
/// generator exists; a request family gains an AIE schedule when its ordinary body has no thread cooperation
/// (a family whose only schedule cooperates, such as a tree reduction over workgroup memory, has a
/// one-lane form of the same generator instead) and its ops have a [`NumericalContract`]. The iteration
/// count and the proved access ranges come back in [`SerializedGenerated`].
///
/// Four families have an AIE schedule: a dense equal-shape F32 one-step pointwise unary or binary op, a last-axis
/// row reduction or fused row kernel (a norm) over dense F32, a gather of F32 or I32 elements, and a dense rank-2
/// F32 matmul (one tile of a contraction, [`crate::aie_contraction_schedule`]). Any other
/// request is a typed [`KernelGenError::Unsupported`] (no emulated grid, no host fallback).
pub fn serialized_schedule(
    req: &KernelRequest,
    limits: &BodyLimits,
) -> Result<SerializedGenerated, KernelGenError> {
    const GENERATOR: &str = "serialized_schedule";
    let scheduled = match req {
        KernelRequest::Pointwise(spec) => serialized_pointwise(spec)?,
        KernelRequest::Row(spec) => serialized_row(spec)?,
        KernelRequest::Movement(spec) => serialized_movement(spec)?,
        KernelRequest::Contraction(spec) => serialized_contraction(spec)?,
        _ => {
            return Err(unsupported(
                req.family(),
                "no AIE schedule for this request family",
            ));
        }
    };
    let Scheduled {
        generated,
        contract,
        accesses,
    } = scheduled;
    let threads = generated.launch.grid;
    let mut body = generated.body;
    // Serialization turns every thread into a loop iteration, so the workgroup has one thread. The body is
    // the AIE core object's C symbol.
    body.name = AIE_ENTRY.to_string();
    body.workgroup_size = [1, 1, 1];
    let body =
        serialize_grid(&body, Grid { threads }).map_err(|source| KernelGenError::Serialize {
            generator: GENERATOR,
            source,
        })?;
    BodyBudget::new(*limits).reserve(GENERATOR, BodyStage::Finished, BodySize::of(&body))?;
    Ok(SerializedGenerated {
        body,
        contract,
        accesses: accesses.into(),
    })
}

/// A family's ordinary body with the launch it was generated for, the contract its ops run under and what
/// it reads and writes of each parameter.
struct Scheduled {
    generated: Generated,
    contract: NumericalContract,
    accesses: Vec<SerializedAccess>,
}

fn read_f32(accessed: u64) -> SerializedAccess {
    SerializedAccess {
        element: ElementKind::F32,
        writes: false,
        accessed,
    }
}

/// A dense, equal-shape F32 pointwise region of one unary or binary step with a contract.
fn serialized_pointwise(spec: &PointwiseSpec) -> Result<Scheduled, KernelGenError> {
    const GENERATOR: &str = "serialized_schedule";
    let only_f32_ops = || {
        unsupported(
            GENERATOR,
            "only F32 elementwise unary and binary ops have an AIE schedule",
        )
    };
    let (PointwiseForm::Float { fold }, [step]) = (&spec.form, spec.kernel.steps.as_slice()) else {
        return Err(only_f32_ops());
    };
    let reads_leaves_in_order = step.inputs.iter().enumerate().all(
        |(position, input)| matches!(input, FusedInput::Leaf(leaf) if leaf.index() == position),
    );
    if !reads_leaves_in_order
        || spec.kernel.leaf_tys.iter().any(|&leaf| leaf != LeafTy::F32)
        || spec.kernel.leaf_tys.len() != step.inputs.len()
        || !matches!(spec.kernel.output, FusedInput::Step(step) if step.index() == 0)
    {
        return Err(only_f32_ops());
    }
    let op = match (step.op, step.inputs.len()) {
        (FusedScalarOp::Binary(op), 2) => AieOp::Binary(op),
        (
            op @ (FusedScalarOp::Unary(_)
            | FusedScalarOp::Math(_)
            | FusedScalarOp::Recip
            | FusedScalarOp::Tanh
            | FusedScalarOp::Erf),
            1,
        ) => AieOp::Unary(op),
        _ => return Err(only_f32_ops()),
    };
    let contract = op.contract().ok_or_else(|| {
        unsupported(
            GENERATOR,
            "the AIE core has no proved lowering and numerical contract for this op",
        )
    })?;
    for operand in &spec.leaves {
        if operand.shape != spec.out_shape {
            return Err(unsupported(
                GENERATOR,
                "an operand is broadcast against the output; the AIE shape ABI binds dense equal-shape buffers",
            ));
        }
        if operand.layout != Layout::contiguous(&operand.shape) {
            return Err(unsupported(
                GENERATOR,
                "an operand is a strided view; the AIE shape ABI binds dense row-major buffers",
            ));
        }
    }
    if fold.two_d {
        return Err(unsupported(
            GENERATOR,
            "a 2-D folded launch has no AIE schedule; the core loops the whole tensor",
        ));
    }
    // One core, no grid cap: the planner never folds a kernel it serializes.
    let generated = with(
        fused_views(
            ENTRY,
            &spec.out_shape,
            &leaf_shapes(&spec.leaves),
            &leaf_layouts(&spec.leaves),
            &spec.kernel,
            None,
            // An AIE core rounds in integer arithmetic, the form every target keeps.
            RoundingConversions::NONE,
        )?,
        Launch::flat(fold.numel),
    )?;
    let iterations = generated
        .launch
        .grid
        .iter()
        .map(|&n| u64::from(n))
        .product::<u64>();
    if iterations != fold.numel as u64 {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "output element count against the launch's u32 thread extent".into(),
            value: fold.numel,
            bound: u32::MAX as usize,
        });
    }
    let accesses = std::iter::repeat_n(read_f32(iterations), step.inputs.len())
        .chain([SerializedAccess {
            writes: true,
            ..read_f32(iterations)
        }])
        .collect();
    Ok(Scheduled {
        generated,
        contract,
        accesses,
    })
}

/// A last-axis reduction or a fused row kernel over dense F32, one row per loop iteration.
fn serialized_row(spec: &RowSpec) -> Result<Scheduled, KernelGenError> {
    const GENERATOR: &str = "serialized_schedule";
    match spec {
        RowSpec::ReduceLast {
            dt: Ty::F32,
            op,
            cols,
            init_bits,
            numel,
            workgroup: _,
        } => {
            let contract = match op {
                // A running sum: `cols` additions in order (the first against the zero accumulator), each
                // faithful to within two units of the larger operand, and no operand exceeds the sum of
                // the magnitudes.
                BinOp::Add => NumericalContract {
                    id: "f32-row-sum-sequential-v1",
                    bound: ErrorBound::TermsUlps(2 * u32::try_from(*cols).unwrap_or(u32::MAX)),
                    domain: (f32::MIN, f32::MAX),
                },
                // A selection of one of the row's own elements.
                BinOp::Max => NumericalContract {
                    id: "f32-row-max-v1",
                    bound: ErrorBound::Exact,
                    domain: (f32::MIN, f32::MAX),
                },
                _ => {
                    return Err(unsupported(
                        GENERATOR,
                        "only a sum or a max reduction has an AIE schedule",
                    ));
                }
            };
            let body = reduce_last_dt(ENTRY, Ty::F32, *op, *cols, f32::from_bits(*init_bits));
            let rows = *numel as u64;
            Ok(Scheduled {
                generated: Generated {
                    body,
                    launch: Launch::flat(*numel),
                },
                contract,
                accesses: vec![
                    read_f32(rows * *cols as u64),
                    SerializedAccess {
                        writes: true,
                        ..read_f32(rows)
                    },
                ],
            })
        }
        RowSpec::Fused {
            row_shape,
            numel,
            leaves,
            kernel,
            width,
        } => {
            if *width != 1 {
                return Err(unsupported(
                    GENERATOR,
                    "a row kernel of several lanes cooperates through workgroup memory; the AIE schedule is the one-lane form",
                ));
            }
            if kernel
                .leaf_storage
                .iter()
                .any(|storage| *storage != BufferStorage::f32())
            {
                return Err(unsupported(
                    GENERATOR,
                    "a row kernel leaf is not dense F32; the AIE shape ABI binds F32 or I32 words",
                ));
            }
            if leaves
                .iter()
                .any(|leaf| leaf.layout != Layout::contiguous(&leaf.shape))
            {
                return Err(unsupported(
                    GENERATOR,
                    "a row kernel leaf is a strided view; the AIE shape ABI binds dense row-major buffers",
                ));
            }
            let contract = row_contract(kernel).map_err(|reason| unsupported(GENERATOR, reason))?;
            if !kernel.side_outputs.is_empty() || kernel.writes_per_row_scalar(kernel.output) {
                return Err(unsupported(
                    GENERATOR,
                    "a row kernel writing side outputs or a per-row scalar; the AIE shape ABI binds one row-width output",
                ));
            }
            let rows = (numel / kernel.n_cols.max(1)).max(1);
            let threads = u32::try_from(rows).map_err(|_| KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "row count against the launch's u32 thread extent".into(),
                value: rows,
                bound: u32::MAX as usize,
            })?;
            let body = fused_row_parallel_views(
                ENTRY,
                row_shape,
                &leaf_shapes(leaves),
                &leaf_layouts(leaves),
                kernel,
                1,
                rows,
                // An AIE core rounds in integer arithmetic, the form every target keeps.
                RoundingConversions::NONE,
            )?;
            let accesses = leaves
                .iter()
                .map(|leaf| read_f32(product(&leaf.shape)))
                .chain([SerializedAccess {
                    writes: true,
                    ..read_f32(product(row_shape))
                }])
                .collect();
            Ok(Scheduled {
                generated: Generated {
                    body,
                    launch: Launch::grid([threads, 1, 1]),
                },
                contract,
                accesses,
            })
        }
        RowSpec::ReduceLast { .. } => Err(unsupported(
            GENERATOR,
            "only an F32 last-axis reduction has an AIE schedule",
        )),
    }
}

/// One tile of a dense rank-2 F32 contraction: `C = A @ B`, or `C += A @ B` for a later run along `K`
/// ([`ContractionSpec::Accumulate`]). One thread per output element, serial along `K`.
fn serialized_contraction(spec: &ContractionSpec) -> Result<Scheduled, KernelGenError> {
    const GENERATOR: &str = "serialized_schedule";
    let (shapes, fold, carried) = match spec {
        ContractionSpec::Serial {
            dt: Ty::F32,
            epilogue: None,
            shapes,
            fold,
        } => (shapes, fold, false),
        ContractionSpec::Accumulate { shapes, fold } => (shapes, fold, true),
        _ => {
            return Err(unsupported(
                GENERATOR,
                "only a plain F32 serial matmul has an AIE schedule among the contractions",
            ));
        }
    };
    let (&[m, n], &[am, k], &[bk, bn]) = (
        shapes.out_shape.as_slice(),
        shapes.a_shape.as_slice(),
        shapes.b_shape.as_slice(),
    ) else {
        return Err(unsupported(
            GENERATOR,
            "an AIE contraction is [M, K] x [K, N]: batch dimensions have no tile schedule",
        ));
    };
    if am != m || bk != k || bn != n {
        return Err(unsupported(
            GENERATOR,
            "the contraction's shapes are not [M, K] x [K, N] -> [M, N]",
        ));
    }
    if fold.two_d || m.checked_mul(n) != Some(fold.numel) {
        return Err(unsupported(
            GENERATOR,
            "an AIE contraction loops its M x N output as one flat launch",
        ));
    }
    let name = ENTRY;
    let body = if carried {
        matmul_batched_accumulate_grid(
            name,
            &shapes.out_shape,
            &shapes.a_shape,
            &shapes.b_shape,
            None,
        )
    } else {
        matmul_batched_dt_grid(
            name,
            Ty::F32,
            &shapes.out_shape,
            &shapes.a_shape,
            &shapes.b_shape,
            None,
            RoundingConversions::NONE,
        )
    };
    let threads = u32::try_from(fold.numel).map_err(|_| KernelGenError::ExceedsBound {
        generator: GENERATOR,
        what: "output element count against the launch's u32 thread extent".into(),
        value: fold.numel,
        bound: u32::MAX as usize,
    })?;
    Ok(Scheduled {
        generated: Generated {
            body,
            launch: Launch::grid([threads, 1, 1]),
        },
        contract: crate::contraction_contract(k),
        accesses: vec![
            read_f32(m as u64 * k as u64),
            read_f32(k as u64 * n as u64),
            SerializedAccess {
                writes: true,
                ..read_f32(fold.numel as u64)
            },
        ],
    })
}

/// A gather of F32 or I32 elements: a bit copy through an I32 index buffer.
fn serialized_movement(spec: &MovementSpec) -> Result<Scheduled, KernelGenError> {
    const GENERATOR: &str = "serialized_schedule";
    let MovementOp::Gather {
        in_shape,
        index_numel,
        ..
    } = &spec.op
    else {
        return Err(unsupported(
            GENERATOR,
            "only a gather has an AIE schedule among the data movements",
        ));
    };
    let element = match &spec.storage {
        Storage::Elements { carrier: Ty::F32 } => ElementKind::F32,
        Storage::Elements { carrier: Ty::I32 } => ElementKind::I32,
        _ => {
            return Err(unsupported(
                GENERATOR,
                "only a gather of F32 or I32 elements has an AIE schedule",
            ));
        }
    };
    if spec.fold.two_d {
        return Err(unsupported(
            GENERATOR,
            "a 2-D folded launch has no AIE schedule; the core loops the whole tensor",
        ));
    }
    let body = movement_body(ENTRY, spec, None)?;
    let access = |element, writes, accessed| SerializedAccess {
        element,
        writes,
        accessed,
    };
    Ok(Scheduled {
        generated: Generated {
            body,
            launch: Launch::flat(spec.fold.numel),
        },
        // A gather copies bits, so the result is the source element whatever its value. The index is
        // promised in range; as on the GPU kernel, an index outside the axis is not checked.
        contract: NumericalContract {
            id: "gather-copy-v1",
            bound: ErrorBound::Exact,
            domain: (f32::MIN, f32::MAX),
        },
        accesses: vec![
            access(element, false, product(in_shape)),
            access(ElementKind::I32, false, *index_numel as u64),
            access(element, true, product(&spec.out_shape)),
        ],
    })
}

/// A serialized kernel: its body, the numerical contract its op runs under, and what the body reads or writes of each parameter (binding order). The access counts are
/// what the artifact's shape ABI is checked against, so a body cannot be linked against a shape it would
/// read past. The dimensions are the graph's own, so the planner pairs them with the accesses
/// ([`SerializedAccess::over`]).
#[derive(Clone, Debug)]
pub struct SerializedGenerated {
    /// The kernel body.
    pub body: Body,
    /// The numerical contract the op runs under.
    pub contract: NumericalContract,
    /// One entry per body parameter, in binding order.
    pub accesses: Box<[SerializedAccess]>,
}

/// What a serialized body does to one parameter: its element kind, whether the loop writes it, and how many
/// leading elements the loop touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SerializedAccess {
    /// The element kind of the buffer.
    pub element: ElementKind,
    /// Whether the loop writes the buffer.
    pub writes: bool,
    /// Leading elements the loop reads or writes.
    pub accessed: u64,
}

impl SerializedAccess {
    /// This access over a buffer of logical `dims`.
    pub fn over(self, dims: Vec<u64>) -> SerializedBinding {
        SerializedBinding {
            dims,
            element: self.element,
            writes: self.writes,
            accessed: self.accessed,
        }
    }
}

/// One buffer of a serialized kernel: its logical dimensions, element kind, whether the loop writes it, and
/// how many leading elements the loop touches.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SerializedBinding {
    /// Logical dimensions of the buffer.
    pub dims: Vec<u64>,
    /// The element kind of the buffer.
    pub element: ElementKind,
    /// Whether the loop writes the buffer.
    pub writes: bool,
    /// Leading elements the loop reads or writes.
    pub accessed: u64,
}

#[cfg(test)]
mod tests {
    use crate::fused::{LeafId, RowValue, StepId};
    use crate::{EpilogueInput, EpilogueLeaf, EpilogueStep, FusedScalarOp};
    use std::num::NonZeroUsize;

    use super::*;
    use crate::error::BodyResource;

    /// Limits no fixture here comes near, so the rows below test what they name and not the cap.
    fn roomy() -> BodyLimits {
        BodyLimits {
            max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
            max_locals: NonZeroUsize::new(1 << 16).unwrap(),
        }
    }

    /// Card 727: a request's display label is built from typed names, never from its `Debug`
    /// text. The dense Gemv names its storage, layout, launch and `K x N`; another contraction its form; any
    /// other request its family. Mutation: label every contraction but the dense Gemv `"contraction"`; the
    /// serial row goes red (`left: "contraction"`, `right: "contraction:serial"`).
    #[test]
    fn display_labels_name_the_family_form_and_dense_gemv_shape() {
        let fold = Fold {
            numel: 6,
            two_d: false,
            width: 256,
        };
        let cases = [
            (
                KernelRequest::Contraction(ContractionSpec::DenseGemv {
                    weight: BufferStorage::bf16_packed(),
                    schedule: Schedule::Gemv {
                        width: 256,
                        cols: 4,
                        unroll: 4,
                        activation: crate::GemvActivation::Scalar,
                        rows: crate::GemvRows::ONE,
                        depth: crate::LoadDepth::ONE,
                    },
                    k: 896,
                    n: 4864,
                    epilogue: None,
                }),
                format!(
                    "contraction:dense_gemv:{}:w256c4u4:896x4864",
                    BufferStorage::bf16_packed()
                ),
            ),
            (
                KernelRequest::Contraction(ContractionSpec::Serial {
                    dt: Ty::F32,
                    epilogue: None,
                    shapes: MatmulShapes {
                        out_shape: vec![2, 3],
                        a_shape: vec![2, 4],
                        b_shape: vec![4, 3],
                    },
                    fold,
                }),
                "contraction:serial".to_string(),
            ),
            (
                KernelRequest::Contraction(ContractionSpec::AttnScoresVGemv {
                    cap: 8,
                    d: 4,
                    width: 128,
                    numel: 4,
                }),
                "contraction:attn_scores_v_gemv".to_string(),
            ),
            (
                KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                    format: poot_quant::format::WeightFormat::Q5_K,
                    rows: PackedRows::Blocks,
                    schedule: Schedule::Gemv {
                        width: 128,
                        cols: 2,
                        unroll: 1,
                        activation: crate::GemvActivation::Scalar,
                        rows: crate::GemvRows::ONE,
                        depth: crate::LoadDepth::ONE,
                    },
                    epilogue: None,
                    grid: [64, 1, 1],
                    meta: vec![5120, 17408],
                    precision: poot_graph_ir::OperandPrecision::Exact,
                })),
                "contraction:packed:Q5_K:Blocks:w128c2u1:5120x17408".to_string(),
            ),
            (
                KernelRequest::Cast(CastSpec::F32ToBf16 { numel: 4 }, Workgroup::Narrow),
                "cast".to_string(),
            ),
            (
                dense_unary(FusedScalarOp::Unary(UnOp::Neg), 4),
                "pointwise".to_string(),
            ),
            (
                KernelRequest::TopK(TopKSpec {
                    e: 8,
                    k: 2,
                    numel: 2,
                    workgroup: Workgroup::Narrow,
                }),
                "topk".to_string(),
            ),
            (
                KernelRequest::ExpertGroup(ExpertGroupSpec {
                    experts: 8,
                    block: 16,
                }),
                "expert_group".to_string(),
            ),
        ];
        for (request, want) in cases {
            assert_eq!(request.display_label(), want, "{request:?}");
        }
    }

    /// Card 636 SC-002 (dkernel B1): the decode `scores @ V` GEMV launches one workgroup of `width` lanes
    /// per OUTPUT ELEMENT, and the output holds `batch * n` elements, so the request carries `numel =
    /// n * batch` and the grid is derived from it, not from `n` alone. Mutation: derive the grid from
    /// `d` (the per-row width) instead of `numel`; a batch of 3 launches a third of the workgroups and
    /// this row goes red.
    #[test]
    fn the_attn_gemv_grid_covers_every_output_row_of_the_batch() {
        let (d, batch, width) = (32usize, 3usize, 128usize);
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let generated = generate(
            &KernelRequest::Contraction(ContractionSpec::AttnScoresVGemv {
                cap: 64,
                d,
                width,
                numel: d * batch,
            }),
            &caps,
            &roomy(),
        )
        .expect("the attention GEMV is stateable on SPIR-V");
        assert_eq!(
            generated.launch.grid,
            [(d * batch * width) as u32, 1, 1],
            "one {width}-lane workgroup per output element of all {batch} rows, not per column"
        );
        assert_eq!(generated.launch.meta, None);
    }

    /// A one-dispatch [`ContractionSpec::DenseTiled`] of `m` rows over an `[N, K]` (or `[K, N]`) `weight`, the
    /// tiling the planner would choose on `caps` and every tile on the X grid (the shapes here are small).
    fn dense_tiled(
        weight: DenseTiledWeight,
        (m, k, n): (usize, usize, usize),
        epilogue: Option<Epilogue>,
        caps: &DeviceCaps,
    ) -> ContractionSpec {
        let tiling = crate::RegisterTiling::choose(
            crate::TiledShape {
                blocks: 1,
                m_per_block: m,
                out_per_block: n,
                k,
                layout: weight.layout(),
                rows: crate::TiledRows::Dense,
                terms: crate::precision::StagedTerms::ONE,
                weight: crate::StagedWeight::Dense {
                    bits: weight.bits(),
                },
                activation_bits: 32,
            },
            caps,
        );
        let (tile_rows, tile_cols) = tiling.output_tile();
        let tiles = m.div_ceil(tile_rows) * n.div_ceil(tile_cols);
        let lanes = tiling.workgroup_lanes();
        ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule: tiling.schedule(),
            epilogue,
            grid: [(tiles * lanes) as u32, 1, 1],
            meta: vec![k as u32, n as u32, m as u32, tiles as u32, 0],
            precision: poot_graph_ir::OperandPrecision::Exact,
            activation_stored: None,
        })
    }

    /// Finite BF16 bit patterns (both signs, exponents around zero) from a fixed xorshift stream.
    fn finite_bf16_bits(count: usize, seed: u64) -> Vec<u16> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let bits = (state >> 32) as u16;
                let exponent = 0x70 + ((bits >> 7) & 0xff) % 0x18;
                (bits & 0x8000) | (exponent << 7) | (bits & 0x7f)
            })
            .collect()
    }

    /// Run `request` in the KIR interpreter over `[activation, weight, leaf, meta.., out]` and return `out`.
    fn interpret_with_leaf(
        request: &KernelRequest,
        weight: poot_kernel_ir::interp::Buffer,
        activation: &[f32],
        leaf: poot_kernel_ir::interp::Buffer,
        out_len: usize,
    ) -> Vec<f32> {
        use poot_kernel_ir::interp::{Buffer, run};
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let generated = generate(request, &caps, &roomy()).expect("stateable");
        let workgroup = generated.body.workgroup_size;
        let workgroups =
            std::array::from_fn(|axis| generated.launch.grid[axis].div_ceil(workgroup[axis]));
        let mut buffers = vec![Buffer::from_f32s(activation), weight, leaf];
        buffers.extend(generated.launch.meta.as_deref().map(Buffer::from_u32s));
        buffers.push(Buffer::from_f32s(&vec![0.0; out_len]));
        run(&generated.body, workgroups, &mut buffers).expect("interpreter");
        buffers.last().unwrap().to_f32s().unwrap()
    }

    /// A bias stored BF16 and widened by a `Cast` step reads, through the packed lane of every epilogue body (the
    /// decode GEMV, the one-thread-per-output dense kernel and the `[K, N]` generated kernel), to the bit what the
    /// same bias reads from an f32 buffer holding its widened values. The bias is odd-sized, so the last packed word
    /// carries one element and a zero pad. Mutation: in `Epilogue::leaf_param` declare a packed leaf as an f32
    /// slice; the three bodies stop verifying (or read the wrong words).
    #[test]
    fn epilogue_bodies_read_a_packed_bf16_bias_as_its_widened_values() {
        use poot_kernel_ir::interp::Buffer;
        let (k, n) = (6usize, 5usize);
        let bias_bits = finite_bf16_bits(n, 11);
        let widened: Vec<f32> = bias_bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let words: Vec<u32> = bias_bits
            .chunks(2)
            .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
            .collect();
        let weight_values: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
        let activation: Vec<f32> = (0..k).map(|i| (i as f32) * 0.5 - 1.0).collect();
        // `head + bias`, the bias read through `lane`: a Widen step over a packed leaf, or the f32 leaf itself.
        let epilogue = |storage: Option<BufferStorage>| match storage {
            Some(_) => Epilogue {
                dt: Ty::F32,
                out_shape: vec![1, n],
                leaves: vec![EpilogueLeaf {
                    shape: vec![n],
                    storage,
                }],
                steps: vec![
                    EpilogueStep {
                        op: FusedScalarOp::Widen,
                        inputs: vec![EpilogueInput::Leaf(0)],
                    },
                    EpilogueStep {
                        op: FusedScalarOp::Binary(BinOp::Add),
                        inputs: vec![EpilogueInput::Head, EpilogueInput::Step(0)],
                    },
                ],
                output: EpilogueInput::Step(1),
            },
            None => Epilogue {
                dt: Ty::F32,
                out_shape: vec![1, n],
                leaves: vec![EpilogueLeaf {
                    shape: vec![n],
                    storage: None,
                }],
                steps: vec![EpilogueStep {
                    op: FusedScalarOp::Binary(BinOp::Add),
                    inputs: vec![EpilogueInput::Head, EpilogueInput::Leaf(0)],
                }],
                output: EpilogueInput::Step(0),
            },
        };
        let shapes = |b_shape: Vec<usize>| MatmulShapes {
            out_shape: vec![1, n],
            a_shape: vec![1, k],
            b_shape,
        };
        let fold = Fold {
            numel: n,
            two_d: false,
            width: 64,
        };
        let bodies = |storage: Option<BufferStorage>| {
            [
                (
                    ContractionSpec::DenseGemv {
                        weight: BufferStorage::f32(),
                        schedule: Schedule::Gemv {
                            width: 16,
                            cols: 2,
                            unroll: 2,
                            activation: crate::GemvActivation::Scalar,
                            rows: crate::GemvRows::ONE,
                            depth: crate::LoadDepth::ONE,
                        },
                        k,
                        n,
                        epilogue: Some(epilogue(storage)),
                    },
                    weight_values.clone(),
                ),
                (
                    dense_tiled(
                        DenseTiledWeight::Nk(BufferStorage::f32()),
                        (1, k, n),
                        Some(epilogue(storage)),
                        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                    ),
                    weight_values.clone(),
                ),
                (
                    ContractionSpec::Serial {
                        dt: Ty::F32,
                        epilogue: Some(epilogue(storage)),
                        shapes: shapes(vec![k, n]),
                        fold,
                    },
                    // the same weight, `[K, N]`
                    (0..k * n)
                        .map(|i| weight_values[(i % n) * k + i / n])
                        .collect(),
                ),
            ]
        };
        let packed = bodies(Some(BufferStorage::bf16_packed()));
        let wide = bodies(None);
        for ((packed_spec, weight), (wide_spec, _)) in packed.iter().zip(&wide) {
            let name = packed_spec_name(packed_spec);
            let got = interpret_with_leaf(
                &KernelRequest::Contraction(packed_spec.clone()),
                Buffer::from_f32s(weight),
                &activation,
                Buffer::from_u32s(&words),
                n,
            );
            let want = interpret_with_leaf(
                &KernelRequest::Contraction(wide_spec.clone()),
                Buffer::from_f32s(weight),
                &activation,
                Buffer::from_f32s(&widened),
                n,
            );
            let (got_bits, want_bits): (Vec<u32>, Vec<u32>) = (
                got.iter().map(|v| v.to_bits()).collect(),
                want.iter().map(|v| v.to_bits()).collect(),
            );
            assert_eq!(got_bits, want_bits, "{name}: packed BF16 bias differs");
        }
    }

    fn packed_spec_name(spec: &ContractionSpec) -> &'static str {
        match spec {
            ContractionSpec::DenseGemv { .. } => "dense gemv",
            ContractionSpec::DenseTiled(_) => "dense tiled",
            _ => "serial",
        }
    }

    /// Finite binary16 bit patterns (zero, subnormal and normal, both signs; the packed decode's admitted
    /// domain excludes exponent `0x1f`) from a fixed xorshift stream, kept small enough that a K-term dot stays
    /// far from f32 overflow.
    fn finite_f16_bits(count: usize, seed: u64) -> Vec<u16> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let bits = (state >> 32) as u16;
                let sign = bits & 0x8000;
                let exponent = ((bits >> 10) & 0x1f) % 18;
                sign | (exponent << 10) | (bits & 0x03ff)
            })
            .collect()
    }

    /// Two binary16 elements per little-endian `u32` word, the last word zero-padded: the
    /// `BufferStorage::f16_packed` lane exactly as the checkpoint's bytes fill it.
    fn pack_f16_words(bits: &[u16]) -> Vec<u32> {
        bits.chunks(2)
            .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
            .collect()
    }

    /// Run `request` in the KIR interpreter over `[activation, weight, out]` and return `out`.
    fn interpret(
        request: &KernelRequest,
        weight: poot_kernel_ir::interp::Buffer,
        activation: &[f32],
        out_len: usize,
    ) -> Vec<f32> {
        use poot_kernel_ir::interp::{Buffer, run};
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let generated = generate(request, &caps, &roomy()).expect("stateable");
        let workgroup = generated.body.workgroup_size;
        let workgroups =
            std::array::from_fn(|axis| generated.launch.grid[axis].div_ceil(workgroup[axis]));
        let mut buffers = vec![Buffer::from_f32s(activation), weight];
        buffers.extend(generated.launch.meta.as_deref().map(Buffer::from_u32s));
        buffers.push(Buffer::from_f32s(&vec![0.0; out_len]));
        run(&generated.body, workgroups, &mut buffers).expect("interpreter");
        buffers.last().unwrap().to_f32s().unwrap()
    }

    /// Card 1007: every `DenseContraction` body (the M == 1 GEMV and the register-tiled GEMM at M = 4 and 33, with
    /// an odd `K` read element by element and an even one in whole words) reads a packed-F16 `[N, K]` weight
    /// to the bit what it reads from an f32 buffer holding the same weight's decoded values, and that f32 body
    /// matches a host dot product. The weights are odd-sized, so the last packed word carries one element and a
    /// zero pad. Mutation: in `WeightLane::read` take the half at `(1 - idx % 2) * 16` (the other element of each
    /// word); the row goes red at its first shape, the GEMV.
    #[test]
    fn dense_contraction_bodies_read_a_packed_f16_weight_as_its_decoded_values() {
        use poot_kernel_ir::interp::Buffer;
        let f16 = BufferStorage::f16_packed();
        let f32_storage = BufferStorage::f32();
        // (m, k, n): GEMV; register-tiled (odd K read element by element, then even K in whole words).
        for (m, k, n) in [
            (1usize, 37usize, 5usize),
            (4, 37, 5),
            (33, 64, 7),
            (4, 19, 3),
        ] {
            let bits = finite_f16_bits(n * k, (m * 1000 + k * 10 + n) as u64);
            let decoded: Vec<f32> = bits
                .iter()
                .map(|&b| poot_tensor::float::f16_to_f32(b))
                .collect();
            let activation: Vec<f32> = finite_f16_bits(m * k, 7 + m as u64)
                .iter()
                .map(|&b| poot_tensor::float::f16_to_f32(b))
                .collect();
            let request = |weight: BufferStorage| {
                KernelRequest::Contraction(match (m, k) {
                    (1, _) => ContractionSpec::DenseGemv {
                        weight,
                        schedule: Schedule::Gemv {
                            width: 16,
                            cols: 2,
                            unroll: 2,
                            activation: crate::GemvActivation::Scalar,
                            rows: crate::GemvRows::ONE,
                            depth: crate::LoadDepth::ONE,
                        },
                        k,
                        n,
                        epilogue: None,
                    },
                    _ => dense_tiled(
                        DenseTiledWeight::Nk(weight),
                        (m, k, n),
                        None,
                        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
                    ),
                })
            };
            let packed = interpret(
                &request(f16),
                Buffer::from_u32s(&pack_f16_words(&bits)),
                &activation,
                m * n,
            );
            let wide = interpret(
                &request(f32_storage),
                Buffer::from_f32s(&decoded),
                &activation,
                m * n,
            );
            let packed_bits: Vec<u32> = packed.iter().map(|v| v.to_bits()).collect();
            let wide_bits: Vec<u32> = wide.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                packed_bits, wide_bits,
                "m={m} k={k} n={n}: packed F16 differs from its decoded f32 weight"
            );
            for row in 0..m {
                for col in 0..n {
                    let terms = (0..k).map(|i| {
                        f64::from(activation[row * k + i]) * f64::from(decoded[col * k + i])
                    });
                    let want: f64 = terms.clone().sum();
                    let scale: f64 = terms.map(f64::abs).sum::<f64>().max(1e-30);
                    let got = f64::from(wide[row * n + col]);
                    assert!(
                        (got - want).abs() <= 1e-5 * scale,
                        "m={m} k={k} n={n} out[{row}, {col}] = {got}, host dot {want}"
                    );
                }
            }
        }
    }

    /// Card 1007: a dense-contraction request names the weight's storage, and a storage no generated body reads
    /// (native two-byte F16, exact-I32 words) is a typed `Unsupported`, never a body that reads the buffer at the
    /// wrong width. Mutation: map every non-f32 storage to the packed-F16 lane in `WeightLane::of`; this row goes
    /// red.
    #[test]
    fn a_dense_contraction_over_an_unread_weight_storage_is_unsupported() {
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        for weight in [BufferStorage::f16(), BufferStorage::i32()] {
            let request = KernelRequest::Contraction(ContractionSpec::DenseGemv {
                weight,
                schedule: Schedule::Gemv {
                    width: 16,
                    cols: 2,
                    unroll: 2,
                    activation: crate::GemvActivation::Scalar,
                    rows: crate::GemvRows::ONE,
                    depth: crate::LoadDepth::ONE,
                },
                k: 8,
                n: 4,
                epilogue: None,
            });
            match generate(&request, &caps, &roomy()) {
                Err(KernelGenError::Unsupported { request, .. }) => {
                    assert_eq!(request, "dense_contraction")
                }
                Err(other) => panic!("{weight}: expected Unsupported, got {other}"),
                Ok(_) => panic!("{weight}: expected Unsupported, got a generated body"),
            }
        }
    }

    /// `n * k` weight values in `[-1, 1)` with a nonzero contribution in every position, from a seeded xorshift.
    fn weight_values(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let unit = ((s >> 40) as f32) / (1u64 << 24) as f32;
                let v = 2.0 * unit - 1.0;
                if v == 0.0 { 0.5 } else { v }
            })
            .collect()
    }

    /// Card 727 SC-002 (interpreter rehearsal of the device rows): the dense Gemv over an `[N, K]` weight in each
    /// storage lane (f32, packed F16, packed BF16), at the admitted launches (`cols` 4 and 2 at width 256 and
    /// unroll 4), a wide `cols` 64, and a narrow launch whose `unroll` does not divide `K`, equals an f64 host
    /// dot product within ADR-0101 tier 2 on every output. The shapes leave a `K` tail past the last full run, an
    /// `N` that is not a multiple of `cols`, and an odd `K` (packed rows that start mid-word). Mutation: in
    /// `gemv_body` skip the tail runs (the `k0 < K` block) or start every lane one run late; every shape with a
    /// `K` tail goes red.
    #[test]
    fn the_dense_gemv_matches_a_host_dot_product_in_every_lane_and_launch() {
        use poot_kernel_ir::interp::Buffer;
        let launches = [(256u32, 4u32, 4u32), (256, 2, 4), (256, 64, 4), (16, 2, 3)];
        // (k, n): K tail past full runs, N not a multiple of any cols; an odd K; a K below one run.
        let shapes = [(1037usize, 70usize), (515, 33), (3, 5)];
        for (width, cols, unroll) in launches {
            for (k, n) in shapes {
                let f16_bits = finite_f16_bits(n * k, (k * 31 + n) as u64);
                let values: Vec<f32> = f16_bits
                    .iter()
                    .map(|&b| poot_tensor::float::f16_to_f32(b))
                    .collect();
                let activation = weight_values(k, 17 + k as u64);
                for weight in [
                    BufferStorage::f32(),
                    BufferStorage::f16_packed(),
                    BufferStorage::bf16_packed(),
                ] {
                    // The stored weight and the values it holds (BF16 truncates each value's low bits).
                    let (buffer, held): (Buffer, Vec<f32>) = if weight == BufferStorage::f32() {
                        (Buffer::from_f32s(&values), values.clone())
                    } else if weight == BufferStorage::f16_packed() {
                        (
                            Buffer::from_u32s(&pack_f16_words(&f16_bits)),
                            values.clone(),
                        )
                    } else {
                        let bits: Vec<u16> =
                            values.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
                        let held = bits
                            .iter()
                            .map(|&b| f32::from_bits(u32::from(b) << 16))
                            .collect();
                        (Buffer::from_u32s(&pack_f16_words(&bits)), held)
                    };
                    let request = KernelRequest::Contraction(ContractionSpec::DenseGemv {
                        weight,
                        schedule: Schedule::Gemv {
                            width,
                            cols,
                            unroll,
                            activation: crate::GemvActivation::Scalar,
                            rows: crate::GemvRows::ONE,
                            depth: crate::LoadDepth::ONE,
                        },
                        k,
                        n,
                        epilogue: None,
                    });
                    let got = interpret(&request, buffer, &activation, n);
                    for (col, &value) in got.iter().enumerate() {
                        let terms =
                            (0..k).map(|i| f64::from(activation[i]) * f64::from(held[col * k + i]));
                        let want: f64 = terms.clone().sum();
                        let scale: f64 = terms.map(f64::abs).sum::<f64>().max(1e-30);
                        assert!(
                            (f64::from(value) - want).abs() <= 1e-5 * scale,
                            "{weight} Gemv {{ {width}, {cols}, {unroll} }} k={k} n={n}: \
                             out[{col}] = {value}, host dot {want}"
                        );
                    }
                }
            }
        }
    }

    fn limits(instructions: usize, locals: usize) -> BodyLimits {
        BodyLimits {
            max_instructions: NonZeroUsize::new(instructions).unwrap(),
            max_locals: NonZeroUsize::new(locals).unwrap(),
        }
    }

    /// Card 666 SC-002, the emission boundary: a budget of 8 instructions and 4 locals takes exactly 8
    /// and 4, refuses the 9th instruction and the 5th local, and a refusal records nothing, so the
    /// statements an emitter pushes after each reservation stop at the limit. Mutation: compare with `>=`
    /// instead of `>` in `BodyBudget::reserve`; the exact-fit reservation is refused and this row goes
    /// red. Compare with `> limit + 1`; the 9th is taken and the pushed count reaches 9.
    #[test]
    fn a_body_budget_takes_exactly_its_limits_and_refuses_the_next_reservation() {
        let mut budget = BodyBudget::new(limits(8, 4));
        let mut emitted = Vec::new();
        let refusal = (0..9)
            .find_map(|i| {
                let size = BodySize {
                    instructions: 1,
                    locals: 0,
                };
                match budget.reserve("fixture", BodyStage::Sizing, size) {
                    Ok(()) => {
                        emitted.push(i);
                        None
                    }
                    Err(error) => Some(error),
                }
            })
            .expect("the 9th instruction is refused");
        assert_eq!(emitted.len(), 8, "exactly the limit is emitted");
        assert_eq!(
            refusal,
            KernelGenError::BodyLimit {
                generator: "fixture",
                resource: BodyResource::Instructions,
                stage: BodyStage::Sizing,
                attempted: 9,
                limit: 8,
            }
        );
        budget
            .reserve(
                "fixture",
                BodyStage::Sizing,
                BodySize {
                    instructions: 0,
                    locals: 4,
                },
            )
            .expect("4 locals fit exactly");
        let fifth = budget.reserve(
            "fixture",
            BodyStage::Sizing,
            BodySize {
                instructions: 0,
                locals: 1,
            },
        );
        assert_eq!(
            fifth,
            Err(KernelGenError::BodyLimit {
                generator: "fixture",
                resource: BodyResource::Locals,
                stage: BodyStage::Sizing,
                attempted: 5,
                limit: 4,
            })
        );
        assert_eq!(
            budget.reserved(),
            BodySize {
                instructions: 8,
                locals: 4
            },
            "refusals leave the reserved total where it was"
        );
    }

    /// An f32 fused region of `steps` erf steps over one `[4]` leaf, as the planner would request it.
    fn erf_chain(steps: usize) -> KernelRequest {
        let shape = vec![4usize];
        KernelRequest::Pointwise(PointwiseSpec {
            out_shape: shape.clone(),
            numel: 4,
            leaves: vec![ViewOperand {
                shape: shape.clone(),
                layout: Layout::contiguous(&shape),
            }],
            kernel: FusedKernel {
                leaf_tys: vec![crate::LeafTy::F32; 1],
                steps: (0..steps)
                    .map(|s| crate::fused::FusedStep {
                        op: crate::fused::FusedScalarOp::Erf,
                        inputs: vec![if s == 0 {
                            FusedInput::Leaf(LeafId::new(0))
                        } else {
                            FusedInput::Step(StepId::new(s - 1))
                        }],
                    })
                    .collect(),
                output: FusedInput::Step(StepId::new(steps - 1)),
            },
            form: PointwiseForm::Float {
                fold: Fold {
                    numel: 1,
                    two_d: false,
                    width: 256,
                },
            },
        })
    }

    /// Card 666 SC-002, production seam: a real fused region through [`generate`] is refused from its
    /// checked size, at the `Sizing` stage, when the cap sits one under the bound, and generates when the
    /// cap equals it. The `Sizing` stage is the proof nothing was built: a generator that ran first
    /// would be caught by the `Finished` measurement instead, with the built body's own count. Mutation:
    /// remove the `recipe_size` reservation in `generate`; the refusal arrives at `Finished` with the
    /// built body's count and the stage assertion fails.
    #[test]
    fn a_fused_region_over_the_body_limits_is_refused_before_generation() {
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let request = erf_chain(6);
        let bound = recipe_size(&request).expect("a pointwise request is sized from its recipe");
        let fits = generate(&request, &caps, &limits(bound.instructions, bound.locals))
            .expect("a cap equal to the bound admits the region");
        assert!(
            BodySize::of(&fits.body).instructions <= bound.instructions,
            "the bound covers the built body"
        );
        let refused = generate(
            &request,
            &caps,
            &limits(bound.instructions - 1, bound.locals),
        )
        .unwrap_err();
        assert_eq!(
            refused,
            KernelGenError::BodyLimit {
                generator: "pointwise",
                resource: BodyResource::Instructions,
                stage: BodyStage::Sizing,
                attempted: bound.instructions,
                limit: bound.instructions - 1,
            }
        );
        let refused = generate(
            &request,
            &caps,
            &limits(bound.instructions, bound.locals - 1),
        )
        .unwrap_err();
        assert!(
            matches!(
                refused,
                KernelGenError::BodyLimit {
                    resource: BodyResource::Locals,
                    stage: BodyStage::Sizing,
                    ..
                }
            ),
            "the locals cap refuses before generation too: {refused}"
        );
    }

    /// A request whose size does not follow from a recipe is measured once built and refused rather than
    /// returned. Mutation: drop the `Finished` reservation; the over-limit body comes back `Ok`.
    #[test]
    fn a_body_over_the_limits_is_refused_after_generation_when_its_request_cannot_be_sized() {
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let request = KernelRequest::TopK(TopKSpec {
            e: 8,
            k: 2,
            numel: 4,
            workgroup: Workgroup::Narrow,
        });
        assert!(recipe_size(&request).is_none());
        let built = generate(&request, &caps, &roomy()).expect("generates under roomy limits");
        let size = BodySize::of(&built.body);
        let refused =
            generate(&request, &caps, &limits(size.instructions - 1, size.locals)).unwrap_err();
        assert_eq!(
            refused,
            KernelGenError::BodyLimit {
                generator: "topk",
                resource: BodyResource::Instructions,
                stage: BodyStage::Finished,
                attempted: size.instructions,
                limit: size.instructions - 1,
            }
        );
    }

    // ---- POOT-1161: the AIE schedule is the ordinary body with its grid serialized -----------------------

    /// The pointwise region of one F32 `op` step over `operands` dense leaves of `shape`: the request the planner
    /// builds for a unary or binary equation.
    fn pointwise_request(op: FusedScalarOp, shape: &[usize], operands: usize) -> KernelRequest {
        let numel = shape.iter().product();
        KernelRequest::Pointwise(PointwiseSpec {
            out_shape: shape.to_vec(),
            numel,
            leaves: (0..operands)
                .map(|_| ViewOperand {
                    shape: shape.to_vec(),
                    layout: Layout::contiguous(shape),
                })
                .collect(),
            kernel: FusedKernel::one_step(
                op,
                vec![LeafTy::F32; operands],
                (0..operands)
                    .map(|leaf| FusedInput::Leaf(crate::fused::LeafId::new(leaf)))
                    .collect(),
            ),
            form: PointwiseForm::Float {
                fold: Fold {
                    numel,
                    two_d: false,
                    width: 256,
                },
            },
        })
    }

    fn dense_binary(op: BinOp, shape: &[usize]) -> KernelRequest {
        pointwise_request(FusedScalarOp::Binary(op), shape, 2)
    }

    fn dense_unary(op: FusedScalarOp, numel: usize) -> KernelRequest {
        pointwise_request(op, &[numel], 1)
    }

    /// Every op with a contract, as the request the planner builds for it.
    fn admitted_requests(numel: usize) -> Vec<(AieOp, KernelRequest)> {
        let binary = [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::Max,
            BinOp::Ge,
        ]
        .map(|op| (AieOp::Binary(op), dense_binary(op, &[numel])));
        let unary = [
            FusedScalarOp::Unary(UnOp::Neg),
            FusedScalarOp::Recip,
            FusedScalarOp::Math(MathOp::Exp),
            FusedScalarOp::Math(MathOp::Log),
            FusedScalarOp::Math(MathOp::Sqrt),
            FusedScalarOp::Tanh,
            FusedScalarOp::Erf,
        ]
        .map(|op| (AieOp::Unary(op), dense_unary(op, numel)));
        binary.into_iter().chain(unary).collect()
    }

    fn aie_limits() -> crate::BodyLimits {
        crate::BodyLimits {
            max_instructions: NonZeroUsize::new(4096).unwrap(),
            max_locals: NonZeroUsize::new(256).unwrap(),
        }
    }

    fn f32_buffers(inputs: usize, numel: usize) -> Vec<poot_kernel_ir::interp::Buffer> {
        use poot_kernel_ir::interp::Buffer;
        let sample = |k: usize| -> Vec<f32> {
            (0..numel)
                .map(|i| 0.3 + 0.17 * ((i * (k + 3)) % 29) as f32)
                .collect()
        };
        (0..inputs)
            .map(|k| Buffer::from_f32s(&sample(k)))
            .chain([Buffer::from_f32s(&vec![f32::NAN; numel])])
            .collect()
    }

    /// Tier 1 on the production bodies: the AIE schedule of each admitted request, run as one thread, writes
    /// exactly what the ordinary GPU body writes when run over its grid. 70 elements is not a whole number of
    /// the GPU body's 64-thread workgroups, so the ordinary body's bounds guard is part of what is compared.
    ///
    /// Mutation: in `serialized_schedule` serialize over `Grid { threads: [1, 1, 1] }`; only the first element
    /// is written and the buffers differ.
    #[test]
    fn the_aie_schedule_computes_what_the_grid_body_computes() {
        use poot_kernel_ir::interp::run;
        const NUMEL: usize = 70;
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        for (op, request) in admitted_requests(NUMEL) {
            let inputs = if matches!(op, AieOp::Unary(_)) { 1 } else { 2 };
            let grid_body = generate(&request, &caps, &aie_limits()).unwrap();
            let [x, ..] = grid_body.launch.grid;
            let [wg, ..] = grid_body.body.workgroup_size;
            let mut want = f32_buffers(inputs, NUMEL);
            run(&grid_body.body, [x.div_ceil(wg), 1, 1], &mut want).unwrap();

            let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
            assert_eq!(scheduled.body.workgroup_size, [1, 1, 1], "{op:?}");
            let mut got = f32_buffers(inputs, NUMEL);
            run(&scheduled.body, [1, 1, 1], &mut got).unwrap();

            let out = inputs;
            assert!(
                want[out].to_f32s().unwrap().iter().all(|v| !v.is_nan()),
                "{op:?}: the grid body leaves an element unwritten"
            );
            assert_eq!(got, want, "{op:?}");
        }
    }

    /// RMSNorm over `[rows, cols]` with a `[cols]` weight, as the planner requests it for a row of `width`
    /// lanes (`x * w / sqrt(mean(x^2) + 1e-5)`; the steps the graph's `rmsnorm` fuses into).
    fn rmsnorm_request(rows: usize, cols: usize, width: usize) -> KernelRequest {
        use crate::fused::{RowOp, RowReduce};
        let step = |op, inputs: Vec<FusedInput>| RowOp::Pointwise { op, inputs };
        let binary = FusedScalarOp::Binary;
        let operand = |shape: &[usize]| ViewOperand {
            shape: shape.to_vec(),
            layout: Layout::contiguous(shape),
        };
        KernelRequest::Row(RowSpec::Fused {
            row_shape: vec![rows, cols],
            numel: rows * cols,
            leaves: vec![operand(&[rows, cols]), operand(&[cols])],
            kernel: RowKernel {
                n_leaves: 2,
                leaf_storage: vec![BufferStorage::f32(); 2],
                n_cols: cols,
                steps: vec![
                    step(
                        binary(BinOp::Mul),
                        vec![
                            FusedInput::Leaf(LeafId::new(0)),
                            FusedInput::Leaf(LeafId::new(0)),
                        ],
                    ),
                    RowOp::Reduce {
                        op: RowReduce::Sum,
                        input: FusedInput::Step(StepId::new(0)),
                    },
                    step(
                        binary(BinOp::Mul),
                        vec![
                            FusedInput::Step(StepId::new(1)),
                            FusedInput::Lit(1.0 / cols as f32),
                        ],
                    ),
                    step(
                        binary(BinOp::Add),
                        vec![FusedInput::Step(StepId::new(2)), FusedInput::Lit(1e-5)],
                    ),
                    step(
                        FusedScalarOp::Math(MathOp::Sqrt),
                        vec![FusedInput::Step(StepId::new(3))],
                    ),
                    step(
                        binary(BinOp::Div),
                        vec![
                            FusedInput::Leaf(LeafId::new(0)),
                            FusedInput::Step(StepId::new(4)),
                        ],
                    ),
                    step(
                        binary(BinOp::Mul),
                        vec![
                            FusedInput::Step(StepId::new(5)),
                            FusedInput::Leaf(LeafId::new(1)),
                        ],
                    ),
                ],
                output: RowValue::Step(StepId::new(6)),
                side_outputs: Vec::new(),
            },
            width,
        })
    }

    /// Tier 1 on a norm: the one-lane row body the AIE schedules, run serialized as one thread, writes
    /// exactly what the same body writes over its grid, and the sum it reassociates differs from the
    /// 64-lane body's tree only by rounding. The row count is not a power of two and the column count is
    /// not a multiple of the lane count of the cooperative body, so its strided column loop is compared too.
    ///
    /// Mutation: in `fused_row_parallel_views` write `acc_reg` from the wrong local for `w == 1` (the
    /// accumulator instead of the partial); the serialized norm disagrees with the cooperative one.
    #[test]
    fn the_aie_row_schedule_is_the_one_lane_body_and_agrees_with_the_cooperative_one() {
        use poot_kernel_ir::interp::{Buffer, run};
        const ROWS: usize = 5;
        const COLS: usize = 70;
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let x: Vec<f32> = (0..ROWS * COLS)
            .map(|i| ((i * 37) % 101) as f32 * 0.05 - 2.5)
            .collect();
        let w: Vec<f32> = (0..COLS).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let buffers = || {
            vec![
                Buffer::from_f32s(&x),
                Buffer::from_f32s(&w),
                Buffer::from_f32s(&vec![f32::NAN; ROWS * COLS]),
            ]
        };

        let scheduled =
            serialized_schedule(&rmsnorm_request(ROWS, COLS, 1), &aie_limits()).unwrap();
        assert_eq!(scheduled.body.workgroup_size, [1, 1, 1]);
        assert!(scheduled.body.workgroup_locals.is_empty());
        let mut serial = buffers();
        run(&scheduled.body, [1, 1, 1], &mut serial).unwrap();

        // The same one-lane body, over its grid of one workgroup per row.
        let grid = generate_row(&rmsnorm_request(ROWS, COLS, 1), &caps);
        let mut over_grid = buffers();
        run(&grid.body, [ROWS as u32, 1, 1], &mut over_grid).unwrap();
        assert_eq!(serial, over_grid, "serializing the grid changed the result");

        // The cooperative body: the sum is reassociated, so the result agrees to rounding only.
        let wide = generate_row(&rmsnorm_request(ROWS, COLS, 64), &caps);
        let mut cooperative = buffers();
        run(&wide.body, [ROWS as u32, 1, 1], &mut cooperative).unwrap();
        let (got, want) = (
            serial[2].to_f32s().unwrap(),
            cooperative[2].to_f32s().unwrap(),
        );
        assert!(
            got.iter().all(|v| v.is_finite()),
            "an element was left unwritten"
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * w.abs().max(1e-3),
                "element {i}: one lane {g}, cooperative {w}"
            );
        }
    }

    fn generate_row(request: &KernelRequest, caps: &DeviceCaps) -> Generated {
        generate(request, caps, &aie_limits()).unwrap()
    }

    /// A last-axis reduction and a gather: the serialized body writes what the ordinary body writes over
    /// its grid, for a row count and a gather extent that are not workgroup multiples.
    ///
    /// Mutation: in `serialized_movement` run the body over `Launch::flat(spec.fold.numel - 1)`; the last
    /// gathered element stays unwritten.
    #[test]
    fn the_aie_reduction_and_gather_schedules_compute_what_the_grid_bodies_compute() {
        use poot_kernel_ir::interp::{Buffer, run};
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let (rows, cols) = (7usize, 9usize);
        let sum = |op| {
            KernelRequest::Row(RowSpec::ReduceLast {
                dt: Ty::F32,
                op,
                cols,
                init_bits: if op == BinOp::Max {
                    f32::NEG_INFINITY.to_bits()
                } else {
                    0.0f32.to_bits()
                },
                numel: rows,
                workgroup: Workgroup::Narrow,
            })
        };
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 13) % 17) as f32 - 8.0)
            .collect();
        for op in [BinOp::Add, BinOp::Max] {
            let request = sum(op);
            let buffers = || {
                vec![
                    Buffer::from_f32s(&x),
                    Buffer::from_f32s(&vec![f32::NAN; rows]),
                ]
            };
            let grid = generate_row(&request, &caps);
            let mut want = buffers();
            let [threads, ..] = grid.launch.grid;
            run(
                &grid.body,
                [threads.div_ceil(grid.body.workgroup_size[0]), 1, 1],
                &mut want,
            )
            .unwrap();
            let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
            let mut got = buffers();
            run(&scheduled.body, [1, 1, 1], &mut got).unwrap();
            assert_eq!(got, want, "{op:?}");
            assert!(got[1].to_f32s().unwrap().iter().all(|v| !v.is_nan()));
        }

        // Gather rows 0..9 of a [10, 3] table by an index of 9 positions (27 elements).
        let (vocab, width, len) = (10usize, 3usize, 9usize);
        let request = KernelRequest::Movement(MovementSpec::new(
            Storage::Elements { carrier: Ty::F32 },
            vec![len, width],
            MovementOp::Gather {
                in_shape: vec![vocab, width],
                axis: 0,
                index_numel: len,
            },
        ));
        let table: Vec<f32> = (0..vocab * width).map(|i| i as f32 * 0.5 - 3.0).collect();
        let ids: Vec<i32> = (0..len as i32)
            .map(|i| (i * 7 + 2) % vocab as i32)
            .collect();
        let buffers = || {
            vec![
                Buffer::from_f32s(&table),
                Buffer::from_i32s(&ids),
                Buffer::from_f32s(&vec![f32::NAN; len * width]),
            ]
        };
        let grid = generate_row(&request, &caps);
        let mut want = buffers();
        let [threads, ..] = grid.launch.grid;
        run(
            &grid.body,
            [threads.div_ceil(grid.body.workgroup_size[0]), 1, 1],
            &mut want,
        )
        .unwrap();
        let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
        assert_eq!(
            scheduled.accesses.as_ref(),
            [
                SerializedAccess {
                    element: ElementKind::F32,
                    writes: false,
                    accessed: (vocab * width) as u64
                },
                SerializedAccess {
                    element: ElementKind::I32,
                    writes: false,
                    accessed: len as u64
                },
                SerializedAccess {
                    element: ElementKind::F32,
                    writes: true,
                    accessed: (len * width) as u64
                },
            ]
        );
        let mut got = buffers();
        run(&scheduled.body, [1, 1, 1], &mut got).unwrap();
        assert_eq!(got, want);
        assert!(got[2].to_f32s().unwrap().iter().all(|v| !v.is_nan()));
    }

    /// What the AIE row and gather schedules refuse is a typed `Unsupported`, never a body: a cooperative
    /// row kernel, a norm with a step that has no derived bound (a subtraction can cancel, `exp` is a
    /// pointwise contract not a row one, a `sqrt` of something that may be zero), a reduction other than
    /// sum or max, a non-F32 row, and a data movement that is not a gather.
    ///
    /// Mutation: add `BinOp::Sub` to the `Mul` arm of `row_contract`; the refusal row turns `Ok`.
    #[test]
    fn the_aie_row_and_gather_schedules_refuse_what_has_no_proved_bound() {
        use crate::fused::{RowOp, RowReduce};
        let unsupported =
            |request: &KernelRequest| match serialized_schedule(request, &aie_limits()) {
                Err(KernelGenError::Unsupported { reason, .. }) => reason,
                other => panic!("expected an unsupported refusal, got {other:?}"),
            };
        // Several lanes cooperate through workgroup memory.
        let cooperative = unsupported(&rmsnorm_request(4, 64, 64));
        assert!(cooperative.contains("one-lane"), "{cooperative}");

        // A row kernel over one leaf with a single step `op(x, x)` / `op(x)` reduced or written out.
        let kernel = |steps: Vec<RowOp>, output: RowValue| {
            KernelRequest::Row(RowSpec::Fused {
                row_shape: vec![3, 8],
                numel: 24,
                leaves: vec![ViewOperand {
                    shape: vec![3, 8],
                    layout: Layout::contiguous(&[3, 8]),
                }],
                kernel: RowKernel {
                    n_leaves: 1,
                    leaf_storage: vec![BufferStorage::f32()],
                    n_cols: 8,
                    steps,
                    output,
                    side_outputs: Vec::new(),
                },
                width: 1,
            })
        };
        let leaf_pair = || {
            vec![
                FusedInput::Leaf(LeafId::new(0)),
                FusedInput::Leaf(LeafId::new(0)),
            ]
        };
        let point = |op, inputs| RowOp::Pointwise { op, inputs };
        // x - x: may cancel, no relative bound.
        let sub = kernel(
            vec![point(FusedScalarOp::Binary(BinOp::Sub), leaf_pair())],
            RowValue::Step(StepId::new(0)),
        );
        assert_eq!(unsupported(&sub), crate::aie_row::NO_BOUND);
        // A running sum of values of either sign has no relative bound in a fused kernel.
        let signed_sum = kernel(
            vec![RowOp::Reduce {
                op: RowReduce::Sum,
                input: FusedInput::Leaf(LeafId::new(0)),
            }],
            RowValue::Step(StepId::new(0)),
        );
        assert_eq!(unsupported(&signed_sum), crate::aie_row::NO_BOUND);
        // sqrt of a value that may be negative or zero.
        let sqrt = kernel(
            vec![point(
                FusedScalarOp::Math(MathOp::Sqrt),
                vec![FusedInput::Leaf(LeafId::new(0))],
            )],
            RowValue::Step(StepId::new(0)),
        );
        assert_eq!(unsupported(&sqrt), crate::aie_row::NO_BOUND);
        // A reduction other than sum and max, and a half-precision row.
        let product = KernelRequest::Row(RowSpec::ReduceLast {
            dt: Ty::F32,
            op: BinOp::Mul,
            cols: 4,
            init_bits: 1.0f32.to_bits(),
            numel: 3,
            workgroup: Workgroup::Narrow,
        });
        assert!(unsupported(&product).contains("sum or a max"));
        let half = KernelRequest::Row(RowSpec::ReduceLast {
            dt: Ty::BF16,
            op: BinOp::Add,
            cols: 4,
            init_bits: 0,
            numel: 3,
            workgroup: Workgroup::Narrow,
        });
        assert!(unsupported(&half).contains("F32"));
        // A transpose is a data movement, but not a gather.
        let transpose = KernelRequest::Movement(MovementSpec::new(
            Storage::Elements { carrier: Ty::F32 },
            vec![3, 2],
            MovementOp::Copy {
                source: vec![2, 3],
                from: crate::Layout::contiguous(&[2, 3]).permuted(&[1, 0]),
            },
        ));
        assert!(unsupported(&transpose).contains("gather"));
        // A gather of bf16 elements.
        let bf16 = KernelRequest::Movement(MovementSpec::new(
            Storage::Elements { carrier: Ty::BF16 },
            vec![3, 2],
            MovementOp::Gather {
                in_shape: vec![4, 2],
                axis: 0,
                index_numel: 3,
            },
        ));
        assert!(unsupported(&bf16).contains("F32 or I32"));
    }

    /// The schedule states its iteration space, bindings and contract, and its entry symbol is the AIE
    /// core's. Mutation: widen `accessed` past the element count or drop the `writes` flag of the output;
    /// the equalities below fail.
    #[test]
    fn the_aie_schedule_states_its_iteration_space_bindings_and_contract() {
        let binary =
            serialized_schedule(&dense_binary(BinOp::Add, &[2, 3]), &aie_limits()).unwrap();
        assert_eq!(binary.body.name, AIE_ENTRY);
        assert_eq!(
            binary.contract,
            AieOp::Binary(BinOp::Add).contract().unwrap()
        );
        assert_eq!(
            binary.accesses.as_ref(),
            [false, false, true].map(|writes| SerializedAccess {
                element: ElementKind::F32,
                writes,
                accessed: 6,
            })
        );
        assert!(binary.body.verify().is_ok());

        let unary =
            serialized_schedule(&dense_unary(FusedScalarOp::Tanh, 5), &aie_limits()).unwrap();
        assert_eq!(
            unary.accesses.iter().map(|a| a.writes).collect::<Vec<_>>(),
            [false, true]
        );
        assert!(unary.accesses.iter().all(|a| a.accessed == 5));
    }

    /// An op has an AIE schedule exactly when it has a numerical contract, and an op without one is a typed
    /// refusal that names the missing lowering, never a body under another op's contract.
    /// Mutation: give `round` a contract; the refusal row below turns `Ok`.
    #[test]
    fn an_op_without_a_contract_has_no_aie_schedule() {
        for (op, request) in admitted_requests(4) {
            assert!(op.contract().is_some(), "{op:?}");
            assert!(
                serialized_schedule(&request, &aie_limits()).is_ok(),
                "{op:?}"
            );
        }
        let without = [
            dense_binary(BinOp::BitAnd, &[4]),
            dense_binary(BinOp::Rem, &[4]),
            dense_unary(FusedScalarOp::Math(MathOp::Round), 4),
            dense_unary(FusedScalarOp::Math(MathOp::Sin), 4),
        ];
        for request in without {
            let error = serialized_schedule(&request, &aie_limits()).unwrap_err();
            let KernelGenError::Unsupported { request, reason } = error else {
                panic!("expected Unsupported, got {error:?}");
            };
            assert_eq!(request, "serialized_schedule");
            assert!(reason.contains("no proved lowering"), "{reason}");
        }
    }

    /// A launch with no threads is the serializer's refusal, surfaced as its own typed variant carrying the
    /// `SerializeError`, not folded into `Unsupported`. Mutation: map the serializer's error back to
    /// `unsupported(..)` in `serialized_schedule`; the match below fails.
    #[test]
    fn a_grid_the_serializer_refuses_is_its_own_typed_error() {
        let error =
            serialized_schedule(&dense_unary(FusedScalarOp::Tanh, 0), &aie_limits()).unwrap_err();
        let KernelGenError::Serialize { generator, source } = error else {
            panic!("expected Serialize, got {error:?}");
        };
        assert_eq!(generator, "serialized_schedule");
        assert!(
            matches!(
                source,
                poot_kernel_ir::serialize::SerializeError::EmptyGrid { .. }
            ),
            "{source:?}"
        );
    }

    /// What the AIE shape ABI cannot bind is refused before any body is built: a broadcast or strided
    /// operand, a folded launch, a non-F32 element, a view, another family, and an element count the launch
    /// cannot state. Mutation: delete the operand-shape check, the stride check or the `two_d` check; the
    /// matching row is admitted.
    #[test]
    fn a_request_the_aie_abi_cannot_bind_is_refused() {
        let refused = |request: KernelRequest, needle: &str| {
            let error = serialized_schedule(&request, &aie_limits()).unwrap_err();
            match error {
                KernelGenError::Unsupported { reason, .. } => {
                    assert!(
                        reason.contains(needle),
                        "{reason} does not mention {needle}"
                    )
                }
                other => panic!("expected Unsupported, got {other:?}"),
            }
        };
        let KernelRequest::Pointwise(base) = dense_binary(BinOp::Add, &[2, 3]) else {
            unreachable!()
        };
        let fold = Fold {
            numel: 6,
            two_d: false,
            width: 256,
        };
        let edited = |edit: &dyn Fn(&mut PointwiseSpec)| {
            let mut spec = base.clone();
            edit(&mut spec);
            KernelRequest::Pointwise(spec)
        };
        refused(
            edited(&|spec| {
                spec.leaves[0] = ViewOperand {
                    shape: vec![1, 3],
                    layout: Layout::contiguous(&[1, 3]),
                }
            }),
            "broadcast",
        );
        refused(
            edited(&|spec| {
                spec.leaves[0].layout = Layout {
                    strides: vec![1, 2],
                    offset: 0,
                }
            }),
            "strided",
        );
        refused(
            edited(&|spec| {
                spec.form = PointwiseForm::Float {
                    fold: Fold {
                        two_d: true,
                        ..fold
                    },
                }
            }),
            "2-D folded",
        );
        refused(
            edited(&|spec| spec.form = PointwiseForm::ExactI32 { fold }),
            "only F32",
        );
        let KernelRequest::Pointwise(mut view) = dense_unary(FusedScalarOp::Tanh, 6) else {
            unreachable!()
        };
        view.leaves[0].layout = Layout {
            strides: vec![2],
            offset: 0,
        };
        refused(KernelRequest::Pointwise(view), "strided");
        refused(
            KernelRequest::TopK(TopKSpec {
                e: 8,
                k: 2,
                numel: 4,
                workgroup: Workgroup::Narrow,
            }),
            "no AIE schedule",
        );
        refused(
            KernelRequest::ExpertGroup(ExpertGroupSpec {
                experts: 8,
                block: 16,
            }),
            "no AIE schedule",
        );
        let huge = dense_unary(FusedScalarOp::Tanh, u32::MAX as usize + 1);
        assert!(matches!(
            serialized_schedule(&huge, &aie_limits()),
            Err(KernelGenError::ExceedsBound { .. })
        ));
    }

    /// The finished body is measured against the limits. Mutation: drop the `Finished` reservation in
    /// `serialized_schedule`; the over-limit body comes back `Ok`.
    #[test]
    fn a_serialized_body_over_the_limits_is_refused() {
        let request = dense_binary(BinOp::Add, &[4]);
        let scheduled = serialized_schedule(&request, &aie_limits()).unwrap();
        let size = BodySize::of(&scheduled.body);
        let error =
            serialized_schedule(&request, &limits(size.instructions - 1, size.locals)).unwrap_err();
        assert!(
            matches!(
                error,
                KernelGenError::BodyLimit {
                    stage: BodyStage::Finished,
                    ..
                }
            ),
            "{error:?}"
        );
    }
}
