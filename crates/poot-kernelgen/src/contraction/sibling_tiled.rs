//! Horizontal and co-located tiled multi-projection sibling contractions
//! (`ContractionSpec::SiblingTiled`, POOT-1776 / POOT-1779 / POOT-1790).
//!
//! Supports two output modes over `Dense` (`Nk` in `F32`/`F16Packed`/`Bf16Packed`), `Packed` `Blocks(1)`,
//! or grouped `PackedIndexed` (`ExpertGrouping` with optional `act_row_divisor >= 1`) resident weights in
//! one tiled launch (`Schedule::RegisterTiled` or `Schedule::FragmentTiled`, `StagePipeline::Single`):
//!
//! - **Separate mode (`spec.combined.is_none()`)**: computes `S` (`2..=8`) independent `M > 1` projections
//!   of widths `ns[0..S]` sharing one activation (and optional `ExpertGrouping`). Column tiles across
//!   siblings execute consecutively inside each row block `m_tile`:
//!   `n_tiles_s = ceil(N_s / edge_n)`, `total_n_tiles = sum_s n_tiles_s`,
//!   `g = tile_offset + gy * x_groups + gx`, `m_tile = g / total_n_tiles`, `n_tile_global = g % total_n_tiles`.
//!   `A` staging, weight address arithmetic, weight decoding/rounding, `dot` multiplies, and `Opaque`
//!   fragment drain are emitted once and shared across all `S` siblings.
//!
//! - **Combined mode (`spec.combined.is_some()`)**: computes `S` (`2..=8`) equal-`N` co-located siblings
//!   simultaneously in every workgroup (`m_tile = g / n_tiles`, `local_n_tile = g % n_tiles`), staging `A`
//!   once per `K` round, staging `B_0..B_{S-1}` into `S` disjoint weight LDS tiles, loading `A` once per
//!   `kappa` step to feed `S` accumulators (`MicroTile::step_siblings`), draining all `S` accumulators
//!   sequentially through the shared `8 KiB` `Opaque` scratch when needed, and combining them in registers
//!   via `emit_combined_epilogue` before storing `[m_rows, N]` (in `F32`, `F16`, or `BF16`) with zero
//!   intermediate buffer traffic.

use poot_graph_ir::{FragmentDtype, MAX_SIBLINGS, MIN_SIBLINGS, OperandPrecision};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, IndexAxis, Local, Place, Rvalue, Statement, Terminator, Ty,
};
use poot_quant::WeightFormat;
use poot_target::{BufferStorage, DeviceCaps, FragmentLayout, LaneMap};

use super::dense::row_run_start;
use super::epilogue::{BoundEpilogue, Epilogue, emit_combined_epilogue};
use super::indexed::{RowExpert, emit_poison, emit_row_expert};
use super::tiled::{
    Dot, GridTile, LaneSlots, Rounds, RunSource, SCRATCH_ARRAY, SHARED_POOL_ARRAY, StagedWrite,
    TiledExtents, TiledLaunch, TiledWeight, barrier, combined_lds_bytes, combined_workgroup_locals,
    emit_grouped_row, emit_run_slots, emit_run_slots_with_divisor, goto, lds_bytes, split_reads,
    split_reads_for_pipeline, stage_activation_round, stage_weight_round, thread_index,
    workgroup_locals, write_staged, zero_init_crossing_locals,
};
use super::{Schedule, StagedWeight};
use crate::KernelGenError;
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, WeightLayout, elem, guard, ld, local, slice_dtype};
use crate::microtile::{Coord, MicroTile, ScratchLds, StagePipeline, Staged};
use crate::packed::{PackedSiblingPlan, PieceAlignment, TiledPackedRun};
use crate::precision::{ProductRead, store_value, stored_ty};

mod helpers;
use helpers::{
    emit_sibling_dispatch, mark_defs_mutable, split_weight_loads, substitute_weight_params,
};

const GENERATOR: &str = "sibling_tiled";

/// Metadata word indices for [`SiblingTiledSpec`]:
/// `[K, m_rows, x_groups, tile_offset, tile_end]` for `Dense`/`Packed`, extended with
/// `[positions, experts, slab_0_src_0.., ..., slab_{S-1}_src_0..]` for `PackedIndexed`.
pub(crate) const META_K: usize = 0;
pub(crate) const META_M_ROWS: usize = 1;
pub(crate) const META_X_GROUPS: usize = 2;
pub(crate) const META_TILE_OFFSET: usize = 3;
pub(crate) const META_TILE_END: usize = 4;
pub(crate) const META_POSITIONS: usize = 5;
pub(crate) const META_EXPERTS: usize = 6;
pub(crate) const META_SLAB_WORDS_START: usize = 7;

/// Shared weight family across all siblings of a [`SiblingTiledSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiblingTiledWeights {
    /// Each sibling has one `[N_s, K]` dense weight in `BufferStorage` (`f32()`, `f16_packed()`, or `bf16_packed()`).
    Dense(BufferStorage),
    /// Each sibling has its own resident `Blocks(1)` packed weight source buffer(s) in `WeightFormat`.
    Packed(WeightFormat),
    /// Each sibling has its own expert-stacked packed weight source buffer(s) in `WeightFormat` over
    /// `experts` slabs, indexed via a shared [`poot_graph_ir::ExpertGrouping`] buffer with activation
    /// row repeat factor `act_row_divisor >= 1` (`m` reads `x[m / act_row_divisor, :]`).
    PackedIndexed {
        /// Shared packed format across all siblings.
        format: WeightFormat,
        /// Number of experts stacked in every sibling's table (`0..experts`).
        experts: usize,
        /// Number of consecutive routed output rows sharing each activation row (`>= 1`).
        act_row_divisor: usize,
    },
}

impl SiblingTiledWeights {
    /// Staged weight representation for tiling selection and register-budget accounting.
    pub fn staged(self) -> StagedWeight {
        match self {
            Self::Dense(storage) => StagedWeight::of_dense(storage),
            Self::Packed(format) | Self::PackedIndexed { format, .. } => {
                StagedWeight::Packed(format)
            }
        }
    }
}

/// Request specification for [`crate::ContractionSpec::SiblingTiled`].
///
/// Parameter binding order matches `Planner` and `check_param_elements`:
/// - `Dense`/`Packed`: `[activation, W_0.., ..., W_{S-1}.., extras.., metadata, side_out_1.., out_0]`
/// - `PackedIndexed`: `[activation, W_0.., ..., W_{S-1}.., groups, extras.., metadata, side_out_1.., out_0]`
///
/// In `Combined` mode, `side_out_1..` is empty and only `out_0` is written.
#[derive(Clone)]
pub struct SiblingTiledSpec {
    /// Shared dense (`Nk`) storage, `Blocks(1)` packed format, or grouped `PackedIndexed` format.
    pub weights: SiblingTiledWeights,
    /// Shared tiled loop schedule (`Schedule::RegisterTiled` or `Schedule::FragmentTiled`, `StagePipeline::Single`).
    pub schedule: Schedule,
    /// Shared contraction reduction length `K`.
    pub k: usize,
    /// Flattened leading row count `M >= 1` (routed output rows `M` for `PackedIndexed`).
    pub m_rows: usize,
    /// Per-sibling output width `N_s` (`2..=8` siblings, each `>= 1`; all equal when `combined.is_some()`).
    pub ns: Vec<usize>,
    /// Optional per-sibling pointwise epilogue in `Separate` mode (`epilogues.len() == ns.len()` when
    /// `combined.is_none()`, empty when `combined.is_some()`).
    pub epilogues: Vec<Option<Epilogue>>,
    /// Co-located multi-accumulator pointwise epilogue in `Combined` mode (`None` for `Separate` mode).
    pub combined: Option<Epilogue>,
    /// How the activation and weights are read (`Exact` or `Narrow(FragmentDtype)`).
    pub precision: OperandPrecision,
    /// Fragment dtype the activation buffer holds when stored narrow; `None` for an `F32` activation.
    pub activation_stored: Option<FragmentDtype>,
    /// Total threads `[x, y, z]` for this dispatch.
    pub grid: [u32; 3],
    /// Metadata words: `[K, m_rows, x_groups, tile_offset, tile_end]` (plus `[positions, experts, slab_words..]`
    /// for `PackedIndexed`).
    pub meta: Vec<u32>,
}

impl std::hash::Hash for SiblingTiledSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.weights.hash(state);
        self.schedule.hash(state);
        self.k.hash(state);
        self.m_rows.hash(state);
        self.ns.hash(state);
        self.epilogues.hash(state);
        if let Some(combined) = &self.combined {
            true.hash(state);
            combined.hash(state);
        }
        self.precision.hash(state);
        self.activation_stored.hash(state);
        self.grid.hash(state);
        self.meta.hash(state);
    }
}

impl std::fmt::Debug for SiblingTiledSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("SiblingTiledSpec");
        s.field("weights", &self.weights)
            .field("schedule", &self.schedule)
            .field("k", &self.k)
            .field("m_rows", &self.m_rows)
            .field("ns", &self.ns)
            .field("epilogues", &self.epilogues);
        if self.combined.is_some() {
            s.field("combined", &self.combined);
        }
        s.field("precision", &self.precision)
            .field("activation_stored", &self.activation_stored)
            .field("grid", &self.grid)
            .field("meta", &self.meta)
            .finish()
    }
}

enum WeightPlan {
    Dense {
        lane: WeightLane,
        word_aligned: bool,
        word_align: usize,
        direct_packed_words: bool,
    },
    Packed {
        plan: Box<PackedSiblingPlan>,
        indexed: bool,
        slab_align_bits: Vec<u32>,
    },
}

impl WeightPlan {
    fn sources_per_sibling(&self) -> usize {
        match self {
            Self::Dense { .. } => 1,
            Self::Packed { plan, .. } => plan.sources_per_sibling(),
        }
    }

    fn push_sibling_params(&self, params: &mut Vec<poot_kernel_ir::LocalDecl>) {
        match self {
            Self::Dense { lane, .. } => params.push(lane.param()),
            Self::Packed { plan, .. } => {
                for _ in 0..plan.sources_per_sibling() {
                    params.push(ld(slice_dtype(Ty::U32, false), false));
                }
            }
        }
    }

    fn constant_tables(&self) -> Vec<poot_kernel_ir::ConstantTableDecl> {
        match self {
            Self::Dense { .. } => Vec::new(),
            Self::Packed { plan, .. } => plan.constant_tables(),
        }
    }
}

#[derive(Clone, Copy)]
struct GroupedSetup {
    groups: Local,
    positions: Local,
    last_position: Local,
    poison: Local,
    occupied: Local,
}

/// Generate the KIR [`Body`] for a [`SiblingTiledSpec`].
pub(crate) fn sibling_tiled_contraction(
    name: &str,
    spec: &SiblingTiledSpec,
    caps: &DeviceCaps,
) -> Result<Body, KernelGenError> {
    if spec.k == 0 {
        return Err(KernelGenError::BelowMinimum {
            generator: GENERATOR,
            what: "k".to_string(),
            value: 0,
            min: 1,
        });
    }
    if spec.m_rows == 0 {
        return Err(KernelGenError::BelowMinimum {
            generator: GENERATOR,
            what: "m_rows".to_string(),
            value: 0,
            min: 1,
        });
    }
    let siblings = spec.ns.len();
    if !(MIN_SIBLINGS..=MAX_SIBLINGS).contains(&siblings) {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "a sibling tiled contraction needs 2..=8 siblings",
        });
    }
    for &n_s in &spec.ns {
        if n_s == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "n".to_string(),
                value: 0,
                min: 1,
            });
        }
    }
    if let Some(combined_ep) = &spec.combined {
        if !spec.epilogues.is_empty() {
            return Err(KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "a combined sibling tiled contraction must not carry per-sibling separate epilogues",
            });
        }
        let n_0 = spec.ns[0];
        if spec.ns.iter().any(|&n_s| n_s != n_0) {
            return Err(KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "a combined sibling tiled contraction requires equal N across all siblings",
            });
        }
        combined_ep.require_f32(GENERATOR)?;
        combined_ep.check_siblings(siblings, GENERATOR)?;
    } else if spec.epilogues.len() != siblings {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "a separate sibling tiled contraction needs matching epilogue slots for 2..=8 siblings",
        });
    }
    if matches!(
        spec.schedule,
        Schedule::FragmentTiled {
            pipeline: StagePipeline::DoubleAsync,
            ..
        }
    ) {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "sibling tiled contractions use single-stage LDS staging",
        });
    }
    if matches!(spec.precision, OperandPrecision::QuantizedActivation(_)) {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "sibling tiled contractions do not support quantized Q8_1 activations",
        });
    }
    if spec.activation_stored.is_some() && spec.precision.fragment_dtype() != spec.activation_stored
    {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "narrow stored activation must match the narrowed fragment dtype",
        });
    }
    let indexed_opts = match spec.weights {
        SiblingTiledWeights::PackedIndexed {
            experts,
            act_row_divisor,
            ..
        } => {
            if experts == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator: GENERATOR,
                    what: "experts".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            if act_row_divisor == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator: GENERATOR,
                    what: "act_row_divisor".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            if !spec.m_rows.is_multiple_of(act_row_divisor) {
                return Err(KernelGenError::NotDivisible {
                    generator: GENERATOR,
                    dim: "m_rows by act_row_divisor".to_string(),
                    value: spec.m_rows,
                    divisor: act_row_divisor,
                });
            }
            Some((experts, act_row_divisor))
        }
        SiblingTiledWeights::Dense(_) | SiblingTiledWeights::Packed(_) => None,
    };

    let launch = TiledLaunch::of(
        spec.schedule,
        WeightLayout::Nk,
        spec.precision,
        TiledExtents {
            k: spec.k,
            out_per_block: 1,
            split_k: 1,
        },
        caps.lds_bytes,
    )?;
    let required_lds = if spec.combined.is_some() {
        combined_lds_bytes(launch.shape, siblings)
    } else {
        lds_bytes(launch.shape)
    };
    if required_lds > caps.lds_bytes as usize {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "workgroup LDS bytes for sibling tiled contraction".to_string(),
            value: required_lds,
            bound: caps.lds_bytes as usize,
        });
    }

    let conversions = caps.rounding_conversions;
    let combined_lanes: Vec<Option<WeightLane>> = match &spec.combined {
        Some(ep) => ep.lanes(GENERATOR)?,
        None => Vec::new(),
    };
    let mut per_sibling_lanes: Vec<Vec<Option<WeightLane>>> = Vec::with_capacity(siblings);
    if spec.combined.is_none() {
        for epilogue in &spec.epilogues {
            if let Some(ep) = epilogue {
                ep.require_f32(GENERATOR)?;
                ep.check_siblings(1, GENERATOR)?;
                per_sibling_lanes.push(ep.lanes(GENERATOR)?);
            } else {
                per_sibling_lanes.push(Vec::new());
            }
        }
    }

    let (weight_plan, read) = match spec.weights {
        SiblingTiledWeights::Dense(storage) => {
            let lane = WeightLane::of(GENERATOR, storage)?;
            let read = ProductRead {
                activation_stored: spec.activation_stored,
                ..ProductRead::dense(spec.precision, lane, conversions)
            };
            let rows_aligned = spec.k.is_multiple_of(lane.per_word());
            let word_aligned = rows_aligned && launch.run().is_multiple_of(lane.per_word());
            let word_align = if word_aligned {
                let k_words = spec.k / lane.per_word();
                let run_words = launch.run() / lane.per_word();
                let k_pow = 1usize << k_words.trailing_zeros().min(2);
                let run_pow = 1usize << run_words.trailing_zeros().min(2);
                k_pow.min(run_pow)
            } else {
                1
            };
            let direct_packed_words = launch.packed_lds()
                && launch.whole_rounds()
                && word_aligned
                && lane.per_word() == 2
                && matches!(
                    launch.micro(),
                    MicroTile::Fragment(tile) if read.weight_stored == Some(tile.dtype)
                );
            (
                WeightPlan::Dense {
                    lane,
                    word_aligned,
                    word_align,
                    direct_packed_words,
                },
                read,
            )
        }
        SiblingTiledWeights::Packed(format) => {
            let plan = PackedSiblingPlan::of(format, spec.k, conversions)?;
            let read = ProductRead {
                activation_stored: spec.activation_stored,
                ..ProductRead::decoded(spec.precision, conversions)
            };
            (
                WeightPlan::Packed {
                    plan: Box::new(plan),
                    indexed: false,
                    slab_align_bits: Vec::new(),
                },
                read,
            )
        }
        SiblingTiledWeights::PackedIndexed { format, .. } => {
            let plan = PackedSiblingPlan::of(format, spec.k, conversions)?;
            let sources_per = plan.sources_per_sibling();
            let min_meta = META_SLAB_WORDS_START + siblings * sources_per;
            if spec.meta.len() < min_meta {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "indexed sibling tiled metadata requires [K, m_rows, x_groups, tile_offset, tile_end, positions, experts, slab_words..]",
                });
            }
            let mut slab_align_bits = Vec::with_capacity(sources_per);
            for src in 0..sources_per {
                let mut min_align = 128u32;
                for s in 0..siblings {
                    let stride = spec.meta[META_SLAB_WORDS_START + s * sources_per + src];
                    let align = if stride == 0 {
                        32
                    } else {
                        PieceAlignment::slab_align_bits(stride)
                    };
                    min_align = min_align.min(align);
                }
                slab_align_bits.push(min_align);
            }
            let read = ProductRead {
                activation_stored: spec.activation_stored,
                ..ProductRead::decoded(spec.precision, conversions)
            };
            (
                WeightPlan::Packed {
                    plan: Box::new(plan),
                    indexed: true,
                    slab_align_bits,
                },
                read,
            )
        }
    };
    if indexed_opts.is_none() && spec.meta.len() < 5 {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "sibling tiled metadata requires [K, m_rows, x_groups, tile_offset, tile_end]",
        });
    }

    // Build parameter list:
    // - Dense / Packed: [Unit, activation, W_0.., ..., W_{S-1}.., extras.., metadata, side_out_1.., out_0]
    // - PackedIndexed: [Unit, activation, W_0.., ..., W_{S-1}.., groups, extras.., metadata, side_out_1.., out_0]
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(stored_ty(spec.activation_stored), false), false),
    ];
    let activation = local(1);
    let sources_per_sibling = weight_plan.sources_per_sibling();
    let mut sibling_weight_params: Vec<Vec<Local>> = Vec::with_capacity(siblings);
    for _ in 0..siblings {
        let start = params.len() as u32;
        weight_plan.push_sibling_params(&mut params);
        let end = params.len() as u32;
        sibling_weight_params.push((start..end).map(local).collect());
    }
    let groups_param = indexed_opts.map(|_| {
        let grp = local(params.len() as u32);
        params.push(ld(slice_dtype(Ty::I32, false), false));
        grp
    });

    let mut combined_leaf_locals: Vec<Local> = Vec::new();
    let mut sibling_leaf_locals: Vec<Vec<Local>> = Vec::new();
    if let Some(combined_ep) = &spec.combined {
        let start = params.len() as u32;
        params.extend(
            combined_lanes
                .iter()
                .map(|&lane| combined_ep.leaf_param(lane)),
        );
        let end = params.len() as u32;
        combined_leaf_locals.extend((start..end).map(local));
    } else {
        sibling_leaf_locals.reserve(siblings);
        for (epilogue, lanes) in spec.epilogues.iter().zip(&per_sibling_lanes) {
            let start = params.len() as u32;
            if let Some(ep) = epilogue {
                params.extend(lanes.iter().map(|&lane| ep.leaf_param(lane)));
            }
            let end = params.len() as u32;
            sibling_leaf_locals.push((start..end).map(local).collect());
        }
    }

    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));

    let mut sibling_outs: Vec<Local> = Vec::new();
    let combined_out = if let Some(combined_ep) = &spec.combined {
        let store = combined_ep.store();
        let out = local(params.len() as u32);
        params.push(ld(slice_dtype(stored_ty(store), true), true));
        Some(out)
    } else {
        sibling_outs = vec![local(0); siblings];
        for s in 1..siblings {
            let store = spec.epilogues[s].as_ref().and_then(Epilogue::store);
            sibling_outs[s] = local(params.len() as u32);
            params.push(ld(slice_dtype(stored_ty(store), true), true));
        }
        let store_0 = spec.epilogues[0].as_ref().and_then(Epilogue::store);
        sibling_outs[0] = local(params.len() as u32);
        params.push(ld(slice_dtype(stored_ty(store_0), true), true));
        None
    };
    let n_inputs = (params.len() - 1) as u32;

    let shape = launch.shape;
    let (owners, micro) = (shape.owners, shape.micro);
    let [a_tile, b_tile] = shape.tiles();
    let lane_count = shape.lane_count();
    let (edge_m, edge_n) = micro.output_tile(owners.0, owners.1);

    let mut col_tile_offsets = Vec::with_capacity(siblings + 1);
    col_tile_offsets.push(0usize);
    let mut total_n_tiles = 0usize;
    if spec.combined.is_some() {
        total_n_tiles = spec.ns[0].div_ceil(edge_n);
    } else {
        for &n_s in &spec.ns {
            let n_tiles_s = n_s.div_ceil(edge_n);
            total_n_tiles = total_n_tiles.checked_add(n_tiles_s).ok_or_else(|| {
                KernelGenError::ExceedsBound {
                    generator: GENERATOR,
                    what: "total sibling column tiles".to_string(),
                    value: usize::MAX,
                    bound: u32::MAX as usize,
                }
            })?;
            col_tile_offsets.push(total_n_tiles);
        }
    }

    let scratch = if launch.alias_pool() {
        Some(ScratchLds::u32(SHARED_POOL_ARRAY))
    } else if micro.needs_spill() {
        Some(ScratchLds::f32(if spec.combined.is_some() {
            (1 + siblings) as u8
        } else {
            SCRATCH_ARRAY
        }))
    } else {
        None
    };

    let mut al = Alloc::new(params);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let l = al.add(Ty::Usize, false);
    let kt = al.add(Ty::Usize, true);
    let b_slab = al.add(Ty::Usize, true);

    // --- SETUP: decode tile coordinates, optional ExpertGrouping indirection, and run slots ---
    let mut setup = Emit::new(&mut al);
    let k_local = emit_read_meta(&mut setup, metadata, META_K);
    let m_rows_local = emit_read_meta(&mut setup, metadata, META_M_ROWS);
    let x_groups = emit_read_meta(&mut setup, metadata, META_X_GROUPS);
    let tile_offset = emit_read_meta(&mut setup, metadata, META_TILE_OFFSET);
    let tile_end = emit_read_meta(&mut setup, metadata, META_TILE_END);

    let gy_x = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(gy), copy(x_groups));
    let g_rel = bin(&mut setup, Ty::Usize, BinOp::Add, copy(gy_x), copy(gx));
    let g = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Add,
        copy(g_rel),
        copy(tile_offset),
    );
    let in_tile_range = bin(&mut setup, Ty::Bool, BinOp::Lt, copy(g), copy(tile_end));

    let m_tile = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(g),
        cu(total_n_tiles),
    );
    let n_tile_global = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Rem,
        copy(g),
        cu(total_n_tiles),
    );

    let (sibling_id_opt, sib_n, local_n_tile) = if spec.combined.is_some() {
        let sib_n = setup.let_(Ty::Usize, Rvalue::Use(cu(spec.ns[0])));
        (None, sib_n, n_tile_global)
    } else {
        // Branch-free uniform selection of (sibling_id, sib_n, col_offset) from compile-time col_tile_offsets.
        let mut sibling_id = setup.let_(Ty::Usize, Rvalue::Use(cu(siblings - 1)));
        let mut sib_n = setup.let_(Ty::Usize, Rvalue::Use(cu(spec.ns[siblings - 1])));
        let mut col_offset = setup.let_(Ty::Usize, Rvalue::Use(cu(col_tile_offsets[siblings - 1])));
        for s in (0..(siblings - 1)).rev() {
            let in_s = bin(
                &mut setup,
                Ty::Bool,
                BinOp::Lt,
                copy(n_tile_global),
                cu(col_tile_offsets[s + 1]),
            );
            sibling_id = setup.let_(
                Ty::Usize,
                Rvalue::Select {
                    condition: copy(in_s),
                    if_true: cu(s),
                    if_false: copy(sibling_id),
                },
            );
            sib_n = setup.let_(
                Ty::Usize,
                Rvalue::Select {
                    condition: copy(in_s),
                    if_true: cu(spec.ns[s]),
                    if_false: copy(sib_n),
                },
            );
            col_offset = setup.let_(
                Ty::Usize,
                Rvalue::Select {
                    condition: copy(in_s),
                    if_true: cu(col_tile_offsets[s]),
                    if_false: copy(col_offset),
                },
            );
        }
        let local_n_tile = bin(
            &mut setup,
            Ty::Usize,
            BinOp::Sub,
            copy(n_tile_global),
            copy(col_offset),
        );
        (Some(sibling_id), sib_n, local_n_tile)
    };

    let row_base = bin(&mut setup, Ty::Usize, BinOp::Mul, copy(m_tile), cu(edge_m));
    let col_base = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Mul,
        copy(local_n_tile),
        cu(edge_n),
    );
    let max_row = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(m_rows_local), cu(1));
    let max_weight_row = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(sib_n), cu(1));
    let last_run = (!launch.whole_rounds).then(|| {
        bin(
            &mut setup,
            Ty::Usize,
            BinOp::Sub,
            copy(k_local),
            cu(launch.run),
        )
    });
    let padded_k = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Add,
        copy(k_local),
        cu(shape.depth - 1),
    );
    let kt_count = bin(
        &mut setup,
        Ty::Usize,
        BinOp::Div,
        copy(padded_k),
        cu(shape.depth),
    );
    let last_round = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(kt_count), cu(1));
    let zero_local = setup.let_(Ty::Usize, Rvalue::Use(cu(0)));
    let one_local = setup.let_(Ty::Usize, Rvalue::Use(cu(1)));

    let mut step_state: Vec<Local> = Vec::new();
    let (grouped_setup, max_act_row, act_row_divisor) = match (groups_param, indexed_opts) {
        (Some(groups), Some((_, act_row_divisor))) => {
            let positions = emit_read_meta(&mut setup, metadata, META_POSITIONS);
            let experts_local = emit_read_meta(&mut setup, metadata, META_EXPERTS);
            let last_position = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(positions), cu(1));
            let tiles_row = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Div,
                copy(positions),
                cu(edge_m),
            );
            let last_tile = bin(&mut setup, Ty::Usize, BinOp::Sub, copy(tiles_row), cu(1));
            let clamped_tile = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(m_tile),
                copy(last_tile),
            );
            let expert_at = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Add,
                copy(positions),
                copy(clamped_tile),
            );
            let RowExpert { expert, valid } =
                emit_row_expert(&mut setup, groups, expert_at, experts_local);
            let poison = emit_poison(&mut setup, valid);
            let head_at = bin(
                &mut setup,
                Ty::Usize,
                BinOp::Min,
                copy(row_base),
                copy(last_position),
            );
            let head_row = emit_grouped_row(&mut setup, groups, head_at);
            let real_tile = bin(
                &mut setup,
                Ty::Bool,
                BinOp::Lt,
                copy(head_row),
                copy(m_rows_local),
            );
            let occupied = bin(
                &mut setup,
                Ty::Bool,
                BinOp::BitAnd,
                copy(in_tile_range),
                copy(real_tile),
            );

            for src in 0..sources_per_sibling {
                let stride = match sibling_id_opt {
                    None => emit_read_meta(&mut setup, metadata, META_SLAB_WORDS_START + src),
                    Some(sibling_id) => {
                        let first_word = spec.meta[META_SLAB_WORDS_START + src];
                        let all_equal = (1..siblings).all(|s| {
                            spec.meta[META_SLAB_WORDS_START + s * sources_per_sibling + src]
                                == first_word
                        });
                        if all_equal {
                            emit_read_meta(&mut setup, metadata, META_SLAB_WORDS_START + src)
                        } else {
                            let mut sel = emit_read_meta(
                                &mut setup,
                                metadata,
                                META_SLAB_WORDS_START + (siblings - 1) * sources_per_sibling + src,
                            );
                            for s in (0..(siblings - 1)).rev() {
                                let is_s =
                                    bin(&mut setup, Ty::Bool, BinOp::Eq, copy(sibling_id), cu(s));
                                let s_stride = emit_read_meta(
                                    &mut setup,
                                    metadata,
                                    META_SLAB_WORDS_START + s * sources_per_sibling + src,
                                );
                                sel = setup.let_(
                                    Ty::Usize,
                                    Rvalue::Select {
                                        condition: copy(is_s),
                                        if_true: copy(s_stride),
                                        if_false: copy(sel),
                                    },
                                );
                            }
                            sel
                        }
                    }
                };
                step_state.push(bin(
                    &mut setup,
                    Ty::Usize,
                    BinOp::Mul,
                    copy(expert),
                    copy(stride),
                ));
            }

            let max_act_row = if act_row_divisor > 1 {
                let act_rows = bin(
                    &mut setup,
                    Ty::Usize,
                    BinOp::Div,
                    copy(m_rows_local),
                    cu(act_row_divisor),
                );
                bin(&mut setup, Ty::Usize, BinOp::Sub, copy(act_rows), cu(1))
            } else {
                max_row
            };
            (
                Some(GroupedSetup {
                    groups,
                    positions,
                    last_position,
                    poison,
                    occupied,
                }),
                max_act_row,
                act_row_divisor,
            )
        }
        _ => (None, max_row, 1usize),
    };

    let tile = GridTile {
        k: k_local,
        out_per_block: sib_n,
        m_per_block: m_rows_local,
        rows: m_rows_local,
        blocks: one_local,
        weight_rows: sib_n,
        max_weight_row,
        max_row,
        last_run,
        tiles_row: one_local,
        kt_count,
        last_round,
        block: zero_local,
        tile_row: m_tile,
        row_base,
        col_base,
        block_row0: zero_local,
        block_weight_row0: zero_local,
        split: None,
    };

    let geometry = micro.geometry(&mut setup, l, owners.0, owners.1);
    let lanes = LaneSlots { l, launch, b_slab };
    let b_word_offset = if launch.uses_shared_pool() {
        a_tile.len / 2
    } else {
        0
    };
    let row_map = grouped_setup.map(|grp| (grp.groups, grp.last_position));
    let a_runs = emit_run_slots_with_divisor(
        &mut setup,
        lanes,
        a_tile,
        0,
        launch.a_stage_run(read.activation_stored.is_some()),
        RunSource {
            edge: edge_m,
            base: tile.row_base,
            row0: zero_local,
            max_row: max_act_row,
            row_stride: Some(tile.k),
            row_map,
        },
        act_row_divisor,
    );
    let b_slots = emit_run_slots(
        &mut setup,
        lanes,
        b_tile,
        b_word_offset,
        launch.b_stage_run(read.weight_stored.is_some()),
        RunSource {
            edge: edge_n,
            base: tile.col_base,
            row0: zero_local,
            max_row: tile.max_weight_row,
            row_stride: None,
            row_map: None,
        },
    );

    let mut setup_statements = setup.take();

    let mut combined_accs = Vec::new();
    let mut single_acc = None;
    if spec.combined.is_some() {
        combined_accs.reserve(siblings);
        for _ in 0..siblings {
            combined_accs.push(micro.accumulator(&mut al));
        }
    } else {
        single_acc = Some(micro.accumulator(&mut al));
    }

    let mut setup_tail = Emit::new(&mut al);
    if spec.combined.is_some() {
        for acc in &mut combined_accs {
            micro.zero(&mut setup_tail, acc);
        }
    } else if let Some(acc) = &mut single_acc {
        micro.zero(&mut setup_tail, acc);
    }
    setup_tail.assign(Place::local(kt), Rvalue::Use(cu(0)));
    setup_statements.extend(setup_tail.take());

    let rounds = Rounds {
        launch,
        tile,
        read,
        activation,
        a_runs,
        b_slots,
        a_async: None,
        b_async: None,
        a_async_slots: Vec::new(),
        b_async_slots: Vec::new(),
        b_slab,
        step_state,
    };

    // Helper to stage one round of B for sibling `s`'s weight parameter list.
    let stage_b_for =
        |al: &mut Alloc, s: usize, round: Local| -> (Vec<Statement>, Vec<StagedWrite>) {
            let mut e = Emit::new(al);
            let w_params = &sibling_weight_params[s];
            let writes = match &weight_plan {
                WeightPlan::Dense {
                    word_align,
                    direct_packed_words: true,
                    ..
                } => {
                    let mut weight = TiledWeight::PackedWords {
                        weight: w_params[0],
                        word_align: *word_align,
                    };
                    stage_weight_round(&rounds, &mut weight, &mut e, round)
                }
                WeightPlan::Dense {
                    lane,
                    word_aligned,
                    word_align,
                    direct_packed_words: false,
                } => {
                    let weight_buf = w_params[0];
                    let lane = *lane;
                    let word_aligned = *word_aligned;
                    let word_align = *word_align;
                    let mut run = |e: &mut Emit,
                                   _step: &[Local],
                                   row: Local,
                                   k0: Local,
                                   count: usize,
                                   k: Local,
                                   _weight_rows: Local| {
                        let first = row_run_start(e, row, k0, k);
                        lane.emit_run_aligned(
                            e,
                            conversions,
                            weight_buf,
                            first,
                            count,
                            crate::helpers::RunAlign {
                                word_aligned,
                                word_align,
                            },
                        )
                    };
                    let mut weight = TiledWeight::Rows(&mut run);
                    stage_weight_round(&rounds, &mut weight, &mut e, round)
                }
                WeightPlan::Packed {
                    plan,
                    indexed: false,
                    ..
                } => {
                    let mut run = |e: &mut Emit,
                                   _step: &[Local],
                                   row: Local,
                                   k0: Local,
                                   count: usize,
                                   k: Local,
                                   weight_rows: Local| {
                        plan.emit_tiled_run(
                            e,
                            w_params,
                            TiledPackedRun {
                                row,
                                k0,
                                count,
                                k,
                                weight_rows,
                            },
                        )
                    };
                    let mut weight = TiledWeight::Rows(&mut run);
                    stage_weight_round(&rounds, &mut weight, &mut e, round)
                }
                WeightPlan::Packed {
                    plan,
                    indexed: true,
                    slab_align_bits,
                } => {
                    let mut run = |e: &mut Emit,
                                   step: &[Local],
                                   row: Local,
                                   k0: Local,
                                   count: usize,
                                   k: Local,
                                   weight_rows: Local| {
                        plan.emit_tiled_indexed_run(
                            e,
                            w_params,
                            step,
                            slab_align_bits,
                            TiledPackedRun {
                                row,
                                k0,
                                count,
                                k,
                                weight_rows,
                            },
                        )
                    };
                    let mut weight = TiledWeight::Rows(&mut run);
                    stage_weight_round(&rounds, &mut weight, &mut e, round)
                }
            };
            (e.take(), writes)
        };

    // Start assembling basic blocks:
    // 0: GroupX, 1: GroupY, 2: LocalX, 3: SETUP, 4+: pipeline, post_loop, drain, stores, return.
    let mut blocks = vec![
        thread_index(gx, IndexAxis::GroupX, 1),
        thread_index(gy, IndexAxis::GroupY, 2),
        thread_index(l, IndexAxis::LocalX, 3),
        BasicBlock {
            statements: setup_statements,
            terminator: goto(4),
        },
    ];

    if let Some(combined_ep) = &spec.combined {
        let out_0 = combined_out.expect("combined mode has one output");
        let n_0 = spec.ns[0];
        let (staged_a, staged_bs): (Staged, Vec<Staged>) = if shape.alias_scratch {
            let a = Staged::x_major_packed_u32(SHARED_POOL_ARRAY, 0, a_tile.stride);
            let bs = (0..siblings)
                .map(|s| {
                    Staged::x_major_packed_u32(
                        SHARED_POOL_ARRAY,
                        (a_tile.len / 2) + s * (b_tile.len / 2),
                        b_tile.stride,
                    )
                })
                .collect();
            (a, bs)
        } else if launch.packed_lds() {
            let a = Staged::x_major_packed_u32(0, 0, a_tile.stride);
            let bs = (0..siblings)
                .map(|s| Staged::x_major_packed_u32((1 + s) as u8, 0, b_tile.stride))
                .collect();
            (a, bs)
        } else {
            let a = Staged {
                array: 0,
                offset: 0,
                dynamic_offset: None,
                stride: a_tile.stride,
                major: a_tile.major,
                packed_u32: false,
            };
            let bs = (0..siblings)
                .map(|s| Staged {
                    array: (1 + s) as u8,
                    offset: 0,
                    dynamic_offset: None,
                    stride: b_tile.stride,
                    major: b_tile.major,
                    packed_u32: false,
                })
                .collect();
            (a, bs)
        };

        let stage_combined_round =
            |al: &mut Alloc, round: Local| -> (Vec<Statement>, Vec<StagedWrite>) {
                let mut a_e = Emit::new(al);
                let mut writes = stage_activation_round(&rounds, &mut a_e, round);
                let mut stmts = a_e.take();
                for s in 0..siblings {
                    let (b_stmts, b_writes) = stage_b_for(al, s, round);
                    stmts.extend(b_stmts);
                    if launch.uses_shared_pool() {
                        if s == 0 {
                            writes.extend(b_writes);
                        } else {
                            let delta = s * (b_tile.len / 2);
                            let mut off_e = Emit::new(al);
                            for (_, slot, val) in b_writes {
                                let shifted =
                                    bin(&mut off_e, Ty::Usize, BinOp::Add, copy(slot), cu(delta));
                                writes.push((SHARED_POOL_ARRAY, shifted, val));
                            }
                            stmts.extend(off_e.take());
                        }
                    } else {
                        let arr = (1 + s) as u8;
                        for (_, slot, val) in b_writes {
                            writes.push((arr, slot, val));
                        }
                    }
                }
                (stmts, writes)
            };

        let post_loop: u32 = 10;
        let is_nvptx_fragment = matches!(
            shape.micro,
            MicroTile::Fragment(ft)
                if ft.layout == FragmentLayout::Declared(LaneMap::NvptxM16N8K16)
        );
        let ahead = al.add(Ty::Usize, true);
        if is_nvptx_fragment {
            let has_next = al.add(Ty::Bool, true);
            let (loop_stmts, loop_writes) = stage_combined_round(&mut al, ahead);
            let (issue, consume) = split_reads_for_pipeline(loop_stmts);
            let init_crossing = zero_init_crossing_locals(&mut al, &issue, &consume, &loop_writes);

            let (pro_stmts, pro_writes) = stage_combined_round(&mut al, kt);
            let mut pro_e = Emit::new(&mut al);
            for stmt in init_crossing {
                pro_e.push(stmt);
            }
            for stmt in pro_stmts {
                pro_e.push(stmt);
            }
            write_staged(&mut pro_e, &pro_writes);
            blocks.push(BasicBlock {
                statements: pro_e.take(),
                terminator: barrier(5),
            });

            let mut prefetch_e = Emit::new(&mut al);
            let next = bin(&mut prefetch_e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
            prefetch_e.assign(Place::local(ahead), Rvalue::Use(copy(next)));
            let more = bin(
                &mut prefetch_e,
                Ty::Bool,
                BinOp::Lt,
                copy(ahead),
                copy(tile.kt_count),
            );
            prefetch_e.assign(Place::local(has_next), Rvalue::Use(copy(more)));
            blocks.push(BasicBlock {
                statements: prefetch_e.take(),
                terminator: guard(has_next, 7, 6),
            });

            blocks.push(BasicBlock {
                statements: issue,
                terminator: goto(7),
            });

            let mut dot_e = Emit::new(&mut al);
            dot_e.push(Statement::SchedulingBoundary);
            for k_off in (0..shape.depth).step_by(micro.kappa()) {
                micro.step_siblings(
                    &mut dot_e,
                    &geometry,
                    &mut combined_accs,
                    staged_a,
                    &staged_bs,
                    k_off,
                );
            }
            blocks.push(BasicBlock {
                statements: dot_e.take(),
                terminator: guard(has_next, post_loop, 8),
            });

            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: barrier(9),
            });

            let mut write_e = Emit::new(&mut al);
            for stmt in consume {
                write_e.push(stmt);
            }
            write_staged(&mut write_e, &loop_writes);
            write_e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
            blocks.push(BasicBlock {
                statements: write_e.take(),
                terminator: barrier(5),
            });
        } else {
            let (loop_stmts, loop_writes) = stage_combined_round(&mut al, ahead);
            let (raw_issue, consume) = split_reads(loop_stmts);
            let issue: Vec<Statement> = std::iter::once(Statement::Assign(
                Place::local(ahead),
                Rvalue::BinaryOp(BinOp::Add, copy(kt), cu(1)),
            ))
            .chain(raw_issue)
            .collect();

            let (pro_stmts, pro_writes) = stage_combined_round(&mut al, kt);
            let mut pro_e = Emit::new(&mut al);
            for stmt in pro_stmts {
                pro_e.push(stmt);
            }
            write_staged(&mut pro_e, &pro_writes);
            blocks.push(BasicBlock {
                statements: pro_e.take(),
                terminator: barrier(5),
            });

            let emit_multiply_block = |al: &mut Alloc, accs: &mut [crate::microtile::Acc]| {
                let mut e = Emit::new(al);
                e.push(Statement::SchedulingBoundary);
                for k_off in (0..shape.depth).step_by(micro.kappa()) {
                    micro.step_siblings(&mut e, &geometry, accs, staged_a, &staged_bs, k_off);
                }
                let more = bin(
                    &mut e,
                    Ty::Bool,
                    BinOp::Lt,
                    copy(ahead),
                    copy(tile.kt_count),
                );
                BasicBlock {
                    statements: e.take(),
                    terminator: guard(more, post_loop, 6),
                }
            };

            let mut first_mul = emit_multiply_block(&mut al, &mut combined_accs);
            first_mul.statements.splice(0..0, issue.iter().cloned());
            blocks.push(first_mul);

            blocks.push(BasicBlock {
                statements: consume,
                terminator: barrier(7),
            });

            let mut write_e = Emit::new(&mut al);
            write_staged(&mut write_e, &loop_writes);
            write_e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
            blocks.push(BasicBlock {
                statements: write_e.take(),
                terminator: barrier(8),
            });

            blocks.push(BasicBlock {
                statements: issue,
                terminator: goto(9),
            });

            let mul_block = emit_multiply_block(&mut al, &mut combined_accs);
            blocks.push(mul_block);
        }
        debug_assert_eq!(blocks.len() as u32, post_loop);

        // Drain all S accumulators sequentially (reusing 8 KiB Opaque scratch with barrier separation).
        let mut all_cells: Vec<Vec<(Coord, Local)>> = Vec::with_capacity(siblings);
        let mut cur_post = post_loop;
        for (s, acc) in combined_accs.into_iter().enumerate() {
            let need_pre_barrier = if s == 0 {
                launch.alias_pool()
            } else {
                micro.needs_spill()
            };
            let (drain_blocks, elements) =
                micro.drain_elements(&mut al, &geometry, acc, scratch, need_pre_barrier, cur_post);
            cur_post += micro.drain_block_count(need_pre_barrier);
            let mut cells = Vec::new();
            elements.for_each(|coord, val| cells.push((coord, val)));
            all_cells.push(cells);
            blocks.extend(drain_blocks);
        }
        debug_assert_eq!(blocks.len() as u32, cur_post);

        // Combined epilogue + single store chain.
        let n_cells = all_cells[0].len();
        let stores_base = blocks.len() as u32;
        for idx in 0..n_cells {
            let coord = all_cells[0][idx].0;
            let check_bb = stores_base + 2 * idx as u32;
            let write_bb = check_bb + 1;
            let next_bb = check_bb + 2;

            let mut cond = Emit::new(&mut al);
            let (row, row_ok) = match grouped_setup {
                None => {
                    let row = bin(
                        &mut cond,
                        Ty::Usize,
                        BinOp::Add,
                        copy(tile.row_base),
                        copy(coord.row),
                    );
                    let row_ok = bin(
                        &mut cond,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(row),
                        copy(tile.m_per_block),
                    );
                    (row, row_ok)
                }
                Some(grp) => {
                    let pos = bin(
                        &mut cond,
                        Ty::Usize,
                        BinOp::Add,
                        copy(tile.row_base),
                        copy(coord.row),
                    );
                    let pos_ok = bin(
                        &mut cond,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(pos),
                        copy(grp.positions),
                    );
                    let clamped_pos = bin(
                        &mut cond,
                        Ty::Usize,
                        BinOp::Min,
                        copy(pos),
                        copy(grp.last_position),
                    );
                    let row = emit_grouped_row(&mut cond, grp.groups, clamped_pos);
                    let in_rows = bin(
                        &mut cond,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(row),
                        copy(tile.m_per_block),
                    );
                    let row_ok = bin(
                        &mut cond,
                        Ty::Bool,
                        BinOp::BitAnd,
                        copy(pos_ok),
                        copy(in_rows),
                    );
                    (row, row_ok)
                }
            };
            let col = bin(
                &mut cond,
                Ty::Usize,
                BinOp::Add,
                copy(tile.col_base),
                copy(coord.col),
            );
            let col_ok = bin(&mut cond, Ty::Bool, BinOp::Lt, copy(col), cu(n_0));
            let bounds_ok = bin(
                &mut cond,
                Ty::Bool,
                BinOp::BitAnd,
                copy(row_ok),
                copy(col_ok),
            );
            let ok = bin(
                &mut cond,
                Ty::Bool,
                BinOp::BitAnd,
                copy(in_tile_range),
                copy(bounds_ok),
            );
            blocks.push(BasicBlock {
                statements: cond.take(),
                terminator: guard(ok, next_bb, write_bb),
            });

            let mut store = Emit::new(&mut al);
            let row_off = bin(&mut store, Ty::Usize, BinOp::Mul, copy(row), cu(n_0));
            let out_idx = bin(&mut store, Ty::Usize, BinOp::Add, copy(row_off), copy(col));
            let mut cell_accs = Vec::with_capacity(siblings);
            for s_cells in &all_cells {
                let raw = s_cells[idx].1;
                let poisoned = match grouped_setup {
                    Some(grp) => bin(&mut store, Ty::F32, BinOp::Add, copy(raw), copy(grp.poison)),
                    None => raw,
                };
                cell_accs.push(poisoned);
            }
            let v = emit_combined_epilogue(
                &mut store,
                combined_ep,
                read.conversions,
                out_idx,
                &combined_leaf_locals,
                &combined_lanes,
                &cell_accs,
            );
            let stored = store_value(&mut store, combined_ep.store(), v);
            store.assign(elem(out_0, out_idx), Rvalue::Use(copy(stored)));
            blocks.push(BasicBlock {
                statements: store.take(),
                terminator: goto(next_bb),
            });
        }
        let return_idx = blocks.len() as u32;
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return,
        });
        if let Some(grp) = grouped_setup {
            blocks[3].terminator = guard(grp.occupied, return_idx, 4);
        }

        let mut body = Body::new(name, n_inputs, al.locals, blocks);
        body.workgroup_size = [lane_count as u32, 1, 1];
        body.workgroup_locals =
            combined_workgroup_locals(shape, siblings, launch.packed_lds(), scratch.is_some());
        body.constant_tables = weight_plan.constant_tables();
        return Ok(body);
    }

    // --- Separate mode (`spec.combined.is_none()`) ---
    let sibling_id = sibling_id_opt.expect("separate mode selects sibling_id");
    let mut acc = single_acc.expect("separate mode has one shared accumulator");
    let ahead = al.add(Ty::Usize, true);
    let has_next = al.add(Ty::Bool, true);

    let (pro_b_stmts_0, pro_b_writes_0) = stage_b_for(&mut al, 0, kt);
    let (loop_b_stmts_0, loop_b_writes_0) = stage_b_for(&mut al, 0, ahead);
    let w0_params = &sibling_weight_params[0];
    let split_pro = split_weight_loads(pro_b_stmts_0, w0_params);
    let split_loop = split_weight_loads(loop_b_stmts_0, w0_params);

    let mut dot = Dot {
        shape,
        packed_lds: launch.packed_lds(),
        geometry: &geometry,
        acc: &mut acc,
    };

    let post_loop = match (split_pro, split_loop) {
        (
            Some((pro_b_addr, pro_b_loads, pro_b_consume)),
            Some((loop_b_addr, loop_b_loads, loop_b_consume)),
        ) => {
            mark_defs_mutable(&mut al, &pro_b_loads);
            mark_defs_mutable(&mut al, &loop_b_loads);

            let mut loop_a_e = Emit::new(&mut al);
            let loop_a_writes = stage_activation_round(&rounds, &mut loop_a_e, ahead);
            let (loop_a_issue, loop_a_consume) = split_reads_for_pipeline(loop_a_e.take());

            let mut loop_issue_all =
                Vec::with_capacity(loop_a_issue.len() + loop_b_addr.len() + loop_b_loads.len());
            loop_issue_all.extend(loop_a_issue.iter().cloned());
            loop_issue_all.extend(loop_b_addr.iter().cloned());
            loop_issue_all.extend(loop_b_loads.iter().cloned());
            let mut loop_consume_all =
                Vec::with_capacity(loop_a_consume.len() + loop_b_consume.len());
            loop_consume_all.extend(loop_a_consume.iter().cloned());
            loop_consume_all.extend(loop_b_consume.iter().cloned());
            let mut loop_writes_all =
                Vec::with_capacity(loop_a_writes.len() + loop_b_writes_0.len());
            loop_writes_all.extend(loop_a_writes.iter().copied());
            loop_writes_all.extend(loop_b_writes_0.iter().copied());

            let mut init_crossing =
                zero_init_crossing_locals(&mut al, &pro_b_loads, &pro_b_consume, &pro_b_writes_0);
            init_crossing.extend(zero_init_crossing_locals(
                &mut al,
                &loop_issue_all,
                &loop_consume_all,
                &loop_writes_all,
            ));

            let mut pro_setup = Emit::new(&mut al);
            for stmt in init_crossing {
                pro_setup.push(stmt);
            }
            let pro_a_writes = stage_activation_round(&rounds, &mut pro_setup, kt);
            write_staged(&mut pro_setup, &pro_a_writes);
            for stmt in pro_b_addr {
                pro_setup.push(stmt);
            }
            let pro_dispatch_start = blocks.len() as u32 + 1;
            blocks.push(BasicBlock {
                statements: pro_setup.take(),
                terminator: goto(pro_dispatch_start),
            });

            let pro_write_idx = emit_sibling_dispatch(
                &mut al,
                &mut blocks,
                sibling_id,
                siblings,
                |s, _al, blocks| {
                    let arm_stmts = substitute_weight_params(
                        &pro_b_loads,
                        w0_params,
                        &sibling_weight_params[s],
                    );
                    let idx = blocks.len() as u32;
                    blocks.push(BasicBlock {
                        statements: arm_stmts,
                        terminator: goto(0),
                    });
                    idx as usize
                },
            );
            debug_assert_eq!(blocks.len() as u32, pro_write_idx);

            let loop_prefetch_check = pro_write_idx + 1;
            let mut pro_write_e = Emit::new(&mut al);
            for stmt in pro_b_consume {
                pro_write_e.push(stmt);
            }
            write_staged(&mut pro_write_e, &pro_b_writes_0);
            blocks.push(BasicBlock {
                statements: pro_write_e.take(),
                terminator: barrier(loop_prefetch_check),
            });

            let loop_issue_a_idx = loop_prefetch_check + 1;
            let mut prefetch_e = Emit::new(&mut al);
            let next = bin(&mut prefetch_e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
            prefetch_e.assign(Place::local(ahead), Rvalue::Use(copy(next)));
            let more = bin(
                &mut prefetch_e,
                Ty::Bool,
                BinOp::Lt,
                copy(ahead),
                copy(tile.kt_count),
            );
            prefetch_e.assign(Place::local(has_next), Rvalue::Use(copy(more)));
            blocks.push(BasicBlock {
                statements: prefetch_e.take(),
                terminator: guard(has_next, 0, loop_issue_a_idx),
            });

            let loop_b_dispatch_start = loop_issue_a_idx + 1;
            let mut issue_a_stmts = loop_a_issue;
            issue_a_stmts.extend(loop_b_addr);
            blocks.push(BasicBlock {
                statements: issue_a_stmts,
                terminator: goto(loop_b_dispatch_start),
            });

            let loop_dot_idx = emit_sibling_dispatch(
                &mut al,
                &mut blocks,
                sibling_id,
                siblings,
                |s, _al, blocks| {
                    let arm_stmts = substitute_weight_params(
                        &loop_b_loads,
                        w0_params,
                        &sibling_weight_params[s],
                    );
                    let idx = blocks.len() as u32;
                    blocks.push(BasicBlock {
                        statements: arm_stmts,
                        terminator: goto(0),
                    });
                    idx as usize
                },
            );
            debug_assert_eq!(blocks.len() as u32, loop_dot_idx);

            if let Terminator::SwitchInt { targets, .. } =
                &mut blocks[loop_prefetch_check as usize].terminator
            {
                targets.branches[0].1 = BlockId {
                    index: loop_dot_idx,
                };
            }

            let loop_war_idx = loop_dot_idx + 1;
            let loop_write_idx = loop_war_idx + 1;
            let post_loop_idx = loop_write_idx + 1;

            let mut dot_e = Emit::new(&mut al);
            dot_e.push(Statement::SchedulingBoundary);
            dot.emit(&mut dot_e);
            blocks.push(BasicBlock {
                statements: dot_e.take(),
                terminator: guard(has_next, post_loop_idx, loop_war_idx),
            });

            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: barrier(loop_write_idx),
            });

            let mut write_e = Emit::new(&mut al);
            for stmt in loop_consume_all {
                write_e.push(stmt);
            }
            write_staged(&mut write_e, &loop_writes_all);
            write_e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
            blocks.push(BasicBlock {
                statements: write_e.take(),
                terminator: barrier(loop_prefetch_check),
            });
            post_loop_idx
        }
        _ => {
            let mut pro_setup = Emit::new(&mut al);
            let pro_a_writes = stage_activation_round(&rounds, &mut pro_setup, kt);
            write_staged(&mut pro_setup, &pro_a_writes);
            let pro_dispatch_start = blocks.len() as u32 + 1;
            blocks.push(BasicBlock {
                statements: pro_setup.take(),
                terminator: goto(pro_dispatch_start),
            });
            let pro_barrier_idx = emit_sibling_dispatch(
                &mut al,
                &mut blocks,
                sibling_id,
                siblings,
                |s, al, blocks| {
                    let (mut stmts, writes) = stage_b_for(al, s, kt);
                    let mut w_e = Emit::new(al);
                    write_staged(&mut w_e, &writes);
                    stmts.extend(w_e.take());
                    let idx = blocks.len() as u32;
                    blocks.push(BasicBlock {
                        statements: stmts,
                        terminator: goto(0),
                    });
                    idx as usize
                },
            );
            let loop_dot_idx = pro_barrier_idx + 1;
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: barrier(loop_dot_idx),
            });

            let loop_war_idx = loop_dot_idx + 1;
            let mut dot_e = Emit::new(&mut al);
            dot_e.push(Statement::SchedulingBoundary);
            dot.emit(&mut dot_e);
            let next = bin(&mut dot_e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
            dot_e.assign(Place::local(ahead), Rvalue::Use(copy(next)));
            let more = bin(
                &mut dot_e,
                Ty::Bool,
                BinOp::Lt,
                copy(ahead),
                copy(tile.kt_count),
            );
            dot_e.assign(Place::local(has_next), Rvalue::Use(copy(more)));
            blocks.push(BasicBlock {
                statements: dot_e.take(),
                terminator: guard(has_next, 0, loop_war_idx),
            });

            let loop_write_a_idx = loop_war_idx + 1;
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: barrier(loop_write_a_idx),
            });

            let mut write_a_e = Emit::new(&mut al);
            let a_writes = stage_activation_round(&rounds, &mut write_a_e, ahead);
            write_staged(&mut write_a_e, &a_writes);
            let loop_b_dispatch_start = loop_write_a_idx + 1;
            blocks.push(BasicBlock {
                statements: write_a_e.take(),
                terminator: goto(loop_b_dispatch_start),
            });

            let loop_adv_idx = emit_sibling_dispatch(
                &mut al,
                &mut blocks,
                sibling_id,
                siblings,
                |s, al, blocks| {
                    let (mut stmts, writes) = stage_b_for(al, s, ahead);
                    let mut w_e = Emit::new(al);
                    write_staged(&mut w_e, &writes);
                    stmts.extend(w_e.take());
                    let idx = blocks.len() as u32;
                    blocks.push(BasicBlock {
                        statements: stmts,
                        terminator: goto(0),
                    });
                    idx as usize
                },
            );

            let post_loop_idx = loop_adv_idx + 1;
            let mut adv_e = Emit::new(&mut al);
            adv_e.assign(Place::local(kt), Rvalue::Use(copy(ahead)));
            blocks.push(BasicBlock {
                statements: adv_e.take(),
                terminator: barrier(loop_dot_idx),
            });
            if let Terminator::SwitchInt { targets, .. } =
                &mut blocks[loop_dot_idx as usize].terminator
            {
                targets.branches[0].1 = BlockId {
                    index: post_loop_idx,
                };
            }
            post_loop_idx
        }
    };
    debug_assert_eq!(blocks.len() as u32, post_loop);

    // --- post-loop drain and finish (shared across all siblings) ---
    let (drain_blocks, elements) = micro.drain_elements(
        &mut al,
        &geometry,
        acc,
        scratch,
        launch.alias_pool(),
        post_loop,
    );
    let mut cells: Vec<(Coord, Local)> = Vec::new();
    elements.for_each(|coord, val| cells.push((coord, val)));
    blocks.extend(drain_blocks);
    debug_assert_eq!(
        blocks.len() as u32,
        post_loop + micro.drain_block_count(launch.alias_pool())
    );

    // --- per-sibling epilogue + guarded store dispatch -> shared Return ---
    let return_idx = emit_sibling_dispatch(
        &mut al,
        &mut blocks,
        sibling_id,
        siblings,
        |s, al, blocks| {
            let out_s = sibling_outs[s];
            let n_s = spec.ns[s];
            let bound_epilogue = spec.epilogues[s].as_ref().map(|epilogue| BoundEpilogue {
                epilogue,
                leaves: &sibling_leaf_locals[s],
                lanes: &per_sibling_lanes[s],
            });
            let first = blocks.len() as u32;
            for (idx, &(coord, acc_val)) in cells.iter().enumerate() {
                let check_bb = first + 2 * idx as u32;
                let write_bb = check_bb + 1;
                let next_bb = check_bb + 2;

                let mut cond = Emit::new(al);
                let (row, row_ok) = match grouped_setup {
                    None => {
                        let row = bin(
                            &mut cond,
                            Ty::Usize,
                            BinOp::Add,
                            copy(tile.row_base),
                            copy(coord.row),
                        );
                        let row_ok = bin(
                            &mut cond,
                            Ty::Bool,
                            BinOp::Lt,
                            copy(row),
                            copy(tile.m_per_block),
                        );
                        (row, row_ok)
                    }
                    Some(grp) => {
                        let pos = bin(
                            &mut cond,
                            Ty::Usize,
                            BinOp::Add,
                            copy(tile.row_base),
                            copy(coord.row),
                        );
                        let pos_ok = bin(
                            &mut cond,
                            Ty::Bool,
                            BinOp::Lt,
                            copy(pos),
                            copy(grp.positions),
                        );
                        let clamped_pos = bin(
                            &mut cond,
                            Ty::Usize,
                            BinOp::Min,
                            copy(pos),
                            copy(grp.last_position),
                        );
                        let row = emit_grouped_row(&mut cond, grp.groups, clamped_pos);
                        let in_rows = bin(
                            &mut cond,
                            Ty::Bool,
                            BinOp::Lt,
                            copy(row),
                            copy(tile.m_per_block),
                        );
                        let row_ok = bin(
                            &mut cond,
                            Ty::Bool,
                            BinOp::BitAnd,
                            copy(pos_ok),
                            copy(in_rows),
                        );
                        (row, row_ok)
                    }
                };
                let col = bin(
                    &mut cond,
                    Ty::Usize,
                    BinOp::Add,
                    copy(tile.col_base),
                    copy(coord.col),
                );
                let col_ok = bin(&mut cond, Ty::Bool, BinOp::Lt, copy(col), cu(n_s));
                let bounds_ok = bin(
                    &mut cond,
                    Ty::Bool,
                    BinOp::BitAnd,
                    copy(row_ok),
                    copy(col_ok),
                );
                let ok = bin(
                    &mut cond,
                    Ty::Bool,
                    BinOp::BitAnd,
                    copy(in_tile_range),
                    copy(bounds_ok),
                );
                blocks.push(BasicBlock {
                    statements: cond.take(),
                    terminator: guard(ok, next_bb, write_bb),
                });

                let mut store = Emit::new(al);
                let row_off = bin(&mut store, Ty::Usize, BinOp::Mul, copy(row), cu(n_s));
                let out_idx = bin(&mut store, Ty::Usize, BinOp::Add, copy(row_off), copy(col));
                let poisoned_acc = match grouped_setup {
                    Some(grp) => bin(
                        &mut store,
                        Ty::F32,
                        BinOp::Add,
                        copy(acc_val),
                        copy(grp.poison),
                    ),
                    None => acc_val,
                };
                let value = match bound_epilogue {
                    Some(ep) => {
                        let v = ep.emit(&mut store, read.conversions, out_idx, poisoned_acc);
                        store_value(&mut store, ep.epilogue.store(), v)
                    }
                    None => poisoned_acc,
                };
                store.assign(elem(out_s, out_idx), Rvalue::Use(copy(value)));
                blocks.push(BasicBlock {
                    statements: store.take(),
                    terminator: goto(next_bb),
                });
            }
            let arm_exit = blocks.len();
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: goto(0),
            });
            arm_exit
        },
    );
    debug_assert_eq!(blocks.len() as u32, return_idx);
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    if let Some(grp) = grouped_setup {
        blocks[3].terminator = guard(grp.occupied, return_idx, 4);
    }

    let mut body = Body::new(name, n_inputs, al.locals, blocks);
    body.workgroup_size = [lane_count as u32, 1, 1];
    body.workgroup_locals = workgroup_locals(shape, launch.packed_lds(), scratch.is_some());
    body.constant_tables = weight_plan.constant_tables();
    Ok(body)
}
