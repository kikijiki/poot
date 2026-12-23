//! Horizontal tiled multi-projection sibling contraction (`ContractionSpec::SiblingTiled`, POOT-1776 / POOT-1779).
//!
//! Computes `S` (`2..=8`) independent `M > 1` projections sharing one `[m_rows, K]` activation over separate
//! resident weights (`Dense` `Nk` in `F32`/`F16Packed`/`Bf16Packed` or `Packed` `Blocks(1)` in `WeightFormat`)
//! in one tiled launch (`Schedule::RegisterTiled` or `Schedule::FragmentTiled`, `StagePipeline::Single`).
//!
//! Tile mapping orders column tiles across siblings consecutively inside each row block `m_tile`:
//! - `n_tiles_s = ceil(N_s / edge_n)`, `total_n_tiles = sum_s n_tiles_s`,
//! - `g = tile_offset + gy * x_groups + gx`, `m_tile = g / total_n_tiles`, `n_tile_global = g % total_n_tiles`.
//!
//! Every lane in a workgroup sees the same uniform `sibling_id`, `local_n_tile`, and `N_s` bound, while
//! `activation[m_tile * edge_m .. (m_tile + 1) * edge_m, 0..K]` stays hot in L2 across all siblings.
//!
//! Code size stays compact (`O(1)` in the `K`-loop math and decode, `O(S)` only in raw global weight loads and
//! final per-sibling epilogue/store arms): `A` staging, weight address arithmetic, weight decoding/rounding,
//! `dot` multiplies, and `Opaque` fragment spill/drain are emitted once and shared across all `S` siblings.

use std::collections::HashSet;

use poot_graph_ir::{FragmentDtype, MAX_SIBLINGS, MIN_SIBLINGS, OperandPrecision};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, IndexAxis, Local, Operand, Place, Rvalue, Statement,
    Terminator, Ty,
};
use poot_quant::WeightFormat;
use poot_target::{BufferStorage, DeviceCaps};

use super::dense::row_run_start;
use super::epilogue::{BoundEpilogue, Epilogue};
use super::tiled::{
    Dot, GridTile, LaneSlots, Rounds, RunSource, SCRATCH_ARRAY, SHARED_POOL_ARRAY, StagedWrite,
    TiledExtents, TiledLaunch, TiledWeight, barrier, emit_run_slots, goto,
    split_reads_for_pipeline, stage_activation_round, stage_weight_round, thread_index,
    workgroup_locals, write_staged, zero_init_crossing_locals,
};
use super::{Schedule, StagedWeight};
use crate::KernelGenError;
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, WeightLayout, elem, guard, ld, local, slice_dtype};
use crate::microtile::{Coord, MicroTile, ScratchLds, StagePipeline};
use crate::packed::{PackedSiblingPlan, TiledPackedRun};
use crate::precision::{ProductRead, store_value, stored_ty};

const GENERATOR: &str = "sibling_tiled";

/// Metadata word indices for [`SiblingTiledSpec`]: `[K, m_rows, x_groups, tile_offset, tile_end]`.
pub(crate) const META_K: usize = 0;
pub(crate) const META_M_ROWS: usize = 1;
pub(crate) const META_X_GROUPS: usize = 2;
pub(crate) const META_TILE_OFFSET: usize = 3;
pub(crate) const META_TILE_END: usize = 4;

/// Shared weight family across all siblings of a [`SiblingTiledSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SiblingTiledWeights {
    /// Each sibling has one `[N_s, K]` dense weight in `BufferStorage` (`f32()`, `f16_packed()`, or `bf16_packed()`).
    Dense(BufferStorage),
    /// Each sibling has its own resident `Blocks(1)` packed weight source buffer(s) in `WeightFormat`.
    Packed(WeightFormat),
}

impl SiblingTiledWeights {
    /// Staged weight representation for tiling selection and register-budget accounting.
    pub fn staged(self) -> StagedWeight {
        match self {
            Self::Dense(storage) => StagedWeight::of_dense(storage),
            Self::Packed(format) => StagedWeight::Packed(format),
        }
    }
}

/// Request specification for [`crate::ContractionSpec::SiblingTiled`].
///
/// Parameter binding order matches `Planner` and `check_param_elements`:
/// `[activation, W_0.., ..., W_{S-1}.., extras_0.., ..., extras_{S-1}.., metadata, side_out_1.., out_0]`.
#[derive(Clone, Debug, Hash)]
pub struct SiblingTiledSpec {
    /// Shared dense (`Nk`) storage or packed format of all siblings' weights.
    pub weights: SiblingTiledWeights,
    /// Shared tiled loop schedule (`Schedule::RegisterTiled` or `Schedule::FragmentTiled`, `StagePipeline::Single`).
    pub schedule: Schedule,
    /// Shared contraction reduction length `K`.
    pub k: usize,
    /// Flattened leading row count `M >= 1` (product of all axes before `K`).
    pub m_rows: usize,
    /// Per-sibling output width `N_s` (`2..=8` siblings, each `>= 1`).
    pub ns: Vec<usize>,
    /// Optional per-sibling pointwise epilogue (`epilogues.len() == ns.len()`).
    pub epilogues: Vec<Option<Epilogue>>,
    /// How the activation and weights are read (`Exact` or `Narrow(FragmentDtype)`).
    pub precision: OperandPrecision,
    /// Fragment dtype the activation buffer holds when stored narrow; `None` for an `F32` activation.
    pub activation_stored: Option<FragmentDtype>,
    /// Total threads `[x, y, z]` for this dispatch.
    pub grid: [u32; 3],
    /// Metadata words: `[K, m_rows, x_groups, tile_offset, tile_end]`.
    pub meta: Vec<u32>,
}

enum WeightPlan {
    Dense {
        lane: WeightLane,
        word_aligned: bool,
        word_align: usize,
        direct_packed_words: bool,
    },
    Packed(Box<PackedSiblingPlan>),
}

impl WeightPlan {
    fn sources_per_sibling(&self) -> usize {
        match self {
            Self::Dense { .. } => 1,
            Self::Packed(plan) => plan.sources_per_sibling(),
        }
    }

    fn push_sibling_params(&self, params: &mut Vec<poot_kernel_ir::LocalDecl>) {
        match self {
            Self::Dense { lane, .. } => params.push(lane.param()),
            Self::Packed(plan) => {
                for _ in 0..plan.sources_per_sibling() {
                    params.push(ld(slice_dtype(Ty::U32, false), false));
                }
            }
        }
    }

    fn constant_tables(&self) -> Vec<poot_kernel_ir::ConstantTableDecl> {
        match self {
            Self::Dense { .. } => Vec::new(),
            Self::Packed(plan) => plan.constant_tables(),
        }
    }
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
    if !(MIN_SIBLINGS..=MAX_SIBLINGS).contains(&siblings) || spec.epilogues.len() != siblings {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "a sibling tiled contraction needs 2..=8 siblings with matching epilogue slots",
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
    if spec.meta.len() < 5 {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "sibling tiled metadata requires [K, m_rows, x_groups, tile_offset, tile_end]",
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

    let conversions = caps.rounding_conversions;
    let mut per_sibling_lanes: Vec<Vec<Option<WeightLane>>> = Vec::with_capacity(siblings);
    for epilogue in &spec.epilogues {
        if let Some(ep) = epilogue {
            ep.require_f32(GENERATOR)?;
            ep.check_siblings(1, GENERATOR)?;
            per_sibling_lanes.push(ep.lanes(GENERATOR)?);
        } else {
            per_sibling_lanes.push(Vec::new());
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
            (WeightPlan::Packed(Box::new(plan)), read)
        }
    };

    // Build parameter list:
    // [Unit, activation, W_0.., ..., W_{S-1}.., extras_0.., ..., extras_{S-1}.., metadata, side_out_1.., out_0]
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
    let mut sibling_leaf_locals: Vec<Vec<Local>> = Vec::with_capacity(siblings);
    for (epilogue, lanes) in spec.epilogues.iter().zip(&per_sibling_lanes) {
        let start = params.len() as u32;
        if let Some(ep) = epilogue {
            params.extend(lanes.iter().map(|&lane| ep.leaf_param(lane)));
        }
        let end = params.len() as u32;
        sibling_leaf_locals.push((start..end).map(local).collect());
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let mut sibling_outs: Vec<Local> = vec![local(0); siblings];
    for s in 1..siblings {
        let store = spec.epilogues[s].as_ref().and_then(Epilogue::store);
        sibling_outs[s] = local(params.len() as u32);
        params.push(ld(slice_dtype(stored_ty(store), true), true));
    }
    let store_0 = spec.epilogues[0].as_ref().and_then(Epilogue::store);
    sibling_outs[0] = local(params.len() as u32);
    params.push(ld(slice_dtype(stored_ty(store_0), true), true));
    let n_inputs = (params.len() - 1) as u32;

    let shape = launch.shape;
    let (owners, micro) = (shape.owners, shape.micro);
    let [a_tile, b_tile] = shape.tiles();
    let lane_count = shape.lane_count();
    let (edge_m, edge_n) = micro.output_tile(owners.0, owners.1);

    let mut col_tile_offsets = Vec::with_capacity(siblings + 1);
    col_tile_offsets.push(0usize);
    let mut total_n_tiles = 0usize;
    for &n_s in &spec.ns {
        let n_tiles_s = n_s.div_ceil(edge_n);
        total_n_tiles =
            total_n_tiles
                .checked_add(n_tiles_s)
                .ok_or_else(|| KernelGenError::ExceedsBound {
                    generator: GENERATOR,
                    what: "total sibling column tiles".to_string(),
                    value: usize::MAX,
                    bound: u32::MAX as usize,
                })?;
        col_tile_offsets.push(total_n_tiles);
    }

    let scratch = if launch.alias_pool() {
        Some(ScratchLds::u32(SHARED_POOL_ARRAY))
    } else if micro.needs_spill() {
        Some(ScratchLds::f32(SCRATCH_ARRAY))
    } else {
        None
    };

    let mut al = Alloc::new(params);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let l = al.add(Ty::Usize, false);
    let kt = al.add(Ty::Usize, true);
    let b_slab = al.add(Ty::Usize, true);
    let mut acc = micro.accumulator(&mut al);

    // --- SETUP: decode tile coordinates (m_tile, n_tile_global) -> uniform (sibling_id, col_base, sib_n) ---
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

    // Ordering n_tile_global as the fast inner index runs all siblings' column tiles for one m_tile together.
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
    let a_runs = emit_run_slots(
        &mut setup,
        lanes,
        a_tile,
        0,
        launch.a_stage_run(read.activation_stored.is_some()),
        RunSource {
            edge: edge_m,
            base: tile.row_base,
            row0: zero_local,
            max_row: tile.max_row,
            row_stride: Some(tile.k),
            row_map: None,
        },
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

    micro.zero(&mut setup, &mut acc);
    setup.assign(Place::local(kt), Rvalue::Use(cu(0)));
    let setup_statements = setup.take();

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
        step_state: Vec::new(),
    };

    // Helper to stage one round of B for a given sibling's weight parameter list.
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
                WeightPlan::Packed(plan) => {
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
            };
            (e.take(), writes)
        };

    // Start assembling basic blocks:
    // 0: GroupX, 1: GroupY, 2: LocalX, 3: SETUP, 4+: pipeline, post_loop, drain, finish, stores, return.
    let mut blocks = vec![
        thread_index(gx, IndexAxis::GroupX, 1),
        thread_index(gy, IndexAxis::GroupY, 2),
        thread_index(l, IndexAxis::LocalX, 3),
        BasicBlock {
            statements: setup_statements,
            terminator: goto(4),
        },
    ];

    let ahead = al.add(Ty::Usize, true);
    let has_next = al.add(Ty::Bool, true);

    // Emit prototype round staging for sibling 0 (prologue round `kt` and steady-state `ahead`) and
    // try splitting out pure global weight loads so address arithmetic and decoding run ONCE.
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
            // Mark every load destination local mutable so all S sibling arms legally assign it.
            mark_defs_mutable(&mut al, &pro_b_loads);
            mark_defs_mutable(&mut al, &loop_b_loads);

            // Stage A for steady-state loop (`ahead`), split into issue / consume.
            let mut loop_a_e = Emit::new(&mut al);
            let loop_a_writes = stage_activation_round(&rounds, &mut loop_a_e, ahead);
            let (loop_a_issue, loop_a_consume) = split_reads_for_pipeline(loop_a_e.take());

            // Zero-init all crossing locals in the dominating prologue block.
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

            // PROLOGUE_SETUP (block 4): init crossing locals, stage+write A(0), compute B(0) addresses.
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

            // PROLOGUE_B dispatch -> S tiny load-only arms -> PROLOGUE_B_WRITE.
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

            // LOOP_PREFETCH_CHECK: ahead = kt + 1; has_next = ahead < kt_count;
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

            // LOOP_ISSUE_A: issue A(ahead) + compute B(ahead) addresses -> dispatch B loads.
            let loop_b_dispatch_start = loop_issue_a_idx + 1;
            let mut issue_a_stmts = loop_a_issue;
            issue_a_stmts.extend(loop_b_addr);
            blocks.push(BasicBlock {
                statements: issue_a_stmts,
                terminator: goto(loop_b_dispatch_start),
            });

            // LOOP_ISSUE_B dispatch -> S tiny load-only arms -> LOOP_DOT.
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

            // Patch LOOP_PREFETCH_CHECK false-branch to LOOP_DOT.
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

            // LOOP_DOT: SchedulingBoundary + dot.emit() -> if has_next goto LOOP_WAR else POST_LOOP.
            let mut dot_e = Emit::new(&mut al);
            dot_e.push(Statement::SchedulingBoundary);
            dot.emit(&mut dot_e);
            blocks.push(BasicBlock {
                statements: dot_e.take(),
                terminator: guard(has_next, post_loop_idx, loop_war_idx),
            });

            // LOOP_WAR: barrier before overwriting LDS.
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: barrier(loop_write_idx),
            });

            // LOOP_WRITE: consume A & B, write LDS, kt = ahead, barrier -> LOOP_PREFETCH_CHECK.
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
            // Fallback for indirect-load planar formats (e.g. act-order GPTQ): stage B per sibling arm.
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
    if launch.alias_pool() {
        let drain_idx = blocks.len() as u32 + 1;
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: barrier(drain_idx),
        });
    }
    let finish_idx = blocks.len() as u32 + 1;
    let mut drain_e = Emit::new(&mut al);
    micro.spill(&mut drain_e, &geometry, &acc, scratch);
    blocks.push(BasicBlock {
        statements: drain_e.take(),
        terminator: if launch.alias_pool() || micro.needs_spill() {
            barrier(finish_idx)
        } else {
            goto(finish_idx)
        },
    });

    let mut finish_e = Emit::new(&mut al);
    let elements = micro.elements(&mut finish_e, &geometry, acc, scratch);
    let mut cells: Vec<(Coord, Local)> = Vec::new();
    elements.for_each(|coord, val| cells.push((coord, val)));
    let store_dispatch_start = blocks.len() as u32 + 1;
    blocks.push(BasicBlock {
        statements: finish_e.take(),
        terminator: goto(store_dispatch_start),
    });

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
                let row = bin(
                    &mut cond,
                    Ty::Usize,
                    BinOp::Add,
                    copy(tile.row_base),
                    copy(coord.row),
                );
                let col = bin(
                    &mut cond,
                    Ty::Usize,
                    BinOp::Add,
                    copy(tile.col_base),
                    copy(coord.col),
                );
                let row_ok = bin(
                    &mut cond,
                    Ty::Bool,
                    BinOp::Lt,
                    copy(row),
                    copy(tile.m_per_block),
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
                let value = match bound_epilogue {
                    Some(ep) => {
                        let v = ep.emit(&mut store, read.conversions, out_idx, acc_val);
                        store_value(&mut store, ep.epilogue.store(), v)
                    }
                    None => acc_val,
                };
                store.assign(elem(out_s, out_idx), Rvalue::Use(copy(value)));
                blocks.push(BasicBlock {
                    statements: store.take(),
                    terminator: goto(next_bb),
                });
            }
            // Tail block of this sibling arm (patched to `return_idx` by `emit_sibling_dispatch`).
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

    let mut body = Body::new(name, n_inputs, al.locals, blocks);
    body.workgroup_size = [lane_count as u32, 1, 1];
    body.workgroup_locals = workgroup_locals(shape, launch.packed_lds(), scratch.is_some());
    body.constant_tables = weight_plan.constant_tables();
    let _ = sources_per_sibling;
    Ok(body)
}

/// Emit a SPIR-V-structurable chain of 2-way `i1` guards dispatching `sibling_id in 0..siblings` to `siblings`
/// arms built by `emit_arm(s, al, blocks) -> exit_block_index`, patching every arm's exit block to jump to the
/// returned `merge_block` index (`blocks.len() as u32`).
fn emit_sibling_dispatch(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    sibling_id: Local,
    siblings: usize,
    mut emit_arm: impl FnMut(usize, &mut Alloc, &mut Vec<BasicBlock>) -> usize,
) -> u32 {
    debug_assert!(siblings >= 2);
    let dispatch_base = blocks.len();
    for s in 0..(siblings - 1) {
        let mut check = Emit::new(al);
        let is_s = bin(&mut check, Ty::Bool, BinOp::Eq, copy(sibling_id), cu(s));
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(is_s, 0, 0),
        });
    }
    let mut arm_starts = Vec::with_capacity(siblings);
    let mut arm_exits = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let start = blocks.len() as u32;
        arm_starts.push(start);
        let exit = emit_arm(s, al, blocks);
        arm_exits.push(exit);
    }
    let merge_block = blocks.len() as u32;
    for s in 0..(siblings - 1) {
        let next_check = if s + 2 < siblings {
            (dispatch_base + s + 1) as u32
        } else {
            arm_starts[siblings - 1]
        };
        if let Terminator::SwitchInt { targets, .. } = &mut blocks[dispatch_base + s].terminator {
            targets.branches[0].1 = BlockId { index: next_check };
            targets.otherwise = BlockId {
                index: arm_starts[s],
            };
        }
    }
    for exit in arm_exits {
        blocks[exit].terminator = goto(merge_block);
    }
    merge_block
}

// Split one sibling-0 weight-staging statement list into (address, load, consume) stages where:
// - address statements contain pure address arithmetic independent of the weight buffer parameter(s),
// - load statements contain only global memory reads from `w0_params`, and
// - consume statements decode the loaded values and are 100% independent of `w0_params`.
// Returns `None` if consume reads `w0_params` or if any load result is consumed before decode.
fn split_weight_loads(
    stmts: Vec<Statement>,
    w0_params: &[Local],
) -> Option<(Vec<Statement>, Vec<Statement>, Vec<Statement>)> {
    let w0_set: HashSet<Local> = w0_params.iter().copied().collect();
    let reads_w0 = |stmt: &Statement| {
        let mut hit = false;
        stmt.for_each_read(|l| hit |= w0_set.contains(&l));
        hit
    };
    let (issue, consume) = split_reads_for_pipeline(stmts);
    if consume.iter().any(reads_w0) {
        return None;
    }
    let mut addr = Vec::new();
    let mut loads = Vec::new();
    let mut load_defs: HashSet<Local> = HashSet::new();
    for stmt in issue {
        if reads_w0(&stmt) {
            let Statement::Assign(place, _) = &stmt else {
                return None;
            };
            if !place.projection.is_empty() {
                return None;
            }
            load_defs.insert(place.local);
            loads.push(stmt);
        } else {
            addr.push(stmt);
        }
    }
    // Verify neither `addr` nor `loads` reads a local defined by `loads`.
    for stmt in addr.iter().chain(&loads) {
        let mut dep = false;
        stmt.for_each_read(|l| dep |= load_defs.contains(&l));
        if dep {
            return None;
        }
    }
    Some((addr, loads, consume))
}

fn mark_defs_mutable(al: &mut Alloc, stmts: &[Statement]) {
    for stmt in stmts {
        stmt.for_each_def(|l| {
            al.locals[l.index as usize].mutable = true;
        });
    }
}

/// Rewrite every read of `w0_params[j]` in `stmts` to `ws_params[j]`.
fn substitute_weight_params(
    stmts: &[Statement],
    w0_params: &[Local],
    ws_params: &[Local],
) -> Vec<Statement> {
    debug_assert_eq!(w0_params.len(), ws_params.len());
    let map_local = |l: Local| -> Local {
        w0_params
            .iter()
            .position(|&p| p == l)
            .map_or(l, |idx| ws_params[idx])
    };
    let map_place = |place: &Place| -> Place {
        Place {
            local: map_local(place.local),
            projection: place.projection.clone(),
        }
    };
    stmts
        .iter()
        .map(|stmt| match stmt {
            Statement::Assign(dst, rvalue) => {
                let mapped = match rvalue {
                    Rvalue::Use(Operand::Copy(place)) => {
                        Rvalue::Use(Operand::Copy(map_place(place)))
                    }
                    Rvalue::Use(Operand::Move(place)) => {
                        Rvalue::Use(Operand::Move(map_place(place)))
                    }
                    Rvalue::VectorLoad { place, align_bytes } => Rvalue::VectorLoad {
                        place: map_place(place),
                        align_bytes: *align_bytes,
                    },
                    Rvalue::Len(place) => Rvalue::Len(map_place(place)),
                    other => other.clone(),
                };
                Statement::Assign(dst.clone(), mapped)
            }
            other => other.clone(),
        })
        .collect()
}
