//! Tiled `Q8_1` packed contraction body generator (`IntMma` via `WmmaDtype::S8` + `WmmaLoadLds` +
//! `WmmaPackS8` and `IntDot4` via `Rvalue::Dot4I8Signed`), supporting `ContractionRows::Blocks`,
//! grouped `ContractionRows::Indexed` MoE (with `ExpertGroup` and invalid-expert NaN poison),
//! `ContractionEpilogue`, and Split-K (POOT-1762, FR-012, FR-014, SC-001).

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, FragmentMajor, FragmentRole, FragmentTy, IndexAxis,
    LaneMap, Local, Operand, Place, Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaMat,
    WmmaShape, WorkgroupLocalDecl,
};
use poot_quant::WeightFormat;
use poot_target::RoundingConversions;

use super::Q8_1Schedule;
use super::lds::{
    HoistedColFactors, Q8_1BlockInfo, RawWeightStage, emit_decode_subblock_factors_const,
    emit_hoist_block_factors, emit_stage_raw_weight_blocks, emit_unpack_s8x4_const,
    emit_unpack_s8x4_const_half_tid,
};
use super::quantize::emit_f16_bits_to_f32;
use crate::KernelGenError;
use crate::PackedRows;
use crate::contraction::{BoundEpilogue, Epilogue, emit_poison};
use crate::emit::{Emit, bin, c32, copy, cu};
use crate::helpers::{Alloc, elem, guard, ld, local, slice_dtype};
use crate::precision::{store_value, stored_ty};

/// Metadata word offsets (matching `contraction::tiled` and `contraction::indexed`).
pub(crate) const META_K: usize = 0;
pub(crate) const META_OUT_PER_BLOCK: usize = 1;
pub(crate) const META_M_PER_BLOCK: usize = 2;
pub(crate) const META_X_GROUPS: usize = 3;
pub(crate) const META_TILE_OFFSET: usize = 4;
pub(crate) const META_SPLIT_K: usize = 5;
pub(crate) const META_EXPERTS: usize = 5;
pub(crate) const META_SLAB_WORDS: usize = 6;
pub(crate) const META_ROW_DIVISOR: usize = 7;

/// Workgroup-local array indices for tiled `Q8_1` packed contractions.
pub(crate) const W_LDS_ARRAY: u8 = 0;
const A_CODES_LDS_ARRAY: u8 = 1;
const A_META_LDS_ARRAY: u8 = 2;

/// Owned accumulator coordinates and persistent `f32` registers for one lane.
///
/// Stores a single `(r_base, c_base)` pair plus compile-time `(row_offsets, col_offsets)` so
/// tile coordinates stay in 2 registers across the `wb` loop instead of `rows.len() + cols.len()`
/// 64-bit live locals.
struct LaneAccumulators {
    /// Base tile-relative row index (`0..edge_m`).
    r_base: Local,
    /// Constant row offsets added to `r_base` for each owned row.
    row_offsets: Vec<usize>,
    /// Base tile-relative column index (`0..edge_n`).
    c_base: Local,
    /// Constant column offsets added to `c_base` for each owned column.
    col_offsets: Vec<usize>,
    /// Persistent `Ty::F32` accumulators in row-major `[row_offsets.len() * col_offsets.len()]` order.
    accs: Vec<Local>,
}

/// Loop-invariant tile coordinates and buffer bounds computed in setup.
struct SetupState {
    in_grid: Local,
    blocks_per_row: Local,
    b_blocks: Local,
    w_row: Local,
    out_per_block: Local,
    m_per_block: Local,
    m_rows: Local,
    block_row0: Local,
    max_row: Local,
    block_weight_row0: Local,
    max_weight_row: Local,
    row_base: Local,
    col_base: Local,
    last_word_idx: Local,
    wb_start: Local,
    wb_end: Local,
    partial_out_base: Local,
    slab_words: Option<Local>,
    poison: Option<Local>,
    occupied: Option<Local>,
    groups: Option<Local>,
    act_row_divisor: usize,
}

/// Read `metadata[index]` as `Ty::U32`.
fn read_meta_u32(e: &mut Emit, metadata: Local, index: usize) -> Local {
    let idx = e.let_(Ty::Usize, Rvalue::Use(cu(index)));
    e.let_(Ty::U32, Rvalue::Use(Operand::Copy(elem(metadata, idx))))
}

/// Cast a `Ty::U32` local to `Ty::Usize`.
fn u32_to_usize(e: &mut Emit, v: Local) -> Local {
    e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(v),
        },
    )
}

/// Cast a `Ty::Usize` local to `Ty::U32`.
fn usize_to_u32(e: &mut Emit, v: Local) -> Local {
    e.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(v),
        },
    )
}

/// Add a compile-time constant offset to a `Ty::Usize` base local (returning `base` unchanged when `off == 0`).
fn add_const_us(e: &mut Emit, base: Local, off: usize) -> Local {
    if off == 0 {
        base
    } else {
        bin(e, Ty::Usize, BinOp::Add, copy(base), cu(off))
    }
}

/// Generate a tiled `Q8_1` `PackedContraction` body for `format`, `rows`, `schedule`, and optional
/// `epilogue`.
///
/// Stages all `n_sub = block.values / 32` `Q8_1` activation sub-blocks together with the raw
/// packed weight block once per `wb` iteration (2 barriers per weight block instead of `2 * n_sub`),
/// hoists block-wide `Scale`/`Min` headers once per `wb`, and unrolls `sub in 0..n_sub` with
/// compile-time bit offsets and `Ty::U32` lane arithmetic.
pub(crate) fn packed_q8_1_tiled_body(
    name: &str,
    format: WeightFormat,
    rows: PackedRows,
    schedule: Q8_1Schedule,
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let info = Q8_1BlockInfo::of(format)?;
    let (edge_m, edge_n) = schedule.output_tile();
    let wg_lanes = schedule.workgroup_lanes();
    let n_sub = info.q8_subs_per_wblock();

    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(ep) => ep.lanes("packed_q8_1")?,
        None => Vec::new(),
    };
    let store = epilogue.and_then(Epilogue::store);

    // Parameter order:
    // Blocks:  (activation: &[i32], words: &[u32], leaves.., metadata: &[u32], out: &mut [out_ty])
    // Indexed: (activation: &[i32], groups: &[i32], words: &[u32], leaves.., metadata: &[u32], out)
    let lead = rows.leading_params();
    let mut params = vec![ld(Ty::Unit, false), ld(slice_dtype(Ty::I32, false), false)];
    if rows == PackedRows::Indexed {
        params.push(ld(slice_dtype(Ty::I32, false), false));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    if let Some(ep) = epilogue {
        params.extend(lanes.iter().map(|&lane| ep.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_dtype(stored_ty(store), true), true));

    let n_inputs = (params.len() - 1) as u32;
    let mut al = Alloc::new(params);
    let activation = local(1);
    let groups_param = (rows == PackedRows::Indexed).then(|| local(2));
    let words = local(lead);
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(lead + 1 + j as u32))
        .collect();
    let metadata = local(lead + 1 + leaf_count as u32);
    let out = local(lead + 2 + leaf_count as u32);

    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let wb = al.add(Ty::Usize, true);

    // Blocks 0..3: thread indices.
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gx),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gy),
            dim: IndexAxis::GroupY,
            target: BlockId { index: 2 },
        },
    };
    let bb2 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 3 },
        },
    };

    // Block 3: setup tile geometry, bounds, Split-K / grouped state, persistent f32 accumulators.
    let mut setup_e = Emit::new(&mut al);
    let state = emit_setup(
        &mut setup_e,
        &info,
        rows,
        act_row_divisor,
        (edge_m, edge_n),
        (gx, gy),
        (words, groups_param, metadata, out),
    );
    let lane_acc = emit_lane_accumulators(&mut setup_e, schedule, lane);
    setup_e.assign(Place::local(wb), Rvalue::Use(copy(state.wb_start)));
    let setup_stmts = setup_e.take();

    // Fixed CFG layout (2 barriers per wb weight block):
    // 3: setup -> (occupied ? 4 : ret_bb) or goto 4
    // 4: wb_head (wb < wb_end ? 5 : store_start)
    // 5: wb_stage (stage raw W + all n_sub A_codes + all n_sub A_meta; barrier -> 6)
    // 6: wb_compute (hoist block headers + unrolled sub in 0..n_sub; wb += 1; barrier -> 4)
    // 7 .. 7 + 2 * cells: guarded stores
    // ret_bb = 7 + 2 * cells: Return
    const WB_HEAD: u32 = 4;
    const WB_STAGE: u32 = 5;
    const WB_COMPUTE: u32 = 6;
    const STORE_START: u32 = 7;
    let total_cells = lane_acc.accs.len() as u32;
    let ret_bb = STORE_START + 2 * total_cells;

    let bb3 = BasicBlock {
        statements: setup_stmts,
        terminator: match state.occupied {
            Some(occ) => guard(occ, ret_bb, WB_HEAD),
            None => Terminator::Goto {
                target: BlockId { index: WB_HEAD },
            },
        },
    };

    // Block 4: wb_head.
    let mut e = Emit::new(&mut al);
    let wb_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(wb), copy(state.wb_end));
    let bb4 = BasicBlock {
        statements: e.take(),
        terminator: guard(wb_ok, STORE_START, WB_STAGE),
    };

    // Block 5: stage raw weight blocks + all n_sub Q8_1 activation sub-blocks together, then sync.
    let mut e = Emit::new(&mut al);
    emit_stage_raw_weight_blocks(
        &mut e,
        &RawWeightStage {
            info: &info,
            w_lds_array: W_LDS_ARRAY,
            words_buf: words,
            last_word_idx: state.last_word_idx,
            slab_words: state.slab_words,
            col_base: state.col_base,
            block_weight_row0: state.block_weight_row0,
            max_weight_row: state.max_weight_row,
            blocks_per_row: state.blocks_per_row,
            wb,
            lane,
            edge_n,
            workgroup_lanes: wg_lanes,
        },
    );
    emit_stage_q8_1_activation(
        &mut e,
        &state,
        ActivationStage {
            activation,
            wb,
            n_sub,
            lane,
            edge_m,
            wg_lanes,
        },
    );
    let bb5 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: WB_COMPUTE },
        },
    };

    // Block 6: hoist block-wide Scale/Min once per wb, unroll all n_sub sub-blocks, wb += 1, sync.
    let mut e = Emit::new(&mut al);
    match schedule {
        Q8_1Schedule::IntMma {
            waves_n,
            frag_rows,
            frag_cols,
            layout,
            ..
        } => {
            emit_int_mma_wb(
                &mut e,
                &info,
                &lane_acc,
                IntMmaParams {
                    waves_n: waves_n as usize,
                    frag_rows: frag_rows as usize,
                    frag_cols: frag_cols as usize,
                    edge_m,
                    n_sub,
                    layout,
                    lane,
                    conversions,
                },
            );
        }
        Q8_1Schedule::IntDot4 { .. } => {
            emit_int_dot4_wb(&mut e, &info, &lane_acc, edge_m, n_sub, conversions);
        }
    }
    let next_wb = bin(&mut e, Ty::Usize, BinOp::Add, copy(wb), cu(1));
    e.assign(Place::local(wb), Rvalue::Use(copy(next_wb)));
    let bb6 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: WB_HEAD },
        },
    };

    let mut blocks = vec![bb0, bb1, bb2, bb3, bb4, bb5, bb6];

    // Guarded stores for every owned (row, col) cell.
    let bound_epilogue = epilogue.map(|ep| BoundEpilogue {
        epilogue: ep,
        leaves: &leaves,
        lanes: &lanes,
    });
    let n_cols = lane_acc.col_offsets.len();
    for (ri, &row_off) in lane_acc.row_offsets.iter().enumerate() {
        for (ci, &col_off) in lane_acc.col_offsets.iter().enumerate() {
            let acc_local = lane_acc.accs[ri * n_cols + ci];
            let check_bb = blocks.len() as u32;
            let write_bb = check_bb + 1;
            let next_bb = check_bb + 2;

            let mut e = Emit::new(&mut al);
            let row_in_tile = add_const_us(&mut e, lane_acc.r_base, row_off);
            let col_in_tile = add_const_us(&mut e, lane_acc.c_base, col_off);
            let col_in_block = bin(
                &mut e,
                Ty::Usize,
                BinOp::Add,
                copy(state.col_base),
                copy(col_in_tile),
            );
            let col_ok = bin(
                &mut e,
                Ty::Bool,
                BinOp::Lt,
                copy(col_in_block),
                copy(state.out_per_block),
            );
            let (row_ok, out_row) = match state.groups {
                Some(groups) => {
                    let pos = bin(
                        &mut e,
                        Ty::Usize,
                        BinOp::Add,
                        copy(state.row_base),
                        copy(row_in_tile),
                    );
                    let pos_in = bin(
                        &mut e,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(pos),
                        copy(state.m_per_block),
                    );
                    let last_pos = bin(
                        &mut e,
                        Ty::Usize,
                        BinOp::Sub,
                        copy(state.m_per_block),
                        cu(1),
                    );
                    let safe_pos = bin(&mut e, Ty::Usize, BinOp::Min, copy(pos), copy(last_pos));
                    let raw_i32 =
                        e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(groups, safe_pos))));
                    let actual_row = e.let_(
                        Ty::Usize,
                        Rvalue::Cast {
                            to: Ty::Usize,
                            operand: copy(raw_i32),
                        },
                    );
                    let real_row = bin(
                        &mut e,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(actual_row),
                        copy(state.m_rows),
                    );
                    let ok = bin(
                        &mut e,
                        Ty::Bool,
                        BinOp::BitAnd,
                        copy(pos_in),
                        copy(real_row),
                    );
                    (ok, actual_row)
                }
                None => {
                    let row_in_block = bin(
                        &mut e,
                        Ty::Usize,
                        BinOp::Add,
                        copy(state.row_base),
                        copy(row_in_tile),
                    );
                    let ok = bin(
                        &mut e,
                        Ty::Bool,
                        BinOp::Lt,
                        copy(row_in_block),
                        copy(state.m_per_block),
                    );
                    let global_row = bin(
                        &mut e,
                        Ty::Usize,
                        BinOp::Add,
                        copy(state.block_row0),
                        copy(row_in_block),
                    );
                    (ok, global_row)
                }
            };
            let ok0 = bin(
                &mut e,
                Ty::Bool,
                BinOp::BitAnd,
                copy(state.in_grid),
                copy(row_ok),
            );
            let ok = bin(&mut e, Ty::Bool, BinOp::BitAnd, copy(ok0), copy(col_ok));
            blocks.push(BasicBlock {
                statements: e.take(),
                terminator: guard(ok, next_bb, write_bb),
            });

            let mut e = Emit::new(&mut al);
            let out_idx_rel = {
                let r_off = bin(
                    &mut e,
                    Ty::Usize,
                    BinOp::Mul,
                    copy(out_row),
                    copy(state.out_per_block),
                );
                bin(
                    &mut e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(r_off),
                    copy(col_in_block),
                )
            };
            let out_idx = bin(
                &mut e,
                Ty::Usize,
                BinOp::Add,
                copy(state.partial_out_base),
                copy(out_idx_rel),
            );
            let mut val = acc_local;
            if let Some(poison) = state.poison {
                val = bin(&mut e, Ty::F32, BinOp::Add, copy(val), copy(poison));
            }
            if let Some(ep) = bound_epilogue {
                val = ep.emit(&mut e, conversions, out_idx, val);
            }
            let stored = store_value(&mut e, store, val);
            e.assign(elem(out, out_idx), Rvalue::Use(copy(stored)));
            blocks.push(BasicBlock {
                statements: e.take(),
                terminator: Terminator::Goto {
                    target: BlockId { index: next_bb },
                },
            });
        }
    }

    blocks.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    debug_assert_eq!(blocks.len() as u32 - 1, ret_bb);

    let mut body = Body::new(name, n_inputs, al.locals, blocks);
    body.workgroup_size = [wg_lanes as u32, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (edge_n * info.w_stride_words) as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (n_sub * edge_m * 8) as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (n_sub * edge_m * 2) as u32,
        },
    ];
    Ok(body)
}

fn emit_setup(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    rows: PackedRows,
    act_row_divisor: usize,
    (edge_m, edge_n): (usize, usize),
    (gx, gy): (Local, Local),
    (words, groups_param, metadata, out): (Local, Option<Local>, Local, Local),
) -> SetupState {
    // Perform grid and Split-K decomposition in `Ty::U32` so NVPTX never emits 64-bit
    // `div.u64`/`rem.u64`, then widen the resulting tile origins and extents to `Ty::Usize`.
    let k_u32 = read_meta_u32(e, metadata, META_K);
    let out_per_block_u32 = read_meta_u32(e, metadata, META_OUT_PER_BLOCK);
    let m_per_block_u32 = read_meta_u32(e, metadata, META_M_PER_BLOCK);
    let x_groups_u32 = read_meta_u32(e, metadata, META_X_GROUPS);
    let tile_offset_u32 = read_meta_u32(e, metadata, META_TILE_OFFSET);

    let gx_u32 = usize_to_u32(e, gx);
    let gy_u32 = usize_to_u32(e, gy);

    let blocks_per_row_u32 = bin(
        e,
        Ty::U32,
        BinOp::Div,
        copy(k_u32),
        c32(info.layout.values as u32),
    );
    let b_blocks_u32 = bin(e, Ty::U32, BinOp::Div, copy(k_u32), c32(32));
    // q8_1_row_words(k) = 8 * b + ceil(2 * b / 4) * 4
    let w_row_u32 = {
        let code_words = bin(e, Ty::U32, BinOp::Mul, copy(b_blocks_u32), c32(8));
        let meta_raw = bin(e, Ty::U32, BinOp::Mul, copy(b_blocks_u32), c32(2));
        let meta_p3 = bin(e, Ty::U32, BinOp::Add, copy(meta_raw), c32(3));
        let meta_q = bin(e, Ty::U32, BinOp::Div, copy(meta_p3), c32(4));
        let meta_pad = bin(e, Ty::U32, BinOp::Mul, copy(meta_q), c32(4));
        bin(e, Ty::U32, BinOp::Add, copy(code_words), copy(meta_pad))
    };

    let blocks_per_row = u32_to_usize(e, blocks_per_row_u32);
    let b_blocks = u32_to_usize(e, b_blocks_u32);
    let w_row = u32_to_usize(e, w_row_u32);
    let out_per_block = u32_to_usize(e, out_per_block_u32);
    let m_per_block = u32_to_usize(e, m_per_block_u32);

    let words_len = e.let_(Ty::Usize, Rvalue::Len(Place::local(words)));
    let last_word_idx = bin(e, Ty::Usize, BinOp::Sub, copy(words_len), cu(1));

    let flat_tile_u32 = {
        let y_off = bin(e, Ty::U32, BinOp::Mul, copy(gy_u32), copy(x_groups_u32));
        let g = bin(e, Ty::U32, BinOp::Add, copy(y_off), copy(gx_u32));
        bin(e, Ty::U32, BinOp::Add, copy(tile_offset_u32), copy(g))
    };
    let tiles_m_u32 = {
        let p = bin(
            e,
            Ty::U32,
            BinOp::Add,
            copy(m_per_block_u32),
            c32((edge_m - 1) as u32),
        );
        bin(e, Ty::U32, BinOp::Div, copy(p), c32(edge_m as u32))
    };
    let tiles_n_u32 = {
        let p = bin(
            e,
            Ty::U32,
            BinOp::Add,
            copy(out_per_block_u32),
            c32((edge_n - 1) as u32),
        );
        bin(e, Ty::U32, BinOp::Div, copy(p), c32(edge_n as u32))
    };
    let tiles_per_block_u32 = bin(e, Ty::U32, BinOp::Mul, copy(tiles_m_u32), copy(tiles_n_u32));
    let out_len = e.let_(Ty::Usize, Rvalue::Len(Place::local(out)));
    let out_len_u32 = usize_to_u32(e, out_len);

    match rows {
        PackedRows::Blocks => {
            let split_k_u32 = read_meta_u32(e, metadata, META_SPLIT_K);
            let single_out_elems_u32 =
                bin(e, Ty::U32, BinOp::Div, copy(out_len_u32), copy(split_k_u32));
            let elems_per_block_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(m_per_block_u32),
                copy(out_per_block_u32),
            );
            let n_blocks_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(single_out_elems_u32),
                copy(elems_per_block_u32),
            );
            let base_tiles_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(n_blocks_u32),
                copy(tiles_per_block_u32),
            );
            let total_tiles_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(split_k_u32),
                copy(base_tiles_u32),
            );
            let in_grid = bin(
                e,
                Ty::Bool,
                BinOp::Lt,
                copy(flat_tile_u32),
                copy(total_tiles_u32),
            );
            let last_tile_u32 = bin(e, Ty::U32, BinOp::Sub, copy(total_tiles_u32), c32(1));
            let safe_tile_u32 = bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(flat_tile_u32),
                copy(last_tile_u32),
            );
            let split_idx_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(safe_tile_u32),
                copy(base_tiles_u32),
            );
            let spatial_tile_u32 = bin(
                e,
                Ty::U32,
                BinOp::Rem,
                copy(safe_tile_u32),
                copy(base_tiles_u32),
            );
            let block_idx_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(spatial_tile_u32),
                copy(tiles_per_block_u32),
            );
            let rem_u32 = bin(
                e,
                Ty::U32,
                BinOp::Rem,
                copy(spatial_tile_u32),
                copy(tiles_per_block_u32),
            );
            let tile_row_u32 = bin(e, Ty::U32, BinOp::Div, copy(rem_u32), copy(tiles_n_u32));
            let tile_col_u32 = bin(e, Ty::U32, BinOp::Rem, copy(rem_u32), copy(tiles_n_u32));
            let row_base_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(tile_row_u32),
                c32(edge_m as u32),
            );
            let col_base_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(tile_col_u32),
                c32(edge_n as u32),
            );
            let row_base = u32_to_usize(e, row_base_u32);
            let col_base = u32_to_usize(e, col_base_u32);

            let block_idx = u32_to_usize(e, block_idx_u32);
            let block_row0 = bin(e, Ty::Usize, BinOp::Mul, copy(block_idx), copy(m_per_block));
            let max_row = {
                let end = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(block_row0),
                    copy(m_per_block),
                );
                bin(e, Ty::Usize, BinOp::Sub, copy(end), cu(1))
            };
            let block_weight_row0 = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(block_idx),
                copy(out_per_block),
            );
            let max_weight_row = {
                let end = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(block_weight_row0),
                    copy(out_per_block),
                );
                bin(e, Ty::Usize, BinOp::Sub, copy(end), cu(1))
            };

            let split_m1_u32 = bin(e, Ty::U32, BinOp::Sub, copy(split_k_u32), c32(1));
            let wb_p_u32 = bin(
                e,
                Ty::U32,
                BinOp::Add,
                copy(blocks_per_row_u32),
                copy(split_m1_u32),
            );
            let wb_per_slice_u32 = bin(e, Ty::U32, BinOp::Div, copy(wb_p_u32), copy(split_k_u32));
            let wb_start_raw_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(split_idx_u32),
                copy(wb_per_slice_u32),
            );
            let wb_start_u32 = bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(wb_start_raw_u32),
                copy(blocks_per_row_u32),
            );
            let wb_end_raw_u32 = bin(
                e,
                Ty::U32,
                BinOp::Add,
                copy(wb_start_u32),
                copy(wb_per_slice_u32),
            );
            let wb_end_u32 = bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(wb_end_raw_u32),
                copy(blocks_per_row_u32),
            );
            let wb_start = u32_to_usize(e, wb_start_u32);
            let wb_end = u32_to_usize(e, wb_end_u32);

            let split_idx = u32_to_usize(e, split_idx_u32);
            let single_out_elems = u32_to_usize(e, single_out_elems_u32);
            let partial_out_base = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(split_idx),
                copy(single_out_elems),
            );

            SetupState {
                in_grid,
                blocks_per_row,
                b_blocks,
                w_row,
                out_per_block,
                m_per_block,
                m_rows: m_per_block,
                block_row0,
                max_row,
                block_weight_row0,
                max_weight_row,
                row_base,
                col_base,
                last_word_idx,
                wb_start,
                wb_end,
                partial_out_base,
                slab_words: None,
                poison: None,
                occupied: None,
                groups: None,
                act_row_divisor: 1,
            }
        }
        PackedRows::Indexed => {
            let groups = groups_param.expect("Indexed has groups param");
            let experts_u32 = read_meta_u32(e, metadata, META_EXPERTS);
            let slab_words_u32 = read_meta_u32(e, metadata, META_SLAB_WORDS);
            let experts = u32_to_usize(e, experts_u32);
            let slab_words = u32_to_usize(e, slab_words_u32);
            let m_rows_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(out_len_u32),
                copy(out_per_block_u32),
            );
            let m_rows = u32_to_usize(e, m_rows_u32);
            let in_grid = bin(
                e,
                Ty::Bool,
                BinOp::Lt,
                copy(flat_tile_u32),
                copy(tiles_per_block_u32),
            );
            let last_tile_u32 = bin(e, Ty::U32, BinOp::Sub, copy(tiles_per_block_u32), c32(1));
            let safe_tile_u32 = bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(flat_tile_u32),
                copy(last_tile_u32),
            );
            let tile_row_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(safe_tile_u32),
                copy(tiles_n_u32),
            );
            let tile_col_u32 = bin(
                e,
                Ty::U32,
                BinOp::Rem,
                copy(safe_tile_u32),
                copy(tiles_n_u32),
            );
            let tile_row = u32_to_usize(e, tile_row_u32);
            let row_base = bin(e, Ty::Usize, BinOp::Mul, copy(tile_row), cu(edge_m));
            let col_base_u32 = bin(
                e,
                Ty::U32,
                BinOp::Mul,
                copy(tile_col_u32),
                c32(edge_n as u32),
            );
            let col_base = u32_to_usize(e, col_base_u32);

            let last_pos = bin(e, Ty::Usize, BinOp::Sub, copy(m_per_block), cu(1));
            let safe_pos0 = bin(e, Ty::Usize, BinOp::Min, copy(row_base), copy(last_pos));
            let first_i32 = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(groups, safe_pos0))));
            let first_row = e.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(first_i32),
                },
            );
            let has_row = bin(e, Ty::Bool, BinOp::Lt, copy(first_row), copy(m_rows));
            let occupied = bin(e, Ty::Bool, BinOp::BitAnd, copy(in_grid), copy(has_row));

            let expert_idx = bin(e, Ty::Usize, BinOp::Add, copy(m_per_block), copy(tile_row));
            let exp_i32 = e.let_(
                Ty::I32,
                Rvalue::Use(Operand::Copy(elem(groups, expert_idx))),
            );
            let expert = e.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(exp_i32),
                },
            );
            let valid_expert = bin(e, Ty::Bool, BinOp::Lt, copy(expert), copy(experts));
            let zero_us = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
            let safe_expert = e.let_(
                Ty::Usize,
                Rvalue::Select {
                    condition: copy(valid_expert),
                    if_true: copy(expert),
                    if_false: copy(zero_us),
                },
            );
            let slab_w = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(safe_expert),
                copy(slab_words),
            );
            let poison = emit_poison(e, valid_expert);

            let act_row_divisor = act_row_divisor.max(1);
            let max_row = if act_row_divisor > 1 {
                let act_rows_u32 = bin(
                    e,
                    Ty::U32,
                    BinOp::Div,
                    copy(m_rows_u32),
                    c32(act_row_divisor as u32),
                );
                let act_rows = u32_to_usize(e, act_rows_u32);
                bin(e, Ty::Usize, BinOp::Sub, copy(act_rows), cu(1))
            } else {
                bin(e, Ty::Usize, BinOp::Sub, copy(m_rows), cu(1))
            };
            let max_weight_row = bin(e, Ty::Usize, BinOp::Sub, copy(out_per_block), cu(1));
            let block_row0 = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
            let block_weight_row0 = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
            let wb_start = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
            let partial_out_base = e.let_(Ty::Usize, Rvalue::Use(cu(0)));

            SetupState {
                in_grid,
                blocks_per_row,
                b_blocks,
                w_row,
                out_per_block,
                m_per_block,
                m_rows,
                block_row0,
                max_row,
                block_weight_row0,
                max_weight_row,
                row_base,
                col_base,
                last_word_idx,
                wb_start,
                wb_end: blocks_per_row,
                partial_out_base,
                slab_words: Some(slab_w),
                poison: Some(poison),
                occupied: Some(occupied),
                groups: Some(groups),
                act_row_divisor,
            }
        }
    }
}

fn emit_lane_accumulators(e: &mut Emit, schedule: Q8_1Schedule, lane: Local) -> LaneAccumulators {
    let (r_base, row_offsets, c_base, col_offsets) = match schedule {
        Q8_1Schedule::IntMma {
            waves_n,
            frag_rows,
            frag_cols,
            layout,
            ..
        } => {
            let subgroup = layout.subgroup_lanes() as usize;
            let wave = bin(e, Ty::Usize, BinOp::Div, copy(lane), cu(subgroup));
            let in_wave = bin(e, Ty::Usize, BinOp::Rem, copy(lane), cu(subgroup));
            let wave_row = bin(e, Ty::Usize, BinOp::Div, copy(wave), cu(waves_n as usize));
            let wave_col = bin(e, Ty::Usize, BinOp::Rem, copy(wave), cu(waves_n as usize));
            let row_origin = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(wave_row),
                cu(frag_rows as usize * 16),
            );
            let col_origin = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(wave_col),
                cu(frag_cols as usize * 16),
            );
            match layout {
                LaneMap::NvptxM16N8K16 => {
                    let group = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(4));
                    let tid = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(4));
                    let tid2 = bin(e, Ty::Usize, BinOp::Mul, copy(tid), cu(2));
                    let r_base = bin(e, Ty::Usize, BinOp::Add, copy(row_origin), copy(group));
                    let c_base = bin(e, Ty::Usize, BinOp::Add, copy(col_origin), copy(tid2));
                    let row_offsets: Vec<usize> = (0..frag_rows as usize)
                        .flat_map(|fi| (0..2usize).map(move |r| fi * 16 + r * 8))
                        .collect();
                    let col_offsets: Vec<usize> = (0..frag_cols as usize)
                        .flat_map(|fj| (0..4usize).map(move |c| fj * 16 + (c / 2) * 8 + (c % 2)))
                        .collect();
                    (r_base, row_offsets, c_base, col_offsets)
                }
                LaneMap::Rdna3 => {
                    let half = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(16));
                    let rc = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(16));
                    let r_base = bin(e, Ty::Usize, BinOp::Add, copy(row_origin), copy(half));
                    let c_base = bin(e, Ty::Usize, BinOp::Add, copy(col_origin), copy(rc));
                    let row_offsets: Vec<usize> = (0..frag_rows as usize)
                        .flat_map(|fi| (0..8usize).map(move |ev| fi * 16 + ev * 2))
                        .collect();
                    let col_offsets: Vec<usize> =
                        (0..frag_cols as usize).map(|fj| fj * 16).collect();
                    (r_base, row_offsets, c_base, col_offsets)
                }
                LaneMap::CdnaMfma => {
                    let group = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(16));
                    let rc = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(16));
                    let group4 = bin(e, Ty::Usize, BinOp::Mul, copy(group), cu(4));
                    let r_base = bin(e, Ty::Usize, BinOp::Add, copy(row_origin), copy(group4));
                    let c_base = bin(e, Ty::Usize, BinOp::Add, copy(col_origin), copy(rc));
                    let row_offsets: Vec<usize> = (0..frag_rows as usize)
                        .flat_map(|fi| (0..4usize).map(move |ev| fi * 16 + ev))
                        .collect();
                    let col_offsets: Vec<usize> =
                        (0..frag_cols as usize).map(|fj| fj * 16).collect();
                    (r_base, row_offsets, c_base, col_offsets)
                }
            }
        }
        Q8_1Schedule::IntDot4 {
            lanes_m,
            lanes_n,
            reg_m,
            reg_n,
        } => {
            let lm = bin(e, Ty::Usize, BinOp::Div, copy(lane), cu(lanes_n as usize));
            let ln = bin(e, Ty::Usize, BinOp::Rem, copy(lane), cu(lanes_n as usize));
            let row_offsets: Vec<usize> =
                (0..reg_m as usize).map(|i| i * lanes_m as usize).collect();
            let col_offsets: Vec<usize> =
                (0..reg_n as usize).map(|j| j * lanes_n as usize).collect();
            (lm, row_offsets, ln, col_offsets)
        }
    };
    let n_accs = row_offsets.len() * col_offsets.len();
    let accs = (0..n_accs)
        .map(|_| {
            let l = e.fresh(Ty::F32, true);
            e.assign(
                Place::local(l),
                Rvalue::Use(Operand::Const(Constant::F32(0.0))),
            );
            l
        })
        .collect();
    LaneAccumulators {
        r_base,
        row_offsets,
        c_base,
        col_offsets,
        accs,
    }
}

struct ActivationStage {
    activation: Local,
    wb: Local,
    n_sub: usize,
    lane: Local,
    edge_m: usize,
    wg_lanes: usize,
}

/// Cooperatively stage all `n_sub` 32-element `Q8_1` activation sub-blocks for weight block `wb`
/// using 128-bit `i32x4` `VectorLoad`s for Plane 0 codes (`[n_sub][edge_m][8]` in
/// `A_CODES_LDS_ARRAY`) and `i32x4` (`n_sub` even) or `i32x2` (`n_sub == 1`) `VectorLoad`s for
/// Plane 1 metadata (`[n_sub][edge_m][2]` in `A_META_LDS_ARRAY`).
fn emit_stage_q8_1_activation(e: &mut Emit, state: &SetupState, stage: ActivationStage) {
    let ActivationStage {
        activation,
        wb,
        n_sub,
        lane,
        edge_m,
        wg_lanes,
    } = stage;
    let lane_u32 = usize_to_u32(e, lane);
    let wb_q8_base = if n_sub == 1 {
        wb
    } else {
        bin(e, Ty::Usize, BinOp::Mul, copy(wb), cu(n_sub))
    };
    let wb_code_off = bin(e, Ty::Usize, BinOp::Mul, copy(wb_q8_base), cu(8));
    let meta_plane_base = bin(e, Ty::Usize, BinOp::Mul, copy(state.b_blocks), cu(8));
    let wb_meta_off = {
        let b2 = bin(e, Ty::Usize, BinOp::Mul, copy(wb_q8_base), cu(2));
        bin(e, Ty::Usize, BinOp::Add, copy(meta_plane_base), copy(b2))
    };

    let map_row = |e: &mut Emit, row_in_tile: Local| -> Local {
        match state.groups {
            Some(groups) => {
                let pos = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(state.row_base),
                    copy(row_in_tile),
                );
                let last_pos = bin(e, Ty::Usize, BinOp::Sub, copy(state.m_per_block), cu(1));
                let safe_pos = bin(e, Ty::Usize, BinOp::Min, copy(pos), copy(last_pos));
                let raw_i32 = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(groups, safe_pos))));
                let actual = e.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: copy(raw_i32),
                    },
                );
                let act_row = if state.act_row_divisor > 1 {
                    bin(
                        e,
                        Ty::Usize,
                        BinOp::Div,
                        copy(actual),
                        cu(state.act_row_divisor),
                    )
                } else {
                    actual
                };
                bin(e, Ty::Usize, BinOp::Min, copy(act_row), copy(state.max_row))
            }
            None => {
                let r_in_blk = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(state.row_base),
                    copy(row_in_tile),
                );
                let g_row = bin(
                    e,
                    Ty::Usize,
                    BinOp::Add,
                    copy(state.block_row0),
                    copy(r_in_blk),
                );
                bin(e, Ty::Usize, BinOp::Min, copy(g_row), copy(state.max_row))
            }
        }
    };

    // Plane 0 codes: `edge_m * n_sub * 8` i32 words = `edge_m * n_sub * 2` aligned 16-byte i32x4
    // vectors. `w_row` and `wb_code_off` are always multiples of 4 words (16 bytes).
    let code_vecs_per_row = n_sub * 2;
    let total_code_vecs = edge_m * code_vecs_per_row;
    let i32x4_ty = Ty::Vec {
        elem: Box::new(Ty::I32),
        lanes: 4,
    };
    for iter in 0..total_code_vecs.div_ceil(wg_lanes) {
        let slot_u32 = if iter == 0 {
            lane_u32
        } else {
            bin(
                e,
                Ty::U32,
                BinOp::Add,
                copy(lane_u32),
                c32((iter * wg_lanes) as u32),
            )
        };
        let clamped_u32 = if total_code_vecs.is_multiple_of(wg_lanes) {
            slot_u32
        } else {
            bin(
                e,
                Ty::U32,
                BinOp::Min,
                copy(slot_u32),
                c32((total_code_vecs - 1) as u32),
            )
        };
        let r_u32 = bin(
            e,
            Ty::U32,
            BinOp::Div,
            copy(clamped_u32),
            c32(code_vecs_per_row as u32),
        );
        let v_u32 = bin(
            e,
            Ty::U32,
            BinOp::Rem,
            copy(clamped_u32),
            c32(code_vecs_per_row as u32),
        );
        let r = u32_to_usize(e, r_u32);
        let act_row = map_row(e, r);
        let row_word = bin(e, Ty::Usize, BinOp::Mul, copy(act_row), copy(state.w_row));
        let v_word_u32 = bin(e, Ty::U32, BinOp::Shl, copy(v_u32), c32(2));
        let v_word = u32_to_usize(e, v_word_u32);
        let g_off = bin(e, Ty::Usize, BinOp::Add, copy(wb_code_off), copy(v_word));
        let g_idx = bin(e, Ty::Usize, BinOp::Add, copy(row_word), copy(g_off));
        let vec_val = e.let_(
            i32x4_ty.clone(),
            Rvalue::VectorLoad {
                place: elem(activation, g_idx),
                align_bytes: 16,
            },
        );

        let r_lds = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(8));
        let half_u32 = bin(e, Ty::U32, BinOp::BitAnd, copy(v_u32), c32(1));
        let half_word_u32 = bin(e, Ty::U32, BinOp::Shl, copy(half_u32), c32(2));
        let half_word = u32_to_usize(e, half_word_u32);
        let in_sub_base = bin(e, Ty::Usize, BinOp::Add, copy(r_lds), copy(half_word));
        let lds_base = if n_sub == 1 {
            in_sub_base
        } else {
            let sub_u32 = bin(e, Ty::U32, BinOp::Shr, copy(v_u32), c32(1));
            let sub_us = u32_to_usize(e, sub_u32);
            let sub_off = bin(e, Ty::Usize, BinOp::Mul, copy(sub_us), cu(edge_m * 8));
            bin(e, Ty::Usize, BinOp::Add, copy(sub_off), copy(in_sub_base))
        };
        for j in 0..4u32 {
            let raw_j = e.let_(
                Ty::I32,
                Rvalue::VectorExtract {
                    vector: copy(vec_val),
                    lane: j,
                },
            );
            let u_j = e.let_(
                Ty::U32,
                Rvalue::Bitcast {
                    to: Ty::U32,
                    operand: copy(raw_j),
                },
            );
            let lds_idx = if j == 0 {
                lds_base
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(lds_base), cu(j as usize))
            };
            e.write_lds(A_CODES_LDS_ARRAY, copy(lds_idx), copy(u_j));
        }
    }

    // Plane 1 metadata: `n_sub * edge_m * 2` i32 words laid out as `[n_sub][edge_m][2]`.
    if n_sub.is_multiple_of(2) {
        // Each aligned 16-byte i32x4 covers two consecutive sub-blocks for one row.
        let meta_vecs_per_row = n_sub / 2;
        let total_meta_vecs = edge_m * meta_vecs_per_row;
        for iter in 0..total_meta_vecs.div_ceil(wg_lanes) {
            let slot_u32 = if iter == 0 {
                lane_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Add,
                    copy(lane_u32),
                    c32((iter * wg_lanes) as u32),
                )
            };
            let clamped_u32 = if total_meta_vecs.is_multiple_of(wg_lanes) {
                slot_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Min,
                    copy(slot_u32),
                    c32((total_meta_vecs - 1) as u32),
                )
            };
            let r_u32 = bin(
                e,
                Ty::U32,
                BinOp::Div,
                copy(clamped_u32),
                c32(meta_vecs_per_row as u32),
            );
            let v_u32 = bin(
                e,
                Ty::U32,
                BinOp::Rem,
                copy(clamped_u32),
                c32(meta_vecs_per_row as u32),
            );
            let r = u32_to_usize(e, r_u32);
            let act_row = map_row(e, r);
            let row_word = bin(e, Ty::Usize, BinOp::Mul, copy(act_row), copy(state.w_row));
            let v_word_u32 = bin(e, Ty::U32, BinOp::Shl, copy(v_u32), c32(2));
            let v_word = u32_to_usize(e, v_word_u32);
            let g_off = bin(e, Ty::Usize, BinOp::Add, copy(wb_meta_off), copy(v_word));
            let g_idx = bin(e, Ty::Usize, BinOp::Add, copy(row_word), copy(g_off));
            let vec_val = e.let_(
                i32x4_ty.clone(),
                Rvalue::VectorLoad {
                    place: elem(activation, g_idx),
                    align_bytes: 16,
                },
            );

            let sub0_u32 = bin(e, Ty::U32, BinOp::Shl, copy(v_u32), c32(1));
            let sub0_us = u32_to_usize(e, sub0_u32);
            let sub0_off = bin(e, Ty::Usize, BinOp::Mul, copy(sub0_us), cu(edge_m * 2));
            let r_off = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(2));
            let lds_base0 = bin(e, Ty::Usize, BinOp::Add, copy(sub0_off), copy(r_off));
            let lds_base1 = bin(e, Ty::Usize, BinOp::Add, copy(lds_base0), cu(edge_m * 2));
            for (lane_j, base, word_off) in [
                (0u32, lds_base0, 0usize),
                (1u32, lds_base0, 1usize),
                (2u32, lds_base1, 0usize),
                (3u32, lds_base1, 1usize),
            ] {
                let raw_j = e.let_(
                    Ty::I32,
                    Rvalue::VectorExtract {
                        vector: copy(vec_val),
                        lane: lane_j,
                    },
                );
                let u_j = e.let_(
                    Ty::U32,
                    Rvalue::Bitcast {
                        to: Ty::U32,
                        operand: copy(raw_j),
                    },
                );
                let lds_idx = if word_off == 0 {
                    base
                } else {
                    bin(e, Ty::Usize, BinOp::Add, copy(base), cu(word_off))
                };
                e.write_lds(A_META_LDS_ARRAY, copy(lds_idx), copy(u_j));
            }
        }
    } else {
        // `n_sub == 1`: each row has 2 contiguous metadata words (8-byte aligned i32x2).
        let i32x2_ty = Ty::Vec {
            elem: Box::new(Ty::I32),
            lanes: 2,
        };
        let total_meta_vecs = edge_m * n_sub;
        for iter in 0..total_meta_vecs.div_ceil(wg_lanes) {
            let slot_u32 = if iter == 0 {
                lane_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Add,
                    copy(lane_u32),
                    c32((iter * wg_lanes) as u32),
                )
            };
            let clamped_u32 = if total_meta_vecs.is_multiple_of(wg_lanes) {
                slot_u32
            } else {
                bin(
                    e,
                    Ty::U32,
                    BinOp::Min,
                    copy(slot_u32),
                    c32((total_meta_vecs - 1) as u32),
                )
            };
            let r = u32_to_usize(e, clamped_u32);
            let act_row = map_row(e, r);
            let row_word = bin(e, Ty::Usize, BinOp::Mul, copy(act_row), copy(state.w_row));
            let g_idx = bin(e, Ty::Usize, BinOp::Add, copy(row_word), copy(wb_meta_off));
            let vec_val = e.let_(
                i32x2_ty.clone(),
                Rvalue::VectorLoad {
                    place: elem(activation, g_idx),
                    align_bytes: 8,
                },
            );
            let lds_base = bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(2));
            for j in 0..2u32 {
                let raw_j = e.let_(
                    Ty::I32,
                    Rvalue::VectorExtract {
                        vector: copy(vec_val),
                        lane: j,
                    },
                );
                let u_j = e.let_(
                    Ty::U32,
                    Rvalue::Bitcast {
                        to: Ty::U32,
                        operand: copy(raw_j),
                    },
                );
                let lds_idx = if j == 0 {
                    lds_base
                } else {
                    bin(e, Ty::Usize, BinOp::Add, copy(lds_base), cu(j as usize))
                };
                e.write_lds(A_META_LDS_ARRAY, copy(lds_idx), copy(u_j));
            }
        }
    }
}

/// Read `(d_x, sum_x)` from `A_META_LDS_ARRAY` at `r_meta_base + const_off` for one `(row, sub, half)`,
/// keeping only 1-2 `f32` registers live per row during rescaling.
fn read_a_meta_from_lds(
    e: &mut Emit,
    r_meta_base: Local,
    const_off: usize,
    k_step: usize,
    half: usize,
    needs_sum: bool,
    conversions: RoundingConversions,
) -> (Local, Option<Local>) {
    let base = add_const_us(e, r_meta_base, const_off);
    let meta0 = e.read_lds(Ty::U32, A_META_LDS_ARRAY, copy(base));
    let d_bits = bin(e, Ty::U32, BinOp::BitAnd, copy(meta0), c32(0xffff));
    let d_x = emit_f16_bits_to_f32(e, conversions, d_bits);
    let sum_x = if !needs_sum {
        None
    } else if k_step == 32 {
        let s_bits = bin(e, Ty::U32, BinOp::Shr, copy(meta0), c32(16));
        Some(emit_f16_bits_to_f32(e, conversions, s_bits))
    } else {
        let base1 = bin(e, Ty::Usize, BinOp::Add, copy(base), cu(1));
        let meta1 = e.read_lds(Ty::U32, A_META_LDS_ARRAY, copy(base1));
        let s_bits = if half == 0 {
            bin(e, Ty::U32, BinOp::BitAnd, copy(meta1), c32(0xffff))
        } else {
            bin(e, Ty::U32, BinOp::Shr, copy(meta1), c32(16))
        };
        Some(emit_f16_bits_to_f32(e, conversions, s_bits))
    };
    (d_x, sum_x)
}

/// Accumulate `(scale_w * d_x) * (acc_i32 as f32) + signed_min_w * sum_x` into `acc_f32`.
fn emit_rescale_accumulate(
    e: &mut Emit,
    acc_f32: Local,
    acc_i32: Local,
    (scale_w, signed_min_w): (Local, Option<Local>),
    (d_x, sum_x): (Local, Option<Local>),
) {
    let prod_scale = bin(e, Ty::F32, BinOp::Mul, copy(scale_w), copy(d_x));
    let acc_as_f32 = e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(acc_i32),
        },
    );
    let mut updated = e.let_(
        Ty::F32,
        Rvalue::MulAdd(copy(prod_scale), copy(acc_as_f32), copy(acc_f32)),
    );
    if let (Some(mw), Some(sx)) = (signed_min_w, sum_x) {
        updated = e.let_(Ty::F32, Rvalue::MulAdd(copy(mw), copy(sx), copy(updated)));
    }
    e.assign(Place::local(acc_f32), Rvalue::Use(copy(updated)));
}

struct IntMmaParams {
    waves_n: usize,
    frag_rows: usize,
    frag_cols: usize,
    edge_m: usize,
    n_sub: usize,
    layout: LaneMap,
    lane: Local,
    conversions: RoundingConversions,
}

/// Compute all `n_sub` 32-element `Q8_1` sub-blocks for one staged weight block via
/// `WmmaDtype::S8` `16x16x16` (`WmmaLoadLds` for A + `WmmaPackS8` for B unpacked in registers from
/// `W_LDS_ARRAY` + `WmmaMma` + `WmmaElemRead` rescale).
fn emit_int_mma_wb(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    lane_acc: &LaneAccumulators,
    p: IntMmaParams,
) {
    let subgroup = p.layout.subgroup_lanes() as usize;
    let wave = bin(e, Ty::Usize, BinOp::Div, copy(p.lane), cu(subgroup));
    let in_wave = bin(e, Ty::Usize, BinOp::Rem, copy(p.lane), cu(subgroup));
    let wave_row = bin(e, Ty::Usize, BinOp::Div, copy(wave), cu(p.waves_n));
    let wave_col = bin(e, Ty::Usize, BinOp::Rem, copy(wave), cu(p.waves_n));
    let row_origin = bin(
        e,
        Ty::Usize,
        BinOp::Mul,
        copy(wave_row),
        cu(p.frag_rows * 16),
    );
    let col_origin = bin(
        e,
        Ty::Usize,
        BinOp::Mul,
        copy(wave_col),
        cu(p.frag_cols * 16),
    );
    let needs_min = info.min.is_some() || info.sub_min.is_some();

    let a_frag_ty = Ty::Fragment(FragmentTy::matrix_major(
        WmmaMat::A,
        WmmaDtype::S8,
        WmmaShape::M16N16K16,
        FragmentMajor::Row,
    ));
    let b_frag_ty = Ty::Fragment(FragmentTy::matrix_major(
        WmmaMat::B,
        WmmaDtype::S8,
        WmmaShape::M16N16K16,
        FragmentMajor::Col,
    ));
    let acc_frag_ty = Ty::Fragment(FragmentTy::accumulator(WmmaDtype::S8, WmmaShape::M16N16K16));

    let a_frags: Vec<Local> = (0..p.frag_rows)
        .map(|_| e.fresh(a_frag_ty.clone(), true))
        .collect();
    let b_frags: Vec<Local> = (0..p.frag_cols)
        .map(|_| e.fresh(b_frag_ty.clone(), true))
        .collect();
    let acc_frags: Vec<Local> = if info.k_step == 32 {
        (0..p.frag_rows * p.frag_cols)
            .map(|_| e.fresh(acc_frag_ty.clone(), true))
            .collect()
    } else {
        // When `k_step == 16`, each `(fi, fj)` fragment is zeroed, multiplied once, and rescaled
        // immediately, so one reusable accumulator fragment (8 registers instead of `4 * 8 = 32`)
        // suffices and cuts peak VGPR pressure significantly on `Q6_K`/`Q2_K`/`Q3_K`.
        vec![e.fresh(acc_frag_ty.clone(), true)]
    };

    // Single base address per operand family (all per-fragment/per-row/per-col offsets are
    // compile-time constants added on demand so address registers stay minimal).
    let a_row0_base = bin(e, Ty::Usize, BinOp::Mul, copy(row_origin), cu(8));
    let r_meta_base = bin(e, Ty::Usize, BinOp::Mul, copy(lane_acc.r_base), cu(2));
    let c_w_base = bin(
        e,
        Ty::Usize,
        BinOp::Mul,
        copy(lane_acc.c_base),
        cu(info.w_stride_words),
    );

    enum BColBase {
        Nvptx {
            tid_u32: Local,
            tid_us: Local,
            b_base0: Local,
        },
        Rdna3 {
            b_base0: Local,
        },
        CdnaMfma {
            group_u32: Local,
            group_us: Local,
            b_base0: Local,
        },
    }
    let b_col_base = match p.layout {
        LaneMap::NvptxM16N8K16 => {
            let group = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(4));
            let tid_us = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(4));
            let tid_u32 = usize_to_u32(e, tid_us);
            let col0 = bin(e, Ty::Usize, BinOp::Add, copy(col_origin), copy(group));
            let b_base0 = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(col0),
                cu(info.w_stride_words),
            );
            BColBase::Nvptx {
                tid_u32,
                tid_us,
                b_base0,
            }
        }
        LaneMap::Rdna3 => BColBase::Rdna3 { b_base0: c_w_base },
        LaneMap::CdnaMfma => {
            let group_us = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(16));
            let group_u32 = usize_to_u32(e, group_us);
            BColBase::CdnaMfma {
                group_u32,
                group_us,
                b_base0: c_w_base,
            }
        }
    };

    // Hoist block-wide Scale and Min headers once per `wb` for each owned output column.
    let hoisted_cols: Vec<HoistedColFactors> = lane_acc
        .col_offsets
        .iter()
        .map(|&col_off| {
            let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
            emit_hoist_block_factors(e, info, W_LDS_ARRAY, cb, p.conversions)
        })
        .collect();

    let n_cols = lane_acc.col_offsets.len();

    for sub in 0..p.n_sub {
        let sub_code_off = sub * p.edge_m * 8;
        let sub_meta_off = sub * p.edge_m * 2;
        let sub_k_base = (sub * 32) as u32;

        let emit_load_ab = |e: &mut Emit, half: usize| {
            let const_k_half = sub_k_base + (half * 16) as u32;
            for (fi, &a_dst) in a_frags.iter().enumerate() {
                let base = add_const_us(e, a_row0_base, sub_code_off + fi * 16 * 8 + half * 4);
                e.push(Statement::WmmaLoadLds {
                    role: FragmentRole::Matrix(WmmaMat::A),
                    dtype: WmmaDtype::S8,
                    shape: WmmaShape::M16N16K16,
                    array: A_CODES_LDS_ARRAY,
                    base: copy(base),
                    major: FragmentMajor::Row,
                    stride: 8,
                    dst: a_dst,
                });
            }
            for (fj, &b_dst) in b_frags.iter().enumerate() {
                let fj_w_off = fj * 16 * info.w_stride_words;
                let words: Vec<Operand> = match b_col_base {
                    BColBase::Nvptx {
                        tid_u32,
                        tid_us,
                        b_base0,
                    } => {
                        let base0 = add_const_us(e, b_base0, fj_w_off);
                        let base1 = add_const_us(e, b_base0, fj_w_off + 8 * info.w_stride_words);
                        let w0 = emit_unpack_s8x4_const_half_tid(
                            e,
                            info,
                            W_LDS_ARRAY,
                            base0,
                            const_k_half,
                            tid_u32,
                            tid_us,
                        );
                        let w1 = emit_unpack_s8x4_const_half_tid(
                            e,
                            info,
                            W_LDS_ARRAY,
                            base1,
                            const_k_half,
                            tid_u32,
                            tid_us,
                        );
                        vec![copy(w0), copy(w1)]
                    }
                    BColBase::Rdna3 { b_base0 } => {
                        let base = add_const_us(e, b_base0, fj_w_off);
                        (0..4u32)
                            .map(|w_idx| {
                                let w = emit_unpack_s8x4_const(
                                    e,
                                    info,
                                    W_LDS_ARRAY,
                                    base,
                                    const_k_half + w_idx * 4,
                                );
                                copy(w)
                            })
                            .collect()
                    }
                    BColBase::CdnaMfma {
                        group_u32,
                        group_us,
                        b_base0,
                    } => {
                        let base = add_const_us(e, b_base0, fj_w_off);
                        let w = emit_unpack_s8x4_const_half_tid(
                            e,
                            info,
                            W_LDS_ARRAY,
                            base,
                            const_k_half,
                            group_u32,
                            group_us,
                        );
                        vec![copy(w)]
                    }
                };
                e.push(Statement::WmmaPackS8 {
                    which: WmmaMat::B,
                    layout: p.layout,
                    words: words.into_boxed_slice(),
                    dst: b_dst,
                });
            }
        };

        let emit_rescale_frag =
            |e: &mut Emit,
             fi: usize,
             fj: usize,
             frag: Local,
             half: usize,
             w_factors: &[super::lds::SubBlockFactors]| {
                match p.layout {
                    LaneMap::NvptxM16N8K16 => {
                        for r_idx in 0..2usize {
                            let ri = fi * 2 + r_idx;
                            let am = read_a_meta_from_lds(
                                e,
                                r_meta_base,
                                sub_meta_off + lane_acc.row_offsets[ri] * 2,
                                info.k_step,
                                half,
                                needs_min,
                                p.conversions,
                            );
                            for c_idx in 0..4usize {
                                let ci = fj * 4 + c_idx;
                                let ev = (c_idx / 2) * 4 + r_idx * 2 + (c_idx % 2);
                                let acc_i32 = e.fresh(Ty::I32, true);
                                e.push(Statement::WmmaElemRead {
                                    src: frag,
                                    idx: ev as u8,
                                    dst: acc_i32,
                                });
                                let wf = w_factors[ci];
                                emit_rescale_accumulate(
                                    e,
                                    lane_acc.accs[ri * n_cols + ci],
                                    acc_i32,
                                    (wf.scale_w, wf.signed_min_w),
                                    am,
                                );
                            }
                        }
                    }
                    LaneMap::Rdna3 | LaneMap::CdnaMfma => {
                        let ci = fj;
                        let wf = w_factors[ci];
                        let elems = p.layout.accumulator_elements() as usize;
                        for ev in 0..elems {
                            let ri = fi * elems + ev;
                            let am = read_a_meta_from_lds(
                                e,
                                r_meta_base,
                                sub_meta_off + lane_acc.row_offsets[ri] * 2,
                                info.k_step,
                                half,
                                needs_min,
                                p.conversions,
                            );
                            let acc_i32 = e.fresh(Ty::I32, true);
                            e.push(Statement::WmmaElemRead {
                                src: frag,
                                idx: ev as u8,
                                dst: acc_i32,
                            });
                            emit_rescale_accumulate(
                                e,
                                lane_acc.accs[ri * n_cols + ci],
                                acc_i32,
                                (wf.scale_w, wf.signed_min_w),
                                am,
                            );
                        }
                    }
                }
            };

        if info.k_step == 32 {
            for &acc in &acc_frags {
                e.push(Statement::WmmaZero {
                    dtype: WmmaDtype::S8,
                    shape: WmmaShape::M16N16K16,
                    dst: acc,
                });
            }
            for half in 0..2usize {
                emit_load_ab(e, half);
                for fi in 0..p.frag_rows {
                    for fj in 0..p.frag_cols {
                        let acc = acc_frags[fi * p.frag_cols + fj];
                        e.push(Statement::WmmaMma {
                            dtype: WmmaDtype::S8,
                            shape: WmmaShape::M16N16K16,
                            a: a_frags[fi],
                            b: b_frags[fj],
                            c: acc,
                            dst: acc,
                        });
                    }
                }
            }
            let w_factors: Vec<_> = lane_acc
                .col_offsets
                .iter()
                .zip(hoisted_cols.iter())
                .map(|(&col_off, &hoisted)| {
                    let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
                    emit_decode_subblock_factors_const(
                        e,
                        info,
                        W_LDS_ARRAY,
                        cb,
                        hoisted,
                        sub_k_base,
                        p.conversions,
                    )
                })
                .collect();
            for fi in 0..p.frag_rows {
                for fj in 0..p.frag_cols {
                    emit_rescale_frag(e, fi, fj, acc_frags[fi * p.frag_cols + fj], 0, &w_factors);
                }
            }
        } else {
            let single_acc = acc_frags[0];
            for half in 0..2usize {
                let const_k0 = sub_k_base + (half * 16) as u32;
                emit_load_ab(e, half);
                let w_factors: Vec<_> = lane_acc
                    .col_offsets
                    .iter()
                    .zip(hoisted_cols.iter())
                    .map(|(&col_off, &hoisted)| {
                        let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
                        emit_decode_subblock_factors_const(
                            e,
                            info,
                            W_LDS_ARRAY,
                            cb,
                            hoisted,
                            const_k0,
                            p.conversions,
                        )
                    })
                    .collect();
                for (fi, &a_frag) in a_frags.iter().enumerate() {
                    for (fj, &b_frag) in b_frags.iter().enumerate() {
                        e.push(Statement::WmmaZero {
                            dtype: WmmaDtype::S8,
                            shape: WmmaShape::M16N16K16,
                            dst: single_acc,
                        });
                        e.push(Statement::WmmaMma {
                            dtype: WmmaDtype::S8,
                            shape: WmmaShape::M16N16K16,
                            a: a_frag,
                            b: b_frag,
                            c: single_acc,
                            dst: single_acc,
                        });
                        emit_rescale_frag(e, fi, fj, single_acc, half, &w_factors);
                    }
                }
            }
        }
    }
}

/// Compute all `n_sub` 32-element `Q8_1` sub-blocks for one staged weight block via
/// `Rvalue::Dot4I8Signed`, hoisting block-wide `Scale`/`Min` headers once per `wb` and unrolling
/// `sub in 0..n_sub` with compile-time bit offsets.
fn emit_int_dot4_wb(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    lane_acc: &LaneAccumulators,
    edge_m: usize,
    n_sub: usize,
    conversions: RoundingConversions,
) {
    let needs_min = info.min.is_some() || info.sub_min.is_some();
    let n_rows = lane_acc.row_offsets.len();
    let n_cols = lane_acc.col_offsets.len();
    let slices = 32 / info.k_step;
    let words_per_slice = info.k_step / 4;

    let c_w_base = bin(
        e,
        Ty::Usize,
        BinOp::Mul,
        copy(lane_acc.c_base),
        cu(info.w_stride_words),
    );
    let r_code_base = bin(e, Ty::Usize, BinOp::Mul, copy(lane_acc.r_base), cu(8));
    let r_meta_base = bin(e, Ty::Usize, BinOp::Mul, copy(lane_acc.r_base), cu(2));

    let hoisted_cols: Vec<HoistedColFactors> = lane_acc
        .col_offsets
        .iter()
        .map(|&col_off| {
            let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
            emit_hoist_block_factors(e, info, W_LDS_ARRAY, cb, conversions)
        })
        .collect();

    for sub in 0..n_sub {
        let sub_code_off = sub * edge_m * 8;
        let sub_meta_off = sub * edge_m * 2;
        let sub_k_base = (sub * 32) as u32;

        for half in 0..slices {
            let const_k0 = sub_k_base + (half * info.k_step) as u32;
            let mut acc_i32: Vec<Local> = (0..n_rows * n_cols)
                .map(|_| e.let_(Ty::I32, Rvalue::Use(Operand::Const(Constant::I32(0)))))
                .collect();

            let word_base = half * words_per_slice;
            for w in 0..words_per_slice {
                let const_k = const_k0 + (w * 4) as u32;
                let a_words: Vec<Local> = lane_acc
                    .row_offsets
                    .iter()
                    .map(|&row_off| {
                        let idx = add_const_us(
                            e,
                            r_code_base,
                            sub_code_off + row_off * 8 + word_base + w,
                        );
                        e.read_lds(Ty::U32, A_CODES_LDS_ARRAY, copy(idx))
                    })
                    .collect();
                let b_words: Vec<Local> = lane_acc
                    .col_offsets
                    .iter()
                    .map(|&col_off| {
                        let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
                        emit_unpack_s8x4_const(e, info, W_LDS_ARRAY, cb, const_k)
                    })
                    .collect();
                for (ri, &a_word) in a_words.iter().enumerate() {
                    for (ci, &b_word) in b_words.iter().enumerate() {
                        let idx = ri * n_cols + ci;
                        let next = e.let_(
                            Ty::I32,
                            Rvalue::Dot4I8Signed {
                                a: copy(a_word),
                                b: copy(b_word),
                                acc: copy(acc_i32[idx]),
                            },
                        );
                        acc_i32[idx] = next;
                    }
                }
            }

            let w_factors: Vec<_> = lane_acc
                .col_offsets
                .iter()
                .zip(hoisted_cols.iter())
                .map(|(&col_off, &hoisted)| {
                    let cb = add_const_us(e, c_w_base, col_off * info.w_stride_words);
                    emit_decode_subblock_factors_const(
                        e,
                        info,
                        W_LDS_ARRAY,
                        cb,
                        hoisted,
                        const_k0,
                        conversions,
                    )
                })
                .collect();

            for (ri, &row_off) in lane_acc.row_offsets.iter().enumerate() {
                let am = read_a_meta_from_lds(
                    e,
                    r_meta_base,
                    sub_meta_off + row_off * 2,
                    info.k_step,
                    half,
                    needs_min,
                    conversions,
                );
                for (ci, &wf) in w_factors.iter().enumerate() {
                    let idx = ri * n_cols + ci;
                    emit_rescale_accumulate(
                        e,
                        lane_acc.accs[idx],
                        acc_i32[idx],
                        (wf.scale_w, wf.signed_min_w),
                        am,
                    );
                }
            }
        }
    }
}
