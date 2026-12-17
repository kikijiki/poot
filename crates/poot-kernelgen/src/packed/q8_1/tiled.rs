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
    Q8_1BlockInfo, RawWeightStage, emit_decode_subblock_factors, emit_stage_raw_weight_blocks,
    emit_unpack_s8x4_from_lds,
};
use super::quantize::emit_f16_bits_to_f32;
use crate::KernelGenError;
use crate::PackedRows;
use crate::contraction::{BoundEpilogue, Epilogue, emit_poison};
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta};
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

/// Workgroup-local array indices for tiled `Q8_1` packed contractions.
pub(crate) const W_LDS_ARRAY: u8 = 0;
const A_CODES_LDS_ARRAY: u8 = 1;
const A_META_LDS_ARRAY: u8 = 2;

/// Owned accumulator coordinates and persistent `f32` registers for one lane.
struct LaneAccumulators {
    /// Tile-relative row index for each owned row (`0..edge_m`).
    rows: Vec<Local>,
    /// Tile-relative column index for each owned column (`0..edge_n`).
    cols: Vec<Local>,
    /// Persistent `Ty::F32` accumulators in row-major `[rows.len() * cols.len()]` order.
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
    slab_bytes: Option<Local>,
    poison: Option<Local>,
    occupied: Option<Local>,
    groups: Option<Local>,
}

/// Generate a tiled `Q8_1` `PackedContraction` body for `format`, `rows`, `schedule`, and optional
/// `epilogue`.
pub(crate) fn packed_q8_1_tiled_body(
    name: &str,
    format: WeightFormat,
    rows: PackedRows,
    schedule: Q8_1Schedule,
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
    let sub = al.add(Ty::Usize, true);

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
        (edge_m, edge_n),
        (gx, gy),
        (words, groups_param, metadata, out),
    );
    let lane_acc = emit_lane_accumulators(&mut setup_e, schedule, lane);
    setup_e.assign(Place::local(wb), Rvalue::Use(copy(state.wb_start)));
    let setup_stmts = setup_e.take();

    // Fixed CFG layout:
    // 3: setup -> (occupied ? 4 : ret_bb) or goto 4
    // 4: wb_head (wb < wb_end ? 5 : store_start)
    // 5: wb_stage_w (stage raw weight blocks; sub = 0; goto 6)
    // 6: sub_head (sub < n_sub ? 7 : 9)
    // 7: sub_stage_a (stage Q8_1 A codes + meta; barrier -> 8)
    // 8: sub_compute (IntMma or IntDot4 + rescale; sub += 1; barrier -> 6)
    // 9: wb_next (wb += 1; goto 4)
    // 10 .. 10 + 2 * cells: guarded stores
    // ret_bb = 10 + 2 * cells: Return
    const WB_HEAD: u32 = 4;
    const WB_STAGE_W: u32 = 5;
    const SUB_HEAD: u32 = 6;
    const SUB_STAGE_A: u32 = 7;
    const SUB_COMPUTE: u32 = 8;
    const WB_NEXT: u32 = 9;
    const STORE_START: u32 = 10;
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
        terminator: guard(wb_ok, STORE_START, WB_STAGE_W),
    };

    // Block 5: stage raw weight blocks for `wb` into W_LDS_ARRAY, set sub = 0.
    let mut e = Emit::new(&mut al);
    emit_stage_raw_weight_blocks(
        &mut e,
        &RawWeightStage {
            info: &info,
            w_lds_array: W_LDS_ARRAY,
            words_buf: words,
            last_word_idx: state.last_word_idx,
            slab_bytes: state.slab_bytes,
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
    e.assign(Place::local(sub), Rvalue::Use(cu(0)));
    let bb5 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: SUB_HEAD },
        },
    };

    // Block 6: sub_head.
    let mut e = Emit::new(&mut al);
    let sub_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(sub), cu(n_sub));
    let bb6 = BasicBlock {
        statements: e.take(),
        terminator: guard(sub_ok, WB_NEXT, SUB_STAGE_A),
    };

    // Block 7: stage A codes (`edge_m * 8`) and A meta (`edge_m * 2`) for `q8_block = wb * n_sub + sub`.
    let mut e = Emit::new(&mut al);
    emit_stage_q8_1_activation(
        &mut e,
        &state,
        ActivationStage {
            activation,
            wb,
            sub,
            n_sub,
            lane,
            edge_m,
            wg_lanes,
        },
    );
    let bb7 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: SUB_COMPUTE },
        },
    };

    // Block 8: compute 32 K elements via IntMma or IntDot4, rescale into persistent f32 accs, sub += 1.
    let mut e = Emit::new(&mut al);
    match schedule {
        Q8_1Schedule::IntMma {
            waves_n,
            frag_rows,
            frag_cols,
            layout,
            ..
        } => {
            emit_int_mma_subblock(
                &mut e,
                &info,
                &lane_acc,
                IntMmaParams {
                    waves_n: waves_n as usize,
                    frag_rows: frag_rows as usize,
                    frag_cols: frag_cols as usize,
                    layout,
                    lane,
                    sub,
                    conversions,
                },
            );
        }
        Q8_1Schedule::IntDot4 { .. } => {
            emit_int_dot4_subblock(&mut e, &info, &lane_acc, sub, conversions);
        }
    }
    let next_sub = bin(&mut e, Ty::Usize, BinOp::Add, copy(sub), cu(1));
    e.assign(Place::local(sub), Rvalue::Use(copy(next_sub)));
    let bb8 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: SUB_HEAD },
        },
    };

    // Block 9: wb_next.
    let mut e = Emit::new(&mut al);
    let next_wb = bin(&mut e, Ty::Usize, BinOp::Add, copy(wb), cu(1));
    e.assign(Place::local(wb), Rvalue::Use(copy(next_wb)));
    let bb9 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: WB_HEAD },
        },
    };

    let mut blocks = vec![bb0, bb1, bb2, bb3, bb4, bb5, bb6, bb7, bb8, bb9];

    // Guarded stores for every owned (row, col) cell.
    let bound_epilogue = epilogue.map(|ep| BoundEpilogue {
        epilogue: ep,
        leaves: &leaves,
        lanes: &lanes,
    });
    let n_cols = lane_acc.cols.len();
    for (ri, &row_in_tile) in lane_acc.rows.iter().enumerate() {
        for (ci, &col_in_tile) in lane_acc.cols.iter().enumerate() {
            let acc_local = lane_acc.accs[ri * n_cols + ci];
            let check_bb = blocks.len() as u32;
            let write_bb = check_bb + 1;
            let next_bb = check_bb + 2;

            let mut e = Emit::new(&mut al);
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
            len: (edge_m * 8) as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (edge_m * 2) as u32,
        },
    ];
    Ok(body)
}

fn emit_setup(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    rows: PackedRows,
    (edge_m, edge_n): (usize, usize),
    (gx, gy): (Local, Local),
    (words, groups_param, metadata, out): (Local, Option<Local>, Local, Local),
) -> SetupState {
    let k = emit_read_meta(e, metadata, META_K);
    let out_per_block = emit_read_meta(e, metadata, META_OUT_PER_BLOCK);
    let m_per_block = emit_read_meta(e, metadata, META_M_PER_BLOCK);
    let x_groups = emit_read_meta(e, metadata, META_X_GROUPS);
    let tile_offset = emit_read_meta(e, metadata, META_TILE_OFFSET);

    let blocks_per_row = bin(e, Ty::Usize, BinOp::Div, copy(k), cu(info.layout.values));
    let b_blocks = bin(e, Ty::Usize, BinOp::Div, copy(k), cu(32));
    // q8_1_row_words(k) = 8 * b + ceil(2 * b / 4) * 4
    let w_row = {
        let code_words = bin(e, Ty::Usize, BinOp::Mul, copy(b_blocks), cu(8));
        let meta_raw = bin(e, Ty::Usize, BinOp::Mul, copy(b_blocks), cu(2));
        let meta_p3 = bin(e, Ty::Usize, BinOp::Add, copy(meta_raw), cu(3));
        let meta_q = bin(e, Ty::Usize, BinOp::Div, copy(meta_p3), cu(4));
        let meta_pad = bin(e, Ty::Usize, BinOp::Mul, copy(meta_q), cu(4));
        bin(e, Ty::Usize, BinOp::Add, copy(code_words), copy(meta_pad))
    };

    let words_len = e.let_(Ty::Usize, Rvalue::Len(Place::local(words)));
    let last_word_idx = bin(e, Ty::Usize, BinOp::Sub, copy(words_len), cu(1));

    let flat_tile = {
        let y_off = bin(e, Ty::Usize, BinOp::Mul, copy(gy), copy(x_groups));
        let g = bin(e, Ty::Usize, BinOp::Add, copy(y_off), copy(gx));
        bin(e, Ty::Usize, BinOp::Add, copy(tile_offset), copy(g))
    };
    let tiles_m = {
        let p = bin(e, Ty::Usize, BinOp::Add, copy(m_per_block), cu(edge_m - 1));
        bin(e, Ty::Usize, BinOp::Div, copy(p), cu(edge_m))
    };
    let tiles_n = {
        let p = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(out_per_block),
            cu(edge_n - 1),
        );
        bin(e, Ty::Usize, BinOp::Div, copy(p), cu(edge_n))
    };
    let tiles_per_block = bin(e, Ty::Usize, BinOp::Mul, copy(tiles_m), copy(tiles_n));
    let out_len = e.let_(Ty::Usize, Rvalue::Len(Place::local(out)));

    match rows {
        PackedRows::Blocks => {
            let split_k = emit_read_meta(e, metadata, META_SPLIT_K);
            let single_out_elems = bin(e, Ty::Usize, BinOp::Div, copy(out_len), copy(split_k));
            let elems_per_block = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(m_per_block),
                copy(out_per_block),
            );
            let n_blocks = bin(
                e,
                Ty::Usize,
                BinOp::Div,
                copy(single_out_elems),
                copy(elems_per_block),
            );
            let base_tiles = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(n_blocks),
                copy(tiles_per_block),
            );
            let total_tiles = bin(e, Ty::Usize, BinOp::Mul, copy(split_k), copy(base_tiles));
            let in_grid = bin(e, Ty::Bool, BinOp::Lt, copy(flat_tile), copy(total_tiles));
            let last_tile = bin(e, Ty::Usize, BinOp::Sub, copy(total_tiles), cu(1));
            let safe_tile = bin(e, Ty::Usize, BinOp::Min, copy(flat_tile), copy(last_tile));
            let split_idx = bin(e, Ty::Usize, BinOp::Div, copy(safe_tile), copy(base_tiles));
            let spatial_tile = bin(e, Ty::Usize, BinOp::Rem, copy(safe_tile), copy(base_tiles));
            let block_idx = bin(
                e,
                Ty::Usize,
                BinOp::Div,
                copy(spatial_tile),
                copy(tiles_per_block),
            );
            let rem = bin(
                e,
                Ty::Usize,
                BinOp::Rem,
                copy(spatial_tile),
                copy(tiles_per_block),
            );
            let tile_row = bin(e, Ty::Usize, BinOp::Div, copy(rem), copy(tiles_n));
            let tile_col = bin(e, Ty::Usize, BinOp::Rem, copy(rem), copy(tiles_n));
            let row_base = bin(e, Ty::Usize, BinOp::Mul, copy(tile_row), cu(edge_m));
            let col_base = bin(e, Ty::Usize, BinOp::Mul, copy(tile_col), cu(edge_n));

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

            let split_m1 = bin(e, Ty::Usize, BinOp::Sub, copy(split_k), cu(1));
            let wb_p = bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(blocks_per_row),
                copy(split_m1),
            );
            let wb_per_slice = bin(e, Ty::Usize, BinOp::Div, copy(wb_p), copy(split_k));
            let wb_start_raw = bin(
                e,
                Ty::Usize,
                BinOp::Mul,
                copy(split_idx),
                copy(wb_per_slice),
            );
            let wb_start = bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(wb_start_raw),
                copy(blocks_per_row),
            );
            let wb_end_raw = bin(e, Ty::Usize, BinOp::Add, copy(wb_start), copy(wb_per_slice));
            let wb_end = bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(wb_end_raw),
                copy(blocks_per_row),
            );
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
                slab_bytes: None,
                poison: None,
                occupied: None,
                groups: None,
            }
        }
        PackedRows::Indexed => {
            let groups = groups_param.expect("Indexed has groups param");
            let experts = emit_read_meta(e, metadata, META_EXPERTS);
            let slab_words = emit_read_meta(e, metadata, META_SLAB_WORDS);
            let m_rows = bin(e, Ty::Usize, BinOp::Div, copy(out_len), copy(out_per_block));
            let in_grid = bin(
                e,
                Ty::Bool,
                BinOp::Lt,
                copy(flat_tile),
                copy(tiles_per_block),
            );
            let last_tile = bin(e, Ty::Usize, BinOp::Sub, copy(tiles_per_block), cu(1));
            let safe_tile = bin(e, Ty::Usize, BinOp::Min, copy(flat_tile), copy(last_tile));
            let tile_row = bin(e, Ty::Usize, BinOp::Div, copy(safe_tile), copy(tiles_n));
            let tile_col = bin(e, Ty::Usize, BinOp::Rem, copy(safe_tile), copy(tiles_n));
            let row_base = bin(e, Ty::Usize, BinOp::Mul, copy(tile_row), cu(edge_m));
            let col_base = bin(e, Ty::Usize, BinOp::Mul, copy(tile_col), cu(edge_n));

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
            let slab_bytes = bin(e, Ty::Usize, BinOp::Mul, copy(slab_w), cu(4));
            let poison = emit_poison(e, valid_expert);

            let max_row = bin(e, Ty::Usize, BinOp::Sub, copy(m_rows), cu(1));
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
                slab_bytes: Some(slab_bytes),
                poison: Some(poison),
                occupied: Some(occupied),
                groups: Some(groups),
            }
        }
    }
}

fn emit_lane_accumulators(e: &mut Emit, schedule: Q8_1Schedule, lane: Local) -> LaneAccumulators {
    let (rows, cols) = match schedule {
        Q8_1Schedule::IntMma {
            waves_n,
            frag_rows,
            frag_cols,
            layout,
            ..
        } => {
            let wave = bin(e, Ty::Usize, BinOp::Div, copy(lane), cu(32));
            let in_wave = bin(e, Ty::Usize, BinOp::Rem, copy(lane), cu(32));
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
                    let rows: Vec<Local> = (0..frag_rows as usize)
                        .flat_map(|fi| (0..2usize).map(move |r| fi * 16 + r * 8))
                        .map(|off| bin(e, Ty::Usize, BinOp::Add, copy(r_base), cu(off)))
                        .collect();
                    let cols: Vec<Local> = (0..frag_cols as usize)
                        .flat_map(|fj| (0..4usize).map(move |c| fj * 16 + (c / 2) * 8 + (c % 2)))
                        .map(|off| bin(e, Ty::Usize, BinOp::Add, copy(c_base), cu(off)))
                        .collect();
                    (rows, cols)
                }
                LaneMap::Rdna3 => {
                    let half = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(16));
                    let rc = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(16));
                    let r_base = bin(e, Ty::Usize, BinOp::Add, copy(row_origin), copy(half));
                    let c_base = bin(e, Ty::Usize, BinOp::Add, copy(col_origin), copy(rc));
                    let rows = (0..frag_rows as usize)
                        .flat_map(|fi| (0..8usize).map(move |ev| fi * 16 + ev * 2))
                        .map(|off| bin(e, Ty::Usize, BinOp::Add, copy(r_base), cu(off)))
                        .collect();
                    let cols = (0..frag_cols as usize)
                        .map(|fj| bin(e, Ty::Usize, BinOp::Add, copy(c_base), cu(fj * 16)))
                        .collect();
                    (rows, cols)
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
            let rows = (0..reg_m as usize)
                .map(|i| bin(e, Ty::Usize, BinOp::Add, copy(lm), cu(i * lanes_m as usize)))
                .collect();
            let cols = (0..reg_n as usize)
                .map(|j| bin(e, Ty::Usize, BinOp::Add, copy(ln), cu(j * lanes_n as usize)))
                .collect();
            (rows, cols)
        }
    };
    let n_accs = rows.len() * cols.len();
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
    LaneAccumulators { rows, cols, accs }
}

struct ActivationStage {
    activation: Local,
    wb: Local,
    sub: Local,
    n_sub: usize,
    lane: Local,
    edge_m: usize,
    wg_lanes: usize,
}

/// Cooperatively stage one 32-element `Q8_1` activation sub-block (`edge_m * 8` code words into
/// `A_CODES_LDS_ARRAY`, `edge_m * 2` metadata words into `A_META_LDS_ARRAY`).
fn emit_stage_q8_1_activation(e: &mut Emit, state: &SetupState, stage: ActivationStage) {
    let ActivationStage {
        activation,
        wb,
        sub,
        n_sub,
        lane,
        edge_m,
        wg_lanes,
    } = stage;
    let q8_block = {
        let base = if n_sub == 1 {
            wb
        } else {
            bin(e, Ty::Usize, BinOp::Mul, copy(wb), cu(n_sub))
        };
        bin(e, Ty::Usize, BinOp::Add, copy(base), copy(sub))
    };
    let code_block_off = bin(e, Ty::Usize, BinOp::Mul, copy(q8_block), cu(8));
    let meta_plane_base = bin(e, Ty::Usize, BinOp::Mul, copy(state.b_blocks), cu(8));
    let meta_block_off = {
        let b2 = bin(e, Ty::Usize, BinOp::Mul, copy(q8_block), cu(2));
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
                bin(e, Ty::Usize, BinOp::Min, copy(actual), copy(state.max_row))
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

    // Stage Plane 0 codes: edge_m * 8 words.
    let total_code_words = edge_m * 8;
    for iter in 0..total_code_words.div_ceil(wg_lanes) {
        let slot = if iter == 0 {
            lane
        } else {
            bin(e, Ty::Usize, BinOp::Add, copy(lane), cu(iter * wg_lanes))
        };
        let clamped_slot = if total_code_words.is_multiple_of(wg_lanes) {
            slot
        } else {
            bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(slot),
                cu(total_code_words - 1),
            )
        };
        let r = bin(e, Ty::Usize, BinOp::Div, copy(clamped_slot), cu(8));
        let w = bin(e, Ty::Usize, BinOp::Rem, copy(clamped_slot), cu(8));
        let act_row = map_row(e, r);
        let row_word = bin(e, Ty::Usize, BinOp::Mul, copy(act_row), copy(state.w_row));
        let w_off = bin(e, Ty::Usize, BinOp::Add, copy(code_block_off), copy(w));
        let idx = bin(e, Ty::Usize, BinOp::Add, copy(row_word), copy(w_off));
        let raw = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(activation, idx))));
        let u_val = e.let_(
            Ty::U32,
            Rvalue::Bitcast {
                to: Ty::U32,
                operand: copy(raw),
            },
        );
        e.write_lds(A_CODES_LDS_ARRAY, copy(clamped_slot), copy(u_val));
    }

    // Stage Plane 1 metadata: edge_m * 2 words.
    let total_meta_words = edge_m * 2;
    for iter in 0..total_meta_words.div_ceil(wg_lanes) {
        let slot = if iter == 0 {
            lane
        } else {
            bin(e, Ty::Usize, BinOp::Add, copy(lane), cu(iter * wg_lanes))
        };
        let clamped_slot = if total_meta_words.is_multiple_of(wg_lanes) {
            slot
        } else {
            bin(
                e,
                Ty::Usize,
                BinOp::Min,
                copy(slot),
                cu(total_meta_words - 1),
            )
        };
        let r = bin(e, Ty::Usize, BinOp::Div, copy(clamped_slot), cu(2));
        let m = bin(e, Ty::Usize, BinOp::Rem, copy(clamped_slot), cu(2));
        let act_row = map_row(e, r);
        let row_word = bin(e, Ty::Usize, BinOp::Mul, copy(act_row), copy(state.w_row));
        let m_off = bin(e, Ty::Usize, BinOp::Add, copy(meta_block_off), copy(m));
        let idx = bin(e, Ty::Usize, BinOp::Add, copy(row_word), copy(m_off));
        let raw = e.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(activation, idx))));
        let u_val = e.let_(
            Ty::U32,
            Rvalue::Bitcast {
                to: Ty::U32,
                operand: copy(raw),
            },
        );
        e.write_lds(A_META_LDS_ARRAY, copy(clamped_slot), copy(u_val));
    }
}

/// Read `(d_x, sum_x)` from `A_META_LDS_ARRAY` for tile row `row_in_tile`, selecting `s_32` when
/// `k_step == 32`, `s_lo16` when `k_step == 16 && half == 0`, or `s_hi16` when `k_step == 16 && half == 1`.
fn read_a_meta_from_lds(
    e: &mut Emit,
    row_in_tile: Local,
    k_step: usize,
    half: usize,
    needs_sum: bool,
    conversions: RoundingConversions,
) -> (Local, Option<Local>) {
    let base = bin(e, Ty::Usize, BinOp::Mul, copy(row_in_tile), cu(2));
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
    layout: LaneMap,
    lane: Local,
    sub: Local,
    conversions: RoundingConversions,
}

/// Compute one 32-element `Q8_1` sub-block via `WmmaDtype::S8` `16x16x16` (`WmmaLoadLds` for A +
/// `WmmaPackS8` for B unpacked in registers from `W_LDS_ARRAY` + `WmmaMma` + `WmmaElemRead` rescale).
fn emit_int_mma_subblock(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    lane_acc: &LaneAccumulators,
    p: IntMmaParams,
) {
    let wave = bin(e, Ty::Usize, BinOp::Div, copy(p.lane), cu(32));
    let in_wave = bin(e, Ty::Usize, BinOp::Rem, copy(p.lane), cu(32));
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
    let sub_k0 = bin(e, Ty::Usize, BinOp::Mul, copy(p.sub), cu(32));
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
    let acc_frags: Vec<Local> = (0..p.frag_rows * p.frag_cols)
        .map(|_| e.fresh(acc_frag_ty.clone(), true))
        .collect();

    let emit_mma_half = |e: &mut Emit, half: usize| {
        let local_k_half = if half == 0 {
            sub_k0
        } else {
            bin(e, Ty::Usize, BinOp::Add, copy(sub_k0), cu(16))
        };
        for (fi, &a_dst) in a_frags.iter().enumerate() {
            let r0 = if fi == 0 {
                row_origin
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(row_origin), cu(fi * 16))
            };
            let base0 = bin(e, Ty::Usize, BinOp::Mul, copy(r0), cu(8));
            let base = if half == 0 {
                base0
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(base0), cu(4))
            };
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
            let c0 = if fj == 0 {
                col_origin
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(col_origin), cu(fj * 16))
            };
            let words: Vec<Operand> = match p.layout {
                LaneMap::NvptxM16N8K16 => {
                    let group = bin(e, Ty::Usize, BinOp::Div, copy(in_wave), cu(4));
                    let tid = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(4));
                    let k_off = bin(e, Ty::Usize, BinOp::Mul, copy(tid), cu(4));
                    let local_k = bin(e, Ty::Usize, BinOp::Add, copy(local_k_half), copy(k_off));
                    let col0 = bin(e, Ty::Usize, BinOp::Add, copy(c0), copy(group));
                    let col1 = bin(e, Ty::Usize, BinOp::Add, copy(col0), cu(8));
                    let base0 = bin(
                        e,
                        Ty::Usize,
                        BinOp::Mul,
                        copy(col0),
                        cu(info.w_stride_words),
                    );
                    let base1 = bin(
                        e,
                        Ty::Usize,
                        BinOp::Mul,
                        copy(col1),
                        cu(info.w_stride_words),
                    );
                    let w0 = emit_unpack_s8x4_from_lds(e, info, W_LDS_ARRAY, base0, local_k);
                    let w1 = emit_unpack_s8x4_from_lds(e, info, W_LDS_ARRAY, base1, local_k);
                    vec![copy(w0), copy(w1)]
                }
                LaneMap::Rdna3 => {
                    let rc = bin(e, Ty::Usize, BinOp::Rem, copy(in_wave), cu(16));
                    let col = bin(e, Ty::Usize, BinOp::Add, copy(c0), copy(rc));
                    let base = bin(e, Ty::Usize, BinOp::Mul, copy(col), cu(info.w_stride_words));
                    (0..4usize)
                        .map(|w_idx| {
                            let local_k = if w_idx == 0 {
                                local_k_half
                            } else {
                                bin(e, Ty::Usize, BinOp::Add, copy(local_k_half), cu(w_idx * 4))
                            };
                            let w = emit_unpack_s8x4_from_lds(e, info, W_LDS_ARRAY, base, local_k);
                            copy(w)
                        })
                        .collect()
                }
            };
            e.push(Statement::WmmaPackS8 {
                which: WmmaMat::B,
                layout: p.layout,
                words: words.into_boxed_slice(),
                dst: b_dst,
            });
        }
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
    };

    let emit_rescale = |e: &mut Emit, half: usize| {
        let local_k0 = if half == 0 {
            sub_k0
        } else {
            bin(e, Ty::Usize, BinOp::Add, copy(sub_k0), cu(16))
        };
        let a_meta: Vec<(Local, Option<Local>)> = lane_acc
            .rows
            .iter()
            .map(|&r| read_a_meta_from_lds(e, r, info.k_step, half, needs_min, p.conversions))
            .collect();
        let w_factors: Vec<_> = lane_acc
            .cols
            .iter()
            .map(|&c| {
                let base = bin(e, Ty::Usize, BinOp::Mul, copy(c), cu(info.w_stride_words));
                emit_decode_subblock_factors(e, info, W_LDS_ARRAY, base, local_k0, p.conversions)
            })
            .collect();
        let n_cols = lane_acc.cols.len();
        match p.layout {
            LaneMap::NvptxM16N8K16 => {
                for fi in 0..p.frag_rows {
                    for r_idx in 0..2usize {
                        let ri = fi * 2 + r_idx;
                        for fj in 0..p.frag_cols {
                            let frag = acc_frags[fi * p.frag_cols + fj];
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
                                    a_meta[ri],
                                );
                            }
                        }
                    }
                }
            }
            LaneMap::Rdna3 => {
                for fi in 0..p.frag_rows {
                    for ev in 0..8usize {
                        let ri = fi * 8 + ev;
                        for fj in 0..p.frag_cols {
                            let ci = fj;
                            let frag = acc_frags[fi * p.frag_cols + fj];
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
                                a_meta[ri],
                            );
                        }
                    }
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
        emit_mma_half(e, 0);
        emit_mma_half(e, 1);
        emit_rescale(e, 0);
    } else {
        for half in 0..2usize {
            for &acc in &acc_frags {
                e.push(Statement::WmmaZero {
                    dtype: WmmaDtype::S8,
                    shape: WmmaShape::M16N16K16,
                    dst: acc,
                });
            }
            emit_mma_half(e, half);
            emit_rescale(e, half);
        }
    }
}

/// Compute one 32-element `Q8_1` sub-block via `Rvalue::Dot4I8Signed` over `A_CODES_LDS_ARRAY` and
/// raw packed-block `W_LDS_ARRAY`, rescaling per `K_step` into persistent `f32` accumulators.
fn emit_int_dot4_subblock(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    lane_acc: &LaneAccumulators,
    sub: Local,
    conversions: RoundingConversions,
) {
    let sub_k0 = bin(e, Ty::Usize, BinOp::Mul, copy(sub), cu(32));
    let needs_min = info.min.is_some() || info.sub_min.is_some();
    let n_rows = lane_acc.rows.len();
    let n_cols = lane_acc.cols.len();
    let slices = 32 / info.k_step;
    let words_per_slice = info.k_step / 4;

    let col_bases: Vec<Local> = lane_acc
        .cols
        .iter()
        .map(|&c| bin(e, Ty::Usize, BinOp::Mul, copy(c), cu(info.w_stride_words)))
        .collect();
    let row_code_bases: Vec<Local> = lane_acc
        .rows
        .iter()
        .map(|&r| bin(e, Ty::Usize, BinOp::Mul, copy(r), cu(8)))
        .collect();

    for half in 0..slices {
        let local_k0 = if half == 0 {
            sub_k0
        } else {
            bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(sub_k0),
                cu(half * info.k_step),
            )
        };
        let a_meta: Vec<(Local, Option<Local>)> = lane_acc
            .rows
            .iter()
            .map(|&r| read_a_meta_from_lds(e, r, info.k_step, half, needs_min, conversions))
            .collect();
        let w_factors: Vec<_> = col_bases
            .iter()
            .map(|&base| {
                emit_decode_subblock_factors(e, info, W_LDS_ARRAY, base, local_k0, conversions)
            })
            .collect();

        let mut acc_i32: Vec<Local> = (0..n_rows * n_cols)
            .map(|_| e.let_(Ty::I32, Rvalue::Use(Operand::Const(Constant::I32(0)))))
            .collect();

        let word_base = half * words_per_slice;
        for w in 0..words_per_slice {
            let local_k = if w == 0 {
                local_k0
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(local_k0), cu(w * 4))
            };
            let a_words: Vec<Local> = row_code_bases
                .iter()
                .map(|&rb| {
                    let idx = if word_base + w == 0 {
                        rb
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(rb), cu(word_base + w))
                    };
                    e.read_lds(Ty::U32, A_CODES_LDS_ARRAY, copy(idx))
                })
                .collect();
            let b_words: Vec<Local> = col_bases
                .iter()
                .map(|&cb| emit_unpack_s8x4_from_lds(e, info, W_LDS_ARRAY, cb, local_k))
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

        for (ri, &am) in a_meta.iter().enumerate() {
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
