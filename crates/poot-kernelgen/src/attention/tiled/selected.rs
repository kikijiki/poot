//! Block-selected attention candidate resolution and multi-query (`1 <= br <= 16`) sorted-block union walk
//! (`MaskKind::Blocks`, POOT-1353, POOT-1774).

use poot_kernel_ir::{BinOp, Constant, Local, Operand, Place, Rvalue, Ty};

use super::{
    BlockKeys, BlockWalk, TileRows, count, count_to, non_negative_index, op, select, un, uu,
};
use crate::data_movement::Cfg;
use crate::emit::{Emit, bin, cu};
use crate::helpers::elem;

/// Uniform coordinates and parameters of one workgroup's block-selected query (`br == 1`).
#[derive(Clone, Copy)]
pub(super) struct BlockSelection {
    ids: Local,
    ids_row: Local,
    position: Local,
    tail_start: Local,
    ratio: usize,
    k: usize,
    lk: usize,
    pub(super) candidates: usize,
    pub(super) cand_array: u8,
}

pub(super) fn emit_block_selection(
    c: &mut Cfg,
    tile: TileRows,
    ids: Local,
    pos: Local,
    (ratio, k, lk): (usize, usize, usize),
    cand_array: u8,
) -> BlockSelection {
    c.emit(|e| {
        let i = un(e, BinOp::Min, tile.first_row, tile.lq - 1);
        let qrow = tile.position_index(e, i);
        let position = non_negative_index(e, pos, qrow);
        let next = un(e, BinOp::Add, position, 1);
        let complete = un(e, BinOp::Div, next, ratio);
        let tail_start = un(e, BinOp::Mul, complete, ratio);
        let ids_row = un(e, BinOp::Mul, qrow, k);
        BlockSelection {
            ids,
            ids_row,
            position,
            tail_start,
            ratio,
            k,
            lk,
            candidates: (k + 1) * ratio,
            cand_array,
        }
    })
}

/// Resolve candidate `candidate` (`0 .. (k + 1) * ratio`) of `sel` into `(key, valid)`: `valid` holds when
/// the slot is real (`id >= 0`, or inside the query's unfinished block), causal (`key <= position`), and stored
/// (`key < lk`). Straight-line so a uniform `candidate` keeps `valid` workgroup-uniform.
pub(super) fn resolve_candidate(
    e: &mut Emit,
    sel: &BlockSelection,
    candidate: Local,
) -> (Local, Local) {
    let slot = un(e, BinOp::Div, candidate, sel.ratio);
    let offset = un(e, BinOp::Rem, candidate, sel.ratio);
    let in_ids = bin(e, Ty::Bool, BinOp::Lt, op(slot), cu(sel.k));
    let last_slot = e.let_(Ty::Usize, Rvalue::Use(cu(sel.k - 1)));
    let slot_read = select(e, Ty::Usize, in_ids, op(slot), op(last_slot));
    let id_at = uu(e, BinOp::Add, sel.ids_row, slot_read);
    let id = e.let_(
        Ty::I32,
        Rvalue::Use(crate::helpers::copy(elem(sel.ids, id_at))),
    );
    let max_blocks = sel.lk.div_ceil(sel.ratio);
    let zero_i32 = Operand::Const(Constant::I32(0));
    let id_nonneg = bin(e, Ty::Bool, BinOp::Ge, op(id), zero_i32.clone());
    let id_clamped = bin(e, Ty::I32, BinOp::Max, op(id), zero_i32);
    let block_raw = e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: op(id_clamped),
        },
    );
    let block_in_range = bin(e, Ty::Bool, BinOp::Lt, op(block_raw), cu(max_blocks));
    let id_real = bin(
        e,
        Ty::Bool,
        BinOp::BitAnd,
        op(id_nonneg),
        op(block_in_range),
    );
    let block = select(e, Ty::Usize, block_in_range, op(block_raw), cu(0));
    let block_start = un(e, BinOp::Mul, block, sel.ratio);
    let selected_key = uu(e, BinOp::Add, block_start, offset);
    let tail_key = uu(e, BinOp::Add, sel.tail_start, offset);
    let key = select(e, Ty::Usize, in_ids, op(selected_key), op(tail_key));
    let tail_real = bin(e, Ty::Bool, BinOp::Le, op(tail_key), op(sel.position));
    let real = select(e, Ty::Bool, in_ids, op(id_real), op(tail_real));
    let causal = bin(e, Ty::Bool, BinOp::Le, op(key), op(sel.position));
    let stored = bin(e, Ty::Bool, BinOp::Lt, op(key), cu(sel.lk));
    let readable = bin(e, Ty::Bool, BinOp::BitAnd, op(real), op(causal));
    let valid = bin(e, Ty::Bool, BinOp::BitAnd, op(readable), op(stored));
    (key, valid)
}

/// Workgroup-uniform test of whether any candidate in `[c0, min(c0 + bc, sel.candidates))` is valid: within each
/// covered selection slot, validity is monotone decreasing in the intra-block offset, so testing the slot's first
/// candidate inside the block (`max(c0, slot * ratio)`) is exact.
pub(super) fn emit_block_has_any(c: &mut Cfg, sel: &BlockSelection, c0: Local, bc: usize) -> Local {
    let (slot_lo, slot_end) = c.emit(|e| {
        let block_end = un(e, BinOp::Add, c0, bc);
        let capped = un(e, BinOp::Min, block_end, sel.candidates);
        let c_last = un(e, BinOp::Sub, capped, 1);
        let slot_lo = un(e, BinOp::Div, c0, sel.ratio);
        let slot_hi = un(e, BinOp::Div, c_last, sel.ratio);
        (slot_lo, un(e, BinOp::Add, slot_hi, 1))
    });
    let has_any = c.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(false))));
    count_to(c, op(slot_lo), op(slot_end), 1, |c, slot| {
        c.emit(|e| {
            let slot_start = un(e, BinOp::Mul, slot, sel.ratio);
            let first_cand = uu(e, BinOp::Max, c0, slot_start);
            let (_, valid) = resolve_candidate(e, sel, first_cand);
            let prev = e.let_(Ty::Bool, Rvalue::Use(op(has_any)));
            let any = bin(e, Ty::Bool, BinOp::BitOr, op(prev), op(valid));
            e.assign(Place::local(has_any), Rvalue::Use(op(any)));
        });
    });
    has_any
}

/// Cooperatively resolve the `bc` candidates `[c0, c0 + bc)` into `sel.cand_array` (`key as i32`, or `-1` when
/// past `sel.candidates` or masked).
pub(super) fn emit_populate_candidates(
    c: &mut Cfg,
    sel: &BlockSelection,
    (lane, lanes): (Local, usize),
    c0: Local,
    bc: usize,
) {
    count(c, op(lane), bc, lanes, |c, j| {
        c.emit(|e| {
            let cand = uu(e, BinOp::Add, c0, j);
            let in_cands = bin(e, Ty::Bool, BinOp::Lt, op(cand), cu(sel.candidates));
            let safe_cand = select(e, Ty::Usize, in_cands, op(cand), op(c0));
            let (key, cand_valid) = resolve_candidate(e, sel, safe_cand);
            let valid = bin(e, Ty::Bool, BinOp::BitAnd, op(in_cands), op(cand_valid));
            let key_i32 = e.let_(
                Ty::I32,
                Rvalue::Cast {
                    to: Ty::I32,
                    operand: op(key),
                },
            );
            let word = select(
                e,
                Ty::I32,
                valid,
                op(key_i32),
                Operand::Const(Constant::I32(-1)),
            );
            e.write_lds(sel.cand_array, op(j), op(word));
        });
    });
}

/// Per-query uniform coordinates for one query sub-tile `b in 0..br` of a `StagePipeline::Single`
/// block-selected workgroup.
#[derive(Clone, Copy)]
struct QueryStream {
    active: Local,
    ids_row: Local,
    pos: Local,
    tail_block: Local,
    tail_valid: Local,
}

/// Uniform coordinates and parameters of a `StagePipeline::Single` block-selected workgroup (`1 <= br <= 16`).
pub(super) struct MultiBlockSelection {
    ids: Local,
    ratio: usize,
    k: usize,
    lk: usize,
    max_blocks: usize,
    cand_array: u8,
    cand_mask_array: Option<u8>,
    queries: Vec<QueryStream>,
}

pub(super) fn emit_multi_block_selection(
    c: &mut Cfg,
    tile: TileRows,
    ids: Local,
    pos: Local,
    (ratio, k, lk): (usize, usize, usize),
    cand_array: u8,
    cand_mask_array: Option<u8>,
) -> MultiBlockSelection {
    let max_blocks = lk.div_ceil(ratio);
    let queries = c.emit(|e| {
        (0..tile.br)
            .map(|b| {
                let q_i = if b == 0 {
                    tile.first_row
                } else {
                    un(e, BinOp::Add, tile.first_row, b)
                };
                let active = bin(e, Ty::Bool, BinOp::Lt, op(q_i), cu(tile.lq));
                let safe_i = un(e, BinOp::Min, q_i, tile.lq - 1);
                let qrow = tile.position_index(e, safe_i);
                let ids_row = un(e, BinOp::Mul, qrow, k);
                let position = non_negative_index(e, pos, qrow);
                let next = un(e, BinOp::Add, position, 1);
                let tail_block = un(e, BinOp::Div, next, ratio);
                let tail_in_range = bin(e, Ty::Bool, BinOp::Lt, op(tail_block), cu(max_blocks));
                let safe_tail = select(e, Ty::Usize, tail_in_range, op(tail_block), cu(0));
                let tail_start = un(e, BinOp::Mul, safe_tail, ratio);
                let tail_le_pos = bin(e, Ty::Bool, BinOp::Le, op(tail_start), op(position));
                let tail_ok = bin(
                    e,
                    Ty::Bool,
                    BinOp::BitAnd,
                    op(tail_in_range),
                    op(tail_le_pos),
                );
                let tail_valid = bin(e, Ty::Bool, BinOp::BitAnd, op(active), op(tail_ok));
                QueryStream {
                    active,
                    ids_row,
                    pos: position,
                    tail_block,
                    tail_valid,
                }
            })
            .collect()
    });
    MultiBlockSelection {
        ids,
        ratio,
        k,
        lk,
        max_blocks,
        cand_array,
        cand_mask_array,
        queries,
    }
}

/// Walk the sorted union of the `br` active queries' ascending selected-block streams and unfinished tail
/// blocks in tiles of `bc` candidates, holding the `br` monotone cursors in workgroup-uniform registers (zero
/// cursor LDS) and exiting as soon as every active query is exhausted.
pub(super) fn emit_selected_single_walk(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    sel: &MultiBlockSelection,
    mut run_block: impl FnMut(&mut Cfg, BlockKeys, Local),
) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let lane = walk.lane;
    let max_blocks = sel.max_blocks;
    let ratio = sel.ratio;
    let k = sel.k;
    let lk = sel.lk;

    let cursors: Vec<Local> = (0..sel.queries.len())
        .map(|_| c.var(Ty::Usize, Rvalue::Use(cu(0))))
        .collect();
    let tail_rems: Vec<Local> = sel
        .queries
        .iter()
        .map(|q| c.var(Ty::Bool, Rvalue::Use(op(q.tail_valid))))
        .collect();
    let cur_blk = c.var(Ty::Usize, Rvalue::Use(cu(max_blocks)));
    let cur_mask = c.var(Ty::U32, Rvalue::Use(Operand::Const(Constant::U32(0))));
    let cur_off = c.var(Ty::Usize, Rvalue::Use(cu(0)));
    let has_prev = c.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(false))));
    let prev_blk = c.var(Ty::Usize, Rvalue::Use(cu(0)));
    let more = c.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(true))));
    let dummy_k0 = c.usize_const(0);

    c.while_(
        |c| c.emit(|e| e.let_(Ty::Bool, Rvalue::Use(op(more)))),
        |c| {
            let filled = c.var(Ty::Usize, Rvalue::Use(cu(0)));
            let keep_filling = c.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(true))));
            c.while_(
                |c| {
                    c.emit(|e| {
                        let has_room = bin(e, Ty::Bool, BinOp::Lt, op(filled), cu(bc));
                        bin(e, Ty::Bool, BinOp::BitAnd, op(has_room), op(keep_filling))
                    })
                },
                |c| {
                    let need_pop = c.bin(Ty::Bool, BinOp::Eq, op(cur_blk), cu(max_blocks));
                    c.if_then(need_pop, |c| {
                        // Advance each query cursor past any invalid, non-causal, out-of-range, or already-emitted
                        // slot so sparse `-1` holes or masked entries inside `0..k` never stall later valid blocks.
                        for (b, q) in sel.queries.iter().enumerate() {
                            c.while_(
                                |c| {
                                    c.emit(|e| {
                                        let zero_i32 = Operand::Const(Constant::I32(0));
                                        let cur_b = e.let_(Ty::Usize, Rvalue::Use(op(cursors[b])));
                                        let in_k = bin(e, Ty::Bool, BinOp::Lt, op(cur_b), cu(k));
                                        let has_slot =
                                            bin(e, Ty::Bool, BinOp::BitAnd, op(q.active), op(in_k));
                                        let safe_slot =
                                            select(e, Ty::Usize, has_slot, op(cur_b), cu(0));
                                        let id_at = uu(e, BinOp::Add, q.ids_row, safe_slot);
                                        let raw_id = e.let_(
                                            Ty::I32,
                                            Rvalue::Use(crate::helpers::copy(elem(sel.ids, id_at))),
                                        );
                                        let id_nonneg = bin(
                                            e,
                                            Ty::Bool,
                                            BinOp::Ge,
                                            op(raw_id),
                                            zero_i32.clone(),
                                        );
                                        let id_clamped_i32 =
                                            bin(e, Ty::I32, BinOp::Max, op(raw_id), zero_i32);
                                        let id_clamped = e.let_(
                                            Ty::Usize,
                                            Rvalue::Cast {
                                                to: Ty::Usize,
                                                operand: op(id_clamped_i32),
                                            },
                                        );
                                        let id_in_range = bin(
                                            e,
                                            Ty::Bool,
                                            BinOp::Lt,
                                            op(id_clamped),
                                            cu(max_blocks),
                                        );
                                        let safe_id = select(
                                            e,
                                            Ty::Usize,
                                            id_in_range,
                                            op(id_clamped),
                                            cu(0),
                                        );
                                        let id_start = un(e, BinOp::Mul, safe_id, ratio);
                                        let id_causal =
                                            bin(e, Ty::Bool, BinOp::Le, op(id_start), op(q.pos));
                                        let had_prev = e.let_(Ty::Bool, Rvalue::Use(op(has_prev)));
                                        let last_b = e.let_(Ty::Usize, Rvalue::Use(op(prev_blk)));
                                        let gt_prev =
                                            bin(e, Ty::Bool, BinOp::Gt, op(id_clamped), op(last_b));
                                        let fresh = select(
                                            e,
                                            Ty::Bool,
                                            had_prev,
                                            op(gt_prev),
                                            Operand::Const(Constant::Bool(true)),
                                        );
                                        let v0 = bin(
                                            e,
                                            Ty::Bool,
                                            BinOp::BitAnd,
                                            op(id_nonneg),
                                            op(id_in_range),
                                        );
                                        let v1 = bin(
                                            e,
                                            Ty::Bool,
                                            BinOp::BitAnd,
                                            op(id_causal),
                                            op(fresh),
                                        );
                                        let id_valid =
                                            bin(e, Ty::Bool, BinOp::BitAnd, op(v0), op(v1));
                                        let not_valid = select(
                                            e,
                                            Ty::Bool,
                                            id_valid,
                                            Operand::Const(Constant::Bool(false)),
                                            Operand::Const(Constant::Bool(true)),
                                        );
                                        bin(e, Ty::Bool, BinOp::BitAnd, op(has_slot), op(not_valid))
                                    })
                                },
                                |c| {
                                    c.emit(|e| {
                                        let cur_b = e.let_(Ty::Usize, Rvalue::Use(op(cursors[b])));
                                        let next_cur = un(e, BinOp::Add, cur_b, 1);
                                        e.assign(
                                            Place::local(cursors[b]),
                                            Rvalue::Use(op(next_cur)),
                                        );
                                    });
                                },
                            );
                        }
                        c.emit(|e| {
                            let zero_i32 = Operand::Const(Constant::I32(0));
                            let mut peeked = Vec::with_capacity(sel.queries.len());
                            for (b, q) in sel.queries.iter().enumerate() {
                                let cur_b = e.let_(Ty::Usize, Rvalue::Use(op(cursors[b])));
                                let in_k = bin(e, Ty::Bool, BinOp::Lt, op(cur_b), cu(k));
                                let has_slot =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(q.active), op(in_k));
                                let safe_slot = select(e, Ty::Usize, has_slot, op(cur_b), cu(0));
                                let id_at = uu(e, BinOp::Add, q.ids_row, safe_slot);
                                let raw_id = e.let_(
                                    Ty::I32,
                                    Rvalue::Use(crate::helpers::copy(elem(sel.ids, id_at))),
                                );
                                let id_nonneg =
                                    bin(e, Ty::Bool, BinOp::Ge, op(raw_id), zero_i32.clone());
                                let id_clamped_i32 =
                                    bin(e, Ty::I32, BinOp::Max, op(raw_id), zero_i32.clone());
                                let id_clamped = e.let_(
                                    Ty::Usize,
                                    Rvalue::Cast {
                                        to: Ty::Usize,
                                        operand: op(id_clamped_i32),
                                    },
                                );
                                let id_in_range =
                                    bin(e, Ty::Bool, BinOp::Lt, op(id_clamped), cu(max_blocks));
                                let safe_id =
                                    select(e, Ty::Usize, id_in_range, op(id_clamped), cu(0));
                                let id_start = un(e, BinOp::Mul, safe_id, ratio);
                                let id_causal =
                                    bin(e, Ty::Bool, BinOp::Le, op(id_start), op(q.pos));
                                let valid_0 =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(has_slot), op(id_nonneg));
                                let valid_1 =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(id_in_range), op(id_causal));
                                let id_valid =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(valid_0), op(valid_1));
                                let id_cand =
                                    select(e, Ty::Usize, id_valid, op(id_clamped), cu(max_blocks));
                                let tail_rem_b = e.let_(Ty::Bool, Rvalue::Use(op(tail_rems[b])));
                                let tail_cand = select(
                                    e,
                                    Ty::Usize,
                                    tail_rem_b,
                                    op(q.tail_block),
                                    cu(max_blocks),
                                );
                                let next_b = uu(e, BinOp::Min, id_cand, tail_cand);
                                peeked.push((cur_b, id_valid, id_clamped, tail_rem_b, next_b));
                            }
                            let mut min_blk = peeked[0].4;
                            for &(_, _, _, _, next_b) in &peeked[1..] {
                                min_blk = uu(e, BinOp::Min, min_blk, next_b);
                            }
                            let found = bin(e, Ty::Bool, BinOp::Lt, op(min_blk), cu(max_blocks));
                            let mut mask =
                                e.let_(Ty::U32, Rvalue::Use(Operand::Const(Constant::U32(0))));
                            for (b, &(cur_b, id_valid, id_clamped, tail_rem_b, next_b)) in
                                peeked.iter().enumerate()
                            {
                                let eq_min = bin(e, Ty::Bool, BinOp::Eq, op(next_b), op(min_blk));
                                let matched =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(found), op(eq_min));
                                let with_bit = bin(
                                    e,
                                    Ty::U32,
                                    BinOp::BitOr,
                                    op(mask),
                                    Operand::Const(Constant::U32(1u32 << b)),
                                );
                                mask = select(e, Ty::U32, matched, op(with_bit), op(mask));

                                let id_eq =
                                    bin(e, Ty::Bool, BinOp::Eq, op(id_clamped), op(min_blk));
                                let id_hit_0 =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(found), op(id_valid));
                                let id_hit =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(id_hit_0), op(id_eq));
                                let cur_inc = un(e, BinOp::Add, cur_b, 1);
                                let next_cur = select(e, Ty::Usize, id_hit, op(cur_inc), op(cur_b));
                                e.assign(Place::local(cursors[b]), Rvalue::Use(op(next_cur)));

                                let tail_eq = bin(
                                    e,
                                    Ty::Bool,
                                    BinOp::Eq,
                                    op(sel.queries[b].tail_block),
                                    op(min_blk),
                                );
                                let tail_hit =
                                    bin(e, Ty::Bool, BinOp::BitAnd, op(found), op(tail_eq));
                                let next_tail_rem = select(
                                    e,
                                    Ty::Bool,
                                    tail_hit,
                                    Operand::Const(Constant::Bool(false)),
                                    op(tail_rem_b),
                                );
                                e.assign(
                                    Place::local(tail_rems[b]),
                                    Rvalue::Use(op(next_tail_rem)),
                                );
                            }
                            e.assign(Place::local(cur_blk), Rvalue::Use(op(min_blk)));
                            e.assign(Place::local(cur_mask), Rvalue::Use(op(mask)));
                            e.assign(Place::local(cur_off), Rvalue::Use(cu(0)));
                            e.assign(Place::local(keep_filling), Rvalue::Use(op(found)));
                            let prev_had = e.let_(Ty::Bool, Rvalue::Use(op(has_prev)));
                            let next_has_prev =
                                bin(e, Ty::Bool, BinOp::BitOr, op(prev_had), op(found));
                            let old_prev = e.let_(Ty::Usize, Rvalue::Use(op(prev_blk)));
                            let next_prev = select(e, Ty::Usize, found, op(min_blk), op(old_prev));
                            e.assign(Place::local(has_prev), Rvalue::Use(op(next_has_prev)));
                            e.assign(Place::local(prev_blk), Rvalue::Use(op(next_prev)));
                        });
                    });
                    let has_cur = c.bin(Ty::Bool, BinOp::Lt, op(cur_blk), cu(max_blocks));
                    c.if_then(has_cur, |c| {
                        let (take, block_base) = c.emit(|e| {
                            let rem_tile = bin(e, Ty::Usize, BinOp::Sub, cu(bc), op(filled));
                            let rem_blk = bin(e, Ty::Usize, BinOp::Sub, cu(ratio), op(cur_off));
                            let take = uu(e, BinOp::Min, rem_tile, rem_blk);
                            let block_base = un(e, BinOp::Mul, cur_blk, ratio);
                            (take, block_base)
                        });
                        count_to(c, op(lane), op(take), lanes, |c, i| {
                            c.emit(|e| {
                                let slot = uu(e, BinOp::Add, filled, i);
                                let off = uu(e, BinOp::Add, cur_off, i);
                                let key = uu(e, BinOp::Add, block_base, off);
                                let stored = bin(e, Ty::Bool, BinOp::Lt, op(key), cu(lk));
                                let key_i32 = e.let_(
                                    Ty::I32,
                                    Rvalue::Cast {
                                        to: Ty::I32,
                                        operand: op(key),
                                    },
                                );
                                if let Some(cand_mask_array) = sel.cand_mask_array {
                                    let zero_u32 = Operand::Const(Constant::U32(0));
                                    let mut key_mask =
                                        e.let_(Ty::U32, Rvalue::Use(zero_u32.clone()));
                                    for (b, q) in sel.queries.iter().enumerate() {
                                        let bit = Operand::Const(Constant::U32(1u32 << b));
                                        let has_blk = bin(
                                            e,
                                            Ty::U32,
                                            BinOp::BitAnd,
                                            op(cur_mask),
                                            bit.clone(),
                                        );
                                        let in_blk = bin(
                                            e,
                                            Ty::Bool,
                                            BinOp::Ne,
                                            op(has_blk),
                                            zero_u32.clone(),
                                        );
                                        let causal =
                                            bin(e, Ty::Bool, BinOp::Le, op(key), op(q.pos));
                                        let vis_0 =
                                            bin(e, Ty::Bool, BinOp::BitAnd, op(in_blk), op(causal));
                                        let vis =
                                            bin(e, Ty::Bool, BinOp::BitAnd, op(vis_0), op(stored));
                                        let with_bit =
                                            bin(e, Ty::U32, BinOp::BitOr, op(key_mask), bit);
                                        key_mask =
                                            select(e, Ty::U32, vis, op(with_bit), op(key_mask));
                                    }
                                    let any_vis =
                                        bin(e, Ty::Bool, BinOp::Ne, op(key_mask), zero_u32);
                                    let word = select(
                                        e,
                                        Ty::I32,
                                        any_vis,
                                        op(key_i32),
                                        Operand::Const(Constant::I32(-1)),
                                    );
                                    e.write_lds(sel.cand_array, op(slot), op(word));
                                    e.write_lds(cand_mask_array, op(slot), op(key_mask));
                                } else {
                                    let causal = bin(
                                        e,
                                        Ty::Bool,
                                        BinOp::Le,
                                        op(key),
                                        op(sel.queries[0].pos),
                                    );
                                    let valid =
                                        bin(e, Ty::Bool, BinOp::BitAnd, op(stored), op(causal));
                                    let word = select(
                                        e,
                                        Ty::I32,
                                        valid,
                                        op(key_i32),
                                        Operand::Const(Constant::I32(-1)),
                                    );
                                    e.write_lds(sel.cand_array, op(slot), op(word));
                                }
                            });
                        });
                        c.emit(|e| {
                            let new_filled = uu(e, BinOp::Add, filled, take);
                            e.assign(Place::local(filled), Rvalue::Use(op(new_filled)));
                            let new_off = uu(e, BinOp::Add, cur_off, take);
                            let blk_done = bin(e, Ty::Bool, BinOp::Ge, op(new_off), cu(ratio));
                            let next_blk =
                                select(e, Ty::Usize, blk_done, cu(max_blocks), op(cur_blk));
                            let next_off = select(e, Ty::Usize, blk_done, cu(0), op(new_off));
                            e.assign(Place::local(cur_blk), Rvalue::Use(op(next_blk)));
                            e.assign(Place::local(cur_off), Rvalue::Use(op(next_off)));
                        });
                    });
                },
            );
            let has_any = c.bin(Ty::Bool, BinOp::Gt, op(filled), cu(0));
            c.assign(Place::local(more), Rvalue::Use(op(has_any)));
            c.if_then(has_any, |c| {
                let pad_start = c.emit(|e| uu(e, BinOp::Add, filled, lane));
                count_to(c, op(pad_start), cu(bc), lanes, |c, j| {
                    c.emit(|e| {
                        e.write_lds(sel.cand_array, op(j), Operand::Const(Constant::I32(-1)));
                        if let Some(cand_mask_array) = sel.cand_mask_array {
                            e.write_lds(cand_mask_array, op(j), Operand::Const(Constant::U32(0)));
                        }
                    });
                });
                c.barrier();
                run_block(
                    c,
                    BlockKeys::Selected {
                        cand_array: sel.cand_array,
                    },
                    dummy_k0,
                );
            });
        },
    );
}
