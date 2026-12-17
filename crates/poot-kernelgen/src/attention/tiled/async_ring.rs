//! 3-barrier overlapped `K[blk + 1]` async ring pipeline for [`crate::StagePipeline::DoubleAsync`]
//! tiled attention.

use poot_kernel_ir::{BinOp, Constant, Local, Operand, Place, Rvalue, Statement, Ty, UnOp};

use super::layout::{
    ALPHA_ARRAY, FRAGMENT_PAD, KV_ARRAY, L_ARRAY, M_ARRAY, NEW_M_ARRAY, QTile, RED_ARRAY,
    TiledLayout, async_k_copy_width,
};
use super::{
    BlockKeys, BlockSelection, BlockWalk, KeyOperands, StageKeys, emit_block_has_any,
    emit_hide_unseen, emit_populate_candidates, emit_rescale_output, emit_stage_value_chunk, op,
    product, rescale, resolve_candidate, running_max, select, un, uu, weight,
};
use crate::attention::{AttentionSpec, count, emit_score};
use crate::data_movement::Cfg;
use crate::emit::{Emit, bin, cu};
use crate::helpers::elem;
use crate::microtile::Acc;

/// How an async `K` stage names its block's keys.
#[derive(Clone, Copy)]
enum AsyncBlockKeys<'a> {
    Dense { k0: Local, end: Local },
    Selected { c0: Local, sel: &'a BlockSelection },
}

/// One key block's current-block and next-block prefetch state for [`emit_double_async_key_block`].
struct DoubleAsyncBlock<'a> {
    block_keys: BlockKeys,
    k0: Local,
    has_next: Local,
    next_async_keys: AsyncBlockKeys<'a>,
    next_selected: Option<(&'a BlockSelection, Local)>,
}

/// Issue `Statement::AsyncCopyGlobalToLds` for `K` (`head_dim`, plus `k_shared` under `KeyLayout::Split`)
/// directly into `K_ARRAY` (`KV_ARRAY`, packed `Ty::U32`), zero-filling out-of-bounds keys via `predicate`.
fn emit_async_k_stage(c: &mut Cfg, walk: &BlockWalk<'_>, keys: AsyncBlockKeys<'_>) {
    let KeyOperands {
        k,
        k_shared,
        head_dim,
        shared_dim,
        ..
    } = walk.operands;
    emit_async_k_part(c, walk, keys, (k, head_dim, 0, false));
    if let Some(k_shared) = k_shared {
        emit_async_k_part(c, walk, keys, (k_shared, shared_dim, head_dim, true));
    }
}

fn emit_async_k_part(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    keys: AsyncBlockKeys<'_>,
    (buf, width, lds_col_offset, is_shared): (Local, usize, usize, bool),
) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let dk = walk.spec.dk;
    let (bytes, cache) = async_k_copy_width(bc, width, lds_col_offset, lanes)
        .expect("async K copy width validated in TiledLayout::of");
    let copy_elems = (bytes / 2) as usize;
    let width_groups = width / copy_elems;
    let per_lane = bc * width_groups / lanes;
    let word_stride = (dk + FRAGMENT_PAD) / 2;
    let addresses = walk.addresses;
    let lane = walk.lane;

    let emit_one = |e: &mut Emit, flat: Local| {
        let j = un(e, BinOp::Div, flat, width_groups);
        let g = un(e, BinOp::Rem, flat, width_groups);
        let d0 = un(e, BinOp::Mul, g, copy_elems);
        let (real, key_for_addr) = match keys {
            AsyncBlockKeys::Dense { k0, end } => {
                let t = uu(e, BinOp::Add, k0, j);
                let real = bin(e, Ty::Bool, BinOp::Lt, op(t), op(end));
                // Paged keys look up a block table entry before computing the pool row, so clamp `t` for
                // the table read; dense/split keys keep `t` unclamped so `predicate: Some(real)` is the
                // sole out-of-bounds guard on `AsyncCopyGlobalToLds`.
                let addr_key = if addresses.read.is_some() {
                    select(e, Ty::Usize, real, op(t), op(k0))
                } else {
                    t
                };
                (real, addr_key)
            }
            AsyncBlockKeys::Selected { c0, sel } => {
                let cand = uu(e, BinOp::Add, c0, j);
                let in_cands = bin(e, Ty::Bool, BinOp::Lt, op(cand), cu(sel.candidates));
                let safe_cand = select(e, Ty::Usize, in_cands, op(cand), op(c0));
                let (key, cand_valid) = resolve_candidate(e, sel, safe_cand);
                let real = bin(e, Ty::Bool, BinOp::BitAnd, op(in_cands), op(cand_valid));
                let safe_key = select(e, Ty::Usize, real, op(key), cu(0));
                (real, safe_key)
            }
        };
        let row = if is_shared {
            addresses.rows(e, key_for_addr).1
        } else {
            addresses.rows(e, key_for_addr).0
        };
        let base = un(e, BinOp::Mul, row, width);
        let src_idx = uu(e, BinOp::Add, base, d0);
        let lds_row = un(e, BinOp::Mul, j, word_stride);
        let col_word = un(e, BinOp::Mul, g, copy_elems / 2);
        let col_word = if lds_col_offset == 0 {
            col_word
        } else {
            un(e, BinOp::Add, col_word, lds_col_offset / 2)
        };
        let dst_word = uu(e, BinOp::Add, lds_row, col_word);
        e.push(Statement::AsyncCopyGlobalToLds {
            dst_array: KV_ARRAY,
            dst_idx: op(dst_word),
            src: elem(buf, src_idx),
            bytes,
            cache,
            predicate: Some(op(real)),
        });
    };

    if per_lane <= 8 {
        c.emit(|e| {
            for u in 0..per_lane {
                let flat = if u == 0 {
                    lane
                } else {
                    un(e, BinOp::Add, lane, u * lanes)
                };
                emit_one(e, flat);
            }
        });
    } else {
        count(c, cu(0), per_lane, 1, |c, u| {
            c.emit(|e| {
                let step = un(e, BinOp::Mul, u, lanes);
                let flat = uu(e, BinOp::Add, lane, step);
                emit_one(e, flat);
            });
        });
    }
}

/// Find the first block start `>= start` (stepping by `bc`, `< sel.candidates`) that contains at least one
/// valid candidate, or `>= sel.candidates` when none remain. Uniform across the workgroup.
fn emit_find_next_valid_block(
    c: &mut Cfg,
    sel: &BlockSelection,
    start: Operand,
    bc: usize,
) -> Local {
    let cur = c.var(Ty::Usize, Rvalue::Use(start));
    let searching = c.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(true))));
    c.while_(
        |c| {
            c.emit(|e| {
                let in_range = bin(e, Ty::Bool, BinOp::Lt, op(cur), cu(sel.candidates));
                bin(e, Ty::Bool, BinOp::BitAnd, op(in_range), op(searching))
            })
        },
        |c| {
            let has_any = emit_block_has_any(c, sel, cur, bc);
            c.emit(|e| {
                let keep_going = e.let_(Ty::Bool, Rvalue::UnaryOp(UnOp::Not, op(has_any)));
                e.assign(Place::local(searching), Rvalue::Use(op(keep_going)));
                let advanced = un(e, BinOp::Add, cur, bc);
                let next = select(e, Ty::Usize, has_any, op(cur), op(advanced));
                e.assign(Place::local(cur), Rvalue::Use(op(next)));
            });
        },
    );
    cur
}

/// 3-barrier overlapped key-block loop for `StagePipeline::DoubleAsync`:
/// - Prologue commits `K[first_blk] -> K_ARRAY`.
/// - Each iteration:
///   1. `AsyncWaitGroup { max_pending: 0 }` + Barrier 1 (`K[blk]` ready; previous `v_array_dedicated`/`P_ARRAY` finished);
///   2. `S = Q @ K[blk]^T`, score/mask, publish row maxima -> `RED_ARRAY`, Barrier 2 (`KV_ARRAY` free);
///   3. compute `m_new`/`alpha`, stage `P -> P_ARRAY`, publish sums -> `red_sum_array`, rescale `acc_o`,
///      synchronously transpose `V[blk] -> v_array_dedicated`, issue `AsyncCopyGlobalToLds` for `K[blk + 1] -> KV_ARRAY`
///      + `AsyncCommitGroup`, Barrier 3 (`P_ARRAY`/`v_array_dedicated`/`red_sum_array` visible; `cp.async` stays in flight);
///   4. `acc_o += P @ V[blk]` overlapped with `K[blk + 1]`, update `L_ARRAY`/`M_ARRAY`.
/// - Exit: `AsyncWaitGroup { max_pending: 0 }` + post-loop barrier publishing final `L_ARRAY`.
pub(super) fn emit_double_async_walk(c: &mut Cfg, walk: &BlockWalk<'_>, acc_o: &mut Acc) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let lane = walk.lane;
    match walk.selection {
        None => {
            let has_blocks = c.bin(Ty::Bool, BinOp::Lt, op(walk.keys.first), op(walk.keys.end));
            c.if_then(has_blocks, |c| {
                let k0 = c.var(Ty::Usize, Rvalue::Use(op(walk.keys.first)));
                emit_async_k_stage(
                    c,
                    walk,
                    AsyncBlockKeys::Dense {
                        k0,
                        end: walk.keys.end,
                    },
                );
                c.push(Statement::AsyncCommitGroup);
                c.while_(
                    |c| c.bin(Ty::Bool, BinOp::Lt, op(k0), op(walk.keys.end)),
                    |c| {
                        let next_k0 = c.emit(|e| un(e, BinOp::Add, k0, bc));
                        let has_next = c.bin(Ty::Bool, BinOp::Lt, op(next_k0), op(walk.keys.end));
                        let block = DoubleAsyncBlock {
                            block_keys: BlockKeys::Dense {
                                k0,
                                end: walk.keys.end,
                            },
                            k0,
                            has_next,
                            next_async_keys: AsyncBlockKeys::Dense {
                                k0: next_k0,
                                end: walk.keys.end,
                            },
                            next_selected: None,
                        };
                        emit_double_async_key_block(c, walk, block, acc_o);
                        c.assign(Place::local(k0), Rvalue::Use(op(next_k0)));
                    },
                );
                c.push(Statement::AsyncWaitGroup { max_pending: 0 });
                c.barrier();
            });
        }
        Some(sel) => {
            let cur_c0 = emit_find_next_valid_block(c, &sel, cu(0), bc);
            let has_blocks = c.bin(Ty::Bool, BinOp::Lt, op(cur_c0), cu(sel.candidates));
            c.if_then(has_blocks, |c| {
                emit_async_k_stage(
                    c,
                    walk,
                    AsyncBlockKeys::Selected {
                        c0: cur_c0,
                        sel: &sel,
                    },
                );
                c.push(Statement::AsyncCommitGroup);
                emit_populate_candidates(c, &sel, (lane, lanes), cur_c0, bc);
                c.while_(
                    |c| c.bin(Ty::Bool, BinOp::Lt, op(cur_c0), cu(sel.candidates)),
                    |c| {
                        let start_next = c.emit(|e| un(e, BinOp::Add, cur_c0, bc));
                        let next_c0 = emit_find_next_valid_block(c, &sel, op(start_next), bc);
                        let has_next = c.bin(Ty::Bool, BinOp::Lt, op(next_c0), cu(sel.candidates));
                        let block = DoubleAsyncBlock {
                            block_keys: BlockKeys::Selected {
                                cand_array: sel.cand_array,
                            },
                            k0: cur_c0,
                            has_next,
                            next_async_keys: AsyncBlockKeys::Selected {
                                c0: next_c0,
                                sel: &sel,
                            },
                            next_selected: Some((&sel, next_c0)),
                        };
                        emit_double_async_key_block(c, walk, block, acc_o);
                        c.assign(Place::local(cur_c0), Rvalue::Use(op(next_c0)));
                    },
                );
                c.push(Statement::AsyncWaitGroup { max_pending: 0 });
                c.barrier();
            });
        }
    }
}

/// One key block of [`emit_double_async_walk`] (3 barriers per block for `Declared` fragments).
fn emit_double_async_key_block(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block: DoubleAsyncBlock<'_>,
    acc_o: &mut Acc,
) {
    let DoubleAsyncBlock {
        block_keys,
        k0,
        has_next,
        next_async_keys,
        next_selected,
    } = block;
    let AttentionSpec {
        dk,
        lk,
        score,
        precision,
        ..
    } = *walk.spec;
    let TiledLayout {
        rows: tile_rows,
        bc,
        lanes,
        score: score_grid,
        out: out_grid,
        ..
    } = walk.layout;
    let red_sum = walk
        .layout
        .red_sum_array()
        .expect("DoubleAsync allocates RED_SUM_ARRAY");
    let (tiles, conversions, gs, go, lane) =
        (walk.tiles, walk.conversions, &walk.gs, &walk.go, walk.lane);
    let owners = gs.row_owners();

    // Barrier 1: wait for K[blk] in K_ARRAY and synchronize previous V_ARRAY/P_ARRAY/M_ARRAY/L_ARRAY.
    c.push(Statement::AsyncWaitGroup { max_pending: 0 });
    c.barrier();

    // Phase 1: S = Q @ K[blk]^T, score transform + mask + hide_unseen, publish row maxima -> RED_ARRAY.
    let mut acc_s = c.emit(|e| {
        let mut acc = score_grid.micro.accumulator(e.parts().0);
        score_grid.micro.zero(e, &mut acc);
        acc
    });
    match (&walk.held, tiles.q) {
        (None, QTile::Staged(q_tile)) => {
            product(c, score_grid.micro, gs, &mut acc_s, (q_tile, tiles.k), dk);
        }
        (Some(held), QTile::Held { .. }) => c.emit(|e| {
            let kappa = score_grid.micro.kappa();
            for (step, a) in held.iter().enumerate() {
                score_grid
                    .micro
                    .step_held(e, gs, &mut acc_s, a, tiles.k, step * kappa);
            }
        }),
        _ => unreachable!("Q is held exactly when its tile is"),
    }
    if score_grid.micro.needs_spill() {
        let acc_ref = &acc_s;
        c.emit(|e| score_grid.micro.spill(e, gs, acc_ref, walk.scratch));
        c.barrier();
    }
    let mut s = c.emit(|e| {
        let mut s = score_grid.micro.elements(e, gs, acc_s, walk.scratch);
        s.map(e, |e, _, dot| emit_score(e, score, dot));
        if let Some(mask_rows) = &walk.mask_rows {
            s.map_rows(e, mask_rows, |e, coord, row, value| {
                let t = uu(e, BinOp::Add, k0, coord.col);
                let t = un(e, BinOp::Min, t, lk - 1);
                let at = uu(e, BinOp::Add, row, t);
                let added = e.let_(
                    Ty::F32,
                    Rvalue::Use(crate::helpers::copy(elem(walk.operands.mask, at))),
                );
                bin(e, Ty::F32, BinOp::Add, op(value), op(added))
            });
        }
        s
    });
    emit_hide_unseen(c, walk, k0, &mut s);
    c.emit(|e| s.row_reduce(e, BinOp::Max).publish(e, gs, RED_ARRAY));

    // Barrier 2: RED_ARRAY maxima visible; every warp has finished reading K_ARRAY.
    c.barrier();

    // Phase 2: fold maxima directly from RED_ARRAY + M_ARRAY, stage P -> P_ARRAY, publish sums -> red_sum,
    // publish NEW_M/ALPHA for Phase 3 state update, synchronously stage V[blk] -> V_ARRAY, and launch
    // K[blk + 1] -> K_ARRAY asynchronously.
    let alphas = c.emit(|e| {
        let maxima = gs.row_values(e, |e, row| running_max(e, row, owners).1);
        s.map_rows(e, &maxima, |e, _, m, value| weight(e, value, m));
        s.stage(e, tiles.p, |e, p| {
            out_grid
                .micro
                .stage_operand(e, precision, None, conversions, p)
        });
        s.row_reduce(e, BinOp::Add).publish(e, gs, red_sum);
        go.row_values(e, |e, row| {
            let (old, new) = running_max(e, row, owners);
            rescale(e, old, new)
        })
    });
    count(c, op(lane), tile_rows, lanes, |c, r| {
        c.emit(|e| {
            let (old, new) = running_max(e, r, owners);
            let alpha = rescale(e, old, new);
            e.write_lds(NEW_M_ARRAY, op(r), op(new));
            e.write_lds(ALPHA_ARRAY, op(r), op(alpha));
        });
    });
    let v_stage = StageKeys {
        keys: block_keys,
        key_offset: 0,
        rows: bc,
        lane,
        lanes,
        kv: walk.spec.kv,
    };
    emit_stage_value_chunk(c, walk, &v_stage);
    c.if_then(has_next, |c| {
        emit_async_k_stage(c, walk, next_async_keys);
        c.push(Statement::AsyncCommitGroup);
    });

    // Rescale acc_o + Barrier 3: publishes P_ARRAY, V_ARRAY, red_sum, NEW_M, ALPHA while cp.async stays in flight.
    emit_rescale_output(c, walk, &alphas, acc_o);

    // Phase 3: acc_o += P @ V[blk] overlapped with K[blk + 1], then advance L_ARRAY and M_ARRAY.
    product(c, out_grid.micro, go, acc_o, (tiles.p, tiles.v), bc);
    count(c, op(lane), tile_rows, lanes, |c, r| {
        c.emit(|e| {
            let new = e.read_lds(Ty::F32, NEW_M_ARRAY, op(r));
            let alpha = e.read_lds(Ty::F32, ALPHA_ARRAY, op(r));
            let l_old = e.read_lds(Ty::F32, L_ARRAY, op(r));
            let decayed = bin(e, Ty::F32, BinOp::Mul, op(l_old), op(alpha));
            let base = un(e, BinOp::Mul, r, owners);
            let sum = (0..owners).fold(decayed, |sum, o| {
                let at = un(e, BinOp::Add, base, o);
                let part = e.read_lds(Ty::F32, red_sum, op(at));
                bin(e, Ty::F32, BinOp::Add, op(sum), op(part))
            });
            e.write_lds(L_ARRAY, op(r), op(sum));
            e.write_lds(M_ARRAY, op(r), op(new));
        });
    });
    if let Some((sel, next_c0)) = next_selected {
        c.if_then(has_next, |c| {
            emit_populate_candidates(c, sel, (lane, lanes), next_c0, bc);
        });
    }
}
