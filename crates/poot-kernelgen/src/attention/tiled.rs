//! The [`AttentionSchedule::Tiled`] body: FlashAttention-2's loop nest (Dao, arXiv 2307.08691, algorithm 1) over
//! the micro-tile interface ([`crate::microtile`], `designs/prefill-microtile-1393.md`).
//!
//! One workgroup serves a block of `br` query positions of one `(batch, key/value head)` for each of the head's
//! `n_rep` query heads: its `rows = br * n_rep` tile rows are row `r = head * br + position`, query head
//! `kv_head * n_rep + r / br` at query row `first + r % br`. A padded row of the last block (past `lq`) reads the
//! last real query and is never stored.
//!
//! The query tile is staged in workgroup memory once, transposed (`Q^T [dk][rows + 1]`). A fragment schedule that
//! holds Q ([`QOperand::Held`], POOT-1447) instead stages it through the key/value array a chunk of channels at a
//! time before the walk, each wave loading its A fragments of the chunk into registers it keeps for the whole walk;
//! its score product then loads only K. The keys are walked in blocks of `bc`; per block:
//!
//! 1. stage `K^T` (`[dk][bc + 1]`, or `[bc][dk + 8]` for fragments); barrier;
//! 2. `S = Q K^T` into each lane's score register tile; score transform and additive mask; on a block some row
//!    cannot see all of (the causal diagonal, a window's edge, the live end, the capacity tail) the hidden
//!    scores become `-inf`; each owned row's maximum is published; barrier;
//! 3. stage `V [bc][dv]` over the keys' storage; one lane per row folds the published maxima into the running
//!    maximum (`m_new = max(m, maxima)`) and publishes `m_new` and `alpha = exp(m - m_new)`; barrier; a score
//!    lane stages `P = exp(S - m_new)` transposed (`P^T [bc][rows + 1]`) and publishes each owned row's sum, an
//!    output lane rescales its rows by `alpha`; barrier;
//! 4. every lane accumulates `O += P V`; one lane per row moves the row's state on (`l = l * alpha + sum`,
//!    `m = m_new`); barrier.
//!
//! Where the unchunked `K` and `V` tiles would exceed the device's workgroup memory alongside an `Opaque`
//! accumulator scratch (such as 256-wide heads on a 48 KiB static shared-memory ceiling), `K` is staged in
//! `k_chunk`-channel passes across step 1-2 and `V` in `v_chunk`-key passes across step 3-4. Under a block
//! selection ([`MaskKind::Blocks`], POOT-1353, POOT-1774), a workgroup packs `br` adjacent query positions
//! (`1 <= br <= 16`, power of two) times `n_rep` query heads into the M dimension of the fragment tile (padded to
//! a multiple of 16 rows and masked on store); under `StagePipeline::Single`, `br` monotone register cursors merge
//! the queries' ascending selected-block streams and unfinished tail blocks into `cand_array` (plus per-candidate
//! `br`-bit visibility masks in `cand_mask_array` when `br > 1`), exiting the key loop as soon as all cursors finish.
//!
//! The two products run on the micro-tile of the schedule ([`AttentionMicro`]): register tiles per lane, or
//! matrix fragments per wave (POOT-1437). A fragment tile stages Q, K, V and P in the operand dtype, and a `Declared`
//! fragment layout reads its accumulator elements in place. An `Opaque` one spills each accumulator to a scratch
//! array and reads it back after a barrier (the scores), and rescales the output by spill, scale and reload, which
//! adds two barriers to step 3.
//!
//! After the last block every lane divides its output elements by their row's `l` and stores the real rows.
//!
//! Every barrier sits in the key loop, whose bounds are uniform over the workgroup: they come from the block's
//! query positions (all of its rows), the live length and the capacity. The loop starts at the block of the
//! earliest key a row's window shows and ends at the last key a row sees. A key past that end is staged as zero
//! and reads nothing, so no read passes the live length, the capacity or the slot map. Unlike the streaming
//! schedule, a key one row of the block sees is read by every row of it: a non-finite value there reaches a row
//! that cannot see it as `0 * inf`, NaN. Real key and value rows are finite.
//!
//! A score of `-inf` (hidden, or an additive `-inf`) weighs exactly zero, and a row that has seen only such
//! scores keeps `m = -inf` and is routed around `-inf - -inf`; a row with no visible key at all divides zero by
//! zero, the oracle's NaN, as the streaming schedule does.

mod async_ring;
mod layout;

use poot_kernel_ir::{
    BinOp, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue, Ty, Unrolling,
};

use self::async_ring::{
    WarpSoftmaxState, emit_double_async_walk, emit_single_warp_softmax_walk, fast_weight,
    row_inv_sum, safe_max, stage_p_elements,
};
pub(super) use self::layout::lds_bytes;
use self::layout::{
    ALPHA_ARRAY, L_ARRAY, M_ARRAY, NEW_M_ARRAY, QTile, RED_ARRAY, StagedTiles, TiledLayout,
    vec_lanes_for,
};
use super::{
    AttentionMicro, AttentionSchedule, AttentionSpec, GENERATOR, KeyBound, KeyLayout, KvLane,
    LaneTile, MaskKind, QOperand, WaveTile, count, count_to, emit_score, f32_array, f32c, local_op,
};
use crate::KernelGenError;
use crate::data_movement::Cfg;
use crate::emit::{Emit, bin, cu};
use crate::helpers::{elem, ld, slice_dtype, slice_f32};
use crate::microtile::{
    Acc, Coord, Elements, Geometry, HeldA, MicroTile, RowValues, ScratchLds, Staged, StagedMajor,
};
use poot_target::RoundingConversions;

/// Depth steps one trip of a scalar product's run-time loop unrolls.
const UNROLL: usize = 8;

fn op(local: Local) -> Operand {
    local_op(local)
}

/// A usize `a op n`.
fn un(e: &mut Emit, op_: BinOp, a: Local, n: usize) -> Local {
    bin(e, Ty::Usize, op_, op(a), cu(n))
}

/// A usize `a op b`.
fn uu(e: &mut Emit, op_: BinOp, a: Local, b: Local) -> Local {
    bin(e, Ty::Usize, op_, op(a), op(b))
}

/// `if cond { a } else { b }`.
fn select(e: &mut Emit, ty: Ty, cond: Local, a: Operand, b: Operand) -> Local {
    e.let_(
        ty,
        Rvalue::Select {
            condition: op(cond),
            if_true: a,
            if_false: b,
        },
    )
}

/// The `I32` word `buf[at]` as an index, a negative one read as 0.
fn non_negative_index(e: &mut Emit, buf: Local, at: Local) -> Local {
    let raw = e.let_(Ty::I32, Rvalue::Use(crate::helpers::copy(elem(buf, at))));
    let at_least_zero = bin(
        e,
        Ty::I32,
        BinOp::Max,
        op(raw),
        Operand::Const(Constant::I32(0)),
    );
    e.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: op(at_least_zero),
        },
    )
}

/// Row `row`'s running maximum before and after this block: `m` from workgroup memory, and `max(m, ..)` of the
/// block's partial maxima its `owners` lanes published.
fn running_max(e: &mut Emit, row: Local, owners: usize) -> (Local, Local) {
    let old = e.read_lds(Ty::F32, M_ARRAY, op(row));
    let base = un(e, BinOp::Mul, row, owners);
    let new = (0..owners).fold(old, |max, o| {
        let at = un(e, BinOp::Add, base, o);
        let part = e.read_lds(Ty::F32, RED_ARRAY, op(at));
        bin(e, Ty::F32, BinOp::Max, op(max), op(part))
    });
    (old, new)
}

/// The rescale of what a row held when its maximum moves from `old` to `new`: `exp(old - new)`, exactly 0 for a
/// row that has seen only `-inf` scores (whose state is empty).
fn rescale(e: &mut Emit, old: Local, new: Local) -> Local {
    let behind = bin(e, Ty::F32, BinOp::Sub, op(old), op(new));
    let factor = e.let_(
        Ty::F32,
        Rvalue::MathUnary(poot_kernel_ir::MathOp::Exp, op(behind)),
    );
    let empty = bin(e, Ty::Bool, BinOp::Eq, op(old), f32c(f32::NEG_INFINITY));
    select(e, Ty::F32, empty, f32c(0.0), op(factor))
}

/// Where a workgroup's tile rows sit in the operands.
#[derive(Clone, Copy)]
struct TileRows {
    b: Local,
    first_row: Local,
    first_head: Local,
    br: usize,
    n_rep: usize,
    padded_heads: bool,
    hq: usize,
    lq: usize,
}

impl TileRows {
    /// Tile row `r`'s query head (a row padded past `br * n_rep` reads the group's last head).
    fn head(self, e: &mut Emit, r: Local) -> Local {
        let within = un(e, BinOp::Div, r, self.br);
        let within = if self.padded_heads {
            un(e, BinOp::Min, within, self.n_rep - 1)
        } else {
            within
        };
        uu(e, BinOp::Add, self.first_head, within)
    }

    /// Tile row `r`'s query row (unclamped: a padded row is past `lq`).
    fn query(self, e: &mut Emit, r: Local) -> Local {
        let within = un(e, BinOp::Rem, r, self.br);
        uu(e, BinOp::Add, self.first_row, within)
    }

    /// Tile row `r`'s query row, a padded one read as the last real row.
    fn clamped_query(self, e: &mut Emit, r: Local) -> Local {
        let i = self.query(e, r);
        un(e, BinOp::Min, i, self.lq - 1)
    }

    /// The `(batch, head, query)` row of `q` and `out`.
    fn flat(self, e: &mut Emit, h: Local, i: Local) -> Local {
        let by_batch = un(e, BinOp::Mul, self.b, self.hq);
        let bh = uu(e, BinOp::Add, by_batch, h);
        let by_row = un(e, BinOp::Mul, bh, self.lq);
        uu(e, BinOp::Add, by_row, i)
    }

    /// The query's index among the `[B, Lq]` positions.
    fn position_index(self, e: &mut Emit, i: Local) -> Local {
        let by_batch = un(e, BinOp::Mul, self.b, self.lq);
        uu(e, BinOp::Add, by_batch, i)
    }
}

/// A `depth`-deep product `acc += A[:, ..depth] * B[..depth, :]` in the micro-tile's steps of [`MicroTile::kappa`]
/// values: a run-time loop of trips of [`trip_steps`] steps, then the remainder unrolled.
fn product(
    c: &mut Cfg,
    micro: MicroTile,
    g: &Geometry,
    acc: &mut Acc,
    (a, b): (Staged, Staged),
    depth: usize,
) {
    let kappa = micro.kappa();
    let steps = depth / kappa;
    let trip = trip_steps(micro);
    let whole = steps / trip * trip;
    if whole > 0 {
        count(c, cu(0), whole, trip, |c, s0| {
            c.emit(|e| {
                for u in 0..trip {
                    if u > 0 {
                        e.push(poot_kernel_ir::Statement::SchedulingBoundary);
                    }
                    let step = un(e, BinOp::Add, s0, u);
                    let k = un(e, BinOp::Mul, step, kappa);
                    micro.step_at(e, g, acc, a, b, k);
                }
            });
        });
    }
    c.emit(|e| {
        for step in whole..steps {
            if step > whole {
                e.push(poot_kernel_ir::Statement::SchedulingBoundary);
            }
            micro.step(e, g, acc, a, b, step * kappa);
        }
    });
}

/// A `depth`-deep product `acc += A[:, a_offset..a_offset + depth] * B[..depth, :]`.
fn product_offset(
    c: &mut Cfg,
    micro: MicroTile,
    g: &Geometry,
    acc: &mut Acc,
    (a, b): (Staged, Staged),
    a_offset: usize,
    depth: usize,
) {
    if a_offset == 0 {
        product(c, micro, g, acc, (a, b), depth);
        return;
    }
    let kappa = micro.kappa();
    let steps = depth / kappa;
    let trip = trip_steps(micro);
    let whole = steps / trip * trip;
    if whole > 0 {
        count(c, cu(0), whole, trip, |c, s0| {
            c.emit(|e| {
                for u in 0..trip {
                    let step = un(e, BinOp::Add, s0, u);
                    let kb = un(e, BinOp::Mul, step, kappa);
                    let ka = un(e, BinOp::Add, kb, a_offset);
                    micro.step_at_pair(e, g, acc, (a, ka), (b, kb));
                }
            });
        });
    }
    c.emit(|e| {
        for step in whole..steps {
            let kb = step * kappa;
            micro.step_pair(e, g, acc, (a, a_offset + kb), (b, kb));
        }
    });
}

/// The steps one trip of a product's run-time loop unrolls: [`UNROLL`] scalar steps, or the two fragment steps
/// of one staging round ([`MicroTile::block_k`]). A fragment step loads its operand fragments before its
/// multiplies, and a longer trip lets the scheduler hoist the loads of every step ahead of the first multiply.
fn trip_steps(micro: MicroTile) -> usize {
    match micro {
        MicroTile::Scalar { .. } => UNROLL,
        MicroTile::Fragment(tile) => {
            if tile.rows + tile.cols >= 8 {
                1
            } else {
                micro.block_k() / micro.kappa()
            }
        }
    }
}

/// The word of element `(k, x)` (staged depth `k`, the tile's row or column `x`) of `tile`.
fn staged_word(e: &mut Emit, tile: Staged, k: Local, x: Local) -> Local {
    let (outer, inner) = match tile.major {
        StagedMajor::K => (k, x),
        StagedMajor::X => (x, k),
    };
    let row = un(e, BinOp::Mul, outer, tile.stride);
    uu(e, BinOp::Add, row, inner)
}

/// The keys one workgroup walks, all uniform over it: `[first, end)` is every key some row of the block sees (from
/// the first key block a row's window reaches), `[full_start, full_end)` the keys every row sees, and `live_end`
/// the capacity or the live length.
struct KeyRange {
    first: Local,
    end: Local,
    full_start: Local,
    full_end: Local,
    live_end: Local,
}

/// Build the tiled attention kernel `spec` describes over its row groups `rows`, on the same 2-D `x_groups` fold
/// and with the same parameters as the streaming body ([`super::attention_body`]).
pub(super) fn tiled_body(
    name: &str,
    spec: &AttentionSpec,
    rows: std::ops::Range<usize>,
    x_groups: usize,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let layout = TiledLayout::of(spec)?;
    let TiledLayout {
        rows: tile_rows,
        logical_rows,
        br,
        bc,
        lanes,
        score: score_grid,
        out: out_grid,
        q: _,
        k_chunk: _,
        v_chunk: _,
        selected: _,
        packed_q: _,
        packed_kv: _,
        packed_p: _,
        packed_v: _,
        warp_row_softmax,
        async_v: _,
        single_pipelined_v: _,
        alias_scratch_in_kv: _,
        pipeline: _,
    } = layout;
    let AttentionSpec {
        batch: _,
        hq,
        n_rep,
        lq,
        lk,
        dk,
        dv,
        key,
        score: _,
        mask: mask_kind,
        bound,
        sink,
        schedule: _,
        kv,
        precision,
    } = *spec;
    // One staged tile per operand: a narrowed operand is rounded as it is staged (Q, K, V and P).
    let tiles = layout.tiles(dk, dv);
    let scratch = layout.scratch_lds();
    let hkv = hq / n_rep;
    let blocks_per_head = lq.div_ceil(br);
    let shared_dim = match key {
        KeyLayout::Single | KeyLayout::Paged { .. } => 0,
        KeyLayout::Split { shared_dim } => shared_dim,
    };
    let head_dim = dk - shared_dim;

    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false), // 1 q
        kv.param(),                  // 2 k
        kv.param(),                  // 3 v
    ];
    // 4 the query positions, the additive mask, or the selected block ids and the query positions (5)
    let block_pos = match mask_kind {
        MaskKind::Causal { .. } => {
            params.push(ld(slice_dtype(Ty::I32, false), false));
            None
        }
        MaskKind::Broadcast | MaskKind::PerHead => {
            params.push(ld(slice_f32(false), false));
            None
        }
        MaskKind::Blocks { .. } => {
            params.push(ld(slice_dtype(Ty::I32, false), false));
            params.push(ld(slice_dtype(Ty::I32, false), false));
            Some(Local { index: 5 })
        }
    };
    let mut next_param = |decl| {
        params.push(decl);
        Local {
            index: params.len() as u32 - 1,
        }
    };
    let k_shared = match key {
        KeyLayout::Split { .. } => Some(next_param(kv.param())),
        KeyLayout::Single | KeyLayout::Paged { .. } => None,
    };
    let read = match key {
        KeyLayout::Paged { block } => Some((
            next_param(ld(slice_dtype(Ty::I32, false), false)),
            block.get(),
        )),
        KeyLayout::Single | KeyLayout::Split { .. } => None,
    };
    let len = match bound {
        KeyBound::Live => Some(next_param(ld(slice_dtype(Ty::I32, false), false))),
        KeyBound::Static => None,
    };
    let sinks = sink.param().map(&mut next_param);
    let out = next_param(ld(slice_f32(true), true));
    let (q, k, v, mask) = (
        Local { index: 1 },
        Local { index: 2 },
        Local { index: 3 },
        Local { index: 4 },
    );
    let mut c = Cfg::new(params);

    let group_x = c.index(IndexAxis::GroupX);
    let group_y = c.index(IndexAxis::GroupY);
    let lane = c.index(IndexAxis::LocalX);
    let place = c.emit(|e| {
        let by_row = un(e, BinOp::Mul, group_y, x_groups);
        uu(e, BinOp::Add, by_row, group_x)
    });
    let in_range = c.bin(Ty::Bool, BinOp::Lt, op(place), cu(rows.len()));

    c.if_then(in_range, |c| {
        // The row group `((b * hkv) + kv_head) * blocks_per_head + block`. Under a causal mask, blocks
        // within each `(b, kv_head)` run longest-walk first (`blocks_per_head - 1` down to `0`) so
        // heavy query tiles launch first and short prefix tiles pack the dispatch tail cleanly.
        let (tile, kv_head) = c.emit(|e| {
            let g = un(e, BinOp::Add, place, rows.start);
            let raw_block = un(e, BinOp::Rem, g, blocks_per_head);
            let block = if matches!(mask_kind, MaskKind::Causal { .. }) && blocks_per_head > 1 {
                let last_block = e.let_(Ty::Usize, Rvalue::Use(cu(blocks_per_head - 1)));
                uu(e, BinOp::Sub, last_block, raw_block)
            } else {
                raw_block
            };
            let by_head = un(e, BinOp::Div, g, blocks_per_head);
            let kv_head = un(e, BinOp::Rem, by_head, hkv);
            let b = un(e, BinOp::Div, by_head, hkv);
            let tile = TileRows {
                b,
                first_row: un(e, BinOp::Mul, block, br),
                first_head: un(e, BinOp::Mul, kv_head, n_rep),
                br,
                n_rep,
                padded_heads: tile_rows > logical_rows,
                hq,
                lq,
            };
            (tile, kv_head)
        });

        let load_q_vec = |e: &mut Emit, r: Local, d0: Local, vec_lanes: usize| {
            let h = tile.head(e, r);
            let i = tile.clamped_query(e, r);
            let row = tile.flat(e, h, i);
            let base = un(e, BinOp::Mul, row, dk);
            let at = uu(e, BinOp::Add, base, d0);
            crate::helpers::emit_aligned_vec_loads(e, q, at, vec_lanes, Ty::F32, vec_lanes)
        };
        // Stage Q once, adjacent lanes on adjacent channels of a query row, into its own array for the whole loop. A
        // held Q is staged after the geometry below.
        if let QTile::Staged(staged) = tiles.q {
            stage_strided_tile(
                c,
                (lane, lanes),
                StageWindow {
                    rows: tile_rows,
                    width: dk,
                    col_offset: 0,
                    row_stride: dk,
                    elem_bytes: std::mem::size_of::<f32>(),
                },
                StageDest {
                    order: StageOrder::AlongColumns,
                    axes: LdsAxes::DepthIsCol,
                    tile: staged,
                    lds_col_offset: 0,
                },
                load_q_vec,
                |e, value| {
                    score_grid
                        .micro
                        .stage_operand(e, precision, None, conversions, value)
                },
            );
        }
        // Each row's running state: empty, or the head's sink logit with its unit mass (held in
        // registers under `warp_row_softmax`, or in `M_ARRAY` / `L_ARRAY` otherwise).
        if !warp_row_softmax {
            count(c, op(lane), tile_rows, lanes, |c, r| {
                c.emit(|e| {
                    let (m0, l0) = match sinks {
                        None => (f32c(f32::NEG_INFINITY), f32c(0.0)),
                        Some(sinks) => {
                            let h = tile.head(e, r);
                            let logit = sink.read(e, sinks, h);
                            (op(logit), f32c(1.0))
                        }
                    };
                    e.write_lds(M_ARRAY, op(r), m0);
                    e.write_lds(L_ARRAY, op(r), l0);
                });
            });
        }

        let selection = match (
            mask_kind,
            block_pos,
            layout.cand_array(),
            layout.is_double_async(),
        ) {
            (MaskKind::Blocks { ratio, k }, Some(pos), Some(cand_array), true) => Some(
                emit_block_selection(c, tile, mask, pos, (ratio, k, lk), cand_array),
            ),
            _ => None,
        };
        let multi_selection = match (
            mask_kind,
            block_pos,
            layout.cand_array(),
            layout.is_double_async(),
        ) {
            (MaskKind::Blocks { ratio, k }, Some(pos), Some(cand_array), false) => {
                Some(emit_multi_block_selection(
                    c,
                    tile,
                    mask,
                    pos,
                    (ratio, k, lk),
                    cand_array,
                    layout.cand_mask_array(),
                ))
            }
            _ => None,
        };
        let keys = key_range(c, (tile, mask, len), (mask_kind, lk, bc));
        let (gs, go) = c.emit(|e| (score_grid.geometry(e, lane), out_grid.geometry(e, lane)));
        let row_query_bits = layout.cand_mask_array().map(|_| {
            c.emit(|e| {
                gs.row_values(e, |e, r| {
                    let b = un(e, BinOp::Rem, r, tile.br);
                    let b_u32 = e.let_(
                        Ty::U32,
                        Rvalue::Cast {
                            to: Ty::U32,
                            operand: op(b),
                        },
                    );
                    bin(
                        e,
                        Ty::U32,
                        BinOp::Shl,
                        Operand::Const(Constant::U32(1)),
                        op(b_u32),
                    )
                })
            })
        });
        let mut warp_softmax =
            warp_row_softmax.then(|| WarpSoftmaxState::init(c, &gs, tile, sink, sinks));
        // A held Q is staged through the key/value array a chunk of channels at a time, each wave loading its A
        // fragments of the chunk's depth steps before the next chunk overwrites it.
        let held = match tiles.q {
            QTile::Staged(_) => None,
            QTile::Held { through, chunk } => {
                let kappa = score_grid.micro.kappa();
                let mut held = Vec::with_capacity(dk / kappa);
                for d0 in (0..dk).step_by(chunk) {
                    stage_strided_tile(
                        c,
                        (lane, lanes),
                        StageWindow {
                            rows: tile_rows,
                            width: chunk,
                            col_offset: d0,
                            row_stride: dk,
                            elem_bytes: std::mem::size_of::<f32>(),
                        },
                        StageDest {
                            order: StageOrder::AlongColumns,
                            axes: LdsAxes::DepthIsCol,
                            tile: through,
                            lds_col_offset: 0,
                        },
                        |e, r, d_local, vec_lanes| {
                            let channel = if d0 == 0 {
                                d_local
                            } else {
                                un(e, BinOp::Add, d_local, d0)
                            };
                            load_q_vec(e, r, channel, vec_lanes)
                        },
                        |e, value| {
                            score_grid
                                .micro
                                .stage_operand(e, precision, None, conversions, value)
                        },
                    );
                    c.barrier();
                    held.extend(c.emit(|e| {
                        (0..chunk / kappa)
                            .map(|step| score_grid.micro.hold_a(e, &gs, through, step * kappa))
                            .collect::<Vec<_>>()
                    }));
                    // The last chunk's loads are ordered before the first key block's staging by the barrier
                    // that publishes the rows' state below.
                    if d0 + chunk < dk {
                        c.barrier();
                    }
                }
                Some(held)
            }
        };
        // The score rows' query positions (causal) or additive-mask rows (`(plane * lq + i) * lk`).
        let row_positions = match mask_kind {
            MaskKind::Causal { .. } => Some(c.emit(|e| {
                gs.row_values(e, |e, r| {
                    let i = tile.clamped_query(e, r);
                    let at = tile.position_index(e, i);
                    non_negative_index(e, mask, at)
                })
            })),
            MaskKind::Broadcast | MaskKind::PerHead | MaskKind::Blocks { .. } => None,
        };
        let mask_rows = match mask_kind {
            MaskKind::Broadcast | MaskKind::PerHead => Some(c.emit(|e| {
                gs.row_values(e, |e, r| {
                    let i = tile.clamped_query(e, r);
                    let plane = match mask_kind {
                        MaskKind::PerHead => {
                            let by_batch = un(e, BinOp::Mul, tile.b, hq);
                            let h = tile.head(e, r);
                            uu(e, BinOp::Add, by_batch, h)
                        }
                        _ => tile.b,
                    };
                    let by_plane = un(e, BinOp::Mul, plane, lq);
                    let row = uu(e, BinOp::Add, by_plane, i);
                    un(e, BinOp::Mul, row, lk)
                })
            })),
            MaskKind::Causal { .. } | MaskKind::Blocks { .. } => None,
        };

        let mut acc_o = c.emit(|e| {
            let mut acc = out_grid.micro.accumulator(e.parts().0);
            out_grid.micro.zero(e, &mut acc);
            acc
        });
        // Q^T and the row state are visible to every lane.
        c.barrier();

        // The storage rows of key `t`: of the key's own part, its value, and (dense) its shared part.
        let kv_plane = c.emit(|e| {
            let by_batch = un(e, BinOp::Mul, tile.b, hkv);
            uu(e, BinOp::Add, by_batch, kv_head)
        });
        let walk = BlockWalk {
            spec,
            layout,
            tiles: &tiles,
            scratch,
            conversions,
            tile,
            lane,
            keys,
            selection,
            multi_selection,
            gs,
            go,
            held,
            row_positions,
            row_query_bits,
            mask_rows,
            addresses: KeyAddresses {
                read,
                lk,
                hkv,
                kv_head,
                kv_plane,
                b: tile.b,
            },
            operands: KeyOperands {
                k,
                k_shared,
                v,
                mask,
                head_dim,
                shared_dim,
            },
        };
        if walk.layout.is_double_async() {
            emit_double_async_walk(c, &walk, warp_softmax.as_mut(), &mut acc_o);
        } else if let Some(reg_state) = warp_softmax.as_mut() {
            emit_single_warp_softmax_walk(c, &walk, reg_state, &mut acc_o);
        } else {
            match &walk.multi_selection {
                None => {
                    count_to(c, op(walk.keys.first), op(walk.keys.end), bc, |c, k0| {
                        let keys = BlockKeys::Dense {
                            k0,
                            end: walk.keys.end,
                        };
                        emit_key_block(c, &walk, keys, k0, &mut acc_o);
                    });
                }
                Some(sel) => {
                    emit_selected_single_walk(c, &walk, sel, |c, keys, c0| {
                        emit_key_block(c, &walk, keys, c0, &mut acc_o);
                    });
                }
            }
        }
        emit_output(c, &walk, warp_softmax.as_ref(), acc_o, out);
    });

    let mut body = c.finish(name);
    body.workgroup_size = [lanes as u32, 1, 1];
    body.unrolling = Unrolling::Generator;
    body.workgroup_locals = layout.locals(dk, dv);
    Ok(body)
}

/// Where the storage rows of a key are.
#[derive(Clone, Copy)]
struct KeyAddresses {
    /// A paged key's block table and its block length.
    read: Option<(Local, usize)>,
    lk: usize,
    hkv: usize,
    kv_head: Local,
    /// The `(batch, kv head)` plane of a dense key.
    kv_plane: Local,
    b: Local,
}

impl KeyAddresses {
    /// The storage rows of key `t`: of the key's own part, its value, and (dense) its shared part.
    fn rows(self, e: &mut Emit, t: Local) -> (Local, Local) {
        let Self {
            read,
            lk,
            hkv,
            kv_head,
            kv_plane,
            b,
        } = self;
        match read {
            None => {
                let plane = un(e, BinOp::Mul, kv_plane, lk);
                let row = uu(e, BinOp::Add, plane, t);
                let by_batch = un(e, BinOp::Mul, b, lk);
                (row, uu(e, BinOp::Add, by_batch, t))
            }
            Some((read, block)) => {
                let base = un(e, BinOp::Mul, b, lk / block);
                let entry = un(e, BinOp::Div, t, block);
                let at = uu(e, BinOp::Add, base, entry);
                let word = e.let_(Ty::I32, Rvalue::Use(crate::helpers::copy(elem(read, at))));
                let block_id = e.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: op(word),
                    },
                );
                let first = un(e, BinOp::Mul, block_id, block);
                let within = un(e, BinOp::Rem, t, block);
                let slot = uu(e, BinOp::Add, first, within);
                let by_slot = un(e, BinOp::Mul, slot, hkv);
                let pool_row = uu(e, BinOp::Add, by_slot, kv_head);
                (pool_row, pool_row)
            }
        }
    }
}

/// The key and value operands of the walk, and how a split key's channels divide.
#[derive(Clone, Copy)]
struct KeyOperands {
    k: Local,
    k_shared: Option<Local>,
    v: Local,
    /// The additive mask, when the spec has one.
    mask: Local,
    head_dim: usize,
    shared_dim: usize,
}

/// Uniform coordinates and parameters of one workgroup's block-selected query (`br == 1`).
#[derive(Clone, Copy)]
struct BlockSelection {
    ids: Local,
    ids_row: Local,
    position: Local,
    tail_start: Local,
    ratio: usize,
    k: usize,
    lk: usize,
    candidates: usize,
    cand_array: u8,
}

fn emit_block_selection(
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
fn resolve_candidate(e: &mut Emit, sel: &BlockSelection, candidate: Local) -> (Local, Local) {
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
fn emit_block_has_any(c: &mut Cfg, sel: &BlockSelection, c0: Local, bc: usize) -> Local {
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
fn emit_populate_candidates(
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
struct MultiBlockSelection {
    ids: Local,
    ratio: usize,
    k: usize,
    lk: usize,
    max_blocks: usize,
    cand_array: u8,
    cand_mask_array: Option<u8>,
    queries: Vec<QueryStream>,
}

fn emit_multi_block_selection(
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
fn emit_selected_single_walk(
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

/// What every key block of one workgroup's walk reads, uniform over the walk.
struct BlockWalk<'a> {
    spec: &'a AttentionSpec,
    layout: TiledLayout,
    tiles: &'a StagedTiles,
    /// The array an opaque fragment spills to.
    scratch: Option<ScratchLds>,
    conversions: RoundingConversions,
    tile: TileRows,
    lane: Local,
    keys: KeyRange,
    selection: Option<BlockSelection>,
    multi_selection: Option<MultiBlockSelection>,
    /// The geometry of the score product and of the output product.
    gs: Geometry,
    go: Geometry,
    /// The A fragments of a held Q, one per depth step.
    held: Option<Vec<HeldA>>,
    /// The score rows' query positions under a causal mask, or their rows of an additive mask.
    row_positions: Option<RowValues>,
    /// Per-row `1u32 << (row % br)` visibility bitmask for `br > 1` block-selected attention.
    row_query_bits: Option<RowValues>,
    mask_rows: Option<RowValues>,
    addresses: KeyAddresses,
    operands: KeyOperands,
}

/// One key block of the walk, the module's four steps: stage `K^T` and score `Q K^T`, then publish the rows'
/// maxima; stage `V`, move the running maxima on, stage `P` and rescale the output; accumulate `O += P V` and
/// move the rows' state on.
fn emit_key_block(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block_keys: BlockKeys,
    k0: Local,
    acc_o: &mut Acc,
) {
    let mut s = emit_stage_and_score_keys(c, walk, block_keys, k0);
    emit_hide_unseen(c, walk, k0, &mut s);
    c.emit(|e| s.row_reduce(e, BinOp::Max).publish(e, &walk.gs, RED_ARRAY));
    c.barrier();
    let v_first_stage = StageKeys {
        keys: block_keys,
        key_offset: 0,
        rows: walk.layout.v_chunk,
        lane: walk.lane,
        lanes: walk.layout.lanes,
        kv: walk.spec.kv,
    };
    if walk.layout.alias_scratch_in_kv {
        // When `Opaque` accumulator scratch aliases onto `KV_ARRAY`, spill/scale/reload `acc_o` through
        // `KV_ARRAY` before staging `V` into `KV_ARRAY`, with barriers separating every handoff.
        let TiledLayout {
            rows: tile_rows,
            lanes,
            out: out_grid,
            ..
        } = walk.layout;
        let (tiles, conversions, gs, go, lane, scratch) = (
            walk.tiles,
            walk.conversions,
            &walk.gs,
            &walk.go,
            walk.lane,
            walk.scratch,
        );
        let owners = gs.row_owners();
        count(c, op(lane), tile_rows, lanes, |c, r| {
            c.emit(|e| {
                let (old, new) = running_max(e, r, owners);
                let alpha = rescale(e, old, new);
                e.write_lds(NEW_M_ARRAY, op(r), op(new));
                e.write_lds(ALPHA_ARRAY, op(r), op(alpha));
            });
        });
        c.emit(|e| out_grid.micro.spill(e, go, acc_o, scratch));
        c.barrier();
        c.emit(|e| {
            let maxima = gs.row_values(e, |e, row| {
                let m = e.read_lds(Ty::F32, NEW_M_ARRAY, op(row));
                safe_max(e, m)
            });
            s.map_rows(e, &maxima, |e, _, m_safe, value| {
                fast_weight(e, value, m_safe)
            });
            s.row_reduce(e, BinOp::Add).publish(e, gs, RED_ARRAY);
            stage_p_elements(
                e,
                s,
                tiles.p,
                out_grid.micro,
                walk.spec.precision,
                conversions,
            );
            let alphas = go.row_values(e, |e, row| e.read_lds(Ty::F32, ALPHA_ARRAY, op(row)));
            out_grid.micro.scale_spilled(e, go, &alphas, scratch);
        });
        c.barrier();
        c.emit(|e| out_grid.micro.reload(e, go, acc_o, scratch));
        c.barrier();
        emit_stage_value_chunk(c, walk, &v_first_stage);
        c.barrier();
    } else {
        let alphas = emit_weigh_and_stage_values(c, walk, &v_first_stage, s);
        emit_rescale_output(c, walk, &alphas, acc_o);
    }
    emit_accumulate_output(c, walk, block_keys, acc_o);
}

/// Stage an unchunked `bc x dk` key block (`k` plus optional `k_shared`) into `tiles.k`.
fn emit_stage_full_k(c: &mut Cfg, walk: &BlockWalk<'_>, block_keys: BlockKeys) {
    let AttentionSpec { kv, precision, .. } = *walk.spec;
    let KeyOperands {
        k,
        k_shared,
        head_dim,
        shared_dim,
        ..
    } = walk.operands;
    let TiledLayout {
        bc,
        lanes,
        score: score_grid,
        ..
    } = walk.layout;
    let stage = StageKeys {
        keys: block_keys,
        key_offset: 0,
        rows: bc,
        lane: walk.lane,
        lanes,
        kv,
    };
    stage.run_tile(
        c,
        (k, head_dim, 0, head_dim),
        StageDest {
            order: StageOrder::AlongColumns,
            axes: LdsAxes::DepthIsCol,
            tile: walk.tiles.k,
            lds_col_offset: 0,
        },
        |e, t| walk.addresses.rows(e, t).0,
        |e, value| {
            score_grid
                .micro
                .stage_operand(e, precision, kv.fragment(), walk.conversions, value)
        },
    );
    if let Some(k_shared) = k_shared {
        stage.run_tile(
            c,
            (k_shared, shared_dim, 0, shared_dim),
            StageDest {
                order: StageOrder::AlongColumns,
                axes: LdsAxes::DepthIsCol,
                tile: walk.tiles.k,
                lds_col_offset: head_dim,
            },
            |e, t| walk.addresses.rows(e, t).1,
            |e, value| {
                score_grid
                    .micro
                    .stage_operand(e, precision, kv.fragment(), walk.conversions, value)
            },
        );
    }
}

/// Steps 1 & 2: stage `K^T` (in one pass when `k_chunk == dk`, or in `k_chunk`-channel passes) and accumulate
/// `S = Q K^T` into each lane's score tile, scored, with the additive mask added.
fn emit_stage_and_score_keys(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block_keys: BlockKeys,
    k0: Local,
) -> Elements {
    let AttentionSpec {
        dk,
        lk,
        score,
        kv,
        precision,
        ..
    } = *walk.spec;
    let KeyOperands {
        k,
        k_shared,
        head_dim,
        shared_dim,
        mask,
        ..
    } = walk.operands;
    let BlockWalk {
        tiles,
        scratch,
        conversions,
        addresses,
        gs,
        held,
        mask_rows,
        ..
    } = walk;
    let TiledLayout {
        bc,
        lanes,
        score: score_grid,
        k_chunk,
        ..
    } = walk.layout;
    let scratch = *scratch;
    let stage = StageKeys {
        keys: block_keys,
        key_offset: 0,
        rows: bc,
        lane: walk.lane,
        lanes,
        kv,
    };

    let mut acc_s = if k_chunk == dk {
        emit_stage_full_k(c, walk, block_keys);
        c.barrier();
        let mut acc_s = c.emit(|e| {
            let mut acc = score_grid.micro.accumulator(e.parts().0);
            score_grid.micro.zero(e, &mut acc);
            acc
        });
        match (held, tiles.q) {
            (None, QTile::Staged(q_tile)) => {
                product(c, score_grid.micro, gs, &mut acc_s, (q_tile, tiles.k), dk);
            }
            // A held fragment is a register: its depth step is a compile-time one, so the product is unrolled.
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
        acc_s
    } else {
        let mut acc_s = c.emit(|e| {
            let mut acc = score_grid.micro.accumulator(e.parts().0);
            score_grid.micro.zero(e, &mut acc);
            acc
        });
        let kappa = score_grid.micro.kappa();
        for d0 in (0..dk).step_by(k_chunk) {
            if d0 < head_dim {
                stage.run_tile(
                    c,
                    (k, k_chunk, d0, head_dim),
                    StageDest {
                        order: StageOrder::AlongColumns,
                        axes: LdsAxes::DepthIsCol,
                        tile: tiles.k,
                        lds_col_offset: 0,
                    },
                    |e, t| addresses.rows(e, t).0,
                    |e, value| {
                        score_grid.micro.stage_operand(
                            e,
                            precision,
                            kv.fragment(),
                            *conversions,
                            value,
                        )
                    },
                );
            } else {
                let k_shared = k_shared.expect("channels past head_dim belong to k_shared");
                stage.run_tile(
                    c,
                    (k_shared, k_chunk, d0 - head_dim, shared_dim),
                    StageDest {
                        order: StageOrder::AlongColumns,
                        axes: LdsAxes::DepthIsCol,
                        tile: tiles.k,
                        lds_col_offset: 0,
                    },
                    |e, t| addresses.rows(e, t).1,
                    |e, value| {
                        score_grid.micro.stage_operand(
                            e,
                            precision,
                            kv.fragment(),
                            *conversions,
                            value,
                        )
                    },
                );
            }
            c.barrier();
            match (held, tiles.q) {
                (None, QTile::Staged(q_tile)) => {
                    product_offset(
                        c,
                        score_grid.micro,
                        gs,
                        &mut acc_s,
                        (q_tile, tiles.k),
                        d0,
                        k_chunk,
                    );
                }
                (Some(held), QTile::Held { .. }) => {
                    let first_step = d0 / kappa;
                    let steps = k_chunk / kappa;
                    c.emit(|e| {
                        for step in 0..steps {
                            score_grid.micro.step_held(
                                e,
                                gs,
                                &mut acc_s,
                                &held[first_step + step],
                                tiles.k,
                                step * kappa,
                            );
                        }
                    });
                }
                _ => unreachable!("Q is held exactly when its tile is"),
            }
            if d0 + k_chunk < dk {
                c.barrier();
            }
        }
        acc_s
    };

    // An opaque fragment's elements are read back from workgroup memory, once every wave has stored its own.
    // When scratch aliases onto `KV_ARRAY`, separate the last `K` fragment loads from the `S` spill writes.
    if score_grid.micro.needs_spill() {
        if walk.layout.alias_scratch_in_kv {
            c.barrier();
        }
        let acc_ref = &acc_s;
        c.emit(|e| score_grid.micro.spill(e, gs, acc_ref, scratch));
        c.barrier();
    }
    let _ = &mut acc_s;
    c.emit(|e| {
        let mut s = score_grid.micro.elements(e, gs, acc_s, scratch);
        s.map(e, |e, _, dot| emit_score(e, score, dot));
        if let Some(mask_rows) = mask_rows {
            s.map_rows(e, mask_rows, |e, coord, row, value| {
                let t = uu(e, BinOp::Add, k0, coord.col);
                let t = un(e, BinOp::Min, t, lk - 1);
                let at = uu(e, BinOp::Add, row, t);
                let added = e.let_(Ty::F32, Rvalue::Use(crate::helpers::copy(elem(mask, at))));
                bin(e, Ty::F32, BinOp::Add, op(value), op(added))
            });
        }
        s
    })
}

/// Turn the scores a row cannot see into `-inf`. Under a block selection, a candidate is visible when its resolved
/// index in `cand_array` is non-negative (`br == 1`) or its per-query bit in `cand_mask_array` is set (`br > 1`);
/// otherwise only a block some row cannot see whole hides any.
fn emit_hide_unseen(c: &mut Cfg, walk: &BlockWalk<'_>, k0: Local, s: &mut Elements) {
    if let (Some(cand_mask_array), Some(row_query_bits)) =
        (walk.layout.cand_mask_array(), &walk.row_query_bits)
    {
        c.emit(|e| {
            let zero_u32 = Operand::Const(Constant::U32(0));
            s.map_rows(e, row_query_bits, |e, coord, bit, value| {
                let mask = e.read_lds(Ty::U32, cand_mask_array, op(coord.col));
                let hit = bin(e, Ty::U32, BinOp::BitAnd, op(mask), op(bit));
                let visible = bin(e, Ty::Bool, BinOp::Ne, op(hit), zero_u32.clone());
                select(e, Ty::F32, visible, op(value), f32c(f32::NEG_INFINITY))
            });
        });
        return;
    }
    if let Some(cand_array) = walk.layout.cand_array() {
        c.emit(|e| {
            let zero_i32 = Operand::Const(Constant::I32(0));
            s.map(e, |e, coord, value| {
                let raw = e.read_lds(Ty::I32, cand_array, op(coord.col));
                let visible = bin(e, Ty::Bool, BinOp::Ge, op(raw), zero_i32.clone());
                select(e, Ty::F32, visible, op(value), f32c(f32::NEG_INFINITY))
            });
        });
        return;
    }
    let mask_kind = walk.spec.mask;
    let bc = walk.layout.bc;
    let BlockWalk {
        keys,
        row_positions,
        ..
    } = walk;
    let partial = c.emit(|e| {
        let block_end = un(e, BinOp::Add, k0, bc);
        let past_full = bin(e, Ty::Bool, BinOp::Gt, op(block_end), op(keys.full_end));
        let before_full = bin(e, Ty::Bool, BinOp::Lt, op(k0), op(keys.full_start));
        bin(e, Ty::Bool, BinOp::BitOr, op(past_full), op(before_full))
    });
    c.if_then(partial, |c| {
        c.emit(|e| {
            let hide = |e: &mut Emit, coord: Coord, position: Option<Local>, value: Local| {
                let t = uu(e, BinOp::Add, k0, coord.col);
                let mut visible = bin(e, Ty::Bool, BinOp::Lt, op(t), op(keys.live_end));
                if let (Some(position), MaskKind::Causal { window }) = (position, mask_kind) {
                    let seen = bin(e, Ty::Bool, BinOp::Le, op(t), op(position));
                    visible = bin(e, Ty::Bool, BinOp::BitAnd, op(visible), op(seen));
                    if let Some(window) = window {
                        // position - t < window, i.e. t + window > position
                        let reach = un(e, BinOp::Add, t, window);
                        let inside = bin(e, Ty::Bool, BinOp::Gt, op(reach), op(position));
                        visible = bin(e, Ty::Bool, BinOp::BitAnd, op(visible), op(inside));
                    }
                }
                select(e, Ty::F32, visible, op(value), f32c(f32::NEG_INFINITY))
            };
            match row_positions {
                Some(positions) => s.map_rows(e, positions, |e, coord, position, value| {
                    hide(e, coord, Some(position), value)
                }),
                None => s.map(e, |e, coord, value| hide(e, coord, None, value)),
            }
        });
    });
}

/// Stage one `V` chunk (`stage.rows` keys starting at `stage.key_offset`) into [`KV_ARRAY`].
fn emit_stage_value_chunk(c: &mut Cfg, walk: &BlockWalk<'_>, stage: &StageKeys) {
    let AttentionSpec {
        dv, kv, precision, ..
    } = *walk.spec;
    let out_grid = walk.layout.out;
    let (tiles, conversions, addresses) = (walk.tiles, walk.conversions, walk.addresses);
    let v = walk.operands.v;
    stage.run_tile(
        c,
        (v, dv, 0, dv),
        StageDest {
            // A fragment tile stores V transposed, `[channel][key]`.
            order: match tiles.v.major {
                StagedMajor::X => StageOrder::AlongRows,
                StagedMajor::K => StageOrder::AlongColumns,
            },
            axes: LdsAxes::DepthIsRow,
            tile: tiles.v,
            lds_col_offset: 0,
        },
        |e, t| addresses.rows(e, t).0,
        |e, value| {
            out_grid
                .micro
                .stage_operand(e, precision, kv.fragment(), conversions, value)
        },
    );
}

/// Step 3: `V` (or its first `v_chunk` keys) over K's storage. One lane per row folds the published maxima into the
/// row's running maximum; the score lanes weigh their scores `s` against it, stage `P` and publish the rows' sums.
/// Returns the factor each output row is rescaled by.
fn emit_weigh_and_stage_values(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    stage: &StageKeys,
    mut s: Elements,
) -> RowValues {
    let precision = walk.spec.precision;
    let TiledLayout {
        rows: tile_rows,
        lanes,
        out: out_grid,
        ..
    } = walk.layout;
    let (tiles, conversions) = (walk.tiles, walk.conversions);
    let BlockWalk { gs, go, .. } = walk;
    let lane = walk.lane;
    let owners = gs.row_owners();
    emit_stage_value_chunk(c, walk, stage);
    // One lane per row folds the published partial maxima into the row's running maximum and publishes the
    // new maximum and the factor the row's state is rescaled by, so that the `rows x owners` partials are
    // read once per row and not once per element a lane holds.
    count(c, op(lane), tile_rows, lanes, |c, r| {
        c.emit(|e| {
            let (old, new) = running_max(e, r, owners);
            let alpha = rescale(e, old, new);
            e.write_lds(NEW_M_ARRAY, op(r), op(new));
            e.write_lds(ALPHA_ARRAY, op(r), op(alpha));
        });
    });
    c.barrier();
    c.emit(|e| {
        let maxima = gs.row_values(e, |e, row| {
            let m = e.read_lds(Ty::F32, NEW_M_ARRAY, op(row));
            safe_max(e, m)
        });
        s.map_rows(e, &maxima, |e, _, m_safe, value| {
            fast_weight(e, value, m_safe)
        });
        s.row_reduce(e, BinOp::Add).publish(e, gs, RED_ARRAY);
        stage_p_elements(e, s, tiles.p, out_grid.micro, precision, conversions);
        go.row_values(e, |e, row| e.read_lds(Ty::F32, ALPHA_ARRAY, op(row)))
    })
}

/// The output lanes rescale their rows by `alphas`, and the barrier that follows publishes `P` and `V`. An opaque
/// accumulator has no element access to rescale in place: it is spilled, the spilled elements are scaled, and it
/// is reloaded; `P` and `V` are then visible after the first barrier, the scaled elements after the second.
fn emit_rescale_output(c: &mut Cfg, walk: &BlockWalk<'_>, alphas: &RowValues, acc_o: &mut Acc) {
    let (out_grid, go, scratch) = (walk.layout.out, &walk.go, walk.scratch);
    if out_grid.micro.needs_spill() {
        c.emit(|e| out_grid.micro.spill(e, go, acc_o, scratch));
        c.barrier();
        c.emit(|e| out_grid.micro.scale_spilled(e, go, alphas, scratch));
        c.barrier();
        c.emit(|e| out_grid.micro.reload(e, go, acc_o, scratch));
    } else {
        c.emit(|e| out_grid.micro.scale_rows(e, acc_o, alphas));
        c.barrier();
    }
}

/// Step 4: `O += P V` (over `v_chunk`-key passes when `v_chunk < bc`), and one lane per row moves the row's
/// running state on.
fn emit_accumulate_output(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block_keys: BlockKeys,
    acc_o: &mut Acc,
) {
    let TiledLayout {
        rows: tile_rows,
        bc,
        lanes,
        out: out_grid,
        v_chunk,
        ..
    } = walk.layout;
    let (tiles, go, lane) = (walk.tiles, &walk.go, walk.lane);
    let owners = walk.gs.row_owners();
    product(c, out_grid.micro, go, acc_o, (tiles.p, tiles.v), v_chunk);
    for j0 in (v_chunk..bc).step_by(v_chunk) {
        c.barrier();
        let next_stage = StageKeys {
            keys: block_keys,
            key_offset: j0,
            rows: v_chunk,
            lane,
            lanes,
            kv: walk.spec.kv,
        };
        emit_stage_value_chunk(c, walk, &next_stage);
        c.barrier();
        product_offset(
            c,
            out_grid.micro,
            go,
            acc_o,
            (tiles.p, tiles.v),
            j0,
            v_chunk,
        );
    }
    count(c, op(lane), tile_rows, lanes, |c, r| {
        c.emit(|e| {
            let new = e.read_lds(Ty::F32, NEW_M_ARRAY, op(r));
            let alpha = e.read_lds(Ty::F32, ALPHA_ARRAY, op(r));
            let l_old = e.read_lds(Ty::F32, L_ARRAY, op(r));
            let decayed = bin(e, Ty::F32, BinOp::Mul, op(l_old), op(alpha));
            let base = un(e, BinOp::Mul, r, owners);
            let sum = (0..owners).fold(decayed, |sum, o| {
                let at = un(e, BinOp::Add, base, o);
                let part = e.read_lds(Ty::F32, RED_ARRAY, op(at));
                bin(e, Ty::F32, BinOp::Add, op(sum), op(part))
            });
            e.write_lds(L_ARRAY, op(r), op(sum));
            e.write_lds(M_ARRAY, op(r), op(new));
        });
    });
    c.barrier();
}

/// `O / l`, stored for the real rows (skipping rows padded past `lq` or past `logical_rows`).
fn emit_output(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    warp_softmax: Option<&WarpSoftmaxState>,
    acc_o: Acc,
    out: Local,
) {
    let AttentionSpec { lq, dv, .. } = *walk.spec;
    let logical_rows = walk.layout.logical_rows;
    let (out_grid, go, scratch, tile) = (walk.layout.out, &walk.go, walk.scratch, walk.tile);
    if out_grid.micro.needs_spill() {
        c.emit(|e| out_grid.micro.spill(e, go, &acc_o, scratch));
        c.barrier();
    }
    let selected = walk.layout.selected;
    let o = c.emit(|e| {
        let inv_sums = match warp_softmax {
            Some(state) => state.inv_sums(e, go, selected),
            None => go.row_values(e, |e, row| {
                let l = e.read_lds(Ty::F32, L_ARRAY, op(row));
                row_inv_sum(e, l, selected)
            }),
        };
        let mut o = out_grid.micro.elements(e, go, acc_o, scratch);
        o.map_rows(e, &inv_sums, |e, _, inv_l, value| {
            bin(e, Ty::F32, BinOp::Mul, op(value), op(inv_l))
        });
        o
    });
    o.for_each(|coord, value| {
        let (i, real) = c.emit(|e| {
            let i = tile.query(e, coord.row);
            let mut real = bin(e, Ty::Bool, BinOp::Lt, op(i), cu(lq));
            if tile.padded_heads {
                let in_heads = bin(e, Ty::Bool, BinOp::Lt, op(coord.row), cu(logical_rows));
                real = bin(e, Ty::Bool, BinOp::BitAnd, op(real), op(in_heads));
            }
            (i, real)
        });
        c.if_then(real, |c| {
            c.emit(|e| {
                let within = un(e, BinOp::Div, coord.row, tile.br);
                let h = uu(e, BinOp::Add, tile.first_head, within);
                let row = tile.flat(e, h, i);
                let base = un(e, BinOp::Mul, row, dv);
                let at = uu(e, BinOp::Add, base, coord.col);
                e.assign(elem(out, at), Rvalue::Use(op(value)));
            });
        });
    });
}

/// How a staged block names its keys.
#[derive(Clone, Copy)]
enum BlockKeys {
    /// Contiguous keys `k0 + j` below `end` (`k0` is always a safe fallback address inside the block).
    Dense { k0: Local, end: Local },
    /// Candidate indices resolved into `cand_array` (`>= 0` is the key row; `< 0` is masked and reads key 0,
    /// discarded to zero).
    Selected { cand_array: u8 },
}

/// The cooperative staging of `rows` keys of one key block (starting at `key_offset` within the block): every
/// lane loads a strided share of `width` channels starting at `col_offset` of a `row_stride`-wide operand row,
/// adjacent lanes on adjacent channels of a key.
#[derive(Clone, Copy)]
struct StageKeys {
    keys: BlockKeys,
    key_offset: usize,
    rows: usize,
    lane: Local,
    lanes: usize,
    kv: KvLane,
}

impl StageKeys {
    /// Stage `width` channels (at `col_offset` in a `row_stride`-wide row) of `self.rows` keys from `part`, whose
    /// row of key `t` is `row_of(t)`, into `tile` (at channel offset `lds_col_offset`). Uses widest aligned
    /// [`Rvalue::VectorLoad`] along the contiguous channel axis and packs pairs into `Ty::U32` words when
    /// `tile.packed_u32` holds.
    fn run_tile(
        self,
        c: &mut Cfg,
        (part, width, col_offset, row_stride): (Local, usize, usize, usize),
        dest: StageDest,
        row_of: impl Fn(&mut Emit, Local) -> Local,
        stage_val: impl Fn(&mut Emit, Local) -> Local,
    ) {
        stage_strided_tile(
            c,
            (self.lane, self.lanes),
            StageWindow {
                rows: self.rows,
                width,
                col_offset,
                row_stride,
                elem_bytes: self.kv.bytes(),
            },
            dest,
            |e, j, d0, vec_lanes| {
                let j_block = if self.key_offset == 0 {
                    j
                } else {
                    un(e, BinOp::Add, j, self.key_offset)
                };
                let (real, safe) = match self.keys {
                    BlockKeys::Dense { k0, end } => {
                        let t = uu(e, BinOp::Add, k0, j_block);
                        let real = bin(e, Ty::Bool, BinOp::Lt, op(t), op(end));
                        let safe = select(e, Ty::Usize, real, op(t), op(k0));
                        (real, safe)
                    }
                    BlockKeys::Selected { cand_array } => {
                        let raw = e.read_lds(Ty::I32, cand_array, op(j_block));
                        let zero_i32 = Operand::Const(Constant::I32(0));
                        let real = bin(e, Ty::Bool, BinOp::Ge, op(raw), zero_i32.clone());
                        let clamped = bin(e, Ty::I32, BinOp::Max, op(raw), zero_i32);
                        let safe = e.let_(
                            Ty::Usize,
                            Rvalue::Cast {
                                to: Ty::Usize,
                                operand: op(clamped),
                            },
                        );
                        (real, safe)
                    }
                };
                let row = row_of(e, safe);
                let base = un(e, BinOp::Mul, row, row_stride);
                let col = if col_offset == 0 {
                    d0
                } else {
                    un(e, BinOp::Add, d0, col_offset)
                };
                let at = uu(e, BinOp::Add, base, col);
                self.kv
                    .read_vec(e, part, at, vec_lanes)
                    .into_iter()
                    .map(|loaded| select(e, Ty::F32, real, op(loaded), f32c(0.0)))
                    .collect()
            },
            stage_val,
        );
    }
}

/// The most bytes one lane holds in flight in [`stage_strided_tile`]: 8 f32 or 16 two-byte elements. Measured on the bank's
/// `prefill-attention-8192` fragment cell (ROCm, gfx1151, POOT-1440): 16 two-byte loads in flight are 10% faster than
/// 4, where 16 f32 loads are 12% slower than 4.
const STAGE_BYTES: usize = 32;

/// Which of a staged tile's axes is contiguous in workgroup memory, and so which way one lane's batch of elements
/// runs (adjacent lanes stay on adjacent columns either way, so the global loads coalesce).
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageOrder {
    /// The columns are contiguous where they are stored: a lane's batch strides the rows, adjacent lanes store
    /// adjacent words.
    AlongColumns,
    /// The rows are contiguous where they are stored (a tile staged transposed, like a fragment's `V`
    /// `[channel][key]`): a lane's batch is a run of consecutive rows of its column, so its stores are adjacent
    /// and aligned and can merge into one wide store per 16 bytes, instead of one 2-byte store per element at a
    /// lane stride that lands lanes on a repeating subset of the LDS banks.
    AlongRows,
}

/// Where a lane's elements of a `rows x width` tile sit when `lanes` lanes stage it, lane `l` taking flat elements
/// `l, l + lanes, ..` (adjacent lanes on adjacent columns, so the loads coalesce). Its `u`-th element is a
/// lane-dependent base plus a compile-time offset, so the addresses of a batch share one or two registers.
#[derive(Clone, Copy)]
enum Strided {
    /// `lanes` is a multiple of `width` and the order is [`StageOrder::AlongRows`]: the lane keeps column `col`;
    /// its rows are `start + n * groups + u` for its batch `n` (a multiple of the batch) and `u` below the batch,
    /// `start` its row group (of `groups = lanes / width`) times the batch.
    Runs {
        start: Local,
        col: Local,
        groups: usize,
    },
    /// `width` is a multiple of `lanes` and the order is [`StageOrder::AlongRows`]: each lane visits
    /// `width / lanes` columns (`lane + col_pass * lanes`), staging a contiguous run of `batch` rows per trip
    /// along each column so global loads stay coalesced across `lanes` and LDS stores stay packed along rows.
    ColRuns {
        lane: Local,
        row_batches: usize,
        batch: usize,
    },
    /// `lanes` is a multiple of `width`: the lane keeps column `col` and steps `rows_per_trip` rows.
    Column {
        row: Local,
        col: Local,
        rows_per_trip: usize,
    },
    /// `width` is a multiple of `lanes`: element `u` is row `u / per_row`, column `col + lanes * (u % per_row)`.
    Row { col: Local, per_row: usize },
    /// Neither divides the other: the flat index is split per element.
    Flat { lane: Local },
}

impl Strided {
    fn new(
        e: &mut Emit,
        (lane, lanes): (Local, usize),
        (rows, width): (usize, usize),
        (order, batch): (StageOrder, usize),
    ) -> Self {
        if order == StageOrder::AlongRows && lanes.is_multiple_of(width) {
            let group = un(e, BinOp::Div, lane, width);
            Self::Runs {
                start: un(e, BinOp::Mul, group, batch),
                col: un(e, BinOp::Rem, lane, width),
                groups: lanes / width,
            }
        } else if order == StageOrder::AlongRows && width.is_multiple_of(lanes) {
            Self::ColRuns {
                lane,
                row_batches: rows / batch,
                batch,
            }
        } else if lanes.is_multiple_of(width) {
            Self::Column {
                row: un(e, BinOp::Div, lane, width),
                col: un(e, BinOp::Rem, lane, width),
                rows_per_trip: lanes / width,
            }
        } else if width.is_multiple_of(lanes) {
            Self::Row {
                col: lane,
                per_row: width / lanes,
            }
        } else {
            Self::Flat { lane }
        }
    }

    /// The `(row, column)` of the lane's element `first + u`, `first` a run-time multiple of the batch (`None`
    /// for 0).
    fn at(
        self,
        e: &mut Emit,
        (lanes, width): (usize, usize),
        first: Option<Local>,
        u: usize,
    ) -> (Local, Local) {
        // The element's trip `n = first + u`, scaled by `step`, added to `base`.
        let advance = |e: &mut Emit, base: Local, step: usize| match first {
            None => un(e, BinOp::Add, base, u * step),
            Some(first) => {
                let trip = un(e, BinOp::Add, first, u);
                let by = un(e, BinOp::Mul, trip, step);
                uu(e, BinOp::Add, base, by)
            }
        };
        match self {
            Self::Runs { start, col, groups } => {
                // The batch's first row, then the element's compile-time offset in the run.
                let first_row = match first {
                    None => start,
                    Some(first) => {
                        let by = un(e, BinOp::Mul, first, groups);
                        uu(e, BinOp::Add, by, start)
                    }
                };
                (un(e, BinOp::Add, first_row, u), col)
            }
            Self::ColRuns {
                lane,
                row_batches,
                batch,
            } => match first {
                None => (e.let_(Ty::Usize, Rvalue::Use(cu(u))), lane),
                Some(first) => {
                    let batch_idx = un(e, BinOp::Div, first, batch);
                    let col_pass = un(e, BinOp::Div, batch_idx, row_batches);
                    let row_batch = un(e, BinOp::Rem, batch_idx, row_batches);
                    let r0 = un(e, BinOp::Mul, row_batch, batch);
                    let row = un(e, BinOp::Add, r0, u);
                    let col_off = un(e, BinOp::Mul, col_pass, lanes);
                    (row, uu(e, BinOp::Add, lane, col_off))
                }
            },
            Self::Column {
                row,
                col,
                rows_per_trip,
            } => (advance(e, row, rows_per_trip), col),
            Self::Row { col, per_row } => {
                let n = match first {
                    None => e.let_(Ty::Usize, Rvalue::Use(cu(u))),
                    Some(first) => un(e, BinOp::Add, first, u),
                };
                let row = un(e, BinOp::Div, n, per_row);
                let within = un(e, BinOp::Rem, n, per_row);
                let shift = un(e, BinOp::Mul, within, lanes);
                (row, uu(e, BinOp::Add, col, shift))
            }
            Self::Flat { lane } => {
                let idx = advance(e, lane, lanes);
                (un(e, BinOp::Div, idx, width), un(e, BinOp::Rem, idx, width))
            }
        }
    }
}

/// Stage a `rows x width` tile cooperatively over `lanes` lanes into `tile` using aligned vector loads of
/// `vec_lanes` contiguous columns per slot (`vec_lanes` in `{4, 2, 1}`), and packing pairs of 16-bit fragment
/// elements into `Ty::U32` LDS words when `tile.packed_u32` holds.
///
/// For `StageOrder::AlongColumns`, LDS is contiguous along columns (`Q`, `K`, shared `K`, and scalar `V`):
/// `tile.major == X` puts `(row, col)` at `row * stride + (lds_col_offset + col)`, while `tile.major == K`
/// puts scalar `Q`/`K` at `col * stride + row` and scalar `V` (`rows` keys x `width` channels, `k = row, x = col`)
/// at `row * stride + col` (handled by `LdsAxes::DepthIsRow`).
/// For `StageOrder::AlongRows` (fragment `V`, `[channel][key]`), each lane stages `batch` consecutive keys per
/// column-group (`batch` even when `tile.packed_u32`), packing consecutive key pairs into `Ty::U32` words.
/// Which logical staging axis (`row` vs `col`) corresponds to the product's reduction depth `k` in `staged_word`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LdsAxes {
    /// Columns are the contraction depth (`Q`, `K`, shared `K`: `k = col`, `x = row`).
    DepthIsCol,
    /// Rows are the contraction depth (`V`: `k = row`, `x = col`).
    DepthIsRow,
}

/// Source slice geometry for [`stage_strided_tile`].
#[derive(Clone, Copy)]
struct StageWindow {
    rows: usize,
    width: usize,
    col_offset: usize,
    row_stride: usize,
    elem_bytes: usize,
}

/// Destination LDS tile layout for [`stage_strided_tile`].
#[derive(Clone, Copy)]
struct StageDest {
    order: StageOrder,
    axes: LdsAxes,
    tile: Staged,
    lds_col_offset: usize,
}

fn stage_strided_tile(
    c: &mut Cfg,
    (lane, lanes): (Local, usize),
    window: StageWindow,
    dest: StageDest,
    load_vec: impl Fn(&mut Emit, Local, Local, usize) -> Vec<Local>,
    stage_val: impl Fn(&mut Emit, Local) -> Local,
) {
    let StageWindow {
        rows,
        width,
        col_offset,
        row_stride,
        elem_bytes,
    } = window;
    let StageDest {
        order,
        axes,
        tile,
        lds_col_offset,
    } = dest;
    // Transposed V staging (`AlongRows`) keeps `vec_lanes = 1` so adjacent lanes still coalesce across
    // channels in global memory while each lane stages a contiguous run of keys along one LDS row (merging
    // into 16-byte `ds_store_b128` stores on AMDGCN and packed `u32` stores everywhere).
    let vec_lanes = if order == StageOrder::AlongRows {
        1
    } else {
        vec_lanes_for(rows, width, col_offset, row_stride, lanes, elem_bytes)
    };
    let width_groups = width / vec_lanes;
    let per_lane = rows * width_groups / lanes;
    let group_bytes = vec_lanes * elem_bytes;
    let max_batch = (STAGE_BYTES / group_bytes).max(1).min(per_lane);
    let col_runs = order == StageOrder::AlongRows
        && !lanes.is_multiple_of(width_groups)
        && width_groups.is_multiple_of(lanes);
    let need_even_batch = order == StageOrder::AlongRows && tile.packed_u32;
    let batch = if col_runs {
        let cap = max_batch.min(rows);
        if need_even_batch {
            (2..=cap.max(2))
                .rev()
                .find(|b| b.is_multiple_of(2) && rows.is_multiple_of(*b))
                .expect("packed AlongRows ColRuns staging requires even rows")
        } else {
            (1..=cap)
                .rev()
                .find(|b| rows.is_multiple_of(*b))
                .expect("1 divides every count")
        }
    } else if need_even_batch {
        (2..=max_batch.max(2))
            .rev()
            .find(|b| b.is_multiple_of(2) && per_lane.is_multiple_of(*b))
            .expect("packed AlongRows staging requires an even per_lane")
    } else {
        (1..=max_batch)
            .rev()
            .find(|b| per_lane.is_multiple_of(*b))
            .expect("1 divides every count")
    };
    let strided = c.emit(|e| Strided::new(e, (lane, lanes), (rows, width_groups), (order, batch)));
    let emit_batch = |e: &mut Emit, first: Option<Local>| {
        let places: Vec<(Local, Local)> = (0..batch)
            .map(|u| strided.at(e, (lanes, width_groups), first, u))
            .collect();
        let d0s: Vec<Local> = places
            .iter()
            .map(|&(_, g)| {
                if vec_lanes == 1 {
                    g
                } else {
                    un(e, BinOp::Mul, g, vec_lanes)
                }
            })
            .collect();
        let loaded: Vec<Vec<Local>> = places
            .iter()
            .zip(&d0s)
            .map(|(&(r, _), &d0)| load_vec(e, r, d0, vec_lanes))
            .collect();
        if tile.packed_u32 {
            debug_assert_eq!(tile.major, StagedMajor::X);
            debug_assert_eq!(tile.stride % 2, 0);
            let word_stride = tile.stride / 2;
            match order {
                StageOrder::AlongColumns => {
                    debug_assert_eq!(vec_lanes % 2, 0);
                    debug_assert_eq!(lds_col_offset % 2, 0);
                    for ((&(r, g), vals), _) in places.iter().zip(&loaded).zip(&d0s) {
                        let staged: Vec<Local> = vals.iter().map(|&v| stage_val(e, v)).collect();
                        let row_base = un(e, BinOp::Mul, r, word_stride);
                        let col_word = if vec_lanes == 2 {
                            g
                        } else {
                            un(e, BinOp::Mul, g, vec_lanes / 2)
                        };
                        let col_word = if lds_col_offset == 0 {
                            col_word
                        } else {
                            un(e, BinOp::Add, col_word, lds_col_offset / 2)
                        };
                        let base_slot = uu(e, BinOp::Add, row_base, col_word);
                        for (p, &[low, high]) in staged.as_chunks::<2>().0.iter().enumerate() {
                            let word = e.let_(
                                Ty::U32,
                                Rvalue::PackHalves {
                                    low: op(low),
                                    high: op(high),
                                },
                            );
                            let slot = if p == 0 {
                                base_slot
                            } else {
                                un(e, BinOp::Add, base_slot, p)
                            };
                            e.write_lds(tile.array, op(slot), op(word));
                        }
                    }
                }
                StageOrder::AlongRows => {
                    // `places` are consecutive keys `[r0, r0 + 1, ...]` at the same column group `d0`.
                    let r0 = places[0].0;
                    let d0 = d0s[0];
                    let j_word0 = un(e, BinOp::Div, r0, 2);
                    for c in 0..vec_lanes {
                        let chan = if c == 0 { d0 } else { un(e, BinOp::Add, d0, c) };
                        let chan_base = un(e, BinOp::Mul, chan, word_stride);
                        let base_slot = uu(e, BinOp::Add, chan_base, j_word0);
                        for p in 0..(batch / 2) {
                            let low = stage_val(e, loaded[2 * p][c]);
                            let high = stage_val(e, loaded[2 * p + 1][c]);
                            let word = e.let_(
                                Ty::U32,
                                Rvalue::PackHalves {
                                    low: op(low),
                                    high: op(high),
                                },
                            );
                            let slot = if p == 0 {
                                base_slot
                            } else {
                                un(e, BinOp::Add, base_slot, p)
                            };
                            e.write_lds(tile.array, op(slot), op(word));
                        }
                    }
                }
            }
            return;
        }
        for ((&(r, _), &d0), vals) in places.iter().zip(&d0s).zip(&loaded) {
            for (c, &v) in vals.iter().enumerate() {
                let d_local = if c == 0 { d0 } else { un(e, BinOp::Add, d0, c) };
                let col = if lds_col_offset == 0 {
                    d_local
                } else {
                    un(e, BinOp::Add, d_local, lds_col_offset)
                };
                let slot = match axes {
                    LdsAxes::DepthIsRow => staged_word(e, tile, r, col),
                    LdsAxes::DepthIsCol => staged_word(e, tile, col, r),
                };
                let staged = stage_val(e, v);
                e.write_lds(tile.array, op(slot), op(staged));
            }
        }
    };
    if per_lane == batch {
        c.emit(|e| emit_batch(e, None));
        return;
    }
    count(c, cu(0), per_lane, batch, |c, n0| {
        c.emit(|e| emit_batch(e, Some(n0)));
    });
}

/// The keys the workgroup over `tile` walks (see [`KeyRange`]). A causal block reads its rows' positions at
/// workgroup-uniform indices, so the bounds are uniform and the barriers in the walk stay on one path.
fn key_range(
    c: &mut Cfg,
    (tile, mask, len): (TileRows, Local, Option<Local>),
    (mask_kind, lk, bc): (MaskKind, usize, usize),
) -> KeyRange {
    let live_end = match len {
        None => c.usize_const(lk),
        Some(len) => c.emit(|e| {
            let at_least_zero = non_negative_index(e, len, tile.b);
            un(e, BinOp::Min, at_least_zero, lk)
        }),
    };
    let MaskKind::Causal { window } = mask_kind else {
        let zero = c.usize_const(0);
        return KeyRange {
            first: zero,
            end: live_end,
            full_start: zero,
            full_end: live_end,
            live_end,
        };
    };
    // Every causal query position comes from `non_negative_index` (an `I32` clamped to `>= 0`), so
    // `position <= i32::MAX`. Seeding `lowest` with `i32::MAX` keeps the constant inside `IndexBound::U32_LIMIT`
    // under 32-bit index narrowing (`IndexWidth::U32`) and 32-bit targets while staying >= every position.
    let lowest = c.var(Ty::Usize, Rvalue::Use(cu(i32::MAX as usize)));
    let highest = c.var(Ty::Usize, Rvalue::Use(cu(0)));
    count(c, cu(0), tile.br, 1, |c, u| {
        let (i, real) = c.emit(|e| {
            let i = uu(e, BinOp::Add, tile.first_row, u);
            (i, bin(e, Ty::Bool, BinOp::Lt, op(i), cu(tile.lq)))
        });
        c.if_then(real, |c| {
            c.emit(|e| {
                let at = tile.position_index(e, i);
                let position = non_negative_index(e, mask, at);
                let low = uu(e, BinOp::Min, lowest, position);
                e.assign(Place::local(lowest), Rvalue::Use(op(low)));
                let high = uu(e, BinOp::Max, highest, position);
                e.assign(Place::local(highest), Rvalue::Use(op(high)));
            });
        });
    });
    c.emit(|e| {
        let past_highest = un(e, BinOp::Add, highest, 1);
        let past_lowest = un(e, BinOp::Add, lowest, 1);
        // The first key a row at `position` sees: `position + 1 - window`, or 0.
        let window_start = |e: &mut Emit, past: Local| match window {
            None => e.let_(Ty::Usize, Rvalue::Use(cu(0))),
            Some(window) => {
                let lifted = un(e, BinOp::Max, past, window);
                un(e, BinOp::Sub, lifted, window)
            }
        };
        let earliest = window_start(e, past_lowest);
        let first_block = un(e, BinOp::Div, earliest, bc);
        KeyRange {
            first: un(e, BinOp::Mul, first_block, bc),
            end: uu(e, BinOp::Min, past_highest, live_end),
            full_start: window_start(e, past_highest),
            full_end: uu(e, BinOp::Min, past_lowest, live_end),
            live_end,
        }
    })
}
