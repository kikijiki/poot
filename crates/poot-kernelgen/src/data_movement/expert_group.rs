use poot_kernel_ir::WorkgroupLocalDecl;

use super::builder::Cfg;
use super::{
    Alloc, BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty, copy, elem, guard, ld, local, slice_dtype,
};
use crate::emit::{c32, cu};

/// The lanes of each workgroup that groups the rows.
const LANES: usize = 256;

/// Rows covered by one workgroup tile in the multi-workgroup parallel grouping plan.
pub const EXPERT_GROUP_TILE_ROWS: usize = 256;

/// Row-count threshold at and above which `OpKind::ExpertGroup` lowers to the 3-dispatch
/// multi-workgroup parallel grouping plan; smaller counts keep the single-workgroup kernel.
pub const EXPERT_GROUP_PARALLEL_MIN_ROWS: usize = 512;

/// The block-aligned grouping of `ids [M]` (the MoE rows' expert ids, POOT-1451) into `out`, the
/// [`poot_graph_ir::ExpertGrouping`] layout of `M` rows, `experts` experts and tiles of `block` positions: the padded
/// order (bucket by bucket, each bucket's rows in row order and its run padded with the sentinel `M` to whole
/// tiles, every position past the last run the sentinel), then each tile's bucket (`experts` for the bucket of ids
/// outside `0..experts` and for the empty tiles past the last run). `out`'s length fixes `T = len / (block + 1)`
/// tiles and `P = T * block` positions.
///
/// One workgroup of [`LANES`] lanes, the buckets (`experts + 1`) strided over them: each lane counts its buckets'
/// rows (a scan of the ids per bucket) into workgroup memory; lane 0 turns the counts into each bucket's first
/// position (the padded sizes' prefix sum, and the padded total after the last); each lane then places its buckets'
/// rows in row order (a second scan per bucket, the llama.cpp `mm_ids_helper` scheme), pads their runs and writes
/// their tiles; finally the lanes fill the positions and tiles past the padded total. No atomics: every write has
/// one owner, so the grouping is the same on every device and every run.
pub(crate) fn expert_group(name: &str, experts: usize, block: usize) -> Body {
    // _1 ids [M] (i32), _2 out [P + T] (i32)
    let mut al = Alloc::new(vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(Ty::I32, true), true),
    ]);
    let (ids, out) = (local(1), local(2));
    let buckets = experts + 1;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let set = |l: Local, rvalue: Rvalue| Statement::Assign(Place::local(l), rvalue);
    let bin = |op, a: Local, b: Operand| Rvalue::BinaryOp(op, copy(Place::local(a)), b);
    let use_ = |l: Local| Operand::Copy(Place::local(l));
    let cast = |to: Ty, l: Local| Rvalue::Cast {
        to,
        operand: copy(Place::local(l)),
    };
    let goto = |target: u32| Terminator::Goto {
        target: BlockId { index: target },
    };
    let barrier = |target: u32| Terminator::Barrier {
        target: BlockId { index: target },
    };
    const COUNTS: u8 = 0;
    const STARTS: u8 = 1;

    let lane = al.add(Ty::Usize, false);
    let rows = al.add(Ty::Usize, false);
    let words = al.add(Ty::Usize, false);
    let tiles = al.add(Ty::Usize, false);
    let positions = al.add(Ty::Usize, false);
    let sentinel = al.add(Ty::I32, false);
    let b = al.add(Ty::Usize, true); // the bucket under the lane
    let b_i = al.add(Ty::I32, true);
    let j = al.add(Ty::Usize, true); // the row under a scan
    let count = al.add(Ty::Usize, true);
    let acc = al.add(Ty::Usize, true);
    let pos = al.add(Ty::Usize, true);
    let end = al.add(Ty::Usize, true);
    let t = al.add(Ty::Usize, true);
    let t_end = al.add(Ty::Usize, true);
    let total = al.add(Ty::Usize, true);
    let more = al.add(Ty::Bool, false);
    let own = al.add(Ty::Bool, false);
    let word = al.add(Ty::U32, false);
    let at = al.add(Ty::Usize, false);
    let value = al.add(Ty::I32, false);

    // The bucket of row `j` as an I32: its id when in `0..experts`, else `experts`.
    let key_of = |al: &mut Alloc, statements: &mut Vec<Statement>| -> Local {
        let id = al.add(Ty::I32, false);
        let negative = al.add(Ty::Bool, false);
        let over = al.add(Ty::Bool, false);
        let bad = al.add(Ty::Bool, false);
        let bad_i = al.add(Ty::I32, false);
        let gap = al.add(Ty::I32, false);
        let shift = al.add(Ty::I32, false);
        let key = al.add(Ty::I32, false);
        let ci = |x: usize| Operand::Const(Constant::I32(x as i32));
        statements.extend([
            set(id, Rvalue::Use(copy(elem(ids, j)))),
            set(negative, bin(BinOp::Lt, id, ci(0))),
            set(over, bin(BinOp::Ge, id, ci(experts))),
            set(bad, bin(BinOp::BitOr, negative, use_(over))),
            set(bad_i, cast(Ty::I32, bad)),
            set(gap, Rvalue::BinaryOp(BinOp::Sub, ci(experts), use_(id))),
            set(shift, bin(BinOp::Mul, bad_i, use_(gap))),
            set(key, bin(BinOp::Add, id, use_(shift))),
        ]);
        key
    };
    // `count` rounded up to whole tiles, into `into`.
    let padded = |al: &mut Alloc, into: Local, count: Local| -> Vec<Statement> {
        let up = al.add(Ty::Usize, false);
        let whole = al.add(Ty::Usize, false);
        vec![
            set(up, bin(BinOp::Add, count, cu(block - 1))),
            set(whole, bin(BinOp::Div, up, cu(block))),
            set(into, bin(BinOp::Mul, whole, cu(block))),
        ]
    };
    let lds_read = |into: Local, array: u8, idx: Local| -> Vec<Statement> {
        vec![
            set(
                word,
                Rvalue::WorkgroupLocalRead {
                    idx: use_(idx),
                    array,
                },
            ),
            set(into, cast(Ty::Usize, word)),
        ]
    };
    let lds_write = |array: u8, idx: Operand, from: Local| -> Vec<Statement> {
        vec![
            set(word, cast(Ty::U32, from)),
            Statement::WorkgroupLocalWrite {
                idx,
                value: use_(word),
                array,
            },
        ]
    };
    let store = |index: Local, from: Local| -> Vec<Statement> {
        vec![
            set(value, cast(Ty::I32, from)),
            Statement::Assign(elem(out, index), Rvalue::Use(use_(value))),
        ]
    };

    let mut blocks = Vec::new();
    let mut push = |statements: Vec<Statement>, terminator: Terminator| {
        blocks.push(BasicBlock {
            statements,
            terminator,
        });
    };
    // 0: the lane.
    push(
        vec![],
        Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 1 },
        },
    );
    // 1: the extents; the lane's first bucket.
    push(
        vec![
            set(rows, Rvalue::Len(Place::local(ids))),
            set(words, Rvalue::Len(Place::local(out))),
            set(tiles, bin(BinOp::Div, words, cu(block + 1))),
            set(positions, bin(BinOp::Mul, tiles, cu(block))),
            set(sentinel, cast(Ty::I32, rows)),
            set(b, Rvalue::Use(use_(lane))),
        ],
        goto(2),
    );
    // 2-6: count each of the lane's buckets.
    push(
        vec![set(more, bin(BinOp::Lt, b, cu(buckets)))],
        guard(more, 7, 3),
    );
    push(
        vec![
            set(count, Rvalue::Use(cu(0))),
            set(j, Rvalue::Use(cu(0))),
            set(b_i, cast(Ty::I32, b)),
        ],
        goto(4),
    );
    push(
        vec![set(more, bin(BinOp::Lt, j, use_(rows)))],
        guard(more, 6, 5),
    );
    let mut probe = Vec::new();
    let key = key_of(&mut al, &mut probe);
    let own_u = al.add(Ty::Usize, false);
    probe.extend([
        set(own, bin(BinOp::Eq, key, use_(b_i))),
        set(own_u, cast(Ty::Usize, own)),
        set(count, bin(BinOp::Add, count, use_(own_u))),
        set(j, bin(BinOp::Add, j, cu(1))),
    ]);
    push(probe, goto(4));
    let mut stored = lds_write(COUNTS, use_(b), count);
    stored.push(set(b, bin(BinOp::Add, b, cu(LANES))));
    push(stored, goto(2));
    // 7: every count is written.
    push(vec![], barrier(8));
    // 8-12: lane 0 turns the counts into each bucket's first position and the padded total.
    push(
        vec![set(own, bin(BinOp::Eq, lane, cu(0)))],
        guard(own, 13, 9),
    );
    push(
        vec![set(acc, Rvalue::Use(cu(0))), set(b, Rvalue::Use(cu(0)))],
        goto(10),
    );
    push(
        vec![set(more, bin(BinOp::Lt, b, cu(buckets)))],
        guard(more, 12, 11),
    );
    let mut prefix = lds_write(STARTS, use_(b), acc);
    prefix.extend(lds_read(count, COUNTS, b));
    prefix.extend(padded(&mut al, end, count));
    prefix.extend([
        set(acc, bin(BinOp::Add, acc, use_(end))),
        set(b, bin(BinOp::Add, b, cu(1))),
    ]);
    push(prefix, goto(10));
    push(lds_write(STARTS, cu(buckets), acc), goto(13));
    // 13: every first position is written.
    push(vec![], barrier(14));
    // 14-26: place each of the lane's buckets: its rows in row order, its padding, its tiles.
    push(vec![set(b, Rvalue::Use(use_(lane)))], goto(15));
    push(
        vec![set(more, bin(BinOp::Lt, b, cu(buckets)))],
        guard(more, 27, 16),
    );
    let mut start = lds_read(pos, STARTS, b);
    start.extend(lds_read(count, COUNTS, b));
    start.extend(padded(&mut al, end, count));
    start.extend([
        set(end, bin(BinOp::Add, end, use_(pos))),
        set(t, bin(BinOp::Div, pos, cu(block))),
        set(j, Rvalue::Use(cu(0))),
        set(b_i, cast(Ty::I32, b)),
    ]);
    push(start, goto(17));
    push(
        vec![set(more, bin(BinOp::Lt, j, use_(rows)))],
        guard(more, 21, 18),
    );
    let mut probe = Vec::new();
    let key = key_of(&mut al, &mut probe);
    probe.push(set(own, bin(BinOp::Eq, key, use_(b_i))));
    push(probe, guard(own, 20, 19));
    let mut place = store(pos, j);
    place.push(set(pos, bin(BinOp::Add, pos, cu(1))));
    push(place, goto(20));
    push(vec![set(j, bin(BinOp::Add, j, cu(1)))], goto(17));
    push(
        vec![set(more, bin(BinOp::Lt, pos, use_(end)))],
        guard(more, 23, 22),
    );
    push(
        vec![
            Statement::Assign(elem(out, pos), Rvalue::Use(use_(sentinel))),
            set(pos, bin(BinOp::Add, pos, cu(1))),
        ],
        goto(21),
    );
    push(vec![set(t_end, bin(BinOp::Div, end, cu(block)))], goto(24));
    push(
        vec![set(more, bin(BinOp::Lt, t, use_(t_end)))],
        guard(more, 26, 25),
    );
    let mut tile = vec![set(at, bin(BinOp::Add, positions, use_(t)))];
    tile.extend(store(at, b));
    tile.push(set(t, bin(BinOp::Add, t, cu(1))));
    push(tile, goto(24));
    push(vec![set(b, bin(BinOp::Add, b, cu(LANES)))], goto(15));
    // 27-32: the positions and tiles past the padded total, strided over the lanes.
    push(
        vec![
            set(
                word,
                Rvalue::WorkgroupLocalRead {
                    idx: cu(buckets),
                    array: STARTS,
                },
            ),
            set(total, cast(Ty::Usize, word)),
            set(pos, bin(BinOp::Add, total, use_(lane))),
        ],
        goto(28),
    );
    push(
        vec![set(more, bin(BinOp::Lt, pos, use_(positions)))],
        guard(more, 30, 29),
    );
    push(
        vec![
            Statement::Assign(elem(out, pos), Rvalue::Use(use_(sentinel))),
            set(pos, bin(BinOp::Add, pos, cu(LANES))),
        ],
        goto(28),
    );
    push(
        vec![
            set(t, bin(BinOp::Div, total, cu(block))),
            set(t, bin(BinOp::Add, t, use_(lane))),
        ],
        goto(31),
    );
    push(
        vec![set(more, bin(BinOp::Lt, t, use_(tiles)))],
        guard(more, 33, 32),
    );
    let mut empty = vec![set(at, bin(BinOp::Add, positions, use_(t)))];
    empty.extend([
        set(
            value,
            Rvalue::Use(Operand::Const(Constant::I32(experts as i32))),
        ),
        Statement::Assign(elem(out, at), Rvalue::Use(use_(value))),
        set(t, bin(BinOp::Add, t, cu(LANES))),
    ]);
    push(empty, goto(31));
    // 33
    push(vec![], Terminator::Return);

    let mut body = Body::new(name, 2, al.locals, blocks);
    body.workgroup_size = [LANES as u32, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: buckets as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: buckets as u32 + 1,
        },
    ];
    body
}

/// The lanes [`expert_group`]'s one workgroup runs: the launch's total threads.
pub(crate) const fn expert_group_lanes() -> usize {
    LANES
}

/// The row ids one lane of [`expert_group`] scans for `rows` rows over `buckets` buckets (the experts and the bucket
/// of ids outside them): the buckets are strided over the [`LANES`] lanes, and each bucket costs its lane two scans
/// of all the rows (the count and the placement). The longest lane sets the dispatch's time (about 0.27 us per row at
/// 513 buckets on gfx1151, whatever the block), which the contraction's cost model prices as a grouping step
/// ([`poot_target::calibration::CostRatios::group_scan`], POOT-1547).
pub(crate) fn expert_group_scan_steps(buckets: usize, rows: usize) -> usize {
    2 * buckets.div_ceil(LANES) * rows
}

/// Conservative LDS byte bound for [`expert_group_prefix`] over `experts` experts (two `u32` arrays:
/// `experts + 1` bucket entries and `LANES` chunk-prefix entries, plus 16-byte alignment slack).
pub(crate) const fn expert_group_prefix_lds_bytes(experts: usize) -> u64 {
    (experts as u64)
        .saturating_add(1)
        .saturating_add(LANES as u64)
        .saturating_mul(4)
        .saturating_add(16)
}

/// Normalize signed expert id `id` (`Ty::I32`) to its unsigned bucket index in `0..=experts` (`Ty::U32`):
/// values in `0..experts` stay unchanged, and any negative or `>= experts` id maps to `experts`.
fn emit_bucket_key_u32(cfg: &mut Cfg, id: Local, experts: usize) -> Local {
    let use_ = |l: Local| copy(Place::local(l));
    let id_u = cfg.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: use_(id),
        },
    );
    let bad = cfg.bin(Ty::Bool, BinOp::Ge, use_(id_u), c32(experts as u32));
    let bad_u = cfg.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: use_(bad),
        },
    );
    let gap = cfg.bin(Ty::U32, BinOp::Sub, c32(experts as u32), use_(id_u));
    let shift = cfg.bin(Ty::U32, BinOp::Mul, use_(bad_u), use_(gap));
    cfg.bin(Ty::U32, BinOp::Add, use_(id_u), use_(shift))
}

/// Round `count` (`Ty::Usize`) up to a whole multiple of `block`.
fn emit_padded_usize(cfg: &mut Cfg, count: Local, block: usize) -> Local {
    let use_ = |l: Local| copy(Place::local(l));
    if block == 1 {
        return count;
    }
    let up = cfg.bin(Ty::Usize, BinOp::Add, use_(count), cu(block - 1));
    let whole = cfg.bin(Ty::Usize, BinOp::Div, use_(up), cu(block));
    cfg.bin(Ty::Usize, BinOp::Mul, use_(whole), cu(block))
}

/// Multi-workgroup `ExpertGroup` stage 1 (Histogram): `ids [M]` -> `tile_counts [G * (experts + 1)]`.
///
/// Each workgroup `g` owns `row_start = g * EXPERT_GROUP_TILE_ROWS`, loads its tile of up to
/// `EXPERT_GROUP_TILE_ROWS` ids once into workgroup memory (`TILE_KEYS`), and each lane counts its
/// strided buckets across `TILE_KEYS` with zero atomics and writes coalesced per-tile counts to
/// `tile_counts[g * buckets + b]`.
pub(crate) fn expert_group_histogram(name: &str, experts: usize) -> Body {
    let buckets = experts + 1;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(Ty::U32, true), true),
    ];
    let (ids, tile_counts) = (local(1), local(2));
    let mut cfg = Cfg::new(params);
    let use_ = |l: Local| copy(Place::local(l));

    let lane = cfg.index(IndexAxis::LocalX);
    let group = cfg.index(IndexAxis::GroupX);
    let rows = cfg.let_(Ty::Usize, Rvalue::Len(Place::local(ids)));
    let row_start = cfg.bin(
        Ty::Usize,
        BinOp::Mul,
        use_(group),
        cu(EXPERT_GROUP_TILE_ROWS),
    );
    let has_rows = cfg.bin(Ty::Bool, BinOp::Lt, use_(row_start), use_(rows));

    cfg.if_then(has_rows, |cfg| {
        let rem = cfg.bin(Ty::Usize, BinOp::Sub, use_(rows), use_(row_start));
        let tile_len = cfg.bin(Ty::Usize, BinOp::Min, use_(rem), cu(EXPERT_GROUP_TILE_ROWS));
        let in_tile = cfg.bin(Ty::Bool, BinOp::Lt, use_(lane), use_(tile_len));
        cfg.if_then(in_tile, |cfg| {
            let idx = cfg.bin(Ty::Usize, BinOp::Add, use_(row_start), use_(lane));
            let id = cfg.let_(Ty::I32, Rvalue::Use(copy(elem(ids, idx))));
            let key = emit_bucket_key_u32(cfg, id, experts);
            cfg.push(Statement::WorkgroupLocalWrite {
                idx: use_(lane),
                value: use_(key),
                array: 0,
            });
        });
        cfg.barrier();

        let group_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(group), cu(buckets));
        let b = cfg.var(Ty::Usize, Rvalue::Use(use_(lane)));
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(b), cu(buckets)),
            |cfg| {
                let b_u = cfg.let_(
                    Ty::U32,
                    Rvalue::Cast {
                        to: Ty::U32,
                        operand: use_(b),
                    },
                );
                let count = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                let j = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                cfg.while_(
                    |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(j), use_(tile_len)),
                    |cfg| {
                        let k = cfg.let_(
                            Ty::U32,
                            Rvalue::WorkgroupLocalRead {
                                idx: use_(j),
                                array: 0,
                            },
                        );
                        let eq = cfg.bin(Ty::Bool, BinOp::Eq, use_(k), use_(b_u));
                        let eq_u = cfg.let_(
                            Ty::Usize,
                            Rvalue::Cast {
                                to: Ty::Usize,
                                operand: use_(eq),
                            },
                        );
                        let next_count = cfg.bin(Ty::Usize, BinOp::Add, use_(count), use_(eq_u));
                        cfg.assign(Place::local(count), Rvalue::Use(use_(next_count)));
                        let next_j = cfg.bin(Ty::Usize, BinOp::Add, use_(j), cu(1));
                        cfg.assign(Place::local(j), Rvalue::Use(use_(next_j)));
                    },
                );
                let out_idx = cfg.bin(Ty::Usize, BinOp::Add, use_(group_base), use_(b));
                let count_u = cfg.let_(
                    Ty::U32,
                    Rvalue::Cast {
                        to: Ty::U32,
                        operand: use_(count),
                    },
                );
                cfg.assign(elem(tile_counts, out_idx), Rvalue::Use(use_(count_u)));
                let next_b = cfg.bin(Ty::Usize, BinOp::Add, use_(b), cu(LANES));
                cfg.assign(Place::local(b), Rvalue::Use(use_(next_b)));
            },
        );
    });

    let mut body = cfg.finish(name);
    body.workgroup_size = [LANES as u32, 1, 1];
    body.workgroup_locals = vec![WorkgroupLocalDecl {
        elem_ty: Ty::U32,
        len: EXPERT_GROUP_TILE_ROWS as u32,
    }];
    body
}

/// Multi-workgroup `ExpertGroup` stage 2 (Prefix Sum & Tile Offsets):
/// `tile_counts [G * buckets]` -> `offsets [(G + 1) * buckets + 1]`.
///
/// Layout of `offsets`:
/// - `offsets[g * buckets + b]` for `g in 0..G`: global write start for tile `g` in bucket `b`
///   (`bucket_start[b] + sum_{k < g} tile_counts[k, b]`).
/// - `offsets[G * buckets + b]`: end of placed rows for bucket `b` (`bucket_start[b] + bucket_total[b]`).
/// - `offsets[(G + 1) * buckets]`: total padded positions across all buckets.
pub(crate) fn expert_group_prefix(name: &str, experts: usize, block: usize) -> Body {
    const LDS_BUCKETS: u8 = 0;
    const LDS_CHUNKS: u8 = 1;
    let buckets = experts + 1;
    let chunk = buckets.div_ceil(LANES);
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::U32, false), false),
        ld(slice_dtype(Ty::U32, true), true),
    ];
    let (tile_counts, offsets) = (local(1), local(2));
    let mut cfg = Cfg::new(params);
    let use_ = |l: Local| copy(Place::local(l));

    let lane = cfg.index(IndexAxis::LocalX);
    let total_counts = cfg.let_(Ty::Usize, Rvalue::Len(Place::local(tile_counts)));
    let groups = cfg.bin(Ty::Usize, BinOp::Div, use_(total_counts), cu(buckets));

    // Phase A: each lane sums its strided buckets across all G tiles and stores padded lengths in LDS_BUCKETS.
    let b = cfg.var(Ty::Usize, Rvalue::Use(use_(lane)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(b), cu(buckets)),
        |cfg| {
            let sum = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            let g = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(g), use_(groups)),
                |cfg| {
                    let row_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(g), cu(buckets));
                    let idx = cfg.bin(Ty::Usize, BinOp::Add, use_(row_base), use_(b));
                    let c_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(tile_counts, idx))));
                    let c = cfg.let_(
                        Ty::Usize,
                        Rvalue::Cast {
                            to: Ty::Usize,
                            operand: use_(c_u),
                        },
                    );
                    let next_sum = cfg.bin(Ty::Usize, BinOp::Add, use_(sum), use_(c));
                    cfg.assign(Place::local(sum), Rvalue::Use(use_(next_sum)));
                    let next_g = cfg.bin(Ty::Usize, BinOp::Add, use_(g), cu(1));
                    cfg.assign(Place::local(g), Rvalue::Use(use_(next_g)));
                },
            );
            let padded = emit_padded_usize(cfg, sum, block);
            let padded_u = cfg.let_(
                Ty::U32,
                Rvalue::Cast {
                    to: Ty::U32,
                    operand: use_(padded),
                },
            );
            cfg.push(Statement::WorkgroupLocalWrite {
                idx: use_(b),
                value: use_(padded_u),
                array: LDS_BUCKETS,
            });
            let next_b = cfg.bin(Ty::Usize, BinOp::Add, use_(b), cu(LANES));
            cfg.assign(Place::local(b), Rvalue::Use(use_(next_b)));
        },
    );
    cfg.barrier();

    // Phase B: each lane sums a contiguous chunk of `chunk` buckets into LDS_CHUNKS[lane].
    let c_start = cfg.bin(Ty::Usize, BinOp::Mul, use_(lane), cu(chunk));
    let c_stop = cfg.bin(Ty::Usize, BinOp::Add, use_(c_start), cu(chunk));
    let c_end = cfg.bin(Ty::Usize, BinOp::Min, use_(c_stop), cu(buckets));
    let csum = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    let cb = cfg.var(Ty::Usize, Rvalue::Use(use_(c_start)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(cb), use_(c_end)),
        |cfg| {
            let v_u = cfg.let_(
                Ty::U32,
                Rvalue::WorkgroupLocalRead {
                    idx: use_(cb),
                    array: LDS_BUCKETS,
                },
            );
            let v = cfg.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: use_(v_u),
                },
            );
            let next_csum = cfg.bin(Ty::Usize, BinOp::Add, use_(csum), use_(v));
            cfg.assign(Place::local(csum), Rvalue::Use(use_(next_csum)));
            let next_cb = cfg.bin(Ty::Usize, BinOp::Add, use_(cb), cu(1));
            cfg.assign(Place::local(cb), Rvalue::Use(use_(next_cb)));
        },
    );
    let csum_u = cfg.let_(
        Ty::U32,
        Rvalue::Cast {
            to: Ty::U32,
            operand: use_(csum),
        },
    );
    cfg.push(Statement::WorkgroupLocalWrite {
        idx: use_(lane),
        value: use_(csum_u),
        array: LDS_CHUNKS,
    });
    cfg.barrier();

    // Phase C: lane 0 computes exclusive prefix over LDS_CHUNKS[0..LANES] and publishes total.
    let is_lane0 = cfg.bin(Ty::Bool, BinOp::Eq, use_(lane), cu(0));
    cfg.if_then(is_lane0, |cfg| {
        let acc = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
        let l = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(l), cu(LANES)),
            |cfg| {
                let v_u = cfg.let_(
                    Ty::U32,
                    Rvalue::WorkgroupLocalRead {
                        idx: use_(l),
                        array: LDS_CHUNKS,
                    },
                );
                let v = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: use_(v_u),
                    },
                );
                let acc_u = cfg.let_(
                    Ty::U32,
                    Rvalue::Cast {
                        to: Ty::U32,
                        operand: use_(acc),
                    },
                );
                cfg.push(Statement::WorkgroupLocalWrite {
                    idx: use_(l),
                    value: use_(acc_u),
                    array: LDS_CHUNKS,
                });
                let next_acc = cfg.bin(Ty::Usize, BinOp::Add, use_(acc), use_(v));
                cfg.assign(Place::local(acc), Rvalue::Use(use_(next_acc)));
                let next_l = cfg.bin(Ty::Usize, BinOp::Add, use_(l), cu(1));
                cfg.assign(Place::local(l), Rvalue::Use(use_(next_l)));
            },
        );
        let total_u = cfg.let_(
            Ty::U32,
            Rvalue::Cast {
                to: Ty::U32,
                operand: use_(acc),
            },
        );
        let gp1 = cfg.bin(Ty::Usize, BinOp::Add, use_(groups), cu(1));
        let total_idx = cfg.bin(Ty::Usize, BinOp::Mul, use_(gp1), cu(buckets));
        cfg.assign(elem(offsets, total_idx), Rvalue::Use(use_(total_u)));
    });
    cfg.barrier();

    // Phase D: each lane turns its chunk in LDS_BUCKETS into global exclusive bucket starts.
    let base_u = cfg.let_(
        Ty::U32,
        Rvalue::WorkgroupLocalRead {
            idx: use_(lane),
            array: LDS_CHUNKS,
        },
    );
    let base = cfg.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: use_(base_u),
        },
    );
    let acc = cfg.var(Ty::Usize, Rvalue::Use(use_(base)));
    let db = cfg.var(Ty::Usize, Rvalue::Use(use_(c_start)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(db), use_(c_end)),
        |cfg| {
            let v_u = cfg.let_(
                Ty::U32,
                Rvalue::WorkgroupLocalRead {
                    idx: use_(db),
                    array: LDS_BUCKETS,
                },
            );
            let v = cfg.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: use_(v_u),
                },
            );
            let acc_u = cfg.let_(
                Ty::U32,
                Rvalue::Cast {
                    to: Ty::U32,
                    operand: use_(acc),
                },
            );
            cfg.push(Statement::WorkgroupLocalWrite {
                idx: use_(db),
                value: use_(acc_u),
                array: LDS_BUCKETS,
            });
            let next_acc = cfg.bin(Ty::Usize, BinOp::Add, use_(acc), use_(v));
            cfg.assign(Place::local(acc), Rvalue::Use(use_(next_acc)));
            let next_db = cfg.bin(Ty::Usize, BinOp::Add, use_(db), cu(1));
            cfg.assign(Place::local(db), Rvalue::Use(use_(next_db)));
        },
    );
    cfg.barrier();

    // Phase E: each lane writes per-tile offsets `offsets[0..=G, b]` coalesced over strided buckets.
    let eb = cfg.var(Ty::Usize, Rvalue::Use(use_(lane)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(eb), cu(buckets)),
        |cfg| {
            let start_u = cfg.let_(
                Ty::U32,
                Rvalue::WorkgroupLocalRead {
                    idx: use_(eb),
                    array: LDS_BUCKETS,
                },
            );
            let start = cfg.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: use_(start_u),
                },
            );
            let cur = cfg.var(Ty::Usize, Rvalue::Use(use_(start)));
            let g = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(g), use_(groups)),
                |cfg| {
                    let row_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(g), cu(buckets));
                    let idx = cfg.bin(Ty::Usize, BinOp::Add, use_(row_base), use_(eb));
                    let cur_u = cfg.let_(
                        Ty::U32,
                        Rvalue::Cast {
                            to: Ty::U32,
                            operand: use_(cur),
                        },
                    );
                    cfg.assign(elem(offsets, idx), Rvalue::Use(use_(cur_u)));
                    let c_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(tile_counts, idx))));
                    let c = cfg.let_(
                        Ty::Usize,
                        Rvalue::Cast {
                            to: Ty::Usize,
                            operand: use_(c_u),
                        },
                    );
                    let next_cur = cfg.bin(Ty::Usize, BinOp::Add, use_(cur), use_(c));
                    cfg.assign(Place::local(cur), Rvalue::Use(use_(next_cur)));
                    let next_g = cfg.bin(Ty::Usize, BinOp::Add, use_(g), cu(1));
                    cfg.assign(Place::local(g), Rvalue::Use(use_(next_g)));
                },
            );
            let end_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(groups), cu(buckets));
            let end_idx = cfg.bin(Ty::Usize, BinOp::Add, use_(end_base), use_(eb));
            let end_u = cfg.let_(
                Ty::U32,
                Rvalue::Cast {
                    to: Ty::U32,
                    operand: use_(cur),
                },
            );
            cfg.assign(elem(offsets, end_idx), Rvalue::Use(use_(end_u)));
            let next_eb = cfg.bin(Ty::Usize, BinOp::Add, use_(eb), cu(LANES));
            cfg.assign(Place::local(eb), Rvalue::Use(use_(next_eb)));
        },
    );

    let mut body = cfg.finish(name);
    body.workgroup_size = [LANES as u32, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: buckets as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: LANES as u32,
        },
    ];
    body
}

/// Multi-workgroup `ExpertGroup` stage 3 (Parallel Scatter + Padding + Tile Buckets + Tail Fill):
/// `(ids [M], offsets [(G + 1) * buckets + 1]) -> out [P + T]`.
///
/// Every position and tile in `out` has one unique writer across the `G`-workgroup grid:
/// - Workgroup `g` scatters its tile's rows into `[offsets[g, b] .. offsets[g + 1, b])` in ascending row order.
/// - Global thread `tid = g * LANES + lane` pads each bucket `b = tid, tid + total_threads, ...` and writes
///   that bucket's tile ids.
/// - All `G * LANES` threads cooperatively fill trailing empty positions (`total..positions`) with sentinel `M`
///   and trailing empty tiles (`total / block..tiles`) with `experts`.
pub(crate) fn expert_group_scatter(name: &str, experts: usize, block: usize) -> Body {
    let buckets = experts + 1;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(Ty::U32, false), false),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (ids, offsets, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let use_ = |l: Local| copy(Place::local(l));

    let lane = cfg.index(IndexAxis::LocalX);
    let group = cfg.index(IndexAxis::GroupX);
    let rows = cfg.let_(Ty::Usize, Rvalue::Len(Place::local(ids)));
    let words = cfg.let_(Ty::Usize, Rvalue::Len(Place::local(out)));
    let tiles = cfg.bin(Ty::Usize, BinOp::Div, use_(words), cu(block + 1));
    let positions = cfg.bin(Ty::Usize, BinOp::Mul, use_(tiles), cu(block));
    let sentinel = cfg.let_(
        Ty::I32,
        Rvalue::Cast {
            to: Ty::I32,
            operand: use_(rows),
        },
    );
    let rows_up = cfg.bin(
        Ty::Usize,
        BinOp::Add,
        use_(rows),
        cu(EXPERT_GROUP_TILE_ROWS - 1),
    );
    let groups = cfg.bin(
        Ty::Usize,
        BinOp::Div,
        use_(rows_up),
        cu(EXPERT_GROUP_TILE_ROWS),
    );
    let row_start = cfg.bin(
        Ty::Usize,
        BinOp::Mul,
        use_(group),
        cu(EXPERT_GROUP_TILE_ROWS),
    );
    let has_rows = cfg.bin(Ty::Bool, BinOp::Lt, use_(row_start), use_(rows));

    cfg.if_then(has_rows, |cfg| {
        let rem = cfg.bin(Ty::Usize, BinOp::Sub, use_(rows), use_(row_start));
        let tile_len = cfg.bin(Ty::Usize, BinOp::Min, use_(rem), cu(EXPERT_GROUP_TILE_ROWS));
        let in_tile = cfg.bin(Ty::Bool, BinOp::Lt, use_(lane), use_(tile_len));
        cfg.if_then(in_tile, |cfg| {
            let idx = cfg.bin(Ty::Usize, BinOp::Add, use_(row_start), use_(lane));
            let id = cfg.let_(Ty::I32, Rvalue::Use(copy(elem(ids, idx))));
            let key = emit_bucket_key_u32(cfg, id, experts);
            cfg.push(Statement::WorkgroupLocalWrite {
                idx: use_(lane),
                value: use_(key),
                array: 0,
            });
        });
        cfg.barrier();

        // Phase B: scatter this workgroup's tile rows in ascending row order.
        let group_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(group), cu(buckets));
        let next_group = cfg.bin(Ty::Usize, BinOp::Add, use_(group), cu(1));
        let next_group_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(next_group), cu(buckets));
        let b = cfg.var(Ty::Usize, Rvalue::Use(use_(lane)));
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(b), cu(buckets)),
            |cfg| {
                let off_idx = cfg.bin(Ty::Usize, BinOp::Add, use_(group_base), use_(b));
                let pos_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(offsets, off_idx))));
                let pos = cfg.var(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: use_(pos_u),
                    },
                );
                let end_idx = cfg.bin(Ty::Usize, BinOp::Add, use_(next_group_base), use_(b));
                let end_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(offsets, end_idx))));
                let end_pos = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: use_(end_u),
                    },
                );
                let has_any = cfg.bin(Ty::Bool, BinOp::Lt, use_(pos), use_(end_pos));
                cfg.if_then(has_any, |cfg| {
                    let b_u = cfg.let_(
                        Ty::U32,
                        Rvalue::Cast {
                            to: Ty::U32,
                            operand: use_(b),
                        },
                    );
                    let j = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    cfg.while_(
                        |cfg| {
                            let j_ok = cfg.bin(Ty::Bool, BinOp::Lt, use_(j), use_(tile_len));
                            let p_ok = cfg.bin(Ty::Bool, BinOp::Lt, use_(pos), use_(end_pos));
                            cfg.both(j_ok, p_ok)
                        },
                        |cfg| {
                            let k = cfg.let_(
                                Ty::U32,
                                Rvalue::WorkgroupLocalRead {
                                    idx: use_(j),
                                    array: 0,
                                },
                            );
                            let eq = cfg.bin(Ty::Bool, BinOp::Eq, use_(k), use_(b_u));
                            cfg.if_then(eq, |cfg| {
                                let row = cfg.bin(Ty::Usize, BinOp::Add, use_(row_start), use_(j));
                                let row_i = cfg.let_(
                                    Ty::I32,
                                    Rvalue::Cast {
                                        to: Ty::I32,
                                        operand: use_(row),
                                    },
                                );
                                cfg.assign(elem(out, pos), Rvalue::Use(use_(row_i)));
                                let next_pos = cfg.bin(Ty::Usize, BinOp::Add, use_(pos), cu(1));
                                cfg.assign(Place::local(pos), Rvalue::Use(use_(next_pos)));
                            });
                            let next_j = cfg.bin(Ty::Usize, BinOp::Add, use_(j), cu(1));
                            cfg.assign(Place::local(j), Rvalue::Use(use_(next_j)));
                        },
                    );
                });
                let next_b = cfg.bin(Ty::Usize, BinOp::Add, use_(b), cu(LANES));
                cfg.assign(Place::local(b), Rvalue::Use(use_(next_b)));
            },
        );

        // Phase C: per-bucket last-tile padding and tile_buckets, partitioned across all G * LANES threads.
        let group_tid = cfg.bin(Ty::Usize, BinOp::Mul, use_(group), cu(LANES));
        let tid = cfg.bin(Ty::Usize, BinOp::Add, use_(group_tid), use_(lane));
        let total_threads = cfg.bin(Ty::Usize, BinOp::Mul, use_(groups), cu(LANES));
        let end_row_base = cfg.bin(Ty::Usize, BinOp::Mul, use_(groups), cu(buckets));
        let pb = cfg.var(Ty::Usize, Rvalue::Use(use_(tid)));
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(pb), cu(buckets)),
            |cfg| {
                let start_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(offsets, pb))));
                let b_start = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: use_(start_u),
                    },
                );
                let rows_end_idx = cfg.bin(Ty::Usize, BinOp::Add, use_(end_row_base), use_(pb));
                let rows_end_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(offsets, rows_end_idx))));
                let b_rows_end = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: use_(rows_end_u),
                    },
                );
                let b_count = cfg.bin(Ty::Usize, BinOp::Sub, use_(b_rows_end), use_(b_start));
                let b_padded = emit_padded_usize(cfg, b_count, block);
                let b_padded_end = cfg.bin(Ty::Usize, BinOp::Add, use_(b_start), use_(b_padded));

                let p = cfg.var(Ty::Usize, Rvalue::Use(use_(b_rows_end)));
                cfg.while_(
                    |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(p), use_(b_padded_end)),
                    |cfg| {
                        cfg.assign(elem(out, p), Rvalue::Use(use_(sentinel)));
                        let next_p = cfg.bin(Ty::Usize, BinOp::Add, use_(p), cu(1));
                        cfg.assign(Place::local(p), Rvalue::Use(use_(next_p)));
                    },
                );

                let t_start = cfg.bin(Ty::Usize, BinOp::Div, use_(b_start), cu(block));
                let t_end = cfg.bin(Ty::Usize, BinOp::Div, use_(b_padded_end), cu(block));
                let b_i = cfg.let_(
                    Ty::I32,
                    Rvalue::Cast {
                        to: Ty::I32,
                        operand: use_(pb),
                    },
                );
                let t = cfg.var(Ty::Usize, Rvalue::Use(use_(t_start)));
                cfg.while_(
                    |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(t), use_(t_end)),
                    |cfg| {
                        let at = cfg.bin(Ty::Usize, BinOp::Add, use_(positions), use_(t));
                        cfg.assign(elem(out, at), Rvalue::Use(use_(b_i)));
                        let next_t = cfg.bin(Ty::Usize, BinOp::Add, use_(t), cu(1));
                        cfg.assign(Place::local(t), Rvalue::Use(use_(next_t)));
                    },
                );

                let next_pb = cfg.bin(Ty::Usize, BinOp::Add, use_(pb), use_(total_threads));
                cfg.assign(Place::local(pb), Rvalue::Use(use_(next_pb)));
            },
        );

        // Phase D: trailing empty positions and tiles past `total`, strided across all G * LANES threads.
        let gp1 = cfg.bin(Ty::Usize, BinOp::Add, use_(groups), cu(1));
        let total_idx = cfg.bin(Ty::Usize, BinOp::Mul, use_(gp1), cu(buckets));
        let total_u = cfg.let_(Ty::U32, Rvalue::Use(copy(elem(offsets, total_idx))));
        let total = cfg.let_(
            Ty::Usize,
            Rvalue::Cast {
                to: Ty::Usize,
                operand: use_(total_u),
            },
        );

        let tp = cfg.var(
            Ty::Usize,
            Rvalue::BinaryOp(BinOp::Add, use_(total), use_(tid)),
        );
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(tp), use_(positions)),
            |cfg| {
                cfg.assign(elem(out, tp), Rvalue::Use(use_(sentinel)));
                let next_tp = cfg.bin(Ty::Usize, BinOp::Add, use_(tp), use_(total_threads));
                cfg.assign(Place::local(tp), Rvalue::Use(use_(next_tp)));
            },
        );

        let t0 = cfg.bin(Ty::Usize, BinOp::Div, use_(total), cu(block));
        let tt = cfg.var(Ty::Usize, Rvalue::BinaryOp(BinOp::Add, use_(t0), use_(tid)));
        let empty_bucket = cfg.let_(
            Ty::I32,
            Rvalue::Use(Operand::Const(Constant::I32(experts as i32))),
        );
        cfg.while_(
            |cfg| cfg.bin(Ty::Bool, BinOp::Lt, use_(tt), use_(tiles)),
            |cfg| {
                let at = cfg.bin(Ty::Usize, BinOp::Add, use_(positions), use_(tt));
                cfg.assign(elem(out, at), Rvalue::Use(use_(empty_bucket)));
                let next_tt = cfg.bin(Ty::Usize, BinOp::Add, use_(tt), use_(total_threads));
                cfg.assign(Place::local(tt), Rvalue::Use(use_(next_tt)));
            },
        );
    });

    let mut body = cfg.finish(name);
    body.workgroup_size = [LANES as u32, 1, 1];
    body.workgroup_locals = vec![WorkgroupLocalDecl {
        elem_ty: Ty::U32,
        len: EXPERT_GROUP_TILE_ROWS as u32,
    }];
    body
}
