//! The clustered key walk: the body of the [`AttentionSchedule::Streaming`] and [`AttentionSchedule::SplitKv`]
//! schedules (decode attention, and the block-selected attention).
//!
//! One workgroup serves a key/value head's whole group of `n_rep` query heads at one query row (and, under the
//! split schedule, one share of the row's keys), so every key and value element is loaded once per workgroup
//! instead of once per head. The `lanes` threads form `clusters = lanes / G` clusters of `G =`
//! [`KeyWalk::cluster`] lanes, and a cluster walks one key per step: lane `j` of a cluster owns the contiguous
//! `run = `[`KeyWalk::run`] channels `[j * run, (j + 1) * run)` of the key and of the value, so a cluster reads one
//! contiguous key row and one contiguous value row. A lane whose run starts past a head's width holds zeros.
//!
//! Everything a lane carries through the walk is a register: its `n_rep` queries' runs, and per head the running
//! maximum `m`, the running denominator `l` and the `run` accumulators of `o`. All are constant-indexed locals, so
//! no workgroup memory and no barrier is touched inside the key loop. A key's score is each lane's partial dot
//! product over its run, then an xor butterfly over the cluster's `G` lanes (masks `G / 2, .., 1`): in each round
//! every lane adds its partner's value to its own, and IEEE addition commutes, so after the last round every lane of
//! the cluster holds the bit-identical score. The online softmax of the head then runs redundantly on every lane of
//! the cluster and stays consistent without a broadcast.
//!
//! The butterfly is a subgroup collective, so every lane of an aligned 32-lane group must reach it together: the
//! key loop's trip count is the same for every lane of the workgroup, and a cluster whose key is out of the
//! visited range loads nothing and scores `-inf` rather than leaving the loop (its few address reads, of a slot
//! map or a mask word, use the range's first key).
//!
//! One or more workgroup-memory passes end the walk. Each cluster publishes its `(m, l)` metadata for all
//! `n_rep` heads once into `[cluster][head][2]`, then streams `head_batch` heads per pass through a bounded
//! `[cluster][head_batch][dv]` accumulator merge buffer (`<= 16 KiB` whenever one head fits), with barriers
//! separating publish and merge so multi-head wide-`dv` decode kernels stay co-resident on the CU.

use poot_kernel_ir::{
    BinOp, Body, Constant, IndexAxis, Local, LocalDecl, Operand, Place, Rvalue, Ty,
};

use super::{
    AttentionSchedule, AttentionSink, AttentionSpec, KeyBound, KeyLayout, KeyWalk, KvLane,
    MaskKind, count, count_to, exp, f32_array, f32c, fbin, local_op, score_of, ubin, uc,
};
use crate::KernelGenError;
use crate::data_movement::Cfg;
use crate::emit::cu;
use crate::helpers::{copy, elem, ld, slice_dtype, slice_f32};

/// Target LDS ceiling (bytes) for batched post-walk head accumulator merges in clustered attention, keeping
/// `n_rep = 8, dv = 256, clusters = 4` well under the 32 KiB 2-WG/CU threshold (4 WG/CU at `<= 16 KiB`).
const CLUSTERED_LDS_TARGET_BYTES: usize = 16_384;

/// Workgroup-local array holding `[clusters][head_batch][dv]` `f32` value-sum accumulators for the active pass.
const O_LDS_ARRAY: u8 = 0;
/// Workgroup-local array holding `[clusters][n_rep][2]` `f32` `(m, l)` metadata published once before merging.
const ML_LDS_ARRAY: u8 = 1;

/// Largest head count in `1..=n_rep` whose `[clusters][head_batch][dv]` accumulator buffer plus
/// `[clusters][n_rep][2]` `(m, l)` metadata fits [`CLUSTERED_LDS_TARGET_BYTES`] (using all `n_rep` heads
/// in one pass when they fit, else the largest power of two that fits, or `1` when even one head exceeds
/// the target). Power-of-two batching keeps LDS monotonic as `lanes` halves and divides even GQA groups.
pub(crate) fn clustered_head_batch(clusters: usize, n_rep: usize, dv: usize) -> usize {
    if n_rep <= 1 {
        return n_rep.max(1);
    }
    let meta_bytes = 4usize
        .saturating_mul(2)
        .saturating_mul(clusters)
        .saturating_mul(n_rep);
    let per_head_bytes = 4usize.saturating_mul(clusters).saturating_mul(dv);
    if per_head_bytes == 0 {
        return n_rep;
    }
    let full_bytes = meta_bytes.saturating_add(per_head_bytes.saturating_mul(n_rep));
    if full_bytes <= CLUSTERED_LDS_TARGET_BYTES {
        return n_rep;
    }
    let max_heads = CLUSTERED_LDS_TARGET_BYTES.saturating_sub(meta_bytes) / per_head_bytes;
    if max_heads <= 1 {
        1
    } else {
        (1usize << (usize::BITS - 1 - max_heads.leading_zeros())).min(n_rep)
    }
}

/// Exact workgroup-memory bytes declared by a clustered attention body (`body.workgroup_locals` total).
pub(crate) fn clustered_lds_bytes(clusters: usize, n_rep: usize, dv: usize) -> usize {
    let head_batch = clustered_head_batch(clusters, n_rep, dv);
    4 * (clusters * head_batch * dv + 2 * clusters * n_rep)
}

/// Where a row's keys and values start in their operands.
#[derive(Clone, Copy)]
enum KeyRows {
    /// Dense operands: the element offsets of the row's `(batch, head)` plane in `k`, `k_shared` and `v`.
    Dense { k: Local, shared: Local, v: Local },
    /// Pools read through the block table parameter `read`, whose words for this batch row start at
    /// `read_base`, each covering `block` positions.
    Paged {
        read: Local,
        read_base: Local,
        block: usize,
    },
}

/// A key a row considers: its position, and whether the row reads it.
#[derive(Clone, Copy)]
struct Candidate {
    key: Local,
    valid: Local,
}

/// Candidate `candidate` of query `query` (an index into `ids` and `pos`) among the `(k + 1) * ratio` a
/// block-selected row considers: the positions of its `k` selected blocks in order, then the positions of its
/// own unfinished block. `(k, ratio, lk)` are the selection width, the block size and the stored key
/// extent. A position is read when it is real (`id >= 0`, or inside the unfinished block), at or before
/// the query, and inside the stored keys: whatever `ids` holds, no address leaves the key buffers.
fn block_candidate(
    c: &mut Cfg,
    ids: Local,
    pos: Local,
    query: Local,
    (k, ratio, lk): (usize, usize, usize),
    candidate: Local,
) -> Candidate {
    let i32c = |value: i32| Operand::Const(Constant::I32(value));
    let widen = |c: &mut Cfg, word: Local| {
        c.let_(
            Ty::Usize,
            Rvalue::Cast {
                to: Ty::Usize,
                operand: local_op(word),
            },
        )
    };
    let raw = c.let_(Ty::I32, Rvalue::Use(copy(elem(pos, query))));
    let at = c.bin(Ty::I32, BinOp::Max, local_op(raw), i32c(0));
    let position = widen(c, at);
    let next = uc(c, BinOp::Add, position, 1);
    let complete = uc(c, BinOp::Div, next, ratio);
    let tail_start = uc(c, BinOp::Mul, complete, ratio);

    let slot = uc(c, BinOp::Div, candidate, ratio);
    let offset = uc(c, BinOp::Rem, candidate, ratio);
    let in_ids = c.bin(Ty::Bool, BinOp::Lt, local_op(slot), cu(k));
    // Read a real slot of `ids` even for a tail candidate: the value is discarded there.
    let last_slot = c.usize_const(k - 1);
    let slot_read =
        crate::block_top_k::select(c, Ty::Usize, in_ids, local_op(slot), local_op(last_slot));
    let id_at = {
        let row = uc(c, BinOp::Mul, query, k);
        ubin(c, BinOp::Add, row, slot_read)
    };
    let id = c.let_(Ty::I32, Rvalue::Use(copy(elem(ids, id_at))));
    let max_blocks = lk.div_ceil(ratio);
    let id_nonneg = c.bin(Ty::Bool, BinOp::Ge, local_op(id), i32c(0));
    let id_clamped = c.bin(Ty::I32, BinOp::Max, local_op(id), i32c(0));
    let block_raw = widen(c, id_clamped);
    let block_in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(block_raw), cu(max_blocks));
    let id_real = c.both(id_nonneg, block_in_range);
    let block =
        crate::block_top_k::select(c, Ty::Usize, block_in_range, local_op(block_raw), cu(0));
    let block_start = uc(c, BinOp::Mul, block, ratio);
    let selected_key = ubin(c, BinOp::Add, block_start, offset);
    let tail_key = ubin(c, BinOp::Add, tail_start, offset);
    let key = crate::block_top_k::select(
        c,
        Ty::Usize,
        in_ids,
        local_op(selected_key),
        local_op(tail_key),
    );
    let tail_real = c.bin(Ty::Bool, BinOp::Le, local_op(tail_key), local_op(position));
    let real =
        crate::block_top_k::select(c, Ty::Bool, in_ids, local_op(id_real), local_op(tail_real));
    let causal = c.bin(Ty::Bool, BinOp::Le, local_op(key), local_op(position));
    let stored = c.bin(Ty::Bool, BinOp::Lt, local_op(key), cu(lk));
    let readable = c.both(real, causal);
    let valid = c.both(readable, stored);
    Candidate { key, valid }
}

/// The grid of a split-KV schedule ([`AttentionSchedule::SplitKv`]) the partition is cut against.
#[derive(Clone, Copy)]
struct SplitGrid {
    splits: usize,
    min_units: usize,
}

/// A split workgroup's place in its row's partition: whether it has a share of the visited range to walk, and
/// how many shares the row has.
#[derive(Clone, Copy)]
struct Share {
    live: Local,
    active: Local,
}

/// Cut the `n = hi - lo` steps of a split-KV row's visited range into `active` shares, returning `(active,
/// per)`: `per` steps in each share but the last, which may be shorter.
///
/// `active = max(1, min(splits, ceil(n / min_units)))` shares, each `ceil(ceil(n / clusters) / active)` whole
/// steps of `clusters` keys, so the shares are balanced to the granularity the cost has. The last share may
/// be shorter, so `active` is then recounted as `ceil(n / per)`: no share is empty. The result depends on
/// `(n, splits, min_units, clusters)` alone, never on the cache capacity.
fn split_shares(
    c: &mut Cfg,
    lo: Local,
    hi: Local,
    grid: SplitGrid,
    clusters: usize,
) -> (Local, Local) {
    let n = steps_between(c, lo, hi);
    let wanted = {
        let padded = uc(c, BinOp::Add, n, grid.min_units - 1);
        uc(c, BinOp::Div, padded, grid.min_units)
    };
    let shares = c.var(Ty::Usize, Rvalue::Use(local_op(wanted)));
    raise_to(c, shares, 1);
    cap_at(c, shares, grid.splits);
    let cluster_steps = {
        let padded = uc(c, BinOp::Add, n, clusters - 1);
        uc(c, BinOp::Div, padded, clusters)
    };
    let steps_per = {
        let padded = ubin(c, BinOp::Add, cluster_steps, shares);
        let padded = uc(c, BinOp::Sub, padded, 1);
        let steps = ubin(c, BinOp::Div, padded, shares);
        c.var(Ty::Usize, Rvalue::Use(local_op(steps)))
    };
    // An empty range has no steps; its one share still steps by a cluster step.
    raise_to(c, steps_per, 1);
    let per = uc(c, BinOp::Mul, steps_per, clusters);
    let active = {
        let padded = ubin(c, BinOp::Add, n, per);
        let padded = uc(c, BinOp::Sub, padded, 1);
        let shares = ubin(c, BinOp::Div, padded, per);
        c.var(Ty::Usize, Rvalue::Use(local_op(shares)))
    };
    raise_to(c, active, 1);
    (active, per)
}

/// `hi - lo`, or zero when the range is empty. A window can start past a short live length: the range is then
/// empty, not negative.
fn steps_between(c: &mut Cfg, lo: Local, hi: Local) -> Local {
    let n = c.var(Ty::Usize, Rvalue::Use(cu(0)));
    let ahead = c.bin(Ty::Bool, BinOp::Gt, local_op(hi), local_op(lo));
    c.if_then(ahead, |c| {
        let steps = ubin(c, BinOp::Sub, hi, lo);
        c.assign(Place::local(n), Rvalue::Use(local_op(steps)));
    });
    n
}

/// `var <- max(var, floor)`.
fn raise_to(c: &mut Cfg, var: Local, floor: usize) {
    let below = c.bin(Ty::Bool, BinOp::Lt, local_op(var), cu(floor));
    c.if_then(below, |c| {
        c.assign(Place::local(var), Rvalue::Use(cu(floor)));
    });
}

/// `var <- min(var, ceiling)`.
fn cap_at(c: &mut Cfg, var: Local, ceiling: usize) {
    let above = c.bin(Ty::Bool, BinOp::Gt, local_op(var), cu(ceiling));
    c.if_then(above, |c| {
        c.assign(Place::local(var), Rvalue::Use(cu(ceiling)));
    });
}

/// A fresh mutable f32 register holding zero.
fn zero(c: &mut Cfg) -> Local {
    c.var(Ty::F32, Rvalue::Use(f32c(0.0)))
}

/// `dst <- src`.
fn set(c: &mut Cfg, dst: Local, src: Local) {
    c.assign(Place::local(dst), Rvalue::Use(local_op(src)));
}

/// Read `count` consecutive elements of `buffer` starting at `start` (aligned to the widest power-of-two factor
/// of `count`, which divides `dk`, `dv` and a split key's parts) via aligned vector loads, widened to `f32`.
fn read_run_vec(c: &mut Cfg, kv: KvLane, buffer: Local, start: Local, count: usize) -> Vec<Local> {
    let elem_align = 1usize << count.trailing_zeros();
    c.emit(|e| {
        let raw = crate::helpers::emit_aligned_vec_loads(
            e,
            buffer,
            start,
            count,
            kv.elem_ty(),
            elem_align,
        );
        match kv {
            KvLane::F32 => raw,
            KvLane::F16 | KvLane::Bf16 => raw
                .into_iter()
                .map(|val| {
                    e.let_(
                        Ty::F32,
                        Rvalue::Cast {
                            to: Ty::F32,
                            operand: local_op(val),
                        },
                    )
                })
                .collect(),
        }
    })
}

/// Load `run.len()` consecutive elements of `buffer` starting at `start` into the registers `run`.
fn load_run(c: &mut Cfg, kv: KvLane, buffer: Local, start: Local, run: &[Local]) {
    let values = read_run_vec(c, kv, buffer, start, run.len());
    for (&dst, value) in run.iter().zip(values) {
        set(c, dst, value);
    }
}

/// One query head of the workgroup's group: its place in the operands and its registers.
struct Head {
    /// The head index `h`.
    index: Local,
    /// The flat `(batch, head, query row)` row, which the output and the partial state are indexed by.
    row: Local,
    /// Where the head's additive mask row starts, for the masks that have a tensor.
    mask_base: Option<Local>,
    /// The lane's run of this head's query.
    q: Vec<Local>,
    /// The running maximum.
    m: Local,
    /// The running denominator.
    l: Local,
    /// The lane's run of the running weighted value sum.
    o: Vec<Local>,
}

/// Build the clustered attention kernel `spec` describes over its workgroups `rows` (all of them, except for a
/// streaming schedule split into runs of rows). The launch is `rows.len()` workgroups of `lanes` threads laid over
/// a 2-D grid `x_groups` workgroups across: `GroupY * x_groups + GroupX` is the workgroup's place in the run,
/// `gi = rows.start +` that place is the flat `(batch, key/value head, query row)` row-group index, and a
/// workgroup past the run (the fold's remainder) returns.
///
/// Parameters: `q`, `k`, `v`, `mask`, then `k_shared` for a split key or `read` for a paged one, then `len` for a
/// live bound, then `sinks` for a sink, then `out` (the partial-state scratch under
/// [`AttentionSchedule::SplitKv`]: the `x_groups`/`gi` index then runs over `(row group, split)`,
/// `gi = group * splits + split`).
pub(super) fn clustered_body(
    name: &str,
    spec: &AttentionSpec,
    rows: std::ops::Range<usize>,
    x_groups: usize,
) -> Result<Body, KernelGenError> {
    let extents = Extents::of(spec);
    let (decls, params) = declare_params(spec);
    let mut c = Cfg::new(decls);

    let group_x = c.index(IndexAxis::GroupX);
    let group_y = c.index(IndexAxis::GroupY);
    let lane = c.index(IndexAxis::LocalX);
    let row_offset = uc(&mut c, BinOp::Mul, group_y, x_groups);
    let place = ubin(&mut c, BinOp::Add, row_offset, group_x);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(place), cu(rows.len()));

    c.if_then(in_range, |c| {
        let gi = uc(c, BinOp::Add, place, rows.start);
        // unit = the row group the workgroup serves, `(b * hkv + kv_head) * lq + i`. Under the split schedule
        // gi = unit * splits + split.
        let (unit, split) = match extents.grid {
            None => (gi, None),
            Some(SplitGrid { splits, .. }) => (
                uc(c, BinOp::Div, gi, splits),
                Some(uc(c, BinOp::Rem, gi, splits)),
            ),
        };
        let row = emit_row_coords(c, &extents, unit);
        let runs = emit_lane_runs(c, &extents, lane);
        let heads = emit_heads(c, &extents, &params, row, runs);
        let rows_of = emit_key_rows(c, &extents, &params, row);
        let key_end = emit_key_end(c, &extents, &params, row);
        let visited = emit_visited_range(c, &extents, &params, row, key_end);
        let (begin, end, share) = emit_share(c, extents.grid, split, visited, extents.clusters);
        let walk = Walk {
            extents,
            params,
            row,
            runs,
            heads,
            rows_of,
            split,
            begin,
            end,
            split_share: share,
        };
        let walk_keys = |c: &mut Cfg| {
            // The sink is the row's initial state, held by exactly one cluster of one workgroup of the row.
            if let Some(sinks) = walk.params.sinks {
                emit_sink(c, &walk, spec.sink, sinks);
            }
            emit_key_loop(c, &walk);
            emit_publish_ml(c, &walk);
            let head_batch = extents.head_batch;
            for b0 in (0..spec.n_rep).step_by(head_batch) {
                let batch_end = (b0 + head_batch).min(spec.n_rep);
                emit_publish_o_batch(c, &walk, b0..batch_end);
                c.barrier();
                emit_merge_batch(c, &walk, b0..batch_end);
                if batch_end < spec.n_rep {
                    c.barrier();
                }
            }
        };
        match share {
            None => walk_keys(c),
            Some(Share { live, .. }) => c.if_then(live, walk_keys),
        }
    });

    let mut body = c.finish(name);
    body.workgroup_size = [extents.lanes as u32, 1, 1];
    body.workgroup_locals = vec![
        f32_array(extents.clusters * extents.head_batch * spec.dv),
        f32_array(extents.clusters * spec.n_rep * 2),
    ];
    Ok(body)
}

/// The walk's fixed extents, from the spec and its schedule.
#[derive(Clone, Copy)]
struct Extents<'a> {
    spec: &'a AttentionSpec,
    /// The workgroup's threads.
    lanes: usize,
    /// The lanes of one cluster, `G`.
    cluster: usize,
    /// The channels one lane owns.
    run: usize,
    clusters: usize,
    /// The split grid of a split-KV schedule.
    grid: Option<SplitGrid>,
    hkv: usize,
    /// The additive mask's head planes: 1, or one per query head.
    mask_heads: usize,
    /// The key channels the shared part holds, and the channels each head's own part holds.
    shared_dim: usize,
    head_dim: usize,
    /// The words of one `[o (dv), m, l]` partial-state slab in global SplitKv scratch.
    slab: usize,
    /// Heads merged per LDS pass through `O_LDS_ARRAY` (`[clusters][head_batch][dv]`).
    head_batch: usize,
    /// Every lane of a cluster lies inside `dk` (`cluster * run <= dk`).
    all_key_live: bool,
    /// Every lane of a cluster lies inside `dv` (`cluster * run <= dv`).
    all_value_live: bool,
}

impl<'a> Extents<'a> {
    fn of(spec: &'a AttentionSpec) -> Self {
        let AttentionSpec {
            hq,
            n_rep,
            dk,
            dv,
            key,
            mask: mask_kind,
            schedule,
            ..
        } = *spec;
        let (lanes, walk, grid) = match schedule {
            AttentionSchedule::Streaming { lanes, walk } => (lanes, walk, None),
            AttentionSchedule::SplitKv {
                lanes,
                splits,
                min_units,
                walk,
            } => (lanes, walk, Some(SplitGrid { splits, min_units })),
            AttentionSchedule::Tiled { .. } => unreachable!("the tiled schedule has its own body"),
        };
        let KeyWalk { cluster, run } = walk;
        let clusters = lanes / cluster;
        let mask_heads = match mask_kind {
            MaskKind::Broadcast | MaskKind::Causal { .. } | MaskKind::Blocks { .. } => 1,
            MaskKind::PerHead => hq,
        };
        let shared_dim = match key {
            KeyLayout::Single | KeyLayout::Paged { .. } => 0,
            KeyLayout::Split { shared_dim } => shared_dim,
        };
        Self {
            spec,
            lanes,
            cluster,
            run,
            clusters,
            grid,
            hkv: hq / n_rep,
            mask_heads,
            shared_dim,
            head_dim: dk - shared_dim,
            slab: dv + 2,
            head_batch: clustered_head_batch(clusters, n_rep, dv),
            all_key_live: cluster * run <= dk,
            all_value_live: cluster * run <= dv,
        }
    }
}

/// The body's operand parameters.
#[derive(Clone, Copy)]
struct Params {
    q: Local,
    k: Local,
    v: Local,
    /// The additive mask, the query positions, or the selected block ids (the query positions then follow).
    mask: Local,
    /// The shared part of a split key.
    k_shared: Option<Local>,
    /// A paged key's block table and its block length.
    read: Option<(Local, usize)>,
    /// The live key lengths of a live bound.
    len: Option<Local>,
    sinks: Option<Local>,
    out: Local,
}

/// The parameter declarations of the body `spec` describes, in order, and where each operand sits.
fn declare_params(spec: &AttentionSpec) -> (Vec<LocalDecl>, Params) {
    let AttentionSpec {
        key,
        mask: mask_kind,
        bound,
        sink,
        kv,
        ..
    } = *spec;
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false), // 1 q
        kv.param(),                  // 2 k
        kv.param(),                  // 3 v
    ];
    // 4 the additive mask, the query positions, or the selected block ids and the query positions (5)
    match mask_kind {
        MaskKind::Broadcast | MaskKind::PerHead => params.push(ld(slice_f32(false), false)),
        MaskKind::Causal { .. } => params.push(ld(slice_dtype(Ty::I32, false), false)),
        MaskKind::Blocks { .. } => {
            params.push(ld(slice_dtype(Ty::I32, false), false));
            params.push(ld(slice_dtype(Ty::I32, false), false));
        }
    }
    let mut next_param = |decl| {
        params.push(decl);
        Local {
            index: params.len() as u32 - 1,
        }
    };
    let k_shared = match key {
        KeyLayout::Single | KeyLayout::Paged { .. } => None,
        KeyLayout::Split { .. } => Some(next_param(kv.param())),
    };
    let read = match key {
        KeyLayout::Single | KeyLayout::Split { .. } => None,
        KeyLayout::Paged { block } => Some((
            next_param(ld(slice_dtype(Ty::I32, false), false)),
            block.get(),
        )),
    };
    let len = match bound {
        KeyBound::Static => None,
        KeyBound::Live => Some(next_param(ld(slice_dtype(Ty::I32, false), false))),
    };
    let sinks = sink.param().map(&mut next_param);
    let out = next_param(ld(slice_f32(true), true));
    let operands = Params {
        q: Local { index: 1 },
        k: Local { index: 2 },
        v: Local { index: 3 },
        mask: Local { index: 4 },
        k_shared,
        read,
        len,
        sinks,
        out,
    };
    (params, operands)
}

/// The row group a workgroup serves.
#[derive(Clone, Copy)]
struct RowCoords {
    /// The batch row.
    b: Local,
    /// The query row.
    i: Local,
    kv_head: Local,
    /// The first query head of the group.
    first_head: Local,
    /// The `(batch, kv head)` row.
    kv_row: Local,
    /// The query's index among the `B * Lq` of the selection operands.
    qrow: Local,
}

/// Split the row group `unit = (b * hkv + kv_head) * lq + i` into its coordinates.
fn emit_row_coords(c: &mut Cfg, extents: &Extents<'_>, unit: Local) -> RowCoords {
    let AttentionSpec { n_rep, lq, .. } = *extents.spec;
    let hkv = extents.hkv;
    let i = uc(c, BinOp::Rem, unit, lq);
    let by_group = uc(c, BinOp::Div, unit, lq);
    let kv_head = uc(c, BinOp::Rem, by_group, hkv);
    let b = uc(c, BinOp::Div, by_group, hkv);
    let first_head = uc(c, BinOp::Mul, kv_head, n_rep);
    let kv_row = {
        let by_batch = uc(c, BinOp::Mul, b, hkv);
        ubin(c, BinOp::Add, by_batch, kv_head)
    };
    let qrow = {
        let by_batch = uc(c, BinOp::Mul, b, lq);
        ubin(c, BinOp::Add, by_batch, i)
    };
    RowCoords {
        b,
        i,
        kv_head,
        first_head,
        kv_row,
        qrow,
    }
}

/// A lane's place in its cluster, and the runs it owns.
#[derive(Clone, Copy)]
struct LaneRuns {
    lane: Local,
    cluster_id: Local,
    /// The lane's index within its cluster.
    j: Local,
    /// The first key and value channel of the lane's runs.
    key_start: Local,
    value_start: Local,
    /// Whether the lane's key and value runs lie inside the head.
    key_live: Local,
    value_live: Local,
}

fn emit_lane_runs(c: &mut Cfg, extents: &Extents<'_>, lane: Local) -> LaneRuns {
    let AttentionSpec { dk, dv, .. } = *extents.spec;
    let Extents { cluster, run, .. } = *extents;
    let cluster_id = uc(c, BinOp::Div, lane, cluster);
    let j = uc(c, BinOp::Rem, lane, cluster);
    let key_start = uc(c, BinOp::Mul, j, run);
    let value_start = uc(c, BinOp::Mul, j, run);
    // A lane past the head width (the cluster is wider than the head needs) holds zeros.
    let key_live = c.bin(Ty::Bool, BinOp::Lt, local_op(key_start), cu(dk));
    let value_live = c.bin(Ty::Bool, BinOp::Lt, local_op(value_start), cu(dv));
    LaneRuns {
        lane,
        cluster_id,
        j,
        key_start,
        value_start,
        key_live,
        value_live,
    }
}

/// The group's heads, `h = kv_head * n_rep + r`, whose rows follow each other `lq` apart: each loads the lane's
/// run of its query and starts with empty softmax state.
fn emit_heads(
    c: &mut Cfg,
    extents: &Extents<'_>,
    params: &Params,
    coords: RowCoords,
    runs: LaneRuns,
) -> Vec<Head> {
    let AttentionSpec {
        hq,
        n_rep,
        lq,
        lk,
        dk,
        mask: mask_kind,
        ..
    } = *extents.spec;
    let Extents {
        run, mask_heads, ..
    } = *extents;
    let RowCoords {
        b, i, first_head, ..
    } = coords;
    let LaneRuns {
        key_start,
        key_live,
        ..
    } = runs;
    let q = params.q;
    (0..n_rep)
        .map(|r| {
            let index = uc(c, BinOp::Add, first_head, r);
            let row = {
                let by_batch = uc(c, BinOp::Mul, b, hq);
                let by_head = ubin(c, BinOp::Add, by_batch, index);
                let by_row = uc(c, BinOp::Mul, by_head, lq);
                ubin(c, BinOp::Add, by_row, i)
            };
            // Where this row's additive mask starts; the other masks have no tensor to index.
            let mask_base = match mask_kind {
                MaskKind::Broadcast | MaskKind::PerHead => {
                    let plane = match mask_kind {
                        MaskKind::PerHead => {
                            let by_batch = uc(c, BinOp::Mul, b, mask_heads);
                            ubin(c, BinOp::Add, by_batch, index)
                        }
                        _ => uc(c, BinOp::Mul, b, mask_heads),
                    };
                    let plane_start = uc(c, BinOp::Mul, plane, lq * lk);
                    let row_start = uc(c, BinOp::Mul, i, lk);
                    Some(ubin(c, BinOp::Add, plane_start, row_start))
                }
                MaskKind::Causal { .. } | MaskKind::Blocks { .. } => None,
            };
            let q_run = if extents.all_key_live {
                let at = {
                    let base = uc(c, BinOp::Mul, row, dk);
                    ubin(c, BinOp::Add, base, key_start)
                };
                read_run_vec(c, KvLane::F32, q, at, run)
            } else {
                let q_run: Vec<Local> = (0..run).map(|_| zero(c)).collect();
                c.if_then(key_live, |c| {
                    let at = {
                        let base = uc(c, BinOp::Mul, row, dk);
                        ubin(c, BinOp::Add, base, key_start)
                    };
                    load_run(c, KvLane::F32, q, at, &q_run);
                });
                q_run
            };
            Head {
                index,
                row,
                mask_base,
                q: q_run,
                m: c.var(Ty::F32, Rvalue::Use(f32c(f32::NEG_INFINITY))),
                l: zero(c),
                o: (0..run).map(|_| zero(c)).collect(),
            }
        })
        .collect()
}

/// Where the row's keys and values start. A dense key's rows start at its `(batch, head)` plane; a paged key has
/// no plane: its block table starts at the batch row and the pool row of key `t` comes from the slot its block
/// names.
fn emit_key_rows(
    c: &mut Cfg,
    extents: &Extents<'_>,
    params: &Params,
    coords: RowCoords,
) -> KeyRows {
    let AttentionSpec { lk, dv, .. } = *extents.spec;
    let Extents {
        shared_dim,
        head_dim,
        ..
    } = *extents;
    let RowCoords { b, kv_row, .. } = coords;
    match params.read {
        None => KeyRows::Dense {
            k: uc(c, BinOp::Mul, kv_row, lk * head_dim),
            shared: uc(c, BinOp::Mul, b, lk * shared_dim),
            v: uc(c, BinOp::Mul, kv_row, lk * dv),
        },
        Some((read, block)) => KeyRows::Paged {
            read,
            read_base: uc(c, BinOp::Mul, b, lk / block),
            block,
        },
    }
}

/// The keys the row may visit end here: all of them, or the first `len[b]` clamped into `0..=lk`. A negative
/// length is a zero bound (the signed compare comes before the unsigned cast), a length past `lk` is `lk`.
fn emit_key_end(c: &mut Cfg, extents: &Extents<'_>, params: &Params, coords: RowCoords) -> Operand {
    let spec = extents.spec;
    let lk = spec.lk;
    let b = coords.b;
    match params.len {
        None => cu(spec.candidates()),
        Some(len) => {
            let raw = c.let_(Ty::I32, Rvalue::Use(copy(elem(len, b))));
            let end = c.var(Ty::Usize, Rvalue::Use(cu(0)));
            let non_negative = c.bin(
                Ty::Bool,
                BinOp::Ge,
                local_op(raw),
                Operand::Const(Constant::I32(0)),
            );
            c.if_then(non_negative, |c| {
                let widened = c.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: local_op(raw),
                    },
                );
                c.assign(Place::local(end), Rvalue::Use(local_op(widened)));
            });
            let past_end = c.bin(Ty::Bool, BinOp::Gt, local_op(end), cu(lk));
            c.if_then(past_end, |c| {
                c.assign(Place::local(end), Rvalue::Use(cu(lk)));
            });
            local_op(end)
        }
    }
}

/// The range `[lo, hi)` of steps the row visits. A causal row walks only the keys it can see: it ends at its
/// position and starts at its window's first key.
fn emit_visited_range(
    c: &mut Cfg,
    extents: &Extents<'_>,
    params: &Params,
    coords: RowCoords,
    key_end: Operand,
) -> (Local, Local) {
    let (mask, qrow) = (params.mask, coords.qrow);
    match extents.spec.mask {
        MaskKind::Causal { window } => {
            let raw = c.let_(Ty::I32, Rvalue::Use(copy(elem(mask, qrow))));
            // The position as an index; a negative one (a padded query) is 0.
            let position = c.var(Ty::Usize, Rvalue::Use(cu(0)));
            let non_negative = c.bin(
                Ty::Bool,
                BinOp::Ge,
                local_op(raw),
                Operand::Const(Constant::I32(0)),
            );
            c.if_then(non_negative, |c| {
                let widened = c.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: local_op(raw),
                    },
                );
                c.assign(Place::local(position), Rvalue::Use(local_op(widened)));
            });
            let visible_end = uc(c, BinOp::Add, position, 1);
            let hi = c.var(Ty::Usize, Rvalue::Use(key_end));
            let shorter = c.bin(Ty::Bool, BinOp::Lt, local_op(visible_end), local_op(hi));
            c.if_then(shorter, |c| {
                c.assign(Place::local(hi), Rvalue::Use(local_op(visible_end)));
            });
            // The window's first key is `visible_end - window`, or 0.
            let lo = c.var(Ty::Usize, Rvalue::Use(cu(0)));
            if let Some(window) = window {
                let past_window = c.bin(Ty::Bool, BinOp::Gt, local_op(visible_end), cu(window));
                c.if_then(past_window, |c| {
                    let window_start = uc(c, BinOp::Sub, visible_end, window);
                    c.assign(Place::local(lo), Rvalue::Use(local_op(window_start)));
                });
            }
            (lo, hi)
        }
        MaskKind::Broadcast | MaskKind::PerHead | MaskKind::Blocks { .. } => (
            c.var(Ty::Usize, Rvalue::Use(cu(0))),
            c.var(Ty::Usize, Rvalue::Use(key_end)),
        ),
    }
}

/// One workgroup's keys `[begin, end)`: the whole visited range, or its split's share of it. A split with no
/// share (`active` shares cover the range) returns without a key, a partial or a barrier.
fn emit_share(
    c: &mut Cfg,
    grid: Option<SplitGrid>,
    split: Option<Local>,
    (lo, hi): (Local, Local),
    clusters: usize,
) -> (Local, Local, Option<Share>) {
    match (grid, split) {
        (Some(grid), Some(split)) => {
            let (active, per) = split_shares(c, lo, hi, grid, clusters);
            let live = c.bin(Ty::Bool, BinOp::Lt, local_op(split), local_op(active));
            let skipped = ubin(c, BinOp::Mul, split, per);
            let begin = ubin(c, BinOp::Add, lo, skipped);
            let share_end = ubin(c, BinOp::Add, begin, per);
            let end = c.var(Ty::Usize, Rvalue::Use(local_op(hi)));
            let shorter = c.bin(Ty::Bool, BinOp::Lt, local_op(share_end), local_op(end));
            c.if_then(shorter, |c| {
                c.assign(Place::local(end), Rvalue::Use(local_op(share_end)));
            });
            (begin, end, Some(Share { live, active }))
        }
        _ => (lo, hi, None),
    }
}

/// What one workgroup's walk reads: its row, its lane's runs, the group's heads and the keys it visits.
struct Walk<'a> {
    extents: Extents<'a>,
    params: Params,
    row: RowCoords,
    runs: LaneRuns,
    heads: Vec<Head>,
    rows_of: KeyRows,
    /// The split the workgroup serves under a split-KV schedule.
    split: Option<Local>,
    begin: Local,
    end: Local,
    split_share: Option<Share>,
}

/// Seed each head's state with its sink logit and unit mass, in the one cluster of the one workgroup of the row
/// that holds the sink.
fn emit_sink(c: &mut Cfg, walk: &Walk<'_>, sink: AttentionSink, sinks: Local) {
    let cluster_id = walk.runs.cluster_id;
    let holds_sink = {
        let first_cluster = c.bin(Ty::Bool, BinOp::Eq, local_op(cluster_id), cu(0));
        match walk.split {
            None => first_cluster,
            Some(split) => {
                let first_split = c.bin(Ty::Bool, BinOp::Eq, local_op(split), cu(0));
                c.both(first_cluster, first_split)
            }
        }
    };
    c.if_then(holds_sink, |c| {
        for head in &walk.heads {
            let logit = c.emit(|e| sink.read(e, sinks, head.index));
            set(c, head.m, logit);
            c.assign(Place::local(head.l), Rvalue::Use(f32c(1.0)));
        }
    });
}

/// The key walk: each step, the workgroup's clusters take one key each. The trip count is the same for every
/// lane of the workgroup: the steps of `clusters` keys the range takes.
///
/// When every lane of a cluster covers active channels (`all_key_live && all_value_live`), the contiguous key
/// masks (`Broadcast`, `PerHead`, `Causal`) run the full `clusters`-wide steps in unbranched 2-step pairs first
/// so all four `K`/`V` vector loads issue back-to-back without per-load `exec` masking, share one interleaved
/// subgroup butterfly, and amortize online-softmax rescaling across the pair; any single odd full step and the at
/// most one ragged tail step follow.
fn emit_key_loop(c: &mut Cfg, walk: &Walk<'_>) {
    let clusters = walk.extents.clusters;
    let span = steps_between(c, walk.begin, walk.end);
    let steps = {
        let padded = uc(c, BinOp::Add, span, clusters - 1);
        uc(c, BinOp::Div, padded, clusters)
    };
    let unbranched_full = !matches!(walk.extents.spec.mask, MaskKind::Blocks { .. })
        && walk.extents.all_key_live
        && walk.extents.all_value_live
        && walk.params.k_shared.is_none();
    if !unbranched_full {
        count_to(c, cu(0), local_op(steps), 1, |c, step| {
            emit_guarded_key_step(c, walk, step);
        });
        return;
    }

    let full_steps = uc(c, BinOp::Div, span, clusters);
    let full_pairs = uc(c, BinOp::Div, full_steps, 2);
    count_to(c, cu(0), local_op(full_pairs), 1, |c, pair| {
        let step0 = uc(c, BinOp::Mul, pair, 2);
        let t0 = emit_full_step_key(c, walk, step0);
        let t1 = uc(c, BinOp::Add, t0, clusters);
        let kv0 = emit_unbranched_kv_runs(c, walk, t0);
        let kv1 = emit_unbranched_kv_runs(c, walk, t1);
        let mut dots = emit_partial_dots(c, walk, &kv0.key_run);
        let dots1 = emit_partial_dots(c, walk, &kv1.key_run);
        dots.extend(dots1);
        emit_butterfly(c, walk.extents.cluster, &dots);
        let (dots0, dots1) = dots.split_at(walk.heads.len());
        for ((head, &dot0), &dot1) in walk.heads.iter().zip(dots0).zip(dots1) {
            emit_softmax_pair(
                c,
                walk,
                head,
                (dot0, t0, &kv0.value_run),
                (dot1, t1, &kv1.value_run),
            );
        }
    });

    let odd_step = uc(c, BinOp::Mul, full_pairs, 2);
    let has_odd = c.bin(
        Ty::Bool,
        BinOp::Lt,
        local_op(odd_step),
        local_op(full_steps),
    );
    c.if_then(has_odd, |c| {
        let t = emit_full_step_key(c, walk, odd_step);
        let kv = emit_unbranched_kv_runs(c, walk, t);
        let dots = emit_partial_dots(c, walk, &kv.key_run);
        emit_butterfly(c, walk.extents.cluster, &dots);
        for (head, &dot) in walk.heads.iter().zip(&dots) {
            let s = emit_raw_score(c, walk, head, dot, t);
            emit_fold_score(c, head, s, &kv.value_run);
        }
    });

    let has_tail = c.bin(Ty::Bool, BinOp::Lt, local_op(full_steps), local_op(steps));
    c.if_then(has_tail, |c| {
        emit_guarded_key_step(c, walk, full_steps);
    });
}

fn emit_guarded_key_step(c: &mut Cfg, walk: &Walk<'_>, step: Local) {
    let key = emit_candidate(c, walk, step);
    let rows = emit_key_addresses(c, walk, key.key);
    let loaded = emit_key_value_runs(c, walk, key, rows);
    let parts = emit_partial_dots(c, walk, &loaded.key_run);
    emit_butterfly(c, walk.extents.cluster, &parts);
    for (head, &dot) in walk.heads.iter().zip(&parts) {
        emit_softmax_step(c, walk, head, dot, key, &loaded.value_run);
    }
}

fn emit_full_step_key(c: &mut Cfg, walk: &Walk<'_>, step: Local) -> Local {
    let by_step = uc(c, BinOp::Mul, step, walk.extents.clusters);
    let offset = ubin(c, BinOp::Add, by_step, walk.runs.cluster_id);
    ubin(c, BinOp::Add, walk.begin, offset)
}

fn emit_unbranched_kv_runs(c: &mut Cfg, walk: &Walk<'_>, t: Local) -> LoadedRuns {
    let kv = walk.extents.spec.kv;
    let run = walk.extents.run;
    let (key_row, value_row) = emit_key_addresses(c, walk, t);
    let k_start = ubin(c, BinOp::Add, key_row, walk.runs.key_start);
    let v_start = ubin(c, BinOp::Add, value_row, walk.runs.value_start);
    let key_run = read_run_vec(c, kv, walk.params.k, k_start, run);
    let value_run = read_run_vec(c, kv, walk.params.v, v_start, run);
    LoadedRuns { key_run, value_run }
}

/// This cluster's key of step `step`: position `at` of the range, readable when it is inside it.
fn emit_candidate(c: &mut Cfg, walk: &Walk<'_>, step: Local) -> Candidate {
    let lk = walk.extents.spec.lk;
    let Extents { clusters, .. } = walk.extents;
    let LaneRuns { cluster_id, .. } = walk.runs;
    let (begin, end, qrow) = (walk.begin, walk.end, walk.row.qrow);
    let at = {
        let by_step = uc(c, BinOp::Mul, step, clusters);
        let offset = ubin(c, BinOp::Add, by_step, cluster_id);
        ubin(c, BinOp::Add, begin, offset)
    };
    let in_walk = c.bin(Ty::Bool, BinOp::Lt, local_op(at), local_op(end));
    let (valid, t) = match walk.extents.spec.mask {
        MaskKind::Blocks { ratio, k, .. } => {
            let ids = Local { index: 4 };
            let pos = Local { index: 5 };
            // A cluster past the range resolves the range's first candidate, whose key is discarded.
            let candidate =
                crate::block_top_k::select(c, Ty::Usize, in_walk, local_op(at), local_op(begin));
            let head = block_candidate(c, ids, pos, qrow, (k, ratio, lk), candidate);
            let valid = c.both(in_walk, head.valid);
            let t = crate::block_top_k::select(c, Ty::Usize, valid, local_op(head.key), cu(0));
            (valid, t)
        }
        MaskKind::Broadcast | MaskKind::PerHead | MaskKind::Causal { .. } => {
            // The range's first key is in the buffers whenever the range has a step.
            let t =
                crate::block_top_k::select(c, Ty::Usize, in_walk, local_op(at), local_op(begin));
            (in_walk, t)
        }
    };
    Candidate { key: t, valid }
}

/// The rows of key `t` and of its value in their operands: dense rows follow the plane, a paged key's operands
/// share the pool row `slot * hkv + kv_head`.
fn emit_key_addresses(c: &mut Cfg, walk: &Walk<'_>, t: Local) -> (Local, Local) {
    let dv = walk.extents.spec.dv;
    let Extents { hkv, head_dim, .. } = walk.extents;
    let kv_head = walk.row.kv_head;
    match walk.rows_of {
        KeyRows::Dense { k, v, .. } => {
            let key = uc(c, BinOp::Mul, t, head_dim);
            let value = uc(c, BinOp::Mul, t, dv);
            (ubin(c, BinOp::Add, k, key), ubin(c, BinOp::Add, v, value))
        }
        KeyRows::Paged {
            read,
            read_base,
            block,
        } => {
            let entry = uc(c, BinOp::Div, t, block);
            let at = ubin(c, BinOp::Add, read_base, entry);
            let word = c.let_(Ty::I32, Rvalue::Use(copy(elem(read, at))));
            let block_id = c.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: local_op(word),
                },
            );
            let first = uc(c, BinOp::Mul, block_id, block);
            let within = uc(c, BinOp::Rem, t, block);
            let slot = ubin(c, BinOp::Add, first, within);
            let by_slot = uc(c, BinOp::Mul, slot, hkv);
            let pool_row = ubin(c, BinOp::Add, by_slot, kv_head);
            (
                uc(c, BinOp::Mul, pool_row, head_dim),
                uc(c, BinOp::Mul, pool_row, dv),
            )
        }
    }
}

/// The lane's runs of one key and its value.
struct LoadedRuns {
    key_run: Vec<Local>,
    value_run: Vec<Local>,
}

/// Load the key's and the value's runs, once for every head of the group, by the lanes whose cluster has a key
/// this step and whose run is inside the head: a cluster past the range reads nothing, and its zeros score `-inf`.
/// A split key's run lies in one of its two parts (`validate` takes the run width dividing both).
fn emit_key_value_runs(
    c: &mut Cfg,
    walk: &Walk<'_>,
    candidate: Candidate,
    (key_row, value_row): (Local, Local),
) -> LoadedRuns {
    let Candidate { key: t, valid } = candidate;
    let kv = walk.extents.spec.kv;
    let Extents {
        run,
        shared_dim,
        head_dim,
        ..
    } = walk.extents;
    let LaneRuns {
        key_start,
        value_start,
        key_live,
        value_live,
        ..
    } = walk.runs;
    let Params { k, v, k_shared, .. } = walk.params;
    let rows_of = walk.rows_of;
    let key_run: Vec<Local> = (0..run).map(|_| zero(c)).collect();
    let value_run: Vec<Local> = (0..run).map(|_| zero(c)).collect();
    let load_key = c.both(valid, key_live);
    match (k_shared, rows_of) {
        (Some(k_shared), KeyRows::Dense { shared, .. }) => {
            let in_own = c.bin(Ty::Bool, BinOp::Lt, local_op(key_start), cu(head_dim));
            let load_own = c.both(load_key, in_own);
            c.if_then(load_own, |c| {
                let start = ubin(c, BinOp::Add, key_row, key_start);
                load_run(c, kv, k, start, &key_run);
            });
            let past_own = c.bin(Ty::Bool, BinOp::Ge, local_op(key_start), cu(head_dim));
            let load_shared = c.both(load_key, past_own);
            c.if_then(load_shared, |c| {
                let shared_row = {
                    let by_key = uc(c, BinOp::Mul, t, shared_dim);
                    ubin(c, BinOp::Add, shared, by_key)
                };
                let within = uc(c, BinOp::Sub, key_start, head_dim);
                let start = ubin(c, BinOp::Add, shared_row, within);
                load_run(c, kv, k_shared, start, &key_run);
            });
        }
        _ => c.if_then(load_key, |c| {
            let start = ubin(c, BinOp::Add, key_row, key_start);
            load_run(c, kv, k, start, &key_run);
        }),
    }
    let load_value = c.both(valid, value_live);
    c.if_then(load_value, |c| {
        let start = ubin(c, BinOp::Add, value_row, value_start);
        load_run(c, kv, v, start, &value_run);
    });
    LoadedRuns { key_run, value_run }
}

/// Each head's partial dot product over the lane's run, channels ascending.
fn emit_partial_dots(c: &mut Cfg, walk: &Walk<'_>, key_run: &[Local]) -> Vec<Local> {
    walk.heads
        .iter()
        .map(|head| {
            let mut pairs = head.q.iter().zip(key_run);
            let (&q0, &k0) = pairs.next().expect("validate checks run >= 1");
            let first = fbin(c, BinOp::Mul, q0, k0);
            let part = c.var(Ty::F32, Rvalue::Use(local_op(first)));
            for (&qv, &kk) in pairs {
                let sum = c.let_(
                    Ty::F32,
                    Rvalue::MulAdd(local_op(qv), local_op(kk), local_op(part)),
                );
                set(c, part, sum);
            }
            part
        })
        .collect()
}

/// The xor butterfly over the cluster's `cluster` lanes, every head interleaved: after the last round all of them
/// hold the same bits.
fn emit_butterfly(c: &mut Cfg, cluster: usize, parts: &[Local]) {
    let mut distance = cluster / 2;
    while distance > 0 {
        for &part in parts {
            let partner = c.let_(
                Ty::F32,
                Rvalue::SubgroupShuffleXor {
                    value: local_op(part),
                    mask: distance as u32,
                },
            );
            let sum = fbin(c, BinOp::Add, part, partner);
            set(c, part, sum);
        }
        distance /= 2;
    }
}

/// Transform the cluster's dot product `dot` for key `t` into a score, adding any additive mask element.
fn emit_raw_score(c: &mut Cfg, walk: &Walk<'_>, head: &Head, dot: Local, t: Local) -> Local {
    let AttentionSpec {
        score,
        mask: mask_kind,
        ..
    } = *walk.extents.spec;
    let mask = walk.params.mask;
    let s = score_of(c, score, dot);
    // A block-selected or causal row visits only keys it can see, so there is no mask to add.
    match (mask_kind, head.mask_base) {
        (MaskKind::Broadcast | MaskKind::PerHead, Some(mask_base)) => {
            let mi = ubin(c, BinOp::Add, mask_base, t);
            let mask_value = c.let_(Ty::F32, Rvalue::Use(copy(elem(mask, mi))));
            fbin(c, BinOp::Add, s, mask_value)
        }
        _ => s,
    }
}

/// `exp(s - m)` when `s != -inf`, or `0.0` when `s == -inf` without forming `-inf - -inf`.
fn emit_safe_exp_below(c: &mut Cfg, s: Local, m: Local) -> Local {
    let seen = c.bin(Ty::Bool, BinOp::Ne, local_op(s), f32c(f32::NEG_INFINITY));
    let safe_s = crate::block_top_k::select(c, Ty::F32, seen, local_op(s), f32c(0.0));
    let safe_m = crate::block_top_k::select(c, Ty::F32, seen, local_op(m), f32c(0.0));
    let below = fbin(c, BinOp::Sub, safe_s, safe_m);
    let raw = exp(c, below);
    crate::block_top_k::select(c, Ty::F32, seen, local_op(raw), f32c(0.0))
}

/// Rescale `head`'s running `(l, o)` and advance `head.m` only when `m_new > head.m`; on steps where no
/// new maximum is found across the subgroup, both `exp(head.m - m_new)` and the `run + 1` rescale multiplies are
/// skipped completely.
fn emit_rescale_if_above(c: &mut Cfg, head: &Head, m_new: Local) {
    let above = c.bin(Ty::Bool, BinOp::Gt, local_op(m_new), local_op(head.m));
    c.if_then(above, |c| {
        let corr = emit_safe_exp_below(c, head.m, m_new);
        let decayed = fbin(c, BinOp::Mul, head.l, corr);
        set(c, head.l, decayed);
        for &o in &head.o {
            let rescaled = fbin(c, BinOp::Mul, o, corr);
            set(c, o, rescaled);
        }
        set(c, head.m, m_new);
    });
}

fn emit_fold_score(c: &mut Cfg, head: &Head, s: Local, value_run: &[Local]) {
    emit_rescale_if_above(c, head, s);
    let weight = emit_safe_exp_below(c, s, head.m);
    let l_next = fbin(c, BinOp::Add, head.l, weight);
    set(c, head.l, l_next);
    for (&o, &vv) in head.o.iter().zip(value_run) {
        let sum = c.let_(
            Ty::F32,
            Rvalue::MulAdd(local_op(weight), local_op(vv), local_op(o)),
        );
        set(c, o, sum);
    }
}

/// Fold two in-range keys into `head`'s running softmax together, sharing at most one rescale across the pair.
fn emit_softmax_pair(
    c: &mut Cfg,
    walk: &Walk<'_>,
    head: &Head,
    (dot0, t0, v0_run): (Local, Local, &[Local]),
    (dot1, t1, v1_run): (Local, Local, &[Local]),
) {
    let s0 = emit_raw_score(c, walk, head, dot0, t0);
    let s1 = emit_raw_score(c, walk, head, dot1, t1);
    let pair_max = fbin(c, BinOp::Max, s0, s1);
    emit_rescale_if_above(c, head, pair_max);
    let w0 = emit_safe_exp_below(c, s0, head.m);
    let w1 = emit_safe_exp_below(c, s1, head.m);
    let l_mid = fbin(c, BinOp::Add, head.l, w0);
    let l_next = fbin(c, BinOp::Add, l_mid, w1);
    set(c, head.l, l_next);
    for ((&o, &v0), &v1) in head.o.iter().zip(v0_run).zip(v1_run) {
        let mid = c.let_(
            Ty::F32,
            Rvalue::MulAdd(local_op(w0), local_op(v0), local_op(o)),
        );
        let next = c.let_(
            Ty::F32,
            Rvalue::MulAdd(local_op(w1), local_op(v1), local_op(mid)),
        );
        set(c, o, next);
    }
}

/// Fold key `candidate` into one head's running softmax: score it from the cluster's dot product `dot`, then
/// rescale, weigh and accumulate its value.
fn emit_softmax_step(
    c: &mut Cfg,
    walk: &Walk<'_>,
    head: &Head,
    dot: Local,
    candidate: Candidate,
    value_run: &[Local],
) {
    let Candidate { key: t, valid } = candidate;
    let raw = emit_raw_score(c, walk, head, dot, t);
    // A cluster whose key is past the range weighs nothing.
    let s = crate::block_top_k::select(c, Ty::F32, valid, local_op(raw), f32c(f32::NEG_INFINITY));
    emit_fold_score(c, head, s, value_run);
}

/// Publish each cluster's `(m, l)` metadata (identical on every lane of the cluster) for all `n_rep` heads
/// once into `ML_LDS_ARRAY` (`[clusters][n_rep][2]`).
fn emit_publish_ml(c: &mut Cfg, walk: &Walk<'_>) {
    let n_rep = walk.extents.spec.n_rep;
    let LaneRuns { cluster_id, j, .. } = walk.runs;
    let first_lane = c.bin(Ty::Bool, BinOp::Eq, local_op(j), cu(0));
    c.if_then(first_lane, |c| {
        let by_cluster = uc(c, BinOp::Mul, cluster_id, n_rep);
        for (r, head) in walk.heads.iter().enumerate() {
            let by_head = uc(c, BinOp::Add, by_cluster, r);
            let ml_base = uc(c, BinOp::Mul, by_head, 2);
            super::lds_write(c, ML_LDS_ARRAY, ml_base, local_op(head.m));
            let l_at = uc(c, BinOp::Add, ml_base, 1);
            super::lds_write(c, ML_LDS_ARRAY, l_at, local_op(head.l));
        }
    });
}

/// Publish the lane's accumulator runs for heads `batch` into `O_LDS_ARRAY` (`[clusters][head_batch][dv]`).
fn emit_publish_o_batch(c: &mut Cfg, walk: &Walk<'_>, batch: std::ops::Range<usize>) {
    let dv = walk.extents.spec.dv;
    let head_batch = walk.extents.head_batch;
    let LaneRuns {
        cluster_id,
        value_start,
        value_live,
        ..
    } = walk.runs;
    let write_o = |c: &mut Cfg| {
        let by_cluster = uc(c, BinOp::Mul, cluster_id, head_batch);
        for (slot, head) in walk.heads[batch.clone()].iter().enumerate() {
            let by_slot = uc(c, BinOp::Add, by_cluster, slot);
            let o_slab = uc(c, BinOp::Mul, by_slot, dv);
            let start = ubin(c, BinOp::Add, o_slab, value_start);
            for (channel, &o) in head.o.iter().enumerate() {
                let at = uc(c, BinOp::Add, start, channel);
                super::lds_write(c, O_LDS_ARRAY, at, local_op(o));
            }
        }
    };
    if walk.extents.all_value_live {
        write_o(c);
    } else {
        c.if_then(value_live, write_o);
    }
}

/// Merge the clusters for heads `batch`, reading `(m, l)` from `ML_LDS_ARRAY` (`[clusters][n_rep][2]`) and
/// `o` from `O_LDS_ARRAY` (`[clusters][head_batch][dv]`), and store each head's output or SplitKv partial.
fn emit_merge_batch(c: &mut Cfg, walk: &Walk<'_>, batch: std::ops::Range<usize>) {
    let spec = walk.extents.spec;
    let AttentionSpec { n_rep, lq, dv, .. } = *spec;
    let Extents {
        lanes,
        clusters,
        slab,
        head_batch,
        grid,
        ..
    } = walk.extents;
    let splits = grid.map(|grid| grid.splits);
    let (lane, split, share) = (walk.runs.lane, walk.split, walk.split_share);
    let out = walk.params.out;
    let first_row = walk.heads[0].row;
    let b0 = batch.start;
    let batch_len = batch.len();
    count(c, cu(0), batch_len, 1, |c, slot| {
        let r = if b0 == 0 {
            slot
        } else {
            uc(c, BinOp::Add, slot, b0)
        };
        let ml_of = |c: &mut Cfg, cl: Local| {
            let by_cluster = uc(c, BinOp::Mul, cl, n_rep);
            let by_head = ubin(c, BinOp::Add, by_cluster, r);
            uc(c, BinOp::Mul, by_head, 2)
        };
        let o_of = |c: &mut Cfg, cl: Local| {
            let by_cluster = uc(c, BinOp::Mul, cl, head_batch);
            let by_slot = ubin(c, BinOp::Add, by_cluster, slot);
            uc(c, BinOp::Mul, by_slot, dv)
        };
        let row = {
            let by_head = uc(c, BinOp::Mul, r, lq);
            ubin(c, BinOp::Add, first_row, by_head)
        };
        let out_base = match split {
            None => uc(c, BinOp::Mul, row, dv),
            Some(split) => {
                let partial = {
                    let first = uc(
                        c,
                        BinOp::Mul,
                        row,
                        splits.expect("a split schedule has splits"),
                    );
                    ubin(c, BinOp::Add, first, split)
                };
                uc(c, BinOp::Mul, partial, slab)
            }
        };
        let emit_store = |c: &mut Cfg,
                          channel: Local,
                          acc: Local,
                          big_m: Local,
                          denominator: Local| {
            let result = match split {
                None if matches!(spec.mask, MaskKind::Blocks { .. }) => {
                    let has_mass = c.bin(Ty::Bool, BinOp::Gt, local_op(denominator), f32c(0.0));
                    let safe_l = crate::block_top_k::select(
                        c,
                        Ty::F32,
                        has_mass,
                        local_op(denominator),
                        f32c(1.0),
                    );
                    let quotient = fbin(c, BinOp::Div, acc, safe_l);
                    crate::block_top_k::select(c, Ty::F32, has_mass, local_op(quotient), f32c(0.0))
                }
                None => fbin(c, BinOp::Div, acc, denominator),
                Some(_) => acc,
            };
            let oi = ubin(c, BinOp::Add, out_base, channel);
            c.assign(elem(out, oi), Rvalue::Use(local_op(result)));
            if let (Some(split), Some(grid), Some(Share { active, .. })) = (split, grid, share) {
                let first_channel = c.bin(Ty::Bool, BinOp::Eq, local_op(channel), cu(0));
                c.if_then(first_channel, |c| {
                    let m_at = uc(c, BinOp::Add, out_base, dv);
                    c.assign(elem(out, m_at), Rvalue::Use(local_op(big_m)));
                    let l_at = uc(c, BinOp::Add, out_base, dv + 1);
                    c.assign(elem(out, l_at), Rvalue::Use(local_op(denominator)));
                    let first_split = c.bin(Ty::Bool, BinOp::Eq, local_op(split), cu(0));
                    c.if_then(first_split, |c| {
                        let count_at = uc(c, BinOp::Add, row, spec.rows() * grid.splits * slab);
                        let published = c.let_(
                            Ty::F32,
                            Rvalue::Cast {
                                to: Ty::F32,
                                operand: local_op(active),
                            },
                        );
                        c.assign(elem(out, count_at), Rvalue::Use(local_op(published)));
                    });
                });
            }
        };

        if clusters <= 16 {
            let ml_starts: Vec<Local> = (0..clusters)
                .map(|cl| {
                    let cl_loc = c.usize_const(cl);
                    ml_of(c, cl_loc)
                })
                .collect();
            let o_starts: Vec<Local> = (0..clusters)
                .map(|cl| {
                    let cl_loc = c.usize_const(cl);
                    o_of(c, cl_loc)
                })
                .collect();
            let maxima: Vec<Local> = ml_starts
                .iter()
                .map(|&ml_base| super::lds_read(c, ML_LDS_ARRAY, ml_base))
                .collect();
            let mut big_m = maxima[0];
            for &m_cl in &maxima[1..] {
                big_m = fbin(c, BinOp::Max, big_m, m_cl);
            }
            let weights: Vec<Local> = maxima
                .iter()
                .map(|&m_cl| emit_safe_exp_below(c, m_cl, big_m))
                .collect();
            let denominator = zero(c);
            for (&ml_base, &w) in ml_starts.iter().zip(&weights) {
                let l_at = uc(c, BinOp::Add, ml_base, 1);
                let l_cl = super::lds_read(c, ML_LDS_ARRAY, l_at);
                let next = c.let_(
                    Ty::F32,
                    Rvalue::MulAdd(local_op(l_cl), local_op(w), local_op(denominator)),
                );
                set(c, denominator, next);
            }
            count(c, local_op(lane), dv, lanes, |c, channel| {
                let acc = zero(c);
                for (&o_base, &w) in o_starts.iter().zip(&weights) {
                    let o_at = ubin(c, BinOp::Add, o_base, channel);
                    let o_cl = super::lds_read(c, O_LDS_ARRAY, o_at);
                    let next = c.let_(
                        Ty::F32,
                        Rvalue::MulAdd(local_op(o_cl), local_op(w), local_op(acc)),
                    );
                    set(c, acc, next);
                }
                emit_store(c, channel, acc, big_m, denominator);
            });
        } else {
            let big_m = c.var(Ty::F32, Rvalue::Use(f32c(f32::NEG_INFINITY)));
            count(c, cu(0), clusters, 1, |c, cl| {
                let ml_base = ml_of(c, cl);
                let m_cl = super::lds_read(c, ML_LDS_ARRAY, ml_base);
                let next = fbin(c, BinOp::Max, big_m, m_cl);
                set(c, big_m, next);
            });
            let denominator = zero(c);
            count(c, cu(0), clusters, 1, |c, cl| {
                let ml_base = ml_of(c, cl);
                let m_cl = super::lds_read(c, ML_LDS_ARRAY, ml_base);
                let w = emit_safe_exp_below(c, m_cl, big_m);
                let l_at = uc(c, BinOp::Add, ml_base, 1);
                let l_cl = super::lds_read(c, ML_LDS_ARRAY, l_at);
                let next = c.let_(
                    Ty::F32,
                    Rvalue::MulAdd(local_op(l_cl), local_op(w), local_op(denominator)),
                );
                set(c, denominator, next);
            });
            count(c, local_op(lane), dv, lanes, |c, channel| {
                let acc = zero(c);
                count(c, cu(0), clusters, 1, |c, cl| {
                    let ml_base = ml_of(c, cl);
                    let m_cl = super::lds_read(c, ML_LDS_ARRAY, ml_base);
                    let w = emit_safe_exp_below(c, m_cl, big_m);
                    let o_base = o_of(c, cl);
                    let o_at = ubin(c, BinOp::Add, o_base, channel);
                    let o_cl = super::lds_read(c, O_LDS_ARRAY, o_at);
                    let next = c.let_(
                        Ty::F32,
                        Rvalue::MulAdd(local_op(o_cl), local_op(w), local_op(acc)),
                    );
                    set(c, acc, next);
                });
                emit_store(c, channel, acc, big_m, denominator);
            });
        }
    });
}
