//! Overlapped `StagePipeline::DoubleAsync` `K`/`V` async ring and subgroup-shuffle register online-softmax
//! pipelines for [`crate::AttentionSchedule::Tiled`].

use poot_graph_ir::OperandPrecision;
use poot_kernel_ir::{BinOp, Constant, Local, MathOp, Operand, Place, Rvalue, Statement, Ty, UnOp};
use poot_target::RoundingConversions;

use super::layout::{
    ALPHA_ARRAY, FRAGMENT_PAD, KV_ARRAY, L_ARRAY, M_ARRAY, NEW_M_ARRAY, QTile, RED_ARRAY,
    TiledLayout, async_k_copy_width,
};
use super::{
    BlockKeys, BlockSelection, BlockWalk, KeyOperands, StageKeys, TileRows, count_to,
    emit_block_has_any, emit_hide_unseen, emit_populate_candidates, emit_rescale_output,
    emit_stage_and_score_keys, emit_stage_value_chunk, f32c, op, product, product_offset, rescale,
    resolve_candidate, running_max, select, un, uu,
};
use crate::attention::{AttentionSink, AttentionSpec, count, emit_score};
use crate::data_movement::Cfg;
use crate::emit::{Emit, bin, cu};
use crate::helpers::elem;
use crate::microtile::{Acc, Elements, Geometry, MicroTile, RowValues, Staged, StagedMajor};

/// Per-lane register state `(m, l)` for Split-Q `Declared` fragment schedules (`TiledLayout::warp_row_softmax`),
/// where each wave independently owns disjoint query rows across all key and output columns (`waves_n == 1`).
pub(super) struct WarpSoftmaxState {
    m: Vec<Local>,
    l: Vec<Local>,
}

impl WarpSoftmaxState {
    /// Initialize one `(m, l)` register pair per row owned by this lane in `gs` (`gs.rows` matches `go.rows`
    /// identically when `score.lanes_n == 1 && out.lanes_n == 1`).
    pub(super) fn init(
        c: &mut Cfg,
        gs: &Geometry,
        tile: TileRows,
        sink: AttentionSink,
        sinks: Option<Local>,
    ) -> Self {
        let rows = c.emit(|e| {
            let mut coords = Vec::new();
            let _ = gs.row_values(e, |_, row| {
                coords.push(row);
                row
            });
            coords
        });
        let mut m = Vec::with_capacity(rows.len());
        let mut l = Vec::with_capacity(rows.len());
        for row in rows {
            let (m_init, l_init) = match sinks {
                None => (f32c(f32::NEG_INFINITY), f32c(0.0)),
                Some(sinks_buf) => {
                    let logit = c.emit(|e| {
                        let h = tile.head(e, row);
                        sink.read(e, sinks_buf, h)
                    });
                    (op(logit), f32c(1.0))
                }
            };
            m.push(c.var(Ty::F32, Rvalue::Use(m_init)));
            l.push(c.var(Ty::F32, Rvalue::Use(l_init)));
        }
        Self { m, l }
    }

    /// Per-owned-row output normalization factor `1.0 / l` (or `0.0` when `selected && !(l > 0.0)`).
    pub(super) fn inv_sums(&self, e: &mut Emit, go: &Geometry, selected: bool) -> RowValues {
        let mut idx = 0usize;
        go.row_values(e, |e, _| {
            let l_var = self.l[idx];
            idx += 1;
            let l = e.let_(Ty::F32, Rvalue::Use(op(l_var)));
            row_inv_sum(e, l, selected)
        })
    }
}

/// Clamp `-inf` row maximum to `0.0` once per row so `exp(s - m_safe)` evaluates `exp(-inf - 0.0) = 0.0`
/// without any per-element `s == -inf` comparison or select.
pub(super) fn safe_max(e: &mut Emit, m: Local) -> Local {
    let empty = bin(e, Ty::Bool, BinOp::Eq, op(m), f32c(f32::NEG_INFINITY));
    select(e, Ty::F32, empty, f32c(0.0), op(m))
}

/// `exp(s - m_safe)` where `m_safe = safe_max(m)` is finite (`0.0` when `m == -inf`).
pub(super) fn fast_weight(e: &mut Emit, s: Local, m_safe: Local) -> Local {
    let below = bin(e, Ty::F32, BinOp::Sub, op(s), op(m_safe));
    e.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, op(below)))
}

/// Reciprocal row normalizer `1.0 / l` (preserving `0.0 * (1.0 / 0.0) = NaN` for empty non-selected rows,
/// and returning `0.0` for empty selected rows).
pub(super) fn row_inv_sum(e: &mut Emit, l: Local, selected: bool) -> Local {
    if selected {
        let has_mass = bin(e, Ty::Bool, BinOp::Gt, op(l), f32c(0.0));
        let safe_l = select(e, Ty::F32, has_mass, op(l), f32c(1.0));
        let inv = bin(e, Ty::F32, BinOp::Div, f32c(1.0), op(safe_l));
        select(e, Ty::F32, has_mass, op(inv), f32c(0.0))
    } else {
        bin(e, Ty::F32, BinOp::Div, f32c(1.0), op(l))
    }
}

/// Stage softmax weights `s` into `p_tile`, packing consecutive column pairs into `Ty::U32` words via
/// `Rvalue::PackHalves` when `p_tile.packed_u32` holds (`LaneMap::NvptxM16N8K16`).
pub(super) fn stage_p_elements(
    e: &mut Emit,
    s: Elements,
    p_tile: Staged,
    out_micro: MicroTile,
    precision: OperandPrecision,
    conversions: RoundingConversions,
) {
    if !p_tile.packed_u32 {
        s.stage(e, p_tile, |e, p| {
            out_micro.stage_operand(e, precision, None, conversions, p)
        });
        return;
    }
    debug_assert_eq!(p_tile.major, StagedMajor::X);
    debug_assert_eq!(p_tile.stride % 2, 0);
    let word_stride = p_tile.stride / 2;
    let mut cells = Vec::new();
    s.for_each(|coord, cell| cells.push((coord, cell)));
    debug_assert_eq!(cells.len() % 2, 0);
    for &[(c0, v0), (_, v1)] in cells.as_chunks::<2>().0 {
        let low = out_micro.stage_operand(e, precision, None, conversions, v0);
        let high = out_micro.stage_operand(e, precision, None, conversions, v1);
        let word = e.let_(
            Ty::U32,
            Rvalue::PackHalves {
                low: op(low),
                high: op(high),
            },
        );
        let by_row = un(e, BinOp::Mul, c0.row, word_stride);
        let col_word = un(e, BinOp::Div, c0.col, 2);
        let idx = uu(e, BinOp::Add, by_row, col_word);
        e.write_lds(p_tile.array, op(idx), op(word));
    }
}

/// Subgroup butterfly reduction (`Max` or `Add`) across the `owners` contiguous lanes sharing each row
/// within a 32-lane subgroup (`owners = 4` on `NvptxM16N8K16`, `owners = 16` on `Rdna3`).
pub(super) fn butterfly_reduce(
    e: &mut Emit,
    values: &[Local],
    owners: usize,
    reduce_op: BinOp,
) -> Vec<Local> {
    debug_assert!(owners.is_power_of_two() && owners <= poot_kernel_ir::COLLECTIVE_LANES as usize);
    let mut cur: Vec<Local> = values.to_vec();
    let mut mask = (owners / 2) as u32;
    while mask > 0 {
        let partners: Vec<Local> = cur
            .iter()
            .map(|&v| e.let_(Ty::F32, Rvalue::SubgroupShuffleXor { value: op(v), mask }))
            .collect();
        for (slot, partner) in cur.iter_mut().zip(partners) {
            *slot = bin(e, Ty::F32, reduce_op, op(*slot), op(partner));
        }
        mask /= 2;
    }
    cur
}

/// Reduce `s` across each lane's owned columns (`reduce_op` = `Max` or `Add`) and publish per-row partials
/// into `array`. Under `TiledLayout::warp_reduce_lds` (`Declared` fragment schedules with `waves_n > 1`),
/// each wave first reduces across its `wave_owners` contiguous row-owner lanes with `SubgroupShuffleXor` and
/// only the row-owner leader (`(lane % 32) % wave_owners == 0`) writes one partial per `(row, wave_n)` into
/// `array[row * waves_n + wave_n]`.
pub(super) fn emit_publish_row_reduce(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    s: &mut Elements,
    reduce_op: BinOp,
    array: u8,
) {
    if !walk.layout.warp_reduce_lds {
        c.emit(|e| s.row_reduce(e, reduce_op).publish(e, &walk.gs, array));
        return;
    }
    let waves_n = walk.layout.score.lanes_n;
    let total_owners = walk.gs.row_owners();
    let wave_owners = total_owners / waves_n;
    let per_row = walk.layout.bc / total_owners;
    let (row_coords, reduced, wave_col, is_leader) = c.emit(|e| {
        let mut row_coords = Vec::new();
        let _ = walk.gs.row_values(e, |_, row| {
            row_coords.push(row);
            row
        });
        let num_rows = row_coords.len();
        let mut lane_vals: Vec<Option<Local>> = vec![None; num_rows];
        let mut idx = 0usize;
        s.map(e, |e, _, value| {
            let r = idx / per_row;
            idx += 1;
            lane_vals[r] = Some(match lane_vals[r] {
                None => value,
                Some(acc) => bin(e, Ty::F32, reduce_op, op(acc), op(value)),
            });
            value
        });
        let vals: Vec<Local> = lane_vals
            .into_iter()
            .map(|v| v.expect("at least one score column per row owner"))
            .collect();
        let reduced = butterfly_reduce(e, &vals, wave_owners, reduce_op);
        let wave = un(
            e,
            BinOp::Div,
            walk.lane,
            poot_kernel_ir::COLLECTIVE_LANES as usize,
        );
        let wave_col = un(e, BinOp::Rem, wave, waves_n);
        let in_wave = un(
            e,
            BinOp::Rem,
            walk.lane,
            poot_kernel_ir::COLLECTIVE_LANES as usize,
        );
        let in_row = un(e, BinOp::Rem, in_wave, wave_owners);
        let is_leader = bin(e, Ty::Bool, BinOp::Eq, op(in_row), cu(0));
        (row_coords, reduced, wave_col, is_leader)
    });
    c.if_then(is_leader, |c| {
        c.emit(|e| {
            for (row, val) in row_coords.into_iter().zip(reduced) {
                let by_row = un(e, BinOp::Mul, row, waves_n);
                let dst = uu(e, BinOp::Add, by_row, wave_col);
                e.write_lds(array, op(dst), op(val));
            }
        });
    });
}

/// Register online-softmax update + `acc_o` rescale + `P_ARRAY` staging for `TiledLayout::warp_row_softmax`.
/// Skips `rescale` `exp` and all `acc_o` row multiplications whenever every owned row's finite running
/// maximum is unchanged (`new_m == old_m && old_m != -inf`).
fn emit_warp_softmax_and_rescale(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    mut s: Elements,
    state: &mut WarpSoftmaxState,
    acc_o: &mut Acc,
) {
    let owners = walk.gs.row_owners();
    let per_row = walk.layout.bc / owners;
    let num_rows = state.m.len();
    let out_micro = walk.layout.out.micro;
    let (new_ms, any_changed) = c.emit(|e| {
        let mut lane_max: Vec<Option<Local>> = vec![None; num_rows];
        let mut elem_idx = 0usize;
        s.map(e, |e, _, value| {
            let r = elem_idx / per_row;
            elem_idx += 1;
            lane_max[r] = Some(match lane_max[r] {
                None => value,
                Some(acc) => bin(e, Ty::F32, BinOp::Max, op(acc), op(value)),
            });
            value
        });
        let lane_max_vals: Vec<Local> = lane_max
            .into_iter()
            .map(|v| v.expect("at least one score column per row owner"))
            .collect();
        let block_max = butterfly_reduce(e, &lane_max_vals, owners, BinOp::Max);
        let mut pairs = Vec::with_capacity(num_rows);
        let mut any_changed: Option<Local> = None;
        for (&m_var, &bmax) in state.m.iter().zip(&block_max) {
            let old_m = e.let_(Ty::F32, Rvalue::Use(op(m_var)));
            let new_m = bin(e, Ty::F32, BinOp::Max, op(old_m), op(bmax));
            pairs.push((old_m, new_m));
            let same = bin(e, Ty::Bool, BinOp::Eq, op(new_m), op(old_m));
            let non_empty = bin(e, Ty::Bool, BinOp::Ne, op(old_m), f32c(f32::NEG_INFINITY));
            let unchanged = bin(e, Ty::Bool, BinOp::BitAnd, op(same), op(non_empty));
            let changed = e.let_(Ty::Bool, Rvalue::UnaryOp(UnOp::Not, op(unchanged)));
            any_changed = Some(match any_changed {
                None => changed,
                Some(acc) => bin(e, Ty::Bool, BinOp::BitOr, op(acc), op(changed)),
            });
        }
        (pairs, any_changed.expect("at least one owned row"))
    });
    c.if_then(any_changed, |c| {
        c.emit(|e| {
            let mut idx = 0usize;
            let alphas = walk.go.row_values(e, |e, _| {
                let (old_m, new_m) = new_ms[idx];
                let alpha = rescale(e, old_m, new_m);
                let l_old = e.let_(Ty::F32, Rvalue::Use(op(state.l[idx])));
                let decayed = bin(e, Ty::F32, BinOp::Mul, op(l_old), op(alpha));
                e.assign(Place::local(state.l[idx]), Rvalue::Use(op(decayed)));
                e.assign(Place::local(state.m[idx]), Rvalue::Use(op(new_m)));
                idx += 1;
                alpha
            });
            out_micro.scale_rows(e, acc_o, &alphas);
        });
    });
    c.emit(|e| {
        let mut r_idx = 0usize;
        let safe_maxima = walk.gs.row_values(e, |e, _| {
            let m_var = state.m[r_idx];
            r_idx += 1;
            let m = e.let_(Ty::F32, Rvalue::Use(op(m_var)));
            safe_max(e, m)
        });
        let mut lane_sum: Vec<Option<Local>> = vec![None; num_rows];
        let mut elem_idx = 0usize;
        s.map_rows(e, &safe_maxima, |e, _, m_safe, value| {
            let w = fast_weight(e, value, m_safe);
            let r = elem_idx / per_row;
            elem_idx += 1;
            lane_sum[r] = Some(match lane_sum[r] {
                None => w,
                Some(acc) => bin(e, Ty::F32, BinOp::Add, op(acc), op(w)),
            });
            w
        });
        let lane_sum_vals: Vec<Local> = lane_sum
            .into_iter()
            .map(|v| v.expect("at least one score column per row owner"))
            .collect();
        let block_sum = butterfly_reduce(e, &lane_sum_vals, owners, BinOp::Add);
        for (&l_var, bsum) in state.l.iter().zip(block_sum) {
            let l_cur = e.let_(Ty::F32, Rvalue::Use(op(l_var)));
            let l_next = bin(e, Ty::F32, BinOp::Add, op(l_cur), op(bsum));
            e.assign(Place::local(l_var), Rvalue::Use(op(l_next)));
        }
        stage_p_elements(
            e,
            s,
            walk.tiles.p,
            out_micro,
            walk.spec.precision,
            walk.conversions,
        );
    });
}

/// How an async `K` or `V` stage names its block's keys.
#[derive(Clone, Copy)]
enum AsyncBlockKeys<'a> {
    Dense { k0: Local, end: Local },
    Selected { c0: Local, sel: &'a BlockSelection },
}

/// One key block's current-block and next-block prefetch state for [`emit_double_async_walk`].
struct DoubleAsyncBlock<'a> {
    block_keys: BlockKeys,
    cur_async_keys: AsyncBlockKeys<'a>,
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
    let dk = walk.spec.dk;
    emit_async_tile_part(
        c,
        walk,
        keys,
        AsyncSlice {
            buf: k,
            dst_array: KV_ARRAY,
            width: head_dim,
            lds_stride: dk + FRAGMENT_PAD,
            lds_col_offset: 0,
            packed_u32_dst: true,
            is_shared: false,
        },
    );
    if let Some(k_shared) = k_shared {
        emit_async_tile_part(
            c,
            walk,
            keys,
            AsyncSlice {
                buf: k_shared,
                dst_array: KV_ARRAY,
                width: shared_dim,
                lds_stride: dk + FRAGMENT_PAD,
                lds_col_offset: head_dim,
                packed_u32_dst: true,
                is_shared: true,
            },
        );
    }
}

/// Issue `Statement::AsyncCopyGlobalToLds` for row-major `V` (`[bc][dv + FRAGMENT_PAD]`) directly into
/// `v_array_dedicated` (`Ty::F16`/`Ty::BF16`), zero-filling out-of-bounds keys via `predicate`.
fn emit_async_v_stage(c: &mut Cfg, walk: &BlockWalk<'_>, keys: AsyncBlockKeys<'_>) {
    let v_array = walk
        .layout
        .v_array_dedicated()
        .expect("async V requires dedicated V array");
    let dv = walk.spec.dv;
    emit_async_tile_part(
        c,
        walk,
        keys,
        AsyncSlice {
            buf: walk.operands.v,
            dst_array: v_array,
            width: dv,
            lds_stride: dv + FRAGMENT_PAD,
            lds_col_offset: 0,
            packed_u32_dst: false,
            is_shared: false,
        },
    );
}

#[derive(Clone, Copy)]
struct AsyncSlice {
    buf: Local,
    dst_array: u8,
    width: usize,
    lds_stride: usize,
    lds_col_offset: usize,
    packed_u32_dst: bool,
    is_shared: bool,
}

fn emit_async_tile_part(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    keys: AsyncBlockKeys<'_>,
    slice: AsyncSlice,
) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let (bytes, cache) = async_k_copy_width(bc, slice.width, slice.lds_col_offset, lanes)
        .expect("async copy width validated in TiledLayout::of");
    let copy_elems = (bytes / 2) as usize;
    let width_groups = slice.width / copy_elems;
    let per_lane = bc * width_groups / lanes;
    let dst_stride = if slice.packed_u32_dst {
        slice.lds_stride / 2
    } else {
        slice.lds_stride
    };
    let dst_group_step = if slice.packed_u32_dst {
        copy_elems / 2
    } else {
        copy_elems
    };
    let dst_col_off = if slice.packed_u32_dst {
        slice.lds_col_offset / 2
    } else {
        slice.lds_col_offset
    };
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
        let row = if slice.is_shared {
            addresses.rows(e, key_for_addr).1
        } else {
            addresses.rows(e, key_for_addr).0
        };
        let base = un(e, BinOp::Mul, row, slice.width);
        let src_idx = uu(e, BinOp::Add, base, d0);
        let lds_row = un(e, BinOp::Mul, j, dst_stride);
        let col_idx = un(e, BinOp::Mul, g, dst_group_step);
        let col_idx = if dst_col_off == 0 {
            col_idx
        } else {
            un(e, BinOp::Add, col_idx, dst_col_off)
        };
        let dst_idx = uu(e, BinOp::Add, lds_row, col_idx);
        e.push(Statement::AsyncCopyGlobalToLds {
            dst_array: slice.dst_array,
            dst_idx: op(dst_idx),
            src: elem(slice.buf, src_idx),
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

/// Overlapped `StagePipeline::DoubleAsync` key-block walk:
/// - When `TiledLayout::warp_row_softmax` holds (`Declared` Split-Q `waves_n == 1`), runs a 2-barrier
///   ping-pong `K`/`V` async loop with register softmax (`0` softmax LDS arrays, `V[blk]` overlapped with
///   `Q @ K[blk]^T` + softmax, `K[blk + 1]` overlapped with `P @ V[blk]`).
/// - Otherwise runs the 3-barrier LDS-softmax loop (still staging `V` asynchronously when `async_v` holds).
pub(super) fn emit_double_async_walk(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    mut state: Option<&mut WarpSoftmaxState>,
    acc_o: &mut Acc,
) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let lane = walk.lane;
    let has_reg_softmax = state.is_some();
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
                            cur_async_keys: AsyncBlockKeys::Dense {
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
                        match &mut state {
                            Some(reg_state) => {
                                emit_double_async_key_block_warp(c, walk, block, reg_state, acc_o);
                            }
                            None => emit_double_async_key_block_lds(c, walk, block, acc_o),
                        }
                        c.assign(Place::local(k0), Rvalue::Use(op(next_k0)));
                    },
                );
                c.push(Statement::AsyncWaitGroup { max_pending: 0 });
                if !has_reg_softmax {
                    c.barrier();
                }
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
                            cur_async_keys: AsyncBlockKeys::Selected {
                                c0: cur_c0,
                                sel: &sel,
                            },
                            k0: cur_c0,
                            has_next,
                            next_async_keys: AsyncBlockKeys::Selected {
                                c0: next_c0,
                                sel: &sel,
                            },
                            next_selected: Some((&sel, next_c0)),
                        };
                        match &mut state {
                            Some(reg_state) => {
                                emit_double_async_key_block_warp(c, walk, block, reg_state, acc_o);
                            }
                            None => emit_double_async_key_block_lds(c, walk, block, acc_o),
                        }
                        c.assign(Place::local(cur_c0), Rvalue::Use(op(next_c0)));
                    },
                );
                c.push(Statement::AsyncWaitGroup { max_pending: 0 });
                if !has_reg_softmax {
                    c.barrier();
                }
            });
        }
    }
}

/// Score `S = Q @ K[blk]^T`, apply score transform and additive mask, and hide unseen keys.
fn emit_score_current_k(c: &mut Cfg, walk: &BlockWalk<'_>, k0: Local) -> Elements {
    let AttentionSpec { dk, lk, score, .. } = *walk.spec;
    let score_grid = walk.layout.score;
    let (tiles, gs) = (walk.tiles, &walk.gs);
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
    s
}

/// 2-barrier `DoubleAsync` key block for `TiledLayout::warp_row_softmax` (`Declared`, `waves_n == 1`):
/// 1. `AsyncWaitGroup(0)` + Barrier 1 (`K[blk]` ready; previous `V_ARRAY`/`P_ARRAY` finished);
/// 2. launch `cp.async` for `V[blk] -> V_ARRAY` overlapped with `S = Q @ K[blk]^T` + register softmax +
///    `P -> P_ARRAY` + `acc_o` rescale;
/// 3. `AsyncWaitGroup(0)` + Barrier 2 (`V[blk]` and `P[blk]` visible; `K_ARRAY` finished);
/// 4. launch `cp.async` for `K[blk + 1] -> K_ARRAY` overlapped with `acc_o += P @ V[blk]`.
fn emit_double_async_key_block_warp(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block: DoubleAsyncBlock<'_>,
    state: &mut WarpSoftmaxState,
    acc_o: &mut Acc,
) {
    let DoubleAsyncBlock {
        block_keys,
        cur_async_keys,
        k0,
        has_next,
        next_async_keys,
        next_selected,
    } = block;
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let lane = walk.lane;

    // Barrier 1: K[blk] visible in K_ARRAY; previous iteration's V_ARRAY/P_ARRAY reads complete.
    c.push(Statement::AsyncWaitGroup { max_pending: 0 });
    c.barrier();

    if walk.layout.async_v {
        emit_async_v_stage(c, walk, cur_async_keys);
        c.push(Statement::AsyncCommitGroup);
    } else {
        let v_stage = StageKeys {
            keys: block_keys,
            key_offset: 0,
            rows: bc,
            lane,
            lanes,
            kv: walk.spec.kv,
        };
        emit_stage_value_chunk(c, walk, &v_stage);
    }

    let s = emit_score_current_k(c, walk, k0);
    emit_warp_softmax_and_rescale(c, walk, s, state, acc_o);

    // Barrier 2: V[blk] and P[blk] visible; K_ARRAY (and cand_array) reads complete.
    if walk.layout.async_v {
        c.push(Statement::AsyncWaitGroup { max_pending: 0 });
    }
    c.barrier();

    c.if_then(has_next, |c| {
        emit_async_k_stage(c, walk, next_async_keys);
        c.push(Statement::AsyncCommitGroup);
        if let Some((sel, next_c0)) = next_selected {
            emit_populate_candidates(c, sel, (lane, lanes), next_c0, bc);
        }
    });

    product(
        c,
        walk.layout.out.micro,
        &walk.go,
        acc_o,
        (walk.tiles.p, walk.tiles.v),
        bc,
    );
}

/// 3-barrier `DoubleAsync` key block when cross-warp LDS softmax is active (`!warp_row_softmax`).
fn emit_double_async_key_block_lds(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    block: DoubleAsyncBlock<'_>,
    acc_o: &mut Acc,
) {
    let DoubleAsyncBlock {
        block_keys,
        cur_async_keys,
        k0,
        has_next,
        next_async_keys,
        next_selected,
    } = block;
    let precision = walk.spec.precision;
    let TiledLayout {
        rows: tile_rows,
        bc,
        lanes,
        out: out_grid,
        ..
    } = walk.layout;
    let red_sum = walk
        .layout
        .red_sum_array()
        .expect("LDS-softmax DoubleAsync allocates RED_SUM_ARRAY");
    let (tiles, conversions, gs, go, lane) =
        (walk.tiles, walk.conversions, &walk.gs, &walk.go, walk.lane);
    let owners = walk.layout.red_owners();

    // Barrier 1: wait for K[blk] in K_ARRAY and synchronize previous V_ARRAY/P_ARRAY/M_ARRAY/L_ARRAY.
    c.push(Statement::AsyncWaitGroup { max_pending: 0 });
    c.barrier();

    if walk.layout.async_v {
        emit_async_v_stage(c, walk, cur_async_keys);
        c.push(Statement::AsyncCommitGroup);
    }

    let mut s = emit_score_current_k(c, walk, k0);
    emit_publish_row_reduce(c, walk, &mut s, BinOp::Max, RED_ARRAY);

    // Barrier 2: RED_ARRAY maxima visible; every warp has finished reading K_ARRAY.
    c.barrier();

    c.emit(|e| {
        let maxima = gs.row_values(e, |e, row| {
            let new_m = running_max(e, row, owners).1;
            safe_max(e, new_m)
        });
        s.map_rows(e, &maxima, |e, _, m_safe, value| {
            fast_weight(e, value, m_safe)
        });
    });
    emit_publish_row_reduce(c, walk, &mut s, BinOp::Add, red_sum);
    let alphas = c.emit(|e| {
        stage_p_elements(e, s, tiles.p, out_grid.micro, precision, conversions);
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
    if walk.layout.async_v {
        c.push(Statement::AsyncWaitGroup { max_pending: 0 });
    } else {
        let v_stage = StageKeys {
            keys: block_keys,
            key_offset: 0,
            rows: bc,
            lane,
            lanes,
            kv: walk.spec.kv,
        };
        emit_stage_value_chunk(c, walk, &v_stage);
    }
    c.if_then(has_next, |c| {
        emit_async_k_stage(c, walk, next_async_keys);
        c.push(Statement::AsyncCommitGroup);
    });

    // Rescale acc_o + Barrier 3: publishes P_ARRAY, V_ARRAY, red_sum, NEW_M, ALPHA while K[blk + 1] stays in flight.
    emit_rescale_output(c, walk, &alphas, acc_o);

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

/// Synchronous `StagePipeline::Single` key-block walk for `TiledLayout::warp_row_softmax` (`Declared`, `waves_n == 1`):
/// - When `single_pipelined_v` holds (disjoint `K_ARRAY` and `V_ARRAY`), runs a 2-barrier software-pipelined
///   `K`/`V` loop matching `DoubleAsync`'s barrier count without `cp.async`.
/// - Otherwise runs a 4-barrier register-softmax loop sharing `KV_ARRAY`.
pub(super) fn emit_single_warp_softmax_walk(
    c: &mut Cfg,
    walk: &BlockWalk<'_>,
    state: &mut WarpSoftmaxState,
    acc_o: &mut Acc,
) {
    let bc = walk.layout.bc;
    let lanes = walk.layout.lanes;
    let lane = walk.lane;
    if walk.layout.single_pipelined_v {
        let has_blocks = c.bin(Ty::Bool, BinOp::Lt, op(walk.keys.first), op(walk.keys.end));
        c.if_then(has_blocks, |c| {
            let k0 = c.var(Ty::Usize, Rvalue::Use(op(walk.keys.first)));
            super::emit_stage_full_k(
                c,
                walk,
                BlockKeys::Dense {
                    k0,
                    end: walk.keys.end,
                },
            );
            c.while_(
                |c| c.bin(Ty::Bool, BinOp::Lt, op(k0), op(walk.keys.end)),
                |c| {
                    let next_k0 = c.emit(|e| un(e, BinOp::Add, k0, bc));
                    let has_next = c.bin(Ty::Bool, BinOp::Lt, op(next_k0), op(walk.keys.end));
                    // Barrier 1: K[blk] visible; previous V_ARRAY/P_ARRAY reads complete.
                    c.barrier();
                    let s = emit_score_current_k(c, walk, k0);
                    let v_stage = StageKeys {
                        keys: BlockKeys::Dense {
                            k0,
                            end: walk.keys.end,
                        },
                        key_offset: 0,
                        rows: bc,
                        lane,
                        lanes,
                        kv: walk.spec.kv,
                    };
                    emit_stage_value_chunk(c, walk, &v_stage);
                    emit_warp_softmax_and_rescale(c, walk, s, state, acc_o);
                    // Barrier 2: V[blk] and P[blk] visible; K_ARRAY reads complete.
                    c.barrier();
                    c.if_then(has_next, |c| {
                        super::emit_stage_full_k(
                            c,
                            walk,
                            BlockKeys::Dense {
                                k0: next_k0,
                                end: walk.keys.end,
                            },
                        );
                    });
                    product(
                        c,
                        walk.layout.out.micro,
                        &walk.go,
                        acc_o,
                        (walk.tiles.p, walk.tiles.v),
                        bc,
                    );
                    c.assign(Place::local(k0), Rvalue::Use(op(next_k0)));
                },
            );
        });
        return;
    }

    let mut run_one = |c: &mut Cfg, block_keys: BlockKeys, k0: Local| {
        let mut s = emit_stage_and_score_keys(c, walk, block_keys, k0);
        emit_hide_unseen(c, walk, k0, &mut s);
        emit_warp_softmax_and_rescale(c, walk, s, state, acc_o);
        // K reads from KV_ARRAY complete before V overwrites KV_ARRAY.
        c.barrier();
        let v_chunk = walk.layout.v_chunk;
        let v_first = StageKeys {
            keys: block_keys,
            key_offset: 0,
            rows: v_chunk,
            lane,
            lanes,
            kv: walk.spec.kv,
        };
        emit_stage_value_chunk(c, walk, &v_first);
        c.barrier();
        product(
            c,
            walk.layout.out.micro,
            &walk.go,
            acc_o,
            (walk.tiles.p, walk.tiles.v),
            v_chunk,
        );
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
                walk.layout.out.micro,
                &walk.go,
                acc_o,
                (walk.tiles.p, walk.tiles.v),
                j0,
                v_chunk,
            );
        }
        c.barrier();
    };

    match (walk.selection, &walk.multi_selection) {
        (Some(sel), _) => {
            super::count(c, cu(0), sel.candidates, bc, |c, c0| {
                let has_any = emit_block_has_any(c, &sel, c0, bc);
                c.if_then(has_any, |c| {
                    emit_populate_candidates(c, &sel, (lane, lanes), c0, bc);
                    c.barrier();
                    let keys = BlockKeys::Selected {
                        cand_array: sel.cand_array,
                    };
                    run_one(c, keys, c0);
                });
            });
        }
        (None, Some(sel)) => {
            super::emit_selected_single_walk(c, walk, sel, |c, keys, c0| {
                run_one(c, keys, c0);
            });
        }
        (None, None) => {
            count_to(c, op(walk.keys.first), op(walk.keys.end), bc, |c, k0| {
                let keys = BlockKeys::Dense {
                    k0,
                    end: walk.keys.end,
                };
                run_one(c, keys, k0);
            });
        }
    }
}
