//! Round staging for [`super::tiled_body`]: vectorized global loads (`Rvalue::VectorLoad`) and packed `Ty::U32`
//! LDS stores for activation tiles, `[N, K]` weight rows, direct packed-word `[N, K]` weights, and `[K, N]` column
//! blocks.

use poot_graph_ir::FragmentDtype;
use poot_kernel_ir::{AsyncCopyCache, BinOp, Local, Operand, Rvalue, Statement, Ty};

use super::{
    ACTIVATION_ARRAY, AsyncSlot, GridTile, Rounds, SHARED_POOL_ARRAY, StageOffset, TiledWeight,
    WEIGHT_ARRAY, WeightRun,
};
use crate::contraction::tiled::layout::ColumnBlock;
use crate::emit::{Emit, bin, copy, cu};
use crate::helpers::{WeightLane, elem, emit_aligned_vec_loads};
use crate::microtile::MicroTile;
use crate::precision::{ProductRead, stored_ty};

/// One value a round stages: the LDS array, the slot in it and the value written there.
pub(in super::super) type StagedWrite = (u8, Local, Local);

/// Stage round `round`: every lane loads its activation runs and reads or decodes its weight slots. The values and
/// the LDS slots they are written to come back, so a pipelined round writes them after its dot.
pub(super) fn stage_round(
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    load: &mut Emit,
    round: Local,
) -> Vec<StagedWrite> {
    let mut writes = Vec::new();
    let kt_base = round_kt_base(rounds, load, round);
    stage_activation(rounds, load, kt_base, &mut writes);
    stage_weight_at(rounds, weight, load, kt_base, &mut writes);
    writes
}

/// Stage only the activation tile of round `round`.
pub(in super::super) fn stage_activation_round(
    rounds: &Rounds,
    load: &mut Emit,
    round: Local,
) -> Vec<StagedWrite> {
    let mut writes = Vec::new();
    let kt_base = round_kt_base(rounds, load, round);
    stage_activation(rounds, load, kt_base, &mut writes);
    writes
}

/// Stage only the weight tile of round `round`.
pub(in super::super) fn stage_weight_round(
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    load: &mut Emit,
    round: Local,
) -> Vec<StagedWrite> {
    let mut writes = Vec::new();
    let kt_base = round_kt_base(rounds, load, round);
    stage_weight_at(rounds, weight, load, kt_base, &mut writes);
    writes
}

fn round_kt_base(rounds: &Rounds, load: &mut Emit, round: Local) -> Local {
    let read_round = bin(
        load,
        Ty::Usize,
        BinOp::Min,
        copy(round),
        copy(rounds.tile.last_round),
    );
    bin(
        load,
        Ty::Usize,
        BinOp::Mul,
        copy(read_round),
        cu(rounds.launch.shape.depth),
    )
}

fn stage_weight_at(
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    load: &mut Emit,
    kt_base: Local,
    writes: &mut Vec<StagedWrite>,
) {
    match weight {
        TiledWeight::Rows(weight_run) => {
            stage_row_weight(rounds, &mut **weight_run, load, kt_base, writes);
        }
        TiledWeight::PackedWords { weight, word_align } => {
            stage_packed_word_weight(rounds, *weight, *word_align, load, kt_base, writes);
        }
        TiledWeight::Columns { weight, lane } => {
            stage_column_weight(rounds, (*weight, *lane), load, kt_base, writes);
        }
    }
}

/// Write one round's staged values into workgroup memory.
pub(in super::super) fn write_staged(e: &mut Emit, writes: &[StagedWrite]) {
    for &(array, slot, value) in writes {
        e.write_lds(array, copy(slot), copy(value));
    }
}

/// Write one round's staged values into `SHARED_POOL_ARRAY` offset by `stage_offset`.
pub(super) fn write_staged_at(e: &mut Emit, writes: &[StagedWrite], stage_offset: StageOffset) {
    for &(array, slot, value) in writes {
        let dst = offset_slot(e, slot, stage_offset);
        e.write_lds(array, copy(dst), copy(value));
    }
}

fn offset_slot(e: &mut Emit, slot: Local, stage_offset: StageOffset) -> Local {
    match stage_offset {
        StageOffset::Zero => slot,
        StageOffset::Const(words) => bin(e, Ty::Usize, BinOp::Add, copy(slot), cu(words)),
        StageOffset::Dynamic(off) => bin(e, Ty::Usize, BinOp::Add, copy(slot), copy(off)),
    }
}

/// Stage one round of a `StagePipeline::DoubleAsync` ring into `stage_offset` of `SHARED_POOL_ARRAY`.
/// Operands configured as `DirectAsyncCopy` emit `Statement::AsyncCopyGlobalToLds` with `predicate: Some(...)`;
/// any non-direct operand (e.g. `F32` activation, `Bf16Packed -> F16` weight, or `Packed` format) stages
/// synchronously into `stage_offset` so zero staging registers stay live across `dot.emit()`.
pub(super) fn stage_async_round(
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    load: &mut Emit,
    round: Option<Local>,
    round_const: usize,
    stage_offset: StageOffset,
) {
    stage_async_direct_only(rounds, weight, load, round, round_const, stage_offset);
    let writes = stage_async_sync_only(rounds, weight, load, round, round_const);
    write_staged_at(load, &writes, stage_offset);
}

/// Emit `Statement::AsyncCopyGlobalToLds` transfers only for the `DirectAsyncCopy` operand(s) of a
/// `StagePipeline::DoubleAsync` ring round into `stage_offset` of `SHARED_POOL_ARRAY`.
pub(super) fn stage_async_direct_only(
    rounds: &Rounds,
    weight: &TiledWeight<'_>,
    load: &mut Emit,
    round: Option<Local>,
    round_const: usize,
    stage_offset: StageOffset,
) {
    if rounds.a_async.is_none() && rounds.b_async.is_none() {
        return;
    }
    let depth = rounds.launch.shape.depth;
    let kt_base = match round {
        None => load.let_(Ty::Usize, Rvalue::Use(cu(round_const * depth))),
        Some(r) => bin(load, Ty::Usize, BinOp::Mul, copy(r), cu(depth)),
    };
    let kt_base_is_zero = round.is_none() && round_const == 0;

    if let Some((bytes, cache)) = rounds.a_async {
        emit_async_operand(
            load,
            AsyncOperand {
                slots: &rounds.a_async_slots,
                buffer: rounds.activation,
                kt_base,
                kt_base_is_zero,
                kt_word_base: None,
                k: rounds.tile.k,
                whole_rounds: rounds.launch.whole_rounds,
                stage_offset,
                bytes,
                cache,
            },
        );
    }

    if let Some((bytes, cache)) = rounds.b_async {
        let kt_word_base = match round {
            None => load.let_(Ty::Usize, Rvalue::Use(cu(round_const * (depth / 2)))),
            Some(r) => bin(load, Ty::Usize, BinOp::Mul, copy(r), cu(depth / 2)),
        };
        let TiledWeight::PackedWords { weight: wbuf, .. } = *weight else {
            unreachable!("b_async is only set for TiledWeight::PackedWords");
        };
        emit_async_operand(
            load,
            AsyncOperand {
                slots: &rounds.b_async_slots,
                buffer: wbuf,
                kt_base,
                kt_base_is_zero,
                kt_word_base: Some(kt_word_base),
                k: rounds.tile.k,
                whole_rounds: rounds.launch.whole_rounds,
                stage_offset,
                bytes,
                cache,
            },
        );
    }
}

/// Stage only the synchronous (non-`DirectAsyncCopy`) operand(s) of a `StagePipeline::DoubleAsync` round,
/// returning the LDS writes without writing them yet so hybrid rings can software-pipeline the global loads
/// ahead of `dot.emit_at()` and commit the decoded writes after the WAR barrier.
pub(super) fn stage_async_sync_only(
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    load: &mut Emit,
    round: Option<Local>,
    round_const: usize,
) -> Vec<StagedWrite> {
    if rounds.a_async.is_some() && rounds.b_async.is_some() {
        return Vec::new();
    }
    let depth = rounds.launch.shape.depth;
    let kt_base = match round {
        None => load.let_(Ty::Usize, Rvalue::Use(cu(round_const * depth))),
        Some(r) => bin(load, Ty::Usize, BinOp::Mul, copy(r), cu(depth)),
    };
    let mut writes = Vec::new();
    if rounds.a_async.is_none() {
        stage_activation(rounds, load, kt_base, &mut writes);
    }
    if rounds.b_async.is_none() {
        match weight {
            TiledWeight::Rows(weight_run) => {
                stage_row_weight(rounds, &mut **weight_run, load, kt_base, &mut writes);
            }
            TiledWeight::PackedWords { weight, word_align } => {
                stage_packed_word_weight(rounds, *weight, *word_align, load, kt_base, &mut writes);
            }
            TiledWeight::Columns { weight, lane } => {
                stage_column_weight(rounds, (*weight, *lane), load, kt_base, &mut writes);
            }
        }
    }
    writes
}

/// Parameters for one operand tile staged into a `StagePipeline::DoubleAsync` ring slot.
struct AsyncOperand<'a> {
    slots: &'a [AsyncSlot],
    buffer: Local,
    kt_base: Local,
    kt_base_is_zero: bool,
    kt_word_base: Option<Local>,
    k: Local,
    whole_rounds: bool,
    stage_offset: StageOffset,
    bytes: u8,
    cache: AsyncCopyCache,
}

fn emit_async_operand(load: &mut Emit, operand: AsyncOperand<'_>) {
    let AsyncOperand {
        slots,
        buffer,
        kt_base,
        kt_base_is_zero,
        kt_word_base,
        k,
        whole_rounds,
        stage_offset,
        bytes,
        cache,
    } = operand;
    for slot in slots {
        let k_at = if kt_base_is_zero {
            slot.k_offset
        } else {
            bin(
                load,
                Ty::Usize,
                BinOp::Add,
                copy(kt_base),
                copy(slot.k_offset),
            )
        };
        let src_k = match kt_word_base {
            None => k_at,
            Some(word_base) => {
                if kt_base_is_zero {
                    slot.k_word_offset
                } else {
                    bin(
                        load,
                        Ty::Usize,
                        BinOp::Add,
                        copy(word_base),
                        copy(slot.k_word_offset),
                    )
                }
            }
        };
        let src_idx = bin(
            load,
            Ty::Usize,
            BinOp::Add,
            copy(slot.src_row_base),
            copy(src_k),
        );
        let pred = if whole_rounds {
            slot.in_bounds
        } else {
            let k_ok = bin(load, Ty::Bool, BinOp::Lt, copy(k_at), copy(k));
            bin(
                load,
                Ty::Bool,
                BinOp::BitAnd,
                copy(slot.in_bounds),
                copy(k_ok),
            )
        };
        let dst_idx = offset_slot(load, slot.lds_word, stage_offset);
        load.push(Statement::AsyncCopyGlobalToLds {
            dst_array: SHARED_POOL_ARRAY,
            dst_idx: copy(dst_idx),
            src: elem(buffer, src_idx),
            bytes,
            cache,
            predicate: Some(copy(pred)),
        });
    }
}

/// Pack consecutive pairs of 16-bit staged elements into `Ty::U32` words and append LDS writes starting at `base`.
fn pack_pairs_to_lds(
    load: &mut Emit,
    array: u8,
    base: Local,
    vals: &[Local],
    writes: &mut Vec<StagedWrite>,
) {
    debug_assert_eq!(vals.len() % 2, 0, "packed LDS writes require even pairs");
    for (p, &[low, high]) in vals.as_chunks::<2>().0.iter().enumerate() {
        let word = load.let_(
            Ty::U32,
            Rvalue::PackHalves {
                low: copy(low),
                high: copy(high),
            },
        );
        let slot = if p == 0 {
            base
        } else {
            bin(load, Ty::Usize, BinOp::Add, copy(base), cu(p))
        };
        writes.push((array, slot, word));
    }
}

/// The activation runs of the round starting at `kt_base`.
fn stage_activation(
    rounds: &Rounds,
    load: &mut Emit,
    kt_base: Local,
    writes: &mut Vec<StagedWrite>,
) {
    let launch = rounds.launch;
    let (read, activation) = (rounds.read, rounds.activation);
    let (run, stage_run, micro) = (
        launch.run,
        launch.a_stage_run(read.activation_stored.is_some()),
        launch.shape.micro,
    );
    let [a_tile, _] = launch.shape.tiles();
    let packed_lds = launch.packed_lds();
    let a_array = if launch.uses_shared_pool() {
        SHARED_POOL_ARRAY
    } else {
        ACTIVATION_ARRAY
    };
    let elem_ty = stored_ty(read.activation_stored);
    let direct_stored = matches!(
        micro,
        MicroTile::Fragment(tile) if read.activation_stored == Some(tile.dtype)
    );
    let run_align = 1usize << stage_run.trailing_zeros().min(3);
    let elem_align = launch.k_align.min(run_align);

    for staged in &rounds.a_runs {
        if run == 1 {
            if packed_lds {
                let mut vals = Vec::with_capacity(stage_run);
                for j in 0..stage_run {
                    let k_off = if j == 0 {
                        staged.k_offset
                    } else {
                        bin(load, Ty::Usize, BinOp::Add, copy(staged.k_offset), cu(j))
                    };
                    let (_, start) = rounds.run_start(load, kt_base, k_off);
                    let idx = bin(
                        load,
                        Ty::Usize,
                        BinOp::Add,
                        copy(staged.source),
                        copy(start),
                    );
                    vals.push(read_and_stage_activation(
                        load, read, micro, activation, idx,
                    ));
                }
                pack_pairs_to_lds(load, a_array, staged.lds_idx, &vals, writes);
            } else {
                let (_, start) = rounds.run_start(load, kt_base, staged.k_offset);
                let idx = bin(
                    load,
                    Ty::Usize,
                    BinOp::Add,
                    copy(staged.source),
                    copy(start),
                );
                let part = read_and_stage_activation(load, read, micro, activation, idx);
                writes.push((ACTIVATION_ARRAY, staged.lds_idx, part));
            }
            continue;
        }

        let (_, start) = rounds.run_start(load, kt_base, staged.k_offset);
        let first = bin(
            load,
            Ty::Usize,
            BinOp::Add,
            copy(staged.source),
            copy(start),
        );
        let raw_vals = emit_aligned_vec_loads(
            load,
            activation,
            first,
            stage_run,
            elem_ty.clone(),
            elem_align,
        );
        let mut staged_vals = Vec::with_capacity(stage_run);
        for raw in raw_vals {
            let part = if direct_stored {
                raw
            } else {
                let f32_val = match read.activation_stored {
                    None => raw,
                    Some(_) => load.let_(
                        Ty::F32,
                        Rvalue::Cast {
                            to: Ty::F32,
                            operand: copy(raw),
                        },
                    ),
                };
                read.stage_activation(load, micro, f32_val)
            };
            staged_vals.push(part);
        }
        if packed_lds {
            pack_pairs_to_lds(load, a_array, staged.lds_idx, &staged_vals, writes);
        } else {
            let k_step = a_tile.major.k_step(a_tile.stride);
            for (j, part) in staged_vals.into_iter().enumerate() {
                let slot = if j == 0 {
                    staged.lds_idx
                } else {
                    bin(
                        load,
                        Ty::Usize,
                        BinOp::Add,
                        copy(staged.lds_idx),
                        cu(j * k_step),
                    )
                };
                writes.push((ACTIVATION_ARRAY, slot, part));
            }
        }
    }
}

/// Direct packed-word staging of a `[N, K]` weight stored in two-halves-per-`u32` format (`Bf16Packed` or
/// `F16Packed`) matching the fragment dtype, with whole rounds and packed `Ty::U32` LDS: loads aligned `u32`
/// vectors directly from global memory and writes them straight into LDS with zero unpack/repack or cast.
fn stage_packed_word_weight(
    rounds: &Rounds,
    weight: Local,
    word_align: usize,
    load: &mut Emit,
    kt_base: Local,
    writes: &mut Vec<StagedWrite>,
) {
    let launch = rounds.launch;
    let b_stage_run = launch.b_stage_run(rounds.read.weight_stored.is_some());
    debug_assert!(launch.packed_lds());
    debug_assert!(rounds.tile.last_run.is_none());
    debug_assert_eq!(b_stage_run % 2, 0);
    let b_array = if launch.uses_shared_pool() {
        SHARED_POOL_ARRAY
    } else {
        WEIGHT_ARRAY
    };
    let k = rounds.tile.k;
    let words_per_run = b_stage_run / 2;
    for staged in &rounds.b_slots {
        let (_, start) = rounds.run_start(load, kt_base, staged.k_offset);
        let weight_row = match rounds.step_state.first().copied() {
            Some(expert_row0) => bin(
                load,
                Ty::Usize,
                BinOp::Add,
                copy(expert_row0),
                copy(staged.source),
            ),
            None => staged.source,
        };
        let row_base = bin(load, Ty::Usize, BinOp::Mul, copy(weight_row), copy(k));
        let first = bin(load, Ty::Usize, BinOp::Add, copy(row_base), copy(start));
        let first_word = bin(load, Ty::Usize, BinOp::Div, copy(first), cu(2));
        let words =
            emit_aligned_vec_loads(load, weight, first_word, words_per_run, Ty::U32, word_align);
        for (p, word) in words.into_iter().enumerate() {
            let slot = if p == 0 {
                staged.lds_idx
            } else {
                bin(load, Ty::Usize, BinOp::Add, copy(staged.lds_idx), cu(p))
            };
            writes.push((b_array, slot, word));
        }
    }
}

/// The weight runs of an `[N, K]` weight in the round starting at `kt_base`, each read by `weight_run`.
fn stage_row_weight(
    rounds: &Rounds,
    weight_run: &mut WeightRun<'_>,
    load: &mut Emit,
    kt_base: Local,
    writes: &mut Vec<StagedWrite>,
) {
    let launch = rounds.launch;
    let (run, stage_run) = (
        launch.run,
        launch.b_stage_run(rounds.read.weight_stored.is_some()),
    );
    let [_, b_tile] = launch.shape.tiles();
    let GridTile { k, weight_rows, .. } = rounds.tile;
    let packed_lds = launch.packed_lds();
    let b_array = if launch.uses_shared_pool() {
        SHARED_POOL_ARRAY
    } else {
        WEIGHT_ARRAY
    };
    for staged in &rounds.b_slots {
        if packed_lds {
            let mut vals = Vec::with_capacity(stage_run);
            if run == 1 {
                for j in 0..stage_run {
                    let k_off = if j == 0 {
                        staged.k_offset
                    } else {
                        bin(load, Ty::Usize, BinOp::Add, copy(staged.k_offset), cu(j))
                    };
                    let (unclamped, start) = rounds.run_start(load, kt_base, k_off);
                    let mask = rounds.k_mask(load, unclamped);
                    let values = weight_run(
                        load,
                        &rounds.step_state,
                        staged.source,
                        start,
                        1,
                        k,
                        weight_rows,
                    );
                    vals.push(rounds.stage_weight_scalar(load, values[0], mask));
                }
            } else {
                let (unclamped, start) = rounds.run_start(load, kt_base, staged.k_offset);
                let mask = rounds.k_mask(load, unclamped);
                let values = weight_run(
                    load,
                    &rounds.step_state,
                    staged.source,
                    start,
                    stage_run,
                    k,
                    weight_rows,
                );
                for &decoded in &values {
                    vals.push(rounds.stage_weight_scalar(load, decoded, mask));
                }
            }
            pack_pairs_to_lds(load, b_array, staged.lds_idx, &vals, writes);
            continue;
        }
        let (unclamped, start) = rounds.run_start(load, kt_base, staged.k_offset);
        let mask = rounds.k_mask(load, unclamped);
        let values = weight_run(
            load,
            &rounds.step_state,
            staged.source,
            start,
            run,
            k,
            weight_rows,
        );
        for (j, &decoded) in values.iter().enumerate() {
            let slot = bin(
                load,
                Ty::Usize,
                BinOp::Add,
                copy(staged.lds_idx),
                cu(j * b_tile.major.k_step(b_tile.stride)),
            );
            rounds.stage_weight_value(load, decoded, mask, slot, writes);
        }
    }
}

/// The column blocks of a `[K, N]` weight in the round starting at `kt_base`: each block's `deep` rows of `K`,
/// each a read of its `cols` adjacent columns; value `(kk, c)` lands at `K` offset `k_offset + kk` of column
/// `col + c` of the staged tile.
fn stage_column_weight(
    rounds: &Rounds,
    (weight, lane): (Local, WeightLane),
    load: &mut Emit,
    kt_base: Local,
    writes: &mut Vec<StagedWrite>,
) {
    let launch = rounds.launch;
    let [_, b_tile] = launch.shape.tiles();
    let stride_b = b_tile.stride;
    let GridTile {
        k,
        out_per_block,
        last_run,
        ..
    } = rounds.tile;
    let (read, b_slab) = (rounds.read, rounds.b_slab);
    let ColumnBlock { cols, deep } = launch.columns;
    let packed_lds = launch.packed_lds();
    let b_array = if launch.uses_shared_pool() {
        SHARED_POOL_ARRAY
    } else {
        WEIGHT_ARRAY
    };
    let vec_cols = lane == WeightLane::F32 && cols > 1 && launch.out_align.is_multiple_of(cols);
    let max_k = last_run
        .is_some()
        .then(|| bin(load, Ty::Usize, BinOp::Sub, copy(k), cu(1)));
    for staged in &rounds.b_slots {
        if packed_lds {
            let mut per_col: Vec<Vec<Local>> =
                (0..cols).map(|_| Vec::with_capacity(deep)).collect();
            for kk in 0..deep {
                let k_at = bin(
                    load,
                    Ty::Usize,
                    BinOp::Add,
                    copy(kt_base),
                    copy(staged.k_offset),
                );
                let k_at = bin(load, Ty::Usize, BinOp::Add, copy(k_at), cu(kk));
                let mask = rounds.k_mask(load, k_at);
                let k_read = match max_k {
                    Some(max_k) => bin(load, Ty::Usize, BinOp::Min, copy(k_at), copy(max_k)),
                    None => k_at,
                };
                let row = bin(
                    load,
                    Ty::Usize,
                    BinOp::Mul,
                    copy(k_read),
                    copy(out_per_block),
                );
                let in_slab = bin(load, Ty::Usize, BinOp::Add, copy(row), copy(staged.source));
                let first = bin(load, Ty::Usize, BinOp::Add, copy(b_slab), copy(in_slab));
                let raw_cols = if vec_cols {
                    emit_aligned_vec_loads(
                        load,
                        weight,
                        first,
                        cols,
                        Ty::F32,
                        launch.out_align.min(cols),
                    )
                } else {
                    (0..cols)
                        .map(|c| {
                            let idx = bin(load, Ty::Usize, BinOp::Add, copy(first), cu(c));
                            lane.emit_elem(load, read.conversions, weight, idx)
                        })
                        .collect()
                };
                for (col_vals, raw) in per_col.iter_mut().zip(raw_cols) {
                    col_vals.push(rounds.stage_weight_scalar(load, raw, mask));
                }
            }
            for (c, col_vals) in per_col.iter().enumerate() {
                for (p, &[low, high]) in col_vals.as_chunks::<2>().0.iter().enumerate() {
                    let word = load.let_(
                        Ty::U32,
                        Rvalue::PackHalves {
                            low: copy(low),
                            high: copy(high),
                        },
                    );
                    let at = c * (stride_b / 2) + p;
                    let slot = if at == 0 {
                        staged.lds_idx
                    } else {
                        bin(load, Ty::Usize, BinOp::Add, copy(staged.lds_idx), cu(at))
                    };
                    writes.push((b_array, slot, word));
                }
            }
            continue;
        }
        for kk in 0..deep {
            let k_at = bin(
                load,
                Ty::Usize,
                BinOp::Add,
                copy(kt_base),
                copy(staged.k_offset),
            );
            let k_at = bin(load, Ty::Usize, BinOp::Add, copy(k_at), cu(kk));
            let mask = rounds.k_mask(load, k_at);
            let k_read = match max_k {
                Some(max_k) => bin(load, Ty::Usize, BinOp::Min, copy(k_at), copy(max_k)),
                None => k_at,
            };
            let row = bin(
                load,
                Ty::Usize,
                BinOp::Mul,
                copy(k_read),
                copy(out_per_block),
            );
            let in_slab = bin(load, Ty::Usize, BinOp::Add, copy(row), copy(staged.source));
            let first = bin(load, Ty::Usize, BinOp::Add, copy(b_slab), copy(in_slab));
            let raw_cols = if vec_cols {
                emit_aligned_vec_loads(
                    load,
                    weight,
                    first,
                    cols,
                    Ty::F32,
                    launch.out_align.min(cols),
                )
            } else {
                (0..cols)
                    .map(|c| {
                        let idx = bin(load, Ty::Usize, BinOp::Add, copy(first), cu(c));
                        lane.emit_elem(load, read.conversions, weight, idx)
                    })
                    .collect()
            };
            for (c, raw) in raw_cols.into_iter().enumerate() {
                let at = kk * b_tile.major.k_step(stride_b) + c * b_tile.major.x_step(stride_b);
                let slot = bin(load, Ty::Usize, BinOp::Add, copy(staged.lds_idx), cu(at));
                rounds.stage_weight_value(load, raw, mask, slot, writes);
            }
        }
    }
}

/// Read and stage activation element `idx` for `micro`: when `micro` is a fragment tile and the activation is
/// already stored in that exact fragment dtype, copy the 16-bit element straight into LDS with zero widen/narrow
/// round-trip; otherwise widen (if narrow) and stage via [`ProductRead::stage_activation`].
fn read_and_stage_activation(
    e: &mut Emit,
    read: ProductRead,
    micro: MicroTile,
    activation: Local,
    idx: Local,
) -> Local {
    if let MicroTile::Fragment(tile) = micro
        && read.activation_stored == Some(tile.dtype)
    {
        return e.let_(
            stored_ty(read.activation_stored),
            Rvalue::Use(Operand::Copy(elem(activation, idx))),
        );
    }
    let value = read_activation(e, read.activation_stored, activation, idx);
    read.stage_activation(e, micro, value)
}

/// Activation element `idx` as the f32 value the products read: the f32 element, or the element of the fragment
/// dtype the planner stored the activation in (POOT-1448), widened exactly.
fn read_activation(
    e: &mut Emit,
    stored: Option<FragmentDtype>,
    activation: Local,
    idx: Local,
) -> Local {
    let raw = e.let_(
        stored_ty(stored),
        Rvalue::Use(Operand::Copy(elem(activation, idx))),
    );
    match stored {
        None => raw,
        Some(_) => e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(raw),
            },
        ),
    }
}
