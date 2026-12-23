//! 2-stage `cp.async` shared-memory ring helpers and pipeline emitter for [`super::tiled_body`].

use poot_kernel_ir::{BasicBlock, BinOp, Local, Place, Rvalue, Statement, Ty};

use super::layout::StagedTile;
use super::staging::{
    stage_async_direct_only, stage_async_round, stage_async_sync_only, write_staged_at,
};
use super::{
    AsyncSlot, Dot, GridTile, GroupedTile, PROLOGUE, Rounds, StageOffset, TiledLaunch, TiledWeight,
    barrier, emit_grouped_row, goto, split_reads_for_pipeline, staged_word,
    zero_init_crossing_locals,
};
use crate::emit::{Emit, bin, copy, cu};
use crate::helpers::{Alloc, guard};
use crate::microtile::StagedMajor;

/// Loop-invariant context for emitting `AsyncCopyGlobalToLds` slot descriptors for an operand tile.
pub(super) struct AsyncSlotCtx<'a> {
    pub(super) l: Local,
    pub(super) launch: TiledLaunch,
    pub(super) tile: &'a GridTile,
    pub(super) grouped_tile: Option<GroupedTile>,
    pub(super) bytes: u8,
    pub(super) act_row_divisor: usize,
    pub(super) max_act_row: Local,
}

/// Direct `AsyncCopyGlobalToLds` slot descriptors for the activation tile under `StagePipeline::DoubleAsync`.
pub(super) fn emit_a_async_slots(
    setup: &mut Emit,
    ctx: AsyncSlotCtx<'_>,
    a_tile: StagedTile,
) -> Vec<AsyncSlot> {
    let AsyncSlotCtx {
        l,
        launch,
        tile,
        grouped_tile,
        bytes,
        act_row_divisor,
        max_act_row,
    } = ctx;
    debug_assert_eq!(a_tile.major, StagedMajor::X);
    debug_assert_eq!(a_tile.stride % 2, 0);
    let copy_elems = (bytes / 2) as usize;
    let copy_words = copy_elems / 2;
    let (edge_m, _) = launch
        .shape
        .micro
        .output_tile(launch.shape.owners.0, launch.shape.owners.1);
    let lane_count = launch.shape.lane_count();
    let runs_per_row = launch.shape.depth / copy_elems;
    let slots = edge_m * runs_per_row / lane_count;
    let block_ok = match grouped_tile {
        Some(gt) => gt.in_grid,
        None => bin(
            setup,
            Ty::Bool,
            BinOp::Lt,
            copy(tile.block),
            copy(tile.blocks),
        ),
    };
    (0..slots)
        .map(|q| {
            let r = bin(setup, Ty::Usize, BinOp::Add, copy(l), cu(q * lane_count));
            let k_chunk = bin(setup, Ty::Usize, BinOp::Rem, copy(r), cu(runs_per_row));
            let k_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_chunk), cu(copy_elems));
            let k_word_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_chunk), cu(copy_words));
            let tile_idx = bin(setup, Ty::Usize, BinOp::Div, copy(r), cu(runs_per_row));
            let lds_word = staged_word(
                setup,
                a_tile.major,
                a_tile.stride / 2,
                k_word_offset,
                tile_idx,
            );
            let in_block = bin(
                setup,
                Ty::Usize,
                BinOp::Add,
                copy(tile.row_base),
                copy(tile_idx),
            );
            let row_in_block_ok = bin(
                setup,
                Ty::Bool,
                BinOp::Lt,
                copy(in_block),
                copy(tile.m_per_block),
            );
            let mut in_bounds = bin(
                setup,
                Ty::Bool,
                BinOp::BitAnd,
                copy(block_ok),
                copy(row_in_block_ok),
            );
            let raw_row = match grouped_tile {
                Some(gt) => {
                    let pos = bin(
                        setup,
                        Ty::Usize,
                        BinOp::Add,
                        copy(tile.block_row0),
                        copy(in_block),
                    );
                    let clamped_pos = bin(
                        setup,
                        Ty::Usize,
                        BinOp::Min,
                        copy(pos),
                        copy(gt.last_position),
                    );
                    let mapped = emit_grouped_row(setup, gt.groups, clamped_pos);
                    let real = bin(setup, Ty::Bool, BinOp::Lt, copy(mapped), copy(tile.rows));
                    in_bounds = bin(setup, Ty::Bool, BinOp::BitAnd, copy(in_bounds), copy(real));
                    mapped
                }
                None => bin(
                    setup,
                    Ty::Usize,
                    BinOp::Add,
                    copy(tile.block_row0),
                    copy(in_block),
                ),
            };
            let act_row = if act_row_divisor > 1 {
                bin(
                    setup,
                    Ty::Usize,
                    BinOp::Div,
                    copy(raw_row),
                    cu(act_row_divisor),
                )
            } else {
                raw_row
            };
            let clamped_row = bin(
                setup,
                Ty::Usize,
                BinOp::Min,
                copy(act_row),
                copy(max_act_row),
            );
            let src_row_base = bin(
                setup,
                Ty::Usize,
                BinOp::Mul,
                copy(clamped_row),
                copy(tile.k),
            );
            AsyncSlot {
                k_offset,
                k_word_offset,
                lds_word,
                src_row_base,
                in_bounds,
            }
        })
        .collect()
}

/// Direct `AsyncCopyGlobalToLds` slot descriptors for an `[N, K]` packed-word weight tile under
/// `StagePipeline::DoubleAsync`.
pub(super) fn emit_b_async_slots(
    setup: &mut Emit,
    ctx: AsyncSlotCtx<'_>,
    b_tile: StagedTile,
    b_word_offset: usize,
    expert_row0: Option<Local>,
) -> Vec<AsyncSlot> {
    let AsyncSlotCtx {
        l,
        launch,
        tile,
        grouped_tile,
        bytes,
        ..
    } = ctx;
    debug_assert_eq!(b_tile.major, StagedMajor::X);
    debug_assert_eq!(b_tile.stride % 2, 0);
    let copy_elems = (bytes / 2) as usize;
    let copy_words = copy_elems / 2;
    let (_, edge_n) = launch
        .shape
        .micro
        .output_tile(launch.shape.owners.0, launch.shape.owners.1);
    let lane_count = launch.shape.lane_count();
    let runs_per_row = launch.shape.depth / copy_elems;
    let slots = edge_n * runs_per_row / lane_count;
    let block_ok = match grouped_tile {
        Some(gt) => gt.in_grid,
        None => bin(
            setup,
            Ty::Bool,
            BinOp::Lt,
            copy(tile.block),
            copy(tile.blocks),
        ),
    };
    let k_words = bin(setup, Ty::Usize, BinOp::Div, copy(tile.k), cu(2));
    (0..slots)
        .map(|q| {
            let r = bin(setup, Ty::Usize, BinOp::Add, copy(l), cu(q * lane_count));
            let k_chunk = bin(setup, Ty::Usize, BinOp::Rem, copy(r), cu(runs_per_row));
            let k_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_chunk), cu(copy_elems));
            let k_word_offset = bin(setup, Ty::Usize, BinOp::Mul, copy(k_chunk), cu(copy_words));
            let tile_idx = bin(setup, Ty::Usize, BinOp::Div, copy(r), cu(runs_per_row));
            let within = staged_word(
                setup,
                b_tile.major,
                b_tile.stride / 2,
                k_word_offset,
                tile_idx,
            );
            let lds_word = if b_word_offset == 0 {
                within
            } else {
                bin(
                    setup,
                    Ty::Usize,
                    BinOp::Add,
                    copy(within),
                    cu(b_word_offset),
                )
            };
            let in_block = bin(
                setup,
                Ty::Usize,
                BinOp::Add,
                copy(tile.col_base),
                copy(tile_idx),
            );
            let col_ok = bin(
                setup,
                Ty::Bool,
                BinOp::Lt,
                copy(in_block),
                copy(tile.out_per_block),
            );
            let in_bounds = bin(setup, Ty::Bool, BinOp::BitAnd, copy(block_ok), copy(col_ok));
            let row_in_table = bin(
                setup,
                Ty::Usize,
                BinOp::Add,
                copy(tile.block_weight_row0),
                copy(in_block),
            );
            let clamped = bin(
                setup,
                Ty::Usize,
                BinOp::Min,
                copy(row_in_table),
                copy(tile.max_weight_row),
            );
            let weight_row = match expert_row0 {
                Some(row0) => bin(setup, Ty::Usize, BinOp::Add, copy(row0), copy(clamped)),
                None => clamped,
            };
            let src_row_base = bin(
                setup,
                Ty::Usize,
                BinOp::Mul,
                copy(weight_row),
                copy(k_words),
            );
            AsyncSlot {
                k_offset,
                k_word_offset,
                lds_word,
                src_row_base,
                in_bounds,
            }
        })
        .collect()
}

/// Race-free 2-stage CUTLASS-style `cp.async` ring `K` loop (`PROLOGUE..post_loop`):
/// - Pure async (`a_async` and `b_async` both set, 11 blocks): prologue stages `k_start` and `k_start + 1`,
///   steady-state runs `wait_group 1` + `bar.sync`, `dot`, `bar.sync`, `cp.async(kt + 2)`, `commit_group`.
/// - Hybrid async (exactly one operand uses `cp.async` while the other stages synchronously, e.g. `F16`
///   activation via `cp.async` + `Bf16Packed -> F16` weight, 13 blocks): splits the synchronous operand's
///   staging via [`split_reads_for_pipeline`] so its global loads for `kt + 2` are issued in a guarded block
///   *before* `dot(Stage[kt & 1])` (100% overlapping L2/DRAM weight latency with Tensor Core MMA), while the
///   WAR `bar.sync` sits between the global loads and decode/LDS-write (preventing LLVM `opt -O2` from
///   sinking the loads past `dot`).
pub(super) fn emit_async_ring_pipeline(
    al: &mut Alloc,
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    dot: &mut Dot<'_>,
    kt: Local,
    post_loop: u32,
) -> Vec<BasicBlock> {
    if rounds.a_async.is_some() != rounds.b_async.is_some() {
        return emit_hybrid_async_ring_pipeline(al, rounds, weight, dot, kt, post_loop);
    }
    const PROLOGUE_GUARD: u32 = PROLOGUE;
    const PROLOGUE_0: u32 = PROLOGUE + 1;
    const PROLOGUE_1_LOAD: u32 = PROLOGUE + 2;
    const PROLOGUE_1_COMMIT: u32 = PROLOGUE + 3;
    const LOOP_WAIT: u32 = PROLOGUE + 4;
    const LOOP_DOT: u32 = PROLOGUE + 5;
    const LOOP_WAR: u32 = PROLOGUE + 6;
    const LOOP_PREFETCH_CHECK: u32 = PROLOGUE + 7;
    const LOOP_PREFETCH_LOAD: u32 = PROLOGUE + 8;
    const LOOP_COMMIT: u32 = PROLOGUE + 9;
    const ASYNC_EXIT: u32 = PROLOGUE + 10;
    debug_assert_eq!(ASYNC_EXIT + 1, post_loop);

    let [a_tile, b_tile] = rounds.launch.shape.tiles();
    let single_stage_words = (a_tile.len + b_tile.len) / 2;
    let (k_start, kt_end) = match rounds.tile.split {
        Some(split) => (Some(split.k_start), split.k_end),
        None => (None, rounds.tile.kt_count),
    };
    let stage_offset_of = |e: &mut Emit| -> Local {
        let stage_bit = match k_start {
            Some(ks) => {
                let rel = bin(e, Ty::Usize, BinOp::Sub, copy(kt), copy(ks));
                bin(e, Ty::Usize, BinOp::BitAnd, copy(rel), cu(1))
            }
            None => bin(e, Ty::Usize, BinOp::BitAnd, copy(kt), cu(1)),
        };
        bin(
            e,
            Ty::Usize,
            BinOp::Mul,
            copy(stage_bit),
            cu(single_stage_words),
        )
    };
    let round1_local = k_start.map(|_| al.add(Ty::Usize, true));
    let next_kt = al.add(Ty::Usize, true);
    let prefetch_round = al.add(Ty::Usize, true);

    // Block 4: guard `k_start < kt_end` before entering `PROLOGUE_0` so empty `K` never stages round 0.
    let prologue_guard = {
        let mut e = Emit::new(al);
        let has_rounds = match k_start {
            Some(ks) => bin(&mut e, Ty::Bool, BinOp::Lt, copy(ks), copy(kt_end)),
            None => bin(&mut e, Ty::Bool, BinOp::Lt, cu(0), copy(kt_end)),
        };
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_rounds, post_loop, PROLOGUE_0),
        }
    };

    // Block 5: stage round `k_start` -> Stage[0], commit Group 0, test `k_start + 1 < kt_end`.
    let prologue_0 = {
        let mut e = Emit::new(al);
        stage_async_round(rounds, weight, &mut e, k_start, 0, StageOffset::Zero);
        e.push(Statement::AsyncCommitGroup);
        let has_round1 = match (k_start, round1_local) {
            (Some(ks), Some(r1)) => {
                let next = bin(&mut e, Ty::Usize, BinOp::Add, copy(ks), cu(1));
                e.assign(Place::local(r1), Rvalue::Use(copy(next)));
                bin(&mut e, Ty::Bool, BinOp::Lt, copy(r1), copy(kt_end))
            }
            _ => bin(&mut e, Ty::Bool, BinOp::Lt, cu(1), copy(kt_end)),
        };
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_round1, PROLOGUE_1_COMMIT, PROLOGUE_1_LOAD),
        }
    };

    // Block 6: stage round `k_start + 1` -> Stage[1].
    let prologue_1_load = {
        let mut e = Emit::new(al);
        stage_async_round(
            rounds,
            weight,
            &mut e,
            round1_local,
            1,
            StageOffset::Const(single_stage_words),
        );
        BasicBlock {
            statements: e.take(),
            terminator: goto(PROLOGUE_1_COMMIT),
        }
    };

    // Block 7: commit Group 1 (empty when slice has 1 round).
    let prologue_1_commit = BasicBlock {
        statements: vec![Statement::AsyncCommitGroup],
        terminator: goto(LOOP_WAIT),
    };

    // Block 8: RAW wait + barrier (Stage[(kt - k_start) & 1] complete and visible across warps).
    let loop_wait = BasicBlock {
        statements: vec![Statement::AsyncWaitGroup { max_pending: 1 }],
        terminator: barrier(LOOP_DOT),
    };

    // Block 9: dot(Stage[(kt - k_start) & 1]), then exit if `kt + 1 == kt_end`.
    let loop_dot = {
        let mut e = Emit::new(al);
        let stage_off = stage_offset_of(&mut e);
        dot.emit_at(&mut e, stage_off);
        let inc = bin(&mut e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
        e.assign(Place::local(next_kt), Rvalue::Use(copy(inc)));
        let more = bin(&mut e, Ty::Bool, BinOp::Lt, copy(next_kt), copy(kt_end));
        BasicBlock {
            statements: e.take(),
            terminator: guard(more, ASYNC_EXIT, LOOP_WAR),
        }
    };

    // Block 10: WAR barrier before overwriting Stage[(kt - k_start) & 1].
    let loop_war = BasicBlock {
        statements: vec![],
        terminator: barrier(LOOP_PREFETCH_CHECK),
    };

    // Block 11: test `kt + 2 < kt_end`.
    let loop_prefetch_check = {
        let mut e = Emit::new(al);
        let pref = bin(&mut e, Ty::Usize, BinOp::Add, copy(kt), cu(2));
        e.assign(Place::local(prefetch_round), Rvalue::Use(copy(pref)));
        let has_prefetch = bin(
            &mut e,
            Ty::Bool,
            BinOp::Lt,
            copy(prefetch_round),
            copy(kt_end),
        );
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_prefetch, LOOP_COMMIT, LOOP_PREFETCH_LOAD),
        }
    };

    // Block 12: issue round `(kt + 2)` -> Stage[(kt - k_start) & 1].
    let loop_prefetch_load = {
        let mut e = Emit::new(al);
        let stage_off = stage_offset_of(&mut e);
        stage_async_round(
            rounds,
            weight,
            &mut e,
            Some(prefetch_round),
            0,
            StageOffset::Dynamic(stage_off),
        );
        BasicBlock {
            statements: e.take(),
            terminator: goto(LOOP_COMMIT),
        }
    };

    // Block 13: commit group (empty if kt + 2 >= kt_end) and advance kt.
    let loop_commit = {
        let mut e = Emit::new(al);
        e.push(Statement::AsyncCommitGroup);
        e.assign(Place::local(kt), Rvalue::Use(copy(next_kt)));
        BasicBlock {
            statements: e.take(),
            terminator: goto(LOOP_WAIT),
        }
    };

    // Block 14: drain final empty group before post-loop drain/epilogue/return.
    let async_exit = BasicBlock {
        statements: vec![Statement::AsyncWaitGroup { max_pending: 0 }],
        terminator: goto(post_loop),
    };

    let _ = PROLOGUE_GUARD;
    vec![
        prologue_guard,
        prologue_0,
        prologue_1_load,
        prologue_1_commit,
        loop_wait,
        loop_dot,
        loop_war,
        loop_prefetch_check,
        loop_prefetch_load,
        loop_commit,
        async_exit,
    ]
}

/// 13-block hybrid 2-stage async ring (`a_async.is_some() != b_async.is_some()`): issues the synchronous
/// operand's global loads for round `kt + 2` in a guarded block ahead of `dot(Stage[(kt - k_start) & 1])`,
/// then runs decode + LDS writes alongside `cp.async(kt + 2)` after the WAR barrier.
fn emit_hybrid_async_ring_pipeline(
    al: &mut Alloc,
    rounds: &Rounds,
    weight: &mut TiledWeight<'_>,
    dot: &mut Dot<'_>,
    kt: Local,
    post_loop: u32,
) -> Vec<BasicBlock> {
    const PROLOGUE_GUARD: u32 = PROLOGUE;
    const PROLOGUE_0: u32 = PROLOGUE + 1;
    const PROLOGUE_1_LOAD: u32 = PROLOGUE + 2;
    const PROLOGUE_1_COMMIT: u32 = PROLOGUE + 3;
    const LOOP_WAIT: u32 = PROLOGUE + 4;
    const LOOP_ISSUE_CHECK: u32 = PROLOGUE + 5;
    const LOOP_SYNC_ISSUE: u32 = PROLOGUE + 6;
    const LOOP_DOT: u32 = PROLOGUE + 7;
    const LOOP_WAR: u32 = PROLOGUE + 8;
    const LOOP_PREFETCH_CHECK: u32 = PROLOGUE + 9;
    const LOOP_PREFETCH_LOAD: u32 = PROLOGUE + 10;
    const LOOP_COMMIT: u32 = PROLOGUE + 11;
    const ASYNC_EXIT: u32 = PROLOGUE + 12;
    debug_assert_eq!(ASYNC_EXIT + 1, post_loop);

    let [a_tile, b_tile] = rounds.launch.shape.tiles();
    let single_stage_words = (a_tile.len + b_tile.len) / 2;
    let (k_start, kt_end) = match rounds.tile.split {
        Some(split) => (Some(split.k_start), split.k_end),
        None => (None, rounds.tile.kt_count),
    };
    let stage_offset_of = |e: &mut Emit| -> Local {
        let stage_bit = match k_start {
            Some(ks) => {
                let rel = bin(e, Ty::Usize, BinOp::Sub, copy(kt), copy(ks));
                bin(e, Ty::Usize, BinOp::BitAnd, copy(rel), cu(1))
            }
            None => bin(e, Ty::Usize, BinOp::BitAnd, copy(kt), cu(1)),
        };
        bin(
            e,
            Ty::Usize,
            BinOp::Mul,
            copy(stage_bit),
            cu(single_stage_words),
        )
    };
    let round1_local = k_start.map(|_| al.add(Ty::Usize, true));
    let next_kt = al.add(Ty::Usize, true);
    let prefetch_round = al.add(Ty::Usize, true);
    let has_prefetch = al.add(Ty::Bool, true);
    let stage_off_local = al.add(Ty::Usize, true);

    let mut sync_e = Emit::new(al);
    let sync_writes = stage_async_sync_only(rounds, weight, &mut sync_e, Some(prefetch_round), 0);
    let (sync_issue, sync_consume) = split_reads_for_pipeline(sync_e.take());
    let init_crossing = zero_init_crossing_locals(al, &sync_issue, &sync_consume, &sync_writes);

    // Block 4: guard `k_start < kt_end`.
    let prologue_guard = {
        let mut e = Emit::new(al);
        let has_rounds = match k_start {
            Some(ks) => bin(&mut e, Ty::Bool, BinOp::Lt, copy(ks), copy(kt_end)),
            None => bin(&mut e, Ty::Bool, BinOp::Lt, cu(0), copy(kt_end)),
        };
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_rounds, post_loop, PROLOGUE_0),
        }
    };

    // Block 5: zero-init crossing locals, stage round `k_start` -> Stage[0], commit Group 0.
    let prologue_0 = {
        let mut e = Emit::new(al);
        for stmt in init_crossing {
            e.push(stmt);
        }
        stage_async_round(rounds, weight, &mut e, k_start, 0, StageOffset::Zero);
        e.push(Statement::AsyncCommitGroup);
        let has_round1 = match (k_start, round1_local) {
            (Some(ks), Some(r1)) => {
                let next = bin(&mut e, Ty::Usize, BinOp::Add, copy(ks), cu(1));
                e.assign(Place::local(r1), Rvalue::Use(copy(next)));
                bin(&mut e, Ty::Bool, BinOp::Lt, copy(r1), copy(kt_end))
            }
            _ => bin(&mut e, Ty::Bool, BinOp::Lt, cu(1), copy(kt_end)),
        };
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_round1, PROLOGUE_1_COMMIT, PROLOGUE_1_LOAD),
        }
    };

    // Block 6: stage round `k_start + 1` -> Stage[1].
    let prologue_1_load = {
        let mut e = Emit::new(al);
        stage_async_round(
            rounds,
            weight,
            &mut e,
            round1_local,
            1,
            StageOffset::Const(single_stage_words),
        );
        BasicBlock {
            statements: e.take(),
            terminator: goto(PROLOGUE_1_COMMIT),
        }
    };

    // Block 7: commit Group 1.
    let prologue_1_commit = BasicBlock {
        statements: vec![Statement::AsyncCommitGroup],
        terminator: goto(LOOP_WAIT),
    };

    // Block 8: RAW wait + barrier (Stage[(kt - k_start) & 1] complete and visible).
    let loop_wait = BasicBlock {
        statements: vec![Statement::AsyncWaitGroup { max_pending: 1 }],
        terminator: barrier(LOOP_ISSUE_CHECK),
    };

    // Block 9: compute `prefetch_round = kt + 2`, branch to issue sync global loads before `dot`.
    let loop_issue_check = {
        let mut e = Emit::new(al);
        let pref = bin(&mut e, Ty::Usize, BinOp::Add, copy(kt), cu(2));
        e.assign(Place::local(prefetch_round), Rvalue::Use(copy(pref)));
        let cond = bin(
            &mut e,
            Ty::Bool,
            BinOp::Lt,
            copy(prefetch_round),
            copy(kt_end),
        );
        e.assign(Place::local(has_prefetch), Rvalue::Use(copy(cond)));
        BasicBlock {
            statements: e.take(),
            terminator: guard(has_prefetch, LOOP_DOT, LOOP_SYNC_ISSUE),
        }
    };

    // Block 10: issue synchronous operand's global loads for round `kt + 2` ahead of `dot`.
    let loop_sync_issue = BasicBlock {
        statements: sync_issue,
        terminator: goto(LOOP_DOT),
    };

    // Block 11: dot(Stage[(kt - k_start) & 1]) while sync loads of `kt + 2` are in flight.
    let loop_dot = {
        let mut e = Emit::new(al);
        e.push(Statement::SchedulingBoundary);
        let stage_off = stage_offset_of(&mut e);
        e.assign(Place::local(stage_off_local), Rvalue::Use(copy(stage_off)));
        dot.emit_at(&mut e, stage_off_local);
        let inc = bin(&mut e, Ty::Usize, BinOp::Add, copy(kt), cu(1));
        e.assign(Place::local(next_kt), Rvalue::Use(copy(inc)));
        let more = bin(&mut e, Ty::Bool, BinOp::Lt, copy(next_kt), copy(kt_end));
        BasicBlock {
            statements: e.take(),
            terminator: guard(more, ASYNC_EXIT, LOOP_WAR),
        }
    };

    // Block 12: WAR barrier before overwriting Stage[(kt - k_start) & 1].
    let loop_war = BasicBlock {
        statements: vec![],
        terminator: barrier(LOOP_PREFETCH_CHECK),
    };

    // Block 13: guard `kt + 2 < kt_end` before issuing `cp.async` and writing decoded sync values.
    let loop_prefetch_check = BasicBlock {
        statements: vec![],
        terminator: guard(has_prefetch, LOOP_COMMIT, LOOP_PREFETCH_LOAD),
    };

    // Block 14: issue `cp.async(kt + 2)` and decode + write preloaded sync operand to Stage[(kt - k_start) & 1].
    let loop_prefetch_load = {
        let mut e = Emit::new(al);
        stage_async_direct_only(
            rounds,
            weight,
            &mut e,
            Some(prefetch_round),
            0,
            StageOffset::Dynamic(stage_off_local),
        );
        for stmt in sync_consume {
            e.push(stmt);
        }
        write_staged_at(&mut e, &sync_writes, StageOffset::Dynamic(stage_off_local));
        BasicBlock {
            statements: e.take(),
            terminator: goto(LOOP_COMMIT),
        }
    };

    // Block 15: commit group and advance `kt`.
    let loop_commit = {
        let mut e = Emit::new(al);
        e.push(Statement::AsyncCommitGroup);
        e.assign(Place::local(kt), Rvalue::Use(copy(next_kt)));
        BasicBlock {
            statements: e.take(),
            terminator: goto(LOOP_WAIT),
        }
    };

    // Block 16: drain final empty group before epilogue.
    let async_exit = BasicBlock {
        statements: vec![Statement::AsyncWaitGroup { max_pending: 0 }],
        terminator: goto(post_loop),
    };

    let _ = PROLOGUE_GUARD;
    vec![
        prologue_guard,
        prologue_0,
        prologue_1_load,
        prologue_1_commit,
        loop_wait,
        loop_issue_check,
        loop_sync_issue,
        loop_dot,
        loop_war,
        loop_prefetch_check,
        loop_prefetch_load,
        loop_commit,
        async_exit,
    ]
}
