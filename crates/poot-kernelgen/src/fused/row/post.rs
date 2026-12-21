//! Multi-arm row-wise fused kernel synthesizer with optional per-arm rotary position embedding and
//! in-place state-write sinks (`WriteSlice` / `ScatterRows`).

use std::collections::HashMap;

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, COLLECTIVE_LANES, Constant, IndexAxis, Local, Operand, Place,
    Rvalue, Statement, Terminator, Ty, UnOp, WorkgroupLocalDecl,
};
use poot_target::{BufferStorage, RoundingConversions};

use super::{
    LeafAddr, LeafView, OutputSpace, ReduceCombine, RowBase, emit_leaf_row_base,
    emit_reduction_combine, foreign_row_operand, local_for_leaf,
};
use crate::KernelGenError;
use crate::fused::{
    FloatOp, FusedInput, FusedScalarOp, RowKind, RowOp, RowReduce, RowValue, emit_scalar_op,
    is_commutative_float_binop,
};
use crate::helpers::{
    Alloc, BodySize, WeightLane, copy, elem, guard, ld, lds_tree_block_count, local,
    row_major_strides, slice_dtype, view_eff_strides,
};
use crate::request::{KernelRowRotary, KernelRowSink, KernelSliceIndex, RowArmSpec, RowArmsSpec};

/// Maximum row width supported for LDS rotary staging (`4 * 1024 = 4096` bytes).
pub(crate) const MAX_ROTARY_ROW_COLS: usize = 1024;

/// Maximum per-lane unroll iterations when register-caching leaves within an arm.
const ARM_UNROLL_MAX_ITERS: usize = 8;

/// Placeholder target index patched to the shared exit block after all arms are emitted.
const EXIT_SENTINEL: u32 = u32::MAX;

/// Conservative upper bound on the [`BodySize`] emitted by [`fused_row_arms`].
pub(crate) fn row_arms_size(spec: &RowArmsSpec) -> BodySize {
    let mut total = BodySize {
        instructions: 64,
        locals: 32usize
            .saturating_add(spec.n_reads)
            .saturating_add(spec.arms.len()),
    };
    let w = spec.width.max(1);
    let iters = spec.n_cols.div_ceil(w).clamp(1, ARM_UNROLL_MAX_ITERS);
    let reduce_blocks = if spec.subgroup_reduce {
        16usize
    } else {
        lds_tree_block_count(w) as usize * 8 + 16
    };
    for arm in &spec.arms {
        let reductions = arm
            .steps
            .iter()
            .filter(|step| matches!(step, RowOp::Reduce { .. }))
            .count();
        let step_size = arm
            .steps
            .iter()
            .fold(BodySize::default(), |acc, step| match step {
                RowOp::Pointwise { op, .. } => acc.plus(op.step_size()),
                RowOp::Reduce { .. } => acc.plus(BodySize {
                    instructions: reduce_blocks,
                    locals: reduce_blocks,
                }),
                RowOp::ScalarLeaf { .. } => acc.plus(BodySize {
                    instructions: 36,
                    locals: 36,
                }),
            });
        let passes = reductions.saturating_add(1);
        let arm_per_pass = step_size
            .plus(BodySize {
                instructions: spec.n_reads.saturating_mul(36).saturating_add(48),
                locals: spec.n_reads.saturating_mul(36).saturating_add(48),
            })
            .times(iters.saturating_mul(passes));
        let rotary_cost = if arm.rotary.is_some() {
            BodySize {
                instructions: 96usize.saturating_mul(iters),
                locals: 64usize.saturating_mul(iters),
            }
        } else {
            BodySize::default()
        };
        let sink_cost = BodySize {
            instructions: 64usize.saturating_mul(iters),
            locals: 48usize.saturating_mul(iters),
        };
        total = total
            .plus(arm_per_pass)
            .plus(rotary_cost)
            .plus(sink_cost)
            .plus(BodySize {
                instructions: 48,
                locals: 32,
            });
    }
    total
}

/// Emit `valid = a && b` as a `Ty::Bool` local without short-circuit control flow.
fn emit_bool_and(a: Local, b: Local, al: &mut Alloc, stmts: &mut Vec<Statement>) -> Local {
    let au = al.add(Ty::U32, false);
    let bu = al.add(Ty::U32, false);
    let both = al.add(Ty::U32, false);
    let res = al.add(Ty::Bool, false);
    stmts.push(Statement::Assign(
        Place::local(au),
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(Place::local(a)),
        },
    ));
    stmts.push(Statement::Assign(
        Place::local(bu),
        Rvalue::Cast {
            to: Ty::U32,
            operand: copy(Place::local(b)),
        },
    ));
    stmts.push(Statement::Assign(
        Place::local(both),
        Rvalue::BinaryOp(
            BinOp::BitAnd,
            copy(Place::local(au)),
            copy(Place::local(bu)),
        ),
    ));
    stmts.push(Statement::Assign(
        Place::local(res),
        Rvalue::BinaryOp(
            BinOp::Ne,
            copy(Place::local(both)),
            Operand::Const(Constant::U32(0)),
        ),
    ));
    res
}

/// Classify each slot of one arm (`0..n_reads` leaves, then `n_reads..n_reads + steps.len()`) as
/// `Row` or `Scalar`.
fn arm_kinds(n_reads: usize, steps: &[RowOp]) -> Vec<RowKind> {
    let mut kind = vec![RowKind::Row; n_reads + steps.len()];
    for (s, step) in steps.iter().enumerate() {
        kind[n_reads + s] = match step {
            RowOp::Reduce { .. } | RowOp::ScalarLeaf { .. } => RowKind::Scalar,
            RowOp::Pointwise { inputs, .. } => {
                let any_row = inputs.iter().any(|inp| match inp {
                    FusedInput::Leaf(_) => true,
                    FusedInput::Step(st) => {
                        kind.get(n_reads + st.index()).copied() == Some(RowKind::Row)
                    }
                    FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                        false
                    }
                });
                if any_row {
                    RowKind::Row
                } else {
                    RowKind::Scalar
                }
            }
        };
    }
    kind
}

/// Mark read leaves transitively referenced by `slot` within an arm's `Row` steps.
fn mark_arm_leaves(
    n_reads: usize,
    steps: &[RowOp],
    kind: &[RowKind],
    slot: usize,
    used: &mut [bool],
) {
    if slot < n_reads {
        used[slot] = true;
        return;
    }
    if kind[slot] == RowKind::Scalar {
        return;
    }
    if let RowOp::Pointwise { inputs, .. } = &steps[slot - n_reads] {
        for inp in inputs {
            match inp {
                FusedInput::Leaf(j) => used[j.index()] = true,
                FusedInput::Step(s) => {
                    mark_arm_leaves(n_reads, steps, kind, n_reads + s.index(), used)
                }
                FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {}
            }
        }
    }
}

/// Evaluation context for one arm's row steps.
struct ArmEvalCtx<'a> {
    n_reads: usize,
    steps: &'a [RowOp],
    kind: &'a [RowKind],
    leaf_addrs: &'a [Option<LeafAddr>],
    lanes: &'a [Option<WeightLane>],
    scalar_reg: &'a [Option<Local>],
    conversions: RoundingConversions,
}

/// Per-iteration register-cache slices passed into [`emit_arm_value`].
#[derive(Clone, Copy)]
struct ArmCache<'a> {
    write: &'a [Option<Local>],
    read: &'a [Option<Local>],
}

fn emit_arm_value(
    ctx: &ArmEvalCtx<'_>,
    slot: usize,
    col: Local,
    cache: ArmCache<'_>,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    memo: &mut HashMap<usize, Local>,
) -> Result<Local, KernelGenError> {
    if let Some(&cached) = memo.get(&slot) {
        return Ok(cached);
    }
    let n = ctx.n_reads;
    let res = if slot < n {
        if let Some(reg) = cache.read[slot] {
            reg
        } else {
            let addr = ctx.leaf_addrs[slot].ok_or(KernelGenError::Unsupported {
                request: "fused_row_arms",
                reason: "float row step references a non-float read parameter",
            })?;
            let lane = ctx.lanes[slot].ok_or(KernelGenError::Unsupported {
                request: "fused_row_arms",
                reason: "float row step references a non-float read lane",
            })?;
            let off = addr.row_base.offset_at_col(col, addr.col_stride, al, stmts);
            let v = al.add(Ty::F32, false);
            stmts.extend(lane.read(al, ctx.conversions, local_for_leaf(slot), off, v));
            if let Some(dst) = cache.write[slot] {
                stmts.push(Statement::Assign(
                    Place::local(dst),
                    Rvalue::Use(copy(Place::local(v))),
                ));
            }
            v
        }
    } else if ctx.kind[slot] == RowKind::Scalar {
        ctx.scalar_reg[slot].expect("arm scalar computed before use")
    } else {
        let RowOp::Pointwise { op, inputs } = &ctx.steps[slot - n] else {
            unreachable!("a Row-kind arm step must be Pointwise");
        };
        let mut step_inputs: std::borrow::Cow<'_, [FusedInput]> =
            std::borrow::Cow::Borrowed(inputs);
        if let FusedScalarOp::Binary(b) = *op
            && is_commutative_float_binop(b)
            && inputs.len() == 2
        {
            let key = |inp: &FusedInput| match *inp {
                FusedInput::Leaf(j) => (0u8, j.index(), 0u32),
                FusedInput::LeafLane { leaf, lane } => (1, leaf.index(), lane.index() as u32),
                FusedInput::Step(s) => (2, s.index(), 0),
                FusedInput::Lit(v) => (3, 0, v.to_bits()),
                FusedInput::LitI32(v) => (4, 0, v as u32),
            };
            if key(&inputs[0]) > key(&inputs[1]) {
                step_inputs = std::borrow::Cow::Owned(vec![inputs[1], inputs[0]]);
            }
        }
        let mut operands = Vec::with_capacity(step_inputs.len());
        for inp in step_inputs.iter() {
            operands.push(match inp {
                FusedInput::Leaf(j) => copy(Place::local(emit_arm_value(
                    ctx,
                    j.index(),
                    col,
                    cache,
                    al,
                    stmts,
                    memo,
                )?)),
                FusedInput::Step(s) => copy(Place::local(emit_arm_value(
                    ctx,
                    n + s.index(),
                    col,
                    cache,
                    al,
                    stmts,
                    memo,
                )?)),
                FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                    return Err(foreign_row_operand(inp));
                }
            });
        }
        let out = al.add(Ty::F32, false);
        emit_scalar_op(
            out,
            FloatOp::new(*op)?,
            &operands,
            ctx.conversions,
            al,
            stmts,
        );
        out
    };
    memo.insert(slot, res);
    Ok(res)
}

/// Emit `if cond { then_fn } else { else_fn }` into `(blocks, pending)` so subsequent statements
/// land at the merge block.
fn emit_if_else<FT, FE>(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    cond: Local,
    then_fn: FT,
    else_fn: FE,
) -> Result<(), KernelGenError>
where
    FT: FnOnce(&mut Alloc, &mut Vec<BasicBlock>, &mut Vec<Statement>) -> Result<(), KernelGenError>,
    FE: FnOnce(&mut Alloc, &mut Vec<BasicBlock>, &mut Vec<Statement>) -> Result<(), KernelGenError>,
{
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let head_idx = blocks.len();
    let then_start = bid(head_idx + 1);
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: guard(cond, EXIT_SENTINEL, then_start),
    });
    then_fn(al, blocks, pending)?;
    let then_tail_idx = blocks.len();
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Goto {
            target: BlockId {
                index: EXIT_SENTINEL,
            },
        },
    });
    let else_start = bid(blocks.len());
    if let Terminator::SwitchInt { targets, .. } = &mut blocks[head_idx].terminator {
        targets.branches[0].1 = BlockId { index: else_start };
    }
    else_fn(al, blocks, pending)?;
    let else_tail_idx = blocks.len();
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Goto {
            target: BlockId {
                index: EXIT_SENTINEL,
            },
        },
    });
    let merge_id = bid(blocks.len());
    blocks[then_tail_idx].terminator = Terminator::Goto {
        target: BlockId { index: merge_id },
    };
    blocks[else_tail_idx].terminator = Terminator::Goto {
        target: BlockId { index: merge_id },
    };
    Ok(())
}

/// Emit `if cond { then_fn }` where `then_fn` may itself emit multiple basic blocks.
fn emit_if_then_blocks<FT>(
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    cond: Local,
    then_fn: FT,
) -> Result<(), KernelGenError>
where
    FT: FnOnce(&mut Vec<BasicBlock>, &mut Vec<Statement>) -> Result<(), KernelGenError>,
{
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let head_idx = blocks.len();
    let then_start = bid(head_idx + 1);
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: guard(cond, EXIT_SENTINEL, then_start),
    });
    then_fn(blocks, pending)?;
    let then_tail_idx = blocks.len();
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Goto {
            target: BlockId {
                index: EXIT_SENTINEL,
            },
        },
    });
    let merge_id = bid(blocks.len());
    if let Terminator::SwitchInt { targets, .. } = &mut blocks[head_idx].terminator {
        targets.branches[0].1 = BlockId { index: merge_id };
    }
    blocks[then_tail_idx].terminator = Terminator::Goto {
        target: BlockId { index: merge_id },
    };
    Ok(())
}

/// Configuration for [`emit_arm_col_pass`].
struct ArmColPass<'a> {
    n_cols: usize,
    width: usize,
    lane: Local,
    cmp: Local,
    n_reads: usize,
    unroll_iters: Option<usize>,
    cache_per_iter: Option<&'a [Vec<Option<Local>>]>,
    writes_cache: bool,
}

/// Emit one column walk over `0..pass.n_cols` for `pass.lane` with workgroup width `pass.width`.
/// When `pass.unroll_iters` is `Some(iters)`, unrolls `iters` steps and passes each iteration's
/// cache slice; otherwise emits a compact strided `while col < n_cols` loop.
fn emit_arm_col_pass<F>(
    pass: ArmColPass<'_>,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    mut body_fn: F,
) -> Result<(), KernelGenError>
where
    F: FnMut(
        Local,
        ArmCache<'_>,
        &mut Alloc,
        &mut Vec<BasicBlock>,
        &mut Vec<Statement>,
    ) -> Result<(), KernelGenError>,
{
    let n_cols = pass.n_cols;
    let w = pass.width;
    let lane = pass.lane;
    let cmp = pass.cmp;
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let empty: Vec<Option<Local>> = vec![None; pass.n_reads];

    if let Some(iters) = pass.unroll_iters {
        for iter in 0..iters {
            let col = if iter == 0 {
                lane
            } else {
                let c = al.add(Ty::Usize, false);
                pending.push(Statement::Assign(
                    Place::local(c),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(lane)), cu(iter * w)),
                ));
                c
            };
            let cache = match pass.cache_per_iter {
                Some(caches) if pass.writes_cache => ArmCache {
                    write: caches[iter].as_slice(),
                    read: empty.as_slice(),
                },
                Some(caches) => ArmCache {
                    write: empty.as_slice(),
                    read: caches[iter].as_slice(),
                },
                None => ArmCache {
                    write: empty.as_slice(),
                    read: empty.as_slice(),
                },
            };
            if (iter + 1) * w <= n_cols {
                body_fn(col, cache, al, blocks, pending)?;
            } else {
                pending.push(Statement::Assign(
                    Place::local(cmp),
                    Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(col)), cu(n_cols)),
                ));
                emit_if_then_blocks(blocks, pending, cmp, |blocks, pending| {
                    body_fn(col, cache, al, blocks, pending)
                })?;
            }
        }
        return Ok(());
    }

    let col_var = al.add(Ty::Usize, true);
    let col_next = al.add(Ty::Usize, false);
    pending.push(Statement::Assign(
        Place::local(col_var),
        Rvalue::Use(copy(Place::local(lane))),
    ));
    let header_idx = blocks.len() + 1;
    let header_id = bid(header_idx);
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Goto {
            target: BlockId { index: header_id },
        },
    });
    let body_start = bid(header_idx + 1);
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(col_var)), cu(n_cols)),
        )],
        terminator: guard(cmp, EXIT_SENTINEL, body_start),
    });
    let empty_cache = ArmCache {
        write: &empty,
        read: &empty,
    };
    body_fn(col_var, empty_cache, al, blocks, pending)?;
    pending.push(Statement::Assign(
        Place::local(col_next),
        Rvalue::BinaryOp(BinOp::Add, copy(Place::local(col_var)), cu(w)),
    ));
    pending.push(Statement::Assign(
        Place::local(col_var),
        Rvalue::Use(copy(Place::local(col_next))),
    ));
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Goto {
            target: BlockId { index: header_id },
        },
    });
    let after_loop_id = bid(blocks.len());
    if let Terminator::SwitchInt { targets, .. } = &mut blocks[header_idx].terminator {
        targets.branches[0].1 = BlockId {
            index: after_loop_id,
        };
    }
    Ok(())
}

/// Emit conversion from `Ty::F32` to `out_ty` (`F32`, `F16`, or `BF16`) and store to
/// `out_param[dst_idx]`.
fn emit_store_elem(
    out_param: Local,
    out_ty: &Ty,
    dst_idx: Local,
    val_f32: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) {
    let stored = if *out_ty == Ty::F32 {
        val_f32
    } else {
        let narrowed = al.add(out_ty.clone(), false);
        stmts.push(Statement::Assign(
            Place::local(narrowed),
            Rvalue::Cast {
                to: out_ty.clone(),
                operand: copy(Place::local(val_f32)),
            },
        ));
        narrowed
    };
    stmts.push(Statement::Assign(
        elem(out_param, dst_idx),
        Rvalue::Use(copy(Place::local(stored))),
    ));
}

/// Validate `spec` preconditions before emitting any KIR statements.
fn validate_row_arms_spec(spec: &RowArmsSpec) -> Result<(), KernelGenError> {
    const GEN: &str = "fused_row_arms";
    if spec.n_cols == 0 {
        return Err(KernelGenError::BelowMinimum {
            generator: GEN,
            what: "n_cols".to_string(),
            value: 0,
            min: 1,
        });
    }
    if spec.arms.is_empty() {
        return Err(KernelGenError::BelowMinimum {
            generator: GEN,
            what: "arms".to_string(),
            value: 0,
            min: 1,
        });
    }
    if spec.read_storage.len() != spec.n_reads || spec.read_views.len() != spec.n_reads {
        return Err(KernelGenError::CountMismatch {
            generator: GEN,
            what: "read storage/view count".to_string(),
            expected: spec.n_reads,
            actual: spec.read_storage.len(),
        });
    }
    let w = spec.width;
    if w < 1 {
        return Err(KernelGenError::BelowMinimum {
            generator: GEN,
            what: "workgroup width".to_string(),
            value: w,
            min: 1,
        });
    }
    let collective = COLLECTIVE_LANES as usize;
    if spec.subgroup_reduce
        && (w < collective || w > collective * collective || !w.is_power_of_two())
    {
        return Err(KernelGenError::Unsupported {
            request: GEN,
            reason: "subgroup row reduction requires a power-of-two width in 32..=1024",
        });
    }
    for arm in &spec.arms {
        if arm.num_rows == 0 || arm.row_shape.last() != Some(&spec.n_cols) {
            return Err(KernelGenError::Unsupported {
                request: GEN,
                reason: "every arm must have non-zero rows and last axis equal to n_cols",
            });
        }
        if arm.post_shape.last() != Some(&spec.n_cols) {
            return Err(KernelGenError::Unsupported {
                request: GEN,
                reason: "arm post_shape last axis must equal n_cols",
            });
        }
        if let Some(rotary) = &arm.rotary {
            if spec.n_cols > MAX_ROTARY_ROW_COLS {
                return Err(KernelGenError::ExceedsBound {
                    generator: GEN,
                    what: "rotary n_cols".to_string(),
                    value: spec.n_cols,
                    bound: MAX_ROTARY_ROW_COLS,
                });
            }
            if rotary.rot == 0 || !rotary.rot.is_multiple_of(2) || rotary.rot > spec.n_cols {
                return Err(KernelGenError::Unsupported {
                    request: GEN,
                    reason: "rotary width must be even and in 2..=n_cols",
                });
            }
            if rotary.cos_read.index() >= spec.n_reads || rotary.sin_read.index() >= spec.n_reads {
                return Err(KernelGenError::ExceedsBound {
                    generator: GEN,
                    what: "rotary cos/sin read index".to_string(),
                    value: rotary.cos_read.index().max(rotary.sin_read.index()),
                    bound: spec.n_reads.saturating_sub(1),
                });
            }
        }
        match &arm.sink {
            KernelRowSink::Dense { out_ty } => {
                if !matches!(out_ty, Ty::F32 | Ty::F16 | Ty::BF16) {
                    return Err(KernelGenError::Unsupported {
                        request: GEN,
                        reason: "dense arm output must be F32, F16, or BF16",
                    });
                }
            }
            KernelRowSink::WriteSlice {
                out_ty,
                base_shape,
                axis,
                index,
            } => {
                if !matches!(out_ty, Ty::F32 | Ty::F16 | Ty::BF16) {
                    return Err(KernelGenError::Unsupported {
                        request: GEN,
                        reason: "WriteSlice sink output must be F32, F16, or BF16",
                    });
                }
                if base_shape.len() < 2
                    || *axis >= base_shape.len() - 1
                    || base_shape.last() != Some(&spec.n_cols)
                {
                    return Err(KernelGenError::Unsupported {
                        request: GEN,
                        reason: "WriteSlice sink axis must precede last axis n_cols",
                    });
                }
                if let KernelSliceIndex::Runtime(idx) = index
                    && idx.index() >= spec.n_reads
                {
                    return Err(KernelGenError::ExceedsBound {
                        generator: GEN,
                        what: "WriteSlice runtime index read".to_string(),
                        value: idx.index(),
                        bound: spec.n_reads.saturating_sub(1),
                    });
                }
            }
            KernelRowSink::ScatterRows {
                out_ty,
                pool_rows,
                slots_read,
            } => {
                if !matches!(out_ty, Ty::F32 | Ty::F16 | Ty::BF16) || *pool_rows == 0 {
                    return Err(KernelGenError::Unsupported {
                        request: GEN,
                        reason: "ScatterRows sink requires non-empty F32/F16/BF16 pool",
                    });
                }
                if slots_read.index() >= spec.n_reads {
                    return Err(KernelGenError::ExceedsBound {
                        generator: GEN,
                        what: "ScatterRows slots read".to_string(),
                        value: slots_read.index(),
                        bound: spec.n_reads.saturating_sub(1),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Synthesize a multi-arm fused row kernel with optional per-arm reductions, half-split RoPE, and
/// in-place state-write sinks (`WriteSlice` / `ScatterRows`).
pub(crate) fn fused_row_arms(
    name: &str,
    spec: &RowArmsSpec,
    x_groups: usize,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    validate_row_arms_spec(spec)?;
    let n_reads = spec.n_reads;
    let n_cols = spec.n_cols;
    let w = spec.width;
    let collective = COLLECTIVE_LANES as usize;
    let total_rows: usize = spec.arms.iter().map(|arm| arm.num_rows).sum();

    let any_reduce = spec
        .arms
        .iter()
        .any(|arm| arm.steps.iter().any(|s| matches!(s, RowOp::Reduce { .. })));
    let any_rotary = spec.arms.iter().any(|arm| arm.rotary.is_some());
    let reduce_lds_len = if any_reduce {
        if spec.subgroup_reduce {
            let num_sg = w / collective;
            if num_sg > 1 { num_sg } else { 0 }
        } else if w > 1 {
            w
        } else {
            0
        }
    } else {
        0
    };
    let rotary_lds_array: u8 = if reduce_lds_len > 0 { 1 } else { 0 };

    // Build parameter list: read params (1..=n_reads), then write params (n_reads+1..=n_reads+arms.len()).
    let mut locals = vec![ld(Ty::Unit, false)];
    let mut lanes: Vec<Option<WeightLane>> = Vec::with_capacity(n_reads);
    for &storage in &spec.read_storage {
        if storage == BufferStorage::i32() {
            locals.push(ld(slice_dtype(Ty::I32, false), false));
            lanes.push(None);
        } else {
            let lane = WeightLane::of("fused_row_arms", storage)?;
            locals.push(lane.param());
            lanes.push(Some(lane));
        }
    }
    for arm in &spec.arms {
        let out_ty = match &arm.sink {
            KernelRowSink::Dense { out_ty }
            | KernelRowSink::WriteSlice { out_ty, .. }
            | KernelRowSink::ScatterRows { out_ty, .. } => out_ty.clone(),
        };
        locals.push(ld(slice_dtype(out_ty, true), true));
    }

    let mut al = Alloc::new(locals);
    let write_local = |arm_idx: usize| local((n_reads + 1 + arm_idx) as u32);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let wg_row = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let partial = al.add(Ty::F32, true);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut pending: Vec<Statement> = Vec::new();
    let bid = |body_idx: usize| (4 + body_idx) as u32;

    let mut arm_row_start = 0usize;
    for (arm_idx, arm) in spec.arms.iter().enumerate() {
        let arm_row_end = arm_row_start + arm.num_rows;
        let is_last_arm = arm_idx + 1 == spec.arms.len();
        let dispatch_block_idx = if !is_last_arm {
            let in_arm = al.add(Ty::Bool, false);
            pending.push(Statement::Assign(
                Place::local(in_arm),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(wg_row)), cu(arm_row_end)),
            ));
            let idx = blocks.len();
            let arm_body_start = bid(idx + 1);
            blocks.push(BasicBlock {
                statements: std::mem::take(&mut pending),
                terminator: guard(in_arm, EXIT_SENTINEL, arm_body_start),
            });
            Some(idx)
        } else {
            None
        };

        // Compute uniform local row index within this arm (`0..arm.num_rows`).
        let arm_row = if arm_row_start == 0 {
            wg_row
        } else {
            let r = al.add(Ty::Usize, false);
            pending.push(Statement::Assign(
                Place::local(r),
                Rvalue::BinaryOp(BinOp::Sub, copy(Place::local(wg_row)), cu(arm_row_start)),
            ));
            r
        };

        emit_single_arm(
            ArmEmitCtx {
                spec,
                arm,
                arm_row,
                lane,
                cmp,
                partial,
                out_param: write_local(arm_idx),
                lanes: &lanes,
                rotary_lds_array,
                conversions,
            },
            &mut al,
            &mut blocks,
            &mut pending,
        )?;

        // Arm ends by jumping to the shared exit block.
        blocks.push(BasicBlock {
            statements: std::mem::take(&mut pending),
            terminator: Terminator::Goto {
                target: BlockId {
                    index: EXIT_SENTINEL,
                },
            },
        });

        if let Some(disp_idx) = dispatch_block_idx {
            let next_arm_block = bid(blocks.len());
            if let Terminator::SwitchInt { targets, .. } = &mut blocks[disp_idx].terminator {
                targets.branches[0].1 = BlockId {
                    index: next_arm_block,
                };
            }
        }
        arm_row_start = arm_row_end;
    }

    let exit_id = bid(blocks.len());
    for block in &mut blocks {
        match &mut block.terminator {
            Terminator::Goto { target } if target.index == EXIT_SENTINEL => {
                target.index = exit_id;
            }
            Terminator::SwitchInt { targets, .. } => {
                for (_, target) in &mut targets.branches {
                    if target.index == EXIT_SENTINEL {
                        target.index = exit_id;
                    }
                }
                if targets.otherwise.index == EXIT_SENTINEL {
                    targets.otherwise.index = exit_id;
                }
            }
            _ => {}
        }
    }

    let thread_index = |destination: Local, dim: IndexAxis, target: u32| BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(destination),
            dim,
            target: BlockId { index: target },
        },
    };
    let bb0 = thread_index(gx, IndexAxis::GroupX, 1);
    let bb1 = thread_index(gy, IndexAxis::GroupY, 2);
    let bb2 = thread_index(lane, IndexAxis::LocalX, 3);
    let bb3 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(wg_row),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(x_groups)),
            ),
            Statement::Assign(
                Place::local(wg_row),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(wg_row)),
                    copy(Place::local(gx)),
                ),
            ),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(wg_row)), cu(total_rows)),
            ),
        ],
        terminator: guard(cmp, exit_id, bid(0)),
    };

    let mut all = vec![bb0, bb1, bb2, bb3];
    all.append(&mut blocks);
    all.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    let mut body = Body::new(name, (n_reads + spec.arms.len()) as u32, al.locals, all);
    body.workgroup_size = [w as u32, 1, 1];
    let mut wg_locals = Vec::new();
    if reduce_lds_len > 0 {
        wg_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: reduce_lds_len as u32,
        });
    }
    if any_rotary {
        wg_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: n_cols as u32,
        });
    }
    body.workgroup_locals = wg_locals;
    Ok(body)
}

/// Per-arm context passed to [`emit_single_arm`].
struct ArmEmitCtx<'a> {
    spec: &'a RowArmsSpec,
    arm: &'a RowArmSpec,
    arm_row: Local,
    lane: Local,
    cmp: Local,
    partial: Local,
    out_param: Local,
    lanes: &'a [Option<WeightLane>],
    rotary_lds_array: u8,
    conversions: RoundingConversions,
}

fn emit_single_arm(
    ctx: ArmEmitCtx<'_>,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
) -> Result<(), KernelGenError> {
    let ArmEmitCtx {
        spec,
        arm,
        arm_row,
        lane,
        cmp,
        partial,
        out_param,
        lanes,
        rotary_lds_array,
        conversions,
    } = ctx;
    let n_reads = spec.n_reads;
    let n_cols = spec.n_cols;
    let w = spec.width;
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    let kind = arm_kinds(n_reads, &arm.steps);
    let val_slot = match arm.value {
        RowValue::Leaf(leaf) => leaf.index(),
        RowValue::Step(step) => n_reads + step.index(),
    };

    // Identify leaves referenced by this arm's steps/value and hoist their per-row bases once.
    let mut used_leaves = vec![false; n_reads];
    mark_arm_leaves(n_reads, &arm.steps, &kind, val_slot, &mut used_leaves);
    for step in &arm.steps {
        match step {
            RowOp::Reduce { input, .. } => match input {
                FusedInput::Leaf(j) => used_leaves[j.index()] = true,
                FusedInput::Step(s) => mark_arm_leaves(
                    n_reads,
                    &arm.steps,
                    &kind,
                    n_reads + s.index(),
                    &mut used_leaves,
                ),
                _ => {}
            },
            RowOp::ScalarLeaf { leaf } => used_leaves[leaf.index()] = true,
            RowOp::Pointwise { .. } => {}
        }
    }

    let arm_row_strides = row_major_strides(&arm.row_shape);
    let last = arm.row_shape.len() - 1;
    let mut leaf_addrs: Vec<Option<LeafAddr>> = vec![None; n_reads];
    for j in 0..n_reads {
        if !used_leaves[j] {
            continue;
        }
        let view = &spec.read_views[j];
        let (eff, base) = view_eff_strides(&arm.row_shape, &view.shape, &view.layout);
        let row_base = emit_leaf_row_base(
            arm_row,
            OutputSpace {
                strides: &arm_row_strides,
                shape: &arm.row_shape,
            },
            n_cols,
            LeafView { eff: &eff, base },
            al,
            pending,
        );
        let col_stride = if n_cols <= 1 { 0 } else { eff[last] };
        leaf_addrs[j] = Some(LeafAddr {
            row_base,
            col_stride,
            vec4_aligned: false,
        });
    }

    let mut scalar_reg: Vec<Option<Local>> = vec![None; n_reads + arm.steps.len()];
    for s in 0..arm.steps.len() {
        let id = n_reads + s;
        if kind[id] == RowKind::Scalar {
            scalar_reg[id] = Some(al.add(Ty::F32, true));
        }
    }

    let reduce_indices: Vec<usize> = arm
        .steps
        .iter()
        .enumerate()
        .filter_map(|(s, step)| matches!(step, RowOp::Reduce { .. }).then_some(s))
        .collect();
    let iters = n_cols.div_ceil(w);
    let unroll_iters = (iters <= ARM_UNROLL_MAX_ITERS).then_some(iters);

    // Register-cache reused leaves across first reduction -> output when unrolled.
    let mut cached_flags = vec![false; n_reads];
    if unroll_iters.is_some() && !reduce_indices.is_empty() {
        let mut pass0 = vec![false; n_reads];
        if let RowOp::Reduce { input, .. } = &arm.steps[reduce_indices[0]] {
            match input {
                FusedInput::Leaf(j) => pass0[j.index()] = true,
                FusedInput::Step(s) => {
                    mark_arm_leaves(n_reads, &arm.steps, &kind, n_reads + s.index(), &mut pass0)
                }
                _ => {}
            }
        }
        let mut later = vec![false; n_reads];
        for &rs in &reduce_indices[1..] {
            if let RowOp::Reduce { input, .. } = &arm.steps[rs] {
                match input {
                    FusedInput::Leaf(j) => later[j.index()] = true,
                    FusedInput::Step(s) => {
                        mark_arm_leaves(n_reads, &arm.steps, &kind, n_reads + s.index(), &mut later)
                    }
                    _ => {}
                }
            }
        }
        mark_arm_leaves(n_reads, &arm.steps, &kind, val_slot, &mut later);
        let mut total_regs = 0usize;
        for j in 0..n_reads {
            if pass0[j]
                && later[j]
                && leaf_addrs[j].is_some_and(|a| a.col_stride != 0)
                && total_regs + iters <= 24
            {
                cached_flags[j] = true;
                total_regs += iters;
            }
        }
    }

    let cache_per_iter: Option<Vec<Vec<Option<Local>>>> = if cached_flags.iter().any(|&c| c) {
        let mut per_iter = Vec::with_capacity(iters);
        for iter in 0..iters {
            let conditional = (iter + 1) * w > n_cols;
            let mut regs = vec![None; n_reads];
            for j in 0..n_reads {
                if cached_flags[j] {
                    let r = al.add(Ty::F32, true);
                    if conditional {
                        pending.push(Statement::Assign(
                            Place::local(r),
                            Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                        ));
                    }
                    regs[j] = Some(r);
                }
            }
            per_iter.push(regs);
        }
        Some(per_iter)
    } else {
        None
    };

    // Execute reductions and per-row scalar steps for this arm.
    let mut reduce_seen = 0usize;
    let total_reductions = reduce_indices.len();
    for (s, step) in arm.steps.iter().enumerate() {
        match step {
            RowOp::Pointwise { op, inputs } if kind[n_reads + s] == RowKind::Scalar => {
                let mut operands = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    operands.push(match inp {
                        FusedInput::Step(st) => copy(Place::local(
                            scalar_reg[n_reads + st.index()].expect("scalar ready"),
                        )),
                        FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                        _ => return Err(foreign_row_operand(inp)),
                    });
                }
                let dst = scalar_reg[n_reads + s].expect("scalar dst");
                emit_scalar_op(dst, FloatOp::new(*op)?, &operands, conversions, al, pending);
            }
            RowOp::Pointwise { .. } => {}
            RowOp::ScalarLeaf { leaf } => {
                let dst = scalar_reg[n_reads + s].expect("scalar leaf dst");
                let addr = leaf_addrs[leaf.index()].ok_or(KernelGenError::Unsupported {
                    request: "fused_row_arms",
                    reason: "ScalarLeaf references an unused or non-float read",
                })?;
                let lane_w = lanes[leaf.index()].ok_or(KernelGenError::Unsupported {
                    request: "fused_row_arms",
                    reason: "ScalarLeaf references a non-float lane",
                })?;
                let off = match addr.row_base {
                    RowBase::Const(b) => {
                        let o = al.add(Ty::Usize, false);
                        pending.push(Statement::Assign(Place::local(o), Rvalue::Use(cu(b))));
                        o
                    }
                    RowBase::Local(rb) => rb,
                };
                pending.extend(lane_w.read(
                    al,
                    conversions,
                    local_for_leaf(leaf.index()),
                    off,
                    dst,
                ));
            }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let input_slot = match input {
                    FusedInput::Leaf(j) => j.index(),
                    FusedInput::Step(st) => n_reads + st.index(),
                    _ => return Err(foreign_row_operand(input)),
                };
                let is_first = reduce_seen == 0;
                reduce_seen += 1;
                let has_later = reduce_seen < total_reductions;
                let acc_reg = scalar_reg[n_reads + s].expect("reduce acc");
                pending.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));
                let eval_ctx = ArmEvalCtx {
                    n_reads,
                    steps: &arm.steps,
                    kind: &kind,
                    leaf_addrs: &leaf_addrs,
                    lanes,
                    scalar_reg: &scalar_reg,
                    conversions,
                };
                emit_arm_col_pass(
                    ArmColPass {
                        n_cols,
                        width: w,
                        lane,
                        cmp,
                        n_reads,
                        unroll_iters,
                        cache_per_iter: cache_per_iter.as_deref(),
                        writes_cache: is_first,
                    },
                    al,
                    blocks,
                    pending,
                    |col, cache, al, _blocks, pending| {
                        let mut memo = HashMap::new();
                        let val = emit_arm_value(
                            &eval_ctx, input_slot, col, cache, al, pending, &mut memo,
                        )?;
                        let next = al.add(Ty::F32, false);
                        pending.push(Statement::Assign(
                            Place::local(next),
                            Rvalue::BinaryOp(
                                bop,
                                copy(Place::local(partial)),
                                copy(Place::local(val)),
                            ),
                        ));
                        pending.push(Statement::Assign(
                            Place::local(partial),
                            Rvalue::Use(copy(Place::local(next))),
                        ));
                        Ok(())
                    },
                )?;
                emit_reduction_combine(
                    ReduceCombine {
                        width: w,
                        subgroup_reduce: spec.subgroup_reduce,
                        bop,
                        lane,
                        partial,
                        acc_reg,
                        has_later_reduction: has_later,
                    },
                    al,
                    blocks,
                    pending,
                );
            }
        }
    }

    // If this arm applies RoPE, stage the entire normalized row into workgroup LDS and issue one
    // workgroup-uniform barrier BEFORE any runtime-index sink guard!
    let eval_ctx = ArmEvalCtx {
        n_reads,
        steps: &arm.steps,
        kind: &kind,
        leaf_addrs: &leaf_addrs,
        lanes,
        scalar_reg: &scalar_reg,
        conversions,
    };
    let rotary_state = if let Some(rotary) = &arm.rotary {
        emit_arm_col_pass(
            ArmColPass {
                n_cols,
                width: w,
                lane,
                cmp,
                n_reads,
                unroll_iters,
                cache_per_iter: cache_per_iter.as_deref(),
                writes_cache: false,
            },
            al,
            blocks,
            pending,
            |col, cache, al, _blocks, pending| {
                let mut memo = HashMap::new();
                let val = emit_arm_value(&eval_ctx, val_slot, col, cache, al, pending, &mut memo)?;
                pending.push(Statement::WorkgroupLocalWrite {
                    idx: copy(Place::local(col)),
                    value: copy(Place::local(val)),
                    array: rotary_lds_array,
                });
                Ok(())
            },
        )?;
        // Workgroup-uniform barrier making all `n_cols` elements visible for partner reads.
        let after_barrier = bid(blocks.len() + 1);
        blocks.push(BasicBlock {
            statements: std::mem::take(pending),
            terminator: Terminator::Barrier {
                target: BlockId {
                    index: after_barrier,
                },
            },
        });

        let mut rotated_shape = arm.post_shape.clone();
        *rotated_shape.last_mut().expect("non-empty post_shape") = rotary.rot;
        let rotated_strides = row_major_strides(&rotated_shape);
        let rot_last = rotated_shape.len() - 1;
        let cos_view = &spec.read_views[rotary.cos_read.index()];
        let sin_view = &spec.read_views[rotary.sin_read.index()];
        let (cos_eff, cos_base) =
            view_eff_strides(&rotated_shape, &cos_view.shape, &cos_view.layout);
        let (sin_eff, sin_base) =
            view_eff_strides(&rotated_shape, &sin_view.shape, &sin_view.layout);
        let cos_row_base = emit_leaf_row_base(
            arm_row,
            OutputSpace {
                strides: &rotated_strides,
                shape: &rotated_shape,
            },
            rotary.rot,
            LeafView {
                eff: &cos_eff,
                base: cos_base,
            },
            al,
            pending,
        );
        let sin_row_base = emit_leaf_row_base(
            arm_row,
            OutputSpace {
                strides: &rotated_strides,
                shape: &rotated_shape,
            },
            rotary.rot,
            LeafView {
                eff: &sin_eff,
                base: sin_base,
            },
            al,
            pending,
        );
        let cos_lane = lanes[rotary.cos_read.index()].ok_or(KernelGenError::Unsupported {
            request: "fused_row_arms",
            reason: "RoPE cos table must be a float read",
        })?;
        let sin_lane = lanes[rotary.sin_read.index()].ok_or(KernelGenError::Unsupported {
            request: "fused_row_arms",
            reason: "RoPE sin table must be a float read",
        })?;
        Some((
            rotary,
            cos_row_base,
            if rotary.rot <= 1 {
                0
            } else {
                cos_eff[rot_last]
            },
            cos_lane,
            sin_row_base,
            if rotary.rot <= 1 {
                0
            } else {
                sin_eff[rot_last]
            },
            sin_lane,
        ))
    } else {
        None
    };

    // Emit the final store pass (guarded by sink bounds check for WriteSlice / ScatterRows).
    let emit_store_pass = |dst_row_base: RowBase,
                           out_ty: &Ty,
                           al: &mut Alloc,
                           blocks: &mut Vec<BasicBlock>,
                           pending: &mut Vec<Statement>|
     -> Result<(), KernelGenError> {
        emit_arm_col_pass(
            ArmColPass {
                n_cols,
                width: w,
                lane,
                cmp,
                n_reads,
                unroll_iters,
                cache_per_iter: cache_per_iter.as_deref(),
                writes_cache: false,
            },
            al,
            blocks,
            pending,
            |col, cache, al, blocks, pending| {
                let val_f32 = if let Some((
                    KernelRowRotary {
                        rot,
                        cos_read,
                        sin_read,
                    },
                    cos_row_base,
                    cos_col_stride,
                    cos_lane,
                    sin_row_base,
                    sin_col_stride,
                    sin_lane,
                )) = rotary_state
                {
                    let half = rot / 2;
                    let x_val = al.add(Ty::F32, false);
                    pending.push(Statement::Assign(
                        Place::local(x_val),
                        Rvalue::WorkgroupLocalRead {
                            idx: copy(Place::local(col)),
                            array: rotary_lds_array,
                        },
                    ));
                    let res = al.add(Ty::F32, true);
                    let emit_rotate = |al: &mut Alloc,
                                       blocks: &mut Vec<BasicBlock>,
                                       pending: &mut Vec<Statement>|
                     -> Result<(), KernelGenError> {
                        let cos_idx = cos_row_base.offset_at_col(col, cos_col_stride, al, pending);
                        let sin_idx = sin_row_base.offset_at_col(col, sin_col_stride, al, pending);
                        let cos_v = al.add(Ty::F32, false);
                        let sin_v = al.add(Ty::F32, false);
                        pending.extend(cos_lane.read(
                            al,
                            conversions,
                            local_for_leaf(cos_read.index()),
                            cos_idx,
                            cos_v,
                        ));
                        pending.extend(sin_lane.read(
                            al,
                            conversions,
                            local_for_leaf(sin_read.index()),
                            sin_idx,
                            sin_v,
                        ));
                        let xc = al.add(Ty::F32, false);
                        pending.push(Statement::Assign(
                            Place::local(xc),
                            Rvalue::BinaryOp(
                                BinOp::Mul,
                                copy(Place::local(x_val)),
                                copy(Place::local(cos_v)),
                            ),
                        ));
                        let is_lo = al.add(Ty::Bool, false);
                        pending.push(Statement::Assign(
                            Place::local(is_lo),
                            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(col)), cu(half)),
                        ));
                        emit_if_else(
                            al,
                            blocks,
                            pending,
                            is_lo,
                            |al, _blocks, pending| {
                                let partner_col = al.add(Ty::Usize, false);
                                let partner = al.add(Ty::F32, false);
                                let neg_p = al.add(Ty::F32, false);
                                let rs = al.add(Ty::F32, false);
                                pending.push(Statement::Assign(
                                    Place::local(partner_col),
                                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(col)), cu(half)),
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(partner),
                                    Rvalue::WorkgroupLocalRead {
                                        idx: copy(Place::local(partner_col)),
                                        array: rotary_lds_array,
                                    },
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(neg_p),
                                    Rvalue::UnaryOp(UnOp::Neg, copy(Place::local(partner))),
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(rs),
                                    Rvalue::BinaryOp(
                                        BinOp::Mul,
                                        copy(Place::local(neg_p)),
                                        copy(Place::local(sin_v)),
                                    ),
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(res),
                                    Rvalue::BinaryOp(
                                        BinOp::Add,
                                        copy(Place::local(xc)),
                                        copy(Place::local(rs)),
                                    ),
                                ));
                                Ok(())
                            },
                            |al, _blocks, pending| {
                                let partner_col = al.add(Ty::Usize, false);
                                let partner = al.add(Ty::F32, false);
                                let rs = al.add(Ty::F32, false);
                                pending.push(Statement::Assign(
                                    Place::local(partner_col),
                                    Rvalue::BinaryOp(BinOp::Sub, copy(Place::local(col)), cu(half)),
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(partner),
                                    Rvalue::WorkgroupLocalRead {
                                        idx: copy(Place::local(partner_col)),
                                        array: rotary_lds_array,
                                    },
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(rs),
                                    Rvalue::BinaryOp(
                                        BinOp::Mul,
                                        copy(Place::local(partner)),
                                        copy(Place::local(sin_v)),
                                    ),
                                ));
                                pending.push(Statement::Assign(
                                    Place::local(res),
                                    Rvalue::BinaryOp(
                                        BinOp::Add,
                                        copy(Place::local(xc)),
                                        copy(Place::local(rs)),
                                    ),
                                ));
                                Ok(())
                            },
                        )
                    };
                    if *rot == n_cols {
                        emit_rotate(al, blocks, pending)?;
                    } else {
                        let in_rot = al.add(Ty::Bool, false);
                        pending.push(Statement::Assign(
                            Place::local(in_rot),
                            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(col)), cu(*rot)),
                        ));
                        emit_if_else(
                            al,
                            blocks,
                            pending,
                            in_rot,
                            |al, blocks, pending| emit_rotate(al, blocks, pending),
                            |_al, _blocks, pending| {
                                pending.push(Statement::Assign(
                                    Place::local(res),
                                    Rvalue::Use(copy(Place::local(x_val))),
                                ));
                                Ok(())
                            },
                        )?;
                    }
                    res
                } else {
                    let mut memo = HashMap::new();
                    emit_arm_value(&eval_ctx, val_slot, col, cache, al, pending, &mut memo)?
                };
                let dst_idx = dst_row_base.offset_at_col(col, 1, al, pending);
                emit_store_elem(out_param, out_ty, dst_idx, val_f32, al, pending);
                Ok(())
            },
        )
    };

    match &arm.sink {
        KernelRowSink::Dense { out_ty } => {
            let dst_row_base = if arm.num_rows <= 1 {
                RowBase::Const(0)
            } else {
                let rb = al.add(Ty::Usize, false);
                pending.push(Statement::Assign(
                    Place::local(rb),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(arm_row)), cu(n_cols)),
                ));
                RowBase::Local(rb)
            };
            emit_store_pass(dst_row_base, out_ty, al, blocks, pending)?;
        }
        KernelRowSink::WriteSlice {
            out_ty,
            base_shape,
            axis,
            index,
        } => {
            let out_extent = base_shape[*axis];
            let base_last = base_shape.len() - 1;
            let inner_rows: usize = base_shape[*axis + 1..base_last].iter().product();
            match *index {
                KernelSliceIndex::Static(start) => {
                    if start < out_extent {
                        let dst_row_base = emit_write_slice_row_base(
                            arm_row,
                            cu(start),
                            out_extent,
                            inner_rows,
                            n_cols,
                            al,
                            pending,
                        );
                        emit_store_pass(dst_row_base, out_ty, al, blocks, pending)?;
                    }
                }
                KernelSliceIndex::Runtime(idx_leaf) => {
                    let zero_u = al.add(Ty::Usize, false);
                    let raw = al.add(Ty::I32, false);
                    let nonneg = al.add(Ty::Bool, false);
                    let start_u = al.add(Ty::Usize, false);
                    let in_range = al.add(Ty::Bool, false);
                    pending.push(Statement::Assign(Place::local(zero_u), Rvalue::Use(cu(0))));
                    pending.push(Statement::Assign(
                        Place::local(raw),
                        Rvalue::Use(copy(elem(local_for_leaf(idx_leaf.index()), zero_u))),
                    ));
                    pending.push(Statement::Assign(
                        Place::local(nonneg),
                        Rvalue::BinaryOp(
                            BinOp::Ge,
                            copy(Place::local(raw)),
                            Operand::Const(Constant::I32(0)),
                        ),
                    ));
                    pending.push(Statement::Assign(
                        Place::local(start_u),
                        Rvalue::Cast {
                            to: Ty::Usize,
                            operand: copy(Place::local(raw)),
                        },
                    ));
                    pending.push(Statement::Assign(
                        Place::local(in_range),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(start_u)), cu(out_extent)),
                    ));
                    let valid = emit_bool_and(nonneg, in_range, al, pending);
                    emit_if_then_blocks(blocks, pending, valid, |blocks, pending| {
                        let dst_row_base = emit_write_slice_row_base(
                            arm_row,
                            copy(Place::local(start_u)),
                            out_extent,
                            inner_rows,
                            n_cols,
                            al,
                            pending,
                        );
                        emit_store_pass(dst_row_base, out_ty, al, blocks, pending)
                    })?;
                }
            }
        }
        KernelRowSink::ScatterRows {
            out_ty,
            pool_rows,
            slots_read,
        } => {
            let zero_u = al.add(Ty::Usize, false);
            let raw = al.add(Ty::I32, false);
            let nonneg = al.add(Ty::Bool, false);
            let slot_u = al.add(Ty::Usize, false);
            let in_range = al.add(Ty::Bool, false);
            pending.push(Statement::Assign(Place::local(zero_u), Rvalue::Use(cu(0))));
            pending.push(Statement::Assign(
                Place::local(raw),
                Rvalue::Use(copy(elem(local_for_leaf(slots_read.index()), zero_u))),
            ));
            pending.push(Statement::Assign(
                Place::local(nonneg),
                Rvalue::BinaryOp(
                    BinOp::Ge,
                    copy(Place::local(raw)),
                    Operand::Const(Constant::I32(0)),
                ),
            ));
            pending.push(Statement::Assign(
                Place::local(slot_u),
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(Place::local(raw)),
                },
            ));
            pending.push(Statement::Assign(
                Place::local(in_range),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(slot_u)), cu(*pool_rows)),
            ));
            let valid = emit_bool_and(nonneg, in_range, al, pending);
            emit_if_then_blocks(blocks, pending, valid, |blocks, pending| {
                let dst_row = if arm.num_rows == 1 {
                    slot_u
                } else {
                    let slot_base = al.add(Ty::Usize, false);
                    let r = al.add(Ty::Usize, false);
                    pending.push(Statement::Assign(
                        Place::local(slot_base),
                        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(slot_u)), cu(arm.num_rows)),
                    ));
                    pending.push(Statement::Assign(
                        Place::local(r),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            copy(Place::local(slot_base)),
                            copy(Place::local(arm_row)),
                        ),
                    ));
                    r
                };
                let rb = al.add(Ty::Usize, false);
                pending.push(Statement::Assign(
                    Place::local(rb),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(dst_row)), cu(n_cols)),
                ));
                emit_store_pass(RowBase::Local(rb), out_ty, al, blocks, pending)
            })?;
        }
    }

    Ok(())
}

/// Compute `dst_row_base = ((outer * out_extent + start) * inner_rows + inner) * n_cols`.
fn emit_write_slice_row_base(
    arm_row: Local,
    start: Operand,
    out_extent: usize,
    inner_rows: usize,
    n_cols: usize,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> RowBase {
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let dst_row = if inner_rows == 1 {
        let outer_scaled = al.add(Ty::Usize, false);
        let r = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(outer_scaled),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(arm_row)), cu(out_extent)),
        ));
        stmts.push(Statement::Assign(
            Place::local(r),
            Rvalue::BinaryOp(BinOp::Add, copy(Place::local(outer_scaled)), start),
        ));
        r
    } else {
        let outer = al.add(Ty::Usize, false);
        let prod = al.add(Ty::Usize, false);
        let inner = al.add(Ty::Usize, false);
        let outer_scaled = al.add(Ty::Usize, false);
        let with_start = al.add(Ty::Usize, false);
        let scaled_inner = al.add(Ty::Usize, false);
        let r = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(outer),
            Rvalue::BinaryOp(BinOp::Div, copy(Place::local(arm_row)), cu(inner_rows)),
        ));
        stmts.push(Statement::Assign(
            Place::local(prod),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(outer)), cu(inner_rows)),
        ));
        stmts.push(Statement::Assign(
            Place::local(inner),
            Rvalue::BinaryOp(
                BinOp::Sub,
                copy(Place::local(arm_row)),
                copy(Place::local(prod)),
            ),
        ));
        stmts.push(Statement::Assign(
            Place::local(outer_scaled),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(outer)), cu(out_extent)),
        ));
        stmts.push(Statement::Assign(
            Place::local(with_start),
            Rvalue::BinaryOp(BinOp::Add, copy(Place::local(outer_scaled)), start),
        ));
        stmts.push(Statement::Assign(
            Place::local(scaled_inner),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(with_start)), cu(inner_rows)),
        ));
        stmts.push(Statement::Assign(
            Place::local(r),
            Rvalue::BinaryOp(
                BinOp::Add,
                copy(Place::local(scaled_inner)),
                copy(Place::local(inner)),
            ),
        ));
        r
    };
    let rb = al.add(Ty::Usize, false);
    stmts.push(Statement::Assign(
        Place::local(rb),
        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(dst_row)), cu(n_cols)),
    ));
    RowBase::Local(rb)
}
