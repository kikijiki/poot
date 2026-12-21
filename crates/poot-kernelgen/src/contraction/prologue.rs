//! Single-row reduction prologue run cooperatively by a GEMV workgroup before its `K` loop,
//! populating workgroup shared memory `act_lds[0..K]` so the GEMV reads its normalized activation
//! from LDS without a standalone reduction dispatch or global round-trip.

use std::collections::HashMap;

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, COLLECTIVE_LANES, Constant, Local, LocalDecl, Operand, Place,
    Rvalue, Statement, Terminator, Ty, WorkgroupLocalDecl,
};
use poot_target::RoundingConversions;

use crate::KernelGenError;
use crate::fused::{FusedInput, RowKernel, RowOp, RowReduce, RowValue, emit_scalar_op};
use crate::helpers::{
    Alloc, LdsCombine, LdsTree, TreeBlocks, WeightLane, emit_lds_tree_blocks_at, guard,
    lds_tree_block_count, local, view_eff_strides,
};
use crate::{FloatOp, ViewOperand};

const PROLOGUE_GENERATOR: &str = "gemv_prologue";

/// Single-row reduction prologue evaluated cooperatively by a GEMV workgroup before its `K` loop,
/// storing the `[1, K]` F32 output into workgroup shared memory (`act_lds[0..K]`).
#[derive(Clone, Debug, Hash)]
pub struct GemvPrologue {
    /// The single-row region recipe (`n_cols == k`, `side_outputs` empty, no narrow store).
    pub kernel: RowKernel,
    /// Shape and physical layout of each prologue leaf (`len == kernel.n_leaves`).
    pub leaves: Vec<ViewOperand>,
    /// Whether workgroup reductions use `Rvalue::SubgroupShuffleXor` (requires a power-of-two
    /// workgroup width in `32..=1024` and device subgroup shuffle support).
    pub subgroup_reduce: bool,
}

/// Planned workgroup-local arrays for a GEMV body carrying a [`GemvPrologue`].
#[derive(Clone, Debug)]
pub(crate) struct PrologueLdsPlan {
    /// Array index holding `act_lds: [f32; K]`.
    pub(crate) act_array: u8,
    /// Array index used as reduction scratch during the prologue (reuses array `0` when the GEMV
    /// already allocates reduction arrays).
    pub(crate) red_array: u8,
    /// Additional `WorkgroupLocalDecl`s appended after the GEMV's own arrays.
    pub(crate) extra_decls: Vec<WorkgroupLocalDecl>,
}

impl GemvPrologue {
    /// Number of external leaf buffer parameters this prologue reads (occupying params `1..=n`).
    pub fn leaf_count(&self) -> usize {
        self.kernel.n_leaves
    }

    /// Whether the prologue contains at least one `RowOp::Reduce` step.
    pub fn has_reductions(&self) -> bool {
        self.kernel
            .steps
            .iter()
            .any(|step| matches!(step, RowOp::Reduce { .. }))
    }

    /// Validate structural invariants and leaf storage lanes for contraction depth `k` and
    /// workgroup width `width`.
    pub(crate) fn validate(
        &self,
        k: usize,
        width: usize,
        generator: &'static str,
    ) -> Result<Vec<WeightLane>, KernelGenError> {
        if k == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator,
                what: "prologue k".to_string(),
                value: 0,
                min: 1,
            });
        }
        if self.kernel.n_leaves == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator,
                what: "prologue leaves".to_string(),
                value: 0,
                min: 1,
            });
        }
        if self.kernel.n_cols != k {
            return Err(KernelGenError::CountMismatch {
                generator,
                what: "prologue n_cols".to_string(),
                expected: k,
                actual: self.kernel.n_cols,
            });
        }
        if self.leaves.len() != self.kernel.n_leaves {
            return Err(KernelGenError::CountMismatch {
                generator,
                what: "prologue leaf view count".to_string(),
                expected: self.kernel.n_leaves,
                actual: self.leaves.len(),
            });
        }
        if self.kernel.leaf_storage.len() != self.kernel.n_leaves {
            return Err(KernelGenError::CountMismatch {
                generator,
                what: "prologue leaf storage count".to_string(),
                expected: self.kernel.n_leaves,
                actual: self.kernel.leaf_storage.len(),
            });
        }
        if !self.kernel.side_outputs.is_empty() {
            return Err(KernelGenError::Unsupported {
                request: generator,
                reason: "a GEMV prologue cannot declare side outputs",
            });
        }
        for view in &self.leaves {
            if view.shape.len() != view.layout.strides.len()
                || view.shape.iter().rev().skip(1).any(|&d| d != 1)
                || !view.shape.last().is_none_or(|&d| d == 1 || d == k)
            {
                return Err(KernelGenError::Unsupported {
                    request: generator,
                    reason: "a GEMV prologue leaf must broadcast over a single [.., K] row",
                });
            }
        }
        let collective = COLLECTIVE_LANES as usize;
        let max_sg_width = collective * collective;
        if self.subgroup_reduce
            && self.has_reductions()
            && (width < collective || width > max_sg_width || !width.is_power_of_two())
        {
            return Err(KernelGenError::Unsupported {
                request: generator,
                reason: "subgroup prologue reduction requires a power-of-two width in 32..=1024",
            });
        }
        self.kernel
            .leaf_storage
            .iter()
            .map(|&storage| WeightLane::of(generator, storage))
            .collect()
    }

    /// Push the prologue's leaf parameter declarations onto `params`.
    pub(crate) fn push_leaf_params(lanes: &[WeightLane], params: &mut Vec<LocalDecl>) {
        for lane in lanes {
            params.push(lane.param());
        }
    }

    /// Plan the shared-memory arrays for this prologue alongside `existing_gemv_arrays` arrays of
    /// length `width` (`f32`), enforcing `u8` array indexing and `lds_bytes_cap`.
    pub(crate) fn plan_lds(
        &self,
        existing_gemv_arrays: usize,
        width: usize,
        lds_bytes_cap: u32,
        generator: &'static str,
    ) -> Result<PrologueLdsPlan, KernelGenError> {
        let k = self.kernel.n_cols;
        let k_u32 = u32::try_from(k).map_err(|_| KernelGenError::ExceedsBound {
            generator,
            what: "prologue act_lds length".to_string(),
            value: k,
            bound: u32::MAX as usize,
        })?;
        let needs_extra_red = existing_gemv_arrays == 0 && self.has_reductions() && width > 1;
        let mut extra_decls = Vec::with_capacity(2);
        let (red_array, act_array) = if needs_extra_red {
            let red_len = if self.subgroup_reduce {
                (width / COLLECTIVE_LANES as usize).max(1)
            } else {
                width
            };
            extra_decls.push(WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: red_len as u32,
            });
            extra_decls.push(WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: k_u32,
            });
            (0u8, 1u8)
        } else {
            extra_decls.push(WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: k_u32,
            });
            let act_idx = existing_gemv_arrays;
            if act_idx > u8::MAX as usize {
                return Err(KernelGenError::ExceedsBound {
                    generator,
                    what: "workgroup LDS arrays".to_string(),
                    value: act_idx + 1,
                    bound: u8::MAX as usize,
                });
            }
            (0u8, act_idx as u8)
        };
        let total_arrays = existing_gemv_arrays + extra_decls.len();
        if total_arrays > u8::MAX as usize {
            return Err(KernelGenError::ExceedsBound {
                generator,
                what: "workgroup LDS arrays".to_string(),
                value: total_arrays,
                bound: u8::MAX as usize,
            });
        }
        let existing_bytes = (existing_gemv_arrays as u64)
            .saturating_mul(width as u64)
            .saturating_mul(size_of::<f32>() as u64);
        let extra_bytes: u64 = extra_decls
            .iter()
            .map(|decl| u64::from(decl.len).saturating_mul(size_of::<f32>() as u64))
            .fold(0u64, u64::saturating_add);
        let total_lds_bytes = existing_bytes.saturating_add(extra_bytes);
        if total_lds_bytes > u64::from(lds_bytes_cap) {
            return Err(KernelGenError::ExceedsBound {
                generator,
                what: "workgroup LDS bytes with GEMV prologue".to_string(),
                value: total_lds_bytes as usize,
                bound: lds_bytes_cap as usize,
            });
        }
        Ok(PrologueLdsPlan {
            act_array,
            red_array,
            extra_decls,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotKind {
    Row,
    Scalar,
}

#[derive(Clone, Copy)]
struct LeafColAddr {
    base: usize,
    col_stride: usize,
}

fn classify_slots(k: &RowKernel) -> Vec<SlotKind> {
    let n = k.n_leaves;
    let mut kinds = vec![SlotKind::Row; n + k.steps.len()];
    for (idx, step) in k.steps.iter().enumerate() {
        kinds[n + idx] = match step {
            RowOp::Reduce { .. } | RowOp::ScalarLeaf { .. } => SlotKind::Scalar,
            RowOp::Pointwise { inputs, .. } => {
                let all_scalar = inputs.iter().all(|inp| match inp {
                    FusedInput::Leaf(_) | FusedInput::LeafLane { .. } => false,
                    FusedInput::Step(s) => kinds[n + s.index()] == SlotKind::Scalar,
                    FusedInput::Lit(_) | FusedInput::LitI32(_) => true,
                });
                if all_scalar {
                    SlotKind::Scalar
                } else {
                    SlotKind::Row
                }
            }
        };
    }
    kinds
}

struct EvalCtx<'a> {
    kernel: &'a RowKernel,
    kinds: &'a [SlotKind],
    leaf_addrs: &'a [LeafColAddr],
    lanes: &'a [WeightLane],
    scalar_reg: &'a [Option<Local>],
    conversions: RoundingConversions,
}

fn cu(x: usize) -> Operand {
    Operand::Const(Constant::Usize(x as u64))
}

fn copy_local(l: Local) -> Operand {
    Operand::Copy(Place::local(l))
}

fn emit_leaf_at_col(
    ctx: &EvalCtx<'_>,
    leaf: usize,
    col: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Local {
    let addr = ctx.leaf_addrs[leaf];
    let off = if addr.col_stride == 0 {
        let o = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(o),
            Rvalue::Use(cu(addr.base)),
        ));
        o
    } else {
        let term = if addr.col_stride == 1 {
            col
        } else {
            let t = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(t),
                Rvalue::BinaryOp(BinOp::Mul, copy_local(col), cu(addr.col_stride)),
            ));
            t
        };
        if addr.base == 0 {
            term
        } else {
            let o = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(o),
                Rvalue::BinaryOp(BinOp::Add, copy_local(term), cu(addr.base)),
            ));
            o
        }
    };
    let dst = al.add(Ty::F32, false);
    stmts.extend(ctx.lanes[leaf].read(al, ctx.conversions, local((leaf + 1) as u32), off, dst));
    dst
}

fn emit_row_slot(
    ctx: &EvalCtx<'_>,
    slot: usize,
    col: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    memo: &mut HashMap<usize, Local>,
) -> Result<Local, KernelGenError> {
    if let Some(&l) = memo.get(&slot) {
        return Ok(l);
    }
    let n = ctx.kernel.n_leaves;
    let res = if slot < n {
        emit_leaf_at_col(ctx, slot, col, al, stmts)
    } else if ctx.kinds[slot] == SlotKind::Scalar {
        ctx.scalar_reg[slot].expect("scalar step evaluated before row consumer")
    } else {
        let RowOp::Pointwise { op, inputs } = &ctx.kernel.steps[slot - n] else {
            unreachable!("Row-kind slot must be RowOp::Pointwise");
        };
        let mut operands = Vec::with_capacity(inputs.len());
        for inp in inputs {
            operands.push(match inp {
                FusedInput::Leaf(j) => {
                    copy_local(emit_row_slot(ctx, j.index(), col, al, stmts, memo)?)
                }
                FusedInput::Step(s) => {
                    copy_local(emit_row_slot(ctx, n + s.index(), col, al, stmts, memo)?)
                }
                FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                    return Err(KernelGenError::ForeignToRegion {
                        generator: PROLOGUE_GENERATOR,
                        what: format!("non-float operand {inp:?} in GEMV prologue"),
                    });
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

fn emit_guarded(
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    cond: Local,
    then_stmts: Vec<Statement>,
) {
    let then_id = blocks.len() as u32 + 1;
    let merge_id = blocks.len() as u32 + 2;
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: guard(cond, merge_id, then_id),
    });
    blocks.push(BasicBlock {
        statements: then_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: merge_id },
        },
    });
}

fn emit_strided_col_loop<F>(
    width: usize,
    k: usize,
    lane: Local,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    mut body_fn: F,
) -> Result<(), KernelGenError>
where
    F: FnMut(Local, &mut Alloc, &mut Vec<Statement>) -> Result<(), KernelGenError>,
{
    let col = al.add(Ty::Usize, true);
    let cmp = al.add(Ty::Bool, false);
    let col_next = al.add(Ty::Usize, false);
    let pre_idx = blocks.len() as u32;
    let head_idx = pre_idx + 1;
    let body_idx = pre_idx + 2;
    let exit_idx = pre_idx + 3;

    let mut pre_stmts = std::mem::take(pending);
    pre_stmts.push(Statement::Assign(
        Place::local(col),
        Rvalue::Use(copy_local(lane)),
    ));
    blocks.push(BasicBlock {
        statements: pre_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: head_idx },
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy_local(col), cu(k)),
        )],
        terminator: guard(cmp, exit_idx, body_idx),
    });
    let mut body_stmts = Vec::new();
    body_fn(col, al, &mut body_stmts)?;
    body_stmts.push(Statement::Assign(
        Place::local(col_next),
        Rvalue::BinaryOp(BinOp::Add, copy_local(col), cu(width)),
    ));
    body_stmts.push(Statement::Assign(
        Place::local(col),
        Rvalue::Use(copy_local(col_next)),
    ));
    blocks.push(BasicBlock {
        statements: body_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: head_idx },
        },
    });
    Ok(())
}

#[derive(Clone, Copy)]
struct ReduceParams {
    width: usize,
    subgroup_reduce: bool,
    bop: BinOp,
    lane: Local,
    partial: Local,
    acc_reg: Local,
    red_array: u8,
    has_later_reduction: bool,
}

fn emit_workgroup_reduce(
    p: ReduceParams,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
) {
    if p.width == 1 {
        pending.push(Statement::Assign(
            Place::local(p.acc_reg),
            Rvalue::Use(copy_local(p.partial)),
        ));
        return;
    }
    if p.subgroup_reduce {
        let collective = COLLECTIVE_LANES as usize;
        let mut mask = COLLECTIVE_LANES / 2;
        while mask > 0 {
            let partner = al.add(Ty::F32, false);
            let combined = al.add(Ty::F32, false);
            pending.push(Statement::Assign(
                Place::local(partner),
                Rvalue::SubgroupShuffleXor {
                    value: copy_local(p.partial),
                    mask,
                },
            ));
            pending.push(Statement::Assign(
                Place::local(combined),
                Rvalue::BinaryOp(p.bop, copy_local(p.partial), copy_local(partner)),
            ));
            pending.push(Statement::Assign(
                Place::local(p.partial),
                Rvalue::Use(copy_local(combined)),
            ));
            mask /= 2;
        }
        let num_subgroups = p.width / collective;
        if num_subgroups == 1 {
            pending.push(Statement::Assign(
                Place::local(p.acc_reg),
                Rvalue::Use(copy_local(p.partial)),
            ));
            return;
        }
        let lane_in_sg = al.add(Ty::Usize, false);
        let is_leader = al.add(Ty::Bool, false);
        pending.push(Statement::Assign(
            Place::local(lane_in_sg),
            Rvalue::BinaryOp(BinOp::BitAnd, copy_local(p.lane), cu(collective - 1)),
        ));
        pending.push(Statement::Assign(
            Place::local(is_leader),
            Rvalue::BinaryOp(BinOp::Eq, copy_local(lane_in_sg), cu(0)),
        ));
        let sg_id = al.add(Ty::Usize, false);
        let write_stmts = vec![
            Statement::Assign(
                Place::local(sg_id),
                Rvalue::BinaryOp(
                    BinOp::Shr,
                    copy_local(p.lane),
                    cu(collective.trailing_zeros() as usize),
                ),
            ),
            Statement::WorkgroupLocalWrite {
                idx: copy_local(sg_id),
                value: copy_local(p.partial),
                array: p.red_array,
            },
        ];
        emit_guarded(blocks, pending, is_leader, write_stmts);

        let combine_id = blocks.len() as u32 + 1;
        blocks.push(BasicBlock {
            statements: std::mem::take(pending),
            terminator: Terminator::Barrier {
                target: BlockId { index: combine_id },
            },
        });

        let sg_read_idx = al.add(Ty::Usize, false);
        let sg_val = al.add(Ty::F32, true);
        pending.push(Statement::Assign(
            Place::local(sg_read_idx),
            Rvalue::BinaryOp(BinOp::BitAnd, copy_local(p.lane), cu(num_subgroups - 1)),
        ));
        pending.push(Statement::Assign(
            Place::local(sg_val),
            Rvalue::WorkgroupLocalRead {
                idx: copy_local(sg_read_idx),
                array: p.red_array,
            },
        ));
        let mut sg_mask = (num_subgroups as u32) / 2;
        while sg_mask > 0 {
            let partner = al.add(Ty::F32, false);
            let combined = al.add(Ty::F32, false);
            pending.push(Statement::Assign(
                Place::local(partner),
                Rvalue::SubgroupShuffleXor {
                    value: copy_local(sg_val),
                    mask: sg_mask,
                },
            ));
            pending.push(Statement::Assign(
                Place::local(combined),
                Rvalue::BinaryOp(p.bop, copy_local(sg_val), copy_local(partner)),
            ));
            pending.push(Statement::Assign(
                Place::local(sg_val),
                Rvalue::Use(copy_local(combined)),
            ));
            sg_mask /= 2;
        }
        pending.push(Statement::Assign(
            Place::local(p.acc_reg),
            Rvalue::Use(copy_local(sg_val)),
        ));
        if p.has_later_reduction {
            let next_id = blocks.len() as u32 + 1;
            blocks.push(BasicBlock {
                statements: std::mem::take(pending),
                terminator: Terminator::Barrier {
                    target: BlockId { index: next_id },
                },
            });
        }
        return;
    }

    // Portable LDS tree reduction fallback when subgroup shuffles are unavailable.
    let round_start = blocks.len() as u32 + 1;
    pending.push(Statement::WorkgroupLocalWrite {
        idx: copy_local(p.lane),
        value: copy_local(p.partial),
        array: p.red_array,
    });
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Barrier {
            target: BlockId { index: round_start },
        },
    });
    let final_branch = round_start + lds_tree_block_count(p.width);
    emit_lds_tree_blocks_at(
        al,
        blocks,
        LdsTree {
            lane: p.lane,
            width: p.width,
        },
        LdsCombine {
            array: p.red_array,
            op: p.bop,
        },
        TreeBlocks {
            round_start,
            final_branch,
        },
    );
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(p.acc_reg),
            Rvalue::WorkgroupLocalRead {
                idx: cu(0),
                array: p.red_array,
            },
        )],
        terminator: Terminator::Barrier {
            target: BlockId {
                index: final_branch + 1,
            },
        },
    });
}

/// Emit the single-row workgroup prologue into `blocks` starting at `blocks.len()` (right after
/// `GroupX` and `LocalX` thread-index calls), ending with a `Terminator::Barrier` targeting the
/// returned next block index so `act_lds[0..K]` is visible to all lanes before the GEMV `K` loop.
#[expect(
    clippy::too_many_arguments,
    reason = "prologue emission threads the recipe, leaf lanes, allocator, blocks, lane id, width, LDS indices, and conversions"
)]
pub(crate) fn emit_gemv_prologue(
    prologue: &GemvPrologue,
    lanes: &[WeightLane],
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    lane: Local,
    width: usize,
    lds: &PrologueLdsPlan,
    conversions: RoundingConversions,
) -> Result<u32, KernelGenError> {
    let k = prologue.kernel.n_cols;
    let n = prologue.kernel.n_leaves;
    let max_rank = prologue
        .leaves
        .iter()
        .map(|view| view.shape.len())
        .max()
        .unwrap_or(2)
        .max(2);
    let mut row_shape = vec![1usize; max_rank];
    row_shape[max_rank - 1] = k;
    let leaf_addrs: Vec<LeafColAddr> = prologue
        .leaves
        .iter()
        .map(|view| {
            let (eff, base) = view_eff_strides(&row_shape, &view.shape, &view.layout);
            LeafColAddr {
                base,
                col_stride: eff[max_rank - 1],
            }
        })
        .collect();
    let kinds = classify_slots(&prologue.kernel);
    let mut scalar_reg: Vec<Option<Local>> = vec![None; n + prologue.kernel.steps.len()];
    let mut pending: Vec<Statement> = Vec::new();

    for (step_idx, step) in prologue.kernel.steps.iter().enumerate() {
        let slot = n + step_idx;
        match step {
            RowOp::ScalarLeaf { leaf } => {
                let leaf_idx = leaf.index();
                let Some(&addr) = leaf_addrs.get(leaf_idx) else {
                    return Err(KernelGenError::ExceedsBound {
                        generator: PROLOGUE_GENERATOR,
                        what: "prologue scalar leaf index".to_string(),
                        value: leaf_idx,
                        bound: leaf_addrs.len().saturating_sub(1),
                    });
                };
                if addr.col_stride != 0 {
                    return Err(KernelGenError::Unsupported {
                        request: PROLOGUE_GENERATOR,
                        reason: "RowOp::ScalarLeaf requires a broadcast leaf (col_stride == 0)",
                    });
                }
                let off = al.add(Ty::Usize, false);
                pending.push(Statement::Assign(
                    Place::local(off),
                    Rvalue::Use(cu(addr.base)),
                ));
                let dst = al.add(Ty::F32, false);
                pending.extend(lanes[leaf_idx].read(
                    al,
                    conversions,
                    local((leaf_idx + 1) as u32),
                    off,
                    dst,
                ));
                scalar_reg[slot] = Some(dst);
            }
            RowOp::Pointwise { op, inputs } if kinds[slot] == SlotKind::Scalar => {
                let mut operands = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    operands.push(match inp {
                        FusedInput::Step(s) => copy_local(
                            scalar_reg[n + s.index()]
                                .expect("scalar dependency evaluated before consumer"),
                        ),
                        FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                        _ => {
                            return Err(KernelGenError::ForeignToRegion {
                                generator: PROLOGUE_GENERATOR,
                                what: format!("non-scalar operand {inp:?} in scalar prologue step"),
                            });
                        }
                    });
                }
                let dst = al.add(Ty::F32, false);
                emit_scalar_op(
                    dst,
                    FloatOp::new(*op)?,
                    &operands,
                    conversions,
                    al,
                    &mut pending,
                );
                scalar_reg[slot] = Some(dst);
            }
            RowOp::Pointwise { .. } => {
                // Row-kind pointwise steps are evaluated lazily per column in reductions and the
                // final `act_lds` store pass.
            }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let partial = al.add(Ty::F32, true);
                pending.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));
                let eval_ctx = EvalCtx {
                    kernel: &prologue.kernel,
                    kinds: &kinds,
                    leaf_addrs: &leaf_addrs,
                    lanes,
                    scalar_reg: &scalar_reg,
                    conversions,
                };
                emit_strided_col_loop(
                    width,
                    k,
                    lane,
                    al,
                    blocks,
                    &mut pending,
                    |col, al, stmts| {
                        let mut memo = HashMap::new();
                        let val = match input {
                            FusedInput::Leaf(j) => {
                                emit_row_slot(&eval_ctx, j.index(), col, al, stmts, &mut memo)?
                            }
                            FusedInput::Step(s) => {
                                emit_row_slot(&eval_ctx, n + s.index(), col, al, stmts, &mut memo)?
                            }
                            FusedInput::Lit(c) => {
                                let l = al.add(Ty::F32, false);
                                stmts.push(Statement::Assign(
                                    Place::local(l),
                                    Rvalue::Use(Operand::Const(Constant::F32(*c))),
                                ));
                                l
                            }
                            FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                                return Err(KernelGenError::ForeignToRegion {
                                    generator: PROLOGUE_GENERATOR,
                                    what: format!("non-float reduce input {input:?}"),
                                });
                            }
                        };
                        let next = al.add(Ty::F32, false);
                        stmts.push(Statement::Assign(
                            Place::local(next),
                            Rvalue::BinaryOp(bop, copy_local(partial), copy_local(val)),
                        ));
                        stmts.push(Statement::Assign(
                            Place::local(partial),
                            Rvalue::Use(copy_local(next)),
                        ));
                        Ok(())
                    },
                )?;

                let acc_reg = al.add(Ty::F32, true);
                let has_later_reduction = prologue.kernel.steps[step_idx + 1..]
                    .iter()
                    .any(|later| matches!(later, RowOp::Reduce { .. }));
                emit_workgroup_reduce(
                    ReduceParams {
                        width,
                        subgroup_reduce: prologue.subgroup_reduce,
                        bop,
                        lane,
                        partial,
                        acc_reg,
                        red_array: lds.red_array,
                        has_later_reduction,
                    },
                    al,
                    blocks,
                    &mut pending,
                );
                scalar_reg[slot] = Some(acc_reg);
            }
        }
    }

    // Final strided loop: materialize `prologue.kernel.output` into `act_lds[0..K]`.
    let out_slot = match prologue.kernel.output {
        RowValue::Leaf(j) => j.index(),
        RowValue::Step(s) => n + s.index(),
    };
    let eval_ctx = EvalCtx {
        kernel: &prologue.kernel,
        kinds: &kinds,
        leaf_addrs: &leaf_addrs,
        lanes,
        scalar_reg: &scalar_reg,
        conversions,
    };
    emit_strided_col_loop(
        width,
        k,
        lane,
        al,
        blocks,
        &mut pending,
        |col, al, stmts| {
            let mut memo = HashMap::new();
            let val = emit_row_slot(&eval_ctx, out_slot, col, al, stmts, &mut memo)?;
            stmts.push(Statement::WorkgroupLocalWrite {
                idx: copy_local(col),
                value: copy_local(val),
                array: lds.act_array,
            });
            Ok(())
        },
    )?;

    // One barrier after populating `act_lds[0..K]` before the GEMV K loop begins.
    let next_idx = blocks.len() as u32 + 1;
    blocks.push(BasicBlock {
        statements: std::mem::take(&mut pending),
        terminator: Terminator::Barrier {
            target: BlockId { index: next_idx },
        },
    });
    Ok(next_idx)
}
