//! Multi-row-per-workgroup [`RowKernel`] emitter: each lane of a `width`-thread workgroup owns one
//! complete output row (`row = (gy * x_groups + gx) * width + lane`), running each reduction
//! serially in registers with zero LDS and zero barriers. Used when `n_cols <= 16` and
//! `num_rows >= 64` (e.g. `mean_streams` 4x2048, MoE combine 8x2048..5120) so adjacent threads read
//! adjacent rows with coalesced inner loads and full-wave occupancy.

use std::collections::HashMap;

use super::row::{
    FastRowCtx, LeafAccess, LeafAddr, RowBase, ScalarLeafRead, emit_fast_row_value,
    emit_leaf_row_base, emit_scalar_leaf_load,
};
use super::{
    Alloc, BasicBlock, BinOp, BlockId, Body, Constant, Emit, FloatOp, FusedInput, IndexAxis,
    KernelGenError, Layout, LeafView, Local, Operand, OutputSpace, Place, RoundingConversions,
    RowGrid, RowKernel, RowKind, RowOp, RowReduce, RowValue, Rvalue, Statement, Terminator, Ty,
    copy, elem, emit_scalar_op, foreign_row_operand, guard, ld, local, row_lanes,
    row_major_strides, slice_dtype, store_value, stored_ty, view_eff_strides,
};

/// Emit a multi-row-per-workgroup `FusedRow` body (`schedule.multi_row == true`).
///
/// Launch `workgroups * width` threads with `workgroup = [width, 1, 1]` where
/// `workgroups = ceil(num_rows / width)` folded onto `[x_groups, y_groups]`.
/// Emits 0 LDS (`workgroup_locals` empty) and 0 `Terminator::Barrier`.
pub(super) fn fused_row_multi_row(
    name: &str,
    row_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &RowKernel,
    grid: RowGrid,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let RowGrid {
        width: w,
        x_groups,
        schedule,
    } = grid;
    if schedule.subgroup_reduce || schedule.vec_width != 1 {
        return Err(KernelGenError::Unsupported {
            request: "fused_row_multi_row",
            reason: "multi-row schedule runs scalar per-row loops with no subgroup shuffles or Vec4 loads",
        });
    }
    if row_shape.is_empty() {
        return Err(KernelGenError::BelowMinimum {
            generator: "fused_row_multi_row",
            what: "row_shape rank".to_string(),
            value: 0,
            min: 1,
        });
    }
    let lanes = row_lanes("fused_row_multi_row", k)?;
    let n = k.n_leaves;
    let n_cols = k.n_cols;
    let out_numel: usize = row_shape.iter().product::<usize>().max(1);
    let num_rows = out_numel / n_cols.max(1);
    let out_strides = row_major_strides(row_shape);
    let (leaf_eff, leaf_base): (Vec<Vec<usize>>, Vec<usize>) = leaf_shapes
        .iter()
        .zip(leaf_layouts.iter())
        .map(|(s, layout)| view_eff_strides(row_shape, s, layout))
        .unzip();

    let total = n + k.steps.len();
    let kind = k.kinds();

    let writes: Vec<RowValue> = k.writes().collect();
    for &value in &writes {
        if let RowValue::Step(step) = value
            && step.index() >= k.steps.len()
        {
            return Err(KernelGenError::ExceedsBound {
                generator: "fused_row_multi_row",
                what: "written step".to_string(),
                value: step.index(),
                bound: k.steps.len().saturating_sub(1),
            });
        }
    }

    let mut locals = vec![ld(Ty::Unit, false)];
    for lane in &lanes {
        locals.push(lane.param());
    }
    for &value in &writes {
        locals.push(ld(slice_dtype(stored_ty(k.store_of(value)), true), true));
    }
    let mut al = Alloc::new(locals);
    let write_local = |idx: usize| local((n + 1 + idx) as u32);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let wg_id = al.add(Ty::Usize, true);
    let row = al.add(Ty::Usize, true);
    let cmp = al.add(Ty::Bool, false);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    let mut scalar_reg: Vec<Option<Local>> = vec![None; total];
    for s in 0..k.steps.len() {
        let id = n + s;
        if kind[id] == RowKind::Scalar {
            scalar_reg[id] = Some(al.add(Ty::F32, true));
        }
    }

    let scalar_operand =
        |inp: &FusedInput, scalar_reg: &[Option<Local>]| -> Result<Operand, KernelGenError> {
            Ok(match inp {
                FusedInput::Step(s) => copy(Place::local(
                    scalar_reg[n + s.index()].expect("scalar ready"),
                )),
                FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                    return Err(foreign_row_operand(inp));
                }
                FusedInput::Leaf(_) => unreachable!("a scalar step cannot take a row leaf operand"),
            })
        };

    let numbered = || writes.iter().copied().enumerate();
    let scalar_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Scalar)
        .collect();
    let row_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Row)
        .collect();

    // Body blocks start at absolute id 4 (bb0 gx, bb1 gy, bb2 lane, bb3 row + num_rows guard).
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut pending: Vec<Statement> = Vec::new();
    let bid = |body_idx: usize| (4 + body_idx) as u32;

    let last = row_shape.len() - 1;
    let out_row_base = if row_writes.is_empty() || num_rows <= 1 {
        RowBase::Const(0)
    } else {
        let rb = al.add(Ty::Usize, false);
        pending.push(Statement::Assign(
            Place::local(rb),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(row)), cu(n_cols)),
        ));
        RowBase::Local(rb)
    };
    let mut leaf_addrs = Vec::with_capacity(n);
    for j in 0..n {
        let row_base = emit_leaf_row_base(
            row,
            OutputSpace {
                strides: &out_strides,
                shape: row_shape,
            },
            n_cols,
            LeafView {
                eff: &leaf_eff[j],
                base: leaf_base[j],
            },
            &mut al,
            &mut pending,
        );
        let col_stride = if n_cols <= 1 { 0 } else { leaf_eff[j][last] };
        leaf_addrs.push(LeafAddr {
            row_base,
            col_stride,
            vec4_aligned: false,
        });
    }

    let empty_cache: Vec<Option<Local>> = vec![None; n];

    for (s, step) in k.steps.iter().enumerate() {
        match step {
            RowOp::Pointwise { op, inputs } if kind[n + s] == RowKind::Scalar => {
                let operands = inputs
                    .iter()
                    .map(|i| scalar_operand(i, &scalar_reg))
                    .collect::<Result<Vec<Operand>, _>>()?;
                let dst = scalar_reg[n + s].unwrap();
                emit_scalar_op(
                    dst,
                    FloatOp::new(*op)?,
                    &operands,
                    conversions,
                    &mut al,
                    &mut pending,
                );
            }
            RowOp::Pointwise { .. } => { /* Row-kind Map: evaluated on demand inside the column loop */
            }
            RowOp::ScalarLeaf { leaf } => {
                let dst = scalar_reg[n + s].unwrap();
                emit_scalar_leaf_load(
                    "fused_row_multi_row",
                    leaf.index(),
                    ScalarLeafRead {
                        leaf_addrs: &leaf_addrs,
                        lanes: &lanes,
                        conversions,
                    },
                    dst,
                    &mut al,
                    &mut pending,
                )?;
            }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let input_slot = match input {
                    FusedInput::Leaf(jx) => jx.index(),
                    FusedInput::Step(st) => n + st.index(),
                    FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                        return Err(KernelGenError::ForeignToRegion {
                            generator: "fused_row_multi_row",
                            what: format!("a reduction of {input:?}"),
                        });
                    }
                };
                let acc_reg = scalar_reg[n + s].unwrap();
                let j_var = al.add(Ty::Usize, true);
                let j_new = al.add(Ty::Usize, false);
                let pre = blocks.len();
                let mut pre_stmts = std::mem::take(&mut pending);
                pre_stmts.push(Statement::Assign(
                    Place::local(acc_reg),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));
                pre_stmts.push(Statement::Assign(Place::local(j_var), Rvalue::Use(cu(0))));
                blocks.push(BasicBlock {
                    statements: pre_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId {
                            index: bid(pre + 1),
                        },
                    },
                });
                blocks.push(BasicBlock {
                    statements: vec![Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(j_var)), cu(n_cols)),
                    )],
                    terminator: guard(cmp, bid(pre + 3), bid(pre + 2)),
                });

                let rctx = FastRowCtx {
                    k,
                    kind: &kind,
                    leaf_addrs: &leaf_addrs,
                    lanes: &lanes,
                    scalar_reg: &scalar_reg,
                    conversions,
                };
                let mut body_stmts = Vec::new();
                let mut memo = HashMap::new();
                let mut access = LeafAccess::Scalar {
                    col: j_var,
                    cache_write: &empty_cache,
                    cache_read: &empty_cache,
                };
                let in_local = emit_fast_row_value(
                    &rctx,
                    input_slot,
                    &mut access,
                    &mut al,
                    &mut body_stmts,
                    &mut memo,
                )?;
                let acc_new = al.add(Ty::F32, false);
                body_stmts.push(Statement::Assign(
                    Place::local(acc_new),
                    Rvalue::BinaryOp(
                        bop,
                        copy(Place::local(acc_reg)),
                        copy(Place::local(in_local)),
                    ),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(acc_reg),
                    Rvalue::Use(copy(Place::local(acc_new))),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(j_new),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(j_var)), cu(1)),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(j_var),
                    Rvalue::Use(copy(Place::local(j_new))),
                ));
                blocks.push(BasicBlock {
                    statements: body_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId {
                            index: bid(pre + 1),
                        },
                    },
                });
            }
        }
    }

    // Every active lane owns its own distinct row, so per-row scalar writes store unconditionally.
    for &(param, value) in &scalar_writes {
        let register = scalar_reg[k.slot(value)].expect("a per-row scalar has its register");
        let mut e = Emit::new(&mut al);
        let stored = store_value(&mut e, k.store_of(value), register);
        pending.extend(e.take());
        pending.push(Statement::Assign(
            elem(write_local(param), row),
            Rvalue::Use(copy(Place::local(stored))),
        ));
    }

    if !row_writes.is_empty() {
        let j_var = al.add(Ty::Usize, true);
        let j_new = al.add(Ty::Usize, false);
        let pre = blocks.len();
        let mut pre_stmts = std::mem::take(&mut pending);
        pre_stmts.push(Statement::Assign(Place::local(j_var), Rvalue::Use(cu(0))));
        blocks.push(BasicBlock {
            statements: pre_stmts,
            terminator: Terminator::Goto {
                target: BlockId {
                    index: bid(pre + 1),
                },
            },
        });
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(j_var)), cu(n_cols)),
            )],
            terminator: guard(cmp, bid(pre + 3), bid(pre + 2)),
        });

        let rctx = FastRowCtx {
            k,
            kind: &kind,
            leaf_addrs: &leaf_addrs,
            lanes: &lanes,
            scalar_reg: &scalar_reg,
            conversions,
        };
        let mut body_stmts = Vec::new();
        let mut memo = HashMap::new();
        let mut access = LeafAccess::Scalar {
            col: j_var,
            cache_write: &empty_cache,
            cache_read: &empty_cache,
        };
        let out_idx = out_row_base.offset_at_col(j_var, 1, &mut al, &mut body_stmts);
        for &(param, value) in &row_writes {
            let computed = emit_fast_row_value(
                &rctx,
                k.slot(value),
                &mut access,
                &mut al,
                &mut body_stmts,
                &mut memo,
            )?;
            let mut e = Emit::new(&mut al);
            let stored = store_value(&mut e, k.store_of(value), computed);
            body_stmts.extend(e.take());
            body_stmts.push(Statement::Assign(
                elem(write_local(param), out_idx),
                Rvalue::Use(copy(Place::local(stored))),
            ));
        }
        body_stmts.push(Statement::Assign(
            Place::local(j_new),
            Rvalue::BinaryOp(BinOp::Add, copy(Place::local(j_var)), cu(1)),
        ));
        body_stmts.push(Statement::Assign(
            Place::local(j_var),
            Rvalue::Use(copy(Place::local(j_new))),
        ));
        blocks.push(BasicBlock {
            statements: body_stmts,
            terminator: Terminator::Goto {
                target: BlockId {
                    index: bid(pre + 1),
                },
            },
        });
    }

    if !pending.is_empty() || blocks.is_empty() {
        let next_id = bid(blocks.len() + 1);
        blocks.push(BasicBlock {
            statements: std::mem::take(&mut pending),
            terminator: Terminator::Goto {
                target: BlockId { index: next_id },
            },
        });
    }

    let exit_id = bid(blocks.len());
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
                Place::local(wg_id),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(x_groups)),
            ),
            Statement::Assign(
                Place::local(wg_id),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(wg_id)),
                    copy(Place::local(gx)),
                ),
            ),
            Statement::Assign(
                Place::local(row),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(wg_id)), cu(w)),
            ),
            Statement::Assign(
                Place::local(row),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(row)),
                    copy(Place::local(lane)),
                ),
            ),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(row)), cu(num_rows)),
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
    let mut body = Body::new(name, (n + writes.len()) as u32, al.locals, all);
    body.workgroup_size = [w as u32, 1, 1];
    Ok(body)
}
