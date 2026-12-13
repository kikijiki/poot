//! The row-parallel fused synthesizer.

use super::{
    Alloc, BasicBlock, BinOp, BlockId, Body, Constant, Emit, FloatOp, FusedInput, IndexAxis,
    KernelGenError, Layout, LdsCombine, LdsTree, Local, Operand, Place, RoundingConversions,
    RowKernel, RowOp, RowReduce, RowValue, Rvalue, Statement, Terminator, TreeBlocks, Ty,
    WeightLane, WorkgroupLocalDecl, copy, elem, emit_lds_tree_blocks_at, emit_scalar_op, guard, ld,
    lds_tree_block_count, local, row_major_strides, slice_dtype, store_value, stored_ty,
    view_eff_strides,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowKind {
    Row,
    Scalar,
}

/// How a leaf is read at an output element: its effective stride per output dim and the element it starts at.
#[derive(Clone, Copy)]
pub(crate) struct LeafView<'a> {
    pub(crate) eff: &'a [usize],
    pub(crate) base: usize,
}

/// The output index space a flat output index is split over.
#[derive(Clone, Copy)]
pub(crate) struct OutputSpace<'a> {
    pub(crate) strides: &'a [usize],
    pub(crate) shape: &'a [usize],
}

/// The locals of one offset computation: the flat output index it reads and the leaf offset it writes.
#[derive(Clone, Copy)]
pub(crate) struct OffsetLocals {
    pub(crate) index: Local,
    pub(crate) offset: Local,
}

/// Compute a leaf's element offset from the linear output index: the offset starts at the leaf's layout base, then
/// for each output dim with a nonzero effective stride,
/// `offset += (index / out.strides[d] % out.shape[d]) * eff[d]`.
pub(crate) fn emit_leaf_offset(
    leaf: LeafView<'_>,
    out: OutputSpace<'_>,
    locals: OffsetLocals,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) {
    let LeafView {
        eff: leaf_eff,
        base,
    } = leaf;
    let OutputSpace {
        strides: out_strides,
        shape: out_shape,
    } = out;
    let OffsetLocals {
        index: i_local,
        offset: off,
    } = locals;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    stmts.push(Statement::Assign(Place::local(off), Rvalue::Use(cu(base))));
    for (d, &e) in leaf_eff.iter().enumerate() {
        if e == 0 {
            continue;
        }
        let div = al.add(Ty::Usize, false);
        let md = al.add(Ty::Usize, false);
        let term = al.add(Ty::Usize, false);
        let off_new = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(div),
            Rvalue::BinaryOp(BinOp::Div, copy(Place::local(i_local)), cu(out_strides[d])),
        ));
        stmts.push(Statement::Assign(
            Place::local(md),
            Rvalue::BinaryOp(BinOp::Rem, copy(Place::local(div)), cu(out_shape[d])),
        ));
        stmts.push(Statement::Assign(
            Place::local(term),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(md)), cu(e)),
        ));
        stmts.push(Statement::Assign(
            Place::local(off_new),
            Rvalue::BinaryOp(
                BinOp::Add,
                copy(Place::local(off)),
                copy(Place::local(term)),
            ),
        ));
        stmts.push(Statement::Assign(
            Place::local(off),
            Rvalue::Use(copy(Place::local(off_new))),
        ));
    }
}

/// The static context the row-value emitter reads (everything except the mutable Alloc/stmts/memo).
pub(super) struct RowCtx<'a> {
    pub(super) k: &'a RowKernel,
    pub(super) kind: &'a [RowKind],
    pub(super) leaf_eff: &'a [Vec<usize>],
    /// per-leaf layout base offset (0 for a plain buffer).
    pub(super) leaf_base: &'a [usize],
    /// per-leaf lane: how a leaf's buffer reads back as f32.
    pub(super) lanes: &'a [WeightLane],
    pub(super) out_strides: &'a [usize],
    pub(super) out_shape: &'a [usize],
    pub(super) scalar_reg: &'a [Option<Local>],
    /// How a `Narrow` step rounds (the device's, POOT-1458).
    pub(super) conversions: RoundingConversions,
}

/// Emit the per-element value of region-local `local` at output index `i_local`, returning the register
/// holding it. Row values (leaves + Map steps) are computed inline; Scalar values (reductions + scalar
/// steps) are read from their already-computed registers. Memoized per pass so shared subexpressions
/// compute once.
pub(super) fn emit_row_value(
    ctx: &RowCtx,
    local: usize,
    i_local: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    memo: &mut std::collections::HashMap<usize, Local>,
) -> Result<Local, KernelGenError> {
    if let Some(&l) = memo.get(&local) {
        return Ok(l);
    }
    let n = ctx.k.n_leaves;
    let res = if local < n {
        // a leaf: read it at the broadcast-mapped offset.
        let off = al.add(Ty::Usize, true);
        emit_leaf_offset(
            LeafView {
                eff: &ctx.leaf_eff[local],
                base: ctx.leaf_base[local],
            },
            OutputSpace {
                strides: ctx.out_strides,
                shape: ctx.out_shape,
            },
            OffsetLocals {
                index: i_local,
                offset: off,
            },
            al,
            stmts,
        );
        let v = al.add(Ty::F32, false);
        stmts.extend(ctx.lanes[local].read(al, ctx.conversions, local_for_leaf(local), off, v));
        v
    } else if ctx.kind[local] == RowKind::Scalar {
        ctx.scalar_reg[local].expect("scalar value computed before use")
    } else {
        // a Map step: recurse into its operands, apply the op.
        let RowOp::Pointwise { op, inputs } = &ctx.k.steps[local - n] else {
            unreachable!("a Row-kind step must be Pointwise");
        };
        let mut operands = Vec::with_capacity(inputs.len());
        for inp in inputs {
            operands.push(match inp {
                FusedInput::Leaf(j) => copy(Place::local(emit_row_value(
                    ctx,
                    j.index(),
                    i_local,
                    al,
                    stmts,
                    memo,
                )?)),
                FusedInput::Step(s) => copy(Place::local(emit_row_value(
                    ctx,
                    n + s.index(),
                    i_local,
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
    memo.insert(local, res);
    Ok(res)
}

/// The refusal of a row operand the f32 row synthesizer cannot read.
fn foreign_row_operand(input: &FusedInput) -> KernelGenError {
    KernelGenError::ForeignToRegion {
        generator: "fused_row_parallel_views",
        what: format!("the I32 operand {input:?} in a float row region"),
    }
}

/// The lane each leaf of `k` is read through: its [`RowKernel::leaf_storage`] entry, which must exist for every
/// leaf and name a storage a generated body reads.
pub(super) fn row_lanes(
    generator: &'static str,
    k: &RowKernel,
) -> Result<Vec<WeightLane>, KernelGenError> {
    if k.leaf_storage.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator,
            what: "leaf storage count".to_string(),
            expected: k.n_leaves,
            actual: k.leaf_storage.len(),
        });
    }
    k.leaf_storage
        .iter()
        .map(|&storage| WeightLane::of(generator, storage))
        .collect()
}

/// leaf index j -> its parameter local (`_1..`).
pub(super) fn local_for_leaf(j: usize) -> Local {
    local((j + 1) as u32)
}

/// The launch of a parallel row body: the lanes of one row's workgroup, and the workgroups across the 2-D grid the
/// rows are laid over.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowGrid {
    /// The lanes of one workgroup, `w`.
    pub(crate) width: usize,
    /// The workgroups across the grid.
    pub(crate) x_groups: usize,
}

/// The parallel twin of [`fused_row`]: one workgroup of `w` lanes per output row. Each `Reduce` step is an LDS
/// reduction: lanes stride the row into a per-lane partial, the `w` partials are combined by
/// [`emit_lds_tree_blocks_at`]'s log2-tree (`bop`: `Sum` or `Max`), and every lane reads the result from `LDS[0]`
/// into the reduction's scalar register. Pointwise `Scalar` steps run identically on every lane; the
/// per-element epilogue has lanes stride the row, writing disjoint columns. Launch `num_rows * w` threads with
/// workgroup `[w,1,1]` (row = `GroupY * x_groups + GroupX`, LocalX = lane): the `num_rows` workgroups are laid
/// over a 2-D `[x_groups, y_groups]` grid so a row count above the target's X grid cap still launches (a 1-D
/// launch has `GroupY = 0`, so `x_groups` is then moot). Same `RowKernel` recipe as the serial kernel; `Max`
/// reductions stay bit-identical, `Sum` reductions reassociate (lane partials reorder the adds) so they match
/// the serial kernel to a tight tolerance, not bit-for-bit.
///
/// Reads each leaf through its own physical [`Layout`]; byte-identical to a hypothetical contiguous-only
/// form when every layout is `Layout::contiguous`.
///
/// `row_shape` is the shape of the region's rows (`L ++ [n_cols]`), which every leaf broadcasts into, whatever
/// the written values' shapes: a row value is written at its element of `row_shape`, a per-row scalar at its
/// row (POOT-1456). Params are the leaves, then one per [`RowKernel::writes`] value. A `Narrow` step rounds as
/// `conversions` says (the device's, POOT-1458).
pub(crate) fn fused_row_parallel_views(
    name: &str,
    row_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &RowKernel,
    grid: RowGrid,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let RowGrid { width: w, x_groups } = grid;
    if leaf_shapes.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_parallel_views",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves,
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_parallel_views",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves,
            actual: leaf_layouts.len(),
        });
    }
    if w < 1 {
        return Err(KernelGenError::BelowMinimum {
            generator: "fused_row_parallel_views",
            what: "workgroup width".to_string(),
            value: w,
            min: 1,
        });
    }
    let lanes = row_lanes("fused_row_parallel_views", k)?;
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

    // classify each region-local as Row (per-element) or Scalar (per-row) - identical to fused_row.
    let total = n + k.steps.len();
    let kind = k.kinds();

    // params: leaves are locals 1..=n, then one per written value: the side outputs, then the output.
    let writes: Vec<RowValue> = k.writes().collect();
    for &value in &writes {
        if let RowValue::Step(step) = value
            && step.index() >= k.steps.len()
        {
            return Err(KernelGenError::ExceedsBound {
                generator: "fused_row_parallel_views",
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
    let write_local = |w: usize| local((n + 1 + w) as u32);
    let row = al.add(Ty::Usize, false);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let jcol = al.add(Ty::Usize, true);
    let jcol_new = al.add(Ty::Usize, false);
    let i_local = al.add(Ty::Usize, false);
    let base = al.add(Ty::Usize, false);
    let partial = al.add(Ty::F32, true);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    // a scalar register per reduction / per Scalar pointwise step (every lane holds the broadcast value).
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

    // body blocks start at absolute id 4 (bb0 gx=GroupX, bb1 gy=GroupY, bb2 lane=LocalX, bb3 row + num_rows guard).
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut pending: Vec<Statement> = Vec::new();
    let bid = |body_idx: usize| (4 + body_idx) as u32;

    // emit base = row*n_cols; i = base + jcol at the top of a strided col-loop body.
    let emit_i = |stmts: &mut Vec<Statement>| {
        stmts.push(Statement::Assign(
            Place::local(base),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(row)), cu(n_cols)),
        ));
        stmts.push(Statement::Assign(
            Place::local(i_local),
            Rvalue::BinaryOp(
                BinOp::Add,
                copy(Place::local(base)),
                copy(Place::local(jcol)),
            ),
        ));
    };

    let ctx_kind = kind.clone();
    let ctx_leaf_eff = leaf_eff.clone();
    let ctx_leaf_base = leaf_base.clone();

    for (s, step) in k.steps.iter().enumerate() {
        match step {
            RowOp::Pointwise { op, inputs } if kind[n + s] == RowKind::Scalar => {
                // a per-row scalar op: straight-line on every lane (reads broadcast scalars only).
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
            RowOp::Pointwise { .. } => { /* a Map: recomputed on demand */ }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let acc_reg = scalar_reg[n + s].unwrap();
                let pre = blocks.len();
                // pre+0 reduce-pre: pending + partial=init + jcol=lane -> hdr
                let mut pre_stmts = std::mem::take(&mut pending);
                pre_stmts.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));
                pre_stmts.push(Statement::Assign(
                    Place::local(jcol),
                    Rvalue::Use(copy(Place::local(lane))),
                ));
                blocks.push(BasicBlock {
                    statements: pre_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId {
                            index: bid(pre + 1),
                        },
                    },
                });
                // pre+1 reduce-hdr: cmp = jcol < n_cols; false -> write-lds(pre+3), else body(pre+2)
                blocks.push(BasicBlock {
                    statements: vec![Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(jcol)), cu(n_cols)),
                    )],
                    terminator: guard(cmp, bid(pre + 3), bid(pre + 2)),
                });
                // pre+2 reduce-body: i = row*N+jcol; partial op= row_value(input); jcol += w -> hdr
                let rctx = RowCtx {
                    k,
                    kind: &ctx_kind,
                    leaf_eff: &ctx_leaf_eff,
                    leaf_base: &ctx_leaf_base,
                    lanes: &lanes,
                    out_strides: &out_strides,
                    out_shape: row_shape,
                    scalar_reg: &scalar_reg,
                    conversions,
                };
                let mut body_stmts: Vec<Statement> = Vec::new();
                emit_i(&mut body_stmts);
                let mut memo = std::collections::HashMap::new();
                let in_local = match input {
                    FusedInput::Leaf(jx) => emit_row_value(
                        &rctx,
                        jx.index(),
                        i_local,
                        &mut al,
                        &mut body_stmts,
                        &mut memo,
                    )?,
                    FusedInput::Step(st) => emit_row_value(
                        &rctx,
                        n + st.index(),
                        i_local,
                        &mut al,
                        &mut body_stmts,
                        &mut memo,
                    )?,
                    FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                        return Err(KernelGenError::ForeignToRegion {
                            generator: "fused_row_parallel_views",
                            what: format!("a reduction of {input:?}"),
                        });
                    }
                };
                let part_new = al.add(Ty::F32, false);
                body_stmts.push(Statement::Assign(
                    Place::local(part_new),
                    Rvalue::BinaryOp(
                        bop,
                        copy(Place::local(partial)),
                        copy(Place::local(in_local)),
                    ),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(copy(Place::local(part_new))),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(jcol_new),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(jcol)), cu(w)),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(jcol),
                    Rvalue::Use(copy(Place::local(jcol_new))),
                ));
                blocks.push(BasicBlock {
                    statements: body_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId {
                            index: bid(pre + 1),
                        },
                    },
                });
                if w == 1 {
                    // One lane owns the whole row: its partial is the reduction. No workgroup memory and no
                    // barrier, so the body has no thread cooperation (a target that runs one scalar thread
                    // serializes the grid, `poot_kernel_ir::serialize::serialize_grid`).
                    blocks.push(BasicBlock {
                        statements: vec![Statement::Assign(
                            Place::local(acc_reg),
                            Rvalue::Use(copy(Place::local(partial))),
                        )],
                        terminator: Terminator::Goto {
                            target: BlockId {
                                index: bid(pre + 4),
                            },
                        },
                    });
                    continue;
                }
                // pre+3 write-lds: LDS[lane] = partial; barrier -> the tree's first round.
                let round_start = bid(pre + 4);
                blocks.push(BasicBlock {
                    statements: vec![Statement::WorkgroupLocalWrite {
                        idx: copy(Place::local(lane)),
                        value: copy(Place::local(partial)),
                        array: 0,
                    }],
                    terminator: Terminator::Barrier {
                        target: BlockId { index: round_start },
                    },
                });
                // round_start..final_branch: the log2-tree combine, `bop`-parameterized: Sum or Max (RowReduce::Max) are
                // both valid reassociations for the tree (see emit_lds_tree_blocks_at's doc).
                let final_branch = round_start + lds_tree_block_count(w);
                emit_lds_tree_blocks_at(
                    &mut al,
                    &mut blocks,
                    LdsTree { lane, width: w },
                    LdsCombine { array: 0, op: bop },
                    TreeBlocks {
                        round_start,
                        final_branch,
                    },
                );
                // final_branch (read-bcast, all lanes): acc_reg = LDS[0]; barrier -> next pass. No lane-0 store guard is
                // needed: the tree already leaves LDS[0] holding the full combine for every lane.
                blocks.push(BasicBlock {
                    statements: vec![Statement::Assign(
                        Place::local(acc_reg),
                        Rvalue::WorkgroupLocalRead {
                            idx: cu(0),
                            array: 0,
                        },
                    )],
                    terminator: Terminator::Barrier {
                        target: BlockId {
                            index: final_branch + 1,
                        },
                    },
                });
            }
        }
    }

    // The output pass writes every written value (POOT-1456). The trailing scalar steps run first (`pending`).
    // A written per-row scalar is stored once per row, by lane 0, at the row's index (every lane holds it); then
    // the lanes stride the row, writing each written row value at its element.
    // Each written value with its parameter position among the writes.
    let numbered = || writes.iter().copied().enumerate();
    let scalar_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Scalar)
        .collect();
    let row_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Row)
        .collect();
    let mut pre_stmts = std::mem::take(&mut pending);
    if !scalar_writes.is_empty() {
        // pre+0: cmp = lane < 1; lane 0 -> the stores (pre+1), every other lane past them (pre+2).
        let pre = blocks.len();
        pre_stmts.push(Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(lane)), cu(1)),
        ));
        blocks.push(BasicBlock {
            statements: std::mem::take(&mut pre_stmts),
            terminator: guard(cmp, bid(pre + 2), bid(pre + 1)),
        });
        let mut stores: Vec<Statement> = Vec::new();
        for &(param, value) in &scalar_writes {
            let register = scalar_reg[k.slot(value)].expect("a per-row scalar has its register");
            let mut e = Emit::new(&mut al);
            let stored = store_value(&mut e, k.store_of(value), register);
            stores.extend(e.take());
            stores.push(Statement::Assign(
                elem(write_local(param), row),
                Rvalue::Use(copy(Place::local(stored))),
            ));
        }
        blocks.push(BasicBlock {
            statements: stores,
            terminator: Terminator::Goto {
                target: BlockId {
                    index: bid(pre + 2),
                },
            },
        });
    }
    // The block whose branch leaves the kernel, patched once the exit block's id is known.
    let exit_branch = if row_writes.is_empty() {
        let pre = blocks.len();
        blocks.push(BasicBlock {
            statements: pre_stmts,
            terminator: Terminator::Goto {
                target: BlockId { index: 0 },
            },
        });
        pre
    } else {
        // pre+0: jcol = lane -> hdr; hdr loops; body writes every row value at i.
        let pre = blocks.len();
        pre_stmts.push(Statement::Assign(
            Place::local(jcol),
            Rvalue::Use(copy(Place::local(lane))),
        ));
        blocks.push(BasicBlock {
            statements: pre_stmts,
            terminator: Terminator::Goto {
                target: BlockId {
                    index: bid(pre + 1),
                },
            },
        });
        // hdr: cmp = jcol < n_cols; false -> exit (patched), else body
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(jcol)), cu(n_cols)),
            )],
            terminator: guard(cmp, 0, bid(pre + 2)),
        });
        // body: i = row*N+jcol; out_p[i] = row_value(value_p) for every written row value; jcol += w -> hdr
        let rctx = RowCtx {
            k,
            kind: &ctx_kind,
            leaf_eff: &ctx_leaf_eff,
            leaf_base: &ctx_leaf_base,
            lanes: &lanes,
            out_strides: &out_strides,
            out_shape: row_shape,
            scalar_reg: &scalar_reg,
            conversions,
        };
        let mut body_stmts: Vec<Statement> = Vec::new();
        emit_i(&mut body_stmts);
        let mut memo = std::collections::HashMap::new();
        for &(param, value) in &row_writes {
            let computed = emit_row_value(
                &rctx,
                k.slot(value),
                i_local,
                &mut al,
                &mut body_stmts,
                &mut memo,
            )?;
            let mut e = Emit::new(&mut al);
            let stored = store_value(&mut e, k.store_of(value), computed);
            body_stmts.extend(e.take());
            body_stmts.push(Statement::Assign(
                elem(write_local(param), i_local),
                Rvalue::Use(copy(Place::local(stored))),
            ));
        }
        body_stmts.push(Statement::Assign(
            Place::local(jcol_new),
            Rvalue::BinaryOp(BinOp::Add, copy(Place::local(jcol)), cu(w)),
        ));
        body_stmts.push(Statement::Assign(
            Place::local(jcol),
            Rvalue::Use(copy(Place::local(jcol_new))),
        ));
        blocks.push(BasicBlock {
            statements: body_stmts,
            terminator: Terminator::Goto {
                target: BlockId {
                    index: bid(pre + 1),
                },
            },
        });
        pre + 1
    };

    // exit block + prologue (bb0 gx=GroupX, bb1 gy=GroupY, bb2 lane=LocalX, bb3 row=gy*x_groups+gx and the
    // num_rows guard).
    let exit_id = bid(blocks.len());
    match &mut blocks[exit_branch].terminator {
        Terminator::SwitchInt { targets, .. } => targets.branches[0].1 = BlockId { index: exit_id },
        Terminator::Goto { target } => *target = BlockId { index: exit_id },
        _ => unreachable!("the output pass ends in a branch or a jump"),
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
                Place::local(row),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(x_groups)),
            ),
            Statement::Assign(
                Place::local(row),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(row)), copy(Place::local(gx))),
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
    if w > 1 {
        body.workgroup_locals = vec![WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: w as u32,
        }];
    }
    Ok(body)
}
