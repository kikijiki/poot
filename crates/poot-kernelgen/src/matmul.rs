use crate::contraction::{Epilogue, emit_epilogue};
use crate::elementwise::ELEMENTWISE_2D_WORKGROUP_SIZE;
use crate::emit::Emit;
use crate::helpers::{
    Alloc, WeightLane, batch_eff, copy, elem, guard, ld, local, row_major_strides, slice_dtype,
};
use crate::{KernelGenError, MatmulShapes};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty,
};
use poot_target::RoundingConversions;

/// Batched matmul `C[..,M,N] = A[..,M,K] @ B[..,K,N]` (row-major), batch dims broadcast. One thread per
/// output element; a serial K-loop accumulates. Dims (M,N,K) and all strides are baked from the static
/// shapes. Covers decode gemv (B 2-D, batch \[1\]) and batched attention (\[1,H,..\]).
///
/// Batched matmul with operands/output in storage dtype `dt` (f32 or bf16) and f32 accumulate. bf16 operands
/// widen to f32 on load, the dot product accumulates in an f32 register, and the result narrows back to `dt`
/// on store. For `dt = Ty::F32` the casts are no-ops, so the kernel is byte-identical to the f32 matmul (same
/// cache key). This is the naive serial one-thread-per-output kernel `MatMul` falls back to when the tiled
/// paths (`is_tileable_matmul_in`/`is_batched_tileable_matmul_in`) decline, e.g. a batched attention-score `Q @ K^T` at
/// long ISL: `is_batched_tileable_matmul_in` rejects it once the tile count would cross the device's
/// known-miscompile ceiling (`caps.known_miscompiles.tiled_gemm_max_workgroups`, 2^15 on the RADV default,
/// card 095), a much lower bar than the `65535*256` wg-bump ceiling on output elements. Example:
/// Qwen2.5-0.5B batched prefill at ISL=2048 computes `q[1,14,2048,64] @ kt[1,14,64,2048] -> [1,14,2048,2048]`
/// (58,720,256 elements), `GridCap([229376,1,1])`. `x_groups: None` is the plain (non-folded) grid.
pub(crate) fn matmul_batched_dt_grid(
    name: &str,
    dt: Ty,
    out_shape: &[usize],
    a_shape: &[usize],
    b_shape: &[usize],
    x_groups: Option<usize>,
    conversions: RoundingConversions,
) -> Body {
    matmul_batched_impl(
        name,
        dt,
        &MatmulShapes {
            out_shape: out_shape.to_vec(),
            a_shape: a_shape.to_vec(),
            b_shape: b_shape.to_vec(),
        },
        None,
        x_groups,
        conversions,
        AccumulatorStart::Zero,
    )
}

/// [`matmul_batched_dt_grid`] with a pointwise epilogue applied to each output element in registers before the
/// store: `C = epilogue(A@B)`. The epilogue's leaves are extra input buffers (a bias, a residual) between `b`
/// and the output; its dtype is `dt`, and the head result rounds through `dt` before the first step reads it
/// (see [`Epilogue`]).
pub(crate) fn matmul_batched_epilogue_dt_grid(
    name: &str,
    dt: Ty,
    shapes: &MatmulShapes,
    epilogue: &Epilogue,
    x_groups: Option<usize>,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    epilogue.refuse_narrow_store("matmul_batched_epilogue_dt_grid")?;
    let lanes = epilogue.lanes("matmul_batched_epilogue_dt_grid")?;
    Ok(matmul_batched_impl(
        name,
        dt,
        shapes,
        Some((epilogue, &lanes)),
        x_groups,
        conversions,
        AccumulatorStart::Zero,
    ))
}

/// What a [`matmul_batched_dt_grid`] output element's accumulator starts from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AccumulatorStart {
    /// Zero: the body computes `C = A @ B`.
    Zero,
    /// The value `C` already holds: the body computes `C += A @ B`, one run of `K` of a contraction cut along
    /// `K`. The sum runs in the same order as the uncut body's (the stored partial sum is the accumulator), so
    /// cutting `K` changes no bit of the result. F32 only: a narrower `C` would round between the runs.
    Carried,
}

/// [`matmul_batched_dt_grid`] over F32 adding to what `C` holds: `C += A @ B` (see [`AccumulatorStart`]).
pub(crate) fn matmul_batched_accumulate_grid(
    name: &str,
    out_shape: &[usize],
    a_shape: &[usize],
    b_shape: &[usize],
    x_groups: Option<usize>,
) -> Body {
    matmul_batched_impl(
        name,
        Ty::F32,
        &MatmulShapes {
            out_shape: out_shape.to_vec(),
            a_shape: a_shape.to_vec(),
            b_shape: b_shape.to_vec(),
        },
        None,
        x_groups,
        // An F32 accumulator over F32 operands rounds through no narrower dtype.
        RoundingConversions::NONE,
        AccumulatorStart::Carried,
    )
}

fn matmul_batched_impl(
    name: &str,
    dt: Ty,
    shapes: &MatmulShapes,
    epilogue: Option<(&Epilogue, &[Option<WeightLane>])>,
    x_groups: Option<usize>,
    conversions: RoundingConversions,
    start: AccumulatorStart,
) -> Body {
    let (out_shape, a_shape, b_shape) = (
        shapes.out_shape.as_slice(),
        shapes.a_shape.as_slice(),
        shapes.b_shape.as_slice(),
    );
    // The epilogue's leaf lanes are one per leaf; without an epilogue there are none.
    let (epilogue, lanes): (Option<&Epilogue>, &[Option<WeightLane>]) = match epilogue {
        Some((epilogue, lanes)) => (Some(epilogue), lanes),
        None => (None, &[]),
    };
    let r = out_shape.len();
    let k = a_shape[a_shape.len() - 1];
    let out_strides = row_major_strides(out_shape);
    let a_strides = row_major_strides(a_shape);
    let b_strides = row_major_strides(b_shape);
    // a's M-stride (the dim before K) and b's N-stride (the last dim).
    let a_m_stride = a_strides[a_shape.len() - 2];
    // b's K-stride and N-stride: `[K, N]`, K first.
    let (b_k_stride, b_n_stride) = (b_strides[b_shape.len() - 2], b_strides[b_shape.len() - 1]);
    // batch-effective strides aligned to out's batch dims [0..r-2].
    let a_beff = batch_eff(r - 2, a_shape, &a_strides);
    let b_beff = batch_eff(r - 2, b_shape, &b_strides);

    // params: _0 ret, _1 a, _2 b, [epilogue leaves, read-only], c (output, LAST - inputs bind first).
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(dt.clone(), false), false),
        ld(slice_dtype(dt.clone(), false), false),
    ];
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(dt.clone(), true), true));
    let mut al = Alloc::new(params);
    let a = local(1);
    let b = local(2);
    let leaves: Vec<Local> = (0..leaf_count).map(|j| local(3 + j as u32)).collect();
    let c = local(3 + leaf_count as u32);
    let i = al.add(Ty::Usize, false);
    let len = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let mrow = al.add(Ty::Usize, false);
    let ncol = al.add(Ty::Usize, false);
    let a_base = al.add(Ty::Usize, true);
    let b_base = al.add(Ty::Usize, true);
    let div = al.add(Ty::Usize, false);
    let md = al.add(Ty::Usize, false);
    let term = al.add(Ty::Usize, false);
    let off_new = al.add(Ty::Usize, false);
    let acc = al.add(Ty::F32, true);
    let kk = al.add(Ty::Usize, true);
    let k_lt = al.add(Ty::Bool, false);
    let pa = al.add(Ty::Usize, false);
    let kn = al.add(Ty::Usize, false);
    let pb = al.add(Ty::Usize, false);
    let va = al.add(Ty::F32, false);
    let vb = al.add(Ty::F32, false);
    let prod = al.add(Ty::F32, false);
    let acc_new = al.add(Ty::F32, false);
    let k_new = al.add(Ty::Usize, false);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let coord = |dst: Local, d: usize, body: &mut Vec<Statement>| {
        // dst = (i / out_strides[d]) % out_shape[d]
        body.push(Statement::Assign(
            Place::local(div),
            Rvalue::BinaryOp(BinOp::Div, copy(Place::local(i)), cu(out_strides[d])),
        ));
        body.push(Statement::Assign(
            Place::local(dst),
            Rvalue::BinaryOp(BinOp::Rem, copy(Place::local(div)), cu(out_shape[d])),
        ));
    };

    // bb2: compute m,n + batch offsets + a_base(row) + b_base(col) + acc=0,kk=0 -> loop
    let mut pre = vec![
        Statement::Assign(Place::local(a_base), Rvalue::Use(cu(0))),
        Statement::Assign(Place::local(b_base), Rvalue::Use(cu(0))),
    ];
    coord(mrow, r - 2, &mut pre);
    coord(ncol, r - 1, &mut pre);
    // accumulate batch offsets
    for d in 0..(r - 2) {
        if a_beff[d] != 0 {
            coord(md, d, &mut pre); // md = batch coord at dim d (reuses div/md temps)
            pre.push(Statement::Assign(
                Place::local(term),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(md)), cu(a_beff[d])),
            ));
            pre.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(a_base)),
                    copy(Place::local(term)),
                ),
            ));
            pre.push(Statement::Assign(
                Place::local(a_base),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
        if b_beff[d] != 0 {
            coord(md, d, &mut pre);
            pre.push(Statement::Assign(
                Place::local(term),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(md)), cu(b_beff[d])),
            ));
            pre.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(b_base)),
                    copy(Place::local(term)),
                ),
            ));
            pre.push(Statement::Assign(
                Place::local(b_base),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
    }
    // a_row_base = a_base + mrow * a_m_stride  (reuse a_base in place)
    pre.push(Statement::Assign(
        Place::local(term),
        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(mrow)), cu(a_m_stride)),
    ));
    pre.push(Statement::Assign(
        Place::local(off_new),
        Rvalue::BinaryOp(
            BinOp::Add,
            copy(Place::local(a_base)),
            copy(Place::local(term)),
        ),
    ));
    pre.push(Statement::Assign(
        Place::local(a_base),
        Rvalue::Use(copy(Place::local(off_new))),
    ));
    // b_col_base = b_base + ncol * b_n_stride
    pre.push(Statement::Assign(
        Place::local(term),
        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(ncol)), cu(b_n_stride)),
    ));
    pre.push(Statement::Assign(
        Place::local(off_new),
        Rvalue::BinaryOp(
            BinOp::Add,
            copy(Place::local(b_base)),
            copy(Place::local(term)),
        ),
    ));
    pre.push(Statement::Assign(
        Place::local(b_base),
        Rvalue::Use(copy(Place::local(off_new))),
    ));
    pre.push(Statement::Assign(
        Place::local(acc),
        Rvalue::Use(match start {
            AccumulatorStart::Zero => Operand::Const(Constant::F32(0.0)),
            AccumulatorStart::Carried => copy(elem(c, i)),
        }),
    ));
    pre.push(Statement::Assign(Place::local(kk), Rvalue::Use(cu(0))));

    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(Place::local(len), Rvalue::Len(Place::local(c))),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(i)), copy(Place::local(len))),
            ),
        ],
        terminator: guard(cmp, 6, 2),
    };
    let bb2 = BasicBlock {
        statements: pre,
        terminator: Terminator::Goto {
            target: BlockId { index: 3 },
        },
    };
    let bb3 = BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(k_lt),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(kk)), cu(k)),
        )],
        terminator: guard(k_lt, 5, 4),
    };
    // The products of one `k` step: `va * vb` as stored.
    let product_stmts: Vec<Statement> = vec![
        Statement::Assign(
            Place::local(prod),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(va)), copy(Place::local(vb))),
        ),
        Statement::Assign(
            Place::local(acc_new),
            Rvalue::BinaryOp(
                BinOp::Add,
                copy(Place::local(acc)),
                copy(Place::local(prod)),
            ),
        ),
    ];
    // bb4: pa = a_base + kk*a_k_stride; kn = kk*b_k_stride; pb = b_base + kn; acc += a[pa]*b[pb]; kk++
    // The weight read: a native `dt` element, widened when `dt` is bf16 (a no-op for f32), or the checkpoint
    // weight's lane read.
    let read_vb = vec![Statement::Assign(
        Place::local(vb),
        if dt == Ty::F32 {
            Rvalue::Use(copy(elem(b, pb)))
        } else {
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(elem(b, pb)),
            }
        },
    )];
    let bb4 = BasicBlock {
        statements: [
            // a's K-stride is 1 (K is A's last dim), so pa = a_base + kk.
            Statement::Assign(
                Place::local(pa),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(a_base)),
                    copy(Place::local(kk)),
                ),
            ),
            Statement::Assign(
                Place::local(kn),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(kk)), cu(b_k_stride)),
            ),
            Statement::Assign(
                Place::local(pb),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(b_base)),
                    copy(Place::local(kn)),
                ),
            ),
            // widen the (possibly bf16) operand to f32 for the f32-accumulate dot product; a no-op for f32.
            Statement::Assign(
                Place::local(va),
                if dt == Ty::F32 {
                    Rvalue::Use(copy(elem(a, pa)))
                } else {
                    Rvalue::Cast {
                        to: Ty::F32,
                        operand: copy(elem(a, pa)),
                    }
                },
            ),
        ]
        .into_iter()
        .chain(read_vb)
        .chain(product_stmts)
        .chain([
            Statement::Assign(Place::local(acc), Rvalue::Use(copy(Place::local(acc_new)))),
            Statement::Assign(
                Place::local(k_new),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(kk)), cu(1)),
            ),
            Statement::Assign(Place::local(kk), Rvalue::Use(copy(Place::local(k_new)))),
        ])
        .collect(),
        terminator: Terminator::Goto {
            target: BlockId { index: 3 },
        },
    };
    // bb5: store. The epilogue (if any) runs over the f32 accumulator, which it rounds through `dt` first.
    let mut e = Emit::new(&mut al);
    let to_store = match epilogue {
        Some(epilogue) => emit_epilogue(&mut e, epilogue, conversions, i, &leaves, lanes, acc),
        None => acc,
    };
    let mut bb5_stmts = e.take();
    bb5_stmts.push(Statement::Assign(
        elem(c, i),
        // narrow the f32 accumulator back to the storage dtype on store; a no-op for f32.
        if dt == Ty::F32 {
            Rvalue::Use(copy(Place::local(to_store)))
        } else {
            Rvalue::Cast {
                to: dt.clone(),
                operand: copy(Place::local(to_store)),
            }
        },
    ));
    let bb5 = BasicBlock {
        statements: bb5_stmts,
        terminator: Terminator::Return,
    };
    let bb6 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    let n_params = 3 + leaf_count as u32;
    match x_groups {
        None => {
            // the flat 1-D grid: `i = ThreadIndexCall(X)`
            let bb0 = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(i),
                    dim: IndexAxis::X,
                    target: BlockId { index: 1 },
                },
            };
            Body::new(
                name,
                n_params,
                al.locals,
                vec![bb0, bb1, bb2, bb3, bb4, bb5, bb6],
            )
        }
        Some(xg) => {
            // 2-D grid fold, same convention as the pointwise synthesizer's `pointwise_body`: gx=GroupX ->
            // gy=GroupY -> group_id=gy*xg+gx, lane=LocalX -> i=group_id*WORKGROUP_SIZE+lane -> bb1 (the tail-length
            // guard). This kernel already uses blocks 0-6, so the fold blocks land at 7-9. The caller MUST bake
            // `body.workgroup_size[0] = ELEMENTWISE_2D_WORKGROUP_SIZE`.
            let wg = ELEMENTWISE_2D_WORKGROUP_SIZE;
            let gx = al.add(Ty::Usize, false);
            let gy = al.add(Ty::Usize, false);
            let group_id = al.add(Ty::Usize, false);
            let lane = al.add(Ty::Usize, false);
            let gy_idx: u32 = 7;
            let lane_idx: u32 = 8;
            let combine_idx: u32 = 9;
            let bb0 = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(gx),
                    dim: IndexAxis::GroupX,
                    target: BlockId { index: gy_idx },
                },
            };
            let bb_gy = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(gy),
                    dim: IndexAxis::GroupY,
                    target: BlockId { index: lane_idx },
                },
            };
            let bb_lane = BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(lane),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: combine_idx },
                },
            };
            let bb_combine = BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(group_id),
                        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(xg)),
                    ),
                    Statement::Assign(
                        Place::local(group_id),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            copy(Place::local(group_id)),
                            copy(Place::local(gx)),
                        ),
                    ),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(group_id)), cu(wg)),
                    ),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            copy(Place::local(i)),
                            copy(Place::local(lane)),
                        ),
                    ),
                ],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            };
            Body::new(
                name,
                n_params,
                al.locals,
                vec![
                    bb0, bb1, bb2, bb3, bb4, bb5, bb6, bb_gy, bb_lane, bb_combine,
                ],
            )
        }
    }
}
