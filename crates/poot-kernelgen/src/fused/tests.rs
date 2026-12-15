use poot_wgpu_runtime::KernelBuffer;

use super::*;
use crate::helpers::slice_f32;
use crate::unit_helpers::{assert_staged, ctx, spv, stage_nvptx};

/// Build the one-pass RMSNorm RowKernel (leaves x, w) for `n_cols` columns. Shared by the serial and
/// parallel equivalence test.
/// POOT-1448: a row kernel whose output is a `Narrow` step stores its f32 result rounded once to the fragment
/// dtype (the oracle's `round_to_fragment`, bit for bit) into an output of that dtype. A one-pass RMSNorm over rows
/// wider than the workgroup, at both dtypes. Mutation: emit `FusedScalarOp::Narrow` as a plain copy (no
/// `round_to_fragment`); the store's exact narrowing then faults in the interpreter (`InexactNarrow`).
#[test]
fn a_narrowed_row_output_is_stored_rounded_once() {
    use poot_kernel_ir::interp::{Buffer, run};
    let (num_rows, n_cols, w) = (3usize, 40usize, 8usize);
    let f32_kernel = rmsnorm_kernel(n_cols, 1e-6);
    let out_shape = [num_rows, n_cols];
    let leaves: [&[usize]; 2] = [&[num_rows, n_cols], &[n_cols]];
    let layouts = [
        Layout::contiguous(&[num_rows, n_cols]),
        Layout::contiguous(&[n_cols]),
    ];
    let x: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.37).sin() * 3.0 + 0.25)
        .collect();
    let wt: Vec<f32> = (0..n_cols).map(|j| 0.5 + j as f32 * 0.013).collect();
    let interpret = |kernel: &RowKernel, out: Buffer| -> Buffer {
        let body = fused_row_parallel_views(
            "row",
            &out_shape,
            &leaves,
            &layouts,
            kernel,
            RowGrid {
                width: w,
                x_groups: 1,
                schedule: RowSchedule::SCALAR,
            },
            RoundingConversions::NONE,
        )
        .expect("the row body generates");
        let mut buffers = vec![Buffer::from_f32s(&x), Buffer::from_f32s(&wt), out];
        run(&body, [num_rows as u32, 1, 1], &mut buffers).expect("interpreter");
        buffers.pop().unwrap()
    };
    let wide = interpret(
        &f32_kernel,
        Buffer::from_f32s(&vec![0.0; num_rows * n_cols]),
    )
    .to_f32s()
    .unwrap();
    for (dtype, ty) in [
        (FragmentDtype::Bf16, Ty::BF16),
        (FragmentDtype::F16, Ty::F16),
    ] {
        let mut narrowed = f32_kernel.clone();
        narrowed.steps.push(RowOp::Pointwise {
            op: FusedScalarOp::Narrow(dtype),
            inputs: vec![FusedInput::Step(StepId::new(6))],
        });
        narrowed.output = RowValue::Step(StepId::new(7));
        let got = interpret(
            &narrowed,
            Buffer::from_halves(ty.clone(), &vec![0.0; num_rows * n_cols]),
        )
        .to_halves()
        .unwrap();
        for (i, (got, wide)) in got.iter().zip(&wide).enumerate() {
            assert_eq!(
                got.to_bits(),
                poot_eval::round_to_fragment(dtype, *wide).to_bits(),
                "{dtype:?} element {i}: {got} from {wide}"
            );
        }
    }
}

fn rmsnorm_kernel(n_cols: usize, eps: f32) -> RowKernel {
    RowKernel {
        n_leaves: 2, // x, w
        leaf_storage: vec![BufferStorage::f32(); 2],
        n_cols,
        steps: vec![
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Mul),
                inputs: vec![
                    FusedInput::Leaf(LeafId::new(0)),
                    FusedInput::Leaf(LeafId::new(0)),
                ],
            },
            RowOp::Reduce {
                op: RowReduce::Sum,
                input: FusedInput::Step(StepId::new(0)),
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Mul),
                inputs: vec![
                    FusedInput::Step(StepId::new(1)),
                    FusedInput::Lit(1.0 / n_cols as f32),
                ],
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Add),
                inputs: vec![FusedInput::Step(StepId::new(2)), FusedInput::Lit(eps)],
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Math(MathOp::Sqrt),
                inputs: vec![FusedInput::Step(StepId::new(3))],
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Div),
                inputs: vec![
                    FusedInput::Leaf(LeafId::new(0)),
                    FusedInput::Step(StepId::new(4)),
                ],
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Mul),
                inputs: vec![
                    FusedInput::Step(StepId::new(5)),
                    FusedInput::Leaf(LeafId::new(1)),
                ],
            },
        ],
        output: RowValue::Step(StepId::new(6)),
        side_outputs: Vec::new(),
    }
}

/// Stage the row kernels' NVPTX for `ptx-check`. It needs no wgpu context, so a machine without a graphics
/// device (a PTX pod) still stages them; the dispatching tests below only run on a wgpu device.
#[test]
fn fused_row_kernels_emit_valid_nvptx() {
    let rmsnorm = fused_row(
        "rmsnorm",
        &[1, 1, 4],
        &[&[1, 1, 4], &[4]],
        &rmsnorm_kernel(4, 1e-6),
    )
    .expect("fused_row precondition");
    stage_nvptx(&rmsnorm);
    let softmax = fused_row(
        "softmax",
        &[1, 1, 1, 4],
        &[&[1, 1, 1, 4]],
        &softmax_kernel(4),
    )
    .expect("fused_row precondition");
    stage_nvptx(&softmax);
    let (num_rows, n_cols) = (3usize, 8usize);
    let leaves: [&[usize]; 2] = [&[num_rows, n_cols], &[n_cols]];
    let layouts = [
        Layout::contiguous(&[num_rows, n_cols]),
        Layout::contiguous(&[n_cols]),
    ];
    let parallel = fused_row_parallel_views(
        "rms_par",
        &[num_rows, n_cols],
        &leaves,
        &layouts,
        &rmsnorm_kernel(n_cols, 1e-6),
        RowGrid {
            width: 4,
            x_groups: 1,
            schedule: RowSchedule::SCALAR,
        },
        RoundingConversions::F16,
    )
    .expect("fused_row_parallel_views precondition");
    stage_nvptx(&parallel);
    assert_staged(&["rmsnorm", "softmax", "rms_par"]);
}

#[test]
fn fused_row_rmsnorm_one_pass() {
    // One-pass RMSNorm as a row-wise fused kernel. Region (leaves x[1,1,N], w[N]):
    //   sq = x*x ; ss = sum(sq) ; ms = ss*(1/N) ; mse = ms+eps ; den = sqrt(mse) ;
    //   xn = x/den ; out = xn*w.
    // One reduction + a scalar chain + a recomputed epilogue, one kernel.
    let Some(ctx) = ctx() else { return };
    let n = 4usize;
    let eps = 1e-6f32;
    let k = rmsnorm_kernel(n, eps);
    let body =
        fused_row("rmsnorm", &[1, 1, n], &[&[1, 1, n], &[n]], &k).expect("fused_row precondition");
    let s = spv(&body, "rmsnorm");
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [2.0f32, 0.5, 1.0, 1.5];
    let mut bufs = [
        KernelBuffer::read_only_f32(&x),
        KernelBuffer::read_only_f32(&w),
        KernelBuffer::write_f32(n),
    ];
    ctx.dispatch("test", &s, [64, 1, 1], [n as u32, 1, 1], &mut bufs)
        .unwrap();
    // reference
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let den = (ss / n as f32 + eps).sqrt();
    let want: Vec<f32> = x.iter().zip(&w).map(|(a, b)| (a / den) * b).collect();
    let got = bufs[2].as_f32();
    for (g, e) in got.iter().zip(&want) {
        assert!((g - e).abs() <= 1e-5, "rmsnorm: got {g} want {e}");
    }
}

fn softmax_kernel(n_cols: usize) -> RowKernel {
    RowKernel {
        n_leaves: 1,
        leaf_storage: vec![BufferStorage::f32()],
        n_cols,
        steps: vec![
            RowOp::Reduce {
                op: RowReduce::Max,
                input: FusedInput::Leaf(LeafId::new(0)),
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Sub),
                inputs: vec![
                    FusedInput::Leaf(LeafId::new(0)),
                    FusedInput::Step(StepId::new(0)),
                ],
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Math(MathOp::Exp),
                inputs: vec![FusedInput::Step(StepId::new(1))],
            },
            RowOp::Reduce {
                op: RowReduce::Sum,
                input: FusedInput::Step(StepId::new(2)),
            },
            RowOp::Pointwise {
                op: FusedScalarOp::Binary(BinOp::Div),
                inputs: vec![
                    FusedInput::Step(StepId::new(2)),
                    FusedInput::Step(StepId::new(3)),
                ],
            },
        ],
        output: RowValue::Step(StepId::new(4)),
        side_outputs: Vec::new(),
    }
}

#[test]
fn fused_row_softmax_two_reductions() {
    // Fused softmax = two chained reductions in one row kernel. Region (leaf scores[1,1,1,S]):
    //   m = max(scores) ; shifted = scores - m ; e = exp(shifted) ; s = sum(e) ; p = e / s.
    // The sum pass and the output pass both recompute e = exp(scores-m) from the already-reduced m.
    let Some(ctx) = ctx() else { return };
    let sz = 4usize;
    let k = softmax_kernel(sz);
    let body = fused_row("softmax", &[1, 1, 1, sz], &[&[1, 1, 1, sz]], &k)
        .expect("fused_row precondition");
    let s = spv(&body, "softmax");
    let scores = [1.0f32, 2.0, 3.0, 4.0];
    let mut bufs = [
        KernelBuffer::read_only_f32(&scores),
        KernelBuffer::write_f32(sz),
    ];
    ctx.dispatch("test", &s, [64, 1, 1], [sz as u32, 1, 1], &mut bufs)
        .unwrap();
    let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = scores.iter().map(|v| (v - m).exp()).collect();
    let den: f32 = e.iter().sum();
    let want: Vec<f32> = e.iter().map(|v| v / den).collect();
    let got = bufs[1].as_f32();
    let sum: f32 = got.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1e-5,
        "softmax must sum to 1, got {sum}"
    );
    for (g, e) in got.iter().zip(&want) {
        assert!((g - e).abs() <= 1e-5, "softmax: got {g} want {e}");
    }
}

#[test]
fn fused_row_rmsnorm_multi_row() {
    // num_rows > 1: 3 independent rows of length N. Validates row indexing + the num_rows guard (the
    // launch grid is 3*N threads; only the first 3 do work).
    let Some(ctx) = ctx() else { return };
    let (rows, n) = (3usize, 4usize);
    let eps = 1e-6f32;
    let k = rmsnorm_kernel(n, eps);
    let body =
        fused_row("rmsnorm3", &[rows, n], &[&[rows, n], &[n]], &k).expect("fused_row precondition");
    let s = spv(&body, "rmsnorm3");
    let x: Vec<f32> = (0..rows * n).map(|i| (i as f32) * 0.3 - 1.0).collect();
    let w = [1.0f32, 2.0, 0.5, 1.5];
    let mut bufs = [
        KernelBuffer::read_only_f32(&x),
        KernelBuffer::read_only_f32(&w),
        KernelBuffer::write_f32(rows * n),
    ];
    ctx.dispatch("test", &s, [64, 1, 1], [(rows * n) as u32, 1, 1], &mut bufs)
        .unwrap();
    let got = bufs[2].as_f32();
    for r in 0..rows {
        let row = &x[r * n..r * n + n];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let den = (ss / n as f32 + eps).sqrt();
        for c in 0..n {
            let want = (row[c] / den) * w[c];
            assert!(
                (got[r * n + c] - want).abs() <= 1e-5,
                "row {r} col {c}: got {} want {want}",
                got[r * n + c]
            );
        }
    }
}

#[test]
fn fused_row_parallel_matches_serial_rmsnorm() {
    // The workgroup-per-row parallel RMSNorm kernel matches the serial fused_row within a tight
    // tolerance (the sum reassociates over lane partials). Multi-row (GroupX) and n_cols > w (each lane
    // strides several columns).
    let Some(ctx) = ctx() else { return };
    let num_rows = 3usize;
    let n_cols = 8usize;
    let w = 4usize; // lanes < cols: each lane handles 2 columns
    let eps = 1e-6f32;
    let k = rmsnorm_kernel(n_cols, eps);
    let out_shape = [num_rows, n_cols];
    let leaves: [&[usize]; 2] = [&[num_rows, n_cols], &[n_cols]];
    let layouts = [
        Layout::contiguous(&[num_rows, n_cols]),
        Layout::contiguous(&[n_cols]),
    ];

    // deterministic inputs.
    let x: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.37).sin() + 1.5)
        .collect();
    let wt: Vec<f32> = (0..n_cols).map(|j| 0.5 + j as f32 * 0.1).collect();

    let serial = fused_row("rms_ser", &out_shape, &leaves, &k).expect("fused_row precondition");
    let parallel = fused_row_parallel_views(
        "rms_par",
        &out_shape,
        &leaves,
        &layouts,
        &k,
        RowGrid {
            width: w,
            x_groups: 1,
            schedule: RowSchedule::SCALAR,
        },
        RoundingConversions::NONE,
    )
    .expect("fused_row_parallel_views precondition");
    let s_ser = spv(&serial, "rms_ser");
    let s_par = spv(&parallel, "rms_par");

    let run = |s: &poot_codegen::CompiledKernel, wg: [u32; 3], threads: [u32; 3]| -> Vec<f32> {
        let mut bufs = [
            KernelBuffer::read_only_f32(&x),
            KernelBuffer::read_only_f32(&wt),
            KernelBuffer::write_f32(num_rows * n_cols),
        ];
        ctx.dispatch("test", s, wg, threads, &mut bufs).unwrap();
        bufs[2].as_f32().to_vec()
    };
    let got_ser = run(&s_ser, [64, 1, 1], [num_rows as u32, 1, 1]);
    let got_par = run(&s_par, [w as u32, 1, 1], [(num_rows * w) as u32, 1, 1]);

    // host reference.
    let mut want = vec![0.0f32; num_rows * n_cols];
    for r in 0..num_rows {
        let ss: f32 = (0..n_cols).map(|j| x[r * n_cols + j].powi(2)).sum();
        let den = (ss / n_cols as f32 + eps).sqrt();
        for j in 0..n_cols {
            want[r * n_cols + j] = x[r * n_cols + j] / den * wt[j];
        }
    }
    for i in 0..num_rows * n_cols {
        let rel = (got_par[i] - want[i]).abs() / want[i].abs().max(1e-6);
        assert!(
            rel <= 1e-5,
            "parallel vs host at {i}: {} vs {}",
            got_par[i],
            want[i]
        );
        let rel2 = (got_par[i] - got_ser[i]).abs() / got_ser[i].abs().max(1e-6);
        assert!(
            rel2 <= 1e-5,
            "parallel vs serial at {i}: {} vs {}",
            got_par[i],
            got_ser[i]
        );
    }
}

#[test]
fn fused_row_parallel_matches_serial_softmax() {
    // Fused softmax (max + sum, two reductions) parallel vs serial. Max has no reassociation; the final
    // probabilities match the serial kernel within tolerance (the sum reassociates).
    let Some(ctx) = ctx() else { return };
    let num_rows = 2usize;
    let sz = 10usize;
    let w = 4usize;
    let k = softmax_kernel(sz);
    let out_shape = [num_rows, sz];
    let leaves: [&[usize]; 1] = [&[num_rows, sz]];
    let layouts = [Layout::contiguous(&[num_rows, sz])];
    let scores: Vec<f32> = (0..num_rows * sz)
        .map(|i| (i as f32 * 0.7).cos() * 3.0)
        .collect();

    let serial = fused_row("sm_ser", &out_shape, &leaves, &k).expect("fused_row precondition");
    let parallel = fused_row_parallel_views(
        "sm_par",
        &out_shape,
        &leaves,
        &layouts,
        &k,
        RowGrid {
            width: w,
            x_groups: 1,
            schedule: RowSchedule::SCALAR,
        },
        RoundingConversions::NONE,
    )
    .expect("fused_row_parallel_views precondition");
    let s_ser = spv(&serial, "sm_ser");
    let s_par = spv(&parallel, "sm_par");
    let run = |s: &poot_codegen::CompiledKernel, wg: [u32; 3], threads: [u32; 3]| -> Vec<f32> {
        let mut bufs = [
            KernelBuffer::read_only_f32(&scores),
            KernelBuffer::write_f32(num_rows * sz),
        ];
        ctx.dispatch("test", s, wg, threads, &mut bufs).unwrap();
        bufs[1].as_f32().to_vec()
    };
    let got_ser = run(&s_ser, [64, 1, 1], [num_rows as u32, 1, 1]);
    let got_par = run(&s_par, [w as u32, 1, 1], [(num_rows * w) as u32, 1, 1]);

    // each row's probabilities sum to 1 and match the serial kernel.
    for r in 0..num_rows {
        let sum: f32 = (0..sz).map(|j| got_par[r * sz + j]).sum();
        assert!((sum - 1.0).abs() <= 1e-4, "row {r} softmax sums to {sum}");
        for j in 0..sz {
            let i = r * sz + j;
            let rel = (got_par[i] - got_ser[i]).abs() / got_ser[i].abs().max(1e-6);
            assert!(
                rel <= 1e-5,
                "softmax parallel vs serial at {i}: {} vs {}",
                got_par[i],
                got_ser[i]
            );
        }
    }
}
/// A step reading both leaves, then `steps` chained steps of `op`, each reading `arity` operands (the
/// first from the step before, the rest from the leaves). The leading step keeps both leaves read
/// whatever `steps` is, so a body with none differs from one with eight by the ops alone.
fn chain(op: FusedScalarOp, arity: usize, steps: usize, leaf: LeafTy) -> FusedKernel {
    let mut all = vec![ScalarStep {
        op: FusedScalarOp::Binary(BinOp::Add),
        inputs: vec![
            FusedInput::Leaf(LeafId::new(0)),
            FusedInput::Leaf(LeafId::new(1)),
        ],
    }];
    all.extend((0..steps).map(|s| {
        ScalarStep {
            op,
            inputs: (0..arity)
                .map(|i| {
                    if i == 0 {
                        FusedInput::Step(StepId::new(s))
                    } else {
                        FusedInput::Leaf(LeafId::new(i % 2))
                    }
                })
                .collect(),
        }
    }));
    FusedKernel {
        leaf_tys: vec![leaf; 2],
        output: FusedInput::Step(StepId::new(steps)),
        steps: all,
    }
}

/// The size bounds are what a caller refuses on before any generator runs, so they must never sit
/// below the body a generator really builds. Every op's emitter is measured, over the f32 and the
/// I32 synthesizers, at ranks that change the leaf-read cost: a region of eight steps against the same
/// region with none, so the fixed and per-leaf terms cancel and each op's own cost is what is compared.
/// Mutation: lower one op's `size()` (the Erf locals, say); the row for that op fails with the bound's
/// growth under the built body's.
#[test]
fn pointwise_size_bounds_every_ops_generated_body() {
    let float_ops = [
        (FusedScalarOp::Unary(UnOp::Neg), 1),
        (FusedScalarOp::Math(MathOp::Exp), 1),
        (FusedScalarOp::Recip, 1),
        (FusedScalarOp::Binary(BinOp::Add), 2),
        (FusedScalarOp::Binary(BinOp::Ge), 2),
        (FusedScalarOp::Tanh, 1),
        (FusedScalarOp::Erf, 1),
    ];
    let i32_ops = [
        (FusedScalarOp::Unary(UnOp::Not), 1),
        (FusedScalarOp::GeU, 2),
        (FusedScalarOp::RemU, 2),
        (FusedScalarOp::Select, 3),
        (FusedScalarOp::Binary(BinOp::Shl), 2),
        (FusedScalarOp::Binary(BinOp::Shr), 2),
        (FusedScalarOp::Binary(BinOp::Lt), 2),
        (FusedScalarOp::Binary(BinOp::Add), 2),
    ];
    let grew = |built: (BodySize, BodySize), bound: (BodySize, BodySize)| {
        let over =
            |built: (usize, usize), bound: (usize, usize)| built.1 - built.0 <= bound.1 - bound.0;
        over(
            (built.0.instructions, built.1.instructions),
            (bound.0.instructions, bound.1.instructions),
        ) && over(
            (built.0.locals, built.1.locals),
            (bound.0.locals, bound.1.locals),
        )
    };
    for rank in [1usize, 2, 4] {
        let out_shape = vec![2usize; rank];
        let leaves: [&[usize]; 2] = [&out_shape, &out_shape];
        let layouts = [
            Layout::contiguous(&out_shape),
            Layout::contiguous(&out_shape),
        ];
        for (op, arity) in float_ops {
            let (empty, full) = (
                chain(op, arity, 0, LeafTy::F32),
                chain(op, arity, 8, LeafTy::F32),
            );
            let build = |k: &FusedKernel| {
                BodySize::of(
                    &fused_views(
                        "k",
                        &out_shape,
                        &leaves,
                        &layouts,
                        k,
                        None,
                        RoundingConversions::NONE,
                    )
                    .unwrap(),
                )
            };
            let (built, bound) = (
                (build(&empty), build(&full)),
                (
                    pointwise_size(&empty, rank, 0, false),
                    pointwise_size(&full, rank, 0, false),
                ),
            );
            assert!(
                grew(built, bound),
                "f32 {op:?} rank {rank}: bound grows {bound:?}, the built body {built:?}"
            );
        }
        // A float `Select` reads its I32 condition leaf beside two float branch leaves.
        {
            let select = |steps: usize| FusedKernel {
                leaf_tys: vec![LeafTy::I32, LeafTy::F32, LeafTy::F32],
                steps: (0..steps)
                    .map(|s| ScalarStep {
                        op: FusedScalarOp::Select,
                        inputs: vec![
                            FusedInput::Leaf(LeafId::new(0)),
                            if s == 0 {
                                FusedInput::Leaf(LeafId::new(1))
                            } else {
                                FusedInput::Step(StepId::new(s - 1))
                            },
                            FusedInput::Leaf(LeafId::new(2)),
                        ],
                    })
                    .collect(),
                output: if steps == 0 {
                    FusedInput::Leaf(LeafId::new(1))
                } else {
                    FusedInput::Step(StepId::new(steps - 1))
                },
            };
            let shapes: [&[usize]; 3] = [&out_shape, &out_shape, &out_shape];
            let select_layouts = [
                Layout::contiguous(&out_shape),
                Layout::contiguous(&out_shape),
                Layout::contiguous(&out_shape),
            ];
            for x_groups in [None, Some(4)] {
                let (empty, full) = (select(0), select(8));
                let build = |k: &FusedKernel| {
                    BodySize::of(
                        &fused_views(
                            "k",
                            &out_shape,
                            &shapes,
                            &select_layouts,
                            k,
                            x_groups,
                            RoundingConversions::NONE,
                        )
                        .unwrap(),
                    )
                };
                let (built, bound) = (
                    (build(&empty), build(&full)),
                    (
                        pointwise_size(&empty, rank, 0, false),
                        pointwise_size(&full, rank, 0, false),
                    ),
                );
                assert!(
                    grew(built, bound),
                    "f32 Select rank {rank} grid {x_groups:?}: bound grows {bound:?}, the built body {built:?}"
                );
            }
        }
        for (op, arity) in i32_ops {
            for x_groups in [None, Some(4)] {
                let (empty, full) = (
                    chain(op, arity, 0, LeafTy::I32),
                    chain(op, arity, 8, LeafTy::I32),
                );
                let build = |k: &FusedKernel| {
                    BodySize::of(
                        &fused_i32_views_grid("k", &out_shape, &leaves, &layouts, k, x_groups)
                            .unwrap(),
                    )
                };
                let (built, bound) = (
                    (build(&empty), build(&full)),
                    (
                        pointwise_size(&empty, rank, 0, false),
                        pointwise_size(&full, rank, 0, false),
                    ),
                );
                assert!(
                    grew(built, bound),
                    "i32 {op:?} rank {rank} grid {x_groups:?}: bound grows {bound:?}, the built body {built:?}"
                );
            }
        }
    }

    // Also cover `fused_views_vec4` growth across every vec4 op, literal splats, and Splat broadcast reads.
    let vec4_ops = [
        (FusedScalarOp::Binary(BinOp::Add), 2),
        (FusedScalarOp::Binary(BinOp::Sub), 2),
        (FusedScalarOp::Binary(BinOp::Mul), 2),
        (FusedScalarOp::Binary(BinOp::Div), 2),
        (FusedScalarOp::Unary(UnOp::Neg), 1),
        (FusedScalarOp::Recip, 1),
    ];
    for rank in [1usize, 2, 4] {
        let out_shape = vec![4usize; rank];
        let mut bcast_shape = out_shape.clone();
        *bcast_shape.last_mut().unwrap() = 1;
        let leaves: [&[usize]; 2] = [&out_shape, &bcast_shape];
        let layouts = [
            Layout::contiguous(&out_shape),
            Layout::contiguous(&bcast_shape),
        ];
        for x_groups in [None, Some(4)] {
            for (op, arity) in vec4_ops {
                let (empty, full) = (
                    chain(op, arity, 0, LeafTy::F32),
                    chain(op, arity, 8, LeafTy::F32),
                );
                let build = |k: &FusedKernel| {
                    BodySize::of(
                        &fused_views_vec4("k", &out_shape, &leaves, &layouts, k, x_groups).unwrap(),
                    )
                };
                let (built, bound) = (
                    (build(&empty), build(&full)),
                    (
                        pointwise_size(&empty, rank, 0, true),
                        pointwise_size(&full, rank, 0, true),
                    ),
                );
                assert!(
                    grew(built, bound),
                    "vec4 {op:?} rank {rank} grid {x_groups:?}: bound grows {bound:?}, the built body {built:?}"
                );
                assert!(
                    built.1.instructions <= bound.1.instructions
                        && built.1.locals <= bound.1.locals,
                    "vec4 {op:?} rank {rank} grid {x_groups:?}: bound {:?} is under built body {:?}",
                    bound.1,
                    built.1
                );
            }
            // Worst-case `Lit` splat operands + `Recip` steps + `Vec4ReadMode::Splat` leaves.
            let splat_k = FusedKernel {
                leaf_tys: vec![LeafTy::F32; 2],
                steps: vec![
                    ScalarStep {
                        op: FusedScalarOp::Binary(BinOp::Mul),
                        inputs: vec![FusedInput::Leaf(LeafId::new(0)), FusedInput::Lit(2.5)],
                    },
                    ScalarStep {
                        op: FusedScalarOp::Recip,
                        inputs: vec![FusedInput::Step(StepId::new(0))],
                    },
                    ScalarStep {
                        op: FusedScalarOp::Binary(BinOp::Add),
                        inputs: vec![
                            FusedInput::Step(StepId::new(1)),
                            FusedInput::Leaf(LeafId::new(1)),
                        ],
                    },
                ],
                output: FusedInput::Step(StepId::new(2)),
            };
            let built = BodySize::of(
                &fused_views_vec4("k", &out_shape, &leaves, &layouts, &splat_k, x_groups).unwrap(),
            );
            let bound = pointwise_size(&splat_k, rank, 0, true);
            assert!(
                built.instructions <= bound.instructions && built.locals <= bound.locals,
                "vec4 lit+recip+splat rank {rank} grid {x_groups:?}: bound {bound:?} is under built {built:?}"
            );
        }
    }
}

/// The packed store and the lane reads are the I32 form's own growth; the bound has to cover them.
#[test]
fn pointwise_size_bounds_a_packed_lane_region() {
    let out_shape = [3usize, 2];
    let leaf_shape = [3usize, 2];
    let k = FusedKernel {
        leaf_tys: vec![LeafTy::I32; 1],
        steps: vec![ScalarStep {
            op: FusedScalarOp::Binary(BinOp::Add),
            inputs: vec![
                FusedInput::LeafLane {
                    leaf: LeafId::new(0),
                    lane: LaneId::new(0),
                },
                FusedInput::LeafLane {
                    leaf: LeafId::new(0),
                    lane: LaneId::new(1),
                },
            ],
        }],
        output: FusedInput::Step(StepId::new(0)),
    };
    let pack = [
        FusedInput::Step(StepId::new(0)),
        FusedInput::LeafLane {
            leaf: LeafId::new(0),
            lane: LaneId::new(1),
        },
    ];
    let body = fused_i32_views_grid_pack(
        "k",
        &out_shape,
        &[&leaf_shape],
        &[Layout::contiguous(&leaf_shape)],
        &k,
        None,
        &pack,
    )
    .unwrap();
    let (built, bound) = (
        BodySize::of(&body),
        pointwise_size(&k, 2, pack.len(), false),
    );
    assert!(
        built.instructions <= bound.instructions && built.locals <= bound.locals,
        "packed bound {bound:?} is under the built body {built:?}"
    );
}

/// The row bound counts one pointwise-chain recomputation per reduction plus the output pass; the
/// two production-shaped kernels and a widths sweep must stay under it. Mutation: drop the
/// `reductions + 1` evaluation factor to `1`; the softmax rows (two reductions) go red.
#[test]
fn row_size_bounds_the_generated_row_bodies() {
    for (name, k) in [
        ("rmsnorm", rmsnorm_kernel(8, 1e-6)),
        ("softmax", softmax_kernel(8)),
    ] {
        let out_shape = [2usize, 8];
        let leaf_shapes: Vec<Vec<usize>> = (0..k.n_leaves)
            .map(|leaf| if leaf == 0 { vec![2, 8] } else { vec![8] })
            .collect();
        let leaves: Vec<&[usize]> = leaf_shapes.iter().map(Vec::as_slice).collect();
        let layouts: Vec<Layout> = leaves.iter().map(|s| Layout::contiguous(s)).collect();
        for w in [1usize, 2, 7, 32, 64, 128, 256, 512, 1024] {
            let schedules = if w >= 32 && w.is_power_of_two() {
                vec![
                    RowSchedule::SCALAR,
                    RowSchedule {
                        subgroup_reduce: true,
                        vec_width: 1,
                        cache_max_iters: RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                        multi_row: false,
                    },
                    RowSchedule {
                        subgroup_reduce: true,
                        vec_width: RowSchedule::VEC4_WIDTH,
                        cache_max_iters: RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                        multi_row: false,
                    },
                    RowSchedule {
                        subgroup_reduce: false,
                        vec_width: 1,
                        cache_max_iters: 0,
                        multi_row: true,
                    },
                ]
            } else {
                vec![RowSchedule::SCALAR]
            };
            for schedule in schedules {
                let body = fused_row_parallel_views(
                    "k",
                    &out_shape,
                    &leaves,
                    &layouts,
                    &k,
                    RowGrid {
                        width: w,
                        x_groups: 1,
                        schedule,
                    },
                    RoundingConversions::NONE,
                )
                .unwrap();
                let (built, bound) = (BodySize::of(&body), row_size(&k, 2, w, schedule));
                assert!(
                    built.instructions <= bound.instructions && built.locals <= bound.locals,
                    "{name} w={w} schedule={schedule:?}: bound {bound:?} is under the built body {built:?}"
                );
            }
        }
    }
}

/// Static context for the serial test-only row emitter [`fused_row_views`].
struct RowCtx<'a> {
    k: &'a RowKernel,
    kind: &'a [RowKind],
    leaf_eff: &'a [Vec<usize>],
    leaf_base: &'a [usize],
    lanes: &'a [WeightLane],
    out_strides: &'a [usize],
    out_shape: &'a [usize],
    scalar_reg: &'a [Option<Local>],
    conversions: RoundingConversions,
}

fn emit_row_value(
    ctx: &RowCtx<'_>,
    local: usize,
    i_local: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    memo: &mut HashMap<usize, Local>,
) -> Result<Local, KernelGenError> {
    if let Some(&l) = memo.get(&local) {
        return Ok(l);
    }
    let n = ctx.k.n_leaves;
    let res = if local < n {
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

/// Synthesize one row-wise kernel for a reduction-rooted region: one thread per row computes each last-axis
/// reduction into a register (recomputing the pointwise chain that feeds it), threads the per-row scalar chain,
/// then writes the output row (the one-pass RMSNorm / fused softmax shape). Serial over the row (like
/// `reduce_last`), so it lowers on both backends with no private array. The launch grid is the output numel;
/// threads with `row >= num_rows` no-op via the baked guard.
///
/// Only this crate's own tests call the serial form directly today; the production path is the parallel
/// twin, [`fused_row_parallel_views`].
fn fused_row(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    k: &RowKernel,
) -> Result<Body, KernelGenError> {
    let layouts: Vec<Layout> = leaf_shapes.iter().map(|s| Layout::contiguous(s)).collect();
    fused_row_views(name, out_shape, leaf_shapes, &layouts, k)
}

/// [`fused_row`] reading each leaf through its own physical [`Layout`]. Byte-identical to `fused_row` when every
/// layout is `Layout::contiguous`.
fn fused_row_views(
    name: &str,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &RowKernel,
) -> Result<Body, KernelGenError> {
    let conversions = RoundingConversions::NONE;
    if leaf_shapes.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_views",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves,
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_views",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves,
            actual: leaf_layouts.len(),
        });
    }
    let lanes = row_lanes("fused_row_views", k)?;
    let n = k.n_leaves;
    let n_cols = k.n_cols;
    let out_numel: usize = out_shape.iter().product::<usize>().max(1);
    let num_rows = out_numel / n_cols.max(1);
    let out_strides = row_major_strides(out_shape);
    let (leaf_eff, leaf_base): (Vec<Vec<usize>>, Vec<usize>) = leaf_shapes
        .iter()
        .zip(leaf_layouts.iter())
        .map(|(s, layout)| view_eff_strides(out_shape, s, layout))
        .unzip();

    // classify each region-local as Row (per-element) or Scalar (per-row).
    let total = n + k.steps.len();
    let mut kind = vec![RowKind::Row; total];
    for (s, step) in k.steps.iter().enumerate() {
        kind[n + s] = match step {
            RowOp::Reduce { .. } | RowOp::ScalarLeaf { .. } => RowKind::Scalar,
            RowOp::Pointwise { inputs, .. } => {
                let any_row = inputs.iter().any(|i| match i {
                    FusedInput::Leaf(_) => true,
                    FusedInput::Step(st) => kind[n + st.index()] == RowKind::Row,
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

    // params: leaves are locals 1..=n, the output is local n+1.
    let mut locals = vec![ld(Ty::Unit, false)];
    for lane in &lanes {
        locals.push(lane.param());
    }
    locals.push(ld(slice_f32(true), true));
    let mut al = Alloc::new(locals);
    let out_local = local((n + 1) as u32);
    let row = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let j = al.add(Ty::Usize, true);
    let i_local = al.add(Ty::Usize, false);
    let base = al.add(Ty::Usize, false);
    let j_new = al.add(Ty::Usize, false);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    // scalar registers: an acc local per Reduce, a result local per Scalar Pointwise. Pre-allocate.
    let mut scalar_reg: Vec<Option<Local>> = vec![None; total];
    for (s, step) in k.steps.iter().enumerate() {
        let id = n + s;
        if kind[id] == RowKind::Scalar {
            scalar_reg[id] = Some(al.add(Ty::F32, true));
        } else {
            let _ = step;
        }
    }

    // helper to read a scalar operand (already-computed register or a literal).
    let scalar_operand = |inp: &FusedInput, scalar_reg: &[Option<Local>]| -> Operand {
        match inp {
            FusedInput::Step(s) => copy(Place::local(
                scalar_reg[n + s.index()].expect("scalar ready"),
            )),
            FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
            FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                panic!("f32 fused kernel cannot carry an I32 packed lane or literal")
            }
            FusedInput::Leaf(_) => unreachable!("a scalar step cannot take a row leaf operand"),
        }
    };

    // build the passes. `blocks` starts at id 2 (bb0/bb1 are the prologue); `pending` holds straight-line
    // scalar assignments waiting to be placed at the head of the next pass.
    let mut blocks: Vec<BasicBlock> = Vec::new(); // body blocks, ids 2..
    let mut pending: Vec<Statement> = Vec::new();
    let bid = |body_idx: usize| (2 + body_idx) as u32; // body block index -> absolute block id

    // emit i = row*n_cols + j at the top of a col-loop body, into i_local.
    let emit_i = |stmts: &mut Vec<Statement>| {
        stmts.push(Statement::Assign(
            Place::local(base),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(row)), cu(n_cols)),
        ));
        stmts.push(Statement::Assign(
            Place::local(i_local),
            Rvalue::BinaryOp(BinOp::Add, copy(Place::local(base)), copy(Place::local(j))),
        ));
    };

    let ctx_kind = kind.clone();
    let ctx_leaf_eff = leaf_eff.clone();
    let ctx_leaf_base = leaf_base.clone();

    for (s, step) in k.steps.iter().enumerate() {
        match step {
            RowOp::Pointwise { op, inputs } if kind[n + s] == RowKind::Scalar => {
                // a per-row scalar op: straight-line, queued into `pending`.
                let operands: Vec<Operand> = inputs
                    .iter()
                    .map(|i| scalar_operand(i, &scalar_reg))
                    .collect();
                let dst = scalar_reg[n + s].unwrap();
                emit_scalar_op(
                    dst,
                    FloatOp::new(*op).expect("a row fixture holds float ops"),
                    &operands,
                    conversions,
                    &mut al,
                    &mut pending,
                );
            }
            RowOp::Pointwise { .. } => { /* a Map: recomputed on demand, nothing to emit here */ }
            RowOp::ScalarLeaf { .. } => {
                unreachable!("serial row reference fixture uses no ScalarLeaf steps")
            }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let acc = scalar_reg[n + s].unwrap();
                let pre = blocks.len();
                let hdr = pre + 1;
                let bodyb = pre + 2;
                let next = pre + 3;
                // pre: pending + acc=init + j=0 -> hdr
                let mut pre_stmts = std::mem::take(&mut pending);
                pre_stmts.push(Statement::Assign(
                    Place::local(acc),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));
                pre_stmts.push(Statement::Assign(Place::local(j), Rvalue::Use(cu(0))));
                blocks.push(BasicBlock {
                    statements: pre_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId { index: bid(hdr) },
                    },
                });
                // hdr: cmp = j < n_cols; if false -> next, else body
                blocks.push(BasicBlock {
                    statements: vec![Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(j)), cu(n_cols)),
                    )],
                    terminator: guard(cmp, bid(next), bid(bodyb)),
                });
                // body: i = row*N+j; v = row_value(input); acc = acc bop v; j += 1 -> hdr
                let ctx = RowCtx {
                    k,
                    kind: &ctx_kind,
                    leaf_eff: &ctx_leaf_eff,
                    leaf_base: &ctx_leaf_base,
                    lanes: &lanes,
                    out_strides: &out_strides,
                    out_shape,
                    scalar_reg: &scalar_reg,
                    conversions,
                };
                let mut body_stmts: Vec<Statement> = Vec::new();
                emit_i(&mut body_stmts);
                let mut memo = std::collections::HashMap::new();
                let in_local = match input {
                    FusedInput::Leaf(jx) => emit_row_value(
                        &ctx,
                        jx.index(),
                        i_local,
                        &mut al,
                        &mut body_stmts,
                        &mut memo,
                    ),
                    FusedInput::Step(st) => emit_row_value(
                        &ctx,
                        n + st.index(),
                        i_local,
                        &mut al,
                        &mut body_stmts,
                        &mut memo,
                    ),
                    FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                        unreachable!("reduce over a literal")
                    }
                };
                let acc_new = al.add(Ty::F32, false);
                body_stmts.push(Statement::Assign(
                    Place::local(acc_new),
                    Rvalue::BinaryOp(
                        bop,
                        copy(Place::local(acc)),
                        copy(Place::local(in_local.expect("a row fixture emits"))),
                    ),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(acc),
                    Rvalue::Use(copy(Place::local(acc_new))),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(j_new),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(j)), cu(1)),
                ));
                body_stmts.push(Statement::Assign(
                    Place::local(j),
                    Rvalue::Use(copy(Place::local(j_new))),
                ));
                blocks.push(BasicBlock {
                    statements: body_stmts,
                    terminator: Terminator::Goto {
                        target: BlockId { index: bid(hdr) },
                    },
                });
            }
        }
    }

    // the output pass: pending (any trailing scalar steps) + j=0 -> hdr; hdr loops; body stores out[i].
    let pre = blocks.len();
    let hdr = pre + 1;
    let bodyb = pre + 2;
    let output_hdr_block = hdr;
    let mut pre_stmts = std::mem::take(&mut pending);
    pre_stmts.push(Statement::Assign(Place::local(j), Rvalue::Use(cu(0))));
    blocks.push(BasicBlock {
        statements: pre_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: bid(hdr) },
        },
    });
    // hdr: placeholder `next` target patched to the exit block after we know its id.
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(j)), cu(n_cols)),
        )],
        terminator: guard(cmp, 0, bid(bodyb)), // zero_target patched below
    });
    // body: i = row*N+j; v = row_value(output); out[i] = v; j += 1 -> hdr
    let ctx = RowCtx {
        k,
        kind: &ctx_kind,
        leaf_eff: &ctx_leaf_eff,
        leaf_base: &ctx_leaf_base,
        lanes: &lanes,
        out_strides: &out_strides,
        out_shape,
        scalar_reg: &scalar_reg,
        conversions,
    };
    let mut body_stmts: Vec<Statement> = Vec::new();
    emit_i(&mut body_stmts);
    let mut memo = std::collections::HashMap::new();
    let out_val = emit_row_value(
        &ctx,
        k.slot(k.output),
        i_local,
        &mut al,
        &mut body_stmts,
        &mut memo,
    );
    body_stmts.push(Statement::Assign(
        elem(out_local, i_local),
        Rvalue::Use(copy(Place::local(out_val.expect("a row fixture emits")))),
    ));
    body_stmts.push(Statement::Assign(
        Place::local(j_new),
        Rvalue::BinaryOp(BinOp::Add, copy(Place::local(j)), cu(1)),
    ));
    body_stmts.push(Statement::Assign(
        Place::local(j),
        Rvalue::Use(copy(Place::local(j_new))),
    ));
    blocks.push(BasicBlock {
        statements: body_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: bid(hdr) },
        },
    });

    // the exit block (after all body blocks) + the prologue (bb0 row=tid, bb1 num_rows guard).
    let exit_id = bid(blocks.len());
    // patch the output loop header's exit target.
    if let Terminator::SwitchInt { targets, .. } = &mut blocks[output_hdr_block].terminator {
        targets.branches[0].1 = BlockId { index: exit_id };
    }
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(row),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(row)), cu(num_rows)),
        )],
        terminator: guard(cmp, exit_id, bid(0)), // row >= num_rows -> exit, else first pass
    };
    let mut all = vec![bb0, bb1];
    all.append(&mut blocks);
    all.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    Ok(Body::new(name, (n + 1) as u32, al.locals, all))
}

/// R2-C3-012 (POOT-1251): an op or operand a synthesizer has no meaning for is a typed refusal from the
/// public generator, never a panic inside it. Mutation: in `FloatOp::new` admit `GeU`; the first case panics in
/// `emit_scalar_op` instead of returning the refusal.
#[test]
fn a_foreign_op_or_operand_is_a_typed_refusal_from_every_fused_generator() {
    fn foreign<T: std::fmt::Debug>(case: &str, result: Result<T, KernelGenError>) {
        assert!(
            matches!(result, Err(KernelGenError::ForeignToRegion { .. })),
            "{case}: {result:?}"
        );
    }
    let leaf = FusedInput::Leaf(LeafId::new(0));
    let region = |leaf_ty: LeafTy, op: FusedScalarOp, inputs: Vec<FusedInput>| FusedKernel {
        leaf_tys: vec![leaf_ty],
        steps: vec![ScalarStep { op, inputs }],
        output: FusedInput::Step(StepId::new(0)),
    };
    let shape: &[usize] = &[2, 4];
    let layout = [Layout::contiguous(shape)];
    let lane = FusedInput::LeafLane {
        leaf: LeafId::new(0),
        lane: LaneId::new(0),
    };

    let geu = region(LeafTy::F32, FusedScalarOp::GeU, vec![leaf, leaf]);
    foreign(
        "an I32 op over f32 leaves",
        fused_views(
            "k",
            shape,
            &[shape],
            &layout,
            &geu,
            None,
            RoundingConversions::NONE,
        ),
    );
    let packed = region(LeafTy::F32, FusedScalarOp::Unary(UnOp::Neg), vec![lane]);
    foreign(
        "a packed lane in a float region",
        fused_views(
            "k",
            shape,
            &[shape],
            &layout,
            &packed,
            None,
            RoundingConversions::NONE,
        ),
    );
    let float_over_i32 = region(LeafTy::I32, FusedScalarOp::Recip, vec![leaf]);
    foreign(
        "a float op over I32 leaves",
        fused_i32_views_grid("k", shape, &[shape], &layout, &float_over_i32, None),
    );
    let literal = region(
        LeafTy::I32,
        FusedScalarOp::Binary(BinOp::Add),
        vec![leaf, FusedInput::Lit(1.0)],
    );
    foreign(
        "an f32 literal in an I32 region",
        fused_i32_views_grid("k", shape, &[shape], &layout, &literal, None),
    );

    let row = |steps: Vec<RowOp>| RowKernel {
        n_leaves: 1,
        leaf_storage: vec![BufferStorage::f32()],
        n_cols: 4,
        steps,
        output: RowValue::Step(StepId::new(0)),
        side_outputs: Vec::new(),
    };
    let generate = |k: RowKernel| {
        fused_row_parallel_views(
            "k",
            shape,
            &[shape],
            &layout,
            &k,
            RowGrid {
                width: 64,
                x_groups: 1,
                schedule: RowSchedule::SCALAR,
            },
            RoundingConversions::NONE,
        )
    };
    foreign(
        "a reduction of a literal",
        generate(row(vec![RowOp::Reduce {
            op: RowReduce::Sum,
            input: FusedInput::Lit(1.0),
        }])),
    );
}
