//! Verifies that `fused_row_parallel_views`' 2-D row layout (`row = GroupY * x_groups + GroupX`) computes the
//! row softmax on the kernel-IR reference interpreter, without a GPU. Card 1006: a row count above the
//! target's X grid cap launches as a folded `[x_groups, y_groups]` grid.

use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::{BinOp, MathOp};
use poot_kernelgen as kg;
use poot_test_util::assert_close;

fn softmax_kernel(n_cols: usize) -> kg::RowKernel {
    kg::RowKernel {
        n_leaves: 1,
        leaf_storage: vec![poot_target::BufferStorage::f32()],
        n_cols,
        steps: vec![
            kg::RowOp::Reduce {
                op: kg::RowReduce::Max,
                input: kg::FusedInput::Leaf(kg::LeafId::new(0)),
            },
            kg::RowOp::Pointwise {
                op: kg::FusedScalarOp::Binary(BinOp::Sub),
                inputs: vec![
                    kg::FusedInput::Leaf(kg::LeafId::new(0)),
                    kg::FusedInput::Step(kg::StepId::new(0)),
                ],
            },
            kg::RowOp::Pointwise {
                op: kg::FusedScalarOp::Math(MathOp::Exp),
                inputs: vec![kg::FusedInput::Step(kg::StepId::new(1))],
            },
            kg::RowOp::Reduce {
                op: kg::RowReduce::Sum,
                input: kg::FusedInput::Step(kg::StepId::new(2)),
            },
            kg::RowOp::Pointwise {
                op: kg::FusedScalarOp::Binary(BinOp::Div),
                inputs: vec![
                    kg::FusedInput::Step(kg::StepId::new(2)),
                    kg::FusedInput::Step(kg::StepId::new(3)),
                ],
            },
        ],
        output: kg::RowValue::Step(kg::StepId::new(4)),
        side_outputs: Vec::new(),
    }
}

fn gen_row(
    row_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[kg::Layout],
    kernel: &kg::RowKernel,
    width: usize,
    x_groups: usize,
) -> poot_kernel_ir::Body {
    let numel: usize = row_shape.iter().product();
    let leaves = leaf_shapes
        .iter()
        .zip(leaf_layouts)
        .map(|(s, l)| kg::ViewOperand {
            shape: s.to_vec(),
            layout: l.clone(),
        })
        .collect();
    let mut caps = poot_target::DeviceCaps::ptx_default();
    caps.rounding_conversions = poot_target::RoundingConversions::NONE;
    caps.max_grid[0] = x_groups as u32;
    let limits = kg::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    kg::generate(
        &kg::KernelRequest::Row(kg::RowSpec::Fused {
            row_shape: row_shape.to_vec(),
            numel,
            leaves,
            kernel: kernel.clone(),
            width,
            schedule: kg::RowSchedule::SCALAR,
        }),
        &caps,
        &limits,
    )
    .expect("fused_row_parallel precondition")
    .body
}

#[test]
fn fused_row_parallel_folded_grid_covers_every_row() {
    // 7 rows over a 3-wide X grid fold to [3, 3, 1] (9 workgroups, two of them padding): every row is
    // computed exactly once, the padding workgroups write nothing.
    let (num_rows, n_cols, width, x_groups, y_groups) = (7usize, 10usize, 4usize, 3usize, 3u32);
    let body = gen_row(
        &[num_rows, n_cols],
        &[&[num_rows, n_cols][..]],
        &[kg::Layout::contiguous(&[num_rows, n_cols])],
        &softmax_kernel(n_cols),
        width,
        x_groups,
    );
    let scores: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.7).cos() * 3.0)
        .collect();
    let mut buffers = [
        Buffer::from_f32s(&scores),
        Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
    ];
    run(&body, [x_groups as u32, y_groups, 1], &mut buffers).expect("interpret");
    let got = buffers[1].to_f32s().unwrap();
    let want: Vec<f32> = scores
        .chunks(n_cols)
        .flat_map(|row| {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(move |x| x / sum)
        })
        .collect();
    assert_close(&got, &want, 1e-5);
}

/// One-pass RMSNorm whose scale (leaf 1) is a BF16 weight in the packed lane, widened in registers by a `Widen`
/// step: `out = x / sqrt(mean(x^2) + eps) * widen(w)`.
fn rmsnorm_with_packed_scale(n_cols: usize, eps: f32) -> kg::RowKernel {
    use kg::{FusedInput as In, FusedScalarOp as Op, RowOp};
    let leaves = 2;
    kg::RowKernel {
        n_leaves: leaves,
        leaf_storage: vec![
            poot_target::BufferStorage::f32(),
            poot_target::BufferStorage::bf16_packed(),
        ],
        n_cols,
        steps: vec![
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Leaf(kg::LeafId::new(0)), In::Leaf(kg::LeafId::new(0))],
            },
            RowOp::Reduce {
                op: kg::RowReduce::Sum,
                input: In::Step(kg::StepId::new(0)),
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Step(kg::StepId::new(1)), In::Lit(1.0 / n_cols as f32)],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Add),
                inputs: vec![In::Step(kg::StepId::new(2)), In::Lit(eps)],
            },
            RowOp::Pointwise {
                op: Op::Math(MathOp::Sqrt),
                inputs: vec![In::Step(kg::StepId::new(3))],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Div),
                inputs: vec![In::Leaf(kg::LeafId::new(0)), In::Step(kg::StepId::new(4))],
            },
            RowOp::Pointwise {
                op: Op::Widen,
                inputs: vec![In::Leaf(kg::LeafId::new(1))],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Step(kg::StepId::new(5)), In::Step(kg::StepId::new(6))],
            },
        ],
        output: kg::RowValue::Step(kg::StepId::new(7)),
        side_outputs: Vec::new(),
    }
}

#[test]
fn fused_row_reads_a_packed_bf16_leaf_as_its_widened_values() {
    // An odd row width leaves the scale's last packed word with one element and a zero pad.
    let (num_rows, n_cols, width, eps) = (3usize, 7usize, 4usize, 1e-6f32);
    let x: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.37).sin() * 2.0 + 0.5)
        .collect();
    // BF16 values exactly: the top half of an f32 whose low half is zero.
    let scale_bits: Vec<u16> = (0..n_cols)
        .map(|j| ((0.5 + j as f32 * 0.3125).to_bits() >> 16) as u16)
        .collect();
    let scale: Vec<f32> = scale_bits
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let words: Vec<u32> = scale_bits
        .chunks(2)
        .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
        .collect();
    let body = gen_row(
        &[num_rows, n_cols],
        &[&[num_rows, n_cols][..], &[n_cols][..]],
        &[
            kg::Layout::contiguous(&[num_rows, n_cols]),
            kg::Layout::contiguous(&[n_cols]),
        ],
        &rmsnorm_with_packed_scale(n_cols, eps),
        width,
        num_rows,
    );
    let mut buffers = [
        Buffer::from_f32s(&x),
        Buffer::from_u32s(&words),
        Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
    ];
    run(&body, [num_rows as u32, 1, 1], &mut buffers).expect("interpret");
    let got = buffers[2].to_f32s().unwrap();
    let want: Vec<f32> = x
        .chunks(n_cols)
        .flat_map(|row| {
            let mean = row.iter().map(|v| v * v).sum::<f32>() / n_cols as f32;
            let inv = (mean + eps).sqrt();
            row.iter()
                .zip(&scale)
                .map(move |(v, w)| v / inv * w)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_close(&got, &want, 1e-5);
}

/// POOT-1456: a row kernel writing three values, a per-row scalar and a row as side outputs and a row as its
/// output: `h = x / sqrt(mean(x^2) + eps)`, `s = max(rowmax(|h|) / 0.5, 1)`, `out = h / s`. The params are the leaf,
/// then the side outputs in order, then the output; lane 0 writes the scale once per row, at the row's index.
fn norm_with_row_scale(n_cols: usize, eps: f32) -> kg::RowKernel {
    use kg::{FusedInput as In, FusedScalarOp as Op, RowOp};
    let step = |s: usize| In::Step(kg::StepId::new(s));
    let point = |op, inputs| RowOp::Pointwise { op, inputs };
    let x = In::Leaf(kg::LeafId::new(0));
    kg::RowKernel {
        n_leaves: 1,
        leaf_storage: vec![poot_target::BufferStorage::f32()],
        n_cols,
        steps: vec![
            point(Op::Binary(BinOp::Mul), vec![x, x]),
            RowOp::Reduce {
                op: kg::RowReduce::Sum,
                input: step(0),
            },
            point(
                Op::Binary(BinOp::Mul),
                vec![step(1), In::Lit(1.0 / n_cols as f32)],
            ),
            point(Op::Binary(BinOp::Add), vec![step(2), In::Lit(eps)]),
            point(Op::Math(MathOp::Sqrt), vec![step(3)]),
            // 5: h
            point(Op::Binary(BinOp::Div), vec![x, step(4)]),
            point(Op::Binary(BinOp::Mul), vec![step(5), In::Lit(-1.0)]),
            point(Op::Binary(BinOp::Max), vec![step(5), step(6)]),
            RowOp::Reduce {
                op: kg::RowReduce::Max,
                input: step(7),
            },
            point(Op::Binary(BinOp::Div), vec![step(8), In::Lit(0.5)]),
            // 10: s
            point(Op::Binary(BinOp::Max), vec![step(9), In::Lit(1.0)]),
            // 11: h / s
            point(Op::Binary(BinOp::Div), vec![step(5), step(10)]),
        ],
        output: kg::RowValue::Step(kg::StepId::new(11)),
        side_outputs: vec![
            kg::RowValue::Step(kg::StepId::new(10)),
            kg::RowValue::Step(kg::StepId::new(5)),
        ],
    }
}

/// POOT-1456 SC-6: the multi-output row kernel writes each value where the region's chain computes it, at one and
/// at four lanes per row: the scale once per row, the normed row and the scaled row per element; nothing else of
/// any buffer is written (each starts NaN). Mutation: in `fused_row_parallel_views` store a per-row scalar at
/// `i_local` instead of `row`; the interpreter refuses the store, whose index is not yet defined on that path.
#[test]
fn a_row_kernel_writes_a_per_row_scale_and_two_rows_in_one_pass() {
    let (num_rows, n_cols, eps) = (5usize, 9usize, 1e-6f32);
    let x: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.61).sin() * 3.0 + if i % 7 == 0 { 2.5 } else { 0.0 })
        .collect();
    let (mut h, mut s, mut out) = (Vec::new(), Vec::new(), Vec::new());
    for row in x.chunks(n_cols) {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / n_cols as f32;
        let den = (mean + eps).sqrt();
        let normed: Vec<f32> = row.iter().map(|v| v / den).collect();
        let scale = (normed.iter().fold(f32::NEG_INFINITY, |m, v| m.max(v.abs())) / 0.5).max(1.0);
        out.extend(normed.iter().map(|v| v / scale));
        h.extend(normed);
        s.push(scale);
    }
    assert!(
        s.iter().any(|&scale| scale > 1.0),
        "the fixture scales a row"
    );
    for width in [1usize, 4] {
        let body = gen_row(
            &[num_rows, n_cols],
            &[&[num_rows, n_cols][..]],
            &[kg::Layout::contiguous(&[num_rows, n_cols])],
            &norm_with_row_scale(n_cols, eps),
            width,
            num_rows,
        );
        let mut buffers = [
            Buffer::from_f32s(&x),
            Buffer::from_f32s(&vec![f32::NAN; num_rows]),
            Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
            Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
        ];
        run(&body, [num_rows as u32, 1, 1], &mut buffers).expect("interpret");
        assert_close(&buffers[1].to_f32s().unwrap(), &s, 1e-5);
        assert_close(&buffers[2].to_f32s().unwrap(), &h, 1e-5);
        assert_close(&buffers[3].to_f32s().unwrap(), &out, 1e-5);
    }
}

/// POOT-1456: a row kernel whose only output is a per-row scalar walks the full row and writes one value per row
/// (`rowmax(|x|) / 127`, the KV-quant scale). Mutation: skip the lane-0 stores in `fused_row_parallel_views` (`if
/// false && !scalar_writes.is_empty()`); every scale stays NaN.
#[test]
fn a_row_kernel_whose_result_is_a_per_row_scalar_reduces_the_full_row() {
    use kg::{FusedInput as In, FusedScalarOp as Op, RowOp};
    let (num_rows, n_cols) = (6usize, 13usize);
    let x: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| (i as f32 * 0.37).cos() * (1.0 + i as f32 * 0.05))
        .collect();
    let kernel = kg::RowKernel {
        n_leaves: 1,
        leaf_storage: vec![poot_target::BufferStorage::f32()],
        n_cols,
        steps: vec![
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Leaf(kg::LeafId::new(0)), In::Lit(-1.0)],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Max),
                inputs: vec![In::Leaf(kg::LeafId::new(0)), In::Step(kg::StepId::new(0))],
            },
            RowOp::Reduce {
                op: kg::RowReduce::Max,
                input: In::Step(kg::StepId::new(1)),
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Step(kg::StepId::new(2)), In::Lit(1.0 / 127.0)],
            },
        ],
        output: kg::RowValue::Step(kg::StepId::new(3)),
        side_outputs: Vec::new(),
    };
    let want: Vec<f32> = x
        .chunks(n_cols)
        .map(|row| row.iter().fold(f32::NEG_INFINITY, |m, v| m.max(v.abs())) * (1.0 / 127.0))
        .collect();
    for width in [1usize, 8] {
        let body = gen_row(
            &[num_rows, n_cols],
            &[&[num_rows, n_cols][..]],
            &[kg::Layout::contiguous(&[num_rows, n_cols])],
            &kernel,
            width,
            num_rows,
        );
        let mut buffers = [
            Buffer::from_f32s(&x),
            Buffer::from_f32s(&vec![f32::NAN; num_rows]),
        ];
        run(&body, [num_rows as u32, 1, 1], &mut buffers).expect("interpret");
        assert_eq!(buffers[1].to_f32s().unwrap(), want, "width {width}");
    }
}

fn gen_row_scheduled(
    row_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[kg::Layout],
    kernel: &kg::RowKernel,
    width: usize,
    schedule: kg::RowSchedule,
) -> poot_kernel_ir::Body {
    let numel: usize = row_shape.iter().product();
    let leaves = leaf_shapes
        .iter()
        .zip(leaf_layouts)
        .map(|(s, l)| kg::ViewOperand {
            shape: s.to_vec(),
            layout: l.clone(),
        })
        .collect();
    let mut caps = poot_target::DeviceCaps::ptx_default();
    caps.rounding_conversions = poot_target::RoundingConversions::NONE;
    let limits = kg::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    let body = kg::generate(
        &kg::KernelRequest::Row(kg::RowSpec::Fused {
            row_shape: row_shape.to_vec(),
            numel,
            leaves,
            kernel: kernel.clone(),
            width,
            schedule,
        }),
        &caps,
        &limits,
    )
    .expect("scheduled fused_row precondition")
    .body;
    body.verify().expect("generated body verifies");
    body
}

fn rmsnorm_row_kernel(n_cols: usize, eps: f32) -> kg::RowKernel {
    use kg::{FusedInput as In, FusedScalarOp as Op, LeafId, RowOp, RowReduce, RowValue, StepId};
    kg::RowKernel {
        n_leaves: 2,
        leaf_storage: vec![poot_target::BufferStorage::f32(); 2],
        n_cols,
        steps: vec![
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Leaf(LeafId::new(0)), In::Leaf(LeafId::new(0))],
            },
            RowOp::Reduce {
                op: RowReduce::Sum,
                input: In::Step(StepId::new(0)),
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Step(StepId::new(1)), In::Lit(1.0 / n_cols as f32)],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Add),
                inputs: vec![In::Step(StepId::new(2)), In::Lit(eps)],
            },
            RowOp::Pointwise {
                op: Op::Math(MathOp::Sqrt),
                inputs: vec![In::Step(StepId::new(3))],
            },
            RowOp::Pointwise {
                op: Op::Recip,
                inputs: vec![In::Step(StepId::new(4))],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Leaf(LeafId::new(0)), In::Step(StepId::new(5))],
            },
            RowOp::Pointwise {
                op: Op::Binary(BinOp::Mul),
                inputs: vec![In::Step(StepId::new(6)), In::Leaf(LeafId::new(1))],
            },
        ],
        output: RowValue::Step(StepId::new(7)),
        side_outputs: Vec::new(),
    }
}

fn eval_rmsnorm_reference(shape: &[usize], x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    use poot_graph_ir::{Builder, TensorType};
    use poot_tensor::HostTensor;

    let n_cols = *shape.last().expect("non-empty shape");
    let b = Builder::for_tests();
    let gx = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
    let gw = b.constant("w", TensorType::f32(vec![n_cols])).unwrap();
    let out = poot_graph_ir::ops::rmsnorm(&b, gx, gw, eps).unwrap();
    let graph = b.finish(out).unwrap();
    let mut inputs = std::collections::HashMap::new();
    inputs.insert(
        gx.id(),
        poot_eval::Value::Host(HostTensor::f32(shape.to_vec(), x.to_vec())),
    );
    inputs.insert(
        gw.id(),
        poot_eval::Value::Host(HostTensor::f32(vec![n_cols], w.to_vec())),
    );
    let result =
        poot_eval::eval(&graph, &inputs, poot_eval::EvalOptions::default()).expect("poot-eval");
    let poot_eval::Value::Host(tensor) = result.output else {
        panic!("expected host f32 output");
    };
    tensor.as_f32().unwrap().to_vec()
}

/// POOT-1753 SC-002 (model-free): Single-pass register-cached RMSNorm reads leaf 0 once per
/// element in the loop (not twice) and matches `poot-eval` within Tier-2 tolerance across
/// `n_cols in {64, 128, 255, 2048, 5120, 8192}`, covering both Vec4 (with non-multiple-of-4 tails)
/// and scalar schedules, plus strided views and multi-reduction Softmax.
/// Mutation: drop the tail guard or register-cache index -> parity or read-count turns red.
#[test]
fn register_cached_rmsnorm_reads_leaf_zero_once_and_matches_eval() {
    let eps = 1e-6f32;
    let cols_sweep = [64usize, 128, 255, 2048, 5120, 8192];

    for &n_cols in &cols_sweep {
        let x: Vec<f32> = (0..n_cols)
            .map(|i| ((i as f32 * 0.37).sin() * 2.5) + 0.15)
            .collect();
        let wt: Vec<f32> = (0..n_cols)
            .map(|i| 0.5 + (i as f32 * 0.13).cos() * 0.4)
            .collect();
        let want = eval_rmsnorm_reference(&[1, 1, n_cols], &x, &wt, eps);
        let kernel = rmsnorm_row_kernel(n_cols, eps);

        for vec_width in [1usize, kg::RowSchedule::VEC4_WIDTH] {
            let work_items = n_cols.div_ceil(vec_width).clamp(32, 1024);
            let width = 1usize << (usize::BITS - 1 - work_items.leading_zeros());
            let schedule = kg::RowSchedule {
                subgroup_reduce: true,
                vec_width,
                cache_max_iters: kg::RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                multi_row: false,
            };
            let body = gen_row_scheduled(
                &[1, 1, n_cols],
                &[&[1, 1, n_cols][..], &[n_cols][..]],
                &[
                    kg::Layout::contiguous(&[1, 1, n_cols]),
                    kg::Layout::contiguous(&[n_cols]),
                ],
                &kernel,
                width,
                schedule,
            );
            let mut buffers = [
                Buffer::from_f32s(&x),
                Buffer::from_f32s(&wt),
                Buffer::from_f32s(&vec![f32::NAN; n_cols]),
            ];
            run(&body, [1, 1, 1], &mut buffers).expect("interpret rmsnorm");
            assert_eq!(
                buffers[0].read_counts(),
                vec![1u32; n_cols],
                "n_cols={n_cols} vec_width={vec_width} width={width}: leaf 0 must be read once per element"
            );
            assert_eq!(
                buffers[1].read_counts(),
                vec![1u32; n_cols],
                "n_cols={n_cols} vec_width={vec_width} width={width}: weight leaf must be read once per element"
            );
            assert_close(&buffers[2].to_f32s().unwrap(), &want, 1e-4);
        }
    }

    // Multi-row non-multiple-of-4 (`[3, 255]`) and strided views: aligned slice, unaligned slice,
    // padded-row slice, transposed outer dims, and transposed column axis.
    let strided_cases: &[(&str, &[usize], kg::Layout, usize)] = &[
        (
            "multirow_tail_contiguous",
            &[3, 255],
            kg::Layout::contiguous(&[3, 255]),
            3 * 255,
        ),
        (
            "aligned_slice_tail",
            &[2, 255],
            kg::Layout {
                strides: vec![260, 1],
                offset: 4,
            },
            2 * 260 + 4,
        ),
        (
            "unaligned_slice_tail",
            &[2, 255],
            kg::Layout {
                strides: vec![260, 1],
                offset: 1,
            },
            2 * 260 + 1,
        ),
        (
            "padded_row_tail",
            &[2, 255],
            kg::Layout {
                strides: vec![256, 1],
                offset: 0,
            },
            2 * 256,
        ),
        (
            "transposed_outer",
            &[2, 3, 64],
            kg::Layout {
                strides: vec![64, 128, 1],
                offset: 0,
            },
            6 * 64,
        ),
        (
            "transposed_cols",
            &[2, 64],
            kg::Layout {
                strides: vec![1, 2],
                offset: 0,
            },
            2 * 64,
        ),
    ];

    for &(label, shape, ref layout, backing_len) in strided_cases {
        let n_cols = *shape.last().unwrap();
        let num_rows: usize = shape.iter().product::<usize>() / n_cols;
        let backing: Vec<f32> = (0..backing_len)
            .map(|i| (i as f32 * 0.29).sin() * 2.0 + 0.3)
            .collect();
        let wt: Vec<f32> = (0..n_cols)
            .map(|j| 0.7 + (j as f32 * 0.07).cos() * 0.3)
            .collect();

        // Materialize the logical view for the poot-eval oracle.
        let mut logical = Vec::with_capacity(num_rows * n_cols);
        let mut strides_logical = vec![1usize; shape.len()];
        for d in (0..shape.len() - 1).rev() {
            strides_logical[d] = strides_logical[d + 1] * shape[d + 1];
        }
        for flat in 0..num_rows * n_cols {
            let mut rem = flat;
            let mut off = layout.offset;
            for d in 0..shape.len() {
                let c = rem / strides_logical[d];
                rem %= strides_logical[d];
                off += c * layout.strides[d];
            }
            logical.push(backing[off]);
        }
        let want = eval_rmsnorm_reference(shape, &logical, &wt, eps);
        let kernel = rmsnorm_row_kernel(n_cols, eps);

        for vec_width in [1usize, kg::RowSchedule::VEC4_WIDTH] {
            let width = if n_cols >= 128 { 64 } else { 32 };
            let schedule = kg::RowSchedule {
                subgroup_reduce: true,
                vec_width,
                cache_max_iters: kg::RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                multi_row: false,
            };
            let body = gen_row_scheduled(
                shape,
                &[shape, &[n_cols][..]],
                &[layout.clone(), kg::Layout::contiguous(&[n_cols])],
                &kernel,
                width,
                schedule,
            );
            let mut buffers = [
                Buffer::from_f32s(&backing),
                Buffer::from_f32s(&wt),
                Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
            ];
            run(&body, [num_rows as u32, 1, 1], &mut buffers)
                .unwrap_or_else(|e| panic!("{label} vec_width={vec_width}: {e}"));
            assert_close(&buffers[2].to_f32s().unwrap(), &want, 1e-4);
        }
    }

    // Two-reduction Softmax reads leaf 0 once instead of 3 times when register-cached.
    for &n_cols in &[64usize, 255, 2048] {
        let scores: Vec<f32> = (0..n_cols).map(|i| (i as f32 * 0.43).cos() * 2.5).collect();
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = scores.iter().map(|v| (v - m).exp()).collect();
        let sum: f32 = e.iter().sum();
        let want: Vec<f32> = e.into_iter().map(|v| v / sum).collect();

        let width = if n_cols >= 2048 {
            512
        } else if n_cols >= 255 {
            64
        } else {
            32
        };
        let body = gen_row_scheduled(
            &[1, 1, n_cols],
            &[&[1, 1, n_cols][..]],
            &[kg::Layout::contiguous(&[1, 1, n_cols])],
            &softmax_kernel(n_cols),
            width,
            kg::RowSchedule {
                subgroup_reduce: true,
                vec_width: kg::RowSchedule::VEC4_WIDTH,
                cache_max_iters: kg::RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                multi_row: false,
            },
        );
        let mut buffers = [
            Buffer::from_f32s(&scores),
            Buffer::from_f32s(&vec![f32::NAN; n_cols]),
        ];
        run(&body, [1, 1, 1], &mut buffers).expect("interpret softmax");
        assert_eq!(
            buffers[0].read_counts(),
            vec![1u32; n_cols],
            "softmax n_cols={n_cols}: leaf 0 must be read once across 2 reduces + output"
        );
        assert_close(&buffers[1].to_f32s().unwrap(), &want, 1e-4);
    }
}

/// Fast-path FusedRow bodies (subgroup reduce, Vec4 + tail, register cache) lower cleanly across
/// NVPTX, AMDGPU, and SpirvVulkan codegen targets.
#[test]
fn fast_fused_row_bodies_compile_on_all_gpu_codegen_targets() {
    use poot_codegen::{CodegenTarget, compile_kernel};
    use poot_target::{AmdArch, Backend};

    let dir = std::env::temp_dir().join("poot-kernelgen-fast-fused-row");
    std::fs::create_dir_all(&dir).unwrap();

    for &(n_cols, width, vec_width) in &[
        (64usize, 32usize, 4usize),
        (255, 64, 4),
        (5120, 1024, 4),
        (5120, 1024, 1),
    ] {
        let body = gen_row_scheduled(
            &[1, 1, n_cols],
            &[&[1, 1, n_cols][..], &[n_cols][..]],
            &[
                kg::Layout::contiguous(&[1, 1, n_cols]),
                kg::Layout::contiguous(&[n_cols]),
            ],
            &rmsnorm_row_kernel(n_cols, 1e-6),
            width,
            kg::RowSchedule {
                subgroup_reduce: true,
                vec_width,
                cache_max_iters: kg::RowSchedule::DEFAULT_CACHE_MAX_ITERS,
                multi_row: false,
            },
        );
        for (tag, backend, target) in [
            ("ptx", Backend::Nvptx, CodegenTarget::Nvptx),
            (
                "rocm",
                Backend::AmdGcn(AmdArch::gfx1151()),
                CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            ),
            ("spv", Backend::SpirvVulkan, CodegenTarget::SpirvVulkan),
        ] {
            let name = format!("fast_row_{tag}_{n_cols}_w{width}_v{vec_width}");
            let out = poot_codegen::artifact_path(&dir, &name, target);
            compile_kernel(&body, backend, &out)
                .unwrap_or_else(|e| panic!("{name}: codegen failed: {e}"));
        }
    }
}

/// POOT-1755: strided `RowSpec::ReduceLast` and multi-row-per-WG `RowSpec::Fused` bodies execute
/// bit-accurately on the MIR interpreter (including non-multiple-of-64 rows, 2-D grid folding,
/// and 3-D transposed views) and compile cleanly on NVPTX, AMDGCN, and SpirvVulkan.
#[test]
fn multi_row_and_strided_reduce_last_compile_and_match_reference() {
    use poot_codegen::{CodegenTarget, compile_kernel};
    use poot_target::{AmdArch, Backend};

    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    let limits = kg::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 16).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 12).unwrap(),
    };

    // 1. Strided 3-D ReduceLast: `[3, 256, 8]` reading a transposed `[3, 8, 256]` buffer
    //    (strides `[2048, 1, 256]`, offset 0) for both Sum and Max.
    let (t, k, width) = (3usize, 8usize, 256usize);
    let backing: Vec<f32> = (0..t * k * width)
        .map(|i| ((i * 29 + 7) % 199) as f32 * 0.0625 - 6.0)
        .collect();
    for (op, init) in [(BinOp::Add, 0.0f32), (BinOp::Max, f32::NEG_INFINITY)] {
        let req = kg::KernelRequest::Row(kg::RowSpec::ReduceLast {
            dt: poot_kernel_ir::Ty::F32,
            op,
            input: kg::ViewOperand {
                shape: vec![t, width, k],
                layout: kg::Layout {
                    strides: vec![k * width, 1, width],
                    offset: 0,
                },
            },
            cols: k,
            init_bits: init.to_bits(),
            numel: t * width,
            workgroup: kg::Workgroup::Narrow,
        });
        let generated = kg::generate(&req, &caps, &limits).expect("generate strided reduce_last");
        generated.body.verify().expect("strided reduce_last valid");
        let wg = generated.body.workgroup_size;
        let groups = [generated.launch.grid[0].div_ceil(wg[0]), 1, 1];
        let mut buffers = [
            Buffer::from_f32s(&backing),
            Buffer::from_f32s(&vec![f32::NAN; t * width]),
        ];
        run(&generated.body, groups, &mut buffers).expect("interpret strided reduce_last");
        let got = buffers[1].to_f32s().unwrap();
        for tok in 0..t {
            for col in 0..width {
                let mut acc = init;
                for slot in 0..k {
                    let v = backing[tok * k * width + slot * width + col];
                    acc = if op == BinOp::Add {
                        acc + v
                    } else {
                        acc.max(v)
                    };
                }
                assert_eq!(
                    got[tok * width + col].to_bits(),
                    acc.to_bits(),
                    "op={op:?} tok={tok} col={col}"
                );
            }
        }
    }

    // 2. Multi-row FusedRow with non-multiple-of-64 rows (`100` rows x `8` cols) and 2-D grid
    //    folding (`max_grid[0] = 1`, forcing `y = 2` workgroups of 64 lanes) for softmax (row write).
    let (num_rows, n_cols) = (100usize, 8usize);
    let scores: Vec<f32> = (0..num_rows * n_cols)
        .map(|i| ((i * 19 + 5) % 97) as f32 * 0.05 - 2.0)
        .collect();
    let mut folded_caps = caps;
    folded_caps.max_grid = [1, 65_535, 65_535];
    let multi_req = kg::KernelRequest::Row(kg::RowSpec::Fused {
        row_shape: vec![num_rows, n_cols],
        numel: num_rows * n_cols,
        leaves: vec![kg::ViewOperand {
            shape: vec![num_rows, n_cols],
            layout: kg::Layout::contiguous(&[num_rows, n_cols]),
        }],
        kernel: softmax_kernel(n_cols),
        width: kg::RowSchedule::MULTI_ROW_WG_SIZE,
        schedule: kg::RowSchedule {
            subgroup_reduce: false,
            vec_width: 1,
            cache_max_iters: 0,
            multi_row: true,
        },
    });
    let gen_multi = kg::generate(&multi_req, &folded_caps, &limits).expect("generate multi_row");
    gen_multi.body.verify().expect("multi_row body valid");
    assert_eq!(gen_multi.body.workgroup_size, [64, 1, 1]);
    assert_eq!(gen_multi.launch.grid, [64, 2, 1]);
    assert_eq!(kg::BodyUse::measure(&gen_multi.body).unwrap().lds_bytes, 0);
    let mut buffers = [
        Buffer::from_f32s(&scores),
        Buffer::from_f32s(&vec![f32::NAN; num_rows * n_cols]),
    ];
    run(&gen_multi.body, [1, 2, 1], &mut buffers).expect("interpret multi_row softmax");
    let got = buffers[1].to_f32s().unwrap();
    let mut want = Vec::with_capacity(num_rows * n_cols);
    for r in 0..num_rows {
        let row = &scores[r * n_cols..(r + 1) * n_cols];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f32 = e.iter().sum();
        want.extend(e.into_iter().map(|v| v / s));
    }
    assert_close(&got, &want, 1e-5);

    // 3. Codegen smoke on NVPTX, AMDGCN (gfx1151), and SpirvVulkan for multi-row FusedRow.
    let dir = std::env::temp_dir().join("poot-kernelgen-multi-row");
    std::fs::create_dir_all(&dir).unwrap();
    for (tag, backend, target) in [
        ("ptx", Backend::Nvptx, CodegenTarget::Nvptx),
        (
            "rocm",
            Backend::AmdGcn(AmdArch::gfx1151()),
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
        ),
        ("spv", Backend::SpirvVulkan, CodegenTarget::SpirvVulkan),
    ] {
        let out = poot_codegen::artifact_path(&dir, &format!("multi_row_{tag}"), target);
        compile_kernel(&gen_multi.body, backend, &out)
            .unwrap_or_else(|e| panic!("multi_row {tag} codegen failed: {e}"));
    }
}
