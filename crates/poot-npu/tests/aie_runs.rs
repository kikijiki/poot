//! POOT-1730: AIE tensors larger than tile memory (64512 bytes) — elementwise (unary, binary, literal,
//! broadcast including operands larger than a tile), cast, row reduction, fused RMSNorm, and gather — cut
//! into runs and tiles on the XDNA2 NPU at Qwen2.5-0.5B model shapes.
//!
//! Each row drives the production route: `poot_graph_plan::compile` plans the equation and its run tiling,
//! the real Peano and IRON driver link it (with streamed written ports and hardware outer repeats where
//! needed), the engine loads it and XRT runs it, and every element is compared with the F32 CPU oracle under
//! the numerical contract read back from the compiled program. Each row also verifies that the equation was
//! actually scheduled as a multi-run/multi-tile cut (`AieSchedule::Run`) and ran in one hardware invocation.
//! A box without the NPU or the toolchain fails these rows when `POOT_REQUIRE_NPU=1`; it never passes them
//! silently.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test aie_runs --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::op::OpKind;
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, IndexRange, RedOp, Scalar, Slot, TensorType,
};
use poot_graph_plan::{
    AieSchedule, CompileLimits, CompileOptions, KernelChoice, Program, Target, compile,
};
use poot_kernelgen::{AieRunTiling, ErrorBound, NumericalContract};
use poot_npu::test_support::worst_against;
use poot_tensor::{DType, HostTensor};

use common::{Stream, constant, constant_bf16_words, npu, slot_key, store};

fn compile_aie(fixture: &Fixture, target: &Target) -> Program {
    compile(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap_or_else(|e| panic!("{}: failed to compile for AIE: {e}", fixture.name))
}

fn planned_run(
    program: &Program,
    name: &str,
    select: impl Fn(&OpKind) -> bool,
) -> (NumericalContract, AieRunTiling) {
    let matching: Vec<_> = program
        .graph()
        .eqns()
        .iter()
        .filter(|eqn| select(&eqn.op))
        .collect();
    let [eqn] = matching.as_slice() else {
        panic!("{name}: expected one equation, found {}", matching.len());
    };
    match program.kernel_choice(eqn) {
        KernelChoice::Serialized {
            contract,
            schedule: AieSchedule::Run(tiling),
            ..
        } => (*contract, (**tiling).clone()),
        other => panic!("{name}: expected AieSchedule::Run, got {other:?}"),
    }
}

fn broadcast(values: &[f32], shape: &[usize], out: &[usize]) -> Vec<f32> {
    let lead = out.len() - shape.len();
    (0..out.iter().product::<usize>())
        .map(|index| {
            let mut rest = index;
            let mut at = 0;
            let mut stride = 1;
            for axis in (0..out.len()).rev() {
                let coordinate = rest % out[axis];
                rest /= out[axis];
                if axis >= lead && shape[axis - lead] != 1 {
                    at += coordinate * stride;
                    stride *= shape[axis - lead];
                }
            }
            values[at]
        })
        .collect()
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let dim = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |i| shape[i])
    };
    (0..rank)
        .map(|axis| dim(a, axis).max(dim(b, axis)))
        .collect()
}

fn run_and_check(
    fixture: &Fixture,
    select: impl Fn(&OpKind) -> bool,
    operands: &[&[f32]],
    terms: &[f32],
    expected_tiles: Option<usize>,
) {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let program = compile_aie(fixture, &target);
    let (contract, tiling) = planned_run(&program, fixture.name, select);
    assert_eq!(
        program.regions().len(),
        1,
        "{}: one region artifact",
        fixture.name
    );
    if let Some(tiles) = expected_tiles {
        assert_eq!(
            tiling.tiles(),
            tiles,
            "{}: expected {tiles} compute tiles, got {tiling:?}",
            fixture.name
        );
    }
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
    assert_eq!(
        npu.engine.device().kernel_runs(),
        fixture.steps.len() as u64,
        "{}: one invocation per step",
        fixture.name
    );
    let want = oracle(&fixture.steps[0]);
    assert_eq!(outputs[0].shape(), want.shape(), "{}: shape", fixture.name);
    let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
    let (worst, at) = worst_against(&contract, operands, terms, &got, &want);
    eprintln!(
        "{}: {} ({} tiles x {} steps) worst error/allowed {worst:.4}",
        fixture.name,
        contract.id,
        tiling.tiles(),
        tiling.steps()
    );
    assert!(
        worst <= 1.0,
        "{} ({}): element {at} of {}: NPU={}, oracle={}, bound={:?}",
        fixture.name,
        contract.id,
        got.len(),
        got[at],
        want[at],
        contract.bound
    );
}

/// Unary ops, binary-with-literal ops, and same-shape binary ops at Qwen2.5-0.5B shapes (including
/// `[1, 64, 4864]` = 311,296 elements and self-operand `x + x` over `[1, 64, 896]`), streamed in runs
/// through a streamed written port on XDNA2, matching the F32 CPU oracle under their numerical contracts.
///
/// Mutation: in `poot-aie-link.py` `core_body`, run `step(funcs[0])` once instead of `for _ in range_(steps)`;
/// the run hangs waiting on the undrained stream or returns zeros after the first chunk.
#[test]
fn model_shape_unary_and_same_shape_binaries_run_in_runs_on_the_npu() {
    let mut s = Stream(0x9E37_79B9_7F4A_7C15);

    let unary_cases: [(&str, ElementwiseUnOp, &[usize], f32, f32); 5] = [
        (
            "exp [1,14,64,256]",
            ElementwiseUnOp::Exp,
            &[1, 14, 64, 256],
            -10.0,
            10.0,
        ),
        (
            "exp [1,64,4864]",
            ElementwiseUnOp::Exp,
            &[1, 64, 4864],
            -10.0,
            10.0,
        ),
        (
            "neg [1,2,64,32]",
            ElementwiseUnOp::Neg,
            &[1, 2, 64, 32],
            -1e3,
            1e3,
        ),
        (
            "neg [1,14,64,32]",
            ElementwiseUnOp::Neg,
            &[1, 14, 64, 32],
            -1e3,
            1e3,
        ),
        (
            "neg [1,64,4864]",
            ElementwiseUnOp::Neg,
            &[1, 64, 4864],
            -1e3,
            1e3,
        ),
    ];
    for (name, op, shape, lo, hi) in unary_cases {
        let n: usize = shape.iter().product();
        let data = s.linear(n, lo, hi);
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
        let out = b.unary(op, x).unwrap();
        let vals = data.clone();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", shape, move |i| vals[i])]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Unary(_)),
            &[&data],
            &[],
            Some(1),
        );
    }

    struct LiteralCase<'a> {
        name: &'a str,
        op: ElementwiseBinOp,
        shape: &'a [usize],
        lo: f32,
        hi: f32,
        lit: f32,
    }
    let lit_cases = [
        LiteralCase {
            name: "add [1,64,4864] + 1.0",
            op: ElementwiseBinOp::Add,
            shape: &[1, 64, 4864],
            lo: -8.0,
            hi: 8.0,
            lit: 1.0,
        },
        LiteralCase {
            name: "mul [1,14,64,256] * 0.125",
            op: ElementwiseBinOp::Mul,
            shape: &[1, 14, 64, 256],
            lo: -1e3,
            hi: 1e3,
            lit: 0.125,
        },
        LiteralCase {
            name: "mul [1,1,64,256] * 1e9",
            op: ElementwiseBinOp::Mul,
            shape: &[1, 1, 64, 256],
            lo: -1.0,
            hi: 1.0,
            lit: 1e9,
        },
        LiteralCase {
            name: "sub [1,1,64,256] - 1.0",
            op: ElementwiseBinOp::Sub,
            shape: &[1, 1, 64, 256],
            lo: 0.0,
            hi: 2.0,
            lit: 1.0,
        },
    ];
    for LiteralCase {
        name,
        op,
        shape,
        lo,
        hi,
        lit,
    } in lit_cases
    {
        let n: usize = shape.iter().product();
        let data = s.linear(n, lo, hi);
        let lit_vec = vec![lit; n];
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
        let out = b.binary_scalar(op, x, Scalar::F32(lit)).unwrap();
        let vals = data.clone();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", shape, move |i| vals[i])]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Binary(_)),
            &[&data, &lit_vec],
            &[],
            Some(1),
        );
    }

    let same_cases: [(&str, ElementwiseBinOp, &[usize]); 5] = [
        ("add [1,14,64,64]", ElementwiseBinOp::Add, &[1, 14, 64, 64]),
        ("add [1,64,128]", ElementwiseBinOp::Add, &[1, 64, 128]),
        ("add [1,64,896]", ElementwiseBinOp::Add, &[1, 64, 896]),
        ("mul [1,64,4864]", ElementwiseBinOp::Mul, &[1, 64, 4864]),
        ("div [1,64,4864]", ElementwiseBinOp::Div, &[1, 64, 4864]),
    ];
    for (name, op, shape) in same_cases {
        let n: usize = shape.iter().product();
        let a = s.logarithmic(n, 1e-3, 1e3);
        let b_vals = s.logarithmic(n, 1e-3, 1e3);
        let b = Builder::for_tests();
        let tx = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
        let ty = b.constant("y", TensorType::f32(shape.to_vec())).unwrap();
        let out = b.binary(op, tx, ty).unwrap();
        let (ac, bc) = (a.clone(), b_vals.clone());
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[
                constant("x", shape, move |i| ac[i]),
                constant("y", shape, move |i| bc[i]),
            ]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Binary(_)),
            &[&a, &b_vals],
            &[],
            Some(1),
        );
    }

    // Self-operand `x + x` over [1, 64, 896]: one host read binding feeds both operand FIFOs.
    let shape = &[1, 64, 896];
    let n: usize = shape.iter().product();
    let a = s.linear(n, -16.0, 16.0);
    let b = Builder::for_tests();
    let tx = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, tx, tx).unwrap();
    let ac = a.clone();
    let fixture = Fixture {
        name: "self add x+x [1,64,896]",
        graph: b.finish(out).unwrap(),
        store: store(&[constant("x", shape, move |i| ac[i])]),
        steps: vec![Vec::new()],
    };
    run_and_check(
        &fixture,
        |k| matches!(k, OpKind::Binary(_)),
        &[&a, &a],
        &[],
        Some(1),
    );
}

/// Broadcast binary ops at Qwen2.5-0.5B shapes, including the `[1, 1, 64, 256]` (65536-byte) causal mask
/// that exceeds tile memory on its own and streams via the shim's hardware outer repeat (`sizes[0]=14,
/// strides[0]=0`), plus a 128-head broadcast past the 64-repeat limit that splits across two compute tiles
/// sharing one broadcast FIFO.
///
/// Mutation: in `poot-aie-link.py` `shim_loops`, drop the `loops[0][1] == 0` branch so an outer repeat falls
/// into `sizes[2]`: `aiecc` rejects the causal-mask link ("Buffer descriptor length does not match").
#[test]
fn model_shape_broadcast_binaries_including_oversized_operands_run_on_the_npu() {
    use ElementwiseBinOp::{Add, Div, Ge, Mul, Sub};
    let mut s = Stream(0xBF58_476D_1CE4_E5B9);
    struct BroadcastCase<'a> {
        name: &'a str,
        op: ElementwiseBinOp,
        shape_a: &'a [usize],
        shape_b: &'a [usize],
        expected_tiles: Option<usize>,
    }
    let cases = [
        BroadcastCase {
            name: "causal mask add [1,14,64,256]+[1,1,64,256]",
            op: Add,
            shape_a: &[1, 14, 64, 256],
            shape_b: &[1, 1, 64, 256],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "rope mul [1,14,64,64]*[1,1,64,64]",
            op: Mul,
            shape_a: &[1, 14, 64, 64],
            shape_b: &[1, 1, 64, 64],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "rope mul [1,2,64,64]*[1,1,64,64]",
            op: Mul,
            shape_a: &[1, 2, 64, 64],
            shape_b: &[1, 1, 64, 64],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "softmax div [1,14,64,256]/[1,14,64,1]",
            op: Div,
            shape_a: &[1, 14, 64, 256],
            shape_b: &[1, 14, 64, 1],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "softmax sub [1,14,64,256]-[1,14,64,1]",
            op: Sub,
            shape_a: &[1, 14, 64, 256],
            shape_b: &[1, 14, 64, 1],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "mask ge [1,1,64,1]>=[1,1,1,256]",
            op: Ge,
            shape_a: &[1, 1, 64, 1],
            shape_b: &[1, 1, 1, 256],
            expected_tiles: Some(1),
        },
        BroadcastCase {
            name: "multi-tile repeat>64 [1,128,16,256]+[1,1,16,256]",
            op: Add,
            shape_a: &[1, 128, 16, 256],
            shape_b: &[1, 1, 16, 256],
            expected_tiles: Some(2),
        },
    ];
    for BroadcastCase {
        name,
        op,
        shape_a,
        shape_b,
        expected_tiles,
    } in cases
    {
        let na: usize = shape_a.iter().product();
        let nb: usize = shape_b.iter().product();
        let (a, bv) = if op == Ge {
            (
                (0..na).map(|i| i as f32).collect(),
                (0..nb).map(|i| i as f32).collect(),
            )
        } else {
            (s.logarithmic(na, 1e-3, 1e3), s.logarithmic(nb, 1e-3, 1e3))
        };
        let out_shape = broadcast_shape(shape_a, shape_b);
        let op0 = broadcast(&a, shape_a, &out_shape);
        let op1 = broadcast(&bv, shape_b, &out_shape);
        let b = Builder::for_tests();
        let tx = b.constant("x", TensorType::f32(shape_a.to_vec())).unwrap();
        let ty = b.constant("y", TensorType::f32(shape_b.to_vec())).unwrap();
        let out = b.binary(op, tx, ty).unwrap();
        let (ac, bc) = (a.clone(), bv.clone());
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[
                constant("x", shape_a, move |i| ac[i]),
                constant("y", shape_b, move |i| bc[i]),
            ]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Binary(_)),
            &[&op0, &op1],
            &[],
            expected_tiles,
        );
    }
}

/// BF16 -> F32 and I32 -> F32 casts at Qwen2.5-0.5B shapes (`[1, 64, 896]` embeddings, `[1, 2, 256, 64]`
/// BF16 KV cache, and `[1, 64, 256]` I32), streamed in runs on XDNA2, exact bit for bit.
#[test]
fn model_shape_casts_run_exact_in_runs_on_the_npu() {
    let mut s = Stream(0xC2B2_AE3D_27D4_EB4F);
    for (name, shape) in [
        ("cast bf16 [1,64,896]", &[1usize, 64, 896][..]),
        ("cast bf16 [1,2,256,64]", &[1usize, 2, 256, 64][..]),
    ] {
        let n: usize = shape.iter().product();
        let words: Vec<u16> = s
            .heavy_tailed(n)
            .into_iter()
            .map(poot_tensor::float::f32_to_bf16)
            .collect();
        let b = Builder::for_tests();
        let x = b
            .constant("w", TensorType::new(shape.to_vec(), DType::BF16))
            .unwrap();
        let out = b.cast(x, DType::F32).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant_bf16_words("w", shape, move |i| words[i])]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Cast { .. }),
            &[],
            &[],
            Some(1),
        );
    }

    let shape = &[1usize, 64, 256];
    let n: usize = shape.iter().product();
    let vals: Vec<i32> = (0..n as i32).map(|i| i * 17 - 100_000).collect();
    let b = Builder::for_tests();
    let x = b
        .slot_named_ranged(
            Slot::Activation,
            "x",
            TensorType::new(shape.to_vec(), DType::I32),
            IndexRange::F32_EXACT,
        )
        .unwrap();
    let out = b.cast(x, DType::F32).unwrap();
    let fixture = Fixture {
        name: "cast i32 [1,64,256]",
        graph: b.finish(out).unwrap(),
        store: store(&[]),
        steps: vec![vec![StepFixture {
            key: slot_key("x"),
            tensor: HostTensor::i32(shape.to_vec(), vals),
        }]],
    };
    run_and_check(
        &fixture,
        |k| matches!(k, OpKind::Cast { .. }),
        &[],
        &[],
        Some(1),
    );
}

/// Last-axis Sum and Max reductions at `[1, 14, 64, 256] -> [1, 14, 64, 1]` and fused RMSNorm (with and
/// without weight) at `[1, 64, 896]`, cut along rows into runs on XDNA2, matching the F32 CPU oracle under
/// their numerical contracts.
#[test]
fn model_shape_reductions_and_norms_run_in_runs_on_the_npu() {
    let mut s = Stream(0x94D0_49BB_1331_11EB);
    let shape = &[1usize, 14, 64, 256];
    let n: usize = shape.iter().product();
    for (name, op) in [
        ("reduce sum [1,14,64,256]", RedOp::Sum),
        ("reduce max [1,14,64,256]", RedOp::Max),
    ] {
        let data = s.linear(n, -1e3, 1e3);
        let terms: Vec<f32> = if op == RedOp::Sum {
            data.chunks(256)
                .map(|row| row.iter().map(|v| v.abs()).sum())
                .collect()
        } else {
            Vec::new()
        };
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(shape.to_vec())).unwrap();
        let out = b.reduce(op, x, 3, true).unwrap();
        let dc = data.clone();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", shape, move |i| dc[i])]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::Reduce { .. }),
            &[],
            &terms,
            Some(1),
        );
    }

    // RMSNorm [1, 64, 896] with weight [896]: 16 runs of 4 rows, exact 64512-byte tile boundary!
    let norm_shape = &[1usize, 64, 896];
    let nn: usize = norm_shape.iter().product();
    let x_vals = s.linear(nn, -8.0, 8.0);
    let w_vals = s.linear(896, 0.5, 1.5);
    {
        let b = Builder::for_tests();
        let tx = b
            .constant("x", TensorType::f32(norm_shape.to_vec()))
            .unwrap();
        let tw = b.constant("w", TensorType::f32(vec![896])).unwrap();
        let out = poot_graph_ir::ops::rmsnorm(&b, tx, tw, 1e-5).unwrap();
        let (xc, wc) = (x_vals.clone(), w_vals.clone());
        let fixture = Fixture {
            name: "rmsnorm [1,64,896] + [896]",
            graph: b.finish(out).unwrap(),
            store: store(&[
                constant("x", norm_shape, move |i| xc[i]),
                constant("w", &[896], move |i| wc[i]),
            ]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::FusedRow(_)),
            &[],
            &[],
            Some(1),
        );
    }
    {
        let b = Builder::for_tests();
        let tx = b
            .constant("x", TensorType::f32(norm_shape.to_vec()))
            .unwrap();
        let out = poot_graph_ir::ops::rmsnorm_no_weight(&b, tx, 1e-5).unwrap();
        let xc = x_vals.clone();
        let fixture = Fixture {
            name: "rmsnorm no-weight [1,64,896]",
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", norm_shape, move |i| xc[i])]),
            steps: vec![Vec::new()],
        };
        run_and_check(
            &fixture,
            |k| matches!(k, OpKind::FusedRow(_)),
            &[],
            &[],
            Some(1),
        );
    }
}

/// Gathers larger than tile memory: Qwen2.5's `[256, 64]` RoPE cos/sin table (65536 bytes alone, cut along
/// columns in 4 runs with held indices and replayed across changing index steps), plus index-cut, outer-cut,
/// and multi-tile inner + streamed-index gathers, all bit-for-bit exact on XDNA2.
#[test]
fn model_shape_gathers_over_oversized_tables_run_exact_on_the_npu() {
    struct GatherCase {
        name: &'static str,
        table_shape: Vec<usize>,
        axis: usize,
        index_shape: Vec<usize>,
        expected_tiles: usize,
    }
    let cases = [
        GatherCase {
            name: "rope gather [256,64] by [1,64] (inner cut)",
            table_shape: vec![256, 64],
            axis: 0,
            index_shape: vec![1, 64],
            expected_tiles: 1,
        },
        GatherCase {
            name: "gather [32,32] by [1,512] (index cut)",
            table_shape: vec![32, 32],
            axis: 0,
            index_shape: vec![1, 512],
            expected_tiles: 1,
        },
        GatherCase {
            name: "gather [64,16,16] by [8] axis=1 (outer cut)",
            table_shape: vec![64, 16, 16],
            axis: 1,
            index_shape: vec![8],
            expected_tiles: 1,
        },
        GatherCase {
            name: "gather [1024,16] by [1,8192] (multi-tile inner + index steps)",
            table_shape: vec![1024, 16],
            axis: 0,
            index_shape: vec![1, 8192],
            expected_tiles: 4,
        },
    ];

    for case in cases {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let vocab = case.table_shape[case.axis];
        let index_numel: usize = case.index_shape.iter().product();
        let b = Builder::for_tests();
        let table = b
            .constant("table", TensorType::f32(case.table_shape.clone()))
            .unwrap();
        let index = b
            .slot_named(
                Slot::Activation,
                "ids",
                TensorType::new(case.index_shape.clone(), DType::I32),
            )
            .unwrap();
        let out = b.gather(table, case.axis, index).unwrap();
        let steps: Vec<Vec<StepFixture>> = (0..3)
            .map(|step| {
                let ids: Vec<i32> = (0..index_numel)
                    .map(|i| ((i * 7 + step * 13 + 3) % vocab) as i32)
                    .collect();
                vec![StepFixture {
                    key: slot_key("ids"),
                    tensor: HostTensor::i32(case.index_shape.clone(), ids),
                }]
            })
            .collect();
        let fixture = Fixture {
            name: case.name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("table", &case.table_shape, |i| match i % 97 {
                0 => -0.0,
                1 => f32::from_bits(0x7fc0_1234),
                _ => i as f32 * 0.37 - 400.0,
            })]),
            steps,
        };
        let program = compile_aie(&fixture, &target);
        let (contract, tiling) =
            planned_run(&program, case.name, |k| matches!(k, OpKind::Gather { .. }));
        assert_eq!(contract.bound, ErrorBound::Exact, "{}", case.name);
        assert_eq!(
            tiling.tiles(),
            case.expected_tiles,
            "{}: got {tiling:?}",
            case.name
        );
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert_eq!(
            npu.engine.device().kernel_runs(),
            3,
            "{}: one invocation per step",
            case.name
        );
        for (step, got) in outputs.iter().enumerate() {
            let want = oracle(&fixture.steps[step]);
            assert_eq!(
                got.shape(),
                want.shape(),
                "{} step {step}: shape",
                case.name
            );
            assert_eq!(
                got.view().bytes(),
                want.view().bytes(),
                "{} step {step}: gathered bits differ",
                case.name
            );
        }
    }
}
