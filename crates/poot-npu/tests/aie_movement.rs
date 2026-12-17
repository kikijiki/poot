//! POOT-1724: AIE data movement for a model step — reshape, broadcast, slice, concat, transpose (activations
//! and BF16 checkpoint weights), zero-copy transposed weight contraction (`DenseContraction`), BF16 embedding
//! gather over the full Qwen2.5-0.5B vocabulary, and runtime-index `DynamicUpdateSlice` into F32 and BF16 KV
//! cache state — compiled through `poot_graph_plan::compile`, linked with Peano + IRON, and run on the real
//! XDNA2 NPU (`/dev/accel/accel0`), verified against the CPU oracle.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test aie_movement --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use common::judge::worst_against;
use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::OpKind;
use poot_graph_ir::{
    Builder, ElementwiseUnOp, MatmulPrecision, Outputs, Slot, StateRole, TensorType,
};
use poot_graph_plan::{
    AieSchedule, CompileLimits, CompileOptions, KernelChoice, NoDispatch, Plan, Program, Target,
    compile,
};
use poot_kernelgen::{AieRunTiling, ConcatCut, ErrorBound, GatherCut, SliceCut};
use poot_tensor::{DType, HostTensor};

use common::{constant, constant_bf16, constant_bf16_words, npu, slot_key, store};

fn compile_aie(fixture: &Fixture, target: &Target) -> Program {
    compile_aie_with(fixture, target, MatmulPrecision::Narrow)
}

fn compile_aie_with(fixture: &Fixture, target: &Target, precision: MatmulPrecision) -> Program {
    compile(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            matmul_precision: precision,
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap_or_else(|e| panic!("{}: failed to compile for AIE: {e}", fixture.name))
}

fn run_exact_fixture(fixture: &Fixture) -> (Program, u64) {
    let Some(mut npu) = npu() else {
        panic!("POOT-SKIP unreachable when caller guards npu()");
    };
    let target = npu.engine.device().target();
    let program = compile_aie(fixture, &target);
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
        .unwrap_or_else(|e| panic!("{}: run failed: {e}", fixture.name));
    let runs = npu.engine.device().kernel_runs();
    for (step, got) in outputs.iter().enumerate() {
        let want = oracle(&fixture.steps[step]);
        assert_eq!(
            got.dtype(),
            want.dtype(),
            "{} step {step}: dtype",
            fixture.name
        );
        assert_eq!(
            got.shape(),
            want.shape(),
            "{} step {step}: shape",
            fixture.name
        );
        assert_eq!(
            got.view().bytes(),
            want.view().bytes(),
            "{} step {step}: NPU output bits differ from CPU oracle",
            fixture.name
        );
    }
    (program, runs)
}

/// Reshapes (F32 and I32, including scalar `I32[1, 1] -> I32[]`) plan as zero-copy `Plan::Alias` with zero
/// extra dispatches on XDNA2.
#[test]
fn reshapes_are_zero_copy_aliases_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();

    // F32 reshape chain feeding a unary neg: two reshapes, only one dispatch (the neg).
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![1, 64, 896])).unwrap();
    let r1 = b.reshape(x, vec![1, 64, 14, 64]).unwrap();
    let neg = b.unary(ElementwiseUnOp::Neg, r1).unwrap();
    let r2 = b.reshape(neg, vec![1, 64, 896]).unwrap();
    let fixture = Fixture {
        name: "f32 reshape [1,64,896]->[1,64,14,64]->[1,64,896]",
        graph: b.finish(r2).unwrap(),
        store: store(&[constant("x", &[1, 64, 896], |i| (i as f32) * 0.25 - 50.0)]),
        steps: vec![Vec::new()],
    };
    let program = compile_aie(&fixture, &target);
    let reshapes: Vec<_> = program
        .graph()
        .eqns()
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e.op, OpKind::Reshape { .. }))
        .collect();
    assert_eq!(reshapes.len(), 2, "both reshapes stay in graph");
    for (idx, eqn) in reshapes {
        assert!(
            matches!(program.plans()[idx], Plan::Alias(_)),
            "reshape must plan as Plan::Alias"
        );
        assert!(matches!(
            program.kernel_choice(eqn),
            KernelChoice::NoDispatch(NoDispatch::Alias)
        ));
    }
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture).unwrap();
    assert_eq!(
        npu.engine.device().kernel_runs(),
        1,
        "reshapes add zero runs"
    );
    assert_eq!(
        outputs[0].view().bytes(),
        oracle(&fixture.steps[0]).view().bytes()
    );

    // I32 slice + scalar reshape `I32[1, 64] -> I32[1, 1] -> I32[]`, matching Qwen2.5's KV position chain.
    drop(npu);
    let Some(mut npu) = common::npu() else { return };
    let target = npu.engine.device().target();
    let b = Builder::for_tests();
    let pos = b
        .slot_named(
            Slot::Activation,
            "pos",
            TensorType::new(vec![1, 64], DType::I32),
        )
        .unwrap();
    let last = b.slice(pos, 1, 63, 64).unwrap();
    let scalar = b.reshape(last, vec![]).unwrap();
    let fixture = Fixture {
        name: "i32 slice [1,64]->[1,1] + reshape -> I32[]",
        graph: b.finish(scalar).unwrap(),
        store: store(&[]),
        steps: vec![
            vec![StepFixture {
                key: slot_key("pos"),
                tensor: HostTensor::i32(vec![1, 64], (0..64).collect()),
            }],
            vec![StepFixture {
                key: slot_key("pos"),
                tensor: HostTensor::i32(vec![1, 64], (100..164).collect()),
            }],
        ],
    };
    let program = compile_aie(&fixture, &target);
    let (idx, eqn) = program
        .graph()
        .eqns()
        .iter()
        .enumerate()
        .find(|(_, e)| matches!(e.op, OpKind::Reshape { .. }))
        .expect("scalar reshape in graph");
    assert!(matches!(program.plans()[idx], Plan::Alias(_)));
    assert!(matches!(
        program.kernel_choice(eqn),
        KernelChoice::NoDispatch(NoDispatch::Alias)
    ));
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture).unwrap();
    assert_eq!(
        npu.engine.device().kernel_runs(),
        2,
        "one slice run per step"
    );
    for (step, got) in outputs.iter().enumerate() {
        assert_eq!(got.shape(), &[] as &[usize]);
        assert_eq!(
            got.view().bytes(),
            oracle(&fixture.steps[step]).view().bytes()
        );
    }
}

/// All 3 Qwen2.5-0.5B broadcast shapes (including the 5-D GQA KV head repeat via hardware stride-0 repeat)
/// plus a BF16 broadcast run bit-for-bit exact on XDNA2.
#[test]
fn broadcasts_at_qwen2_shapes_run_exact_on_the_npu() {
    if npu().is_none() {
        return;
    }
    let f32_cases: &[(&str, &[usize], &[usize])] = &[
        (
            "broadcast GQA [1,2,1,256,64]->[1,2,7,256,64]",
            &[1, 2, 1, 256, 64],
            &[1, 2, 7, 256, 64],
        ),
        ("broadcast bias [128]->[1,64,128]", &[128], &[1, 64, 128]),
        ("broadcast bias [896]->[1,64,896]", &[896], &[1, 64, 896]),
    ];
    for &(name, src, dst) in f32_cases {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(src.to_vec())).unwrap();
        let out = b.broadcast(x, dst.to_vec()).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", src, |i| match i % 113 {
                0 => -0.0,
                _ => (i as f32) * 0.125 - 17.5,
            })]),
            steps: vec![Vec::new()],
        };
        let (program, runs) = run_exact_fixture(&fixture);
        assert_eq!(runs, 1, "{name}");
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::Broadcast { .. }))
            .unwrap();
        assert!(
            matches!(
                program.kernel_choice(eqn),
                KernelChoice::Serialized {
                    schedule: AieSchedule::Run(run),
                    ..
                } if matches!(run.tiling, AieRunTiling::Prefix { .. })
            ),
            "{name}: expected Prefix run tiling, got {:?}",
            program.kernel_choice(eqn)
        );
    }

    // BF16 broadcast
    let b = Builder::for_tests();
    let x = b
        .constant("x", TensorType::new(vec![64], DType::BF16))
        .unwrap();
    let out = b.broadcast(x, vec![32, 64]).unwrap();
    let fixture = Fixture {
        name: "broadcast BF16 [64]->[32,64]",
        graph: b.finish(out).unwrap(),
        store: store(&[constant_bf16("x", &[64], |i| (i as f32) * 0.5 - 16.0)]),
        steps: vec![Vec::new()],
    };
    let (_, runs) = run_exact_fixture(&fixture);
    assert_eq!(runs, 1);
}

/// All 6 Qwen2.5-0.5B slice shapes (RoPE halves, last-token hidden slice, last-token I32 index slice) plus
/// an odd-offset BF16 slice (`AlignedOuter` fallback) run bit-for-bit exact on XDNA2.
#[test]
fn slices_at_qwen2_shapes_run_exact_on_the_npu() {
    if npu().is_none() {
        return;
    }
    let f32_cases: &[(&str, &[usize], usize, usize, usize)] = &[
        (
            "slice Q lo [1,14,64,64]->[1,14,64,32]",
            &[1, 14, 64, 64],
            3,
            0,
            32,
        ),
        (
            "slice Q hi [1,14,64,64]->[1,14,64,32]",
            &[1, 14, 64, 64],
            3,
            32,
            64,
        ),
        (
            "slice K lo [1,2,64,64]->[1,2,64,32]",
            &[1, 2, 64, 64],
            3,
            0,
            32,
        ),
        (
            "slice K hi [1,2,64,64]->[1,2,64,32]",
            &[1, 2, 64, 64],
            3,
            32,
            64,
        ),
        (
            "slice last token [1,64,896]->[1,1,896]",
            &[1, 64, 896],
            1,
            63,
            64,
        ),
    ];
    for &(name, src, axis, start, end) in f32_cases {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(src.to_vec())).unwrap();
        let out = b.slice(x, axis, start, end).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", src, |i| (i as f32) * 0.0625 - 100.0)]),
            steps: vec![Vec::new()],
        };
        let (_, runs) = run_exact_fixture(&fixture);
        assert_eq!(runs, 1, "{name}");
    }

    // Odd-offset oversized BF16 slice -> exercises `SliceCut::AlignedOuter` (core slices aligned rows).
    let b = Builder::for_tests();
    let x = b
        .constant("x", TensorType::new(vec![512, 64], DType::BF16))
        .unwrap();
    let out = b.slice(x, 1, 3, 19).unwrap();
    let fixture = Fixture {
        name: "slice BF16 odd-offset [512,64]->[512,16] start=3",
        graph: b.finish(out).unwrap(),
        store: store(&[constant_bf16("x", &[512, 64], |i| {
            ((i % 251) as f32) * 0.25 - 30.0
        })]),
        steps: vec![Vec::new()],
    };
    let (program, runs) = run_exact_fixture(&fixture);
    assert_eq!(runs, 1);
    let eqn = program
        .graph()
        .eqns()
        .iter()
        .find(|e| matches!(e.op, OpKind::Slice { .. }))
        .unwrap();
    assert!(
        matches!(
            program.kernel_choice(eqn),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(run.tiling, AieRunTiling::Slice { cut: SliceCut::AlignedOuter { .. }, .. })
        ),
        "expected AlignedOuter for odd-offset BF16 slice, got {:?}",
        program.kernel_choice(eqn)
    );
}

/// Both Qwen2.5-0.5B RoPE concats, a 3-way disjoint-drain concat (exceeding `tile_input_channels = 2`),
/// and a BF16 concat run bit-for-bit exact on XDNA2.
#[test]
fn concats_at_qwen2_shapes_and_multi_input_run_exact_on_the_npu() {
    if npu().is_none() {
        return;
    }
    // Qwen2.5 RoPE concats
    for (name, shape) in [
        ("concat Q [1,14,64,32]x2", vec![1, 14, 64, 32]),
        ("concat K [1,2,64,32]x2", vec![1, 2, 64, 32]),
    ] {
        let b = Builder::for_tests();
        let a = b.constant("a", TensorType::f32(shape.clone())).unwrap();
        let c = b.constant("b", TensorType::f32(shape.clone())).unwrap();
        let out = b.concat(3, &[a, c]).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[
                constant("a", &shape, |i| (i as f32) * 0.5 + 1.0),
                constant("b", &shape, |i| -(i as f32) * 0.25 - 2.0),
            ]),
            steps: vec![Vec::new()],
        };
        let (_, runs) = run_exact_fixture(&fixture);
        assert_eq!(runs, 1, "{name}");
    }

    // 3-way concat (3 inputs > tile_input_channels = 2 -> must use DisjointDrain multi-tile!)
    let b = Builder::for_tests();
    let a = b.constant("a", TensorType::f32(vec![8, 16])).unwrap();
    let c = b.constant("b", TensorType::f32(vec![8, 32])).unwrap();
    let d = b.constant("c", TensorType::f32(vec![8, 16])).unwrap();
    let out = b.concat(1, &[a, c, d]).unwrap();
    let fixture = Fixture {
        name: "concat 3-way F32 [8,16]+[8,32]+[8,16]->[8,64]",
        graph: b.finish(out).unwrap(),
        store: store(&[
            constant("a", &[8, 16], |i| (i as f32) + 1.0),
            constant("b", &[8, 32], |i| (i as f32) + 1000.0),
            constant("c", &[8, 16], |i| -(i as f32) - 5.0),
        ]),
        steps: vec![Vec::new()],
    };
    let (program, runs) = run_exact_fixture(&fixture);
    assert_eq!(runs, 1);
    let eqn = program
        .graph()
        .eqns()
        .iter()
        .find(|e| matches!(e.op, OpKind::Concat { .. }))
        .unwrap();
    assert!(
        matches!(
            program.kernel_choice(eqn),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(run.tiling, AieRunTiling::Concat { cut: ConcatCut::DisjointDrain { .. }, .. })
        ),
        "3-way concat must use DisjointDrain, got {:?}",
        program.kernel_choice(eqn)
    );

    // BF16 concat
    let b = Builder::for_tests();
    let a = b
        .constant("a", TensorType::new(vec![16, 32], DType::BF16))
        .unwrap();
    let c = b
        .constant("b", TensorType::new(vec![16, 32], DType::BF16))
        .unwrap();
    let out = b.concat(1, &[a, c]).unwrap();
    let fixture = Fixture {
        name: "concat BF16 [16,32]x2->[16,64]",
        graph: b.finish(out).unwrap(),
        store: store(&[
            constant_bf16("a", &[16, 32], |i| (i as f32) * 0.25),
            constant_bf16("b", &[16, 32], |i| -(i as f32) * 0.25 - 1.0),
        ]),
        steps: vec![Vec::new()],
    };
    let (_, runs) = run_exact_fixture(&fixture);
    assert_eq!(runs, 1);
}

/// All 4 distinct Qwen2.5-0.5B F32 activation transposes and all 5 distinct BF16 weight transposes
/// (including the full 272 MB vocab matrix `BF16[151936, 896] -> BF16[896, 151936]`) run bit-for-bit exact
/// on XDNA2.
#[test]
fn transposes_at_qwen2_activation_and_bf16_weight_shapes_run_exact_on_the_npu() {
    if npu().is_none() {
        return;
    }
    let f32_cases: &[(&str, &[usize], &[usize])] = &[
        (
            "transpose K [1,14,256,64]->[1,14,64,256]",
            &[1, 14, 256, 64],
            &[0, 1, 3, 2],
        ),
        (
            "transpose attn out [1,14,64,64]->[1,64,14,64]",
            &[1, 14, 64, 64],
            &[0, 2, 1, 3],
        ),
        (
            "transpose Q [1,64,14,64]->[1,14,64,64]",
            &[1, 64, 14, 64],
            &[0, 2, 1, 3],
        ),
        (
            "transpose KV [1,64,2,64]->[1,2,64,64]",
            &[1, 64, 2, 64],
            &[0, 2, 1, 3],
        ),
    ];
    for &(name, src, perm) in f32_cases {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(src.to_vec())).unwrap();
        let out = b.transpose(x, perm.to_vec()).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            store: store(&[constant("x", src, |i| (i as f32) * 0.125 - 500.0)]),
            steps: vec![Vec::new()],
        };
        let (program, runs) = run_exact_fixture(&fixture);
        assert_eq!(runs, 1, "{name}");
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::Transpose { .. }))
            .unwrap();
        assert!(
            matches!(
                program.kernel_choice(eqn),
                KernelChoice::Serialized {
                    schedule: AieSchedule::Run(run),
                    ..
                } if matches!(run.tiling, AieRunTiling::Transpose2d { .. })
            ),
            "{name}: expected Transpose2d run tiling"
        );
    }

    let bf16_cases: &[(&str, &[usize])] = &[
        ("transpose BF16 [128,896]->[896,128]", &[128, 896]),
        ("transpose BF16 [896,896]->[896,896]", &[896, 896]),
        ("transpose BF16 [4864,896]->[896,4864]", &[4864, 896]),
        ("transpose BF16 [896,4864]->[4864,896]", &[896, 4864]),
        ("transpose BF16 [151936,896]->[896,151936]", &[151936, 896]),
    ];
    for &(name, src) in bf16_cases {
        let b = Builder::for_tests();
        let w = b
            .constant("w", TensorType::new(src.to_vec(), DType::BF16))
            .unwrap();
        let out = b.transpose(w, vec![1, 0]).unwrap();
        let fixture = Fixture {
            name,
            graph: b.finish(out).unwrap(),
            // Deterministic varied bit patterns (avoiding NaN) across all 136M elements.
            store: store(&[constant_bf16_words("w", src, |i| {
                let sign = ((i & 1) as u16) << 15;
                let exp = (((i / 3) % 40) as u16 + 110) << 7;
                let mant = ((i * 37 + 11) & 0x7f) as u16;
                sign | exp | mant
            })]),
            steps: vec![Vec::new()],
        };
        let (program, runs) = run_exact_fixture(&fixture);
        assert_eq!(runs, 1, "{name}");
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::Transpose { .. }))
            .unwrap();
        assert!(
            matches!(
                program.kernel_choice(eqn),
                KernelChoice::Serialized {
                    schedule: AieSchedule::Run(run),
                    ..
                } if matches!(run.tiling, AieRunTiling::Transpose2d { .. })
            ),
            "{name}: expected Transpose2d run tiling"
        );
    }
}

/// Zero-copy transposed BF16 checkpoint weight reading: `MatMul(x, Transpose([1, 0], w))` folds into
/// `DenseContraction(x, w)` so `w` is read directly in its checkpoint `[N, K]` layout with ZERO `Transpose`
/// equation and ZERO per-step weight copy, on both the BF16 matrix unit (`Narrow`) and exact scalar F32
/// (`Exact`).
#[test]
fn transposed_bf16_checkpoint_weight_contraction_reads_without_copying_on_the_npu() {
    for precision in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let (m, k, n) = (16usize, 128usize, 64usize);
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
        let w = b
            .constant("w", TensorType::new(vec![n, k], DType::BF16))
            .unwrap();
        let wt = b.transpose(w, vec![1, 0]).unwrap();
        let out = b.matmul(x, wt).unwrap();
        let graph = b.finish(out).unwrap();
        let fixture = Fixture {
            name: match precision {
                MatmulPrecision::Narrow => "dense_contraction BF16 [16,128]x[64,128]^T narrow",
                MatmulPrecision::QuantizedActivation => {
                    "dense_contraction BF16 [16,128]x[64,128]^T q8_1"
                }
                MatmulPrecision::Exact => "dense_contraction BF16 [16,128]x[64,128]^T exact",
            },
            graph,
            store: store(&[
                constant("x", &[m, k], |i| ((i % 29) as f32 - 14.0) * 0.125),
                constant_bf16("w", &[n, k], |i| ((i % 23) as f32 - 11.0) * 0.0625),
            ]),
            steps: vec![Vec::new()],
        };
        let program = compile_aie_with(&fixture, &target, precision);
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Transpose { .. })),
            "{}: fold_dense_contractions must eliminate Transpose on checkpoint weight",
            fixture.name
        );
        let dc = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::DenseContraction { .. }))
            .expect("folded DenseContraction in compiled graph");
        let KernelChoice::Serialized { contract, .. } = program.kernel_choice(dc) else {
            panic!("{}: expected serialized DenseContraction", fixture.name);
        };
        let contract = *contract;

        let compiled_graph = program.graph().clone();
        let mut oracle = oracle_for(&compiled_graph, &fixture.store);
        let outputs =
            poot_executor_parity::run_outputs_under(&mut npu.engine, target, &fixture, precision)
                .unwrap_or_else(|e| panic!("{}: run failed: {e}", fixture.name));
        assert_eq!(
            npu.engine.device().kernel_runs(),
            1,
            "{}: single invocation, no transpose copy",
            fixture.name
        );

        let got = outputs[0].to_f32().unwrap();
        let want_tensor = oracle(&fixture.steps[0]);
        let want = want_tensor.to_f32().unwrap();
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| {
                let v = ((i % 29) as f32 - 14.0) * 0.125;
                match precision {
                    MatmulPrecision::Narrow | MatmulPrecision::QuantizedActivation => {
                        poot_tensor::float::bf16_to_f32(poot_tensor::float::f32_to_bf16(v))
                    }
                    MatmulPrecision::Exact => v,
                }
            })
            .collect();
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| {
                poot_tensor::float::bf16_to_f32(poot_tensor::float::f32_to_bf16(
                    ((i % 23) as f32 - 11.0) * 0.0625,
                ))
            })
            .collect();
        let abs_sums: Vec<f32> = (0..m * n)
            .map(|idx| {
                let (row, col) = (idx / n, idx % n);
                (0..k)
                    .map(|p| (x_data[row * k + p] * w_data[col * k + p]).abs())
                    .sum()
            })
            .collect();
        let (worst, at) = worst_against(&contract, &[], &abs_sums, &got, &want);
        assert!(
            worst <= 1.0,
            "{}: worst ratio {worst} at {at} (got={}, want={})",
            fixture.name,
            got[at],
            want[at]
        );
    }
}

/// Full Qwen2.5-0.5B BF16 embedding gather (`BF16[151936, 896]` by `I32[1, 64] -> BF16[1, 64, 896]`) via
/// `GatherCut::Axis` + 1-word tile-local `aie.buffer` scratch cursor, replayed across 3 steps of varying
/// boundary/duplicate token ids, bit-for-bit exact on XDNA2.
#[test]
fn bf16_embedding_gather_at_qwen2_vocab_runs_exact_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let vocab = 151_936usize;
    let hidden = 896usize;
    let tokens = 64usize;

    let b = Builder::for_tests();
    let table = b
        .constant("embed", TensorType::new(vec![vocab, hidden], DType::BF16))
        .unwrap();
    let ids = b
        .slot_named(
            Slot::Activation,
            "ids",
            TensorType::new(vec![1, tokens], DType::I32),
        )
        .unwrap();
    let out = b.gather(table, 0, ids).unwrap();

    let step_ids: [Vec<i32>; 3] = [
        // Step 0: chunk boundaries (0, 127, 128, 151935) + duplicates + spread across the vocab.
        (0..tokens)
            .map(|i| match i {
                0 => 0,
                1 => 127,
                2 => 128,
                3 => (vocab - 1) as i32,
                4 => 0,
                5 => (vocab - 1) as i32,
                _ => ((i * 2371 + 17) % vocab) as i32,
            })
            .collect(),
        // Step 1: completely different indices (proves scratch cursor resets on step 0 of every invocation).
        (0..tokens)
            .map(|i| ((vocab - 1) - (i * 1997 + 5) % vocab) as i32)
            .collect(),
        // Step 2: all tokens in the very last chunk `[151808, 151936)`.
        (0..tokens)
            .map(|i| (vocab - 128 + (i * 2) % 128) as i32)
            .collect(),
    ];
    let steps: Vec<Vec<StepFixture>> = step_ids
        .iter()
        .map(|v| {
            vec![StepFixture {
                key: slot_key("ids"),
                tensor: HostTensor::i32(vec![1, tokens], v.clone()),
            }]
        })
        .collect();
    let fixture = Fixture {
        name: "embed gather BF16[151936,896] by I32[1,64]",
        graph: b.finish(out).unwrap(),
        store: store(&[constant_bf16_words("embed", &[vocab, hidden], |i| {
            let row = i / hidden;
            let col = i % hidden;
            let sign = (((row ^ col) & 1) as u16) << 15;
            let exp = (((row + col * 3) % 40) as u16 + 110) << 7;
            let mant = ((row * 13 + col * 7) & 0x7f) as u16;
            sign | exp | mant
        })]),
        steps,
    };
    let program = compile_aie(&fixture, &target);
    let eqn = program
        .graph()
        .eqns()
        .iter()
        .find(|e| matches!(e.op, OpKind::Gather { .. }))
        .unwrap();
    let KernelChoice::Serialized {
        contract,
        schedule: AieSchedule::Run(run),
        ..
    } = program.kernel_choice(eqn)
    else {
        panic!("expected AieSchedule::Run for embedding gather");
    };
    assert_eq!(contract.bound, ErrorBound::Exact);
    assert!(
        matches!(
            run.tiling,
            AieRunTiling::Gather {
                cut: GatherCut::Axis { .. },
                ..
            }
        ),
        "expected GatherCut::Axis, got {:?}",
        run.tiling
    );

    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|e| panic!("embedding gather run failed: {e}"));
    assert_eq!(
        npu.engine.device().kernel_runs(),
        3,
        "one hardware invocation per step"
    );
    for (step, got) in outputs.iter().enumerate() {
        let want = oracle(&fixture.steps[step]);
        assert_eq!(got.dtype(), DType::BF16);
        assert_eq!(got.shape(), want.shape());
        assert_eq!(
            got.view().bytes(),
            want.view().bytes(),
            "embedding gather step {step}: bits differ from oracle"
        );
    }
}

/// Runtime-index `DynamicUpdateSlice` at exact Qwen2.5-0.5B KV cache shapes (`[1, 2, 256, 64]` +
/// `[1, 2, 64, 64]` + `I32[]`), for BOTH F32 and BF16 (F32->BF16 RNE narrowing) carried state, replayed
/// across 4 changing runtime positions (`0, 64, 128, 192`) in donated state, bit-for-bit exact against the
/// CPU oracle.
#[test]
fn runtime_index_dynamic_update_slice_f32_and_bf16_kv_state_replays_exact_on_the_npu() {
    for kv_dtype in [DType::F32, DType::BF16] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let kv_shape = vec![1, 2, 256, 64];
        let upd_shape = vec![1, 2, 64, 64];
        let upd_numel: usize = upd_shape.iter().product();

        let b = Builder::for_tests();
        let state = b
            .state_input(
                "kv",
                TensorType::new(kv_shape.clone(), kv_dtype),
                StateRole::Positional { axis: 2 },
            )
            .unwrap();
        let upd = b
            .slot_named(Slot::Activation, "upd", TensorType::f32(upd_shape.clone()))
            .unwrap();
        // Match Qwen2.5's exact index chain: `I32[1, 64] -> Slice [1, 1] -> Reshape I32[]`.
        let pos_vec = b
            .slot_named(
                Slot::Activation,
                "pos",
                TensorType::new(vec![1, 64], DType::I32),
            )
            .unwrap();
        let pos_slice = b.slice(pos_vec, 1, 0, 1).unwrap();
        let pos_scalar = b.reshape(pos_slice, vec![]).unwrap();
        let next = b
            .dynamic_update_slice_dyn(state, upd, pos_scalar, 2)
            .unwrap();
        let mut outputs = Outputs::new(next);
        outputs.state.push((state, next));
        let graph = b.finish(outputs).unwrap();

        let positions = [0i32, 64, 128, 192];
        let steps: Vec<Vec<StepFixture>> = positions
            .iter()
            .enumerate()
            .map(|(step, &pos)| {
                let vals: Vec<f32> = (0..upd_numel)
                    .map(|i| match (step, i % 64) {
                        (_, 0) => -0.0,
                        // RNE tie cases for BF16 narrowing: even vs odd LSB.
                        (_, 1) => f32::from_bits(0x3F80_8000),
                        (_, 2) => f32::from_bits(0x3F81_8000),
                        (_, 3) => f32::from_bits(0xBF80_8000),
                        (_, 4) => f32::from_bits(0xBF81_8000),
                        // Subnormals, infinities, and payload-bearing qNaNs across base/update merge.
                        (_, 5) => f32::from_bits(0x0001_0000),
                        (_, 6) => f32::from_bits(0x8001_0000),
                        (_, 7) => f32::INFINITY,
                        (_, 8) => f32::NEG_INFINITY,
                        (_, 9) => f32::from_bits(0x7FC5_0000),
                        (_, 10) => f32::from_bits(0xFFC3_0000),
                        (_, 11) => 0.0,
                        _ => ((step as f32) * 10.0) + ((i % 257) as f32) * 0.125 - 16.0,
                    })
                    .collect();
                let mut pos_arr = vec![pos; 64];
                pos_arr[0] = pos;
                vec![
                    StepFixture {
                        key: slot_key("upd"),
                        tensor: HostTensor::f32(upd_shape.clone(), vals),
                    },
                    StepFixture {
                        key: slot_key("pos"),
                        tensor: HostTensor::i32(vec![1, 64], pos_arr),
                    },
                ]
            })
            .collect();
        let fixture = Fixture {
            name: match kv_dtype {
                DType::F32 => "dynamic_update_slice F32 KV state [1,2,256,64]",
                DType::BF16 => "dynamic_update_slice BF16 KV state [1,2,256,64]",
                _ => unreachable!(),
            },
            graph,
            store: store(&[]),
            steps,
        };

        let program = compile_aie(&fixture, &target);
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::DynamicUpdateSlice { .. }))
            .unwrap();
        let KernelChoice::Serialized {
            contract,
            schedule: AieSchedule::Run(run),
            ..
        } = program.kernel_choice(eqn)
        else {
            panic!("{}: expected AieSchedule::Run", fixture.name);
        };
        assert_eq!(contract.bound, ErrorBound::Exact, "{}", fixture.name);
        assert!(
            matches!(
                run.tiling,
                AieRunTiling::UpdateSlice {
                    runtime_index: true,
                    ..
                }
            ),
            "{}: expected UpdateSlice runtime tiling, got {:?}",
            fixture.name,
            run.tiling
        );

        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .unwrap_or_else(|e| panic!("{}: run failed: {e}", fixture.name));
        for (step, got) in outputs.iter().enumerate() {
            let want = oracle(&fixture.steps[step]);
            assert_eq!(got.dtype(), kv_dtype, "{} step {step}: dtype", fixture.name);
            assert_eq!(
                got.shape(),
                want.shape(),
                "{} step {step}: shape",
                fixture.name
            );
            assert_eq!(
                got.view().bytes(),
                want.view().bytes(),
                "{} step {step} (pos={}): KV state bits differ from oracle",
                fixture.name,
                positions[step]
            );
        }
    }
}

/// POOT-1282: `ScatterUpdate` on XDNA2 across `F32`, `BF16`, `I32`, `F32 -> BF16` narrowing, `-1` padding
/// entries (`ForwardSlotMap::PADDING`), and contiguous-KV handoff shape `[1, 2, 256, 64]`, bit-for-bit exact
/// against the CPU oracle across multiple replays over donated carried state.
#[test]
fn scatter_update_f32_bf16_and_i32_replays_exact_on_the_npu() {
    use poot_graph_ir::ForwardSlotMap;

    // 1. Multi-row `[4, 8]` across F32, BF16, I32, and F32->BF16 narrowing with active slots and `-1` padding.
    for (name, base_dtype, src_dtype) in [
        ("scatter_update F32 [4,8]", DType::F32, DType::F32),
        ("scatter_update BF16 [4,8]", DType::BF16, DType::BF16),
        ("scatter_update I32 [4,8]", DType::I32, DType::I32),
        ("scatter_update F32->BF16 [4,8]", DType::BF16, DType::F32),
    ] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let b = Builder::for_tests();
        let state = b
            .state_input(
                "pool",
                TensorType::new(vec![4, 8], base_dtype),
                StateRole::Positional { axis: 0 },
            )
            .unwrap();
        let src = b
            .slot_named(
                Slot::Activation,
                "src",
                TensorType::new(vec![2, 8], src_dtype),
            )
            .unwrap();
        let slots = b.write_map("slots", 2, 4).unwrap();
        let next = b.scatter_update(state, src, slots).unwrap();
        let graph = b
            .finish(Outputs::new(next).with_state(&[(state, next)]))
            .unwrap();

        let slot_steps: &[[i32; 2]] = &[
            [2, 0],
            [ForwardSlotMap::PADDING, 3],
            [1, ForwardSlotMap::PADDING],
            [ForwardSlotMap::PADDING, ForwardSlotMap::PADDING],
        ];
        let steps: Vec<Vec<StepFixture>> = slot_steps
            .iter()
            .enumerate()
            .map(|(step, &map)| {
                let src_tensor = match src_dtype {
                    DType::F32 => HostTensor::f32(
                        vec![2, 8],
                        (0..16)
                            .map(|i| match (step, i % 8) {
                                (_, 0) => -0.0,
                                (_, 1) => f32::from_bits(0x3F80_8000),
                                (_, 2) => f32::from_bits(0x3F81_8000),
                                _ => (step as f32 + 1.0) * 3.25 + (i as f32) * 0.5 - 4.0,
                            })
                            .collect(),
                    ),
                    DType::BF16 => HostTensor::bf16(
                        vec![2, 8],
                        (0..16)
                            .map(|i| {
                                poot_tensor::float::f32_to_bf16(
                                    (step as f32 + 1.0) * 2.5 + (i as f32) * 0.25 - 3.0,
                                )
                            })
                            .collect(),
                    ),
                    DType::I32 => HostTensor::i32(
                        vec![2, 8],
                        (0..16).map(|i| (step as i32 + 1) * 100 - i * 7).collect(),
                    ),
                    _ => unreachable!(),
                };
                vec![
                    StepFixture {
                        key: slot_key("src"),
                        tensor: src_tensor,
                    },
                    StepFixture {
                        key: poot_graph_ir::SlotKey::new(Slot::WriteMap, Some("slots")),
                        tensor: HostTensor::i32(vec![2], map.to_vec()),
                    },
                ]
            })
            .collect();
        let fixture = Fixture {
            name,
            graph,
            store: store(&[]),
            steps,
        };
        let program = compile_aie(&fixture, &target);
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::ScatterUpdate))
            .unwrap();
        let KernelChoice::Serialized {
            contract,
            schedule: AieSchedule::Run(run),
            ..
        } = program.kernel_choice(eqn)
        else {
            panic!("{name}: expected AieSchedule::Run");
        };
        assert_eq!(contract.bound, ErrorBound::Exact, "{name}");
        assert!(matches!(run.tiling, AieRunTiling::ScatterUpdate { .. }));

        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .unwrap_or_else(|e| panic!("{name}: run failed: {e}"));
        for (step, got) in outputs.iter().enumerate() {
            let want = oracle(&fixture.steps[step]);
            assert_eq!(
                got.view().bytes(),
                want.view().bytes(),
                "{name} step {step}: bits differ from oracle"
            );
        }
    }

    // 2. Contiguous KV handoff shape `[1, 2, 256, 64]` BF16 with `slots = [0]` then `[-1]` (keep base).
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let shape = vec![1, 2, 256, 64];
    let numel: usize = shape.iter().product();
    let b = Builder::for_tests();
    let state = b
        .state_input(
            "kv",
            TensorType::new(shape.clone(), DType::BF16),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();
    let src = b
        .slot_named(
            Slot::Activation,
            "src",
            TensorType::new(shape.clone(), DType::BF16),
        )
        .unwrap();
    let slots = b.write_map("slots", 1, 1).unwrap();
    let next = b.scatter_update(state, src, slots).unwrap();
    let graph = b
        .finish(Outputs::new(next).with_state(&[(state, next)]))
        .unwrap();
    let steps = vec![
        vec![
            StepFixture {
                key: slot_key("src"),
                tensor: HostTensor::bf16(
                    shape.clone(),
                    (0..numel)
                        .map(|i| poot_tensor::float::f32_to_bf16(((i % 199) as f32) * 0.125 - 12.0))
                        .collect(),
                ),
            },
            StepFixture {
                key: poot_graph_ir::SlotKey::new(Slot::WriteMap, Some("slots")),
                tensor: HostTensor::i32(vec![1], vec![0]),
            },
        ],
        vec![
            StepFixture {
                key: slot_key("src"),
                tensor: HostTensor::bf16(
                    shape.clone(),
                    (0..numel)
                        .map(|i| poot_tensor::float::f32_to_bf16(((i % 71) as f32) * 0.5 + 50.0))
                        .collect(),
                ),
            },
            StepFixture {
                key: poot_graph_ir::SlotKey::new(Slot::WriteMap, Some("slots")),
                tensor: HostTensor::i32(vec![1], vec![ForwardSlotMap::PADDING]),
            },
        ],
    ];
    let fixture = Fixture {
        name: "scatter_update BF16 KV handoff [1,2,256,64]",
        graph,
        store: store(&[]),
        steps,
    };
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .expect("KV handoff scatter runs");
    for (step, got) in outputs.iter().enumerate() {
        let want = oracle(&fixture.steps[step]);
        assert_eq!(
            got.view().bytes(),
            want.view().bytes(),
            "KV handoff scatter step {step}: bits differ from oracle"
        );
    }
}

/// POOT-1282: axis-streamed runtime-index `DynamicUpdateSlice` at 1088 KV positions (`[1, 2, 1088, 64]`,
/// past `shim_loop_elements = 1023`) replays bit-for-bit exact against the CPU oracle for both BF16 and
/// F32 KV caches across positions spanning the full 1088-position window (`0, 512, 960, 1024`).
#[test]
fn axis_streamed_dynamic_update_slice_at_1088_positions_replays_exact_on_the_npu() {
    for kv_dtype in [DType::BF16, DType::F32] {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let kv_shape = vec![1, 2, 1088, 64];
        let upd_shape = vec![1, 2, 64, 64];
        let upd_numel: usize = upd_shape.iter().product();

        let b = Builder::for_tests();
        let state = b
            .state_input(
                "kv",
                TensorType::new(kv_shape.clone(), kv_dtype),
                StateRole::Positional { axis: 2 },
            )
            .unwrap();
        let upd = b
            .slot_named(Slot::Activation, "upd", TensorType::f32(upd_shape.clone()))
            .unwrap();
        let pos = b
            .slot_named(Slot::Activation, "pos", TensorType::new(vec![], DType::I32))
            .unwrap();
        let next = b.dynamic_update_slice_dyn(state, upd, pos, 2).unwrap();
        let graph = b
            .finish(Outputs::new(next).with_state(&[(state, next)]))
            .unwrap();

        let positions = [0i32, 512, 960, 1024];
        let steps: Vec<Vec<StepFixture>> = positions
            .iter()
            .enumerate()
            .map(|(step, &p)| {
                let vals: Vec<f32> = (0..upd_numel)
                    .map(|i| match (step, i % 64) {
                        (_, 0) => -0.0,
                        (_, 1) => f32::from_bits(0x3F80_8000),
                        (_, 2) => f32::from_bits(0x3F81_8000),
                        _ => ((step as f32) * 7.5) + ((i % 193) as f32) * 0.125 - 10.0,
                    })
                    .collect();
                vec![
                    StepFixture {
                        key: slot_key("upd"),
                        tensor: HostTensor::f32(upd_shape.clone(), vals),
                    },
                    StepFixture {
                        key: slot_key("pos"),
                        tensor: HostTensor::i32(vec![], vec![p]),
                    },
                ]
            })
            .collect();
        let fixture = Fixture {
            name: match kv_dtype {
                DType::BF16 => "axis_streamed_dus BF16 [1,2,1088,64]",
                DType::F32 => "axis_streamed_dus F32 [1,2,1088,64]",
                _ => unreachable!(),
            },
            graph,
            store: store(&[]),
            steps,
        };
        let program = compile_aie(&fixture, &target);
        let eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::DynamicUpdateSlice { .. }))
            .unwrap();
        assert!(matches!(
            program.kernel_choice(eqn),
            KernelChoice::Serialized {
                schedule: AieSchedule::Run(run),
                ..
            } if matches!(
                run.tiling,
                AieRunTiling::UpdateSlice {
                    chunk_axis,
                    runtime_index: true,
                    ..
                } if chunk_axis < 1088
            )
        ));
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .unwrap_or_else(|e| panic!("{}: run failed: {e}", fixture.name));
        for (step, got) in outputs.iter().enumerate() {
            let want = oracle(&fixture.steps[step]);
            assert_eq!(
                got.view().bytes(),
                want.view().bytes(),
                "{} step {step} (pos={}): bits differ from oracle",
                fixture.name,
                positions[step]
            );
        }
    }
}
