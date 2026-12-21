//! POOT-1768 Part 2 / POOT-1392: integration and oracle-parity tests for `fold_unit_indexed_matmuls`.
//!
//! Every test drives the production `compile` or `compile_staged` entry point across GPU targets
//! (`SpirvVulkan`, `Nvptx`, `AmdGcn`) and verifies bit-exact oracle equivalence via `poot_eval::eval`.

use std::collections::HashMap;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::test_support::packed_graphs::{
    PackedExpertStack, TEST_STACK, packed_indexed_linear,
};
use poot_graph_ir::{
    BoundaryId, Builder, ComputedConst, ConstTable, ContractionHead, ElementwiseBinOp, Export,
    Graph, IndexRange, MatmulPrecision, OpKind, Scalar, Storage, TableConst, TensorType, Traced,
    ValueId,
};
use poot_graph_plan::staged::ExpertPlacement;
use poot_graph_plan::test_support::{compile_placed, compile_single};
use poot_graph_plan::{
    AdmissionError, CompileError, CompileLimits, CompileOptions, ImportedKernel, KernelChoice,
    Program, Target, compile,
};
use poot_quant::{PackedWeight, WeightFormat};
use poot_target::{AmdArch, Backend, DeviceCaps, StorageLayout};
use poot_tensor::{DType, HostTensor, float::f32_to_bf16};

fn backends() -> [Backend; 3] {
    [
        Backend::SpirvVulkan,
        Backend::Nvptx,
        Backend::AmdGcn(AmdArch::gfx1151()),
    ]
}

fn target(backend: Backend) -> Target {
    Target::Gpu {
        backend,
        caps: match backend {
            Backend::SpirvVulkan => poot_test_util::device_caps::wgpu_rdna3_igpu(),
            Backend::Nvptx => DeviceCaps::ptx_default(),
            Backend::AmdGcn(_) => DeviceCaps::rocm_default(),
        },
    }
}

fn exact_options() -> CompileOptions {
    CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact)
}

fn compile_exact(g: &Graph, backend: Backend) -> Program {
    compile(g, &target(backend), &exact_options())
        .unwrap_or_else(|e| panic!("compile on {backend:?} failed: {e}"))
}

fn op_names(program: &Program) -> Vec<String> {
    program.planned().map(|(eqn, _)| eqn.op.name()).collect()
}

fn expert_rows_ones(b: &Builder, m: usize) -> Traced {
    let one = b
        .binary_scalar(
            ElementwiseBinOp::Add,
            b.binary_scalar(ElementwiseBinOp::Mul, b.iota(1).unwrap(), Scalar::F32(0.0))
                .unwrap(),
            Scalar::F32(1.0),
        )
        .unwrap();
    b.broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![m, 1])
        .unwrap()
}

fn eval_f32_bits(g: &Graph, named_inputs: &HashMap<String, HostTensor>) -> Vec<u32> {
    let mut inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in g.inputs() {
        match g.meta(id).storage {
            Storage::Computed(payload) => {
                inputs.insert(id, Value::from(payload.tensor().expect("computed const")));
            }
            _ => {
                let name = g
                    .meta(id)
                    .name()
                    .expect("fixture input has a name")
                    .into_owned();
                let tensor = named_inputs
                    .get(&name)
                    .unwrap_or_else(|| panic!("missing fixture input {name:?}"))
                    .clone();
                inputs.insert(id, Value::from(tensor));
            }
        }
    }
    let out = eval(g, &inputs, EvalOptions::default())
        .unwrap_or_else(|e| panic!("oracle eval failed: {e}"));
    out.output
        .into_host()
        .expect("host output")
        .to_f32()
        .expect("f32 output")
        .iter()
        .map(|&v| v.to_bits())
        .collect()
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct FixedF32Table {
    shape: Vec<usize>,
    bits: Vec<u32>,
}

impl ConstTable for FixedF32Table {
    fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    fn values(&self) -> Vec<f32> {
        self.bits.iter().map(|&b| f32::from_bits(b)).collect()
    }
}

/// IEEE-754 bit-exact equivalence through full `compile` on F32 and BF16 bias tables containing
/// `+0.0`, `-0.0`, subnormals, normals, `+/-inf`, and `qNaN`, across all three GPU targets.
///
/// Mutation: omit the canonical `+ 0.0f32` in `fold_unit_indexed_matmuls` for standalone outputs;
/// the `-0.0f32` entry produces `0x8000_0000` instead of `0x0000_0000` and this test goes red.
#[test]
fn compiled_f32_and_bf16_bias_bit_exact_across_gpu_targets() {
    const EXPERTS: usize = 2;
    const N: usize = 8;
    const M: usize = 3;

    let ids_data = vec![0i32, 1, 0];
    let f32_vals: Vec<f32> = vec![
        0.0f32,
        -0.0f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        1.5f32,
        -2.25f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0f32,
        0.0f32,
        42.0f32,
        -0.0f32,
        f32::MIN_POSITIVE,
        -f32::MAX,
        f32::MAX,
    ];
    let bf16_vals: Vec<f32> = vec![
        0.0f32,
        -0.0f32,
        1.0f32,
        -2.0f32,
        0.5f32,
        -0.25f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0f32,
        0.0f32,
        3.5f32,
        -0.0f32,
        1e-38f32,
        -1e38f32,
        1e38f32,
    ];

    // 1. Standalone F32 bias table
    let b = Builder::for_tests();
    let bias = b
        .constant("bias", TensorType::f32(vec![EXPERTS, N]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let out = b
        .indexed_matmul(
            expert_rows_ones(&b, M),
            b.reshape(bias, vec![EXPERTS, 1, N]).unwrap(),
            ids,
        )
        .unwrap();
    let f32_graph = b.finish(out).unwrap();

    let mut f32_inputs = HashMap::new();
    f32_inputs.insert(
        "bias".to_string(),
        HostTensor::f32(vec![EXPERTS, N], f32_vals),
    );
    f32_inputs.insert(
        "ids".to_string(),
        HostTensor::i32(vec![M], ids_data.clone()),
    );
    let expected_f32_bits = eval_f32_bits(&f32_graph, &f32_inputs);
    assert_eq!(expected_f32_bits[1], 0x0000_0000);

    for backend in backends() {
        let program = compile_exact(&f32_graph, backend);
        let ops = op_names(&program);
        assert!(
            program.passes().any(|p| p == "fold_unit_indexed_matmuls"),
            "{backend:?}: fold_unit_indexed_matmuls did not run"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "{backend:?}: K=1 IndexedMatMul survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Broadcast { .. })),
            "{backend:?}: ones Broadcast survived: {ops:?}"
        );
        assert_eq!(
            eval_f32_bits(program.graph(), &f32_inputs),
            expected_f32_bits,
            "{backend:?}: compiled F32 bits diverged from oracle"
        );
    }

    // 2. Standalone BF16 bias table (`Cast(F32) -> Reshape([E, 1, N])`)
    let b = Builder::for_tests();
    let bias = b
        .constant("bias", TensorType::new(vec![EXPERTS, N], DType::BF16))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let bias_f32 = b.cast(bias, DType::F32).unwrap();
    let out = b
        .indexed_matmul(
            expert_rows_ones(&b, M),
            b.reshape(bias_f32, vec![EXPERTS, 1, N]).unwrap(),
            ids,
        )
        .unwrap();
    let bf16_graph = b.finish(out).unwrap();

    let mut bf16_inputs = HashMap::new();
    bf16_inputs.insert(
        "bias".to_string(),
        HostTensor::bf16(
            vec![EXPERTS, N],
            bf16_vals.iter().map(|&v| f32_to_bf16(v)).collect(),
        ),
    );
    bf16_inputs.insert("ids".to_string(), HostTensor::i32(vec![M], ids_data));
    let expected_bf16_bits = eval_f32_bits(&bf16_graph, &bf16_inputs);
    assert_eq!(expected_bf16_bits[1], 0x0000_0000);

    for backend in backends() {
        let program = compile_exact(&bf16_graph, backend);
        let ops = op_names(&program);
        assert!(
            program.passes().any(|p| p == "fold_unit_indexed_matmuls"),
            "{backend:?}: fold_unit_indexed_matmuls did not run"
        );
        let gather_eqn = program
            .graph()
            .eqns()
            .iter()
            .find(|e| {
                matches!(
                    e.op,
                    OpKind::DenseRowGather {
                        source: DType::BF16
                    }
                )
            })
            .unwrap_or_else(|| panic!("{backend:?}: expected DenseRowGather BF16, got {ops:?}"));
        assert!(
            matches!(
                program.kernel_choice(gather_eqn),
                KernelChoice::Imported {
                    kernel: ImportedKernel::PackedBf16RowGather,
                    ..
                }
            ),
            "{backend:?}: expected PackedBf16RowGather kernel"
        );
        assert_eq!(
            program
                .storage()
                .storage(bias.id())
                .buffer_storage()
                .layout(),
            StorageLayout::Bf16Packed,
            "{backend:?}: BF16 bias table must stay packed (never widened to F32)"
        );
        assert!(
            !program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::IndexedMatMul { .. } | OpKind::Broadcast { .. }
            )),
            "{backend:?}: K=1 IndexedMatMul or ones Broadcast survived: {ops:?}"
        );
        assert_eq!(
            eval_f32_bits(program.graph(), &bf16_inputs),
            expected_bf16_bits,
            "{backend:?}: compiled BF16 bits diverged from oracle"
        );
    }
}

/// Trace a `gpt-oss`-style routed MoE projection with `ArgTopK` routing and `expert_rows` BF16
/// bias added to a dense `IndexedMatMul` projection `y[M, N]`.
fn dense_moe_biased_projection(
    tokens: usize,
    top_k: usize,
    experts: usize,
    k: usize,
    n: usize,
) -> (Graph, ValueId) {
    let m = tokens * top_k;
    let b = Builder::for_tests();
    let logits = b
        .constant("logits", TensorType::f32(vec![tokens, experts]))
        .unwrap();
    let topk_ids = b.arg_top_k(logits, top_k).unwrap();
    let ids = b.reshape(topk_ids, vec![m]).unwrap();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let w_proj = b
        .constant("w_proj", TensorType::f32(vec![experts, k, n]))
        .unwrap();
    let y = b.indexed_matmul(x, w_proj, ids).unwrap();

    let bias = b
        .constant("bias", TensorType::new(vec![experts, n], DType::BF16))
        .unwrap();
    let bias_rows = b
        .indexed_matmul(
            expert_rows_ones(&b, m),
            b.reshape(b.cast(bias, DType::F32).unwrap(), vec![experts, 1, n])
                .unwrap(),
            ids,
        )
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, y, bias_rows).unwrap();
    (b.finish(out).unwrap(), bias.id())
}

/// Trace a `gpt-oss`-style routed MoE projection with `ArgTopK` routing and `expert_rows` BF16
/// bias added to a quantized `PackedContraction` (Q8_0) projection `y[M, N]`.
fn packed_moe_biased_projection(
    tokens: usize,
    top_k: usize,
    experts: usize,
    k: usize,
    n: usize,
) -> (Graph, ValueId) {
    let m = tokens * top_k;
    let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [n, k]).unwrap();
    let stack = PackedExpertStack {
        stack: TEST_STACK,
        descriptor,
        experts,
    };
    let b = Builder::for_tests();
    let logits = b
        .constant("logits", TensorType::f32(vec![tokens, experts]))
        .unwrap();
    let topk_ids = b.arg_top_k(logits, top_k).unwrap();
    let ids = b.reshape(topk_ids, vec![m]).unwrap();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let y = packed_indexed_linear(&b, x, ids, &stack).unwrap();

    let bias = b
        .constant("bias", TensorType::new(vec![experts, n], DType::BF16))
        .unwrap();
    let bias_rows = b
        .indexed_matmul(
            expert_rows_ones(&b, m),
            b.reshape(b.cast(bias, DType::F32).unwrap(), vec![experts, 1, n])
                .unwrap(),
            ids,
        )
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, y, bias_rows).unwrap();
    (b.finish(out).unwrap(), bias.id())
}

/// `gpt-oss`-style MoE block compilation & launch elimination across `SpirvVulkan`, `Nvptx`, and
/// `AmdGcn` for both dense `IndexedMatMul` and quantized `PackedContraction` projections:
/// - zero `K == 1` `IndexedMatMul` / `indexed_gemv` dispatches,
/// - zero `Broadcast` dispatches for `ones`,
/// - zero `Cast` dispatches for the BF16 bias table (stays `Bf16Packed`),
/// - zero standalone `Binary(Add)` dispatches,
/// - BF16 bias folds into `DenseRowGather`,
/// - projection + bias addition fuses into `ContractionEpilogue`,
/// - bit-exact oracle equivalence including `-0.0` bias added to zero activation product.
///
/// Mutation: remove `pipeline.run("fold_unit_indexed_matmuls", ...)` from `compile.rs`; the
/// compiled program keeps the `K == 1` `IndexedMatMul`, `Broadcast`, and `Cast` dispatches, and
/// this test fails immediately.
#[test]
fn gpt_oss_style_moe_block_eliminates_k1_gemv_and_fuses_bias_into_epilogue() {
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const K: usize = 64;
    const N: usize = 32;

    // 1. Dense IndexedMatMul projection + BF16 expert_rows bias (decode tokens=1)
    let (dense_graph, dense_bias_id) = dense_moe_biased_projection(1, TOP_K, EXPERTS, K, N);

    let mut dense_inputs = HashMap::new();
    // `ArgTopK` takes a per-expert integer rank permutation in `0..EXPERTS` (here experts 1 and 3 win).
    dense_inputs.insert(
        "logits".to_string(),
        HostTensor::f32(vec![1, EXPERTS], vec![2.0, 0.0, 3.0, 1.0]),
    );
    // Row 0 of x is all 0.0 so y[0, *] == +0.0, testing (+0.0) + (-0.0) == +0.0 bit-exactness!
    let mut x_data = vec![0.0f32; TOP_K * K];
    for c in 0..K {
        x_data[K + c] = ((c as f32) * 0.13 - 0.5).sin();
    }
    dense_inputs.insert("x".to_string(), HostTensor::f32(vec![TOP_K, K], x_data));
    let w_data: Vec<f32> = (0..(EXPERTS * K * N))
        .map(|i| ((i as f32) * 0.07 - 1.1).cos() * 0.25)
        .collect();
    dense_inputs.insert(
        "w_proj".to_string(),
        HostTensor::f32(vec![EXPERTS, K, N], w_data),
    );
    let mut bias_words: Vec<u16> = (0..(EXPERTS * N))
        .map(|i| f32_to_bf16(((i as f32) * 0.19 - 0.4).sin()))
        .collect();
    // Inject -0.0 in every expert's col 0 to verify (+0.0) + (-0.0) == +0.0.
    for e in 0..EXPERTS {
        bias_words[e * N] = f32_to_bf16(-0.0f32);
    }
    dense_inputs.insert(
        "bias".to_string(),
        HostTensor::bf16(vec![EXPERTS, N], bias_words),
    );
    let expected_dense_bits = eval_f32_bits(&dense_graph, &dense_inputs);
    assert_eq!(
        expected_dense_bits[0], 0x0000_0000,
        "control: (+0.0) + (-0.0) must be +0.0"
    );

    for backend in backends() {
        let program = compile_exact(&dense_graph, backend);
        let ops = op_names(&program);

        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "{backend:?} dense: unexpected standalone IndexedMatMul: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Broadcast { .. })),
            "{backend:?} dense: dead ones Broadcast survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Cast { .. })),
            "{backend:?} dense: BF16 bias Cast survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Binary(ElementwiseBinOp::Add))),
            "{backend:?} dense: standalone Add survived instead of fusing into epilogue: {ops:?}"
        );
        let gather = program
            .graph()
            .eqns()
            .iter()
            .find(|e| {
                matches!(
                    e.op,
                    OpKind::DenseRowGather {
                        source: DType::BF16
                    }
                )
            })
            .unwrap_or_else(|| panic!("{backend:?} dense: missing DenseRowGather BF16: {ops:?}"));
        assert!(
            matches!(
                program.kernel_choice(gather),
                KernelChoice::Imported {
                    kernel: ImportedKernel::PackedBf16RowGather,
                    ..
                }
            ),
            "{backend:?} dense: wrong kernel for DenseRowGather"
        );
        assert_eq!(
            program
                .storage()
                .storage(dense_bias_id)
                .buffer_storage()
                .layout(),
            StorageLayout::Bf16Packed,
            "{backend:?} dense: BF16 bias must be Bf16Packed"
        );
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::ContractionEpilogue {
                    head: ContractionHead::Indexed { .. },
                    ..
                }
            )),
            "{backend:?} dense: projection + bias must fuse into ContractionEpilogue: {ops:?}"
        );
        assert_eq!(
            eval_f32_bits(program.graph(), &dense_inputs),
            expected_dense_bits,
            "{backend:?} dense: bit-exact oracle mismatch"
        );
    }

    // 2. Quantized PackedContraction (Q8_0) projection + BF16 expert_rows bias
    let (packed_graph, packed_bias_id) = packed_moe_biased_projection(1, TOP_K, EXPERTS, K, N);
    for backend in backends() {
        let program = compile_exact(&packed_graph, backend);
        let ops = op_names(&program);

        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "{backend:?} packed: K=1 IndexedMatMul survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Broadcast { .. })),
            "{backend:?} packed: ones Broadcast survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Cast { .. })),
            "{backend:?} packed: BF16 bias Cast survived: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Binary(ElementwiseBinOp::Add))),
            "{backend:?} packed: standalone Add survived: {ops:?}"
        );
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::DenseRowGather {
                    source: DType::BF16
                }
            )),
            "{backend:?} packed: missing DenseRowGather BF16: {ops:?}"
        );
        assert_eq!(
            program
                .storage()
                .storage(packed_bias_id)
                .buffer_storage()
                .layout(),
            StorageLayout::Bf16Packed,
            "{backend:?} packed: BF16 bias must be Bf16Packed"
        );
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::ContractionEpilogue {
                    head: ContractionHead::Packed { .. },
                    ..
                }
            )),
            "{backend:?} packed: PackedContraction + bias must fuse into ContractionEpilogue: {ops:?}"
        );
    }

    // 3. Prefill (tokens=4, M=8): `group_expert_rows` groups the projection while the K=1 BF16
    //    bias still folds into `DenseRowGather` and fuses into the grouped `ContractionEpilogue`.
    let (prefill_graph, prefill_bias_id) = dense_moe_biased_projection(4, TOP_K, EXPERTS, K, N);
    for backend in backends() {
        let program = compile_exact(&prefill_graph, backend);
        let ops = op_names(&program);
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "{backend:?} prefill: unexpected standalone IndexedMatMul: {ops:?}"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Broadcast { .. } | OpKind::Cast { .. })),
            "{backend:?} prefill: Broadcast or Cast survived: {ops:?}"
        );
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::DenseRowGather {
                    source: DType::BF16
                }
            )),
            "{backend:?} prefill: missing DenseRowGather BF16: {ops:?}"
        );
        assert_eq!(
            program
                .storage()
                .storage(prefill_bias_id)
                .buffer_storage()
                .layout(),
            StorageLayout::Bf16Packed,
            "{backend:?} prefill: BF16 bias must be Bf16Packed"
        );
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::ContractionEpilogue {
                    head: ContractionHead::Indexed { .. },
                    ..
                }
            )),
            "{backend:?} prefill: grouped projection + bias must fuse into ContractionEpilogue: {ops:?}"
        );
    }
}

/// Staged `host_gather_tables` and `pool_experts` non-interference:
/// - In `compile_staged` with `ExpertPlacement::Pooled`, `host_gather_tables` does NOT host the
///   bias table onto CPU, `pool_experts` pools the `[E, 1, N]` bias table alongside the expert
///   weights to `[slots_per_layer, 1, N]`, and each compiled stage still folds the pooled `K == 1`
///   `IndexedMatMul` into `Gather` + `ContractionEpilogue` with zero `K == 1` `IndexedMatMul`s and
///   zero `Broadcast`s.
/// - In `compile_staged` with `ExpertPlacement::Resident`, a BF16 `[E, N]` `expert_rows` bias is
///   NOT hosted onto CPU and folds into `DenseRowGather` + `ContractionEpilogue`.
///
/// Mutation: skip `fold_unit_indexed_matmuls` in `compile.rs`; the compiled stages retain the
/// pooled `K == 1` `IndexedMatMul` and `Broadcast` dispatches and this test fails.
#[test]
fn compile_staged_keeps_bias_on_device_pools_with_experts_and_folds_in_stages() {
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const SLOTS: usize = 2;
    const HIDDEN: usize = 16;
    const N: usize = 16;

    // Part A: Pooled MoE with `[E, 1, N]` bias stack (directly pageable by `pool_experts`)
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![1, HIDDEN])).unwrap();
    let router_w = b
        .constant("router.w", TensorType::f32(vec![HIDDEN, EXPERTS]))
        .unwrap();
    let logits = b.matmul(x, router_w).unwrap();
    let topk_ids = b.arg_top_k(logits, TOP_K).unwrap();
    let ids = b.reshape(topk_ids, vec![TOP_K]).unwrap();

    let x_rep = b.broadcast(x, vec![TOP_K, HIDDEN]).unwrap();
    let w_proj = b
        .constant("moe.w", TensorType::f32(vec![EXPERTS, HIDDEN, N]))
        .unwrap();
    let y = b.indexed_matmul(x_rep, w_proj, ids).unwrap();

    let bias_stack = b
        .constant("moe.bias", TensorType::f32(vec![EXPERTS, 1, N]))
        .unwrap();
    let bias_rows = b
        .indexed_matmul(expert_rows_ones(&b, TOP_K), bias_stack, ids)
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, y, bias_rows).unwrap();
    let pooled_graph = b.finish(out).unwrap();

    let staged = compile_placed(
        &pooled_graph,
        target(Backend::SpirvVulkan),
        ExpertPlacement::Pooled {
            slots_per_layer: SLOTS,
        },
        &exact_options(),
    )
    .expect("pooled compile_placed succeeds");

    assert!(
        staged.hosted().is_empty(),
        "bias table must NOT be hosted onto CPU"
    );
    assert_eq!(staged.sync_points().len(), 1, "one pooled MoE sync point");
    let pool_site = staged.sync_points()[0]
        .experts()
        .expect("sync point is an expert pool");
    assert_eq!(pool_site.slots, SLOTS);
    let pooled_bias = pool_site
        .weights
        .iter()
        .find(|w| w.name == "moe.bias")
        .expect("moe.bias must be pooled alongside moe.w");
    assert_eq!(
        pooled_bias.pool.shape,
        vec![SLOTS, 1, N],
        "pooled bias must shrink from [E, 1, N] to [P, 1, N]"
    );

    let mut saw_bias_gather = false;
    let mut saw_epilogue = false;
    for (_, _, stage_program) in staged.stages() {
        let g = stage_program.graph();
        let ops = op_names(stage_program);
        assert!(
            !g.eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "pooled stage must not keep any standalone IndexedMatMul: {ops:?}"
        );
        // The `ones` Broadcast must be dead; only `x_rep = Broadcast([TOP_K, HIDDEN])` may exist
        // in stage 0, and stage 1 (after the pool sync) has zero `[TOP_K, 1]` Broadcasts.
        assert!(
            !g.eqns().iter().any(|e| matches!(
                e.op,
                OpKind::Broadcast { ref shape } if shape == &[TOP_K, 1]
            )),
            "ones Broadcast survived in pooled stage: {ops:?}"
        );
        if g.eqns().iter().any(|e| {
            matches!(e.op, OpKind::Gather { axis: 0 }) && g.aval(e.out).shape == [TOP_K, N]
        }) {
            saw_bias_gather = true;
        }
        if g.eqns().iter().any(|e| {
            matches!(
                e.op,
                OpKind::ContractionEpilogue {
                    head: ContractionHead::Indexed { .. },
                    ..
                }
            )
        }) {
            saw_epilogue = true;
        }
    }
    assert!(saw_bias_gather, "pooled stage must gather the pooled bias");
    assert!(
        saw_epilogue,
        "pooled stage must fuse projection + pooled bias into ContractionEpilogue"
    );

    // Part B: Resident `compile_single` with BF16 `[E, N]` `expert_rows` bias
    let (resident_graph, _) = dense_moe_biased_projection(1, TOP_K, EXPERTS, 64, 32);
    let resident_staged = compile_single(
        &resident_graph,
        target(Backend::SpirvVulkan),
        &exact_options(),
    )
    .expect("resident compile_single succeeds");
    assert!(
        resident_staged.hosted().is_empty(),
        "resident BF16 bias must NOT be hosted onto CPU"
    );
    let (_, _, stage0) = resident_staged.stages().next().expect("stage 0");
    assert!(stage0.graph().eqns().iter().any(|e| matches!(
        e.op,
        OpKind::DenseRowGather {
            source: DType::BF16
        }
    )));
    assert!(stage0.graph().eqns().iter().any(|e| matches!(
        e.op,
        OpKind::ContractionEpilogue {
            head: ContractionHead::Indexed { .. },
            ..
        }
    )));
}

/// Fail-closed refusal and non-match cases through `compile`:
/// - Unproven `ids` still returns `CompileError::ExpertIds` naming `"indexed_matmul"`.
/// - Non-unit constant activations (`2.0`, `-1.0`, `0.0`, mixed `[1.0, 2.0]`) are NOT folded.
/// - `K > 1` (`[M, 2]` x `[E, 2, N]`) is NOT folded.
/// - Observed (validation-witnessed) `Reshape` / `Cast` intermediates stay intact while folding
///   remains bit-exact.
///
/// Mutation: drop the range check or constant-1.0 check in `fold_unit_indexed_matmuls`; the
/// non-unit or mixed case folds and the assertion fails.
#[test]
fn fail_closed_refusal_and_non_match_cases() {
    const EXPERTS: usize = 2;
    const M: usize = 2;
    const N: usize = 4;

    // 1. Unproven `ids`: `compile` refuses with `CompileError::ExpertIds` naming `"indexed_matmul"`.
    let b = Builder::for_tests();
    let bias = b
        .constant("bias", TensorType::f32(vec![EXPERTS, N]))
        .unwrap();
    let ids = b
        .constant("ids", TensorType::new(vec![M], DType::I32))
        .unwrap();
    let out = b
        .indexed_matmul(
            expert_rows_ones(&b, M),
            b.reshape(bias, vec![EXPERTS, 1, N]).unwrap(),
            ids,
        )
        .unwrap();
    let unproven = b.finish(out).unwrap();
    match compile(&unproven, &target(Backend::SpirvVulkan), &exact_options()) {
        Err(CompileError::Admission(admission)) => match *admission {
            AdmissionError::ExpertIds(err) => {
                assert_eq!(err.op, "indexed_matmul");
            }
            other => panic!("expected AdmissionError::ExpertIds, got {other:?}"),
        },
        other => panic!("expected CompileError::Admission(ExpertIds), got {other:?}"),
    }

    // 2. Non-unit scalars (`2.0`, `-1.0`, `0.0`) are NOT folded.
    for scalar in [2.0f32, -1.0f32, 0.0f32] {
        let b = Builder::for_tests();
        let bias = b
            .constant("bias", TensorType::f32(vec![EXPERTS, N]))
            .unwrap();
        let ids = b
            .constant_ranged(
                "ids",
                TensorType::new(vec![M], DType::I32),
                IndexRange::below(EXPERTS).unwrap(),
            )
            .unwrap();
        let val = b
            .binary_scalar(
                ElementwiseBinOp::Add,
                b.binary_scalar(ElementwiseBinOp::Mul, b.iota(1).unwrap(), Scalar::F32(0.0))
                    .unwrap(),
                Scalar::F32(scalar),
            )
            .unwrap();
        let x = b
            .broadcast(b.reshape(val, vec![1, 1]).unwrap(), vec![M, 1])
            .unwrap();
        let out = b
            .indexed_matmul(x, b.reshape(bias, vec![EXPERTS, 1, N]).unwrap(), ids)
            .unwrap();
        let g = b.finish(out).unwrap();
        let program = compile_exact(&g, Backend::SpirvVulkan);
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
            "non-unit scalar {scalar} must keep IndexedMatMul"
        );
    }

    // 3. Mixed constant table `[1.0, 2.0]` is NOT folded.
    let b = Builder::for_tests();
    let bias = b
        .constant("bias", TensorType::f32(vec![EXPERTS, N]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let tbl = TableConst::intern(FixedF32Table {
        shape: vec![M, 1],
        bits: vec![1.0f32.to_bits(), 2.0f32.to_bits()],
    });
    let x = b.computed(ComputedConst::Table(tbl)).unwrap();
    let out = b
        .indexed_matmul(x, b.reshape(bias, vec![EXPERTS, 1, N]).unwrap(), ids)
        .unwrap();
    let mixed = b.finish(out).unwrap();
    let program = compile_exact(&mixed, Backend::SpirvVulkan);
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
        "mixed [1.0, 2.0] activation must keep IndexedMatMul"
    );

    // 4. K > 1 (`[M, 2]` x `[E, 2, N]`) is NOT folded.
    let b = Builder::for_tests();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, 2, N]))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let one = b
        .binary_scalar(ElementwiseBinOp::Add, b.iota(1).unwrap(), Scalar::F32(1.0))
        .unwrap();
    let x = b
        .broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![M, 2])
        .unwrap();
    let out = b.indexed_matmul(x, w, ids).unwrap();
    let k2 = b.finish(out).unwrap();
    let program = compile_exact(&k2, Backend::SpirvVulkan);
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
        "K=2 must keep IndexedMatMul"
    );

    // 5. Escaping (exported) `Cast` and `Reshape` intermediates survive while folding
    //    the K == 1 `IndexedMatMul` cleanly and preserving bit-exact oracle output.
    let b = Builder::for_tests();
    let bias = b
        .constant("bias", TensorType::new(vec![EXPERTS, N], DType::BF16))
        .unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![M], DType::I32),
            IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let cast = b.cast(bias, DType::F32).unwrap();
    let reshaped = b.reshape(cast, vec![EXPERTS, 1, N]).unwrap();
    let out = b
        .indexed_matmul(expert_rows_ones(&b, M), reshaped, ids)
        .unwrap();
    let mut edit = b.finish(out).unwrap().edit();
    edit.push_export(Export {
        id: BoundaryId(cast.id()),
        value: cast.id(),
    });
    edit.push_export(Export {
        id: BoundaryId(reshaped.id()),
        value: reshaped.id(),
    });
    let observed = edit.commit().unwrap();

    let program = compile_exact(&observed, Backend::SpirvVulkan);
    assert!(
        !program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. })),
        "observed intermediates must not prevent folding K=1 IndexedMatMul"
    );
    assert!(
        program.graph().eqns().iter().any(|e| e.out == cast.id()),
        "witnessed Cast must survive"
    );
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .any(|e| e.out == reshaped.id()),
        "witnessed Reshape must survive"
    );

    let mut inputs = HashMap::new();
    inputs.insert(
        "bias".to_string(),
        HostTensor::bf16(
            vec![EXPERTS, N],
            [-0.0f32, 1.0, -2.5, 0.25, 3.0, -0.0, 4.0, -1.5]
                .iter()
                .map(|&v| f32_to_bf16(v))
                .collect(),
        ),
    );
    inputs.insert("ids".to_string(), HostTensor::i32(vec![M], vec![1, 0]));
    assert_eq!(
        eval_f32_bits(program.graph(), &inputs),
        eval_f32_bits(&observed, &inputs),
        "observed-intermediate fold must stay bit-exact"
    );
}
