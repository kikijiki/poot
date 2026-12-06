//! Unit tests for generalized 3D-grid, 4-streaming-mode, and multi-invocation AIE contraction lowering
//! (POOT-1725): verifies all representative Qwen2.5-0.5B shapes plan, package, and pass every XDNA2 limit.

use poot_graph_ir::{Builder, MatmulPrecision, OperandPrecision, Slot, TensorType};
use poot_graph_plan::{CompileLimits, CompileOptions, NpuTarget, Target, compile};
use poot_kernelgen::{AieMultiply, ContractionTiling, FragmentOperand};
use poot_target::aie::RegionLimits;
use poot_target::{AieCaps, AieTargetId, Queried};
use poot_tensor::DType;

use crate::npu_lowering;
use crate::xdna_lowering::{aie_region_recipe, region_chunks, region_link, validate_region_recipe};

use super::choose_tiling;

/// Measured XDNA2 limits (`TILE_LOCAL_BYTES = 64_512`, `HOST_BINDINGS = 5`, `REGION_LIMITS`).
fn xdna2_caps() -> AieCaps {
    AieCaps {
        target: AieTargetId::Xdna2,
        tile_local_bytes: Queried::Known(64_512),
        host_bindings: Queried::Known(5),
        instruction_bytes: Queried::Known(1 << 20),
        memory_budget_bytes: Queried::Known(u64::MAX),
        region: RegionLimits {
            compute_tiles: Queried::Known(32),
            tile_input_channels: Queried::Known(2),
            tile_output_channels: Queried::Known(2),
            host_input_streams: Queried::Known(16),
            host_output_streams: Queried::Known(16),
            shim_transfer_loops: Queried::Known(4),
            shim_four_loop_repeats: Queried::Known(64),
            shim_loop_elements: Queried::Known(1023),
            shim_stride_elements: Queried::Known(1 << 20),
            core_work_per_run: Queried::Known(12_000_000),
        },
        step_widths: poot_target::StepWidths::NONE,
        matrix_units: AieTargetId::Xdna2.matrix_units(),
    }
}

/// Every representative Qwen2.5-0.5B contraction shape plans and passes full link-recipe validation against
/// XDNA2's measured limits (`TILE_LOCAL_BYTES`, `REGION_LIMITS`, `core_work_per_run = 12M`), both as
/// untransposed `MatMul` and as transposed `DenseContraction`.
#[test]
fn qwen2_model_shapes_plan_and_validate_against_xdna2_limits() {
    use FragmentOperand::{Bf16, F32};
    let caps = xdna2_caps();
    let cases: &[(&str, [usize; 4], AieMultiply)] = &[
        // K/V projection [1, 64, 896] x [896, 128] and [128, 896]^T
        (
            "kv_matmul",
            [1, 64, 896, 128],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "kv_dense_narrow",
            [1, 64, 896, 128],
            AieMultiply::Bf16FragmentsTransposed {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        // Q/O projection [1, 64, 896] x [896, 896] and [896, 896]^T
        (
            "qo_matmul",
            [1, 64, 896, 896],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "qo_dense_narrow",
            [1, 64, 896, 896],
            AieMultiply::Bf16FragmentsTransposed {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        // FFN gate/up [1, 64, 896] x [896, 4864] and [4864, 896]^T
        (
            "ffn_gate_up_matmul",
            [1, 64, 896, 4864],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "ffn_gate_up_dense",
            [1, 64, 896, 4864],
            AieMultiply::Bf16FragmentsTransposed {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        // FFN down [1, 64, 4864] x [4864, 896] and [896, 4864]^T
        (
            "ffn_down_matmul",
            [1, 64, 4864, 896],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "ffn_down_dense",
            [1, 64, 4864, 896],
            AieMultiply::Bf16FragmentsTransposed {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        // Vocab head M=1 [1, 1, 896] x [896, 151936] and [151936, 896]^T (Narrow & Exact)
        (
            "vocab_matmul",
            [1, 1, 896, 151_936],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "vocab_dense_narrow",
            [1, 1, 896, 151_936],
            AieMultiply::Bf16FragmentsTransposed {
                a: F32,
                b: Bf16,
                out: F32,
            },
        ),
        (
            "vocab_dense_exact",
            [1, 1, 896, 151_936],
            AieMultiply::ScalarTransposed { b: Bf16 },
        ),
        // Batched runtime F32 attention: Q @ K^T [1, 14, 64, 64] x [1, 14, 64, 256]
        (
            "attn_qkt_narrow",
            [14, 64, 64, 256],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: F32,
                out: F32,
            },
        ),
        ("attn_qkt_exact", [14, 64, 64, 256], AieMultiply::ScalarF32),
        // Batched runtime F32 attention: probs @ V [1, 14, 64, 256] x [1, 14, 256, 64]
        (
            "attn_pv_narrow",
            [14, 64, 256, 64],
            AieMultiply::Bf16Fragments {
                a: F32,
                b: F32,
                out: F32,
            },
        ),
        ("attn_pv_exact", [14, 64, 256, 64], AieMultiply::ScalarF32),
    ];

    for &(name, extents, multiply) in cases {
        let tiling = choose_tiling(extents, multiply, AieTargetId::Xdna2, &caps)
            .unwrap_or_else(|err| panic!("{name} ({extents:?}, {multiply:?}) refused: {err:?}"));
        let abi = super::contraction_chunk_abi(tiling, multiply).unwrap();
        let recipe =
            super::contraction_recipe(tiling, multiply, abi, [0, 1, 2], AieTargetId::Xdna2)
                .unwrap();
        validate_region_recipe(&recipe, &caps)
            .unwrap_or_else(|err| panic!("{name}: recipe failed validation: {err:?}"));
        assert!(
            super::core_work(tiling) <= 12_000_000,
            "{name}: core work {} exceeds 12M",
            super::core_work(tiling)
        );
    }
}

/// Compiling full rank-3 / rank-4 / M=1 graphs through `poot-graph-plan::compile` produces valid AIE region
/// recipes, tile bodies, and chunk metadata (when `invocations > 1`).
#[test]
fn rank_3_rank_4_and_vocab_graphs_compile_and_link_recipes() {
    let caps = xdna2_caps();
    let target = Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps,
    });
    let opts = |policy| {
        CompileOptions {
            npu: Some(npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        }
        .with_matmul_precision(policy)
    };

    // 1. 3D BF16 vocab head [1, 1, 896] x [896, 151936] -> chunked with inv_n == 2.
    let vocab_graph = {
        let b = Builder::for_tests();
        let a = b
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::new(vec![1, 1, 896], DType::F32),
            )
            .unwrap();
        let w = b
            .constant("w", TensorType::new(vec![896, 151_936], DType::BF16))
            .unwrap();
        let out = b.matmul(a, w).unwrap();
        b.finish(out).unwrap()
    };
    let prog = compile(&vocab_graph, &target, &opts(MatmulPrecision::DEFAULT)).unwrap();
    assert_eq!(prog.regions().len(), 1);
    let region = &prog.regions()[0];
    let (recipe, programs) = region_link(&prog, region).unwrap();
    validate_region_recipe(&recipe, &caps).unwrap();
    assert_eq!(programs.len(), recipe.tiles().len());
    let chunks = region_chunks(&prog, region).expect("vocab head splits across invocations");
    assert_eq!(chunks.batch(), 1);
    assert_eq!(chunks.m(), 1);
    assert_eq!(chunks.k(), 896);
    assert_eq!(chunks.n(), 151_936);
    assert!(chunks.invocations() >= 2);
    assert!(!chunks.b_transposed());

    // 2. 4D batched runtime F32 attention Q @ K^T [1, 14, 64, 64] x [1, 14, 64, 256] (both Narrow and Exact).
    let qkt_graph = {
        let b = Builder::for_tests();
        let q = b
            .slot_named(
                Slot::Activation,
                "q",
                TensorType::new(vec![1, 14, 64, 64], DType::F32),
            )
            .unwrap();
        let k = b
            .slot_named(
                Slot::Activation,
                "k",
                TensorType::new(vec![1, 14, 64, 256], DType::F32),
            )
            .unwrap();
        let out = b.matmul(q, k).unwrap();
        b.finish(out).unwrap()
    };
    for policy in [MatmulPrecision::DEFAULT, MatmulPrecision::Exact] {
        let prog = compile(&qkt_graph, &target, &opts(policy)).unwrap();
        assert_eq!(prog.regions().len(), 1);
        let region = &prog.regions()[0];
        let recipe =
            aie_region_recipe(prog.graph(), prog.plans(), region, AieTargetId::Xdna2).unwrap();
        validate_region_recipe(&recipe, &caps).unwrap();
        let eq = &prog.graph().eqns()[0];
        if policy == MatmulPrecision::Exact {
            assert_eq!(eq.op.operand_precision(), Some(OperandPrecision::Exact));
        }
    }

    // 3. 3D transposed FFN gate/up [1, 64, 896] x Transpose([4864, 896]) folds into DenseContraction.
    let ffn_graph = {
        let b = Builder::for_tests();
        let x = b
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::new(vec![1, 64, 896], DType::F32),
            )
            .unwrap();
        let w = b
            .constant("w", TensorType::new(vec![4864, 896], DType::BF16))
            .unwrap();
        let wt = b.transpose(w, vec![1, 0]).unwrap();
        let out = b.matmul(x, wt).unwrap();
        b.finish(out).unwrap()
    };
    let prog = compile(&ffn_graph, &target, &opts(MatmulPrecision::DEFAULT)).unwrap();
    assert_eq!(
        prog.graph().eqns().len(),
        1,
        "Transpose should fold into DenseContraction"
    );
    assert_eq!(prog.regions().len(), 1);
    let chunks = region_chunks(&prog, &prog.regions()[0]).expect("FFN gate/up is chunked");
    assert!(chunks.b_transposed());
    assert!(chunks.invocations() > 1);
}

/// Verify `ContractionTiling::with_grid` enforces its divisibility, single-streaming-axis, and
/// `inv_m == 1 || chunk_b == 1` invariants.
#[test]
fn contraction_tiling_with_grid_enforces_invariants() {
    // Two simultaneous streaming axes (m_steps > 1 and k_steps > 1) are rejected.
    assert!(ContractionTiling::with_grid([1, 8, 16, 8], [1, 1, 1], [1, 1, 1], [2, 1, 2]).is_none());
    // Mode B (b_per_tile = 2) combined with k_steps = 2 is rejected.
    assert!(ContractionTiling::with_grid([2, 8, 16, 8], [1, 1, 1], [1, 1, 1], [1, 1, 2]).is_none());
    // inv_m > 1 with chunk_b > 1 (batch = 4, inv_b = 2 => chunk_b = 2) is rejected.
    assert!(ContractionTiling::with_grid([4, 8, 16, 8], [2, 2, 1], [1, 1, 1], [1, 1, 1]).is_none());
    // inv_m > 1 with chunk_b == 1 (batch = 4, inv_b = 4 => chunk_b = 1) is accepted!
    let valid = ContractionTiling::with_grid([4, 8, 16, 8], [4, 2, 1], [1, 1, 1], [1, 1, 1])
        .expect("chunk_b == 1 allows inv_m > 1");
    assert_eq!(valid.invocations(), 8);
    assert_eq!(valid.chunk_b(), 1);
    assert_eq!(valid.chunk_m(), 4);
}
