//! SC-001: the parity table (`poot-executor-parity`, Card 546a) and the backend-neutral executor-coverage
//! rows run on raw Vulkan through the executor contract, and every replayed step (the record-then-replay
//! step and every later pure-replay step, including a repeat of the first step's inputs) matches the CPU
//! oracle within tolerance (ADR-0101 tier 2). Mutation (SC-001): the caps the device reports must be the
//! physical device's; `large_grid.rs` is the row that turns red when they are not.
//!
//! The rows are the ROCm lane's (`poot-rocm-device/tests/parity.rs`, `executor_coverage.rs`) minus the ones
//! that name AMD matrix hardware (WMMA bf16) or load a real checkpoint (the Qwen2.5-0.5B row is the
//! poot-llm `vulkan_generate.rs` ignored row on this backend). The kernels and planner paths these rows guard are
//! backend-neutral; each row's own mutation was recorded by the card that added it and is not repeated here.

use std::collections::HashMap;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_eval::{EvalOptions, Value, eval};
use poot_executor::{Device, Engine, Executor};
use poot_executor_parity::Fixture;
use poot_graph_plan::Target;
use poot_kernel_ir::Body;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::HostTensor;
use poot_vulkan_device::VulkanDevice;

/// The raw-Vulkan executor and the target it compiles for, or `None` (a skip) without a device.
fn vulkan() -> Option<(Box<dyn Executor>, Target)> {
    let device = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new())?;
    let target = device.target();
    Some((Box::new(Engine::new(device)), target))
}

/// Run `fixture` through the parity runner against the oracle's per-step expectation.
fn assert_matches_oracle(exec: &mut dyn Executor, target: Target, fixture: &Fixture) {
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    poot_executor_parity::run_parity(exec, target, fixture, &mut oracle)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The kernel bodies `fixture`'s program dispatches for `target`, each with its total thread grid.
fn dispatched_bodies(fixture: &Fixture, target: Target) -> Vec<(Body, [u32; 3])> {
    poot_executor_parity::staged(fixture, target)
        .stages()
        .flat_map(|(_, _, program)| {
            program
                .planned()
                .filter_map(|(_, plan)| {
                    plan.single()
                        .map(|dispatch| (dispatch.body().clone(), dispatch.launch().grid))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Card 645 SC-001: `matmul(x, transpose(w))` over an F32 `[N, K]` weight, at `M = 1` (the decode GEMV), `4` and `33`
/// (the tiled GEMM), compiled for raw Vulkan matches `eval(g)` of the traced graph, within the parity tolerance
/// (ADR-0101 tier 2), at every replayed step. The oracle evaluates the `Transpose` + `MatMul` the tracer
/// emitted; the device runs the `DenseContraction` the fold made of it, reading the weight as stored.
/// Mutation: in the dense Gemv body (`dense_contraction`) read the weight as `[K, N]`; the `M = 1` row goes red.
#[test]
fn checkpoint_orientation_projection_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::checkpoint_projection_fixtures() {
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// POOT-1430: the checkpoint-orientation projections (f32, f16 and bf16 weights, at `M = 1`, `4` and `33`) and every
/// packed linear and indexed packed expert contraction, compiled
/// for vulkan under the `Narrow` policy, match the CPU oracle of the declared semantics: the
/// register-tiled and decode GEMV bodies read their operands as the pass declared. Mutation: in `stage_activation`
/// (`contraction/tiled.rs`) stage
/// the activation unrounded; every `Narrow` row goes red.
#[test]
fn narrowed_projections_match_the_declared_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let mut fixtures = poot_executor_parity::checkpoint_projection_fixtures();
    fixtures.extend(poot_executor_parity::checkpoint_projection_f16_fixtures());
    fixtures.extend(poot_executor_parity::checkpoint_projection_bf16_fixtures());
    fixtures.extend(poot_executor_parity::packed::packed_linear_fixtures());
    // The packed expert fixtures are decode-sized indexed contractions (per-row ids, the Gemv rows): no matrix-unit
    // schedule exists for them, so a declared narrowing is refused; their exact numerics have their own row.
    let policy = poot_graph_ir::MatmulPrecision::Narrow;
    poot_executor_parity::precision::run_parity_declared(
        exec.as_mut(),
        t,
        &fixtures,
        poot_executor_parity::Policy::declared(policy),
    )
    .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
}

/// POOT-1535: a narrowed contraction rounds its BF16 checkpoint weight in staging, on vulkan. A BF16 projection whose
/// weights span f16's subnormals and normals (scaled to O(1) so the rounding shows), and a tied language-model step (a
/// projection and a head over BF16 tables) at one row (the decode GEMV) and at 64 (the tiled schedules), compiled
/// with the narrowing declared, match the CPU oracle of the declared graph: the weight the device stages is the one
/// the oracle rounds, whichever schedule reads it.
/// Mutation: in `walk::evaluate_bf16_weight_matmul` (poot-eval) read the weight unrounded; the oracle skips the weight's
/// rounding and the subnormal fixture goes red.
#[test]
fn a_narrowed_bf16_weight_matches_the_declared_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let mut fixtures = vec![poot_executor_parity::precision::narrowed_bf16_weight_fixture()];
    fixtures.extend(poot_executor_parity::precision::checkpoint_format_lm_fixtures());
    poot_executor_parity::precision::run_parity_declared(
        exec.as_mut(),
        t,
        &fixtures,
        poot_executor_parity::Policy::declared(poot_graph_ir::MatmulPrecision::Narrow),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1430 and POOT-1476: an attention that declares `Narrow` over an f16 KV cache as a 160-row causal prefill
/// matches the CPU oracle on vulkan: Q, K, V and the probabilities are read as declared by the fragment schedule the
/// planner picks. Mutation: in `narrowed` return the value unrounded; the narrow rows go red.
#[test]
fn declared_attention_precision_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    // The 160-row fixture must run on the matrix unit, not the register tiles, with its Q fragments held in
    // registers across the key loop (POOT-1447): the parity below checks that body.
    let micro = poot_executor_parity::precision::planned_fragment_attention(
        exec.as_ref(),
        t,
        poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(
        matches!(
            micro,
            poot_kernelgen::AttentionMicro::Fragment {
                layout: poot_target::FragmentLayout::Opaque,
                q: poot_kernelgen::QOperand::Held,
                ..
            }
        ),
        "{micro:?}"
    );
    let precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16);
    poot_executor_parity::precision::run_parity_declared(
        exec.as_mut(),
        t,
        &poot_executor_parity::precision::attention_fixtures(precision),
        poot_graph_ir::MatmulPrecision::Exact,
    )
    .unwrap_or_else(|e| panic!("{precision}: {e}"));
}

/// Card 736: the ALiBi attention BLOOM and MPT trace (`alibi_mask_from_pos` over a
/// the `AlibiSlopes` constant of 6 heads, decode at three positions and a 4-token prefill), compiled for
/// raw Vulkan, matches `eval(g)` at every replayed step (ADR-0101 tier 1) AND an f64 reference that writes the
/// published slopes out as literals (tier 2), so a slope formula both the oracle and the device read from
/// the same constant cannot hide. Mutation: in `AlibiSlopes`'s `values` (poot-blocks) return zero slopes (or drop the
/// odd-index series of the second half); the reference comparison goes red.
#[test]
fn alibi_slopes_attention_matches_the_oracle_and_the_reference_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::alibi::alibi_slopes_fixtures() {
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
        let outputs = poot_executor_parity::run_outputs(exec.as_mut(), t, fixture)
            .unwrap_or_else(|e| panic!("{e}"));
        poot_executor_parity::alibi::assert_matches_alibi_reference(fixture, &outputs);
    }
}

/// Card 1007 acceptance row 1: `matmul(x, transpose(w))` over an F16 `[N, K]` const, at `M = 1` (the decode GEMV),
/// `4` and `33` (the tiled GEMM), compiled for raw Vulkan: the program
/// holds one `DenseContraction` and no `Transpose`, and every replayed step matches `eval(g)` of the traced graph
/// within the parity tolerance (ADR-0101 tier 2). The weight lives on the device as packed binary16 words.
/// Mutation: make `fold_dense_contractions` skip an F16 weight; a `Transpose` is planned and this row goes
/// red.
#[test]
fn f16_checkpoint_orientation_projection_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::checkpoint_projection_f16_fixtures() {
        poot_executor_parity::assert_one_dense_contraction(fixture, t);
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// POOT-1033: `Select` is a bitwise select. An F32 select (standalone, and inside a fused float region) over
/// poisoned branches and an I32 select over nonzero condition words each equal the hand-written select words
/// and the oracle's, bit for bit: a NaN or an infinity in the unselected branch stays out, and a NaN payload,
/// an infinity or `-0.0` in the selected one passes through.
/// Mutation: emit the arithmetic form `if_false + cond * (if_true - if_false)` in `emit_select`
/// (`poot-kernelgen`'s `fused/integer.rs`), with a fresh `POOT_KERNEL_CACHE_DIR`; every row goes red.
#[test]
fn select_is_bitwise_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::select::assert_select_is_bitwise(exec.as_mut(), t);
}

/// Card 1011: a BF16 const cast to F32 is read from its packed `u32` lanes by the imported
/// `packed_bf16_to_f32` body. Four cases (five elements ending in a half-used lane, and three single
/// elements) carry a quiet NaN payload, a negative NaN payload and a subnormal; every device word equals the
/// oracle's and the BF16 widening's, bit for bit.
/// Mutation: delete the `i / 2 < words.len()` tail guard in `packed_bf16_to_f32.rs` (and regenerate the
/// asset with a fresh `POOT_KERNEL_CACHE_DIR`), or change its shift; this row goes red.
#[test]
fn bf16_const_cast_is_bit_exact_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::bf16_cast::bf16_const_cast_fixtures() {
        poot_executor_parity::bf16_cast::assert_one_packed_cast(fixture, t);
        let oracle = oracle_for(&fixture.graph, &fixture.store)(&fixture.steps[0]);
        let got = poot_executor_parity::run_outputs(exec.as_mut(), t, fixture)
            .unwrap_or_else(|e| panic!("{e}"));
        poot_executor_parity::bf16_cast::assert_bit_exact(fixture, &got[0], &oracle);
    }
}

/// `ArgTopK` over a partial last workgroup: `l = 3, e = 16, k = 4` (12 output lanes) and `17 x 16, k = 4` (a
/// full 64-lane workgroup and a 4-lane tail whose lanes are the last row's outputs, that row ranking its last
/// expert first). Each case equals the oracle at every step and the ids derived by inverting the rank
/// permutation directly, so a lost tail winner cannot hide behind an oracle that shares the fault.
#[test]
fn arg_top_k_over_a_partial_last_workgroup_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::routing::arg_top_k_tail_cases() {
        let name = case.fixture.name;
        let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &case.fixture)
            .unwrap_or_else(|e| panic!("{e}"));
        for (step, got) in outputs.iter().enumerate() {
            assert_eq!(
                got.as_i32().expect("ids are I32"),
                case.expected.as_slice(),
                "{name} step {step}: ids differ from the rank permutation's inverse"
            );
        }
        assert_matches_oracle(exec.as_mut(), target, &case.fixture);
    }
}

/// Router scores with ties (all equal, a tie at the top-k cut, split maxima, signed zeros, `k = 1`, `k = experts`,
/// and four rows with different ties) go through the stable descending rank, `ArgTopK`, the keep mask and the
/// gate on the device. The device's selected experts equal a stable descending sort's (tied experts lowest
/// index first, in that order), computed here without the oracle, and the whole `[ids, mask, gate]` row equals
/// the oracle's.
#[test]
fn tied_moe_routing_picks_the_lowest_index_first_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::routing::tie_cases() {
        let name = case.fixture.name;
        let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &case.fixture)
            .unwrap_or_else(|e| panic!("{e}"));
        let k = case.k;
        for (step, got) in outputs.iter().enumerate() {
            let shape = got.shape().to_vec();
            let width = shape[1];
            let rows = got.as_f32().expect("routed output is F32").chunks(width);
            let expected_rows = case.expected_ids.chunks(k);
            for (row, (got_row, want_ids)) in rows.zip(expected_rows).enumerate() {
                assert_eq!(
                    &got_row[..k],
                    want_ids,
                    "{name} step {step} row {row}: selected experts"
                );
            }
        }
        assert_matches_oracle(exec.as_mut(), target, &case.fixture);
    }
}

/// Attention decode and prefill (the one generated attention kernel, with and without a softcap) with a real per-head ALiBi mask match the oracle's materialized attention.
/// Every head has its own slope, so a lowering that read the mask at head stride 0 would score every head
/// with head 0's row; the row also requires the oracle itself to tell that apart (the per-head output differs
/// materially from the head-0 broadcast output), so it cannot pass vacuously.
#[test]
fn flash_attention_with_a_per_head_alibi_mask_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::attention::alibi_flash_cases() {
        let name = case.per_head.name;
        let ops = poot_executor_parity::planned_ops(&case.per_head, target);
        assert!(
            ops.iter().any(|op| op.starts_with(case.flash_op)),
            "{name}: the program must hold {}: {ops:?}",
            case.flash_op
        );
        let per_head = oracle_for(&case.per_head.graph, &case.per_head.store)(&[]);
        let head0 = oracle_for(&case.head0_broadcast.graph, &case.head0_broadcast.store)(&[]);
        let spread = poot_test_util::max_unit_floor_error(
            per_head.as_f32().expect("F32 output"),
            head0.as_f32().expect("F32 output"),
        );
        assert!(
            spread > 2e-2,
            "{name}: the per-head mask barely changes the oracle (max relative difference {spread:.2e})"
        );
        assert_matches_oracle(exec.as_mut(), target, &case.per_head);
    }
}

/// Masked attention with RoPE and a KV cache, a Gated-DeltaNet layer and an `ArgTopK`-routed MoE layer (the bias
/// toy with biased Q/K/V, so the matmul-plus-bias contraction runs inside the recorded program) decoded over
/// six steps through one entry. The entry records on its first step and replays after; each step matches the
/// oracle, and after a state reset the same six steps replayed from the recording equal the first pass bit for
/// bit, the first step against the recording step's own execution.
///
/// The KV caches are updated in place; the conv window and the recurrent matrix carry through the engine's
/// explicit two-phase commit copies (`Device::copy`, `vkCmdCopyBuffer` here). The toy's weights are scaled so
/// those two states move the logits by far more than the tolerance.
#[test]
fn captured_replay_of_the_toy_graphs_equals_the_recording_step_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for fixture in [
        poot_executor_parity::capture::gdn_moe_toy_fixture(),
        poot_executor_parity::capture::bias_toy_fixture(),
    ] {
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_capture_replay(exec.as_mut(), target, &fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// The generated tiled GEMM at the gemma4-MoE router shape `M = 32, K = 2816, N = 128`, and the same shape with a
/// remainder tile on both output axes (`M = 33`, `N = 130`). Each matches the oracle at every step.
#[test]
fn tiled_gemm_with_a_remainder_tile_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for fixture in &poot_executor_parity::launch::tiled_gemm_fixtures() {
        assert_matches_oracle(exec.as_mut(), target, fixture);
    }
}

/// One elementwise region over 70001 elements is one dispatch whose grid needs more than 256 workgroups at any
/// workgroup size, so `workgroup_id.x > 255` and the last workgroup is partial. It matches the oracle at every
/// step.
#[test]
fn a_one_dispatch_grid_past_255_workgroups_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    let fixture = poot_executor_parity::launch::wide_grid_fixture();
    let widest = dispatched_bodies(&fixture, target)
        .iter()
        .map(|(body, grid)| grid[0].div_ceil(body.workgroup_size[0].max(1)))
        .max()
        .expect("the program dispatches a kernel");
    assert!(
        widest > 256,
        "the fixture's widest dispatch is {widest} workgroups: it must need workgroup_id.x > 255"
    );
    assert_matches_oracle(exec.as_mut(), target, &fixture);
}

/// A packed linear per scheme (Q4_0, Q8_0, AWQ, GPTQ, IQ3_S), at the decode GEMV and at a few rows, and the canonical
/// indexed and grouped expert chain (`PackedDequant -> Transpose -> Reshape -> Concat ->
/// IndexedMatMul`, the traced graph, so the row survives the later contraction claim) over each, match the
/// oracle at every step. The weights are real-magnitude (`|w| <= 0.25`, checked when the payload is built) and
/// the activations of unit order, so a role or group fault moves the output far past the tolerance; the row
/// also requires each oracle output to be of order one.
#[test]
fn packed_linears_and_the_indexed_expert_contraction_match_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    let fixtures = poot_executor_parity::packed::packed_linear_fixtures()
        .into_iter()
        .chain(poot_executor_parity::packed::packed_expert_fixtures());
    for fixture in fixtures {
        let expected = oracle_for(&fixture.graph, &fixture.store)(&fixture.steps[0]);
        let largest = expected
            .as_f32()
            .expect("F32 oracle output")
            .iter()
            .fold(0.0f32, |largest, v| largest.max(v.abs()));
        assert!(
            largest > 0.5,
            "{}: the oracle output is not of order one (largest {largest:.2e})",
            fixture.name
        );
        assert_matches_oracle(exec.as_mut(), target, &fixture);
    }
}

/// POOT-1337: the decode Gemv decodes the real Flash-Next blocks (Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ4_NL)
/// to llama.cpp's gguf-py values bit for bit (`poot_executor_parity::reference_blocks`). The oracle rows above compare
/// the device with poot's own CPU decode; this row's reference is independent of it.
/// Mutation: swap two entries of the IQ2_XS grid in `poot_quant::grids`; the `reference_iq2_xs` rows go red.
#[test]
fn packed_decode_gemv_matches_llama_cpp_dequantisation_on_real_blocks_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::reference_blocks::assert_reference_blocks(exec.as_mut(), target);
}

/// The chunked Gated-DeltaNet prefill (many small chained dependent dispatches in one recorded program: a Hillis-Steele chunked decay scan, a tiled
/// key-head repeat `hv -> hv % h_k`) over two calls that carry one recurrent state, so the second call
/// starts from a nonzero state and both state-dependent cross terms are exercised. Each call equals
/// the oracle of the chunked graph, and equals the sequential `delta_rule_step` recurrence run
/// token by token on the CPU oracle (state threaded across the two calls), which the chunked algebra
/// must reproduce.
#[test]
fn chunked_gdn_prefill_matches_the_sequential_recurrence_on_vulkan() {
    use poot_blocks::recurrence::delta_rule_step;
    use poot_executor_parity::gdn::{D, GdnInputs, H_K, H_V, LEN};
    use poot_graph_ir::{Builder, StateRole, TensorType};

    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    let case = poot_executor_parity::gdn::gdn_prefill_chunked_case();
    assert_matches_oracle(exec.as_mut(), target, &case.fixture);
    let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &case.fixture)
        .unwrap_or_else(|e| panic!("{e}"));

    // The sequential reference: one decode step per token, key heads repeated tiled.
    let b = Builder::for_tests();
    let per_head = |tag: &str, last: usize| {
        b.constant(tag, TensorType::f32(vec![1, H_V, 1, last]))
            .unwrap()
    };
    let (q, k, v) = (per_head("q", D), per_head("k", D), per_head("v", D));
    let (g, beta) = (per_head("g", 1), per_head("beta", 1));
    let state = b
        .state_input(
            "s",
            TensorType::f32(vec![1, H_V, D, D]),
            StateRole::Recurrent,
        )
        .unwrap();
    let (out, state_out) = delta_rule_step(&b, q, k, v, g, beta, state).unwrap();
    let graph = b
        .finish(poot_graph_ir::Outputs::new(out).with_state(&[(state, state_out)]))
        .unwrap();
    let mut carried = HostTensor::zeros(vec![1, H_V, D, D]);
    for (call, (inputs, got)) in case.inputs.iter().zip(&outputs).enumerate() {
        let GdnInputs {
            q: qd,
            k: kd,
            v: vd,
            g: gd,
            beta: bd,
        } = inputs;
        let mut want = vec![0.0f32; H_V * LEN * D];
        for t in 0..LEN {
            let heads = |data: &[f32], heads_in: usize, last: usize| -> HostTensor {
                let values = (0..H_V)
                    .flat_map(|hv| {
                        let source = hv % heads_in;
                        (0..last).map(move |d| data[(source * LEN + t) * last + d])
                    })
                    .collect();
                HostTensor::f32(vec![1, H_V, 1, last], values)
            };
            let bound = HashMap::from([
                (q.id(), Value::from(heads(qd, H_K, D))),
                (k.id(), Value::from(heads(kd, H_K, D))),
                (v.id(), Value::from(heads(vd, H_V, D))),
                (g.id(), Value::from(heads(gd, H_V, 1))),
                (beta.id(), Value::from(heads(bd, H_V, 1))),
                (state.id(), Value::from(carried.clone())),
            ]);
            let step = eval(&graph, &bound, EvalOptions::default()).unwrap();
            carried = step.state.into_iter().next().unwrap().into_host().unwrap();
            let token = step.output.into_host().unwrap();
            for hv in 0..H_V {
                for d in 0..D {
                    want[(hv * LEN + t) * D + d] = token.as_f32().unwrap()[hv * D + d];
                }
            }
        }
        let got = got.as_f32().unwrap();
        assert_eq!(got.len(), want.len(), "call {call}: output length");
        let worst = poot_test_util::max_abs_error(got, &want);
        assert!(
            worst < 1e-4,
            "call {call}: the chunked prefill differs from the sequential recurrence by {worst:.3e}"
        );
    }
}

/// POOT-1113: a low-head live decode (2 query rows over a 1024-key cache, `Slot::Pos` bounding the keys)
/// plans the split-KV schedule (two launches through one scratch) and, stepped at live lengths 1024, 5, 400,
/// 1, 1024 over one executable, matches the CPU oracle's evaluation of each length within
/// `SPLIT_KV_DEVICE_TOLERANCE`. The scratch slot is stale from the
/// previous step at every step but the first (length 5 needs one share of the eight splits), so a
/// combine that read past the splits its row published reads the first step's partials.
/// Mutation: in `poot-kernelgen`'s `attention_combine_body`, loop to `splits` instead of the published count; the
/// length-5, length-400 and length-1 steps go red. Dropping one split's partial in the combine (`count`
/// starting at 1) goes red on every step.
#[test]
fn split_kv_decode_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_matches_the_oracle(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1549 row 14: the grouped-query decode of the Qwen3.8-27B attention shape (`n_rep = 6`, `dk = dv = 256`) and
/// of the qwen2.5 shape (`n_rep = 7`, `dk = 64`), an `f32` attention over a 512-key cache stepped at live lengths
/// 512, 77 and 1, matches the CPU oracle's evaluation of each length within `SPLIT_KV_DEVICE_TOLERANCE` on every query
/// head of every group.
/// Mutation: in `emit_heads` (`poot-kernelgen`'s `attention/clustered.rs`), load the query row at
/// `row - r * lq` (every head of a group reads the group's first head's query); the `n_rep = 6` case goes red
/// against the oracle (worst error 0.038 on ROCm).
#[test]
fn gqa_decode_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_gqa_decode_matches_the_oracle(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1400: the split-KV decode over the same live prefix of a 256-key and of a 4096-key cache gives
/// bit-identical outputs, though the two plan different grids: the live length alone partitions the keys. The
/// keys past the length are NaN in both caches.
///
/// Mutation: in `emit_share` (`poot-kernelgen`'s `attention/clustered.rs`), cut the shares from the capacity (`per = ceil(lk / splits)`,
/// every split published); the 129-key step differs in bits between the two capacities.
#[test]
fn split_kv_decode_is_capacity_independent_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_is_capacity_independent(
        exec.as_mut(),
        t,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A paged decode attention reads the K and V pools in place through the `[B, Lk]` read map: the plan holds one
/// attention over the pools (no gather, no transpose), and two steps with different scattered maps over the
/// same pools match the CPU oracle's evaluation of the gathered views, the second as a pure replay.
/// Mutation: in `emit_key_addresses` (`poot-kernelgen`'s `attention/clustered.rs`), address a paged key by the position instead of the slot it
/// names (`read[b * lk + t]` becomes `t` in `KeyRows::Paged`); both steps go red against the oracle.
#[test]
fn paged_attention_reads_the_pools_in_place_and_matches_the_oracle_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_paged_attention_matches_the_oracle(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1113: the split-KV decode stepped through its live lengths twice over one entry: the second pass
/// replays the captured two-launch plan, and every step's output equals the first pass's bit for bit.
#[test]
fn split_kv_decode_replay_equals_the_recording_step_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_replays_bit_identically(
        exec.as_mut(),
        t,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1146: the greedy `SampleToken` pick is exact on raw Vulkan: over `[rows, vocab]` logits at a vocabulary that
/// leaves a partial last chunk, a single chunk and the production width, the pair `(token, non_finite_index)`
/// of every row equals the one the contract defines (lowest index among equal maxima across chunk and
/// workgroup seams, signed zeros equal, any non-finite value forces token 0 and names its lowest index), at
/// the recording step and the replay.
/// Mutations (each with a fresh `POOT_KERNEL_CACHE_DIR`; a kernel edit needs
/// `cargo test -p pootc --test import_run regen_kernel_assets -- --ignored` to regenerate
/// `argmax_chunk.kir.json` / `argmax_combine.kir.json`, which the planner embeds): in
/// `pootc/kernels/sampling/argmax_combine.rs` break ties to the larger index (`ci < best_idx` to
/// `ci > best_idx` in the lane loop and `ci < bi` to `ci > bi` in the lane-0 fold); the tie rows go red.
/// In `argmax_chunk.rs` drop the `bad_idx` update of the non-finite branch; the non-finite rows go red.
/// In `planner/sampling.rs` plan `groups = vocab / ARGMAX_CHUNK` (dropping the partial last chunk); the
/// rows whose maximum sits in the last chunk go red.
#[test]
fn greedy_sample_token_is_exact_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::sample_token::assert_greedy_pick_is_exact(exec.as_mut(), target);
}

/// POOT-1268: the sampler suffix that adjusts the logits (penalties, a guided mask), draws, records top-n
/// logprobs and carries the per-sequence history runs on Vulkan: every step's record equals the CPU oracle's
/// (token and flag columns exactly, logprobs within the tier-2 tolerance), with the history pool the first
/// steps wrote changing the next steps' picks.
/// Mutation (fresh `POOT_KERNEL_CACHE_DIR`): in `poot-graph-plan`'s `planner/sampling.rs` plan the greedy
/// pick with `groups = vocab / ARGMAX_CHUNK` (the partial last chunk dropped); a winner or an alternative
/// in the last 176 tokens of a row goes missing and the record differs from the oracle's.
#[test]
fn adjusted_sampling_head_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::device_sampling::assert_matches_the_oracle(exec.as_mut(), target);
}

/// POOT-1143 stage 2: the indexer's block selection (ties straddling the cut, fewer complete blocks than `k`,
/// queries as rows by tokens, a wide row, all scores equal) runs through the generated radix-select kernel
/// on the device, and its words equal both the plain stable-sort selection (computed here without the oracle)
/// and the oracle's primitive definition at every replayed step.
/// Mutation: in `block_top_k.rs` take the last equal blocks at the threshold instead of the first (ties
/// ascending by block); the ties case goes red.
#[test]
fn block_top_k_selects_what_the_plain_selection_selects_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::block_top_k::cases() {
        poot_executor_parity::block_top_k::assert_device_selects(exec.as_mut(), target, &case);
        if case.oracle {
            assert_matches_oracle(exec.as_mut(), target, &case.fixture);
        }
    }
}

/// POOT-1543: the router's stable rank (ties across the cut, signed zeros, NaN and infinities, one expert to 513, a
/// masked rank whose eligibility is 0.5, 2.0 and NaN) runs through the generated workgroup sort on the device, and
/// its ranks equal both the plain sort (computed here without the oracle) and the oracle's primitive definition at
/// every replayed step.
/// Mutation: in `stable_rank.rs` write `p + 1` as the rank (device lane), or break the tie order (the comparator
/// takes the higher index on equal keys); the ties case goes red.
#[test]
fn stable_rank_ranks_what_the_plain_sort_ranks_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::stable_rank::cases() {
        poot_executor_parity::stable_rank::assert_device_ranks(exec.as_mut(), target, &case);
        assert_matches_oracle(exec.as_mut(), target, &case.fixture);
    }
}

/// POOT-1143 stage 3: attention over the blocks a selection names (a GQA decode, a prefill with empty and short
/// selections, every block selected, and the design's deep decode: 24 query heads over 2 of 256, 32768 positions,
/// 512 blocks selected) runs through the generated kernel on the device and equals the independent f64 attention
/// over the selected keys within the tier-2 tolerance, and the oracle's dense definition where it is cheap.
/// Mutation: in `block_candidate` read the unfinished block's start one block early; the queries take keys of a
/// block that is not their own and the first case goes red.
#[test]
fn selected_attention_reads_exactly_the_selected_blocks_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    for case in poot_executor_parity::selected_attention::all() {
        poot_executor_parity::selected_attention::assert_device_attends(
            exec.as_mut(),
            target,
            &case,
        );
        if case.oracle {
            assert_matches_oracle(exec.as_mut(), target, &case.fixture);
        }
    }
    poot_executor_parity::selected_attention::assert_narrow_selected_attention_on_device(
        exec.as_mut(),
        target,
    );
}

/// Prefill MoE rows are grouped by expert, block-aligned, for the tiled indexed contraction (POOT-1451). The
/// grouping equals the layout at every replayed step and block, on routings that break a naive grouping (every row on
/// one expert, experts without rows, ties, ids outside the table in the last bucket, partial tiles, more experts than
/// rows, more buckets than the kernel's lanes); a contraction `compile` groups writes every row's own product.
///
/// Mutation: round a bucket's padded size down in `expert_group` (drop `padded`'s `block - 1`); the grouping differs
/// from the layout on the first case at block 4.
#[test]
fn expert_grouping_is_block_aligned_and_keeps_every_row_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::routing::assert_expert_grouping_on_device(exec.as_mut(), target);
}

/// POOT-1456 SC-7: a norm, its per-row scale and three narrowed projections of the scaled activation run as one
/// row kernel writing the activation and its scale (a side output) on raw Vulkan, and every step's output is bit
/// for bit that of the same block planned as a norm, a scale and a divide kernel; under the exact policy too. The
/// fused block also matches the CPU oracle of the declared semantics.
#[test]
fn a_fused_row_scale_is_bitwise_the_unfused_block_on_vulkan() {
    let Some((mut exec, t)) = vulkan() else {
        return;
    };
    let pairs = poot_executor_parity::row_scale::row_scale_pairs();
    for policy in [
        poot_executor_parity::Policy::declared(poot_graph_ir::MatmulPrecision::Narrow),
        poot_graph_ir::MatmulPrecision::Exact.into(),
    ] {
        poot_executor_parity::row_scale::run_fused_against_reference(
            exec.as_mut(),
            t,
            &pairs,
            policy,
        )
        .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
    }
    let fused: Vec<_> = pairs.into_iter().map(|(fused, _)| fused).collect();
    poot_executor_parity::precision::run_parity_declared(
        exec.as_mut(),
        t,
        &fused,
        poot_executor_parity::Policy::declared(poot_graph_ir::MatmulPrecision::Narrow),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The default `Narrow` does not scale an operand past f16's range on raw Vulkan: the contractions and attentions
/// round to f16 and every step's output carries a non-finite element (`poot_executor_parity::f16_range`). Mutation:
/// in `select_operand_precision` skip the narrowing of attention; the attention fixtures no longer round to f16 and
/// the row fails.
#[test]
fn an_f16_overflow_stays_non_finite_on_vulkan() {
    let Some((mut exec, t)) = vulkan() else {
        return;
    };
    poot_executor_parity::f16_range::run_past_range_declared(exec.as_mut(), t, true)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The opt-in range detector on Vulkan (`--check-ranges`): past-range blocks fault naming a contraction's
/// activation, an in-range block passes, and a softcapped attention whose query is past f16's range is finite
/// without the detector and a fault naming layer 17's attention query with it
/// (`poot_executor_parity::range_check`). Mutation: in `check_f16_ranges` leave an attention's query out of the
/// watched operands; the softcap half fails (the run passes).
#[test]
fn the_range_detector_names_an_f16_overflow_on_vulkan() {
    let Some((mut exec, t)) = vulkan() else {
        return;
    };
    poot_executor_parity::range_check::run_range_check(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1753 SC-002 (Vulkan): fast single-block register-cached FusedRow RMSNorm matches poot-eval
/// within Tier-2 tolerance across n_cols in {64, 128, 255, 2048, 5120, 8192}, non-multiple-of-4
/// tails, and strided views.
#[test]
fn fused_row_rmsnorm_fast_schedule_matches_eval_on_vulkan() {
    let Some((mut exec, t)) = vulkan() else {
        return;
    };
    poot_executor_parity::fused_row::run_fused_row_parity(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1758 SC-001 (Vulkan): multi-workgroup parallel `ExpertGroup` at `(M = 10,240, E = 512,
/// block = 32)` (40 workgroups), plus `(M = 512, E = 8)` and `(M = 1,024, E = 64)` with empty
/// buckets and out-of-range ids, matches the CPU reference bit-identically under Vulkan validation.
#[test]
fn parallel_expert_group_10240x512_matches_cpu_reference_on_vulkan() {
    use poot_eval::test_support::StepFixture;
    use poot_graph_ir::{Builder, ExpertGrouping, Slot, TensorType};
    use poot_tensor::DType;

    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    let cpu_reference = |ids: &[i32], experts: usize, block: usize| -> Vec<i32> {
        let layout = ExpertGrouping {
            rows: ids.len(),
            experts,
            block,
        };
        let bucket = |id: i32| {
            usize::try_from(id)
                .ok()
                .filter(|&e| e < experts)
                .unwrap_or(experts)
        };
        let (mut order, mut tiles) = (Vec::new(), Vec::new());
        for b in 0..=experts {
            let rows: Vec<i32> = (0..ids.len())
                .filter(|&r| bucket(ids[r]) == b)
                .map(|r| r as i32)
                .collect();
            for chunk in rows.chunks(block) {
                order.extend_from_slice(chunk);
                order.resize(order.len() + block - chunk.len(), ids.len() as i32);
                tiles.push(b as i32);
            }
        }
        order.resize(layout.positions(), ids.len() as i32);
        tiles.resize(layout.tiles(), experts as i32);
        order.extend(tiles);
        order
    };

    for (rows, experts, block) in [(512, 8, 4), (1024, 64, 16), (10_240, 512, 32)] {
        let ids: Vec<i32> = (0..rows)
            .map(|r| match r {
                0 => -1,
                19 => experts as i32,
                300 => i32::MIN,
                511 => i32::MAX,
                _ => {
                    let raw: usize = (r * 13 + 7) % experts;
                    let adjusted = if raw.is_multiple_of(5) {
                        (raw + 1) % experts
                    } else {
                        raw
                    };
                    adjusted as i32
                }
            })
            .collect();
        let b = Builder::for_tests();
        let ids_in = b
            .slot_named(
                Slot::Activation,
                "ids",
                TensorType::new(vec![rows], DType::I32),
            )
            .unwrap();
        let out = b.expert_group(ids_in, experts, block).unwrap();
        let graph = b.finish(out).unwrap();
        let key = graph.meta(ids_in.id()).slot_key().unwrap().clone();
        let step = || {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::i32(vec![rows], ids.clone()),
            }]
        };
        let fixture = Fixture {
            name: "parallel_expert_group",
            graph,
            store: poot_quant::weights::WeightStoreBuilder::new().build(),
            steps: vec![step(), step()],
        };
        let staged = poot_executor_parity::staged(&fixture, target);
        let eg_dispatches = staged
            .stages()
            .flat_map(|(_, _, p)| p.planned())
            .find_map(|(eqn, plan)| match (&eqn.op, plan) {
                (
                    poot_graph_ir::OpKind::ExpertGroup { .. },
                    poot_graph_plan::Plan::Dispatches(d),
                ) => Some(d.len()),
                _ => None,
            })
            .expect("ExpertGroup dispatches");
        assert_eq!(eg_dispatches, 3, "M={rows} E={experts} must use 3 stages");

        let expected = cpu_reference(&ids, experts, block);
        let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &fixture)
            .unwrap_or_else(|e| panic!("M={rows} E={experts}: {e}"));
        for (step_idx, got) in outputs.iter().enumerate() {
            assert_eq!(
                got.as_i32().expect("ExpertGroup output is I32"),
                expected.as_slice(),
                "Vulkan parallel ExpertGroup mismatch for M={rows}, E={experts}, block={block}, step={step_idx}"
            );
        }
    }
}

/// POOT-1758 (Vulkan): wide (`workgroup_x = 256`) 4-element vectorized (`VectorLoad`/`VectorStore`)
/// elementwise (`Binary(Mul)` with inner broadcast) and data movement (`Transpose`, `Gather`) over
/// `>= 1M` elements execute cleanly under Vulkan validation and match CPU bit-for-bit.
#[test]
fn wide_vectorized_movement_and_elementwise_match_cpu_on_vulkan() {
    use poot_eval::test_support::StepFixture;
    use poot_graph_ir::{Builder, ElementwiseBinOp, Slot, TensorType};
    use poot_tensor::DType;

    let Some((mut exec, target)) = vulkan() else {
        return;
    };

    // 1. [1024, 1024] * [1024, 1] -> FloatVec4 with workgroup_x = 256.
    let rows = 1024usize;
    let cols = 1024usize;
    let n = rows * cols;
    let a: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.25 - 12.0).collect();
    let w: Vec<f32> = (0..rows).map(|r| ((r % 13) as f32) * 0.5 + 0.5).collect();
    let b = Builder::for_tests();
    let a_in = b
        .slot_named(Slot::Activation, "a", TensorType::f32(vec![rows, cols]))
        .unwrap();
    let w_in = b
        .slot_named(Slot::Activation, "w", TensorType::f32(vec![rows, 1]))
        .unwrap();
    let y = b.binary(ElementwiseBinOp::Mul, a_in, w_in).unwrap();
    let g = b.finish(y).unwrap();
    let a_key = g.meta(a_in.id()).slot_key().unwrap().clone();
    let w_key = g.meta(w_in.id()).slot_key().unwrap().clone();
    let fixture = Fixture {
        name: "vec4_mul_1m",
        graph: g,
        store: poot_quant::weights::WeightStoreBuilder::new().build(),
        steps: vec![vec![
            StepFixture {
                key: a_key,
                tensor: HostTensor::f32(vec![rows, cols], a.clone()),
            },
            StepFixture {
                key: w_key,
                tensor: HostTensor::f32(vec![rows, 1], w.clone()),
            },
        ]],
    };
    let bodies = dispatched_bodies(&fixture, target);
    assert_eq!(bodies[0].0.workgroup_size[0], 256);
    assert_eq!(bodies[0].1[0], (n / 4) as u32);
    let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &fixture).unwrap();
    let got = outputs[0].as_f32().unwrap();
    for (r, &wr) in w.iter().enumerate() {
        for c in 0..cols {
            let idx = r * cols + c;
            assert_eq!(got[idx], a[idx] * wr, "vec4 mul at [{r},{c}]");
        }
    }

    // 2. Outer transpose [256, 4, 1024] -> [4, 256, 1024] (1,048,576 elements) via vec4 Copy.
    let b = Builder::for_tests();
    let x_in = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![256, 4, 1024]))
        .unwrap();
    let y = b.transpose(x_in, vec![1, 0, 2]).unwrap();
    let g = b.finish(y).unwrap();
    let x_key = g.meta(x_in.id()).slot_key().unwrap().clone();
    let fixture = Fixture {
        name: "vec4_transpose_1m",
        graph: g,
        store: poot_quant::weights::WeightStoreBuilder::new().build(),
        steps: vec![vec![StepFixture {
            key: x_key,
            tensor: HostTensor::f32(vec![256, 4, 1024], a.clone()),
        }]],
    };
    let bodies = dispatched_bodies(&fixture, target);
    assert_eq!(bodies[0].0.workgroup_size[0], 256);
    assert_eq!(bodies[0].1[0], (n / 4) as u32);
    let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &fixture).unwrap();
    let got = outputs[0].as_f32().unwrap();
    for i in 0..4 {
        for j in 0..256 {
            let dst_off = (i * 256 + j) * 1024;
            let src_off = (j * 4 + i) * 1024;
            assert_eq!(&got[dst_off..dst_off + 1024], &a[src_off..src_off + 1024]);
        }
    }

    // 3. Large Gather [1024, 1024] indexed by [1024] rows via vec4 Gather.
    let idx_data: Vec<i32> = (0..1024i32).map(|r| (r * 37 + 11) % 1024).collect();
    let b = Builder::for_tests();
    let src_in = b
        .slot_named(Slot::Activation, "src", TensorType::f32(vec![1024, 1024]))
        .unwrap();
    let idx_in = b
        .slot_named(
            Slot::Activation,
            "idx",
            TensorType::new(vec![1024], DType::I32),
        )
        .unwrap();
    let y = b.gather(src_in, 0, idx_in).unwrap();
    let g = b.finish(y).unwrap();
    let src_key = g.meta(src_in.id()).slot_key().unwrap().clone();
    let idx_key = g.meta(idx_in.id()).slot_key().unwrap().clone();
    let fixture = Fixture {
        name: "vec4_gather_1m",
        graph: g,
        store: poot_quant::weights::WeightStoreBuilder::new().build(),
        steps: vec![vec![
            StepFixture {
                key: src_key,
                tensor: HostTensor::f32(vec![1024, 1024], a.clone()),
            },
            StepFixture {
                key: idx_key,
                tensor: HostTensor::i32(vec![1024], idx_data.clone()),
            },
        ]],
    };
    let bodies = dispatched_bodies(&fixture, target);
    assert_eq!(bodies[0].0.workgroup_size[0], 256);
    assert_eq!(bodies[0].1[0], (n / 4) as u32);
    let outputs = poot_executor_parity::run_outputs(exec.as_mut(), target, &fixture).unwrap();
    let got = outputs[0].as_f32().unwrap();
    for (row, &src_row) in idx_data.iter().enumerate() {
        let src_off = src_row as usize * 1024;
        let dst_off = row * 1024;
        assert_eq!(&got[dst_off..dst_off + 1024], &a[src_off..src_off + 1024]);
    }
}

/// POOT-1761 SC-001 (Vulkan): chunkwise `C = 64` UT/WY `FragmentTiled` `OpKind::Scan(DeltaRule)`
/// prefill at `L in {64, 100, 512, 1024, 2048}` (`D = 128, H_k = 16, H_v = 48` and small dims,
/// including padded tails and 2-step carried state) matches token-by-token `delta_rule_step` and
/// streaming `ScanKernel::DeltaRule` within `1e-4` abs/rel under Vulkan validation.
#[test]
fn chunkwise_delta_rule_scan_matches_reference_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::scan::check_delta_rule_chunked_sc001(exec.as_mut(), target);
}

/// POOT-1762 (Vulkan): a `Q4_K` packed linear at `M = 32, K = 256, N = 64` compiled under
/// `MatmulPrecision::QuantizedActivation` inserts `OpKind::QuantizeActivationQ8_1` and runs
/// `OpSDot` (`SPV_KHR_integer_dot_product` with `PackedVectorFormat4x8Bit`) on raw Vulkan matching
/// the CPU oracle under Vulkan validation. Mutation: skip `fix_sdot_packed_format`; Mesa RADV
/// crashes in `radv_shader_spirv_to_nir` on `vkCreateComputePipelines`.
#[test]
fn q8_1_packed_contraction_matches_the_oracle_on_vulkan() {
    use poot_eval::test_support::StepFixture;
    use poot_graph_ir::test_support::packed_graphs::packed_linear;
    use poot_graph_ir::{Builder, MatmulPrecision, OpKind, Slot, TensorType};
    use poot_quant::WeightFormat;
    use poot_quant::test_support::packed::prescribed_scale_payload;
    use poot_quant::weights::{WeightEntry, WeightStore};
    use std::sync::Arc;

    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    let (m, n, k) = (32usize, 64usize, 256usize);
    let payload = Arc::new(prescribed_scale_payload(WeightFormat::Q4_K, [n, k], 0x1762));
    let mut store_builder = WeightStore::builder();
    store_builder
        .insert("layer", WeightEntry::Packed(payload.clone()))
        .unwrap();
    let store = store_builder.build();

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let y = packed_linear(&b, x, "layer", payload.weight(), None, None).unwrap();
    let graph = b.finish(y).unwrap();
    let key = graph.meta(x.id()).slot_key().unwrap().clone();
    let make_x = |step: usize| {
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (step as u64 + 1);
        let data: Vec<f32> = (0..m * k)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 3.0
            })
            .collect();
        HostTensor::f32(vec![m, k], data)
    };
    let fixture = Fixture {
        name: "q8_1_packed_q4k_m32_vulkan",
        graph,
        store,
        steps: vec![
            vec![StepFixture {
                key: key.clone(),
                tensor: make_x(0),
            }],
            vec![StepFixture {
                key,
                tensor: make_x(1),
            }],
        ],
    };

    let policy = poot_executor_parity::Policy::declared(MatmulPrecision::QuantizedActivation);
    let staged = poot_executor_parity::staged_under(exec.as_ref(), &fixture, target, policy);
    let has_q8_1_quantize = staged.stages().any(|(_, _, program)| {
        program
            .planned()
            .any(|(eqn, _)| matches!(eqn.op, OpKind::QuantizeActivationQ8_1))
    });
    assert!(
        has_q8_1_quantize,
        "expected Q8_1 packed linear at M={m}, K={k}, N={n} on Vulkan to emit QuantizeActivationQ8_1"
    );

    poot_executor_parity::precision::run_parity_declared(exec.as_mut(), target, &[fixture], policy)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// A `[248_320, 2048]` `Q8_0` packed weight (`Qwen4-35B-A3B` `output.weight`, 515.31 MiB, past `u32::MAX`
/// bits) compiles and executes `PackedRowGather` and decode `PackedContraction` on raw Vulkan without 32-bit
/// bit-offset wrap-around across rows straddling and exceeding 512 MiB.
#[test]
fn a_packed_weight_past_512_mib_decodes_without_wrap_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::packed_serving::assert_packed_weight_past_512_mib_bit_exact(
        exec.as_mut(),
        target,
    );
}

/// Long-context (`cap = 8192`) F16 GQA (`hq = 32, hkv = 8, n_rep = 4, dk = dv = 128`) live `SplitKv`
/// decode, contiguous and paged (`block = 16`, scattered block tables with `NaN`-poisoned unused pool
/// blocks), matches the CPU oracle within Tier-2 tolerance on raw Vulkan across `[8192, 8189, 259, 17]`.
#[test]
fn long_f16_gqa_split_kv_decode_matches_the_oracle_on_vulkan() {
    let Some((mut exec, target)) = vulkan() else {
        return;
    };
    poot_executor_parity::attention::assert_long_f16_gqa_split_kv_decode_matches_the_oracle(
        exec.as_mut(),
        target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
