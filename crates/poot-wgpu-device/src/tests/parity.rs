//! SC-002: the parity table runs on wgpu, and for each fixture every replayed step (the
//! record-then-replay step and every later pure-replay step, including a repeat of the first
//! step's inputs) matches the CPU oracle within tolerance (ADR-0101 tier 1).

use crate::device::WgpuDevice;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Executor;
use poot_executor::{Device, Engine};
use poot_executor_parity::Fixture;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::HostTensor;

fn wgpu() -> Option<WgpuDevice> {
    open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())
}

fn target(device: &WgpuDevice) -> poot_graph_plan::Target {
    device.target()
}

/// Every fixture against its oracle on an engine over the device. `before` runs on each fixture with the
/// target it will be compiled for. Skips when no adapter opens (a failure when wgpu is required).
fn run_each(fixtures: &[Fixture], before: impl Fn(&Fixture, poot_graph_plan::Target)) {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in fixtures {
        before(fixture, t);
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// Card 645 SC-001: `matmul(x, transpose(w))` over an F32 `[N, K]` weight, at `M = 1` (the decode GEMV), `4` and `33`
/// (the tiled GEMM), compiled for wgpu matches `eval(g)` of the traced graph, within the parity tolerance
/// (ADR-0101 tier 2), at every replayed step. The oracle evaluates the `Transpose` + `MatMul` the tracer
/// emitted; the device runs the `DenseContraction` the fold made of it, reading the weight as stored.
/// Mutation: in the dense Gemv body (`dense_contraction`) read the weight as `[K, N]`; the `M = 1` row goes red.
#[test]
fn checkpoint_orientation_projection_matches_the_oracle_on_wgpu() {
    run_each(
        &poot_executor_parity::checkpoint_projection_fixtures(),
        |_, _| {},
    );
}

/// POOT-1430: the checkpoint-orientation projections (f32, f16 and bf16 weights, at `M = 1`, `4` and `33`) and every
/// packed linear and indexed packed expert contraction, compiled
/// for wgpu under the `Narrow` policy, match the CPU oracle of the declared semantics: the f16
/// fragment dtype wgpu's cooperative matrix takes, operands rounded by the register-tiled and decode GEMV bodies.
/// Mutation: in `stage_activation` (`contraction/tiled.rs`) stage the activation unrounded; every `Narrow` row goes red.
#[test]
fn narrowed_projections_match_the_declared_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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

/// POOT-1535: a narrowed contraction rounds its BF16 checkpoint weight in staging, on wgpu. A BF16 projection whose
/// weights span f16's subnormals and normals (scaled to O(1) so the rounding shows), and a tied language-model step (a
/// projection and a head over BF16 tables) at one row (the decode GEMV) and at 64 (the tiled schedules), compiled
/// with the narrowing declared, match the CPU oracle of the declared graph: the weight the device stages is the one
/// the oracle rounds, whichever schedule reads it.
/// Mutation: in `walk::evaluate_bf16_weight_matmul` (poot-eval) read the weight unrounded; the oracle skips the weight's
/// rounding and the subnormal fixture goes red.
#[test]
fn a_narrowed_bf16_weight_matches_the_declared_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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

/// POOT-1476: an attention that declares `Narrow(f16)` over an f16 KV cache is refused by name on wgpu. wgpu runs one
/// wave per workgroup, which is slower than the register tiles on attention (11.6x to 13.8x on the bank's prefill
/// cells), so the planner has no fragment attention here, and a narrowed attention has no other schedule: the typed
/// refusal, never the register tiles reading the narrowed operands. Mutation: let `attention_tiling` fall back to the
/// register tiles for a narrowed spec; the planner plans a scalar narrowed attention and this row goes red.
#[test]
fn declared_attention_precision_is_refused_by_name_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let error = poot_executor_parity::precision::planned_fragment_attention(
        exec.as_ref(),
        t,
        poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16),
    )
    .expect_err("a one-wave fragment attention was planned");
    assert_eq!(
        error.refused_capability(),
        Some(&poot_graph_plan::Capability::NoMatrixUnitSchedule),
        "{error}"
    );
}

/// Card 736: the ALiBi attention BLOOM and MPT trace (`alibi_mask_from_pos` over a
/// the `AlibiSlopes` constant of 6 heads, decode at three positions and a 4-token prefill), compiled for
/// wgpu, matches `eval(g)` at every replayed step (ADR-0101 tier 1) AND an f64 reference that writes the
/// published slopes out as literals (tier 2), so a slope formula both the oracle and the device read from
/// the same constant cannot hide. Mutation: in `AlibiSlopes`'s `values` (poot-blocks) return zero slopes (or drop the
/// odd-index series of the second half); the reference comparison goes red.
#[test]
fn alibi_slopes_attention_matches_the_oracle_and_the_reference_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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
/// `4` and `33` (the tiled GEMM), compiled for wgpu: the program
/// holds one `DenseContraction` and no `Transpose`, and every replayed step matches `eval(g)` of the traced graph
/// within the parity tolerance (ADR-0101 tier 2). The weight lives on the device as packed binary16 words.
/// Mutation: make `fold_dense_contractions` skip an F16 weight; a `Transpose` is planned and this row goes
/// red.
#[test]
fn f16_checkpoint_orientation_projection_matches_the_oracle_on_wgpu() {
    run_each(
        &poot_executor_parity::checkpoint_projection_f16_fixtures(),
        poot_executor_parity::assert_one_dense_contraction,
    );
}

/// Card 1024: `matmul(x, transpose(w))` over a BF16 `[N, K]` const, at `M = 1` (the decode GEMV), `4` and `33`
/// (the generated tiled GEMM), compiled for wgpu: the program
/// holds one `DenseContraction` and no `Transpose`, and every replayed step matches `eval(g)` of the traced graph
/// within the parity tolerance (ADR-0101 tier 2). The weight lives on the device as packed bfloat16 words.
/// Mutation: in `dense_tiled_contraction`, read the `[N, K]` weight as `TiledWeight::Columns`; the `M = 4` and `M = 33`
/// rows go red.
#[test]
fn bf16_checkpoint_orientation_projection_matches_the_oracle_on_wgpu() {
    run_each(
        &poot_executor_parity::checkpoint_projection_bf16_fixtures(),
        poot_executor_parity::assert_one_dense_contraction,
    );
}

/// POOT-1048: a grouped projection `matmul(x, transpose(reshape(w, [G, N, K]), [0, 2, 1]))` over a BF16 `[G * N, K]`
/// const (DeepSeek V4's `wo_a`), at `M = 1`, `5` and `33` with three groups and at one group, compiled for wgpu: the
/// program holds one `GroupedDenseContraction` and neither a `Transpose` nor a `Cast`, and every replayed step
/// matches `eval(g)` of the traced graph within the parity tolerance (ADR-0101 tier 2). The weight lives on the
/// device as packed bfloat16 words.
/// Mutation: in `matmul_batched_impl` give the weight no per-group batch offset (zero its `b_beff`); the three-group
/// rows go red.
#[test]
fn bf16_grouped_projection_matches_the_oracle_on_wgpu() {
    run_each(
        &poot_executor_parity::grouped_projection_bf16_fixtures(),
        poot_executor_parity::assert_one_grouped_dense_contraction,
    );
}

/// Card 546b: `run_once` is the executor-contract replacement for the deleted pre-contract `run`
/// (see its own doc comment for the before/after shape a migrated test call takes). This proves it
/// on a hand-built graph with one `Storage::Const` row and one `Storage::Slot` row - the same shape
/// a poot-wgpu-device test that built its own graph via `Builder` and called `gpu.run(&g, &inputs)` has -
/// and checks the elementwise-add output against hand-computed expected bytes.
#[test]
fn run_once_matches_a_hand_computed_elementwise_add() {
    use poot_eval::test_support::StepFixture;
    use poot_executor_parity::ConstFixture;
    use poot_graph_ir::Builder;
    use poot_graph_ir::ElementwiseBinOp;
    use poot_graph_ir::{Slot, TensorType};

    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));

    let b = Builder::for_tests();
    let w = b.constant("w", TensorType::f32(vec![2, 2])).unwrap();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![2, 2]))
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, w, x).unwrap();
    let g = b.finish(out).unwrap();
    let slot_key = g
        .meta(x.id())
        .slot_key()
        .expect("declared slot carries a SlotKey")
        .clone();

    let consts = [ConstFixture {
        name: "w",
        tensor: HostTensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
    }];
    let slots = [StepFixture {
        key: slot_key,
        tensor: HostTensor::f32(vec![2, 2], vec![10.0, 20.0, 30.0, 40.0]),
    }];

    let got = poot_executor_parity::run_once(exec.as_mut(), t, &g, &consts, &slots)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(got.as_f32().unwrap(), [11.0, 22.0, 33.0, 44.0]);
}

/// POOT-1033: `Select` is a bitwise select. An F32 select (standalone, and inside a fused float region) over
/// poisoned branches and an I32 select over nonzero condition words each equal the hand-written select words
/// and the oracle's, bit for bit: a NaN or an infinity in the unselected branch stays out, and a NaN payload,
/// an infinity or `-0.0` in the selected one passes through.
/// Mutation: emit the arithmetic form `if_false + cond * (if_true - if_false)` in `emit_select`
/// (`poot-kernelgen`'s `fused/integer.rs`), with a fresh `POOT_KERNEL_CACHE_DIR`; every row goes red.
#[test]
fn select_is_bitwise_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::select::assert_select_is_bitwise(exec.as_mut(), t);
}

/// POOT-1041: a BF16 and an F16 `Select` are refused at planning for the wgpu device's target with the typed
/// `DtypeLowering` on the select: SPIR-V has no native two-byte lane to move.
/// Mutation: drop the SPIR-V exclusion from the two-byte arm of the `Select` planning
/// (`planner/elementwise.rs`); the compile succeeds and this row goes red.
#[test]
fn two_byte_select_is_refused_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    poot_executor_parity::select::assert_two_byte_select_is_refused(target(&device));
}

/// Card 1011: a BF16 const cast to F32 is read from its packed `u32` lanes by the imported
/// `packed_bf16_to_f32` body. Four cases (five elements ending in a half-used lane, and three single
/// elements) carry a quiet NaN payload, a negative NaN payload and a subnormal; every device word equals the
/// oracle's and the BF16 widening's, bit for bit.
/// Mutation: delete the `i / 2 < words.len()` tail guard in `packed_bf16_to_f32.rs` (and regenerate the
/// asset with a fresh `POOT_KERNEL_CACHE_DIR`), or change its shift; this row goes red.
#[test]
fn bf16_const_cast_is_bit_exact_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::bf16_cast::bf16_const_cast_fixtures() {
        poot_executor_parity::bf16_cast::assert_one_packed_cast(fixture, t);
        let oracle = oracle_for(&fixture.graph, &fixture.store)(&fixture.steps[0]);
        let got = poot_executor_parity::run_outputs(exec.as_mut(), t, fixture)
            .unwrap_or_else(|e| panic!("{e}"));
        poot_executor_parity::bf16_cast::assert_bit_exact(fixture, &got[0], &oracle);
    }
}

/// The packed linear per scheme (Q4_0, Q8_0, AWQ, GPTQ, IQ3_S) at the decode GEMV and at a few rows, and the canonical
/// indexed and grouped expert chain over each, compiled for wgpu, match the shared CPU oracle at every replayed
/// step. The oracle binds each packed const as its component of the named role (`oracle_for`), so this row is the
/// wgpu witness that the shared oracle's packed arm is live: with the arm gone a packed const binds as dense and
/// the oracle panics in `materialize_dense`.
/// Mutation: drop the packed-components arm of `poot_eval::test_support::weight_map_oracle::oracle_for`; every row goes red.
/// Mutation (IQ3_S, POOT-1197): in `poot-kernelgen`'s `packed/family/lattice.rs` (`emit_signed`), take the sign lane as `i % 7` instead
/// of `i % 8`; the `packed_linear_iq3_s_*` rows go red. A change to the IQ3_S descriptor itself moves the kernel
/// and this oracle together (both read it), so it cannot turn this row red; the CPU rows against llama.cpp
/// (`iq3_s_blocks_decode_to_the_llamacpp_reference_bit_for_bit`) pin the descriptor.
#[test]
fn packed_linears_and_the_indexed_expert_contraction_match_the_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let fixtures = poot_executor_parity::packed::packed_linear_fixtures()
        .into_iter()
        .chain(poot_executor_parity::packed::packed_expert_fixtures());
    for fixture in fixtures {
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, &fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// POOT-1337: the decode Gemv decodes the real Flash-Next blocks (Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ4_NL)
/// to llama.cpp's gguf-py values bit for bit (`poot_executor_parity::reference_blocks`). The oracle rows above compare
/// the device with poot's own CPU decode; this row's reference is independent of it.
/// Mutation: swap two entries of the IQ2_XS grid in `poot_quant::grids`; the `reference_iq2_xs` rows go red.
#[test]
fn packed_decode_gemv_matches_llama_cpp_dequantisation_on_real_blocks_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let target = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::reference_blocks::assert_reference_blocks(exec.as_mut(), target);
}

/// POOT-1074: a recurrent state pool addressed by slot (rows in any order, a masked row committing
/// nothing) and `reset_state(Row(n))` zeroing exactly pool row `n`, on wgpu; a row outside the pool is a
/// typed `StateRow` refusal that zeroes nothing.
/// The pool runs over F32 and over I32 (the PLE token history), and a `Positional` counter beside it must
/// survive every `Row`; the I32 run puts values above 2^24 in the pool, so it also proves the pool stays on
/// the exact lane. Mutations: write the row at offset 0 instead of `row * bytes` in `Engine::reset_state`
/// (the rows after `Row(2)` continue from slot 2's old state); let `Row` zero every state (the counter
/// resets); drop the fixture's own `b.scatter_update` for the I32 pool (`state_row.rs`; the pool never
/// changes); store the I32 values through F32 (map `fty_ty`'s I32 arm to
/// `Ty::F32`; `2^24 + 1` reads back as `2^24`). `Step::carry_recurrent`'s I32 path is
/// guarded by `served_qwen4exp_*`, not by this row.
#[test]
fn state_pool_rows_reset_independently_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::state_row::run_state_pool_row_reset(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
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
fn split_kv_decode_matches_the_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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
fn gqa_decode_matches_the_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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
fn split_kv_decode_is_capacity_independent_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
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
///
/// Mutation: in `emit_key_addresses` (`poot-kernelgen`'s `attention/clustered.rs`), address a paged key by the position instead of the slot it
/// names (`read[b * lk + t]` becomes `t` in `KeyRows::Paged`); both steps go red against the oracle.
#[test]
fn paged_attention_reads_the_pools_in_place_and_matches_the_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_paged_attention_matches_the_oracle(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1113: the split-KV decode stepped through its live lengths twice over one entry: the second pass
/// replays the captured two-launch plan, and every step's output equals the first pass's bit for bit.
#[test]
fn split_kv_decode_replay_equals_the_recording_step_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_replays_bit_identically(
        exec.as_mut(),
        t,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1146: the greedy `SampleToken` pick is exact on wgpu: over `[rows, vocab]` logits at a vocabulary that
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
fn greedy_sample_token_is_exact_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::sample_token::assert_greedy_pick_is_exact(exec.as_mut(), t);
}

/// POOT-1268: the sampler suffix that adjusts the logits (penalties, a guided mask), draws, records top-n
/// logprobs and carries the per-sequence history runs on wgpu: every step's record equals the CPU oracle's
/// (token and flag columns exactly, logprobs within the tier-2 tolerance), with the history pool the first
/// steps wrote changing the next steps' picks.
/// Mutation (fresh `POOT_KERNEL_CACHE_DIR`): in `poot-graph-plan`'s `planner/sampling.rs` plan the greedy
/// pick with `groups = vocab / ARGMAX_CHUNK` (the partial last chunk dropped); a winner or an alternative
/// in the last 176 tokens of a row goes missing and the record differs from the oracle's.
#[test]
fn adjusted_sampling_head_matches_the_oracle_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::device_sampling::assert_matches_the_oracle(exec.as_mut(), t);
}

/// POOT-1165: executables of one engine over the same graph and different constants each compute their own,
/// while all of them stay loaded and alternate.
#[test]
fn executables_over_one_graph_and_different_data_each_compute_their_own_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let fixtures =
        poot_executor_parity::coresident::same_graph_different_data_fixtures(&[0.0, 3.0, -7.0]);
    poot_executor_parity::coresident::run_coresident(exec.as_mut(), t, &fixtures)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1143 stage 2: the indexer's block selection (ties straddling the cut, fewer complete blocks than `k`,
/// queries as rows by tokens, a wide row, all scores equal) runs through the generated radix-select kernel
/// on the device, and its words equal both the plain stable-sort selection (computed here without the oracle)
/// and the oracle's primitive definition at every replayed step.
/// Mutation: in `block_top_k.rs` take the last equal blocks at the threshold instead of the first (ties
/// ascending by block); the ties case goes red.
#[test]
fn block_top_k_selects_what_the_plain_selection_selects_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for case in poot_executor_parity::block_top_k::cases() {
        poot_executor_parity::block_top_k::assert_device_selects(exec.as_mut(), t, &case);
        if case.oracle {
            let mut oracle = oracle_for(&case.fixture.graph, &case.fixture.store);
            poot_executor_parity::run_parity(exec.as_mut(), t, &case.fixture, &mut oracle)
                .unwrap_or_else(|e| panic!("{e}"));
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
fn stable_rank_ranks_what_the_plain_sort_ranks_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for case in poot_executor_parity::stable_rank::cases() {
        poot_executor_parity::stable_rank::assert_device_ranks(exec.as_mut(), t, &case);
        let mut oracle = oracle_for(&case.fixture.graph, &case.fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, &case.fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// POOT-1143 stage 3: attention over the blocks a selection names (a GQA decode, a prefill with empty and short
/// selections, every block selected, and the design's deep decode: 24 query heads over 2 of 256, 32768 positions,
/// 512 blocks selected) runs through the generated kernel on the device and equals the independent f64 attention
/// over the selected keys within the tier-2 tolerance, and the oracle's dense definition where it is cheap.
/// Mutation: in `block_candidate` read the unfinished block's start one block early; the queries take keys of a
/// block that is not their own and the first case goes red.
#[test]
fn selected_attention_reads_exactly_the_selected_blocks_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for case in poot_executor_parity::selected_attention::all() {
        poot_executor_parity::selected_attention::assert_device_attends(exec.as_mut(), t, &case);
        if case.oracle {
            let mut oracle = oracle_for(&case.fixture.graph, &case.fixture.store);
            poot_executor_parity::run_parity(exec.as_mut(), t, &case.fixture, &mut oracle)
                .unwrap_or_else(|e| panic!("{e}"));
        }
    }
    poot_executor_parity::selected_attention::assert_narrow_policy_stays_exact_on_single_wave_device(
        exec.as_mut(),
        t,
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
fn expert_grouping_is_block_aligned_and_keeps_every_row_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::routing::assert_expert_grouping_on_device(exec.as_mut(), t);
}

/// POOT-1451: a routed prefill under the narrow policy runs over its rows grouped by expert, each tile one expert's
/// rows (the tiling the cost model picks for the f16 cooperative matrix), and every row is its own expert's product,
/// bit for bit.
#[test]
fn a_grouped_moe_prefill_keeps_every_row_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::routing::assert_grouped_fragment_contraction_on_device(exec.as_mut(), t);
}

/// POOT-1456 SC-7: a norm, its per-row scale and three narrowed projections of the scaled activation run as one
/// row kernel writing the activation and its scale (a side output) on wgpu, and every step's output is bit for bit
/// that of the same block planned as a norm, a scale and a divide kernel; under the exact policy too. The fused
/// block also matches the CPU oracle of the declared semantics. Mutation: in `EntryLoader::load_entry` bind no side
/// writes (skip `inputs.extend(sides..)`); the device refuses the dispatch (`kernel argument count mismatch: schema
/// declares 4, dispatch bound 3`).
#[test]
fn a_fused_row_scale_is_bitwise_the_unfused_block_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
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

/// A declared `Narrow` does not scale an operand past f16's range on wgpu: the contractions (the default policy leaves
/// them exact on RADV, so the row declares the narrowing; wgpu has no fragment attention) round to f16 and every step's output carries a non-finite element (`poot_executor_parity::f16_range`). Mutation:
/// in `select_operand_precision` skip the narrowing of attention; the attention fixtures no longer round to f16 and
/// the row fails.
#[test]
fn an_f16_overflow_stays_non_finite_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::f16_range::run_past_range_declared(exec.as_mut(), t, false)
        .unwrap_or_else(|e| panic!("{}", poot_runtime_common::error_chain(&e)));
}

/// The opt-in range detector on wgpu (`--check-ranges`): past-range blocks fault naming a contraction's
/// activation, an in-range block passes, and a softcapped attention whose query is past f16's range is finite
/// without the detector and a fault naming layer 17's attention query with it
/// (`poot_executor_parity::range_check`). Mutation: in `check_f16_ranges` leave an attention's query out of the
/// watched operands; the softcap half fails (the run passes).
#[test]
fn the_range_detector_names_an_f16_overflow_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::range_check::run_range_check(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{}", poot_runtime_common::error_chain(&e)));
}

/// POOT-1753 SC-002 (wgpu): fast single-block register-cached FusedRow RMSNorm matches poot-eval
/// within Tier-2 tolerance across n_cols in {64, 128, 255, 2048, 5120, 8192}, non-multiple-of-4
/// tails, and strided views.
#[test]
fn fused_row_rmsnorm_fast_schedule_matches_eval_on_wgpu() {
    let Some(device) = wgpu() else {
        return;
    };
    let t = target(&device);
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::fused_row::run_fused_row_parity(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{}", poot_runtime_common::error_chain(&e)));
}
