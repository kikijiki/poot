//! SC-002/SC-003: the parity table (`poot-executor-parity`, Card 546a) runs on ROCm through the
//! executor contract, and every replayed step (the record-then-replay step and every later
//! pure-replay step, including a repeat of the first step's inputs) matches the CPU oracle within
//! tolerance (ADR-0101 tier 2). Mutation (SC-002): drop one plan-kind arm from `RocmDevice`
//! (e.g. make `copy` a no-op); the fixture needing it goes red. Mutation (SC-003): skip recording in
//! `Engine::step` (always treat the entry as needing a fresh recording); the repeated first step's
//! replay stops matching the oracle it already matched once, since the two recordings would not be
//! identical.

#[path = "parity/dense_gemv.rs"]
mod dense_gemv;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine, Executor};
use poot_rocm_device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

/// Card 645 SC-001: `matmul(x, transpose(w))` over an F32 `[N, K]` weight, at `M = 1` (the decode GEMV), `4` and `33`
/// (the tiled GEMM), compiled for ROCm matches `eval(g)` of the traced graph, within the parity tolerance
/// (ADR-0101 tier 2), at every replayed step. The oracle evaluates the `Transpose` + `MatMul` the tracer
/// emitted; the device runs the `DenseContraction` the fold made of it, reading the weight as stored.
/// Mutation: in the dense Gemv body (`dense_contraction`) read the weight as `[K, N]`; the `M = 1` row goes red.
#[test]
fn checkpoint_orientation_projection_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
/// for rocm under the `Narrow` policy, match the CPU oracle of the declared semantics: the
/// register-tiled and decode GEMV bodies read their operands as the pass declared. Mutation: in `stage_activation`
/// (`contraction/tiled.rs`) stage
/// the activation unrounded; every `Narrow` row goes red.
#[test]
fn narrowed_projections_match_the_declared_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
    // Declared: the decode fixtures (`M = 1`) are exact under the policy, and a row that must run the narrowed
    // schedule declares it (POOT-1476).
    poot_executor_parity::precision::run_parity_declared(
        exec.as_mut(),
        t,
        &fixtures,
        poot_executor_parity::Policy::declared(policy),
    )
    .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
}

/// POOT-1448 and POOT-1458: a block's norm output and its gated MLP activation, which every reader narrows, are stored
/// narrow on rocm by the region that computes them and read as stored by the projections (register tiles at `M = 5`,
/// fragments at `M = 160`), and the program matches the CPU oracle of the declared semantics, whose values are f32 and
/// rounded by each reader. Under the default the contractions multiply in f16 and read their activations unscaled
/// (POOT-1474), so the norm's region and the up projection's epilogue store f16. With the units cut down to
/// bf16 (`fragment_only`) the norm's region and the up projection's epilogue store bf16, and a pointwise producer
/// whose values all sit just above a bf16 rounding midpoint holds the store to rounding to nearest even: a store that
/// truncated would move its outputs past the tolerance. Mutation: emit `FusedScalarOp::Narrow` as a plain copy (no
/// `round_to_fragment`; the bf16 store then truncates): the rounding fixture goes red. Mutation: in `stage_activation`
/// (`contraction/tiled.rs`) read
/// a stored activation as f32 (`read_activation(load, None, ..)`): every fixture is refused.
#[test]
fn narrow_stored_activations_match_the_declared_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let narrow = poot_graph_ir::MatmulPrecision::Narrow;
    let bf16_units = poot_executor_parity::Policy {
        precision: narrow,
        fragment_only: Some(poot_target::FragmentDtype::Bf16),
        declared: false,
        indexed_rows: None,
    };
    let stored = |op: &str, dtype| (op.to_string(), dtype);
    let (f16, bf16) = (poot_tensor::DType::F16, poot_tensor::DType::BF16);
    let blocks = poot_executor_parity::precision::narrowed_block_fixtures;
    let mut rows = Vec::new();
    for fixture in blocks() {
        rows.push((
            poot_executor_parity::Policy::from(narrow),
            fixture,
            vec![
                stored("fused_row", f16),
                stored("contraction_epilogue", f16),
            ],
        ));
    }
    for fixture in blocks() {
        rows.push((
            bf16_units,
            fixture,
            vec![
                stored("fused_row", bf16),
                stored("contraction_epilogue", bf16),
            ],
        ));
    }
    rows.push((
        bf16_units,
        poot_executor_parity::precision::narrowed_rounding_fixture(),
        vec![stored("fused", bf16)],
    ));
    for (policy, fixture, want) in rows {
        assert_eq!(
            poot_executor_parity::precision::narrow_stored_values(
                exec.as_ref(),
                t,
                &fixture,
                policy
            ),
            want,
            "{} {policy:?}: the values every reader narrows are stored narrow",
            fixture.name
        );
        poot_executor_parity::precision::run_parity_declared(
            exec.as_mut(),
            t,
            std::slice::from_ref(&fixture),
            policy,
        )
        .unwrap_or_else(|e| panic!("{policy:?}: {e}"));
    }
}

/// POOT-1535: a narrowed contraction rounds its BF16 checkpoint weight in staging, on rocm. A BF16 projection whose
/// weights span f16's subnormals and normals (scaled to O(1) so the rounding shows), and a tied language-model step (a
/// projection and a head over BF16 tables) at one row (the decode GEMV) and at 64 (the tiled schedules), compiled
/// with the narrowing declared, match the CPU oracle of the declared graph: the weight the device stages is the one
/// the oracle rounds, whichever schedule reads it.
/// Mutation: in `walk::evaluate_bf16_weight_matmul` (poot-eval) read the weight unrounded; the oracle skips the weight's
/// rounding and the subnormal fixture goes red.
#[test]
fn a_narrowed_bf16_weight_matches_the_declared_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
/// matches the CPU oracle on rocm: Q, K, V and the probabilities are read as declared by the fragment schedule the
/// planner picks. Mutation: in `narrowed` return the value unrounded; the narrow rows go red.
#[test]
fn declared_attention_precision_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    // The 160-row fixture must run on the matrix unit, not the register tiles, in both fragment dtypes, with its Q
    // fragments held in registers across the key loop (POOT-1447): the parity below checks that body.
    for dtype in poot_target::FragmentDtype::ALL {
        let micro = poot_executor_parity::precision::planned_fragment_attention(
            exec.as_ref(),
            t,
            poot_graph_ir::OperandPrecision::Narrow(dtype),
        )
        .unwrap_or_else(|e| panic!("{dtype:?}: {e}"));
        assert!(
            matches!(
                micro,
                poot_kernelgen::AttentionMicro::Fragment {
                    layout: poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                    q: poot_kernelgen::QOperand::Held,
                    ..
                }
            ),
            "{micro:?}"
        );
    }
    for precision in [
        poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16),
        poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16),
    ] {
        poot_executor_parity::precision::run_parity_declared(
            exec.as_mut(),
            t,
            &poot_executor_parity::precision::attention_fixtures(precision),
            poot_graph_ir::MatmulPrecision::Exact,
        )
        .unwrap_or_else(|e| panic!("{precision}: {e}"));
    }
}

/// Card 736: the ALiBi attention BLOOM and MPT trace (`alibi_mask_from_pos` over a
/// the `AlibiSlopes` constant of 6 heads, decode at three positions and a 4-token prefill), compiled for
/// ROCm, matches `eval(g)` at every replayed step (ADR-0101 tier 1) AND an f64 reference that writes the
/// published slopes out as literals (tier 2), so a slope formula both the oracle and the device read from
/// the same constant cannot hide. Mutation: in `AlibiSlopes`'s `values` (poot-blocks) return zero slopes (or drop the
/// odd-index series of the second half); the reference comparison goes red.
#[test]
fn alibi_slopes_attention_matches_the_oracle_and_the_reference_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
/// `4` and `33` (the tiled GEMM), compiled for ROCm: the program
/// holds one `DenseContraction` and no `Transpose`, and every replayed step matches `eval(g)` of the traced graph
/// within the parity tolerance (ADR-0101 tier 2). The weight lives on the device as packed binary16 words.
/// Mutation: make `fold_dense_contractions` skip an F16 weight; a `Transpose` is planned and this row goes
/// red.
#[test]
fn f16_checkpoint_orientation_projection_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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

/// Card 1024: `matmul(x, transpose(w))` over a BF16 `[N, K]` const, at `M = 1` (the decode GEMV), `4` and `33`
/// (the generated tiled GEMM), compiled for rocm: the program
/// holds one `DenseContraction` and no `Transpose`, and every replayed step matches `eval(g)` of the traced graph
/// within the parity tolerance (ADR-0101 tier 2). The weight lives on the device as packed bfloat16 words.
/// Mutation: in `dense_tiled_contraction`, read the `[N, K]` weight as `TiledWeight::Columns`; the `M = 4` and `M = 33`
/// rows go red.
#[test]
fn bf16_checkpoint_orientation_projection_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::checkpoint_projection_bf16_fixtures() {
        poot_executor_parity::assert_one_dense_contraction(fixture, t);
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_parity(exec.as_mut(), t, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// POOT-1048: a grouped projection `matmul(x, transpose(reshape(w, [G, N, K]), [0, 2, 1]))` over a BF16 `[G * N, K]`
/// const (DeepSeek V4's `wo_a`), at `M = 1`, `5` and `33` with three groups and at one group, compiled for rocm: the
/// program holds one `GroupedDenseContraction` and neither a `Transpose` nor a `Cast`, and every replayed step
/// matches `eval(g)` of the traced graph within the parity tolerance (ADR-0101 tier 2). The weight lives on the
/// device as packed bfloat16 words.
/// Mutation: in `matmul_batched_impl` give the weight no per-group batch offset (zero its `b_beff`); the three-group
/// rows go red.
#[test]
fn bf16_grouped_projection_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    for fixture in &poot_executor_parity::grouped_projection_bf16_fixtures() {
        poot_executor_parity::assert_one_grouped_dense_contraction(fixture, t);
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
fn select_is_bitwise_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::select::assert_select_is_bitwise(exec.as_mut(), t);
}

/// POOT-1041: a BF16 and an F16 `Select` equal the hand-written words and the oracle's, bit for bit: a signaling
/// NaN, NaN payloads, infinities and `-0.0` in the selected branch pass through unquieted, the same values in the
/// unselected one stay out.
/// Mutation (each with a fresh `POOT_KERNEL_CACHE_DIR`): make the `Select` always take `if_true` in `emit_select`
/// (`poot-kernelgen`'s `fused/integer.rs`), or widen each branch through F32 and narrow back; the rows go red.
#[test]
fn two_byte_select_is_bitwise_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::select::assert_two_byte_select_is_bitwise(exec.as_mut(), t);
}

/// Card 1011: a BF16 const cast to F32 is read from its packed `u32` lanes by the imported
/// `packed_bf16_to_f32` body. Four cases (five elements ending in a half-used lane, and three single
/// elements) carry a quiet NaN payload, a negative NaN payload and a subnormal; every device word equals the
/// oracle's and the BF16 widening's, bit for bit.
/// Mutation: delete the `i / 2 < words.len()` tail guard in `packed_bf16_to_f32.rs` (and regenerate the
/// asset with a fresh `POOT_KERNEL_CACHE_DIR`), or change its shift; this row goes red.
#[test]
fn bf16_const_cast_is_bit_exact_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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

/// POOT-1074: a recurrent state pool addressed by slot (rows in any order, a masked row committing
/// nothing) and `reset_state(Row(n))` zeroing exactly pool row `n`, on ROCm; a row outside the pool is a
/// typed `StateRow` refusal that zeroes nothing.
/// The pool runs over F32 and over I32 (the PLE token history), and a `Positional` counter beside it must
/// survive every `Row`; the I32 run puts values above 2^24 in the pool, so it also proves the pool stays on
/// the exact lane. Mutations: write the row at offset 0 instead of `row * bytes` in `Engine::reset_state`
/// (the rows after `Row(2)` continue from slot 2's old state); let `Row` zero every state (the counter
/// resets); drop the fixture's own `b.scatter_update` for the I32 pool (`state_row.rs`; the pool never
/// changes); type the I32 pool through `Ty::F32` in `fty_ty` (`2^24 + 1` reads back as
/// `2^24`). `Step::carry_recurrent`'s I32 path is
/// guarded by `served_qwen4exp_*`, not by this row.
#[test]
fn state_pool_rows_reset_independently_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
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
fn split_kv_decode_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
fn gqa_decode_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
fn split_kv_decode_is_capacity_independent_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
fn paged_attention_reads_the_pools_in_place_and_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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
fn split_kv_decode_replay_equals_the_recording_step_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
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

/// POOT-1146: the greedy `SampleToken` pick is exact on ROCm: over `[rows, vocab]` logits at a vocabulary that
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
fn greedy_sample_token_is_exact_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::sample_token::assert_greedy_pick_is_exact(exec.as_mut(), t);
}

/// POOT-1268: the sampler suffix that adjusts the logits (penalties, a guided mask), draws, records top-n
/// logprobs and carries the per-sequence history runs on ROCm: every step's record equals the CPU oracle's
/// (token and flag columns exactly, logprobs within the tier-2 tolerance), with the history pool the first
/// steps wrote changing the next steps' picks.
/// Mutation (fresh `POOT_KERNEL_CACHE_DIR`): in `poot-graph-plan`'s `planner/sampling.rs` plan the greedy
/// pick with `groups = vocab / ARGMAX_CHUNK` (the partial last chunk dropped); a winner or an alternative
/// in the last 176 tokens of a row goes missing and the record differs from the oracle's.
#[test]
fn adjusted_sampling_head_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::device_sampling::assert_matches_the_oracle(exec.as_mut(), t);
}

/// POOT-1456 SC-7: a norm, its per-row scale and three narrowed projections of the scaled activation run as one
/// row kernel writing the activation and its scale (a side output) on rocm, and every step's output is bit for bit
/// that of the same block planned as a norm, a scale and a divide kernel; under the exact policy too. The fused
/// block also matches the CPU oracle of the declared semantics.
#[test]
fn a_fused_row_scale_is_bitwise_the_unfused_block_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let pairs = poot_executor_parity::row_scale::row_scale_pairs();
    for policy in [
        poot_graph_ir::MatmulPrecision::Narrow,
        poot_graph_ir::MatmulPrecision::Exact,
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
        poot_graph_ir::MatmulPrecision::Narrow,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The default `Narrow` does not scale an operand past f16's range on rocm: the contractions and attentions round to
/// f16 and every step's output carries a non-finite element (`poot_executor_parity::f16_range`). Mutation: in
/// `select_operand_precision` skip the narrowing of attention; the attention fixtures no longer round to f16 and
/// the row fails.
#[test]
fn an_f16_overflow_stays_non_finite_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::f16_range::run_past_range(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The opt-in range detector on rocm (`--check-ranges`): past-range blocks fault naming a contraction's
/// activation, an in-range block passes, and a softcapped attention whose query is past f16's range is finite
/// without the detector and a fault naming layer 17's attention query with it
/// (`poot_executor_parity::range_check`). Mutation: in `check_f16_ranges` leave an attention's query out of the
/// watched operands; the softcap half fails (the run passes).
#[test]
fn the_range_detector_names_an_f16_overflow_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::range_check::run_range_check(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1753 SC-002 (ROCm): fast single-block register-cached FusedRow RMSNorm matches poot-eval
/// within Tier-2 tolerance across n_cols in {64, 128, 255, 2048, 5120, 8192}, non-multiple-of-4
/// tails, and strided views.
#[test]
fn fused_row_rmsnorm_fast_schedule_matches_eval_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::fused_row::run_fused_row_parity(exec.as_mut(), t)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Long-context (`cap = 8192`) F16 GQA (`hq = 32, hkv = 8, n_rep = 4, dk = dv = 128`) live `SplitKv`
/// decode, contiguous and paged (`block = 16`, scattered block tables with `NaN`-poisoned unused pool
/// blocks), matches the CPU oracle within Tier-2 tolerance on ROCm across `[8192, 8189, 259, 17]`.
#[test]
fn long_f16_gqa_split_kv_decode_matches_the_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let t = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_long_f16_gqa_split_kv_decode_matches_the_oracle(
        exec.as_mut(),
        t,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
