//! POOT-1738 SC-002: the compiled 24-layer Qwen2.5-0.5B wide step (`64` tokens, capacity `256`, `BF16`
//! weights, greedy sampling head) loads and replays twice on `/dev/accel/accel0` within XDNA2's 16-context
//! hardware limit and matches the CPU oracle under the declared AIE numerical contracts.
//!
//! Both `KvDtype::F32` (1,428 regions over 54 distinct linked artifacts) and `KvDtype::Bf16` (1,476 regions
//! over 55 distinct linked artifacts) are verified end-to-end through `Engine<XdnaDevice>`:
//!
//! - Every distinct artifact validates and registers at `add_entry` with zero open hardware contexts, then
//!   replays across two consecutive 64-token chunks (`pos 0..64`, then `pos 64..128` reading the KV written
//!   by chunk 0) within `<= 16` simultaneously resident `xrt::hw_context` handles using Belady cyclic
//!   next-use eviction and per-`(recording, kernel)` shared staging arenas.
//! - Every updated KV cache tensor across all 24 layers (48 states) is read back through zero-copy `reshape`
//!   reader entries on the same executable (zero extra kernels or contexts) and checked against the CPU
//!   oracle evaluating the compiled narrowed-BF16 graph (`poot-eval`), alongside the greedy token pick.
//!
//! Weights are deterministic, non-degenerate BF16 tensors at Qwen2.5-0.5B's exact dimensions so the row runs
//! hermetically in `just test-device-npu` with no external checkpoint dependency.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu-rows --features xdna --test xdna_qwen_step --test-threads=1 --no-capture
//! ```

#![cfg(feature = "xdna")]

use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use poot_blocks::sampling::{SampleSpec, sample_head};
use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_executor::{Device, Engine, Executor, NoSync, StepInputs};
use poot_executor_parity::token_step::TokenStep;
use poot_graph_ir::builder::Resumed;
use poot_graph_ir::op::SampleRule;
use poot_graph_ir::{Builder, Graph, Outputs, SlotKey, Storage, TraceLimits};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{CompileLimits, WeightFormats, bind_packed_weights};
use poot_models::model::{KvDtype, StepShape, StepSpec};
use poot_models::registry::{RawConfig, Registry};
use poot_models::test_support::dense::{Dense, Family};
use poot_npu::{XdnaConfig, XdnaDevice};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::{fail_if_required, open_or_skip};
use poot_target::StepWidths;
use poot_tensor::float::f32_to_bf16;
use poot_tensor::{DType, HostTensor};

/// Tokens per wide step (matches `aie_qwen_refusals` and the POOT-1738 design note).
const TOKENS: usize = 64;
/// Cache capacity in positions.
const CAPACITY: usize = 256;
/// Real Qwen2.5-0.5B layer count.
const LAYERS: usize = 24;

/// Normwise KV tolerance across 24 chained layers against the compiled narrowed-BF16 CPU oracle.
/// Across 24 layers of AIE `vmac.f` (1-ULP non-RNE accumulate), `add`/`sub` (2-ULP non-RNE), `exp`
/// (`1e-5` rel), `sqrt` (`4e-7` rel), and (for `BF16` KV) 7-bit BF16 KV storage (`1` ULP = `7.8125e-3`),
/// worst measured error across all 48 KV states is under `1e-2`; `2e-2` (2x tighter than the Intel NPU
/// FP16 whole-step bound of `4e-2`) catches any wrong-code or stale-state defect with clean headroom.
fn kv_normwise_bound(kv: KvDtype) -> f32 {
    match kv {
        KvDtype::F32 | KvDtype::Bf16 => 2.0e-2,
        other => panic!("unexpected KV dtype {other:?}"),
    }
}

fn lock_npu() -> File {
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open("/tmp/poot-npu.lock")
        .expect("open the NPU lock file");
    lock.lock().expect("take the NPU lock");
    lock
}

fn open_xdna() -> Option<(File, XdnaDevice)> {
    let lock = lock_npu();
    let get = |name: &str| std::env::var(name).ok();
    for variable in ["POOT_AIE_LLC", "POOT_AIE_IRON"] {
        if get(variable).is_none() {
            let missing = format!("${variable} is unset (run under `nix develop .#npu`)");
            let reason = fail_if_required(DeviceBackend::Npu, get, missing);
            eprintln!("POOT-SKIP: NPU toolchain unavailable: {reason}");
            return None;
        }
    }
    let config = XdnaConfig {
        step_widths: StepWidths::new([TOKENS]).expect("64 is a power of two"),
        ..XdnaConfig::default()
    };
    let device = open_or_skip(DeviceBackend::Npu, XdnaDevice::open_with(config))?;
    Some((lock, device))
}

/// Fill `numel` BF16 elements deterministically from a pre-encoded periodic table of 4,093 (prime) non-zero
/// values so constructing a 494M-parameter synthetic checkpoint stays under ~0.1 s even in debug builds
/// while giving every layer and projection distinct, well-scaled, mixed-sign weights.
fn fill_bf16_bytes(numel: usize, seed: usize, table: &[u8]) -> Vec<u8> {
    let table_elems = table.len() / 2;
    let mut out = vec![0u8; numel * 2];
    let mut elem_pos = 0usize;
    let mut table_off = (seed.wrapping_mul(131)) % table_elems;
    while elem_pos < numel {
        let take = (numel - elem_pos).min(table_elems - table_off);
        out[elem_pos * 2..(elem_pos + take) * 2]
            .copy_from_slice(&table[table_off * 2..(table_off + take) * 2]);
        elem_pos += take;
        table_off = 0;
    }
    out
}

fn bf16_table(scale: f32, bias: f32, seed: u64) -> Vec<u8> {
    const TABLE_LEN: usize = 4093;
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut bytes = Vec::with_capacity(TABLE_LEN * 2);
    for _ in 0..TABLE_LEN {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let val = bias + scale * u;
        bytes.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
    }
    bytes
}

/// Synthetic 24-layer Qwen2.5-0.5B BF16 checkpoint built through the shipped registry with tied embeddings.
fn qwen2_5_0_5b_synthetic() -> (
    Box<dyn poot_models::model::Model>,
    Arc<WeightStore>,
    Arc<poot_weights::WeightMap>,
) {
    let dense = Dense::new(Family::Qwen2)
        .vocab(151_936)
        .dims(896, 4864, LAYERS)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(32_768)
        .with("tie_word_embeddings", true)
        .with("rope_theta", 1_000_000.0);

    let proj_table = bf16_table(0.04, 0.0, 1);
    let embed_table = bf16_table(0.10, 0.0, 2);
    let norm_table = bf16_table(0.10, 1.0, 3);
    let bias_table = bf16_table(0.02, 0.0, 4);

    let mut store = WeightStore::builder();
    for (idx, (key, shape)) in dense.tensors().into_iter().enumerate() {
        if key == "lm_head.weight" {
            // Tied to `model.embed_tokens.weight`.
            continue;
        }
        let numel: usize = shape.iter().product();
        let table = if key.contains("norm") {
            &norm_table
        } else if key.ends_with(".bias") {
            &bias_table
        } else if key == "model.embed_tokens.weight" {
            &embed_table
        } else {
            &proj_table
        };
        let bytes = fill_bf16_bytes(numel, idx + 1, table);
        let weight = DenseWeight::try_new(DType::BF16, shape, StoredBytes::from(bytes)).unwrap();
        store.insert(key, WeightEntry::Dense(weight)).unwrap();
    }
    let store = store.build();
    let config = dense.config();
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let model = Registry::builtin()
        .unwrap()
        .build(&raw, &store)
        .expect("Qwen2.5-0.5B synthetic model builds")
        .model;
    let map = Arc::new(model.weights().clone());
    (model, Arc::new(store), map)
}

fn zeros_like(graph: &Graph, input: poot_graph_ir::ValueId) -> HostTensor {
    let aval = graph.aval(input);
    let numel: usize = aval.shape.iter().product();
    match aval.dtype {
        DType::F32 => HostTensor::zeros(aval.shape.clone()),
        DType::BF16 => HostTensor::bf16(aval.shape.clone(), vec![0u16; numel]),
        DType::I32 => HostTensor::i32(aval.shape.clone(), vec![0i32; numel]),
        other => panic!("unexpected state dtype {other:?}"),
    }
}

/// Zero-copy `reshape` reader for a single carried state of `graph`: compiles with zero regions and zero
/// hardware contexts on XDNA2, letting the test read back any carried KV buffer written by the step.
fn single_state_reader(graph: &Graph, state_input: poot_graph_ir::ValueId) -> Graph {
    let b = Builder::for_tests();
    let aval = graph.aval(state_input).clone();
    let role = graph.state_role(state_input).expect("state has role");
    let name = graph.meta(state_input).name().expect("state has name");
    let state = b.state_input(&name, aval.clone(), role).unwrap();
    let out = b.reshape(state, aval.shape).unwrap();
    b.finish(out).unwrap()
}

fn verify_24_layer_qwen2_step(kv: KvDtype, expected_distinct_kernels: u64) {
    let Some((_lock, device)) = open_xdna() else {
        return;
    };
    let (model, store, map) = qwen2_5_0_5b_synthetic();
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(TOKENS).unwrap(),
        NonZeroUsize::new(CAPACITY).unwrap(),
    )
    .with_kv_dtype(kv);
    let traced = model
        .trace(&StepSpec::step(shape), TraceLimits::for_tests())
        .expect("24-layer Qwen2.5-0.5B traces");
    let Resumed { builder, outputs } = Builder::resume(traced, TraceLimits::for_tests()).unwrap();
    let head = sample_head(
        &builder,
        outputs.result,
        SampleSpec::draw(SampleRule::Greedy),
        None,
    )
    .unwrap();
    let traced = builder
        .finish(Outputs {
            result: head.out,
            ..outputs
        })
        .unwrap();
    let traced = bind_packed_weights(&traced, &WeightFormats::from_weight_map(&map)).unwrap();

    let mut engine = Engine::new(device);
    let target = engine.device().target();
    let options = engine.compile_options(CompileLimits::STANDARD);

    let compile_started = Instant::now();
    let program: StagedProgram = compile_single(&traced, target, &options)
        .expect("24-layer Qwen2.5-0.5B compiles for XDNA2");
    let compile_time = compile_started.elapsed();
    let stages: Vec<_> = program.stages().collect();
    assert_eq!(stages.len(), 1, "one NPU stage, no host stage");
    let compiled_graph = stages[0].2.graph().clone();
    let total_regions = stages[0].2.regions().len();

    let load_weights_started = Instant::now();
    let exe = engine
        .load_weights(Arc::clone(&store), Arc::clone(&map), None)
        .expect("BF16 weights load");
    let load_weights_time = load_weights_started.elapsed();

    let add_entry_started = Instant::now();
    let entry = engine
        .add_entry(exe, &program)
        .expect("55/56 distinct AIE regions link, validate, and register within 16-context budget");
    let add_entry_time = add_entry_started.elapsed();

    let kernels_after_load = engine.device().kernels_loaded();
    let resident_after_load = engine.device().resident_hw_contexts();
    assert!(
        kernels_after_load >= expected_distinct_kernels,
        "KV {kv:?}: expected at least {expected_distinct_kernels} distinct linked artifacts, got {kernels_after_load}"
    );
    assert!(
        resident_after_load <= 16,
        "KV {kv:?}: resident contexts after load ({resident_after_load}) exceeded 16"
    );

    // Attach zero-copy `reshape` readers for every carried KV state (all 48 states across 24 layers).
    let state_inputs: Vec<_> = compiled_graph.state().map(|(id, _)| id).collect();
    assert_eq!(
        state_inputs.len(),
        2 * LAYERS,
        "24 layers produce 48 K/V carried states"
    );
    let reader_entries: Vec<_> = state_inputs
        .iter()
        .map(|&state_id| {
            let reader_graph = single_state_reader(&compiled_graph, state_id);
            let reader_prog =
                compile_single(&reader_graph, target, &options).expect("state reader compiles");
            engine
                .add_entry(exe, &reader_prog)
                .expect("state reader attaches with zero extra kernels")
        })
        .collect();
    assert_eq!(
        engine.device().kernels_loaded(),
        kernels_after_load,
        "zero-copy state readers must not load extra kernels"
    );

    // Two consecutive 64-token chunks (`pos 0..64`, then `pos 64..128` reading the KV written by step 0).
    let prompt: Vec<i32> = (0..2 * TOKENS)
        .map(|i| 100 + ((i as i32 * 97 + 13) % 8000))
        .collect();
    let steps = [
        TokenStep::new(&prompt[..TOKENS], 0),
        TokenStep::new(&prompt[TOKENS..], TOKENS),
    ];
    let embed_weight = match store
        .get("model.embed_tokens.weight")
        .expect("embedding weight in store")
    {
        WeightEntry::Dense(dense) => dense,
        WeightEntry::Packed(_) => panic!("embedding weight is dense BF16"),
    };
    let embed_dim = embed_weight.shape()[1];
    let embed_bytes = embed_weight.bytes().as_slice();
    // If `compile_single` hoisted the embedding gather into a `hostedrows.*` slot on `compiled_graph`,
    // supply those gathered BF16 rows to `eval_mapped(&compiled_graph, ...)` so the CPU oracle evaluates
    // the exact compiled narrowed-BF16 graph.
    let hosted_embed_slot: Option<SlotKey> = compiled_graph
        .inputs()
        .iter()
        .filter_map(|&id| {
            let meta = compiled_graph.meta(id);
            if matches!(meta.storage, Storage::Slot(_)) {
                let key = meta.slot_key()?;
                if key.to_string().starts_with("hostedrows.") {
                    return Some(key.clone());
                }
            }
            None
        })
        .next();
    let gather_embed = |tokens: &[i32]| -> HostTensor {
        let mut words = Vec::with_capacity(tokens.len() * embed_dim);
        for &tok in tokens {
            let row = tok as usize * embed_dim * 2;
            for &chunk in embed_bytes[row..row + embed_dim * 2].as_chunks::<2>().0 {
                words.push(u16::from_le_bytes(chunk));
            }
        }
        HostTensor::bf16(vec![1, tokens.len(), embed_dim], words)
    };
    let mut oracle_state: Vec<HostTensor> = compiled_graph
        .state()
        .map(|(id, _)| zeros_like(&compiled_graph, id))
        .collect();

    let mut step_times = Vec::with_capacity(steps.len());
    let mut oracle_times = Vec::with_capacity(steps.len());
    let mut step_evictions = Vec::with_capacity(steps.len());
    let mut worst_kv_err = 0.0f32;
    let mut worst_kv_name = String::new();
    let kv_bound = kv_normwise_bound(kv);

    for (step_idx, step) in steps.iter().enumerate() {
        let evictions_before = engine.device().hw_context_evictions();
        let started = Instant::now();
        let got_pick = engine
            .step(exe, entry, &step.inputs(), &mut NoSync)
            .unwrap_or_else(|e| panic!("KV {kv:?} step {step_idx} failed on XDNA2: {e}"))
            .to_host()
            .unwrap();
        let elapsed = started.elapsed();
        let evictions_delta = engine.device().hw_context_evictions() - evictions_before;
        step_times.push(elapsed);
        step_evictions.push(evictions_delta);

        assert!(
            engine.device().peak_resident_hw_contexts() <= 16,
            "peak resident contexts exceeded 16 during step {step_idx}"
        );
        assert!(
            engine.device().resident_hw_contexts() <= 16,
            "resident contexts exceeded 16 after step {step_idx}"
        );

        let mut oracle_slots = step.slots();
        if let Some(ref key) = hosted_embed_slot {
            let chunk = &prompt[step_idx * TOKENS..(step_idx + 1) * TOKENS];
            oracle_slots.push((key.clone(), gather_embed(chunk)));
        }
        let oracle_started = Instant::now();
        let (want_pick, next_oracle_state) =
            eval_mapped(&compiled_graph, &store, &map, &oracle_slots, &oracle_state);
        oracle_times.push(oracle_started.elapsed());
        oracle_state = next_oracle_state;

        let got_pair = got_pick.as_i32().expect("greedy pick is I32[1, 1, 2]");
        let want_pair = want_pick
            .as_i32()
            .expect("oracle greedy pick is I32[1, 1, 2]");
        assert_eq!(got_pair.len(), 2);
        assert_eq!(
            got_pair[1], -1,
            "KV {kv:?} step {step_idx}: non-finite logit flagged at index {}",
            got_pair[1]
        );
        assert_eq!(
            want_pair[1], -1,
            "KV {kv:?} step {step_idx}: oracle flagged non-finite logit at index {}",
            want_pair[1]
        );
        assert_eq!(
            got_pair[0], want_pair[0],
            "KV {kv:?} step {step_idx}: greedy pick mismatch (xdna={} vs oracle={})",
            got_pair[0], want_pair[0]
        );

        // Read back all 48 KV states and verify each against the CPU oracle.
        for ((&state_id, &reader_entry), want_tensor) in
            state_inputs.iter().zip(&reader_entries).zip(&oracle_state)
        {
            let name = compiled_graph.meta(state_id).name().unwrap().into_owned();
            let got_tensor = engine
                .step(exe, reader_entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .to_host()
                .unwrap();
            let got_f32 = got_tensor.to_f32().unwrap();
            let want_f32 = want_tensor.to_f32().unwrap();
            assert!(
                want_f32.iter().copied().any(|v| v.abs() > 1e-4),
                "KV {kv:?} step {step_idx} state {name}: non-degenerate oracle state expected"
            );
            let err = poot_test_util::check_close_normwise(&got_f32, &want_f32, kv_bound)
                .unwrap_or_else(|off| {
                    panic!(
                        "KV {kv:?} step {step_idx} state {name}: normwise error {off} exceeded {kv_bound}"
                    )
                });
            if err > worst_kv_err {
                worst_kv_err = err;
                worst_kv_name = format!("step{step_idx}:{name}");
            }
        }
    }

    let peak_resident = engine.device().peak_resident_hw_contexts();
    let total_evictions = engine.device().hw_context_evictions();
    assert!(
        total_evictions > 0,
        "KV {kv:?}: expected hardware-context evictions across {kernels_after_load} kernels"
    );
    assert!(
        peak_resident <= 16,
        "KV {kv:?}: peak resident hardware contexts {peak_resident} exceeded 16"
    );

    println!(
        "SC-002 RECEIPT (KV {kv:?}): layers={LAYERS}, regions={total_regions}, \
         distinct_kernels={kernels_after_load}, peak_resident={peak_resident}, \
         evictions_step0={}, evictions_step1={}, total_evictions={total_evictions}, \
         compile={compile_time:?}, load_weights={load_weights_time:?}, add_entry={add_entry_time:?}, \
         step0={:?}, step1={:?}, oracle0={:?}, oracle1={:?}, \
         worst_kv_err={worst_kv_err:.3e} ({worst_kv_name}, bound {kv_bound})",
        step_evictions[0],
        step_evictions[1],
        step_times[0],
        step_times[1],
        oracle_times[0],
        oracle_times[1],
    );

    engine.unload(exe).unwrap();
}

/// POOT-1738 SC-002: real 24-layer Qwen2.5-0.5B wide step (`64` tokens, capacity `256`, `BF16` weights,
/// greedy sampling head) with `F32` KV cache (1,428 NPU regions over 54 distinct linked artifacts, with
/// embedding rows hosted on the CPU by `hosted_gather`) loads and replays twice on `/dev/accel/accel0`
/// within the 16-context hardware ceiling, matching the CPU oracle on every KV state and greedy pick.
///
/// Mutation: disable eviction in `ContextTable::evict_one` (return `false`) and set
/// `MAX_RESIDENT_HW_CONTEXTS = 64`; the 17th distinct artifact fails with
/// `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22)`.
#[test]
fn qwen2_5_0_5b_24_layer_step_f32_kv_replays_within_sixteen_contexts_on_xdna2() {
    verify_24_layer_qwen2_step(KvDtype::F32, 54);
}

/// POOT-1738 SC-002 (`BF16` KV): same 24-layer Qwen2.5-0.5B wide step with `BF16` KV cache (1,476 NPU
/// regions over 55 distinct linked artifacts, with embedding rows hosted on the CPU by `hosted_gather`)
/// loads and replays twice on `/dev/accel/accel0` within the 16-context hardware ceiling, matching the CPU
/// oracle on every KV state and greedy pick.
#[test]
fn qwen2_5_0_5b_24_layer_step_bf16_kv_replays_within_sixteen_contexts_on_xdna2() {
    verify_24_layer_qwen2_step(KvDtype::Bf16, 55);
}
