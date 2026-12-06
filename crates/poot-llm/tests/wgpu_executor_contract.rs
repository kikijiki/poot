//! Card 546a acceptance: a qwen2-shaped decode step with KV state (and a prefill entry sharing that
//! state) is traced, compiled through `compile_staged`, loaded into `Engine<WgpuDevice>` through the
//! object-safe `Executor`, stepped, and compared with the CPU oracle (`poot_eval::eval`).
//!
//! No `Executor::read_state` exists: state correctness is checked two ways, both
//! through production step outputs - (1) a decode/prefill entry's own output already depends on the
//! KV state it reads (attention over the cache), so a wrong state value desyncs every later step
//! from the oracle; (2) a dedicated "state probe" entry, declared with the identical state name/aval/
//! storage so it shares the real entries' buffer, whose own graph output IS the state
//! value - an ordinary production entry, not a test-only accessor.

use poot_graph_ir::test_support::const_weights::ConstWeights;
use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_executor::{
    BindError, DeviceLoadError, Executor, ExecutorStats, NoSync, StateScope, StepInputs,
};
use poot_executor_parity::assert_within_class;
use poot_graph_ir::{
    Graph, PackedSourceName, Slot, SlotKey, StateRole, Storage, TensorType, ValueId,
};
use poot_graph_plan::test_support::{gpu_caps, gpu_caps_mut};
use poot_graph_plan::{CompileOptions, Target};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::test_support::dense::{Dense, Family, step};
use poot_quant::format::{GroupMap, WeightFormat};
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_quant::{PackedComponentRef, StoredBytes};
use poot_tensor::{DType, HostTensor, HostView};
use poot_test_util::assert_close_rel;
use poot_weights::WeightMap;
use poot_wgpu_device::device::WgpuDevice;

const CAP: usize = 8;

fn dense() -> Dense {
    Dense::new(Family::Qwen2)
        .vocab(32)
        .dims(16, 32, 2)
        .heads(4, 2)
        .head_dim(4)
        .max_positions(16)
}

/// `dense`'s one-token decode step over `cap` positions, as `Model::trace` returns it.
fn decode_graph(dense: &Dense, cap: usize) -> Graph {
    dense
        .f32_model()
        .model
        .trace(
            &StepSpec::step(step(1, 1, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

/// `dense`'s `n`-token prefill step over `cap` positions, logits of the last token.
fn prefill_graph(dense: &Dense, n: usize, cap: usize) -> Graph {
    dense
        .f32_model()
        .model
        .trace(
            &StepSpec::step(step(1, n, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.1
        })
        .collect()
}

/// Deterministic const data by name; the prefill's causal mask is causal.
fn const_data(name: &str, shape: &[usize]) -> Vec<f32> {
    let n = shape.iter().product::<usize>();
    if name == "causal.mask" {
        let l = shape[shape.len() - 1];
        return (0..n)
            .map(|i| if i % l <= i / l { 0.0 } else { -1.0e9 })
            .collect();
    }
    let seed = name.bytes().fold(1469598103934665603u64, |h, c| {
        (h ^ c as u64).wrapping_mul(1099511628211)
    });
    fill(n, seed)
}

/// A store holding every const the graphs name, as F32 stored tensors.
fn store_for(graphs: &[&Graph]) -> WeightStore {
    let mut entries: HashMap<String, Vec<usize>> = HashMap::new();
    for g in graphs {
        for &id in g.inputs() {
            let meta = g.meta(id);
            if meta.storage == Storage::Const {
                entries.insert(meta.name().unwrap().into_owned(), meta.aval.shape.clone());
            }
        }
    }
    let mut builder = WeightStore::builder();
    for (name, shape) in entries {
        let bytes: Vec<u8> = const_data(&name, &shape)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let dense = DenseWeight::try_new(DType::F32, shape, StoredBytes::from(bytes)).unwrap();
        builder.insert(name, WeightEntry::Dense(dense)).unwrap();
    }
    builder.build()
}

/// `graphs` renamed for one executable's weight map over `store` (see [`ConstWeights`]), and that map.
fn bind_graphs(store: &WeightStore, graphs: &[&Graph]) -> (Vec<Graph>, Arc<WeightMap>) {
    let mut weights = ConstWeights::new(store);
    let named = graphs.iter().map(|g| weights.graph(g)).collect();
    (named, Arc::new(weights.map()))
}

fn wgpu_target(device: &WgpuDevice) -> Target {
    use poot_executor::Device;
    device.target()
}

fn staged(g: &Graph, target: Target) -> poot_graph_plan::staged::StagedProgram {
    let g = g.clone();
    poot_graph_plan::test_support::compile_single(
        &g,
        target,
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .unwrap()
}

/// One step's slot values: `tokens` at positions `start..`, as each slot's declared dtype.
struct SlotValue {
    key: SlotKey,
    shape: Vec<usize>,
    f32s: Vec<f32>,
    i32s: Vec<i32>,
    dtype: DType,
}

fn slot_values(g: &Graph, tokens: &[u32], start: usize) -> Vec<SlotValue> {
    g.inputs()
        .iter()
        .filter_map(|&id| {
            let meta = g.meta(id);
            let Storage::Slot(slot) = meta.storage else {
                return None;
            };
            let TensorType { shape, dtype } = meta.aval.clone();
            let values: Vec<f64> = match slot {
                Slot::Token => tokens.iter().map(|&t| t as f64).collect(),
                // Card 550: `Slot::Pos` is `[rows, tokens]`: `[1,1] = [pos]` for a decode step, or
                // `[1,n] = [start, start+1, .., start+n-1]` for this one-shot prefill (always
                // `start=0` at every call site here, matching the mask's in-graph computation).
                Slot::Pos => {
                    let tokens_axis = *shape.last().unwrap_or(&1);
                    (0..tokens_axis).map(|i| (start + i) as f64).collect()
                }
                other => panic!("qwen2 test graph has no {other:?} slot"),
            };
            Some(SlotValue {
                key: meta.slot_key().unwrap().clone(),
                shape,
                f32s: values.iter().map(|&v| v as f32).collect(),
                i32s: values.iter().map(|&v| v as i32).collect(),
                dtype,
            })
        })
        .collect()
}

fn view(v: &SlotValue) -> HostView<'_> {
    match v.dtype {
        DType::F32 => {
            HostView::new(DType::F32, v.f32s.len(), bytemuck::cast_slice(&v.f32s)).unwrap()
        }
        DType::I32 => {
            HostView::new(DType::I32, v.i32s.len(), bytemuck::cast_slice(&v.i32s)).unwrap()
        }
        other => panic!("unexpected slot dtype {other:?}"),
    }
}

fn step_inputs(values: &[SlotValue]) -> StepInputs<'_> {
    let mut inputs = StepInputs::new();
    for v in values {
        inputs.push(v.key.clone(), &v.shape, view(v));
    }
    inputs
}

/// The CPU oracle for one step: returns the output and advances `state` (by state name).
fn oracle_step(
    g: &Graph,
    store: &WeightStore,
    values: &[SlotValue],
    state: &mut HashMap<String, HostTensor>,
) -> Vec<f32> {
    let mut inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        let value = match meta.storage {
            Storage::Const => {
                let name = meta.name().unwrap();
                let WeightEntry::Dense(dense) = store.get(name.as_ref()).unwrap() else {
                    unreachable!()
                };
                let data: Vec<f32> = bytemuck_f32(dense.bytes().as_slice());
                Value::from(HostTensor::f32(meta.aval.shape.clone(), data))
            }
            Storage::State => Value::from(
                state
                    .entry(meta.name().unwrap().into_owned())
                    .or_insert_with(|| {
                        HostTensor::zeros_of(meta.aval.dtype, meta.aval.shape.clone())
                    })
                    .clone(),
            ),
            Storage::Computed(c) => Value::from(c.tensor().expect("a typed constant is exact")),
            Storage::Slot(_) => {
                let key = meta.slot_key().unwrap();
                let v = values.iter().find(|v| &v.key == key).unwrap();
                Value::from(match v.dtype {
                    DType::I32 => HostTensor::i32(v.shape.clone(), v.i32s.clone()),
                    _ => HostTensor::f32(v.shape.clone(), v.f32s.clone()),
                })
            }
            Storage::Device => unreachable!(),
        };
        inputs.insert(id, value);
    }
    let evaluation = eval(g, &inputs, EvalOptions::default()).unwrap();
    for ((si, _), t) in g.state().zip(evaluation.state) {
        state.insert(
            g.meta(si).name().unwrap().into_owned(),
            t.into_host().expect("dense state tensor"),
        );
    }
    evaluation
        .output
        .into_host()
        .expect("dense output")
        .as_f32()
        .unwrap()
        .to_vec()
}

fn bytemuck_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A graph whose sole output is one named state value: a production entry an `Executor` steps like
/// any other, which happens to let the test read a state buffer through its real step output
/// (no `read_state` accessor exists, and this is not one - it is the same binder,
/// commit and readback path every other entry uses).
fn state_probe_graph(name: &str, aval: TensorType, role: StateRole) -> Graph {
    let b = poot_graph_ir::Builder::for_tests();
    let state = b.state_input(name, aval, role).unwrap();
    b.finish(poot_graph_ir::Outputs::new(state).with_state(&[(state, state)]))
        .unwrap()
}

fn require_wgpu() -> Option<WgpuDevice> {
    poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Wgpu,
        WgpuDevice::new(),
    )
}

/// POOT-1100 LP-3 (wgpu): `Device::write_with` puts every byte at its address across staging chunks. A
/// buffer of two `WRITE_CHUNK_BYTES` and an odd tail is written whole and again from an unaligned offset,
/// then read back.
/// Mutation: in `WgpuContext::write_with` queue chunk `k` at `offset + done - 4` (one word early); the
/// read-back differs and this row goes red.
#[test]
fn lp3_wgpu_write_with_is_exact_across_staging_chunks() {
    let Some(mut device) = require_wgpu() else {
        return;
    };
    poot_executor_parity::write_probe::chunked_write_is_exact(
        &mut device,
        poot_wgpu_runtime::WRITE_CHUNK_BYTES,
        3,
    );
}

/// POOT-1065: the wgpu device reports what it could still allocate right now, read from
/// `VK_EXT_memory_budget`, and the figure is a part of the open-time ceiling, not the ceiling repeated.
/// Mutation: `free_memory_bytes` returns `None` (Unknown) and the first assertion goes red; returns
/// `u64::MAX` and the ceiling assertion goes red.
#[test]
fn the_wgpu_device_reports_live_free_memory_within_its_open_time_ceiling() {
    use poot_executor::Device;
    let Some(device) = require_wgpu() else {
        return;
    };
    let ceiling = gpu_caps(&device.target())
        .memory_budget_bytes
        .expect("the wgpu device queried its heap budget at open");
    let free = device
        .free_memory_bytes()
        .expect("the wgpu device reports live free memory");
    assert!(
        free > 0,
        "a device with no free memory cannot run this test"
    );
    assert!(
        free <= ceiling,
        "free {free} is over the open-time ceiling {ceiling}"
    );
}

/// SC-001 (fix: wgpu only): a qwen2 decode entry on `Box<dyn Executor>` matches the CPU oracle for
/// every step of a full cache, and capture is the default: one recording after `CAP` replayed steps.
#[test]
fn qwen2_decode_on_the_contract_matches_the_oracle_and_records_once() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut exec: Box<dyn Executor> = Box::new(poot_executor::Engine::new(device));
    let g = decode_graph(&dense(), CAP);
    let store = store_for(&[&g]);
    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = exec
        .load_weights(Arc::new(store.clone()), map, None)
        .unwrap();
    let program = staged(&named[0], target);
    let class = program.numerics_class();
    let decode = exec.add_entry(exe, &program).unwrap();
    let mut oracle_state = HashMap::new();
    for pos in 0..CAP {
        let token = ((pos * 7 + 3) % 32) as u32;
        let values = slot_values(&g, &[token], pos);
        let expected = oracle_step(&g, &store, &values, &mut oracle_state);
        let got = {
            let mut out = exec
                .step(exe, decode, &step_inputs(&values), &mut NoSync)
                .unwrap();
            bytemuck_f32(&out.read().unwrap())
        };
        assert_within_class(class, "qwen2 decode step", &got, &expected);
    }
    let ExecutorStats { recordings, .. } = exec.stats();
    assert_eq!(recordings, 1, "one entry, one recording after 8 steps");
}

/// SC-004 (Z5) + SC-010: a prefill entry and a decode entry share state by (name, aval, storage).
/// Prefill then decode steps match the oracle; `reset_state(All)` zeroes the state without
/// re-recording (checked by a fresh decode step from position 0 matching a from-zero oracle, and by
/// the state-probe entry's own output reading zero bytes).
#[test]
fn prefill_and_decode_entries_share_state_and_reset_without_rerecording() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let n = 3;
    let prefill_g = prefill_graph(&dense(), n, CAP);
    let decode_g = decode_graph(&dense(), CAP);
    let store = Arc::new(store_for(&[&prefill_g, &decode_g]));
    let (named, map) = bind_graphs(&store, &[&prefill_g, &decode_g]);
    let exe = engine.load_weights(store.clone(), map, None).unwrap();
    let prefill_program = staged(&named[0], target);
    let decode_program = staged(&named[1], target);
    let prefill_class = prefill_program.numerics_class();
    let decode_class = decode_program.numerics_class();
    // The KV state the probes read is written by both entries.
    let state_class = prefill_class.max(decode_class);
    let prefill = engine.add_entry(exe, &prefill_program).unwrap();
    let decode = engine.add_entry(exe, &decode_program).unwrap();

    // One state-probe entry per KV state name, sharing the real entries' buffers.
    let mut probes = Vec::new();
    for &id in decode_g.inputs() {
        let meta = decode_g.meta(id);
        if meta.storage == Storage::State {
            let name = meta.name().unwrap().into_owned();
            let role = decode_g.state_role(id).expect("a state input has a role");
            let probe_graph = state_probe_graph(&name, meta.aval.clone(), role);
            let probe = engine
                .add_entry(exe, &staged(&probe_graph, target))
                .unwrap();
            probes.push((name, probe, meta.aval.numel() * 4));
        }
    }

    for round in 0..2 {
        let mut oracle_state = HashMap::new();
        let prompt: Vec<u32> = (0..n as u32).map(|t| (t * 11 + 2 + round) % 32).collect();
        let values = slot_values(&prefill_g, &prompt, 0);
        let expected = oracle_step(&prefill_g, &store, &values, &mut oracle_state);
        let got = bytemuck_f32(
            &engine
                .step(exe, prefill, &step_inputs(&values), &mut NoSync)
                .unwrap()
                .read()
                .unwrap(),
        );
        assert_within_class(prefill_class, "prefill", &got, &expected);
        for pos in n..CAP {
            let values = slot_values(&decode_g, &[((pos * 3 + 1) % 32) as u32], pos);
            let expected = oracle_step(&decode_g, &store, &values, &mut oracle_state);
            let got = bytemuck_f32(
                &engine
                    .step(exe, decode, &step_inputs(&values), &mut NoSync)
                    .unwrap()
                    .read()
                    .unwrap(),
            );
            assert_within_class(decode_class, "decode", &got, &expected);
        }
        for &(ref name, probe, _) in &probes {
            let got = bytemuck_f32(
                &engine
                    .step(exe, probe, &StepInputs::new(), &mut NoSync)
                    .unwrap()
                    .read()
                    .unwrap(),
            );
            let expected = oracle_state[name].as_f32().unwrap().to_vec();
            assert_within_class(state_class, "KV state probe", &got, &expected);
        }
        engine.reset_state(exe, StateScope::All).unwrap();
        for &(_, probe, bytes) in &probes {
            let got = engine
                .step(exe, probe, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .read()
                .unwrap();
            assert_eq!(
                got,
                vec![0u8; bytes],
                "state not zeroed after reset_state(All)"
            );
        }
    }
    let ExecutorStats { recordings, .. } = engine.stats();
    // prefill + decode + one probe per KV state pair, each recorded exactly once.
    assert_eq!(recordings, 2 + probes.len() as u64);
}

/// SC-017: removing a prefill entry (`remove_entry`) returns its arena bytes to the counters, and the
/// decode entry sharing the executable still replays with `stats().recordings` unchanged.
#[test]
fn remove_entry_frees_its_arena_and_leaves_the_other_entry_unaffected() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let n = 3;
    let prefill_g = prefill_graph(&dense(), n, CAP);
    let decode_g = decode_graph(&dense(), CAP);
    let store = Arc::new(store_for(&[&prefill_g, &decode_g]));
    let (named, map) = bind_graphs(&store, &[&prefill_g, &decode_g]);
    let exe = engine.load_weights(store.clone(), map, None).unwrap();
    let prefill = engine.add_entry(exe, &staged(&named[0], target)).unwrap();
    let decode = engine.add_entry(exe, &staged(&named[1], target)).unwrap();

    // Step both so each records once (recordings is otherwise 0 and the "unchanged" assertion below
    // would be vacuous).
    let prompt: Vec<u32> = (0..n as u32).collect();
    let values = slot_values(&prefill_g, &prompt, 0);
    engine
        .step(exe, prefill, &step_inputs(&values), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    let values = slot_values(&decode_g, &[1], n);
    engine
        .step(exe, decode, &step_inputs(&values), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();

    let before = engine.stats();
    let decode_recordings_before = before.recordings;
    engine.remove_entry(exe, prefill).unwrap();
    let after = engine.stats();

    let bytes =
        |s: &ExecutorStats| -> u64 { s.memory.iter().map(|&(_, snap)| snap.live_bytes).sum() };
    assert!(
        bytes(&after) < bytes(&before),
        "remove_entry must free the prefill entry's arena bytes: before={}, after={}",
        bytes(&before),
        bytes(&after)
    );
    // The decode entry's own recording is untouched; stats() is a sum over live entries, so removing
    // the prefill entry's contribution (1 recording) must drop the total by exactly 1, not disturb
    // the decode entry's.
    assert_eq!(
        after.recordings,
        decode_recordings_before - 1,
        "removing the prefill entry must drop only its own recording from the aggregate"
    );

    // The decode entry still replays with its recording count unchanged.
    let values = slot_values(&decode_g, &[2], n + 1);
    engine
        .step(exe, decode, &step_inputs(&values), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(
        engine.stats().recordings,
        after.recordings,
        "the decode entry must replay, not re-record, after the sibling entry was removed"
    );
}

/// Card 547a SC-002: dropping every buffer reads zero on the wgpu runtime, and `unload` on the wgpu
/// engine reads zero through `Engine::stats().memory` (which reads the device's own runtime counters,
/// not an engine-side tally, so this is a real release, not a bookkeeping no-op).
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree): in
/// `WgpuContext::tag_alloc` (`crates/poot-wgpu-runtime/src/context/counters.rs`), made every `BufferRole::Weight`
/// allocation also record (and immediately `std::mem::forget`) a second, never-released guard for the
/// same bytes, so that role's live bytes never return to zero. Result: RED -
/// `role Weight must read zero live bytes after unload, got 23616` (`left: 23616, right: 0`), the
/// leaked extra Weight-role allocation surviving `unload`. Reverted: GREEN.
#[test]
fn unload_on_the_wgpu_engine_reads_zero_memory() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let n = 3;
    let prefill_g = prefill_graph(&dense(), n, CAP);
    let decode_g = decode_graph(&dense(), CAP);
    let store = Arc::new(store_for(&[&prefill_g, &decode_g]));
    let (named, map) = bind_graphs(&store, &[&prefill_g, &decode_g]);
    let exe = engine.load_weights(store.clone(), map, None).unwrap();
    let prefill = engine.add_entry(exe, &staged(&named[0], target)).unwrap();
    let decode = engine.add_entry(exe, &staged(&named[1], target)).unwrap();
    let prompt: Vec<u32> = (0..n as u32).collect();
    let values = slot_values(&prefill_g, &prompt, 0);
    engine
        .step(exe, prefill, &step_inputs(&values), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    let values = slot_values(&decode_g, &[1], n);
    engine
        .step(exe, decode, &step_inputs(&values), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();

    let before = engine.stats();
    let total_before: u64 = before.memory.iter().map(|&(_, snap)| snap.live_bytes).sum();
    assert!(
        total_before > 0,
        "fixture must have live allocations before unload"
    );

    engine.unload(exe).unwrap();
    let after = engine.stats();
    for &(role, snapshot) in &after.memory {
        assert_eq!(
            snapshot.live_bytes, 0,
            "role {role:?} must read zero live bytes after unload, got {}",
            snapshot.live_bytes
        );
    }
}

/// SC-004 (schema mismatch): an entry whose state has an existing name but another aval is refused
/// at `add_entry`.
#[test]
fn state_with_same_name_and_other_aval_is_refused() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let g = decode_graph(&dense(), CAP);
    let other = decode_graph(&dense(), CAP + 4);
    let store = Arc::new(store_for(&[&g, &other]));
    let (named, map) = bind_graphs(&store, &[&g, &other]);
    let exe = engine.load_weights(store, map, None).unwrap();
    engine.add_entry(exe, &staged(&named[0], target)).unwrap();
    let err = engine
        .add_entry(exe, &staged(&named[1], target))
        .unwrap_err();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::StateSchema { .. })),
        "{err}"
    );
}

/// SC-004 (round-2, F9): a mid-load refusal rolls back whatever `add_entry` had already
/// allocated, and the executable's existing entry still replays afterward with `stats()` unchanged.
/// `state_with_same_name_and_other_aval_is_refused`'s fixture never actually exercises the rollback
/// (every one of `other`'s states already exists by name, so `StateSchema` fires before any new
/// allocation - round 2's own probe: disabling the rollback left all 18 tests green). Here the
/// second entry's graph declares a brand-new state "c" BEFORE the mismatched "b", so `load_entry`
/// allocates "c" for real, then fails on "b" - the rollback has something to undo.
///
/// Mutation: drop the truncate/retain block in `add_entry`; "c"'s buffer stays charged to the
/// executable (`stats().memory`'s `State` role grows) and the row goes red.
#[test]
fn mid_load_refusal_rolls_back_a_newly_allocated_state_and_leaves_the_existing_entry_unaffected() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    // g1: states "a" and "b" (shape [2]) - the executable's existing resident state.
    let b1 = poot_graph_ir::Builder::for_tests();
    let a1 = b1
        .state_input("a", TensorType::f32(vec![2]), StateRole::Recurrent)
        .unwrap();
    let b1_state = b1
        .state_input("b", TensorType::f32(vec![2]), StateRole::Recurrent)
        .unwrap();
    let out1 = b1
        .binary(poot_graph_ir::ElementwiseBinOp::Add, a1, b1_state)
        .unwrap();
    let g1 = b1
        .finish(poot_graph_ir::Outputs::new(out1).with_state(&[(a1, a1), (b1_state, b1_state)]))
        .unwrap();

    // g2: a brand-new state "c" declared first (so load_entry allocates it before reaching "b"),
    // then "b" at a mismatched shape ([3], not g1's [2]) to force the refusal.
    let b2 = poot_graph_ir::Builder::for_tests();
    let c2 = b2
        .state_input("c", TensorType::f32(vec![2]), StateRole::Recurrent)
        .unwrap();
    let b2_state = b2
        .state_input("b", TensorType::f32(vec![3]), StateRole::Recurrent)
        .unwrap();
    let g2 = b2
        .finish(poot_graph_ir::Outputs::new(c2).with_state(&[(c2, c2), (b2_state, b2_state)]))
        .unwrap();

    let store = Arc::new(WeightStore::builder().build());
    let (named, map) = bind_graphs(&store, &[&g1, &g2]);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &staged(&named[0], target)).unwrap();
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    let before = engine.stats();
    assert_eq!(before.recordings, 1, "the first step records once");

    let err = engine
        .add_entry(exe, &staged(&named[1], target))
        .unwrap_err();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::StateSchema { .. })),
        "{err}"
    );
    let after_refusal = engine.stats();
    // Only `live_bytes` is a rollback claim: `peak_bytes`/`allocations` are monotonic by design
    // (Card 547a) - "c"'s buffer really was allocated once, however briefly, so its peak and count
    // stay recorded even after the rollback frees it.
    let live_bytes = |stats: &poot_executor::ExecutorStats| -> Vec<_> {
        stats
            .memory
            .iter()
            .map(|&(role, snapshot)| (role, snapshot.live_bytes))
            .collect()
    };
    assert_eq!(
        live_bytes(&after_refusal),
        live_bytes(&before),
        "a refused add_entry must roll back the new state \"c\" it already allocated"
    );
    assert_eq!(
        (after_refusal.recordings, after_refusal.replays),
        (before.recordings, before.replays),
        "a refused add_entry on a different entry must not touch the existing entry's counters"
    );

    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap()
        .read()
        .unwrap();
    let after_replay = engine.stats();
    assert_eq!(
        after_replay.recordings, before.recordings,
        "the existing entry still replays (not re-records) after the refused sibling add"
    );
}

/// The binder's typed refusals (Card 620 folded into 546a, SC-011/SC-006/SC-012) and the target
/// check (SC-014).
#[test]
fn binder_and_target_refusals_are_typed() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let g = decode_graph(&dense(), CAP);
    let store = Arc::new(store_for(&[&g]));
    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine.load_weights(store, map, None).unwrap();
    let decode = engine.add_entry(exe, &staged(&named[0], target)).unwrap();
    let values = slot_values(&g, &[1], 0);

    let missing = step_inputs(&values[1..]);
    let err = engine
        .step(exe, decode, &missing, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::Missing { .. })),
        "{err}"
    );

    let mut unknown = step_inputs(&values);
    let zero = [0i32];
    unknown.push(
        SlotKey::new(Slot::SlotMap, None),
        &[],
        HostView::new(DType::I32, 0, bytemuck::cast_slice(&zero[..0])).unwrap(),
    );
    let err = engine
        .step(exe, decode, &unknown, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::Unknown { .. })),
        "{err}"
    );

    // `Slot::Pos` (`[1,1]`) is the shape-mismatch target - a `[1]` shape still carries one element, so a check that only compared
    // element count (not shape) would miss it (the SC-011 concern this row guards).
    let mut short = StepInputs::new();
    let short_shape = [1usize];
    for v in &values {
        if v.key.role() == Slot::Pos {
            short.push(
                v.key.clone(),
                &short_shape,
                HostView::new(DType::I32, 1, bytemuck::cast_slice(&v.i32s[..1])).unwrap(),
            );
        } else {
            short.push(v.key.clone(), &v.shape, view(v));
        }
    }
    let err = engine.step(exe, decode, &short, &mut NoSync).err().unwrap();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::Shape { .. })),
        "{err}"
    );

    // SC-006 / POOT-725 SC-002: an f32 value bound to the declared-I32 `Slot::Pos` (same shape and element
    // count) must be refused by dtype lane, a typed `BindError::Lane`, rather than silently converted by the
    // binder: there is no f32 lane an index could ride.
    //
    // Mutation: let `lanes::lane_holds_host` accept any view for an I32 lane and drop the dtype check in
    // `binder::check_input`; the f32 `Pos` binds and this row goes red.
    let i32_slot = values
        .iter()
        .find(|v| v.dtype == DType::I32 && v.key.role() == Slot::Pos)
        .expect("qwen2 decode graph has an I32 `Slot::Pos`")
        .key
        .clone();
    let others: Vec<&SlotValue> = values.iter().filter(|v| v.key != i32_slot).collect();
    let i32_value = values.iter().find(|v| v.key == i32_slot).unwrap();

    let mut wrong_lane = StepInputs::new();
    for v in &others {
        wrong_lane.push(v.key.clone(), &v.shape, view(v));
    }
    let as_f32 = [i32_value.i32s[0] as f32];
    wrong_lane.push(
        i32_slot.clone(),
        &i32_value.shape,
        HostView::new(DType::F32, 1, bytemuck::cast_slice(&as_f32)).unwrap(),
    );
    let err = engine
        .step(exe, decode, &wrong_lane, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::Lane { .. })),
        "{err}"
    );

    // POOT-726 SC-003: the graph declares `Slot::Pos` in `[0, capacity)` (the tracer's `Step`), so a
    // position at the capacity is refused at bind, a typed `BindError::Range` naming the word, before
    // any dispatch (the engine's replay counter does not move). The in-range position binds.
    //
    // Mutation: skip the `slot.range` check in `binder::check_input`; the step runs and this row
    // goes red.
    let replays_before = engine.stats().replays;
    let mut out_of_range = StepInputs::new();
    for v in &others {
        out_of_range.push(v.key.clone(), &v.shape, view(v));
    }
    let at_capacity = [i32::try_from(CAP).unwrap()];
    out_of_range.push(
        i32_slot.clone(),
        &i32_value.shape,
        HostView::new(DType::I32, 1, bytemuck::cast_slice(&at_capacity)).unwrap(),
    );
    let err = engine
        .step(exe, decode, &out_of_range, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(
            &err,
            poot_executor::ExecError::Bind(b)
                if matches!(&**b, BindError::Range { index: 0, value, range, .. }
                    if *value == CAP as i32 && !range.contains(*value))
        ),
        "{err}"
    );
    assert_eq!(
        engine.stats().replays,
        replays_before,
        "a refused bind dispatches nothing"
    );

    // SC-012: a tensor whose declared shape matches the slot (so a check that
    // only compared a shape prefix would miss it) but whose element count does not - a scalar slot
    // (shape `[]`, numel 1) fed a 2-element view.
    let mut wrong_numel = StepInputs::new();
    for v in &others {
        wrong_numel.push(v.key.clone(), &v.shape, view(v));
    }
    let two_i32s = [i32_value.i32s[0], i32_value.i32s[0]];
    wrong_numel.push(
        i32_slot.clone(),
        &i32_value.shape,
        HostView::new(DType::I32, 2, bytemuck::cast_slice(&two_i32s)).unwrap(),
    );
    let err = engine
        .step(exe, decode, &wrong_numel, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(&err, poot_executor::ExecError::Bind(b) if matches!(**b, BindError::ElementCount { .. })),
        "{err}"
    );

    let mut other = target;
    gpu_caps_mut(&mut other).max_grid[0] -= 1;
    let err = engine
        .add_entry(exe, &staged(&named[0], other))
        .unwrap_err();
    assert!(
        matches!(&err, poot_executor::ExecError::Load(l) if matches!(**l, DeviceLoadError::TargetMismatch(poot_executor::TargetMismatch::Program { .. }))),
        "{err}"
    );
}

/// SC-007: a two-phase state commit (a program whose state pairs are not donatable - here a straight
/// swap, `(a,b)` and `(b,a)`, matches `poot-graph-plan`'s own
/// `native_state_plan_classifies_pass_through_alias_and_identity_edges` fixture) runs through the
/// engine's explicit `Device::copy` commits and equals the oracle after 4 steps on
/// wgpu. The program has no slots, so every step binds empty `StepInputs`.
#[test]
fn two_phase_state_commit_matches_the_oracle_after_four_steps() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    // `a`/`s` start zeroed (no slots or read_state to seed them otherwise); a bias const drives both
    // away from zero each step, so the fixture is sensitive to whether the commit copy actually runs
    // (if `commits` silently no-ops, both states and the output stay zero forever instead of
    // growing). State pairs (a, new_a=s+bias) and (s, new_s=a+bias) are a true swap-plus-increment:
    // neither is donatable in place (each new value reads the *other* state, so writing one in place
    // before the other reads it would corrupt it), matching `poot-graph-plan`'s own
    // `native_state_plan_classifies_pass_through_alias_and_identity_edges` two-commit fixture.
    let b = poot_graph_ir::Builder::for_tests();
    let a = b
        .state_input("a", TensorType::f32(vec![4]), StateRole::Recurrent)
        .unwrap();
    let s = b
        .state_input("s", TensorType::f32(vec![4]), StateRole::Recurrent)
        .unwrap();
    let bias = b.constant("bias", TensorType::f32(vec![4])).unwrap();
    let output = b
        .binary(poot_graph_ir::ElementwiseBinOp::Add, a, s)
        .unwrap();
    let new_a = b
        .binary(poot_graph_ir::ElementwiseBinOp::Add, s, bias)
        .unwrap();
    let new_s = b
        .binary(poot_graph_ir::ElementwiseBinOp::Add, a, bias)
        .unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(output).with_state(&[(a, new_a), (s, new_s)]))
        .unwrap();

    let bias_value = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut builder = WeightStore::builder();
    builder
        .insert(
            "bias",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![4],
                    StoredBytes::from(
                        bias_value
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    ),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let store = Arc::new(builder.build());
    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &staged(&named[0], target)).unwrap();

    let mut oracle_a = vec![0.0f32; 4];
    let mut oracle_s = vec![0.0f32; 4];
    for _ in 0..4 {
        let expected: Vec<f32> = oracle_a.iter().zip(&oracle_s).map(|(x, y)| x + y).collect();
        let got = bytemuck_f32(
            &engine
                .step(exe, entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .read()
                .unwrap(),
        );
        assert_close_rel(&got, &expected, 1e-6);
        let next_a: Vec<f32> = oracle_s
            .iter()
            .zip(&bias_value)
            .map(|(x, y)| x + y)
            .collect();
        let next_s: Vec<f32> = oracle_a
            .iter()
            .zip(&bias_value)
            .map(|(x, y)| x + y)
            .collect();
        oracle_a = next_a;
        oracle_s = next_s;
    }
    let ExecutorStats { recordings, .. } = engine.stats();
    assert_eq!(recordings, 1, "one entry, one recording after 4 steps");
}

/// SC-h (device half, POOT-1573): a carried state whose next value is a window of a larger value (the conv window of
/// every GDN layer) plans as a view, and the commit copies it from the window's byte offset: the state evolves as the
/// oracle says over four steps. `ext = concat(s, s + bias)` is `[8, 16]`, the next state is its rows 3 to 7 (192 bytes
/// in, straddling both parts so no pass folds it), and the result reads `ext` whole. Mutation: commit from byte 0
/// (`Commit::src_offset` is `0` in `EntryLoader::load_entry`): the state never moves off its first value, and the third
/// row of the result stays equal to the first.
#[test]
fn a_state_window_commits_from_its_offset_on_wgpu() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    let b = poot_graph_ir::Builder::for_tests();
    let s = b
        .state_input("s", TensorType::f32(vec![4, 16]), StateRole::Recurrent)
        .unwrap();
    let bias = b.constant("bias", TensorType::f32(vec![4, 16])).unwrap();
    let x = b
        .binary(poot_graph_ir::ElementwiseBinOp::Add, s, bias)
        .unwrap();
    let ext = b.concat(0, &[s, x]).unwrap();
    let next = b.slice(ext, 0, 3, 7).unwrap();
    let output = b.unary(poot_graph_ir::ElementwiseUnOp::Neg, ext).unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(output).with_state(&[(s, next)]))
        .unwrap();

    let bias_value: Vec<f32> = (0..64).map(|i| 1.0 + i as f32).collect();
    let mut builder = WeightStore::builder();
    builder
        .insert(
            "bias",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![4, 16],
                    StoredBytes::from(
                        bias_value
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    ),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let store = Arc::new(builder.build());
    let planned = poot_graph_plan::compile(
        &g,
        &target,
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .unwrap();
    let window = planned
        .planned()
        .find(|(eqn, _)| eqn.out == next.id())
        .map(|(_, plan)| plan.kind());
    assert_eq!(
        window,
        Some(poot_graph_plan::PlanKind::View),
        "the window is a view of `ext`, so the commit reads it at an offset"
    );
    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &staged(&named[0], target)).unwrap();

    let mut oracle = vec![0.0f32; 64];
    for _ in 0..4 {
        let shifted: Vec<f32> = oracle.iter().zip(&bias_value).map(|(v, b)| v + b).collect();
        let ext: Vec<f32> = oracle.iter().chain(&shifted).copied().collect();
        let expected: Vec<f32> = ext.iter().map(|v| -v).collect();
        let got = bytemuck_f32(
            &engine
                .step(exe, entry, &StepInputs::new(), &mut NoSync)
                .unwrap()
                .read()
                .unwrap(),
        );
        assert_close_rel(&got, &expected, 1e-6);
        // Rows 3 to 7 of `ext`, 48 elements in.
        oracle = ext[48..112].to_vec();
    }
}

/// SC-008: a prefill fixture whose dispatch count exceeds one submit's budget (the dispatch bound of
/// `poot_executor::FlushPolicy`; a 64-layer model crosses it on dispatch count alone, cheaper to build than
/// crossing the work bound by growing the prompt - the CPU oracle below evaluates the raw, unfused
/// graph, so a longer prompt costs it quadratically) splits into several real `submit_cached` calls,
/// and its output still matches the CPU oracle (the split is a host-side batching detail, never a
/// semantic difference).
#[test]
fn many_layer_prefill_splits_submits_by_dispatch_count_and_matches_the_oracle() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    // Many thin layers, not a long prompt: the `FlushPolicy` dispatch bound (1024 dispatches) is a dispatch-count bound
    // independent of per-dispatch size, and each layer contributes a roughly fixed equation count -
    // cheaper to cross than the work bound by growing `n` (the CPU oracle below evaluates the raw,
    // unfused graph, so its cost would grow with any larger prompt length).
    let cfg = dense().dims(16, 32, 64);
    let n = 8;
    let cap = n;
    let prefill_g = prefill_graph(&cfg, n, cap);
    let store = store_for(&[&prefill_g]);
    let (named, map) = bind_graphs(&store, &[&prefill_g]);
    let exe = engine
        .load_weights(Arc::new(store.clone()), map, None)
        .unwrap();
    let program = staged(&named[0], target);
    let class = program.numerics_class();
    let prefill = engine.add_entry(exe, &program).unwrap();
    let prompt: Vec<u32> = (0..n as u32).map(|t| t % 32).collect();
    let values = slot_values(&prefill_g, &prompt, 0);
    let mut oracle_state = HashMap::new();
    let expected = oracle_step(&prefill_g, &store, &values, &mut oracle_state);
    let submits_before = engine.device().context().submits();
    let got = bytemuck_f32(
        &engine
            .step(exe, prefill, &step_inputs(&values), &mut NoSync)
            .unwrap()
            .read()
            .unwrap(),
    );
    let submits_after = engine.device().context().submits();
    assert_within_class(class, "many-layer prefill", &got, &expected);
    assert!(
        submits_after - submits_before > 1,
        "a {n}-token prefill's recorded run must split into more than one submit_cached call \
         (submits before={submits_before}, after={submits_after}); the dispatch work weight must \
         be too small to exceed the FlushPolicy work or dispatch bound for this shape"
    );
}

/// SC-008: a fixture whose dispatch *count* stays far under the `FlushPolicy` dispatch bound but
/// whose summed `Dispatch::work` crosses its work bound on its own - the prior dispatch-count fixture
/// never exercises this (an "ignore `Dispatch::work`" probe stayed green against it). a dispatch's planned work (`Dispatch::work`) is its share of the equation's OUTPUT element count only, never the
/// contracted dimension, so a single-layer decode step with a huge `vocab` crosses the work bound in
/// the lm_head matmul's one equation while the real FLOPs (vocab * hidden) and the CPU oracle's cost
/// stay small, since hidden/layers/cap all stay tiny.
#[test]
fn single_decode_step_crosses_flush_work_by_summed_work_and_matches_the_oracle() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);
    let cfg = dense().vocab(4_300_000).dims(16, 32, 1);
    let g = decode_graph(&cfg, CAP);
    let store = store_for(&[&g]);
    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine
        .load_weights(Arc::new(store.clone()), map, None)
        .unwrap();
    let program = staged(&named[0], target);
    let class = program.numerics_class();
    let decode = engine.add_entry(exe, &program).unwrap();
    let values = slot_values(&g, &[0], 0);
    let mut oracle_state = HashMap::new();
    let expected = oracle_step(&g, &store, &values, &mut oracle_state);
    let submits_before = engine.device().context().submits();
    let got = bytemuck_f32(
        &engine
            .step(exe, decode, &step_inputs(&values), &mut NoSync)
            .unwrap()
            .read()
            .unwrap(),
    );
    let submits_after = engine.device().context().submits();
    assert_within_class(class, "huge-vocab decode", &got, &expected);
    assert!(
        submits_after - submits_before > 1,
        "a huge-vocab decode step's recorded run must split into more than one submit_cached call \
         by summed Dispatch::work alone, with dispatch count far under the FlushPolicy bound; submits \
         before={submits_before}, after={submits_after}"
    );
}

/// SC-016 core: a packed `format` linear (built with `poot_quant::test_support::packed::random_payload`'s
/// admitted-domain synthetic bytes, Card 642) binds its source(s) from the store by (store key,
/// `SourceRole`) - Card 642's const naming (`PackedSourceName`), one entry per source regardless of
/// how many roles `format` has (Q8_0's one `Blocks` role; GPTQ/AWQ's several `Planar` roles,
/// including GPTQ act-order's `GroupIndex`) - and its device output equals the CPU oracle
/// (`poot_eval::eval` fed the identical `Value::Packed`s) within float tolerance (the
/// matmul's reduction order differs from the CPU walk's, ADR-0101 tier 2).
///
/// Mutation (run by hand, see the done-report): in `WeightResidency::upload`, bind the store by the
/// const's full flat name instead of `PackedSourceName::parsed.linear_id()`; the store (keyed
/// "linear0") has no entry under any of "linear0.packed_*_source", so `add_entry` fails with
/// `Unbound` and every one of these rows goes red together.
fn packed_linear_matches_the_oracle(format: WeightFormat, out: usize, k: usize) {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    let payload = Arc::new(poot_quant::test_support::packed::random_payload(
        format,
        [out, k],
        0x546a,
    ));
    let descriptor = payload.weight();

    let b = poot_graph_ir::Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
        .unwrap();
    let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &b, x, "linear0", descriptor, None, None,
    )
    .unwrap();
    let g = b.finish(y).unwrap();

    let store = {
        let mut builder = WeightStore::builder();
        builder
            .insert("linear0", WeightEntry::Packed(Arc::clone(&payload)))
            .unwrap();
        builder.build()
    };

    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine.load_weights(Arc::new(store), map, None).unwrap();
    let entry = engine.add_entry(exe, &staged(&named[0], target)).unwrap();

    let x_values = fill(k, 0xA5);
    let (x_id, _) = *g
        .slots()
        .iter()
        .find(|&&(_, kind)| kind == Slot::Activation)
        .unwrap();
    let mut inputs = StepInputs::new();
    let x_shape = [1, k];
    inputs.push(
        g.meta(x_id).slot_key().unwrap().clone(),
        &x_shape,
        HostView::new(DType::F32, k, bytemuck::cast_slice(&x_values)).unwrap(),
    );
    let actual = bytemuck_f32(
        &engine
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap()
            .read()
            .unwrap(),
    );

    let mut oracle_inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        let value = match meta.storage {
            Storage::Const => {
                let parsed = PackedSourceName::parse(&meta.name().unwrap()).unwrap();
                Value::from(PackedComponentRef::new(Arc::clone(&payload), parsed.role()))
            }
            Storage::Slot(Slot::Activation) => {
                Value::from(HostTensor::f32(vec![1, k], x_values.clone()))
            }
            other => unreachable!("packed linear fixture has no {other:?} input"),
        };
        oracle_inputs.insert(id, value);
    }
    let oracle = eval(&g, &oracle_inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap()
        .as_f32()
        .unwrap()
        .to_vec();
    assert_close_rel(&actual, &oracle, 1e-3);
}

#[test]
fn packed_q8_0_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(WeightFormat::Q8_0, 4, 32);
}

/// Q4_K_M is the main benchmark proxy format ([[prefer-small-qwen-as-benchmark-proxy]]); its packed
/// binding through the new contract must be verified, not just compiled.
#[test]
fn packed_q4_k_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(WeightFormat::Q4_K, 4, 256);
}

#[test]
fn packed_q5_k_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(WeightFormat::Q5_K, 4, 256);
}

#[test]
fn packed_q6_k_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(WeightFormat::Q6_K, 4, 256);
}

#[test]
fn packed_gptq_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(
        WeightFormat::Gptq {
            groups: GroupMap::Indexed {
                groups: std::num::NonZeroUsize::new(4).unwrap(),
            },
        },
        8,
        256,
    );
}

#[test]
fn packed_awq_linear_binds_by_store_key_and_source_role_and_matches_the_oracle() {
    packed_linear_matches_the_oracle(
        WeightFormat::Awq {
            group_size: std::num::NonZeroUsize::new(64).unwrap(),
        },
        8,
        256,
    );
}

/// SC-015: a kernel whose Card 531c assert fires surfaces as a classifiable fault from
/// `Device::synchronize`, before any output readback - the exact mechanism `Engine::step` relies on
/// (it calls `self.device.synchronize()`, and on error asks `self.device.classify_fault` before ever
/// reading an output). No kernelgen op in this tree today compiles a bounds check to a `Terminator::
/// Trap` to drive this through a real graph, so this drives `WgpuDevice` through the identical
/// begin/dispatch/finish/replay/synchronize sequence `Engine::step`/`run_transaction` uses
/// internally (recording never touches the device, F2: the dispatch only actually runs once
/// `replay` submits it), directly on the public `Device` trait surface, loading the one committed
/// fixture that IS a real rustc-inserted bounds check (`ProbeKernel::AssertTrap`,
/// `poot-graph-plan/assets/assert_trap.kir.json`, card 531c: `out[i] = data[idx[i]]`), same as
/// `poot_wgpu_runtime`'s own `pending_fault_tests` module.
///
/// Mutation: `WgpuDevice::classify_fault` always returns `None` (never matches
/// `WgpuError::KernelAssertFailed`); `classify_fault`'s `Some` branch never fires and the row goes
/// red, matching exactly `Engine::step`'s own fallback to the generic device-error wrap instead of
/// `ExecError::Fault`.
#[test]
fn wgpu_device_classifies_a_kernel_assert_fault_from_synchronize() {
    use poot_executor::{Arg, Device, DeviceDispatch};
    use poot_runtime_common::BufferRole;
    use poot_target::BufferStorage;

    let Some(mut device) = require_wgpu() else {
        return;
    };
    let body: poot_kernel_ir::Body = poot_graph_plan::ProbeKernel::AssertTrap.body().clone();
    let dir = std::env::temp_dir().join("poot-wgpu-device-sc015-fault-probe");
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = poot_codegen::artifact_path(
        &dir,
        "sc015_assert_trap",
        poot_codegen::CodegenTarget::SpirvVulkan,
    );
    let artifact =
        poot_codegen::compile_kernel(&body, poot_target::Backend::SpirvVulkan, &out_path)
            .expect("assert_trap must compile to SpirV");
    let compiled = poot_codegen::kernel_handle(&body, &artifact).unwrap();
    let kernel = device
        .load_kernel("sc015_assert_trap", compiled)
        .expect("load the assert_trap kernel");

    // idx[2] == 4 is one past data's 4 elements (the fixture's own shape: out[i] = data[idx[i]] over
    // 4 lanes) - the same out-of-range probe poot_wgpu_runtime's own pending-fault test uses.
    let idx = device
        .allocate(BufferRole::Input, BufferStorage::i32(), 4)
        .unwrap();
    poot_executor::write_slice(&mut device, &idx, 0, bytemuck::cast_slice(&[3i32, 0, 4, 1]))
        .unwrap();
    let data = device
        .allocate(BufferRole::Input, BufferStorage::f32(), 4)
        .unwrap();
    poot_executor::write_slice(
        &mut device,
        &data,
        0,
        bytemuck::cast_slice(&[10.0f32, 20.0, 30.0, 40.0]),
    )
    .unwrap();
    let out_buf = device
        .allocate(BufferRole::Output, BufferStorage::f32(), 4)
        .unwrap();

    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[
                Arg {
                    buffer: &idx,
                    offset: 0,
                    elems: 4,
                },
                Arg {
                    buffer: &data,
                    offset: 0,
                    elems: 4,
                },
            ],
            output: Arg {
                buffer: &out_buf,
                offset: 0,
                elems: 4,
            },
            launch: poot_executor::LaunchKind::Grid {
                threads: [4, 1, 1],
                workgroup: [64, 1, 1],
            },
            work: 4,
        })
        .unwrap();
    let recording = device.finish().unwrap();
    device
        .replay(&recording)
        .expect("replay only re-encodes metadata; it never runs the dispatch itself");
    let err = device
        .synchronize()
        .expect_err("idx[2] == 4 is out of range for a 4-element data buffer");
    let (kernel_name, code) = device.classify_fault(&err).expect(
        "a kernel-assert WgpuError must classify as a fault, not fall through to the generic \
         device-error wrap",
    );
    assert_eq!(kernel_name, "sc015_assert_trap");
    assert_ne!(
        code, 0,
        "a fired trap's code is never the 0 sentinel (no-fault)"
    );
}

/// POOT-1117: a `LaunchKind::Aie` dispatch handed to the wgpu device is the typed refusal
/// `WgpuError::WrongKernelTarget` naming the AIE target; nothing is recorded, and the open step still
/// finishes empty. Mutation: let `WgpuDevice::dispatch` accept `LaunchKind::Aie` (bind its arm to a fixture grid,
/// as a silent dead arm would); `dispatch` returns `Ok` and the row goes red.
#[test]
fn wgpu_device_refuses_an_aie_launch_as_a_typed_error() {
    use poot_executor::{Arg, Device, DeviceDispatch, LaunchKind};
    use poot_npu_artifacts::AieInvocation;
    use poot_runtime_common::BufferRole;
    use poot_target::{AieTargetId, BufferStorage, TargetId};
    use std::num::NonZeroU32;

    let Some(mut device) = require_wgpu() else {
        return;
    };
    let body = poot_kernel_ir::test_support::len_probe_kernel();
    let dir = std::env::temp_dir().join("poot-wgpu-device-aie-launch-refusal");
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = poot_codegen::artifact_path(
        &dir,
        "aie_launch_probe",
        poot_codegen::CodegenTarget::SpirvVulkan,
    );
    let artifact =
        poot_codegen::compile_kernel(&body, poot_target::Backend::SpirvVulkan, &out_path)
            .expect("len_probe must compile to SPIR-V");
    let kernel = device
        .load_kernel(
            "aie_launch_probe",
            poot_codegen::kernel_handle(&body, &artifact).unwrap(),
        )
        .expect("load the probe kernel");
    let input = device
        .allocate(BufferRole::Input, BufferStorage::f32(), 4)
        .unwrap();
    let output = device
        .allocate(BufferRole::Output, BufferStorage::f32(), 1)
        .unwrap();

    device.begin().unwrap();
    let error = device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[Arg {
                buffer: &input,
                offset: 0,
                elems: 4,
            }],
            output: Arg {
                buffer: &output,
                offset: 0,
                elems: 1,
            },
            launch: LaunchKind::Aie(AieInvocation::new(
                AieTargetId::Xdna2,
                NonZeroU32::new(1).unwrap(),
            )),
            work: 1,
        })
        .expect_err("a thread-grid device runs no AIE invocation");
    assert!(
        matches!(
            error,
            poot_wgpu_runtime::WgpuError::WrongKernelTarget {
                actual: TargetId::Aie(AieTargetId::Xdna2)
            }
        ),
        "{error:?}"
    );
    device.abort().unwrap();
}

/// SC-009: a planted bad validation packet is reported before any readback of outputs (the
/// validated session). The graph's sole output IS its validated value (`b.finish(witness).unwrap()`
/// with a `ValidationOutput` naming that same `witness`), bound from the store to a nonzero f32: the
/// packet's lane check (`0x7fff_ffff` masked nonzero fails, ADR-0101 decision 2) must reject it in
/// `step`, which returns before ever constructing a `StepOutputs` for the caller to `.read()`.
///
/// Mutation: drop the `self.check_validation(...)?` call in `Engine::step`; `step` returns `Ok` and
/// the row goes red (the caller could then read the un-validated output).
#[test]
fn planted_bad_validation_packet_fails_before_any_output_readback() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    let b = poot_graph_ir::Builder::for_tests();
    let planted = b.constant("bad_witness", TensorType::f32(vec![1])).unwrap();
    // A canonical device witness (an ordered `Ge` observation) bound nonzero: `Ge(1.0, 0.0)` is 1, so
    // the runtime packet check rejects it. A graph-input witness could never reach this check - Card
    // 673's witness admission refuses it at `compile_staged`.
    let witness = b
        .binary_scalar(
            poot_graph_ir::ElementwiseBinOp::Ge,
            planted,
            poot_graph_ir::Scalar::F32(0.0),
        )
        .unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(witness).with_witness(
            poot_graph_ir::ValidationId(1),
            "planted",
            witness,
        ))
        .unwrap();

    let store = {
        let mut builder = WeightStore::builder();
        let dense = DenseWeight::try_new(
            DType::F32,
            vec![1],
            StoredBytes::from(vec![0u8, 0, 0x80, 0x3f]),
        )
        .unwrap(); // 1.0f32 little-endian: nonzero, must fail the planted packet.
        builder
            .insert("bad_witness", WeightEntry::Dense(dense))
            .unwrap();
        builder.build()
    };

    let (g, map) = ConstWeights::bind(&g, &store);
    let staged_program = poot_graph_plan::test_support::compile_single(
        &g,
        target,
        &poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .unwrap();

    let exe = engine
        .load_weights(Arc::new(store), Arc::new(map), None)
        .unwrap();
    let entry = engine.add_entry(exe, &staged_program).unwrap();
    let inputs = StepInputs::new();
    let error = match engine.step(exe, entry, &inputs, &mut NoSync) {
        Ok(_) => panic!("a nonzero planted validation witness must fail step before any readback"),
        Err(error) => error,
    };
    assert!(
        matches!(error, poot_executor::ExecError::Validation(_)),
        "expected ExecError::Validation, got {error:?}"
    );
}

/// SC-005: a BF16 checkpoint weight consumed by both an embed `Gather` and a decode GEMV
/// (`MatMul` over its transpose) binds from the store at its stored dtype with no host f32 copy.
/// `compile`'s own legalization (card 380/381: `fold_dense_contractions`,
/// `fold_dense_bf16_row_gathers`) rewrites `Cast(Reshape(Gather(w)))` into `DenseRowGather` and
/// `MatMul(x, Transpose(w))` into `DenseContraction`, both reading `w` directly - exactly the two
/// `packed_bf16_reader` cases - so `w` stays eligible to stay BF16-native (packed two
/// elements per `u32` word on SpirvVulkan) rather than being widened to F32 (no
/// pass retypes a const, Card 1011). The residency map holds one buffer per (store key, planned
/// `BufferStorage`): `stats().memory`'s `Weight` total is exactly `rows*cols*2` bytes (native BF16),
/// never `rows*cols*4` (a host f32 copy), and the step equals the oracle.
///
/// Mutation (run by hand, see the done-report): in `WeightResidency::upload`'s dense arm, encode
/// through `BufferStorage::f32()` unconditionally instead of the program's own planned `storage`;
/// the weight-byte total doubles to 32 and the row goes red.
#[test]
fn bf16_embed_weight_feeds_gather_and_decode_gemv_with_no_host_f32_copy() {
    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    let rows = 4; // vocab
    let cols = 4; // hidden
    let b = poot_graph_ir::Builder::for_tests();
    let w = b
        .constant("embed", TensorType::bf16(vec![rows, cols]))
        .unwrap();
    let idx = b
        .slot_named(Slot::Activation, "idx", TensorType::new(vec![], DType::I32))
        .unwrap();
    let gathered = b.gather(w, 0, idx).unwrap();
    let gathered_row = b.reshape(gathered, vec![1, cols]).unwrap();
    let gathered_f32 = b.cast(gathered_row, DType::F32).unwrap();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, cols]))
        .unwrap();
    let w_t = b.transpose(w, vec![1, 0]).unwrap();
    let gemv = b.matmul(x, w_t).unwrap();
    let y = b
        .binary(poot_graph_ir::ElementwiseBinOp::Add, gathered_f32, gemv)
        .unwrap();
    let g = b.finish(y).unwrap();

    let w_values: Vec<f32> = fill(rows * cols, 0x6a54);
    let w_bytes: Vec<u8> = w_values
        .iter()
        .flat_map(|&v| poot_tensor::float::f32_to_bf16(v).to_le_bytes())
        .collect();
    let store = {
        let mut builder = WeightStore::builder();
        let dense = DenseWeight::try_new(
            DType::BF16,
            vec![rows, cols],
            StoredBytes::from(w_bytes.clone()),
        )
        .unwrap();
        builder.insert("embed", WeightEntry::Dense(dense)).unwrap();
        builder.build()
    };

    let (named, map) = bind_graphs(&store, &[&g]);
    let exe = engine.load_weights(Arc::new(store), map, None).unwrap();
    let entry = engine.add_entry(exe, &staged(&named[0], target)).unwrap();

    let idx_value: i32 = 2;
    let idx_bytes = idx_value.to_le_bytes();
    let x_values = fill(cols, 0xA5);
    let x_shape = [1, cols];
    let mut inputs = StepInputs::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        if meta.storage != Storage::Slot(Slot::Activation) {
            continue;
        }
        match meta.name().as_deref() {
            Some("activation.idx") => inputs.push(
                meta.slot_key().unwrap().clone(),
                &[],
                HostView::new(DType::I32, 1, &idx_bytes).unwrap(),
            ),
            Some("activation.x") => inputs.push(
                meta.slot_key().unwrap().clone(),
                &x_shape,
                HostView::new(DType::F32, cols, bytemuck::cast_slice(&x_values)).unwrap(),
            ),
            other => panic!("unexpected Activation slot {other:?}"),
        }
    }
    let actual = bytemuck_f32(
        &engine
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap()
            .read()
            .unwrap(),
    );

    let stats = engine.stats();
    let weight_bytes = stats
        .memory
        .iter()
        .find(|&&(role, _)| role == poot_runtime_common::BufferRole::Weight)
        .map(|&(_, snapshot)| snapshot.live_bytes)
        .unwrap_or(0);
    assert_eq!(
        weight_bytes,
        (rows * cols * 2) as u64,
        "a dual-consumer BF16 weight must upload native (2 bytes/elem), never a host f32 copy \
         (4 bytes/elem); stats={:?}",
        stats.memory
    );

    let mut oracle_inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in g.inputs() {
        let meta = g.meta(id);
        let value = match meta.storage {
            Storage::Const => Value::from(
                HostTensor::from_le_bytes(DType::BF16, vec![rows, cols], &w_bytes).unwrap(),
            ),
            Storage::Slot(Slot::Activation) => match meta.name().as_deref() {
                Some("activation.idx") => Value::from(HostTensor::i32(vec![], vec![idx_value])),
                Some("activation.x") => {
                    Value::from(HostTensor::f32(vec![1, cols], x_values.clone()))
                }
                other => panic!("unexpected Activation slot {other:?}"),
            },
            other => unreachable!("fixture has no {other:?} input"),
        };
        oracle_inputs.insert(id, value);
    }
    let oracle = eval(&g, &oracle_inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap()
        .as_f32()
        .unwrap()
        .to_vec();
    assert_close_rel(&actual, &oracle, 1e-4);
}

/// POOT-1731: on wgpu, a dense BF16 `Slot::Activation` at an odd element count (`[3, 5]` -> `[15]`) binds and
/// reads back bit-accurately, a `Cast(BF16 -> F32)` over a dense `Slot::Activation` is refused at `compile` with
/// `Capability::DtypeLowering`, and a BF16 slot planned in `BufferStorage::bf16_packed()` refuses at `step` by
/// naming its packed storage (never `"expected BF16, got BF16"`), while wrong-dtype views remain `BindError::Lane`.
#[test]
fn bf16_slot_binds_dense_and_refuses_packed_storage_by_name_on_wgpu() {
    use poot_graph_ir::{Builder, OwnedSlot};
    use poot_graph_plan::{
        Capability, CompileError, CompileLimits, CompileOptions, PlanError, compile,
    };

    const PACKED_SLOT: OwnedSlot = OwnedSlot::new("packedbf16", true, |_, _| None);

    let Some(device) = require_wgpu() else {
        return;
    };
    let target = wgpu_target(&device);
    let mut engine = poot_executor::Engine::new(device);

    // 1. A dense BF16 `Slot::Activation` read by `Cast -> F32` on wgpu (no native 2-byte floats) is refused at
    //    planning, naming the equation and `DtypeLowering`.
    let b_cast = Builder::for_tests();
    let x_cast = b_cast
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(vec![3, 5], DType::BF16),
        )
        .unwrap();
    let out_cast = b_cast.cast(x_cast, DType::F32).unwrap();
    let g_cast = b_cast.finish(out_cast).unwrap();
    let plan_err = compile(
        &g_cast,
        &target,
        &CompileOptions::new(CompileLimits::STANDARD),
    )
    .expect_err("SPIR-V has no native bf16 cast over a dense activation slot");
    assert!(
        matches!(
            &plan_err,
            CompileError::Plan(p)
                if matches!(&**p, PlanError::Refused(r) if matches!(r.missing, Capability::DtypeLowering))
        ),
        "{plan_err}"
    );

    // 2. An aliased BF16 `Slot::Activation` at an odd element count (`[3, 5]` -> `[15]`, 30 bytes) plans in
    //    `BufferStorage::bf16()`, binds, replays and reads back bit-for-bit on wgpu.
    let b_alias = Builder::for_tests();
    let x_alias = b_alias
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(vec![3, 5], DType::BF16),
        )
        .unwrap();
    let reshaped = b_alias.reshape(x_alias, vec![15]).unwrap();
    let g_alias = b_alias.finish(reshaped).unwrap();
    let empty_store = Arc::new(WeightStore::builder().build());
    let empty_map = Arc::new(WeightMap::builder(&empty_store).build());
    let exe = engine
        .load_weights(Arc::clone(&empty_store), Arc::clone(&empty_map), None)
        .unwrap();
    let entry = engine.add_entry(exe, &staged(&g_alias, target)).unwrap();
    let in_shape = [3usize, 5];
    let key_x = SlotKey::new(Slot::Activation, Some("x"));
    for step_idx in 0..2u16 {
        let words: Vec<u16> = (0..15u16)
            .map(|i| 0x3C00 + step_idx * 37 + i * 13)
            .collect();
        let tensor = HostTensor::bf16(vec![3, 5], words.clone());
        let mut inputs = StepInputs::new();
        inputs.push(key_x.clone(), &in_shape, tensor.view());
        let got = engine
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap()
            .to_host()
            .unwrap();
        assert_eq!(got.dtype(), DType::BF16);
        assert_eq!(got.shape(), &[15]);
        assert_eq!(got.view().bytes(), tensor.view().bytes(), "step {step_idx}");
    }
    engine.unload(exe).unwrap();

    // 3. A BF16 slot planned in `BufferStorage::bf16_packed()` (odd element count 17 = 34 host bytes vs 36
    //    packed device bytes) refuses at `step` naming its packed storage, never `"expected BF16, got BF16"`.
    let b_packed = Builder::for_tests();
    let x_packed = b_packed
        .slot_named(
            Slot::Owned(PACKED_SLOT),
            "x",
            TensorType::new(vec![17], DType::BF16),
        )
        .unwrap();
    let out_packed = b_packed.cast(x_packed, DType::F32).unwrap();
    let g_packed = b_packed.finish(out_packed).unwrap();
    let exe_packed = engine.load_weights(empty_store, empty_map, None).unwrap();
    let entry_packed = engine
        .add_entry(exe_packed, &staged(&g_packed, target))
        .unwrap();
    let key_packed = SlotKey::new(Slot::Owned(PACKED_SLOT), Some("x"));
    let packed_shape = [17usize];
    let replays_before = engine.stats().replays;
    let writes_before = engine.stats().host_write_bytes;
    let host_bf16 = HostTensor::bf16(vec![17], vec![0x3f80; 17]);
    let mut step_packed = StepInputs::new();
    step_packed.push(key_packed.clone(), &packed_shape, host_bf16.view());
    let err = engine
        .step(exe_packed, entry_packed, &step_packed, &mut NoSync)
        .err()
        .expect("unencoded host slice must not bind to bf16_packed slot");
    let msg = err.to_string();
    assert!(
        msg.contains("Bf16 (I32, bf16-packed)") && !msg.contains("expected BF16, got BF16"),
        "packed slot refusal must name storage, got: {msg}"
    );
    assert!(
        matches!(
            &err,
            poot_executor::ExecError::Bind(b)
                if matches!(
                    &**b,
                    BindError::Storage {
                        key,
                        dtype: DType::BF16,
                        storage,
                    } if *key == key_packed && *storage == poot_target::BufferStorage::bf16_packed()
                )
        ),
        "{err}"
    );
    assert_eq!(engine.stats().replays, replays_before);
    assert_eq!(engine.stats().host_write_bytes, writes_before);

    let wrong_f32 = HostTensor::f32(vec![17], vec![0.0f32; 17]);
    let mut step_wrong = StepInputs::new();
    step_wrong.push(key_packed, &packed_shape, wrong_f32.view());
    let wrong_err = engine
        .step(exe_packed, entry_packed, &step_wrong, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(
            &wrong_err,
            poot_executor::ExecError::Bind(b)
                if matches!(
                    &**b,
                    BindError::Lane {
                        expected: DType::BF16,
                        got: DType::F32,
                        ..
                    }
                )
        ),
        "{wrong_err}"
    );
    engine.unload(exe_packed).unwrap();
}
