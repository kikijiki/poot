//! Card 642: packed decode through the wgpu serving executor contract (`Engine<WgpuDevice>`).
//!
//! Shared backend-parameterized checks live in `poot_executor_parity::packed_serving`. The two
//! wgpu-specific rows kept here cover dense-traced Q6_K expert-stack binding and watchdog-budgeted
//! tiled contraction splitting.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::Value;
use poot_executor::{Device, Engine, Executor, NoSync, StepInputs};
use poot_executor_parity::packed_serving as shared;
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{
    Builder, Graph, PackedSourceName, Slot, SlotKey, Storage, TensorType, ValueId,
};
use poot_graph_plan::Target;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_quant::{PackedPayload, PackedStack, PackedStackComponentRef, StoredBytes, WeightFormat};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::{DType, HostTensor, HostView};
use poot_wgpu_device::WgpuDevice;

use shared::{K, OUT, bytes_to_f32 as f32_bytes, carriers, fill, formats, staged};

fn engine() -> Option<(Engine<WgpuDevice>, Target)> {
    let device = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())?;
    let target = device.target();
    Some((Engine::new(device), target))
}

struct SlotBind {
    key: SlotKey,
    shape: Vec<usize>,
    dtype: DType,
    bytes: Vec<u8>,
}

fn step_inputs(binds: &[SlotBind]) -> StepInputs<'_> {
    let mut inputs = StepInputs::new();
    for b in binds {
        let elems = b.shape.iter().product();
        inputs.push(
            b.key.clone(),
            &b.shape,
            HostView::new(b.dtype, elems, &b.bytes).unwrap(),
        );
    }
    inputs
}

fn split_consts_and_slots(
    g: &Graph,
    inputs: &HashMap<ValueId, Value>,
) -> (WeightStore, Vec<SlotBind>) {
    let mut packed_owners: HashMap<String, Arc<PackedPayload>> = HashMap::new();
    let mut dense_consts: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut slots = Vec::new();
    for &id in g.inputs() {
        let m = g.meta(id);
        match m.storage {
            Storage::Const => {
                let name = m.name().expect("named const").into_owned();
                match inputs.get(&id) {
                    Some(Value::Packed(component)) => {
                        let parsed = PackedSourceName::parse(&name)
                            .unwrap_or_else(|| panic!("{name}: not a packed carrier name"));
                        packed_owners
                            .entry(parsed.linear_id().to_string())
                            .or_insert_with(|| Arc::clone(component.owner()));
                    }
                    Some(Value::PackedStack(component)) => {
                        let parsed = PackedSourceName::parse(&name)
                            .unwrap_or_else(|| panic!("{name}: not a packed carrier name"));
                        let stack = component.stack();
                        for expert in 0..stack.experts() {
                            packed_owners
                                .entry(format!("{}.{expert}", parsed.linear_id()))
                                .or_insert_with(|| Arc::clone(stack.owner(expert)));
                        }
                    }
                    Some(Value::Host(t)) => {
                        let bytes: Vec<u8> = t
                            .as_f32()
                            .unwrap()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                        dense_consts.push((name, t.shape().to_vec(), bytes));
                    }
                    other => panic!("{name}: unexpected const value {other:?}"),
                }
            }
            Storage::Slot(_) => {
                let t = inputs
                    .get(&id)
                    .and_then(Value::as_host)
                    .unwrap_or_else(|| panic!("missing slot input {id:?}"));
                let dtype = m.aval.dtype;
                let bytes: Vec<u8> = if dtype == DType::I32 {
                    t.as_i32()
                        .expect("I32-declared slot needs an I32 HostTensor")
                        .iter()
                        .flat_map(|&v| v.to_le_bytes())
                        .collect()
                } else {
                    t.as_f32()
                        .unwrap()
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect()
                };
                slots.push(SlotBind {
                    key: m.slot_key().unwrap().clone(),
                    shape: t.shape().to_vec(),
                    dtype,
                    bytes,
                });
            }
            Storage::State | Storage::Computed(_) => {}
            Storage::Device => unreachable!(),
        }
    }
    let mut builder = WeightStore::builder();
    for (key, owner) in packed_owners {
        builder.insert(key, WeightEntry::Packed(owner)).unwrap();
    }
    for (name, shape, bytes) in dense_consts {
        let dense = DenseWeight::try_new(DType::F32, shape, StoredBytes::from(bytes)).unwrap();
        builder.insert(name, WeightEntry::Dense(dense)).unwrap();
    }
    (builder.build(), slots)
}

fn run_dense_activation(
    exec: &mut dyn Executor,
    target: Target,
    graph: &Graph,
    inputs: &HashMap<ValueId, Value>,
) -> (Vec<f32>, Tier2Class) {
    let (store, slot_binds) = split_consts_and_slots(graph, inputs);
    let (bound, map) = ConstWeights::bind(graph, &store);
    let program = staged(target, &bound);
    let exe = exec
        .load_weights(Arc::new(store), Arc::new(map), None)
        .unwrap();
    let entry = exec.add_entry(exe, &program).unwrap();
    let step_in = step_inputs(&slot_binds);
    let out = f32_bytes(
        &exec
            .step(exe, entry, &step_in, &mut NoSync)
            .unwrap()
            .read()
            .unwrap(),
    );
    exec.remove_entry(exe, entry).unwrap();
    exec.unload(exe).unwrap();
    (out, program.numerics_class())
}

#[test]
fn packed_decode_through_resident_serving_path_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_decode_bit_exact(&mut engine, target);
}

#[test]
fn packed_prefill_through_serving_paths_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_prefill_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_contraction_runs_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_contraction_bit_exact(&mut engine, target);
}

#[test]
fn a_split_expert_stack_runs_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_split_expert_stack_bit_exact(&mut engine, target);
}

#[test]
fn an_unaligned_expert_slab_table_runs_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_unaligned_expert_slab_table_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_prefill_runs_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_prefill_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_prefill_above_the_gemv_grid_limit_runs_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_prefill_above_gemv_grid_limit_bit_exact(&mut engine, target);
}

#[test]
fn packed_embedding_row_gather_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_embedding_row_gather_bit_exact(&mut engine, target);
}

/// Card 545a SC-004: a MoE expert stack traced DENSE - one `[E, out, K]` constant read through
/// `Transpose([0, 2, 1])` by `IndexedMatMul`, the storage-agnostic form every MoE tracer emits - is bound to
/// four Q6_K expert owners by `bind_packed_weights` (rewritten to one indexed packed contraction), planned by
/// `compile`, and run on wgpu; it matches the CPU oracle over the same traced graph with the decoded dense
/// stack at tier 2. Each row reads a different expert, so an owner bound to the wrong expert changes that
/// row. Mutation: swap two experts' keys in the store (`experts.weight.1` and `.2`) turns this red.
#[test]
fn a_dense_traced_q6_k_expert_stack_binds_and_matches_the_oracle() {
    use poot_graph_plan::{PackedConst, PackedLayout, WeightFormats, bind_packed_weights};
    use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

    let Some((mut engine, target)) = engine() else {
        return;
    };
    const EXPERTS: usize = 4;
    const ROWS: usize = 6;
    let owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
        .map(|e| {
            Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                WeightFormat::Q6_K,
                [OUT, K],
                e as u64 * 13 + 5,
            ))
        })
        .collect();
    let expert_of = |m: usize| (m * 3 + 1) % EXPERTS;

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "moe-x", TensorType::f32(vec![ROWS, K]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "moe-ids",
            TensorType::new(vec![ROWS], DType::I32),
            poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
        )
        .unwrap();
    let stack_id = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
    let w = b
        .weight(
            poot_graph_ir::WeightRef::whole(stack_id),
            TensorType::f32(vec![EXPERTS, OUT, K]),
        )
        .unwrap();
    let y = b
        .indexed_matmul(x, b.transpose(w, vec![0, 2, 1]).unwrap(), ids)
        .unwrap();
    let traced = b.finish(y).unwrap();

    let mut formats = WeightFormats::default();
    formats
        .insert(
            stack_id,
            PackedConst {
                weight: owners[0].weight(),
                layout: PackedLayout::ExpertRows { experts: EXPERTS },
            },
        )
        .unwrap();
    let bound = bind_packed_weights(&traced, &formats).expect("bind the expert stack");
    let graph = &bound;

    let activation = HostTensor::f32(
        vec![ROWS, K],
        (0..ROWS * K)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.03125)
            .collect::<Vec<f32>>(),
    );
    let selected = HostTensor::i32(
        vec![ROWS],
        (0..ROWS).map(|m| expert_of(m) as i32).collect::<Vec<i32>>(),
    );
    let stack = Arc::new(PackedStack::try_new(owners.clone()).unwrap());
    let mut inputs: HashMap<ValueId, Value> = HashMap::new();
    for &id in graph.inputs() {
        let meta = graph.meta(id);
        match meta.name().as_deref() {
            Some("activation.moe-x") => {
                inputs.insert(id, activation.clone().into());
            }
            Some("activation.moe-ids") => {
                inputs.insert(id, selected.clone().into());
            }
            Some(name) => {
                let name = PackedSourceName::parse(name)
                    .unwrap_or_else(|| panic!("input v{id} {name:?} is not a packed carrier"));
                assert_eq!(name.linear_id(), stack_id.const_name());
                inputs.insert(
                    id,
                    PackedStackComponentRef::new(Arc::clone(&stack), name.role()).into(),
                );
            }
            None => panic!("unnamed input v{id}"),
        }
    }
    let (store, slot_binds) = split_consts_and_slots(graph, &inputs);
    let (named, map) = ConstWeights::bind(graph, &store);
    let program = staged(target, &named);
    let exe = engine
        .load_weights(Arc::new(store), Arc::new(map), None)
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let step_in = step_inputs(&slot_binds);
    let got = f32_bytes(
        &engine
            .step(exe, entry, &step_in, &mut NoSync)
            .expect("wgpu step")
            .read()
            .expect("wgpu read"),
    );
    engine.remove_entry(exe, entry).unwrap();
    engine.unload(exe).unwrap();

    // The oracle: the traced (dense) graph over the decoded stack `W[e, o, k] = decode(e)[o, k]`.
    let mut decoded = vec![0.0f32; EXPERTS * OUT * K];
    for (e, owner) in owners.iter().enumerate() {
        for o in 0..OUT {
            let at = (e * OUT + o) * K;
            owner.decode_row(o, &mut decoded[at..at + K]).unwrap();
        }
    }
    let mut dense: HashMap<ValueId, Value> = HashMap::new();
    for &id in traced.inputs() {
        let value = match traced.meta(id).name().as_deref() {
            Some("activation.moe-x") => activation.clone(),
            Some("activation.moe-ids") => selected.clone(),
            Some(name) if name == stack_id.const_name() => {
                HostTensor::f32(vec![EXPERTS, OUT, K], decoded.clone())
            }
            other => panic!("unexpected traced input {other:?}"),
        };
        dense.insert(id, value.into());
    }
    let oracle = poot_eval::eval(&traced, &dense, poot_eval::EvalOptions::default())
        .expect("CPU oracle")
        .output
        .into_host()
        .expect("dense oracle");
    assert_eq!(got.len(), oracle.as_f32().unwrap().len());
    for (i, (got, want)) in got.iter().zip(oracle.as_f32().unwrap().iter()).enumerate() {
        let (m, o) = (i / OUT, i % OUT);
        assert!(
            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
            "row {m} (expert {}) col {o}: device {got} vs oracle {want}",
            expert_of(m)
        );
    }
}

#[test]
fn dense_e4m3_row_gather_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_dense_e4m3_row_gather_bit_exact(&mut engine, target);
}

#[test]
fn packed_loaders_match_the_oracle_on_every_output_on_wgpu() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_loaders_match_oracle(&mut engine, target);
}

/// POOT-1263: a packed tiled contraction over the device's watchdog budget runs as several dispatches over
/// disjoint tile ranges (each reading its first tile from the metadata) and still meets the oracle. The first
/// case, `[2048, 256] x [16384, 256]^T` (8.6e9 multiply-accumulates, just past the wgpu budget of 8e9), plans two
/// dispatches for every loader format. The second is a Qwen3.8-27B-FP8 MLP projection at a 2048-token forward (one projection, not the whole forward),
/// `[2048, 5120] x [17408, 5120]^T` (1.8e11), which as one dispatch lost the device; it runs here as its budgeted
/// split. Each row asserts the plan is split, then compares the device output rows around and across the split
/// with the oracle, which evaluates just those rows (they are independent of the others).
/// Mutation 1: make `tiles_per_dispatch` ignore the budget; the plan is one dispatch (the second case would
/// be the one that loses the device, so it is not run unbudgeted). Mutation 2: drop the `tile_offset` add in
/// `contraction_tiled` (and its planar twin); the second dispatch recomputes the first tiles and the rows of the
/// second range stay zero.
#[test]
fn a_packed_tiled_contraction_over_the_watchdog_budget_matches_the_oracle_on_wgpu() {
    use poot_quant::ScaleEncoding;
    const M: usize = 2048;
    let fp8 = WeightFormat::E4m3Block128 {
        scale: ScaleEncoding::Bf16,
    };
    let Some((mut engine, target)) = engine() else {
        return;
    };
    // Rows of the second dispatch's range, the rows either side of the first split, and the last.
    let rows = [0usize, 1, 1870, 1871, 1872, 1873, 1900, M - 1];
    let cases = [
        (16_384usize, 256usize, formats()),
        (17_408, 5120, vec![fp8]),
    ];
    for (n, k, formats) in cases {
        for (seed, format) in formats.into_iter().enumerate() {
            let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                format,
                [n, k],
                seed as u64 + 91,
            ));
            let what = format!("{format:?} [{M}, {k}] x [{n}, {k}]^T");
            let activation = fill(9, M * k);
            let build = |m: usize| {
                let b = Builder::for_tests();
                let x = b
                    .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
                    .unwrap();
                let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
                    &b,
                    x,
                    "layer",
                    owner.weight(),
                    None,
                    None,
                )
                .unwrap();
                (b.finish(y).unwrap(), x.id())
            };

            let (graph, x) = build(M);
            let mut inputs = carriers(&graph, &owner);
            inputs.insert(x, HostTensor::f32(vec![M, k], activation.clone()).into());
            let program = staged(target, &graph);
            let dispatches: Vec<usize> = program
                .stages()
                .next()
                .unwrap()
                .2
                .planned()
                .map(|(_, plan)| plan.dispatches().len())
                .collect();
            let [count] = dispatches[..] else {
                panic!("{what}: one contraction equation, got {dispatches:?}");
            };
            assert!(count > 1, "{what}: the contraction is split by budget");
            let (got, class) = run_dense_activation(&mut engine, target, &graph, &inputs);

            let (picked_graph, picked_x) = build(rows.len());
            let mut picked = carriers(&picked_graph, &owner);
            let picked_rows: Vec<f32> = rows
                .iter()
                .flat_map(|&row| activation[row * k..(row + 1) * k].iter().copied())
                .collect();
            picked.insert(
                picked_x,
                HostTensor::f32(vec![rows.len(), k], picked_rows).into(),
            );
            let want = poot_eval::eval(&picked_graph, &picked, poot_eval::EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap();
            let got_rows: Vec<f32> = rows
                .iter()
                .flat_map(|&row| got[row * n..(row + 1) * n].iter().copied())
                .collect();
            poot_test_util::assert_close_scaled(
                &got_rows,
                want.as_f32().unwrap(),
                class.tolerance(),
                &what,
            );
        }
    }
}

#[test]
fn a_packed_gemv_head_is_shared_with_the_standalone_gemv_on_wgpu() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_head_shared(&mut engine, target);
}

#[test]
fn a_packed_gemv_epilogue_agrees_with_the_oracle_on_wgpu() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_epilogue(&mut engine, target, false);
}

#[test]
fn a_packed_weight_past_512_mib_decodes_without_wrap_on_wgpu() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_weight_past_512_mib_bit_exact(&mut engine, target);
}
