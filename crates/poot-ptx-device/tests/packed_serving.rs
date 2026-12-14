//! Card 642: packed decode through the PTX serving executor contract (`Engine<PtxDevice>`).
//!
//! Shared backend-parameterized checks live in `poot_executor_parity::packed_serving`. The one
//! PTX-specific row kept here exercises the Token/Pos `eye`-gather capture/replay decode path.

use std::sync::Arc;

use poot_executor::{Device, Engine, Executor, NoSync};
use poot_executor_parity::packed_serving as shared;
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{Builder, Graph, Slot, StateRole, TensorType};
use poot_ptx_device::PtxDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::DType;

fn engine() -> Option<(Engine<PtxDevice>, poot_graph_plan::Target)> {
    let device = open_or_skip(DeviceBackend::Ptx, PtxDevice::new())?;
    let target = device.target();
    Some((Engine::new(device), target))
}

#[test]
fn packed_decode_through_resident_path_is_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_decode_bit_exact(&mut engine, target);
}

fn captured_decode_graph(descriptor: poot_quant::PackedWeight) -> Graph {
    let b = Builder::for_tests();
    let token = b
        .slot(Slot::Token, TensorType::new(vec![], DType::I32))
        .unwrap();
    let eye = b
        .constant("eye", TensorType::f32(vec![shared::K, shared::K]))
        .unwrap();
    let row = b.gather_scalar(eye, 0, token).unwrap();
    let x = b.reshape(row, vec![1, shared::K]).unwrap();
    let y = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &b, x, "layer", descriptor, None, None,
    )
    .unwrap();
    let pos = b
        .slot(Slot::Pos, TensorType::new(vec![], DType::I32))
        .unwrap();
    let cache = b
        .state_input(
            "decoded",
            TensorType::f32(vec![shared::STEPS, shared::OUT]),
            StateRole::Recurrent,
        )
        .unwrap();
    let cache_out = b.dynamic_update_slice_dyn(cache, y, pos, 0).unwrap();
    b.finish(poot_graph_ir::Outputs::new(y).with_state(&[(cache, cache_out)]))
        .unwrap()
}

/// W9 capture/replay: the Token/Pos `eye`-gather decode graph is captured once and replayed per
/// token through `Engine<PtxDevice>`, bit-exact against the oracle decoder.
#[test]
fn packed_decode_through_capture_and_replay_is_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    let mut eye_data = vec![0.0f32; shared::K * shared::K];
    for i in 0..shared::K {
        eye_data[i * shared::K + i] = 1.0;
    }
    let eye_bytes = shared::f32_bytes(&eye_data);
    for (seed, format) in shared::formats().into_iter().enumerate() {
        let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
            format,
            [shared::OUT, shared::K],
            seed as u64 + 47,
        ));
        let graph = captured_decode_graph(owner.weight());
        let token_key = graph
            .inputs()
            .iter()
            .copied()
            .find(|&id| graph.meta(id).storage == poot_graph_ir::Storage::Slot(Slot::Token))
            .and_then(|id| graph.meta(id).slot_key().cloned())
            .unwrap();
        let pos_key = graph
            .inputs()
            .iter()
            .copied()
            .find(|&id| graph.meta(id).storage == poot_graph_ir::Storage::Slot(Slot::Pos))
            .and_then(|id| graph.meta(id).slot_key().cloned())
            .unwrap();
        let mut builder = poot_quant::weights::WeightStore::builder();
        builder
            .insert(
                "layer",
                poot_quant::weights::WeightEntry::Packed(Arc::clone(&owner)),
            )
            .unwrap();
        let eye_dense = poot_quant::weights::DenseWeight::try_new(
            DType::F32,
            vec![shared::K, shared::K],
            poot_quant::StoredBytes::from(eye_bytes.clone()),
        )
        .unwrap();
        builder
            .insert("eye", poot_quant::weights::WeightEntry::Dense(eye_dense))
            .unwrap();
        let store = Arc::new(builder.build());
        let mut weights = ConstWeights::new(&store);
        let named = weights.graph(&graph);
        let exe = engine
            .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
            .unwrap();
        let entry = engine
            .add_entry(exe, &shared::staged(target, &named))
            .unwrap();
        for step in 0..shared::STEPS {
            let k = shared::column(step);
            let values = [
                (
                    token_key.clone(),
                    vec![],
                    DType::I32,
                    shared::i32_bytes(&[k as i32]),
                ),
                (
                    pos_key.clone(),
                    vec![],
                    DType::I32,
                    shared::i32_bytes(&[step as i32]),
                ),
            ];
            let inputs = shared::slot_inputs(&values);
            let y = shared::bytes_to_f32(
                &engine
                    .step(exe, entry, &inputs, &mut NoSync)
                    .unwrap()
                    .read()
                    .unwrap(),
            );
            shared::assert_decode_row(&format!("{format:?} decode_step {step}"), &owner, &y, k);
        }
        engine.remove_entry(exe, entry).unwrap();
        engine.unload(exe).unwrap();
    }
}

#[test]
fn packed_prefill_through_serving_path_is_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_prefill_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_contraction_runs_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_contraction_bit_exact(&mut engine, target);
}

#[test]
fn a_split_expert_stack_runs_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_split_expert_stack_bit_exact(&mut engine, target);
}

#[test]
fn a_stack_past_512_mib_runs_whole_and_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_stack_past_512_mib_bit_exact(&mut engine, target);
}

#[test]
fn an_unaligned_expert_slab_table_runs_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_unaligned_expert_slab_table_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_prefill_runs_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_prefill_bit_exact(&mut engine, target);
}

#[test]
fn packed_indexed_prefill_above_the_gemv_grid_limit_runs_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_indexed_prefill_above_gemv_grid_limit_bit_exact(&mut engine, target);
}

#[test]
fn packed_embedding_row_gather_is_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_embedding_row_gather_bit_exact(&mut engine, target);
}

#[test]
fn dense_e4m3_row_gather_is_bit_exact_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_dense_e4m3_row_gather_bit_exact(&mut engine, target);
}

#[test]
fn packed_loaders_match_the_oracle_on_every_output_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_loaders_match_oracle(&mut engine, target);
}

#[test]
fn a_packed_gemv_head_is_shared_with_the_standalone_gemv_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_head_shared(&mut engine, target);
}

#[test]
fn a_packed_gemv_epilogue_agrees_with_the_oracle_on_ptx() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_epilogue(&mut engine, target, false);
}
