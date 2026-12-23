//! Card 642: packed decode through the ROCm executor contract (`Engine<RocmDevice>`).
//!
//! Shared backend-parameterized checks live in `poot_executor_parity::packed_serving`. The three
//! ROCm-specific rows kept here cover planar E4M3-per-channel decode, swapped-role refusal, and
//! narrowed packed blocks/indexed contractions on `gfx1151`.

use std::collections::HashMap;
use std::sync::Arc;

use poot_executor::{Device, Engine, Executor, NoSync};
use poot_executor_parity::packed_serving as shared;
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{Builder, PackedSourceName, Slot, TensorType};
use poot_graph_plan::{CompileOptions, IndexedRows, Target};
use poot_quant::WeightFormat;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_quant::{PackedPayload, StoredBytes};
use poot_rocm_device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::DType;

fn engine() -> Option<(Engine<RocmDevice>, Target)> {
    let device = open_or_skip(DeviceBackend::Rocm, RocmDevice::new())?;
    let target = device.target();
    Some((Engine::new(device), target))
}

#[test]
fn packed_decode_through_the_contract_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_decode_bit_exact(&mut engine, target);
}

/// SC-004 (card 548): a packed E4M3-per-channel linear decode entry on `Engine<RocmDevice>` is
/// bit-exact against the 541 oracle decoder.
#[test]
fn packed_e4m3_per_channel_decode_through_the_contract_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    let format = WeightFormat::E4m3PerChannel {
        scale: poot_quant::ScaleEncoding::F32,
    };
    let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
        format,
        [shared::OUT, shared::K],
        97,
    ));
    let (graph, x_key, pos_key) = shared::slot_decode_graph(owner.weight());
    let owners = HashMap::from([("layer".to_string(), Arc::clone(&owner))]);
    let store = shared::store_for(&graph, &owners);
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
                x_key.clone(),
                vec![1, shared::K],
                DType::F32,
                shared::one_hot_bytes(1, shared::K, |_| k),
            ),
            (
                pos_key.clone(),
                vec![],
                DType::I32,
                shared::i32_bytes(&[step as i32]),
            ),
        ];
        let inputs = shared::slot_inputs(&values);
        let bytes = engine
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap_or_else(|e| panic!("{format:?} step {step}: {e}"))
            .read()
            .unwrap();
        shared::assert_decode_row(
            &format!("{format:?} step {step}"),
            &owner,
            &shared::bytes_to_f32(&bytes),
            k,
        );
    }
    engine.unload(exe).unwrap();
}

#[test]
fn packed_prefill_through_the_contract_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_prefill_bit_exact(&mut engine, target);
}

/// W11a: a packed carrier bound under the wrong role's component is refused before any device write.
#[test]
fn a_swapped_packed_role_is_refused_before_upload() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    let format = shared::formats()
        .into_iter()
        .find(|format| matches!(format, WeightFormat::Awq { .. }))
        .expect("the format list holds AWQ");
    let owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
        format,
        [shared::OUT, shared::K],
        3,
    ));
    let (graph, x_key, pos_key) = shared::slot_decode_graph(owner.weight());
    let swapped_owner = Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
        format,
        [shared::K, shared::OUT],
        3,
    ));
    let owners = HashMap::from([("layer".to_string(), swapped_owner)]);
    let store = shared::store_for(&graph, &owners);
    let mut weights = ConstWeights::new(&store);
    let named = weights.graph(&graph);
    let exe = engine
        .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
        .unwrap();
    let staged_program = shared::staged(target, &named);
    let Err(error) = engine.add_entry(exe, &staged_program) else {
        panic!("a role/shape-swapped packed carrier must be refused, not silently bound");
    };
    eprintln!("a_swapped_packed_role_is_refused_before_upload: observed {error}");
    let _ = (x_key, pos_key);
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
fn a_stack_past_512_mib_runs_whole_and_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_stack_past_512_mib_bit_exact(&mut engine, target);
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

#[test]
fn dense_e4m3_row_gather_is_bit_exact() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_dense_e4m3_row_gather_bit_exact(&mut engine, target);
}

#[test]
fn packed_loaders_match_the_oracle_on_every_output_on_rocm() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_loaders_match_oracle(&mut engine, target);
}

#[test]
fn a_packed_gemv_head_is_shared_with_the_standalone_gemv_on_rocm() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_head_shared(&mut engine, target);
}

#[test]
fn a_packed_gemv_epilogue_agrees_with_the_standalone_head_chain_on_rocm() {
    let Some((mut engine, target)) = engine() else {
        return;
    };
    shared::assert_packed_gemv_epilogue(&mut engine, target, true);
}
/// POOT-1339 Option A (ROCm device parity): `PackedContraction` (`Blocks` and `Indexed`) compiled with
/// `MatmulPrecision::Narrow` on real `gfx1151` hardware narrows prefill (`M > 1`) activations through
/// `store_narrowed_activations` (`FragmentTiled` + `activation_stored: Some(...)`), leaves decode (`M = 1`) as exact
/// `Schedule::Gemv` (`activation_stored: None`), and matches the `poot_eval` CPU oracle within tolerance.
#[test]
fn narrowed_packed_blocks_and_indexed_match_cpu_oracle_on_rocm() {
    use poot_graph_ir::ElementwiseBinOp;
    use poot_graph_ir::ops::{rmsnorm, silu};
    use poot_graph_plan::KernelChoice;
    use poot_kernelgen::{ContractionSpec, KernelRequest, PackedContraction, Schedule};
    use poot_test_util::assert_close_scaled;

    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);

    const NK: usize = 256;
    const NF: usize = 256;
    const EXPERTS: usize = 4;

    let fill = |seed: u64, n: usize| -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
            })
            .collect()
    };

    // Build real-magnitude packed weights (|w| <= 0.25) so multi-projection SwiGLU intermediates stay at trained-model
    // magnitudes rather than overflowing F16 or losing precision to massive cancellation.
    let real_magnitude_payload = |format: WeightFormat, shape: [usize; 2], seed: u64| {
        let weight = poot_quant::PackedWeight::try_new(format, shape).unwrap();
        let poot_quant::OperandStorage::Blocks(layout) = format.descriptor().storage else {
            unreachable!("{format:?} is a block format");
        };
        let max_code = match format {
            WeightFormat::Q8_0 => 127.0f32,
            WeightFormat::Q4_K => 15.0 * 63.0f32,
            other => panic!("unexpected format {other:?}"),
        };
        let mut bytes = poot_quant::test_support::packed::random_bytes(
            weight.source_bytes(poot_quant::SourceRole::Blocks),
            seed,
        );
        for (block_idx, block) in bytes.chunks_mut(layout.bytes).enumerate() {
            for role in [poot_quant::OperandRole::Scale, poot_quant::OperandRole::Min] {
                let Some(field) = layout.field(role) else {
                    continue;
                };
                let byte = (field.field.pieces[0].layout.bit(0) / 8) as usize;
                let s = ((seed ^ (block_idx as u64 * 0x9e37_79b9)) & 0xff) as f32 / 256.0;
                let scale = (0.25 / max_code) * (0.5 + 0.5 * s);
                block[byte..byte + 2]
                    .copy_from_slice(&poot_tensor::float::f32_to_f16(scale).to_le_bytes());
            }
        }
        poot_quant::PackedPayload::try_new(
            weight,
            [(
                poot_quant::SourceRole::Blocks,
                poot_quant::StoredBytes::from(bytes),
            )],
        )
        .unwrap()
    };

    // 1. Packed Blocks (Q8_0 & Q4_K): M = 1 (Gemv, exact) and M = 160 (FragmentTiled, narrowed activations).
    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let wg_owner = Arc::new(real_magnitude_payload(format, [NF, NK], 201));
        let wu_owner = Arc::new(real_magnitude_payload(format, [NF, NK], 202));
        let wd_owner = Arc::new(real_magnitude_payload(format, [NK, NF], 203));
        let norm_vals = fill(204, NK);

        for m in [1usize, 160] {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, NK]))
                .unwrap();
            let norm = b.constant("norm", TensorType::f32(vec![NK])).unwrap();
            let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
            let gate = silu(
                &b,
                poot_graph_ir::test_support::packed_graphs::packed_linear(
                    &b,
                    h,
                    "wg",
                    wg_owner.weight(),
                    None,
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            let up = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b,
                h,
                "wu",
                wu_owner.weight(),
                None,
                None,
            )
            .unwrap();
            let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
            let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b,
                act,
                "wd",
                wd_owner.weight(),
                None,
                None,
            )
            .unwrap();
            let graph = b.finish(out).unwrap();
            let x_key = graph.meta(x.id()).slot_key().unwrap().clone();

            let mut store_builder = WeightStore::builder();
            store_builder
                .insert(
                    "norm",
                    WeightEntry::Dense(
                        DenseWeight::try_new(
                            DType::F32,
                            vec![NK],
                            StoredBytes::from(shared::f32_bytes(&norm_vals)),
                        )
                        .unwrap(),
                    ),
                )
                .unwrap();
            store_builder
                .insert("wg", WeightEntry::Packed(Arc::clone(&wg_owner)))
                .unwrap();
            store_builder
                .insert("wu", WeightEntry::Packed(Arc::clone(&wu_owner)))
                .unwrap();
            store_builder
                .insert("wd", WeightEntry::Packed(Arc::clone(&wd_owner)))
                .unwrap();
            let store = Arc::new(store_builder.build());
            let mut weights = ConstWeights::new(&store);
            let named = weights.graph(&graph);
            let exe = engine
                .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
                .unwrap();

            let options = CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                .with_matmul_precision(poot_graph_ir::MatmulPrecision::Narrow);
            let program =
                poot_graph_plan::test_support::compile_single(&named, target, &options).unwrap();
            let stage_prog = program.stages().next().unwrap().2;
            let compiled = stage_prog.graph();
            use poot_kernelgen::{SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights};
            let mut found_packed = 0usize;
            let mut found_sibling = 0usize;
            for (eqn, _) in stage_prog.planned() {
                match stage_prog.kernel_choice(eqn) {
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::Packed(PackedContraction {
                            schedule,
                            activation_stored,
                            ..
                        }),
                    )) => {
                        found_packed += 1;
                        if m > 1 {
                            assert!(
                                matches!(schedule, Schedule::FragmentTiled { .. }),
                                "{format:?} blocks m={m}: expected FragmentTiled, got {schedule:?}"
                            );
                            assert!(
                                activation_stored.is_some(),
                                "{format:?} blocks m={m}: expected narrowed activation_stored"
                            );
                        } else {
                            assert!(
                                matches!(schedule, Schedule::Gemv { .. }),
                                "{format:?} blocks m=1: expected Gemv, got {schedule:?}"
                            );
                            assert_eq!(
                                *activation_stored, None,
                                "{format:?} blocks m=1: activation_stored must be None"
                            );
                        }
                    }
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::SiblingGemv(SiblingGemvSpec {
                            weights: SiblingGemvWeights::Packed(_),
                            mode: SiblingGemvMode::Combined { siblings: 2, .. },
                            schedule,
                            ..
                        }),
                    )) => {
                        found_sibling += 1;
                        assert_eq!(
                            m, 1,
                            "{format:?} blocks m={m}: SiblingGemv Combined must run at m=1 only"
                        );
                        assert!(
                            matches!(schedule, Schedule::Gemv { .. }),
                            "{format:?} blocks m=1: expected Gemv on SiblingGemv, got {schedule:?}"
                        );
                    }
                    _ => {}
                }
            }
            if m > 1 {
                assert_eq!(found_packed, 3, "{format:?} blocks m={m}");
                assert_eq!(found_sibling, 0, "{format:?} blocks m={m}");
            } else {
                // At decode m=1, `gate` and `up` fuse into one Combined SiblingGemv, leaving `down` as Packed.
                assert_eq!(found_packed, 1, "{format:?} blocks m={m}");
                assert_eq!(found_sibling, 1, "{format:?} blocks m={m}");
            }

            let entry = engine.add_entry(exe, &program).unwrap();
            let x_vals = fill(205 + m as u64, m * NK);
            let x_bytes = shared::f32_bytes(&x_vals);
            let slot_vals = [(x_key.clone(), vec![m, NK], DType::F32, x_bytes)];
            let inputs = shared::slot_inputs(&slot_vals);
            let got = shared::bytes_to_f32(
                &engine
                    .step(exe, entry, &inputs, &mut NoSync)
                    .unwrap()
                    .read()
                    .unwrap(),
            );

            // Evaluate the compiled (narrowed) graph on the CPU oracle with the exact same weights and activations.
            let mut renamed_to_orig: HashMap<String, String> = HashMap::new();
            for &id in graph.inputs() {
                if let (Some(orig), Some(renamed)) = (graph.meta(id).name(), named.meta(id).name())
                {
                    renamed_to_orig.insert(renamed.into_owned(), orig.into_owned());
                }
            }
            let mut eval_inputs: HashMap<poot_graph_ir::ValueId, poot_eval::Value> = HashMap::new();
            for &id in compiled.inputs() {
                let meta = compiled.meta(id);
                if meta.slot_key() == Some(&x_key) {
                    eval_inputs.insert(
                        id,
                        poot_eval::Value::Host(poot_tensor::HostTensor::f32(
                            vec![m, NK],
                            x_vals.clone(),
                        )),
                    );
                } else if let Some(name) = meta.name() {
                    let orig = renamed_to_orig
                        .get(name.as_ref())
                        .map(String::as_str)
                        .unwrap_or(name.as_ref());
                    if orig == "norm" {
                        eval_inputs.insert(
                            id,
                            poot_eval::Value::Host(poot_tensor::HostTensor::f32(
                                vec![NK],
                                norm_vals.clone(),
                            )),
                        );
                    } else if let Some(parsed) = PackedSourceName::parse(orig) {
                        let owner = match parsed.linear_id() {
                            "wg" => Arc::clone(&wg_owner),
                            "wu" => Arc::clone(&wu_owner),
                            "wd" => Arc::clone(&wd_owner),
                            other => panic!("unexpected packed id {other}"),
                        };
                        eval_inputs.insert(
                            id,
                            poot_eval::Value::Packed(poot_quant::PackedComponentRef::new(
                                owner,
                                parsed.role(),
                            )),
                        );
                    }
                }
            }
            let oracle = poot_eval::eval(compiled, &eval_inputs, poot_eval::EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap();
            let want = oracle.as_f32().unwrap();
            assert_close_scaled(
                &got,
                want,
                5e-3,
                &format!("{format:?} blocks m={m}: ROCm narrowed vs CPU oracle"),
            );
            engine.unload(exe).unwrap();
        }
    }

    // 2. Packed Indexed (Q8_0 & Q4_K): M = 1 (Gemv, exact) and M = 160 (FragmentTiled, narrowed activations).
    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let make_stack = |out_dim: usize, in_dim: usize, seed: u64| {
            let owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
                .map(|e| {
                    Arc::new(real_magnitude_payload(
                        format,
                        [out_dim, in_dim],
                        seed + e as u64 * 17,
                    ))
                })
                .collect();
            let stack = Arc::new(poot_quant::PackedStack::try_new(owners.clone()).unwrap());
            (owners, stack)
        };
        let (wg_owners, wg_stack) = make_stack(NF, NK, 301);
        let (wu_owners, wu_stack) = make_stack(NF, NK, 351);
        let (wd_owners, wd_stack) = make_stack(NK, NF, 401);
        let norm_vals = fill(450, NK);

        for m in [1usize, 160] {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, NK]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    poot_graph_ir::IndexRange::below(EXPERTS).unwrap(),
                )
                .unwrap();
            let norm = b.constant("norm", TensorType::f32(vec![NK])).unwrap();

            let emit_indexed =
                |id: &str, act: poot_graph_ir::Traced, stack: &Arc<poot_quant::PackedStack>| {
                    let descriptor = stack.weight();
                    let carriers: Vec<_> = descriptor
                        .sources()
                        .into_iter()
                        .map(|role| {
                            let name = PackedSourceName::new(id, role).to_string();
                            let shape = vec![EXPERTS, descriptor.slab_bytes(role)];
                            b.constant(&name, TensorType::new(shape, DType::I8))
                                .unwrap()
                        })
                        .collect();
                    let mut plan = b.append_plan(0).unwrap();
                    let mut operands = vec![
                        poot_graph_ir::Atom::Value(act.id()),
                        poot_graph_ir::Atom::Value(ids.id()),
                    ];
                    operands.extend(carriers.iter().map(|c| poot_graph_ir::Atom::Value(c.id())));
                    let result = plan
                        .equation(
                            poot_graph_ir::OpKind::packed_contraction(
                                descriptor,
                                poot_graph_ir::ContractionRows::Indexed {
                                    experts: EXPERTS,
                                    rows: poot_graph_ir::ExpertRows::PerRow,
                                },
                            ),
                            operands,
                        )
                        .unwrap();
                    plan.declare_result(result).unwrap();
                    let mut prepared = b.preflight_append(plan).unwrap();
                    b.commit_append(&mut prepared).unwrap()
                };

            let h = rmsnorm(&b, x, norm, 1e-6).unwrap();
            let gate = silu(&b, emit_indexed("wg", h, &wg_stack)).unwrap();
            let up = emit_indexed("wu", h, &wu_stack);
            let act = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
            let out = emit_indexed("wd", act, &wd_stack);
            let graph = b.finish(out).unwrap();
            let x_key = graph.meta(x.id()).slot_key().unwrap().clone();
            let ids_key = graph.meta(ids.id()).slot_key().unwrap().clone();

            let mut store_builder = WeightStore::builder();
            store_builder
                .insert(
                    "norm",
                    WeightEntry::Dense(
                        DenseWeight::try_new(
                            DType::F32,
                            vec![NK],
                            StoredBytes::from(shared::f32_bytes(&norm_vals)),
                        )
                        .unwrap(),
                    ),
                )
                .unwrap();
            for (prefix, owners) in [("wg", &wg_owners), ("wu", &wu_owners), ("wd", &wd_owners)] {
                for (e, owner) in owners.iter().enumerate() {
                    store_builder
                        .insert(
                            format!("{prefix}.{e}"),
                            WeightEntry::Packed(Arc::clone(owner)),
                        )
                        .unwrap();
                }
            }
            let store = Arc::new(store_builder.build());
            let mut weights = ConstWeights::new(&store);
            let named = weights.graph(&graph);
            let exe = engine
                .load_weights(Arc::clone(&store), Arc::new(weights.map()), None)
                .unwrap();

            let options = CompileOptions {
                indexed_rows_pin: (m > 1).then_some(IndexedRows::Grouped),
                declare_precision: m > 1,
                ..CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                    .with_matmul_precision(poot_graph_ir::MatmulPrecision::Narrow)
            };
            let program =
                poot_graph_plan::test_support::compile_single(&named, target, &options).unwrap();
            let stage_prog = program.stages().next().unwrap().2;
            let compiled = stage_prog.graph();
            use poot_kernelgen::{SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights};
            let mut found_packed = 0usize;
            let mut found_sibling = 0usize;
            let mut found_sibling_tiled = 0usize;
            for (eqn, _) in stage_prog.planned() {
                match stage_prog.kernel_choice(eqn) {
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::Packed(PackedContraction {
                            schedule,
                            activation_stored,
                            ..
                        }),
                    )) => {
                        found_packed += 1;
                        if m > 1 {
                            assert!(
                                matches!(schedule, Schedule::FragmentTiled { .. }),
                                "{format:?} indexed m={m}: expected FragmentTiled, got {schedule:?}"
                            );
                            assert!(
                                activation_stored.is_some(),
                                "{format:?} indexed m={m}: expected narrowed activation_stored"
                            );
                        } else {
                            assert!(
                                matches!(schedule, Schedule::Gemv { .. }),
                                "{format:?} indexed m=1: expected Gemv, got {schedule:?}"
                            );
                            assert_eq!(
                                *activation_stored, None,
                                "{format:?} indexed m=1: activation_stored must be None"
                            );
                        }
                    }
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::SiblingGemv(SiblingGemvSpec {
                            weights: SiblingGemvWeights::PackedIndexed { .. },
                            mode: SiblingGemvMode::Combined { siblings: 2, .. },
                            schedule,
                            ..
                        }),
                    )) => {
                        found_sibling += 1;
                        assert_eq!(
                            m, 1,
                            "{format:?} indexed m={m}: SiblingGemv Combined must run at m=1 only"
                        );
                        assert!(
                            matches!(schedule, Schedule::Gemv { .. }),
                            "{format:?} indexed m=1: expected Gemv on SiblingGemv, got {schedule:?}"
                        );
                    }
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::SiblingTiled(poot_kernelgen::SiblingTiledSpec {
                            weights: poot_kernelgen::SiblingTiledWeights::PackedIndexed { .. },
                            combined: Some(_),
                            ns,
                            schedule,
                            activation_stored,
                            ..
                        }),
                    )) => {
                        found_sibling_tiled += 1;
                        assert!(
                            m > 1,
                            "{format:?} indexed m={m}: SiblingTiled Combined must run at m>1 only"
                        );
                        assert_eq!(ns.len(), 2, "{format:?} indexed m={m}");
                        assert!(
                            matches!(schedule, Schedule::FragmentTiled { .. }),
                            "{format:?} indexed m={m}: expected FragmentTiled on SiblingTiled, got {schedule:?}"
                        );
                        assert!(
                            activation_stored.is_some(),
                            "{format:?} indexed m={m}: expected narrowed activation_stored on SiblingTiled"
                        );
                    }
                    _ => {}
                }
            }
            if m > 1 {
                // At prefill m>1, `gate` and `up` fuse into one Combined SiblingTiled, leaving `down` as Packed.
                assert_eq!(found_packed, 1, "{format:?} indexed m={m}");
                assert_eq!(found_sibling, 0, "{format:?} indexed m={m}");
                assert_eq!(found_sibling_tiled, 1, "{format:?} indexed m={m}");
            } else {
                // At decode m=1, `gate` and `up` fuse into one Combined SiblingGemv, leaving `down` as Packed.
                assert_eq!(found_packed, 1, "{format:?} indexed m={m}");
                assert_eq!(found_sibling, 1, "{format:?} indexed m={m}");
                assert_eq!(found_sibling_tiled, 0, "{format:?} indexed m={m}");
            }

            let entry = engine.add_entry(exe, &program).unwrap();
            let x_vals = fill(460 + m as u64, m * NK);
            let id_vals: Vec<i32> = (0..m).map(|r| ((r * 3 + 1) % EXPERTS) as i32).collect();
            let slot_vals = [
                (
                    x_key.clone(),
                    vec![m, NK],
                    DType::F32,
                    shared::f32_bytes(&x_vals),
                ),
                (
                    ids_key.clone(),
                    vec![m],
                    DType::I32,
                    shared::i32_bytes(&id_vals),
                ),
            ];
            let inputs = shared::slot_inputs(&slot_vals);
            let got = shared::bytes_to_f32(
                &engine
                    .step(exe, entry, &inputs, &mut NoSync)
                    .unwrap()
                    .read()
                    .unwrap(),
            );

            let mut renamed_to_orig: HashMap<String, String> = HashMap::new();
            for &id in graph.inputs() {
                if let (Some(orig), Some(renamed)) = (graph.meta(id).name(), named.meta(id).name())
                {
                    renamed_to_orig.insert(renamed.into_owned(), orig.into_owned());
                }
            }
            let mut eval_inputs: HashMap<poot_graph_ir::ValueId, poot_eval::Value> = HashMap::new();
            for &id in compiled.inputs() {
                let meta = compiled.meta(id);
                if meta.slot_key() == Some(&x_key) {
                    eval_inputs.insert(
                        id,
                        poot_eval::Value::Host(poot_tensor::HostTensor::f32(
                            vec![m, NK],
                            x_vals.clone(),
                        )),
                    );
                } else if meta.slot_key() == Some(&ids_key) {
                    eval_inputs.insert(
                        id,
                        poot_eval::Value::Host(poot_tensor::HostTensor::i32(
                            vec![m],
                            id_vals.clone(),
                        )),
                    );
                } else if let Some(name) = meta.name() {
                    let orig = renamed_to_orig
                        .get(name.as_ref())
                        .map(String::as_str)
                        .unwrap_or(name.as_ref());
                    if orig == "norm" {
                        eval_inputs.insert(
                            id,
                            poot_eval::Value::Host(poot_tensor::HostTensor::f32(
                                vec![NK],
                                norm_vals.clone(),
                            )),
                        );
                    } else if let Some(parsed) = PackedSourceName::parse(orig) {
                        let stack = match parsed.linear_id() {
                            "wg" => Arc::clone(&wg_stack),
                            "wu" => Arc::clone(&wu_stack),
                            "wd" => Arc::clone(&wd_stack),
                            other => panic!("unexpected packed stack id {other}"),
                        };
                        eval_inputs.insert(
                            id,
                            poot_eval::Value::PackedStack(
                                poot_quant::PackedStackComponentRef::new(stack, parsed.role()),
                            ),
                        );
                    }
                }
            }
            let oracle = poot_eval::eval(compiled, &eval_inputs, poot_eval::EvalOptions::default())
                .unwrap()
                .output
                .into_host()
                .unwrap();
            let want = oracle.as_f32().unwrap();
            assert_close_scaled(
                &got,
                want,
                5e-3,
                &format!("{format:?} indexed m={m}: ROCm narrowed vs CPU oracle"),
            );
            engine.unload(exe).unwrap();
        }
    }
}
