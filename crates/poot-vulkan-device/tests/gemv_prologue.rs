//! Live Vulkan (with VVL) GPU parity tests for:
//! 1. Single-row `RMSNorm` (`BF16` scale) prologue fused into decode GEMV & `SiblingGemv`
//!    (`Dense`, `Q4_K`, `Q6_K`, `Separate` QKV, `Combined` SwiGLU, and 2-consumer
//!    `Sibling(Q+K, Q4_K) + Packed(V, Q6_K)`).
//! 2. Broadcast-free `Broadcast([1, k, K]) -> Reshape([k, K])` stride-0 activation views in
//!    `PackedContraction(Indexed)` and `SiblingContraction(PackedIndexed, Combined)` (`Q6_K` and
//!    `E2m1Row32`).

use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine};
use poot_executor_parity::{Fixture, StepFixture, run_parity};
use poot_graph_ir::test_support::packed_graphs::packed_linear;
use poot_graph_ir::{
    Atom, Builder, ContractionRows, Graph, IndexRange, MatmulPrecision, OpKind, OperandPrecision,
    Slot, TensorType, Traced, ops, packed_source_constants, packed_stack_source_type,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Program, Target, compile};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore, WeightStoreBuilder};
use poot_quant::{PackedWeight, StoredBytes, WeightFormat};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::{DType, HostTensor};
use poot_vulkan_device::VulkanDevice;

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
}

fn bf16_bytes(count: usize, seed: u64, scale: f32) -> Vec<u8> {
    f32_values(count, seed, scale)
        .into_iter()
        .map(poot_tensor::float::f32_to_bf16)
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn insert_bf16(
    builder: &mut WeightStoreBuilder,
    name: &str,
    shape: Vec<usize>,
    seed: u64,
    scale: f32,
) {
    let count: usize = shape.iter().product();
    let weight = DenseWeight::try_new(
        DType::BF16,
        shape,
        StoredBytes::from(bf16_bytes(count, seed, scale)),
    )
    .unwrap();
    builder.insert(name, WeightEntry::Dense(weight)).unwrap();
}

fn insert_packed(
    builder: &mut WeightStoreBuilder,
    name: &str,
    format: WeightFormat,
    shape: [usize; 2],
    seed: u64,
) {
    let payload = Arc::new(prescribed_scale_payload(format, shape, seed));
    builder.insert(name, WeightEntry::Packed(payload)).unwrap();
}

fn insert_stack(
    builder: &mut WeightStoreBuilder,
    prefix: &str,
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) {
    for e in 0..experts {
        let payload = Arc::new(prescribed_scale_payload(
            format,
            shape,
            seed + 17 * e as u64,
        ));
        builder
            .insert(format!("{prefix}.{e}"), WeightEntry::Packed(payload))
            .unwrap();
    }
}

fn trace_rmsnorm(b: &Builder, x: Traced, scale_name: &str, k: usize) -> Traced {
    let w_bf16 = b
        .constant(scale_name, TensorType::new(vec![k], DType::BF16))
        .unwrap();
    let w_f32 = b.cast(w_bf16, DType::F32).unwrap();
    ops::rmsnorm(b, x, w_f32, 1e-6).unwrap()
}

fn trace_dense_proj(b: &Builder, x: Traced, w_name: &str, n: usize, k: usize) -> Traced {
    let w = b
        .constant(w_name, TensorType::new(vec![n, k], DType::BF16))
        .unwrap();
    let wt = b.transpose(w, vec![1, 0]).unwrap();
    ops::linear(b, x, wt, None).unwrap()
}

fn emit_indexed_linear(
    b: &Builder,
    x: Traced,
    ids: Traced,
    prefix: &str,
    desc: PackedWeight,
    experts: usize,
) -> Traced {
    let mut operands = vec![Atom::Value(x.id()), Atom::Value(ids.id())];
    for ((name, _), role) in packed_source_constants(prefix, desc)
        .into_iter()
        .zip(desc.sources())
    {
        let carrier = b
            .constant(name.as_str(), packed_stack_source_type(desc, experts, role))
            .unwrap();
        operands.push(Atom::Value(carrier.id()));
    }
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::per_row(experts),
                precision: OperandPrecision::Exact,
            },
            operands,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    b.commit_append(&mut prepared).unwrap()
}

fn dispatch_count(program: &Program) -> usize {
    program
        .plans()
        .iter()
        .map(|p| match p {
            Plan::Dispatches(d) => d.len(),
            _ => 0,
        })
        .sum()
}

fn prologue_count(program: &Program) -> usize {
    program
        .graph()
        .eqns()
        .iter()
        .filter(|e| {
            matches!(
                e.op,
                OpKind::ContractionEpilogue {
                    prologue: Some(_),
                    ..
                } | OpKind::SiblingContraction {
                    prologue: Some(_),
                    ..
                }
            )
        })
        .count()
}

fn compile_exact(graph: &Graph, target: &Target) -> Program {
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(graph, target, &opts).unwrap()
}

fn run_single_act_case<D: Device>(
    engine: &mut Engine<D>,
    target: &Target,
    name: &'static str,
    graph: Graph,
    store: WeightStore,
    k: usize,
    (expected_dispatches, expected_prologues): (usize, usize),
) {
    let program = compile_exact(&graph, target);
    assert_eq!(
        dispatch_count(&program),
        expected_dispatches,
        "{name}: unexpected dispatch count"
    );
    assert!(
        !program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::FusedRow(_))),
        "{name}: standalone FusedRow must vanish"
    );
    assert_eq!(
        prologue_count(&program),
        expected_prologues,
        "{name}: unexpected prologue count"
    );
    let kx = graph
        .inputs()
        .iter()
        .find_map(|&id| graph.meta(id).slot_key().cloned())
        .unwrap();
    let steps = (0..2usize)
        .map(|step| {
            vec![StepFixture {
                key: kx.clone(),
                tensor: HostTensor::f32(vec![1, k], f32_values(k, 500 + step as u64, 0.8)),
            }]
        })
        .collect();
    let fixture = Fixture {
        name,
        graph,
        store,
        steps,
    };
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    run_parity(engine, *target, &fixture, &mut oracle).unwrap_or_else(|e| panic!("{name}: {e}"));
}

#[test]
fn vulkan_gemv_prologue_and_broadcast_indexed_match_oracle() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);

    // 1. RMSNorm(BF16) -> DenseContraction (BF16).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = trace_dense_proj(&b, normed, "w", n, k);
        let graph = b.finish(out).unwrap();
        let mut sb = WeightStore::builder();
        insert_bf16(&mut sb, "norm.w", vec![k], 11, 1.0);
        insert_bf16(&mut sb, "w", vec![n, k], 12, 0.25);
        run_single_act_case(
            &mut engine,
            &target,
            "vk_prologue_dense",
            graph,
            sb.build(),
            k,
            (1, 1),
        );
    }

    // 2. RMSNorm(BF16) -> PackedContraction (Q4_K and Q6_K).
    for (label, format) in [
        ("vk_prologue_q4k", WeightFormat::Q4_K),
        ("vk_prologue_q6k", WeightFormat::Q6_K),
    ] {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let desc = PackedWeight::try_new(format, [n, k]).unwrap();
        let out = packed_linear(&b, normed, "w", desc, None, None).unwrap();
        let graph = b.finish(out).unwrap();
        let mut sb = WeightStore::builder();
        insert_bf16(&mut sb, "norm.w", vec![k], 21, 1.0);
        insert_packed(&mut sb, "w", format, [n, k], 22);
        run_single_act_case(&mut engine, &target, label, graph, sb.build(), k, (1, 1));
    }

    // 3. RMSNorm(BF16) -> Sibling(Separate QKV, Q4_K) + Concat.
    {
        let (k, nq, nk, nv) = (256usize, 128usize, 64usize, 64usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let q = packed_linear(
            &b,
            normed,
            "wq",
            PackedWeight::try_new(WeightFormat::Q4_K, [nq, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let kk = packed_linear(
            &b,
            normed,
            "wk",
            PackedWeight::try_new(WeightFormat::Q4_K, [nk, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let v = packed_linear(
            &b,
            normed,
            "wv",
            PackedWeight::try_new(WeightFormat::Q4_K, [nv, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let out = b.concat(1, &[q, kk, v]).unwrap();
        let graph = b.finish(out).unwrap();
        let mut sb = WeightStore::builder();
        insert_bf16(&mut sb, "norm.w", vec![k], 31, 1.0);
        insert_packed(&mut sb, "wq", WeightFormat::Q4_K, [nq, k], 32);
        insert_packed(&mut sb, "wk", WeightFormat::Q4_K, [nk, k], 33);
        insert_packed(&mut sb, "wv", WeightFormat::Q4_K, [nv, k], 34);
        run_single_act_case(
            &mut engine,
            &target,
            "vk_prologue_sep_qkv",
            graph,
            sb.build(),
            k,
            (2, 1),
        );
    }

    // 4. RMSNorm(BF16) -> Sibling(Combined SwiGLU, Q4_K).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
        let gate = packed_linear(&b, normed, "wg", desc, None, None).unwrap();
        let up = packed_linear(&b, normed, "wu", desc, None, None).unwrap();
        let out = ops::swiglu(&b, gate, up).unwrap();
        let graph = b.finish(out).unwrap();
        let mut sb = WeightStore::builder();
        insert_bf16(&mut sb, "norm.w", vec![k], 41, 1.0);
        insert_packed(&mut sb, "wg", WeightFormat::Q4_K, [n, k], 42);
        insert_packed(&mut sb, "wu", WeightFormat::Q4_K, [n, k], 43);
        run_single_act_case(
            &mut engine,
            &target,
            "vk_prologue_comb_swiglu",
            graph,
            sb.build(),
            k,
            (1, 1),
        );
    }

    // 5. 2-consumer RMSNorm(BF16) -> Sibling(Q+K, Q4_K) + Packed(V, Q6_K) + Concat.
    {
        let (k, nq, nk, nv) = (256usize, 128usize, 64usize, 64usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let q = packed_linear(
            &b,
            normed,
            "wq",
            PackedWeight::try_new(WeightFormat::Q4_K, [nq, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let kk = packed_linear(
            &b,
            normed,
            "wk",
            PackedWeight::try_new(WeightFormat::Q4_K, [nk, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let v = packed_linear(
            &b,
            normed,
            "wv",
            PackedWeight::try_new(WeightFormat::Q6_K, [nv, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let out = b.concat(1, &[q, kk, v]).unwrap();
        let graph = b.finish(out).unwrap();
        let mut sb = WeightStore::builder();
        insert_bf16(&mut sb, "norm.w", vec![k], 51, 1.0);
        insert_packed(&mut sb, "wq", WeightFormat::Q4_K, [nq, k], 52);
        insert_packed(&mut sb, "wk", WeightFormat::Q4_K, [nk, k], 53);
        insert_packed(&mut sb, "wv", WeightFormat::Q6_K, [nv, k], 54);
        run_single_act_case(
            &mut engine,
            &target,
            "vk_prologue_two_consumers",
            graph,
            sb.build(),
            k,
            (3, 2),
        );
    }

    // 6. Broadcast-free Indexed Packed GEMV and SiblingGemv (Q6_K and E2m1Row32).
    for (name_single, name_sib, format) in [
        (
            "vk_bc_indexed_q6k",
            "vk_bc_indexed_sib_q6k",
            WeightFormat::Q6_K,
        ),
        (
            "vk_bc_indexed_e2m1",
            "vk_bc_indexed_sib_e2m1",
            WeightFormat::E2m1Row32,
        ),
    ] {
        let (experts, m, k, n) = (6usize, 8usize, 256usize, 64usize);
        let desc = PackedWeight::try_new(format, [n, k]).unwrap();

        // Single PackedContraction(Indexed)
        {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let x3 = b.reshape(x, vec![1, 1, k]).unwrap();
            let bc = b.broadcast(x3, vec![1, m, k]).unwrap();
            let flat = b.reshape(bc, vec![m, k]).unwrap();
            let out = emit_indexed_linear(&b, flat, ids, "moe.gate", desc, experts);
            let graph = b.finish(out).unwrap();

            let program = compile_exact(&graph, &target);
            assert_eq!(
                dispatch_count(&program),
                1,
                "{name_single}: broadcast must vanish"
            );
            assert!(
                program
                    .plans()
                    .iter()
                    .any(|p| matches!(p, Plan::View { strides, .. } if strides == &[0, 1])),
                "{name_single}: expected stride [0, 1] Plan::View"
            );

            let mut sb = WeightStore::builder();
            insert_stack(&mut sb, "moe.gate", format, experts, [n, k], 71);
            let store = sb.build();
            let kx = graph
                .inputs()
                .iter()
                .find_map(|&id| {
                    (graph.aval(id).dtype == DType::F32)
                        .then(|| graph.meta(id).slot_key().cloned())
                        .flatten()
                })
                .unwrap();
            let ki = graph
                .inputs()
                .iter()
                .find_map(|&id| {
                    (graph.aval(id).dtype == DType::I32)
                        .then(|| graph.meta(id).slot_key().cloned())
                        .flatten()
                })
                .unwrap();
            let steps = (0..2usize)
                .map(|step| {
                    let ids_vec: Vec<i32> = (0..m)
                        .map(|i| ((i * 2 + 1 + step) % experts) as i32)
                        .collect();
                    vec![
                        StepFixture {
                            key: kx.clone(),
                            tensor: HostTensor::f32(
                                vec![1, k],
                                f32_values(k, 700 + step as u64, 0.5),
                            ),
                        },
                        StepFixture {
                            key: ki.clone(),
                            tensor: HostTensor::i32(vec![m], ids_vec),
                        },
                    ]
                })
                .collect();
            let fixture = Fixture {
                name: name_single,
                graph,
                store,
                steps,
            };
            let mut oracle = oracle_for(&fixture.graph, &fixture.store);
            run_parity(&mut engine, target, &fixture, &mut oracle)
                .unwrap_or_else(|e| panic!("{name_single}: {e}"));
        }

        // Combined SiblingContraction(PackedIndexed, SwiGLU)
        {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let x3 = b.reshape(x, vec![1, 1, k]).unwrap();
            let bc = b.broadcast(x3, vec![1, m, k]).unwrap();
            let flat = b.reshape(bc, vec![m, k]).unwrap();
            let gate = emit_indexed_linear(&b, flat, ids, "moe.gate", desc, experts);
            let up = emit_indexed_linear(&b, flat, ids, "moe.up", desc, experts);
            let out = ops::swiglu(&b, gate, up).unwrap();
            let graph = b.finish(out).unwrap();

            let program = compile_exact(&graph, &target);
            assert_eq!(
                dispatch_count(&program),
                1,
                "{name_sib}: broadcast must vanish"
            );
            assert!(
                program
                    .plans()
                    .iter()
                    .any(|p| matches!(p, Plan::View { strides, .. } if strides == &[0, 1])),
                "{name_sib}: expected stride [0, 1] Plan::View"
            );

            let mut sb = WeightStore::builder();
            insert_stack(&mut sb, "moe.gate", format, experts, [n, k], 81);
            insert_stack(&mut sb, "moe.up", format, experts, [n, k], 91);
            let store = sb.build();
            let kx = graph
                .inputs()
                .iter()
                .find_map(|&id| {
                    (graph.aval(id).dtype == DType::F32)
                        .then(|| graph.meta(id).slot_key().cloned())
                        .flatten()
                })
                .unwrap();
            let ki = graph
                .inputs()
                .iter()
                .find_map(|&id| {
                    (graph.aval(id).dtype == DType::I32)
                        .then(|| graph.meta(id).slot_key().cloned())
                        .flatten()
                })
                .unwrap();
            let steps = (0..2usize)
                .map(|step| {
                    let ids_vec: Vec<i32> =
                        (0..m).map(|i| ((i * 3 + step) % experts) as i32).collect();
                    vec![
                        StepFixture {
                            key: kx.clone(),
                            tensor: HostTensor::f32(
                                vec![1, k],
                                f32_values(k, 800 + step as u64, 0.5),
                            ),
                        },
                        StepFixture {
                            key: ki.clone(),
                            tensor: HostTensor::i32(vec![m], ids_vec),
                        },
                    ]
                })
                .collect();
            let fixture = Fixture {
                name: name_sib,
                graph,
                store,
                steps,
            };
            let mut oracle = oracle_for(&fixture.graph, &fixture.store);
            run_parity(&mut engine, target, &fixture, &mut oracle)
                .unwrap_or_else(|e| panic!("{name_sib}: {e}"));
        }
    }
}
