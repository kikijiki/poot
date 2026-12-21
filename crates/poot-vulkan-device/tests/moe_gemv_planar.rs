//! POOT-1768 Part 1 raw-Vulkan (Strix Halo gfx1151) parity and `E2m1Row32` `gpt-oss-20b` microbenchmark:
//! - Parity of `E2m1Row32` and `Q6_K` `PackedIndexed` `Combined` `SiblingContraction` (Gate+Up+SwiGLU)
//!   against `poot_eval` through the executor contract (`Engine<VulkanDevice>`).
//! - Standalone `E2m1Row32` `packed_indexed_gemv` microbenchmark at `gpt-oss-20b` dimensions
//!   (`experts = 32, M = 4, N = 5760, K = 2880` and `N = 2880, K = 2880`) comparing pinned `run = 8`
//!   (old 32-bit cap) against `run = 32` (new 128-bit `read_run` path) and the planner's default geometry.

use std::sync::Arc;
use std::time::{Duration, Instant};

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{
    DetailedTiming, Device, DeviceTime, Engine, Executor, NoSync, StepInputs, TimingOptions,
};
use poot_executor_parity::{Fixture, StepFixture, run_parity};
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{
    Atom, Builder, ContractionRows, ElementwiseBinOp, Graph, IndexRange, MatmulPrecision, OpKind,
    OperandPrecision, SiblingKind, SiblingOutput, Slot, TensorType, Traced, ops,
    packed_source_constants, packed_stack_source_type,
};
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{CompileLimits, CompileOptions, PackedGemvPin, compile};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::weights::{WeightEntry, WeightStore, WeightStoreBuilder};
use poot_quant::{PackedWeight, WeightFormat};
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

fn build_moe_swiglu_graph(
    format: WeightFormat,
    experts: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let gate = emit_indexed_linear(&b, x, ids, "moe.gate", desc, experts);
    let up = emit_indexed_linear(&b, x, ids, "moe.up", desc, experts);
    let act = ops::silu(&b, gate).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, act, up).unwrap();
    b.finish(out).unwrap()
}

fn build_single_indexed_graph(
    format: WeightFormat,
    experts: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let ids = b
        .slot_named_ranged(
            Slot::Activation,
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let out = emit_indexed_linear(&b, x, ids, "moe.down", desc, experts);
    b.finish(out).unwrap()
}

#[test]
fn vulkan_moe_e2m1_and_q6k_packed_indexed_sibling_match_oracle() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);

    for (name, format, experts, m, n, k) in [
        (
            "vulkan_moe_e2m1_swiglu",
            WeightFormat::E2m1Row32,
            4usize,
            4usize,
            64usize,
            128usize,
        ),
        (
            "vulkan_moe_q6k_swiglu",
            WeightFormat::Q6_K,
            4usize,
            8usize,
            64usize,
            256usize,
        ),
    ] {
        let mut store_builder = WeightStore::builder();
        insert_stack(&mut store_builder, "moe.gate", format, experts, [n, k], 101);
        insert_stack(&mut store_builder, "moe.up", format, experts, [n, k], 211);
        let store = store_builder.build();

        let graph = build_moe_swiglu_graph(format, experts, m, n, k);
        let opts = CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Exact);
        let program = compile(&graph, &target, &opts).unwrap();
        assert!(
            program.graph().eqns().iter().any(|e| matches!(
                e.op,
                OpKind::SiblingContraction {
                    kind: SiblingKind::PackedIndexed { .. },
                    output: SiblingOutput::Combined { siblings: 2, .. },
                    ..
                }
            )),
            "{name}: expected fused PackedIndexed Combined SiblingContraction on Vulkan"
        );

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
                let ids: Vec<i32> = (0..m)
                    .map(|i| ((i * 3 + 1 + step) % experts) as i32)
                    .collect();
                vec![
                    StepFixture {
                        key: kx.clone(),
                        tensor: HostTensor::f32(
                            vec![m, k],
                            f32_values(m * k, 307 + step as u64, 0.25),
                        ),
                    },
                    StepFixture {
                        key: ki.clone(),
                        tensor: HostTensor::i32(vec![m], ids),
                    },
                ]
            })
            .collect();
        let fixture = Fixture {
            name,
            graph,
            store,
            steps,
        };
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        run_parity(&mut engine, target, &fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// Standalone Vulkan `E2m1Row32` `packed_indexed_gemv` microbenchmark at `gpt-oss-20b` shapes
/// (`experts = 32, M = 4, N = 5760, K = 2880` and `N = 2880, K = 2880`), comparing pinned `run = 8`
/// (old 32-bit cap) against `run = 32` (new 128-bit `read_run` path) and the planner's default
/// geometry. Run under `flock /tmp/poot-gpu.lock` with `-- --ignored --nocapture`.
#[test]
#[ignore = "GPU timing microbenchmark: run explicitly under flock /tmp/poot-gpu.lock"]
fn vulkan_bench_gpt_oss_20b_e2m1_indexed_gemv() {
    let Some(device) = open_or_skip(
        DeviceBackend::Vulkan,
        VulkanDevice::new_with_device_timing(),
    ) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::with_timing(
        device,
        TimingOptions::Detailed(DetailedTiming::every_step(16, 64, 4)),
    )
    .expect("timed Vulkan engine");

    let experts = 32usize;
    let m = 4usize;
    let ids = vec![0i32, 7, 15, 29];

    for (label, n, k) in [
        ("gpt-oss-20b gate_up [32,5760,2880]", 5760usize, 2880usize),
        ("gpt-oss-20b down    [32,2880,2880]", 2880usize, 2880usize),
    ] {
        let desc = PackedWeight::try_new(WeightFormat::E2m1Row32, [n, k]).unwrap();
        let active_weight_bytes: usize = desc
            .sources()
            .into_iter()
            .map(|r| desc.source_bytes(r))
            .sum::<usize>()
            * m;
        let active_act_bytes = m * k * size_of::<f32>();
        let active_out_bytes = m * n * size_of::<f32>();
        let total_bytes = (active_weight_bytes + active_act_bytes + active_out_bytes) as f64;

        let mut store_builder = WeightStore::builder();
        insert_stack(
            &mut store_builder,
            "moe.down",
            WeightFormat::E2m1Row32,
            experts,
            [n, k],
            777,
        );
        let store = store_builder.build();
        let graph = build_single_indexed_graph(WeightFormat::E2m1Row32, experts, m, n, k);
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

        let x_tensor = HostTensor::f32(vec![m, k], f32_values(m * k, 888, 0.25));
        let ids_tensor = HostTensor::i32(vec![m], ids.clone());
        let mut weights = ConstWeights::new(&store);
        let bound_graph = weights.graph(&graph);
        let weight_map = Arc::new(weights.map());
        let exe = engine
            .load_weights(Arc::new(store), weight_map, None)
            .unwrap();

        let mut step_inputs = StepInputs::new();
        step_inputs.push(kx, x_tensor.shape(), x_tensor.view());
        step_inputs.push(ki, ids_tensor.shape(), ids_tensor.view());

        let configs: [(&str, Option<PackedGemvPin>); 3] = [
            (
                "old_pin_run8",
                Some(PackedGemvPin {
                    cols: 2,
                    rows: 1,
                    run: 8,
                    depth: 1,
                }),
            ),
            (
                "new_pin_run32",
                Some(PackedGemvPin {
                    cols: 2,
                    rows: 1,
                    run: 32,
                    depth: 1,
                }),
            ),
            ("planner_default", None),
        ];

        for (tag, pin) in configs {
            let mut opts = CompileOptions::new(CompileLimits::STANDARD)
                .with_matmul_precision(MatmulPrecision::Exact);
            opts.packed_gemv_pin = pin;
            let staged = compile_single(&bound_graph, target, &opts).unwrap();
            let entry = engine.add_entry(exe, &staged).unwrap();

            for _ in 0..8 {
                let mut out = engine.step(exe, entry, &step_inputs, &mut NoSync).unwrap();
                let _ = out.to_host().unwrap();
            }
            let iters = 30usize;
            let mut dev_times: Vec<Duration> = Vec::with_capacity(iters);
            let wall_start = Instant::now();
            for _ in 0..iters {
                let mut out = engine.step(exe, entry, &step_inputs, &mut NoSync).unwrap();
                let _ = out.to_host().unwrap();
                if let DeviceTime::Measured(measured) = out.device_time()
                    && let Some(dt) = measured.sum_of_dispatch_durations.or(measured.device_span)
                {
                    dev_times.push(dt);
                }
            }
            let wall_us = wall_start.elapsed().as_secs_f64() * 1e6 / iters as f64;
            dev_times.sort();
            let dev_us = dev_times[dev_times.len() / 2].as_secs_f64() * 1e6;
            let gbps = (total_bytes / 1e9) / (dev_us * 1e-6);
            eprintln!(
                "{label} | {tag:<16} | dev {dev_us:7.1} us (wall {wall_us:7.1} us) | {gbps:6.1} GB/s (active {:.2} MB)",
                total_bytes / 1e6
            );
        }
        engine.unload(exe).unwrap();
    }
}
