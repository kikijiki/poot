//! POOT-1762: live `gfx1151` ROCm parity and prefill microbenchmark for 256-lane `Q8_1` `IntMma`
//! packed contractions (`Q4_K`, `Q2_K`, `Q6_K`, `Q8_0`) vs `Narrow` (`F16` `FragmentTiled`).

use std::sync::Arc;
use std::time::Duration;

use poot_eval::test_support::StepFixture;
use poot_executor::{Device, DeviceTime, Engine, Executor, NoSync, StepInputs};
use poot_executor_parity::{Fixture, Policy, fixture_weights, staged_under};
use poot_graph_ir::test_support::packed_graphs::packed_linear;
use poot_graph_ir::{Builder, MatmulPrecision, OpKind, Slot, TensorType};
use poot_graph_plan::{KernelChoice, Target};
use poot_kernelgen::{ContractionSpec, KernelRequest};
use poot_quant::WeightFormat;
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::weights::{WeightEntry, WeightStore};
use poot_rocm_device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_tensor::HostTensor;

fn make_activation(m: usize, k: usize, seed: u64) -> HostTensor {
    let mut s = seed | 1;
    let data: Vec<f32> = (0..m * k)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 3.0
        })
        .collect();
    HostTensor::f32(vec![m, k], data)
}

fn packed_linear_fixture(
    name: &'static str,
    format: WeightFormat,
    m: usize,
    n: usize,
    k: usize,
    seed: u64,
) -> Fixture {
    let payload = Arc::new(prescribed_scale_payload(format, [n, k], seed));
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
    Fixture {
        name,
        graph,
        store,
        steps: vec![vec![StepFixture {
            key,
            tensor: make_activation(m, k, seed ^ 0x9e37_79b9_7f4a_7c15),
        }]],
    }
}

fn median_us(samples: &[Duration]) -> f64 {
    let mut sorted: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e6).collect();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

fn min_us(samples: &[Duration]) -> f64 {
    samples
        .iter()
        .map(|d| d.as_secs_f64() * 1e6)
        .fold(f64::INFINITY, f64::min)
}

/// Live `gfx1151` ROCm parity for `Q8_1` (`IntMma` `Rdna3`) across `Q4_K`, `Q2_K`, `Q6_K`, and
/// `Q8_0` at `M = 64, N = 128, K = 256` against `poot-eval`.
#[test]
fn q8_1_int_mma_matches_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let policy = Policy::declared(MatmulPrecision::QuantizedActivation);

    let fixtures = [
        packed_linear_fixture(
            "q8_1_q4k_m64_n128_rocm",
            WeightFormat::Q4_K,
            64,
            128,
            256,
            0x41,
        ),
        packed_linear_fixture(
            "q8_1_q2k_m64_n128_rocm",
            WeightFormat::Q2_K,
            64,
            128,
            256,
            0x42,
        ),
        packed_linear_fixture(
            "q8_1_q6k_m64_n128_rocm",
            WeightFormat::Q6_K,
            64,
            128,
            256,
            0x43,
        ),
        packed_linear_fixture(
            "q8_1_q80_m64_n128_rocm",
            WeightFormat::Q8_0,
            64,
            128,
            256,
            0x44,
        ),
        // Saturates gfx1151 CUs so the planner selects the 256-lane 64x128 8-warp IntMma kernel.
        packed_linear_fixture(
            "q8_1_q4k_m512_n1024_rocm",
            WeightFormat::Q4_K,
            512,
            1024,
            256,
            0x45,
        ),
    ];

    for (idx, fixture) in fixtures.iter().enumerate() {
        let staged = staged_under(&engine, fixture, target, policy);
        let has_q8 = staged.stages().any(|(_, _, program)| {
            program
                .planned()
                .any(|(eqn, _)| matches!(eqn.op, OpKind::QuantizeActivationQ8_1))
        });
        assert!(has_q8, "{}: expected QuantizeActivationQ8_1", fixture.name);
        if idx == fixtures.len() - 1 {
            let sched = staged
                .stages()
                .flat_map(|(_, _, p)| p.planned())
                .flat_map(|(_, plan)| plan.dispatches())
                .find_map(|d| match d.choice() {
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::PackedQ8_1(spec),
                    )) => Some(spec.schedule),
                    _ => None,
                })
                .expect("expected PackedQ8_1");
            assert_eq!(
                sched.workgroup_lanes(),
                256,
                "{}: expected 256-lane IntMma, got {sched:?}",
                fixture.name
            );
        }
    }

    poot_executor_parity::precision::run_parity_declared(&mut engine, target, &fixtures, policy)
        .unwrap_or_else(|e| panic!("{e}"));
}

struct TimedSamples {
    total: Vec<Duration>,
    contraction: Vec<Duration>,
    quantize: Vec<Duration>,
}

fn measure_policy(
    exec: &mut dyn Executor,
    target: Target,
    fixture: &Fixture,
    policy: Policy,
    repeats: usize,
) -> TimedSamples {
    let staged = staged_under(exec, fixture, target, policy);
    let exe = exec
        .load_weights(
            Arc::new(fixture.store.clone()),
            fixture_weights(fixture),
            None,
        )
        .expect("load_weights");
    let entry = exec.add_entry(exe, &staged).expect("add_entry");
    let step = &fixture.steps[0];
    let key = step[0].key.clone();
    let tensor = &step[0].tensor;

    let mut total = Vec::with_capacity(repeats);
    let mut contraction = Vec::with_capacity(repeats);
    let mut quantize = Vec::with_capacity(repeats);

    for iter in 0..=repeats {
        let mut inputs = StepInputs::new();
        inputs.push(key.clone(), tensor.shape(), tensor.view());
        let out = exec
            .step(exe, entry, &inputs, &mut NoSync)
            .expect("executor step");
        if iter > 0 {
            let DeviceTime::Measured(measured) = out.device_time() else {
                panic!("RocmDevice::new_with_device_timing must report Measured");
            };
            let sum = measured
                .sum_of_dispatch_durations
                .expect("sum_of_dispatch_durations");
            total.push(sum);
            if measured.dispatches.len() >= 2 {
                quantize.push(measured.dispatches[0].duration);
                contraction.push(measured.dispatches[1].duration);
            } else if let Some(d0) = measured.dispatches.first() {
                contraction.push(d0.duration);
            }
        }
        drop(out);
    }
    exec.unload(exe).expect("unload");
    TimedSamples {
        total,
        contraction,
        quantize,
    }
}

/// Measure `Q4_K` `Q8_1` (256-lane `64x128` `IntMma`) vs `Narrow` (`F16` `FragmentTiled`) at
/// `M = 512, N = 4096, K = 2560` (`Qwen3-4B` FFN/QKV scale) on local `gfx1151` ROCm.
#[test]
fn q8_1_q4_k_prefill_vs_narrow_device_time_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new_with_device_timing())
    else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);

    let (m, n, k) = (512usize, 4096usize, 2560usize);
    let fixture = packed_linear_fixture(
        "q8_1_q4k_m512_n4096_k2560_rocm",
        WeightFormat::Q4_K,
        m,
        n,
        k,
        0x1762,
    );

    let q8_policy = Policy::declared(MatmulPrecision::QuantizedActivation);
    let narrow_policy = Policy::declared(MatmulPrecision::Narrow);

    let staged_q8 = staged_under(&engine, &fixture, target, q8_policy);
    let chosen_sched = staged_q8
        .stages()
        .flat_map(|(_, _, p)| p.planned())
        .flat_map(|(_, plan)| plan.dispatches())
        .find_map(|d| match d.choice() {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::PackedQ8_1(
                spec,
            ))) => Some(spec.schedule),
            _ => None,
        })
        .expect("expected PackedQ8_1 contraction kernel");
    assert_eq!(
        chosen_sched.workgroup_lanes(),
        256,
        "expected 256-lane 8-warp IntMma on gfx1151, got {chosen_sched:?}"
    );

    let rounds = 4usize;
    let repeats = 6usize;
    let mut q8_total = Vec::new();
    let mut q8_contraction = Vec::new();
    let mut q8_quantize = Vec::new();
    let mut narrow_total = Vec::new();

    for round in 0..rounds {
        if round % 2 == 0 {
            let s_q8 = measure_policy(&mut engine, target, &fixture, q8_policy, repeats);
            q8_total.extend(s_q8.total);
            q8_contraction.extend(s_q8.contraction);
            q8_quantize.extend(s_q8.quantize);
            let s_n = measure_policy(&mut engine, target, &fixture, narrow_policy, repeats);
            narrow_total.extend(s_n.total);
        } else {
            let s_n = measure_policy(&mut engine, target, &fixture, narrow_policy, repeats);
            narrow_total.extend(s_n.total);
            let s_q8 = measure_policy(&mut engine, target, &fixture, q8_policy, repeats);
            q8_total.extend(s_q8.total);
            q8_contraction.extend(s_q8.contraction);
            q8_quantize.extend(s_q8.quantize);
        }
    }

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = |us: f64| flops / (us * 1e6);

    let q8_tot_med = median_us(&q8_total);
    let q8_tot_min = min_us(&q8_total);
    let q8_con_med = median_us(&q8_contraction);
    let q8_con_min = min_us(&q8_contraction);
    let q8_qnt_med = median_us(&q8_quantize);
    let nar_med = median_us(&narrow_total);
    let nar_min = min_us(&narrow_total);

    eprintln!(
        "gfx1151 Q4_K M={m} N={n} K={k} schedule={}: \
         Q8_1_total={q8_tot_med:.1}us (min {q8_tot_min:.1}us, {:.2} TFLOPS) | \
         Q8_1_contraction={q8_con_med:.1}us (min {q8_con_min:.1}us, {:.2} TFLOPS) | \
         Q8_1_quantize={q8_qnt_med:.1}us | \
         Narrow_F16={nar_med:.1}us (min {nar_min:.1}us, {:.2} TFLOPS) | \
         speedup_total={:.2}x speedup_contraction={:.2}x",
        chosen_sched.label(),
        tflops(q8_tot_med),
        tflops(q8_con_med),
        tflops(nar_med),
        nar_med / q8_tot_med,
        nar_med / q8_con_med,
    );

    assert!(q8_tot_med > 0.0 && nar_med > 0.0);
}
