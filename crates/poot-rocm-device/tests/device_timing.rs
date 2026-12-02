//! POOT-1079: ROCm device-side timing reachable from outside the crate. `RocmDevice::new_with_device_timing`
//! is the public constructor, and `StepOutputs::device_time` reports a nonzero HSA dispatch time for a
//! known kernel (the delta-rule scan); the plain `RocmDevice::new` reports the typed `Unknown`, and
//! timing leaves the step's result unchanged.

use poot_executor::{
    DetailedTiming, Device, DeviceTime, Engine, Executor, NoSync, StepInputs, TimingOptions,
};
use poot_executor_parity::commit_labels::run_dispatch_labels_survive_the_stage_commit;
use poot_executor_parity::replay_cost::{run_replay_host_cost_is_reported, two_dispatches};
use poot_executor_parity::scan::{device_time_of_step, timed_step};
use poot_graph_ir::test_support::scan::ScanFixture;
use poot_rocm_device::device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

fn scan() -> ScanFixture {
    ScanFixture {
        len: 64,
        ..ScanFixture::delta_rule(2, 0, 128, 64)
    }
}

/// A timing-enabled device reads a nonzero sum and span, and lists the dispatches. Mutation: have
/// `RocmDevice::device_time` report `Duration::ZERO` for both measures (or have `read_dispatch_span`
/// return a zero span); the nonzero assertions go red.
#[test]
fn timed_rocm_device_reads_a_nonzero_device_time_for_a_known_kernel() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new_with_device_timing())
    else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let DeviceTime::Measured(measured) = device_time_of_step(&mut engine, target, &scan()) else {
        panic!("a timing-enabled rocm device must report Measured");
    };
    let sum = measured.sum_of_dispatch_durations.expect("sum");
    let span = measured.device_span.expect("span");
    assert!(!sum.is_zero(), "sum of dispatch durations is zero");
    assert!(!span.is_zero(), "device span is zero");
    assert!(
        span >= measured
            .dispatches
            .iter()
            .map(|d| d.duration)
            .max()
            .unwrap(),
        "the span covers its longest dispatch"
    );
    assert!(
        !measured.dispatches.is_empty(),
        "a timed step lists its dispatches"
    );
}

/// A device built without timing reports `Unknown`, never a fabricated zero or host wall time.
/// Mutation: have `RocmDevice::device_time` answer `Measured(Default::default())` when no span was
/// recorded; this row then sees `Measured` and goes red.
#[test]
fn plain_rocm_device_reports_unknown_device_time() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    assert_eq!(
        device_time_of_step(&mut engine, target, &scan()),
        DeviceTime::Unknown
    );
}

/// Profiling must not change results: the timed and untimed devices produce the identical packed
/// result for the same scan. Mutation: have `RocmDevice::replay` drop its first dispatch when the
/// context is timed; the timed result reads all zeros and differs from the untimed one.
#[test]
fn timing_does_not_change_the_rocm_scan_result() {
    let Some(timed) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new_with_device_timing())
    else {
        return;
    };
    let Some(plain) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let (timed_target, plain_target) = (timed.target(), plain.target());
    let (time, with_timing) = timed_step(&mut Engine::new(timed), timed_target, &scan());
    let (_, without) = timed_step(&mut Engine::new(plain), plain_target, &scan());
    assert!(matches!(time, DeviceTime::Measured(_)));
    assert_eq!(with_timing, without);
}

/// POOT-1571: a step whose recording holds a state commit between two stages' dispatches times each dispatch under
/// its own plan label: the device gives no copy a dispatch index, so no row of the step reads `unknown`.
/// Mutation: in `RocmDevice::copy` set `is_copy: false`; the commit copies take dispatch indices and the trailing rows read `unknown`.
#[test]
fn rocm_dispatch_times_keep_their_plan_labels_across_a_stage_commit() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new_with_device_timing())
    else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::with_timing(
        device,
        TimingOptions::Detailed(DetailedTiming::every_step(16, 64, 4)),
    )
    .expect("a timed rocm device measures");
    run_dispatch_labels_survive_the_stage_commit(&mut engine, target).unwrap();
}

/// POOT-1254: the profile of a real ROCm device states the host cost of every replay call, and the replays'
/// waits are taken out of it. A replay here always waits: each step uploads the activation by a DMA copy that
/// is still listed in flight when the replay publishes, and the replay drains it first (counted even when the
/// copy has already landed). Mutations: remove `RocmDevice::blocked_time` (the trait's `None`), and every
/// replay is unseparated and the profile states no cost; drop the `record_blocked` in
/// `RocmContext::await_signal`, and the blocked time below is zero.
#[test]
fn rocm_replays_report_their_host_cost() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let replay =
        run_replay_host_cost_is_reported(&mut engine, target, &two_dispatches().unwrap()).unwrap();
    assert!(
        !replay.blocked.is_zero(),
        "a ROCm replay waits for the step's upload: {replay:?}"
    );
    eprintln!("rocm replay cost: {replay:?}");
}

/// POOT-1254: a ROCm dispatch is checked and encoded once, while its step records; the replays after it check
/// nothing. The count is the runtime's own, of the one function that checks a dispatch. Mutation: check each
/// packet again where `RocmContext::enqueue_block` publishes it (call `prepare_dispatch` for every held
/// packet); the count grows with every replay.
#[test]
fn rocm_replays_check_no_dispatch() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let fixture = two_dispatches().unwrap();
    let program = poot_executor_parity::staged_on(&engine, &fixture, target);
    let dispatches: u64 = program
        .stages()
        .flat_map(|(_, _, stage)| stage.plans())
        .map(|plan| plan.dispatches().len() as u64)
        .sum();
    assert!(dispatches > 1, "the fixture has dispatches to check");
    let exe = engine
        .load_weights(
            std::sync::Arc::new(fixture.store.clone()),
            poot_executor_parity::fixture_weights(&fixture),
            None,
        )
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let checks = |engine: &Engine<RocmDevice>| engine.device().context().dispatch_checks();
    let loaded = checks(&engine);
    let step = &fixture.steps[0][0];
    let mut inputs = StepInputs::new();
    inputs.push(step.key.clone(), step.tensor.shape(), step.tensor.view());

    engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
    assert_eq!(
        checks(&engine) - loaded,
        dispatches,
        "recording checks each dispatch once"
    );
    for _ in 0..3 {
        engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
    }

    assert_eq!(
        checks(&engine) - loaded,
        dispatches,
        "a replay checks no dispatch"
    );
}
