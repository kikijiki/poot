//! POOT-1072: device-side timing reachable from outside the crate. `PtxDevice::new_with_device_timing`
//! is the public constructor, and `StepOutputs::device_time` reports a nonzero CUDA-event span for a
//! known kernel (the delta-rule scan); the plain `PtxDevice::new` reports the typed `Unknown`.

use std::time::{Duration, Instant};

use poot_executor::{
    Arg, DetailedTiming, Device, DeviceDispatch, DeviceTime, Engine, LaunchKind, TimingOptions,
};
use poot_executor_parity::commit_labels::run_dispatch_labels_survive_the_stage_commit;
use poot_executor_parity::launch_queue::{ReplayQueue, measure_deep_launch_queue};
use poot_executor_parity::replay_cost::{run_replay_host_cost_is_reported, two_dispatches};
use poot_executor_parity::scan::device_time_of_step;
use poot_graph_ir::test_support::scan::ScanFixture;
use poot_ptx_device::PtxDevice;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::BufferStorage;

fn scan() -> ScanFixture {
    ScanFixture {
        len: 64,
        ..ScanFixture::delta_rule(2, 0, 128, 64)
    }
}

/// A timing-enabled device reads a nonzero event-pair span. Mutation: have `PtxDevice::device_time`
/// report `Duration::ZERO` for the span; the nonzero assertion goes red.
#[test]
fn timed_ptx_device_reads_a_nonzero_device_time_for_a_known_kernel() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let DeviceTime::Measured(measured) = device_time_of_step(&mut engine, target, &scan()) else {
        panic!("a timing-enabled ptx device must report Measured");
    };
    let span = measured.device_span.expect("span");
    assert!(span > Duration::ZERO, "device span is zero");
}

/// A device built without timing reports `Unknown`, never a fabricated host wall time. Mutation: have
/// `PtxDevice::device_time` return `Measured` from a host clock when no span is pending; red.
#[test]
fn plain_ptx_device_reports_unknown_device_time() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    assert_eq!(
        device_time_of_step(&mut engine, target, &scan()),
        DeviceTime::Unknown
    );
}

/// A timed device reports each dispatch's own duration, contiguous in submission order, and they add up to the
/// step's device span: the marks the capture recorded partition the replay. Mutation: have
/// `PtxContext::mark_capture` record nothing; the dispatch list is empty and the row goes red.
#[test]
fn timed_ptx_device_reads_each_dispatch_of_a_captured_step() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let DeviceTime::Measured(measured) = device_time_of_step(&mut engine, target, &scan()) else {
        panic!("a timing-enabled ptx device must report Measured");
    };
    assert!(
        !measured.dispatches.is_empty(),
        "a timed capture reports its dispatches, not only the span"
    );
    for (position, dispatch) in measured.dispatches.iter().enumerate() {
        assert_eq!(dispatch.index, position, "dispatches keep submission order");
        assert!(
            dispatch.duration > Duration::ZERO,
            "dispatch {position} has no duration"
        );
    }
    let sum: Duration = measured.dispatches.iter().map(|d| d.duration).sum();
    assert_eq!(measured.sum_of_dispatch_durations, Some(sum));
    assert!(
        sum <= measured.device_span.expect("span"),
        "the dispatch windows lie inside the step's span"
    );
}

/// POOT-1571: a step whose recording holds a state commit between two stages' dispatches times each dispatch under
/// its own plan label: the device gives no copy a dispatch index, so no row of the step reads `unknown`.
/// Mutation: in `PtxContext::copy_buffer` call `self.mark_capture()` after the memcpy; the commit takes a mark, so a row reads `unknown`.
#[test]
fn ptx_dispatch_times_keep_their_plan_labels_across_a_stage_commit() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::with_timing(
        device,
        TimingOptions::Detailed(DetailedTiming::every_step(16, 64, 4)),
    )
    .expect("a timed ptx device measures");
    run_dispatch_labels_survive_the_stage_commit(&mut engine, target).unwrap();
}

/// POOT-1254: the profile of a real PTX device states the host cost of every replay call. Mutation: remove
/// `PtxDevice::blocked_time` (the trait's `None`); every replay is unseparated and the profile states no cost.
#[test]
fn ptx_replays_report_their_host_cost() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    let replay =
        run_replay_host_cost_is_reported(&mut engine, target, &two_dispatches().unwrap()).unwrap();
    eprintln!("ptx replay cost: {replay:?}");
}

/// Elements of the one launch a deep-queue row replays: large enough that the GPU takes far longer to run it
/// than the host takes to launch its graph.
const DEEP_QUEUE_ELEMS: usize = 1 << 24;

/// One recorded launch on a PTX device, timed on the host's clock.
struct RecordedLaunch {
    device: PtxDevice,
    recording: <PtxDevice as Device>::Recording,
    origin: Instant,
}

impl ReplayQueue for RecordedLaunch {
    type Error = <PtxDevice as Device>::Error;

    fn begin_step(&mut self) -> Result<(), Self::Error> {
        self.device.begin_step()
    }

    fn replay(&mut self) -> Result<(), Self::Error> {
        self.device.replay(&self.recording)
    }

    fn synchronize(&mut self) -> Result<(), Self::Error> {
        self.device.synchronize()
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// POOT-1254: [`PtxDevice::blocked_time`] says a PTX replay waits on nothing, so the engine publishes each
/// replay call's whole wall as host cost. `cuGraphLaunch` may block when the driver's launch queue is full,
/// which would be a wait the device does not report. This records one heavy launch and holds the claim to a
/// queue of 4096 replays of it with no synchronize between them:
/// [`poot_executor_parity::launch_queue`] has the measurement and the rule, which its own tests run with no
/// GPU. The figures are printed before they are judged, so a failing run reports them too.
fn assert_a_deep_launch_queue_never_blocks(mut device: PtxDevice) {
    let body = poot_kernel_ir::fixtures::add_kernel();
    let artifact = poot_codegen::KernelCache::open(poot_codegen::CodegenTarget::Nvptx)
        .load_or_compile(
            &body,
            poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
        )
        .expect("add must compile to PTX");
    let kernel = device
        .load_kernel(
            "add",
            poot_codegen::kernel_handle(&body, &artifact).unwrap(),
        )
        .unwrap();
    let mut buffer = |role| {
        device
            .allocate(role, BufferStorage::f32(), DEEP_QUEUE_ELEMS)
            .unwrap()
    };
    let (a, b, out) = (
        buffer(BufferRole::Input),
        buffer(BufferRole::Input),
        buffer(BufferRole::Output),
    );
    fn whole(buffer: &<PtxDevice as Device>::Buffer) -> Arg<'_, PtxDevice> {
        Arg {
            buffer,
            offset: 0,
            elems: DEEP_QUEUE_ELEMS,
        }
    }
    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[whole(&a), whole(&b)],
            output: whole(&out),
            launch: LaunchKind::Grid {
                threads: [DEEP_QUEUE_ELEMS as u32, 1, 1],
                workgroup: [64, 1, 1],
            },
            work: DEEP_QUEUE_ELEMS as u64,
        })
        .unwrap();
    let recording = device.finish().unwrap();
    let mut launch = RecordedLaunch {
        device,
        recording,
        origin: Instant::now(),
    };
    let timing = measure_deep_launch_queue(&mut launch).unwrap();
    eprintln!("ptx deep queue: {timing}");
    // The refusal's own text says whether it shows a wait or is inconclusive: the row adds no reading of it.
    if let Err(refusal) = timing.check() {
        panic!("{refusal}");
    }
}

/// [`assert_a_deep_launch_queue_never_blocks`] with no device timing. Mutation: count the replays in a field
/// of `PtxDevice`, and in `PtxDevice::replay`, once more than 64 have run, call `self.ctx.synchronize()?`
/// after the launch. The 18 replays before the deep queue are untouched, so the row fails with "they are paced
/// by the device". A synchronize in every replay is no mutation of this row's pacing rule: it slows the short
/// queue too and ends in "inconclusive".
#[test]
fn ptx_replays_do_not_wait_on_a_deep_launch_queue() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    assert_a_deep_launch_queue_never_blocks(device);
}

/// [`assert_a_deep_launch_queue_never_blocks`] with device timing, where every replay also records an event
/// pair. Mutation: as the untimed row's.
#[test]
fn timed_ptx_replays_do_not_wait_on_a_deep_launch_queue() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    assert_a_deep_launch_queue_never_blocks(device);
}
