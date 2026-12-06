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
use poot_ptx_runtime::QUEUED_COMMAND_BOUND;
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

/// Elements of the one dispatch of a deep-queue row's recording: large enough that the GPU takes far longer to
/// run it than the host takes to launch its graph.
const DEEP_QUEUE_ELEMS: usize = 1 << 24;
/// Dispatches of the many-command row's recording, each followed by a copy of its output into its first input.
const CHAINED_DISPATCHES: usize = 8;
/// Elements of each of them: the recording's run is about that of [`DEEP_QUEUE_ELEMS`].
const CHAINED_ELEMS: usize = 1 << 21;
/// Dispatches of the long recordings, all past the queue bound: two under the depth of about 1022 commands at
/// which the driver was measured to hold a launch, about the size of real decode recordings, and one twice that
/// depth.
const LONG_RECORDINGS: [usize; 3] = [600, 1000, 2048];
/// Elements of each of their dispatches: a recording's run then takes far longer than the host takes to launch
/// its graph, however many nodes it holds.
const LONG_ELEMS: usize = 1 << 22;

/// `add` of two zeroed buffers of `elems` elements, dispatched `dispatches` times into one recording on
/// `device`; with `commits`, each dispatch's output is then copied into its first input, as a state commit is.
fn record_adds(
    device: &mut PtxDevice,
    elems: usize,
    dispatches: usize,
    commits: bool,
) -> <PtxDevice as Device>::Recording {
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
    let mut buffer = |role| device.allocate(role, BufferStorage::f32(), elems).unwrap();
    let (a, b, out) = (
        buffer(BufferRole::Input),
        buffer(BufferRole::Input),
        buffer(BufferRole::Output),
    );
    let whole = |buffer| Arg::<PtxDevice> {
        buffer,
        offset: 0,
        elems,
    };
    device.begin().unwrap();
    for _ in 0..dispatches {
        device
            .dispatch(DeviceDispatch {
                kernel: &kernel,
                inputs: &[whole(&a), whole(&b)],
                output: whole(&out),
                launch: LaunchKind::Grid {
                    threads: [elems as u32, 1, 1],
                    workgroup: [64, 1, 1],
                },
                work: elems as u64,
            })
            .unwrap();
        if commits {
            device.copy(&out, 0, &a).unwrap();
        }
    }
    device.finish().unwrap()
}

/// One recording on a PTX device, timed on the host's clock.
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

    fn blocked_time(&self) -> Option<Duration> {
        self.device.blocked_time()
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}

/// POOT-1254, POOT-1707: the CUDA driver holds a launch once about 1022 commands are queued on a stream, and
/// says nothing about it. [`PtxDevice`] states that a replay blocked nothing ([`Device::blocked_time`]) while no
/// more than [`QUEUED_COMMAND_BOUND`] commands are queued since the last synchronize, and states nothing past
/// that. This holds both to a queue of 4096 replays of `recording`, `commands` commands each, with no synchronize
/// between them: [`poot_executor_parity::launch_queue`] has the measurement and the rule, which its own tests
/// run with no GPU. The device states a total for exactly the replays the bound holds. The figures are printed
/// before they are judged, so a failing run reports them too.
fn assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
    device: PtxDevice,
    recording: <PtxDevice as Device>::Recording,
    commands: u64,
) {
    let mut launch = RecordedLaunch {
        device,
        recording,
        origin: Instant::now(),
    };
    let timing = measure_deep_launch_queue(&mut launch).unwrap();
    eprintln!(
        "ptx deep queue: {commands} commands a replay, bound {QUEUED_COMMAND_BOUND}: {timing}"
    );
    // The refusal's own text states what broke and what could explain it: the row adds no reading of it.
    if let Err(refusal) = timing.check() {
        panic!("{refusal}");
    }
    // The queue starts empty.
    let held = usize::try_from(QUEUED_COMMAND_BOUND / commands).unwrap();
    assert_eq!(
        timing.stated_calls(),
        held,
        "the replays the device states a total for"
    );
    assert_eq!(
        launch.device.blocked_time(),
        Some(Duration::ZERO),
        "after the synchronize"
    );
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] with no device timing: one dispatch is one
/// command.
///
/// Mutation: in `CommandStream::blocked_time`, compare with `u64::MAX`; the device states a total for every
/// replay, as it did before the bound, and the row fails with "either replays waited for the device or the
/// host stalled".
#[test]
fn ptx_replays_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let recording = record_adds(&mut device, DEEP_QUEUE_ELEMS, 1, false);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(device, recording, 1);
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] with device timing: the captured graph
/// holds a mark before and after the dispatch, and each replay records an event on either side, five commands in
/// all. Mutation: as the untimed row's.
#[test]
fn timed_ptx_replays_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing())
    else {
        return;
    };
    let recording = record_adds(&mut device, DEEP_QUEUE_ELEMS, 1, false);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(device, recording, 5);
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] for a recording of many commands, copies
/// among them: each dispatch and each commit is one. Mutations: as the untimed row's; or have `graph_commands`
/// return 1, and the device states a total for 512 replays of sixteen commands each, past the driver's depth, so
/// the row fails with "either replays waited for the device or the host stalled".
#[test]
fn ptx_replays_of_many_commands_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let recording = record_adds(&mut device, CHAINED_ELEMS, CHAINED_DISPATCHES, true);
    let commands = 2 * CHAINED_DISPATCHES as u64;
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(device, recording, commands);
}

/// POOT-1707: a replay of more commands than [`QUEUED_COMMAND_BOUND`] leaves the stream past it, so [`PtxDevice`]
/// states nothing for the call, until the next synchronize. The row also prints, for each of [`LONG_RECORDINGS`],
/// what its launch into an idle stream cost beside the time the stream took to run it, which is not measured
/// yet: a call that is a small share of that run was not held by the driver, one that is a large share was.
/// Mutation: in `CommandStream::blocked_time`, compare with `u64::MAX`; the device states a total for the
/// call.
#[test]
fn a_ptx_recording_longer_than_the_queue_bound_leaves_its_replay_unseparated() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    for dispatches in LONG_RECORDINGS {
        assert!(dispatches as u64 > QUEUED_COMMAND_BOUND, "{dispatches}");
        let recording = record_adds(&mut device, LONG_ELEMS, dispatches, false);
        // The zeroing of its buffers is done before the first launch.
        device.synchronize().unwrap();
        for round in ["first", "second"] {
            let case = format!("{dispatches} commands, {round}");
            device.begin_step().unwrap();
            assert_eq!(
                device.blocked_time(),
                Some(Duration::ZERO),
                "{case}: an idle stream"
            );
            let started = Instant::now();
            device.replay(&recording).unwrap();
            let call = started.elapsed();
            assert_eq!(device.blocked_time(), None, "{case}: after the replay");
            device.synchronize().unwrap();
            let total = started.elapsed();
            assert_eq!(
                device.blocked_time(),
                Some(Duration::ZERO),
                "{case}: after the synchronize"
            );
            eprintln!(
                "ptx long recording ({case}): a launch into an idle stream returned in {call:?}, the stream ran \
                 it in {total:?}"
            );
        }
    }
}
