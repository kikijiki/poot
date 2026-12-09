//! POOT-1072: device-side timing reachable from outside the crate. `PtxDevice::new_with_device_timing`
//! is the public constructor, and `StepOutputs::device_time` reports a nonzero CUDA-event span for a
//! known kernel (the delta-rule scan); the plain `PtxDevice::new` reports the typed `Unknown`.

use std::time::{Duration, Instant};

use poot_executor::{
    Arg, DetailedTiming, Device, DeviceDispatch, DeviceTime, Engine, LaunchKind, TimingOptions,
};
use poot_executor_parity::commit_labels::run_dispatch_labels_survive_the_stage_commit;
use poot_executor_parity::launch_queue::{ReplayQueue, measure_deep_launch_queue};
use poot_executor_parity::replay_cost::{
    decode_sized, run_replay_host_cost_is_reported, two_dispatches,
};
use poot_executor_parity::scan::device_time_of_step;
use poot_graph_ir::test_support::scan::ScanFixture;
use poot_ptx_device::PtxDevice;
use poot_ptx_runtime::QUEUED_PLACE_BOUND;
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

/// Layers of the untimed decode-sized rows: a dense model's decode step is 28 to 36 layers of about 18 launches
/// each, and without device timing a recording of either size is one place, so both state their host cost.
const DECODE_LAYERS: [usize; 2] = [28, 36];
/// Layers of the timed decode-sized rows: a mark after each launch adds a place of its own, so the timed fixture
/// takes [`TIMED_LAUNCHES_PER_LAYER`] launches a layer. The first step after the load then queues 966 places, the
/// bound's 1021 holding the input write and the load's unwaited ring slots besides; at 18 launches a layer the
/// same step measured 1022, one past the bound, and the device correctly stated nothing for it. 36 layers at any
/// launch count queue past the depth at which the driver holds a launch, so no honest figure exists for them and
/// the row does not run them.
const TIMED_DECODE_LAYERS: [usize; 1] = [28];
/// Launches in one layer of the untimed decode-sized rows: a dense model's decode step, about 18 a layer.
const LAUNCHES_PER_LAYER: usize = 18;
/// Launches in one layer of the timed decode-sized rows: one fewer keeps the first step after the load inside the
/// bound once every launch carries a mark (see [`TIMED_DECODE_LAYERS`]).
const TIMED_LAUNCHES_PER_LAYER: usize = 17;

/// The engine steps a decode-sized program (every launch with a weight of its own, loaded through the upload
/// ring) on `device` and the profile states the host cost of each replay, the first step after the load among
/// them. [`run_replay_host_cost_is_reported`] fails on any replay the device leaves unseparated.
fn assert_decode_sized_steps_state_their_host_cost(
    device: PtxDevice,
    layers: &[usize],
    launches_per_layer: usize,
) {
    let target = device.target();
    let mut engine = Engine::new(device);
    for &layers in layers {
        let fixture = decode_sized(layers, launches_per_layer).unwrap();
        let replay = run_replay_host_cost_is_reported(&mut engine, target, &fixture)
            .unwrap_or_else(|refusal| panic!("{layers} layers: {refusal}"));
        assert_eq!(
            replay.unseparated, 0,
            "{layers} layers: every replay states its host cost"
        );
        eprintln!("ptx decode-sized replay cost ({layers} layers): {replay:?}");
    }
}

/// POOT-1728: the profile of a decode-sized step states its host cost: the replay of a recording of 28 and of 36
/// layers of 18 launches, with their weights loaded just before, is unseparated for no call; a graph of only
/// kernels is one place however many it holds. Mutations: in `UploadRing::next_slot_with`, do not call
/// `finished_through` after the slot wait, and the load's places stay counted, so the first step after it is past
/// the bound and the row fails with `unseparated` above zero; or run the row against the counting of every graph
/// node with the old bound (the code of POOT-1707), where it failed with `unseparated: 1`.
#[test]
fn ptx_decode_sized_replays_report_their_host_cost() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    assert_decode_sized_steps_state_their_host_cost(device, &DECODE_LAYERS, LAUNCHES_PER_LAYER);
}

/// [`ptx_decode_sized_replays_report_their_host_cost`] on a device with timing, whose recording holds an event
/// record after each launch and whose replay records an event on either side: 28 layers of 17 launches queue 966
/// places on the first step after the load, within the bound, and state their host cost. 36 layers are not run
/// here: they queue past the depth at which the driver holds a launch, so no honest figure exists for them (see
/// [`TIMED_DECODE_LAYERS`]). Mutations: as the untimed row's; with the old counting and bound it failed with
/// `unseparated: 4`.
#[test]
fn timed_ptx_decode_sized_replays_report_their_host_cost() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    assert_decode_sized_steps_state_their_host_cost(
        device,
        &TIMED_DECODE_LAYERS,
        TIMED_LAUNCHES_PER_LAYER,
    );
}

/// Elements of the one dispatch of a deep-queue row's recording: large enough that the GPU takes far longer to
/// run it than the host takes to launch its graph.
const DEEP_QUEUE_ELEMS: usize = 1 << 24;
/// Dispatches of the many-dispatch rows' recordings, each followed by a copy of its output into its first input.
const CHAINED_DISPATCHES: usize = 8;
/// Elements of each of them: the recording runs eight times the work of [`DEEP_QUEUE_ELEMS`]'s one dispatch, so one
/// launch alone stays far ahead of the host's submission - of the twenty queue places the timed row takes, and of the
/// single place the untimed row takes - on the GPU classes the lane rents. POOT-1742: at 1 << 21 the run alone
/// measured 289 us against a 44 us short-queue median on an RTX 4000 Ada, less than the ten times the deep queue's
/// guard needs, and the timed row refused before its own queue-bound assertion.
const CHAINED_ELEMS: usize = 1 << 24;
/// Dispatches of the long recordings: one the size of a decode step of a dense model, one just under the depth of
/// 1022 places at which the driver was measured to hold a launch, and one twice that depth.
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

/// The places one replay of a recording of `dispatches` dispatches takes in the launch queue
/// ([`QUEUED_PLACE_BOUND`]): without device timing the recording is kernels and commit copies, which take the one
/// place of the launch; with device timing the graph holds a mark at the start and after each dispatch, so every
/// node that is not a copy takes a place (the dispatches and the marks), a recording with commit copies takes one
/// place more for them, and the two event records around the replay take two. Measured: 5 places for one dispatch
/// without copies, 20 for the 8-dispatch recording with its copies (17 nodes that are not copies, one for the
/// copies, plus the pair), a held call on the 57th and 52nd launch of that graph with and without the pair.
fn replay_places(dispatches: usize, timed: bool, commits: bool) -> u64 {
    if timed {
        // dispatches + (dispatches + 1) marks, one place for the commit copies, the two records around the replay.
        2 * dispatches as u64 + 3 + commits as u64
    } else {
        1
    }
}

/// POOT-1254, POOT-1707, POOT-1728: the CUDA driver holds a launch once 1022 places of a stream's queue are taken,
/// and says nothing about it. [`PtxDevice`] states that a replay blocked nothing ([`Device::blocked_time`]) while
/// no more than [`QUEUED_PLACE_BOUND`] places are counted since the last synchronize, and states nothing past
/// that. This holds both to a queue of 4096 replays of `recording`, `places` places each, with no synchronize
/// between them: [`poot_executor_parity::launch_queue`] has the measurement and the rule, which its own tests
/// run with no GPU. The device states a total for exactly the replays the bound holds. The figures are printed
/// before they are judged, so a failing run reports them too.
fn assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
    device: PtxDevice,
    recording: <PtxDevice as Device>::Recording,
    places: u64,
) {
    let mut launch = RecordedLaunch {
        device,
        recording,
        origin: Instant::now(),
    };
    let timing = measure_deep_launch_queue(&mut launch).unwrap();
    eprintln!("ptx deep queue: {places} places a replay, bound {QUEUED_PLACE_BOUND}: {timing}");
    // The refusal's own text states what broke and what could explain it: the row adds no reading of it.
    if let Err(refusal) = timing.check() {
        panic!("{refusal}");
    }
    // The queue starts empty.
    let held = usize::try_from(QUEUED_PLACE_BOUND / places).unwrap();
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

/// Mutations every deep-queue row names, each reaching the row's assertion on a real GPU:
///
/// - In `CommandStream::blocked_time`, compare with `u64::MAX`: the device states a total for all 4096 replays, as
///   it did before the bound, and the row fails with "either replays waited for the device or the host stalled".
/// - In `PtxDevice::replay`, synchronize the stream once more than 64 launches have been made
///   (`self.ctx.native_counters().graph_launches > 64`): the first 18 replays of the row are as they were, so the
///   row's own guard that one launch alone takes far longer than a call holds, and the calls after the 64th each
///   wait for the device, so the row fails with the same message. A mutation that synchronizes in every replay
///   fails the guard instead ("inconclusive"), which does not show that the rule can fail.
///
/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] with no device timing: a replay is a graph
/// launch, one place.
#[test]
fn ptx_replays_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let recording = record_adds(&mut device, DEEP_QUEUE_ELEMS, 1, false);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
        device,
        recording,
        replay_places(1, false, false),
    );
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] with device timing: the captured graph holds a
/// mark before and after the dispatch, and each replay records an event on either side, five places in all.
/// Mutations: as the untimed row's; or have `launch_places` return one place, and the device states a total for
/// 340 replays of three places each instead of the 204 of five that the queue holds, so the row fails on "the
/// replays the device states a total for".
#[test]
fn timed_ptx_replays_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing())
    else {
        return;
    };
    let recording = record_adds(&mut device, DEEP_QUEUE_ELEMS, 1, false);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
        device,
        recording,
        replay_places(1, true, false),
    );
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] for a recording of many kernel and copy
/// nodes: a graph of only kernels and copies is one place, however many nodes it holds, so the device states a
/// total for all 1021. Mutations: as the untimed row's; or have `launch_places` count every node, and the device
/// states a total for 63 replays only (sixteen places each), so the row fails on "the replays the device states a
/// total for".
#[test]
fn ptx_replays_of_many_kernels_and_copies_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let recording = record_adds(&mut device, CHAINED_ELEMS, CHAINED_DISPATCHES, true);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
        device,
        recording,
        replay_places(CHAINED_DISPATCHES, false, true),
    );
}

/// [`assert_a_deep_launch_queue_states_no_wait_only_below_the_bound`] for a recording of many dispatches and
/// copies on a device with timing: every node of the graph that is not a copy takes a place (the eight dispatches
/// and nine marks), the copies add one place together, and the two records around the replay take two: twenty in
/// all, so the device states a total for the first 51 calls. Mutations: as the untimed row's; or have
/// `launch_places` count every node too, and the device states a total for 37 replays only (twenty-seven places
/// each), so the row fails on "the replays the device states a total for".
#[test]
fn timed_ptx_replays_of_many_dispatches_and_copies_state_no_wait_only_below_the_queue_bound() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing())
    else {
        return;
    };
    let recording = record_adds(&mut device, CHAINED_ELEMS, CHAINED_DISPATCHES, true);
    assert_a_deep_launch_queue_states_no_wait_only_below_the_bound(
        device,
        recording,
        replay_places(CHAINED_DISPATCHES, true, true),
    );
}

/// What the replay of a recording of each of [`LONG_RECORDINGS`] dispatches, on an idle stream, leaves of the
/// device's statement: a figure while its places are within the bound, none past it, until the next synchronize.
/// The row also prints what each launch cost beside the time the stream took to run it: a call that is a small share
/// of that run was not held by the driver, one that is a large share was.
fn assert_long_recordings_state_their_replay_within_the_bound(mut device: PtxDevice, timed: bool) {
    for dispatches in LONG_RECORDINGS {
        let places = replay_places(dispatches, timed, false);
        let stated = (places <= QUEUED_PLACE_BOUND).then_some(Duration::ZERO);
        let recording = record_adds(&mut device, LONG_ELEMS, dispatches, false);
        // The zeroing of its buffers is done before the first launch.
        device.synchronize().unwrap();
        for round in ["first", "second"] {
            let case = format!(
                "{dispatches} dispatches ({places} places{}), {round}",
                if timed { ", timed" } else { "" }
            );
            device.begin_step().unwrap();
            assert_eq!(
                device.blocked_time(),
                Some(Duration::ZERO),
                "{case}: an idle stream"
            );
            let started = Instant::now();
            device.replay(&recording).unwrap();
            let call = started.elapsed();
            assert_eq!(device.blocked_time(), stated, "{case}: after the replay");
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

/// POOT-1707, POOT-1728: the replay of a recording of 600, 1000 and 2048 kernel nodes takes one place, so the device
/// states its figure after each, as a replay the driver cannot hold (measured: those launches returned in 11 to 323
/// us against runs of 145 to 495 ms). Mutation: in `launch_places`, count every node of the graph; the recording of
/// 2048 nodes is then past the bound and the row fails at "after the replay" of it (1000 nodes would still be
/// within the 1021 bound).
#[test]
fn a_ptx_recording_of_many_kernels_states_its_replay_however_long() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    assert_long_recordings_state_their_replay_within_the_bound(device, false);
}

/// POOT-1707, POOT-1728: with device timing a recording takes a place for every node that is not a copy (the
/// dispatches and their marks), so all three recordings queue past the bound (1203, 2003 and 4099 places), the
/// driver holds their launches (the launch of the 600-dispatch recording waited 21.8 ms of its 144.9 ms run), and
/// the device states nothing for them until the next synchronize. Mutations: in `CommandStream::blocked_time`,
/// compare with `u64::MAX`; or in `launch_places` return one (every recording is then stated).
#[test]
fn a_timed_ptx_recording_leaves_its_replay_unseparated_once_its_marks_pass_the_queue_bound() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new_with_device_timing()) else {
        return;
    };
    assert_long_recordings_state_their_replay_within_the_bound(device, true);
}
