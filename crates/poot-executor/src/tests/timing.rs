//! Card 552 acceptance fixtures (SC-001, SC-002, SC-004, SC-005, SC-006): a fake [`Device`] whose
//! `device_time()` and `synchronize()` wall cost are fully controlled by the test, driven through
//! the real production `Engine::step()` (never a test-only accessor). SC-003 is
//! proved at `poot-graph-ir::OpKind::kind_name` and `poot-profile::Report::window`.
//!
//! Model-free: no GPU adapter. Real SPIR-V codegen still runs (`nix develop`'s `llc`) to compile the
//! fixture graph's kernels, which the fake device never actually executes (same pattern as
//! `tests/cr30_lifecycle.rs`'s `FaultyDevice`).

use crate::BufferRole;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::device::{DeviceTime, DispatchDeviceTime, MeasuredDeviceTime};
use crate::timing::{DetailedTiming, TimingOptions};
use crate::{Device, DeviceDispatch, Engine, Executor, NoSync, StepInputs};
use poot_graph_ir::{Builder, ElementwiseBinOp, ElementwiseUnOp, StateRole, TensorType};
use poot_graph_plan::{CompileOptions, Target, staged::StagedProgram};
use poot_quant::StoredBytes;
use poot_quant::weights::WeightStore;
use poot_target::Backend;

#[derive(Default)]
struct ControlInner {
    /// Injected delay while `synchronize()` runs: counted by the engine as `wait`.
    sync_delay: Duration,
    /// What `device_time()` returns on the next call.
    device_time: DeviceTime,
    synchronize_calls: u32,
    /// Whether the device says it measures device time.
    measures: bool,
    /// How long each `replay()` waits, as a device that blocks on its own work does.
    replay_wait: Duration,
    /// What the device has counted of those waits; `None` for a device that cannot tell.
    blocked: Option<Duration>,
}

/// A handle the test keeps to program the fake device's timing after it has moved into an `Engine`.
#[derive(Clone)]
struct Control(Rc<RefCell<ControlInner>>);

impl Control {
    fn new() -> Self {
        Self(Rc::new(RefCell::new(ControlInner {
            device_time: DeviceTime::Unknown,
            measures: true,
            blocked: Some(Duration::ZERO),
            ..Default::default()
        })))
    }
    fn set_measures(&self, measures: bool) {
        self.0.borrow_mut().measures = measures;
    }
    fn set_replay_wait(&self, wait: Duration) {
        self.0.borrow_mut().replay_wait = wait;
    }
    fn cannot_tell_its_waits(&self) {
        self.0.borrow_mut().blocked = None;
    }
    fn set_sync_delay(&self, d: Duration) {
        self.0.borrow_mut().sync_delay = d;
    }
    fn set_device_time(&self, t: DeviceTime) {
        self.0.borrow_mut().device_time = t;
    }
    fn synchronize_calls(&self) -> u32 {
        self.0.borrow().synchronize_calls
    }
}

struct FakeDevice {
    control: Control,
    recording: bool,
    memory: poot_runtime_common::MemoryCounters,
}

#[derive(Debug, thiserror::Error)]
#[error("fake device error (never injected in this fixture)")]
struct FakeError;

impl Device for FakeDevice {
    type Buffer = ();
    type Kernel = ();
    type Recording = ();
    type Error = FakeError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> crate::CopyMechanism<'_, Self::Error> {
        crate::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        }
    }

    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: poot_target::BufferStorage,
        elems: usize,
    ) -> Result<(), FakeError> {
        let bytes = (elems * storage.element().byte_width()) as u64;
        std::mem::forget(self.memory.record_alloc(role, bytes));
        Ok(())
    }

    fn view(&self, _buffer: &(), _storage: poot_target::BufferStorage) -> Result<(), Self::Error> {
        // This fake keeps no storage: a view is the same nothing.
        Ok(())
    }
    /// This fake keeps no storage, so it states no bound: the engine's length check passes every
    /// dispatch it records.
    fn buffer_elems(&self, _buffer: &()) -> usize {
        usize::MAX
    }

    fn load_kernel(
        &mut self,
        _key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<(), FakeError> {
        Ok(())
    }

    fn begin(&mut self) -> Result<(), FakeError> {
        self.recording = true;
        Ok(())
    }

    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), FakeError> {
        Ok(())
    }

    fn copy(&mut self, _src: &(), _src_offset: u64, _dst: &()) -> Result<(), FakeError> {
        Ok(())
    }

    fn finish(&mut self) -> Result<(), FakeError> {
        self.recording = false;
        Ok(())
    }

    fn replay(&mut self, _recording: &()) -> Result<(), FakeError> {
        let wait = self.control.0.borrow().replay_wait;
        if wait > Duration::ZERO {
            let started = Instant::now();
            std::thread::sleep(wait);
            let waited = started.elapsed();
            if let Some(blocked) = &mut self.control.0.borrow_mut().blocked {
                *blocked += waited;
            }
        }
        Ok(())
    }

    fn blocked_time(&self) -> Option<Duration> {
        self.control.0.borrow().blocked
    }

    fn measures_device_time(&self) -> bool {
        self.control.0.borrow().measures
    }

    fn write_with(
        &mut self,
        _dst: &(),
        _offset: usize,
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), FakeError> {
        Ok(())
    }

    fn read(&mut self, _src: &(), out: &mut [u8]) -> Result<(), FakeError> {
        out.fill(0);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), FakeError> {
        let mut c = self.control.0.borrow_mut();
        c.synchronize_calls += 1;
        let delay = c.sync_delay;
        drop(c);
        if delay > Duration::ZERO {
            std::thread::sleep(delay);
        }
        Ok(())
    }

    fn device_time(&self) -> DeviceTime {
        self.control.0.borrow().device_time.clone()
    }

    fn abort(&mut self) -> Result<(), FakeError> {
        Ok(())
    }
}

/// Two dispatches of two different `OpKind`s (`Binary`/`Unary`), feeding a state commit so the
/// recorded/replayed step has real work. `output = neg(a + bias)`; `new_a = a + bias` (commit).
fn fixture() -> (
    poot_graph_ir::Graph,
    Arc<WeightStore>,
    Arc<poot_weights::WeightMap>,
) {
    use poot_quant::weights::{DenseWeight, WeightEntry};
    use poot_tensor::DType;

    let b = Builder::for_tests();
    let a = b
        .state_input("a", TensorType::f32(vec![2]), StateRole::Recurrent)
        .unwrap();
    let bias = b.constant("bias", TensorType::f32(vec![2])).unwrap();
    let sum = b.binary(ElementwiseBinOp::Add, a, bias).unwrap();
    let output = b.unary(ElementwiseUnOp::Neg, sum).unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(output).with_state(&[(a, sum)]))
        .unwrap();

    let mut builder = WeightStore::builder();
    builder
        .insert(
            "bias",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![2],
                    StoredBytes::from(vec![0u8, 0, 0x80, 0x3f, 0, 0, 0, 0x40]), // [1.0, 2.0]
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let store = Arc::new(builder.build());
    let mut names = poot_graph_ir::test_support::const_weights::ConstWeights::new(&store);
    let g = names.graph(&g);
    let map = Arc::new(names.map());
    (g, store, map)
}

fn staged(g: &poot_graph_ir::Graph, target: Target) -> StagedProgram {
    poot_graph_plan::test_support::compile_single(
        g,
        target,
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .expect("fixture graph compiles for the fake target")
}

fn new_engine(options: TimingOptions) -> (Engine<FakeDevice>, Control) {
    let control = Control::new();
    let device = FakeDevice {
        control: control.clone(),
        recording: false,
        memory: poot_runtime_common::MemoryCounters::new(),
    };
    let engine = Engine::with_timing(device, options).expect("the fake measures device time");
    (engine, control)
}

fn load(engine: &mut Engine<FakeDevice>) -> (crate::ExecutableId, crate::EntryId) {
    load_with(engine, fixture())
}

fn load_with(
    engine: &mut Engine<FakeDevice>,
    (g, store, map): (
        poot_graph_ir::Graph,
        Arc<WeightStore>,
        Arc<poot_weights::WeightMap>,
    ),
) -> (crate::ExecutableId, crate::EntryId) {
    let target = engine.device().target();
    let program = staged(&g, target);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    (exe, entry)
}

/// Two `Binary::Add` dispatches at different shapes (so the planner gives them different kernel
/// keys) and one `Unary::Neg` - the real-`Engine` SC-003 pair (review F6): one `OpKind` ("binary")
/// spans two kernel keys and must still land in one `kind_name` bucket; the different `OpKind`
/// ("unary") never shares that bucket however the planner keys its own kernel.
fn fixture_shared_kind_different_keys() -> (
    poot_graph_ir::Graph,
    Arc<WeightStore>,
    Arc<poot_weights::WeightMap>,
) {
    use poot_quant::weights::{DenseWeight, WeightEntry};
    use poot_tensor::DType;

    let b = Builder::for_tests();
    let a = b
        .state_input("a", TensorType::f32(vec![2]), StateRole::Recurrent)
        .unwrap();
    let bias2 = b.constant("bias2", TensorType::f32(vec![2])).unwrap();
    let sum_a = b.binary(ElementwiseBinOp::Add, a, bias2).unwrap(); // Add #1, shape [2]
    let c = b
        .state_input("c", TensorType::f32(vec![3]), StateRole::Recurrent)
        .unwrap();
    let bias3 = b.constant("bias3", TensorType::f32(vec![3])).unwrap();
    let sum_c = b.binary(ElementwiseBinOp::Add, c, bias3).unwrap(); // Add #2, shape [3] -> a different kernel key
    let output = b.unary(ElementwiseUnOp::Neg, sum_a).unwrap();
    let g = b
        .finish(poot_graph_ir::Outputs::new(output).with_state(&[(a, sum_a), (c, sum_c)]))
        .unwrap();

    let mut builder = WeightStore::builder();
    builder
        .insert(
            "bias2",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![2],
                    StoredBytes::from(vec![0u8, 0, 0x80, 0x3f, 0, 0, 0, 0x40]), // [1.0, 2.0]
                )
                .unwrap(),
            ),
        )
        .unwrap();
    builder
        .insert(
            "bias3",
            WeightEntry::Dense(
                DenseWeight::try_new(
                    DType::F32,
                    vec![3],
                    StoredBytes::from(vec![
                        0u8, 0, 0x80, 0x3f, // 1.0
                        0, 0, 0, 0x40, // 2.0
                        0, 0, 0x40, 0x40, // 3.0
                    ]),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let store = Arc::new(builder.build());
    let mut names = poot_graph_ir::test_support::const_weights::ConstWeights::new(&store);
    let g = names.graph(&g);
    let map = Arc::new(names.map());
    (g, store, map)
}

fn measured(sum: Duration, span: Duration, dispatches: Vec<DispatchDeviceTime>) -> DeviceTime {
    DeviceTime::Measured(MeasuredDeviceTime {
        sum_of_dispatch_durations: Some(sum),
        device_span: Some(span),
        dispatches,
    })
}

/// SC-001: host `encode + wait + other == wall` exactly, and a nonzero measured device time (bigger
/// than the host wait, as device-side concurrency would show) is reported alongside the host
/// partition, never subtracted into `other` or folded into `wait`.
///
/// MUTATION (recorded, not left in the tree): in step timing recording (`step::run_step`), change
/// `wall` to `wall.saturating_sub(sum_of_dispatch_durations)` before building `HostTiming` - the
/// window's `other_nanos()` goes deeply negative/the wall shrinks below the measured `wait`, and
/// this test's `wall >= wait` assertion goes red. Restoring the unmodified `wall` makes it green
/// again.
#[test]
fn sc001_host_partition_sums_to_wall_without_device_subtraction() {
    let (mut engine, control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entry) = load(&mut engine);
    control.set_sync_delay(Duration::from_millis(5));
    // A device time deliberately larger than the host wait: on real concurrent hardware the device
    // can be busy for longer than the host blocks, and that must never read as impossible/clamped.
    control.set_device_time(measured(
        Duration::from_millis(50),
        Duration::from_millis(9),
        Vec::new(),
    ));

    let mark = engine.stats().timing.mark();
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);

    assert_eq!(report.steps, 1);
    assert!(
        report.host.wait >= Duration::from_millis(5),
        "measured wait must include the injected synchronize delay: {:?}",
        report.host.wait
    );
    assert!(
        report.host.wall >= report.host.wait,
        "wall must never read smaller than the wait it contains: wall={:?} wait={:?}",
        report.host.wall,
        report.host.wait
    );
    // encode + wait + other == wall, exactly (other is signed and computed, never clamped).
    let reconstructed = report.host.encode.as_nanos() as i64
        + report.host.wait.as_nanos() as i64
        + report.other_nanos();
    assert_eq!(reconstructed, report.host.wall.as_nanos() as i64);
    // The device sum is reported in full, independent of (and here, larger than) the host wait.
    assert_eq!(
        report.device.sum_of_dispatch_durations,
        Some(Duration::from_millis(50))
    );
}

/// SC-002: a mark taken after a warmup step, windowed to the one entry, counts exactly the steps
/// recorded after it.
///
/// MUTATION (recorded, not left in the tree): in `poot_profile::EntryCounters::since`, return
/// `self.clone()` unconditionally (ignoring `earlier`) instead of the per-field delta - the window
/// reports the raw cumulative total (3 steps: 1 warmup + 2 timed) instead of the delta since the
/// mark (2), and this test's `assert_eq!(report.steps, 2)` goes red with `left: 3, right: 2`.
/// Restoring the delta makes it green again.
#[test]
fn sc002_window_excludes_steps_before_the_mark() {
    let (mut engine, _control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entry) = load(&mut engine);

    // Warmup: one untimed step, before the mark.
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    let mark = engine.stats().timing.mark();
    // Two timed steps, after the mark.
    for _ in 0..2 {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
    }
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);
    assert_eq!(report.steps, 2, "warmup step must be excluded by the mark");
}

/// SC-004: a device returning `DeviceTime::Unknown` renders as no device sum/bucket, never a
/// fabricated zero.
///
/// MUTATION (recorded, not left in the tree): in `poot_profile::EntryCounters::accumulate_step`,
/// fold every step (`Unknown` included) into `device_sum` as zero instead of only `Measured` steps.
/// Result: `report.device.sum_of_dispatch_durations` becomes `Some(0ns)` instead of `None`, and
/// this test's `assert_eq!(report.device.sum_of_dispatch_durations, None)` goes red with
/// `left: Some(0ns), right: None`. Restoring the `Measured`-only guard makes it green again.
#[test]
fn sc004_unknown_device_time_never_reports_a_fabricated_zero() {
    let (mut engine, control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entry) = load(&mut engine);
    control.set_device_time(DeviceTime::Unknown);

    let mark = engine.stats().timing.mark();
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);
    assert_eq!(report.steps, 1);
    assert_eq!(report.device.sum_of_dispatch_durations, None);
    assert!(report.buckets.is_empty());
}

/// SC-005: timing on (detailed per-dispatch collection) versus timing off (counters-only) never
/// changes how many times the fake device's `synchronize()` is called - the one place this fixture
/// can observe an "undisclosed extra synchronization" a perturbing collection path would add - and a
/// measured step with partial per-dispatch coverage (one dispatch sampled, one not) keeps its real
/// dispatch indices and clock-domain identity rather than collapsing or shifting them.
///
/// MUTATION (recorded): add a second `self.device.synchronize()` call in `Engine::step` guarded by
/// `matches!(self.timing_options, TimingOptions::Detailed(_))` (simulating a timing-only extra
/// sync) - detailed sync calls become twice counters-only sync calls instead of equal, and this
/// test's equality assertion goes red.
#[test]
fn sc005_detailed_timing_adds_no_extra_synchronization_and_keeps_dispatch_identity() {
    let (mut engine_counters, control_counters) = new_engine(TimingOptions::CountersOnly);
    let (exe_c, entry_c) = load(&mut engine_counters);
    control_counters.set_device_time(DeviceTime::Unknown);
    engine_counters
        .step(exe_c, entry_c, &StepInputs::new(), &mut NoSync)
        .unwrap();

    let (mut engine_detailed, control_detailed) = new_engine(TimingOptions::Detailed(
        DetailedTiming::every_step(16, 64, 4),
    ));
    let (exe_d, entry_d) = load(&mut engine_detailed);
    // Partial per-dispatch coverage: dispatch 1 (the `Unary::Neg`) sampled, dispatch 0 is not -
    // its real index must survive, not shift down to 0.
    control_detailed.set_device_time(measured(
        Duration::from_micros(40),
        Duration::from_micros(55),
        vec![DispatchDeviceTime {
            index: 1,
            duration: Duration::from_micros(40),
        }],
    ));
    let mark = engine_detailed.stats().timing.mark();
    engine_detailed
        .step(exe_d, entry_d, &StepInputs::new(), &mut NoSync)
        .unwrap();

    assert_eq!(
        control_counters.synchronize_calls(),
        control_detailed.synchronize_calls(),
        "collecting detailed device timing must not add an extra synchronization"
    );

    let stats = engine_detailed.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry_d.raw()]);
    assert_eq!(report.detail, poot_profile::Coverage::Complete);
    // The sampled dispatch keeps its real index (1) and the op's own kind_name (`unary`), never
    // renumbered to look like a complete pair.
    let unary = report
        .buckets
        .get("unary")
        .expect("the sampled dispatch's kind_name bucket must be present");
    assert_eq!(unary.dispatch_count, 1);
    assert!(
        !report.buckets.contains_key("binary"),
        "the unsampled dispatch must not appear as a fabricated binary record"
    );
}

/// SC-006: a long run with a small retention bound evicts the oldest detail first, exposes the
/// eviction as `Coverage::Truncated` (not a silent `Complete`), and never grows the retained ring
/// past its configured bound regardless of how many steps run.
///
/// MUTATION (recorded, not left in the tree): in `poot_profile::TimingSnapshot::record`, disable
/// the `while` eviction loop's condition (`while false && (..)`) - every step keeps `Coverage::
/// Complete` instead of truncating once the bound is exceeded, and this test's
/// `assert!(matches!(.., Coverage::Truncated { .. }))` goes red (reporting `Complete`). Restoring
/// the loop condition makes it green again.
#[test]
fn sc006_bounded_retention_evicts_oldest_and_reports_truncated_coverage() {
    let (mut engine, control) = new_engine(TimingOptions::Detailed(DetailedTiming::every_step(
        3, 64, 4,
    )));
    let (exe, entry) = load(&mut engine);
    control.set_device_time(measured(
        Duration::from_micros(10),
        Duration::from_micros(10),
        vec![
            DispatchDeviceTime {
                index: 0,
                duration: Duration::from_micros(4),
            },
            DispatchDeviceTime {
                index: 1,
                duration: Duration::from_micros(4),
            },
        ],
    ));

    let mark = engine.stats().timing.mark();
    for _ in 0..10 {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
    }
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);

    // Exact cumulative counts survive eviction regardless of the small detail bound.
    assert_eq!(report.steps, 10);
    assert_eq!(
        report.device.sum_of_dispatch_durations,
        Some(Duration::from_micros(100))
    );
    // Detail itself is honestly reported as incomplete, never silently "Complete" over a partial
    // ring.
    assert!(
        matches!(report.detail, poot_profile::Coverage::Truncated { .. }),
        "{:?}",
        report.detail
    );
}

/// A slow/absent reader of a replay's device timestamps (represented here by the engine never
/// querying detail more often than once per step, regardless of how long a caller waits between
/// steps) never blocks execution: the fake device's own `synchronize()` always returns promptly,
/// independent of how many steps have already run or how large the retained ring's bound is.
#[test]
fn absent_consumer_never_blocks_execution() {
    let (mut engine, control) =
        new_engine(TimingOptions::Detailed(DetailedTiming::every_step(1, 4, 1)));
    let (exe, entry) = load(&mut engine);
    control.set_device_time(measured(
        Duration::from_micros(1),
        Duration::from_micros(1),
        vec![DispatchDeviceTime {
            index: 0,
            duration: Duration::from_micros(1),
        }],
    ));
    let t0 = Instant::now();
    for _ in 0..50 {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
    }
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "a bounded ring with no reader must not stall execution"
    );
}

/// Card 552: `sample_every` is a real, implemented policy - of every 3 steps, exactly 1
/// keeps its measured per-dispatch detail; the other 2 report `DeviceCoverage::Unknown` for
/// themselves (even though the fake device returned `Measured` for every step), so the window's
/// `Coverage::Unsampled` ratio is exact, and the exact cumulative step count is unaffected by
/// sampling.
///
/// MUTATION (recorded here, not left in the tree; Card 552): in `Engine::
/// consume_sample_decision`, change `n % u64::from(d.sample_every.max(1)) == 0` to `true` (sample
/// every step, ignoring the declared policy - the pre-fix "dead config" bug). Result: RED - this
/// test's `assert_eq!(sampled_steps, 2)` fails with `left: 6, right: 2` (every step kept its
/// detail). Reverted: GREEN.
#[test]
fn sample_every_skips_detail_on_the_declared_ratio_of_steps() {
    let (mut engine, control) = new_engine(TimingOptions::Detailed(DetailedTiming {
        sample_every: 3,
        max_retained_steps: 16,
        max_retained_dispatch_records: 64,
        max_in_flight_queries: 4,
    }));
    let (exe, entry) = load(&mut engine);
    // The fake device reports Measured on *every* step; sampling must still suppress detail on
    // the steps the policy skips.
    control.set_device_time(measured(
        Duration::from_micros(10),
        Duration::from_micros(10),
        vec![
            DispatchDeviceTime {
                index: 0,
                duration: Duration::from_micros(4),
            },
            DispatchDeviceTime {
                index: 1,
                duration: Duration::from_micros(4),
            },
        ],
    ));

    let mark = engine.stats().timing.mark();
    for _ in 0..6 {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
    }
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);

    assert_eq!(
        report.steps, 6,
        "sampling never changes the exact step count"
    );
    let sampled_steps = report
        .buckets
        .values()
        .map(|b| b.dispatch_count)
        .sum::<u64>()
        / 2; // 2 dispatches per sampled step
    assert_eq!(
        sampled_steps, 2,
        "steps 0 and 3 of 6 are sampled at sample_every=3"
    );
    assert_eq!(
        report.detail,
        poot_profile::Coverage::Unsampled {
            sampled: 2,
            total: 6
        }
    );
}

/// Card 552 / SC-003, driven through the real `Engine`: two `Binary::Add` dispatches at
/// different shapes (the planner gives them two different kernel keys) still land in the one
/// "binary" `kind_name` bucket, and the `Unary::Neg` dispatch (a different `OpKind`) never shares
/// it however the planner happens to key its kernel. This is the same claim
/// `poot-profile::timing::tests::buckets_key_on_kind_name_not_plan_label` proves by forging
/// `DispatchTiming` directly; this test proves it from the production `EntryLoader::load_entry`
/// and step-timing path instead.
///
/// MUTATION (recorded here, not left in the tree; Card 552): in
/// `OpKind::kind_name`, change `Self::Binary(_) => "binary"` to `Self::Binary(_) => "unary"`.
/// Result: RED - "two OpKinds (binary, unary) must give exactly two buckets:
/// {"unary": OpBucket { dispatch_count: 3, .. }}" (`left: 1, right: 2`). Reverted: GREEN.
#[test]
fn sc003_one_kind_name_spans_two_kernel_keys_through_a_real_engine_step() {
    let (mut engine, control) = new_engine(TimingOptions::Detailed(DetailedTiming::every_step(
        4, 64, 4,
    )));
    let (exe, entry) = load_with(&mut engine, fixture_shared_kind_different_keys());
    // 3 real dispatches in this fixture: Add[2], Add[3], Neg[2], in build order.
    control.set_device_time(measured(
        Duration::from_micros(30),
        Duration::from_micros(30),
        vec![
            DispatchDeviceTime {
                index: 0,
                duration: Duration::from_micros(10),
            },
            DispatchDeviceTime {
                index: 1,
                duration: Duration::from_micros(10),
            },
            DispatchDeviceTime {
                index: 2,
                duration: Duration::from_micros(10),
            },
        ],
    ));

    let mark = engine.stats().timing.mark();
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    let stats = engine.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()]);

    assert_eq!(
        report.buckets.len(),
        2,
        "two OpKinds (binary, unary) must give exactly two buckets: {:?}",
        report.buckets
    );
    let binary = report
        .buckets
        .get("binary")
        .expect("both Add dispatches share the binary bucket");
    assert_eq!(
        binary.dispatch_count, 2,
        "the two Add dispatches merge into one bucket despite their different kernel keys"
    );
    assert_eq!(
        report.buckets.get("unary").map(|b| b.dispatch_count),
        Some(1)
    );
}

/// Two entries of one program over an I32 `[2, 1]` token slot, `next = tok + 1` exported as the picked token (one
/// `binary` dispatch each), the second fed the first's pick.
fn chain_fixture(
    engine: &mut Engine<FakeDevice>,
) -> (crate::ExecutableId, [crate::EntryId; 2], crate::ChainFeed) {
    use poot_graph_ir::{Outputs, Scalar, Slot};
    use poot_tensor::DType;

    let b = Builder::for_tests();
    let tok = b
        .slot_named(Slot::Token, "tok", TensorType::new(vec![2, 1], DType::I32))
        .unwrap();
    let next = b
        .binary_scalar(ElementwiseBinOp::Add, tok, Scalar::I32(1))
        .unwrap();
    let picked = poot_graph_ir::BoundaryId(next.id());
    let graph = b
        .finish(Outputs::new(next).with_export(picked, next))
        .unwrap();
    let program = staged(&graph, engine.device().target());
    let weights = Arc::new(WeightStore::builder().build());
    let map = Arc::new(poot_weights::WeightMap::default());
    let exe = engine.load_weights(weights, map, None).unwrap();
    let entries = [
        engine.add_entry(exe, &program).unwrap(),
        engine.add_entry(exe, &program).unwrap(),
    ];
    let feed = crate::ChainFeed {
        picked,
        slot: poot_graph_ir::SlotKey::new(Slot::Token, Some("tok")),
    };
    (exe, entries, feed)
}

/// A chain reports the whole chain's device time once, but each entry's profile row must carry its own dispatches:
/// the device numbers its dispatches across the chain (the copy that feeds step 1 takes no index), so the second
/// entry's dispatch is chain index 1 and its label is the second entry's own first step. Before this the second
/// entry looked chain index 1 up among its own steps (no such step: `unknown`) and read chain index 0 as its own, and
/// the chain's cumulative device sum counted every dispatch once per entry (the POOT-1568 drift class, in the engine).
///
/// Mutation: pass the chain's `time` whole to every entry in `step_chain` (drop the per-entry window); the second
/// entry's `binary` row reads 10 us (chain index 0) with an `unknown` row beside it, and the summed device time is
/// 60 us instead of 30 us.
#[test]
fn a_chain_labels_each_entrys_dispatches_with_its_own_steps() {
    let (mut engine, control) = new_engine(TimingOptions::Detailed(DetailedTiming::every_step(
        4, 64, 4,
    )));
    let (exe, entries, feed) = chain_fixture(&mut engine);
    control.set_device_time(measured(
        Duration::from_micros(30),
        Duration::from_micros(35),
        vec![
            DispatchDeviceTime {
                index: 0,
                duration: Duration::from_micros(10),
            },
            DispatchDeviceTime {
                index: 1,
                duration: Duration::from_micros(20),
            },
        ],
    ));
    let tokens: Vec<u8> = [4i32, 9].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut first = StepInputs::new();
    first.push(
        feed.slot.clone(),
        &[2, 1],
        poot_tensor::HostView::new(poot_tensor::DType::I32, 2, &tokens).unwrap(),
    );
    let second = StepInputs::new();
    let steps = [
        crate::ChainStep {
            entry: entries[0],
            inputs: &first,
        },
        crate::ChainStep {
            entry: entries[1],
            inputs: &second,
        },
    ];
    let mark = engine.stats().timing.mark();
    engine.step_chain(exe, &steps, &feed, &mut NoSync).unwrap();
    let stats = engine.stats();

    let window = |entries: &[u64]| poot_profile::Report::window(&stats.timing, &mark, entries);
    for (entry, expected) in [(entries[0], 10), (entries[1], 20)] {
        let report = window(&[entry.raw()]);
        let rows: Vec<_> = report
            .buckets
            .iter()
            .map(|(kind, bucket)| (*kind, bucket.dispatch_count, bucket.device))
            .collect();
        assert_eq!(
            rows,
            [("binary", 1, Some(Duration::from_micros(expected)))],
            "entry {entry:?} carries exactly its own dispatch"
        );
    }
    assert_eq!(
        window(&[entries[0].raw(), entries[1].raw()])
            .device
            .sum_of_dispatch_durations,
        Some(Duration::from_micros(30)),
        "the chain's dispatches are counted once across its entries"
    );
}

/// Step the fixture `steps` times on `engine` and report the window those steps make.
fn step_window(
    engine: &mut Engine<FakeDevice>,
    exe: crate::ExecutableId,
    entry: crate::EntryId,
    steps: usize,
) -> poot_profile::WindowReport {
    let mark = engine.stats().timing.mark();
    for _ in 0..steps {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
    }
    poot_profile::Report::window(&engine.stats().timing, &mark, &[entry.raw()])
}

/// The engine measures every replay call and takes what the device says it blocked in out of the call's wall:
/// the host cost per replay of a device that waits 20 ms inside each replay is far under those 20 ms, counters
/// only included. Mutation: pass `None` waited-for time as zero in `timed_replay` (`ReplayTiming::one(wall,
/// Some(Duration::ZERO))`); the cost per replay reads the 20 ms wait.
#[test]
fn a_replays_host_cost_leaves_out_what_the_device_blocked_in_it() {
    let (mut engine, control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entry) = load(&mut engine);
    control.set_replay_wait(Duration::from_millis(20));

    let report = step_window(&mut engine, exe, entry, 3);

    let replay = report.host.replay;
    assert_eq!(replay.replays, 3, "one stage, so one replay call per step");
    assert!(replay.blocked >= Duration::from_millis(60), "{replay:?}");
    let per_replay = replay
        .host_us_per_replay()
        .expect("the device reports its waits");
    assert!(
        per_replay < 10_000.0,
        "the 20 ms each replay waited is not host cost: {per_replay} us"
    );
    assert!(
        report
            .render(3, Duration::ZERO)
            .contains("host per replay: ")
    );
}

/// A device that cannot tell its waits from its work has no host cost per replay in the profile, never the wall
/// of the call, and the report says it is those replays' blocked time the device could not say: a device may
/// report blocked time for other replays (PTX). Mutation: `blocked.unwrap_or_default()` in `timed_replay`; the
/// report states a cost.
#[test]
fn a_device_that_cannot_tell_its_waits_has_no_host_cost_per_replay() {
    let (mut engine, control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entry) = load(&mut engine);
    control.cannot_tell_its_waits();

    let report = step_window(&mut engine, exe, entry, 2);

    assert_eq!(report.host.replay.host_us_per_replay(), None);
    assert_eq!(
        (report.host.replay.replays, report.host.replay.unseparated),
        (2, 2)
    );
    let rendered = report.render(2, Duration::ZERO);
    assert!(
        rendered.contains(
            "host per replay: unknown (2 of 2 replay(s) whose blocked time the device could not say)"
        ),
        "{rendered}"
    );
}

/// A chain's replay calls are counted where they run: each entry its own stage, and the copy that feeds the next
/// entry to the entry it follows, so the entries' rows add up to the chain's calls. Mutation: drop the link's
/// `replayed.accumulate(..)` in `run_chain`; the first entry counts one call, not two.
#[test]
fn a_chain_counts_each_replay_call_once_across_its_entries() {
    let (mut engine, _control) = new_engine(TimingOptions::CountersOnly);
    let (exe, entries, feed) = chain_fixture(&mut engine);
    let tokens: Vec<u8> = [4i32, 9].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut first = StepInputs::new();
    first.push(
        feed.slot.clone(),
        &[2, 1],
        poot_tensor::HostView::new(poot_tensor::DType::I32, 2, &tokens).unwrap(),
    );
    let second = StepInputs::new();
    let steps = [
        crate::ChainStep {
            entry: entries[0],
            inputs: &first,
        },
        crate::ChainStep {
            entry: entries[1],
            inputs: &second,
        },
    ];
    let mark = engine.stats().timing.mark();
    engine.step_chain(exe, &steps, &feed, &mut NoSync).unwrap();
    let stats = engine.stats();

    let calls = entries.map(|entry| {
        poot_profile::Report::window(&stats.timing, &mark, &[entry.raw()])
            .host
            .replay
            .replays
    });
    assert_eq!(calls, [2, 1]);
}

/// Detail is asked of a device that measures it, or the executor is refused at open: a device that does not
/// measure would profile every step as `Unknown`. Counters only asks nothing of the device. Mutation: drop
/// `timing.admit(&device)?` in `Engine::with_timing`; the detailed engine is built.
#[test]
fn detailed_timing_over_a_device_that_does_not_measure_is_refused() {
    let unmeasuring = || {
        let control = Control::new();
        control.set_measures(false);
        FakeDevice {
            control,
            recording: false,
            memory: poot_runtime_common::MemoryCounters::new(),
        }
    };
    let detail = TimingOptions::Detailed(DetailedTiming::every_step(4, 64, 4));

    let refused = Engine::with_timing(unmeasuring(), detail).map(drop);

    assert_eq!(
        refused,
        Err(crate::DeviceTimingUnmeasured { backend: "fake" })
    );
    assert!(Engine::with_timing(unmeasuring(), TimingOptions::CountersOnly).is_ok());
}
