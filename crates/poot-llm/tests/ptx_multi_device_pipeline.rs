//! POOT-748 on two NVIDIA devices: the captured coordinator runs a layer pipeline across GPUs 0 and 1
//! and agrees with the single-device program.
//!
//! Each row loads the same model twice, once as one stage on one device through an ordinary
//! [`Engine`] and once as a [`Coordinator`] over two [`PtxDevice`]s with the layer cut between them,
//! steps both over the same tokens and compares every logit. A boundary value crosses devices as a
//! peer copy recorded in the producing stage's CUDA graph, ordered by a stream event the consuming
//! device waits for before its graph launches, so a skipped copy or a stage run before its producer
//! changes the logits. The coordinator's own counters assert what the device runtime created once and
//! launched every step.
//!
//! Skips cleanly with fewer than two NVIDIA GPUs (and fails loudly under `POOT_REQUIRE_PTX=1`).

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use poot_executor::{
    Collectives, Coordinator, CoordinatorCounters, CoordinatorDevice, Device, DeviceCounters,
    DeviceDispatch, DeviceTime, Engine, ExecError, Executor, NativeCounters, NoSync, Peering,
    SupportBound,
};
use poot_executor_parity::token_step::{TokenStep, decode_steps};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::{IndexRange, Slot};
use poot_graph_plan::multi_device::Route;
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{
    CompileLimits, CompileOptions, Target, multi_device::topology::DeviceId,
    staged::DevicePlacement, staged::ExpertPlacement, staged::Partition, staged::StagedProgram,
    staged::TargetSet, staged::compile_staged,
};
use poot_models::registry::Registry;
use poot_models::test_support::dense::{Dense, Family};
use poot_models::test_support::weight_map::{MappedModel, trace};
use poot_ptx_device::{PtxDevice, PtxGpuError};
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_test_util::assert_close_scaled;

/// The qwen2/minimax/glm tokens every row decodes: distinct so a stale or missing boundary value
/// changes the logits.
const TOKENS: [i32; 6] = [3, 11, 7, 29, 5, 17];

/// The cache capacity every row traces with: at least the longest run any row drives (24 steps), so
/// every position stays inside the `Pos` slot's declared range `[0, CAPACITY)`.
const CAPACITY: usize = 32;

/// Token-by-token decode of `ids` from position 0, refusing a run that would leave the traced
/// capacity (a position past it is rejected at bind, and the row would test the rejection).
fn decode(ids: &[i32]) -> Vec<TokenStep> {
    assert!(
        ids.len() <= CAPACITY,
        "{} steps exceed the traced capacity {CAPACITY}",
        ids.len()
    );
    decode_steps(ids)
}

/// Both devices, or a skip. A host with one GPU skips every row here (the single-GPU PTX lane runs this
/// binary too); `POOT_REQUIRE_PTX_2GPU=1`, which `just test-device-ptx-2gpu` sets, makes a missing
/// second GPU a failure instead.
fn open_two() -> Option<(PtxDevice, PtxDevice)> {
    let first =
        poot_runtime_common::device_skip::open_or_skip(DeviceBackend::Ptx, PtxDevice::open(0))?;
    match PtxDevice::open(1) {
        Ok(second) => Some((first, second)),
        Err(error) => {
            assert!(
                std::env::var_os("POOT_REQUIRE_PTX_2GPU").is_none(),
                "a second NVIDIA device is required (POOT_REQUIRE_PTX_2GPU) and unavailable: {error}"
            );
            eprintln!("POOT-SKIP: a second NVIDIA device is unavailable: {error}");
            None
        }
    }
}

fn compile(
    g: &poot_graph_ir::Graph,
    targets: &TargetSet,
    devices: DevicePlacement,
) -> StagedProgram {
    compile_staged(
        g,
        targets,
        &Partition {
            experts: ExpertPlacement::AllResident,
            devices,
            residency: None,
        },
        &options(),
    )
    .unwrap_or_else(|error| panic!("compile_staged: {error}"))
}

fn options() -> CompileOptions {
    CompileOptions::new(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact)
}

fn targets(first: Target, second: Target) -> TargetSet {
    TargetSet::new(vec![
        (
            DeviceId(0),
            first,
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            second,
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)])
}

/// `model`'s decode logits for `steps` on one device, all stages of `placement` on device 0, and the numerics
/// class the program publishes.
fn single_device(
    device: PtxDevice,
    mapped: &MappedModel,
    steps: &[TokenStep],
    after_layers: &[usize],
) -> (Vec<Vec<f32>>, Tier2Class) {
    let target = device.target();
    let mut engine = Engine::new(device);
    let exe = engine
        .load_weights(Arc::clone(&mapped.store), Arc::clone(&mapped.map), None)
        .unwrap();
    let g = trace(&*mapped.model, &mapped.map, 1, CAPACITY);
    let program = if after_layers.is_empty() {
        compile_single(&g, target, &options())
            .unwrap_or_else(|error| panic!("compile_staged: {error}"))
    } else {
        let placement = DevicePlacement::Pipeline {
            after_layers: after_layers.to_vec(),
            devices: vec![DeviceId(0); after_layers.len() + 1],
        };
        compile(&g, &TargetSet::single(DeviceId(0), target), placement)
    };
    let entry = engine.add_entry(exe, &program).unwrap();
    let logits = steps
        .iter()
        .map(|step| {
            engine
                .step(exe, entry, &step.inputs(), &mut NoSync)
                .expect("a single-device step")
                .to_host()
                .expect("logits read")
                .as_f32()
                .expect("f32 logits")
                .to_vec()
        })
        .collect();
    (logits, program.numerics_class())
}

/// A coordinator that has run some steps of one entry.
struct Pipelined {
    logits: Vec<Vec<f32>>,
    /// The numerics class the pipelined program publishes.
    class: Tier2Class,
    /// The route of each of the program's transfers.
    routes: Vec<Route>,
    counters: CoordinatorCounters,
    coordinator: Coordinator,
    exe: poot_executor::ExecutableId,
    entry: poot_executor::EntryId,
}

/// A coordinator over `devices`, in rank order.
fn coordinator_over<D: Device + 'static>(devices: Vec<(DeviceId, D)>) -> Coordinator {
    let ranks = devices
        .into_iter()
        .map(|(id, device)| CoordinatorDevice::new(id, device))
        .collect();
    Coordinator::new(ranks).unwrap()
}

/// The same steps through a coordinator over `devices`, stage `i` on `placement[i]`, compiled against
/// the coordinator's own target set, which says which pairs copy to one another.
fn pipelined(
    devices: Vec<(DeviceId, PtxDevice)>,
    mapped: &MappedModel,
    steps: &[TokenStep],
    after_layers: &[usize],
    placement: &[u32],
) -> Pipelined {
    let mut coordinator = coordinator_over(devices);
    let set = coordinator.target_set();
    let exe = coordinator
        .load_weights(Arc::clone(&mapped.store), Arc::clone(&mapped.map), None)
        .unwrap();
    let g = trace(&*mapped.model, &mapped.map, 1, CAPACITY);
    let program = compile(
        &g,
        &set,
        DevicePlacement::Pipeline {
            after_layers: after_layers.to_vec(),
            devices: placement.iter().map(|&d| DeviceId(d)).collect(),
        },
    );
    let entry = coordinator.add_entry(exe, &program).unwrap();
    let logits = steps
        .iter()
        .map(|step| {
            coordinator
                .step(exe, entry, &step.inputs(), &mut NoSync)
                .expect("a two-device step")
                .to_host()
                .expect("logits read")
                .as_f32()
                .expect("f32 logits")
                .to_vec()
        })
        .collect();
    let counters = coordinator.counters();
    Pipelined {
        logits,
        class: program.numerics_class(),
        routes: program
            .transfers()
            .iter()
            .map(|transfer| transfer.route)
            .collect(),
        counters,
        coordinator,
        exe,
        entry,
    }
}

/// POOT-1276 SC-006: between the two GPUs every transfer takes the peer route: each is a copy the
/// sending GPU recorded, and no byte of it passes through host staging.
///
/// Mutation: admit every transfer as `HostStaged` in `Coordinator::plan`; staged bytes, staging
/// buffers and host waits appear and this goes red.
fn assert_peer_without_staging(run: &Pipelined, label: &str) {
    assert!(
        !run.routes.is_empty() && run.routes.iter().all(|&route| route == Route::Peer),
        "{label}: the planned routes are peer routes: {:?}",
        run.routes
    );
    let sum = |figure: fn(&DeviceCounters) -> u64| -> u64 {
        run.counters.devices.iter().map(figure).sum()
    };
    assert_eq!(
        (
            sum(|d| d.staged_bytes),
            sum(|d| d.staging_allocations),
            sum(|d| d.host_waits)
        ),
        (0, 0, 0),
        "{label}: no transfer is staged through the host: {:?}",
        run.counters
    );
    assert!(
        sum(|d| d.transfer_bytes) > 0 && sum(|d| d.native.peer_copies) > 0,
        "{label}: the transfers are peer copies: {:?}",
        run.counters
    );
    for support in run
        .coordinator
        .support(run.exe, run.entry)
        .expect("the entry's support")
    {
        assert_eq!(
            (
                support.planned.host_staging_bytes,
                support.actual.host_staging_bytes
            ),
            (0, 0),
            "{label}: {support:?}"
        );
    }
}

fn mapped_fixture(model_type: &str) -> MappedModel {
    let registry = Registry::builtin().unwrap();
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.keys.iter().any(|&(_, key)| key == model_type))
        .unwrap_or_else(|| panic!("no family registered for {model_type}"));
    let fixture = poot_models::test_support::family_fixtures::base(entry.family);
    let model = (entry.build)(&fixture.raw(), &fixture.store)
        .unwrap_or_else(|error| panic!("{model_type} fixture: {error}"));
    let map = Arc::new(model.model.weights().clone());
    MappedModel {
        model: model.model,
        store: Arc::new(fixture.store),
        map,
    }
}

fn assert_non_constant(logits: &[Vec<f32>], label: &str) {
    assert!(
        logits.iter().flatten().all(|value| value.is_finite()),
        "{label}: a non-finite logit makes the comparison meaningless"
    );
    assert!(
        logits.windows(2).any(|pair| pair[0] != pair[1]),
        "{label}: constant logits across steps prove nothing about the boundary values"
    );
}

/// One fixture, two devices: every logit of every step within the tier-2 tolerance of the
/// single-device program's.
fn assert_two_device_matches_single(mapped: &MappedModel, after_layers: &[usize], label: &str) {
    let Some((first, second)) = open_two() else {
        return;
    };
    let steps = decode(&TOKENS);
    let (want, want_class) = single_device(PtxDevice::open(0).unwrap(), mapped, &steps, &[]);
    assert_non_constant(&want, label);
    let mut placement = vec![0u32; after_layers.len() + 1];
    for (stage, slot) in placement.iter_mut().enumerate() {
        *slot = (stage % 2) as u32;
    }
    let run = pipelined(
        vec![(DeviceId(0), first), (DeviceId(1), second)],
        mapped,
        &steps,
        after_layers,
        &placement,
    );
    let tolerance = want_class.max(run.class).tolerance();
    for (step, (got, want)) in run.logits.iter().zip(&want).enumerate() {
        assert_close_scaled(got, want, tolerance, &format!("{label}: step {step}"));
    }
    for device in &run.counters.devices {
        assert!(
            device.sessions >= 1 && device.launches >= 1,
            "{label}: device {:?} took part: {device:?}",
            device.device
        );
    }
    assert_peer_without_staging(&run, label);
}

/// SC-001: MiniMax-M2's fixture (POOT-570) as a two-device pipeline matches single-device decode.
///
/// Mutation: skip one stage-boundary transfer (the coordinator's seams record the event but no peer
/// copy); the consumer reads a never-written import buffer and the logits diverge.
#[test]
fn minimax_m2_fixture_two_device_pipeline_matches_single_device_decode() {
    assert_two_device_matches_single(&mapped_fixture("minimax_m2"), &[0], "minimax_m2");
}

/// SC-002: qwen2's two-stage split matches single-device decode.
///
/// Mutation: swap the stage order (replay the consuming stage before its producer); the consumer
/// waits on the previous step's event and reads the previous step's boundary.
#[test]
fn qwen2_two_stage_split_matches_single_device_decode() {
    let mapped = Dense::new(Family::Qwen2).model();
    assert_two_device_matches_single(&mapped, &[0], "qwen2");
}

/// SC-003: GLM-5.3's fixture (POOT-569) matches single-device decode.
///
/// Mutation: drop one transfer row from the program; its boundary is never delivered and the
/// logits diverge.
#[test]
fn glm_5_3_fixture_two_device_pipeline_matches_single_device_decode() {
    assert_two_device_matches_single(&mapped_fixture("glm5_next"), &[1], "glm5_next");
}

/// SC-004: over 16 unchanged steps each device has one recording session and no native graph is
/// instantiated after the first step; launches and dispatches are reported independently of the
/// device count, and the planned support bound covers what preparing created.
///
/// Mutation: re-record every step; the session count reads 16 and the instantiation counter grows.
#[test]
fn sixteen_unchanged_steps_are_one_recording_session_per_device_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    let mapped = Dense::new(Family::Qwen2).dims(64, 96, 3).model();
    let steps = decode(&(0..16).map(|i| (i * 5 + 1) % 48).collect::<Vec<_>>());
    let Pipelined {
        counters: after_first,
        mut coordinator,
        exe,
        entry,
        ..
    } = pipelined(
        vec![(DeviceId(0), first), (DeviceId(1), second)],
        &mapped,
        &steps[..1],
        &[0, 1],
        &[0, 1, 0],
    );
    for step in &steps[1..] {
        coordinator
            .step(exe, entry, &step.inputs(), &mut NoSync)
            .expect("a warm step");
    }
    let after_sixteen = coordinator.counters();
    for (before, after) in after_first.devices.iter().zip(&after_sixteen.devices) {
        assert_eq!(
            after.sessions, 1,
            "device {:?}: one recording session",
            after.device
        );
        assert_eq!(
            after.native.graph_instantiations, before.native.graph_instantiations,
            "device {:?}: no native graph instantiated after preparation",
            after.device
        );
        assert_eq!(after.native.events, before.native.events);
        assert_eq!(after.native.modules, before.native.modules);
        assert!(after.launches > before.launches);
    }
    let launches: u64 = after_sixteen.devices.iter().map(|d| d.launches).sum();
    assert!(
        launches > 2 * 16,
        "{launches} phase launches over two devices in 16 steps: native launches exceed the device count"
    );
    for support in coordinator.support(exe, entry).unwrap() {
        assert!(
            support.planned.import_bytes >= support.actual.import_bytes
                && support.planned.events >= support.actual.events
                && support.planned.graphs >= support.actual.graph_instantiations,
            "{support:?}: the planned bound covers the actual"
        );
    }
}

/// SC-005: rank 0 -> rank 1 -> rank 0 with changing input bytes for many generations: every logit
/// equals the same three stages run on one device (identical stage kernels), and after preparation
/// nothing native is created.
///
/// Mutation: enqueue a dependent wait before its producer's event generation (replay the stages
/// consumer first); the consumer consumes the previous generation and the logits differ.
#[test]
fn rank_zero_to_rank_one_to_rank_zero_never_consumes_a_prior_generation_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    let mapped = Dense::new(Family::Qwen2).dims(64, 96, 3).model();
    let tokens: Vec<i32> = (0..24).map(|i| (i * 7 + 2) % 48).collect();
    let steps = decode(&tokens);
    let (want, _) = single_device(PtxDevice::open(0).unwrap(), &mapped, &steps, &[0, 1]);
    assert_non_constant(&want, "three-stage reference");
    let Pipelined {
        logits,
        counters: prepared,
        mut coordinator,
        exe,
        entry,
        ..
    } = pipelined(
        vec![(DeviceId(0), first), (DeviceId(1), second)],
        &mapped,
        &steps[..1],
        &[0, 1],
        &[0, 1, 0],
    );
    let memory_after_prepare = coordinator.stats().memory;
    let mut got = logits;
    for step in &steps[1..] {
        got.push(
            coordinator
                .step(exe, entry, &step.inputs(), &mut NoSync)
                .expect("a warm generation")
                .to_host()
                .expect("logits read")
                .as_f32()
                .expect("f32 logits")
                .to_vec(),
        );
    }
    for (generation, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            got, want,
            "generation {generation}: the same stage kernels agree bit for bit"
        );
    }
    let counters = coordinator.counters();
    assert_eq!(coordinator.stats().timing.cumulative(entry.raw()).steps, 24);
    for (before, after) in prepared.devices.iter().zip(&counters.devices) {
        assert_eq!(
            (
                after.native.graph_instantiations,
                after.native.events,
                after.native.modules
            ),
            (
                before.native.graph_instantiations,
                before.native.events,
                before.native.modules
            ),
            "device {:?}: nothing native is created after preparation",
            after.device
        );
        assert!(after.launches > before.launches);
    }
    let allocations = |memory: &[(
        poot_runtime_common::BufferRole,
        poot_runtime_common::MemoryCounterSnapshot,
    )]| {
        memory
            .iter()
            .map(|(role, snapshot)| (*role, snapshot.allocations))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        allocations(&coordinator.stats().memory),
        allocations(&memory_after_prepare),
        "no buffer is allocated after preparation"
    );
    let device_0 = &counters.devices[0];
    assert_eq!(device_0.phases, 2, "stages 0 and 2 record on device 0");
    assert_eq!(
        device_0.native.graph_instantiations, 2,
        "two native graphs, instantiated once each"
    );
    assert_eq!(device_0.launches, 48, "two phase launches per step");
}

/// A [`PtxDevice`] that fails its `n`th `finish` after opening the capture, so the engine's abort has
/// a real native capture to close.
struct FailingFinish {
    inner: PtxDevice,
    finishes: Rc<Cell<usize>>,
    fail_at: Rc<Cell<Option<usize>>>,
}

impl Device for FailingFinish {
    type Buffer = <PtxDevice as Device>::Buffer;
    type Kernel = <PtxDevice as Device>::Kernel;
    type Recording = <PtxDevice as Device>::Recording;
    type Error = PtxGpuError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        self.inner.memory_topology()
    }

    fn peering() -> Option<Peering<Self>> {
        Some(Peering::collectives())
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        self.inner.copy_mechanism()
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        self.inner.target()
    }

    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.inner.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.inner.free_memory_bytes()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: poot_target::BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, PtxGpuError> {
        self.inner.allocate(role, storage, elems)
    }

    fn view(
        &self,
        buffer: &Self::Buffer,
        storage: poot_target::BufferStorage,
    ) -> Result<Self::Buffer, Self::Error> {
        self.inner.view(buffer, storage)
    }
    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        self.inner.buffer_elems(buffer)
    }
    fn load_kernel(
        &mut self,
        key: &str,
        kernel: poot_codegen::CompiledKernel,
    ) -> Result<Self::Kernel, PtxGpuError> {
        self.inner.load_kernel(key, kernel)
    }

    fn begin(&mut self) -> Result<(), PtxGpuError> {
        self.inner.begin()
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), PtxGpuError> {
        let inputs: Vec<poot_executor::Arg<'_, PtxDevice>> = d
            .inputs
            .iter()
            .map(|arg| poot_executor::Arg {
                buffer: arg.buffer,
                offset: 0,
                elems: arg.elems,
            })
            .collect();
        self.inner.dispatch(DeviceDispatch {
            kernel: d.kernel,
            inputs: &inputs,
            output: poot_executor::Arg {
                buffer: d.output.buffer,
                offset: 0,
                elems: d.output.elems,
            },
            launch: d.launch,
            work: d.work,
        })
    }

    fn copy(
        &mut self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &Self::Buffer,
    ) -> Result<(), PtxGpuError> {
        self.inner.copy(src, src_offset, dst)
    }

    fn finish(&mut self) -> Result<Self::Recording, PtxGpuError> {
        let finishes = self.finishes.get() + 1;
        self.finishes.set(finishes);
        if self.fail_at.get() == Some(finishes) {
            // The capture is still open: the engine's abort must close it natively.
            return Err(poot_ptx_runtime::PtxError::CudaUnavailable {
                loader: "injected finish failure".into(),
            }
            .into());
        }
        self.inner.finish()
    }

    fn begin_step(&mut self) -> Result<(), PtxGpuError> {
        self.inner.begin_step()
    }

    fn replay(&mut self, recording: &Self::Recording) -> Result<(), PtxGpuError> {
        self.inner.replay(recording)
    }

    fn write_with(
        &mut self,
        dst: &Self::Buffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), PtxGpuError> {
        self.inner.write_with(dst, offset, len, fill)
    }

    fn read(&mut self, src: &Self::Buffer, out: &mut [u8]) -> Result<(), PtxGpuError> {
        self.inner.read(src, out)
    }

    fn synchronize(&mut self) -> Result<(), PtxGpuError> {
        self.inner.synchronize()
    }

    fn device_time(&self) -> DeviceTime {
        self.inner.device_time()
    }

    fn blocked_time(&self) -> Option<std::time::Duration> {
        self.inner.blocked_time()
    }

    fn measures_device_time(&self) -> bool {
        self.inner.measures_device_time()
    }

    fn abort(&mut self) -> Result<(), PtxGpuError> {
        self.inner.abort()
    }
}

impl Collectives for FailingFinish {
    type Event = <PtxDevice as Collectives>::Event;

    fn native_counters(&self) -> NativeCounters {
        self.inner.native_counters()
    }

    fn support_bound(&self) -> SupportBound {
        self.inner.support_bound()
    }

    fn open_route(&mut self, peer: &Self) -> Result<(), PtxGpuError> {
        self.inner.open_route(&peer.inner)
    }

    fn create_event(&mut self) -> Result<Self::Event, PtxGpuError> {
        self.inner.create_event()
    }

    fn record_event(&mut self, event: &Self::Event) -> Result<(), PtxGpuError> {
        self.inner.record_event(event)
    }

    fn wait_event(&mut self, event: &Self::Event) -> Result<(), PtxGpuError> {
        self.inner.wait_event(event)
    }

    fn peer_copy(
        &mut self,
        src: &Self::Buffer,
        dst: &Self::Buffer,
        bytes: usize,
    ) -> Result<(), PtxGpuError> {
        self.inner.peer_copy(src, dst, bytes)
    }
}

/// SC-006: a capture that fails on the later rank aborts every open capture, publishes no partial
/// recording set, and the next valid step on the same coordinator records and runs, with logits equal
/// to a coordinator that never failed.
///
/// Mutation: leave the capture open when the engine aborts (skip `PtxDevice::abort`'s
/// `abort_capture`), or publish rank 0's recordings before rank 1's succeed; the retried step is
/// refused with a capture still open or records a stage twice.
#[test]
fn a_capture_failure_on_the_later_rank_aborts_cleanly_and_the_retry_runs_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    let mapped = Dense::new(Family::Qwen2).model();
    let steps = decode(&TOKENS[..3]);
    let (want, want_class) = single_device(PtxDevice::open(0).unwrap(), &mapped, &steps, &[0]);

    let fail_at = Rc::new(Cell::new(Some(1)));
    let wrap = |inner: PtxDevice| FailingFinish {
        inner,
        finishes: Rc::new(Cell::new(0)),
        fail_at: Rc::new(Cell::new(None)),
    };
    let first = wrap(first);
    let mut second = wrap(second);
    second.fail_at = Rc::clone(&fail_at);

    let set = targets(first.target(), second.target());
    let mut coordinator = coordinator_over(vec![(DeviceId(0), first), (DeviceId(1), second)]);
    let exe = coordinator
        .load_weights(Arc::clone(&mapped.store), Arc::clone(&mapped.map), None)
        .unwrap();
    let g = trace(&*mapped.model, &mapped.map, 1, CAPACITY);
    let program = compile(
        &g,
        &set,
        DevicePlacement::Pipeline {
            after_layers: vec![0],
            devices: vec![DeviceId(0), DeviceId(1)],
        },
    );
    let entry = coordinator.add_entry(exe, &program).unwrap();
    let error = match coordinator.step(exe, entry, &steps[0].inputs(), &mut NoSync) {
        Err(error) => error,
        Ok(_) => panic!("the injected failure on rank 1's first recording must fail the step"),
    };
    assert!(matches!(error, ExecError::Device(_)), "{error:?}");
    assert_eq!(
        coordinator.stats().recordings,
        0,
        "no partial recording set was published"
    );
    assert_eq!(coordinator.counters().devices[0].sessions, 0);

    fail_at.set(None);
    let tolerance = want_class.max(program.numerics_class()).tolerance();
    for (index, step) in steps.iter().enumerate() {
        let got = coordinator
            .step(exe, entry, &step.inputs(), &mut NoSync)
            .unwrap_or_else(|error| panic!("retry step {index}: {error}"))
            .to_host()
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();
        assert_close_scaled(
            &got,
            &want[index],
            tolerance,
            &format!("retry step {index}"),
        );
    }
    let recorded: Vec<(u64, u64)> = coordinator
        .stats()
        .stages
        .iter()
        .map(|stage| (stage.recordings, stage.replays))
        .collect();
    assert_eq!(
        recorded,
        vec![(1, 3); 2],
        "each stage recorded once after the retry"
    );
}

const PEER_PATTERN_BYTES: usize = 256;

fn peer_pattern() -> Vec<u8> {
    (0..PEER_PATTERN_BYTES as u32)
        .map(|i| (i * 7 + 3) as u8)
        .collect()
}

/// Enable device 1's memory to device 0, record a peer copy of a patterned device-0 buffer into a zeroed
/// device-1 buffer in a capture, launch it, order device 1 after it with an event and read the destination
/// back. The refusal of `enable_peer_access` is the caller's to judge.
fn peer_copy_through_a_graph(
    first: &PtxDevice,
    second: &PtxDevice,
) -> Result<Vec<u8>, poot_ptx_runtime::PtxError> {
    let (zero, one) = (first.context(), second.context());
    let storage = poot_target::BufferStorage::f32();
    let source = zero
        .alloc_storage(poot_runtime_common::BufferRole::Activation, storage, 64)
        .unwrap();
    let destination = one
        .alloc_storage(poot_runtime_common::BufferRole::Staging, storage, 64)
        .unwrap();
    let pattern = peer_pattern();
    zero.write_with(&source, 0, PEER_PATTERN_BYTES, &mut |range, out| {
        out.copy_from_slice(&pattern[range]);
    })
    .unwrap();
    zero.synchronize().unwrap();
    one.synchronize().unwrap();

    zero.enable_peer_access(one)?;
    let event = zero.create_sync_event().unwrap();
    zero.begin_capture().unwrap();
    zero.copy_to_peer(&source, &destination, PEER_PATTERN_BYTES)
        .unwrap();
    let graph = zero.end_capture().unwrap();
    zero.launch_timed(&graph).unwrap();
    zero.record_sync_event(&event).unwrap();
    one.wait_sync_event(&event).unwrap();
    one.synchronize().unwrap();

    let mut got = vec![0u8; PEER_PATTERN_BYTES];
    one.read_bytes(&destination, &mut got).unwrap();
    Ok(got)
}

/// The primitive under every transfer row: a peer copy recorded in a capture on device 0 delivers
/// exactly the bytes of a device-0 buffer into a device-1 buffer when the graph launches, and a stream
/// event orders device 1's next work after it. A pair whose link cannot deliver (the refusal of
/// `enable_peer_access`) fails here with that refusal, not with zeros.
///
/// Mutation: record the copy against the wrong buffer pair (swap `src` and `dst`); device 1's
/// buffer stays zero.
#[test]
fn a_peer_copy_in_a_graph_delivers_its_bytes_and_an_event_orders_the_peer_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    let got = peer_copy_through_a_graph(&first, &second).unwrap();
    assert_eq!(
        got,
        peer_pattern(),
        "the peer copy delivered the source bytes"
    );
}

/// POOT-1497: `enable_peer_access` admits a pair only if a copy through the enabled link delivers. On a
/// PCIe pair behind a virtualized root complex (2x A40) the driver reports and accepts peer access while
/// the direct copy leaves the destination zero; the runtime must refuse that pair with
/// `PeerCopyUndelivered` rather than let a captured peer copy silently deliver zeros. Either outcome
/// passes (a working link delivers its bytes, a dead one is refused by name); zeros never do.
///
/// Mutation: in `PtxContext::enable_peer_access`, skip `check_peer_delivery`; on the A40 pair this row
/// reads all zeros instead of seeing the refusal.
#[test]
fn a_link_that_cannot_deliver_is_refused_by_name_never_admitted_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    match peer_copy_through_a_graph(&first, &second) {
        Ok(got) => assert_eq!(
            got,
            peer_pattern(),
            "peer access was admitted but the copy through it delivered other bytes"
        ),
        Err(poot_ptx_runtime::PtxError::PeerCopyUndelivered { from, to }) => {
            eprintln!("link {from} -> {to} refused by name: PeerCopyUndelivered");
        }
        Err(other) => panic!("unexpected refusal: {other}"),
    }
}

/// POOT-1124 (POOT-1113): the split-KV decode attention in each stage of a two-device layer pipeline.
/// Layer 0 attends on GPU 0 and layer 1 on GPU 1, each over a 1024-key cache of one key/value head with the
/// live length `Slot::Pos` bounds; layer 0's output crosses the cut as a peer copy and layer 1 adds it to its
/// own. Each stage must plan the split schedule (two launches, one scratch) on its own device's caps, and
/// every step of the live lengths 1024, 5, 400, 1, 1024 must equal the CPU oracle's sum of the two layers.
///
/// Mutation: in `poot-kernelgen`'s `attention_combine_body`, skip the numerator term of split 0 in the combine; the
/// first step goes red. Publish `grid.splits` instead of `active` from split 0 in `emit_merge_batch`
/// (`attention/clustered.rs`); the length-5 step goes red.
/// Deliver zero bytes at the stage boundary (`peer_copy` of `bytes.min(0)`); the first step goes red.
#[test]
fn split_kv_decode_in_each_stage_of_a_two_device_pipeline_matches_the_oracle_on_ptx() {
    let Some((first, second)) = open_two() else {
        return;
    };
    let ids = [DeviceId(0), DeviceId(1)];
    let set = targets(first.target(), second.target());
    let mut coordinator = coordinator_over(vec![(ids[0], first), (ids[1], second)]);
    poot_executor_parity::attention::assert_split_kv_pipeline_matches_the_oracle(
        &mut coordinator,
        &set,
        ids,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Model-free twin of the long-run rows on a device-less box: the fixture traced over
/// [`CAPACITY`] declares its `Pos` slot `[0, CAPACITY)`, and every position the 24-step
/// run drives is inside it, so the device rows exercise the programs, not the bind rejection.
///
/// Mutation: `CAPACITY = 8` (the old shared capacity); `decode` refuses the run with "N steps exceed
/// the traced capacity 8" (with that guard removed, the range check names position 8).
#[test]
fn the_long_run_stays_inside_the_traced_position_range() {
    let mapped = Dense::new(Family::Qwen2).dims(64, 96, 3).model();
    let g = trace(&*mapped.model, &mapped.map, 1, CAPACITY);
    let pos = g
        .slots()
        .iter()
        .find(|(_, slot)| *slot == Slot::Pos)
        .map(|(id, _)| g.meta(*id).range())
        .expect("a decode trace has a Pos slot")
        .expect("the production tracer declares the Pos range");
    assert_eq!(pos, IndexRange::below(CAPACITY).unwrap());
    for step in &decode(&(0..24).map(|i| (i * 7 + 2) % 48).collect::<Vec<_>>()) {
        let last = step.start + step.ids.len() - 1;
        assert!(
            pos.contains(last as i32),
            "position {last} is outside the declared Pos range {pos:?}"
        );
    }
}
