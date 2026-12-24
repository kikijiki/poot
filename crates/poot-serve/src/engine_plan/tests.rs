//! The engine plan over a real model and the real planner, with only the device faked. The model is
//! the tiny deepseek2 GGUF the other rows load; the executor is `Engine` over a counting device whose
//! target, budget and allocation behaviour a row scripts. Rows read the plan, the typed errors and the
//! counters, never a token.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use poot_codegen::CompiledKernel;
use poot_executor::{
    Collectives, Coordinator, CoordinatorDevice, Device, DeviceDispatch, DeviceTime, Engine,
    EntryId, ExecError, ExecutableId, Executor, ExecutorStats, HostSync, NativeCounters, Peering,
    StateScope, StepInputs, StepOutputs, SupportBound,
};
use poot_graph_plan::{
    Capability, Target, multi_device::ResidencyPlan, staged::StagedProgram, staged::TargetSet,
};
use poot_llm::driver::{BackendChoice, DraftPolicy, ModelHandle, WidthSplit};
use poot_quant::weights::WeightStore;
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::{AmdArch, Backend, DeviceCaps, StepWidths, TargetId};
use poot_weights::WeightMap;

use super::*;
use clap::Parser;

mod exported_metrics;
mod on_the_loop;

use crate::admin::LoraAdminPolicy;
use crate::batch::engine::DriverEngine;
use crate::config::{ServeConfig, TelemetryConfig};
use crate::http::handle;
use crate::tests::{load_handle, test_metrics, write_tiny_gguf};
use poot_graph_plan::test_support::gpu_caps_mut;
use poot_llm::driver::capacity::{CapacityRefusal, FitError, Observation};
use poot_llm::driver::error::InvalidOptions;

/// The production budget reader (`device_budget`) over a group whose devices hold exactly
/// `capacity[rank]` bytes: the synthetic per-device budget of the admission rows below.
fn build_group_with_capacity(
    args: &EngineArgs,
    handle: &Arc<ModelHandle>,
    loaded: &Arc<Mutex<HashSet<u64>>>,
    inflate: [u64; 2],
    capacity: [u64; 2],
    health: &EngineHealth,
) -> Result<Started, StartupError> {
    build_group(
        args,
        handle,
        group_of(loaded, inflate, capacity.map(Some)),
        device_budget,
        health,
    )
}

/// The two placements the admission rows run, each with the checkpoint it can divide and the bytes its
/// smallest candidate needs on each rank, from the planner on its own.
fn placed_cases() -> Vec<(&'static str, EngineArgs, Arc<ModelHandle>, [u64; 2])> {
    let pipeline_handle = fixture_model();
    let pipeline_args = group_args(pipeline_over_two());
    let pipeline_needs = smallest_candidate_bytes(
        &pipeline_handle,
        &pipeline_args,
        Placement::Pipeline {
            after_layers: vec![0],
        },
    );
    let tensor_handle = dense_model();
    let tensor_args = group_args(tensor_over_two());
    let tensor_needs = smallest_candidate_bytes(
        &tensor_handle,
        &tensor_args,
        Placement::Tensor {
            rule: ShardRule::Megatron,
        },
    );
    vec![
        ("pipeline", pipeline_args, pipeline_handle, pipeline_needs),
        ("tensor", tensor_args, tensor_handle, tensor_needs),
    ]
}

/// A group whose devices hold exactly the smallest candidate's bytes (and the production reserve) is
/// admitted, per placement, through the production budget reader: the smallest candidate is chosen after
/// every larger one is refused, each rank's published plan equals its own planned bytes, and the live
/// counters after prepare sit at the plan on each rank.
///
/// Mutation: read every device's budget as the sum of the devices' free memory (`device_budget`), or
/// observe only the first device (`fit_and_prepare`'s `Observation::of`): the exact figures no longer
/// hold per rank, the group is refused or the fit chooses a larger candidate, and this row goes red.
#[test]
fn an_exact_per_device_capacity_admits_each_placement_at_its_smallest_candidate() {
    for (label, args, handle, needs) in placed_cases() {
        let domain = candidates(&handle, &args);
        let smallest = *domain.last().expect("a domain");
        assert!(
            needs.iter().all(|&bytes| bytes > 0),
            "{label}: each rank owns bytes: {needs:?}"
        );
        let health = EngineHealth::starting();
        let loaded = Arc::new(Mutex::new(HashSet::new()));
        let capacity = needs.map(|bytes| bytes + SUPPORT_RESERVE_BYTES);
        let started = build_group_with_capacity(&args, &handle, &loaded, [0, 0], capacity, &health)
            .unwrap_or_else(|error| panic!("{label}: the exact capacity is refused: {error}"));
        let Workload::Generate { rows, max_seq } = started.plan.workload else {
            panic!("a generative model plans generation");
        };
        assert_eq!(
            (rows, max_seq),
            (smallest.rows, smallest.max_seq),
            "{label}: every larger candidate was refused and the smallest fits"
        );
        for (index, device) in started.plan.budget.devices.iter().enumerate() {
            assert_eq!(device.planned_bytes, needs[index], "{label}: {device:?}");
            assert_eq!(
                device.available_bytes,
                Some(needs[index]),
                "{label}: the budget after prepare is the exact capacity less the reserve"
            );
        }
        assert!(matches!(health.state(), EngineState::Serving { .. }));
        // The prepared counters sit at the plan on each rank: nothing was allocated beyond it.
        let live = started.driver.live_device_bytes();
        for (index, (device, roles)) in live.iter().enumerate() {
            let held: u64 = roles.iter().map(|&(_, bytes)| bytes).sum();
            assert!(
                held <= needs[index],
                "{label}: {device:?} holds {held} live bytes over its plan {}",
                needs[index]
            );
        }
    }
}

/// A group whose rank is one byte short of its own bytes is refused before `Serving`, per placement and
/// whichever rank it is, with the refusal naming that rank: the other rank has room for the whole
/// workload, so the summed capacities would admit it. Nothing is prepared on the devices.
///
/// Mutation: as above; the summed budget admits the plan and the row goes red.
#[test]
fn a_rank_one_byte_short_of_its_own_bytes_is_refused_before_serving_naming_it() {
    for (label, args, handle, needs) in placed_cases() {
        for short in [0usize, 1] {
            let health = EngineHealth::starting();
            let loaded = Arc::new(Mutex::new(HashSet::new()));
            let mut capacity = [u64::MAX / 4; 2];
            capacity[short] = needs[short] + SUPPORT_RESERVE_BYTES - 1;
            let result =
                build_group_with_capacity(&args, &handle, &loaded, [0, 0], capacity, &health);
            let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
                panic!(
                    "{label} rank {short}: expected every candidate refused, got {:?}",
                    result.err()
                );
            };
            assert_eq!(rejected.len(), candidates(&handle, &args).len());
            for rejection in &rejected {
                match &rejection.why {
                    CapacityRefusal::OverBudget {
                        device, available, ..
                    } => {
                        assert_eq!(*device, DeviceId(short as u32), "{label}: {rejection:?}");
                        assert_eq!(*available, needs[short] - 1, "{label}: {rejection:?}");
                    }
                    other => panic!("{label}: expected an over-budget refusal, got {other:?}"),
                }
            }
            assert!(matches!(health.state(), EngineState::Starting));
            assert!(
                loaded.lock().unwrap().is_empty(),
                "{label} rank {short}: nothing was prepared on the devices"
            );
        }
    }
}

/// A tensor rank whose live state is over its own plan is refused before `Serving` and named, whichever
/// rank it is: the other rank sitting at its plan does not hide it.
///
/// Mutation: drop the `verify_prepared` call after prepare (`fit_and_prepare`): the group starts over a
/// rank holding more than it planned and this row goes red.
#[test]
fn a_tensor_rank_whose_live_state_exceeds_its_plan_is_refused_and_named() {
    let handle = dense_model();
    for (inflate, rank) in [([1 << 20, 0], DeviceId(0)), ([0, 1 << 20], DeviceId(1))] {
        let health = EngineHealth::starting();
        let loaded = Arc::new(Mutex::new(HashSet::new()));
        let result = build_group(
            &group_args(tensor_over_two()),
            &handle,
            group_inflating(&loaded, inflate),
            |_| known_pair(u64::MAX / 2, u64::MAX / 2),
            &health,
        );
        let Err(StartupError::Admission(CapacityRefusal::Underestimated { device, role, .. })) =
            result
        else {
            panic!("expected the underestimate refusal, got {:?}", result.err());
        };
        assert_eq!(
            (device, role),
            (rank, BufferRole::State),
            "inflate {inflate:?}"
        );
        assert!(matches!(health.state(), EngineState::Starting));
    }
}

#[derive(Debug, thiserror::Error)]
#[error("fixture device error")]
struct FixtureError;

/// A device that counts what the engine allocates on it, like a runtime's own counters, and keeps every
/// buffer live for its life. `SIDE` makes two of them two device kinds, which no peer copy joins.
struct FixtureDevice<const SIDE: u8 = 0> {
    target: Target,
    memory: MemoryCounters,
    /// Extra bytes charged to the `State` role per allocation, for a runtime that holds more than the
    /// plan counted.
    inflate_state: u64,
    /// When set, the identity (a hash of the whole handle: entry point, code, argument schema) of every
    /// kernel the engine loads - an observation of the kernels made independently of any kernel cache key.
    loaded_kernels: Option<Arc<Mutex<HashSet<u64>>>>,
    /// What the runtime reports as free now, independent of the target's open-time figure.
    free_bytes: Option<u64>,
    /// When set, the device holds this many bytes in all and reports the rest as free, so its free
    /// figure falls as the engine allocates, as a real runtime's does.
    capacity_bytes: Option<u64>,
    /// When set, what `host_free_memory_bytes` answers on each call; `None` answers an ample `1 << 40`.
    host_free: Option<Arc<dyn Fn() -> Option<u64> + Send + Sync>>,
    /// When set, `free_memory_bytes` reports `host_free_memory_bytes` less the 8 GiB host reserve, like an APU.
    unified_host_floor: bool,
    /// When set, every readback answers a greedy pick record, `(token 1, no non-finite logit)`, per row:
    /// what a row that serves requests over this device reads. Off, a readback is left as it was.
    answers_picks: bool,
}

impl<const SIDE: u8> Device for FixtureDevice<SIDE> {
    type Buffer = ();
    type Kernel = ();
    type Recording = ();
    type Error = FixtureError;

    /// A `Host` device, which states the size of the host's memory as a runtime does: far more than these
    /// models hold, so the rows' device budgets are what bind.
    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
            .on_host_of(poot_target::Queried::Known(1 << 40))
    }

    fn peering() -> Option<Peering<Self>> {
        Some(Peering::collectives())
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        self.target
    }
    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }
    fn free_memory_bytes(&self) -> Option<u64> {
        if self.unified_host_floor {
            return self
                .host_free_memory_bytes()
                .map(|avail| avail.saturating_sub(8 << 30));
        }
        match self.capacity_bytes {
            Some(capacity) => Some(capacity.saturating_sub(self.memory.total_live_bytes())),
            None => self.free_bytes,
        }
    }
    fn host_free_memory_bytes(&self) -> Option<u64> {
        match &self.host_free {
            Some(observe) => observe(),
            None => Some(1 << 40),
        }
    }
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: poot_target::BufferStorage,
        elems: usize,
    ) -> Result<(), FixtureError> {
        let mut bytes = (elems * storage.element().byte_width()) as u64;
        if role == BufferRole::State {
            bytes += self.inflate_state;
        }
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

    fn load_kernel(&mut self, _key: &str, kernel: CompiledKernel) -> Result<(), FixtureError> {
        if let Some(loaded) = &self.loaded_kernels {
            let mut hasher = std::hash::DefaultHasher::new();
            std::hash::Hash::hash(&format!("{kernel:?}"), &mut hasher);
            loaded
                .lock()
                .expect("loaded kernels")
                .insert(std::hash::Hasher::finish(&hasher));
        }
        Ok(())
    }
    fn begin(&mut self) -> Result<(), FixtureError> {
        Ok(())
    }
    fn dispatch(&mut self, _dispatch: DeviceDispatch<'_, Self>) -> Result<(), FixtureError> {
        Ok(())
    }
    fn copy(&mut self, _src: &(), _src_offset: u64, _dst: &()) -> Result<(), FixtureError> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), FixtureError> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), FixtureError> {
        Ok(())
    }
    fn write_with(
        &mut self,
        _dst: &(),
        _offset: usize,
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), FixtureError> {
        Ok(())
    }
    fn read(&mut self, _src: &(), out: &mut [u8]) -> Result<(), FixtureError> {
        if self.answers_picks {
            let logprob_row_bytes = (3 + 2 * crate::api::MAX_LOGPROBS) * 4;
            if out.len() >= logprob_row_bytes && out.len().is_multiple_of(logprob_row_bytes) {
                for row in out.chunks_exact_mut(logprob_row_bytes) {
                    let mut words = row.as_chunks_mut::<4>().0.iter_mut();
                    words.next().unwrap().copy_from_slice(&1.0f32.to_le_bytes());
                    words
                        .next()
                        .unwrap()
                        .copy_from_slice(&(-1.0f32).to_le_bytes());
                    words
                        .next()
                        .unwrap()
                        .copy_from_slice(&(-0.5f32).to_le_bytes());
                    for k in 0..crate::api::MAX_LOGPROBS {
                        words
                            .next()
                            .unwrap()
                            .copy_from_slice(&((k as u32 + 1) as f32).to_le_bytes());
                        words
                            .next()
                            .unwrap()
                            .copy_from_slice(&(-0.5 - k as f32).to_le_bytes());
                    }
                }
            } else {
                for record in out.as_chunks_mut::<8>().0 {
                    record[..4].copy_from_slice(&1i32.to_le_bytes());
                    record[4..].copy_from_slice(&(-1i32).to_le_bytes());
                }
            }
        }
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), FixtureError> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), FixtureError> {
        Ok(())
    }
}

/// The executor's side of a gate: while the gate is armed, a call that passes it announces itself, then
/// waits for one release.
struct Gate {
    armed: Arc<AtomicBool>,
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
    last_compile: Arc<Mutex<Option<Instant>>>,
}

impl Gate {
    fn note_compile(&self) {
        if self.armed.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(2));
            *self.last_compile.lock().expect("compile stamp") = Some(Instant::now());
        }
    }

    fn pass(&self) {
        if self.armed.load(Ordering::SeqCst) {
            // A keeper that is gone releases this call and every later one.
            let _ = self.entered.send(());
            let _ = self.release.recv();
        }
    }
}

/// The row's side of a [`Gate`].
struct GateKeeper {
    armed: Arc<AtomicBool>,
    entered: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
    last_compile: Arc<Mutex<Option<Instant>>>,
}

/// A gate, armed or not, and its keeper.
fn gate(armed: bool) -> (Gate, GateKeeper) {
    let armed = Arc::new(AtomicBool::new(armed));
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let last_compile = Arc::new(Mutex::new(None));
    (
        Gate {
            armed: Arc::clone(&armed),
            entered: entered_tx,
            release: release_rx,
            last_compile: Arc::clone(&last_compile),
        },
        GateKeeper {
            armed,
            entered,
            release,
            last_compile,
        },
    )
}

/// The executor the plan is handed: an `Engine<FixtureDevice>` that counts the entries added and can hold
/// `add_entry` and a step at a gate.
struct Probe {
    inner: Engine<FixtureDevice>,
    /// Entries the real executor was asked to add: nonzero means something was published.
    add_entries: Arc<AtomicUsize>,
    /// Passed by every `add_entry`, before the executor loads the entry.
    add_gate: Option<Gate>,
    /// Passed by every step, before the executor runs it.
    step_gate: Option<Gate>,
}

impl Executor for Probe {
    fn target_set(&self) -> TargetSet {
        self.inner.target_set()
    }
    fn device_options(
        &self,
        limits: poot_graph_plan::CompileLimits,
    ) -> poot_graph_plan::DeviceOptions {
        if let Some(gate) = &self.add_gate {
            gate.note_compile();
        }
        self.inner.device_options(limits)
    }
    fn device_memory(&self) -> Vec<poot_executor::DeviceMemory> {
        self.inner.device_memory()
    }
    fn free_memory_bytes(&self) -> Option<u64> {
        self.inner.free_memory_bytes()
    }
    fn set_hosted_residency(&mut self, residency: poot_executor::HostedResidency) {
        self.inner.set_hosted_residency(residency);
    }
    fn hosted_residency(&self) -> poot_executor::HostedResidency {
        self.inner.hosted_residency()
    }
    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        residency: Option<Arc<ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError> {
        self.inner.load_weights(store, weights, residency)
    }
    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.add_entries.fetch_add(1, Ordering::SeqCst);
        if let Some(gate) = &self.add_gate {
            gate.pass();
        }
        self.inner.add_entry(exe, program)
    }
    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        self.inner.step(exe, entry, inputs, sync)
    }
    fn step_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[poot_executor::ChainStep<'_, '_>],
        feed: &poot_executor::ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<poot_executor::ChainOutputs<'_>, ExecError> {
        self.inner.step_chain(exe, steps, feed, sync)
    }
    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn poot_executor::LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        if let Some(gate) = &self.step_gate {
            gate.pass();
        }
        self.inner.step_late(exe, entry, inputs, late, sync)
    }
    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError> {
        self.inner.reset_state(exe, scope)
    }
    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.inner.write_state_range(exe, name, row, from, values)
    }
    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        self.inner.remove_entry(exe, entry)
    }
    fn stats(&self) -> ExecutorStats {
        self.inner.stats()
    }
    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.inner.unload(exe)
    }
}

fn spirv_target() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
    }
}

fn probe(target: Target, inflate_state: u64) -> (Probe, Arc<AtomicUsize>) {
    probe_reporting(target, inflate_state, Some(u64::MAX / 2))
}

/// A probe whose runtime reports `free_bytes` as free device memory.
fn probe_reporting(
    target: Target,
    inflate_state: u64,
    free_bytes: Option<u64>,
) -> (Probe, Arc<AtomicUsize>) {
    let add_entries = Arc::new(AtomicUsize::new(0));
    let executor = Probe {
        inner: Engine::new(FixtureDevice {
            target,
            memory: MemoryCounters::new(),
            inflate_state,
            loaded_kernels: None,
            free_bytes,
            capacity_bytes: None,
            host_free: None,
            unified_host_floor: false,
            answers_picks: false,
        }),
        add_entries: Arc::clone(&add_entries),
        add_gate: None,
        step_gate: None,
    };
    (executor, add_entries)
}

/// The generation workload at `candidate`'s shapes.
fn generate(candidate: impl std::borrow::Borrow<Candidate>) -> Workload {
    let candidate = candidate.borrow();
    Workload::Generate {
        rows: candidate.rows,
        max_seq: candidate.max_seq,
    }
}

fn fixture_model() -> Arc<ModelHandle> {
    let path = write_tiny_gguf();
    let handle = load_handle(&path);
    let _ = std::fs::remove_file(&path);
    handle
}

/// Requests small enough for the one-model fixture, so a row's domain is a handful of candidates.
fn args(backend: BackendChoice) -> EngineArgs {
    EngineArgs {
        backend,
        placement: PlacementSpec::Single,
        rows: NonZeroUsize::new(4),
        max_seq: NonZeroUsize::new(64).unwrap(),
        prefill_chunk: None,
        draft: DraftPolicy::Off,
        chain: None,
        embeds: false,
        expert_pool: None,
        hosted_residency: poot_executor::HostedResidency::default(),
        kv_dtype: None,
        matmul_precision: None,
        check_ranges: false,
    }
}

/// A budget naming the one device `Known(bytes)` with the production reserve.
fn known(bytes: u64) -> Budget {
    Budget::new().with(
        DeviceId(0),
        poot_llm::driver::capacity::DeviceBudget::Known {
            bytes,
            reserve: SUPPORT_RESERVE_BYTES,
        },
    )
}

/// What an independent real preparation of `candidate` leaves live on a counting device, summed over
/// roles: the byte count a budget row sets its limit from, not read from the planner.
fn live_total(handle: &Arc<ModelHandle>, candidate: &Candidate) -> u64 {
    let (executor, _) = probe(spirv_target(), 0);
    let driver = Driver::new(
        Arc::clone(handle),
        Box::new(executor),
        driver_options(
            handle,
            generate(candidate),
            candidate.prefill_chunk,
            DraftPolicy::Off,
            None,
            None,
        ),
    )
    .expect("driver")
    .with_single_row_prefill();
    let rows = row_buckets(candidate.rows);
    let driver = driver
        .prepare(&shapes_of(candidate, &rows, None))
        .expect("the candidate prepares");
    driver
        .live_role_bytes()
        .iter()
        .map(|&(_, bytes)| bytes)
        .sum()
}

fn candidates(handle: &Arc<ModelHandle>, args: &EngineArgs) -> Vec<Candidate> {
    let granule = if handle.schema().step().is_some() {
        handle.paged_capacity_granule()
    } else {
        NonZeroUsize::MIN
    };
    let max_seq = if handle.schema().step().is_some() {
        align_paged_max_seq(args.max_seq, handle.config().max_positions, granule)
    } else {
        NonZeroUsize::new(args.max_seq.get().min(handle.config().max_positions)).unwrap()
    };
    let workload = Workload::of(handle.schema(), args.rows, max_seq);
    domain(
        workload,
        granule,
        handle.config().prefill_granule,
        args.prefill_chunk,
        None,
    )
}

/// Build the plan over `executor`, recording which backend choices `open` was called with.
fn build_with(
    args: &EngineArgs,
    handle: &Arc<ModelHandle>,
    executor: Probe,
    observe: impl FnMut(&Observation) -> Budget,
    health: &EngineHealth,
) -> (Result<Started, StartupError>, Vec<BackendChoice>) {
    let mut opened = Vec::new();
    let mut executor = Some(executor);
    let started = EnginePlan::build(
        args,
        handle,
        |args| {
            opened.push(args.backend);
            Ok(Opened::One(Box::new(executor.take().expect("opened once"))))
        },
        observe,
        health,
    );
    (started, opened)
}

fn roomy(_: &Observation) -> Budget {
    known(u64::MAX / 2)
}

/// A request through the production `http::handle` for `GET /health`: status line and JSON body.
fn get_health(
    health: &EngineHealth,
    handle_model: &Arc<ModelHandle>,
) -> (String, serde_json::Value) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(20)))
        .expect("bound the read");
    let (server, _) = listener.accept().expect("accept");
    client
        .write_all(b"GET /health HTTP/1.1\r\n\r\n")
        .expect("write request");
    let (served, _queue) = crate::tests::served_over(Arc::clone(handle_model), 1);
    let metrics = test_metrics("health");
    let policy = LoraAdminPolicy::from_configured_key(IpAddr::from([127, 0, 0, 1]), None)
        .expect("loopback policy");
    handle(
        server,
        std::time::Instant::now(),
        &served,
        health,
        &metrics,
        &crate::tests::test_limits(),
        &policy,
    )
    .expect("handled");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("read response");
    let status = response.lines().next().unwrap_or_default().to_string();
    let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
    (status, serde_json::from_str(body).expect("json body"))
}

/// SC-001: `/health` is 503 `starting` while `prepare` runs - held at a gate in the executor - and 200
/// `serving` with the plan's backend and rows after. Mutation: answer the constant 200 `ok`; the 503
/// assertion goes red.
#[test]
fn health_is_503_starting_while_prepare_runs_and_200_serving_after() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let (add_gate, keeper) = gate(true);
    let builder = {
        let (handle, health) = (Arc::clone(&handle), health.clone());
        std::thread::spawn(move || {
            let (mut executor, _) = probe(spirv_target(), 0);
            executor.add_gate = Some(add_gate);
            let (started, _) = build_with(
                &args(BackendChoice::Wgpu),
                &handle,
                executor,
                roomy,
                &health,
            );
            let started = started.expect("the plan builds");
            (started.plan.rows(), started.plan.backend_label())
        })
    };
    keeper
        .entered
        .recv_timeout(Duration::from_secs(60))
        .expect("prepare reached the real executor");
    let (status, body) = get_health(&health, &handle);
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable", "{body}");
    assert_eq!(body["status"], "starting", "{body}");
    // Release the gate for every entry the prepare adds.
    drop(keeper);
    let (rows, label) = builder.join().expect("build thread");
    let (status, body) = get_health(&health, &handle);
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    assert_eq!(body["status"], "serving", "{body}");
    assert_eq!(body["backend"], label, "{body}");
    assert_eq!(body["rows"], rows, "{body}");
    assert!(rows > 0, "a generation plan serves at least one row");
}

/// A target for a ROCm device whose workgroup holds one invocation, below what the model's smallest
/// kernel needs: the planner refuses it on that target, naming the op and the capability.
fn amd_target_missing_workgroup_invocations() -> Target {
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: DeviceCaps {
            max_workgroup_invocations: 1,
            ..DeviceCaps::rocm_default()
        },
    }
}

/// SC-002: `--backend rocm` against a device missing a capability the model needs is
/// `StartupError::Unsupported` carrying the planner's typed `Refusal`: the AmdGcn target, the op and the
/// missing capability. The executor was opened for ROCm, nothing was published, and `health` never left
/// `Starting`. Mutations: resolve `Auto` instead of the flag (the recorded choice differs); flatten the
/// refusal to a string (the variant differs).
#[test]
fn a_rocm_backend_missing_a_capability_fails_with_the_typed_refusal() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let (executor, add_entries) = probe(amd_target_missing_workgroup_invocations(), 0);
    let (result, opened) = build_with(
        &args(BackendChoice::Rocm),
        &handle,
        executor,
        roomy,
        &health,
    );
    assert_eq!(opened, [BackendChoice::Rocm], "the flag decides, not Auto");
    let Err(StartupError::Unsupported { refusal }) = result else {
        panic!("expected the typed refusal, got {:?}", result.err());
    };
    assert!(
        matches!(refusal.target, TargetId::Gpu(Backend::AmdGcn(_))),
        "the refusal names the ROCm target: {refusal:?}"
    );
    assert!(
        matches!(refusal.missing, Capability::KernelResources(_)),
        "and the capability the device lacks: {refusal:?}"
    );
    let _op = &refusal.op;
    assert_eq!(
        add_entries.load(Ordering::SeqCst),
        0,
        "nothing was published"
    );
    assert_eq!(health.state(), EngineState::Starting);
}

/// SC-003: `Auto` is resolved once by `open`, and a model the resolved backend refuses fails startup:
/// the next backend is never tried. Mutation: call `open` again after a refusal; the recorded choices
/// have a second entry.
#[test]
fn a_refusal_on_the_resolved_backend_is_not_retried_elsewhere() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let (executor, _) = probe(amd_target_missing_workgroup_invocations(), 0);
    let (result, opened) = build_with(
        &args(BackendChoice::Auto),
        &handle,
        executor,
        roomy,
        &health,
    );
    assert!(
        matches!(result, Err(StartupError::Unsupported { .. })),
        "{:?}",
        result.err()
    );
    assert_eq!(opened, [BackendChoice::Auto], "one open, no retry");
}

/// SC-004 through the production search: the budget of the k-th candidate's exact live total admits it,
/// one byte less admits the next candidate of the declared domain instead. The limits come from an
/// independent counting device. Mutation: admit by a global figure or an extrapolation instead of the
/// composed footprint and these two limits no longer separate the candidates.
#[test]
fn the_search_admits_the_largest_fitting_candidate_and_refuses_the_next() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let domain = candidates(&handle, &args);
    assert_eq!(
        domain.len(),
        3,
        "the fixture's 64 positions leave only the rows ladder: {domain:?}"
    );
    let totals: Vec<u64> = domain.iter().map(|c| live_total(&handle, c)).collect();
    let k = 1;
    assert!(totals[k] > totals[k + 1], "the domain shrinks: {totals:?}");
    for (limit, expected) in [(totals[k], k), (totals[k] - 1, k + 1)] {
        let (executor, _) = probe(spirv_target(), 0);
        let health = EngineHealth::starting();
        let budget = known(SUPPORT_RESERVE_BYTES + limit);
        let (started, _) = build_with(&args, &handle, executor, |_| budget.clone(), &health);
        let started = started.unwrap_or_else(|error| panic!("limit {limit}: {error}"));
        let Workload::Generate { rows, max_seq } = started.plan.workload else {
            panic!("a generative model plans generation");
        };
        assert_eq!(
            (rows, max_seq),
            (domain[expected].rows, domain[expected].max_seq),
            "limit {limit} admits candidate {expected}"
        );
    }
}

/// POOT-1066: sizing weights instead of loading them changes no number. For every candidate of the domain the
/// planned bytes per role equal what an independent real preparation leaves live (the figures the
/// per-candidate full-load pass produced), and the planner read none of the checkpoint where the real
/// preparation read it.
///
/// Mutation: size a dense weight as `numel` bytes instead of its lane's device elements in
/// `WeightResidency::upload`; the weight role differs from the live one and this row goes red.
#[test]
fn every_candidates_planned_bytes_equal_a_real_preparation_without_reading_weights() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let planner = Planner::new(
        Arc::clone(&handle),
        &probe(spirv_target(), 0).0.target_set(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&probe(spirv_target(), 0).0.target_set()),
    )
    .unwrap()
    .with_single_row_prefill();
    let non_staging = |roles: Vec<(BufferRole, u64)>| -> Vec<(BufferRole, u64)> {
        roles
            .into_iter()
            .filter(|&(role, _)| role != BufferRole::Staging)
            .collect()
    };
    for candidate in candidates(&handle, &args) {
        let rows = row_buckets(candidate.rows);
        let planned = planner
            .plan(
                driver_options(
                    &handle,
                    generate(candidate),
                    candidate.prefill_chunk,
                    DraftPolicy::Off,
                    None,
                    None,
                ),
                &shapes_of(&candidate, &rows, None),
                &[],
            )
            .expect("plans");
        let (executor, _) = probe(spirv_target(), 0);
        let driver = Driver::new(
            Arc::clone(&handle),
            Box::new(executor),
            driver_options(
                &handle,
                generate(candidate),
                candidate.prefill_chunk,
                DraftPolicy::Off,
                None,
                None,
            ),
        )
        .unwrap()
        .with_single_row_prefill();
        let driver = driver.prepare(&shapes_of(&candidate, &rows, None)).unwrap();
        assert_eq!(
            planned.weight_bytes_read, 0,
            "{candidate:?}: planning reads no weights"
        );
        assert!(
            driver.executor_stats().weight_bytes_read > 0,
            "{candidate:?}: a real preparation reads them"
        );
        let mut planned_roles = non_staging(planned.footprint.role_bytes(DeviceId(0)).unwrap());
        let mut live_roles = non_staging(driver.live_role_bytes());
        planned_roles.sort_by_key(|&(role, _)| format!("{role:?}"));
        live_roles.sort_by_key(|&(role, _)| format!("{role:?}"));
        assert_eq!(
            planned_roles, live_roles,
            "{candidate:?}: planned vs live role bytes"
        );
    }
}

/// POOT-1066: the planned footprint of the fixture's whole domain, frozen as literals recorded from the
/// per-candidate full-load planning pass at 79bbd35479 (before weights were sized instead of loaded), so the
/// equality holds against the old numbers and not only against the code that replaced them. Activation moved
/// with the plan, not with the weights: POOT-725 added the I32-to-F32 cast outputs (836616 -> 862664 at four
/// rows) and POOT-1108 folds those casts into the regions around them, so their output buffers (and the
/// intermediates of the chains that now end in the cast) are gone: 827336, below the pre-725 836616.
/// Input fell with POOT-1148: the paged write map is `[rows * tokens]` words instead of one word per pool
/// slot (55224 -> 44952 at four rows). `Meta` moved with POOT-1146: the greedy pick is two dispatches
/// (chunk and combine) with their own metadata words where it was one, 868 -> 980 and 1220 -> 1332 bytes.
/// POOT-1238 states the causal mask by the query positions, so the mask the attention read is no longer an
/// activation: 2091972 -> 1577492 at four rows (1046196 -> 788956 at two, 523308 -> 394748 at one).
/// POOT-1336 groups a prefill step's routed rows by expert, so the grouping (`[2, rows]` words) and the rows gathered
/// into expert order are activations of their own: 1577492 -> 1658772 at four rows (788956 -> 829596 at two,
/// 394748 -> 414908 at one).
/// POOT-1268 prepares five sampling heads in place of the greedy suffix and the logits head (the argmax,
/// a plain draw, the adjusted draw, the guided draw and the guided draw with logprobs), so every entry
/// shape exists five times and the adjusted heads carry the sampler's history pool (`State` grew by 128, 64 and 32 bytes at
/// four, two and one rows: `[sequences, 2, vocabulary]` words).
/// POOT-1403 runs every dense `M > 1` contraction on the shape-generic register-tiled body, whose shape rides in a
/// five-word metadata buffer per dispatch: `Meta` 5264 -> 16464 at four and two
/// rows, 6144 -> 15144 at one. Its indexed (routed-expert) contractions run the same body inside an expert walk, whose
/// metadata adds the tile offset and the expert count to the old segmented body's words: 16464 -> 16884 at four and
/// two rows, 15144 -> 15564 at one.
/// POOT-1423 hosts the fixture's gather-only tables: `Weight` 5344 -> 5216 (128 bytes of table stay in the mapping),
/// `Activation` drops by the gather outputs the arena no longer holds, and `Input` grows by the hosted rows slots
/// (stored rows of the step's tokens, one slot per carrier).
/// POOT-1450 colors every arena value that is not an export into untyped slots of bytes, so the i32 values (ids,
/// positions, the expert grouping) share slots with the f32 values instead of keeping slots of their own:
/// `Activation` 1252436 -> 1155988 at four rows (626428 -> 578148 at two, 313584 -> 289592 at one).
/// POOT-1451 groups the routed rows in the compiler instead of the tracer: a prefill's routed experts read their rows
/// in place, so the sorted copy of the rows and the sorted copy of the result leave the arena: on top of POOT-1450,
/// `Activation` 1155988 -> 1151108, 578148 -> 575708 and 289592 -> 288408 at four, two and one rows.
/// POOT-1461 makes `Narrow` the default `MatmulPrecision`: the narrowed contractions plan their narrowed operand storage in
/// the arena, so `Activation` 1151108 -> 1199540, 575708 -> 602484 and 288408 -> 304340 at four, two and one rows.
/// POOT-1474 drops the range scales of the narrowed contractions (the 1457 row scale and its f32 side outputs), so the
/// scale and scaled-activation values leave the arena: `Activation` 1199540 -> 1151108, 602484 -> 578268 and
/// 304340 -> 292248 at four, two and one rows.
/// POOT-1476 leaves an op exact where a matrix unit does not win: the fixture's wgpu target (one fragment wave) narrows
/// nothing, so no narrowed operand storage is planned and `Activation` is POOT-1451's again: 1151108, 575708 and 288408
/// at four, two and one rows.
/// POOT-1544 forms the router's `StableRank` composite, so the rank's `[rows, E, E]` pairwise workspace leaves the arena:
/// `Activation` 1151108 -> 970628, 575708 -> 485468 and 288408 -> 243288 at four, two and one rows.
/// POOT-1564 plans a reshape of a view as a view and reads the conv window's taps from its parts, so the q/k/v and tap
/// slices and the conv-kernel transposes leave the arena: `Activation` 970628 -> 937428, 485468 -> 468868
/// and 243288 -> 234988 at four, two and one rows.
/// POOT-1576 reads a movement chain's root through the chain's composed layout, so a link under a materialized tail
/// stops materializing: at one row `Activation` 234988 -> 234960 (the four- and two-row peaks are set elsewhere).
/// POOT-1240 moves three rows of this fixture. The paged KV is read through the sequences' block table, a carried
/// `[seqs, capacity / 16]` I32 state instead of a per-step `[rows, capacity]` slot map input: `State` +64, +32 and
/// +16 bytes at four, two and one rows, and `Input` 189100 -> 156060, 117748 -> 102348 and 82072 -> 75492 (the
/// per-entry read maps leave). The gated delta-net decode is the length-1 scan, whose operands are dense: its q/k/v
/// slices are planned in the arena where the decode composition read them as views, so `Activation` 937428 ->
/// 972180, 468868 -> 486244 and 234960 -> 243648.
/// POOT-1257 splits the sampler history's counts into a prompt channel and a generated channel (the presence and
/// frequency penalties read generated tokens only): `[sequences, 3, vocabulary]`, so `State` grew by 64, 32 and 16
/// bytes at four, two and one rows.
/// POOT-1755 promotes non-last reduction transposes to zero-copy views and fuses `keepdim=false` reductions into
/// `FusedRow`, removing materialized reduction intermediates from the arena: `Activation` 972180 -> 910740,
/// 486244 -> 455524 and 243648 -> 228288 at four, two and one rows. Weight-absorbed MLA removes the expanded
/// per-head K and V activations on decode and short chunks: `Activation` 910740 -> 831988, 455524 -> 416628 and
/// 228288 -> 208580. POOT-1392 folds single-row decode reduction prologues into consuming GEMVs,
/// removing the 16-byte single-row intermediate at one row: `Activation` 208580 -> 208564.
/// POOT-1776 fuses multi-token prefill (`M > 1`) shared-activation projections into `SiblingTiled`, dropping `Meta`
/// (`17684 -> 15584` at 4 and 2 rows, `15764 -> 13964` at 1 row) and co-allocating simultaneous sibling outputs
/// on the `max_seq` prefill entry (`Activation` `831988 -> 858852`, `416628 -> 430132`, and `208564 -> 215048`).
/// POOT-1784 fuses multi-layer residual `Add` producers into the following `FusedRow` via `SideOutput`, eliminating
/// intermediate residual buffers (`Activation` `858852 -> 838276`, `430132 -> 419844`, and `215048 -> 209932`; `Meta`
/// `15584 -> 15864` at 4 and 2 rows and `13964 -> 14244` at 1 row).
///
/// Mutation: size a dense weight from `shape[..1]` in `WeightResidency::upload`'s size-only path; `Weight`
/// is no longer 5216 and this row goes red.
#[test]
fn the_planned_footprints_match_the_numbers_the_full_load_pass_produced() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let planner = Planner::new(
        Arc::clone(&handle),
        &probe(spirv_target(), 0).0.target_set(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&probe(spirv_target(), 0).0.target_set()),
    )
    .unwrap()
    .with_single_row_prefill();
    // POOT-1796: single-row multi-token prefill (`with_single_row_prefill`) and power-of-two decode
    // row buckets (`[1, 2, 4]`) keep multi-row `Activation` and `Input` workspace bounded by
    // `max(decode(rows), prefill(1, chunk))` instead of `prefill(rows, chunk)`.
    let golden = [
        (
            4,
            64,
            "Activation=271788 Input=91836 Meta=19348 State=12544 Weight=5216",
        ),
        (
            2,
            64,
            "Activation=230672 Input=83256 Meta=16796 State=6272 Weight=5216",
        ),
        (
            1,
            64,
            "Activation=209932 Input=75492 Meta=14244 State=3136 Weight=5216",
        ),
    ];
    let domain = candidates(&handle, &args);
    assert_eq!(domain.len(), golden.len());
    for (candidate, (rows, max_seq, want)) in domain.iter().zip(golden) {
        assert_eq!(
            (candidate.rows.get(), candidate.max_seq.get()),
            (rows, max_seq)
        );
        let r = row_buckets(candidate.rows);
        let planned = planner
            .plan(
                driver_options(
                    &handle,
                    generate(candidate),
                    candidate.prefill_chunk,
                    DraftPolicy::Off,
                    None,
                    None,
                ),
                &shapes_of(candidate, &r, None),
                &[],
            )
            .unwrap();
        let mut roles: Vec<String> = planned
            .footprint
            .role_bytes(DeviceId(0))
            .unwrap()
            .iter()
            .map(|(role, bytes)| format!("{role:?}={bytes}"))
            .collect();
        roles.sort();
        assert_eq!(roles.join(" "), want, "rows {rows}, max_seq {max_seq}");
    }
}

/// POOT-1066: startup reads the checkpoint once however many candidates it plans. The budget admits only the
/// last candidate of the domain, so the search plans every earlier one and refuses it; planning reads no
/// weight bytes, and the published driver's reads equal one independent real preparation's.
///
/// Mutation: make `PlanningDevice::weight_upload` return `WeightUpload::Bytes` (reload per candidate); the
/// plan reports the planning reads and this row goes red.
#[test]
fn startup_reads_the_weights_once_however_many_candidates_it_plans() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let domain = candidates(&handle, &args);
    let last = domain.len() - 1;
    assert!(
        last >= 2,
        "the search must plan several candidates: {domain:?}"
    );
    let reference_reads = {
        let (executor, _) = probe(spirv_target(), 0);
        let chosen = domain[last];
        let driver = Driver::new(
            Arc::clone(&handle),
            Box::new(executor),
            driver_options(
                &handle,
                generate(chosen),
                chosen.prefill_chunk,
                DraftPolicy::Off,
                None,
                None,
            ),
        )
        .expect("driver")
        .with_single_row_prefill();
        let rows = row_buckets(chosen.rows);
        let driver = driver
            .prepare(&shapes_of(&chosen, &rows, None))
            .expect("the candidate prepares");
        driver.executor_stats().weight_bytes_read
    };
    assert!(
        reference_reads > 0,
        "a real preparation reads the checkpoint"
    );
    let (executor, _) = probe(spirv_target(), 0);
    let budget = known(SUPPORT_RESERVE_BYTES + live_total(&handle, &domain[last]));
    let health = EngineHealth::starting();
    let (started, _) = build_with(&args, &handle, executor, |_| budget.clone(), &health);
    let started = started.expect("the last candidate fits");
    let Workload::Generate { rows, max_seq } = started.plan.workload else {
        panic!("a generative model plans generation");
    };
    assert_eq!(
        (rows, max_seq),
        (domain[last].rows, domain[last].max_seq),
        "every earlier candidate was planned and refused"
    );
    assert_eq!(started.plan.budget.planning_weight_bytes_read, 0);
    assert_eq!(
        started.driver.executor_stats().weight_bytes_read,
        reference_reads,
        "the published driver read the checkpoint once"
    );
}

/// The kernels (by handle identity, independent of any cache key) an independent real preparation of
/// `candidate` loads on a recording device.
fn loaded_kernels(handle: &Arc<ModelHandle>, candidate: &Candidate) -> HashSet<u64> {
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let executor = Engine::new(FixtureDevice::<0> {
        target: spirv_target(),
        memory: MemoryCounters::new(),
        inflate_state: 0,
        free_bytes: None,
        capacity_bytes: None,
        host_free: None,
        unified_host_floor: false,
        answers_picks: false,
        loaded_kernels: Some(Arc::clone(&loaded)),
    });
    let driver = Driver::new(
        Arc::clone(handle),
        Box::new(executor),
        driver_options(
            handle,
            generate(candidate),
            candidate.prefill_chunk,
            DraftPolicy::Off,
            None,
            None,
        ),
    )
    .expect("driver")
    .with_single_row_prefill();
    let rows = row_buckets(candidate.rows);
    let driver = driver
        .prepare(&shapes_of(candidate, &rows, None))
        .expect("the candidate prepares");
    drop(driver);
    Arc::try_unwrap(loaded)
        .expect("the driver and its device are dropped")
        .into_inner()
        .expect("loaded kernels")
}

/// POOT-1068: one planner resolves each distinct kernel exactly once across the candidates it plans, and
/// sharing changes no plan. The kernel sets come from independent real preparations (what each candidate's
/// engine loads), not from the shared table. A fresh planner resolves exactly its candidate's kernels; the
/// shared planner resolves exactly the kernels no earlier candidate had (so a candidate that differs in a
/// body-affecting dimension resolves its own extra kernels, and a collapsed key resolves too few); the
/// totals are the sum and the union; planning the domain again resolves nothing.
///
/// Mutations: build the `SharedKernels` per `Planner::plan` call (shared total == fresh sum); key the table
/// by the constant 0 or by `fingerprint & 0xF` in `KernelTable::kernel` (shared total < the union).
#[test]
fn a_planner_resolves_each_distinct_kernel_once_across_candidates() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let targets = probe(spirv_target(), 0).0.target_set();
    let new_planner = || {
        Planner::new(
            Arc::clone(&handle),
            &targets,
            Placement::Single,
            poot_graph_plan::DeviceOptions::none_for(&targets),
        )
        .unwrap()
        .with_single_row_prefill()
    };
    let plan = |planner: &Planner, candidate: &Candidate| {
        let rows = row_buckets(candidate.rows);
        planner
            .plan(
                driver_options(
                    &handle,
                    generate(candidate),
                    candidate.prefill_chunk,
                    DraftPolicy::Off,
                    None,
                    None,
                ),
                &shapes_of(candidate, &rows, None),
                &[],
            )
            .expect("plans")
    };
    let domain = candidates(&handle, &args);
    assert!(domain.len() >= 3, "the pass must plan several candidates");
    let shared = new_planner();
    let mut seen = HashSet::new();
    let (mut shared_total, mut fresh_total) = (0, 0);
    let (mut some_extra, mut some_reused) = (false, false);
    for candidate in &domain {
        let kernels = loaded_kernels(&handle, candidate);
        let new = kernels.difference(&seen).count() as u64;
        let with_shared = plan(&shared, candidate);
        let with_fresh = plan(&new_planner(), candidate);
        assert_eq!(with_shared.footprint, with_fresh.footprint, "{candidate:?}");
        assert_eq!(with_shared.residue, with_fresh.residue, "{candidate:?}");
        assert_eq!(
            with_fresh.kernels_resolved,
            kernels.len() as u64,
            "{candidate:?}: a fresh planner resolves its candidate's kernels"
        );
        assert_eq!(
            with_shared.kernels_resolved, new,
            "{candidate:?}: the shared planner resolves only the kernels no earlier candidate had"
        );
        some_extra |= !seen.is_empty() && new > 0;
        some_reused |= new < kernels.len() as u64;
        seen.extend(kernels);
        shared_total += with_shared.kernels_resolved;
        fresh_total += with_fresh.kernels_resolved;
    }
    assert!(
        some_extra,
        "a later candidate must need kernels the earlier ones did not"
    );
    assert!(some_reused, "a later candidate must reuse earlier kernels");
    assert_eq!(shared_total, seen.len() as u64, "each distinct kernel once");
    assert!(fresh_total > shared_total);
    for candidate in &domain {
        assert_eq!(
            plan(&shared, candidate).kernels_resolved,
            0,
            "{candidate:?}: every kernel was already resolved"
        );
    }
}

/// POOT-1068: the startup fit reports exactly the distinct kernels of the candidates it planned. The budget
/// admits only the last candidate, so every earlier one is planned too.
///
/// Mutations: as above; the reported count differs from the independently observed union.
#[test]
fn startup_resolves_each_distinct_kernel_once_however_many_candidates_it_plans() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let domain = candidates(&handle, &args);
    let distinct: HashSet<u64> = domain
        .iter()
        .flat_map(|candidate| loaded_kernels(&handle, candidate))
        .collect();
    let last = domain.len() - 1;
    let (executor, _) = probe(spirv_target(), 0);
    let budget = known(SUPPORT_RESERVE_BYTES + live_total(&handle, &domain[last]));
    let (started, _) = build_with(
        &args,
        &handle,
        executor,
        |_| budget.clone(),
        &EngineHealth::starting(),
    );
    let started = started.expect("the last candidate fits");
    assert_eq!(
        started.plan.budget.planning_kernels_resolved,
        distinct.len() as u64
    );
}

/// SC-004: an unknown budget is a typed refusal of every candidate, never infinity.
#[test]
fn an_unknown_budget_refuses_every_candidate() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let (executor, add_entries) = probe(spirv_target(), 0);
    let unknown = Budget::new().with(
        DeviceId(0),
        poot_llm::driver::capacity::DeviceBudget::Unknown,
    );
    let (result, _) = build_with(
        &args,
        &handle,
        executor,
        |_| unknown.clone(),
        &EngineHealth::starting(),
    );
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
        panic!("expected every candidate refused, got {:?}", result.err());
    };
    assert_eq!(rejected.len(), candidates(&handle, &args).len());
    assert!(
        rejected
            .iter()
            .all(|r| matches!(r.why, CapacityRefusal::UnknownBudget { .. }))
    );
    assert_eq!(
        add_entries.load(Ordering::SeqCst),
        0,
        "no rejected candidate was published"
    );
}

/// SC-006: the budget changes between discovery and admission. The open-time observation would admit
/// the first candidate; the fresh one admits only the k-th, and only the k-th is prepared on the real
/// executor (no rejected executable is published). Mutations: admit against the open-time observation
/// (the first candidate is chosen); prepare the real executor before admission (the entry count
/// exceeds the chosen candidate's).
#[test]
fn admission_uses_the_fresh_budget_and_publishes_only_the_chosen_candidate() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let domain = candidates(&handle, &args);
    let totals: Vec<u64> = domain.iter().map(|c| live_total(&handle, c)).collect();
    let k = 2;
    let (reference, reference_entries) = probe(spirv_target(), 0);
    {
        let driver = Driver::new(
            Arc::clone(&handle),
            Box::new(reference),
            driver_options(
                &handle,
                generate(domain[k]),
                domain[k].prefill_chunk,
                DraftPolicy::Off,
                None,
                None,
            ),
        )
        .expect("driver")
        .with_single_row_prefill();
        let rows = row_buckets(domain[k].rows);
        let _prepared = driver
            .prepare(&shapes_of(&domain[k], &rows, None))
            .expect("prepares");
    }
    let chosen_entries = reference_entries.load(Ordering::SeqCst);
    let (executor, add_entries) = probe(spirv_target(), 0);
    let mut calls = 0;
    let (started, _) = build_with(
        &args,
        &handle,
        executor,
        |_| {
            calls += 1;
            if calls == 1 {
                known(u64::MAX / 2) // discovery: room for everything
            } else {
                known(SUPPORT_RESERVE_BYTES + totals[k]) // now: room for the k-th
            }
        },
        &EngineHealth::starting(),
    );
    let started = started.expect("the k-th candidate fits the fresh budget");
    let Workload::Generate { rows, max_seq } = started.plan.workload else {
        panic!("a generative model plans generation");
    };
    assert_eq!((rows, max_seq), (domain[k].rows, domain[k].max_seq));
    assert_eq!(
        add_entries.load(Ordering::SeqCst),
        chosen_entries,
        "only the chosen candidate's entries were added to the real executor"
    );
}

/// SC-005: live allocations over what the plan counted are refused before `Serving`: a runtime that
/// holds 64 bytes more `State` than the planned footprint. Mutation: skip `verify_prepared`; the plan
/// is admitted with the health `Serving`.
#[test]
fn live_allocations_over_the_plan_are_refused_before_serving() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let (executor, _) = probe(spirv_target(), 64);
    let (result, _) = build_with(
        &args(BackendChoice::Wgpu),
        &handle,
        executor,
        roomy,
        &health,
    );
    let Err(StartupError::Admission(CapacityRefusal::Underestimated {
        role,
        planned,
        actual,
        ..
    })) = result
    else {
        panic!(
            "expected the plan refused as under-counted, got {:?}",
            result.err()
        );
    };
    assert_eq!(role, BufferRole::State);
    assert!(actual > planned, "{actual} live over {planned} planned");
    assert_eq!(health.state(), EngineState::Starting);
}

/// SC-005: a budget that drops after the fit, before the live check, refuses the prepared engine: the
/// live bytes are admitted against the budget observed now, not the one the fit used. Mutation: skip the
/// final admission.
#[test]
fn live_allocations_are_admitted_against_the_budget_observed_after_prepare() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let first = candidates(&handle, &args)[0];
    let total = live_total(&handle, &first);
    let (executor, _) = probe(spirv_target(), 0);
    let mut calls = 0;
    let (result, _) = build_with(
        &args,
        &handle,
        executor,
        |_| {
            calls += 1;
            // Discovery, then the fit's one admission: roomy. The check after prepare: one byte short.
            if calls <= 2 {
                known(SUPPORT_RESERVE_BYTES + total)
            } else {
                known(SUPPORT_RESERVE_BYTES + total - 1)
            }
        },
        &EngineHealth::starting(),
    );
    let Err(StartupError::Admission(CapacityRefusal::OverBudget {
        required,
        available,
        ..
    })) = result
    else {
        panic!(
            "expected the prepared engine over the fresh budget, got {:?}",
            result.err()
        );
    };
    assert_eq!((required, available), (total, total - 1));
}

/// POOT-1204 SC-001: an embedding or rerank model is planned and prepared like a generative one: the
/// fitted encode shapes compile before `Serving`, so a request afterwards compiles nothing, adds no
/// executor entry and allocates no device byte. The request runs through the production
/// `Driver::encode` on the counting fixture device. Mutation: skip the entry loop in
/// `Driver::prepare_encode` and prepare on a miss in `Driver::encode` (the lazy path); the request
/// adds an entry, compiles, and the counters move.
#[test]
fn an_encoder_request_after_serving_compiles_and_allocates_nothing() {
    for (variant, label) in [
        (None, "hidden states"),
        (Some("cross_encoder"), "classifier scores"),
    ] {
        let handle = crate::tests::encoder_routes::encoder_handle(variant);
        let health = EngineHealth::starting();
        let (executor, add_entries) = probe(spirv_target(), 0);
        let (result, opened) = build_with(
            &args(BackendChoice::Wgpu),
            &handle,
            executor,
            roomy,
            &health,
        );
        let Started { plan, mut driver } =
            result.unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(opened.len(), 1, "{label}");
        assert!(matches!(health.state(), EngineState::Serving { .. }));
        let Workload::Encode { rows, max_seq } = plan.workload else {
            panic!(
                "{label}: an encoder is an encode workload, got {:?}",
                plan.workload
            );
        };
        assert_eq!(
            (rows.get(), max_seq.get()),
            (4, 16),
            "{label}: the requested rows, the model's positions"
        );
        let fitted = plan
            .caps
            .encode
            .as_ref()
            .expect("the caps carry the encode shapes");
        let lengths: Vec<usize> = fitted.lengths.iter().map(|len| len.get()).collect();
        assert_eq!(lengths, [1, 2, 4, 8, 16], "{label}");

        let entries = add_entries.load(Ordering::SeqCst);
        let compiles = driver.stats().compiles;
        let live = driver.live_role_bytes();
        let ids = [1u32, 2, 3];
        let none = poot_models::io::RequestInputs::none();
        let rows = [
            poot_llm::driver::EncodeRow {
                tokens: Some(&ids),
                inputs: &none,
            },
            poot_llm::driver::EncodeRow {
                tokens: Some(&ids[..2]),
                inputs: &none,
            },
        ];
        driver
            .encode(&poot_llm::driver::EncodeRequest { rows: &rows })
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(
            add_entries.load(Ordering::SeqCst),
            entries,
            "{label}: no entry added"
        );
        assert_eq!(
            driver.stats().compiles,
            compiles,
            "{label}: nothing compiled"
        );
        assert_eq!(driver.live_role_bytes(), live, "{label}: nothing allocated");
    }
}

/// POOT-1204 review: a generative model whose family traces an embedding pass plans its encode entries
/// beside its decode ones, from the same fit, so a decoder keeps `/v1/embeddings` and `/v1/rerank` and a
/// request after `Serving` compiles and allocates nothing. A family that refuses the `Encode` phase
/// serves generation only: no encode caps. Mutation: skip the `IfTraced` encode preparation in
/// `fit_and_prepare`: the decoder's caps carry no encode shapes and the request is refused.
#[test]
fn a_decoder_plans_its_embedding_pass_and_a_family_without_one_serves_generation_only() {
    let decoder = dense_model();
    let (executor, add_entries) = probe(spirv_target(), 0);
    let health = EngineHealth::starting();
    let (result, _) = build_with(
        &args(BackendChoice::Wgpu),
        &decoder,
        executor,
        roomy,
        &health,
    );
    let Started { plan, mut driver } = result.expect("the decoder starts");
    assert!(matches!(plan.workload, Workload::Generate { .. }));
    let fitted = plan
        .caps
        .encode
        .as_ref()
        .expect("the decoder plans its embedding pass");
    assert_eq!(
        fitted.rows.get(),
        plan.rows(),
        "the encode rows are the fitted rows"
    );
    let (entries, compiles, live) = (
        add_entries.load(Ordering::SeqCst),
        driver.stats().compiles,
        driver.live_role_bytes(),
    );
    let ids = [1u32, 2, 3];
    let none = poot_models::io::RequestInputs::none();
    driver
        .encode(&poot_llm::driver::EncodeRequest {
            rows: &[poot_llm::driver::EncodeRow {
                tokens: Some(&ids),
                inputs: &none,
            }],
        })
        .expect("the planned shape runs");
    assert_eq!(
        add_entries.load(Ordering::SeqCst),
        entries,
        "no entry added"
    );
    assert_eq!(driver.stats().compiles, compiles, "nothing compiled");
    assert_eq!(driver.live_role_bytes(), live, "nothing allocated");

    let recurrent = recurrent_handle();
    let (executor, _) = probe(spirv_target(), 0);
    let health = EngineHealth::starting();
    let (result, _) = build_with(
        &args(BackendChoice::Wgpu),
        &recurrent,
        executor,
        roomy,
        &health,
    );
    let started = result.expect("a family without an embedding pass still serves generation");
    assert!(
        started.plan.caps.encode.is_none(),
        "{:?}",
        started.plan.caps
    );
}

/// POOT-1603 SC-001: each entry is planned once per startup. The fit plans the chosen candidate over recording
/// devices, and the serving driver is built from the programs that planning compiled, so it compiles none of
/// its own: every entry it adds is a replayed program, and the planning pass compiled exactly one program per
/// entry. Mutation: make `Programs::replay` return `None` (the serving driver compiles again); the serving
/// driver's compile count equals the entries it added and the row goes red.
#[test]
fn each_entry_is_planned_once_per_startup() {
    for (label, handle) in [
        ("a decoder", dense_model()),
        (
            "an encoder",
            crate::tests::encoder_routes::encoder_handle(None),
        ),
    ] {
        let (executor, add_entries) = probe(spirv_target(), 0);
        let health = EngineHealth::starting();
        let (result, _) = build_with(
            &args(BackendChoice::Wgpu),
            &handle,
            executor,
            roomy,
            &health,
        );
        let Started { driver, .. } = result.unwrap_or_else(|error| panic!("{label}: {error}"));
        let entries = add_entries.load(Ordering::SeqCst) as u64;
        let stats = driver.stats();
        assert!(entries > 1, "{label}: startup prepares several entries");
        assert_eq!(stats.entries_added, entries, "{label}");
        assert_eq!(
            stats.replayed, entries,
            "{label}: every entry's program came from the planning pass"
        );
        assert_eq!(
            stats.compiles, 0,
            "{label}: the serving driver compiled a program the planning pass had compiled"
        );
    }
}

/// POOT-1204 SC-004: `--rows` and `--max-seq` are the shapes the plan is fitted at, through the real
/// parser and `engine_args`. A model with 1024 positions at `--rows 2 --max-seq 1024` is planned at
/// exactly those shapes. Mutation: build `EngineArgs` from the defaults (hard-code 4 rows) in
/// `engine_args`; the plan has four rows and the row goes red.
#[test]
fn rows_and_max_seq_flags_are_the_shapes_the_plan_is_fitted_at() {
    let config = ServeConfig::try_parse_from(["poot-serve", "--rows", "2", "--max-seq", "1024"])
        .expect("the flags parse");
    let args = crate::startup::engine_args(&config, DraftPolicy::Off);
    let handle = dense_model_of(1024);
    let health = EngineHealth::starting();
    let (executor, _) = probe(spirv_target(), 0);
    let (result, _) = build_with(&args, &handle, executor, roomy, &health);
    let started = result.expect("a roomy device fits the requested shapes");
    assert_eq!(
        started.plan.workload,
        Workload::Generate {
            rows: NonZeroUsize::new(2).unwrap(),
            max_seq: NonZeroUsize::new(1024).unwrap(),
        }
    );
    assert_eq!(started.plan.caps.max_seq.get(), 1024);
    assert_eq!(started.plan.caps.rows.get(), 2);
}

/// POOT-1395: `--kv-dtype` is the KV cache dtype the started engine's driver runs, through the real parser and
/// `engine_args`; without it the driver takes the model's preference or the default (f16). Mutation: drop the
/// flag in `engine_args` (no `with_kv_dtype`); the flagged engine runs f16 and the row goes red.
#[test]
fn the_kv_dtype_flag_is_the_dtype_the_started_driver_runs() {
    for (flags, want) in [
        (&["poot-serve", "--kv-dtype", "f32"][..], KvDtype::F32),
        (&["poot-serve", "--kv-dtype", "bf16"][..], KvDtype::Bf16),
        (&["poot-serve"][..], KvDtype::F16),
    ] {
        let config = ServeConfig::try_parse_from(flags).expect("the flags parse");
        let args = crate::startup::engine_args(&config, DraftPolicy::Off);
        let handle = dense_model_of(1024);
        let health = EngineHealth::starting();
        let (executor, _) = probe(spirv_target(), 0);
        let (result, _) = build_with(&args, &handle, executor, roomy, &health);
        let started = match result {
            Ok(started) => started,
            // bf16 has no lane on the SPIR-V probe: the refusal names the cast, which is this flag's effect too.
            Err(error) if want == KvDtype::Bf16 => {
                assert!(
                    error.to_string().contains("DtypeLowering"),
                    "{flags:?}: {error}"
                );
                continue;
            }
            Err(error) => panic!("{flags:?}: {error}"),
        };
        assert_eq!(started.driver.kv_dtype(), want, "{flags:?}");
    }
    let refused = ServeConfig::try_parse_from(["poot-serve", "--kv-dtype", "f8"])
        .expect_err("an unknown dtype is a startup error")
        .to_string();
    assert!(refused.contains("accepted: f16, bf16, f32"), "{refused}");
}

/// POOT-1770: `--hosted-weights` and `--low-ram` wire through `ServeConfig`, `engine_args` and
/// `EnginePlan::build` onto the started serving driver's executor.
///
/// Mutation: drop `.with_hosted_residency(args.hosted_residency)` in `fit_and_prepare`; the started driver
/// stays at `HostedResidency::Auto` and the `Resident` / `Stream` rows go red.
#[test]
fn the_hosted_weights_and_low_ram_flags_reach_the_started_driver() {
    use poot_llm::driver::HostedResidency;

    for (flags, want) in [
        (&["poot-serve"][..], HostedResidency::Auto),
        (
            &["poot-serve", "--hosted-weights", "resident"][..],
            HostedResidency::Resident,
        ),
        (
            &["poot-serve", "--hosted-weights", "stream"][..],
            HostedResidency::Stream,
        ),
        (&["poot-serve", "--low-ram"][..], HostedResidency::Stream),
        (
            &["poot-serve", "--low-ram", "--hosted-weights", "stream"][..],
            HostedResidency::Stream,
        ),
    ] {
        let config = ServeConfig::try_parse_from(flags).expect("the flags parse");
        let args = crate::startup::engine_args(&config, DraftPolicy::Off);
        let handle = dense_model_of(1024);
        let health = EngineHealth::starting();
        let (executor, _) = probe(spirv_target(), 0);
        let (result, _) = build_with(&args, &handle, executor, roomy, &health);
        let started = result.unwrap_or_else(|error| panic!("{flags:?}: {error}"));
        assert_eq!(started.driver.hosted_residency(), want, "{flags:?}");
    }
}

/// POOT-1475: `--check-ranges` is the range detector every program of the started engine's driver compiles with,
/// through the real parser and `engine_args`; without it the driver compiles none. Mutation: drop the flag in
/// `engine_args` (no `with_check_ranges`); the flagged engine runs without the detector and the row goes red.
#[test]
fn the_check_ranges_flag_is_the_detector_the_started_driver_compiles_with() {
    for (flags, want) in [
        (&["poot-serve", "--check-ranges"][..], true),
        (&["poot-serve"][..], false),
    ] {
        let config = ServeConfig::try_parse_from(flags).expect("the flags parse");
        let args = crate::startup::engine_args(&config, DraftPolicy::Off);
        let handle = dense_model_of(1024);
        let health = EngineHealth::starting();
        let (executor, _) = probe(spirv_target(), 0);
        let (result, _) = build_with(&args, &handle, executor, roomy, &health);
        let started = result.unwrap_or_else(|error| panic!("{flags:?}: {error}"));
        assert_eq!(started.driver.range_check(), want, "{flags:?}");
    }
}

/// The budget is the runtime's live answer, not the figure the device queried when it opened. The target
/// reports an enormous open-time budget; the runtime reports it has room for exactly the first
/// candidate's live bytes (plus the reserve) and no more. Through the production observer the first
/// candidate is admitted and the next is not, and a runtime reporting one byte less than the first
/// candidate's total refuses the whole domain with a typed over-budget refusal.
/// Mutation: read the open-time figure in `Budget::observed` (ignore `free_bytes`) and the lower live
/// budget admits the first candidate: both assertions go red.
#[test]
fn a_lower_live_budget_than_the_open_time_figure_refuses_the_plan() {
    let handle = fixture_model();
    let args = args(BackendChoice::Wgpu);
    let first = candidates(&handle, &args)[0];
    let mut target = spirv_target();
    gpu_caps_mut(&mut target).memory_budget_bytes = Some(u64::MAX / 2);
    // The independent oracle: what the first candidate allocates on a counting device.
    let (executor, _) = probe(target, 0);
    let oracle = Driver::new(
        Arc::clone(&handle),
        Box::new(executor),
        driver_options(
            &handle,
            generate(first),
            first.prefill_chunk,
            DraftPolicy::Off,
            None,
            None,
        ),
    )
    .unwrap()
    .with_single_row_prefill();
    let first_rows = row_buckets(first.rows);
    let oracle = oracle
        .prepare(&shapes_of(&first, &first_rows, None))
        .unwrap();
    let first_bytes: u64 = oracle.live_role_bytes().iter().map(|&(_, b)| b).sum();
    drop(oracle);

    // Room for exactly the first candidate: admitted, with the open-time ceiling far above it.
    let (executor, _) = probe_reporting(target, 0, Some(first_bytes + SUPPORT_RESERVE_BYTES));
    let (started, _) = build_with(
        &args,
        &handle,
        executor,
        device_budget,
        &EngineHealth::starting(),
    );
    let started = started.expect("a runtime with room for the first candidate admits it");
    assert_eq!(
        started.plan.workload,
        Workload::Generate {
            rows: first.rows,
            max_seq: first.max_seq,
        }
    );

    // One byte less than the smallest candidate needs, though the open-time figure says plenty.
    let smallest = candidates(&handle, &args)
        .into_iter()
        .map(|c| {
            let rows = row_buckets(c.rows);
            let targets = probe(target, 0).0.target_set();
            let &[(device, _)] = targets.devices() else {
                panic!("one device");
            };
            Planner::new(
                Arc::clone(&handle),
                &targets,
                Placement::Single,
                poot_graph_plan::DeviceOptions::none_for(&targets),
            )
            .unwrap()
            .with_single_row_prefill()
            .plan(
                driver_options(
                    &handle,
                    generate(c),
                    c.prefill_chunk,
                    DraftPolicy::Off,
                    None,
                    None,
                ),
                &shapes_of(&c, &rows, None),
                &[],
            )
            .unwrap()
            .footprint
            .device_bytes(device)
            .unwrap()
        })
        .min()
        .unwrap();
    let (executor, add_entries) =
        probe_reporting(target, 0, Some(smallest + SUPPORT_RESERVE_BYTES - 1));
    let health = EngineHealth::starting();
    let (result, _) = build_with(&args, &handle, executor, device_budget, &health);
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
        panic!("expected every candidate refused, got {:?}", result.err());
    };
    assert!(
        rejected
            .iter()
            .all(|r| matches!(r.why, CapacityRefusal::OverBudget { .. })),
        "{rejected:?}"
    );
    assert_eq!(
        add_entries.load(Ordering::SeqCst),
        0,
        "nothing was published"
    );
    assert_eq!(health.state(), EngineState::Starting);
}

/// A runtime that cannot say what is free is an unknown budget, refused typed: the open-time figure is
/// never promoted to a budget. Mutation: fall back to the caps figure when `free_bytes` is `None`.
#[test]
fn a_runtime_that_cannot_report_free_memory_is_an_unknown_budget() {
    let handle = fixture_model();
    let mut target = spirv_target();
    gpu_caps_mut(&mut target).memory_budget_bytes = Some(u64::MAX / 2);
    let (executor, add_entries) = probe_reporting(target, 0, None);
    let health = EngineHealth::starting();
    let (result, _) = build_with(
        &args(BackendChoice::Wgpu),
        &handle,
        executor,
        device_budget,
        &health,
    );
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
        panic!("expected the typed refusal, got {:?}", result.err());
    };
    assert!(
        rejected
            .iter()
            .all(|r| matches!(r.why, CapacityRefusal::UnknownBudget { .. })),
        "{rejected:?}"
    );
    assert_eq!(add_entries.load(Ordering::SeqCst), 0);
    assert_eq!(health.state(), EngineState::Starting);
}

/// Weights are the largest term. The tiny model carries real tensors: after prepare the plan's `Weight`
/// bytes equal the live ones from an independent counting device, and both equal the bytes of the stored
/// tensors. The oracle is computed from the GGUF's own tensor directory: every F32 tensor except the
/// router's selection bias, which the engine does not upload as a device weight (observed, not derived:
/// removing it from the sum is the one adjustment the fixture needs). A packed or quantized fixture does not exist
/// among the shipped fixtures, and a real-config re-derivation (weights + KV + state + activations) is
/// not possible from them.
#[test]
fn planned_weight_bytes_equal_the_stored_tensor_bytes() {
    let path = write_tiny_gguf();
    let handle = load_handle(&path);
    // The oracle reads the file's own tensor directory, not poot's store: every tensor is F32.
    let index = poot_load::gguf::GgufIndex::parse(
        &poot_quant::StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap(),
    )
    .expect("tensor directory");
    let _ = std::fs::remove_file(&path);
    let oracle: u64 = index
        .tensors
        .iter()
        .filter(|(name, _)| name.as_str() != "blk.1.exp_probs_b.bias")
        .map(|(_, info)| info.dims.iter().product::<u64>() * 4)
        .sum();
    let args = args(BackendChoice::Wgpu);
    let candidate = candidates(&handle, &args)[0];
    let planner = Planner::new(
        Arc::clone(&handle),
        &probe(spirv_target(), 0).0.target_set(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&probe(spirv_target(), 0).0.target_set()),
    )
    .unwrap()
    .with_single_row_prefill();
    let rows = row_buckets(candidate.rows);
    let planned = planner
        .plan(
            driver_options(
                &handle,
                generate(candidate),
                candidate.prefill_chunk,
                DraftPolicy::Off,
                None,
                None,
            ),
            &shapes_of(&candidate, &rows, None),
            &[],
        )
        .expect("plans");
    let weight = |roles: Vec<(BufferRole, u64)>| {
        roles
            .into_iter()
            .find(|(r, _)| *r == BufferRole::Weight)
            .map_or(0, |(_, b)| b)
    };
    let (executor, _) = probe(spirv_target(), 0);
    let driver = Driver::new(
        Arc::clone(&handle),
        Box::new(executor),
        driver_options(
            &handle,
            generate(candidate),
            candidate.prefill_chunk,
            DraftPolicy::Off,
            None,
            None,
        ),
    )
    .unwrap()
    .with_single_row_prefill();
    let driver = driver.prepare(&shapes_of(&candidate, &rows, None)).unwrap();
    let live = weight(driver.live_role_bytes());
    assert!(live > 0, "the fixture carries weights");
    assert_eq!(
        weight(planned.footprint.role_bytes(DeviceId(0)).unwrap()),
        live,
        "planned vs live"
    );
    // The gather-only tables stay in the mapping: the device holds the stored tensors minus those.
    assert_eq!(
        live + driver.executor_stats().hosted_table_bytes,
        oracle,
        "live plus hosted vs the stored tensor sizes"
    );
}

/// A Qwen3-Next fixture (gated delta rule layers beside attention) as an HF checkpoint directory the
/// serve crate loads like any other model: recurrent state, the family the engine plan once refused to
/// plan beyond one row.
fn recurrent_handle() -> Arc<ModelHandle> {
    let registry = poot_models::registry::Registry::builtin().unwrap();
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.family.as_str() == "qwen3next")
        .expect("the builtin qwen3next family");
    let fixture = poot_models::test_support::family_fixtures::base(entry.family);
    let dir = poot_test_util::unique_temp_path("poot_serve_qwen3next_fixture");
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = fixture.config.clone();
    config["eos_token_id"] = serde_json::json!(0);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
    let words: serde_json::Map<String, serde_json::Value> = (0..48)
        .map(|i| (format!("w{i}"), serde_json::json!(i)))
        .collect();
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": words, "unk_token": "w0" },
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    Arc::new(
        ModelHandle::load(&dir, &registry, &poot_llm::driver::LoadOptions::default())
            .expect("load the qwen3next fixture"),
    )
}

/// POOT-1074: the engine plan fits a recurrent family at more than one row, and the planned `State` bytes
/// are the engine's own pool allocation: they grow by one row's bytes per sequence the pool serves, and do
/// not depend on the step's row count. Planning is the real planner over the counting device.
///
/// Mutation: trace the pool at `shape.rows` instead of `seqs` in `Step::recurrent_state`; the pool no longer
/// matches the sequences the driver admits (`check_state_rows` refuses it) and the plan fails.
#[test]
fn a_recurrent_family_plans_many_rows_and_its_state_bytes_grow_with_the_sequences() {
    let handle = recurrent_handle();
    let planner = Planner::new(
        Arc::clone(&handle),
        &probe(spirv_target(), 0).0.target_set(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&probe(spirv_target(), 0).0.target_set()),
    )
    .unwrap();
    let max_seq = NonZeroUsize::new(64).unwrap();
    let state_bytes = |seqs: usize, rows: usize| -> u64 {
        let pool = PoolShape {
            blocks: NonZeroUsize::new(8).unwrap(),
            max_seqs: NonZeroUsize::new(seqs).unwrap(),
        };
        let rows = [NonZeroUsize::new(rows).unwrap()];
        let planned = planner
            .plan(
                driver_options(
                    &handle,
                    Workload::Generate {
                        rows: rows[0],
                        max_seq,
                    },
                    max_seq,
                    DraftPolicy::Off,
                    None,
                    None,
                ),
                &ServingShapes {
                    layout: AdmittedKvLayout::Paged(pool),
                    rows: &rows,
                    heads: &[EntrySuffix::GREEDY],
                    warm: Warm::Admitted,
                    windows: &[],
                    adapters: &[],
                    chain: None,
                },
                &[],
            )
            .unwrap_or_else(|error| panic!("seqs {seqs} rows {rows:?}: {error}"));
        planned
            .footprint
            .role_bytes(DeviceId(0))
            .unwrap()
            .into_iter()
            .find(|&(role, _)| role == BufferRole::State)
            .map_or(0, |(_, bytes)| bytes)
    };
    let (one, two, four) = (state_bytes(1, 1), state_bytes(2, 2), state_bytes(4, 2));
    assert!(two > one, "a second sequence adds a row: {one} -> {two}");
    assert_eq!(
        four - one,
        3 * (two - one),
        "state grows by one row's bytes per sequence: {one}, {two}, {four}"
    );
    assert_eq!(
        state_bytes(4, 4),
        four,
        "the step's row count does not size the state"
    );

    let args = args(BackendChoice::Wgpu);
    let (executor, _) = probe(spirv_target(), 0);
    let health = EngineHealth::starting();
    let (started, _) = build_with(&args, &handle, executor, roomy, &health);
    let started = started.expect("the recurrent family starts");
    let Workload::Generate { rows, .. } = started.plan.workload else {
        panic!("a generative model plans generation");
    };
    assert!(rows.get() > 1, "the fitted plan serves {rows} rows");
}

// ---------------------------------------------------------------------------------------------
// A group of devices (POOT-1103).
// ---------------------------------------------------------------------------------------------

/// The fixture device takes part in a group: nothing it exchanges is real, but the coordinator admits its
/// routes, events and copies as it would a runtime's.
impl<const SIDE: u8> Collectives for FixtureDevice<SIDE> {
    type Event = ();

    fn native_counters(&self) -> NativeCounters {
        NativeCounters::default()
    }

    fn support_bound(&self) -> SupportBound {
        SupportBound::default()
    }

    fn open_route(&mut self, _peer: &Self) -> Result<(), FixtureError> {
        Ok(())
    }

    fn create_event(&mut self) -> Result<(), FixtureError> {
        Ok(())
    }

    fn record_event(&mut self, _event: &()) -> Result<(), FixtureError> {
        Ok(())
    }

    fn wait_event(&mut self, _event: &()) -> Result<(), FixtureError> {
        Ok(())
    }

    fn peer_copy(&mut self, _src: &(), _dst: &(), _bytes: usize) -> Result<(), FixtureError> {
        Ok(())
    }
}

fn ptx_target() -> Target {
    Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(1 << 40),
            ..DeviceCaps::ptx_default()
        },
    }
}

/// Two fixture devices under one coordinator, each reporting `loaded` kernels it is handed.
fn group(loaded: &Arc<Mutex<HashSet<u64>>>) -> Coordinator {
    group_inflating(loaded, [0, 0])
}

/// [`group`] whose devices charge `inflate[rank]` extra `State` bytes per allocation, as a runtime that
/// holds more on that rank than the plan counted.
fn group_inflating(loaded: &Arc<Mutex<HashSet<u64>>>, inflate: [u64; 2]) -> Coordinator {
    group_of(loaded, inflate, [None, None])
}

/// [`group`] over two device kinds, which no peer copy joins: what one hands the other is staged through the
/// host.
fn host_staged_group(loaded: &Arc<Mutex<HashSet<u64>>>) -> Coordinator {
    Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), group_member::<0>(loaded, 0, None)),
        CoordinatorDevice::new(DeviceId(1), group_member::<1>(loaded, 0, None)),
    ])
    .expect("two distinct devices")
}

/// A device of a group, of kind `SIDE`.
fn group_member<const SIDE: u8>(
    loaded: &Arc<Mutex<HashSet<u64>>>,
    inflate_state: u64,
    capacity_bytes: Option<u64>,
) -> FixtureDevice<SIDE> {
    FixtureDevice {
        target: ptx_target(),
        memory: MemoryCounters::new(),
        inflate_state,
        loaded_kernels: Some(Arc::clone(loaded)),
        free_bytes: Some(u64::MAX / 2),
        capacity_bytes,
        host_free: None,
        unified_host_floor: false,
        answers_picks: false,
    }
}

/// [`group`] whose device `rank` holds `capacity[rank]` bytes in all and reports the rest as free, with
/// `inflate[rank]` extra `State` bytes per allocation.
fn group_of(
    loaded: &Arc<Mutex<HashSet<u64>>>,
    inflate: [u64; 2],
    capacity: [Option<u64>; 2],
) -> Coordinator {
    Coordinator::new(
        (0..2)
            .map(|index| {
                let rank = index as usize;
                let device = group_member::<0>(loaded, inflate[rank], capacity[rank]);
                CoordinatorDevice::new(DeviceId(index), device)
            })
            .collect(),
    )
    .expect("two distinct devices")
}

fn group_args(placement: PlacementSpec) -> EngineArgs {
    EngineArgs {
        placement,
        ..args(BackendChoice::Ptx)
    }
}

fn pipeline_over_two() -> PlacementSpec {
    PlacementSpec::Pipeline {
        ordinals: vec![0, 1],
    }
}

/// The two devices' budgets, each with the production reserve.
fn known_pair(first: u64, second: u64) -> Budget {
    let device = |bytes| poot_llm::driver::capacity::DeviceBudget::Known {
        bytes,
        reserve: SUPPORT_RESERVE_BYTES,
    };
    Budget::new()
        .with(DeviceId(0), device(first))
        .with(DeviceId(1), device(second))
}

fn build_group(
    args: &EngineArgs,
    handle: &Arc<ModelHandle>,
    group: Coordinator,
    observe: impl FnMut(&Observation) -> Budget,
    health: &EngineHealth,
) -> Result<Started, StartupError> {
    let mut group = Some(group);
    EnginePlan::build(
        args,
        handle,
        |args| {
            let group = Box::new(group.take().expect("opened once"));
            Ok(match &args.placement {
                PlacementSpec::Tensor { .. } => Opened::Tensor(group),
                PlacementSpec::Pipeline { .. } | PlacementSpec::Single => Opened::Pipeline(group),
                PlacementSpec::Split(split) => Opened::Split {
                    group,
                    placement: Placement::ByStepWidth {
                        wide_from: split.wide_from,
                        wide: 0,
                        narrow: 1,
                    },
                },
            })
        },
        observe,
        health,
    )
}

/// The bytes the smallest candidate of the domain needs on each device of a two-stage pipeline, by the
/// planner on its own: the figure a budget row sets its limit from.
fn smallest_candidate_bytes(
    handle: &Arc<ModelHandle>,
    args: &EngineArgs,
    placement: Placement,
) -> [u64; 2] {
    let candidate = *candidates(handle, args).last().expect("a domain");
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            ptx_target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            ptx_target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let rows = row_buckets(candidate.rows);
    let planned = Planner::new(
        Arc::clone(handle),
        &targets,
        placement,
        poot_graph_plan::DeviceOptions::none_for(&targets),
    )
    .expect("a planner")
    .with_single_row_prefill()
    .plan(
        driver_options(
            handle,
            generate(candidate),
            candidate.prefill_chunk,
            DraftPolicy::Off,
            None,
            None,
        ),
        &shapes_of(&candidate, &rows, None),
        &[],
    )
    .expect("the candidate plans");
    [DeviceId(0), DeviceId(1)].map(|device| planned.footprint.device_bytes(device).unwrap())
}

/// A two-stage pipeline over two devices opens as one executor, is balanced and fitted per device, and
/// publishes `Serving`: the plan names both devices, the placement it ran and each device's own bytes.
///
/// Mutation: report only the first device in the plan (`devices` from the first target): the row goes
/// red on the device list and the per-device figures.
#[test]
fn a_two_device_pipeline_is_fitted_per_device_and_published() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let started = build_group(
        &group_args(pipeline_over_two()),
        &handle,
        group(&loaded),
        |_| known_pair(u64::MAX / 2, u64::MAX / 2),
        &health,
    )
    .unwrap_or_else(|error| panic!("the pipeline starts: {error}"));
    let plan = &started.plan;
    assert_eq!(plan.devices, [DeviceId(0), DeviceId(1)]);
    assert_eq!(
        plan.placement,
        Placement::Pipeline {
            after_layers: vec![0]
        },
        "a two-layer model over two devices cuts after its first layer"
    );
    assert_eq!(plan.budget.devices.len(), 2);
    assert!(
        plan.budget.devices.iter().all(|d| d.planned_bytes > 0),
        "each device owns planned bytes: {:?}",
        plan.budget.devices
    );
    assert!(matches!(health.state(), EngineState::Serving { .. }));
    assert!(
        !loaded.lock().unwrap().is_empty(),
        "the prepared entries loaded kernels on the group"
    );
}

/// An under-budget device is refused before `Serving`, with the typed refusal naming that device: the
/// other device has room for the whole workload, so the devices' summed budgets would admit it.
///
/// Mutation: admit a footprint against the sum of the budgets (`Budget::admit` over the totals): the
/// plan starts over a device that cannot hold its stage and this row goes red.
#[test]
fn an_under_budget_device_is_refused_before_serving_naming_that_device() {
    let handle = fixture_model();
    let args = group_args(pipeline_over_two());
    let needs = smallest_candidate_bytes(
        &handle,
        &args,
        Placement::Pipeline {
            after_layers: vec![0],
        },
    );
    assert!(needs[1] > 1, "the second stage owns bytes: {needs:?}");
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    // The second device is a byte short of the smallest candidate's own bytes; the first has room for
    // everything, so the sum of the two figures is far above what the whole plan needs.
    let short = known_pair(u64::MAX / 2, SUPPORT_RESERVE_BYTES + needs[1] - 1);
    let result = build_group(&args, &handle, group(&loaded), |_| short.clone(), &health);
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
        panic!("expected every candidate refused, got {:?}", result.err());
    };
    assert_eq!(rejected.len(), candidates(&handle, &args).len());
    for rejection in &rejected {
        match &rejection.why {
            CapacityRefusal::OverBudget { device, .. } => {
                assert_eq!(*device, DeviceId(1), "{rejection:?}");
            }
            other => panic!("expected an over-budget refusal, got {other:?}"),
        }
    }
    assert!(matches!(health.state(), EngineState::Starting));
    assert!(
        loaded.lock().unwrap().is_empty(),
        "nothing was prepared on the real devices"
    );
}

/// A device that cannot hold the weights of its own stage refuses the pipeline's balance, before any
/// candidate is planned.
#[test]
fn a_stage_that_cannot_hold_its_layers_is_refused_by_the_balance() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let tiny = known_pair(u64::MAX / 2, SUPPORT_RESERVE_BYTES + 1);
    let result = build_group(
        &group_args(pipeline_over_two()),
        &handle,
        group(&loaded),
        |_| tiny.clone(),
        &health,
    );
    let Err(StartupError::Pipeline(BalanceError::DeviceTooSmall { device, .. })) = result else {
        panic!("expected the balance refusal, got {:?}", result.err());
    };
    assert_eq!(device, DeviceId(1));
    assert!(matches!(health.state(), EngineState::Starting));
}

/// POOT-1281: a width split that does not open is refused naming both of its devices, with the opener's typed
/// refusal as the source, and nothing is planned.
///
/// Mutation: report it as the one-device open error of `--backend` (the wide device goes unnamed).
#[test]
fn a_width_split_that_does_not_open_is_refused_naming_both_devices() {
    let args = group_args(PlacementSpec::Split(WidthSplit {
        wide: BackendChoice::Vpu,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Wgpu,
        wide_from: NonZeroUsize::new(2).expect("two"),
    }));
    let health = EngineHealth::starting();
    let result = EnginePlan::build(
        &args,
        &dense_model(),
        |_| {
            Err(DriverError::InvalidOptions(
                InvalidOptions::BackendNotBuilt {
                    backend: "vpu",
                    feature: "vpu",
                },
            ))
        },
        |_| Budget::new(),
        &health,
    );
    let Err(error @ StartupError::Split { .. }) = result else {
        panic!("expected the split's open refusal, got {:?}", result.err());
    };
    assert_eq!(
        error.to_string(),
        "open the width split (--wide-device vpu, --backend wgpu)"
    );
    let cause = std::error::Error::source(&error).expect("the split names its cause");
    assert!(
        cause
            .to_string()
            .contains("backend vpu is not in this build"),
        "{cause}"
    );
    assert!(matches!(health.state(), EngineState::Starting));
}

/// POOT-1281: serve checks the prepared split against the host with the staging the executor holds now: a host
/// that, once the split is prepared, can give one byte less than what its devices hold there and that staging
/// refuses the server.
///
/// Mutation: pass `verify_prepared` no live staging; the server starts.
#[test]
fn the_prepared_splits_live_staging_is_held_to_the_host() {
    let handle = dense_model();
    let args = group_args(PlacementSpec::Split(WidthSplit {
        wide: BackendChoice::Ptx,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Ptx,
        wide_from: NonZeroUsize::new(2).expect("two"),
    }));
    // Before prepare the executor holds no staging and the host is roomy.
    let observe = |observation: &Observation| {
        let host = observation.host.as_ref().expect("a coordinator");
        let held: u64 = observation
            .devices
            .iter()
            .filter(|device| host.devices.contains(&device.device))
            .map(|device| device.held_bytes)
            .sum();
        let gives = match host.staging_bytes {
            0 => u64::MAX / 2,
            staging => held + staging - 1,
        };
        known_pair(u64::MAX / 2, u64::MAX / 2).with_host(&host.devices, Some(gives))
    };
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let health = EngineHealth::starting();
    let result = build_group(&args, &handle, host_staged_group(&loaded), observe, &health);
    let Err(StartupError::Admission(CapacityRefusal::OverHost {
        required,
        available,
        ..
    })) = result
    else {
        panic!(
            "expected the prepared split refused, got {:?}",
            result.err()
        );
    };
    assert_eq!(required, available + 1);
}

/// POOT-1281: the server's memory gauge counts the host's memory once: over two devices that allocate from it,
/// it reads no more than the host's figure, which each of their figures is a share of.
///
/// Mutation: report the sum of the devices' figures; the gauge reads past the host.
#[test]
fn the_memory_gauge_counts_a_shared_host_memory_once() {
    const HOST: u64 = 3 << 40;
    let handle = dense_model();
    let args = group_args(PlacementSpec::Split(WidthSplit {
        wide: BackendChoice::Ptx,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Ptx,
        wide_from: NonZeroUsize::new(2).expect("two"),
    }));
    let observe = |observation: &Observation| {
        let host = observation.host.as_ref().expect("a coordinator");
        known_pair(1 << 42, 1 << 42).with_host(&host.devices, Some(HOST))
    };
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let health = EngineHealth::starting();
    let started = build_group(&args, &handle, group(&loaded), observe, &health)
        .unwrap_or_else(|error| panic!("the split starts: {error}"));
    let metrics = crate::startup::new_metrics(
        "m".to_string(),
        &started.plan,
        &[],
        TelemetryConfig::CountersOnly,
    );
    assert_eq!(metrics.cache.gpu_vram_total_bytes, Some(HOST));
}

/// What a log subscriber over [`Captured`] wrote.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// POOT-1281: serve fits a width split like any other placement, over the host's memory too: with a host of one
/// byte every candidate is refused and nothing is prepared; with room, the split of a decoder whose family traces
/// an embedding pass is planned, prepared and published over both devices, answering no embedding request (a
/// split runs generation only), and the residency of its carried state and its handoffs are logged.
///
/// Mutations, each red: leave the host's memory out of `Budget::admit` (the short host starts); drop a log line
/// of `log_residency` or `DriverEngine::log_handoffs`.
#[test]
fn a_width_split_is_fitted_with_the_hosts_memory_and_published() {
    let handle = dense_model();
    let args = group_args(PlacementSpec::Split(WidthSplit {
        wide: BackendChoice::Ptx,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Ptx,
        wide_from: NonZeroUsize::new(2).expect("two"),
    }));
    let with_host = |host: u64| {
        move |observation: &Observation| {
            let devices = &observation.host.as_ref().expect("a coordinator").devices;
            assert_eq!(devices, &[DeviceId(0), DeviceId(1)]);
            known_pair(u64::MAX / 2, u64::MAX / 2).with_host(devices, Some(host))
        }
    };
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let result = build_group(&args, &handle, group(&loaded), with_host(1), &health);
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = result else {
        panic!("expected every candidate refused, got {:?}", result.err());
    };
    assert_eq!(rejected.len(), candidates(&handle, &args).len());
    assert!(
        rejected
            .iter()
            .all(|r| matches!(r.why, CapacityRefusal::OverHost { available: 1, .. })),
        "{rejected:?}"
    );
    assert!(
        loaded.lock().unwrap().is_empty(),
        "nothing was prepared on the real devices"
    );

    let started = build_group(
        &args,
        &handle,
        group(&loaded),
        with_host(u64::MAX / 2),
        &health,
    )
    .unwrap_or_else(|error| panic!("the split starts: {error}"));
    let plan = &started.plan;
    assert_eq!(plan.devices, [DeviceId(0), DeviceId(1)]);
    assert!(
        matches!(plan.placement, Placement::ByStepWidth { .. }),
        "{:?}",
        plan.placement
    );
    assert!(plan.caps.encode.is_none(), "a split runs generation only");
    assert!(plan.budget.devices.iter().all(|d| d.planned_bytes > 0));
    assert!(matches!(health.state(), EngineState::Serving { .. }));

    let log = Captured::default();
    let writer = {
        let log = log.clone();
        move || log.clone()
    };
    let subscriber =
        crate::startup::log_subscriber(tracing_subscriber::EnvFilter::new("info"), false, writer);
    tracing::subscriber::with_default(subscriber, || {
        let report = started
            .driver
            .residency_report()
            .expect("a split has homes");
        assert_eq!(report.handoffs.len(), 2, "each direction");
        crate::startup::log_residency(&report);
        let view = crate::types::EngineView::new(plan.caps.clone());
        DriverEngine::new(started.driver, Arc::clone(&handle), view, &health).log_handoffs();
    });
    let logged = String::from_utf8(log.0.lock().unwrap().clone()).expect("text");
    for line in [
        "width split state",
        "width split handoff ",
        "width split handoffs",
    ] {
        assert!(logged.contains(line), "{line:?} in {logged}");
    }
}

/// POOT-1712: through the production `device_budget` observer, two host-memory devices of a width split that
/// each fit their own per-device budget and 8 GiB unified floor alone are refused when together they leave
/// less than `HOST_RESERVE_BYTES + 2 * SUPPORT_RESERVE_BYTES`, and start at the exact byte boundary.
///
/// Mutations, each red: omit `HOST_RESERVE_BYTES` or the per-`Host`-device `SUPPORT_RESERVE_BYTES` from
/// `Budget::observed` (`exact_host - 1` starts instead of refusing).
#[test]
fn a_width_split_whose_devices_each_fit_alone_is_refused_when_together_they_violate_the_host_reserve()
 {
    let handle = dense_model();
    let split_spec = WidthSplit {
        wide: BackendChoice::Ptx,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Ptx,
        wide_from: NonZeroUsize::new(2).expect("two"),
    };
    let args = group_args(PlacementSpec::Split(split_spec));
    let smallest = *candidates(&handle, &args).last().expect("candidates");
    let placement = Placement::ByStepWidth {
        wide_from: NonZeroUsize::new(2).expect("two"),
        wide: 0,
        narrow: 1,
    };

    // Plan the smallest candidate over the same peer group to learn its exact per-device bytes (staging is 0
    // on a peer group, so `live_0 + live_1` accounts for every host byte allocated).
    let needs = smallest_candidate_bytes(&handle, &args, placement);
    assert!(needs[0] > 0 && needs[1] > 0, "{needs:?}");
    let total = needs[0] + needs[1];
    let exact_host = (8 << 30) + 2 * (256 << 20) + total;

    let shared_host_group = |loaded: &Arc<Mutex<HashSet<u64>>>, initial_host_free: u64| {
        let c0 = MemoryCounters::new();
        let c1 = MemoryCounters::new();
        let (obs0, obs1) = (c0.clone(), c1.clone());
        let host_free: Arc<dyn Fn() -> Option<u64> + Send + Sync> = Arc::new(move || {
            let used = obs0
                .total_live_bytes()
                .saturating_add(obs1.total_live_bytes());
            Some(initial_host_free.saturating_sub(used))
        });
        let member = |memory: MemoryCounters| FixtureDevice::<0> {
            target: ptx_target(),
            memory,
            inflate_state: 0,
            loaded_kernels: Some(Arc::clone(loaded)),
            free_bytes: None,
            capacity_bytes: None,
            host_free: Some(Arc::clone(&host_free)),
            unified_host_floor: true,
            answers_picks: false,
        };
        Coordinator::new(vec![
            CoordinatorDevice::new(DeviceId(0), member(c0)),
            CoordinatorDevice::new(DeviceId(1), member(c1)),
        ])
        .expect("two devices")
    };

    // At `exact_host - 1`, each device's own `available` in `device_budget` exceeds its own `needs[rank]`.
    let probe = shared_host_group(&Arc::new(Mutex::new(HashSet::new())), exact_host - 1);
    let short_observed = device_budget(&Observation::of(&probe));
    assert!(short_observed.available(DeviceId(0)).unwrap() > needs[0]);
    assert!(short_observed.available(DeviceId(1)).unwrap() > needs[1]);

    // Together they dip 1 byte into `HOST_RESERVE_BYTES + 2 * SUPPORT_RESERVE_BYTES`: refused before prepare.
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let health = EngineHealth::starting();
    let refused = build_group(
        &args,
        &handle,
        shared_host_group(&loaded, exact_host - 1),
        device_budget,
        &health,
    );
    let Err(StartupError::Capacity(FitError::NoCandidateFits { rejected })) = refused else {
        panic!("expected every candidate refused, got {:?}", refused.err());
    };
    let last = rejected.last().expect("rejected candidates");
    assert_eq!(
        last.why,
        CapacityRefusal::OverHost {
            required: total,
            charged: 0,
            available: total - 1,
        }
    );
    assert!(
        loaded.lock().unwrap().is_empty(),
        "nothing was prepared on the real devices"
    );

    // At `exact_host`, the smallest candidate fits, prepares through the coordinator, and passes `verify_prepared`.
    let started = build_group(
        &args,
        &handle,
        shared_host_group(&loaded, exact_host),
        device_budget,
        &health,
    )
    .unwrap_or_else(|error| panic!("exact host reserve boundary starts: {error}"));
    let Workload::Generate { rows, max_seq } = started.plan.workload else {
        panic!("generation workload");
    };
    assert_eq!((rows, max_seq), (smallest.rows, smallest.max_seq));
    assert_eq!(started.plan.budget.together_bytes, Some(total));
}

/// An unknown budget on one device of a pipeline is a typed refusal, never room.
#[test]
fn a_group_whose_budget_is_unknown_is_refused_not_assumed_unlimited() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let unknown = Budget::new()
        .with(
            DeviceId(0),
            poot_llm::driver::capacity::DeviceBudget::Known {
                bytes: u64::MAX / 2,
                reserve: SUPPORT_RESERVE_BYTES,
            },
        )
        .with(
            DeviceId(1),
            poot_llm::driver::capacity::DeviceBudget::Unknown,
        );
    let result = build_group(
        &group_args(pipeline_over_two()),
        &handle,
        group(&loaded),
        |_| unknown.clone(),
        &health,
    );
    assert!(
        matches!(
            result,
            Err(StartupError::Admission(CapacityRefusal::UnknownBudget {
                device: DeviceId(1)
            }))
        ),
        "{:?}",
        result.err()
    );
}

/// A tensor placement of a model the rule has no split for (this fixture's latent attention) is the
/// shard pass's typed refusal, surfaced as the startup error before anything is prepared.
#[test]
fn a_tensor_placement_of_an_unsplittable_model_is_a_typed_refusal() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let result = build_group(
        &group_args(PlacementSpec::Tensor {
            ordinals: vec![0, 1],
        }),
        &handle,
        group(&loaded),
        |_| known_pair(u64::MAX / 2, u64::MAX / 2),
        &health,
    );
    assert!(
        matches!(
            result,
            Err(StartupError::Driver(DriverError::Unsupported(
                Unsupported::Compile(poot_graph_plan::staged::StagedCompileError::Shard(_))
            )))
        ),
        "{:?}",
        result.err()
    );
    assert!(matches!(health.state(), EngineState::Starting));
}

/// A dense two-head qwen2 checkpoint the Megatron rule can divide over two ranks.
fn dense_model() -> Arc<ModelHandle> {
    dense_model_of(64)
}

/// [`dense_model`] with `positions` context positions.
fn dense_model_of(positions: u32) -> Arc<ModelHandle> {
    use poot_load::gguf::{GgufValue, write_gguf};
    let (h, inter, vocab) = (8usize, 16usize, 8usize);
    let mut tensors = Vec::new();
    for (name, shape) in [
        ("token_embd.weight", vec![h, vocab]),
        ("output.weight", vec![h, vocab]),
        ("output_norm.weight", vec![h]),
        ("blk.0.attn_q.weight", vec![h, h]),
        ("blk.0.attn_k.weight", vec![h, h]),
        ("blk.0.attn_v.weight", vec![h, h]),
        ("blk.0.attn_output.weight", vec![h, h]),
        ("blk.0.attn_q.bias", vec![h]),
        ("blk.0.attn_k.bias", vec![h]),
        ("blk.0.attn_v.bias", vec![h]),
        ("blk.0.attn_norm.weight", vec![h]),
        ("blk.0.ffn_norm.weight", vec![h]),
        ("blk.0.ffn_gate.weight", vec![h, inter]),
        ("blk.0.ffn_up.weight", vec![h, inter]),
        ("blk.0.ffn_down.weight", vec![inter, h]),
    ] {
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..n)
            .flat_map(|i| (((i % 7) as f32) * 0.1 - 0.3).to_le_bytes())
            .collect();
        tensors.push((
            name,
            shape.into_iter().map(|d| d as u64).collect::<Vec<u64>>(),
            0u32,
            bytes,
        ));
    }
    let kvs = vec![
        ("general.architecture", GgufValue::Str("qwen2".into())),
        ("qwen2.embedding_length", GgufValue::U32(h as u32)),
        ("qwen2.block_count", GgufValue::U32(1)),
        ("qwen2.attention.head_count", GgufValue::U32(2)),
        ("qwen2.attention.head_count_kv", GgufValue::U32(2)),
        ("qwen2.feed_forward_length", GgufValue::U32(inter as u32)),
        ("qwen2.context_length", GgufValue::U32(positions)),
        ("tokenizer.ggml.eos_token_id", GgufValue::U32(7)),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                ["a", "b", "c", "d", "e", "f", "g", "ab"]
                    .into_iter()
                    .map(|s| GgufValue::Str(s.into()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::Str("a b".into())]),
        ),
    ];
    let path = std::env::temp_dir().join(format!(
        "poot_serve_qwen2_fixture_{}.gguf",
        crate::tests::unique_fixture_suffix()
    ));
    std::fs::write(&path, write_gguf(&kvs, &tensors)).expect("write the dense GGUF");
    let handle = load_handle(&path);
    let _ = std::fs::remove_file(&path);
    handle
}

fn tensor_over_two() -> PlacementSpec {
    PlacementSpec::Tensor {
        ordinals: vec![0, 1],
    }
}

/// The server's paged workload divides over tensor ranks (POOT-1104): the shard pass cuts the scatter
/// into the shared KV pool and the read back by KV heads, so a tensor group over the paged pool opens as
/// one executor, is fitted per rank and publishes `Serving`.
///
/// Mutation: remove the `ScatterUpdate` rule of the shard pass (`Sharder::rewrite`): the pass refuses
/// the paged write by name (`Unpropagatable`) before anything is prepared and this row goes red.
#[test]
fn a_tensor_group_over_the_paged_pool_is_fitted_per_rank_and_published() {
    let handle = dense_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let started = build_group(
        &group_args(tensor_over_two()),
        &handle,
        group(&loaded),
        |_| known_pair(u64::MAX / 2, u64::MAX / 2),
        &health,
    )
    .unwrap_or_else(|error| panic!("the tensor group starts over the paged pool: {error}"));
    let plan = &started.plan;
    assert_eq!(plan.devices, [DeviceId(0), DeviceId(1)]);
    assert!(
        plan.budget.devices.iter().all(|d| d.planned_bytes > 0),
        "each rank owns planned bytes: {:?}",
        plan.budget.devices
    );
    assert!(matches!(health.state(), EngineState::Serving { .. }));
    assert!(
        !loaded.lock().unwrap().is_empty(),
        "the prepared entries loaded kernels on the group"
    );
}

/// A rank whose live state is over its own plan is refused before `Serving` and named, whichever rank it
/// is: the other rank sitting at its plan does not hide it, and the totals over both ranks are not the
/// check.
///
/// Mutation: compare roles summed over the ranks with the plan's summed roles (the old group check):
/// a rank that overran by less than the plan's slack elsewhere is admitted, and the named rank is lost.
#[test]
fn a_rank_whose_live_state_exceeds_its_own_plan_is_refused_and_named() {
    let handle = fixture_model();
    for (inflate, rank) in [([1 << 20, 0], DeviceId(0)), ([0, 1 << 20], DeviceId(1))] {
        let health = EngineHealth::starting();
        let loaded = Arc::new(Mutex::new(HashSet::new()));
        let result = build_group(
            &group_args(pipeline_over_two()),
            &handle,
            group_inflating(&loaded, inflate),
            |_| known_pair(u64::MAX / 2, u64::MAX / 2),
            &health,
        );
        let Err(StartupError::Admission(CapacityRefusal::Underestimated { device, role, .. })) =
            result
        else {
            panic!("expected the underestimate refusal, got {:?}", result.err());
        };
        assert_eq!(
            (device, role),
            (rank, BufferRole::State),
            "inflate {inflate:?}"
        );
        assert!(matches!(health.state(), EngineState::Starting));
    }
}

/// A rank whose free memory fell after the fit is refused before `Serving` against its own fresh budget,
/// even though the other rank has room for everything.
///
/// Mutation: skip the fresh admission for a group (verify roles only): the group starts and this row
/// goes red.
#[test]
fn a_rank_whose_budget_dropped_after_the_fit_is_refused_before_serving() {
    let handle = fixture_model();
    let health = EngineHealth::starting();
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let result = build_group(
        &group_args(pipeline_over_two()),
        &handle,
        group(&loaded),
        |observation| {
            // Nothing is held until the engine prepares: the fit sees room, the check after it sees
            // rank 1 down to its reserve.
            if observation
                .devices
                .iter()
                .all(|device| device.held_bytes == 0)
            {
                known_pair(u64::MAX / 2, u64::MAX / 2)
            } else {
                known_pair(u64::MAX / 2, SUPPORT_RESERVE_BYTES + 1)
            }
        },
        &health,
    );
    let Err(StartupError::Admission(CapacityRefusal::OverBudget { device, .. })) = result else {
        panic!("expected the fresh-budget refusal, got {:?}", result.err());
    };
    assert_eq!(device, DeviceId(1));
    assert!(matches!(health.state(), EngineState::Starting));
}

// ---- the served-family list of website/docs/serve/api.md ------------------------------------------

const SERVED_BEGIN: &str = "<!-- generated:served-families:begin -->";
const SERVED_END: &str = "<!-- generated:served-families:end -->";
const SERVED_REGEN_ENV: &str = "POOT_SERVE_SERVED_REGEN";

/// What the engine plan said about one registered family's fixture checkpoint.
enum Verdict {
    Serves,
    Refuses(String),
}

/// `fixture` as an HF checkpoint directory: its config, safetensors, optional generation and
/// preprocessor configs, and a word-level tokenizer over its 48-token vocabulary.
fn write_family_checkpoint(
    label: &str,
    fixture: &poot_models::registry::Fixture,
) -> poot_test_util::UniqueTempPath {
    let dir = poot_test_util::unique_temp_path(format!("poot_serve_served_{label}"));
    std::fs::create_dir_all(&dir).expect("create the checkpoint directory");
    let mut config = fixture.config.clone();
    config["eos_token_id"] = serde_json::json!(0);
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
    if let Some(generation) = &fixture.generation {
        std::fs::write(dir.join("generation_config.json"), generation.to_string())
            .expect("write generation config");
    }
    if let Some(preprocessor) = &fixture.preprocessor {
        std::fs::write(
            dir.join("preprocessor_config.json"),
            preprocessor.to_string(),
        )
        .expect("write preprocessor config");
    }
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
    let words: serde_json::Map<String, serde_json::Value> = (0..48)
        .map(|i| (format!("w{i}"), serde_json::json!(i)))
        .collect();
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": { "type": "WordLevel", "vocab": words, "unk_token": "w0" },
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).expect("write tokenizer");
    dir
}

/// Plan every registered family's fixture checkpoint through `EnginePlan::build` on the reference
/// SPIR-V target with room to spare, and record whether the server would start it.
fn served_verdicts() -> Vec<(String, Verdict)> {
    let registry = poot_models::registry::Registry::builtin().expect("builtin registry");
    let mut verdicts = Vec::new();
    for entry in registry.entries() {
        let fixture = poot_models::test_support::family_fixtures::base(entry.family);
        let label = entry.family.as_str().to_string();
        let dir = write_family_checkpoint(&label, &fixture);
        let handle = Arc::new(
            ModelHandle::load(&dir, &registry, &poot_llm::driver::LoadOptions::default())
                .unwrap_or_else(|error| panic!("{label}: the fixture does not load: {error}")),
        );
        drop(dir);
        let mut args = args(BackendChoice::Wgpu);
        args.embeds = handle.front_end().is_some();
        let (executor, _) = probe(spirv_target(), 0);
        let (started, _) = build_with(&args, &handle, executor, roomy, &EngineHealth::starting());
        verdicts.push((
            label,
            match started {
                Ok(_) => Verdict::Serves,
                // The family's typed refusal of a step shape reads as its reason; any other failure as its message.
                Err(StartupError::Driver(poot_llm::driver::error::DriverError::Unsupported(
                    poot_llm::driver::error::Unsupported::Trace(
                        poot_models::model::TraceError::ShapeUnsupported { reason, .. },
                    ),
                ))) => Verdict::Refuses(format!("refuses the paged serving shape: `{reason:?}`")),
                Err(error) => Verdict::Refuses(error.to_string()),
            },
        ));
    }
    verdicts.sort_by(|a, b| a.0.cmp(&b.0));
    verdicts
}

fn served_region(verdicts: &[(String, Verdict)]) -> String {
    let served: Vec<_> = verdicts
        .iter()
        .filter(|(_, verdict)| matches!(verdict, Verdict::Serves))
        .map(|(family, _)| format!("`{family}`"))
        .collect();
    let mut out = format!(
        "Families the server starts, from the engine plan over each registered family's fixture checkpoint on the reference SPIR-V target:\n\n{}\n",
        served.join(", ")
    );
    let refused: Vec<_> = verdicts
        .iter()
        .filter_map(|(family, verdict)| match verdict {
            Verdict::Refuses(reason) => {
                Some(format!("- `{family}`: {}", reason.replace('|', "\\|")))
            }
            Verdict::Serves => None,
        })
        .collect();
    if !refused.is_empty() {
        out.push_str("\nFamilies the engine plan refuses:\n\n");
        out.push_str(&refused.join("\n"));
        out.push('\n');
    }
    out
}

/// The served-family list of `website/docs/serve/api.md` is the engine plan's verdict (R2-C4-007): each
/// registered family's fixture checkpoint goes through the production `EnginePlan::build`, and the page
/// lists what started. `just serve-served-regen` rewrites the region.
///
/// Mutation: make `Workload::of` refuse every model with a `step` program (`return Workload::Encode ...`
/// for all); the planned list changes and the page differs.
#[test]
fn the_served_family_list_of_the_api_page_is_the_engine_plans_verdict() {
    let path = poot_test_util::repo_root().join("website/docs/serve/api.md");
    let page = std::fs::read_to_string(&path).expect("read the API page");
    let begin = page.find(SERVED_BEGIN).expect("the begin marker") + SERVED_BEGIN.len();
    let end = page.find(SERVED_END).expect("the end marker");
    let rendered = format!(
        "{}\n\n{}\n{}",
        &page[..begin],
        served_region(&served_verdicts()),
        &page[end..]
    );
    if std::env::var_os(SERVED_REGEN_ENV).is_some() {
        std::fs::write(&path, &rendered).expect("write the API page");
        return;
    }
    assert!(
        page == rendered,
        "website/docs/serve/api.md differs from the engine plan's verdict; run `just serve-served-regen`"
    );
}

/// POOT-1661: `EnginePlan::build` prepares `ServingShapes::chain` for a tied single-device
/// generative model (replaying 100% of planned programs with `caps.chain == Some(4)` and exact
/// footprint admission), while refusing a host-fed model (`ChainOnHostFed`, even as default
/// `chain: None` starts cleanly), an encoder-only model (`ChainOnEncoder`, without opening any
/// device), and a multi-device placement (`Incompatible(DecodeChain, PipelinePlacement)`).
///
/// Mutations: hardcode `chain: None` in `shapes_of` (then `plan.caps.chain` is `None`); drop the
/// `ChainOnEncoder` check in `EnginePlan::build` (then encoder starts with `--decode-chain-steps`).
#[test]
fn engine_plan_with_decode_chain_prepares_tied_model_and_refuses_host_fed_encoder_and_group() {
    use poot_llm::driver::error::InvalidOptions;
    use poot_llm::driver::{Feature, Incompatible};

    let depth = NonZeroUsize::new(4).unwrap();

    // 1. Tied generative model with `chain: Some(4)` fits, replays all planned programs, and
    //    publishes `caps.chain == Some(4)`.
    let (tied, _) = crate::tests::qwen2_fixture::tied_qwen2();
    let (executor, _) = probe(spirv_target(), 0);
    let health = EngineHealth::starting();
    let (started, opened) = build_with(
        &args(BackendChoice::Wgpu).with_decode_chain_steps(Some(depth)),
        &tied,
        executor,
        roomy,
        &health,
    );
    let Started { plan, driver } = started.expect("tied model starts with decode chain");
    assert_eq!(opened.len(), 1);
    assert_eq!(plan.caps.chain, Some(depth));
    assert_eq!(
        driver.stats().compiles,
        0,
        "serving driver replays every planned chain program without recompiling"
    );
    assert_eq!(driver.stats().replayed, driver.stats().entries_added);

    // 2. Host-fed (untied) model starts cleanly by default (`chain: None`) and refuses `chain: Some(4)`
    //    with `InvalidOptions::ChainOnHostFed`.
    let (untied, _) = crate::tests::qwen2_fixture::qwen2();
    let (executor, _) = probe(spirv_target(), 0);
    let (default_ok, _) = build_with(
        &args(BackendChoice::Wgpu),
        &untied,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    let default_started = default_ok.expect("untied model starts with default chain: None");
    assert_eq!(default_started.plan.caps.chain, None);

    let (executor, _) = probe(spirv_target(), 0);
    let (refused_host_fed, _) = build_with(
        &args(BackendChoice::Wgpu).with_decode_chain_steps(Some(depth)),
        &untied,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    assert!(
        matches!(
            refused_host_fed,
            Err(StartupError::Driver(DriverError::InvalidOptions(
                InvalidOptions::ChainOnHostFed
            )))
        ),
        "expected ChainOnHostFed, got {:?}",
        refused_host_fed.err()
    );

    // 3. Encoder-only model with `chain: Some(4)` refuses `StartupError::ChainOnEncoder` before opening.
    let encoder = crate::tests::encoder_routes::encoder_handle(None);
    let (executor, _) = probe(spirv_target(), 0);
    let (refused_encoder, opened) = build_with(
        &args(BackendChoice::Wgpu).with_decode_chain_steps(Some(depth)),
        &encoder,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    assert!(
        matches!(refused_encoder, Err(StartupError::ChainOnEncoder)),
        "expected ChainOnEncoder, got {:?}",
        refused_encoder.err()
    );
    assert!(
        opened.is_empty(),
        "encoder refusal happens before opening any device"
    );

    // 4. Multi-device pipeline placement with `chain: Some(4)` refuses via the feature table.
    let loaded = Arc::new(Mutex::new(HashSet::new()));
    let refused_pipeline = build_group(
        &group_args(pipeline_over_two()).with_decode_chain_steps(Some(depth)),
        &tied,
        group(&loaded),
        |_| known_pair(u64::MAX / 2, u64::MAX / 2),
        &EngineHealth::starting(),
    );
    assert!(
        matches!(
            refused_pipeline,
            Err(StartupError::Driver(DriverError::Unsupported(
                Unsupported::Incompatible(Incompatible {
                    first: Feature::DecodeChain,
                    second: Feature::PipelinePlacement,
                    ..
                })
            )))
        ),
        "expected Incompatible(DecodeChain, PipelinePlacement), got {:?}",
        refused_pipeline.err()
    );
}

/// POOT-1794 SC-001: `EnginePlan::build` and `domain` align `Workload::Generate` `max_seq` to
/// `ModelHandle::paged_capacity_granule()` (`lcm(prefill_granule, BLOCK_SIZE, all Blocked ratios)`),
/// including when a `StateRole::Blocked` ratio exceeds `BLOCK_SIZE = 16` (`ratio = 32` on real
/// `Qwen4-35B-A3B`) and `--max-seq` or `max_positions` is off-granule.
///
/// Mutation: align only to `BLOCK_SIZE = 16` (or pass raw `args.max_seq` to `DriverOptions`);
/// `--max-seq 48` and `--max-seq 200` on `qwen4exp` (`ratio = 32`) fail startup with
/// `ShapeReason::Granule { granule: 32 }` or `PagedCapacityNotWholeBlocks`.
#[test]
fn engine_plan_aligns_paged_max_seq_and_domain_to_blocked_state_granule() {
    let mut fixture = poot_models::test_support::family_fixtures::base(
        poot_models::model::FamilyKey::new("qwen4exp"),
    );
    fixture.config["text_config"]["indexer_compress_ratio"] = serde_json::json!(32);
    fixture.config["text_config"]["indexer_budget"] = serde_json::json!(64);
    fixture.config["text_config"]["max_position_embeddings"] = serde_json::json!(500);
    let dir = write_family_checkpoint("qwen4exp_ratio32", &fixture);
    let registry = poot_models::registry::Registry::builtin().expect("builtin registry");
    let handle = Arc::new(
        ModelHandle::load(&dir, &registry, &poot_llm::driver::LoadOptions::default())
            .expect("qwen4exp ratio=32 fixture loads"),
    );
    drop(dir);
    assert_eq!(handle.paged_capacity_granule().get(), 32);

    // 1. `--max-seq 48` (a multiple of BLOCK_SIZE = 16, NOT of ratio = 32) rounds up to 64.
    let args_48 = args(BackendChoice::Wgpu)
        .with_shape(Some(NonZeroUsize::MIN), NonZeroUsize::new(48).unwrap());
    let health = EngineHealth::starting();
    let (executor, _) = probe(spirv_target(), 0);
    let (started_48, _) = build_with(&args_48, &handle, executor, roomy, &health);
    let started_48 = started_48.expect("max_seq = 48 aligns up to 64 and starts");
    assert_eq!(started_48.plan.caps.max_seq.get(), 64);
    assert_eq!(
        health.state(),
        EngineState::Serving {
            backend: "spirv-vulkan".to_string(),
            rows: 1,
            max_seq: 64,
        }
    );

    // 2. `--max-seq 600` clamped to `max_positions = 500` aligns down to `480` (`15 * 32`), and
    // every search candidate in `domain` (`480 -> 224 -> 128`) is a multiple of 32 and 16.
    let args_600 = args(BackendChoice::Wgpu).with_shape(
        Some(NonZeroUsize::new(2).unwrap()),
        NonZeroUsize::new(600).unwrap(),
    );
    let search = candidates(&handle, &args_600);
    let mut seqs: Vec<(usize, usize)> = search
        .iter()
        .map(|c| (c.rows.get(), c.max_seq.get()))
        .collect();
    seqs.dedup();
    assert_eq!(
        seqs,
        [(2, 480), (2, 224), (2, 128), (1, 480), (1, 224), (1, 128)]
    );
    assert!(
        search.iter().all(|c| c.max_seq.get().is_multiple_of(32)),
        "every candidate must be aligned to lcm(1, 16, 32) = 32"
    );

    // Tight budget admitting only the smallest `(1, 128)` candidate walks the full aligned domain
    // without a single trace granule refusal.
    let smallest_bytes = live_total(&handle, search.last().unwrap());
    let tight = |_: &Observation| known(smallest_bytes + SUPPORT_RESERVE_BYTES);
    let (executor, _) = probe(spirv_target(), 0);
    let (fitted, _) = build_with(
        &args_600,
        &handle,
        executor,
        tight,
        &EngineHealth::starting(),
    );
    let fitted = fitted.expect("tight budget settles on (1, 128)");
    assert_eq!(
        fitted.plan.workload,
        Workload::Generate {
            rows: NonZeroUsize::MIN,
            max_seq: NonZeroUsize::new(128).unwrap(),
        }
    );
}

/// POOT-1796 SC-001: `EnginePlan::build` selects a concurrency-, LLC-, and budget-aware prefill
/// chunk (512 when `rows > 1` with `[1, 2, 4]` decode row buckets and single-row multi-token
/// prefill, 2048 when `rows == 1` and LLC is unconstrained, capped below 2048 when `DeviceCaps::llc`
/// saturates), steps `prefill_chunk` down under tight memory before shrinking `max_seq` or `rows`,
/// honors an explicit `--prefill-chunk` override, and refuses invalid overrides before opening any
/// device (`PrefillChunkOnEncoder`, `PrefillChunkAboveMaxSeq`, `ChunkNotGranuleAligned`).
///
/// Mutations:
/// - Restore fixed `PREFILL_CHUNK_TOKENS = 128`; default auto chunk assertions (`512` at `rows = 4`,
///   `2048` at `rows = 1`) go red.
/// - Omit per-`(rows, max_seq)` chunk halving in `domain`; the `bytes_256` budget shrinks `max_seq`
///   to `512` instead of keeping `(rows = 4, max_seq = 1024)` at chunk `256`.
/// - Skip `Planner::cap_auto_prefill_chunks`; the tiny-LLC `rows = 1` target prepares `2048` instead
///   of capping to `128`.
#[test]
fn engine_plan_selects_budget_and_llc_aware_prefill_chunk_and_steps_chunk_down_before_max_seq_or_rows()
 {
    let tiny_of = |positions: u32| {
        let path = crate::tests::write_tiny_gguf_of(positions);
        let hdl = load_handle(&path);
        let _ = std::fs::remove_file(&path);
        assert!(hdl.schema().encode().is_none());
        hdl
    };
    let model_4k = tiny_of(4096);

    // 1a. Default `rows = None` (`rows = 4, max_seq = 4096`): prepares `[1, 2, 4]` decode buckets
    // and caps auto prefill chunk at `512` to protect concurrent decode ITL tail latency, with 0
    // serving-time recompilations.
    let default_args = EngineArgs::new(BackendChoice::Wgpu, DraftPolicy::Off);
    let (executor, _) = probe(spirv_target(), 0);
    let (started_default, _) = build_with(
        &default_args,
        &model_4k,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    let Started {
        plan: plan_default,
        driver: driver_default,
    } = started_default.expect("default rows=4 max_seq=4096 builds");
    assert_eq!(
        plan_default.workload,
        Workload::Generate {
            rows: NonZeroUsize::new(4).unwrap(),
            max_seq: NonZeroUsize::new(4096).unwrap(),
        }
    );
    let rows_default: Vec<usize> = plan_default
        .caps
        .row_counts
        .iter()
        .map(|r| r.get())
        .collect();
    assert_eq!(rows_default, [1, 2, 4]);
    assert_eq!(plan_default.caps.widths.last().map(|w| w.get()), Some(512));
    assert_eq!(driver_default.stats().compiles, 0);
    assert_eq!(
        driver_default.stats().replayed,
        driver_default.stats().entries_added
    );

    // 1b. Single-row (`rows = 1, max_seq = 4096`) with unknown LLC (`Calibrated::PORTABLE`)
    // prepares up to `2048`, whereas `Calibrated::STRIX_HALO_VULKAN` (`32 MiB` LLC) caps a
    // wide-arena model (`inter = 9728`) below `2048` via `Planner::cap_auto_prefill_chunks`.
    let wide_dense = {
        use poot_load::gguf::GgufValue;
        use std::os::unix::fs::FileExt;
        let (h, inter, vocab) = (2560u64, 9728u64, 32u64);
        let shapes = [
            ("token_embd.weight", vec![h, vocab]),
            ("output.weight", vec![h, vocab]),
            ("output_norm.weight", vec![h]),
            ("blk.0.attn_q.weight", vec![h, h]),
            ("blk.0.attn_k.weight", vec![h, h]),
            ("blk.0.attn_v.weight", vec![h, h]),
            ("blk.0.attn_output.weight", vec![h, h]),
            ("blk.0.attn_q.bias", vec![h]),
            ("blk.0.attn_k.bias", vec![h]),
            ("blk.0.attn_v.bias", vec![h]),
            ("blk.0.attn_norm.weight", vec![h]),
            ("blk.0.ffn_norm.weight", vec![h]),
            ("blk.0.ffn_gate.weight", vec![h, inter]),
            ("blk.0.ffn_up.weight", vec![h, inter]),
            ("blk.0.ffn_down.weight", vec![inter, h]),
        ];
        let kvs = vec![
            ("general.architecture", GgufValue::Str("qwen2".into())),
            ("qwen2.embedding_length", GgufValue::U32(h as u32)),
            ("qwen2.block_count", GgufValue::U32(1)),
            ("qwen2.attention.head_count", GgufValue::U32(20)),
            ("qwen2.attention.head_count_kv", GgufValue::U32(20)),
            ("qwen2.feed_forward_length", GgufValue::U32(inter as u32)),
            ("qwen2.context_length", GgufValue::U32(4096)),
            ("tokenizer.ggml.eos_token_id", GgufValue::U32(0)),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(
                    (0..vocab)
                        .map(|i| GgufValue::Str(format!("t{i}")))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges",
                GgufValue::Array(vec![GgufValue::Str("t0 t1".into())]),
            ),
        ];
        let gstr = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        let mut head = b"GGUF".to_vec();
        head.extend(3u32.to_le_bytes());
        head.extend((shapes.len() as u64).to_le_bytes());
        head.extend((kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            gstr(&mut head, k);
            match v {
                GgufValue::U32(x) => {
                    head.extend(4u32.to_le_bytes());
                    head.extend(x.to_le_bytes());
                }
                GgufValue::Str(s) => {
                    head.extend(8u32.to_le_bytes());
                    gstr(&mut head, s);
                }
                GgufValue::Array(items) => {
                    head.extend(9u32.to_le_bytes());
                    head.extend(8u32.to_le_bytes());
                    head.extend((items.len() as u64).to_le_bytes());
                    for item in items {
                        let GgufValue::Str(s) = item else {
                            unreachable!()
                        };
                        gstr(&mut head, s);
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut offset = 0u64;
        for (name, ne) in &shapes {
            offset = offset.next_multiple_of(32);
            gstr(&mut head, name);
            head.extend((ne.len() as u32).to_le_bytes());
            for d in ne {
                head.extend(d.to_le_bytes());
            }
            head.extend(0u32.to_le_bytes()); // F32
            head.extend(offset.to_le_bytes());
            offset += ne.iter().product::<u64>() * 4;
        }
        while !head.len().is_multiple_of(32) {
            head.push(0);
        }
        let path = std::env::temp_dir().join(format!(
            "poot_serve_wide_qwen2_{}.gguf",
            crate::tests::unique_fixture_suffix()
        ));
        let file = std::fs::File::create(&path).unwrap();
        file.write_all_at(&head, 0).unwrap();
        file.set_len(head.len() as u64 + offset.next_multiple_of(32))
            .unwrap();
        let hdl = load_handle(&path);
        let _ = std::fs::remove_file(&path);
        hdl
    };
    let single_row_args = default_args
        .clone()
        .with_shape(Some(NonZeroUsize::MIN), NonZeroUsize::new(4096).unwrap());
    let mut portable_target = spirv_target();
    gpu_caps_mut(&mut portable_target).perf_calibration =
        poot_target::calibration::Calibrated::Portable;
    let (executor, _) = probe(portable_target, 0);
    let (started_single, _) = build_with(
        &single_row_args,
        &wide_dense,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    let started_single = started_single.expect("rows=1 max_seq=4096 with unknown LLC builds");
    assert_eq!(
        started_single.plan.caps.widths.last().map(|w| w.get()),
        Some(2048)
    );

    let (executor, _) = probe(spirv_target(), 0);
    let (started_llc, _) = build_with(
        &single_row_args,
        &wide_dense,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    let started_llc = started_llc.expect("rows=1 with 32 MiB Strix Halo LLC builds");
    let capped_chunk = started_llc
        .plan
        .caps
        .widths
        .last()
        .expect("prefill widths")
        .get();
    assert!(
        capped_chunk < 2048,
        "32 MiB LLC must cap wide-arena auto prefill chunk below 2048, got {capped_chunk}"
    );

    // 2. Tight-budget step-down on a generation-only model (`schema().encode().is_none()`, where
    // prefill chunk width determines peak workspace): at `(rows = 4, max_seq = 1024)`, a budget
    // equal to the `chunk = 256` candidate (`< bytes_512`) steps `prefill_chunk` down from `512`
    // to `256` while preserving `rows = 4` and `max_seq = 1024`.
    let model_1k = tiny_of(1024);
    let args_1k = EngineArgs::new(BackendChoice::Wgpu, DraftPolicy::Off).with_shape(
        Some(NonZeroUsize::new(4).unwrap()),
        NonZeroUsize::new(1024).unwrap(),
    );
    let dom_1k = candidates(&model_1k, &args_1k);
    assert_eq!(
        (
            dom_1k[0].rows.get(),
            dom_1k[0].max_seq.get(),
            dom_1k[0].prefill_chunk.get()
        ),
        (4, 1024, 512)
    );
    assert_eq!(
        (
            dom_1k[1].rows.get(),
            dom_1k[1].max_seq.get(),
            dom_1k[1].prefill_chunk.get()
        ),
        (4, 1024, 256)
    );
    let bytes_512 = live_total(&model_1k, &dom_1k[0]);
    let bytes_256 = live_total(&model_1k, &dom_1k[1]);
    assert!(
        bytes_256 < bytes_512,
        "smaller prefill chunk must reduce live workspace: 256={bytes_256} vs 512={bytes_512}"
    );
    let (executor, _) = probe(spirv_target(), 0);
    let (fitted_256, _) = build_with(
        &args_1k,
        &model_1k,
        executor,
        |_| known(bytes_256 + SUPPORT_RESERVE_BYTES),
        &EngineHealth::starting(),
    );
    let fitted_256 = fitted_256.expect("chunk=256 fits tight budget at rows=4 max_seq=1024");
    assert_eq!(
        fitted_256.plan.workload,
        Workload::Generate {
            rows: NonZeroUsize::new(4).unwrap(),
            max_seq: NonZeroUsize::new(1024).unwrap(),
        }
    );
    assert_eq!(
        fitted_256.plan.caps.widths.last().map(|w| w.get()),
        Some(256)
    );

    // 3a. Explicit `--prefill-chunk` override (`1024` at `rows = 4`, overriding the `512`
    // multi-row auto cap, and `256` at `rows = 4`).
    for explicit in [256usize, 1024] {
        let override_args = args_1k
            .clone()
            .with_prefill_chunk(NonZeroUsize::new(explicit));
        let (executor, _) = probe(spirv_target(), 0);
        let (started_override, _) = build_with(
            &override_args,
            &model_1k,
            executor,
            roomy,
            &EngineHealth::starting(),
        );
        let started_override = started_override.expect("explicit --prefill-chunk builds");
        assert_eq!(
            started_override.plan.caps.widths.last().map(|w| w.get()),
            Some(explicit)
        );
    }

    // 3b. Typed pre-device refusals on invalid `--prefill-chunk`: encoder-only model, above aligned
    // `max_seq`, and off-granule (`chunk = 5` vs `prefill_granule = 4`).
    let encoder = crate::tests::encoder_routes::encoder_handle(None);
    let (executor, _) = probe(spirv_target(), 0);
    let (refused_encoder, opened_enc) = build_with(
        &default_args
            .clone()
            .with_prefill_chunk(NonZeroUsize::new(128)),
        &encoder,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    assert!(
        matches!(refused_encoder, Err(StartupError::PrefillChunkOnEncoder)),
        "expected PrefillChunkOnEncoder, got {:?}",
        refused_encoder.err()
    );
    assert!(opened_enc.is_empty());

    let (executor, _) = probe(spirv_target(), 0);
    let (refused_above, opened_above) = build_with(
        &default_args
            .clone()
            .with_shape(None, NonZeroUsize::new(256).unwrap())
            .with_prefill_chunk(NonZeroUsize::new(512)),
        &model_4k,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    assert!(
        matches!(
            refused_above,
            Err(StartupError::PrefillChunkAboveMaxSeq {
                chunk: 512,
                max_seq: 256,
            })
        ),
        "expected PrefillChunkAboveMaxSeq, got {:?}",
        refused_above.err()
    );
    assert!(opened_above.is_empty());

    let mut granule_fixture = poot_models::test_support::family_fixtures::base(
        poot_models::model::FamilyKey::new("deepseek4"),
    );
    granule_fixture.config["max_position_embeddings"] = serde_json::json!(256);
    let dir = write_family_checkpoint("deepseek4_granule4", &granule_fixture);
    let registry = poot_models::registry::Registry::builtin().expect("builtin registry");
    let granule_handle = Arc::new(
        ModelHandle::load(&dir, &registry, &poot_llm::driver::LoadOptions::default())
            .expect("deepseek4 fixture loads"),
    );
    drop(dir);
    let g = granule_handle.config().prefill_granule.get();
    assert!(g > 1, "deepseek4 declares prefill_granule > 1 (got {g})");
    let (executor, _) = probe(spirv_target(), 0);
    let (refused_granule, opened_granule) = build_with(
        &default_args
            .clone()
            .with_shape(None, NonZeroUsize::new(256).unwrap())
            .with_prefill_chunk(NonZeroUsize::new(g + 1)),
        &granule_handle,
        executor,
        roomy,
        &EngineHealth::starting(),
    );
    assert!(
        matches!(
            refused_granule,
            Err(StartupError::Driver(DriverError::InvalidOptions(
                InvalidOptions::ChunkNotGranuleAligned { chunk, granule }
            ))) if chunk == g + 1 && granule == g
        ),
        "expected ChunkNotGranuleAligned, got {:?}",
        refused_granule.err()
    );
    assert!(opened_granule.is_empty());
}
