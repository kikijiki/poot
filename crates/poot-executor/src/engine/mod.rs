//! The one generic engine (`Engine<D>` implements the object-safe [`crate::Executor`]).
//!
//! An executable uploads nothing at `load_weights` (the planned lane of a weight is only known once
//! an entry's program is loaded); each `add_entry` binds its consts through the engine's residency
//! map keyed by (store generation, byte range, planned storage), so executables over stores that
//! share a payload share its upload, binds each state to the home a residency plan had allocated at
//! `load_weights` ([`homes`]) or, with no plan, allocates or shares it by (name, aval, storage),
//! allocates one buffer per computed value, loads every plan, and resolves the state commit.
//! A step writes the slots, checks the validation packet, and replays the entry's recording,
//! recording it on the entry's first step.
//!
//! Every `begin`/`dispatch`/`copy`/`finish` sequence runs as one scoped transaction (core review
//! CR30): a failure anywhere in it calls `Device::abort` exactly once. A failure that may have
//! mutated state marks the executable [`crate::ExecError::NeedsReset`]; a failure to clean up after
//! abort poisons the whole engine (`Device::abort` itself can never run again once poisoned - one
//! engine drives one device, so there is nothing left to recover).
//!
//! [`Engine`] composes five components, each the owner of its own state:
//!
//! - the executables it holds, loaded and retired ([`executables`], over the data model of [`program`]);
//! - the kernel table: loaded kernels, the compiler and the device's compile facts ([`kernels`]);
//! - the weight residency: the uploads executables share ([`residency`]);
//! - execution: the device and every operation of a step on it ([`execution`]);
//! - the step timer ([`crate::step`]).
//!
//! [`load`] builds one entry by borrowing the first three and execution's device.

mod alloc;
mod chain;
mod executables;
mod execution;
mod homes;
mod kernels;
mod lifecycle;
mod load;
mod program;
mod residency;
mod seams;

#[cfg(test)]
mod arena_slot_alloc_tests;
#[cfg(test)]
mod f16_packed_weight_upload_tests;
#[cfg(test)]
mod kernel_identity_tests;
#[cfg(test)]
mod weight_source_tests;

pub(crate) use execution::{Outgoing, StageSeams};
pub(crate) use load::{EntryPart, SharedBytes};

use crate::binder::WeightBinder;
use crate::device::Device;
use crate::engine::executables::Executables;
use crate::engine::execution::Execution;
use crate::engine::kernels::KernelTable;
use crate::engine::program::Loaded;
use crate::engine::residency::WeightResidency;
use crate::error::{DeviceError, DeviceLoadError, ExecError, HomeError, UnsupportedProgram};
use crate::shared_kernels::{SharedKernels, SharedKernelsMismatch};
use crate::step::{StepTimer, run_step};
use crate::timing::TimingOptions;
use crate::{
    ChainFeed, ChainOutputs, ChainStep, DeviceMemory, DeviceTimingUnmeasured, EntryId,
    ExecutableId, Executor, ExecutorStats, HostSync, HostedResidency, LateInputs, NoLate,
    OutputSource, RegionLoader, StateScope, StepInputs, StepOutputs,
};
use poot_graph_plan::CompileLimits;
use poot_graph_plan::multi_device::ResidencyPlan;
use poot_graph_plan::multi_device::topology::DeviceId;
use poot_graph_plan::staged::{StagedProgram, TargetSet};
use poot_quant::weights::WeightStore;
use poot_runtime_common::DeviceIdentity;
use poot_tensor::DType;
use poot_weights::WeightMap;
use std::rc::Rc;
use std::sync::Arc;

/// The one executor over every backend: it owns one [`Device`], the executables loaded onto it, and
/// the kernel, residency and timing state they share. It implements the object-safe [`Executor`]
/// contract; everything backend-specific stays behind `D`.
pub struct Engine<D: Device> {
    // Field order is drop order: executables (and their recordings and buffers) drop before the
    // kernels they were recorded with, and both before the device, which execution owns.
    executables: Executables<D>,
    kernels: KernelTable<D>,
    residency: WeightResidency<D>,
    execution: Execution<D>,
    /// The device this engine drives: `add_entry` refuses a stage placed on another
    /// ([`ExecError::Placement`]); the stages of one program all run on it, in order. A standalone
    /// engine is device 0; a coordinator opens one engine per device of its target set.
    id: DeviceId,
    /// Card 552: bounded typed timing, built from this engine's own host-side `Instant` spans and
    /// the device's own [`crate::DeviceTime`]; the host-wall partition is always recorded (it costs only
    /// `Instant::now()` calls, never an extra device synchronization).
    timer: StepTimer,
    /// Residency policy for off-device `HOSTED_ROWS` weight tables.
    hosted_residency: HostedResidency,
}

pub(crate) fn device_error<E: std::error::Error + Send + Sync + 'static>(
    backend: &'static str,
) -> impl Fn(E) -> ExecError {
    move |source| {
        ExecError::from(DeviceError {
            backend,
            source: Box::new(source),
        })
    }
}

impl<D: Device> Engine<D> {
    /// An engine with the default [`TimingOptions::CountersOnly`] (no behavior change from before
    /// Card 552: cumulative counters are always tracked, no per-dispatch detail is retained).
    pub fn new(device: D) -> Self {
        Self::assemble(device, TimingOptions::CountersOnly)
    }

    /// An engine whose bounded timing detail follows `timing` (Card 552: how much this engine retains and
    /// reports; the device was opened with or without device timing).
    ///
    /// # Errors
    ///
    /// [`DeviceTimingUnmeasured`] when `timing` asks for detail and `device` does not measure device time
    /// ([`Device::measures_device_time`]).
    pub fn with_timing(device: D, timing: TimingOptions) -> Result<Self, DeviceTimingUnmeasured> {
        timing.admit(device.measures_device_time(), device.backend_name())?;
        Ok(Self::assemble(device, timing))
    }

    fn assemble(device: D, timing: TimingOptions) -> Self {
        let target = device.target().id();
        Self {
            executables: Executables::new(),
            kernels: KernelTable::new(target),
            residency: WeightResidency::new(),
            execution: Execution::new(device),
            id: DeviceId(0),
            timer: StepTimer::new(target, timing),
            hosted_residency: HostedResidency::default(),
        }
    }

    /// Configure how off-device `HOSTED_ROWS` weight tables use host memory when entries bind.
    #[must_use]
    pub fn with_hosted_residency(mut self, residency: HostedResidency) -> Self {
        self.hosted_residency = residency;
        self
    }

    /// This engine resolves kernels through `kernels`, shared with the other engines built over it: a
    /// kernel any of them already resolved is reused, not resolved again. For a planning pass, whose
    /// candidates each own an engine over mostly the same kernels.
    ///
    /// # Errors
    ///
    /// [`SharedKernelsMismatch`] when `kernels` is bound to another backend than this device's.
    pub fn with_shared_kernels(
        mut self,
        kernels: SharedKernels,
    ) -> Result<Self, SharedKernelsMismatch> {
        let engine = self.execution.device().target().id();
        self.kernels.share(kernels, engine)?;
        Ok(self)
    }

    /// The device this engine drives, for a caller that needs the backend's own handle or counters.
    pub fn device(&self) -> &D {
        self.execution.device()
    }

    /// This engine as the driver of device `id`, for a coordinator that opens one engine per device.
    pub(crate) fn on_device(mut self, id: DeviceId) -> Self {
        self.id = id;
        self
    }

    pub(crate) fn device_mut(&mut self) -> &mut D {
        self.execution.device_mut()
    }

    /// This planning engine planning for a device whose compile facts are `facts` (POOT-1505): the capacity planner
    /// plans on a recording device with no compiler, and its plans must be the ones the real device's driver makes,
    /// so the real device's NPU lowering and register feedback stand in for the recorder's none.
    #[must_use]
    pub fn planning_for(mut self, facts: poot_graph_plan::DeviceFacts) -> Self {
        self.plan_for(facts);
        self
    }

    /// [`Self::planning_for`] on an engine a coordinator owns.
    pub(crate) fn plan_for(&mut self, facts: poot_graph_plan::DeviceFacts) {
        self.kernels.plan_for(facts);
    }

    /// What this engine's device brings to a compile under `limits` ([`Executor::device_options`]).
    pub(crate) fn device_facts(&self, limits: CompileLimits) -> poot_graph_plan::DeviceFacts {
        self.kernels.facts(self.execution.device(), limits)
    }
}

impl<D: Device> OutputSource for Engine<D> {
    fn read_output(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        self.execution
            .read_output(&self.executables, exe, entry, out)
    }

    fn output_bytes(&self, exe: ExecutableId, entry: EntryId) -> Result<usize, ExecError> {
        Ok(self.executables.entry(exe, entry)?.output_bytes)
    }

    fn output_host(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(DType, Vec<usize>), ExecError> {
        self.executables
            .entry(exe, entry)?
            .output_host
            .clone()
            .ok_or_else(|| DeviceLoadError::from(UnsupportedProgram::PackedHostOutput).into())
    }
}

impl<D: Device> Executor for Engine<D> {
    fn target_set(&self) -> TargetSet {
        TargetSet::single(self.id, self.device().target())
    }

    fn device_memory(&self) -> Vec<DeviceMemory> {
        vec![DeviceMemory {
            device: self.id,
            free_bytes: self.device().free_memory_bytes(),
            live: self.device().memory(),
        }]
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.device().free_memory_bytes()
    }

    fn device_identity(&self) -> Option<DeviceIdentity> {
        self.device().identity()
    }

    fn region_loader(&self, device: DeviceId) -> Option<Rc<dyn RegionLoader>> {
        (device == self.id)
            .then(|| self.device().region_loader().cloned())
            .flatten()
    }

    fn device_options(&self, limits: CompileLimits) -> poot_graph_plan::DeviceOptions {
        poot_graph_plan::DeviceOptions::single(self.id, self.device_facts(limits))
    }

    fn set_hosted_residency(&mut self, residency: HostedResidency) {
        self.hosted_residency = residency;
    }

    fn hosted_residency(&self) -> HostedResidency {
        self.hosted_residency
    }

    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        residency: Option<Arc<ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError> {
        self.execution.check_not_poisoned()?;
        weights.check_store(&store).map_err(DeviceLoadError::from)?;
        // One engine drives one device: a plan with a home on any other is a coordinator's.
        for state in residency.iter().flat_map(|plan| plan.states()) {
            let mut devices = state
                .homes
                .iter()
                .flat_map(|home| home.allocation.devices());
            if let Some(device) = devices.find(|&device| device != self.id) {
                return Err(HomeError::ForeignDevice {
                    state: state.name.clone(),
                    device,
                }
                .into());
            }
        }
        let exe = self
            .executables
            .insert(Loaded::new(WeightBinder::new(store, weights)));
        if let Some(plan) = residency {
            for state in plan.states() {
                for home in &state.homes {
                    if let Err(error) = self.allocate_home(exe, state, home) {
                        self.executables.unload(exe)?;
                        return Err(error);
                    }
                }
            }
            self.executables.get_mut(exe)?.residency = Some(plan);
        }
        Ok(exe)
    }

    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.execution.check_not_poisoned()?;
        for (stage, device, _) in program.stages() {
            if device != self.id {
                return Err(ExecError::Placement {
                    stage,
                    program: device,
                    engine: self.id,
                });
            }
        }
        if let Some(plan) = &self.executables.get(exe)?.residency {
            plan.check_program(program).map_err(HomeError::from)?;
        }
        self.add_part(exe, &EntryPart::whole(program))
    }

    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        self.step_late(exe, entry, inputs, &mut NoLate, sync)
    }

    fn step_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[ChainStep<'_, '_>],
        feed: &ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<ChainOutputs<'_>, ExecError> {
        self.run_chain(exe, steps, feed, sync)
    }

    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        run_step(self, exe, entry, inputs, late, sync)
    }

    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        self.execution
            .reset_state(&mut self.executables, exe, scope)
    }

    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        self.execution
            .write_state_range(&mut self.executables, exe, name, row, from, values)
    }

    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        self.executables.get_mut(exe)?.entries.remove(entry)?;
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        let (recordings, replays, stages) = self.executables.stage_stats();
        let counters = self.execution.counters();
        // Card 547a: read the device's own runtime counters, not an engine-side tally over its own
        // bookkeeping, so cross-backend equality is not equal by construction.
        ExecutorStats {
            recordings,
            replays,
            stages,
            memory: self.device().memory(),
            load_memory: self.residency.load_memory(),
            weight_bytes_read: self.residency.bytes_read(),
            syncs: counters.sync.syncs,
            sync_read_bytes: counters.sync.read_bytes,
            sync_wait_ns: counters.sync.wait_ns,
            #[cfg(any(test, feature = "test-support"))]
            pool_refill: counters.sync.pool,
            hosted_rows: counters.hosted.rows,
            hosted_bytes: counters.hosted.bytes,
            hosted_sync_ns: counters.hosted.sync_ns,
            hosted_table_bytes: self.executables.hosted_table_bytes(),
            host_write_bytes: counters.host_write_bytes,
            output_read_bytes: counters.output_read_bytes,
            waits: counters.waits,
            kernels_resolved: self.kernels.resolved(),
            artifact_builds: self.kernels.artifact_builds(),
            artifact_cache_enabled: self.kernels.artifact_cache_enabled(),
            timing: self.timer.snapshot().clone(),
        }
    }

    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        self.executables.unload(exe)?;
        self.residency.release_unused();
        Ok(())
    }
}
