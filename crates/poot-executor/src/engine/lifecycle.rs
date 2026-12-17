//! The engine's moves of the one step lifecycle ([`crate::step::run_step`]).

use crate::device::Device;
use crate::engine::Engine;
use crate::error::ExecError;
use crate::step::{Enqueued, StepLifecycle, StepMeasurement};
use crate::{EntryId, ExecutableId, HostSync, LateInputs, StepInputs};
use poot_graph_ir::SlotKey;
use poot_profile::HostTiming;

impl<D: Device> StepLifecycle for Engine<D> {
    fn bind_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &[SlotKey],
    ) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        if self.executables.get(exe)?.needs_reset {
            return Err(ExecError::NeedsReset(exe));
        }
        self.execution
            .bind(&mut self.executables, exe, entry, inputs, late)
    }

    /// The stages share one in-order queue, so ordering between them needs no inter-stage wait here.
    /// Any fence wait a backend's `replay` itself performs (such as raw Vulkan) is reported through
    /// [`Device::blocked_time`], while the drain at a program's host sync point is counted in
    /// [`ExecutorStats::sync_wait_ns`](crate::ExecutorStats::sync_wait_ns).
    fn enqueue_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<Enqueued, ExecError> {
        let replay = self.execution.enqueue(
            &mut self.executables,
            self.kernels.loaded(),
            exe,
            entry,
            sync,
            late,
        )?;
        Ok(Enqueued {
            replay,
            waited: std::time::Duration::ZERO,
        })
    }

    fn complete_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<std::time::Duration, ExecError> {
        self.execution
            .complete(&mut self.executables, &mut self.residency, exe, entry)
    }

    fn measure_step(
        &mut self,
        _exe: ExecutableId,
        _entry: EntryId,
    ) -> Result<StepMeasurement, ExecError> {
        Ok(StepMeasurement {
            time: self.device().device_time(),
            stages: Vec::new(),
        })
    }

    fn record_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        host: HostTiming,
        measured: &StepMeasurement,
    ) -> Result<(), ExecError> {
        let Self {
            executables, timer, ..
        } = self;
        timer.record(entry.raw(), host, measured, || {
            let e = executables.entry(exe, entry)?;
            Ok(e.stages
                .iter()
                .flat_map(|stage| &stage.steps)
                .map(|step| (step.kind_name, step.label.clone()))
                .collect())
        })
    }
}
