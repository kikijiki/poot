//! The parts of a step a coordinator drives itself, one device at a time: loading a share of a program,
//! binding, recording with the transfers inside the transaction, replaying and completing.

use crate::device::Device;
use crate::engine::execution::check_state_write;
use crate::engine::load::{self, EntryLoader, EntryPart, SharedBytes};
use crate::engine::{Engine, StageSeams};
use crate::error::{DeviceLoadError, ExecError};
use crate::{EntryId, ExecutableId, StepInputs};
use poot_graph_ir::SlotKey;
use poot_graph_plan::IndexSource;
use poot_graph_plan::staged::TransferId;
use std::time::Duration;

impl<D: Device> Engine<D> {
    /// Load `part` as a new entry of `exe`: [`Executor::add_entry`](crate::Executor::add_entry) for the whole program, or one
    /// device's share of a multi-device program for a coordinator's engine.
    pub(crate) fn add_part(
        &mut self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<EntryId, ExecError> {
        // Kernel compiles, weight uploads and allocation of one entry. The entry has no id until it
        // is held, so a refused load closes the span without one.
        let span = tracing::debug_span!(
            "engine.compile",
            device = self.id.0,
            ?exe,
            entry = tracing::field::Empty,
        )
        .entered();
        self.execution.check_not_poisoned()?;
        let loaded = self.executables.get_mut(exe)?;
        // ADR-0103 amendment, boundary 2: no page of a changed (possibly truncated) checkpoint file is
        // read, and nothing is allocated, once the store's mapped files no longer match what was loaded.
        loaded.binder.check_sources()?;
        // CR30-lite: weight_buffer/state_buffer mutate the executable's resident
        // weight/state caches as load_entry walks the program, before the entry itself is ever
        // pushed. Snapshot their lengths so a mid-load refusal rolls back whatever this call newly
        // allocated, instead of leaving an orphaned buffer charged to the executable.
        let (weights_len, state_len, resident_len) = (
            loaded.weights.len(),
            loaded.state.len(),
            loaded.resident.len(),
        );
        // The same check after the reads: the weights `load_entry` uploaded are the bytes the load validated
        // only if the file did not change in between, and a modification is refused like one before the load.
        let mut loader = EntryLoader {
            device: self.execution.device_mut(),
            kernels: &mut self.kernels,
            residency: &mut self.residency,
            loaded,
            hosted_residency: self.hosted_residency,
        };
        let loaded_entry = loader.load_entry(part).and_then(|entry| {
            loader.loaded.binder.check_sources()?;
            Ok(entry)
        });
        let entry = match loaded_entry {
            Ok(entry) => entry,
            Err(e) => {
                loaded.weights.truncate(weights_len);
                loaded.state.truncate(state_len);
                loaded.resident.truncate(resident_len);
                self.residency.release_unused();
                return Err(e);
            }
        };
        self.residency.record_uploaded();
        let id = loaded.entries.insert(entry);
        span.record("entry", id.raw());
        Ok(id)
    }

    /// What loading `part` as a new entry of `exe` would newly allocate of what executables and entries
    /// share ([`SharedBytes`]), sized from the program and the store's index: nothing is read from the
    /// checkpoint and nothing is allocated.
    pub(crate) fn new_shared_bytes(
        &self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<SharedBytes, ExecError> {
        load::new_shared_bytes(self.executables.get(exe)?, &self.residency, part)
    }

    /// Wait for everything enqueued so far for the step of `exe` under way: the host's ordering between
    /// a producing stage here and a consumer that shares no event with this device. Counted as a host
    /// wait; a failure marks `exe` as needing a reset. Returns the host time spent waiting.
    pub(crate) fn host_wait(&mut self, exe: ExecutableId) -> Result<Duration, ExecError> {
        self.execution
            .drain(&mut self.executables, &mut self.residency, exe)
    }

    /// Read the first `out.len()` bytes of the value transfer `transfer_id` carries from this device,
    /// after [`Self::host_wait`] proved its stage complete and before a later stage of this device is
    /// replayed (the stages of an entry share arena buffers).
    pub(crate) fn read_export(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        self.execution
            .read_export(&mut self.executables, exe, entry, transfer_id, out)
    }

    /// Write `bytes` to the start of the buffer transfer `transfer_id` delivers into on this device,
    /// before the consuming stage is replayed.
    pub(crate) fn write_import(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        self.execution
            .write_import(&mut self.executables, exe, entry, transfer_id, bytes)
    }

    /// Whether [`Executor::write_state_range`](crate::Executor::write_state_range) of these arguments
    /// would be accepted, without writing anything: a coordinator asks every home before it writes one.
    pub(crate) fn check_state_write(
        &self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        let loaded = self.executables.get(exe)?;
        check_state_write(&loaded.state, name, row, from, values).map(drop)
    }

    /// Whether a step of `entry` takes an input for `key`: one of its slots, or the step input a hosted
    /// gather reads its ids from.
    pub(crate) fn takes_input(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        key: &SlotKey,
    ) -> Result<bool, ExecError> {
        let e = self.executables.entry(exe, entry)?;
        Ok(e.slots.iter().any(|slot| &slot.key == key)
            || e.hosted
                .iter()
                .any(|site| matches!(&site.index, IndexSource::Step(step) if step == key)))
    }

    /// Dispatches stage `stage_idx` of `entry` replays per step.
    pub(crate) fn stage_dispatches(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<usize, ExecError> {
        Ok(self.executables.entry(exe, entry)?.stages[stage_idx]
            .steps
            .len())
    }

    /// The `(kind_name, label)` of each dispatch stage `stage_idx` of `entry` replays, in replay order:
    /// what a device measurement's dispatch indices name.
    pub(crate) fn stage_dispatch_names(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<Vec<(&'static str, String)>, ExecError> {
        Ok(self.executables.entry(exe, entry)?.stages[stage_idx]
            .steps
            .iter()
            .map(|step| (step.kind_name, step.label.clone()))
            .collect())
    }

    /// The buffer transfer `transfer_id` delivers into on this device.
    pub(crate) fn import_buffer(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
    ) -> Result<&D::Buffer, ExecError> {
        let e = self.executables.entry(exe, entry)?;
        let import = e
            .imports
            .iter()
            .find(|import| import.transfer_id == transfer_id)
            .ok_or(DeviceLoadError::UnknownHandle)?;
        Ok(import.buffer.of(&e.locals))
    }

    /// Bind a step's inputs: [`Execution::bind`](crate::engine::execution::Execution::bind) for a coordinator that splits one step's inputs per device.
    pub(crate) fn bind_inputs(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
    ) -> Result<(), ExecError> {
        self.execution.check_not_poisoned()?;
        if self.executables.get(exe)?.needs_reset {
            return Err(ExecError::NeedsReset(exe));
        }
        self.execution
            .bind(&mut self.executables, exe, entry, inputs, &[])
    }

    /// Record stage `stage_idx` of `entry` as one transaction with `seams` around its walk, and hand
    /// the recording back unpublished: the coordinator publishes every device's recordings together or
    /// none ([`Self::publish_recordings`]). A failure has aborted the device exactly once.
    pub(crate) fn record_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
        seams: &mut dyn StageSeams<D>,
    ) -> Result<D::Recording, ExecError> {
        self.execution.run_transaction(
            &mut self.executables,
            self.kernels.loaded(),
            exe,
            entry,
            stage_idx,
            seams,
        )
    }

    /// Publish one recording per stage of `entry`, in stage order.
    pub(crate) fn publish_recordings(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        recordings: Vec<D::Recording>,
    ) -> Result<(), ExecError> {
        self.executables.publish_recordings(exe, entry, recordings)
    }

    /// Start a step's replays on this device ([`Device::begin_step`]).
    pub(crate) fn begin_replays(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.execution.begin_replays(&mut self.executables, exe)
    }

    /// Submit the recording of stage `stage_idx` of `entry`.
    pub(crate) fn replay_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<poot_profile::ReplayTiming, ExecError> {
        self.execution
            .replay_stage(&mut self.executables, exe, entry, stage_idx)
    }

    /// Run `op` on the device between replays (an event record or wait): a failure aborts the device
    /// and marks `exe` as needing a reset, exactly as a failed replay does.
    pub(crate) fn between_replays<R>(
        &mut self,
        exe: ExecutableId,
        op: impl FnOnce(&mut D) -> Result<R, D::Error>,
    ) -> Result<R, ExecError> {
        self.execution
            .between_replays(&mut self.executables, exe, op)
    }

    /// Count one completed enqueue of `entry`: its replays and each stage's.
    pub(crate) fn count_replay(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        self.executables.count_replay(exe, entry)
    }

    /// Wait for everything this device was handed and check `entry`'s validation packets: the step's
    /// one completion wait on this device.
    pub(crate) fn complete_entry(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        self.execution
            .complete(&mut self.executables, &mut self.residency, exe, entry)
            .map(drop)
    }

    /// Wait for everything this device was ever handed, without a step's validation: a coordinator
    /// calls it on every device before it releases anything another device's graph may still address. A
    /// poisoned engine takes no more work but is waited for like any other: what it was handed before
    /// the failure may still be running.
    pub(crate) fn quiesce(&mut self) -> Result<(), ExecError> {
        self.execution
            .quiesce(&mut self.executables, &mut self.residency)
    }

    /// Mark `exe` as needing a complete reset: a step failed after some of its stages ran.
    pub(crate) fn require_reset(&mut self, exe: ExecutableId) {
        self.executables.mark_needs_reset(exe);
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.execution.is_poisoned()
    }
}
