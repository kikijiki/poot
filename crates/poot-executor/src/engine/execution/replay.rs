//! Enqueueing a recorded entry: its stages in order, with the late inputs and host syncs between them,
//! and the recorded copies that carry a token from one chained step to the next.

use crate::device::Device;
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::Execution;
use crate::engine::program::{ChainLink, Held, resolve};
use crate::error::{DeviceLoadError, ExecError};
use crate::{ChainFeed, EntryId, ExecutableId, HostSync, LateInputs};
use poot_profile::ReplayTiming;
use std::time::Instant;

impl<D: Device> Execution<D> {
    /// Record every stage of `entry` that is not recorded yet, then replay every stage in order and count
    /// the replay. Returns what the replay calls cost the host.
    ///
    /// Recording is all-or-nothing: the stages record into a scratch list and are published
    /// together, so a failure in any stage (after which `Device::abort` ran exactly once) leaves
    /// the entry with no recording at all. Capture executes nothing, so a recording failure never
    /// marks the executable dirty. A replay failure may have run earlier stages' commits and does.
    ///
    /// After a stage that has a sync point the device is drained, the host reads what the point names and
    /// answers with writes, and those land before the next stage is replayed. A device failure aborts and
    /// marks the executable `NeedsReset`; so does a host or write failure, since the stages already
    /// replayed committed state the rest of the step would have.
    pub(in crate::engine) fn enqueue(
        &mut self,
        executables: &mut Executables<D>,
        kernels: &[D::Kernel],
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<ReplayTiming, ExecError> {
        self.record_if_needed(executables, kernels, exe, entry)?;
        self.begin_replays(executables, exe)?;
        let replayed = self.replay_entry(executables, exe, entry, sync, late)?;
        executables.count_replay(exe, entry)?;
        Ok(replayed)
    }

    /// Enqueue every stage of `entry` in order, with the late inputs and host syncs its program has.
    pub(in crate::engine) fn replay_entry(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<ReplayTiming, ExecError> {
        let (stage_count, late_after) = {
            let e = executables.entry(exe, entry)?;
            (e.stages.len(), e.late_after)
        };
        // A program with no late point binds its late inputs before anything runs.
        if late_after.is_none() {
            self.bind_late(executables, exe, entry, late)?;
        }
        let mut replayed = ReplayTiming::default();
        for stage_idx in 0..stage_count {
            replayed.accumulate(self.replay_stage(executables, exe, entry, stage_idx)?);
            if late_after == Some(stage_idx) {
                // The stages before the late point are on the device: the host builds what the rest
                // reads. A failure leaves them enqueued, like a failed sync.
                if let Err(err) = self.bind_late(executables, exe, entry, late) {
                    executables.mark_needs_reset(exe);
                    return Err(err);
                }
            }
            let due: Vec<usize> = executables
                .entry(exe, entry)?
                .syncs
                .iter()
                .enumerate()
                .filter(|(_, sync_point)| sync_point.after == stage_idx)
                .map(|(index, _)| index)
                .collect();
            for index in due {
                if let Err(err) = self.run_sync(executables, exe, entry, index, sync) {
                    // Whatever failed, an earlier stage already ran: the step is not complete.
                    executables.mark_needs_reset(exe);
                    return Err(err);
                }
            }
        }
        Ok(replayed)
    }

    /// Start a step's replays on this device ([`Device::begin_step`]).
    pub(in crate::engine) fn begin_replays(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
    ) -> Result<(), ExecError> {
        let error = device_error(self.device.backend_name());
        if let Err(err) = self.device.begin_step() {
            self.abort_after_failure(executables, exe, true);
            return Err(error(err));
        }
        Ok(())
    }

    /// Submit the recording of stage `stage_idx` of `entry`.
    pub(in crate::engine) fn replay_stage(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<ReplayTiming, ExecError> {
        // Around the submission only: the span adds no device wait, so it times the unperturbed path.
        let _span = tracing::debug_span!(
            "engine.replay",
            ?exe,
            entry = entry.raw(),
            stage = stage_idx,
        )
        .entered();
        let error = device_error(self.device.backend_name());
        let replayed = {
            let e = executables.entry(exe, entry)?;
            timed_replay(
                &mut self.device,
                e.stages[stage_idx]
                    .recording
                    .as_ref()
                    .expect("recorded before replay"),
            )
        };
        replayed.map_err(|err| {
            self.abort_after_failure(executables, exe, true);
            error(err)
        })
    }

    /// Run `op` on the device between replays (an event record or wait): a failure aborts the device
    /// and marks `exe` as needing a reset, exactly as a failed replay does.
    pub(in crate::engine) fn between_replays<R>(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        op: impl FnOnce(&mut D) -> Result<R, D::Error>,
    ) -> Result<R, ExecError> {
        let error = device_error(self.device.backend_name());
        match op(&mut self.device) {
            Ok(value) => Ok(value),
            Err(err) => {
                self.abort_after_failure(executables, exe, true);
                Err(error(err))
            }
        }
    }

    /// The copy that carries the token `from` exports into the token slot of `to`, recorded on first use.
    /// Both entries are checked for the feed before this runs.
    pub(in crate::engine) fn ensure_link(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        from: EntryId,
        to: EntryId,
        feed: &ChainFeed,
    ) -> Result<(), ExecError> {
        if executables
            .get(exe)?
            .links
            .iter()
            .any(|link| link.from == from && link.to == to && link.feed == *feed)
        {
            return Ok(());
        }
        let error = device_error(self.device.backend_name());
        if let Err(err) = self.device.begin() {
            self.abort_after_failure(executables, exe, false);
            return Err(error(err));
        }
        let recorded = {
            let device = &mut self.device;
            let loaded = match executables.get(exe) {
                Ok(loaded) => loaded,
                Err(err) => {
                    self.abort_after_failure(executables, exe, false);
                    return Err(err.into());
                }
            };
            let entry_of = |id: EntryId| loaded.entries.get(id).ok();
            let (Some(source), Some(target)) = (entry_of(from), entry_of(to)) else {
                self.abort_after_failure(executables, exe, false);
                return Err(DeviceLoadError::UnknownHandle.into());
            };
            let picked = source
                .exports
                .iter()
                .find(|export| export.id == feed.picked)
                .expect("checked before the chain bound");
            let slot = target
                .slots
                .iter()
                .find(|slot| slot.key == feed.slot)
                .expect("checked before the chain bound");
            let held = Held::of(loaded);
            let src = resolve::<D>(picked.loc, &source.locals, &source.arena, &held);
            device
                .copy(src, 0, slot.buffer.of(&target.locals))
                .and_then(|()| device.finish())
        };
        match recorded {
            Ok(recording) => {
                executables.get_mut(exe)?.links.push(ChainLink {
                    from,
                    to,
                    feed: feed.clone(),
                    recording,
                });
                Ok(())
            }
            Err(err) => {
                self.abort_after_failure(executables, exe, false);
                Err(error(err))
            }
        }
    }

    /// Enqueue the recorded copy from `from` into `to` for `feed`.
    pub(in crate::engine) fn replay_link(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        from: EntryId,
        to: EntryId,
        feed: &ChainFeed,
    ) -> Result<ReplayTiming, ExecError> {
        let error = device_error(self.device.backend_name());
        let replayed = {
            let loaded = executables.get(exe)?;
            let link = loaded
                .links
                .iter()
                .find(|link| link.from == from && link.to == to && link.feed == *feed)
                .expect("recorded before replay");
            timed_replay(&mut self.device, &link.recording)
        };
        replayed.map_err(|err| {
            self.abort_after_failure(executables, exe, true);
            error(err)
        })
    }
}

/// The one call of [`Device::replay`]: the recording submitted, with what the call cost the host, its wall
/// less what the device says it blocked inside it ([`Device::blocked_time`]).
fn timed_replay<D: Device>(
    device: &mut D,
    recording: &D::Recording,
) -> Result<ReplayTiming, D::Error> {
    let blocked_before = device.blocked_time();
    let started = Instant::now();
    device.replay(recording)?;
    let wall = started.elapsed();
    let blocked = blocked_before
        .zip(device.blocked_time())
        .map(|(before, after)| after.saturating_sub(before));
    Ok(ReplayTiming::one(wall, blocked))
}
