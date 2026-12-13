//! The chained step: several entries run back to back with one completion wait, the token each picks
//! carried into the next by a recorded device copy.

use crate::device::Device;
use crate::engine::Engine;
use crate::error::{ChainError, ExecError};
use crate::step::{StepLifecycle, StepMeasurement};
use crate::{ChainFeed, ChainOutputs, ChainStep, ExecutableId, HostSync, NoLate};
use poot_graph_ir::SlotKey;
use poot_profile::HostTiming;
use std::time::Instant;

impl<D: Device> Engine<D> {
    /// [`Executor::step_chain`](crate::Executor::step_chain) over this engine.
    pub(super) fn run_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[ChainStep<'_, '_>],
        feed: &ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<ChainOutputs<'_>, ExecError> {
        let step_t0 = Instant::now();
        self.execution.check_not_poisoned()?;
        if self.executables.get(exe)?.needs_reset {
            return Err(ExecError::NeedsReset(exe));
        }
        if steps.is_empty() {
            return Err(ChainError::Empty.into());
        }
        // Everything the chain needs is checked before any input is written or anything enqueued.
        for (j, step) in steps.iter().enumerate() {
            if steps[..j].iter().any(|other| other.entry == step.entry) {
                return Err(ChainError::RepeatedEntry(step.entry).into());
            }
            let e = self.executables.entry(exe, step.entry)?;
            if !e.syncs.is_empty() || e.late_after.is_some() || !e.hosted.is_empty() {
                return Err(ChainError::NeedsHost(step.entry).into());
            }
        }
        for pair in steps.windows(2) {
            let from = self.executables.entry(exe, pair[0].entry)?;
            let picked = from
                .exports
                .iter()
                .find(|export| export.id == feed.picked)
                .ok_or(ChainError::NoFeed {
                    entry: pair[0].entry,
                    what: "export of the picked token",
                })?;
            let to = self.executables.entry(exe, pair[1].entry)?;
            let slot =
                to.slots
                    .iter()
                    .find(|slot| slot.key == feed.slot)
                    .ok_or(ChainError::NoFeed {
                        entry: pair[1].entry,
                        what: "slot for the fed token",
                    })?;
            let slot_elems = slot.storage.device_elems(&slot.aval.shape);
            if slot.storage != picked.storage || slot_elems != Some(picked.elems) {
                return Err(ChainError::FeedLanes {
                    entry: pair[1].entry,
                    picked: (picked.storage, picked.elems),
                    slot: (slot.storage, slot_elems.unwrap_or(0)),
                }
                .into());
            }
        }
        for (j, step) in steps.iter().enumerate() {
            let fed: &[SlotKey] = if j == 0 {
                &[]
            } else {
                std::slice::from_ref(&feed.slot)
            };
            self.execution
                .bind(&mut self.executables, exe, step.entry, step.inputs, fed)?;
        }
        for step in steps {
            self.execution.record_if_needed(
                &mut self.executables,
                self.kernels.loaded(),
                exe,
                step.entry,
            )?;
        }
        for pair in steps.windows(2) {
            self.execution.ensure_link(
                &mut self.executables,
                exe,
                pair[0].entry,
                pair[1].entry,
                feed,
            )?;
        }
        self.execution.begin_replays(&mut self.executables, exe)?;
        // What each entry's replay calls cost, the copy that feeds the next entry included.
        let mut replays = Vec::with_capacity(steps.len());
        for (j, step) in steps.iter().enumerate() {
            let mut replayed = self.execution.replay_entry(
                &mut self.executables,
                exe,
                step.entry,
                sync,
                &mut NoLate,
            )?;
            self.executables.count_replay(exe, step.entry)?;
            if let Some(next) = steps.get(j + 1) {
                replayed.accumulate(self.execution.replay_link(
                    &mut self.executables,
                    exe,
                    step.entry,
                    next.entry,
                    feed,
                )?);
            }
            replays.push(replayed);
        }
        let encode_dur = step_t0.elapsed();
        let last = steps.last().expect("a chain has a step").entry;
        let wait_dur =
            self.execution
                .complete(&mut self.executables, &mut self.residency, exe, last)?;
        for step in &steps[..steps.len() - 1] {
            if let Err(rejected) =
                self.execution
                    .check_validation(&self.executables, exe, step.entry)
            {
                self.executables.mark_needs_reset(exe);
                return Err(rejected);
            }
        }
        let time = self.device().device_time();
        let wall_dur = step_t0.elapsed();
        // The device numbers the chain's dispatches across its entries: each entry's profile row takes its own.
        let mut first_dispatch = 0;
        for (step, replay) in steps.iter().zip(replays) {
            let e = self.executables.entry(exe, step.entry)?;
            let dispatches: usize = e.stages.iter().map(|stage| stage.steps.len()).sum();
            let waited = if step.entry == last {
                wait_dur
            } else {
                std::time::Duration::ZERO
            };
            let host = HostTiming {
                encode: encode_dur,
                wait: waited,
                wall: wall_dur,
                replay,
            };
            let measured = StepMeasurement {
                time: time.window(first_dispatch, dispatches),
                stages: Vec::new(),
            };
            self.record_step(exe, step.entry, host, &measured)?;
            first_dispatch += dispatches;
        }
        Ok(ChainOutputs::new(
            self,
            exe,
            steps.iter().map(|step| step.entry).collect(),
            time,
        ))
    }
}
