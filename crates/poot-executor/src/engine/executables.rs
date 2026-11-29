//! The executables an engine holds: the loaded ones by handle, and those unloaded after a failure.

use crate::device::Device;
use crate::engine::program::{Entry, Loaded};
use crate::error::{DeviceLoadError, ExecError};
use crate::handle::Table;
use crate::{EntryId, ExecutableId, StageStats};

/// Every executable of one engine.
pub(super) struct Executables<D: Device> {
    // Field order is drop order: loaded executables drop before the retired ones.
    loaded: Table<ExecutableId, Loaded<D>>,
    /// Executables [`Self::unload`] removed while [`Loaded::needs_reset`] was set (core review CR30, cards
    /// 549 SC-010/SC-011, moved from 546a): a failed transaction's completion is not proven, so its
    /// buffers/modules/events must outlive the handle rather than drop with it. Dropped by
    /// [`Self::release_retired`] the next time the engine proves its device has quiesced - one
    /// `Device` owns one native queue/stream, so any later successful `synchronize()` covers
    /// every op submitted before it, including this one's.
    retired: Vec<Loaded<D>>,
}

impl<D: Device> Executables<D> {
    pub(super) fn new() -> Self {
        Self {
            loaded: Table::new(),
            retired: Vec::new(),
        }
    }

    pub(super) fn insert(&mut self, loaded: Loaded<D>) -> ExecutableId {
        self.loaded.insert(loaded)
    }

    pub(super) fn get(&self, exe: ExecutableId) -> Result<&Loaded<D>, DeviceLoadError> {
        self.loaded.get(exe)
    }

    pub(super) fn get_mut(&mut self, exe: ExecutableId) -> Result<&mut Loaded<D>, DeviceLoadError> {
        self.loaded.get_mut(exe)
    }

    pub(super) fn entry(&self, exe: ExecutableId, entry: EntryId) -> Result<&Entry<D>, ExecError> {
        Ok(self.get(exe)?.entries.get(entry)?)
    }

    pub(super) fn entry_mut(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<&mut Entry<D>, ExecError> {
        Ok(self.get_mut(exe)?.entries.get_mut(entry)?)
    }

    /// Mark `exe` as needing a complete reset: a step failed after some of its stages ran.
    pub(super) fn mark_needs_reset(&mut self, exe: ExecutableId) {
        if let Ok(loaded) = self.loaded.get_mut(exe) {
            loaded.needs_reset = true;
        }
    }

    /// Publish one recording per stage of `entry`, in stage order.
    pub(super) fn publish_recordings(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        recordings: Vec<D::Recording>,
    ) -> Result<(), ExecError> {
        let e = self.entry_mut(exe, entry)?;
        for (stage, recording) in e.stages.iter_mut().zip(recordings) {
            stage.recording = Some(recording);
            stage.recordings += 1;
        }
        Ok(())
    }

    /// Count one completed enqueue of `entry`: its replays and each stage's.
    pub(super) fn count_replay(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        let e = self.entry_mut(exe, entry)?;
        e.replays += 1;
        for stage in &mut e.stages {
            stage.replays += 1;
        }
        Ok(())
    }

    /// Remove `exe`. One that needs a reset is retired rather than dropped.
    pub(super) fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        let loaded = self.loaded.remove(exe)?;
        if loaded.needs_reset {
            // CR30 (SC-010/SC-011, moved from 546a): a failed transaction's completion is not
            // proven, so this executable's buffers/modules/events must outlive the handle.
            self.retired.push(loaded);
        } else {
            drop(loaded);
        }
        Ok(())
    }

    /// Drop the retired executables. The caller has just proven the device finished everything queued.
    pub(super) fn release_retired(&mut self) {
        self.retired.clear();
    }

    /// Each stage's recording and replay counts, with the recordings and entry replays summed.
    pub(super) fn stage_stats(&self) -> (u64, u64, Vec<StageStats>) {
        let mut recordings = 0u64;
        let mut replays = 0u64;
        let mut stages = Vec::new();
        for (exe, loaded) in self.loaded.iter() {
            for (entry, loaded_entry) in loaded.entries.iter() {
                replays += loaded_entry.replays;
                for stage in &loaded_entry.stages {
                    recordings += stage.recordings;
                    stages.push(StageStats {
                        exe,
                        entry,
                        stage: stage.id,
                        recordings: stage.recordings,
                        replays: stage.replays,
                    });
                }
            }
        }
        (recordings, replays, stages)
    }

    /// The stored bytes of every hosted table the loaded executables read from the checkpoint mapping, each
    /// counted once however many entries host it. These bytes are not device memory.
    pub(super) fn hosted_table_bytes(&self) -> u64 {
        let mut total = 0;
        for loaded in self.loaded.values() {
            let mut seen = std::collections::HashSet::new();
            for entry in loaded.entries.values() {
                for site in &entry.hosted {
                    if seen.insert(&site.table) {
                        total += site.table_bytes;
                    }
                }
            }
        }
        total
    }
}
