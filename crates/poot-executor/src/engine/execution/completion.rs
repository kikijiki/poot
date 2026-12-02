//! A step's completion: the one wait, what a proven-finished device releases, and the validation packet.

use crate::device::Device;
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::Execution;
use crate::engine::program::{Held, resolve};
use crate::engine::residency::WeightResidency;
use crate::error::ExecError;
use crate::{EntryId, ExecutableId};
use std::time::Instant;

impl<D: Device> Execution<D> {
    /// Wait once for everything the step enqueued, drain deferred releases, and check every stage's
    /// validation packet before any output readback. Returns the host time spent waiting.
    pub(in crate::engine) fn complete(
        &mut self,
        executables: &mut Executables<D>,
        residency: &mut WeightResidency<D>,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<std::time::Duration, ExecError> {
        let wait = self.drain(executables, residency, exe)?;
        if let Err(rejected) = self.check_validation(executables, exe, entry) {
            // The rejected step's carried state was already committed; it is not steppable.
            executables.mark_needs_reset(exe);
            return Err(rejected);
        }
        Ok(wait)
    }

    /// Wait for everything enqueued for a step of `exe` that is under way or ending, counting one host
    /// wait, and drain deferred releases. A kernel fault or a failed wait marks `exe` as needing a reset.
    /// Returns the host time spent waiting.
    pub(in crate::engine) fn drain(
        &mut self,
        executables: &mut Executables<D>,
        residency: &mut WeightResidency<D>,
        exe: ExecutableId,
    ) -> Result<std::time::Duration, ExecError> {
        let label = self.device.backend_name();
        let error = device_error(label);
        let sync_t0 = Instant::now();
        self.counters.waits += 1;
        if let Err(err) = self.device.synchronize() {
            // A kernel-assert fault surfaces here (Z10): the device itself is in a consistent,
            // reusable state, so the engine is not poisoned. The replay already committed state
            // before the trap, so the executable needs a reset like any other failed step.
            if let Some((kernel, code)) = self.device.classify_fault(&err) {
                executables.mark_needs_reset(exe);
                return Err(ExecError::Fault { kernel, code });
            }
            // CR30: a non-fault synchronize failure (e.g. a device timeout) can
            // follow a replay that already wrote state, so it is classified the same way a replay
            // failure is - poisoned if abort fails, and NeedsReset since rollback is not proven.
            self.abort_after_failure(executables, exe, true);
            return Err(error(err));
        }
        let wait_dur = sync_t0.elapsed();
        // CR30: this synchronize just proved every op this device had queued before it - including
        // whatever `unload` retired - has completed. Safe to finally drop.
        executables.release_retired();
        residency.release_unused();
        Ok(wait_dur)
    }

    /// Check the entry's validation packet (ADR-0101 decision 2's validated session): a
    /// zero-lane packet reads zero bytes and always passes. Called after replay/eager execution and
    /// `synchronize`, strictly before any primary-output readback.
    pub(in crate::engine) fn check_validation(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let loaded = executables.get(exe)?;
        let e = loaded.entries.get(entry)?;
        for validation in &e.validations {
            if validation.layout.lane_count == 0 {
                continue;
            }
            let mut bytes = vec![0u8; validation.layout.lane_count * 4];
            let mut offset = 0usize;
            for &(loc, lane_count) in &validation.sources {
                let buf = resolve::<D>(loc, &e.locals, &e.arena, &Held::of(loaded));
                let len = lane_count * 4;
                self.device
                    .read(buf, &mut bytes[offset..offset + len])
                    .map_err(device_error(label))?;
                offset += len;
            }
            let bits: &[u32] = bytemuck::cast_slice(&bytes);
            validation.layout.validate_f32_bits(bits)?;
        }
        Ok(())
    }

    /// Wait for everything this device was ever handed, without a step's validation: a coordinator
    /// calls it on every device before it releases anything another device's graph may still address. A
    /// poisoned engine takes no more work but is waited for like any other: what it was handed before
    /// the failure may still be running.
    pub(in crate::engine) fn quiesce(
        &mut self,
        executables: &mut Executables<D>,
        residency: &mut WeightResidency<D>,
    ) -> Result<(), ExecError> {
        let error = device_error(self.device.backend_name());
        match self.device.synchronize() {
            Ok(()) => {
                executables.release_retired();
                residency.release_unused();
                Ok(())
            }
            Err(err) => {
                if let Some((kernel, code)) = self.device.classify_fault(&err) {
                    return Err(ExecError::Fault { kernel, code });
                }
                Err(error(err))
            }
        }
    }
}
