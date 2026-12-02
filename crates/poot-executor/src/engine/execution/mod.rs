//! Execution: the engine's device and everything that happens on it once an entry is loaded.
//!
//! A step binds its inputs ([`bind`]), records each stage once as one transaction ([`transaction`]),
//! replays the recordings with the host syncs its program has ([`replay`], [`sync`]) and waits once
//! ([`completion`]). [`state`] is the host's access to outputs and carried state between steps.

mod bind;
mod completion;
mod replay;
mod state;
mod sync;
mod transaction;

pub(in crate::engine) use state::check_state_write;
pub(crate) use transaction::{Outgoing, StageSeams};

use crate::device::Device;
use crate::error::ExecError;

/// What execution counted while running steps.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ExecutionCounters {
    /// Bytes the host wrote to device buffers while binding steps ([`crate::ExecutorStats::host_write_bytes`]).
    pub(super) host_write_bytes: u64,
    /// Bytes of step output read back ([`crate::ExecutorStats::output_read_bytes`]).
    pub(super) output_read_bytes: u64,
    /// Times the host blocked on the device ([`crate::ExecutorStats::waits`]).
    pub(super) waits: u64,
    /// The host-sync counters ([`crate::ExecutorStats::syncs`] and the three beside it).
    pub(super) sync: SyncCounters,
    /// What the hosted gathers copied ([`crate::ExecutorStats::hosted_rows`] and the one beside it).
    pub(super) hosted: HostedCounters,
}

/// The sync counters behind [`ExecutorStats::syncs`](crate::ExecutorStats::syncs) and its neighbours.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SyncCounters {
    pub(super) syncs: u64,
    pub(super) read_bytes: u64,
    #[cfg(any(test, feature = "test-support"))]
    pub(super) pool: crate::PoolRefill,
    pub(super) wait_ns: u64,
}

/// The hosted-gather counters behind [`ExecutorStats::hosted_rows`](crate::ExecutorStats::hosted_rows) and [`ExecutorStats::hosted_bytes`](crate::ExecutorStats::hosted_bytes).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct HostedCounters {
    pub(super) rows: u64,
    pub(super) bytes: u64,
    pub(super) sync_ns: u64,
}

/// One device, whether it can still be used, and what running steps on it counted.
pub(super) struct Execution<D: Device> {
    device: D,
    /// Set once `Device::abort` itself fails: no further work can run on this device (core review
    /// CR30). Checked at the top of every `Executor` method that would touch the device.
    poisoned: bool,
    counters: ExecutionCounters,
}

impl<D: Device> Execution<D> {
    pub(super) fn new(device: D) -> Self {
        Self {
            device,
            poisoned: false,
            counters: ExecutionCounters::default(),
        }
    }

    pub(super) fn device(&self) -> &D {
        &self.device
    }

    pub(super) fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    pub(super) fn counters(&self) -> ExecutionCounters {
        self.counters
    }

    pub(super) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub(super) fn check_not_poisoned(&self) -> Result<(), ExecError> {
        if self.poisoned {
            return Err(ExecError::Poisoned);
        }
        Ok(())
    }
}

/// The one way a step puts host bytes on the device: every write of a step's bind goes through here,
/// so [`crate::ExecutorStats::host_write_bytes`] counts exactly what the device was handed.
fn host_write<D: Device>(
    device: &mut D,
    counter: &mut u64,
    dst: &D::Buffer,
    bytes: &[u8],
) -> Result<(), D::Error> {
    crate::device::write_slice(device, dst, 0, bytes)?;
    *counter += bytes.len() as u64;
    Ok(())
}
