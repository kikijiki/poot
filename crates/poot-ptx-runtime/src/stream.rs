//! A context's stream, and the count of what is queued on it (POOT-1707).
//!
//! The CUDA driver takes a limited number of commands from a stream. A call that adds one past that depth waits
//! inside the driver for the device to finish earlier ones, and nothing says that it waited. The runtime never
//! waits to keep a stream short of that depth. It counts what it puts on a stream since the stream was last
//! synchronized, and while more than [`QUEUED_COMMAND_BOUND`] commands are counted it says it cannot tell what
//! its calls have blocked ([`crate::PtxContext::blocked_time`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cudarc::driver::{DriverError, sys};

use super::driver::CudaDriver;

/// The most commands counted on a stream at which no call is taken to have waited inside the driver. A command is
/// one node of a launched graph, or one operation put on the stream outside a capture (an event record or wait, a
/// copy, a memset, a launch).
///
/// The driver documents no depth. Measured on two NVIDIA GPUs (2026-12-02 and 2026-12-03), the first call to
/// wait inside the driver found about 1022 commands queued, both for launches of a graph of one kernel node and
/// for launches of a graph of three nodes between two event records. The bound is half of that, which leaves room
/// for a mix of commands that average just under two places each. Assumed, not measured: that peer copies, memory
/// sets and event waits take no more, and that streams of other contexts on the same GPU do not share this room.
pub const QUEUED_COMMAND_BOUND: u64 = 512;

/// A context's stream. The handle is given out by what a call does with it, so that every command put on the
/// stream is counted.
pub(crate) struct CommandStream {
    handle: sys::CUstream,
    /// The commands put on the stream and not yet proven finished by a synchronize. At least as many as are
    /// queued while one thread drives the stream, as the engine does: a call is counted before the driver gets
    /// it, so a synchronize on a second thread (a graph handed to one) could take out a command the driver has
    /// not got yet.
    queued: AtomicU64,
}

impl CommandStream {
    pub(crate) fn new(handle: sys::CUstream) -> Self {
        Self {
            handle,
            queued: AtomicU64::new(0),
        }
    }

    /// The handle for a call that puts `commands` on the stream now.
    pub(crate) fn enqueue(&self, commands: u64) -> sys::CUstream {
        self.queued.fetch_add(commands, Ordering::Relaxed);
        self.handle
    }

    /// The handle for a call that puts nothing on the stream: opening or closing a capture, recording into an
    /// open one, synchronizing the stream, destroying it.
    pub(crate) fn handle(&self) -> sys::CUstream {
        self.handle
    }

    /// Wait for everything on the stream, and take what it held out of the count. The stream's context must be
    /// current.
    pub(crate) fn synchronize(&self, driver: &dyn CudaDriver) -> Result<(), DriverError> {
        let held = self.queued.load(Ordering::Relaxed);
        driver.synchronize_stream(self.handle)?;
        self.queued.fetch_sub(held, Ordering::Relaxed);
        Ok(())
    }

    /// See [`crate::PtxContext::blocked_time`].
    pub(crate) fn blocked_time(&self) -> Option<Duration> {
        (self.queued.load(Ordering::Relaxed) <= QUEUED_COMMAND_BOUND).then_some(Duration::ZERO)
    }
}
