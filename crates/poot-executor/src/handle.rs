//! The handles an executor gives out, and the table that resolves them.
//!
//! A handle is a serial drawn from one process-wide counter, so no two handles are equal and none is issued
//! twice. A handle of another executor, or of an executable or entry that is gone, is therefore in no table
//! and resolving it is [`DeviceLoadError::UnknownHandle`], whatever the asked table holds. A table holds
//! only what is loaded: removing leaves nothing behind.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::DeviceLoadError;

/// One executable (weights plus entries) inside one executor. Not a heap address: engine-owned,
/// behind a typed handle (spike-546 F1 - an object-safe `Executor` cannot hand out a generic
/// `Executable<D>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutableId(u64);

/// One entry program of an executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryId(u64);

impl EntryId {
    /// This entry's opaque identity for [`poot_profile::TimingSnapshot`]/[`poot_profile::Report`]
    /// (Card 552): a caller that knows which entry is semantically "decode" versus "prefill" (the
    /// bench runner, a future driver) uses this value as the `entries` filter in
    /// `Report::window`. `poot-profile` assigns it no further meaning.
    pub fn raw(self) -> u64 {
        self.0
    }
}

/// A handle type a [`Table`] issues.
pub(crate) trait Handle: Copy + Ord {
    /// The handle of serial `serial`; only [`Table::insert`] calls it.
    fn of_serial(serial: u64) -> Self;
}

impl Handle for ExecutableId {
    fn of_serial(serial: u64) -> Self {
        Self(serial)
    }
}

impl Handle for EntryId {
    fn of_serial(serial: u64) -> Self {
        Self(serial)
    }
}

/// The next handle's serial: one counter for both handle types and every table of the process.
static NEXT_SERIAL: AtomicU64 = AtomicU64::new(0);

/// What one executor holds under the handles it issued. Serials only grow, so iteration (and drop) order
/// is the order of insertion.
pub(crate) struct Table<H, T>(BTreeMap<H, T>);

impl<H: Handle, T> Table<H, T> {
    pub(crate) fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// Hold `value` under a handle no table of this process has issued before.
    pub(crate) fn insert(&mut self, value: T) -> H {
        // The counter publishes nothing but its own value, so no ordering with other memory is needed.
        let handle = H::of_serial(NEXT_SERIAL.fetch_add(1, Ordering::Relaxed));
        self.0.insert(handle, value);
        handle
    }

    pub(crate) fn get(&self, handle: H) -> Result<&T, DeviceLoadError> {
        self.0.get(&handle).ok_or(DeviceLoadError::UnknownHandle)
    }

    pub(crate) fn get_mut(&mut self, handle: H) -> Result<&mut T, DeviceLoadError> {
        self.0
            .get_mut(&handle)
            .ok_or(DeviceLoadError::UnknownHandle)
    }

    pub(crate) fn remove(&mut self, handle: H) -> Result<T, DeviceLoadError> {
        self.0.remove(&handle).ok_or(DeviceLoadError::UnknownHandle)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (H, &T)> {
        self.0.iter().map(|(&handle, value)| (handle, value))
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.0.values()
    }
}
