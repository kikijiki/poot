//! Device identity: stable ids, targets and usable bytes.
//!
//! The caller supplies every device explicitly (FR-001, FR-004); nothing is inferred from a topology
//! shape. The order of a device list is meaningful (FR-010): the same device set in a different order is
//! a different plan.

use poot_target::TargetId;

/// Caller-assigned stable device identity. Never reordered, merged, or reassigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId(pub u32);

/// Which memory a device allocates from, as residency and admission key it: every
/// [`MemoryDomain::Host`](poot_target::MemoryDomain::Host) device shares one memory, each
/// [`MemoryDomain::Local`](poot_target::MemoryDomain::Local) device has its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DomainKey {
    /// The host's memory, shared by every `Host` device.
    Host,
    /// The memory of one `Local` device.
    Device(DeviceId),
}

/// One device's stable identity, target, and usable capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    /// The device's stable identity.
    pub id: DeviceId,
    /// The compile target the device runs.
    pub target: TargetId,
    /// Usable bytes on this device, after any reserve the caller already excluded. The
    /// [`crate::multi_device::accounting`] reserve category is separate.
    pub usable_bytes: u64,
}

/// Why a declared device list is not well-formed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TopologyError {
    /// The same device id is declared twice.
    #[error("device {0:?} is declared more than once in the topology")]
    DuplicateDevice(DeviceId),
}

/// Validate stable device identity: no device id is declared twice.
pub fn validate_distinct_devices(devices: &[DeviceSpec]) -> Result<(), TopologyError> {
    let mut seen = std::collections::HashSet::with_capacity(devices.len());
    for device in devices {
        if !seen.insert(device.id) {
            return Err(TopologyError::DuplicateDevice(device.id));
        }
    }
    Ok(())
}
