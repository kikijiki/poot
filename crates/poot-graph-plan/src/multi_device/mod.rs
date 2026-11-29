//! Card 360: what the multi-device planner knows about devices (planner half).
//!
//! A device is a caller-assigned [`DeviceId`] with a compile target and usable bytes
//! ([`topology`]), and every device must fit its own share ([`accounting`]). The values that cross
//! devices are [`crate::staged::Transfer`]s, which `compile_staged` derives from the stage cut and
//! the captured coordinator in `poot-executor` runs. Whether two devices can carry a transfer at all is
//! one property of the target set ([`crate::staged::TargetSet::with_peer_copies`]), which only a group
//! of devices with collectives states.

pub mod accounting;
pub mod topology;

pub use accounting::{AccountingError, ByteCategories, admit_per_device_capacity};
pub use topology::{DeviceId, DeviceSpec, TopologyError, validate_distinct_devices};

#[cfg(test)]
mod tests;
