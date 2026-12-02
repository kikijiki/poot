//! Checks of the [`Device`] contract that the rows of every device share (ADR-0113: gated, no
//! production caller).

use poot_runtime_common::BufferRole;
use poot_target::{BufferStorage, ShareMechanism};

use crate::{Device, ShareError};

/// Every share mechanism: the match stops compiling when one is added.
fn mechanisms() -> impl Iterator<Item = ShareMechanism> {
    std::iter::successors(Some(ShareMechanism::DmaBuf), |previous| match previous {
        ShareMechanism::DmaBuf => Some(ShareMechanism::HostAllocation),
        ShareMechanism::HostAllocation => None,
    })
}

/// Assert that `device` exports an allocation of its own through exactly the mechanisms its
/// [`Device::memory_topology`] declares for export: a declared one succeeds with a handle of that
/// mechanism and at least the buffer's bytes, and any other is [`ShareError::Unsupported`] naming it.
///
/// # Panics
///
/// When the device does not do so, or cannot allocate the buffer to export.
pub fn assert_shares_as_declared<D: Device>(device: &mut D) {
    const ELEMS: usize = 64;
    let name = device.backend_name();
    let declared = device.memory_topology().share.export;
    for mechanism in mechanisms() {
        let buffer = device
            .allocate(BufferRole::State, BufferStorage::f32(), ELEMS)
            .unwrap_or_else(|error| panic!("{name}: allocate: {error}"));
        let exported = device.export(&buffer, mechanism);
        if declared.contains(&mechanism) {
            let memory = exported.unwrap_or_else(|error| {
                panic!("{name} declares {mechanism:?} for export and did not export: {error}")
            });
            assert_eq!(memory.mechanism(), mechanism, "{name}");
            assert!(
                memory.bytes() >= (ELEMS * 4) as u64,
                "{name}: {memory:?} holds less than the buffer"
            );
        } else {
            assert!(
                matches!(exported, Err(ShareError::Unsupported(refused)) if refused == mechanism),
                "{name} declares no {mechanism:?} for export and answered {exported:?}"
            );
        }
    }
}
