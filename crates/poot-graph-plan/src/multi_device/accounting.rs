//! Accounting: checked byte categories and capacity admission per memory domain (ADR-0118 decision 5).
//!
//! A footprint is keyed by [`DomainKey`] and holds each allocation once: two devices of one memory that
//! address one shared allocation do not hold it twice. Each domain must fit its own memory, and each device
//! what it addresses must fit its own budget. Aggregate capacity across domains is never consulted: a
//! deficient domain in any position, a middle one included, rejects on its own.

use std::collections::BTreeMap;

use poot_graph_ir::TensorType;
use poot_target::{BufferStorage, Queried};

use crate::Target;
use crate::multi_device::topology::{DeviceId, DomainKey};
use crate::staged::TargetSet;

/// The bytes a value occupies on a device in `storage`: native elements at the element width, or the
/// logical size for a lane no executor device-encodes.
pub(crate) fn value_bytes(aval: &TensorType, storage: BufferStorage) -> u64 {
    let bytes = match storage.device_elems(&aval.shape) {
        Some(elems) => elems.saturating_mul(storage.element().byte_width()),
        None => aval
            .shape
            .iter()
            .fold(1usize, |count, &extent| count.saturating_mul(extent))
            .saturating_mul(aval.dtype.byte_size()),
    };
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// Checked byte categories (FR-007). Each category is a distinct accounting bucket; a
/// later exact-model child fills these in without Card 360 knowing what a "constant" or "workspace" byte
/// is for, only that the categories add up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteCategories {
    /// Bytes the caller accounts to the source (or the carrier it is held in).
    pub source_or_carrier: u64,
    /// Bytes the caller accounts to padding that only the transport needs.
    pub transport_padding: u64,
    /// Bytes the caller accounts to resident dense constants.
    pub dense_constants: u64,
    /// Bytes the caller accounts to resident persistent state.
    pub state: u64,
    /// Bytes the caller accounts to activations.
    pub activations: u64,
    /// Bytes the caller accounts to kernel workspace.
    pub workspace: u64,
    /// Bytes the caller accounts to communication buffers.
    pub communication: u64,
    /// Bytes the caller accounts to program outputs.
    pub outputs: u64,
    /// Bytes the caller holds back on purpose, outside every other category.
    pub reserve: u64,
}

impl ByteCategories {
    /// The checked sum of every category, or `None` on overflow.
    pub fn checked_total(&self) -> Option<u64> {
        [
            self.source_or_carrier,
            self.transport_padding,
            self.dense_constants,
            self.state,
            self.activations,
            self.workspace,
            self.communication,
            self.outputs,
            self.reserve,
        ]
        .into_iter()
        .try_fold(0u64, |acc, category| acc.checked_add(category))
    }

    /// Add every category of `other` to this one, saturating: a saturated category fails
    /// [`Self::checked_total`]'s admission against any budget below `u64::MAX`.
    pub fn absorb(&mut self, other: &Self) {
        let add = |into: &mut u64, from: u64| *into = into.saturating_add(from);
        add(&mut self.source_or_carrier, other.source_or_carrier);
        add(&mut self.transport_padding, other.transport_padding);
        add(&mut self.dense_constants, other.dense_constants);
        add(&mut self.state, other.state);
        add(&mut self.activations, other.activations);
        add(&mut self.workspace, other.workspace);
        add(&mut self.communication, other.communication);
        add(&mut self.outputs, other.outputs);
        add(&mut self.reserve, other.reserve);
    }
}

/// What admission knows of one device: the memory it allocates from, what its host said that host's memory
/// holds, and the device's own budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedDevice {
    /// The memory it allocates from.
    pub domain: DomainKey,
    /// The size of the host's memory, as the device's topology states it
    /// ([`poot_target::MemoryTopology::host_memory_bytes`]).
    pub host_memory_bytes: Queried<u64>,
    /// The most its runtime says it can allocate: a ceiling on what the device addresses, which says nothing of
    /// what its memory holds when that memory is the host's. `None` for a device that owns no memory, which
    /// only records (a capacity planner's stand-in): it states the host's size beside the others and nothing may
    /// be held on it. A device that allocates and measured no budget is never admitted at all.
    pub budget_bytes: Option<u64>,
}

impl AdmittedDevice {
    /// `device` of `targets`, which runs `target`. `None` when the device measured no budget: an unknown budget
    /// is never an unlimited one.
    pub(crate) fn of(targets: &TargetSet, device: DeviceId, target: &Target) -> Option<Self> {
        Some(Self {
            domain: targets
                .domain_key(device)
                .expect("an admitted device is in the target set"),
            host_memory_bytes: targets
                .topology(device)
                .map_or(Queried::Unknown, |memory| memory.host_memory_bytes),
            budget_bytes: Some(target.memory_budget_bytes()?),
        })
    }
}

/// The size of the memory `domain`, a fact about that memory. The `Host` memory is the host's, whose size
/// every one of `devices` states, and states alike, a device that owns no memory included; a `Local` memory is
/// its one device's, and holds what that device's budget says. `None` where no one measured figure says it.
fn capacity(devices: &BTreeMap<DeviceId, AdmittedDevice>, domain: DomainKey) -> Option<u64> {
    match domain {
        DomainKey::Host => {
            let mut figures = devices
                .values()
                .map(|device| device.host_memory_bytes.known());
            let first = figures.next()??;
            figures.all(|figure| figure == Some(first)).then_some(first)
        }
        DomainKey::Device(id) => devices
            .get(&id)
            .filter(|device| device.domain == domain)
            .and_then(|device| device.budget_bytes),
    }
}

/// Why a footprint was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AccountingError {
    /// A domain's categories sum past `u64::MAX`.
    #[error("the byte categories of {domain:?} overflowed u64")]
    Overflow {
        /// The domain whose categories overflowed.
        domain: DomainKey,
    },
    /// What a memory domain holds is more than its memory.
    #[error("memory domain {domain:?} needs {required} bytes but holds {capacity}")]
    CapacityExceeded {
        /// The domain that is over capacity.
        domain: DomainKey,
        /// The checked total of the domain's allocations, each counted once, in bytes.
        required: u64,
        /// The size of the domain's memory, in bytes.
        capacity: u64,
    },
    /// No one measured figure says how much a memory domain holds: no device of the admission has that memory,
    /// or for the `Host` memory one of them states no size of the host's memory, or two state different sizes.
    /// An unknown capacity is never an unlimited one.
    #[error("the capacity of memory domain {domain:?} is not known")]
    UnknownCapacity {
        /// The domain of unknown size.
        domain: DomainKey,
    },
    /// A device addresses allocations and the admission holds no budget of it.
    #[error("device {device:?} addresses memory and has no budget in this admission")]
    UnbudgetedDevice {
        /// The device.
        device: DeviceId,
    },
    /// What one device addresses is more than its own budget, though its domain holds it.
    #[error("device {device:?} addresses {required} bytes but has {usable} usable")]
    DeviceCapacityExceeded {
        /// The device that is over its budget.
        device: DeviceId,
        /// The bytes of every allocation the device addresses, shared ones included.
        required: u64,
        /// The device's own budget.
        usable: u64,
    },
}

/// Admit `held`, what each memory holds with every allocation counted once, against that memory's capacity,
/// and `addressed`, what each device reaches (its own allocations and the shared ones it imports), against that
/// device's budget among `devices`.
///
/// The two are different facts. A `Host` memory's capacity is the size of the host's memory, which `devices`
/// state; no device's budget, the largest or the smallest, is it. A `Local` memory's capacity is its device's
/// budget. A budget bounds what its own device addresses, not what the others put into a memory they share.
/// The `Host` entry is held against the host's memory whichever devices put bytes there, the staging buffers of
/// `Local` devices included. Every entry of either map is checked: a domain whose capacity no figure says, and
/// a device with no budget here, are refused. No check sums across domains.
///
/// # Errors
///
/// The first domain, in key order, over its memory or of unknown capacity; then the first device, in id order,
/// over its budget or without one.
pub fn admit_capacity(
    devices: &BTreeMap<DeviceId, AdmittedDevice>,
    held: &BTreeMap<DomainKey, ByteCategories>,
    addressed: &BTreeMap<DeviceId, ByteCategories>,
) -> Result<(), AccountingError> {
    for (&domain, categories) in held {
        let capacity =
            capacity(devices, domain).ok_or(AccountingError::UnknownCapacity { domain })?;
        let required = categories
            .checked_total()
            .ok_or(AccountingError::Overflow { domain })?;
        if required > capacity {
            return Err(AccountingError::CapacityExceeded {
                domain,
                required,
                capacity,
            });
        }
    }
    for (&device, reached) in addressed {
        let (admitted, usable) = devices
            .get(&device)
            .and_then(|admitted| Some((admitted, admitted.budget_bytes?)))
            .ok_or(AccountingError::UnbudgetedDevice { device })?;
        let required = reached.checked_total().ok_or(AccountingError::Overflow {
            domain: admitted.domain,
        })?;
        if required > usable {
            return Err(AccountingError::DeviceCapacityExceeded {
                device,
                required,
                usable,
            });
        }
    }
    Ok(())
}
