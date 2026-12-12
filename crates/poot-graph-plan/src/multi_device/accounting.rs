//! Accounting: checked byte categories and capacity admission per memory domain (ADR-0118 decision 5).
//!
//! A footprint is keyed by [`DomainKey`] and holds each allocation once: two devices of one memory that
//! address one shared allocation do not hold it twice. Each domain must fit its own memory, and each device
//! what it addresses must fit its own budget. Aggregate capacity across domains is never consulted: a
//! deficient domain in any position, a middle one included, rejects on its own.

use std::collections::BTreeMap;

use poot_graph_ir::TensorType;
use poot_target::{BufferStorage, PciAddress, Queried};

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
/// holds, its physical PCI location where its driver reports one, and the device's own budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedDevice {
    /// The memory it allocates from.
    pub domain: DomainKey,
    /// The size of the host's memory, as the device's topology states it
    /// ([`poot_target::MemoryTopology::host_memory_bytes`]).
    pub host_memory_bytes: Queried<u64>,
    /// The physical PCI location of the device ([`poot_target::MemoryTopology::pci_address`]). Two handles
    /// at the same [`PciAddress`] draw from one physical GPU pool even when opened through different APIs.
    pub pci_address: Queried<PciAddress>,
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
        let topology = targets.topology(device);
        Some(Self {
            domain: targets
                .domain_key(device)
                .expect("an admitted device is in the target set"),
            host_memory_bytes: topology.map_or(Queried::Unknown, |memory| memory.host_memory_bytes),
            pci_address: topology.map_or(Queried::Unknown, |memory| memory.pci_address),
            budget_bytes: Some(target.memory_budget_bytes()?),
        })
    }
}

/// Why the capacity of a [`DomainKey`] is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CapacityUnknown {
    /// A device of the admission (or the admission itself, when it holds no devices) states no size for
    /// the memory domain.
    #[error("{}", match device {
        Some(device) => format!("device {device:?} states no size for it"),
        None => "the admission holds no device to size it".to_string(),
    })]
    MissingFigure {
        /// The first device in [`DeviceId`] order that stated no size, or `None` when the admission has
        /// no devices.
        device: Option<DeviceId>,
    },
    /// Two devices of the admission state different sizes for the host's memory.
    #[error(
        "{first_device:?} states {first_bytes} bytes while {second_device:?} states {second_bytes} bytes"
    )]
    ConflictingFigures {
        /// The earlier device in [`DeviceId`] order.
        first_device: DeviceId,
        /// The host memory size `first_device` stated, in bytes.
        first_bytes: u64,
        /// The first device in [`DeviceId`] order that disagreed with `first_device`.
        second_device: DeviceId,
        /// The host memory size `second_device` stated, in bytes.
        second_bytes: u64,
    },
    /// [`DomainKey::Device`] names a device that is not in this admission.
    #[error("device {device:?} is not in this admission")]
    UnknownDevice {
        /// The device named by the domain.
        device: DeviceId,
    },
    /// [`DomainKey::Device`] names a device whose [`AdmittedDevice::domain`] is another domain.
    #[error("device {device:?} allocates from {actual:?}, not its own memory")]
    WrongDomain {
        /// The device named by the domain.
        device: DeviceId,
        /// The memory domain `device` actually allocates from.
        actual: DomainKey,
    },
}

/// The size of the memory `domain`, a fact about that memory. The `Host` memory is the host's, whose size
/// every one of `devices` states, and states alike, a device that owns no memory included; a `Local` memory is
/// its one device's, and holds what that device's budget says.
fn capacity(
    devices: &BTreeMap<DeviceId, AdmittedDevice>,
    domain: DomainKey,
) -> Result<u64, CapacityUnknown> {
    match domain {
        DomainKey::Host => {
            let mut iter = devices.iter();
            let Some((&first_device, first)) = iter.next() else {
                return Err(CapacityUnknown::MissingFigure { device: None });
            };
            let first_bytes =
                first
                    .host_memory_bytes
                    .known()
                    .ok_or(CapacityUnknown::MissingFigure {
                        device: Some(first_device),
                    })?;
            for (&device, admitted) in iter {
                let bytes =
                    admitted
                        .host_memory_bytes
                        .known()
                        .ok_or(CapacityUnknown::MissingFigure {
                            device: Some(device),
                        })?;
                if bytes != first_bytes {
                    return Err(CapacityUnknown::ConflictingFigures {
                        first_device,
                        first_bytes,
                        second_device: device,
                        second_bytes: bytes,
                    });
                }
            }
            Ok(first_bytes)
        }
        DomainKey::Device(device) => {
            let admitted = devices
                .get(&device)
                .ok_or(CapacityUnknown::UnknownDevice { device })?;
            if admitted.domain != domain {
                return Err(CapacityUnknown::WrongDomain {
                    device,
                    actual: admitted.domain,
                });
            }
            admitted.budget_bytes.ok_or(CapacityUnknown::MissingFigure {
                device: Some(device),
            })
        }
    }
}

/// Why a footprint was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AccountingError {
    /// The categories of one memory domain, or of what one device addresses, or of one physical PCI
    /// device's pool, sum past `u64::MAX`. A pool total carries `pci: Some`, and its message names that
    /// physical device; every other total carries `pci: None`, and its message names its domain.
    #[error("{}", match pci {
        Some(pci) => format!("the bytes held at physical device {pci} overflowed u64"),
        None => format!("the byte categories of {domain:?} overflowed u64"),
    })]
    Overflow {
        /// The domain whose categories overflowed. When `pci` is `Some`, this is the domain of the first
        /// handle at that device in [`DeviceId`] order; it does not bound the pool.
        domain: DomainKey,
        /// The physical PCI device whose pool total overflowed, `None` for a domain or device total.
        pci: Option<PciAddress>,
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
    /// No one measured figure says how much a memory domain holds: no device of the admission owns that
    /// memory, or a device states no size for it, or two state different sizes. An unknown capacity is
    /// never an unlimited one.
    #[error("the capacity of memory domain {domain:?} is not known: {reason}")]
    UnknownCapacity {
        /// The domain of unknown size.
        domain: DomainKey,
        /// Why its capacity is not known.
        reason: CapacityUnknown,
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
    /// A physical PCI device holds allocations in `on_pci` and no handle at `pci` in this admission states a
    /// budget.
    #[error(
        "physical device {pci} holds memory in this admission and no handle at {pci} states a budget"
    )]
    UnbudgetedSharedDevice {
        /// The physical PCI device with no budgeted handle.
        pci: PciAddress,
    },
    /// What all handles on one physical PCI GPU hold and import onto it together (each shared allocation
    /// counted once) exceeds the physical GPU pool's budget, though each handle fits its own budget and the
    /// enclosing domain holds the sum.
    #[error(
        "physical device {pci} holds {required} bytes across its handles but has {usable} usable"
    )]
    SharedDeviceCapacityExceeded {
        /// The physical PCI device whose shared pool is exceeded.
        pci: PciAddress,
        /// The bytes of every allocation held on or imported onto `pci`, each counted once.
        required: u64,
        /// The physical GPU pool's ceiling across its admitted handles.
        usable: u64,
    },
}

/// Admit `held`, what each memory holds with every allocation counted once, against that memory's capacity;
/// `addressed`, what each device reaches (its own allocations and the shared ones it imports), against that
/// device's budget among `devices`; and `on_pci`, what all handles at each [`PciAddress`] hold or import onto
/// that physical GPU (each shared allocation counted once), against that physical GPU pool's ceiling.
///
/// The three are distinct facts. A `Host` memory's capacity is the size of the host's memory, which `devices`
/// state; no device's budget, the largest or the smallest, is it. A `Local` memory's capacity is its device's
/// budget. A budget bounds what its own device addresses, not what an unrelated device puts into host RAM —
/// except when two handles sit at the same [`PciAddress`] (such as ROCm, raw Vulkan and wgpu opened on one
/// iGPU, or CUDA and Vulkan on one discrete GPU), where they allocate from one physical GPU pool whose ceiling
/// is the largest budget among the handles at that [`PciAddress`]. Every entry of every map is checked: a
/// domain whose capacity no figure says, and a device or physical PCI device with no budget here, are refused.
/// No check sums across domains. A category total past `u64::MAX` is refused too; a pool's total names the
/// physical device it was held at.
///
/// # Errors
///
/// The first domain, in key order, over its memory or of unknown capacity; then the first device, in id order,
/// over its budget or without one; then the first physical PCI device, in [`PciAddress`] order, over its pool
/// ceiling, whose pooled total overflows `u64`, or without a budgeted handle.
pub fn admit_capacity(
    devices: &BTreeMap<DeviceId, AdmittedDevice>,
    held: &BTreeMap<DomainKey, ByteCategories>,
    addressed: &BTreeMap<DeviceId, ByteCategories>,
    on_pci: &BTreeMap<PciAddress, ByteCategories>,
) -> Result<(), AccountingError> {
    for (&domain, categories) in held {
        let capacity = capacity(devices, domain)
            .map_err(|reason| AccountingError::UnknownCapacity { domain, reason })?;
        let required = categories
            .checked_total()
            .ok_or(AccountingError::Overflow { domain, pci: None })?;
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
            pci: None,
        })?;
        if required > usable {
            return Err(AccountingError::DeviceCapacityExceeded {
                device,
                required,
                usable,
            });
        }
    }
    for (&pci, categories) in on_pci {
        let at_pci = devices
            .values()
            .filter(|admitted| admitted.pci_address == Queried::Known(pci));
        let Some(first) = at_pci.clone().next() else {
            return Err(AccountingError::UnbudgetedSharedDevice { pci });
        };
        let usable = at_pci
            .filter_map(|admitted| admitted.budget_bytes)
            .max()
            .ok_or(AccountingError::UnbudgetedSharedDevice { pci })?;
        let required = categories
            .checked_total()
            .ok_or(AccountingError::Overflow {
                domain: first.domain,
                pci: Some(pci),
            })?;
        if required > usable {
            return Err(AccountingError::SharedDeviceCapacityExceeded {
                pci,
                required,
                usable,
            });
        }
    }
    Ok(())
}
