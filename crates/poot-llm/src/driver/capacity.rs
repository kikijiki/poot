//! Exact device-memory accounting for a driver (POOT-587, core review CR30).
//!
//! A candidate shape is admitted by the bytes its compiled entries *will* allocate, never by an affine
//! extrapolation from two samples. Three pieces:
//!
//! - **Planning.** [`Planner::plan`] runs the production `Driver::prepare` over a [`PlanningDevice`]
//!   under the real `Engine`: the same trace, compile, residency map and buffer plan decide every
//!   allocation, and the device records each one instead of making it. The device only sizes weights
//!   ([`WeightUpload::SizeOnly`]), so planning a candidate reads and encodes none of the
//!   checkpoint, and one [`Planner`] shares its kernel artifacts across candidates
//!   ([`poot_executor::SharedKernels`]), so each distinct kernel is resolved once per pass. Shared weights and shared state are
//!   uploaded once by the engine, so they appear once; each entry's own arena, inputs and outputs are
//!   distinct allocations, so they sum. A [`Footprint`] is the set of those allocation owners.
//! - **Admission.** [`Budget::admit`] compares a footprint with one device's budget, checked, with an
//!   explicit reserve for runtime-private allocations the planner cannot see (recordings, staging) and
//!   with the bytes earlier attempts still hold ([`Ledger`]). An unknown budget is a typed refusal, never
//!   infinity.
//! - **Search.** [`fit`] walks a declared candidate domain, preferred first, plans each candidate
//!   against a *fresh* budget observation, and stops at the first that fits. It checks every candidate it
//!   reaches and assumes nothing about monotonicity; a refused candidate is dropped, not published, and
//!   whatever its planner could not prove released stays charged.
//!
//! After the chosen candidate is prepared on the real executor, [`verify_prepared`] checks the actual
//! role counters against the plan and the budget before anything serves.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use poot_codegen::CompiledKernel;
use poot_executor::{
    Collectives, Coordinator, CoordinatorDevice, CoordinatorError, Device, DeviceDispatch,
    DeviceTime, Engine, ExecError, Executor, MemoryBound, NativeCounters, Peering, RegionLoader,
    ShareError, SharedKernels, SharedKernelsMismatch, SharedMemory, SupportBound, WeightUpload,
};
use poot_graph_plan::{
    CompileLimits, DeviceOptions, Target,
    multi_device::topology::DeviceId,
    multi_device::{AccountingError, DomainKey, ResidencyPlanError},
    staged::{StagedCompileError, TargetSet},
};
use poot_models::io::InputId;
use poot_runtime_common::host_memory::HOST_RESERVE_BYTES;
use poot_runtime_common::{AllocGuard, BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::{
    BufferStorage, MemoryDomain, MemoryTopology, PciAddress, Queried, ShareMechanism,
};

pub use super::cache_chunk::PrefillChunkPolicy;
use super::cache_chunk::{
    apply_llc_cap, extract_profile, probe_plan_inputs, probe_shapes, probe_tokens,
    target_has_matrix_units, target_llc_bytes,
};
use super::error::{DriverError, Unsupported};
use super::placement::{Placed, Placement};
use super::{
    Driver, DriverOptions, EncodeShapes, ModelHandle, PlannedPrograms, ServingShapes, State,
};

/// One owner of device bytes: an allocation with an identity. Two records naming the same `(device, id)`
/// are the same allocation (a shared weight, a shared state), whatever number of entries reference it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationOwner {
    /// The allocation's identity, unique within a device.
    pub id: String,
    /// The device the allocation lives on.
    pub device: DeviceId,
    /// What the allocation is for: weights, state, arena and so on.
    pub role: BufferRole,
    /// The allocation's size in bytes.
    pub bytes: u64,
    /// What one buffer holds, or `None` for a total over several buffers.
    pub lane: Option<Lane>,
}

/// The element lane and count of one device buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    /// The lane the engine allocated it in: its dtype and packing.
    pub storage: BufferStorage,
    /// Native device elements of `storage` it holds.
    pub elems: u64,
}

impl AllocationOwner {
    /// The owner as one line of a budget report: size, role, lane, element count and name.
    pub fn describe(&self) -> String {
        let gib = self.bytes as f64 / (1u64 << 30) as f64;
        match self.lane {
            Some(Lane { storage, elems }) => format!(
                "{gib:.2} GiB {:?} {storage:?} x {elems} {}",
                self.role, self.id
            ),
            None => format!("{gib:.2} GiB {:?} {}", self.role, self.id),
        }
    }
}

/// A footprint that cannot be composed.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CapacityError {
    /// One identity declared with two different sizes or roles: the producers disagree about one
    /// allocation, so neither size is evidence.
    #[error(
        "allocation owner {id:?} on {device:?} is declared as {first_bytes} bytes ({first_role:?}) and again as {second_bytes} bytes ({second_role:?})"
    )]
    ConflictingOwner {
        /// The identity declared twice.
        id: String,
        /// The device it lives on.
        device: DeviceId,
        /// The role of the first declaration.
        first_role: BufferRole,
        /// The size of the first declaration.
        first_bytes: u64,
        /// The role of the second declaration.
        second_role: BufferRole,
        /// The size of the second declaration.
        second_bytes: u64,
    },
    /// The sum of the bytes a device owns does not fit in `u64`.
    #[error("the bytes owned on {device:?} overflow u64")]
    Overflow {
        /// The device whose total overflowed.
        device: DeviceId,
    },
}

/// The allocation owners a plan retains, composed: a shared owner once, distinct live owners summed. And
/// what it holds in the host's memory that no device allocates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    owners: BTreeMap<(DeviceId, String), AllocationOwner>,
    /// The host staging buffers of the host-staged transfers between devices: the executor's own, held in
    /// the host's memory beside what its `Host` devices allocate there.
    host_staging: u64,
}

impl Footprint {
    /// An empty footprint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `owner`. The same identity with the same size and role is the same allocation, counted once;
    /// the same identity with another size or role is a [`CapacityError::ConflictingOwner`].
    pub fn insert(&mut self, owner: AllocationOwner) -> Result<(), CapacityError> {
        let key = (owner.device, owner.id.clone());
        match self.owners.get(&key) {
            None => {
                self.owners.insert(key, owner);
                Ok(())
            }
            Some(held) if held.bytes == owner.bytes && held.role == owner.role => Ok(()),
            Some(held) => Err(CapacityError::ConflictingOwner {
                id: owner.id,
                device: owner.device,
                first_role: held.role,
                first_bytes: held.bytes,
                second_role: owner.role,
                second_bytes: owner.bytes,
            }),
        }
    }

    /// Every owner, ordered by device then identity.
    pub fn owners(&self) -> impl Iterator<Item = &AllocationOwner> {
        self.owners.values()
    }

    /// This footprint holding `bytes` of host staging.
    #[must_use]
    pub fn with_host_staging(mut self, bytes: u64) -> Self {
        self.host_staging = bytes;
        self
    }

    /// The bytes of host staging the plan holds.
    pub fn host_staging(&self) -> u64 {
        self.host_staging
    }

    /// The devices that own at least one allocation.
    pub fn devices(&self) -> Vec<DeviceId> {
        let mut devices: Vec<DeviceId> = self.owners.keys().map(|(device, _)| *device).collect();
        devices.dedup();
        devices
    }

    /// Every byte `device` owns, checked.
    pub fn device_bytes(&self, device: DeviceId) -> Result<u64, CapacityError> {
        self.owners
            .values()
            .filter(|owner| owner.device == device)
            .try_fold(0u64, |total, owner| total.checked_add(owner.bytes))
            .ok_or(CapacityError::Overflow { device })
    }

    /// The bytes `device` owns per role, in [`BufferRole::ALL`] order, for the roles that own any.
    pub fn role_bytes(&self, device: DeviceId) -> Result<Vec<(BufferRole, u64)>, CapacityError> {
        let mut roles = Vec::new();
        for role in BufferRole::ALL {
            let mut owned = self
                .owners
                .values()
                .filter(|owner| owner.device == device && owner.role == role)
                .peekable();
            if owned.peek().is_none() {
                continue;
            }
            let total = owned
                .try_fold(0u64, |total, owner| total.checked_add(owner.bytes))
                .ok_or(CapacityError::Overflow { device })?;
            roles.push((role, total));
        }
        Ok(roles)
    }
}

/// What one device may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceBudget {
    /// The runtime could not say. Admission refuses; it never reads this as unlimited.
    Unknown,
    /// `bytes` the process may allocate, of which `reserve` is kept for runtime-private allocations
    /// (recordings, staging, driver state) that no plan can see.
    Known {
        /// The bytes the process may allocate on the device.
        bytes: u64,
        /// Bytes of `bytes` kept for allocations no plan sees.
        reserve: u64,
    },
}

/// What an executor reports about each device's memory at one moment, read when asked: the input of every
/// admission decision. The caps' memory figure is the runtime's query at open and can be stale; `free_bytes`
/// is the runtime's answer now.
#[derive(Clone, Debug)]
pub struct Observation {
    /// One entry per device the executor drives.
    pub devices: Vec<DeviceObservation>,
    /// The host's memory as an executor over several devices holds its loads to it
    /// ([`poot_executor::Executor::host_admission`]); `None` for an executor over one device.
    pub host: Option<HostObservation>,
}

/// The host's memory at one moment, for an executor over several devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostObservation {
    /// The devices that allocate from the host's memory.
    pub devices: Vec<DeviceId>,
    /// What the host could still give, or `None` where a device cannot say.
    pub free_bytes: Option<u64>,
    /// The bytes of the host staging this process's executor already holds, which `free_bytes` no longer
    /// includes.
    pub staging_bytes: u64,
}

/// One device's memory as its runtime reports it now.
#[derive(Clone, Debug)]
pub struct DeviceObservation {
    /// The device the figures are for.
    pub device: DeviceId,
    /// The device's target.
    pub target: Target,
    /// The physical PCI location of the device ([`MemoryTopology::pci_address`]).
    pub pci_address: Queried<PciAddress>,
    /// [`poot_executor::DeviceMemory::free_bytes`]: what the device could still allocate, or `None` where
    /// its runtime cannot say.
    pub free_bytes: Option<u64>,
    /// Bytes this process's own executor already holds on this device, which `free_bytes` no longer
    /// includes. Zero before anything is prepared.
    pub held_bytes: u64,
}

impl Observation {
    /// Observe `executor`'s devices, each with its own free memory and the bytes it holds.
    pub fn of(executor: &dyn Executor) -> Self {
        let targets = executor.target_set();
        let devices = executor
            .device_memory()
            .into_iter()
            .map(|memory| DeviceObservation {
                device: memory.device,
                target: targets
                    .devices()
                    .iter()
                    .find(|&&(id, _)| id == memory.device)
                    .map(|&(_, target)| target)
                    .expect("an executor reports the memory of its own devices"),
                pci_address: targets
                    .topology(memory.device)
                    .map_or(Queried::Unknown, |topology| topology.pci_address),
                free_bytes: memory.free_bytes,
                held_bytes: memory.live.iter().fold(0u64, |sum, (_, snapshot)| {
                    sum.saturating_add(snapshot.live_bytes)
                }),
            })
            .collect();
        let host = executor.host_admission().map(|host| HostObservation {
            devices: targets
                .devices()
                .iter()
                .map(|&(id, _)| id)
                .filter(|&id| targets.domain_key(id) == Some(DomainKey::Host))
                .collect(),
            free_bytes: host.free_bytes,
            staging_bytes: host.staging_bytes,
        });
        Self { devices, host }
    }
}

/// The budgets of the devices a footprint may touch, per device: a global figure would admit a plan that
/// fits the sum while one device is over. And, over several devices, what the host's memory may take of what
/// their `Host` devices allocate and of the executor's staging together, which no per-device figure bounds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Budget {
    devices: BTreeMap<DeviceId, DeviceBudget>,
    host: Option<HostBudget>,
    shared_devices: BTreeMap<PciAddress, SharedDeviceBudget>,
}

/// What one physical PCI GPU's shared allocation pool may take across two or more handles opened on it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SharedDeviceBudget {
    /// The handles at this [`PciAddress`].
    devices: Vec<DeviceId>,
    /// The bytes the physical GPU pool has for this process; `None` where any handle at it could not report
    /// its free memory.
    bytes: Option<u64>,
    /// Bytes of `bytes` kept back: `reserve` per handle in [`Self::devices`].
    reserve: u64,
}

impl SharedDeviceBudget {
    fn available(&self) -> Option<u64> {
        Some(self.bytes?.saturating_sub(self.reserve))
    }
}

/// What the host's memory may take.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostBudget {
    /// The devices that allocate from it.
    devices: Vec<DeviceId>,
    /// The bytes the host has for this process (what is still free plus what the process already holds
    /// there); `None` where unknown.
    bytes: Option<u64>,
    /// Bytes of `bytes` kept back: [`HOST_RESERVE_BYTES`] for the host itself plus the per-device
    /// runtime-private reserve for each of [`Self::devices`].
    reserve: u64,
}

impl HostBudget {
    /// Bytes the workload may hold in the host's memory once [`Self::reserve`] is kept back; `None` where
    /// [`Self::bytes`] is unknown.
    fn available(&self) -> Option<u64> {
        Some(self.bytes?.saturating_sub(self.reserve))
    }
}

/// Bytes still held by attempts that did not release them, per device: a poisoned or still-pending
/// allocation cannot be proven freed, so it stays charged against every later candidate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    charged: BTreeMap<DeviceId, u64>,
}

impl Ledger {
    /// Bytes still charged against `device`; 0 for a device never charged.
    pub fn charged(&self, device: DeviceId) -> u64 {
        self.charged.get(&device).copied().unwrap_or(0)
    }

    fn charge(&mut self, device: DeviceId, bytes: u64) -> Result<(), CapacityError> {
        if bytes == 0 {
            return Ok(());
        }
        let held = self.charged.entry(device).or_insert(0);
        *held = held
            .checked_add(bytes)
            .ok_or(CapacityError::Overflow { device })?;
        Ok(())
    }
}

/// Why a footprint is not admitted.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CapacityRefusal {
    /// The device's runtime could not say how much it may allocate.
    #[error("the memory budget of {device:?} is unknown")]
    UnknownBudget {
        /// The device whose budget is unknown.
        device: DeviceId,
    },
    /// The footprint touches a device the budget has no entry for.
    #[error("{device:?} has no budget entry")]
    UnknownDevice {
        /// The device with no entry.
        device: DeviceId,
    },
    /// A device's owned bytes plus what the ledger still charges are over its budget less its
    /// reserve.
    #[error(
        "{device:?} needs {required} bytes plus {charged} still charged, {} over the {available} bytes available; largest allocations:{}",
        required.saturating_add(*charged).saturating_sub(*available),
        LargestAllocations(largest)
    )]
    OverBudget {
        /// The device that is over.
        device: DeviceId,
        /// Bytes the footprint owns on it.
        required: u64,
        /// Bytes the ledger still charges it.
        charged: u64,
        /// Bytes its budget leaves after the reserve.
        available: u64,
        /// The biggest allocations the footprint owns on the device, largest first.
        largest: Vec<AllocationOwner>,
    },
    /// What the host's memory may take is not known, and the footprint puts bytes there.
    #[error(
        "the host's free memory is unknown, so the {required} bytes the plan puts there cannot be admitted"
    )]
    UnknownHost {
        /// Bytes the footprint puts in the host's memory.
        required: u64,
    },
    /// What the footprint puts in the host's memory, by its `Host` devices' allocations and its staging, plus
    /// what the ledger still charges them, is over what the host may take.
    #[error(
        "the plan puts {required} bytes in the host's memory plus {charged} still charged, over the {available} it can give"
    )]
    OverHost {
        /// Bytes the footprint puts there.
        required: u64,
        /// Bytes the ledger still charges the devices there.
        charged: u64,
        /// Bytes the host may take.
        available: u64,
    },
    /// What one physical PCI GPU's shared pool may take across two or more handles on it is not known, and
    /// the footprint puts bytes on one of them.
    #[error(
        "the free memory of shared physical device {pci} is unknown, so the {required} bytes the plan puts on it cannot be admitted"
    )]
    UnknownSharedDevice {
        /// The physical PCI device.
        pci: PciAddress,
        /// Bytes the footprint puts across its handles.
        required: u64,
    },
    /// What the footprint puts across two or more handles on one physical PCI GPU, plus what the ledger still
    /// charges them, exceeds that physical GPU pool's available bytes.
    #[error(
        "the plan puts {required} bytes across handles on physical device {pci} plus {charged} still charged, over the {available} its shared pool can give"
    )]
    OverSharedDevice {
        /// The physical PCI device whose shared pool is exceeded.
        pci: PciAddress,
        /// Bytes the footprint owns across its handles.
        required: u64,
        /// Bytes the ledger still charges its handles.
        charged: u64,
        /// Bytes the shared physical GPU pool may take after per-handle reserves.
        available: u64,
    },
    /// Planning stopped before it had a footprint: what the candidate puts in a memory, or has one device
    /// reach, is more than that memory or the device's budget holds.
    #[error("planning cannot hold the candidate: {0}")]
    Planning(AccountingError),
    /// The executor holds more host staging than the plan counted.
    #[error("the executor holds {actual} bytes of host staging, over the {planned} planned")]
    StagingUnderestimated {
        /// The bytes the plan counted.
        planned: u64,
        /// The bytes the executor holds.
        actual: u64,
    },
    /// A role holds more live bytes than its plan allocated: the plan under-counted, so its admission
    /// proved nothing.
    #[error("{role:?} holds {actual} live bytes on {device:?}, over the {planned} planned")]
    Underestimated {
        /// The device the role is on.
        device: DeviceId,
        /// The role that is over.
        role: BufferRole,
        /// Bytes the plan allocated for the role.
        planned: u64,
        /// Live bytes the role actually holds.
        actual: u64,
    },
    /// The footprint itself could not be composed.
    #[error(transparent)]
    Footprint(#[from] CapacityError),
}

/// How many allocations an over-budget refusal names.
const LARGEST_NAMED: usize = 8;

/// The allocations of an over-budget refusal, one per line.
struct LargestAllocations<'a>(&'a [AllocationOwner]);

impl std::fmt::Display for LargestAllocations<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for owner in self.0 {
            write!(f, "\n  {}", owner.describe())?;
        }
        Ok(())
    }
}

impl Footprint {
    /// The `count` biggest allocations `device` owns, largest first.
    pub fn largest(&self, device: DeviceId, count: usize) -> Vec<AllocationOwner> {
        let mut owned: Vec<&AllocationOwner> = self
            .owners
            .values()
            .filter(|owner| owner.device == device)
            .collect();
        owned.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.id.cmp(&b.id)));
        owned.into_iter().take(count).cloned().collect()
    }
}

impl Budget {
    /// An empty budget: every device is unknown until one is inserted.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert `budget` for `device`, replacing the previous entry.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with(mut self, device: DeviceId, budget: DeviceBudget) -> Self {
        self.devices.insert(device, budget);
        self
    }

    /// Budget the host's memory at `bytes` (`None`: unknown) for what `devices` allocate there and for the
    /// host staging, replacing the previous figure.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_host(mut self, devices: &[DeviceId], bytes: Option<u64>) -> Self {
        self.host = Some(HostBudget {
            devices: devices.to_vec(),
            bytes,
            reserve: 0,
        });
        self
    }

    /// Budget the shared pool of physical PCI device `pci` at `bytes` (`None`: unknown) across `devices`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_shared_device(
        mut self,
        pci: PciAddress,
        devices: &[DeviceId],
        bytes: Option<u64>,
    ) -> Self {
        self.shared_devices.insert(
            pci,
            SharedDeviceBudget {
                devices: devices.to_vec(),
                bytes,
                reserve: 0,
            },
        );
        self
    }

    /// The budget of the device behind `observation`, with `reserve` kept back. What the process may
    /// allocate is what the runtime says is free now plus what the process already holds, capped by the
    /// ceiling the device reported at open when it had one: the open-time figure alone would miss memory
    /// other processes took since. A runtime that cannot say what is free gives an unknown budget, which
    /// admission refuses; the open-time ceiling is never promoted to a budget.
    ///
    /// Over several devices the host's memory is budgeted too: what the host says it could still give plus
    /// what the `Host` devices and the executor's staging already hold, with [`HOST_RESERVE_BYTES`] kept
    /// back once for the host itself and `reserve` kept back for each `Host` device's runtime-private
    /// allocations.
    pub fn observed(observation: &Observation, reserve: u64) -> Self {
        let mut budget = Self::new();
        for observed in &observation.devices {
            let (device, target) = (&observed.device, &observed.target);
            let live = observed
                .free_bytes
                .map(|free| free.saturating_add(observed.held_bytes));
            let device_budget = match (live, target.memory_budget_bytes()) {
                (None, _) => DeviceBudget::Unknown,
                (Some(live), Some(ceiling)) => DeviceBudget::Known {
                    bytes: live.min(ceiling),
                    reserve,
                },
                (Some(live), None) => DeviceBudget::Known {
                    bytes: live,
                    reserve,
                },
            };
            budget.devices.insert(*device, device_budget);
        }
        let mut by_pci: BTreeMap<PciAddress, Vec<&DeviceObservation>> = BTreeMap::new();
        for observed in &observation.devices {
            if let Some(pci) = observed.pci_address.known() {
                by_pci.entry(pci).or_default().push(observed);
            }
        }
        for (pci, members) in by_pci {
            if members.len() < 2 {
                continue;
            }
            let held_on_pci = members
                .iter()
                .fold(0u64, |sum, member| sum.saturating_add(member.held_bytes));
            let bytes = members.iter().try_fold(0u64, |pool, member| {
                let live = member.free_bytes?.saturating_add(held_on_pci);
                let capped = member
                    .target
                    .memory_budget_bytes()
                    .map_or(live, |ceiling| live.min(ceiling));
                Some(pool.max(capped))
            });
            budget.shared_devices.insert(
                pci,
                SharedDeviceBudget {
                    devices: members.iter().map(|member| member.device).collect(),
                    bytes,
                    reserve: (members.len() as u64).saturating_mul(reserve),
                },
            );
        }
        budget.host = observation.host.as_ref().map(|host| {
            let held = observation
                .devices
                .iter()
                .filter(|observed| host.devices.contains(&observed.device))
                .fold(host.staging_bytes, |sum, observed| {
                    sum.saturating_add(observed.held_bytes)
                });
            let reserve = HOST_RESERVE_BYTES
                .saturating_add((host.devices.len() as u64).saturating_mul(reserve));
            HostBudget {
                devices: host.devices.clone(),
                bytes: host.free_bytes.map(|free| free.saturating_add(held)),
                reserve,
            }
        });
        budget
    }

    /// The bytes `device` may allocate once its reserve is kept back; `None` when the budget is unknown
    /// or the device has no entry.
    pub fn available(&self, device: DeviceId) -> Option<u64> {
        match self.devices.get(&device)? {
            DeviceBudget::Unknown => None,
            DeviceBudget::Known { bytes, reserve } => Some(bytes.saturating_sub(*reserve)),
        }
    }

    /// What `devices` may take together: each device with memory of its own its figure ([`Budget::available`]),
    /// handles sharing one physical [`PciAddress`] together no more than that GPU pool's figure, and the devices
    /// that allocate from the host's memory together no more than the host's figure. `None` where a figure that
    /// counts is unknown.
    pub fn together(&self, devices: &[DeviceId]) -> Option<u64> {
        let in_host: &[DeviceId] = self.host.as_ref().map_or(&[], |host| &host.devices);
        let mut apart = 0u64;
        let mut shared_host = None::<u64>;
        let mut pci_host: BTreeMap<PciAddress, u64> = BTreeMap::new();
        let mut pci_apart: BTreeMap<PciAddress, u64> = BTreeMap::new();
        for &device in devices {
            let bytes = self.available(device)?;
            let shared_pci = self
                .shared_devices
                .iter()
                .find_map(|(&pci, group)| group.devices.contains(&device).then_some(pci));
            match (shared_pci, in_host.contains(&device)) {
                (Some(pci), true) => {
                    let entry = pci_host.entry(pci).or_default();
                    *entry = entry.saturating_add(bytes);
                }
                (Some(pci), false) => {
                    let entry = pci_apart.entry(pci).or_default();
                    *entry = entry.saturating_add(bytes);
                }
                (None, true) => {
                    shared_host = Some(shared_host.unwrap_or(0).saturating_add(bytes));
                }
                (None, false) => {
                    apart = apart.saturating_add(bytes);
                }
            }
        }
        let pcis: std::collections::BTreeSet<PciAddress> =
            pci_host.keys().chain(pci_apart.keys()).copied().collect();
        for pci in pcis {
            let cap = self.shared_devices.get(&pci)?.available()?;
            let host_part = pci_host.get(&pci).copied().unwrap_or(0).min(cap);
            let apart_part = pci_apart
                .get(&pci)
                .copied()
                .unwrap_or(0)
                .min(cap.saturating_sub(host_part));
            if pci_host.contains_key(&pci) {
                shared_host = Some(shared_host.unwrap_or(0).saturating_add(host_part));
            }
            apart = apart.saturating_add(apart_part);
        }
        let shared = match shared_host {
            Some(shares) => shares.min(self.host.as_ref()?.available()?),
            None => 0,
        };
        Some(apart.saturating_add(shared))
    }

    /// Admit `footprint` when, on every device it touches, its bytes plus what `ledger` still charges
    /// fit the budget less its reserve; when handles sharing one physical [`PciAddress`] fit that GPU
    /// pool's figure together; and when what it puts in the host's memory, its `Host` devices' bytes and
    /// its host staging together, fits the host's figure beside what the ledger charges them.
    pub fn admit(&self, footprint: &Footprint, ledger: &Ledger) -> Result<(), CapacityRefusal> {
        for device in footprint.devices() {
            let required = footprint.device_bytes(device)?;
            let (bytes, reserve) = match self.devices.get(&device) {
                None => return Err(CapacityRefusal::UnknownDevice { device }),
                Some(DeviceBudget::Unknown) => {
                    return Err(CapacityRefusal::UnknownBudget { device });
                }
                Some(&DeviceBudget::Known { bytes, reserve }) => (bytes, reserve),
            };
            let charged = ledger.charged(device);
            let available = bytes.saturating_sub(reserve);
            let needed = required
                .checked_add(charged)
                .ok_or(CapacityError::Overflow { device })?;
            if needed > available {
                return Err(CapacityRefusal::OverBudget {
                    device,
                    required,
                    charged,
                    available,
                    largest: footprint.largest(device, LARGEST_NAMED),
                });
            }
        }
        self.admit_shared_devices(footprint, ledger)?;
        self.admit_host(footprint, ledger)
    }

    fn admit_shared_devices(
        &self,
        footprint: &Footprint,
        ledger: &Ledger,
    ) -> Result<(), CapacityRefusal> {
        for (&pci, shared) in &self.shared_devices {
            let mut required = 0u64;
            let mut charged = 0u64;
            for &device in &shared.devices {
                required = required
                    .checked_add(footprint.device_bytes(device)?)
                    .ok_or(CapacityError::Overflow { device })?;
                charged = charged.saturating_add(ledger.charged(device));
            }
            let needed = required.saturating_add(charged);
            if needed == 0 {
                continue;
            }
            let available = shared
                .available()
                .ok_or(CapacityRefusal::UnknownSharedDevice { pci, required })?;
            if needed > available {
                return Err(CapacityRefusal::OverSharedDevice {
                    pci,
                    required,
                    charged,
                    available,
                });
            }
        }
        Ok(())
    }

    fn admit_host(&self, footprint: &Footprint, ledger: &Ledger) -> Result<(), CapacityRefusal> {
        let staging = footprint.host_staging();
        let Some(host) = &self.host else {
            // Staging with no host figure to hold it to: unknown is never unlimited.
            return match staging {
                0 => Ok(()),
                required => Err(CapacityRefusal::UnknownHost { required }),
            };
        };
        let mut required = staging;
        let mut charged = 0u64;
        for &device in &host.devices {
            required = required
                .checked_add(footprint.device_bytes(device)?)
                .ok_or(CapacityError::Overflow { device })?;
            charged = charged.saturating_add(ledger.charged(device));
        }
        let needed = required.saturating_add(charged);
        if needed == 0 {
            return Ok(());
        }
        let available = host
            .available()
            .ok_or(CapacityRefusal::UnknownHost { required })?;
        if needed > available {
            return Err(CapacityRefusal::OverHost {
                required,
                charged,
                available,
            });
        }
        Ok(())
    }
}

/// What planning one candidate produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidatePlan {
    /// The allocations the candidate retains once prepared.
    pub footprint: Footprint,
    /// Bytes per device the planner still holds after it released the candidate: nonzero only for an
    /// allocation it cannot prove freed. Charged against every later candidate.
    pub residue: BTreeMap<DeviceId, u64>,
    /// Bytes of the weight store the planning pass read: zero, because the planning device only sizes
    /// weights. A receipt that planning does not load the checkpoint once per candidate.
    pub weight_bytes_read: u64,
    /// Kernels this candidate's planning engine took through the kernel cache: only those no earlier
    /// candidate of the same [`Planner`] had already resolved, so the sum over a planning pass is the
    /// number of distinct kernels (POOT-1068).
    pub kernels_resolved: u64,
    /// The device and the compiler of each planned stage ([`super::DriverStats::planned_with`]): the device's
    /// compiler when the planner was given its facts, `None` for a stage planned by the register model alone.
    pub planned_with: Vec<(DeviceId, Option<poot_target::KernelCompiler>)>,
    /// Programs the planning driver compiled (POOT-1603): one per prepared entry, the count the serving driver
    /// no longer compiles when it is built from this candidate's [`PlannedPrograms`].
    pub compiles: u64,
}

/// A candidate the search passed over: its footprint was refused by the budget.
#[derive(Debug)]
pub struct Rejected<C> {
    /// The candidate the search passed over.
    pub candidate: C,
    /// Why it was passed over.
    pub why: CapacityRefusal,
}

/// The candidate [`fit`] chose, with every candidate it passed over to reach it.
#[derive(Debug)]
pub struct CandidateFit<C> {
    /// The first candidate whose footprint fit.
    pub chosen: C,
    /// The footprint that fit.
    pub footprint: Footprint,
    /// Candidates passed over before it, in domain order.
    pub rejected: Vec<Rejected<C>>,
    /// The residue every attempt, fitting or not, left charged.
    pub ledger: Ledger,
}

/// Why [`fit`] chose no candidate.
#[derive(Debug, thiserror::Error)]
pub enum FitError<C: std::fmt::Debug> {
    /// Every candidate of the declared domain was refused. The domain is ordered preferred first, so the last
    /// refusal is the one the workload came closest with.
    #[error(
        "no candidate of the declared domain fits: {} refused, the last because {}",
        rejected.len(),
        rejected.last().map_or_else(String::new, |last| last.why.to_string())
    )]
    NoCandidateFits {
        /// Every candidate of the domain with its reason.
        rejected: Vec<Rejected<C>>,
    },
    /// The planner failed for a reason no other candidate escapes.
    #[error("planning failed")]
    Plan(#[source] CandidatePlanError),
    /// A footprint could not be composed.
    #[error(transparent)]
    Footprint(#[from] CapacityError),
}

/// Choose the first candidate of `domain` (preferred first) whose planned footprint fits a fresh budget.
///
/// Every candidate reached is planned and checked on its own: the search never infers one candidate's
/// size from another's, so a domain that is not monotonic is searched correctly. A candidate planning itself
/// cannot hold ([`CandidatePlanError::capacity_refusal`]) is passed over like one the budget refuses. `observe`
/// is called once per planned candidate, at admission, so a budget that moved since the device opened is the one
/// used. A candidate's [`CandidatePlan::residue`] is charged to the ledger whether or not the candidate fit.
pub fn fit<C: Copy + std::fmt::Debug>(
    domain: &[C],
    mut plan: impl FnMut(&C) -> Result<CandidatePlan, CandidatePlanError>,
    mut observe: impl FnMut() -> Budget,
) -> Result<CandidateFit<C>, FitError<C>> {
    let mut ledger = Ledger::default();
    let mut rejected = Vec::new();
    for &candidate in domain {
        let planned = match plan(&candidate) {
            Ok(planned) => planned,
            // Any other plan failure is one no candidate escapes: it ends the search.
            Err(error) => match error.capacity_refusal() {
                Some(why) => {
                    rejected.push(Rejected { candidate, why });
                    continue;
                }
                None => return Err(FitError::Plan(error)),
            },
        };
        for (&device, &bytes) in &planned.residue {
            ledger.charge(device, bytes)?;
        }
        match observe().admit(&planned.footprint, &ledger) {
            Ok(()) => {
                return Ok(CandidateFit {
                    chosen: candidate,
                    footprint: planned.footprint,
                    rejected,
                    ledger,
                });
            }
            Err(refusal) => rejected.push(Rejected {
                candidate,
                why: refusal,
            }),
        }
    }
    Err(FitError::NoCandidateFits { rejected })
}

/// Each device's live bytes by role, as its own runtime counters report them.
pub type LiveBytes = Vec<(DeviceId, Vec<(BufferRole, u64)>)>;

/// Check a prepared driver's live role bytes against its plan and a fresh budget, before it serves, one
/// device at a time.
///
/// On each device a role may not hold more live bytes than that device planned for it (a plan that
/// under-counted admitted nothing), except [`BufferRole::Staging`], which runtimes allocate privately and
/// the reserve bounds; the refusal names that device. Nor may the executor hold more host staging
/// (`live_staging`, [`Driver::live_host_staging`]) than the plan counted. The live bytes, not the plan, are
/// then admitted against the budget: the plan chose the candidate, the counters prove it.
pub fn verify_prepared(
    planned: &Footprint,
    live: &LiveBytes,
    live_staging: u64,
    budget: &Budget,
    ledger: &Ledger,
) -> Result<(), CapacityRefusal> {
    if live_staging > planned.host_staging() {
        return Err(CapacityRefusal::StagingUnderestimated {
            planned: planned.host_staging(),
            actual: live_staging,
        });
    }
    let mut actual = Footprint::new().with_host_staging(live_staging);
    for (device, roles) in live {
        let device = *device;
        let planned_roles = planned.role_bytes(device)?;
        for &(role, bytes) in roles {
            if role != BufferRole::Staging {
                let planned_bytes = planned_roles
                    .iter()
                    .find(|(planned_role, _)| *planned_role == role)
                    .map_or(0, |&(_, bytes)| bytes);
                if bytes > planned_bytes {
                    return Err(CapacityRefusal::Underestimated {
                        device,
                        role,
                        planned: planned_bytes,
                        actual: bytes,
                    });
                }
            }
            actual.insert(AllocationOwner {
                id: format!("live {role:?}"),
                device,
                role,
                bytes,
                lane: None,
            })?;
        }
    }
    budget.admit(&actual, ledger)
}

impl<S: State> Driver<S> {
    /// How this driver's model is placed over its executor's devices.
    pub fn placement(&self) -> &Placement {
        self.runtime.placed.placement()
    }

    /// The bytes of the host staging buffers the executor holds now; zero for one device.
    pub fn live_host_staging(&self) -> u64 {
        self.runtime
            .executor
            .host_admission()
            .map_or(0, |host| host.staging_bytes)
    }

    /// The live bytes per role of each device, from the executor's per-device counters, for the roles
    /// that have allocated.
    pub fn live_device_bytes(&self) -> LiveBytes {
        self.runtime
            .executor
            .device_memory()
            .into_iter()
            .map(|memory| {
                let roles = memory
                    .live
                    .into_iter()
                    .map(|(role, snapshot): (BufferRole, MemoryCounterSnapshot)| {
                        (role, snapshot.live_bytes)
                    })
                    .collect();
                (memory.device, roles)
            })
            .collect()
    }

    /// The live bytes per role the executor's runtime counters report, summed over its devices.
    pub fn live_role_bytes(&self) -> Vec<(BufferRole, u64)> {
        let mut total: Vec<(BufferRole, u64)> = Vec::new();
        for (_, roles) in self.live_device_bytes() {
            for (role, bytes) in roles {
                match total.iter_mut().find(|(seen, _)| *seen == role) {
                    Some((_, sum)) => *sum = sum.saturating_add(bytes),
                    None => total.push((role, bytes)),
                }
            }
        }
        total
    }

    /// The targets the executor drives, as it reports them now.
    pub fn targets(&self) -> TargetSet {
        self.runtime.executor.target_set()
    }

    /// Each device's memory as the executor reports it now, with the bytes this driver already holds
    /// on it.
    pub fn observation(&self) -> Observation {
        Observation::of(&*self.runtime.executor)
    }
}

/// Whether a model must encode or only does when its family has an `encode` program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeNeed {
    /// An encoder: a family that refuses `Encode` is an error.
    Required,
    /// A generative model: a family that refuses `Encode` serves generation only.
    IfTraced,
}

/// The one encode preparation, planned and real: admit `shapes` on `driver` as `need` says. Returns
/// whether the entries are prepared.
pub fn prepare_encode<S: State>(
    driver: &mut Driver<S>,
    shapes: &EncodeShapes,
    need: EncodeNeed,
) -> Result<bool, DriverError> {
    match need {
        EncodeNeed::Required => driver.prepare_encode(shapes).map(|_| true),
        EncodeNeed::IfTraced => driver.prepare_encode_if_traced(shapes),
    }
}

/// Why a candidate could not be planned.
#[derive(Debug, thiserror::Error)]
pub enum CandidatePlanError {
    /// The production `prepare` refused the candidate: the typed driver error, unflattened.
    #[error(transparent)]
    Driver(#[from] DriverError),
    /// A footprint could not be composed.
    #[error(transparent)]
    Footprint(#[from] CapacityError),
    /// The shared kernel cache belongs to another model or target.
    #[error(transparent)]
    SharedKernels(#[from] SharedKernelsMismatch),
}

impl CandidatePlanError {
    /// Why this candidate does not fit, where planning failed only because a memory or a device cannot hold what
    /// the candidate puts there: a smaller candidate may. Planning over several devices admits the carried state's
    /// homes, each compiled entry and the planned host staging as it goes, so those are refused before there is a
    /// footprint to admit. Every other failure is `None`, a capacity no one can state included.
    fn capacity_refusal(&self) -> Option<CapacityRefusal> {
        let Self::Driver(error) = self else {
            return None;
        };
        let refused = match error {
            DriverError::Unsupported(Unsupported::Residency(refusal)) => match **refusal {
                ResidencyPlanError::Capacity(refused) => refused,
                _ => return None,
            },
            DriverError::Unsupported(Unsupported::Compile(StagedCompileError::Capacity(
                refused,
            ))) => *refused,
            DriverError::Device(ExecError::Coordinator(refusal)) => match **refusal {
                CoordinatorError::Capacity(refused) => refused,
                CoordinatorError::HostMemory { need, free } => {
                    return Some(CapacityRefusal::OverHost {
                        required: need,
                        charged: 0,
                        available: free,
                    });
                }
                CoordinatorError::SharedDeviceMemory {
                    pci,
                    need,
                    free,
                    charged,
                } => {
                    return Some(CapacityRefusal::OverSharedDevice {
                        pci,
                        required: need,
                        charged,
                        available: free,
                    });
                }
                _ => return None,
            },
            _ => return None,
        };
        match refused {
            AccountingError::CapacityExceeded { .. }
            | AccountingError::DeviceCapacityExceeded { .. }
            | AccountingError::SharedDeviceCapacityExceeded { .. } => {
                Some(CapacityRefusal::Planning(refused))
            }
            AccountingError::Overflow { .. }
            | AccountingError::UnknownCapacity { .. }
            | AccountingError::UnbudgetedDevice { .. }
            | AccountingError::UnbudgetedSharedDevice { .. } => None,
        }
    }
}

/// Bytes kept back on every device for allocations the planner cannot see: recordings, staging and
/// driver state a runtime makes on its own. A bound, not a measurement; the live counters are checked
/// against the budget less this after prepare.
pub const SUPPORT_RESERVE_BYTES: u64 = 256 << 20;

/// Log one `device_memory` event per device at `phase`: what the runtime reports free and what the process holds
/// by its own counters. Reading these in order finds the phase where a plan and the device part ways
/// (POOT-1347). The events are `info` on target `poot_llm::device_memory`, so the subscriber's filter turns them
/// on (`RUST_LOG=poot_llm::device_memory=info`); nothing is read or formatted while that target is filtered out.
pub(crate) fn log_device_memory(executor: &dyn Executor, phase: &str) {
    if !tracing::enabled!(target: "poot_llm::device_memory", tracing::Level::INFO) {
        return;
    }
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    for observed in Observation::of(executor).devices {
        tracing::info!(
            target: "poot_llm::device_memory",
            phase,
            device = ?observed.device,
            free_gib = observed.free_bytes.map(gib),
            held_gib = gib(observed.held_bytes),
            "device_memory"
        );
    }
}

/// Why a workload was not admitted before anything was allocated.
#[derive(Debug, thiserror::Error)]
pub enum AdmitError {
    /// The workload could not be planned.
    #[error(transparent)]
    Plan(#[from] CandidatePlanError),
    /// Not even the smallest prefill chunk fits the device: the refusal is that chunk's, naming the
    /// biggest allocations and the shortfall.
    #[error("no prefill chunk fits the device; at the smallest, {chunk} tokens: {refusal}")]
    NoChunkFits {
        /// The smallest chunk tried.
        chunk: NonZeroUsize,
        /// Why its footprint was refused.
        refusal: CapacityRefusal,
    },
    /// A footprint could not be composed.
    #[error(transparent)]
    Footprint(#[from] CapacityError),
}

/// The prefill chunks to try for a prompt of up to `desired` tokens, largest first: `desired`, then each
/// half rounded down to a multiple of `granule` (a chunk is a granule multiple), down to one granule.
pub fn chunk_candidates(desired: NonZeroUsize, granule: NonZeroUsize) -> Vec<NonZeroUsize> {
    let granule = granule.get();
    let mut chunks = vec![desired];
    let mut chunk = desired.get();
    while chunk > granule {
        chunk = (chunk / 2 / granule).max(1) * granule;
        chunks.push(NonZeroUsize::new(chunk).expect("a granule multiple"));
    }
    chunks
}

/// The prefill chunk a workload runs with, and the footprint that chunk plans.
#[derive(Debug)]
pub struct FittedChunk {
    /// The largest candidate whose footprint fits the device (the first candidate when it fits, or
    /// when the device cannot say how much memory it has).
    pub chunk: NonZeroUsize,
    /// What the chunk allocates, or `None` where the device's budget is unknown and nothing was admitted.
    pub footprint: Option<Footprint>,
    /// Kernel artifacts the fit's planning pass built by running the compiler.
    pub artifact_builds: u64,
}

/// Choose the prefill chunk of `shapes` on the one device of `targets` before the driver allocates a
/// byte: each candidate (largest first, see [`chunk_candidates`]) is planned over a recording device,
/// nothing uploaded, and the first whose footprint fits what the device reports it can allocate now (`observe`, read once per candidate), less
/// [`SUPPORT_RESERVE_BYTES`], is chosen.
///
/// Under [`PrefillChunkPolicy::Auto`], when the target reports a last-level cache size
/// (`DeviceCaps::llc_bytes`), candidates above the LLC-derived performance ceiling (accounting for the
/// planned prefill activation footprint and any routed MoE expert sparsity) are skipped before admission.
/// Under [`PrefillChunkPolicy::Explicit`], or when `llc_bytes` is `None`, the caller's candidates are
/// evaluated verbatim, subject only to device memory fit.
///
/// A device that cannot report its free memory admits nothing and keeps the first active candidate. When
/// no candidate fits, the smallest one's [`CapacityRefusal::OverBudget`] names the largest allocations and
/// the shortfall. `options.prefill_chunk` is replaced by each candidate; the caller prepares the chosen
/// chunk with the same `shapes`. `devices` are the devices' compile facts, as [`Planner::new`] takes them.
pub fn fit_prefill_chunk(
    handle: &Arc<ModelHandle>,
    targets: &TargetSet,
    devices: DeviceOptions,
    mut observe: impl FnMut() -> Observation,
    options: &DriverOptions,
    shapes: &ServingShapes<'_>,
    policy: PrefillChunkPolicy<'_>,
) -> Result<FittedChunk, AdmitError> {
    let planner = Planner::new(Arc::clone(handle), targets, Placement::Single, devices)
        .map_err(CandidatePlanError::from)?;
    let candidates = policy.candidates();
    let active_candidates = if policy.is_auto() {
        planner
            .cap_auto_prefill_chunks(options, shapes, candidates)?
            .0
    } else {
        candidates
    };
    let observe = || Budget::observed(&observe(), SUPPORT_RESERVE_BYTES);
    let fit = fit(
        active_candidates,
        |&chunk| {
            let options = DriverOptions {
                prefill_chunk: chunk,
                ..options.clone()
            };
            planner.plan(options, shapes, &[])
        },
        observe,
    );
    let artifact_builds = planner.kernels.builds();
    match fit {
        Ok(fit) => Ok(FittedChunk {
            chunk: fit.chosen,
            footprint: Some(fit.footprint),
            artifact_builds,
        }),
        Err(FitError::Plan(error)) => Err(error.into()),
        Err(FitError::Footprint(error)) => Err(error.into()),
        Err(FitError::NoCandidateFits { mut rejected }) => {
            let Some(Rejected { candidate, why }) = rejected.pop() else {
                unreachable!("a candidate list is not empty");
            };
            match why {
                CapacityRefusal::UnknownBudget { .. } => Ok(FittedChunk {
                    chunk: active_candidates[0],
                    footprint: None,
                    artifact_builds,
                }),
                refusal => Err(AdmitError::NoChunkFits {
                    chunk: candidate,
                    refusal,
                }),
            }
        }
    }
}

/// Plans candidate footprints for one model on its target devices without touching one.
pub struct Planner {
    handle: Arc<ModelHandle>,
    placed: Placed,
    /// Shared by every candidate this planner plans on one device, so codegen runs once per distinct
    /// kernel. A coordinator builds its engines itself, so a placed plan resolves its own kernels.
    kernels: SharedKernels,
    /// Pool rows per routed selection when the planned drivers page their experts.
    pool: Option<NonZeroUsize>,
    /// Whether planned drivers prepare multi-token prefill pieces one row at a time.
    single_row_prefill: bool,
    /// The compile facts of the devices planned for ([`Planner::new`]).
    devices: DeviceOptions,
    /// The region loaders of the devices planned for whose artifacts are regions
    /// ([`Planner::for_executor`]).
    region_loaders: BTreeMap<DeviceId, Rc<dyn RegionLoader>>,
}

impl Planner {
    /// A planner for `placement` over the devices of `targets`: the footprint it returns names the bytes
    /// each device owns, so each device's budget is checked on its own. Programs are compiled for
    /// `targets` itself, so a placement whose stages cross two devices that are not peers in it
    /// ([`TargetSet::peers`]) is refused with [`poot_graph_plan::Capability::PeerCopy`].
    ///
    /// `devices` are the compile facts of the devices planned for (POOT-1505): the real executor's
    /// ([`poot_executor::Executor::device_options`]), so the planned programs are the ones the served driver
    /// compiles, register feedback included. A tool with no device to ask passes devices with no facts on purpose
    /// (`DeviceOptions::none_for`), and its plans record no compiler. A planner built so holds no region loader,
    /// so it refuses a program for a device whose artifacts are regions as the engine refuses one; an executor's
    /// planner is [`Planner::for_executor`].
    pub fn new(
        handle: Arc<ModelHandle>,
        targets: &TargetSet,
        placement: Placement,
        devices: DeviceOptions,
    ) -> Result<Self, DriverError> {
        let placed = Placed::resolve(targets.clone(), placement)?;
        let target = targets.devices()[0].1.id();
        Ok(Self {
            handle,
            placed,
            kernels: SharedKernels::new(target),
            pool: None,
            single_row_prefill: false,
            devices,
            region_loaders: BTreeMap::new(),
        })
    }

    /// A planner for `placement` over `executor`'s own devices: [`Planner::new`] over its target set with its
    /// compile facts under `limits`, and each device whose artifacts are regions (an NPU) planned with the loader
    /// it carries ([`Executor::region_loader`]), so its stand-in compiles what the device would and refuses what
    /// its loader refuses.
    pub fn for_executor(
        handle: Arc<ModelHandle>,
        executor: &dyn Executor,
        placement: Placement,
        limits: CompileLimits,
    ) -> Result<Self, DriverError> {
        let targets = executor.target_set();
        let mut planner = Self::new(handle, &targets, placement, executor.device_options(limits))?;
        planner.region_loaders = targets
            .devices()
            .iter()
            .filter_map(|&(id, _)| executor.region_loader(id).map(|loader| (id, loader)))
            .collect();
        Ok(planner)
    }

    /// Plan candidates whose routed experts are paged through `slots_per_layer` pool rows per selection
    /// ([`Driver::with_expert_pool`]): the pool rows, the maps and the entries' arenas are what the
    /// production preparation allocates, so the footprint carries them. The refills write through the
    /// device's own staging, which the budget's runtime reserve covers.
    pub fn with_expert_pool(mut self, slots_per_layer: NonZeroUsize) -> Self {
        self.pool = Some(slots_per_layer);
        self
    }

    /// Plan candidates whose multi-token prefill steps prepare and execute one row at a time
    /// ([`Driver::with_single_row_prefill`]), while decode and verify windows prepare across
    /// `ServingShapes::rows`.
    #[must_use]
    pub fn with_single_row_prefill(mut self) -> Self {
        self.single_row_prefill = true;
        self
    }

    /// Cap descending `candidates` by the target's last-level cache (`DeviceCaps::llc_bytes`) and
    /// the model's compiled prefill activation/MoE profile ([`PrefillChunkPolicy::Auto`] rule),
    /// returning `(capped_candidates, weight_bytes_read, kernels_resolved)`.
    /// Returns `(candidates, 0, 0)` when fewer than two candidates are supplied, when `llc_bytes`
    /// is unknown, or when the probe candidate itself hits a planning capacity refusal.
    pub fn cap_auto_prefill_chunks<'a>(
        &self,
        options: &DriverOptions,
        shapes: &ServingShapes<'_>,
        candidates: &'a [NonZeroUsize],
    ) -> Result<(&'a [NonZeroUsize], u64, u64), CandidatePlanError> {
        if candidates.len() <= 1 {
            return Ok((candidates, 0, 0));
        }
        let targets = self.placed.targets();
        let Some(llc_bytes) = target_llc_bytes(targets) else {
            return Ok((candidates, 0, 0));
        };
        let has_matrix_units = target_has_matrix_units(targets);
        let probe = probe_tokens(candidates[0], self.handle.config().prefill_granule);
        let (probe_options, prompt, row, head) = probe_plan_inputs(options, shapes, probe);
        let probe_shapes = probe_shapes(shapes.layout, &prompt, &row, &head);
        let active_rows = if self.single_row_prefill {
            NonZeroUsize::MIN
        } else {
            shapes
                .rows
                .iter()
                .copied()
                .max()
                .unwrap_or(NonZeroUsize::MIN)
        };
        match self.plan_workload_keeping(probe_options, Some((&probe_shapes, &[])), None) {
            Ok((planned, programs)) => {
                let capped = extract_profile(&programs).map_or(candidates, |profile| {
                    apply_llc_cap(
                        candidates,
                        Some(llc_bytes),
                        profile,
                        active_rows,
                        has_matrix_units,
                    )
                });
                Ok((capped, planned.weight_bytes_read, planned.kernels_resolved))
            }
            Err(error) if error.capacity_refusal().is_some() => Ok((candidates, 0, 0)),
            Err(error) => Err(error),
        }
    }

    /// Prepare `shapes` under `options` on [`PlanningDevice`]s and return what that allocated; with
    /// `carried`, the entries that bind those carriable inputs ([`Driver::prepare_carried`]) too. The preparation is the
    /// production one; only the devices are recorders, so nothing is uploaded and nothing is left
    /// behind when this returns.
    pub fn plan(
        &self,
        options: DriverOptions,
        shapes: &ServingShapes<'_>,
        carried: &[InputId],
    ) -> Result<CandidatePlan, CandidatePlanError> {
        self.plan_workload(options, Some((shapes, carried)), None)
    }

    /// [`Planner::plan`] for a workload, keeping nothing of the programs it compiled.
    pub fn plan_workload(
        &self,
        options: DriverOptions,
        serving: Option<(&ServingShapes<'_>, &[InputId])>,
        encode: Option<(&EncodeShapes, EncodeNeed)>,
    ) -> Result<CandidatePlan, CandidatePlanError> {
        self.plan_workload_keeping(options, serving, encode)
            .map(|(planned, _)| planned)
    }

    /// Plan one driver that serves `serving` and encodes `encode`: both preparations run on the same
    /// recorded driver, so one footprint covers them. [`Planner::plan`] is the generation-only case. The
    /// programs the planning compiled come back with the footprint, as the record the serving driver of this
    /// candidate is built from ([`Driver::from_plan`]).
    pub fn plan_workload_keeping(
        &self,
        options: DriverOptions,
        serving: Option<(&ServingShapes<'_>, &[InputId])>,
        encode: Option<(&EncodeShapes, EncodeNeed)>,
    ) -> Result<(CandidatePlan, PlannedPrograms), CandidatePlanError> {
        match serving {
            Some((shapes, carried)) => self.plan_with(options, |driver| {
                let mut driver = driver.prepare(shapes)?;
                if !carried.is_empty() {
                    driver.prepare_carried(shapes, carried)?;
                }
                if let Some((shapes, need)) = encode {
                    prepare_encode(&mut driver, shapes, need)?;
                }
                Ok(driver)
            }),
            None => self.plan_with(options, |mut driver| {
                if let Some((shapes, need)) = encode {
                    prepare_encode(&mut driver, shapes, need)?;
                }
                Ok(driver)
            }),
        }
    }

    /// Open a driver over recording devices, run the production `prepare` on it and read what it
    /// allocated.
    fn plan_with<S: State>(
        &self,
        options: DriverOptions,
        prepare: impl FnOnce(Driver) -> Result<Driver<S>, DriverError>,
    ) -> Result<(CandidatePlan, PlannedPrograms), CandidatePlanError> {
        let records: Records = Arc::default();
        let counters: Vec<(DeviceId, MemoryCounters)> = self
            .placed
            .targets()
            .devices()
            .iter()
            .map(|&(id, _)| (id, MemoryCounters::new()))
            .collect();
        let mut devices = self
            .placed
            .targets()
            .devices()
            .iter()
            .zip(&counters)
            .map(|(&(id, target), (_, counters))| {
                // The planned device's own topology: its domain and its host's size, which what the planning
                // coordinator holds there is admitted against, and how it shares memory, which decides the
                // homes the executable is planned with.
                let topology = self
                    .placed
                    .targets()
                    .topology(id)
                    .unwrap_or(MemoryTopology::unmeasured(MemoryDomain::Local));
                (
                    id,
                    PlanningDevice {
                        id,
                        target,
                        topology,
                        loader: self.region_loaders.get(&id).cloned(),
                        counters: counters.clone(),
                        records: Arc::clone(&records),
                    },
                )
            })
            .collect::<Vec<_>>();
        let mut driver = match self.placed.placement() {
            Placement::Single => {
                let (id, device) = devices.remove(0);
                Driver::new(
                    Arc::clone(&self.handle),
                    Box::new(
                        Engine::new(device)
                            .with_shared_kernels(self.kernels.clone())?
                            .planning_for(self.devices.of(id)),
                    ),
                    options,
                )?
            }
            Placement::Pipeline { .. }
            | Placement::Tensor { .. }
            | Placement::ByStepWidth { .. } => {
                let recorders = devices
                    .into_iter()
                    .map(|(id, device)| CoordinatorDevice::new(id, device))
                    .collect();
                let coordinator = Coordinator::new(recorders)
                    .map_err(|e| DriverError::Device(ExecError::from(e)))?
                    .planning_for(&self.devices);
                // The caller's set, not the recorders': it states whether the devices copy to one
                // another, and compile refuses a stage cut when they do not.
                Driver::over_group(
                    Arc::clone(&self.handle),
                    Box::new(coordinator),
                    options,
                    self.placed.clone(),
                )?
            }
        };
        if self.single_row_prefill {
            driver = driver.with_single_row_prefill();
        }
        if let Some(slots) = self.pool {
            driver = driver.with_expert_pool(slots)?;
        }
        let driver = prepare(driver.recording())?;
        let mut footprint = Footprint::new();
        for record in records.lock().expect("planning records").iter() {
            if record.live {
                footprint.insert(AllocationOwner {
                    id: record.id.clone(),
                    device: record.device,
                    role: record.role,
                    bytes: record.bytes,
                    lane: Some(Lane {
                        storage: record.storage,
                        elems: record.elems,
                    }),
                })?;
            }
        }
        // The staging the planning coordinator allocated for the host-staged transfers: the entries' real
        // figures, in the host's memory.
        let footprint = footprint.with_host_staging(driver.live_host_staging());
        let stats = driver.executor_stats();
        let driver_stats = driver.stats();
        let (planned_with, compiles) = (driver_stats.planned_with, driver_stats.compiles);
        let programs = driver.into_programs(self.placed.placement().clone(), self.pool);
        let residue = counters
            .iter()
            .map(|(device, counters)| (*device, counters.total_live_bytes()))
            .filter(|&(_, held)| held != 0)
            .collect();
        Ok((
            CandidatePlan {
                weight_bytes_read: stats.weight_bytes_read,
                kernels_resolved: stats.kernels_resolved,
                planned_with,
                compiles,
                footprint,
                residue,
            },
            programs,
        ))
    }
}

#[derive(Debug)]
struct Record {
    id: String,
    device: DeviceId,
    role: BufferRole,
    bytes: u64,
    storage: BufferStorage,
    elems: u64,
    live: bool,
}

type Records = Arc<Mutex<Vec<Record>>>;

/// A [`Device`] that records every allocation the engine asks for and executes nothing. Its target is
/// the real device's, so the planner and codegen decide exactly what they decide there.
struct PlanningDevice {
    id: DeviceId,
    target: Target,
    /// The planned device's memory topology.
    topology: MemoryTopology,
    /// The planned device's region loader, where its artifacts are regions.
    loader: Option<Rc<dyn RegionLoader>>,
    counters: MemoryCounters,
    records: Records,
}

struct PlanningBuffer {
    records: Records,
    /// The record of the allocation this buffer owns, and its live-bytes charge: `None` for a typed view
    /// ([`Device::view`]) and an imported home ([`Device::import`]), which allocate and charge nothing.
    owned: Option<(usize, AllocGuard)>,
    elems: usize,
    storage: BufferStorage,
}

impl Drop for PlanningBuffer {
    fn drop(&mut self) {
        let Some((index, _)) = &self.owned else {
            return;
        };
        if let Ok(mut records) = self.records.lock() {
            records[*index].live = false;
        }
    }
}

/// Why a planning device refused a call.
#[derive(Debug, thiserror::Error)]
enum PlanningError {
    /// A planning device does not execute: only loading an entry is asked of it.
    #[error("a planning device executes nothing")]
    Executes,
    /// An arena buffer refused a typed view, as an executing device would.
    #[error("view refused")]
    View(#[from] poot_target::ViewError),
}

impl Device for PlanningDevice {
    type Buffer = PlanningBuffer;
    type Kernel = ();
    type Recording = ();
    type Error = PlanningError;

    /// The planned device's topology, though a planning device owns no memory ([`MemoryBound::RecordsOnly`]).
    fn memory_topology(&self) -> MemoryTopology {
        self.topology
    }

    /// A home the planned device would export: recorded where it was allocated, with no memory behind it.
    fn export(
        &mut self,
        buffer: &PlanningBuffer,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        if !self.topology.share.export.contains(&mechanism) {
            return Err(ShareError::Unsupported(mechanism));
        }
        Ok(SharedMemory::Recorded {
            mechanism,
            bytes: (buffer.elems * buffer.storage.element().byte_width()) as u64,
        })
    }

    /// A home the planned device would import: its exporter's record counts it, so nothing is recorded here.
    fn import(
        &mut self,
        memory: &SharedMemory,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<PlanningBuffer, ShareError> {
        let mechanism = memory.mechanism();
        if !matches!(memory, SharedMemory::Recorded { .. })
            || !self.topology.share.import.contains(&mechanism)
        {
            return Err(ShareError::Unsupported(mechanism));
        }
        Ok(PlanningBuffer {
            records: Arc::clone(&self.records),
            owned: None,
            elems,
            storage,
        })
    }

    fn region_loader(&self) -> Option<&Rc<dyn RegionLoader>> {
        self.loader.as_ref()
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        self.target
    }

    /// Sizes weights from their shapes and stored lengths: a plan needs how many bytes a weight takes, never
    /// the bytes, so planning a candidate reads and encodes none of the checkpoint.
    fn weight_upload(&self) -> WeightUpload {
        WeightUpload::SizeOnly
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.counters.snapshot_all()
    }

    /// A planning device owns no memory: the footprint it records is what the fit admits against the
    /// real devices' budgets, so a coordinator over planning devices refuses no candidate the fit is
    /// there to pass over.
    fn memory_bound(&self) -> MemoryBound {
        MemoryBound::RecordsOnly
    }

    /// A coordinator over planning devices copies between them as the planned devices do.
    fn peering() -> Option<Peering<Self>> {
        Some(Peering::collectives())
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<PlanningBuffer, PlanningError> {
        self.allocate_named("unnamed", role, storage, elems)
    }

    /// Keeps the engine's name for the allocation, so a footprint and a budget refusal name the weight,
    /// state or arena slot rather than a position.
    fn allocate_named(
        &mut self,
        name: &str,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<PlanningBuffer, PlanningError> {
        let bytes = (elems as u64).saturating_mul(storage.element().byte_width() as u64);
        let guard = self.counters.record_alloc(role, bytes);
        let mut records = self.records.lock().expect("planning records");
        let index = records.len();
        records.push(Record {
            id: format!("{name} #{index}"),
            device: self.id,
            role,
            bytes,
            storage,
            elems: elems as u64,
            live: true,
        });
        Ok(PlanningBuffer {
            records: Arc::clone(&self.records),
            owned: Some((index, guard)),
            elems,
            storage,
        })
    }

    fn view(
        &self,
        buffer: &PlanningBuffer,
        storage: BufferStorage,
    ) -> Result<PlanningBuffer, PlanningError> {
        Ok(PlanningBuffer {
            records: Arc::clone(&buffer.records),
            owned: None,
            elems: buffer.storage.view_elems(buffer.elems, storage)?,
            storage,
        })
    }

    fn buffer_elems(&self, buffer: &PlanningBuffer) -> usize {
        buffer.elems
    }

    fn load_kernel(&mut self, _key: &str, _kernel: CompiledKernel) -> Result<(), PlanningError> {
        Ok(())
    }

    fn begin(&mut self) -> Result<(), PlanningError> {
        Ok(())
    }

    fn dispatch(&mut self, _dispatch: DeviceDispatch<'_, Self>) -> Result<(), PlanningError> {
        Ok(())
    }

    fn copy(
        &mut self,
        _src: &PlanningBuffer,
        _src_offset: u64,
        _dst: &PlanningBuffer,
    ) -> Result<(), PlanningError> {
        Ok(())
    }

    fn finish(&mut self) -> Result<(), PlanningError> {
        Ok(())
    }

    fn replay(&mut self, _recording: &()) -> Result<(), PlanningError> {
        Err(PlanningError::Executes)
    }

    /// Loading an entry uploads constants; the planning device drops the bytes.
    fn write_with(
        &mut self,
        _dst: &PlanningBuffer,
        _offset: usize,
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), PlanningError> {
        Ok(())
    }

    fn read(&mut self, _src: &PlanningBuffer, _out: &mut [u8]) -> Result<(), PlanningError> {
        Err(PlanningError::Executes)
    }

    /// Nothing is ever submitted to a planning device ([`Self::replay`] is refused), so every wait is
    /// already satisfied: a coordinator over planning devices waits for them before it frees anything.
    fn synchronize(&mut self) -> Result<(), PlanningError> {
        Ok(())
    }

    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }

    fn abort(&mut self) -> Result<(), PlanningError> {
        Ok(())
    }
}

/// A planning device exchanges nothing: a coordinator over planning devices admits routes, events and
/// copies so the preparation it plans is the production one, and records the staging they would own.
impl Collectives for PlanningDevice {
    type Event = ();

    fn native_counters(&self) -> NativeCounters {
        NativeCounters::default()
    }

    fn support_bound(&self) -> SupportBound {
        SupportBound::default()
    }

    fn open_route(&mut self, _peer: &Self) -> Result<(), PlanningError> {
        Ok(())
    }

    fn create_event(&mut self) -> Result<(), PlanningError> {
        Ok(())
    }

    fn record_event(&mut self, _event: &()) -> Result<(), PlanningError> {
        Ok(())
    }

    fn wait_event(&mut self, _event: &()) -> Result<(), PlanningError> {
        Ok(())
    }

    fn peer_copy(
        &mut self,
        _src: &PlanningBuffer,
        _dst: &PlanningBuffer,
        _bytes: usize,
    ) -> Result<(), PlanningError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_graph_plan::test_support::gpu_caps_mut;

    const D0: DeviceId = DeviceId(0);
    const D1: DeviceId = DeviceId(1);

    fn owner(id: &str, device: DeviceId, role: BufferRole, bytes: u64) -> AllocationOwner {
        AllocationOwner {
            id: id.to_string(),
            device,
            role,
            bytes,
            lane: None,
        }
    }

    fn known(bytes: u64) -> DeviceBudget {
        DeviceBudget::Known { bytes, reserve: 0 }
    }

    /// The fake owners of a serving candidate: weights shared by both entries (declared by each), a
    /// window-clamped KV (`min(max_seq, WINDOW)` positions, so size is not affine in `max_seq`), two
    /// distinct live arenas (prefill and decode), and a draft model's own weights on the second device.
    const WINDOW: u64 = 1024;
    const KV_PER_POSITION: u64 = 4;
    const PREFILL_ARENA: u64 = 300;
    const DECODE_ARENA: u64 = 100;
    const WEIGHTS: u64 = 1000;
    const DRAFT_WEIGHTS: u64 = 200;

    fn candidate_footprint(max_seq: u64) -> Footprint {
        let mut footprint = Footprint::new();
        for entry in ["prefill", "decode"] {
            // Every entry names the one shared weight allocation; it is counted once.
            footprint
                .insert(owner("weights", D0, BufferRole::Weight, WEIGHTS))
                .unwrap();
            let arena = if entry == "prefill" {
                PREFILL_ARENA
            } else {
                DECODE_ARENA
            };
            footprint
                .insert(owner(
                    &format!("arena {entry}"),
                    D0,
                    BufferRole::Activation,
                    arena,
                ))
                .unwrap();
        }
        footprint
            .insert(owner(
                "kv",
                D0,
                BufferRole::State,
                max_seq.min(WINDOW) * KV_PER_POSITION,
            ))
            .unwrap();
        footprint
            .insert(owner(
                "draft weights",
                D1,
                BufferRole::Weight,
                DRAFT_WEIGHTS,
            ))
            .unwrap();
        footprint
    }

    /// SC-004: shared owners once, distinct live arenas summed, a window-clamped size not extrapolated,
    /// and the draft owner on its own device.
    #[test]
    fn composition_counts_shared_once_and_sums_distinct_arenas() {
        let footprint = candidate_footprint(512);
        assert_eq!(
            footprint.device_bytes(D0).unwrap(),
            WEIGHTS + PREFILL_ARENA + DECODE_ARENA + 512 * KV_PER_POSITION,
            "weights once, both arenas summed (not their max), kv at its own size"
        );
        assert_eq!(footprint.device_bytes(D1).unwrap(), DRAFT_WEIGHTS);
        // Above the window the kv stops growing: two samples below it would extrapolate past it.
        assert_eq!(
            candidate_footprint(4096).device_bytes(D0).unwrap(),
            candidate_footprint(1024).device_bytes(D0).unwrap()
        );
    }

    /// SC-004: the largest candidate of the declared domain that fits is admitted and the next one is
    /// refused, with uneven per-device capacities: device 1 is small, so it alone refuses a draft that
    /// device 0's headroom could hold.
    #[test]
    fn fit_admits_the_largest_fitting_candidate_and_refuses_the_next() {
        let weights_and_arenas = WEIGHTS + PREFILL_ARENA + DECODE_ARENA;
        // 700 positions fit, 800 do not: the budget is exactly 700 positions of kv above the rest.
        let device0 = weights_and_arenas + 700 * KV_PER_POSITION;
        let budget = Budget::new()
            .with(D0, known(device0))
            .with(D1, known(DRAFT_WEIGHTS));
        let domain = [800u64, 700, 600];
        let fitted = fit(
            &domain,
            |&max_seq| {
                Ok::<_, CandidatePlanError>(CandidatePlan {
                    footprint: candidate_footprint(max_seq),
                    residue: BTreeMap::new(),
                    weight_bytes_read: 0,
                    kernels_resolved: 0,
                    planned_with: Vec::new(),
                    compiles: 0,
                })
            },
            || budget.clone(),
        )
        .expect("a candidate fits");
        assert_eq!(fitted.chosen, 700);
        assert_eq!(fitted.rejected.len(), 1, "only the next-larger was refused");
        assert_eq!(fitted.rejected[0].candidate, 800);
        let CapacityRefusal::OverBudget {
            device,
            required,
            available,
            ..
        } = &fitted.rejected[0].why
        else {
            panic!(
                "the refusal is typed over-budget: {:?}",
                fitted.rejected[0].why
            );
        };
        assert_eq!(
            (*device, *required, *available),
            (D0, device0 + 100 * KV_PER_POSITION, device0)
        );
    }

    /// SC-004: a budget is per device. Device 1 is a byte short for the draft; the devices' summed
    /// capacity would hold the plan, so a global figure admits what one device cannot hold.
    #[test]
    fn a_short_device_refuses_even_when_the_sum_fits() {
        let footprint = candidate_footprint(512);
        let total = footprint.device_bytes(D0).unwrap() + footprint.device_bytes(D1).unwrap();
        let budget = Budget::new()
            .with(D0, known(total))
            .with(D1, known(DRAFT_WEIGHTS - 1));
        assert_eq!(
            budget.admit(&footprint, &Ledger::default()),
            Err(CapacityRefusal::OverBudget {
                device: D1,
                required: DRAFT_WEIGHTS,
                charged: 0,
                available: DRAFT_WEIGHTS - 1,
                largest: footprint.largest(D1, LARGEST_NAMED),
            })
        );
    }

    /// SC-004: an unknown budget, a device with no budget entry, an overflow and conflicting owners are
    /// each their own typed outcome.
    #[test]
    fn unknown_budget_overflow_and_conflicts_are_typed() {
        let footprint = candidate_footprint(512);
        let unknown = Budget::new()
            .with(D0, DeviceBudget::Unknown)
            .with(D1, known(u64::MAX));
        assert_eq!(
            unknown.admit(&footprint, &Ledger::default()),
            Err(CapacityRefusal::UnknownBudget { device: D0 })
        );
        let missing = Budget::new().with(D0, known(u64::MAX));
        assert_eq!(
            missing.admit(&footprint, &Ledger::default()),
            Err(CapacityRefusal::UnknownDevice { device: D1 })
        );
        let mut huge = Footprint::new();
        huge.insert(owner("a", D0, BufferRole::State, u64::MAX))
            .unwrap();
        huge.insert(owner("b", D0, BufferRole::State, 1)).unwrap();
        assert_eq!(
            huge.device_bytes(D0),
            Err(CapacityError::Overflow { device: D0 })
        );
        assert_eq!(
            Budget::new()
                .with(D0, known(u64::MAX))
                .admit(&huge, &Ledger::default()),
            Err(CapacityRefusal::Footprint(CapacityError::Overflow {
                device: D0
            }))
        );
        let mut conflict = Footprint::new();
        conflict
            .insert(owner("kv", D0, BufferRole::State, 8))
            .unwrap();
        assert_eq!(
            conflict.insert(owner("kv", D0, BufferRole::State, 9)),
            Err(CapacityError::ConflictingOwner {
                id: "kv".to_string(),
                device: D0,
                first_role: BufferRole::State,
                first_bytes: 8,
                second_role: BufferRole::State,
                second_bytes: 9,
            })
        );
    }

    fn sized(bytes: u64, residue: u64) -> CandidatePlan {
        let mut footprint = Footprint::new();
        footprint
            .insert(owner("all", D0, BufferRole::State, bytes))
            .unwrap();
        CandidatePlan {
            footprint,
            residue: if residue == 0 {
                BTreeMap::new()
            } else {
                BTreeMap::from([(D0, residue)])
            },
            weight_bytes_read: 0,
            kernels_resolved: 0,
            planned_with: Vec::new(),
            compiles: 0,
        }
    }

    /// SC-006: admission reads the budget at admission, not the one the device reported when it opened.
    /// The open-time budget (1000) holds the first candidate; the fresh one (600) does not, and the
    /// search stops at the first fit, planning three candidates of four.
    #[test]
    fn admission_uses_the_fresh_observation_not_the_open_time_budget() {
        let mut observations = 0;
        let mut planned = Vec::new();
        let fitted = fit(
            &[900u64, 700, 500, 300],
            |&bytes| {
                planned.push(bytes);
                Ok::<_, CandidatePlanError>(sized(bytes, 0))
            },
            || {
                observations += 1;
                Budget::new().with(D0, known(600)) // the open-time value was 1000
            },
        )
        .expect("500 fits the fresh budget");
        assert_eq!(fitted.chosen, 500);
        assert_eq!(
            planned,
            [900, 700, 500],
            "the search is bounded by the first fit"
        );
        assert_eq!(observations, 3, "one fresh observation per admission");
        let refusals: Vec<_> = fitted
            .rejected
            .iter()
            .map(|r| match &r.why {
                CapacityRefusal::OverBudget { available, .. } => (r.candidate, *available),
                other => panic!("typed over-budget expected: {other:?}"),
            })
            .collect();
        assert_eq!(refusals, [(900, 600), (700, 600)]);
    }

    /// SC-006: bytes a refused candidate's planner could not prove released stay charged and reduce
    /// what the later candidates may use. 550 fits 600 alone and does not once 100 stay charged.
    #[test]
    fn residue_of_a_refused_candidate_stays_charged() {
        let result = fit(
            &[900u64, 550],
            |&bytes| Ok::<_, CandidatePlanError>(sized(bytes, if bytes == 900 { 100 } else { 0 })),
            || Budget::new().with(D0, known(600)),
        );
        let Err(FitError::NoCandidateFits { rejected }) = result else {
            panic!("550 + 100 charged exceeds 600: {result:?}");
        };
        assert_eq!(
            rejected.iter().map(|r| r.candidate).collect::<Vec<_>>(),
            [900, 550]
        );
        let CapacityRefusal::OverBudget {
            required, charged, ..
        } = &rejected[1].why
        else {
            panic!("over-budget expected: {:?}", rejected[1].why);
        };
        assert_eq!((*required, *charged), (550, 100));
    }

    /// Completed temporary owners go back to the initial count: a candidate that planned and was
    /// refused leaves the ledger empty.
    #[test]
    fn a_refused_candidate_with_no_residue_charges_nothing() {
        let fitted = fit(
            &[900u64, 500],
            |&bytes| Ok::<_, CandidatePlanError>(sized(bytes, 0)),
            || Budget::new().with(D0, known(600)),
        )
        .unwrap();
        assert_eq!(fitted.ledger.charged(D0), 0);
    }

    /// A plan failure ends the search: no later candidate is planned.
    #[test]
    fn a_plan_failure_ends_the_search() {
        let mut planned = Vec::new();
        let failed = fit(
            &[4u64, 1],
            |&rows| {
                planned.push(rows);
                Err::<CandidatePlan, _>(CandidatePlanError::Footprint(CapacityError::Overflow {
                    device: D0,
                }))
            },
            || Budget::new().with(D0, known(100)),
        );
        assert!(matches!(failed, Err(FitError::Plan(_))));
        assert_eq!(planned, [4]);
    }

    /// POOT-1281: the planning coordinator's own refusals pass a candidate over, the host not having the new bytes
    /// included; a capacity no one can state ends the search.
    ///
    /// Mutations, each red: end the search at `CoordinatorError::HostMemory`, or at `CoordinatorError::Capacity`;
    /// pass over `AccountingError::UnknownCapacity` too.
    #[test]
    fn a_coordinators_refusal_passes_a_candidate_over_and_an_unknown_capacity_ends_the_search() {
        let searched = |refusal: CoordinatorError| {
            let mut refusal = Some(refusal);
            fit(
                &[2u64, 1],
                |&bytes| match refusal.take() {
                    Some(refusal) => Err(CandidatePlanError::Driver(DriverError::Device(
                        ExecError::Coordinator(Box::new(refusal)),
                    ))),
                    None => Ok(sized(bytes, 0)),
                },
                || Budget::new().with(D0, known(100)),
            )
        };
        let over = AccountingError::CapacityExceeded {
            domain: DomainKey::Host,
            required: 10,
            capacity: 9,
        };
        for (refusal, why) in [
            (
                CoordinatorError::HostMemory { need: 10, free: 5 },
                CapacityRefusal::OverHost {
                    required: 10,
                    charged: 0,
                    available: 5,
                },
            ),
            (
                CoordinatorError::Capacity(over),
                CapacityRefusal::Planning(over),
            ),
        ] {
            let fitted = searched(refusal).unwrap_or_else(|error| panic!("{why:?}: {error}"));
            assert_eq!(fitted.chosen, 1, "{why:?}");
            assert_eq!(fitted.rejected[0].why, why);
        }
        for refusal in [
            CoordinatorError::UnknownHostMemory { need: 10 },
            CoordinatorError::Capacity(AccountingError::UnknownCapacity {
                domain: DomainKey::Host,
                reason: poot_graph_plan::multi_device::CapacityUnknown::MissingFigure {
                    device: Some(D0),
                },
            }),
        ] {
            let result = searched(refusal);
            assert!(
                matches!(result, Err(FitError::Plan(_))),
                "an unknown capacity: {result:?}"
            );
        }
    }

    /// The live budget is what the runtime says is free plus what this process holds, under the open-time
    /// ceiling; a runtime that cannot say is unknown whatever the ceiling. Mutations: drop `held_bytes`
    /// (the second assertion), ignore the ceiling (the third), or fall back to the ceiling on `None` (the
    /// fourth).
    #[test]
    fn observed_budget_is_free_plus_held_under_the_ceiling_and_unknown_without_a_live_figure() {
        let observe = |ceiling: Option<u64>, free: Option<u64>, held: u64| {
            let mut target = Target::Gpu {
                backend: poot_target::Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            };
            gpu_caps_mut(&mut target).memory_budget_bytes = ceiling;
            Budget::observed(
                &Observation {
                    devices: vec![DeviceObservation {
                        device: D0,
                        target,
                        pci_address: Queried::Unknown,
                        free_bytes: free,
                        held_bytes: held,
                    }],
                    host: None,
                },
                10,
            )
        };
        assert_eq!(observe(Some(1000), Some(300), 0).available(D0), Some(290));
        assert_eq!(observe(Some(1000), Some(300), 200).available(D0), Some(490));
        assert_eq!(observe(Some(400), Some(300), 200).available(D0), Some(390));
        assert_eq!(observe(None, Some(300), 0).available(D0), Some(290));
        assert_eq!(observe(Some(1000), None, 200).available(D0), None);
    }

    fn on(device: DeviceId, roles: &[(BufferRole, u64)]) -> LiveBytes {
        vec![(device, roles.to_vec())]
    }

    /// The host's memory holds what its devices allocate there and the host staging together: device 0 is in
    /// it with 100 bytes, device 1 has memory of its own with 50, and 10 bytes of staging. An unknown host
    /// figure, and staging with no host figure at all, are refused, and what the ledger still charges a host
    /// device counts there.
    ///
    /// Mutations, each red: leave the staging out of the host's sum (109 admits); leave the host devices' bytes
    /// out of it (109 admits); admit an unknown host figure; admit staging where no host is budgeted.
    #[test]
    fn the_hosts_memory_holds_its_devices_bytes_and_the_staging_together() {
        let mut planned = Footprint::new().with_host_staging(10);
        planned
            .insert(owner("host kv", D0, BufferRole::State, 100))
            .unwrap();
        planned
            .insert(owner("local kv", D1, BufferRole::State, 50))
            .unwrap();
        let devices = || Budget::new().with(D0, known(1000)).with(D1, known(1000));
        let host = |bytes| devices().with_host(&[D0], bytes);
        let ledger = Ledger::default();
        assert_eq!(host(Some(110)).admit(&planned, &ledger), Ok(()));
        assert_eq!(
            host(Some(109)).admit(&planned, &ledger),
            Err(CapacityRefusal::OverHost {
                required: 110,
                charged: 0,
                available: 109,
            })
        );
        assert_eq!(
            host(None).admit(&planned, &ledger),
            Err(CapacityRefusal::UnknownHost { required: 110 })
        );
        assert_eq!(
            devices().admit(&planned, &ledger),
            Err(CapacityRefusal::UnknownHost { required: 10 })
        );
        let mut charged = Ledger::default();
        charged.charge(D0, 5).unwrap();
        charged.charge(D1, 5).unwrap();
        assert_eq!(
            host(Some(114)).admit(&planned, &charged),
            Err(CapacityRefusal::OverHost {
                required: 110,
                charged: 5,
                available: 114,
            })
        );
    }

    /// What devices may take together counts the host's memory once: the devices in it together no more than the
    /// host's figure, a device with memory of its own its own figure beside them, and an unknown figure that
    /// counts leaves the whole unknown.
    ///
    /// Mutations, each red: sum every device's figure; cap a device with memory of its own by the host's; read an
    /// unknown host figure as no cap.
    #[test]
    fn what_devices_may_take_together_counts_the_hosts_memory_once() {
        let own = DeviceId(2);
        let budget = |host| {
            Budget::new()
                .with(D0, known(60))
                .with(D1, known(70))
                .with(own, known(500))
                .with_host(&[D0, D1], host)
        };
        let all = [D0, D1, own];
        assert_eq!(budget(Some(100)).together(&all), Some(600));
        assert_eq!(budget(Some(1000)).together(&all), Some(630));
        assert_eq!(budget(None).together(&all), None);
        assert_eq!(budget(None).together(&[own]), Some(500));
    }

    /// The observed host budget is what the host could still give plus what the `Host` devices and the staging
    /// already hold; what a device with memory of its own holds is not the host's, and an unknown free figure is
    /// unknown.
    ///
    /// Mutations: leave the held bytes out (500), count every device's (1607), leave the held staging out (600),
    /// or read an unknown free figure as zero.
    #[test]
    fn the_observed_host_budget_is_free_plus_what_the_host_already_holds() {
        let target = Target::Gpu {
            backend: poot_target::Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        let observed = |free: Option<u64>| {
            let device = |device, held_bytes| DeviceObservation {
                device,
                target,
                pci_address: Queried::Unknown,
                free_bytes: Some(1000),
                held_bytes,
            };
            Budget::observed(
                &Observation {
                    devices: vec![device(D0, 100), device(D1, 1000)],
                    host: Some(HostObservation {
                        devices: vec![D0],
                        free_bytes: free,
                        staging_bytes: 7,
                    }),
                },
                10,
            )
        };
        let available = |free| observed(free).host.and_then(|host| host.available());
        assert_eq!(available(Some(HOST_RESERVE_BYTES + 500)), Some(597));
        assert_eq!(available(Some(HOST_RESERVE_BYTES - 50)), Some(47));
        assert_eq!(available(None), None);
    }

    /// POOT-1712: two host-memory devices that each fit their own per-device budget (even when each applies
    /// the 8 GiB unified floor on its own) are refused when together they leave the host less than
    /// `HOST_RESERVE_BYTES` plus `SUPPORT_RESERVE_BYTES` per `Host` device; a `Local` device adds no support
    /// reserve to the host's figure.
    ///
    /// Mutations, each red: omit `HOST_RESERVE_BYTES` from `Budget::observed` (`short` admits); omit the
    /// per-`Host`-device `reserve` or count only one device (`short` admits); count `Local` devices in the
    /// host's per-device reserve (`exact` refuses); omit the host reserve from `Budget::together` (the
    /// together figure exceeds what the host can give).
    #[test]
    fn two_host_devices_fitting_alone_are_refused_when_together_they_exceed_the_host_reserve_and_support_bound()
     {
        assert_eq!(HOST_RESERVE_BYTES, 8 << 30);
        assert_eq!(SUPPORT_RESERVE_BYTES, 256 << 20);

        const SHARE: u64 = 3 << 30;
        const LOCAL: DeviceId = DeviceId(2);
        let mut target = Target::Gpu {
            backend: poot_target::Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        gpu_caps_mut(&mut target).memory_budget_bytes = Some(64 << 30);

        let observe = |host_free: u64| {
            let unified_free = host_free.saturating_sub(8 << 30);
            Budget::observed(
                &Observation {
                    devices: vec![
                        DeviceObservation {
                            device: D0,
                            target,
                            pci_address: Queried::Unknown,
                            free_bytes: Some(unified_free),
                            held_bytes: 0,
                        },
                        DeviceObservation {
                            device: D1,
                            target,
                            pci_address: Queried::Unknown,
                            free_bytes: Some(unified_free),
                            held_bytes: 0,
                        },
                        DeviceObservation {
                            device: LOCAL,
                            target,
                            pci_address: Queried::Unknown,
                            free_bytes: Some(16 << 30),
                            held_bytes: 0,
                        },
                    ],
                    host: Some(HostObservation {
                        devices: vec![D0, D1],
                        free_bytes: Some(host_free),
                        staging_bytes: 0,
                    }),
                },
                SUPPORT_RESERVE_BYTES,
            )
        };

        let exact_host = (8 << 30) + 2 * (256 << 20) + 2 * SHARE;
        let short_budget = observe(exact_host - 1);
        let ledger = Ledger::default();

        // Each host device's share fits alone even at `exact_host - 1`.
        for device in [D0, D1] {
            let mut solo = Footprint::new();
            solo.insert(owner("kv", device, BufferRole::State, SHARE))
                .unwrap();
            assert_eq!(
                short_budget.admit(&solo, &ledger),
                Ok(()),
                "{device:?} fits alone above the reserve"
            );
        }

        // Together they need `2 * SHARE`, which fits at `exact_host` and is 1 byte over at `exact_host - 1`.
        let mut both = Footprint::new();
        both.insert(owner("kv0", D0, BufferRole::State, SHARE))
            .unwrap();
        both.insert(owner("kv1", D1, BufferRole::State, SHARE))
            .unwrap();
        both.insert(owner("local", LOCAL, BufferRole::State, 1 << 30))
            .unwrap();

        assert_eq!(
            short_budget.admit(&both, &ledger),
            Err(CapacityRefusal::OverHost {
                required: 2 * SHARE,
                charged: 0,
                available: 2 * SHARE - 1,
            })
        );
        let exact_budget = observe(exact_host);
        assert_eq!(exact_budget.admit(&both, &ledger), Ok(()));
        assert_eq!(
            exact_budget.together(&[D0, D1]),
            Some(2 * SHARE),
            "together caps the shared host devices by what the host leaves after its reserves"
        );
    }

    /// An executor holding more host staging than the plan counted admitted nothing, and the live staging is
    /// admitted against the host's figure.
    ///
    /// Mutations: drop the staging comparison in `verify_prepared` (the first refusal is gone), or leave the live
    /// staging out of the admitted footprint (the second).
    #[test]
    fn verify_prepared_holds_the_live_staging_to_the_plan_and_the_host() {
        let mut planned = Footprint::new().with_host_staging(10);
        planned
            .insert(owner("kv", D0, BufferRole::State, 100))
            .unwrap();
        let budget = |host| {
            Budget::new()
                .with(D0, known(1000))
                .with_host(&[D0], Some(host))
        };
        let live = on(D0, &[(BufferRole::State, 100)]);
        let ledger = Ledger::default();
        assert_eq!(
            verify_prepared(&planned, &live, 11, &budget(1000), &ledger),
            Err(CapacityRefusal::StagingUnderestimated {
                planned: 10,
                actual: 11,
            })
        );
        assert_eq!(
            verify_prepared(&planned, &live, 10, &budget(105), &ledger),
            Err(CapacityRefusal::OverHost {
                required: 110,
                charged: 0,
                available: 105,
            })
        );
        assert_eq!(
            verify_prepared(&planned, &live, 10, &budget(110), &ledger),
            Ok(())
        );
    }

    /// Each device is verified against its own plan and budget, and a refusal names the device that
    /// overran: device 0 over its plan while device 1 is under is device 0's refusal, and a device whose
    /// budget fell short is its own. Mutation: sum the roles over devices before comparing (the first
    /// refusal then names no overrun, the second row admits).
    #[test]
    fn verify_prepared_checks_each_device_against_its_own_plan_and_budget() {
        let mut planned = Footprint::new();
        planned
            .insert(owner("kv0", D0, BufferRole::State, 100))
            .unwrap();
        planned
            .insert(owner("kv1", D1, BufferRole::State, 100))
            .unwrap();
        let roomy = Budget::new().with(D0, known(1000)).with(D1, known(1000));
        let ledger = Ledger::default();
        let live = |first: u64, second: u64| {
            vec![
                (D0, vec![(BufferRole::State, first)]),
                (D1, vec![(BufferRole::State, second)]),
            ]
        };
        assert_eq!(
            verify_prepared(&planned, &live(100, 100), 0, &roomy, &ledger),
            Ok(())
        );
        // Device 0 overran by 20 while device 1 sits 20 under: the sum equals the plan.
        assert_eq!(
            verify_prepared(&planned, &live(120, 80), 0, &roomy, &ledger),
            Err(CapacityRefusal::Underestimated {
                device: D0,
                role: BufferRole::State,
                planned: 100,
                actual: 120,
            })
        );
        // Device 1's budget fell below what it holds; device 0 has room for both.
        let fell = Budget::new().with(D0, known(1000)).with(D1, known(90));
        assert_eq!(
            verify_prepared(&planned, &live(100, 100), 0, &fell, &ledger),
            Err(CapacityRefusal::OverBudget {
                device: D1,
                required: 100,
                charged: 0,
                available: 90,
                largest: vec![owner("live State", D1, BufferRole::State, 100)],
            })
        );
    }

    /// SC-005: live bytes over a role's plan are refused (the plan under-counted), and live bytes are
    /// then admitted against the fresh budget.
    #[test]
    fn verify_prepared_refuses_an_underestimate_and_an_over_budget_live_total() {
        let mut planned = Footprint::new();
        planned
            .insert(owner("kv", D0, BufferRole::State, 100))
            .unwrap();
        let roomy = Budget::new().with(D0, known(1000));
        let ledger = Ledger::default();
        assert_eq!(
            verify_prepared(
                &planned,
                &on(D0, &[(BufferRole::State, 100)]),
                0,
                &roomy,
                &ledger
            ),
            Ok(())
        );
        assert_eq!(
            verify_prepared(
                &planned,
                &on(D0, &[(BufferRole::State, 101)]),
                0,
                &roomy,
                &ledger
            ),
            Err(CapacityRefusal::Underestimated {
                device: D0,
                role: BufferRole::State,
                planned: 100,
                actual: 101,
            })
        );
        // Staging is runtime-private: bounded by the reserve, not by the plan.
        assert_eq!(
            verify_prepared(
                &planned,
                &on(D0, &[(BufferRole::State, 100), (BufferRole::Staging, 50)]),
                0,
                &roomy,
                &ledger
            ),
            Ok(())
        );
        let tight = Budget::new().with(D0, known(120));
        assert_eq!(
            verify_prepared(
                &planned,
                &on(D0, &[(BufferRole::State, 100), (BufferRole::Staging, 50)]),
                0,
                &tight,
                &ledger
            ),
            Err(CapacityRefusal::OverBudget {
                device: D0,
                required: 150,
                charged: 0,
                available: 120,
                largest: vec![
                    owner("live State", D0, BufferRole::State, 100),
                    owner("live Staging", D0, BufferRole::Staging, 50),
                ],
            })
        );
    }

    /// POOT-746 SC-008: the footprint of a pooled plan is exact. Against the unpooled plan of the same
    /// shapes it saves `(E - P) * row bytes` of every stacked expert table and pays `4 * E` for each
    /// selection's map, computed here from the checkpoint's own tables; the plan's role bytes equal the
    /// live counters of the same preparation; and a budget of exactly the footprint admits it while one
    /// byte less refuses it before anything executes.
    ///
    /// Mutations: allocate a `[1]` map in `EntryLoader::pool_map` (the saving moves by `4 * (E - 1)` per
    /// selection); in `EntryLoader::pool_table` skip the identity lookup so a second entry allocates the pool
    /// again (the plan counts it twice). Each goes red here.
    #[test]
    fn a_pooled_plan_has_exact_pool_bytes_and_matches_the_prepared_counters() {
        use crate::driver::device_tests::{mixtral_handle, options};
        use crate::driver::{AdmittedKvLayout, EntrySuffix, ServingShapes, Warm};
        use poot_weights::{HandleFormat, MoeRole, WeightRole};
        use std::collections::BTreeSet;
        use std::num::NonZeroUsize;

        const POOL: usize = 3;
        let handle = mixtral_handle();
        let target = Target::Gpu {
            backend: poot_target::Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        let targets = TargetSet::single(D0, target);
        let rows = [NonZeroUsize::MIN];
        // Two heads are two entries over the same pooled tables.
        let heads = [EntrySuffix::GREEDY, EntrySuffix::Logits];
        let shapes = ServingShapes {
            layout: AdmittedKvLayout::Contiguous,
            rows: &rows,
            heads: &heads,
            warm: Warm::Prompts(&[2]),
            windows: &[],
            adapters: &[],
            chain: None,
        };
        let plan = |pool: Option<usize>| {
            let mut planner = Planner::new(
                Arc::clone(&handle),
                &targets,
                Placement::Single,
                poot_graph_plan::DeviceOptions::none_for(&targets),
            )
            .unwrap();
            if let Some(slots) = pool {
                planner = planner.with_expert_pool(NonZeroUsize::new(slots).unwrap());
            }
            planner.plan(options(8, 32), &shapes, &[]).unwrap()
        };
        let weight_bytes = |planned: &CandidatePlan| {
            planned
                .footprint
                .role_bytes(D0)
                .unwrap()
                .into_iter()
                .find(|(role, _)| *role == BufferRole::Weight)
                .map_or(0, |(_, bytes)| bytes)
        };
        let resident = plan(None);
        let pooled = plan(Some(POOL));

        // The checkpoint's own stacked expert tables.
        let (mut per_expert, mut experts, mut selections) = (0u64, 0usize, BTreeSet::new());
        for (id, _, table) in handle.model().weights().iter() {
            if let WeightRole::Moe(MoeRole::Stack(_)) = id.role {
                assert!(matches!(
                    table.format,
                    HandleFormat::Dense(poot_tensor::DType::BF16)
                ));
                experts = table.shape[0];
                per_expert += (table.shape.iter().product::<usize>() / experts * 2) as u64;
                selections.insert(id.layer);
            }
        }
        let saving =
            (experts - POOL) as u64 * per_expert - selections.len() as u64 * experts as u64 * 4;
        assert_eq!(
            weight_bytes(&resident) - weight_bytes(&pooled),
            saving,
            "pool rows and maps against the whole tables"
        );

        // The same preparation on a counting device leaves the planned bytes.
        let counters = MemoryCounters::new();
        let device = PlanningDevice {
            id: D0,
            target,
            topology: MemoryTopology::unmeasured(MemoryDomain::Local),
            loader: None,
            counters,
            records: Records::default(),
        };
        let driver = Driver::new(
            Arc::clone(&handle),
            Box::new(Engine::new(device)),
            options(8, 32),
        )
        .unwrap()
        .with_expert_pool(NonZeroUsize::new(POOL).unwrap())
        .unwrap();
        let driver = driver.prepare(&shapes).unwrap();
        assert!(driver.prepared_entries() >= 2, "two entries share the pool");
        let mut live: Vec<_> = driver
            .live_role_bytes()
            .into_iter()
            .filter(|&(role, _)| role != BufferRole::Staging)
            .collect();
        let mut planned = pooled.footprint.role_bytes(D0).unwrap();
        live.sort_by_key(|&(role, _)| format!("{role:?}"));
        planned.sort_by_key(|&(role, _)| format!("{role:?}"));
        assert_eq!(planned, live, "planned role bytes vs the prepared counters");

        // An exact budget admits it, one byte less refuses it, and the whole-table plan does not fit.
        let need = pooled.footprint.device_bytes(D0).unwrap();
        let ledger = Ledger::default();
        assert_eq!(
            Budget::new()
                .with(D0, known(need))
                .admit(&pooled.footprint, &ledger),
            Ok(())
        );
        assert_eq!(
            Budget::new()
                .with(D0, known(need - 1))
                .admit(&pooled.footprint, &ledger),
            Err(CapacityRefusal::OverBudget {
                device: D0,
                required: need,
                charged: 0,
                available: need - 1,
                largest: pooled.footprint.largest(D0, LARGEST_NAMED),
            })
        );
        assert!(
            Budget::new()
                .with(D0, known(need))
                .admit(&resident.footprint, &ledger)
                .is_err()
        );
    }

    /// POOT-1690 (R2): two handles opened on one physical PCI GPU (`ROCm` with a `1_120`-byte ceiling and
    /// `Vulkan` with a `720`-byte ceiling on `0000:c6:00.0`) share one observed pool budget (`max` of the
    /// handles' capped live pools less `reserve` per handle), cap `Budget::together`, refuse footprints that
    /// exceed the shared pool (`OverSharedDevice`) or touch a shared pool with an unknown figure
    /// (`UnknownSharedDevice`), and let `fit` step down past a candidate refused by
    /// `SharedDeviceCapacityExceeded` or `SharedDeviceMemory`.
    ///
    /// Mutations, each red: omit `shared_devices` from `Budget::observed` (`over` admits and `together` sums
    /// `1_090 + 710 = 1_800`); count only one `reserve` on `SharedDeviceBudget` (`exact + 1` admits); omit
    /// `SharedDeviceCapacityExceeded` or `SharedDeviceMemory` from `CandidatePlanError::capacity_refusal`
    /// (`fit` aborts with `FitError::Plan` instead of choosing the smaller candidate).
    #[test]
    fn two_handles_on_one_pci_gpu_share_one_observed_pool_budget_and_reserve_per_handle() {
        let igpu = PciAddress {
            domain: 0,
            bus: 0xc6,
            device: 0,
            function: 0,
        };
        let target_with_ceiling = |ceiling: u64| {
            let mut target = Target::Gpu {
                backend: poot_target::Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            };
            gpu_caps_mut(&mut target).memory_budget_bytes = Some(ceiling);
            target
        };
        let rocm = target_with_ceiling(1_120);
        let vulkan = target_with_ceiling(720);
        let reserve = 10;
        let observed = Budget::observed(
            &Observation {
                devices: vec![
                    DeviceObservation {
                        device: D0,
                        target: rocm,
                        pci_address: Queried::Known(igpu),
                        free_bytes: Some(1_000),
                        held_bytes: 120,
                    },
                    DeviceObservation {
                        device: D1,
                        target: vulkan,
                        pci_address: Queried::Known(igpu),
                        free_bytes: Some(720),
                        held_bytes: 0,
                    },
                ],
                host: Some(HostObservation {
                    devices: vec![D0, D1],
                    free_bytes: Some(HOST_RESERVE_BYTES + 2_000),
                    staging_bytes: 0,
                }),
            },
            reserve,
        );
        // Pool ceiling is `max(min(1000 + 120, 1120), min(720 + 120, 720)) = 1_120`, less `2 * 10 = 20` -> `1_100`.
        assert_eq!(observed.together(&[D0, D1]), Some(1_100));

        let footprint_of = |d0_bytes: u64, d1_bytes: u64| {
            let mut fp = Footprint::new();
            fp.insert(owner("rocm", D0, BufferRole::State, d0_bytes))
                .unwrap();
            fp.insert(owner("vulkan", D1, BufferRole::State, d1_bytes))
                .unwrap();
            fp
        };
        let ledger = Ledger::default();
        assert_eq!(observed.admit(&footprint_of(600, 500), &ledger), Ok(()));
        assert_eq!(
            observed.admit(&footprint_of(601, 500), &ledger),
            Err(CapacityRefusal::OverSharedDevice {
                pci: igpu,
                required: 1_101,
                charged: 0,
                available: 1_100,
            })
        );

        let unknown_shared = Budget::new()
            .with(D0, known(1_000))
            .with(D1, known(1_000))
            .with_shared_device(igpu, &[D0, D1], None);
        assert_eq!(
            unknown_shared.admit(&footprint_of(10, 0), &ledger),
            Err(CapacityRefusal::UnknownSharedDevice {
                pci: igpu,
                required: 10,
            })
        );

        let fit_result = fit(
            &[64u32, 32, 16],
            |&chunk| match chunk {
                64 => Err(CandidatePlanError::Driver(DriverError::Unsupported(
                    Unsupported::Residency(Box::new(ResidencyPlanError::Capacity(
                        AccountingError::SharedDeviceCapacityExceeded {
                            pci: igpu,
                            required: 1_200,
                            usable: 1_120,
                        },
                    ))),
                ))),
                32 => Err(CandidatePlanError::Driver(DriverError::Device(
                    ExecError::Coordinator(Box::new(CoordinatorError::SharedDeviceMemory {
                        pci: igpu,
                        need: 1_150,
                        free: 1_100,
                        charged: 50,
                    })),
                ))),
                _ => Ok(CandidatePlan {
                    footprint: footprint_of(400, 400),
                    residue: BTreeMap::new(),
                    weight_bytes_read: 0,
                    kernels_resolved: 0,
                    planned_with: Vec::new(),
                    compiles: 1,
                }),
            },
            || observed.clone(),
        )
        .expect("smaller candidate fits after shared-GPU refusals");
        assert_eq!(fit_result.chosen, 16);
        assert_eq!(fit_result.rejected.len(), 2);
    }
}
