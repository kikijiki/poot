//! What a coordinator admits before any device work of a load: that a residency plan's homes can be
//! made on its devices, that an entry's stages run over those homes, and that everything its devices
//! and staging will then hold fits.
//!
//! Memory is admitted per domain over **everything the executor holds and is about to hold** (ADR-0118
//! decision 5), not one program at a time: every entry's own allocations, each weight upload and carried
//! state once, each home once whoever imports it, and the host staging buffers in the host's memory,
//! also between devices that each have memory of their own. What is held is read from the devices' own
//! live counters; what is new is sized from the programs before anything is allocated. Three facts must
//! agree: each domain's total fits its capacity and what each device addresses fits its budget
//! ([`admit_capacity`]); what is new in the host's memory (including the native-object bound of each
//! `Host` device's recordings and new host staging) fits what the host can still give now beyond its
//! [`HOST_RESERVE_BYTES`] floor; and what
//! is new on a device fits what its runtime says is free now. The middle one is what a per-device check
//! cannot see: two devices of the host's memory can each pass their own floor while their sum starves the
//! host.
//!
//! A device that only records ([`MemoryBound::RecordsOnly`]) owns no memory, so none of what it is asked
//! to allocate enters any of the three. The coordinator's own staging buffers are real whatever its
//! devices are, and are always admitted: against the size of the host's memory, which a recording device
//! states in its topology as every other does, and against what the host can still give.

use std::collections::{BTreeMap, BTreeSet};

use poot_graph_plan::multi_device::topology::DeviceId;
use poot_graph_plan::multi_device::{
    AdmittedDevice, Allocation, ByteCategories, DomainKey, ResidencyPlan, admit_capacity,
};
use poot_graph_plan::staged::StagedProgram;
use poot_runtime_common::BufferRole;
use poot_runtime_common::host_memory::HOST_RESERVE_BYTES;
use poot_target::{MemoryDomain, PciAddress, ShareMechanism};

use super::{Coordinator, CoordinatorError, Executable};
use crate::MemoryBound;
use crate::error::{ExecError, HomeError};

/// What one load would newly take, per rank.
pub(super) struct Demand {
    /// What each rank would newly allocate.
    pub(super) allocated: Vec<ByteCategories>,
    /// The bytes of the shared homes each rank would newly address through an import, which it does not
    /// allocate: they count against its budget and not again in its memory.
    pub(super) imported: Vec<u64>,
    /// The bytes of shared homes newly imported by handles at each [`PciAddress`] from an exporter outside
    /// that [`PciAddress`], counted once per home per [`PciAddress`].
    pub(super) imported_on_pci: BTreeMap<PciAddress, u64>,
    /// A bound on the device memory of the native objects each rank's recordings would create.
    pub(super) objects: Vec<u64>,
    /// New host staging, in the host's memory.
    pub(super) staging: u64,
}

impl Demand {
    /// Nothing, over `ranks` devices.
    pub(super) fn none(ranks: usize) -> Self {
        Self {
            allocated: vec![ByteCategories::default(); ranks],
            imported: vec![0; ranks],
            imported_on_pci: BTreeMap::new(),
            objects: vec![0; ranks],
            staging: 0,
        }
    }
}

/// The live bytes of a device by its own counters, in the categories admission sums.
fn held_of(memory: &[(BufferRole, poot_runtime_common::MemoryCounterSnapshot)]) -> ByteCategories {
    let mut held = ByteCategories::default();
    for &(role, snapshot) in memory {
        let category = match role {
            BufferRole::Weight => &mut held.dense_constants,
            BufferRole::State => &mut held.state,
            BufferRole::Activation | BufferRole::Input => &mut held.activations,
            BufferRole::Output => &mut held.outputs,
            BufferRole::Meta => &mut held.workspace,
            BufferRole::Staging => &mut held.communication,
        };
        *category = category.saturating_add(snapshot.live_bytes);
    }
    held
}

fn total(categories: &ByteCategories) -> u64 {
    categories.checked_total().unwrap_or(u64::MAX)
}

impl Coordinator {
    /// The bytes of the host staging buffers the loaded entries' host-staged transfers hold.
    pub(super) fn held_staging_bytes(&self) -> u64 {
        self.executables
            .iter()
            .flat_map(|(_, executable)| executable.entries.iter())
            .flat_map(|(_, entry)| &entry.hops)
            .map(|hop| hop.staging_bytes())
            .fold(0, u64::saturating_add)
    }

    /// What the host could still give now: one host, asked through each device, the least answer; `None` where
    /// a device cannot say.
    pub(super) fn host_free_bytes(&self) -> Option<u64> {
        self.parts
            .iter()
            .map(|part| part.host_free_memory_bytes())
            .try_fold(u64::MAX, |least, free| Some(least.min(free?)))
    }

    /// Admit `demand` beside everything the coordinator already holds (the module doc).
    pub(super) fn admit_memory(&self, demand: &Demand) -> Result<(), ExecError> {
        let targets = self.targets();
        let domain_of = |rank: usize| {
            targets
                .domain_key(self.devices[rank])
                .expect("the coordinator's own devices are in its target set")
        };
        let bounds: Vec<MemoryBound> = self.parts.iter().map(|part| part.memory_bound()).collect();
        let records_only = |rank: usize| bounds[rank] == MemoryBound::RecordsOnly;
        let mut admitted = BTreeMap::new();
        let mut domains: BTreeMap<DomainKey, ByteCategories> = BTreeMap::new();
        let mut addressed: BTreeMap<DeviceId, ByteCategories> = BTreeMap::new();
        let mut on_pci: BTreeMap<PciAddress, ByteCategories> = BTreeMap::new();
        for (rank, part) in self.parts.iter().enumerate() {
            let device = self.devices[rank];
            let topology = part.memory_topology();
            let states = |budget_bytes| AdmittedDevice {
                domain: domain_of(rank),
                host_memory_bytes: topology.host_memory_bytes,
                pci_address: topology.pci_address,
                budget_bytes,
            };
            let MemoryBound::Budget(budget) = bounds[rank] else {
                // It owns no memory and states the host's size, which the staging is admitted against.
                admitted.insert(device, states(None));
                continue;
            };
            let mut owned = held_of(&part.memory());
            owned.absorb(&demand.allocated[rank]);
            let imported: u64 = self
                .executables
                .iter()
                .map(|(_, executable)| executable.imported[rank])
                .fold(demand.imported[rank], u64::saturating_add);
            let mut reached = owned;
            reached.state = reached.state.saturating_add(imported);
            match budget {
                Some(budget_bytes) => {
                    admitted.insert(device, states(Some(budget_bytes)));
                }
                None if total(&reached) > 0 => {
                    return Err(CoordinatorError::UnknownBudget { device }.into());
                }
                None => {}
            }
            if total(&owned) > 0 {
                domains.entry(domain_of(rank)).or_default().absorb(&owned);
                if let Some(pci) = topology.pci_address.known() {
                    on_pci.entry(pci).or_default().absorb(&owned);
                }
            }
            if total(&reached) > 0 {
                addressed.insert(device, reached);
            }
        }
        // Shared homes imported onto `pci` from an exporter outside `pci` (such as an NPU dma-buf imported by
        // wgpu) map into `pci`'s pool once per home; homes exported by a handle already at `pci` are already in
        // that handle's `owned` above.
        for (_, executable) in self.executables.iter() {
            let Some(plan) = &executable.residency else {
                continue;
            };
            for home in plan.states().iter().flat_map(|state| &state.homes) {
                let Allocation::Shared {
                    exporter,
                    ref importers,
                    ..
                } = home.allocation
                else {
                    continue;
                };
                let exporter_pci = self
                    .rank_of(exporter)
                    .and_then(|rank| self.parts[rank].memory_topology().pci_address.known());
                let mut seen_pci = BTreeSet::new();
                for &importer in importers {
                    if let Some(rank) = self.rank_of(importer)
                        && !records_only(rank)
                        && let Some(pci) = self.parts[rank].memory_topology().pci_address.known()
                        && Some(pci) != exporter_pci
                        && seen_pci.insert(pci)
                    {
                        let state = &mut on_pci.entry(pci).or_default().state;
                        *state = state.saturating_add(home.stored.bytes());
                    }
                }
            }
        }
        for (&pci, &bytes) in &demand.imported_on_pci {
            let has_allocating_handle = (0..self.parts.len()).any(|rank| {
                !records_only(rank)
                    && self.parts[rank].memory_topology().pci_address.known() == Some(pci)
            });
            if bytes > 0 && has_allocating_handle {
                let state = &mut on_pci.entry(pci).or_default().state;
                *state = state.saturating_add(bytes);
            }
        }
        let staging = self.held_staging_bytes().saturating_add(demand.staging);
        if staging > 0 {
            let host = domains.entry(DomainKey::Host).or_default();
            host.communication = host.communication.saturating_add(staging);
        }
        admit_capacity(&admitted, &domains, &addressed, &on_pci)
            .map_err(CoordinatorError::Capacity)?;

        let new_in_host = (0..self.parts.len())
            .filter(|&rank| !records_only(rank) && domain_of(rank) == DomainKey::Host)
            .map(|rank| total(&demand.allocated[rank]).saturating_add(demand.objects[rank]))
            .fold(demand.staging, u64::saturating_add);
        if new_in_host > 0 {
            let free = self
                .host_free_bytes()
                .ok_or(CoordinatorError::UnknownHostMemory { need: new_in_host })?
                .saturating_sub(HOST_RESERVE_BYTES);
            if new_in_host > free {
                return Err(CoordinatorError::HostMemory {
                    need: new_in_host,
                    free,
                }
                .into());
            }
        }
        let mut ranks_by_pci: BTreeMap<PciAddress, Vec<usize>> = BTreeMap::new();
        for (rank, part) in self.parts.iter().enumerate() {
            if !records_only(rank)
                && let Some(pci) = part.memory_topology().pci_address.known()
            {
                ranks_by_pci.entry(pci).or_default().push(rank);
            }
            let need = total(&demand.allocated[rank]).saturating_add(demand.objects[rank]);
            if need == 0 || records_only(rank) {
                continue;
            }
            let device = self.devices[rank];
            let free = part
                .free_memory_bytes()
                .ok_or(CoordinatorError::UnknownFreeMemory { device })?;
            if need > free {
                return Err(CoordinatorError::DeviceMemory { device, need, free }.into());
            }
        }
        for (pci, ranks) in ranks_by_pci {
            if ranks.len() < 2 {
                continue;
            }
            let need = ranks
                .iter()
                .map(|&rank| total(&demand.allocated[rank]).saturating_add(demand.objects[rank]))
                .fold(0u64, u64::saturating_add);
            if need == 0 {
                continue;
            }
            let mut free = 0u64;
            let mut usable = 0u64;
            for rank in ranks {
                let device = self.devices[rank];
                let rank_free = self.parts[rank]
                    .free_memory_bytes()
                    .ok_or(CoordinatorError::UnknownFreeMemory { device })?;
                free = free.max(rank_free);
                // The pool's usable budget is the greatest its handles may allocate, as the static ceiling
                // in `admit_capacity` reads it; `admit_capacity` already refused a pool whose budget is
                // unknown, so a handle without one leaves `usable` at what the others state.
                if let MemoryBound::Budget(Some(budget)) = bounds[rank] {
                    usable = usable.max(budget);
                }
            }
            if need > free {
                let charged = usable.saturating_sub(free);
                return Err(CoordinatorError::SharedDeviceMemory {
                    pci,
                    need,
                    free,
                    charged,
                }
                .into());
            }
        }
        Ok(())
    }

    /// Whether every home of `plan` can be made on the coordinator's devices: each device is one of
    /// them, and a shared home's devices all allocate from the host's memory, its allocator declaring
    /// the mechanism for export and each other device for import. And what its homes newly take.
    pub(super) fn check_residency(&self, plan: &ResidencyPlan) -> Result<Demand, ExecError> {
        let mut demand = Demand::none(self.parts.len());
        for state in plan.states() {
            for home in &state.homes {
                let rank = |device| {
                    self.rank_of(device)
                        .ok_or_else(|| HomeError::ForeignDevice {
                            state: state.name.clone(),
                            device,
                        })
                };
                let bytes = home.stored.bytes();
                let allocator = rank(home.allocation.allocator())?;
                let held = &mut demand.allocated[allocator].state;
                *held = held.saturating_add(bytes);
                let Allocation::Shared {
                    mechanism,
                    ref importers,
                    exporter,
                } = home.allocation
                else {
                    continue;
                };
                let declares = |device, export: bool| -> Result<usize, HomeError> {
                    let found = rank(device)?;
                    let memory = self.parts[found].memory_topology();
                    let mechanisms: &[ShareMechanism] = if export {
                        memory.share.export
                    } else {
                        memory.share.import
                    };
                    if memory.domain != MemoryDomain::Host || !mechanisms.contains(&mechanism) {
                        return Err(HomeError::Mechanism {
                            state: state.name.clone(),
                            device,
                            mechanism,
                        });
                    }
                    Ok(found)
                };
                let exporter_rank = declares(exporter, true)?;
                let exporter_pci = self.parts[exporter_rank]
                    .memory_topology()
                    .pci_address
                    .known();
                let mut seen_pci = BTreeSet::new();
                for &importer in importers {
                    let found = declares(importer, false)?;
                    demand.imported[found] = demand.imported[found].saturating_add(bytes);
                    if let Some(pci) = self.parts[found].memory_topology().pci_address.known()
                        && Some(pci) != exporter_pci
                        && seen_pci.insert(pci)
                    {
                        let on_pci = demand.imported_on_pci.entry(pci).or_default();
                        *on_pci = on_pci.saturating_add(bytes);
                    }
                }
            }
        }
        Ok(demand)
    }

    /// Whether the stages of `program`, stage `i` on rank `ranks[i]`, run over `executable`'s states:
    /// over a residency plan, each state a stage declares is the home its device reaches, and no two
    /// devices bind one shared home in a step where one writes it; with no plan, no state gains a second
    /// home.
    pub(super) fn check_states(
        &self,
        executable: &Executable,
        program: &StagedProgram,
        ranks: &[usize],
    ) -> Result<(), ExecError> {
        let Some(plan) = &executable.residency else {
            // The holders a state already has, which the first entry that declared it fixed.
            for ((_, device, stage), &rank) in program.stages().zip(ranks) {
                for pair in stage.graph().state_pairs() {
                    let name = stage.graph().meta(pair.input).name().unwrap_or_default();
                    if let Some(holders) = executable.holders.get(name.as_ref())
                        && !holders.contains(&rank)
                    {
                        let held = holders
                            .first()
                            .expect("a held state is held by some device");
                        return Err(HomeError::SecondHome {
                            state: name.into_owned(),
                            held: self.devices[*held],
                            device,
                        }
                        .into());
                    }
                }
            }
            return Ok(());
        };
        plan.check_program(program).map_err(HomeError::from)?;
        // The stages that bind each shared home: the first device to, and whether any of them writes.
        let mut shared: BTreeMap<_, (DeviceId, BTreeSet<DeviceId>, bool)> = BTreeMap::new();
        for (_, device, stage) in program.stages() {
            for pair in stage.graph().state_pairs() {
                let name = stage.graph().meta(pair.input).name().unwrap_or_default();
                let home = plan
                    .home_on(&name, device)
                    .expect("the program was checked against the plan");
                if !matches!(home.allocation, Allocation::Shared { .. }) {
                    continue;
                }
                let (first, devices, written) =
                    shared
                        .entry(home.id)
                        .or_insert((device, BTreeSet::new(), false));
                devices.insert(device);
                *written |= pair.output != pair.input;
                if *written && devices.len() > 1 {
                    let second = devices
                        .iter()
                        .copied()
                        .find(|&other| other != *first)
                        .expect("two devices bind the home");
                    return Err(HomeError::SharedInStep {
                        state: name.into_owned(),
                        first: *first,
                        second,
                    }
                    .into());
                }
            }
        }
        Ok(())
    }
}
