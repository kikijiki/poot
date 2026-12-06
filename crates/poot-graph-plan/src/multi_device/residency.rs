//! Where an executable's carried state lives, planned once (ADR-0118 decisions 3 to 5).
//!
//! The devices a placement uses each hold the whole of every state. [`plan_residency`] gives each state its
//! homes over those devices: one allocation per home, in one stored form that every device of the home can
//! compile against. Devices that can address one allocation and agree on a form share a home; the others get
//! homes of their own, with the staged copies between them. A stage compile then conforms to its device's home
//! ([`crate::staged::Partition::residency`]), so a disagreement is a typed refusal of the compile, not a bind
//! failure.
//!
//! Which forms a device can use is read from the same compile that stores them: the graph is taken through
//! `compile`'s own passes up to the stored KV extent, on that device's target, because whether a cache can
//! store one position more depends on the equations the passes leave reading it (POOT-1229).

use std::collections::{BTreeMap, BTreeSet};

use poot_graph_ir::{Graph, IndexRange, StateRole, TensorType, ValueId};
use poot_target::{BufferStorage, MemoryTopology, PciAddress, ShareMechanism};

use crate::compile::state_forms;
use crate::multi_device::accounting::{
    AccountingError, AdmittedDevice, ByteCategories, admit_capacity, value_bytes,
};
use crate::multi_device::exchange::{
    SharedCost, StateExchange, shared_cost, sharing, state_exchange,
};
use crate::multi_device::topology::{DeviceId, DomainKey};
use crate::staged::{StagedCompileError, StagedProgram, TargetSet, Uncut, uncut_graph};
use crate::{CompileError, CompileOptions};

/// The form one allocation of a state is stored in: the shape the device holds (a contiguous KV cache may
/// store positions past its declared capacity) and the buffer storage of its elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredState {
    /// The stored dtype and shape.
    pub aval: TensorType,
    /// The device buffer's storage.
    pub storage: BufferStorage,
}

impl StoredState {
    /// The bytes of the whole allocation.
    pub fn bytes(&self) -> u64 {
        value_bytes(&self.aval, self.storage)
    }

    /// The bytes of one row of the leading axis: a step row's cache or carried matrix, or one slot of a
    /// paged pool. The whole allocation for a scalar.
    pub fn row_bytes(&self) -> u64 {
        let mut row = self.aval.clone();
        if let Some(rows) = row.shape.first_mut() {
            *rows = 1;
        }
        value_bytes(&row, self.storage)
    }
}

/// One home of one state: its position among all the homes of a [`ResidencyPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HomeId(pub u32);

/// Who allocates a home and who reaches it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Allocation {
    /// One device's own allocation.
    Own(DeviceId),
    /// One allocation several devices address.
    Shared {
        /// The device that allocates and exports.
        exporter: DeviceId,
        /// The devices that import it.
        importers: Vec<DeviceId>,
        /// The mechanism it is handed over through.
        mechanism: ShareMechanism,
    },
}

impl Allocation {
    /// The device that allocates.
    pub fn allocator(&self) -> DeviceId {
        match self {
            Allocation::Own(device) => *device,
            Allocation::Shared { exporter, .. } => *exporter,
        }
    }

    /// Every device that addresses the allocation, the allocator first.
    pub fn devices(&self) -> impl Iterator<Item = DeviceId> + '_ {
        let importers: &[DeviceId] = match self {
            Allocation::Own(_) => &[],
            Allocation::Shared { importers, .. } => importers,
        };
        std::iter::once(self.allocator()).chain(importers.iter().copied())
    }
}

/// One allocation of one state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Home {
    /// The home's identity in its plan.
    pub id: HomeId,
    /// The form the allocation is stored in.
    pub stored: StoredState,
    /// Who allocates it and who reaches it.
    pub allocation: Allocation,
}

/// One carried state and its homes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateHomes {
    /// The state's name, by which the executable's entries share it.
    pub name: String,
    /// The dtype and shape the graph declares.
    pub declared: TensorType,
    /// The role the graph traced it with.
    pub role: StateRole,
    /// The range every word of the state lies in, where the graph declares one (a paged layout's block
    /// table): what the executor checks each host write against, from the moment the homes are allocated.
    pub range: Option<IndexRange>,
    /// Its homes. Every device of the placement reaches exactly one.
    pub homes: Vec<Home>,
}

/// A state as one side states it: a home of a [`ResidencyPlan`], or one stage's declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateForm {
    /// The stored dtype and shape, and the buffer storage.
    pub stored: StoredState,
    /// The state's role.
    pub role: StateRole,
    /// The range its words lie in, where one is declared.
    pub range: Option<IndexRange>,
}

/// Why a program does not run over the homes of a [`ResidencyPlan`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HomeMismatch {
    /// A stage declares a state the plan gives its device no home of.
    #[error("state {state} has no home on device {device:?}")]
    NoHome {
        /// The state's name.
        state: String,
        /// The stage's device.
        device: DeviceId,
    },
    /// A stage declares a state in another form than the home its device reaches.
    #[error(
        "device {device:?} declares state {state} as {declared:?}, and its home holds {home:?}"
    )]
    Differs {
        /// The state's name.
        state: String,
        /// The stage's device.
        device: DeviceId,
        /// The home's form.
        home: Box<StateForm>,
        /// The stage's.
        declared: Box<StateForm>,
    },
}

/// Why two homes of one state are two allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExchangeReason {
    /// The devices' memory topologies admit no shared allocation.
    Topology,
    /// The devices could address one allocation, but no stored form of the state is legal on both.
    StorageDisagrees {
        /// The state's name.
        state: String,
    },
}

/// The staged copy that brings the rows one home holds to another home of the same state.
/// [`crate::handoff::compile_handoff`] builds the program that runs it; the program's
/// [`crate::staged::Transfer`]s state the route and cost between the two devices it runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handoff {
    /// The home the rows are read from.
    pub from: HomeId,
    /// The home they are written to.
    pub to: HomeId,
    /// The bytes one row takes in the storage of `from`, which is what the copy moves per row.
    pub row_bytes: u64,
    /// Why the two homes are not one.
    pub reason: ExchangeReason,
}

/// Two devices that reach one allocation of some state, in one direction: what the reader pays to read what the
/// writer wrote there. No byte moves between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedExchange {
    /// The device that writes.
    pub writer: DeviceId,
    /// The device that reads.
    pub reader: DeviceId,
    /// What the exchange costs.
    pub cost: SharedCost,
}

/// The homes of every carried state of one executable over the devices of its placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyPlan {
    states: Vec<StateHomes>,
    handoffs: Vec<Handoff>,
    exchanges: Vec<SharedExchange>,
    footprints: Vec<(DomainKey, ByteCategories)>,
}

impl ResidencyPlan {
    /// Every state with its homes, in the graph's state order.
    pub fn states(&self) -> &[StateHomes] {
        &self.states
    }

    /// Every staged copy between two homes of a state, both directions. A state with one home has none, and
    /// neither has a state only the host writes ([`poot_graph_ir::StatePolicy::host_written`]).
    pub fn handoffs(&self) -> &[Handoff] {
        &self.handoffs
    }

    /// Every ordered pair of devices that reach one shared home, once, with what the exchange through it
    /// costs.
    pub fn exchanges(&self) -> &[SharedExchange] {
        &self.exchanges
    }

    /// What each memory domain holds for the states, each allocation counted once.
    pub fn footprints(&self) -> &[(DomainKey, ByteCategories)] {
        &self.footprints
    }

    /// The home of state `name` that `device` reaches.
    pub fn home_on(&self, name: &str, device: DeviceId) -> Option<&Home> {
        self.states
            .iter()
            .find(|state| state.name == name)?
            .homes
            .iter()
            .find(|home| home.allocation.devices().any(|id| id == device))
    }

    /// Whether every state every stage of `program` declares is, in dtype, shape, storage, role and range,
    /// the home its stage's device reaches: what an executor holding these homes checks before it loads
    /// anything of an entry.
    ///
    /// # Errors
    ///
    /// [`HomeMismatch`] naming the first stage state that is not.
    pub fn check_program(&self, program: &StagedProgram) -> Result<(), HomeMismatch> {
        for (_, device, stage) in program.stages() {
            let graph = stage.graph();
            for pair in graph.state_pairs() {
                let meta = graph.meta(pair.input);
                let name = meta.name().unwrap_or_default().into_owned();
                let found = self
                    .states
                    .iter()
                    .find(|state| state.name == name)
                    .and_then(|state| Some((state, self.home_on(&name, device)?)));
                let Some((state, home)) = found else {
                    return Err(HomeMismatch::NoHome {
                        state: name,
                        device,
                    });
                };
                let home = StateForm {
                    stored: home.stored.clone(),
                    role: state.role,
                    range: state.range,
                };
                let declared = StateForm {
                    stored: StoredState {
                        aval: meta.aval.clone(),
                        storage: stage.storage().storage(pair.input).buffer_storage(),
                    },
                    role: pair.role,
                    range: meta.range(),
                };
                if home != declared {
                    return Err(HomeMismatch::Differs {
                        state: name,
                        device,
                        home: Box::new(home),
                        declared: Box::new(declared),
                    });
                }
            }
        }
        Ok(())
    }

    /// The forms a compile for `device` stores the states of `graph` in.
    ///
    /// # Errors
    ///
    /// [`StagedCompileError::NoStateHome`] naming the first state of `graph` with no home on `device`.
    pub(crate) fn stage_homes(
        &self,
        graph: &Graph,
        device: DeviceId,
    ) -> Result<StageHomes, StagedCompileError> {
        let states = graph
            .state_pairs()
            .map(|pair| {
                let name = graph.meta(pair.input).name().unwrap_or_default();
                match self.home_on(&name, device) {
                    Some(home) => Ok((name.into_owned(), home.stored.aval.clone())),
                    None => Err(StagedCompileError::NoStateHome {
                        state: name.into_owned(),
                        device,
                    }),
                }
            })
            .collect::<Result<_, _>>()?;
        Ok(StageHomes { device, states })
    }
}

/// What one stage compile conforms to: the stored dtype and shape of each of its states on its device.
#[derive(Debug)]
pub(crate) struct StageHomes {
    /// The device the stage runs on.
    pub(crate) device: DeviceId,
    /// What each state's home stores, by name.
    pub(crate) states: BTreeMap<String, TensorType>,
}

/// Why no residency was planned.
#[derive(Debug, thiserror::Error)]
pub enum ResidencyPlanError {
    /// The placement uses no device.
    #[error("a residency plan needs at least one device")]
    NoDevices,
    /// A device of the placement is not in the target set.
    #[error("the placement uses device {0:?}, which the target set does not contain")]
    UnknownDevice(DeviceId),
    /// The graph could not be prepared as every compile prepares it.
    #[error(transparent)]
    Graph(Box<StagedCompileError>),
    /// The passes of one device's compile refused the graph.
    #[error("device {device:?} does not compile the graph: {source}")]
    Compile {
        /// The device.
        device: DeviceId,
        /// What its compile refused.
        #[source]
        source: Box<CompileError>,
    },
    /// A carried state has no name, so no two entries can share it.
    #[error("carried state {0} has no name")]
    UnnamedState(ValueId),
    /// No stored form of a state is legal on one device.
    #[error("device {device:?} can store state {state} in no form")]
    NoLegalForm {
        /// The state's name.
        state: String,
        /// The device.
        device: DeviceId,
    },
    /// A device has no measured memory budget.
    #[error("device {0:?} has no measured memory budget, so its homes cannot be admitted")]
    UnknownBudget(DeviceId),
    /// The homes do not fit a memory domain or a device.
    #[error(transparent)]
    Capacity(#[from] AccountingError),
}

/// Plan the homes of every carried state of `graph`, the traced step graph, over the devices of
/// `devices_used`, each of which holds the whole state. `options` are the ones the entries compile under.
///
/// A device that is alone reaches one home per state, in its own choice of form. Devices share a home when
/// their topologies let one export an allocation the others import and some form is legal on all of them; the
/// home takes the one the first of them prefers. Each state is homed on its own. The two caches one attention
/// reads are declared with one dtype and every device offers both the same extents, so their homes are alike;
/// a stage compile checks it again. When the placement uses more than one device, each memory domain's homes are admitted against its
/// capacity.
///
/// # Errors
///
/// [`ResidencyPlanError`].
pub fn plan_residency(
    graph: &Graph,
    targets: &TargetSet,
    devices_used: &[DeviceId],
    options: &CompileOptions,
) -> Result<ResidencyPlan, ResidencyPlanError> {
    let mut devices = Vec::with_capacity(devices_used.len());
    for &id in devices_used {
        if !devices.iter().any(|&(seen, _)| seen == id) {
            let &(_, target) = targets
                .devices()
                .iter()
                .find(|(known, _)| *known == id)
                .ok_or(ResidencyPlanError::UnknownDevice(id))?;
            devices.push((id, target));
        }
    }
    if devices.is_empty() {
        return Err(ResidencyPlanError::NoDevices);
    }
    let Uncut {
        graph: uncut,
        stage_options,
        ..
    } = uncut_graph(graph, options).map_err(|error| ResidencyPlanError::Graph(Box::new(error)))?;
    let names = uncut
        .state_pairs()
        .map(|pair| {
            uncut
                .meta(pair.input)
                .name()
                .map(|name| name.into_owned())
                .ok_or(ResidencyPlanError::UnnamedState(pair.input))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let forms = devices
        .iter()
        .map(|&(device, target)| {
            state_forms(&uncut, &target, &stage_options.for_device(device)).map_err(|source| {
                ResidencyPlanError::Compile {
                    device,
                    source: Box::new(source),
                }
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut states: Vec<StateHomes> = Vec::with_capacity(names.len());
    let mut handoffs = Vec::new();
    let mut next_home = 0u32;
    for (state, (pair, name)) in uncut.state_pairs().zip(names).enumerate() {
        let legal = devices
            .iter()
            .zip(&forms)
            .map(|(&(device, _), forms)| {
                if forms[state].is_empty() {
                    Err(ResidencyPlanError::NoLegalForm {
                        state: name.clone(),
                        device,
                    })
                } else {
                    Ok(forms[state].clone())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let drafts = draft_homes(targets, &devices, legal);
        let first_home = next_home;
        let home_of = |draft: usize| HomeId(first_home + draft as u32);
        // The host writes every copy of a host-written state itself, so no copy runs between its homes.
        let staged: &[DraftHome] = if pair.role.policy().host_written {
            &[]
        } else {
            &drafts
        };
        for (from, source) in staged.iter().enumerate() {
            for (to, destination) in staged.iter().enumerate() {
                if from == to {
                    continue;
                }
                let (writer, reader) = (source.devices[0], destination.devices[0]);
                let addressable = matches!(
                    state_exchange(targets, writer, reader),
                    Some(StateExchange::Shared { .. })
                );
                let disagree = !source
                    .forms
                    .iter()
                    .any(|form| destination.forms.contains(form));
                handoffs.push(Handoff {
                    from: home_of(from),
                    to: home_of(to),
                    row_bytes: source.forms[0].row_bytes(),
                    reason: if addressable && disagree {
                        ExchangeReason::StorageDisagrees {
                            state: name.clone(),
                        }
                    } else {
                        ExchangeReason::Topology
                    },
                });
            }
        }
        let homes = drafts
            .iter()
            .map(|draft| {
                let id = HomeId(next_home);
                next_home += 1;
                Home {
                    id,
                    stored: draft.forms[0].clone(),
                    allocation: draft.allocation(),
                }
            })
            .collect();
        states.push(StateHomes {
            name,
            declared: uncut.aval(pair.input).clone(),
            role: pair.role,
            range: uncut.meta(pair.input).range(),
            homes,
        });
    }
    let footprints = admit_homes(targets, &devices, &states)?;
    let exchanges = shared_exchanges(targets, &states);
    Ok(ResidencyPlan {
        states,
        handoffs,
        exchanges,
        footprints,
    })
}

/// The exchange through every shared home of `states`, in each direction, each pair of devices once.
fn shared_exchanges(targets: &TargetSet, states: &[StateHomes]) -> Vec<SharedExchange> {
    let mut found: Vec<SharedExchange> = Vec::new();
    for home in states.iter().flat_map(|state| &state.homes) {
        for writer in home.allocation.devices() {
            for reader in home.allocation.devices() {
                let seen = found
                    .iter()
                    .any(|known| known.writer == writer && known.reader == reader);
                if writer != reader && !seen {
                    found.push(SharedExchange {
                        writer,
                        reader,
                        cost: shared_cost(targets, writer, reader),
                    });
                }
            }
        }
    }
    found
}

/// A home being formed for one state.
struct DraftHome {
    /// The devices that reach it, in the placement's order.
    devices: Vec<DeviceId>,
    /// The exporter and its mechanism over those devices, once there are two.
    share: Option<(DeviceId, ShareMechanism)>,
    /// The forms every device of the home can use, the first device's preference first.
    forms: Vec<StoredState>,
}

impl DraftHome {
    fn allocation(&self) -> Allocation {
        match self.share {
            None => Allocation::Own(self.devices[0]),
            Some((exporter, mechanism)) => Allocation::Shared {
                exporter,
                importers: self
                    .devices
                    .iter()
                    .copied()
                    .filter(|&device| device != exporter)
                    .collect(),
                mechanism,
            },
        }
    }
}

/// Give each device the first home it can join (a form legal on every device of it, and one allocation they
/// can all address with it), else a home of its own. `legal` holds each device's forms of the state. Who
/// exports a home, and through what, is chosen over all its devices, so it changes when a device that joins
/// needs another choice.
fn draft_homes(
    targets: &TargetSet,
    devices: &[(DeviceId, crate::Target)],
    legal: Vec<Vec<StoredState>>,
) -> Vec<DraftHome> {
    let mut homes: Vec<DraftHome> = Vec::new();
    for (&(device, _), forms) in devices.iter().zip(legal) {
        let joined = homes.iter_mut().find_map(|home| {
            let common: Vec<StoredState> = home
                .forms
                .iter()
                .filter(|form| forms.contains(form))
                .cloned()
                .collect();
            if common.is_empty() {
                return None;
            }
            let members = home
                .devices
                .iter()
                .chain([&device])
                .map(|&id| -> Option<(DeviceId, MemoryTopology)> {
                    Some((id, targets.topology(id)?))
                })
                .collect::<Option<Vec<_>>>()?;
            let share = sharing(&members)?;
            Some((home, share, common))
        });
        match joined {
            Some((home, share, common)) => {
                home.devices.push(device);
                home.share = Some(share);
                home.forms = common;
            }
            None => homes.push(DraftHome {
                devices: vec![device],
                share: None,
                forms,
            }),
        }
    }
    homes
}

/// What each memory domain holds for `states`, each home counted once; with more than one device, admitted
/// against each domain's capacity and each device's budget ([`admit_capacity`]).
fn admit_homes(
    targets: &TargetSet,
    devices: &[(DeviceId, crate::Target)],
    states: &[StateHomes],
) -> Result<Vec<(DomainKey, ByteCategories)>, ResidencyPlanError> {
    let domain = |device| {
        targets
            .domain_key(device)
            .expect("every device of the plan is in the target set")
    };
    let mut held: BTreeMap<DomainKey, ByteCategories> = BTreeMap::new();
    let mut addressed: BTreeMap<DeviceId, ByteCategories> = BTreeMap::new();
    let mut on_pci: BTreeMap<PciAddress, ByteCategories> = BTreeMap::new();
    for home in states.iter().flat_map(|state| &state.homes) {
        let bytes = ByteCategories {
            state: home.stored.bytes(),
            ..ByteCategories::default()
        };
        held.entry(domain(home.allocation.allocator()))
            .or_default()
            .absorb(&bytes);
        let mut seen_pci = BTreeSet::new();
        for device in home.allocation.devices() {
            addressed.entry(device).or_default().absorb(&bytes);
            if let Some(pci) = targets
                .topology(device)
                .and_then(|memory| memory.pci_address.known())
                && seen_pci.insert(pci)
            {
                on_pci.entry(pci).or_default().absorb(&bytes);
            }
        }
    }
    if devices.len() > 1 {
        let admitted = devices
            .iter()
            .map(|&(device, target)| {
                AdmittedDevice::of(targets, device, &target)
                    .map(|admitted| (device, admitted))
                    .ok_or(ResidencyPlanError::UnknownBudget(device))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        admit_capacity(&admitted, &held, &addressed, &on_pci)?;
    }
    Ok(held.into_iter().collect())
}
