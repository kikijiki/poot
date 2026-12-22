//! The coordinator: one [`Executor`] over several devices, of one kind or of several (target
//! architecture section 4, ADR-0118 decision 8).
//!
//! A [`Coordinator`] drives one [`Engine`] per device of its target set, each behind the object-safe
//! part, and runs the [`StagedProgram`]s whose stages sit on them: each device loads its own stages, a
//! boundary value that crosses devices is a [`Transfer`](poot_graph_plan::staged::Transfer), and a step
//! is the stages' recordings replayed in stage order. A step runs the one step lifecycle (`crate::step`),
//! so it publishes the same timing an engine's does, with each stage's device time on its own device's
//! clock. Nothing here interprets a graph: binding, the exact export/import ABI, state commit and faults
//! are the engine's shared stage walk, and the coordinator adds only what sits *between* stages. It
//! runs on one thread, so a device whose buffers are not `Send` is one like any other.
//!
//! Each transfer takes the route the planner stated for it, admitted when the entry is added and never
//! replaced by another:
//!
//! - [`Route::Peer`], between two devices of one kind with [`Collectives`](crate::Collectives). The
//!   producing stage's own recording transaction ends (the engine's `StageSeams`) in a peer copy of the
//!   exported value into the consumer's import buffer. Ordering is by event at replay: right after a
//!   stage's recording is replayed its device records the stage's events, and right before a consumer's
//!   recording is replayed its device waits for them, so every wait names the record enqueued for the
//!   same step, producer first.
//! - [`Route::HostStaged`], between any two devices, through a staging buffer the coordinator
//!   allocates for the transfer when the entry is added and keeps for the entry's lifetime (ADR-0112
//!   decision 7). Two devices of two runtimes share no event, so the order is the host's: right after
//!   the producing stage is replayed the host waits for its device (counted, in
//!   [`DeviceCounters::host_waits`] and the executor's waits) and reads the value into staging, and right
//!   before the consuming stage is replayed it writes staging into the import buffer.
//!
//! State that two devices address is a shared home of the executable's [`ResidencyPlan`]: allocated by
//! one device and imported by the others when the executable is loaded, acquired and published by the
//! recordings that bind it. A step orders only the stages a transfer connects, and between steps every
//! device has been waited for, so a shared home is written by one step and read by a later one.
//!
//! A device may hold several recordings of one entry (rank 0, rank 1, rank 0 again); the entry still
//! has one recording session per device, and a warm step creates nothing. Apart from the host-staged
//! transfers, the step's one host wait is the completion at the end: every device is synchronized once,
//! in rank order, after every stage has been enqueued. A pooled program with sync points is refused,
//! so the program itself puts no host sync between stages (`compile_staged` already refuses to pool
//! across devices). A step's timing counts the waits between stages as wait, not as encode.
//!
//! Admission is complete before any device work: the stage and device placement, each transfer's route,
//! the states against the executable's homes, and the memory everything the coordinator holds and is
//! about to hold takes in each memory domain.
//!
//! A stage's recording on one device may write a buffer, or wait for an event, that another device
//! owns, so nothing is released before every device is proven finished. A step that fails part way
//! through its enqueue waits for every device before it returns, and so does dropping the coordinator.

mod admission;
mod group;
mod part;

use poot_runtime_common::BufferRole;
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use poot_graph_ir::SlotKey;
use poot_graph_plan::multi_device::{
    AccountingError, Allocation, ResidencyPlan, Route, TopologyError,
};
use poot_graph_plan::{
    multi_device::topology::DeviceId, staged::StageId, staged::StagedProgram, staged::TargetSet,
    staged::TensorParallel, staged::TransferId,
};
use poot_profile::{HostTiming, ReplayTiming, StageTiming};
use poot_quant::weights::WeightStore;
use poot_target::PciAddress;
use poot_weights::WeightMap;

use crate::device::{Device, DeviceTime, DispatchDeviceTime, MeasuredDeviceTime, NativeCounters};
use crate::engine::{Engine, EntryPart};
use crate::error::{BindError, ChainError, DeviceLoadError, ExecError};
use crate::handle::Table;
use crate::step::{Enqueued, StepLifecycle, StepMeasurement, StepTimer, coverage_of, run_step};
use crate::{
    ChainFeed, ChainOutputs, ChainStep, DeviceMemory, DeviceTimingUnmeasured, EntryId,
    ExecutableId, Executor, ExecutorStats, HostAdmission, HostSync, HostedResidency, LateInputs,
    NoLate, OutputSource, RegionLoader, StageStats, StateScope, StepInputs, StepOutputs,
    TimingOptions,
};

use admission::Demand;
use part::{Part, PeerSend};

pub use group::{DeviceGroup, GroupSupport};

/// Why a coordinator refused a program or a device. Every variant is raised before any device work
/// of the refused operation.
#[derive(Debug, thiserror::Error)]
pub enum CoordinatorError {
    /// The coordinator was opened over an empty device list.
    #[error("a coordinator needs at least one device")]
    NoDevices,
    /// The device topology the coordinator was opened over is invalid.
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// A stage is placed on a device that is not one of the coordinator's.
    #[error("stage {stage:?} is placed on {device:?}, which this coordinator does not drive")]
    UnknownDevice {
        /// The stage whose placement is refused.
        stage: StageId,
        /// The device it names.
        device: DeviceId,
    },
    /// The program has host sync points, which a multi-device program cannot have; carries their count.
    #[error("the program has {0} host sync point(s); a multi-device program has none")]
    HostSync(usize),
    /// A transfer's planned route cannot be run between its two devices. Nothing is routed another way.
    #[error("route {from:?} -> {to:?} is not available")]
    Route {
        /// The sending device.
        from: DeviceId,
        /// The receiving device.
        to: DeviceId,
        /// Why.
        source: RouteRefusal,
    },
    /// A device that would hold or address memory states no budget: an unknown budget is refused, never
    /// read as unlimited.
    #[error("device {device:?} states no memory budget, so what it holds cannot be admitted")]
    UnknownBudget {
        /// The device.
        device: DeviceId,
    },
    /// What the coordinator holds and the load adds does not fit a memory domain's capacity or a
    /// device's budget.
    #[error(transparent)]
    Capacity(AccountingError),
    /// What the load would newly put in the host's memory (with a bound on the native objects its `Host`
    /// devices' recordings create) is more than the host can still give above its
    /// [`poot_runtime_common::host_memory::HOST_RESERVE_BYTES`] floor, whichever devices put it there.
    #[error(
        "the load needs {need} new bytes of the host's memory and the host can give only {free}"
    )]
    HostMemory {
        /// The new bytes: every `Host` device's allocations and native-object bound, and the new host
        /// staging.
        need: u64,
        /// What the host can still give above its reserve.
        free: u64,
    },
    /// The host's free memory is not known, so what the load puts there cannot be admitted.
    #[error("the host's free memory is unknown, so {need} new bytes of it cannot be admitted")]
    UnknownHostMemory {
        /// The new bytes.
        need: u64,
    },
    /// What the load would newly put on a device, with a bound on the native objects its recordings
    /// create, is more than the device's runtime says is free.
    #[error("device {device:?}: the load is bounded at {need} new bytes and only {free} are free")]
    DeviceMemory {
        /// The device that cannot hold it.
        device: DeviceId,
        /// The new bytes.
        need: u64,
        /// Free device memory the runtime reported.
        free: u64,
    },
    /// The device cannot report how much memory is free, so what the load puts on it cannot be bounded:
    /// an unknown budget is refused, never read as unlimited.
    #[error(
        "device {device:?} cannot report its free memory, so what the load adds cannot be bounded"
    )]
    UnknownFreeMemory {
        /// The device that cannot report its free memory.
        device: DeviceId,
    },
    /// What the load would newly put on one physical PCI GPU across two or more handles opened on it (with a
    /// bound on the native objects their recordings create) is more than that physical GPU pool reports free.
    #[error(
        "physical device {pci}: the load is bounded at {need} new bytes across its handles and only {free} are free, with {charged} still charged against its pool"
    )]
    SharedDeviceMemory {
        /// The physical PCI device whose live pool headroom is exceeded.
        pci: PciAddress,
        /// The summed new bytes across the handles at `pci`.
        need: u64,
        /// Free bytes reported for the shared physical GPU pool.
        free: u64,
        /// Bytes still held against the shared physical GPU pool: its usable budget (the greatest the
        /// handles at `pci` may allocate) less the bytes they report free.
        charged: u64,
    },
    /// The coordinator was asked to retain detail over a device that measures no device time.
    #[error(transparent)]
    DeviceTimingUnmeasured(#[from] DeviceTimingUnmeasured),
}

/// Why a transfer's route is refused.
#[derive(Debug, thiserror::Error)]
pub enum RouteRefusal {
    /// A peer copy was planned between devices of two kinds.
    #[error("a peer copy needs two devices of one kind, and these are of two ({from} and {to})")]
    Kinds {
        /// The sending device's runtime.
        from: &'static str,
        /// The receiving device's runtime.
        to: &'static str,
    },
    /// A peer copy was planned between devices of a kind without collectives.
    #[error("a {backend} device has no collectives, so it copies to no peer")]
    NoCollectives {
        /// The devices' runtime.
        backend: &'static str,
    },
    /// The sending device refused to open the route.
    #[error(transparent)]
    Device(Box<dyn std::error::Error + Send + Sync>),
}

impl From<CoordinatorError> for ExecError {
    fn from(error: CoordinatorError) -> Self {
        ExecError::Coordinator(Box::new(error))
    }
}

/// What one device did for the coordinator's entries, by independent counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceCounters {
    /// The device these counters describe.
    pub device: DeviceId,
    /// Recording sessions: once per entry that has stages on this device, when the entry first
    /// records. A step of an unchanged entry adds none.
    pub sessions: u64,
    /// Recordings published, one per stage (one native graph each on a graph backend).
    pub phases: u64,
    /// Recordings submitted to this device.
    pub launches: u64,
    /// Planned dispatches the replayed recordings hold.
    pub dispatches: u64,
    /// Transfers this device sent, over every route, over all steps.
    pub transfers: u64,
    /// The bytes those transfers carried.
    pub transfer_bytes: u64,
    /// Of those bytes, the ones that went through the coordinator's host staging.
    pub staged_bytes: u64,
    /// Staging buffers allocated for the host-staged transfers into this device: one per transfer, when
    /// its entry is added.
    pub staging_allocations: u64,
    /// Times the host waited, mid step, for this device to finish a stage another device reads through
    /// host staging.
    pub host_waits: u64,
    /// Events the coordinator recorded on this device, over all steps.
    pub event_records: u64,
    /// Events the coordinator made this device wait for, over all steps.
    pub event_waits: u64,
    #[cfg(any(test, feature = "test-support"))]
    /// The device runtime's own counters of what it created and launched; all zero for a kind without
    /// collectives.
    pub native: NativeCounters,
}

/// A coordinator's launch and event counters over all its devices, one [`DeviceCounters`] each.
/// With the steps and host time of the same window, which its timing snapshot counts
/// ([`ExecutorStats::timing`]), they give the launch cost of a step: the host's launch overhead,
/// which grows with the stages of a program (a tensor-parallel group has `world * collectives` of
/// them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatorCounters {
    /// One entry per device, in rank order.
    pub devices: Vec<DeviceCounters>,
}

/// What preparing one entry on one device is planned to allocate for the transfers into it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupportPlan {
    /// Bytes of the import buffers the device's incoming transfers write: exact.
    pub import_bytes: u64,
    /// Bytes of the host staging buffers of the host-staged transfers into the device: exact, in the
    /// host's memory.
    pub host_staging_bytes: u64,
    /// Events the device's peer transfers publish: exact.
    pub events: u64,
    /// Recordings (native graphs) the device holds for the entry: exact.
    pub graphs: u64,
}

/// What preparing one entry on one device actually allocated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupportActual {
    /// Live bytes of transfer staging the device's memory counters gained while the entry loaded.
    pub import_bytes: u64,
    /// The bytes of the host staging buffers the coordinator holds for the transfers into the device.
    pub host_staging_bytes: u64,
    /// Events the device created while the entry loaded.
    pub events: u64,
    /// Native graphs the device instantiated while the entry recorded. Zero until the first step.
    pub graph_instantiations: u64,
}

/// One device's recording support for an entry: what was planned against what was allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSupport {
    /// The device the figures describe.
    pub device: DeviceId,
    /// The bound and exact counts admission checked.
    pub planned: SupportPlan,
    /// What the device's own counters and the coordinator's staging hold.
    pub actual: SupportActual,
}

/// One device of a coordinator, whatever its type: its id and the engine that drives it.
pub struct CoordinatorDevice {
    id: DeviceId,
    part: Box<dyn Part>,
}

impl CoordinatorDevice {
    /// `device`, as device `id` of a coordinator.
    pub fn new<D: Device + 'static>(id: DeviceId, device: D) -> Self {
        Self {
            id,
            part: Box::new(Engine::new(device).on_device(id)),
        }
    }
}

/// Where a stage of the program runs: its device's rank, and its position among that rank's stages.
struct Placed {
    rank: usize,
    local: usize,
}

/// What carries one transfer's bytes, by its route.
enum Carry {
    /// A peer copy, ordered by two events. `ready` is the consumer device's: recorded at the start of
    /// each step, after everything already enqueued for that device (input writes, an allocation's
    /// zeroing, the previous step), and waited for by the producer's device before it replays the stage
    /// whose copy writes the import buffer. `event` is the producer device's: recorded right after the
    /// producing stage replays, waited for by the consumer's device before it replays the consuming
    /// stage.
    Peer {
        event: Box<dyn Any>,
        ready: Box<dyn Any>,
    },
    /// The transfer's host staging, allocated when the entry was added: filled once the producing stage
    /// is complete, written to the consumer before its stage replays.
    HostStaged { staging: Box<[u8]> },
}

/// One boundary value crossing devices: the global stage indices and ranks it connects, its transfer,
/// and what carries it.
struct Hop {
    transfer_id: TransferId,
    from_stage: usize,
    to_stage: usize,
    from_rank: usize,
    to_rank: usize,
    bytes: u64,
    carry: Carry,
}

impl Hop {
    /// The bytes of host staging the hop holds.
    fn staging_bytes(&self) -> u64 {
        match &self.carry {
            Carry::Peer { .. } => 0,
            Carry::HostStaged { staging } => staging.len() as u64,
        }
    }
}

struct Entry {
    /// The entry on each rank that has stages of it.
    per_rank: Vec<Option<EntryId>>,
    stages: Vec<Placed>,
    hops: Vec<Hop>,
    /// The rank of the program's final stage: the entry's output lives there.
    output_rank: usize,
    recorded: bool,
    replays: u64,
    support: Vec<DeviceSupport>,
}

struct Executable {
    /// The executable on each rank's engine.
    per_rank: Vec<ExecutableId>,
    entries: Table<EntryId, Entry>,
    /// The residency plan the executable was loaded with, whose homes were allocated then.
    residency: Option<Arc<ResidencyPlan>>,
    /// Without a plan, the ranks that hold each carried state, by name: those the first entry to
    /// declare it placed it on.
    holders: BTreeMap<String, BTreeSet<usize>>,
    /// The bytes of the shared homes each rank imports: memory it addresses and did not allocate.
    imported: Vec<u64>,
}

impl Executable {
    /// The ranks whose own allocation a host write of state `name` must reach, one per home.
    fn homes_of(&self, name: &str, rank_of: impl Fn(DeviceId) -> Option<usize>) -> Vec<usize> {
        match &self.residency {
            Some(plan) => plan
                .states()
                .iter()
                .filter(|state| state.name == name)
                .flat_map(|state| &state.homes)
                .map(|home| {
                    rank_of(home.allocation.allocator())
                        .expect("the plan was admitted over the coordinator's devices")
                })
                .collect(),
            None => self
                .holders
                .get(name)
                .into_iter()
                .flatten()
                .copied()
                .collect(),
        }
    }
}

/// One [`Executor`] over several devices, each driven by its own [`Engine`].
pub struct Coordinator {
    // Field order is drop order: the entries (and the events they own) drop before the engines
    // that own the devices.
    executables: Table<ExecutableId, Executable>,
    parts: Vec<Box<dyn Part>>,
    devices: Vec<DeviceId>,
    counters: Vec<DeviceCounters>,
    /// The timing of the coordinator's steps; its engines record none of their own.
    timer: StepTimer,
    /// Residency policy for off-device `HOSTED_ROWS` weight tables across all parts.
    hosted_residency: HostedResidency,
}

impl Coordinator {
    /// This planning coordinator planning for devices whose compile facts `devices` holds
    /// ([`Engine::planning_for`], POOT-1505).
    #[must_use]
    pub fn planning_for(mut self, devices: &poot_graph_plan::DeviceOptions) -> Self {
        for (&id, part) in self.devices.iter().zip(&mut self.parts) {
            part.plan_for(devices.of(id));
        }
        self
    }

    /// A coordinator over `devices`, one engine each, in rank order, with counters-only timing.
    pub fn new(devices: Vec<CoordinatorDevice>) -> Result<Self, CoordinatorError> {
        Self::with_timing(devices, TimingOptions::default())
    }

    /// [`Self::new`] retaining the step timing `timing` asks for ([`Engine::with_timing`] on one
    /// device): detail needs every device to measure its own time
    /// ([`CoordinatorError::DeviceTimingUnmeasured`]).
    pub fn with_timing(
        devices: Vec<CoordinatorDevice>,
        timing: TimingOptions,
    ) -> Result<Self, CoordinatorError> {
        if devices.is_empty() {
            return Err(CoordinatorError::NoDevices);
        }
        for device in &devices {
            timing.admit(
                device.part.measures_device_time(),
                device.part.backend_name(),
            )?;
        }
        TargetSet::new(
            devices
                .iter()
                .map(|device| {
                    (
                        device.id,
                        device.part.target(),
                        device.part.memory_topology(),
                    )
                })
                .collect(),
        )?;
        let ids: Vec<DeviceId> = devices.iter().map(|device| device.id).collect();
        let counters = ids
            .iter()
            .map(|&device| DeviceCounters {
                device,
                sessions: 0,
                phases: 0,
                launches: 0,
                dispatches: 0,
                transfers: 0,
                transfer_bytes: 0,
                staged_bytes: 0,
                staging_allocations: 0,
                host_waits: 0,
                event_records: 0,
                event_waits: 0,
                #[cfg(any(test, feature = "test-support"))]
                native: NativeCounters::default(),
            })
            .collect();
        // The first device's target labels the timing snapshot.
        let target = devices[0].part.target().id();
        let parts = devices.into_iter().map(|device| device.part).collect();
        Ok(Self {
            executables: Table::new(),
            parts,
            devices: ids,
            counters,
            timer: StepTimer::new(target, timing),
            hosted_residency: HostedResidency::default(),
        })
    }

    /// The independent counters of what each device did: sessions, recordings, launches, dispatches,
    /// transfers and host waits, and the device runtime's native counts.
    pub fn counters(&self) -> CoordinatorCounters {
        CoordinatorCounters {
            devices: self
                .counters
                .iter()
                .zip(&self.parts)
                .map(|(counters, _part)| DeviceCounters {
                    #[cfg(any(test, feature = "test-support"))]
                    native: _part.native_counters(),
                    ..*counters
                })
                .collect(),
        }
    }

    /// What `entry` is planned to allocate for the transfers into each device that holds a stage of it,
    /// beside what it actually allocated.
    pub fn support(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<Vec<DeviceSupport>, ExecError> {
        Ok(self.entry(exe, entry)?.support.clone())
    }

    /// The devices of this coordinator as the planner sees them: each with its target and topology, and
    /// the devices of one kind with collectives as peers of one another.
    fn targets(&self) -> TargetSet {
        let mut targets = TargetSet::new(
            self.devices
                .iter()
                .zip(&self.parts)
                .map(|(&id, part)| (id, part.target(), part.memory_topology()))
                .collect(),
        )
        .expect("the devices were checked distinct at construction");
        let mut kinds: Vec<(std::any::TypeId, Vec<DeviceId>)> = Vec::new();
        for (&id, part) in self.devices.iter().zip(&self.parts) {
            if !part.has_collectives() {
                continue;
            }
            let kind = part.as_any().type_id();
            match kinds.iter_mut().find(|(seen, _)| *seen == kind) {
                Some((_, members)) => members.push(id),
                None => kinds.push((kind, vec![id])),
            }
        }
        for (_, members) in kinds {
            targets = targets.with_peer_group(&members);
        }
        targets
    }

    fn rank_of(&self, device: DeviceId) -> Option<usize> {
        self.devices.iter().position(|&id| id == device)
    }

    fn check_usable(&self) -> Result<(), ExecError> {
        if self.parts.iter().any(|part| part.is_poisoned()) {
            return Err(ExecError::Poisoned);
        }
        Ok(())
    }

    fn executable(&self, exe: ExecutableId) -> Result<&Executable, ExecError> {
        Ok(self.executables.get(exe)?)
    }

    fn entry(&self, exe: ExecutableId, entry: EntryId) -> Result<&Entry, ExecError> {
        Ok(self.executable(exe)?.entries.get(entry)?)
    }

    /// Wait for every device to finish everything it was handed. Nothing another device's graph may
    /// still address is released before this has returned `Ok` for all of them.
    fn quiesce_all(&mut self) -> Result<(), ExecError> {
        let mut first = None;
        for part in &mut self.parts {
            if let Err(error) = part.quiesce() {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// One executable per device, device `i` binding `maps[i]`, with the homes of `residency` made on
    /// them. Without a plan nothing is allocated here. A refusal unloads what the devices before it
    /// loaded.
    fn load_ranked(
        &mut self,
        store: Arc<WeightStore>,
        maps: Vec<Arc<WeightMap>>,
        residency: Option<Arc<ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError> {
        self.check_usable()?;
        let mut imported = vec![0; self.parts.len()];
        if let Some(plan) = &residency {
            let demand = self.check_residency(plan)?;
            self.admit_memory(&demand)?;
            imported = demand.imported;
        }
        let mut per_rank: Vec<ExecutableId> = Vec::with_capacity(self.parts.len());
        let mut loaded = Ok(());
        for (part, map) in self.parts.iter_mut().zip(maps) {
            match part.load_weights(Arc::clone(&store), map, None) {
                Ok(exe) => per_rank.push(exe),
                Err(error) => {
                    loaded = Err(error);
                    break;
                }
            }
        }
        if let (Ok(()), Some(plan)) = (&loaded, &residency) {
            loaded = self.make_homes(&per_rank, plan);
        }
        if let Err(error) = loaded {
            for (part, exe) in self.parts.iter_mut().zip(per_rank) {
                let _ = part.unload(exe);
            }
            return Err(error);
        }
        Ok(self.executables.insert(Executable {
            per_rank,
            entries: Table::new(),
            residency,
            holders: BTreeMap::new(),
            imported,
        }))
    }

    /// Allocate each home of the admitted `plan` on its allocator, and hand each shared one to the
    /// devices that import it. The handle lives only here: each buffer over it holds its own.
    fn make_homes(
        &mut self,
        per_rank: &[ExecutableId],
        plan: &ResidencyPlan,
    ) -> Result<(), ExecError> {
        for state in plan.states() {
            for home in &state.homes {
                let rank_of = |device| {
                    self.devices
                        .iter()
                        .position(|&id| id == device)
                        .expect("the plan was admitted over the coordinator's devices")
                };
                let allocator = rank_of(home.allocation.allocator());
                self.parts[allocator].allocate_home(per_rank[allocator], state, home)?;
                let Allocation::Shared {
                    mechanism,
                    ref importers,
                    ..
                } = home.allocation
                else {
                    continue;
                };
                let importers: Vec<usize> = importers.iter().copied().map(rank_of).collect();
                let memory = self.parts[allocator].export_home(
                    per_rank[allocator],
                    &state.name,
                    mechanism,
                )?;
                for importer in importers {
                    self.parts[importer].import_home(per_rank[importer], state, home, &memory)?;
                }
            }
        }
        Ok(())
    }
}

impl DeviceGroup for Coordinator {
    fn load_tensor_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        tensor: &TensorParallel,
    ) -> Result<ExecutableId, ExecError> {
        let world = u32::try_from(tensor.devices.len())
            .ok()
            .and_then(std::num::NonZeroU32::new)
            .ok_or(CoordinatorError::NoDevices)?;
        let mut maps = Vec::with_capacity(self.parts.len());
        for &device in &self.devices {
            maps.push(
                match tensor.devices.iter().position(|&rank| rank == device) {
                    Some(rank) => Arc::new(
                        weights
                            .rank_view(&store, rank, world, &tensor.shares)
                            .map_err(DeviceLoadError::from)?,
                    ),
                    None => Arc::clone(&weights),
                },
            );
        }
        self.load_ranked(store, maps, None)
    }
}

/// One boundary transfer of a checked program.
#[derive(Clone, Copy)]
struct PlannedTransfer {
    transfer_id: TransferId,
    from_stage: usize,
    to_stage: usize,
    bytes: u64,
    route: Route,
}

/// The checked shape of one program on this coordinator's devices.
struct Plan {
    /// The rank of each stage, in stage order.
    ranks: Vec<usize>,
    /// Each transfer, in program order.
    transfers: Vec<PlannedTransfer>,
    /// The distinct directed peer routes the transfers use, as ranks.
    peer_routes: Vec<(usize, usize)>,
    /// The planned support per rank.
    support: Vec<SupportPlan>,
}

impl Coordinator {
    /// The program's placement on these devices and each transfer's route, admitted as far as the
    /// parts' types say. Nothing is asked of a device.
    fn plan(&self, program: &StagedProgram) -> Result<Plan, ExecError> {
        if !program.sync_points().is_empty() {
            return Err(CoordinatorError::HostSync(program.sync_points().len()).into());
        }
        let mut ranks = Vec::new();
        for (stage, device, _) in program.stages() {
            let rank = self
                .rank_of(device)
                .ok_or(CoordinatorError::UnknownDevice { stage, device })?;
            ranks.push(rank);
        }
        let mut transfers = Vec::with_capacity(program.transfers().len());
        let mut peer_routes: Vec<(usize, usize)> = Vec::new();
        let mut support = vec![SupportPlan::default(); self.parts.len()];
        // A transfer joins two stages of the program on distinct devices, the producer first: the
        // one way a program is built makes it so.
        for transfer in program.transfers() {
            let (from, to) = (transfer.from.0 as usize, transfer.to.0 as usize);
            let (sender, receiver) = (ranks[from], ranks[to]);
            support[receiver].import_bytes += transfer.bytes;
            match transfer.route {
                Route::Peer => {
                    self.check_peers(sender, receiver)?;
                    if !peer_routes.contains(&(sender, receiver)) {
                        peer_routes.push((sender, receiver));
                    }
                    support[sender].events += 1;
                    support[receiver].events += 1;
                }
                Route::HostStaged => support[receiver].host_staging_bytes += transfer.bytes,
            }
            transfers.push(PlannedTransfer {
                transfer_id: transfer.transfer_id,
                from_stage: from,
                to_stage: to,
                bytes: transfer.bytes,
                route: transfer.route,
            });
        }
        for &rank in &ranks {
            support[rank].graphs += 1;
        }
        Ok(Plan {
            ranks,
            transfers,
            peer_routes,
            support,
        })
    }

    /// A peer route needs two parts of one kind with collectives.
    fn check_peers(&self, from: usize, to: usize) -> Result<(), CoordinatorError> {
        let (sender, receiver) = (&self.parts[from], &self.parts[to]);
        let refusal = if sender.as_any().type_id() != receiver.as_any().type_id() {
            RouteRefusal::Kinds {
                from: sender.backend_name(),
                to: receiver.backend_name(),
            }
        } else if !sender.has_collectives() {
            RouteRefusal::NoCollectives {
                backend: sender.backend_name(),
            }
        } else {
            return Ok(());
        };
        Err(CoordinatorError::Route {
            from: self.devices[from],
            to: self.devices[to],
            source: refusal,
        })
    }

    /// What loading `parts`, the program's share of each rank, would newly take.
    fn entry_demand(
        &self,
        per_rank_exe: &[ExecutableId],
        parts: &[Option<EntryPart<'_>>],
        program: &StagedProgram,
        plan: &Plan,
    ) -> Result<Demand, ExecError> {
        let mut demand = Demand::none(self.parts.len());
        let footprints = program.entry_footprints();
        for (rank, part) in parts.iter().enumerate() {
            let Some(part) = part else { continue };
            let shared = self.parts[rank].new_shared_bytes(per_rank_exe[rank], part)?;
            let mut taken = footprints[&self.devices[rank]];
            taken.dense_constants = taken.dense_constants.saturating_add(shared.weights);
            taken.state = taken.state.saturating_add(shared.state);
            demand.allocated[rank] = taken;
            let bound = self.parts[rank].support_bound();
            let support = &plan.support[rank];
            demand.objects[rank] = support
                .events
                .saturating_mul(bound.event_bytes)
                .saturating_add(support.graphs.saturating_mul(bound.graph_bytes));
            demand.staging = demand.staging.saturating_add(support.host_staging_bytes);
        }
        Ok(demand)
    }
}

/// The parts of the slice other than rank `rank`, shared, beside rank `rank` mutably.
struct Peers<'e> {
    before: &'e [Box<dyn Part>],
    after: &'e [Box<dyn Part>],
}

impl<'e> Peers<'e> {
    fn get(&self, rank: usize) -> &'e dyn Part {
        if rank < self.before.len() {
            &*self.before[rank]
        } else {
            &*self.after[rank - self.before.len() - 1]
        }
    }
}

fn split_rank(parts: &mut [Box<dyn Part>], rank: usize) -> (&mut Box<dyn Part>, Peers<'_>) {
    let (before, rest) = parts.split_at_mut(rank);
    let (this, after) = rest
        .split_first_mut()
        .expect("a rank names one of the parts");
    (
        this,
        Peers {
            before: &*before,
            after: &*after,
        },
    )
}

/// Remove from each rank the entry `per_rank` holds there: the undo of a part way loaded entry.
fn remove_parts(
    parts: &mut [Box<dyn Part>],
    per_rank_exe: &[ExecutableId],
    per_rank: &[Option<EntryId>],
) {
    for (part, (exe, entry)) in parts.iter_mut().zip(per_rank_exe.iter().zip(per_rank)) {
        if let Some(entry) = entry {
            let _ = part.remove_entry(*exe, *entry);
        }
    }
}

impl Executor for Coordinator {
    fn target_set(&self) -> TargetSet {
        self.targets()
    }

    fn device_options(
        &self,
        limits: poot_graph_plan::CompileLimits,
    ) -> poot_graph_plan::DeviceOptions {
        self.devices
            .iter()
            .zip(&self.parts)
            .map(|(&id, part)| {
                poot_graph_plan::DeviceOptions::single(id, part.device_facts(limits))
            })
            .fold(
                poot_graph_plan::DeviceOptions::EMPTY,
                poot_graph_plan::DeviceOptions::union,
            )
    }

    fn region_loader(&self, device: DeviceId) -> Option<Rc<dyn RegionLoader>> {
        let rank = self.rank_of(device)?;
        self.parts[rank].region_loader(device)
    }

    fn host_admission(&self) -> Option<HostAdmission> {
        Some(HostAdmission {
            free_bytes: self.host_free_bytes(),
            staging_bytes: self.held_staging_bytes(),
        })
    }

    fn device_memory(&self) -> Vec<DeviceMemory> {
        self.devices
            .iter()
            .zip(&self.parts)
            .map(|(&device, part)| DeviceMemory {
                device,
                free_bytes: part.free_memory_bytes(),
                live: part.memory(),
            })
            .collect()
    }

    /// The least any device says it could still allocate; `None` where one cannot say.
    fn free_memory_bytes(&self) -> Option<u64> {
        self.parts
            .iter()
            .map(|part| part.free_memory_bytes())
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .min()
    }

    fn set_hosted_residency(&mut self, residency: HostedResidency) {
        self.hosted_residency = residency;
        for part in &mut self.parts {
            part.set_hosted_residency(residency);
        }
    }

    fn hosted_residency(&self) -> HostedResidency {
        self.hosted_residency
    }

    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        residency: Option<Arc<ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError> {
        let maps = vec![weights; self.parts.len()];
        self.load_ranked(store, maps, residency)
    }

    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.check_usable()?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let plan = self.plan(program)?;
        self.check_states(self.executable(exe)?, program, &plan.ranks)?;

        // Each device's share of the program.
        let entry_parts: Vec<Option<EntryPart<'_>>> = (0..self.parts.len())
            .map(|rank| {
                plan.ranks.contains(&rank).then(|| EntryPart {
                    stages: program
                        .stages()
                        .zip(&plan.ranks)
                        .filter(|&(_, &stage_rank)| stage_rank == rank)
                        .map(|((stage, _, program), _)| (stage, program))
                        .collect(),
                    links: program.links(),
                    transfers: program.transfers(),
                    sync_points: &[],
                    hosted: program.hosted(),
                    late: None,
                })
            })
            .collect();
        let demand = self.entry_demand(&per_rank_exe, &entry_parts, program, &plan)?;
        self.admit_memory(&demand)?;
        for &(from, to) in &plan.peer_routes {
            let (sender, peers) = split_rank(&mut self.parts, from);
            sender
                .open_route(peers.get(to))
                .map_err(|source| CoordinatorError::Route {
                    from: self.devices[from],
                    to: self.devices[to],
                    source: RouteRefusal::Device(source),
                })?;
        }

        // What carries each transfer, made before any recording opens: a peer route's two events, or
        // a host-staged route's buffer of the transfer's planned bytes.
        let before: Vec<NativeCounters> = self
            .parts
            .iter()
            .map(|part| part.native_counters())
            .collect();
        let staging_before: Vec<u64> = self
            .parts
            .iter()
            .map(|part| staging_bytes(&**part))
            .collect();
        let mut hops = Vec::with_capacity(plan.transfers.len());
        for transfer in &plan.transfers {
            let (from_rank, to_rank) = (
                plan.ranks[transfer.from_stage],
                plan.ranks[transfer.to_stage],
            );
            let carry = match transfer.route {
                Route::Peer => Carry::Peer {
                    event: self.parts[from_rank].create_event()?,
                    ready: self.parts[to_rank].create_event()?,
                },
                Route::HostStaged => {
                    let bytes = usize::try_from(transfer.bytes).map_err(|_| {
                        DeviceLoadError::from(crate::UnsupportedProgram::TransferTooLarge {
                            bytes: transfer.bytes,
                        })
                    })?;
                    Carry::HostStaged {
                        staging: vec![0; bytes].into_boxed_slice(),
                    }
                }
            };
            hops.push(Hop {
                transfer_id: transfer.transfer_id,
                from_stage: transfer.from_stage,
                to_stage: transfer.to_stage,
                from_rank,
                to_rank,
                bytes: transfer.bytes,
                carry,
            });
        }

        // Each device loads its own stages; a refusal removes what the devices before it added.
        let mut per_rank: Vec<Option<EntryId>> = vec![None; self.parts.len()];
        for (rank, part) in entry_parts.iter().enumerate() {
            let Some(part) = part else { continue };
            match self.parts[rank].add_part(per_rank_exe[rank], part) {
                Ok(entry) => per_rank[rank] = Some(entry),
                Err(error) => {
                    remove_parts(&mut self.parts, &per_rank_exe, &per_rank);
                    return Err(error);
                }
            }
        }
        // Every transfer's import must exist on its consumer's device, or the program would copy
        // into nothing.
        for hop in &hops {
            let entry = per_rank[hop.to_rank].expect("a transfer's consumer rank holds the entry");
            if let Err(error) = self.parts[hop.to_rank].check_import(
                per_rank_exe[hop.to_rank],
                entry,
                hop.transfer_id,
            ) {
                remove_parts(&mut self.parts, &per_rank_exe, &per_rank);
                return Err(error);
            }
        }

        let support = (0..self.parts.len())
            .filter(|&rank| per_rank[rank].is_some())
            .map(|rank| DeviceSupport {
                device: self.devices[rank],
                planned: plan.support[rank],
                actual: SupportActual {
                    import_bytes: staging_bytes(&*self.parts[rank])
                        .saturating_sub(staging_before[rank]),
                    host_staging_bytes: hops
                        .iter()
                        .filter(|hop| hop.to_rank == rank)
                        .map(Hop::staging_bytes)
                        .sum(),
                    events: self.parts[rank]
                        .native_counters()
                        .events
                        .saturating_sub(before[rank].events),
                    graph_instantiations: 0,
                },
            })
            .collect();
        let mut local_counts = vec![0usize; self.parts.len()];
        let stages = plan
            .ranks
            .iter()
            .map(|&rank| {
                local_counts[rank] += 1;
                Placed {
                    rank,
                    local: local_counts[rank] - 1,
                }
            })
            .collect();
        let output_rank = *plan.ranks.last().expect("a program has a stage");
        let executable = self.executables.get_mut(exe)?;
        if executable.residency.is_none() {
            let mut declared: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
            for ((_, _, stage), &rank) in program.stages().zip(&plan.ranks) {
                for pair in stage.graph().state_pairs() {
                    let name = stage.graph().meta(pair.input).name().unwrap_or_default();
                    declared.entry(name.into_owned()).or_default().insert(rank);
                }
            }
            for (name, ranks) in declared {
                executable.holders.entry(name).or_insert(ranks);
            }
        }
        // Counted once the entry is loaded: a refused one keeps no buffer.
        for hop in &hops {
            self.counters[hop.to_rank].staging_allocations +=
                u64::from(matches!(hop.carry, Carry::HostStaged { .. }));
        }
        Ok(executable.entries.insert(Entry {
            per_rank,
            stages,
            hops,
            output_rank,
            recorded: false,
            replays: 0,
            support,
        }))
    }

    /// A program spanning devices has no late point (`compile_staged` cuts one only in a program that is
    /// otherwise one stage on one device), so the late values are bound with the rest of the inputs.
    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        let values = late.build()?;
        let shapes: Vec<Vec<usize>> = values.iter().map(|value| value.shape().to_vec()).collect();
        let mut all = inputs.clone();
        for ((key, value), shape) in late.keys().iter().zip(&values).zip(&shapes) {
            all.push(key.clone(), shape, value.view());
        }
        self.step(exe, entry, &all, sync)
    }

    /// A coordinator orders one step's device work across devices within the step; it cannot order
    /// the next step's after it without the host.
    fn step_chain(
        &mut self,
        _exe: ExecutableId,
        _steps: &[ChainStep<'_, '_>],
        _feed: &ChainFeed,
        _sync: &mut dyn HostSync,
    ) -> Result<ChainOutputs<'_>, ExecError> {
        Err(ChainError::Unsupported.into())
    }

    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        run_step(self, exe, entry, inputs, &mut NoLate, sync)
    }

    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank = self.executable(exe)?.per_rank.clone();
        // Each device zeroes what it holds, so every home is zeroed, a shared one by every device
        // that addresses it.
        for (part, exe) in self.parts.iter_mut().zip(per_rank) {
            part.reset_state(exe, scope.clone())?;
        }
        Ok(())
    }

    /// Writes every home of the state, a shared one through the device that allocated it, and only
    /// after every home has accepted the write.
    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.check_usable()?;
        let executable = self.executable(exe)?;
        let per_rank = executable.per_rank.clone();
        let homes = executable.homes_of(name, |device| self.rank_of(device));
        if homes.is_empty() {
            return Err(BindError::UnknownState {
                name: name.to_string(),
            }
            .into());
        }
        for &rank in &homes {
            self.parts[rank].check_state_write(per_rank[rank], name, row, from, values)?;
        }
        for rank in homes {
            self.parts[rank].write_state_range(per_rank[rank], name, row, from, values)?;
        }
        Ok(())
    }

    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let per_rank = self.entry(exe, entry)?.per_rank.clone();
        // A recording on one device may still be writing a buffer another device owns.
        self.quiesce_all()?;
        for (rank, part) in self.parts.iter_mut().enumerate() {
            if let Some(entry) = per_rank[rank] {
                part.remove_entry(per_rank_exe[rank], entry)?;
            }
        }
        self.executables.get_mut(exe)?.entries.remove(entry)?;
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        let mut memory: HashMap<BufferRole, crate::MemoryCounterSnapshot> = HashMap::new();
        let engine_stats: Vec<ExecutorStats> = self.parts.iter().map(|part| part.stats()).collect();
        // The engines run no step of their own, so the step timing is the coordinator's alone.
        let mut stats = ExecutorStats::empty(self.timer.snapshot().clone());
        for device in &engine_stats {
            stats.host_write_bytes += device.host_write_bytes;
            stats.output_read_bytes += device.output_read_bytes;
            stats.waits += device.waits;
            stats.weight_bytes_read += device.weight_bytes_read;
            // The host process is one for every device: the latest reading any engine took is the process's.
            stats.load_memory.opened = stats.load_memory.opened.or(device.load_memory.opened);
            stats.load_memory.uploaded = device.load_memory.uploaded.or(stats.load_memory.uploaded);
            stats.hosted_rows += device.hosted_rows;
            stats.hosted_bytes += device.hosted_bytes;
            stats.hosted_sync_ns += device.hosted_sync_ns;
            stats.sync_wait_ns += device.sync_wait_ns;
            stats.hosted_table_bytes += device.hosted_table_bytes;
            stats.kernels_resolved += device.kernels_resolved;
            if let Some(builds) = device.artifact_builds {
                *stats.artifact_builds.get_or_insert(0) += builds;
            }
            stats.recordings += device.recordings;
            for &(role, snapshot) in &device.memory {
                let total = memory.entry(role).or_default();
                total.live_bytes += snapshot.live_bytes;
                total.peak_bytes += snapshot.peak_bytes;
                total.allocations += snapshot.allocations;
            }
        }
        let mut caches = engine_stats
            .iter()
            .filter(|device| device.artifact_builds.is_some())
            .peekable();
        stats.artifact_cache_enabled =
            caches.peek().is_some() && caches.all(|device| device.artifact_cache_enabled);
        for role in BufferRole::ALL {
            if let Some(snapshot) = memory.remove(&role) {
                stats.memory.push((role, snapshot));
            }
        }
        for (exe, executable) in self.executables.iter() {
            for (entry_id, entry) in executable.entries.iter() {
                stats.replays += entry.replays;
                let mut per_stage: Vec<(StageId, u64, u64)> = Vec::new();
                for (rank, local) in entry.per_rank.iter().enumerate() {
                    let Some(local) = local else { continue };
                    for stage in &engine_stats[rank].stages {
                        if stage.exe == executable.per_rank[rank] && stage.entry == *local {
                            per_stage.push((stage.stage, stage.recordings, stage.replays));
                        }
                    }
                }
                per_stage.sort_by_key(|(stage, _, _)| stage.0);
                for (stage, recordings, replays) in per_stage {
                    stats.stages.push(StageStats {
                        exe,
                        entry: entry_id,
                        stage,
                        recordings,
                        replays,
                    });
                }
            }
        }
        stats
    }

    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank = self.executable(exe)?.per_rank.clone();
        // Every device is proven finished before any is released: a graph on one device may still be
        // writing a buffer, or waiting on an event, that another device is about to free. A device
        // that cannot prove it keeps the whole executable.
        self.quiesce_all()?;
        for (part, exe) in self.parts.iter_mut().zip(per_rank) {
            part.unload(exe)?;
        }
        self.executables.remove(exe)?;
        Ok(())
    }
}

impl Coordinator {
    /// Record every stage of the entry, in stage order, each on its own device, ending in its peer
    /// copies; publish all recordings or none.
    fn record(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        let Self {
            executables,
            parts,
            counters,
            devices,
            ..
        } = self;
        let executable = executables.get_mut(exe)?;
        let per_rank_exe = &executable.per_rank;
        let entry_data = executable.entries.get_mut(entry)?;
        let graphs_before: Vec<u64> = parts
            .iter()
            .map(|part| part.native_counters().graph_instantiations)
            .collect();
        let mut scratch: Vec<Vec<Box<dyn Any>>> = parts.iter().map(|_| Vec::new()).collect();
        for (global, placed) in entry_data.stages.iter().enumerate() {
            let (this, peers) = split_rank(parts.as_mut_slice(), placed.rank);
            let sends: Vec<PeerSend<'_>> = entry_data
                .hops
                .iter()
                .filter(|hop| hop.from_stage == global && matches!(hop.carry, Carry::Peer { .. }))
                .map(|hop| PeerSend {
                    transfer_id: hop.transfer_id,
                    peer: peers.get(hop.to_rank),
                    exe: per_rank_exe[hop.to_rank],
                    entry: entry_data.per_rank[hop.to_rank]
                        .expect("a transfer's consumer rank holds the entry"),
                })
                .collect();
            let local_entry = entry_data.per_rank[placed.rank].expect("a participating rank");
            // A failure aborted this device exactly once and dropped nothing published: the
            // recordings already made are in `scratch` and go with it.
            let recording =
                this.record_stage(per_rank_exe[placed.rank], local_entry, placed.local, &sends)?;
            scratch[placed.rank].push(recording);
        }
        for (rank, recordings) in scratch.into_iter().enumerate() {
            let Some(local_entry) = entry_data.per_rank[rank] else {
                continue;
            };
            let phases = recordings.len() as u64;
            parts[rank].publish_recordings(per_rank_exe[rank], local_entry, recordings)?;
            counters[rank].sessions += 1;
            counters[rank].phases += phases;
        }
        for support in &mut entry_data.support {
            let rank = devices
                .iter()
                .position(|&device| device == support.device)
                .expect("support is reported for the coordinator's own devices");
            support.actual.graph_instantiations = parts[rank]
                .native_counters()
                .graph_instantiations
                .saturating_sub(graphs_before[rank]);
        }
        entry_data.recorded = true;
        Ok(())
    }

    /// The ranks that hold stages of `entry`, in rank order.
    fn participants(&self, exe: ExecutableId, entry: EntryId) -> Result<Vec<usize>, ExecError> {
        Ok(self
            .entry(exe, entry)?
            .per_rank
            .iter()
            .enumerate()
            .filter_map(|(rank, local)| local.map(|_| rank))
            .collect())
    }

    /// Whatever fails after the first submission leaves some stages' state committed: every
    /// participating device's executable needs a complete reset, not just the one that failed.
    fn require_reset_everywhere(&mut self, exe: ExecutableId, ranks: &[usize]) {
        let Ok(executable) = self.executables.get(exe) else {
            return;
        };
        let per_rank = executable.per_rank.clone();
        for &rank in ranks {
            self.parts[rank].require_reset(per_rank[rank]);
        }
    }

    /// Submit every stage's recording, producer first, ordering and carrying each transfer by its
    /// route, and return what that cost the host: the replay calls, and the waits for the producers
    /// of host-staged transfers.
    fn submit(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        ranks: &[usize],
    ) -> Result<Enqueued, ExecError> {
        let Self {
            executables,
            parts,
            counters,
            ..
        } = self;
        let executable = executables.get_mut(exe)?;
        let per_rank_exe = executable.per_rank.clone();
        let entry_data = executable.entries.get_mut(entry)?;
        let per_rank = entry_data.per_rank.clone();
        let local = |rank: usize| per_rank[rank].expect("a participating rank");

        for &rank in ranks {
            parts[rank].begin_replays(per_rank_exe[rank])?;
        }
        // Every consumer device marks the point its already-enqueued work (this step's input writes,
        // an import buffer's zeroing) ends at, before any producer copies into it.
        for hop in &entry_data.hops {
            let Carry::Peer { ready, .. } = &hop.carry else {
                continue;
            };
            let rank = hop.to_rank;
            parts[rank].record_event(per_rank_exe[rank], &**ready)?;
            counters[rank].event_records += 1;
        }
        let mut replayed = ReplayTiming::default();
        let mut blocked = Duration::ZERO;
        for (global, placed) in entry_data.stages.iter().enumerate() {
            let rank = placed.rank;
            let exe = per_rank_exe[rank];
            // Producer first: this stage's device waits for the records of the stages it reads from
            // and for the readiness of the devices it copies into.
            for hop in &entry_data.hops {
                let Carry::Peer { event, ready } = &hop.carry else {
                    continue;
                };
                let waited = if hop.to_stage == global {
                    event
                } else if hop.from_stage == global {
                    ready
                } else {
                    continue;
                };
                parts[rank].wait_event(exe, &**waited)?;
                counters[rank].event_waits += 1;
            }
            // A host-staged value this stage reads is in staging since its producer completed.
            for hop in entry_data.hops.iter().filter(|hop| hop.to_stage == global) {
                if let Carry::HostStaged { staging } = &hop.carry {
                    parts[rank].write_import(exe, local(rank), hop.transfer_id, staging)?;
                }
            }
            replayed.accumulate(parts[rank].replay_stage(exe, local(rank), placed.local)?);
            let mut waited = false;
            for hop in entry_data
                .hops
                .iter_mut()
                .filter(|hop| hop.from_stage == global)
            {
                match &mut hop.carry {
                    Carry::Peer { event, .. } => {
                        parts[rank].record_event(exe, &**event)?;
                        counters[rank].event_records += 1;
                    }
                    // Read now: the device's later stages share the entry's arena.
                    Carry::HostStaged { staging } => {
                        if !waited {
                            blocked += parts[rank].host_wait(exe)?;
                            counters[rank].host_waits += 1;
                            waited = true;
                        }
                        parts[rank].read_export(exe, local(rank), hop.transfer_id, staging)?;
                    }
                }
            }
            counters[rank].launches += 1;
            counters[rank].dispatches +=
                parts[rank].stage_dispatches(per_rank_exe[rank], local(rank), placed.local)? as u64;
        }
        for hop in &entry_data.hops {
            let sent = &mut counters[hop.from_rank];
            sent.transfers += 1;
            sent.transfer_bytes += hop.bytes;
            sent.staged_bytes += hop.staging_bytes();
        }
        for &rank in ranks {
            parts[rank].count_replay(per_rank_exe[rank], local(rank))?;
        }
        entry_data.replays += 1;
        Ok(Enqueued {
            replay: replayed,
            waited: blocked,
        })
    }
}

impl StepLifecycle for Coordinator {
    /// Each device takes the inputs its own slots name; one no device names is unknown.
    fn bind_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        _late: &[SlotKey],
    ) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let per_rank = self.entry(exe, entry)?.per_rank.clone();
        let ranks = self.participants(exe, entry)?;

        let mut split: Vec<StepInputs<'_>> = ranks.iter().map(|_| StepInputs::new()).collect();
        for (key, value) in inputs.iter() {
            let mut taken = false;
            for (slot, &rank) in ranks.iter().enumerate() {
                let entry = per_rank[rank].expect("a participating rank");
                if self.parts[rank].takes_input(per_rank_exe[rank], entry, key)? {
                    split[slot].push(key.clone(), value.shape, value.view);
                    taken = true;
                }
            }
            if !taken {
                return Err(BindError::Unknown { key: key.clone() }.into());
            }
        }
        // A checked write map goes to every device that names its slot, still as the checked type.
        for (key, map) in inputs.write_maps() {
            let mut taken = false;
            for (slot, &rank) in ranks.iter().enumerate() {
                let entry = per_rank[rank].expect("a participating rank");
                if self.parts[rank].takes_input(per_rank_exe[rank], entry, key)? {
                    split[slot].push_write_map(key.clone(), map);
                    taken = true;
                }
            }
            if !taken {
                return Err(BindError::Unknown { key: key.clone() }.into());
            }
        }
        for (slot, &rank) in ranks.iter().enumerate() {
            let entry = per_rank[rank].expect("a participating rank");
            self.parts[rank].bind_inputs(per_rank_exe[rank], entry, &split[slot])?;
        }
        Ok(())
    }

    /// A multi-device program has no host sync point and no late point, so nothing is asked of
    /// `_sync` or `_late` between stages.
    fn enqueue_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        _sync: &mut dyn HostSync,
        _late: &mut dyn LateInputs,
    ) -> Result<Enqueued, ExecError> {
        if !self.entry(exe, entry)?.recorded {
            self.record(exe, entry)?;
        }
        let ranks = self.participants(exe, entry)?;
        let error = match self.submit(exe, entry, &ranks) {
            Ok(enqueued) => return Ok(enqueued),
            Err(error) => error,
        };
        self.require_reset_everywhere(exe, &ranks);
        // The stages already submitted may still be copying into a peer's buffers: no caller may
        // release anything before every device has finished them.
        if let Err(unproven) = self.quiesce_all() {
            tracing::warn!(error = %unproven, "a device did not finish after a failed multi-device step");
        }
        Err(error)
    }

    /// The one completion wait of the step, per device, in rank order. Every device is waited for even
    /// when one fails, so nothing is left in flight behind the error.
    fn complete_step(&mut self, exe: ExecutableId, entry: EntryId) -> Result<Duration, ExecError> {
        let ranks = self.participants(exe, entry)?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let per_rank = self.entry(exe, entry)?.per_rank.clone();
        let started = Instant::now();
        let mut first: Option<ExecError> = None;
        for &rank in &ranks {
            let local = per_rank[rank].expect("a participating rank");
            if let Err(error) = self.parts[rank].complete_entry(per_rank_exe[rank], local) {
                first.get_or_insert(error);
            }
        }
        let waited = started.elapsed();
        let Some(error) = first else {
            return Ok(waited);
        };
        // Every rank replayed its stages and committed state, whatever the failure was.
        self.require_reset_everywhere(exe, &ranks);
        Err(error)
    }

    /// Each device is asked once for what it measured of the step; its measurement numbers the
    /// dispatches of its own stages in replay order, and each stage takes its window of them. A device
    /// that ran one stage keeps its whole measurement, span included, for that stage.
    fn measure_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<StepMeasurement, ExecError> {
        let ranks = self.participants(exe, entry)?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let entry_data = self.entry(exe, entry)?;
        let mut measured: Vec<DeviceTime> = vec![DeviceTime::Unknown; self.parts.len()];
        for &rank in &ranks {
            measured[rank] = self.parts[rank].device_time();
        }
        let mut stage_counts = vec![0usize; self.parts.len()];
        for placed in &entry_data.stages {
            stage_counts[placed.rank] += 1;
        }
        let mut next_dispatch = vec![0usize; self.parts.len()];
        let mut stage_times = Vec::with_capacity(entry_data.stages.len());
        for placed in &entry_data.stages {
            let rank = placed.rank;
            let local = entry_data.per_rank[rank].expect("a participating rank");
            let dispatches =
                self.parts[rank].stage_dispatches(per_rank_exe[rank], local, placed.local)?;
            let time = if stage_counts[rank] == 1 {
                measured[rank].clone()
            } else {
                measured[rank].window(next_dispatch[rank], dispatches)
            };
            next_dispatch[rank] += dispatches;
            stage_times.push((rank, dispatches, time));
        }
        let stages = stage_times
            .iter()
            .zip(0u32..)
            .map(|((rank, _, time), stage)| StageTiming {
                stage,
                device: self.devices[*rank].0,
                time: coverage_of(time),
            })
            .collect();
        let span = match ranks.as_slice() {
            [only] => match &measured[*only] {
                DeviceTime::Measured(device) => device.device_span,
                DeviceTime::Unknown => None,
            },
            _ => None,
        };
        Ok(StepMeasurement {
            time: program_order(&stage_times, span),
            stages,
        })
    }

    fn record_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        host: HostTiming,
        measured: &StepMeasurement,
    ) -> Result<(), ExecError> {
        let Self {
            executables,
            parts,
            timer,
            ..
        } = self;
        let executable = executables.get(exe)?;
        let entry_data = executable.entries.get(entry)?;
        timer.record(entry.raw(), host, measured, || {
            let mut names = Vec::new();
            for placed in &entry_data.stages {
                let local = entry_data.per_rank[placed.rank].expect("a participating rank");
                names.extend(parts[placed.rank].stage_dispatch_names(
                    executable.per_rank[placed.rank],
                    local,
                    placed.local,
                )?);
            }
            Ok(names)
        })
    }
}

/// The step's device time over its stages (`(rank, dispatch count, time)` in program order): the
/// dispatches renumbered in program order and their summed duration, when every stage was measured.
/// `span` is the one device's, for a step on one device; clocks of two devices do not compare, so a
/// step over several has none.
fn program_order(stages: &[(usize, usize, DeviceTime)], span: Option<Duration>) -> DeviceTime {
    let mut sum = Some(Duration::ZERO);
    let mut dispatches = Vec::new();
    let mut first = 0;
    for (_, count, time) in stages {
        let DeviceTime::Measured(measured) = time else {
            return DeviceTime::Unknown;
        };
        sum = sum
            .zip(measured.sum_of_dispatch_durations)
            .map(|(total, one)| total + one);
        dispatches.extend(measured.dispatches.iter().map(|d| DispatchDeviceTime {
            index: first + d.index,
            duration: d.duration,
        }));
        first += count;
    }
    DeviceTime::Measured(MeasuredDeviceTime {
        sum_of_dispatch_durations: sum,
        device_span: span,
        dispatches,
    })
}

impl Drop for Coordinator {
    /// Every device is waited for before anything is freed: a recording on one device may still be
    /// writing a buffer, or waiting on an event, that another device owns, and the fields' own drops
    /// would free it without waiting for the writer.
    fn drop(&mut self) {
        let mut unproven = None;
        for part in &mut self.parts {
            match part.quiesce() {
                // A kernel fault is raised by a wait that completed.
                Ok(()) | Err(ExecError::Fault { .. }) => {}
                Err(error) => {
                    unproven.get_or_insert(error);
                }
            }
        }
        if let Some(error) = unproven {
            tracing::error!(
                %error,
                "a device could not be proven finished: the coordinator's devices, buffers and events \
                 are leaked rather than freed under it"
            );
            std::mem::forget(std::mem::replace(&mut self.executables, Table::new()));
            std::mem::forget(std::mem::take(&mut self.parts));
        }
    }
}

impl OutputSource for Coordinator {
    fn read_output(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        let exe = self.executable(exe)?.per_rank[rank];
        self.parts[rank].read_output(exe, local, out)
    }

    fn output_bytes(&self, exe: ExecutableId, entry: EntryId) -> Result<usize, ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        self.parts[rank].output_bytes(self.executable(exe)?.per_rank[rank], local)
    }

    fn output_host(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(poot_tensor::DType, Vec<usize>), ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        self.parts[rank].output_host(self.executable(exe)?.per_rank[rank], local)
    }
}

impl Coordinator {
    /// The rank and engine-local entry that hold the program's final output.
    fn output_of(&self, exe: ExecutableId, entry: EntryId) -> Result<(usize, EntryId), ExecError> {
        let entry = self.entry(exe, entry)?;
        let rank = entry.output_rank;
        Ok((
            rank,
            entry.per_rank[rank].expect("the output rank holds the entry"),
        ))
    }
}

/// Live bytes of transfer staging (the role import buffers are charged to) on a part's device.
fn staging_bytes(part: &dyn Part) -> u64 {
    part.memory()
        .into_iter()
        .filter(|(role, _)| *role == BufferRole::Staging)
        .map(|(_, snapshot)| snapshot.live_bytes)
        .sum()
}
