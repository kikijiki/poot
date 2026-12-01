//! The captured coordinator: one [`Executor`] over several devices (target architecture section 4).
//!
//! A [`Coordinator`] drives one [`Engine`] per device of its target set and runs the multi-device
//! [`StagedProgram`] `compile_staged` produces: each device loads its own stages, a boundary value that
//! crosses devices is a [`Transfer`](poot_graph_plan::staged::Transfer), and a step is the stages'
//! recordings replayed in stage order. A step runs the one step lifecycle (`crate::step`), so it
//! publishes the same timing an engine's does, with each stage's device time on its own device's clock.
//! Nothing here interprets a graph: binding, the exact export/import ABI, state commit and faults are
//! the engine's shared stage walk, and the coordinator adds only what sits *between* stages.
//!
//! A stage's recording is one scoped transaction, exactly the engine's: `begin`, the stage's own
//! dispatches and state commit, `finish`. The coordinator adds one thing inside that transaction (the
//! engine's `StageSeams`): for each transfer out of the stage, a peer copy of the exported value into
//! the consumer device's import buffer, after the last dispatch. Ordering between devices is by event
//! at replay: right after a stage's recording is replayed its device records the stage's events, and
//! right before a consumer's recording is replayed its device waits for them, so every wait names the
//! record enqueued for the same step, producer first. A device may therefore hold several recordings of
//! one entry (rank 0, rank 1, rank 0 again); the entry still has one recording session per device, and
//! a warm step creates nothing.
//!
//! The step's one host wait is the completion at the end: every device is synchronized once, in rank
//! order, after every stage has been enqueued. There is no host sync between stages (a pooled program
//! with sync points is refused; `compile_staged` already refuses to pool across devices).
//!
//! Admission is complete before any device work: the stage and device placement, the directed routes (a
//! route that would need host staging is refused, there is no fallback), and a conservative bound of the
//! support allocations against each device's free memory.
//!
//! A stage's recording on one device may write a buffer, or wait for an event, that another device
//! owns, so nothing is released before every device is proven finished. A step that fails part way
//! through its enqueue waits for every device before it returns, and so does dropping the coordinator.

mod group;

use poot_runtime_common::BufferRole;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use poot_graph_ir::SlotKey;
use poot_graph_plan::multi_device::TopologyError;
use poot_graph_plan::{
    multi_device::topology::DeviceId, staged::StageId, staged::StagedProgram, staged::TargetSet,
    staged::TensorParallel, staged::TransferId,
};
use poot_profile::{HostTiming, ReplayTiming, StageTiming};
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;

use crate::device::{
    Collectives, Device, DeviceTime, DispatchDeviceTime, MeasuredDeviceTime, NativeCounters,
};
use crate::engine::{Engine, EntryPart, Outgoing, StageSeams, device_error};
use crate::error::{BindError, ChainError, DeviceLoadError, ExecError};
use crate::handle::Table;
use crate::step::{StepLifecycle, StepMeasurement, StepTimer, coverage_of, run_step};
use crate::{
    ChainFeed, ChainOutputs, ChainStep, DeviceMemory, DeviceTimingUnmeasured, EntryId,
    ExecutableId, Executor, ExecutorStats, HostSync, LateInputs, NoLate, OutputSource, StageStats,
    StateScope, StepInputs, StepOutputs, TimingOptions,
};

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
    /// The device refused to open the directed route a transfer needs.
    #[error("route {from:?} -> {to:?} is not available: {source}")]
    Route {
        /// The sending device.
        from: DeviceId,
        /// The receiving device.
        to: DeviceId,
        /// The device's own refusal.
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// An entry's recording support does not fit in the device's free memory.
    #[error(
        "device {device:?}: recording support is bounded at {need} bytes and only {free} are free"
    )]
    SupportBound {
        /// The device that cannot hold the support allocations.
        device: DeviceId,
        /// The conservative byte bound of the entry's support allocations.
        need: u64,
        /// Free device memory the runtime reported.
        free: u64,
    },
    /// The device cannot report how much memory is free, so the entry's support allocations cannot be
    /// bounded: an unknown budget is refused, never read as unlimited.
    #[error(
        "device {device:?} cannot report its free memory, so recording support cannot be bounded"
    )]
    UnknownFreeMemory {
        /// The device that cannot report its free memory.
        device: DeviceId,
    },
    /// The coordinator was asked to retain detail over a device that measures no device time.
    #[error(transparent)]
    DeviceTimingUnmeasured(#[from] DeviceTimingUnmeasured),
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
    /// Peer copies this device issued as the sender.
    pub transfers: u64,
    /// Events the coordinator recorded on this device, over all steps.
    pub event_records: u64,
    /// Events the coordinator made this device wait for, over all steps.
    pub event_waits: u64,
    #[cfg(any(test, feature = "test-support"))]
    /// The device runtime's own counters of what it created and launched.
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

/// What preparing one entry on one device is planned to allocate beyond the engine's own buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupportPlan {
    /// Bytes of the import buffers the device's incoming transfers write: exact.
    pub import_bytes: u64,
    /// Events the device's outgoing transfers publish: exact.
    pub events: u64,
    /// Recordings (native graphs) the device holds for the entry: exact.
    pub graphs: u64,
    /// The conservative total: `import_bytes` plus the device's per-event and per-graph bounds.
    pub bound_bytes: u64,
}

/// What preparing one entry on one device actually allocated, by the device's own counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupportActual {
    /// Live bytes of transfer staging the device's memory counters gained while the entry loaded.
    pub import_bytes: u64,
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
    /// What the device's own counters recorded while the entry loaded and recorded.
    pub actual: SupportActual,
}

/// Where a stage of the program runs: its device's rank, and its position among that rank's stages.
struct Placed {
    rank: usize,
    local: usize,
}

/// One boundary value crossing devices: the global stage indices it connects, its transfer, and the
/// two events that order it. `ready` is the consumer device's: recorded at the start of each step, after
/// everything already enqueued for that device (input writes, an allocation's zeroing, the previous
/// step), and waited for by the producer's device before it replays the stage whose copy writes the
/// import buffer. `event` is the producer device's: recorded right after the producing stage replays,
/// waited for by the consumer's device before it replays the consuming stage.
struct Hop<D: Collectives> {
    transfer_id: TransferId,
    from_stage: usize,
    to_stage: usize,
    from_rank: usize,
    to_rank: usize,
    event: D::Event,
    ready: D::Event,
}

struct Entry<D: Collectives> {
    /// The entry on each rank that has stages of it.
    per_rank: Vec<Option<EntryId>>,
    stages: Vec<Placed>,
    hops: Vec<Hop<D>>,
    /// The rank of the program's final stage: the entry's output lives there.
    output_rank: usize,
    recorded: bool,
    replays: u64,
    support: Vec<DeviceSupport>,
}

struct Executable<D: Collectives> {
    /// The executable on each rank's engine.
    per_rank: Vec<ExecutableId>,
    entries: Table<EntryId, Entry<D>>,
}

/// One [`Executor`] over several devices, each driven by its own [`Engine`].
pub struct Coordinator<D: Device + Collectives> {
    // Field order is drop order: the entries (and the events they own) drop before the engines
    // that own the devices.
    executables: Table<ExecutableId, Executable<D>>,
    engines: Vec<Engine<D>>,
    devices: Vec<DeviceId>,
    counters: Vec<DeviceCounters>,
    /// The timing of the coordinator's steps; its engines record none of their own.
    timer: StepTimer,
}

impl<D: Device + Collectives> Coordinator<D> {
    /// This planning coordinator planning for devices whose compile facts `devices` holds
    /// ([`Engine::planning_for`], POOT-1505).
    #[must_use]
    pub fn planning_for(mut self, devices: &poot_graph_plan::DeviceOptions) -> Self {
        for (&id, engine) in self.devices.iter().zip(&mut self.engines) {
            engine.plan_for(devices.of(id));
        }
        self
    }

    /// A coordinator over `devices`, one engine each, in rank order, with counters-only timing.
    pub fn new(devices: Vec<(DeviceId, D)>) -> Result<Self, CoordinatorError> {
        Self::with_timing(devices, TimingOptions::default())
    }

    /// [`Self::new`] retaining the step timing `timing` asks for ([`Engine::with_timing`] on one
    /// device): detail needs every device to measure its own time
    /// ([`CoordinatorError::DeviceTimingUnmeasured`]).
    pub fn with_timing(
        devices: Vec<(DeviceId, D)>,
        timing: TimingOptions,
    ) -> Result<Self, CoordinatorError> {
        if devices.is_empty() {
            return Err(CoordinatorError::NoDevices);
        }
        for (_, device) in &devices {
            timing.admit(device)?;
        }
        TargetSet::new(
            devices
                .iter()
                .map(|(id, device)| (*id, device.target(), device.memory_topology()))
                .collect(),
        )?;
        let ids: Vec<DeviceId> = devices.iter().map(|(id, _)| *id).collect();
        let counters = ids
            .iter()
            .map(|&device| DeviceCounters {
                device,
                sessions: 0,
                phases: 0,
                launches: 0,
                dispatches: 0,
                transfers: 0,
                event_records: 0,
                event_waits: 0,
                #[cfg(any(test, feature = "test-support"))]
                native: NativeCounters::default(),
            })
            .collect();
        // The ranks of a group share a target, which labels the timing snapshot.
        let target = devices[0].1.target().id();
        let engines = devices
            .into_iter()
            .map(|(id, device)| Engine::new(device).on_device(id))
            .collect();
        Ok(Self {
            executables: Table::new(),
            engines,
            devices: ids,
            counters,
            timer: StepTimer::new(target, timing),
        })
    }

    /// The independent counters of what each device did: sessions, recordings, launches, dispatches,
    /// transfers, and the device runtime's native counts.
    pub fn counters(&self) -> CoordinatorCounters {
        CoordinatorCounters {
            devices: self
                .counters
                .iter()
                .zip(&self.engines)
                .map(|(counters, _engine)| DeviceCounters {
                    #[cfg(any(test, feature = "test-support"))]
                    native: _engine.device().native_counters(),
                    ..*counters
                })
                .collect(),
        }
    }

    /// What `entry` is planned to allocate on each device that holds a stage of it, beside what it
    /// actually allocated.
    pub fn support(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<Vec<DeviceSupport>, ExecError> {
        Ok(self.entry(exe, entry)?.support.clone())
    }

    /// Load one executable whose weights each device reads through its own map: engine `i` binds
    /// `maps[i]`. Nothing is uploaded here; a refusal unloads what the devices before it loaded.
    fn load_ranked(
        &mut self,
        store: Arc<WeightStore>,
        maps: Vec<Arc<WeightMap>>,
    ) -> Result<ExecutableId, ExecError> {
        self.check_usable()?;
        let mut per_rank: Vec<ExecutableId> = Vec::with_capacity(self.engines.len());
        for (engine, map) in self.engines.iter_mut().zip(maps) {
            match engine.load_weights(Arc::clone(&store), map) {
                Ok(exe) => per_rank.push(exe),
                Err(error) => {
                    for (engine, exe) in self.engines.iter_mut().zip(per_rank) {
                        let _ = engine.unload(exe);
                    }
                    return Err(error);
                }
            }
        }
        Ok(self.executables.insert(Executable {
            per_rank,
            entries: Table::new(),
        }))
    }

    fn rank_of(&self, device: DeviceId) -> Option<usize> {
        self.devices.iter().position(|&id| id == device)
    }

    fn check_usable(&self) -> Result<(), ExecError> {
        if self.engines.iter().any(Engine::is_poisoned) {
            return Err(ExecError::Poisoned);
        }
        Ok(())
    }

    fn executable(&self, exe: ExecutableId) -> Result<&Executable<D>, ExecError> {
        Ok(self.executables.get(exe)?)
    }

    fn entry(&self, exe: ExecutableId, entry: EntryId) -> Result<&Entry<D>, ExecError> {
        Ok(self.executable(exe)?.entries.get(entry)?)
    }

    /// Wait for every device to finish everything it was handed. Nothing another device's graph may
    /// still address is released before this has returned `Ok` for all of them.
    fn quiesce_all(&mut self) -> Result<(), ExecError> {
        let mut first = None;
        for engine in &mut self.engines {
            if let Err(error) = engine.quiesce() {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// Open the directed routes `program` needs and bound the support allocations, both before the
    /// first allocation of the entry.
    fn admit_resources(&mut self, plan: &Plan) -> Result<(), ExecError> {
        for &(from, to) in &plan.routes {
            let (sender, receiver) = pair_mut(&mut self.engines, from, to);
            sender
                .device_mut()
                .open_route(receiver.device())
                .map_err(|source| CoordinatorError::Route {
                    from: self.devices[from],
                    to: self.devices[to],
                    source: Box::new(source),
                })?;
        }
        for (rank, support) in plan.support.iter().enumerate() {
            let Some(free) = self.engines[rank].device().free_memory_bytes() else {
                return Err(CoordinatorError::UnknownFreeMemory {
                    device: self.devices[rank],
                }
                .into());
            };
            if support.bound_bytes > free {
                return Err(CoordinatorError::SupportBound {
                    device: self.devices[rank],
                    need: support.bound_bytes,
                    free,
                }
                .into());
            }
        }
        Ok(())
    }
}

impl<D: Device + Collectives> DeviceGroup for Coordinator<D> {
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
        let mut maps = Vec::with_capacity(self.engines.len());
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
        self.load_ranked(store, maps)
    }
}

/// One boundary transfer of a checked program: its id and the stage indices it joins.
#[derive(Clone, Copy)]
struct PlannedTransfer {
    transfer_id: TransferId,
    from_stage: usize,
    to_stage: usize,
}

/// The checked shape of one multi-device program on this coordinator's devices.
struct Plan {
    /// The rank of each stage, in stage order.
    ranks: Vec<usize>,
    /// Each transfer, in program order.
    transfers: Vec<PlannedTransfer>,
    /// The distinct directed routes the transfers use, as ranks.
    routes: Vec<(usize, usize)>,
    /// The planned support per rank.
    support: Vec<SupportPlan>,
}

impl<D: Device + Collectives> Coordinator<D> {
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
        let mut routes: Vec<(usize, usize)> = Vec::new();
        let mut support = vec![SupportPlan::default(); self.engines.len()];
        // A transfer joins two stages of the program on distinct devices, the producer first: the
        // one way a program is built makes it so.
        for transfer in program.transfers() {
            let (from, to) = (transfer.from.0 as usize, transfer.to.0 as usize);
            let route = (ranks[from], ranks[to]);
            if !routes.contains(&route) {
                routes.push(route);
            }
            support[ranks[to]].import_bytes += transfer.bytes;
            support[ranks[from]].events += 1;
            support[ranks[to]].events += 1;
            transfers.push(PlannedTransfer {
                transfer_id: transfer.transfer_id,
                from_stage: from,
                to_stage: to,
            });
        }
        for &rank in &ranks {
            support[rank].graphs += 1;
        }
        for (rank, plan) in support.iter_mut().enumerate() {
            let bound = self.engines[rank].device().support_bound();
            plan.bound_bytes = plan
                .import_bytes
                .saturating_add(plan.events.saturating_mul(bound.event_bytes))
                .saturating_add(plan.graphs.saturating_mul(bound.graph_bytes));
        }
        Ok(Plan {
            ranks,
            transfers,
            routes,
            support,
        })
    }
}

/// Two engines of the slice: the first mutably, the second shared.
fn pair_mut<D: Device>(
    engines: &mut [Engine<D>],
    first: usize,
    second: usize,
) -> (&mut Engine<D>, &Engine<D>) {
    debug_assert_ne!(first, second);
    if first < second {
        let (head, tail) = engines.split_at_mut(second);
        (&mut head[first], &tail[0])
    } else {
        let (head, tail) = engines.split_at_mut(first);
        (&mut tail[0], &head[second])
    }
}

/// The engines of the slice other than rank `rank`, shared, beside rank `rank` mutably.
struct Peers<'e, D: Device> {
    before: &'e [Engine<D>],
    after: &'e [Engine<D>],
}

impl<'e, D: Device> Peers<'e, D> {
    fn get(&self, rank: usize) -> &'e Engine<D> {
        if rank < self.before.len() {
            &self.before[rank]
        } else {
            &self.after[rank - self.before.len() - 1]
        }
    }
}

fn split_rank<D: Device>(engines: &mut [Engine<D>], rank: usize) -> (&mut Engine<D>, Peers<'_, D>) {
    let (before, rest) = engines.split_at_mut(rank);
    let (this, after) = rest
        .split_first_mut()
        .expect("a rank names one of the engines");
    (
        this,
        Peers {
            before: &*before,
            after: &*after,
        },
    )
}

/// The copies recorded after one stage's walk: each outgoing value into its consumer's import buffer.
struct PeerSeams<'a, D: Collectives> {
    sends: Vec<Handoff<'a, D>>,
}

struct Handoff<'a, D: Collectives> {
    transfer_id: TransferId,
    destination: &'a D::Buffer,
}

impl<D: Collectives> StageSeams<D> for PeerSeams<'_, D> {
    fn after_walk(&mut self, device: &mut D, outgoing: &[Outgoing<'_, D>]) -> Result<(), D::Error> {
        for send in &self.sends {
            let source = outgoing
                .iter()
                .find(|out| out.transfer_id == send.transfer_id)
                .expect("the engine loaded an outgoing value for every transfer of the stage");
            device.peer_copy(source.buffer, send.destination, source.bytes)?;
        }
        Ok(())
    }
}

impl<D: Device + Collectives> Executor for Coordinator<D> {
    fn target_set(&self) -> TargetSet {
        TargetSet::new(
            self.devices
                .iter()
                .zip(&self.engines)
                .map(|(&id, engine)| {
                    let device = engine.device();
                    (id, device.target(), device.memory_topology())
                })
                .collect(),
        )
        .expect("the devices were checked distinct at construction")
        // Every device here has collectives: the one source of a target set's peer copies.
        .with_peer_copies()
    }

    fn device_options(
        &self,
        limits: poot_graph_plan::CompileLimits,
    ) -> poot_graph_plan::DeviceOptions {
        self.devices
            .iter()
            .zip(&self.engines)
            .map(|(&id, engine)| {
                poot_graph_plan::DeviceOptions::single(id, engine.device_facts(limits))
            })
            .fold(
                poot_graph_plan::DeviceOptions::EMPTY,
                poot_graph_plan::DeviceOptions::union,
            )
    }

    fn device_memory(&self) -> Vec<DeviceMemory> {
        self.devices
            .iter()
            .zip(&self.engines)
            .map(|(&device, engine)| DeviceMemory {
                device,
                free_bytes: engine.device().free_memory_bytes(),
                live: engine.device().memory(),
            })
            .collect()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.engines
            .iter()
            .map(|engine| engine.device().free_memory_bytes())
            .try_fold(u64::MAX, |least, free| Some(least.min(free?)))
    }

    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
    ) -> Result<ExecutableId, ExecError> {
        let maps = vec![weights; self.engines.len()];
        self.load_ranked(store, maps)
    }

    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.check_usable()?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let plan = self.plan(program)?;
        self.admit_resources(&plan)?;

        // One event per transfer, owned by the sending device: created before any recording opens.
        let before: Vec<NativeCounters> = self
            .engines
            .iter()
            .map(|engine| engine.device().native_counters())
            .collect();
        let staging_before: Vec<u64> = self
            .engines
            .iter()
            .map(|engine| staging_bytes(engine.device()))
            .collect();
        let mut hops = Vec::with_capacity(plan.transfers.len());
        for &PlannedTransfer {
            transfer_id,
            from_stage,
            to_stage,
        } in &plan.transfers
        {
            let (from_rank, to_rank) = (plan.ranks[from_stage], plan.ranks[to_stage]);
            let mut create = |rank: usize| -> Result<D::Event, ExecError> {
                let engine = &mut self.engines[rank];
                let backend = engine.device().backend_name();
                engine
                    .device_mut()
                    .create_event()
                    .map_err(device_error(backend))
            };
            let event = create(from_rank)?;
            let ready = create(to_rank)?;
            hops.push(Hop::<D> {
                transfer_id,
                from_stage,
                to_stage,
                from_rank,
                to_rank,
                event,
                ready,
            });
        }

        // Each device loads its own stages; a refusal removes what the devices before it added.
        let mut per_rank: Vec<Option<EntryId>> = vec![None; self.engines.len()];
        let mut stages = Vec::with_capacity(plan.ranks.len());
        let mut local_counts = vec![0usize; self.engines.len()];
        for &rank in &plan.ranks {
            stages.push(Placed {
                rank,
                local: local_counts[rank],
            });
            local_counts[rank] += 1;
        }
        for rank in 0..self.engines.len() {
            if local_counts[rank] == 0 {
                continue;
            }
            let part = EntryPart {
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
            };
            match self.engines[rank].add_part(per_rank_exe[rank], &part) {
                Ok(entry) => per_rank[rank] = Some(entry),
                Err(error) => {
                    for (engine, (exe, entry)) in self
                        .engines
                        .iter_mut()
                        .zip(per_rank_exe.iter().zip(&per_rank))
                    {
                        if let Some(entry) = entry {
                            let _ = engine.remove_entry(*exe, *entry);
                        }
                    }
                    return Err(error);
                }
            }
        }

        // Every transfer's import must exist on its consumer's device, or the program would copy
        // into nothing.
        for hop in &hops {
            let entry = per_rank[hop.to_rank].expect("a transfer's consumer rank holds the entry");
            if let Err(error) = self.engines[hop.to_rank].import_buffer(
                per_rank_exe[hop.to_rank],
                entry,
                hop.transfer_id,
            ) {
                for (engine, (exe, entry)) in self
                    .engines
                    .iter_mut()
                    .zip(per_rank_exe.iter().zip(&per_rank))
                {
                    if let Some(entry) = entry {
                        let _ = engine.remove_entry(*exe, *entry);
                    }
                }
                return Err(error);
            }
        }

        let support = (0..self.engines.len())
            .filter(|&rank| local_counts[rank] > 0)
            .map(|rank| DeviceSupport {
                device: self.devices[rank],
                planned: plan.support[rank],
                actual: SupportActual {
                    import_bytes: staging_bytes(self.engines[rank].device())
                        .saturating_sub(staging_before[rank]),
                    events: self.engines[rank]
                        .device()
                        .native_counters()
                        .events
                        .saturating_sub(before[rank].events),
                    graph_instantiations: 0,
                },
            })
            .collect();
        let output_rank = *plan.ranks.last().expect("a program has a stage");
        Ok(self.executables.get_mut(exe)?.entries.insert(Entry {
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

    /// A coordinator orders one step's device work across devices by events within the step; it cannot order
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
        for (engine, exe) in self.engines.iter_mut().zip(per_rank) {
            engine.reset_state(exe, scope.clone())?;
        }
        Ok(())
    }

    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank = self.executable(exe)?.per_rank.clone();
        // A state lives on the devices whose stages carry it; the others do not hold it.
        let mut written = false;
        for (engine, exe) in self.engines.iter_mut().zip(per_rank) {
            match engine.write_state_range(exe, name, row, from, values) {
                Ok(()) => written = true,
                Err(ExecError::Bind(bind)) if matches!(*bind, BindError::UnknownState { .. }) => {}
                Err(error) => return Err(error),
            }
        }
        if written {
            Ok(())
        } else {
            Err(BindError::UnknownState {
                name: name.to_string(),
            }
            .into())
        }
    }

    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        self.check_usable()?;
        let per_rank_exe = self.executable(exe)?.per_rank.clone();
        let per_rank = self.entry(exe, entry)?.per_rank.clone();
        // A recording on one device may still be writing a buffer another device owns.
        self.quiesce_all()?;
        for (rank, engine) in self.engines.iter_mut().enumerate() {
            if let Some(entry) = per_rank[rank] {
                engine.remove_entry(per_rank_exe[rank], entry)?;
            }
        }
        self.executables.get_mut(exe)?.entries.remove(entry)?;
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        let mut memory: HashMap<BufferRole, crate::MemoryCounterSnapshot> = HashMap::new();
        let engine_stats: Vec<ExecutorStats> =
            self.engines.iter().map(|engine| engine.stats()).collect();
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
            stats.recordings += device.recordings;
            for &(role, snapshot) in &device.memory {
                let total = memory.entry(role).or_default();
                total.live_bytes += snapshot.live_bytes;
                total.peak_bytes += snapshot.peak_bytes;
                total.allocations += snapshot.allocations;
            }
        }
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
        for (engine, exe) in self.engines.iter_mut().zip(per_rank) {
            engine.unload(exe)?;
        }
        self.executables.remove(exe)?;
        Ok(())
    }
}

impl<D: Device + Collectives> Coordinator<D> {
    /// Record every stage of the entry, in stage order, each on its own device with its waits and
    /// sends around the walk; publish all recordings or none.
    fn record(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        let Self {
            executables,
            engines,
            counters,
            devices,
            ..
        } = self;
        let executable = executables.get_mut(exe)?;
        let per_rank_exe = &executable.per_rank;
        let entry_data = executable.entries.get_mut(entry)?;
        let graphs_before: Vec<u64> = engines
            .iter()
            .map(|engine| engine.device().native_counters().graph_instantiations)
            .collect();
        let mut scratch: Vec<Vec<D::Recording>> = engines.iter().map(|_| Vec::new()).collect();
        for (global, placed) in entry_data.stages.iter().enumerate() {
            let (this, peers) = split_rank(engines.as_mut_slice(), placed.rank);
            let mut sends = Vec::new();
            for hop in entry_data
                .hops
                .iter()
                .filter(|hop| hop.from_stage == global)
            {
                let consumer = entry_data.per_rank[hop.to_rank]
                    .expect("a transfer's consumer rank holds the entry");
                sends.push(Handoff {
                    transfer_id: hop.transfer_id,
                    destination: peers.get(hop.to_rank).import_buffer(
                        per_rank_exe[hop.to_rank],
                        consumer,
                        hop.transfer_id,
                    )?,
                });
            }
            let mut seams = PeerSeams::<D> { sends };
            let local_entry = entry_data.per_rank[placed.rank].expect("a participating rank");
            // A failure aborted this device exactly once and dropped nothing published: the
            // recordings already made are in `scratch` and go with it.
            let recording = this.record_stage(
                per_rank_exe[placed.rank],
                local_entry,
                placed.local,
                &mut seams,
            )?;
            scratch[placed.rank].push(recording);
        }
        for (rank, recordings) in scratch.into_iter().enumerate() {
            let Some(local_entry) = entry_data.per_rank[rank] else {
                continue;
            };
            let phases = recordings.len() as u64;
            engines[rank].publish_recordings(per_rank_exe[rank], local_entry, recordings)?;
            counters[rank].sessions += 1;
            counters[rank].phases += phases;
        }
        for support in &mut entry_data.support {
            let rank = devices
                .iter()
                .position(|&device| device == support.device)
                .expect("support is reported for the coordinator's own devices");
            support.actual.graph_instantiations = engines[rank]
                .device()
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
            self.engines[rank].require_reset(per_rank[rank]);
        }
    }

    /// Submit every stage's recording, producer first, and return what the replay calls cost the host.
    fn submit(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        ranks: &[usize],
    ) -> Result<ReplayTiming, ExecError> {
        let Self {
            executables,
            engines,
            counters,
            ..
        } = self;
        let executable = executables.get_mut(exe)?;
        let per_rank_exe = executable.per_rank.clone();
        let entry_data = executable.entries.get_mut(entry)?;
        let per_rank = entry_data.per_rank.clone();
        let local = |rank: usize| per_rank[rank].expect("a participating rank");

        for &rank in ranks {
            engines[rank].begin_replays(per_rank_exe[rank])?;
        }
        // Every consumer device marks the point its already-enqueued work (this step's input writes,
        // an import buffer's zeroing) ends at, before any producer copies into it.
        for hop in &entry_data.hops {
            let rank = hop.to_rank;
            engines[rank]
                .between_replays(per_rank_exe[rank], |device| device.record_event(&hop.ready))?;
            counters[rank].event_records += 1;
        }
        let mut replayed = ReplayTiming::default();
        for (global, placed) in entry_data.stages.iter().enumerate() {
            let rank = placed.rank;
            let exe = per_rank_exe[rank];
            // Producer first: this stage's device waits for the records of the stages it reads from
            // and for the readiness of the devices it copies into, replays, and then records the
            // events of the stages that read from it.
            let waits: Vec<&D::Event> = entry_data
                .hops
                .iter()
                .filter(|hop| hop.to_stage == global)
                .map(|hop| &hop.event)
                .chain(
                    entry_data
                        .hops
                        .iter()
                        .filter(|hop| hop.from_stage == global)
                        .map(|hop| &hop.ready),
                )
                .collect();
            for event in waits {
                engines[rank].between_replays(exe, |device| device.wait_event(event))?;
                counters[rank].event_waits += 1;
            }
            replayed.accumulate(engines[rank].replay_stage(exe, local(rank), placed.local)?);
            for hop in entry_data
                .hops
                .iter()
                .filter(|hop| hop.from_stage == global)
            {
                engines[rank].between_replays(exe, |device| device.record_event(&hop.event))?;
                counters[rank].event_records += 1;
            }
            counters[rank].launches += 1;
            counters[rank].dispatches +=
                engines[rank].stage_dispatches(per_rank_exe[rank], local(rank), placed.local)?
                    as u64;
        }
        for hop in &entry_data.hops {
            counters[hop.from_rank].transfers += 1;
        }
        for &rank in ranks {
            engines[rank].count_replay(per_rank_exe[rank], local(rank))?;
        }
        entry_data.replays += 1;
        Ok(replayed)
    }
}

impl<D: Device + Collectives> StepLifecycle for Coordinator<D> {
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
                if self.engines[rank].takes_input(per_rank_exe[rank], entry, key)? {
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
                if self.engines[rank].takes_input(per_rank_exe[rank], entry, key)? {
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
            self.engines[rank].bind_inputs(per_rank_exe[rank], entry, &split[slot])?;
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
    ) -> Result<ReplayTiming, ExecError> {
        if !self.entry(exe, entry)?.recorded {
            self.record(exe, entry)?;
        }
        let ranks = self.participants(exe, entry)?;
        let error = match self.submit(exe, entry, &ranks) {
            Ok(replayed) => return Ok(replayed),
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
            if let Err(error) = self.engines[rank].complete_entry(per_rank_exe[rank], local) {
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
        let mut measured: Vec<DeviceTime> = vec![DeviceTime::Unknown; self.engines.len()];
        for &rank in &ranks {
            measured[rank] = self.engines[rank].device().device_time();
        }
        let mut stage_counts = vec![0usize; self.engines.len()];
        for placed in &entry_data.stages {
            stage_counts[placed.rank] += 1;
        }
        let mut next_dispatch = vec![0usize; self.engines.len()];
        let mut stage_times = Vec::with_capacity(entry_data.stages.len());
        for placed in &entry_data.stages {
            let rank = placed.rank;
            let local = entry_data.per_rank[rank].expect("a participating rank");
            let dispatches =
                self.engines[rank].stage_dispatches(per_rank_exe[rank], local, placed.local)?;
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
            engines,
            timer,
            ..
        } = self;
        let executable = executables.get(exe)?;
        let entry_data = executable.entries.get(entry)?;
        timer.record(entry.raw(), host, measured, || {
            let mut names = Vec::new();
            for placed in &entry_data.stages {
                let local = entry_data.per_rank[placed.rank].expect("a participating rank");
                names.extend(engines[placed.rank].stage_dispatch_names(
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

impl<D: Device + Collectives> Drop for Coordinator<D> {
    /// Every device is waited for before anything is freed: a recording on one device may still be
    /// writing a buffer, or waiting on an event, that another device owns, and the fields' own drops
    /// would free it without waiting for the writer.
    fn drop(&mut self) {
        let mut unproven = None;
        for engine in &mut self.engines {
            match engine.quiesce() {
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
            std::mem::forget(std::mem::take(&mut self.engines));
        }
    }
}

impl<D: Device + Collectives> OutputSource for Coordinator<D> {
    fn read_output(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        let exe = self.executable(exe)?.per_rank[rank];
        self.engines[rank].read_output(exe, local, out)
    }

    fn output_bytes(&self, exe: ExecutableId, entry: EntryId) -> Result<usize, ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        self.engines[rank].output_bytes(self.executable(exe)?.per_rank[rank], local)
    }

    fn output_host(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(poot_tensor::DType, Vec<usize>), ExecError> {
        let (rank, local) = self.output_of(exe, entry)?;
        self.engines[rank].output_host(self.executable(exe)?.per_rank[rank], local)
    }
}

impl<D: Device + Collectives> Coordinator<D> {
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

/// Live bytes of transfer staging (the role import buffers are charged to) on `device`.
fn staging_bytes<D: Device>(device: &D) -> u64 {
    device
        .memory()
        .into_iter()
        .filter(|(role, _)| *role == BufferRole::Staging)
        .map(|(_, snapshot)| snapshot.live_bytes)
        .sum()
}
