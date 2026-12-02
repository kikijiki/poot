//! The staged program an executor loads: one or more [`Program`]s, each on one device, joined by
//! [`Link`]s that carry a boundary value from the stage that exports it to every stage that reads it.
//!
//! [`compile_staged`] builds one from a traced graph, and [`crate::handoff::compile_handoff`] from the graph
//! the planner builds to move state rows between two homes. Both end in the same steps 4 and 5.
//! [`compile_staged`] is a fixed step list with one module per step so the expert-pool and multi-device cards
//! own disjoint files:
//!
//! 1. `devices`: the partition names devices the target set contains; each stage has its device and
//!    target.
//! 2. `lora`: the whole-graph LoRA rewrite, applied once to the uncut graph.
//! 2b. `hosted`: every gather-only table leaves the graph ([`crate::passes::host_gather_tables`]); a gather
//!    whose ids the device computes adds one cut and one [`SyncPoint`] (the host copies the stored rows there).
//! 3. `pool`: the expert placement. Pooled experts rewrite each routed layer to read a resident pool
//!    and add one cut and one [`SyncPoint`] per routed selection (the host makes the selected experts
//!    resident there).
//!    A tensor-parallel partition shards the adapted graph instead: [`crate::shard`] gives every rank
//!    its share of the weights and the collectives between them, and the collectives are lowered to
//!    point-to-point exchanges between the ranks' stages before the cut (see `passes/sharding.rs`).
//! 4. cuts and stage extraction ([`split_stages`]): every crossing value becomes an export of its
//!    producer and a keyed input of each consumer. When the stages sit on distinct devices, each hop
//!    that crosses devices is a [`Transfer`], refused with [`Capability::PeerCopy`] before any stage is
//!    compiled when the two devices it crosses are not peers in the target set.
//! 5. per-stage [`crate::compile`] on the stage's own target, never with LoRA again, with each carried
//!    state in its device's home form where the partition states a [`ResidencyPlan`]; then the link and
//!    transfer schemas are checked. Across devices a weight must be one tensor wherever it is read, and the
//!    exact footprint of each memory domain is admitted against its budget.
//!
//! [`Capability::PeerCopy`]: crate::Capability::PeerCopy

use crate::handoff::HandoffError;
use crate::multi_device::exchange::staged_route;
use crate::passes::{CutSite, StageAssignment, StageSplit, split_stages};
use crate::passes::{HostedGather, HostedSite, IndexSource};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use poot_graph_ir::analysis::{NumericsProperty, Tier2Class};
use poot_graph_ir::{BoundaryId, Graph, SlotKey, TensorType, ValueId};
use poot_target::{BufferStorage, MemoryDomain, MemoryTopology};
use poot_weights::{WeightId, WeightMap};

use crate::compile::compile_in_homes;
pub use crate::multi_device::DeviceId;
use crate::multi_device::accounting::value_bytes;
use crate::multi_device::{
    AccountingError, ByteCategories, DomainKey, ResidencyPlan, Route, RouteCost, TopologyError,
};
use crate::passes::{GraphBudget, PoolError, PoolSite, ShardError, StageSplitError, expand_ranks};
use crate::{CompileError, CompileOptions, Program, Refusal, ShardRule, Target, shard};

mod cuts;
mod devices;
mod hosted;
mod lora;
mod pool;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_arena;
#[cfg(test)]
mod tests_hosted;
mod traffic;

pub(crate) use devices::Placement;
pub use devices::UnsupportedPartition;
pub use traffic::ReadTraffic;

/// One stage of a [`StagedProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageId(pub u32);

/// One host synchronization point inside a step (a program with no pooled experts has none).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SyncId(pub u32);

/// What the host does at a [`SyncPoint`] once it has read the exported values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyncAction {
    /// Make the routed selection's experts resident: the caller's [`crate::staged::SyncPoint`] handler
    /// decides which and writes the pool.
    RefillExperts(PoolSite),
    /// Copy the stored rows the exported ids name into the hosted gather's slots. The executor does it
    /// itself from its mapping of the checkpoint; no caller handler runs.
    GatherRows(HostedGather),
}

/// A host sync of a step: after stage `after` completes, the host reads `reads` (boundary values
/// that stage exported), does `action`, and only then the next stage runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncPoint {
    /// The sync's identity within the step.
    pub id: SyncId,
    /// The stage whose completion triggers the sync.
    pub after: StageId,
    /// The exported boundary values the host reads at the sync.
    pub reads: Vec<BoundaryId>,
    /// What the host does with them.
    pub action: SyncAction,
}

impl SyncPoint {
    /// The routed selection this point refills, or `None` when the point copies hosted gather rows.
    pub fn experts(&self) -> Option<&PoolSite> {
        match &self.action {
            SyncAction::RefillExperts(site) => Some(site),
            SyncAction::GatherRows(_) => None,
        }
    }
}

/// The devices an executor exposes, each with the target `compile` plans for and the memory topology its
/// runtime reported.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetSet {
    devices: Vec<(DeviceId, Target)>,
    /// The topology of `devices[i]`, in the same order; empty for [`Self::single`].
    topologies: Vec<MemoryTopology>,
    /// The peer group of `devices[i]`: devices of one group copy values to one another
    /// ([`Self::with_peer_group`]). `None` for a device that copies to none.
    peer_groups: Vec<Option<usize>>,
}

impl TargetSet {
    /// A target set of exactly one device. One device is its own home, so it carries no topology: nothing
    /// is shared with it or staged to it.
    pub fn single(device: DeviceId, target: Target) -> Self {
        Self {
            devices: vec![(device, target)],
            topologies: Vec::new(),
            peer_groups: vec![None],
        }
    }

    /// The devices `members` copy values to one another, so a stage cut between two of them can be carried;
    /// a copy between a member and any other device is not one of them. A device is in one group: naming it
    /// again moves it. The executor that can run such a copy is the one that states it: a coordinator
    /// groups the devices of one kind that has collectives (`poot_executor::Coordinator`). Whether one
    /// particular route is open is asked of the device when the program loads. A stage cut between two
    /// devices of no common group is refused with [`crate::Capability::PeerCopy`], and a staged handoff
    /// between them goes through host memory.
    #[must_use]
    pub fn with_peer_group(mut self, members: &[DeviceId]) -> Self {
        let group = self
            .peer_groups
            .iter()
            .flatten()
            .max()
            .map_or(0, |&last| last + 1);
        for ((id, _), slot) in self.devices.iter().zip(&mut self.peer_groups) {
            if members.contains(id) {
                *slot = Some(group);
            }
        }
        self
    }

    /// Whether the distinct devices `a` and `b` copy values to one another.
    pub fn peers(&self, a: DeviceId, b: DeviceId) -> bool {
        let group = |device| {
            let index = self.devices.iter().position(|&(id, _)| id == device)?;
            self.peer_groups[index]
        };
        a != b && group(a).is_some_and(|first| group(b) == Some(first))
    }

    /// Several devices, each with the target `compile` plans for it and its [`MemoryTopology`].
    pub fn new(devices: Vec<(DeviceId, Target, MemoryTopology)>) -> Result<Self, TopologyError> {
        for (index, (device, ..)) in devices.iter().enumerate() {
            if devices[..index].iter().any(|(seen, ..)| seen == device) {
                return Err(TopologyError::DuplicateDevice(*device));
            }
        }
        let peer_groups = vec![None; devices.len()];
        let (devices, topologies) = devices
            .into_iter()
            .map(|(device, target, topology)| ((device, target), topology))
            .unzip();
        Ok(Self {
            devices,
            topologies,
            peer_groups,
        })
    }

    /// Every device with its target, in the order the set was built.
    pub fn devices(&self) -> &[(DeviceId, Target)] {
        &self.devices
    }

    /// The memory topology of `device`. `None` for a device not in the set and for the lone device of
    /// [`Self::single`].
    pub fn topology(&self, device: DeviceId) -> Option<MemoryTopology> {
        let index = self.devices.iter().position(|(id, _)| *id == device)?;
        self.topologies.get(index).copied()
    }

    /// The memory `device` allocates from: one key for every `Host` device, one per `Local` device. The lone
    /// device of [`Self::single`] shares its memory with no other, so its key is its own. `None` for a device
    /// not in the set.
    pub fn domain_key(&self, device: DeviceId) -> Option<DomainKey> {
        self.devices.iter().find(|(id, _)| *id == device)?;
        Some(
            match self.topology(device).map(|topology| topology.domain) {
                Some(MemoryDomain::Host) => DomainKey::Host,
                Some(MemoryDomain::Local) | None => DomainKey::Device(device),
            },
        )
    }
}

/// Where routed experts live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertPlacement {
    /// Every routed expert table stays resident; nothing is paged.
    AllResident,
    /// Every routed expert table is paged through a pool of `slots_per_layer` rows per selection:
    /// the experts each step needs are made resident at a [`SyncPoint`] before they are read.
    Pooled {
        /// Rows of the pool for each routed selection.
        slots_per_layer: usize,
    },
}

/// Which devices the stages run on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DevicePlacement {
    /// One stage on one device.
    Single(DeviceId),
    /// A layer pipeline: stage `i` runs on `devices[i]`, cut after each of `after_layers`. Stages on
    /// distinct devices exchange their boundary values as [`Transfer`]s.
    Pipeline {
        /// Layers after which the graph is cut.
        after_layers: Vec<usize>,
        /// The device of each stage, in stage order.
        devices: Vec<DeviceId>,
    },
    /// Tensor parallelism: every device is one rank of the group and runs every layer over its share
    /// of the weights, which `rule` assigns by the roles `weights` names. Ranks exchange what a
    /// collective carries as [`Transfer`]s.
    Tensor {
        /// How weights are divided over the ranks.
        rule: ShardRule,
        /// The device of each rank, in rank order.
        devices: Vec<DeviceId>,
        /// The weight map the rule assigns shares from, by role.
        weights: Arc<WeightMap>,
    },
}

/// How a graph is cut into stages. Stated by the caller; no `Default` (ADR-0104).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    /// Where routed experts live.
    pub experts: ExpertPlacement,
    /// How the stages are placed on devices.
    pub devices: DevicePlacement,
    /// Where the carried states live. A plan ([`crate::multi_device::plan_residency`]) is for a program whose
    /// stages all run on one device ([`DevicePlacement::Single`]) of the several that each hold every state:
    /// each compile stores each state as the plan's home on its device does. `None`: no two devices hold one
    /// state, so each has the one home on the device that uses it, in that device's own choice of form. That
    /// is the whole residency of a one-device executable, and of a pipeline or a tensor-parallel group, whose
    /// stages each hold their own layers' states or their own rank's share.
    pub residency: Option<Arc<ResidencyPlan>>,
}

/// One boundary value crossing from the stage that exports it to a stage that reads it. The value
/// travels in the producer's buffer: the consumer binds it with no copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    /// The boundary value's name: its id in the uncut graph.
    pub id: BoundaryId,
    /// The value's dtype and shape.
    pub aval: TensorType,
    /// The stage that exports the value.
    pub from: StageId,
    /// The stage that reads it.
    pub to: StageId,
}

/// The identity of one [`Transfer`] of a program: its position in [`StagedProgram::transfers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TransferId(pub u32);

/// One boundary value crossing devices, the only thing the coordinator moves between them: a copy,
/// over [`Transfer::route`], of the producer stage's export into the consumer stage's import, from the
/// producer's device
/// to the consumer's ([`StagedProgram::stages`] says which). Unlike a [`Link`], the consumer does not
/// bind the producer's buffer: the transfer moves `bytes` of the exported value's planned storage into the
/// consumer device's own buffer. A value read by two later stages is two transfers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transfer {
    /// The boundary value's name: its id in the uncut graph.
    pub id: BoundaryId,
    /// The value's dtype and shape.
    pub aval: TensorType,
    /// The stage that exports the value.
    pub from: StageId,
    /// The stage that reads it, on another device.
    pub to: StageId,
    /// This transfer's identity.
    pub transfer_id: TransferId,
    /// The producer program's value that holds the boundary.
    pub export: ValueId,
    /// The consumer program's input the boundary binds.
    pub import: ValueId,
    /// The storage both sides agreed on.
    pub storage: BufferStorage,
    /// The bytes the transfer moves: the exported value's planned storage, not its logical size.
    pub bytes: u64,
    /// The way the bytes travel from the producer's device to the consumer's: what the executor admits and
    /// runs.
    pub route: Route,
    /// What each hop of that way costs between those two devices.
    pub cost: RouteCost,
}

/// How a tensor-parallel program divides the weights: rank `r` is `devices[r]` and reads each weight
/// of `shares` cut to its `r`-th equal part of the named axis of the weight's mapped logical shape
/// ([`WeightMap::rank_view`] builds that view); every other weight is read whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorParallel {
    /// The device of each rank, in rank order.
    pub devices: Vec<DeviceId>,
    /// Each weight the rank views cut, with the axis of its mapped logical shape that is divided.
    pub shares: Vec<(WeightId, usize)>,
}

/// A graph compiled into stages, each placed on one device, joined by [`Link`]s on one device and by
/// [`Transfer`]s between devices.
#[derive(Debug)]
pub struct StagedProgram {
    stages: Vec<(StageId, DeviceId, Program)>,
    links: Vec<Link>,
    transfers: Vec<Transfer>,
    footprints: Vec<(DomainKey, ByteCategories)>,
    sync_points: Vec<SyncPoint>,
    /// Every gather-only table the program hosts: the rows each step copies from the checkpoint mapping,
    /// at bind time or at one of `sync_points`.
    hosted: Vec<HostedGather>,
    /// The stage after which the host binds the late inputs of the stages that follow it, when the
    /// compile was asked for the cut ([`CompileOptions::late`]) and the program is otherwise one stage on
    /// one device. `None` binds every input before the first stage.
    late: Option<StageId>,
    tensor: Option<TensorParallel>,
    /// What the transforms that cut the graph into stages (the tensor-parallel shard, the expert pool) did
    /// to its arithmetic, which no stage's own program sees.
    transform: NumericsProperty,
}

impl StagedProgram {
    /// One stage on one device, no links.
    pub fn single(program: Program, device: DeviceId) -> Self {
        Self {
            stages: vec![(StageId(0), device, program)],
            links: Vec::new(),
            transfers: Vec::new(),
            footprints: Vec::new(),
            sync_points: Vec::new(),
            hosted: Vec::new(),
            late: None,
            tensor: None,
            transform: NumericsProperty::Exact,
        }
    }

    /// The tier-2 comparison class this staged program publishes: the loosest of its stages' classes and of
    /// the class of the transforms that cut it (a tensor-parallel shard sums the ranks' partials in a
    /// different order than one device does), since the output a caller reads is the product of all of
    /// them. An output compared within this class's [`Tier2Class::tolerance`] is within every stage's own.
    pub fn numerics_class(&self) -> Tier2Class {
        self.stages
            .iter()
            .map(|(_, _, program)| program.numerics_class())
            .max()
            .unwrap_or(Tier2Class::BitExact)
            .max(self.transform.tier2_class())
    }

    /// Every stage with its device and program, in stage order.
    pub fn stages(&self) -> impl Iterator<Item = (StageId, DeviceId, &Program)> {
        self.stages.iter().map(|(s, d, p)| (*s, *d, p))
    }

    /// Take the program apart into its stages and links. With [`Self::from_parts`] this is how the
    /// executor's load-time invariant rows build programs `compile_staged` would never produce
    /// (ADR-0113: gated, no production caller).
    #[cfg(feature = "test-support")]
    pub fn into_parts(self) -> StagedParts {
        StagedParts {
            stages: self.stages,
            links: self.links,
            sync_points: self.sync_points,
            hosted: self.hosted,
        }
    }

    /// Assemble a staged program from parts without any of `compile_staged`'s checks. Test-only, see
    /// [`Self::into_parts`].
    #[cfg(feature = "test-support")]
    pub fn from_parts(parts: StagedParts) -> Self {
        Self {
            stages: parts.stages,
            links: parts.links,
            transfers: Vec::new(),
            footprints: Vec::new(),
            sync_points: parts.sync_points,
            hosted: parts.hosted,
            late: None,
            tensor: None,
            transform: NumericsProperty::Exact,
        }
    }

    /// Every boundary value a consumer on the producer's device reads, and the stage pair it crosses, in
    /// producing order.
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Every boundary value that crosses devices, in producing order; the coordinator builds one hop per transfer. Together with [`Self::links`] it
    /// binds every stage's boundary input exactly once.
    pub fn transfers(&self) -> &[Transfer] {
        &self.transfers
    }

    /// What each memory domain holds, by category, when the stages sit on distinct devices; empty on one
    /// device. The footprint admission checked against each domain's budget at plan time; the plan tests read it back.
    pub fn footprints(&self) -> &[(DomainKey, ByteCategories)] {
        &self.footprints
    }

    /// What one entry of this program allocates for itself on each device that has a stage of it, beside
    /// the weights and carried states it shares with other entries: computed constants, dispatch metadata,
    /// input slots, preserved outputs, the activation arena and the boundary buffers transfers deliver. An
    /// executor that holds several entries sums these over them.
    pub fn entry_footprints(&self) -> BTreeMap<DeviceId, ByteCategories> {
        devices::entry_footprints(&self.stages, &self.transfers, &self.links)
    }

    /// What one step of this program reads from weights and carried state, from the planned storage of
    /// each value a dispatch reads (the roofline numerator; see [`ReadTraffic`]).
    pub fn read_traffic(&self) -> ReadTraffic {
        traffic::staged_traffic(self.stages.iter().map(|(_, _, program)| program))
    }

    /// How the weights are divided over the ranks, for a tensor-parallel program.
    pub fn tensor(&self) -> Option<&TensorParallel> {
        self.tensor.as_ref()
    }

    /// The step's host sync points, in stage order (empty unless experts are pooled or a hosted gather's
    /// ids are computed on the device).
    pub fn sync_points(&self) -> &[SyncPoint] {
        &self.sync_points
    }

    /// The gather-only tables the program hosts, each with the rows a step copies from the checkpoint.
    pub fn hosted(&self) -> &[HostedGather] {
        &self.hosted
    }

    /// Whether a step of this program needs the host between its stages or before its first: a hosted
    /// gather copies rows from the checkpoint mapping, so no run of steps can stay on the device
    /// (`Executor::step_chain` refuses such a program, and a driver does not offer one).
    pub fn host_fed(&self) -> bool {
        !self.hosted.is_empty() || !self.sync_points.is_empty() || self.late.is_some()
    }

    /// Whether a step of this program takes an input for `key`: a slot one of its stages declares, or the
    /// step input a hosted gather reads its ids from. A stage split keeps only the inputs a stage uses, so a
    /// slot of the traced graph that no stage reads is not one a step binds.
    pub fn takes_input(&self, key: &SlotKey) -> bool {
        self.hosted
            .iter()
            .any(|site| matches!(&site.index, IndexSource::Step(step) if step == key))
            || self.stages.iter().any(|(_, _, program)| {
                let graph = program.graph();
                graph
                    .slots()
                    .iter()
                    .any(|&(id, _)| graph.meta(id).slot_key() == Some(key))
            })
    }

    /// The stage after which the host binds the late inputs of the stages that follow it: they run on the
    /// device while the host builds those inputs. `None`: every input is bound before the first stage.
    pub fn late_after(&self) -> Option<StageId> {
        self.late
    }
}

/// A [`StagedProgram`] taken apart: see [`StagedProgram::into_parts`].
#[cfg(feature = "test-support")]
#[derive(Debug)]
pub struct StagedParts {
    /// Every stage with its device and program.
    pub stages: Vec<(StageId, DeviceId, Program)>,
    /// The links between stages on one device.
    pub links: Vec<Link>,
    /// The host sync points of a step.
    pub sync_points: Vec<SyncPoint>,
    /// The hosted gather sites of the program.
    pub hosted: Vec<HostedGather>,
}

/// The representation of one side of a link: what [`StagedCompileError::LinkSchema`] compares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundarySchema {
    /// The boundary value's dtype and shape.
    pub aval: TensorType,
    /// The storage the stage compiled the value into.
    pub storage: BufferStorage,
}

/// Why [`compile_staged`] produced no staged program.
#[derive(Debug, thiserror::Error)]
pub enum StagedCompileError {
    /// The LoRA rewrite or a stage's own compile failed.
    #[error(transparent)]
    Compile(#[from] CompileError),
    /// The expert pool pass refused the graph.
    #[error(transparent)]
    Pool(#[from] PoolError),
    /// Hosting a gather-only table produced a graph the edit check refused: a defect of the pass, never of
    /// the input.
    #[error(transparent)]
    Hosted(Box<poot_graph_ir::EditError>),
    /// The sharding pass refused the graph.
    #[error(transparent)]
    Shard(#[from] ShardError),
    /// Cutting the graph into stages failed.
    #[error(transparent)]
    Split(Box<StageSplitError>),
    /// The partition names a device the target set does not contain.
    #[error("partition names device {0:?}, which the target set does not contain")]
    UnknownDevice(DeviceId),
    /// A pipeline partition names a device count that is not its stage count.
    #[error(
        "a pipeline cut after {cuts} layer(s) has {stages} stage(s) but names {devices} device(s)"
    )]
    DeviceCount {
        /// Number of layer cuts.
        cuts: usize,
        /// Number of stages those cuts make.
        stages: usize,
        /// Number of devices the partition names.
        devices: usize,
    },
    /// The partition is a combination the compiler does not support.
    #[error("unsupported partition: {0:?}")]
    Unsupported(UnsupportedPartition),
    /// The target set cannot carry a stage cut: the value the refused equation produces crosses devices
    /// and the set's devices copy no values to one another. Raised before any stage is compiled.
    #[error(transparent)]
    Refused(Box<Refusal>),
    /// Stages on distinct devices bind one weight key to different tensors, so no one weight can be
    /// placed on those devices.
    #[error(
        "weight {key} is read as two different tensors by the stages: {first:?} and {second:?}"
    )]
    WeightTypeConflict {
        /// The weight's store key.
        key: String,
        /// The type the first reading stage binds.
        first: Box<TensorType>,
        /// The type a later stage binds.
        second: Box<TensorType>,
    },
    /// A memory domain's footprint does not fit its memory, or a device's its budget.
    #[error(transparent)]
    Capacity(AccountingError),
    /// A planned residency gives a state a stage reads or commits no home on the stage's device.
    #[error("the residency plan gives state {state} no home on device {device:?}")]
    NoStateHome {
        /// The state's name.
        state: String,
        /// The stage's device.
        device: DeviceId,
    },
    /// The device reported no memory budget.
    #[error("device {0:?} has no measured memory budget, so its footprint cannot be admitted")]
    UnknownBudget(DeviceId),
    /// A boundary's two sides compiled to different representations.
    #[error(
        "boundary {id:?} is compiled to a different representation by stage {from:?} than stage \
         {to:?} reads: {producer:?} vs {consumer:?}"
    )]
    LinkSchema {
        /// The boundary value's name.
        id: BoundaryId,
        /// The stage that exports it.
        from: StageId,
        /// The stage that reads it.
        to: StageId,
        /// The producer's representation.
        producer: Box<BoundarySchema>,
        /// The consumer's representation.
        consumer: Box<BoundarySchema>,
    },
    /// A stage's compiled program no longer holds a boundary value.
    #[error("stage {stage:?} lost the program value of boundary {id:?} in compilation")]
    BoundaryLost {
        /// The boundary value's name.
        id: BoundaryId,
        /// The stage that lost it.
        stage: StageId,
    },
    /// Why [`crate::handoff::compile_handoff`] refused to build a program.
    #[error(transparent)]
    Handoff(Box<HandoffError>),
    /// A boundary is, after planning, a view of a carried-state input the stage commits: a later
    /// stage would read the committed value, not the one the uncut graph reads.
    #[error(
        "boundary {id:?} of stage {stage:?} is a view of carried-state input {state}, which the \
         stage commits"
    )]
    BoundaryAliasesState {
        /// The boundary value's name.
        id: BoundaryId,
        /// The stage that exports it.
        stage: StageId,
        /// The carried-state input the boundary views.
        state: poot_graph_ir::ValueId,
    },
}

impl From<StageSplitError> for StagedCompileError {
    fn from(error: StageSplitError) -> Self {
        Self::Split(Box::new(error))
    }
}

impl From<HandoffError> for StagedCompileError {
    fn from(error: HandoffError) -> Self {
        Self::Handoff(Box::new(error))
    }
}

/// The whole graph as the stages are cut from it, and what a compile of any part of it takes.
pub(crate) struct Uncut<'g> {
    /// The adapted graph with its gather-only tables hosted.
    pub(crate) graph: Cow<'g, Graph>,
    /// The hosted gather sites.
    sites: Vec<HostedSite>,
    /// The caller's options with the LoRA rewrite already applied, so no stage takes it again.
    pub(crate) stage_options: CompileOptions,
}

/// Steps 2 and 2b of [`compile_staged`]: the whole-graph rewrites every compile of the graph starts from.
pub(crate) fn uncut_graph<'g>(
    g: &'g Graph,
    options: &CompileOptions,
) -> Result<Uncut<'g>, StagedCompileError> {
    let adapted = lora::apply(g, options)?;
    let hosted = hosted::apply(adapted, &options.aliases)?;
    let stage_options = CompileOptions {
        lora: None,
        ..options.clone()
    };
    Ok(Uncut {
        graph: hosted.graph,
        sites: hosted.sites,
        stage_options,
    })
}

/// Compile one stage's graph for its device, its carried states in the homes a planned `residency` gives
/// that device.
fn compile_stage(
    graph: &Graph,
    placed: &devices::StagePlacement,
    residency: Option<&ResidencyPlan>,
    options: &CompileOptions,
) -> Result<Program, StagedCompileError> {
    let homes = residency
        .map(|plan| plan.stage_homes(graph, placed.device))
        .transpose()?;
    Ok(compile_in_homes(
        graph,
        &placed.target,
        &options.for_device(placed.device),
        homes.as_ref(),
    )?)
}

/// Compile `g` for the partition's devices: the fixed step list in the module doc.
pub fn compile_staged(
    g: &Graph,
    targets: &TargetSet,
    partition: &Partition,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let mut placement = devices::resolve(targets, partition)?;
    if matches!(partition.experts, ExpertPlacement::Pooled { .. }) && placement.spans_devices() {
        return Err(StagedCompileError::Unsupported(
            UnsupportedPartition::PooledAcrossDevices,
        ));
    }
    // A planned residency gives each device the whole of every state: a pipeline stage holds its own layers'
    // states and a tensor rank its own share, which no two devices may share.
    let residency = partition.residency.as_deref();
    if residency.is_some() && !matches!(partition.devices, DevicePlacement::Single(_)) {
        return Err(StagedCompileError::Unsupported(
            UnsupportedPartition::PlannedResidencyOverDividedState,
        ));
    }
    let Uncut {
        graph: adapted,
        sites,
        stage_options,
    } = uncut_graph(g, options)?;
    // A device-computed index is read at a sync of one device, as a pooled selection's ids are.
    if sites.iter().any(|site| site.device_index.is_some())
        && (placement.spans_devices()
            || matches!(partition.devices, DevicePlacement::Tensor { .. }))
    {
        return Err(StagedCompileError::Unsupported(
            UnsupportedPartition::HostedIndexAcrossDevices,
        ));
    }
    let budget = GraphBudget::of(&options.limits);

    // A tensor-parallel group is sharded after the adapter rewrite and before any cut: each rank's
    // equations become its own stages, in segments between the collectives.
    let (placed, tensor, rank_cuts) = match &partition.devices {
        DevicePlacement::Tensor {
            rule,
            devices,
            weights,
        } => {
            let world = u32::try_from(devices.len())
                .ok()
                .and_then(std::num::NonZeroU32::new)
                .expect("a placement names at least one device");
            let sharded = shard(&adapted, weights, *rule, world)?;
            let ranked = expand_ranks(&sharded)?;
            let numerics = sharded.numerics();
            let rank_devices = placement.stages.clone();
            placement.stages = ranked
                .stage_ranks
                .iter()
                .map(|&rank| rank_devices[rank])
                .collect();
            let tensor = TensorParallel {
                devices: devices.clone(),
                shares: sharded.weights,
            };
            let placed = pool::Placed {
                graph: Cow::Owned(ranked.graph),
                sites: Vec::new(),
                numerics,
            };
            (placed, Some(tensor), Some(ranked.cuts))
        }
        _ => (
            pool::apply(adapted, partition.experts, &budget)?,
            None,
            None,
        ),
    };
    let transform = placed.numerics;
    let adapted = placed.graph;
    // Where each device-indexed gather site is cut: right before the first equation that reads its rows, in the
    // graph the stages are cut from. Every site with a device index has a reader, or it would not be hosted.
    let mut gather_cuts: Vec<(usize, usize)> = Vec::new();
    for (site, hosted_site) in sites.iter().enumerate() {
        if hosted_site.device_index.is_some() {
            let position = hosted::cut_before_first_reader(&adapted, hosted_site)
                .expect("a hosted gather's rows are read by an equation");
            gather_cuts.push((site, position));
        }
    }
    let hosted_gathers: Vec<HostedGather> = sites.iter().map(|site| site.gather.clone()).collect();

    let uncut = match &rank_cuts {
        Some(cuts) => cuts.is_empty(),
        None => {
            placement.after_layers.is_empty() && placed.sites.is_empty() && gather_cuts.is_empty()
        }
    };
    // The late-input cut (POOT-1268) splits a program that is otherwise one stage on one device: a program
    // that is cut already, or that spans devices, binds its late inputs with the rest.
    let late_site = match options.late {
        Some(boundary) if uncut && rank_cuts.is_none() && !placement.spans_devices() => {
            late_position(&adapted, boundary)
        }
        _ => None,
    };
    if uncut && late_site.is_none() {
        let only = &placement.stages[0];
        let mut program = StagedProgram::single(
            compile_stage(&adapted, only, residency, &stage_options)?,
            only.device,
        );
        program.tensor = tensor;
        program.transform = transform;
        program.hosted = hosted_gathers;
        return Ok(program);
    }

    // Pooled cuts and layer cuts are both equation positions of the pooled graph; a layer-only
    // pipeline keeps cutting by layer.
    let (cut_sites, cuts) = if let Some(rank_cuts) = &rank_cuts {
        (
            rank_cuts.iter().map(|&at| CutSite::Before(at)).collect(),
            Vec::new(),
        )
    } else if placed.sites.is_empty() && gather_cuts.is_empty() {
        let sites: Vec<CutSite> = placement
            .after_layers
            .iter()
            .map(|&layer| CutSite::AfterLayer(layer))
            .collect();
        (sites, Vec::new())
    } else {
        let positions: Vec<usize> = gather_cuts.iter().map(|&(_, position)| position).collect();
        let cuts = cuts::cuts(&adapted, &placement.after_layers, &placed.sites, &positions)?;
        let sites = cuts
            .iter()
            .map(|cut| CutSite::Before(cut.position))
            .collect();
        (sites, cuts)
    };
    let mut cut_sites = cut_sites;
    cut_sites.extend(late_site.map(CutSite::Before));
    let split = split_stages(
        &adapted,
        &StageAssignment::from_sites(&adapted, &cut_sites)?,
    )?;
    // A pool's sync cuts add stages on the one device the program runs on.
    placement.extend_to(split.stages.len());
    devices::admit_peer_copies(&adapted, &split.boundaries, &placement, targets)?;
    let program = compile_split(&split, &placement, targets, residency, &stage_options)?;

    // One sync per pooled selection and per device-indexed gather, after the stage that computes its ids. The
    // ids must be a value that stage exports, or the host would have nothing to read.
    let mut sync_points = Vec::with_capacity(placed.sites.len() + gather_cuts.len());
    for (stage, cut) in cuts.iter().enumerate() {
        let from = StageId(stage as u32);
        for sync in &cut.syncs {
            let (ids, action) = match *sync {
                cuts::CutSync::Experts(site) => {
                    let site = placed.sites[site].0.clone();
                    (site.ids, SyncAction::RefillExperts(site))
                }
                cuts::CutSync::Gather(index) => {
                    let gather = hosted_gathers[gather_cuts[index].0].clone();
                    let IndexSource::Device(ids) = gather.index else {
                        unreachable!("a gather cut is a device-computed index")
                    };
                    (ids, SyncAction::GatherRows(gather))
                }
            };
            if !program.stages[stage].2.exports().any(|e| e.id == ids) {
                return Err(StagedCompileError::BoundaryLost {
                    id: ids,
                    stage: from,
                });
            }
            sync_points.push(SyncPoint {
                id: SyncId(sync_points.len() as u32),
                after: from,
                reads: vec![ids],
                action,
            });
        }
    }
    Ok(StagedProgram {
        sync_points,
        hosted: hosted_gathers,
        late: late_site.map(|_| StageId(0)),
        tensor,
        transform,
        ..program
    })
}

/// Step 5 over a graph already cut: compile each stage of `split` on its device of `placement`, each carried
/// state in its home form where `residency` is planned, join the stages by links and transfers, and across
/// devices admit each memory domain's footprint. The program has no sync point, hosted gather, late cut or
/// shard; a caller that has one adds it.
///
/// Whether the target set's devices can carry the values that cross them is the caller's check: a staged
/// handoff may go through host memory, which a stage cut of a model may not.
pub(crate) fn compile_split(
    split: &StageSplit,
    placement: &Placement,
    targets: &TargetSet,
    residency: Option<&ResidencyPlan>,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let mut stages = Vec::with_capacity(split.stages.len());
    for (index, (stage, placed)) in split.stages.iter().zip(&placement.stages).enumerate() {
        let program = compile_stage(&stage.graph, placed, residency, options)?;
        stages.push((StageId(index as u32), placed.device, program));
    }

    for (index, (stage, _, program)) in stages.iter().enumerate() {
        debug_assert_eq!(stage.0 as usize, index);
        if let Some((id, state)) = program.export_aliasing_state() {
            return Err(StagedCompileError::BoundaryAliasesState {
                id,
                stage: *stage,
                state,
            });
        }
    }

    // Each boundary's schema is the producer's planned storage of the exported value; a hop is a link
    // when both stages share a device and a transfer when they do not.
    let mut links = Vec::new();
    let mut transfers: Vec<Transfer> = Vec::new();
    for boundary in &split.boundaries {
        let from = StageId(boundary.producing_stage as u32);
        for &consumer in &boundary.consuming_stages {
            let to = StageId(consumer as u32);
            let sides = check_link(
                boundary.id,
                (from, &stages[boundary.producing_stage].2),
                (to, &stages[consumer].2),
            )?;
            let (producer, reader) = (stages[boundary.producing_stage].1, stages[consumer].1);
            if producer == reader {
                links.push(Link {
                    id: boundary.id,
                    aval: boundary.aval.clone(),
                    from,
                    to,
                });
                continue;
            }
            let (route, cost) = staged_route(targets, producer, reader);
            transfers.push(Transfer {
                id: boundary.id,
                aval: boundary.aval.clone(),
                from,
                to,
                transfer_id: TransferId(transfers.len() as u32),
                export: sides.export,
                import: sides.import,
                storage: sides.storage,
                bytes: value_bytes(&sides.aval, sides.storage),
                route,
                cost,
            });
        }
    }

    let mut footprints = Vec::new();
    if placement.spans_devices() {
        let stage_graphs: Vec<&Graph> = split.stages.iter().map(|stage| &stage.graph).collect();
        devices::check_shared_weights(&stage_graphs)?;
        let per_device = devices::device_footprints(&stages, &transfers, &links);
        let domains = devices::domain_footprints(targets, &per_device);
        devices::admit_domains(targets, placement, &domains, &per_device)?;
        footprints = domains.into_iter().collect();
    }

    Ok(StagedProgram {
        stages,
        links,
        transfers,
        footprints,
        sync_points: Vec::new(),
        hosted: Vec::new(),
        late: None,
        tensor: None,
        transform: NumericsProperty::Exact,
    })
}

/// The equation position right after the one that produces the exported value `boundary` names: where
/// the late-input cut falls. `None` when the graph exports no such value or nothing follows it.
fn late_position(g: &Graph, boundary: BoundaryId) -> Option<usize> {
    let value = g.exports().find(|export| export.id == boundary)?.value;
    let at = g.eqns().iter().position(|eqn| eqn.out == value)?;
    (at + 1 < g.eqns().len()).then_some(at + 1)
}

/// One boundary as both programs compiled it: the producer's export, the consumer's import and the
/// storage the two agreed on.
struct LinkSides {
    export: ValueId,
    import: ValueId,
    aval: TensorType,
    storage: BufferStorage,
}

/// The two sides of one link, as each program compiled them, must agree on logical dtype and shape
/// and on the exact storage (so bytes and logical extent follow). An equal byte count is not a
/// representation: a mismatch is refused here, before any executor allocates.
fn check_link(
    id: BoundaryId,
    (from, producer): (StageId, &Program),
    (to, consumer): (StageId, &Program),
) -> Result<LinkSides, StagedCompileError> {
    let exported = producer
        .exports()
        .find(|export| export.id == id)
        .ok_or(StagedCompileError::BoundaryLost { id, stage: from })?
        .value;
    let input = consumer
        .boundary_input(id)
        .ok_or(StagedCompileError::BoundaryLost { id, stage: to })?;
    let schema = |program: &Program, value| BoundarySchema {
        aval: program.graph().aval(value).clone(),
        storage: program.storage().storage(value).buffer_storage(),
    };
    let (producer_side, consumer_side) = (schema(producer, exported), schema(consumer, input));
    if producer_side != consumer_side {
        return Err(StagedCompileError::LinkSchema {
            id,
            from,
            to,
            producer: Box::new(producer_side),
            consumer: Box::new(consumer_side),
        });
    }
    Ok(LinkSides {
        export: exported,
        import: input,
        aval: producer_side.aval,
        storage: producer_side.storage,
    })
}
