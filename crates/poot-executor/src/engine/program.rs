//! What loading leaves behind: executables, their entries and stages, and where each value lives.

use crate::binder::{self, BoundSlot, HostedTable, LocalBuffer, WeightBinder};
use crate::device::{Device, LaunchKind};
use crate::engine::residency::ResidentWeight;
use crate::error::ExecError;
use crate::handle::Table;
use crate::hosted_residency::{HostedPopulation, ResolvedHostedResidency};
use crate::{ChainFeed, EntryId, SiteIdentity, TableIdentity};
use poot_graph_ir::{BoundaryId, SlotKey, StateRole, TensorType};
use poot_graph_plan::IndexSource;
use poot_graph_plan::multi_device::ResidencyPlan;
use poot_graph_plan::staged::{StageId, SyncPoint, TransferId};
use poot_target::BufferStorage;
use poot_tensor::DType;
use std::sync::Arc;

/// Where a value's buffer lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loc {
    /// An ad hoc buffer this entry owns outright: a metadata buffer, or the `preserve_output`
    /// snapshot (Card 547b: never arena-shared - each is sized and used exactly once per entry).
    Local(LocalBuffer),
    /// An arena slot (Card 547b): the typed view at this index of `Entry::arena` (POOT-1450), one per
    /// arena buffer and storage, through which every value [`Program::buffer_plan`](poot_graph_plan::Program::buffer_plan) assigned to the slot
    /// of that storage is bound. The view's capacity may exceed this particular value's own logical size;
    /// a dispatch using it carries its own element count separately (`LoadedStep`'s `(Loc, usize)` pairs),
    /// never reads the buffer's capacity.
    Arena(usize),
    Weight(usize),
    State(usize),
    /// An executable-resident pool table or map ([`Loaded::resident`]), written by a host sync.
    Resident(usize),
}

/// The device copy that carries the token one chained step picked into the next step's token slot,
/// recorded once per `(from, to, feed)` tuple.
pub(super) struct ChainLink<D: Device> {
    pub(super) from: EntryId,
    pub(super) to: EntryId,
    pub(super) feed: ChainFeed,
    pub(super) recording: D::Recording,
}

pub(super) struct Loaded<D: Device> {
    // Field order is drop order: the chain links and the entries, whose recordings address the weights,
    // state and resident buffers below, drop first. A recording owns what it addresses
    // ([`Device::Recording`]), so this order is what a device that records raw addresses relies on, not a
    // second owner.
    pub(super) links: Vec<ChainLink<D>>,
    pub(super) entries: Table<EntryId, Entry<D>>,
    pub(super) binder: WeightBinder,
    /// This executable's reference to each upload it binds, indexed by [`Loc::Weight`]: the
    /// uploads outlive every recording and pending release of this executable.
    pub(super) weights: Vec<Arc<ResidentWeight<D>>>,
    pub(super) state: Vec<StateBuffer<D>>,
    /// Pool tables and maps, one per canonical site table ([`ResidentKey`]), shared by every entry
    /// that pages the same stored bytes and filled by host syncs, never by a step's inputs.
    pub(super) resident: Vec<ResidentBuf<D>>,
    /// Set after a state-mutating failure; the next `step` refuses until `reset_state(All)` clears
    /// it (core review CR30).
    pub(super) needs_reset: bool,
    /// The residency plan a standalone engine loaded the executable with: every entry's states are its
    /// homes, allocated at load. A coordinator keeps its executables' plans itself and hands each engine
    /// the homes it holds.
    pub(super) residency: Option<Arc<ResidencyPlan>>,
    /// Distinct hosted-table byte ranges already evicted for this executable under `Stream` mode, so
    /// multi-entry preparation on one executable evicts each range once.
    pub(super) evicted_hosted: HostedPopulation,
}

impl<D: Device> Loaded<D> {
    /// An executable over `binder`'s weights that holds nothing yet.
    pub(super) fn new(binder: WeightBinder) -> Self {
        Self {
            residency: None,
            links: Vec::new(),
            entries: Table::new(),
            binder,
            weights: Vec::new(),
            state: Vec::new(),
            resident: Vec::new(),
            needs_reset: false,
            evicted_hosted: HostedPopulation::default(),
        }
    }
}

/// What one resident buffer is, for finding it again from another entry: a table by the stored bytes
/// it pages and its lane and height, a map by the identity of the site it serves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ResidentKey {
    Table(TableIdentity),
    Map(SiteIdentity),
}

pub(super) enum ResidentKind {
    /// `pool_rows` rows of `row_bytes` each, refilled from `writer`'s stored experts.
    Table {
        name: String,
        experts: usize,
        pool_rows: usize,
        row_bytes: usize,
        /// `None` on a device that only sizes weights.
        writer: Option<binder::WeightWriter>,
    },
    /// The site's `[E]` map in its planned lane.
    Map {
        key: SlotKey,
        experts: usize,
        storage: BufferStorage,
    },
}

pub(super) struct ResidentBuf<D: Device> {
    pub(super) key: ResidentKey,
    pub(super) kind: ResidentKind,
    pub(super) buffer: D::Buffer,
    /// The buffer's native device-element count a dispatch reading it publishes.
    pub(super) elems: usize,
    /// The allocation's bytes: what a complete reset zeroes.
    pub(super) bytes: usize,
}

pub(super) struct StateBuffer<D: Device> {
    pub(super) name: String,
    pub(super) aval: TensorType,
    /// The role every graph that declares this state traced it with: whether the leading axis is
    /// a row axis [`StateScope::Row`](crate::StateScope::Row) addresses.
    pub(super) role: StateRole,
    /// The range every word of an I32 state lies in, which the host's writes are checked against (a block
    /// table's block ids); `None` for a state that declares none.
    pub(super) range: Option<poot_graph_ir::IndexRange>,
    pub(super) storage: BufferStorage,
    pub(super) bytes: usize,
    /// This state buffer's native device-element count (Card 547b): never arena-shared, so always
    /// the exact length a dispatch reading it should publish.
    pub(super) elems: usize,
    pub(super) buffer: D::Buffer,
    /// Whether another device addresses this allocation too (an exported or imported home): every
    /// recording that binds it acquires it first and publishes it after writing it.
    pub(super) shared: bool,
}

/// The device buffer a transfer writes: a local buffer of the entry, sized to the boundary's
/// planned storage, that the consuming stage reads in place of the producer's buffer.
pub(super) struct ImportBuffer {
    pub(super) transfer_id: TransferId,
    pub(super) buffer: LocalBuffer,
}

/// A value a transfer carries away: the producing stage (an index into the entry's stages), where the
/// value lives, and the bytes the transfer moves.
pub(super) struct OutgoingLoad {
    pub(super) transfer_id: TransferId,
    pub(super) stage: usize,
    pub(super) loc: Loc,
    pub(super) bytes: usize,
}

pub(super) struct Entry<D: Device> {
    // Field order is drop order: the recordings drop before the buffers they reference.
    pub(super) stages: Vec<StageRun<D>>,
    /// Steps replayed (one per `step`, whatever the stage count).
    pub(super) replays: u64,
    /// Buffers shared by every stage of the entry: a stage binds a boundary to the producing stage's
    /// buffer by index, so no link copies. Index-aligned with [`Loc::Local`].
    pub(super) locals: Vec<D::Buffer>,
    /// The typed views of the entry's arena buffers (POOT-1450), index-aligned with [`Loc::Arena`]: every
    /// value in the arena is bound through the view of its buffer as the value's own storage.
    pub(super) arena: Vec<D::Buffer>,
    /// The entry's arena buffers as allocated (POOT-1433: shared by every stage), held for their
    /// lifetime; never bound directly.
    pub(super) _arena_slots: Vec<D::Buffer>,
    pub(super) slots: Vec<BoundSlot>,
    /// Which of [`Self::slots`] the step being bound has a value for: sized at load and reused, so
    /// binding a step's inputs allocates nothing.
    pub(super) slot_bound: Vec<bool>,
    /// The [`HOSTED_ROWS`](poot_graph_plan::HOSTED_ROWS) buffers of the entry's hosted gathers, filled by the engine from the checkpoint
    /// mapping, never supplied by the caller.
    pub(super) hosted_slots: Vec<HostedSlot>,
    /// Concrete hosted-table residency mode (`Resident` vs `Stream`) resolved when this entry loaded.
    pub(super) hosted_mode: ResolvedHostedResidency,
    /// The hosted gather sites the entry runs: each copies the stored rows its ids name into its slots, at
    /// bind time or at a host sync.
    pub(super) hosted: Vec<EntryHosted>,
    /// Where the final stage's primary output is read from: its pre-commit snapshot when the output
    /// aliases a commit destination, else the output itself.
    pub(super) output: Loc,
    pub(super) output_bytes: usize,
    /// The primary output as a host tensor: its dtype lane (`None` when the planned lane is not a
    /// dense natural-width one, e.g. a packed or mirrored output) and declared shape.
    pub(super) output_host: Option<(DType, Vec<usize>)>,
    /// One per stage, checked after the step's single completion wait.
    pub(super) validations: Vec<ValidationLoad>,
    /// The host syncs of a step, in stage order (empty unless experts are pooled).
    pub(super) syncs: Vec<EntrySync>,
    /// The index of the stage after which a step binds its late inputs, `None` to bind them first.
    pub(super) late_after: Option<usize>,
    /// Every value the entry exports, with the lane it was planned in.
    pub(super) exports: Vec<ExportBuf>,
    pub(super) imports: Vec<ImportBuffer>,
    pub(super) outgoing: Vec<OutgoingLoad>,
}

/// A value an entry exports: where it lives and the lane it was planned in.
pub(super) struct ExportBuf {
    pub(super) id: BoundaryId,
    pub(super) loc: Loc,
    pub(super) elems: usize,
    pub(super) storage: BufferStorage,
}

/// One host sync of an entry, resolved to the executable's resident buffers.
pub(super) struct EntrySync {
    /// The stage that must complete before the host is called.
    pub(super) after: usize,
    pub(super) point: SyncPoint,
    /// Each value the point reads: its id, where it lives and its element count.
    pub(super) reads: Vec<(BoundaryId, Loc, usize)>,
    pub(super) kind: SyncKind,
}

/// What an entry's sync resolved to.
pub(super) enum SyncKind {
    /// A routed selection's expert refill, decided by the caller's [`HostSync`](crate::HostSync).
    Experts {
        identity: SiteIdentity,
        /// Device bytes of one row of each of the site's tables.
        row_bytes: Vec<usize>,
        /// The site's tables and map in [`Loaded::resident`](crate::engine::program::Loaded::resident), in [`PoolSite::weights`](poot_graph_plan::PoolSite::weights) order.
        tables: Vec<usize>,
        map: usize,
    },
    /// A hosted gather whose ids the device computed: the engine copies the rows itself. The site is an
    /// index into [`Entry::hosted`].
    Gather { site: usize },
}

/// One stage of an entry: its own recording over the entry's shared buffers.
pub(super) struct StageRun<D: Device> {
    pub(super) id: StageId,
    pub(super) recording: Option<D::Recording>,
    pub(super) recordings: u64,
    pub(super) replays: u64,
    pub(super) steps: Vec<LoadedStep>,
    /// Inline state-commit copies sorted by `at_step` (`0..=steps.len()`), each recorded immediately
    /// after `at_step` dispatches of `steps`.
    pub(super) inline_commits: Vec<InlineCommit>,
    /// The shared homes the stage binds, as indices into [`Loaded::state`]: its recording starts by
    /// acquiring each.
    pub(super) acquires: Vec<usize>,
    /// Those of them the stage writes: its recording ends, after the commit, by publishing each.
    pub(super) publishes: Vec<usize>,
    /// Explicit two-phase commit copies, run after every step's dispatches.
    pub(super) commits: Vec<Commit>,
    /// This stage's primary output and, when it aliases a destination the commit copies overwrite,
    /// the snapshot taken before `commits`.
    pub(super) output: Loc,
    pub(super) preserve_output: Option<Loc>,
}

/// One carrier of a hosted table: where its stored rows come from, its planned lane, and its buffer (an index
/// into the entry's `locals`).
pub(super) struct HostedSlot {
    pub(super) key: SlotKey,
    pub(super) table: HostedTable,
    pub(super) storage: BufferStorage,
    pub(super) buffer: LocalBuffer,
    /// The buffer's native device-element count.
    pub(super) elems: usize,
}

/// One hosted gather site of an entry, resolved to the entry's buffers.
pub(super) struct EntryHosted {
    /// Where the ids come from: a step input read at bind time, or an export read at a host sync.
    pub(super) index: IndexSource,
    /// The ids one step gathers.
    pub(super) ids: usize,
    /// The site's carriers, in [`Entry::hosted_slots`], in role order.
    pub(super) slots: Vec<usize>,
    /// The table's name (its first carrier's) and the stored bytes of the whole table, which stay in the
    /// checkpoint mapping.
    pub(super) table: String,
    pub(super) table_bytes: u64,
}

/// The stored rows `ids` name of every carrier of hosted site `site`, each with the buffer it is written to.
/// Nothing is written here: the caller writes only after every carrier's rows were read and checked.
pub(super) fn gather_hosted<D: Device>(
    binder: &WeightBinder,
    entry: &Entry<D>,
    site: &EntryHosted,
    ids: &[i32],
) -> Result<Vec<(LocalBuffer, Vec<u8>)>, ExecError> {
    site.slots
        .iter()
        .map(|&slot| {
            let slot = &entry.hosted_slots[slot];
            let bytes = binder.gather_rows(&slot.table, ids, slot.storage, entry.hosted_mode)?;
            Ok((slot.buffer, bytes))
        })
        .collect()
}

/// The entry's validation packet sources, resolved to device locations (empty for a zero-lane
/// packet, which is checked the same way as any other: reading zero bytes).
pub(super) struct ValidationLoad {
    pub(super) layout: poot_graph_ir::ValidationPacketLayout,
    pub(super) sources: Vec<(Loc, usize)>, // (buffer location, lane_count)
}

/// Where a value's window of its buffer starts, in the two units that need it: the bytes a device binds it at
/// ([`Arg::offset`](crate::Arg::offset)) and the buffer's own native elements, which the extent check counts (`check_arg_lengths` in the recording transaction).
/// The planner's `bound` (`Plan::View`), converted once at load by the element width of the root's storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Offset {
    pub(super) bytes: u64,
    pub(super) elems: usize,
}

/// One argument of a recorded dispatch: where its buffer is, where in it the argument starts and its own logical
/// device-element count (Card 547b): the plan's own length, never the bound buffer's capacity (which an arena slot's
/// largest occupant may have sized larger than this particular operand).
#[derive(Clone, Copy, Debug)]
pub(super) struct Bound {
    pub(super) loc: Loc,
    pub(super) offset: Offset,
    pub(super) elems: usize,
}

impl Bound {
    /// A value that owns its buffer from the first byte.
    pub(super) fn whole((loc, elems): (Loc, usize)) -> Self {
        Self {
            loc,
            offset: Offset::default(),
            elems,
        }
    }
}

/// One state commit copy: the state's next value, which starts `src_offset` bytes into its buffer when the planner
/// made it a view of a larger value, onto the state's own buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct Commit {
    pub(super) src: Loc,
    pub(super) src_offset: u64,
    pub(super) dst: Loc,
}

/// An inline state-commit copy scheduled right after `at_step` dispatches of [`StageRun::steps`].
#[derive(Clone, Copy, Debug)]
pub(super) struct InlineCommit {
    pub(super) at_step: usize,
    pub(super) commit: Commit,
}

pub(super) struct LoadedStep {
    pub(super) kernel: usize,
    pub(super) inputs: Vec<Bound>,
    pub(super) output: Bound,
    pub(super) launch: LaunchKind,
    pub(super) work: u64,
    /// The originating equation's semantic report key (Card 552, R-552-2): the aggregation key for
    /// typed device-time buckets, never the planner's kernel `key` (two equations with the same
    /// `OpKind` planned to different kernel keys still land in one bucket; two different `OpKind`s
    /// that happen to plan to the same kernel key land in two).
    pub(super) kind_name: &'static str,
    /// The plan's display label, reported beside `kind_name` in the per-dispatch timing so
    /// device time can be read per kernel shape; never an aggregation key.
    pub(super) label: String,
}

/// The buffers a [`Loc`] indexes besides the entry's own: the executable's weights, carried state
/// and resident pool buffers.
pub(super) struct Held<'a, D: Device> {
    pub(super) weights: &'a [Arc<ResidentWeight<D>>],
    pub(super) state: &'a [StateBuffer<D>],
    pub(super) resident: &'a [ResidentBuf<D>],
}

impl<'a, D: Device> Held<'a, D> {
    pub(super) fn of(loaded: &'a Loaded<D>) -> Self {
        Self {
            weights: &loaded.weights,
            state: &loaded.state,
            resident: &loaded.resident,
        }
    }

    /// Only an entry's own buffers (a stage being loaded has no executable buffers in hand).
    pub(super) fn none() -> Self {
        Self {
            weights: &[],
            state: &[],
            resident: &[],
        }
    }
}

pub(super) fn resolve<'a, D: Device>(
    loc: Loc,
    locals: &'a [D::Buffer],
    arena: &'a [D::Buffer],
    held: &Held<'a, D>,
) -> &'a D::Buffer {
    match loc {
        Loc::Local(i) => i.of(locals),
        Loc::Arena(i) => &arena[i],
        Loc::Weight(i) => &held.weights[i].buffer,
        Loc::State(i) => &held.state[i].buffer,
        Loc::Resident(i) => &held.resident[i].buffer,
    }
}
