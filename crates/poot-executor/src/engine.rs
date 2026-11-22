//! The one generic engine (`Engine<D>` implements the object-safe [`crate::Executor`]).
//!
//! An executable uploads nothing at `load_weights` (the planned lane of a weight is only known once
//! an entry's program is loaded); each `add_entry` binds its consts through the engine's residency
//! map keyed by (store generation, byte range, planned storage), so executables over stores that
//! share a payload share its upload, allocates or shares state by (name, aval, storage),
//! allocates one buffer per computed value, loads every plan, and resolves the state commit.
//! A step writes the slots, checks the validation packet, and replays the entry's recording,
//! recording it on the entry's first step.
//!
//! Every `begin`/`dispatch`/`copy`/`finish` sequence runs as one scoped transaction (core review
//! CR30): a failure anywhere in it calls `Device::abort` exactly once. A failure that may have
//! mutated state marks the executable [`crate::ExecError::NeedsReset`]; a failure to clean up after
//! abort poisons the whole engine (`Device::abort` itself can never run again once poisoned - one
//! engine drives one device, so there is nothing left to recover).

use poot_codegen::CompiledKernel;
use poot_runtime_common::{BufferRole, DeviceIdentity};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use poot_graph_ir::{
    BoundaryId, Eqn, OpKind, Operand, Slot, SlotKey, StateRole, Storage, TensorType, ValueBound,
    ValueId, ValueMeta, ValueTable,
};
use poot_graph_plan::RegisterFeedback;
use poot_graph_plan::multi_device::PlanNodeId;
use poot_graph_plan::{
    CompileLimits, HOSTED_ROWS, HostedGather, IndexSource, Plan, PoolSite, Program, Region, Sink,
    Source, Target, multi_device::topology::DeviceId, region_member_work, staged::Link,
    staged::StageId, staged::StagedProgram, staged::SyncAction, staged::SyncPoint,
    staged::TargetSet, staged::Transfer, value_ids,
};
use poot_kernel_ir::Body;
use poot_quant::SourceRole;
use poot_quant::weights::{StoreGeneration, WeightStore};
use poot_target::{BufferStorage, TargetId};
use poot_tensor::DType;
use poot_weights::WeightMap;

use crate::binder::{self, BoundSlot, HostedTable, LocalBuffer, StoredAs, WeightBinder};
use crate::device::{
    Arg, CopyKernel, CopyMechanism, Device, DeviceTime, Dispatch, LaunchKind, RegionLoader,
    WeightUpload,
};
use crate::error::{BindError, ChainError, DeviceError, DispatchError, ExecError, LoadError};
use crate::shared_kernels::{SharedKernels, SharedKernelsMismatch};
use crate::timing::TimingOptions;
use crate::{
    ChainFeed, ChainOutputs, ChainStep, EntryId, ExecutableId, Executor, ExecutorStats, HostSync,
    LateInputs, NoLate, OutputSource, RowFill, SiteIdentity, StageStats, StateScope, StepInputs,
    StepOutputs, SyncReads, SyncWrites, TableIdentity,
};

/// The one executor over every backend: it owns one [`Device`], the executables loaded onto it, and
/// the kernel, residency and timing state they share. It implements the object-safe [`Executor`]
/// contract; everything backend-specific stays behind `D`.
pub struct Engine<D: Device> {
    // Field order is drop order: executables (and their recordings and buffers) drop before the
    // device, and the device drops before nothing (it is last).
    executables: Vec<Option<Loaded<D>>>,
    /// Executables `unload` removed while [`Loaded::needs_reset`] was set (core review CR30, cards
    /// 549 SC-010/SC-011, moved from 546a): a failed transaction's completion is not proven, so its
    /// buffers/modules/events must outlive the handle rather than drop with it. Drained (and so
    /// finally freed) the next time any `step` on this engine proves the device has quiesced - one
    /// `Device` owns one native queue/stream, so any later successful `synchronize()` here covers
    /// every op submitted before it, including this one's.
    pending_release: Vec<Loaded<D>>,
    kernels: Vec<D::Kernel>,
    /// Keyed by the compiled `Body`'s own content fingerprint (`KernelCache::key`, Card 656), never
    /// the planner's display `key` string: two equations can share a display key while compiling to
    /// different bodies (SC-024), and a string-keyed fast path here would alias the second one onto
    /// the first's kernel before ever reaching `kernel_cache`'s own content-keyed lookup below.
    kernel_index: HashMap<poot_codegen::KernelId, usize>,
    /// The regions this engine loaded, by the identity the device's [`RegionLoader`] gave each artifact, with
    /// the loaded index and the launch its dispatches carry. Empty for a device that runs per-equation
    /// kernels.
    region_kernels: HashMap<String, (usize, LaunchKind)>,
    kernel_cache: Option<poot_codegen::KernelCache>,
    /// The register feedback built for each artifact limit a compile asked under ([`Self::register_feedback`]): one
    /// per limit for the engine's life, so the verdicts a feedback keeps in memory (a cache with no directory) are
    /// asked once, not once per compile.
    register_feedback: std::sync::Mutex<Vec<(NonZeroU64, RegisterFeedback)>>,
    /// The facts of the device a planning engine plans for ([`Self::planning_for`]): its recording device has no
    /// compiler, so the real device's facts stand in. `None` for an engine over a real device.
    planned_facts: Option<poot_graph_plan::DeviceFacts>,
    /// Artifacts shared with the other engines of one planning pass; `None` for an executing engine,
    /// which keeps no artifact bytes beyond the kernel it loads.
    shared_kernels: Option<SharedKernels>,
    /// Kernels this engine resolved through `kernel_cache` ([`ExecutorStats::kernels_resolved`]).
    kernels_resolved: u64,
    /// Whether the device already holds its state-copy kernel ([`CopyMechanism::Kernel`]); always false
    /// for a device that copies natively.
    copy_kernel_loaded: bool,
    /// Every live weight upload, by what it uploads. Weak: an upload lives exactly as long as some
    /// executable (or a pending release of one) holds it, so a replaced adapter's weights are freed
    /// once nothing references them while a base shared with another executable stays.
    residency: HashMap<Residency, Weak<ResidentWeight<D>>>,
    /// Bytes read from the weight store for uploads ([`ExecutorStats::weight_bytes_read`]).
    weight_bytes_read: u64,
    /// The host's resident memory at open and after the latest upload ([`ExecutorStats::load_memory`]).
    load_memory: crate::LoadMemory,
    /// Bytes the host wrote to device buffers while binding steps ([`ExecutorStats::host_write_bytes`]).
    host_write_bytes: u64,
    /// The host-sync counters ([`ExecutorStats::syncs`] and the three beside it).
    sync_counters: SyncCounters,
    /// What the hosted gathers copied ([`ExecutorStats::hosted_rows`] and the one beside it).
    hosted_counters: HostedCounters,
    /// Bytes of step output read back ([`ExecutorStats::output_read_bytes`]).
    output_read_bytes: u64,
    /// Times the host blocked on the device ([`ExecutorStats::waits`]).
    waits: u64,
    device: D,
    /// The device this engine drives: `add_entry` refuses a stage placed on another
    /// ([`ExecError::Placement`]); the stages of one program all run on it, in order. A standalone
    /// engine is device 0; a coordinator opens one engine per device of its target set.
    id: DeviceId,
    /// Set once `Device::abort` itself fails: no further work can run on this device (core review
    /// CR30). Checked at the top of every `Executor` method that would touch the device.
    poisoned: bool,
    /// Card 552: bounded typed timing, built from this engine's own host-side `Instant` spans and
    /// the device's own [`DeviceTime`]. `timing_options` governs only how much detail this
    /// snapshot retains; the host-wall partition below is always recorded (it costs only
    /// `Instant::now()` calls, never an extra device synchronization).
    timing: poot_profile::TimingSnapshot,
    timing_options: TimingOptions,
    /// Card 552: of every `TimingOptions::Detailed`'s `sample_every` steps, this counts
    /// up so `step()` records full device-time detail for 1 of them and `DeviceCoverage::Unknown`
    /// for the rest (never a device-side cost reduction yet - see `record_step_timing`'s doc).
    detail_sample_counter: u64,
}

/// Where a value's buffer lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    /// An ad hoc buffer this entry owns outright: a metadata buffer, or the `preserve_output`
    /// snapshot (Card 547b: never arena-shared - each is sized and used exactly once per entry).
    Local(LocalBuffer),
    /// An arena slot (Card 547b): the typed view at this index of `Entry::arena` (POOT-1450), one per
    /// arena buffer and storage, through which every value [`Program::buffer_plan`] assigned to the slot
    /// of that storage is bound. The view's capacity may exceed this particular value's own logical size;
    /// a dispatch using it carries its own element count separately (`LoadedStep`'s `(Loc, usize)` pairs),
    /// never reads the buffer's capacity.
    Arena(usize),
    Weight(usize),
    State(usize),
    /// An executable-resident pool table or map ([`Loaded::resident`]), written by a host sync.
    Resident(usize),
}

/// What one weight upload is: its stored byte runs, each named by the generation of the store
/// payload it reads (never the entry's key or the const name that reached it), and its planned
/// storage. Two ids viewing one payload share one upload (S62-9); two payloads that merely share a
/// name and shape (a replaced adapter) do not.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Residency {
    runs: Vec<(StoreGeneration, Option<SourceRole>, Range<usize>)>,
    storage: BufferStorage,
}

/// One uploaded weight, shared by every executable that binds it. A weight is never arena-shared,
/// so `elems` is always the exact native device-element count a dispatch reading it should publish
/// (Card 547b) - for a packed source the uploaded `u32`-word count, never the logical element count
/// of the declared `TensorType`.
struct ResidentWeight<D: Device> {
    buffer: D::Buffer,
    elems: usize,
    /// The bounds ([`ValueBound`]) these bytes are known to satisfy: checked once by whichever bind uploaded or
    /// first met them, never again for an executable that declares the same bound over the same bytes (the
    /// residency key names the bytes by store generation, so a replaced payload is a different weight).
    verified: Mutex<Vec<ValueBound>>,
}

impl<D: Device> ResidentWeight<D> {
    fn is_verified(&self, bound: ValueBound) -> bool {
        self.verified
            .lock()
            .expect("verdicts are not held across a panic")
            .contains(&bound)
    }

    fn record_verified(&self, bound: ValueBound) {
        let mut verified = self
            .verified
            .lock()
            .expect("verdicts are not held across a panic");
        if !verified.contains(&bound) {
            verified.push(bound);
        }
    }
}

/// The device copy that carries the token one chained step picked into the next step's token slot,
/// recorded once per pair of entries.
struct ChainLink<D: Device> {
    from: EntryId,
    to: EntryId,
    recording: D::Recording,
}

struct Loaded<D: Device> {
    // Field order is drop order: the chain links and the entries, whose recordings address the weights,
    // state and resident buffers below, drop first. A recording owns what it addresses
    // ([`Device::Recording`]), so this order is what a device that records raw addresses relies on, not a
    // second owner.
    links: Vec<ChainLink<D>>,
    entries: Vec<Option<Entry<D>>>,
    binder: WeightBinder,
    /// This executable's reference to each upload it binds, indexed by [`Loc::Weight`]: the
    /// uploads outlive every recording and pending release of this executable.
    weights: Vec<Arc<ResidentWeight<D>>>,
    state: Vec<StateBuffer<D>>,
    /// Pool tables and maps, one per canonical site table ([`ResidentKey`]), shared by every entry
    /// that pages the same stored bytes and filled by host syncs, never by a step's inputs.
    resident: Vec<ResidentBuf<D>>,
    /// Set after a state-mutating failure; the next `step` refuses until `reset_state(All)` clears
    /// it (core review CR30).
    needs_reset: bool,
}

/// The sync counters behind [`ExecutorStats::syncs`] and its neighbours.
#[derive(Clone, Copy, Debug, Default)]
struct SyncCounters {
    syncs: u64,
    read_bytes: u64,
    rows: u64,
    refill_bytes: u64,
    wait_ns: u64,
}

/// The hosted-gather counters behind [`ExecutorStats::hosted_rows`] and [`ExecutorStats::hosted_bytes`].
#[derive(Clone, Copy, Debug, Default)]
struct HostedCounters {
    rows: u64,
    bytes: u64,
    sync_ns: u64,
}

/// What one resident buffer is, for finding it again from another entry: a table by the stored bytes
/// it pages and its lane and height, a map by the identity of the site it serves.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ResidentKey {
    Table(TableIdentity),
    Map(SiteIdentity),
}

enum ResidentKind {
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

struct ResidentBuf<D: Device> {
    key: ResidentKey,
    kind: ResidentKind,
    buffer: D::Buffer,
    /// The buffer's native device-element count a dispatch reading it publishes.
    elems: usize,
    /// The allocation's bytes: what a complete reset zeroes.
    bytes: usize,
}

struct StateBuffer<D: Device> {
    name: String,
    aval: TensorType,
    /// The role the first graph to declare this state traced it with: whether the leading axis is
    /// a row axis [`StateScope::Row`] addresses.
    role: StateRole,
    /// The range every word of an I32 state lies in, which the host's writes are checked against (a block
    /// table's block ids); `None` for a state that declares none.
    range: Option<poot_graph_ir::IndexRange>,
    storage: BufferStorage,
    bytes: usize,
    /// This state buffer's native device-element count (Card 547b): never arena-shared, so always
    /// the exact length a dispatch reading it should publish.
    elems: usize,
    buffer: D::Buffer,
}

/// An entry while its stages load: the buffers they share and what each has exported so far.
struct EntryBuild<D: Device> {
    locals: Vec<D::Buffer>,
    /// The entry's arena buffers, as allocated (untyped bytes, or an export's own storage).
    arena_slots: Vec<D::Buffer>,
    /// The typed views [`Loc::Arena`] names, made on first use by [`StageArena::bind`].
    arena: Vec<D::Buffer>,
    /// The index in `arena` of the view of each arena buffer as each storage.
    arena_views: HashMap<(usize, BufferStorage), usize>,
    /// Which of `arena_slots`' buffers each stage's buffer-plan slots live in.
    arena_plan: poot_graph_plan::EntryArena,
    slots: Vec<BoundSlot>,
    /// The hosted gather slots the loaded stages declared so far, one per [`HOSTED_ROWS`] key.
    hosted_slots: Vec<HostedSlot>,
    /// Each exported boundary's location and element count, by the stage that produced it.
    exported: HashMap<BoundaryId, (Loc, usize)>,
    /// The lane each exported boundary was planned in.
    export_lanes: HashMap<BoundaryId, BufferStorage>,
    stages: Vec<StageRun<D>>,
    validations: Vec<ValidationLoad>,
    /// The latest loaded stage's output: read location, bytes and host form.
    output: Option<OutputLoad>,
    /// Each pooled table's and map's index in [`Loaded::resident`], by the slot key a stage declares.
    pooled: HashMap<SlotKey, usize>,
    /// The buffer each transfer into one of the part's stages delivers to.
    imports: Vec<ImportBuffer>,
    /// Each transfer out of one of the part's stages: where the value it carries lives.
    outgoing: Vec<OutgoingLoad>,
}

/// The device buffer a transfer's row writes: a local buffer of the entry, sized to the boundary's
/// planned storage, that the consuming stage reads in place of the producer's buffer.
struct ImportBuffer {
    row: PlanNodeId,
    buffer: LocalBuffer,
}

/// A value a transfer carries away: the producing stage (an index into the entry's stages), where the
/// value lives, and the bytes the row moves.
struct OutgoingLoad {
    row: PlanNodeId,
    stage: usize,
    loc: Loc,
    bytes: usize,
}

/// A stage's primary output as the host reads it.
struct OutputLoad {
    loc: Loc,
    bytes: usize,
    host: Option<(DType, Vec<usize>)>,
}

struct Entry<D: Device> {
    // Field order is drop order: the recordings drop before the buffers they reference.
    stages: Vec<StageRun<D>>,
    /// Steps replayed (one per `step`, whatever the stage count).
    replays: u64,
    /// Buffers shared by every stage of the entry: a stage binds a boundary to the producing stage's
    /// buffer by index, so no link copies. Index-aligned with [`Loc::Local`].
    locals: Vec<D::Buffer>,
    /// The typed views of the entry's arena buffers (POOT-1450), index-aligned with [`Loc::Arena`]: every
    /// value in the arena is bound through the view of its buffer as the value's own storage.
    arena: Vec<D::Buffer>,
    /// The entry's arena buffers as allocated (POOT-1433: shared by every stage), held for their
    /// lifetime; never bound directly.
    _arena_slots: Vec<D::Buffer>,
    slots: Vec<BoundSlot>,
    /// The [`HOSTED_ROWS`] buffers of the entry's hosted gathers, filled by the engine from the checkpoint
    /// mapping, never supplied by the caller.
    hosted_slots: Vec<HostedSlot>,
    /// The hosted gather sites the entry runs: each copies the stored rows its ids name into its slots, at
    /// bind time or at a host sync.
    hosted: Vec<EntryHosted>,
    /// Where the final stage's primary output is read from: its pre-commit snapshot when the output
    /// aliases a commit destination, else the output itself.
    output: Loc,
    output_bytes: usize,
    /// The primary output as a host tensor: its dtype lane (`None` when the planned lane is not a
    /// dense natural-width one, e.g. a packed or mirrored output) and declared shape.
    output_host: Option<(DType, Vec<usize>)>,
    /// One per stage, checked after the step's single completion wait.
    validations: Vec<ValidationLoad>,
    /// The host syncs of a step, in stage order (empty unless experts are pooled).
    syncs: Vec<EntrySync>,
    /// The index of the stage after which a step binds its late inputs, `None` to bind them first.
    late_after: Option<usize>,
    /// Every value the entry exports, with the lane it was planned in.
    exports: Vec<ExportBuf>,
    imports: Vec<ImportBuffer>,
    outgoing: Vec<OutgoingLoad>,
}

/// A value an entry exports: where it lives and the lane it was planned in.
struct ExportBuf {
    id: BoundaryId,
    loc: Loc,
    elems: usize,
    storage: BufferStorage,
}

/// One host sync of an entry, resolved to the executable's resident buffers.
struct EntrySync {
    /// The stage that must complete before the host is called.
    after: usize,
    point: SyncPoint,
    /// Each value the point reads: its id, where it lives and its element count.
    reads: Vec<(BoundaryId, Loc, usize)>,
    kind: SyncKind,
}

/// What an entry's sync resolved to.
enum SyncKind {
    /// A routed selection's expert refill, decided by the caller's [`HostSync`].
    Experts {
        identity: SiteIdentity,
        /// Device bytes of one row of each of the site's tables.
        row_bytes: Vec<usize>,
        /// The site's tables and map in [`Loaded::resident`], in [`PoolSite::weights`] order.
        tables: Vec<usize>,
        map: usize,
    },
    /// A hosted gather whose ids the device computed: the engine copies the rows itself. The site is an
    /// index into [`Entry::hosted`].
    Gather { site: usize },
}

/// The stages of one entry that one engine loads, and how their boundaries reach them: the whole
/// program for a standalone engine, one device's share of it for a coordinator's engine. A boundary read
/// from a stage of the part is bound through a link (a shared buffer) or a transfer (a buffer the
/// engine owns and a peer's row writes); the part names every link and transfer of the program, and the
/// engine uses those that touch its stages.
pub(crate) struct EntryPart<'a> {
    pub(crate) stages: Vec<(StageId, &'a Program)>,
    pub(crate) links: &'a [Link],
    pub(crate) transfers: &'a [Transfer],
    pub(crate) sync_points: &'a [SyncPoint],
    /// The program's hosted gather sites.
    pub(crate) hosted: &'a [HostedGather],
    /// The stage after which a step binds its late inputs ([`StagedProgram::late_after`]).
    pub(crate) late: Option<StageId>,
}

impl<'a> EntryPart<'a> {
    /// Every stage of `program`.
    fn whole(program: &'a StagedProgram) -> Self {
        Self {
            stages: program
                .stages()
                .map(|(stage, _, program)| (stage, program))
                .collect(),
            links: program.links(),
            transfers: program.transfers(),
            sync_points: program.sync_points(),
            hosted: program.hosted(),
            late: program.late_after(),
        }
    }
}

/// One stage of an entry: its own recording over the entry's shared buffers.
struct StageRun<D: Device> {
    id: StageId,
    recording: Option<D::Recording>,
    recordings: u64,
    replays: u64,
    steps: Vec<LoadedStep>,
    /// Explicit two-phase commit copies, run after every step's dispatches.
    commits: Vec<Commit>,
    /// This stage's primary output and, when it aliases a destination the commit copies overwrite,
    /// the snapshot taken before `commits`.
    output: Loc,
    preserve_output: Option<Loc>,
}

/// One carrier of a hosted table: where its stored rows come from, its planned lane, and its buffer (an index
/// into the entry's `locals`).
struct HostedSlot {
    key: SlotKey,
    table: HostedTable,
    storage: BufferStorage,
    buffer: LocalBuffer,
    /// The buffer's native device-element count.
    elems: usize,
}

/// One hosted gather site of an entry, resolved to the entry's buffers.
struct EntryHosted {
    /// Where the ids come from: a step input read at bind time, or an export read at a host sync.
    index: IndexSource,
    /// The ids one step gathers.
    ids: usize,
    /// The site's carriers, in [`Entry::hosted_slots`], in role order.
    slots: Vec<usize>,
    /// The table's name (its first carrier's) and the stored bytes of the whole table, which stay in the
    /// checkpoint mapping.
    table: String,
    table_bytes: u64,
}

/// The stored rows `ids` name of every carrier of hosted site `site`, each with the buffer it is written to.
/// Nothing is written here: the caller writes only after every carrier's rows were read and checked.
fn gather_hosted<D: Device>(
    binder: &WeightBinder,
    entry: &Entry<D>,
    site: &EntryHosted,
    ids: &[i32],
) -> Result<Vec<(LocalBuffer, Vec<u8>)>, ExecError> {
    site.slots
        .iter()
        .map(|&slot| {
            let slot = &entry.hosted_slots[slot];
            let bytes = binder.gather_rows(&slot.table, ids, slot.storage)?;
            Ok((slot.buffer, bytes))
        })
        .collect()
}

/// The entry's validation packet sources, resolved to device locations (empty for a zero-lane
/// packet, which is checked the same way as any other: reading zero bytes).
struct ValidationLoad {
    layout: poot_graph_ir::ValidationPacketLayout,
    sources: Vec<(Loc, usize)>, // (buffer location, lane_count)
}

/// Where a value's window of its buffer starts, in the two units that need it: the bytes a device binds it at
/// ([`Arg::offset`]) and the buffer's own native elements, which the extent check counts ([`check_arg_lengths`]).
/// The planner's `bound` (`Plan::View`), converted once at load by the element width of the root's storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Offset {
    bytes: u64,
    elems: usize,
}

/// One argument of a recorded dispatch: where its buffer is, where in it the argument starts and its own logical
/// device-element count (Card 547b): the plan's own length, never the bound buffer's capacity (which an arena slot's
/// largest occupant may have sized larger than this particular operand).
#[derive(Clone, Copy, Debug)]
struct Bound {
    loc: Loc,
    offset: Offset,
    elems: usize,
}

impl Bound {
    /// A value that owns its buffer from the first byte.
    fn whole((loc, elems): (Loc, usize)) -> Self {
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
struct Commit {
    src: Loc,
    src_offset: u64,
    dst: Loc,
}

struct LoadedStep {
    kernel: usize,
    inputs: Vec<Bound>,
    output: Bound,
    launch: LaunchKind,
    work: u64,
    /// The originating equation's semantic report key (Card 552, R-552-2): the aggregation key for
    /// typed device-time buckets, never the planner's kernel `key` (two equations with the same
    /// `OpKind` planned to different kernel keys still land in one bucket; two different `OpKind`s
    /// that happen to plan to the same kernel key land in two).
    kind_name: &'static str,
    /// The plan's display label, reported beside `kind_name` in the per-dispatch timing so
    /// device time can be read per kernel shape; never an aggregation key.
    label: String,
}

/// The cache of compiled kernel bodies, for a target whose kernels are bodies.
fn kernel_cache_of(
    cache: &Option<poot_codegen::KernelCache>,
    target: TargetId,
) -> Result<&poot_codegen::KernelCache, LoadError> {
    cache.as_ref().ok_or(LoadError::NoKernelBodies { target })
}

fn target_of<D: Device>(device: &D) -> TargetId {
    device.target().id()
}

pub(crate) fn device_error<E: std::error::Error + Send + Sync + 'static>(
    backend: &'static str,
) -> impl Fn(E) -> ExecError {
    move |source| {
        ExecError::from(DeviceError {
            backend,
            source: Box::new(source),
        })
    }
}

/// A plan's `bound` (bytes into a view's root, [`poot_graph_plan::Plan::View`]) as an [`Offset`]: the bytes, and the
/// same position in native elements of the root's `storage`. A bound that is not a whole number of those elements, or
/// lies past the root's `root_elems`, is refused.
fn view_offset(storage: BufferStorage, root_elems: usize, bound: u64) -> Result<Offset, LoadError> {
    let element_bytes = storage.element().byte_width();
    let outside = || LoadError::ViewOutsideRoot {
        bound,
        element_bytes,
        root_elems,
    };
    let width = element_bytes as u64;
    if !bound.is_multiple_of(width) {
        return Err(outside());
    }
    let elems = usize::try_from(bound / width).map_err(|_| outside())?;
    if elems > root_elems {
        return Err(outside());
    }
    Ok(Offset {
        bytes: bound,
        elems,
    })
}

/// The one length check every backend shares: no argument of a dispatch may assert more native elements, from the
/// offset it is bound at, than the buffer bound to it holds ([`Device::buffer_elems`]), because a kernel trusts the
/// length it is published. Arguments are numbered as the device sees them, the inputs then the output. `starts` is
/// each argument's offset in native elements ([`Offset::elems`]), in the same order.
fn check_arg_lengths<D: Device>(
    device: &D,
    inputs: &[Arg<'_, D>],
    output: &Arg<'_, D>,
    starts: impl Iterator<Item = usize>,
) -> Result<(), DispatchError> {
    for (arg, (bound, start)) in inputs
        .iter()
        .chain(std::iter::once(output))
        .zip(starts)
        .enumerate()
    {
        let capacity = device.buffer_elems(bound.buffer);
        if start.saturating_add(bound.elems) > capacity {
            return Err(DispatchError::ArgExceedsBuffer {
                arg,
                offset: bound.offset,
                elems: bound.elems,
                capacity,
            });
        }
    }
    Ok(())
}

/// The one way a step puts host bytes on the device: every write of a step's bind goes through here,
/// so [`ExecutorStats::host_write_bytes`] counts exactly what the device was handed.
fn host_write<D: Device>(
    device: &mut D,
    counter: &mut u64,
    dst: &D::Buffer,
    bytes: &[u8],
) -> Result<(), D::Error> {
    crate::device::write_slice(device, dst, 0, bytes)?;
    *counter += bytes.len() as u64;
    Ok(())
}

/// A weight upload's [`EncodeError`] as the load error that names the weight.
fn encode_error(
    error: crate::lanes::EncodeError,
    bytes: &binder::ConstBytes,
    name: &str,
    storage: BufferStorage,
) -> ExecError {
    match error {
        crate::lanes::EncodeError::NoEncoding => LoadError::WeightFormat {
            name: name.to_string(),
            stored: match bytes.stored {
                StoredAs::Dense(dtype) => format!("{dtype:?}"),
                StoredAs::PackedSource | StoredAs::PackedStackSource { .. } => {
                    unreachable!("a packed source always has an encoding")
                }
            },
            planned: storage,
        },
        crate::lanes::EncodeError::NonFiniteF16 { index, bits } => LoadError::NonFiniteF16Weight {
            name: name.to_string(),
            index,
            bits,
        },
    }
    .into()
}

/// The buffers a [`Loc`] indexes besides the entry's own: the executable's weights, carried state
/// and resident pool buffers.
struct Held<'a, D: Device> {
    weights: &'a [Arc<ResidentWeight<D>>],
    state: &'a [StateBuffer<D>],
    resident: &'a [ResidentBuf<D>],
}

impl<'a, D: Device> Held<'a, D> {
    fn of(loaded: &'a Loaded<D>) -> Self {
        Self {
            weights: &loaded.weights,
            state: &loaded.state,
            resident: &loaded.resident,
        }
    }

    /// Only an entry's own buffers (a stage being loaded has no executable buffers in hand).
    fn none() -> Self {
        Self {
            weights: &[],
            state: &[],
            resident: &[],
        }
    }
}

/// A value a stage hands to a transfer: the buffer it lives in (never the whole of an arena slot's
/// capacity: `bytes` is the row's own length) and the row that carries it.
pub(crate) struct Outgoing<'a, D: Device> {
    pub(crate) row: PlanNodeId,
    pub(crate) buffer: &'a D::Buffer,
    pub(crate) bytes: usize,
}

/// What a coordinator records after a stage's own walk, inside the stage's one recording transaction:
/// the copies of the stage's exported values into the consuming devices' import buffers. There is one
/// recording model: the engine's own [`StageSeams`] is [`NoSeams`], the same transaction with nothing
/// after the walk.
pub(crate) trait StageSeams<D: Device> {
    fn after_walk(&mut self, device: &mut D, outgoing: &[Outgoing<'_, D>]) -> Result<(), D::Error>;
}

/// A stage that sends nothing.
pub(crate) struct NoSeams;

impl<D: Device> StageSeams<D> for NoSeams {
    fn after_walk(
        &mut self,
        _device: &mut D,
        _outgoing: &[Outgoing<'_, D>],
    ) -> Result<(), D::Error> {
        Ok(())
    }
}

fn resolve<'a, D: Device>(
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

impl<D: Device> Engine<D> {
    /// The stored bytes of every hosted table the loaded executables read from the checkpoint mapping, each
    /// counted once however many entries host it. These bytes are not device memory.
    fn hosted_table_bytes(&self) -> u64 {
        let mut total = 0;
        for loaded in self.executables.iter().flatten() {
            let mut seen = std::collections::HashSet::new();
            for entry in loaded.entries.iter().flatten() {
                for site in &entry.hosted {
                    if seen.insert(&site.table) {
                        total += site.table_bytes;
                    }
                }
            }
        }
        total
    }

    /// An engine with the default [`TimingOptions::CountersOnly`] (no behavior change from before
    /// Card 552: cumulative counters are always tracked, no per-dispatch detail is retained).
    pub fn new(device: D) -> Self {
        Self::with_timing(device, TimingOptions::default())
    }

    /// An engine whose bounded timing detail follows `timing`. This governs only how much this
    /// engine itself retains/reports (Card 552); whether `device` can actually produce per-dispatch
    /// device durations is a property of how that concrete `Device` was constructed.
    pub fn with_timing(device: D, timing: TimingOptions) -> Self {
        let target = device.target().id();
        let snapshot = match &timing {
            TimingOptions::CountersOnly => poot_profile::TimingSnapshot::new(
                target,
                poot_profile::BuildIdentity::current(),
                0,
                0,
            ),
            TimingOptions::Detailed(d) => poot_profile::TimingSnapshot::new(
                target,
                poot_profile::BuildIdentity::current(),
                d.max_retained_steps,
                d.max_retained_dispatch_records,
            ),
        };
        Self {
            executables: Vec::new(),
            pending_release: Vec::new(),
            kernels: Vec::new(),
            kernel_index: HashMap::new(),
            region_kernels: HashMap::new(),
            // A target whose artifacts are not compiled kernel bodies (an Intel NPU's vendor graphs) has no
            // kernel cache; a per-equation kernel asked of such an engine is a typed `LoadError`.
            kernel_cache: poot_codegen::Target::try_from(target)
                .ok()
                .map(poot_codegen::KernelCache::open),
            register_feedback: std::sync::Mutex::new(Vec::new()),
            planned_facts: None,
            shared_kernels: None,
            kernels_resolved: 0,
            copy_kernel_loaded: false,
            residency: HashMap::new(),
            weight_bytes_read: 0,
            load_memory: crate::LoadMemory {
                opened: crate::HostMemory::now(),
                uploaded: None,
            },
            host_write_bytes: 0,
            sync_counters: SyncCounters::default(),
            hosted_counters: HostedCounters::default(),
            output_read_bytes: 0,
            waits: 0,
            device,
            id: DeviceId(0),
            poisoned: false,
            timing: snapshot,
            timing_options: timing,
            detail_sample_counter: 0,
        }
    }

    /// This engine resolves kernels through `kernels`, shared with the other engines built over it: a
    /// kernel any of them already resolved is reused, not resolved again. For a planning pass, whose
    /// candidates each own an engine over mostly the same kernels.
    ///
    /// # Errors
    ///
    /// [`SharedKernelsMismatch`] when `kernels` is bound to another backend than this device's.
    pub fn with_shared_kernels(
        mut self,
        kernels: SharedKernels,
    ) -> Result<Self, SharedKernelsMismatch> {
        let engine = self.target_id();
        // The table holds byte artifacts; an AIE kernel is a linked artifact that never enters it.
        if let TargetId::Aie(_) = engine {
            return Err(SharedKernelsMismatch::LinkedArtifacts { engine });
        }
        if kernels.target() != engine {
            return Err(SharedKernelsMismatch::Target {
                table: kernels.target(),
                engine,
            });
        }
        self.shared_kernels = Some(kernels);
        Ok(self)
    }

    /// The device this engine drives, for a caller that needs the backend's own handle or counters.
    pub fn device(&self) -> &D {
        &self.device
    }

    /// This engine as the driver of device `id`, for a coordinator that opens one engine per device.
    pub(crate) fn on_device(mut self, id: DeviceId) -> Self {
        self.id = id;
        self
    }

    pub(crate) fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    /// This engine's configured timing detail (Card 552).
    pub fn timing_options(&self) -> &TimingOptions {
        &self.timing_options
    }

    fn target_id(&self) -> TargetId {
        self.device.target().id()
    }

    fn check_not_poisoned(&self) -> Result<(), ExecError> {
        if self.poisoned {
            return Err(ExecError::Poisoned);
        }
        Ok(())
    }

    fn loaded(&mut self, exe: ExecutableId) -> Result<&mut Loaded<D>, ExecError> {
        self.executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or_else(|| LoadError::UnknownHandle.into())
    }

    /// The planner's compile feedback from this engine's device, if its compiler can be asked (POOT-1505): the engine
    /// lowers each probe through its own kernel cache, the device compiles the kernel and reports its registers.
    fn register_feedback(&self, max_artifact_bytes: NonZeroU64) -> Option<RegisterFeedback> {
        let mut built = self
            .register_feedback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, feedback)) = built.iter().find(|(limit, _)| *limit == max_artifact_bytes) {
            return Some(feedback.clone());
        }
        let registers = self.device.kernel_registers()?;
        let kernels = self.kernel_cache.clone()?;
        let feedback =
            crate::kernel_registers::register_feedback(registers, kernels, max_artifact_bytes);
        built.push((max_artifact_bytes, feedback.clone()));
        Some(feedback)
    }

    /// This planning engine planning for a device whose compile facts are `facts` (POOT-1505): the capacity planner
    /// plans on a recording device with no compiler, and its plans must be the ones the real device's driver makes,
    /// so the real device's NPU lowering and register feedback stand in for the recorder's none.
    #[must_use]
    pub fn planning_for(mut self, facts: poot_graph_plan::DeviceFacts) -> Self {
        self.planned_facts = Some(facts);
        self
    }

    /// [`Self::planning_for`] on an engine a coordinator owns.
    pub(crate) fn plan_for(&mut self, facts: poot_graph_plan::DeviceFacts) {
        self.planned_facts = Some(facts);
    }

    /// What this engine's device brings to a compile under `limits` ([`Executor::device_options`]).
    pub(crate) fn device_facts(&self, limits: CompileLimits) -> poot_graph_plan::DeviceFacts {
        if let Some(facts) = &self.planned_facts {
            return facts.clone();
        }
        poot_graph_plan::DeviceFacts {
            npu: self.device.region_loader().map(RegionLoader::lowering),
            register_feedback: self.register_feedback(limits.max_artifact_bytes),
        }
    }

    /// `body` compiled for this engine's target, resolved through the kernel cache (the shared table when
    /// the engine has one). `key` names it in a refusal.
    fn compile(
        &mut self,
        key: &str,
        body: &Body,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<CompiledKernel, ExecError> {
        let cache = kernel_cache_of(&self.kernel_cache, target_of(&self.device))?;
        let id = cache.key(body).id();
        let resolve = || cache.load_or_compile(body, max_artifact_bytes);
        let codegen_error = |source| LoadError::Codegen {
            key: key.to_string(),
            source,
        };
        let artifact = match &self.shared_kernels {
            Some(shared) => {
                let (artifact, resolved) = shared
                    .get_or_resolve(id, max_artifact_bytes, resolve)
                    .map_err(codegen_error)?;
                self.kernels_resolved += u64::from(resolved);
                artifact
            }
            None => {
                self.kernels_resolved += 1;
                resolve().map_err(codegen_error)?
            }
        };
        Ok(
            poot_codegen::kernel_handle(body, &artifact).map_err(|source| {
                LoadError::KernelArtifact {
                    key: key.to_string(),
                    source,
                }
            })?,
        )
    }

    /// Give a device that copies with a kernel ([`CopyMechanism::Kernel`]) its [`CopyKernel`], compiled for
    /// its target like any plan kernel, the first time an executable is loaded on it; a device that copies
    /// natively is left alone. Every `copy` the engine records is after a load, so the kernel is there.
    fn ensure_copy_kernel(&mut self) -> Result<(), ExecError> {
        if self.copy_kernel_loaded || matches!(self.device.copy_mechanism(), CopyMechanism::Native)
        {
            return Ok(());
        }
        let Target::Gpu { .. } = self.device.target() else {
            return Err(LoadError::Unimplemented(
                "a kernel state copy on a device without a thread grid",
            )
            .into());
        };
        let compiled = self.compile(
            "state_copy",
            CopyKernel::body(),
            poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
        )?;
        let label = self.device.backend_name();
        if let CopyMechanism::Kernel(mut sink) = self.device.copy_mechanism() {
            sink.load(CopyKernel::new(compiled))
                .map_err(device_error(label))?;
        }
        self.copy_kernel_loaded = true;
        Ok(())
    }

    /// Kernel index for `body`, compiling it for this device's target on first use (Card 656: the full
    /// verified `Body` is the cache's identity, not a display key - `kernel_index` itself keys on
    /// `KernelCache::key(body)`'s content fingerprint, so two equations sharing a planner `key`
    /// string but compiling to different bodies never collide here, before `kernel_cache`'s own
    /// content-keyed lookup ever runs). `key` is used only as the device's debug label.
    fn kernel(
        &mut self,
        key: &str,
        body: &Body,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<usize, ExecError> {
        let id = kernel_cache_of(&self.kernel_cache, target_of(&self.device))?
            .key(body)
            .id();
        if let Some(&index) = self.kernel_index.get(&id) {
            return Ok(index);
        }
        let compiled = self.compile(key, body, max_artifact_bytes)?;
        let kernel = self
            .device
            .load_kernel(key, compiled)
            .map_err(device_error(self.device.backend_name()))?;
        self.kernels.push(kernel);
        let index = self.kernels.len() - 1;
        self.kernel_index.insert(id, index);
        Ok(index)
    }

    /// Kernel index and launch for `region` of `program`, compiled by the device's [`RegionLoader`] and loaded
    /// on first use. Every refusal is a typed [`LoadError`] naming the region; nothing is loaded on any of
    /// them.
    fn region_kernel(
        &mut self,
        program: &Program,
        region: &Region,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<(usize, LaunchKind), ExecError> {
        let members = region.members();
        let key = format!("region[{}..{}]", members.start, members.end);
        let loader = self.device.region_loader().ok_or(LoadError::Unimplemented(
            "a region program on a device with no region loader",
        ))?;
        let compiled = loader
            .compile_region(program, region, max_artifact_bytes)
            .map_err(|source| LoadError::Region {
                key: key.clone(),
                source,
            })?;
        if let Some(&loaded) = self.region_kernels.get(&compiled.identity) {
            return Ok(loaded);
        }
        let kernel = self
            .device
            .load_kernel(&key, compiled.kernel)
            .map_err(device_error(self.device.backend_name()))?;
        self.kernels_resolved += 1;
        self.kernels.push(kernel);
        let loaded = (self.kernels.len() - 1, compiled.launch);
        self.region_kernels.insert(compiled.identity, loaded);
        Ok(loaded)
    }

    /// `shape` is a logical tensor shape (never already device-encoded - see
    /// `allocate_arena_slot` for a caller that already has one). Returns `(buffer, bytes, elems)`:
    /// `elems` is this buffer's native device-element count (Card 547b) - the same quantity
    /// `Device::allocate` itself was called with, handed back so a caller that also needs to publish
    /// it (as a dispatch argument's own length, never a reused arena slot's capacity) does not
    /// re-derive it a second time.
    fn allocate(
        &mut self,
        name: &str,
        role: BufferRole,
        storage: BufferStorage,
        shape: &[usize],
    ) -> Result<(D::Buffer, usize, usize), ExecError> {
        let elems = storage
            .device_elems(shape)
            .ok_or(LoadError::Unimplemented("E4M3/raw-byte device lanes"))?;
        let buffer = self.allocate_arena_slot(name, role, storage, elems)?;
        Ok((buffer, elems * storage.element().byte_width(), elems))
    }

    /// Allocates one buffer from `elems`, an already native device-element count - `BufferPlan::slots()`
    /// hands these out pre-lane-encoded (`SlotInfo` doc, `poot_graph_plan::buffer_plan`), the same unit
    /// `Device::allocate` itself takes. Review F3: routing an arena slot's `slot_elems` back through
    /// [`Self::allocate`] would apply `BufferStorage::device_elems` a second time, under-allocating a
    /// packed slot by half; this is the one call both `Self::allocate` (from a logical `numel`) and
    /// `Self::load_entry`'s arena loop (from a slot's native count) route their actual
    /// `Device::allocate` call through.
    fn allocate_arena_slot(
        &mut self,
        name: &str,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<D::Buffer, ExecError> {
        let label = self.device.backend_name();
        let elems = elems.max(1);
        // The device's own single-buffer limit, checked on the real allocation (a packed source's word
        // count, an arena slot, a state buffer), not on the graph's logical constant size: a typed refusal
        // naming this backend's limit before the driver sees the request (POOT-1317).
        if let Target::Gpu { caps, .. } = self.device.target() {
            let bytes = (elems as u64).saturating_mul(storage.element().byte_width() as u64);
            if bytes > caps.max_buffer_bytes {
                return Err(LoadError::BufferExceedsDeviceLimit {
                    backend: label,
                    role,
                    bytes,
                    limit: caps.max_buffer_bytes,
                }
                .into());
            }
        }
        self.device
            .allocate_named(name, role, storage, elems)
            .map_err(device_error(label))
    }

    /// Loads every stage of `program` in order into one entry. A stage's boundary inputs bind the
    /// buffers earlier stages exported, so the whole entry shares one `locals`/`arena` pair.
    fn load_entry(
        &mut self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<Entry<D>, ExecError> {
        let mut build = EntryBuild {
            locals: Vec::new(),
            arena_slots: Vec::new(),
            arena: Vec::new(),
            arena_views: HashMap::new(),
            arena_plan: poot_graph_plan::EntryArena::plan(
                part.stages.iter().map(|&(_, stage)| stage.buffer_plan()),
            ),
            slots: Vec::new(),
            hosted_slots: Vec::new(),
            exported: HashMap::new(),
            export_lanes: HashMap::new(),
            stages: Vec::new(),
            validations: Vec::new(),
            output: None,
            pooled: HashMap::new(),
            imports: Vec::new(),
            outgoing: Vec::new(),
        };
        self.load_pools(exe, part, &mut build)?;
        // One buffer per shared arena buffer, allocated up front: the stages share the buffers of values
        // that are dead between them.
        for (index, &(storage, elems)) in build.arena_plan.buffers().iter().enumerate() {
            // Review F3: `elems` is already the buffer's native device-element count - never route it
            // through `Self::allocate`, which would apply `BufferStorage::device_elems` to it a second
            // time and under-allocate a packed buffer by half.
            let buffer = self.allocate_arena_slot(
                &format!("activation slot {index}"),
                BufferRole::Activation,
                storage,
                elems,
            )?;
            build.arena_slots.push(buffer);
        }
        for &(id, stage) in &part.stages {
            self.load_stage(exe, id, stage, part, &mut build)?;
        }
        let hosted = self.entry_hosted(part, &build)?;
        let syncs = self.entry_syncs(exe, part, &build, &hosted)?;
        let EntryBuild {
            locals,
            arena_slots,
            arena,
            slots,
            hosted_slots,
            exported,
            export_lanes,
            stages,
            validations,
            output,
            imports,
            outgoing,
            ..
        } = build;
        let exports = exported
            .into_iter()
            .map(|(id, (loc, elems))| ExportBuf {
                id,
                loc,
                elems,
                storage: export_lanes[&id],
            })
            .collect();
        let OutputLoad {
            loc: output,
            bytes: output_bytes,
            host: output_host,
        } = output.expect("a staged program has at least one stage");
        Ok(Entry {
            stages,
            replays: 0,
            locals,
            arena,
            _arena_slots: arena_slots,
            slots,
            hosted_slots,
            hosted,
            output,
            output_bytes,
            output_host,
            validations,
            syncs,
            late_after: part
                .late
                .and_then(|late| part.stages.iter().position(|&(id, _)| id == late)),
            exports,
            imports,
            outgoing,
        })
    }

    /// The executable's resident buffer for each table and map the program's sync points name, found
    /// by canonical identity or allocated (zeroed) on first use, recorded in `build.pooled` by the
    /// slot key a stage declares them under. A table or map no stage reads is refused: its lane is a
    /// stage's planning decision.
    fn load_pools(
        &mut self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
        build: &mut EntryBuild<D>,
    ) -> Result<(), ExecError> {
        let declared = |key: &SlotKey| {
            part.stages.iter().find_map(|&(_, stage)| {
                let g = stage.graph();
                g.inputs()
                    .iter()
                    .copied()
                    .find(|&id| g.meta(id).slot_key() == Some(key))
                    .map(|id| (id, stage.storage().storage(id).buffer_storage()))
            })
        };
        for point in part.sync_points {
            let SyncAction::RefillExperts(site) = &point.action else {
                continue;
            };
            let (_, map_storage) =
                declared(&site.map).ok_or_else(|| LoadError::PoolUndeclared {
                    key: site.map.clone(),
                })?;
            let mut tables = Vec::with_capacity(site.weights.len());
            for weight in &site.weights {
                let (value, storage) =
                    declared(&weight.slot).ok_or_else(|| LoadError::PoolUndeclared {
                        key: weight.slot.clone(),
                    })?;
                let index = self.pool_table(exe, value, weight, site.experts, storage)?;
                build.pooled.insert(weight.slot.clone(), index);
                tables.push(index);
            }
            let identity = self.site_identity(exe, &tables)?;
            let index = self.pool_map(exe, identity, site, map_storage)?;
            build.pooled.insert(site.map.clone(), index);
        }
        Ok(())
    }

    /// The canonical identity of the site whose tables sit at `tables` in [`Loaded::resident`].
    fn site_identity(
        &mut self,
        exe: ExecutableId,
        tables: &[usize],
    ) -> Result<SiteIdentity, ExecError> {
        let loaded = self.loaded(exe)?;
        let identities = tables
            .iter()
            .map(|&index| match &loaded.resident[index].key {
                ResidentKey::Table(identity) => identity.clone(),
                ResidentKey::Map(_) => unreachable!("a site's tables are tables"),
            })
            .collect();
        Ok(SiteIdentity::new(identities))
    }

    /// The resident `[P, ..]` buffer of pooled table `weight`, whose full `[E, ..]` stored bytes the
    /// binder resolves by the const's name. Zeroed; a host sync fills rows.
    fn pool_table(
        &mut self,
        exe: ExecutableId,
        value: ValueId,
        weight: &poot_graph_plan::PooledWeight,
        experts: usize,
        storage: BufferStorage,
    ) -> Result<usize, ExecError> {
        let pool_rows = weight.pool.shape[0];
        let full = TensorType::new(
            std::iter::once(experts)
                .chain(weight.pool.shape[1..].iter().copied())
                .collect::<Vec<usize>>(),
            weight.pool.dtype,
        );
        let bytes = self
            .loaded(exe)?
            .binder
            .const_bytes(value, &weight.name, &full, None)?;
        let identity = TableIdentity {
            runs: bytes
                .spans
                .iter()
                .map(|span| (span.generation, span.role, span.bytes.clone()))
                .collect(),
            storage,
            pool_rows,
        };
        let key = ResidentKey::Table(identity);
        if let Some(index) = self
            .loaded(exe)?
            .resident
            .iter()
            .position(|resident| resident.key == key)
        {
            return Ok(index);
        }
        let name = weight.name.clone();
        let packed = matches!(bytes.stored, StoredAs::PackedStackSource { .. });
        if let StoredAs::Dense(dtype) = bytes.stored {
            if dtype != weight.pool.dtype {
                return Err(LoadError::WeightDtype {
                    name,
                    stored: dtype,
                    declared: weight.pool.dtype,
                }
                .into());
            }
            match crate::lanes::encoding_of(dtype, storage) {
                None => {
                    return Err(LoadError::WeightFormat {
                        name,
                        stored: format!("{dtype:?}"),
                        planned: storage,
                    }
                    .into());
                }
                Some(crate::lanes::Encoding::PackedWordsFiniteF16) => {
                    return Err(LoadError::Unimplemented(
                        "a pooled F16 table in a packed lane (its finite check reads every expert)",
                    )
                    .into());
                }
                Some(_) => {}
            }
        }
        let (buffer, row_bytes, elems, allocated) = if packed {
            let StoredAs::PackedStackSource { slab_bytes } = bytes.stored else {
                unreachable!("packed is a packed stack source")
            };
            // The same word layout a whole stack uploads in: `u32` words plus the guard word.
            let words = (pool_rows * slab_bytes).div_ceil(4) + 1;
            let buffer = self.allocate_arena_slot(
                &weight.name,
                BufferRole::Weight,
                BufferStorage::i32(),
                words,
            )?;
            (buffer, slab_bytes, words, words * 4)
        } else {
            let total = storage
                .device_elems(&full.shape)
                .ok_or(LoadError::Unimplemented("E4M3/raw-byte device lanes"))?;
            if total % experts != 0 {
                return Err(LoadError::PoolRowAlignment {
                    name,
                    experts,
                    planned: storage,
                }
                .into());
            }
            let width = storage.element().byte_width();
            let (buffer, allocated, elems) = self.allocate(
                &weight.name,
                BufferRole::Weight,
                storage,
                &weight.pool.shape,
            )?;
            (buffer, total / experts * width, elems, allocated)
        };
        let writer = match self.device.weight_upload() {
            WeightUpload::Bytes => {
                let writer = self
                    .loaded(exe)?
                    .binder
                    // A refill re-reads these bytes every time the pool pages an expert in: the page cache is
                    // what keeps those reads off the disk, so it is not dropped here.
                    .writer(&bytes, &full.shape, storage, false, false)
                    .map_err(|error| encode_error(error, &bytes, &weight.name, storage))?;
                Some(writer)
            }
            WeightUpload::SizeOnly => None,
        };
        let loaded = self.loaded(exe)?;
        loaded.resident.push(ResidentBuf {
            key,
            kind: ResidentKind::Table {
                name: weight.name.clone(),
                experts,
                pool_rows,
                row_bytes,
                writer,
            },
            buffer,
            elems,
            bytes: allocated,
        });
        Ok(loaded.resident.len() - 1)
    }

    /// The resident `[E]` map of `site`, found by the identity of its tables or allocated zeroed.
    fn pool_map(
        &mut self,
        exe: ExecutableId,
        identity: SiteIdentity,
        site: &PoolSite,
        storage: BufferStorage,
    ) -> Result<usize, ExecError> {
        let key = ResidentKey::Map(identity);
        if let Some(index) = self
            .loaded(exe)?
            .resident
            .iter()
            .position(|resident| resident.key == key)
        {
            return Ok(index);
        }
        let (buffer, bytes, elems) = self.allocate(
            &format!("expert map {}", site.map),
            BufferRole::Weight,
            storage,
            &[site.experts],
        )?;
        let loaded = self.loaded(exe)?;
        loaded.resident.push(ResidentBuf {
            key,
            kind: ResidentKind::Map {
                key: site.map.clone(),
                experts: site.experts,
                storage,
            },
            buffer,
            elems,
            bytes,
        });
        Ok(loaded.resident.len() - 1)
    }

    /// The hosted gather sites of the part's stages, resolved to the buffers the loaded stages declared. A
    /// site none of the part's stages read is another device's.
    fn entry_hosted(
        &self,
        part: &EntryPart<'_>,
        build: &EntryBuild<D>,
    ) -> Result<Vec<EntryHosted>, ExecError> {
        let mut hosted = Vec::with_capacity(part.hosted.len());
        for site in part.hosted {
            let slots: Vec<usize> = site
                .rows
                .iter()
                .filter_map(|rows| {
                    build
                        .hosted_slots
                        .iter()
                        .position(|slot| slot.key == rows.slot)
                })
                .collect();
            if slots.is_empty() {
                continue;
            }
            if slots.len() != site.rows.len() {
                return Err(LoadError::UnknownHandle.into());
            }
            hosted.push(EntryHosted {
                index: site.index.clone(),
                ids: site.ids,
                slots,
                table: site.rows[0].source.clone(),
                table_bytes: site.table_bytes,
            });
        }
        Ok(hosted)
    }

    /// The entry's host syncs: each point's reads (the producing stage's exported buffers) and the
    /// resident buffers of its site. A read must be a plain F32 value a host can take as `f32`s.
    fn entry_syncs(
        &mut self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
        build: &EntryBuild<D>,
        hosted: &[EntryHosted],
    ) -> Result<Vec<EntrySync>, ExecError> {
        let mut syncs = Vec::with_capacity(part.sync_points.len());
        for point in part.sync_points {
            let after = point.after.0 as usize;
            let mut reads = Vec::with_capacity(point.reads.len());
            for &id in &point.reads {
                let &(loc, elems) =
                    build
                        .exported
                        .get(&id)
                        .ok_or(LoadError::BoundaryUnresolved {
                            id,
                            stage: point.after,
                        })?;
                let stage = part
                    .stages
                    .iter()
                    .find(|(stage, _)| *stage == point.after)
                    .map(|&(_, program)| program)
                    .ok_or(LoadError::UnknownHandle)?;
                let exported = stage.exports().find(|export| export.id == id).ok_or(
                    LoadError::BoundaryUnresolved {
                        id,
                        stage: point.after,
                    },
                )?;
                let lane = stage.storage().storage(exported.value).buffer_storage();
                if lane != BufferStorage::i32()
                    || stage.graph().aval(exported.value).dtype != DType::I32
                {
                    return Err(LoadError::SyncReadLane {
                        point: point.id,
                        id,
                    }
                    .into());
                }
                reads.push((id, loc, elems));
            }
            let kind = match &point.action {
                SyncAction::RefillExperts(site) => {
                    let tables: Vec<usize> = site
                        .weights
                        .iter()
                        .map(|weight| build.pooled[&weight.slot])
                        .collect();
                    let map = build.pooled[&site.map];
                    let identity = self.site_identity(exe, &tables)?;
                    let loaded = self.loaded(exe)?;
                    let row_bytes = tables
                        .iter()
                        .map(|&index| match &loaded.resident[index].kind {
                            ResidentKind::Table { row_bytes, .. } => *row_bytes,
                            ResidentKind::Map { .. } => unreachable!("a site's tables are tables"),
                        })
                        .collect();
                    SyncKind::Experts {
                        identity,
                        row_bytes,
                        tables,
                        map,
                    }
                }
                SyncAction::GatherRows(gather) => SyncKind::Gather {
                    site: hosted
                        .iter()
                        .position(|site| site.index == gather.index)
                        .ok_or(LoadError::UnknownHandle)?,
                },
            };
            syncs.push(EntrySync {
                after,
                point: point.clone(),
                reads,
                kind,
            });
        }
        Ok(syncs)
    }

    fn load_stage(
        &mut self,
        exe: ExecutableId,
        stage: StageId,
        program: &Program,
        part: &EntryPart<'_>,
        build: &mut EntryBuild<D>,
    ) -> Result<(), ExecError> {
        let EntryBuild {
            locals,
            arena_slots,
            arena,
            arena_views,
            arena_plan,
            slots,
            hosted_slots,
            exported,
            export_lanes,
            stages,
            validations,
            output: entry_output,
            pooled,
            imports,
            outgoing,
        } = &mut *build;
        let links = part.links;
        let device_target = self.device.target();
        if *program.target() != device_target {
            return Err(LoadError::TargetMismatch {
                program: Box::new(*program.target()),
                device: Box::new(device_target),
            }
            .into());
        }
        let g = program.graph();
        let label = self.device.backend_name();
        let storage_of =
            |id: ValueId| -> BufferStorage { program.storage().storage(id).buffer_storage() };
        // Card 547b: every locally-computed value's dispatch length is derived from
        // its own declared shape - never the bound buffer's capacity (an arena slot's buffer is
        // sized to its largest occupant, which may exceed this value's own need). A graph input
        // (state, const, slot) instead carries the exact elems its own allocation used (below,
        // alongside each input's `Loc`): a packed-source const's uploaded word count is not a
        // function of its declared `TensorType` alone, so this formula must never be applied to one.
        let elems_of = |id: ValueId| -> Result<usize, ExecError> {
            Ok(storage_of(id)
                .device_elems(&g.aval(id).shape)
                .ok_or(LoadError::Unimplemented("E4M3/raw-byte device lanes"))?)
        };
        let mut values: ValueTable<Option<(Loc, usize)>> =
            ValueTable::filled(g.values().len(), None);

        // Card 547b: one buffer per arena slot of the program's buffer plan (`Program::buffer_plan`) - never
        // one buffer per computed value. `load_entry` allocated the entry's shared buffers (POOT-1433); this
        // stage's slots live in the ones `arena_plan` assigned them.
        let buffer_plan = program.buffer_plan();
        let mut stage_arena = StageArena {
            slots: arena_slots,
            stage_buffers: arena_plan.stage_buffers(stages.len()),
            views: arena,
            made: arena_views,
        };

        macro_rules! push_local {
            ($name:expr, $role:expr, $storage:expr, $shape:expr) => {{
                let (buffer, _bytes, elems) = self.allocate($name, $role, $storage, $shape)?;
                (Loc::Local(LocalBuffer::push(locals, buffer)), elems)
            }};
        }

        let chunks = binder::chunks(g.inputs().iter().filter_map(|&id| {
            let meta = g.meta(id);
            (meta.storage == Storage::Const)
                .then(|| Some((id, meta.weight()?, meta.aval.shape.as_slice())))
                .flatten()
        }))?;
        for &id in g.inputs() {
            let meta = g.meta(id);
            let storage = storage_of(id);
            let (loc, elems) = match meta.storage {
                Storage::State => {
                    let name = meta
                        .name()
                        .ok_or(LoadError::UnnamedConst { value: id })?
                        .into_owned();
                    let role = g
                        .state_role(id)
                        .expect("a validated graph gives every state input a role");
                    let (idx, elems) = self.state_buffer(
                        exe,
                        name,
                        meta.aval.clone(),
                        role,
                        meta.range(),
                        storage,
                    )?;
                    (Loc::State(idx), elems)
                }
                Storage::Const => {
                    let name = meta.name().ok_or(LoadError::UnnamedConst { value: id })?;
                    let (idx, elems) =
                        self.weight_buffer(exe, id, &name, meta, chunks.get(&id), storage)?;
                    (Loc::Weight(idx), elems)
                }
                Storage::Computed(computed) => {
                    let tensor = computed.tensor();
                    let dtype = tensor.dtype();
                    let bytes: Vec<u8> = match (tensor.as_f32(), tensor.as_i32()) {
                        (Some(words), _) => words.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        (_, Some(words)) => words.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        (None, None) => {
                            unreachable!("a computed constant materializes as F32 or I32")
                        }
                    };
                    let encoded =
                        crate::lanes::encode_host(dtype, &bytes, storage).ok_or_else(|| {
                            LoadError::WeightFormat {
                                name: format!("computed {id}"),
                                stored: format!("{dtype:?}"),
                                planned: storage,
                            }
                        })?;
                    let (loc, elems) = push_local!(
                        &format!("computed constant {id}"),
                        BufferRole::Input,
                        storage,
                        &meta.aval.shape
                    );
                    crate::device::write_slice(
                        &mut self.device,
                        resolve::<D>(loc, locals, stage_arena.views, &Held::none()),
                        0,
                        &encoded,
                    )
                    .map_err(device_error(label))?;
                    (loc, elems)
                }
                Storage::Slot(Slot::Owned(role)) if role == HOSTED_ROWS => {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(LoadError::UnkeyedSlot { value: id })?;
                    if let Some(shared) = hosted_slots.iter().find(|slot| slot.key == key) {
                        // Another stage of the entry reads the same rows: one buffer.
                        (Loc::Local(shared.buffer), shared.elems)
                    } else {
                        // The program's site names the carrier the host copies the rows from.
                        let source = part
                            .hosted
                            .iter()
                            .flat_map(|site| &site.rows)
                            .find(|rows| rows.slot == key)
                            .map(|rows| rows.source.as_str())
                            .ok_or_else(|| LoadError::HostedUndeclared { key: key.clone() })?;
                        let table = self
                            .loaded(exe)?
                            .binder
                            .hosted_table(id, source, &meta.aval, storage)?;
                        self.loaded(exe)?.binder.release_hosted(&table);
                        let name = format!("hosted rows {source}");
                        let (buffer, elems, storage) = match table.packed_words(&meta.aval) {
                            // A packed carrier is `u32` words whatever the slot's declared I8 type.
                            Some(words) => {
                                let buffer = self.allocate_arena_slot(
                                    &name,
                                    BufferRole::Input,
                                    BufferStorage::i32(),
                                    words,
                                )?;
                                (
                                    LocalBuffer::push(locals, buffer),
                                    words,
                                    BufferStorage::i32(),
                                )
                            }
                            None => {
                                let (buffer, _bytes, elems) = self.allocate(
                                    &name,
                                    BufferRole::Input,
                                    storage,
                                    &meta.aval.shape,
                                )?;
                                (LocalBuffer::push(locals, buffer), elems, storage)
                            }
                        };
                        hosted_slots.push(HostedSlot {
                            key,
                            table,
                            storage,
                            buffer,
                            elems,
                        });
                        (Loc::Local(buffer), elems)
                    }
                }
                Storage::Slot(Slot::Owned(role))
                    if role == poot_graph_plan::EXPERT_POOL
                        || role == poot_graph_plan::EXPERT_POOL_MAP =>
                {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(LoadError::UnkeyedSlot { value: id })?;
                    let &index = pooled.get(&key).ok_or(LoadError::PoolUndeclared { key })?;
                    (
                        Loc::Resident(index),
                        self.loaded(exe)?.resident[index].elems,
                    )
                }
                Storage::Slot(_) => {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(LoadError::UnkeyedSlot { value: id })?;
                    if let Some(link) = links
                        .iter()
                        .find(|link| link.to == stage && link.id.slot_key() == key)
                    {
                        // A boundary: the producing stage's buffer, bound with no copy.
                        *exported
                            .get(&link.id)
                            .ok_or(LoadError::BoundaryUnresolved { id: link.id, stage })?
                    } else if let Some(transfer) = part
                        .transfers
                        .iter()
                        .find(|transfer| transfer.to == stage && transfer.id.slot_key() == key)
                    {
                        // A boundary produced on another device: a buffer of this device the
                        // transfer's row writes, in the storage both sides agreed on.
                        if transfer.storage != storage || transfer.aval != meta.aval {
                            return Err(LoadError::SlotConflict { key }.into());
                        }
                        let (loc, elems) = push_local!(
                            &format!("import {key:?}"),
                            BufferRole::Staging,
                            storage,
                            &meta.aval.shape
                        );
                        let Loc::Local(buffer) = loc else {
                            unreachable!("push_local! always returns Loc::Local")
                        };
                        imports.push(ImportBuffer {
                            row: transfer.row,
                            buffer,
                        });
                        (loc, elems)
                    } else if let Some(shared) = slots.iter().find(|slot| slot.key == key) {
                        // The same slot declared by an earlier stage: one host-written buffer.
                        if shared.aval != meta.aval
                            || shared.storage != storage
                            || shared.range != meta.range()
                        {
                            return Err(LoadError::SlotConflict { key }.into());
                        }
                        (Loc::Local(shared.buffer), elems_of(id)?)
                    } else {
                        let (loc, elems) = push_local!(
                            &format!("input slot {key:?}"),
                            BufferRole::Input,
                            storage,
                            &meta.aval.shape
                        );
                        let Loc::Local(buffer) = loc else {
                            unreachable!("push_local! always returns Loc::Local")
                        };
                        slots.push(BoundSlot {
                            key,
                            aval: meta.aval.clone(),
                            storage,
                            buffer,
                            range: meta.range(),
                        });
                        (loc, elems)
                    }
                }
                Storage::Device => {
                    return Err(LoadError::Unimplemented("a Device-storage graph input").into());
                }
            };
            values[id] = Some((loc, elems));
        }

        // Donation: a state update written straight into its state buffer. Every backend donates
        // unconditionally when the state-commit plan says so: there is no
        // `Device::in_place_donation` capability to ask.
        let commit_plan = program.state_commit();

        let max_artifact_bytes = program.limits().max_artifact_bytes;
        self.ensure_copy_kernel()?;
        // The region each equation belongs to, if any.
        let mut region_of: Vec<Option<usize>> = vec![None; g.eqns().len()];
        for (index, region) in program.regions().iter().enumerate() {
            for member in region.members() {
                region_of[member] = Some(index);
            }
        }
        // The side outputs of each multi-output region, by the region's result, in side-output order (POOT-1456):
        // the buffers its dispatch writes between its reads and its output.
        let mut side_outputs: HashMap<ValueId, Vec<(usize, ValueId)>> = HashMap::new();
        for eqn in g.eqns() {
            if let (OpKind::SideOutput { index, .. }, [Operand::Value(region)]) =
                (&eqn.op, eqn.inputs.as_slice())
            {
                side_outputs
                    .entry(*region)
                    .or_default()
                    .push((*index, eqn.out));
            }
        }
        for sides in side_outputs.values_mut() {
            sides.sort_unstable();
        }
        let mut steps = Vec::new();
        // Where a view's window starts in its root's buffer, and the root a view reads: set where a `Plan::View`
        // binds, carried through an alias, zero for every value that owns its buffer.
        let mut offsets: ValueTable<Offset> =
            ValueTable::filled(g.values().len(), Offset::default());
        let mut view_roots: ValueTable<Option<ValueId>> =
            ValueTable::filled(g.values().len(), None);
        for (eqn_index, (eqn, plan)) in program.planned().enumerate() {
            let operand = |values: &ValueTable<Option<(Loc, usize)>>,
                           v: ValueId|
             -> Result<(Loc, usize), ExecError> {
                values[v].ok_or(LoadError::Unimplemented("use before def").into())
            };
            // Card 547b: each operand's own `(Loc, elems)` pair, exactly as it was recorded when
            // that value was bound or computed above - never re-derived here, so a packed-source
            // const's own uploaded word count is carried through unchanged - with the offset a view of
            // it binds at.
            let operands_with_elems = |values: &ValueTable<Option<(Loc, usize)>>,
                                       offsets: &ValueTable<Offset>,
                                       eqn: &Eqn|
             -> Result<Vec<Bound>, ExecError> {
                value_ids(eqn)
                    .into_iter()
                    .map(|v| {
                        let (loc, elems) = operand(values, v)?;
                        Ok(Bound {
                            loc,
                            offset: offsets[v],
                            elems,
                        })
                    })
                    .collect()
            };
            // A region runs as one invocation, at the position of its last equation: its other equations
            // materialize nothing here, and every value it returns is placed when its step is built.
            if let Some(region) = region_of[eqn_index].map(|region| &program.regions()[region]) {
                if eqn_index + 1 != region.members().end {
                    continue;
                }
                let (kernel, launch) = match self.device.target() {
                    Target::Npu(_) => self.region_kernel(program, region, max_artifact_bytes)?,
                    Target::Gpu { .. } => {
                        return Err(
                            LoadError::Unimplemented("a region program on a GPU target").into()
                        );
                    }
                };
                // The region's bindings, in the order its shape ABI declares them: what it reads, then what
                // it returns. The dispatch's `output` is the last one; the others returned ride in `inputs`
                // after the reads, and the artifact's ABI says which of the arguments the region writes.
                let mut args = Vec::with_capacity(region.reads().len() + region.writes().len());
                for &read in region.reads() {
                    args.push(Bound::whole(operand(&values, read)?));
                }
                for &write in region.writes() {
                    let loc = out_loc(
                        OutLocArgs {
                            out: write,
                            storage: storage_of(write),
                            commit_plan,
                            buffer_plan,
                        },
                        &values,
                        &self.device,
                        &mut stage_arena,
                    )?;
                    let placed = (loc, elems_of(write)?);
                    values[write] = Some(placed);
                    args.push(Bound::whole(placed));
                }
                let output = args
                    .pop()
                    .ok_or(LoadError::Unimplemented("a region that returns no value"))?;
                let work = region
                    .members()
                    .map(|member| region_member_work(g, &g.eqns()[member]))
                    .sum();
                let members = region.members();
                steps.push(LoadedStep {
                    kernel,
                    inputs: args,
                    output,
                    launch,
                    work,
                    kind_name: "region",
                    label: format!("region[{}..{}]", members.start, members.end),
                });
                continue;
            }
            match plan {
                Plan::Alias(source) => {
                    values[eqn.out] = Some(operand(&values, *source)?);
                    offsets[eqn.out] = offsets[*source];
                    view_roots[eqn.out] = view_roots[*source];
                }
                Plan::View {
                    src,
                    bound,
                    strides,
                    offset,
                } => {
                    // The plan's layout is over the root's buffer from its first element, whatever chain of views
                    // led here: bind the root, not the value the view was cut from.
                    let root = view_roots[*src].unwrap_or(*src);
                    let (loc, root_elems) = operand(&values, root)?;
                    let at = view_offset(storage_of(root), root_elems, *bound)?;
                    // A reader of layouts indexes the root up to the end of its buffer; a dense view with no
                    // residual offset is read like a materialized value of its own length.
                    let shape = &g.aval(eqn.out).shape;
                    let elems = if *offset == 0 && poot_graph_plan::is_dense_view(strides, shape) {
                        elems_of(eqn.out)?
                    } else {
                        root_elems - at.elems
                    };
                    values[eqn.out] = Some((loc, elems));
                    offsets[eqn.out] = at;
                    view_roots[eqn.out] = Some(root);
                }
                // `package` puts every node of a graph artifact in the program's one region, and the
                // walk above handled it.
                Plan::Graph => {
                    return Err(LoadError::Unimplemented("a graph node outside any region").into());
                }
                // The region's dispatch placed this buffer and writes it.
                Plan::SideOutput { .. } => {
                    if values[eqn.out].is_none() {
                        return Err(LoadError::Unimplemented(
                            "a side output its region's dispatch did not write",
                        )
                        .into());
                    }
                }
                Plan::Dispatches(dispatches) => {
                    let output_loc = out_loc(
                        OutLocArgs {
                            out: eqn.out,
                            storage: storage_of(eqn.out),
                            commit_plan,
                            buffer_plan,
                        },
                        &values,
                        &self.device,
                        &mut stage_arena,
                    )?;
                    let output = (output_loc, elems_of(eqn.out)?);
                    let operands = operands_with_elems(&values, &offsets, eqn)?;
                    // A multi-output region's side outputs: placed here, where its dispatch writes them, and named by
                    // their projections after it (POOT-1456).
                    let mut sides = Vec::new();
                    for &(_, side) in side_outputs.get(&eqn.out).into_iter().flatten() {
                        let loc = out_loc(
                            OutLocArgs {
                                out: side,
                                storage: storage_of(side),
                                commit_plan,
                                buffer_plan,
                            },
                            &values,
                            &self.device,
                            &mut stage_arena,
                        )?;
                        let placed = (loc, elems_of(side)?);
                        values[side] = Some(placed);
                        sides.push(Bound::whole(placed));
                    }
                    // A scratch buffer is an arena slot of this equation's own index, bound through the view
                    // of its slot as its declared storage; its element count is the declared one, never the
                    // slot's capacity (the slot is shared with other layers' scratch and values).
                    let mut scratch = Vec::with_capacity(dispatches.scratch().len());
                    for (index, decl) in dispatches.scratch().iter().enumerate() {
                        let id = poot_graph_plan::ScratchId::new(index as u32);
                        let slot = buffer_plan.scratch_slot(eqn_index, id).ok_or(
                            LoadError::Unimplemented(
                                "a scratch buffer the buffer plan never colored",
                            ),
                        )?;
                        let loc = stage_arena.bind(&self.device, slot, decl.storage())?;
                        scratch.push((loc, decl.elems()));
                    }
                    let scratch_of =
                        |id: poot_graph_plan::ScratchId| -> Result<(Loc, usize), ExecError> {
                            scratch.get(id.index() as usize).copied().ok_or(
                                LoadError::Unimplemented("a dispatch binds an undeclared scratch")
                                    .into(),
                            )
                        };
                    for dispatch in dispatches.iter() {
                        let (body, launch) = (dispatch.body(), dispatch.launch());
                        let (kernel, launch_kind) = match self.device.target() {
                            Target::Gpu { .. } => (
                                self.kernel(dispatch.key(), body, max_artifact_bytes)?,
                                LaunchKind::Grid {
                                    threads: launch.grid,
                                    workgroup: body.workgroup_size,
                                },
                            ),
                            // `package` puts every dispatching equation of an NPU program in a region, and
                            // the walk above handled those.
                            Target::Npu(_) => {
                                return Err(LoadError::Unimplemented(
                                    "an NPU runs regions, not per-equation kernels",
                                )
                                .into());
                            }
                        };
                        let binding = dispatch.binding();
                        let output = Bound::whole(match binding.write() {
                            Sink::Out => output,
                            Sink::Scratch(id) => scratch_of(id)?,
                        });
                        let mut inputs = Vec::with_capacity(binding.reads().len() + 1);
                        for source in binding.reads() {
                            inputs.push(match *source {
                                Source::Operand(operand) => {
                                    *operands.get(operand).ok_or(LoadError::Unimplemented(
                                        "a dispatch binds an operand its equation lacks",
                                    ))?
                                }
                                Source::Scratch(id) => Bound::whole(scratch_of(id)?),
                            });
                        }
                        if !launch.meta.is_empty() {
                            let meta_loc = self.meta_buffer(&launch.meta, locals)?;
                            inputs.push(Bound::whole((meta_loc, launch.meta.len())));
                        }
                        // The side writes ride after the reads and the metadata, before the output, as the kernel
                        // declares them.
                        if binding.side_writes() > 0 {
                            if binding.side_writes() != sides.len() {
                                return Err(LoadError::Unimplemented(
                                    "a dispatch writes other side outputs than its region projects",
                                )
                                .into());
                            }
                            inputs.extend(sides.iter().copied());
                        }
                        steps.push(LoadedStep {
                            kernel,
                            inputs,
                            output,
                            launch: launch_kind,
                            work: dispatch.work(),
                            kind_name: eqn.op.kind_name(),
                            label: dispatch.label().to_string(),
                        });
                    }
                    values[eqn.out] = Some(output);
                }
            }
        }

        // The state commit: every non-identity edge not donated at its producer is an explicit copy,
        // after the step's dispatches. `preserve_output` snapshots the primary output
        // first when it aliases a destination the copies would otherwise overwrite before it is read.
        let mut commits = Vec::new();
        for (state_input, state_output) in g.state() {
            let dst = values[state_input].expect("state bound").0;
            let src = values[state_output]
                .ok_or(LoadError::Unimplemented("unmaterialized state output"))?
                .0;
            if src == dst {
                continue;
            }
            commits.push(Commit {
                src,
                src_offset: offsets[state_output].bytes,
                dst,
            });
        }

        // Exports: the buffer each boundary value lives in, handed to the stages that read it. The
        // buffer plan gave every export root a slot of its own, so no later equation reuses it.
        // `compile_staged` refuses a boundary that views carried state; the check here is the
        // invariant for a program assembled some other way.
        if let Some((id, state)) = program.export_aliasing_state() {
            return Err(LoadError::BoundaryAliasesState { id, state }.into());
        }
        for export in g.exports() {
            let placed =
                values[export.value].ok_or(LoadError::ExportUnmaterialized { id: export.id })?;
            exported.insert(export.id, placed);
            export_lanes.insert(export.id, storage_of(export.value));
            for transfer in part
                .transfers
                .iter()
                .filter(|transfer| transfer.from == stage && transfer.id == export.id)
            {
                outgoing.push(OutgoingLoad {
                    row: transfer.row,
                    stage: stages.len(),
                    loc: placed.0,
                    bytes: usize::try_from(transfer.bytes)
                        .map_err(|_| LoadError::Unimplemented("a transfer larger than usize"))?,
                });
            }
        }

        let output = values[g.result()]
            .ok_or(LoadError::Unimplemented("unmaterialized output"))?
            .0;
        let preserve_output = if commit_plan.preserve_output {
            let (buf, _bytes, _elems) = self.allocate(
                &format!("stage {stage:?} preserved output"),
                BufferRole::Output,
                storage_of(g.result()),
                &g.aval(g.result()).shape,
            )?;
            Some(Loc::Local(LocalBuffer::push(locals, buf)))
        } else {
            None
        };
        let output_bytes = storage_of(g.result())
            .device_elems(&g.aval(g.result()).shape)
            .ok_or(LoadError::Unimplemented("E4M3/raw-byte device lanes"))?
            * storage_of(g.result()).element().byte_width();
        let output_host = host_dtype(storage_of(g.result()))
            .map(|dtype| (dtype, g.aval(g.result()).shape.clone()));

        let validation_layout = program.validation().layout.clone();
        let mut validation_sources = Vec::new();
        for source in &program.validation().sources {
            let loc = values[source.value]
                .ok_or(LoadError::Unimplemented("validation source unmaterialized"))?
                .0;
            validation_sources.push((loc, source.lane_count));
        }

        stages.push(StageRun {
            id: stage,
            recording: None,
            recordings: 0,
            replays: 0,
            steps,
            commits,
            output,
            preserve_output,
        });
        validations.push(ValidationLoad {
            layout: validation_layout,
            sources: validation_sources,
        });
        // The last stage loaded is the final one: its output is the entry's.
        *entry_output = Some(OutputLoad {
            loc: preserve_output.unwrap_or(output),
            bytes: output_bytes,
            host: output_host,
        });
        Ok(())
    }

    fn meta_buffer(&mut self, meta: &[u32], locals: &mut Vec<D::Buffer>) -> Result<Loc, ExecError> {
        let label = self.device.backend_name();
        let storage = BufferStorage::dense(
            poot_target::ElementKind::I32,
            poot_target::LogicalDType::RawBytes,
        );
        // Not `self.allocate`: a meta buffer's "elements" are already native raw-byte words (the
        // plan's own dims/length metadata), never a logical value `device_elems` lane-encodes - the
        // E4M3/raw-byte refusal that function applies to graph *values* does not apply here.
        let elems = meta.len().max(1);
        let buffer = self.allocate_arena_slot("plan metadata", BufferRole::Meta, storage, elems)?;
        crate::device::write_slice(&mut self.device, &buffer, 0, bytemuck::cast_slice(meta))
            .map_err(device_error(label))?;
        Ok(Loc::Local(LocalBuffer::push(locals, buffer)))
    }

    /// The executable's state buffer for (name, aval, storage), allocated zeroed on first
    /// declaration. The same name with another aval or storage is a typed refusal
    /// (SC-004). Returns `(index, elems)`: a state buffer is never arena-shared, so
    /// `elems` is always this buffer's exact native device-element count (Card 547b).
    fn state_buffer(
        &mut self,
        exe: ExecutableId,
        name: String,
        aval: TensorType,
        role: StateRole,
        range: Option<poot_graph_ir::IndexRange>,
        storage: BufferStorage,
    ) -> Result<(usize, usize), ExecError> {
        if let Some((index, existing)) = self
            .loaded(exe)?
            .state
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == name)
        {
            if existing.aval != aval || existing.storage != storage {
                return Err(BindError::StateSchema {
                    name,
                    expected: existing.aval.clone(),
                    got: aval,
                }
                .into());
            }
            return Ok((index, existing.elems));
        }
        let (buffer, bytes, elems) =
            self.allocate(&name, BufferRole::State, storage, &aval.shape)?;
        let state = &mut self.loaded(exe)?.state;
        state.push(StateBuffer {
            name,
            aval,
            role,
            range,
            storage,
            bytes,
            elems,
            buffer,
        });
        Ok((state.len() - 1, elems))
    }

    /// The writer for one weight upload, built once (the allocation and the write both use it) after checking
    /// the upload can land in its planned lane: nothing is read from the store and nothing is allocated yet, so a weight
    /// with no encoding is refused before it costs a buffer. A packed source is its stored bytes as `u32` words
    /// (SC-016). The bytes are checked as the write reads them ([`binder::WeightWriter::finish`]).
    fn weight_writer(
        &mut self,
        exe: ExecutableId,
        bytes: &binder::ConstBytes,
        name: &str,
        aval: &TensorType,
        storage: BufferStorage,
        finite_in_f16: bool,
    ) -> Result<binder::WeightWriter, ExecError> {
        let evict = self.device.unified_memory();
        let writer = self
            .loaded(exe)?
            .binder
            .writer(bytes, &aval.shape, storage, evict, finite_in_f16)
            .map_err(|error| encode_error(error, bytes, name, storage))?;
        self.weight_bytes_read += bytes.stored_len() as u64;
        Ok(writer)
    }

    /// The executable's resident buffer for const `name` (input `value`, declared `aval`) in
    /// `storage`, uploaded on first use by any executable. The executable's
    /// [`WeightBinder`] resolves the const to stored byte runs; the store generations of those runs
    /// and the storage are the residency key, so two consts that read the same bytes (a tied head
    /// over the embedding) and two executables over one shared payload share one upload. A packed
    /// source never dequantizes or re-encodes: its bytes upload as the device's own `u32` words
    /// (SC-016). Returns `(index, elems)`: a weight buffer is never arena-shared, and
    /// a packed source's own uploaded `u32`-word count is not a function of its declared
    /// `TensorType` (Card 547b) - so `elems` is always this buffer's own real native device-element
    /// count, computed once here and recorded in the [`ResidentWeight`] every later dedup hit reads
    /// back unchanged.
    fn weight_buffer(
        &mut self,
        exe: ExecutableId,
        value: ValueId,
        name: &str,
        meta: &ValueMeta,
        chunk: Option<&binder::Chunk>,
        storage: BufferStorage,
    ) -> Result<(usize, usize), ExecError> {
        let aval = &meta.aval;
        let loaded = self.loaded(exe)?;
        let bytes = loaded.binder.const_bytes(value, name, aval, chunk)?;
        let bound = meta.bound();
        let key = Residency {
            runs: bytes
                .spans
                .iter()
                .map(|span| (span.generation, span.role, span.bytes.clone()))
                .collect(),
            storage,
        };
        if let Some(resident) = self.residency.get(&key).and_then(Weak::upgrade) {
            // The bytes may be resident under another executable that declared no bound or another one, and this
            // graph's declaration is what its consumers rely on: a resident copy that has not met it is checked
            // here, and one that has is not read again.
            if let Some(bound) = bound
                && !resident.is_verified(bound)
            {
                self.loaded(exe)?.binder.check_bound(name, &bytes, bound)?;
                resident.record_verified(bound);
            }
            let elems = resident.elems;
            let loaded = self.loaded(exe)?;
            loaded.weights.push(resident);
            return Ok((loaded.weights.len() - 1, elems));
        }
        let packed = matches!(
            bytes.stored,
            StoredAs::PackedSource | StoredAs::PackedStackSource { .. }
        );
        if let StoredAs::Dense(dtype) = bytes.stored {
            // The graph declares the checkpoint's dtype for the weight; any stored/declared difference is the
            // tracer's and is refused.
            if dtype != meta.aval.dtype {
                return Err(LoadError::WeightDtype {
                    name: name.to_string(),
                    stored: dtype,
                    declared: meta.aval.dtype,
                }
                .into());
            }
            if crate::lanes::encoding_of(dtype, storage).is_none() {
                return Err(LoadError::WeightFormat {
                    name: name.to_string(),
                    stored: format!("{dtype:?}"),
                    planned: storage,
                }
                .into());
            }
        }
        // A generated kernel's packed-source argument always reads `u32` words (Card 642, dquant.md D9),
        // regardless of this value's declared I8/RawBytes logical dtype, padded by one zero word
        // (`poot_quant::packed_source_words`, the one definition of this layout).
        let packed_words = bytes.stored_len().div_ceil(4) + 1;
        // The bound's one pass over the bytes is the upload's own read where the upload reads them and the bound is
        // one the writer checks; otherwise (a bound on an index table, a device that uploads sizes only) it is
        // a read of its own, so no bound goes unchecked.
        let upload = self.device.weight_upload();
        let fused = bound.filter(|&bound| {
            matches!(upload, WeightUpload::Bytes) && binder::WeightWriter::can_check(&bytes, bound)
        });
        if let Some(bound) = bound
            && fused.is_none()
        {
            self.loaded(exe)?.binder.check_bound(name, &bytes, bound)?;
        }
        let writer = match upload {
            WeightUpload::Bytes => {
                Some(self.weight_writer(exe, &bytes, name, aval, storage, fused.is_some())?)
            }
            WeightUpload::SizeOnly => None,
        };
        let label = self.device.backend_name();
        let (buffer, elems) = if packed {
            // A packed source's device buffer is always `u32` words (Card 642), never this value's
            // declared I8/RawBytes logical storage (`BufferStorage::device_elems` explicitly
            // refuses that lane): bypass `self.allocate`'s value-lane gate exactly as `meta_buffer`
            // does, sized and typed by the packed word count rather than `storage`/`aval.numel()`.
            let buffer = self.allocate_arena_slot(
                name,
                BufferRole::Weight,
                BufferStorage::i32(),
                packed_words,
            )?;
            (buffer, packed_words)
        } else {
            let (buffer, _bytes, elems) =
                self.allocate(name, BufferRole::Weight, storage, &aval.shape)?;
            (buffer, elems)
        };
        if let Some(writer) = writer {
            self.device
                .write_with(&buffer, 0, writer.len(), &mut |range, out| {
                    writer.fill(range, out)
                })
                .map_err(device_error(label))?;
            // The upload's one read of the bytes also checked them: a refused weight is not published.
            writer.finish(name)?;
        }
        let resident = Arc::new(ResidentWeight {
            buffer,
            elems,
            verified: Mutex::new(bound.into_iter().collect()),
        });
        self.residency.insert(key, Arc::downgrade(&resident));
        let loaded = self.loaded(exe)?;
        loaded.weights.push(resident);
        Ok((loaded.weights.len() - 1, elems))
    }

    /// Match each input to exactly one slot (by `SlotKey`), check shape/count/dtype, write it. A hosted
    /// gather whose ids are a step input is filled from that input, which the entry accepts for it even when
    /// hosting dropped the slot itself.
    fn bind(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &[SlotKey],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            host_write_bytes,
            hosted_counters,
            ..
        } = self;
        let loaded = executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        let e = loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        // A late slot is bound by the caller's `LateInputs` after the stages before the late point; a
        // step that also binds it here has bound it twice.
        let mut seen: Vec<bool> = e
            .slots
            .iter()
            .map(|slot| late.contains(&slot.key))
            .collect();
        // CR30: validate every StepInput before writing any of them, so a later
        // input's refusal cannot leave an earlier input's write already on the device.
        let mut writes: Vec<(LocalBuffer, Vec<u8>)> = Vec::with_capacity(e.slots.len());
        // The step inputs a hosted gather reads its ids from: bound here as ordinary inputs when another
        // equation reads them too, and always read for the gather.
        let mut step_ids: Vec<(&SlotKey, Option<&crate::StepValue<'_>>)> = e
            .hosted
            .iter()
            .filter_map(|site| match &site.index {
                IndexSource::Step(key) => Some((key, None)),
                IndexSource::Device(_) => None,
            })
            .collect();
        for (key, value) in inputs.iter() {
            let feeds_hosted = step_ids.iter_mut().find(|(step_key, _)| *step_key == key);
            if let Some((_, taken)) = feeds_hosted
                && taken.replace(value).is_some()
            {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let feeds_hosted = step_ids.iter().any(|(step_key, _)| *step_key == key);
            let Some(index) = e.slots.iter().position(|slot| &slot.key == key) else {
                if feeds_hosted {
                    continue;
                }
                return Err(BindError::Unknown { key: key.clone() }.into());
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let slot = &e.slots[index];
            if key.role() == Slot::WriteMap {
                return Err(BindError::UncheckedWriteMap { key: key.clone() }.into());
            }
            let bytes = binder::check_and_encode(slot, value.shape, value.view)?;
            writes.push((slot.buffer, bytes));
        }
        for (key, map) in inputs.write_maps() {
            let Some(index) = e.slots.iter().position(|slot| &slot.key == key) else {
                return Err(BindError::Unknown { key: key.clone() }.into());
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let slot = &e.slots[index];
            if key.role() != Slot::WriteMap {
                return Err(BindError::NotAWriteMap { key: key.clone() }.into());
            }
            // The map's own constructor refused a repeated or out-of-pool slot. The slot's declared range
            // is still checked: a map checked against a larger pool than the graph's must not bind.
            let words = map.as_slice();
            let shape = [words.len()];
            let view =
                poot_tensor::HostView::new(DType::I32, words.len(), bytemuck::cast_slice(words))
                    .expect("an i32 slice is a whole number of words");
            let bytes = binder::check_and_encode(slot, &shape, view)?;
            writes.push((slot.buffer, bytes));
        }
        if let Some(missing) = seen.iter().position(|bound| !bound) {
            return Err(BindError::Missing {
                key: e.slots[missing].key.clone(),
            }
            .into());
        }
        let (mut hosted_rows, mut hosted_bytes) = (0u64, 0u64);
        for site in &e.hosted {
            let IndexSource::Step(key) = &site.index else {
                continue;
            };
            let value = step_ids
                .iter()
                .find_map(|(step_key, value)| (*step_key == key).then_some(*value))
                .flatten()
                .ok_or_else(|| BindError::Missing { key: key.clone() })?;
            if value.view.dtype() != DType::I32 {
                return Err(BindError::Lane {
                    key: key.clone(),
                    expected: DType::I32,
                    got: value.view.dtype(),
                }
                .into());
            }
            let ids: Vec<i32> = value
                .view
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            if ids.len() != site.ids {
                return Err(BindError::ElementCount {
                    key: key.clone(),
                    expected: site.ids,
                    got: ids.len(),
                }
                .into());
            }
            let gathered = gather_hosted(&loaded.binder, e, site, &ids)?;
            hosted_rows += ids.len() as u64;
            hosted_bytes += gathered
                .iter()
                .map(|(_, bytes)| bytes.len() as u64)
                .sum::<u64>();
            writes.extend(gathered);
        }
        for (buffer, bytes) in writes {
            host_write(device, host_write_bytes, buffer.of(&e.locals), &bytes)
                .map_err(device_error(label))?;
        }
        hosted_counters.rows += hosted_rows;
        hosted_counters.bytes += hosted_bytes;
        Ok(())
    }

    /// Walk one stage into the device: every dispatch, then the state commit. Each dispatch's asserted
    /// lengths are checked against the buffers bound to them first ([`check_arg_lengths`]), so no device
    /// is handed a length its buffer cannot hold.
    fn walk(
        device: &mut D,
        kernels: &[D::Kernel],
        stage: &StageRun<D>,
        buffers: (&[D::Buffer], &[D::Buffer]),
        held: &Held<'_, D>,
    ) -> Result<(), ExecError> {
        let (locals, arena) = buffers;
        let at = |loc| resolve::<D>(loc, locals, arena, held);
        let on_device = device_error(device.backend_name());
        for step in &stage.steps {
            let arg = |bound: &Bound| Arg {
                buffer: at(bound.loc),
                offset: bound.offset.bytes,
                elems: bound.elems,
            };
            let inputs: Vec<Arg<'_, D>> = step.inputs.iter().map(arg).collect();
            let output = arg(&step.output);
            let starts = step
                .inputs
                .iter()
                .chain(std::iter::once(&step.output))
                .map(|bound| bound.offset.elems);
            check_arg_lengths(device, &inputs, &output, starts)?;
            device
                .dispatch(Dispatch {
                    kernel: &kernels[step.kernel],
                    inputs: &inputs,
                    output,
                    launch: step.launch,
                    work: step.work,
                })
                .map_err(&on_device)?;
        }
        // The two-phase commit: the primary output is snapshotted now, after every
        // dispatch has computed its final value but before any commit copy overwrites the buffer it
        // aliases; the commits themselves run as a simultaneous assignment immediately after.
        if let Some(preserve) = stage.preserve_output {
            device
                .copy(at(stage.output), 0, at(preserve))
                .map_err(&on_device)?;
        }
        for commit in &stage.commits {
            device
                .copy(at(commit.src), commit.src_offset, at(commit.dst))
                .map_err(&on_device)?;
        }
        Ok(())
    }

    /// Run `entry`'s transaction (begin, walk, finish) as one scoped unit: on any failure, abort
    /// exactly once and classify the outcome (core review CR30). `mutate` is true once the walk may
    /// have written donated state or a commit copy (anything past `begin`): a failure there marks
    /// the executable `NeedsReset`, never silently retried.
    fn run_transaction(
        &mut self,
        exe: ExecutableId,
        entry_idx: usize,
        stage_idx: usize,
        walk_recording: bool,
        seams: &mut dyn StageSeams<D>,
    ) -> Result<D::Recording, ExecError> {
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let error = device_error(label);
        if let Err(e) = self.device.begin() {
            self.abort_after_failure(exe, false);
            return Err(error(e));
        }
        let Self {
            executables,
            device,
            kernels,
            ..
        } = self;
        // CR30: an unknown handle after a successful `begin` still leaves an
        // open recording, so it must abort the same way a walk/finish failure does, not bypass
        // `abort_after_failure` through an early `?`.
        let loaded = match executables.get_mut(exe.index()).and_then(Option::as_mut) {
            Some(loaded) => loaded,
            None => {
                self.abort_after_failure(exe, false);
                return Err(LoadError::UnknownHandle.into());
            }
        };
        let held = Held::of(loaded);
        let Some(e) = loaded.entries.get(entry_idx).and_then(Option::as_ref) else {
            self.abort_after_failure(exe, false);
            return Err(LoadError::UnknownHandle.into());
        };
        let stage = &e.stages[stage_idx];
        let buffers = (e.locals.as_slice(), e.arena.as_slice());
        if let Err(walk_err) = Self::walk(device, kernels, stage, buffers, &held) {
            self.abort_after_failure(exe, walk_recording);
            return Err(walk_err);
        }
        let outgoing: Vec<Outgoing<'_, D>> = e
            .outgoing
            .iter()
            .filter(|out| out.stage == stage_idx)
            .map(|out| Outgoing {
                row: out.row,
                buffer: resolve::<D>(out.loc, buffers.0, buffers.1, &held),
                bytes: out.bytes,
            })
            .collect();
        // The seams run inside the one transaction: a failure aborts it exactly as a failed dispatch
        // does, and the recording the walk makes is the only one the stage has.
        if let Err(seam_err) = seams.after_walk(device, &outgoing) {
            self.abort_after_failure(exe, walk_recording);
            return Err(error(seam_err));
        }
        match self.device.finish() {
            Ok(recording) => Ok(recording),
            Err(finish_err) => {
                self.abort_after_failure(exe, walk_recording);
                Err(error(finish_err))
            }
        }
    }

    /// Call `Device::abort` exactly once; poison the engine if it fails, and mark the executable
    /// `NeedsReset` when the failed transaction may have mutated state (core review CR30).
    fn abort_after_failure(&mut self, exe: ExecutableId, may_have_mutated_state: bool) {
        if self.device.abort().is_err() {
            self.poisoned = true;
        }
        if may_have_mutated_state && let Some(Some(loaded)) = self.executables.get_mut(exe.index())
        {
            loaded.needs_reset = true;
        }
    }

    /// Record every stage of `entry` that is not recorded yet, then replay every stage in order.
    /// Returns the entry's replay count.
    ///
    /// Recording is all-or-nothing: the stages record into a scratch list and are published
    /// together, so a failure in any stage (after which `Device::abort` ran exactly once) leaves
    /// the entry with no recording at all. Capture executes nothing, so a recording failure never
    /// marks the executable dirty. A replay failure may have run earlier stages' commits and does.
    fn enqueue(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<u64, ExecError> {
        self.record_if_needed(exe, entry)?;
        self.replay_stages(exe, entry, sync, late)?;
        self.count_replay(exe, entry)?;
        Ok(self.loaded_entry(exe, entry)?.replays)
    }

    /// Record every stage of `entry` that is not recorded yet; see [`Self::enqueue`] for the contract.
    fn record_if_needed(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        let stage_count = {
            let e = self.loaded_entry(exe, entry)?;
            if e.stages.iter().any(|stage| stage.recording.is_some()) {
                0
            } else {
                e.stages.len()
            }
        };
        if stage_count > 0 {
            let mut recorded = Vec::with_capacity(stage_count);
            for stage_idx in 0..stage_count {
                recorded.push(self.run_transaction(
                    exe,
                    entry.index(),
                    stage_idx,
                    false,
                    &mut NoSeams,
                )?);
            }
            let loaded = self.loaded(exe)?;
            let e = loaded
                .entries
                .get_mut(entry.index())
                .and_then(Option::as_mut)
                .ok_or(LoadError::UnknownHandle)?;
            for (stage, recording) in e.stages.iter_mut().zip(recorded) {
                stage.recording = Some(recording);
                stage.recordings += 1;
            }
        }
        Ok(())
    }

    /// Replay every stage of `entry` in order. After a stage that has a sync point the device is
    /// drained, the host reads what the point names and answers with writes, and those land before
    /// the next stage is replayed. A device failure aborts and marks the executable `NeedsReset`; so
    /// does a host or write failure, since the stages already replayed committed state the rest of
    /// the step would have.
    fn replay_stages(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<(), ExecError> {
        self.begin_replays(exe)?;
        self.replay_entry(exe, entry, sync, late)
    }

    /// Enqueue every stage of `entry` in order, with the late inputs and host syncs its program has.
    fn replay_entry(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<(), ExecError> {
        let (stage_count, late_after) = {
            let e = self.loaded_entry(exe, entry)?;
            (e.stages.len(), e.late_after)
        };
        // A program with no late point binds its late inputs before anything runs.
        if late_after.is_none() {
            self.bind_late(exe, entry, late)?;
        }
        for stage_idx in 0..stage_count {
            self.replay_stage(exe, entry, stage_idx)?;
            if late_after == Some(stage_idx) {
                // The stages before the late point are on the device: the host builds what the rest
                // reads. A failure leaves them enqueued, like a failed sync.
                if let Err(err) = self.bind_late(exe, entry, late) {
                    self.mark_needs_reset(exe);
                    return Err(err);
                }
            }
            let due: Vec<usize> = self
                .loaded_entry(exe, entry)?
                .syncs
                .iter()
                .enumerate()
                .filter(|(_, sync_point)| sync_point.after == stage_idx)
                .map(|(index, _)| index)
                .collect();
            for index in due {
                if let Err(err) = self.run_sync(exe, entry, index, sync) {
                    // Whatever failed, an earlier stage already ran: the step is not complete.
                    self.mark_needs_reset(exe);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Ask `late` for its values and write each into its slot, validated like any bound input: every key
    /// must be a slot of the entry and the values must be exactly the keys, one each.
    fn bind_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        late: &mut dyn LateInputs,
    ) -> Result<(), ExecError> {
        if late.keys().is_empty() {
            return Ok(());
        }
        let values = late.build()?;
        let keys = late.keys();
        if values.len() != keys.len() {
            return Err(BindError::LateValues {
                keys: keys.len(),
                values: values.len(),
            }
            .into());
        }
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            host_write_bytes,
            ..
        } = self;
        let loaded = executables
            .get(exe.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        let e = loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        let mut writes = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(&values) {
            let slot = e
                .slots
                .iter()
                .find(|slot| &slot.key == key)
                .ok_or_else(|| BindError::Unknown { key: key.clone() })?;
            let bytes = binder::check_and_encode(slot, value.shape(), value.view())?;
            writes.push((slot.buffer, bytes));
        }
        for (buffer, bytes) in writes {
            host_write(device, host_write_bytes, buffer.of(&e.locals), &bytes)
                .map_err(device_error(label))?;
        }
        Ok(())
    }

    /// The copy that carries the token `from` exports into the token slot of `to`, recorded on first use.
    /// Both entries are checked for the feed before this runs.
    fn ensure_link(
        &mut self,
        exe: ExecutableId,
        from: EntryId,
        to: EntryId,
        feed: &ChainFeed,
    ) -> Result<(), ExecError> {
        if self
            .loaded(exe)?
            .links
            .iter()
            .any(|link| link.from == from && link.to == to)
        {
            return Ok(());
        }
        let error = device_error(self.device.backend_name());
        if let Err(err) = self.device.begin() {
            self.abort_after_failure(exe, false);
            return Err(error(err));
        }
        let recorded = {
            let Self {
                executables,
                device,
                ..
            } = self;
            let loaded = executables
                .get(exe.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle);
            let loaded = match loaded {
                Ok(loaded) => loaded,
                Err(err) => {
                    self.abort_after_failure(exe, false);
                    return Err(err.into());
                }
            };
            let entry_of = |id: EntryId| loaded.entries.get(id.index()).and_then(Option::as_ref);
            let (Some(source), Some(target)) = (entry_of(from), entry_of(to)) else {
                self.abort_after_failure(exe, false);
                return Err(LoadError::UnknownHandle.into());
            };
            let picked = source
                .exports
                .iter()
                .find(|export| export.id == feed.picked)
                .expect("checked before the chain bound");
            let slot = target
                .slots
                .iter()
                .find(|slot| slot.key == feed.slot)
                .expect("checked before the chain bound");
            let held = Held::of(loaded);
            let src = resolve::<D>(picked.loc, &source.locals, &source.arena, &held);
            device
                .copy(src, 0, slot.buffer.of(&target.locals))
                .and_then(|()| device.finish())
        };
        match recorded {
            Ok(recording) => {
                self.loaded(exe)?.links.push(ChainLink {
                    from,
                    to,
                    recording,
                });
                Ok(())
            }
            Err(err) => {
                self.abort_after_failure(exe, false);
                Err(error(err))
            }
        }
    }

    /// Enqueue the recorded copy from `from` into `to`.
    fn replay_link(
        &mut self,
        exe: ExecutableId,
        from: EntryId,
        to: EntryId,
    ) -> Result<(), ExecError> {
        let error = device_error(self.device.backend_name());
        let replayed = {
            let Self {
                executables,
                device,
                ..
            } = self;
            let loaded = executables
                .get(exe.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle)?;
            let link = loaded
                .links
                .iter()
                .find(|link| link.from == from && link.to == to)
                .expect("recorded before replay");
            device.replay(&link.recording)
        };
        if let Err(err) = replayed {
            self.abort_after_failure(exe, true);
            return Err(error(err));
        }
        Ok(())
    }

    fn mark_needs_reset(&mut self, exe: ExecutableId) {
        if let Some(Some(loaded)) = self.executables.get_mut(exe.index()) {
            loaded.needs_reset = true;
        }
    }

    /// One host sync: drain the device, read the point's values, call the host once and apply its
    /// writes (validated whole before the first byte moves).
    fn run_sync(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        index: usize,
        host: &mut dyn HostSync,
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        self.waits += 1;
        let drained = std::time::Instant::now();
        let synchronized = self.device.synchronize();
        self.sync_counters.wait_ns += drained.elapsed().as_nanos() as u64;
        if let Err(err) = synchronized {
            if let Some((kernel, code)) = self.device.classify_fault(&err) {
                return Err(ExecError::Fault { kernel, code });
            }
            return Err(device_error(label)(err));
        }
        let values = {
            let Self {
                executables,
                device,
                sync_counters,
                ..
            } = self;
            let loaded = executables
                .get(exe.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle)?;
            let e = loaded
                .entries
                .get(entry.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle)?;
            let sync = &e.syncs[index];
            let held = Held::of(loaded);
            let mut values = Vec::with_capacity(sync.reads.len());
            for &(id, loc, elems) in &sync.reads {
                let mut bytes = vec![0u8; elems * 4];
                device
                    .read(resolve::<D>(loc, &e.locals, &e.arena, &held), &mut bytes)
                    .map_err(device_error(label))?;
                sync_counters.read_bytes += bytes.len() as u64;
                let words = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                values.push((id, words));
            }
            sync_counters.syncs += 1;
            values
        };
        let sync = &self.loaded_entry(exe, entry)?.syncs[index];
        match &sync.kind {
            SyncKind::Experts {
                identity,
                row_bytes,
                ..
            } => {
                let point = sync.point.clone();
                let reads = SyncReads {
                    site: identity.clone(),
                    row_bytes: row_bytes.clone(),
                    values,
                };
                let writes = host.sync(&point, &reads)?;
                self.apply_sync_writes(exe, entry, index, &writes)
            }
            &SyncKind::Gather { site } => {
                let [(_, ids)] = values.as_slice() else {
                    unreachable!("a gather sync reads its ids alone")
                };
                self.write_hosted_rows(exe, entry, site, ids)
            }
        }
    }

    /// Copy the stored rows `ids` name into the slots of hosted site `site` of `entry`: every row is read and
    /// checked before the first byte is written, so a step that names a row the table lacks writes nothing.
    fn write_hosted_rows(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        site: usize,
        ids: &[i32],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let started = std::time::Instant::now();
        let Self {
            executables,
            device,
            host_write_bytes,
            hosted_counters,
            ..
        } = self;
        let loaded = executables
            .get(exe.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        let e = loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        let writes = gather_hosted(&loaded.binder, e, &e.hosted[site], ids)?;
        for (buffer, bytes) in &writes {
            host_write(device, host_write_bytes, buffer.of(&e.locals), bytes)
                .map_err(device_error(label))?;
            hosted_counters.bytes += bytes.len() as u64;
        }
        hosted_counters.rows += ids.len() as u64;
        hosted_counters.sync_ns += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Land a sync's writes: every range is checked against the site's tables first, then the
    /// requested experts' stored bytes are written to their rows in the table's planned lane, then
    /// the map.
    fn apply_sync_writes(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        index: usize,
        writes: &SyncWrites,
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            sync_counters,
            ..
        } = self;
        let loaded = executables
            .get(exe.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        let sync = &loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?
            .syncs[index];
        let SyncKind::Experts { tables, map, .. } = &sync.kind else {
            unreachable!("only an expert refill applies host writes")
        };
        let table_of = |fill: &RowFill| -> Result<&ResidentBuf<D>, ExecError> {
            let resident = tables
                .get(fill.table)
                .map(|&table| &loaded.resident[table])
                .ok_or_else(|| BindError::ExpertRange {
                    table: format!("#{}", fill.table),
                    expert: fill.table,
                    experts: tables.len(),
                })?;
            Ok(resident)
        };
        for fill in &writes.rows {
            let resident = table_of(fill)?;
            let ResidentKind::Table {
                name,
                experts,
                pool_rows,
                ..
            } = &resident.kind
            else {
                unreachable!("a site's tables are tables")
            };
            let end = fill.first_row + fill.experts.len();
            if end > *pool_rows {
                return Err(BindError::RowRange {
                    table: name.clone(),
                    first_row: fill.first_row,
                    end,
                    pool_rows: *pool_rows,
                }
                .into());
            }
            if let Some(&expert) = fill.experts.iter().find(|&&expert| expert >= *experts) {
                return Err(BindError::ExpertRange {
                    table: name.clone(),
                    expert,
                    experts: *experts,
                }
                .into());
            }
        }
        let map = &loaded.resident[*map];
        let ResidentKind::Map {
            key,
            experts,
            storage,
        } = &map.kind
        else {
            unreachable!("a site's map is a map")
        };
        if let Some(values) = &writes.map
            && values.len() != *experts
        {
            return Err(BindError::MapLength {
                key: key.clone(),
                got: values.len(),
                experts: *experts,
            }
            .into());
        }
        // ADR-0103 amendment: no page of a changed file is read for a refill, and the rows written are the
        // validated bytes only if the file did not change while they were read (checked after the rows, before
        // the map publishes them).
        loaded.binder.check_sources()?;
        for fill in &writes.rows {
            let resident = table_of(fill)?;
            let ResidentKind::Table {
                name,
                row_bytes,
                writer,
                ..
            } = &resident.kind
            else {
                unreachable!("a site's tables are tables")
            };
            for (offset, &expert) in fill.experts.iter().enumerate() {
                let row = fill.first_row + offset;
                if let Some(writer) = writer {
                    let at = row * row_bytes;
                    let from = expert * row_bytes;
                    device
                        .write_with(&resident.buffer, at, *row_bytes, &mut |range, out| {
                            writer.fill(range.start - at + from..range.end - at + from, out)
                        })
                        .map_err(device_error(label))?;
                    writer.finish(name)?;
                }
                sync_counters.rows += 1;
                sync_counters.refill_bytes += *row_bytes as u64;
            }
        }
        loaded.binder.check_sources()?;
        if let Some(values) = &writes.map {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let encoded = crate::lanes::encode_host(DType::I32, &bytes, *storage)
                .ok_or(LoadError::Unimplemented("a pool map lane that is not I32"))?;
            crate::device::write_slice(device, &map.buffer, 0, &encoded)
                .map_err(device_error(label))?;
        }
        Ok(())
    }

    /// Wait once for everything the step enqueued, drain deferred releases, and check every stage's
    /// validation packet before any output readback. Returns the host time spent waiting.
    fn complete(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<std::time::Duration, ExecError> {
        let label = self.device.backend_name();
        let error = device_error(label);
        let sync_t0 = Instant::now();
        self.waits += 1;
        if let Err(err) = self.device.synchronize() {
            // A kernel-assert fault surfaces here (Z10): the device itself is in a consistent,
            // reusable state, so the engine is not poisoned. The replay already committed state
            // before the trap, so the executable needs a reset like any other failed step.
            if let Some((kernel, code)) = self.device.classify_fault(&err) {
                self.mark_needs_reset(exe);
                return Err(ExecError::Fault { kernel, code });
            }
            // CR30: a non-fault synchronize failure (e.g. a device timeout) can
            // follow a replay that already wrote state, so it is classified the same way a replay
            // failure is - poisoned if abort fails, and NeedsReset since rollback is not proven.
            self.abort_after_failure(exe, true);
            return Err(error(err));
        }
        let wait_dur = sync_t0.elapsed();
        // CR30: this synchronize just proved every op this device had queued before it - including
        // whatever `unload` deferred into `pending_release` - has completed. Safe to finally drop.
        self.pending_release.clear();
        self.residency.retain(|_, upload| upload.strong_count() > 0);
        if let Err(rejected) = self.check_validation(exe, entry.index()) {
            // The rejected step's carried state was already committed; it is not steppable.
            self.mark_needs_reset(exe);
            return Err(rejected);
        }
        Ok(wait_dur)
    }

    /// Check the entry's validation packet (ADR-0101 decision 2's validated session): a
    /// zero-lane packet reads zero bytes and always passes. Called after replay/eager execution and
    /// `synchronize`, strictly before any primary-output readback.
    fn check_validation(&mut self, exe: ExecutableId, entry_idx: usize) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            ..
        } = self;
        let loaded = executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        let e = loaded
            .entries
            .get(entry_idx)
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        for validation in &e.validations {
            if validation.layout.lane_count == 0 {
                continue;
            }
            let mut bytes = vec![0u8; validation.layout.lane_count * 4];
            let mut offset = 0usize;
            for &(loc, lane_count) in &validation.sources {
                let buf = resolve::<D>(loc, &e.locals, &e.arena, &Held::of(loaded));
                let len = lane_count * 4;
                device
                    .read(buf, &mut bytes[offset..offset + len])
                    .map_err(device_error(label))?;
                offset += len;
            }
            let bits: &[u32] = bytemuck::cast_slice(&bytes);
            validation.layout.validate_f32_bits(bits)?;
        }
        Ok(())
    }

    /// Card 552: of every `TimingOptions::Detailed`'s `sample_every` steps, records 1
    /// (`true`) and skips the rest (`false`, counted but never recorded with detail - `record_step_
    /// timing` then builds a `DeviceCoverage::Unknown` record for it, same shape a backend that
    /// cannot measure at all would produce, and `Report::window` reports the ratio as `Coverage::
    /// Unsampled`). `CountersOnly` never samples. This does not yet reduce the *device's* own
    /// per-step collection cost (a real backend like `WgpuDevice` still requests timestamps on every
    /// replay when its own `device_timing` is on, regardless of this decision) - only what the
    /// engine retains/reports. Reducing device-side cost needs the device to be told per step,
    /// which no `Device` method exists for yet; this is recorded as a known limitation, not hidden
    /// behind a policy that silently does nothing.
    fn consume_sample_decision(&mut self) -> bool {
        match &self.timing_options {
            TimingOptions::CountersOnly => false,
            TimingOptions::Detailed(d) => {
                let n = self.detail_sample_counter;
                self.detail_sample_counter = n.wrapping_add(1);
                n.is_multiple_of(u64::from(d.sample_every.max(1)))
            }
        }
    }

    /// Card 552: convert this step's measured host partition and the device's own [`DeviceTime`]
    /// into a [`poot_profile::StepTiming`] and fold it into this engine's bounded
    /// [`poot_profile::TimingSnapshot`]. Pure bookkeeping over numbers the step already produced;
    /// never touches the device. Review F9: builds the per-dispatch name and label lookup and formats
    /// `device_label` only for a sampled step - counters-only mode (or a step `consume_sample_
    /// decision` skips) costs only the cumulative-counter update below, as the type's own doc
    /// already claimed.
    #[expect(
        clippy::too_many_arguments,
        reason = "one recorded step's timing: the entry and the replay, encode, wait and wall durations are distinct measurements written to one record"
    )]
    fn record_step_timing(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        replay: u64,
        encode: std::time::Duration,
        wait: std::time::Duration,
        wall: std::time::Duration,
        time: &DeviceTime,
    ) -> Result<(), ExecError> {
        let counters_only = matches!(self.timing_options, TimingOptions::CountersOnly);
        let sampled = self.consume_sample_decision();
        // Cheap sum/span-only conversion (no per-dispatch allocation): cumulative counts never
        // depend on timestamp coverage (Card 552 scope), so this always reflects `time` honestly,
        // even in counters-only mode.
        let device_summary = match time {
            DeviceTime::Unknown => poot_profile::DeviceCoverage::Unknown,
            DeviceTime::Measured(m) => {
                poot_profile::DeviceCoverage::Measured(poot_profile::MeasuredDevice {
                    sum_of_dispatch_durations: m.sum_of_dispatch_durations,
                    device_span: m.device_span,
                })
            }
        };
        let (device, dispatches) = if counters_only {
            // Review F9: never build the per-dispatch name lookup or format a device
            // label - counters-only retention is 0-sized, so any per-dispatch `Vec` built here
            // would only be immediately discarded.
            (device_summary, Vec::new())
        } else if !sampled {
            // Review F3: this step's declared `sample_every` policy skips it - report the same
            // shape a backend that cannot measure at all would, regardless of what `time` held,
            // so `Coverage::Unsampled` has a real, visible effect.
            (poot_profile::DeviceCoverage::Unknown, Vec::new())
        } else {
            let names: Vec<(&'static str, String)> = {
                let loaded = self.loaded(exe)?;
                let e = loaded
                    .entries
                    .get(entry.index())
                    .and_then(Option::as_ref)
                    .ok_or(LoadError::UnknownHandle)?;
                e.stages
                    .iter()
                    .flat_map(|stage| &stage.steps)
                    .map(|s| (s.kind_name, s.label.clone()))
                    .collect()
            };
            let dispatches = match time {
                DeviceTime::Unknown => Vec::new(),
                DeviceTime::Measured(m) => m
                    .dispatches
                    .iter()
                    .map(|d| {
                        let step = names.get(d.index);
                        poot_profile::DispatchTiming {
                            dispatch_index: d.index,
                            kind_name: step.map_or("unknown", |(kind, _)| kind),
                            plan_label: step.map(|(_, label)| label.clone()),
                            device: Some(d.duration),
                        }
                    })
                    .collect(),
            };
            (device_summary, dispatches)
        };
        self.timing.record(
            entry.raw(),
            replay,
            poot_profile::HostTiming { encode, wait, wall },
            device,
            dispatches,
        );
        Ok(())
    }
}

/// The entry arena as one stage binds it while it loads (POOT-1450): the buffer each of the stage's
/// buffer-plan slots lives in, and the typed views of the entry's buffers made so far.
struct StageArena<'a, D: Device> {
    /// The entry's arena buffers as allocated.
    slots: &'a [D::Buffer],
    /// The entry's shared arena buffer each of this stage's buffer-plan slots lives in.
    stage_buffers: &'a [usize],
    views: &'a mut Vec<D::Buffer>,
    made: &'a mut HashMap<(usize, BufferStorage), usize>,
}

impl<D: Device> StageArena<'_, D> {
    /// Where a value or scratch of `storage` in the stage's `slot` is bound: the view of the slot's buffer
    /// as `storage`, made by the device on first use. The storage contract is the device's own check of
    /// the view against the buffer ([`Device::view`]), so a refused view is the device's typed error,
    /// before anything runs.
    fn bind(
        &mut self,
        device: &D,
        slot: poot_graph_plan::ArenaSlotId,
        storage: BufferStorage,
    ) -> Result<Loc, ExecError> {
        let buffer = self.stage_buffers[slot.index()];
        if let Some(&view) = self.made.get(&(buffer, storage)) {
            return Ok(Loc::Arena(view));
        }
        let view = device
            .view(&self.slots[buffer], storage)
            .map_err(device_error(device.backend_name()))?;
        self.views.push(view);
        let index = self.views.len() - 1;
        self.made.insert((buffer, storage), index);
        Ok(Loc::Arena(index))
    }
}

/// The output location for one computed equation: the paired state input's buffer when
/// `commit_plan` donates this output in place, or the view of its arena slot as its own `storage`
/// otherwise (Card 547b, POOT-1450).
struct OutLocArgs<'a> {
    out: ValueId,
    storage: BufferStorage,
    commit_plan: &'a poot_graph_plan::state_commit::StateCommitPlan,
    buffer_plan: &'a poot_graph_plan::BufferPlan,
}

fn out_loc<D: Device>(
    args: OutLocArgs<'_>,
    values: &ValueTable<Option<(Loc, usize)>>,
    device: &D,
    arena: &mut StageArena<'_, D>,
) -> Result<Loc, ExecError> {
    if let Some(&state_input) = args.commit_plan.inplace.get(&args.out) {
        return Ok(values[state_input].expect("state bound").0);
    }
    let slot = args
        .buffer_plan
        .slot(args.out)
        .ok_or(LoadError::Unimplemented("E4M3/raw-byte device lanes"))?;
    arena.bind(device, slot, args.storage)
}

impl<D: Device> Engine<D> {
    /// Load `part` as a new entry of `exe`: [`Executor::add_entry`] for the whole program, or one
    /// device's share of a multi-device program for a coordinator's engine.
    pub(crate) fn add_part(
        &mut self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<EntryId, ExecError> {
        self.check_not_poisoned()?;
        // ADR-0103 amendment, boundary 2: no page of a changed (possibly truncated) checkpoint file is
        // read, and nothing is allocated, once the store's mapped files no longer match what was loaded.
        self.loaded(exe)?.binder.check_sources()?;
        // CR30-lite: weight_buffer/state_buffer mutate the executable's resident
        // weight/state caches as load_entry walks the program, before the entry itself is ever
        // pushed. Snapshot their lengths so a mid-load refusal rolls back whatever this call newly
        // allocated, instead of leaving an orphaned buffer charged to the executable.
        let (weights_len, state_len, resident_len) = {
            let loaded = self.loaded(exe)?;
            (
                loaded.weights.len(),
                loaded.state.len(),
                loaded.resident.len(),
            )
        };
        // The same check after the reads: the weights `load_entry` uploaded are the bytes the load validated
        // only if the file did not change in between, and a modification is refused like one before the load.
        let loaded_entry = self.load_entry(exe, part).and_then(|entry| {
            self.loaded(exe)?.binder.check_sources()?;
            Ok(entry)
        });
        let entry = match loaded_entry {
            Ok(entry) => entry,
            Err(e) => {
                {
                    let loaded = self.loaded(exe)?;
                    loaded.weights.truncate(weights_len);
                    loaded.state.truncate(state_len);
                    loaded.resident.truncate(resident_len);
                }
                self.residency.retain(|_, upload| upload.strong_count() > 0);
                return Err(e);
            }
        };
        self.load_memory.uploaded = crate::HostMemory::now();
        let entries = &mut self.loaded(exe)?.entries;
        entries.push(Some(entry));
        Ok(EntryId::new(entries.len() - 1))
    }

    /// Whether a step of `entry` takes an input for `key`: one of its slots, or the step input a hosted
    /// gather reads its ids from.
    pub(crate) fn takes_input(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        key: &SlotKey,
    ) -> Result<bool, ExecError> {
        let e = self.loaded_entry(exe, entry)?;
        Ok(e.slots.iter().any(|slot| &slot.key == key)
            || e.hosted
                .iter()
                .any(|site| matches!(&site.index, IndexSource::Step(step) if step == key)))
    }

    /// Dispatches stage `stage_idx` of `entry` replays per step.
    pub(crate) fn stage_dispatches(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<usize, ExecError> {
        Ok(self.loaded_entry(exe, entry)?.stages[stage_idx].steps.len())
    }

    /// The buffer transfer `row` delivers into on this device.
    pub(crate) fn import_buffer(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        row: PlanNodeId,
    ) -> Result<&D::Buffer, ExecError> {
        let e = self.loaded_entry(exe, entry)?;
        let import = e
            .imports
            .iter()
            .find(|import| import.row == row)
            .ok_or(LoadError::UnknownHandle)?;
        Ok(import.buffer.of(&e.locals))
    }

    /// Bind a step's inputs: [`Self::bind`] for a coordinator that splits one step's inputs per device.
    pub(crate) fn bind_inputs(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
    ) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        if self.loaded(exe)?.needs_reset {
            return Err(ExecError::NeedsReset(exe));
        }
        self.bind(exe, entry, inputs, &[])
    }

    /// Record stage `stage_idx` of `entry` as one transaction with `seams` around its walk, and hand
    /// the recording back unpublished: the coordinator publishes every device's recordings together or
    /// none ([`Self::publish_recordings`]). A failure has aborted the device exactly once.
    pub(crate) fn record_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
        seams: &mut dyn StageSeams<D>,
    ) -> Result<D::Recording, ExecError> {
        self.run_transaction(exe, entry.index(), stage_idx, false, seams)
    }

    /// Publish one recording per stage of `entry`, in stage order.
    pub(crate) fn publish_recordings(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        recordings: Vec<D::Recording>,
    ) -> Result<(), ExecError> {
        let loaded = self.loaded(exe)?;
        let e = loaded
            .entries
            .get_mut(entry.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        for (stage, recording) in e.stages.iter_mut().zip(recordings) {
            stage.recording = Some(recording);
            stage.recordings += 1;
        }
        Ok(())
    }

    /// Start a step's replays on this device ([`Device::begin_step`]).
    pub(crate) fn begin_replays(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        let error = device_error(self.device.backend_name());
        if let Err(err) = self.device.begin_step() {
            self.abort_after_failure(exe, true);
            return Err(error(err));
        }
        Ok(())
    }

    /// Submit the recording of stage `stage_idx` of `entry`.
    pub(crate) fn replay_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<(), ExecError> {
        let error = device_error(self.device.backend_name());
        let replayed = {
            let Self {
                executables,
                device,
                ..
            } = self;
            let e = executables
                .get(exe.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle)?
                .entries
                .get(entry.index())
                .and_then(Option::as_ref)
                .ok_or(LoadError::UnknownHandle)?;
            device.replay(
                e.stages[stage_idx]
                    .recording
                    .as_ref()
                    .expect("recorded before replay"),
            )
        };
        if let Err(err) = replayed {
            self.abort_after_failure(exe, true);
            return Err(error(err));
        }
        Ok(())
    }

    /// Run `op` on the device between replays (an event record or wait): a failure aborts the device
    /// and marks `exe` as needing a reset, exactly as a failed replay does.
    pub(crate) fn between_replays<R>(
        &mut self,
        exe: ExecutableId,
        op: impl FnOnce(&mut D) -> Result<R, D::Error>,
    ) -> Result<R, ExecError> {
        let error = device_error(self.device.backend_name());
        match op(&mut self.device) {
            Ok(value) => Ok(value),
            Err(err) => {
                self.abort_after_failure(exe, true);
                Err(error(err))
            }
        }
    }

    /// Count one completed enqueue of `entry`: its replays and each stage's.
    pub(crate) fn count_replay(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        let loaded = self.loaded(exe)?;
        let e = loaded
            .entries
            .get_mut(entry.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        e.replays += 1;
        for stage in &mut e.stages {
            stage.replays += 1;
        }
        Ok(())
    }

    /// Wait for everything this device was handed and check `entry`'s validation packets: the step's
    /// one completion wait on this device.
    pub(crate) fn complete_entry(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        self.complete(exe, entry).map(drop)
    }

    /// Wait for everything this device was ever handed, without a step's validation: a coordinator
    /// calls it on every device before it releases anything another device's graph may still address.
    pub(crate) fn quiesce(&mut self) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let error = device_error(self.device.backend_name());
        match self.device.synchronize() {
            Ok(()) => {
                self.pending_release.clear();
                self.residency.retain(|_, upload| upload.strong_count() > 0);
                Ok(())
            }
            Err(err) => {
                if let Some((kernel, code)) = self.device.classify_fault(&err) {
                    return Err(ExecError::Fault { kernel, code });
                }
                Err(error(err))
            }
        }
    }

    /// Mark `exe` as needing a complete reset: a step failed after some of its stages ran.
    pub(crate) fn require_reset(&mut self, exe: ExecutableId) {
        self.mark_needs_reset(exe);
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn loaded_entry(&self, exe: ExecutableId, entry: EntryId) -> Result<&Entry<D>, ExecError> {
        let loaded = self
            .executables
            .get(exe.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        Ok(loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?)
    }
}

/// The host dtype of a dense, natural-width output lane (`F32`, `I32`, `BF16`, `F16`); `None` for a
/// packed or mirrored lane, whose bytes are not a tensor of the declared dtype.
fn host_dtype(storage: BufferStorage) -> Option<DType> {
    [
        (BufferStorage::f32(), DType::F32),
        (BufferStorage::i32(), DType::I32),
        (BufferStorage::bf16(), DType::BF16),
        (BufferStorage::f16(), DType::F16),
    ]
    .into_iter()
    .find_map(|(lane, dtype)| (lane == storage).then_some(dtype))
}

impl<D: Device> OutputSource for Engine<D> {
    fn read_output(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            output_read_bytes,
            ..
        } = self;
        let loaded = executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        let e = loaded
            .entries
            .get(entry.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?;
        *output_read_bytes += e.output_bytes as u64;
        // When the output aliases a commit destination (`preserve_output`), the commit copy has
        // already overwritten it for the next step; the snapshot taken before that copy is the
        // real answer.
        let buffer = resolve::<D>(e.output, &e.locals, &e.arena, &Held::of(loaded));
        device
            .read(buffer, &mut out[..e.output_bytes])
            .map_err(device_error(label))
    }

    fn output_bytes(&self, exe: ExecutableId, entry: EntryId) -> Result<usize, ExecError> {
        Ok(self.loaded_entry(exe, entry)?.output_bytes)
    }

    fn output_host(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(DType, Vec<usize>), ExecError> {
        self.loaded_entry(exe, entry)?
            .output_host
            .clone()
            .ok_or_else(|| {
                LoadError::Unimplemented("a host tensor of a packed or mirrored output lane").into()
            })
    }
}

impl<D: Device> Executor for Engine<D> {
    fn target_set(&self) -> TargetSet {
        TargetSet::single(self.id, self.device.target())
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.device.free_memory_bytes()
    }

    fn device_identity(&self) -> Option<DeviceIdentity> {
        self.device.identity()
    }

    fn device_options(&self, limits: CompileLimits) -> poot_graph_plan::DeviceOptions {
        poot_graph_plan::DeviceOptions::single(self.id, self.device_facts(limits))
    }

    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
    ) -> Result<ExecutableId, ExecError> {
        self.check_not_poisoned()?;
        weights.check_store(&store).map_err(LoadError::from)?;
        self.executables.push(Some(Loaded {
            binder: WeightBinder::new(store, weights),
            weights: Vec::new(),
            state: Vec::new(),
            resident: Vec::new(),
            links: Vec::new(),
            entries: Vec::new(),
            needs_reset: false,
        }));
        Ok(ExecutableId::new(self.executables.len() - 1))
    }

    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.check_not_poisoned()?;
        for (stage, device, _) in program.stages() {
            if device != self.id {
                return Err(ExecError::Placement {
                    stage,
                    program: device,
                    engine: self.id,
                });
            }
        }
        self.add_part(exe, &EntryPart::whole(program))
    }

    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        self.step_late(exe, entry, inputs, &mut NoLate, sync)
    }

    fn step_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[ChainStep<'_, '_>],
        feed: &ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<ChainOutputs<'_>, ExecError> {
        let step_t0 = Instant::now();
        self.check_not_poisoned()?;
        if self.loaded(exe)?.needs_reset {
            return Err(ExecError::NeedsReset(exe));
        }
        if steps.is_empty() {
            return Err(ChainError::Empty.into());
        }
        // Everything the chain needs is checked before any input is written or anything enqueued.
        for (j, step) in steps.iter().enumerate() {
            if steps[..j].iter().any(|other| other.entry == step.entry) {
                return Err(ChainError::RepeatedEntry(step.entry).into());
            }
            let e = self.loaded_entry(exe, step.entry)?;
            if !e.syncs.is_empty() || e.late_after.is_some() || !e.hosted.is_empty() {
                return Err(ChainError::NeedsHost(step.entry).into());
            }
            let picked = e
                .exports
                .iter()
                .find(|export| export.id == feed.picked)
                .ok_or(ChainError::NoFeed {
                    entry: step.entry,
                    what: "export of the picked token",
                })?;
            let slot =
                e.slots
                    .iter()
                    .find(|slot| slot.key == feed.slot)
                    .ok_or(ChainError::NoFeed {
                        entry: step.entry,
                        what: "slot for the fed token",
                    })?;
            let slot_elems = slot.storage.device_elems(&slot.aval.shape);
            if slot.storage != picked.storage || slot_elems != Some(picked.elems) {
                return Err(ChainError::FeedLanes {
                    entry: step.entry,
                    picked: (picked.storage, picked.elems),
                    slot: (slot.storage, slot_elems.unwrap_or(0)),
                }
                .into());
            }
        }
        for (j, step) in steps.iter().enumerate() {
            let fed: &[SlotKey] = if j == 0 {
                &[]
            } else {
                std::slice::from_ref(&feed.slot)
            };
            self.bind(exe, step.entry, step.inputs, fed)?;
        }
        for step in steps {
            self.record_if_needed(exe, step.entry)?;
        }
        for pair in steps.windows(2) {
            self.ensure_link(exe, pair[0].entry, pair[1].entry, feed)?;
        }
        self.begin_replays(exe)?;
        for (j, step) in steps.iter().enumerate() {
            self.replay_entry(exe, step.entry, sync, &mut NoLate)?;
            self.count_replay(exe, step.entry)?;
            if let Some(next) = steps.get(j + 1) {
                self.replay_link(exe, step.entry, next.entry)?;
            }
        }
        let encode_dur = step_t0.elapsed();
        let last = steps.last().expect("a chain has a step").entry;
        let wait_dur = self.complete(exe, last)?;
        for step in &steps[..steps.len() - 1] {
            if let Err(rejected) = self.check_validation(exe, step.entry.index()) {
                self.mark_needs_reset(exe);
                return Err(rejected);
            }
        }
        let time = self.device.device_time();
        let wall_dur = step_t0.elapsed();
        // The device numbers the chain's dispatches across its entries: each entry's profile row takes its own.
        let mut first_dispatch = 0;
        for step in steps {
            let e = self.loaded_entry(exe, step.entry)?;
            let replays = e.replays;
            let dispatches: usize = e.stages.iter().map(|stage| stage.steps.len()).sum();
            let waited = if step.entry == last {
                wait_dur
            } else {
                std::time::Duration::ZERO
            };
            self.record_step_timing(
                exe,
                step.entry,
                replays,
                encode_dur,
                waited,
                wall_dur,
                &time.window(first_dispatch, dispatches),
            )?;
            first_dispatch += dispatches;
        }
        Ok(ChainOutputs::new(
            self,
            exe,
            steps.iter().map(|step| step.entry).collect(),
            time,
        ))
    }

    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        // Card 552: the host-wall partition is always measured (never gated by `TimingOptions`,
        // since `Instant::now()` costs nothing a step doesn't already pay). `encode` covers
        // binding + record/replay (building and submitting the work); `wait` is the explicit
        // blocking `synchronize()`; `other` (never stored, only ever printed) is whatever this
        // step's wall includes past those two - never a device-time subtraction.
        let step_t0 = Instant::now();
        self.check_not_poisoned()?;
        if self
            .executables
            .get(exe.index())
            .and_then(Option::as_ref)
            .ok_or(LoadError::UnknownHandle)?
            .needs_reset
        {
            return Err(ExecError::NeedsReset(exe));
        }
        // The step is three private seams (core review CR30): bind the inputs, record-or-enqueue
        // every stage in order, then complete once. The engine itself waits only in `complete`: the
        // stages share one in-order queue, and every backend's `replay` only enqueues.
        self.bind(exe, entry, inputs, late.keys())?;
        let replay_count = self.enqueue(exe, entry, sync, late)?;
        let encode_dur = step_t0.elapsed();
        let wait_dur = self.complete(exe, entry)?;
        let time = self.device.device_time();
        let wall_dur = step_t0.elapsed();
        self.record_step_timing(
            exe,
            entry,
            replay_count,
            encode_dur,
            wait_dur,
            wall_dur,
            &time,
        )?;
        Ok(StepOutputs::new(self, exe, entry, time))
    }

    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            ..
        } = self;
        let loaded = executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        match scope {
            StateScope::All => {
                for state in &loaded.state {
                    device
                        .write_with(&state.buffer, 0, state.bytes, &mut |_, out| out.fill(0))
                        .map_err(device_error(label))?;
                }
                // A resident pool is carried state too: a host that resets its own residency
                // bookkeeping with this call must not find rows it believes are gone.
                for resident in &loaded.resident {
                    device
                        .write_with(&resident.buffer, 0, resident.bytes, &mut |_, out| {
                            out.fill(0)
                        })
                        .map_err(device_error(label))?;
                }
                loaded.needs_reset = false;
            }
            StateScope::Row(row) => {
                // A value whose stale entries every reader hides by position (a KV cache, the
                // paged pool with no row axis included) needs no clearing for a new sequence:
                // zeroing it costs the capacity, not the prompt.
                let rowed = |state: &&StateBuffer<D>| !state.role.policy().stale_hidden;
                // Check every buffer before writing any: a refused reset leaves the state as it was.
                let mut rows = Vec::new();
                for state in loaded.state.iter().filter(rowed) {
                    let leading = state.aval.shape.first().copied().unwrap_or(0);
                    let bytes = state.bytes.checked_div(leading).unwrap_or(0);
                    if row >= leading || bytes * leading != state.bytes {
                        return Err(BindError::StateRow {
                            name: state.name.clone(),
                            row,
                            rows: leading,
                        }
                        .into());
                    }
                    rows.push((&state.buffer, row * bytes, bytes));
                }
                for (buffer, offset, bytes) in rows {
                    device
                        .write_with(buffer, offset, bytes, &mut |_, out| out.fill(0))
                        .map_err(device_error(label))?;
                }
                // The other rows may be mid-failure: only `All` clears `needs_reset`.
            }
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
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let Self {
            executables,
            device,
            host_write_bytes,
            ..
        } = self;
        let loaded = executables
            .get_mut(exe.index())
            .and_then(Option::as_mut)
            .ok_or(LoadError::UnknownHandle)?;
        let state = loaded
            .state
            .iter()
            .find(|state| state.name == name)
            .ok_or_else(|| BindError::UnknownState {
                name: name.to_string(),
            })?;
        let rows = state.aval.shape.first().copied().unwrap_or(0);
        if row >= rows {
            return Err(BindError::StateRow {
                name: name.to_string(),
                row,
                rows,
            }
            .into());
        }
        let row_elems = state.aval.numel() / rows;
        if values.dtype() != state.aval.dtype
            || from
                .checked_add(values.elems())
                .is_none_or(|end| end > row_elems)
        {
            return Err(BindError::StateRowValues {
                name: name.to_string(),
                expected: state.aval.dtype,
                row_len: row_elems,
                from,
                got: values.dtype(),
                got_len: values.elems(),
            }
            .into());
        }
        // A state that declares a range is read unchecked by a kernel that stands on it: no word outside it
        // reaches the device.
        if let Some(range) = state.range {
            let words = values
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| i32::from_le_bytes(*word));
            for (at, word) in words.enumerate() {
                if !range.contains(word) {
                    return Err(BindError::StateWordOutOfRange {
                        name: name.to_string(),
                        at,
                        word,
                        range,
                    }
                    .into());
                }
            }
        }
        let encoded = crate::lanes::encode_host(state.aval.dtype, values.bytes(), state.storage)
            .ok_or(LoadError::Unimplemented(
                "a state row in a lane the host cannot encode",
            ))?;
        let row_bytes = state.bytes / rows;
        let elem_bytes = row_bytes / row_elems;
        if encoded.len() != values.elems() * elem_bytes {
            return Err(BindError::StateRow {
                name: name.to_string(),
                row,
                rows,
            }
            .into());
        }
        crate::device::write_slice(
            device,
            &state.buffer,
            row * row_bytes + from * elem_bytes,
            &encoded,
        )
        .map_err(device_error(label))?;
        *host_write_bytes += encoded.len() as u64;
        Ok(())
    }

    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let loaded = self.loaded(exe)?;
        let slot = loaded
            .entries
            .get_mut(entry.index())
            .ok_or(LoadError::UnknownHandle)?;
        slot.take().ok_or(LoadError::UnknownHandle)?;
        Ok(())
    }

    fn stats(&self) -> ExecutorStats {
        let mut recordings = 0u64;
        let mut replays = 0u64;
        let mut stages = Vec::new();
        for (exe, loaded) in self.executables.iter().enumerate() {
            let Some(loaded) = loaded else { continue };
            for (entry, loaded_entry) in loaded.entries.iter().enumerate() {
                let Some(loaded_entry) = loaded_entry else {
                    continue;
                };
                replays += loaded_entry.replays;
                for stage in &loaded_entry.stages {
                    recordings += stage.recordings;
                    stages.push(StageStats {
                        exe: ExecutableId::new(exe),
                        entry: EntryId::new(entry),
                        stage: stage.id,
                        recordings: stage.recordings,
                        replays: stage.replays,
                    });
                }
            }
        }
        // Card 547a: read the device's own runtime counters, not an engine-side tally over its own
        // bookkeeping, so cross-backend equality is not equal by construction.
        ExecutorStats {
            recordings,
            replays,
            stages,
            memory: self.device.memory(),
            load_memory: self.load_memory,
            weight_bytes_read: self.weight_bytes_read,
            syncs: self.sync_counters.syncs,
            sync_read_bytes: self.sync_counters.read_bytes,
            sync_wait_ns: self.sync_counters.wait_ns,
            pool_rows_written: self.sync_counters.rows,
            pool_refill_bytes: self.sync_counters.refill_bytes,
            hosted_rows: self.hosted_counters.rows,
            hosted_bytes: self.hosted_counters.bytes,
            hosted_sync_ns: self.hosted_counters.sync_ns,
            hosted_table_bytes: self.hosted_table_bytes(),
            host_write_bytes: self.host_write_bytes,
            output_read_bytes: self.output_read_bytes,
            waits: self.waits,
            kernels_resolved: self.kernels_resolved,
            timing: self.timing.clone(),
        }
    }

    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let slot = self
            .executables
            .get_mut(exe.index())
            .ok_or(LoadError::UnknownHandle)?;
        let loaded = slot.take().ok_or(LoadError::UnknownHandle)?;
        if loaded.needs_reset {
            // CR30 (SC-010/SC-011, moved from 546a): a failed transaction's completion is not
            // proven, so this executable's buffers/modules/events must outlive the handle - retained
            // here until `step`'s next successful `synchronize()` drains `pending_release`, never
            // dropped with the handle itself.
            self.pending_release.push(loaded);
        } else {
            drop(loaded);
        }
        self.residency.retain(|_, upload| upload.strong_count() > 0);
        Ok(())
    }
}

#[cfg(test)]
mod kernel_identity_tests {
    use super::*;
    use crate::device::DeviceTime;
    use poot_codegen::ArtifactTooLarge;
    use poot_runtime_common::BufferRole;
    use poot_target::Backend;

    struct NoopDevice;

    impl Device for NoopDevice {
        type Buffer = ();
        type Kernel = String;
        type Recording = ();
        type Error = std::convert::Infallible;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
            CopyMechanism::Native
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            poot_graph_plan::Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            }
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            Vec::new()
        }
        fn allocate(
            &mut self,
            _role: BufferRole,
            _storage: BufferStorage,
            _elems: usize,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn view(&self, _buffer: &(), _storage: BufferStorage) -> Result<(), Self::Error> {
            // This fake keeps no storage: a view is the same nothing.
            Ok(())
        }
        fn buffer_elems(&self, _buffer: &()) -> usize {
            // This fake keeps no storage, so it states no bound: the length check passes every dispatch.
            usize::MAX
        }
        fn load_kernel(
            &mut self,
            key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<String, std::convert::Infallible> {
            Ok(key.to_string())
        }
        fn begin(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn copy(
            &mut self,
            _src: &(),
            _src_offset: u64,
            _dst: &(),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn write_with(
            &mut self,
            _dst: &(),
            _offset: usize,
            _len: usize,
            _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn read(&mut self, _src: &(), _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }

    /// A device with no native buffer copy: it records the copy kernel the engine hands it.
    struct KernelCopyDevice {
        offered: Vec<(TargetId, [u32; 3])>,
    }

    /// Where [`KernelCopyDevice`] records the kernels it is offered.
    struct OfferLog<'a>(&'a mut Vec<(TargetId, [u32; 3])>);

    impl crate::CopyKernelSink<std::convert::Infallible> for OfferLog<'_> {
        fn load(&mut self, kernel: CopyKernel) -> Result<(), std::convert::Infallible> {
            self.0.push((kernel.kernel().target(), kernel.workgroup()));
            Ok(())
        }
    }

    impl Device for KernelCopyDevice {
        type Buffer = ();
        type Kernel = String;
        type Recording = ();
        type Error = std::convert::Infallible;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
            CopyMechanism::Kernel(Box::new(OfferLog(&mut self.offered)))
        }
        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            NoopDevice.target()
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            Vec::new()
        }
        fn allocate(
            &mut self,
            _role: BufferRole,
            _storage: BufferStorage,
            _elems: usize,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn view(&self, _buffer: &(), _storage: BufferStorage) -> Result<(), Self::Error> {
            // This fake keeps no storage: a view is the same nothing.
            Ok(())
        }
        fn buffer_elems(&self, _buffer: &()) -> usize {
            usize::MAX
        }
        fn load_kernel(
            &mut self,
            key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<String, std::convert::Infallible> {
            Ok(key.to_string())
        }
        fn begin(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn copy(
            &mut self,
            _src: &(),
            _src_offset: u64,
            _dst: &(),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn write_with(
            &mut self,
            _dst: &(),
            _offset: usize,
            _len: usize,
            _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn read(&mut self, _src: &(), _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }

    /// POOT-1235: a device that copies with a kernel is handed the engine's `copy_words` kernel, compiled for
    /// its target, once however many executables load. Mutation: drop the `copy_kernel_loaded` guard in
    /// `ensure_copy_kernel`; the second call offers it again and the count goes to 2.
    #[test]
    fn the_engine_offers_a_kernel_copy_device_its_copy_kernel_once() {
        let mut engine = Engine::new(KernelCopyDevice {
            offered: Vec::new(),
        });
        engine.ensure_copy_kernel().unwrap();
        engine.ensure_copy_kernel().unwrap();
        assert_eq!(
            engine.device.offered,
            [(
                TargetId::Gpu(Backend::SpirvVulkan),
                CopyKernel::body().workgroup_size
            )]
        );
    }

    /// POOT-1235: a device with a native buffer copy is never offered a kernel, nor does the engine compile
    /// one for it. Mutation: make `ensure_copy_kernel` ignore `CopyMechanism::Native`; the engine compiles
    /// and marks the kernel loaded for the native device, so `copy_kernel_loaded` is set and the row goes red.
    #[test]
    fn a_native_copy_device_is_never_offered_a_copy_kernel() {
        let mut engine = Engine::new(NoopDevice);
        engine.ensure_copy_kernel().unwrap();
        assert!(!engine.copy_kernel_loaded);
    }

    /// SC-024: two equations whose planner-given display key happens to collide but whose compiled
    /// bodies differ must never alias onto the same device kernel, in either insertion order.
    /// Mutation (run by hand): revert `kernel_index`'s key from `KernelCache::key(body).
    /// fingerprint()` back to the display `key: &str`; the second body's `kernel()` call returns the
    /// first body's index instead of compiling its own, and the row goes red.
    #[test]
    fn colliding_display_keys_with_different_bodies_never_alias_in_either_order() {
        let body_a = poot_kernelgen::reduce_last_dt(
            "shared_key",
            poot_kernel_ir::Ty::F32,
            poot_kernel_ir::BinOp::Add,
            4,
            0.0,
        );
        let body_b = poot_kernelgen::reduce_last_dt(
            "shared_key",
            poot_kernel_ir::Ty::F32,
            poot_kernel_ir::BinOp::Add,
            8,
            0.0,
        );
        assert_ne!(
            format!("{body_a:?}"),
            format!("{body_b:?}"),
            "fixture bodies must actually differ"
        );

        let mut engine = Engine::new(NoopDevice);
        let index_a = engine
            .kernel(
                "shared_key",
                &body_a,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        let index_b = engine
            .kernel(
                "shared_key",
                &body_b,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        assert_ne!(
            index_a, index_b,
            "two different bodies sharing a display key must not alias (a-then-b)"
        );

        let mut engine = Engine::new(NoopDevice);
        let index_b2 = engine
            .kernel(
                "shared_key",
                &body_b,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        let index_a2 = engine
            .kernel(
                "shared_key",
                &body_a,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        assert_ne!(
            index_a2, index_b2,
            "two different bodies sharing a display key must not alias (b-then-a)"
        );

        let index_a_again = engine
            .kernel(
                "shared_key",
                &body_a,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        assert_eq!(
            index_a_again, index_a2,
            "the same body content must still hit the cache"
        );
    }

    /// POOT-1068: a table bound to another backend than the engine's is refused, not shared.
    /// Mutation: drop the backend comparison in `with_shared_kernels`; the engine accepts it and this row
    /// goes red.
    #[test]
    fn a_shared_table_bound_to_another_backend_is_refused() {
        let engine = Engine::new(NoopDevice);
        let table = SharedKernels::new(TargetId::Gpu(Backend::Nvptx));
        let Err(mismatch) = engine.with_shared_kernels(table) else {
            panic!("a table for another backend must be refused");
        };
        assert_eq!(
            mismatch,
            SharedKernelsMismatch::Target {
                table: TargetId::Gpu(Backend::Nvptx),
                engine: TargetId::Gpu(Backend::SpirvVulkan),
            }
        );
    }

    /// POOT-1068: the artifact limit holds on a hit of the shared table too: an artifact one engine
    /// resolved under a generous limit is refused to an engine whose program allows less, exactly as a
    /// kernel-cache hit would be. Mutation: skip the length check on a hit in `get_or_resolve`; the second
    /// engine loads the oversize artifact and this row goes red.
    #[test]
    fn a_shared_hit_is_checked_against_the_callers_artifact_limit() {
        let body = poot_kernelgen::reduce_last_dt(
            "limit",
            poot_kernel_ir::Ty::F32,
            poot_kernel_ir::BinOp::Add,
            4,
            0.0,
        );
        let table = SharedKernels::new(TargetId::Gpu(Backend::SpirvVulkan));
        let mut first = Engine::new(NoopDevice)
            .with_shared_kernels(table.clone())
            .unwrap();
        first
            .kernel(
                "limit",
                &body,
                poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
            )
            .unwrap();
        assert_eq!(first.kernels_resolved, 1);
        let mut second = Engine::new(NoopDevice).with_shared_kernels(table).unwrap();
        let tiny = NonZeroU64::new(1).unwrap();
        let ExecError::Load(load) = second.kernel("limit", &body, tiny).unwrap_err() else {
            panic!("expected a load error");
        };
        assert!(
            matches!(
                *load,
                LoadError::Codegen {
                    source: poot_codegen::CompileError::ArtifactTooLarge(ArtifactTooLarge {
                        limit: 1,
                        ..
                    }),
                    ..
                }
            ),
            "{load:?}"
        );
        assert_eq!(second.kernels_resolved, 0, "the hit resolved nothing");
    }
}

#[cfg(test)]
mod arena_slot_alloc_tests {
    use super::*;
    use crate::device::DeviceTime;
    use poot_runtime_common::BufferRole;
    use poot_target::Backend;

    /// Records every `elems` a call actually reached `Device::allocate` with (never recomputes one).
    #[derive(Default)]
    struct RecordingDevice {
        seen_elems: Vec<usize>,
    }

    impl Device for RecordingDevice {
        type Buffer = ();
        type Kernel = String;
        type Recording = ();
        type Error = std::convert::Infallible;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
            CopyMechanism::Native
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            poot_graph_plan::Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            }
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            Vec::new()
        }
        fn allocate(
            &mut self,
            _role: BufferRole,
            _storage: BufferStorage,
            elems: usize,
        ) -> Result<(), std::convert::Infallible> {
            self.seen_elems.push(elems);
            Ok(())
        }
        fn view(&self, _buffer: &(), _storage: BufferStorage) -> Result<(), Self::Error> {
            // This fake keeps no storage: a view is the same nothing.
            Ok(())
        }
        fn buffer_elems(&self, _buffer: &()) -> usize {
            // This fake keeps no storage, so it states no bound: the length check passes every dispatch.
            usize::MAX
        }
        fn load_kernel(
            &mut self,
            key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<String, std::convert::Infallible> {
            Ok(key.to_string())
        }
        fn begin(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn copy(
            &mut self,
            _src: &(),
            _src_offset: u64,
            _dst: &(),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn write_with(
            &mut self,
            _dst: &(),
            _offset: usize,
            _len: usize,
            _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn read(&mut self, _src: &(), _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }

    /// Review F3: `BufferPlan::slots()` hands out a packed slot's already native device-element count
    /// (e.g. 4 `u32` words for 8 packed BF16 logical elements) - `load_entry`'s arena loop must pass
    /// that straight to `Device::allocate`, never back through `Self::allocate`'s own
    /// `BufferStorage::device_elems` conversion, which would halve it again. Mutation: call
    /// `self.allocate(role, storage, elems)` here instead of `self.allocate_arena_slot` (as
    /// `load_entry` did before this fix) - `RecordingDevice` then observes `2`, not the slot's own `4`,
    /// and the row goes red.
    #[test]
    fn arena_slot_native_elems_reach_device_allocate_unconverted() {
        let mut engine = Engine::new(RecordingDevice::default());
        let packed = BufferStorage::bf16_packed();
        let slot_native_elems = 4usize;

        engine
            .allocate_arena_slot("slot", BufferRole::Activation, packed, slot_native_elems)
            .unwrap();

        assert_eq!(
            engine.device.seen_elems,
            vec![slot_native_elems],
            "a packed arena slot's own native element count must reach Device::allocate unconverted, \
             not BufferStorage::device_elems applied to it a second time"
        );
    }
}

/// Card 1007: a packed-F16 `DenseContraction` weight reaches the device as its checkpoint bytes in `u32` words,
/// through the production `load_weights`/`add_entry` path of a compiled program.
#[cfg(test)]
mod f16_packed_weight_upload_tests {
    use super::*;
    use crate::Executor;
    use poot_graph_ir::{Builder, MatmulPrecision};
    use poot_graph_plan::{
        CompileOptions, multi_device::topology::DeviceId, staged::DevicePlacement,
        staged::ExpertPlacement, staged::Partition, staged::TargetSet, staged::compile_staged,
    };
    use poot_quant::StoredBytes;
    use poot_quant::weights::{DenseWeight, WeightEntry};
    use poot_runtime_common::BufferRole;
    use poot_target::Backend;
    use poot_weights::{AttnRole, FfnRole, WeightId, WeightMap, WeightRole, WeightView};

    const PROJECTION_INPUT: WeightId = WeightId::layer(0, WeightRole::Attn(AttnRole::Q));
    const PROJECTION_WEIGHT: WeightId = WeightId::layer(0, WeightRole::Ffn(FfnRole::Gate));

    /// Records every allocation (role, storage, native elements) and every write, by buffer index.
    #[derive(Default)]
    struct UploadRecorder {
        allocations: Vec<(BufferRole, BufferStorage, usize)>,
        writes: Vec<(usize, Vec<u8>)>,
        upload: WeightUpload,
        /// The device's memory is the host's RAM ([`Device::unified_memory`]).
        unified: bool,
        /// Runs once the device has the destination and before the first stored byte is read into it:
        /// the instant between a load's validation and its upload.
        before_fill: Option<Box<dyn FnMut()>>,
    }

    impl Device for UploadRecorder {
        type Buffer = usize;
        type Kernel = ();
        type Recording = ();
        type Error = std::convert::Infallible;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
            CopyMechanism::Native
        }

        fn weight_upload(&self) -> WeightUpload {
            self.upload
        }

        fn unified_memory(&self) -> bool {
            self.unified
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            poot_graph_plan::Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            }
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            Vec::new()
        }
        fn allocate(
            &mut self,
            role: BufferRole,
            storage: BufferStorage,
            elems: usize,
        ) -> Result<usize, std::convert::Infallible> {
            self.allocations.push((role, storage, elems));
            Ok(self.allocations.len() - 1)
        }
        fn view(&self, buffer: &usize, storage: BufferStorage) -> Result<usize, Self::Error> {
            // A view is the allocation's own id, admitted by the one storage rule.
            let (_, slot, elems) = self.allocations[*buffer];
            slot.view_elems(elems, storage)
                .expect("the engine views an arena slot it allocated");
            Ok(*buffer)
        }
        fn buffer_elems(&self, buffer: &usize) -> usize {
            self.allocations[*buffer].2
        }
        fn load_kernel(
            &mut self,
            _key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn begin(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn copy(
            &mut self,
            _src: &usize,
            _src_offset: u64,
            _dst: &usize,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn write_with(
            &mut self,
            dst: &usize,
            offset: usize,
            len: usize,
            fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), std::convert::Infallible> {
            if let Some(before_fill) = &mut self.before_fill {
                before_fill();
            }
            let mut bytes = vec![0u8; len];
            fill(offset..offset + len, &mut bytes);
            self.writes.push((*dst, bytes));
            Ok(())
        }
        fn read(&mut self, _src: &usize, _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }

    /// `N * K` is odd, so the last packed word carries one element and a zero pad.
    const N: usize = 5;
    const K: usize = 7;

    /// `matmul(x, transpose(w))` with `w` an F16 `[N, K]` const holding `w_bits`, compiled for the recorder's
    /// target and added as an entry over a store holding both consts.
    fn add_projection(
        engine: &mut Engine<UploadRecorder>,
        w_bits: &[u16],
    ) -> Result<EntryId, ExecError> {
        add_projection_declared(engine, w_bits, DType::F16, DType::F16)
    }

    /// [`add_projection`] where the graph declares `w` as `declared` while the store holds `w_bits` as `stored`.
    fn add_projection_declared(
        engine: &mut Engine<UploadRecorder>,
        w_bits: &[u16],
        stored: DType,
        declared: DType,
    ) -> Result<EntryId, ExecError> {
        let store = projection_store(w_bits, stored, StoredBytes::from);
        load_projection(engine, store, declared, MatmulPrecision::Exact)
    }

    /// The projection's store: an f32 input and a weight of `stored` dtype holding `w_bits`, each tensor's
    /// bytes owned through `own` (heap bytes, or a view of a mapped file).
    fn projection_store(
        w_bits: &[u16],
        stored: DType,
        mut own: impl FnMut(Vec<u8>) -> StoredBytes,
    ) -> Arc<WeightStore> {
        let x_bytes: Vec<u8> = (0..4 * K).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let w_bytes: Vec<u8> = w_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut store = WeightStore::builder();
        for (id, dtype, shape, bytes) in [
            (PROJECTION_INPUT, DType::F32, vec![4, K], x_bytes),
            (PROJECTION_WEIGHT, stored, vec![N, K], w_bytes),
        ] {
            store
                .insert(
                    id.const_name(),
                    WeightEntry::Dense(DenseWeight::try_new(dtype, shape, own(bytes)).unwrap()),
                )
                .unwrap();
        }
        Arc::new(store.build())
    }

    /// Load the projection graph over `store` into `engine`, declaring `w` as `declared`, its products at
    /// `precision`.
    fn load_projection(
        engine: &mut Engine<UploadRecorder>,
        store: Arc<WeightStore>,
        declared: DType,
        precision: MatmulPrecision,
    ) -> Result<EntryId, ExecError> {
        let b = Builder::for_tests();
        let x = b
            .constant(&PROJECTION_INPUT.const_name(), TensorType::f32(vec![4, K]))
            .unwrap();
        let w = b
            .constant(
                &PROJECTION_WEIGHT.const_name(),
                TensorType::new(vec![N, K], declared),
            )
            .unwrap();
        let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        let g = b.finish(out).unwrap();
        let mut weights = WeightMap::builder(&store);
        for id in [PROJECTION_INPUT, PROJECTION_WEIGHT] {
            weights
                .map(id, WeightView::Stored(id.const_name().into()))
                .unwrap();
        }
        let weights = weights.build();
        let program = compile_staged(
            &g,
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::AllResident,
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &CompileOptions {
                declare_precision: true,
                ..CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                    .with_matmul_precision(precision)
            },
        )
        .expect("the projection compiles");
        let exe = engine.load_weights(store, Arc::new(weights))?;
        engine.add_entry(exe, &program)
    }

    const VOCAB: usize = 11;

    /// A tied language-model head over one stored tensor `t`: the embedding gathered by token and the head
    /// contraction over `h`, both ids viewing `t` (so the planner keeps the embedding a device constant, an
    /// untied one would be hosted), compiled under each of `precisions` in turn (every program declares the
    /// precision the policy admits, so a `Narrow` head narrows) and added as an entry of one engine over one
    /// store. Returns the engine's weight allocations and the bytes the store served.
    fn add_tied_head(
        bits: &[u16],
        precisions: &[MatmulPrecision],
    ) -> Result<(Vec<(BufferStorage, usize)>, u64), ExecError> {
        let embed = WeightId::model(WeightRole::Embed);
        let head = WeightId::model(WeightRole::Head);
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        // A file the store maps, so its read counter sees every pass over the bytes.
        let path = poot_test_util::unique_temp_path("tied_head.bin");
        std::fs::write(&path, &bytes).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let mut store = WeightStore::builder();
        store
            .insert(
                "t",
                WeightEntry::Dense(
                    DenseWeight::try_new(DType::BF16, vec![VOCAB, K], mapped).unwrap(),
                ),
            )
            .unwrap();
        let store = Arc::new(store.build());
        let mut map = WeightMap::builder(&store);
        for id in [embed, head] {
            map.map(id, WeightView::Stored("t".into())).unwrap();
        }
        let map = map.build();
        let b = Builder::for_tests();
        let table = b
            .weight(
                poot_graph_ir::WeightRef::whole(embed),
                TensorType::new(vec![VOCAB, K], DType::BF16),
            )
            .unwrap();
        let tied = b
            .weight(
                poot_graph_ir::WeightRef::whole(head),
                TensorType::new(vec![VOCAB, K], DType::BF16),
            )
            .unwrap();
        let token = b
            .slot(
                poot_graph_ir::Slot::Token,
                TensorType::new(vec![4], DType::I32),
            )
            .unwrap();
        let h = b
            .cast(b.gather(table, 0, token).unwrap(), DType::F32)
            .unwrap();
        let logits = b.matmul(h, b.transpose(tied, vec![1, 0]).unwrap()).unwrap();
        let g = b.finish(logits).unwrap();
        let mut engine = Engine::new(UploadRecorder::default());
        let map = Arc::new(map);
        for &precision in precisions {
            let program = compile_staged(
                &g,
                &TargetSet::single(DeviceId(0), engine.device().target()),
                &Partition {
                    experts: ExpertPlacement::AllResident,
                    devices: DevicePlacement::Single(DeviceId(0)),
                },
                &CompileOptions {
                    declare_precision: true,
                    ..CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                        .with_matmul_precision(precision)
                        .with_aliases(map.aliases())
                },
            )
            .expect("the tied head compiles");
            let exe = engine.load_weights(Arc::clone(&store), Arc::clone(&map))?;
            engine.add_entry(exe, &program)?;
        }
        let allocations = engine
            .device
            .allocations
            .iter()
            .filter(|(role, ..)| *role == BufferRole::Weight)
            .map(|&(_, storage, elems)| (storage, elems))
            .collect();
        Ok((allocations, store.bytes_read()))
    }

    /// bf16 words spread over f16's normal and subnormal ranges, both signs.
    fn tied_bits() -> Vec<u16> {
        (0..VOCAB * K)
            .map(|i| (0x3300 + 0x23 * i as u16) | ((i as u16 & 1) << 15))
            .collect()
    }

    /// POOT-1535 (design POOT-1534 section 6): a tied embedding and head are one stored tensor and every program
    /// keeps it in the checkpoint's format, so the device holds one copy whatever the policy: a `Narrow` program whose
    /// head narrows (declared, whatever the schedule) uploads the one packed-bf16 allocation the `Exact` program does,
    /// and the two programs on one engine share it. Before, the head took the f16 lane while the embedding's gather
    /// kept bf16 words, and the aliased bytes uploaded twice (0.78 GB on qwen3-4b).
    ///
    /// Mutation: in `dense_contraction_weight_storage` return `Some(StorageKind::F16Packed)` for BF16; the head wants
    /// the f16 lane of a bf16 tensor, which has no encoding, and the entry does not load.
    #[test]
    fn a_tied_embedding_and_head_upload_one_copy_in_the_checkpoint_format() {
        let words = (VOCAB * K).div_ceil(2);
        let one_copy = vec![(BufferStorage::bf16_packed(), words)];
        for precisions in [
            &[MatmulPrecision::Narrow][..],
            &[MatmulPrecision::Exact],
            &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
        ] {
            assert_eq!(
                add_tied_head(&tied_bits(), precisions)
                    .expect("the entries load")
                    .0,
                one_copy,
                "{precisions:?}"
            );
        }
    }

    /// POOT-1535: the f16-finite bound is checked at bind, so a weight an exact program already uploaded is still
    /// refused when a narrow program binds it, and one a narrow program uploads is refused by the upload's own read
    /// (POOT-1618): an element past f16's range (bf16 65536) is a typed refusal, not an infinity in the head's
    /// products. Mutation (resident copy): in `Engine::weight_buffer`'s residency-hit branch skip the check (`&&
    /// false` on its condition); the narrow program finds the resident copy, loads, and the `[Exact, Narrow]` case
    /// goes red (`Ok`). Mutation (upload): drop the `finite_in_f16` test in `WeightWriter::read_stream`; the
    /// `[Narrow]` case goes red.
    #[test]
    fn a_weight_past_f16_range_is_refused_when_a_narrow_program_binds_it_after_an_exact_one() {
        let mut bits = tied_bits();
        bits[9] = 0x4780; // +65536
        for precisions in [
            &[MatmulPrecision::Narrow][..],
            &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
        ] {
            match add_tied_head(&bits, precisions) {
                Err(ExecError::Load(error)) => assert!(
                    matches!(
                        *error,
                        LoadError::WeightPastF16Range {
                            index: 9,
                            bits: 0x4780,
                            ..
                        }
                    ),
                    "{precisions:?}: {error}"
                ),
                other => panic!("{precisions:?}: expected WeightPastF16Range, got {other:?}"),
            }
        }
        // The exact program alone computes no f16 value and loads.
        add_tied_head(&bits, &[MatmulPrecision::Exact]).expect("an exact program refuses nothing");
    }

    /// POOT-1618: a program that binds a weight a program before it already checked does not read it again. The tied
    /// head is uploaded as the embedding (no bound) and then met as the head (bound): one read of its own for the
    /// verdict, and a second narrow program, which finds the copy resident and already checked, none. Before, every
    /// program that declared the bound read all of the bytes again before the residency lookup (qwen3-4b: 14.5 GB
    /// scanned of an 8 GB checkpoint, each read from a disk the upload had just evicted). Mutation: in
    /// `ResidentWeight::is_verified` return `false`; the second program reads the table a third time and the
    /// `[Narrow, Narrow]` case goes red.
    #[test]
    fn a_resident_weight_is_read_once_for_every_program_that_declares_its_bound() {
        let table_bytes = (VOCAB * K * 2) as u64;
        for precisions in [
            &[MatmulPrecision::Narrow][..],
            &[MatmulPrecision::Narrow, MatmulPrecision::Narrow],
            &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
        ] {
            let (_, read) = add_tied_head(&tied_bits(), precisions).expect("the entries load");
            assert_eq!(read, 2 * table_bytes, "{precisions:?}");
        }
    }

    /// POOT-1618: where the bound's weight is the first to reach the device, the upload's own read is the check: a
    /// narrowed BF16 projection reads its bytes once (the input's and the weight's, nothing twice), and an element past
    /// f16's range is refused by its index from that read. Mutation (one pass): pass `false` for `finite_in_f16` in
    /// `Engine::weight_buffer`; the check becomes a read of its own and the count goes red. Mutation (the refusal):
    /// drop the `finite_in_f16` test in `WeightWriter::read_stream`; the refusal goes red (`Ok`).
    #[test]
    fn a_narrowed_weight_is_checked_by_the_read_that_uploads_it() {
        let x_len = 4 * K * 4;
        let load = |bits: &[u16]| {
            let path = poot_test_util::unique_temp_path("bound_fused.bin");
            let mut file: Vec<u8> = (0..4 * K).flat_map(|i| (i as f32).to_le_bytes()).collect();
            file.extend(bits.iter().flat_map(|b| b.to_le_bytes()));
            std::fs::write(&path, &file).unwrap();
            let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
            let mut next = 0;
            let store = projection_store(bits, DType::BF16, |bytes| {
                let view = mapped.slice(next..next + bytes.len()).unwrap();
                next += bytes.len();
                view
            });
            let mut engine = Engine::new(UploadRecorder::default());
            let loaded = load_projection(
                &mut engine,
                Arc::clone(&store),
                DType::BF16,
                MatmulPrecision::Narrow,
            );
            (loaded, store.bytes_read())
        };
        let bits: Vec<u16> = (0..N * K).map(|i| 0x3c00 + 37 * i as u16 % 0x300).collect();
        let (loaded, read) = load(&bits);
        loaded.expect("a finite weight loads");
        assert_eq!(read, (x_len + bits.len() * 2) as u64, "each byte read once");
        let mut past = bits.clone();
        past[7] = 0x4780; // +65536
        match load(&past).0 {
            Err(ExecError::Load(error)) => assert!(
                matches!(
                    *error,
                    LoadError::WeightPastF16Range {
                        index: 7,
                        bits: 0x4780,
                        ..
                    }
                ),
                "{error}"
            ),
            other => panic!("expected WeightPastF16Range, got {other:?}"),
        }
    }

    /// `RssFile` of this process in bytes: the file-backed pages (a mapped checkpoint's) in its page tables.
    fn rss_file_bytes() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let kib: u64 = status
            .lines()
            .find_map(|line| {
                line.strip_prefix("RssFile:")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
            .expect("RssFile in /proc/self/status");
        kib * 1024
    }

    /// A [`mapped_projection`] ready for its `add_entry`: the engine over `device`, the loaded executable, the
    /// compiled program, the store (for its read counter), the file's path guard and the weight's byte length.
    type MappedProjection = (
        Engine<UploadRecorder>,
        ExecutableId,
        StagedProgram,
        Arc<WeightStore>,
        poot_test_util::UniqueTempPath,
        usize,
    );

    /// The mapped-checkpoint projection of the next two tests: an `[4, WIDTH]` input and a `[ROWS, WIDTH]`
    /// weight of 1.5s in one file, compiled and loaded on `device` but not yet uploaded, so a test measures
    /// the production `add_entry` alone.
    fn mapped_projection(
        device: UploadRecorder,
        name: &str,
        rows: usize,
        width: usize,
    ) -> MappedProjection {
        let x_len = 4 * width * 4;
        let w_len = rows * width * 4;
        let path = poot_test_util::unique_temp_path(name);
        let mut fill = vec![0u8; x_len + w_len];
        fill[x_len..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|word| word.copy_from_slice(&1.5f32.to_le_bytes()));
        {
            let file = std::fs::File::create(&path).unwrap();
            std::io::Write::write_all(&mut &file, &fill).unwrap();
            file.sync_all().unwrap();
        }
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let mut store = WeightStore::builder();
        for (id, shape, range) in [
            (PROJECTION_INPUT, vec![4, width], 0..x_len),
            (PROJECTION_WEIGHT, vec![rows, width], x_len..x_len + w_len),
        ] {
            let dense =
                DenseWeight::try_new(DType::F32, shape, mapped.slice(range).unwrap()).unwrap();
            store
                .insert(id.const_name(), WeightEntry::Dense(dense))
                .unwrap();
        }
        let store = Arc::new(store.build());

        let b = Builder::for_tests();
        let x = b
            .constant(
                &PROJECTION_INPUT.const_name(),
                TensorType::f32(vec![4, width]),
            )
            .unwrap();
        let w = b
            .constant(
                &PROJECTION_WEIGHT.const_name(),
                TensorType::f32(vec![rows, width]),
            )
            .unwrap();
        let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        let g = b.finish(out).unwrap();
        let mut weights = WeightMap::builder(&store);
        for id in [PROJECTION_INPUT, PROJECTION_WEIGHT] {
            weights
                .map(id, WeightView::Stored(id.const_name().into()))
                .unwrap();
        }
        let weights = weights.build();
        let mut engine = Engine::new(device);
        let program = compile_staged(
            &g,
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::AllResident,
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
        )
        .expect("the projection compiles");
        let exe = engine
            .load_weights(Arc::clone(&store), Arc::new(weights))
            .unwrap();
        (engine, exe, program, store, path, w_len)
    }

    /// POOT-1382 / POOT-1416: a weight uploaded from a mapped checkpoint never enters the process's resident
    /// set (`RssFile`) and is read from its file exactly once: the upload reads by `pread` into the device's
    /// staging, not through the mapping, so the checkpoint is not counted in the host beside its device copy
    /// and no release step is needed. The weight is 8 MiB; the device received every byte; the file's own
    /// read counter shows each byte of the input and the weight read once.
    ///
    /// Mutation: have `WeightWriter::read_one` copy from the mapping (`dense.bytes().as_slice()`) instead of
    /// `read_at`; `RssFile` grows by the weight and this row goes red. A second pass over the bytes (a
    /// separate validation read) doubles the counter and goes red on the equality.
    #[test]
    fn an_uploaded_mapped_weight_is_read_once_and_never_resident() {
        const ROWS: usize = 2048;
        const WIDTH: usize = 1024;
        let (mut engine, exe, program, store, _path, w_len) =
            mapped_projection(UploadRecorder::default(), "read_once.bin", ROWS, WIDTH);
        let before = rss_file_bytes();
        engine.add_entry(exe, &program).unwrap();
        let resident = rss_file_bytes().saturating_sub(before);

        assert!(
            engine
                .device
                .writes
                .iter()
                .any(|(_, bytes)| bytes.len() >= w_len
                    && bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|word| *word == 1.5f32.to_le_bytes())),
            "the device received the whole weight"
        );
        assert!(
            resident < w_len as u64 / 8,
            "an uploaded {w_len}-byte weight left {resident} bytes of it resident"
        );
        assert_eq!(
            store.bytes_read(),
            (w_len + 4 * WIDTH * 4) as u64,
            "each byte of the file was read exactly once"
        );
    }

    /// POOT-1416 (owner Q2): on a unified-memory device the upload drops the page cache of every range it
    /// staged, so the checkpoint is not resident beside its device copy; on a discrete device the cache is
    /// kept for the next load. The control is the same upload on the discrete device, whose file stays
    /// cached.
    ///
    /// Mutation: pass `false` for `evict` in `Engine::weight_writer`; the unified run keeps its cache and this
    /// row goes red.
    #[test]
    fn a_unified_memory_upload_drops_the_page_cache_it_staged() {
        const ROWS: usize = 4096;
        const WIDTH: usize = 1024;
        let cached = |unified: bool| {
            let device = UploadRecorder {
                unified,
                ..UploadRecorder::default()
            };
            let (mut engine, exe, program, _store, path, _) =
                mapped_projection(device, "evict.bin", ROWS, WIDTH);
            engine.add_entry(exe, &program).unwrap();
            poot_test_util::cached_pages(&path)
        };
        let (kept, pages) = cached(false);
        assert!(
            kept * 10 > pages * 9,
            "control: a discrete device keeps the cache ({kept} of {pages} pages)"
        );
        let (left, pages) = cached(true);
        assert!(
            left * 10 < pages,
            "a unified-memory device drops it ({left} of {pages} pages remain)"
        );
    }

    /// ADR-0103 amendment, boundary 2 (POOT-1099): a store whose mapped checkpoint file was truncated after
    /// it was loaded is refused by `add_entry` as the typed `LoadError::SourceChanged`, before anything is
    /// allocated or written, and without touching a page of the truncated file.
    ///
    /// Mutation: ignore the `check_sources` result in `Engine::add_entry`; the entry reads the truncated
    /// pages and the test process dies with `SIGBUS`.
    #[test]
    fn add_entry_refuses_a_store_whose_mapped_file_changed() {
        let path = poot_test_util::unique_temp_path("bind_changed.bin");
        let bits = finite_bits();
        std::fs::write(&path, vec![0u8; 4 * K * 4 + bits.len() * 2]).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        // The input is the file's head, the weight its tail.
        let mut next = 0;
        let store = projection_store(&bits, DType::F16, |bytes| {
            let view = mapped.slice(next..next + bytes.len()).unwrap();
            next += bytes.len();
            view
        });
        let mut engine = Engine::new(UploadRecorder::default());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        let error =
            load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
        assert!(
            matches!(&error, ExecError::Load(load) if matches!(**load, LoadError::SourceChanged(_))),
            "{error:?}"
        );
        assert!(
            engine.device.allocations.is_empty() && engine.device.writes.is_empty(),
            "nothing was allocated or written"
        );
    }

    /// ADR-0103 amendment, boundary 2 after the reads (POOT-1300): a mapped checkpoint file modified in
    /// place after the load validated it and after `add_entry`'s check before the reads, at the moment
    /// the weight is being uploaded, is refused as the typed `LoadError::SourceChanged`, and no entry is
    /// published. Without the check after the reads the same entry loads with the modified bytes.
    ///
    /// Mutation: drop the `check_sources` after `load_entry` in `Engine::add_part`; `add_entry` returns
    /// `Ok` and this row goes red.
    #[test]
    fn add_entry_refuses_a_file_modified_while_its_weight_uploads() {
        let path = poot_test_util::unique_temp_path("bind_modified_during_upload.bin");
        let bits = finite_bits();
        let file_len = 4 * K * 4 + bits.len() * 2;
        std::fs::write(&path, vec![0u8; file_len]).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let mut next = 0;
        let store = projection_store(&bits, DType::F16, |bytes| {
            let view = mapped.slice(next..next + bytes.len()).unwrap();
            next += bytes.len();
            view
        });
        let mut engine = Engine::new(UploadRecorder::default());
        let modified = path.to_path_buf();
        engine.device.before_fill = Some(Box::new(move || {
            // Same length, so only the timestamps show it; `mtime` is set explicitly (nanosecond
            // identity), so a coarse-timestamp filesystem cannot hide the write.
            std::fs::write(&modified, vec![0x5au8; file_len]).unwrap();
            std::fs::OpenOptions::new()
                .write(true)
                .open(&modified)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000))
                .unwrap();
        }));
        let error =
            load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
        assert!(
            matches!(&error, ExecError::Load(load) if matches!(**load, LoadError::SourceChanged(_))),
            "{error:?}"
        );
    }

    /// POOT-1416 (P1): a checkpoint file truncated while its weight uploads is a typed
    /// `LoadError::WeightRead` (an `UnexpectedEof` from the positional read) and no entry is published: the
    /// upload reads the file, not the mapping, so the missing pages are an error value and not the `SIGBUS`
    /// that ends the process. The truncation happens at the instant the device has the destination and
    /// before the first stored byte is read.
    ///
    /// Mutation: read the weight through the mapping (`dense.bytes().as_slice()` in `WeightWriter::read_one`);
    /// the test process dies with `SIGBUS` and this row dies with it.
    #[test]
    fn a_file_truncated_while_its_weight_uploads_is_a_typed_read_error() {
        let path = poot_test_util::unique_temp_path("bind_truncated_during_upload.bin");
        let bits = finite_bits();
        std::fs::write(&path, vec![0u8; 4 * K * 4 + bits.len() * 2]).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let mut next = 0;
        let store = projection_store(&bits, DType::F16, |bytes| {
            let view = mapped.slice(next..next + bytes.len()).unwrap();
            next += bytes.len();
            view
        });
        let mut engine = Engine::new(UploadRecorder::default());
        let truncated = path.to_path_buf();
        engine.device.before_fill = Some(Box::new(move || {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&truncated)
                .unwrap()
                .set_len(0)
                .unwrap();
        }));
        let error =
            load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
        assert!(
            matches!(
                &error,
                ExecError::Load(load) if matches!(
                    &**load,
                    LoadError::WeightRead { source: poot_quant::ReadError::Io(io), .. }
                        if io.kind() == std::io::ErrorKind::UnexpectedEof
                )
            ),
            "{error:?}"
        );
    }

    /// Distinct finite binary16 words, one per weight element.
    fn finite_bits() -> Vec<u16> {
        (0..N * K).map(|i| 0x3c00 + 37 * i as u16).collect()
    }

    /// Card 1007 acceptance row 2: the F16 const is allocated as packed-F16 storage of `ceil(N * K / 2)` words and
    /// written with exactly the checkpoint's bytes, zero-padded to the last word: no f32 host copy exists. No
    /// weight buffer of `N * K` f32 elements is allocated either.
    ///
    /// Mutation: in `lanes::encode_range`'s `PackedWordsFiniteF16` arm, widen each element to f32 bytes on upload;
    /// the written bytes are twice as long and this row goes red.
    #[test]
    fn an_f16_contraction_weight_uploads_its_two_byte_words_packed() {
        let mut engine = Engine::new(UploadRecorder::default());
        let bits = finite_bits();
        add_projection(&mut engine, &bits).expect("the entry loads");
        let device = &engine.device;
        let packed: Vec<usize> = device
            .allocations
            .iter()
            .enumerate()
            .filter(|(_, (_, storage, _))| *storage == BufferStorage::f16_packed())
            .map(|(index, _)| index)
            .collect();
        assert_eq!(packed.len(), 1, "allocations: {:?}", device.allocations);
        let buffer = packed[0];
        assert_eq!(
            device.allocations[buffer],
            (
                BufferRole::Weight,
                BufferStorage::f16_packed(),
                (N * K).div_ceil(2)
            )
        );
        let mut want: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        want.resize((N * K).div_ceil(2) * 4, 0);
        let written: Vec<&Vec<u8>> = device
            .writes
            .iter()
            .filter(|(dst, _)| *dst == buffer)
            .map(|(_, bytes)| bytes)
            .collect();
        assert_eq!(
            written,
            vec![&want],
            "the packed weight's upload is its stored bytes, padded"
        );
        assert!(
            !device
                .allocations
                .iter()
                .any(|&(role, storage, elems)| role == BufferRole::Weight
                    && storage == BufferStorage::f32()
                    && elems == N * K),
            "no f32 weight buffer of the F16 weight's size: {:?}",
            device.allocations
        );
    }

    /// Card 1007: a packed-F16 weight holding an infinity is refused at upload with a typed error naming the
    /// weight and the element, since the generated bodies decode binary16 over its finite values only.
    ///
    /// Mutation: drop the non-finite scan in `WeightWriter::read_stream` (scan an empty slice); the entry
    /// loads and this row goes red.
    #[test]
    fn a_non_finite_packed_f16_weight_is_a_typed_refusal() {
        let mut engine = Engine::new(UploadRecorder::default());
        let mut bits = finite_bits();
        bits[5] = 0xfc00; // -inf
        match add_projection(&mut engine, &bits) {
            Err(ExecError::Load(error)) => match *error {
                LoadError::NonFiniteF16Weight { name, index, bits } => {
                    assert_eq!(
                        (name.as_str(), index, bits),
                        (PROJECTION_WEIGHT.const_name().as_str(), 5, 0xfc00)
                    );
                }
                other => panic!("expected NonFiniteF16Weight, got {other}"),
            },
            Err(other) => panic!("expected NonFiniteF16Weight, got {other}"),
            Ok(_) => panic!("a non-finite packed-F16 weight loaded"),
        }
    }

    /// The projection over a BF16 weight of `w_bits`, its products narrowed (on the recorder's RADV caps, whose
    /// only fragment is f16: the contraction multiplies in f16).
    fn add_narrow_bf16_projection(
        engine: &mut Engine<UploadRecorder>,
        w_bits: &[u16],
    ) -> Result<EntryId, ExecError> {
        let store = projection_store(w_bits, DType::BF16, StoredBytes::from);
        load_projection(engine, store, DType::BF16, MatmulPrecision::Narrow)
    }

    /// POOT-1535: a BF16 weight whose contraction multiplies in f16 is uploaded as the checkpoint holds it, once:
    /// one packed-bf16 buffer of `ceil(N * K / 2)` words holding each element's bf16 bits, and no f16 copy. The
    /// rounding to f16 is the contraction's staging. The same weight under `Exact` uploads the same words.
    ///
    /// Mutation: in `dense_contraction_weight_storage` return `Some(StorageKind::F16Packed)` for BF16; the weight
    /// plans an f16 lane no encoding fills and this row goes red.
    #[test]
    fn a_bf16_weight_of_an_f16_contraction_uploads_in_its_checkpoint_format_once() {
        // bf16 values spread over the f16 normal and subnormal ranges, both signs.
        let bits: Vec<u16> = (0..N * K)
            .map(|i| (0x3300 + 0x23 * i as u16) | ((i as u16 & 1) << 15))
            .collect();
        let mut want: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        want.resize((N * K).div_ceil(2) * 4, 0);
        for precision in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
            let mut engine = Engine::new(UploadRecorder::default());
            let store = projection_store(&bits, DType::BF16, StoredBytes::from);
            load_projection(&mut engine, store, DType::BF16, precision).expect("the entry loads");
            let device = &engine.device;
            let lanes = |storage: BufferStorage| {
                device
                    .allocations
                    .iter()
                    .enumerate()
                    .filter(|(_, (role, s, _))| *role == BufferRole::Weight && *s == storage)
                    .map(|(index, _)| index)
                    .collect::<Vec<usize>>()
            };
            assert_eq!(
                lanes(BufferStorage::f16_packed()),
                Vec::<usize>::new(),
                "{precision:?}"
            );
            let bf16 = lanes(BufferStorage::bf16_packed());
            assert_eq!(bf16.len(), 1, "{precision:?}: {:?}", device.allocations);
            let written: Vec<&Vec<u8>> = device
                .writes
                .iter()
                .filter(|(dst, _)| *dst == bf16[0])
                .map(|(_, bytes)| bytes)
                .collect();
            assert_eq!(written, vec![&want], "{precision:?}");
        }
    }

    /// POOT-1458 (the ADR-0116 constant rule): a BF16 weight of an f16 contraction past f16's range (65536, the
    /// first bf16 above 65504's rounding limit) is refused at bind with a typed error naming the weight, the element
    /// and its bits, instead of reaching the products as an infinity. Mutation: drop the scan in
    /// `WeightBinder::check_finite_in_f16` (return `Ok(())`); the entry loads and this row goes red.
    #[test]
    fn a_bf16_weight_past_the_f16_range_of_its_contraction_is_refused_at_bind() {
        let mut bits = vec![0x3f80u16; N * K];
        bits[9] = 0xc780; // -65536
        let mut engine = Engine::new(UploadRecorder::default());
        match add_narrow_bf16_projection(&mut engine, &bits) {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightPastF16Range { name, index, bits } => assert_eq!(
                    (name.as_str(), index, bits),
                    (PROJECTION_WEIGHT.const_name().as_str(), 9, 0xc780)
                ),
                other => panic!("expected WeightPastF16Range, got {other}"),
            },
            Err(other) => panic!("expected WeightPastF16Range, got {other}"),
            Ok(_) => panic!("a bf16 weight past the f16 range loaded into the f16 lane"),
        }
    }

    /// Card 1008 (and Card 1007's review row): a graph that declares a stored-F16 contraction weight F32 is
    /// refused at load with a typed error naming the weight and both dtypes. Neither the plan's f32 lane nor a
    /// host-widened copy ever holds the weight.
    ///
    /// Mutation: delete the `dense.dtype() != aval.dtype` check in `Engine::weight_buffer`; the weight then
    /// reaches `WeightBinder::writer` and fails as the untyped-by-dtype `WeightFormat`, so this row goes red.
    #[test]
    fn a_contraction_weight_declared_f32_but_stored_f16_is_a_typed_refusal() {
        let mut engine = Engine::new(UploadRecorder::default());
        match add_projection_declared(&mut engine, &finite_bits(), DType::F16, DType::F32) {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightDtype {
                    name,
                    stored,
                    declared,
                } => assert_eq!(
                    (name.as_str(), stored, declared),
                    (
                        PROJECTION_WEIGHT.const_name().as_str(),
                        DType::F16,
                        DType::F32
                    )
                ),
                other => panic!("expected WeightDtype, got {other}"),
            },
            Err(other) => panic!("expected WeightDtype, got {other}"),
            Ok(_) => panic!("an F16-stored weight declared F32 loaded"),
        }
        assert!(
            !engine
                .device
                .allocations
                .iter()
                .any(|&(role, storage, elems)| role == BufferRole::Weight
                    && storage == BufferStorage::f32()
                    && elems == N * K),
            "no f32 weight buffer was allocated for the refused weight"
        );
    }

    /// POOT-1066: a size-only (planning) device refuses a stored/declared dtype mismatch exactly as the
    /// byte-taking one does, so a planning pass cannot admit a graph the real upload would refuse, and it
    /// reads none of the store. A packed-F16 weight is sized to the words the byte-taking upload allocates.
    ///
    /// Mutation: skip the dtype check when the device only sizes; the refused weight loads and this row goes
    /// red.
    #[test]
    fn a_size_only_device_refuses_a_dtype_mismatch_and_sizes_a_packed_weight_like_the_byte_taking_one()
     {
        let sized = || {
            Engine::new(UploadRecorder {
                upload: WeightUpload::SizeOnly,
                ..UploadRecorder::default()
            })
        };
        let mut engine = sized();
        match add_projection_declared(&mut engine, &finite_bits(), DType::F16, DType::F32) {
            Err(ExecError::Load(error)) => assert!(
                matches!(*error, LoadError::WeightDtype { .. }),
                "expected WeightDtype, got {error}"
            ),
            Err(other) => panic!("expected WeightDtype, got {other}"),
            Ok(_) => panic!("a size-only upload admitted an F16-stored weight declared F32"),
        }
        assert_eq!(engine.stats().weight_bytes_read, 0);

        let mut sized_engine = sized();
        add_projection(&mut sized_engine, &finite_bits()).expect("the size-only entry loads");
        let mut bytes_engine = Engine::new(UploadRecorder::default());
        add_projection(&mut bytes_engine, &finite_bits()).expect("the entry loads");
        assert_eq!(
            sized_engine.device.allocations,
            bytes_engine.device.allocations
        );
        assert_eq!(sized_engine.stats().weight_bytes_read, 0);
        assert!(bytes_engine.stats().weight_bytes_read > 0);
    }

    /// Card 1011: the plan never retypes a BF16 const, so a BF16-stored weight declared F32 is a refusal like
    /// the F16 one above, not a widening on upload: a typed `WeightDtype` naming the weight and both dtypes,
    /// and no f32 buffer of the weight's size is allocated or written.
    ///
    /// Mutation: re-admit the BF16/F32 pair in `Engine::weight_buffer`'s dtype check (and widen it in
    /// `WeightWriter::read_stream`); the entry loads and this row goes red.
    #[test]
    fn a_bf16_weight_declared_f32_is_a_typed_refusal_never_widened() {
        let mut engine = Engine::new(UploadRecorder::default());
        let bits: Vec<u16> = (0..N * K).map(|i| 0x3f80 + i as u16).collect();
        match add_projection_declared(&mut engine, &bits, DType::BF16, DType::F32) {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightDtype {
                    name,
                    stored,
                    declared,
                } => assert_eq!(
                    (name.as_str(), stored, declared),
                    (
                        PROJECTION_WEIGHT.const_name().as_str(),
                        DType::BF16,
                        DType::F32
                    )
                ),
                other => panic!("expected WeightDtype, got {other}"),
            },
            Err(other) => panic!("expected WeightDtype, got {other}"),
            Ok(_) => panic!("a BF16-stored weight declared F32 loaded"),
        }
        assert!(
            !engine
                .device
                .allocations
                .iter()
                .any(|&(role, storage, elems)| role == BufferRole::Weight
                    && storage == BufferStorage::f32()
                    && elems == N * K),
            "no f32 weight buffer was allocated for the refused weight"
        );
    }
}

/// Card 564: weight binding through the executable's weight map - the map's views to stored byte
/// runs, the typed unbound refusal, residency by what uploads, and the hosted gather fill - driven
/// through the production `load_weights`/`add_entry`/`step` path on a recording device.
#[cfg(test)]
mod weight_source_tests {
    use super::*;
    use poot_runtime_common::BufferRole;
    use poot_target::Backend;

    use crate::{NoSync, StepInputs};
    use poot_graph_ir::test_support::const_weights::ConstWeights;
    use poot_graph_ir::{BinOp, Builder, Graph, IndexRange, WeightRef};

    use poot_graph_plan::{
        CompileOptions, WeightFormats, bind_packed_weights, multi_device::topology::DeviceId,
        staged::DevicePlacement, staged::ExpertPlacement, staged::Partition, staged::TargetSet,
        staged::compile_staged,
    };
    use poot_quant::format::WeightFormat;
    use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey};
    use poot_quant::{PackedPayload, SourceRole, StoredBytes};
    use poot_runtime_common::MemoryCounters;
    use poot_weights::{
        AttnRole, FfnRole, WeightId, WeightMap, WeightMapError, WeightRole, WeightView,
    };
    use std::ops::Range;

    /// Records every allocation (role, storage, native elements) and every write by buffer index,
    /// and charges each allocation to the runtime memory counters `Engine::stats` reads. `cap`, when
    /// set, is the target's single-buffer limit, so `compile`'s legalize sees it.
    #[derive(Default)]
    struct Recorder {
        allocations: Vec<(BufferRole, BufferStorage, usize)>,
        writes: Vec<(usize, Vec<u8>)>,
        /// The byte offset of each entry of `writes`.
        write_offsets: Vec<usize>,
        memory: MemoryCounters,
        cap: Option<u64>,
        upload: WeightUpload,
        /// When set, every replay and synchronize is appended, so a row can order them against a
        /// host's calls.
        log: Option<Arc<std::sync::Mutex<Vec<&'static str>>>>,
        /// Runs at the start of every write, before its first stored byte is read: the instant a checkpoint
        /// file can change under a runtime read.
        before_write: Option<Box<dyn FnMut()>>,
        /// What every read of a device buffer returns (a device-computed value the test scripts); a read of
        /// another length is zeros.
        read_bytes: Option<Vec<u8>>,
    }

    impl Device for Recorder {
        type Buffer = usize;
        type Kernel = ();
        type Recording = ();
        type Error = std::convert::Infallible;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
            CopyMechanism::Native
        }

        fn weight_upload(&self) -> WeightUpload {
            self.upload
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            let mut caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
            if let Some(cap) = self.cap {
                caps.max_buffer_bytes = cap;
            }
            poot_graph_plan::Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps,
            }
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            self.memory.snapshot_all()
        }
        fn allocate(
            &mut self,
            role: BufferRole,
            storage: BufferStorage,
            elems: usize,
        ) -> Result<usize, std::convert::Infallible> {
            let bytes = (elems * storage.element().byte_width()) as u64;
            std::mem::forget(self.memory.record_alloc(role, bytes));
            self.allocations.push((role, storage, elems));
            Ok(self.allocations.len() - 1)
        }
        fn view(&self, buffer: &usize, storage: BufferStorage) -> Result<usize, Self::Error> {
            // A view is the allocation's own id, admitted by the one storage rule.
            let (_, slot, elems) = self.allocations[*buffer];
            slot.view_elems(elems, storage)
                .expect("the engine views an arena slot it allocated");
            Ok(*buffer)
        }
        fn buffer_elems(&self, buffer: &usize) -> usize {
            self.allocations[*buffer].2
        }
        fn load_kernel(
            &mut self,
            _key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn begin(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn copy(
            &mut self,
            _src: &usize,
            _src_offset: u64,
            _dst: &usize,
        ) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
            if let Some(log) = &self.log {
                log.lock().unwrap().push("replay");
            }
            Ok(())
        }
        fn write_with(
            &mut self,
            dst: &usize,
            offset: usize,
            len: usize,
            fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), std::convert::Infallible> {
            if let Some(before_write) = &mut self.before_write {
                before_write();
            }
            let mut bytes = vec![0u8; len];
            fill(offset..offset + len, &mut bytes);
            if let Some(log) = &self.log {
                log.lock().unwrap().push("write");
            }
            self.writes.push((*dst, bytes));
            self.write_offsets.push(offset);
            Ok(())
        }
        fn read(&mut self, _src: &usize, out: &mut [u8]) -> Result<(), std::convert::Infallible> {
            if let Some(bytes) = self
                .read_bytes
                .as_deref()
                .filter(|bytes| bytes.len() == out.len())
            {
                out.copy_from_slice(bytes);
            }
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
            if let Some(log) = &self.log {
                log.lock().unwrap().push("synchronize");
            }
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), std::convert::Infallible> {
            Ok(())
        }
    }

    const N: usize = 4;
    const K: usize = 32;

    fn id(role: WeightRole) -> WeightId {
        WeightId::layer(0, role)
    }

    const Q: WeightRole = WeightRole::Attn(AttnRole::Q);
    const KR: WeightRole = WeightRole::Attn(AttnRole::K);
    const V: WeightRole = WeightRole::Attn(AttnRole::V);
    const GATE: WeightRole = WeightRole::Ffn(FfnRole::Gate);

    fn f32_entry(shape: Vec<usize>, seed: u32) -> WeightEntry {
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..n)
            .flat_map(|i| (seed as f32 * 1000.0 + i as f32).to_le_bytes())
            .collect();
        WeightEntry::Dense(
            DenseWeight::try_new(DType::F32, shape, StoredBytes::from(bytes)).unwrap(),
        )
    }

    fn store(entries: Vec<(&str, WeightEntry)>) -> Arc<WeightStore> {
        let mut store = WeightStore::builder();
        for (key, entry) in entries {
            store.insert(key, entry).unwrap();
        }
        Arc::new(store.build())
    }

    fn map(store: &WeightStore, views: Vec<(WeightId, WeightView)>) -> Arc<WeightMap> {
        let mut map = WeightMap::builder(store);
        for (id, view) in views {
            map.map(id, view).unwrap();
        }
        Arc::new(map.build())
    }

    fn compile(engine: &Engine<Recorder>, g: &Graph) -> StagedProgram {
        compile_staged(
            &g.clone(),
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::AllResident,
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
        )
        .expect("the fixture compiles")
    }

    /// `out = a + b`, both F32 `[N, K]` consts named `a` and `b`; returns the graph and `b`'s id.
    fn sum_of(a: &str, b_name: &str) -> (Graph, ValueId) {
        let b = Builder::for_tests();
        let x = b.constant(a, TensorType::f32(vec![N, K])).unwrap();
        let y = b.constant(b_name, TensorType::f32(vec![N, K])).unwrap();
        let out = b.binary(BinOp::Add, x, y).unwrap();
        (b.finish(out).unwrap(), y.id())
    }

    fn weight_allocations(engine: &Engine<Recorder>) -> u64 {
        engine
            .stats()
            .memory
            .iter()
            .find(|(role, _)| *role == BufferRole::Weight)
            .map_or(0, |(_, snapshot)| snapshot.allocations)
    }

    fn written(engine: &Engine<Recorder>) -> Vec<&[u8]> {
        engine
            .device()
            .writes
            .iter()
            .map(|(_, bytes)| bytes.as_slice())
            .collect()
    }

    /// Load `g` over `weights` twice, once taking the bytes and once only sizing them, and require the
    /// size-only engine to allocate exactly what the byte-taking one does while reading none of the store.
    /// Mutation: have the engine read the store in `WeightUpload::SizeOnly`; the read counter goes red.
    fn assert_size_only_matches_bytes(
        weights: &Arc<WeightStore>,
        mapped: &Arc<WeightMap>,
        g: &Graph,
    ) {
        let load = |upload| {
            let mut engine = Engine::new(Recorder {
                upload,
                ..Recorder::default()
            });
            let program = compile(&engine, g);
            let exe = engine
                .load_weights(Arc::clone(weights), Arc::clone(mapped))
                .unwrap();
            engine.add_entry(exe, &program).unwrap();
            engine
        };
        let bytes = load(WeightUpload::Bytes);
        let sized = load(WeightUpload::SizeOnly);
        assert_eq!(
            sized.device().allocations,
            bytes.device().allocations,
            "size-only allocates what the byte-taking upload allocates"
        );
        let held = |engine: &Engine<Recorder>| {
            engine
                .stats()
                .memory
                .iter()
                .map(|(role, s)| (*role, s.live_bytes))
                .collect::<Vec<_>>()
        };
        assert_eq!(held(&sized), held(&bytes));
        assert!(
            bytes.stats().weight_bytes_read > 0,
            "the byte-taking upload reads the store"
        );
        assert_eq!(
            sized.stats().weight_bytes_read,
            0,
            "size-only reads none of the store"
        );
    }

    fn unbound(result: Result<EntryId, ExecError>) -> (ValueId, String) {
        match result {
            Err(ExecError::Load(error)) => match *error {
                LoadError::Unbound { value, name } => (value, name),
                other => panic!("expected Unbound, got {other}"),
            },
            Err(other) => panic!("expected Unbound, got {other}"),
            Ok(_) => panic!("the entry loaded"),
        }
    }

    /// SC-002: a graph const with no store entry and no step value is a typed refusal naming the
    /// value and the const, before any step runs.
    ///
    /// Mutation: in `WeightBinder::locate`, answer a name no id spells with the first mapped id; the
    /// entry loads and this row goes red.
    #[test]
    fn a_const_with_no_store_entry_and_no_step_value_is_unbound() {
        let mut engine = Engine::new(Recorder::default());
        let a = id(Q).const_name();
        let (g, missing) = sum_of(&a, "b");
        let program = compile(&engine, &g);
        let weights = store(vec![(a.as_str(), f32_entry(vec![N, K], 1))]);
        let mapped = map(
            &weights,
            vec![(id(Q), WeightView::Stored(a.as_str().into()))],
        );
        let exe = engine.load_weights(weights, mapped).unwrap();
        assert_eq!(
            unbound(engine.add_entry(exe, &program)),
            (missing, "b".to_string())
        );
    }

    fn weight_map_refusal(result: Result<ExecutableId, ExecError>) -> WeightMapError {
        match result {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightMap(error) => error,
                other => panic!("expected WeightMap, got {other}"),
            },
            Err(other) => panic!("expected WeightMap, got {other}"),
            Ok(_) => panic!("the weights loaded"),
        }
    }

    /// POOT-1292: a map built against one store and loaded with another that lacks a key the map reads is
    /// a typed refusal at `load_weights` naming the weight and the key, not a panic in the embed gather.
    ///
    /// Mutation: delete the `check_store` call in `Engine::load_weights`; the weights load and this row
    /// goes red.
    #[test]
    fn load_weights_refuses_a_store_missing_a_key_the_map_reads() {
        let mut engine = Engine::new(Recorder::default());
        let embed = WeightId::model(WeightRole::Embed);
        let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
        let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
        let forged = store(vec![("w.other", f32_entry(vec![N, K], 2))]);
        assert_eq!(
            weight_map_refusal(engine.load_weights(forged, mapped)),
            WeightMapError::Missing {
                id: embed,
                key: "w.embed".into()
            }
        );
    }

    /// POOT-1292: a store whose entry under a mapped key is smaller than the map's shape is a typed
    /// refusal naming both shapes, not a slice panic when the embed rows are read.
    ///
    /// Mutation: in `WeightMap::check_store`, skip the comparison against the recorded handle; the
    /// weights load and this row goes red.
    #[test]
    fn load_weights_refuses_a_store_entry_smaller_than_the_mapped_shape() {
        let mut engine = Engine::new(Recorder::default());
        let embed = WeightId::model(WeightRole::Embed);
        let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
        let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
        let forged = store(vec![("w.embed", f32_entry(vec![N - 1, K], 2))]);
        let refusal = weight_map_refusal(engine.load_weights(forged, mapped));
        let WeightMapError::StoreMismatch { id, mapped, stored } = refusal else {
            panic!("expected StoreMismatch, got {refusal}");
        };
        assert_eq!(id, embed);
        assert_eq!(mapped.shape, vec![N, K]);
        assert_eq!(stored.shape, vec![N - 1, K]);
    }

    /// A matching pairing still loads: the check does not refuse what the loaders build.
    #[test]
    fn load_weights_accepts_the_store_the_map_was_built_against() {
        let mut engine = Engine::new(Recorder::default());
        let embed = WeightId::model(WeightRole::Embed);
        let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
        let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
        engine.load_weights(built, mapped).unwrap();
    }

    /// SC-003: under `Map`, a const whose name equals a store key but which the map does not name is
    /// `Unbound`; a map that does name it binds the same graph over the same store, so the store key
    /// is there.
    ///
    /// Mutation: in `WeightBinder::locate`, fall back to a store lookup by the const's name when the
    /// map has no id for it; the const binds and this row goes red.
    #[test]
    fn a_map_const_that_is_only_a_store_key_is_unbound() {
        let q = id(Q).const_name();
        let (g, embed) = sum_of(&q, "w.embed");
        let weights = store(vec![
            (q.as_str(), f32_entry(vec![N, K], 1)),
            ("w.embed", f32_entry(vec![N, K], 2)),
        ]);
        let mapped = map(
            &weights,
            vec![(id(Q), WeightView::Stored(q.as_str().into()))],
        );

        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine.load_weights(Arc::clone(&weights), mapped).unwrap();
        assert_eq!(
            unbound(engine.add_entry(exe, &program)),
            (embed, "w.embed".to_string())
        );

        let embed_id = WeightId::model(WeightRole::Embed);
        let both = map(
            &weights,
            vec![
                (id(Q), WeightView::Stored(q.as_str().into())),
                (embed_id, WeightView::Stored("w.embed".into())),
            ],
        );
        let named = engine.load_weights(weights, both).unwrap();
        engine
            .add_entry(named, &program)
            .expect("once the map names it the store key binds");
    }

    /// SC-005 (S62-9 at the map level): one stored entry viewed by two ids (a head tied to the
    /// embedding) uploads once; two entries upload twice.
    ///
    /// Mutation: key `Loaded::residency` on the const name (`(name.to_string(), storage)`) instead
    /// of the stored spans; the tied map uploads twice and this row goes red.
    #[test]
    fn a_store_entry_viewed_by_two_ids_uploads_once() {
        let embed = WeightId::model(WeightRole::Embed);
        let head = WeightId::model(WeightRole::Head);
        let (g, _) = sum_of(&embed.const_name(), &head.const_name());

        let tied_store = store(vec![("tok", f32_entry(vec![N, K], 1))]);
        let tied = map(
            &tied_store,
            vec![
                (embed, WeightView::Stored("tok".into())),
                (head, WeightView::Stored("tok".into())),
            ],
        );
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine.load_weights(tied_store, tied).unwrap();
        engine.add_entry(exe, &program).unwrap();
        assert_eq!(weight_allocations(&engine), 1, "a tied head uploads once");

        let untied_store = store(vec![
            ("tok", f32_entry(vec![N, K], 1)),
            ("lm", f32_entry(vec![N, K], 2)),
        ]);
        let untied = map(
            &untied_store,
            vec![
                (embed, WeightView::Stored("tok".into())),
                (head, WeightView::Stored("lm".into())),
            ],
        );
        let mut engine = Engine::new(Recorder::default());
        let exe = engine.load_weights(untied_store, untied).unwrap();
        engine.add_entry(exe, &program).unwrap();
        assert_eq!(weight_allocations(&engine), 2, "two entries upload twice");
    }

    /// `x @ w^T` for each of `ids`' weights, `[N, K]` each, summed; `x` is an activation slot.
    fn projections(ids: &[WeightId], formats: &WeightFormats) -> Graph {
        let b = Builder::for_tests();
        let x = b
            .slot(Slot::Activation, TensorType::f32(vec![2, K]))
            .unwrap();
        let mut out = None;
        for id in ids {
            let w = b
                .weight(WeightRef::whole(*id), TensorType::f32(vec![N, K]))
                .unwrap();
            let y = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
            out = Some(match out {
                Some(acc) => b.binary(BinOp::Add, acc, y).unwrap(),
                None => y,
            });
        }
        bind_packed_weights(&b.finish(out.unwrap()).unwrap(), formats).unwrap()
    }

    /// Row views upload exactly the stored rows they name (SC-004's bytes; the device rows are in
    /// the backend suites): a fused `[3N, K]` entry viewed as Q/K/V by `RowRange` and a two-part
    /// `RowStack`, for a dense F32 store, uploaded as the stored element rows.
    #[test]
    fn dense_row_views_upload_their_stored_rows() {
        let fused = f32_entry(vec![3 * N, K], 1);
        let WeightEntry::Dense(dense) = &fused else {
            unreachable!()
        };
        let row = |r: usize| dense.bytes().as_slice()[r * K * 4..(r + 1) * K * 4].to_vec();
        let rows = |range: Range<usize>| range.flat_map(row).collect::<Vec<u8>>();
        let weights = store(vec![
            ("qkv", fused.clone()),
            ("g0", f32_entry(vec![N / 2, K], 2)),
            ("g1", f32_entry(vec![N / 2, K], 3)),
        ]);
        let mut gate = Vec::new();
        for key in ["g0", "g1"] {
            let Some(WeightEntry::Dense(part)) = weights.get(key) else {
                unreachable!()
            };
            gate.extend_from_slice(part.bytes().as_slice());
        }
        let row_range = |r: Range<usize>| WeightView::RowRange {
            key: "qkv".into(),
            rows: r,
        };
        let mapped = map(
            &weights,
            vec![
                (id(Q), row_range(0..N)),
                (id(KR), row_range(N..2 * N)),
                (id(V), row_range(2 * N..3 * N)),
                (
                    id(GATE),
                    WeightView::RowStack(vec![WeightKey::from("g0"), WeightKey::from("g1")]),
                ),
            ],
        );
        let g = projections(&[id(Q), id(KR), id(V), id(GATE)], &WeightFormats::default());
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine
            .load_weights(Arc::clone(&weights), Arc::clone(&mapped))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();
        let writes = written(&engine);
        for (label, want) in [
            ("q", rows(0..N)),
            ("k", rows(N..2 * N)),
            ("v", rows(2 * N..3 * N)),
            ("gate", gate),
        ] {
            assert!(
                writes.contains(&want.as_slice()),
                "{label}: no upload holds its stored rows"
            );
        }
        assert_eq!(weight_allocations(&engine), 4);
        assert_size_only_matches_bytes(&weights, &mapped, &g);
    }

    /// A `RowOrder` view uploads the stored rows it names in the order it names them, one byte run per row
    /// (llama.cpp's paired Q/K rows read back in half-split order): rows `[3, 0, 2, 1]` of a dense F32 entry
    /// upload as those four rows in that order, not as a range.
    /// Mutation: in `WeightBinder::spans`, build the `Part::Ordered` runs from the sorted order; the upload
    /// holds rows `[0, 1, 2, 3]` and this row goes red.
    #[test]
    fn a_row_order_view_uploads_its_rows_in_the_order_it_names() {
        let entry = f32_entry(vec![N, K], 1);
        let WeightEntry::Dense(dense) = &entry else {
            unreachable!()
        };
        let row = |r: usize| dense.bytes().as_slice()[r * K * 4..(r + 1) * K * 4].to_vec();
        let order = [3usize, 0, 2, 1];
        let want: Vec<u8> = order.iter().flat_map(|&r| row(r)).collect();
        let weights = store(vec![("w", entry.clone())]);
        let mapped = map(
            &weights,
            vec![(
                id(Q),
                WeightView::RowOrder {
                    key: "w".into(),
                    order: order.into(),
                },
            )],
        );
        let g = projections(&[id(Q)], &WeightFormats::default());
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine
            .load_weights(Arc::clone(&weights), Arc::clone(&mapped))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();
        assert!(
            written(&engine).contains(&want.as_slice()),
            "no upload holds the rows in the named order"
        );
    }

    /// An I64 index table viewed by `IndexNarrow` uploads its words as I32, narrowed from the
    /// stored I64 bytes (negative words included) and range-checked when the map was built.
    ///
    /// Mutation: in `WeightWriter::read_stream`, copy a narrowed span's stored bytes unchanged; the upload
    /// holds the eight-byte words, the declared I32 const is read at the wrong size and this row
    /// goes red.
    #[test]
    fn an_i64_index_table_view_uploads_its_words_as_i32() {
        let words = [3i64, -1, 7, i64::from(i32::MAX)];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let weights = store(vec![(
            "tid2eid",
            WeightEntry::Dense(
                DenseWeight::try_new(DType::I64, vec![2, 2], StoredBytes::from(bytes)).unwrap(),
            ),
        )]);
        let table = WeightId::layer(0, WeightRole::Moe(poot_weights::MoeRole::HashTable));
        let mapped = map(
            &weights,
            vec![(table, WeightView::IndexNarrow("tid2eid".into()))],
        );
        let b = Builder::for_tests();
        let tokens = b
            .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
            .unwrap();
        let rows = b
            .gather(
                b.constant(&table.const_name(), TensorType::new(vec![2, 2], DType::I32))
                    .unwrap(),
                0,
                tokens,
            )
            .unwrap();
        // The gathered words are the output as they are: the table's range is not declared, so no
        // `I32 -> F32` cast of it is provable (POOT-726).
        let g = b.finish(rows).unwrap();
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine
            .load_weights(Arc::clone(&weights), Arc::clone(&mapped))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();
        let narrowed: Vec<u8> = words
            .iter()
            .flat_map(|&w| (w as i32).to_le_bytes())
            .collect();
        assert!(
            written(&engine).iter().any(|bytes| *bytes == narrowed),
            "no upload holds the table as its narrowed I32 words"
        );
        assert_size_only_matches_bytes(&weights, &mapped, &g);
    }

    /// A hash-routing table declared in `[0, experts)` ([`Builder::constant_ranged`]) is a checked
    /// fact: the weight binder reads every stored word (here narrowed from I64, as the checkpoint
    /// stores `tid2eid`) and refuses a table with one outside, naming the word and the range, before
    /// anything uploads. The same graph over an in-range table loads.
    ///
    /// Mutation: skip the `check_range` call in `weight_buffer`; the out-of-range table uploads and
    /// this row goes red (`load` returns Ok where a `WeightRange` refusal is required).
    #[test]
    fn a_ranged_index_table_with_a_word_outside_its_range_is_refused_at_weight_bind() {
        const EXPERTS: usize = 4;
        let table = WeightId::layer(0, WeightRole::Moe(poot_weights::MoeRole::HashTable));
        let load = |words: [i64; 4]| {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let weights = store(vec![(
                "tid2eid",
                WeightEntry::Dense(
                    DenseWeight::try_new(DType::I64, vec![2, 2], StoredBytes::from(bytes)).unwrap(),
                ),
            )]);
            let mapped = map(
                &weights,
                vec![(table, WeightView::IndexNarrow("tid2eid".into()))],
            );
            let b = Builder::for_tests();
            let tokens = b
                .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
                .unwrap();
            let rows = b
                .gather(
                    b.constant_ranged(
                        &table.const_name(),
                        TensorType::new(vec![2, 2], DType::I32),
                        IndexRange::below(EXPERTS).unwrap(),
                    )
                    .unwrap(),
                    0,
                    tokens,
                )
                .unwrap();
            let g = b.finish(rows).unwrap();
            let mut engine = Engine::new(Recorder::default());
            let program = compile(&engine, &g);
            let exe = engine.load_weights(weights, mapped).unwrap();
            engine.add_entry(exe, &program)
        };

        load([0, 3, 2, 1]).expect("a table inside [0, 4) loads");
        let error = load([0, 3, 4, 1]).expect_err("word 4 is outside [0, 4)");
        match &error {
            ExecError::Load(load) => match &**load {
                LoadError::WeightRange {
                    name,
                    index,
                    value,
                    range,
                } => {
                    assert_eq!(name, &table.const_name());
                    assert_eq!((*index, *value), (2, 4));
                    assert_eq!(*range, IndexRange::below(EXPERTS).unwrap());
                }
                other => panic!("expected a weight range refusal, got {other:?}"),
            },
            other => panic!("expected a load refusal, got {other:?}"),
        }
        assert!(
            error.to_string().contains("[0, 4)"),
            "the refusal names the declared range: {error}"
        );
    }

    /// A cast of a gathered ranged table compiles (its words are proven inside the exactly
    /// representable integers of `f32` from the declaration, through the `Gather` rule), and the
    /// same graph over an undeclared table is refused as an unproven cast.
    ///
    /// Mutation: make `Builder::declare_constant` record `None` for a ranged const; the declared
    /// graph is refused and this row goes red naming the cast.
    #[test]
    fn a_cast_of_a_gathered_ranged_table_compiles_and_an_undeclared_one_is_refused() {
        let graph = |range: Option<IndexRange>| {
            let b = Builder::for_tests();
            let tokens = b
                .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
                .unwrap();
            let aval = TensorType::new(vec![2, 2], DType::I32);
            let table = match range {
                Some(range) => b.constant_ranged("hash.table", aval, range).unwrap(),
                None => b.constant("hash.table", aval).unwrap(),
            };
            let out = b
                .cast(b.gather(table, 0, tokens).unwrap(), DType::F32)
                .unwrap();
            b.finish(out).unwrap()
        };
        let engine = Engine::new(Recorder::default());
        let compiled = |g: &Graph| {
            compile_staged(
                g,
                &TargetSet::single(DeviceId(0), engine.device().target()),
                &Partition {
                    experts: ExpertPlacement::AllResident,
                    devices: DevicePlacement::Single(DeviceId(0)),
                },
                &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
            )
        };
        compiled(&graph(Some(IndexRange::below(4).unwrap())))
            .expect("a gathered table declared in [0, 4) casts to F32");
        let Err(refused) = compiled(&graph(None)) else {
            panic!("an undeclared table's cast is refused");
        };
        assert!(
            matches!(
                refused,
                poot_graph_plan::staged::StagedCompileError::Compile(
                    poot_graph_plan::CompileError::CastRange(_)
                )
            ),
            "expected the cast-range refusal, got {refused:?}"
        );
    }

    /// The packed half of the row-view bytes: a fused Q8_0 `[3N, K]` payload viewed as Q/K/V by
    /// `RowRange` uploads whole block rows (`K / 32` blocks of 34 bytes per row), and a two-part
    /// `RowStack` the parts back to back, each as the packed source's `u32` words.
    ///
    /// Mutation: in `WeightBinder::span`, compute a packed row range's byte offset from element rows
    /// (`rows.start * K`) instead of block rows (`rows.start * row_bytes`); K and V upload the wrong
    /// bytes and this row goes red.
    #[test]
    fn packed_row_views_upload_whole_block_rows() {
        let fused =
            poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3 * N, K], 7);
        let parts = [
            poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [N / 2, K], 8),
            poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [N / 2, K], 9),
        ];
        let blocks = fused.bytes(SourceRole::Blocks).to_vec();
        let row_bytes = blocks.len() / (3 * N);
        let words = |bytes: &[u8]| -> Vec<u8> {
            poot_quant::packed_source_words(bytes)
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect()
        };
        let rows = |r: Range<usize>| words(&blocks[r.start * row_bytes..r.end * row_bytes]);
        let gate = words(
            &[
                parts[0].bytes(SourceRole::Blocks),
                parts[1].bytes(SourceRole::Blocks),
            ]
            .concat(),
        );
        let packed = |payload: &PackedPayload| WeightEntry::Packed(Arc::new(payload.clone()));
        let weights = store(vec![
            ("qkv", packed(&fused)),
            ("g0", packed(&parts[0])),
            ("g1", packed(&parts[1])),
        ]);
        let row_range = |r: Range<usize>| WeightView::RowRange {
            key: "qkv".into(),
            rows: r,
        };
        let mapped = map(
            &weights,
            vec![
                (id(Q), row_range(0..N)),
                (id(KR), row_range(N..2 * N)),
                (id(V), row_range(2 * N..3 * N)),
                (
                    id(GATE),
                    WeightView::RowStack(vec![WeightKey::from("g0"), WeightKey::from("g1")]),
                ),
            ],
        );
        let g = projections(
            &[id(Q), id(KR), id(V), id(GATE)],
            &WeightFormats::from_weight_map(&mapped),
        );
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine
            .load_weights(Arc::clone(&weights), Arc::clone(&mapped))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();
        // Golden, recorded from the per-candidate full-load path at 79bbd35479: Q, K, V and the stacked gate
        // are four Q8_0 sources of four 34-byte block rows, 136 bytes = 34 words + 1 pad word each.
        let weight_elems: Vec<usize> = engine
            .device()
            .allocations
            .iter()
            .filter(|a| a.0 == BufferRole::Weight)
            .map(|a| a.2)
            .collect();
        assert_eq!(weight_elems, [35, 35, 35, 35]);
        let writes = written(&engine);
        for (label, want) in [
            ("q", rows(0..N)),
            ("k", rows(N..2 * N)),
            ("v", rows(2 * N..3 * N)),
            ("gate", gate),
        ] {
            // The device buffer is zero-filled by allocation, so an upload writes the stored rows and
            // leaves the transport's zero guard word to the allocation: the bytes written followed by
            // zeros are the whole transport layout (`packed_source_words`).
            assert!(
                writes
                    .iter()
                    .any(|w| want.starts_with(w) && want[w.len()..].iter().all(|&b| b == 0)),
                "{label}: no upload holds its stored block rows"
            );
        }
        assert_size_only_matches_bytes(&weights, &mapped, &g);
    }

    /// ADR-0103 amendment of 2026-10-27 (POOT-1416): a packed weight whose stored scale is non-finite is
    /// refused by the upload that reads its bytes, as the typed `LoadError::WeightContent` naming the weight
    /// and the first bad element, and no entry is published. The control is the same weight with finite
    /// scales, which loads: the refusal is the content, not the path.
    ///
    /// Mutation: drop the `writer.finish(name)?` after the write in `Engine::weight_buffer`; the weight
    /// uploads zeros and `add_entry` returns `Ok`, so this row goes red.
    #[test]
    fn a_packed_weight_with_a_non_finite_scale_is_refused_by_the_upload_that_reads_it() {
        let load = |nan: bool| {
            let good =
                poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [N, K], 7);
            let mut bytes = good.bytes(SourceRole::Blocks).to_vec();
            // Q8_0 block: an f16 scale `d` then 32 int8 quants; poison the last block's scale.
            let last = bytes.len() - 34;
            bytes[last..last + 2]
                .copy_from_slice(&if nan { 0x7e00u16 } else { 0x3c00 }.to_le_bytes());
            let deferred = PackedPayload::try_new_deferred(
                good.weight(),
                [(SourceRole::Blocks, StoredBytes::from(bytes))],
            )
            .expect("the structure is sound");
            let weights = store(vec![("w", WeightEntry::Packed(Arc::new(deferred)))]);
            let mapped = map(
                &weights,
                vec![(id(Q), WeightView::Stored(WeightKey::from("w")))],
            );
            let g = projections(&[id(Q)], &WeightFormats::from_weight_map(&mapped));
            let mut engine = Engine::new(Recorder::default());
            let program = compile(&engine, &g);
            let exe = engine.load_weights(weights, mapped).unwrap();
            let result = engine.add_entry(exe, &program);
            (result, engine.stats().weight_bytes_read)
        };
        let (control, _) = load(false);
        control.expect("finite scales load");
        let (refused, _) = load(true);
        match refused {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightContent { name, source } => {
                    assert!(name.starts_with(&id(Q).const_name()), "{name}");
                    assert!(
                        matches!(
                            source,
                            poot_quant::PackedWeightError::NonFiniteField { element, .. }
                                if element == (N * K / 32 - 1) * 32
                        ),
                        "{source:?}"
                    );
                }
                other => panic!("expected WeightContent, got {other:?}"),
            },
            other => panic!("expected a load refusal, got {:?}", other.map(|_| ())),
        }
    }

    /// An engine and an embed gather of `w.embed` by the step's tokens, a `[rows, K]` F32 table: the planner
    /// hosts the gather whatever the target's buffer limit is, so the table never reaches the device.
    fn hosted_embed(rows: usize, tokens: usize) -> (Engine<Recorder>, StagedProgram) {
        let engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let embed = WeightId::model(WeightRole::Embed);
        let table = b
            .weight(WeightRef::whole(embed), TensorType::f32(vec![rows, K]))
            .unwrap();
        let ids = b
            .slot(Slot::Token, TensorType::new(vec![1, tokens], DType::I32))
            .unwrap();
        let out = b.gather(table, 0, ids).unwrap();
        let program = compile(&engine, &b.finish(out).unwrap());
        assert_hosts_the_gather(&program);
        (engine, program)
    }

    /// [`hosted_embed`] over a `format` table of `[rows, K]`: its carriers are the sources of a packed weight,
    /// each hosted as stored rows, and the decode stays in the graph.
    fn hosted_packed_embed(
        format: WeightFormat,
        rows: usize,
        tokens: usize,
    ) -> (Engine<Recorder>, StagedProgram) {
        let engine = Engine::new(Recorder::default());
        let descriptor = poot_quant::PackedWeight::try_new(format, [rows, K]).unwrap();
        let b = Builder::for_tests();
        let embed = WeightId::model(WeightRole::Embed);
        let sources: Vec<poot_graph_ir::Traced> = descriptor
            .sources()
            .into_iter()
            .map(|role| {
                b.weight(
                    WeightRef::whole(embed).with_source(role),
                    poot_graph_ir::packed_source_type(descriptor, role),
                )
                .unwrap()
            })
            .collect();
        let table = b.packed_dequant(&sources, descriptor).unwrap();
        let ids = b
            .slot(Slot::Token, TensorType::new(vec![1, tokens], DType::I32))
            .unwrap();
        let out = b.gather(table, 0, ids).unwrap();
        let program = compile(&engine, &b.finish(out).unwrap());
        assert_hosts_the_gather(&program);
        (engine, program)
    }

    fn assert_hosts_the_gather(program: &StagedProgram) {
        let (_, _, stage) = program.stages().next().unwrap();
        assert!(
            stage
                .graph()
                .slots()
                .iter()
                .any(|&(_, slot)| slot == Slot::Owned(poot_graph_plan::HOSTED_ROWS)),
            "the planner hosts the gather"
        );
        assert_eq!(program.hosted().len(), 1);
    }

    fn step_tokens(engine: &mut Engine<Recorder>, exe: ExecutableId, entry: EntryId, ids: &[i32]) {
        let shape = [1, ids.len()];
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &shape,
            poot_tensor::HostView::new(DType::I32, ids.len(), &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
    }

    /// The binder fills a hosted gather from the step's tokens and the map's embed view - here a two-part
    /// `RowStack`, so a token past the first part reads the second - with the rows as STORED: a dense table's
    /// rows as the checkpoint holds them, a Q8_0 table's raw block rows as `u32` words (SC-006: the host
    /// decodes nothing; the device graph does).
    ///
    /// Mutation: in `WeightBinder::gather_rows`, read row 0 for every id; the filled bytes are the first row
    /// repeated and this row goes red.
    #[test]
    fn a_hosted_gather_is_filled_with_the_stored_rows_of_the_ids() {
        let embed = WeightId::model(WeightRole::Embed);
        let ids = [5, 0, 3, 5];
        let dense = [f32_entry(vec![3, K], 1), f32_entry(vec![3, K], 2)];
        let packed = [
            poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3, K], 3),
            poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3, K], 4),
        ];
        let packed_entries = packed
            .iter()
            .map(|payload| WeightEntry::Packed(Arc::new(payload.clone())))
            .collect::<Vec<_>>();
        for (label, parts) in [("dense", dense.to_vec()), ("q8_0", packed_entries)] {
            // The stored bytes of row `token`, as the entry holds them.
            let row = |token: i32| -> Vec<u8> {
                let (part, row) = (token as usize / 3, token as usize % 3);
                match &parts[part] {
                    WeightEntry::Dense(d) => {
                        d.bytes().as_slice()[row * K * 4..(row + 1) * K * 4].to_vec()
                    }
                    WeightEntry::Packed(p) => {
                        let row_bytes = p.weight().source_shape(SourceRole::Blocks)[1];
                        p.bytes(SourceRole::Blocks)[row * row_bytes..(row + 1) * row_bytes].to_vec()
                    }
                }
            };
            let mut want: Vec<u8> = ids.iter().flat_map(|&t| row(t)).collect();
            want.resize(want.len().next_multiple_of(4), 0);
            let weights = store(vec![("e0", parts[0].clone()), ("e1", parts[1].clone())]);
            let mapped = map(
                &weights,
                vec![(
                    embed,
                    WeightView::RowStack(vec![WeightKey::from("e0"), WeightKey::from("e1")]),
                )],
            );
            let (mut engine, program) = if label == "dense" {
                hosted_embed(6, ids.len())
            } else {
                hosted_packed_embed(WeightFormat::Q8_0, 6, ids.len())
            };
            let exe = engine.load_weights(weights, mapped).unwrap();
            let entry = engine.add_entry(exe, &program).unwrap();
            step_tokens(&mut engine, exe, entry, &ids);
            assert!(
                written(&engine).contains(&want.as_slice()),
                "{label}: no step write holds the ids' stored rows"
            );
            let stats = engine.stats();
            assert_eq!(stats.hosted_rows, ids.len() as u64, "{label}");
            assert_eq!(stats.hosted_bytes, want.len() as u64, "{label}");
        }
    }

    /// POOT-1424: a hosted table in a mapped checkpoint stays out of the device and out of the page cache. The
    /// file was just written, so every page of it is cached (the control); `add_entry` plans no upload for the
    /// table, so the device's `Weight` bytes stay below it and `hosted_table_bytes` counts it, and the table's
    /// pages are dropped. A step then gathers its row from the file and
    /// writes the table's stored row.
    ///
    /// Mutation: allocate the table as a `Weight` in the `HOSTED_ROWS` branch of `Engine::load_entry`; the
    /// `Weight` counter reaches the table's size and the first assert goes red. Drop the
    /// `release_hosted` call; the cached-pages assert goes red.
    #[test]
    fn a_hosted_table_uploads_nothing_and_leaves_the_page_cache() {
        const ROWS: usize = 16384;
        let table_bytes = ROWS * K * 4;
        let path = poot_test_util::unique_temp_path("hosted_residency.bin");
        let fill: Vec<u8> = (0..ROWS * K)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        {
            let file = std::fs::File::create(&path).unwrap();
            std::io::Write::write_all(&mut &file, &fill).unwrap();
            file.sync_all().unwrap();
        }
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let dense = DenseWeight::try_new(
            DType::F32,
            vec![ROWS, K],
            mapped.slice(0..table_bytes).unwrap(),
        )
        .unwrap();
        let embed = WeightId::model(WeightRole::Embed);
        let weights = store(vec![("e0", WeightEntry::Dense(dense))]);
        let mapping = map(
            &weights,
            vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
        );
        let (mut engine, program) = hosted_embed(ROWS, 1);
        let exe = engine.load_weights(weights, mapping).unwrap();
        let (cached, pages) = poot_test_util::cached_pages(&path);
        assert!(
            cached * 10 > pages * 9,
            "control: the written file is cached ({cached} of {pages} pages)"
        );

        let entry = engine.add_entry(exe, &program).unwrap();
        let stats = engine.stats();
        let weight_bytes: u64 = stats
            .memory
            .iter()
            .filter(|(role, _)| *role == BufferRole::Weight)
            .map(|(_, memory)| memory.peak_bytes)
            .sum();
        assert!(
            weight_bytes < table_bytes as u64 / 8,
            "the {table_bytes}-byte hosted table reached the device as {weight_bytes} Weight bytes"
        );
        assert_eq!(stats.hosted_table_bytes, table_bytes as u64);
        let (left, pages) = poot_test_util::cached_pages(&path);
        assert!(
            left * 10 < pages,
            "the hosted table left the page cache ({left} of {pages} pages remain)"
        );

        step_tokens(&mut engine, exe, entry, &[ROWS as i32 - 1]);
        assert!(
            written(&engine).contains(&&fill[(ROWS - 1) * K * 4..]),
            "the step wrote the table's last row"
        );
    }

    /// POOT-1416 (ADR-0103 amendment of 2026-10-27): a hosted gather of a deferred packed table checks the
    /// rows it reads. A step naming only finite rows fills them; a step naming a row whose stored scale is
    /// non-finite is the typed `LoadError::WeightContent` and writes nothing for that step.
    ///
    /// Mutation: in `WeightBinder::gather_rows`, read the packed row with `payload.bytes(role)` (unchecked);
    /// the bad row is gathered and this row goes red.
    #[test]
    fn a_hosted_gather_refuses_a_row_whose_stored_scale_is_non_finite() {
        let embed = WeightId::model(WeightRole::Embed);
        let good = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3, K], 3);
        let mut bytes = good.bytes(SourceRole::Blocks).to_vec();
        let row_bytes = good.weight().source_shape(SourceRole::Blocks)[1];
        bytes[row_bytes..row_bytes + 2].copy_from_slice(&0x7e00u16.to_le_bytes()); // row 1's scale
        let deferred = PackedPayload::try_new_deferred(
            good.weight(),
            [(SourceRole::Blocks, StoredBytes::from(bytes))],
        )
        .unwrap();
        let weights = store(vec![("e0", WeightEntry::Packed(Arc::new(deferred)))]);
        let mapped = map(
            &weights,
            vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
        );
        let (mut engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 3, 2);
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        step_tokens(&mut engine, exe, entry, &[0, 2]);
        let ids = [0i32, 1];
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let shape = [1, ids.len()];
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &shape,
            poot_tensor::HostView::new(DType::I32, ids.len(), &bytes).unwrap(),
        );
        match engine.step(exe, entry, &inputs, &mut NoSync) {
            Err(ExecError::Load(error)) => {
                assert!(
                    matches!(*error, LoadError::WeightContent { .. }),
                    "{error:?}"
                );
            }
            other => panic!("expected WeightContent, got {:?}", other.map(|_| ())),
        }
    }

    /// A `[rows, K]` F32 table gathered by `tokens` ids the DEVICE computes (`token + 1`), then scaled: the
    /// planner hosts the table, cuts the program after the ids and syncs the host there.
    fn hosted_device_indexed(
        rows: usize,
        tokens: usize,
        read_ids: &[i32],
    ) -> (Engine<Recorder>, StagedProgram) {
        let engine = Engine::new(Recorder {
            read_bytes: Some(read_ids.iter().flat_map(|id| id.to_le_bytes()).collect()),
            ..Recorder::default()
        });
        let b = Builder::for_tests();
        let embed = WeightId::model(WeightRole::Embed);
        let table = b
            .weight(WeightRef::whole(embed), TensorType::f32(vec![rows, K]))
            .unwrap();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![tokens], DType::I32))
            .unwrap();
        let ids = b
            .binary_scalar(BinOp::Add, token, poot_graph_ir::Scalar::I32(1))
            .unwrap();
        let gathered = b.gather(table, 0, ids).unwrap();
        let scale = b
            .weight(
                WeightRef::whole(WeightId::model(WeightRole::Head)),
                TensorType::f32(vec![K]),
            )
            .unwrap();
        let scale = b.broadcast(scale, vec![tokens, K]).unwrap();
        let out = b.binary(BinOp::Mul, gathered, scale).unwrap();
        let program = compile(&engine, &b.finish(out).unwrap());
        assert_eq!(program.stages().count(), 2, "cut at the sync");
        assert!(matches!(
            program.sync_points()[0].action,
            poot_graph_plan::staged::SyncAction::GatherRows(_)
        ));
        (engine, program)
    }

    fn device_indexed_store() -> (Arc<WeightStore>, Arc<WeightMap>) {
        let weights = store(vec![
            ("w.embed", f32_entry(vec![6, K], 1)),
            ("scale", f32_entry(vec![K], 2)),
        ]);
        let mapped = map(
            &weights,
            vec![
                (
                    WeightId::model(WeightRole::Embed),
                    WeightView::Stored(WeightKey::from("w.embed")),
                ),
                (
                    WeightId::model(WeightRole::Head),
                    WeightView::Stored(WeightKey::from("scale")),
                ),
            ],
        );
        (weights, mapped)
    }

    /// SC-005 (sync half): a gather whose ids the device computes is filled at the host sync: the engine reads
    /// the exported ids back, copies THOSE rows' stored bytes into the slot before the next stage runs, calls no
    /// host handler, and counts the sync, the rows and the bytes.
    ///
    /// Mutation: in `write_hosted_rows`, gather `ids` shifted by one row; the written bytes are the wrong rows
    /// and the `contains` below goes red.
    #[test]
    fn a_device_indexed_gather_copies_the_rows_the_exported_ids_name_at_the_sync() {
        let ids = [4, 0, 5];
        let (mut engine, program) = hosted_device_indexed(6, ids.len(), &ids);
        let (weights, mapped) = device_indexed_store();
        let WeightEntry::Dense(table) = weights.get("w.embed").unwrap() else {
            unreachable!("the fixture table is dense")
        };
        let want: Vec<u8> = ids
            .iter()
            .flat_map(|&id| {
                table.bytes().as_slice()[id as usize * K * 4..(id as usize + 1) * K * 4].to_vec()
            })
            .collect();
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let tokens = [3i32, 4, 5];
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[3],
            poot_tensor::HostView::new(DType::I32, 3, &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
        assert!(
            written(&engine).contains(&want.as_slice()),
            "no write holds the stored rows of the exported ids"
        );
        let stats = engine.stats();
        assert_eq!(stats.syncs, 1);
        assert_eq!(stats.hosted_rows, ids.len() as u64);
        assert_eq!(stats.hosted_bytes, want.len() as u64);
        assert_eq!(stats.hosted_table_bytes, (6 * K * 4) as u64);
        assert!(
            stats.hosted_sync_ns > 0 && stats.sync_wait_ns > 0,
            "the sync's wait and the rows' copy are timed"
        );
    }

    /// SC-007 (sync half): an exported id past the table is the typed row-range refusal, before any row is
    /// written.
    #[test]
    fn an_exported_id_outside_the_hosted_table_is_refused_at_the_sync() {
        let ids = [4, 6, 5];
        let (mut engine, program) = hosted_device_indexed(6, ids.len(), &ids);
        let (weights, mapped) = device_indexed_store();
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let bytes: Vec<u8> = [3i32, 4, 5].iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[3],
            poot_tensor::HostView::new(DType::I32, 3, &bytes).unwrap(),
        );
        let writes_before = engine.device.writes.len();
        match engine.step(exe, entry, &inputs, &mut NoSync) {
            Err(ExecError::Bind(error)) => match *error {
                BindError::HostedRowOutOfRange { name, id, rows } => {
                    assert_eq!((name.as_str(), id, rows), ("w.embed", 6, 6));
                }
                other => panic!("expected HostedRowOutOfRange, got {other}"),
            },
            other => panic!("expected HostedRowOutOfRange, got {:?}", other.map(drop)),
        }
        let rows_written = engine.device.writes[writes_before..]
            .iter()
            .filter(|(_, bytes)| bytes.len() == 3 * K * 4)
            .count();
        assert_eq!(rows_written, 0, "no row was written for the refused ids");
    }

    /// SC-008 (executor half): a chain over a host-fed entry is refused before any device work, whichever way
    /// the entry is host-fed (a hosted gather at bind time or at a sync).
    #[test]
    fn a_chain_over_a_hosted_gather_is_refused_before_any_work() {
        let (mut engine, program) = hosted_embed(6, 2);
        let weights = store(vec![("w.embed", f32_entry(vec![6, K], 1))]);
        let mapped = map(
            &weights,
            vec![(
                WeightId::model(WeightRole::Embed),
                WeightView::Stored("w.embed".into()),
            )],
        );
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let inputs = StepInputs::new();
        let steps = [ChainStep {
            entry,
            inputs: &inputs,
        }];
        let feed = ChainFeed {
            picked: BoundaryId(ValueId::new(0)),
            slot: SlotKey::new(Slot::Token, None),
        };
        let replays_before = engine.stats().replays;
        match engine.step_chain(exe, &steps, &feed, &mut NoSync) {
            Err(ExecError::Chain(error)) => {
                assert!(
                    matches!(*error, ChainError::NeedsHost(e) if e == entry),
                    "{error}"
                );
            }
            other => panic!("expected NeedsHost, got {:?}", other.map(drop)),
        }
        assert_eq!(engine.stats().replays, replays_before);
    }

    /// POOT-1017: a head over the target's buffer cap, read as the tracers read every dense weight
    /// (`x @ Transpose(w)`), is split by `compile`'s legalize into `<head>.chunkN` consts; the binder
    /// binds chunk `N` as the next rows of the head's own bytes. The parent is never uploaded whole:
    /// every weight buffer and every weight upload fits the cap, and the uploads, in chunk order, are
    /// the head's row blocks.
    ///
    /// Mutations (each red): shift a chunk's row range by one row in `chunks` (wrong offset); sort
    /// `chunks`' members descending (order reversed); in `locate_chunk` keep the parent's whole parts
    /// instead of cutting them to the chunk's rows (the 1280-byte parent uploads under a 512-byte cap).
    #[test]
    fn a_head_over_the_cap_binds_as_row_chunks_of_its_own_bytes() {
        const ROWS: usize = 10;
        const CAP: u64 = 512; // four 128-byte rows per chunk: row blocks 0..4, 4..8, 8..10.
        let head = WeightId::model(WeightRole::Head);
        let weights = store(vec![("head", f32_entry(vec![ROWS, K], 7))]);
        let mapped = map(
            &weights,
            vec![(head, WeightView::Stored(WeightKey::from("head")))],
        );
        let mut engine = Engine::new(Recorder {
            cap: Some(CAP),
            ..Recorder::default()
        });
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, K]))
            .unwrap();
        let w = b
            .weight(WeightRef::whole(head), TensorType::f32(vec![ROWS, K]))
            .unwrap();
        let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        let program = compile(&engine, &b.finish(out).unwrap());
        let exe = engine.load_weights(Arc::clone(&weights), mapped).unwrap();
        engine.add_entry(exe, &program).unwrap();

        let WeightEntry::Dense(parent) = weights.get("head").unwrap() else {
            unreachable!("the fixture head is dense")
        };
        let parent = parent.bytes().as_slice();
        let row_block = |rows: Range<usize>| parent[rows.start * K * 4..rows.end * K * 4].to_vec();
        let device = engine.device();
        let uploads: Vec<&Vec<u8>> = device
            .writes
            .iter()
            .filter(|(buffer, _)| device.allocations[*buffer].0 == BufferRole::Weight)
            .map(|(_, bytes)| bytes)
            .collect();
        for (role, storage, elems) in &device.allocations {
            if *role == BufferRole::Weight {
                let bytes = (elems * storage.element().byte_width()) as u64;
                assert!(
                    bytes <= CAP,
                    "a {bytes}-byte weight buffer exceeds the {CAP}-byte cap"
                );
            }
        }
        for upload in &uploads {
            assert!(
                upload.len() as u64 <= CAP,
                "a {}-byte weight upload exceeds the {CAP}-byte cap: the parent went up whole",
                upload.len()
            );
        }
        assert_eq!(
            uploads,
            [row_block(0..4), row_block(4..8), row_block(8..10)]
                .iter()
                .collect::<Vec<_>>(),
            "the weight uploads are the head's row blocks, in chunk order"
        );
    }

    /// Chunks that do not tile from index 0 are a graph no binder can place: refused by name, never
    /// bound to guessed rows.
    #[test]
    fn a_chunk_set_with_a_missing_index_is_refused() {
        let shape = [4usize, K];
        let head = WeightRef::whole(WeightId::model(WeightRole::Head));
        let refused = binder::chunks([
            (ValueId::new(0), head.with_chunk(0), shape.as_slice()),
            (ValueId::new(1), head.with_chunk(2), shape.as_slice()),
        ])
        .expect_err("chunk 1 is missing");
        assert!(
            matches!(&refused, LoadError::Unbound { name, .. } if name.contains("chunk 1 of w.head is missing")),
            "got {refused}"
        );
    }

    /// `entries` (dense) as views of one mapped file at `path`, back to back, under the same keys.
    fn mapped_store(path: &std::path::Path, entries: &[(String, WeightEntry)]) -> Arc<WeightStore> {
        let mut file = Vec::new();
        let mut spans = Vec::new();
        for (key, entry) in entries {
            let WeightEntry::Dense(dense) = entry else {
                unreachable!("the fixtures are dense")
            };
            let at = file.len();
            file.extend_from_slice(dense.bytes().as_slice());
            spans.push((key, dense.dtype(), dense.shape().to_vec(), at..file.len()));
        }
        std::fs::write(path, &file).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(path).unwrap()).unwrap();
        store(
            spans
                .into_iter()
                .map(|(key, dtype, shape, span)| {
                    let view = mapped.slice(span).unwrap();
                    (
                        key.as_str(),
                        WeightEntry::Dense(DenseWeight::try_new(dtype, shape, view).unwrap()),
                    )
                })
                .collect(),
        )
    }

    /// Modifies the file in place with the same length, so only its timestamps show it; `mtime` is set
    /// explicitly (nanosecond identity), so a coarse-timestamp filesystem cannot hide the write.
    fn modify_in_place(path: &std::path::Path) {
        let len = std::fs::metadata(path).unwrap().len() as usize;
        std::fs::write(path, vec![0x5au8; len]).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000))
            .unwrap();
    }

    /// A hosted gather's rows are read at every step, long after the load's identity check: a checkpoint file
    /// truncated after `add_entry` is refused by the step as the typed `LoadError::SourceChanged`, without a
    /// page of the truncated file being read, and no embed row is written to the device.
    ///
    /// Mutation: make `WeightBinder::check_table_sources`, the check that opens `gather_rows`, return `Ok`; the
    /// row read meets the truncated file and the step fails with `LoadError::WeightRead` instead (observed on
    /// 2026-10-28: `Io(UnexpectedEof)`). (The check that closes `gather_rows` guards a file modified while the
    /// rows are read, which no device hook can interleave with; it is not exercised here.)
    #[test]
    fn a_hosted_embed_refuses_a_file_truncated_after_the_load() {
        let path = poot_test_util::unique_temp_path("embed_modified.bin");
        let weights = mapped_store(&path, &[("w.embed".to_string(), f32_entry(vec![6, K], 1))]);
        let (mut engine, program) = hosted_embed(6, 2);
        let embed = map(
            &weights,
            vec![(
                WeightId::model(WeightRole::Embed),
                WeightView::Stored("w.embed".into()),
            )],
        );
        let exe = engine.load_weights(weights, embed).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let writes_before = engine.device.writes.len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        let bytes: Vec<u8> = [1i32, 2].iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[1, 2],
            poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
        );
        let Err(error) = engine.step(exe, entry, &inputs, &mut NoSync) else {
            panic!("a step over a modified file");
        };
        assert!(
            matches!(&error, ExecError::Load(load) if matches!(**load, LoadError::SourceChanged(_))),
            "{error:?}"
        );
        assert_eq!(
            engine.device.writes.len(),
            writes_before,
            "no embed row was written"
        );
    }

    /// SC-007: an id past the hosted table's rows is a typed refusal naming the table, raised before any row
    /// is written, never a read past the table.
    ///
    /// Mutation: delete the `filter(|&row| row < total)` of `WeightBinder::gather_rows`; the slice of the
    /// store panics out of range (or reads another entry's bytes) and this row goes red.
    #[test]
    fn an_id_outside_the_hosted_table_is_refused_before_any_write() {
        let weights = store(vec![("w.embed", f32_entry(vec![6, K], 1))]);
        let (mut engine, program) = hosted_embed(6, 2);
        let embed = map(
            &weights,
            vec![(
                WeightId::model(WeightRole::Embed),
                WeightView::Stored("w.embed".into()),
            )],
        );
        let exe = engine.load_weights(weights, embed).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let bytes: Vec<u8> = [1i32, 6].iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[1, 2],
            poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
        );
        let writes_before = engine.device.writes.len();
        match engine.step(exe, entry, &inputs, &mut NoSync) {
            Err(ExecError::Bind(error)) => match *error {
                BindError::HostedRowOutOfRange { name, id, rows } => {
                    assert_eq!((name.as_str(), id, rows), ("w.embed", 6, 6));
                }
                other => panic!("expected HostedRowOutOfRange, got {other}"),
            },
            Err(other) => panic!("expected HostedRowOutOfRange, got {other}"),
            Ok(_) => panic!("an id past the table bound"),
        }
        assert_eq!(
            engine.device.writes.len(),
            writes_before,
            "the in-range id's row was not written either"
        );
    }

    /// POOT-1289: `reset_state(Row(r))` for a row past the carried state's leading axis is a typed
    /// `StateRow` refusal naming the state and its row count, and zeroes nothing (the pool is written only
    /// after every buffer passed).
    ///
    /// Mutation: relax the guard in `Engine::reset_state` from `row >= leading` to `row > leading`; row 4
    /// of a 4-row pool passes the check and this row goes red (`expected StateRow, got Ok(())`).
    #[test]
    fn a_state_row_past_the_pool_is_a_state_row_refusal_that_zeroes_nothing() {
        use poot_graph_ir::StateRole;
        const POOL: usize = 4;
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let pool = b
            .state_input("pool", TensorType::f32(vec![POOL, K]), StateRole::Recurrent)
            .unwrap();
        let src = b
            .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
            .unwrap();
        let slots = b.write_map("write", 2, POOL).unwrap();
        let out = b.scatter_update(pool, src, slots).unwrap();
        let graph = b
            .finish(poot_graph_ir::Outputs::new(out).with_state(&[(pool, out)]))
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();

        let writes_before = engine.device().writes.len();
        match engine.reset_state(exe, StateScope::Row(POOL)) {
            Err(ExecError::Bind(error)) => match *error {
                BindError::StateRow { name, row, rows } => {
                    assert_eq!((name.as_str(), row, rows), ("pool", POOL, POOL));
                }
                other => panic!("expected StateRow, got {other}"),
            },
            other => panic!("expected StateRow, got {other:?}"),
        }
        assert_eq!(
            engine.device().writes.len(),
            writes_before,
            "a refused row reset writes nothing"
        );
        engine
            .reset_state(exe, StateScope::Row(POOL - 1))
            .expect("the last row of the pool resets");
        assert!(engine.device().writes.len() > writes_before);
    }

    /// POOT-1452: `reset_state(Row(r))` zeroes the recurrent pool's row and leaves a private KV cache
    /// alone. The cache's readers hide an entry past the committed length by position, so clearing it
    /// for a new sequence costs the capacity (the whole `[kv_heads, capacity, head_dim]` row, every
    /// layer) where the prompt needs only its own positions.
    ///
    /// Mutation: in `Engine::reset_state` select the rows with `state.role != StateRole::Positional { axis: 0 }`
    /// again; the cache row is written too and this row goes red (`left: 2, right: 1`).
    #[test]
    fn a_row_reset_zeroes_the_recurrent_row_and_leaves_the_kv_cache_alone() {
        use poot_graph_ir::StateRole;
        const POOL: usize = 3;
        const CAPACITY: usize = 64;
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let pool = b
            .state_input("pool", TensorType::f32(vec![POOL, K]), StateRole::Recurrent)
            .unwrap();
        let cache = b
            .state_input(
                "cache",
                TensorType::f32(vec![POOL, 2, CAPACITY, 4]),
                StateRole::Positional { axis: 2 },
            )
            .unwrap();
        let src = b
            .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
            .unwrap();
        let slots = b.write_map("write", 2, POOL).unwrap();
        let pool_out = b.scatter_update(pool, src, slots).unwrap();
        let new = b
            .slot_named(
                Slot::Activation,
                "new",
                TensorType::f32(vec![POOL, 2, 1, 4]),
            )
            .unwrap();
        let at = b
            .slot_named(Slot::Activation, "at", TensorType::new(vec![], DType::I32))
            .unwrap();
        let cache_out = b.dynamic_update_slice_dyn(cache, new, at, 2).unwrap();
        let graph = b
            .finish(
                poot_graph_ir::Outputs::new(pool_out)
                    .with_state(&[(pool, pool_out), (cache, cache_out)]),
            )
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();

        let writes_before = engine.device().writes.len();
        engine.reset_state(exe, StateScope::Row(1)).unwrap();
        let writes = &engine.device().writes[writes_before..];
        assert_eq!(writes.len(), 1, "only the recurrent pool's row is written");
        assert_eq!(writes[0].1.len(), K * 4, "one pool row of f32");
    }

    /// POOT-1289, POOT-1292: `load_weights` takes the store and the map separately, so a map built over one
    /// store can meet another whose packed entry under the same key is a different width. That pairing is
    /// refused at `load_weights` with both handles, so no embed row is decoded into a buffer of the map's
    /// width from a payload of another. The control binds the matching store.
    ///
    /// Mutation: in `WeightMap::check_store`, skip the comparison against the recorded handle; the
    /// mismatched pairing loads and the later bind panics on the decode (`a mapped row of a checked payload
    /// decodes`).
    #[test]
    fn a_packed_embed_of_another_width_than_the_map_is_refused_at_load_weights() {
        let embed = WeightId::model(WeightRole::Embed);
        let packed = |k: usize| {
            WeightEntry::Packed(Arc::new(poot_quant::test_support::packed::random_payload(
                WeightFormat::Q8_0,
                [6, k],
                5,
            )))
        };
        let mapped_over = store(vec![("e", packed(K))]);
        let map = map(
            &mapped_over,
            vec![(embed, WeightView::Stored(WeightKey::from("e")))],
        );
        let step_over = |weights: Arc<WeightStore>| {
            let (mut engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 6, 1);
            let exe = engine.load_weights(weights, Arc::clone(&map))?;
            let entry = engine.add_entry(exe, &program)?;
            let bytes = 3i32.to_le_bytes();
            let mut inputs = StepInputs::new();
            inputs.push(
                SlotKey::new(Slot::Token, None),
                &[1, 1],
                poot_tensor::HostView::new(DType::I32, 1, &bytes).unwrap(),
            );
            engine.step(exe, entry, &inputs, &mut NoSync).map(drop)
        };
        step_over(mapped_over.clone()).expect("control: the store the map was built over binds");
        match step_over(store(vec![("e", packed(2 * K))])) {
            Err(ExecError::Load(error)) => match *error {
                LoadError::WeightMap(WeightMapError::StoreMismatch { id, mapped, stored }) => {
                    assert_eq!(id, embed);
                    assert_eq!(mapped.shape, vec![6, K]);
                    assert_eq!(stored.shape, vec![6, 2 * K]);
                }
                other => panic!("expected StoreMismatch, got {other}"),
            },
            other => panic!("expected StoreMismatch, got {other:?}"),
        }
    }

    /// A step-input buffer larger than the device's single-buffer limit is refused with a typed
    /// [`LoadError::BufferExceedsDeviceLimit`] naming the backend and its limit, before the device is asked
    /// to allocate it; the same input exactly at the limit loads (POOT-1317). The planner's constant check
    /// sees only constants and state, so this is the engine's own cap on the real allocation (activations,
    /// arena slots, a packed source's word count).
    ///
    /// Mutation: drop the `max_buffer_bytes` comparison in `allocate_arena_slot`; the oversize input is
    /// handed to the device and the first assertion goes red.
    #[test]
    fn an_allocation_over_the_device_buffer_limit_is_a_typed_refusal() {
        let load = |rows: usize, cap: u64| {
            let mut engine = Engine::new(Recorder {
                cap: Some(cap),
                ..Recorder::default()
            });
            let b = Builder::for_tests();
            let src = b
                .slot_named(Slot::Activation, "src", TensorType::f32(vec![rows, K]))
                .unwrap();
            let out = b.binary(BinOp::Add, src, src).unwrap();
            let program = compile(&engine, &b.finish(out).unwrap());
            let weights = store(vec![]);
            let exe = engine
                .load_weights(Arc::clone(&weights), map(&weights, vec![]))
                .unwrap();
            engine.add_entry(exe, &program).map(|_| ())
        };
        let bytes = (4 * K * 4) as u64;
        let ExecError::Load(refusal) = load(4, bytes - 4).unwrap_err() else {
            panic!("expected a load refusal");
        };
        assert!(
            matches!(
                *refusal,
                LoadError::BufferExceedsDeviceLimit { backend: "fake", bytes: got, limit, .. }
                    if got == bytes && limit == bytes - 4
            ),
            "got {refusal}"
        );
        load(4, bytes).expect("an input exactly at the limit loads");
    }

    /// POOT-1148: a forward write map is the one input whose words the scatter kernel stores through, so it
    /// binds only as a checked `ForwardSlotMap`. A raw I32 view of the slot is refused by name; a typed map
    /// checked against a larger pool than the graph declares meets the slot's declared range at the bind; a
    /// typed map to a slot that is not a write map is refused; a map of distinct in-pool slots steps.
    ///
    /// Mutation: drop the `UncheckedWriteMap` arm in `bind`: the raw view binds and the first row goes red.
    #[test]
    fn a_write_map_binds_only_as_a_checked_forward_slot_map() {
        use poot_graph_ir::{ForwardSlotMap, StateRole};
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let pool = b
            .state_input("pool", TensorType::f32(vec![4, K]), StateRole::Recurrent)
            .unwrap();
        let src = b
            .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
            .unwrap();
        let slots = b.write_map("write", 2, 4).unwrap();
        let out = b.scatter_update(pool, src, slots).unwrap();
        let graph = b
            .finish(poot_graph_ir::Outputs::new(out).with_state(&[(pool, out)]))
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();

        let rows = [0u8; 2 * K * 4];
        let src_key = SlotKey::new(Slot::Activation, Some("src"));
        let write_key = SlotKey::new(Slot::WriteMap, Some("write"));
        let words: Vec<u8> = [3i32, -1].iter().flat_map(|w| w.to_le_bytes()).collect();
        let src_shape = [2, K];
        let src_view = poot_tensor::HostView::new(DType::F32, 2 * K, &rows).unwrap();
        let mut refusal =
            |inputs: &StepInputs<'_>| match engine.step(exe, entry, inputs, &mut NoSync) {
                Err(ExecError::Bind(error)) => Some(*error),
                Err(other) => panic!("expected a bind refusal, got {other}"),
                Ok(_) => None,
            };

        let mut raw = StepInputs::new();
        raw.push(src_key.clone(), &src_shape, src_view);
        raw.push(
            write_key.clone(),
            &[2],
            poot_tensor::HostView::new(DType::I32, 2, &words).unwrap(),
        );
        assert!(
            matches!(refusal(&raw), Some(BindError::UncheckedWriteMap { key }) if key == write_key),
            "a raw view of a write map must be refused"
        );

        let wide = ForwardSlotMap::new(vec![5, -1], 8).unwrap();
        let mut over_declared = StepInputs::new();
        over_declared.push(src_key.clone(), &src_shape, src_view);
        over_declared.push_write_map(write_key.clone(), &wide);
        assert!(
            matches!(
                refusal(&over_declared),
                Some(BindError::Range {
                    index: 0,
                    value: 5,
                    ..
                })
            ),
            "a map checked against a larger pool meets the slot's declared range"
        );

        let ok = ForwardSlotMap::new(vec![3, -1], 4).unwrap();
        let mut misplaced = StepInputs::new();
        misplaced.push(src_key.clone(), &src_shape, src_view);
        misplaced.push_write_map(write_key.clone(), &ok);
        misplaced.push_write_map(SlotKey::new(Slot::Activation, Some("src")), &ok);
        assert!(
            matches!(refusal(&misplaced), Some(BindError::Duplicate { .. })),
            "a second bind of the src slot is a duplicate"
        );
        let mut wrong_kind = StepInputs::new();
        wrong_kind.push_write_map(write_key.clone(), &ok);
        wrong_kind.push_write_map(src_key.clone(), &ok);
        assert!(
            matches!(refusal(&wrong_kind), Some(BindError::NotAWriteMap { key }) if key == src_key),
            "a checked map binds only a write-map slot"
        );

        let mut good = StepInputs::new();
        good.push(src_key, &src_shape, src_view);
        good.push_write_map(write_key, &ok);
        assert!(refusal(&good).is_none(), "distinct in-pool slots step");
    }

    /// POOT-1268: the host seeds one row of a carried state it then leaves to the device. The row lands at
    /// its own byte offset of the state's buffer; a name the executable does not hold, a row past the
    /// leading axis and a row of another dtype or length are typed refusals that write nothing; every step
    /// is one host wait and a step output read is counted by its bytes.
    ///
    /// Mutation: write the row at offset 0 in `write_state_range`; the offset assertion goes red.
    #[test]
    fn the_host_seeds_one_row_of_a_carried_state() {
        use poot_graph_ir::StateRole;
        const POOL: usize = 3;
        const WIDTH: usize = 4;
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let history = b
            .state_input(
                "sampler.history",
                TensorType::f32(vec![POOL, 2, WIDTH]),
                StateRole::Sampler,
            )
            .unwrap();
        let out = b
            .binary_scalar(
                poot_graph_ir::BinOp::Add,
                history,
                poot_graph_ir::Scalar::F32(1.0),
            )
            .unwrap();
        let graph = b
            .finish(poot_graph_ir::Outputs::new(out).with_state(&[(history, out)]))
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();

        let row: Vec<u8> = (0..2 * WIDTH)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let view = poot_tensor::HostView::new(DType::F32, 2 * WIDTH, &row).unwrap();
        let before = engine.device().writes.len();
        engine
            .write_state_range(exe, "sampler.history", 2, 0, view)
            .unwrap();
        let device = engine.device();
        assert_eq!(device.writes.len(), before + 1, "one write");
        assert_eq!(device.writes[before].1, row, "the row's own bytes");
        assert_eq!(
            device.write_offsets[before],
            2 * 2 * WIDTH * 4,
            "pool row 2 starts after two rows of two channels of {WIDTH} floats"
        );

        let refused = |engine: &mut Engine<Recorder>, name: &str, at: usize, from: usize, view| {
            let before = engine.device().writes.len();
            let error = engine
                .write_state_range(exe, name, at, from, view)
                .expect_err("a refused write");
            assert_eq!(
                engine.device().writes.len(),
                before,
                "a refusal writes nothing"
            );
            match error {
                ExecError::Bind(error) => *error,
                other => panic!("expected a bind refusal, got {other}"),
            }
        };
        assert!(matches!(
            refused(&mut engine, "sampler.nothing", 0, 0, view),
            BindError::UnknownState { .. }
        ));
        assert!(matches!(
            refused(&mut engine, "sampler.history", POOL, 0, view),
            BindError::StateRow { rows: POOL, .. }
        ));
        // A range that starts inside the row but runs past its end is refused; the same values from the start fit.
        let short = poot_tensor::HostView::new(DType::F32, WIDTH, &row[..WIDTH * 4]).unwrap();
        assert!(matches!(
            refused(&mut engine, "sampler.history", 0, WIDTH + 1, short),
            BindError::StateRowValues { from, .. } if from == WIDTH + 1
        ));
        let words = poot_tensor::HostView::new(DType::I32, 2 * WIDTH, &row).unwrap();
        assert!(matches!(
            refused(&mut engine, "sampler.history", 0, 0, words),
            BindError::StateRowValues { .. }
        ));

        let waits = engine.stats().waits;
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap();
        assert_eq!(engine.stats().waits, waits + 2, "a step waits once");
    }

    /// POOT-1240: the host updates a block table by the entries that changed, not by the row. The range lands
    /// at its own byte offset inside the row (`row * row_bytes + from * 4`) and costs only its own bytes; a
    /// range past the row's end and a word outside the range the state declares (a block the pool does not
    /// hold, which the attention kernel would read unchecked) are typed refusals that write nothing.
    ///
    /// Mutation: skip the declared-range check in `write_state_range`; the out-of-range write lands and the
    /// refusal assertion goes red. Or write at `row * row_bytes` alone: the offset assertion goes red.
    #[test]
    fn the_host_writes_a_range_of_a_block_table_row_inside_its_declared_range() {
        use poot_graph_ir::{IndexRange, StateRole};
        const SEQS: usize = 3;
        const BLOCKS: usize = 8;
        const POOL_BLOCKS: usize = 5;
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let table = b
            .block_table_state(
                "kv.table",
                TensorType::new(vec![SEQS, BLOCKS], DType::I32),
                IndexRange::below(POOL_BLOCKS).unwrap(),
            )
            .unwrap();
        let slot = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1]))
            .unwrap();
        let graph = b
            .finish(poot_graph_ir::Outputs::new(slot).with_state(&[(table, table)]))
            .unwrap();
        assert_eq!(graph.state_role(table.id()), Some(StateRole::BlockTable));
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        engine.add_entry(exe, &program).unwrap();

        let words =
            |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let good = words(&[4, 0, 2]);
        let view = poot_tensor::HostView::new(DType::I32, 3, &good).unwrap();
        let before = engine.device().writes.len();
        let bytes_before = engine.stats().host_write_bytes;
        engine
            .write_state_range(exe, "kv.table", 1, 2, view)
            .unwrap();
        let device = engine.device();
        assert_eq!(device.writes.len(), before + 1, "one write");
        assert_eq!(device.writes[before].1, good, "the entries' own bytes");
        assert_eq!(
            device.write_offsets[before],
            (BLOCKS + 2) * 4,
            "row 1, entry 2"
        );
        assert_eq!(
            engine.stats().host_write_bytes - bytes_before,
            12,
            "three entries cost three words, not the row"
        );

        let mut refused = |from: usize, values: &[i32]| {
            let bytes = words(values);
            let view = poot_tensor::HostView::new(DType::I32, values.len(), &bytes).unwrap();
            let before = engine.device().writes.len();
            let error = engine
                .write_state_range(exe, "kv.table", 0, from, view)
                .expect_err("a refused write");
            assert_eq!(
                engine.device().writes.len(),
                before,
                "a refusal writes nothing"
            );
            match error {
                ExecError::Bind(error) => *error,
                other => panic!("expected a bind refusal, got {other}"),
            }
        };
        assert!(matches!(
            refused(0, &[1, POOL_BLOCKS as i32, 2]),
            BindError::StateWordOutOfRange { at: 1, word, .. } if word == POOL_BLOCKS as i32
        ));
        assert!(matches!(
            refused(0, &[-1]),
            BindError::StateWordOutOfRange { word: -1, .. }
        ));
        assert!(matches!(
            refused(BLOCKS - 1, &[1, 2]),
            BindError::StateRowValues { from, .. } if from == BLOCKS - 1
        ));
    }

    /// A late-input fixture: `y = x + 1` (exported), `out = y * 2 + late`, over F32 `[2]` slots `x` and
    /// `late`. Returns the graph and the exported boundary.
    fn late_graph() -> (Graph, poot_graph_ir::BoundaryId) {
        use poot_graph_ir::{BinOp, Outputs, Scalar};
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![2]))
            .unwrap();
        let late = b
            .slot_named(Slot::Activation, "late", TensorType::f32(vec![2]))
            .unwrap();
        let y = b.binary_scalar(BinOp::Add, x, Scalar::F32(1.0)).unwrap();
        let out = b
            .binary(
                BinOp::Add,
                b.binary_scalar(BinOp::Mul, y, Scalar::F32(2.0)).unwrap(),
                late,
            )
            .unwrap();
        let boundary = poot_graph_ir::BoundaryId(y.id());
        let graph = b
            .finish(Outputs::new(out).with_export(boundary, y))
            .unwrap();
        (graph, boundary)
    }

    /// The late values of [`late_graph`], in the order the device events show them.
    struct LateMask {
        keys: [SlotKey; 1],
        values: usize,
        log: Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl crate::LateInputs for LateMask {
        fn keys(&self) -> &[SlotKey] {
            &self.keys
        }

        fn build(&mut self) -> Result<Vec<poot_tensor::HostTensor>, ExecError> {
            self.log.lock().unwrap().push("build");
            Ok(vec![
                poot_tensor::HostTensor::f32(vec![2], vec![0.5, 0.25]);
                self.values
            ])
        }
    }

    fn step_late_log(late_cut: bool, values: usize) -> (Result<(), ExecError>, Vec<&'static str>) {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(Recorder {
            log: Some(Arc::clone(&log)),
            ..Recorder::default()
        });
        let (graph, boundary) = late_graph();
        let mut options = CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD);
        if late_cut {
            options = options.with_late(boundary);
        }
        let program = compile_staged(
            &graph,
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::AllResident,
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &options,
        )
        .expect("the fixture compiles");
        assert_eq!(program.late_after().is_some(), late_cut);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let x: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Activation, Some("x")),
            &[2],
            poot_tensor::HostView::new(DType::F32, 2, &x).unwrap(),
        );
        let mut late = LateMask {
            keys: [SlotKey::new(Slot::Activation, Some("late"))],
            values,
            log: Arc::clone(&log),
        };
        log.lock().unwrap().clear();
        let result = engine
            .step_late(exe, entry, &inputs, &mut late, &mut NoSync)
            .map(|_| ());
        let events = log.lock().unwrap().clone();
        (result, events)
    }

    /// POOT-1268: a program cut after the stage that produces a value builds its late inputs once the
    /// first stage is on the device and writes them before the second is enqueued: the device sees the
    /// ordinary input written, the first stage replayed, the late input built and written, the second stage
    /// replayed, one wait. A program with no cut binds them before anything runs. The late values are the
    /// same either way; only the overlap differs.
    ///
    /// Mutation: bind the late inputs before the first stage in `replay_entry` whatever the program; the
    /// cut program's events lose the replay in front of the late write.
    #[test]
    fn late_inputs_are_built_between_the_stages_of_a_cut_program() {
        let (result, events) = step_late_log(true, 1);
        result.unwrap();
        assert_eq!(
            events,
            ["write", "replay", "build", "write", "replay", "synchronize"],
            "the late value is built and written between the two stages"
        );
        let (result, events) = step_late_log(false, 1);
        result.unwrap();
        assert_eq!(
            events,
            ["write", "build", "write", "replay", "synchronize"],
            "an uncut program binds its late value before the one stage runs"
        );
    }

    /// A late input that builds a different number of values than it names keys is a typed refusal, not a
    /// partial bind.
    #[test]
    fn late_inputs_that_build_the_wrong_number_of_values_are_refused() {
        let (result, _) = step_late_log(true, 0);
        match result {
            Err(ExecError::Bind(error)) => {
                assert!(
                    matches!(*error, BindError::LateValues { keys: 1, values: 0 }),
                    "{error}"
                );
            }
            other => panic!("expected LateValues, got {other:?}"),
        }
    }

    /// An engine, an executable, two entries, the feed between them and the device event log.
    type ChainFixture = (
        Engine<Recorder>,
        ExecutableId,
        [EntryId; 2],
        crate::ChainFeed,
        Arc<std::sync::Mutex<Vec<&'static str>>>,
    );

    /// A chain fixture: `next = tok + 1` over an I32 `[2, 1]` token slot, exported as the picked token and
    /// returned. Two entries of it, the second fed the first's pick. Returns the engine, the executable,
    /// the entries, the feed and the event log.
    fn chain_fixture() -> ChainFixture {
        use poot_graph_ir::{BinOp, Outputs, Scalar};
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(Recorder {
            log: Some(Arc::clone(&log)),
            ..Recorder::default()
        });
        let b = Builder::for_tests();
        let tok = b
            .slot_named(Slot::Token, "tok", TensorType::new(vec![2, 1], DType::I32))
            .unwrap();
        let next = b.binary_scalar(BinOp::Add, tok, Scalar::I32(1)).unwrap();
        let picked = poot_graph_ir::BoundaryId(next.id());
        let graph = b
            .finish(Outputs::new(next).with_export(picked, next))
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        let entries = [
            engine.add_entry(exe, &program).unwrap(),
            engine.add_entry(exe, &program).unwrap(),
        ];
        let feed = crate::ChainFeed {
            picked,
            slot: SlotKey::new(Slot::Token, Some("tok")),
        };
        (engine, exe, entries, feed, log)
    }

    /// POOT-1268: a chain enqueues step 0, the copy of its picked token into step 1's token slot, then
    /// step 1, behind one completion wait, with the first step's token the only input written; the chain
    /// is refused before any device work when it is empty, names an entry twice, or its entries export no
    /// picked token or need the host between their stages.
    ///
    /// Mutation: complete after each step in `step_chain`; the wait count is no longer one.
    #[test]
    fn a_chain_enqueues_every_step_and_waits_once() {
        let (mut engine, exe, entries, feed, log) = chain_fixture();
        let tokens: Vec<u8> = [4i32, 9].iter().flat_map(|t| t.to_le_bytes()).collect();
        let shape = [2usize, 1];
        let mut first = StepInputs::new();
        first.push(
            feed.slot.clone(),
            &shape,
            poot_tensor::HostView::new(DType::I32, 2, &tokens).unwrap(),
        );
        let second = StepInputs::new();
        let steps = [
            crate::ChainStep {
                entry: entries[0],
                inputs: &first,
            },
            crate::ChainStep {
                entry: entries[1],
                inputs: &second,
            },
        ];
        let waits = engine.stats().waits;
        log.lock().unwrap().clear();
        let outputs = engine.step_chain(exe, &steps, &feed, &mut NoSync).unwrap();
        assert_eq!(outputs.len(), 2);
        drop(outputs);
        assert_eq!(
            *log.lock().unwrap(),
            ["write", "replay", "replay", "replay", "synchronize"],
            "write the first token; step 0; the copy into step 1; step 1; one wait"
        );
        assert_eq!(engine.stats().waits - waits, 1);
        assert_eq!(engine.stats().replays, 2, "both entries counted a replay");

        let refused = |engine: &mut Engine<Recorder>, steps: &[crate::ChainStep<'_, '_>], feed| {
            let before = log.lock().unwrap().len();
            let error = match engine.step_chain(exe, steps, feed, &mut NoSync) {
                Err(ExecError::Chain(error)) => *error,
                Err(other) => panic!("expected a chain refusal, got {other}"),
                Ok(_) => panic!("the chain was admitted"),
            };
            assert_eq!(
                log.lock().unwrap().len(),
                before,
                "a refusal did no device work"
            );
            error
        };
        assert!(matches!(
            refused(&mut engine, &[], &feed),
            crate::ChainError::Empty
        ));
        let twice = [
            crate::ChainStep {
                entry: entries[0],
                inputs: &first,
            },
            crate::ChainStep {
                entry: entries[0],
                inputs: &second,
            },
        ];
        assert!(matches!(
            refused(&mut engine, &twice, &feed),
            crate::ChainError::RepeatedEntry(_)
        ));
        let unexported = crate::ChainFeed {
            picked: poot_graph_ir::BoundaryId(poot_graph_ir::ValueId::new(99)),
            ..feed.clone()
        };
        assert!(matches!(
            refused(&mut engine, &steps, &unexported),
            crate::ChainError::NoFeed { .. }
        ));
    }

    /// POOT-1149: the paged attention kernel reads its pools through the block table without a bound check, so a
    /// table word outside the pool is refused at the bind, naming the slot, the word and its index, before
    /// anything dispatches; the same step with every word in the pool runs.
    ///
    /// Mutation: declare the table unranged in `Builder::block_table_slot` (`slot_named` instead of
    /// `slot_named_ranged`): the out-of-pool step binds and the first assertion goes red with "expected a typed
    /// range refusal".
    #[test]
    fn a_paged_block_table_word_outside_the_pool_is_a_typed_bind_refusal() {
        use poot_graph_ir::{ForwardSlotMap, StateRole};
        const BLOCK: usize = 2;
        const SLOTS: usize = 4;
        const POOL_BLOCKS: usize = SLOTS / BLOCK;
        let mut engine = Engine::new(Recorder::default());
        let b = Builder::for_tests();
        let pool = |name: &str| {
            b.state_input(
                name,
                TensorType::f32(vec![SLOTS, 2, 4]),
                StateRole::Positional { axis: 0 },
            )
            .unwrap()
        };
        let (k_pool, v_pool) = (pool("k_pool"), pool("v_pool"));
        let activation = |name: &str, shape: Vec<usize>| {
            b.slot_named(Slot::Activation, name, TensorType::f32(shape))
                .unwrap()
        };
        let write = b.write_map("write", 1, SLOTS).unwrap();
        let read = b.block_table_slot("read", 1, 2, POOL_BLOCKS).unwrap();
        let k_written = b
            .scatter_update(k_pool, activation("new_k", vec![1, 2, 4]), write)
            .unwrap();
        let v_written = b
            .scatter_update(v_pool, activation("new_v", vec![1, 2, 4]), write)
            .unwrap();
        let block = std::num::NonZeroUsize::new(BLOCK).unwrap();
        let k = poot_graph_ir::ops::paged_view(&b, k_written, read, block).unwrap();
        let v = poot_graph_ir::ops::paged_view(&b, v_written, read, block).unwrap();
        let q = activation("q", vec![1, 2, 1, 4]);
        let mask = activation("mask", vec![1, 1, 1, 4]);
        let out = poot_graph_ir::ops::attention_masked(&b, q, k, v, 1, 0.5, mask).unwrap();
        let graph = b
            .finish(
                poot_graph_ir::Outputs::new(out)
                    .with_state(&[(k_pool, k_written), (v_pool, v_written)]),
            )
            .unwrap();
        let program = compile(&engine, &graph);
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]))
            .unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();

        let floats = |n: usize| vec![0u8; n * 4];
        let (new_rows, q_row, mask_row) = (floats(8), floats(8), floats(4));
        let words =
            |words: [i32; 2]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let write_map = ForwardSlotMap::new(vec![2], SLOTS).unwrap();
        let read_key = SlotKey::new(Slot::SlotMap, Some("read"));
        let mut step = |read_words: [i32; 2]| {
            let read_bytes = words(read_words);
            fn f32_view(bytes: &[u8]) -> poot_tensor::HostView<'_> {
                poot_tensor::HostView::new(DType::F32, bytes.len() / 4, bytes).unwrap()
            }
            let mut inputs = StepInputs::new();
            inputs.push(
                SlotKey::new(Slot::Activation, Some("new_k")),
                &[1, 2, 4],
                f32_view(&new_rows),
            );
            inputs.push(
                SlotKey::new(Slot::Activation, Some("new_v")),
                &[1, 2, 4],
                f32_view(&new_rows),
            );
            inputs.push(
                SlotKey::new(Slot::Activation, Some("q")),
                &[1, 2, 1, 4],
                f32_view(&q_row),
            );
            inputs.push(
                SlotKey::new(Slot::Activation, Some("mask")),
                &[1, 1, 1, 4],
                f32_view(&mask_row),
            );
            inputs.push_write_map(SlotKey::new(Slot::WriteMap, Some("write")), &write_map);
            inputs.push(
                read_key.clone(),
                &[1, 2],
                poot_tensor::HostView::new(DType::I32, 2, &read_bytes).unwrap(),
            );
            engine.step(exe, entry, &inputs, &mut NoSync).map(|_| ())
        };
        match step([0, POOL_BLOCKS as i32]) {
            Err(ExecError::Bind(error)) => assert!(
                matches!(
                    *error,
                    BindError::Range { ref key, index: 1, value, .. }
                        if *key == read_key && value == POOL_BLOCKS as i32
                ),
                "{error:?}"
            ),
            other => panic!("expected a typed range refusal, got {other:?}"),
        }
        match step([0, -1]) {
            Err(ExecError::Bind(error)) => assert!(
                matches!(
                    *error,
                    BindError::Range {
                        index: 1,
                        value: -1,
                        ..
                    }
                ),
                "{error:?}"
            ),
            other => panic!("expected a typed range refusal, got {other:?}"),
        }
        assert!(
            step([0, POOL_BLOCKS as i32 - 1]).is_ok(),
            "every word in the pool steps"
        );
    }

    const EXPERTS: usize = 6;
    const POOL: usize = 3;
    const WIDTH: usize = 4;
    const INTER: usize = 2;

    fn moe_roles(layer: usize) -> [WeightId; 3] {
        use poot_weights::{ExpertProj, MoeRole};
        [
            WeightId::layer(layer, WeightRole::Moe(MoeRole::Router)),
            WeightId::layer(layer, WeightRole::Moe(MoeRole::Stack(ExpertProj::GateUp))),
            WeightId::layer(layer, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down))),
        ]
    }

    /// `layers` routed decode layers over a one-token activation `x`.
    fn routed_decode(layers: usize) -> Graph {
        routed_decode_over(&(0..layers).map(|layer| vec![layer]).collect::<Vec<_>>())
    }

    /// One layer per entry of `layers`, each holding one routed block per weight layer it names: layer
    /// position `p` runs the tables of weight layers `layers[p]`, so the tables a position pages need
    /// not be the ones its number suggests, and one layer can hold two sites.
    fn routed_decode_over(layers: &[Vec<usize>]) -> Graph {
        let b = Builder::for_tests();
        let mut x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, 1, WIDTH]))
            .unwrap();
        for (position, weights) in layers.iter().enumerate() {
            let _scope = b.layer_scope(position);
            for &layer in weights {
                let [router, gate_up, down] = moe_roles(layer);
                let router = b
                    .constant(&router.const_name(), TensorType::f32(vec![WIDTH, EXPERTS]))
                    .unwrap();
                let gate_up = b
                    .constant(
                        &gate_up.const_name(),
                        TensorType::f32(vec![EXPERTS, WIDTH, 2 * INTER]),
                    )
                    .unwrap();
                let down = b
                    .constant(
                        &down.const_name(),
                        TensorType::f32(vec![EXPERTS, INTER, WIDTH]),
                    )
                    .unwrap();
                let y = poot_graph_ir::ops::moe(&b, x, router, gate_up, down, EXPERTS, 2, INTER)
                    .unwrap();
                x = b.binary(BinOp::Add, x, y).unwrap();
            }
        }
        b.finish(x).unwrap()
    }

    fn routed_weights(layers: usize) -> (Arc<WeightStore>, Arc<WeightMap>) {
        let (entries, views) = routed_parts(layers);
        let weights = store(
            entries
                .iter()
                .map(|(key, entry)| (key.as_str(), entry.clone()))
                .collect(),
        );
        let mapped = map(&weights, views);
        (weights, mapped)
    }

    /// The routed fixture's entries and the views that map them.
    type RoutedParts = (Vec<(String, WeightEntry)>, Vec<(WeightId, WeightView)>);

    fn routed_parts(layers: usize) -> RoutedParts {
        let mut entries = Vec::new();
        let mut views = Vec::new();
        for layer in 0..layers {
            let [router, gate_up, down] = moe_roles(layer);
            let shapes = [
                vec![WIDTH, EXPERTS],
                vec![EXPERTS, WIDTH, 2 * INTER],
                vec![EXPERTS, INTER, WIDTH],
            ];
            for (n, (id, shape)) in [router, gate_up, down].into_iter().zip(shapes).enumerate() {
                let key = id.const_name();
                entries.push((key.clone(), f32_entry(shape, (layer * 3 + n + 1) as u32)));
                views.push((id, WeightView::Stored(WeightKey::from(key.as_str()))));
            }
        }
        (entries, views)
    }

    fn compile_pooled(engine: &Engine<Recorder>, g: &Graph) -> StagedProgram {
        compile_staged(
            &g.clone(),
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::Pooled {
                    slots_per_layer: POOL,
                },
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
        )
        .expect("the routed fixture pools")
    }

    /// A host that logs each call into the device's own event log and answers every sync with `writes`.
    struct LoggingHost {
        log: Arc<std::sync::Mutex<Vec<&'static str>>>,
        calls: Vec<(poot_graph_plan::staged::SyncId, crate::SiteIdentity)>,
        writes: crate::SyncWrites,
    }

    impl HostSync for LoggingHost {
        fn sync(
            &mut self,
            point: &poot_graph_plan::staged::SyncPoint,
            reads: &crate::SyncReads,
        ) -> Result<crate::SyncWrites, ExecError> {
            self.log.lock().unwrap().push("host");
            self.calls.push((point.id, reads.site().clone()));
            Ok(self.writes.clone())
        }
    }

    fn pooled_engine(
        layers: usize,
    ) -> (
        Engine<Recorder>,
        ExecutableId,
        EntryId,
        Arc<std::sync::Mutex<Vec<&'static str>>>,
    ) {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(Recorder {
            log: Some(Arc::clone(&log)),
            ..Recorder::default()
        });
        let program = compile_pooled(&engine, &routed_decode(layers));
        let (weights, mapped) = routed_weights(layers);
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        (engine, exe, entry, log)
    }

    fn step_x(
        engine: &mut Engine<Recorder>,
        exe: ExecutableId,
        entry: EntryId,
        host: &mut dyn HostSync,
    ) -> Result<(), ExecError> {
        let bytes: Vec<u8> = (0..WIDTH)
            .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
            .collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Activation, Some("x")),
            &[1, 1, WIDTH],
            poot_tensor::HostView::new(DType::F32, WIDTH, &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, host).map(|_| ())
    }

    /// SC-004 (hook order and count): a step of a pooled program calls the host exactly once per sync
    /// point, each time after the stage before it was replayed and drained, and before the next stage
    /// replays. The pool tables and maps are resident, so the step binds no input for them and that is not an
    /// error.
    ///
    /// Mutation: in `Engine::run_sync` call `host.sync` before `self.device.synchronize()`; the log shows
    /// the host before the drain and this row goes red.
    #[test]
    fn a_pooled_step_calls_the_host_once_per_sync_point_after_its_stage_completes() {
        let (mut engine, exe, entry, log) = pooled_engine(2);
        let mut host = LoggingHost {
            log: Arc::clone(&log),
            calls: Vec::new(),
            writes: crate::SyncWrites::default(),
        };
        log.lock().unwrap().clear();
        step_x(&mut engine, exe, entry, &mut host).expect("the step runs with no resident input");
        assert_eq!(
            host.calls.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
            [0, 1],
            "one call per sync point, in order"
        );
        assert_ne!(
            host.calls[0].1, host.calls[1].1,
            "two layers' tables are two canonical sites"
        );
        let events = log.lock().unwrap().clone();
        assert_eq!(
            events,
            [
                "write",
                "replay",
                "synchronize",
                "host",
                "replay",
                "synchronize",
                "host",
                "replay",
                "synchronize"
            ],
            "each host call follows the drain of its stage and precedes the next replay"
        );
        let stats = engine.stats();
        assert_eq!(stats.syncs, 2);
        assert!(stats.sync_read_bytes > 0);
    }

    /// SC-004 (range): a refill whose rows run past the pool is `BindError::RowRange`, refused before any
    /// byte is written, and the executable then needs a reset.
    ///
    /// Mutation: delete the `end > pool_rows` check in `Engine::apply_sync_writes`; the write is applied
    /// (the recorder accepts it) and this row goes red.
    #[test]
    fn a_row_write_at_the_end_of_the_pool_is_a_row_range_refusal() {
        let (mut engine, exe, entry, log) = pooled_engine(1);
        let mut host = LoggingHost {
            log,
            calls: Vec::new(),
            writes: crate::SyncWrites {
                rows: vec![crate::RowFill {
                    table: 0,
                    first_row: POOL,
                    experts: vec![0],
                }],
                map: None,
            },
        };
        let written_before = engine.device().writes.len();
        match step_x(&mut engine, exe, entry, &mut host) {
            Err(ExecError::Bind(error)) => match *error {
                BindError::RowRange {
                    first_row,
                    end,
                    pool_rows,
                    ..
                } => assert_eq!((first_row, end, pool_rows), (POOL, POOL + 1, POOL)),
                other => panic!("expected RowRange, got {other}"),
            },
            other => panic!("expected RowRange, got {:?}", other.map(|_| ())),
        }
        assert_eq!(
            engine.device().writes.len(),
            written_before + 1,
            "only the step's own input write landed, nothing of the refused refill"
        );
        let mut quiet = LoggingHost {
            log: Arc::new(std::sync::Mutex::new(Vec::new())),
            calls: Vec::new(),
            writes: crate::SyncWrites::default(),
        };
        assert!(matches!(
            step_x(&mut engine, exe, entry, &mut quiet),
            Err(ExecError::NeedsReset(_))
        ));
    }

    /// A sync's writes land before the next stage replays: the log reads input, replay, drain, host,
    /// row write, map write, replay, drain.
    ///
    /// Mutation: in `Engine::replay_stages` apply the writes after the next stage's replay (defer the
    /// call in `run_sync`); the rows land after the stage that reads them and this row goes red.
    #[test]
    fn a_syncs_writes_land_before_the_next_stage_replays() {
        let (mut engine, exe, entry, log) = pooled_engine(1);
        let mut host = LoggingHost {
            log: Arc::clone(&log),
            calls: Vec::new(),
            writes: crate::SyncWrites {
                rows: vec![crate::RowFill {
                    table: 0,
                    first_row: 0,
                    experts: vec![3],
                }],
                map: Some(vec![-1; EXPERTS]),
            },
        };
        log.lock().unwrap().clear();
        step_x(&mut engine, exe, entry, &mut host).unwrap();
        let events = log.lock().unwrap().clone();
        assert_eq!(
            events,
            [
                "write",
                "replay",
                "synchronize",
                "host",
                "write",
                "write",
                "replay",
                "synchronize"
            ]
        );
    }

    /// A refill lands the stored bytes of the named expert in the named row, in the table's lane, and
    /// the map lands whole.
    ///
    /// Mutation: in `apply_sync_writes` read the source from `row * row_bytes` instead of
    /// `expert * row_bytes`; the written row is expert 1's bytes and this row goes red.
    #[test]
    fn a_refill_writes_the_experts_stored_bytes_into_its_row() {
        let (mut engine, exe, entry, log) = pooled_engine(1);
        let mut map = vec![-1i32; EXPERTS];
        map[4] = 1;
        let mut host = LoggingHost {
            log,
            calls: Vec::new(),
            writes: crate::SyncWrites {
                rows: vec![crate::RowFill {
                    table: 0,
                    first_row: 1,
                    experts: vec![4],
                }],
                map: Some(map.clone()),
            },
        };
        step_x(&mut engine, exe, entry, &mut host).unwrap();
        let [_, gate_up, _] = moe_roles(0);
        let (weights, _) = routed_weights(1);
        let WeightEntry::Dense(table) = weights.get(&gate_up.const_name()).unwrap() else {
            unreachable!("dense fixture")
        };
        let per_expert = WIDTH * 2 * INTER * 4;
        let want = &table.bytes().as_slice()[4 * per_expert..5 * per_expert];
        let map_bytes: Vec<u8> = map.iter().flat_map(|v| v.to_le_bytes()).collect();
        let writes = written(&engine);
        assert!(
            writes.contains(&want),
            "expert 4's stored bytes were written"
        );
        assert!(
            writes.contains(&map_bytes.as_slice()),
            "the map was written"
        );
        assert_eq!(engine.stats().pool_rows_written, 1);
        assert_eq!(engine.stats().pool_refill_bytes, per_expert as u64);
    }

    /// The routed fixture loaded over one mapped file, and its first step's host (one refill of expert 4 into
    /// row 1 and the map).
    fn mapped_pooled(
        path: &std::path::Path,
    ) -> (Engine<Recorder>, ExecutableId, EntryId, LoggingHost) {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(Recorder {
            log: Some(Arc::clone(&log)),
            ..Recorder::default()
        });
        let program = compile_pooled(&engine, &routed_decode(1));
        let (entries, views) = routed_parts(1);
        let weights = mapped_store(path, &entries);
        let mapped = map(&weights, views);
        let exe = engine.load_weights(weights, mapped).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let host = LoggingHost {
            log,
            calls: Vec::new(),
            writes: crate::SyncWrites {
                rows: vec![crate::RowFill {
                    table: 0,
                    first_row: 1,
                    experts: vec![4],
                }],
                map: Some(vec![-1i32; EXPERTS]),
            },
        };
        (engine, exe, entry, host)
    }

    fn is_source_changed(error: &ExecError) -> bool {
        matches!(error, ExecError::Load(load) if matches!(**load, LoadError::SourceChanged(_)))
    }

    /// A refill reads the mapping at every sync, long after the load's identity check: a checkpoint file
    /// modified after `add_entry` is refused at the sync as the typed `LoadError::SourceChanged`, and no row is
    /// read into the device (only the step's own input was written).
    ///
    /// Mutation: delete the `check_sources` before the fills in `Engine::apply_sync_writes`; the row is read
    /// from the modified file before the check after the fills refuses it, and the writes count assert goes red.
    #[test]
    fn a_refill_refuses_a_file_modified_before_its_rows_are_read() {
        let path = poot_test_util::unique_temp_path("refill_modified_before.bin");
        let (mut engine, exe, entry, mut host) = mapped_pooled(&path);
        let uploads = engine.device.writes.len();
        modify_in_place(&path);
        let error = step_x(&mut engine, exe, entry, &mut host).unwrap_err();
        assert!(is_source_changed(&error), "{error:?}");
        assert_eq!(
            engine.device.writes.len(),
            uploads + 1,
            "only the step's input was written"
        );
    }

    /// A file modified at the moment a refill row is being read is refused as the typed
    /// `LoadError::SourceChanged`, and the map that would publish the row is not written.
    ///
    /// Mutation: delete the `check_sources` after the fills in `Engine::apply_sync_writes`; the step returns
    /// `Ok` with the modified file's row and the map written, and this row goes red.
    #[test]
    fn a_refill_refuses_a_file_modified_while_its_rows_are_read() {
        let path = poot_test_util::unique_temp_path("refill_modified_during.bin");
        let (mut engine, exe, entry, mut host) = mapped_pooled(&path);
        let (log, modified) = (Arc::clone(&host.log), path.to_path_buf());
        engine.device.before_write = Some(Box::new(move || {
            if log.lock().unwrap().contains(&"host") {
                modify_in_place(&modified);
            }
        }));
        let error = step_x(&mut engine, exe, entry, &mut host).unwrap_err();
        assert!(is_source_changed(&error), "{error:?}");
        let map_bytes: Vec<u8> = [-1i32; EXPERTS]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert!(
            !written(&engine).contains(&map_bytes.as_slice()),
            "the map was not published"
        );
    }

    /// SC-007: a site's identity is its tables' stored bytes, not its number. Two entries that run the
    /// same tables in a different order report the same identities (permuted); two sites of one
    /// layer report different ones; a second executable over a same-named store of another generation
    /// reports none of them. Entries over one store share the pool buffers: the second entry
    /// allocates none.
    ///
    /// Mutation: in `Engine::pool_table` key the identity by `pool_rows` and lane only (drop `runs`); the
    /// two layers' identities coincide and this row goes red.
    #[test]
    fn a_site_is_identified_by_its_tables_bytes_across_entries_and_owners() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut engine = Engine::new(Recorder {
            log: Some(Arc::clone(&log)),
            ..Recorder::default()
        });
        let compile = |engine: &Engine<Recorder>, g: &Graph| compile_pooled(engine, g);
        let identities = |engine: &mut Engine<Recorder>, exe, entry| {
            let mut host = LoggingHost {
                log: Arc::clone(&log),
                calls: Vec::new(),
                writes: crate::SyncWrites::default(),
            };
            step_x(engine, exe, entry, &mut host).unwrap();
            host.calls
                .into_iter()
                .map(|(_, identity)| identity)
                .collect::<Vec<_>>()
        };
        let (weights, mapped) = routed_weights(2);
        let exe = engine.load_weights(weights, mapped).unwrap();
        let forward = compile(&engine, &routed_decode_over(&[vec![0], vec![1]]));
        let entry_a = engine.add_entry(exe, &forward).unwrap();
        let weight_allocations_after_a = weight_allocations(&engine);
        let swapped = compile(&engine, &routed_decode_over(&[vec![1], vec![0]]));
        let entry_b = engine.add_entry(exe, &swapped).unwrap();
        assert_eq!(
            weight_allocations(&engine),
            weight_allocations_after_a,
            "the second entry pages the same tables: it allocates no pool or map"
        );
        let a = identities(&mut engine, exe, entry_a);
        let b = identities(&mut engine, exe, entry_b);
        assert_ne!(a[0], a[1], "two layers' tables are two sites");
        assert_eq!(
            (b[0].clone(), b[1].clone()),
            (a[1].clone(), a[0].clone()),
            "the permuted entry reports the same sites in its own order"
        );

        // Two sites of one layer are two identities.
        let two = compile(&engine, &routed_decode_over(&[vec![0, 1]]));
        let entry_two = engine.add_entry(exe, &two).unwrap();
        let in_one_layer = identities(&mut engine, exe, entry_two);
        assert_eq!(in_one_layer.len(), 2);
        assert_ne!(in_one_layer[0], in_one_layer[1]);
        assert_eq!(in_one_layer, a, "the same tables, the same two sites");

        // A new owner of the same names: another store generation, nothing shared.
        let (other_weights, other_mapped) = routed_weights(2);
        let other = engine.load_weights(other_weights, other_mapped).unwrap();
        let entry_c = engine.add_entry(other, &forward).unwrap();
        let c = identities(&mut engine, other, entry_c);
        assert_eq!(c.len(), 2);
        for (new, old) in c.iter().zip(&a) {
            assert_ne!(
                new, old,
                "a same-named weight of another owner is another site"
            );
        }
    }

    /// A [`Recorder`] whose `n`th host write after arming fails: a refill that dies between rows.
    #[derive(Default)]
    struct FailingWrites {
        inner: Recorder,
        /// Writes still allowed before the failing one; `None` is disarmed.
        until_failure: Option<usize>,
    }

    #[derive(Debug)]
    struct WriteFault;

    impl std::fmt::Display for WriteFault {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("injected write fault")
        }
    }

    impl std::error::Error for WriteFault {}

    impl Device for FailingWrites {
        type Buffer = usize;
        type Kernel = ();
        type Recording = ();
        type Error = WriteFault;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, WriteFault> {
            CopyMechanism::Native
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            self.inner.target()
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            self.inner.memory()
        }
        fn allocate(
            &mut self,
            role: BufferRole,
            storage: BufferStorage,
            elems: usize,
        ) -> Result<usize, WriteFault> {
            Ok(self.inner.allocate(role, storage, elems).unwrap())
        }
        fn view(&self, buffer: &usize, storage: BufferStorage) -> Result<usize, Self::Error> {
            Ok(self.inner.view(buffer, storage).unwrap())
        }
        fn buffer_elems(&self, buffer: &usize) -> usize {
            self.inner.buffer_elems(buffer)
        }
        fn load_kernel(
            &mut self,
            _key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<(), WriteFault> {
            Ok(())
        }
        fn begin(&mut self) -> Result<(), WriteFault> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), WriteFault> {
            Ok(())
        }
        fn copy(&mut self, _src: &usize, _src_offset: u64, _dst: &usize) -> Result<(), WriteFault> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), WriteFault> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), WriteFault> {
            Ok(())
        }
        fn write_with(
            &mut self,
            dst: &usize,
            offset: usize,
            len: usize,
            fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), WriteFault> {
            match &mut self.until_failure {
                Some(0) => {
                    self.until_failure = None;
                    return Err(WriteFault);
                }
                Some(left) => *left -= 1,
                None => {}
            }
            self.inner.write_with(dst, offset, len, fill).unwrap();
            Ok(())
        }
        fn read(&mut self, _src: &usize, _out: &mut [u8]) -> Result<(), WriteFault> {
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), WriteFault> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), WriteFault> {
            Ok(())
        }
    }

    struct FixedHost(crate::SyncWrites);

    impl HostSync for FixedHost {
        fn sync(
            &mut self,
            _point: &poot_graph_plan::staged::SyncPoint,
            _reads: &crate::SyncReads,
        ) -> Result<crate::SyncWrites, ExecError> {
            Ok(self.0.clone())
        }
    }

    /// SC-006: a refill that fails after some of its row writes publishes no map, the executable
    /// refuses the next step, and after a complete reset the same refill writes exactly what a fresh
    /// engine writes for it.
    ///
    /// Mutation: in `apply_sync_writes` write the map before the rows; the failed refill has already
    /// published the new mapping and this row goes red.
    #[test]
    fn a_refill_that_fails_midway_publishes_no_map_and_needs_a_complete_reset() {
        let fill = crate::SyncWrites {
            rows: (0..POOL)
                .map(|row| crate::RowFill {
                    table: 0,
                    first_row: row,
                    experts: vec![row + 1],
                })
                .collect(),
            map: Some(vec![-1, 0, 1, 2, -1, -1]),
        };
        let map_bytes: Vec<u8> = fill
            .map
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let load = || {
            let mut engine = Engine::new(FailingWrites::default());
            let compiled = {
                // Compile on a recorder-shaped target: the wrapper reports the recorder's.
                compile_staged(
                    &routed_decode(1),
                    &TargetSet::single(DeviceId(0), engine.device().target()),
                    &Partition {
                        experts: ExpertPlacement::Pooled {
                            slots_per_layer: POOL,
                        },
                        devices: DevicePlacement::Single(DeviceId(0)),
                    },
                    &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
                )
                .expect("the routed fixture pools")
            };
            let (weights, mapped) = routed_weights(1);
            let exe = engine.load_weights(weights, mapped).unwrap();
            let entry = engine.add_entry(exe, &compiled).unwrap();
            (engine, exe, entry)
        };
        let step = |engine: &mut Engine<FailingWrites>, exe, entry, host: &mut dyn HostSync| {
            let bytes: Vec<u8> = (0..WIDTH)
                .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
                .collect();
            let mut inputs = StepInputs::new();
            inputs.push(
                SlotKey::new(Slot::Activation, Some("x")),
                &[1, 1, WIDTH],
                poot_tensor::HostView::new(DType::F32, WIDTH, &bytes).unwrap(),
            );
            engine.step(exe, entry, &inputs, host).map(|_| ())
        };
        let writes_of = |engine: &Engine<FailingWrites>| -> Vec<Vec<u8>> {
            engine
                .device()
                .inner
                .writes
                .iter()
                .map(|(_, bytes)| bytes.clone())
                .collect()
        };

        // The reference: a fresh engine, an unfailing refill.
        let (mut fresh, exe, entry) = load();
        let before = writes_of(&fresh).len();
        step(&mut fresh, exe, entry, &mut FixedHost(fill.clone())).unwrap();
        let reference: Vec<Vec<u8>> = writes_of(&fresh)[before..].to_vec();

        // The failing run: the step's input write, the first row, then the second row fails.
        let (mut engine, exe, entry) = load();
        engine.device.until_failure = Some(2);
        let before = writes_of(&engine).len();
        let failed = step(&mut engine, exe, entry, &mut FixedHost(fill.clone()));
        assert!(
            matches!(failed, Err(ExecError::Device(_))),
            "got {failed:?}"
        );
        let landed: Vec<Vec<u8>> = writes_of(&engine)[before..].to_vec();
        assert!(
            !landed.contains(&map_bytes),
            "the map of a refill that did not complete was published"
        );
        assert!(matches!(
            step(
                &mut engine,
                exe,
                entry,
                &mut FixedHost(crate::SyncWrites::default())
            ),
            Err(ExecError::NeedsReset(_))
        ));

        // A complete reset, then the same refill, lands what a fresh engine lands.
        engine.reset_state(exe, StateScope::All).unwrap();
        let before = writes_of(&engine).len();
        step(&mut engine, exe, entry, &mut FixedHost(fill)).unwrap();
        assert_eq!(writes_of(&engine)[before..].to_vec(), reference);
    }

    /// A device that keeps what each buffer was last written and logs the buffer indices it frees,
    /// so residency rows read an upload's bytes back through a production step output and observe
    /// when an upload is released.
    #[derive(Default)]
    struct Resident {
        /// When set, `replay` fails: the step's transaction marks its executable `NeedsReset`, so a
        /// later `unload` defers the executable into `pending_release`.
        fail_replay: Arc<std::sync::atomic::AtomicBool>,
        roles: Vec<BufferRole>,
        contents: Vec<Vec<u8>>,
        freed: Arc<std::sync::Mutex<Vec<usize>>>,
    }

    #[derive(Debug)]
    struct Fault;

    impl std::fmt::Display for Fault {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("injected replay fault")
        }
    }

    impl std::error::Error for Fault {}

    struct Held {
        index: usize,
        freed: Arc<std::sync::Mutex<Vec<usize>>>,
    }

    impl Drop for Held {
        fn drop(&mut self) {
            self.freed.lock().unwrap().push(self.index);
        }
    }

    impl Device for Resident {
        type Buffer = Held;
        type Kernel = ();
        type Recording = ();
        type Error = Fault;

        fn memory_topology(&self) -> poot_target::MemoryTopology {
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
        }

        fn copy_mechanism(&mut self) -> CopyMechanism<'_, Fault> {
            CopyMechanism::Native
        }

        fn backend_name(&self) -> &'static str {
            "fake"
        }

        fn target(&self) -> poot_graph_plan::Target {
            poot_graph_plan::Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
            }
        }
        fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
            Vec::new()
        }
        fn allocate(
            &mut self,
            role: BufferRole,
            storage: BufferStorage,
            elems: usize,
        ) -> Result<Held, Fault> {
            self.roles.push(role);
            self.contents
                .push(vec![0; elems * storage.element().byte_width()]);
            Ok(Held {
                index: self.contents.len() - 1,
                freed: Arc::clone(&self.freed),
            })
        }
        fn view(&self, buffer: &Held, _storage: BufferStorage) -> Result<Held, Fault> {
            Ok(Held {
                index: buffer.index,
                freed: Arc::clone(&self.freed),
            })
        }
        fn buffer_elems(&self, _buffer: &Held) -> usize {
            // This fake keeps no storage, so it states no bound: the length check passes every dispatch.
            usize::MAX
        }
        fn load_kernel(
            &mut self,
            _key: &str,
            _kernel: poot_codegen::CompiledKernel,
        ) -> Result<(), Fault> {
            Ok(())
        }
        fn begin(&mut self) -> Result<(), Fault> {
            Ok(())
        }
        fn dispatch(&mut self, _d: Dispatch<'_, Self>) -> Result<(), Fault> {
            Ok(())
        }
        fn copy(&mut self, _src: &Held, _src_offset: u64, _dst: &Held) -> Result<(), Fault> {
            Ok(())
        }
        fn finish(&mut self) -> Result<(), Fault> {
            Ok(())
        }
        fn replay(&mut self, _recording: &()) -> Result<(), Fault> {
            if self.fail_replay.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Fault);
            }
            Ok(())
        }
        fn write_with(
            &mut self,
            dst: &Held,
            offset: usize,
            len: usize,
            fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
        ) -> Result<(), Fault> {
            assert_eq!(offset, 0, "this fake holds whole-buffer writes only");
            let mut bytes = vec![0u8; len];
            fill(0..len, &mut bytes);
            self.contents[dst.index] = bytes;
            Ok(())
        }
        fn read(&mut self, src: &Held, out: &mut [u8]) -> Result<(), Fault> {
            out.copy_from_slice(&self.contents[src.index][..out.len()]);
            Ok(())
        }
        fn synchronize(&mut self) -> Result<(), Fault> {
            Ok(())
        }
        fn device_time(&self) -> DeviceTime {
            DeviceTime::Unknown
        }
        fn abort(&mut self) -> Result<(), Fault> {
            Ok(())
        }
    }

    /// A graph whose output is the F32 `[N, K]` const `name` itself, so a step's output reads that
    /// const's resident upload back.
    fn identity_of(name: &str) -> Graph {
        let b = Builder::for_tests();
        let w = b.constant(name, TensorType::f32(vec![N, K])).unwrap();
        b.finish(w).unwrap()
    }

    fn compile_resident(engine: &Engine<Resident>, g: &Graph) -> StagedProgram {
        compile_staged(
            &g.clone(),
            &TargetSet::single(DeviceId(0), engine.device().target()),
            &Partition {
                experts: ExpertPlacement::AllResident,
                devices: DevicePlacement::Single(DeviceId(0)),
            },
            &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
        )
        .expect("the fixture compiles")
    }

    fn bytes_of(entry: &WeightEntry) -> Vec<u8> {
        let WeightEntry::Dense(dense) = entry else {
            unreachable!()
        };
        dense.bytes().as_slice().to_vec()
    }

    /// The base store every adapter shares, and one adapter store: the base entry shared plus its own
    /// `lora` entry (the same name and shape in every adapter, different bytes per `seed`).
    fn base_store() -> Arc<WeightStore> {
        store(vec![("base", f32_entry(vec![N, K], 1))])
    }

    fn adapter_store(base: &WeightStore, seed: u32) -> (Arc<WeightStore>, Vec<u8>) {
        let lora = f32_entry(vec![N, K], seed);
        let bytes = bytes_of(&lora);
        let mut builder = WeightStore::builder();
        builder.extend_from(base).unwrap();
        builder.insert("lora", lora).unwrap();
        (Arc::new(builder.build()), bytes)
    }

    /// A step's output: the const the entry's graph reads back.
    fn output(engine: &mut Engine<Resident>, exe: ExecutableId, entry: EntryId) -> Vec<u8> {
        engine
            .step(exe, entry, &StepInputs::new(), &mut NoSync)
            .unwrap()
            .read()
            .unwrap()
    }

    /// One adapter executable over `store`: an entry reading `lora` and an entry reading `base`.
    fn adapter(
        engine: &mut Engine<Resident>,
        store: Arc<WeightStore>,
    ) -> (ExecutableId, EntryId, EntryId) {
        let mut names = ConstWeights::new(&store);
        let lora = compile_resident(engine, &names.graph(&identity_of("lora")));
        let base = compile_resident(engine, &names.graph(&identity_of("base")));
        let exe = engine
            .load_weights(Arc::clone(&store), Arc::new(names.map()))
            .unwrap();
        let lora = engine.add_entry(exe, &lora).unwrap();
        let base = engine.add_entry(exe, &base).unwrap();
        (exe, lora, base)
    }

    /// SC-007: adapter A binds, then adapter B with the same names and shapes and other bytes, then a
    /// retained A entry replays. Each matches its own bytes, B never reads A's upload, and binding B
    /// uploads only B's own weight (the shared base is not uploaded again).
    ///
    /// Mutation: in `StoreGeneration::next`, return one generation for every payload (omit the
    /// generation from residency identity); B's `lora` binds A's upload and this row goes red.
    #[test]
    fn a_second_adapter_with_the_same_names_never_reads_the_first_adapters_bytes() {
        let mut engine = Engine::new(Resident::default());
        let base = base_store();
        let base_bytes = bytes_of(base.get("base").unwrap());
        let (store_a, lora_a) = adapter_store(&base, 2);
        let (store_b, lora_b) = adapter_store(&base, 3);
        let (a, a_lora, a_base) = adapter(&mut engine, store_a);
        let after_a = weight_uploads(&engine).len();
        assert_eq!(after_a, 2, "A uploads the base and its lora");
        let (b, b_lora, b_base) = adapter(&mut engine, store_b);
        assert_eq!(
            weight_uploads(&engine).len() - after_a,
            1,
            "binding B uploads only B's lora, not the shared base"
        );

        assert_eq!(
            output(&mut engine, b, b_lora),
            lora_b,
            "B reads its own bytes"
        );
        assert_eq!(output(&mut engine, b, b_base), base_bytes);
        assert_eq!(
            output(&mut engine, a, a_lora),
            lora_a,
            "the retained A entry replays its own bytes after B bound"
        );
        assert_eq!(output(&mut engine, a, a_base), base_bytes);
    }

    /// The allocation indices of every weight upload, in order.
    fn weight_uploads(engine: &Engine<Resident>) -> Vec<usize> {
        let roles = &engine.device().roles;
        (0..roles.len())
            .filter(|&i| roles[i] == BufferRole::Weight)
            .collect()
    }

    /// The weight uploads released so far (activation and state buffers are not counted).
    fn freed(engine: &Engine<Resident>) -> Vec<usize> {
        let roles = &engine.device().roles;
        let mut freed = engine.device().freed.lock().unwrap().clone();
        freed.retain(|&i| roles[i] == BufferRole::Weight);
        freed.sort_unstable();
        freed
    }

    /// SC-008: two adapters live at once, each with two entries, over a shared base. The same-named
    /// `lora` payloads are two generations and stay distinct; the base counts once; two row views of
    /// one fused entry are two uploads of their own rows. Removing an entry releases no upload, and an
    /// upload is released only when its last executable unloads (base after both adapters).
    ///
    /// Mutation: in `Engine::weight_buffer`, leak one extra `Arc` of each new upload
    /// (`std::mem::forget(Arc::clone(&resident))`, a residency that outlives its executables); no
    /// upload is ever released and the release assertions go red.
    #[test]
    fn shared_base_uploads_count_once_and_each_generation_stays_distinct_and_live() {
        let mut engine = Engine::new(Resident::default());
        let base = base_store();
        let (store_a, lora_a) = adapter_store(&base, 2);
        let (store_b, lora_b) = adapter_store(&base, 3);
        let (a, a_lora, _) = adapter(&mut engine, store_a);
        let (b, b_lora, b_base) = adapter(&mut engine, store_b);
        let uploads = weight_uploads(&engine);
        assert_eq!(uploads.len(), 3, "one base shared, two distinct loras");

        // Interleaved steps across both retained executables.
        for _ in 0..2 {
            assert_eq!(output(&mut engine, a, a_lora), lora_a);
            assert_eq!(output(&mut engine, b, b_lora), lora_b);
        }

        // Removing an entry releases no upload: the executable still holds its weights, and a
        // pending recording of the entry may still read them.
        engine.remove_entry(b, b_base).unwrap();
        assert_eq!(freed(&engine), Vec::<usize>::new());

        // Uploads are in bind order: A's lora, the shared base, B's lora. A's unload releases A's
        // lora only: the base is still B's.
        engine.unload(a).unwrap();
        let a_lora_upload = uploads[0];
        assert_eq!(freed(&engine), vec![a_lora_upload]);
        assert_eq!(output(&mut engine, b, b_lora), lora_b);

        // B's unload releases the rest.
        engine.unload(b).unwrap();
        assert_eq!(freed(&engine), uploads);
    }

    /// SC-008 (views): two ids viewing different row runs of one fused payload are two uploads, each
    /// holding exactly its own rows, and a second executable over the same store shares both.
    ///
    /// Mutation: in `Engine::weight_buffer`, build `Residency::runs` with an empty byte range for
    /// every run; both views collapse to the first upload and this row goes red.
    #[test]
    fn distinct_row_views_of_one_payload_are_distinct_uploads_shared_across_executables() {
        let fused = f32_entry(vec![2 * N, K], 4);
        let bytes = bytes_of(&fused);
        let rows = |r: Range<usize>| bytes[r.start * K * 4..r.end * K * 4].to_vec();
        let weights = store(vec![("qkv", fused)]);
        let mapped = map(
            &weights,
            vec![
                (
                    id(Q),
                    WeightView::RowRange {
                        key: "qkv".into(),
                        rows: 0..N,
                    },
                ),
                (
                    id(KR),
                    WeightView::RowRange {
                        key: "qkv".into(),
                        rows: N..2 * N,
                    },
                ),
            ],
        );
        let mut engine = Engine::new(Resident::default());
        let bind = |engine: &mut Engine<Resident>| {
            let exe = engine
                .load_weights(Arc::clone(&weights), Arc::clone(&mapped))
                .unwrap();
            let entries: Vec<EntryId> = [Q, KR]
                .into_iter()
                .map(|role| {
                    let program = compile_resident(engine, &identity_of(&id(role).const_name()));
                    engine.add_entry(exe, &program).unwrap()
                })
                .collect();
            (exe, entries)
        };
        let (first, entries) = bind(&mut engine);
        assert_eq!(weight_uploads(&engine).len(), 2, "one upload per row view");
        assert_eq!(output(&mut engine, first, entries[0]), rows(0..N));
        assert_eq!(output(&mut engine, first, entries[1]), rows(N..2 * N));
        let (second, entries) = bind(&mut engine);
        assert_eq!(
            weight_uploads(&engine).len(),
            2,
            "a second executable over the same payload shares both"
        );
        assert_eq!(output(&mut engine, second, entries[1]), rows(N..2 * N));
    }

    /// SC-009: two retained entries on distinct adapter generations over a shared base. Replacing
    /// one (unload, then a new adapter of the same names and shapes) changes neither the other's
    /// output nor its resources: nothing the retained adapter holds is freed, and the replacement
    /// reads its own bytes.
    ///
    /// Mutation: in `StoreGeneration::next`, return one generation for every payload (residency by
    /// logical name) and, on a residency hit in `Engine::weight_buffer`, overwrite the resident
    /// bytes with the new binding's; the replacement and the retained entry no longer read their
    /// own bytes and this row goes red.
    #[test]
    fn replacing_one_adapter_changes_neither_the_retained_entry_nor_its_resources() {
        let mut engine = Engine::new(Resident::default());
        let base = base_store();
        let base_bytes = bytes_of(base.get("base").unwrap());
        let (store_a, lora_a) = adapter_store(&base, 2);
        let (store_b, lora_b) = adapter_store(&base, 3);
        let (a, _, _) = adapter(&mut engine, store_a);
        let (b, b_lora, b_base) = adapter(&mut engine, store_b);
        let uploads = weight_uploads(&engine);
        assert_eq!(uploads.len(), 3);
        assert_ne!(lora_a, lora_b);

        engine.unload(a).unwrap();
        let (store_c, lora_c) = adapter_store(&base, 5);
        let (c, c_lora, c_base) = adapter(&mut engine, store_c);

        assert_eq!(
            output(&mut engine, c, c_lora),
            lora_c,
            "the replacement reads its own bytes"
        );
        assert_eq!(output(&mut engine, c, c_base), base_bytes);
        assert_eq!(
            output(&mut engine, b, b_lora),
            lora_b,
            "the retained entry is unchanged"
        );
        assert_eq!(output(&mut engine, b, b_base), base_bytes);
        let freed = freed(&engine);
        assert!(
            !freed.contains(&uploads[1]) && !freed.contains(&uploads[2]),
            "B's uploads (base {}, lora {}) stay live; freed {freed:?}",
            uploads[1],
            uploads[2]
        );
    }

    /// SC-008 (pending completion): an executable whose step failed holds work the device has not
    /// proven complete, so `unload` defers it. Its uploads are not freed at `unload`, only when a
    /// later successful `synchronize` drains the pending release; a base shared with a live
    /// executable is never freed, and the drained upload's residency entry is pruned.
    ///
    /// Mutation: in `Executor::unload`, drop the executable instead of
    /// `self.pending_release.push(loaded)`; A's upload is freed at `unload` and this row goes red.
    /// Second mutation: drop the `self.residency.retain` after `self.pending_release.clear()` in
    /// `step`; the drained upload's residency entry lingers and the last assertion goes red.
    #[test]
    fn an_unloaded_executable_with_pending_work_keeps_its_uploads_until_synchronize() {
        let mut engine = Engine::new(Resident::default());
        let base = base_store();
        let (store_a, lora_a) = adapter_store(&base, 2);
        let (store_b, lora_b) = adapter_store(&base, 3);
        let (a, a_lora, _) = adapter(&mut engine, store_a);
        let (b, b_lora, _) = adapter(&mut engine, store_b);
        let uploads = weight_uploads(&engine);
        assert_eq!(output(&mut engine, a, a_lora), lora_a);

        engine
            .device()
            .fail_replay
            .store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(
            matches!(
                engine.step(a, a_lora, &StepInputs::new(), &mut NoSync),
                Err(ExecError::Device(_))
            ),
            "the injected replay fault fails the step and marks A for reset"
        );
        engine
            .device()
            .fail_replay
            .store(false, std::sync::atomic::Ordering::Relaxed);

        engine.unload(a).unwrap();
        assert_eq!(
            freed(&engine),
            Vec::<usize>::new(),
            "A's completion is not proven: nothing it holds is freed at unload"
        );
        assert_eq!(engine.residency.len(), 3);

        // B's successful step synchronizes the device: the pending release drains.
        assert_eq!(output(&mut engine, b, b_lora), lora_b);
        assert_eq!(
            freed(&engine),
            vec![uploads[0]],
            "A's lora is freed once synchronize proves completion; the base stays B's"
        );
        assert_eq!(
            engine.residency.len(),
            2,
            "the drained upload's residency entry is pruned"
        );
    }
}
