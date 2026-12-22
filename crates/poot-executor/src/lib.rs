//! The one executor contract (ADR-0102 decision 2, Card 546a).
//!
//! One generic [`Engine`] over a thin per-backend [`Device`] trait implements the object-safe
//! [`Executor`]. An executable holds the weights and several entry programs
//! (prefill, decode, ..) that share state by (name, aval, storage); a step binds inputs
//! keyed by [`poot_graph_ir::SlotKey`] and replays the entry's recording (capture is the
//! default, ADR-0102). No test-only accessor and no `test-hooks` feature: a test
//! reads carried state through a production step output, never a `read_state` escape hatch.
//!
//! # Buffer binding contract
//!
//! Every buffer a [`Device`] binds to a kernel parameter is bound [`Arg::offset`] bytes into its allocation. The
//! offset is a multiple of the device's binding alignment, the larger of [`poot_kernel_ir::BUFFER_PARAM_ALIGN`] (16)
//! and [`poot_target::DeviceCaps::storage_offset_align`], and `offset + elems * element width` stays inside the
//! buffer ([`DispatchError::ArgExceedsBuffer`], checked by the engine before any device sees the dispatch). The
//! address a kernel sees is therefore always `BUFFER_PARAM_ALIGN`-aligned, the floor every proved vector load
//! relies on (a Gemv reads its activation in aligned 16-byte groups where the planner proved the group offsets,
//! POOT-1405). A device refuses a binding that breaks the alignment instead of launching, with a typed error
//! before it records anything: the wgpu and raw Vulkan runtimes' `MisalignedBinding`, the ROCm kernarg binding's,
//! the PTX runtime's kernel-argument packing, and an NPU, which binds whole buffers, refuses any offset. The offset
//! is a constant of the entry's plan (`poot_graph_plan::Plan::View`), fixed when the dispatch is recorded: a replay
//! never changes it, and a recording keeps the whole buffer alive whatever offset it binds.

mod binder;
mod coordinator;
mod device;
mod engine;
mod error;
mod handle;
mod host_memory;
mod hosted_residency;
mod kernel_registers;
mod lanes;
mod shared_kernels;
mod step;
#[cfg(feature = "test-support")]
pub mod test_support;
mod timing;

pub use coordinator::{
    Coordinator, CoordinatorCounters, CoordinatorDevice, CoordinatorError, DeviceCounters,
    DeviceGroup, DeviceSupport, GroupSupport, RouteRefusal, SupportActual, SupportPlan,
};
pub use device::{
    Arg, Collectives, CompiledRegion, CooperativeDispatch, CooperativeError, CooperativeGridLimit,
    CopyKernel, CopyKernelSink, CopyMechanism, Device, DeviceDispatch, DeviceTime,
    DispatchDeviceTime, DmaBuf, FlushPolicy, LaunchKind, MeasuredDeviceTime, MemoryBound,
    NativeCounters, Peering, RegionLoadError, RegionLoader, ShareError, SharedMemory, SupportBound,
    WeightUpload, write_slice,
};
pub use engine::Engine;
pub use error::{
    BindError, ChainError, DeviceError, DeviceLoadError, DispatchError, ExecError, HomeError,
    PlanInvalid, SourceCut, StateSchema, TargetMismatch, UnsupportedProgram, ValueUse,
};
pub use handle::{EntryId, ExecutableId};
pub use host_memory::{HostMemory, LoadMemory};
pub use hosted_residency::{HostedResidency, HostedResidencyConflict, UnknownHostedResidency};
pub use kernel_registers::{KernelRegisters, KernelRegistersError, device_facts};
use poot_runtime_common::{BufferRole, DeviceIdentity, MemoryCounterSnapshot};
use poot_tensor::{HostTensor, HostView};
pub use shared_kernels::{SharedKernels, SharedKernelsMismatch};
pub use timing::{DetailedTiming, DeviceTimingUnmeasured, TimingOptions};

#[cfg(test)]
mod tests;

use poot_graph_ir::{BoundaryId, ForwardSlotMap, SlotKey};
use poot_graph_plan::{
    CompileLimits, CompileOptions, multi_device::ResidencyPlan, multi_device::topology::DeviceId,
    staged::StageId, staged::StagedProgram, staged::SyncPoint, staged::TargetSet,
};
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;
use std::rc::Rc;
use std::sync::Arc;

/// Which carried state [`Executor::reset_state`] zeroes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateScope {
    /// Every carried value of the executable; the only scope that clears a failed step's
    /// [`ExecError::NeedsReset`].
    All,
    /// Row `n` of the leading axis of every carried value a new sequence must start from zero: a
    /// recurrent state pool's sequence slot. A KV cache (private or paged) is left alone: its readers
    /// hide an entry past the committed length by position ([`poot_graph_ir::StatePolicy::stale_hidden`]).
    /// A row beyond a value's leading axis is a [`BindError::StateRow`] and nothing is zeroed.
    Row(usize),
}

/// The canonical identity of one pooled site (POOT-746): which stored bytes its tables page, in
/// which planned lanes and at how many rows. Entry-local site numbering never reaches a host: two
/// entries of one executable that page the same tables (a prefill and a decode, a chunk) report equal
/// identities, two tables of one layer report different ones, and a same-named weight of another store
/// generation never compares equal. A host keys its per-site state by this and nothing else.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SiteIdentity(Vec<TableIdentity>);

/// One pooled table's identity inside a [`SiteIdentity`]: the stored byte runs it reads, each named by
/// the generation of the store payload that holds it, and its planned lane and pool height.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TableIdentity {
    pub(crate) runs: Vec<(
        poot_quant::weights::StoreGeneration,
        Option<poot_quant::SourceRole>,
        std::ops::Range<usize>,
    )>,
    pub(crate) storage: poot_target::BufferStorage,
    pub(crate) pool_rows: usize,
}

impl SiteIdentity {
    pub(crate) fn new(tables: Vec<TableIdentity>) -> Self {
        Self(tables)
    }
}

/// What the host reads at a sync point: the boundary values the point names (I32 expert ids, as the
/// stage that exported them left them) and the site's canonical identity and per-row costs.
#[derive(Clone, Debug)]
pub struct SyncReads {
    site: SiteIdentity,
    row_bytes: Vec<usize>,
    values: Vec<(BoundaryId, Vec<i32>)>,
}

impl SyncReads {
    /// The pooled site this sync serves, canonical across entries.
    pub fn site(&self) -> &SiteIdentity {
        &self.site
    }

    /// Device bytes one pool row of each table holds, in [`SyncPoint::experts`] table order: what a
    /// refill of one expert writes.
    pub fn row_bytes(&self) -> &[usize] {
        &self.row_bytes
    }

    /// The values `id` named, as the point's stage left them.
    pub fn values(&self, id: BoundaryId) -> Option<&[i32]> {
        self.values
            .iter()
            .find(|(read, _)| *read == id)
            .map(|(_, values)| values.as_slice())
    }
}

/// Make experts `experts` resident in rows `first_row..` of table `table` (an index into the sync
/// point's [`SyncPoint::experts`] weights): the executor writes each expert's stored bytes into its row
/// in the table's planned lane, never a re-encode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowFill {
    /// Index into the sync point's [`SyncPoint::experts`] weights naming the table to fill.
    pub table: usize,
    /// First pool row written; the experts land in consecutive rows from here.
    pub first_row: usize,
    /// Global expert indices to make resident, in row order.
    pub experts: Vec<usize>,
}

/// What the host wants written before the next stage runs. The executor validates every range before
/// it writes any byte, then writes the rows and then the map.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SyncWrites {
    /// Pool rows to fill, applied before `map`.
    pub rows: Vec<RowFill>,
    /// The site's whole `[E]` map: the pool row of each global expert, `-1` when absent.
    pub map: Option<Vec<i32>>,
}

/// The host side of a step's sync points (the expert-residency manager is the one implementation):
/// called once per point, after the stage before it completed, with the values the point reads. Its
/// writes land before the next stage is replayed.
pub trait HostSync {
    /// Decide residency at `point` from `reads`, returning the row fills and map to write before the next stage replays.
    fn sync(&mut self, point: &SyncPoint, reads: &SyncReads) -> Result<SyncWrites, ExecError>;
}

/// The host sync of a program with no sync points: a program that reaches one is refused.
pub struct NoSync;

impl HostSync for NoSync {
    fn sync(&mut self, point: &SyncPoint, _reads: &SyncReads) -> Result<SyncWrites, ExecError> {
        Err(ExecError::NoHostSync { point: point.id })
    }
}

/// A borrowed host tensor bound to one slot of a step: its caller-declared shape (checked against
/// the slot's aval, SC-011) and its typed byte view (checked for element count and dtype lane,
/// SC-012/SC-006).
#[derive(Clone, Copy, Debug)]
pub struct StepValue<'a> {
    /// The caller-declared shape, checked against the slot's aval.
    pub shape: &'a [usize],
    /// The typed bytes, checked for element count and dtype lane.
    pub view: HostView<'a>,
}

/// The values one step binds, one per slot of the entry's schema.
///
/// A [`Slot::WriteMap`](poot_graph_ir::Slot::WriteMap) slot is bound only through
/// [`Self::push_write_map`], which takes a checked [`ForwardSlotMap`]: a repeated or out-of-pool slot is
/// unrepresentable there, and [`Self::push`] of a raw view to such a slot is a [`BindError`].
#[derive(Clone, Debug, Default)]
pub struct StepInputs<'a> {
    values: Vec<(SlotKey, StepValue<'a>)>,
    write_maps: Vec<(SlotKey, &'a ForwardSlotMap)>,
}

impl<'a> StepInputs<'a> {
    /// An empty input set; bind each slot of the entry's schema with [`StepInputs::push`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind `view`, declared as `shape`, to the slot `key`.
    pub fn push(&mut self, key: SlotKey, shape: &'a [usize], view: HostView<'a>) {
        self.values.push((key, StepValue { shape, view }));
    }

    /// Bind the write map of `key`, a [`Slot::WriteMap`](poot_graph_ir::Slot::WriteMap) slot, from a map
    /// whose constructor already refused out-of-pool and repeated slots.
    pub fn push_write_map(&mut self, key: SlotKey, map: &'a ForwardSlotMap) {
        self.write_maps.push((key, map));
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &(SlotKey, StepValue<'a>)> {
        self.values.iter()
    }

    pub(crate) fn write_maps(&self) -> impl Iterator<Item = &(SlotKey, &'a ForwardSlotMap)> {
        self.write_maps.iter()
    }
}

/// One step of a chained dispatch ([`Executor::step_chain`]): the entry it runs and the inputs it binds.
pub struct ChainStep<'a, 'b> {
    /// The entry the step runs. Distinct per step: each step has the buffers of its own entry.
    pub entry: EntryId,
    /// The step's inputs; every step after the first leaves the fed slot unbound.
    pub inputs: &'b StepInputs<'a>,
}

/// How a chain carries a token from one step to the next without the host: the entry exports the value it
/// picked under `picked`, and the next step's `slot` takes it by a device copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainFeed {
    /// The boundary every step's entry exports its picked token under.
    pub picked: BoundaryId,
    /// The token slot of the next step, bound by the copy and not by the caller.
    pub slot: SlotKey,
}

/// The outputs of a chained dispatch, one per step in step order, borrowed from the executor like
/// [`StepOutputs`].
pub struct ChainOutputs<'a> {
    source: &'a mut dyn OutputSource,
    exe: ExecutableId,
    entries: Vec<EntryId>,
    time: DeviceTime,
}

impl<'a> ChainOutputs<'a> {
    pub(crate) fn new<S: OutputSource>(
        source: &'a mut S,
        exe: ExecutableId,
        entries: Vec<EntryId>,
        time: DeviceTime,
    ) -> Self {
        Self {
            source,
            exe,
            entries,
            time,
        }
    }

    /// The number of steps.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the chain has no steps (a chain always has one).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Step `step`'s primary output bytes, in its planned lane.
    pub fn read(&mut self, step: usize) -> Result<Vec<u8>, ExecError> {
        let entry = self.entries[step];
        let mut out = vec![0u8; self.source.output_bytes(self.exe, entry)?];
        self.source.read_output(self.exe, entry, &mut out)?;
        Ok(out)
    }

    /// The device time of the chain.
    pub fn device_time(&self) -> DeviceTime {
        self.time.clone()
    }
}

/// The inputs of a step that the host builds after the stages before the program's late point were
/// enqueued (POOT-1268): the sampler's guided-decoding mask is the one user. The device runs those stages
/// while the host builds the values; a program with no late point binds them before its first stage, so
/// the values are the same either way and only the overlap differs.
pub trait LateInputs {
    /// The slots [`Self::build`] fills, in its order. They are not part of the step's [`StepInputs`].
    fn keys(&self) -> &[SlotKey];

    /// Build the value of every key. Called once per step, with the device already running whatever the
    /// program placed before its late point.
    fn build(&mut self) -> Result<Vec<HostTensor>, ExecError>;
}

/// The late inputs of a step that has none.
pub struct NoLate;

impl LateInputs for NoLate {
    fn keys(&self) -> &[SlotKey] {
        &[]
    }

    fn build(&mut self) -> Result<Vec<HostTensor>, ExecError> {
        Ok(Vec::new())
    }
}

/// Pool rows refilled and the stored bytes they wrote, summed over every sync: the engine's own count, which the
/// rows over a recording device hold a host's refill to.
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolRefill {
    /// Pool rows written.
    pub rows_written: u64,
    /// Stored bytes those rows wrote.
    pub bytes: u64,
}

/// Recordings, replays and live memory by role, aggregated over every executable this executor
/// holds (R-546-11): the bench profile report's one source. `memory` is [`Device::memory`] (Card 547a): the
/// device's own runtime counters, not an engine-side tally, so cross-backend equality is not equal by
/// construction.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutorStats {
    /// Recordings made, summed over every executable.
    pub recordings: u64,
    /// Replays submitted, summed over every executable.
    pub replays: u64,
    /// Recordings and replays of each stage of each entry (a stage records once and replays every
    /// step).
    pub stages: Vec<StageStats>,
    /// Bytes the host wrote to device buffers while binding steps: the caller's inputs and hosted
    /// embeds. A link between stages is a shared device buffer, never a host write.
    pub host_write_bytes: u64,
    /// Bytes of step output the host read back from the device ([`StepOutputs::read`] and
    /// [`StepOutputs::to_host`]); not the sync-point reads, which `sync_read_bytes` counts.
    pub output_read_bytes: u64,
    /// Times the engine blocked the host on the device: once to complete each step and once per sync
    /// point. A device that runs k steps for one completion adds one.
    pub waits: u64,
    /// The device's own live bytes by role ([`Device::memory`]).
    pub memory: Vec<(BufferRole, MemoryCounterSnapshot)>,
    /// The host process's resident memory when the engine opened and after its latest weight upload.
    pub load_memory: LoadMemory,
    /// Bytes read from the weight store and encoded for upload, summed over every weight upload. A
    /// [`WeightUpload::SizeOnly`] device reads none.
    pub weight_bytes_read: u64,
    /// Host syncs run: one per sync point of each pooled step. The engine's own count, the source of
    /// truth for what a pooled step moved (an all-hit step adds to `syncs` and `sync_read_bytes` and
    /// nothing to the pool refill); a host's counters only cross-check it.
    pub syncs: u64,
    /// Bytes read back for those syncs (the ids a host decides residency from).
    pub sync_read_bytes: u64,
    /// Nanoseconds the host spent blocked draining the device at those syncs: the stage timeline's bubble
    /// the work in flight did not cover.
    pub sync_wait_ns: u64,
    /// What the syncs refilled the pools with.
    #[cfg(any(test, feature = "test-support"))]
    pub pool_refill: PoolRefill,
    /// Rows the hosted gathers copied from the checkpoint mapping into their slots, bind time and sync time
    /// together.
    pub hosted_rows: u64,
    /// The stored bytes those rows wrote: as stored, never decoded on the host.
    pub hosted_bytes: u64,
    /// Nanoseconds the host spent gathering and writing hosted rows at syncs (the copy from the mapping and
    /// the device write, not the wait for the ids).
    pub hosted_sync_ns: u64,
    /// The stored bytes of every hosted table, which stay in the checkpoint mapping instead of the device:
    /// the `Hosted` byte category beside the device's own `Weight` bytes in [`Self::memory`].
    pub hosted_table_bytes: u64,
    /// Kernels this engine took through the kernel cache (a disk load or a codegen run), once per distinct
    /// kernel. An engine built over [`SharedKernels`] does not count a kernel another engine of that
    /// table already resolved.
    pub kernels_resolved: u64,
    /// Kernel artifacts this executor's cache built by running the compiler (probe lowers included);
    /// `None` on a target with no kernel cache.
    pub artifact_builds: Option<u64>,
    /// Whether this executor has an enabled on-disk kernel artifact cache.
    pub artifact_cache_enabled: bool,
    /// Bounded typed timing (Card 552): exact cumulative step/host/device-sum counters per entry,
    /// plus whatever per-dispatch detail the engine's [`TimingOptions`] retained. Never an
    /// append-only history; see [`poot_profile::TimingSnapshot`].
    pub timing: poot_profile::TimingSnapshot,
}

impl ExecutorStats {
    /// Stats with every counter at zero and `timing` as the timing snapshot.
    pub fn empty(timing: poot_profile::TimingSnapshot) -> Self {
        ExecutorStats {
            recordings: 0,
            replays: 0,
            stages: Vec::new(),
            host_write_bytes: 0,
            output_read_bytes: 0,
            waits: 0,
            memory: Vec::new(),
            load_memory: LoadMemory::default(),
            weight_bytes_read: 0,
            syncs: 0,
            sync_read_bytes: 0,
            sync_wait_ns: 0,
            #[cfg(any(test, feature = "test-support"))]
            pool_refill: PoolRefill::default(),
            hosted_rows: 0,
            hosted_bytes: 0,
            hosted_sync_ns: 0,
            hosted_table_bytes: 0,
            kernels_resolved: 0,
            artifact_builds: None,
            artifact_cache_enabled: false,
            timing,
        }
    }
}

/// One stage's recording and replay counts (see [`ExecutorStats::stages`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageStats {
    /// The executable the stage belongs to.
    pub exe: ExecutableId,
    /// The entry program the stage belongs to.
    pub entry: EntryId,
    /// The stage within the entry's staged program.
    pub stage: StageId,
    /// Times this stage was recorded.
    pub recordings: u64,
    /// Times this stage was replayed.
    pub replays: u64,
}

/// What one device of an executor holds and could still allocate, read now. Admission checks each device
/// against its own plan and budget, so a total over devices is never a substitute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// The device the figures describe.
    pub device: DeviceId,
    /// What the device's runtime could still allocate ([`Device::free_memory_bytes`]); `None` where it
    /// cannot say.
    pub free_bytes: Option<u64>,
    /// The device's own live bytes by role, for the roles that have allocated.
    pub live: Vec<(BufferRole, MemoryCounterSnapshot)>,
}

/// What a load of an executor over several devices is held to in the host's memory, read now: what the host
/// can still give, and what the executor's own staging buffers take of it. The devices that allocate from the
/// host's memory are the ones of its target set's `Host` domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostAdmission {
    /// The least any of the devices says the host could still give ([`Device::host_free_memory_bytes`]); `None`
    /// where one cannot say.
    pub free_bytes: Option<u64>,
    /// The bytes of the host staging buffers the executor holds for its loaded entries' transfers.
    pub staging_bytes: u64,
}

/// The object-safe executor the driver holds as `Box<dyn Executor>`.
pub trait Executor {
    /// The devices and targets this executor drives.
    fn target_set(&self) -> TargetSet;
    /// Each device's own free memory and live bytes by role, in rank order: one entry for each device
    /// of [`Self::target_set`].
    fn device_memory(&self) -> Vec<DeviceMemory>;
    /// Device memory this executor's device could still allocate right now ([`Device::free_memory_bytes`]),
    /// read live; `None` where the runtime cannot say. Admission asks again at each decision instead of
    /// trusting the figure the device reported when it opened.
    fn free_memory_bytes(&self) -> Option<u64>;
    /// What a load is held to in the host's memory beyond each device's own figures: `None` for an executor over
    /// one device, whose loads no host admission holds.
    fn host_admission(&self) -> Option<HostAdmission> {
        None
    }
    /// The region loader of `device`, shared ([`Device::region_loader`]): what a capacity planner's stand-in for
    /// that device compiles its regions with. `None` for a device that runs per-equation kernels, and for a
    /// device this executor does not drive.
    fn region_loader(&self, _device: DeviceId) -> Option<Rc<dyn RegionLoader>> {
        None
    }
    /// The adapter and driver the executor's device runs on ([`Device::identity`]); `None` where the runtime
    /// cannot say, and for an executor over several devices, which has no single one.
    fn device_identity(&self) -> Option<DeviceIdentity> {
        None
    }
    /// What each device this executor drives brings to a compile under `limits` (POOT-1505): its NPU lowering
    /// ([`RegionLoader::lowering`]) and its compiler's register feedback ([`Device::kernel_registers`], the probe
    /// lowered by the engine). Required, with no default, so an executor cannot drop its devices' facts by omission;
    /// a test executor with no device states [`poot_graph_plan::DeviceOptions::none`] on purpose.
    fn device_options(&self, limits: CompileLimits) -> poot_graph_plan::DeviceOptions;
    /// The options a compile for this executor takes: `limits` and its devices' facts ([`Self::device_options`]).
    fn compile_options(&self, limits: CompileLimits) -> CompileOptions {
        CompileOptions::new(limits).with_device(self.device_options(limits))
    }
    /// Configure how off-device `HOSTED_ROWS` weight tables use host memory when entries bind
    /// ([`HostedResidency`]; default [`HostedResidency::Auto`]).
    fn set_hosted_residency(&mut self, residency: HostedResidency);
    /// The configured [`HostedResidency`] policy of this executor.
    fn hosted_residency(&self) -> HostedResidency;
    /// A new executable over `store`, its consts bound by `weights`. Records both and uploads
    /// nothing: a weight's device lane is a per-program planning decision, so upload happens at
    /// `add_entry`, through the engine's residency map keyed by (store generation, stored byte
    /// runs, planned storage), so executables over stores that share a payload share its upload
    /// and a same-named payload of another generation never aliases it.
    ///
    /// `residency` is the executable's residency plan, where one is made
    /// ([`poot_graph_plan::multi_device::plan_residency`]): each home is allocated here, zeroed, once,
    /// and a shared home is exported by its allocator and imported by the other devices that reach it.
    /// Every entry then declares each of its states as the home its stage's device reaches
    /// ([`HomeError::Mismatch`]). A coordinator admits the homes' bytes first.
    ///
    /// `None`: no two devices hold one state, so each state has the one home on the device that uses
    /// it, allocated by the first entry that declares it. That is every one-device executable, and a
    /// pipeline or tensor-parallel group, whose stages each hold their own layers' states or their own
    /// rank's share ([`HomeError::SecondHome`] refuses a state a later entry puts on another
    /// device).
    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        residency: Option<Arc<ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError>;
    /// Binds `program`'s consts to the store through the executable's weight map (each weight const
    /// is a [`poot_weights::WeightId::const_name`], or a packed source name over one, bound
    /// through the map's view to byte runs of store entries; a const the map does not name is
    /// unbound, even when a store key equals its name), uploads each stored byte run once per
    /// planned storage and store generation, fills each hosted gather from the step's ids (bind time) or at its host sync,
    /// binds each state to its home where the executable has a residency plan, checked before any device
    /// work ([`HomeError`]), and otherwise allocates or shares it by (name, aval, storage),
    /// and loads every plan. The entry records on its first `step`.
    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError>;
    /// Binds `inputs`, replays the entry's recording (recording it first if this is its first step),
    /// and checks the validation packet before any output readback (R472-006).
    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError>;
    /// Run `steps` one after another on the device with one completion wait: step `j + 1` binds its
    /// ordinary inputs, the device runs step `j`, and `feed` carries the token step `j` picked into step
    /// `j + 1`'s token slot by a device copy, so the host never sees a token between steps. Every step runs
    /// its own entry (a separate set of input buffers, the carried state shared), which makes the inputs of
    /// all steps bindable up front. An entry that needs the host between its stages is refused
    /// ([`ChainError`]).
    fn step_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[ChainStep<'_, '_>],
        feed: &ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<ChainOutputs<'_>, ExecError>;
    /// [`Self::step`] with inputs the host builds while the device runs the stages before the program's
    /// late point ([`poot_graph_plan::staged::StagedProgram::late_after`]): `inputs` is bound first, the
    /// stages up to the late point are enqueued, `late` is asked for its values, they are written, and
    /// the rest of the program is enqueued. One completion wait covers the whole step. A program with no
    /// late point binds the late values before its first stage.
    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError>;
    /// Zero the carried state of `exe` selected by `scope`.
    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError>;
    /// Overwrite elements `from..from + values.elems()` of row `row` of the leading axis of the carried state
    /// named `name` with `values`, of the state's own dtype. The host seeds a state it then leaves to the
    /// device (the sampler's per-sequence history, a whole row) or keeps current (a paged layout's block
    /// table, only the entries that changed); no step is in flight, because `step` returns only after its
    /// wait. A name the executable does not hold, a row outside the leading axis, a range past the row's end
    /// or values of another dtype, or outside the range the state declares ([`StateRole::BlockTable`]), is a
    /// [`BindError`] and writes nothing.
    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: HostView<'_>,
    ) -> Result<(), ExecError>;
    /// Drops `entry`'s recording and arena; the executable's shared state is untouched (R-546-3).
    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError>;
    /// Counters aggregated over every executable this executor holds.
    fn stats(&self) -> ExecutorStats;
    /// Drop `exe`, its entries and its state; its [`ExecutableId`] is invalid afterwards.
    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError>;
}

/// Where a step's outputs are read from. Implemented by the engine; private to the contract.
pub(crate) trait OutputSource {
    fn read_output(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError>;
    fn output_bytes(&self, exe: ExecutableId, entry: EntryId) -> Result<usize, ExecError>;
    /// The primary output's host dtype and shape, for [`StepOutputs::to_host`].
    fn output_host(
        &self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(poot_tensor::DType, Vec<usize>), ExecError>;
}

/// A step's outputs, borrowed from the executor: no step or unload can run while they are held
/// (restating dexec A4).
///
/// ```compile_fail,E0499
/// fn two_steps(exec: &mut dyn poot_executor::Executor, exe: poot_executor::ExecutableId,
///              entry: poot_executor::EntryId) {
///     let inputs = poot_executor::StepInputs::new();
///     let first = exec.step(exe, entry, &inputs, &mut poot_executor::NoSync).unwrap();
///     let _second = exec.step(exe, entry, &inputs, &mut poot_executor::NoSync);
///     drop(first);
/// }
/// ```
pub struct StepOutputs<'a> {
    source: &'a mut dyn OutputSource,
    exe: ExecutableId,
    entry: EntryId,
    time: DeviceTime,
}

impl<'a> StepOutputs<'a> {
    pub(crate) fn new<S: OutputSource>(
        source: &'a mut S,
        exe: ExecutableId,
        entry: EntryId,
        time: DeviceTime,
    ) -> Self {
        Self {
            source,
            exe,
            entry,
            time,
        }
    }

    /// The primary output's bytes, in its planned lane.
    pub fn read(&mut self) -> Result<Vec<u8>, ExecError> {
        let mut out = vec![0u8; self.source.output_bytes(self.exe, self.entry)?];
        self.source.read_output(self.exe, self.entry, &mut out)?;
        Ok(out)
    }

    /// The primary output as an owned [`HostTensor`] of its planned lane's dtype and the graph's
    /// declared shape, beside the borrowed byte [`Self::read`]. A packed or mirrored output lane has
    /// no host tensor form and is a typed error.
    pub fn to_host(&mut self) -> Result<HostTensor, ExecError> {
        let (dtype, shape) = self.source.output_host(self.exe, self.entry)?;
        let bytes = self.read()?;
        Ok(HostTensor::from_le_bytes(dtype, shape, &bytes)?)
    }

    /// The device time of the step that produced these outputs.
    pub fn device_time(&self) -> DeviceTime {
        self.time.clone()
    }
}
