//! The backend seam (dexec 3.1, spike 546 section 4): one backend's mechanism, nothing semantic. No
//! graph, no plan walk, no slot kinds, no masks. Donation is not a `Device` capability:
//! donated state updates in place on every backend, decided by the engine from the state-commit plan,
//! never asked of the device.

use poot_runtime_common::{BufferRole, DeviceIdentity, MemoryCounterSnapshot};
use std::any::Any;
use std::num::NonZeroU64;
use std::ops::Range;
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::time::Duration;

use crate::coordinator::GroupSupport;
use poot_codegen::CompiledKernel;
use poot_graph_plan::{ImportedKernel, NpuHandle, Program, Region, Target};
use poot_kernel_ir::Body;
use poot_npu_artifacts::{AieInvocation, VpuInvocation};
use poot_target::{BufferStorage, CooperativeLaunch, MemoryTopology, ShareMechanism};

/// A handle to an allocation one device exported, which another device of the same memory imports
/// ([`Device::export`], [`Device::import`]). The handle keeps the allocation alive: the exporter's buffer,
/// every importer's buffer and every recording that binds one of them hold it, and the allocation is freed
/// when the last of them drops (ADR-0112 decision 8).
pub enum SharedMemory {
    /// A dma-buf of the allocation.
    DmaBuf(DmaBuf),
    /// What a device that only records ([`MemoryBound::RecordsOnly`]) exports: an allocation of `bytes` it
    /// records and holds no memory for. Only such a device imports it.
    Recorded {
        /// The mechanism it stands for.
        mechanism: ShareMechanism,
        /// The size of the exported buffer.
        bytes: u64,
    },
}

/// A dma-buf of one allocation, with the exporter's hold on it.
pub struct DmaBuf {
    /// A descriptor of the allocation's dma-buf. Its pages live while any descriptor or import of it does.
    pub fd: OwnedFd,
    /// Byte offset inside the dma-buf where the exported buffer starts: zero when the buffer begins at the
    /// dma-buf's base, or the sub-allocation offset when the exporter packs smaller allocations into a larger
    /// backing slab.
    pub offset: u64,
    /// The size of the exported buffer.
    pub bytes: u64,
    /// The exporter's hold on its allocation, which every importer keeps with its buffer: the exporter's
    /// allocation stays allocated, and counted by the exporter, while any buffer or recording over it does.
    pub exporter: Rc<dyn Any>,
}

impl SharedMemory {
    /// The mechanism the handle is shared through.
    pub fn mechanism(&self) -> ShareMechanism {
        match self {
            SharedMemory::DmaBuf(_) => ShareMechanism::DmaBuf,
            SharedMemory::Recorded { mechanism, .. } => *mechanism,
        }
    }

    /// The size in bytes of the shared buffer.
    pub fn bytes(&self) -> u64 {
        match self {
            SharedMemory::DmaBuf(dma_buf) => dma_buf.bytes,
            SharedMemory::Recorded { bytes, .. } => *bytes,
        }
    }
}

impl std::fmt::Debug for SharedMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedMemory")
            .field("mechanism", &self.mechanism())
            .field("bytes", &self.bytes())
            .finish()
    }
}

/// Why a device did not export or import a shared buffer.
#[derive(Debug, thiserror::Error)]
pub enum ShareError {
    /// The device does not share memory through this mechanism: its
    /// [`Device::memory_topology`] declares none such.
    #[error("the device does not share memory through {0:?}")]
    Unsupported(ShareMechanism),
    /// The handle is a recording-only device's, which holds no memory to import.
    #[error("the handle was exported by a device that only records and holds no memory")]
    NoMemory,
    /// The device's runtime failed to export or import: its own typed error.
    #[error(transparent)]
    Device(Box<dyn std::error::Error + Send + Sync>),
}

/// Driver-witnessed co-resident grid capacity for one `(kernel, workgroup)` cooperative launch
/// (POOT-1070, spec POOT-1069). Produced by [`Device::cooperative_grid_limit`] from driver queries,
/// never guessed from constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CooperativeGridLimit {
    /// Compute units (SMs or cooperative CUs) enabled for cooperative launches, from the driver.
    pub compute_units: u32,
    /// Co-resident workgroups guaranteed per compute unit for this kernel and workgroup shape.
    pub blocks_per_cu: u32,
    /// Total co-resident workgroups guaranteed across the device (`compute_units * blocks_per_cu`).
    pub max_blocks: u32,
}

impl CooperativeGridLimit {
    /// Construct a witnessed limit from the driver's cooperative compute-unit count and per-CU
    /// active block count.
    pub fn new(compute_units: u32, blocks_per_cu: u32) -> Self {
        Self {
            compute_units,
            blocks_per_cu,
            max_blocks: compute_units.saturating_mul(blocks_per_cu),
        }
    }

    /// Admit `(grid, workgroup)` against this witnessed co-residency limit. Refuses zero axes with
    /// [`CooperativeError::InvalidGeometry`] and any grid exceeding `self.max_blocks` (or a zero
    /// witnessed capacity) with [`CooperativeError::ExceedsCoResidency`] before any device launch.
    pub fn admits(self, grid: [u32; 3], workgroup: [u32; 3]) -> Result<u64, CooperativeError> {
        if grid.contains(&0) || workgroup.contains(&0) {
            return Err(CooperativeError::InvalidGeometry { grid, workgroup });
        }
        let requested_blocks = u64::from(grid[0])
            .saturating_mul(u64::from(grid[1]))
            .saturating_mul(u64::from(grid[2]));
        if self.compute_units == 0
            || self.blocks_per_cu == 0
            || self.max_blocks == 0
            || requested_blocks > u64::from(self.max_blocks)
        {
            return Err(CooperativeError::ExceedsCoResidency {
                requested_blocks,
                max_blocks: self.max_blocks,
                compute_units: self.compute_units,
                blocks_per_cu: self.blocks_per_cu,
            });
        }
        Ok(requested_blocks)
    }
}

impl std::fmt::Display for CooperativeGridLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} blocks ({} CUs * {} blocks/CU)",
            self.max_blocks, self.compute_units, self.blocks_per_cu
        )
    }
}

/// One cooperative kernel launch (POOT-1070, spec POOT-1069): every workgroup in `grid` runs
/// co-resident on the device so cross-block atomics, fences and grid barriers make forward
/// progress. Unlike [`DeviceDispatch`] (which specifies total threads), `grid` is in workgroups
/// directly so the caller's co-resident block count is explicit and never rounded.
pub struct CooperativeDispatch<'a, D: Device + ?Sized> {
    /// The loaded kernel to run.
    pub kernel: &'a D::Kernel,
    /// Read or read-write operands in the kernel's parameter order.
    pub inputs: &'a [Arg<'a, D>],
    /// The written output operand (last parameter in the poot slice ABI).
    pub output: Arg<'a, D>,
    /// Grid dimensions in workgroups (`[x, y, z]`, each `>= 1`).
    pub grid: [u32; 3],
    /// Workgroup dimensions in threads (`[x, y, z]`, each `>= 1`).
    pub workgroup: [u32; 3],
}

/// Why a device refused a cooperative-launch query or dispatch (POOT-1070, spec POOT-1069).
/// Refusals happen before the kernel is launched: a grid that cannot be proven co-resident is
/// refused here rather than allowed to hang at a cross-block barrier.
#[derive(Debug, thiserror::Error)]
pub enum CooperativeError {
    /// The device's driver does not report cooperative-launch co-residency support (wgpu, raw
    /// Vulkan, NPUs, or a ROCm/CUDA device without cooperative queues/launch).
    #[error("{backend} device does not support cooperative launch")]
    Unsupported {
        /// The backend that refused (`wgpu`, `vulkan`, `rocm`, `ptx`, ...).
        backend: &'static str,
    },
    /// The launch geometry has a zero axis or exceeds the device's workgroup limits.
    #[error("cooperative launch geometry invalid: grid {grid:?}, workgroup {workgroup:?}")]
    InvalidGeometry {
        /// Requested grid dimensions in workgroups.
        grid: [u32; 3],
        /// Requested workgroup dimensions in threads.
        workgroup: [u32; 3],
    },
    /// The requested grid requires more workgroups than the driver witnesses can be co-resident
    /// for this kernel and workgroup shape.
    #[error(
        "cooperative grid of {requested_blocks} workgroups exceeds witnessed co-residency of \
         {max_blocks} ({compute_units} CUs * {blocks_per_cu} blocks/CU)"
    )]
    ExceedsCoResidency {
        /// Total workgroups requested (`grid[0] * grid[1] * grid[2]`).
        requested_blocks: u64,
        /// Maximum co-resident workgroups witnessed by the driver.
        max_blocks: u32,
        /// Cooperative compute units reported by the driver.
        compute_units: u32,
        /// Co-resident workgroups per compute unit witnessed for this kernel and workgroup shape.
        blocks_per_cu: u32,
    },
    /// Cooperative dispatch was requested while a step recording (`begin`..`finish`) was open.
    #[error("{backend} device refused cooperative launch while a recording is open")]
    RecordingOpen {
        /// The backend that refused.
        backend: &'static str,
    },
    /// The device refused the cooperative launch with a runtime or driver error.
    #[error(transparent)]
    Device(Box<dyn std::error::Error + Send + Sync>),
}

/// What admission over several devices holds one device's memory to ([`Device::memory_bound`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryBound {
    /// The device allocates real memory. This is the most its runtime says it can allocate: what
    /// everything the device addresses is held to, and the capacity of its memory where that memory is
    /// `Local`. `None` where nothing measured it, which admission refuses: unknown is never unlimited.
    /// What is new on the device is also held to what its runtime says is free now
    /// ([`Device::free_memory_bytes`]).
    Budget(Option<u64>),
    /// The device owns no memory: it records what it is asked to allocate, as a planner's stand-in
    /// does. Admission holds nothing of it to a memory, a budget or a free figure; what it recorded is
    /// for whoever opened it to hold to the real devices. Its topology still states the size of the host's
    /// memory ([`MemoryTopology::host_memory_bytes`]), which what a coordinator itself holds there (host
    /// staging) is admitted against.
    RecordsOnly,
}

/// One dispatch's device duration within a step's recording, in replay order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchDeviceTime {
    /// Order within the step's recording/replay (the same order the entry's `LoadedStep`s were
    /// walked in, including when sampling leaves gaps: a partial sample keeps its real index rather
    /// than shifting to stay contiguous, Card 552 scope).
    pub index: usize,
    /// This dispatch's own `[start, end)` device duration.
    pub duration: Duration,
}

/// At least one of a step's two independent device-time measures (Card 552): never one ambiguous
/// total. Either may be absent (`None`) on a backend/mode that cannot produce it; absence here is
/// still distinct from the whole-step [`DeviceTime::Unknown`], which means neither was even
/// attempted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeasuredDeviceTime {
    /// Sum of each dispatch's own `[start, end)` device duration. Can exceed `device_span` under
    /// device-side concurrency (never collapsed into one number with it, SC-005).
    pub sum_of_dispatch_durations: Option<Duration>,
    /// First dispatch's start to last dispatch's end, this device's own clock domain.
    pub device_span: Option<Duration>,
    /// Per-dispatch durations, present only when the device was asked for detailed collection
    /// (`TimingOptions::Detailed`); empty in counters-only mode (a coverage distinction, never a
    /// zero-length "complete" detail list).
    pub dispatches: Vec<DispatchDeviceTime>,
}

/// Device time of the last synchronized step. Never host wall (Card 552): a device that cannot
/// report timestamps at all returns `Unknown`, never a fabricated zero (SC-004); `Measured` is
/// reported only once the device actually attempted to measure this step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceTime {
    /// The device reported no timestamps for the step: not a zero duration.
    #[default]
    Unknown,
    /// The device attempted to measure the step; each measure inside may still be absent.
    Measured(MeasuredDeviceTime),
}

impl DeviceTime {
    /// The part of a chain's device time that belongs to `count` dispatches starting at chain index `first`: those
    /// dispatches re-indexed from 0, and their summed duration. A step's dispatches are numbered across every entry it
    /// replays (the copies that feed one entry from the next take no index), so each entry's profile row needs its own
    /// window or it reads the dispatches of the entries before it. The span of one entry inside a chain is not
    /// measured, so it is absent rather than the chain's.
    pub(crate) fn window(&self, first: usize, count: usize) -> DeviceTime {
        let DeviceTime::Measured(measured) = self else {
            return DeviceTime::Unknown;
        };
        let dispatches: Vec<DispatchDeviceTime> = measured
            .dispatches
            .iter()
            .filter(|d| (first..first + count).contains(&d.index))
            .map(|d| DispatchDeviceTime {
                index: d.index - first,
                duration: d.duration,
            })
            .collect();
        DeviceTime::Measured(MeasuredDeviceTime {
            // A device that listed no dispatches cannot be split: its entry has no sum, not a zero.
            sum_of_dispatch_durations: (!measured.dispatches.is_empty())
                .then(|| dispatches.iter().map(|d| d.duration).sum()),
            device_span: None,
            dispatches,
        })
    }
}

/// The kernel a device with no native buffer copy copies state with, compiled by the engine for the device's
/// target: one thread per `u32` word of the buffer (the planner's `copy_words` kernel,
/// [`ImportedKernel::CopyWords`]), so it moves any storage byte for byte whatever its element kind. The
/// engine owns the body and the compile; the device only loads and launches it ([`CopyMechanism::Kernel`]).
pub struct CopyKernel {
    kernel: CompiledKernel,
    workgroup: [u32; 3],
}

impl CopyKernel {
    /// The body every device's state copy compiles from.
    pub fn body() -> &'static Body {
        ImportedKernel::CopyWords.body()
    }

    /// `kernel`, which must be [`Self::body`] compiled for the device's target: the engine compiles it through
    /// its kernel cache, a test driving a device directly through its own.
    pub fn new(kernel: CompiledKernel) -> Self {
        Self {
            kernel,
            workgroup: Self::body().workgroup_size,
        }
    }

    /// The compiled kernel, to load into the device's runtime.
    pub fn kernel(&self) -> &CompiledKernel {
        &self.kernel
    }

    /// Threads per workgroup the kernel was compiled for; a copy of `words` words launches `words` threads
    /// over it.
    pub fn workgroup(&self) -> [u32; 3] {
        self.workgroup
    }
}

/// How a device implements [`Device::copy`].
pub enum CopyMechanism<'a, E> {
    /// The runtime copies buffer to buffer itself.
    Native,
    /// The device launches the engine's [`CopyKernel`]; the sink receives it.
    Kernel(Box<dyn CopyKernelSink<E> + 'a>),
}

/// Where the engine delivers the [`CopyKernel`] of a kernel-copying device: loaded once per device, before the
/// first `copy`.
pub trait CopyKernelSink<E> {
    /// Keep `kernel` for the copies the device records.
    fn load(&mut self, kernel: CopyKernel) -> Result<(), E>;
}

/// One kernel-dispatch argument: the buffer, and this value's own native device-element count (Card
/// 546a F8, Card 547b; review F5: not a logical tensor `numel` - a packed source
/// publishes its lane-encoded word count, e.g. two BF16 elements per `u32`, exactly what
/// `BufferStorage::device_elems` computed for it). `DeviceDispatch` carries each argument's own element
/// count from the plan, and every runtime reads it instead of the bound buffer's own capacity - an
/// arena slot's buffer (Card 547b) is sized to its largest occupant, so a smaller value sharing it
/// would otherwise let a kernel read or write past its own operand.
pub struct Arg<'a, D: Device + ?Sized> {
    /// The device buffer the kernel reads or writes.
    pub buffer: &'a D::Buffer,
    /// Byte offset of this value in `buffer`: a multiple of the device's binding alignment
    /// ([`poot_target::DeviceCaps::storage_offset_align`]), fixed when the dispatch is recorded. The plan's `bound`
    /// (`poot_graph_plan::Plan::View`) for a view, zero for a value that owns its buffer.
    pub offset: u64,
    /// Native device-element count of this value (lane-encoded words for a packed source), not the buffer's capacity.
    pub elems: usize,
}

/// How a dispatch launches: the execution domain of its kernel (POOT-1117). The engine is one engine over
/// every backend, so the domain is a closed enum on the dispatch rather than a second device trait: a
/// device matches it explicitly and refuses the launch kind it does not run, with a typed error, never a
/// silent arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchKind {
    /// A thread grid: `threads` is the plan's total thread grid (Card 525); the device divides it by
    /// `workgroup`.
    Grid {
        /// Total thread grid per axis, in threads (not workgroups).
        threads: [u32; 3],
        /// Threads per workgroup per axis; `threads` is divided by it.
        workgroup: [u32; 3],
    },
    /// One finite run of a loaded AIE kernel's instruction stream over the dispatch's host buffer objects.
    Aie(AieInvocation),
    /// One execution of a loaded Intel NPU graph over the dispatch's host buffers.
    VpuGraph(VpuInvocation),
}

/// What a device whose artifacts are whole regions (an NPU) compiles a program's regions with: its own
/// toolchain, caches and limits, behind one capability the device owns (POOT-1244). The engine knows no vendor:
/// it asks for the region's kernel and the launch its dispatches carry, loads the kernel on the device and
/// records the dispatch. A device that runs only per-equation kernels has none.
pub trait RegionLoader {
    /// What a compile for this device is handed so the planner can lower to it ([`CompileOptions::npu`]): the
    /// device that loads a program's regions is the one that knows how they are lowered.
    fn lowering(&self) -> NpuHandle;

    /// `region` of `program` compiled for this device, or served from the loader's cache. The kernel is the
    /// artifact the device loads; the launch is the invocation every dispatch of it carries.
    ///
    /// # Errors
    ///
    /// A [`RegionLoadError`] naming the stage that refused the region. Nothing is loaded on any of them.
    fn compile_region(
        &self,
        program: &Program,
        region: &Region,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<CompiledRegion, RegionLoadError>;
}

/// Why a region could not be compiled for a device: the loader's own typed cause.
pub type RegionLoadError = Box<dyn std::error::Error + Send + Sync>;

/// One region a [`RegionLoader`] compiled.
#[derive(Debug)]
pub struct CompiledRegion {
    /// What names this artifact: two regions with one identity are one kernel, loaded once per engine.
    pub identity: String,
    /// The artifact the device loads.
    pub kernel: CompiledKernel,
    /// The invocation every dispatch of the loaded kernel carries ([`LaunchKind::Aie`] or
    /// [`LaunchKind::VpuGraph`]).
    pub launch: LaunchKind,
}

/// One kernel launch. `inputs` are the kernel's read operands in parameter order (including a metadata
/// buffer), `output` its written operand. `launch` is how the kernel runs (a thread grid, or an AIE
/// instruction stream). `work` is the planner-owned watchdog weight: the device uses it to decide when a
/// long run of dispatches must flush to a new submit before the driver's TDR fires.
pub struct DeviceDispatch<'a, D: Device + ?Sized> {
    /// The loaded kernel to run.
    pub kernel: &'a D::Kernel,
    /// Read operands in the kernel's parameter order, including any metadata buffer.
    pub inputs: &'a [Arg<'a, D>],
    /// The written operand.
    pub output: Arg<'a, D>,
    /// How the kernel launches: a thread grid or an AIE instruction stream.
    pub launch: LaunchKind,
    /// Planner-owned watchdog weight, used to flush a long run of dispatches to a new submit before the driver's TDR fires.
    pub work: u64,
}

/// How a device cuts a long run of dispatches into submits so no one submit runs past the display watchdog.
///
/// A device with no watchdog budget ([`poot_target::DeviceCaps::watchdog_budget`] is `None`) has no policy: a
/// stage is one submit. A device with a budget cuts a run once either bound below is reached. The bounds are
/// one constant set, next to the [`DeviceDispatch::work`] weight they count, and are a production default rather than
/// environment-tunable (ADR-0104 decision 5's precedent).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FlushPolicy {
    max_dispatches: usize,
    max_work: u64,
}

impl FlushPolicy {
    /// The bounds one submit may cover on a device with a watchdog: dispatches, and the summed
    /// [`DeviceDispatch::work`] of the run. Measured against the Strix Halo display watchdog (cards 163, 258, 546a).
    const WATCHDOG: Self = Self {
        max_dispatches: 1024,
        max_work: poot_target::SUBMIT_WORK,
    };

    /// The policy of the device `caps` describes: `None` where it has no watchdog budget, so its stage goes
    /// in one submit.
    pub fn of(caps: &poot_target::DeviceCaps) -> Option<Self> {
        caps.watchdog_budget.map(|_| Self::WATCHDOG)
    }

    /// Whether a run already holding `dispatches` dispatches of `run_work` summed work must be cut before
    /// adding one more of `work`. An empty run is never cut: a single dispatch heavier than the bound still
    /// goes out, alone.
    pub fn must_cut(self, dispatches: usize, run_work: u64, work: u64) -> bool {
        dispatches >= self.max_dispatches || (dispatches > 0 && run_work + work > self.max_work)
    }
}

/// What a device does with a weight's bytes when the engine uploads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightUpload {
    /// The engine reads the weight from the store, encodes it into the planned lane and writes it.
    #[default]
    Bytes,
    /// The device only sizes the weight: the engine allocates its buffer from the shape (or the stored length
    /// of a packed source) and never reads, encodes or writes the bytes. For a device that records
    /// allocations to plan a footprint and executes nothing. The checks that need the bytes (a non-finite
    /// packed-F16 element) are the executing upload's; the dtype and lane checks run in both modes.
    SizeOnly,
}

/// One backend's mechanism below the executor contract (dexec 3.1). Every method is a scoped
/// transaction's primitive; the engine (`crate::Engine`) owns the transaction itself: it calls
/// [`Device::abort`] on any failure of `begin`/`dispatch`/`copy`/`finish`, exactly once, and never
/// retries or falls back (core review CR30).
pub trait Device {
    /// Owning buffer handle. Dropping it frees the allocation.
    type Buffer: 'static;
    /// A loaded kernel (wgpu pipeline source, HSA code object, CUfunction).
    type Kernel: 'static;
    /// A recorded step: replayable without re-walking the program. A recording owns what it addresses:
    /// the code and every buffer a recorded dispatch binds stay alive until the recording drops and
    /// any batch it enqueued completes, whatever the caller does with its own handles.
    type Recording: 'static;
    /// The device's failure type; the engine wraps it into [`crate::DeviceError`].
    type Error: std::error::Error + Send + Sync + 'static;

    /// The name of the runtime this device runs on, as an error and a log line label it (`wgpu`, `vulkan`,
    /// `rocm`, `ptx`): the device states it, because two runtimes can execute one planner target (wgpu and raw
    /// Vulkan both lower to SPIR-V), so no target determines it.
    fn backend_name(&self) -> &'static str;

    /// The compile target this device executes.
    fn target(&self) -> Target;

    /// How a binary forms a group of devices of this kind: how one opens by ordinal, and the kind's
    /// collectives, which a group is admitted by. `Some` only for a kind with [`Collectives`] (a
    /// [`GroupSupport`] cannot be built for any other); `None`, the default, for one a group opens none of
    /// and refuses with [`poot_graph_plan::Capability::PeerCopy`]. It is asked of the kind, not of an open
    /// device, so a refusal opens nothing.
    fn group_support() -> Option<GroupSupport<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// The collectives of this kind, which a [`crate::Coordinator`] copies between two of its devices
    /// with: `Some` only for a kind with [`Collectives`] ([`Peering::collectives`]). The default is the
    /// kind's [`Self::group_support`]'s; a kind with collectives that no binary opens by ordinal (a
    /// recording or a fake device) states them here.
    fn peering() -> Option<Peering<Self>>
    where
        Self: Sized,
    {
        Self::group_support().map(|support| support.peering())
    }

    /// Which memory this device allocates from and how it shares it (POOT-1273): the domain its runtime reads
    /// from the memory it allocates, the mechanisms it can share through and what staging costs. Required: a
    /// device states it from its runtime's query, never from its backend name.
    fn memory_topology(&self) -> MemoryTopology;

    /// An owned handle to the whole allocation of `buffer`, through `mechanism`. A mechanism
    /// [`Self::memory_topology`] declares in `share.export` succeeds; any other is
    /// [`ShareError::Unsupported`], which is all the default answers, so a device that declares none needs
    /// no code. The handle owns the allocation: it outlives `buffer`.
    ///
    /// A host write ([`Self::write_with`]) to an exported or imported buffer returns with the bytes visible
    /// to the other devices of the memory from their next [`Self::acquire`].
    fn export(
        &mut self,
        buffer: &Self::Buffer,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        let _ = buffer;
        Err(ShareError::Unsupported(mechanism))
    }

    /// A buffer of `elems` native elements of `storage` over the allocation `memory` names, which another
    /// device exported. The buffer owns a handle of its own, never a borrow of `memory`, and every
    /// recording that binds it keeps that handle (ADR-0112 decision 8). It allocates nothing, so it adds
    /// nothing to [`Self::memory`]: the exporter counts the allocation once. A mechanism
    /// [`Self::memory_topology`] does not declare in `share.import` is [`ShareError::Unsupported`], which
    /// is all the default answers; a handle with no memory behind it ([`SharedMemory::Recorded`]) is
    /// [`ShareError::NoMemory`] to a device that executes.
    fn import(
        &mut self,
        memory: &SharedMemory,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, ShareError> {
        let _ = (storage, elems);
        Err(ShareError::Unsupported(memory.mechanism()))
    }

    /// Record, into the open recording after its last write to the shared buffer `buffer`, what makes
    /// those writes visible to the other devices of the memory. The engine records it in every recording
    /// that writes a shared buffer. The default records nothing, which is right for coherent memory; a
    /// device whose shared memory is not coherent overrides it.
    fn publish(&mut self, buffer: &Self::Buffer) -> Result<(), Self::Error> {
        let _ = buffer;
        Ok(())
    }

    /// Record, into the open recording before its first access to the shared buffer `buffer`, what makes
    /// the writes other devices of the memory published visible to this one. The engine records it at the
    /// start of every recording that binds a shared buffer, and the recording keeps the buffer's handle. A
    /// device whose runtime hands the buffer back to the other devices does so as that recording ends,
    /// whether it wrote the buffer or not. The default records nothing, as for [`Self::publish`].
    fn acquire(&mut self, buffer: &Self::Buffer) -> Result<(), Self::Error> {
        let _ = buffer;
        Ok(())
    }

    /// What this device does with weight bytes. Every executing device takes them; only a recording-only
    /// planning device sizes them.
    fn weight_upload(&self) -> WeightUpload {
        WeightUpload::Bytes
    }

    /// Whether this device's memory is the host's RAM (an APU): a weight uploaded to it takes memory the
    /// page cache of the checkpoint it was read from also holds, so the engine asks the kernel to drop
    /// each range of the file once it is staged. A discrete device keeps the cache for the next load.
    fn unified_memory(&self) -> bool {
        false
    }

    /// How this device compiles the regions of a program whose artifacts are regions (an NPU). `None` for a
    /// device that runs per-equation kernels: the engine then refuses a region program as a typed load error.
    /// It is shared: a capacity planner's stand-in for this device compiles its regions with it
    /// ([`crate::Executor::region_loader`]), so a region the device's loader refuses is refused in planning.
    fn region_loader(&self) -> Option<&Rc<dyn RegionLoader>> {
        None
    }

    /// The compiler this device asks what a kernel allocates (POOT-1505): a device whose runtime can compile a kernel
    /// it is handed and read its registers returns it, and the engine plans its programs with the verdicts, lowering
    /// each candidate's probe itself. `None` (the default) plans with the register model alone.
    fn kernel_registers(&self) -> Option<std::sync::Arc<dyn crate::KernelRegisters>> {
        None
    }

    /// Live/peak bytes and allocation count by role, read from this device's own runtime counters
    /// (Card 547a: `Engine::stats().memory` reads this, not an engine-side tally over its own
    /// bookkeeping, so cross-backend equality is not equal by construction).
    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)>;

    /// Device memory this process could still allocate right now, in bytes, read from the runtime when
    /// asked (not cached from open). `None` where the runtime cannot say or the query failed: a
    /// consumer treats that as an unknown budget, never as unlimited. The default is `None`, so a
    /// device that cannot observe its memory says so by not overriding it.
    fn free_memory_bytes(&self) -> Option<u64> {
        None
    }

    /// What admission over several devices holds this device's memory to. The default is the target's
    /// measured budget; a device that owns no memory says it only records.
    fn memory_bound(&self) -> MemoryBound {
        MemoryBound::Budget(self.target().memory_budget_bytes())
    }

    /// What the host of this device could still allocate now, in bytes, read when asked: what admission
    /// holds everything new in the host's memory against, whichever devices put it there. The default
    /// reads this process's host ([`poot_runtime_common::host_memory::available_bytes`]); `None` is
    /// unknown, which admission refuses.
    fn host_free_memory_bytes(&self) -> Option<u64> {
        poot_runtime_common::host_memory::available_bytes()
    }

    /// The adapter and driver this device runs on, read from its runtime. `None` where the runtime cannot say,
    /// which a consumer treats as unknown, never as a default adapter. The default is `None`, so a device that
    /// cannot observe its identity says so by not overriding it.
    fn identity(&self) -> Option<DeviceIdentity> {
        None
    }

    /// How this device implements [`Self::copy`]: a native buffer copy, or the engine's [`CopyKernel`] for a
    /// device whose recording has no buffer-copy command (ROCm: HSA's copy engine is a queue of its own, not a
    /// packet of the dispatch stream). Required, so a device states its mechanism; a kernel-copying device
    /// hands back the [`CopyKernelSink`] that receives the kernel. The engine compiles the kernel for the
    /// device's target through the same cache as every plan kernel and loads it once, before the first
    /// `copy`; a device that copies natively never sees one.
    fn copy_mechanism(&mut self) -> CopyMechanism<'_, Self::Error>;

    /// A zero-filled buffer holding `elems` native elements of `storage`.
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error>;

    /// [`Self::allocate`] for the buffer the engine calls `name` (a weight's const name, a state's name, an
    /// arena slot's position). The name is for diagnostics only: a device that records or reports its
    /// allocations (a planning device, a budget refusal) keeps it, every other device allocates as
    /// `allocate` does.
    fn allocate_named(
        &mut self,
        name: &str,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error> {
        let _ = name;
        self.allocate(role, storage, elems)
    }

    /// `buffer`'s bytes typed as `storage` (POOT-1450): a handle sharing `buffer`'s allocation (nothing is
    /// allocated or counted in [`Self::memory`]) whose storage and capacity are the view's, so every check
    /// the device runs on a bound handle (a dispatch's element schema, [`Self::buffer_elems`], a transfer)
    /// reads the view. A typed buffer admits only its own storage; an untyped arena slot any device-encoded
    /// storage in whole elements: [`BufferStorage::view_elems`], the one rule every device applies to its
    /// own record of the buffer. The engine binds every arena value through one.
    ///
    /// # Errors
    ///
    /// The device's error for a view [`BufferStorage::view_elems`] refuses.
    fn view(
        &self,
        buffer: &Self::Buffer,
        storage: BufferStorage,
    ) -> Result<Self::Buffer, Self::Error>;

    /// The number of native elements `buffer` holds: its allocated capacity, in units of the element kind it
    /// was allocated with, or of a view's storage (what [`Arg::elems`] counts). The engine refuses a dispatch whose asserted
    /// length exceeds it before any device sees the dispatch ([`crate::DispatchError::ArgExceedsBuffer`]),
    /// so a kernel may trust the lengths it is handed.
    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize;

    /// Load one compiled kernel. `key` is the plan's content key (kernel caches and labels use it).
    fn load_kernel(
        &mut self,
        key: &str,
        kernel: CompiledKernel,
    ) -> Result<Self::Kernel, Self::Error>;

    /// Start a step's recording transaction: opens a recording that `finish` closes and `replay`
    /// later submits.
    fn begin(&mut self) -> Result<(), Self::Error>;
    /// Record one kernel launch into the open recording, ordered after every earlier call of this step.
    fn dispatch(&mut self, dispatch: DeviceDispatch<'_, Self>) -> Result<(), Self::Error>;
    /// Copy every byte of `dst` from `src`, starting `src_offset` bytes into it, ordered after every earlier call
    /// of this step: bytes of any length, whatever the element kind of either buffer. `src` holds at least
    /// `src_offset` plus `dst`'s byte length, and `src_offset` is a multiple of four; anything else is a device
    /// error. This is the one state-commit primitive: a native buffer copy, or the engine's kernel where
    /// [`Self::copy_mechanism`] says the runtime has none.
    fn copy(
        &mut self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &Self::Buffer,
    ) -> Result<(), Self::Error>;
    /// End a step, returning the recording `replay` later submits. Nothing has run on the device yet.
    fn finish(&mut self) -> Result<Self::Recording, Self::Error>;
    /// Start a step's replays: called once per step, before the first of its (one per stage)
    /// [`Self::replay`] calls. A backend resets whatever it accumulates per step here (device-timing
    /// records), so a step that failed before `device_time` drained them cannot leak into this one
    /// and the replays of a multi-stage step accumulate instead of overwriting each other.
    fn begin_step(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Submit one recording. A step replays one recording per stage, in stage order, between one
    /// [`Self::begin_step`] and one [`Self::synchronize`].
    ///
    /// # Host cost
    ///
    /// A replay submits what record built. Everything that can refuse a dispatch for what it is (its launch
    /// kind, element schema, geometry or binding) is decided in [`Self::dispatch`], [`Self::copy`] and
    /// [`Self::finish`], so a replay re-validates no dispatch. The objects a dispatch is made of (pipeline,
    /// binding set, kernarg, packet, graph node, run object) are built there too.
    ///
    /// What a replay may still cost the host:
    ///
    /// - per dispatch, only the work the backend cannot keep from one replay to the next: nothing (one graph
    ///   launch, a prerecorded command buffer or packet block), one encode (an API that cannot resubmit a command
    ///   buffer), resetting the error word of a kernel that can trap, or, for a device that runs each dispatch
    ///   synchronously over staging memory of its own (XDNA), copying and cache-syncing its tensors plus one
    ///   command submission and completion wait per dispatch;
    /// - per submission, what a submission uses up: a command buffer and its encoder, a completion signal;
    /// - on a device opened to measure device time ([`Self::measures_device_time`]), the timing objects it
    ///   cannot reuse, which may be one per dispatch (a completion signal per packet) or sized by the dispatches
    ///   (a timestamp query set and its read-back buffers). A device without device timing creates no object
    ///   per dispatch at a replay.
    ///
    /// A replay can fail on the state of the device (lost, poisoned, a queue that stays full), on how a launch
    /// it waits for ends (a failed run, a missed deadline, a kernel trap), and on data a device checks around
    /// the launch (an Intel NPU with a narrowing contract reads the inputs and results of each replay and
    /// refuses a value outside the contract's range). It never fails on what a dispatch is.
    ///
    /// The engine measures each call and publishes the host microseconds per replay
    /// ([`poot_profile::ReplayTiming`]), which [`Self::blocked_time`] lets it separate from the waits.
    fn replay(&mut self, recording: &Self::Recording) -> Result<(), Self::Error>;

    /// A monotonic total of the host time this device has spent blocked in waits it issued itself: a watchdog
    /// window or a fence inside a replay, a queue that was full, the run of a device that executes
    /// synchronously. The engine reads it before and after each [`Self::replay`] and takes the difference out
    /// of the call's wall, so only that difference means anything. A device whose replay waits on nothing
    /// returns a total that a replay leaves unchanged. `None`, the default, for a device that cannot tell its
    /// waits from its own work: the profile then reports no host cost per replay, never a wall that holds the
    /// device's run. A device that can tell for some replays and not for others answers `None` around those it
    /// cannot, and the engine counts each of them unseparated.
    ///
    /// A wait inside a driver call that the driver does not report is no wait the device can count, and a device
    /// adds no wait of its own to forestall it. Where its driver may have held a call on a full queue, the device
    /// states no figure (PTX: `None` while more than `poot_ptx_runtime::QUEUED_PLACE_BOUND` places of the driver's launch
    /// queue are counted since the last synchronize).
    fn blocked_time(&self) -> Option<Duration> {
        None
    }

    /// Whether this device was opened to measure device time, and can: [`Self::device_time`] then reports
    /// `Measured` for the steps it can time. The engine asks it once, and refuses
    /// [`crate::TimingOptions::Detailed`] over a device that answers `false`, so detail nobody measures is an
    /// error at open and not a profile of `Unknown`. The default is `false`.
    fn measures_device_time(&self) -> bool {
        false
    }

    /// Overwrite `len` bytes of `dst` from byte `offset`, ordered before the next submitted step. A
    /// range outside `dst` is a device error. The device hands out host memory it can transfer from:
    /// `fill(range, out)` is called with consecutive, non-overlapping destination ranges covering
    /// `offset..offset + len` in ascending order, with `out.len() == range.len()`, and must write
    /// every byte of `out`. The device bounds its staging memory: it may wait for an earlier chunk's
    /// transfer before the next call, and `fill` has returned for a range before that range's
    /// transfer starts. A device that writes whole words (wgpu) takes a non-zero `offset` in multiples
    /// of four and zero-pads a trailing partial word.
    ///
    /// This is the one way bytes reach a buffer. A caller that holds its bytes already uses [`write_slice`],
    /// the one named helper over this method (a free function, not a second trait method: no device
    /// implements it), which passes a `fill` that copies them. A weight's encoder instead writes each chunk
    /// straight into the device's staging, so no host copy of the weight exists beyond the staging itself
    /// (dmap.md section 6).
    fn write_with(
        &mut self,
        dst: &Self::Buffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(Range<usize>, &mut [u8]),
    ) -> Result<(), Self::Error>;
    /// Read all of `src` into `out` after every submitted step finishes.
    fn read(&mut self, src: &Self::Buffer, out: &mut [u8]) -> Result<(), Self::Error>;
    /// Wait for the submitted work and raise any staged kernel-assert fault (Card 531c).
    fn synchronize(&mut self) -> Result<(), Self::Error>;
    /// The device time of the last synchronized step; [`DeviceTime::Unknown`] when the device does not
    /// measure ([`Self::measures_device_time`]) or could not time this step.
    fn device_time(&self) -> DeviceTime;

    /// Abort a scoped transaction after an unsuccessful `begin`/`dispatch`/`copy`/`finish`: publish no
    /// partial recording, and leave the attempted recording in no open state. Safely handles a
    /// partially begun or finished recording; if cleanup cannot establish a reusable state, this
    /// implementation poisons the device internally and `Engine` reports it as such (core review
    /// CR30). Called by `Engine` exactly once per failed transaction, never speculatively.
    fn abort(&mut self) -> Result<(), Self::Error>;

    /// `(kernel, code)` when `error` (from [`Self::synchronize`]) is a staged Card 531c kernel-assert
    /// fault, so `Engine::step` can surface it as [`crate::ExecError::Fault`] - a program result, not
    /// a device-level failure - instead of the generic device-error wrap every other
    /// backend error gets. `None` (the default) for a backend with no fault classification yet.
    fn classify_fault(&self, _error: &Self::Error) -> Option<(String, u32)> {
        None
    }

    /// Driver-reported cooperative-launch capability (POOT-1070, spec POOT-1069): read directly
    /// from the device's target capabilities (`DeviceCaps::cooperative_launch`), never from
    /// backend-name guesses. NPUs and backends without a co-residency guarantee report
    /// [`CooperativeLaunch::Unsupported`].
    fn cooperative_launch(&self) -> CooperativeLaunch {
        match self.target() {
            Target::Gpu { caps, .. } => caps.cooperative_launch,
            Target::Npu(_) => CooperativeLaunch::Unsupported,
        }
    }

    /// Query the driver-witnessed co-resident grid limit for launching `kernel` with `workgroup`
    /// threads per workgroup (POOT-1070, spec POOT-1069). Returns [`CooperativeError::Unsupported`]
    /// on any device whose driver does not guarantee cooperative co-residency (the default, for
    /// wgpu, Vulkan, NPUs, and devices without cooperative queues/launch).
    fn cooperative_grid_limit(
        &self,
        kernel: &Self::Kernel,
        workgroup: [u32; 3],
    ) -> Result<CooperativeGridLimit, CooperativeError> {
        let _ = (kernel, workgroup);
        Err(CooperativeError::Unsupported {
            backend: self.backend_name(),
        })
    }

    /// Launch `dispatch` cooperatively and wait for completion (POOT-1070, spec POOT-1069).
    /// Checks the driver's co-residency witness before launching and refuses with a typed
    /// [`CooperativeError`] whenever co-residency cannot be guaranteed, so a spin-wait on a
    /// non-resident workgroup is refused rather than hung. Refuses with
    /// [`CooperativeError::Unsupported`] on any device without driver cooperative-launch support.
    fn dispatch_cooperative(
        &mut self,
        dispatch: CooperativeDispatch<'_, Self>,
    ) -> Result<(), CooperativeError> {
        let _ = dispatch;
        Err(CooperativeError::Unsupported {
            backend: self.backend_name(),
        })
    }
}

/// Write host `bytes` that are already in hand to `dst` from byte `offset`: [`Device::write_with`] with a
/// `fill` that copies them. A slot, a state reset, a computed constant and a test fixture have their bytes
/// before the device asks for them; a weight's encoder writes into the device's staging directly instead.
pub fn write_slice<D: Device>(
    device: &mut D,
    dst: &D::Buffer,
    offset: usize,
    bytes: &[u8],
) -> Result<(), D::Error> {
    device.write_with(dst, offset, bytes.len(), &mut |range, out| {
        out.copy_from_slice(&bytes[range.start - offset..range.end - offset]);
    })
}

/// The native objects a device created and the replays it issued: what a warm replay must leave
/// unchanged. Counted by the device's runtime, never by the engine over its own bookkeeping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeCounters {
    /// Replayable native graphs instantiated from a recording.
    pub graph_instantiations: u64,
    /// Native graph launches.
    pub graph_launches: u64,
    /// Cross-device ordering events created.
    pub events: u64,
    /// Kernel modules loaded.
    pub modules: u64,
    /// Peer copies recorded.
    pub peer_copies: u64,
}

/// A conservative byte bound for each native object a recording session creates beyond the buffers the
/// engine allocates. A driver does not report the size of a graph or an event, so the device states the
/// bound its admission may rely on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SupportBound {
    /// One replayable native graph.
    pub graph_bytes: u64,
    /// One cross-device ordering event.
    pub event_bytes: u64,
}

/// What a device kind adds to copy to its own kind: peer copies recorded into the same recording as its
/// dispatches, and ordering events between devices. Only a backend that can do both implements it, and
/// says so from [`Device::peering`] (through [`Device::group_support`] for one a binary opens as a
/// group). A [`crate::Coordinator`] runs a [`Route::Peer`](poot_graph_plan::multi_device::Route::Peer)
/// transfer only between two devices of one such kind; every other route goes through memory it owns.
///
/// There is one recording model: a stage is one `begin`, its dispatches, any peer copy of its exported
/// values, and one `finish`; its recording is replayed with [`Device::replay`] like any other. Ordering
/// between devices is by event, at replay: the coordinator records a stage's event on its device right
/// after replaying the stage, and makes the consumer's device wait for it right before replaying the
/// consumer, so every wait names the record the host enqueued for the same step.
pub trait Collectives: Device {
    /// A cross-device ordering point: recorded by the device that created it, waited for by another.
    type Event: 'static;

    /// The native objects this device created and the replays it issued, counted by its runtime.
    fn native_counters(&self) -> NativeCounters;

    /// The conservative byte bound this device states for each native object a recording session creates.
    fn support_bound(&self) -> SupportBound;

    /// Admit the directed peer route from this device to `peer`, outside any recording: the runtime's own
    /// check and enabling of the copy. A pair it cannot copy between directly is an error: the program
    /// planned a peer route there, and no other route is substituted for it.
    fn open_route(&mut self, peer: &Self) -> Result<(), Self::Error>;

    /// A new event owned by this device. Outside any recording.
    fn create_event(&mut self) -> Result<Self::Event, Self::Error>;

    /// Record `event` now, outside any recording: it completes when everything this device has been
    /// handed so far (the recording just replayed) has.
    fn record_event(&mut self, event: &Self::Event) -> Result<(), Self::Error>;

    /// Make this device wait, from this call on, for the record of `event` the host enqueued before
    /// it: the next replay does not start until that record completes. Outside any recording.
    fn wait_event(&mut self, event: &Self::Event) -> Result<(), Self::Error>;

    /// Copy the first `bytes` bytes of `src` (this device's) into `dst` (a peer's, on a route
    /// [`Self::open_route`] admitted), recorded into the open recording after everything it holds so
    /// far.
    fn peer_copy(
        &mut self,
        src: &Self::Buffer,
        dst: &Self::Buffer,
        bytes: usize,
    ) -> Result<(), Self::Error>;
}

/// [`Collectives::create_event`] with the event's type erased.
type CreateEvent<D> = fn(&mut D) -> Result<Box<dyn Any>, <D as Device>::Error>;

/// [`Collectives::peer_copy`].
type PeerCopy<D> = fn(
    &mut D,
    &<D as Device>::Buffer,
    &<D as Device>::Buffer,
    usize,
) -> Result<(), <D as Device>::Error>;

/// The [`Collectives`] of the kind `D` as a value a caller that knows only [`Device`] holds, with its
/// events type-erased. [`Self::collectives`] is the only constructor, so a value exists only for a kind
/// with collectives.
pub struct Peering<D: Device + ?Sized> {
    pub(crate) native_counters: fn(&D) -> NativeCounters,
    pub(crate) support_bound: fn(&D) -> SupportBound,
    pub(crate) open_route: fn(&mut D, &D) -> Result<(), D::Error>,
    pub(crate) create_event: CreateEvent<D>,
    pub(crate) record_event: fn(&mut D, &dyn Any) -> Result<(), D::Error>,
    pub(crate) wait_event: fn(&mut D, &dyn Any) -> Result<(), D::Error>,
    pub(crate) peer_copy: PeerCopy<D>,
}

impl<D: Device + ?Sized> Clone for Peering<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device + ?Sized> Copy for Peering<D> {}

/// The event of kind `D` behind `event`, which `D` created.
fn event_of<D: Collectives>(event: &dyn Any) -> &D::Event {
    event
        .downcast_ref()
        .expect("a coordinator hands a device only events of the device's own kind")
}

impl<D: Collectives> Peering<D> {
    /// The collectives of `D`.
    pub fn collectives() -> Self {
        Self {
            native_counters: D::native_counters,
            support_bound: D::support_bound,
            open_route: D::open_route,
            create_event: |device| Ok(Box::new(device.create_event()?)),
            record_event: |device, event| device.record_event(event_of::<D>(event)),
            wait_event: |device, event| device.wait_event(event_of::<D>(event)),
            peer_copy: D::peer_copy,
        }
    }
}

#[cfg(test)]
mod flush_policy_tests {
    use super::*;
    use poot_target::DeviceCaps;

    /// SC-004: the policy exists exactly where the device has a watchdog budget. Mutation: return
    /// `Some(Self::WATCHDOG)` unconditionally; the budget-less rows fail on `None`.
    #[test]
    fn a_device_has_a_flush_policy_exactly_when_it_has_a_watchdog_budget() {
        assert!(FlushPolicy::of(&poot_test_util::device_caps::wgpu_rdna3_igpu()).is_some());
        assert_eq!(FlushPolicy::of(&DeviceCaps::rocm_default()), None);
        assert_eq!(FlushPolicy::of(&DeviceCaps::ptx_default()), None);
        let unbudgeted = DeviceCaps {
            watchdog_budget: None,
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        };
        assert_eq!(FlushPolicy::of(&unbudgeted), None);
    }

    /// A run is cut at the dispatch bound and at the work bound, never when empty, and a single heavy
    /// dispatch still goes out alone. Mutation: compare the dispatch count with `>` instead of `>=`; the first
    /// row (1024 dispatches held) stops cutting.
    #[test]
    fn a_run_is_cut_at_either_bound_and_never_when_empty() {
        let policy = FlushPolicy::WATCHDOG;
        assert!(policy.must_cut(1024, 0, 1), "1024 dispatches are held");
        assert!(!policy.must_cut(1023, 0, 1));
        assert!(policy.must_cut(1, 3_000_000, 3_000_000), "6M exceeds 4M");
        assert!(
            !policy.must_cut(1, 3_000_000, 1_000_000),
            "4M is within the bound"
        );
        assert!(
            !policy.must_cut(0, 0, 9_000_000),
            "an empty run takes the heavy dispatch alone"
        );
    }

    /// POOT-1070: `CooperativeGridLimit::admits` admits grids up to `max_blocks`, refuses zero
    /// axes with `InvalidGeometry`, and refuses any grid beyond `max_blocks` (or zero witnessed
    /// capacity) with `ExceedsCoResidency`. Mutation: replace `>` with `>=` or drop the
    /// `requested_blocks > u64::from(self.max_blocks)` check; either the exact-limit row fails or
    /// the over-resident `max_blocks + 1` row is admitted.
    #[test]
    fn cooperative_grid_limit_refuses_zero_and_over_resident_grids() {
        let limit = CooperativeGridLimit::new(40, 2);
        assert_eq!(limit.max_blocks, 80);
        assert_eq!(limit.to_string(), "80 blocks (40 CUs * 2 blocks/CU)");
        assert_eq!(limit.admits([80, 1, 1], [64, 1, 1]).unwrap(), 80);
        assert_eq!(limit.admits([10, 4, 2], [32, 1, 1]).unwrap(), 80);

        assert!(matches!(
            limit.admits([81, 1, 1], [64, 1, 1]),
            Err(CooperativeError::ExceedsCoResidency {
                requested_blocks: 81,
                max_blocks: 80,
                compute_units: 40,
                blocks_per_cu: 2,
            })
        ));
        assert!(matches!(
            limit.admits([0, 1, 1], [64, 1, 1]),
            Err(CooperativeError::InvalidGeometry {
                grid: [0, 1, 1],
                workgroup: [64, 1, 1],
            })
        ));
        assert!(matches!(
            limit.admits([1, 1, 1], [64, 0, 1]),
            Err(CooperativeError::InvalidGeometry {
                grid: [1, 1, 1],
                workgroup: [64, 0, 1],
            })
        ));
        let zero_cu = CooperativeGridLimit::new(0, 2);
        assert!(matches!(
            zero_cu.admits([1, 1, 1], [64, 1, 1]),
            Err(CooperativeError::ExceedsCoResidency { max_blocks: 0, .. })
        ));
        let zero_blocks = CooperativeGridLimit::new(40, 0);
        assert!(matches!(
            zero_blocks.admits([1, 1, 1], [64, 1, 1]),
            Err(CooperativeError::ExceedsCoResidency { max_blocks: 0, .. })
        ));
    }

    /// POOT-1070: default `Device` cooperative methods derive `cooperative_launch` from `target()`
    /// and refuse `cooperative_grid_limit` and `dispatch_cooperative` with
    /// `CooperativeError::Unsupported` naming the device's backend. Mutation: return `Ok` or
    /// `CooperativeLaunch::Supported` by default; these assertions go red.
    #[test]
    fn default_device_reports_target_cooperative_caps_and_refuses_dispatch() {
        struct StubDevice {
            caps: DeviceCaps,
        }
        #[derive(Debug, thiserror::Error)]
        #[error("stub")]
        struct StubErr;
        impl Device for StubDevice {
            type Buffer = ();
            type Kernel = ();
            type Recording = ();
            type Error = StubErr;
            fn backend_name(&self) -> &'static str {
                "stub"
            }
            fn target(&self) -> Target {
                Target::Gpu {
                    backend: poot_target::Backend::SpirvVulkan,
                    caps: self.caps,
                }
            }
            fn memory_topology(&self) -> MemoryTopology {
                poot_runtime_common::host_memory::memory_topology(poot_target::MemoryDomain::Local)
            }
            fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
                Vec::new()
            }
            fn copy_mechanism(&mut self) -> CopyMechanism<'_, Self::Error> {
                CopyMechanism::Native
            }
            fn allocate(
                &mut self,
                _: BufferRole,
                _: BufferStorage,
                _: usize,
            ) -> Result<(), StubErr> {
                Ok(())
            }
            fn view(&self, _: &(), _: BufferStorage) -> Result<(), StubErr> {
                Ok(())
            }
            fn buffer_elems(&self, _: &()) -> usize {
                0
            }
            fn load_kernel(&mut self, _: &str, _: CompiledKernel) -> Result<(), StubErr> {
                Ok(())
            }
            fn begin(&mut self) -> Result<(), StubErr> {
                Ok(())
            }
            fn dispatch(&mut self, _: DeviceDispatch<'_, Self>) -> Result<(), StubErr> {
                Ok(())
            }
            fn copy(&mut self, _: &(), _: u64, _: &()) -> Result<(), StubErr> {
                Ok(())
            }
            fn finish(&mut self) -> Result<(), StubErr> {
                Ok(())
            }
            fn replay(&mut self, _: &()) -> Result<(), StubErr> {
                Ok(())
            }
            fn write_with(
                &mut self,
                _: &(),
                _: usize,
                _: usize,
                _: &mut dyn FnMut(Range<usize>, &mut [u8]),
            ) -> Result<(), StubErr> {
                Ok(())
            }
            fn read(&mut self, _: &(), _: &mut [u8]) -> Result<(), StubErr> {
                Ok(())
            }
            fn synchronize(&mut self) -> Result<(), StubErr> {
                Ok(())
            }
            fn device_time(&self) -> DeviceTime {
                DeviceTime::Unknown
            }
            fn abort(&mut self) -> Result<(), StubErr> {
                Ok(())
            }
        }

        let mut dev = StubDevice {
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        assert_eq!(dev.cooperative_launch(), CooperativeLaunch::Unsupported);
        assert!(matches!(
            dev.cooperative_grid_limit(&(), [64, 1, 1]),
            Err(CooperativeError::Unsupported { backend: "stub" })
        ));
        assert!(matches!(
            dev.dispatch_cooperative(CooperativeDispatch {
                kernel: &(),
                inputs: &[],
                output: Arg {
                    buffer: &(),
                    offset: 0,
                    elems: 0,
                },
                grid: [1, 1, 1],
                workgroup: [64, 1, 1],
            }),
            Err(CooperativeError::Unsupported { backend: "stub" })
        ));
    }
}
