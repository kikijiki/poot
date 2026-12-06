//! [`XdnaDevice`]: the `poot_executor::Device` of the AMD XDNA2 NPU over XRT.
//!
//! There is one engine over every backend, so this is a thin mechanism below the executor contract: it
//! allocates host-mapped buffer objects, validates and registers linked artifacts without consuming hardware
//! context slots, manages a bounded 16-slot table of resident `xrt::hw_context` handles with schedule-aware
//! (Belady next-use) eviction over recorded dispatches, and replays a recording by running each kernel once
//! and waiting for it. It recognizes no graph and links nothing: the compiler (`poot-codegen`'s
//! `compile_aie`) produced the artifact, the planner admitted the shape, and the engine's AIE arm checked the
//! artifact against [`AieCaps`] before this device was handed it.
//!
//! # Regions, resident contexts and arenas
//!
//! A loaded kernel is a region: many planned equations in one registered xclbin, executed inside one of at
//! most 16 simultaneously resident `xrt::hw_context` slots. The firmware binds a fixed handful of host
//! buffers whatever the region's tensor count, so the artifact's shape ABI lays the region's tensors out in a
//! few host arenas, each tensor at a fixed offset the instruction stream addresses. A dispatch names one
//! buffer per tensor, in the ABI's binding order, the last of which is written. Because replay is strictly
//! synchronous, one recording shares a single set of staging arenas (and a single cached `xrt::run` while its
//! context is resident) across all dispatches of the same kernel. A run gathers the tensors the region reads
//! into its read arenas, runs the stream once, and scatters the tensors the region writes back to the buffers
//! the dispatch named. Values only the region's own equations read never reach a buffer at all.
//!
//! What this device checks on its own, before any XRT work, are the things only it can see: the kernel is
//! an AIE artifact for this target, the xclbin's declared interface is the one the link driver builds, and
//! each dispatch's launch, invocation and buffers are the kernel's. Each is a typed [`XdnaError`].
//!
//! Completion is synchronous: [`Device::replay`] runs every dispatch of the recording and returns when the
//! last one completed (or failed), so [`Device::synchronize`] has nothing in flight. Any failed run poisons
//! the device (a hardware context that timed out is not known to be idle) and keeps the failed run's
//! buffers and arenas alive, charged, until the device itself is dropped.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::fd::AsFd;
use std::rc::{Rc, Weak};
use std::time::Duration;

use poot_codegen::{CompiledKernel, KernelCode};
use poot_executor::{
    Arg, Device, DeviceDispatch, DeviceTime, LaunchKind, RegionLoader, ShareError, SharedMemory,
};
use poot_graph_plan::{NpuTarget, Target};
use poot_npu_artifacts::{AieContractionChunks, AieInvocation, AieLinkedArtifact};
use poot_runtime_common::link_calibration::{
    CALIBRATION_TIMEOUT, LARGE_TRANSFER_BYTES, median_time, staging_cost,
};
use poot_runtime_common::{AllocGuard, BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::ArgAccess;
use poot_target::aie::RegionLimits;
use poot_target::{
    AieCaps, AieElement, AieTargetId, BufferStorage, LinkCalibration, MemoryDomain, MemoryTopology,
    Queried, ShareMechanism, StepWidths, TargetId,
};

use crate::aie_compile::CORE_STACK_BYTES;
use crate::region_loader::AieRegionLoader;
use crate::xdna_contexts::{ContextTable, MAX_RESIDENT_HW_CONTEXTS, ScheduleIndex};
use crate::xrt::{
    XrtActiveContext, XrtBo, XrtDevice, XrtError, XrtRegisteredKernel, XrtRun, XrtWaitProbe,
};

type XdnaContextTable = ContextTable<XrtActiveContext, XrtRun>;

/// The data buffer arguments of the kernel the IRON link driver builds: the NPU firmware's dispatch ABI is
/// `opcode, instruction buffer, instruction length, bo0 .. bo4`. Checked against the xclbin's declared
/// arguments on every load, so an xclbin of another interface is refused rather than run.
pub const HOST_BINDINGS: u32 = 5;

/// Arguments before the data buffers: the opcode, the instruction buffer and its length.
const LEADING_ARGS: u32 = 3;

/// How a device is opened. Typed configuration, never an environment variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XdnaConfig {
    /// How long one kernel run may take, from its start, before it is a failure. An AIE invocation is a finite
    /// stream; a run not seen complete in this time is a hung context, and the device is poisoned. The kernel
    /// driver ends a command on its own after about 2 s, so a longer time here does not let a run go on
    /// longer. A shorter one lowers the work the device's plans may put in one run.
    pub run_timeout: Duration,
    /// The step widths the operator configured this device for: the device prepares a model step of one of these
    /// widths and refuses any other before any lowering or linking. A set is the operator's, never a constant of
    /// the crate.
    pub step_widths: StepWidths,
}

impl Default for XdnaConfig {
    fn default() -> Self {
        Self {
            run_timeout: Duration::from_secs(5),
            step_widths: StepWidths::NONE,
        }
    }
}

/// Bytes of data memory one AIE2p compute tile has for the FIFO buffers and scratch of its core. See
/// [`XdnaDevice::open`] for how this figure is pinned.
const TILE_LOCAL_BYTES: u32 = 64 * 1024 - CORE_STACK_BYTES;

/// The largest instruction stream the device accepts, in bytes. See [`XdnaDevice::open`].
const INSTRUCTION_BYTES: u64 = 1 << 20;

/// What one region artifact may hold on this device. Measured with `aiecc` on this XDNA2 NPU (2026-10-17):
/// a chain of 32 tiles links and 33 is refused at placement ("no spare compute tile"); 16 host-to-array
/// streams link and the 17th is refused ("total ShimNOCTile DMA budget"), and the same for array-to-host;
/// a tile with two input streams links and one with three is refused ("pin this LTO to a tile with more
/// spare DMA capacity"). The hardware rows `a_region_at_every_declared_limit_links_and_one_past_is_refused`
/// pin these constants to that boundary. The shim transfer bounds were measured the same way (2026-11-28),
/// on the loops as the driver passes them. A transfer of three loops that is not one run of consecutive
/// elements is refused when either inner loop is 1024 elements or more ("Buffer descriptor length does not
/// match", or more descriptors than the shim holds), even if the two continue one another; 1023 links, and
/// the outermost loop links at 65536 and at 2^20. Of two loops the outer links at 2^17; the inner links up to
/// 2047 and not at 2048, because `aiecc` splits some longer ones, which `validate_shim_transfer` does not
/// rely on. One run of consecutive elements links whatever its loops are. A stride of 2^20 links and a larger
/// one is refused ("exceeds the [1:1048576] range"). Four loops were measured on 2026-12-01 over blocked
/// windows, comparing what the core received: with the outermost loop run up to 64 times every element
/// arrives; run 65 times the transfer links, runs and delivers wrong elements with no fault; run 257 times it
/// is refused ("Repeat count exceeds the [0:255] range"), and longer still too. The inner loops of four ran at
/// 1023 elements and strides of 2^20. The rows `a_contraction_no_tiling_fits_is_refused_before_linking` and
/// `a_matrix_unit_contraction_keeps_its_four_loop_transfers_within_the_shims_repeats` pin the bounds on the
/// device. `core_work_per_run` depends on the deadline the device is opened with: see [`region_limits`].
const REGION_LIMITS: RegionLimits = RegionLimits {
    compute_tiles: Queried::Known(32),
    tile_input_channels: Queried::Known(2),
    tile_output_channels: Queried::Known(2),
    host_input_streams: Queried::Known(16),
    host_output_streams: Queried::Known(16),
    shim_transfer_loops: Queried::Known(4),
    shim_four_loop_repeats: Queried::Known(64),
    shim_loop_elements: Queried::Known(1023),
    shim_stride_elements: Queried::Known(1 << 20),
    core_work_per_run: Queried::Unknown,
};

/// How long the `amdxdna` driver lets one command run before its timeout detection ends it (module parameter
/// `tdr_timeout_ms`, which only root can read). Measured on this device with kernel 7.3.5 (2026-11-28): runs of
/// 1.97 s completed, and longer ones ended in state `ERT_CMD_STATE_TIMEOUT` after 2.01 s to 2.04 s whatever
/// longer `run_timeout` they were given. The next device opened ran normally.
const DRIVER_RUN_LIMIT: Duration = Duration::from_secs(2);

/// Work one compute tile gets through in a second, in the unit of [`RegionLimits::core_work_per_run`], at the
/// slowest rate measured. Measured on this device (2026-11-28) over the scalar contraction core on 1 to 15
/// tiles, with 1 to 2048 elements of `K` a run, timing the kernel run alone. Idle: 8.9 to 12.3 million, the
/// slowest on 15 tiles. With 32 processes copying memory on the host: down to 8.08 million on 15 tiles
/// streaming long runs of `K` in one set of runs; another such load left the same shapes at their idle times.
const CORE_WORK_PER_SECOND: u64 = 8_000_000;

/// [`REGION_LIMITS`] for a device that gives a run `run_timeout`: a tile gets three quarters of what it does
/// at its slowest before the run is ended, by the device or by the driver, whichever is sooner.
fn region_limits(run_timeout: Duration) -> RegionLimits {
    let micros = run_timeout.min(DRIVER_RUN_LIMIT).as_micros() as u64;
    RegionLimits {
        core_work_per_run: Queried::Known(micros * (CORE_WORK_PER_SECOND / 1_000_000) * 3 / 4),
        ..REGION_LIMITS
    }
}

/// Why a [`XdnaDevice`] call failed. Every refusal that does not need XRT is raised before XRT is touched.
#[derive(Debug, thiserror::Error)]
pub enum XdnaError {
    /// A buffer refused a typed view (POOT-1450, [`poot_target::BufferStorage::view_elems`]).
    #[error("view refused: {0}")]
    View(#[from] poot_target::ViewError),
    /// XRT failed: opening the device, allocating, syncing, loading or running.
    #[error("XRT {operation}: {source}")]
    Xrt {
        /// The XRT call that failed.
        operation: &'static str,
        /// What XRT reported.
        source: XrtError,
    },
    /// A kernel was not an AIE artifact: this device runs linked xclbins only.
    #[error(
        "kernel `{key}` is not an AIE artifact (target {target:?}); the XDNA device loads linked xclbins"
    )]
    NotAnAieKernel {
        /// The kernel's key.
        key: String,
        /// The target the kernel was built for.
        target: TargetId,
    },
    /// The artifact was linked for another AIE target than this device's.
    #[error("kernel `{key}` was linked for {artifact:?}; this device is {device:?}")]
    WrongTarget {
        /// The kernel's key.
        key: String,
        /// The AIE target the artifact was linked for.
        artifact: AieTargetId,
        /// This device's AIE target.
        device: AieTargetId,
    },
    /// The artifact's last binding is read-only, but a dispatch passes the region's last tensor as its
    /// written `output`.
    #[error("kernel `{key}`: the last binding is read-only; a dispatch ends with a written tensor")]
    LastBindingRead {
        /// The kernel's key.
        key: String,
    },
    /// The xclbin declares a kernel interface other than the one the link driver builds.
    #[error(
        "kernel `{key}`: the xclbin declares {declared} arguments; the dispatch ABI is {LEADING_ARGS} \
         leading arguments and {HOST_BINDINGS} data buffers"
    )]
    KernelInterface {
        /// The kernel's key.
        key: String,
        /// How many arguments the xclbin declares.
        declared: u32,
    },
    /// A grid launch reached a device that runs only finite instruction streams.
    #[error("the XDNA device runs AIE instruction streams, not a {threads:?} thread grid")]
    GridLaunch {
        /// The requested thread grid.
        threads: [u32; 3],
    },
    /// An Intel NPU graph invocation reached a device that runs only AIE instruction streams.
    #[error("the XDNA device runs AIE instruction streams, not an Intel NPU graph")]
    GraphLaunch,
    /// The dispatch's invocation names another stream than the kernel it carries.
    #[error(
        "invocation of {invoked_words} words for {invoked_target:?} does not match kernel `{key}` \
         ({kernel_words} words, {kernel_target:?})"
    )]
    InvocationMismatch {
        /// The kernel's key.
        key: String,
        /// The AIE target the invocation's stream was built for.
        invoked_target: AieTargetId,
        /// The length of the invocation's stream, in words.
        invoked_words: u32,
        /// The AIE target the kernel's stream was built for.
        kernel_target: AieTargetId,
        /// The length of the kernel's stream, in words.
        kernel_words: u32,
    },
    /// The dispatch's arguments are not the kernel's shape ABI.
    #[error("kernel `{key}`: {reason}")]
    Bindings {
        /// The kernel's key.
        key: String,
        /// Which part of the shape ABI the arguments break.
        reason: String,
    },
    /// A dispatch bound a buffer at a byte offset. The device binds whole host buffer objects, so no plan for it
    /// emits one (it reports no `storage_offset_align`): the refusal is the typed backstop (POOT-1572).
    #[error(
        "kernel `{key}`: binding {param} is bound at byte offset {offset}, and this device binds whole buffers only"
    )]
    OffsetBinding {
        /// The kernel's key.
        key: String,
        /// The binding's position.
        param: usize,
        /// The offending byte offset.
        offset: u64,
    },
    /// A buffer or binding whose byte size does not fit the address space.
    #[error("{elems} elements of {width} bytes overflow the byte size")]
    Size {
        /// The element count.
        elems: u64,
        /// The element width, in bytes.
        width: usize,
    },
    /// A byte range outside a buffer.
    #[error("range {offset}..{end} is outside a {len}-byte buffer")]
    Range {
        /// The start of the range, in bytes.
        offset: usize,
        /// The end of the range, in bytes.
        end: usize,
        /// The buffer's length, in bytes.
        len: usize,
    },
    /// A copy between buffers of different byte lengths.
    #[error("copy of a {src}-byte buffer into a {dst}-byte buffer")]
    CopyLength {
        /// The source buffer's length, in bytes.
        src: usize,
        /// The destination buffer's length, in bytes.
        dst: usize,
    },
    /// A copy from a byte offset into its source, which this device does not read.
    #[error("copy from byte offset {offset}: this device copies whole buffers only")]
    CopyOffset {
        /// The offending byte offset.
        offset: u64,
    },
    /// `dispatch`, `copy` or `finish` outside a `begin`..`finish` transaction.
    #[error("no recording is open")]
    NotRecording,
    /// `begin` while a recording is already open.
    #[error("a recording is already open")]
    AlreadyRecording,
    /// A previous run failed; the device cannot be trusted with more work.
    #[error("the XDNA device is poisoned by an earlier failed run")]
    Poisoned,
    /// An imported dma-buf does not hold the requested byte range.
    #[error("dmabuf import of {bytes} bytes at offset {offset} exceeds the {held}-byte export")]
    ImportRange {
        /// Byte offset inside the dma-buf.
        offset: u64,
        /// Bytes requested by the imported buffer.
        bytes: u64,
        /// Bytes declared by the exported dma-buf.
        held: u64,
    },
}

fn xrt(operation: &'static str) -> impl FnOnce(XrtError) -> XdnaError {
    move |source| XdnaError::Xrt { operation, source }
}

/// One buffer object plus either the charge it holds against this device's memory counters (for an owned
/// allocation) or the exporter handle keeping a foreign dma-buf allocation alive (for an imported buffer).
///
/// Field declaration order is drop order: `bo` drops before `_exporter`, so the `amdxdna` GEM import is
/// unmapped and closed before the exporter's allocation can be freed.
struct BufferCell {
    bo: XrtBo,
    _charge: Option<AllocGuard>,
    _exporter: Option<Rc<dyn Any>>,
}

/// A buffer of the XDNA device. Cloning shares the buffer object: a recording holds clones of the buffers
/// its dispatches name, so the buffer outlives the engine's own handle for as long as a replay can run.
/// The second field is the storage this handle records: the allocation's or a typed view's (POOT-1450).
#[derive(Clone)]
pub struct XdnaBuffer(Rc<BufferCell>, BufferStorage);

impl XdnaBuffer {
    fn bytes(&self) -> usize {
        self.0.bo.len()
    }
}

/// A loaded kernel: its registered xclbin and the artifact facts every dispatch is checked against.
/// Hardware contexts are activated on demand inside [`XdnaDevice`]'s bounded resident table.
pub struct XdnaKernel(Rc<LoadedKernel>);

struct LoadedKernel {
    id: u64,
    key: String,
    registered: XrtRegisteredKernel,
    contexts: Weak<RefCell<XdnaContextTable>>,
    artifact_target: AieTargetId,
    instruction_words: u32,
    /// Per binding, in ABI order: its storage, its element count, whether the region writes it and where
    /// it lives in the host arenas.
    bindings: Vec<Binding>,
    /// The host arenas, in ABI order (argument `i` of the firmware dispatch).
    arenas: Vec<Arena>,
}

impl Drop for LoadedKernel {
    fn drop(&mut self) {
        if let Some(contexts) = self.contexts.upgrade() {
            contexts.borrow_mut().evict_kernel(self.id);
        }
    }
}

/// One tensor of a region, as the artifact's shape ABI declares it.
struct Binding {
    storage: BufferStorage,
    elements: u64,
    access: ArgAccess,
    arena: usize,
    /// Offset of the tensor's first element in its arena, in elements.
    offset: u64,
}

impl Binding {
    /// Where the tensor starts in its arena, in bytes. The tensor lies inside an arena the device
    /// allocated, so it fits the address space.
    fn byte_offset(&self) -> usize {
        self.offset as usize * self.storage.element().byte_width()
    }

    /// The tensor's length in bytes.
    fn byte_len(&self) -> usize {
        self.elements as usize * self.storage.element().byte_width()
    }
}

/// One host arena of a region: the firmware's dispatch binds it as one host buffer.
struct Arena {
    /// The element of every tensor in the arena.
    element: AieElement,
    /// Length in elements.
    elements: u64,
    /// Whether the region reads the tensors in the arena or writes them.
    access: ArgAccess,
}

impl Arena {
    /// The arena's length in bytes.
    fn byte_len(&self) -> usize {
        self.elements as usize * self.element.byte_width()
    }
}

/// Releases every cached `xrt::run` handle built for `id` when its recording drops or is aborted, freeing
/// the recording's staging arenas immediately on unload.
struct RecordingLease {
    id: u64,
    contexts: Weak<RefCell<XdnaContextTable>>,
}

impl Drop for RecordingLease {
    fn drop(&mut self) {
        if let Some(contexts) = self.contexts.upgrade() {
            contexts.borrow_mut().release_recording(self.id);
        }
    }
}

/// One recorded step of a recording.
enum Op {
    Dispatch {
        kernel: Rc<LoadedKernel>,
        /// One buffer per binding of the kernel, in ABI order.
        buffers: Vec<XdnaBuffer>,
        /// The host arenas shared across all dispatches of `kernel` in this recording.
        arenas: Rc<[XdnaBuffer]>,
        /// Multi-invocation contraction chunk metadata, when one linked chunk artifact runs over slices.
        chunks: Option<AieContractionChunks>,
    },
    Copy {
        src: XdnaBuffer,
        dst: XdnaBuffer,
    },
}

/// Recording builder while `begin`..`finish` is open.
struct OpenRecording {
    lease: RecordingLease,
    ops: Vec<Op>,
    /// Per-`(recording, kernel_id)` shared staging arenas. Because replay is synchronous, every dispatch of
    /// the same kernel inside one recording reuses one arena set and one cached `XrtRun`.
    shared_arenas: HashMap<u64, Rc<[XdnaBuffer]>>,
}

struct RecordingInner {
    lease: RecordingLease,
    ops: Box<[Op]>,
    schedule: ScheduleIndex,
}

/// A closed recording: the steps one replay runs, in order.
pub struct XdnaRecording(Rc<RecordingInner>);

/// The AMD XDNA2 NPU as an executor [`Device`].
pub struct XdnaDevice {
    // Field declaration order is drop order: drop open recordings and resident hardware contexts (with
    // their run objects) before the quarantined buffers and the underlying `XrtDevice`.
    open: Option<OpenRecording>,
    contexts: Rc<RefCell<XdnaContextTable>>,
    /// Buffers a failed run was using. They stay allocated and charged: the hardware context is not known
    /// to be idle, so nothing it may still write can be freed under it.
    quarantine: Vec<XdnaBuffer>,
    device: XrtDevice,
    caps: AieCaps,
    topology: MemoryTopology,
    /// Links this device's regions for the engine (see [`RegionLoader`]).
    loader: Rc<dyn RegionLoader>,
    counters: MemoryCounters,
    run_timeout: Duration,
    /// The time every run so far spent waiting for its command ([`Device::blocked_time`]).
    blocked: Duration,
    poisoned: bool,
    next_kernel_id: u64,
    next_recording_id: u64,
    /// Kernel runs started on this device: one per dispatch replayed, however many equations the region
    /// it runs holds.
    #[cfg(any(test, feature = "test-support"))]
    runs: u64,
    /// Distinct kernels registered on this device via [`Device::load_kernel`].
    #[cfg(any(test, feature = "test-support"))]
    loads: u64,
}

impl XdnaDevice {
    /// Open the NPU at `/dev/accel/accel0`.
    ///
    /// The capability descriptor a plan is admitted against is this device's own. Which numbers are
    /// measured and which are fixed:
    ///
    /// - `tile_local_bytes` is **measured on this device**: 64 KiB of compute-tile data memory less the
    ///   core's 1 KiB stack. A full-tile add (2688 four-byte elements per binding, three double-buffered
    ///   FIFOs) links and runs; one element more is refused by `aiecc` ("Failed to allocate buffer"). The
    ///   hardware row `the_declared_tile_memory_is_the_size_that_links_and_runs` pins this constant to
    ///   that boundary. The 64 KiB itself is AMD AM020 (AIE-ML architecture manual, retrieved 2026-10-11,
    ///   <https://docs.amd.com/r/en-US/am020-versal-aie-ml>).
    /// - `host_bindings` is **fixed** by the firmware's dispatch ABI ([`HOST_BINDINGS`]: opcode,
    ///   instruction buffer, its length, five data buffers) and verified against the xclbin on every
    ///   kernel load. A region's tensors are laid out in host arenas, one per access and element in use (read
    ///   or written; F32, I32 or BF16). No plan the planner admits uses BF16, so none reaches the limit today;
    ///   a region of all six is refused by the shape ABI's host-buffer limit and by this device's load check.
    /// - `region` is **measured** with `aiecc` on this device (see [`REGION_LIMITS`]).
    /// - `instruction_bytes` is **fixed, not measured**: the stream is one device-visible buffer and 1 MiB
    ///   is a conservative bound far above any stream the sequential schedule produces.
    /// - `memory_budget_bytes` is **read from the host when the device opens** (the process's locked-memory
    ///   limit, because an NPU's buffer objects are pinned host pages).
    pub fn open() -> Result<Self, XdnaError> {
        Self::open_with(XdnaConfig::default())
    }

    /// [`XdnaDevice::open`] with `config`.
    pub fn open_with(config: XdnaConfig) -> Result<Self, XdnaError> {
        let device = XrtDevice::open(0).map_err(xrt("device open"))?;
        let links = calibrate(&device, 0)?;
        let mut topology =
            poot_runtime_common::host_memory::memory_topology(MemoryDomain::Host).calibrated(links);
        topology.share.import = &[ShareMechanism::DmaBuf];
        let caps = AieCaps {
            target: AieTargetId::Xdna2,
            tile_local_bytes: Queried::Known(TILE_LOCAL_BYTES),
            host_bindings: Queried::Known(HOST_BINDINGS),
            instruction_bytes: Queried::Known(INSTRUCTION_BYTES),
            memory_budget_bytes: locked_memory_limit().map_or(Queried::Unknown, Queried::Known),
            region: region_limits(config.run_timeout),
            step_widths: config.step_widths,
            matrix_units: AieTargetId::Xdna2.matrix_units(),
        };
        Ok(Self {
            open: None,
            contexts: Rc::new(RefCell::new(ContextTable::new(MAX_RESIDENT_HW_CONTEXTS))),
            quarantine: Vec::new(),
            device,
            caps,
            topology,
            loader: Rc::new(AieRegionLoader::new(caps)),
            counters: MemoryCounters::new(),
            run_timeout: config.run_timeout,
            blocked: Duration::ZERO,
            poisoned: false,
            next_kernel_id: 0,
            next_recording_id: 0,
            #[cfg(any(test, feature = "test-support"))]
            runs: 0,
            #[cfg(any(test, feature = "test-support"))]
            loads: 0,
        })
    }

    /// The capabilities plans are admitted against.
    pub const fn caps(&self) -> AieCaps {
        self.caps
    }

    fn healthy(&self) -> Result<(), XdnaError> {
        if self.poisoned {
            Err(XdnaError::Poisoned)
        } else {
            Ok(())
        }
    }
}

impl Drop for XdnaDevice {
    fn drop(&mut self) {
        let table = self.contexts.borrow();
        tracing::debug!(
            resident = table.resident_count(),
            peak_resident = table.peak_resident(),
            evictions = table.evictions(),
            "closing XDNA device"
        );
    }
}

#[cfg(any(test, feature = "test-support"))]
impl XdnaDevice {
    /// How many distinct kernels this device has registered via [`Device::load_kernel`].
    pub const fn kernels_loaded(&self) -> u64 {
        self.loads
    }

    /// How many kernel runs this device has started: one per dispatch replayed (or per chunk for a
    /// multi-invocation contraction), whatever the number of equations in the region the dispatch runs.
    pub const fn kernel_runs(&self) -> u64 {
        self.runs
    }

    /// How many run objects this device has built: for programs of at most 16 distinct kernels, one per
    /// `(recording, kernel)` built at record time and none during replay.
    pub fn run_objects_built(&self) -> u64 {
        self.device.runs_built()
    }

    /// How many `xrt::hw_context` handles are currently resident in this device's context table.
    pub fn resident_hw_contexts(&self) -> usize {
        self.contexts.borrow().resident_count()
    }

    /// Peak number of `xrt::hw_context` handles resident simultaneously on this device.
    pub fn peak_resident_hw_contexts(&self) -> usize {
        self.contexts.borrow().peak_resident()
    }

    /// Total hardware-context evictions performed by this device's resident context table.
    pub fn hw_context_evictions(&self) -> u64 {
        self.contexts.borrow().evictions()
    }
}

/// Per-replay timing and run-counter state threaded through a dispatch execution.
struct RunState<'a> {
    timeout_us: u64,
    blocked: &'a mut Duration,
    runs: &'a mut u64,
}

/// Run one dispatch to completion over its resident `run` and shared `arenas`: gather what the region reads
/// into its arenas, run the stream once (or once per chunk for a multi-invocation contraction), and scatter
/// what it wrote back to the buffers the dispatch named.
fn execute_dispatch(
    kernel: &LoadedKernel,
    run: &XrtRun,
    buffers: &[XdnaBuffer],
    arenas: &[XdnaBuffer],
    chunks: Option<AieContractionChunks>,
    state: RunState<'_>,
) -> Result<(), XdnaError> {
    match chunks {
        None => {
            *state.runs += 1;
            stage_and_run(
                kernel,
                run,
                buffers,
                arenas,
                state.timeout_us,
                state.blocked,
            )
        }
        Some(chunks) => stage_and_run_chunked(
            ChunkedDispatch {
                kernel,
                run,
                buffers,
                arenas,
                chunks,
            },
            state.timeout_us,
            state.blocked,
            state.runs,
        ),
    }
}

/// One run of `kernel` over its `arenas`, with the tensors it reads copied in from `buffers` first and the
/// tensors it writes copied out to them after. The buffers' host mappings are always current (every write
/// into one syncs it to the device), so a gather is a copy between two host mappings and one sync of the
/// arena.
fn stage_and_run(
    kernel: &LoadedKernel,
    run: &XrtRun,
    buffers: &[XdnaBuffer],
    arenas: &[XdnaBuffer],
    timeout_us: u64,
    blocked: &mut Duration,
) -> Result<(), XdnaError> {
    for (binding, buffer) in kernel.bindings.iter().zip(buffers) {
        if binding.access == ArgAccess::Read {
            arenas[binding.arena].0.bo.copy_range_from(
                binding.byte_offset(),
                &buffer.0.bo,
                0,
                binding.byte_len(),
            );
        }
    }
    for (arena, declared) in arenas.iter().zip(&kernel.arenas) {
        if declared.access == ArgAccess::Read {
            arena
                .0
                .bo
                .sync_to_device(0, declared.byte_len())
                .map_err(xrt("bo sync"))?;
        }
    }
    run.start_and_wait(timeout_us, blocked)
        .map_err(xrt("kernel run"))?;
    // The device wrote the written arenas straight into the shared pages; make them visible, then scatter
    // each written tensor to the buffer the dispatch named.
    for (arena, declared) in arenas.iter().zip(&kernel.arenas) {
        if declared.access == ArgAccess::Write {
            arena
                .0
                .bo
                .sync_from_device(0, declared.byte_len())
                .map_err(xrt("bo sync"))?;
        }
    }
    for (binding, buffer) in kernel.bindings.iter().zip(buffers) {
        if binding.access == ArgAccess::Write {
            buffer.0.bo.copy_range_from(
                0,
                &arenas[binding.arena].0.bo,
                binding.byte_offset(),
                binding.byte_len(),
            );
            buffer
                .0
                .bo
                .sync_to_device(0, binding.byte_len())
                .map_err(xrt("bo sync"))?;
        }
    }
    Ok(())
}

/// Borrowed resources of one chunked contraction dispatch.
struct ChunkedDispatch<'a> {
    kernel: &'a LoadedKernel,
    run: &'a XrtRun,
    buffers: &'a [XdnaBuffer],
    arenas: &'a [XdnaBuffer],
    chunks: AieContractionChunks,
}

/// Replay one linked contraction chunk artifact across all `(ib, im, in_)` chunks described by `chunks`:
/// copies only changed input slices into the read arenas, runs `run` once per chunk, scatters each output
/// chunk into `buffers[2]`, and syncs the completed output buffer once at the end.
fn stage_and_run_chunked(
    dispatch: ChunkedDispatch<'_>,
    timeout_us: u64,
    blocked: &mut Duration,
    runs: &mut u64,
) -> Result<(), XdnaError> {
    let ChunkedDispatch {
        kernel,
        run,
        buffers,
        arenas,
        chunks,
    } = dispatch;
    let [buf_a, buf_b, buf_c] = buffers else {
        unreachable!("check_bindings guarantees 3 buffers for a chunked contraction");
    };
    let [bind_a, bind_b, bind_c] = kernel.bindings.as_slice() else {
        unreachable!("check_bindings guarantees 3 bindings for a chunked contraction");
    };
    let width_a = bind_a.storage.element().byte_width();
    let width_b = bind_b.storage.element().byte_width();
    let width_c = bind_c.storage.element().byte_width();
    let (m, k, n) = (
        chunks.m() as usize,
        chunks.k() as usize,
        chunks.n() as usize,
    );
    let (cb, cm, cn) = (
        chunks.chunk_b() as usize,
        chunks.chunk_m() as usize,
        chunks.chunk_n() as usize,
    );

    let mut last_a: Option<(u32, u32)> = None;
    let mut last_b: Option<(u32, u32)> = None;
    let mut dirty = vec![false; arenas.len()];

    for ib in 0..chunks.inv_b() {
        for im in 0..chunks.inv_m() {
            for in_ in 0..chunks.inv_n() {
                dirty.fill(false);
                if last_a != Some((ib, im)) {
                    let a_elem_off = (ib as usize * cb * m + im as usize * cm) * k;
                    arenas[bind_a.arena].0.bo.copy_range_from(
                        bind_a.byte_offset(),
                        &buf_a.0.bo,
                        a_elem_off * width_a,
                        bind_a.byte_len(),
                    );
                    dirty[bind_a.arena] = true;
                    last_a = Some((ib, im));
                }
                if last_b != Some((ib, in_)) {
                    if chunks.b_transposed() {
                        let b_elem_off = in_ as usize * cn * k;
                        arenas[bind_b.arena].0.bo.copy_range_from(
                            bind_b.byte_offset(),
                            &buf_b.0.bo,
                            b_elem_off * width_b,
                            bind_b.byte_len(),
                        );
                    } else if chunks.inv_n() == 1 {
                        let b_elem_off = ib as usize * cb * k * n;
                        arenas[bind_b.arena].0.bo.copy_range_from(
                            bind_b.byte_offset(),
                            &buf_b.0.bo,
                            b_elem_off * width_b,
                            bind_b.byte_len(),
                        );
                    } else {
                        let rows = cb * k;
                        let row_bytes = cn * width_b;
                        let dst_base = bind_b.byte_offset();
                        let src_base_elem = ib as usize * cb * k * n + in_ as usize * cn;
                        for r in 0..rows {
                            arenas[bind_b.arena].0.bo.copy_range_from(
                                dst_base + r * row_bytes,
                                &buf_b.0.bo,
                                (src_base_elem + r * n) * width_b,
                                row_bytes,
                            );
                        }
                    }
                    dirty[bind_b.arena] = true;
                    last_b = Some((ib, in_));
                }

                for ((arena, declared), &is_dirty) in arenas.iter().zip(&kernel.arenas).zip(&dirty)
                {
                    if declared.access == ArgAccess::Read && is_dirty {
                        arena
                            .0
                            .bo
                            .sync_to_device(0, declared.byte_len())
                            .map_err(xrt("bo sync"))?;
                    }
                }

                *runs += 1;
                run.start_and_wait(timeout_us, blocked)
                    .map_err(xrt("kernel run"))?;

                let out_arena = &arenas[bind_c.arena];
                let out_declared = &kernel.arenas[bind_c.arena];
                out_arena
                    .0
                    .bo
                    .sync_from_device(0, out_declared.byte_len())
                    .map_err(xrt("bo sync"))?;

                let r0 = ib as usize * cb * m + im as usize * cm;
                if chunks.inv_n() == 1 {
                    buf_c.0.bo.copy_range_from(
                        r0 * n * width_c,
                        &out_arena.0.bo,
                        bind_c.byte_offset(),
                        bind_c.byte_len(),
                    );
                } else {
                    let rows = cb * cm;
                    let row_bytes = cn * width_c;
                    let src_base = bind_c.byte_offset();
                    let col_off = in_ as usize * cn;
                    for r in 0..rows {
                        buf_c.0.bo.copy_range_from(
                            ((r0 + r) * n + col_off) * width_c,
                            &out_arena.0.bo,
                            src_base + r * row_bytes,
                            row_bytes,
                        );
                    }
                }
            }
        }
    }

    let whole_c_bytes = chunks.whole_elements()[2] as usize * width_c;
    buf_c
        .0
        .bo
        .sync_to_device(0, whole_c_bytes)
        .map_err(xrt("bo sync"))?;
    Ok(())
}

/// `RLIMIT_MEMLOCK`'s soft limit in bytes from `/proc/self/limits`; `u64::MAX` for "unlimited".
fn locked_memory_limit() -> Option<u64> {
    let limits = std::fs::read_to_string("/proc/self/limits").ok()?;
    let line = limits
        .lines()
        .find(|l| l.starts_with("Max locked memory"))?;
    let soft = line
        .strip_prefix("Max locked memory")?
        .split_whitespace()
        .next()?;
    match soft {
        "unlimited" => Some(u64::MAX),
        bytes => bytes.parse().ok(),
    }
}

/// Time what this device's memory costs to use with another device, as it opens:
///
/// - `staging`: round-trip host <-> XRT buffer object write, sync, and read over an uncounted buffer.
/// - `completion_wait_ns`: submitting an empty `ERT_CMD_CHAIN` command on `/dev/accel/accel{index}` and
///   waiting on its hardware context's timeline syncobj.
/// - `visibility_ns`: `0` (imported dma-bufs are coherent host-mapped pages on `amdxdna`, so `publish` and
///   `acquire` add no operation).
fn calibrate(device: &XrtDevice, index: u32) -> Result<LinkCalibration, XdnaError> {
    let bo = device
        .alloc(LARGE_TRANSFER_BYTES)
        .map_err(xrt("calibrate alloc"))?;
    let mut host = vec![0u8; LARGE_TRANSFER_BYTES];
    let staging = staging_cost(|bytes| -> Result<(), XdnaError> {
        bo.write(0..bytes, |dst| dst.copy_from_slice(&host[..bytes]));
        bo.sync_to_device(0, bytes).map_err(xrt("calibrate sync"))?;
        bo.sync_from_device(0, bytes)
            .map_err(xrt("calibrate sync"))?;
        bo.read(0, &mut host[..bytes]);
        Ok(())
    })?;
    drop(bo);
    let probe = XrtWaitProbe::open(index).map_err(xrt("calibrate wait open"))?;
    let completion = median_time(|| {
        probe
            .step(CALIBRATION_TIMEOUT)
            .map_err(xrt("calibrate wait"))
    })?;
    Ok(LinkCalibration {
        staging,
        visibility_ns: Queried::Known(0),
        completion_wait_ns: u64::try_from(completion.as_nanos()).unwrap_or(u64::MAX),
    })
}

impl Device for XdnaDevice {
    type Buffer = XdnaBuffer;
    type Kernel = XdnaKernel;
    type Recording = XdnaRecording;
    type Error = XdnaError;

    /// `Host`: the XDNA NPU allocates its buffers as XRT host-mapped buffer objects in system DRAM, imports
    /// dma-bufs exported by another `Host` device (such as ROCm on Strix Halo), and reports the link costs
    /// measured at open.
    fn memory_topology(&self) -> MemoryTopology {
        self.topology
    }

    fn import(
        &mut self,
        memory: &SharedMemory,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<XdnaBuffer, ShareError> {
        self.healthy()
            .map_err(|error| ShareError::Device(Box::new(error)))?;
        match memory {
            SharedMemory::DmaBuf(dma_buf) => {
                let width = storage.element().byte_width();
                let bytes = elems.checked_mul(width).ok_or_else(|| {
                    ShareError::Device(Box::new(XdnaError::Size {
                        elems: elems as u64,
                        width,
                    }))
                })?;
                let offset = usize::try_from(dma_buf.offset).map_err(|_| {
                    ShareError::Device(Box::new(XdnaError::ImportRange {
                        offset: dma_buf.offset,
                        bytes: bytes as u64,
                        held: dma_buf.bytes,
                    }))
                })?;
                if (bytes as u64) > dma_buf.bytes {
                    return Err(ShareError::Device(Box::new(XdnaError::ImportRange {
                        offset: dma_buf.offset,
                        bytes: bytes as u64,
                        held: dma_buf.bytes,
                    })));
                }
                let bo = self
                    .device
                    .import_dma_buf(dma_buf.fd.as_fd(), offset, bytes)
                    .map_err(|error| ShareError::Device(Box::new(xrt("dmabuf import")(error))))?;
                Ok(XdnaBuffer(
                    Rc::new(BufferCell {
                        bo,
                        _charge: None,
                        _exporter: Some(Rc::clone(&dma_buf.exporter)),
                    }),
                    storage,
                ))
            }
            SharedMemory::Recorded { .. } => Err(ShareError::NoMemory),
        }
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "xdna"
    }

    fn target(&self) -> Target {
        Target::Npu(NpuTarget::Aie {
            target: self.caps.target,
            caps: self.caps,
        })
    }

    fn region_loader(&self) -> Option<&Rc<dyn RegionLoader>> {
        Some(&self.loader)
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.counters.snapshot_all()
    }

    /// The lesser of the process's locked-memory ceiling less what this device already holds, and what the
    /// host can still give (`MemAvailable` within cgroup limits), both read now. An upper bound, not a
    /// promise of fit, and unknown where either side is ([`crate::vpu_memory::free_bytes`]).
    fn free_memory_bytes(&self) -> Option<u64> {
        let budget = match self.caps.memory_budget_bytes {
            Queried::Known(bytes) => Some(bytes),
            Queried::Unknown => None,
        };
        crate::vpu_memory::free_bytes(
            budget,
            Some(self.counters.total_live_bytes()),
            poot_runtime_common::host_memory::available_bytes(),
        )
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<XdnaBuffer, XdnaError> {
        self.healthy()?;
        let width = storage.element().byte_width();
        let bytes = elems.checked_mul(width).ok_or(XdnaError::Size {
            elems: elems as u64,
            width,
        })?;
        let bo = self.device.alloc(bytes).map_err(xrt("bo alloc"))?;
        let charge = self.counters.record_alloc(role, bytes as u64);
        Ok(XdnaBuffer(
            Rc::new(BufferCell {
                bo,
                _charge: Some(charge),
                _exporter: None,
            }),
            storage,
        ))
    }

    fn view(&self, buffer: &XdnaBuffer, storage: BufferStorage) -> Result<XdnaBuffer, XdnaError> {
        let elems = self.buffer_elems(buffer);
        buffer.1.view_elems(elems, storage)?;
        Ok(XdnaBuffer(Rc::clone(&buffer.0), storage))
    }

    fn buffer_elems(&self, buffer: &XdnaBuffer) -> usize {
        buffer.bytes() / buffer.1.element().byte_width()
    }

    fn load_kernel(&mut self, key: &str, kernel: CompiledKernel) -> Result<XdnaKernel, XdnaError> {
        self.healthy()?;
        let KernelCode::Aie(artifact) = kernel.code() else {
            return Err(XdnaError::NotAnAieKernel {
                key: key.to_owned(),
                target: kernel.target(),
            });
        };
        self.load_artifact(key, kernel.entry_point(), artifact)
    }

    fn begin(&mut self) -> Result<(), XdnaError> {
        self.healthy()?;
        if self.open.is_some() {
            return Err(XdnaError::AlreadyRecording);
        }
        let id = self.next_recording_id;
        self.next_recording_id += 1;
        self.open = Some(OpenRecording {
            lease: RecordingLease {
                id,
                contexts: Rc::downgrade(&self.contexts),
            },
            ops: Vec::new(),
            shared_arenas: HashMap::new(),
        });
        Ok(())
    }

    fn dispatch(&mut self, dispatch: DeviceDispatch<'_, Self>) -> Result<(), XdnaError> {
        self.healthy()?;
        let invocation = match dispatch.launch {
            LaunchKind::Aie(invocation) => invocation,
            LaunchKind::Grid { threads, .. } => return Err(XdnaError::GridLaunch { threads }),
            LaunchKind::VpuGraph(_) => return Err(XdnaError::GraphLaunch),
        };
        let kernel = Rc::clone(&dispatch.kernel.0);
        check_invocation(&kernel, invocation)?;
        let args: Vec<&Arg<'_, Self>> = dispatch
            .inputs
            .iter()
            .chain(std::iter::once(&dispatch.output))
            .collect();
        let chunks = invocation.chunks();
        let buffers = check_bindings(&kernel, &args, chunks)?;
        let recording_id = self.open.as_ref().ok_or(XdnaError::NotRecording)?.lease.id;
        // Reuse one staging arena set per `(recording, kernel_id)`: replay is synchronous, so repeated
        // dispatches of the same kernel share both the arenas and their cached `XrtRun`.
        let arenas = if let Some(existing) = self
            .open
            .as_ref()
            .and_then(|open| open.shared_arenas.get(&kernel.id))
            .cloned()
        {
            existing
        } else {
            let allocated: Rc<[XdnaBuffer]> = kernel
                .arenas
                .iter()
                .map(|arena| {
                    let elements =
                        usize::try_from(arena.elements).map_err(|_| XdnaError::Size {
                            elems: arena.elements,
                            width: arena.element.byte_width(),
                        })?;
                    self.allocate(BufferRole::Staging, arena.element.storage(), elements)
                })
                .collect::<Result<Vec<_>, _>>()?
                .into();
            self.open
                .as_mut()
                .expect("recording checked open above")
                .shared_arenas
                .insert(kernel.id, Rc::clone(&allocated));
            allocated
        };
        // Pre-warm the hardware context and `XrtRun` at record time while the resident table has headroom
        // (so `<= 16`-kernel programs build zero run objects during replay). Kernels past the 16th avoid
        // record-time thrashing and activate on demand under Belady eviction during replay.
        {
            let mut table = self.contexts.borrow_mut();
            if table.is_resident(kernel.id) || table.resident_count() < table.max_resident() {
                let slot = table
                    .ensure_resident(kernel.id, None, || {
                        self.device.open_context(&kernel.registered)
                    })
                    .map_err(xrt("hw_context open"))?;
                let arena_bos: Vec<_> = arenas.iter().map(|arena| &arena.0.bo).collect();
                slot.get_or_build_run(recording_id, |active| XrtRun::new(active, &arena_bos))
                    .map_err(xrt("run object"))?;
            }
        }
        self.open
            .as_mut()
            .expect("recording checked open above")
            .ops
            .push(Op::Dispatch {
                kernel,
                buffers,
                arenas,
                chunks,
            });
        Ok(())
    }

    fn copy(
        &mut self,
        src: &XdnaBuffer,
        src_offset: u64,
        dst: &XdnaBuffer,
    ) -> Result<(), XdnaError> {
        self.healthy()?;
        if src_offset != 0 {
            return Err(XdnaError::CopyOffset { offset: src_offset });
        }
        if src.bytes() != dst.bytes() {
            return Err(XdnaError::CopyLength {
                src: src.bytes(),
                dst: dst.bytes(),
            });
        }
        self.open
            .as_mut()
            .ok_or(XdnaError::NotRecording)?
            .ops
            .push(Op::Copy {
                src: src.clone(),
                dst: dst.clone(),
            });
        Ok(())
    }

    fn finish(&mut self) -> Result<XdnaRecording, XdnaError> {
        let open = self.open.take().ok_or(XdnaError::NotRecording)?;
        let schedule = ScheduleIndex::from_dispatches(
            open.ops.len(),
            open.ops.iter().enumerate().filter_map(|(op_idx, op)| {
                if let Op::Dispatch { kernel, .. } = op {
                    Some((op_idx, kernel.id))
                } else {
                    None
                }
            }),
        );
        Ok(XdnaRecording(Rc::new(RecordingInner {
            lease: open.lease,
            ops: open.ops.into_boxed_slice(),
            schedule,
        })))
    }

    fn replay(&mut self, recording: &XdnaRecording) -> Result<(), XdnaError> {
        self.healthy()?;
        let timeout_us = u64::try_from(self.run_timeout.as_micros()).unwrap_or(u64::MAX);
        let recording_id = recording.0.lease.id;
        for (op_idx, op) in recording.0.ops.iter().enumerate() {
            match op {
                Op::Dispatch {
                    kernel,
                    buffers,
                    arenas,
                    chunks,
                } => {
                    let mut table = self.contexts.borrow_mut();
                    let slot = match table.ensure_resident(
                        kernel.id,
                        Some((&recording.0.schedule, op_idx)),
                        || self.device.open_context(&kernel.registered),
                    ) {
                        Ok(slot) => slot,
                        Err(source) => {
                            let error = xrt("hw_context open")(source);
                            tracing::warn!(
                                kernel = %kernel.key,
                                %error,
                                "XDNA hardware context open failed mid-replay; the device is poisoned"
                            );
                            self.poisoned = true;
                            table.poisoned = true;
                            return Err(error);
                        }
                    };
                    let run = match slot.get_or_build_run(recording_id, |active| {
                        let arena_bos: Vec<_> = arenas.iter().map(|arena| &arena.0.bo).collect();
                        XrtRun::new(active, &arena_bos)
                    }) {
                        Ok(run) => run,
                        Err(source) => {
                            let error = xrt("run object")(source);
                            tracing::warn!(
                                kernel = %kernel.key,
                                %error,
                                "XDNA run object build failed mid-replay; the device is poisoned"
                            );
                            self.poisoned = true;
                            table.poisoned = true;
                            return Err(error);
                        }
                    };
                    #[cfg(any(test, feature = "test-support"))]
                    let runs_counter = &mut self.runs;
                    #[cfg(not(any(test, feature = "test-support")))]
                    let mut ignored_runs = 0u64;
                    #[cfg(not(any(test, feature = "test-support")))]
                    let runs_counter = &mut ignored_runs;

                    if let Err(error) = execute_dispatch(
                        kernel,
                        run,
                        buffers,
                        arenas,
                        *chunks,
                        RunState {
                            timeout_us,
                            blocked: &mut self.blocked,
                            runs: runs_counter,
                        },
                    ) {
                        tracing::warn!(
                            kernel = %kernel.key,
                            %error,
                            "XDNA run failed; the device is poisoned"
                        );
                        slot.wedged = true;
                        self.poisoned = true;
                        table.poisoned = true;
                        self.quarantine.extend(buffers.iter().cloned());
                        self.quarantine.extend(arenas.iter().cloned());
                        return Err(error);
                    }
                }
                Op::Copy { src, dst } => {
                    // A failed sync leaves `dst` half updated or the source not visible, which no later
                    // step can tell from a good state: the device is poisoned and keeps both buffers.
                    let copied = src
                        .0
                        .bo
                        .sync_from_device(0, src.bytes())
                        .and_then(|()| {
                            dst.0.bo.copy_from(&src.0.bo);
                            dst.0.bo.sync_to_device(0, dst.bytes())
                        })
                        .map_err(xrt("bo sync"));
                    if let Err(error) = copied {
                        tracing::warn!(%error, "XDNA copy failed; the device is poisoned");
                        self.poisoned = true;
                        self.contexts.borrow_mut().poisoned = true;
                        self.quarantine.extend([src.clone(), dst.clone()]);
                        return Err(error);
                    }
                }
            }
        }
        Ok(())
    }

    /// Each dispatch of a replay runs synchronously: the wait for each command is blocked time, and what a
    /// replay costs the host is the staging copies, cache syncs and submissions around them.
    fn blocked_time(&self) -> Option<Duration> {
        Some(self.blocked)
    }

    fn write_with(
        &mut self,
        dst: &XdnaBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), XdnaError> {
        self.healthy()?;
        let end = offset
            .checked_add(len)
            .filter(|&end| end <= dst.bytes())
            .ok_or(XdnaError::Range {
                offset,
                end: offset.saturating_add(len),
                len: dst.bytes(),
            })?;
        if len == 0 {
            return Ok(());
        }
        // The buffer is the device's own pages: the whole range is one chunk, no staging copy.
        dst.0
            .bo
            .write(offset..end, |bytes| fill(offset..end, bytes));
        dst.0.bo.sync_to_device(offset, len).map_err(xrt("bo sync"))
    }

    fn read(&mut self, src: &XdnaBuffer, out: &mut [u8]) -> Result<(), XdnaError> {
        self.healthy()?;
        if out.len() > src.bytes() {
            return Err(XdnaError::Range {
                offset: 0,
                end: out.len(),
                len: src.bytes(),
            });
        }
        if out.is_empty() {
            return Ok(());
        }
        src.0
            .bo
            .sync_from_device(0, out.len())
            .map_err(xrt("bo sync"))?;
        src.0.bo.read(0, out);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), XdnaError> {
        // Replay is synchronous: every run completed (or failed) before `replay` returned.
        self.healthy()
    }

    fn device_time(&self) -> DeviceTime {
        // XRT's native API exposes no device-side timestamps for an NPU run; a host wall clock is not device
        // time, so none is reported.
        DeviceTime::Unknown
    }

    fn abort(&mut self) -> Result<(), XdnaError> {
        // A partially built recording is dropped whole; nothing has run on the device for it.
        self.open = None;
        Ok(())
    }
}

impl XdnaDevice {
    fn load_artifact(
        &mut self,
        key: &str,
        entry: &str,
        artifact: &AieLinkedArtifact,
    ) -> Result<XdnaKernel, XdnaError> {
        if artifact.target() != self.caps.target {
            return Err(XdnaError::WrongTarget {
                key: key.to_owned(),
                artifact: artifact.target(),
                device: self.caps.target,
            });
        }
        let bindings = artifact.abi().bindings();
        let arenas = artifact.abi().arenas();
        if bindings
            .last()
            .is_none_or(|b| b.access() != ArgAccess::Write)
        {
            return Err(XdnaError::LastBindingRead {
                key: key.to_owned(),
            });
        }
        let registered = self
            .device
            .register_kernel(artifact.xclbin(), entry, artifact.instructions())
            .map_err(xrt("kernel load"))?;
        let declared = registered.arg_count();
        if declared != LEADING_ARGS + HOST_BINDINGS {
            return Err(XdnaError::KernelInterface {
                key: key.to_owned(),
                declared,
            });
        }
        let instruction_words = u32::try_from(artifact.instructions().len() / 4)
            .expect("the engine bounds the instruction stream to u32 words before it loads");
        let id = self.next_kernel_id;
        self.next_kernel_id += 1;
        #[cfg(any(test, feature = "test-support"))]
        {
            self.loads += 1;
        }
        tracing::debug!(
            key,
            id,
            instruction_words,
            bindings = bindings.len(),
            "registered an AIE kernel"
        );
        Ok(XdnaKernel(Rc::new(LoadedKernel {
            id,
            key: key.to_owned(),
            registered,
            contexts: Rc::downgrade(&self.contexts),
            artifact_target: artifact.target(),
            instruction_words,
            bindings: bindings
                .iter()
                .map(|b| Binding {
                    storage: b.storage(),
                    elements: b.elements(),
                    access: b.access(),
                    arena: b.arena(),
                    offset: b.offset(),
                })
                .collect(),
            arenas: arenas
                .iter()
                .map(|arena| Arena {
                    element: arena.element(),
                    elements: arena.elements(),
                    access: arena.access(),
                })
                .collect(),
        })))
    }
}

/// The dispatch's invocation is the stream of the kernel it carries.
fn check_invocation(kernel: &LoadedKernel, invocation: AieInvocation) -> Result<(), XdnaError> {
    if invocation.target() == kernel.artifact_target
        && invocation.instruction_words().get() == kernel.instruction_words
    {
        return Ok(());
    }
    Err(XdnaError::InvocationMismatch {
        key: kernel.key.clone(),
        invoked_target: invocation.target(),
        invoked_words: invocation.instruction_words().get(),
        kernel_target: kernel.artifact_target,
        kernel_words: kernel.instruction_words,
    })
}

/// The dispatch's arguments (every tensor but the last, then the written `output`) are the kernel's shape
/// ABI, binding for binding: the count, and for each binding its storage and its element count. Which of
/// them the region writes is the ABI's own say, not the position in the argument list; the ABI's last
/// binding is written (checked at load), because a dispatch ends with its `output`. Whether the bound buffer
/// is large enough for that count is not asked here: the engine bounds every argument by
/// [`Device::buffer_elems`] before any device sees the dispatch
/// ([`poot_executor::DispatchError::ArgExceedsBuffer`]).
fn check_bindings(
    kernel: &LoadedKernel,
    args: &[&Arg<'_, XdnaDevice>],
    chunks: Option<AieContractionChunks>,
) -> Result<Vec<XdnaBuffer>, XdnaError> {
    let refuse = |reason: String| XdnaError::Bindings {
        key: kernel.key.clone(),
        reason,
    };
    if let Some(chunks) = chunks {
        if kernel.bindings.len() != 3
            || kernel.bindings[0].access != ArgAccess::Read
            || kernel.bindings[1].access != ArgAccess::Read
            || kernel.bindings[2].access != ArgAccess::Write
        {
            return Err(refuse(format!(
                "a chunked contraction expects 3 bindings (read, read, write), the kernel has {}",
                kernel.bindings.len()
            )));
        }
        let chunk_elems = chunks.chunk_elements();
        for (index, (binding, &expected)) in kernel.bindings.iter().zip(&chunk_elems).enumerate() {
            if binding.elements != expected {
                return Err(refuse(format!(
                    "chunk binding {index} expects {expected} elements, the kernel ABI declares {}",
                    binding.elements
                )));
            }
        }
        let expected_args = if chunks.same_operand() { 2 } else { 3 };
        if args.len() != expected_args {
            return Err(refuse(format!(
                "chunked contraction expects {expected_args} dispatch arguments, got {}",
                args.len()
            )));
        }
        let mapped: [&Arg<'_, XdnaDevice>; 3] = if chunks.same_operand() {
            [args[0], args[0], args[1]]
        } else {
            [args[0], args[1], args[2]]
        };
        let whole_elems = chunks.whole_elements();
        for (index, ((arg, binding), &expected)) in mapped
            .iter()
            .zip(&kernel.bindings)
            .zip(&whole_elems)
            .enumerate()
        {
            if arg.offset != 0 {
                return Err(XdnaError::OffsetBinding {
                    key: kernel.key.clone(),
                    param: index,
                    offset: arg.offset,
                });
            }
            if arg.buffer.1 != binding.storage {
                return Err(refuse(format!(
                    "binding {index} is {:?}, the bound buffer is {:?}",
                    binding.storage, arg.buffer.1
                )));
            }
            if arg.elems as u64 != expected {
                return Err(refuse(format!(
                    "binding {index} expects {expected} whole elements, the dispatch binds {}",
                    arg.elems
                )));
            }
        }
        return Ok(mapped.iter().map(|arg| arg.buffer.clone()).collect());
    }
    if args.len() != kernel.bindings.len() {
        return Err(refuse(format!(
            "the shape ABI declares {} bindings, the dispatch binds {}",
            kernel.bindings.len(),
            args.len()
        )));
    }
    for (index, (arg, binding)) in args.iter().zip(&kernel.bindings).enumerate() {
        if arg.offset != 0 {
            return Err(XdnaError::OffsetBinding {
                key: kernel.key.clone(),
                param: index,
                offset: arg.offset,
            });
        }
        if arg.buffer.1 != binding.storage {
            return Err(refuse(format!(
                "binding {index} is {:?}, the bound buffer is {:?}",
                binding.storage, arg.buffer.1
            )));
        }
        if arg.elems as u64 != binding.elements {
            return Err(refuse(format!(
                "binding {index} is {} elements, the dispatch binds {}",
                binding.elements, arg.elems
            )));
        }
    }
    Ok(args.iter().map(|arg| arg.buffer.clone()).collect())
}
