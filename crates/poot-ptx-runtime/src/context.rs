use poot_target::BufferStorage;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::Arc;
use std::time::Duration;

use cudarc::driver::{result, sys};
use poot_codegen::{CompiledKernel, KernelCode};
use poot_runtime_common::{BufferRole, fnv1a};
use poot_target::{ElementKind, MemoryDomain};

use super::buffer::{PtxBuffer, allocate_owned};
#[cfg(not(test))]
use super::driver::CudaDriver;
use super::driver::driver_handle;
use super::error::PtxError;
use super::graph::{
    CaptureRetention, ModuleConstruction, PtxEvent, PtxGraphExec, PtxSpan, PtxSyncEvent,
    create_event_pair, instantiate_graph,
};
use super::owner::{OwnerCounters, PtxNativeCounters, PtxOwner, construct_owner};
use super::stream::launch_places;
use super::upload::UploadRing;
use poot_runtime_common::{checked_byte_range, checked_copy};

/// A CUDA context + stream, reusable across dispatches. Caches loaded modules/functions by kernel text.
pub struct PtxContext {
    pub(crate) owner: Arc<PtxOwner>,
    /// Cached `(CUfunction, configured_max_dynamic_shared_bytes)` by "ptx-hash:entry".
    pub(crate) funcs: RefCell<HashMap<String, (sys::CUfunction, u32)>>,
    /// The buffers the open capture (if any) has recorded; see [`PtxContext::begin_capture`].
    pub(crate) capture: CaptureRetention,
    /// The device-capability descriptor, measured once at construction (card 522 review M1):
    /// [`PtxContext::device_caps`] returns this stored value, never re-queries the driver.
    pub(crate) device_caps: poot_target::DeviceCaps,
    /// The memory domain of this device, read once from the CUDA `INTEGRATED` attribute at construction
    /// ([`memory_domain_from_integrated`]).
    pub(crate) memory_domain: MemoryDomain,
    /// The PCI location of this device (`cuDeviceGetPCIBusId`), read once at construction.
    pub(crate) pci_address: poot_target::Queried<poot_target::PciAddress>,
    /// Card 552 (SC-006): true when this context was built via
    /// [`PtxContext::new_with_device_timing`], so [`PtxContext::launch_timed`] brackets each replay
    /// with one CUDA event pair instead of skipping timing (a plain [`PtxGraphExec::launch`] with no
    /// event overhead).
    pub(crate) device_timing: bool,
    /// The pinned staging ring device writes go through ([`PtxContext::write_with`]).
    pub(crate) upload: RefCell<UploadRing>,
    /// The contexts this one has enabled direct peer access to ([`PtxContext::enable_peer_access`]): a
    /// captured copy reaches only these, never one that lazily negotiates access mid-capture.
    pub(crate) peers: RefCell<Vec<sys::CUcontext>>,
}

// SAFETY: `owner` is already `Send + Sync` (see its doc). `funcs` caches `CUfunction` handles -
// plain addresses, not Rust references - behind a private `RefCell` that only ever aliases
// within one call on whichever thread currently owns this `PtxContext`; `capture` and
// `device_caps` hold no thread-affine state either. `PtxContext` is never `Sync` (moving it, not
// sharing a live `&PtxContext`, is the only supported cross-thread use, R471-010 - see the crate
// doc), so no `RefCell` here is ever aliased from two threads at once.
unsafe impl Send for PtxContext {}

/// The device-capability descriptor the planner reads (card 522): a single buffer is safe up to the
/// device's total VRAM (`cuMemGetInfo`'s total; no narrower ceiling is known for this backend), and the LDS,
/// grid, workgroup (block), warp and compute-capability values are `cuDeviceGetAttribute` queries. There
/// is no display watchdog or confirmed tiled-GEMM miscompile on this backend (both are wgpu/RADV
/// codegen-path defects). `matrix_units` come from the device's compute capability: poot's NVPTX
/// codegen targets `-mcpu=sm_80`, whose bf16 `wmma` fragments exist from compute capability 8.
///
/// Called once, at [`PtxContext::build_ordinal`], while the retained context is current on this thread;
/// [`PtxContext::device_caps`] returns the stored result forever after (card 522 review M1).
fn measure_device_caps(dev: sys::CUdevice) -> Result<poot_target::DeviceCaps, PtxError> {
    use sys::CUdevice_attribute as Attr;
    let attr = |a: Attr| -> Result<u32, PtxError> {
        // SAFETY: `dev` came from `result::device::get` at context construction.
        let value = unsafe { result::device::get_attribute(dev, a) }.map_err(PtxError::Driver)?;
        Ok(value as u32)
    };
    let (_, total) = result::mem_get_info()?;
    Ok(caps_from_attributes(
        total as u64,
        &CudaAttributes {
            shared_memory_per_block: attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
            shared_memory_per_block_optin: attr(
                Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )?,
            shared_memory_per_multiprocessor: attr(
                Attr::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            )?,
            max_grid: [
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
            ],
            max_block: [
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
                attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
            ],
            max_threads_per_block: attr(Attr::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            warp_size: attr(Attr::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
            compute_capability_major: attr(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_capability_minor: attr(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            multiprocessor_count: attr(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            cooperative_launch: attr(Attr::CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)?,
        },
    ))
}

/// The memory domain a device's CUDA `CU_DEVICE_ATTRIBUTE_INTEGRATED` value implies: an integrated GPU (a
/// Jetson, a laptop part) shares the host's RAM and is [`MemoryDomain::Host`]; a discrete one allocates from
/// its own VRAM and is [`MemoryDomain::Local`].
fn memory_domain_from_integrated(integrated: i32) -> MemoryDomain {
    if integrated != 0 {
        MemoryDomain::Host
    } else {
        MemoryDomain::Local
    }
}

/// Reads the `INTEGRATED` attribute of `dev` and maps it ([`memory_domain_from_integrated`]).
fn measure_memory_domain(dev: sys::CUdevice) -> Result<MemoryDomain, PtxError> {
    // SAFETY: `dev` came from `result::device::get` at context construction.
    let integrated = unsafe {
        result::device::get_attribute(dev, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
    }
    .map_err(PtxError::Driver)?;
    Ok(memory_domain_from_integrated(integrated))
}

/// Parse CUDA's `cuDeviceGetPCIBusId` string (`[domain]:[bus]:[device].[function]`, hexadecimal, 4- or
/// 8-digit domain) into a [`poot_target::PciAddress`].
pub(crate) fn pci_address_from_bus_id(bus_id: &str) -> Option<poot_target::PciAddress> {
    let (domain, rest) = bus_id.trim().split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    let bus = u8::from_str_radix(bus, 16).ok()?;
    let device = u8::from_str_radix(device, 16).ok().filter(|&d| d < 32)?;
    let function = u8::from_str_radix(function, 16).ok().filter(|&f| f < 8)?;
    Some(poot_target::PciAddress {
        domain,
        bus,
        device,
        function,
    })
}

/// Queries `cuDeviceGetPCIBusId` for `dev`; [`poot_target::Queried::Unknown`] when the device is not on PCI
/// or the driver refuses the query.
fn measure_pci_address(dev: sys::CUdevice) -> poot_target::Queried<poot_target::PciAddress> {
    let mut buf = [0 as std::ffi::c_char; 32];
    // SAFETY: `dev` came from `result::device::get` at context construction, and `buf` holds 32 bytes.
    let status = unsafe { sys::cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as i32, dev) };
    if status.result().is_err() {
        return poot_target::Queried::Unknown;
    }
    buf[buf.len() - 1] = 0;
    // SAFETY: `buf` ends in a NUL byte (`buf[31] = 0` above), so `CStr::from_ptr` stays within `buf`.
    let Ok(text) = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_str() else {
        return poot_target::Queried::Unknown;
    };
    pci_address_from_bus_id(text).map_or(poot_target::Queried::Unknown, poot_target::Queried::Known)
}

/// The `cuDeviceGetAttribute` values [`caps_from_attributes`] reads: the seam a test feeds sentinels
/// through, since no real device reports them.
struct CudaAttributes {
    shared_memory_per_block: u32,
    shared_memory_per_block_optin: u32,
    shared_memory_per_multiprocessor: u32,
    max_grid: [u32; 3],
    max_block: [u32; 3],
    max_threads_per_block: u32,
    warp_size: u32,
    compute_capability_major: u32,
    compute_capability_minor: u32,
    multiprocessor_count: u32,
    cooperative_launch: u32,
}

fn caps_from_attributes(total_memory: u64, attrs: &CudaAttributes) -> poot_target::DeviceCaps {
    poot_target::DeviceCaps {
        max_buffer_bytes: total_memory,
        lds_bytes: attrs
            .shared_memory_per_block
            .max(attrs.shared_memory_per_block_optin),
        max_workgroup_size: attrs.max_block,
        max_workgroup_invocations: attrs.max_threads_per_block,
        subgroup: poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
            min_size: attrs.warp_size,
            max_size: attrs.warp_size,
        }),
        max_grid: attrs.max_grid,
        watchdog_budget: None,
        matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::nvidia((
            attrs.compute_capability_major,
            attrs.compute_capability_minor,
        ))),
        register_file: poot_target::RegisterFile::nvidia(attrs.compute_capability_major)
            .map_or(poot_target::Queried::Unknown, poot_target::Queried::Known),
        // A device's miscompiles are the target family's known facts, not something CUDA reports.
        known_miscompiles: poot_target::DeviceCaps::ptx_default().known_miscompiles,
        compute_units: poot_target::Queried::Known(attrs.multiprocessor_count),
        memory_budget_bytes: Some(total_memory),
        dram_channels: None,
        shader_features: poot_target::ShaderFeatures {
            float64: true,
            integer_dot_product: (
                attrs.compute_capability_major,
                attrs.compute_capability_minor,
            ) >= (6, 1),
        },
        e4m3_storage: poot_target::E4m3Storage::Native,
        two_byte_floats: poot_target::TwoByteFloats::BOTH,
        rounding_conversions: poot_target::RoundingConversions::F16,
        // `cuMemAlloc` returns 256-byte aligned memory and the address is a raw pointer: no API rule, so the
        // kernel floor governs.
        storage_offset_align: poot_target::RAW_POINTER_BINDING_ALIGN,
        perf_calibration: poot_target::calibration::Calibrated::of_cuda_compute_capability(
            attrs.compute_capability_major,
            attrs.compute_capability_minor,
        ),
        async_global_to_lds: attrs.compute_capability_major >= 8,
        lds_bytes_per_compute_unit: (attrs.shared_memory_per_multiprocessor > 0)
            .then(|| u64::from(attrs.shared_memory_per_multiprocessor))
            .map_or(poot_target::Queried::Unknown, poot_target::Queried::Known),
        cooperative_launch: if attrs.cooperative_launch != 0 && attrs.multiprocessor_count > 0 {
            poot_target::CooperativeLaunch::Supported {
                compute_units: attrs.multiprocessor_count,
            }
        } else {
            poot_target::CooperativeLaunch::Unsupported
        },
    }
}

impl PtxContext {
    /// Initialise CUDA, retain device 0's primary context, set it current, create a non-blocking stream.
    pub fn new() -> Result<Self, PtxError> {
        Self::open(0)
    }

    /// Like [`PtxContext::new`], but [`PtxContext::launch_timed`] brackets every graph replay with one
    /// CUDA event pair (Card 552 SC-006): the executor contract's device-span timing.
    pub fn new_with_device_timing() -> Result<Self, PtxError> {
        Self::open_with_device_timing(0)
    }

    /// [`Self::open`] with the device timing of [`Self::new_with_device_timing`].
    pub fn open_with_device_timing(ordinal: usize) -> Result<Self, PtxError> {
        let mut ctx = Self::open(ordinal)?;
        ctx.device_timing = true;
        Ok(ctx)
    }

    /// Whether replays of this context are bracketed by device events: it was opened with device timing.
    pub fn measures_device_time(&self) -> bool {
        self.device_timing
    }

    /// A context on GPU `ordinal`. Several contexts, on several devices, may live on one host thread: each
    /// call into a context makes its own primary context current first, so none relies on the
    /// constructing thread's current-context state.
    pub fn open(ordinal: usize) -> Result<Self, PtxError> {
        Self::build_ordinal(ordinal)
    }

    /// Make this context's primary context current on the calling thread. Every driver-touching method
    /// starts here, so a thread that drives several contexts never issues a call into the wrong one.
    fn bind(&self) -> Result<(), PtxError> {
        self.owner.ensure_healthy()?;
        // The primary context this context retained; it stays alive while `owner` does.
        self.owner.driver.set_current(Some(self.owner.ctx))?;
        Ok(())
    }

    fn build_ordinal(ordinal: usize) -> Result<Self, PtxError> {
        // cudarc dynamic-loads libcuda lazily on its first call and panics (rather than returning Err) when the
        // NVIDIA driver library is absent (e.g. an AMD-only box). Catch that on the first cudarc call and return a
        // typed error so callers skip cleanly (AGENTS.md: tests skip when GPUs are absent). A real driver error
        // still returns via `?` below.
        std::panic::catch_unwind(result::init)
            .map_err(|_| PtxError::CudaUnavailable {
                loader: "libcuda not loadable (no NVIDIA driver)".to_string(),
            })?
            .map_err(PtxError::Driver)?;
        let cuda_ordinal =
            i32::try_from(ordinal).map_err(|_| PtxError::InvalidOrdinal { ordinal })?;
        let device = result::device::get(cuda_ordinal)?;
        let driver = driver_handle::native();
        // NonBlocking is required for CUDA graph capture (a legacy-default-synchronizing stream cannot be captured).
        // The cross-stream hazard (a NULL-stream zeroing in `alloc_f32` racing a compute kernel on this stream,
        // spec 023: a varying block-aligned zero tail) is avoided by zeroing via a device memset on this stream.
        let owner = construct_owner(
            driver,
            device,
            // SAFETY: `device` came from `device::get`; `construct_owner` balances the retain with one release.
            || unsafe { result::primary_ctx::retain(device).map_err(PtxError::Driver) },
            || {
                result::stream::create(result::stream::StreamKind::NonBlocking)
                    .map_err(PtxError::Driver)
            },
        )?;
        // Measured once here (card 522 review M1), while the retained context is current on this
        // thread (`construct_owner`'s `guard.keep_current()`): every later `device_caps()` call
        // returns this stored `Copy` instead of re-querying the driver.
        let device_caps = measure_device_caps(device)?;
        let memory_domain = measure_memory_domain(device)?;
        let pci_address = measure_pci_address(device);
        Ok(PtxContext {
            upload: RefCell::new(UploadRing::new(Arc::clone(&owner))),
            owner,
            funcs: RefCell::new(HashMap::new()),
            capture: CaptureRetention::default(),
            device_caps,
            memory_domain,
            pci_address,
            device_timing: false,
            peers: RefCell::new(Vec::new()),
        })
    }

    /// Live/peak bytes and allocation count by role (Card 547a): the one memory service's view of
    /// this context.
    pub fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.owner.memory.snapshot_all()
    }

    /// Block until all enqueued work on the stream completes (once per token in resident decode, or before
    /// reading a result).
    pub fn synchronize(&self) -> Result<(), PtxError> {
        self.refuse_during_capture("synchronize")?;
        self.bind()?;
        self.owner
            .stream
            .synchronize(driver_handle::as_driver(&self.owner.driver))
            .map_err(|error| self.owner.observe(error))
    }

    /// The total time launches on this context's stream have blocked the host, as far as the runtime can say.
    /// A launch waits for nothing of the runtime's own, so the total is zero while no more than
    /// [`crate::QUEUED_PLACE_BOUND`] places in the driver's launch queue are counted: those of the commands put on
    /// the stream since it was last synchronized, less what a host wait for an upload's event proved finished.
    /// Past that it is `None` until the next synchronize: the driver may have held a call on a full queue, and
    /// nothing says for how long.
    pub fn blocked_time(&self) -> Option<Duration> {
        self.owner.stream.blocked_time()
    }

    /// Refuse with [`PtxError::Poisoned`] when a device fault poisoned this context. Teardown paths
    /// ask it, since they would otherwise succeed against a context that can never run work again.
    pub fn ensure_healthy(&self) -> Result<(), PtxError> {
        self.owner.ensure_healthy()
    }

    /// Upload f32 data to a fresh device buffer (H2D, synchronous).
    pub fn upload_f32(&self, data: &[f32]) -> Result<PtxBuffer, PtxError> {
        self.refuse_during_capture("upload_f32")?;
        self.upload_elements(
            "upload_f32",
            data,
            data.len(),
            BufferStorage::f32(),
            BufferRole::Weight,
        )
    }

    /// Upload host i32 to the device (e.g. packed GPTQ qweight/qzeros/g_idx, spec 026). `elem_count` is the
    /// element count, matching a kernel's i32-slice GEPs.
    #[cfg(any(test, feature = "test-support"))]
    pub fn upload_i32(&self, data: &[i32]) -> Result<PtxBuffer, PtxError> {
        self.refuse_during_capture("upload_i32")?;
        self.upload_elements(
            "upload_i32",
            data,
            data.len(),
            BufferStorage::i32(),
            BufferRole::Weight,
        )
    }

    /// A zeroed device buffer of `elems` f32. The zeroing is a device memset enqueued on `self.stream`, so it is
    /// ordered before any later compute kernel on that stream that writes the buffer (a NULL-stream host-to-device
    /// copy of zeros would race the NonBlocking stream, spec 023).
    pub fn alloc_f32(&self, elems: usize) -> Result<PtxBuffer, PtxError> {
        self.refuse_during_capture("alloc_f32")?;
        self.alloc_zeroed(
            "alloc_f32",
            elems,
            BufferStorage::f32(),
            BufferRole::Activation,
        )
    }

    /// Upload raw f16 (IEEE-754 half) bytes unchanged: a straight H2D copy, not a host-f32-to-bf16 rounding
    /// re-encode. Spec 135 Phase 2 residency (FR-008): the caller passes the checkpoint's little-endian
    /// f16 bytes directly.
    /// `bytes.len()` must be a whole number of 2-byte elements; the returned buffer's `elem_count` is the
    /// element count, not the byte length.
    #[cfg(any(test, feature = "test-support"))]
    pub fn upload_f16(&self, bytes: &[u8]) -> Result<PtxBuffer, PtxError> {
        self.refuse_during_capture("upload_f16")?;
        self.upload_raw(
            "upload_f16",
            bytes,
            BufferStorage::f16(),
            BufferRole::Weight,
        )
    }

    /// Upload little-endian `bytes` as whole `element`s.
    #[cfg(any(test, feature = "test-support"))]
    fn upload_raw(
        &self,
        op: &'static str,
        bytes: &[u8],
        storage: BufferStorage,
        role: BufferRole,
    ) -> Result<PtxBuffer, PtxError> {
        let element_bytes = storage.element().byte_width();
        if !bytes.len().is_multiple_of(element_bytes) {
            return Err(PtxError::InvalidByteLength {
                op,
                bytes: bytes.len(),
                element_bytes,
            });
        }
        let elements = bytes.len() / element_bytes;
        self.upload_elements(op, bytes, elements, storage, role)
    }

    /// A fresh buffer of `elements` `element`s holding a synchronous copy of `data`, whose byte size must be
    /// exactly `elements * element.byte_width()`.
    fn upload_elements<T>(
        &self,
        op: &'static str,
        data: &[T],
        elements: usize,
        storage: BufferStorage,
        role: BufferRole,
    ) -> Result<PtxBuffer, PtxError> {
        self.bind()?;
        allocate_owned(
            Arc::clone(&self.owner),
            op,
            elements,
            storage,
            role,
            |bytes| self.owner.driver.malloc(bytes).map_err(PtxError::Driver),
            |ptr, bytes| {
                assert_eq!(
                    std::mem::size_of_val(data),
                    bytes,
                    "{op}: host and device sizes differ"
                );
                // SAFETY: `ptr` is a live allocation of exactly `bytes` = `size_of_val(data)` bytes (checked
                // above), and the synchronous copy reads `data` only during the call.
                unsafe { result::memcpy_htod_sync(ptr, data) }?;
                Ok(())
            },
        )
    }

    /// A buffer of `elements` `element`s zeroed by a memset on this context's stream, ordered before any later
    /// kernel on the stream.
    fn alloc_zeroed(
        &self,
        op: &'static str,
        elements: usize,
        storage: BufferStorage,
        role: BufferRole,
    ) -> Result<PtxBuffer, PtxError> {
        self.bind()?;
        allocate_owned(
            Arc::clone(&self.owner),
            op,
            elements,
            storage,
            role,
            |bytes| self.owner.driver.malloc(bytes).map_err(PtxError::Driver),
            |ptr, bytes| {
                // SAFETY: `ptr` is a live allocation of `bytes` bytes on this context, and a zero byte pattern
                // is a valid value of every `ElementKind`.
                unsafe {
                    self.owner
                        .driver
                        .memset_zero(ptr, bytes, self.owner.stream.enqueue(1))
                }
                .map_err(PtxError::Driver)
            },
        )
    }

    /// (free, total) device memory in bytes (`cuMemGetInfo`), used to receipt the bf16 VRAM win (spec 024).
    pub fn mem_info(&self) -> Result<(usize, usize), PtxError> {
        self.bind()?;
        Ok(result::mem_get_info()?)
    }

    /// The device's name and the CUDA driver version (`cuDeviceGetName`, `cuDriverGetVersion`, formatted
    /// `major.minor`). `None` if a driver call fails.
    pub fn identity(&self) -> Option<poot_runtime_common::DeviceIdentity> {
        let adapter = result::device::get_name(self.owner.device).ok()?;
        let mut version = 0i32;
        // SAFETY: `cuDriverGetVersion` writes one `int` into `version`.
        unsafe { sys::cuDriverGetVersion(&mut version) }
            .result()
            .ok()?;
        Some(poot_runtime_common::DeviceIdentity {
            adapter,
            driver: format!("cuda {}.{}", version / 1000, version % 1000 / 10),
        })
    }

    /// Device memory the driver reports free right now (bytes), `cuMemGetInfo`'s `free`: other
    /// processes' allocations since the context opened are out of it. `None` if the driver call fails.
    pub fn vram_free_bytes(&self) -> Option<u64> {
        let (free, _) = self.mem_info().ok()?;
        Some(free as u64)
    }

    /// The device-capability descriptor the planner reads (card 522), measured once at context
    /// construction and stored (card 522 review M1: a `Copy` read, never a re-query of the driver on
    /// every call - the fields below are static device properties that cannot change across the
    /// context's lifetime, so a per-call driver round-trip only added latency and a spurious
    /// driver-error path to a plan call that has nothing to do with planning).
    pub fn device_caps(&self) -> poot_target::DeviceCaps {
        self.device_caps
    }

    /// The memory domain of this device: `Host` for an integrated GPU, `Local` for a discrete one, read from
    /// the CUDA `INTEGRATED` attribute at construction.
    pub fn memory_domain(&self) -> MemoryDomain {
        self.memory_domain
    }

    /// The PCI location of this device, read once from `cuDeviceGetPCIBusId` at construction.
    pub fn pci_address(&self) -> poot_target::Queried<poot_target::PciAddress> {
        self.pci_address
    }

    /// Overwrite an existing device buffer's contents in place (H2D to its stable address), e.g. to refresh a
    /// per-token scalar slot before replaying a captured graph (G3c): the recorded nodes reference the fixed
    /// address, so new bytes there feed new values on replay.
    ///
    /// Enqueued on `self.stream` and then synchronized, not via the legacy stream's `memcpy_htod_sync`. The
    /// legacy stream does not implicitly synchronize with a `CU_STREAM_NON_BLOCKING` stream (required for graph
    /// capture), so a legacy write could land before an earlier `self.stream` op (this buffer's `alloc_f32`
    /// memset, or an in-flight graph replay reading the address), or after a later launch begins (the race
    /// class of `alloc_f32`, spec 023). Writing on the same stream restores FIFO ordering on both sides.
    pub fn update_f32(&self, buf: &PtxBuffer, data: &[f32]) -> Result<(), PtxError> {
        self.refuse_during_capture("update_f32")?;
        self.write_elements("update_f32", buf, BufferStorage::f32(), 0, data, true)
    }

    /// Copy `data` into `buf` at element `elem_offset` on this context's stream, then synchronize. `whole`
    /// requires `data` to cover the buffer exactly.
    fn write_elements<T>(
        &self,
        op: &'static str,
        buf: &PtxBuffer,
        storage: BufferStorage,
        elem_offset: usize,
        data: &[T],
        whole: bool,
    ) -> Result<(), PtxError> {
        self.bind()?;
        let range = checked_copy(buf, op, storage, elem_offset, data.len(), whole)?;
        assert_eq!(
            std::mem::size_of_val(data),
            range.byte_len,
            "{op}: element width differs"
        );
        let dst = buf.ptr() + range.byte_offset as sys::CUdeviceptr;
        // SAFETY: `checked_copy` proved `[byte_offset, byte_offset + byte_len)` lies inside `buf`'s live
        // allocation, and `byte_len` is the size of `data` (checked above). The copy runs on this context's
        // stream; the driver stages pageable `data` before returning, and the stream is synchronized below
        // before `data` can be released. No capture is open (every caller refuses first), so the copy is
        // not recorded into a graph.
        unsafe { result::memcpy_htod_async(dst, data, self.owner.stream.enqueue(1)) }
            .map_err(|error| self.owner.observe(error))?;
        self.synchronize()?;
        Ok(())
    }

    /// Synchronize the stream, then copy all of `b` (stored as `element`) to the host.
    fn download_elements<T: Clone + Default>(
        &self,
        op: &'static str,
        b: &PtxBuffer,
        storage: BufferStorage,
    ) -> Result<Vec<T>, PtxError> {
        let elements = b.elem_count();
        let range = checked_copy(b, op, storage, 0, elements, true)?;
        self.synchronize()?;
        let mut out = vec![T::default(); elements];
        assert_eq!(
            std::mem::size_of_val(&out[..]),
            range.byte_len,
            "{op}: element width differs"
        );
        // SAFETY: `b` is a live allocation holding `byte_len` bytes (checked by `checked_copy`), `out` has
        // exactly that many bytes (checked above), and the stream has finished every write to `b`.
        unsafe { result::memcpy_dtoh_sync(&mut out[..], b.ptr()) }
            .map_err(|error| self.owner.observe(error))?;
        Ok(out)
    }

    /// Begin capturing the work enqueued on this context's stream into a CUDA graph (thread-local mode).
    /// Dispatches between `begin_capture` and [`PtxContext::end_capture`] are recorded, not run, and each
    /// dispatched buffer is retained for the graph. Every other operation on the context refuses with
    /// [`PtxError::CaptureOpen`] until the capture ends: allocation, freeing and stream synchronization are
    /// illegal during capture, and a recorded host copy would read caller memory at every replay. See G3c.
    pub fn begin_capture(&self) -> Result<(), PtxError> {
        self.refuse_during_capture("begin_capture")?;
        self.bind()?;
        self.owner
            .driver
            .begin_capture(self.owner.stream.handle())?;
        self.capture.begin();
        self.mark_capture()
    }

    /// End capture and instantiate the recorded graph into a replayable [`PtxGraphExec`] that owns the
    /// buffers the capture dispatched. On an instantiate failure the recorded `graph` (a bare driver handle not
    /// yet wrapped in [`PtxGraphExec`]'s `Drop`) is destroyed before returning the error, or it would leak.
    pub fn end_capture(&self) -> Result<PtxGraphExec, PtxError> {
        self.bind()?;
        let captured = self.capture.finish();
        let marks = self.capture.take_marks();
        let graph = self.owner.driver.end_capture(self.owner.stream.handle())?;
        let mut exec = instantiate_graph(Arc::clone(&self.owner), graph, captured, |exec| {
            self.owner.driver.instantiate_graph(graph, exec)?;
            graph_places(driver_handle::as_driver(&self.owner.driver), graph)
        })?;
        exec.marks = marks;
        Ok(exec)
    }

    /// Record a timing mark on the capturing stream when this context is device-timed: a CUDA event the
    /// captured graph records at this point of its dispatch sequence. The capture's marks are its start and
    /// the end of each dispatch, so [`PtxContext::dispatch_durations`] reads one duration per dispatch. An
    /// untimed context records nothing, so the graph it captures is the one a throughput run replays.
    fn mark_capture(&self) -> Result<(), PtxError> {
        if !self.device_timing {
            return Ok(());
        }
        let event = PtxEvent::new(
            self.owner
                .driver
                .create_event(sys::CUevent_flags::CU_EVENT_DEFAULT)
                .map_err(PtxError::Driver)?,
            Arc::clone(&self.owner),
        );
        // SAFETY: `event` is live and `stream` is this context's stream, in capture: the record is captured
        // as an event node of the graph under construction. The capture retains `event` for the graph. The
        // record is external, the one kind of captured event record whose event reads a time after a launch.
        unsafe {
            sys::cuEventRecordWithFlags(
                event.event,
                self.owner.stream.handle(),
                sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as u32,
            )
        }
        .result()
        .map_err(|error| self.owner.observe(error))?;
        self.capture.mark(event);
        Ok(())
    }

    /// Each dispatch of the graph `span` launched, in capture order: the device time from the end of the
    /// previous dispatch (the start of the capture for the first) to the end of this one. That window holds
    /// the dispatch and its launch gap, which is what the graph spends on it. Empty for a launch of a graph
    /// captured untimed. The caller must have synchronized since [`PtxContext::launch_timed`], and a graph
    /// launched again overwrites its marks, so read a span before the next launch of the same graph.
    pub fn dispatch_durations(&self, span: &PtxSpan) -> Result<Vec<Duration>, PtxError> {
        self.bind()?;
        span.marks
            .windows(2)
            .map(|pair| {
                // SAFETY: both marks are live events the graph recorded on this context's stream; the caller
                // has synchronized (documented above).
                let ms = unsafe { result::event::elapsed(pair[0].event, pair[1].event) }
                    .map_err(|error| self.owner.observe(error))?;
                Ok(Duration::from_secs_f64(f64::from(ms) / 1000.0))
            })
            .collect()
    }

    /// Replay `exec` (Card 552 SC-006): a plain [`PtxGraphExec::launch`] on this context's stream,
    /// bracketed by one CUDA event pair when this context was built via
    /// [`PtxContext::new_with_device_timing`] (`None` otherwise - never a fabricated host-wall
    /// measurement). Does not sync; the caller reads [`PtxSpan::elapsed`] only after its own
    /// sync has proven the replay complete.
    pub fn launch_timed(&self, exec: &PtxGraphExec) -> Result<Option<PtxSpan>, PtxError> {
        self.bind()?;
        if !self.device_timing {
            exec.launch()?;
            return Ok(None);
        }
        let (start, stop) = create_event_pair(Arc::clone(&self.owner), || {
            self.owner
                .driver
                .create_event(sys::CUevent_flags::CU_EVENT_DEFAULT)
                .map_err(PtxError::Driver)
        })?;
        // Both events are recorded on this context's stream, which is the stream `exec` replays onto, so the
        // pair brackets exactly this replay.
        self.owner
            .driver
            .record_event(start.event, self.owner.stream.enqueue(1))?;
        exec.launch()?;
        self.owner
            .driver
            .record_event(stop.event, self.owner.stream.enqueue(1))?;
        Ok(Some(PtxSpan {
            start,
            stop,
            marks: exec.marks.clone(),
        }))
    }

    /// The elapsed device time from the start of the first of `spans` to the end of the last (Card
    /// 552 SC-006): the window one step's consecutive replays occupied on this context's stream, `None`
    /// for no spans. The caller must have synchronized since [`PtxContext::launch_timed`] recorded
    /// them, or the events may not have completed yet.
    pub fn spans_elapsed(&self, spans: &[PtxSpan]) -> Result<Option<Duration>, PtxError> {
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
            return Ok(None);
        };
        self.bind()?;
        // SAFETY: both events are live and were recorded on this context's stream; the caller is
        // responsible for having synchronized first (documented above).
        let ms = unsafe { result::event::elapsed(first.start.event, last.stop.event) }
            .map_err(|error| self.owner.observe(error))?;
        Ok(Some(Duration::from_secs_f64(ms as f64 / 1000.0)))
    }

    /// Refuse `op` with [`PtxError::CaptureOpen`] while a capture is open on this context.
    fn refuse_during_capture(&self, op: &'static str) -> Result<(), PtxError> {
        if self.capture.is_open() {
            return Err(PtxError::CaptureOpen { op });
        }
        Ok(())
    }

    /// Best-effort exit from stream-capture mode after a mid-capture recording error. CUDA requires a matching
    /// `cuStreamEndCapture` for every `cuStreamBeginCapture`; skipping it leaves the stream stuck in capture
    /// mode, so later calls fail or are recorded into a graph nothing instantiates or destroys.
    /// `cuStreamEndCapture` commonly reports `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` here; that is expected and
    /// not surfaced. Any partial graph is destroyed, never instantiated.
    pub fn abort_capture(&self) {
        let captured = self.capture.finish();
        drop(self.capture.take_marks());
        if let Ok(_guard) = self.owner.current_guard()
            && let Ok(graph) = self.owner.driver.end_capture(self.owner.stream.handle())
        {
            self.owner.driver.destroy_graph(graph);
        }
        // The stream has left capture mode, so the retained buffers may be freed now.
        drop(captured);
    }

    /// The native resources this context has created and the graph launches it has issued so far. A warm
    /// replay changes none of the creation counts.
    pub fn native_counters(&self) -> PtxNativeCounters {
        self.owner.counters.snapshot()
    }

    /// Whether this context drives the same physical GPU as `other`.
    fn same_device(&self, other: &PtxContext) -> bool {
        self.owner.device == other.owner.device
    }

    /// Enable direct access from this context to `peer`'s device memory, so a copy recorded in a capture
    /// ([`PtxContext::copy_to_peer`]) can write it. Done outside any capture: a context that has to
    /// negotiate access lazily mid-capture is a transfer the capture cannot hold. Two contexts on one
    /// physical GPU need no negotiation. A pair the hardware cannot connect is a typed refusal here, never
    /// a host-staged copy, and so is a pair that reports and accepts access but whose direct copy delivers
    /// other bytes than it was given ([`PtxError::PeerCopyUndelivered`]).
    pub fn enable_peer_access(&self, peer: &PtxContext) -> Result<(), PtxError> {
        self.refuse_during_capture("enable_peer_access")?;
        self.bind()?;
        if !self.same_device(peer) {
            let mut can = 0i32;
            // SAFETY: both devices are live device handles this crate's contexts retained.
            unsafe { sys::cuDeviceCanAccessPeer(&mut can, self.owner.device, peer.owner.device) }
                .result()?;
            if can == 0 {
                return Err(PtxError::PeerUnavailable {
                    from: self.owner.device,
                    to: peer.owner.device,
                });
            }
            // SAFETY: this context is current (bound above) and `peer.owner.ctx` is a live primary
            // context of another device.
            let status = unsafe { sys::cuCtxEnablePeerAccess(peer.owner.ctx, 0) };
            match status {
                sys::CUresult::CUDA_SUCCESS
                | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {}
                error => return Err(PtxError::Driver(cudarc::driver::DriverError(error))),
            }
            if let Err(error) = self.check_peer_delivery(peer) {
                // SAFETY: access to `peer.owner.ctx` was enabled above from this current context.
                let _ = unsafe { sys::cuCtxDisablePeerAccess(peer.owner.ctx) };
                return Err(error);
            }
        }
        let mut peers = self.peers.borrow_mut();
        if !peers.contains(&peer.owner.ctx) {
            peers.push(peer.owner.ctx);
        }
        Ok(())
    }

    /// Push known patterns through the direct path just enabled to `peer` and read them back. A link can
    /// report and accept peer access and still deliver nothing (two PCIe GPUs behind a virtualized root
    /// complex: the copy completes and the destination stays zero, for some sizes and some moments and
    /// not others), and neither `cuDeviceCanAccessPeer` nor `cuCtxEnablePeerAccess` says so; only the
    /// bytes do. Each destination starts zeroed and the pattern has no zero byte, so a copy that moved
    /// nothing cannot pass, and the sizes span the transfers a placement makes (a hidden row up to a
    /// prefill block), since a link has been seen to deliver the smallest and drop the rest.
    fn check_peer_delivery(&self, peer: &PtxContext) -> Result<(), PtxError> {
        const PROBE_BYTES: [usize; 3] = [256, 64 << 10, 4 << 20];
        let storage = BufferStorage::f32();
        for bytes in PROBE_BYTES {
            let source = self.alloc_storage(BufferRole::Staging, storage, bytes / 4)?;
            let destination = peer.alloc_storage(BufferRole::Staging, storage, bytes / 4)?;
            let pattern: Vec<u8> = (0..bytes).map(|i| (i % 251 + 1) as u8).collect();
            self.write_with(&source, 0, bytes, &mut |range, out| {
                out.copy_from_slice(&pattern[range]);
            })?;
            self.synchronize()?;
            peer.synchronize()?;
            // SAFETY: both buffers are live allocations of `bytes`, the copy is enqueued on this
            // context's live stream (current, bound by the caller), and access to the destination's
            // device was enabled before this call.
            unsafe {
                result::memcpy_dtod_async(
                    destination.ptr(),
                    source.ptr(),
                    bytes,
                    self.owner.stream.enqueue(1),
                )
            }
            .map_err(|error| self.owner.observe(error))?;
            self.synchronize()?;
            let mut got = vec![0u8; bytes];
            peer.read_bytes(&destination, &mut got)?;
            self.bind()?;
            if got != pattern {
                return Err(PtxError::PeerCopyUndelivered {
                    from: self.owner.device,
                    to: peer.owner.device,
                });
            }
        }
        Ok(())
    }

    /// A new cross-device ordering event, owned by this context. Created outside any capture.
    pub fn create_sync_event(&self) -> Result<PtxSyncEvent, PtxError> {
        self.refuse_during_capture("create_sync_event")?;
        self.bind()?;
        let event = self
            .owner
            .driver
            .create_event(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?;
        Ok(PtxSyncEvent {
            event: Arc::new(PtxEvent::new(event, Arc::clone(&self.owner))),
        })
    }

    /// Refuse `op` with [`PtxError::CaptureClosed`] unless a capture is open on this context.
    fn require_capture(&self, op: &'static str) -> Result<(), PtxError> {
        if self.capture.is_open() {
            Ok(())
        } else {
            Err(PtxError::CaptureClosed { op })
        }
    }

    /// Record `event` on this context's stream now: it completes when every launch the stream has been
    /// handed before this call has, so a graph launched just before it is what the event publishes. The
    /// record is enqueued at this host call, and a later [`PtxContext::wait_sync_event`] on any context
    /// waits for exactly it. `event` must be this context's own; not recordable during a capture.
    pub fn record_sync_event(&self, event: &PtxSyncEvent) -> Result<(), PtxError> {
        self.refuse_during_capture("record_sync_event")?;
        if !Arc::ptr_eq(&event.event.owner, &self.owner) {
            return Err(PtxError::ForeignHandle {
                op: "record_sync_event",
            });
        }
        self.bind()?;
        // No capture is open, so the record is an ordinary stream operation.
        self.owner
            .driver
            .record_event(event.event.event, self.owner.stream.enqueue(1))?;
        Ok(())
    }

    /// Make this context's stream wait, from this host call on, for the latest record of `event` that
    /// was enqueued before it: work launched after the call does not start until that record
    /// completes. The event may belong to another context. Not enqueueable during a capture.
    pub fn wait_sync_event(&self, event: &PtxSyncEvent) -> Result<(), PtxError> {
        self.refuse_during_capture("wait_sync_event")?;
        self.bind()?;
        // The caller's handle keeps `event` live past this call; no capture is open.
        self.owner
            .driver
            .wait_event(self.owner.stream.enqueue(1), event.event.event)?;
        Ok(())
    }

    /// Record a copy of the first `bytes` bytes of `src` (a buffer of this context) into `dst` (a buffer of
    /// a peer this context enabled with [`PtxContext::enable_peer_access`]) in the open capture, ordered
    /// after everything captured before it. The graph keeps both buffers alive.
    pub fn copy_to_peer(
        &self,
        src: &PtxBuffer,
        dst: &PtxBuffer,
        bytes: usize,
    ) -> Result<(), PtxError> {
        self.require_capture("copy_to_peer")?;
        let owned = src
            .alloc
            .owner
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.owner));
        if !owned {
            return Err(PtxError::ForeignHandle { op: "copy_to_peer" });
        }
        let reachable = dst.alloc.owner.as_ref().is_some_and(|owner| {
            owner.device == self.owner.device || self.peers.borrow().contains(&owner.ctx)
        });
        if !reachable {
            return Err(PtxError::PeerNotEnabled);
        }
        for buffer in [src, dst] {
            if bytes > buffer.byte_capacity() {
                return Err(PtxError::RangeOutOfBounds {
                    op: "copy_to_peer",
                    byte_offset: 0,
                    byte_end: bytes,
                    byte_capacity: buffer.byte_capacity(),
                });
            }
        }
        self.bind()?;
        // SAFETY: both ranges were checked against their live allocations, the copy is enqueued on this
        // context's live stream (current, bound above) in capture mode, and direct access to the
        // destination's device was enabled before the capture.
        unsafe {
            result::memcpy_dtod_async(dst.ptr(), src.ptr(), bytes, self.owner.stream.handle())
        }
        .map_err(|error| self.owner.observe(error))?;
        self.capture.retain(src);
        self.capture.retain(dst);
        OwnerCounters::bump(&self.owner.counters.peer_copies);
        Ok(())
    }

    /// Record a copy of all of `dst` from `src`, starting `src_offset` bytes into it, both buffers of this context,
    /// in the open capture: a native device-to-device copy node, ordered after everything captured before it,
    /// of any byte length and whatever either buffer's element kind. The graph keeps both buffers alive.
    pub fn copy_buffer(
        &self,
        src: &PtxBuffer,
        src_offset: u64,
        dst: &PtxBuffer,
    ) -> Result<(), PtxError> {
        self.require_capture("copy_buffer")?;
        let owned = |buffer: &PtxBuffer| {
            buffer
                .alloc
                .owner
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, &self.owner))
        };
        if !owned(src) || !owned(dst) {
            return Err(PtxError::ForeignHandle { op: "copy_buffer" });
        }
        let bytes = dst.byte_capacity();
        let window = PtxError::CopyWindow {
            src: src.byte_capacity(),
            src_offset,
            dst: bytes,
        };
        if src_offset.saturating_add(bytes as u64) > src.byte_capacity() as u64 {
            return Err(window);
        }
        // The same allocation is already its own copy from its first byte; from any other, the ranges overlap,
        // which is not a legal memcpy.
        if src.ptr() == dst.ptr() && src_offset != 0 {
            return Err(window);
        }
        if bytes == 0 || src.ptr() == dst.ptr() {
            return Ok(());
        }
        self.bind()?;
        // SAFETY: the destination range is the whole of a live allocation of this context and the source range
        // lies inside one (checked above), distinct allocations so they do not overlap, and the copy is enqueued
        // on this context's live stream (current, bound above) in capture mode; the graph retains both buffers
        // below.
        unsafe {
            result::memcpy_dtod_async(
                dst.ptr(),
                src.ptr() + src_offset as sys::CUdeviceptr,
                bytes,
                self.owner.stream.handle(),
            )
        }
        .map_err(|error| self.owner.observe(error))?;
        self.capture.retain(src);
        self.capture.retain(dst);
        Ok(())
    }

    /// A zero-filled device buffer holding `elems` native elements of `storage`, charged to `role`
    /// (Card 547a: the storage-typed, role-typed allocation the executor contract's memory service
    /// needs, instead of one allocator per dtype; mirrors `poot_wgpu_runtime::WgpuContext::alloc_storage`).
    pub fn alloc_storage(
        &self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<PtxBuffer, PtxError> {
        self.refuse_during_capture("alloc_storage")?;
        self.alloc_zeroed("alloc_storage", elems, storage, role)
    }

    /// Overwrite `len` bytes of `buf` from byte `offset`, dtype-agnostic (Card 547a: mirrors
    /// `poot_wgpu_runtime::WgpuContext::write_with`). `fill(range, out)` gets consecutive destination ranges
    /// covering `offset..offset + len` (at most [`poot_runtime_common::UPLOAD_CHUNK_BYTES`] each) and writes every byte of `out`,
    /// a pinned slot of the upload ring that is copied to the device asynchronously on this context's
    /// stream while the next is filled. The copies may still be running on return: the stream orders every
    /// later launch and readback after them. Freeing `buf` with copies still queued is sound only because
    /// the buffer's free is `cuMemFree` (synchronous: it waits for the device work using the memory), never
    /// an asynchronous free; a change to `cuMemFreeAsync` must drain the ring first.
    pub fn write_with(
        &self,
        buf: &PtxBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), PtxError> {
        self.refuse_during_capture("write_with")?;
        self.bind()?;
        let range = checked_byte_range("write_with", buf, offset, len)?;
        let dst = buf.ptr() + range.byte_offset as sys::CUdeviceptr;
        // SAFETY: `range` proved `offset..offset + len` lies inside `buf`'s live allocation of this context,
        // whose current context is bound above. No capture is open (refused above).
        unsafe {
            self.upload.borrow_mut().write(dst, len, &mut |chunk, out| {
                fill(offset + chunk.start..offset + chunk.end, out);
            })
        }
    }

    /// Read the first `out.len()` bytes of `buf`, dtype-agnostic (Card 547a: mirrors
    /// `poot_wgpu_runtime::WgpuContext::read_bytes`). Syncs the stream first so pending writes have completed.
    pub fn read_bytes(&self, buf: &PtxBuffer, out: &mut [u8]) -> Result<(), PtxError> {
        self.refuse_during_capture("read_bytes")?;
        let _range = checked_byte_range("read_bytes", buf, 0, out.len())?;
        self.synchronize()?;
        // SAFETY: `_range` proved `out.len()` lies inside `buf`'s live allocation, and the stream has
        // finished every write to it.
        unsafe { result::memcpy_dtoh_sync(out, buf.ptr()) }
            .map_err(|error| self.owner.observe(error))?;
        Ok(())
    }

    /// Read a device buffer back to host f32 (D2H). Syncs the stream first so pending writes have completed.
    pub fn download_f32(&self, b: &PtxBuffer) -> Result<Vec<f32>, PtxError> {
        self.refuse_during_capture("download_f32")?;
        self.download_elements("download_f32", b, BufferStorage::f32())
    }

    /// Read a device buffer back to host i32. The bytes are unchanged, so callers may also use this for
    /// u32 kernel buffers when they need the corresponding bit pattern (for example, the global CAS
    /// counter probe). Syncs the compute stream before the copy, matching [`Self::download_f32`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn download_i32(&self, b: &PtxBuffer) -> Result<Vec<i32>, PtxError> {
        self.refuse_during_capture("download_i32")?;
        self.download_elements("download_i32", b, BufferStorage::i32())
    }

    /// Dispatch a compiler-produced `kernel` (card 608) reading the persistent `ins` buffers and writing
    /// `out` (already allocated). `ins`/`out` are checked against `kernel`'s argument schema before
    /// anything is built (SC-002). `block` is the CUDA block shape; `threads` the per-axis logical thread
    /// counts (grid = ceil(threads / block)). Enqueues on the stream and returns without syncing (the
    /// resident fast path).
    ///
    /// Each binding's `elems` (Card 547b) is its own planned element count: the kernel ABI's `(ptr, len)` pairs
    /// carry these, never `PtxBuffer::elem_count()` - a caller with no plan of its own (a test, a probe) binds
    /// [`PtxBinding::at_base`] with the buffer's own `elem_count()`.
    pub fn dispatch_dev(
        &self,
        kernel: &CompiledKernel,
        block: [u32; 3],
        threads: [u32; 3],
        ins: &[PtxBinding<'_>],
        out: PtxBinding<'_>,
    ) -> Result<(), PtxError> {
        self.bind()?;
        check_ptx_args(kernel, ins, out.buffer)?;
        let (ptx, entry) = ptx_text_and_entry(kernel)?;
        let dynamic_shared_bytes = kernel.dynamic_shared_bytes();
        let func = self.function(ptx, entry, dynamic_shared_bytes)?;

        let args = KernelArgs::pack(&self.capture, kernel.index_width(), ins, out)?;
        let mut params = args.params();

        let grid = (
            threads[0].div_ceil(block[0].max(1)),
            threads[1].div_ceil(block[1].max(1)),
            threads[2].div_ceil(block[2].max(1)),
        );
        let block = (block[0], block[1], block[2]);

        // SAFETY: `func` belongs to a module the owner keeps loaded, and `params` follows the poot
        // NVPTX slice ABI: one `(ptr, i64 len)` pair per kernel slice parameter, each pointer a live
        // allocation of `len` elements. `args` outlives the call. The buffers stay allocated while the kernel
        // runs: an open capture retains them for its graph, and otherwise freeing a buffer (`cuMemFree`)
        // waits for the device work in flight. The kernel text is trusted to index its slices within `len`, as
        // poot-codegen's emitter does; this runtime does not verify it.
        unsafe {
            // Inside a capture the launch is recorded into the graph, and a kernel node takes no place of its own.
            let stream = if self.capture.is_open() {
                self.owner.stream.handle()
            } else {
                self.owner.stream.enqueue(1)
            };
            result::launch_kernel(func, grid, block, dynamic_shared_bytes, stream, &mut params)
                .map_err(|error| self.owner.observe(error))?;
        }
        if self.capture.is_open() {
            self.mark_capture()?;
        }
        Ok(())
    }

    /// Query driver-witnessed cooperative occupancy `(sm_count, blocks_per_sm)` for launching
    /// `kernel` with `block` threads per block (POOT-1070, spec POOT-1069). Uses the driver's own
    /// `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH` and `cuOccupancyMaxActiveBlocksPerMultiprocessor`,
    /// never constants.
    pub fn cooperative_occupancy(
        &self,
        kernel: &CompiledKernel,
        block: [u32; 3],
    ) -> Result<(u32, u32), PtxError> {
        let Some(compute_units) = self.device_caps.cooperative_launch.compute_units() else {
            return Err(PtxError::CooperativeUnsupported);
        };
        let block_threads = validate_cooperative_block(&self.device_caps, block)?;
        self.bind()?;
        let (ptx, entry) = ptx_text_and_entry(kernel)?;
        let dynamic_shared_bytes = kernel.dynamic_shared_bytes();
        let func = self.function(ptx, entry, dynamic_shared_bytes)?;
        let mut blocks_per_sm: i32 = 0;
        // SAFETY: `func` belongs to a module kept loaded by `self.owner` in this current CUDA
        // context; `blocks_per_sm` is a valid out-pointer; `block_threads` is positive and fits `i32`.
        unsafe {
            sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &mut blocks_per_sm,
                func,
                block_threads as i32,
                dynamic_shared_bytes as usize,
            )
        }
        .result()
        .map_err(|error| self.owner.observe(error))?;
        let blocks_per_cu = u32::try_from(blocks_per_sm).unwrap_or(0);
        Ok((compute_units, blocks_per_cu))
    }

    /// Launch `kernel` cooperatively via `cuLaunchCooperativeKernel` and synchronize the stream
    /// (POOT-1070, spec POOT-1069). Checks `cooperative_occupancy` before launching and refuses
    /// with [`PtxError::CooperativeUnsupported`], [`PtxError::CooperativeInvalidGeometry`], or
    /// [`PtxError::CooperativeExceedsCoResidency`] whenever co-residency cannot be guaranteed.
    ///
    /// `grid` is in blocks (`[gridDimX, gridDimY, gridDimZ]`); `block` is in threads per block.
    /// Returns `Some(PtxSpan)` when this context was opened with device timing, `None` otherwise.
    pub fn dispatch_cooperative(
        &self,
        kernel: &CompiledKernel,
        grid: [u32; 3],
        block: [u32; 3],
        ins: &[PtxBinding<'_>],
        out: PtxBinding<'_>,
    ) -> Result<Option<PtxSpan>, PtxError> {
        self.refuse_during_capture("dispatch_cooperative")?;
        if grid.contains(&0) || block.contains(&0) {
            return Err(PtxError::CooperativeInvalidGeometry {
                grid,
                workgroup: block,
            });
        }
        check_ptx_args(kernel, ins, out.buffer)?;
        let (compute_units, blocks_per_cu) = self.cooperative_occupancy(kernel, block)?;
        let requested_blocks = u64::from(grid[0])
            .saturating_mul(u64::from(grid[1]))
            .saturating_mul(u64::from(grid[2]));
        let max_blocks = compute_units.saturating_mul(blocks_per_cu);
        if max_blocks == 0 || requested_blocks > u64::from(max_blocks) {
            return Err(PtxError::CooperativeExceedsCoResidency {
                requested_blocks,
                max_blocks,
                compute_units,
                blocks_per_cu,
            });
        }
        self.bind()?;
        let (ptx, entry) = ptx_text_and_entry(kernel)?;
        let dynamic_shared_bytes = kernel.dynamic_shared_bytes();
        let func = self.function(ptx, entry, dynamic_shared_bytes)?;
        let args = KernelArgs::pack(&self.capture, kernel.index_width(), ins, out)?;
        let mut params = args.params();
        let events = if self.device_timing {
            let (start, stop) = create_event_pair(Arc::clone(&self.owner), || {
                self.owner
                    .driver
                    .create_event(sys::CUevent_flags::CU_EVENT_DEFAULT)
                    .map_err(PtxError::Driver)
            })?;
            self.owner
                .driver
                .record_event(start.event, self.owner.stream.enqueue(1))?;
            Some((start, stop))
        } else {
            None
        };
        let stream = self.owner.stream.enqueue(1);
        // SAFETY: `func` belongs to a module kept loaded by `self.owner` in this current CUDA
        // context; `params` follows the poot NVPTX slice ABI and `args` outlives the launch; the
        // stream is synchronized below before buffers can be freed.
        let status = unsafe {
            sys::cuLaunchCooperativeKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                dynamic_shared_bytes,
                stream,
                params.as_mut_ptr(),
            )
        };
        if status == sys::CUresult::CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE {
            return Err(PtxError::CooperativeExceedsCoResidency {
                requested_blocks,
                max_blocks,
                compute_units,
                blocks_per_cu,
            });
        }
        status.result().map_err(|error| self.owner.observe(error))?;
        let span = if let Some((start, stop)) = events {
            self.owner
                .driver
                .record_event(stop.event, self.owner.stream.enqueue(1))?;
            Some(PtxSpan {
                start,
                stop,
                marks: Vec::new(),
            })
        } else {
            None
        };
        self.synchronize()?;
        Ok(span)
    }

    /// Load (cached) the `CUfunction` for `entry` from the `ptx` module text, configuring
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` when `dynamic_shared_bytes > 0`.
    fn function(
        &self,
        ptx: &str,
        entry: &str,
        dynamic_shared_bytes: u32,
    ) -> Result<sys::CUfunction, PtxError> {
        let key = format!("{:016x}:{entry}", fnv1a(ptx));
        if let Some(&(func, configured)) = self.funcs.borrow().get(&key) {
            if dynamic_shared_bytes > configured {
                set_func_max_dynamic_shared_bytes(func, dynamic_shared_bytes)?;
                self.funcs
                    .borrow_mut()
                    .insert(key, (func, dynamic_shared_bytes));
            }
            return Ok(func);
        }
        let entry_c = CString::new(entry).map_err(PtxError::BadKernel)?;
        let ptx_c = CString::new(ptx).map_err(PtxError::BadKernel)?;
        // SAFETY: `ptx_c` is a NUL-terminated PTX image that outlives the call.
        let module = unsafe { result::module::load_data(ptx_c.as_ptr().cast()) }?;
        let guard = ModuleConstruction::new(module, Arc::clone(&self.owner));
        // SAFETY: `module` was just loaded and is unloaded only by `guard` or the owner.
        let func = unsafe { result::module::get_function(module, entry_c) }?;
        if dynamic_shared_bytes > 0 {
            set_func_max_dynamic_shared_bytes(func, dynamic_shared_bytes)?;
        }
        guard.finish();
        self.funcs
            .borrow_mut()
            .insert(key, (func, dynamic_shared_bytes));
        Ok(func)
    }
}

/// Validate a cooperative launch's block dimensions against `caps`, returning total threads per block.
fn validate_cooperative_block(
    caps: &poot_target::DeviceCaps,
    block: [u32; 3],
) -> Result<u32, PtxError> {
    if block.contains(&0) {
        return Err(PtxError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup: block,
        });
    }
    for (axis, &dim) in block.iter().enumerate() {
        if dim > caps.max_workgroup_size[axis] {
            return Err(PtxError::CooperativeInvalidGeometry {
                grid: [1, 1, 1],
                workgroup: block,
            });
        }
    }
    let Some(threads) = block[0]
        .checked_mul(block[1])
        .and_then(|v| v.checked_mul(block[2]))
    else {
        return Err(PtxError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup: block,
        });
    };
    if threads > caps.max_workgroup_invocations || i32::try_from(threads).is_err() {
        return Err(PtxError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup: block,
        });
    }
    Ok(threads)
}

/// Configure `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` for a kernel launching with opt-in dynamic
/// shared memory (`> 48 KiB`).
fn set_func_max_dynamic_shared_bytes(func: sys::CUfunction, bytes: u32) -> Result<(), PtxError> {
    let bytes_i32 = i32::try_from(bytes).map_err(|_| {
        PtxError::Driver(cudarc::driver::DriverError(
            sys::CUresult::CUDA_ERROR_INVALID_VALUE,
        ))
    })?;
    // SAFETY: `func` is a live `CUfunction` from a loaded module on this current CUDA context.
    unsafe {
        sys::cuFuncSetAttribute(
            func,
            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            bytes_i32,
        )
    }
    .result()
    .map_err(PtxError::Driver)
}

/// The PTX text and entry-point name of a compiler-produced `kernel` (card 608), or a typed error if it
/// was compiled for another backend.
fn ptx_text_and_entry(kernel: &CompiledKernel) -> Result<(&str, &str), PtxError> {
    match kernel.code() {
        KernelCode::Ptx(text) => Ok((text.as_ref(), kernel.entry_point())),
        _ => Err(PtxError::WrongKernelTarget {
            actual: kernel.target(),
        }),
    }
}

/// Check `ins` then `out` (inputs first, the single output last) against `kernel`'s argument schema
/// (card 608, SC-002): a release check on argument count and each buffer's native element kind, before
/// any submission.
fn check_ptx_args(
    kernel: &CompiledKernel,
    ins: &[PtxBinding<'_>],
    out: &PtxBuffer,
) -> Result<(), PtxError> {
    let elements: Vec<ElementKind> = ins
        .iter()
        .map(|b| b.buffer.element())
        .chain(std::iter::once(out.element()))
        .collect();
    poot_codegen::check_element_schema(kernel.args(), &elements)?;
    Ok(())
}

/// What one launch of `graph` takes in a stream's queue ([`crate::QUEUED_PLACE_BOUND`]): [`launch_places`] of its nodes.
fn graph_places(
    driver: driver_handle::DriverRef<'_>,
    graph: sys::CUgraph,
) -> Result<u64, PtxError> {
    Ok(launch_places(&driver.graph_node_types(graph)?))
}

/// One kernel parameter of a dispatch: a window of `buffer` that starts `offset` bytes in and holds `elems` elements
/// of the plan's own count (Card 547b), never the buffer's capacity (an arena slot's buffer can be larger than this
/// operand). The offset is a plan constant: a captured graph node carries the address it produced.
#[derive(Clone, Copy)]
pub struct PtxBinding<'a> {
    /// The buffer the kernel reads or writes.
    pub buffer: &'a PtxBuffer,
    /// Byte offset of the window in `buffer`; the bound address must keep [`poot_kernel_ir::BUFFER_PARAM_ALIGN`].
    pub offset: u64,
    /// Element count of the window.
    pub elems: usize,
}

impl<'a> PtxBinding<'a> {
    /// A window from the buffer's base holding `elems` elements.
    pub fn at_base(buffer: &'a PtxBuffer, elems: usize) -> Self {
        Self {
            buffer,
            offset: 0,
            elems,
        }
    }

    /// The device address the kernel is handed.
    fn address(&self) -> sys::CUdeviceptr {
        self.buffer.ptr() + self.offset
    }
}

/// The kernel ABI's `(ptr, i64 len)` pair per buffer, inputs then the output. Packing is the only way a
/// dispatch obtains its launch parameters, and it retains every buffer in the open capture (if any), so a
/// captured graph can never outlive a buffer whose address it recorded.
pub(crate) struct KernelArgs {
    dptrs: Vec<sys::CUdeviceptr>,
    lens: Vec<i64>,
}

impl KernelArgs {
    /// Each binding's length is its planned element count (Card 547b), never `PtxBuffer::elem_count()` (an arena
    /// slot's buffer can be larger than this particular operand's own need). A binding whose address (the buffer's
    /// plus its offset) does not sit on [`poot_kernel_ir::BUFFER_PARAM_ALIGN`] is refused (`PtxError::MisalignedBinding`): the kernels read
    /// aligned groups of a parameter on that guarantee. A kernel narrowed to 32-bit index math
    /// ([`poot_kernel_ir::IndexWidth::U32`]) is refused (`PtxError::IndexBoundExceeded`) a binding whose longest
    /// length its bound does not keep within [`poot_kernel_ir::IndexBound::U32_LIMIT`]: the planner proved the
    /// planned lengths fit, and a length past that proof would wrap the kernel's indices.
    pub(crate) fn pack(
        capture: &CaptureRetention,
        index_width: poot_kernel_ir::IndexWidth,
        ins: &[PtxBinding<'_>],
        out: PtxBinding<'_>,
    ) -> Result<Self, PtxError> {
        let bindings = || ins.iter().copied().chain(std::iter::once(out));
        if let Some((param, binding)) = bindings().enumerate().find(|(_, binding)| {
            !binding
                .address()
                .is_multiple_of(poot_kernel_ir::BUFFER_PARAM_ALIGN)
        }) {
            return Err(PtxError::MisalignedBinding {
                op: "dispatch_dev",
                param,
                address: binding.address(),
                alignment: poot_kernel_ir::BUFFER_PARAM_ALIGN,
            });
        }
        let lens = || bindings().map(|binding| binding.elems);
        if let poot_kernel_ir::IndexWidth::U32(bound) = index_width {
            let longest = lens().max().unwrap_or(0);
            if !bound.fits_u32(longest as u64) {
                return Err(PtxError::IndexBoundExceeded {
                    op: "dispatch_dev",
                    elems: longest,
                    scale: bound.scale,
                    slack: bound.slack,
                });
            }
        }
        let mut dptrs = Vec::with_capacity(ins.len() + 1);
        let mut packed_lens = Vec::with_capacity(ins.len() + 1);
        for (binding, len) in bindings().zip(lens()) {
            // The recording retains the whole buffer, whatever offset it binds.
            capture.retain(binding.buffer);
            dptrs.push(binding.address());
            packed_lens.push(
                i64::try_from(len).map_err(|_| PtxError::ElementCountTooLarge {
                    op: "dispatch_dev",
                    elements: len,
                })?,
            );
        }
        Ok(Self {
            dptrs,
            lens: packed_lens,
        })
    }

    /// `cuLaunchKernel`'s parameter array: one pointer per scalar, interleaved `(ptr, len)` per buffer. The
    /// pointers borrow `self`, which must outlive the launch call.
    pub(crate) fn params(&self) -> Vec<*mut c_void> {
        self.dptrs
            .iter()
            .zip(&self.lens)
            .flat_map(|(dptr, len)| {
                [
                    std::ptr::from_ref(dptr).cast_mut().cast::<c_void>(),
                    std::ptr::from_ref(len).cast_mut().cast::<c_void>(),
                ]
            })
            .collect()
    }
}

#[cfg(test)]
mod caps_tests {
    use super::*;
    use poot_target::{
        FragmentDtype, FragmentLayout, LaneMap, MatrixUnits, Queried, SubgroupSupport,
    };

    fn sentinel(compute_capability_major: u32) -> CudaAttributes {
        CudaAttributes {
            shared_memory_per_block: 11_111,
            shared_memory_per_block_optin: 11_110,
            shared_memory_per_multiprocessor: 102_400,
            max_grid: [22, 33, 44],
            max_block: [55, 66, 77],
            max_threads_per_block: 88,
            warp_size: 16,
            compute_capability_major,
            compute_capability_minor: 0,
            multiprocessor_count: 99,
            cooperative_launch: 1,
        }
    }

    /// POOT-1273 SC-002: an integrated device is `Host` and a discrete one `Local`, from the CUDA `INTEGRATED`
    /// attribute alone. Mutation: report `Local` for every device, and the integrated row goes red.
    #[test]
    fn the_integrated_attribute_decides_the_memory_domain() {
        assert_eq!(memory_domain_from_integrated(1), MemoryDomain::Host);
        assert_eq!(memory_domain_from_integrated(0), MemoryDomain::Local);
    }

    /// SC-003: every attribute lands in the field that names it (no two sentinels are equal, so a swap
    /// or a default substituted for a query cannot pass). Mutation: report `ptx_default()`'s 49152 LDS
    /// or its 32-lane warp, and the equality fails on that field.
    #[test]
    fn every_attribute_lands_in_its_own_caps_field() {
        let caps = caps_from_attributes(123_456, &sentinel(9));
        assert_eq!(caps.max_buffer_bytes, 123_456);
        assert_eq!(caps.lds_bytes, 11_111);
        assert_eq!(caps.max_grid, [22, 33, 44]);
        assert_eq!(caps.max_workgroup_size, [55, 66, 77]);
        assert_eq!(caps.max_workgroup_invocations, 88);
        assert_eq!(
            caps.subgroup,
            Queried::Known(SubgroupSupport::Present {
                min_size: 16,
                max_size: 16
            })
        );
        assert_eq!(caps.compute_units, poot_target::Queried::Known(99));
        assert_eq!(
            caps.cooperative_launch,
            poot_target::CooperativeLaunch::Supported { compute_units: 99 }
        );
        assert_eq!(
            caps.memory_budget_bytes,
            Some(123_456),
            "the device's total memory"
        );
        let units = caps
            .matrix_units
            .known()
            .expect("a CUDA device reports its matrix units");
        assert_eq!(
            units.iter().map(|c| c.dtype).collect::<Vec<_>>(),
            [FragmentDtype::Bf16, FragmentDtype::F16]
        );
        assert!(units.iter().all(|c| {
            c.layout == FragmentLayout::Declared(LaneMap::NvptxM16N8K16) && c.subgroup == 32
        }));
    }

    /// POOT-1760 (SC-002): `caps_from_attributes` reports `max(shared_memory_per_block,
    /// shared_memory_per_block_optin)` as `lds_bytes`, unlocking `101,376` B on `sm_120` while keeping the
    /// static floor when opt-in is smaller or zero. Mutation: drop `shared_memory_per_block_optin` from
    /// `caps_from_attributes`; the `sm_120` row drops to `49_152` and fails.
    #[test]
    fn optin_shared_memory_raises_lds_bytes_on_sm120() {
        let sm120 = CudaAttributes {
            shared_memory_per_block: 49_152,
            shared_memory_per_block_optin: 101_376,
            compute_capability_major: 12,
            compute_capability_minor: 0,
            ..sentinel(12)
        };
        assert_eq!(caps_from_attributes(1, &sm120).lds_bytes, 101_376);

        let no_optin = CudaAttributes {
            shared_memory_per_block: 49_152,
            shared_memory_per_block_optin: 0,
            ..sm120
        };
        assert_eq!(caps_from_attributes(1, &no_optin).lds_bytes, 49_152);
        let sm120_caps = caps_from_attributes(1, &sm120);
        assert!(sm120_caps.async_global_to_lds);
        assert_eq!(
            sm120_caps.lds_bytes_per_compute_unit,
            poot_target::Queried::Known(102_400)
        );
        let pre_ampere = CudaAttributes {
            shared_memory_per_multiprocessor: 0,
            ..sentinel(7)
        };
        let pre_caps = caps_from_attributes(1, &pre_ampere);
        assert!(!pre_caps.async_global_to_lds);
        assert_eq!(
            pre_caps.lds_bytes_per_compute_unit,
            poot_target::Queried::Unknown
        );
    }

    /// POOT-1486: a device's performance figures follow its compute capability: the one measured part (sm_120)
    /// is a measured entry and every other capability, minor versions included, plans with the portable prior.
    /// Mutation: key on the major version alone; the sm_121 row reads `Measured`.
    #[test]
    fn performance_figures_follow_the_compute_capability() {
        use poot_target::calibration::Calibrated;
        let calibrated = |major, minor| {
            let attrs = CudaAttributes {
                compute_capability_minor: minor,
                ..sentinel(major)
            };
            caps_from_attributes(1, &attrs).perf_calibration
        };
        assert_eq!(calibrated(12, 0), Calibrated::SM_120);
        assert_eq!(calibrated(8, 9), Calibrated::SM_89);
        assert_eq!(calibrated(8, 6), Calibrated::SM_86);
        for (major, minor) in [(8, 0), (9, 0), (12, 1)] {
            assert_eq!(
                calibrated(major, minor),
                Calibrated::Portable,
                "sm_{major}{minor}"
            );
        }
    }

    /// A pre-Ampere device is a confirmed absence of the fragments poot's kernels use.
    #[test]
    fn a_pre_ampere_device_has_no_matrix_hardware_for_poots_kernels() {
        assert_eq!(
            caps_from_attributes(1, &sentinel(7)).matrix_units,
            Queried::Known(MatrixUnits::NONE)
        );
    }

    /// POOT-1762: `dp4a.s32.s32` exists from compute capability 6.1 upward. Mutation: report
    /// `integer_dot_product: true` unconditionally; the `sm_60` row fails.
    #[test]
    fn integer_dot_product_requires_compute_capability_6_1() {
        let has_dot = |major, minor| {
            let attrs = CudaAttributes {
                compute_capability_minor: minor,
                ..sentinel(major)
            };
            caps_from_attributes(1, &attrs)
                .shader_features
                .integer_dot_product
        };
        assert!(!has_dot(5, 2));
        assert!(!has_dot(6, 0));
        assert!(has_dot(6, 1));
        assert!(has_dot(8, 0));
        assert!(has_dot(12, 0));
    }

    /// POOT-1070: `caps_from_attributes` derives `cooperative_launch` strictly from
    /// `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH` and `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`, never from compute
    /// capability constants. Mutation: report `Supported` unconditionally; the `cooperative_launch == 0`
    /// and `multiprocessor_count == 0` rows fail.
    #[test]
    fn cooperative_launch_caps_follow_cuda_driver_attribute() {
        let supported = caps_from_attributes(1, &sentinel(8));
        assert_eq!(
            supported.cooperative_launch,
            poot_target::CooperativeLaunch::Supported { compute_units: 99 }
        );
        let disabled = caps_from_attributes(
            1,
            &CudaAttributes {
                cooperative_launch: 0,
                ..sentinel(8)
            },
        );
        assert_eq!(
            disabled.cooperative_launch,
            poot_target::CooperativeLaunch::Unsupported
        );
        let zero_sm = caps_from_attributes(
            1,
            &CudaAttributes {
                multiprocessor_count: 0,
                ..sentinel(8)
            },
        );
        assert_eq!(
            zero_sm.cooperative_launch,
            poot_target::CooperativeLaunch::Unsupported
        );
        assert_eq!(
            validate_cooperative_block(&supported, [55, 1, 1]).unwrap(),
            55
        );
        assert!(matches!(
            validate_cooperative_block(&supported, [56, 1, 1]),
            Err(PtxError::CooperativeInvalidGeometry { .. })
        ));
        assert!(matches!(
            validate_cooperative_block(&supported, [10, 10, 1]),
            Err(PtxError::CooperativeInvalidGeometry { .. })
        ));
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl PtxContext {
        /// Make this context current on the calling thread. Current-context state is per-thread: `PtxContext::new` sets
        /// it on the constructing thread, but a launch from any other thread needs its own `cuCtxSetCurrent`, or
        /// every driver call fails with `CUDA_ERROR_INVALID_CONTEXT`. Call once at the top of a thread that a
        /// `PtxContext` (or a `PtxGraphExec`/`Engine<PtxDevice>` built on one) was moved into.
        ///
        /// `#[cfg(test)]` (card 549): no production caller moves a `PtxContext` across
        /// threads today, so this stays test-only until one does; see the crate doc's Threading section.
        pub(crate) fn make_current(&self) -> Result<(), PtxError> {
            // SAFETY: `owner.ctx` is the primary context this context retained; it stays alive while `owner` does.
            unsafe { result::ctx::set_current(self.owner.ctx) }?;
            Ok(())
        }
    }
}
