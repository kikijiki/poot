//! Dispatch a compiled SPIR-V kernel on wgpu (Vulkan).
//!
//! Minimal wgpu backend for the un-fused graph executor: take a `.spv` (from poot-codegen), bind N
//! storage buffers plus a `[u32; N]` length buffer (the SPIR-V length source, at binding N), dispatch
//! `ceil(threads / workgroup_size)` workgroups, and read writable buffers back. Raw SPIR-V from `llc`
//! goes through the passthrough path (naga rejects it); validity is guaranteed out-of-band by
//! `spirv-val`. The wgpu usage follows the legacy runtime (wgpu 29).
//!
//! Every `unsafe` block states the invariant it relies on in a `SAFETY:` comment (denied below).
//!
//! # Kernel contract
//!
//! An executor records with [`WgpuContext::build_cached_dispatch`] and replays with
//! [`WgpuContext::submit_cached`]; this is the one dispatch path. It takes a [`CompiledKernel`] (card 608),
//! not raw SPIR-V bytes: a valid SPIR-V module following the binding ABI above, whose every access to data binding `i` stays
//! below the element count this crate writes at `lengths[i]`, is exactly what the type's `unsafe`
//! constructor requires. wgpu's SPIR-V passthrough validates neither on its own, so an arbitrary byte
//! string could make the device read or write outside its buffers - but `CompiledKernel`'s only
//! constructor is `unsafe`, called only by `poot-codegen`, so safe code here cannot mint one:
//!
//! ```compile_fail,E0133
//! fn from_any_bytes(spv: &[u8]) -> poot_codegen::CompiledKernel {
//!     poot_codegen::CompiledKernel::new(
//!         poot_target::TargetId::Gpu(poot_target::Backend::SpirvVulkan),
//!         "main",
//!         poot_codegen::KernelCode::spirv_from_le_bytes(spv),
//!         Vec::new(),
//!         false,
//!     )
//! }
//! ```
//!
//! ```compile_fail,E0451
//! fn forge(code: poot_codegen::KernelCode) -> poot_codegen::CompiledKernel {
//!     poot_codegen::CompiledKernel {
//!         target: poot_target::TargetId::Gpu(poot_target::Backend::SpirvVulkan),
//!         entry_point: "main".into(),
//!         code,
//!         args: Vec::new().into(),
//!         has_trap: false,
//!         index_width: poot_kernel_ir::IndexWidth::Native,
//!         dynamic_shared_bytes: 0,
//!     }
//! }
//! ```
//!
//! Every dispatch checks the bound buffers' count and native element kind against
//! [`CompiledKernel::args`] before doing anything else (SC-002), returning
//! [`WgpuError::KernelArgs`] on a mismatch.

#![expect(unsafe_code, reason = "wgpu-hal interop and raw buffer views")]

mod buffer;
mod context;
mod error;
mod pipeline;
mod timestamps;

use crate::context::counters::Counter;
use crate::pipeline::{CachedPipeline, DeviceTimingAccumulator, PendingDeviceTiming, PendingFault};
pub use buffer::{WgpuBuffer, WgpuKernelArg};
#[cfg(any(test, feature = "test-support"))]
pub use context::KernelBuffer;
pub use context::{CachedDispatchRequest, Ownership};
pub use error::{DeviceLoss, WgpuError};
pub use pipeline::{CachedDispatch, DeviceTimingResult};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// A wgpu device + queue. Reusable across dispatches.
///
/// `device`/`queue` are private (card 608): the raw wgpu objects could be rewritten by safe code after
/// `poot-codegen` and this crate's own init read their limits, so external callers get no field access at
/// all (this crate's own dispatch/init/readback code, in the same module tree, still reaches them).
///
/// ```compile_fail,E0616
/// fn read(ctx: &poot_wgpu_runtime::WgpuContext) -> &wgpu::Device {
///     &ctx.device
/// }
/// ```
pub struct WgpuContext {
    /// What the device-lost callback and the bounded waits report; see [`DeviceHealth`].
    health: std::sync::Arc<DeviceHealth>,
    /// How long a wait for the device may take before it counts as hung.
    wait_timeout: std::time::Duration,
    _instance: wgpu::Instance,
    _adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    /// Whether the device has `TIMESTAMP_QUERY` (per-dispatch device time). Without it, the Card 552
    /// typed device-timing path collects nothing (FR-005).
    timestamps: bool,
    /// Card 552: whether this context was built with [`WgpuContext::new_with_device_timing`] (review
    /// F1: read by [`WgpuContext::submit_encoded`], the one submit path, not a second method).
    device_timing: Cell<bool>,
    /// Card 552: the declared bound on concurrently un-drained [`PendingDeviceTiming`]
    /// resources; `0` means unbounded (never drains early for capacity). Set once at construction.
    max_in_flight_queries: Cell<usize>,
    /// Card 552: this step's running fold of every drained [`PendingDeviceTiming`] (an early
    /// capacity-triggered drain and the step's own final drain both land here), and the index the
    /// next registered chunk's dispatches start at within the step's recording.
    drained_device_timing: RefCell<DeviceTimingAccumulator>,
    next_dispatch_index: Cell<usize>,
    /// Card 552: readback buffers registered by [`WgpuContext::submit_encoded`] under the typed path,
    /// not yet drained. Each one's `map_async` is registered without its own poll, so collecting
    /// this detail adds no synchronization beyond the step's own `synchronize()` - whichever poll
    /// (an intermediate chunk boundary, an F3 capacity drain, or the final sync) happens to satisfy
    /// it first. [`WgpuContext::discard_device_timing`] clears this (and the accumulator and index)
    /// without reading it, for a step that fails before draining (review F2).
    pending_device_timing: RefCell<Vec<PendingDeviceTiming>>,
    /// Device `max_compute_workgroups_per_dimension` (queried at init, not hardcoded). Dispatch folds
    /// a 1-D grid over this cap onto Y via [`poot_runtime_common::fold_grid`].
    max_workgroups: u32,
    /// Raw device `max_buffer_size` (queried at init from wgpu `Limits`): the largest single buffer
    /// `Device::create_buffer` will accept.
    max_buffer_size: u64,
    /// Effective single-buffer limit for allocation planning: `min(max_buffer_size,
    /// AMD_RADV_SAFE_MAX_BUFFER_BYTES)` on AMD Vulkan (RADV), else `max_buffer_size`. Queried and
    /// derived at init (Card 453 D1); see the constant's doc for the observed RADV wedge.
    effective_max_buffer_size: u64,
    /// Device `max_compute_workgroup_storage_size` (queried at init): the LDS/shared-memory budget one
    /// dispatch may use. Card 522: feeds [`WgpuContext::device_caps`].
    lds_bytes: u32,
    /// Matrix units, measured from `Adapter::cooperative_matrix_properties()` (the real
    /// `VK_KHR_cooperative_matrix` query) on a Vulkan adapter; `Unknown` on any other backend, since this
    /// crate confirms only Vulkan's property list is meaningfully populated (card 522 — corrected from an
    /// earlier adapter-name-string classifier this doc described). Only configs this backend's SPIR-V
    /// codegen lowers are reported (f16 fragments); the same silicon's bf16 WMMA is the ROCm path.
    matrix_units: poot_target::Queried<poot_target::MatrixUnits>,
    /// Active compute units, probed from AMD's Vulkan shader-core properties at init (card 653); `Unknown`
    /// where the driver exposes no such query. Feeds [`WgpuContext::device_caps`].
    compute_units: poot_target::Queried<u32>,
    /// The register file, from the same AMD shader-core properties (POOT-1447); `Unknown` where the driver
    /// exposes none. Feeds [`WgpuContext::device_caps`].
    register_file: poot_target::Queried<poot_target::RegisterFile>,
    /// The device-local memory budget the process had when the context opened
    /// ([`WgpuContext::vram_budget_bytes`], `VK_EXT_memory_budget`). Fixed at open: it is part of the
    /// planner's [`poot_target::Target`] identity, which a later query must not change under a program
    /// compiled for it. Feeds [`WgpuContext::device_caps`].
    memory_budget_bytes: Option<u64>,
    /// The calibration of this device's identity ([`poot_target::calibration::Calibration::of_vulkan_device`]):
    /// the display watchdog, the tiled-GEMM ceiling and the safe buffer size are observed facts about one
    /// device, not something a device query answers, so `Unknown` for a device nobody measured.
    calibration: poot_target::Queried<poot_target::calibration::Calibration>,
    /// Whether this device's performance figures were measured on it
    /// ([`poot_target::calibration::Calibrated::of_vulkan_device`]); a non-Vulkan adapter plans with the portable
    /// prior. Feeds [`WgpuContext::device_caps`].
    perf_calibration: poot_target::calibration::Calibrated,
    /// The optional shader features the device was granted at open. Feeds [`WgpuContext::device_caps`].
    shader_features: poot_target::ShaderFeatures,
    /// G4: compute pipelines (shader module + bind-group layout + pipeline) bucketed by kernel key and
    /// matched by the exact module they were built from (card 656), built once and reused across
    /// tokens. `RefCell` for interior mutability on the `&self` dispatch path (single-threaded, like
    /// the PTX runtime's module cache).
    pipelines: RefCell<HashMap<String, Vec<CachedPipeline>>>,
    /// G4: count of pipeline builds (cache misses) and `queue.submit` calls, so a test can assert the
    /// cache is warm (0 builds after token 0) and one submit per token (SC-002).
    pipeline_builds: Counter,
    submits: Counter,
    native_submits: Counter,
    waits: Counter,
    dispatches: Counter,
    compute_passes: Counter,
    /// Imported buffers transferred each way ([`WgpuContext::transfer_ownership`]).
    ownership_acquires: Counter,
    ownership_releases: Counter,

    /// Card 156 phase 3/4: count of `create_buffer` (`alloc_f32`), `create_buffer_init` (length/meta
    /// buffers), and `create_bind_group` calls, so a test can assert the cached decode path makes none
    /// after token 0 (SC-001). Every dispatch path increments them; a test reads the delta across the
    /// measured step, as with `pipeline_builds`/`submits`.
    buffer_allocs: Counter,
    bind_group_creates: Counter,
    length_buffer_creates: Counter,
    /// Count of device-to-host readbacks, including the final logits readback; the delta shows a replay
    /// has no intermediate router-id readback.
    readbacks: Counter,
    /// Card 375f: the subset of `readbacks` that allocated a staging buffer for the call:
    /// [`WgpuContext::download_f32`], [`WgpuContext::read_bytes`] and [`WgpuContext::download_segments_u32`]. Card
    /// 547a: every one of them always allocates its own staging buffer, so this always
    /// equals `readbacks`; a session step's delta is still the number of result downloads it makes.
    /// Separate from `buffer_allocs`, which counts graph-visible allocations that the cached-decode
    /// assertions pin at zero per step.
    readback_staging_allocs: Cell<usize>,
    /// Card 547a: live/peak bytes and allocation count by role, the one memory service every runtime
    /// now keeps (`Engine::stats().memory` reads this through [`WgpuContext::memory`] /
    /// [`WgpuBuffer`]'s own guard, not an engine-side tally).
    pub(crate) memory: poot_runtime_common::MemoryCounters,
    /// The time spent inside the context's waits for the device ([`WgpuContext::blocked_time`]).
    blocked: Cell<std::time::Duration>,
    /// Whether the device imports dma-bufs another driver allocated ([`WgpuContext::import_dma_buf`]).
    imports_dma_buf: bool,
    /// The memory domain of the adapter, read once at construction.
    memory_domain: poot_target::MemoryDomain,
    /// The PCI location of the adapter (`VK_EXT_pci_bus_info` on Vulkan), read once at construction.
    pci_address: poot_target::Queried<poot_target::PciAddress>,
    /// What the device's memory costs to use with another device, timed as it opened.
    links: poot_target::LinkCalibration,
    /// The ownership transfers that go ahead of the next submission ([`WgpuContext::transfer_ownership`]).
    ahead: RefCell<Vec<wgpu::CommandBuffer>>,
    /// The imported buffers ownership transfers have named since the queue was last drained.
    transferred: RefCell<Vec<wgpu::Buffer>>,
    /// Staging bytes queued across [`WgpuContext::write_with`] calls and the upload submissions still in
    /// flight on the device, bounded so multi-tensor loads retire completed staging instead of piling up
    /// in wgpu's pending writes and lifetime tracker.
    staging: RefCell<context::transfer::StagingWindow<wgpu::SubmissionIndex>>,
    /// Card 531c: `submit_cached` makes no
    /// per-dispatch sync, so an asserting dispatch's error word is staged here instead of read back
    /// immediately. `WgpuContext::stage_pending_faults` drains this and copies every entry into a small
    /// staging buffer as part of the next call that already syncs with the device (any `download_f32`/
    /// `download_segments_u32`/`read_bytes`/`flush_faults_and_wait` call). Real pending state, not a perf counter.
    pending_faults: RefCell<Vec<PendingFault>>,
}

#[cfg(test)]
mod tests;

pub use context::counters::{RuntimeCounterSnapshot, RuntimeCounters};
pub(crate) use context::transfer::DeviceHealth;
pub use context::transfer::{QueuedWork, WRITE_CHUNK_BYTES, WgpuContextOptions};
