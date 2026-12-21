use crate::PacketBlock;
use crate::bindings::{
    HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED, HSA_AMD_MEMORY_POOL_LOCATION_CPU,
    hsa_agent_t, hsa_amd_memory_pool_t, hsa_queue_t,
};
use crate::buffer::Pool;
use crate::error::check;
use crate::hsaco::{BoundKernarg, KernelHandle};
use crate::in_flight::InFlightBuilder;
use crate::owner::HsaRuntimeOwner;
use crate::queue::{QueueLayout, take_queue_reference};
use crate::{DeviceFault, RocmError, bindings, ffi};
use poot_runtime_common::{AllocGuard, BufferRole, MemoryCounterSnapshot};
use poot_target::MemoryDomain;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Card 125 (spec 120 FR-004/SC-004): whether a host<->device transfer into/out of
/// [`RocmContext::fine_pool`] (where every buffer + kernarg lives) can use a raw CPU pointer write or
/// needs a device DMA transfer.
///
/// - `HostWrite`: the pool is host-visible, so `ptr::copy_nonoverlapping` is valid. True on an
///   APU/unified-memory box (Strix Halo), where the fine-grained pool is a host-mapped alias of the
///   memory the GPU dispatches against.
/// - `Dma`: the pool is not host-visible (a discrete GPU's device-local memory); a raw host pointer
///   write is undefined behavior, so transfers use `hsa_amd_memory_async_copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadStrategy {
    /// Host-visible pool: transfers are a plain host write.
    HostWrite,
    /// Pool not host-visible: transfers go through an HSA asynchronous DMA copy.
    Dma,
}

/// Card 125 (spec 120 FR-004/SC-004): whether `fine_pool` can take a raw host pointer write
/// ([`UploadStrategy::HostWrite`]) or needs an HSA DMA transfer ([`UploadStrategy::Dma`]), read from its
/// `HSA_AMD_MEMORY_POOL_INFO_LOCATION` and `HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS`. Pure function of the two
/// u32s, so it is unit-checkable without an HSA context (see `tests::upload_strategy_*`).
///
/// A pool is host-writable iff it is CPU-located or carries `EXTENDED_SCOPE_FINE_GRAINED`, AMD's signal that
/// a GPU-local pool's fine-grained coherency extends to host scope. Plain `FINE_GRAINED` on a GPU-located
/// pool only guarantees device coherency and does not imply the pointer is valid in the host address space:
/// CDNA's coherent multi-GPU fabric can mark VRAM `FINE_GRAINED` without it being host-mappable, so it
/// resolves to [`UploadStrategy::Dma`].
///
/// This is distinct from [`memory_domain_for_agent`]: a discrete GPU (such as MI300X) can expose a
/// host-writable `fine_pool` while its coarse VRAM pool is device-local ([`MemoryDomain::Local`]).
pub(crate) fn upload_strategy_for_pool(location: u32, flags: u32) -> UploadStrategy {
    let host_visible = location == HSA_AMD_MEMORY_POOL_LOCATION_CPU
        || flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED != 0;
    if host_visible {
        UploadStrategy::HostWrite
    } else {
        UploadStrategy::Dma
    }
}

/// The [`MemoryDomain`] of a ROCm GPU agent, read from `HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU`
/// (`unified_memory`).
///
/// An APU allocates from unified host RAM ([`MemoryDomain::Host`]); a discrete GPU allocates its coarse
/// weight/activation/state pool from its own VRAM ([`MemoryDomain::Local`]), even when its `fine_pool` is
/// host-writable ([`UploadStrategy::HostWrite`], as observed on MI300X).
pub(crate) fn memory_domain_for_agent(unified_memory: bool) -> MemoryDomain {
    if unified_memory {
        MemoryDomain::Host
    } else {
        MemoryDomain::Local
    }
}

/// Convert `HSA_AMD_AGENT_INFO_DOMAIN` and `HSA_AMD_AGENT_INFO_BDFID` (`(bus << 8) | (device << 3) | fn`
/// in a 16-bit location ID) to a [`poot_target::PciAddress`]; `None` when `bdfid` has upper bits set.
pub(crate) fn pci_address_from_hsa(domain: u32, bdfid: u32) -> Option<poot_target::PciAddress> {
    let bdf = u16::try_from(bdfid).ok()?;
    Some(poot_target::PciAddress {
        domain,
        bus: (bdf >> 8) as u8,
        device: ((bdf >> 3) & 0x1f) as u8,
        function: (bdf & 0x7) as u8,
    })
}

/// A HSA runtime context: the loaded library, the picked GPU agent, one user-mode queue, and the
/// fine-grained pool every buffer and kernarg lives in. Single-threaded; not `Send`.
///
/// The agent, pool, upload strategy and queue are private: every raw write, DMA and dispatch relies on
/// them staying the values construction chose, and `Drop` destroys the queue. Callers read the agent
/// and strategy through accessors and cannot replace any of them:
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.queue = std::ptr::null_mut();
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.fine_pool = poot_rocm_runtime::bindings::hsa_amd_memory_pool_t { handle: 0 };
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.memory_domain = poot_target::MemoryDomain::Host;
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.upload_strategy = poot_rocm_runtime::UploadStrategy::HostWrite;
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.coarse_pool = poot_rocm_runtime::bindings::hsa_amd_memory_pool_t { handle: 0 };
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.gpu_agent = poot_rocm_runtime::bindings::hsa_agent_t { handle: 0 };
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.isa_name = "forged".to_string();
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn forge(ctx: &mut poot_rocm_runtime::RocmContext) {
///     ctx.wavefront = 0;
/// }
/// ```
pub struct RocmContext {
    /// Keep the initialized runtime alive for the context and every resource created from it.
    pub(crate) hsa: Arc<HsaRuntimeOwner>,
    /// The first GPU agent returned by `hsa_iterate_agents`; the queue, code objects and DMA copies
    /// all target it.
    pub(crate) gpu_agent: hsa_agent_t,
    /// The chosen GPU agent's ISA name (e.g. `"gfx1151"` on Strix Halo after the env override). Not
    /// `pub` (card 608): read through [`RocmContext::isa_name`], so external code cannot rewrite it after
    /// codegen reads it. `pub(crate)` so `transfer.rs`'s construction can still build the literal.
    pub(crate) isa_name: String,
    /// The chosen GPU agent's wavefront size (32 or 64), from HSA. Threaded into codegen for
    /// wave-dependent lowering (lane masks, workgroup caps) instead of a hardcoded constant. Not `pub`
    /// for the same reason as `isa_name`.
    pub(crate) wavefront: u32,
    /// The GPU agent's fine-grained pool (`EXTENDED_SCOPE_FINE_GRAINED` on gfx1151, not a CPU
    /// agent's system pool; `FINE_GRAINED` on other GPUs). Holds kernargs and `Input`/`Output`/
    /// `Meta`/`Staging` buffers; host-visible when `upload_strategy == UploadStrategy::HostWrite`,
    /// otherwise reached through `hsa_amd_memory_async_copy`.
    pub(crate) fine_pool: hsa_amd_memory_pool_t,
    /// Coarse-grained GPU device pool (Card 547a): `Weight`/`Activation`/`State` allocate here.
    /// Discovered at construction alongside `fine_pool` but previously discarded after its one-time
    /// `SIZE` query (`vram_total_bytes`); now stored and used directly. Not assumed host-visible: every
    /// write/read bridges through a pinned host staging buffer and a device-to-device
    /// `hsa_amd_memory_async_copy` ([`RocmContext::upload_bytes_role_aware`]/
    /// [`RocmContext::download_bytes_role_aware`]), never a raw host pointer write, regardless of what
    /// this pool's own location/flags report (the gfx1151 host-mappability risk the card names).
    pub(crate) coarse_pool: hsa_amd_memory_pool_t,
    /// The [`MemoryDomain`] of `gpu_agent`, decided once at construction from its APU property
    /// ([`memory_domain_for_agent`]): `Host` for a unified-memory APU, `Local` for a discrete GPU.
    pub(crate) memory_domain: MemoryDomain,
    /// How host<->device transfers reach `fine_pool`, decided once at construction from its location and
    /// global flags ([`upload_strategy_for_pool`]): gates raw pointer writes vs `hsa_amd_memory_async_copy`
    /// DMA independently of [`Self::memory_domain`].
    pub(crate) upload_strategy: UploadStrategy,
    /// The PCI location of `gpu_agent` (`HSA_AMD_AGENT_INFO_DOMAIN` and `HSA_AMD_AGENT_INFO_BDFID`), read once
    /// at construction.
    pub(crate) pci_address: poot_target::Queried<poot_target::PciAddress>,
    /// The context's one HSA queue, an ordinary MULTI queue. Destroyed (or leaked when poisoned) by
    /// `Drop`.
    pub(crate) queue: *mut hsa_queue_t,
    /// Lazily created `HSA_QUEUE_TYPE_COOPERATIVE` queue for [`Self::dispatch_cooperative`]. Null
    /// until the first cooperative launch; destroyed (or leaked when poisoned) by `Drop`.
    pub(crate) cooperative_queue: std::cell::Cell<*mut hsa_queue_t>,
    /// `HSA_AMD_MEMORY_POOL_INFO_SIZE` of the GPU's coarse-grained pool, cached at construction
    /// (capacity is fixed for the process lifetime). A single pool's size, not a sum over every
    /// global pool the agent owns (see [`RocmContext::new`] on the double-counting pitfall). The
    /// card 030 VRAM budget; see [`Self::vram_budget_bytes`]. 0 if the SIZE query failed (the budget then
    /// reports unavailable).
    pub(crate) vram_total_bytes: u64,
    /// The GPU agent is an APU: its memory is the host's RAM, so a device allocation takes memory the
    /// host cannot use ([`RocmContext::vram_free_bytes`]). `HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU`, read at
    /// construction.
    pub(crate) unified_memory: bool,
    /// `HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT` of the GPU agent, cached at construction (card 653);
    /// `None` if the query failed ([`Self::device_caps`] then reports the ROCm default).
    pub(crate) compute_units: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES` of the GPU agent, cached at construction (POOT-1070).
    pub(crate) cooperative_queues: bool,
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT` of the GPU agent, cached at construction.
    pub(crate) cooperative_compute_units: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU` of the GPU agent, cached at construction.
    pub(crate) max_waves_per_cu: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU` of the GPU agent, cached at construction.
    pub(crate) simds_per_cu: Option<u32>,
    /// The launch limits the GPU agent reports (workgroup and grid extents, group-segment size), read at
    /// open. [`Self::device_caps`] reports them; a failed query fails the open, it is never defaulted.
    pub(crate) limits: crate::discovery::AgentLimits,
    /// Work a timed-out wait left in flight, and the poison flag that follows it.
    pub(crate) timeouts: TimeoutLeaks,
    /// Replays enqueued and not yet completed, oldest first ([`RocmContext::enqueue_block`]);
    /// [`RocmContext::synchronize`] completes them.
    pub(crate) pending: Mutex<Vec<PendingSubmission>>,
    /// The pinned staging ring coarse-pool writes go through ([`RocmContext::ring_write`]); drained ahead
    /// of any submission, synchronize and DMA. Its copies' signals are also listed in the runtime owner,
    /// which is what a free waits on.
    pub(crate) upload_ring: Mutex<crate::upload::UploadRing>,
    /// Read-only pinned zero buffer used by [`RocmContext::zero_fill`] for non-host-addressable
    /// pools (`Pool::Coarse`, and `Pool::Fine` under `UploadStrategy::Dma`). Lazily allocated and
    /// grown up to [`crate::upload::ZERO_CHUNK_BYTES`]; never mutated after creation, so multiple
    /// concurrent `hsa_amd_memory_async_copy` chunks may read it simultaneously.
    pub(crate) zero_source: Mutex<Option<std::rc::Rc<StagingBuffer>>>,
    /// How many times the host waited on an enqueued batch's completion signal
    /// ([`RocmContext::batch_waits`]).
    pub(crate) batch_waits: Arc<std::sync::atomic::AtomicU64>,
    /// How many dispatches were checked ([`RocmContext::dispatch_checks`]).
    pub(crate) dispatch_checks: std::sync::atomic::AtomicU64,
    /// Nanoseconds the host has spent in the context's waits on signals and on queue space
    /// ([`RocmContext::blocked_time`]).
    pub(crate) blocked_nanos: std::sync::atomic::AtomicU64,
    /// The bounded-wait ceiling every `wait_completion_bounded`/`synchronize`/queue-space wait reads
    /// (Card 548): typed construction-time configuration, never an environment read in
    /// library code (`poot/AGENTS.md`). Set once, from [`RocmContextOptions`], at construction.
    pub(crate) wait_timeout: std::time::Duration,
    /// `Some` when constructed with [`RocmContextOptions::device_timing`].
    pub(crate) device_timing: Option<DeviceTiming>,
    /// Link costs measured at open (`calibrate` in `external.rs`); `None` only before calibration finishes
    /// or in unit-test fake contexts.
    pub(crate) links: Option<poot_target::LinkCalibration>,
    /// Count of host-mapped `write_with` closures currently holding `&mut [u8]` on this context:
    /// nonzero refuses re-entrant queue submissions that could race with the active host slice.
    pub(crate) active_host_writes: std::cell::Cell<usize>,
}

/// RAII counter for active host-mapped `write_with` closures on a [`RocmContext`].
pub(crate) struct ContextHostWriteGuard<'a> {
    active: &'a std::cell::Cell<usize>,
}

impl Drop for ContextHostWriteGuard<'_> {
    fn drop(&mut self) {
        self.active.set(self.active.get().saturating_sub(1));
    }
}

/// Construction-time options for [`RocmContext::new_with_options`] (Card 548). [`RocmContext::new`]
/// uses [`Self::default`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmContextOptions {
    /// Wall-clock bound for every bounded HSA wait (`wait_completion_bounded`, the `synchronize`
    /// read-index spin, the publisher's queue-space wait): a hang detector, not a latency bound.
    /// [`Self::default`] is 600s.
    pub wait_timeout: std::time::Duration,
    /// Whether the queue's profiler is enabled and every replayed packet carries its own completion
    /// signal, so [`RocmContext::dispatch_spans`] reports each dispatch's device start and end
    /// (POOT-1079). Off by default: a profiled replay creates, waits on and reads one signal per
    /// packet instead of one per batch, so it is diagnostic, never throughput evidence.
    pub device_timing: bool,
    /// What the launcher put in `HSA_ALLOCATE_QUEUE_DEV_MEM`: `None` when it is unset, `Some(true)` when it
    /// is `1` (ROCr then puts the packet ring in device memory), `Some(false)` for any other value. ROCr
    /// reads the variable itself, once, when it loads; the library never reads the environment, so the
    /// process edge that exports (or inherits) it reports it here. The queue is a system-memory ring, so any
    /// set value is refused ([`RocmError::DeviceMemoryRing`]).
    pub device_ring_override: Option<bool>,
}

impl Default for RocmContextOptions {
    fn default() -> Self {
        Self {
            wait_timeout: std::time::Duration::from_secs(600),
            device_timing: false,
            device_ring_override: None,
        }
    }
}

/// One dispatch's device execution window, in the system-timestamp clock domain
/// (`hsa_amd_profiling_dispatch_time_t` ticks converted with `HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY`).
/// Only the difference between two instants of this clock means anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchSpan {
    /// Start of the dispatch's device execution, on the system-timestamp clock.
    pub start: std::time::Duration,
    /// End of the dispatch's device execution, on the same clock.
    pub end: std::time::Duration,
}

impl DispatchSpan {
    /// The dispatch's device duration (`end - start`, zero if the clock reported them reversed).
    pub fn duration(&self) -> std::time::Duration {
        self.end.saturating_sub(self.start)
    }
}

/// A system-timestamp tick count as a [`Duration`](std::time::Duration) at `ticks_per_second`.
pub(crate) fn ticks_to_duration(ticks: u64, ticks_per_second: u64) -> std::time::Duration {
    let nanos = u128::from(ticks) * 1_000_000_000 / u128::from(ticks_per_second.max(1));
    std::time::Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// Device-timing state of a context built with [`RocmContextOptions::device_timing`].
pub(crate) struct DeviceTiming {
    /// `HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY`, read once at construction.
    pub(crate) ticks_per_second: u64,
    /// Spans of the dispatches completed since the last [`RocmContext::clear_dispatch_spans`], in
    /// submission order.
    pub(crate) spans: Mutex<Vec<DispatchSpan>>,
}

/// RAII guard pairing a successful `hsa_init()` with `hsa_shut_down()` on every early return out of
/// `RocmContext::new_with_options` between the two calls.
///
/// `Drop for HsaRuntimeOwner` normally runs `hsa_shut_down`, but it exists only once a full
/// `RocmContext` is built. An early `?` in `new_with_options` (no GPU agent, a missing memory pool, ...)
/// would skip to dropping `Hsa`, whose library handle unconditionally `dlclose`s the library.
/// `hsa_init` can start HSA-internal worker threads, and dlclose-ing under a running one segfaults
/// (reproduced from `RocmContext::new()`'s `NoGpuAgent` path with the device hidden). The guard is
/// disarmed right before the final `Ok`, where the shared runtime owner takes over.
pub(crate) struct HsaShutdownGuard {
    pub(crate) shut_down: ffi::HsaShutDown,
    pub(crate) armed: bool,
}

impl Drop for HsaShutdownGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: armed only between a successful `hsa_init` and the hand-over to the runtime owner,
            // while the library stays loaded (`Hsa` drops after this guard).
            unsafe {
                let _ = (self.shut_down)();
            }
        }
    }
}

/// A pinned host range: `hsa_amd_memory_lock` at construction, `hsa_amd_memory_unlock` on drop. Only
/// runtime-owned memory is pinned (a [`StagingBuffer`]), never a caller's slice, so an abandoned range
/// and the memory under it can both move to the [`TimeoutLeaks`] list, which never drops them.
pub(crate) struct PinnedHostRange {
    hsa: Arc<HsaRuntimeOwner>,
    host_ptr: *mut c_void,
    agent_ptr: *mut c_void,
}

impl PinnedHostRange {
    /// The agent-accessible address of the pinned range (the `hsa_amd_memory_lock` output).
    pub(crate) fn agent_ptr(&self) -> *mut c_void {
        self.agent_ptr
    }
}

impl Drop for PinnedHostRange {
    fn drop(&mut self) {
        // SAFETY: `host_ptr` was locked by `dma_staging` and is unlocked once, here, before its
        // `StagingBuffer` frees the memory; an abandoned range is never dropped.
        let status = unsafe { (self.hsa.funcs.hsa_amd_memory_unlock)(self.host_ptr) };
        if status != bindings::HSA_STATUS_SUCCESS {
            tracing::warn!(
                status = format_args!("0x{status:x}"),
                "hsa_amd_memory_unlock failed (leaking the lock)"
            );
        }
    }
}

/// Runtime-owned host bytes pinned for one DMA transfer. The engine copies into or out of it; the
/// caller's slice is touched only by the host, before submission or after proven completion. If the
/// copy's wait times out, the staging buffer moves to the [`TimeoutLeaks`] list, so the engine never
/// writes memory the caller has freed or reused.
pub(crate) struct StagingBuffer {
    /// Declared before `bytes`, so the range is unlocked before its memory is freed.
    pin: PinnedHostRange,
    bytes: Box<[u8]>,
}

impl StagingBuffer {
    /// The agent-accessible address of the staging bytes.
    pub(crate) fn agent_ptr(&self) -> *mut c_void {
        self.pin.agent_ptr()
    }

    /// The host address of the staging bytes, which the transfer reads or writes on the host.
    pub(crate) fn host_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl RocmContext {
    /// A zeroed, pinned, runtime-owned staging buffer of `size` bytes for one DMA transfer (Card 125,
    /// FR-004/SC-004): `hsa_amd_memory_lock` makes it a valid `hsa_amd_memory_async_copy` source or
    /// destination for `self.gpu_agent`, and the pin is released when the buffer drops. Card 602: only
    /// runtime-owned memory is pinned, never a caller's slice.
    pub(crate) fn dma_staging(&self, size: usize) -> Result<StagingBuffer, RocmError> {
        let mut bytes = vec![0u8; size].into_boxed_slice();
        let host_ptr: *mut c_void = bytes.as_mut_ptr().cast();
        let mut agent = self.gpu_agent;
        let mut locked: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host_ptr` addresses `size` bytes owned by `bytes`, which the returned buffer keeps
        // alive and unmoved (a boxed slice) until after the pin is released; `agent` and `locked` are
        // valid for the call.
        unsafe {
            check((self.hsa.funcs.hsa_amd_memory_lock)(
                host_ptr,
                size,
                &mut agent,
                1,
                &mut locked,
            ))?;
        }
        let pin = PinnedHostRange {
            hsa: Arc::clone(&self.hsa),
            host_ptr,
            agent_ptr: locked,
        };
        Ok(StagingBuffer { pin, bytes })
    }
}

/// Whether the device may still reference resources of one runtime. Shared by a [`RocmContext`] and
/// every allocation and module created from it, and set when a bounded wait times out. A kernarg holds
/// raw device addresses, so the runtime cannot tell which allocations or code objects a hung packet
/// uses; once set, no [`Drop`] of that runtime frees an allocation or destroys an executable.
#[derive(Clone, Default)]
pub(crate) struct DevicePoison(Arc<PoisonState>);

/// The shared state behind [`DevicePoison`]: the flag, and the fault that set it when the device
/// reported one. HSA callback threads write it, so it holds no allocation and takes no lock.
#[derive(Default)]
pub(crate) struct PoisonState {
    poisoned: std::sync::atomic::AtomicBool,
    fault: std::sync::OnceLock<DeviceFault>,
}

impl PoisonState {
    /// Record the device's own report of a fault and poison. The first fault is kept: later ones are
    /// consequences of it.
    pub(crate) fn lose(&self, fault: DeviceFault) {
        let _ = self.fault.set(fault);
        self.poisoned.store(true, Ordering::Release);
    }

    /// The state behind a pointer [`DevicePoison::queue_callback_data`] produced.
    ///
    /// # Safety
    ///
    /// `data` came from `queue_callback_data` and its reference has not been released.
    pub(crate) unsafe fn from_callback_data<'a>(data: *mut c_void) -> &'a Self {
        // SAFETY: caller contract.
        unsafe { &*(data as *const Self) }
    }
}

impl DevicePoison {
    pub(crate) fn poison(&self) {
        self.0.poisoned.store(true, Ordering::Release);
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.poisoned.load(Ordering::Acquire)
    }

    /// The fault the device reported, if it did: a poison without one is a timeout or another host
    /// decision.
    pub(crate) fn fault(&self) -> Option<DeviceFault> {
        self.0.fault.get().copied()
    }

    pub(crate) fn downgrade(&self) -> std::sync::Weak<PoisonState> {
        Arc::downgrade(&self.0)
    }

    /// The `data` pointer of the queue's error callback. It owns one reference to the state, because
    /// a queue that is leaked after a poison can still call back: [`TimeoutLeaks`] gives the
    /// reference back only when it destroyed the queue.
    pub(crate) fn queue_callback_data(&self) -> *mut c_void {
        Arc::into_raw(Arc::clone(&self.0)) as *mut c_void
    }

    /// Return the reference [`Self::queue_callback_data`] took.
    ///
    /// # Safety
    ///
    /// The queue was created with that pointer, is destroyed, and the reference was not yet released.
    unsafe fn release_queue_callback_data(&self) {
        // SAFETY: caller contract; the pointer is the one `Arc::into_raw` returned for this state.
        drop(unsafe { Arc::from_raw(Arc::as_ptr(&self.0)) });
    }
}

/// What a copy still references besides its completion signal: the runtime-owned staging buffer.
/// Allocations and code objects are not listed: they stay alive through [`DevicePoison`].
#[derive(Default)]
pub(crate) struct Held {
    pub(crate) staging: Option<StagingBuffer>,
    /// A shared read-only pinned staging buffer (the zero source) held by an abandoned zero copy.
    pub(crate) shared_staging: Option<std::rc::Rc<StagingBuffer>>,
    /// The block of an enqueued batch: until the batch completes, its packets run its kernels' code
    /// objects and read its kernargs and the data buffers they address.
    pub(crate) block: Option<PacketBlock>,
    /// The completion signals of an enqueued batch's non-final packets, present only on a context
    /// built with [`RocmContextOptions::device_timing`]; the batch's own signal belongs to its final
    /// packet. Handles, not owners: destroyed only after proven completion, leaked with the rest of an
    /// abandoned submission.
    pub(crate) dispatch_signals: Vec<bindings::hsa_signal_t>,
}

/// One enqueued batch: the completion signal of its last packet (created at 1, dropped to 0 by the
/// packet) and what its packets still read.
pub(crate) struct PendingSubmission {
    pub(crate) signal: bindings::hsa_signal_t,
    pub(crate) held: Held,
}

impl std::fmt::Debug for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Held")
            .field(
                "staging_bytes",
                &self.staging.as_ref().map(StagingBuffer::len),
            )
            .field(
                "shared_staging_bytes",
                &self.shared_staging.as_ref().map(|s| s.len()),
            )
            .field("dispatches", &self.block.as_ref().map(PacketBlock::len))
            .field("dispatch_signals", &self.dispatch_signals.len())
            .finish()
    }
}

/// A completion signal and the resources of a submission whose bounded wait gave up. The device may
/// still decrement the signal and use the staging buffer, so neither is released.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the signal is owned so it is never released; only the tests read it"
    )
)]
pub(crate) struct Abandoned {
    pub(crate) signal: bindings::hsa_signal_t,
    pub(crate) held: Held,
}

impl From<PendingSubmission> for Abandoned {
    fn from(batch: PendingSubmission) -> Self {
        Self {
            signal: batch.signal,
            held: batch.held,
        }
    }
}

/// Why a bounded wait gave up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitFailure {
    /// The device reported this fault, so what was waited for will not happen.
    Lost(DeviceFault),
    /// The completion signal turned negative (`hsa_ext_amd.h`'s asynchronous error indication).
    SignaledError(i64),
    /// The wait bound elapsed first.
    TimedOut,
}

/// Ownership record of every timed-out wait. A timeout cannot prove the packet or copy finished, so
/// the signal and staging buffer move here instead of being freed, and the runtime is poisoned: no
/// later submission touches the queue, and no allocation, code object or queue of the runtime is
/// released. The record is never dropped. Retry and recovery are out of scope.
///
/// Per resource (Card 602): completion signal, staging buffer and pinned range are listed here; the
/// queue is listed here when the context drops; allocations and code objects are leaked in place by
/// their own `Drop`, which reads [`DevicePoison`]. No path aborts.
#[derive(Default)]
pub(crate) struct TimeoutLeaks {
    poison: DevicePoison,
    abandoned: Mutex<Vec<Abandoned>>,
    queues: Vec<*mut hsa_queue_t>,
    /// Whether a queue was created with this poison's callback reference.
    callback_armed: bool,
}

impl TimeoutLeaks {
    pub(crate) fn poison(&self) {
        self.poison.poison();
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poison.is_poisoned()
    }

    /// The fault the device reported, if it did.
    pub(crate) fn fault(&self) -> Option<DeviceFault> {
        self.poison.fault()
    }

    /// The poison flag that allocations and modules created from this context share.
    pub(crate) fn device_poison(&self) -> DevicePoison {
        self.poison.clone()
    }

    /// Hand out the queue error callback's `data`, which the queue then holds until it is destroyed.
    pub(crate) fn arm_queue_callback(&mut self) -> *mut c_void {
        self.callback_armed = true;
        self.poison.queue_callback_data()
    }

    /// Take ownership of an abandoned submission and poison the context.
    pub(crate) fn abandon(&self, abandoned: Abandoned) {
        self.abandoned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(abandoned);
        self.poison();
    }

    /// Call `visit` for every kernel dispatch of the abandoned submissions, with its bound kernarg.
    pub(crate) fn for_each_abandoned_dispatch(
        &self,
        mut visit: impl FnMut(&KernelHandle, &BoundKernarg),
    ) {
        let abandoned = self
            .abandoned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for submission in abandoned.iter() {
            for (kernel, bound) in submission.held.block.iter().flat_map(PacketBlock::held) {
                visit(kernel, bound);
            }
        }
    }

    /// Release the context's queue: destroy it when healthy, or keep it when poisoned, since a packet
    /// may still be in flight on it.
    pub(crate) fn retire_queue<R>(
        &mut self,
        queue: &mut *mut hsa_queue_t,
        destroy: impl FnOnce(*mut hsa_queue_t) -> R,
    ) {
        let Some(queue) = take_queue_reference(queue) else {
            return;
        };
        if self.is_poisoned() {
            self.queues.push(queue);
        } else {
            destroy(queue);
        }
    }
}

impl Drop for TimeoutLeaks {
    fn drop(&mut self) {
        // The device may still use every listed resource, so none is released. This leaks for the
        // rest of the process, bounded by what a hung device held.
        let abandoned = std::mem::take(
            self.abandoned
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        std::mem::forget(abandoned);
        std::mem::forget(std::mem::take(&mut self.queues));
        // The queue was destroyed unless it is on the leak list, and a destroyed queue cannot call
        // back; a leaked one keeps the reference with it.
        if self.callback_armed && !self.is_poisoned() {
            // SAFETY: the callback was armed for this poison's queue, which is destroyed (not poisoned).
            unsafe { self.poison.release_queue_callback_data() };
        }
    }
}

impl RocmContext {
    /// Whether `pool` is directly addressable by the host (the fine pool under
    /// [`UploadStrategy::HostWrite`]). Coarse-pool allocations and discrete-GPU fine-pool
    /// allocations are not host-addressable and use DMA transfers.
    pub(crate) fn is_host_addressable(&self, pool: Pool) -> bool {
        pool == Pool::Fine && self.upload_strategy() == UploadStrategy::HostWrite
    }

    pub(crate) fn enter_host_write(&self) -> ContextHostWriteGuard<'_> {
        self.active_host_writes
            .set(self.active_host_writes.get() + 1);
        ContextHostWriteGuard {
            active: &self.active_host_writes,
        }
    }

    pub(crate) fn ensure_no_active_host_write(&self, op: &'static str) -> Result<(), RocmError> {
        if self.active_host_writes.get() != 0 {
            return Err(RocmError::ReentrantBufferAccess { op });
        }
        Ok(())
    }

    /// The native HSA pool handle `pool` names (Card 547a scope).
    pub(crate) fn native_pool(&self, pool: Pool) -> hsa_amd_memory_pool_t {
        match pool {
            Pool::Coarse => self.coarse_pool,
            Pool::Fine => self.fine_pool,
        }
    }

    /// Record one allocation of `bytes` under `role` and return the guard that releases it (Card
    /// 547a): the one place every allocation primitive in this crate charges the shared
    /// [`poot_runtime_common::MemoryCounters`].
    pub(crate) fn tag_alloc(&self, role: BufferRole, bytes: usize) -> AllocGuard {
        self.hsa.memory.record_alloc(role, bytes as u64)
    }

    /// Live/peak bytes and allocation count by role (Card 547a): the one memory service's view of
    /// this context.
    pub fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.hsa.memory.snapshot_all()
    }

    /// The chosen GPU agent's ISA name (e.g. `"gfx1151"` on Strix Halo after the env override). Read-only
    /// (card 608): see the struct doc.
    pub fn isa_name(&self) -> &str {
        &self.isa_name
    }

    /// The chosen GPU agent's wavefront size (32 or 64), from HSA. Read-only (card 608): see the struct
    /// doc.
    pub fn wavefront(&self) -> u32 {
        self.wavefront
    }

    /// The device-capability descriptor the planner reads (card 522). The wavefront size, VRAM total,
    /// compute-unit count, tensor-core family, workgroup and grid limits and the workgroup-local (LDS) size
    /// are this agent's own HSA queries, taken at open. The display watchdog and the card-095 tiled-GEMM
    /// miscompile are wgpu/RADV codegen-path defects this backend does not share (HSA queues dispatches on
    /// hardware with no host display-refresh TDR), so both are absent here.
    pub fn device_caps(&self) -> poot_target::DeviceCaps {
        caps_from_agent(&self.agent_probe())
    }

    pub(crate) fn agent_probe(&self) -> AgentProbe<'_> {
        AgentProbe {
            vram_total_bytes: self.vram_total_bytes,
            isa_name: &self.isa_name,
            wavefront: self.wavefront,
            compute_units: self.compute_units,
            cooperative_queues: self.cooperative_queues,
            cooperative_compute_units: self.cooperative_compute_units,
            max_waves_per_cu: self.max_waves_per_cu,
            simds_per_cu: self.simds_per_cu,
            limits: self.limits,
        }
    }

    /// Driver-witnessed `(cooperative_compute_units, blocks_per_cu)` guaranteed co-resident for
    /// launching `kernel` with `workgroup` threads per block (POOT-1070, spec POOT-1069).
    pub fn cooperative_occupancy(
        &self,
        kernel: &KernelHandle,
        workgroup: [u32; 3],
    ) -> Result<(u32, u32), RocmError> {
        cooperative_occupancy_from_probe(
            &self.agent_probe(),
            workgroup,
            kernel.group_segment_size(),
            kernel.vgpr_count(),
        )
    }

    /// Return the context's `HSA_QUEUE_TYPE_COOPERATIVE` queue, creating and validating it on first
    /// use. Refuses with [`RocmError::CooperativeUnsupported`] when the agent does not report
    /// cooperative queues.
    pub(crate) fn get_or_create_cooperative_queue(&self) -> Result<*mut hsa_queue_t, RocmError> {
        let existing = self.cooperative_queue.get();
        if !existing.is_null() {
            return Ok(existing);
        }
        if !self.cooperative_queues || self.cooperative_compute_units.unwrap_or(0) == 0 {
            return Err(RocmError::CooperativeUnsupported);
        }
        let request = crate::queue::QueueRequest {
            queue_type: bindings::HSA_QUEUE_TYPE_COOPERATIVE,
            size: 64,
        };
        let mut queue: *mut hsa_queue_t = std::ptr::null_mut();
        // SAFETY: `gpu_agent` belongs to the initialized runtime; `queue` is a valid out-pointer.
        // ROCr serves `HSA_QUEUE_TYPE_COOPERATIVE` from the agent's GWS cooperative queue.
        let status = unsafe {
            (self.hsa.funcs.hsa_queue_create)(
                self.gpu_agent,
                request.size,
                request.queue_type,
                None,
                std::ptr::null_mut(),
                0,
                0,
                &mut queue,
            )
        };
        if status != bindings::HSA_STATUS_SUCCESS {
            let _ = crate::queue::destroy_queue_reference(&mut queue, |acquired| {
                // SAFETY: `acquired` is a non-null queue returned by the failed create, destroyed once.
                unsafe { (self.hsa.funcs.hsa_queue_destroy)(acquired) }
            });
            check(status)?;
        }
        let guard = crate::queue::QueueInitGuard::new(queue, |acquired| {
            // SAFETY: newly created unused cooperative queue destroyed on early error.
            unsafe {
                let _ = (self.hsa.funcs.hsa_queue_destroy)(acquired);
            }
        });
        if guard.as_ptr().is_null() {
            return Err(RocmError::QueueContract(crate::QueueViolation::Null));
        }
        // SAFETY: `guard.as_ptr()` is a non-null live queue just returned by `hsa_queue_create`.
        let q_layout = unsafe { &*(guard.as_ptr() as *const QueueLayout) };
        let actual = crate::queue::QueueProperties::from(q_layout);
        crate::queue::validate_created_queue(request, actual)?;
        if self.device_timing.is_some() {
            // SAFETY: `guard.as_ptr()` is a live validated queue with no packet in flight.
            unsafe {
                check((self.hsa.funcs.hsa_amd_profiling_set_profiler_enabled)(
                    guard.as_ptr(),
                    1,
                ))?;
            }
        }
        let raw = guard.into_raw();
        self.cooperative_queue.set(raw);
        Ok(raw)
    }

    /// This device's memory topology: the agent's memory domain, host memory size, PCI location, dma-buf export
    /// capability on unified-memory (`Host`) devices, and the link costs measured at open.
    pub fn memory_topology(&self) -> poot_target::MemoryTopology {
        let mut topology = poot_runtime_common::host_memory::memory_topology(self.memory_domain)
            .at_pci(self.pci_address);
        if self.memory_domain == MemoryDomain::Host {
            topology.share.export = &[poot_target::ShareMechanism::DmaBuf];
        }
        if let Some(links) = self.links {
            topology = topology.calibrated(links);
        }
        topology
    }

    /// The context queue's fixed `hsa_queue_t` fields (ring base, doorbell, size, id).
    pub(crate) fn queue_layout(&self) -> &QueueLayout {
        // SAFETY: `queue` is non-null and live from construction until `Drop` (it is private and set
        // only there), `QueueLayout` mirrors `hsa_queue_t`, and the runtime never writes those fields
        // after creation, so a shared reference for `&self`'s lifetime is valid.
        unsafe { &*(self.queue as *const QueueLayout) }
    }

    /// Whether an earlier bounded wait timed out. A poisoned context refuses every later submission.
    pub fn is_poisoned(&self) -> bool {
        self.timeouts.is_poisoned()
    }

    /// Refuse `op` on a poisoned context, with [`Self::refusal`]'s error. Every entry point that touches
    /// the queue or the DMA engine checks this first.
    pub fn ensure_not_poisoned(&self, op: &'static str) -> Result<(), RocmError> {
        if !self.is_poisoned() {
            return Ok(());
        }
        Err(self.refusal(op))
    }

    /// Synchronize the context queue for a step abort and check for any device fault that poisoned
    /// the context during or before the drain (CR30). A fault can arrive as the read index catches
    /// up so `synchronize` itself succeeds; checking poison afterward ensures callers learn of it.
    pub fn abort_drain(&self) -> Result<(), RocmError> {
        self.synchronize()?;
        self.ensure_not_poisoned("abort")
    }

    /// Why this poisoned context refuses `op`: [`RocmError::DeviceLost`] whenever the device reported a
    /// fault, whichever call asks and however many asked before, and [`RocmError::ContextPoisoned`] for a
    /// poison without one (a timed-out wait). A fault arrives on an HSA thread at any moment, with or
    /// without batches pending, and a caller may discard an error, so no call's answer uses it up.
    pub(crate) fn refusal(&self, op: &'static str) -> RocmError {
        match self.timeouts.fault() {
            Some(fault) => self.device_lost(fault),
            None => RocmError::ContextPoisoned { op },
        }
    }

    /// The error of a wait that gave up on `unfinished`. All of it moves to the leak list, which poisons
    /// the context, before the error is built, so a loss is reported once, over everything abandoned.
    /// `tag` names the wait in a timeout or async signal error.
    pub(crate) fn give_up(
        &self,
        failure: WaitFailure,
        tag: &'static str,
        unfinished: impl IntoIterator<Item = Abandoned>,
    ) -> RocmError {
        self.timeouts.poison();
        for submission in unfinished {
            self.timeouts.abandon(submission);
        }
        match failure {
            WaitFailure::Lost(fault) => self.device_lost(fault),
            WaitFailure::SignaledError(signal_value) => match self.timeouts.fault() {
                Some(fault) => self.device_lost(fault),
                None => RocmError::AsyncSignalError {
                    op: tag,
                    signal_value,
                },
            },
            WaitFailure::TimedOut => match self.timeouts.fault() {
                Some(fault) => self.device_lost(fault),
                None => RocmError::QueueWaitTimeout(self.wait_timeout.as_secs(), tag),
            },
        }
    }

    /// Build an [`InFlightReport`](crate::InFlightReport) over every pending or already-abandoned
    /// batch of this context. Moving any remaining pending batches onto the leak list ensures the
    /// report covers every dispatch not proven complete.
    pub(crate) fn in_flight_report(&self, fault: Option<DeviceFault>) -> crate::InFlightReport {
        let pending = std::mem::take(&mut *self.lock_pending());
        for batch in pending {
            self.timeouts.abandon(batch.into());
        }
        let mut report = InFlightBuilder::default();
        self.timeouts.for_each_abandoned_dispatch(|kernel, bound| {
            report.record(self, fault, kernel, bound);
        });
        report.finish()
    }

    /// The error of a device lost to `fault`, the one constructor of [`RocmError::DeviceLost`]: every
    /// pending batch moves to the leak list, and the report covers every dispatch abandoned there. The
    /// list only grows, so each later report covers at least what an earlier one did.
    pub(crate) fn device_lost(&self, fault: DeviceFault) -> RocmError {
        let in_flight = self.in_flight_report(Some(fault));
        // Logged where the report is built, not where the error is returned: a caller may discard the
        // error (the context's own `Drop` does), and then this line is the only record of the loss.
        // The engine's abort log repeats it when an abort is the first call to see the loss. A caller
        // that retries in a loop repeats this report per call while the context stays poisoned; logging
        // only the first report per fault is a possible future dedup if a lane ever floods.
        tracing::error!(
            fault = %fault,
            in_flight = %in_flight,
            "the GPU device was lost"
        );
        RocmError::DeviceLost {
            fault,
            in_flight: Box::new(in_flight),
        }
    }

    /// Log a drop-time failure with its in-flight report so a timeout or async signal error seen
    /// during [`Drop`] is never discarded silently (`DeviceLost` is already logged in
    /// [`Self::device_lost`]).
    fn log_drop_failure(&self, stage: &'static str, error: &RocmError) {
        if matches!(error, RocmError::DeviceLost { .. }) {
            return;
        }
        let fault = self.timeouts.fault();
        let in_flight = self.in_flight_report(fault);
        if let Some(fault) = fault {
            tracing::error!(
                stage,
                error = %error,
                fault = %fault,
                in_flight = %in_flight,
                "ROCm context drop did not prove work complete"
            );
        } else {
            tracing::error!(
                stage,
                error = %error,
                in_flight = %in_flight,
                "ROCm context drop did not prove work complete"
            );
        }
    }

    pub(crate) fn lock_pending(&self) -> std::sync::MutexGuard<'_, Vec<PendingSubmission>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// What a live GPU agent reports, before it becomes the planner's [`poot_target::DeviceCaps`]: the seam
/// [`RocmContext::device_caps`] reads, so a test can feed values no real device reports.
pub(crate) struct AgentProbe<'a> {
    /// `HSA_AMD_MEMORY_POOL_INFO_SIZE` of the coarse pool; 0 when the query failed.
    pub(crate) vram_total_bytes: u64,
    pub(crate) isa_name: &'a str,
    /// `HSA_AGENT_INFO_WAVEFRONT_SIZE`; 0 is not a wavefront size.
    pub(crate) wavefront: u32,
    pub(crate) compute_units: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES`.
    pub(crate) cooperative_queues: bool,
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT`.
    pub(crate) cooperative_compute_units: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU`.
    pub(crate) max_waves_per_cu: Option<u32>,
    /// `HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU`.
    pub(crate) simds_per_cu: Option<u32>,
    pub(crate) limits: crate::discovery::AgentLimits,
}

/// Hardware workgroup-slot ceiling per CU on RDNA/CDNA parts (16 per CU on gfx10+/gfx11, 32 per WGP).
const MAX_COOP_WORKGROUPS_PER_CU: u32 = 16;

/// Hardware LDS allocation granularity in bytes (512 on gfx10+/gfx11, conservative on gfx9's 256).
const LDS_ALLOC_GRANULE_BYTES: u32 = 512;

/// Compute `(cooperative_compute_units, blocks_per_cu)` guaranteed co-resident for a kernel running
/// with `workgroup` threads per block on an HSA agent, purely from driver queries and the kernel's
/// descriptor (POOT-1070, spec POOT-1069).
pub(crate) fn cooperative_occupancy_from_probe(
    probe: &AgentProbe<'_>,
    workgroup: [u32; 3],
    kernel_group_segment_bytes: u32,
    kernel_vgprs: Option<u32>,
) -> Result<(u32, u32), RocmError> {
    let Some(coop_cus) = probe
        .cooperative_compute_units
        .filter(|&cus| probe.cooperative_queues && cus > 0)
    else {
        return Err(RocmError::CooperativeUnsupported);
    };
    if workgroup.contains(&0) {
        return Err(RocmError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup,
        });
    }
    for (axis, &dim) in workgroup.iter().enumerate() {
        if dim > probe.limits.workgroup_max_dim[axis] {
            return Err(RocmError::CooperativeInvalidGeometry {
                grid: [1, 1, 1],
                workgroup,
            });
        }
    }
    let Some(block_threads) = workgroup[0]
        .checked_mul(workgroup[1])
        .and_then(|v| v.checked_mul(workgroup[2]))
    else {
        return Err(RocmError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup,
        });
    };
    if block_threads > probe.limits.workgroup_max_size {
        return Err(RocmError::CooperativeInvalidGeometry {
            grid: [1, 1, 1],
            workgroup,
        });
    }
    if probe.wavefront == 0 {
        return Ok((coop_cus, 0));
    }
    let Some(max_waves_per_cu) = probe.max_waves_per_cu.filter(|&w| w > 0) else {
        return Ok((coop_cus, 0));
    };
    let waves_per_block = block_threads.div_ceil(probe.wavefront);
    let by_waves = max_waves_per_cu / waves_per_block;
    if by_waves == 0 {
        return Ok((coop_cus, 0));
    }
    let by_lds = if kernel_group_segment_bytes == 0 {
        u32::MAX
    } else {
        let alloc_lds = kernel_group_segment_bytes
            .checked_next_multiple_of(LDS_ALLOC_GRANULE_BYTES)
            .unwrap_or(u32::MAX);
        if alloc_lds > probe.limits.group_segment_bytes {
            0
        } else {
            probe.limits.group_segment_bytes / alloc_lds
        }
    };
    // Require a known register file, SIMD count, and kernel VGPR count so an unknown part never
    // over-claims co-residency.
    let arch = poot_target::AmdArch::from_isa_name(probe.isa_name, probe.wavefront).ok();
    let register_file = arch.and_then(|a| a.register_file().known());
    let by_vgprs = match (
        register_file,
        probe.simds_per_cu.filter(|&s| s > 0),
        kernel_vgprs.filter(|&v| v > 0),
    ) {
        (Some(rf), Some(simds_per_cu), Some(vgprs)) => {
            // `RegisterFile::amd` records `4 * vgprs_per_simd * wave` in `per_workgroup`.
            let vgprs_per_simd = rf.per_workgroup / (4 * probe.wavefront);
            let max_waves_per_simd = max_waves_per_cu / simds_per_cu;
            let vgpr_waves_per_simd = (vgprs_per_simd / vgprs).min(max_waves_per_simd);
            (simds_per_cu * vgpr_waves_per_simd) / waves_per_block
        }
        _ => 0,
    };
    let blocks_per_cu = by_waves
        .min(MAX_COOP_WORKGROUPS_PER_CU)
        .min(by_lds)
        .min(by_vgprs);
    Ok((coop_cus, blocks_per_cu))
}

pub(crate) fn caps_from_agent(probe: &AgentProbe<'_>) -> poot_target::DeviceCaps {
    let defaults = poot_target::DeviceCaps::rocm_default();
    // An agent whose ISA name carries no gfx code, or whose wavefront is unknown, has no matrix unit the
    // code generator can target.
    let arch = poot_target::AmdArch::from_isa_name(probe.isa_name, probe.wavefront).ok();
    let matrix_units = arch.map_or(poot_target::MatrixUnits::NONE, |arch| arch.matrix_units());
    // POOT-1447: like the matrix units, the register file is the gfx code's.
    let register_file = arch.map_or(poot_target::Queried::Unknown, |arch| arch.register_file());
    let shader_features = poot_target::ShaderFeatures {
        integer_dot_product: arch.is_some_and(|arch| arch.supports_integer_dot_product()),
        ..defaults.shader_features
    };
    let cooperative_launch = match probe.cooperative_compute_units {
        Some(compute_units) if probe.cooperative_queues && compute_units > 0 => {
            poot_target::CooperativeLaunch::Supported { compute_units }
        }
        _ => poot_target::CooperativeLaunch::Unsupported,
    };
    poot_target::DeviceCaps {
        max_buffer_bytes: if probe.vram_total_bytes == 0 {
            defaults.max_buffer_bytes
        } else {
            probe.vram_total_bytes
        },
        lds_bytes: probe.limits.group_segment_bytes,
        max_workgroup_size: probe.limits.workgroup_max_dim,
        max_workgroup_invocations: probe.limits.workgroup_max_size,
        max_grid: probe.limits.grid_max_dim,
        subgroup: if probe.wavefront == 0 {
            poot_target::Queried::Unknown
        } else {
            poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
                min_size: probe.wavefront,
                max_size: probe.wavefront,
            })
        },
        matrix_units: poot_target::Queried::Known(matrix_units),
        register_file,
        compute_units: probe
            .compute_units
            .map_or(poot_target::Queried::Unknown, poot_target::Queried::Known),
        // 0 is the failed one-time pool query: unknown, not an empty device.
        memory_budget_bytes: (probe.vram_total_bytes != 0).then_some(probe.vram_total_bytes),
        dram_channels: poot_target::dram_channels::DramChannels::of_device_name(probe.isa_name),
        shader_features,
        perf_calibration: arch.map_or(
            poot_target::calibration::Calibrated::Portable,
            poot_target::calibration::Calibrated::of_hsa_arch,
        ),
        cooperative_launch,
        ..defaults
    }
}

impl Drop for RocmContext {
    fn drop(&mut self) {
        // Enqueued work still reads the context's buffers: complete it before the queue goes. A
        // failure poisons the context, which keeps the queue below.
        if let Err(error) = self.complete_pending("drop") {
            self.log_drop_failure("complete_pending", &error);
        }
        // Upload copies in flight read pinned staging memory the ring owns: prove them complete, or leak
        // that memory with the context (a copy that cannot be proven complete may still be reading it).
        if let Err(error) = self.drain_uploads("drop") {
            self.log_drop_failure("drain_uploads", &error);
            self.lock_ring().forget_in_flight();
        }
        // Queue use is confined to the context. A poisoned queue may still run a packet, so it moves to
        // the leak list instead of being destroyed.
        let destroy = self.hsa.funcs.hsa_queue_destroy;
        self.timeouts
            // SAFETY: the context's own live queue, destroyed once and only when no packet can be in flight.
            .retire_queue(&mut self.queue, |queue| unsafe { destroy(queue) });
        let mut coop_queue = self.cooperative_queue.replace(std::ptr::null_mut());
        self.timeouts
            // SAFETY: the context's lazily created cooperative queue, destroyed once when healthy.
            .retire_queue(&mut coop_queue, |queue| unsafe { destroy(queue) });
        // Allocations and modules carry their own shared runtime owner and may outlive this value; the
        // final owner shuts HSA down after they drop. A poisoned runtime is never shut down or
        // unloaded: the device may still use its resources.
        if self.timeouts.is_poisoned() {
            std::mem::forget(Arc::clone(&self.hsa));
        }
    }
}

#[cfg(test)]
mod caps_tests {
    use super::*;
    use crate::discovery::AgentLimits;
    use poot_target::{DeviceCaps, Queried, SubgroupSupport};

    /// Limits no real device reports, so a field that comes from a preset instead of the probe is visible.
    const SENTINEL_LIMITS: AgentLimits = AgentLimits {
        workgroup_max_dim: [1000, 500, 60],
        workgroup_max_size: 777,
        grid_max_dim: [11, 22, 33],
        group_segment_bytes: 12_288,
    };

    /// SC-002/SC-003: sentinel agent values (a wave64 CDNA part with 7 compute units, 12345 bytes of VRAM and
    /// odd launch limits) come out in exactly the fields that name them. Mutation: return the preset's
    /// workgroup memory, workgroup or grid limits (`DeviceCaps::rocm_default`), or the RDNA default wavefront
    /// (32) or compute-unit count (40), and the equality fails on that field.
    #[test]
    fn agent_values_come_out_in_their_own_caps_fields() {
        let caps = caps_from_agent(&AgentProbe {
            vram_total_bytes: 12_345,
            isa_name: "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-",
            wavefront: 64,
            compute_units: Some(7),
            cooperative_queues: true,
            cooperative_compute_units: Some(6),
            max_waves_per_cu: Some(32),
            simds_per_cu: Some(4),
            limits: SENTINEL_LIMITS,
        });
        assert_eq!(caps.max_buffer_bytes, 12_345);
        assert_eq!(
            caps.cooperative_launch,
            poot_target::CooperativeLaunch::Supported { compute_units: 6 }
        );
        assert_eq!(
            caps.subgroup,
            Queried::Known(SubgroupSupport::Present {
                min_size: 64,
                max_size: 64
            })
        );
        assert_eq!(
            caps.matrix_units,
            Queried::Known(poot_target::MatrixUnits::NONE),
            "CDNA is MFMA: no fragment lowering yet"
        );
        assert_eq!(caps.compute_units, Queried::Known(7));
        assert_eq!(caps.memory_budget_bytes, Some(12_345), "the pool size");
        assert_eq!(caps.lds_bytes, 12_288, "the group-segment size");
        assert_eq!(caps.max_workgroup_size, [1000, 500, 60]);
        assert_eq!(caps.max_workgroup_invocations, 777);
        assert_eq!(caps.max_grid, [11, 22, 33]);
        assert_eq!(
            caps.register_file,
            Queried::Known(poot_target::RegisterFile {
                per_lane: 256,
                per_workgroup: 131_072,
            }),
            "a wave64 CDNA compute unit: four SIMDs of 512 registers over 64 lanes"
        );
    }

    /// POOT-1486: the agent's gfx code is the identity its performance figures follow: gfx1151 is the measured
    /// Strix Halo entry and any other part, or an agent whose ISA name carries no gfx code, plans with the
    /// portable prior. Mutation: resolve `Calibrated::STRIX_HALO_HSA` for every agent; the gfx90a row fails.
    #[test]
    fn an_agents_performance_figures_follow_its_gfx_code() {
        let calibrated = |isa_name| {
            caps_from_agent(&AgentProbe {
                vram_total_bytes: 12_345,
                isa_name,
                wavefront: 32,
                compute_units: Some(40),
                cooperative_queues: false,
                cooperative_compute_units: None,
                max_waves_per_cu: None,
                simds_per_cu: None,
                limits: SENTINEL_LIMITS,
            })
            .perf_calibration
        };
        assert_eq!(
            calibrated("amdgcn-amd-amdhsa--gfx1151"),
            poot_target::calibration::Calibrated::STRIX_HALO_HSA
        );
        for other in [
            "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-",
            "amdgcn-amd-amdhsa--gfx1100",
            "unknown",
        ] {
            assert_eq!(
                calibrated(other),
                poot_target::calibration::Calibrated::Portable,
                "{other}"
            );
        }
    }

    /// POOT-1447: a gfx1151 agent reports the full RDNA3 register file of its gfx code, which the planner sizes
    /// held fragments against. Mutation: report `Queried::Unknown` in `caps_from_agent`; this row reads `Unknown`.
    #[test]
    fn a_gfx11_agent_reports_its_register_file() {
        let caps = caps_from_agent(&AgentProbe {
            vram_total_bytes: 12_345,
            isa_name: "amdgcn-amd-amdhsa--gfx1151",
            wavefront: 32,
            compute_units: Some(40),
            cooperative_queues: false,
            cooperative_compute_units: None,
            max_waves_per_cu: None,
            simds_per_cu: None,
            limits: SENTINEL_LIMITS,
        });
        assert_eq!(
            caps.register_file,
            Queried::Known(poot_target::RegisterFile {
                per_lane: 256,
                per_workgroup: 196_608,
            })
        );
    }

    /// The text of the first GPU agent in `rocminfo`'s output: from its `Device Type: GPU` line to the next
    /// agent.
    fn first_gpu_agent(rocminfo: &str) -> &str {
        let from = rocminfo
            .find("Device Type:             GPU")
            .expect("rocminfo lists a GPU agent");
        let rest = &rocminfo[from..];
        &rest[..rest.find("\nAgent ").unwrap_or(rest.len())]
    }

    /// The first number after `label` in `agent`, as `rocminfo` prints it (`1024(0x400)`).
    fn number_after(agent: &str, label: &str) -> u64 {
        let tail = &agent[agent
            .find(label)
            .unwrap_or_else(|| panic!("rocminfo has {label:?}"))
            + label.len()..];
        tail.trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|digits| digits.parse().ok())
            .unwrap_or_else(|| panic!("a number follows {label:?}"))
    }

    /// Receipt (SC-002): the workgroup, grid and workgroup-memory limits the caps report equal what
    /// `rocminfo` prints for the GPU agent, and the subgroup is the agent's own wavefront. A skip (no ROCm
    /// device, or no `rocminfo` on PATH) is reported as one. Mutation: report the preset
    /// (`DeviceCaps::rocm_default`): its grid x is `u32::MAX` where this device allows 2147483647, and its
    /// workgroup memory is a guess.
    #[test]
    fn a_live_agent_reports_the_limits_rocminfo_prints() {
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Rocm,
            RocmContext::new(),
        ) else {
            return;
        };
        let Ok(output) = std::process::Command::new("rocminfo").output() else {
            eprintln!(
                "POOT-SKIP a_live_agent_reports_the_limits_rocminfo_prints: no rocminfo on PATH"
            );
            return;
        };
        let text = String::from_utf8_lossy(&output.stdout);
        if text.matches("Device Type:             GPU").count() != 1 {
            eprintln!(
                "POOT-SKIP a_live_agent_reports_the_limits_rocminfo_prints: not exactly one GPU agent"
            );
            return;
        }
        let agent = first_gpu_agent(&text);
        let caps = ctx.device_caps();
        eprintln!("live rocm caps: {caps:?}");
        let per_dim = |section: &str| {
            let from = agent
                .find(section)
                .unwrap_or_else(|| panic!("rocminfo has {section:?}"));
            let block = &agent[from..];
            ["    x ", "    y ", "    z "].map(|axis| number_after(block, axis) as u32)
        };
        assert_eq!(
            u64::from(caps.max_workgroup_invocations),
            number_after(agent, "  Workgroup Max Size:")
        );
        assert_eq!(
            caps.max_workgroup_size,
            per_dim("  Workgroup Max Size per Dimension:")
        );
        assert_eq!(caps.max_grid, per_dim("  Grid Max Size per Dimension:"));
        let group = agent
            .find("Segment:                 GROUP")
            .expect("rocminfo lists the group segment");
        assert_eq!(
            u64::from(caps.lds_bytes),
            number_after(&agent[group..], "Size:") * 1024,
            "workgroup memory is the group segment's size"
        );
        assert_eq!(
            caps.subgroup,
            Queried::Known(SubgroupSupport::Present {
                min_size: ctx.wavefront(),
                max_size: ctx.wavefront(),
            })
        );
    }

    /// A failed query stays explicit: no wavefront is `Unknown`, never the RDNA default, and the
    /// documented defaults fill only what HSA cannot report.
    #[test]
    fn a_failed_query_stays_unknown_not_a_guessed_default() {
        let caps = caps_from_agent(&AgentProbe {
            vram_total_bytes: 0,
            isa_name: "gfx1151",
            wavefront: 0,
            compute_units: None,
            cooperative_queues: false,
            cooperative_compute_units: None,
            max_waves_per_cu: None,
            simds_per_cu: None,
            limits: SENTINEL_LIMITS,
        });
        assert_eq!(caps.subgroup, Queried::Unknown);
        assert_eq!(
            caps.cooperative_launch,
            poot_target::CooperativeLaunch::Unsupported
        );
        assert_eq!(
            caps.memory_budget_bytes, None,
            "a failed pool query is an unknown budget, not an empty device"
        );
        assert_eq!(
            caps.max_buffer_bytes,
            DeviceCaps::rocm_default().max_buffer_bytes
        );
        assert_eq!(
            caps.compute_units,
            Queried::Unknown,
            "a failed compute-unit query is unknown, not a neighbour's count"
        );
    }

    /// POOT-1762: `shader_features.integer_dot_product` follows the AMD architecture's dot4 support
    /// (`gfx11*`/`gfx12*`/`gfx906`/`gfx908`/`gfx90a`/`gfx94*`/`gfx103*`), and stays false for older or
    /// unrecognized ISAs. Mutation: set `integer_dot_product: true` unconditionally; the `gfx900` row fails.
    #[test]
    fn integer_dot_product_follows_amd_arch_support() {
        let has_dot = |isa_name| {
            caps_from_agent(&AgentProbe {
                vram_total_bytes: 12_345,
                isa_name,
                wavefront: 32,
                compute_units: Some(40),
                cooperative_queues: false,
                cooperative_compute_units: None,
                max_waves_per_cu: None,
                simds_per_cu: None,
                limits: SENTINEL_LIMITS,
            })
            .shader_features
            .integer_dot_product
        };
        for supported in [
            "amdgcn-amd-amdhsa--gfx1151",
            "amdgcn-amd-amdhsa--gfx1201",
            "amdgcn-amd-amdhsa--gfx906",
            "amdgcn-amd-amdhsa--gfx908",
            "amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-",
            "amdgcn-amd-amdhsa--gfx942",
            "amdgcn-amd-amdhsa--gfx1030",
        ] {
            assert!(has_dot(supported), "{supported}");
        }
        for unsupported in [
            "amdgcn-amd-amdhsa--gfx900",
            "amdgcn-amd-amdhsa--gfx1010",
            "unknown",
        ] {
            assert!(!has_dot(unsupported), "{unsupported}");
        }
    }

    /// POOT-1070: cooperative-launch capability and per-CU occupancy come from driver attributes,
    /// never constants, and refuse unsupported agents, zero cooperative CUs, excessive LDS/VGPRs,
    /// or unknown occupancy inputs. Mutation: ignore `cooperative_queues` or drop the LDS/VGPR
    /// bounds in `cooperative_occupancy_from_probe`; the unsupported or resource-bound rows fail.
    #[test]
    fn cooperative_occupancy_follows_driver_attributes_and_kernel_resources() {
        let gfx1151 = AgentProbe {
            vram_total_bytes: 12_345,
            isa_name: "amdgcn-amd-amdhsa--gfx1151",
            wavefront: 32,
            compute_units: Some(40),
            cooperative_queues: true,
            cooperative_compute_units: Some(40),
            max_waves_per_cu: Some(32),
            simds_per_cu: Some(2),
            limits: AgentLimits {
                workgroup_max_dim: [1024, 1024, 1024],
                workgroup_max_size: 1024,
                grid_max_dim: [u32::MAX; 3],
                group_segment_bytes: 65_536,
            },
        };
        assert_eq!(
            caps_from_agent(&gfx1151).cooperative_launch,
            poot_target::CooperativeLaunch::Supported { compute_units: 40 }
        );
        // Light 64-thread (2-wave) kernel: 16 blocks/CU (slot & wave bound).
        assert_eq!(
            cooperative_occupancy_from_probe(&gfx1151, [64, 1, 1], 0, Some(32)).unwrap(),
            (40, 16)
        );
        // 32 KiB LDS limits to 2 blocks/CU even when waves and VGPRs allow more.
        assert_eq!(
            cooperative_occupancy_from_probe(&gfx1151, [64, 1, 1], 32_768, Some(32)).unwrap(),
            (40, 2)
        );
        // LDS past the 64 KiB CU budget yields 0 blocks/CU (refused at launch).
        assert_eq!(
            cooperative_occupancy_from_probe(&gfx1151, [64, 1, 1], 65_537, Some(32)).unwrap(),
            (40, 0)
        );
        // High VGPR usage (256 VGPRs/lane, 256 threads = 8 waves): 1536/256 = 6 waves/SIMD => 12 waves/CU => 1 block/CU.
        assert_eq!(
            cooperative_occupancy_from_probe(&gfx1151, [256, 1, 1], 0, Some(256)).unwrap(),
            (40, 1)
        );
        // Unknown kernel VGPR count never over-claims co-residency.
        assert_eq!(
            cooperative_occupancy_from_probe(&gfx1151, [64, 1, 1], 0, None).unwrap(),
            (40, 0)
        );
        // Unsupported cooperative queues or 0 cooperative CUs refuse as CooperativeUnsupported.
        let no_coop = AgentProbe {
            cooperative_queues: false,
            ..gfx1151
        };
        assert_eq!(
            caps_from_agent(&no_coop).cooperative_launch,
            poot_target::CooperativeLaunch::Unsupported
        );
        assert!(matches!(
            cooperative_occupancy_from_probe(&no_coop, [64, 1, 1], 0, Some(32)),
            Err(RocmError::CooperativeUnsupported)
        ));
        let zero_cus = AgentProbe {
            cooperative_compute_units: Some(0),
            ..gfx1151
        };
        assert_eq!(
            caps_from_agent(&zero_cus).cooperative_launch,
            poot_target::CooperativeLaunch::Unsupported
        );
        assert!(matches!(
            cooperative_occupancy_from_probe(&zero_cus, [64, 1, 1], 0, Some(32)),
            Err(RocmError::CooperativeUnsupported)
        ));
        // Zero or over-limit workgroup axis refuses as CooperativeInvalidGeometry.
        assert!(matches!(
            cooperative_occupancy_from_probe(&gfx1151, [0, 1, 1], 0, Some(32)),
            Err(RocmError::CooperativeInvalidGeometry { .. })
        ));
        assert!(matches!(
            cooperative_occupancy_from_probe(&gfx1151, [2048, 1, 1], 0, Some(32)),
            Err(RocmError::CooperativeInvalidGeometry { .. })
        ));
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl TimeoutLeaks {
        pub(crate) fn abandoned(&self) -> std::sync::MutexGuard<'_, Vec<Abandoned>> {
            self.abandoned
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        pub(crate) fn retired_queues(&self) -> &[*mut hsa_queue_t] {
            &self.queues
        }
    }
}
