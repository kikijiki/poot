use crate::bindings::{
    HSA_AGENT_INFO_QUEUE_MAX_SIZE, HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT,
    HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT, HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES,
    HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU, HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU,
    HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, HSA_AMD_MEMORY_POOL_INFO_LOCATION, hsa_agent_t,
    hsa_amd_memory_pool_t, hsa_queue_t, hsa_status_t,
};
use crate::buffer::{Pool, RocmAlloc};
use crate::context::{
    Abandoned, Held, HsaShutdownGuard, StagingBuffer, TimeoutLeaks, UploadStrategy,
    memory_domain_for_agent, upload_strategy_for_pool,
};
use crate::discovery::{
    GpuPicker, PoolState, agent_isa_name, agent_limits, agent_name, agent_vendor,
    agent_wavefront_size, amd_agent_bool_info, amd_agent_is_apu, amd_agent_memory_avail,
    amd_agent_pci_address, amd_agent_product_name, amd_agent_u32_info, amd_pool_size,
    enable_device_timing, runtime_version,
};
use crate::error::check;
use crate::ffi::Hsa;
use crate::host_memory::{host_available_bytes, unified_free_bytes};
use crate::owner::{HsaRuntimeOwner, ResourceOwner};
use crate::queue::{
    QueueInitGuard, QueueLayout, QueueProperties, destroy_queue_reference, queue_error_callback,
    queue_request, refuse_device_memory_ring, validate_created_queue, watch_agent_faults,
};
use crate::{
    HsaStatus, MissingAgentResource, QueueViolation, RocmBuffer, RocmContext, RocmContextOptions,
    RocmError, bindings, publication,
};
use poot_runtime_common::BufferRole;
use poot_runtime_common::{checked_byte_range, checked_copy, checked_layout};
use poot_target::BufferStorage;
use poot_target::MemoryDomain;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use tracing::info;

/// Why [`RocmContext::dma_copy_begin`] failed.
pub(crate) enum CopyBeginError {
    /// Failed before invoking `hsa_amd_memory_async_copy` (poisoned context or `hsa_signal_create`
    /// failure): no copy was submitted and no signal exists.
    BeforeSubmit(RocmError),
    /// `hsa_amd_memory_async_copy` itself returned a non-success status. Whether an engine copy
    /// (or a partial gang sub-copy in ROCr) is still pending on `dst`, `src` or `signal` is
    /// uncertain, so the caller must abandon `signal` and its staging buffer and poison the context.
    UncertainSubmit {
        error: RocmError,
        signal: bindings::hsa_signal_t,
    },
}

/// Create an HSA queue and run `after_create` under a [`QueueInitGuard`] declared after `timeouts`,
/// so any early `?` destroys the live queue BEFORE `TimeoutLeaks::drop` releases `callback_data`'s
/// `Arc<PoisonState>`. On success, disarms the guard and hands ownership to the caller.
pub(crate) fn run_with_guarded_queue<T>(
    mut timeouts: TimeoutLeaks,
    create_queue: impl FnOnce(*mut c_void) -> Result<*mut hsa_queue_t, RocmError>,
    destroy_queue: impl FnOnce(*mut hsa_queue_t),
    after_create: impl FnOnce(*mut hsa_queue_t) -> Result<T, RocmError>,
) -> Result<(*mut hsa_queue_t, TimeoutLeaks, T), RocmError> {
    let callback_data = timeouts.arm_queue_callback();
    let queue = create_queue(callback_data)?;
    // Declared AFTER `timeouts` so reverse drop order destroys `queue` before `timeouts` releases
    // `callback_data`'s `Arc<PoisonState>`.
    let queue_guard = QueueInitGuard::new(queue, destroy_queue);
    if queue_guard.as_ptr().is_null() {
        return Err(RocmError::QueueContract(QueueViolation::Null));
    }
    let output = after_create(queue_guard.as_ptr())?;
    Ok((queue_guard.into_raw(), timeouts, output))
}

impl RocmContext {
    /// Initialize HSA, pick the first GPU agent, walk its memory pools, and create one ordinary queue
    /// at max size (system-memory ring) whose faults poison the context. Single-threaded; the context
    /// is `!Send`.
    pub fn new() -> Result<Self, RocmError> {
        Self::new_with_options(RocmContextOptions::default())
    }

    /// [`Self::new`] with an explicit [`RocmContextOptions`] (Card 548): the
    /// one construction-time seam for the bounded-wait ceiling, never an environment read.
    pub fn new_with_options(options: RocmContextOptions) -> Result<Self, RocmError> {
        refuse_device_memory_ring(options.device_ring_override)?;
        let hsa = Hsa::load()?;

        // hsa_init bumps the runtime's refcount; `RocmContext`'s Drop pairs it with shut_down on success,
        // and `shutdown_guard` below on every early return.
        // SAFETY: `hsa` was just loaded and resolved; `hsa_init` takes no arguments.
        unsafe {
            check((hsa.funcs.hsa_init)())?;
        }
        info!("hsa_init OK");
        let mut shutdown_guard = HsaShutdownGuard {
            shut_down: hsa.funcs.hsa_shut_down,
            armed: true,
        };

        // Pass the funcs pointer through the iteration callback data so the `unsafe extern "C"` callback
        // can use them without a thread-local.
        let picker = GpuPicker {
            funcs: &hsa.funcs,
            picked: None,
        };
        let mut picker = picker;
        unsafe extern "C" fn gpu_pick_cb(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t {
            // SAFETY: `data` is the `&mut picker` passed to `hsa_iterate_agents` below, which calls back
            // synchronously while `picker` is otherwise unused; its table belongs to the initialized
            // runtime.
            unsafe {
                let picker = &mut *(data as *mut GpuPicker<'_>);
                picker.visit(agent)
            }
        }
        // SAFETY: `gpu_pick_cb` matches the callback type and `picker` outlives the synchronous
        // iteration.
        let iterate_status = unsafe {
            (hsa.funcs.hsa_iterate_agents)(Some(gpu_pick_cb), &mut picker as *mut _ as *mut c_void)
        };
        check(iterate_status)?;
        let gpu_agent = picker.picked.ok_or(RocmError::NoGpuAgent)?;

        // Log the agent's name + vendor for diagnostics. Each discovery query below meets the
        // `discovery` module contract: `hsa` is loaded and initialized.
        // SAFETY: discovery contract (above).
        let name = unsafe { agent_name(&hsa.funcs, gpu_agent)? };
        // SAFETY: discovery contract (above).
        let vendor = unsafe { agent_vendor(&hsa.funcs, gpu_agent)? };
        // SAFETY: discovery contract (above).
        let product = unsafe { amd_agent_product_name(&hsa.funcs, gpu_agent) };
        // SAFETY: discovery contract (above).
        let wavefront = unsafe { agent_wavefront_size(&hsa.funcs, gpu_agent)? };
        // SAFETY: discovery contract (above).
        let isa = unsafe { agent_isa_name(&hsa.funcs, gpu_agent)? };
        info!(
            "picked GPU agent: name={name:?} vendor={vendor:?} product={product:?} \
             wavefront={wavefront} isa={isa:?}"
        );

        // Walk the GPU agent's memory pools: a coarse-grained pool (weights, activations, state)
        // and a fine-grained pool (kernargs and I/O; on Strix Halo this is the GPU agent's
        // extended-scope fine-grained pool, not a CPU agent's system pool, and is host-visible).
        let mut coarse_pool: Option<hsa_amd_memory_pool_t> = None;
        let mut fine_pool: Option<hsa_amd_memory_pool_t> = None;
        let mut pool_state = PoolState {
            coarse: &mut coarse_pool,
            fine: &mut fine_pool,
            funcs: &hsa.funcs,
        };
        unsafe extern "C" fn pool_cb(
            pool: hsa_amd_memory_pool_t,
            data: *mut c_void,
        ) -> hsa_status_t {
            // SAFETY: `data` is the `&mut pool_state` passed below, used only by this synchronous
            // callback; its table belongs to the initialized runtime.
            unsafe {
                let state = &mut *(data as *mut PoolState<'_>);
                state.visit(pool)
            }
        }
        // SAFETY: `pool_cb` matches the callback type and `pool_state` outlives the synchronous
        // iteration.
        let pool_iter_status = unsafe {
            (hsa.funcs.hsa_amd_agent_iterate_memory_pools)(
                gpu_agent,
                Some(pool_cb),
                &mut pool_state as *mut _ as *mut c_void,
            )
        };
        check(pool_iter_status)?;
        let gpu_coarse_pool =
            coarse_pool.ok_or(RocmError::AgentEnum(MissingAgentResource::CoarseDevicePool))?;
        let fine_pool =
            fine_pool.ok_or(RocmError::AgentEnum(MissingAgentResource::FineSystemPool))?;

        // Card 125 (FR-004/SC-004): decide the upload strategy for `fine_pool`.
        let mut fine_pool_location: u32 = 0;
        // SAFETY: `HSA_AMD_MEMORY_POOL_INFO_LOCATION` writes a 4-byte enum into the local.
        unsafe {
            check((hsa.funcs.hsa_amd_memory_pool_get_info)(
                fine_pool,
                HSA_AMD_MEMORY_POOL_INFO_LOCATION,
                &mut fine_pool_location as *mut _ as *mut c_void,
            ))?;
        }
        let mut fine_pool_flags: u32 = 0;
        // SAFETY: `HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS` writes a `uint32_t` into the local.
        unsafe {
            check((hsa.funcs.hsa_amd_memory_pool_get_info)(
                fine_pool,
                HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,
                &mut fine_pool_flags as *mut _ as *mut c_void,
            ))?;
        }
        // SAFETY: discovery contract (above).
        let unified_memory = unsafe { amd_agent_is_apu(&hsa.funcs, gpu_agent)? };
        let upload_strategy = upload_strategy_for_pool(fine_pool_location, fine_pool_flags);
        let memory_domain = memory_domain_for_agent(unified_memory);
        info!(
            unified_memory,
            ?memory_domain,
            ?upload_strategy,
            "resolved ROCm memory domain and fine_pool upload strategy"
        );

        let mut max_size: u32 = 0;
        // SAFETY: `HSA_AGENT_INFO_QUEUE_MAX_SIZE` writes a `uint32_t` into the local.
        unsafe {
            check((hsa.funcs.hsa_agent_get_info)(
                gpu_agent,
                HSA_AGENT_INFO_QUEUE_MAX_SIZE,
                &mut max_size as *mut _ as *mut c_void,
            ))?;
        }

        let request = queue_request(max_size);
        // Faults reach the context two ways. The queue error callback sees a queue ROCr inactivated
        // (an invalid packet); its default handler prints `Queue at .. inactivated due to async error`
        // and aborts the process (four sightings, POOT-1039). A kernel's GPU memory fault is a system
        // event instead, which also aborts unless a handler is registered. Both record the fault and
        // poison the context. A COOPERATIVE queue would bypass the callback: ROCr serves it from the
        // agent's internal GWS queue, created with the default handler (measured, POOT-1039).
        let timeouts = TimeoutLeaks::default();
        watch_agent_faults(&hsa.funcs, gpu_agent, &timeouts.device_poison())?;
        let (
            queue,
            timeouts,
            (
                device_timing,
                vram_total_bytes,
                compute_units,
                cooperative_queues,
                cooperative_compute_units,
                max_waves_per_cu,
                simds_per_cu,
                pci_address,
                limits,
            ),
        ) = run_with_guarded_queue(
            timeouts,
            |callback_data| {
                let mut queue: *mut hsa_queue_t = std::ptr::null_mut();
                // SAFETY: `gpu_agent` belongs to the initialized runtime; the callback matches
                // the type and its data is a reference `timeouts` keeps alive while the queue
                // can call back; `queue` is a valid out-pointer.
                let create_status = unsafe {
                    (hsa.funcs.hsa_queue_create)(
                        gpu_agent,
                        request.size,
                        request.queue_type,
                        Some(queue_error_callback),
                        callback_data,
                        0,
                        0,
                        &mut queue,
                    )
                };
                if create_status != bindings::HSA_STATUS_SUCCESS {
                    // SAFETY: `acquired` is a non-null queue the failed create still returned,
                    // destroyed once.
                    let _ = destroy_queue_reference(&mut queue, |acquired| unsafe {
                        (hsa.funcs.hsa_queue_destroy)(acquired)
                    });
                    check(create_status)?;
                }
                Ok(queue)
            },
            |acquired| {
                // SAFETY: the queue was just created and never used, so it is destroyed once
                // with no packet in flight before `TimeoutLeaks` releases `callback_data`.
                unsafe {
                    let _ = (hsa.funcs.hsa_queue_destroy)(acquired);
                }
            },
            |queue| {
                // SAFETY: `queue` is the non-null queue just created; `QueueLayout` mirrors
                // `hsa_queue_t`, whose fields the runtime does not write after creation.
                let q_layout = unsafe { &*(queue as *const QueueLayout) };
                let actual = QueueProperties::from(q_layout);
                validate_created_queue(request, actual)?;
                let device_timing = if options.device_timing {
                    // SAFETY: `queue` is the queue just created and validated, with nothing
                    // enqueued.
                    Some(unsafe { enable_device_timing(&hsa.funcs, queue) }?)
                } else {
                    None
                };
                info!(
                    requested_type = request.queue_type,
                    requested_size = request.size,
                    returned_type = actual.queue_type,
                    returned_features = actual.features,
                    returned_size = actual.size,
                    replay_batch_capacity = publication::chunk_capacity(u64::from(actual.size)),
                    "created HSA queue"
                );

                // SAFETY: discovery contract (above).
                let vram_total_bytes =
                    unsafe { amd_pool_size(&hsa.funcs, gpu_coarse_pool) }.unwrap_or(0);
                // SAFETY: discovery contract (above); the attribute's value is a `uint32_t`.
                let compute_units = unsafe {
                    amd_agent_u32_info(&hsa.funcs, gpu_agent, HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT)
                };
                // SAFETY: discovery contract (above); the attribute's value is a C `bool`.
                let cooperative_queues = unsafe {
                    amd_agent_bool_info(
                        &hsa.funcs,
                        gpu_agent,
                        HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES,
                    )
                }
                .unwrap_or(false);
                // SAFETY: discovery contract (above); each attribute's value is a `uint32_t`.
                let cooperative_compute_units = unsafe {
                    amd_agent_u32_info(
                        &hsa.funcs,
                        gpu_agent,
                        HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT,
                    )
                };
                // SAFETY: discovery contract (above); each attribute's value is a `uint32_t`.
                let max_waves_per_cu = unsafe {
                    amd_agent_u32_info(&hsa.funcs, gpu_agent, HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU)
                };
                // SAFETY: discovery contract (above); each attribute's value is a `uint32_t`.
                let simds_per_cu = unsafe {
                    amd_agent_u32_info(&hsa.funcs, gpu_agent, HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU)
                };
                // SAFETY: discovery contract (above).
                let pci_address = unsafe { amd_agent_pci_address(&hsa.funcs, gpu_agent) };
                // SAFETY: discovery contract (above).
                let limits = unsafe { agent_limits(&hsa.funcs, gpu_agent) }?;
                Ok((
                    device_timing,
                    vram_total_bytes,
                    compute_units,
                    cooperative_queues,
                    cooperative_compute_units,
                    max_waves_per_cu,
                    simds_per_cu,
                    pci_address,
                    limits,
                ))
            },
        )?;

        // From here the shared runtime owner's `Drop` owns `hsa_shut_down`; disarm the guard so it does
        // not also fire.
        shutdown_guard.armed = false;

        let mut ctx = RocmContext {
            hsa: Arc::new(HsaRuntimeOwner {
                hsa,
                memory: poot_runtime_common::MemoryCounters::new(),
                uploads_in_flight: Mutex::default(),
            }),
            gpu_agent,
            isa_name: isa,
            wavefront,
            fine_pool,
            coarse_pool: gpu_coarse_pool,
            memory_domain,
            upload_strategy,
            pci_address,
            queue,
            cooperative_queue: std::cell::Cell::new(std::ptr::null_mut()),
            vram_total_bytes,
            unified_memory,
            compute_units,
            cooperative_queues,
            cooperative_compute_units,
            max_waves_per_cu,
            simds_per_cu,
            limits,
            timeouts,
            pending: Mutex::default(),
            upload_ring: Mutex::default(),
            zero_source: Mutex::default(),
            batch_waits: Arc::default(),
            dispatch_checks: std::sync::atomic::AtomicU64::new(0),
            blocked_nanos: std::sync::atomic::AtomicU64::new(0),
            wait_timeout: options.wait_timeout,
            device_timing,
            links: None,
            active_host_writes: std::cell::Cell::new(0),
        };
        ctx.links = Some(crate::external::calibrate(&ctx)?);
        Ok(ctx)
    }

    /// The GPU agent's product name (its agent name when none is reported) and the HSA runtime version it
    /// runs under with its ISA. `None` if a query fails.
    pub fn identity(&self) -> Option<poot_runtime_common::DeviceIdentity> {
        // SAFETY: discovery contract: the context keeps its runtime initialized.
        let (adapter, version) = unsafe {
            let product = amd_agent_product_name(&self.hsa.funcs, self.gpu_agent);
            let adapter = match product {
                Some(product) => product,
                None => agent_name(&self.hsa.funcs, self.gpu_agent).ok()?,
            };
            (adapter, runtime_version(&self.hsa.funcs).ok()?)
        };
        Some(poot_runtime_common::DeviceIdentity {
            adapter,
            driver: format!("hsa {}.{} {}", version.0, version.1, self.isa_name),
        })
    }

    /// Device memory the HSA pool accounting says is still available (bytes): a live
    /// `HSA_AMD_AGENT_INFO_MEMORY_AVAIL` read, so other HSA processes' allocations since the device
    /// opened are out of it. Card 268: it covers only memory allocated through HSA/KFD's own pool
    /// accounting and does not see non-HSA GPU clients, so on a shared unified-memory box it can overstate
    /// the headroom. On an APU the device's memory is the host's RAM, so the figure is further bounded by
    /// what the host reports available less the host floor ([`unified_free_bytes`]): a
    /// device allocation that fits the pool but leaves the host nothing starves the box. `None` if the
    /// query fails.
    pub fn vram_free_bytes(&self) -> Option<u64> {
        if self.vram_total_bytes == 0 {
            return None;
        }
        // SAFETY: discovery contract: the context keeps its runtime initialized.
        let pool = unsafe { amd_agent_memory_avail(&self.hsa.funcs, self.gpu_agent) }.ok()?;
        if !self.unified_memory {
            return Some(pool);
        }
        Some(unified_free_bytes(pool, host_available_bytes()?))
    }

    /// Whether the GPU agent is an APU, whose device memory is the host's RAM.
    pub fn is_unified_memory(&self) -> bool {
        self.unified_memory
    }

    /// Card 125 (FR-004/SC-004): a device DMA transfer (`hsa_amd_memory_async_copy` + completion
    /// signal) for [`Self::upload_strategy`] == [`UploadStrategy::Dma`]. `size` is bytes; `dst`/`src`
    /// are a pool allocation and the agent address of `staging`. The copy starts once every signal in
    /// `after` is below 1.
    ///
    /// Card 602: the copy takes the staging buffer and hands it back once the copy is proven
    /// complete, so the caller reads it only then. When submission is uncertain or the wait fails
    /// (timeout, lost device or negative async signal), the signal and staging buffer stay on the
    /// leak list and the context is poisoned.
    ///
    /// # Safety
    ///
    /// One of `dst`/`src` is `staging`'s agent address and the other a live pool allocation of this
    /// runtime; both must be valid for `size` bytes (`staging` holds at least `size`).
    pub(crate) unsafe fn dma_copy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        staging: StagingBuffer,
        after: &[bindings::hsa_signal_t],
    ) -> Result<StagingBuffer, RocmError> {
        // Every upload copy lands before another transfer starts: one may be the source of this one.
        self.drain_uploads("dma_copy")?;
        // SAFETY: the function contract is `dma_copy_begin`'s.
        let completion = match unsafe { self.dma_copy_begin(dst, src, size, after) } {
            Ok(signal) => signal,
            Err(CopyBeginError::BeforeSubmit(error)) => return Err(error),
            Err(CopyBeginError::UncertainSubmit { error, signal }) => {
                // `hsa_amd_memory_async_copy` failed with uncertain submission state: abandon the
                // signal and staging buffer and poison the context so neither staging nor device
                // memory is freed while a copy may still land.
                self.timeouts.abandon(Abandoned {
                    signal,
                    held: Held {
                        staging: Some(staging),
                        ..Held::default()
                    },
                });
                return Err(error);
            }
        };
        let held = self.wait_completion_bounded(
            completion,
            "dma_copy",
            Held {
                staging: Some(staging),
                ..Held::default()
            },
        )?;
        Ok(held
            .staging
            .expect("a completed wait hands back the staging buffer it was given"))
    }

    /// Submit one `hsa_amd_memory_async_copy` and return its fresh completion signal (created at 1,
    /// decremented to 0 on completion or set negative on async error per `hsa_ext_amd.h`) without
    /// waiting: the caller proves completion with [`Self::wait_completion_bounded`] or
    /// [`Self::await_signal`] and owns the signal until then. The copy starts once every signal in
    /// `after` is 0.
    ///
    /// Distinguishes pre-submission failures ([`CopyBeginError::BeforeSubmit`], where no copy was
    /// passed to HSA) from a non-success return of `hsa_amd_memory_async_copy` itself
    /// ([`CopyBeginError::UncertainSubmit`]), where ROCr may have already submitted a partial gang
    /// sub-copy or left engine work pending on `dst`, `src` or `signal`.
    ///
    /// # Safety
    ///
    /// Both ranges must be valid for `size` bytes, one pinned (agent-accessible) runtime-owned staging memory
    /// and the other a live pool allocation of this runtime, and both must stay alive and unmoved until the
    /// returned signal is proven complete (or quarantined on uncertain failure).
    pub(crate) unsafe fn dma_copy_begin(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        after: &[bindings::hsa_signal_t],
    ) -> Result<bindings::hsa_signal_t, CopyBeginError> {
        self.ensure_not_poisoned("dma_copy")
            .map_err(CopyBeginError::BeforeSubmit)?;
        let mut completion = bindings::hsa_signal_t { handle: 0 };
        // SAFETY: zero consumers with a null list is allowed; `completion` is a valid out-pointer.
        unsafe {
            check((self.hsa.funcs.hsa_signal_create)(
                1,
                0,
                std::ptr::null(),
                &mut completion,
            ))
            .map_err(CopyBeginError::BeforeSubmit)?;
        }
        let after_count = u32::try_from(after.len()).expect("DMA dependency count fits in u32");
        // SAFETY: both ranges are valid for `size` bytes and stay alive until the copy is proven complete
        // (function contract); `after` holds `after_count` live signals and outlives the call.
        let status = unsafe {
            (self.hsa.funcs.hsa_amd_memory_async_copy)(
                dst,
                self.gpu_agent,
                src,
                self.gpu_agent,
                size,
                after_count,
                if after.is_empty() {
                    std::ptr::null()
                } else {
                    after.as_ptr()
                },
                completion,
            )
        };
        if status != bindings::HSA_STATUS_SUCCESS {
            return Err(CopyBeginError::UncertainSubmit {
                error: RocmError::Driver(HsaStatus { code: status }),
                signal: completion,
            });
        }
        Ok(completion)
    }

    /// Card 602: DMA `size` device bytes at `src` into host pointer `dst` through a runtime-owned
    /// staging buffer, once every signal in `after` is below 1. The engine writes only the staging
    /// buffer; the host copies it into `dst` after the copy is proven complete, so a timeout leaves the
    /// caller's memory untouched and free to drop or reuse.
    ///
    /// # Safety
    /// `src` must point to a live allocation of at least `size` bytes; `dst` must be valid to write
    /// for `size` bytes.
    pub(crate) unsafe fn dma_download(
        &self,
        src: *const c_void,
        dst: *mut u8,
        size: usize,
        after: &[bindings::hsa_signal_t],
    ) -> Result<(), RocmError> {
        let staging = self.dma_staging(size)?;
        let staged = staging.agent_ptr();
        // SAFETY: `staged` is `staging`'s agent address and `src` a live allocation of `size` bytes
        // (function contract).
        let staging = unsafe { self.dma_copy(staged, src, size, staging, after) }?;
        debug_assert_eq!(staging.len(), size);
        // SAFETY: the copy completed, `staging` holds `size` bytes, and `dst` is writable for `size`
        // bytes (function contract) and distinct from runtime-owned staging memory.
        unsafe {
            std::ptr::copy_nonoverlapping(staging.host_ptr(), dst, size);
        }
        Ok(())
    }

    /// Write `size` host bytes at `src` to device pointer `dst` through the upload ring: the staged DMA
    /// every coarse write takes. Returns with the last copy in flight (module `upload`).
    ///
    /// # Safety
    /// `dst` must point to a live allocation of at least `size` bytes that outlives the next
    /// [`Self::drain_uploads`]; `src` must be valid to read for `size` bytes.
    pub(crate) unsafe fn ring_copy(
        &self,
        src: *const u8,
        dst: *mut c_void,
        size: usize,
    ) -> Result<(), RocmError> {
        if size == 0 {
            return Ok(());
        }
        // SAFETY: `src` is readable for `size` bytes (function contract), so every chunk range is.
        unsafe {
            self.ring_write(dst, size, &mut |range, out| {
                std::ptr::copy_nonoverlapping(src.add(range.start), out.as_mut_ptr(), range.len());
            })
        }
    }

    /// Card 125 (FR-004/SC-004): write `size` bytes from host pointer `src` to device pointer `dst`,
    /// branching on [`Self::upload_strategy`]: `ptr::copy_nonoverlapping` when `fine_pool` is
    /// host-visible (`HostWrite`, APU/HMM), or a staged DMA ([`Self::ring_copy`]) when it is not
    /// (`Dma`, discrete VRAM).
    ///
    /// # Safety
    /// `dst` must point to a live allocation of at least `size` bytes from `self.fine_pool`
    /// (or another pool `self.gpu_agent` can access); `src` must be valid to read for `size`
    /// bytes.
    pub(crate) unsafe fn upload_bytes_into(
        &self,
        src: *const u8,
        dst: *mut c_void,
        size: usize,
    ) -> Result<(), RocmError> {
        if size == 0 {
            // A zero-size `hsa_amd_memory_lock`/`hsa_amd_memory_async_copy` is undocumented, and a zero-byte
            // transfer has nothing to do.
            return Ok(());
        }
        match self.upload_strategy() {
            UploadStrategy::HostWrite => {
                // SAFETY: `HostWrite` means the pool is host-visible, so `dst` is a host address valid
                // for `size` bytes, as is `src` (function contract); host and pool memory do not overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, dst as *mut u8, size);
                }
                Ok(())
            }
            // SAFETY: `dst` is a live allocation of `size` bytes and `src` readable for `size` bytes (function
            // contract); the destination stays alive until the next drain (the contract of the whole write path).
            UploadStrategy::Dma => unsafe { self.ring_copy(src, dst, size) },
        }
    }

    /// Card 125 (FR-004/SC-004): download mirror of [`Self::upload_bytes_into`]: read `size` bytes from
    /// device pointer `src` into host pointer `dst`.
    ///
    /// # Safety
    /// `src` must point to a live allocation of at least `size` bytes; `dst` must be valid to
    /// write for `size` bytes.
    pub(crate) unsafe fn download_bytes_from(
        &self,
        src: *const c_void,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), RocmError> {
        if size == 0 {
            return Ok(());
        }
        match self.upload_strategy() {
            UploadStrategy::HostWrite => {
                // SAFETY: `HostWrite` means `src` is a host-visible pool address readable for `size`
                // bytes, and `dst` is writable for `size` bytes (function contract); they do not overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst, size);
                }
                Ok(())
            }
            // SAFETY: the function contract is `dma_download`'s.
            UploadStrategy::Dma => unsafe { self.dma_download(src, dst, size, &[]) },
        }
    }

    /// Card 547a: [`Self::upload_bytes_into`] for a fine-pool buffer, or an unconditional staged DMA
    /// ([`Self::ring_copy`]) for a coarse-pool one - the coarse-grained pool is never assumed
    /// host-mappable (the gfx1151 risk the card names), so a coarse write always bridges through a
    /// pinned host staging buffer and a device-to-device copy, regardless of `self.upload_strategy`
    /// (which describes `fine_pool` only).
    ///
    /// # Safety
    /// Same contract as [`Self::upload_bytes_into`]: `dst` must point to a live allocation of at least
    /// `size` bytes in the pool `pool` names; `src` must be valid to read for `size` bytes.
    pub(crate) unsafe fn upload_bytes_role_aware(
        &self,
        pool: Pool,
        src: *const u8,
        dst: *mut c_void,
        size: usize,
    ) -> Result<(), RocmError> {
        match pool {
            // SAFETY: the function contract matches `upload_bytes_into`'s.
            Pool::Fine => unsafe { self.upload_bytes_into(src, dst, size) },
            // SAFETY: as in `upload_bytes_into`'s `Dma` arm.
            Pool::Coarse => unsafe { self.ring_copy(src, dst, size) },
        }
    }

    /// Download mirror of [`Self::upload_bytes_role_aware`].
    ///
    /// # Safety
    /// Same contract as [`Self::download_bytes_from`]: `src` must point to a live allocation of at
    /// least `size` bytes in the pool `pool` names; `dst` must be valid to write for `size` bytes.
    pub(crate) unsafe fn download_bytes_role_aware(
        &self,
        pool: Pool,
        src: *const c_void,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), RocmError> {
        match pool {
            // SAFETY: the function contract matches `download_bytes_from`'s.
            Pool::Fine => unsafe { self.download_bytes_from(src, dst, size) },
            // SAFETY: the function contract matches `dma_download`'s.
            Pool::Coarse => unsafe { self.dma_download(src, dst, size, &[]) },
        }
    }

    pub(crate) fn allocate_uninit(
        &self,
        op: &'static str,
        elems: usize,
        storage: BufferStorage,
        role: BufferRole,
    ) -> Result<RocmBuffer, RocmError> {
        let element_bytes = checked_layout::<RocmError>(op, elems, storage)?;
        // Whole 4-byte words: a kernel addresses storage by word (the device's state copy among them), so
        // an odd-width buffer (3 bf16, 5 raw bytes) owns the word its last element sits in, as wgpu and
        // Vulkan allocate.
        let bytes = element_bytes.next_multiple_of(4);
        let pool = Pool::for_role(role);
        let native_pool = self.native_pool(pool);
        let ptr = self.pool_alloc(native_pool, bytes)?;
        Ok(self.own_buffer(ptr, elems, bytes, storage, role, pool))
    }

    pub(crate) fn allocate_zeroed(
        &self,
        op: &'static str,
        elems: usize,
        storage: BufferStorage,
        role: BufferRole,
    ) -> Result<RocmBuffer, RocmError> {
        let pool = Pool::for_role(role);
        // Non-host-addressable allocations zero through `hsa_amd_memory_async_copy`, which a
        // poisoned context refuses to touch; check before allocating so we do not leak fresh VRAM.
        if !self.is_host_addressable(pool) {
            self.ensure_not_poisoned(op)?;
        }
        let buf = self.allocate_uninit(op, elems, storage, role)?;
        // SAFETY: `buf` is a fresh allocation of exactly `byte_capacity()` bytes, 4-byte aligned (a pool
        // allocation). If `zero_fill` fails with uncertain hardware completion, it poisons the
        // context before returning `Err`, so dropping `buf` leaks the backing memory instead of
        // recycling it to the pool while a fill may still land.
        unsafe {
            self.zero_fill(buf.pool(), buf.alloc.as_ptr(), buf.byte_capacity())?;
        }
        Ok(buf)
    }

    /// Allocate a zeroed buffer of `elems` native elements of `storage`, charged to `role` (Card 548:
    /// the one storage-generic allocation primitive `RocmDevice::allocate` calls through the
    /// `poot_executor::Device` contract - every typed `allocate_*` below is a thin specialization of
    /// this for a fixed storage). Parameter order matches [`poot_executor::Device::allocate`]
    /// (`role, storage, elems`), so a `Device` impl forwards with no reordering. See
    /// [`Self::allocate_f32`] for the pool/write-path rule `Pool::for_role(role)` decides.
    pub fn allocate(
        &self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<RocmBuffer, RocmError> {
        self.allocate_zeroed("allocate", elems, storage, role)
    }

    /// Allocate a zeroed buffer of `elems` f32, charged to `role` (Card 547a review F1/F4: the caller
    /// states the role; this no longer hardcodes `Activation`). `Pool::for_role(role)` decides which
    /// native pool backs it: `Weight`/`Activation`/`State` resolve to the coarse-grained device pool,
    /// so a later write bridges through a staged DMA ([`Self::ring_copy`]); `Input`/`Output`/`Meta`/
    /// `Staging` resolve to the GPU agent's fine-grained pool (extended-scope fine-grained on Strix
    /// Halo), so a later write on Strix Halo (APU) is a plain host `ptr::copy_nonoverlapping`. Callers
    /// on the hot per-token path (`poot-rocm-device`'s per-step input slots) must pass
    /// `BufferRole::Input` to get that plain write; passing `Activation` there pays
    /// a staged-DMA per token instead.
    pub fn allocate_f32(&self, elems: usize, role: BufferRole) -> Result<RocmBuffer, RocmError> {
        self.allocate_zeroed("allocate_f32", elems, BufferStorage::f32(), role)
    }

    /// Allocate an uninitialized f32 buffer of `elems`, charged to `role` (Card 547a review F1/F4:
    /// caller-stated role). Same as [`Self::allocate_f32`] without the zeroing pass; only for callers
    /// that immediately overwrite the whole buffer (e.g. [`Self::upload_f32`]). On a 35B ROCm preload
    /// the zeroing pass alone costs tens of GB of single-threaded writes to slow fine-grained GTT
    /// memory.
    pub fn allocate_f32_uninit(
        &self,
        elems: usize,
        role: BufferRole,
    ) -> Result<RocmBuffer, RocmError> {
        self.allocate_uninit("allocate_f32_uninit", elems, BufferStorage::f32(), role)
    }

    /// Upload `data` into a fresh buffer charged to `role` (Card 547a review F1/F4: caller-stated role;
    /// production weight uploads pass `BufferRole::Weight`). Same pool +
    /// zero-copy semantics as [`Self::allocate_f32_uninit`].
    pub fn upload_f32(&self, data: &[f32], role: BufferRole) -> Result<RocmBuffer, RocmError> {
        let buf = self.allocate_f32_uninit(data.len(), role)?;
        // SAFETY: `buf` is a fresh allocation of exactly `size_of_val(data)` bytes, and `data` is
        // readable for that many.
        unsafe {
            self.upload_bytes_role_aware(
                buf.pool(),
                data.as_ptr() as *const u8,
                buf.alloc.as_ptr(),
                std::mem::size_of_val(data),
            )?;
        }
        Ok(buf)
    }

    /// Write raw bytes into an owned kernarg allocation, through whichever pool it was allocated from
    /// (Card 547a). The representation and byte range are validated before pointer arithmetic or
    /// host/DMA copy.
    ///
    /// Crate-private: a kernarg's bytes are device addresses, so the one safe way to fill one is
    /// [`Self::bind_kernarg`], which also keeps the addressed buffers alive.
    ///
    /// ```compile_fail,E0624
    /// fn write(ctx: &poot_rocm_runtime::RocmContext, buffer: &poot_rocm_runtime::RocmBuffer) {
    ///     let _ = ctx.write_raw_bytes(buffer, 0, &[0u8; 8]);
    /// }
    /// ```
    pub(crate) fn write_raw_bytes(
        &self,
        buf: &RocmBuffer,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<(), RocmError> {
        buf.alloc.ensure_no_host_write("write_raw_bytes")?;
        let range = checked_copy(
            buf,
            "write_raw_bytes",
            BufferStorage::raw_bytes(),
            byte_offset,
            data.len(),
            false,
        )?;
        // SAFETY: `checked_copy` proved `[byte_offset, byte_offset + byte_len)` lies inside the live
        // allocation and `byte_len` equals `data.len()`.
        unsafe {
            let dst = (buf.alloc.as_ptr() as *mut u8).add(range.byte_offset);
            self.upload_bytes_role_aware(
                buf.pool(),
                data.as_ptr(),
                dst as *mut c_void,
                range.byte_len,
            )
        }
    }

    /// Download the contents of `buf` into `out`, which must be sized to `buf.elem_count()`. Through
    /// whichever pool `buf` was allocated from (Card 547a). Synchronizes first so any queued kernel
    /// that wrote the buffer has completed.
    pub fn download_f32(&self, buf: &RocmBuffer, out: &mut [f32]) -> Result<(), RocmError> {
        buf.alloc.ensure_no_host_write("download_f32")?;
        let range = checked_copy(
            buf,
            "download_f32",
            BufferStorage::f32(),
            0,
            out.len(),
            true,
        )?;
        self.synchronize()?;
        // SAFETY: `checked_copy` proved `out` covers the whole live allocation, so `byte_len`
        // bytes are readable from it and writable into `out`; the queue is drained.
        unsafe {
            self.download_bytes_role_aware(
                buf.pool(),
                buf.alloc.as_ptr() as *const c_void,
                out.as_mut_ptr() as *mut u8,
                range.byte_len,
            )
        }
    }

    /// Overwrite `len` bytes of `buf` from byte `offset`, through whichever pool it was allocated from
    /// (Card 547a: the storage-typed, dtype-agnostic write the executor contract's memory service
    /// needs, instead of one allocator/writer per dtype). `fill(range, out)` gets consecutive destination
    /// ranges covering `offset..offset + len` and writes every byte of `out`: the buffer's own memory
    /// for a host-visible pool, a pinned slot of the upload ring (`UPLOAD_CHUNK_BYTES` at most, DMA'd
    /// asynchronously while the next is filled) for the device pool. The last copies may still be in
    /// flight on return: they complete before the next submission, synchronize or other DMA, and `buf`
    /// must stay alive until then.
    pub fn write_with(
        &self,
        buf: &RocmBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), RocmError> {
        let _write_guard = buf.alloc.try_lock_host_write("write_with")?;
        let range = checked_byte_range("write_with", buf, offset, len)?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: `range` proved `offset..offset + len` lies inside `buf`'s live allocation.
        let dst = unsafe { buf.alloc.as_ptr().byte_add(range.byte_offset) };
        match (buf.pool(), self.upload_strategy()) {
            (Pool::Fine, UploadStrategy::HostWrite) => {
                // Synchronize the compute queue and any overlapping upload-ring copy before
                // writing host-mapped memory, without draining unrelated pipelined coarse uploads.
                let base = dst as usize;
                self.drain_uploads_overlapping(base..base + len, "write_with")?;
                self.synchronize_queue("write_with")?;
                let _ctx_guard = self.enter_host_write();
                // SAFETY: `HostWrite` means the fine pool is host-visible, so `dst` is a host
                // address for `len` bytes of the live allocation; `synchronize_queue` and
                // `drain_uploads_overlapping` drained any GPU work that could touch this range,
                // `_write_guard` excludes re-entrant host access to `buf.alloc` (even via
                // clones/views), and `_ctx_guard` blocks re-entrant queue submissions while `fill`
                // holds `&mut [u8]`.
                let out = unsafe { std::slice::from_raw_parts_mut(dst.cast::<u8>(), len) };
                fill(offset..offset + len, out);
                Ok(())
            }
            _ => {
                // SAFETY: `dst` is a live allocation of `len` bytes, kept alive by `buf` (function contract).
                unsafe {
                    self.ring_write(dst, len, &mut |chunk, out| {
                        fill(offset + chunk.start..offset + chunk.end, out);
                    })?;
                }
                // An exported allocation may be read directly by another device (for example XDNA2 or
                // Vulkan) without passing through this context's queue, so host writes must land before
                // `write_with` returns (`Device::export` contract).
                if buf.alloc.is_exported() {
                    self.drain_uploads("write_with")?;
                }
                Ok(())
            }
        }
    }

    /// Read the first `out.len()` bytes of `buf` into `out`, through whichever pool it was allocated
    /// from (Card 547a). Synchronizes first so any queued kernel that wrote the buffer has completed.
    pub fn read_bytes(&self, buf: &RocmBuffer, out: &mut [u8]) -> Result<(), RocmError> {
        buf.alloc.ensure_no_host_write("read_bytes")?;
        let range = checked_byte_range("read_bytes", buf, 0, out.len())?;
        self.synchronize()?;
        // SAFETY: `range` proved `out.len()` lies inside `buf`'s live allocation, and the queue is
        // drained.
        unsafe {
            self.download_bytes_role_aware(
                buf.pool(),
                buf.alloc.as_ptr() as *const c_void,
                out.as_mut_ptr(),
                range.byte_len,
            )
        }
    }

    /// Wait until all enqueued uploads and AQL work on the context's queue have completed: drains
    /// upload-ring DMA copies, awaits pending AQL completion signals, and confirms the queue's read
    /// index has caught up with the write index recorded on entry.
    pub fn synchronize(&self) -> Result<(), RocmError> {
        self.ensure_not_poisoned("synchronize")?;
        // Upload copies in flight land first: the step that follows reads what they wrote.
        self.drain_uploads("synchronize")?;
        self.synchronize_queue("synchronize")
    }

    /// Wait for every enqueued AQL submission and spin on the queue's read index until it catches
    /// up with the write index, without draining unrelated upload-ring DMA copies.
    pub(crate) fn synchronize_queue(&self, tag: &'static str) -> Result<(), RocmError> {
        self.ensure_not_poisoned(tag)?;
        // The one host wait for everything enqueued since the last synchronize.
        self.complete_pending(tag)?;
        // Typed construction-time bound (Card 548), matching `wait_completion_bounded`.
        let timeout = self.wait_timeout.as_secs();
        // SAFETY: `queue` is the context's live queue (a `RocmContext` invariant); the index calls only
        // read or atomically bump its indices.
        unsafe {
            let queue = &*self.queue;
            let write_at_submit = (self.hsa.funcs.hsa_queue_add_write_index_relaxed)(queue, 0);
            // Spin on the read index until it reaches our submit count (busy-wait, HSA_WAIT_STATE_ACTIVE
            // semantics).
            let start = std::time::Instant::now();
            let mut spins: u64 = 0;
            loop {
                let read = (self.hsa.funcs.hsa_queue_load_read_index_scacquire)(queue);
                if read >= write_at_submit {
                    break;
                }
                // A lost device never advances the read index: fail at once, with what it reported.
                if let Some(fault) = self.timeouts.fault() {
                    return Err(self.device_lost(fault));
                }
                // Wall-clock guard, checked only once the spin has stalled, so the hot path pays nothing. Fails
                // fast on a hung dispatch instead of spinning forever at 99% CPU.
                spins = spins.wrapping_add(1);
                if spins & 0xF_FFFF == 0 && start.elapsed().as_secs() >= timeout {
                    // The queued packets may still run, so no later submission may reuse the queue.
                    self.timeouts.poison();
                    return Err(RocmError::QueueWaitTimeout(timeout, tag));
                }
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Pool allocate: `size` bytes from `pool`. Also the primitive for the kernarg buffer (the pool
    /// must have KERNARG_INIT, as `fine_pool` does on Strix Halo).
    pub(crate) fn pool_alloc(
        &self,
        pool: hsa_amd_memory_pool_t,
        size: usize,
    ) -> Result<*mut c_void, RocmError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer; the runtime validates `pool`.
        unsafe {
            check((self.hsa.funcs.hsa_amd_memory_pool_allocate)(
                pool, size, 0, &mut ptr,
            ))?;
        }
        Ok(ptr)
    }

    pub(crate) fn resource_owner(&self) -> Arc<dyn ResourceOwner> {
        self.hsa.clone()
    }

    pub(crate) fn own_buffer(
        &self,
        ptr: *mut c_void,
        elem_count: usize,
        byte_capacity: usize,
        storage: BufferStorage,
        role: BufferRole,
        pool: Pool,
    ) -> RocmBuffer {
        RocmBuffer {
            alloc: Arc::new(RocmAlloc {
                ptr: ptr as usize,
                pool,
                owner: self.resource_owner(),
                guard: std::mem::ManuallyDrop::new(self.tag_alloc(role, byte_capacity)),
                poison: self.timeouts.device_poison(),
                exported: std::sync::atomic::AtomicBool::new(false),
                host_write_active: std::sync::atomic::AtomicBool::new(false),
            }),
            elem_count,
            byte_capacity,
            storage,
        }
    }

    /// The memory domain of this context's GPU agent, decided at construction from its APU property:
    /// `Host` for a unified-memory APU, `Local` for a discrete GPU. Reported through
    /// `Device::memory_topology`.
    pub fn memory_domain(&self) -> MemoryDomain {
        self.memory_domain
    }

    /// The PCI location of this context's GPU agent, read once at construction from HSA.
    pub fn pci_address(&self) -> poot_target::Queried<poot_target::PciAddress> {
        self.pci_address
    }

    /// How host<->device transfers reach this context's fine-grained pool, decided at construction from its
    /// pool location and global flags.
    pub fn upload_strategy(&self) -> UploadStrategy {
        self.upload_strategy
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl RocmContext {
        /// Total memory of the GPU agent's device pool (bytes): the coarse-grained pool's
        /// `HSA_AMD_MEMORY_POOL_INFO_SIZE`, cached at construction (capacity is fixed for the process
        /// lifetime). `None` if the one-time SIZE query failed.
        pub fn vram_budget_bytes(&self) -> Option<u64> {
            if self.vram_total_bytes == 0 {
                None
            } else {
                Some(self.vram_total_bytes)
            }
        }

        /// Upload `data` (i32 slice) into a fresh native-I32 buffer charged to `role` (Card 547a F1/F4: caller-stated role; metadata buffers, e.g. a launch's metadata dims, pass `BufferRole::Meta`),
        /// copying the i32 bytes directly. The bit pattern is identical to u32 for small non-negative
        /// values.
        pub fn upload_i32(&self, data: &[i32], role: BufferRole) -> Result<RocmBuffer, RocmError> {
            let buf = self.allocate_uninit("upload_i32", data.len(), BufferStorage::i32(), role)?;
            // SAFETY: `buf` is a fresh allocation of exactly `size_of_val(data)` bytes, and `data` is
            // readable for that many.
            unsafe {
                self.upload_bytes_role_aware(
                    buf.pool(),
                    data.as_ptr() as *const u8,
                    buf.alloc.as_ptr(),
                    std::mem::size_of_val(data),
                )?;
            }
            Ok(buf)
        }

        /// Download packed i32/u32 words without changing their bit representation. Through whichever
        /// pool `buf` was allocated from (Card 547a).
        pub fn download_i32(&self, buf: &RocmBuffer, out: &mut [i32]) -> Result<(), RocmError> {
            buf.alloc.ensure_no_host_write("download_i32")?;
            let range = checked_copy(
                buf,
                "download_i32",
                BufferStorage::i32(),
                0,
                out.len(),
                true,
            )?;
            self.synchronize()?;
            // SAFETY: `checked_copy` proved `out` covers the whole live allocation, so `byte_len`
            // bytes are readable from it and writable into `out`; the queue is drained.
            unsafe {
                self.download_bytes_role_aware(
                    buf.pool(),
                    buf.alloc.as_ptr() as *const c_void,
                    out.as_mut_ptr() as *mut u8,
                    range.byte_len,
                )
            }
        }
    }
}
