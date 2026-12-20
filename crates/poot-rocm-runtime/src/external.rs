//! Exporting ROCm GPU allocations as dma-bufs and timing what the device's memory costs to use with another
//! device at open (POOT-1280).
//!
//! On Strix Halo (`gfx1151`, Linux 7.3.5 / ROCm 7.13), KFD refuses foreign (`amdxdna`) dma-buf imports with
//! `AMDKFD_IOC_GET_DMABUF_INFO = -EINVAL`, while `hsa_amd_portable_export_dmabuf` exports GPU-pool
//! allocations (returning `(fd, offset)` within ROCr's backing slab) that both `amdxdna` (`xrt::bo`) and
//! Vulkan (`VK_EXT_external_memory_dma_buf`) import with zero copy.
//!
//! Coherency with other devices of the host's memory relies on the `HSA_FENCE_SCOPE_SYSTEM` acquire and
//! release fences that [`crate::aql::dispatch_packet_header`] already places on the first and last packets
//! of every replayed batch, so `publish` and `acquire` add no extra packet (`visibility_ns = 0` on `Host`).

use std::ffi::{c_int, c_void};
use std::os::fd::{FromRawFd, OwnedFd};
use std::time::Duration;

use poot_runtime_common::link_calibration::{
    CALIBRATION_TIMEOUT, LARGE_TRANSFER_BYTES, median_time, staging_cost,
};
use poot_target::{LinkCalibration, MemoryDomain, Queried};

use crate::bindings::{
    self, HSA_FENCE_SCOPE_SYSTEM, HSA_PACKET_HEADER_BARRIER,
    HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE, HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE,
    HSA_PACKET_TYPE_BARRIER_AND, HSA_SIGNAL_CONDITION_LT, HSA_STATUS_SUCCESS,
    HSA_WAIT_STATE_BLOCKED, hsa_barrier_and_packet_t, hsa_signal_t,
};
use crate::context::{Abandoned, Held};
use crate::error::check;
use crate::{HsaStatus, RocmBuffer, RocmContext, RocmError};

impl RocmContext {
    /// Export `buf` as a dma-buf descriptor and byte offset within that dma-buf, using
    /// `hsa_amd_portable_export_dmabuf`. Any in-flight uploads into the context are drained first, and `buf`
    /// is marked exported so later host writes through [`Self::write_with`] drain before returning.
    ///
    /// ROCr may sub-allocate small buffers out of a 2 MiB TTM slab, so the returned `offset` can be nonzero;
    /// callers must address `[offset, offset + buf.byte_capacity())` inside the returned dma-buf.
    pub fn export_dma_buf(&self, buf: &RocmBuffer) -> Result<(OwnedFd, u64), RocmError> {
        self.ensure_not_poisoned("export_dma_buf")?;
        self.drain_uploads("export_dma_buf")?;
        let mut raw_fd: c_int = -1;
        let mut offset: u64 = 0;
        // SAFETY: `buf.alloc` is a live HSA pool allocation of at least `buf.byte_capacity()` bytes;
        // `raw_fd` and `offset` are valid out-pointers.
        let status = unsafe {
            (self.hsa.funcs.hsa_amd_portable_export_dmabuf)(
                buf.alloc.as_ptr().cast_const(),
                buf.byte_capacity(),
                &mut raw_fd,
                &mut offset,
            )
        };
        check(status)?;
        if raw_fd < 0 {
            return Err(RocmError::Driver(HsaStatus { code: 0x1000 }));
        }
        buf.alloc.mark_exported();
        // SAFETY: `hsa_amd_portable_export_dmabuf` returned success with a fresh non-negative Linux file
        // descriptor that the caller owns and closes (on Linux, `hsa_amd_portable_close_dmabuf` is `close`).
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok((fd, offset))
    }
}

/// An uncounted coarse-pool allocation owned for the duration of open-time link calibration: freed via
/// `hsa_amd_memory_pool_free` on drop unless leaked after a timed-out wait.
struct RawPoolScratch<'a> {
    ctx: &'a RocmContext,
    ptr: *mut c_void,
    leaked: bool,
}

impl Drop for RawPoolScratch<'_> {
    fn drop(&mut self) {
        if !self.leaked && !self.ptr.is_null() {
            // SAFETY: `ptr` was allocated from `ctx.coarse_pool` and no transfer still references it.
            unsafe {
                let _ = (self.ctx.hsa.funcs.hsa_amd_memory_pool_free)(self.ptr);
            }
        }
    }
}

/// An HSA completion signal owned for open-time calibration: destroyed on drop unless handed to
/// `TimeoutLeaks` after a timed-out wait.
struct ScratchSignal<'a> {
    ctx: &'a RocmContext,
    signal: hsa_signal_t,
    leaked: bool,
}

impl Drop for ScratchSignal<'_> {
    fn drop(&mut self) {
        if !self.leaked && self.signal.handle != 0 {
            // SAFETY: `signal` was created for this calibration and is no longer referenced by any op.
            unsafe {
                let _ = (self.ctx.hsa.funcs.hsa_signal_destroy)(self.signal);
            }
        }
    }
}

/// Wait for `signal` to drop below 1 within [`CALIBRATION_TIMEOUT`], using the same spin-then-block wait
/// policy as production completions (`await_below_one`). On timeout, device loss or async signal error, the
/// context is poisoned and `signal` is moved to `TimeoutLeaks` so the caller leaks any buffer it addressed.
fn await_calibration_signal(
    ctx: &RocmContext,
    sig: &mut ScratchSignal<'_>,
    op: &'static str,
) -> Result<(), RocmError> {
    let signal = sig.signal;
    match crate::hsaco::await_below_one(
        CALIBRATION_TIMEOUT,
        Duration::from_millis(50),
        // SAFETY: `signal` is a live signal of this runtime.
        || unsafe { (ctx.hsa.funcs.hsa_signal_load_relaxed)(signal) },
        // SAFETY: `signal` is a live signal of this runtime.
        || unsafe {
            (ctx.hsa.funcs.hsa_signal_wait_scacquire)(
                signal,
                HSA_SIGNAL_CONDITION_LT,
                1,
                1_000_000,
                HSA_WAIT_STATE_BLOCKED,
            )
        },
        || ctx.timeouts.fault().is_some(),
    ) {
        crate::hsaco::Awaited::Completed => Ok(()),
        crate::hsaco::Awaited::DeviceLost => {
            sig.leaked = true;
            let fault = ctx.timeouts.fault().expect("device_lost observed a fault");
            Err(ctx.give_up(
                crate::context::WaitFailure::Lost(fault),
                op,
                [Abandoned {
                    signal,
                    held: Held::default(),
                }],
            ))
        }
        crate::hsaco::Awaited::SignaledError(value) => {
            sig.leaked = true;
            Err(ctx.give_up(
                crate::context::WaitFailure::SignaledError(value),
                op,
                [Abandoned {
                    signal,
                    held: Held::default(),
                }],
            ))
        }
        crate::hsaco::Awaited::TimedOut => {
            sig.leaked = true;
            Err(ctx.give_up(
                crate::context::WaitFailure::TimedOut,
                op,
                [Abandoned {
                    signal,
                    held: Held::default(),
                }],
            ))
        }
    }
}

/// Time what `ctx`'s memory costs to use with another device, as it opens:
///
/// - `staging`: round-trip host <-> coarse-pool copy through a pinned host staging buffer and
///   `hsa_amd_memory_async_copy`, matching the production `HostStaged` path for state buffers.
/// - `completion_wait_ns`: submitting an empty `HSA_PACKET_TYPE_BARRIER_AND` packet (zero dependencies,
///   system-scope acquire and release fences) onto `ctx.queue`, ringing its doorbell, and waiting on its
///   completion signal.
/// - `visibility_ns`: `0` on `MemoryDomain::Host` (every AQL replay batch already carries system-scope
///   acquire/release fences, so `publish` and `acquire` add no packet), `Unknown` on `MemoryDomain::Local`.
///
/// Uses uncounted scratch allocations and raw queue/signal operations so `ctx`'s memory counters,
/// `batch_waits` and `blocked_time` remain zero when open returns.
pub(crate) fn calibrate(ctx: &RocmContext) -> Result<LinkCalibration, RocmError> {
    let coarse_ptr = ctx.pool_alloc(ctx.coarse_pool, LARGE_TRANSFER_BYTES)?;
    let mut coarse = RawPoolScratch {
        ctx,
        ptr: coarse_ptr,
        leaked: false,
    };
    let mut pinned = Some(ctx.dma_staging(LARGE_TRANSFER_BYTES)?);
    let mut host = vec![0u8; LARGE_TRANSFER_BYTES];

    let mut raw_sig = hsa_signal_t { handle: 0 };
    // SAFETY: zero consumers with null list is valid; `raw_sig` is a valid out-pointer.
    unsafe {
        check((ctx.hsa.funcs.hsa_signal_create)(
            1,
            0,
            std::ptr::null(),
            &mut raw_sig,
        ))?;
    }
    let mut sig = ScratchSignal {
        ctx,
        signal: raw_sig,
        leaked: false,
    };

    let staging = staging_cost(|bytes| -> Result<(), RocmError> {
        let staging_buf = pinned.as_mut().expect("pinned scratch stays live");
        staging_buf.as_mut_slice()[..bytes].copy_from_slice(&host[..bytes]);
        let staged_ptr = staging_buf.agent_ptr();

        // Upload hop: host staging -> coarse pool.
        // SAFETY: `sig.signal` is live and idle.
        unsafe { (ctx.hsa.funcs.hsa_signal_store_release)(sig.signal, 1) };
        // SAFETY: `coarse.ptr` and `staged_ptr` are valid for `bytes` bytes on `ctx.gpu_agent`.
        let status = unsafe {
            (ctx.hsa.funcs.hsa_amd_memory_async_copy)(
                coarse.ptr,
                ctx.gpu_agent,
                staged_ptr.cast_const(),
                ctx.gpu_agent,
                bytes,
                0,
                std::ptr::null(),
                sig.signal,
            )
        };
        if status != HSA_STATUS_SUCCESS {
            coarse.leaked = true;
            sig.leaked = true;
            ctx.timeouts.abandon(Abandoned {
                signal: sig.signal,
                held: Held {
                    staging: pinned.take(),
                    ..Held::default()
                },
            });
            return Err(RocmError::Driver(HsaStatus { code: status }));
        }
        if let Err(error) = await_calibration_signal(ctx, &mut sig, "calibrate_upload") {
            coarse.leaked = true;
            if let Some(leaked_staging) = pinned.take() {
                std::mem::forget(leaked_staging);
            }
            return Err(error);
        }

        // Download hop: coarse pool -> host staging.
        // SAFETY: `sig.signal` is live and idle.
        unsafe { (ctx.hsa.funcs.hsa_signal_store_release)(sig.signal, 1) };
        // SAFETY: `staged_ptr` and `coarse.ptr` are valid for `bytes` bytes on `ctx.gpu_agent`.
        let status = unsafe {
            (ctx.hsa.funcs.hsa_amd_memory_async_copy)(
                staged_ptr,
                ctx.gpu_agent,
                coarse.ptr.cast_const(),
                ctx.gpu_agent,
                bytes,
                0,
                std::ptr::null(),
                sig.signal,
            )
        };
        if status != HSA_STATUS_SUCCESS {
            coarse.leaked = true;
            sig.leaked = true;
            ctx.timeouts.abandon(Abandoned {
                signal: sig.signal,
                held: Held {
                    staging: pinned.take(),
                    ..Held::default()
                },
            });
            return Err(RocmError::Driver(HsaStatus { code: status }));
        }
        if let Err(error) = await_calibration_signal(ctx, &mut sig, "calibrate_download") {
            coarse.leaked = true;
            if let Some(leaked_staging) = pinned.take() {
                std::mem::forget(leaked_staging);
            }
            return Err(error);
        }
        host[..bytes].copy_from_slice(&staging_buf.as_mut_slice()[..bytes]);
        Ok(())
    })?;

    drop(pinned);
    drop(coarse);

    // Completion wait: submit one empty BARRIER_AND packet with system-scope fences and wait for its signal.
    let layout = ctx.queue_layout();
    let ring = layout.base_address as *mut hsa_barrier_and_packet_t;
    let mask = u64::from(layout.size) - 1;
    let doorbell = layout.doorbell_signal;
    let barrier_header = HSA_PACKET_TYPE_BARRIER_AND
        | (1u16 << HSA_PACKET_HEADER_BARRIER)
        | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
        | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);

    let completion = median_time(|| -> Result<(), RocmError> {
        // SAFETY: `sig.signal` is live and idle.
        unsafe { (ctx.hsa.funcs.hsa_signal_store_release)(sig.signal, 1) };
        // SAFETY: `ctx.queue` is a freshly created, idle MULTI queue of power-of-two size (`>= 128`).
        let write_idx = unsafe { (ctx.hsa.funcs.hsa_queue_add_write_index_acq_rel)(ctx.queue, 1) };
        let slot_idx = (write_idx & mask) as usize;
        let packet = hsa_barrier_and_packet_t {
            header: crate::aql::AQL_PACKET_HEADER_INVALID,
            reserved0: 0,
            reserved1: 0,
            dep_signal: [bindings::hsa_signal_t { handle: 0 }; 5],
            reserved2: 0,
            completion_signal: sig.signal,
        };
        // SAFETY: `slot_idx` is a free slot in the queue ring (its header is `HSA_PACKET_TYPE_INVALID`,
        // initialized by `hsa_queue_create` and restored by MEC upon packet retirement). Writing bytes
        // `4..64` first, fencing, and atomically publishing the 32-bit `full_header` prevents MEC from
        // observing `0` (`HSA_PACKET_TYPE_VENDOR_SPECIFIC`) if KFD/MES restores the queue before
        // `doorbell` rings.
        unsafe {
            let slot = ring.add(slot_idx);
            crate::aql::write_aql_packet_body(slot, &packet);
            crate::aql::aql_store_fence();
            crate::aql::publish_aql_full_header(slot, barrier_header, 0);
            (ctx.hsa.funcs.hsa_signal_store_release)(doorbell, write_idx as i64);
        }
        await_calibration_signal(ctx, &mut sig, "calibrate_wait")
    })?;
    // Ensure the queue's `read_index` has caught up with the final calibration packet (and surface
    // any asynchronous queue error) before handing the new context to callers.
    ctx.synchronize_queue("calibrate_wait")?;

    let visibility_ns = if ctx.memory_domain == MemoryDomain::Host {
        Queried::Known(0)
    } else {
        Queried::Unknown
    };
    Ok(LinkCalibration {
        staging,
        visibility_ns,
        completion_wait_ns: nanoseconds(completion),
    })
}

fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}
