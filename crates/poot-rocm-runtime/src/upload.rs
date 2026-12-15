//! The upload ring (dmap.md section 6.2): a coarse-pool (device) write is staged through a small ring of
//! runtime-owned pinned host buffers and copied to the device with `hsa_amd_memory_async_copy`, so the host
//! fills slot `k + 1` while the DMA engine drains slot `k`, and no host copy of the whole write exists.
//! This is llama.cpp's no-mmap loading scheme (4 pinned buffers of 64 MiB, async copies and events), applied
//! to every coarse write instead of one buffer per write.
//!
//! A write returns with its last copies still in flight. They complete before anything else can observe or
//! overwrite the device bytes: [`RocmContext::drain_uploads`] runs ahead of every queue submission, every
//! synchronize, every other DMA and the context's drop, and a write whose destination overlaps an
//! in-flight copy drains first. The caller keeps the destination alive until then, exactly as it keeps the
//! buffers an enqueued dispatch binds. A copy whose bounded wait times out is abandoned with its staging
//! buffer and its signal (the device may still be reading it) and the context is poisoned, as for any
//! other DMA ([`RocmContext::wait_completion_bounded`]).

use crate::buffer::Pool;
use crate::context::{Abandoned, Held, StagingBuffer};
use crate::transfer::CopyBeginError;
use std::collections::VecDeque;
use std::ops::Range;
use std::rc::Rc;

use crate::{RocmContext, RocmError, bindings};
use poot_runtime_common::{RING_SLOTS, RingCursor, chunks, overlaps, slot_bytes};
use std::ffi::c_void;

/// Largest chunk copied from the read-only pinned zero buffer in one `hsa_amd_memory_async_copy`.
/// Bounded at 4 MiB so zeroing a large activation or state buffer never pins 64+ MiB of host RAM
/// just to hold zeros, while saturating DMA/blit throughput.
pub(crate) const ZERO_CHUNK_BYTES: usize = 4 << 20;

/// Maximum concurrent zero-copy chunks in flight from the shared read-only zero source.
const ZERO_IN_FLIGHT: usize = 4;

/// A copy issued and not yet proven complete.
struct InFlight {
    signal: bindings::hsa_signal_t,
    /// The device addresses it writes.
    dst: Range<usize>,
}

enum SlotState {
    /// Not allocated yet: a write that never needs the slot never pins its 64 MiB.
    Empty,
    Ready(StagingBuffer),
    Busy(StagingBuffer, InFlight),
    /// A copy not proven complete owns the staging buffer now ([`TimeoutLeaks`]); the context is poisoned.
    Abandoned,
}

/// The ring and the slot the next chunk uses.
pub(crate) struct UploadRing {
    slots: [SlotState; RING_SLOTS],
    cursor: RingCursor,
}

impl Default for UploadRing {
    fn default() -> Self {
        Self {
            slots: [
                SlotState::Empty,
                SlotState::Empty,
                SlotState::Empty,
                SlotState::Empty,
            ],
            cursor: RingCursor::default(),
        }
    }
}

impl UploadRing {
    /// A slot whose copy was never proven complete must not free its pinned memory: if a drain failed,
    /// the staging buffers of the copies still in flight are leaked rather than dropped.
    pub(crate) fn forget_in_flight(&mut self) {
        for slot in &mut self.slots {
            if let SlotState::Busy(staging, _) = std::mem::replace(slot, SlotState::Abandoned) {
                std::mem::forget(staging);
            }
        }
    }
}

impl RocmContext {
    pub(crate) fn lock_ring(&self) -> std::sync::MutexGuard<'_, UploadRing> {
        self.upload_ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Prove slot `index`'s copy complete and make its staging buffer ready for a chunk of `need` bytes (0: just
    /// settle the slot); a copy still in flight is waited for here, and nowhere else but
    /// [`Self::drain_uploads`]. A slot is pinned at the size its first chunk asks for (a power of two, at most
    /// [`poot_runtime_common::UPLOAD_CHUNK_BYTES`]) and grows only when a later chunk is larger, so a small write pins a small
    /// buffer, not 64 MiB.
    fn ready_slot(
        &self,
        ring: &mut UploadRing,
        index: usize,
        need: usize,
        tag: &'static str,
    ) -> Result<StagingBuffer, RocmError> {
        let staging = self.settled_slot(ring, index, need, tag)?;
        if staging.len() >= need {
            return Ok(staging);
        }
        // Its copy is complete, so the smaller buffer can be released; a failed pin leaves the slot empty.
        drop(staging);
        ring.slots[index] = SlotState::Empty;
        self.dma_staging(slot_bytes(need))
    }

    /// The slot's staging buffer with its last copy proven complete, allocated at [`slot_bytes`]`(need)` if new.
    fn settled_slot(
        &self,
        ring: &mut UploadRing,
        index: usize,
        need: usize,
        tag: &'static str,
    ) -> Result<StagingBuffer, RocmError> {
        match std::mem::replace(&mut ring.slots[index], SlotState::Abandoned) {
            SlotState::Empty => {
                let staging = self.dma_staging(slot_bytes(need));
                if staging.is_err() {
                    ring.slots[index] = SlotState::Empty;
                }
                staging
            }
            SlotState::Ready(staging) => Ok(staging),
            SlotState::Busy(staging, flight) => {
                // Held across the wait, which destroys the signal: a free must never poll a destroyed one.
                let mut listed = self
                    .hsa
                    .uploads_in_flight
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let held = self.wait_completion_bounded(
                    flight.signal,
                    tag,
                    Held {
                        staging: Some(staging),
                        ..Held::default()
                    },
                )?;
                listed.retain(|&signal| signal.handle != flight.signal.handle);
                Ok(held
                    .staging
                    .expect("a completed wait hands back the staging buffer it was given"))
            }
            // Only a poisoned context leaves a slot abandoned.
            SlotState::Abandoned => Err(self.refusal(tag)),
        }
    }

    /// Wait for every upload copy in flight whose destination overlaps `range` (all of them for `None`).
    fn drain_ring(
        &self,
        ring: &mut UploadRing,
        range: Option<Range<usize>>,
        tag: &'static str,
    ) -> Result<(), RocmError> {
        for index in 0..RING_SLOTS {
            let overlaps = match (&ring.slots[index], &range) {
                (SlotState::Busy(_, flight), Some(range)) => overlaps(&flight.dst, range),
                (SlotState::Busy(..), None) => true,
                _ => false,
            };
            if overlaps {
                let staging = self.ready_slot(ring, index, 0, tag)?;
                ring.slots[index] = SlotState::Ready(staging);
            }
        }
        Ok(())
    }

    /// Wait for every upload copy in flight: the ordering point ahead of a queue submission, a
    /// synchronize and any other DMA.
    pub(crate) fn drain_uploads(&self, tag: &'static str) -> Result<(), RocmError> {
        let mut ring = self.lock_ring();
        self.drain_ring(&mut ring, None, tag)
    }

    /// Wait for every upload copy in flight whose destination overlaps `range`, leaving disjoint
    /// pipelined uploads in flight.
    pub(crate) fn drain_uploads_overlapping(
        &self,
        range: Range<usize>,
        tag: &'static str,
    ) -> Result<(), RocmError> {
        let mut ring = self.lock_ring();
        self.drain_ring(&mut ring, Some(range), tag)
    }

    /// Write `len` bytes at device address `dst` (a coarse-pool allocation) through the ring:
    /// `fill(range, out)` gets consecutive ranges `0..len` of at most [`poot_runtime_common::UPLOAD_CHUNK_BYTES`] and writes
    /// every byte of `out`, the pinned slot the copy reads. Returns with the last copies in flight.
    ///
    /// # Safety
    /// `dst` must point to a live coarse-pool allocation of at least `len` bytes that stays alive until
    /// the next [`Self::drain_uploads`] returns.
    pub(crate) unsafe fn ring_write(
        &self,
        dst: *mut c_void,
        len: usize,
        fill: &mut dyn FnMut(Range<usize>, &mut [u8]),
    ) -> Result<(), RocmError> {
        self.ensure_not_poisoned("ring_write")?;
        let base = dst as usize;
        let mut ring = self.lock_ring();
        // An earlier copy to bytes this write covers must land first, or the later write could be undone.
        self.drain_ring(&mut ring, Some(base..base + len), "ring_write")?;
        for range in chunks(len) {
            let (done, chunk) = (range.start, range.len());
            let index = ring.cursor.index();
            ring.cursor.advance();
            let mut staging = self.ready_slot(&mut ring, index, chunk, "ring_write")?;
            fill(done..done + chunk, &mut staging.as_mut_slice()[..chunk]);
            // SAFETY: `dst + done` is inside the allocation (function contract) and `staging` holds `chunk`
            // freshly written bytes; the copy's staging buffer moves into the ring slot, which keeps it pinned
            // and alive until the copy is proven complete.
            let begun =
                unsafe { self.dma_copy_begin(dst.byte_add(done), staging.agent_ptr(), chunk, &[]) };
            match begun {
                Ok(signal) => {
                    self.hsa
                        .uploads_in_flight
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(signal);
                    ring.slots[index] = SlotState::Busy(
                        staging,
                        InFlight {
                            signal,
                            dst: base + done..base + done + chunk,
                        },
                    );
                }
                Err(CopyBeginError::BeforeSubmit(error)) => {
                    // Nothing was submitted for this chunk: the slot is free again.
                    ring.slots[index] = SlotState::Ready(staging);
                    // The chunks before it are in flight; the caller drops `dst` on this error, so wait.
                    self.drain_ring(&mut ring, None, "ring_write")?;
                    return Err(error);
                }
                Err(CopyBeginError::UncertainSubmit { error, signal }) => {
                    // Submission state is uncertain: abandon this chunk's signal and staging
                    // buffer, abandon every earlier busy slot too, and poison so neither staging
                    // buffers nor `dst` are freed while copies may still run.
                    self.timeouts.abandon(Abandoned {
                        signal,
                        held: Held {
                            staging: Some(staging),
                            ..Held::default()
                        },
                    });
                    self.abandon_busy_ring_slots(&mut ring);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Move every busy slot in `ring` onto the leak list and mark it abandoned.
    fn abandon_busy_ring_slots(&self, ring: &mut UploadRing) {
        for slot in &mut ring.slots {
            if matches!(slot, SlotState::Busy(..))
                && let SlotState::Busy(staging, flight) =
                    std::mem::replace(slot, SlotState::Abandoned)
            {
                self.timeouts.abandon(Abandoned {
                    signal: flight.signal,
                    held: Held {
                        staging: Some(staging),
                        ..Held::default()
                    },
                });
            }
        }
    }

    /// Return a read-only pinned zero buffer of at least `len.min(ZERO_CHUNK_BYTES)` bytes,
    /// allocating or growing it lazily. Never mutated after creation, so multiple concurrent zero
    /// copies can read from it at once.
    fn ready_zero_source(&self, len: usize) -> Result<Rc<StagingBuffer>, RocmError> {
        let need = len.min(ZERO_CHUNK_BYTES);
        let mut slot = self
            .zero_source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = slot.as_ref()
            && existing.len() >= need
        {
            return Ok(Rc::clone(existing));
        }
        // No zero-fill copy is in flight here (`zero_fill` waits before returning, and `RocmContext`
        // is `!Sync`), so replacing an undersized source drops the old pin cleanly.
        let fresh = Rc::new(self.dma_staging(slot_bytes(need))?);
        *slot = Some(Rc::clone(&fresh));
        Ok(fresh)
    }

    /// Zero `len` bytes of a non-host-addressable allocation at `dst` using
    /// `hsa_amd_memory_async_copy` from the context's read-only pinned zero source, and wait until
    /// every chunk's fresh completion signal reaches `0`.
    ///
    /// Never calls `hsa_amd_memory_fill` (POOT-1673):
    /// - `hsa_ext_amd.h` makes no completion or ordering guarantee for `hsa_amd_memory_fill` and
    ///   does not document `HSA_STATUS_ERROR` (`0x1000`).
    /// - ROCr 7.2.3 (`Runtime::FillMemory` -> `GpuAgent::DmaFill` ->
    ///   `BlitKernel::SubmitLinearFillCommand`) dispatches `KernelType::Fill` on `QueueUtility`
    ///   using a single reused `completion_signal_` reset with `hsa_signal_store_relaxed(..., 1)`
    ///   and returns `0x1000` on any non-zero wait result.
    /// - Empirically on gfx1151 / ROCm 7.2.3 it returned `HSA_STATUS_SUCCESS` before zeros were
    ///   visible (1/38.9M in a standalone HSA C probe) and `0x1000` with old data still present.
    ///
    /// `hsa_amd_memory_async_copy` with a fresh per-chunk signal gives a documented completion
    /// contract (`0` on completion, `< 0` on async error). Every chunk's completion signal is
    /// proven `0` (with acquire ordering) before this method returns, so the zeros are ordered
    /// before any later write, dispatch, download or free. On any uncertain submission or wait
    /// failure, every in-flight signal and the pinned zero source are abandoned and the context is
    /// poisoned so neither staging memory nor the destination allocation is freed or recycled while
    /// a hardware write may still land.
    ///
    /// # Safety
    /// `dst` must point to a live allocation of at least `len` bytes.
    unsafe fn zero_fill_dma(&self, dst: *mut c_void, len: usize) -> Result<(), RocmError> {
        if len == 0 {
            return Ok(());
        }
        self.ensure_not_poisoned("zero_fill")?;
        let base = dst as usize;
        // Any prior upload copy targeting these bytes must land before we zero them.
        self.drain_ring(&mut self.lock_ring(), Some(base..base + len), "zero_fill")?;

        let source = self.ready_zero_source(len)?;
        let chunk_size = source.len();
        let mut in_flight: VecDeque<bindings::hsa_signal_t> =
            VecDeque::with_capacity(ZERO_IN_FLIGHT);

        let abandon_all = |signals: VecDeque<bindings::hsa_signal_t>| {
            for signal in signals {
                self.timeouts.abandon(Abandoned {
                    signal,
                    held: Held {
                        shared_staging: Some(Rc::clone(&source)),
                        ..Held::default()
                    },
                });
            }
        };

        let mut offset = 0usize;
        while offset < len {
            if in_flight.len() == ZERO_IN_FLIGHT {
                let oldest = in_flight.pop_front().expect("len == ZERO_IN_FLIGHT");
                if let Err(failure) = self.await_signal(oldest) {
                    let unfinished =
                        std::iter::once(oldest)
                            .chain(in_flight)
                            .map(|signal| Abandoned {
                                signal,
                                held: Held {
                                    shared_staging: Some(Rc::clone(&source)),
                                    ..Held::default()
                                },
                            });
                    return Err(self.give_up(failure, "zero_fill", unfinished));
                }
                // SAFETY: `oldest` reached 0, so the copy using it completed; destroyed once.
                unsafe {
                    let _ = (self.hsa.funcs.hsa_signal_destroy)(oldest);
                }
            }
            let chunk = (len - offset).min(chunk_size);
            // SAFETY: `dst + offset` is inside the live allocation for `chunk` bytes and `source`
            // is a read-only pinned zero buffer of at least `chunk` bytes kept alive until every
            // copy reading it completes or is abandoned.
            match unsafe {
                self.dma_copy_begin(dst.byte_add(offset), source.agent_ptr(), chunk, &[])
            } {
                Ok(signal) => in_flight.push_back(signal),
                Err(CopyBeginError::BeforeSubmit(error)) => {
                    // Nothing was submitted for this chunk; prove earlier chunks complete before
                    // returning so the caller can safely drop `dst`. If an earlier chunk fails to
                    // complete, abandon the rest and poison so `dst` is leaked.
                    while let Some(signal) = in_flight.pop_front() {
                        if let Err(failure) = self.await_signal(signal) {
                            let unfinished =
                                std::iter::once(signal)
                                    .chain(in_flight)
                                    .map(|sig| Abandoned {
                                        signal: sig,
                                        held: Held {
                                            shared_staging: Some(Rc::clone(&source)),
                                            ..Held::default()
                                        },
                                    });
                            return Err(self.give_up(failure, "zero_fill", unfinished));
                        }
                        // SAFETY: `signal` reached 0; destroyed once.
                        unsafe {
                            let _ = (self.hsa.funcs.hsa_signal_destroy)(signal);
                        }
                    }
                    return Err(error);
                }
                Err(CopyBeginError::UncertainSubmit { error, signal }) => {
                    in_flight.push_back(signal);
                    abandon_all(in_flight);
                    return Err(error);
                }
            }
            offset += chunk;
        }

        while let Some(signal) = in_flight.pop_front() {
            if let Err(failure) = self.await_signal(signal) {
                let unfinished = std::iter::once(signal)
                    .chain(in_flight)
                    .map(|sig| Abandoned {
                        signal: sig,
                        held: Held {
                            shared_staging: Some(Rc::clone(&source)),
                            ..Held::default()
                        },
                    });
                return Err(self.give_up(failure, "zero_fill", unfinished));
            }
            // SAFETY: `signal` reached 0; destroyed once.
            unsafe {
                let _ = (self.hsa.funcs.hsa_signal_destroy)(signal);
            }
        }
        Ok(())
    }

    /// Zero `len` bytes of a fresh allocation at device address `dst` in `pool`.
    ///
    /// - A host-addressable allocation ([`Pool::Fine`] under [`UploadStrategy::HostWrite`]) is
    ///   zeroed directly on the host with `write_bytes(0)`, ordered before GPU use by AQL header
    ///   publication and packet 0's system-scope acquire fence.
    /// - Any non-host-addressable allocation ([`Pool::Coarse`], or [`Pool::Fine`] under
    ///   [`UploadStrategy::Dma`]) is zeroed through [`Self::zero_fill_dma`]
    ///   (`hsa_amd_memory_async_copy` from a read-only pinned zero buffer, waiting on every
    ///   chunk's fresh completion signal to reach `0`), never through `hsa_amd_memory_fill`.
    ///
    /// # Safety
    /// `dst` must point to a live allocation of at least `len` bytes, 4-byte aligned.
    pub(crate) unsafe fn zero_fill(
        &self,
        pool: Pool,
        dst: *mut c_void,
        len: usize,
    ) -> Result<(), RocmError> {
        if self.is_host_addressable(pool) {
            // No poison check: host zeroing touches no queue or DMA engine, and a poisoned context
            // still hands out host-visible kernarg buffers. Drain any overlapping ring range as a
            // second line of defence; on a poisoned context allocations are leaked anyway.
            let base = dst as usize;
            match self.drain_ring(&mut self.lock_ring(), Some(base..base + len), "zero_fill") {
                Err(_) if self.is_poisoned() => {}
                drained => drained?,
            }
            // SAFETY: `is_host_addressable` means `dst` is a host address of `len` bytes of a live
            // allocation (function contract) that nothing else references yet.
            unsafe { std::ptr::write_bytes(dst.cast::<u8>(), 0, len) };
            return Ok(());
        }
        // SAFETY: `dst` is a live allocation of at least `len` bytes (function contract).
        unsafe { self.zero_fill_dma(dst, len) }
    }
}

/// How long a free waits for a copy into the memory it releases before it leaks the memory instead.
const FREE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

impl crate::owner::HsaRuntimeOwner {
    /// Wait until no upload copy is in flight; `false` if one cannot be proven complete in [`FREE_WAIT`].
    /// The signals are only observed: the ring still owns them and settles their slots on its next write.
    pub(crate) fn await_uploads(&self) -> bool {
        let signals = self
            .uploads_in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        signals.iter().all(|&signal| {
            // A free has no context to ask about a fault: it waits out its bound and leaks.
            crate::hsaco::await_below_one(
                FREE_WAIT,
                std::time::Duration::from_millis(2),
                // SAFETY: `signal` is live: the ring destroys a signal only after removing it from this list,
                // under the lock held here.
                || unsafe { (self.hsa.funcs.hsa_signal_load_relaxed)(signal) },
                // SAFETY: as above.
                || unsafe {
                    (self.hsa.funcs.hsa_signal_wait_scacquire)(
                        signal,
                        bindings::HSA_SIGNAL_CONDITION_LT,
                        1,
                        1_000_000,
                        bindings::HSA_WAIT_STATE_BLOCKED,
                    )
                },
                || false,
            ) == crate::hsaco::Awaited::Completed
        })
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl UploadRing {
        /// The pinned bytes the ring holds.
        pub(crate) fn pinned_bytes(&self) -> usize {
            self.slots
                .iter()
                .map(|slot| match slot {
                    SlotState::Ready(staging) | SlotState::Busy(staging, _) => staging.len(),
                    SlotState::Empty | SlotState::Abandoned => 0,
                })
                .sum()
        }

        /// Whether slot `index` is currently abandoned.
        pub(crate) fn is_abandoned(&self, index: usize) -> bool {
            matches!(self.slots[index], SlotState::Abandoned)
        }
    }

    impl RocmContext {
        /// Exercise [`Self::settled_slot`] directly for an abandoned-slot refusal test.
        pub(crate) fn settle_upload_slot_for_test(
            &self,
            index: usize,
            need: usize,
            tag: &'static str,
        ) -> Result<(), RocmError> {
            let mut ring = self.lock_ring();
            let staging = self.settled_slot(&mut ring, index, need, tag)?;
            ring.slots[index] = SlotState::Ready(staging);
            Ok(())
        }
    }
}
