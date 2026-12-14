//! The upload ring (dmap.md section 6.2): a device write is staged through a small ring of pinned host
//! buffers (`cuMemHostAlloc`) and copied with `cuMemcpyHtoDAsync` on the context's stream, one event per
//! slot, so the host fills slot `k + 1` while the copy engine drains slot `k`, and no host copy of the whole
//! write exists. This is llama.cpp's no-mmap loading scheme (4 pinned buffers of 64 MiB, async copies and
//! events).
//!
//! The copies run on the context's own stream, so everything submitted after a write (graph replays,
//! readbacks) is ordered after it by the stream and a write needs no synchronize of its own; a slot is
//! waited for (its event) only before the host refills it. The ring is freed after the events of the copies
//! still in flight have completed.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::sys;
use poot_runtime_common::{RING_SLOTS, RingCursor, UPLOAD_CHUNK_BYTES, chunks};

#[cfg(not(test))]
use crate::driver::CudaDriver;
use crate::driver::driver_handle;
use crate::error::PtxError;
use crate::owner::PtxOwner;
use crate::stream::StreamMark;

struct Slot {
    /// Pinned host memory of [`poot_runtime_common::UPLOAD_CHUNK_BYTES`] bytes (`cuMemHostAlloc`).
    host: *mut c_void,
    /// Recorded on the stream right after the slot's copy; complete when the host may refill the slot.
    event: sys::CUevent,
    /// A copy was enqueued from `host` and its event not yet waited for.
    in_flight: bool,
    /// What the stream had counted when the slot's copy and event were put on it: the host's wait for the event
    /// proves all of it finished.
    mark: StreamMark,
}

/// The ring a context writes through; its slots are allocated by the first write that needs them.
pub(crate) struct UploadRing {
    owner: Arc<PtxOwner>,
    slots: Vec<Slot>,
    cursor: RingCursor,
}

impl UploadRing {
    pub(crate) fn new(owner: Arc<PtxOwner>) -> Self {
        Self {
            owner,
            slots: Vec::with_capacity(RING_SLOTS),
            cursor: RingCursor::default(),
        }
    }

    /// The slot for the next chunk, ready for the host to fill: allocated if new, otherwise its previous
    /// copy proven complete. The cursor moves past the slot only once it is ready, so a failed allocation
    /// or wait leaves the ring where it was and the next write retries the same slot.
    fn next_slot(&mut self) -> Result<&mut Slot, PtxError> {
        let driver = self.owner.driver.clone();
        self.next_slot_with(|| allocate_slot(driver_handle::as_driver(&driver)))
    }

    /// [`Self::next_slot`] with the slot allocator supplied (the driver in production).
    fn next_slot_with(
        &mut self,
        allocate: impl FnOnce() -> Result<Slot, PtxError>,
    ) -> Result<&mut Slot, PtxError> {
        let index = self.cursor.index();
        if index == self.slots.len() {
            self.slots.push(allocate()?);
        }
        let slot = &mut self.slots[index];
        if slot.in_flight {
            // The slot's event was recorded on the context's stream after the slot's copy.
            self.owner
                .driver
                .synchronize_event(slot.event)
                .map_err(|error| self.owner.observe(error))?;
            self.owner.stream.finished_through(slot.mark);
            slot.in_flight = false;
        }
        self.cursor.advance();
        Ok(&mut self.slots[index])
    }

    /// Write `len` bytes at device address `dst`: `fill(range, out)` gets consecutive ranges `0..len` of at
    /// most [`poot_runtime_common::UPLOAD_CHUNK_BYTES`] and writes every byte of `out`, the pinned slot the copy reads. The
    /// copies are enqueued on the context's stream and may still be running on return.
    ///
    /// # Safety
    /// `dst..dst + len` must be a live device allocation of this context, whose context is current.
    pub(crate) unsafe fn write(
        &mut self,
        dst: sys::CUdeviceptr,
        len: usize,
        fill: &mut dyn FnMut(Range<usize>, &mut [u8]),
    ) -> Result<(), PtxError> {
        for range in chunks(len) {
            let (done, chunk) = (range.start, range.len());
            // Two commands: the chunk's copy and its slot's event record.
            let stream = self.owner.stream.enqueue(2);
            let mark = self.owner.stream.mark();
            let driver = self.owner.driver.clone();
            let slot = self.next_slot()?;
            // SAFETY: `host` is `UPLOAD_CHUNK_BYTES` bytes of pinned memory this ring owns, `chunk` of
            // them are written here, and no copy reads the slot (its event completed above).
            let out = unsafe { std::slice::from_raw_parts_mut(slot.host.cast::<u8>(), chunk) };
            fill(done..done + chunk, out);
            // SAFETY: `dst + done` is inside the allocation (function contract); the pinned slot stays
            // alive and unmodified until its event is waited for, so the asynchronous copy reads valid bytes.
            unsafe { driver.copy_to_device(dst + done as sys::CUdeviceptr, out, stream) }?;
            driver.record_event(slot.event, stream)?;
            slot.in_flight = true;
            slot.mark = mark;
        }
        Ok(())
    }
}

/// A new slot: pinned host memory of a fixed size and its event, freed once, in the ring's `Drop`.
fn allocate_slot(driver: driver_handle::DriverRef<'_>) -> Result<Slot, PtxError> {
    let host = driver.malloc_host(UPLOAD_CHUNK_BYTES)?;
    match driver.create_event(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING) {
        Ok(event) => Ok(Slot {
            host,
            event,
            in_flight: false,
            mark: StreamMark::default(),
        }),
        Err(error) => {
            // SAFETY: `host` was just allocated and is referenced nowhere else.
            unsafe { driver.free_host(host) };
            Err(PtxError::Driver(error))
        }
    }
}

impl Drop for UploadRing {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let Ok(guard) = self.owner.current_guard() else {
            // Without a current context the pinned memory and events cannot be released safely: leak them.
            return;
        };
        for slot in &self.slots {
            // The copy reading `host` must finish before the memory is freed.
            if slot.in_flight && self.owner.driver.synchronize_event(slot.event).is_err() {
                // A copy that cannot be proven complete may still read the slot: leak it.
                continue;
            }
            self.owner.driver.destroy_event(slot.event);
            // SAFETY: `host` came from `malloc_host`, no copy reads it any more, freed once.
            unsafe { self.owner.driver.free_host(slot.host) };
        }
        let _ = guard.restore();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{MockCleanup, mock_owner};

    fn fake_slot() -> Slot {
        Slot {
            host: std::ptr::null_mut(),
            event: std::ptr::null_mut(),
            in_flight: false,
            mark: StreamMark::default(),
        }
    }

    /// POOT-1100 review: the cursor moves only past a slot that is ready. A failing allocator leaves the ring
    /// where it was (no slot, cursor unmoved), so the retry allocates the same index; after the failure
    /// clears, the cursor advances once per slot and wraps without allocating again.
    /// Mutation: advance `self.cursor` before the slot is ready (the old order); the cursor skips index 0 after a
    /// failed allocation and the first assertion goes red.
    #[test]
    fn the_cursor_moves_only_past_a_ready_slot() {
        let mock = std::sync::Arc::new(MockCleanup::default());
        let mut ring = UploadRing::new(mock_owner(&mock));
        let failed = ring.next_slot_with(|| {
            Err(PtxError::Driver(cudarc::driver::DriverError(
                sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
            )))
        });
        assert!(failed.is_err());
        assert_eq!(
            (ring.cursor.index(), ring.slots.len()),
            (0, 0),
            "a failed allocation moves nothing"
        );
        for expected in 1..=RING_SLOTS {
            ring.next_slot_with(|| Ok(fake_slot()))
                .expect("a ready slot");
            assert_eq!(ring.cursor.index(), expected % RING_SLOTS);
        }
        assert_eq!(ring.slots.len(), RING_SLOTS);
        ring.next_slot_with(|| panic!("a full ring allocates nothing"))
            .expect("wraps to slot 0");
        assert_eq!(ring.cursor.index(), 1);
        // The fake slots hold no driver memory; dropping the ring would free null pointers.
        ring.slots.clear();
    }
}
