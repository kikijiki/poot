use crate::pipeline::next_buffer_id;
use crate::{DeviceLoss, Ownership, WgpuBuffer, WgpuContext, WgpuError};
use poot_runtime_common::checked_byte_range;
use poot_target::BufferStorage;
#[cfg(any(test, feature = "test-support"))]
use poot_target::{ElementKind, LogicalDType};
use wgpu::util::DeviceExt;

/// One `queue.submit` the context made, to wait for with [`WgpuContext::wait_submission`]. Returned by
/// [`WgpuContext::submit_cached`]; it can only name a submission of the queue that made it.
pub struct QueuedWork {
    seq: u64,
    index: wgpu::SubmissionIndex,
}

/// One submitted batch of queued writes whose staging buffers wgpu retains until a device poll retires
/// its submission.
struct InFlightStaging<I> {
    seq: u64,
    index: I,
    bytes: usize,
}

/// Context-wide accounting for [`WgpuContext::write_with`] staging buffers, both unsubmitted (queued on
/// wgpu's pending-writes encoder) and submitted (retained by wgpu's submission tracker until a device
/// poll observes completion). Bounding the sum across calls keeps multi-tensor weight loads within
/// [`PENDING_STAGING_BYTES`] of transient staging memory while keeping two [`FLUSH_STAGING_BYTES`]
/// batches pipelined between the host and the queue.
pub(crate) struct StagingWindow<I> {
    next_seq: u64,
    unsubmitted_bytes: usize,
    in_flight_bytes: usize,
    in_flight: std::collections::VecDeque<InFlightStaging<I>>,
}

impl<I: Clone> StagingWindow<I> {
    pub(crate) fn new() -> Self {
        Self {
            next_seq: 0,
            unsubmitted_bytes: 0,
            in_flight_bytes: 0,
            in_flight: std::collections::VecDeque::with_capacity(8),
        }
    }

    pub(crate) fn unsubmitted_bytes(&self) -> usize {
        self.unsubmitted_bytes
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.unsubmitted_bytes + self.in_flight_bytes
    }

    /// Whether `unsubmitted_bytes` should be submitted on its own before queuing a `padded`-byte chunk
    /// so no single upload submission exceeds [`FLUSH_STAGING_BYTES`].
    pub(crate) fn needs_pre_chunk_flush(&self, padded: usize) -> bool {
        self.unsubmitted_bytes > 0 && self.unsubmitted_bytes + padded > FLUSH_STAGING_BYTES
    }

    /// Whether retiring in-flight (or unsubmitted) staging is required before allocating `padded` more
    /// bytes so total live staging stays within [`PENDING_STAGING_BYTES`].
    pub(crate) fn needs_retire(&self, padded: usize) -> bool {
        self.live_bytes() > 0 && self.live_bytes() + padded > PENDING_STAGING_BYTES
    }

    /// Drain the unsubmitted byte tally right before `queue.submit` consumes wgpu's pending writes.
    pub(crate) fn take_unsubmitted_before_submit(&mut self) -> usize {
        std::mem::replace(&mut self.unsubmitted_bytes, 0)
    }

    /// Assign the next monotonic submission sequence number and, when the submission carried queued
    /// staging bytes, track it until a poll retires it.
    pub(crate) fn record_submitted(&mut self, index: &I, staged_bytes: usize) -> u64 {
        self.next_seq += 1;
        let seq = self.next_seq;
        if staged_bytes > 0 {
            self.in_flight_bytes += staged_bytes;
            self.in_flight.push_back(InFlightStaging {
                seq,
                index: index.clone(),
                bytes: staged_bytes,
            });
        }
        seq
    }

    /// Record `padded` bytes newly queued as pending writes; returns `true` when the
    /// unsubmitted batch reached [`FLUSH_STAGING_BYTES`] and should be submitted now.
    pub(crate) fn record_queued_bytes(&mut self, padded: usize) -> bool {
        self.unsubmitted_bytes += padded;
        self.unsubmitted_bytes >= FLUSH_STAGING_BYTES
    }

    /// Oldest in-flight upload submission not yet confirmed retired by a poll.
    pub(crate) fn oldest_in_flight(&self) -> Option<(u64, I)> {
        self.in_flight
            .front()
            .map(|entry| (entry.seq, entry.index.clone()))
    }

    /// Mark every submitted batch retired (a full queue drain or an empty-queue poll status).
    pub(crate) fn on_queue_empty(&mut self) {
        self.in_flight.clear();
        self.in_flight_bytes = 0;
    }

    /// Mark every submitted batch up through `seq` retired after waiting on `seq`.
    pub(crate) fn retire_through(&mut self, seq: u64) {
        while self.in_flight.front().is_some_and(|entry| entry.seq <= seq) {
            let entry = self.in_flight.pop_front().expect("front checked");
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(entry.bytes);
        }
    }
}

/// Construction-time options for [`WgpuContext::new_with_options`]: typed configuration, never an
/// environment read in library code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgpuContextOptions {
    /// How long a wait for the device may take before the context counts it as hung: the wait then
    /// fails with [`WgpuError::WaitTimeout`] and poisons the context.
    pub wait_timeout: std::time::Duration,
    /// Print every link of an uncaptured wgpu error (a deferred validation error that has no label to name
    /// its resource) before the process panics on it. It only adds detail to a fatal error: wgpu's own
    /// handler panics, and this one re-raises, so it never decides whether an error is fatal.
    pub uncaptured_error_diagnostics: bool,
}

impl Default for WgpuContextOptions {
    fn default() -> Self {
        Self {
            wait_timeout: std::time::Duration::from_secs(600),
            uncaptured_error_diagnostics: false,
        }
    }
}

/// Whether the device is still usable. Shared with wgpu's device-lost callback, which runs on a wgpu
/// thread: it records why the device is gone, and a bounded wait that expires poisons the context the
/// same way, so every later call is refused.
#[derive(Default)]
pub(crate) struct DeviceHealth {
    poisoned: std::sync::atomic::AtomicBool,
    lost: std::sync::OnceLock<DeviceLoss>,
}

impl DeviceHealth {
    /// The device is gone; the first loss is kept.
    pub(crate) fn lose(&self, loss: DeviceLoss) {
        let _ = self.lost.set(loss);
        self.poison();
    }

    pub(crate) fn poison(&self) {
        self.poisoned
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Refuse `op` once the context is poisoned.
    pub(crate) fn check_live(&self, op: &'static str) -> Result<(), WgpuError> {
        if self.poisoned.load(std::sync::atomic::Ordering::Acquire) {
            return Err(WgpuError::Poisoned { op });
        }
        Ok(())
    }

    /// The typed error for a device wgpu reported lost, if it did.
    pub(crate) fn check_not_lost(&self) -> Result<(), WgpuError> {
        match self.lost.get() {
            Some(loss) => Err(WgpuError::DeviceLost(loss.clone())),
            None => Ok(()),
        }
    }
}

impl WgpuContext {
    // Device-resident path: keep intermediates on the GPU across dispatches (no per-op host round-trip).
    // Upload inputs once, dispatch over persistent buffers, download only the final output. This is the
    // decode speedup; the per-op `dispatch` above stays for simple cases.

    /// Upload f32 data to a persistent device buffer.
    pub fn upload_f32(&self, data: &[f32]) -> WgpuBuffer {
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dev"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        WgpuBuffer {
            buf,
            elem_count: data.len(),
            id: next_buffer_id(),
            storage: BufferStorage::f32(),
            imported: None,
            _guard: Some(self.tag_alloc(
                poot_runtime_common::BufferRole::Weight,
                std::mem::size_of_val(data),
            )),
        }
    }

    /// Upload exact i32 bytes as a device buffer, for a kernel param declared `Slice<i32>` (a
    /// `PackedDequant`/`PackedContraction` carrier or an index buffer). The storage buffer is
    /// dtype-agnostic bytes; the SPIR-V declares the i32 interpretation.
    #[cfg(any(test, feature = "test-support"))]
    pub fn upload_i32(&self, data: &[i32]) -> WgpuBuffer {
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dev_i32"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        WgpuBuffer {
            buf,
            elem_count: data.len(),
            id: next_buffer_id(),
            storage: BufferStorage::i32(),
            imported: None,
            _guard: Some(self.tag_alloc(
                poot_runtime_common::BufferRole::Weight,
                std::mem::size_of_val(data),
            )),
        }
    }

    /// Upload raw IEEE-754 half-precision bits as a device buffer, for a kernel param declared
    /// `Slice<f16>` (card 154's SPIR-V cooperative-matrix matmul operands). Each `u16` is a narrowed
    /// f16's bit pattern (e.g. from `poot_tensor::float::f32_to_f16`), little-endian, 2 bytes per element;
    /// `upload_f32` would upload the same element count as 4-byte words, which the coopmat kernel's
    /// byte-addressed `Slice<f16>` binding would index at the wrong stride.
    #[cfg(any(test, feature = "test-support"))]
    pub fn upload_f16(&self, data: &[u16]) -> WgpuBuffer {
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dev_f16"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        WgpuBuffer {
            buf,
            elem_count: data.len(),
            id: next_buffer_id(),
            storage: BufferStorage::f16(),
            imported: None,
            _guard: Some(self.tag_alloc(
                poot_runtime_common::BufferRole::Weight,
                std::mem::size_of_val(data),
            )),
        }
    }

    /// Upload u32 data to a device buffer, for a kernel param the body declares as `Slice<u32>`, e.g. a
    /// shape-generic kernel's runtime dimensions (`dims: &[u32]`). Same storage as the i32/f32 forms.
    #[cfg(any(test, feature = "test-support"))]
    pub fn upload_u32(&self, data: &[u32]) -> WgpuBuffer {
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dev_u32"),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        WgpuBuffer {
            buf,
            elem_count: data.len(),
            id: next_buffer_id(),
            // No fixed tensor dtype: this generic word buffer serves dims metadata, seeds, scratch
            // and packed rows alike, each named by the caller, not this allocation (card 527).
            storage: BufferStorage::dense(ElementKind::I32, LogicalDType::RawBytes),
            imported: None,
            _guard: Some(self.tag_alloc(
                poot_runtime_common::BufferRole::Meta,
                std::mem::size_of_val(data),
            )),
        }
    }

    /// A fresh uninitialized persistent device buffer of `elems` f32, for a dispatch's output, which
    /// every poot-wgpu-device caller fully overwrites before anything reads it (one compute kernel writes every
    /// output element; `DynamicUpdateSlice`'s kernel materializes base-or-update per element). Card 138:
    /// going through `upload_f32(&vec![0.0; elems])` allocated and zero-filled a host `Vec` and copied it
    /// via `create_buffer_init`, an H2D transfer of a value nothing reads; with ~1 output
    /// buffer per dispatch and hundreds of dispatches/token on the un-fused decode path it dominated the
    /// wgpu quant path's per-token H2D bytes (qwen2.5-1.5B Q4_K_M dropped from ~9 MB/token to a few
    /// KB/token). Do not use this for a buffer whose zero content matters (e.g. a KV-cache seed); use
    /// [`WgpuContext::upload_f32`] with an explicit zero vector.
    #[cfg(any(test, feature = "test-support"))]
    pub fn alloc_f32(&self, elems: usize) -> WgpuBuffer {
        self.alloc_f32_labeled(elems, "dev_out")
    }

    /// Same as [`WgpuContext::alloc_f32`], with a caller-supplied wgpu debug label instead of the generic
    /// `"dev_out"`, so a deferred wgpu validation error naming this buffer's
    /// `ResourceErrorIdent` (`"{type} with '{label}' label"`) identifies which buffer produced it.
    #[cfg(any(test, feature = "test-support"))]
    pub fn alloc_f32_labeled(&self, elems: usize, label: &str) -> WgpuBuffer {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (elems * 4) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.buffer_allocs.set(self.buffer_allocs.get() + 1);
        WgpuBuffer {
            buf,
            elem_count: elems,
            id: next_buffer_id(),
            storage: BufferStorage::f32(),
            imported: None,
            _guard: Some(self.tag_alloc(poot_runtime_common::BufferRole::Output, elems * 4)),
        }
    }

    /// Submit `work` to the queue, behind the ownership transfers queued to go ahead of it
    /// ([`Self::transfer_ownership`]), in one `queue.submit`. Every submission of the context goes through
    /// here. wgpu 31 returns no submission index when the work never reached the driver (the queue was
    /// invalidated), which is refused through the same fault path as a lost device.
    pub(crate) fn submit_queue(
        &self,
        work: impl IntoIterator<Item = wgpu::CommandBuffer>,
    ) -> Result<QueuedWork, WgpuError> {
        let ahead = self.ahead.take();
        let staged = self.staging.borrow_mut().take_unsubmitted_before_submit();
        let index = self
            .queue
            .submit(ahead.into_iter().chain(work))
            .ok_or_else(|| self.queue_invalidated("submit"))?;
        let seq = self.staging.borrow_mut().record_submitted(&index, staged);
        Ok(QueuedWork { seq, index })
    }

    /// The typed error for a `queue.submit` that returned no submission index: the queue was
    /// invalidated, so the work never reached the driver. A device wgpu reported lost is named as such
    /// ([`WgpuError::DeviceLost`], like [`Self::staging_refused`]), else the invalidation itself.
    fn queue_invalidated(&self, op: &'static str) -> WgpuError {
        match self.health.check_not_lost() {
            Err(lost) => lost,
            Ok(()) => WgpuError::QueueInvalidated { op },
        }
    }

    /// Submit the ownership transfers queued to go ahead of the next submission, if any, by themselves.
    pub(crate) fn submit_ahead(&self) -> Result<(), WgpuError> {
        if !self.ahead.borrow().is_empty() {
            self.native_submits.set(self.native_submits.get() + 1);
            self.submit_queue(None)?;
        }
        Ok(())
    }

    /// Block until `submission`, and every submission before it, has completed. A caller that keeps a
    /// bounded window of submissions in flight (a long prefill cut into several, ~1e5 dispatches) waits
    /// for the oldest one here, so the device keeps the newer ones to run while the host encodes the next:
    /// the submitted work retires and its transient per-dispatch resources are freed without ever
    /// draining the queue. Nothing is read back. Bounded like every wait on the device.
    pub fn wait_submission(&self, submission: &QueuedWork) -> Result<(), WgpuError> {
        self.waits.set(self.waits.get() + 1);
        self.wait(Some(submission))
    }

    /// Drain the queue: [`Self::wait`] for every submission.
    pub(crate) fn wait_idle(&self) -> Result<(), WgpuError> {
        self.wait(None)
    }

    /// The one wait for the device: blocks until `submission` (`None`: every submission) has completed,
    /// for at most the configured bound. A bound that passes poisons the context and fails with
    /// [`WgpuError::WaitTimeout`]; a device wgpu reported lost while waiting fails with
    /// [`WgpuError::DeviceLost`]. Every later call is refused as [`WgpuError::Poisoned`].
    fn wait(&self, submission: Option<&QueuedWork>) -> Result<(), WgpuError> {
        self.health.check_live("wait")?;
        self.submit_ahead()?;
        let target_seq = submission.map(|s| s.seq);
        let started = std::time::Instant::now();
        let polled = self.device.poll(wgpu::PollType::Wait {
            submission_index: submission.map(|s| s.index.clone()),
            timeout: Some(self.wait_timeout),
        });
        self.blocked.set(self.blocked.get() + started.elapsed());
        match polled {
            Ok(status) => {
                if target_seq.is_none() || status.is_queue_empty() {
                    self.transferred.borrow_mut().clear();
                    self.staging.borrow_mut().on_queue_empty();
                } else if let Some(seq) = target_seq {
                    self.staging.borrow_mut().retire_through(seq);
                }
                self.health.check_not_lost()
            }
            Err(wgpu::PollError::Timeout) => {
                self.health.poison();
                Err(WgpuError::WaitTimeout {
                    secs: self.wait_timeout.as_secs(),
                })
            }
            Err(wgpu::PollError::WrongSubmissionIndex(requested, successful)) => {
                Err(WgpuError::WrongSubmissionIndex {
                    requested,
                    successful,
                })
            }
            // Unreachable on Vulkan, which can always wait; a backend that cannot wait cannot be waited
            // for at all, so the context is poisoned like a timed-out wait.
            Err(wgpu::PollError::CantWait) => {
                self.health.poison();
                Err(WgpuError::CannotWait)
            }
        }
    }

    /// A zero-filled, writable, readable buffer of `elems` native elements of `storage`, charged to
    /// `role` (Card 546a/547a: the storage-typed, role-typed allocation the executor contract's memory
    /// service needs, instead of one allocator per dtype).
    pub fn alloc_storage(
        &self,
        role: poot_runtime_common::BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<WgpuBuffer, WgpuError> {
        self.health.check_live("alloc_storage")?;
        let bytes = (elems.max(1) * storage.element().byte_width()).div_ceil(4) * 4;
        if bytes as u64 > self.max_buffer_size {
            return Err(WgpuError::AllocationTooLarge {
                role,
                bytes,
                limit: self.max_buffer_size,
            });
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{role:?}")),
            size: bytes as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if pollster::block_on(scope.pop()).is_some() {
            return Err(WgpuError::OutOfMemory { role, bytes });
        }
        self.buffer_allocs.set(self.buffer_allocs.get() + 1);
        Ok(WgpuBuffer {
            buf,
            elem_count: elems.max(1),
            id: next_buffer_id(),
            storage,
            imported: None,
            _guard: Some(self.tag_alloc(role, bytes)),
        })
    }

    /// Why `Queue::write_buffer_with` returned no staging view for `len` bytes at `offset`. The range was
    /// checked before the call, so what is left is the device: a device wgpu reported lost (the typed
    /// [`WgpuError::DeviceLost`]) or one that refused the staging allocation.
    fn staging_refused(&self, op: &'static str, offset: usize, len: usize) -> WgpuError {
        match self.health.check_not_lost() {
            Err(lost) => lost,
            Ok(()) => WgpuError::StagingRefused { op, offset, len },
        }
    }

    /// Overwrite `len` bytes of `buf` from byte `offset` (a whole number of its elements, padded to a
    /// word; Card 546a), in chunks of at most [`WRITE_CHUNK_BYTES`], each one wgpu staging allocation:
    /// `fill(range, out)` gets consecutive destination ranges covering `offset..offset + len`, at most
    /// 1 MiB at a time, so no host copy of the whole exists. The device writes whole words: `offset` and
    /// `len` must be multiples of four, except that a write reaching the end of the buffer may end
    /// mid-word (its last word is zero-padded). Queued staging is tracked across calls: each
    /// [`FLUSH_STAGING_BYTES`] batch is submitted so the device begins copying while the host fills the
    /// next, and before total unsubmitted plus in-flight staging exceeds [`PENDING_STAGING_BYTES`] the
    /// oldest upload submission is waited on so wgpu retires and frees its staging buffers. Asynchronous:
    /// ordered before the next submitted work by the queue. A write to an imported buffer is acquired and
    /// released around it and waited for, so the other drivers of its memory see it as this returns.
    pub fn write_with(
        &self,
        buf: &WgpuBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), WgpuError> {
        if !buf.is_imported() {
            return self.queue_writes(buf, offset, len, fill);
        }
        checked_byte_range("write_with", buf, offset, len)?;
        self.transfer_ownership([buf], Ownership::Acquire)?;
        // wgpu puts queued writes ahead of a submission's command buffers, so the acquire goes by itself.
        self.submit_ahead()?;
        let written = self.queue_writes(buf, offset, len, fill);
        // The queued writes go ahead of the release, in the submission the wait makes.
        self.transfer_ownership([buf], Ownership::Release)?;
        self.wait_idle()?;
        written
    }

    /// Submit queued writes currently pending on the queue without encoding compute work.
    fn flush_unsubmitted_staging(&self) -> Result<(), WgpuError> {
        if self.staging.borrow().unsubmitted_bytes() > 0 {
            self.native_submits.set(self.native_submits.get() + 1);
            self.submit_queue(None)?;
        }
        Ok(())
    }

    /// Wait for the oldest in-flight upload submission (or flush and wait if only unsubmitted staging is
    /// held) so wgpu retires the submission and frees its transient staging buffer allocations.
    fn retire_oldest_staging(&self) -> Result<(), WgpuError> {
        let oldest = self
            .staging
            .borrow()
            .oldest_in_flight()
            .map(|(seq, index)| QueuedWork { seq, index });
        if let Some(oldest) = oldest {
            self.waits.set(self.waits.get() + 1);
            self.wait(Some(&oldest))
        } else if self.staging.borrow().unsubmitted_bytes() > 0 {
            self.flush_unsubmitted_staging()?;
            self.waits.set(self.waits.get() + 1);
            self.wait_idle()
        } else {
            Ok(())
        }
    }

    /// The writes of [`Self::write_with`], queued with context-wide staging backpressure.
    fn queue_writes(
        &self,
        buf: &WgpuBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), WgpuError> {
        checked_byte_range("write_with", buf, offset, len)?;
        let capacity = buf.elem_count * buf.storage().element().byte_width();
        let reaches_end = offset + len == capacity;
        if !offset.is_multiple_of(4) || (!len.is_multiple_of(4) && !reaches_end) {
            return Err(WgpuError::Misaligned {
                op: "write_with",
                offset,
                len,
            });
        }
        let mut scratch = vec![0u8; SCRATCH_BYTES.min(len)];
        let mut done = 0;
        while done < len {
            let chunk = WRITE_CHUNK_BYTES.min(len - done);
            let padded = chunk.div_ceil(4) * 4;
            if self.staging.borrow().needs_pre_chunk_flush(padded) {
                self.flush_unsubmitted_staging()?;
            }
            while self.staging.borrow().needs_retire(padded) {
                self.retire_oldest_staging()?;
            }
            let size = wgpu::BufferSize::new(padded as u64).expect("a chunk is non-empty");
            let mut view = self
                .queue
                .write_buffer_with(&buf.buf, (offset + done) as wgpu::BufferAddress, size)
                .ok_or_else(|| self.staging_refused("write_with", offset + done, padded))?;
            // wgpu's staging view is write-only (it may be write-combined memory): the caller's encoder
            // fills a cache-sized scratch, and each scratch run is copied into the view.
            let mut at = 0;
            while at < chunk {
                let run = SCRATCH_BYTES.min(chunk - at);
                let run_range = offset + done + at..offset + done + at + run;
                fill(run_range, &mut scratch[..run]);
                view.slice(at..at + run).copy_from_slice(&scratch[..run]);
                at += run;
            }
            view.slice(chunk..padded).fill(0);
            drop(view);
            done += chunk;
            if self.staging.borrow_mut().record_queued_bytes(padded) {
                self.flush_unsubmitted_staging()?;
            }
        }
        Ok(())
    }
}

/// The largest range one [`WgpuContext::write_with`] chunk covers: one staging allocation.
pub const WRITE_CHUNK_BYTES: usize = 64 << 20;

/// The bytes the caller's `fill` is handed at a time: a scratch that stays in cache between the encoder's
/// writes and the copy into wgpu's write-only staging view.
const SCRATCH_BYTES: usize = 1 << 20;

/// Unsubmitted staging bytes [`WgpuContext::write_with`] accumulates before submitting an upload batch.
const FLUSH_STAGING_BYTES: usize = WRITE_CHUNK_BYTES;

/// Total unsubmitted plus in-flight staging bytes [`WgpuContext::write_with`] keeps live across calls
/// before waiting on the oldest submitted upload batch: two [`FLUSH_STAGING_BYTES`] batches pipelined.
pub(crate) const PENDING_STAGING_BYTES: usize = 2 * WRITE_CHUNK_BYTES;

#[cfg(test)]
mod staging_window_tests {
    use super::{FLUSH_STAGING_BYTES, PENDING_STAGING_BYTES, StagingWindow, WRITE_CHUNK_BYTES};

    /// Many sub-chunk writes accumulate across calls, flush once they reach `FLUSH_STAGING_BYTES`, and
    /// require retiring only the oldest batch once two batches (`PENDING_STAGING_BYTES`) are in flight.
    /// Mutation: reset `unsubmitted_bytes` between writes or skip `retire_through`; `needs_retire` never
    /// fires or stays stuck after retiring the oldest batch.
    #[test]
    fn sub_chunk_writes_accumulate_across_calls_and_retire_oldest_in_order() {
        let mut w = StagingWindow::<u32>::new();
        let step = 16 << 20;
        for i in 0..3 {
            assert!(!w.needs_pre_chunk_flush(step));
            assert!(!w.needs_retire(step));
            assert!(
                !w.record_queued_bytes(step),
                "write {i} stays below flush threshold"
            );
        }
        assert_eq!(w.unsubmitted_bytes(), 48 << 20);

        // Fourth 16 MiB write reaches 64 MiB and triggers the first upload submission.
        assert!(w.record_queued_bytes(step));
        let staged_1 = w.take_unsubmitted_before_submit();
        assert_eq!(staged_1, FLUSH_STAGING_BYTES);
        let seq_1 = w.record_submitted(&101, staged_1);
        assert_eq!(w.unsubmitted_bytes(), 0);
        assert_eq!(w.live_bytes(), FLUSH_STAGING_BYTES);

        // Second 64 MiB batch fills while batch 1 is still in flight (pipelined double-buffering).
        for _ in 0..3 {
            assert!(!w.needs_retire(step));
            assert!(!w.record_queued_bytes(step));
        }
        assert!(!w.needs_retire(step));
        assert!(w.record_queued_bytes(step));
        let staged_2 = w.take_unsubmitted_before_submit();
        let seq_2 = w.record_submitted(&202, staged_2);
        assert_eq!(w.live_bytes(), PENDING_STAGING_BYTES);

        // Any further write past `PENDING_STAGING_BYTES` demands retiring the oldest batch (`seq_1`)
        // while keeping `seq_2` in flight.
        assert!(w.needs_retire(step));
        assert_eq!(w.oldest_in_flight(), Some((seq_1, 101)));
        w.retire_through(seq_1);
        assert_eq!(w.live_bytes(), FLUSH_STAGING_BYTES);
        assert_eq!(w.oldest_in_flight(), Some((seq_2, 202)));
        assert!(!w.needs_retire(step));

        // Full queue drain retires everything remaining.
        w.on_queue_empty();
        assert_eq!(w.live_bytes(), 0);
        assert_eq!(w.oldest_in_flight(), None);
    }

    /// A partial unsubmitted batch followed by a full `WRITE_CHUNK_BYTES` chunk flushes the partial batch
    /// first so no single submission exceeds `FLUSH_STAGING_BYTES` and retiring the oldest batch makes
    /// room for the full chunk within `PENDING_STAGING_BYTES`.
    #[test]
    fn partial_batch_before_full_chunk_flushes_first_and_bounds_peak_bytes() {
        let mut w = StagingWindow::<u32>::new();
        let staged_1 = FLUSH_STAGING_BYTES;
        let seq_1 = w.record_submitted(&1, staged_1);

        let partial = 60 << 20;
        assert!(!w.needs_retire(partial));
        assert!(!w.record_queued_bytes(partial));
        assert_eq!(w.live_bytes(), FLUSH_STAGING_BYTES + partial);

        // Next chunk is a full 64 MiB: pre-chunk flush turns the 60 MiB into its own submission so
        // retiring `seq_1` (64 MiB) leaves `60 + 64 = 124 MiB <= 128 MiB` while `seq_2` stays in flight.
        assert!(w.needs_pre_chunk_flush(WRITE_CHUNK_BYTES));
        let staged_2 = w.take_unsubmitted_before_submit();
        assert_eq!(staged_2, partial);
        let seq_2 = w.record_submitted(&2, staged_2);

        assert!(w.needs_retire(WRITE_CHUNK_BYTES));
        w.retire_through(seq_1);
        assert!(!w.needs_retire(WRITE_CHUNK_BYTES));
        assert_eq!(w.oldest_in_flight(), Some((seq_2, 2)));
        assert!(w.live_bytes() + WRITE_CHUNK_BYTES <= PENDING_STAGING_BYTES);
    }
}

/// Test-only writable-buffer and flush entry points for the runtime-level `submit_cached` fault
/// and storage-check tests (`src/tests.rs`), which need a `COPY_DST` word buffer they rewrite in
/// place, independent of any executor.
#[cfg(test)]
pub(crate) mod test_only {
    use crate::WgpuBuffer;
    use crate::WgpuContext;
    use crate::WgpuError;
    use crate::context::one_shot::checked_storage;
    use crate::pipeline::next_buffer_id;
    use poot_target::{BufferStorage, ElementKind, LogicalDType};

    use wgpu::util::DeviceExt;

    impl WgpuContext {
        /// Upload u32 data to a persistent device buffer that can later be rewritten in place.
        /// Crate-private test helper for runtime-level `submit_cached` fault/memory tests (`src/tests.rs`).
        pub(crate) fn upload_u32_writable(&self, data: &[u32]) -> WgpuBuffer {
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("dev_slot_u32"),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
            WgpuBuffer {
                buf,
                elem_count: data.len(),
                id: next_buffer_id(),
                // Card 527: E4M3FN packed rows are this function's documented caller; other packed or
                // metadata payloads may reuse it too, so the logical dtype stays opaque here as well.
                storage: BufferStorage::dense(ElementKind::I32, LogicalDType::RawBytes),
                imported: None,
                _guard: Some(self.tag_alloc(
                    poot_runtime_common::BufferRole::Weight,
                    std::mem::size_of_val(data),
                )),
            }
        }

        /// i32 counterpart of [`WgpuContext::write_f32`]'s writable upload (for a `Slice<i32>`-typed slot,
        /// e.g. a paged decode's slot map). Crate-private test helper for `src/tests.rs`.
        pub(crate) fn upload_i32_writable(&self, data: &[i32]) -> WgpuBuffer {
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("dev_slot_i32"),
                    contents: bytemuck::cast_slice(data),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                });
            WgpuBuffer {
                buf,
                elem_count: data.len(),
                id: next_buffer_id(),
                storage: BufferStorage::i32(),
                imported: None,
                _guard: Some(self.tag_alloc(
                    poot_runtime_common::BufferRole::Input,
                    std::mem::size_of_val(data),
                )),
            }
        }

        /// u32 counterpart of [`WgpuContext::write_f32`]. Same storage check, against the generic word-buffer
        /// tag every `upload_u32`/`upload_u32_writable` caller uses (card 527): dims metadata, E4M3FN packed
        /// rows and packed-quant payloads all share it, so there is no single dtype to name.
        /// Crate-private test helper for the runtime-level `submit_cached` fault re-check test (`src/tests.rs`).
        pub(crate) fn write_u32(&self, buf: &WgpuBuffer, data: &[u32]) -> Result<(), WgpuError> {
            checked_storage(
                "write_u32",
                buf,
                BufferStorage::dense(ElementKind::I32, LogicalDType::RawBytes),
            )?;
            debug_assert_eq!(
                buf.elem_count,
                data.len(),
                "write_u32: buffer/data length mismatch"
            );
            self.queue
                .write_buffer(&buf.buf, 0, bytemuck::cast_slice(data));
            Ok(())
        }

        /// Block until every submitted GPU command has completed, draining the queue. Test-only:
        /// production waits name a [`QueuedWork`] or are a readback's own sync.
        pub(crate) fn poll_wait(&self) -> Result<(), WgpuError> {
            self.waits.set(self.waits.get() + 1);
            self.wait_idle()
        }

        /// Submit and complete this queue's pending uploads without encoding compute work or checking
        /// pending kernel faults. Polling alone does not submit queued writes. Test-only helper.
        pub(crate) fn flush_uploads_and_wait(&self) -> Result<(), WgpuError> {
            self.native_submits.set(self.native_submits.get() + 1);
            self.submit_queue(None)?;
            self.poll_wait()
        }
    }
}
