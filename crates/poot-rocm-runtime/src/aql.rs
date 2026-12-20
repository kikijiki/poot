use crate::context::WaitFailure;
use crate::{KernelHandle, RocmContext, bindings, publication};
use std::ffi::c_void;

/// Header value an unpublished AQL packet template carries (`HSA_PACKET_TYPE_INVALID = 1`).
///
/// Never use `0` here: HSA packet type `0` is `HSA_PACKET_TYPE_VENDOR_SPECIFIC` (an executable AMD
/// PM4 packet format on ROCr/MEC), whereas type `1` is `HSA_PACKET_TYPE_INVALID`, which
/// `hsa_queue_create` initializes every slot to and MEC restores upon retiring each consumed
/// packet. Because `hsa_queue_add_write_index_acq_rel` advances the queue's shared write dispatch
/// index before `ring_doorbell`, KFD/MES queue eviction and restore across a recycled doorbell
/// aperture (or an active `HSA_QUEUE_TYPE_MULTI` queue) causes MEC to poll reserved slots before
/// `ring_doorbell`; keeping `HSA_PACKET_TYPE_INVALID` in bytes `0..4` until atomic 32-bit
/// `full_header` publication prevents MEC from consuming an unpublished slot.
pub(crate) const AQL_PACKET_HEADER_INVALID: u16 = bindings::HSA_PACKET_TYPE_INVALID;

/// Size of an AQL packet's leading atomic `full_header` word (`header: u16` + `setup`/`reserved0: u16`),
/// skipped during `write_body` and published atomically as one `u32` after `aql_store_fence`.
const AQL_FULL_HEADER_BYTES: usize = 4;

/// Copy bytes `4..64` of a 64-byte AQL packet into `slot`, leaving bytes `0..4`
/// (`HSA_PACKET_TYPE_INVALID` in the free ring slot) untouched by any non-atomic write.
///
/// # Safety
///
/// `slot` must point to a writable, 4-byte-aligned 64-byte AQL slot that no other host thread
/// writes concurrently.
pub(crate) unsafe fn write_aql_packet_body<P: Copy>(slot: *mut P, packet: &P) {
    const {
        assert!(
            std::mem::size_of::<P>() == 64,
            "AQL packet must be exactly 64 bytes"
        );
        assert!(
            std::mem::align_of::<P>() >= std::mem::align_of::<std::sync::atomic::AtomicU32>(),
            "AQL packet must be at least 4-byte aligned"
        );
    }
    let body_bytes = std::mem::size_of::<P>() - AQL_FULL_HEADER_BYTES;
    // SAFETY: both `packet` and `slot` are valid 64-byte `P` objects that do not overlap; copying
    // bytes `4..64` stays in bounds and avoids touching the atomic `full_header` word at `0..4`.
    unsafe {
        let src = std::ptr::from_ref(packet)
            .cast::<u8>()
            .add(AQL_FULL_HEADER_BYTES);
        let dst = slot.cast::<u8>().add(AQL_FULL_HEADER_BYTES);
        std::ptr::copy_nonoverlapping(src, dst, body_bytes);
    }
}

/// Architecture store barrier ordering packet-body writes (`bytes 4..64`) ahead of atomic 32-bit
/// `full_header` publication (`bytes 0..4`), matching ROCr's PM4 packet writer `sfence` so
/// write-combining ring mappings cannot expose a valid header ahead of `kernarg_address` or
/// `completion_signal`.
#[inline]
pub(crate) fn aql_store_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` is baseline `x86_64` (SSE) with no memory operands.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }
}

/// Atomically release-store the 32-bit AQL `full_header` word (`header | (upper_u16 << 16)`, where
/// `upper_u16` is `setup` for `HSA_PACKET_TYPE_KERNEL_DISPATCH` or `reserved0 = 0` for
/// `HSA_PACKET_TYPE_BARRIER_AND`) into `slot`.
///
/// # Safety
///
/// `slot` must point to the 4-byte-aligned 64-byte AQL slot whose body `write_aql_packet_body`
/// wrote and `aql_store_fence` ordered.
pub(crate) unsafe fn publish_aql_full_header<P>(slot: *mut P, header: u16, upper_u16: u16) {
    const {
        assert!(
            std::mem::size_of::<P>() == 64,
            "AQL packet must be exactly 64 bytes"
        );
        assert!(
            std::mem::align_of::<P>() >= std::mem::align_of::<std::sync::atomic::AtomicU32>(),
            "AQL packet must be at least 4-byte aligned"
        );
    }
    let full_header = u32::from(header) | (u32::from(upper_u16) << 16);
    // SAFETY: `slot` is 4-byte aligned (`align_of::<P>() >= 4`); `full_header` sits at byte offset 0.
    unsafe {
        let full_header_ptr = slot.cast::<std::sync::atomic::AtomicU32>();
        (*full_header_ptr).store(full_header, std::sync::atomic::Ordering::Release);
    }
}

/// One kernel-dispatch packet as record encodes it: everything a replay copies into the ring, with the
/// header `INVALID` and no completion signal, both of which publication sets.
pub(crate) fn kernel_dispatch_packet(
    kernel: &KernelHandle,
    kernarg_address: *mut c_void,
    geometry: DispatchGeometry,
) -> bindings::hsa_kernel_dispatch_packet_t {
    let grid = geometry.grid();
    let block = geometry.block();
    let setup = if block.1 == 1 && block.2 == 1 && grid.1 == 1 && grid.2 == 1 {
        1u16
    } else if block.2 == 1 && grid.2 == 1 {
        2u16
    } else {
        3u16
    };
    bindings::hsa_kernel_dispatch_packet_t {
        header: AQL_PACKET_HEADER_INVALID,
        setup,
        workgroup_size_x: block.0,
        workgroup_size_y: block.1,
        workgroup_size_z: block.2,
        reserved0: 0,
        grid_size_x: grid.0,
        grid_size_y: grid.1,
        grid_size_z: grid.2,
        private_segment_size: kernel.private_segment_size().max(256),
        group_segment_size: kernel.group_segment_size(),
        kernel_object: kernel.kernel_object(),
        kernarg_address,
        reserved2: 0,
        completion_signal: bindings::hsa_signal_t { handle: 0 },
    }
}

/// Build the AQL header for packet `packet_index` of a `packet_count`-packet batch.
///
/// Every packet sets `BARRIER` so packets on the queue execute in order (without `BARRIER`,
/// gfx1151 / ROCm 7.2.3 can dispatch out of order). The first packet acquires at `SYSTEM` scope so
/// preceding host writes and `hsa_amd_memory_async_copy` transfers (whose DMA/SDMA engine may be
/// outside the compute coherency domain, per `hsa_ext_amd.h`) are visible to GPU caches; the last
/// packet releases at `SYSTEM` scope so GPU writes are flushed to system scope before host reads or
/// `hsa_amd_memory_async_copy` downloads. Interior packet edges stay at `AGENT` scope.
pub(crate) fn dispatch_packet_header(packet_index: usize, packet_count: usize) -> u16 {
    let acquire = if packet_index == 0 {
        bindings::HSA_FENCE_SCOPE_SYSTEM
    } else {
        bindings::HSA_FENCE_SCOPE_AGENT
    };
    let release = if packet_index + 1 == packet_count {
        bindings::HSA_FENCE_SCOPE_SYSTEM
    } else {
        bindings::HSA_FENCE_SCOPE_AGENT
    };
    bindings::HSA_PACKET_TYPE_KERNEL_DISPATCH
        | (1u16 << bindings::HSA_PACKET_HEADER_BARRIER)
        | (acquire << bindings::HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
        | (release << bindings::HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE)
}

/// The context-free half of [`LiveAqlChunkSink`]: everything `write_body` and `publish_header` touch - the ring pointer, the encoded packets and the completion signals - with no `RocmContext` field, so a model-free test can construct it over a synthetic
/// ring and assert publication behavior instead of reading source (card 617).
///
/// `ring` is the live queue's `base_address`, so every slot index passed here (masked by the
/// validated power-of-two queue size, after the queue half's `wait_for_space` proved the packet
/// processor has consumed it) addresses a free slot the packet processor is not reading. The writer
/// shares that ring with the queue half and never touches the queue, the doorbell or the context.
pub(crate) struct AqlRingWriter<'a> {
    /// The packets of one [`crate::PacketBlock`], in submission order.
    pub(crate) packets: &'a [bindings::hsa_kernel_dispatch_packet_t],
    pub(crate) completion: bindings::hsa_signal_t,
    /// The completion signals of every packet before the final one, in packet order, when the
    /// dispatches are individually timed; empty otherwise, and those packets carry the null signal.
    pub(crate) dispatch_signals: &'a [bindings::hsa_signal_t],
    pub(crate) ring: *mut bindings::hsa_kernel_dispatch_packet_t,
}

impl AqlRingWriter<'_> {
    /// Copy bytes `4..64` of `packets[packet_index]` into `ring[slot_index]`, leaving bytes `0..4`
    /// (`HSA_PACKET_TYPE_INVALID` in the free ring slot) untouched until `publish_header`. The
    /// final packet carries `completion`; an earlier one carries its `dispatch_signals` entry when
    /// dispatches are individually timed, else the null signal.
    pub(crate) fn write_body(
        &mut self,
        packet_index: usize,
        slot_index: u64,
        is_final_packet: bool,
    ) {
        let completion_signal = if is_final_packet {
            self.completion
        } else {
            self.dispatch_signals
                .get(packet_index)
                .copied()
                .unwrap_or(bindings::hsa_signal_t { handle: 0 })
        };
        let packet = bindings::hsa_kernel_dispatch_packet_t {
            completion_signal,
            ..self.packets[packet_index]
        };
        // SAFETY: `slot_index` addresses a free, 64-byte-aligned slot of the ring (see
        // `AqlRingWriter`), and only this thread writes it.
        unsafe {
            write_aql_packet_body(self.ring.add(slot_index as usize), &packet);
        }
    }

    /// Order every preceding `write_body` store of the chunk ahead of `publish_header`.
    pub(crate) fn fence_bodies(&mut self) {
        aql_store_fence();
    }

    /// Atomically release-store the 32-bit `header | (setup << 16)` word of the slot whose body
    /// `write_body` just wrote and `fence_bodies` ordered, so the packet processor observes `setup`
    /// and the valid `HSA_PACKET_TYPE_KERNEL_DISPATCH` header together in one atomic transition
    /// from `HSA_PACKET_TYPE_INVALID`.
    pub(crate) fn publish_header(&mut self, packet_index: usize, slot_index: u64) {
        let header = dispatch_packet_header(packet_index, self.packets.len());
        let setup = self.packets[packet_index].setup;
        // SAFETY: `slot_index` addresses the 4-byte-aligned slot whose body `write_body` wrote.
        unsafe {
            publish_aql_full_header(self.ring.add(slot_index as usize), header, setup);
        }
    }
}

/// Publishes packets into the context's live AQL ring. `doorbell` is the context queue's doorbell
/// signal, and this half owns the only [`publication::AqlChunkSink`] methods that call HSA
/// (`reserve`, `wait_for_space`, `ring_doorbell`); the two ring methods forward to the
/// [`AqlRingWriter`] field, which needs no queue. `writer.ring` is the queue's `base_address`, so
/// every slot index either half passes (masked by the validated power-of-two queue size, after
/// `wait_for_space` proved the packet processor has consumed it) addresses a free slot of the ring.
pub(crate) struct LiveAqlChunkSink<'a> {
    pub(crate) context: &'a RocmContext,
    pub(crate) doorbell: bindings::hsa_signal_t,
    pub(crate) writer: AqlRingWriter<'a>,
}

impl publication::AqlChunkSink for LiveAqlChunkSink<'_> {
    /// Only the queue-space wait can fail: it says why, and the caller, which holds the batch,
    /// abandons it before building the error.
    type Error = WaitFailure;

    fn reserve(&mut self, packet_count: usize) -> Result<u64, Self::Error> {
        // SAFETY: `context.queue` is the context's live queue (a `RocmContext` invariant).
        Ok(unsafe {
            (self.context.hsa.funcs.hsa_queue_add_write_index_acq_rel)(
                self.context.queue,
                packet_count as u64,
            )
        })
    }

    fn wait_for_space(
        &mut self,
        write_index: u64,
        packet_count: usize,
        queue_size: u64,
    ) -> Result<(), Self::Error> {
        let timeout = self.context.wait_timeout.as_secs();
        let start = std::time::Instant::now();
        let mut spins: u64 = 0;
        let mut waited = false;
        let outcome = loop {
            // SAFETY: `context.queue` is the context's live queue (a `RocmContext` invariant).
            let read_index = unsafe {
                (self.context.hsa.funcs.hsa_queue_load_read_index_relaxed)(self.context.queue)
            };
            if write_index + packet_count as u64 - read_index <= queue_size {
                break Ok(());
            }
            waited = true;
            if let Some(fault) = self.context.timeouts.fault() {
                break Err(WaitFailure::Lost(fault));
            }
            spins = spins.wrapping_add(1);
            if spins & 0xFFFF == 0 && start.elapsed().as_secs() >= timeout {
                break Err(WaitFailure::TimedOut);
            }
            std::thread::yield_now();
        };
        if waited {
            self.context.record_blocked(start.elapsed());
        }
        outcome
    }

    fn write_body(
        &mut self,
        packet_index: usize,
        slot_index: u64,
        is_final_packet: bool,
    ) -> Result<(), Self::Error> {
        self.writer
            .write_body(packet_index, slot_index, is_final_packet);
        Ok(())
    }

    fn fence_bodies(&mut self) {
        self.writer.fence_bodies();
    }

    fn publish_header(&mut self, packet_index: usize, slot_index: u64) -> Result<(), Self::Error> {
        self.writer.publish_header(packet_index, slot_index);
        Ok(())
    }

    fn ring_doorbell(&mut self, packet_index: u64) -> Result<(), Self::Error> {
        // SAFETY: `doorbell` is the live queue's doorbell signal.
        unsafe {
            (self.context.hsa.funcs.hsa_signal_store_release)(self.doorbell, packet_index as i64);
        }
        Ok(())
    }
}

/// Why [`DispatchGeometry::new`] refused a dispatch: the packet it would build is one the HSA
/// packet processor rejects as malformed (`HSA_STATUS_ERROR_INVALID_PACKET_FORMAT`), or one whose
/// 16-bit workgroup fields cannot hold the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DispatchGeometryViolation {
    /// A grid dimension is 0: the dispatch would launch no work-items.
    #[error("grid {axis} is 0")]
    ZeroGrid {
        /// The grid dimension that is 0.
        axis: DispatchAxis,
    },
    /// A workgroup dimension is 0.
    #[error("workgroup {axis} is 0")]
    ZeroBlock {
        /// The workgroup dimension that is 0.
        axis: DispatchAxis,
    },
    /// One workgroup dimension exceeds the per-dimension ceiling.
    #[error("workgroup {axis} is {value}, above the per-dimension limit {max}")]
    BlockAxisTooLarge {
        /// The workgroup dimension over the limit.
        axis: DispatchAxis,
        /// The requested size of that dimension.
        value: u32,
        /// The per-dimension ceiling (the AMDGPU workgroup invocation limit).
        max: u32,
    },
    /// The workgroup's invocation count exceeds the device ceiling.
    #[error("workgroup invocations {invocations} exceed the limit {max}")]
    BlockInvocationsTooLarge {
        /// The product of the three workgroup dimensions.
        invocations: u64,
        /// The device ceiling on invocations per workgroup.
        max: u32,
    },
}

/// A dispatch dimension, for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchAxis {
    /// The first (fastest-varying) dimension.
    X,
    /// The second dimension.
    Y,
    /// The third dimension.
    Z,
}

impl std::fmt::Display for DispatchAxis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        })
    }
}

const AXES: [DispatchAxis; 3] = [DispatchAxis::X, DispatchAxis::Y, DispatchAxis::Z];

/// A dispatch's grid and workgroup size, proven to fit a well-formed kernel-dispatch packet. The
/// only constructor is [`Self::new`], and the packet writer takes this type, so geometry that skipped
/// validation cannot reach a ring slot and the writer's `u16` workgroup fields cannot truncate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DispatchGeometry {
    grid: (u32, u32, u32),
    block: (u16, u16, u16),
}

impl DispatchGeometry {
    /// Check a dispatch's grid (work-items) and workgroup size: every dimension nonzero, every
    /// workgroup dimension and the invocation count within
    /// [`poot_target::AMDGPU_MAX_WORKGROUP_INVOCATIONS`]. That constant, not a live query here, is
    /// trusted because it is the documented gfx9+ ceiling and the live caps test ties it to
    /// the live agent's `HSA_AGENT_INFO_WORKGROUP_MAX_SIZE` and `HSA_AGENT_INFO_WORKGROUP_MAX_DIM` in the ROCm device lane.
    /// Runs before any ring slot is reserved.
    pub(crate) fn new(
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<Self, DispatchGeometryViolation> {
        const MAX: u32 = poot_target::AMDGPU_MAX_WORKGROUP_INVOCATIONS;
        const _: () = assert!(
            MAX <= u16::MAX as u32,
            "the packet's workgroup fields are u16"
        );
        let grid_axes = [grid.0, grid.1, grid.2];
        let block_axes = [block.0, block.1, block.2];
        for (axis, &value) in AXES.into_iter().zip(&grid_axes) {
            if value == 0 {
                return Err(DispatchGeometryViolation::ZeroGrid { axis });
            }
        }
        for (axis, &value) in AXES.into_iter().zip(&block_axes) {
            if value == 0 {
                return Err(DispatchGeometryViolation::ZeroBlock { axis });
            }
            if value > MAX {
                return Err(DispatchGeometryViolation::BlockAxisTooLarge {
                    axis,
                    value,
                    max: MAX,
                });
            }
        }
        let invocations = block_axes.iter().map(|&b| u64::from(b)).product::<u64>();
        if invocations > u64::from(MAX) {
            return Err(DispatchGeometryViolation::BlockInvocationsTooLarge {
                invocations,
                max: MAX,
            });
        }
        // Each axis is at most `MAX`, which fits `u16` (asserted above).
        Ok(Self {
            grid,
            block: (block.0 as u16, block.1 as u16, block.2 as u16),
        })
    }

    pub(crate) fn grid(self) -> (u32, u32, u32) {
        self.grid
    }

    pub(crate) fn block(self) -> (u16, u16, u16) {
        self.block
    }
}
