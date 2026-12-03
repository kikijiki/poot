use crate::WgpuError;
use poot_codegen::CompiledKernel;
use poot_target::{BufferStorage, ElementKind, LogicalDType, StorageLayout};

use std::rc::Rc;
use std::sync::Arc;

use crate::context::external::Imported;

pub(crate) fn workgroup_count(threads: u32, wg: u32) -> u32 {
    threads.div_ceil(wg.max(1))
}

/// Raw per-axis workgroup counts for a launch (`threads` / `wg`), before any over-cap fold.
pub(crate) fn raw_groups(threads: [u32; 3], wg: [u32; 3]) -> [u32; 3] {
    [
        workgroup_count(threads[0], wg[0]),
        workgroup_count(threads[1], wg[1]),
        workgroup_count(threads[2], wg[2]),
    ]
}

/// Fold a 1-D grid over the device cap and validate every axis. On success returns the launch grid;
/// on a grid that cannot be folded within the cap returns [`WgpuError::GridCap`] carrying both
/// the raw grid and the device limit.
pub(crate) fn resolve_groups(
    threads: [u32; 3],
    wg: [u32; 3],
    max_workgroups: u32,
) -> Result<[u32; 3], WgpuError> {
    let raw = raw_groups(threads, wg);
    let folded = poot_runtime_common::fold_grid(raw, max_workgroups, max_workgroups)
        .ok_or(WgpuError::GridCap(raw, max_workgroups))?;
    if folded.iter().any(|&g| g == 0 || g > max_workgroups) {
        return Err(WgpuError::GridCap(folded, max_workgroups));
    }
    Ok(folded)
}

/// The `u32` lengths the WGSL kernel ABI passes for `lens` element counts: a count past `u32::MAX` is a
/// typed [`WgpuError::KernelLengthTooLarge`], never a truncated length (a kernel trusts it as a bound).
pub(crate) fn kernel_lens(lens: impl IntoIterator<Item = usize>) -> Result<Vec<u32>, WgpuError> {
    lens.into_iter()
        .map(|elems| {
            poot_runtime_common::kernel_len_u32(elems)
                .map_err(|_| WgpuError::KernelLengthTooLarge { elems })
        })
        .collect()
}

/// The X-thread extent of a folded (or 1-D) launch: `groups[0] * wg[0]`. Shared codegen reconstructs
/// the linear index as `group_y * x_extent + global_id.x` from this value, which the runtime appends
/// to the length buffer at slot `param_count`.
pub(crate) fn x_extent(groups: [u32; 3], wg: [u32; 3]) -> u32 {
    groups[0].saturating_mul(wg[0].max(1))
}

/// One kernel parameter of a recorded dispatch: a window of `buffer` that starts `offset` bytes in and holds `elems`
/// native elements of the plan's own count (never the buffer's capacity: an arena slot's buffer is sized to its
/// largest occupant). The offset is fixed when the dispatch is recorded.
#[derive(Clone, Copy)]
pub struct WgpuKernelArg<'a> {
    /// The buffer the kernel reads or writes.
    pub buffer: &'a WgpuBuffer,
    /// Byte offset of the window in `buffer`: a multiple of the device's storage binding alignment.
    pub offset: u64,
    /// Native element count of the window.
    pub elems: usize,
}

impl<'a> WgpuKernelArg<'a> {
    /// A window from the buffer's base holding `elems` elements.
    pub fn at_base(buffer: &'a WgpuBuffer, elems: usize) -> Self {
        Self {
            buffer,
            offset: 0,
            elems,
        }
    }
}

/// A persistent device buffer (stays on the GPU across dispatches). Cloning shares the GPU buffer
/// (`wgpu::Buffer` is Arc-backed); reshape uses this to alias its input.
#[derive(Clone)]
pub struct WgpuBuffer {
    pub(crate) buf: wgpu::Buffer,
    pub(crate) elem_count: usize,
    /// A cheap identity tag distinct on every allocation (see [`next_buffer_id`]) and shared across
    /// clones. Card 156 phase 3: the cached-decode ping-pong KV recovery pointer-compares it against its
    /// two held physical buffers to recover parity / detect a new seed (spec 137 B2), without wgpu-internal
    /// resource ids.
    pub(crate) id: u64,
    /// Element kind, logical dtype and layout, set at allocation (card 527, R471-009/R484-001): before
    /// this field, a wgpu buffer carried no element kind at all (unlike ROCm/PTX's `BufferElement`).
    pub(crate) storage: BufferStorage,
    /// The other driver's allocation this buffer is over, where it is imported (POOT-1279), with the
    /// exporter's hold on it: kept by every clone, so by every recording that holds one.
    pub(crate) imported: Option<Rc<Imported>>,
    /// This allocation's role-tagged live-bytes guard (Card 547a: the one memory service); `None` for an
    /// imported buffer, which allocates nothing (its exporter counts it). Shared via `Arc` so every clone
    /// aliases the same guard, exactly as every clone aliases the same `wgpu::Buffer`: the role's live bytes
    /// decrement once, when the last clone drops. Never read: its only purpose is the decrement its `Drop`
    /// runs.
    pub(crate) _guard: Option<Arc<poot_runtime_common::AllocGuard>>,
}

impl WgpuBuffer {
    /// Whether this buffer is over another driver's allocation ([`crate::WgpuContext::import_dma_buf`]),
    /// whose bytes it reads and writes only between ownership transfers.
    pub fn is_imported(&self) -> bool {
        self.imported.is_some()
    }

    /// This buffer's identity tag (see the `id` field doc). Clones of one `WgpuBuffer` (sharing the
    /// `wgpu::Buffer`) compare equal; independently allocated buffers of identical size never do.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The number of native elements this buffer holds (card 608: private field, no setter, mirroring
    /// `poot-vulkan-runtime`'s `VulkanBuffer::elem_count`).
    pub fn elem_count(&self) -> usize {
        self.elem_count
    }

    /// The native device-word representation this buffer was allocated with (card 527).
    pub fn element(&self) -> ElementKind {
        self.storage.element()
    }

    /// The logical dtype this buffer represents (card 527): may differ from [`Self::element`] for a
    /// packed or widened value, or carry no tensor meaning ([`LogicalDType::RawBytes`]) for a
    /// generic word buffer (metadata, packed rows) whose logical dtype the caller tracks separately.
    pub fn dtype(&self) -> LogicalDType {
        self.storage.dtype()
    }

    /// How [`Self::element`] packs [`Self::dtype`] (card 527).
    pub fn layout(&self) -> StorageLayout {
        self.storage.layout()
    }

    /// The full storage contract (card 527, R471-009/R484-001): element kind, logical dtype and layout
    /// together, set at allocation, or a typed view's ([`Self::view`]).
    pub fn storage(&self) -> BufferStorage {
        self.storage
    }

    /// This buffer's bytes typed as `storage` (POOT-1450): a handle sharing the `wgpu::Buffer`, its id and
    /// its memory guard (nothing is allocated or charged) whose storage and element count are the view's,
    /// so every check that reads a handle's storage (a dispatch's element schema, a typed transfer)
    /// checks the view. A typed buffer admits only its own storage; an arena slot of bytes any encoded
    /// storage in whole elements.
    ///
    /// # Errors
    ///
    /// [`WgpuError::View`] when [`BufferStorage::view_elems`] refuses the view.
    pub fn view(&self, storage: BufferStorage) -> Result<Self, WgpuError> {
        Ok(Self {
            buf: self.buf.clone(),
            elem_count: self.storage.view_elems(self.elem_count, storage)?,
            id: self.id,
            storage,
            imported: self.imported.clone(),
            _guard: self._guard.clone(),
        })
    }
}

/// Check `ins` then `out` (inputs first, the single output last: the binding order every wgpu entry
/// point uses) against `kernel`'s argument schema (card 608, SC-002): a release check on argument count
/// and each buffer's native element kind, before any submission.
pub(crate) fn check_device_args(
    kernel: &CompiledKernel,
    ins: &[&WgpuBuffer],
    out: &WgpuBuffer,
) -> Result<(), WgpuError> {
    let elements: Vec<ElementKind> = ins
        .iter()
        .map(|b| b.element())
        .chain(std::iter::once(out.element()))
        .collect();
    poot_codegen::check_element_schema(kernel.args(), &elements)?;
    Ok(())
}

impl poot_runtime_common::CopyErrors for WgpuError {
    fn byte_size_overflow(op: &'static str, elements: usize, element_bytes: usize) -> Self {
        Self::ByteSizeOverflow {
            op,
            elements,
            element_bytes,
        }
    }

    fn representation_mismatch(
        op: &'static str,
        expected: BufferStorage,
        actual: BufferStorage,
    ) -> Self {
        Self::RepresentationMismatch {
            op,
            expected,
            actual,
        }
    }

    fn size_mismatch(op: &'static str, have: usize, got: usize) -> Self {
        Self::SizeMismatch { op, have, got }
    }

    fn range_overflow(op: &'static str, element_offset: usize, elements: usize) -> Self {
        Self::RangeOverflow {
            op,
            element_offset,
            elements,
        }
    }

    fn range_out_of_bounds(
        op: &'static str,
        byte_offset: usize,
        byte_end: usize,
        byte_capacity: usize,
    ) -> Self {
        Self::RangeOutOfBounds {
            op,
            byte_offset,
            byte_end,
            byte_capacity,
        }
    }
}

impl poot_runtime_common::CopyTarget for WgpuBuffer {
    type Error = WgpuError;

    fn storage(&self) -> BufferStorage {
        self.storage
    }

    fn elem_count(&self) -> usize {
        self.elem_count
    }

    fn byte_capacity(&self) -> usize {
        self.elem_count * self.storage.element().byte_width()
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    /// One source of `WgpuContext::download_segments_u32`: the first `words` 4-byte lanes of `buffer`.
    /// `pub(crate)`/test-only: no production caller survives Card 546b's `GpuExecutor` deletion; kept
    /// for the runtime-level memory-accounting test (`src/tests.rs`).
    #[derive(Clone, Copy)]
    pub(crate) struct BufferSegment<'a> {
        pub buffer: &'a WgpuBuffer,
        pub words: usize,
    }

    /// Destination byte offset of each segment in one concatenated staging buffer, plus the total byte
    /// length. Each segment copies from offset 0 of its source and may not request more words than the
    /// source holds. `pub(crate)`/test-only alongside [`BufferSegment`]/`download_segments_u32`.
    pub(crate) fn segment_byte_layout(
        segments: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<(Vec<u64>, u64), WgpuError> {
        let mut offsets = Vec::new();
        let mut total = 0u64;
        for (segment, (requested, available)) in segments.into_iter().enumerate() {
            if requested > available {
                return Err(WgpuError::SegmentLength {
                    segment,
                    requested,
                    available,
                });
            }
            let bytes = u64::try_from(requested)
                .ok()
                .and_then(|words| words.checked_mul(4))
                .ok_or(WgpuError::SegmentOverflow { segment })?;
            offsets.push(total);
            total = total
                .checked_add(bytes)
                .ok_or(WgpuError::SegmentOverflow { segment })?;
        }
        Ok((offsets, total))
    }

    impl WgpuBuffer {
        /// Replace this buffer's recorded storage with `storage` (card 527). The low-level
        /// `WgpuContext::upload_*`/`alloc_*` methods tag a buffer by which method was called, which is right for
        /// the common case but wrong when one generic method (e.g. `upload_u32`) serves several distinct
        /// logical payloads (a packed-BF16 const, an E4M3FN packed row, plain dims metadata): the caller,
        /// which knows the plan's real decision for this value, retags the freshly uploaded buffer before
        /// binding it so the handle records what the plan actually decided, not the upload method's generic
        /// default.
        /// `pub(crate)`/test-only: no production caller survives Card 546b's `GpuExecutor` deletion;
        /// kept for the runtime-level storage-check tests (`src/tests.rs`).
        pub(crate) fn with_storage(mut self, storage: BufferStorage) -> Self {
            self.storage = storage;
            self
        }
    }
}
