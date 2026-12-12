use poot_target::BufferStorage;
/// What wgpu's device-lost callback delivered.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{kind:?}: {driver_message}")]
pub struct DeviceLoss {
    /// Why wgpu says the device is gone.
    pub kind: wgpu::DeviceLostReason,
    /// The driver's own words about it, empty when it gave none.
    pub driver_message: String,
}

/// Every failure the wgpu runtime reports: adapter and device setup, dispatch argument validation, and
/// host transfers. Typed so a caller matches on the variant, never on message text.
#[derive(Debug, thiserror::Error)]
pub enum WgpuError {
    /// A dispatch was given a [`poot_codegen::CompiledKernel`] compiled for a different backend
    /// (card 608): wgpu only ever dispatches a `SpirvVulkan` kernel.
    #[error(
        "wgpu dispatch requires a SpirvVulkan-compiled kernel, got one compiled for {actual:?}"
    )]
    WrongKernelTarget {
        /// The target the rejected kernel was compiled for.
        actual: poot_target::TargetId,
    },
    /// The bound buffers did not meet the compiled kernel's argument schema (card 608, SC-002): a typed
    /// release-build error before any submission.
    #[error("kernel argument schema violation")]
    KernelArgs(#[from] poot_codegen::KernelArgError),
    /// A buffer was bound to kernel parameter `param` at a byte offset that is not a multiple of the device's
    /// `min_storage_buffer_offset_alignment`, which wgpu would refuse in validation: a typed error before
    /// anything is recorded (POOT-1572).
    #[error(
        "parameter {param} is bound at byte offset {offset}, not a multiple of the device's storage binding alignment {alignment}"
    )]
    MisalignedBinding {
        /// The kernel parameter, inputs in order, then the output.
        param: usize,
        /// The offending byte offset.
        offset: u64,
        /// The device's binding alignment, bytes.
        alignment: u64,
    },
    /// wgpu found no adapter it can drive.
    #[error("no Vulkan adapter")]
    NoAdapter(#[source] wgpu::RequestAdapterError),
    /// The adapter was found but opening the device (or the queue) on it failed.
    #[error("device init failed")]
    DeviceInit(#[source] wgpu::RequestDeviceError),
    /// Mapping a staging buffer for readback failed; wgpu delivered the error to the map callback.
    #[error("readback map failed")]
    MapFailed(#[source] wgpu::BufferAsyncError),
    /// A readback's wait returned but a staging map had not completed.
    #[error("a readback map had not completed when the wait returned")]
    MapNotCompleted,
    /// A waited staging range could not be viewed for reading, so the readback has no bytes: wgpu
    /// refused the mapped range (`MapRangeError`), usually because the buffer was never mapped after
    /// all. `reason` is wgpu's own wording, never matched on.
    #[error("{op} could not view its mapped staging range: {reason}")]
    MapRange {
        /// The entry point that read the staging range, for the message.
        op: &'static str,
        /// What wgpu said, from `MapRangeError`'s `Display`.
        reason: String,
    },
    /// `queue.submit` returned no submission index, so the work never reached the driver: wgpu 31
    /// invalidated the queue (a lost device, or a queue wgpu no longer drives).
    #[error("{op} submission never reached the driver: the wgpu queue was invalidated")]
    QueueInvalidated {
        /// The operation that submitted, for the message.
        op: &'static str,
    },
    /// The device was asked for features the adapter does not offer.
    #[error("the adapter does not offer {0:?}")]
    MissingFeatures(wgpu::Features),
    /// The device was asked for experimental features without their opt-in token.
    #[error("experimental features {0:?} are not enabled")]
    ExperimentalFeaturesNotEnabled(wgpu::Features),
    /// The device was asked for a limit past the adapter's.
    #[error("limit {name} of {requested} exceeds the adapter's {allowed}")]
    LimitExceeded {
        /// The limit's name.
        name: &'static str,
        /// What was asked for.
        requested: u64,
        /// What the adapter allows.
        allowed: u64,
    },
    /// The adapter's wgpu-hal device could not be opened with the extension shared memory takes.
    #[error("cannot open the Vulkan device")]
    HalDeviceInit(#[source] wgpu_hal::DeviceError),
    /// A raw Vulkan call over shared memory failed.
    #[error("{call} failed: {result}")]
    Vulkan {
        /// The Vulkan command.
        call: &'static str,
        /// Its result.
        result: ash::vk::Result,
    },
    /// The device cannot import a dma-buf: it is not a Vulkan one with the external-memory and foreign queue
    /// family extensions.
    #[error("the device cannot import a dma-buf")]
    NoDmaBufImport,
    /// A dma-buf's descriptor could not be duplicated or sized.
    #[error("cannot use the dma-buf descriptor")]
    DmaBufDescriptor(#[source] std::io::Error),
    /// The dma-buf holds fewer bytes than the buffer imported over it needs.
    #[error("the dma-buf holds {held} bytes and the buffer over it needs {need}")]
    DmaBufTooSmall {
        /// The bytes the buffer needs.
        need: u64,
        /// The bytes the dma-buf holds.
        held: u64,
    },
    /// The byte offset into the dma-buf does not satisfy the Vulkan buffer's memory alignment requirement.
    #[error("dma-buf offset {offset} is not a multiple of the required alignment {alignment}")]
    DmaBufAlignment {
        /// Byte offset inside the dma-buf.
        offset: u64,
        /// Required alignment from `vkGetBufferMemoryRequirements`.
        alignment: u64,
    },
    /// No memory type of the device takes the buffer and the dma-buf alike.
    #[error(
        "no memory type takes the buffer (types {buffer:#x}) and the dma-buf (types {dma_buf:#x})"
    )]
    DmaBufMemory {
        /// The memory types the buffer takes.
        buffer: u32,
        /// The memory types the dma-buf can be imported as.
        dma_buf: u32,
    },
    /// An imported buffer would be larger than the device's largest buffer.
    #[error("an imported buffer of {bytes} bytes exceeds the device's limit of {limit}")]
    ImportTooLarge {
        /// The buffer's bytes.
        bytes: usize,
        /// The device's largest buffer.
        limit: u64,
    },
    /// No memory type of the device takes a buffer.
    #[error("no memory type of the device is among {0:#x}")]
    NoMemoryType(u32),
    /// Timing the device's links at its open found a wait that did not finish.
    #[error("the wait while timing the device's links failed")]
    Calibration(#[source] wgpu::PollError),
    /// A bounded wait for the device found work still unfinished when the configured bound passed, so
    /// the device may be hung. The context is poisoned by this error.
    #[error("a device wait timed out after {secs}s; the wgpu context is poisoned")]
    WaitTimeout {
        /// The configured bound, in whole seconds.
        secs: u64,
    },
    /// wgpu's poll refused to wait at all (`PollError::CantWait`): the backend cannot block on the
    /// device. No Vulkan device reports it, so it is unreachable in production. The context is poisoned
    /// by this error, like a timed-out wait: nothing can be waited for on it.
    #[error("the wgpu backend cannot wait for the device; the wgpu context is poisoned")]
    CannotWait,
    /// A wait named a submission wgpu never returned; unreachable while a [`crate::QueuedWork`] can only
    /// come from this context's own queue.
    #[error("waited on submission {requested}, but the last successful one is {successful}")]
    WrongSubmissionIndex {
        /// The submission index waited on.
        requested: u64,
        /// The last submission wgpu accepted.
        successful: u64,
    },
    /// wgpu reported the device lost (a driver error, a reset, or `destroy`). The context is poisoned
    /// by this error; every later call is [`WgpuError::Poisoned`].
    #[error("the wgpu device was lost")]
    DeviceLost(#[source] DeviceLoss),
    /// A call was refused because an earlier wait timed out or the device was lost.
    #[error("{op} refused: the wgpu context is poisoned by an earlier device loss or timeout")]
    Poisoned {
        /// The refused operation, for the message.
        op: &'static str,
    },
    /// A dispatch argument's element count does not fit the `u32` length the WGSL kernel ABI passes.
    #[error("dispatch argument asserts {elems} elements, past the 32-bit wgpu kernel-length ABI")]
    KernelLengthTooLarge {
        /// The element count that does not fit in `u32`.
        elems: usize,
    },
    /// An allocation larger than the device's `max_buffer_size`, refused before wgpu sees it.
    #[error("a {bytes}-byte {role:?} allocation exceeds the device's {limit}-byte buffer limit")]
    AllocationTooLarge {
        /// What the buffer is for.
        role: poot_runtime_common::BufferRole,
        /// The padded byte size requested.
        bytes: usize,
        /// The device's `max_buffer_size`.
        limit: u64,
    },
    /// The device had no memory for an allocation.
    #[error("the device is out of memory for a {bytes}-byte {role:?} allocation")]
    OutOfMemory {
        /// What the buffer is for.
        role: poot_runtime_common::BufferRole,
        /// The padded byte size requested.
        bytes: usize,
    },
    /// A dispatch grid exceeds the device's `max_compute_workgroups_per_dimension`: `.0` is the requested
    /// grid, `.1` the per-dimension limit it was checked against.
    #[error(
        "dispatch grid {0:?} exceeds the device max workgroups per dimension ({1}); put the unbounded dim on x"
    )]
    GridCap([u32; 3], u32),
    #[cfg(any(test, feature = "test-support"))]
    /// A readback segment asked for more words than the buffer it reads from holds.
    #[error("readback segment {segment} requests {requested} words from a {available}-word buffer")]
    SegmentLength {
        /// Index of the offending segment in the readback request.
        segment: usize,
        /// Words the segment asked for.
        requested: usize,
        /// Words the source buffer holds.
        available: usize,
    },
    #[cfg(any(test, feature = "test-support"))]
    /// The running byte offset of the packed readback layout overflowed `usize` at this segment.
    #[error("readback segment byte layout overflowed at segment {segment}")]
    SegmentOverflow {
        /// Index of the segment whose offset arithmetic overflowed.
        segment: usize,
    },
    /// A device-side copy whose source window does not fit: it starts off a word, or ends past the source.
    #[error("cannot copy {dst} bytes from byte {src_offset} of a {src}-byte buffer")]
    CopyWindow {
        /// Allocated bytes of the destination buffer, which the copy fills.
        dst: u64,
        /// Allocated bytes of the source buffer.
        src: u64,
        /// The byte offset in the source the copy starts at.
        src_offset: u64,
    },
    /// A kernel's `Assert` failed or it reached `Unreachable` on the device (card 531c, R468-007): the
    /// SpirvVulkan error word the kernel atomically wrote was nonzero. `code` is the body-local trap id
    /// (`poot_kernel_ir::Terminator::Trap`'s field); it is not a message so callers never match on text.
    #[error("kernel `{kernel}` trapped (assert/unreachable code {code})")]
    KernelAssertFailed {
        /// Name of the kernel that trapped.
        kernel: String,
        /// Body-local trap id the kernel wrote.
        code: u32,
    },
    /// A buffer refused a typed view (POOT-1450, [`poot_target::BufferStorage::view_elems`]).
    #[error("view refused")]
    View(#[from] poot_target::ViewError),
    /// A typed transfer was requested against a differently represented allocation (card 527:
    /// R471-009/R484-001 - checked against the buffer's full storage contract, element kind, logical
    /// dtype and layout together, not element kind alone).
    #[error("{op} requires {expected} storage, but the buffer stores {actual}")]
    RepresentationMismatch {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// The storage contract the transfer needs.
        expected: BufferStorage,
        /// The storage contract the buffer actually carries.
        actual: BufferStorage,
    },
    /// An element count times its element width overflowed `usize` before an allocation
    /// ([`poot_runtime_common::CopyErrors::byte_size_overflow`]).
    #[error("{op} byte size overflow: {elements} elements of {element_bytes} bytes")]
    ByteSizeOverflow {
        /// The entry point that refused, for the message.
        op: &'static str,
        /// The element count asked for.
        elements: usize,
        /// The element width in bytes.
        element_bytes: usize,
    },
    /// A whole-buffer transfer had the wrong logical element count
    /// ([`poot_runtime_common::CopyErrors::size_mismatch`]).
    #[error("{op} expected {have} elements, got {got}")]
    SizeMismatch {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// The buffer's logical element count.
        have: usize,
        /// The element count the caller asked to copy.
        got: usize,
    },
    /// A checked byte range exceeded the buffer's byte capacity (card 527 review G2: a release check on
    /// every partial write, mirroring ROCm/PTX's `RangeOutOfBounds`).
    #[error(
        "{op} range [{byte_offset}, {byte_end}) exceeds the buffer's {byte_capacity}-byte capacity"
    )]
    RangeOutOfBounds {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// First byte of the requested range.
        byte_offset: usize,
        /// One past the last byte of the requested range.
        byte_end: usize,
        /// The buffer's capacity in bytes.
        byte_capacity: usize,
    },
    /// A write the device cannot take: it moves whole 32-bit words, so `offset` and `len` must be
    /// multiples of four, except that a write reaching the end of the buffer may end mid-word.
    #[error("{op} at byte offset {offset} of {len} bytes is not word aligned")]
    Misaligned {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// Byte offset of the write.
        offset: usize,
        /// Byte length of the write.
        len: usize,
    },
    /// wgpu returned no staging view for a range that was in bounds and word aligned: the device refused the
    /// staging allocation, typically because it is already gone (POOT-1313: a dispatch past the display
    /// watchdog reset the context, and the next upload surfaced as a misalignment).
    #[error(
        "{op} could not stage {len} bytes at byte offset {offset}: the device refused the allocation"
    )]
    StagingRefused {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// Byte offset of the write.
        offset: usize,
        /// Byte length of the staging allocation.
        len: usize,
    },
    /// Offset or length arithmetic overflowed before the write (card 527 review G2).
    #[error("{op} byte range overflow at element offset {element_offset} with {elements} elements")]
    RangeOverflow {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// Element offset the write started at.
        element_offset: usize,
        /// Element count of the write.
        elements: usize,
    },
}

impl WgpuError {
    /// The typed error for a staging range wgpu refused to view after its wait: the buffer was not
    /// mapped, so the readback has no bytes. A caller matches the variant; wgpu's own wording is kept
    /// in the reason for the message.
    pub(crate) fn map_range(op: &'static str, error: wgpu::MapRangeError) -> Self {
        Self::MapRange {
            op,
            reason: error.to_string(),
        }
    }
}
