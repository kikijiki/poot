use ash::vk;

/// Every failure the raw-Vulkan runtime reports: loader and device setup, dispatch argument validation,
/// pipeline caching, submission loss and host transfers. Typed so a caller matches on the variant, never on
/// message text.
#[derive(Debug, thiserror::Error)]
pub enum VulkanError {
    /// The Vulkan loader library could not be dlopened; the Vulkan SDK is not needed to build, but a
    /// loader must exist at run time.
    #[error("failed to load the Vulkan loader (libvulkan.so.1 or equivalent)")]
    Loader(#[from] ash::LoadingError),
    /// A Vulkan entry point returned a failure code that has no more specific variant.
    #[error("vulkan call failed")]
    Vk(#[from] vk::Result),
    /// No physical device exposes a queue family with compute support.
    #[error("no Vulkan physical device with a compute queue family was found")]
    NoComputeDevice,
    /// The chosen device does not advertise `robustBufferAccess`. Debranched SPIR-V keeps executing past a
    /// failed bounds assert and relies on robust buffer access to make the skipped access harmless, so a
    /// device without it is never opened.
    #[error(
        "the Vulkan device does not support the robustBufferAccess feature, which debranched SPIR-V requires"
    )]
    RobustBufferAccessUnsupported,
    /// No compute-capable device has a memory type that is device-local, host-visible and host-coherent.
    /// Every buffer is allocated from that type and read and written through its mapping, with no staging
    /// copy, so a device without it cannot run this runtime.
    #[error("no Vulkan device has a DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type")]
    NoMappableDeviceLocalMemory,
    /// A dispatch grid is empty or exceeds `maxComputeWorkGroupCount`: `.0` is the requested grid, `.1`
    /// the x-dimension limit it was checked against.
    #[error("dispatch grid {0:?} is empty or exceeds maxComputeWorkGroupCount (x limit {1})")]
    GridCap([u32; 3], u32),
    /// `vkCreateBuffer` requires a non-zero size (VUID-VkBufferCreateInfo-size-00912).
    #[error("a Vulkan buffer must hold at least one byte")]
    ZeroSizeBuffer,
    /// The length buffer carries each element count as a `u32`, so a larger buffer has no exact bound.
    #[error("a {bytes}-byte buffer has more elements than a u32 element count can bound")]
    BufferTooLarge {
        /// Requested buffer size in bytes.
        bytes: usize,
    },
    /// A dispatch was given a [`poot_codegen::CompiledKernel`] compiled for a different backend
    /// (card 608): this runtime only ever dispatches a `SpirvVulkan` kernel.
    #[error(
        "Vulkan dispatch requires a SpirvVulkan-compiled kernel, got one compiled for {actual:?}"
    )]
    WrongKernelTarget {
        /// The target the rejected kernel was compiled for.
        actual: poot_target::TargetId,
    },
    /// The bound buffers did not meet the compiled kernel's argument schema (card 608, SC-002): a typed
    /// release-build error before any submission.
    #[error("kernel argument schema violation")]
    KernelArgs(#[from] poot_codegen::KernelArgError),
    /// A dispatch argument told the kernel it holds more elements than its buffer does. The kernel trusts
    /// the length it is published, so the dispatch is refused before anything is recorded.
    #[error("dispatch argument {arg} asserts {elems} elements, its buffer holds {capacity}")]
    ArgExceedsBuffer {
        /// Position of the argument in the dispatch.
        arg: usize,
        /// The element count the dispatch asserted.
        elems: usize,
        /// The element count the buffer holds.
        capacity: usize,
    },
    /// A dispatch argument was bound at a byte offset that is not a multiple of the device's
    /// `minStorageBufferOffsetAlignment` (VUID-VkWriteDescriptorSet-descriptorType-00328): refused before anything
    /// is recorded (POOT-1572).
    #[error(
        "dispatch argument {arg} is bound at byte offset {offset}, not a multiple of the storage binding alignment {alignment}"
    )]
    MisalignedBinding {
        /// Position of the argument in the dispatch.
        arg: usize,
        /// The offending byte offset.
        offset: u64,
        /// The device's binding alignment, bytes.
        alignment: u64,
    },
    /// A dispatch argument was bound at a byte offset at or past the end of its buffer
    /// (VUID-VkDescriptorBufferInfo-offset-00340 requires `offset < buffer.size`, even for
    /// zero-element `WHOLE_SIZE` bindings).
    #[error(
        "dispatch argument {arg} is bound at byte offset {offset}, at or past the buffer's {byte_len}-byte size"
    )]
    BindingOffsetOutOfBounds {
        /// Position of the argument in the dispatch.
        arg: usize,
        /// The offending byte offset.
        offset: u64,
        /// The buffer's total size, bytes.
        byte_len: usize,
    },
    /// A pipeline key was reused for a different kernel: other SPIR-V, argument schema or trap shape.
    #[error("pipeline key {key:?} is cached for a different kernel")]
    PipelineKeyConflict {
        /// The pipeline cache key that was reused.
        key: String,
    },
    /// A device-side buffer copy whose source window ends past the source buffer.
    #[error("cannot copy {dst} bytes from byte {src_offset} of a {src}-byte buffer")]
    CopyWindow {
        /// Byte size of the source buffer.
        src: usize,
        /// The byte offset in the source the copy starts at.
        src_offset: u64,
        /// Byte size of the destination buffer, which the copy fills.
        dst: usize,
    },
    /// A buffer copy whose source and destination are the same buffer, which Vulkan forbids for
    /// overlapping regions.
    #[error("a buffer cannot be copied onto itself")]
    CopyOntoItself,
    /// A kernel's `Assert`/`Unreachable` fired during a one-shot [`VulkanContext::dispatch`].
    #[error("kernel {kernel:?} asserted (code {code})")]
    KernelAssertFailed {
        /// Name of the kernel that asserted.
        kernel: String,
        /// Body-local trap id the kernel wrote.
        code: u32,
    },
    /// A kernel declares cooperative matrices, which this device cannot create a pipeline for, or whose
    /// workgroup X is not a whole number of the fragment subgroups it supports.
    #[error(
        "a cooperative-matrix kernel with workgroup X {local_size_x:?} cannot run on this device (subgroup sizes {supported:?})"
    )]
    CooperativeMatrixUnsupported {
        /// The kernel's declared workgroup X size, if it declared one.
        local_size_x: Option<u32>,
        /// The device's supported subgroup size range as `(min, max)`, if it reports one.
        supported: Option<(u32, u32)>,
    },
    /// A kernel shuffles across its subgroup, which this device cannot run as full subgroups, or whose
    /// workgroup X is not a whole number of the device's largest subgroup.
    #[error(
        "a subgroup-shuffle kernel with workgroup X {local_size_x:?} cannot run on this device (full subgroups of {subgroup_size:?} lanes)"
    )]
    SubgroupShuffleUnsupported {
        /// The kernel's declared workgroup X size, if it declared one.
        local_size_x: Option<u32>,
        /// The largest subgroup the device runs shuffling pipelines as, if it can create them at all.
        subgroup_size: Option<u32>,
    },
    /// `POOT_VULKAN_VALIDATION` asked for the Khronos validation layer and it cannot be enabled.
    #[error(
        "POOT_VULKAN_VALIDATION is set but the validation layer or VK_EXT_debug_utils is not available"
    )]
    ValidationUnavailable,
    /// The queue family writes no device timestamps (`timestampValidBits` is 0, or the period is 0).
    #[error("this Vulkan queue family writes no device timestamps")]
    TimestampsUnavailable,
    /// Buffers, graphs and pipelines are children of one `VkDevice`; a handle from another
    /// [`VulkanContext`] cannot be bound or recorded here.
    #[error("a {object} belongs to a different Vulkan context")]
    ForeignObject {
        /// The kind of object that was foreign.
        object: &'static str,
    },
    /// A submission may still be running after this error: its fence wait failed, or its submit failed
    /// without the guarantee that nothing was queued. The device is poisoned (see
    /// [`VulkanError::Poisoned`]) and everything it could reference is leaked, not destroyed.
    #[error("a submitted command buffer was lost ({0}); the Vulkan device is poisoned")]
    SubmissionLost(vk::Result),
    /// A submission's fence was still unsignaled when the configured wait bound passed, so the device
    /// may be hung. The device is poisoned (see [`VulkanError::Poisoned`]) and everything it could
    /// reference is leaked, not destroyed.
    #[error("a submission's fence wait timed out after {secs}s; the Vulkan device is poisoned")]
    WaitTimeout {
        /// The configured bound, in whole seconds.
        secs: u64,
    },
    /// A call was refused because an earlier submission was lost (see [`VulkanError::SubmissionLost`]).
    #[error("{op} refused: an earlier submission was lost, so this Vulkan device is poisoned")]
    Poisoned {
        /// The refused operation, for the message.
        op: &'static str,
    },
    /// An f32 element count whose byte size does not fit `usize`.
    #[error("a {elems}-element f32 buffer overflows usize bytes")]
    ElementCountOverflow {
        /// The element count that overflowed.
        elems: usize,
    },
    /// A dispatch argument's element count does not fit the `u32` length the SPIR-V kernel ABI passes.
    #[error("dispatch argument asserts {elems} elements, past the 32-bit Vulkan kernel-length ABI")]
    KernelLengthTooLarge {
        /// The element count that does not fit in `u32`.
        elems: usize,
    },
    /// A host write larger than the destination buffer.
    #[error("a {requested}-byte write exceeds the buffer's {capacity}-byte capacity")]
    WriteCapacity {
        /// Bytes the write asked to store.
        requested: usize,
        /// The buffer's capacity in bytes.
        capacity: usize,
    },
    /// A buffer refused a typed view (POOT-1450, [`poot_target::BufferStorage::view_elems`]).
    #[error("view refused")]
    View(#[from] poot_target::ViewError),
    #[cfg(any(test, feature = "test-support"))]
    /// A typed transfer was requested against a differently represented allocation (card 527: checked
    /// against the buffer's full storage contract - element kind, logical dtype and layout - not just
    /// element kind).
    #[error("{op} requires {expected} storage, but the buffer stores {actual}")]
    RepresentationMismatch {
        /// The transfer entry point that refused, for the message.
        op: &'static str,
        /// The storage contract the transfer needs.
        expected: poot_target::BufferStorage,
        /// The storage contract the buffer actually carries.
        actual: poot_target::BufferStorage,
    },
}
