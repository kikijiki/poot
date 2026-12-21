use crate::aql::DispatchGeometryViolation;
use crate::bindings::hsa_status_t;
use poot_target::BufferStorage;

/// Typed HSA error. `Driver(HsaStatus)` carries the raw status; its `Display` maps common ones to
/// their names and falls back to "status N". [`RocmError::LibraryNotFound`] and
/// [`RocmError::NoGpuAgent`] are the typed skip-dispatch signals (spec 063 FR-004, FR-005).
#[derive(Debug, thiserror::Error)]
pub enum RocmError {
    /// `libhsa-runtime64.so.1` (or one of its direct dependencies) is not on the loader path; the cause
    /// carries the OS loader's message. Reported at runtime, not build time (FR-004).
    #[error("libhsa-runtime64.so.1 not found")]
    LibraryNotFound(#[source] poot_runtime_common::DlError),
    /// A required HSA symbol was missing from the loaded library.
    #[error("hsa symbol missing: {symbol}")]
    MissingSymbol {
        /// The HSA entry point the library does not export.
        symbol: &'static str,
    },
    /// Enumerating the agent's pools or regions did not find a resource the runtime needs.
    #[error("hsa agent enumeration: {0}")]
    AgentEnum(MissingAgentResource),
    /// No GPU agent was visible to HSA (only CPU agents, or none). Dispatch tests treat this as a clean
    /// skip (FR-005).
    #[error("no GPU agent found (only CPU agents visible)")]
    NoGpuAgent,
    /// Generic driver / HSA failure.
    #[error("HSA driver error: {0}")]
    Driver(HsaStatus),
    /// A loaded code object's executable holds no symbol of the kernel kind, so it holds no kernel.
    #[error("no KERNEL symbol found in HSACO executable")]
    NoKernelSymbol,
    /// A kernel was looked up in a module that holds another one.
    #[error("HSACO contains kernel symbol {loaded:?}, not requested symbol {requested:?}")]
    KernelSymbolMismatch {
        /// The kernel symbol the module holds.
        loaded: String,
        /// The symbol the lookup asked for.
        requested: String,
    },
    /// [`RocmContext::load_hsaco`] was given a [`poot_codegen::CompiledKernel`] compiled for a
    /// different backend (card 608): this runtime only ever loads an `AmdGcn`-compiled kernel.
    #[error("ROCm load_hsaco requires an AmdGcn-compiled kernel, got one compiled for {actual:?}")]
    WrongKernelTarget {
        /// The target the kernel was actually compiled for.
        actual: poot_target::TargetId,
    },
    /// The buffers a ROCm dispatch packed into its kernarg segment did not meet the compiled kernel's
    /// argument schema (card 608, SC-002): a typed release-build error before
    /// any submission, checked against the schema `load_hsaco`/`lookup_kernel` carried from the
    /// `CompiledKernel`.
    #[error("kernel argument schema violation")]
    KernelArgs(#[from] poot_codegen::KernelArgError),
    /// A GPU queue wait (`synchronize` / upload back-pressure) spun past the wall-clock guard without
    /// the dispatch completing. Fails with a clean error instead of an infinite 99%-CPU busy-spin. The
    /// bound is generous (see [`crate::RocmContextOptions::wait_timeout`]). The context is poisoned
    /// by this error.
    #[error("GPU queue wait timed out after {0}s ({1}) - dispatch hung or stalled")]
    QueueWaitTimeout(u64, &'static str),
    /// An asynchronous HSA operation (such as `hsa_amd_memory_async_copy`) set its completion signal
    /// to a negative value, reporting an asynchronous error (`hsa_ext_amd.h`). Whether hardware
    /// writes are still pending is uncertain, so the signal, staging memory and allocations are
    /// quarantined and the context is poisoned.
    #[error("{op} failed asynchronously: completion signal turned negative ({signal_value})")]
    AsyncSignalError {
        /// The runtime entry point that observed the negative signal.
        op: &'static str,
        /// The negative `hsa_signal_value_t` read from the completion signal.
        signal_value: i64,
    },
    /// An earlier bounded wait timed out or an asynchronous transfer failed with uncertain
    /// completion, so its work may still be in flight and its resources were leaked instead of freed.
    /// The context refuses every later submission before touching the queue or DMA engine. A context
    /// whose device reported a fault refuses with [`RocmError::DeviceLost`] instead.
    #[error(
        "{op} refused: an earlier GPU wait timed out or async transfer failed, so this ROCm context is poisoned"
    )]
    ContextPoisoned {
        /// The runtime entry point that refused.
        op: &'static str,
    },
    /// The device reported a fault and is gone: a queue error, a GPU memory fault or a reset. The
    /// context is poisoned. The call that finds the loss, and every later call the context refuses,
    /// returns this error with a report built at that call.
    #[error("the GPU device was lost: {fault}; {in_flight}")]
    DeviceLost {
        /// What the device reported first.
        fault: DeviceFault,
        /// The dispatches not proven complete.
        in_flight: Box<crate::InFlightReport>,
    },
    /// A dispatch whose grid or workgroup size no well-formed AQL packet can carry, refused while it was
    /// prepared, before any packet was encoded.
    #[error(
        "{op} refused a dispatch of `{kernel}` (grid {grid:?}, workgroup {block:?}): {violation}"
    )]
    InvalidDispatchGeometry {
        /// The runtime entry point that refused.
        op: &'static str,
        /// The kernel of the offending dispatch.
        kernel: String,
        /// Requested grid size in work-items per dimension.
        grid: (u32, u32, u32),
        /// Requested workgroup size per dimension.
        block: (u32, u32, u32),
        /// Which packet-format rule the geometry broke.
        violation: DispatchGeometryViolation,
    },
    /// The queue returned by HSA does not satisfy the requested type/features/size contract.
    #[error("HSA queue contract violation")]
    QueueContract(#[source] QueueViolation),
    /// The process was launched with `HSA_ALLOCATE_QUEUE_DEV_MEM` set, which may put the packet ring in
    /// device memory; the runtime publishes into a system-memory ring only.
    #[error("HSA_ALLOCATE_QUEUE_DEV_MEM is set; the ROCm queue needs a system-memory packet ring")]
    DeviceMemoryRing,
    /// Element-to-byte conversion overflowed before allocation or transfer.
    #[error("{op} byte size overflow: {elements} elements * {element_bytes} bytes")]
    ByteSizeOverflow {
        /// The runtime entry point that refused.
        op: &'static str,
        /// Element count of the request.
        elements: usize,
        /// Bytes per element.
        element_bytes: usize,
    },
    /// A buffer refused a typed view (POOT-1450, [`poot_target::BufferStorage::view_elems`]).
    #[error("view refused")]
    View(#[from] poot_target::ViewError),
    /// A typed transfer was requested against a differently represented allocation (card 527: checked
    /// against the buffer's full storage contract - element kind, logical dtype and layout - not just
    /// element kind).
    #[error("{op} requires {expected} storage, but the buffer stores {actual}")]
    RepresentationMismatch {
        /// The runtime entry point that refused.
        op: &'static str,
        /// The storage the operation requires.
        expected: BufferStorage,
        /// The storage the buffer holds.
        actual: BufferStorage,
    },
    /// A whole-buffer transfer had the wrong logical element count.
    #[error("{op} size mismatch: buffer has {have} elements, got {got}")]
    SizeMismatch {
        /// The runtime entry point that refused.
        op: &'static str,
        /// Elements the buffer holds.
        have: usize,
        /// Elements the caller supplied.
        got: usize,
    },
    /// A checked byte range exceeded the immutable allocation capacity.
    #[error(
        "{op} range [{byte_offset}, {byte_end}) exceeds the buffer's {byte_capacity}-byte capacity"
    )]
    RangeOutOfBounds {
        /// The runtime entry point that refused.
        op: &'static str,
        /// Inclusive start of the requested range, in bytes.
        byte_offset: usize,
        /// Exclusive end of the requested range, in bytes.
        byte_end: usize,
        /// The allocation's capacity, in bytes.
        byte_capacity: usize,
    },
    /// Offset or length arithmetic overflowed before pointer arithmetic.
    #[error("{op} byte range overflow at element offset {element_offset} with {elements} elements")]
    RangeOverflow {
        /// The runtime entry point that refused.
        op: &'static str,
        /// Requested start, in elements.
        element_offset: usize,
        /// Requested length, in elements.
        elements: usize,
    },
    /// A kernel parameter's bound address (its buffer's plus the binding offset) is not a multiple of the
    /// device's binding alignment, which the kernel bodies' aligned group reads assume (POOT-1572).
    #[error("{op} binds slot {slot} at device address {address:#x}, not {alignment}-byte aligned")]
    MisalignedBinding {
        /// The runtime entry point that refused.
        op: &'static str,
        /// The kernarg slot (inputs in order, the output last).
        slot: usize,
        /// The bound device address.
        address: u64,
        /// The device's binding alignment, bytes.
        alignment: u64,
    },
    /// More buffers were bound than the kernel's kernarg segment has room for (16 bytes each).
    #[error(
        "{op}: {slots} pointer/length pairs do not fit the kernel's {segment}-byte kernarg segment"
    )]
    KernargSlotsExceedSegment {
        /// The runtime entry point that refused.
        op: &'static str,
        /// How many buffers the caller tried to bind.
        slots: usize,
        /// The kernel's kernarg segment size, in bytes.
        segment: usize,
    },
    /// A host-mapped write closure re-entered a transfer or submission on an allocation that is
    /// already exclusively borrowed as `&mut [u8]`.
    #[error("{op} refused: allocation is already exclusively borrowed by an active host write")]
    ReentrantBufferAccess {
        /// The runtime entry point that refused.
        op: &'static str,
    },
    /// Cooperative dispatch was requested on a GPU agent whose HSA driver does not report
    /// cooperative-queue support (`HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES` false or zero
    /// cooperative compute units).
    #[error("ROCm agent does not support cooperative queues")]
    CooperativeUnsupported,
    /// A cooperative dispatch asked for more workgroups than the agent's witnessed co-residency
    /// capacity for this kernel and workgroup shape (POOT-1070, spec POOT-1069).
    #[error(
        "cooperative grid of {requested_blocks} workgroups exceeds witnessed co-residency of \
         {max_blocks} ({compute_units} CUs * {blocks_per_cu} blocks/CU)"
    )]
    CooperativeExceedsCoResidency {
        /// Total workgroups requested.
        requested_blocks: u64,
        /// Maximum co-resident workgroups witnessed by the runtime.
        max_blocks: u32,
        /// Cooperative compute units reported by HSA.
        compute_units: u32,
        /// Co-resident workgroups per CU for this kernel and workgroup shape.
        blocks_per_cu: u32,
    },
    /// A cooperative grid dimension in workgroups multiplied by its workgroup dimension overflowed
    /// the 32-bit AQL work-item grid field, or had a zero axis.
    #[error(
        "cooperative launch geometry invalid: grid {grid:?} workgroups, workgroup {workgroup:?} threads"
    )]
    CooperativeInvalidGeometry {
        /// Requested grid in workgroups.
        grid: [u32; 3],
        /// Requested workgroup in threads.
        workgroup: [u32; 3],
    },
}

/// A pool or region the runtime needs from an agent and did not find.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingAgentResource {
    /// The coarse-grained device pool, where device buffers live.
    CoarseDevicePool,
    /// The fine-grained system pool, where host-visible buffers live.
    FineSystemPool,
    /// The group-segment (LDS) region, whose size bounds a workgroup's local memory.
    GroupSegmentRegion,
}

impl std::fmt::Display for MissingAgentResource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CoarseDevicePool => "no COARSE_GRAINED GPU device pool (broken ROCm install?)",
            Self::FineSystemPool => "no FINE_GRAINED system pool (broken ROCm install?)",
            Self::GroupSegmentRegion => "the GPU agent reports no group-segment (LDS) region",
        })
    }
}

/// How the queue HSA returned breaks the request it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum QueueViolation {
    /// `hsa_queue_create` reported success and returned no queue.
    #[error("HSA returned success with a null queue")]
    Null,
    /// The queue has another type than requested.
    #[error("requested type {requested}, HSA returned type {returned}")]
    Type {
        /// The requested `hsa_queue_type_t`.
        requested: u32,
        /// The type the queue reports.
        returned: u32,
    },
    /// The queue does not take kernel dispatch packets.
    #[error("returned features {features:#x} omit kernel dispatch")]
    NoKernelDispatch {
        /// The feature bits the queue reports.
        features: u32,
    },
    /// The queue's size is not one a packet ring can have.
    #[error("returned queue size {size} is not a nonzero power of two")]
    Size {
        /// The size the queue reports, in packets.
        size: u32,
    },
}

/// What the device reported when it was lost, as ROCr delivered it to the queue error callback or the
/// system event handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DeviceFault {
    /// The HSA queue was inactivated by an asynchronous error (for example an invalid packet).
    #[error("queue error {0}")]
    QueueError(HsaStatus),
    /// A kernel accessed memory the GPU cannot reach.
    #[error("memory fault at {address:#x} (reason mask {reason_mask:#x})")]
    MemoryFault {
        /// The virtual address accessed.
        address: u64,
        /// `hsa_amd_memory_fault_reason_t` bits.
        reason_mask: u32,
    },
    /// The GPU hit a hardware exception and was reset.
    #[error("hardware exception (reset cause {reset_cause:#x})")]
    HardwareException {
        /// `hsa_amd_hw_exception_reset_cause_t` bits.
        reset_cause: u32,
    },
    /// The GPU reported a memory error.
    #[error("memory error at {address:#x} (reason mask {reason_mask:#x})")]
    MemoryError {
        /// The virtual address involved.
        address: u64,
        /// `hsa_amd_memory_error_reason_t` bits.
        reason_mask: u32,
    },
}

/// Human-readable HSA status. `Display` prints the textual name (static table) and the raw hex code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HsaStatus {
    /// The raw `hsa_status_t` returned by the failing HSA call.
    pub code: hsa_status_t,
}

impl std::fmt::Display for HsaStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (status 0x{:x})", describe(self.code), self.code)
    }
}

pub(crate) fn describe(code: hsa_status_t) -> &'static str {
    match code {
        0x0 => "HSA_STATUS_SUCCESS",
        0x1000 => "HSA_STATUS_ERROR",
        0x1001 => "HSA_STATUS_ERROR_INVALID_ARGUMENT",
        0x1002 => "HSA_STATUS_ERROR_INVALID_QUEUE_CREATION",
        0x1003 => "HSA_STATUS_ERROR_INVALID_ALLOCATION",
        0x1004 => "HSA_STATUS_ERROR_INVALID_AGENT",
        0x1005 => "HSA_STATUS_ERROR_INVALID_REGION",
        0x1006 => "HSA_STATUS_ERROR_INVALID_SIGNAL",
        0x1007 => "HSA_STATUS_ERROR_INVALID_QUEUE",
        0x1008 => "HSA_STATUS_ERROR_OUT_OF_RESOURCES",
        0x1009 => "HSA_STATUS_ERROR_INVALID_PACKET_FORMAT",
        0x100A => "HSA_STATUS_ERROR_RESOURCE_FREE",
        0x100B => "HSA_STATUS_ERROR_NOT_INITIALIZED",
        0x100C => "HSA_STATUS_ERROR_REFCOUNT_OVERFLOW",
        0x100D => "HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS",
        0x100E => "HSA_STATUS_ERROR_INVALID_INDEX",
        0x100F => "HSA_STATUS_ERROR_INVALID_ISA",
        0x1010 => "HSA_STATUS_ERROR_INVALID_CODE_OBJECT",
        0x1011 => "HSA_STATUS_ERROR_OUT_REGISTRATIONS",
        0x1017 => "HSA_STATUS_ERROR_INVALID_ISA_NAME",
        _ => "HSA_STATUS_ERROR_OTHER",
    }
}

pub(crate) fn check(code: hsa_status_t) -> Result<(), RocmError> {
    if code == 0 {
        Ok(())
    } else {
        Err(RocmError::Driver(HsaStatus { code }))
    }
}
