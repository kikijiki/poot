//! Hand-written HSA Foundation runtime and AMD-extension declarations: types, constants, and the C
//! declaration of every function the crate calls.
//!
//! Only what this crate uses is declared (function-pointer table in `src/ffi.rs`); bindgen over the
//! full HSA headers would emit ~250 KB of Rust and needs ~25 GB of RAM at peak. The HSA Foundation
//! ABI is a published spec, so these declarations and constants are stable across ROCm releases.
//!
//! References: ROCm 7.2.3 `include/hsa/hsa.h` and `include/hsa/hsa_ext_amd.h` (ROCR-Runtime
//! `runtime/hsa-runtime/inc/`).

#![allow(
    non_camel_case_types,
    reason = "these type aliases mirror the HSA C API's snake_case names 1:1 so the bindings stay diffable against the C headers"
)]

use std::ffi::{c_char, c_void};

// Status type

/// HSA status code (32-bit). Zero is success; nonzero is error class + specific error.
pub(crate) type hsa_status_t = u32;

/// `HSA_STATUS_SUCCESS = 0`, the only success code.
pub(crate) const HSA_STATUS_SUCCESS: hsa_status_t = 0;

// Opaque agent / queue / pool / signal handles (all 64-bit)

/// HSA agent handle. `handle == 0` means "no agent".
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct hsa_agent_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// HSA memory region handle (the core-API view of a segment: global, group, private).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct hsa_region_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// HSA ISA handle. Same layout as `hsa_agent_t` but a different object class: passing one where the
/// other is expected returns `HSA_STATUS_ERROR_INVALID_INDEX`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct hsa_isa_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// HSA signal handle. A signal is a 64-bit value visible to both CPU and GPU.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct hsa_signal_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// HSA queue handle. A queue is a ring of AQL packets; opaque to the host.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct hsa_queue_t {
    _private: [u8; 0],
}

/// AMD memory pool handle (AMD extension; distinct from the plain HSA region handle).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct hsa_amd_memory_pool_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// Signal value type. 64-bit signed in `HSA_LARGE_MODEL` (which is what amdgcn uses).
pub(crate) type hsa_signal_value_t = i64;

/// Queue type enum (32-bit).
pub(crate) type hsa_queue_type32_t = u32;

// hsa.h agent info attribute ids

/// `hsa_agent_get_info` attribute: the agent's name, a NUL-terminated string.
pub(crate) const HSA_AGENT_INFO_NAME: u32 = 0;
/// `hsa_agent_get_info` attribute: the agent's vendor name, a NUL-terminated string.
pub(crate) const HSA_AGENT_INFO_VENDOR_NAME: u32 = 1;
/// `hsa_agent_get_info` attribute: the largest queue the agent supports, in packets (`uint32_t`).
pub(crate) const HSA_AGENT_INFO_QUEUE_MAX_SIZE: u32 = 14;
/// `hsa_agent_get_info` attribute: the largest workgroup extent per dimension (`uint16_t[3]`).
pub(crate) const HSA_AGENT_INFO_WORKGROUP_MAX_DIM: u32 = 7;
/// `hsa_agent_get_info` attribute: the largest workgroup, in work-items (`uint32_t`).
pub(crate) const HSA_AGENT_INFO_WORKGROUP_MAX_SIZE: u32 = 8;
/// `hsa_agent_get_info` attribute: the largest grid extent per dimension, in work-items (`hsa_dim3_t`, three
/// `uint32_t`).
pub(crate) const HSA_AGENT_INFO_GRID_MAX_DIM: u32 = 9;
/// `hsa_agent_get_info` attribute: the agent's wavefront width in work-items (`uint32_t`).
pub(crate) const HSA_AGENT_INFO_WAVEFRONT_SIZE: u32 = 6;
/// Returns an `hsa_device_type_t` (CPU=0, GPU=1, DSP=2). Query this for device type, not
/// `HSA_AGENT_INFO_FEATURE` (a feature bitmask).
pub(crate) const HSA_AGENT_INFO_DEVICE: u32 = 17;
/// `hsa_agent_get_info` attribute: the agent's first ISA, an [`hsa_isa_t`].
pub(crate) const HSA_AGENT_INFO_ISA: u32 = 19;

// hsa.h region info attribute ids

/// `hsa_region_get_info` attribute: the region's segment, an `hsa_region_segment_t` (4-byte enum).
pub(crate) const HSA_REGION_INFO_SEGMENT: u32 = 0;
/// `hsa_region_get_info` attribute: the region's size in bytes (`size_t`).
pub(crate) const HSA_REGION_INFO_SIZE: u32 = 2;
/// `hsa_region_segment_t` value of the group (workgroup-local, LDS) segment.
pub(crate) const HSA_REGION_SEGMENT_GROUP: u32 = 3;

// hsa.h device types

/// `hsa_device_type_t` value of a GPU agent.
pub(crate) const HSA_DEVICE_TYPE_GPU: u32 = 1;

// hsa.h queue types
// Values match installed ROCm `hsa.h` (`HSA_QUEUE_TYPE_MULTI = 0`, `SINGLE = 1`). Do not swap
// MULTI/SINGLE: ROCr's device-memory ring path and ordinary publication go through MULTI (=0).

/// Queue type: several producers may enqueue (ROCr's ordinary queue).
pub(crate) const HSA_QUEUE_TYPE_MULTI: hsa_queue_type32_t = 0;
/// Queue type: multiple producers and cooperative dispatches (GWS / co-resident grid).
pub(crate) const HSA_QUEUE_TYPE_COOPERATIVE: hsa_queue_type32_t = 2;

// hsa.h queue feature bits

/// Queue feature bit: the queue accepts kernel-dispatch AQL packets.
pub(crate) const HSA_QUEUE_FEATURE_KERNEL_DISPATCH: u32 = 1;

// hsa.h ISA info attribute ids

/// `hsa_isa_get_info` attribute: the ISA name's length in bytes (`uint32_t`).
pub(crate) const HSA_ISA_INFO_NAME_LENGTH: u32 = 0;
/// `hsa_isa_get_info` attribute: the ISA name string (for example `amdgcn-amd-amdhsa--gfx1151`).
pub(crate) const HSA_ISA_INFO_NAME: u32 = 1;

// hsa_ext_amd.h agent info attribute ids (extension range)

/// The agent's compute-unit count (`uint32_t`).
pub(crate) const HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT: u32 = 0xA002;
/// AMD agent attribute: 16-bit PCI BDF (`(bus << 8) | (device << 3) | function`), stored in a `uint32_t`.
pub(crate) const HSA_AMD_AGENT_INFO_BDFID: u32 = 0xA006;
/// AMD agent attribute: the marketing product name, a NUL-terminated string.
pub(crate) const HSA_AMD_AGENT_INFO_PRODUCT_NAME: u32 = 0xA009;
/// AMD agent attribute: maximum concurrent wavefronts per compute unit (`uint32_t`).
pub(crate) const HSA_AMD_AGENT_INFO_MAX_WAVES_PER_CU: u32 = 0xA00A;
/// AMD agent attribute: number of SIMD units per compute unit (`uint32_t`).
pub(crate) const HSA_AMD_AGENT_INFO_NUM_SIMDS_PER_CU: u32 = 0xA00B;
/// AMD agent attribute: PCIe domain (`uint32_t`), paired with [`HSA_AMD_AGENT_INFO_BDFID`].
pub(crate) const HSA_AMD_AGENT_INFO_DOMAIN: u32 = 0xA00F;
/// AMD agent attribute: whether the agent supports [`HSA_QUEUE_TYPE_COOPERATIVE`] (`bool`).
pub(crate) const HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES: u32 = 0xA010;
/// AMD agent attribute: compute units fully enabled for cooperative dispatch (`uint32_t`).
pub(crate) const HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT: u32 = 0xA014;
/// Bit-mask (`uint8_t[8]`) of agent memory properties. Test bits with `hsa_flag_isset64` using
/// [`HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU`] as the bit index (the enum value is `1 << 0`, not a
/// mask against the first byte).
pub(crate) const HSA_AMD_AGENT_INFO_MEMORY_PROPERTIES: u32 = 0xA114;
/// Bit index for `hsa_flag_isset64` on MEMORY_PROPERTIES (header value `1 << 0`). Do not `&` it
/// against the raw property bytes.
pub(crate) const HSA_AMD_MEMORY_PROPERTY_AGENT_IS_APU: u32 = 1 << 0;
/// "The amount of memory available in bytes across all global pools owned by the agent" (uint64_t),
/// per `hsa_ext_amd.h`. The ROCm/HSA analogue of CUDA's `cuMemGetInfo` free component; present at
/// slot 0xA015 in ROCm runtime headers 6.4.3, 7.2.3 and TheRock 7.13.0a20260515. There is no "used"
/// attribute; `RocmContext::vram_free_bytes` reads this value.
pub(crate) const HSA_AMD_AGENT_INFO_MEMORY_AVAIL: u32 = 0xA015;

// hsa_ext_amd.h memory pool info attribute ids

/// Memory-pool attribute: the pool's `hsa_amd_segment_t` (`HSA_AMD_SEGMENT_GLOBAL` for device-visible pools).
pub(crate) const HSA_AMD_MEMORY_POOL_INFO_SEGMENT: u32 = 0;
/// Memory-pool attribute: the pool's `HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_*` bitmask (`uint32_t`).
pub(crate) const HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS: u32 = 1;
/// Size of this pool in bytes (`size_t` in the header, read as `u64`; ROCm/HSA is 64-bit only).
/// Summed over every `HSA_AMD_SEGMENT_GLOBAL` pool of the GPU agent, this is the "total" half of the
/// VRAM metric (used = total - `HSA_AMD_AGENT_INFO_MEMORY_AVAIL`).
pub(crate) const HSA_AMD_MEMORY_POOL_INFO_SIZE: u32 = 2;
/// Memory-pool attribute: the pool's `HSA_AMD_MEMORY_POOL_LOCATION_*` value (`uint32_t`).
pub(crate) const HSA_AMD_MEMORY_POOL_INFO_LOCATION: u32 = 17;
/// Memory-pool attribute: whether the application may allocate from the pool (`bool`).
pub(crate) const HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED: u32 = 5;

// hsa_ext_amd.h segment + location enum values

/// `hsa_amd_segment_t` value of a global-segment pool.
pub(crate) const HSA_AMD_SEGMENT_GLOBAL: u32 = 0;
/// Pool location value: memory attached to a CPU.
pub(crate) const HSA_AMD_MEMORY_POOL_LOCATION_CPU: u32 = 0;
/// Pool location value: memory attached to a GPU.
pub(crate) const HSA_AMD_MEMORY_POOL_LOCATION_GPU: u32 = 1;

// hsa_ext_amd.h global-flag bitmasks

/// Pool global flag: the pool may hold kernel-argument segments.
pub(crate) const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT: u32 = 1;
/// Pool global flag: fine-grained pool (host and device coherent).
pub(crate) const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED: u32 = 2;
/// Pool global flag: coarse-grained pool (coherence only at synchronisation points).
pub(crate) const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED: u32 = 4;
/// Pool global flag: fine-grained across the extended (system) scope.
pub(crate) const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED: u32 = 8;

// AQL kernel dispatch packet (hsa.h `hsa_kernel_dispatch_packet_t`)
// 64-byte aligned, little-endian, layout fixed by the HSA spec. `kernel_object` is the EXEC symbol
// handle from `hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, ...)`.

/// 64-byte header packed into 16-bit fields. Bit layout (HSA spec):
///   bits  0..7  = HSA_PACKET_TYPE (= 2 for kernel dispatch)
///   bits  8..8  = HSA_PACKET_HEADER_BARRIER (0/1)
///   bits  9..10 = HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE (0/1/2)
///   bits 11..12 = HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE (0/1/2)
pub(crate) type hsa_packet_header_t = u16;

/// `hsa_packet_type_t::HSA_PACKET_TYPE_INVALID` (`hsa.h`): marks an unassigned or retired AQL slot
/// that the packet processor must not process. Every slot is initialized to this type by
/// `hsa_queue_create` and reset to it by the packet processor upon retirement.
pub(crate) const HSA_PACKET_TYPE_INVALID: u16 = 1;
/// `hsa_packet_type_t::HSA_PACKET_TYPE_KERNEL_DISPATCH` (`hsa.h`).
pub(crate) const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
/// `hsa_packet_type_t::HSA_PACKET_TYPE_BARRIER_AND` (`hsa.h`).
pub(crate) const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;
/// Bit offset of `HSA_PACKET_HEADER_BARRIER` (`hsa.h`).
pub(crate) const HSA_PACKET_HEADER_BARRIER: u16 = 8;
/// Bit offset of `HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE` (`hsa.h`).
pub(crate) const HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE: u16 = 9;
/// Bit offset of `HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE` (`hsa.h`).
pub(crate) const HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE: u16 = 11;
/// `hsa_fence_scope_t::HSA_FENCE_SCOPE_AGENT` (`hsa.h`).
pub(crate) const HSA_FENCE_SCOPE_AGENT: u16 = 1;
/// `hsa_fence_scope_t::HSA_FENCE_SCOPE_SYSTEM` (`hsa.h`).
pub(crate) const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

/// Bit field of `setup` for a kernel dispatch packet:
///   bits 0..1 = number of dimensions - 1 (1-D = 0, 2-D = 1, 3-D = 2)
pub(crate) type hsa_kernel_dispatch_packet_setup_t = u16;

// AQL kernel-dispatch packet. The HSA Foundation `hsa_kernel_dispatch_packet_s` is conditional on
// `HSA_LARGE_MODEL` (Strix Halo + amd64): the LITTLE_ENDIAN branch has an extra `reserved1` u32
// between `kernarg_address` and `reserved2`. Under LARGE_MODEL the layout is exactly 64 bytes:
//
//   0  uint16 header           32  u64 kernel_object
//   2  uint16 setup            40  ptr  kernarg_address
//   4  uint16 workgroup_size_x 48  u64  reserved2
//   6  uint16 workgroup_size_y 56  u64  completion_signal
//   8  uint16 workgroup_size_z
//  10  uint16 reserved0
//  12  u32 grid_size_x
//  16  u32 grid_size_y
//  20  u32 grid_size_z
//  24  u32 private_segment_size
//  28  u32 group_segment_size
//
// Including `reserved1` makes the struct 72 bytes, so writing a packet overflows 8 bytes into the
// next queue slot and the second dispatch fails with `HSA_STATUS_ERROR_INVALID_PACKET_FORMAT`.
/// A 64-byte AQL kernel-dispatch packet (HSA_LARGE_MODEL layout, see the layout table above).
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct hsa_kernel_dispatch_packet_t {
    /// Packet header: type, barrier bit and acquire/release fence scopes. Published last.
    pub(crate) header: hsa_packet_header_t,
    /// Dimension count minus one in bits 0..1.
    pub(crate) setup: hsa_kernel_dispatch_packet_setup_t,
    /// Workgroup size along x, in work-items.
    pub(crate) workgroup_size_x: u16,
    /// Workgroup size along y, in work-items.
    pub(crate) workgroup_size_y: u16,
    /// Workgroup size along z, in work-items.
    pub(crate) workgroup_size_z: u16,
    /// Reserved by the spec; zero.
    pub(crate) reserved0: u16,
    /// Grid size along x, in work-items (not workgroups).
    pub(crate) grid_size_x: u32,
    /// Grid size along y, in work-items.
    pub(crate) grid_size_y: u32,
    /// Grid size along z, in work-items.
    pub(crate) grid_size_z: u32,
    /// Per-work-item scratch (private) segment size, in bytes.
    pub(crate) private_segment_size: u32,
    /// Per-workgroup group (LDS) segment size, in bytes.
    pub(crate) group_segment_size: u32,
    /// The kernel's code handle (`HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT`).
    pub(crate) kernel_object: u64,
    /// Address of the kernel-argument segment the kernel reads its arguments from.
    pub(crate) kernarg_address: *mut c_void,
    /// Reserved by the spec; zero.
    pub(crate) reserved2: u64,
    /// Signal decremented when the dispatch completes; handle 0 means none.
    pub(crate) completion_signal: hsa_signal_t,
}

// The struct must be exactly 64 bytes (the AQL slot size) under HSA_LARGE_MODEL; otherwise
// `std::ptr::write(slot, packet)` overwrites the next slot's AQL packet.
const _: () = assert!(
    std::mem::size_of::<hsa_kernel_dispatch_packet_t>() == 64,
    "hsa_kernel_dispatch_packet_t must be 64 bytes (HSA_LARGE_MODEL); check the layout"
);
const _: () = assert!(
    std::mem::align_of::<hsa_kernel_dispatch_packet_t>()
        >= std::mem::align_of::<std::sync::atomic::AtomicU32>(),
    "hsa_kernel_dispatch_packet_t must be at least 4-byte aligned for atomic full_header publication"
);

/// A 64-byte AQL barrier-AND packet (`hsa.h` `hsa_barrier_and_packet_t`): waits on up to five
/// dependent signals (zero handles are satisfied at once), applies its acquire/release fences, and
/// decrements `completion_signal`.
#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub(crate) struct hsa_barrier_and_packet_t {
    /// Packet header: type (`HSA_PACKET_TYPE_BARRIER_AND`), barrier bit and fence scopes. Published last.
    pub(crate) header: hsa_packet_header_t,
    /// Reserved by the spec; zero.
    pub(crate) reserved0: u16,
    /// Reserved by the spec; zero.
    pub(crate) reserved1: u32,
    /// Dependent signals; handle 0 means satisfied.
    pub(crate) dep_signal: [hsa_signal_t; 5],
    /// Reserved by the spec; zero.
    pub(crate) reserved2: u64,
    /// Signal decremented when the barrier completes; handle 0 means none.
    pub(crate) completion_signal: hsa_signal_t,
}

const _: () = assert!(
    std::mem::size_of::<hsa_barrier_and_packet_t>() == 64,
    "hsa_barrier_and_packet_t must be 64 bytes (AQL packet slot size)"
);
const _: () = assert!(
    std::mem::align_of::<hsa_barrier_and_packet_t>()
        >= std::mem::align_of::<std::sync::atomic::AtomicU32>(),
    "hsa_barrier_and_packet_t must be at least 4-byte aligned for atomic full_header publication"
);

// C callback types (declared so ffi.rs's `unsafe extern "C" fn(...)` items type-check)

/// `hsa_iterate_agents` callback. Return 0 to continue, nonzero to stop.
pub(crate) type HsaAgentIterateCb =
    unsafe extern "C" fn(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t;

/// `hsa_agent_iterate_regions` callback. Return 0 to continue, nonzero to stop.
pub(crate) type HsaRegionIterateCb =
    unsafe extern "C" fn(region: hsa_region_t, data: *mut c_void) -> hsa_status_t;

/// `hsa_amd_agent_iterate_memory_pools` callback. Return 0 to continue, nonzero to stop.
pub(crate) type HsaAmdMemoryPoolIterateCb =
    unsafe extern "C" fn(pool: hsa_amd_memory_pool_t, data: *mut c_void) -> hsa_status_t;

/// `hsa_queue_create` callback (the asynchronous error callback; `None` is passed).
pub(crate) type HsaQueueCreateCb =
    Option<unsafe extern "C" fn(status: hsa_status_t, queue: *mut hsa_queue_t, data: *mut c_void)>;

/// `hsa_amd_event_type_t` value of a GPU memory fault.
pub(crate) const HSA_AMD_GPU_MEMORY_FAULT_EVENT: u32 = 0;
/// `hsa_amd_event_type_t` value of a GPU hardware exception (a reset).
pub(crate) const HSA_AMD_GPU_HW_EXCEPTION_EVENT: u32 = 1;
/// `hsa_amd_event_type_t` value of a GPU memory error.
pub(crate) const HSA_AMD_GPU_MEMORY_ERROR_EVENT: u32 = 2;

/// `hsa_amd_gpu_memory_fault_info_t`: where and why the GPU faulted.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct hsa_amd_gpu_memory_fault_info_t {
    /// The agent where the fault occurred.
    pub(crate) agent: hsa_agent_t,
    /// The virtual address accessed.
    pub(crate) virtual_address: u64,
    /// `hsa_amd_memory_fault_reason_t` bits.
    pub(crate) fault_reason_mask: u32,
}

/// `hsa_amd_gpu_hw_exception_info_t`: a GPU reset and its cause.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct hsa_amd_gpu_hw_exception_info_t {
    /// The agent where the exception occurred.
    pub(crate) agent: hsa_agent_t,
    /// `hsa_amd_hw_exception_reset_type_t` bits.
    pub(crate) reset_type: u32,
    /// `hsa_amd_hw_exception_reset_cause_t` bits.
    pub(crate) reset_cause: u32,
}

/// `hsa_amd_gpu_memory_error_info_t`: a memory error the GPU reported.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct hsa_amd_gpu_memory_error_info_t {
    /// The agent where the error occurred.
    pub(crate) agent: hsa_agent_t,
    /// The virtual address involved.
    pub(crate) virtual_address: u64,
    /// `hsa_amd_memory_error_reason_t` bits.
    pub(crate) error_reason_mask: u32,
}

/// The payload union of [`hsa_amd_event_t`]; the active member follows `event_type`.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) union hsa_amd_event_payload_t {
    /// Valid for [`HSA_AMD_GPU_MEMORY_FAULT_EVENT`].
    pub(crate) memory_fault: hsa_amd_gpu_memory_fault_info_t,
    /// Valid for [`HSA_AMD_GPU_HW_EXCEPTION_EVENT`].
    pub(crate) hw_exception: hsa_amd_gpu_hw_exception_info_t,
    /// Valid for [`HSA_AMD_GPU_MEMORY_ERROR_EVENT`].
    pub(crate) memory_error: hsa_amd_gpu_memory_error_info_t,
}

/// `hsa_amd_event_t`: one AMD system event delivered to the registered handler.
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct hsa_amd_event_t {
    /// `hsa_amd_event_type_t`.
    pub(crate) event_type: u32,
    /// The event's data, selected by `event_type`.
    pub(crate) payload: hsa_amd_event_payload_t,
}

/// `hsa_amd_register_system_event_handler` callback. Return `HSA_STATUS_SUCCESS` once the event is
/// handled.
pub(crate) type HsaAmdSystemEventCb =
    unsafe extern "C" fn(event: *const hsa_amd_event_t, data: *mut c_void) -> hsa_status_t;

// Code-object / executable / signal handles (HSACO loading + AQL dispatch)

/// Code object reader (opaque; freed via `hsa_code_object_reader_destroy`).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct hsa_code_object_reader_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// HSA executable handle. Created by `hsa_executable_create_alt`, loaded with one or more
/// code objects, and frozen before symbol queries are valid.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct hsa_executable_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// Loaded code object handle (returned by `hsa_executable_load_agent_code_object`); only passed back
/// to the runtime on free.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct hsa_loaded_code_object_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// Float rounding mode for the executable: `HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT = 1`
/// (round-to-nearest-even).
pub(crate) type hsa_default_float_rounding_mode_t = u32;

/// Profile: `HSA_PROFILE_FULL = 1` (only full profile is supported for amdgcn kernels).
pub(crate) const HSA_PROFILE_FULL: u32 = 1;
/// `hsa_default_float_rounding_mode_t` value: the default mode (round-to-nearest-even).
pub(crate) const HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT: u32 = 1;

/// `hsa_profile_t` enum, aliased to u32 for the C ABI.
pub(crate) type hsa_profile_t = u32;

/// `hsa_executable_symbol_t` is opaque (resolves to a kernel-object handle).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct hsa_executable_symbol_t {
    /// Opaque 64-bit runtime handle; 0 is the null handle.
    pub(crate) handle: u64,
}

/// Executable symbol info attributes queried.
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_TYPE: u32 = 0;
/// Symbol attribute: the symbol name's length in bytes (`uint32_t`).
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH: u32 = 1;
/// Symbol attribute: the symbol name string.
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_NAME: u32 = 2;
/// Symbol attribute: the kernel's code handle for a dispatch packet's `kernel_object` (`uint64_t`).
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT: u32 = 22;
/// Symbol attribute: the kernel-argument segment size, in bytes (`uint32_t`).
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE: u32 = 11;
/// Symbol attribute: the kernel's static group (LDS) segment size, in bytes (`uint32_t`).
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE: u32 = 13;
/// Symbol attribute: the kernel's per-work-item private segment size, in bytes (`uint32_t`).
pub(crate) const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE: u32 = 14;

/// Symbol kinds (returned by `HSA_EXECUTABLE_SYMBOL_INFO_TYPE`): `HSA_SYMBOL_KIND_VARIABLE = 0`,
/// `HSA_SYMBOL_KIND_KERNEL = 1`, `HSA_SYMBOL_KIND_INDIRECT_FUNCTION = 2`.
pub(crate) const HSA_SYMBOL_KIND_KERNEL: u32 = 1;

/// Callback signature for `hsa_executable_iterate_symbols`.
pub(crate) type hsa_executable_iterate_symbols_cb_t = Option<
    unsafe extern "C" fn(hsa_executable_t, hsa_executable_symbol_t, *mut c_void) -> hsa_status_t,
>;

// hsa.h signal wait conditions (for hsa_signal_wait_scacquire's condition arg)

/// Signal wait condition: wait while the value is less than the compare value.
pub(crate) const HSA_SIGNAL_CONDITION_LT: u32 = 0;

// hsa.h system info attribute ids (for hsa_system_get_info)

/// The HSA runtime's major version (`uint16_t`).
pub(crate) const HSA_SYSTEM_INFO_VERSION_MAJOR: u32 = 0;

/// The HSA runtime's minor version (`uint16_t`).
pub(crate) const HSA_SYSTEM_INFO_VERSION_MINOR: u32 = 1;

/// The system timestamp's increase rate in Hz (`uint64_t`); the unit of
/// [`hsa_amd_profiling_dispatch_time_t`] ticks.
pub(crate) const HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY: u32 = 3;

/// `hsa_amd_profiling_dispatch_time_t`: a dispatch's start and end, in system-timestamp ticks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct hsa_amd_profiling_dispatch_time_t {
    /// Dispatch start, in system-timestamp ticks.
    pub(crate) start: u64,
    /// Dispatch end, in system-timestamp ticks.
    pub(crate) end: u64,
}

// hsa.h wait states (for hsa_signal_wait_scacquire's state_hint arg)

/// Wait-state hint: the waiter may block (sleep) rather than spin.
pub(crate) const HSA_WAIT_STATE_BLOCKED: u32 = 1;

// C enum parameter types (each an `int`-sized enum in the headers)

/// C enum parameter type of an `hsa_agent_get_info` attribute id.
pub(crate) type hsa_agent_info_t = u32;
/// C enum parameter type of an `hsa_region_get_info` attribute id.
pub(crate) type hsa_region_info_t = u32;
/// C enum parameter type of an `hsa_isa_get_info` attribute id.
pub(crate) type hsa_isa_info_t = u32;
/// C enum parameter type of an `hsa_system_get_info` attribute id.
pub(crate) type hsa_system_info_t = u32;
/// C enum parameter type of a signal wait condition.
pub(crate) type hsa_signal_condition_t = u32;
/// C enum parameter type of a signal wait-state hint.
pub(crate) type hsa_wait_state_t = u32;
/// C enum parameter type of a memory-pool attribute id.
pub(crate) type hsa_amd_memory_pool_info_t = u32;
/// C enum parameter type of an agent-to-pool attribute id.
/// C enum parameter type of an executable-symbol attribute id.
pub(crate) type hsa_executable_symbol_info_t = u32;

// Header declarations of every HSA function the crate calls, transcribed from ROCm 7.2.3
// `hsa/hsa.h` and `hsa/hsa_ext_amd.h` with the header's parameter names. The crate never calls or
// links these items: `ffi.rs` checks at compile time that each `dlsym` function-pointer type equals
// the declaration here, so a wrong parameter or return type in the table fails the build.
unsafe extern "C" {
    pub(crate) fn hsa_init() -> hsa_status_t;
    pub(crate) fn hsa_shut_down() -> hsa_status_t;
    pub(crate) fn hsa_iterate_agents(
        callback: Option<HsaAgentIterateCb>,
        data: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_agent_get_info(
        agent: hsa_agent_t,
        attribute: hsa_agent_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_agent_iterate_regions(
        agent: hsa_agent_t,
        callback: Option<HsaRegionIterateCb>,
        data: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_region_get_info(
        region: hsa_region_t,
        attribute: hsa_region_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_isa_get_info_alt(
        isa: hsa_isa_t,
        attribute: hsa_isa_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_system_get_info(
        attribute: hsa_system_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_profiling_set_profiler_enabled(
        queue: *mut hsa_queue_t,
        enable: std::ffi::c_int,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_profiling_get_dispatch_time(
        agent: hsa_agent_t,
        signal: hsa_signal_t,
        time: *mut hsa_amd_profiling_dispatch_time_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_signal_create(
        initial_value: hsa_signal_value_t,
        num_consumers: u32,
        consumers: *const hsa_agent_t,
        signal: *mut hsa_signal_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_signal_destroy(signal: hsa_signal_t) -> hsa_status_t;
    pub(crate) fn hsa_signal_store_release(signal: hsa_signal_t, value: hsa_signal_value_t);
    pub(crate) fn hsa_signal_load_relaxed(signal: hsa_signal_t) -> hsa_signal_value_t;
    pub(crate) fn hsa_signal_wait_scacquire(
        signal: hsa_signal_t,
        condition: hsa_signal_condition_t,
        compare_value: hsa_signal_value_t,
        timeout_hint: u64,
        wait_state_hint: hsa_wait_state_t,
    ) -> hsa_signal_value_t;
    pub(crate) fn hsa_queue_create(
        agent: hsa_agent_t,
        size: u32,
        type_: hsa_queue_type32_t,
        callback: HsaQueueCreateCb,
        data: *mut c_void,
        private_segment_size: u32,
        group_segment_size: u32,
        queue: *mut *mut hsa_queue_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_queue_destroy(queue: *mut hsa_queue_t) -> hsa_status_t;
    pub(crate) fn hsa_queue_load_read_index_scacquire(queue: *const hsa_queue_t) -> u64;
    pub(crate) fn hsa_queue_load_read_index_relaxed(queue: *const hsa_queue_t) -> u64;
    pub(crate) fn hsa_queue_add_write_index_relaxed(queue: *const hsa_queue_t, value: u64) -> u64;
    pub(crate) fn hsa_queue_add_write_index_acq_rel(queue: *const hsa_queue_t, value: u64) -> u64;
    pub(crate) fn hsa_amd_agent_iterate_memory_pools(
        agent: hsa_agent_t,
        callback: Option<HsaAmdMemoryPoolIterateCb>,
        data: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_pool_get_info(
        memory_pool: hsa_amd_memory_pool_t,
        attribute: hsa_amd_memory_pool_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_pool_allocate(
        memory_pool: hsa_amd_memory_pool_t,
        size: usize,
        flags: u32,
        ptr: *mut *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_pool_free(ptr: *mut c_void) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_async_copy(
        dst: *mut c_void,
        dst_agent: hsa_agent_t,
        src: *const c_void,
        src_agent: hsa_agent_t,
        size: usize,
        num_dep_signals: u32,
        dep_signals: *const hsa_signal_t,
        completion_signal: hsa_signal_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_lock(
        host_ptr: *mut c_void,
        size: usize,
        agents: *mut hsa_agent_t,
        num_agent: std::ffi::c_int,
        agent_ptr: *mut *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_memory_unlock(host_ptr: *mut c_void) -> hsa_status_t;
    pub(crate) fn hsa_amd_portable_export_dmabuf(
        ptr: *const c_void,
        size: usize,
        dmabuf: *mut std::ffi::c_int,
        offset: *mut u64,
    ) -> hsa_status_t;
    pub(crate) fn hsa_amd_register_system_event_handler(
        callback: HsaAmdSystemEventCb,
        data: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_code_object_reader_create_from_memory(
        code_object: *const c_void,
        size: usize,
        code_object_reader: *mut hsa_code_object_reader_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_code_object_reader_destroy(
        code_object_reader: hsa_code_object_reader_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_create_alt(
        profile: hsa_profile_t,
        default_float_rounding_mode: hsa_default_float_rounding_mode_t,
        options: *const c_char,
        executable: *mut hsa_executable_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_load_agent_code_object(
        executable: hsa_executable_t,
        agent: hsa_agent_t,
        code_object_reader: hsa_code_object_reader_t,
        options: *const c_char,
        loaded_code_object: *mut hsa_loaded_code_object_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_freeze(
        executable: hsa_executable_t,
        options: *const c_char,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_destroy(executable: hsa_executable_t) -> hsa_status_t;
    pub(crate) fn hsa_executable_get_symbol_by_name(
        executable: hsa_executable_t,
        symbol_name: *const c_char,
        agent: *const hsa_agent_t,
        symbol: *mut hsa_executable_symbol_t,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_symbol_get_info(
        executable_symbol: hsa_executable_symbol_t,
        attribute: hsa_executable_symbol_info_t,
        value: *mut c_void,
    ) -> hsa_status_t;
    pub(crate) fn hsa_executable_iterate_symbols(
        executable: hsa_executable_t,
        callback: hsa_executable_iterate_symbols_cb_t,
        data: *mut c_void,
    ) -> hsa_status_t;
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    pub(crate) const HSA_QUEUE_TYPE_SINGLE: hsa_queue_type32_t = 1;
}
