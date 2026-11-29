//! POOT-1235: `Device::copy` on Wgpu, driven through the production `begin`/`copy`/`finish`/`replay`. The
//! probes are `poot_executor_parity::copy_probe`, the same on every backend: a copy of a byte length that is
//! not a whole number of `u32` words arrives whole, and a copy fills its destination from the source window at the offset it is
//! given, and a window that ends past the source is refused when recorded.

use poot_executor_parity::copy_probe;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_wgpu_device::device::WgpuDevice;

/// SC-001. Mutation: make `WgpuContext::copy_bytes` return `elem_count * width` unrounded; wgpu rejects the 6-byte `copy_buffer_to_buffer`.
#[test]
fn copy_of_an_odd_byte_length_is_exact_on_wgpu() {
    let Some(mut device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    copy_probe::odd_width_copy_is_exact(&mut device);
}

/// A copy reads its source from the byte offset it is given, never from the first byte. Mutation: bind the copy's
/// source at byte 0 in `WgpuContext::copy_words_into` (ignore `src_offset`): the destination holds the first bytes of the source.
#[test]
fn copy_from_an_offset_reads_the_source_window_on_wgpu() {
    let Some(mut device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    copy_probe::copy_from_an_offset_reads_the_source_window(&mut device);
}

/// A copy whose source window ends past the source is a device error at record time, not at replay.
/// Mutation: drop the window check (`copy_bytes` call from `WgpuDevice::copy`).
#[test]
fn copy_window_past_the_source_is_refused_on_wgpu() {
    let Some(mut device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    copy_probe::copy_window_past_the_source_is_refused(&mut device);
}
