//! The one way the engine allocates on its device.

use crate::device::Device;
use crate::engine::device_error;
use crate::error::{DeviceLoadError, ExecError, PlanInvalid};
use poot_graph_plan::Target;
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;

/// The native element count of a value of `shape` in `storage`. `compile` refuses a value whose storage has
/// no element lane, so a program that holds one is invalid.
pub(super) fn element_count(
    storage: BufferStorage,
    shape: &[usize],
) -> Result<usize, DeviceLoadError> {
    storage
        .device_elems(shape)
        .ok_or_else(|| PlanInvalid::NoElementLane { storage }.into())
}

/// `shape` is a logical tensor shape (never already device-encoded - see
/// [`allocate_native`] for a caller that already has one). Returns `(buffer, bytes, elems)`:
/// `elems` is this buffer's native device-element count (Card 547b) - the same quantity
/// `Device::allocate` itself was called with, handed back so a caller that also needs to publish
/// it (as a dispatch argument's own length, never a reused arena slot's capacity) does not
/// re-derive it a second time.
pub(super) fn allocate<D: Device>(
    device: &mut D,
    name: &str,
    role: BufferRole,
    storage: BufferStorage,
    shape: &[usize],
) -> Result<(D::Buffer, usize, usize), ExecError> {
    let elems = element_count(storage, shape)?;
    let buffer = allocate_native(device, name, role, storage, elems)?;
    Ok((buffer, elems * storage.element().byte_width(), elems))
}

/// Allocates one buffer from `elems`, an already native device-element count - `BufferPlan::slots()`
/// hands these out pre-lane-encoded (`SlotInfo` doc, `poot_graph_plan::buffer_plan`), the same unit
/// `Device::allocate` itself takes. Review F3: routing an arena slot's `slot_elems` back through
/// [`allocate`] would apply `BufferStorage::device_elems` a second time, under-allocating a
/// packed slot by half; this is the one call both [`allocate`] (from a logical `numel`) and
/// the entry loader's arena loop (from a slot's native count) route their actual
/// `Device::allocate` call through.
pub(super) fn allocate_native<D: Device>(
    device: &mut D,
    name: &str,
    role: BufferRole,
    storage: BufferStorage,
    elems: usize,
) -> Result<D::Buffer, ExecError> {
    let label = device.backend_name();
    let elems = elems.max(1);
    // The device's own single-buffer limit, checked on the real allocation (a packed source's word
    // count, an arena slot, a state buffer), not on the graph's logical constant size: a typed refusal
    // naming this backend's limit before the driver sees the request (POOT-1317).
    if let Target::Gpu { caps, .. } = device.target() {
        let bytes = (elems as u64).saturating_mul(storage.element().byte_width() as u64);
        if bytes > caps.max_buffer_bytes {
            return Err(DeviceLoadError::BufferExceedsDeviceLimit {
                backend: label,
                role,
                bytes,
                limit: caps.max_buffer_bytes,
            }
            .into());
        }
    }
    device
        .allocate_named(name, role, storage, elems)
        .map_err(device_error(label))
}
