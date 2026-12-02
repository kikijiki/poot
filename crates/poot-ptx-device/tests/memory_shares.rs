//! POOT-1276 SC-005 on NVIDIA: what a PTX device exports against what its memory topology declares.

use poot_ptx_device::device::PtxDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

/// POOT-1276 SC-005: the device exports exactly the mechanisms its topology declares for export, and
/// answers `Unsupported` for every other. It declares none.
///
/// Mutation: declare `DmaBuf` for export in `PtxDevice::memory_topology` without implementing
/// `Device::export`; the row goes red.
#[test]
fn the_ptx_device_exports_exactly_the_mechanisms_it_declares() {
    let Some(mut device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}
