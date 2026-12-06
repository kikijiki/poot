//! On a unified-memory box (Strix Halo) the ROCm device reports the `Host` memory domain through
//! `Device::memory_topology`, derived from the HSA pool its buffers live in, declares `DmaBuf` export, and
//! calibrates its staging, visibility and completion-wait costs at open (POOT-1280).

use poot_executor::Device;
use poot_rocm_device::device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::host_memory::meminfo_bytes;
use poot_target::{MemoryDomain, Queried, ShareMechanism};

/// The device exports exactly the mechanisms its topology declares for export, and answers `Unsupported`
/// for every other.
///
/// Mutation: omit `Device::export` while declaring `DmaBuf` for export in `RocmContext::memory_topology`;
/// the row goes red.
#[test]
fn the_rocm_device_exports_exactly_the_mechanisms_it_declares() {
    let Some(mut device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}

/// On a unified-memory APU, ROCm reports `MemoryDomain::Host`, the host's memory size, its PCI address,
/// `DmaBuf` export, and calibrated link costs (finite positive staging bandwidth, zero extra visibility
/// cost, positive completion wait).
///
/// Mutation: make `memory_domain_for_pool` ignore the pool and return `Local`, or skip `calibrate` at
/// open; this row goes red on Strix Halo.
#[test]
fn the_apu_reports_the_host_domain_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    // The APU query is independent of the pool's location: the agent says its memory is the host's RAM.
    if !device.unified_memory() {
        eprintln!("POOT-SKIP: the ROCm device is not an APU");
        return;
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
    let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
    let topology = device.memory_topology();
    assert_eq!(topology.domain, MemoryDomain::Host);
    assert_eq!(topology.host_memory_bytes, Queried::Known(total));
    assert!(
        matches!(topology.pci_address, Queried::Known(_)),
        "HSA reports the GPU agent's PCI domain and BDFID: {topology:?}"
    );
    assert_eq!(topology.share.export, &[ShareMechanism::DmaBuf]);
    assert!(topology.share.import.is_empty());
    let Queried::Known(staging) = topology.staging else {
        panic!("staging cost is calibrated at open: {topology:?}");
    };
    assert!(
        staging.bytes_per_second.get() > 0,
        "staging bandwidth must be positive: {staging:?}"
    );
    assert_eq!(
        topology.visibility_ns,
        Queried::Known(0),
        "system-scope AQL fences cover visibility on Host without an extra packet"
    );
    let Queried::Known(wait_ns) = topology.completion_wait_ns else {
        panic!("completion wait is calibrated at open: {topology:?}");
    };
    assert!(wait_ns > 0, "completion wait must be positive: {wait_ns}");
}
