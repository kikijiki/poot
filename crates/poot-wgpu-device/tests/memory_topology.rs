//! POOT-1273 SC-004: on a unified-memory box (Strix Halo) the wgpu device reports the `Host` memory domain
//! through `Device::memory_topology`, derived from the adapter's heaps and device type, with no share mechanism
//! and an unmeasured staging cost until POOT-1279 and POOT-1280.

use poot_executor::Device;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::host_memory::meminfo_bytes;
use poot_target::dram_channels::DramChannels;
use poot_target::{MemoryDomain, MemoryTopology, Queried};
use poot_wgpu_device::device::WgpuDevice;

/// POOT-1276 SC-005: the device exports exactly the mechanisms its topology declares for export, and
/// answers `Unsupported` for every other. It declares none until POOT-1279.
///
/// Mutation: declare `HostAllocation` for export in `WgpuDevice::memory_topology` without implementing
/// `Device::export`; the row goes red.
#[test]
fn the_wgpu_device_exports_exactly_the_mechanisms_it_declares() {
    let Some(mut device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}

/// POOT-1274: it also states the size of the host's memory, which admission holds the `Host` domain against.
/// Mutation: make `WgpuContext::memory_topology` report `MemoryDomain::Local`; this row goes red on the iGPU.
/// Mutation: build the topology with `MemoryTopology::unmeasured`; the memory's size is unknown and the row goes
/// red.
#[test]
fn the_unified_memory_adapter_reports_the_host_domain_on_wgpu() {
    let Some(device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    let adapter = device.identity().expect("wgpu names its adapter").adapter;
    if DramChannels::of_device_name(&adapter).is_none() {
        eprintln!("POOT-SKIP: {adapter} is not a known unified-memory part (Strix Halo)");
        return;
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
    let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
    assert_eq!(
        device.memory_topology(),
        MemoryTopology::unmeasured(MemoryDomain::Host).on_host_of(Queried::Known(total)),
        "{adapter}: a unified-memory adapter is Host on this host's memory, shares nothing and has no measured \
         staging cost"
    );
}
