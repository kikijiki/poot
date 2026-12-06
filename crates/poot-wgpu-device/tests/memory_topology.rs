//! POOT-1273 SC-004: on a unified-memory box (Strix Halo) the wgpu device reports the `Host` memory domain
//! through `Device::memory_topology`, derived from the adapter's heaps and device type, with its dma-buf import
//! and its link costs (POOT-1279).

use poot_executor::Device;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::host_memory::meminfo_bytes;
use poot_target::dram_channels::DramChannels;
use poot_target::{MemoryDomain, Queried, ShareMechanism};
use poot_wgpu_device::device::WgpuDevice;

/// POOT-1276 SC-005: the device exports exactly the mechanisms its topology declares for export, and
/// answers `Unsupported` for every other. It declares none: it imports.
///
/// Mutation: declare `DmaBuf` for export in `WgpuContext::memory_topology`; the row goes red.
#[test]
fn the_wgpu_device_exports_exactly_the_mechanisms_it_declares() {
    let Some(mut device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}

/// POOT-1274: it also states the size of the host's memory, which admission holds the `Host` domain against.
/// POOT-1279: the iGPU imports dma-bufs and states what its links cost, timed as it opened.
/// Mutation: make `WgpuContext::memory_topology` report `MemoryDomain::Local`; this row goes red on the iGPU.
/// Mutation: build the topology with `MemoryTopology::unmeasured`; the memory's size is unknown and the row goes
/// red.
/// Mutations: leave `DmaBuf` out of the imports; leave the topology uncalibrated.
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
    let topology = device.memory_topology();
    assert_eq!(
        (topology.domain, topology.host_memory_bytes),
        (MemoryDomain::Host, Queried::Known(total)),
        "{adapter}: a unified-memory adapter is Host on this host's memory"
    );
    assert!(
        topology.pci_address.known().is_some(),
        "{adapter}: wgpu on Vulkan reports VK_EXT_pci_bus_info: {topology:?}"
    );
    let dma_buf: &[ShareMechanism] = &[ShareMechanism::DmaBuf];
    assert_eq!(
        (topology.share.export, topology.share.import),
        ([].as_slice(), dma_buf),
        "{adapter} imports dma-bufs and exports nothing"
    );
    let costs = (
        topology.staging.known().is_some(),
        topology.visibility_ns.known().is_some(),
        topology.completion_wait_ns.known().is_some(),
    );
    assert_eq!(costs, (true, true, true), "{adapter}: {topology:?}");
}
