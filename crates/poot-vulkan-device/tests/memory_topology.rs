//! POOT-1274: on a unified-memory box (Strix Halo) the raw Vulkan device reports, through
//! `Device::memory_topology`, the `Host` memory domain on this host's memory, whose size admission holds that
//! domain against, with no share mechanism and no measured cost (POOT-1280).

#![allow(
    missing_docs,
    reason = "an integration-test binary: the crate-level doc above is its documentation"
)]

use poot_executor::Device;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::host_memory::meminfo_bytes;
use poot_target::dram_channels::DramChannels;
use poot_target::{MemoryDomain, MemoryTopology, Queried};
use poot_vulkan_device::VulkanDevice;

/// POOT-1276 SC-005: the device exports exactly the mechanisms its topology declares for export, and
/// answers `Unsupported` for every other. It declares none yet.
///
/// Mutation: declare `DmaBuf` for export in `VulkanDevice::memory_topology` without implementing
/// `Device::export`; the row goes red.
#[test]
fn the_vulkan_device_exports_exactly_the_mechanisms_it_declares() {
    let Some(mut device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}

/// Mutation: build the topology in `VulkanContext::memory_topology` with `MemoryTopology::unmeasured`; the
/// memory's size is unknown and the row goes red.
#[test]
fn the_unified_memory_adapter_reports_the_host_domain_on_vulkan() {
    let Some(device) = open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new()) else {
        return;
    };
    let adapter = device.identity().expect("Vulkan names its adapter").adapter;
    if DramChannels::of_device_name(&adapter).is_none() {
        eprintln!("POOT-SKIP: {adapter} is not a known unified-memory part (Strix Halo)");
        return;
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
    let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
    let topology = device.memory_topology();
    let Queried::Known(pci) = topology.pci_address else {
        panic!("{adapter}: RADV reports VK_EXT_pci_bus_info: {topology:?}");
    };
    assert_eq!(
        topology,
        MemoryTopology::unmeasured(MemoryDomain::Host)
            .on_host_of(Queried::Known(total))
            .at_pci(Queried::Known(pci)),
        "{adapter}: a unified-memory adapter is Host on this host's memory at {pci}, shares nothing and has no \
         measured cost"
    );
}
