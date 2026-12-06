//! POOT-1274, POOT-1690 (R8): on a discrete NVIDIA GPU the PTX device reports, through
//! `Device::memory_topology`, the `Local` memory domain, the host's `MemTotal` (which host-staged copies
//! between discrete GPUs are admitted against), and its queried PCI address (`cuDeviceGetPCIBusId`), with no
//! share mechanism and no measured link cost.

use poot_executor::Device;
use poot_ptx_device::device::PtxDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::host_memory::meminfo_bytes;
use poot_target::{MemoryDomain, MemoryTopology, Queried};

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

/// POOT-1690 (R8): a discrete CUDA GPU reports `MemoryDomain::Local`, its host's `MemTotal`, and its PCI
/// location, with no share mechanism and no measured cost.
///
/// Mutation: build the topology in `PtxDevice::memory_topology` with `MemoryTopology::unmeasured` (omitting
/// `on_host_of` or `at_pci`), or flip `memory_domain_from_integrated` to return `Host` for `integrated == 0`;
/// this row goes red on a discrete NVIDIA GPU.
#[test]
fn the_discrete_gpu_reports_the_local_domain_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    if device.context().memory_domain() != MemoryDomain::Local {
        eprintln!("POOT-SKIP: the CUDA device is integrated, not discrete");
        return;
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
    let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
    let topology = device.memory_topology();
    let Queried::Known(pci) = topology.pci_address else {
        panic!("a discrete PCIe CUDA GPU reports cuDeviceGetPCIBusId: {topology:?}");
    };
    assert_eq!(
        topology,
        MemoryTopology::unmeasured(MemoryDomain::Local)
            .on_host_of(Queried::Known(total))
            .at_pci(Queried::Known(pci)),
        "a discrete CUDA GPU is Local on this host's memory at {pci}, shares nothing and has no measured cost"
    );
}
