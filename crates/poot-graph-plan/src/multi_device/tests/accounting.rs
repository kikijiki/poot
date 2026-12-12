//! Card 360 acceptance table row "Per-device capacity" (N=3, deficient device in the middle position), per
//! memory domain (POOT-1274), and what a domain's capacity is.
//!
//! Mutation that must fail: replace the weakest-domain gate with aggregate capacity. N=2 cannot rule out
//! an implementation that only checks the first or last domain; a middle-position failure rules that out.

use std::collections::BTreeMap;

use poot_target::{PciAddress, Queried};

use crate::multi_device::accounting::{
    AccountingError, AdmittedDevice, ByteCategories, CapacityUnknown, admit_capacity,
};
use crate::multi_device::topology::{DeviceId, DomainKey};

fn bytes(state: u64) -> ByteCategories {
    ByteCategories {
        state,
        ..Default::default()
    }
}

/// Device `id` with its own memory, budgeted at `budget_bytes`.
fn local(id: u32, budget_bytes: u64) -> (DeviceId, AdmittedDevice) {
    let admitted = AdmittedDevice {
        domain: DomainKey::Device(DeviceId(id)),
        host_memory_bytes: Queried::Known(1_000),
        pci_address: Queried::Unknown,
        budget_bytes: Some(budget_bytes),
    };
    (DeviceId(id), admitted)
}

/// Device `id` of the host's memory, which it says holds `memory` bytes, budgeted at `budget_bytes`.
fn host(id: u32, budget_bytes: u64, memory: Queried<u64>) -> (DeviceId, AdmittedDevice) {
    let admitted = AdmittedDevice {
        domain: DomainKey::Host,
        host_memory_bytes: memory,
        pci_address: Queried::Unknown,
        budget_bytes: Some(budget_bytes),
    };
    (DeviceId(id), admitted)
}

/// A device that only records, which says the host's memory holds `memory` bytes.
fn recorder(id: u32, memory: Queried<u64>) -> (DeviceId, AdmittedDevice) {
    let admitted = AdmittedDevice {
        domain: DomainKey::Host,
        host_memory_bytes: memory,
        pci_address: Queried::Unknown,
        budget_bytes: None,
    };
    (DeviceId(id), admitted)
}

/// A device that owns no memory states the host's size, so what the host holds beside it (a coordinator's
/// staging) is admitted against that size, and nothing may be held on the device itself.
///
/// Mutation: let `capacity` drop devices with no budget from the `Host` figures; the first case is of unknown
/// capacity.
#[test]
fn a_device_that_owns_no_memory_states_the_hosts_size_and_holds_nothing() {
    let recorders = devices([
        recorder(0, Queried::Known(1_000)),
        recorder(1, Queried::Known(1_000)),
    ]);
    let staging = held([(DomainKey::Host, 1_000)]);
    assert_eq!(
        admit_capacity(&recorders, &staging, &addressed([]), &on_pci([])),
        Ok(())
    );
    assert_eq!(
        admit_capacity(
            &recorders,
            &held([(DomainKey::Host, 1_001)]),
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::CapacityExceeded {
            domain: DomainKey::Host,
            required: 1_001,
            capacity: 1_000,
        })
    );
    let unknown = devices([recorder(0, Queried::Unknown)]);
    assert_eq!(
        admit_capacity(&unknown, &staging, &addressed([]), &on_pci([])),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::MissingFigure {
                device: Some(DeviceId(0)),
            },
        })
    );
    assert_eq!(
        admit_capacity(&recorders, &staging, &addressed([(0, 1)]), &on_pci([])),
        Err(AccountingError::UnbudgetedDevice {
            device: DeviceId(0)
        })
    );
}

fn devices<const N: usize>(
    devices: [(DeviceId, AdmittedDevice); N],
) -> BTreeMap<DeviceId, AdmittedDevice> {
    BTreeMap::from(devices)
}

fn held<const N: usize>(held: [(DomainKey, u64); N]) -> BTreeMap<DomainKey, ByteCategories> {
    held.into_iter()
        .map(|(domain, state)| (domain, bytes(state)))
        .collect()
}

fn addressed<const N: usize>(reached: [(u32, u64); N]) -> BTreeMap<DeviceId, ByteCategories> {
    reached
        .into_iter()
        .map(|(id, state)| (DeviceId(id), bytes(state)))
        .collect()
}

fn on_pci<const N: usize>(held: [(PciAddress, u64); N]) -> BTreeMap<PciAddress, ByteCategories> {
    held.into_iter()
        .map(|(pci, state)| (pci, bytes(state)))
        .collect()
}

fn over(domain: DomainKey, required: u64, capacity: u64) -> Result<(), AccountingError> {
    Err(AccountingError::CapacityExceeded {
        domain,
        required,
        capacity,
    })
}

#[test]
fn multi_device_accounting_is_per_domain_checked() {
    let three = devices([local(0, 1_000_000), local(1, 100), local(2, 1_000_000)]);
    let domain = |id| DomainKey::Device(DeviceId(id));
    let domains = held([(domain(0), 900_000), (domain(1), 101), (domain(2), 900_000)]);
    let reached = addressed([(0, 900_000), (1, 101), (2, 900_000)]);

    // Aggregate usable (2,000,100) comfortably covers aggregate used (1,800,101); only the per-domain
    // check distinguishes this from an admissible plan.
    assert_eq!(
        admit_capacity(&three, &domains, &reached, &on_pci([])),
        over(domain(1), 101, 100)
    );
}

/// The host memory's capacity is the size the devices state for it, and each device's budget bounds what that
/// device addresses: an unlimited ceiling enlarges nothing, and a small one caps only its own device.
///
/// Mutation: take the largest budget as the capacity; the second call is admitted. Mutation: take the smallest;
/// the first is refused. Mutation: drop the per-device loop; the third is admitted.
#[test]
fn the_host_figure_is_the_capacity_and_a_budget_bounds_its_own_device() {
    let figure = Queried::Known(1_000);
    let pair = devices([host(0, u64::MAX, figure), host(1, 100, figure)]);
    let reached = addressed([(0, 900), (1, 100)]);
    let hold = |state| held([(DomainKey::Host, state)]);
    assert_eq!(
        admit_capacity(&pair, &hold(1_000), &reached, &on_pci([])),
        Ok(())
    );
    assert_eq!(
        admit_capacity(&pair, &hold(1_001), &reached, &on_pci([])),
        over(DomainKey::Host, 1_001, 1_000)
    );
    assert_eq!(
        admit_capacity(
            &pair,
            &hold(900),
            &addressed([(0, 900), (1, 101)]),
            &on_pci([]),
        ),
        Err(AccountingError::DeviceCapacityExceeded {
            device: DeviceId(1),
            required: 101,
            usable: 100,
        })
    );
}

/// POOT-1690 (R6): `UnknownCapacity` distinguishes an empty admission (`MissingFigure { device: None }`),
/// a device that states no host figure (`MissingFigure { device: Some(...) }`), and two devices whose host
/// figures disagree (`ConflictingFigures`), naming the offending devices and byte counts in [`DeviceId`]
/// order.
///
/// Mutations, each red: collapse missing and conflicting figures onto one reason; swap `first_bytes` and
/// `second_bytes`; read an unknown figure as unlimited; or take the first device's figure for all.
#[test]
fn a_host_memory_of_unknown_size_is_refused() {
    let domains = held([(DomainKey::Host, 1)]);
    assert_eq!(
        admit_capacity(&devices([]), &domains, &addressed([]), &on_pci([])),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::MissingFigure { device: None },
        })
    );
    let figure = Queried::Known(1_000);
    assert_eq!(
        admit_capacity(
            &devices([host(0, 1_000, Queried::Unknown), host(1, 1_000, figure)]),
            &domains,
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::MissingFigure {
                device: Some(DeviceId(0)),
            },
        })
    );
    assert_eq!(
        admit_capacity(
            &devices([host(0, 1_000, figure), host(1, 1_000, Queried::Unknown)]),
            &domains,
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::MissingFigure {
                device: Some(DeviceId(1)),
            },
        })
    );
    assert_eq!(
        admit_capacity(
            &devices([
                host(0, 1_000, figure),
                host(1, 1_000, Queried::Known(2_000))
            ]),
            &domains,
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::ConflictingFigures {
                first_device: DeviceId(0),
                first_bytes: 1_000,
                second_device: DeviceId(1),
                second_bytes: 2_000,
            },
        })
    );
    assert_eq!(
        admit_capacity(
            &devices([
                host(0, 1_000, Queried::Known(2_000)),
                host(1, 1_000, figure)
            ]),
            &domains,
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host,
            reason: CapacityUnknown::ConflictingFigures {
                first_device: DeviceId(0),
                first_bytes: 2_000,
                second_device: DeviceId(1),
                second_bytes: 1_000,
            },
        })
    );
}

/// POOT-1690 (R6): every entry is checked, and `UnknownCapacity` distinguishes a `Local` domain whose
/// device is absent (`UnknownDevice`), whose device actually allocates from another domain (`WrongDomain`),
/// and whose device states no budget (`MissingFigure`).
///
/// Mutations, each red: collapse `UnknownDevice`, `WrongDomain` and `MissingFigure`; skip a domain
/// `capacity` cannot size; or skip a device with no entry in `addressed`.
#[test]
fn a_memory_or_a_device_the_admission_does_not_hold_is_refused() {
    let one = devices([local(0, 1_000)]);
    let elsewhere = DomainKey::Device(DeviceId(7));
    assert_eq!(
        admit_capacity(&one, &held([(elsewhere, 1)]), &addressed([]), &on_pci([])),
        Err(AccountingError::UnknownCapacity {
            domain: elsewhere,
            reason: CapacityUnknown::UnknownDevice {
                device: DeviceId(7),
            },
        })
    );
    let in_host = devices([host(0, 1_000, Queried::Known(1_000))]);
    assert_eq!(
        admit_capacity(
            &in_host,
            &held([(DomainKey::Device(DeviceId(0)), 1)]),
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Device(DeviceId(0)),
            reason: CapacityUnknown::WrongDomain {
                device: DeviceId(0),
                actual: DomainKey::Host,
            },
        })
    );
    let unbudgeted_local = devices([(
        DeviceId(0),
        AdmittedDevice {
            domain: DomainKey::Device(DeviceId(0)),
            host_memory_bytes: Queried::Known(1_000),
            pci_address: Queried::Unknown,
            budget_bytes: None,
        },
    )]);
    assert_eq!(
        admit_capacity(
            &unbudgeted_local,
            &held([(DomainKey::Device(DeviceId(0)), 1)]),
            &addressed([]),
            &on_pci([]),
        ),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Device(DeviceId(0)),
            reason: CapacityUnknown::MissingFigure {
                device: Some(DeviceId(0)),
            },
        })
    );
    assert_eq!(
        admit_capacity(&one, &held([]), &addressed([(7, 1)]), &on_pci([])),
        Err(AccountingError::UnbudgetedDevice {
            device: DeviceId(7)
        })
    );
}

/// The staging buffers two `Local` devices copy through live in the host's memory, which their topologies size:
/// a `Host` entry between them is held against that figure, not against either device's budget.
#[test]
fn host_staging_between_local_devices_is_held_against_the_host_memory() {
    let pair = devices([local(0, 10), local(1, 10)]);
    let hold = |state| held([(DomainKey::Host, state)]);
    assert_eq!(
        admit_capacity(&pair, &hold(1_000), &addressed([]), &on_pci([])),
        Ok(())
    );
    assert_eq!(
        admit_capacity(&pair, &hold(1_001), &addressed([]), &on_pci([])),
        over(DomainKey::Host, 1_001, 1_000)
    );
}

/// POOT-1690 (R2): two handles opened on one physical PCI GPU (`ROCm` at `1_120` and `Vulkan` at `720` on a
/// `1_240`-byte `Host` RAM, or two APIs on one `Local` discrete GPU) share one physical GPU pool bounded by the
/// largest budget among the handles at that [`PciAddress`].
///
/// Mutations, each red: skip the `on_pci` check (1_121 on `Host` and 1_001 on `Local` admit); sum the budgets at
/// `pci` instead of taking their `max` (1_121 admits against 1_840); take `min` instead of `max` (1_120 refuses
/// against 720); report a pool total past `u64::MAX` with the first handle's domain and no `pci`, so the message
/// names a handle's memory instead of the physical device.
#[test]
fn two_handles_on_one_pci_device_share_its_pool_ceiling() {
    let igpu = PciAddress {
        domain: 0,
        bus: 0xc6,
        device: 0,
        function: 0,
    };
    let host_ram = Queried::Known(1_240);
    let rocm_and_vulkan = devices([
        (
            DeviceId(0),
            AdmittedDevice {
                domain: DomainKey::Host,
                host_memory_bytes: host_ram,
                pci_address: Queried::Known(igpu),
                budget_bytes: Some(1_120),
            },
        ),
        (
            DeviceId(1),
            AdmittedDevice {
                domain: DomainKey::Host,
                host_memory_bytes: host_ram,
                pci_address: Queried::Known(igpu),
                budget_bytes: Some(720),
            },
        ),
    ]);
    assert_eq!(
        admit_capacity(
            &rocm_and_vulkan,
            &held([(DomainKey::Host, 1_120)]),
            &addressed([(0, 560), (1, 560)]),
            &on_pci([(igpu, 1_120)]),
        ),
        Ok(())
    );
    assert_eq!(
        admit_capacity(
            &rocm_and_vulkan,
            &held([(DomainKey::Host, 1_121)]),
            &addressed([(0, 561), (1, 560)]),
            &on_pci([(igpu, 1_121)]),
        ),
        Err(AccountingError::SharedDeviceCapacityExceeded {
            pci: igpu,
            required: 1_121,
            usable: 1_120,
        })
    );
    assert_eq!(
        admit_capacity(
            &devices([]),
            &held([]),
            &addressed([]),
            &on_pci([(igpu, 1)]),
        ),
        Err(AccountingError::UnbudgetedSharedDevice { pci: igpu })
    );
    let overflow = ByteCategories {
        state: u64::MAX,
        reserve: 1,
        ..Default::default()
    };
    let refused = admit_capacity(
        &rocm_and_vulkan,
        &held([(DomainKey::Host, 1)]),
        &addressed([]),
        &BTreeMap::from([(igpu, overflow)]),
    );
    let Err(error) = refused else {
        panic!("a pool total past u64::MAX is refused");
    };
    assert_eq!(
        error,
        AccountingError::Overflow {
            domain: DomainKey::Host,
            pci: Some(igpu),
        }
    );
    assert_eq!(
        error.to_string(),
        format!("the bytes held at physical device {igpu} overflowed u64")
    );
}
