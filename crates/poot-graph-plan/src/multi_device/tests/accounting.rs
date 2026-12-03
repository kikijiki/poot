//! Card 360 acceptance table row "Per-device capacity" (N=3, deficient device in the middle position), per
//! memory domain (POOT-1274), and what a domain's capacity is.
//!
//! Mutation that must fail: replace the weakest-domain gate with aggregate capacity. N=2 cannot rule out
//! an implementation that only checks the first or last domain; a middle-position failure rules that out.

use std::collections::BTreeMap;

use poot_target::Queried;

use crate::multi_device::accounting::{
    AccountingError, AdmittedDevice, ByteCategories, admit_capacity,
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
        budget_bytes: Some(budget_bytes),
    };
    (DeviceId(id), admitted)
}

/// Device `id` of the host's memory, which it says holds `memory` bytes, budgeted at `budget_bytes`.
fn host(id: u32, budget_bytes: u64, memory: Queried<u64>) -> (DeviceId, AdmittedDevice) {
    let admitted = AdmittedDevice {
        domain: DomainKey::Host,
        host_memory_bytes: memory,
        budget_bytes: Some(budget_bytes),
    };
    (DeviceId(id), admitted)
}

/// A device that only records, which says the host's memory holds `memory` bytes.
fn recorder(id: u32, memory: Queried<u64>) -> (DeviceId, AdmittedDevice) {
    let admitted = AdmittedDevice {
        domain: DomainKey::Host,
        host_memory_bytes: memory,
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
    assert_eq!(admit_capacity(&recorders, &staging, &addressed([])), Ok(()));
    assert_eq!(
        admit_capacity(
            &recorders,
            &held([(DomainKey::Host, 1_001)]),
            &addressed([])
        ),
        Err(AccountingError::CapacityExceeded {
            domain: DomainKey::Host,
            required: 1_001,
            capacity: 1_000,
        })
    );
    let unknown = devices([recorder(0, Queried::Unknown)]);
    assert_eq!(
        admit_capacity(&unknown, &staging, &addressed([])),
        Err(AccountingError::UnknownCapacity {
            domain: DomainKey::Host
        })
    );
    assert_eq!(
        admit_capacity(&recorders, &staging, &addressed([(0, 1)])),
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
        admit_capacity(&three, &domains, &reached),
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
    assert_eq!(admit_capacity(&pair, &hold(1_000), &reached), Ok(()));
    assert_eq!(
        admit_capacity(&pair, &hold(1_001), &reached),
        over(DomainKey::Host, 1_001, 1_000)
    );
    assert_eq!(
        admit_capacity(&pair, &hold(900), &addressed([(0, 900), (1, 101)])),
        Err(AccountingError::DeviceCapacityExceeded {
            device: DeviceId(1),
            required: 101,
            usable: 100,
        })
    );
}

/// A host memory no figure sizes, or two figures size differently, has no known capacity, whatever the budgets:
/// the refusal comes even for a domain holding one byte.
///
/// Mutation: read an unknown figure as unlimited, or take the first device's figure for all; the corresponding
/// call is admitted.
#[test]
fn a_host_memory_of_unknown_size_is_refused() {
    let unknown = Err(AccountingError::UnknownCapacity {
        domain: DomainKey::Host,
    });
    let figure = Queried::Known(1_000);
    for second in [Queried::Unknown, Queried::Known(2_000)] {
        for pair in [
            devices([host(0, 1_000, figure), host(1, 1_000, second)]),
            devices([host(0, 1_000, second), host(1, 1_000, figure)]),
        ] {
            let domains = held([(DomainKey::Host, 1)]);
            assert_eq!(admit_capacity(&pair, &domains, &addressed([])), unknown);
        }
    }
}

/// Every entry is checked: bytes in a memory no device of the admission has, and bytes a device without a budget
/// here addresses, are refused, never skipped.
///
/// Mutation: skip a domain `capacity` cannot size, or a device with no entry; the call is admitted.
#[test]
fn a_memory_or_a_device_the_admission_does_not_hold_is_refused() {
    let one = devices([local(0, 1_000)]);
    let elsewhere = DomainKey::Device(DeviceId(7));
    assert_eq!(
        admit_capacity(&one, &held([(elsewhere, 1)]), &addressed([])),
        Err(AccountingError::UnknownCapacity { domain: elsewhere })
    );
    assert_eq!(
        admit_capacity(&one, &held([]), &addressed([(7, 1)])),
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
    assert_eq!(admit_capacity(&pair, &hold(1_000), &addressed([])), Ok(()));
    assert_eq!(
        admit_capacity(&pair, &hold(1_001), &addressed([])),
        over(DomainKey::Host, 1_001, 1_000)
    );
}
