//! POOT-1274: how two devices exchange state rows (SC-001) and what a staged route costs.

use poot_target::{MemoryDomain, Queried, ShareMechanism};

use super::fixtures::{DMA_BUF, exporter, importer, link, memory, plain, set, unshared};
use crate::multi_device::exchange::{
    ReaderOrdering, Route, StateExchange, UnknownCost, state_exchange,
};
use crate::multi_device::topology::DeviceId;

const A: DeviceId = DeviceId(0);
const B: DeviceId = DeviceId(1);

/// The route and hops of a staged exchange.
fn staged(exchange: Option<StateExchange>) -> (Route, Vec<Queried<poot_target::LinkCost>>) {
    match exchange {
        Some(StateExchange::Staged { route, cost }) => (route, cost.hops().to_vec()),
        other => panic!("expected a staged exchange, got {other:?}"),
    }
}

/// SC-001: two `Host` devices where one exports the dma-buf the other imports share it, whichever way
/// the pair is asked about. The exporter is the device that cannot import, here the second one, and devices of
/// no common runtime order the reader by a host wait; devices that copy to one another, by a device event.
/// Where both directions work the lower device id exports.
///
/// Mutation: make `sharing` try only the lowest id as exporter; device 0 exports nothing and the pair is
/// staged.
#[test]
fn an_exporter_and_an_importer_of_one_host_memory_share_an_allocation() {
    let targets = set(&[(plain(), importer()), (plain(), exporter())]);
    for (first, second) in [(A, B), (B, A)] {
        assert!(
            matches!(
                state_exchange(&targets, first, second),
                Some(StateExchange::Shared {
                    mechanism: ShareMechanism::DmaBuf,
                    exporter: B,
                    cost,
                }) if cost.ordering() == ReaderOrdering::HostWait
            ),
            "{first:?} to {second:?}"
        );
    }
    assert!(matches!(
        state_exchange(&targets.with_peer_group(&[A, B]), A, B),
        Some(StateExchange::Shared { cost, .. }) if cost.ordering() == ReaderOrdering::DeviceEvent
    ));
    let both = memory(MemoryDomain::Host, DMA_BUF, DMA_BUF);
    let targets = set(&[(plain(), both), (plain(), both)]);
    assert!(matches!(
        state_exchange(&targets, B, A),
        Some(StateExchange::Shared { exporter: A, .. })
    ));
}

/// SC-001: two `Host` devices with no common mechanism are staged through the host, one hop per side at that
/// side's staging cost; the device that exports offers a mechanism the other does not import.
///
/// Mutation: drop the export/import intersection check in `sharing` (take the exporter's first mechanism); the
/// pair comes back `Shared`.
#[test]
fn host_devices_with_no_common_mechanism_are_staged_over_two_hops() {
    let mut from = memory(MemoryDomain::Host, DMA_BUF, &[]);
    let mut to = memory(MemoryDomain::Host, &[], &[]);
    (from.staging, to.staging) = (link(10, 1_000), link(20, 2_000));
    let targets = set(&[(plain(), from), (plain(), to)]);
    assert_eq!(
        staged(state_exchange(&targets, A, B)),
        (Route::HostStaged, vec![from.staging, to.staging])
    );
    assert_eq!(
        staged(state_exchange(&targets, B, A)),
        (Route::HostStaged, vec![to.staging, from.staging])
    );
}

/// SC-001: a `Host` and a `Local` device are staged through the host even when their mechanisms match: they
/// allocate from different memories. Devices that copy to one another stage over their peer copy instead,
/// whose cost nobody measured.
///
/// Mutation: drop the domain test in `sharing`; the pair comes back `Shared`.
#[test]
fn a_host_and_a_local_device_are_staged() {
    let local = memory(MemoryDomain::Local, DMA_BUF, DMA_BUF);
    let targets = set(&[(plain(), exporter()), (plain(), local)]);
    assert_eq!(
        staged(state_exchange(&targets, A, B)),
        (Route::HostStaged, vec![Queried::Unknown, Queried::Unknown])
    );
    let targets = set(&[(plain(), local), (plain(), local)]);
    assert_eq!(staged(state_exchange(&targets, A, B)).0, Route::HostStaged);
    assert_eq!(
        staged(state_exchange(&targets.with_peer_group(&[A, B]), A, B)),
        (Route::Peer, vec![Queried::Unknown])
    );
}

/// A device exchanges nothing with itself, and a device the set does not hold exchanges with nothing.
#[test]
fn one_device_and_an_unknown_device_have_no_exchange() {
    let targets = set(&[(plain(), unshared()), (plain(), unshared())]);
    assert_eq!(state_exchange(&targets, A, A), None);
    assert_eq!(state_exchange(&targets, A, DeviceId(7)), None);
}

/// SC-005: a route's seconds are the sum over its hops of latency plus bytes over bandwidth, plus the host's
/// wait for the producer where it orders the copy; a hop or a wait nobody measured makes the cost unknown,
/// never free.
///
/// Mutations, each red: count an unknown hop as 0 seconds in `RouteCost::seconds`; leave the producer's wait
/// out of `staged_route`'s host cost; count an unknown wait as 0 seconds.
#[test]
fn a_route_costs_the_sum_of_its_hops_and_an_unknown_hop_costs_unknown() {
    let (mut from, mut to) = (unshared(), unshared());
    (from.staging, to.staging) = (link(1_000, 1_000_000), link(3_000, 4_000_000));
    from.completion_wait_ns = Queried::Known(5_000);
    to.completion_wait_ns = Queried::Known(7_000_000);
    let cost = |from, to| match state_exchange(&set(&[(plain(), from), (plain(), to)]), A, B) {
        Some(StateExchange::Staged { cost, .. }) => cost,
        other => panic!("expected a staged exchange, got {other:?}"),
    };
    let seconds = cost(from, to)
        .seconds(2_000_000)
        .expect("both hops and the wait measured");
    let expected = 5e-6 + (1e-6 + 2.0) + (3e-6 + 0.5);
    assert!(
        (seconds - expected).abs() < 1e-12,
        "{seconds} != {expected}"
    );

    to.staging = Queried::Unknown;
    assert_eq!(cost(from, to).seconds(2_000_000), Err(UnknownCost::Hop(1)));
    from.completion_wait_ns = Queried::Unknown;
    assert_eq!(cost(from, to).seconds(2_000_000), Err(UnknownCost::Wait));
}

/// A shared exchange moves no byte and still costs: the writer's visibility, the reader's, and the ordering of
/// the reader after the writer, each as its own device measured it: between devices that share no event the
/// host's wait for the writer; between devices that copy to one another a device event, which no device
/// measures. A term nobody measured is unknown, never free.
///
/// Mutations, each red: leave the host's wait out of `shared_cost`; take the reader's wait for the writer's;
/// count the unmeasured device event as free (`Queried::Known(0)` under `DeviceEvent`); count an unknown term
/// as 0 in `SharedCost::seconds`.
#[test]
fn a_shared_exchange_costs_both_visibilities_and_the_hosts_wait_for_the_writer() {
    let (mut from, mut to) = (exporter(), importer());
    (from.visibility_ns, from.completion_wait_ns) = (Queried::Known(100), Queried::Known(20_000));
    (to.visibility_ns, to.completion_wait_ns) = (Queried::Known(3_000), Queried::Known(400_000));
    let seconds = |from, to, writer, reader, peers: bool| {
        let targets = set(&[(plain(), from), (plain(), to)]);
        let targets = if peers {
            targets.with_peer_group(&[A, B])
        } else {
            targets
        };
        match state_exchange(&targets, writer, reader) {
            Some(StateExchange::Shared { cost, .. }) => cost.seconds(),
            other => panic!("expected a shared exchange, got {other:?}"),
        }
    };
    let near = |got: Result<f64, UnknownCost>, want: f64| {
        let got = got.expect("every term measured");
        assert!((got - want).abs() < 1e-15, "{got} != {want}");
    };
    near(
        seconds(from, to, A, B, false),
        100e-9 + 3_000e-9 + 20_000e-9,
    );
    near(
        seconds(from, to, B, A, false),
        100e-9 + 3_000e-9 + 400_000e-9,
    );
    assert_eq!(seconds(from, to, A, B, true), Err(UnknownCost::Event));
    let unmeasured = |change: fn(&mut poot_target::MemoryTopology)| {
        let mut writer = from;
        change(&mut writer);
        seconds(writer, to, A, B, false)
    };
    assert_eq!(
        unmeasured(|writer| writer.visibility_ns = Queried::Unknown),
        Err(UnknownCost::WriterVisibility)
    );
    assert_eq!(
        unmeasured(|writer| writer.completion_wait_ns = Queried::Unknown),
        Err(UnknownCost::Wait)
    );
    let mut reader = to;
    reader.visibility_ns = Queried::Unknown;
    assert_eq!(
        seconds(from, reader, A, B, false),
        Err(UnknownCost::ReaderVisibility)
    );
}
