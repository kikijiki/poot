//! How two devices exchange state rows (ADR-0118 decision 3): one allocation both address, or one home each
//! and a staged copy over a typed route.
//!
//! The answer is read from the two devices' [`MemoryTopology`]s, plus the one fact the target set states about
//! the pair: whether they copy values to one another ([`TargetSet::peers`]). Nothing comes from a backend or
//! product name.

use poot_target::{LinkCost, MemoryDomain, MemoryTopology, Queried, ShareMechanism};

use crate::multi_device::topology::DeviceId;
use crate::staged::TargetSet;

/// How the state rows one device writes reach another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateExchange {
    /// One allocation both devices address. No bytes move.
    Shared {
        /// The mechanism the allocation is handed over through.
        mechanism: ShareMechanism,
        /// The device that allocates and exports; the other one imports.
        exporter: DeviceId,
        /// How the reader is ordered after the writer.
        ordering: ReaderOrdering,
    },
    /// Each device has its own allocation, and rows are copied from one to the other.
    Staged {
        /// The way the bytes travel.
        route: Route,
        /// What each hop of the way costs.
        cost: RouteCost,
    },
}

/// How the reader of a shared allocation is ordered after its writer. Neither is free: no device reports yet
/// what its event or its completion wait costs (POOT-1279, POOT-1280), so a shared exchange has no cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderOrdering {
    /// A device event of the one runtime both devices belong to: no host round trip.
    DeviceEvent,
    /// The devices share no event: the host waits for the writer to complete before it submits the reader.
    HostWait,
}

/// The way a staged copy travels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// A device-to-device copy between two devices that copy to one another.
    Peer,
    /// Through host memory: the writer's device to the host, the host to the reader's device.
    HostStaged,
}

/// The cost of one route's hops, one entry per hop in the order the bytes take them. A hop nobody measured is
/// [`Queried::Unknown`], never free.
///
/// The hops are not all a [`Route::HostStaged`] copy costs: the host also waits for the producer to complete
/// before it can start the first hop (design note `npu-prefill-handoff-1267`, section 5.5). No device reports
/// what that wait costs yet (POOT-1279, POOT-1280), so [`Self::seconds`] counts the hops only, and a policy
/// that adds it up counts the wait as free unless it adds the wait itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteCost {
    hops: Vec<Queried<LinkCost>>,
}

/// A route has a hop whose cost nobody measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("hop {hop} of the route has no measured cost")]
pub struct UnknownCost {
    /// The unmeasured hop's position in the route.
    pub hop: usize,
}

impl RouteCost {
    /// What each hop costs, in route order.
    pub fn hops(&self) -> &[Queried<LinkCost>] {
        &self.hops
    }

    /// The seconds moving `bytes` takes: over every hop, its latency plus `bytes` over its bandwidth.
    ///
    /// # Errors
    ///
    /// [`UnknownCost`] naming the first hop with no measured cost.
    pub fn seconds(&self, bytes: u64) -> Result<f64, UnknownCost> {
        self.hops
            .iter()
            .enumerate()
            .map(|(hop, cost)| {
                let link = cost.known().ok_or(UnknownCost { hop })?;
                Ok(link.latency_ns as f64 * 1e-9
                    + bytes as f64 / link.bytes_per_second.get() as f64)
            })
            .sum()
    }
}

/// The exchange between devices `a` and `b` of `targets`: shared where their topologies allow one
/// allocation, else a staged copy. `None` when `a` and `b` are one device, or the set states no topology for
/// one of them.
pub fn state_exchange(targets: &TargetSet, a: DeviceId, b: DeviceId) -> Option<StateExchange> {
    if a == b {
        return None;
    }
    let (first, second) = (targets.topology(a)?, targets.topology(b)?);
    Some(match sharing(&[(a, first), (b, second)]) {
        Some((exporter, mechanism)) => StateExchange::Shared {
            mechanism,
            exporter,
            ordering: if targets.peers(a, b) {
                ReaderOrdering::DeviceEvent
            } else {
                ReaderOrdering::HostWait
            },
        },
        None => {
            let (route, cost) = staged_route(targets, a, b);
            StateExchange::Staged { route, cost }
        }
    })
}

/// The route and cost of a copy from device `from` to device `to` of `targets`: their peer copy where the
/// two are peers (its cost is not measured), else through host memory at each side's staging cost. A set
/// of several devices states each one's topology, and only such a set has two devices to copy between.
pub(crate) fn staged_route(
    targets: &TargetSet,
    from: DeviceId,
    to: DeviceId,
) -> (Route, RouteCost) {
    let staging = |device| {
        targets
            .topology(device)
            .expect("a set of several devices states each topology")
            .staging
    };
    let (route, hops) = if targets.peers(from, to) {
        (Route::Peer, vec![Queried::Unknown])
    } else {
        (Route::HostStaged, vec![staging(from), staging(to)])
    };
    (route, RouteCost { hops })
}

/// Which of two or more `members` exports one allocation they all address, and through what: all of them
/// allocate from the host's memory, and every one but the exporter imports the mechanism. Of the devices that
/// can export to all the others, the lowest id; of its mechanisms they all import, the first it lists.
pub(crate) fn sharing(
    members: &[(DeviceId, MemoryTopology)],
) -> Option<(DeviceId, ShareMechanism)> {
    if members
        .iter()
        .any(|(_, memory)| memory.domain != MemoryDomain::Host)
    {
        return None;
    }
    let mut exporters = members.to_vec();
    exporters.sort_by_key(|&(device, _)| device);
    exporters.iter().find_map(|&(exporter, memory)| {
        let reaches_all = |mechanism: &ShareMechanism| {
            members.iter().all(|&(device, member)| {
                device == exporter || member.share.import.contains(mechanism)
            })
        };
        let mut mechanisms = memory.share.export.iter().copied();
        mechanisms
            .find(reaches_all)
            .map(|mechanism| (exporter, mechanism))
    })
}
