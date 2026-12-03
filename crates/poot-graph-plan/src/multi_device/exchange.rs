//! How two devices exchange state rows (ADR-0118 decision 3): one allocation both address, or one home each
//! and a staged copy over a typed route; and what each costs.
//!
//! The answer is read from the two devices' [`MemoryTopology`]s, plus the one fact the target set states about
//! the pair: whether they copy values to one another ([`TargetSet::peers`]). Nothing comes from a backend or
//! product name. A cost nobody measured is unknown, never free.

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
        /// What one exchange through the allocation costs, and how it orders the reader after the writer.
        cost: SharedCost,
    },
    /// Each device has its own allocation, and rows are copied from one to the other.
    Staged {
        /// The way the bytes travel.
        route: Route,
        /// What the way costs.
        cost: RouteCost,
    },
}

/// How the reader of a shared allocation is ordered after its writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderOrdering {
    /// A device event of the one runtime both devices belong to: no host round trip.
    DeviceEvent,
    /// The devices share no event: the host waits for the writer to complete before it submits the reader.
    HostWait,
}

/// What one exchange through a shared allocation costs, a writer's step to a reader's: no byte moves, but the
/// writer publishes, the reader acquires, and the reader is ordered after the writer ([`ReaderOrdering`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedCost {
    writer_visibility_ns: Queried<u64>,
    reader_visibility_ns: Queried<u64>,
    ordering: ReaderOrdering,
    /// What the ordering costs: under a host wait, the writer's completion wait; under a device event, unknown,
    /// since no device measures what recording and waiting an event costs it.
    ordering_ns: Queried<u64>,
}

impl SharedCost {
    /// How the reader is ordered after the writer.
    pub fn ordering(&self) -> ReaderOrdering {
        self.ordering
    }

    /// The seconds the exchange takes: the writer's and the reader's visibility, and the ordering of the reader
    /// after the writer.
    ///
    /// # Errors
    ///
    /// [`UnknownCost`] naming the first of those nobody measured.
    pub fn seconds(&self) -> Result<f64, UnknownCost> {
        let known = |cost: Queried<u64>, term| cost.known().ok_or(term);
        let writer = known(self.writer_visibility_ns, UnknownCost::WriterVisibility)?;
        let reader = known(self.reader_visibility_ns, UnknownCost::ReaderVisibility)?;
        let term = match self.ordering {
            ReaderOrdering::HostWait => UnknownCost::Wait,
            ReaderOrdering::DeviceEvent => UnknownCost::Event,
        };
        let ordering = known(self.ordering_ns, term)?;
        Ok((writer as f64 + reader as f64 + ordering as f64) * 1e-9)
    }
}

/// The way a staged copy travels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// A device-to-device copy between two devices that copy to one another.
    Peer,
    /// Through host memory: the writer's device to the host, the host to the reader's device.
    HostStaged,
}

/// The cost of one route: its hops, one entry per hop in the order the bytes take them, and the wait for the
/// producer where the host orders the copy ([`Route::HostStaged`]: it cannot start the first hop before the
/// producer completed). A peer route's one hop is unmeasured, the events that order it included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteCost {
    hops: Vec<Queried<LinkCost>>,
    /// The host's wait for the producer; `None` on a peer route, which device events order within its
    /// unmeasured hop.
    wait_ns: Option<Queried<u64>>,
}

/// An exchange has a term nobody measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UnknownCost {
    /// A hop of the route.
    #[error("hop {0} of the route has no measured cost")]
    Hop(usize),
    /// The writer's publish.
    #[error("the writer's visibility cost is not measured")]
    WriterVisibility,
    /// The reader's acquire.
    #[error("the reader's visibility cost is not measured")]
    ReaderVisibility,
    /// The host's wait for the writer to complete.
    #[error("the host's wait for the writer's completion is not measured")]
    Wait,
    /// The device event that orders the reader after the writer.
    #[error("the device event ordering the reader after the writer is not measured")]
    Event,
}

impl RouteCost {
    /// What each hop costs, in route order.
    pub fn hops(&self) -> &[Queried<LinkCost>] {
        &self.hops
    }

    /// The seconds moving `bytes` takes: over every hop, its latency plus `bytes` over its bandwidth, plus the
    /// host's wait for the producer where it waits.
    ///
    /// # Errors
    ///
    /// [`UnknownCost`] naming the first hop, or the wait, nobody measured.
    pub fn seconds(&self, bytes: u64) -> Result<f64, UnknownCost> {
        let wait = match self.wait_ns {
            Some(wait) => wait.known().ok_or(UnknownCost::Wait)? as f64 * 1e-9,
            None => 0.0,
        };
        self.hops
            .iter()
            .enumerate()
            .try_fold(wait, |total, (hop, cost)| {
                let link = cost.known().ok_or(UnknownCost::Hop(hop))?;
                Ok(total
                    + link.latency_ns as f64 * 1e-9
                    + bytes as f64 / link.bytes_per_second.get() as f64)
            })
    }
}

/// The exchange of what device `writer` of `targets` writes with device `reader`: shared where their
/// topologies allow one allocation, else a staged copy. `None` when they are one device, or the set states no
/// topology for one of them.
pub fn state_exchange(
    targets: &TargetSet,
    writer: DeviceId,
    reader: DeviceId,
) -> Option<StateExchange> {
    if writer == reader {
        return None;
    }
    let (from, to) = (targets.topology(writer)?, targets.topology(reader)?);
    Some(match sharing(&[(writer, from), (reader, to)]) {
        Some((exporter, mechanism)) => StateExchange::Shared {
            mechanism,
            exporter,
            cost: shared_cost(targets, writer, reader),
        },
        None => {
            let (route, cost) = staged_route(targets, writer, reader);
            StateExchange::Staged { route, cost }
        }
    })
}

/// How device `reader` of `targets` is ordered after `writer`, and what it costs to read what `writer` wrote to
/// an allocation both reach. A set of several devices states each one's topology.
pub(crate) fn shared_cost(targets: &TargetSet, writer: DeviceId, reader: DeviceId) -> SharedCost {
    let (from, to) = (stated(targets, writer), stated(targets, reader));
    let (ordering, ordering_ns) = if targets.peers(writer, reader) {
        (ReaderOrdering::DeviceEvent, Queried::Unknown)
    } else {
        (ReaderOrdering::HostWait, from.completion_wait_ns)
    };
    SharedCost {
        writer_visibility_ns: from.visibility_ns,
        reader_visibility_ns: to.visibility_ns,
        ordering,
        ordering_ns,
    }
}

/// The topology `targets` states for `device`, one of its several.
fn stated(targets: &TargetSet, device: DeviceId) -> MemoryTopology {
    targets
        .topology(device)
        .expect("a set of several devices states each topology")
}

/// The route and cost of a copy from device `from` to device `to` of `targets`: their peer copy where the
/// two are peers (its cost is not measured), else through host memory at each side's staging cost after the
/// host's wait for `from`.
pub(crate) fn staged_route(
    targets: &TargetSet,
    from: DeviceId,
    to: DeviceId,
) -> (Route, RouteCost) {
    if targets.peers(from, to) {
        let cost = RouteCost {
            hops: vec![Queried::Unknown],
            wait_ns: None,
        };
        (Route::Peer, cost)
    } else {
        let cost = RouteCost {
            hops: vec![stated(targets, from).staging, stated(targets, to).staging],
            wait_ns: Some(stated(targets, from).completion_wait_ns),
        };
        (Route::HostStaged, cost)
    }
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
