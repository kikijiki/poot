//! A device's memory topology (POOT-1273, ADR-0118 decision 2): which memory it allocates from, how that
//! memory can be shared with another device, and what moving bytes across costs. The runtime states it from
//! what its API reports about the memory it allocates from, never from a backend or product name; the
//! residency planner reads it as data to decide which devices share bytes and which need a staging copy.
//!
//! A runtime that can share memory measures its links as its device opens ([`LinkCalibration`]); any other
//! declares [`ShareMechanisms::NONE`] and leaves every cost [`Queried::Unknown`] (POOT-1280). Every runtime
//! states the size of the host's memory, which admission holds the `Host` domain against.

use std::num::NonZeroU64;

use crate::Queried;

/// Where a device's memory lives relative to the host's RAM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryDomain {
    /// The device allocates from memory the host and every other `Host` device address too (an APU's RAM, an
    /// NPU on the same package): a byte one `Host` device wrote is in memory the next one reads.
    Host,
    /// The device allocates from memory only it addresses directly (a discrete GPU's VRAM): a byte reaches
    /// another device only through a staging copy.
    Local,
}

/// A way one device's allocation is handed to another without a copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShareMechanism {
    /// A dma-buf file descriptor.
    DmaBuf,
}

/// The mechanisms a device offers for sharing its memory: those it can hand out (`export`) and those it can
/// accept (`import`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShareMechanisms {
    /// Mechanisms the device can export an allocation through.
    pub export: &'static [ShareMechanism],
    /// Mechanisms the device can import an allocation through.
    pub import: &'static [ShareMechanism],
}

impl ShareMechanisms {
    /// No mechanism.
    pub const NONE: Self = Self {
        export: &[],
        import: &[],
    };
}

/// What moving bytes between two memories costs: a fixed latency per transfer and a sustained rate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LinkCost {
    /// Time to start one transfer, in nanoseconds.
    pub latency_ns: u64,
    /// Sustained transfer rate, in bytes per second. A link that moves nothing has no cost, so it is never zero.
    pub bytes_per_second: NonZeroU64,
}

/// What a calibration at a device's open measured of what its memory costs to use with another device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LinkCalibration {
    /// What staging a copy through host memory costs, one hop.
    pub staging: LinkCost,
    /// What a recording that binds shared memory pays for its publish and acquire, in nanoseconds;
    /// [`Queried::Unknown`] for a device that shares no memory.
    pub visibility_ns: Queried<u64>,
    /// What the host pays, beyond the work itself, to learn that the device completed it, in nanoseconds.
    pub completion_wait_ns: u64,
}

/// A device's memory topology: the domain it allocates from, how it shares memory and what moving or sharing
/// bytes costs. No `Default`: a runtime states each field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemoryTopology {
    /// Where the device's memory lives.
    pub domain: MemoryDomain,
    /// How the device shares its memory without a copy.
    pub share: ShareMechanisms,
    /// What staging a copy through host memory costs; [`Queried::Unknown`] until measured.
    pub staging: Queried<LinkCost>,
    /// What one recording that binds a shared allocation pays so that its writes reach the other devices of
    /// the memory and theirs reach it: what the device's publish and acquire add, in nanoseconds, zero where
    /// they record nothing. [`Queried::Unknown`] until measured, never free.
    pub visibility_ns: Queried<u64>,
    /// What the host pays, beyond the work itself, to learn that the device completed it, in nanoseconds: the
    /// time from submitting work that does nothing to observing it done. A device of another runtime is
    /// ordered after this one by that wait. [`Queried::Unknown`] until measured, never free.
    pub completion_wait_ns: Queried<u64>,
    /// The size in bytes of the memory of the host the device is attached to, as the host reports it. It is the
    /// capacity of the one memory every [`MemoryDomain::Host`] device allocates from, and the memory a `Local`
    /// device's staging buffers live in. It is a size, not a limit on what any one device may allocate: that is
    /// the device's own memory budget. [`Queried::Unknown`] is never an unlimited memory.
    pub host_memory_bytes: Queried<u64>,
}

impl MemoryTopology {
    /// A device in `domain` that shares no memory and of whose memory nothing was measured: no cost and no
    /// host memory size. A runtime states what it measured over it.
    pub const fn unmeasured(domain: MemoryDomain) -> Self {
        Self {
            domain,
            share: ShareMechanisms::NONE,
            staging: Queried::Unknown,
            visibility_ns: Queried::Unknown,
            completion_wait_ns: Queried::Unknown,
            host_memory_bytes: Queried::Unknown,
        }
    }

    /// This topology with the costs `measured`.
    #[must_use]
    pub const fn calibrated(mut self, measured: LinkCalibration) -> Self {
        self.staging = Queried::Known(measured.staging);
        self.visibility_ns = measured.visibility_ns;
        self.completion_wait_ns = Queried::Known(measured.completion_wait_ns);
        self
    }

    /// This topology on a host of `bytes` of memory.
    #[must_use]
    pub const fn on_host_of(mut self, bytes: Queried<u64>) -> Self {
        self.host_memory_bytes = bytes;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unmeasured_topology_shares_nothing_and_knows_no_cost() {
        let topology = MemoryTopology::unmeasured(MemoryDomain::Local);
        assert_eq!(topology.domain, MemoryDomain::Local);
        assert_eq!(topology.share, ShareMechanisms::NONE);
        assert_eq!(topology.staging, Queried::Unknown);
        assert_eq!(topology.visibility_ns, Queried::Unknown);
        assert_eq!(topology.completion_wait_ns, Queried::Unknown);
        assert_eq!(topology.host_memory_bytes, Queried::Unknown);
    }
}
