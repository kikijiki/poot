//! The host's memory as the kernel accounts it (`/proc/meminfo`), and the memory topology every runtime
//! reports over it.

use poot_target::{MemoryDomain, MemoryTopology, Queried};

/// The `field` of a `/proc/meminfo` text (`"MemTotal"`, `"MemAvailable"`), in bytes; `None` where the text
/// has no such field in kibibytes.
pub fn meminfo_bytes(meminfo: &str, field: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
}

/// The size of the host's memory a `/proc/meminfo` text states: `MemTotal`, the RAM the kernel manages, which
/// leaves out what the firmware carved away from it. A text that states none leaves the size unknown.
fn total_of(meminfo: &str) -> Queried<u64> {
    meminfo_bytes(meminfo, "MemTotal").map_or(Queried::Unknown, Queried::Known)
}

/// The memory topology a runtime reports for a device in `domain`: no share mechanism and no measured staging
/// cost until POOT-1279 and POOT-1280, on a host of the memory this machine has. Every runtime builds its
/// topology here, so the `Host` devices of one machine state one figure.
pub fn memory_topology(domain: MemoryDomain) -> MemoryTopology {
    let total = std::fs::read_to_string("/proc/meminfo")
        .map_or(Queried::Unknown, |meminfo| total_of(&meminfo));
    MemoryTopology::unmeasured(domain).on_host_of(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       130000000 kB\nMemFree:         1000 kB\nMemAvailable:   117440512 kB\nBuffers: 1 kB\n";

    #[test]
    fn a_meminfo_field_is_read_in_bytes() {
        assert_eq!(
            meminfo_bytes(MEMINFO, "MemAvailable"),
            Some(117_440_512 * 1024)
        );
        assert_eq!(total_of(MEMINFO), Queried::Known(130_000_000 * 1024));
    }

    #[test]
    fn a_meminfo_without_a_readable_field_states_nothing() {
        assert_eq!(meminfo_bytes("MemTotal: 1 kB\n", "MemAvailable"), None);
        assert_eq!(
            meminfo_bytes("MemAvailable: lots kB\n", "MemAvailable"),
            None
        );
        assert_eq!(meminfo_bytes("MemAvailable: 12\n", "MemAvailable"), None);
        assert_eq!(meminfo_bytes("MemTotalHuge: 12 kB\n", "MemTotal"), None);
        assert_eq!(total_of("MemFree: 12 kB\n"), Queried::Unknown);
    }

    /// The topology of this machine states its memory: more than the process itself holds resident.
    ///
    /// Mutation: leave `on_host_of` out of `memory_topology`; the size is unknown.
    #[test]
    fn a_runtime_topology_states_the_memory_of_this_host() {
        let topology = memory_topology(MemoryDomain::Local);
        assert_eq!(topology.domain, MemoryDomain::Local);
        let Queried::Known(total) = topology.host_memory_bytes else {
            panic!("Linux reports MemTotal");
        };
        let status = std::fs::read_to_string("/proc/self/status").expect("a process status");
        let resident = meminfo_bytes(&status, "VmRSS").expect("a resident size");
        assert!(total > resident, "{total} <= {resident}");
    }
}
