//! The host's memory as the kernel accounts it (`/proc/meminfo` and the process's cgroup), and the memory
//! topology every runtime reports over it.

use std::path::Path;

use poot_target::{MemoryDomain, MemoryTopology, Queried};

/// Bytes of the host's available memory kept back for the operating system, the desktop and the kernel's own
/// buffers (`8 GiB`). Admission against `MemAvailable` (a unified-memory device's free-memory bound, a
/// coordinator's host admission and the capacity planner's host budget) never plans into this floor: a load
/// that leaves the host less starves the box even when a device's own pool or context reports room.
pub const HOST_RESERVE_BYTES: u64 = 8 << 30;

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

/// What the host could still give this process now, in bytes, read when asked: `MemAvailable`, and no more
/// than the memory limits of the process's cgroup and of its ancestors leave. `None` where the kernel's
/// accounting cannot be read, which a consumer treats as unknown, never as unlimited. A cgroup v1 memory
/// limit is not read.
pub fn available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let available = meminfo_bytes(&meminfo, "MemAvailable")?;
    let membership = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    Some(available.min(cgroup_headroom(Path::new("/sys/fs/cgroup"), &membership)?))
}

/// What the cgroup v2 memory limits under `root` leave the process whose `/proc/self/cgroup` is `membership`:
/// the least, over its cgroup and every ancestor that states a limit, of the limit less what is charged and
/// cannot be reclaimed (the charge less its file pages and reclaimable slab). `u64::MAX` where no level
/// states a limit or the process is in no v2 cgroup; `None` where a level that states a limit cannot be
/// accounted.
fn cgroup_headroom(root: &Path, membership: &str) -> Option<u64> {
    let Some(path) = membership.lines().find_map(|line| line.strip_prefix("0::")) else {
        return Some(u64::MAX);
    };
    let own = root.join(path.trim().trim_start_matches('/'));
    let mut headroom = u64::MAX;
    for level in own.ancestors().take_while(|level| level.starts_with(root)) {
        // The root cgroup, and a level whose memory controller is off, have no limit file.
        let limit = match std::fs::read_to_string(level.join("memory.max")) {
            Ok(limit) => limit,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        let limit = limit.trim();
        if limit == "max" {
            continue;
        }
        let limit: u64 = limit.parse().ok()?;
        let current: u64 = std::fs::read_to_string(level.join("memory.current"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let stat = std::fs::read_to_string(level.join("memory.stat")).ok()?;
        let reclaimable = stat
            .lines()
            .filter_map(|line| line.split_once(' '))
            .filter(|(field, _)| {
                matches!(*field, "inactive_file" | "active_file" | "slab_reclaimable")
            })
            .try_fold(0u64, |sum, (_, bytes)| {
                Some(sum.saturating_add(bytes.trim().parse().ok()?))
            })?;
        headroom = headroom.min(limit.saturating_sub(current.saturating_sub(reclaimable)));
    }
    Some(headroom)
}

/// The memory topology of a device in `domain` on a host of the memory this machine has, sharing nothing and
/// with nothing measured. Every runtime builds its topology here, so the `Host` devices of one machine state
/// one figure, and a runtime that shares memory or has measured its links states that over it.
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

    /// A cgroup tree under a scratch directory: each `(path, max, current, stat)` is one level's files.
    fn cgroup_tree(name: &str, levels: &[(&str, &str, u64, &str)]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("poot-cgroup-{name}-{}", std::process::id()));
        for (path, max, current, stat) in levels {
            let level = root.join(path);
            std::fs::create_dir_all(&level).unwrap();
            std::fs::write(level.join("memory.max"), format!("{max}\n")).unwrap();
            std::fs::write(level.join("memory.current"), format!("{current}\n")).unwrap();
            std::fs::write(level.join("memory.stat"), stat).unwrap();
        }
        root
    }

    /// The headroom is the tightest level's: its limit less what is charged and not reclaimable. A level
    /// with no limit and a level with no limit file bound nothing.
    ///
    /// Mutation: read only the process's own level (`own.ancestors().take(1)`); the parent's 300 is missed
    /// and the first assertion reads 900. Mutation: leave the reclaimable pages charged; it reads 100.
    #[test]
    fn the_cgroup_headroom_is_the_tightest_ancestors() {
        let root = cgroup_tree(
            "tightest",
            &[
                (
                    "slice",
                    "1000",
                    900,
                    "anon 700\ninactive_file 150\nactive_file 40\nslab_reclaimable 10\n",
                ),
                ("slice/scope", "1000", 100, "anon 100\n"),
            ],
        );
        assert_eq!(cgroup_headroom(&root, "0::/slice/scope\n"), Some(300));
        assert_eq!(cgroup_headroom(&root, "0::/\n"), Some(u64::MAX));
        assert_eq!(cgroup_headroom(&root, "4:memory:/slice\n"), Some(u64::MAX));
        std::fs::remove_dir_all(&root).unwrap();

        let unlimited = cgroup_tree("unlimited", &[("slice", "max", 900, "anon 900\n")]);
        assert_eq!(cgroup_headroom(&unlimited, "0::/slice\n"), Some(u64::MAX));
        std::fs::remove_dir_all(&unlimited).unwrap();
    }

    /// A level that states a limit whose charge cannot be read is unknown, never unlimited.
    ///
    /// Mutation: `continue` past an unreadable `memory.current`; the headroom reads as unlimited.
    #[test]
    fn a_limit_that_cannot_be_accounted_is_unknown() {
        let root = cgroup_tree("unaccounted", &[("slice", "1000", 1, "anon 1\n")]);
        std::fs::remove_file(root.join("slice/memory.current")).unwrap();
        assert_eq!(cgroup_headroom(&root, "0::/slice\n"), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// This machine answers, with no more than it has.
    #[test]
    fn the_host_states_what_it_could_still_give() {
        let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
        let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
        let available = available_bytes().expect("Linux accounts its memory");
        assert!(
            available > 0 && available <= total,
            "{available} of {total}"
        );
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
