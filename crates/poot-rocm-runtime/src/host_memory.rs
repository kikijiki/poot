//! The host's memory on a unified-memory device. An APU's device allocations come out of the host's RAM,
//! so the HSA pool's free figure alone overstates what a process may take: the device is not the only
//! tenant of that memory.

use poot_runtime_common::host_memory::meminfo_bytes;

/// What the host keeps for itself when the device is an APU: the operating system, the desktop and the
/// kernel's own buffers. A device plan that leaves the host less than this starves the box, whatever the
/// HSA pool still reports free.
pub(crate) const UNIFIED_HOST_FLOOR_BYTES: u64 = 8 << 30;

/// The memory a unified-memory device may still allocate: the HSA pool's free bytes, bounded by what the
/// host reports available (`MemAvailable`, which counts reclaimable page cache) less
/// [`UNIFIED_HOST_FLOOR_BYTES`].
pub(crate) fn unified_free_bytes(pool_free: u64, host_available: u64) -> u64 {
    pool_free.min(host_available.saturating_sub(UNIFIED_HOST_FLOOR_BYTES))
}

/// The host's available memory now, in bytes; `None` where `/proc/meminfo` cannot be read or parsed.
pub(crate) fn host_available_bytes() -> Option<u64> {
    meminfo_bytes(
        &std::fs::read_to_string("/proc/meminfo").ok()?,
        "MemAvailable",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// The pool says 112 GiB free while the host has 115 GiB available: the host's floor, not the pool,
    /// bounds the device.
    #[test]
    fn the_host_floor_bounds_a_pool_that_reports_more() {
        assert_eq!(unified_free_bytes(112 * GIB, 115 * GIB), 107 * GIB);
    }

    #[test]
    fn a_pool_below_the_host_bound_stands() {
        assert_eq!(unified_free_bytes(20 * GIB, 115 * GIB), 20 * GIB);
    }

    #[test]
    fn a_host_below_its_floor_leaves_the_device_nothing() {
        assert_eq!(unified_free_bytes(112 * GIB, 6 * GIB), 0);
    }
}
