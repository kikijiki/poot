//! What an Intel NPU could still allocate ([`crate::VpuDevice`]'s `free_memory_bytes`): the rule, apart from the
//! driver it reads, so a host with no NPU runs its rows.

/// The memory an Intel NPU's context could still allocate now, in bytes: what the driver's per-process total
/// leaves beside what the context already holds, and no more than the host can still give
/// ([`poot_runtime_common::host_memory::available_bytes`]: `MemAvailable` within the cgroup's limits), because
/// the NPU's buffers are pages of system memory that the CPU, the GPU and every other process use too.
///
/// An upper bound, not a promise of fit: the driver counts this context's allocations only, `MemAvailable`
/// counts memory the kernel has yet to reclaim, and nothing is kept back for the host. `None` where any figure is
/// unknown, which admission reads as an unknown budget, never as an unlimited one.
pub(crate) fn free_bytes(
    driver_total: Option<u64>,
    context_allocated: Option<u64>,
    host_available: Option<u64>,
) -> Option<u64> {
    Some(
        driver_total?
            .saturating_sub(context_allocated?)
            .min(host_available?),
    )
}

#[cfg(test)]
mod tests {
    use super::free_bytes;

    /// The figure is the lesser of the driver's headroom (its total less what the context holds) and what the
    /// host can still give, and a context holding more than the total has none.
    ///
    /// Mutation: drop the context's allocated bytes (return `min(total, host)`); the first case reads 100.
    /// Mutation: drop the host's figure (return the driver's headroom); the second case reads 70.
    #[test]
    fn the_free_figure_is_the_lesser_of_the_drivers_headroom_and_the_hosts() {
        assert_eq!(free_bytes(Some(100), Some(30), Some(1000)), Some(70));
        assert_eq!(free_bytes(Some(100), Some(30), Some(40)), Some(40));
        assert_eq!(free_bytes(Some(10), Some(30), Some(40)), Some(0));
    }

    /// Any unknown figure leaves the free memory unknown.
    ///
    /// Mutation: read an unknown host figure as unlimited (`host_available.unwrap_or(u64::MAX)`); the third case
    /// answers 70.
    #[test]
    fn an_unknown_figure_leaves_the_free_memory_unknown() {
        assert_eq!(free_bytes(None, Some(30), Some(40)), None);
        assert_eq!(free_bytes(Some(100), None, Some(40)), None);
        assert_eq!(free_bytes(Some(100), Some(30), None), None);
    }
}
