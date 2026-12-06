//! The Prometheus exposition as the rows read it. Shared by the unit rows (included by path from
//! `src/tests/mod.rs`) and by the served rows of `tests/served_loop.rs`.

use std::collections::{BTreeMap, BTreeSet};

/// Every sample the exposition holds in the case the one-request rows serve: every device reported its
/// memory budget, timing is counters only (so no device time was measured and it has no series), and a
/// streamed request has observed every histogram.
const EXPORTED: [&str; 45] = [
    "poot_backend_info",
    "poot_batch_size",
    "poot_completion_tokens_total",
    "poot_cpu_percent",
    "poot_executor_host_wall_seconds_total",
    "poot_executor_steps_total",
    "poot_gpu_kv_cache_bytes",
    "poot_gpu_resident_bytes",
    "poot_gpu_vram_total_bytes",
    "poot_gpu_vram_used_bytes",
    "poot_gpu_weight_bytes",
    "poot_inflight_requests",
    "poot_itl_ms_bucket",
    "poot_itl_ms_count",
    "poot_itl_ms_sum",
    "poot_kv_cache_blocks_total",
    "poot_kv_cache_blocks_used",
    "poot_kv_cache_usage_ratio",
    "poot_mem_total_megabytes",
    "poot_mem_used_megabytes",
    "poot_prefix_cache_hit_rate",
    "poot_prefix_cache_hit_tokens_total",
    "poot_prefix_cache_query_tokens_total",
    "poot_prompt_tokens_total",
    "poot_queue_depth",
    "poot_queue_wait_ms_bucket",
    "poot_queue_wait_ms_count",
    "poot_queue_wait_ms_sum",
    "poot_request_e2e_ms_bucket",
    "poot_request_e2e_ms_count",
    "poot_request_e2e_ms_sum",
    "poot_requests_cancelled_total",
    "poot_requests_completed_total",
    "poot_requests_errored_total",
    "poot_requests_total",
    "poot_slot_capacity",
    "poot_speculative_accepted_tokens_total",
    "poot_speculative_proposed_tokens_total",
    "poot_speculative_rounds_total",
    "poot_speculative_skipped_rows_total",
    "poot_timing_info",
    "poot_ttft_ms_bucket",
    "poot_ttft_ms_count",
    "poot_ttft_ms_sum",
    "poot_uptime_seconds",
];

/// The series that truly read zero after one request served alone: an outcome that did not happen, a
/// gauge of work no longer running, a prefix cache with nothing to reuse yet and a draft policy that is
/// off. Each is driven off zero by the loop in `every_series_that_reads_zero_is_written_when_its_event_happens`,
/// so a series belongs here only when that row shows its writer.
pub(crate) const ZERO_AFTER_ONE_REQUEST: [&str; 13] = [
    "poot_requests_cancelled_total",
    "poot_requests_errored_total",
    "poot_inflight_requests",
    "poot_queue_depth",
    "poot_batch_size",
    "poot_kv_cache_usage_ratio",
    "poot_kv_cache_blocks_used",
    "poot_prefix_cache_hit_rate",
    "poot_prefix_cache_hit_tokens_total",
    "poot_speculative_rounds_total",
    "poot_speculative_proposed_tokens_total",
    "poot_speculative_accepted_tokens_total",
    "poot_speculative_skipped_rows_total",
];

/// CPU use since the previous scrape: one scrape may read zero. Its writer is held by
/// `a_second_scrape_reads_the_cpu_used_since_the_first`.
const CPU_SINCE_LAST_SCRAPE: &str = "poot_cpu_percent";

/// Every sample line of `text` as `(series name, value)`, labels dropped.
fn samples(text: &str) -> impl Iterator<Item = (&str, f64)> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let (name, value) = line
                .rsplit_once(' ')
                .expect("a sample is a name and a value");
            let name = name.split('{').next().expect("a split yields a part");
            let value = value
                .parse()
                .unwrap_or_else(|error| panic!("{line}: {error}"));
            (name, value)
        })
}

/// The series of `text` by name, without the histograms' per-bucket and sum lines: a histogram was
/// written when its `_count` is.
pub(crate) fn series(text: &str) -> BTreeMap<String, f64> {
    samples(text)
        .filter(|(name, _)| !name.ends_with("_bucket") && !name.ends_with("_sum"))
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// The exposition holds every [`EXPORTED`] sample name and no other.
pub(crate) fn assert_exported_set(text: &str) {
    let exported: BTreeSet<&str> = samples(text).map(|(name, _)| name).collect();
    let expected = BTreeSet::from(EXPORTED);
    let missing: Vec<_> = expected.difference(&exported).collect();
    let unexpected: Vec<_> = exported.difference(&expected).collect();
    assert!(
        missing.is_empty() && unexpected.is_empty(),
        "missing: {missing:?}; not expected: {unexpected:?}\n{text}"
    );
}

/// After exactly one served streaming request: the exposition holds exactly the [`EXPORTED`] samples,
/// the request is counted once, and every series reads non-zero except the named true zeros. A series
/// nothing writes is in neither set, so it fails, and so does one that goes missing.
pub(crate) fn assert_written_after_one_request(text: &str) {
    assert_exported_set(text);
    let series = series(text);
    assert_eq!(series.get("poot_requests_total"), Some(&1.0), "{text}");
    let dead: Vec<&str> = series
        .iter()
        .filter(|(name, value)| {
            **value == 0.0
                && !ZERO_AFTER_ONE_REQUEST.contains(&name.as_str())
                && name.as_str() != CPU_SINCE_LAST_SCRAPE
        })
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(
        dead.is_empty(),
        "exported and reading zero after a served request: {dead:?}\n{text}"
    );
    for name in ZERO_AFTER_ONE_REQUEST {
        assert_eq!(
            series.get(name),
            Some(&0.0),
            "{name} is listed as a true zero after one request\n{text}"
        );
    }
}
