//! Server metrics: latency histograms, counters, gauges, and their JSON/Prometheus rendering.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use poot_llm::driver::RowSpeculation;
use poot_profile::{Coverage, HostTiming, Mark, ReplayTiming, Report, TimingSnapshot};

use crate::config::TelemetryConfig;

/// Upper bucket bounds (`le`, ms) for the latency histograms; the implicit `+Inf` bucket catches the rest.
pub(crate) const LATENCY_BUCKETS_MS: [f64; 11] = [
    5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0,
];

/// Lock-free Prometheus-style latency histogram over [`LATENCY_BUCKETS_MS`]: non-cumulative per-bucket counts
/// plus running sum and count. The `+Inf` bucket is `count - sum(buckets)`.
pub(crate) struct Histogram {
    /// one counter per bound in `LATENCY_BUCKETS_MS` (observations that fall in `(prev, le]`).
    pub(crate) buckets: [AtomicU64; LATENCY_BUCKETS_MS.len()],
    /// observations above the last bound.
    pub(crate) overflow: AtomicU64,
    /// sum of observed values in microseconds (integer so it is atomic; rendered back to ms).
    pub(crate) sum_us: AtomicU64,
    pub(crate) count: AtomicU64,
}

impl Histogram {
    pub(crate) fn new() -> Self {
        Histogram {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// Record one latency observation in milliseconds.
    pub(crate) fn observe(&self, ms: f64) {
        let ms = ms.max(0.0);
        match LATENCY_BUCKETS_MS.iter().position(|&le| ms <= le) {
            Some(i) => self.buckets[i].fetch_add(1, Ordering::Relaxed),
            None => self.overflow.fetch_add(1, Ordering::Relaxed),
        };
        self.sum_us
            .fetch_add((ms * 1000.0) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub(crate) fn sum_ms(&self) -> f64 {
        self.sum_us.load(Ordering::Relaxed) as f64 / 1000.0
    }

    pub(crate) fn avg_ms(&self) -> f64 {
        let c = self.count();
        if c == 0 {
            0.0
        } else {
            self.sum_ms() / c as f64
        }
    }

    /// The Prometheus histogram exposition for this metric: cumulative `_bucket{le=...}` series (monotonic
    /// in `le`, with a `+Inf` bucket equal to the total count), then `_sum` and `_count`.
    pub(crate) fn prometheus(&self, name: &str, help: &str) -> String {
        let mut out = format!("# HELP {name} {help}\n# TYPE {name} histogram\n");
        let mut cumulative = 0u64;
        for (i, &le) in LATENCY_BUCKETS_MS.iter().enumerate() {
            cumulative += self.buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!("{name}_bucket{{le=\"{le}\"}} {cumulative}\n"));
        }
        cumulative += self.overflow.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {cumulative}\n"));
        out.push_str(&format!("{name}_sum {:.3}\n", self.sum_ms()));
        out.push_str(&format!("{name}_count {}\n", self.count()));
        out
    }
}

/// Paged-KV, prefix-cache and GPU-memory gauges. The batched engine updates them as it admits and steps; they read 0
/// before the engine has started.
#[derive(Default)]
pub(crate) struct CacheMetrics {
    /// physical KV blocks in use across all slots (stored each step).
    pub(crate) kv_used_blocks: AtomicU64,
    /// total physical KV blocks in the shared pool (set once at engine start; 0 before the engine starts).
    pub(crate) kv_total_blocks: AtomicU64,
    /// cumulative prompt tokens served from a cached prefix - the prefix-cache hit-rate numerator.
    pub(crate) prefix_hit_tokens: AtomicU64,
    /// cumulative prompt tokens looked up against the prefix cache - the hit-rate denominator.
    pub(crate) prefix_query_tokens: AtomicU64,
    /// cumulative prompt tokens a released request registered in the prefix cache (whole blocks).
    pub(crate) prefix_registered_tokens: AtomicU64,
    /// releases that registered no prefix: a preempted or failed sequence, a recurrent-state model, or the
    /// contiguous layout.
    pub(crate) prefix_skipped_releases: AtomicU64,
    /// programs the engine has compiled (the driver's own count): constant once the prepared set is warm, so
    /// a request mix that changes batch composition must not move it.
    pub(crate) engine_compiles: AtomicU64,
    /// model weight bytes resident in GPU memory (set once at engine start; the fixed VRAM cost).
    pub(crate) gpu_weight_bytes: AtomicU64,
    /// KV-pool bytes resident in GPU memory (set once at engine start; the shared paged pool's buffers).
    pub(crate) gpu_kv_bytes: AtomicU64,
    /// device bytes the engine holds (weights, KV pool and workspace, summed over the executor's buffer
    /// roles), read from the driver's live accounting when the loop starts and after every engine call
    /// that can change it. Engine-produced; it does not see other processes on the device.
    pub(crate) gpu_vram_used_bytes: AtomicU64,
    /// the device memory the engine plan found available when it started (bytes). `None` where a device's
    /// runtime cannot say: the series is then absent, never `0`.
    pub(crate) gpu_vram_total_bytes: Option<u64>,
}

/// Speculative-decoding telemetry: what the driver's draft policy reported for each decode row, counted
/// as it reported it. A row that decoded one token for want of room, a proposal or a verifiable sampler
/// is a skip, not a round.
#[derive(Default)]
pub(crate) struct SpeculativeMetrics {
    /// Rows whose drafts were verified.
    pub(crate) rounds: AtomicU64,
    /// Drafts those rows proposed (before accept/reject).
    pub(crate) proposed: AtomicU64,
    /// Drafts those rows kept: the driver's accepted count, not the tokens the row returned (that is
    /// one more).
    pub(crate) accepted: AtomicU64,
    /// Decode rows that decoded one token under a draft policy.
    pub(crate) skipped: AtomicU64,
}

impl SpeculativeMetrics {
    /// Count what the driver reported for one row.
    pub(crate) fn record(&self, row: RowSpeculation) {
        match row {
            RowSpeculation::NotApplicable => {}
            RowSpeculation::Verified { proposed, accepted } => {
                self.rounds.fetch_add(1, Ordering::Relaxed);
                self.proposed.fetch_add(proposed as u64, Ordering::Relaxed);
                self.accepted.fetch_add(accepted as u64, Ordering::Relaxed);
            }
            RowSpeculation::NotSpeculated(_) => {
                self.skipped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// What the engine's executor timing says over every step it has run: exact cumulative counts, the
/// device time when a device measured it, and how complete the retained detail is. A figure the device
/// did not measure is `None`, never zero.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TimingExport {
    /// Steps the executor ran, across every entry. Exact regardless of detail retention.
    pub(crate) steps: u64,
    /// The engine's own host wall of those steps, partitioned into encode, wait and the remainder.
    pub(crate) host: HostTiming,
    /// Sum of the measured per-dispatch device durations. `None`: no step was measured (counters only,
    /// or a backend that reports no device time), which is not zero seconds.
    pub(crate) device_sum: Option<Duration>,
    /// Whether the retained per-dispatch detail is everything the step count says it should be:
    /// complete, sampled by policy, truncated by a bound, or unavailable.
    pub(crate) detail: Coverage,
    /// Collecting the detail changed submission grouping, so the device figures are diagnostic and not
    /// unprofiled throughput evidence.
    pub(crate) perturbed: bool,
}

impl TimingExport {
    /// The export of a run that has stepped nothing.
    const EMPTY: Self = Self {
        steps: 0,
        host: HostTiming {
            encode: Duration::ZERO,
            wait: Duration::ZERO,
            wall: Duration::ZERO,
            replay: ReplayTiming {
                replays: 0,
                unseparated: 0,
                host: Duration::ZERO,
                blocked: Duration::ZERO,
            },
        },
        device_sum: None,
        detail: Coverage::Unavailable,
        perturbed: false,
    };

    /// Summarize `snapshot` from its first step: the window over every entry that ever stepped.
    pub(crate) fn of(snapshot: &TimingSnapshot) -> Self {
        let start = Mark::default();
        let entries = snapshot.entries_with_activity_since(&start);
        let window = Report::window(snapshot, &start, &entries);
        Self {
            steps: window.steps,
            host: window.host,
            device_sum: window.device.sum_of_dispatch_durations,
            detail: window.detail,
            perturbed: window.perturbed,
        }
    }
}

/// The engine's published timing and the mode it was asked to run in.
pub(crate) struct TimingMetrics {
    telemetry: TelemetryConfig,
    published: Mutex<TimingExport>,
}

impl TimingMetrics {
    pub(crate) fn new(telemetry: TelemetryConfig) -> Self {
        Self {
            telemetry,
            published: Mutex::new(TimingExport::EMPTY),
        }
    }

    /// Replace the published figures with `snapshot`'s. The engine thread is the only writer, and the
    /// export is a fixed-size summary, so a reader that never comes retains nothing.
    pub(crate) fn publish(&self, snapshot: &TimingSnapshot) {
        let export = TimingExport::of(snapshot);
        *self
            .published
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = export;
    }

    pub(crate) fn export(&self) -> TimingExport {
        self.published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn mode(&self) -> &'static str {
        match self.telemetry {
            TelemetryConfig::CountersOnly => "counters_only",
            TelemetryConfig::Detailed(_) => "detailed",
        }
    }

    fn json(&self) -> serde_json::Value {
        let export = self.export();
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let coverage = match export.detail {
            Coverage::Complete => serde_json::json!({ "kind": "complete" }),
            Coverage::Unsampled { sampled, total } => {
                serde_json::json!({ "kind": "sampled", "sampled": sampled, "total": total })
            }
            Coverage::Truncated { retained, dropped } => {
                serde_json::json!({ "kind": "truncated", "retained": retained, "dropped": dropped })
            }
            Coverage::Unavailable => serde_json::json!({ "kind": "unavailable" }),
        };
        serde_json::json!({
            "mode": self.mode(),
            "steps": export.steps,
            "host_wall_ms": ms(export.host.wall),
            "host_encode_ms": ms(export.host.encode),
            "host_wait_ms": ms(export.host.wait),
            // `null` is Unknown: no device measured these steps. It is not zero milliseconds.
            "device_time_ms": export.device_sum.map(ms),
            "detail_coverage": coverage,
            "perturbed": export.perturbed,
        })
    }

    fn prometheus(&self) -> String {
        let export = self.export();
        let coverage = match export.detail {
            Coverage::Complete => "complete",
            Coverage::Unsampled { .. } => "sampled",
            Coverage::Truncated { .. } => "truncated",
            Coverage::Unavailable => "unavailable",
        };
        let mut text = format!(
            "# HELP poot_executor_steps_total Executor steps run (exact; independent of detail retention).\n\
             # TYPE poot_executor_steps_total counter\n\
             poot_executor_steps_total {}\n\
             # HELP poot_executor_host_wall_seconds_total Host wall of those steps, as the engine's own clock measured it.\n\
             # TYPE poot_executor_host_wall_seconds_total counter\n\
             poot_executor_host_wall_seconds_total {}\n\
             # HELP poot_timing_info Timing mode and how complete the retained per-dispatch detail is.\n\
             # TYPE poot_timing_info gauge\n\
             poot_timing_info{{mode=\"{}\",detail_coverage=\"{}\",perturbed=\"{}\"}} 1\n",
            export.steps,
            export.host.wall.as_secs_f64(),
            self.mode(),
            coverage,
            export.perturbed,
        );
        // The device time is exported only when a device measured it: an absent series is Unknown, a
        // `0` would claim a measurement.
        if let Some(device) = export.device_sum {
            text.push_str(&format!(
                "# HELP poot_executor_device_seconds_total Sum of measured per-dispatch device durations.\n\
                 # TYPE poot_executor_device_seconds_total counter\n\
                 poot_executor_device_seconds_total {}\n",
                device.as_secs_f64()
            ));
        }
        text
    }
}

pub(crate) struct Metrics {
    pub(crate) started: Instant,
    /// model requests a route handler took, whatever their outcome: counted by [`InFlight::enter`].
    pub(crate) requests: AtomicU64,
    pub(crate) completion_tokens: AtomicU64,
    /// prefill tokens processed (the prefill-throughput numerator; decode is `completion_tokens`).
    pub(crate) prompt_tokens: AtomicU64,
    /// requests that finished normally: a natural stop condition or `max_new_tokens` reached
    /// (`GenEvent::Done`). vLLM's `finish_reason in {stop, length}`.
    pub(crate) requests_completed: AtomicU64,
    /// requests evicted because the client disconnected before completion (reply channel closed mid-stream).
    pub(crate) requests_cancelled: AtomicU64,
    /// requests that ended in an engine/generation error (`GenEvent::Failed` or equivalent).
    pub(crate) requests_errored: AtomicU64,
    /// model requests currently inside a route handler (completions, chat, embeddings, rerank):
    /// +1 in [`InFlight::enter`], -1 when [`InFlight`] drops.
    pub(crate) inflight: AtomicU64,
    /// generation jobs submitted by [`crate::lifecycle::submit`] that are still waiting to open a
    /// decode slot (including jobs still unread in the engine's `mpsc` channel).
    pub(crate) waiting: WaitingJobs,
    /// time-to-first-token distribution (streaming requests, where TTFT is observable).
    pub(crate) ttft: Histogram,
    /// inter-token latency distribution (streaming requests: the gap between consecutive emitted tokens).
    pub(crate) itl: Histogram,
    /// end-to-end request-latency distribution (all generation requests).
    pub(crate) e2e: Histogram,
    /// queue-wait distribution (GPU batched path): time enqueued before a decode slot freed. Excludes prefill,
    /// unlike TTFT.
    pub(crate) queue_wait: Histogram,
    /// the sequences that hold a row, published after each step and each release.
    pub(crate) batch_size: AtomicU64,
    /// the decode rows the engine plan serves (`EnginePlan::rows`); 0 for a workload with no decode slots.
    pub(crate) slot_capacity: u64,
    /// the resolved backend the engine plan runs on (`EnginePlan::backend_label`).
    pub(crate) backend: String,
    /// the served model's name (the model-dir basename), echoed in responses + `/v1/models`.
    pub(crate) model: String,
    /// persistent so CPU usage is a meaningful delta since the previous `/metrics` refresh.
    pub(crate) sys: Mutex<sysinfo::System>,
    /// paged-KV utilization + prefix-cache hit rate (batched engine; 0 before it starts).
    pub(crate) cache: CacheMetrics,
    /// batched-engine speculative-decode counters; 0 unless `--draft-lookup` or `--draft-model` is
    /// given and at least one row has drafted.
    pub(crate) speculative: SpeculativeMetrics,
    /// the executor's device timing as the engine last published it; counters only unless the server was
    /// started with `--device-timing`.
    pub(crate) timing: TimingMetrics,
}

/// Generation jobs queued for the engine that have not yet opened a decode slot, been rejected, or
/// been dropped. Shared by `Arc` so each [`QueueTicket`] travels inside its [`crate::types::Job`]
/// across the engine channel without borrowing [`Metrics`].
#[derive(Default)]
pub(crate) struct WaitingJobs(Arc<AtomicU64>);

impl WaitingJobs {
    pub(crate) fn enter(&self) -> QueueTicket {
        self.0.fetch_add(1, Ordering::SeqCst);
        QueueTicket(Arc::clone(&self.0))
    }

    pub(crate) fn count(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

/// One generation job's place in [`WaitingJobs`]: raises `poot_queue_depth` when created in
/// [`crate::lifecycle::submit`] and lowers it once when dropped.
pub(crate) struct QueueTicket(Arc<AtomicU64>);

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// What a route handler holds while it runs: [`Self::enter`] counts the request and raises the
/// in-flight gauge, and the drop lowers it, so early returns and errors leave the gauge.
pub(crate) struct InFlight<'a>(&'a Metrics);
impl<'a> InFlight<'a> {
    pub(crate) fn enter(m: &'a Metrics) -> Self {
        m.requests.fetch_add(1, Ordering::Relaxed);
        m.inflight.fetch_add(1, Ordering::Relaxed);
        InFlight(m)
    }
}
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Metrics {
    /// Record a finished request: end-to-end latency and (streaming only) TTFT. The prompt tokens it
    /// prefilled are counted where they are processed: by the loop's steps for a generation, by the
    /// encode path for an `Encode`; the decode-token counter is bumped per token by the engine.
    pub(crate) fn record_request(&self, e2e_ms: f64, ttft_ms: Option<f64>) {
        self.e2e.observe(e2e_ms);
        if let Some(t) = ttft_ms {
            self.ttft.observe(t);
        }
    }

    /// Terminal `GenEvent::Done` accounting: a delivered `Done` is a completion; an undelivered one
    /// (the reply receiver is already gone) means the client disconnected, so it counts as a
    /// cancellation. `engine_loop` passes the delivery outcome read from the channel *before* it
    /// sends, so the count exists before the event can be observed; the batched paths pass the send
    /// result.
    pub(crate) fn record_terminal(&self, delivered: bool) {
        if delivered {
            self.requests_completed.fetch_add(1, Ordering::Relaxed);
        } else {
            self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Terminal failure accounting: `requests_errored`, whether or not a receiver is left, published
    /// before the failure event exists - the rule [`crate::types::GenEvent::failed`] documents and
    /// every terminal failure routes through, so the increment lives in exactly one place.
    pub(crate) fn record_terminal_failure(&self) {
        self.requests_errored.fetch_add(1, Ordering::Relaxed);
    }

    /// KV-cache block utilization in `[0, 1]` (used / total); 0 when no paged pool exists.
    pub(crate) fn kv_cache_usage(&self) -> f64 {
        let total = self.cache.kv_total_blocks.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        self.cache.kv_used_blocks.load(Ordering::Relaxed) as f64 / total as f64
    }

    /// Cumulative prefix-cache hit rate in `[0, 1]` (prompt tokens served from cache / looked up); 0 before
    /// any request (no lookups yet).
    pub(crate) fn prefix_cache_hit_rate(&self) -> f64 {
        let q = self.cache.prefix_query_tokens.load(Ordering::Relaxed);
        if q == 0 {
            return 0.0;
        }
        self.cache.prefix_hit_tokens.load(Ordering::Relaxed) as f64 / q as f64
    }

    /// Resident GPU memory the engine tracks: model weights plus the KV pool. Excludes transient intermediates;
    /// 0 before the engine starts.
    pub(crate) fn gpu_resident_bytes(&self) -> u64 {
        self.cache.gpu_weight_bytes.load(Ordering::Relaxed)
            + self.cache.gpu_kv_bytes.load(Ordering::Relaxed)
    }

    /// Count one newly submitted generation job (`1` per choice) in `poot_queue_depth`.
    pub(crate) fn enter_queue(&self) -> QueueTicket {
        self.waiting.enter()
    }

    /// Generation jobs waiting for a decode slot (`vLLM`'s `num_requests_waiting`): raised per choice
    /// when [`crate::lifecycle::submit`] sends a [`crate::types::Job`], so jobs still unread in the
    /// engine channel while a step executes are included, and lowered when the loop opens, rejects,
    /// cancels, or drops the job.
    ///
    /// Queued [`crate::types::EncodeJob`]s (`/v1/embeddings`, `/v1/rerank`) are not counted here and
    /// have no separate queue-depth series: they never acquire a decode slot, observe no
    /// `poot_queue_wait_ms`, run one-shot synchronously when polled by the engine thread, and are
    /// already counted while active in `poot_inflight_requests` and `poot_requests_total`.
    pub(crate) fn queue_depth(&self) -> u64 {
        self.waiting.count()
    }

    pub(crate) fn json(&self) -> String {
        let mut sys = self.sys.lock().unwrap_or_else(PoisonError::into_inner);
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        let mb = |bytes: u64| bytes / (1024 * 1024);
        let round1 = |x: f64| (x * 10.0).round() / 10.0;
        let json = serde_json::json!({
            "uptime_secs": self.started.elapsed().as_secs(),
            "requests": self.requests.load(Ordering::Relaxed),
            "completion_tokens": self.completion_tokens.load(Ordering::Relaxed),
            "prompt_tokens": self.prompt_tokens.load(Ordering::Relaxed),
            "requests_completed": self.requests_completed.load(Ordering::Relaxed),
            "requests_cancelled": self.requests_cancelled.load(Ordering::Relaxed),
            "requests_errored": self.requests_errored.load(Ordering::Relaxed),
            "inflight_requests": self.inflight.load(Ordering::Relaxed),
            "queue_depth": self.queue_depth(),
            "batch_size": self.batch_size.load(Ordering::Relaxed),
            "slot_capacity": self.slot_capacity,
            "kv_cache_usage": round1(self.kv_cache_usage() * 100.0) / 100.0,
            "kv_cache_blocks_used": self.cache.kv_used_blocks.load(Ordering::Relaxed),
            "kv_cache_blocks_total": self.cache.kv_total_blocks.load(Ordering::Relaxed),
            "engine_compiles": self.cache.engine_compiles.load(Ordering::Relaxed),
            "prefix_registered_tokens": self.cache.prefix_registered_tokens.load(Ordering::Relaxed),
            "prefix_skipped_releases": self.cache.prefix_skipped_releases.load(Ordering::Relaxed),
            "prefix_cache_hit_rate": round1(self.prefix_cache_hit_rate() * 100.0) / 100.0,
            "gpu_weight_bytes": self.cache.gpu_weight_bytes.load(Ordering::Relaxed),
            "gpu_kv_cache_bytes": self.cache.gpu_kv_bytes.load(Ordering::Relaxed),
            "gpu_resident_bytes": self.gpu_resident_bytes(),
            "gpu_vram_used_bytes": self.cache.gpu_vram_used_bytes.load(Ordering::Relaxed),
            // `null` is Unknown: a device's runtime did not report its memory.
            "gpu_vram_total_bytes": self.cache.gpu_vram_total_bytes,
            "speculative_rounds": self.speculative.rounds.load(Ordering::Relaxed),
            "speculative_proposed_tokens": self.speculative.proposed.load(Ordering::Relaxed),
            "speculative_accepted_tokens": self.speculative.accepted.load(Ordering::Relaxed),
            "speculative_skipped_rows": self.speculative.skipped.load(Ordering::Relaxed),
            "device_timing": self.timing.json(),
            "ttft_ms": { "count": self.ttft.count(), "avg": round1(self.ttft.avg_ms()) },
            "itl_ms": { "count": self.itl.count(), "avg": round1(self.itl.avg_ms()) },
            "request_e2e_ms": { "count": self.e2e.count(), "avg": round1(self.e2e.avg_ms()) },
            "queue_wait_ms": { "count": self.queue_wait.count(), "avg": round1(self.queue_wait.avg_ms()) },
            "model": &self.model,
            "backend": &self.backend,
            "cpu_percent": round1(sys.global_cpu_usage() as f64),
            "mem_used_mb": mb(sys.used_memory()),
            "mem_total_mb": mb(sys.total_memory()),
        });
        json.to_string()
    }

    /// Prometheus text-exposition rendering (`GET /metrics/prometheus`). Counters are `_total`; the decode path is a
    /// labelled gauge. The JSON form stays on `/metrics`.
    pub(crate) fn prometheus(&self) -> String {
        let mut sys = self.sys.lock().unwrap_or_else(PoisonError::into_inner);
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        let mb = |bytes: u64| bytes / (1024 * 1024);
        let cpu = ((sys.global_cpu_usage() as f64) * 10.0).round() / 10.0;
        let mut text = format!(
            "# HELP poot_uptime_seconds Server uptime.\n\
             # TYPE poot_uptime_seconds gauge\n\
             poot_uptime_seconds {}\n\
             # HELP poot_requests_total Model requests (completions, chat, embeddings, rerank) a route handler took, whatever their outcome.\n\
             # TYPE poot_requests_total counter\n\
             poot_requests_total {}\n\
             # HELP poot_completion_tokens_total Completion (decode) tokens generated.\n\
             # TYPE poot_completion_tokens_total counter\n\
             poot_completion_tokens_total {}\n\
             # HELP poot_prompt_tokens_total Prompt (prefill) tokens processed.\n\
             # TYPE poot_prompt_tokens_total counter\n\
             poot_prompt_tokens_total {}\n\
             # HELP poot_requests_completed_total Requests that finished normally (natural stop or max_new_tokens reached).\n\
             # TYPE poot_requests_completed_total counter\n\
             poot_requests_completed_total {}\n\
             # HELP poot_requests_cancelled_total Requests evicted because the client disconnected before completion.\n\
             # TYPE poot_requests_cancelled_total counter\n\
             poot_requests_cancelled_total {}\n\
             # HELP poot_requests_errored_total Requests that ended in an engine/generation error.\n\
             # TYPE poot_requests_errored_total counter\n\
             poot_requests_errored_total {}\n\
             # HELP poot_inflight_requests Model requests (completions, chat, embeddings, rerank) currently in a route handler.\n\
             # TYPE poot_inflight_requests gauge\n\
             poot_inflight_requests {}\n\
             # HELP poot_queue_depth Generation jobs waiting for a decode slot; vLLM num_requests_waiting.\n\
             # TYPE poot_queue_depth gauge\n\
             poot_queue_depth {}\n\
             # HELP poot_batch_size Sequences holding a decode slot, as of the last engine step or release.\n\
             # TYPE poot_batch_size gauge\n\
             poot_batch_size {}\n\
             # HELP poot_slot_capacity Batched-decode slot capacity.\n\
             # TYPE poot_slot_capacity gauge\n\
             poot_slot_capacity {}\n\
             # HELP poot_backend_info Backend the engine plan resolved to (1 for the active backend).\n\
             # TYPE poot_backend_info gauge\n\
             poot_backend_info{{backend=\"{}\"}} 1\n\
             # HELP poot_cpu_percent System CPU utilization since the last scrape.\n\
             # TYPE poot_cpu_percent gauge\n\
             poot_cpu_percent {}\n\
             # HELP poot_mem_used_megabytes Used system memory.\n\
             # TYPE poot_mem_used_megabytes gauge\n\
             poot_mem_used_megabytes {}\n\
             # HELP poot_mem_total_megabytes Total system memory.\n\
             # TYPE poot_mem_total_megabytes gauge\n\
             poot_mem_total_megabytes {}\n\
             # HELP poot_kv_cache_usage_ratio Paged KV-cache block utilization (used/total), 0..1.\n\
             # TYPE poot_kv_cache_usage_ratio gauge\n\
             poot_kv_cache_usage_ratio {}\n\
             # HELP poot_kv_cache_blocks_used Paged KV-cache blocks currently in use.\n\
             # TYPE poot_kv_cache_blocks_used gauge\n\
             poot_kv_cache_blocks_used {}\n\
             # HELP poot_kv_cache_blocks_total Paged KV-cache blocks in the shared pool.\n\
             # TYPE poot_kv_cache_blocks_total gauge\n\
             poot_kv_cache_blocks_total {}\n\
             # HELP poot_prefix_cache_hit_rate Cumulative prefix-cache hit rate (cached/looked-up prompt tokens), 0..1.\n\
             # TYPE poot_prefix_cache_hit_rate gauge\n\
             poot_prefix_cache_hit_rate {}\n\
             # HELP poot_prefix_cache_hit_tokens_total Prompt tokens served from a cached prefix.\n\
             # TYPE poot_prefix_cache_hit_tokens_total counter\n\
             poot_prefix_cache_hit_tokens_total {}\n\
             # HELP poot_prefix_cache_query_tokens_total Prompt tokens looked up against the prefix cache.\n\
             # TYPE poot_prefix_cache_query_tokens_total counter\n\
             poot_prefix_cache_query_tokens_total {}\n\
             # HELP poot_gpu_weight_bytes Model weight bytes resident in GPU memory.\n\
             # TYPE poot_gpu_weight_bytes gauge\n\
             poot_gpu_weight_bytes {}\n\
             # HELP poot_gpu_kv_cache_bytes KV-pool bytes resident in GPU memory.\n\
             # TYPE poot_gpu_kv_cache_bytes gauge\n\
             poot_gpu_kv_cache_bytes {}\n\
             # HELP poot_gpu_resident_bytes Resident GPU memory the engine tracks (weights + KV pool).\n\
             # TYPE poot_gpu_resident_bytes gauge\n\
             poot_gpu_resident_bytes {}\n\
             # HELP poot_gpu_vram_used_bytes Device bytes the engine holds (weights, KV pool and workspace), summed over the executor's live buffer roles; engine-produced, it does not see other processes.\n\
             # TYPE poot_gpu_vram_used_bytes gauge\n\
             poot_gpu_vram_used_bytes {}\n\
             # HELP poot_speculative_rounds_total Decode rows whose drafts the driver verified.\n\
             # TYPE poot_speculative_rounds_total counter\n\
             poot_speculative_rounds_total {}\n\
             # HELP poot_speculative_proposed_tokens_total Draft tokens the driver proposed to verify (before accept/reject).\n\
             # TYPE poot_speculative_proposed_tokens_total counter\n\
             poot_speculative_proposed_tokens_total {}\n\
             # HELP poot_speculative_accepted_tokens_total Draft tokens the driver kept after verification.\n\
             # TYPE poot_speculative_accepted_tokens_total counter\n\
             poot_speculative_accepted_tokens_total {}\n\
             # HELP poot_speculative_skipped_rows_total Decode rows that decoded one token under a draft policy (no room, no proposal, or a sampler the window cannot verify).\n\
             # TYPE poot_speculative_skipped_rows_total counter\n\
             poot_speculative_skipped_rows_total {}\n\
             {}{}{}{}",
            self.started.elapsed().as_secs(),
            self.requests.load(Ordering::Relaxed),
            self.completion_tokens.load(Ordering::Relaxed),
            self.prompt_tokens.load(Ordering::Relaxed),
            self.requests_completed.load(Ordering::Relaxed),
            self.requests_cancelled.load(Ordering::Relaxed),
            self.requests_errored.load(Ordering::Relaxed),
            self.inflight.load(Ordering::Relaxed),
            self.queue_depth(),
            self.batch_size.load(Ordering::Relaxed),
            self.slot_capacity,
            self.backend,
            cpu,
            mb(sys.used_memory()),
            mb(sys.total_memory()),
            (self.kv_cache_usage() * 1000.0).round() / 1000.0,
            self.cache.kv_used_blocks.load(Ordering::Relaxed),
            self.cache.kv_total_blocks.load(Ordering::Relaxed),
            (self.prefix_cache_hit_rate() * 1000.0).round() / 1000.0,
            self.cache.prefix_hit_tokens.load(Ordering::Relaxed),
            self.cache.prefix_query_tokens.load(Ordering::Relaxed),
            self.cache.gpu_weight_bytes.load(Ordering::Relaxed),
            self.cache.gpu_kv_bytes.load(Ordering::Relaxed),
            self.gpu_resident_bytes(),
            self.cache.gpu_vram_used_bytes.load(Ordering::Relaxed),
            self.speculative.rounds.load(Ordering::Relaxed),
            self.speculative.proposed.load(Ordering::Relaxed),
            self.speculative.accepted.load(Ordering::Relaxed),
            self.speculative.skipped.load(Ordering::Relaxed),
            self.ttft
                .prometheus("poot_ttft_ms", "Time to first token (streaming requests)."),
            self.itl
                .prometheus("poot_itl_ms", "Inter-token latency (streaming requests)."),
            self.e2e.prometheus(
                "poot_request_e2e_ms",
                "End-to-end generation request latency."
            ),
            self.queue_wait.prometheus(
                "poot_queue_wait_ms",
                "Time a request waited enqueued before a decode slot freed (GPU batched path)."
            ),
        );
        // The budget is exported only when every device reported one: an absent series is Unknown.
        if let Some(total) = self.cache.gpu_vram_total_bytes {
            text.push_str(&format!(
                "# HELP poot_gpu_vram_total_bytes Device memory the engine plan found available at start (bytes).\n\
                 # TYPE poot_gpu_vram_total_bytes gauge\n\
                 poot_gpu_vram_total_bytes {total}\n"
            ));
        }
        text.push_str(&self.timing.prometheus());
        text
    }
}
