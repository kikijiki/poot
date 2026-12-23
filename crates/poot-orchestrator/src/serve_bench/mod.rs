//! Rust-native persistent-server benchmark engine (`real-usage-serve` and `serve-throughput`).
//!
//! Replaces the retired Python `benchmarks/runners/serve/{run.py,client.py}` scripts with a pure-Rust
//! implementation inside `poot-orchestrator`:
//! - [`corpus`]: deterministic high-entropy non-repeating prose, multi-language code, and multi-turn chat prompts.
//! - [`client`]: closed-loop multi-threaded HTTP/1.1 SSE streaming load generator (`/v1/completions` and
//!   `/v1/chat/completions`) capturing client-observed `TTFT`, per-token `ITL`, `TPOT`, `E2E`, throughput,
//!   and explicit failure counts (zero silent drops).
//! - [`adapters`]: server lifecycle, readiness, and provenance queries for `poot-serve`, `llama-server`, and `vllm`.
//! - [`observer`]: 50 ms Linux `/proc` + sysfs/NVML host and GPU observer splitting `RssAnon` vs `RssFile`,
//!   `MemAvailable`, VRAM/GTT, power/energy, thermals, contention, and `load` vs `inference` `memory_phases`.
//! - [`runner`]: single-cell and multi-repeat local/RunPod orchestration writing schema-valid receipts and
//!   live `progress.json` updates.

pub(crate) mod adapters;
pub(crate) mod client;
pub(crate) mod corpus;
pub(crate) mod observer;
pub(crate) mod runner;

use std::path::PathBuf;
use std::process::ExitStatus;

use serde::{Deserialize, Serialize};

/// Typed failures raised across the Rust-native serving benchmark engine (`adapters`, `client`,
/// `observer`, and `runner`).
#[derive(Debug, thiserror::Error)]
pub(crate) enum ServeBenchError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    #[error("unsupported serving framework {framework:?}; expected poot, llamacpp, or vllm")]
    UnsupportedFramework { framework: String },
    #[error("bind ephemeral loopback port")]
    BindLoopbackPort(#[source] std::io::Error),
    #[error("GGUF path does not exist: {}", path.display())]
    MissingGgufPath { path: PathBuf },
    #[error(
        "multiple .gguf files in {} and none uniquely match precision {precision:?}",
        dir.display()
    )]
    AmbiguousGgufPrecision { dir: PathBuf, precision: String },
    #[error(
        "checkpoint {} holds no .gguf files and HF->GGUF converter was not found at {converter}",
        hf_dir.display()
    )]
    MissingHfConverter { hf_dir: PathBuf, converter: String },
    #[error("spawn {program}")]
    SpawnProcess {
        program: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{program} failed (rc={code:?}): {stderr}")]
    SubprocessFailed {
        program: String,
        code: Option<i32>,
        stderr: String,
    },
    #[error(
        "llama-server's startup log names no accelerator backend (it may have fallen back to CPU)"
    )]
    LlamacppNoAcceleratorBackend,
    #[error("create server log {}", path.display())]
    CreateServerLog {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "the {framework} server exited with {status} before /health returned 200 (log: {log_tail})"
    )]
    ServerExitedBeforeHealthy {
        framework: &'static str,
        status: ExitStatus,
        log_tail: String,
    },
    #[error("the {framework} server was not healthy within {timeout_s} s (log: {log_tail})")]
    ServerHealthTimeout {
        framework: &'static str,
        timeout_s: u64,
        log_tail: String,
    },
    #[error("GET {route} failed")]
    EndpointRequest {
        route: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("GET {route} returned HTTP {status}")]
    EndpointStatus { route: String, status: u16 },
    #[error("GET {route} returned invalid JSON")]
    EndpointInvalidJson {
        route: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("{endpoint} lacks {field}: {payload}")]
    MissingEndpointField {
        endpoint: &'static str,
        field: String,
        payload: String,
    },
    #[error("build SSE HTTP client")]
    BuildHttpClient(#[source] reqwest::Error),
    #[error("the prompt-size probe failed")]
    PromptProbeRequest(#[source] reqwest::Error),
    #[error("the prompt-size probe got HTTP {status}: {body}")]
    PromptProbeStatus { status: u16, body: String },
    #[error("the prompt-size probe returned non-JSON")]
    PromptProbeJson(#[source] serde_json::Error),
    #[error("the prompt-size probe's reply has no usage.prompt_tokens: {body}")]
    PromptProbeMissingUsage { body: String },
    #[error("the prompt-size probe reported 0 tokens for a {sample_words}-word prompt")]
    PromptProbeZeroTokens { sample_words: usize },
    #[error(
        "cannot size a prompt of exactly {target_tokens} tokens: the server counted {last_counted} for {words} words"
    )]
    PromptCalibrationFailed {
        target_tokens: u32,
        last_counted: u32,
        words: isize,
    },
    #[error(
        "real-usage corpus preflight detected colliding 64-byte prefixes (ratio={ratio:.3}, vocab={vocab})"
    )]
    CorpusPrefixCollision { ratio: f64, vocab: usize },
    #[error("{failed} of {total} warmup requests failed (first: {first_failure})")]
    WarmupRequestsFailed {
        failed: usize,
        total: u32,
        first_failure: String,
    },
    #[error("requests must hold the {expected} timed requests; got {actual}")]
    RequestCountMismatch { expected: u32, actual: usize },
    #[error("wall_ms must be a finite positive number; got {wall_ms}")]
    InvalidWallMs { wall_ms: f64 },
    #[error("output_tokens must be greater than 1; got {output_tokens}")]
    InvalidOutputTokens { output_tokens: u32 },
    #[error("requests[{index}] missing timing or usage fields")]
    MissingRequestMetrics { index: usize },
    #[error("requests[{index}] invalid window ttft_ms={ttft_ms}, e2e_ms={e2e_ms}")]
    InvalidRequestWindow {
        index: usize,
        ttft_ms: f64,
        e2e_ms: f64,
    },
    #[error("requests[{index}].generated {actual} tokens, expected {expected}")]
    OutputTokenMismatch {
        index: usize,
        actual: u32,
        expected: u32,
    },
    #[error("requests[{index}].prompt was {actual} tokens, expected {expected}")]
    PromptTokenMismatch {
        index: usize,
        actual: u32,
        expected: u32,
    },
    #[error("requests[{index}] non-positive TPOT {tpot_ms}")]
    NonPositiveTpot { index: usize, tpot_ms: f64 },
    #[error(
        "{failed} of {total} requests failed at concurrency {concurrency} (first: {first_failure})"
    )]
    TimedRequestsFailed {
        failed: usize,
        total: u32,
        concurrency: u32,
        first_failure: String,
    },
    #[error("empty {metric} samples")]
    EmptyMetricSamples { metric: &'static str },
    #[error(
        "Strix Halo memory guard refused {model_id}: MemAvailable is {avail_gib:.1} GiB, need >= {required_gib:.0} GiB before launching a >=20B checkpoint"
    )]
    StrixHaloMemoryGuard {
        model_id: String,
        avail_gib: f64,
        required_gib: f64,
    },
    #[error("no-weights: {} holds no files", path.display())]
    NoWeightsInDir { path: PathBuf },
    #[error("missing-shard: split set of {total} lacks {missing}")]
    MissingWeightShards { total: usize, missing: String },
    #[error("unreadable: {} does not exist", path.display())]
    MissingWeightPath { path: PathBuf },
    #[error("unreadable: {}", path.display())]
    UnreadablePath {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("unreadable: {}: read {read_bytes} of {expected_bytes} bytes", path.display())]
    ShortWeightRead {
        path: PathBuf,
        read_bytes: u64,
        expected_bytes: u64,
    },
    #[error(
        "exceeds-available-memory: {weight_bytes} bytes of weights, {avail_bytes} bytes of memory available"
    )]
    ExceedsAvailableMemory { weight_bytes: u64, avail_bytes: u64 },
    #[error("open device lock {}", path.display())]
    OpenDeviceLock {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("flock({})", path.display())]
    AcquireDeviceLock {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "thermal-never-cooled: after {waited_s:.0} s the host remained above start limits (gpu={gpu_c:?}/{gpu_limit_c:?} C, cpu={cpu_c:?}/{cpu_limit_c:?} C)"
    )]
    ThermalNeverCooled {
        waited_s: f64,
        gpu_c: Option<f64>,
        gpu_limit_c: Option<f64>,
        cpu_c: Option<f64>,
        cpu_limit_c: Option<f64>,
    },
    #[error("read manifest {}", path.display())]
    ReadManifest {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parse manifest {}", path.display())]
    ParseManifest {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("no models directory configured: pass --models-dir or set POOT_MODELS_DIR")]
    MissingModelsDir,
    #[error(
        "no serve cells matched filters (models={models:?}, scenario={scenario:?}, concurrency={concurrency:?})"
    )]
    NoMatchingServeCells {
        models: Vec<String>,
        scenario: Option<String>,
        concurrency: Option<u32>,
    },
    #[error(
        "no CUDA-capable or ROCm GPU detected on repeat {repeat}/{repeats}: refusing CPU fallback"
    )]
    NoAcceleratorDetected { repeat: u32, repeats: u32 },
    #[error(
        "poot-serve executable {binary:?} not found on PATH; build `cargo build --release -p poot-serve` or pass --poot-serve-bin"
    )]
    MissingPootServeBinary { binary: String },
    #[error(
        "staged poot-serve sha256 mismatch ({staged} vs {original}): shared binary changed during copy"
    )]
    StagedBinaryDigestMismatch { staged: String, original: String },
    #[error("read binary for sha256: {}", path.display())]
    ReadBinaryDigest {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

pub(crate) type ServeBenchResult<T> = std::result::Result<T, ServeBenchError>;

/// Minimum sample count required before reporting `p90` and `p99` tail percentiles
/// (matches `TAIL_PERCENTILE_MIN_SAMPLES = 20` in `benchmarks/harness/result_contract.py`).
pub(crate) const TAIL_PERCENTILE_MIN_SAMPLES: usize = 20;

/// Percentile summary matching `nonnegativePercentiles` / `positivePercentiles` in `result.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PercentileSummary {
    pub(crate) p50: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) p90: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) p99: Option<f64>,
}

impl PercentileSummary {
    /// Compute linear-interpolated percentiles over `values`, including `p90`/`p99` when
    /// `values.len() >= TAIL_PERCENTILE_MIN_SAMPLES`. Returns `None` if `values` is empty or contains non-finite numbers.
    pub(crate) fn from_samples(values: &[f64]) -> Option<Self> {
        if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let min = sorted[0];
        let max = *sorted.last()?;
        let p50 = linear_pct(&sorted, 50.0);
        let (p90, p99) = if sorted.len() >= TAIL_PERCENTILE_MIN_SAMPLES {
            (
                Some(linear_pct(&sorted, 90.0)),
                Some(linear_pct(&sorted, 99.0)),
            )
        } else {
            (None, None)
        };
        Some(Self {
            p50,
            min,
            max,
            p90,
            p99,
        })
    }
}

fn linear_pct(sorted: &[f64], pct: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * ((sorted.len() - 1) as f64);
    let low = pos.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    let frac = pos - (low as f64);
    sorted[low] + (sorted[high] - sorted[low]) * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_summary_omits_tail_below_twenty_samples_and_interpolates_at_twenty() {
        let short: Vec<f64> = (1..=10).map(f64::from).collect();
        let s = PercentileSummary::from_samples(&short).unwrap();
        assert!((s.p50 - 5.5).abs() < 1e-9);
        assert_eq!(s.min, 1.0);
        assert_eq!(s.max, 10.0);
        assert_eq!(s.p90, None);
        assert_eq!(s.p99, None);

        let full: Vec<f64> = (1..=21).map(f64::from).collect();
        let f = PercentileSummary::from_samples(&full).unwrap();
        assert!((f.p50 - 11.0).abs() < 1e-9);
        assert!((f.p90.unwrap() - 19.0).abs() < 1e-9);
        assert!((f.p99.unwrap() - 20.8).abs() < 1e-9);
    }
}
