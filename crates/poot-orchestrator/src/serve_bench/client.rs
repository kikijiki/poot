//! Closed-loop multi-threaded HTTP/1.1 SSE streaming load client (`/v1/completions` and `/v1/chat/completions`).
//!
//! Measures client-observed `TTFT`, per-token `ITL` (`p50`/`p90`/`p99`), `TPOT`, `E2E`, aggregate `output_tok_s`,
//! and explicit `failed_requests` identically across `poot-serve`, `llama-server`, and `vllm serve`.

use std::io::{BufRead, BufReader};
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::corpus::{
    DEFAULT_REAL_USAGE_PROMPT_LENGTHS, GeneratedPrompt, REAL_USAGE_CORPUS_ID, ServeEndpoint,
    analyze_corpus_quality, generate_calibrated_single_token_prompt, generate_real_usage_prompt,
};
use super::{PercentileSummary, ServeBenchError, ServeBenchResult};
use crate::clock::Clock;

const CALIBRATION_ROUNDS: usize = 5;
const PROBE_SEED: i64 = -1;

/// Outcome of a single streaming completion request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct StreamRequestRecord {
    pub(crate) ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ttft_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) e2e_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) itl_ms: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
}

impl StreamRequestRecord {
    fn failure(msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            ttft_ms: None,
            e2e_ms: None,
            itl_ms: Vec::new(),
            tokens: None,
            prompt_tokens: None,
            error: Some(msg.into()),
        }
    }
}

/// Aggregated `serve` block written to `results.jsonl` (matching `result.schema.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ServeAggregate {
    pub(crate) concurrency: u32,
    pub(crate) requests: u32,
    pub(crate) failed_requests: u32,
    pub(crate) wall_ms: f64,
    pub(crate) output_tok_s: f64,
    pub(crate) ttft_ms: PercentileSummary,
    pub(crate) tpot_ms: PercentileSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) itl_ms: Option<PercentileSummary>,
    pub(crate) e2e_ms: PercentileSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) corpus: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_tokens_min: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_tokens_max: Option<u32>,
}

/// Raw and aggregated output of one serving cell concurrency level.
#[derive(Debug)]
pub(crate) struct ServeLevelRun {
    pub(crate) wall_ms: f64,
    pub(crate) requests: Vec<StreamRequestRecord>,
    pub(crate) aggregate: ServeBenchResult<ServeAggregate>,
}

/// Workload shape driven by [`run_serve_level`].
#[derive(Debug, Clone)]
pub(crate) enum ServeWorkload {
    /// High-entropy non-repeating prose/code/chat requests across varied target prompt lengths (`real-usage-serve`).
    RealUsage {
        prompt_lengths: Vec<u32>,
        endpoint: ServeEndpoint,
    },
    /// Exact-token-count calibrated single-length requests (`serve-throughput`).
    FixedPromptTokens { prompt_tokens: u32 },
}

impl ServeWorkload {
    /// Maximum prompt token budget needed when sizing `--max-seq` / `-c` on the server.
    pub(crate) fn max_prompt_tokens(&self) -> u32 {
        match self {
            Self::RealUsage { prompt_lengths, .. } => {
                prompt_lengths.iter().copied().max().unwrap_or(8192).max(64)
            }
            Self::FixedPromptTokens { prompt_tokens } => (*prompt_tokens).max(1),
        }
    }
}

/// Parameters for driving a running OpenAI-compatible server at one concurrency level.
#[derive(Debug, Clone)]
pub(crate) struct ServeLevelConfig {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) model_api_id: String,
    pub(crate) concurrency: u32,
    pub(crate) output_tokens: u32,
    pub(crate) warmup_requests: u32,
    pub(crate) requests: u32,
    pub(crate) disable_llama_prompt_cache: bool,
    pub(crate) timeout: Duration,
    pub(crate) seed: u64,
    pub(crate) workload: ServeWorkload,
}

fn build_http_client(timeout: Duration) -> ServeBenchResult<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .no_proxy()
        .tcp_nodelay(true)
        .timeout(timeout)
        .build()
        .map_err(ServeBenchError::BuildHttpClient)
}

fn build_request_body(
    model: &str,
    prompt: &GeneratedPrompt,
    max_tokens: u32,
    stream: bool,
    disable_llama_prompt_cache: bool,
) -> (&'static str, serde_json::Value) {
    let (route, mut obj) = match prompt {
        GeneratedPrompt::Completion(text) => (
            "/v1/completions",
            serde_json::json!({
                "model": model,
                "prompt": text,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": true,
                "stream": stream,
            }),
        ),
        GeneratedPrompt::Chat(messages) => (
            "/v1/chat/completions",
            serde_json::json!({
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ignore_eos": true,
                "stream": stream,
            }),
        ),
    };
    if stream {
        obj["stream_options"] = serde_json::json!({ "include_usage": true });
    }
    if disable_llama_prompt_cache {
        // Sent ONLY to llama-server (`poot-serve` rejects unknown fields by contract).
        obj["cache_prompt"] = serde_json::json!(false);
    }
    (route, obj)
}

fn chunk_carries_token_text(event: &serde_json::Value) -> bool {
    let Some(choices) = event.get("choices").and_then(|v| v.as_array()) else {
        return false;
    };
    let Some(choice0) = choices.first() else {
        return false;
    };
    if choice0
        .get("text")
        .and_then(|t| t.as_str())
        .is_some_and(|s| !s.is_empty())
    {
        return true;
    }
    if let Some(delta) = choice0.get("delta") {
        for key in ["content", "reasoning_content", "text"] {
            if delta
                .get(key)
                .and_then(|t| t.as_str())
                .is_some_and(|s| !s.is_empty())
            {
                return true;
            }
        }
    }
    false
}

/// Issue one streaming HTTP/SSE completion request and record client-observed chunk arrival times.
pub(crate) fn stream_single_request(
    client: &reqwest::blocking::Client,
    clock: &dyn Clock,
    host: &str,
    port: u16,
    body_route: (&str, &serde_json::Value),
) -> (StreamRequestRecord, u64, u64) {
    let started_us = clock.monotonic_micros();
    let url = format!("http://{host}:{port}{}", body_route.0);
    let response = match client.post(&url).json(body_route.1).send() {
        Ok(resp) => resp,
        Err(err) => {
            let ended_us = clock.monotonic_micros();
            return (
                StreamRequestRecord::failure(format!("HTTP transport error: {err}")),
                started_us,
                ended_us,
            );
        }
    };

    let status = response.status();
    if !status.is_success() {
        let text = response.text().unwrap_or_default();
        let clipped: String = text.chars().take(300).collect();
        let ended_us = clock.monotonic_micros();
        return (
            StreamRequestRecord::failure(format!("HTTP {}: {clipped}", status.as_u16())),
            started_us,
            ended_us,
        );
    }

    let mut reader = BufReader::new(response);
    let mut line = String::new();
    let mut first_token_us: Option<u64> = None;
    let mut prev_token_us: Option<u64> = None;
    let mut last_token_us: Option<u64> = None;
    let mut itl_ms = Vec::new();
    let mut usage_obj: Option<serde_json::Value> = None;
    let mut stream_error: Option<String> = None;

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                let ended_us = clock.monotonic_micros();
                return (
                    StreamRequestRecord::failure(format!("SSE stream read error: {err}")),
                    started_us,
                    ended_us,
                );
            }
        }
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload == "[DONE]" {
            break;
        }
        if payload.is_empty() {
            continue;
        }
        let now_us = clock.monotonic_micros();
        let event: serde_json::Value = match serde_json::from_str(payload) {
            Ok(v) => v,
            Err(err) => {
                let ended_us = clock.monotonic_micros();
                return (
                    StreamRequestRecord::failure(format!("invalid SSE JSON chunk: {err}")),
                    started_us,
                    ended_us,
                );
            }
        };
        if let Some(err_val) = event.get("error")
            && !err_val.is_null()
        {
            let msg = err_val
                .get("message")
                .and_then(|m| m.as_str())
                .map(String::from)
                .unwrap_or_else(|| err_val.to_string());
            stream_error = Some(msg);
            break;
        }
        if let Some(u) = event.get("usage")
            && !u.is_null()
        {
            usage_obj = Some(u.clone());
        }
        if chunk_carries_token_text(&event) {
            if first_token_us.is_none() {
                first_token_us = Some(now_us);
            } else if let Some(prev) = prev_token_us {
                itl_ms.push((now_us.saturating_sub(prev) as f64) / 1000.0);
            }
            prev_token_us = Some(now_us);
            last_token_us = Some(now_us);
        }
    }

    let ended_us = clock.monotonic_micros();
    if let Some(err) = stream_error {
        return (
            StreamRequestRecord::failure(format!("the server reported an error: {err}")),
            started_us,
            ended_us,
        );
    }
    let (Some(first_us), Some(last_us)) = (first_token_us, last_token_us) else {
        return (
            StreamRequestRecord::failure("the stream carried no token"),
            started_us,
            ended_us,
        );
    };
    let Some(usage) = usage_obj else {
        return (
            StreamRequestRecord::failure("the stream ended without a usage chunk"),
            started_us,
            ended_us,
        );
    };
    let (Some(completion_tokens), Some(prompt_tokens)) = (
        usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        usage
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
    ) else {
        return (
            StreamRequestRecord::failure(format!(
                "the stream ended without integer usage token counts ({usage})"
            )),
            started_us,
            ended_us,
        );
    };

    let ttft_ms = (first_us.saturating_sub(started_us) as f64) / 1000.0;
    // Guarantee strictly positive decode span when multiple tokens arrive within one microsecond in mock tests.
    let raw_e2e_ms = (last_us.saturating_sub(started_us) as f64) / 1000.0;
    let e2e_ms = if completion_tokens > 1 && raw_e2e_ms <= ttft_ms {
        ttft_ms + 0.001
    } else {
        raw_e2e_ms
    };

    (
        StreamRequestRecord {
            ok: true,
            ttft_ms: Some(ttft_ms),
            e2e_ms: Some(e2e_ms),
            itl_ms,
            tokens: Some(completion_tokens),
            prompt_tokens: Some(prompt_tokens),
            error: None,
        },
        started_us,
        ended_us,
    )
}

/// Probe exact `usage.prompt_tokens` reported by the server for `prompt` using a 1-token non-streaming call.
pub(crate) fn probe_prompt_tokens(
    client: &reqwest::blocking::Client,
    host: &str,
    port: u16,
    model: &str,
    prompt: &GeneratedPrompt,
    disable_llama_prompt_cache: bool,
) -> ServeBenchResult<u32> {
    let (route, body) = build_request_body(model, prompt, 1, false, disable_llama_prompt_cache);
    let url = format!("http://{host}:{port}{route}");
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .map_err(ServeBenchError::PromptProbeRequest)?;
    let status = resp.status();
    let text = resp.text().unwrap_or_default();
    if !status.is_success() {
        let clipped: String = text.chars().take(300).collect();
        return Err(ServeBenchError::PromptProbeStatus {
            status: status.as_u16(),
            body: clipped,
        });
    }
    let parsed: serde_json::Value =
        serde_json::from_str(&text).map_err(ServeBenchError::PromptProbeJson)?;
    parsed
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            let clipped: String = text.chars().take(300).collect();
            ServeBenchError::PromptProbeMissingUsage { body: clipped }
        })
}

fn calibrate_fixed_words(
    mut count_tokens: impl FnMut(usize) -> ServeBenchResult<u32>,
    target_tokens: u32,
) -> ServeBenchResult<usize> {
    let mut words = target_tokens as isize;
    let mut last_counted = 0_u32;
    for _ in 0..CALIBRATION_ROUNDS {
        if words < 1 {
            break;
        }
        let counted = count_tokens(words as usize)?;
        last_counted = counted;
        if counted == target_tokens {
            return Ok(words as usize);
        }
        words += (target_tokens as isize) - (counted as isize);
    }
    Err(ServeBenchError::PromptCalibrationFailed {
        target_tokens,
        last_counted,
        words,
    })
}

/// Measure the model tokenizer's words-per-token density on a 512-word mixed prose+code real-usage sample so
/// varied-length `real-usage-v1` prompts hit their target length buckets without overflowing `max_prompt_tokens`.
fn probe_words_per_token_ratio(
    client: &reqwest::blocking::Client,
    cfg: &ServeLevelConfig,
    endpoint: ServeEndpoint,
) -> ServeBenchResult<f64> {
    let sample_words = 512_usize;
    let sample =
        generate_real_usage_prompt(cfg.seed ^ 0xCAFE_BABE, 999_999, sample_words, endpoint);
    let tok_count = probe_prompt_tokens(
        client,
        &cfg.host,
        cfg.port,
        &cfg.model_api_id,
        &sample,
        cfg.disable_llama_prompt_cache,
    )?;
    if tok_count == 0 {
        return Err(ServeBenchError::PromptProbeZeroTokens { sample_words });
    }
    // Punctuation-dense Rust/SQL sections have lower words-per-token than prose; scaling by 0.80 keeps
    // 8192-target mixed prompts right below 8192 tokens across BPE tokenizers.
    let raw_ratio = (sample_words as f64) / (tok_count as f64);
    Ok((raw_ratio * 0.80).clamp(0.25, 1.00))
}

/// Run `count` requests with `concurrency` in flight (closed loop: as soon as one finishes, the worker issues the next).
pub(crate) fn run_closed_loop<F, P>(
    clock: &(dyn Clock + Sync),
    count: u32,
    concurrency: u32,
    issue: F,
    on_progress: P,
) -> (Vec<StreamRequestRecord>, f64)
where
    F: Fn(u32) -> (StreamRequestRecord, u64, u64) + Sync,
    P: Fn(u32, u32, &StreamRequestRecord, f64) + Sync,
{
    if count == 0 {
        return (Vec::new(), 0.0);
    }
    let total = count as usize;
    let workers = (concurrency.max(1).min(count)) as usize;
    let state = Mutex::new((
        0_u32, // next_index
        0_u32, // completed_count
        vec![None::<StreamRequestRecord>; total],
        u64::MAX, // min_start_us
        0_u64,    // max_end_us
    ));
    let loop_start_us = clock.monotonic_micros();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = {
                        let mut guard = state.lock().expect("closed-loop mutex");
                        if guard.0 >= count {
                            return;
                        }
                        let idx = guard.0;
                        guard.0 += 1;
                        idx
                    };
                    let (rec, start_us, end_us) = issue(index);
                    let done_now = {
                        let mut guard = state.lock().expect("closed-loop mutex");
                        guard.1 += 1;
                        guard.3 = guard.3.min(start_us);
                        guard.4 = guard.4.max(end_us);
                        guard.2[index as usize] = Some(rec.clone());
                        guard.1
                    };
                    let elapsed_s = (end_us.saturating_sub(loop_start_us) as f64) / 1_000_000.0;
                    on_progress(done_now, count, &rec, elapsed_s);
                }
            });
        }
    });

    let guard = state.lock().expect("closed-loop final mutex");
    let records: Vec<StreamRequestRecord> = guard
        .2
        .iter()
        .map(|slot| {
            slot.clone()
                .unwrap_or_else(|| StreamRequestRecord::failure("worker did not populate slot"))
        })
        .collect();
    let wall_ms = if guard.4 > guard.3 {
        ((guard.4 - guard.3) as f64) / 1000.0
    } else {
        0.001
    };
    (records, wall_ms)
}

/// Aggregate raw streaming request records into a schema-valid [`ServeAggregate`], failing closed if any
/// request failed or produced fewer tokens than requested.
pub(crate) fn aggregate_serve_records(
    cfg: &ServeLevelConfig,
    records: &[StreamRequestRecord],
    wall_ms: f64,
) -> ServeBenchResult<ServeAggregate> {
    if records.len() != cfg.requests as usize {
        return Err(ServeBenchError::RequestCountMismatch {
            expected: cfg.requests,
            actual: records.len(),
        });
    }
    if !wall_ms.is_finite() || wall_ms <= 0.0 {
        return Err(ServeBenchError::InvalidWallMs { wall_ms });
    }
    if cfg.output_tokens <= 1 {
        return Err(ServeBenchError::InvalidOutputTokens {
            output_tokens: cfg.output_tokens,
        });
    }

    let mut failed_errors = Vec::new();
    let mut ttfts = Vec::with_capacity(records.len());
    let mut tpots = Vec::with_capacity(records.len());
    let mut e2es = Vec::with_capacity(records.len());
    let mut all_itls = Vec::new();
    let mut total_output_tokens = 0_u64;
    let mut prompt_min = u32::MAX;
    let mut prompt_max = 0_u32;

    for (idx, rec) in records.iter().enumerate() {
        if !rec.ok {
            failed_errors.push(
                rec.error
                    .clone()
                    .unwrap_or_else(|| "no error stated".to_string()),
            );
            continue;
        }
        let (Some(ttft), Some(e2e), Some(tokens), Some(p_toks)) =
            (rec.ttft_ms, rec.e2e_ms, rec.tokens, rec.prompt_tokens)
        else {
            return Err(ServeBenchError::MissingRequestMetrics { index: idx });
        };
        if !ttft.is_finite() || ttft < 0.0 || !e2e.is_finite() || e2e <= ttft {
            return Err(ServeBenchError::InvalidRequestWindow {
                index: idx,
                ttft_ms: ttft,
                e2e_ms: e2e,
            });
        }
        if tokens != cfg.output_tokens {
            return Err(ServeBenchError::OutputTokenMismatch {
                index: idx,
                actual: tokens,
                expected: cfg.output_tokens,
            });
        }
        if let ServeWorkload::FixedPromptTokens { prompt_tokens } = &cfg.workload
            && p_toks != *prompt_tokens
        {
            return Err(ServeBenchError::PromptTokenMismatch {
                index: idx,
                actual: p_toks,
                expected: *prompt_tokens,
            });
        }
        let tpot = (e2e - ttft) / f64::from(cfg.output_tokens - 1);
        if !tpot.is_finite() || tpot <= 0.0 {
            return Err(ServeBenchError::NonPositiveTpot {
                index: idx,
                tpot_ms: tpot,
            });
        }
        ttfts.push(ttft);
        tpots.push(tpot);
        e2es.push(e2e);
        all_itls.extend(
            rec.itl_ms
                .iter()
                .copied()
                .filter(|g| g.is_finite() && *g >= 0.0),
        );
        total_output_tokens += u64::from(tokens);
        prompt_min = prompt_min.min(p_toks);
        prompt_max = prompt_max.max(p_toks);
    }

    if !failed_errors.is_empty() {
        return Err(ServeBenchError::TimedRequestsFailed {
            failed: failed_errors.len(),
            total: cfg.requests,
            concurrency: cfg.concurrency,
            first_failure: failed_errors.remove(0),
        });
    }

    let output_tok_s = (total_output_tokens as f64) / (wall_ms / 1000.0);
    let corpus = match &cfg.workload {
        ServeWorkload::RealUsage { .. } => Some(REAL_USAGE_CORPUS_ID.to_string()),
        ServeWorkload::FixedPromptTokens { .. } => None,
    };

    Ok(ServeAggregate {
        concurrency: cfg.concurrency,
        requests: cfg.requests,
        failed_requests: 0,
        wall_ms,
        output_tok_s,
        ttft_ms: PercentileSummary::from_samples(&ttfts)
            .ok_or(ServeBenchError::EmptyMetricSamples { metric: "ttft" })?,
        tpot_ms: PercentileSummary::from_samples(&tpots)
            .ok_or(ServeBenchError::EmptyMetricSamples { metric: "tpot" })?,
        itl_ms: PercentileSummary::from_samples(&all_itls),
        e2e_ms: PercentileSummary::from_samples(&e2es)
            .ok_or(ServeBenchError::EmptyMetricSamples { metric: "e2e" })?,
        corpus,
        prompt_tokens_min: (prompt_min <= prompt_max).then_some(prompt_min),
        prompt_tokens_max: (prompt_min <= prompt_max).then_some(prompt_max),
    })
}

/// Execute prompt calibration, warmup requests (`on_warmed` callback at `warmup_end`), and timed closed-loop
/// measurement requests (`on_timed_progress` callback after every completed timed request).
pub(crate) fn run_serve_level(
    clock: &(dyn Clock + Sync),
    cfg: &ServeLevelConfig,
    on_warmed: impl FnOnce(),
    on_timed_progress: impl Fn(u32, u32, &StreamRequestRecord, f64) + Sync,
) -> ServeBenchResult<ServeLevelRun> {
    let client = build_http_client(cfg.timeout)?;

    enum PreparedWorkload {
        RealUsage {
            lengths: Vec<u32>,
            words_per_token: f64,
            endpoint: ServeEndpoint,
        },
        Fixed {
            words: usize,
        },
    }

    let prepared = match &cfg.workload {
        ServeWorkload::RealUsage {
            prompt_lengths,
            endpoint,
        } => {
            let lengths = if prompt_lengths.is_empty() {
                DEFAULT_REAL_USAGE_PROMPT_LENGTHS.to_vec()
            } else {
                prompt_lengths.clone()
            };
            let ratio = probe_words_per_token_ratio(&client, cfg, *endpoint)?;
            // Preflight-verify that all timed prompts for this cell carry 100% distinct 64-byte prefixes
            // and diverse vocabulary before issuing timed traffic.
            let preview: Vec<GeneratedPrompt> = (0..cfg.requests)
                .map(|idx| {
                    let target_toks = lengths[(idx as usize) % lengths.len()];
                    let target_words = ((f64::from(target_toks) * ratio).round() as usize).max(24);
                    generate_real_usage_prompt(cfg.seed, idx, target_words, *endpoint)
                })
                .collect();
            let quality = analyze_corpus_quality(&preview);
            if cfg.requests > 1 && (quality.unique_prefix_64_ratio - 1.0).abs() > 1e-9 {
                return Err(ServeBenchError::CorpusPrefixCollision {
                    ratio: quality.unique_prefix_64_ratio,
                    vocab: quality.unique_vocab,
                });
            }
            PreparedWorkload::RealUsage {
                lengths,
                words_per_token: ratio,
                endpoint: *endpoint,
            }
        }
        ServeWorkload::FixedPromptTokens { prompt_tokens } => {
            let words = calibrate_fixed_words(
                |n| {
                    let probe = GeneratedPrompt::Completion(
                        generate_calibrated_single_token_prompt(n, PROBE_SEED),
                    );
                    probe_prompt_tokens(
                        &client,
                        &cfg.host,
                        cfg.port,
                        &cfg.model_api_id,
                        &probe,
                        cfg.disable_llama_prompt_cache,
                    )
                },
                *prompt_tokens,
            )?;
            PreparedWorkload::Fixed { words }
        }
    };

    let make_prompt = |index: u32, is_warmup: bool| -> GeneratedPrompt {
        match &prepared {
            PreparedWorkload::RealUsage {
                lengths,
                words_per_token,
                endpoint,
            } => {
                let target_toks = lengths[(index as usize) % lengths.len()];
                let target_words =
                    ((f64::from(target_toks) * *words_per_token).round() as usize).max(24);
                let req_idx = if is_warmup { 1_000_000 + index } else { index };
                generate_real_usage_prompt(cfg.seed, req_idx, target_words, *endpoint)
            }
            PreparedWorkload::Fixed { words } => {
                let seed_offset = if is_warmup {
                    (cfg.seed as i64) - 10_000_000 + i64::from(index)
                } else {
                    (cfg.seed as i64) + i64::from(index)
                };
                GeneratedPrompt::Completion(generate_calibrated_single_token_prompt(
                    *words,
                    seed_offset,
                ))
            }
        }
    };

    if cfg.warmup_requests > 0 {
        let (warm_records, _) = run_closed_loop(
            clock,
            cfg.warmup_requests,
            cfg.concurrency,
            |idx| {
                let prompt = make_prompt(idx, true);
                let (route, body) = build_request_body(
                    &cfg.model_api_id,
                    &prompt,
                    cfg.output_tokens,
                    true,
                    cfg.disable_llama_prompt_cache,
                );
                stream_single_request(&client, clock, &cfg.host, cfg.port, (route, &body))
            },
            |_, _, _, _| {},
        );
        let warm_failures: Vec<&str> = warm_records
            .iter()
            .filter(|r| !r.ok)
            .map(|r| r.error.as_deref().unwrap_or("unknown warmup error"))
            .collect();
        if !warm_failures.is_empty() {
            return Err(ServeBenchError::WarmupRequestsFailed {
                failed: warm_failures.len(),
                total: cfg.warmup_requests,
                first_failure: warm_failures[0].to_string(),
            });
        }
    }

    on_warmed();

    let (timed_records, wall_ms) = run_closed_loop(
        clock,
        cfg.requests,
        cfg.concurrency,
        |idx| {
            let prompt = make_prompt(idx, false);
            let (route, body) = build_request_body(
                &cfg.model_api_id,
                &prompt,
                cfg.output_tokens,
                true,
                cfg.disable_llama_prompt_cache,
            );
            stream_single_request(&client, clock, &cfg.host, cfg.port, (route, &body))
        },
        on_timed_progress,
    );

    let aggregate = aggregate_serve_records(cfg, &timed_records, wall_ms);
    Ok(ServeLevelRun {
        wall_ms,
        requests: timed_records,
        aggregate,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::clock::SystemClock;

    #[derive(Clone, Copy)]
    enum MockBehavior {
        Healthy { output_tokens: u32, chat: bool },
        Fail500OnFourthTimed,
        MidStreamError,
        DropUsageChunk,
    }

    struct MockSseServer {
        port: u16,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl MockSseServer {
        fn start(behavior: MockBehavior) -> Self {
            let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
            let port = server.server_addr().to_ip().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let stream_counter = Arc::new(AtomicUsize::new(0));

            let handle = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    let Ok(Some(mut req)) = server.recv_timeout(Duration::from_millis(50)) else {
                        continue;
                    };
                    let mut body_text = String::new();
                    req.as_reader().read_to_string(&mut body_text).unwrap();
                    let parsed: serde_json::Value =
                        serde_json::from_str(&body_text).unwrap_or_default();
                    let is_stream = parsed
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    // Verify `cache_prompt` is never sent when `disable_llama_prompt_cache == false`.
                    assert!(
                        parsed.get("cache_prompt").is_none(),
                        "unexpected cache_prompt sent to strict server: {parsed}"
                    );

                    let prompt_words = if let Some(p) =
                        parsed.get("prompt").and_then(|v| v.as_str())
                    {
                        p.split_whitespace().count() as u32
                    } else if let Some(msgs) = parsed.get("messages").and_then(|v| v.as_array()) {
                        msgs.iter()
                            .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
                            .map(|s| s.split_whitespace().count() as u32)
                            .sum()
                    } else {
                        0
                    };
                    let prompt_tokens = prompt_words + 1;

                    if !is_stream {
                        let reply = serde_json::json!({
                            "choices": [{"text": "ok"}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": 1,
                                "total_tokens": prompt_tokens + 1,
                            }
                        });
                        let resp = tiny_http::Response::from_string(reply.to_string())
                            .with_status_code(200);
                        let _ = req.respond(resp);
                        continue;
                    }

                    let call_no = stream_counter.fetch_add(1, Ordering::SeqCst) + 1;
                    match behavior {
                        MockBehavior::Fail500OnFourthTimed if call_no == 5 => {
                            let resp = tiny_http::Response::from_string("{\"error\":\"boom\"}")
                                .with_status_code(500);
                            let _ = req.respond(resp);
                            continue;
                        }
                        MockBehavior::MidStreamError => {
                            let sse = "data: {\"choices\":[{\"text\":\"hi\"}]}\n\n\
                                       data: {\"error\":{\"message\":\"gpu fault mid-decode\"}}\n\n";
                            let _ = req.respond(tiny_http::Response::from_string(sse));
                            continue;
                        }
                        MockBehavior::DropUsageChunk => {
                            let sse = "data: {\"choices\":[{\"text\":\"a\"}]}\n\n\
                                       data: {\"choices\":[{\"text\":\"b\"}]}\n\n\
                                       data: [DONE]\n\n";
                            let _ = req.respond(tiny_http::Response::from_string(sse));
                            continue;
                        }
                        MockBehavior::Healthy { .. } | MockBehavior::Fail500OnFourthTimed => {
                            let toks = match behavior {
                                MockBehavior::Healthy { output_tokens, .. } => output_tokens,
                                _ => 4,
                            };
                            let is_chat =
                                matches!(behavior, MockBehavior::Healthy { chat: true, .. });
                            let mut sse = String::new();
                            for idx in 0..toks {
                                let chunk = if is_chat {
                                    serde_json::json!({
                                        "choices": [{"delta": {"content": format!("t{idx} ")}}]
                                    })
                                } else {
                                    serde_json::json!({
                                        "choices": [{"text": format!("t{idx} ")}]
                                    })
                                };
                                sse.push_str(&format!("data: {chunk}\n\n"));
                            }
                            let usage = serde_json::json!({
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": toks,
                                    "total_tokens": prompt_tokens + toks,
                                }
                            });
                            sse.push_str(&format!("data: {usage}\n\ndata: [DONE]\n\n"));
                            let _ = req.respond(tiny_http::Response::from_string(sse));
                        }
                    }
                }
            });
            Self {
                port,
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockSseServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    #[test]
    fn real_usage_sse_client_measures_ttft_itl_and_tail_percentiles_at_c1_and_c4() {
        let clock = SystemClock::start();
        for (concurrency, endpoint, chat) in [
            (1_u32, ServeEndpoint::Completions, false),
            (4_u32, ServeEndpoint::ChatCompletions, true),
        ] {
            let mock = MockSseServer::start(MockBehavior::Healthy {
                output_tokens: 6,
                chat,
            });
            let cfg = ServeLevelConfig {
                host: "127.0.0.1".into(),
                port: mock.port,
                model_api_id: "qwen4-test".into(),
                concurrency,
                output_tokens: 6,
                warmup_requests: 2,
                requests: 20,
                disable_llama_prompt_cache: false,
                timeout: Duration::from_secs(10),
                seed: 7,
                workload: ServeWorkload::RealUsage {
                    prompt_lengths: vec![64, 128, 256],
                    endpoint,
                },
            };
            let progress_calls = AtomicUsize::new(0);
            let run = run_serve_level(
                &clock,
                &cfg,
                || {},
                |_done, _tot, _rec, _el| {
                    progress_calls.fetch_add(1, Ordering::SeqCst);
                },
            )
            .unwrap();
            assert_eq!(progress_calls.load(Ordering::SeqCst), 20);
            let agg = run.aggregate.expect("clean aggregate");
            assert_eq!(agg.concurrency, concurrency);
            assert_eq!(agg.requests, 20);
            assert_eq!(agg.failed_requests, 0);
            assert!(agg.output_tok_s > 0.0);
            assert!(agg.ttft_ms.p99.is_some(), "20 requests must yield TTFT p99");
            let itl = agg
                .itl_ms
                .expect("100 ITL samples must yield ITL percentiles");
            assert!(itl.p99.is_some(), "100 ITL samples must yield ITL p99");
            assert_eq!(agg.corpus.as_deref(), Some(REAL_USAGE_CORPUS_ID));
            assert!(
                agg.prompt_tokens_max.unwrap() > agg.prompt_tokens_min.unwrap(),
                "varied prompt lengths must produce distinct prompt token counts"
            );
        }
    }

    #[test]
    fn failed_or_truncated_requests_are_never_silently_dropped() {
        let clock = SystemClock::start();

        // 1. Mid-stream HTTP 500 on one timed request fails closed with exact count.
        let mock_500 = MockSseServer::start(MockBehavior::Fail500OnFourthTimed);
        let cfg = ServeLevelConfig {
            host: "127.0.0.1".into(),
            port: mock_500.port,
            model_api_id: "m".into(),
            concurrency: 2,
            output_tokens: 4,
            warmup_requests: 1,
            requests: 6,
            disable_llama_prompt_cache: false,
            timeout: Duration::from_secs(5),
            seed: 1,
            workload: ServeWorkload::FixedPromptTokens { prompt_tokens: 32 },
        };
        let run = run_serve_level(&clock, &cfg, || {}, |_, _, _, _| {}).unwrap();
        let err = run
            .aggregate
            .expect_err("HTTP 500 must fail aggregate")
            .to_string();
        assert!(
            err.contains("1 of 6 requests failed at concurrency 2") && err.contains("HTTP 500"),
            "unexpected error: {err}"
        );

        // 2. Mid-stream SSE error payload fails warmup immediately.
        let mock_err = MockSseServer::start(MockBehavior::MidStreamError);
        let mut cfg_err = cfg.clone();
        cfg_err.port = mock_err.port;
        let warm_err = run_serve_level(&clock, &cfg_err, || {}, |_, _, _, _| {}).unwrap_err();
        assert!(
            warm_err.to_string().contains("gpu fault mid-decode"),
            "{warm_err}"
        );

        // 3. Missing usage chunk is caught rather than misreported.
        let mock_no_usage = MockSseServer::start(MockBehavior::DropUsageChunk);
        let mut cfg_no_usage = cfg;
        cfg_no_usage.port = mock_no_usage.port;
        cfg_no_usage.warmup_requests = 0;
        let run_no_usage = run_serve_level(&clock, &cfg_no_usage, || {}, |_, _, _, _| {}).unwrap();
        let err_no_usage = run_no_usage
            .aggregate
            .expect_err("missing usage must fail")
            .to_string();
        assert!(
            err_no_usage.contains("without a usage chunk"),
            "{err_no_usage}"
        );
    }
}
