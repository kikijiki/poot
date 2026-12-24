//! Pure-Rust serving benchmark runner:
//! 1. `run_serve_cell_stdout` (`poot-orchestrator serve-cell`): executes a single serving cell and prints
//!    one JSON result line on stdout (used when `benchmarks/runners.toml` routes `serve_cmd` here).
//! 2. `run_native_serve_sweep` (`poot-orchestrator local` and on-pod `poot-orchestrator bench-worker`):
//!    executes multi-cell, multi-repeat persistent-server sweeps (`real-usage-serve` and `serve-throughput`)
//!    100% in Rust with zero Python invocations, writing schema-valid `env.json`, `results.jsonl`,
//!    `report.md`, and live `progress.json` snapshots.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Duration;

use ring::digest::{SHA256, digest};
use serde::Deserialize;

use super::adapters::{RunningServer, ServeFramework, ServerLaunchSpec};
use super::client::{ServeLevelConfig, ServeWorkload, run_serve_level};
use super::corpus::{DEFAULT_REAL_USAGE_PROMPT_LENGTHS, ServeEndpoint};
use super::observer::{
    DEFAULT_DEVICE_LOCKS, DeviceLockGuard, LiveObserver, SysfsThermalGate,
    check_large_model_memory_guard, children_major_faults, read_host_cpu_jiffies, read_loadavg_1m,
    read_mem_available_bytes, resolve_weight_files, wait_for_quiet_host, warm_page_cache,
};
use super::{ServeBenchError, ServeBenchResult};
use crate::clock::{Clock, iso_from_secs};
use crate::progress::{
    BenchPhase, BenchTarget, ContentionSnapshot, LatestMetricsSnapshot, LiveBenchProgress,
    StepEtaInput, estimate_isl_curve_eta, estimate_step_eta,
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const OBSERVER_INTERVAL_MS: u64 = 50;

/// Single-cell CLI parameters (`poot-orchestrator serve-cell`).
#[derive(Debug, Clone)]
pub(crate) struct ServeCellRequest {
    pub(crate) framework: ServeFramework,
    pub(crate) server_bin: String,
    pub(crate) model_dir: PathBuf,
    pub(crate) precision: String,
    pub(crate) backend: String,
    pub(crate) concurrency: u32,
    pub(crate) prompt_tokens: Option<u32>,
    pub(crate) prompt_lengths: Vec<u32>,
    pub(crate) endpoint: ServeEndpoint,
    pub(crate) output_tokens: u32,
    pub(crate) warmup_requests: u32,
    pub(crate) requests: u32,
    pub(crate) gpu_mem_util: f64,
    pub(crate) override_tensor: Option<String>,
}

/// Run a single serving cell (compatible with `benchmarks/runners.toml` `serve_cmd`) and print one JSON object.
pub(crate) fn run_serve_cell_stdout(
    clock: &(dyn Clock + Sync),
    req: &ServeCellRequest,
) -> ServeBenchResult<()> {
    let workload = if !req.prompt_lengths.is_empty() {
        ServeWorkload::RealUsage {
            prompt_lengths: req.prompt_lengths.clone(),
            endpoint: req.endpoint,
        }
    } else {
        ServeWorkload::FixedPromptTokens {
            prompt_tokens: req.prompt_tokens.unwrap_or(512),
        }
    };

    let spec = ServerLaunchSpec {
        framework: req.framework,
        server_bin: req.server_bin.clone(),
        model_path: req.model_dir.clone(),
        precision: req.precision.clone(),
        backend: req.backend.clone(),
        concurrency: req.concurrency,
        max_prompt_tokens: workload.max_prompt_tokens(),
        output_tokens: req.output_tokens,
        gpu_mem_util: req.gpu_mem_util,
        override_tensor: req.override_tensor.clone(),
        health_timeout: None,
    };

    let emit_mark = |event: &str| {
        let secs = clock.now().as_secs() as f64;
        eprintln!("POOT_BENCH_MARK {event} {secs:.6}");
    };

    let result: ServeBenchResult<serde_json::Value> = (|| {
        let mut server = RunningServer::spawn(&spec)?;
        server.wait_healthy(clock, &spec)?;
        emit_mark("load_end");
        let meta = server.query_metadata(&spec)?;
        let level_cfg = ServeLevelConfig {
            host: "127.0.0.1".into(),
            port: server.port,
            model_api_id: meta.model_api_id.clone(),
            concurrency: req.concurrency,
            output_tokens: req.output_tokens,
            warmup_requests: req.warmup_requests,
            requests: req.requests,
            disable_llama_prompt_cache: req.framework == ServeFramework::Llamacpp,
            timeout: REQUEST_TIMEOUT,
            seed: 0,
            workload: workload.clone(),
        };
        let level = run_serve_level(
            clock,
            &level_cfg,
            || emit_mark("warmup_end"),
            |_, _, _, _| {},
        )?;
        server.shutdown(clock);

        let mut out = serde_json::Map::new();
        out.insert(
            "framework".into(),
            serde_json::json!(req.framework.as_str()),
        );
        out.insert("precision".into(), serde_json::json!(meta.precision));
        out.insert("mode".into(), serde_json::json!("serve"));
        out.insert("concurrency".into(), serde_json::json!(req.concurrency));
        out.insert(
            "prompt_tokens".into(),
            serde_json::json!(
                req.prompt_tokens
                    .unwrap_or_else(|| workload.max_prompt_tokens())
            ),
        );
        out.insert("output_tokens".into(), serde_json::json!(req.output_tokens));
        out.insert("server_slots".into(), serde_json::json!(meta.server_slots));
        out.insert("backend".into(), serde_json::json!(meta.backend));
        out.insert("caveats".into(), serde_json::json!(meta.caveats));
        if let Some(fv) = meta.framework_version {
            out.insert("framework_version".into(), serde_json::json!(fv));
        }
        if let Some(id_map) = meta.poot_identity {
            for (k, v) in id_map {
                out.insert(k, v);
            }
        }
        out.insert("wall_ms".into(), serde_json::json!(level.wall_ms));
        out.insert("requests".into(), serde_json::to_value(&level.requests)?);
        Ok(serde_json::Value::Object(out))
    })();

    match result {
        Ok(val) => {
            println!("{}", serde_json::to_string(&val)?);
            Ok(())
        }
        Err(err) => {
            println!(
                "{}",
                serde_json::json!({
                    "framework": req.framework.as_str(),
                    "mode": "serve",
                    "error": err.to_string(),
                })
            );
            std::process::exit(1);
        }
    }
}

// --------------------------------------------------------------------------------------------------
// Full Rust-Native Serving Sweep (`poot-orchestrator local` and on-pod `poot-orchestrator bench-worker`)
// --------------------------------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct FullManifest {
    #[serde(default)]
    suite: ManifestSuite,
    #[serde(default)]
    model: Vec<ManifestModelEntry>,
    #[serde(default)]
    scenario: Vec<ManifestScenarioEntry>,
}

#[derive(Debug, Default, Deserialize)]
struct ManifestSuite {
    models_dir: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestModelEntry {
    id: String,
    #[serde(default)]
    local_dir: Option<String>,
    #[serde(default)]
    weights_file: Option<String>,
    #[serde(default)]
    hf_revision: Option<String>,
    #[serde(default)]
    match_precision: Option<String>,
    #[serde(default)]
    frameworks: BTreeMap<String, ManifestFrameworkCfg>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ManifestFrameworkCfg {
    #[serde(default = "default_true")]
    support: bool,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    precision: Option<String>,
    #[serde(default)]
    caveat: Option<String>,
    #[serde(default)]
    override_tensor: Option<String>,
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestScenarioEntry {
    id: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    concurrencies: Vec<u32>,
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    prompt_lengths: Vec<u32>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    output_tokens: Option<u32>,
    #[serde(default)]
    warmup_requests: Option<u32>,
    #[serde(default)]
    requests: Option<u32>,
    #[serde(default)]
    unsupported: BTreeMap<String, String>,
}

/// Parameters for a native Rust serving benchmark sweep (`local` or on-pod `bench-worker`).
#[derive(Debug, Clone)]
pub(crate) struct NativeServeSweepConfig {
    pub(crate) manifest_path: PathBuf,
    pub(crate) models_dir: Option<PathBuf>,
    pub(crate) results_dir: PathBuf,
    pub(crate) run_id: Option<String>,
    pub(crate) plan_id: Option<String>,
    pub(crate) target: BenchTarget,
    pub(crate) model_filter: Vec<String>,
    pub(crate) scenario_filter: Option<String>,
    pub(crate) framework_filter: Vec<ServeFramework>,
    pub(crate) concurrency_filter: Option<u32>,
    pub(crate) backend: String,
    pub(crate) repeats: u32,
    pub(crate) skip_repeats: Vec<u32>,
    pub(crate) requests_override: Option<u32>,
    pub(crate) warmup_requests_override: Option<u32>,
    pub(crate) output_tokens_override: Option<u32>,
    pub(crate) prompt_lengths_override: Vec<u32>,
    pub(crate) hold_locks: bool,
    pub(crate) thermal_timeout: Duration,
    pub(crate) quiet_wait: Duration,
    pub(crate) poot_serve_bin: Option<PathBuf>,
    pub(crate) llama_server_bin: Option<PathBuf>,
    pub(crate) vllm_python_bin: Option<PathBuf>,
}

/// Summary returned after completing a native Rust serving sweep.
#[derive(Debug, Clone)]
pub(crate) struct NativeSweepOutcome {
    pub(crate) run_dirs: Vec<PathBuf>,
    pub(crate) ok_rows: usize,
    pub(crate) error_rows: usize,
    pub(crate) unsupported_rows: usize,
}

#[derive(Debug, Clone)]
struct PlannedServeCell {
    model: ManifestModelEntry,
    scenario_id: String,
    framework_name: String,
    framework: Option<ServeFramework>,
    fw_cfg: ManifestFrameworkCfg,
    concurrency: u32,
    workload: ServeWorkload,
    prompt_tokens_headline: u32,
    output_tokens: u32,
    warmup_requests: u32,
    requests: u32,
}

/// Check whether `scenario_id` in `manifest_path` is a `kind = "serve"` scenario.
pub(crate) fn is_serve_scenario_in_manifest(
    manifest_path: &Path,
    scenario_id: &str,
) -> ServeBenchResult<bool> {
    let text =
        std::fs::read_to_string(manifest_path).map_err(|source| ServeBenchError::ReadManifest {
            path: manifest_path.to_path_buf(),
            source,
        })?;
    let parsed: FullManifest =
        toml::from_str(&text).map_err(|source| ServeBenchError::ParseManifest {
            path: manifest_path.to_path_buf(),
            source,
        })?;
    Ok(parsed
        .scenario
        .iter()
        .any(|s| s.id == scenario_id && s.kind.as_deref() == Some("serve")))
}

/// Execute a full persistent-server benchmark sweep (`real-usage-serve` / `serve-throughput`) in pure Rust.
pub(crate) fn run_native_serve_sweep(
    clock: &(dyn Clock + Sync),
    cfg: &NativeServeSweepConfig,
    mut on_log: impl FnMut(&str),
) -> ServeBenchResult<NativeSweepOutcome> {
    let manifest_text = std::fs::read_to_string(&cfg.manifest_path).map_err(|source| {
        ServeBenchError::ReadManifest {
            path: cfg.manifest_path.clone(),
            source,
        }
    })?;
    let manifest: FullManifest =
        toml::from_str(&manifest_text).map_err(|source| ServeBenchError::ParseManifest {
            path: cfg.manifest_path.clone(),
            source,
        })?;

    let models_dir = cfg
        .models_dir
        .clone()
        .or_else(|| std::env::var("POOT_MODELS_DIR").ok().map(PathBuf::from))
        .or_else(|| manifest.suite.models_dir.as_ref().map(PathBuf::from))
        .ok_or(ServeBenchError::MissingModelsDir)?;

    let planned_cells = plan_serve_cells(&manifest, cfg)?;
    if planned_cells.is_empty() {
        return Err(ServeBenchError::NoMatchingServeCells {
            models: cfg.model_filter.clone(),
            scenario: cfg.scenario_filter.clone(),
            concurrency: cfg.concurrency_filter,
        });
    }

    // Stage a private copy of `poot-serve` once before the sweep (matching POOT-1508 binary provenance rule).
    let stage_temp = crate::progress::OwnedTempDir::new("poot-serve-stage")?;
    let staged_poot = stage_poot_serve_binary(cfg, stage_temp.path())?;

    let repeats = cfg.repeats.max(1);
    let mut run_dirs = Vec::new();
    let mut ok_rows = 0_usize;
    let mut error_rows = 0_usize;
    let mut unsupported_rows = 0_usize;

    let env_probe = capture_host_env(clock, &cfg.manifest_path)?;
    let base_run_id = cfg
        .run_id
        .clone()
        .unwrap_or_else(|| default_run_id(&env_probe, &cfg.model_filter, &cfg.backend));
    let side_id = cfg.plan_id.clone().unwrap_or_else(|| base_run_id.clone());

    let progress = Mutex::new(LiveBenchProgress::new(
        &base_run_id,
        cfg.plan_id.clone(),
        cfg.target,
        iso_from_secs(clock.now().as_secs()),
        repeats,
        planned_cells.len() as u32,
    ));
    let sweep_start = clock.monotonic();
    let mut completed_repeats = 0_u32;
    let mut completed_repeats_secs = 0.0_f64;

    for repeat in 1..=repeats {
        if cfg.skip_repeats.contains(&repeat) {
            on_log(&format!(
                "[run] repeat {repeat}/{repeats}: skipped (already gathered)"
            ));
            continue;
        }
        let repeat_start = clock.monotonic();
        let env_json = capture_host_env(clock, &cfg.manifest_path)?;
        if env_json.get("gpu_name").and_then(|v| v.as_str()).is_none() {
            return Err(ServeBenchError::NoAcceleratorDetected { repeat, repeats });
        }
        let gpu_name = env_json
            .get("gpu_name")
            .and_then(|v| v.as_str())
            .map(String::from);

        let repeat_id = if repeats == 1 {
            base_run_id.clone()
        } else {
            format!("{base_run_id}-r{repeat}")
        };
        let run_dir = cfg.results_dir.join(&repeat_id);
        std::fs::create_dir_all(&run_dir)?;
        std::fs::write(
            run_dir.join("env.json"),
            format!("{}\n", serde_json::to_string_pretty(&env_json)?),
        )?;
        on_log(&format!("[run] repeat {repeat}/{repeats}: {repeat_id}"));

        let mut completed_cells_secs = 0.0_f64;
        let mut rows_this_repeat = Vec::new();
        let results_jsonl_path = run_dir.join("results.jsonl");
        std::fs::write(&results_jsonl_path, "")?;

        for (idx, cell) in planned_cells.iter().enumerate() {
            let completed_cells_in_repeat = idx as u32;
            let cell_no = (idx + 1) as u32;
            let cell_start = clock.monotonic();
            let label = format!(
                "{} / {} x{} / {}",
                cell.model.id, cell.scenario_id, cell.concurrency, cell.framework_name
            );
            on_log(&format!("[run] {label} ..."));

            {
                let mut p = progress.lock().expect("progress mutex");
                p.repeat_current = repeat;
                p.cell_current = cell_no;
                p.model = Some(cell.model.id.clone());
                p.scenario = Some(cell.scenario_id.clone());
                p.framework = Some(cell.framework_name.clone());
                p.backend =
                    (cell.framework == Some(ServeFramework::Poot)).then(|| cfg.backend.clone());
                p.concurrency = Some(cell.concurrency);
                p.step_unit = Some("request".into());
                p.step_current = Some(0);
                p.step_total = Some(cell.requests);
                p.current_isl = None;
                p.phase = BenchPhase::Starting;
                p.phase_detail = Some(format!("preparing {label}"));
                p.updated_at_utc = iso_from_secs(clock.now().as_secs());
                p.elapsed_secs = clock
                    .monotonic()
                    .saturating_duration_since(sweep_start)
                    .as_secs_f64();
                let _ = p.write_for_run(&cfg.results_dir, Some(&run_dir), &side_id);
            }

            let row = execute_single_planned_cell(
                clock,
                cfg,
                &models_dir,
                gpu_name.as_deref(),
                staged_poot.as_ref(),
                cell,
                &run_dir,
                &side_id,
                sweep_start,
                &progress,
                StepEtaContext {
                    cell_current: cell_no,
                    cell_total: planned_cells.len() as u32,
                    completed_cells_in_repeat,
                    completed_cells_elapsed_secs: completed_cells_secs,
                    repeat_current: repeat,
                    repeat_total: repeats,
                    completed_repeats,
                    completed_repeats_elapsed_secs: completed_repeats_secs,
                },
                &mut on_log,
            );

            match row.get("status").and_then(|s| s.as_str()) {
                Some("ok") => {
                    ok_rows += 1;
                    let tok_s = row
                        .get("output_tok_s")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let ttft = row.get("ttft_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let anon_gib = row
                        .get("peak_rss_anon_bytes")
                        .and_then(|v| v.as_u64())
                        .map(|b| (b as f64) / ((1_u64 << 30) as f64))
                        .unwrap_or(0.0);
                    let file_gib = row
                        .get("peak_rss_file_bytes")
                        .and_then(|v| v.as_u64())
                        .map(|b| (b as f64) / ((1_u64 << 30) as f64))
                        .unwrap_or(0.0);
                    on_log(&format!(
                        "      -> ok  {tok_s:.2} tok/s  ttft_p50={ttft:.1}ms  rss_anon={anon_gib:.2}GiB  rss_file={file_gib:.2}GiB"
                    ));
                }
                Some("unsupported") => {
                    unsupported_rows += 1;
                    let reason = row.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                    on_log(&format!("      -> unsupported ({reason})"));
                }
                _ => {
                    error_rows += 1;
                    let reason = row.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                    on_log(&format!("      -> error ({reason})"));
                }
            }

            {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&results_jsonl_path)?;
                writeln!(f, "{}", serde_json::to_string(&row)?)?;
            }
            rows_this_repeat.push(row);

            let cell_dt = clock
                .monotonic()
                .saturating_duration_since(cell_start)
                .as_secs_f64();
            completed_cells_secs += cell_dt;
        }

        let report_md = render_serve_report_md(&env_json, &rows_this_repeat);
        std::fs::write(run_dir.join("report.md"), &report_md)?;
        on_log(&format!(
            "run complete: {} ({} rows)",
            run_dir.display(),
            rows_this_repeat.len()
        ));
        run_dirs.push(run_dir);

        completed_repeats += 1;
        completed_repeats_secs += clock
            .monotonic()
            .saturating_duration_since(repeat_start)
            .as_secs_f64();
    }

    {
        let mut p = progress.lock().expect("progress final mutex");
        p.phase = BenchPhase::Done;
        p.phase_detail = Some("all repeats complete".into());
        p.eta_secs = Some(0.0);
        p.updated_at_utc = iso_from_secs(clock.now().as_secs());
        p.elapsed_secs = clock
            .monotonic()
            .saturating_duration_since(sweep_start)
            .as_secs_f64();
        let _ = p.write_for_run(
            &cfg.results_dir,
            run_dirs.last().map(PathBuf::as_path),
            &side_id,
        );
    }

    Ok(NativeSweepOutcome {
        run_dirs,
        ok_rows,
        error_rows,
        unsupported_rows,
    })
}

#[derive(Debug, Clone, Copy)]
struct StepEtaContext {
    cell_current: u32,
    cell_total: u32,
    completed_cells_in_repeat: u32,
    completed_cells_elapsed_secs: f64,
    repeat_current: u32,
    repeat_total: u32,
    completed_repeats: u32,
    completed_repeats_elapsed_secs: f64,
}

#[derive(Debug, Clone)]
struct StagedBinary {
    path: PathBuf,
    sha256: String,
}

fn sha256_file(path: &Path) -> ServeBenchResult<String> {
    let bytes = std::fs::read(path).map_err(|source| ServeBenchError::ReadBinaryDigest {
        path: path.to_path_buf(),
        source,
    })?;
    let d = digest(&SHA256, &bytes);
    let mut hex = String::with_capacity(64);
    for b in d.as_ref() {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn which_executable(name_or_path: &str) -> Option<PathBuf> {
    let candidate = Path::new(name_or_path);
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return candidate.is_file().then(|| candidate.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(name_or_path);
        if full.is_file() {
            return Some(full);
        }
    }
    None
}

fn stage_poot_serve_binary(
    cfg: &NativeServeSweepConfig,
    stage_root: &Path,
) -> ServeBenchResult<Option<StagedBinary>> {
    let poot_requested =
        cfg.framework_filter.is_empty() || cfg.framework_filter.contains(&ServeFramework::Poot);
    if !poot_requested {
        return Ok(None);
    }
    let raw = cfg
        .poot_serve_bin
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| ServeFramework::Poot.default_binary());
    let Some(resolved) = which_executable(&raw) else {
        if cfg.framework_filter.contains(&ServeFramework::Poot) {
            return Err(ServeBenchError::MissingPootServeBinary { binary: raw });
        }
        return Ok(None);
    };
    let src_sha = sha256_file(&resolved)?;
    let dest = stage_root.join("poot-serve");
    std::fs::copy(&resolved, &dest)?;
    let dst_sha = sha256_file(&dest)?;
    if src_sha != dst_sha {
        return Err(ServeBenchError::StagedBinaryDigestMismatch {
            staged: dst_sha,
            original: src_sha,
        });
    }
    Ok(Some(StagedBinary {
        path: dest,
        sha256: dst_sha,
    }))
}

fn plan_serve_cells(
    manifest: &FullManifest,
    cfg: &NativeServeSweepConfig,
) -> ServeBenchResult<Vec<PlannedServeCell>> {
    let all_fw_names = ["poot", "vllm", "llamacpp"];
    let mut cells = Vec::new();
    for model in &manifest.model {
        if !cfg.model_filter.is_empty() && !cfg.model_filter.iter().any(|m| m == &model.id) {
            continue;
        }
        for scen in &manifest.scenario {
            if scen.kind.as_deref() != Some("serve") {
                continue;
            }
            if let Some(wanted_scen) = &cfg.scenario_filter
                && &scen.id != wanted_scen
            {
                continue;
            }
            let concurrencies = if scen.concurrencies.is_empty() {
                vec![1]
            } else {
                scen.concurrencies.clone()
            };
            for concurrency in concurrencies {
                if let Some(wanted_c) = cfg.concurrency_filter
                    && concurrency != wanted_c
                {
                    continue;
                }
                for fw_name in all_fw_names {
                    let parsed_fw = ServeFramework::parse(fw_name).ok();
                    if !cfg.framework_filter.is_empty()
                        && !parsed_fw.is_some_and(|f| cfg.framework_filter.contains(&f))
                    {
                        continue;
                    }
                    let mut fw_cfg = model.frameworks.get(fw_name).cloned().unwrap_or_else(|| {
                        ManifestFrameworkCfg {
                            support: false,
                            reason: Some(format!("not declared for {fw_name} in manifest")),
                            ..ManifestFrameworkCfg::default()
                        }
                    });
                    if let Some(unsup_reason) = scen.unsupported.get(fw_name) {
                        fw_cfg.support = false;
                        fw_cfg.reason = Some(unsup_reason.clone());
                    }

                    let endpoint = match scen.endpoint.as_deref() {
                        Some("chat") | Some("chat_completions") => ServeEndpoint::ChatCompletions,
                        _ => ServeEndpoint::Completions,
                    };
                    let lengths = if !cfg.prompt_lengths_override.is_empty() {
                        cfg.prompt_lengths_override.clone()
                    } else {
                        scen.prompt_lengths.clone()
                    };
                    let (workload, headline_prompt) =
                        if !lengths.is_empty() || scen.id == "real-usage-serve" {
                            let ls = if lengths.is_empty() {
                                DEFAULT_REAL_USAGE_PROMPT_LENGTHS.to_vec()
                            } else {
                                lengths
                            };
                            let max_l = ls.iter().copied().max().unwrap_or(8192);
                            (
                                ServeWorkload::RealUsage {
                                    prompt_lengths: ls,
                                    endpoint,
                                },
                                max_l,
                            )
                        } else {
                            let pt = scen.prompt_tokens.unwrap_or(512);
                            (ServeWorkload::FixedPromptTokens { prompt_tokens: pt }, pt)
                        };

                    let output_tokens = cfg
                        .output_tokens_override
                        .or(scen.output_tokens)
                        .unwrap_or(128);
                    let warmup_requests = cfg
                        .warmup_requests_override
                        .or(scen.warmup_requests)
                        .unwrap_or(2);
                    let requests = cfg.requests_override.or(scen.requests).unwrap_or(20);

                    cells.push(PlannedServeCell {
                        model: model.clone(),
                        scenario_id: scen.id.clone(),
                        framework_name: fw_name.to_string(),
                        framework: parsed_fw,
                        fw_cfg,
                        concurrency,
                        workload,
                        prompt_tokens_headline: headline_prompt,
                        output_tokens,
                        warmup_requests,
                        requests,
                    });
                }
            }
        }
    }
    Ok(cells)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-cell execution threads clock, config, staging, progress mutex, and ETA context cleanly"
)]
fn execute_single_planned_cell(
    clock: &(dyn Clock + Sync),
    cfg: &NativeServeSweepConfig,
    models_dir: &Path,
    device_name: Option<&str>,
    staged_poot: Option<&StagedBinary>,
    cell: &PlannedServeCell,
    run_dir: &Path,
    side_id: &str,
    sweep_start: crate::clock::Tick,
    progress: &Mutex<LiveBenchProgress>,
    eta_ctx: StepEtaContext,
    on_log: &mut dyn FnMut(&str),
) -> serde_json::Value {
    let precision = cell
        .fw_cfg
        .precision
        .clone()
        .or_else(|| cell.model.match_precision.clone())
        .unwrap_or_else(|| "bf16".into());

    let mut caveats = Vec::new();
    if let Some(c) = &cell.fw_cfg.caveat {
        caveats.push(c.clone());
    }
    if let (Some(fp), Some(mp)) = (&cell.fw_cfg.precision, &cell.model.match_precision)
        && fp != mp
    {
        caveats.push(format!("precision {fp} != matched target {mp}"));
    }

    let mut base = serde_json::Map::new();
    base.insert("framework".into(), serde_json::json!(cell.framework_name));
    base.insert("model".into(), serde_json::json!(cell.model.id));
    base.insert("precision".into(), serde_json::json!(precision));
    base.insert("scenario".into(), serde_json::json!(cell.scenario_id));
    base.insert("concurrency".into(), serde_json::json!(cell.concurrency));
    if let Some(rev) = &cell.model.hf_revision {
        base.insert("weights_revision".into(), serde_json::json!(rev));
    }

    if !cell.fw_cfg.support {
        base.insert("status".into(), serde_json::json!("unsupported"));
        base.insert(
            "reason".into(),
            serde_json::json!(
                cell.fw_cfg
                    .reason
                    .clone()
                    .unwrap_or_else(|| "unsupported".into())
            ),
        );
        base.insert("caveats".into(), serde_json::json!(caveats));
        return serde_json::Value::Object(base);
    }

    let Some(fw) = cell.framework else {
        base.insert("status".into(), serde_json::json!("unsupported"));
        base.insert(
            "reason".into(),
            serde_json::json!(format!("no server adapter for {}", cell.framework_name)),
        );
        return serde_json::Value::Object(base);
    };

    let model_path = resolve_manifest_model_path(models_dir, &cell.model);
    let server_bin = match fw {
        ServeFramework::Poot => match staged_poot {
            Some(s) => {
                base.insert("binary_sha256".into(), serde_json::json!(s.sha256));
                base.insert("staged_sha256".into(), serde_json::json!(s.sha256));
                s.path.to_string_lossy().into_owned()
            }
            None => cfg
                .poot_serve_bin
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| fw.default_binary()),
        },
        ServeFramework::Llamacpp => cfg
            .llama_server_bin
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| fw.default_binary()),
        ServeFramework::Vllm => cfg
            .vllm_python_bin
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| fw.default_binary()),
    };
    base.insert(
        "device".into(),
        device_name.map_or(serde_json::Value::Null, |d| serde_json::json!(d)),
    );
    if fw == ServeFramework::Poot {
        base.insert("backend".into(), serde_json::json!(cfg.backend));
    }

    let update_prog = |phase: BenchPhase, detail: String| {
        if let Ok(mut p) = progress.lock() {
            p.phase = phase;
            p.phase_detail = Some(detail);
            p.updated_at_utc = iso_from_secs(clock.now().as_secs());
            p.elapsed_secs = clock
                .monotonic()
                .saturating_duration_since(sweep_start)
                .as_secs_f64();
            let _ = p.write_for_run(&cfg.results_dir, Some(run_dir), side_id);
        }
    };

    // 1. Thermal start gate (no device lock held during cooldown!).
    let thermal_gate = SysfsThermalGate::detect(Path::new("/sys/class/hwmon"));
    let (start_thermal, waited_thermal_s) = if thermal_gate.is_available() {
        match thermal_gate.wait_until_cool(clock, cfg.thermal_timeout, |snap, waited| {
            if let Ok(mut p) = progress.lock() {
                p.phase = BenchPhase::Cooling;
                p.phase_detail = Some(format!("thermal gate ({waited:.0}s)"));
                p.thermal = snap.clone();
                p.updated_at_utc = iso_from_secs(clock.now().as_secs());
                p.elapsed_secs = clock
                    .monotonic()
                    .saturating_duration_since(sweep_start)
                    .as_secs_f64();
                let _ = p.write_for_run(&cfg.results_dir, Some(run_dir), side_id);
            }
        }) {
            Ok(pair) => pair,
            Err(err) => {
                base.insert("status".into(), serde_json::json!("error"));
                base.insert("failure".into(), serde_json::json!("thermal-never-cooled"));
                base.insert("reason".into(), serde_json::json!(err.to_string()));
                return serde_json::Value::Object(base);
            }
        }
    } else {
        (crate::progress::ThermalSnapshot::default(), 0.0)
    };

    // 2. Quiet-host check (no device lock held!).
    update_prog(
        BenchPhase::QuietWait,
        "checking foreign host CPU load".into(),
    );
    let (is_quiet, pre_share) = wait_for_quiet_host(clock, cfg.quiet_wait).unwrap_or((true, 0.0));
    if let Ok(mut p) = progress.lock() {
        p.contention = ContentionSnapshot {
            cpu_foreign_pct: Some((pre_share * 10000.0).round() / 100.0),
            gpu_foreign: false,
            contended: !is_quiet,
            discarded_attempts: 0,
        };
    }
    if !is_quiet {
        base.insert("status".into(), serde_json::json!("error"));
        base.insert(
            "reason".into(),
            serde_json::json!(format!(
                "host not quiet before the run: foreign CPU share {:.1}%",
                pre_share * 100.0
            )),
        );
        return serde_json::Value::Object(base);
    }

    // 3. Strix Halo >= 48 GiB MemAvailable preflight guard for >= 20B local checkpoints.
    if cfg.target == BenchTarget::Local
        && cell.model.local_dir.is_some()
        && let Some(mem_avail) = read_mem_available_bytes(Path::new("/proc/meminfo"))
    {
        let weight_bytes = resolve_weight_files(&model_path)
            .ok()
            .map(|files| {
                files
                    .iter()
                    .filter_map(|f| f.metadata().ok().map(|m| m.len()))
                    .sum::<u64>()
            })
            .unwrap_or(0);
        if let Err(guard_err) =
            check_large_model_memory_guard(&cell.model.id, weight_bytes, mem_avail)
        {
            base.insert("status".into(), serde_json::json!("error"));
            base.insert("reason".into(), serde_json::json!(guard_err.to_string()));
            return serde_json::Value::Object(base);
        }
    }

    // 4. Acquire `/tmp/poot-gpu.lock` then `/tmp/poot-heavy.lock` strictly inside it.
    let lock_paths: Vec<PathBuf> = if cfg.hold_locks {
        DEFAULT_DEVICE_LOCKS.iter().map(PathBuf::from).collect()
    } else {
        Vec::new()
    };
    if !lock_paths.is_empty() {
        update_prog(
            BenchPhase::Locking,
            "acquiring /tmp/poot-gpu.lock and /tmp/poot-heavy.lock".into(),
        );
    }
    let _device_lock_guard = match DeviceLockGuard::acquire(&lock_paths) {
        Ok(g) => g,
        Err(err) => {
            base.insert("status".into(), serde_json::json!("error"));
            base.insert("reason".into(), serde_json::json!(err.to_string()));
            return serde_json::Value::Object(base);
        }
    };

    // 5. Page-cache pre-warming so every framework starts from identical warm OS page cache.
    let mut page_cache_rec = if cell.model.local_dir.is_some() {
        update_prog(
            BenchPhase::CacheWarmup,
            format!("pre-warming {}", model_path.display()),
        );
        match warm_page_cache(&model_path, None) {
            Ok(rec) => Some(rec),
            Err(err) => {
                base.insert("status".into(), serde_json::json!("unsupported"));
                base.insert(
                    "reason".into(),
                    serde_json::json!(format!("page cache not warmed ({err})")),
                );
                base.insert("caveats".into(), serde_json::json!(caveats));
                return serde_json::Value::Object(base);
            }
        }
    } else {
        None
    };

    let faults_before = children_major_faults();
    let loadavg_start = read_loadavg_1m();
    let host_cpu_before = read_host_cpu_jiffies();

    // 6. Spawn server + attach 50 ms observer before `/health` wait so `load` memory phase is captured!
    update_prog(
        BenchPhase::ServerLoad,
        format!("starting {} server", fw.as_str()),
    );
    let launch_spec = ServerLaunchSpec {
        framework: fw,
        server_bin,
        model_path,
        precision: precision.clone(),
        backend: cfg.backend.clone(),
        concurrency: cell.concurrency,
        max_prompt_tokens: cell.workload.max_prompt_tokens(),
        output_tokens: cell.output_tokens,
        gpu_mem_util: 0.85,
        override_tensor: cell.fw_cfg.override_tensor.clone(),
        health_timeout: None,
    };

    let mut server = match RunningServer::spawn(&launch_spec) {
        Ok(s) => s,
        Err(err) => {
            base.insert("status".into(), serde_json::json!("error"));
            base.insert("reason".into(), serde_json::json!(format!("{err:#}")));
            return serde_json::Value::Object(base);
        }
    };

    let observer = LiveObserver::start(server.pid(), OBSERVER_INTERVAL_MS);
    let observer_clock = crate::clock::SystemClock::start();

    let cell_outcome: ServeBenchResult<(
        super::adapters::ServerMetadata,
        super::client::ServeAggregate,
    )> = (|| {
        server.wait_healthy(clock, &launch_spec)?;
        observer.mark_load_end(observer_clock.monotonic_micros());

        let meta = server.query_metadata(&launch_spec)?;
        update_prog(
            BenchPhase::Warmup,
            format!("running {} warmup request(s)", cell.warmup_requests),
        );

        let level_cfg = ServeLevelConfig {
            host: "127.0.0.1".into(),
            port: server.port,
            model_api_id: meta.model_api_id.clone(),
            concurrency: cell.concurrency,
            output_tokens: cell.output_tokens,
            warmup_requests: cell.warmup_requests,
            requests: cell.requests,
            disable_llama_prompt_cache: fw == ServeFramework::Llamacpp,
            timeout: REQUEST_TIMEOUT,
            seed: 0,
            workload: cell.workload.clone(),
        };

        let isl_timings: Mutex<Vec<(u64, f64)>> = Mutex::new(Vec::new());
        let level = run_serve_level(
            clock,
            &level_cfg,
            || {
                observer.mark_warmup_end(observer_clock.monotonic_micros());
                update_prog(
                    BenchPhase::Measuring,
                    format!("request 0/{}", cell.requests),
                );
            },
            |done_req, tot_req, rec, req_elapsed_s| {
                let (mem, vram, mem_avail, therm) = observer.latest_snapshot();
                let curve_rem_eta = if let (Some(pt), Some(e2e)) = (rec.prompt_tokens, rec.e2e_ms)
                    && let ServeWorkload::RealUsage { prompt_lengths, .. } = &cell.workload
                    && let Ok(mut pts) = isl_timings.lock()
                {
                    pts.push((u64::from(pt), (e2e / 1000.0).max(1e-3)));
                    let rem_isls: Vec<u64> = (done_req..tot_req)
                        .map(|r| u64::from(prompt_lengths[(r as usize) % prompt_lengths.len()]))
                        .collect();
                    // At c > 1 requests overlap in flight, so divide single-stream curve sum by concurrency.
                    estimate_isl_curve_eta(&pts, &rem_isls)
                        .map(|s| s / f64::from(cell.concurrency.max(1)))
                } else {
                    None
                };
                let step_eta = estimate_step_eta(StepEtaInput {
                    completed_steps: done_req,
                    total_steps: tot_req,
                    step_elapsed_secs: req_elapsed_s,
                    cell_current: eta_ctx.cell_current,
                    cell_total: eta_ctx.cell_total,
                    completed_cells_in_repeat: eta_ctx.completed_cells_in_repeat,
                    completed_cells_elapsed_secs: eta_ctx.completed_cells_elapsed_secs,
                    repeat_current: eta_ctx.repeat_current,
                    repeat_total: eta_ctx.repeat_total,
                    completed_repeats: eta_ctx.completed_repeats,
                    completed_repeats_elapsed_secs: eta_ctx.completed_repeats_elapsed_secs,
                });
                // When single-cell real-usage requests vary 512..8192 tokens, blend polynomial ISL ETA with closed-loop step ETA.
                let eta = match (curve_rem_eta, step_eta) {
                    (Some(c_eta), Some(s_eta))
                        if eta_ctx.cell_total == 1 && eta_ctx.repeat_total == 1 =>
                    {
                        Some(0.5 * c_eta + 0.5 * s_eta)
                    }
                    (_, s) => s,
                };
                if let Ok(mut p) = progress.lock() {
                    p.phase = BenchPhase::Measuring;
                    p.step_unit = Some("request".into());
                    p.step_current = Some(done_req);
                    p.step_total = Some(tot_req);
                    p.current_isl = rec.prompt_tokens.map(u64::from);
                    p.phase_detail = Some(format!(
                        "request {done_req}/{tot_req}{}",
                        rec.prompt_tokens
                            .map(|pt| format!(" (prompt={pt} tok)"))
                            .unwrap_or_default()
                    ));
                    p.eta_secs = eta;
                    p.thermal = therm;
                    let latest_tok_s = match (rec.tokens, rec.e2e_ms) {
                        (Some(t), Some(ms)) if ms > 0.0 => Some((f64::from(t)) / (ms / 1000.0)),
                        _ => p.latest.tok_s,
                    };
                    let latest_itl = if !rec.itl_ms.is_empty() {
                        super::PercentileSummary::from_samples(&rec.itl_ms).map(|s| s.p50)
                    } else {
                        p.latest.itl_p50_ms
                    };
                    p.latest = LatestMetricsSnapshot {
                        tok_s: latest_tok_s,
                        ttft_ms: rec.ttft_ms.or(p.latest.ttft_ms),
                        itl_p50_ms: latest_itl,
                        vm_rss_bytes: mem.map(|m| m.rss_bytes),
                        rss_anon_bytes: mem.map(|m| m.rss_anon_bytes),
                        rss_file_bytes: mem.map(|m| m.rss_file_bytes),
                        vram_bytes: (vram > 0).then_some(vram),
                        mem_available_bytes: (mem_avail > 0).then_some(mem_avail),
                    };
                    p.updated_at_utc = iso_from_secs(clock.now().as_secs());
                    p.elapsed_secs = clock
                        .monotonic()
                        .saturating_duration_since(sweep_start)
                        .as_secs_f64();
                    let _ = p.write_for_run(&cfg.results_dir, Some(run_dir), side_id);
                }
            },
        )?;
        let agg = level.aggregate?;
        Ok((meta, agg))
    })();

    server.shutdown(clock);
    let finished_obs = observer.finish();
    let obs_summary = finished_obs.summary;
    let (peak_gpu_c, peak_cpu_c, sclk_min_max, end_thermal) = (
        finished_obs.peak_gpu_c,
        finished_obs.peak_cpu_c,
        finished_obs.sclk_min_max,
        finished_obs.end_thermal,
    );
    let faults_after = children_major_faults();
    if let Some(pc) = &mut page_cache_rec {
        pc.major_faults = Some(faults_after.saturating_sub(faults_before));
    }

    let loadavg_end = read_loadavg_1m();
    let host_cpu_after = read_host_cpu_jiffies();
    let foreign_share = match (host_cpu_before, host_cpu_after) {
        (Some((b1, t1)), Some((b2, t2))) if t2 > t1 => {
            let host_busy = b2.saturating_sub(b1);
            let foreign_busy = host_busy.saturating_sub(obs_summary.total_tree_cpu_jiffies);
            (foreign_busy as f64) / ((t2 - t1) as f64)
        }
        _ => 0.0,
    };

    if let Ok(obs_val) = serde_json::to_value(&obs_summary)
        && let Some(obs_map) = obs_val.as_object()
    {
        for (k, v) in obs_map {
            base.insert(k.clone(), v.clone());
        }
    }
    if let Some(pc) = page_cache_rec
        && let Ok(pc_val) = serde_json::to_value(&pc)
    {
        base.insert("page_cache".into(), pc_val);
    }
    base.insert(
        "thermal".into(),
        thermal_gate.build_row_record(
            &start_thermal,
            &end_thermal,
            peak_gpu_c,
            peak_cpu_c,
            sclk_min_max,
            waited_thermal_s,
        ),
    );
    base.insert(
        "host_load".into(),
        serde_json::json!({
            "available": true,
            "quiet": foreign_share <= 0.20,
            "contended": foreign_share > 0.20,
            "foreign_share_mean": (foreign_share * 10000.0).round() / 10000.0,
            "foreign_share_max": (foreign_share * 10000.0).round() / 10000.0,
            "windows_over_limit": usize::from(foreign_share > 0.20),
            "loadavg_start": loadavg_start,
            "loadavg_end": loadavg_end,
            "discarded": 0,
            "device_locks": {
                "held_by_harness": lock_paths,
            },
        }),
    );

    match cell_outcome {
        Ok((meta, agg)) => {
            for c in meta.caveats {
                if !caveats.contains(&c) {
                    caveats.push(c);
                }
            }
            base.insert("status".into(), serde_json::json!("ok"));
            base.insert("timing_claim".into(), serde_json::json!("client-stream"));
            base.insert("precision".into(), serde_json::json!(meta.precision));
            base.insert("backend".into(), serde_json::json!(meta.backend));
            if let Some(fv) = meta.framework_version {
                base.insert("framework_version".into(), serde_json::json!(fv));
            }
            if let Some(id_obj) = meta.poot_identity {
                for (k, v) in id_obj {
                    base.insert(k, v);
                }
            }
            base.insert(
                "prompt_tokens".into(),
                serde_json::json!(cell.prompt_tokens_headline),
            );
            base.insert("gen_tokens".into(), serde_json::json!(cell.output_tokens));
            base.insert("iterations".into(), serde_json::json!(agg.requests));
            base.insert("server_slots".into(), serde_json::json!(meta.server_slots));
            base.insert("output_tok_s".into(), serde_json::json!(agg.output_tok_s));
            base.insert("ttft_ms".into(), serde_json::json!(agg.ttft_ms.p50));
            base.insert("tpot_ms".into(), serde_json::json!(agg.tpot_ms.p50));
            base.insert("e2e_ms".into(), serde_json::json!(agg.e2e_ms.p50));
            if let Ok(serve_val) = serde_json::to_value(&agg) {
                base.insert("serve".into(), serve_val);
            }
            base.insert("caveats".into(), serde_json::json!(caveats));

            if let Ok(mut p) = progress.lock() {
                p.latest.tok_s = Some(agg.output_tok_s);
                p.latest.ttft_ms = Some(agg.ttft_ms.p50);
                p.latest.itl_p50_ms = agg.itl_ms.as_ref().map(|i| i.p50);
                p.latest.vm_rss_bytes = obs_summary.peak_rss_bytes;
                p.latest.rss_anon_bytes = obs_summary.peak_rss_anon_bytes;
                p.latest.rss_file_bytes = obs_summary.peak_rss_file_bytes;
                p.latest.vram_bytes = obs_summary.peak_vram_bytes;
                p.latest.mem_available_bytes = obs_summary.mem_available_min_bytes;
                p.updated_at_utc = iso_from_secs(clock.now().as_secs());
                let _ = p.write_for_run(&cfg.results_dir, Some(run_dir), side_id);
            }
        }
        Err(err) => {
            on_log(&format!("      cell failed: {err}"));
            base.insert("status".into(), serde_json::json!("error"));
            let mut reason: String = err
                .to_string()
                .chars()
                .filter(char::is_ascii)
                .take(2400)
                .collect();
            if reason.is_empty() {
                reason = "serving cell failed".into();
            }
            base.insert("reason".into(), serde_json::json!(reason));
            if !caveats.is_empty() {
                base.insert("caveats".into(), serde_json::json!(caveats));
            }
        }
    }

    serde_json::Value::Object(base)
}

fn resolve_manifest_model_path(models_dir: &Path, model: &ManifestModelEntry) -> PathBuf {
    let Some(local_dir) = &model.local_dir else {
        return PathBuf::from(&model.id);
    };
    let root = models_dir.join(local_dir);
    if let Some(wf) = &model.weights_file {
        root.join(wf)
    } else {
        root
    }
}

fn run_cmd_trimmed(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn detect_rocm_gpu_name() -> Option<String> {
    if let Some(listing) = run_cmd_trimmed("rocminfo", &[]) {
        let mut marketing: Option<String> = None;
        for line in listing.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key == "Marketing Name" {
                    marketing = Some(val.to_string());
                } else if key == "Device Type" && val == "GPU" && marketing.is_some() {
                    return marketing;
                }
            }
        }
    }
    // Fallback to amdgpu product_name in sysfs when `rocminfo` is outside PATH.
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let prod = entry.path().join("device/product_name");
            if let Ok(name) = std::fs::read_to_string(prod) {
                let trimmed = name.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
    }
    None
}

fn capture_host_env(
    clock: &dyn Clock,
    manifest_path: &Path,
) -> ServeBenchResult<serde_json::Value> {
    let mut gpu_name: Option<String> = None;
    let mut gpu_driver: Option<String> = None;
    let mut gpu_total: Option<String> = None;

    if let Some(smi) = run_cmd_trimmed(
        "nvidia-smi",
        &[
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
    ) && let Some(first) = smi.lines().next()
    {
        let parts: Vec<&str> = first.split(',').map(str::trim).collect();
        if parts.len() == 3 {
            gpu_name = Some(parts[0].to_string());
            gpu_driver = Some(parts[1].to_string());
            gpu_total = Some(parts[2].to_string());
        }
    }
    if gpu_name.is_none() {
        gpu_name = detect_rocm_gpu_name();
    }

    let cuda_version = run_cmd_trimmed("nvcc", &["--version"]).and_then(|s| {
        s.lines().find_map(|line| {
            let idx = line.find("release ")?;
            let after = &line[idx..];
            Some(after.split(',').next()?.trim().to_string())
        })
    });

    let cpu_model = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == "model name").then(|| v.trim().to_string())
            })
        });

    let manifest_rel = if manifest_path
        .to_string_lossy()
        .contains("benchmarks/manifest.toml")
    {
        "benchmarks/manifest.toml".to_string()
    } else {
        manifest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("benchmarks/manifest.toml")
            .to_string()
    };

    Ok(serde_json::json!({
        "captured_at_utc": iso_from_secs(clock.now().as_secs()),
        "gpu_name": gpu_name,
        "gpu_driver": gpu_driver,
        "gpu_memory_total": gpu_total,
        "cuda_version": cuda_version,
        "image_digest": std::env::var("POOT_BENCH_IMAGE_DIGEST").ok(),
        "host_kernel": run_cmd_trimmed("uname", &["-r"]),
        "cpu": cpu_model,
        "manifest": manifest_rel,
        "harness_version": "0.2.0-rust",
    }))
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn default_run_id(env: &serde_json::Value, models: &[String], backend: &str) -> String {
    let captured = env
        .get("captured_at_utc")
        .and_then(|v| v.as_str())
        .unwrap_or("undated");
    let date = captured.get(..10).unwrap_or("undated");
    let tod = captured
        .get(11..19)
        .map(|s| s.replace(':', ""))
        .unwrap_or_else(|| "000000".into());
    let gpu_raw = env
        .get("gpu_name")
        .and_then(|v| v.as_str())
        .unwrap_or("nogpu")
        .replace("NVIDIA ", "")
        .replace("AMD ", "");
    let gpu_slug = slugify(&gpu_raw);
    let model_slug = if models.len() == 1 {
        format!("{}-{}", slugify(&models[0]), slugify(backend))
    } else {
        slugify(backend)
    };
    format!("{date}-{gpu_slug}-{model_slug}-{tod}")
}

/// Render a clean ASCII markdown comparison report (`report.md`) for a serving run directory.
pub(crate) fn render_serve_report_md(
    env: &serde_json::Value,
    rows: &[serde_json::Value],
) -> String {
    let gpu = env
        .get("gpu_name")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let cpu = env.get("cpu").and_then(|v| v.as_str()).unwrap_or("unknown");
    let captured = env
        .get("captured_at_utc")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut out = String::new();
    out.push_str("# poot serving benchmark report\n\n");
    out.push_str(&format!(
        "- captured_at_utc: `{captured}`\n- gpu: `{gpu}`\n- cpu: `{cpu}`\n\n"
    ));
    out.push_str("| model | scenario | c | framework | status | output tok/s | TTFT p50/p99 ms | ITL p50/p99 ms | VRAM GiB | Host RSS anon / file GiB | MemAvail min GiB |\n");
    out.push_str("|---|---|---:|---|---|---:|---|---|---:|---|---:|\n");

    let gib = |v: Option<u64>| -> String {
        v.map_or_else(
            || "-".into(),
            |b| format!("{:.2}", (b as f64) / ((1_u64 << 30) as f64)),
        )
    };
    let pair_ms = |obj: Option<&serde_json::Value>| -> String {
        let Some(o) = obj else {
            return "-".into();
        };
        let p50 = o.get("p50").and_then(|v| v.as_f64());
        let p99 = o.get("p99").and_then(|v| v.as_f64());
        match (p50, p99) {
            (Some(a), Some(b)) => format!("{a:.1} / {b:.1}"),
            (Some(a), None) => format!("{a:.1} / -"),
            _ => "-".into(),
        }
    };

    for row in rows {
        let model = row.get("model").and_then(|v| v.as_str()).unwrap_or("-");
        let scen = row.get("scenario").and_then(|v| v.as_str()).unwrap_or("-");
        let conc = row.get("concurrency").and_then(|v| v.as_u64()).unwrap_or(1);
        let fw = row.get("framework").and_then(|v| v.as_str()).unwrap_or("-");
        let status = row.get("status").and_then(|v| v.as_str()).unwrap_or("-");
        let tok_s = row
            .get("output_tok_s")
            .and_then(|v| v.as_f64())
            .map_or_else(|| "-".into(), |x| format!("{x:.2}"));
        let serve = row.get("serve");
        let ttft_str = pair_ms(serve.and_then(|s| s.get("ttft_ms")));
        let itl_str = pair_ms(serve.and_then(|s| s.get("itl_ms")));
        let vram_str = gib(row.get("peak_vram_bytes").and_then(|v| v.as_u64()));
        // Prefer inference-phase RSS breakdown when exact `memory_phases` were captured.
        let inf_phase = row.get("memory_phases").and_then(|m| m.get("inference"));
        let anon_b = inf_phase
            .and_then(|p| p.get("rss_anon_bytes"))
            .and_then(|v| v.as_u64())
            .or_else(|| row.get("peak_rss_anon_bytes").and_then(|v| v.as_u64()));
        let file_b = inf_phase
            .and_then(|p| p.get("rss_file_bytes"))
            .and_then(|v| v.as_u64())
            .or_else(|| row.get("peak_rss_file_bytes").and_then(|v| v.as_u64()));
        let rss_str = format!("{} / {}", gib(anon_b), gib(file_b));
        let avail_str = gib(row.get("mem_available_min_bytes").and_then(|v| v.as_u64()));
        out.push_str(&format!(
            "| {model} | {scen} | {conc} | {fw} | {status} | {tok_s} | {ttft_str} | {itl_str} | {vram_str} | {rss_str} | {avail_str} |\n"
        ));
    }
    out
}
