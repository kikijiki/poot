//! Local workstation / Strix Halo benchmark execution (`poot-orchestrator local`), single-cell
//! serving adapter (`poot-orchestrator serve-cell`), and on-pod Rust worker (`poot-orchestrator bench-worker`).
//!
//! `poot-orchestrator local` executes benchmarks directly on this machine (holding `/tmp/poot-gpu.lock`
//! and `/tmp/poot-heavy.lock` after thermal/quiet-host gates), records the run and its attempt in
//! `state.db` (`class_id = "local"`), writes `<state_dir>/logs/<plan_id>.log`, and streams atomic
//! `progress.json` snapshots so `poot-orchestrator status` and `:8787` show live phase, thermals,
//! throughput, `RssAnon`/`RssFile`, contention, and rolling ETA.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::time::Duration;

use crate::cli::{BenchWorkerArgs, LocalArgs, ServeCellArgs};
use crate::clock::{Clock, SystemClock};
use crate::db::attempts::{AttemptEnd, FailureCause, NewAttempt};
use crate::db::bench::BenchJobPayload;
use crate::db::{Db, DbError, JobKind, JobState, PoolJob};
use crate::logging::{log, logs_dir, set_log_sink};
use crate::progress::BenchTarget;
use crate::serve_bench::ServeBenchError;
use crate::serve_bench::adapters::ServeFramework;
use crate::serve_bench::corpus::ServeEndpoint;
use crate::serve_bench::runner::{
    NativeServeSweepConfig, ServeCellRequest, is_serve_scenario_in_manifest,
    run_native_serve_sweep, run_serve_cell_stdout,
};
use crate::workflow::repo_root;

/// Typed failures for `poot-orchestrator local`, `serve-cell`, and `bench-worker`.
#[derive(Debug, thiserror::Error)]
pub(crate) enum LocalCmdError {
    #[error(transparent)]
    ServeBench(#[from] ServeBenchError),
    #[error(transparent)]
    Db(#[from] DbError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("locate repository root")]
    RepoRoot(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("resolve results directory")]
    ResultsDir(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("{runner} completed with 0 ok cells and {error_rows} error cell(s)")]
    AllCellsFailed {
        runner: &'static str,
        error_rows: usize,
    },
    #[error(
        "non-serve local scenario {scenario:?} accepts a single --model at a time; got {count} ({models:?})"
    )]
    MultipleModelsForNonServe {
        scenario: String,
        count: usize,
        models: Vec<String>,
    },
    #[error("spawn {}", script.display())]
    SpawnHarness {
        script: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("bench.py run exited with {status}")]
    HarnessFailed { status: ExitStatus },
}

pub(crate) type LocalCmdResult<T> = std::result::Result<T, LocalCmdError>;

/// Execute `poot-orchestrator serve-cell` (one serving cell, printing its runner JSON line to stdout).
pub(crate) fn cmd_serve_cell(args: &ServeCellArgs) -> LocalCmdResult<()> {
    let clock = SystemClock::start();
    let framework = ServeFramework::parse(&args.framework)?;
    let endpoint = match args.endpoint.trim().to_ascii_lowercase().as_str() {
        "chat" | "chat_completions" => ServeEndpoint::ChatCompletions,
        _ => ServeEndpoint::Completions,
    };
    let req = ServeCellRequest {
        framework,
        server_bin: args.server_bin.clone(),
        model_dir: args.model_dir.clone(),
        precision: args.precision.clone(),
        backend: args.backend.clone(),
        concurrency: args.concurrency,
        prompt_tokens: args.prompt_tokens,
        prompt_lengths: args.prompt_lengths.clone(),
        endpoint,
        output_tokens: args.output_tokens,
        warmup_requests: args.warmup_requests,
        requests: args.requests,
        gpu_mem_util: args.gpu_mem_util,
        override_tensor: args.override_tensor.clone(),
    };
    run_serve_cell_stdout(&clock, &req)?;
    Ok(())
}

/// Execute `poot-orchestrator bench-worker` (on-pod Rust serving worker launched by `Detached::Sweep`).
pub(crate) fn cmd_bench_worker(args: &BenchWorkerArgs) -> LocalCmdResult<()> {
    let clock = SystemClock::start();
    let frameworks = parse_framework_list(args.framework.as_deref())?;
    let skip_repeats: Vec<u32> = args
        .skip_repeats
        .as_deref()
        .unwrap_or("")
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    let cfg = NativeServeSweepConfig {
        manifest_path: args.manifest.clone(),
        models_dir: Some(args.models_dir.clone()),
        results_dir: args.results_dir.clone(),
        run_id: Some(args.run_id.clone()),
        plan_id: None,
        target: BenchTarget::Runpod,
        model_filter: vec![args.model.clone()],
        scenario_filter: Some(args.scenario.clone()),
        framework_filter: frameworks,
        concurrency_filter: args.concurrency,
        backend: args.backend.clone(),
        repeats: args.repeats.max(1),
        skip_repeats,
        requests_override: None,
        warmup_requests_override: None,
        output_tokens_override: None,
        prompt_lengths_override: Vec::new(),
        hold_locks: false,
        thermal_timeout: Duration::from_secs(900),
        quiet_wait: Duration::from_secs(60),
        poot_serve_bin: args.poot_serve_bin.clone(),
        llama_server_bin: None,
        vllm_python_bin: None,
    };
    let outcome = run_native_serve_sweep(&clock, &cfg, |msg| {
        eprintln!("{msg}");
    })?;
    if outcome.ok_rows == 0 && outcome.error_rows > 0 {
        return Err(LocalCmdError::AllCellsFailed {
            runner: "bench-worker",
            error_rows: outcome.error_rows,
        });
    }
    Ok(())
}

/// Execute `poot-orchestrator local` on this workstation, recording state and attempts in `state.db`
/// without reading `RUNPOD_API_KEY` or renting cloud pods.
pub(crate) fn cmd_local(db: &Db, args: &LocalArgs) -> LocalCmdResult<()> {
    let clock = SystemClock::start();
    let repo = repo_root().map_err(|e| LocalCmdError::RepoRoot(e.into()))?;
    let manifest_path = args
        .manifest
        .clone()
        .unwrap_or_else(|| repo.join("benchmarks").join("manifest.toml"));
    let results_dir = match &args.results_dir {
        Some(dir) => dir.clone(),
        None => crate::workflow::results_dir().map_err(|e| LocalCmdError::ResultsDir(e.into()))?,
    };
    std::fs::create_dir_all(&results_dir)?;

    let git_sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(&repo)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());

    let model_list: Vec<String> = args
        .models
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();

    let now_s = clock.now().as_secs();
    let plan_id = format!("local-{now_s}-{}", std::process::id());
    let job_id = format!("{plan_id}-0");
    let log_file = logs_dir().join(format!("{plan_id}.log"));
    set_log_sink(&log_file);

    let is_serve = is_serve_scenario_in_manifest(&manifest_path, &args.scenario)?;
    let model_label = if model_list.len() == 1 {
        Some(model_list[0].clone())
    } else if model_list.is_empty() {
        Some("all".to_string())
    } else {
        Some(model_list.join(","))
    };

    let payload = BenchJobPayload {
        model: model_label.clone().unwrap_or_default(),
        scenario: args.scenario.clone(),
        git_ref: format!("HEAD={git_sha}"),
        results_dir: results_dir.to_string_lossy().into_owned(),
        harness_dir: repo
            .join("benchmarks")
            .join("harness")
            .to_string_lossy()
            .into_owned(),
        log_path: log_file.to_string_lossy().into_owned(),
        backend: Some(args.backend.clone()),
        framework: args.framework.clone(),
        concurrency: args.concurrency,
        native_serve: is_serve,
        ..BenchJobPayload::default()
    };

    let job = PoolJob {
        id: job_id.clone(),
        plan_id: plan_id.clone(),
        kind: JobKind::Bench,
        class_id: "local".to_string(),
        state: JobState::Running,
        budget_usd: 0.0,
        max_burn_usd_per_hour: 0.0,
        max_price_per_hour: None,
        est_s: 600,
        budget_s: 14_400,
        give_up_at: None,
        payload_json: serde_json::to_string(&payload)?,
        pod_id: None,
        lease_token: None,
        exit_code: None,
        reason: None,
        created_at: now_s,
        updated_at: now_s,
        started_at: Some(now_s),
        ended_at: None,
        model: model_label,
        set_id: args.run_id.clone(),
        host_identity: None,
        repeats: args.repeats.max(1),
        repeats_gathered: 0,
        attempts_charged: 0,
        retry_after: None,
    };
    db.insert_job(&job)?;
    let attempt_id = db.open_job_attempt(&NewAttempt {
        job_id: &job_id,
        pod_id: None,
        lease_token: None,
        host_identity: None,
        started_at: now_s,
    })?;

    log(format!(
        "starting local benchmark plan {plan_id} (scenario={}, backend={}, repeats={}, native_rust_serve={is_serve})",
        args.scenario, args.backend, args.repeats
    ));

    let run_res: LocalCmdResult<(Option<String>, u32)> = if is_serve {
        run_local_native_serve(
            &clock,
            args,
            &manifest_path,
            &results_dir,
            &plan_id,
            &model_list,
        )
    } else {
        run_local_harness_bench(
            &repo,
            args,
            &manifest_path,
            &results_dir,
            &plan_id,
            &model_list,
        )
    };

    let end_s = clock.now().as_secs();
    match run_res {
        Ok((set_stem, gathered_repeats)) => {
            db.record_local_job_sets(&job_id, set_stem.as_deref(), gathered_repeats, end_s)?;
            db.close_job_attempt(
                attempt_id,
                &AttemptEnd {
                    ended_at: end_s,
                    repeats_gathered: gathered_repeats,
                    cause: None,
                    detail: Some("local benchmark completed"),
                    charged: false,
                    failure_key: None,
                },
            )?;
            db.update_job_state(&job_id, JobState::Done, Some(0), None, end_s)?;
            log(format!(
                "local benchmark {plan_id} finished cleanly ({gathered_repeats} repeat(s) recorded under {})",
                results_dir.display()
            ));
            Ok(())
        }
        Err(err) => {
            let detail = err.to_string();
            let _ = db.close_job_attempt(
                attempt_id,
                &AttemptEnd {
                    ended_at: end_s,
                    repeats_gathered: 0,
                    cause: Some(FailureCause::BenchDeterministic),
                    detail: Some(&detail),
                    charged: true,
                    failure_key: Some("local_bench_failed"),
                },
            );
            let _ = db.update_job_state(&job_id, JobState::Failed, Some(1), Some(&detail), end_s);
            Err(err)
        }
    }
}

fn run_local_native_serve(
    clock: &(dyn Clock + Sync),
    args: &LocalArgs,
    manifest_path: &Path,
    results_dir: &Path,
    plan_id: &str,
    model_list: &[String],
) -> LocalCmdResult<(Option<String>, u32)> {
    let frameworks = parse_framework_list(args.framework.as_deref())?;
    let poot_serve_bin = args
        .poot_serve_bin
        .clone()
        .or_else(|| args.poot_bin.clone());
    let cfg = NativeServeSweepConfig {
        manifest_path: manifest_path.to_path_buf(),
        models_dir: args.models_dir.clone(),
        results_dir: results_dir.to_path_buf(),
        run_id: args.run_id.clone(),
        plan_id: Some(plan_id.to_string()),
        target: BenchTarget::Local,
        model_filter: model_list.to_vec(),
        scenario_filter: Some(args.scenario.clone()),
        framework_filter: frameworks,
        concurrency_filter: args.concurrency,
        backend: args.backend.clone(),
        repeats: args.repeats.max(1),
        skip_repeats: Vec::new(),
        requests_override: args.requests,
        warmup_requests_override: args.warmup_requests,
        output_tokens_override: args.output_tokens,
        prompt_lengths_override: args.prompt_lengths.clone(),
        hold_locks: !args.no_hold_locks,
        thermal_timeout: Duration::from_secs(args.thermal_timeout_s),
        quiet_wait: Duration::from_secs(args.quiet_wait_s),
        poot_serve_bin,
        llama_server_bin: args.llama_server_bin.clone(),
        vllm_python_bin: None,
    };
    let outcome = run_native_serve_sweep(clock, &cfg, |msg| log(msg))?;
    log(format!(
        "native serve sweep summary: {} ok, {} unsupported, {} error cell(s)",
        outcome.ok_rows, outcome.unsupported_rows, outcome.error_rows
    ));
    if outcome.ok_rows == 0 && outcome.error_rows > 0 {
        return Err(LocalCmdError::AllCellsFailed {
            runner: "local serving benchmark",
            error_rows: outcome.error_rows,
        });
    }
    let stem = derive_set_stem(&outcome.run_dirs, args.repeats.max(1));
    Ok((stem, outcome.run_dirs.len() as u32))
}

fn build_local_harness_command(
    bench_py: &Path,
    args: &LocalArgs,
    manifest_path: &Path,
    results_dir: &Path,
    plan_id: &str,
    model_list: &[String],
) -> Command {
    let mut cmd = Command::new("python3");
    // `--manifest` is a top-level `bench.py` flag before the `run` subcommand.
    cmd.arg(bench_py)
        .arg("--manifest")
        .arg(manifest_path)
        .arg("run")
        .arg("--results-dir")
        .arg(results_dir)
        .arg("--scenario")
        .arg(&args.scenario)
        .arg("--repeats")
        .arg(args.repeats.max(1).to_string())
        .arg("--thermal-timeout-s")
        .arg(args.thermal_timeout_s.to_string())
        .arg("--quiet-wait-s")
        .arg(args.quiet_wait_s.to_string())
        .arg("--skip-unsupported")
        .env("POOT_ORCHESTRATOR_PLAN_ID", plan_id)
        .env("POOT_BENCH_BACKEND", &args.backend);
    if !args.no_hold_locks {
        cmd.arg("--hold-locks");
    }
    if let Some(m) = model_list.first() {
        cmd.arg("--model").arg(m);
    }
    if let Some(fw) = &args.framework {
        cmd.arg("--framework").arg(fw);
    }
    if let Some(models_dir) = &args.models_dir {
        cmd.arg("--models-dir").arg(models_dir);
    }
    if let Some(run_id) = &args.run_id {
        cmd.arg("--run-id").arg(run_id);
    }
    if let Some(poot_bin) = &args.poot_bin {
        cmd.env("POOT_BENCH_POOT_BIN", poot_bin);
    }
    cmd
}

fn run_local_harness_bench(
    repo: &Path,
    args: &LocalArgs,
    manifest_path: &Path,
    results_dir: &Path,
    plan_id: &str,
    model_list: &[String],
) -> LocalCmdResult<(Option<String>, u32)> {
    if model_list.len() > 1 {
        return Err(LocalCmdError::MultipleModelsForNonServe {
            scenario: args.scenario.clone(),
            count: model_list.len(),
            models: model_list.to_vec(),
        });
    }
    let bench_py = repo.join("benchmarks/harness/bench.py");
    let mut cmd = build_local_harness_command(
        &bench_py,
        args,
        manifest_path,
        results_dir,
        plan_id,
        model_list,
    );
    let status = cmd.status().map_err(|source| LocalCmdError::SpawnHarness {
        script: bench_py.clone(),
        source,
    })?;
    if !status.success() {
        return Err(LocalCmdError::HarnessFailed { status });
    }
    let stem = crate::progress::read_progress_json(results_dir, plan_id).map(|p| p.run_id);
    Ok((stem, args.repeats.max(1)))
}

fn derive_set_stem(run_dirs: &[PathBuf], repeats: u32) -> Option<String> {
    let first = run_dirs.first()?.file_name()?.to_str()?;
    if repeats <= 1 {
        Some(first.to_string())
    } else {
        Some(first.strip_suffix("-r1").unwrap_or(first).to_string())
    }
}

fn parse_framework_list(raw: Option<&str>) -> LocalCmdResult<Vec<ServeFramework>> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let fw = ServeFramework::parse(part)?;
        if !out.contains(&fw) {
            out.push(fw);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_harness_command_places_manifest_before_run_subcommand() {
        let args = LocalArgs {
            manifest: None,
            models_dir: Some(PathBuf::from("/tmp/models")),
            results_dir: Some(PathBuf::from("/tmp/results")),
            models: Some("llama-3.2-1b".into()),
            scenario: "decode-curve".into(),
            backend: "rocm".into(),
            framework: Some("poot".into()),
            concurrency: None,
            repeats: 1,
            requests: None,
            warmup_requests: None,
            output_tokens: None,
            prompt_lengths: Vec::new(),
            poot_bin: None,
            poot_serve_bin: None,
            llama_server_bin: None,
            run_id: None,
            no_hold_locks: false,
            thermal_timeout_s: 900,
            quiet_wait_s: 120,
        };
        let cmd = build_local_harness_command(
            Path::new("/repo/benchmarks/harness/bench.py"),
            &args,
            Path::new("/repo/benchmarks/manifest.toml"),
            Path::new("/tmp/results"),
            "local-1-1",
            &["llama-3.2-1b".into()],
        );
        let argv: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            &argv[..4],
            &[
                "/repo/benchmarks/harness/bench.py",
                "--manifest",
                "/repo/benchmarks/manifest.toml",
                "run",
            ]
        );
    }
}
