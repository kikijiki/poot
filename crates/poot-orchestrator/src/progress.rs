//! Canonical live benchmark progress and rolling ETA schema (`progress.json`), shared between
//! Rust `poot-orchestrator` (`local`, `serve-cell`, `bench-worker`, `status`, `:8787`) and
//! Python `benchmarks/harness/bench.py`.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Current schema version of `progress.json`.
pub(crate) const PROGRESS_SCHEMA_VERSION: u32 = 1;

/// Execution target that owns a live benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BenchTarget {
    /// Local developer / Strix Halo workstation execution.
    Local,
    /// Rented RunPod cloud pod execution.
    Runpod,
}

impl BenchTarget {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Runpod => "runpod",
        }
    }
}

/// Phase within a benchmark run's lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BenchPhase {
    /// Run directory and metadata initialized.
    Starting,
    /// Waiting for GPU/CPU temperatures to drop to or below start limits (no device locks held).
    Cooling,
    /// Waiting for foreign host CPU/GPU load to fall below quiet threshold (no device locks held).
    QuietWait,
    /// Waiting to acquire `/tmp/poot-gpu.lock` and `/tmp/poot-heavy.lock`.
    Locking,
    /// Pre-warming model weight shards into OS page cache.
    CacheWarmup,
    /// Launching persistent inference server and waiting for `/health` readiness.
    ServerLoad,
    /// Executing untimed warmup iterations or warmup HTTP/SSE requests.
    Warmup,
    /// Executing timed ISL curve points or timed serving requests.
    Measuring,
    /// All cells and repeats completed cleanly.
    Done,
    /// Run terminated early due to an unrecoverable preflight or execution failure.
    Failed,
}

impl BenchPhase {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Cooling => "cooling",
            Self::QuietWait => "quiet_wait",
            Self::Locking => "locking",
            Self::CacheWarmup => "cache_warmup",
            Self::ServerLoad => "server_load",
            Self::Warmup => "warmup",
            Self::Measuring => "measuring",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    pub(crate) const fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed)
    }
}

/// Live GPU/CPU thermal reading against start limits.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ThermalSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_limit_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_limit_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) sclk_mhz: Option<f64>,
    #[serde(default)]
    pub(crate) throttled: bool,
}

/// Latest throughput, latency, and process-tree memory observation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct LatestMetricsSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ttft_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) itl_p50_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vm_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rss_anon_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rss_file_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mem_available_bytes: Option<u64>,
}

/// Foreign host CPU/GPU contention flags observed during or ahead of the cell.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ContentionSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_foreign_pct: Option<f64>,
    #[serde(default)]
    pub(crate) gpu_foreign: bool,
    #[serde(default)]
    pub(crate) contended: bool,
    #[serde(default)]
    pub(crate) discarded_attempts: u32,
}

/// Structured atomic live progress snapshot (`progress.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LiveBenchProgress {
    pub(crate) schema_version: u32,
    pub(crate) run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) plan_id: Option<String>,
    pub(crate) target: BenchTarget,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pid: Option<u32>,
    pub(crate) started_at_utc: String,
    pub(crate) updated_at_utc: String,
    pub(crate) elapsed_secs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) eta_secs: Option<f64>,
    pub(crate) phase: BenchPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phase_detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) scenario: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) framework: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) concurrency: Option<u32>,
    pub(crate) repeat_current: u32,
    pub(crate) repeat_total: u32,
    pub(crate) cell_current: u32,
    pub(crate) cell_total: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) step_unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) step_current: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) step_total: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) current_isl: Option<u64>,
    #[serde(default)]
    pub(crate) thermal: ThermalSnapshot,
    #[serde(default)]
    pub(crate) latest: LatestMetricsSnapshot,
    #[serde(default)]
    pub(crate) contention: ContentionSnapshot,
}

impl LiveBenchProgress {
    /// Construct a fresh starting snapshot for `run_id`.
    pub(crate) fn new(
        run_id: impl Into<String>,
        plan_id: Option<String>,
        target: BenchTarget,
        now_iso: String,
        repeat_total: u32,
        cell_total: u32,
    ) -> Self {
        Self {
            schema_version: PROGRESS_SCHEMA_VERSION,
            run_id: run_id.into(),
            plan_id,
            target,
            pid: Some(std::process::id()),
            started_at_utc: now_iso.clone(),
            updated_at_utc: now_iso,
            elapsed_secs: 0.0,
            eta_secs: None,
            phase: BenchPhase::Starting,
            phase_detail: None,
            model: None,
            scenario: None,
            framework: None,
            backend: None,
            concurrency: None,
            repeat_current: 1,
            repeat_total: repeat_total.max(1),
            cell_current: 1,
            cell_total: cell_total.max(1),
            step_unit: None,
            step_current: None,
            step_total: None,
            current_isl: None,
            thermal: ThermalSnapshot::default(),
            latest: LatestMetricsSnapshot::default(),
            contention: ContentionSnapshot::default(),
        }
    }

    /// Write `self` atomically to `path` via a sibling `.tmp` file + `rename`, ensuring readers never observe a torn JSON object.
    pub(crate) fn write_atomic(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("progress.json");
        let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        let mut body = serde_json::to_vec_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        body.push(b'\n');
        std::fs::write(&tmp, &body)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Persist `self` both into `<run_dir>/progress.json` (when provided) and into `<results_parent>/.orchestrator/progress/<side_id>.json`.
    pub(crate) fn write_for_run(
        &self,
        results_root: &Path,
        run_dir: Option<&Path>,
        side_id: &str,
    ) -> io::Result<()> {
        if let Some(dir) = run_dir {
            self.write_atomic(&dir.join("progress.json"))?;
        }
        self.write_atomic(&progress_json_file(results_root, side_id))
    }

    /// Compact one-line summary for `poot-orchestrator status` and log streams.
    pub(crate) fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        parts.push(format!(
            "[{}] phase={}",
            self.target.as_str(),
            self.phase.as_str()
        ));
        if let Some(fw) = &self.framework {
            if let Some(scen) = &self.scenario {
                if let Some(c) = self.concurrency {
                    parts.push(format!("{fw} {scen} c={c}"));
                } else {
                    parts.push(format!("{fw} {scen}"));
                }
            } else {
                parts.push(fw.clone());
            }
        }
        parts.push(format!("r={}/{}", self.repeat_current, self.repeat_total));
        if self.cell_total > 1 {
            parts.push(format!("cell={}/{}", self.cell_current, self.cell_total));
        }
        if let (Some(cur), Some(tot)) = (self.step_current, self.step_total) {
            let unit = self.step_unit.as_deref().unwrap_or("step");
            if let Some(isl) = self.current_isl {
                parts.push(format!("{unit}={cur}/{tot} (isl={isl})"));
            } else {
                parts.push(format!("{unit}={cur}/{tot}"));
            }
        }
        if let Some(gpu_c) = self.thermal.gpu_c {
            if let Some(lim) = self.thermal.gpu_limit_c {
                parts.push(format!("gpu={gpu_c:.0}/{lim:.0}C"));
            } else {
                parts.push(format!("gpu={gpu_c:.0}C"));
            }
        }
        if let Some(cpu_c) = self.thermal.cpu_c
            && self.phase == BenchPhase::Cooling
        {
            if let Some(lim) = self.thermal.cpu_limit_c {
                parts.push(format!("cpu={cpu_c:.0}/{lim:.0}C"));
            } else {
                parts.push(format!("cpu={cpu_c:.0}C"));
            }
        }
        if let Some(tok_s) = self.latest.tok_s {
            parts.push(format!("{tok_s:.1} tok/s"));
        }
        if let Some(ttft) = self.latest.ttft_ms {
            parts.push(format!("ttft={ttft:.0}ms"));
        }
        if let Some(rss) = self.latest.vm_rss_bytes {
            let gib = rss as f64 / (1024.0 * 1024.0 * 1024.0);
            if let (Some(anon), Some(file)) =
                (self.latest.rss_anon_bytes, self.latest.rss_file_bytes)
            {
                let ag = anon as f64 / (1024.0 * 1024.0 * 1024.0);
                let fg = file as f64 / (1024.0 * 1024.0 * 1024.0);
                parts.push(format!("rss={gib:.1}GiB(anon={ag:.1}/file={fg:.1})"));
            } else {
                parts.push(format!("rss={gib:.1}GiB"));
            }
        }
        if self.contention.contended {
            parts.push("CONTENDED".to_string());
        }
        if let Some(eta) = self.eta_secs
            && !self.phase.is_terminal()
        {
            parts.push(format!("eta={}", format_eta_compact(eta)));
        }
        parts.join(" ")
    }
}

/// Format seconds into compact human ETA (`45s`, `3m12s`, `1h04m`).
pub(crate) fn format_eta_compact(eta_secs: f64) -> String {
    if !eta_secs.is_finite() || eta_secs <= 0.0 {
        return "0s".to_string();
    }
    let total = eta_secs.round() as u64;
    if total < 60 {
        format!("{total}s")
    } else if total < 3600 {
        format!("{}m{:02}s", total / 60, total % 60)
    } else {
        format!("{}h{:02}m", total / 3600, (total % 3600) / 60)
    }
}

/// Sidecar directory holding live progress files beside `results/` (`<results_parent>/.orchestrator/progress`).
pub(crate) fn progress_dir(results_root: &Path) -> PathBuf {
    let base = if results_root.file_name().is_some_and(|n| n == "diagnostics") {
        results_root.parent().and_then(Path::parent).map_or_else(
            || PathBuf::from(".orchestrator"),
            |p| p.join(".orchestrator"),
        )
    } else {
        results_root.parent().map_or_else(
            || PathBuf::from(".orchestrator"),
            |p| p.join(".orchestrator"),
        )
    };
    base.join("progress")
}

/// Structured progress JSON path for `id` (`plan_id` or standalone `run_id`).
pub(crate) fn progress_json_file(results_root: &Path, id: &str) -> PathBuf {
    progress_dir(results_root).join(format!("{id}.json"))
}

/// Read structured `LiveBenchProgress` for `id` if present and valid JSON.
pub(crate) fn read_progress_json(results_root: &Path, id: &str) -> Option<LiveBenchProgress> {
    let text = std::fs::read_to_string(progress_json_file(results_root, id)).ok()?;
    parse_progress_json(&text)
}

/// Parse and sanitize a `progress.json` payload (rejecting non-finite `eta_secs` or wrong schema version).
pub(crate) fn parse_progress_json(text: &str) -> Option<LiveBenchProgress> {
    let mut parsed: LiveBenchProgress = serde_json::from_str(text).ok()?;
    if parsed.schema_version != PROGRESS_SCHEMA_VERSION {
        return None;
    }
    if let Some(eta) = parsed.eta_secs
        && (!eta.is_finite() || eta < 0.0)
    {
        parsed.eta_secs = None;
    }
    if !parsed.elapsed_secs.is_finite() || parsed.elapsed_secs < 0.0 {
        parsed.elapsed_secs = 0.0;
    }
    Some(parsed)
}

/// Check whether local OS process `pid` is currently alive.
pub(crate) fn is_local_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Discover active standalone local benchmark runs (such as direct `bench.py run` invocations) whose
/// `progress.json` sits in `<results_parent>/.orchestrator/progress/*.json`, excluding IDs already tracked
/// as `known_plan_ids` in `state.db`, terminal runs (`done`/`failed`), and dead local PIDs.
pub(crate) fn discover_active_local(
    results_root: &Path,
    known_plan_ids: &[String],
    pid_alive: impl Fn(u32) -> bool,
) -> Vec<LiveBenchProgress> {
    let dir = progress_dir(results_root);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut active = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem.starts_with('.') {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Some(prog) = parse_progress_json(&text) else {
            continue;
        };
        if prog.target != BenchTarget::Local || prog.phase.is_terminal() {
            continue;
        }
        if known_plan_ids
            .iter()
            .any(|k| k == stem || prog.plan_id.as_deref() == Some(k.as_str()) || prog.run_id == *k)
        {
            continue;
        }
        if let Some(pid) = prog.pid
            && !pid_alive(pid)
        {
            continue;
        }
        active.push(prog);
    }
    active.sort_by(|a, b| a.run_id.cmp(&b.run_id));
    active
}

/// Extrapolate remaining ISL curve seconds from `(isl, duration_secs)` points measured so far.
///
/// With `>= 3` points, uses Newton/Lagrange quadratic interpolation through the last three points
/// clamped to `>= last_duration` (matching `bench._predict_increment`). With `1..=2` points, scales
/// proportionally with `max(rem_isl, last_isl) / max(last_isl, 1)` so operators receive an immediate
/// finite bound after the first completed context length.
pub(crate) fn estimate_isl_curve_eta(
    completed_points: &[(u64, f64)],
    remaining_isls: &[u64],
) -> Option<f64> {
    if remaining_isls.is_empty() {
        return Some(0.0);
    }
    let valid: Vec<(u64, f64)> = completed_points
        .iter()
        .copied()
        .filter(|(_, dt)| dt.is_finite() && *dt > 0.0)
        .collect();
    let &(last_isl, last_dt) = valid.last()?;
    let mut sum = 0.0;
    for &target_isl in remaining_isls {
        let pred = if valid.len() >= 3 {
            let pts = &valid[valid.len() - 3..];
            // Distinct x check before Lagrange division.
            if pts[0].0 != pts[1].0 && pts[1].0 != pts[2].0 && pts[0].0 != pts[2].0 {
                let x = target_isl as f64;
                let mut total = 0.0;
                for (i, &(xi_u, yi)) in pts.iter().enumerate() {
                    let xi = xi_u as f64;
                    let mut term = yi;
                    for (j, &(xj_u, _)) in pts.iter().enumerate() {
                        if i != j {
                            let xj = xj_u as f64;
                            term *= (x - xj) / (xi - xj);
                        }
                    }
                    total += term;
                }
                if total.is_finite() {
                    total.max(last_dt)
                } else {
                    last_dt
                }
            } else {
                last_dt
            }
        } else {
            let ratio = (target_isl.max(last_isl) as f64) / (last_isl.max(1) as f64);
            (last_dt * ratio).max(last_dt)
        };
        sum += pred;
    }
    Some(sum.max(0.0))
}

/// Rolling ETA input across steps within the current cell, remaining cells in the repeat, and remaining repeats.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepEtaInput {
    pub(crate) completed_steps: u32,
    pub(crate) total_steps: u32,
    pub(crate) step_elapsed_secs: f64,
    pub(crate) cell_current: u32,
    pub(crate) cell_total: u32,
    pub(crate) completed_cells_in_repeat: u32,
    pub(crate) completed_cells_elapsed_secs: f64,
    pub(crate) repeat_current: u32,
    pub(crate) repeat_total: u32,
    pub(crate) completed_repeats: u32,
    pub(crate) completed_repeats_elapsed_secs: f64,
}

/// Estimate total remaining seconds across the active cell's steps, remaining cells in the current repeat,
/// and remaining repeats. Returns `None` until at least one step, cell, or repeat has produced positive timing.
pub(crate) fn estimate_step_eta(inp: StepEtaInput) -> Option<f64> {
    let rem_steps = inp.total_steps.saturating_sub(inp.completed_steps);
    let rem_cells_this_repeat = inp.cell_total.saturating_sub(inp.cell_current);
    let rem_repeats = inp.repeat_total.saturating_sub(inp.repeat_current);

    let step_rate = if inp.completed_steps > 0
        && inp.step_elapsed_secs.is_finite()
        && inp.step_elapsed_secs > 0.0
    {
        Some(inp.step_elapsed_secs / f64::from(inp.completed_steps))
    } else {
        None
    };

    let cell_mean = if inp.completed_cells_in_repeat > 0
        && inp.completed_cells_elapsed_secs.is_finite()
        && inp.completed_cells_elapsed_secs > 0.0
    {
        Some(inp.completed_cells_elapsed_secs / f64::from(inp.completed_cells_in_repeat))
    } else {
        step_rate.map(|per_step| per_step * f64::from(inp.total_steps.max(1)))
    };

    let repeat_mean = if inp.completed_repeats > 0
        && inp.completed_repeats_elapsed_secs.is_finite()
        && inp.completed_repeats_elapsed_secs > 0.0
    {
        Some(inp.completed_repeats_elapsed_secs / f64::from(inp.completed_repeats))
    } else {
        cell_mean.map(|per_cell| per_cell * f64::from(inp.cell_total.max(1)))
    };

    if step_rate.is_none() && cell_mean.is_none() && repeat_mean.is_none() {
        return None;
    }

    let current_cell_rem = match step_rate {
        Some(per_step) => per_step * f64::from(rem_steps),
        None => cell_mean.unwrap_or(0.0),
    };
    let other_cells_rem = cell_mean.unwrap_or(0.0) * f64::from(rem_cells_this_repeat);
    let other_repeats_rem = repeat_mean.unwrap_or(0.0) * f64::from(rem_repeats);
    let total = (current_cell_rem + other_cells_rem + other_repeats_rem).max(0.0);
    total.is_finite().then_some(total)
}

/// Owned temporary directory removed automatically on drop (avoids adding external `tempfile` crate).
pub(crate) struct OwnedTempDir(PathBuf);

impl OwnedTempDir {
    pub(crate) fn new(prefix: &str) -> io::Result<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for OwnedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_round_trips_progress_and_leaves_no_tmp_files() {
        let dir = OwnedTempDir::new("poot-prog-test").unwrap();
        let results = dir.path().join("results");
        let run_dir = results.join("2026-12-23-radeon-qwen4-140000");
        std::fs::create_dir_all(&run_dir).unwrap();

        let mut p = LiveBenchProgress::new(
            "2026-12-23-radeon-qwen4-140000",
            Some("local-100".into()),
            BenchTarget::Local,
            "2026-12-23T14:00:00Z".into(),
            3,
            2,
        );
        p.phase = BenchPhase::Cooling;
        p.model = Some("qwen4-35b-a3b-q6".into());
        p.scenario = Some("real-usage-serve".into());
        p.framework = Some("poot".into());
        p.backend = Some("rocm".into());
        p.concurrency = Some(1);
        p.thermal = ThermalSnapshot {
            gpu_c: Some(71.5),
            gpu_limit_c: Some(65.0),
            cpu_c: Some(70.0),
            cpu_limit_c: Some(67.0),
            sclk_mhz: Some(2755.0),
            throttled: false,
        };
        p.write_for_run(&results, Some(&run_dir), "local-100")
            .unwrap();

        let loaded = read_progress_json(&results, "local-100").expect("sidecar progress.json");
        assert_eq!(loaded, p);
        assert!(run_dir.join("progress.json").is_file());
        // Nothing `.orchestrator` was placed inside `results/` itself.
        let names: Vec<String> = std::fs::read_dir(&results)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["2026-12-23-radeon-qwen4-140000"]);
        // No leftover `.tmp` file in progress sidecar dir.
        for entry in std::fs::read_dir(progress_dir(&results)).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            assert!(!name.ends_with(".tmp"), "leftover tmp file: {name}");
        }
        let line = loaded.summary_line();
        assert!(line.contains("phase=cooling"), "{line}");
        assert!(line.contains("gpu=72/65C"), "{line}");
        assert!(line.contains("cpu=70/67C"), "{line}");
    }

    #[test]
    fn curve_eta_extrapolates_superlinear_context_growth_and_never_drops_below_last_point() {
        // Quadratic growth: y(isl) = 2 + 0.001*isl + 1e-6*isl^2
        let f = |isl: u64| 2.0 + 0.001 * (isl as f64) + 1e-6 * ((isl * isl) as f64);
        let pts = vec![(512, f(512)), (1024, f(1024)), (2048, f(2048))];
        let eta = estimate_isl_curve_eta(&pts, &[4096, 8192]).expect("3-point curve eta");
        let exact = f(4096) + f(8192);
        assert!(
            (eta - exact).abs() < 1e-6,
            "expected quadratic exact match {exact}, got {eta}"
        );

        // Even if noisy points bend downward, clamping ensures each remaining ISL >= last measured duration.
        let noisy = vec![(512, 10.0), (1024, 25.0), (2048, 20.0)];
        let clamped = estimate_isl_curve_eta(&noisy, &[4096]).expect("clamped eta");
        assert!(clamped >= 20.0, "clamped={clamped}");

        // 1-point bootstrap gives an immediate proportional estimate instead of None.
        let one_pt = estimate_isl_curve_eta(&[(1024, 5.0)], &[2048, 4096]).expect("1-point eta");
        assert!(
            (one_pt - 30.0).abs() < 1e-6,
            "expected 10 + 20 = 30s, got {one_pt}"
        );
    }

    #[test]
    fn step_eta_combines_remaining_steps_cells_and_repeats() {
        // Cold start with zero completed timing -> None.
        assert_eq!(
            estimate_step_eta(StepEtaInput {
                completed_steps: 0,
                total_steps: 8,
                step_elapsed_secs: 0.0,
                cell_current: 1,
                cell_total: 2,
                completed_cells_in_repeat: 0,
                completed_cells_elapsed_secs: 0.0,
                repeat_current: 1,
                repeat_total: 3,
                completed_repeats: 0,
                completed_repeats_elapsed_secs: 0.0,
            }),
            None
        );

        // 4/8 steps took 20s (5s/step -> 20s left in cell 1; cell_mean=40s -> 40s for cell 2; repeat_mean=80s -> 160s for repeats 2 & 3).
        let eta = estimate_step_eta(StepEtaInput {
            completed_steps: 4,
            total_steps: 8,
            step_elapsed_secs: 20.0,
            cell_current: 1,
            cell_total: 2,
            completed_cells_in_repeat: 0,
            completed_cells_elapsed_secs: 0.0,
            repeat_current: 1,
            repeat_total: 3,
            completed_repeats: 0,
            completed_repeats_elapsed_secs: 0.0,
        })
        .expect("finite step eta");
        assert!((eta - 220.0).abs() < 1e-6, "expected 220s, got {eta}");
    }

    #[test]
    fn discover_active_local_filters_dead_pids_terminal_runs_and_known_db_plans() {
        let dir = OwnedTempDir::new("poot-prog-disc").unwrap();
        let results = dir.path().join("results");
        std::fs::create_dir_all(&results).unwrap();

        let mut live_standalone = LiveBenchProgress::new(
            "standalone-live",
            None,
            BenchTarget::Local,
            "2026-12-23T14:00:00Z".into(),
            1,
            1,
        );
        live_standalone.pid = Some(4242);
        live_standalone.phase = BenchPhase::Measuring;
        live_standalone
            .write_for_run(&results, None, "standalone-live")
            .unwrap();

        let mut dead_pid = live_standalone.clone();
        dead_pid.run_id = "standalone-dead".into();
        dead_pid.pid = Some(9999);
        dead_pid
            .write_for_run(&results, None, "standalone-dead")
            .unwrap();

        let mut finished = live_standalone.clone();
        finished.run_id = "standalone-done".into();
        finished.phase = BenchPhase::Done;
        finished
            .write_for_run(&results, None, "standalone-done")
            .unwrap();

        let mut db_tracked = live_standalone.clone();
        db_tracked.run_id = "run-db".into();
        db_tracked.plan_id = Some("local-db-1".into());
        db_tracked
            .write_for_run(&results, None, "local-db-1")
            .unwrap();

        let found = discover_active_local(&results, &["local-db-1".to_string()], |pid| pid == 4242);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].run_id, "standalone-live");
    }
}
