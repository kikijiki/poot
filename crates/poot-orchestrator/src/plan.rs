//! Matrix planning and simulated dry-run (`poot-orchestrator plan`, ADR-0121 stage 5, design 7, 8.2, 9.3, SC-020).
//!
//! Asks `benchmarks/harness/bench.py plan-cells --json` for missing or unverified cells against a results root,
//! validates `[[gpu_class]]` and per-model `gpu_classes` in `benchmarks/manifest.toml`, groups cells into
//! `(class, model, scenario)` jobs, estimates start cost and runtime (design 7), orders jobs longest-first per
//! class (design 5.1), writes optional `-o <plan>.toml` for `run --plan`, and optionally runs the plan through
//! the isolated loopback simulator (`--simulate [scenario]`).
//!
//! Simulate-mode isolation (design 9.3): `plan` and `plan --simulate` NEVER read `RUNPOD_API_KEY`, NEVER contact
//! any non-loopback host, and `--simulate` NEVER opens or creates the host state database.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::cli::PlanArgs;
use crate::db::Db;
use crate::manifest::{Manifest, ManifestError, ManifestGpuClass, parse_manifest};
use crate::sim::harness::{ScenarioReport, run_scenario};
use crate::sim::scenario::{
    GpuCatalogEntry, PodProfileSpec, Scenario, ScenarioExpect, ScenarioJob,
};
use crate::sim::world::DEFAULT_DISK_USD_PER_GB_HR;

/// Typed errors for matrix planning and simulated runs (no `anyhow` in library modules).
#[derive(Debug, thiserror::Error)]
pub(crate) enum PlanError {
    #[error("read file {path}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("write file {path}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("manifest validation failed")]
    Manifest(#[from] ManifestError),
    #[error("cannot locate repo root for default manifest (pass --manifest): {command}")]
    RepoRoot { command: &'static str },
    #[error("bench.py not found next to {manifest} (expected {expected})")]
    BenchPyNotFound {
        manifest: PathBuf,
        expected: PathBuf,
    },
    #[error("spawn python3 {script}")]
    SpawnBenchPy {
        script: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("bench.py plan-cells failed (exit {code:?}): {stderr}")]
    BenchPyFailed { code: Option<i32>, stderr: String },
    #[error("parse bench.py plan-cells JSON")]
    ParsePlanCellsJson(#[from] serde_json::Error),
    #[error("serialize plan TOML")]
    SerializePlanToml(#[from] toml::ser::Error),
    #[error("parse plan TOML from {path}")]
    ParsePlanToml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("scenario {name:?} not found (searched {searched})")]
    ScenarioNotFound { name: String, searched: PathBuf },
    #[error("parse overlay scenario TOML from {path}")]
    ParseOverlayScenario {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("plan simulation {scenario_id:?} failed: {failure}")]
    SimulationFailed {
        scenario_id: String,
        failure: String,
    },
    #[error(
        "simulate-mode isolation violated: RUNPOD_API_KEY read count increased from {before} to {after}"
    )]
    SimulateReadApiKey { before: usize, after: usize },
    #[error("plan file {path} declares unsupported schema_version {found} (expected 1)")]
    UnsupportedPlanSchema { path: PathBuf, found: u32 },
    #[error("plan file {path} job {job_id:?} references undeclared gpu_class {class_id:?}")]
    UnknownPlanClass {
        path: PathBuf,
        job_id: String,
        class_id: String,
    },
    #[error("plan file {path} job {job_id:?} has zero repeats")]
    ZeroRepeats { path: PathBuf, job_id: String },
    #[error("plan file {path} job {job_id:?} has non-positive budget_s {budget_s}")]
    NonPositiveBudget {
        path: PathBuf,
        job_id: String,
        budget_s: i64,
    },
}

/// JSON payload emitted by `benchmarks/harness/bench.py plan-cells --json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct PlanCellsOutput {
    pub(crate) schema_version: u32,
    pub(crate) manifest: String,
    pub(crate) results_dir: Option<String>,
    pub(crate) repeats: u32,
    pub(crate) gpu_classes: Vec<ManifestGpuClass>,
    pub(crate) summary: PlanCellsSummary,
    pub(crate) cells: Vec<PlannedCell>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct PlanCellsSummary {
    pub(crate) total_required: usize,
    pub(crate) verified: usize,
    pub(crate) missing: usize,
    pub(crate) unverified: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct PlannedCell {
    pub(crate) gpu_class: String,
    pub(crate) model: String,
    pub(crate) scenario: String,
    pub(crate) framework: String,
    pub(crate) concurrency: Option<u32>,
    pub(crate) precision: String,
    pub(crate) status: String,
    pub(crate) reason: String,
    pub(crate) repeats_have: u32,
    pub(crate) repeats_needed: u32,
}

/// One cell entry persisted inside a `[[job]]` of `<plan>.toml`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct PlannedCellRef {
    pub(crate) framework: String,
    #[serde(default)]
    pub(crate) concurrency: Option<u32>,
    pub(crate) precision: String,
    pub(crate) status: String,
    pub(crate) repeats_have: u32,
    pub(crate) repeats_needed: u32,
}

/// One planned benchmark job (`(gpu_class, model, scenario)`), serialized in `<plan>.toml`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub(crate) struct PlannedJob {
    pub(crate) id: String,
    pub(crate) class_id: String,
    pub(crate) model: String,
    pub(crate) scenario: String,
    pub(crate) repeats: u32,
    pub(crate) per_repeat_est_s: i64,
    pub(crate) est_s: i64,
    pub(crate) budget_s: i64,
    pub(crate) est_usd: f64,
    pub(crate) cells: Vec<PlannedCellRef>,
}

/// Per-GPU-class roll-up of a plan (design 8.2).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub(crate) struct ClassPlanSummary {
    pub(crate) class_id: String,
    pub(crate) gpu_types: Vec<String>,
    pub(crate) clouds: Vec<String>,
    pub(crate) max_price_per_hour: f64,
    pub(crate) expected_start_s: i64,
    pub(crate) work_s: i64,
    pub(crate) total_s: i64,
    pub(crate) hours: f64,
    pub(crate) est_usd: f64,
    pub(crate) recommended_budget_usd: f64,
    pub(crate) job_count: usize,
    pub(crate) cell_count: usize,
}

/// Serializable plan artifact written by `poot-orchestrator plan -o <path>` and consumed by
/// `poot-orchestrator run --plan <path> --budget-usd <USD>`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub(crate) struct PlanFile {
    pub(crate) schema_version: u32,
    pub(crate) manifest: String,
    pub(crate) manifest_sha256: String,
    pub(crate) results_dir: Option<String>,
    pub(crate) repeats: u32,
    pub(crate) total_required_cells: usize,
    pub(crate) verified_cells: usize,
    pub(crate) missing_cells: usize,
    pub(crate) unverified_cells: usize,
    pub(crate) total_hours: f64,
    pub(crate) total_est_usd: f64,
    pub(crate) recommended_budget_usd: f64,
    #[serde(default)]
    pub(crate) gpu_classes: Vec<ManifestGpuClass>,
    #[serde(default)]
    pub(crate) classes: Vec<ClassPlanSummary>,
    #[serde(default)]
    pub(crate) jobs: Vec<PlannedJob>,
}

/// Read and validate a `<plan>.toml` file for `poot-orchestrator run --plan`.
pub(crate) fn load_plan_file(path: &Path) -> Result<PlanFile, PlanError> {
    let raw = std::fs::read_to_string(path).map_err(|source| PlanError::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;
    let plan: PlanFile = toml::from_str(&raw).map_err(|source| PlanError::ParsePlanToml {
        path: path.to_path_buf(),
        source,
    })?;
    if plan.schema_version != 1 {
        return Err(PlanError::UnsupportedPlanSchema {
            path: path.to_path_buf(),
            found: plan.schema_version,
        });
    }
    crate::manifest::validate_gpu_classes(&plan.gpu_classes)?;
    let known: std::collections::HashSet<&str> =
        plan.gpu_classes.iter().map(|c| c.id.as_str()).collect();
    for job in &plan.jobs {
        if !known.contains(job.class_id.as_str()) {
            return Err(PlanError::UnknownPlanClass {
                path: path.to_path_buf(),
                job_id: job.id.clone(),
                class_id: job.class_id.clone(),
            });
        }
        if job.repeats == 0 {
            return Err(PlanError::ZeroRepeats {
                path: path.to_path_buf(),
                job_id: job.id.clone(),
            });
        }
        if job.budget_s <= 0 {
            return Err(PlanError::NonPositiveBudget {
                path: path.to_path_buf(),
                job_id: job.id.clone(),
                budget_s: job.budget_s,
            });
        }
    }
    Ok(plan)
}

/// Optional historical timing inputs read from the local state DB (read-only when present; never created in
/// simulate mode).
#[derive(Debug, Default)]
pub(crate) struct HistoryEstimates {
    /// `(model, class_id)` -> median completed repeat duration in seconds.
    pub(crate) repeat_medians: HashMap<(String, String), i64>,
    /// `class_id` -> expected start seconds `E[S_c]` from design 7.
    pub(crate) class_starts: HashMap<String, i64>,
}

impl HistoryEstimates {
    /// Populate from an already-existing SQLite state DB (returns empty defaults if the file does not exist or
    /// belongs to another schema, without ever creating a database file).
    pub(crate) fn from_existing_db(state_db: &str, manifest: &Manifest) -> Self {
        let path = Path::new(state_db);
        if !path.is_file() {
            return Self::default();
        }
        let Ok(db) = Db::open(state_db) else {
            return Self::default();
        };
        Self::from_db(&db, manifest)
    }

    pub(crate) fn from_db(db: &Db, manifest: &Manifest) -> Self {
        let mut out = Self::default();
        for model in &manifest.models {
            for class_id in &model.gpu_classes {
                if let Ok(mut samples) = db.completed_repeat_durations(&model.id, class_id, 10)
                    && !samples.is_empty()
                {
                    samples.sort_unstable();
                    let median = samples[samples.len() / 2].max(60);
                    out.repeat_medians
                        .insert((model.id.clone(), class_id.clone()), median);
                }
            }
        }
        for class in &manifest.gpu_classes {
            if let Ok(Some(est)) = db.class_expected_start_secs(&class.id) {
                out.class_starts.insert(class.id.clone(), est);
            }
        }
        out
    }
}

/// Expected start time `E[S_c] = T_ok + ((1 - p_c) / p_c) * T_fail` (design 7), with Beta(2, 1) prior on `p_c`.
pub(crate) fn expected_start_secs_formula(
    boot_ok_secs: &[i64],
    pods_created: usize,
    pods_reached_idle: usize,
    fallback_boot_deadline_secs: i64,
) -> i64 {
    // Beta(2, 1) prior: p_c = (idle + 2) / (created + 3).
    let p_c = (pods_reached_idle as f64 + 2.0) / (pods_created as f64 + 3.0);
    let (t_ok, t_fail) = if boot_ok_secs.is_empty() {
        (
            480.0_f64,
            fallback_boot_deadline_secs.clamp(900, 3600) as f64,
        )
    } else {
        let mut sorted = boot_ok_secs.to_vec();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2].max(60) as f64;
        let p90_idx = (sorted.len() * 9 / 10).min(sorted.len() - 1);
        let p90 = sorted[p90_idx].max(60) as f64;
        let t_fail = (1.5 * p90).clamp(900.0, 3600.0);
        (median, t_fail)
    };
    let expected = t_ok + ((1.0 - p_c) / p_c) * t_fail;
    expected.round().max(60.0) as i64
}

fn default_per_repeat_secs(size_class: Option<&str>) -> i64 {
    // Seeded from design section 2 measurements (with 2x pessimism fallback for unknown sizes).
    match size_class {
        Some("small") => 300,
        Some("mid") => 600,
        Some("xl") => 900,
        _ => 600,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut hex = String::with_capacity(64);
    for b in digest.as_ref() {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

fn round_up_cents(usd: f64) -> f64 {
    ((usd * 100.0).ceil() / 100.0).max(0.0)
}

fn sanitize_job_slug(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Build a [`PlanFile`] from the parsed manifest, `bench.py plan-cells --json` output, and historical timings.
/// Pure function: no I/O, deterministic ordering.
pub(crate) fn build_plan(
    manifest: &Manifest,
    manifest_src: &str,
    cells_out: &PlanCellsOutput,
    history: &HistoryEstimates,
) -> PlanFile {
    let class_map: HashMap<&str, &ManifestGpuClass> = manifest
        .gpu_classes
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();

    // Group missing/unverified cells into one job per (class_id, model, scenario).
    let mut grouped: BTreeMap<(String, String, String), Vec<&PlannedCell>> = BTreeMap::new();
    for cell in &cells_out.cells {
        grouped
            .entry((
                cell.gpu_class.clone(),
                cell.model.clone(),
                cell.scenario.clone(),
            ))
            .or_default()
            .push(cell);
    }

    let mut jobs_by_class: BTreeMap<String, Vec<PlannedJob>> = BTreeMap::new();
    for ((class_id, model_id, scenario_id), group) in grouped {
        let Some(class_cfg) = class_map.get(class_id.as_str()) else {
            continue;
        };
        let model_info = manifest.model(&model_id);
        let repeats = group
            .iter()
            .map(|c| c.repeats_needed)
            .max()
            .unwrap_or(cells_out.repeats)
            .max(1);
        let per_repeat_est_s = history
            .repeat_medians
            .get(&(model_id.clone(), class_id.clone()))
            .copied()
            .unwrap_or_else(|| {
                default_per_repeat_secs(model_info.and_then(|m| m.size_class.as_deref()))
            });
        let est_s = per_repeat_est_s.saturating_mul(i64::from(repeats));
        let sweep_cap_s = (4 * 3600_i64).saturating_mul(i64::from(repeats));
        let budget_s = est_s.saturating_mul(3).saturating_div(2).min(sweep_cap_s);
        let hourly_rate = class_cfg.max_price_per_hour
            + f64::from(class_cfg.container_disk_gb) * DEFAULT_DISK_USD_PER_GB_HR;
        let est_usd = (est_s as f64 / 3600.0) * hourly_rate;
        let cells: Vec<PlannedCellRef> = group
            .iter()
            .map(|c| PlannedCellRef {
                framework: c.framework.clone(),
                concurrency: c.concurrency,
                precision: c.precision.clone(),
                status: c.status.clone(),
                repeats_have: c.repeats_have,
                repeats_needed: c.repeats_needed,
            })
            .collect();
        let job_id = format!(
            "{}--{}--{}",
            sanitize_job_slug(&class_id),
            sanitize_job_slug(&model_id),
            sanitize_job_slug(&scenario_id),
        );
        jobs_by_class
            .entry(class_id.clone())
            .or_default()
            .push(PlannedJob {
                id: job_id,
                class_id,
                model: model_id,
                scenario: scenario_id,
                repeats,
                per_repeat_est_s,
                est_s,
                budget_s,
                est_usd,
                cells,
            });
    }

    let mut ordered_jobs = Vec::new();
    let mut class_summaries = Vec::new();
    let mut active_classes = Vec::new();
    let mut total_hours = 0.0_f64;
    let mut total_est_usd = 0.0_f64;
    let mut total_recommended_budget = 0.0_f64;

    for class_cfg in &manifest.gpu_classes {
        let Some(mut jobs) = jobs_by_class.remove(&class_cfg.id) else {
            continue;
        };
        // Design 5.1: longest job first (LPT), tie-broken deterministically by model then scenario.
        jobs.sort_by(|a, b| {
            b.est_s
                .cmp(&a.est_s)
                .then_with(|| a.model.cmp(&b.model))
                .then_with(|| a.scenario.cmp(&b.scenario))
        });

        let fallback_boot = class_cfg
            .boot_deadline_min
            .map(|m| i64::try_from(m).unwrap_or(i64::MAX).saturating_mul(60))
            .unwrap_or(1200);
        let expected_start_s = history
            .class_starts
            .get(&class_cfg.id)
            .copied()
            .unwrap_or_else(|| expected_start_secs_formula(&[], 0, 0, fallback_boot));
        let idle_ttl_s = i64::try_from(class_cfg.idle_ttl_min)
            .unwrap_or(i64::MAX)
            .saturating_mul(60);
        let work_s: i64 = jobs.iter().map(|j| j.est_s).sum();
        let budget_work_s: i64 = jobs.iter().map(|j| j.budget_s).sum();
        let total_s = expected_start_s
            .saturating_add(work_s)
            .saturating_add(idle_ttl_s);
        let hours = total_s as f64 / 3600.0;
        let hourly_rate = class_cfg.max_price_per_hour
            + f64::from(class_cfg.container_disk_gb) * DEFAULT_DISK_USD_PER_GB_HR;
        let est_usd = hours * hourly_rate;
        let worst_case_s = expected_start_s
            .saturating_add(budget_work_s)
            .saturating_add(idle_ttl_s)
            .saturating_add(900);
        let recommended_budget_usd = round_up_cents((worst_case_s as f64 / 3600.0) * hourly_rate);
        let cell_count: usize = jobs.iter().map(|j| j.cells.len()).sum();

        total_hours += hours;
        total_est_usd += est_usd;
        total_recommended_budget += recommended_budget_usd;

        class_summaries.push(ClassPlanSummary {
            class_id: class_cfg.id.clone(),
            gpu_types: class_cfg.gpu_types.clone(),
            clouds: class_cfg.clouds.clone(),
            max_price_per_hour: class_cfg.max_price_per_hour,
            expected_start_s,
            work_s,
            total_s,
            hours,
            est_usd,
            recommended_budget_usd,
            job_count: jobs.len(),
            cell_count,
        });
        active_classes.push(class_cfg.clone());
        ordered_jobs.extend(jobs);
    }

    PlanFile {
        schema_version: 1,
        manifest: cells_out.manifest.clone(),
        manifest_sha256: sha256_hex(manifest_src.as_bytes()),
        results_dir: cells_out.results_dir.clone(),
        repeats: cells_out.repeats,
        total_required_cells: cells_out.summary.total_required,
        verified_cells: cells_out.summary.verified,
        missing_cells: cells_out.summary.missing,
        unverified_cells: cells_out.summary.unverified,
        total_hours,
        total_est_usd,
        recommended_budget_usd: round_up_cents(total_recommended_budget),
        gpu_classes: active_classes,
        classes: class_summaries,
        jobs: ordered_jobs,
    }
}

/// Convert a [`PlanFile`] (plus an optional fault-injection overlay [`Scenario`]) into a runnable simulated
/// [`Scenario`]. Pure function: never touches the network, `RUNPOD_API_KEY`, or the host state DB.
pub(crate) fn plan_to_sim_scenario(
    plan: &PlanFile,
    overlay: Option<&Scenario>,
    seed: u64,
) -> Scenario {
    let mut catalog: Vec<GpuCatalogEntry> = Vec::new();
    let mut seen_gpus: std::collections::HashSet<String> = std::collections::HashSet::new();
    let class_map: HashMap<&str, &ManifestGpuClass> = plan
        .gpu_classes
        .iter()
        .map(|c| (c.id.as_str(), c))
        .collect();

    for c in &plan.gpu_classes {
        let offers_secure = c.clouds.iter().any(|cl| cl == "SECURE");
        let offers_community = c.clouds.iter().any(|cl| cl == "COMMUNITY");
        let secure_price = (c.max_price_per_hour * 0.85).max(0.10);
        let community_price = (c.max_price_per_hour * 0.65).max(0.08);
        for gpu in &c.gpu_types {
            let norm = crate::runpod::normalize_gpu_type_id(gpu).to_string();
            if seen_gpus.insert(norm.clone()) {
                catalog.push(GpuCatalogEntry {
                    id: norm.clone(),
                    name: norm,
                    secure: offers_secure,
                    community: offers_community,
                    secure_price,
                    community_price,
                    cuda_version: c.min_cuda.clone().unwrap_or_else(|| "12.8".to_string()),
                    memory_gb: 24,
                });
            }
        }
    }

    let total_max_burn: f64 = plan
        .gpu_classes
        .iter()
        .map(|c| c.max_price_per_hour)
        .sum::<f64>()
        + 0.5;
    let sim_budget = (plan.recommended_budget_usd.max(1.0) * 1.5).ceil();
    let sim_balance = overlay
        .map(|o| o.balance_usd)
        .unwrap_or_else(|| (sim_budget * 2.0 + 10.0).max(50.0));

    // Scale simulated per-repeat sweep duration so multi-job plans stay fast in virtual time and fit within
    // one pod's max age, while keeping real multi-tick scheduling, upload, and pod reuse behavior intact.
    let pod_profiles = overlay
        .filter(|o| !o.pod_profiles.is_empty())
        .map(|o| o.pod_profiles.clone())
        .unwrap_or_else(|| {
            vec![PodProfileSpec {
                running_after_secs: 15,
                ssh_publish_after_secs: Some(30),
                listing_lag_secs: 0,
                uplink_mbps: 100.0,
                ghost_after_reads: None,
                exec_duration_secs: 5,
                sweep_duration_secs: 60,
                gpu_name: "NVIDIA GeForce RTX 3090".to_string(),
                gpu_driver: "570.124".to_string(),
                cpu: "AMD EPYC 7763 64-Core Processor".to_string(),
                sweep_exit_code: 0,
                sweep_failures: 0,
                fail_after_repeats: 0,
                sweep_log: String::new(),
                set_error_reason: None,
                ssh_host: None,
                gpu_dies_after_secs: None,
                empty_downloads: 0,
                download_exit_code: 0,
                download_log: String::new(),
            }]
        });

    let jobs: Vec<ScenarioJob> = plan
        .jobs
        .iter()
        .map(|job| {
            let class_cfg = class_map[job.class_id.as_str()];
            let primary_cloud = class_cfg
                .clouds
                .first()
                .map(|c| c.to_ascii_lowercase())
                .unwrap_or_else(|| "secure".to_string());
            let sim_job_budget_secs = (u64::from(job.repeats) * 300).max(600);
            ScenarioJob {
                id: job.id.clone(),
                kind: "bench".to_string(),
                gpu_types: class_cfg.gpu_types.join(","),
                cloud: primary_cloud,
                image: class_cfg.image.clone(),
                max_price_per_hour: Some(class_cfg.max_price_per_hour),
                container_disk_gb: class_cfg.container_disk_gb,
                repeats: job.repeats,
                cmd: String::new(),
                upload_bytes: 0,
                job_budget_secs: sim_job_budget_secs,
                class_id: Some(job.class_id.clone()),
                upload_sha256: None,
                submit_at_secs: 0,
                hold_duration_secs: None,
                hold_release_after_secs: None,
                budget_usd: Some(sim_budget),
                model: job.model.clone(),
                needs_gguf: false,
                plan: Some("plan-sim".to_string()),
                clouds: class_cfg.clouds.clone(),
                min_cuda: class_cfg.min_cuda.clone(),
                scenario_name: Some(job.scenario.clone()),
                est_s: Some(job.est_s),
                idle_ttl_secs: Some(
                    i64::try_from(class_cfg.idle_ttl_min)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(60),
                ),
                max_age_secs: Some(
                    i64::try_from(class_cfg.max_age_h)
                        .unwrap_or(i64::MAX)
                        .saturating_mul(3600),
                ),
                boot_deadline_secs: class_cfg
                    .boot_deadline_min
                    .map(|m| i64::try_from(m).unwrap_or(i64::MAX).saturating_mul(60)),
                data_centers: class_cfg.data_centers.clone(),
            }
        })
        .collect();

    let class_count = plan.gpu_classes.len().max(1) as u32;
    let job_count = jobs.len().max(1) as u32;
    Scenario {
        id: overlay
            .map(|o| format!("plan-sim+{}", o.id))
            .unwrap_or_else(|| "plan-sim".to_string()),
        description: format!(
            "Simulated schedule for {} job(s) across {} GPU class(es)",
            jobs.len(),
            plan.gpu_classes.len()
        ),
        seed,
        balance_usd: sim_balance,
        billing_mode: overlay
            .map(|o| o.billing_mode.clone())
            .unwrap_or_else(|| "PREPAID".to_string()),
        budget_usd: sim_budget,
        max_burn_usd_per_hour: Some(total_max_burn.max(2.0)),
        spend_rate_limit: overlay.map(|o| o.spend_rate_limit).unwrap_or(80.0),
        disk_usd_per_gb_hr: overlay
            .map(|o| o.disk_usd_per_gb_hr)
            .unwrap_or(DEFAULT_DISK_USD_PER_GB_HR),
        give_up_after_min: overlay.and_then(|o| o.give_up_after_min),
        max_pod_age_min: 12 * 60,
        provision_timeout_s: 1200,
        idle_ttl_secs: 900,
        tick_secs: 30,
        foreign_pods: overlay.map(|o| o.foreign_pods.clone()).unwrap_or_default(),
        gpu_catalog: catalog,
        pod_profiles,
        jobs,
        events: overlay.map(|o| o.events.clone()).unwrap_or_default(),
        expect: ScenarioExpect {
            max_tick_virtual_secs: 60,
            ..ScenarioExpect::default()
        },
        max_creates_per_plan: Some(2 * job_count + 2),
        max_creates_per_hour: Some(4 * class_count + 4),
    }
}

/// Format a plan summary and per-class job order (design 8.2).
pub(crate) fn render_plan_text(plan: &PlanFile, out: &mut impl Write) -> std::io::Result<()> {
    writeln!(out, "Plan for {}", plan.manifest)?;
    if let Some(dir) = &plan.results_dir {
        writeln!(out, "Results root: {dir}")?;
    }
    writeln!(
        out,
        "Cells: {} required ({} verified, {} missing, {} unverified), target repeats = {}",
        plan.total_required_cells,
        plan.verified_cells,
        plan.missing_cells,
        plan.unverified_cells,
        plan.repeats
    )?;
    if plan.jobs.is_empty() {
        writeln!(out, "Nothing to run: every required cell is verified.")?;
        return Ok(());
    }
    writeln!(
        out,
        "Totals: {} job(s) across {} class(es), est {:.2} h, est ${:.2}, recommended --budget-usd {:.2}",
        plan.jobs.len(),
        plan.classes.len(),
        plan.total_hours,
        plan.total_est_usd,
        plan.recommended_budget_usd
    )?;
    for summary in &plan.classes {
        writeln!(out)?;
        writeln!(
            out,
            "Class {} ({})  clouds=[{}]  cap=${:.2}/h  E[start]={}m",
            summary.class_id,
            summary.gpu_types.join(", "),
            summary.clouds.join(", "),
            summary.max_price_per_hour,
            (summary.expected_start_s + 59) / 60,
        )?;
        writeln!(
            out,
            "  {:<3} {:<20} {:<18} {:>3} {:>7} {:>8}  cells",
            "#", "model", "scenario", "rep", "est", "est_usd"
        )?;
        for (idx, job) in plan
            .jobs
            .iter()
            .filter(|j| j.class_id == summary.class_id)
            .enumerate()
        {
            let cell_list: Vec<String> = job
                .cells
                .iter()
                .map(|c| match c.concurrency {
                    Some(n) => format!("{}@x{}({})", c.framework, n, c.status),
                    None => format!("{}({})", c.framework, c.status),
                })
                .collect();
            writeln!(
                out,
                "  {:<3} {:<20} {:<18} {:>3} {:>6}m {:>8}  {}",
                idx + 1,
                job.model,
                job.scenario,
                job.repeats,
                (job.est_s + 59) / 60,
                format!("${:.2}", job.est_usd),
                cell_list.join(", ")
            )?;
        }
        writeln!(
            out,
            "  subtotal: {} job(s), {} cell(s), {:.2} h, est ${:.2}, budget ${:.2}",
            summary.job_count,
            summary.cell_count,
            summary.hours,
            summary.est_usd,
            summary.recommended_budget_usd
        )?;
    }
    Ok(())
}

/// Format the simulated schedule output from `plan --simulate`.
pub(crate) fn render_sim_schedule(
    report: &ScenarioReport,
    out: &mut impl Write,
) -> std::io::Result<()> {
    writeln!(out)?;
    writeln!(
        out,
        "Simulated schedule ({}, seed={}, outcome={})",
        report.id, report.seed, report.outcome
    )?;
    writeln!(
        out,
        "  pods_created={}  virtual_elapsed={:.2}h ({}s)  guard_ledger=${:.4}  mock_ledger=${:.4}  wall={}ms",
        report.pods_created,
        report.virtual_elapsed_secs as f64 / 3600.0,
        report.virtual_elapsed_secs,
        report.guard_ledger_usd,
        report.mock_ledger_usd,
        report.real_elapsed_ms,
    )?;
    writeln!(
        out,
        "  {:<14} {:<20} {:<18} {:<10} {:>7} {:>7} {:>5} {:>3} {:<8}",
        "class", "model", "scenario", "pod", "start", "end", "rep", "att", "state"
    )?;
    for slot in &report.schedule {
        let start = slot
            .started_at_rel_s
            .map(|s| format!("+{}m", s / 60))
            .unwrap_or_else(|| "-".to_string());
        let end = slot
            .ended_at_rel_s
            .map(|s| format!("+{}m", s / 60))
            .unwrap_or_else(|| "-".to_string());
        writeln!(
            out,
            "  {:<14} {:<20} {:<18} {:<10} {:>7} {:>7} {:>2}/{:<2} {:>3} {:<8}",
            slot.class_id,
            slot.model.as_deref().unwrap_or("-"),
            slot.scenario.as_deref().unwrap_or("-"),
            slot.pod_id.as_deref().unwrap_or("-"),
            start,
            end,
            slot.repeats_gathered,
            slot.repeats,
            slot.attempts,
            slot.state,
        )?;
    }
    Ok(())
}

/// Run `poot-orchestrator plan` (and optional `--simulate [scenario]`).
///
/// Never reads `RUNPOD_API_KEY`; in `--simulate` mode never opens or creates `state_db`.
pub(crate) fn cmd_plan(args: &PlanArgs, state_db: &str) -> Result<(), PlanError> {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    execute_plan(args, state_db, &mut lock)
}

pub(crate) fn execute_plan(
    args: &PlanArgs,
    state_db: &str,
    out: &mut impl Write,
) -> Result<(), PlanError> {
    let key_reads_before = crate::workflow::api_key_read_count();
    let manifest_path = resolve_manifest_path(args.manifest.as_deref())?;
    let manifest_src =
        std::fs::read_to_string(&manifest_path).map_err(|source| PlanError::ReadFile {
            path: manifest_path.clone(),
            source,
        })?;
    let manifest = parse_manifest(&manifest_src)?;
    let cells_out = invoke_plan_cells(&manifest_path, args)?;

    // In simulate mode, never open or create the host state DB (strict isolation).
    let history = if args.simulate.is_some() {
        HistoryEstimates::default()
    } else {
        HistoryEstimates::from_existing_db(state_db, &manifest)
    };
    let plan = build_plan(&manifest, &manifest_src, &cells_out, &history);

    if let Some(output_path) = &args.output {
        let toml_text = toml::to_string_pretty(&plan)?;
        std::fs::write(output_path, toml_text).map_err(|source| PlanError::WriteFile {
            path: output_path.clone(),
            source,
        })?;
    }

    if args.json {
        let json = serde_json::to_string_pretty(&plan)?;
        writeln!(out, "{json}").map_err(|source| PlanError::WriteFile {
            path: PathBuf::from("<stdout>"),
            source,
        })?;
    } else {
        render_plan_text(&plan, out).map_err(|source| PlanError::WriteFile {
            path: PathBuf::from("<stdout>"),
            source,
        })?;
    }

    if let Some(sim_arg) = &args.simulate {
        let overlay = if sim_arg.trim().is_empty() {
            None
        } else {
            Some(load_overlay_scenario(sim_arg, &manifest_path)?)
        };
        let seed = args
            .seed
            .or_else(|| overlay.as_ref().map(|o| o.seed))
            .unwrap_or(1);
        let report = simulate_plan(&plan, overlay.as_ref(), seed)?;
        if !args.json {
            render_sim_schedule(&report, out).map_err(|source| PlanError::WriteFile {
                path: PathBuf::from("<stdout>"),
                source,
            })?;
        }
    }

    let key_reads_after = crate::workflow::api_key_read_count();
    if key_reads_after != key_reads_before {
        return Err(PlanError::SimulateReadApiKey {
            before: key_reads_before,
            after: key_reads_after,
        });
    }
    Ok(())
}

/// Execute `plan` inside the isolated loopback simulator and assert `RUNPOD_API_KEY` was never read.
pub(crate) fn simulate_plan(
    plan: &PlanFile,
    overlay: Option<&Scenario>,
    seed: u64,
) -> Result<ScenarioReport, PlanError> {
    let key_reads_before = crate::workflow::api_key_read_count();
    if plan.jobs.is_empty() {
        let after = crate::workflow::api_key_read_count();
        if after != key_reads_before {
            return Err(PlanError::SimulateReadApiKey {
                before: key_reads_before,
                after,
            });
        }
        return Ok(ScenarioReport {
            id: "plan-sim-empty".to_string(),
            seed,
            outcome: "empty".to_string(),
            pods_created: 0,
            virtual_elapsed_secs: 0,
            real_elapsed_ms: 0,
            boundaries: Vec::new(),
            guard_ledger_usd: 0.0,
            mock_ledger_usd: 0.0,
            pool: Default::default(),
            schedule: Vec::new(),
        });
    }
    let scenario = plan_to_sim_scenario(plan, overlay, seed);
    let scenario_id = scenario.id.clone();
    let report =
        run_scenario(&scenario, Some(seed)).map_err(|err| PlanError::SimulationFailed {
            scenario_id,
            failure: format!("{err:#}"),
        })?;
    let after = crate::workflow::api_key_read_count();
    if after != key_reads_before {
        return Err(PlanError::SimulateReadApiKey {
            before: key_reads_before,
            after,
        });
    }
    Ok(report)
}

fn resolve_manifest_path(explicit: Option<&Path>) -> Result<PathBuf, PlanError> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let root = crate::workflow::repo_root().map_err(|_| PlanError::RepoRoot {
        command: "git rev-parse --show-toplevel",
    })?;
    Ok(root.join("benchmarks").join("manifest.toml"))
}

fn resolve_bench_py(manifest_path: &Path) -> Result<PathBuf, PlanError> {
    if let Some(parent) = manifest_path.parent() {
        let candidate = parent.join("harness").join("bench.py");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if let Ok(root) = crate::workflow::repo_root() {
        let candidate = root.join("benchmarks").join("harness").join("bench.py");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let expected = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("harness")
        .join("bench.py");
    Err(PlanError::BenchPyNotFound {
        manifest: manifest_path.to_path_buf(),
        expected,
    })
}

fn invoke_plan_cells(manifest_path: &Path, args: &PlanArgs) -> Result<PlanCellsOutput, PlanError> {
    let bench_py = resolve_bench_py(manifest_path)?;
    let mut cmd = Command::new("python3");
    cmd.arg(&bench_py)
        .arg("--manifest")
        .arg(manifest_path)
        .arg("plan-cells")
        .arg("--json");
    if let Some(dir) = &args.results_dir {
        cmd.arg("--results-dir").arg(dir);
    }
    if let Some(repeats) = args.repeats {
        cmd.arg("--repeats").arg(repeats.to_string());
    }
    if let Some(scenario) = &args.scenario {
        cmd.arg("--scenario").arg(scenario);
    }
    if let Some(models) = &args.models {
        cmd.arg("--model").arg(models);
    }
    if let Some(gpu_class) = &args.gpu_class {
        cmd.arg("--gpu-class").arg(gpu_class);
    }
    let output = cmd.output().map_err(|source| PlanError::SpawnBenchPy {
        script: bench_py,
        source,
    })?;
    if !output.status.success() {
        return Err(PlanError::BenchPyFailed {
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    let parsed: PlanCellsOutput = serde_json::from_slice(&output.stdout)?;
    Ok(parsed)
}

fn load_overlay_scenario(spec: &str, manifest_path: &Path) -> Result<Scenario, PlanError> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        let text = std::fs::read_to_string(&direct).map_err(|source| PlanError::ReadFile {
            path: direct.clone(),
            source,
        })?;
        return toml::from_str(&text).map_err(|source| PlanError::ParseOverlayScenario {
            path: direct,
            source,
        });
    }
    let scenarios_dir = crate::workflow::repo_root()
        .ok()
        .or_else(|| {
            manifest_path
                .parent()
                .and_then(|p| p.parent())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("."))
        .join("crates")
        .join("poot-orchestrator")
        .join("scenarios");
    if let Ok(entries) = std::fs::read_dir(&scenarios_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem == spec || stem.starts_with(&format!("{spec}-")) {
                let text =
                    std::fs::read_to_string(&path).map_err(|source| PlanError::ReadFile {
                        path: path.clone(),
                        source,
                    })?;
                return toml::from_str(&text)
                    .map_err(|source| PlanError::ParseOverlayScenario { path, source });
            }
        }
    }
    Err(PlanError::ScenarioNotFound {
        name: spec.to_string(),
        searched: scenarios_dir,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_manifest_path() -> PathBuf {
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"))
            .join("../../benchmarks/manifest.toml")
    }

    #[test]
    fn expected_start_formula_matches_design_section_7_worked_example() {
        // Design section 7: T_ok = 15m (900s), p = 11/23 -> Beta(2,1) gives 13/26 = 0.5,
        // T_fail = 1.5 * p90 = 36.9m (2214s) => E[S] = 900 + (0.5/0.5) * 2214 = 3114s (~52m).
        let ok_samples = vec![900, 900, 900, 900, 900, 900, 900, 900, 900, 1476];
        let est = expected_start_secs_formula(&ok_samples, 23, 11, 1200);
        assert_eq!(est, 900 + 2214);
    }

    #[test]
    fn sc020_plan_from_empty_results_lists_every_required_cell_and_simulates_without_reading_key() {
        let empty =
            std::env::temp_dir().join(format!("poot-plan-sc020-empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty);
        std::fs::create_dir_all(&empty).unwrap();
        let out_toml = empty.join("plan.toml");
        let manifest_path = repo_manifest_path();

        // 1. From an empty results root, `plan` lists every required cell of the manifest.
        let full_args = PlanArgs {
            manifest: Some(manifest_path.clone()),
            results_dir: Some(empty.clone()),
            repeats: Some(5),
            scenario: None,
            models: None,
            gpu_class: None,
            output: Some(out_toml.clone()),
            simulate: None,
            seed: None,
            json: false,
        };
        let mut buf = Vec::new();
        execute_plan(&full_args, "/nonexistent/state.db", &mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let loaded = load_plan_file(&out_toml).unwrap();
        assert!(loaded.total_required_cells > 0);
        assert_eq!(loaded.verified_cells, 0);
        assert_eq!(loaded.missing_cells, loaded.total_required_cells);
        let planned_cells: usize = loaded.jobs.iter().map(|j| j.cells.len()).sum();
        assert_eq!(
            planned_cells, loaded.total_required_cells,
            "plan must include every required cell of the manifest"
        );
        assert!(text.contains("recommended --budget-usd"), "{text}");

        // 2. `--simulate` runs the real pool scheduler over loopback mock, prints a schedule, and never reads RUNPOD_API_KEY.
        let key_reads_before = crate::workflow::api_key_read_count();
        let sim_args = PlanArgs {
            manifest: Some(manifest_path),
            results_dir: Some(empty.clone()),
            repeats: Some(1),
            scenario: Some("decode-curve".to_string()),
            models: Some("qwen3-0.6b,qwen3-4b".to_string()),
            gpu_class: Some("rtx3090".to_string()),
            output: None,
            simulate: Some(String::new()),
            seed: Some(7),
            json: false,
        };
        let mut sim_buf = Vec::new();
        execute_plan(&sim_args, "/nonexistent/state.db", &mut sim_buf).unwrap();
        let sim_text = String::from_utf8(sim_buf).unwrap();
        assert!(
            sim_text.contains("Simulated schedule (plan-sim, seed=7"),
            "{sim_text}"
        );
        assert!(sim_text.contains("qwen3-0.6b"), "{sim_text}");
        assert!(sim_text.contains("qwen3-4b"), "{sim_text}");
        assert!(
            sim_text.contains("pods_created=1"),
            "two jobs in one class reuse one pod:\n{sim_text}"
        );
        assert_eq!(
            crate::workflow::api_key_read_count(),
            key_reads_before,
            "simulate mode must never read RUNPOD_API_KEY"
        );

        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn load_plan_file_rejects_invalid_gpu_class_zero_repeats_and_nonpositive_budget() {
        let dir = std::env::temp_dir().join(format!("poot-plan-validate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plan.toml");

        let valid_plan = PlanFile {
            schema_version: 1,
            manifest: "benchmarks/manifest.toml".to_string(),
            manifest_sha256: "0".repeat(64),
            results_dir: None,
            repeats: 5,
            total_required_cells: 1,
            verified_cells: 0,
            missing_cells: 1,
            unverified_cells: 0,
            total_hours: 1.0,
            total_est_usd: 0.5,
            recommended_budget_usd: 1.0,
            gpu_classes: vec![ManifestGpuClass {
                id: "rtx3090".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["SECURE".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 120,
                gpu_count: 1,
                min_cuda: Some("12.8".to_string()),
                max_price_per_hour: 0.5,
                idle_ttl_min: 15,
                max_age_h: 12,
                boot_deadline_min: None,
                data_centers: vec![],
            }],
            classes: vec![],
            jobs: vec![PlannedJob {
                id: "job-0".to_string(),
                class_id: "rtx3090".to_string(),
                model: "qwen3-0.6b".to_string(),
                scenario: "decode-curve".to_string(),
                repeats: 5,
                per_repeat_est_s: 60,
                est_s: 300,
                budget_s: 900,
                est_usd: 0.1,
                cells: vec![],
            }],
        };

        let mut bad_class = valid_plan.clone();
        bad_class.gpu_classes[0].max_price_per_hour = -1.0;
        std::fs::write(&path, toml::to_string_pretty(&bad_class).unwrap()).unwrap();
        assert!(matches!(
            load_plan_file(&path),
            Err(PlanError::Manifest(ManifestError::InvalidGpuClassField {
                field: "max_price_per_hour",
                ..
            }))
        ));

        let mut empty_clouds = valid_plan.clone();
        empty_clouds.gpu_classes[0].clouds.clear();
        std::fs::write(&path, toml::to_string_pretty(&empty_clouds).unwrap()).unwrap();
        assert!(matches!(
            load_plan_file(&path),
            Err(PlanError::Manifest(ManifestError::InvalidGpuClassField {
                field: "clouds",
                ..
            }))
        ));

        let mut zero_repeats = valid_plan.clone();
        zero_repeats.jobs[0].repeats = 0;
        std::fs::write(&path, toml::to_string_pretty(&zero_repeats).unwrap()).unwrap();
        assert!(matches!(
            load_plan_file(&path),
            Err(PlanError::ZeroRepeats { .. })
        ));

        let mut bad_budget = valid_plan;
        bad_budget.jobs[0].budget_s = 0;
        std::fs::write(&path, toml::to_string_pretty(&bad_budget).unwrap()).unwrap();
        assert!(matches!(
            load_plan_file(&path),
            Err(PlanError::NonPositiveBudget { budget_s: 0, .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
