//! TOML scenario DSL for the simulated world (design 9.4, 9.5).
//!
//! Scenarios live under `crates/poot-orchestrator/scenarios/` and declare initial account state, GPU catalog,
//! pod boot profiles, jobs, provider fault events, and expected outcomes. Every scenario runs the real pool
//! scheduler against the simulated world.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::cli::CloudChoice;
use crate::hardware::Hardware;

/// Typed errors reading or validating a TOML simulation scenario.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ScenarioError {
    #[error("read scenario file {path}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parse scenario TOML")]
    ParseToml(#[from] toml::de::Error),
    #[error("parse {path}")]
    ParseFile {
        path: PathBuf,
        #[source]
        source: Box<ScenarioError>,
    },
    #[error("job {job_id}: kind `{kind}` is not one of bench, exec or hold")]
    UnknownJobKind { job_id: String, kind: String },
}

use super::world::{
    BenchKnobs, DEFAULT_DISK_USD_PER_GB_HR, SimGpuOffer, SimPodProfile, WorldFault,
};

/// Top-level TOML scenario definition (design 9.4). Unknown keys are refused, so a renamed field or a typo
/// fails the parse instead of silently configuring nothing.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scenario {
    pub(crate) id: String,
    pub(crate) description: String,
    #[serde(default = "default_seed")]
    pub(crate) seed: u64,
    pub(crate) balance_usd: f64,
    #[serde(default = "default_billing_mode")]
    pub(crate) billing_mode: String,
    pub(crate) budget_usd: f64,
    pub(crate) max_burn_usd_per_hour: Option<f64>,
    #[serde(default = "default_spend_rate_limit")]
    pub(crate) spend_rate_limit: f64,
    #[serde(default = "default_disk_rate")]
    pub(crate) disk_usd_per_gb_hr: f64,
    pub(crate) give_up_after_min: Option<u64>,
    #[serde(default = "default_max_pod_age_min")]
    pub(crate) max_pod_age_min: u64,
    #[serde(default = "default_provision_timeout_s")]
    pub(crate) provision_timeout_s: u64,
    /// Pool idle TTL in seconds (`PoolScheduler` mode; default 900 = 15 min).
    #[serde(default = "default_idle_ttl_secs")]
    pub(crate) idle_ttl_secs: i64,
    /// Scheduler tick cadence in seconds (`PoolScheduler` mode; default 30 s).
    #[serde(default = "default_tick_secs")]
    pub(crate) tick_secs: u64,
    #[serde(default)]
    pub(crate) foreign_pods: Vec<ForeignPodSpec>,
    #[serde(default)]
    pub(crate) gpu_catalog: Vec<GpuCatalogEntry>,
    #[serde(default)]
    pub(crate) pod_profiles: Vec<PodProfileSpec>,
    #[serde(default)]
    pub(crate) jobs: Vec<ScenarioJob>,
    #[serde(default)]
    pub(crate) events: Vec<ScenarioEvent>,
    #[serde(default)]
    pub(crate) expect: ScenarioExpect,
    /// Breaker override: creates of one plan before `breaker` latches (default: `2 * jobs + 2` over the
    /// scenario's job count).
    #[serde(default)]
    pub(crate) max_creates_per_plan: Option<u32>,
    /// Breaker override: creates across the whole state database in the last hour before `breaker` latches
    /// (default: 4).
    #[serde(default)]
    pub(crate) max_creates_per_hour: Option<u32>,
}

fn default_seed() -> u64 {
    1
}
fn default_billing_mode() -> String {
    "PREPAID".to_string()
}
fn default_spend_rate_limit() -> f64 {
    80.0
}
fn default_disk_rate() -> f64 {
    DEFAULT_DISK_USD_PER_GB_HR
}
fn default_max_pod_age_min() -> u64 {
    120
}
fn default_provision_timeout_s() -> u64 {
    900
}
fn default_idle_ttl_secs() -> i64 {
    900
}
fn default_tick_secs() -> u64 {
    30
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ForeignPodSpec {
    pub(crate) id: String,
    pub(crate) name: String,
    /// Whether this peer pod bills this database's account balance. A peer on the same account (design 9.5
    /// row i: another DB, a live peer) does; the invariant-3 rows seed it with the default `false` so their
    /// clean drains stay about ownership, and a scenario that wants the outside-spend reconcile opts in.
    #[serde(default)]
    pub(crate) bills_balance: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GpuCatalogEntry {
    pub(crate) id: String,
    pub(crate) name: String,
    #[serde(default = "default_true")]
    pub(crate) secure: bool,
    #[serde(default = "default_true")]
    pub(crate) community: bool,
    pub(crate) secure_price: f64,
    pub(crate) community_price: f64,
    #[serde(default = "default_cuda")]
    pub(crate) cuda_version: String,
    #[serde(default = "default_memory_gb")]
    pub(crate) memory_gb: u32,
}

fn default_true() -> bool {
    true
}
fn default_cuda() -> String {
    "12.8".to_string()
}
fn default_memory_gb() -> u32 {
    24
}

impl From<&GpuCatalogEntry> for SimGpuOffer {
    fn from(entry: &GpuCatalogEntry) -> Self {
        Self {
            id: entry.id.clone(),
            name: entry.name.clone(),
            secure: entry.secure,
            community: entry.community,
            secure_price: entry.secure_price,
            community_price: entry.community_price,
            cuda_version: entry.cuda_version.clone(),
            memory_gb: entry.memory_gb,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PodProfileSpec {
    #[serde(default = "default_running_after")]
    pub(crate) running_after_secs: u64,
    /// `None` models a pod that never publishes `ssh.direct` (scenario `b`).
    pub(crate) ssh_publish_after_secs: Option<u64>,
    #[serde(default)]
    pub(crate) listing_lag_secs: u64,
    #[serde(default = "default_uplink_mbps")]
    pub(crate) uplink_mbps: f64,
    pub(crate) ghost_after_reads: Option<u32>,
    #[serde(default = "default_exec_secs")]
    pub(crate) exec_duration_secs: u64,
    #[serde(default = "default_sweep_secs")]
    pub(crate) sweep_duration_secs: u64,
    #[serde(default = "default_gpu_name")]
    pub(crate) gpu_name: String,
    #[serde(default = "default_driver")]
    pub(crate) gpu_driver: String,
    #[serde(default = "default_cpu")]
    pub(crate) cpu: String,
    /// Exit status of this pod's sweep (non-zero: it fails after `fail_after_repeats` finished repeats).
    #[serde(default)]
    pub(crate) sweep_exit_code: i32,
    /// How many sweep sessions on this pod fail with `sweep_exit_code` before later ones succeed
    /// (0 with a failing exit code: every session fails).
    #[serde(default)]
    pub(crate) sweep_failures: u32,
    #[serde(default)]
    pub(crate) fail_after_repeats: u32,
    /// Text the sweep log ends with.
    #[serde(default)]
    pub(crate) sweep_log: String,
    /// Every set the sweep finishes holds error rows with this reason.
    #[serde(default)]
    pub(crate) set_error_reason: Option<String>,
    /// The physical host this pod lands on (`ssh.direct.host`): set to an earlier pod's host to model
    /// two pods on one machine (design 4.6's host key needs it; default: a host per pod).
    pub(crate) ssh_host: Option<String>,
    /// Seconds after creation at which this pod's GPU dies.
    #[serde(default)]
    pub(crate) gpu_dies_after_secs: Option<u64>,
    /// How many downloads on this pod finish without writing the model.
    #[serde(default)]
    pub(crate) empty_downloads: u32,
    #[serde(default)]
    pub(crate) download_exit_code: i32,
    #[serde(default)]
    pub(crate) download_log: String,
}

fn default_running_after() -> u64 {
    15
}
fn default_uplink_mbps() -> f64 {
    3.0
}
fn default_exec_secs() -> u64 {
    5
}
fn default_sweep_secs() -> u64 {
    120
}
fn default_gpu_name() -> String {
    "NVIDIA GeForce RTX 3090".to_string()
}
fn default_driver() -> String {
    "570.124".to_string()
}
fn default_cpu() -> String {
    "AMD EPYC 7763 64-Core Processor".to_string()
}

impl From<&PodProfileSpec> for SimPodProfile {
    fn from(spec: &PodProfileSpec) -> Self {
        Self {
            running_after_secs: spec.running_after_secs,
            ssh_publish_after_secs: spec.ssh_publish_after_secs,
            listing_lag_secs: spec.listing_lag_secs,
            uplink_mbps: spec.uplink_mbps,
            ghost_after_reads: spec.ghost_after_reads,
            ssh_host: spec.ssh_host.clone(),
            exec_duration_secs: spec.exec_duration_secs,
            sweep_duration_secs: spec.sweep_duration_secs,
            hardware: Hardware {
                gpu_name: spec.gpu_name.clone(),
                gpu_driver: spec.gpu_driver.clone(),
                cpu: spec.cpu.clone(),
            },
            bench: BenchKnobs {
                sweep_exit_code: spec.sweep_exit_code,
                sweep_failures: spec.sweep_failures,
                fail_after_repeats: spec.fail_after_repeats,
                sweep_log: spec.sweep_log.clone(),
                set_error_reason: spec.set_error_reason.clone(),
                gpu_dies_after_secs: spec.gpu_dies_after_secs,
                empty_downloads: spec.empty_downloads,
                download_exit_code: spec.download_exit_code,
                download_log: spec.download_log.clone(),
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScenarioJob {
    pub(crate) id: String,
    #[serde(default = "default_job_kind")]
    pub(crate) kind: String,
    pub(crate) gpu_types: String,
    #[serde(default = "default_cloud")]
    pub(crate) cloud: String,
    #[serde(default = "default_image")]
    pub(crate) image: String,
    pub(crate) max_price_per_hour: Option<f64>,
    #[serde(default = "default_disk_gb")]
    pub(crate) container_disk_gb: u32,
    #[serde(default = "default_repeats")]
    pub(crate) repeats: u32,
    #[serde(default = "default_cmd")]
    pub(crate) cmd: String,
    /// Optional archive upload size in bytes (exercised through `BackgroundOpRunner`).
    #[serde(default)]
    pub(crate) upload_bytes: u64,
    /// Job execution budget in virtual seconds (bounds pod deadline during lease).
    #[serde(default = "default_job_budget_secs")]
    pub(crate) job_budget_secs: u64,
    /// Optional explicit GPU pool class id (`PoolScheduler` mode).
    #[serde(default)]
    pub(crate) class_id: Option<String>,
    /// Optional content-addressed SHA-256 digest for uploads (`PoolScheduler` mode; enables cache-hit testing).
    #[serde(default)]
    pub(crate) upload_sha256: Option<String>,
    /// Optional virtual timestamp offset (seconds from start) when this job is submitted (`PoolScheduler` mode).
    #[serde(default)]
    pub(crate) submit_at_secs: u64,
    /// Optional hold duration in seconds (for `kind = "hold"`).
    #[serde(default)]
    pub(crate) hold_duration_secs: Option<u64>,
    /// Optional early release delay after hold lease grant (seconds).
    #[serde(default)]
    pub(crate) hold_release_after_secs: Option<u64>,
    /// Optional per-job budget override (defaults to `scenario.budget_usd`).
    #[serde(default)]
    pub(crate) budget_usd: Option<f64>,
    /// The model of a `bench` job.
    #[serde(default = "default_model")]
    pub(crate) model: String,
    /// A `bench` job whose llama.cpp cell needs a GGUF converted on the pod.
    #[serde(default)]
    pub(crate) needs_gguf: bool,
    /// The plan this job belongs to (default: the job's own id): two jobs of one plan share one budget
    /// (design 3, stage 4: several plans share one pool).
    #[serde(default)]
    pub(crate) plan: Option<String>,
    /// Explicit ordered clouds (e.g. `["SECURE", "COMMUNITY"]`); when empty, derived from `cloud`.
    #[serde(default)]
    pub(crate) clouds: Vec<String>,
    /// Optional host CUDA floor (`gpu.minCudaVersion`) for this job's class.
    #[serde(default)]
    pub(crate) min_cuda: Option<String>,
    /// Optional benchmark scenario name for `kind = "bench"` (default: `"decode-curve"`).
    #[serde(default)]
    pub(crate) scenario_name: Option<String>,
    /// Optional estimated runtime in seconds for scheduler LPT ordering (default: `job_budget_secs`).
    #[serde(default)]
    pub(crate) est_s: Option<i64>,
    /// Optional per-class idle TTL override in seconds (defaults to `scenario.idle_ttl_secs`).
    #[serde(default)]
    pub(crate) idle_ttl_secs: Option<i64>,
    /// Optional per-class maximum pod age override in seconds (defaults to `scenario.max_pod_age_min * 60`).
    #[serde(default)]
    pub(crate) max_age_secs: Option<i64>,
    /// Optional per-class boot deadline override in seconds (defaults to `scenario.provision_timeout_s`).
    #[serde(default)]
    pub(crate) boot_deadline_secs: Option<i64>,
    /// Optional datacenter pins for this job's class.
    #[serde(default)]
    pub(crate) data_centers: Vec<String>,
}

fn default_model() -> String {
    "qwen3-0.6b".to_string()
}

fn default_job_kind() -> String {
    "exec".to_string()
}
fn default_cloud() -> String {
    "community".to_string()
}
fn default_image() -> String {
    "ghcr.io/kikijiki/poot-bench:latest".to_string()
}
fn default_disk_gb() -> u32 {
    40
}
fn default_repeats() -> u32 {
    1
}
fn default_cmd() -> String {
    "echo ok".to_string()
}
fn default_job_budget_secs() -> u64 {
    1800
}

impl ScenarioJob {
    pub(crate) fn cloud_choice(&self) -> CloudChoice {
        match self.cloud.to_ascii_lowercase().as_str() {
            "secure" => CloudChoice::Secure,
            "community" => CloudChoice::Community,
            _ => CloudChoice::All,
        }
    }

    /// The plan this job's budget, burn and halts are accounted under (default: the job's own id).
    pub(crate) fn plan_id(&self) -> &str {
        self.plan.as_deref().unwrap_or(&self.id)
    }
}

/// Every provider & world fault event named in design 9.4.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum ScenarioEvent {
    HttpStatus {
        #[serde(default)]
        at_secs: u64,
        method: String,
        path_prefix: String,
        status: u16,
        #[serde(default = "default_one")]
        count: u32,
        #[serde(default = "default_detail")]
        detail: String,
    },
    RetryAfter {
        #[serde(default)]
        at_secs: u64,
        seconds: u64,
        #[serde(default = "default_one")]
        count: u32,
    },
    #[serde(rename = "create_500_but_created")]
    Create500ButCreated {
        #[serde(default)]
        at_secs: u64,
        #[serde(default = "default_listing_lag")]
        listing_lag_secs: u64,
        #[serde(default = "default_one")]
        count: u32,
    },
    ListFailsFor {
        #[serde(default)]
        at_secs: u64,
        duration_secs: u64,
    },
    DeleteRefusedFor {
        #[serde(default)]
        at_secs: u64,
        duration_secs: u64,
    },
    ExternalStop {
        #[serde(default)]
        at_secs: u64,
        #[serde(default)]
        pod_index: usize,
    },
    ExternalDelete {
        #[serde(default)]
        at_secs: u64,
        #[serde(default)]
        pod_index: usize,
    },
    BalanceZero {
        #[serde(default)]
        at_secs: u64,
    },
    KeyLost {
        #[serde(default)]
        at_secs: u64,
    },
    SecondScheduler {
        #[serde(default)]
        at_secs: u64,
        liveness: String,
    },
    CrashAt {
        boundary: usize,
    },
    CapacityDrought {
        #[serde(default)]
        at_secs: u64,
        duration_secs: u64,
        gpu_type: Option<String>,
        cloud: Option<String>,
    },
    GhostPod {
        #[serde(default)]
        at_secs: u64,
        #[serde(default)]
        pod_index: usize,
        #[serde(default = "default_one")]
        after_reads: u32,
    },
    /// The scheduler process dies at `at_secs`: no more ticks, no more heartbeats (scenario ac).
    SchedulerStops {
        #[serde(default)]
        at_secs: u64,
    },
    /// A fresh scheduler process takes the leader row over at `at_secs` (scenario ac).
    SchedulerStarts {
        #[serde(default)]
        at_secs: u64,
    },
    /// `halt --now --reason` typed at `at_secs`: the CLI's own latch plus its delete-everything pass, with
    /// no scheduler running (scenario ac).
    HaltNow {
        #[serde(default)]
        at_secs: u64,
    },
    /// `halt --clear <id> --reason` typed at `at_secs` (scenario ac).
    HaltClear {
        #[serde(default)]
        at_secs: u64,
    },
    /// A halt named `halt` latched at `at_secs`, as `halt --drain` or an automatic latch does.
    HaltLatch {
        #[serde(default)]
        at_secs: u64,
        halt: String,
    },
    /// Rewrite the pod's pod-side deadline to `at_secs + deadline_secs` while it is leased: the forced
    /// too-short deadline of scenario y, which the per-tick checker must reject (design 9.5 y).
    ShortLeaseDeadline {
        #[serde(default)]
        at_secs: u64,
        #[serde(default)]
        pod_index: usize,
        deadline_secs: u64,
    },
    /// Uploads neither progress nor fail until `at_secs + duration_secs`, so the upload operation runs into
    /// its own deadline (scenario z).
    UploadBlocked {
        #[serde(default)]
        at_secs: u64,
        duration_secs: u64,
    },
    /// This machine fails while a bench attempt polls its sweep (`PodError::Local`) during the window: the
    /// sim knob that drives the real `LocalFault` classification and its 30-minute hold (design 6.3).
    LocalFault {
        #[serde(default)]
        at_secs: u64,
        duration_secs: u64,
    },
}

fn default_one() -> u32 {
    1
}
fn default_detail() -> String {
    "injected provider error".to_string()
}
fn default_listing_lag() -> u64 {
    10
}

impl ScenarioEvent {
    pub(crate) fn to_world_fault(&self) -> Option<WorldFault> {
        match self {
            Self::HttpStatus {
                at_secs,
                method,
                path_prefix,
                status,
                count,
                detail,
            } => Some(WorldFault::HttpStatus {
                at_secs: *at_secs,
                method: method.clone(),
                path_prefix: path_prefix.clone(),
                status: *status,
                remaining: *count,
                detail: detail.clone(),
            }),
            Self::RetryAfter {
                at_secs,
                seconds,
                count,
            } => Some(WorldFault::RetryAfter {
                at_secs: *at_secs,
                seconds: *seconds,
                remaining: *count,
            }),
            Self::Create500ButCreated {
                at_secs,
                listing_lag_secs,
                count,
            } => Some(WorldFault::Create500ButCreated {
                at_secs: *at_secs,
                listing_lag_secs: *listing_lag_secs,
                remaining: *count,
            }),
            Self::ListFailsFor {
                at_secs,
                duration_secs,
            } => Some(WorldFault::ListFailsFor {
                at_secs: *at_secs,
                duration_secs: *duration_secs,
                applied: false,
            }),
            Self::DeleteRefusedFor {
                at_secs,
                duration_secs,
            } => Some(WorldFault::DeleteRefusedFor {
                at_secs: *at_secs,
                duration_secs: *duration_secs,
                applied: false,
            }),
            Self::ExternalStop { at_secs, pod_index } => Some(WorldFault::ExternalStop {
                at_secs: *at_secs,
                pod_index: *pod_index,
                applied: false,
            }),
            Self::ExternalDelete { at_secs, pod_index } => Some(WorldFault::ExternalDelete {
                at_secs: *at_secs,
                pod_index: *pod_index,
                applied: false,
            }),
            Self::BalanceZero { at_secs } => Some(WorldFault::BalanceZero {
                at_secs: *at_secs,
                applied: false,
            }),
            Self::KeyLost { at_secs } => Some(WorldFault::KeyLost {
                at_secs: *at_secs,
                applied: false,
            }),
            Self::SecondScheduler { at_secs, liveness } => Some(WorldFault::SecondScheduler {
                at_secs: *at_secs,
                liveness: liveness.clone(),
                applied: false,
            }),
            Self::CrashAt { .. } => None,
            Self::CapacityDrought {
                at_secs,
                duration_secs,
                gpu_type,
                cloud,
            } => Some(WorldFault::CapacityDrought {
                at_secs: *at_secs,
                duration_secs: *duration_secs,
                gpu_type: gpu_type.clone(),
                cloud: cloud.clone(),
            }),
            Self::GhostPod {
                at_secs,
                pod_index,
                after_reads,
            } => Some(WorldFault::GhostPod {
                at_secs: *at_secs,
                pod_index: *pod_index,
                after_reads: *after_reads,
                applied: false,
            }),
            Self::UploadBlocked {
                at_secs,
                duration_secs,
            } => Some(WorldFault::UploadBlocked {
                at_secs: *at_secs,
                duration_secs: *duration_secs,
                applied: false,
            }),
            Self::LocalFault {
                at_secs,
                duration_secs,
            } => Some(WorldFault::LocalFault {
                at_secs: *at_secs,
                duration_secs: *duration_secs,
                applied: false,
            }),
            // Handled by the scenario harness itself: they act on the scheduler process, the halt table or
            // the pod table, not on the simulated provider.
            Self::SchedulerStops { .. }
            | Self::SchedulerStarts { .. }
            | Self::HaltNow { .. }
            | Self::HaltClear { .. }
            | Self::HaltLatch { .. }
            | Self::ShortLeaseDeadline { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScenarioExpect {
    /// Expected high-level outcome: `"completed"`, `"gave_up"`, `"halted"`.
    pub(crate) outcome: Option<String>,
    pub(crate) pods_created_min: Option<usize>,
    pub(crate) pods_created_max: Option<usize>,
    #[serde(default)]
    pub(crate) expect_zero_spend: bool,
    pub(crate) expect_halt: Option<String>,
    /// A substring an active halt's reason must carry (POOT-1739: the drain settlement's own figures).
    #[serde(default)]
    pub(crate) halt_reason_contains: Option<String>,
    #[serde(default = "default_max_tick_secs")]
    pub(crate) max_tick_virtual_secs: u64,
    /// Causes that must be recorded in `job_attempts` (SC-017).
    #[serde(default)]
    pub(crate) causes: Vec<ExpectedCause>,
    /// The state each named job must end in.
    #[serde(default)]
    pub(crate) job_states: std::collections::HashMap<String, String>,
    /// Causes that must NOT be recorded for a job: fewer than `count` attempts may carry each
    /// (SC-017: a scenario whose job ends without any such fault, e.g. w's 429).
    #[serde(default)]
    pub(crate) absent_causes: Vec<ExpectedCause>,
    /// A scenario whose jobs saw no capacity backoff at all (SC-017 w).
    #[serde(default)]
    pub(crate) no_backoff: bool,
    /// No halt may be latched at the end of the scenario: a refusal this scenario exercises must be
    /// accounted as its own kind (a budget never becomes a halt; stage 4 multi-plan).
    #[serde(default)]
    pub(crate) expect_no_halt: bool,
    /// The `budgets` row each named plan must hold at the end (plan id -> budget USD).
    #[serde(default)]
    pub(crate) expect_budgets: std::collections::HashMap<String, f64>,
    /// The scenario must FAIL with a checker violation containing this text (scenario y: the forced
    /// too-short deadline is caught by the guard's checker, which guards the guard).
    #[serde(default)]
    pub(crate) expect_invariant_failure: Option<String>,
}

/// A cause `job_attempts` must hold for a job: at least `count` attempts with it (and with the `charged` flag, when
/// given).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpectedCause {
    pub(crate) job: String,
    pub(crate) cause: String,
    #[serde(default = "default_one")]
    pub(crate) count: u32,
    pub(crate) charged: Option<bool>,
}

fn default_max_tick_secs() -> u64 {
    60
}

impl Scenario {
    pub(crate) fn from_toml(text: &str) -> Result<Self, ScenarioError> {
        let scenario: Scenario = toml::from_str(text)?;
        for job in &scenario.jobs {
            if !matches!(job.kind.as_str(), "bench" | "exec" | "hold") {
                return Err(ScenarioError::UnknownJobKind {
                    job_id: job.id.clone(),
                    kind: job.kind.clone(),
                });
            }
        }
        Ok(scenario)
    }

    pub(crate) fn from_file(path: &Path) -> Result<Self, ScenarioError> {
        let text = std::fs::read_to_string(path).map_err(|source| ScenarioError::ReadFile {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml(&text).map_err(|source| ScenarioError::ParseFile {
            path: path.to_path_buf(),
            source: Box::new(source),
        })
    }

    pub(crate) fn crash_boundary(&self) -> Option<usize> {
        self.events.iter().find_map(|ev| match ev {
            ScenarioEvent::CrashAt { boundary } => Some(*boundary),
            _ => None,
        })
    }
}

/// The halt kind a scenario's `halt_latch` event names (the spellings `halt --list` prints).
pub(crate) fn halt_kind_from_name(name: &str) -> Option<crate::db::HaltKind> {
    use crate::db::HaltKind;
    Some(match name {
        "drain" => HaltKind::Drain,
        "now" => HaltKind::Now,
        "payment" => HaltKind::Payment,
        "burn" => HaltKind::Burn,
        "breaker" => HaltKind::Breaker,
        "mismatch" => HaltKind::Mismatch,
        "price" => HaltKind::Price,
        "key" => HaltKind::Key,
        "contract" => HaltKind::Contract,
        "teardown" => HaltKind::Teardown,
        "leader-unknown" => HaltKind::LeaderUnknown,
        _ => return None,
    })
}
