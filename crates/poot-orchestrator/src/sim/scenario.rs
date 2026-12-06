//! TOML scenario DSL for the simulated world (design 9.4, 9.5).
//!
//! Scenarios live under `crates/poot-orchestrator/scenarios/` and declare initial account state, GPU catalog,
//! pod boot profiles, jobs, provider fault events, and expected outcomes.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::cli::CloudChoice;
use crate::hardware::Hardware;

use super::world::{DEFAULT_DISK_USD_PER_GB_HR, SimGpuOffer, SimPodProfile, WorldFault};

/// Execution driver for a scenario file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ScenarioMode {
    /// Drives today's real `provision_pod` + `SpendGuard` + `reconcile_listed` + `SimShell` (`exec`/`run`).
    ProvisionExec,
    /// Drives the commit-before-act action-boundary loop with crash injection (`SC-011`, scenario `k`).
    ActionLoop,
    /// Drives the real pool-of-one [`crate::scheduler::Scheduler`] Observe -> Decide -> Act loop (`SC-013`..`SC-016`).
    PoolScheduler,
}

/// Top-level TOML scenario definition (design 9.4).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Scenario {
    pub(crate) id: String,
    pub(crate) description: String,
    #[serde(default = "default_mode")]
    pub(crate) mode: ScenarioMode,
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
    #[serde(default = "default_poll_interval_s")]
    pub(crate) poll_interval_s: u64,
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
}

fn default_mode() -> ScenarioMode {
    ScenarioMode::ProvisionExec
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
fn default_poll_interval_s() -> u64 {
    15
}
fn default_idle_ttl_secs() -> i64 {
    900
}
fn default_tick_secs() -> u64 {
    30
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ForeignPodSpec {
    pub(crate) id: String,
    pub(crate) name: String,
}

#[derive(Debug, Clone, Deserialize)]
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
            exec_duration_secs: spec.exec_duration_secs,
            sweep_duration_secs: spec.sweep_duration_secs,
            hardware: Hardware {
                gpu_name: spec.gpu_name.clone(),
                gpu_driver: spec.gpu_driver.clone(),
                cpu: spec.cpu.clone(),
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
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
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct ScenarioExpect {
    /// Expected high-level outcome: `"completed"`, `"gave_up"`, `"halted"`.
    pub(crate) outcome: Option<String>,
    pub(crate) pods_created_min: Option<usize>,
    pub(crate) pods_created_max: Option<usize>,
    #[serde(default)]
    pub(crate) expect_zero_spend: bool,
    pub(crate) expect_halt: Option<String>,
    #[serde(default = "default_max_tick_secs")]
    pub(crate) max_tick_virtual_secs: u64,
}

fn default_max_tick_secs() -> u64 {
    60
}

impl Scenario {
    pub(crate) fn from_toml(text: &str) -> Result<Self> {
        toml::from_str(text).context("parse scenario TOML")
    }

    pub(crate) fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read scenario file {}", path.display()))?;
        Self::from_toml(&text).with_context(|| format!("parse {}", path.display()))
    }

    pub(crate) fn crash_boundary(&self) -> Option<usize> {
        self.events.iter().find_map(|ev| match ev {
            ScenarioEvent::CrashAt { boundary } => Some(*boundary),
            _ => None,
        })
    }
}
