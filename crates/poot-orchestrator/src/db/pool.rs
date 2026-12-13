//! Durable state for the pool of one and scheduler loop (ADR-0121 stage 2, schema 10, design 4.1-4.5, 5, 8.3).
//!
//! Every timestamp accepted or returned here is explicit unix seconds (`i64`) so production uses `SystemClock`
//! and the simulator uses `SimClock` with zero direct wall-clock reads.

use std::collections::HashMap;

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::clock::iso_from_secs;
use crate::db::{Db, ExecOwner, Result};
use crate::hardware::Hardware;
use crate::runpod::CloudType;

/// The column list every `jobs` read selects, in the order [`Db::row_to_job`] reads it.
const JOB_COLUMNS: &str =
    "id, plan_id, kind, class_id, state, budget_usd, max_burn_usd_per_hour, max_price_per_hour,
    est_s, budget_s, give_up_at, payload_json, pod_id, lease_token,
    exit_code, reason, created_at, updated_at, started_at, ended_at,
    model, set_id, host_identity, repeats, repeats_gathered, attempts_charged, retry_after";

/// Which SQLite enum column held an unrecognized string value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoredEnumKind {
    PoolPodState,
    JobKind,
    JobState,
    LeaseState,
    OperationKind,
    OperationState,
}

impl std::fmt::Display for StoredEnumKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::PoolPodState => "pool pod state",
            Self::JobKind => "job kind",
            Self::JobState => "job state",
            Self::LeaseState => "lease state",
            Self::OperationKind => "operation kind",
            Self::OperationState => "operation state",
        })
    }
}

/// An unrecognized enum string was read back from SQLite.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown stored {kind}: {value:?}")]
pub(crate) struct InvalidStoredEnum {
    pub(crate) kind: StoredEnumKind,
    pub(crate) value: String,
}

/// Pool pod lifecycle state (design 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PoolPodState {
    Booting,
    Idle,
    Leased,
    Terminating,
    Terminated,
}

impl PoolPodState {
    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "booting" => Ok(Self::Booting),
            "idle" => Ok(Self::Idle),
            "leased" => Ok(Self::Leased),
            "terminating" => Ok(Self::Terminating),
            "terminated" => Ok(Self::Terminated),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::PoolPodState,
                value: other.to_string(),
            }),
        }
    }
}

/// Kind of job submitted to the pool (design 4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JobKind {
    Exec,
    Hold,
    Bench,
}

impl JobKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Exec => "exec",
            Self::Hold => "hold",
            Self::Bench => "bench",
        }
    }

    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "exec" => Ok(Self::Exec),
            "hold" => Ok(Self::Hold),
            "bench" => Ok(Self::Bench),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::JobKind,
                value: other.to_string(),
            }),
        }
    }
}

/// Lifecycle state of a pool job (design 4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JobState {
    Queued,
    Setup,
    Running,
    RetryWait,
    Done,
    Failed,
    Cancelled,
    Blocked,
}

impl JobState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Setup => "setup",
            Self::Running => "running",
            Self::RetryWait => "retry_wait",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Blocked => "blocked",
        }
    }

    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "queued" => Ok(Self::Queued),
            "setup" => Ok(Self::Setup),
            "running" => Ok(Self::Running),
            "retry_wait" => Ok(Self::RetryWait),
            "done" => Ok(Self::Done),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            "blocked" => Ok(Self::Blocked),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::JobState,
                value: other.to_string(),
            }),
        }
    }

    pub(crate) fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

/// Lease lifecycle state (design 4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LeaseState {
    Granted,
    Active,
    Released,
    Revoked,
    Expired,
}

impl LeaseState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Granted => "granted",
            Self::Active => "active",
            Self::Released => "released",
            Self::Revoked => "revoked",
            Self::Expired => "expired",
        }
    }

    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "granted" => Ok(Self::Granted),
            "active" => Ok(Self::Active),
            "released" => Ok(Self::Released),
            "revoked" => Ok(Self::Revoked),
            "expired" => Ok(Self::Expired),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::LeaseState,
                value: other.to_string(),
            }),
        }
    }

    pub(crate) fn is_live(self) -> bool {
        matches!(self, Self::Granted | Self::Active)
    }
}

/// Kind of tracked background operation (design 5 step 3, 8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OperationKind {
    Upload,
    Fetch,
    Mirror,
    Detached,
}

impl OperationKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Upload => "upload",
            Self::Fetch => "fetch",
            Self::Mirror => "mirror",
            Self::Detached => "detached",
        }
    }

    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "upload" => Ok(Self::Upload),
            "fetch" => Ok(Self::Fetch),
            "mirror" => Ok(Self::Mirror),
            "detached" => Ok(Self::Detached),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::OperationKind,
                value: other.to_string(),
            }),
        }
    }
}

/// Lifecycle state of a tracked background operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OperationState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl OperationState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub(crate) fn from_stored(s: &str) -> std::result::Result<Self, InvalidStoredEnum> {
        match s {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(InvalidStoredEnum {
                kind: StoredEnumKind::OperationState,
                value: other.to_string(),
            }),
        }
    }
}

/// Immutable create-time shape recorded in `pod_events` (`kind = 'pod_shape'`) when a pool pod is
/// provisioned, so warm-pod reuse checks the pod's full shape alongside `pods` columns without
/// persisting plaintext `--env` values in SQLite or `Debug` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PodShapeSnapshot {
    pub(crate) container_disk_gb: u32,
    pub(crate) gpu_count: u32,
    pub(crate) min_cuda: Option<String>,
    pub(crate) data_centers: Vec<String>,
    pub(crate) env_sha256: String,
}

impl PodShapeSnapshot {
    pub(crate) fn hash_env(env: &HashMap<String, String>) -> String {
        let mut pairs: Vec<(&str, &str)> =
            env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        pairs.sort_unstable();
        let canonical = serde_json::to_vec(&pairs).unwrap_or_default();
        let digest = ring::digest::digest(&ring::digest::SHA256, &canonical);
        let mut hex = String::with_capacity(64);
        for b in digest.as_ref() {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }

    pub(crate) fn from_class(cfg: &GpuClassConfig) -> Self {
        let mut data_centers = cfg.data_centers.clone();
        data_centers.sort();
        data_centers.dedup();
        Self {
            container_disk_gb: cfg.container_disk_gb,
            gpu_count: cfg.gpu_count,
            min_cuda: cfg.min_cuda.clone(),
            data_centers,
            env_sha256: Self::hash_env(&cfg.env),
        }
    }
}

/// Why an explicit `--gpu-class` submission cannot overwrite an active class with a different pod shape.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ClassShapeError {
    #[error(
        "GPU class {class_id:?} is active with a different pod shape ({}); pass a distinct --gpu-class or omit --gpu-class",
        .mismatches.join(", ")
    )]
    ActiveMismatch {
        class_id: String,
        mismatches: Vec<String>,
    },
}

/// One configured GPU class persisted in `gpu_classes` (design 8.1, 8.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct GpuClassConfig {
    pub(crate) id: String,
    pub(crate) gpu_types: Vec<String>,
    /// Cloud tiers tried in order (Secure first where allowed per owner Q11).
    pub(crate) clouds: Vec<String>,
    /// Digest-pinned image reference.
    pub(crate) image: String,
    pub(crate) container_disk_gb: u32,
    pub(crate) gpu_count: u32,
    pub(crate) min_cuda: Option<String>,
    pub(crate) max_price_per_hour: Option<f64>,
    /// Idle TTL in seconds (default 900 = 15 min per owner Q3).
    pub(crate) idle_ttl_secs: i64,
    /// Boot deadline in seconds (floor 900 = 15 min, cap 3600 = 60 min per design 4.1).
    pub(crate) boot_deadline_secs: i64,
    /// Maximum pod age in seconds (default 43200 = 12 h per owner Q3).
    pub(crate) max_age_secs: i64,
    pub(crate) data_centers: Vec<String>,
    pub(crate) env: HashMap<String, String>,
    pub(crate) min_uplink_mbps: f64,
}

impl GpuClassConfig {
    pub(crate) fn cloud_types(&self) -> Vec<CloudType> {
        self.clouds
            .iter()
            .filter_map(|c| match c.to_ascii_uppercase().as_str() {
                "SECURE" => Some(CloudType::Secure),
                "COMMUNITY" => Some(CloudType::Community),
                _ => None,
            })
            .collect()
    }

    /// Compare every pod-shape field against `other`, returning human-readable descriptions of any
    /// differences (empty when the two configs describe the exact same pod shape).
    pub(crate) fn shape_mismatches(&self, other: &Self) -> Vec<String> {
        let mut diffs = Vec::new();
        if self.image != other.image {
            diffs.push(format!("image {:?} vs {:?}", self.image, other.image));
        }
        if self.gpu_count != other.gpu_count {
            diffs.push(format!(
                "gpu_count {} vs {}",
                self.gpu_count, other.gpu_count
            ));
        }
        if self.container_disk_gb != other.container_disk_gb {
            diffs.push(format!(
                "container_disk_gb {} vs {}",
                self.container_disk_gb, other.container_disk_gb
            ));
        }
        let norm_gpus = |v: &[String]| -> Vec<String> {
            v.iter()
                .map(|g| crate::runpod::normalize_gpu_type_id(g).to_string())
                .collect()
        };
        if norm_gpus(&self.gpu_types) != norm_gpus(&other.gpu_types) {
            diffs.push(format!(
                "gpu_types {:?} vs {:?}",
                self.gpu_types, other.gpu_types
            ));
        }
        let norm_clouds =
            |v: &[String]| -> Vec<String> { v.iter().map(|c| c.to_ascii_uppercase()).collect() };
        if norm_clouds(&self.clouds) != norm_clouds(&other.clouds) {
            diffs.push(format!("clouds {:?} vs {:?}", self.clouds, other.clouds));
        }
        if self.min_cuda != other.min_cuda {
            diffs.push(format!(
                "min_cuda {:?} vs {:?}",
                self.min_cuda, other.min_cuda
            ));
        }
        let snap_self = PodShapeSnapshot::from_class(self);
        let snap_other = PodShapeSnapshot::from_class(other);
        if snap_self.data_centers != snap_other.data_centers {
            diffs.push(format!(
                "data_centers {:?} vs {:?}",
                snap_self.data_centers, snap_other.data_centers
            ));
        }
        if self.env != other.env {
            diffs.push("env differs".to_string());
        }
        diffs
    }
}

/// One upload entry inside [`ExecJobPayload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UploadSpec {
    pub(crate) local_path: String,
    pub(crate) remote_path: String,
    pub(crate) sha256: String,
    pub(crate) bytes: u64,
    /// When true (`--bin`), run `patchelf` and `chmod +x` after upload completes.
    pub(crate) patchelf: bool,
}

/// JSON payload stored in `jobs.payload_json` for `kind = 'exec'`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExecJobPayload {
    pub(crate) cmd: String,
    pub(crate) setup: Option<String>,
    pub(crate) uploads: Vec<UploadSpec>,
    pub(crate) ssh_key: String,
    pub(crate) log_path: String,
    pub(crate) image_digest: String,
}

/// JSON payload stored in `jobs.payload_json` for `kind = 'hold'`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HoldJobPayload {
    pub(crate) duration_secs: i64,
    pub(crate) ssh_key: String,
    #[serde(default)]
    pub(crate) release_requested: bool,
}

/// One pool pod row from `pods` (`managed_by = 'pool'`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PoolPod {
    pub(crate) id: String,
    pub(crate) intent_id: Option<i64>,
    pub(crate) class_id: String,
    pub(crate) gpu_type: String,
    pub(crate) cloud: String,
    pub(crate) data_center: Option<String>,
    pub(crate) cost_per_hr: Option<f64>,
    pub(crate) image: String,
    pub(crate) state: PoolPodState,
    pub(crate) ssh_host: Option<String>,
    pub(crate) ssh_port: Option<u16>,
    pub(crate) created_at: i64,
    pub(crate) deadline_at: i64,
    pub(crate) max_age_at: i64,
    pub(crate) idle_since: Option<i64>,
    pub(crate) boot_deadline_at: i64,
    pub(crate) terminate_since: Option<i64>,
    pub(crate) runner_sha: Option<String>,
    pub(crate) hardware: Option<Hardware>,
    pub(crate) host_key: Option<String>,
    pub(crate) uplink_mbps: Option<f64>,
    pub(crate) probed: bool,
    pub(crate) ssh_fail_count: u32,
    pub(crate) terminated_reason: Option<String>,
    pub(crate) created_shape: Option<PodShapeSnapshot>,
    /// The job whose queue entry made the scheduler rent this pod: a boot or probe failure of the pod is
    /// recorded as an attempt of that job (design 6.3).
    pub(crate) created_for_job: Option<String>,
}

impl PoolPod {
    /// Check that this pod matches every shape field of `class` (`None` when it matches; `Some(why)`
    /// naming the mismatch when it does not).
    pub(crate) fn shape_mismatch(&self, class: Option<&GpuClassConfig>) -> Option<String> {
        let Some(class) = class else {
            return Some("idle pod class is missing from gpu_classes".to_string());
        };
        if self.image != class.image {
            return Some("class image digest changed".to_string());
        }
        let pod_gpu = crate::runpod::normalize_gpu_type_id(&self.gpu_type);
        if !class
            .gpu_types
            .iter()
            .any(|g| crate::runpod::normalize_gpu_type_id(g) == pod_gpu)
        {
            return Some(format!(
                "pod GPU {} is outside class gpu_types {:?}",
                self.gpu_type, class.gpu_types
            ));
        }
        if !class
            .clouds
            .iter()
            .any(|c| c.eq_ignore_ascii_case(&self.cloud))
        {
            return Some(format!(
                "pod cloud {} is outside class clouds {:?}",
                self.cloud, class.clouds
            ));
        }
        if !class.data_centers.is_empty()
            && self
                .data_center
                .as_deref()
                .is_some_and(|dc| !class.data_centers.iter().any(|allowed| allowed == dc))
        {
            return Some(format!(
                "pod data center {:?} is outside class data_centers {:?}",
                self.data_center, class.data_centers
            ));
        }
        let Some(recorded) = &self.created_shape else {
            return Some("pod has no recorded create shape".to_string());
        };
        let wanted = PodShapeSnapshot::from_class(class);
        if recorded.gpu_count != wanted.gpu_count {
            return Some(format!(
                "pod gpu_count {} != class gpu_count {}",
                recorded.gpu_count, wanted.gpu_count
            ));
        }
        if recorded.container_disk_gb != wanted.container_disk_gb {
            return Some(format!(
                "pod container_disk_gb {} != class container_disk_gb {}",
                recorded.container_disk_gb, wanted.container_disk_gb
            ));
        }
        if recorded.min_cuda != wanted.min_cuda {
            return Some(format!(
                "pod min_cuda {:?} != class min_cuda {:?}",
                recorded.min_cuda, wanted.min_cuda
            ));
        }
        if recorded.data_centers != wanted.data_centers {
            return Some(format!(
                "pod data_centers {:?} != class data_centers {:?}",
                recorded.data_centers, wanted.data_centers
            ));
        }
        if recorded.env_sha256 != wanted.env_sha256 {
            return Some("pod create-time env != class env".to_string());
        }
        None
    }
}

/// One pool job row from `jobs`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PoolJob {
    pub(crate) id: String,
    pub(crate) plan_id: String,
    pub(crate) kind: JobKind,
    pub(crate) class_id: String,
    pub(crate) state: JobState,
    pub(crate) budget_usd: f64,
    pub(crate) max_burn_usd_per_hour: f64,
    pub(crate) max_price_per_hour: Option<f64>,
    pub(crate) est_s: i64,
    pub(crate) budget_s: i64,
    pub(crate) give_up_at: Option<i64>,
    pub(crate) payload_json: String,
    pub(crate) pod_id: Option<String>,
    pub(crate) lease_token: Option<i64>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) reason: Option<String>,
    pub(crate) created_at: i64,
    pub(crate) updated_at: i64,
    pub(crate) started_at: Option<i64>,
    pub(crate) ended_at: Option<i64>,
    /// The model of a `bench` job (`None` for `exec` and `hold`).
    pub(crate) model: Option<String>,
    /// The result-set stem of a `bench` job (`<set id>-<model>`): its repeats are `<stem>` or `<stem>-r<N>`.
    pub(crate) set_id: Option<String>,
    /// The host the job's first gathered repeat ran on; later repeats must come from an equivalent host (5.4).
    pub(crate) host_identity: Option<Hardware>,
    /// Repeats the job asks for (1 for `exec` and `hold`).
    pub(crate) repeats: u32,
    /// Repeats already gathered locally.
    pub(crate) repeats_gathered: u32,
    /// Failures charged to the job's attempt budget (design 6.3).
    pub(crate) attempts_charged: u32,
    /// A `retry_wait` job returns to `queued` at this instant.
    pub(crate) retry_after: Option<i64>,
}

impl PoolJob {
    pub(crate) fn exec_payload(&self) -> Result<ExecJobPayload> {
        Ok(serde_json::from_str(&self.payload_json)?)
    }

    pub(crate) fn hold_payload(&self) -> Result<HoldJobPayload> {
        Ok(serde_json::from_str(&self.payload_json)?)
    }
}

/// One lease row from `leases`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Lease {
    pub(crate) token: i64,
    pub(crate) pod_id: String,
    pub(crate) job_id: String,
    pub(crate) kind: JobKind,
    pub(crate) holder: Option<ExecOwner>,
    pub(crate) state: LeaseState,
    pub(crate) granted_at: i64,
    pub(crate) heartbeat_at: i64,
    pub(crate) expires_at: i64,
    pub(crate) deadline_at: i64,
    pub(crate) extended: bool,
    pub(crate) ended_at: Option<i64>,
    pub(crate) end_reason: Option<String>,
}

/// Parameters for [`Db::grant_lease`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct NewLease<'a> {
    pub(crate) pod_id: &'a str,
    pub(crate) job_id: &'a str,
    pub(crate) kind: JobKind,
    pub(crate) holder: Option<&'a ExecOwner>,
    pub(crate) granted_at: i64,
    pub(crate) lease_expires_at: i64,
    pub(crate) pod_deadline_at: i64,
}

/// One tracked background operation row from `operations`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PoolOperation {
    pub(crate) id: i64,
    pub(crate) kind: OperationKind,
    pub(crate) pod_id: String,
    pub(crate) job_id: String,
    pub(crate) lease_token: i64,
    pub(crate) local_path: Option<String>,
    pub(crate) remote_path: Option<String>,
    pub(crate) sha256: Option<String>,
    pub(crate) session_name: Option<String>,
    pub(crate) started_at: i64,
    pub(crate) deadline_at: i64,
    pub(crate) total_bytes: u64,
    pub(crate) transferred_bytes: u64,
    pub(crate) cached: bool,
    pub(crate) state: OperationState,
    pub(crate) detail: Option<String>,
    pub(crate) updated_at: i64,
}

/// One capacity backoff row from `backoff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BackoffRow {
    pub(crate) class_id: String,
    pub(crate) cloud: String,
    pub(crate) next_try_at: i64,
    pub(crate) pass: u32,
    pub(crate) same_400_detail: Option<String>,
    pub(crate) same_400_passes: u32,
}

/// Singleton leader row from `scheduler`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SchedulerLeader {
    pub(crate) owner: ExecOwner,
    pub(crate) started_at: i64,
    pub(crate) heartbeat_at: i64,
}

/// Parameters for inserting a new pool pod row.
pub(crate) struct NewPoolPod<'a> {
    pub(crate) id: &'a str,
    pub(crate) intent_id: Option<i64>,
    pub(crate) class_id: &'a str,
    pub(crate) gpu_type: &'a str,
    pub(crate) cloud: &'a str,
    pub(crate) data_center: Option<&'a str>,
    pub(crate) cost_per_hr: Option<f64>,
    pub(crate) image: &'a str,
    pub(crate) created_at: i64,
    pub(crate) deadline_at: i64,
    pub(crate) max_age_at: i64,
    pub(crate) boot_deadline_at: i64,
    /// The queued job this pod was rented for.
    pub(crate) for_job: Option<&'a str>,
}

/// Parameters for inserting a new background operation row.
pub(crate) struct NewOperation<'a> {
    pub(crate) kind: OperationKind,
    pub(crate) pod_id: &'a str,
    pub(crate) job_id: &'a str,
    pub(crate) lease_token: i64,
    pub(crate) local_path: Option<&'a str>,
    pub(crate) remote_path: Option<&'a str>,
    pub(crate) sha256: Option<&'a str>,
    pub(crate) session_name: Option<&'a str>,
    pub(crate) started_at: i64,
    pub(crate) deadline_at: i64,
    pub(crate) total_bytes: u64,
}

impl Db {
    // --- Scheduler leader row ---

    pub(crate) fn scheduler_leader(&self) -> Result<Option<SchedulerLeader>> {
        self.conn
            .query_row(
                "SELECT owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns,
                        started_at, heartbeat_at
                 FROM scheduler WHERE id = 1",
                [],
                |row| {
                    Ok(SchedulerLeader {
                        owner: ExecOwner {
                            hostname: row.get(0)?,
                            pid: row.get(1)?,
                            boot_id: row.get(2)?,
                            start_ticks: row.get(3)?,
                            pid_ns: row.get(4)?,
                        },
                        started_at: row.get(5)?,
                        heartbeat_at: row.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub(crate) fn write_scheduler_leader(
        &self,
        owner: &ExecOwner,
        started_at: i64,
        heartbeat_at: i64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO scheduler (id, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns, started_at, heartbeat_at)
             VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(id) DO UPDATE SET
               owner_hostname = excluded.owner_hostname,
               owner_pid = excluded.owner_pid,
               owner_boot_id = excluded.owner_boot_id,
               owner_start_ticks = excluded.owner_start_ticks,
               owner_pid_ns = excluded.owner_pid_ns,
               started_at = excluded.started_at,
               heartbeat_at = excluded.heartbeat_at",
            params![
                owner.hostname,
                owner.pid,
                owner.boot_id,
                owner.start_ticks,
                owner.pid_ns,
                started_at,
                heartbeat_at,
            ],
        )?;
        self.set_scheduler_heartbeat(heartbeat_at)?;
        Ok(())
    }

    /// Update the leader heartbeat only if `owner` still holds the singleton row.
    pub(crate) fn renew_scheduler_heartbeat(&self, owner: &ExecOwner, now: i64) -> Result<bool> {
        let updated = self.conn.execute(
            "UPDATE scheduler SET heartbeat_at = ?1
             WHERE id = 1
               AND owner_hostname = ?2
               AND owner_pid = ?3
               AND owner_boot_id = ?4
               AND owner_start_ticks = ?5
               AND owner_pid_ns = ?6",
            params![
                now,
                owner.hostname,
                owner.pid,
                owner.boot_id,
                owner.start_ticks,
                owner.pid_ns,
            ],
        )?;
        if updated == 1 {
            self.set_scheduler_heartbeat(now)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Release the singleton leader row on clean shutdown if `owner` still holds it.
    pub(crate) fn release_scheduler_leader(&self, owner: &ExecOwner) -> Result<bool> {
        let deleted = self.conn.execute(
            "DELETE FROM scheduler
             WHERE id = 1
               AND owner_hostname = ?1
               AND owner_pid = ?2
               AND owner_boot_id = ?3
               AND owner_start_ticks = ?4
               AND owner_pid_ns = ?5",
            params![
                owner.hostname,
                owner.pid,
                owner.boot_id,
                owner.start_ticks,
                owner.pid_ns,
            ],
        )?;
        Ok(deleted == 1)
    }

    // --- GPU classes ---

    /// Admit or update a GPU class configuration for a client submission (`exec` / `hold`): refuses with
    /// [`ClassShapeError::ActiveMismatch`] when `cfg.id` already has a live pool pod, open create intent,
    /// or non-terminal job under a different pod shape.
    pub(crate) fn admit_gpu_class(&self, cfg: &GpuClassConfig, now: i64) -> Result<()> {
        if let Some(existing) = self.gpu_classes()?.remove(&cfg.id) {
            let mismatches = existing.shape_mismatches(cfg);
            if !mismatches.is_empty() && self.class_has_active_work(&cfg.id)? {
                return Err(ClassShapeError::ActiveMismatch {
                    class_id: cfg.id.clone(),
                    mismatches,
                }
                .into());
            }
        }
        self.upsert_gpu_class(cfg, now)
    }

    fn class_has_active_work(&self, class_id: &str) -> Result<bool> {
        let active: bool = self.conn.query_row(
            "SELECT EXISTS (
                 SELECT 1 FROM pods
                 WHERE managed_by = 'pool' AND class_id = ?1 AND pool_state != 'terminated'
             ) OR EXISTS (
                 SELECT 1 FROM create_intents
                 WHERE class = ?1 AND state = 'open'
             ) OR EXISTS (
                 SELECT 1 FROM jobs
                 WHERE class_id = ?1 AND state NOT IN ('done', 'failed', 'cancelled')
             )",
            params![class_id],
            |row| row.get(0),
        )?;
        Ok(active)
    }

    pub(crate) fn upsert_gpu_class(&self, cfg: &GpuClassConfig, now: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO gpu_classes (
                id, gpu_types_json, clouds_json, image, container_disk_gb, gpu_count,
                min_cuda, max_price_per_hour, idle_ttl_secs, boot_deadline_secs, max_age_secs,
                data_centers_json, env_json, min_uplink_mbps, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
             ON CONFLICT(id) DO UPDATE SET
               gpu_types_json = excluded.gpu_types_json,
               clouds_json = excluded.clouds_json,
               image = excluded.image,
               container_disk_gb = excluded.container_disk_gb,
               gpu_count = excluded.gpu_count,
               min_cuda = excluded.min_cuda,
               max_price_per_hour = excluded.max_price_per_hour,
               idle_ttl_secs = excluded.idle_ttl_secs,
               boot_deadline_secs = excluded.boot_deadline_secs,
               max_age_secs = excluded.max_age_secs,
               data_centers_json = excluded.data_centers_json,
               env_json = excluded.env_json,
               min_uplink_mbps = excluded.min_uplink_mbps,
               updated_at = excluded.updated_at",
            params![
                cfg.id,
                serde_json::to_string(&cfg.gpu_types)?,
                serde_json::to_string(&cfg.clouds)?,
                cfg.image,
                cfg.container_disk_gb,
                cfg.gpu_count,
                cfg.min_cuda,
                cfg.max_price_per_hour,
                cfg.idle_ttl_secs,
                cfg.boot_deadline_secs,
                cfg.max_age_secs,
                serde_json::to_string(&cfg.data_centers)?,
                serde_json::to_string(&cfg.env)?,
                cfg.min_uplink_mbps,
                now,
            ],
        )?;
        Ok(())
    }

    pub(crate) fn gpu_classes(&self) -> Result<HashMap<String, GpuClassConfig>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, gpu_types_json, clouds_json, image, container_disk_gb, gpu_count,
                    min_cuda, max_price_per_hour, idle_ttl_secs, boot_deadline_secs, max_age_secs,
                    data_centers_json, env_json, min_uplink_mbps
             FROM gpu_classes ORDER BY id",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let id: String = row.get(0)?;
                let gpu_types_json: String = row.get(1)?;
                let clouds_json: String = row.get(2)?;
                let data_centers_json: String = row.get(11)?;
                let env_json: String = row.get(12)?;
                Ok((
                    id,
                    gpu_types_json,
                    clouds_json,
                    row.get::<_, String>(3)?,
                    row.get::<_, u32>(4)?,
                    row.get::<_, u32>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, Option<f64>>(7)?,
                    row.get::<_, i64>(8)?,
                    row.get::<_, i64>(9)?,
                    row.get::<_, i64>(10)?,
                    data_centers_json,
                    env_json,
                    row.get::<_, f64>(13)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut out = HashMap::new();
        for (
            id,
            gpu_types_json,
            clouds_json,
            image,
            container_disk_gb,
            gpu_count,
            min_cuda,
            max_price_per_hour,
            idle_ttl_secs,
            boot_deadline_secs,
            max_age_secs,
            data_centers_json,
            env_json,
            min_uplink_mbps,
        ) in rows
        {
            out.insert(
                id.clone(),
                GpuClassConfig {
                    id,
                    gpu_types: serde_json::from_str(&gpu_types_json)?,
                    clouds: serde_json::from_str(&clouds_json)?,
                    image,
                    container_disk_gb,
                    gpu_count,
                    min_cuda,
                    max_price_per_hour,
                    idle_ttl_secs,
                    boot_deadline_secs,
                    max_age_secs,
                    data_centers: serde_json::from_str(&data_centers_json)?,
                    env: serde_json::from_str(&env_json)?,
                    min_uplink_mbps,
                },
            );
        }
        Ok(out)
    }

    // --- Pool pods ---

    pub(crate) fn insert_pool_pod(&self, pod: &NewPoolPod<'_>, now: i64) -> Result<()> {
        let created_iso = iso_from_secs(pod.created_at);
        let updated_iso = iso_from_secs(now);
        self.conn.execute(
            "INSERT INTO pods (
                id, gpu_type, cloud, cost_per_hr, image, status, created_at, updated_at,
                managed_by, intent_id, class_id, data_center, pool_state,
                deadline_at, max_age_at, boot_deadline_at, created_for_job
             ) VALUES (?1, ?2, ?3, ?4, ?5, 'provisioning', ?6, ?7, 'pool', ?8, ?9, ?10, 'booting', ?11, ?12, ?13, ?14)
             ON CONFLICT(id) DO UPDATE SET
                managed_by = 'pool',
                created_for_job = COALESCE(pods.created_for_job, excluded.created_for_job),
                intent_id = COALESCE(pods.intent_id, excluded.intent_id),
                class_id = COALESCE(pods.class_id, excluded.class_id),
                data_center = COALESCE(excluded.data_center, pods.data_center),
                cost_per_hr = COALESCE(excluded.cost_per_hr, pods.cost_per_hr),
                deadline_at = COALESCE(pods.deadline_at, excluded.deadline_at),
                max_age_at = COALESCE(pods.max_age_at, excluded.max_age_at),
                boot_deadline_at = COALESCE(pods.boot_deadline_at, excluded.boot_deadline_at),
                updated_at = excluded.updated_at",
            params![
                pod.id,
                pod.gpu_type,
                pod.cloud,
                pod.cost_per_hr,
                pod.image,
                created_iso,
                updated_iso,
                pod.intent_id,
                pod.class_id,
                pod.data_center,
                pod.deadline_at,
                pod.max_age_at,
                pod.boot_deadline_at,
                pod.for_job,
            ],
        )?;
        self.ensure_pod_shape_recorded(pod.id, pod.class_id, now)?;
        Ok(())
    }

    pub(crate) fn ensure_pod_shape_recorded(
        &self,
        pod_id: &str,
        class_id: &str,
        now: i64,
    ) -> Result<()> {
        let exists: bool = self.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM pod_events WHERE pod_id = ?1 AND kind = 'pod_shape')",
            params![pod_id],
            |row| row.get(0),
        )?;
        if !exists && let Some(cfg) = self.gpu_classes()?.get(class_id) {
            let snap = PodShapeSnapshot::from_class(cfg);
            self.record_pod_event(
                pod_id,
                now,
                "pod_shape",
                Some(&serde_json::to_string(&snap)?),
            )?;
        }
        Ok(())
    }

    pub(crate) fn live_pool_pods(&self) -> Result<Vec<PoolPod>> {
        self.query_pool_pods(
            "WHERE managed_by = 'pool' AND pool_state != 'terminated' ORDER BY created_at, id",
        )
    }

    pub(crate) fn pool_pod(&self, pod_id: &str) -> Result<Option<PoolPod>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, intent_id, class_id, gpu_type, cloud, data_center, cost_per_hr, image,
                    pool_state, ssh_host, ssh_port, created_at, deadline_at, max_age_at,
                    idle_since, boot_deadline_at, terminate_since, runner_sha, hardware_json,
                    host_key, uplink_mbps, probed, ssh_fail_count, terminated_reason,
                    (SELECT detail FROM pod_events e WHERE e.pod_id = pods.id AND e.kind = 'pod_shape' ORDER BY e.id DESC LIMIT 1),
                    created_for_job
             FROM pods WHERE id = ?1 AND managed_by = 'pool'",
        )?;
        let mut rows = stmt.query_and_then(params![pod_id], Self::row_to_pool_pod)?;
        rows.next().transpose()
    }

    pub(super) fn query_pool_pods(&self, where_clause: &str) -> Result<Vec<PoolPod>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT id, intent_id, class_id, gpu_type, cloud, data_center, cost_per_hr, image,
                    pool_state, ssh_host, ssh_port, created_at, deadline_at, max_age_at,
                    idle_since, boot_deadline_at, terminate_since, runner_sha, hardware_json,
                    host_key, uplink_mbps, probed, ssh_fail_count, terminated_reason,
                    (SELECT detail FROM pod_events e WHERE e.pod_id = pods.id AND e.kind = 'pod_shape' ORDER BY e.id DESC LIMIT 1),
                    created_for_job
             FROM pods {where_clause}"
        ))?;
        let rows = stmt
            .query_and_then([], Self::row_to_pool_pod)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn row_to_pool_pod(row: &rusqlite::Row) -> Result<PoolPod> {
        let created_iso: String = row.get(11)?;
        let created_at = crate::clock::secs_from_iso(&created_iso).unwrap_or(0);
        let hardware_json: Option<String> = row.get(18)?;
        let hardware = hardware_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<Hardware>(s).ok());
        let state_str: Option<String> = row.get(8)?;
        let state = match state_str.as_deref() {
            Some(s) => PoolPodState::from_stored(s)?,
            None => {
                return Err(InvalidStoredEnum {
                    kind: StoredEnumKind::PoolPodState,
                    value: "<null>".to_string(),
                }
                .into());
            }
        };
        let deadline_at: Option<i64> = row.get(12)?;
        let max_age_at: Option<i64> = row.get(13)?;
        let boot_deadline_at: Option<i64> = row.get(15)?;
        let shape_json: Option<String> = row.get(24)?;
        let created_shape = shape_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<PodShapeSnapshot>(s).ok());
        Ok(PoolPod {
            id: row.get(0)?,
            intent_id: row.get(1)?,
            class_id: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
            gpu_type: row.get(3)?,
            cloud: row.get(4)?,
            data_center: row.get(5)?,
            cost_per_hr: row.get(6)?,
            image: row.get(7)?,
            state,
            ssh_host: row.get(9)?,
            ssh_port: row.get::<_, Option<i64>>(10)?.map(|p| p as u16),
            created_at,
            deadline_at: deadline_at.unwrap_or(created_at),
            max_age_at: max_age_at.unwrap_or(created_at + 12 * 3600),
            idle_since: row.get(14)?,
            boot_deadline_at: boot_deadline_at.unwrap_or(created_at + 1200),
            terminate_since: row.get(16)?,
            runner_sha: row.get(17)?,
            hardware,
            host_key: row.get(19)?,
            uplink_mbps: row.get(20)?,
            probed: row.get::<_, i64>(21)? != 0,
            ssh_fail_count: row.get::<_, u32>(22)?,
            terminated_reason: row.get(23)?,
            created_shape,
            created_for_job: row.get(25)?,
        })
    }

    pub(crate) fn set_pool_pod_endpoint(
        &self,
        pod_id: &str,
        host: &str,
        port: u16,
        data_center: Option<&str>,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE pods
             SET ssh_host = ?2, ssh_port = ?3, data_center = COALESCE(?4, data_center), updated_at = ?5
             WHERE id = ?1",
            params![pod_id, host, port as i64, data_center, iso_from_secs(now)],
        )?;
        Ok(())
    }

    pub(crate) fn increment_pool_pod_ssh_fails(&self, pod_id: &str, now: i64) -> Result<u32> {
        self.conn.execute(
            "UPDATE pods SET ssh_fail_count = ssh_fail_count + 1, updated_at = ?2 WHERE id = ?1",
            params![pod_id, iso_from_secs(now)],
        )?;
        let count: u32 = self.conn.query_row(
            "SELECT ssh_fail_count FROM pods WHERE id = ?1",
            params![pod_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    pub(crate) fn transition_pool_pod_idle(
        &self,
        pod_id: &str,
        idle_deadline_at: i64,
        hardware: Option<&Hardware>,
        host_key: Option<&str>,
        uplink_mbps: Option<f64>,
        now: i64,
    ) -> Result<()> {
        let hw_json = hardware.map(serde_json::to_string).transpose()?;
        let updated_iso = iso_from_secs(now);
        self.spend_atomically(|| {
            self.conn.execute(
                "UPDATE pods
                 SET pool_state = 'idle',
                     status = 'idle',
                     current_run = NULL,
                     deadline_at = ?2,
                     idle_since = ?3,
                     probed = 1,
                     ssh_fail_count = 0,
                     hardware_json = COALESCE(?4, hardware_json),
                     host_key = COALESCE(?5, host_key),
                     uplink_mbps = COALESCE(?6, uplink_mbps),
                     updated_at = ?7
                 WHERE id = ?1 AND pool_state NOT IN ('terminating', 'terminated')",
                params![
                    pod_id,
                    idle_deadline_at,
                    now,
                    hw_json,
                    host_key,
                    uplink_mbps,
                    updated_iso,
                ],
            )?;
            self.spend_update_pod_deadline(pod_id, idle_deadline_at)?;
            Ok(())
        })
    }

    pub(crate) fn mark_pool_pod_terminating(
        &self,
        pod_id: &str,
        reason: &str,
        now: i64,
    ) -> Result<()> {
        let updated_iso = iso_from_secs(now);
        self.conn.execute(
            "UPDATE pods
             SET pool_state = 'terminating',
                 status = 'reaping',
                 current_run = NULL,
                 idle_since = NULL,
                 terminate_since = COALESCE(terminate_since, ?2),
                 terminated_reason = COALESCE(terminated_reason, ?3),
                 updated_at = ?4
             WHERE id = ?1 AND pool_state != 'terminated'",
            params![pod_id, now, reason, updated_iso],
        )?;
        Ok(())
    }

    pub(crate) fn mark_pool_pod_terminated(
        &self,
        pod_id: &str,
        reason: &str,
        confirmed_delete: bool,
        now: i64,
    ) -> Result<()> {
        let updated_iso = iso_from_secs(now);
        self.spend_atomically(|| {
            if confirmed_delete {
                self.spend_confirm_pod_deleted(pod_id, now)?;
            } else {
                self.spend_pod_deleted(pod_id, now)?;
            }
            self.conn.execute(
                "UPDATE pods
                 SET pool_state = 'terminated',
                     status = 'terminated',
                     current_run = NULL,
                     idle_since = NULL,
                     terminated_reason = COALESCE(terminated_reason, ?2),
                     updated_at = ?3
                 WHERE id = ?1",
                params![pod_id, reason, updated_iso],
            )?;
            Ok(())
        })
    }

    pub(crate) fn record_pod_event(
        &self,
        pod_id: &str,
        at: i64,
        kind: &str,
        detail: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO pod_events (pod_id, at, kind, detail) VALUES (?1, ?2, ?3, ?4)",
            params![pod_id, at, kind, detail],
        )?;
        Ok(())
    }

    // --- Jobs ---

    pub(crate) fn insert_job(&self, job: &PoolJob) -> Result<()> {
        let host_json = job
            .host_identity
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        self.conn.execute(
            "INSERT INTO jobs (
                id, plan_id, kind, class_id, state, budget_usd, max_burn_usd_per_hour, max_price_per_hour,
                est_s, budget_s, give_up_at, payload_json, pod_id, lease_token,
                exit_code, reason, created_at, updated_at, started_at, ended_at,
                model, set_id, host_identity, repeats, repeats_gathered, attempts_charged, retry_after
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20,
                       ?21, ?22, ?23, ?24, ?25, ?26, ?27)",
            params![
                job.id,
                job.plan_id,
                job.kind.as_str(),
                job.class_id,
                job.state.as_str(),
                job.budget_usd,
                job.max_burn_usd_per_hour,
                job.max_price_per_hour,
                job.est_s,
                job.budget_s,
                job.give_up_at,
                job.payload_json,
                job.pod_id,
                job.lease_token,
                job.exit_code,
                job.reason,
                job.created_at,
                job.updated_at,
                job.started_at,
                job.ended_at,
                job.model,
                job.set_id,
                host_json,
                job.repeats,
                job.repeats_gathered,
                job.attempts_charged,
                job.retry_after,
            ],
        )?;
        Ok(())
    }

    pub(crate) fn job(&self, job_id: &str) -> Result<Option<PoolJob>> {
        let mut stmt = self
            .conn
            .prepare(&format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1"))?;
        let mut rows = stmt.query_and_then(params![job_id], Self::row_to_job)?;
        rows.next().transpose()
    }

    pub(crate) fn active_jobs(&self) -> Result<Vec<PoolJob>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {JOB_COLUMNS} FROM jobs
             WHERE state NOT IN ('done', 'failed', 'cancelled')
             ORDER BY created_at, id"
        ))?;
        let rows = stmt
            .query_and_then([], Self::row_to_job)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(crate) fn all_jobs(&self) -> Result<Vec<PoolJob>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {JOB_COLUMNS} FROM jobs ORDER BY created_at, id"
        ))?;
        let rows = stmt
            .query_and_then([], Self::row_to_job)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(crate) fn cached_upload_count(&self) -> Result<usize> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM operations WHERE kind = 'upload' AND state = 'completed' AND cached = 1",
            [],
            |row| row.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    fn row_to_job(row: &rusqlite::Row) -> Result<PoolJob> {
        let kind: String = row.get(2)?;
        let state: String = row.get(4)?;
        let host_json: Option<String> = row.get(22)?;
        Ok(PoolJob {
            id: row.get(0)?,
            plan_id: row.get(1)?,
            kind: JobKind::from_stored(&kind)?,
            class_id: row.get(3)?,
            state: JobState::from_stored(&state)?,
            budget_usd: row.get(5)?,
            max_burn_usd_per_hour: row.get(6)?,
            max_price_per_hour: row.get(7)?,
            est_s: row.get(8)?,
            budget_s: row.get(9)?,
            give_up_at: row.get(10)?,
            payload_json: row.get(11)?,
            pod_id: row.get(12)?,
            lease_token: row.get(13)?,
            exit_code: row.get(14)?,
            reason: row.get(15)?,
            created_at: row.get(16)?,
            updated_at: row.get(17)?,
            started_at: row.get(18)?,
            ended_at: row.get(19)?,
            model: row.get(20)?,
            set_id: row.get(21)?,
            host_identity: host_json.and_then(|json| serde_json::from_str(&json).ok()),
            repeats: row.get(23)?,
            repeats_gathered: row.get(24)?,
            attempts_charged: row.get(25)?,
            retry_after: row.get(26)?,
        })
    }

    pub(crate) fn update_job_state(
        &self,
        job_id: &str,
        state: JobState,
        exit_code: Option<i32>,
        reason: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let ended_at = state.is_terminal().then_some(now);
        self.conn.execute(
            "UPDATE jobs
             SET state = ?2,
                 exit_code = COALESCE(?3, exit_code),
                 reason = ?4,
                 updated_at = ?5,
                 ended_at = COALESCE(?6, ended_at)
             WHERE id = ?1",
            params![job_id, state.as_str(), exit_code, reason, now, ended_at],
        )?;
        Ok(())
    }

    /// Requeue a job after a pod fault (not charged to the job; clears pod/lease binding).
    pub(crate) fn requeue_job(&self, job_id: &str, reason: &str, now: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs
             SET state = 'queued', pod_id = NULL, lease_token = NULL, reason = ?2, updated_at = ?3
             WHERE id = ?1 AND state NOT IN ('done', 'failed', 'cancelled')",
            params![job_id, reason, now],
        )?;
        Ok(())
    }

    /// Request early release of an active `hold` job (picked up by the scheduler on its next tick).
    pub(crate) fn request_hold_release(&self, job_id: &str, now: i64) -> Result<bool> {
        let Some(job) = self.job(job_id)? else {
            return Ok(false);
        };
        if job.kind != JobKind::Hold || job.state.is_terminal() {
            return Ok(false);
        }
        let mut payload = job.hold_payload()?;
        payload.release_requested = true;
        let json = serde_json::to_string(&payload)?;
        let n = self.conn.execute(
            "UPDATE jobs SET payload_json = ?2, updated_at = ?3 WHERE id = ?1",
            params![job_id, json, now],
        )?;
        Ok(n == 1)
    }

    // --- Fenced Leases ---

    /// Atomically grant a fenced lease on `grant.pod_id` (must be `IDLE`) for `grant.job_id` (must be
    /// `QUEUED`), returning the monotonic fencing `token`.
    pub(crate) fn grant_lease(&self, grant: &NewLease<'_>) -> Result<Option<i64>> {
        let NewLease {
            pod_id,
            job_id,
            kind,
            holder,
            granted_at,
            lease_expires_at,
            pod_deadline_at,
        } = *grant;
        let updated_iso = iso_from_secs(granted_at);
        let next_job_state = match kind {
            JobKind::Exec => JobState::Setup,
            JobKind::Hold => JobState::Running,
            JobKind::Bench => JobState::Setup,
        };
        self.spend_atomically(|| {
            let pod_ok: bool = self.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM pods WHERE id = ?1 AND managed_by = 'pool' AND pool_state = 'idle')",
                params![pod_id],
                |row| row.get(0),
            )?;
            let job_ok: bool = self.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM jobs WHERE id = ?1 AND state = 'queued')",
                params![job_id],
                |row| row.get(0),
            )?;
            if !pod_ok || !job_ok {
                return Ok(None);
            }
            self.conn.execute(
                "INSERT INTO leases (
                    pod_id, job_id, kind,
                    holder_hostname, holder_pid, holder_boot_id, holder_start_ticks, holder_pid_ns,
                    state, granted_at, heartbeat_at, expires_at, deadline_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'active', ?9, ?9, ?10, ?11)",
                params![
                    pod_id,
                    job_id,
                    kind.as_str(),
                    holder.map(|o| o.hostname.as_str()),
                    holder.map(|o| o.pid),
                    holder.map(|o| o.boot_id.as_str()),
                    holder.map(|o| o.start_ticks.as_str()),
                    holder.map(|o| o.pid_ns.as_str()),
                    granted_at,
                    lease_expires_at,
                    pod_deadline_at,
                ],
            )?;
            let token = self.conn.last_insert_rowid();
            self.conn.execute(
                "UPDATE pods
                 SET pool_state = 'leased',
                     status = 'busy',
                     current_run = ?2,
                     deadline_at = ?3,
                     idle_since = NULL,
                     updated_at = ?4
                 WHERE id = ?1",
                params![pod_id, job_id, pod_deadline_at, updated_iso],
            )?;
            self.conn.execute(
                "UPDATE jobs
                 SET state = ?2, pod_id = ?3, lease_token = ?4, started_at = COALESCE(started_at, ?5), updated_at = ?5
                 WHERE id = ?1",
                params![job_id, next_job_state.as_str(), pod_id, token, granted_at],
            )?;
            Ok(Some(token))
        })
    }

    pub(crate) fn active_leases(&self) -> Result<Vec<Lease>> {
        let mut stmt = self.conn.prepare(
            "SELECT token, pod_id, job_id, kind,
                    holder_hostname, holder_pid, holder_boot_id, holder_start_ticks, holder_pid_ns,
                    state, granted_at, heartbeat_at, expires_at, deadline_at, extended, ended_at, end_reason
             FROM leases
             WHERE state IN ('granted', 'active')
             ORDER BY token",
        )?;
        let rows = stmt
            .query_and_then([], Self::row_to_lease)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(crate) fn lease_by_token(&self, token: i64) -> Result<Option<Lease>> {
        let mut stmt = self.conn.prepare(
            "SELECT token, pod_id, job_id, kind,
                    holder_hostname, holder_pid, holder_boot_id, holder_start_ticks, holder_pid_ns,
                    state, granted_at, heartbeat_at, expires_at, deadline_at, extended, ended_at, end_reason
             FROM leases WHERE token = ?1",
        )?;
        let mut rows = stmt.query_and_then(params![token], Self::row_to_lease)?;
        rows.next().transpose()
    }

    fn row_to_lease(row: &rusqlite::Row) -> Result<Lease> {
        let kind: String = row.get(3)?;
        let holder = match (
            row.get::<_, Option<String>>(4)?,
            row.get::<_, Option<i64>>(5)?,
            row.get::<_, Option<String>>(6)?,
            row.get::<_, Option<String>>(7)?,
            row.get::<_, Option<String>>(8)?,
        ) {
            (Some(hostname), Some(pid), Some(boot_id), Some(start_ticks), Some(pid_ns)) => {
                Some(ExecOwner {
                    hostname,
                    pid,
                    boot_id,
                    start_ticks,
                    pid_ns,
                })
            }
            _ => None,
        };
        let state: String = row.get(9)?;
        Ok(Lease {
            token: row.get(0)?,
            pod_id: row.get(1)?,
            job_id: row.get(2)?,
            kind: JobKind::from_stored(&kind)?,
            holder,
            state: LeaseState::from_stored(&state)?,
            granted_at: row.get(10)?,
            heartbeat_at: row.get(11)?,
            expires_at: row.get(12)?,
            deadline_at: row.get(13)?,
            extended: row.get::<_, i64>(14)? != 0,
            ended_at: row.get(15)?,
            end_reason: row.get(16)?,
        })
    }

    /// Fenced heartbeat renewal (`WHERE pod_id = ? AND token = ?`, design 4.3). Does NOT change pod deadline.
    pub(crate) fn heartbeat_lease(
        &self,
        pod_id: &str,
        token: i64,
        now: i64,
        new_expires_at: i64,
    ) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE leases
             SET heartbeat_at = ?3, expires_at = ?4
             WHERE pod_id = ?1 AND token = ?2 AND state IN ('granted', 'active')",
            params![pod_id, token, now, new_expires_at],
        )?;
        Ok(n == 1)
    }

    /// Fenced lease holder adoption on scheduler restart (reattach).
    pub(crate) fn reattach_lease_holder(
        &self,
        pod_id: &str,
        token: i64,
        holder: &ExecOwner,
        now: i64,
        new_expires_at: i64,
    ) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE leases
             SET holder_hostname = ?3, holder_pid = ?4, holder_boot_id = ?5,
                 holder_start_ticks = ?6, holder_pid_ns = ?7,
                 heartbeat_at = ?8, expires_at = ?9
             WHERE pod_id = ?1 AND token = ?2 AND state IN ('granted', 'active')",
            params![
                pod_id,
                token,
                holder.hostname,
                holder.pid,
                holder.boot_id,
                holder.start_ticks,
                holder.pid_ns,
                now,
                new_expires_at,
            ],
        )?;
        Ok(n == 1)
    }

    /// Fenced single deadline extension on an active lease (design 4.5).
    pub(crate) fn extend_lease_deadline(
        &self,
        pod_id: &str,
        token: i64,
        new_deadline_at: i64,
        now: i64,
    ) -> Result<bool> {
        let updated_iso = iso_from_secs(now);
        self.spend_atomically(|| {
            let n = self.conn.execute(
                "UPDATE leases
                 SET deadline_at = ?3, extended = 1
                 WHERE pod_id = ?1 AND token = ?2 AND state IN ('granted', 'active') AND extended = 0",
                params![pod_id, token, new_deadline_at],
            )?;
            if n == 1 {
                self.conn.execute(
                    "UPDATE pods SET deadline_at = ?2, updated_at = ?3 WHERE id = ?1",
                    params![pod_id, new_deadline_at, updated_iso],
                )?;
                Ok(true)
            } else {
                Ok(false)
            }
        })
    }

    /// Fenced lease end (`RELEASED`, `REVOKED`, or `EXPIRED`).
    pub(crate) fn end_lease(
        &self,
        pod_id: &str,
        token: i64,
        state: LeaseState,
        reason: &str,
        now: i64,
    ) -> Result<bool> {
        debug_assert!(!state.is_live());
        let n = self.conn.execute(
            "UPDATE leases
             SET state = ?3, ended_at = ?4, end_reason = ?5
             WHERE pod_id = ?1 AND token = ?2 AND state IN ('granted', 'active')",
            params![pod_id, token, state.as_str(), now, reason],
        )?;
        Ok(n == 1)
    }

    /// Fenced job state transition checked against `(pod_id, lease_token)` (design 4.3).
    pub(crate) fn update_leased_job_state(
        &self,
        job_id: &str,
        pod_id: &str,
        lease_token: i64,
        state: JobState,
        now: i64,
    ) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE jobs
             SET state = ?4, updated_at = ?5
             WHERE id = ?1 AND pod_id = ?2 AND lease_token = ?3",
            params![job_id, pod_id, lease_token, state.as_str(), now],
        )?;
        Ok(n == 1)
    }

    // --- Background Operations ---

    pub(crate) fn insert_operation(&self, op: &NewOperation<'_>) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO operations (
                kind, pod_id, job_id, lease_token, local_path, remote_path, sha256, session_name,
                started_at, deadline_at, total_bytes, state, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 'queued', ?9)",
            params![
                op.kind.as_str(),
                op.pod_id,
                op.job_id,
                op.lease_token,
                op.local_path,
                op.remote_path,
                op.sha256,
                op.session_name,
                op.started_at,
                op.deadline_at,
                op.total_bytes as i64,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub(crate) fn operations_for_lease(
        &self,
        job_id: &str,
        lease_token: i64,
    ) -> Result<Vec<PoolOperation>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, pod_id, job_id, lease_token, local_path, remote_path, sha256, session_name,
                    started_at, deadline_at, total_bytes, transferred_bytes, cached, state, detail, updated_at
             FROM operations
             WHERE job_id = ?1 AND lease_token = ?2
             ORDER BY id",
        )?;
        let rows = stmt
            .query_and_then(params![job_id, lease_token], Self::row_to_operation)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(crate) fn active_operations(&self) -> Result<Vec<PoolOperation>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, pod_id, job_id, lease_token, local_path, remote_path, sha256, session_name,
                    started_at, deadline_at, total_bytes, transferred_bytes, cached, state, detail, updated_at
             FROM operations
             WHERE state IN ('queued', 'running')
             ORDER BY id",
        )?;
        let rows = stmt
            .query_and_then([], Self::row_to_operation)?
            .collect::<Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Mark every active (`queued`/`running`) operation for `(job_id, lease_token)` as `cancelled` and return
    /// their operation ids so the scheduler can cancel any matching workers in `TransferPool`.
    pub(crate) fn cancel_operations_for_lease(
        &self,
        job_id: &str,
        lease_token: i64,
        reason: &str,
        now: i64,
    ) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT id FROM operations
             WHERE job_id = ?1 AND lease_token = ?2 AND state IN ('queued', 'running')
             ORDER BY id",
        )?;
        let ids: Vec<i64> = stmt
            .query_map(params![job_id, lease_token], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        drop(stmt);
        if !ids.is_empty() {
            self.conn.execute(
                "UPDATE operations
                 SET state = 'cancelled', detail = ?3, updated_at = ?4
                 WHERE job_id = ?1 AND lease_token = ?2 AND state IN ('queued', 'running')",
                params![job_id, lease_token, reason, now],
            )?;
        }
        Ok(ids)
    }

    fn row_to_operation(row: &rusqlite::Row) -> Result<PoolOperation> {
        let kind: String = row.get(1)?;
        let state: String = row.get(14)?;
        Ok(PoolOperation {
            id: row.get(0)?,
            kind: OperationKind::from_stored(&kind)?,
            pod_id: row.get(2)?,
            job_id: row.get(3)?,
            lease_token: row.get(4)?,
            local_path: row.get(5)?,
            remote_path: row.get(6)?,
            sha256: row.get(7)?,
            session_name: row.get(8)?,
            started_at: row.get(9)?,
            deadline_at: row.get(10)?,
            total_bytes: row.get::<_, i64>(11)?.max(0) as u64,
            transferred_bytes: row.get::<_, i64>(12)?.max(0) as u64,
            cached: row.get::<_, i64>(13)? != 0,
            state: OperationState::from_stored(&state)?,
            detail: row.get(15)?,
            updated_at: row.get(16)?,
        })
    }

    pub(crate) fn update_operation(
        &self,
        op_id: i64,
        state: OperationState,
        transferred_bytes: u64,
        cached: bool,
        detail: Option<&str>,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE operations
             SET state = ?2, transferred_bytes = ?3, cached = ?4, detail = ?5, updated_at = ?6
             WHERE id = ?1",
            params![
                op_id,
                state.as_str(),
                transferred_bytes as i64,
                i64::from(cached),
                detail,
                now,
            ],
        )?;
        Ok(())
    }

    // --- Capacity Backoff ---

    pub(crate) fn backoffs(&self) -> Result<HashMap<(String, String), BackoffRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT class_id, cloud, next_try_at, pass, same_400_detail, same_400_passes
             FROM backoff",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(BackoffRow {
                    class_id: row.get(0)?,
                    cloud: row.get(1)?,
                    next_try_at: row.get(2)?,
                    pass: row.get(3)?,
                    same_400_detail: row.get(4)?,
                    same_400_passes: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows
            .into_iter()
            .map(|r| ((r.class_id.clone(), r.cloud.clone()), r))
            .collect())
    }

    pub(crate) fn upsert_backoff(&self, row: &BackoffRow) -> Result<()> {
        self.conn.execute(
            "INSERT INTO backoff (class_id, cloud, next_try_at, pass, same_400_detail, same_400_passes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(class_id, cloud) DO UPDATE SET
               next_try_at = excluded.next_try_at,
               pass = excluded.pass,
               same_400_detail = excluded.same_400_detail,
               same_400_passes = excluded.same_400_passes",
            params![
                row.class_id,
                row.cloud,
                row.next_try_at,
                row.pass,
                row.same_400_detail,
                row.same_400_passes,
            ],
        )?;
        Ok(())
    }

    pub(crate) fn clear_class_backoff(&self, class_id: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM backoff WHERE class_id = ?1", params![class_id])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finding 2 (rv1674): `pod_events` (`kind = 'pod_shape'`) and `PoolPod`'s `Debug` representation must
    /// never persist or expose plaintext `--env` values (e.g. `HF_TOKEN`), while `PoolPod::shape_mismatch`
    /// still detects any change in `env`.
    #[test]
    fn pod_shape_event_and_debug_never_persist_plaintext_env_secrets() {
        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        let secret = "hf_secret_1674_never_persist_plaintext";
        let mut cls = GpuClassConfig {
            id: "sec-class".to_string(),
            gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
            clouds: vec!["SECURE".to_string()],
            image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
            container_disk_gb: 60,
            gpu_count: 1,
            min_cuda: Some("12.8".to_string()),
            max_price_per_hour: Some(0.50),
            idle_ttl_secs: 900,
            boot_deadline_secs: 1200,
            max_age_secs: 43200,
            data_centers: vec!["EU-RO-1".to_string()],
            env: HashMap::from([("HF_TOKEN".to_string(), secret.to_string())]),
            min_uplink_mbps: 1.0,
        };
        db.admit_gpu_class(&cls, now).unwrap();
        db.insert_pool_pod(
            &NewPoolPod {
                id: "pod-sec-1",
                intent_id: None,
                class_id: "sec-class",
                gpu_type: "NVIDIA GeForce RTX 3090",
                cloud: "SECURE",
                data_center: Some("EU-RO-1"),
                cost_per_hr: Some(0.40),
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc",
                created_at: now,
                deadline_at: now + 1200,
                max_age_at: now + 43200,
                boot_deadline_at: now + 1200,
                for_job: None,
            },
            now,
        )
        .unwrap();

        let detail: String = db
            .conn
            .query_row(
                "SELECT detail FROM pod_events WHERE pod_id = 'pod-sec-1' AND kind = 'pod_shape'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            !detail.contains(secret),
            "pod_events kind='pod_shape' must never contain plaintext env secret; got: {detail}"
        );

        let pod = db.pool_pod("pod-sec-1").unwrap().unwrap();
        let dbg = format!("{pod:?}");
        assert!(
            !dbg.contains(secret),
            "PoolPod Debug must never expose plaintext env secret; got: {dbg}"
        );
        assert_eq!(pod.shape_mismatch(Some(&cls)), None);
        let id_before = crate::scheduler::client::derive_class_id(None, &cls);
        assert!(!id_before.contains(secret));

        cls.env
            .insert("HF_TOKEN".to_string(), "hf_rotated_other_value".to_string());
        let id_after = crate::scheduler::client::derive_class_id(None, &cls);
        assert_ne!(
            id_before, id_after,
            "derive_class_id must detect env changes"
        );
        assert_eq!(
            pod.shape_mismatch(Some(&cls)).as_deref(),
            Some("pod create-time env != class env")
        );
    }

    /// Every valid stored literal for all six pool enums decodes to its variant, and unknown
    /// strings return a typed `InvalidStoredEnum` error instead of silently coercing.
    #[test]
    fn stored_enum_decoders_reject_unknown_values_and_round_trip_valid_ones() {
        for (raw, want) in [
            ("booting", PoolPodState::Booting),
            ("idle", PoolPodState::Idle),
            ("leased", PoolPodState::Leased),
            ("terminating", PoolPodState::Terminating),
            ("terminated", PoolPodState::Terminated),
        ] {
            assert_eq!(PoolPodState::from_stored(raw).unwrap(), want);
        }
        assert_eq!(
            PoolPodState::from_stored("unknown_pod_state").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::PoolPodState,
                value: "unknown_pod_state".to_string(),
            }
        );

        for want in [JobKind::Exec, JobKind::Hold, JobKind::Bench] {
            assert_eq!(JobKind::from_stored(want.as_str()).unwrap(), want);
        }
        assert_eq!(
            JobKind::from_stored("unknown_job_kind").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::JobKind,
                value: "unknown_job_kind".to_string(),
            }
        );

        for want in [
            JobState::Queued,
            JobState::Setup,
            JobState::Running,
            JobState::RetryWait,
            JobState::Done,
            JobState::Failed,
            JobState::Cancelled,
            JobState::Blocked,
        ] {
            assert_eq!(JobState::from_stored(want.as_str()).unwrap(), want);
        }
        assert_eq!(
            JobState::from_stored("unknown_job_state").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::JobState,
                value: "unknown_job_state".to_string(),
            }
        );

        for want in [
            LeaseState::Granted,
            LeaseState::Active,
            LeaseState::Released,
            LeaseState::Revoked,
            LeaseState::Expired,
        ] {
            assert_eq!(LeaseState::from_stored(want.as_str()).unwrap(), want);
        }
        assert_eq!(
            LeaseState::from_stored("unknown_lease_state").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::LeaseState,
                value: "unknown_lease_state".to_string(),
            }
        );

        for want in [
            OperationKind::Upload,
            OperationKind::Fetch,
            OperationKind::Mirror,
            OperationKind::Detached,
        ] {
            assert_eq!(OperationKind::from_stored(want.as_str()).unwrap(), want);
        }
        assert_eq!(
            OperationKind::from_stored("unknown_op_kind").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::OperationKind,
                value: "unknown_op_kind".to_string(),
            }
        );

        for want in [
            OperationState::Queued,
            OperationState::Running,
            OperationState::Completed,
            OperationState::Failed,
            OperationState::Cancelled,
        ] {
            assert_eq!(OperationState::from_stored(want.as_str()).unwrap(), want);
        }
        assert_eq!(
            OperationState::from_stored("unknown_op_state").unwrap_err(),
            InvalidStoredEnum {
                kind: StoredEnumKind::OperationState,
                value: "unknown_op_state".to_string(),
            }
        );
    }

    /// Corrupted enum strings read from SQLite surface as `DbError::InvalidEnum` across pod, job,
    /// lease, and operation queries instead of silently decoding to fallback variants.
    #[test]
    fn sqlite_queries_return_typed_error_on_unknown_stored_enum_values() {
        use crate::db::DbError;

        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        db.conn
            .execute_batch("PRAGMA ignore_check_constraints = ON;")
            .unwrap();

        // PoolPodState
        db.insert_pool_pod(
            &NewPoolPod {
                id: "pod-bad-enum",
                intent_id: None,
                class_id: "cls",
                gpu_type: "NVIDIA L40S",
                cloud: "SECURE",
                data_center: None,
                cost_per_hr: None,
                image: "img@sha256:1",
                created_at: now,
                deadline_at: now + 600,
                max_age_at: now + 3600,
                boot_deadline_at: now + 600,
                for_job: None,
            },
            now,
        )
        .unwrap();
        db.conn
            .execute(
                "UPDATE pods SET pool_state = 'corrupted_pod_state' WHERE id = 'pod-bad-enum'",
                [],
            )
            .unwrap();
        let err = db.pool_pod("pod-bad-enum").unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::PoolPodState,
                    ref value,
                }) if value == "corrupted_pod_state"
            ),
            "unexpected error: {err:?}"
        );

        // JobKind and JobState
        let job = PoolJob {
            id: "job-bad-enum".to_string(),
            plan_id: "plan-1".to_string(),
            kind: JobKind::Exec,
            class_id: "cls".to_string(),
            state: JobState::Queued,
            budget_usd: 1.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 60,
            budget_s: 120,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now,
            updated_at: now,
            started_at: None,
            ended_at: None,
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        };
        db.insert_job(&job).unwrap();
        db.conn
            .execute(
                "UPDATE jobs SET kind = 'corrupted_job_kind' WHERE id = 'job-bad-enum'",
                [],
            )
            .unwrap();
        let err = db.job("job-bad-enum").unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::JobKind,
                    ref value,
                }) if value == "corrupted_job_kind"
            ),
            "unexpected error: {err:?}"
        );
        db.conn
            .execute(
                "UPDATE jobs SET kind = 'exec', state = 'corrupted_job_state' WHERE id = 'job-bad-enum'",
                [],
            )
            .unwrap();
        let err = db.job("job-bad-enum").unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::JobState,
                    ref value,
                }) if value == "corrupted_job_state"
            ),
            "unexpected error: {err:?}"
        );

        // LeaseState
        db.conn
            .execute(
                "INSERT INTO leases (token, pod_id, job_id, kind, state, granted_at, heartbeat_at, expires_at, deadline_at)
                 VALUES (42, 'pod-bad-enum', 'job-bad-enum', 'exec', 'corrupted_lease_state', ?1, ?1, ?1, ?1)",
                params![now],
            )
            .unwrap();
        let err = db.lease_by_token(42).unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::LeaseState,
                    ref value,
                }) if value == "corrupted_lease_state"
            ),
            "unexpected error: {err:?}"
        );

        // OperationKind and OperationState
        let op_id = db
            .insert_operation(&NewOperation {
                kind: OperationKind::Upload,
                pod_id: "pod-bad-enum",
                job_id: "job-bad-enum",
                lease_token: 42,
                local_path: None,
                remote_path: None,
                sha256: None,
                session_name: None,
                started_at: now,
                deadline_at: now + 60,
                total_bytes: 0,
            })
            .unwrap();
        db.conn
            .execute(
                "UPDATE operations SET kind = 'corrupted_op_kind' WHERE id = ?1",
                params![op_id],
            )
            .unwrap();
        let err = db.operations_for_lease("job-bad-enum", 42).unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::OperationKind,
                    ref value,
                }) if value == "corrupted_op_kind"
            ),
            "unexpected error: {err:?}"
        );
        db.conn
            .execute(
                "UPDATE operations SET kind = 'upload', state = 'corrupted_op_state' WHERE id = ?1",
                params![op_id],
            )
            .unwrap();
        let err = db.operations_for_lease("job-bad-enum", 42).unwrap_err();
        assert!(
            matches!(
                err,
                DbError::InvalidEnum(InvalidStoredEnum {
                    kind: StoredEnumKind::OperationState,
                    ref value,
                }) if value == "corrupted_op_state"
            ),
            "unexpected error: {err:?}"
        );
    }
}
