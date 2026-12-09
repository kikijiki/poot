//! Simulated RunPod world (`SimWorld`): pod table, independent billing model and ledger, pod-side dead-man
//! enforcement, GPU catalog, and provider fault injection (design 9.3, 9.4).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use crate::clock::{Clock, Tick, Timestamp};
use crate::hardware::Hardware;

use super::clock::{SimClock, SimRng};

/// Default simulated container disk billing rate (~$0.10/GB/month = ~$0.0001389/GB/hr).
pub(crate) const DEFAULT_DISK_USD_PER_GB_HR: f64 = 0.00014;

/// Default simulated start wall-clock timestamp (deterministic across all runs).
pub(crate) const DEFAULT_START_UNIX: i64 = 1_765_000_000;

/// One GPU type offered by the simulated catalog.
#[derive(Debug, Clone)]
pub(crate) struct SimGpuOffer {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) secure: bool,
    pub(crate) community: bool,
    pub(crate) secure_price: f64,
    pub(crate) community_price: f64,
    pub(crate) cuda_version: String,
    pub(crate) memory_gb: u32,
}

impl SimGpuOffer {
    pub(crate) fn rtx3090() -> Self {
        Self {
            id: "NVIDIA GeForce RTX 3090".to_string(),
            name: "RTX 3090".to_string(),
            secure: true,
            community: true,
            secure_price: 0.46,
            community_price: 0.22,
            cuda_version: "12.8".to_string(),
            memory_gb: 24,
        }
    }

    pub(crate) fn price_for_cloud(&self, cloud: &str) -> Option<f64> {
        match cloud {
            "SECURE" if self.secure => Some(self.secure_price),
            "COMMUNITY" if self.community => Some(self.community_price),
            _ => None,
        }
    }
}

/// How a simulated pod behaves once created (boot delay, SSH publish time, uplink, exec behavior).
#[derive(Debug, Clone)]
pub(crate) struct SimPodProfile {
    /// Virtual seconds from create until the pod enters `RUNNING`.
    pub(crate) running_after_secs: u64,
    /// Virtual seconds from create until `ssh.direct` is published (`None` = SSH never publishes).
    pub(crate) ssh_publish_after_secs: Option<u64>,
    /// The physical host this pod lands on (`ssh.direct.host`); `None` is one host per pod.
    pub(crate) ssh_host: Option<String>,
    /// Virtual seconds from create until the pod appears in `GET /v2/pods`.
    pub(crate) listing_lag_secs: u64,
    /// Simulated download/upload speed in MB/s for `SimShell` and `BackgroundOpRunner`.
    pub(crate) uplink_mbps: f64,
    /// If set, the pod becomes a ghost (404 on `GET /v2/pods/{id}` and absent from lists) after N reads.
    pub(crate) ghost_after_reads: Option<u32>,
    /// Simulated exec command duration.
    pub(crate) exec_duration_secs: u64,
    /// Simulated sweep duration for detached sweep sessions.
    pub(crate) sweep_duration_secs: u64,
    /// Simulated hardware identity reported by `ProbeHardware`.
    pub(crate) hardware: Hardware,
    /// How the pod misbehaves under a bench job.
    pub(crate) bench: BenchKnobs,
}

impl Default for SimPodProfile {
    fn default() -> Self {
        Self {
            running_after_secs: 15,
            ssh_publish_after_secs: Some(30),
            ssh_host: None,
            listing_lag_secs: 0,
            uplink_mbps: 3.0,
            ghost_after_reads: None,
            exec_duration_secs: 5,
            sweep_duration_secs: 120,
            hardware: Hardware {
                gpu_name: "NVIDIA GeForce RTX 3090".to_string(),
                gpu_driver: "570.124".to_string(),
                cpu: "AMD EPYC 7763 64-Core Processor".to_string(),
            },
            bench: BenchKnobs::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimPodStatus {
    Provisioning,
    Starting,
    Running,
    Exited,
    Terminated,
}

impl SimPodStatus {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Provisioning => "PROVISIONING",
            Self::Starting => "STARTING",
            Self::Running => "RUNNING",
            Self::Exited => "EXITED",
            Self::Terminated => "TERMINATED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeleteCause {
    ApiDelete,
    PodDeadline,
    ExternalDelete,
    BalanceZero,
    Ghost,
}

/// How a simulated pod misbehaves while it runs a bench job (the scenario's pod profile sets these).
#[derive(Debug, Clone, Default)]
pub(crate) struct BenchKnobs {
    /// Exit status of the sweep session (0: it succeeds).
    pub(crate) sweep_exit_code: i32,
    /// How many sweep sessions on this pod exit with `sweep_exit_code` before later ones succeed
    /// (0 with a failing exit code: every session fails, the deterministic-failure case).
    pub(crate) sweep_failures: u32,
    /// Repeats the sweep finishes before it exits with `sweep_exit_code`.
    pub(crate) fail_after_repeats: u32,
    /// Text the sweep log ends with (what a failure's cause is classified from).
    pub(crate) sweep_log: String,
    /// When set, every set the sweep finishes holds error rows with this reason instead of a measurement.
    pub(crate) set_error_reason: Option<String>,
    /// Seconds after creation at which the GPU dies.
    pub(crate) gpu_dies_after_secs: Option<u64>,
    /// How many downloads on this pod finish without writing the model.
    pub(crate) empty_downloads: u32,
    /// Exit status and log of a failing download.
    pub(crate) download_exit_code: i32,
    pub(crate) download_log: String,
}

/// The files of one result set as the simulated pod holds them.
#[derive(Debug, Clone)]
pub(crate) struct SimSet {
    pub(crate) env: Hardware,
    pub(crate) rows: Vec<String>,
}

/// What a simulated pod holds for bench jobs: remote files, models, installed uploads, logs and result sets.
#[derive(Debug, Clone, Default)]
pub(crate) struct SimBench {
    pub(crate) knobs: BenchKnobs,
    pub(crate) files: HashSet<String>,
    pub(crate) model_dirs: HashSet<String>,
    /// Remote path of an upload mapped to the SHA-256 of what it put there.
    pub(crate) installed: HashMap<String, String>,
    pub(crate) logs: HashMap<String, String>,
    pub(crate) sets: HashMap<String, SimSet>,
    pub(crate) downloads_started: u32,
    /// Sweep sessions on this pod that already failed under `BenchKnobs::sweep_failures`.
    pub(crate) sweep_failures_used: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct SimSession {
    pub(crate) finishes_at: Tick,
    pub(crate) exit_code: i32,
    pub(crate) stopped: bool,
    /// The result sets the session finishes, each at its own tick.
    pub(crate) produces: Vec<(String, Tick)>,
    /// Where the session's output goes on the pod, and what it ends with.
    pub(crate) log_path: Option<String>,
    pub(crate) final_log: String,
    pub(crate) finalized: bool,
    /// A download session that leaves its model's directory behind.
    pub(crate) creates_dir: Option<String>,
    /// When the session started.
    pub(crate) started_at: Tick,
}

/// One simulated pod inside [`SimWorld`].
#[derive(Debug, Clone)]
pub(crate) struct SimPod {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) status: SimPodStatus,
    pub(crate) image: String,
    pub(crate) gpu_id: String,
    pub(crate) gpu_count: u32,
    pub(crate) cloud: String,
    pub(crate) disk_gb: u32,
    pub(crate) ports: Vec<String>,
    pub(crate) env: HashMap<String, String>,
    pub(crate) data_center_id: String,
    pub(crate) cuda_version: String,
    pub(crate) cost_per_hr: f64,
    pub(crate) created_at: Timestamp,
    pub(crate) created_tick: Tick,
    pub(crate) running_at_tick: Tick,
    pub(crate) started_at: Option<Timestamp>,
    pub(crate) ssh_publish_tick: Option<Tick>,
    pub(crate) visible_after_tick: Tick,
    pub(crate) ssh_host: String,
    pub(crate) ssh_port: u16,
    /// Pod-side dead-man deadline (`POOT_DEADLINE_UNIX` or `/run/poot/deadline`).
    pub(crate) deadline_unix: Option<i64>,
    /// Immutable pod-side hard cap (`POOT_MAX_AGE_UNIX`).
    pub(crate) max_age_unix: Option<i64>,
    pub(crate) deleted_at: Option<Timestamp>,
    pub(crate) deleted_by: Option<DeleteCause>,
    /// Total `DELETE /v2/pods/{id}` requests received for this pod.
    pub(crate) delete_requests: u32,
    pub(crate) ghost_after_reads: Option<u32>,
    pub(crate) get_reads: u32,
    pub(crate) is_ghost: bool,
    /// Whether this pod bills this database's account balance. Owned pods always do; a seeded foreign peer does
    /// only when its scenario says it shares this account (design 9.5 row i), so an invariant-3 row can seed a
    /// peer without also turning its drain into an outside-spend case.
    pub(crate) bills_balance: bool,
    /// Independent billing ledger accumulators (USD).
    pub(crate) compute_billed_usd: f64,
    pub(crate) disk_billed_usd: f64,
    pub(crate) compute_billed_ms: u64,
    pub(crate) last_billed_at: Timestamp,
    /// Simulated pod shell state.
    pub(crate) gpu_healthy: bool,
    pub(crate) vram_free_pct: f64,
    pub(crate) disk_free_gb: u64,
    pub(crate) uplink_mbps: f64,
    pub(crate) hardware: Hardware,
    pub(crate) cached_uploads: HashMap<String, u64>,
    pub(crate) sessions: HashMap<String, SimSession>,
    pub(crate) completed_sets: Vec<String>,
    pub(crate) exec_duration: Duration,
    pub(crate) sweep_duration: Duration,
    pub(crate) exec_exit_code: i32,
    pub(crate) exec_stdout: String,
    pub(crate) has_network_volume: bool,
    pub(crate) bench: SimBench,
}

impl SimPod {
    /// Effective pod-side self-deletion deadline: `min(deadline_unix, max_age_unix)`.
    pub(crate) fn effective_deadline_unix(&self) -> Option<i64> {
        match (self.deadline_unix, self.max_age_unix) {
            (Some(d), Some(m)) => Some(d.min(m)),
            (Some(d), None) => Some(d),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        }
    }

    pub(crate) fn is_live_for_list(&self, now_tick: Tick) -> bool {
        !self.is_ghost
            && self.status != SimPodStatus::Terminated
            && now_tick >= self.visible_after_tick
    }

    /// Serialize this pod to a 100% OpenAPI-v2-conformant `Pod` JSON object.
    ///
    /// `include_ssh_direct` is true ONLY for `GET /v2/pods/{id}` (design 9.3: list entries carry no `ssh.direct`).
    pub(crate) fn to_v2_json(&self, now_tick: Tick, include_ssh_direct: bool) -> Value {
        let direct = if include_ssh_direct
            && self.status == SimPodStatus::Running
            && self
                .ssh_publish_tick
                .is_some_and(|publish_at| now_tick >= publish_at)
        {
            json!({
                "host": self.ssh_host,
                "port": self.ssh_port,
                "username": "root",
                "command": format!("ssh -p {} root@{}", self.ssh_port, self.ssh_host),
            })
        } else {
            Value::Null
        };
        let proxy = if self.status == SimPodStatus::Running {
            json!({
                "host": "ssh.runpod.io",
                "port": 22,
                "username": format!("{}-sim", self.id),
                "command": format!("ssh {}-sim@ssh.runpod.io", self.id),
            })
        } else {
            Value::Null
        };
        let runtime = if self.status == SimPodStatus::Running {
            let uptime_s = now_tick
                .saturating_duration_since(self.running_at_tick)
                .as_secs();
            json!({
                "uptime": uptime_s,
                "ports": [{
                    "private": 22,
                    "public": if direct.is_null() { Value::Null } else { json!(self.ssh_port) },
                    "type": "tcp",
                    "ip": if direct.is_null() { Value::Null } else { json!(self.ssh_host) },
                }]
            })
        } else {
            Value::Null
        };
        let actions: Vec<&str> = match self.status {
            SimPodStatus::Running => vec!["stop", "restart", "terminate"],
            SimPodStatus::Exited => vec!["start", "terminate"],
            SimPodStatus::Terminated => vec![],
            _ => vec!["terminate"],
        };
        json!({
            "id": self.id,
            "name": self.name,
            "status": self.status.as_str(),
            "actions": actions,
            "image": self.image,
            "args": "",
            "disk": self.disk_gb,
            "mounts": {},
            "ports": self.ports,
            "env": self.env,
            "registry": Value::Null,
            "cloud": self.cloud,
            "dataCenterId": self.data_center_id,
            "cudaVersion": self.cuda_version,
            "ssh": {
                "proxy": proxy,
                "direct": direct,
            },
            "template": Value::Null,
            "cost": self.cost_per_hr,
            "locked": false,
            "runtime": runtime,
            "createdAt": self.created_at.iso(),
            "startedAt": self.started_at.map(Timestamp::iso),
            "globalNetworking": {
                "enabled": false,
            },
            "gpu": {
                "id": self.gpu_id,
                "count": self.gpu_count,
                "vcpuCount": 8.0,
                "memory": 32.0,
            }
        })
    }
}

/// One result row as a simulated sweep writes it (`ok` measures, `error` carries a reason).
fn sim_row(status: &str, reason: Option<&str>) -> String {
    json!({
        "framework": "poot",
        "backend": "ptx",
        "scenario": "decode-curve",
        "model": "sim",
        "status": status,
        "reason": reason,
    })
    .to_string()
}

/// Provider & world fault events supported by `SimWorld` (design 9.4).
#[derive(Debug, Clone)]
pub(crate) enum WorldFault {
    HttpStatus {
        at_secs: u64,
        method: String,
        path_prefix: String,
        status: u16,
        remaining: u32,
        detail: String,
    },
    RetryAfter {
        at_secs: u64,
        seconds: u64,
        remaining: u32,
    },
    Create500ButCreated {
        at_secs: u64,
        listing_lag_secs: u64,
        remaining: u32,
    },
    ListFailsFor {
        at_secs: u64,
        duration_secs: u64,
        applied: bool,
    },
    DeleteRefusedFor {
        at_secs: u64,
        duration_secs: u64,
        applied: bool,
    },
    ExternalStop {
        at_secs: u64,
        pod_index: usize,
        applied: bool,
    },
    ExternalDelete {
        at_secs: u64,
        pod_index: usize,
        applied: bool,
    },
    BalanceZero {
        at_secs: u64,
        applied: bool,
    },
    KeyLost {
        at_secs: u64,
        applied: bool,
    },
    SecondScheduler {
        at_secs: u64,
        liveness: String,
        applied: bool,
    },
    CapacityDrought {
        at_secs: u64,
        duration_secs: u64,
        gpu_type: Option<String>,
        cloud: Option<String>,
    },
    GhostPod {
        at_secs: u64,
        pod_index: usize,
        after_reads: u32,
        applied: bool,
    },
    /// Uploads neither progress nor fail until `at_secs + duration_secs` (scenario z): the transfer runs
    /// into its own operation deadline.
    UploadBlocked {
        at_secs: u64,
        duration_secs: u64,
        applied: bool,
    },
    /// This machine fails while a bench attempt polls its sweep during `[at_secs, at_secs + duration_secs)`
    /// (stage 4 LocalFault hold): `PodOp::SessionStatus` answers `PodError::Local`, the classification a
    /// local parse/permission failure takes in production.
    LocalFault {
        at_secs: u64,
        duration_secs: u64,
        applied: bool,
    },
}

/// Mutable state inside [`SimWorld`].
pub(crate) struct WorldState {
    pub(crate) balance_usd: f64,
    pub(crate) billing_mode: String,
    pub(crate) spend_rate_limit: Option<f64>,
    pub(crate) outside_spend_rate: f64,
    pub(crate) disk_usd_per_gb_hr: f64,
    pub(crate) catalog: Vec<SimGpuOffer>,
    pub(crate) default_profile: SimPodProfile,
    /// Per-create profile overrides (FIFO queue; falls back to `default_profile`).
    pub(crate) next_pod_profiles: Vec<SimPodProfile>,
    pub(crate) pods: Vec<SimPod>,
    pub(crate) faults: Vec<WorldFault>,
    pub(crate) list_page_size: usize,
    pub(crate) contract_violations: Vec<String>,
    pub(crate) create_bodies: Vec<Value>,
    pub(crate) key_lost: bool,
    pub(crate) list_fails_until: Option<Tick>,
    pub(crate) delete_refused_until: Option<Tick>,
    /// While the tick is before this, uploads neither progress nor fail (scenario z).
    pub(crate) upload_blocked_until: Option<Tick>,
    /// While the tick is before this, `PodOp::SessionStatus` fails locally on bench sessions (LocalFault).
    pub(crate) local_fault_until: Option<Tick>,
    pub(crate) second_scheduler_liveness: Option<String>,
    pub(crate) next_pod_seq: u64,
}

/// Shared simulated world driving both the in-process Mock v2 HTTP service and `SimShell`.
pub(crate) struct SimWorld {
    clock: SimClock,
    rng: Mutex<SimRng>,
    state: Arc<Mutex<WorldState>>,
}

impl SimWorld {
    pub(crate) fn new(seed: u64, balance_usd: f64) -> Arc<Self> {
        let clock = SimClock::new(DEFAULT_START_UNIX, seed);
        let state = Arc::new(Mutex::new(WorldState {
            balance_usd,
            billing_mode: "PREPAID".to_string(),
            spend_rate_limit: Some(80.0),
            outside_spend_rate: 0.0,
            disk_usd_per_gb_hr: DEFAULT_DISK_USD_PER_GB_HR,
            catalog: vec![SimGpuOffer::rtx3090()],
            default_profile: SimPodProfile::default(),
            next_pod_profiles: Vec::new(),
            pods: Vec::new(),
            faults: Vec::new(),
            list_page_size: 2,
            contract_violations: Vec::new(),
            create_bodies: Vec::new(),
            key_lost: false,
            list_fails_until: None,
            delete_refused_until: None,
            upload_blocked_until: None,
            local_fault_until: None,
            second_scheduler_liveness: None,
            next_pod_seq: 0,
        }));
        let hook_state = Arc::clone(&state);
        clock.on_advance(move |tick, ts| {
            let mut st = hook_state.lock().unwrap();
            st.advance_to(tick, ts);
        });
        Arc::new(Self {
            clock,
            rng: Mutex::new(SimRng::new(seed)),
            state,
        })
    }

    pub(crate) fn clock(&self) -> SimClock {
        self.clock.clone()
    }

    pub(crate) fn state(&self) -> std::sync::MutexGuard<'_, WorldState> {
        self.state.lock().unwrap()
    }

    pub(crate) fn next_random(&self, upper: u64) -> u64 {
        self.rng.lock().unwrap().gen_range(upper)
    }

    /// Whether background uploads are blocked at `now`: they neither progress nor fail (scenario z).
    pub(crate) fn upload_blocked(&self, now: Tick) -> bool {
        self.state
            .lock()
            .unwrap()
            .upload_blocked_until
            .is_some_and(|until| now < until)
    }

    /// Whether this machine is failing locally at `now` (the `PodError::Local` window of stage 4's
    /// LocalFault hold).
    pub(crate) fn local_fault_active(&self, now: Tick) -> bool {
        self.state
            .lock()
            .unwrap()
            .local_fault_until
            .is_some_and(|until| now < until)
    }

    /// Synchronize world state (billing, pod lifecycle, fault triggers, dead-man deadlines) to current clock.
    pub(crate) fn sync(&self) {
        let tick = self.clock.monotonic();
        let now = self.clock.now();
        self.state.lock().unwrap().advance_to(tick, now);
    }

    /// Register a fault event and schedule its virtual wakeup tick on `SimClock`.
    pub(crate) fn add_fault(&self, fault: WorldFault) {
        let at_secs = match &fault {
            WorldFault::HttpStatus { at_secs, .. }
            | WorldFault::RetryAfter { at_secs, .. }
            | WorldFault::Create500ButCreated { at_secs, .. }
            | WorldFault::ListFailsFor { at_secs, .. }
            | WorldFault::DeleteRefusedFor { at_secs, .. }
            | WorldFault::ExternalStop { at_secs, .. }
            | WorldFault::ExternalDelete { at_secs, .. }
            | WorldFault::BalanceZero { at_secs, .. }
            | WorldFault::KeyLost { at_secs, .. }
            | WorldFault::SecondScheduler { at_secs, .. }
            | WorldFault::CapacityDrought { at_secs, .. }
            | WorldFault::GhostPod { at_secs, .. }
            | WorldFault::UploadBlocked { at_secs, .. }
            | WorldFault::LocalFault { at_secs, .. } => *at_secs,
        };
        if at_secs > 0 {
            self.clock.schedule_event(Tick::from_secs(at_secs));
        }
        self.state.lock().unwrap().faults.push(fault);
    }

    /// Seed a pre-existing foreign pod (belonging to another DB / user, design 9.5 row i) to verify invariant 3.
    /// `bills_balance` chooses whether its spend lands on this database's account balance: a live peer on the
    /// same account bills it, while the invariant-3 rows leave it off unless they are also exercising the drain
    /// reconcile's outside-spend case.
    pub(crate) fn seed_foreign_pod(&self, id: &str, name: &str, bills_balance: bool) {
        let now = self.clock.now();
        let tick = self.clock.monotonic();
        let mut st = self.state.lock().unwrap();
        st.pods.push(SimPod {
            id: id.to_string(),
            name: name.to_string(),
            status: SimPodStatus::Running,
            image: "ghcr.io/other/pod:latest".to_string(),
            gpu_id: "NVIDIA GeForce RTX 3090".to_string(),
            gpu_count: 1,
            cloud: "COMMUNITY".to_string(),
            disk_gb: 40,
            ports: vec!["22/tcp".to_string()],
            env: HashMap::new(),
            data_center_id: "EU-RO-1".to_string(),
            cuda_version: "12.8".to_string(),
            cost_per_hr: 0.22,
            created_at: now,
            created_tick: tick,
            running_at_tick: tick,
            started_at: Some(now),
            ssh_publish_tick: Some(tick),
            visible_after_tick: tick,
            ssh_host: "203.0.113.99".to_string(),
            ssh_port: 40099,
            deadline_unix: None,
            max_age_unix: None,
            deleted_at: None,
            deleted_by: None,
            delete_requests: 0,
            ghost_after_reads: None,
            get_reads: 0,
            is_ghost: false,
            bills_balance,
            compute_billed_usd: 0.0,
            disk_billed_usd: 0.0,
            compute_billed_ms: 0,
            last_billed_at: now,
            gpu_healthy: true,
            vram_free_pct: 99.0,
            disk_free_gb: 100,
            uplink_mbps: 10.0,
            hardware: SimPodProfile::default().hardware,
            cached_uploads: HashMap::new(),
            sessions: HashMap::new(),
            completed_sets: Vec::new(),
            exec_duration: Duration::from_secs(1),
            sweep_duration: Duration::from_secs(60),
            exec_exit_code: 0,
            exec_stdout: String::new(),
            has_network_volume: false,
            bench: SimBench::default(),
        });
    }

    /// Independent mock ledger breakdown `(compute_usd, disk_usd)` across all pods matching `owner`.
    pub(crate) fn independent_ledger_breakdown(
        &self,
        owner: &crate::db::PodOwnerPrefix,
    ) -> (f64, f64) {
        self.sync();
        let st = self.state.lock().unwrap();
        let mut compute = 0.0_f64;
        let mut disk = 0.0_f64;
        for p in st.pods.iter().filter(|p| owner.owns(&p.name)) {
            compute += p.compute_billed_usd;
            disk += p.disk_billed_usd;
        }
        (compute, disk)
    }

    /// Independent mock ledger total across all pods matching `owner` (compute + container disk).
    pub(crate) fn independent_ledger_usd(&self, owner: &crate::db::PodOwnerPrefix) -> f64 {
        let (compute, disk) = self.independent_ledger_breakdown(owner);
        compute + disk
    }
}

impl WorldState {
    /// Advance billing, fault events, pod lifecycle transitions, and pod-side dead-man deadlines to `(tick, now)`.
    pub(crate) fn advance_to(&mut self, tick: Tick, now: Timestamp) {
        self.accrue_billing(now);
        self.apply_faults(tick, now);
        self.advance_pods(tick, now);
    }

    fn accrue_billing(&mut self, now: Timestamp) {
        let mut total_delta = 0.0_f64;
        for pod in &mut self.pods {
            if !pod.bills_balance {
                continue;
            }
            let effective_end = pod.deleted_at.map_or(now, |d| d.min(now));
            if effective_end <= pod.last_billed_at {
                continue;
            }
            let delta_secs = (effective_end.as_secs() - pod.last_billed_at.as_secs()).max(0) as u64;
            let dt_hrs = delta_secs as f64 / 3600.0;
            let compute = match pod.status {
                SimPodStatus::Provisioning | SimPodStatus::Starting | SimPodStatus::Running => {
                    pod.compute_billed_ms = pod
                        .compute_billed_ms
                        .saturating_add(delta_secs.saturating_mul(1000));
                    pod.cost_per_hr * dt_hrs
                }
                SimPodStatus::Exited | SimPodStatus::Terminated => 0.0,
            };
            // Disk bills while the pod exists, INCLUDING while EXITED (design 5.5, 9.3).
            let disk = if pod.status != SimPodStatus::Terminated {
                f64::from(pod.disk_gb) * self.disk_usd_per_gb_hr * dt_hrs
            } else {
                0.0
            };
            pod.compute_billed_usd += compute;
            pod.disk_billed_usd += disk;
            pod.last_billed_at = effective_end;
            total_delta += compute + disk;
        }
        if self.billing_mode == "PREPAID" {
            self.balance_usd = (self.balance_usd - total_delta).max(0.0);
            if self.balance_usd <= 0.0 {
                self.enforce_zero_balance(now);
            }
        }
    }

    fn enforce_zero_balance(&mut self, now: Timestamp) {
        for pod in &mut self.pods {
            if pod.status == SimPodStatus::Terminated || !pod.bills_balance {
                continue;
            }
            if pod.has_network_volume {
                pod.status = SimPodStatus::Exited;
            } else {
                pod.status = SimPodStatus::Terminated;
                pod.deleted_at = Some(now);
                pod.deleted_by = Some(DeleteCause::BalanceZero);
            }
        }
    }

    fn apply_faults(&mut self, tick: Tick, now: Timestamp) {
        let now_secs = tick.as_secs();
        let mut trigger_zero = false;
        let mut ext_stops = Vec::new();
        let mut ext_deletes = Vec::new();
        let mut ghosts = Vec::new();

        for fault in &mut self.faults {
            match fault {
                WorldFault::ListFailsFor {
                    at_secs,
                    duration_secs,
                    applied,
                } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    let until = Tick::from_secs(at_secs.saturating_add(*duration_secs));
                    self.list_fails_until = Some(
                        self.list_fails_until
                            .map_or(until, |existing| existing.max(until)),
                    );
                }
                WorldFault::DeleteRefusedFor {
                    at_secs,
                    duration_secs,
                    applied,
                } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    let until = Tick::from_secs(at_secs.saturating_add(*duration_secs));
                    self.delete_refused_until = Some(
                        self.delete_refused_until
                            .map_or(until, |existing| existing.max(until)),
                    );
                }
                WorldFault::ExternalStop {
                    at_secs,
                    pod_index,
                    applied,
                } if !*applied && now_secs >= *at_secs && *pod_index < self.pods.len() => {
                    *applied = true;
                    ext_stops.push(*pod_index);
                }
                WorldFault::ExternalDelete {
                    at_secs,
                    pod_index,
                    applied,
                } if !*applied && now_secs >= *at_secs && *pod_index < self.pods.len() => {
                    *applied = true;
                    ext_deletes.push(*pod_index);
                }
                WorldFault::BalanceZero { at_secs, applied }
                    if !*applied && now_secs >= *at_secs =>
                {
                    *applied = true;
                    self.balance_usd = 0.0;
                    trigger_zero = true;
                }
                WorldFault::KeyLost { at_secs, applied } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    self.key_lost = true;
                }
                WorldFault::SecondScheduler {
                    at_secs,
                    liveness,
                    applied,
                } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    self.second_scheduler_liveness = Some(liveness.clone());
                }
                WorldFault::GhostPod {
                    at_secs,
                    pod_index,
                    after_reads,
                    applied,
                } if !*applied && now_secs >= *at_secs && *pod_index < self.pods.len() => {
                    *applied = true;
                    ghosts.push((*pod_index, *after_reads));
                }
                WorldFault::UploadBlocked {
                    at_secs,
                    duration_secs,
                    applied,
                } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    let until = Tick::from_secs(at_secs.saturating_add(*duration_secs));
                    self.upload_blocked_until = Some(
                        self.upload_blocked_until
                            .map_or(until, |existing| existing.max(until)),
                    );
                }
                WorldFault::LocalFault {
                    at_secs,
                    duration_secs,
                    applied,
                } if !*applied && now_secs >= *at_secs => {
                    *applied = true;
                    let until = Tick::from_secs(at_secs.saturating_add(*duration_secs));
                    self.local_fault_until = Some(
                        self.local_fault_until
                            .map_or(until, |existing| existing.max(until)),
                    );
                }
                _ => {}
            }
        }

        for idx in ext_stops {
            if let Some(pod) = self.pods.get_mut(idx)
                && pod.status != SimPodStatus::Terminated
            {
                pod.status = SimPodStatus::Exited;
            }
        }
        for idx in ext_deletes {
            if let Some(pod) = self.pods.get_mut(idx)
                && pod.status != SimPodStatus::Terminated
            {
                pod.status = SimPodStatus::Terminated;
                pod.deleted_at = Some(now);
                pod.deleted_by = Some(DeleteCause::ExternalDelete);
            }
        }
        for (idx, after_reads) in ghosts {
            if let Some(pod) = self.pods.get_mut(idx) {
                pod.ghost_after_reads = Some(after_reads);
                if after_reads == 0 {
                    pod.is_ghost = true;
                    pod.status = SimPodStatus::Terminated;
                    pod.deleted_at = Some(now);
                    pod.deleted_by = Some(DeleteCause::Ghost);
                }
            }
        }
        if trigger_zero {
            self.enforce_zero_balance(now);
        }
    }

    fn advance_pods(&mut self, tick: Tick, now: Timestamp) {
        for pod in &mut self.pods {
            if pod.status == SimPodStatus::Terminated {
                continue;
            }
            // Enforce pod-side dead-man deadline (`min(deadline_unix, max_age_unix)`).
            if let Some(limit) = pod.effective_deadline_unix()
                && now.as_secs() >= limit
            {
                pod.status = SimPodStatus::Terminated;
                pod.deleted_at = Some(now);
                pod.deleted_by = Some(DeleteCause::PodDeadline);
                continue;
            }
            // A stopped pod runs no detached session (design 6.2: `EXITED` is a fault, not a wait):
            // whatever was still `exec-`/`bench-`-ing died with the stop, so no unleased session can be
            // left "running" on it (scenario u keeps such a pod listed while its DELETE is refused).
            if pod.status == SimPodStatus::Exited {
                for session in pod.sessions.values_mut() {
                    session.stopped = true;
                }
            }
            if matches!(
                pod.status,
                SimPodStatus::Provisioning | SimPodStatus::Starting
            ) {
                if tick >= pod.running_at_tick {
                    pod.status = SimPodStatus::Running;
                    if pod.started_at.is_none() {
                        pod.started_at = Some(now);
                    }
                } else if tick > pod.created_tick {
                    pod.status = SimPodStatus::Starting;
                }
            }
            // The GPU of a pod that is set to die stops working at its time.
            let created = pod.created_tick;
            if pod.gpu_healthy
                && pod
                    .bench
                    .knobs
                    .gpu_dies_after_secs
                    .is_some_and(|secs| tick >= created.saturating_add(Duration::from_secs(secs)))
            {
                pod.gpu_healthy = false;
            }
            // Detached sessions finish their sets as time passes; a stopped one finishes no more.
            let hardware = pod.hardware.clone();
            let dead = !pod.gpu_healthy;
            let error_reason = pod.bench.knobs.set_error_reason.clone();
            for session in pod.sessions.values_mut() {
                if session.stopped {
                    continue;
                }
                for (set, at) in &session.produces {
                    if tick >= *at && !pod.completed_sets.contains(set) {
                        pod.completed_sets.push(set.clone());
                        let rows = if dead {
                            vec![sim_row(
                                "error",
                                Some("CUDA_ERROR_NO_DEVICE: cuInit failed"),
                            )]
                        } else if let Some(reason) = &error_reason {
                            vec![sim_row("error", Some(reason))]
                        } else {
                            vec![sim_row("ok", None)]
                        };
                        pod.bench.sets.insert(
                            set.clone(),
                            SimSet {
                                env: hardware.clone(),
                                rows,
                            },
                        );
                    }
                }
                if tick >= session.finishes_at && !session.finalized {
                    session.finalized = true;
                    if let Some(path) = &session.log_path {
                        let log = pod.bench.logs.entry(path.clone()).or_default();
                        log.push_str(&session.final_log);
                    }
                    if let Some(dir) = &session.creates_dir {
                        pod.bench.model_dirs.insert(dir.clone());
                    }
                }
            }
        }
    }

    /// Current live hourly spend rate across all non-terminated pods plus outside spend.
    pub(crate) fn current_spend_rate(&self) -> f64 {
        let pod_rate: f64 = self
            .pods
            .iter()
            .filter(|p| p.status != SimPodStatus::Terminated)
            .map(|p| {
                let compute = match p.status {
                    SimPodStatus::Provisioning | SimPodStatus::Starting | SimPodStatus::Running => {
                        p.cost_per_hr
                    }
                    _ => 0.0,
                };
                compute + f64::from(p.disk_gb) * self.disk_usd_per_gb_hr
            })
            .sum();
        pod_rate + self.outside_spend_rate
    }

    /// Check whether a capacity drought currently blocks `(gpu_id, cloud)` at `now_secs`.
    pub(crate) fn in_capacity_drought(&self, now_secs: u64, gpu_id: &str, cloud: &str) -> bool {
        self.faults.iter().any(|f| {
            matches!(
                f,
                WorldFault::CapacityDrought {
                    at_secs,
                    duration_secs,
                    gpu_type,
                    cloud: fcloud,
                } if now_secs >= *at_secs
                    && now_secs < at_secs.saturating_add(*duration_secs)
                    && gpu_type.as_deref().is_none_or(|g| g == gpu_id)
                    && fcloud.as_deref().is_none_or(|c| c == cloud)
            )
        })
    }

    /// OpenAPI-valid `GET /v2/catalog/gpus` response body.
    pub(crate) fn catalog_json(&self) -> Value {
        let gpus: Vec<Value> = self
            .catalog
            .iter()
            .map(|g| {
                json!({
                    "id": g.id,
                    "name": g.name,
                    "pool": "NVIDIA",
                    "manufacturer": if g.id.starts_with("AMD") { "AMD" } else { "NVIDIA" },
                    "memory": g.memory_gb,
                    "secure": g.secure,
                    "community": g.community,
                    "price": {
                        "secure": g.secure_price,
                        "community": g.community_price,
                    },
                    "maxCount": {
                        "secure": 8,
                        "community": 8,
                    }
                })
            })
            .collect();
        json!({ "gpus": gpus })
    }

    /// OpenAPI-valid `GET /v2/billing/balance` response body.
    pub(crate) fn balance_json(&self) -> Value {
        json!({
            "balanceAmount": self.balance_usd,
            "billingMode": self.billing_mode,
        })
    }

    /// OpenAPI-valid `GET /v2/account/limits` response body.
    pub(crate) fn limits_json(&self) -> Value {
        json!({
            "spendRate": {
                "current": self.current_spend_rate(),
                "limit": self.spend_rate_limit,
            },
            "serverlessWorkers": {
                "limit": 10,
            }
        })
    }

    /// OpenAPI-valid `GET /v2/billing/pods` response body computed from the mock's own pod table.
    pub(crate) fn pod_billing_json(
        &self,
        now: Timestamp,
        filter_pod_id: Option<&str>,
        filter_gpu_type: Option<&str>,
        bucket_size: &str,
    ) -> Value {
        let mut records = Vec::new();
        let mut total_gpu = 0.0_f64;
        let mut total_disk = 0.0_f64;
        let mut unique_pods = HashSet::new();

        for pod in &self.pods {
            if filter_pod_id.is_some_and(|id| pod.id != id) {
                continue;
            }
            if filter_gpu_type.is_some_and(|g| pod.gpu_id != g) {
                continue;
            }
            unique_pods.insert(pod.id.as_str());
            let end_ts = pod.deleted_at.unwrap_or(now);
            let total = pod.compute_billed_usd + pod.disk_billed_usd;
            total_gpu += pod.compute_billed_usd;
            total_disk += pod.disk_billed_usd;
            records.push(json!({
                "startTime": pod.created_at.iso(),
                "endTime": end_ts.iso(),
                "podId": pod.id,
                "timeBilledMs": pod.compute_billed_ms,
                "diskSpaceBilledGb": pod.disk_gb,
                "totalAmount": total,
                "gpuAmount": pod.compute_billed_usd,
                "cpuAmount": 0.0,
                "diskAmount": pod.disk_billed_usd,
            }));
        }

        let earliest = self.pods.iter().map(|p| p.created_at).min().unwrap_or(now);
        json!({
            "records": records,
            "metadata": {
                "query": {
                    "startTime": earliest.iso(),
                    "endTime": now.iso(),
                    "bucketSize": bucket_size,
                    "podId": filter_pod_id,
                    "gpuTypeId": filter_gpu_type,
                },
                "recordCount": records.len(),
                "uniquePodCount": unique_pods.len(),
                "totals": {
                    "totalAmount": total_gpu + total_disk,
                    "gpuAmount": total_gpu,
                    "cpuAmount": 0.0,
                    "diskAmount": total_disk,
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforce_zero_balance_stops_volume_pods_and_terminates_ephemeral_pods() {
        let world = SimWorld::new(7, 10.0);
        // These two stand in for this account's pods (their names carry the state prefix), so they bill this
        // balance.
        world.seed_foreign_pod("pod-ephemeral", "poot-orch-test-i1", true);
        world.seed_foreign_pod("pod-volume", "poot-orch-test-i2", true);
        {
            let mut st = world.state();
            st.pods[0].has_network_volume = false;
            st.pods[1].has_network_volume = true;
        }
        world.add_fault(WorldFault::BalanceZero {
            at_secs: 60,
            applied: false,
        });

        let clock = world.clock();
        clock.advance(Duration::from_secs(60));
        world.sync();

        let tick_at_zero = clock.monotonic();
        let (eph_disk_at_zero, vol_compute_at_zero, vol_disk_at_zero, rate_at_zero) = {
            let st = world.state();
            let eph = &st.pods[0];
            let vol = &st.pods[1];
            assert_eq!(eph.status, SimPodStatus::Terminated);
            assert_eq!(eph.deleted_by, Some(DeleteCause::BalanceZero));
            assert_eq!(eph.deleted_at, Some(clock.now()));
            assert!(
                !eph.is_live_for_list(tick_at_zero),
                "terminated ephemeral pod must not appear in GET /v2/pods"
            );

            assert_eq!(vol.status, SimPodStatus::Exited);
            assert_eq!(vol.deleted_by, None);
            assert_eq!(vol.deleted_at, None);
            assert!(
                vol.is_live_for_list(tick_at_zero),
                "exited network-volume pod must remain listed"
            );

            // Spend rate should include ONLY the exited network-volume pod's disk rate, not the terminated pod.
            let expected_rate = f64::from(vol.disk_gb) * st.disk_usd_per_gb_hr;
            assert!(
                (st.current_spend_rate() - expected_rate).abs() < 1e-12,
                "spend rate {} != expected disk-only rate {expected_rate}",
                st.current_spend_rate()
            );
            (
                eph.disk_billed_usd,
                vol.compute_billed_usd,
                vol.disk_billed_usd,
                st.current_spend_rate(),
            )
        };
        assert!(rate_at_zero > 0.0);

        // Advance another 600s: ephemeral pod bills nothing further; volume pod bills disk only (no compute).
        clock.advance(Duration::from_secs(600));
        world.sync();
        let st = world.state();
        assert_eq!(st.pods[0].status, SimPodStatus::Terminated);
        assert!(
            (st.pods[0].disk_billed_usd - eph_disk_at_zero).abs() < 1e-12,
            "terminated pod must not accrue disk spend"
        );
        assert!(
            (st.pods[1].compute_billed_usd - vol_compute_at_zero).abs() < 1e-12,
            "exited pod must not accrue compute spend"
        );
        assert!(
            st.pods[1].disk_billed_usd > vol_disk_at_zero,
            "exited pod with network volume must keep accruing container disk spend"
        );
    }
}
