//! Pure decision function `decide(&WorldSnapshot, &SchedulerPolicy, now) -> Vec<Action>` (design 4.1-4.5, 5).
//!
//! Zero I/O, zero database handles, zero wall-clock reads: every pool policy rule lives here and is unit-testable
//! directly on in-memory snapshots.

use std::collections::{HashMap, HashSet};

use crate::clock::{LISTING_GRACE_SECS, Timestamp};
use crate::db::attempts::FailureCause;
use crate::db::{
    BackoffRow, GpuClassConfig, Halt, JobKind, JobState, Lease, OpenIntent, PodStop, PoolJob,
    PoolOperation, PoolPod, PoolPodState,
};
use crate::runpod::PodStatus;

/// Default per-class idle TTL for the first scope (design 5.3, owner Q3: 15 minutes).
pub(crate) const DEFAULT_IDLE_TTL_SECS: i64 = 15 * 60;

/// Default maximum pod age cap (design 4.5, owner Q3: 12 hours).
pub(crate) const DEFAULT_MAX_AGE_SECS: i64 = 12 * 3600;

/// Boot deadline floor (design 4.1 / 7: 15 minutes).
pub(crate) const MIN_BOOT_DEADLINE_SECS: i64 = 15 * 60;

/// Boot deadline cap (design 4.1 / 7: 60 minutes).
pub(crate) const MAX_BOOT_DEADLINE_SECS: i64 = 60 * 60;

/// Margin on top of boot and idle deadlines written to `/run/poot/deadline` (design 4.5: 5 minutes).
pub(crate) const STATE_DEADLINE_MARGIN_SECS: i64 = 5 * 60;

/// Margin on top of `exec`/`bench` lease job budget written to `/run/poot/deadline` (design 4.5: 15 minutes).
pub(crate) const LEASE_DEADLINE_MARGIN_SECS: i64 = 15 * 60;

/// Margin on top of `hold` lease expiry written to `/run/poot/deadline` (design 4.5: 5 minutes).
pub(crate) const HOLD_DEADLINE_MARGIN_SECS: i64 = 5 * 60;

/// Lease heartbeat interval for scheduler-owned leases (design 4.3: 60 s).
pub(crate) const LEASE_HEARTBEAT_INTERVAL_SECS: i64 = 60;

/// Lease expiry window from last heartbeat (design 4.3: 10 min). Distinct from pod deadline!
pub(crate) const LEASE_EXPIRY_WINDOW_SECS: i64 = 10 * 60;

/// Maximum SSH probe failures during `BOOTING` before classifying `BootFault` (design 6.3: 4 probes).
pub(crate) const MAX_BOOT_SSH_FAILS: u32 = 4;

/// How long pod list failures may persist before creates are blocked and an alarm is raised (design 6.1: 30 min).
pub(crate) const LIST_FAIL_BLOCK_SECS: i64 = 30 * 60;

/// How long a refused DELETE may persist before raising an alarm (design 4.1 / 6.1: 30 min).
pub(crate) const DELETE_REFUSED_ALARM_SECS: i64 = 30 * 60;

/// Gather window for `PodStop::AfterGather` halts (design 5.5, owner Q3: 10 min).
pub(crate) const HALT_GATHER_WINDOW_SECS: i64 = 10 * 60;

/// Minimum free VRAM percentage required by pre-lease and post-release probes (design 4.1: within 5% of total).
pub(crate) const MIN_FREE_VRAM_PCT: f64 = 95.0;

/// Capacity backoff base, multiplier, and cap (design 6.3: 20 s x 1.5 to 5 min).
pub(crate) const BACKOFF_BASE_SECS: f64 = 20.0;
pub(crate) const BACKOFF_MAX_SECS: f64 = 300.0;

/// Compute the initial `BOOTING` pod-side deadline: `created + boot_deadline + 5 min`, capped at `max_age_at`
/// (design 4.5).
pub(crate) fn boot_pod_deadline(created_at: i64, boot_deadline_secs: i64, max_age_at: i64) -> i64 {
    let clamped_boot = boot_deadline_secs.clamp(MIN_BOOT_DEADLINE_SECS, MAX_BOOT_DEADLINE_SECS);
    (created_at + clamped_boot + STATE_DEADLINE_MARGIN_SECS).min(max_age_at)
}

/// Compute the `IDLE` pod-side deadline: `now + idle_ttl + 5 min`, capped at `max_age_at` (design 4.5).
pub(crate) fn idle_pod_deadline(now: i64, idle_ttl_secs: i64, max_age_at: i64) -> i64 {
    (now + idle_ttl_secs + STATE_DEADLINE_MARGIN_SECS).min(max_age_at)
}

/// Compute the `LEASED` pod-side deadline (design 4.5, SC-014):
/// - `exec` / `bench`: `grant + job_budget + 15 min`, capped at `max_age_at`
/// - `hold`: `grant + hold_duration + 5 min`, capped at `max_age_at`
pub(crate) fn lease_pod_deadline(
    granted_at: i64,
    kind: JobKind,
    budget_s: i64,
    max_age_at: i64,
) -> i64 {
    let margin = match kind {
        JobKind::Hold => HOLD_DEADLINE_MARGIN_SECS,
        JobKind::Exec | JobKind::Bench => LEASE_DEADLINE_MARGIN_SECS,
    };
    (granted_at + budget_s + margin).min(max_age_at)
}

/// Compute the initial DB lease expiry timestamp (design 4.3 — separate from the pod deadline!):
/// - `exec` / `bench`: `granted_at + 10 min` (renewed every 60 s by heartbeat)
/// - `hold`: `granted_at + hold_duration` (exact human-requested hold time, never reclaimed early)
pub(crate) fn initial_lease_expiry(granted_at: i64, kind: JobKind, budget_s: i64) -> i64 {
    match kind {
        JobKind::Hold => granted_at + budget_s,
        JobKind::Exec | JobKind::Bench => granted_at + LEASE_EXPIRY_WINDOW_SECS,
    }
}

/// Compute the next capacity backoff delay (seconds) for retry `pass` (0-indexed) with deterministic jitter
/// fraction `jitter_unit` in `[0.0, 1.0)` (up to +10% jitter, design 6.3).
pub(crate) fn capacity_backoff_secs(pass: u32, jitter_unit: f64) -> i64 {
    let exp = 1.5_f64.powi(pass.min(16) as i32);
    let base = (BACKOFF_BASE_SECS * exp).min(BACKOFF_MAX_SECS);
    let jitter = base * 0.10 * jitter_unit.clamp(0.0, 1.0);
    (base + jitter).round() as i64
}

/// Scheduler policy knobs (design 5).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SchedulerPolicy {
    pub(crate) gather_window_secs: i64,
    pub(crate) list_fail_block_secs: i64,
    pub(crate) delete_refused_alarm_secs: i64,
}

impl Default for SchedulerPolicy {
    fn default() -> Self {
        Self {
            gather_window_secs: HALT_GATHER_WINDOW_SECS,
            list_fail_block_secs: LIST_FAIL_BLOCK_SECS,
            delete_refused_alarm_secs: DELETE_REFUSED_ALARM_SECS,
        }
    }
}

/// Observed state of one pod from `GET /v2/pods` in the Observe phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObservedPod {
    pub(crate) status: PodStatus,
}

/// Complete immutable snapshot fed into [`decide`] (design 5 step 2).
#[derive(Debug, Clone)]
pub(crate) struct WorldSnapshot {
    pub(crate) halts: Vec<Halt>,
    pub(crate) open_intents: Vec<OpenIntent>,
    pub(crate) classes: HashMap<String, GpuClassConfig>,
    pub(crate) pods: Vec<PoolPod>,
    pub(crate) leases: Vec<Lease>,
    pub(crate) jobs: Vec<PoolJob>,
    pub(crate) operations: Vec<PoolOperation>,
    pub(crate) backoffs: HashMap<(String, String), BackoffRow>,
    /// Successful pod list observation keyed by pod id (`None` when the list failed this tick).
    pub(crate) observed_pods: Option<HashMap<String, ObservedPod>>,
    /// Timestamp when consecutive list failures started (`None` if latest list succeeded).
    pub(crate) list_failing_since: Option<Timestamp>,
}

/// Concrete actions produced by [`decide`] and executed by the Act phase (design 5 step 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Action {
    /// Emit an operational alarm log (e.g., list failing >= 30 min, delete refused >= 30 min, unknown PodStatus).
    Alarm { message: String },
    /// Cancel a queued job whose `--give-up-after-min` deadline has expired.
    CancelJobGiveUp { job_id: String, reason: String },
    /// A pod is no longer listed past `LISTING_GRACE_SECS` (or reported `TERMINATED`): mark gone and requeue any
    /// leased job (without sending a redundant DELETE).
    MarkPodGone {
        pod_id: String,
        cause: FailureCause,
        reason: String,
    },
    /// Transition pod to `TERMINATING` (revoking any lease and requeueing its job) and send `DELETE /v2/pods/{id}`.
    /// `cause` is the failure the pod's job (or the job it was rented for) records; `None` retires the pod by
    /// policy (halt, maximum age, idle TTL, price cap, shape change).
    TerminatePod {
        pod_id: String,
        cause: Option<FailureCause>,
        reason: String,
    },
    /// Retry `DELETE /v2/pods/{id}` on a pod already in `TERMINATING`.
    RetryDeletePod { pod_id: String },
    /// `GET /v2/pods/{id}` on a `BOOTING` pod observed `RUNNING` that has no SSH endpoint yet.
    FetchBootingEndpoint { pod_id: String },
    /// Probe a `BOOTING` pod whose SSH endpoint is known (`Ping`, `ProbeGpu`, `ProbeHealth`, `ProbeHardware`,
    /// `MeasureUplink`), write `IDLE` deadline, and transition `BOOTING -> IDLE`.
    ProbeBootingPod {
        pod_id: String,
        idle_deadline_at: i64,
    },
    /// Renew DB heartbeat (`heartbeat_at`, `expires_at = now + 10 min`) on an active scheduler-owned lease.
    HeartbeatLease {
        pod_id: String,
        token: i64,
        new_expires_at: i64,
    },
    /// Release a `hold` lease that reached its `--for` expiry or received `release`, re-probe pod, and return to `IDLE`.
    ReleaseHold {
        pod_id: String,
        job_id: String,
        token: i64,
        idle_deadline_at: i64,
        reason: String,
    },
    /// Release a leased `exec`/`bench` job that has already transitioned to a terminal state (e.g. `Cancelled`),
    /// stopping any remote tmux session, cancelling in-flight uploads, ending the lease, and returning the pod
    /// to `IDLE`.
    ReleaseCancelledJob {
        pod_id: String,
        job_id: String,
        token: i64,
        idle_deadline_at: i64,
        reason: String,
    },
    /// Advance a leased `exec` or `bench` job (`SETUP` uploads / `RUNNING` tmux session polling / completion & return to
    /// `IDLE`).
    AdvanceLeasedJob {
        pod_id: String,
        job_id: String,
        token: i64,
    },
    /// Reconcile an `IDLE` pod whose stored deadline exceeds `idle_pod_deadline` (for example after a crash
    /// between `admit_pool_deadline` and `grant_lease`), pulling `/run/poot/deadline` and `ledger.expires_at`
    /// back down to satisfy SC-014.
    ReconcileIdleDeadline {
        pod_id: String,
        idle_deadline_at: i64,
    },
    /// Probe an `IDLE` pod, admit spend, write the lease pod deadline, and grant a fenced lease to `job_id`.
    GrantLease {
        pod_id: String,
        job_id: String,
        pod_deadline_at: i64,
        lease_expires_at: i64,
    },
    /// Provision one new pod for `class_id` (pool of one: only when class has queued job, no live pod, no open
    /// intent, no halt, and backoff expired).
    CreatePod { class_id: String, job_id: String },
}

impl Action {
    /// A short name for the action's kind: what a crash boundary is called in the simulator.
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Alarm { .. } => "alarm",
            Self::CancelJobGiveUp { .. } => "cancel_give_up",
            Self::MarkPodGone { .. } => "mark_pod_gone",
            Self::TerminatePod { .. } => "terminate_pod",
            Self::RetryDeletePod { .. } => "retry_delete",
            Self::FetchBootingEndpoint { .. } => "fetch_endpoint",
            Self::ProbeBootingPod { .. } => "probe_booting",
            Self::HeartbeatLease { .. } => "heartbeat",
            Self::ReleaseHold { .. } => "release_hold",
            Self::ReleaseCancelledJob { .. } => "release_cancelled",
            Self::AdvanceLeasedJob { .. } => "advance_job",
            Self::ReconcileIdleDeadline { .. } => "reconcile_idle_deadline",
            Self::GrantLease { .. } => "grant_lease",
            Self::CreatePod { .. } => "create_pod",
        }
    }
}

/// Effective hourly price cap (USD/h) for `job` on `class`: the tighter of `class.max_price_per_hour`
/// and `job.max_price_per_hour`.
pub(crate) fn effective_job_price_cap(
    class: Option<&GpuClassConfig>,
    job: &PoolJob,
) -> Option<f64> {
    match (
        class.and_then(|c| c.max_price_per_hour),
        job.max_price_per_hour,
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Whether `pod`'s recorded hourly price satisfies `effective_job_price_cap(class, job)`.
/// When a price cap is set, a pod with an unknown (`None`) hourly price is refused rather than assumed free.
pub(crate) fn pod_fits_price_cap(
    pod: &PoolPod,
    class: Option<&GpuClassConfig>,
    job: &PoolJob,
) -> bool {
    match effective_job_price_cap(class, job) {
        None => true,
        Some(cap) => pod.cost_per_hr.is_some_and(|price| price <= cap + 1e-9),
    }
}

/// Score a queued job for serial assignment on an `IDLE` pod (design 5.1, owner Q6):
/// - `bench` jobs strictly preempt `exec` / `hold` jobs (owner Q6: exec takes the pod only when no bench job is queued).
/// - Within the same priority tier, longer remaining work goes first, breaking ties by oldest submission.
fn job_priority_key(job: &PoolJob) -> (u8, std::cmp::Reverse<i64>, i64, &str) {
    let tier = match job.kind {
        JobKind::Bench => 0,
        JobKind::Hold => 1,
        JobKind::Exec => 2,
    };
    (
        tier,
        std::cmp::Reverse(job.est_s),
        job.created_at,
        job.id.as_str(),
    )
}

/// Returns `true` when `pod` is an unleased (`Booting` or `Idle`) pod of `job.class_id` that is
/// actively booting within `pod.boot_deadline_at` or ready in `Idle` to be leased to `job` on this tick.
///
/// `--give-up-after-min` bounds how long a queued job waits *without* capacity (400s / backoff / no pod);
/// once a pod of the class has been provisioned and is actively pulling its image or ready in `Idle`,
/// cancelling the queued job before `boot_deadline_at` would discard a pod already rented for it. If that
/// pod fails boot/probe or hits `boot_deadline_at` past `give_up_at`, this returns `false` so the job
/// cancels immediately instead of retrying in backoff.
fn pod_viable_for_queued_job(
    pod: &PoolPod,
    job: &PoolJob,
    world: &WorldSnapshot,
    now_s: i64,
) -> bool {
    if !world.halts.is_empty() || pod.class_id != job.class_id {
        return false;
    }
    if !matches!(pod.state, PoolPodState::Booting | PoolPodState::Idle) {
        return false;
    }
    if now_s >= pod.max_age_at || now_s >= pod.deadline_at {
        return false;
    }
    let class_cfg = world.classes.get(&pod.class_id);
    if pod.shape_mismatch(class_cfg).is_some() || !pod_fits_price_cap(pod, class_cfg, job) {
        return false;
    }
    let mut unknown_status = false;
    if let Some(observed_map) = &world.observed_pods {
        match observed_map.get(&pod.id) {
            None => {
                if now_s - pod.created_at > LISTING_GRACE_SECS {
                    return false;
                }
            }
            Some(obs) => match obs.status {
                PodStatus::Terminated | PodStatus::Exited | PodStatus::Error => return false,
                PodStatus::Provisioning | PodStatus::Starting
                    if pod.state == PoolPodState::Idle =>
                {
                    return false;
                }
                PodStatus::Unknown => {
                    unknown_status = true;
                }
                PodStatus::Provisioning | PodStatus::Starting | PodStatus::Running => {}
            },
        }
    }
    match pod.state {
        PoolPodState::Booting => {
            now_s < pod.boot_deadline_at && pod.ssh_fail_count < MAX_BOOT_SSH_FAILS
        }
        PoolPodState::Idle => !unknown_status,
        PoolPodState::Leased | PoolPodState::Terminating | PoolPodState::Terminated => false,
    }
}

/// A pod that vanished or stopped: a boot fault while it booted (no job held it), `PodLost` once it was
/// probed (design 6.2).
fn lost_cause(state: PoolPodState) -> FailureCause {
    if state == PoolPodState::Booting {
        FailureCause::BootFault
    } else {
        FailureCause::PodLost
    }
}

/// Pure reconciliation decision function (design 5 step 2).
pub(crate) fn decide(
    world: &WorldSnapshot,
    policy: &SchedulerPolicy,
    now: Timestamp,
) -> Vec<Action> {
    let now_s = now.as_secs();
    let mut actions = Vec::new();

    // 1. Alarms for prolonged list outage (design 6.1).
    let list_blocked = world
        .list_failing_since
        .is_some_and(|since| now_s - since.as_secs() >= policy.list_fail_block_secs);
    if list_blocked {
        actions.push(Action::Alarm {
            message: format!(
                "RunPod pod list has failed for {}s (>= {}s); blocking new creates",
                now_s - world.list_failing_since.unwrap().as_secs(),
                policy.list_fail_block_secs
            ),
        });
    }

    // 2. Halt state analysis.
    let halted = !world.halts.is_empty();
    let stop_at_once = world
        .halts
        .iter()
        .any(|h| h.kind.pod_stop() == PodStop::AtOnce);
    let stop_after_gather_due = world.halts.iter().any(|h| {
        h.kind.pod_stop() == PodStop::AfterGather && now_s >= h.at + policy.gather_window_secs
    });

    // 3. Give-up deadline on queued jobs (`--give-up-after-min`, design 6.3 and 8.2: a run ends when it is
    //    done, cancelled, or hits an error waiting cannot fix - a job BLOCKED behind a halt or a refused
    //    floor that the user bounded is cancelled the same way).
    //    Hold `give_up_at` while an unleased pod of `job.class_id` is actively `Booting` (bounded by
    //    `pod.boot_deadline_at`) or ready in `Idle` to grant the lease on this tick.
    let mut expired_job_ids: HashSet<&str> = HashSet::new();
    for job in &world.jobs {
        if job.class_id == "local" {
            continue;
        }
        if matches!(job.state, JobState::Queued | JobState::Blocked)
            && let Some(give_up_at) = job.give_up_at
            && now_s >= give_up_at
            && !world
                .pods
                .iter()
                .any(|pod| pod_viable_for_queued_job(pod, job, world, now_s))
        {
            expired_job_ids.insert(job.id.as_str());
            actions.push(Action::CancelJobGiveUp {
                job_id: job.id.clone(),
                reason: "capacity wait exceeded --give-up-after-min".to_string(),
            });
        }
    }

    // Helper: queued jobs per class (excluding local workstation jobs and those just cancelled for give-up).
    let mut queued_by_class: HashMap<&str, Vec<&PoolJob>> = HashMap::new();
    for job in &world.jobs {
        if job.class_id == "local" {
            continue;
        }
        if job.state == JobState::Queued && !expired_job_ids.contains(job.id.as_str()) {
            queued_by_class
                .entry(job.class_id.as_str())
                .or_default()
                .push(job);
        }
    }
    for list in queued_by_class.values_mut() {
        list.sort_by_key(|j| job_priority_key(j));
    }

    // Helper: active lease by pod id.
    let lease_by_pod: HashMap<&str, &Lease> = world
        .leases
        .iter()
        .filter(|l| l.state.is_live())
        .map(|l| (l.pod_id.as_str(), l))
        .collect();
    let job_by_id: HashMap<&str, &PoolJob> =
        world.jobs.iter().map(|j| (j.id.as_str(), j)).collect();

    // 4. Reconcile existing pool pods against observed status, deadlines, halts, and idle TTL.
    for pod in &world.pods {
        let class_cfg = world.classes.get(&pod.class_id);
        let idle_ttl_secs = class_cfg.map_or(DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);

        // Already TERMINATING -> retry DELETE each tick (and alarm after 30 min).
        if pod.state == PoolPodState::Terminating {
            if let Some(since) = pod.terminate_since
                && now_s - since >= policy.delete_refused_alarm_secs
            {
                actions.push(Action::Alarm {
                    message: format!(
                        "pod {} has stayed TERMINATING for {}s (delete refused)",
                        pod.id,
                        now_s - since
                    ),
                });
            }
            actions.push(Action::RetryDeletePod {
                pod_id: pod.id.clone(),
            });
            continue;
        }

        // Hard stop from halt (`AtOnce`, or `AfterGather` once gather window expired).
        if stop_at_once || stop_after_gather_due {
            actions.push(Action::TerminatePod {
                pod_id: pod.id.clone(),
                cause: None,
                reason: if stop_at_once {
                    "halt --now".to_string()
                } else {
                    "halt gather window elapsed".to_string()
                },
            });
            continue;
        }

        // Maximum pod age hard cap (design 4.5 / 5.6).
        if now_s >= pod.max_age_at {
            actions.push(Action::TerminatePod {
                pod_id: pod.id.clone(),
                cause: None,
                reason: "maximum pod age reached".to_string(),
            });
            continue;
        }

        // Check observed RunPod status when list succeeded (design 6.2).
        let mut unknown_status = false;
        if let Some(observed_map) = &world.observed_pods {
            match observed_map.get(&pod.id) {
                None => {
                    // Not listed: gone only past LISTING_GRACE_SECS.
                    if now_s - pod.created_at > LISTING_GRACE_SECS {
                        actions.push(Action::MarkPodGone {
                            pod_id: pod.id.clone(),
                            cause: lost_cause(pod.state),
                            reason: "pod no longer listed by RunPod".to_string(),
                        });
                        continue;
                    }
                }
                Some(obs) => match obs.status {
                    PodStatus::Terminated => {
                        actions.push(Action::MarkPodGone {
                            pod_id: pod.id.clone(),
                            cause: lost_cause(pod.state),
                            reason: "RunPod reported pod TERMINATED".to_string(),
                        });
                        continue;
                    }
                    PodStatus::Exited => {
                        // Design 4.1 & 6.2: EXITED goes straight to TERMINATING (stopped pod bills disk).
                        actions.push(Action::TerminatePod {
                            pod_id: pod.id.clone(),
                            cause: Some(lost_cause(pod.state)),
                            reason: if pod.state == PoolPodState::Booting {
                                "pod EXITED during boot".to_string()
                            } else {
                                "pod EXITED".to_string()
                            },
                        });
                        continue;
                    }
                    PodStatus::Error => {
                        actions.push(Action::TerminatePod {
                            pod_id: pod.id.clone(),
                            cause: Some(if pod.state == PoolPodState::Booting {
                                FailureCause::BootFault
                            } else {
                                FailureCause::HostFault
                            }),
                            reason: if pod.state == PoolPodState::Booting {
                                "pod ERROR during boot".to_string()
                            } else {
                                "pod ERROR".to_string()
                            },
                        });
                        continue;
                    }
                    PodStatus::Provisioning | PodStatus::Starting
                        if matches!(pod.state, PoolPodState::Idle | PoolPodState::Leased) =>
                    {
                        actions.push(Action::TerminatePod {
                            pod_id: pod.id.clone(),
                            cause: Some(FailureCause::PodLost),
                            reason: format!(
                                "pod restarted into {} while {:?}",
                                obs.status, pod.state
                            ),
                        });
                        continue;
                    }
                    PodStatus::Unknown => {
                        unknown_status = true;
                        actions.push(Action::Alarm {
                            message: format!(
                                "pod {} reports unknown RunPod status; refusing new leases",
                                pod.id
                            ),
                        });
                    }
                    PodStatus::Provisioning | PodStatus::Starting | PodStatus::Running => {}
                },
            }
        }

        // State-specific transitions.
        match pod.state {
            PoolPodState::Booting => {
                if now_s >= pod.boot_deadline_at {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: Some(FailureCause::BootFault),
                        reason: "boot deadline exceeded".to_string(),
                    });
                    continue;
                }
                if pod.ssh_fail_count >= MAX_BOOT_SSH_FAILS {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: Some(FailureCause::BootFault),
                        reason: format!("SSH did not answer after {} probes", pod.ssh_fail_count),
                    });
                    continue;
                }
                let is_running = world
                    .observed_pods
                    .as_ref()
                    .and_then(|m| m.get(&pod.id))
                    .is_some_and(|o| o.status == PodStatus::Running);
                if pod.ssh_host.is_some() && pod.ssh_port.is_some() {
                    let idle_dl = idle_pod_deadline(now_s, idle_ttl_secs, pod.max_age_at);
                    actions.push(Action::ProbeBootingPod {
                        pod_id: pod.id.clone(),
                        idle_deadline_at: idle_dl,
                    });
                } else if is_running {
                    actions.push(Action::FetchBootingEndpoint {
                        pod_id: pod.id.clone(),
                    });
                }
            }
            PoolPodState::Idle => {
                let class_has_queued = queued_by_class
                    .get(pod.class_id.as_str())
                    .is_some_and(|q| !q.is_empty());
                let shape_mismatch = pod.shape_mismatch(class_cfg);
                let idle_expired = !class_has_queued
                    && pod
                        .idle_since
                        .is_some_and(|since| now_s - since >= idle_ttl_secs);
                let deadline_passed = now_s >= pod.deadline_at;

                let max_idle_dl = idle_pod_deadline(now_s, idle_ttl_secs, pod.max_age_at);
                if halted {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: None,
                        reason: "halt latched: deleting idle pod".to_string(),
                    });
                } else if let Some(reason) = shape_mismatch {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: None,
                        reason,
                    });
                } else if idle_expired {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: None,
                        reason: format!("idle TTL ({idle_ttl_secs}s) expired with no queued jobs"),
                    });
                } else if deadline_passed {
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: None,
                        reason: "idle pod deadline reached".to_string(),
                    });
                } else if pod.deadline_at > max_idle_dl {
                    actions.push(Action::ReconcileIdleDeadline {
                        pod_id: pod.id.clone(),
                        idle_deadline_at: max_idle_dl,
                    });
                } else if !unknown_status
                    && let Some(queue) = queued_by_class.get(pod.class_id.as_str())
                    && !queue.is_empty()
                {
                    let fitting = queue
                        .iter()
                        .copied()
                        .find(|job| pod_fits_price_cap(pod, class_cfg, job));
                    if let Some(job) = fitting {
                        let pod_dl =
                            lease_pod_deadline(now_s, job.kind, job.budget_s, pod.max_age_at);
                        let lease_exp = initial_lease_expiry(now_s, job.kind, job.budget_s);
                        actions.push(Action::GrantLease {
                            pod_id: pod.id.clone(),
                            job_id: job.id.clone(),
                            pod_deadline_at: pod_dl,
                            lease_expires_at: lease_exp,
                        });
                    } else {
                        actions.push(Action::TerminatePod {
                            pod_id: pod.id.clone(),
                            cause: None,
                            reason: if pod.cost_per_hr.is_none() {
                                "idle pod has no recorded hourly price while price cap is set"
                                    .to_string()
                            } else {
                                "idle pod hourly price exceeds max_price_per_hour".to_string()
                            },
                        });
                    }
                }
            }
            PoolPodState::Leased => {
                let Some(lease) = lease_by_pod.get(pod.id.as_str()) else {
                    // Leased pod with no live lease -> terminate or re-probe back to idle.
                    actions.push(Action::TerminatePod {
                        pod_id: pod.id.clone(),
                        cause: None,
                        reason: "leased pod has no active lease row".to_string(),
                    });
                    continue;
                };
                match lease.kind {
                    JobKind::Hold => {
                        let release_requested = job_by_id
                            .get(lease.job_id.as_str())
                            .and_then(|j| j.hold_payload().ok())
                            .is_some_and(|p| p.release_requested);
                        if release_requested || now_s >= lease.expires_at {
                            let idle_dl = idle_pod_deadline(now_s, idle_ttl_secs, pod.max_age_at);
                            actions.push(Action::ReleaseHold {
                                pod_id: pod.id.clone(),
                                job_id: lease.job_id.clone(),
                                token: lease.token,
                                idle_deadline_at: idle_dl,
                                reason: if release_requested {
                                    "released by user".to_string()
                                } else {
                                    "hold duration expired".to_string()
                                },
                            });
                        }
                    }
                    JobKind::Exec | JobKind::Bench => {
                        let job_live = job_by_id
                            .get(lease.job_id.as_str())
                            .is_some_and(|j| !j.state.is_terminal());
                        if !job_live {
                            let idle_dl = idle_pod_deadline(now_s, idle_ttl_secs, pod.max_age_at);
                            actions.push(Action::ReleaseCancelledJob {
                                pod_id: pod.id.clone(),
                                job_id: lease.job_id.clone(),
                                token: lease.token,
                                idle_deadline_at: idle_dl,
                                reason: "exec job cancelled or terminal".to_string(),
                            });
                        } else {
                            // Renew heartbeat every 60 s (does NOT move pod deadline).
                            if now_s - lease.heartbeat_at >= LEASE_HEARTBEAT_INTERVAL_SECS {
                                actions.push(Action::HeartbeatLease {
                                    pod_id: pod.id.clone(),
                                    token: lease.token,
                                    new_expires_at: now_s + LEASE_EXPIRY_WINDOW_SECS,
                                });
                            }
                            actions.push(Action::AdvanceLeasedJob {
                                pod_id: pod.id.clone(),
                                job_id: lease.job_id.clone(),
                                token: lease.token,
                            });
                        }
                    }
                }
            }
            PoolPodState::Terminating | PoolPodState::Terminated => {}
        }
    }

    // 4b. Reconcile orphaned active leases whose pod is missing from `world.pods` or already `Terminated`
    //     (for instance after an external delete or crash before lease cleanup).
    let live_pod_ids: HashSet<&str> = world
        .pods
        .iter()
        .filter(|p| p.state != PoolPodState::Terminated)
        .map(|p| p.id.as_str())
        .collect();
    let mut orphaned_pods: HashSet<&str> = HashSet::new();
    for lease in &world.leases {
        if lease.state.is_live()
            && !live_pod_ids.contains(lease.pod_id.as_str())
            && orphaned_pods.insert(lease.pod_id.as_str())
        {
            actions.push(Action::MarkPodGone {
                pod_id: lease.pod_id.clone(),
                cause: FailureCause::PodLost,
                reason: "pod missing or terminated while lease active".to_string(),
            });
        }
    }

    // 5. Pool of one creation (design 5.2): for each class with a queued job, no live pod, no open intent,
    //    no halt, list not blocked, and backoff expired, create one pod.
    if !halted && !list_blocked {
        let mut class_ids: Vec<&str> = queued_by_class.keys().copied().collect();
        class_ids.sort_unstable();
        for class_id in class_ids {
            let Some(queue) = queued_by_class.get(class_id) else {
                continue;
            };
            let Some(top_job) = queue.first() else {
                continue;
            };
            let has_live_pod = world
                .pods
                .iter()
                .any(|p| p.class_id == class_id && p.state != PoolPodState::Terminated);
            if has_live_pod {
                continue;
            }
            let has_open_intent = world.open_intents.iter().any(|i| i.class == class_id);
            if has_open_intent {
                continue;
            }
            let Some(class_cfg) = world.classes.get(class_id) else {
                continue;
            };
            let any_cloud_ready = class_cfg.clouds.iter().any(|cloud| {
                world
                    .backoffs
                    .get(&(class_id.to_string(), cloud.clone()))
                    .is_none_or(|b| now_s >= b.next_try_at)
            });
            if !any_cloud_ready {
                continue;
            }
            actions.push(Action::CreatePod {
                class_id: class_id.to_string(),
                job_id: top_job.id.clone(),
            });
        }
    }

    let _ = &world.operations;

    actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::HaltKind;

    fn sample_class() -> GpuClassConfig {
        GpuClassConfig {
            id: "rtx3090".to_string(),
            gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
            clouds: vec!["SECURE".to_string(), "COMMUNITY".to_string()],
            image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
            container_disk_gb: 60,
            gpu_count: 1,
            min_cuda: Some("12.8".to_string()),
            max_price_per_hour: Some(0.50),
            idle_ttl_secs: DEFAULT_IDLE_TTL_SECS,
            boot_deadline_secs: 1200,
            max_age_secs: DEFAULT_MAX_AGE_SECS,
            data_centers: vec![],
            env: HashMap::new(),
            min_uplink_mbps: 1.0,
        }
    }

    fn sample_job(id: &str, kind: JobKind, created_at: i64, budget_s: i64) -> PoolJob {
        PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind,
            class_id: "rtx3090".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: budget_s / 2,
            budget_s,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at,
            updated_at: created_at,
            started_at: None,
            ended_at: None,
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        }
    }

    fn sample_pod(state: PoolPodState, created_at: i64) -> PoolPod {
        PoolPod {
            id: "pod-1".to_string(),
            intent_id: Some(1),
            class_id: "rtx3090".to_string(),
            gpu_type: "NVIDIA GeForce RTX 3090".to_string(),
            cloud: "COMMUNITY".to_string(),
            data_center: Some("EU-RO-1".to_string()),
            cost_per_hr: Some(0.22),
            image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
            state,
            ssh_host: Some("1.2.3.4".to_string()),
            ssh_port: Some(22000),
            created_at,
            deadline_at: if state == PoolPodState::Idle {
                created_at + 60 + DEFAULT_IDLE_TTL_SECS + STATE_DEADLINE_MARGIN_SECS
            } else {
                created_at + 1500
            },
            max_age_at: created_at + DEFAULT_MAX_AGE_SECS,
            idle_since: (state == PoolPodState::Idle).then_some(created_at + 60),
            boot_deadline_at: created_at + 1200,
            terminate_since: None,
            runner_sha: None,
            hardware: None,
            host_key: None,
            uplink_mbps: Some(10.0),
            probed: state != PoolPodState::Booting,
            ssh_fail_count: 0,
            terminated_reason: None,
            created_shape: Some(crate::db::PodShapeSnapshot::from_class(&sample_class())),
            created_for_job: None,
        }
    }

    /// Per-state deadline invariants (design 4.5, SC-014):
    /// - leased exec pod deadline >= grant + budget_s (and == grant + budget_s + 15m up to max_age)
    /// - leased hold pod deadline == grant + duration + 5m up to max_age
    /// - idle pod deadline <= now + idle_ttl + 5m
    /// - lease expiry is a separate 10-min clock for exec, exact duration for hold.
    #[test]
    fn per_state_deadlines_and_lease_expiry_are_separate_clocks() {
        let t0 = 1_800_000_000;
        let max_age = t0 + DEFAULT_MAX_AGE_SECS;

        // 2-hour exec job: pod deadline = grant + 2h + 15m, lease expiry = grant + 10m.
        let exec_dl = lease_pod_deadline(t0, JobKind::Exec, 7200, max_age);
        let exec_exp = initial_lease_expiry(t0, JobKind::Exec, 7200);
        assert_eq!(exec_dl, t0 + 7200 + LEASE_DEADLINE_MARGIN_SECS);
        assert_eq!(exec_exp, t0 + LEASE_EXPIRY_WINDOW_SECS);
        assert!(
            exec_dl > exec_exp,
            "pod deadline must outlive lease expiry for a 2h job"
        );

        // 2-hour hold: pod deadline = grant + 2h + 5m, lease expiry = grant + 2h.
        let hold_dl = lease_pod_deadline(t0, JobKind::Hold, 7200, max_age);
        let hold_exp = initial_lease_expiry(t0, JobKind::Hold, 7200);
        assert_eq!(hold_dl, t0 + 7200 + HOLD_DEADLINE_MARGIN_SECS);
        assert_eq!(hold_exp, t0 + 7200);

        // Idle pod: now + 15m + 5m.
        let idle_dl = idle_pod_deadline(t0, DEFAULT_IDLE_TTL_SECS, max_age);
        assert_eq!(
            idle_dl,
            t0 + DEFAULT_IDLE_TTL_SECS + STATE_DEADLINE_MARGIN_SECS
        );

        // Never exceeds max_age_at.
        let near_cap = max_age - 300;
        assert_eq!(
            lease_pod_deadline(near_cap, JobKind::Exec, 7200, max_age),
            max_age
        );
        assert_eq!(
            idle_pod_deadline(near_cap, DEFAULT_IDLE_TTL_SECS, max_age),
            max_age
        );
    }

    #[test]
    fn decide_grants_idle_pod_to_bench_before_exec_and_expires_idle_after_ttl() {
        let t0 = 1_800_000_000;
        let mut classes = HashMap::new();
        classes.insert("rtx3090".to_string(), sample_class());

        let mut world = WorldSnapshot {
            halts: vec![],
            open_intents: vec![],
            classes,
            pods: vec![sample_pod(PoolPodState::Idle, t0)],
            leases: vec![],
            jobs: vec![
                sample_job("exec-1", JobKind::Exec, t0 + 10, 1800),
                sample_job("bench-1", JobKind::Bench, t0 + 20, 1800),
            ],
            operations: vec![],
            backoffs: HashMap::new(),
            observed_pods: Some(HashMap::from([(
                "pod-1".to_string(),
                ObservedPod {
                    status: PodStatus::Running,
                },
            )])),
            list_failing_since: None,
        };

        // Bench preempts exec (owner Q6).
        let actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 100),
        );
        assert!(matches!(
            actions.as_slice(),
            [Action::GrantLease { pod_id, job_id, .. }] if pod_id == "pod-1" && job_id == "bench-1"
        ));

        // With no queued jobs, pod stays idle before TTL and terminates at TTL.
        world.jobs.clear();
        let before_ttl = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 60 + DEFAULT_IDLE_TTL_SECS - 1),
        );
        assert!(
            before_ttl.is_empty(),
            "must not expire before idle TTL: {before_ttl:?}"
        );

        let at_ttl = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 60 + DEFAULT_IDLE_TTL_SECS),
        );
        assert!(matches!(
            at_ttl.as_slice(),
            [Action::TerminatePod { pod_id, reason, .. }] if pod_id == "pod-1" && reason.contains("idle TTL")
        ));

        // EXITED pod goes straight to TERMINATING even while within TTL.
        world.observed_pods.as_mut().unwrap().insert(
            "pod-1".to_string(),
            ObservedPod {
                status: PodStatus::Exited,
            },
        );
        let exited = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 100),
        );
        assert!(matches!(
            exited.as_slice(),
            [Action::TerminatePod { pod_id, reason, .. }] if pod_id == "pod-1" && reason.contains("EXITED")
        ));

        // Halt blocks new creates.
        world.pods.clear();
        world
            .jobs
            .push(sample_job("exec-2", JobKind::Exec, t0 + 100, 600));
        world.halts.push(Halt {
            kind: HaltKind::LeaderUnknown,
            pod_id: None,
            reason: "unknown leader".to_string(),
            at: t0 + 50,
        });
        let halted = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 120),
        );
        assert!(halted.is_empty(), "halt must block creates: {halted:?}");
    }

    /// Canary 1679 regression: `--give-up-after-min` bounds capacity wait when no pod is available,
    /// NOT cold-image pull / boot probe on an already-provisioned class pod within `boot_deadline_at`.
    /// Once that pod transitions to `Idle`, the queued job still receives `GrantLease` rather than being
    /// cancelled at the top of the tick; if the booting pod instead fails or hits `boot_deadline_at` past
    /// `give_up_at`, the job cancels immediately without provisioning a replacement pod.
    #[test]
    fn decide_defers_give_up_while_class_pod_is_booting_or_idle_and_cancels_once_boot_fails() {
        let t0 = 1_800_000_000;
        let mut class = sample_class();
        class.boot_deadline_secs = 1500; // 25m provision timeout
        let mut classes = HashMap::new();
        classes.insert("rtx3090".to_string(), class);

        let mut job = sample_job("exec-canary", JobKind::Exec, t0, 480);
        job.give_up_at = Some(t0 + 600); // 10m capacity give-up

        let mut booting_pod = sample_pod(PoolPodState::Booting, t0 + 20);
        booting_pod.ssh_host = None;
        booting_pod.ssh_port = None;
        booting_pod.boot_deadline_at = t0 + 20 + 1500;
        booting_pod.deadline_at = t0 + 20 + 1800;

        // 1. Capacity drought (no pod for class) at t0 + 600 -> cancels immediately.
        let drought_world = WorldSnapshot {
            halts: vec![],
            open_intents: vec![],
            classes: classes.clone(),
            pods: vec![],
            leases: vec![],
            jobs: vec![job.clone()],
            operations: vec![],
            backoffs: HashMap::new(),
            observed_pods: Some(HashMap::new()),
            list_failing_since: None,
        };
        let drought_actions = decide(
            &drought_world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 600),
        );
        assert!(
            matches!(
                drought_actions.as_slice(),
                [Action::CancelJobGiveUp { job_id, .. }] if job_id == "exec-canary"
            ),
            "with no class pod, give_up_at must cancel queued job: {drought_actions:?}"
        );

        // 2. Pod is actively Booting at t0 + 930 (15m30s, past 10m give_up_at, within 25m boot_deadline_at)
        //    -> must NOT emit CancelJobGiveUp; fetches endpoint instead.
        let mut world = WorldSnapshot {
            pods: vec![booting_pod.clone()],
            observed_pods: Some(HashMap::from([(
                "pod-1".to_string(),
                ObservedPod {
                    status: PodStatus::Running,
                },
            )])),
            ..drought_world.clone()
        };
        let boot_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 930),
        );
        assert!(
            !boot_actions
                .iter()
                .any(|a| matches!(a, Action::CancelJobGiveUp { .. })),
            "must not cancel queued job while class pod is actively Booting: {boot_actions:?}"
        );
        assert!(matches!(
            boot_actions.as_slice(),
            [Action::FetchBootingEndpoint { pod_id }] if pod_id == "pod-1"
        ));

        // 3. Next tick after boot probe succeeds: pod is now Idle at t0 + 990 (past give_up_at) ->
        //    must grant lease to the waiting job instead of cancelling it!
        let mut idle_pod = sample_pod(PoolPodState::Idle, t0 + 20);
        idle_pod.idle_since = Some(t0 + 960);
        idle_pod.deadline_at =
            idle_pod_deadline(t0 + 960, DEFAULT_IDLE_TTL_SECS, idle_pod.max_age_at);
        world.pods = vec![idle_pod];
        let idle_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 990),
        );
        assert!(
            matches!(
                idle_actions.as_slice(),
                [Action::GrantLease { pod_id, job_id, .. }]
                    if pod_id == "pod-1" && job_id == "exec-canary"
            ),
            "once booting pod reaches Idle, waiting job must receive GrantLease: {idle_actions:?}"
        );

        // 4. If the Booting pod instead exceeds boot_deadline_at past give_up_at -> cancels job AND
        //    terminates the failed pod, without emitting CreatePod!
        world.pods = vec![booting_pod];
        let fail_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 20 + 1500),
        );
        assert!(
            fail_actions.iter().any(
                |a| matches!(a, Action::CancelJobGiveUp { job_id, .. } if job_id == "exec-canary")
            ),
            "failed boot past give_up_at must cancel queued job: {fail_actions:?}"
        );
        assert!(
            fail_actions
                .iter()
                .any(|a| matches!(a, Action::TerminatePod { pod_id, .. } if pod_id == "pod-1")),
            "boot timeout must terminate failed pod: {fail_actions:?}"
        );
        assert!(
            !fail_actions
                .iter()
                .any(|a| matches!(a, Action::CreatePod { .. })),
            "must never create a replacement pod once job gave up: {fail_actions:?}"
        );

        // 5. A pod Leased to another job (or Booting with Exited status) does NOT defer give_up_at.
        let leased_pod = sample_pod(PoolPodState::Leased, t0 + 20);
        world.pods = vec![leased_pod];
        let busy_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 600),
        );
        assert!(
            busy_actions.iter().any(
                |a| matches!(a, Action::CancelJobGiveUp { job_id, .. } if job_id == "exec-canary")
            ),
            "leased pod held by another job must not defer give_up_at: {busy_actions:?}"
        );

        // 6. A shape-mismatched pod or unknown-price pod under a cap does NOT defer give_up_at.
        let mut mismatched_pod = sample_pod(PoolPodState::Booting, t0 + 20);
        mismatched_pod.boot_deadline_at = t0 + 20 + 1500;
        mismatched_pod.deadline_at = t0 + 20 + 1800;
        mismatched_pod.created_shape = None;
        world.pods = vec![mismatched_pod];
        let mismatch_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 600),
        );
        assert!(
            mismatch_actions.iter().any(
                |a| matches!(a, Action::CancelJobGiveUp { job_id, .. } if job_id == "exec-canary")
            ),
            "shape-mismatched pod must not defer give_up_at: {mismatch_actions:?}"
        );

        let mut unknown_price_pod = sample_pod(PoolPodState::Booting, t0 + 20);
        unknown_price_pod.boot_deadline_at = t0 + 20 + 1500;
        unknown_price_pod.deadline_at = t0 + 20 + 1800;
        unknown_price_pod.cost_per_hr = None;
        world.pods = vec![unknown_price_pod];
        let unknown_price_actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + 600),
        );
        assert!(
            unknown_price_actions.iter().any(
                |a| matches!(a, Action::CancelJobGiveUp { job_id, .. } if job_id == "exec-canary")
            ),
            "unknown-price pod under cap must not defer give_up_at: {unknown_price_actions:?}"
        );
    }

    #[test]
    fn decide_refuses_idle_pod_on_every_shape_or_unknown_price_mismatch() {
        let t0 = 1_800_000_000;
        let run_case = |mutate_class: fn(&mut GpuClassConfig), mutate_pod: fn(&mut PoolPod)| {
            let mut cls = sample_class();
            let mut pod = sample_pod(PoolPodState::Idle, t0);
            mutate_class(&mut cls);
            mutate_pod(&mut pod);
            let world = WorldSnapshot {
                halts: vec![],
                open_intents: vec![],
                classes: HashMap::from([("rtx3090".to_string(), cls)]),
                pods: vec![pod],
                leases: vec![],
                jobs: vec![sample_job("exec-1", JobKind::Exec, t0 + 10, 600)],
                operations: vec![],
                backoffs: HashMap::new(),
                observed_pods: Some(HashMap::from([(
                    "pod-1".to_string(),
                    ObservedPod {
                        status: PodStatus::Running,
                    },
                )])),
                list_failing_since: None,
            };
            decide(
                &world,
                &SchedulerPolicy::default(),
                Timestamp::from_secs(t0 + 100),
            )
        };

        for (label, actions) in [
            ("gpu_count", run_case(|c| c.gpu_count = 2, |_| {})),
            (
                "container_disk_gb",
                run_case(|c| c.container_disk_gb = 120, |_| {}),
            ),
            (
                "gpu_types",
                run_case(|c| c.gpu_types = vec!["NVIDIA L40S".to_string()], |_| {}),
            ),
            (
                "clouds",
                run_case(|c| c.clouds = vec!["SECURE".to_string()], |_| {}),
            ),
            (
                "min_cuda",
                run_case(|c| c.min_cuda = Some("13.0".to_string()), |_| {}),
            ),
            (
                "data_centers",
                run_case(|c| c.data_centers = vec!["US-TX-3".to_string()], |_| {}),
            ),
            (
                "env",
                run_case(
                    |c| {
                        c.env.insert("FOO".to_string(), "bar".to_string());
                    },
                    |_| {},
                ),
            ),
            (
                "missing_created_shape",
                run_case(|_| {}, |p| p.created_shape = None),
            ),
            (
                "unknown_cost_under_cap",
                run_case(|_| {}, |p| p.cost_per_hr = None),
            ),
        ] {
            assert!(
                matches!(
                    actions.as_slice(),
                    [Action::TerminatePod { pod_id, .. }] if pod_id == "pod-1"
                ),
                "case {label} must terminate mismatched idle pod instead of leasing it; got {actions:?}"
            );
        }
    }

    /// Design 6.3: every refused pass waits 1.5x the one before (20 s, 30 s, 45 s, 68 s, ...), capped at
    /// five minutes. Mutations: linear growth, or no cap, and the vector below is red.
    #[test]
    fn the_backoff_grows_by_half_each_pass_and_stops_at_five_minutes() {
        let got: Vec<i64> = (0..10)
            .map(|pass| capacity_backoff_secs(pass, 0.0))
            .collect();
        assert_eq!(got, [20, 30, 45, 68, 101, 152, 228, 300, 300, 300]);
    }

    /// The same rule as the engine applies it: each pass waits strictly longer than the one before (up to the
    /// cap) and the jitter stays within 10 % of the base. Mutation: pass the jitter unclamped or drop the
    /// growth, and one of the bounds below goes red.
    #[test]
    fn capacity_refused_for_several_passes_is_waited_out_with_growing_pauses() {
        let base: Vec<i64> = (0..7)
            .map(|pass| capacity_backoff_secs(pass, 0.0))
            .collect();
        for pair in base.windows(2) {
            assert!(
                pair[1] > pair[0],
                "each pass waits longer than the last: {base:?}"
            );
        }
        assert_eq!(base.last(), Some(&228), "still growing below the cap");
        assert_eq!(
            capacity_backoff_secs(8, 0.0),
            300,
            "five minutes is the cap"
        );

        let jittered: Vec<i64> = (0..7)
            .map(|pass| capacity_backoff_secs(pass, 1.0))
            .collect();
        for (pass, (b, j)) in base.iter().zip(jittered.iter()).enumerate() {
            let over = j - b;
            assert!(
                over >= 0 && over * 10 <= b + 5,
                "pass {pass}: {over}s of jitter must stay within 10 % of {b}s"
            );
        }
    }

    /// A halt whose kind stops pods after the gather window lets a leased sweep keep running until
    /// [`HALT_GATHER_WINDOW_SECS`] from the latch has passed and then terminates the pod with that reason; a
    /// `--now` halt terminates at once. Mutation: drop the `now_s >= h.at + policy.gather_window_secs`
    /// comparison and the pod is deleted a window early (the first assertion is red).
    #[test]
    fn a_latched_halt_gathers_for_the_window_then_deletes() {
        let t0 = 1_800_000_000;
        let mut classes = HashMap::new();
        classes.insert("rtx3090".to_string(), sample_class());
        let world = |halts: Vec<Halt>| WorldSnapshot {
            halts,
            open_intents: vec![],
            classes: classes.clone(),
            pods: vec![sample_pod(PoolPodState::Leased, t0 + 20)],
            leases: vec![crate::db::Lease {
                token: 7,
                pod_id: "pod-1".to_string(),
                job_id: "bench-1".to_string(),
                kind: JobKind::Bench,
                holder: None,
                state: crate::db::LeaseState::Active,
                granted_at: t0 + 20,
                heartbeat_at: t0 + 20,
                expires_at: t0 + 20 + 600,
                deadline_at: t0 + 20 + 1800,
                extended: false,
                ended_at: None,
                end_reason: None,
            }],
            jobs: vec![sample_job("bench-1", JobKind::Bench, t0, 1800)],
            operations: vec![],
            backoffs: HashMap::new(),
            observed_pods: Some(HashMap::from([(
                "pod-1".to_string(),
                ObservedPod {
                    status: PodStatus::Running,
                },
            )])),
            list_failing_since: None,
        };
        let terminated = |actions: &[Action]| {
            actions.iter().find_map(|action| match action {
                Action::TerminatePod { pod_id, reason, .. } if pod_id == "pod-1" => {
                    Some(reason.clone())
                }
                _ => None,
            })
        };
        let after_gather = Halt {
            kind: HaltKind::Payment,
            pod_id: None,
            reason: "402 mid-plan".to_string(),
            at: t0,
        };

        // One second short of the window the leased sweep keeps running (its repeats gather).
        let actions = decide(
            &world(vec![after_gather.clone()]),
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + HALT_GATHER_WINDOW_SECS - 1),
        );
        assert_eq!(
            terminated(&actions),
            None,
            "the pod must not be deleted before the window: {actions:?}"
        );

        // At the window it is deleted, and the reason says why.
        let actions = decide(
            &world(vec![after_gather]),
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0 + HALT_GATHER_WINDOW_SECS),
        );
        assert_eq!(
            terminated(&actions).as_deref(),
            Some("halt gather window elapsed"),
            "{actions:?}"
        );

        // `halt --now` deletes at once, window or not.
        let actions = decide(
            &world(vec![Halt {
                kind: HaltKind::Now,
                pod_id: None,
                reason: "stop now".to_string(),
                at: t0,
            }]),
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0),
        );
        assert_eq!(
            terminated(&actions).as_deref(),
            Some("halt --now"),
            "{actions:?}"
        );
    }

    #[test]
    fn local_class_jobs_never_trigger_pod_creation_or_cloud_leases() {
        let t0 = 1_800_000_000;
        let mut local_job = sample_job("local-100-0", JobKind::Bench, t0, 3600);
        local_job.class_id = "local".to_string();
        local_job.give_up_at = Some(t0 - 10);

        let mut classes = HashMap::new();
        classes.insert("local".to_string(), sample_class());

        let mut idle_local_pod = sample_pod(PoolPodState::Idle, t0 - 120);
        idle_local_pod.class_id = "local".to_string();
        let mut obs = HashMap::new();
        obs.insert(
            idle_local_pod.id.clone(),
            ObservedPod {
                status: PodStatus::Running,
            },
        );

        let world = WorldSnapshot {
            halts: vec![],
            open_intents: vec![],
            classes,
            pods: vec![idle_local_pod],
            leases: vec![],
            jobs: vec![local_job],
            operations: vec![],
            backoffs: HashMap::new(),
            observed_pods: Some(obs),
            list_failing_since: None,
        };
        let actions = decide(
            &world,
            &SchedulerPolicy::default(),
            Timestamp::from_secs(t0),
        );
        assert!(
            actions.is_empty(),
            "local workstation jobs must be completely ignored by cloud pool scheduler: {actions:?}"
        );
    }
}
