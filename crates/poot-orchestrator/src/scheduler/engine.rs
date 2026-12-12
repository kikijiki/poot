//! Single-threaded pool scheduler loop: Observe -> Decide -> Act (ADR-0121 stage 2, design 4.1-4.5, 5).
//!
//! All time reads and waits go through [`Clock`] (zero direct `SystemTime::now`, `Instant::now`, or
//! `std::thread::sleep` calls; enforced by `clippy.toml` `disallowed-methods`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};

use crate::clock::{Clock, Tick, Timestamp};
use crate::db::OwnerLiveness;
use crate::db::attempts::{AttemptEnd, FailureCause, LeaseEnd, NewAttempt};
use crate::db::pool::{NewLease, NewPoolPod};
use crate::db::{
    BackoffRow, Db, ExecOwner, HaltKind, JobKind, JobState, LeaseState, OperationState, PoolJob,
    PoolPod, PoolPodState,
};
use crate::hardware::Hardware;
use crate::logging::log;
use crate::runpod::{
    CandidateDenied, CatalogPrice, CreateError, CreateHold, CreateSpec, PodNotFound, PodStatus,
    Reconciliation, RunPod, SettleError, SpendGuard, SpendLimits, SpendPolicy, SpendRefusal,
    check_account_burn_violation, is_rate_limited, is_unauthorized, normalize_gpu_type_id,
    resolve_intents, settle_step,
};
use crate::shell::{PodError, PodOp, PodReply, PodShell, SessionState, SshShell};
use crate::ssh;
use crate::workflow::{PodCreate, delete_pod_confirmed, reconcile_listed};

use super::decide::{
    Action, MIN_FREE_VRAM_PCT, ObservedPod, SchedulerPolicy, WorldSnapshot, boot_pod_deadline,
    capacity_backoff_secs, decide, effective_job_price_cap, idle_pod_deadline, pod_fits_price_cap,
};
use super::leader::{LeaderAcquire, acquire_leader, release_leader, renew_leader};
use super::transfers::{TransferPool, TransferStatus};

mod bench;
mod exec;
mod uploads;

/// Maximum per-call deadline for short scheduler actions (design 5 step 3: at most 30 s).
pub(crate) const SHORT_OP_TIMEOUT: Duration = Duration::from_secs(30);

/// Default reconcile loop tick interval (design 5: 30 s).
pub(crate) const SCHEDULER_TICK_INTERVAL: Duration = Duration::from_secs(30);

/// Factory producing a [`PodShell`] for one live pool pod (production: [`SshShell`]; sim: `SimShell`).
pub(crate) trait PodShellFactory {
    fn shell_for(&self, pod: &PoolPod, ssh_key: &str) -> Result<Box<dyn PodShell>>;
    /// Optional SSH endpoint tuple `(host, port, ssh_key, known_hosts)` for `LocalTransferPool`.
    fn transfer_endpoint(
        &self,
        pod: &PoolPod,
        ssh_key: &str,
    ) -> Option<(String, u16, String, PathBuf)>;
}

/// Production [`PodShellFactory`] creating [`SshShell`] instances against OpenSSH endpoints.
pub(crate) struct SshShellFactory {
    clock: Arc<dyn Clock + Send + Sync>,
    known_hosts: PathBuf,
}

impl SshShellFactory {
    pub(crate) fn new(clock: Arc<dyn Clock + Send + Sync>, known_hosts: PathBuf) -> Self {
        Self { clock, known_hosts }
    }
}

impl PodShellFactory for SshShellFactory {
    fn shell_for(&self, pod: &PoolPod, ssh_key: &str) -> Result<Box<dyn PodShell>> {
        let host = pod
            .ssh_host
            .as_deref()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| anyhow::anyhow!("pod {} has no ssh host", pod.id))?;
        let port = pod
            .ssh_port
            .ok_or_else(|| anyhow::anyhow!("pod {} has no ssh port", pod.id))?;
        let ep = ssh::Endpoint::new(
            host.to_string(),
            port,
            crate::workflow::expand_tilde(ssh_key),
            self.known_hosts.clone(),
        );
        Ok(Box::new(SshShell::new(ep, Arc::clone(&self.clock))))
    }

    fn transfer_endpoint(
        &self,
        pod: &PoolPod,
        ssh_key: &str,
    ) -> Option<(String, u16, String, PathBuf)> {
        let host = pod.ssh_host.as_deref().filter(|h| !h.is_empty())?;
        let port = pod.ssh_port?;
        Some((
            host.to_string(),
            port,
            crate::workflow::expand_tilde(ssh_key),
            self.known_hosts.clone(),
        ))
    }
}

/// A place between two steps of the Act phase where the simulator may kill the scheduler (design 9.4, SC-011).
/// Production runs with none.
pub(crate) trait ActionBoundary {
    /// Called with the boundary's name; an error is the simulated crash and ends the tick on the spot.
    fn reached(&mut self, label: &str) -> Result<()>;
}

/// Summary of one [`Scheduler::tick`] execution.
#[derive(Debug, Clone)]
pub(crate) struct TickOutcome {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "read by the shadow-mode sim test of the decide step"
        )
    )]
    pub(crate) actions_decided: usize,
    pub(crate) virtual_duration: Duration,
    pub(crate) heartbeats_sent: usize,
    /// Alarms this tick raised (`ALARM:` in the log; design 6.1 list/delete alarms, 6.3 LocalFault), read
    /// by the scenario harness's assertions.
    pub(crate) alarms: Vec<String>,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "read by the shadow-mode sim test of the decide step"
        )
    )]
    pub(crate) shadow: bool,
}

/// A function checking a copied result set against the harness's identity rule.
pub(crate) type IdentityCheckFn = fn(&std::path::Path, &std::path::Path) -> Result<Vec<String>>;

/// A host's key (design 4.6): `(data center, ssh direct host, probed GPU name + driver + host CPU)`.
/// A probe failure or a host fault records it for 24 hours; a new pod that lands on a recorded key is
/// discarded at its first probe.
fn host_key_str(data_center: Option<&str>, ssh_host: Option<&str>, hw: &Hardware) -> String {
    format!(
        "{}|{}|{}|{}|{}",
        data_center.unwrap_or(""),
        ssh_host.unwrap_or(""),
        hw.gpu_name,
        hw.gpu_driver,
        hw.cpu
    )
}

/// Configuration for a [`Scheduler`] instance.
#[derive(Debug, Clone)]
pub(crate) struct SchedulerConfig {
    pub(crate) shadow: bool,
    /// The harness's rule for a committed row, run over each result set a bench job copies off a pod:
    /// `(harness dir, set dir)` to the violations (production: `result_contract`; simulation: none).
    pub(crate) identity_check: IdentityCheckFn,
    pub(crate) default_ssh_key: String,
    pub(crate) default_pubkey: String,
    pub(crate) policy: SchedulerPolicy,
    pub(crate) spend_limits: SpendLimits,
}

/// The continuous pool scheduler loop (design 4.1-4.5, 5).
pub(crate) struct Scheduler<'a> {
    db: &'a Db,
    rp: RunPod,
    clock: Arc<dyn Clock + Send + Sync>,
    shells: Box<dyn PodShellFactory>,
    transfers: Box<dyn TransferPool>,
    owner: Option<ExecOwner>,
    cfg: SchedulerConfig,
    list_failing_since: Option<Timestamp>,
    rng_state: u64,
    boundaries: Option<Box<dyn ActionBoundary>>,
    /// Alarms raised during the tick in flight; drained into [`TickOutcome::alarms`].
    alarms: Vec<String>,
    /// Plans whose drain settlement (design 5.5) is waiting for a lagging balance charge: the monotonic instant
    /// their bounded posting window started. Entries leave when the plan concludes.
    settling: HashMap<String, Tick>,
}

impl<'a> Scheduler<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "scheduler dependency injection constructor"
    )]
    pub(crate) fn new(
        db: &'a Db,
        rp: RunPod,
        clock: Arc<dyn Clock + Send + Sync>,
        shells: Box<dyn PodShellFactory>,
        transfers: Box<dyn TransferPool>,
        owner: Option<ExecOwner>,
        cfg: SchedulerConfig,
        jitter_seed: u64,
    ) -> Self {
        Self {
            db,
            rp,
            clock,
            shells,
            transfers,
            owner,
            cfg,
            list_failing_since: None,
            rng_state: jitter_seed.max(1),
            boundaries: None,
            alarms: Vec::new(),
            settling: HashMap::new(),
        }
    }

    /// Report every boundary between two steps of the Act phase to `boundaries` (the simulator's crash points).
    pub(crate) fn with_boundaries(mut self, boundaries: Box<dyn ActionBoundary>) -> Self {
        self.boundaries = Some(boundaries);
        self
    }

    fn boundary(&mut self, label: &str, action: &str) -> Result<()> {
        match self.boundaries.as_mut() {
            Some(boundaries) => boundaries.reached(&format!("{label}:{action}")),
            None => Ok(()),
        }
    }

    /// Acquire the singleton leader row (unless `--shadow`), handling live/dead/unknown rules (SC-016).
    pub(crate) fn acquire_leadership(
        &mut self,
        liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
    ) -> Result<LeaderAcquire> {
        if self.cfg.shadow {
            return Ok(LeaderAcquire::Acquired {
                took_over_dead: None,
            });
        }
        let me = self
            .owner
            .clone()
            .context("non-shadow scheduler requires an ExecOwner identity")?;
        let now_s = self.clock.now().as_secs();
        let outcome = acquire_leader(self.db, &me, now_s, liveness)?;
        if let LeaderAcquire::Acquired {
            took_over_dead: Some(ref prev),
        } = outcome
        {
            log(format!(
                "scheduler: took over leader row from dead pid {} on {}; recovering active leases",
                prev.owner.pid, prev.owner.hostname
            ));
            self.recover_active_leases_on_takeover(&me, now_s)?;
        }
        Ok(outcome)
    }

    /// Release the singleton leader row on clean shutdown.
    pub(crate) fn release_leadership(&self) -> Result<()> {
        if !self.cfg.shadow
            && let Some(me) = &self.owner
        {
            let _ = release_leader(self.db, me)?;
        }
        Ok(())
    }

    /// On takeover from a dead scheduler, inspect active `exec`/`bench` leases: reattach if tmux session is
    /// running on the pod, else orphan (not charged) and requeue on the same pod first (design 4.3).
    fn recover_active_leases_on_takeover(&mut self, me: &ExecOwner, now_s: i64) -> Result<()> {
        for lease in self.db.active_leases()? {
            let pod = self.db.pool_pod(&lease.pod_id)?;
            if pod
                .as_ref()
                .is_none_or(|p| p.state == PoolPodState::Terminated)
            {
                self.db.revoke_pod_leases_and_requeue(
                    &lease.pod_id,
                    &LeaseEnd {
                        cause: FailureCause::PodLost,
                        detail: "pod missing or terminated before scheduler takeover",
                    },
                    now_s,
                )?;
                continue;
            }
            let pod = pod.expect("checked Some above");
            if lease.kind == JobKind::Hold {
                // Hold leases on a live pod belong to the human until `--for` expiry or `release`.
                // Re-sync `/run/poot/deadline` in case the previous scheduler crashed right after `grant_lease`.
                let key = self
                    .db
                    .job(&lease.job_id)?
                    .map(|j| self.job_ssh_key(&j))
                    .unwrap_or_else(|| self.cfg.default_ssh_key.clone());
                if let Ok(shell) = self.shells.shell_for(&pod, &key) {
                    let _ = shell.run(
                        PodOp::WriteDeadline(Timestamp::from_secs(lease.deadline_at)),
                        self.clock.deadline(SHORT_OP_TIMEOUT),
                    );
                }
                continue;
            }
            // The detached session(s) a lease left behind: an exec runs its command in `exec-<token>`, a
            // bench runs its download, convert and sweep in `bench-<kind>-<token>` (design 4.3: a session
            // still running is reattached, not orphaned - the resume path continues it, and probing the pod
            // with its sessions alive would call the pod unhealthy and buy a second pod).
            let session_names: Vec<String> = match lease.kind {
                JobKind::Bench => ["dl", "convert", "sweep"]
                    .iter()
                    .map(|kind| format!("bench-{kind}-{}", lease.token))
                    .collect(),
                JobKind::Exec | JobKind::Hold => vec![format!("exec-{}", lease.token)],
            };
            let key = self
                .db
                .job(&lease.job_id)?
                .map(|j| self.job_ssh_key(&j))
                .unwrap_or_else(|| self.cfg.default_ssh_key.clone());
            let shell = self.shells.shell_for(&pod, &key).ok();
            let still_running = shell.as_ref().is_some_and(|sh| {
                session_names.iter().any(|name| {
                    matches!(
                        sh.run(
                            PodOp::SessionStatus(name),
                            self.clock.deadline(SHORT_OP_TIMEOUT)
                        ),
                        Ok(PodReply::SessionStatus(SessionState::Running))
                    )
                })
            });
            if still_running {
                let new_exp = now_s + super::decide::LEASE_EXPIRY_WINDOW_SECS;
                self.db
                    .reattach_lease_holder(&lease.pod_id, lease.token, me, now_s, new_exp)?;
                log(format!(
                    "scheduler: reattached lease {} (job {}) on pod {}",
                    lease.token, lease.job_id, lease.pod_id
                ));
            } else {
                // Nothing of this attempt runs any more. A bench attempt stops whatever sessions it left
                // behind before the pod is re-probed: leftovers of the job's own setup would fail that probe
                // and throw the pod away under the job that just requeued onto it.
                if lease.kind == JobKind::Bench
                    && let Some(sh) = shell.as_ref()
                {
                    for name in &session_names {
                        let _ = sh.run(
                            PodOp::StopSession(name),
                            self.clock.deadline(SHORT_OP_TIMEOUT),
                        );
                    }
                }
                self.db.end_lease(
                    &lease.pod_id,
                    lease.token,
                    LeaseState::Expired,
                    "orphaned on scheduler restart",
                    now_s,
                )?;
                self.db.close_open_attempt_for_lease(
                    &lease.job_id,
                    lease.token,
                    &LeaseEnd {
                        cause: FailureCause::Orphaned,
                        detail: "orphaned on scheduler restart",
                    },
                    now_s,
                )?;
                self.db
                    .requeue_job(&lease.job_id, "orphaned after scheduler restart", now_s)?;
                // Return pod to IDLE if healthy so the requeued job can pick it up immediately.
                let idle_ttl = self
                    .db
                    .gpu_classes()?
                    .get(&pod.class_id)
                    .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
                let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
                self.return_pod_to_idle_or_terminate(&pod, idle_dl, &key, now_s)?;
            }
        }
        // Also pull down any `IDLE` pod whose deadline or ledger expiry exceeded `idle_pod_deadline`
        // (e.g. from a crash right between `admit_pool_deadline` and `grant_lease`).
        let classes = self.db.gpu_classes()?;
        let default_key = self.cfg.default_ssh_key.clone();
        for pod in self.db.live_pool_pods()? {
            if pod.state != PoolPodState::Idle {
                continue;
            }
            let idle_ttl = classes
                .get(&pod.class_id)
                .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
            let max_idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
            let ledger_over = self
                .db
                .spend_live_pod(&pod.id)?
                .is_some_and(|lp| lp.expires_at > max_idle_dl);
            if pod.deadline_at > max_idle_dl || ledger_over {
                self.handle_reconcile_idle_deadline(&pod.id, max_idle_dl, &default_key, now_s)?;
            }
        }
        Ok(())
    }

    fn next_jitter_unit(&mut self) -> f64 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.rng_state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Execute one Observe -> Decide -> Act tick.
    pub(crate) fn tick(&mut self) -> Result<TickOutcome> {
        let tick_start = self.clock.monotonic();
        let now = self.clock.now();
        let now_s = now.as_secs();
        self.alarms.clear();

        // Renew leader heartbeat unless shadow.
        if !self.cfg.shadow
            && let Some(me) = &self.owner
            && !renew_leader(self.db, me, now_s)?
        {
            anyhow::bail!("scheduler lost leadership (leader row changed)");
        }

        // --- 1. OBSERVE ---
        let observed_pods = match self.rp.list_pods() {
            Ok(listed) => {
                self.list_failing_since = None;
                if !self.cfg.shadow {
                    resolve_intents(self.db, &listed, now_s)?;
                    for pod_id in reconcile_listed(self.db, &listed, now_s)? {
                        self.transfers.cancel_pod(&pod_id);
                    }
                }
                let mut map = HashMap::with_capacity(listed.len());
                for p in listed {
                    map.insert(p.id, ObservedPod { status: p.status });
                }
                Some(map)
            }
            Err(e) => {
                if !self.cfg.shadow && is_unauthorized(&e) {
                    let _ = self.db.latch_halt(
                        HaltKind::Key,
                        &format!("RunPod answered 401 on list_pods during scheduler tick: {e:#}"),
                        now_s,
                    );
                }
                self.list_failing_since.get_or_insert(now);
                log(format!(
                    "scheduler: list_pods failed (observing nothing): {e:#}"
                ));
                None
            }
        };

        // Observe account spend rate (`GET /v2/account/limits`) each tick (design 5 step 1, 5.5).
        match self.rp.spend_rate() {
            Ok(rate) => {
                if self.cfg.shadow {
                    log(format!(
                        "shadow: account limits spendRate.current={:.4} limit={:?}",
                        rate.current, rate.limit
                    ));
                } else {
                    let burns = self.db.spend_plan_burns()?;
                    if let Some(reason) = check_account_burn_violation(&burns, rate.current) {
                        log(format!("SPEND HALT ({}): {reason}", HaltKind::Burn));
                        self.db.latch_halt(HaltKind::Burn, &reason, now_s)?;
                    }
                }
            }
            Err(e) => {
                if !self.cfg.shadow && is_unauthorized(&e) {
                    let _ = self.db.latch_halt(
                        HaltKind::Key,
                        &format!(
                            "RunPod answered 401 on account/limits during scheduler tick: {e:#}"
                        ),
                        now_s,
                    );
                }
                log(format!(
                    "scheduler: account/limits unreadable this tick: {e:#}"
                ));
            }
        }

        // Shadow mode also reads `GET /v2/billing/balance` (design 9.6 step 1).
        if self.cfg.shadow {
            match self.rp.balance() {
                Ok(bal) => log(format!(
                    "shadow: balance={:.4} USD mode={:?}",
                    bal.amount, bal.mode
                )),
                Err(e) => log(format!("shadow: balance read failed: {e:#}")),
            }
        }

        // Poll non-blocking background transfers and mirror progress into `operations`.
        if !self.cfg.shadow {
            let transfer_updates = self.transfers.poll(self.clock.monotonic());
            for (op_id, status) in transfer_updates {
                match status {
                    TransferStatus::Queued => {}
                    TransferStatus::Running { transferred_bytes } => {
                        self.db.update_operation(
                            op_id,
                            OperationState::Running,
                            transferred_bytes,
                            false,
                            None,
                            now_s,
                        )?;
                    }
                    TransferStatus::Completed { bytes, cached } => {
                        self.db.update_operation(
                            op_id,
                            OperationState::Completed,
                            bytes,
                            cached,
                            Some(if cached { "cache hit" } else { "uploaded" }),
                            now_s,
                        )?;
                    }
                    TransferStatus::Failed(err) => {
                        self.db.update_operation(
                            op_id,
                            OperationState::Failed,
                            0,
                            false,
                            Some(&err.to_string()),
                            now_s,
                        )?;
                    }
                }
            }
        }

        // A `retry_wait` job whose backoff has elapsed competes for a pod again.
        if !self.cfg.shadow {
            self.db.wake_due_retry_waits(now_s)?;
        }

        // Build immutable snapshot for pure `decide`.
        let snapshot = WorldSnapshot {
            halts: self.db.spend_halts()?,
            open_intents: self.db.open_intents()?,
            classes: self.db.gpu_classes()?,
            pods: self.db.live_pool_pods()?,
            leases: self.db.active_leases()?,
            jobs: self.db.active_jobs()?,
            operations: self.db.active_operations()?,
            backoffs: self.db.backoffs()?,
            observed_pods,
            list_failing_since: self.list_failing_since,
        };

        // --- 2. DECIDE ---
        let actions = decide(&snapshot, &self.cfg.policy, now);
        let actions_decided = actions.len();

        if self.cfg.shadow {
            if actions.is_empty() {
                log("shadow: tick complete (0 actions)");
            } else {
                for action in &actions {
                    log(format!("shadow: would act -> {action:?}"));
                }
            }
            return Ok(TickOutcome {
                actions_decided,
                virtual_duration: self.clock.monotonic().saturating_duration_since(tick_start),
                heartbeats_sent: 0,
                alarms: std::mem::take(&mut self.alarms),
                shadow: true,
            });
        }

        // --- 3. ACT ---
        let mut heartbeats_sent = 0usize;
        for action in actions {
            let kind = action.label();
            self.boundary("before", kind)?;
            match action {
                Action::Alarm { message } => {
                    log(format!("ALARM: {message}"));
                    self.alarms.push(message);
                }
                Action::CancelJobGiveUp { job_id, reason } => {
                    log(format!("scheduler: cancelling job {job_id}: {reason}"));
                    self.db.update_job_state(
                        &job_id,
                        JobState::Cancelled,
                        None,
                        Some(&reason),
                        now_s,
                    )?;
                }
                Action::MarkPodGone {
                    pod_id,
                    cause,
                    reason,
                } => {
                    self.handle_pod_gone(&pod_id, cause, &reason, now_s)?;
                }
                Action::TerminatePod {
                    pod_id,
                    cause,
                    reason,
                } => {
                    self.handle_terminate_pod(&pod_id, cause, &reason, now_s)?;
                }
                Action::RetryDeletePod { pod_id } => {
                    self.handle_retry_delete(&pod_id, now_s)?;
                }
                Action::FetchBootingEndpoint { pod_id } => {
                    self.handle_fetch_endpoint(&pod_id, now_s)?;
                }
                Action::ProbeBootingPod {
                    pod_id,
                    idle_deadline_at,
                } => {
                    self.handle_probe_booting(&pod_id, idle_deadline_at, now_s)?;
                }
                Action::HeartbeatLease {
                    pod_id,
                    token,
                    new_expires_at,
                } => {
                    if self
                        .db
                        .heartbeat_lease(&pod_id, token, now_s, new_expires_at)?
                    {
                        heartbeats_sent += 1;
                    }
                }
                Action::ReleaseHold {
                    pod_id,
                    job_id,
                    token,
                    idle_deadline_at,
                    reason,
                } => {
                    self.handle_release_hold(
                        &pod_id,
                        &job_id,
                        token,
                        idle_deadline_at,
                        &reason,
                        now_s,
                    )?;
                }
                Action::ReleaseCancelledJob {
                    pod_id,
                    job_id,
                    token,
                    idle_deadline_at,
                    reason,
                } => match self.db.job(&job_id)?.map(|job| job.kind) {
                    Some(JobKind::Bench) => self.release_cancelled_bench(
                        &pod_id,
                        &job_id,
                        token,
                        idle_deadline_at,
                        &reason,
                        now_s,
                    )?,
                    _ => self.handle_release_cancelled_exec(
                        &pod_id,
                        &job_id,
                        token,
                        idle_deadline_at,
                        &reason,
                        now_s,
                    )?,
                },
                Action::AdvanceLeasedJob {
                    pod_id,
                    job_id,
                    token,
                } => match self.db.job(&job_id)?.map(|job| job.kind) {
                    Some(JobKind::Bench) => {
                        self.handle_advance_bench(&pod_id, &job_id, token, now_s)?;
                    }
                    _ => self.handle_advance_exec(&pod_id, &job_id, token, now_s)?,
                },
                Action::ReconcileIdleDeadline {
                    pod_id,
                    idle_deadline_at,
                } => {
                    let key = self.cfg.default_ssh_key.clone();
                    self.handle_reconcile_idle_deadline(&pod_id, idle_deadline_at, &key, now_s)?;
                }
                Action::GrantLease {
                    pod_id,
                    job_id,
                    pod_deadline_at,
                    lease_expires_at,
                } => {
                    self.handle_grant_lease(
                        &pod_id,
                        &job_id,
                        pod_deadline_at,
                        lease_expires_at,
                        now_s,
                    )?;
                }
                Action::CreatePod { class_id, job_id } => {
                    self.handle_create_pod(&class_id, &job_id, now_s)?;
                }
            }
            self.boundary("after", kind)?;
        }

        // --- 4. SETTLE ---
        // A plan whose jobs have all ended and that holds nothing is reconciled against the balance now (design
        // 5.5). This is the drain path for a plan whose client is gone; a plan the client already settled is not
        // in `drained_plans`. The comparison is non-blocking so a lagging charge never stalls the tick: a short
        // balance stays pending here and is polled again on the next tick within `settle_window`.
        self.settle_drained_plans(now_s)?;

        Ok(TickOutcome {
            actions_decided,
            virtual_duration: self.clock.monotonic().saturating_duration_since(tick_start),
            heartbeats_sent,
            alarms: std::mem::take(&mut self.alarms),
            shadow: false,
        })
    }

    /// Reconcile every drained plan's spend (design 5.5). One plan is settled once: the conclusion is recorded in
    /// `state_meta`, so a second pass (or the scheduler after `run` settled) is a no-op. An overspend latches
    /// `mismatch` at once; a balance that trails the ledger is given [`SpendLimits::settle_window`] of ticks for
    /// the charges to post, then latches the same halt. A failed balance read retries inside the window; past the
    /// window, or on a `401`, the settlement is given up: logged as unsettled and concluded, with no halt. The
    /// pending start is in memory: a scheduler restart restarts that plan's window (the plan stays a candidate
    /// while it is not concluded), which can defer the settlement while the window keeps being re-armed.
    fn settle_drained_plans(&mut self, now_s: i64) -> Result<()> {
        let drained = self.db.drained_plans()?;
        let still_drained: HashSet<&str> = drained.iter().map(String::as_str).collect();
        self.settling
            .retain(|plan, _| still_drained.contains(plan.as_str()));
        for plan in drained {
            let new = !self.settling.contains_key(&plan);
            let started = *self
                .settling
                .entry(plan.clone())
                .or_insert_with(|| self.clock.monotonic());
            let waited = self.clock.monotonic().saturating_duration_since(started);
            let window = self.cfg.spend_limits.settle_window;
            let step = match settle_step(
                self.db,
                &self.rp,
                &plan,
                || self.clock.now().as_secs(),
                &self.cfg.spend_limits,
            ) {
                Ok(step) => step,
                Err(SettleError::Other(e)) => return Err(e),
                Err(SettleError::Balance(e)) => {
                    if is_unauthorized(&e) || waited >= window {
                        log(format!("plan {plan} spend not settled: {e:#}"));
                        self.conclude_settlement(&plan, now_s)?;
                    }
                    continue;
                }
            };
            let Some(step) = step else {
                self.conclude_settlement(&plan, now_s)?;
                continue;
            };
            if let Some(reason) = step.mismatch_reason() {
                let short = matches!(step, Reconciliation::Short { .. });
                if short && waited < window {
                    if new {
                        let (delta, ledger) = step.figures();
                        log(format!(
                            "plan {plan}: the balance fell {delta:.2} USD so far against {ledger:.2} USD \
                             in the ledger; waiting up to {}s for charges to post",
                            window.as_secs()
                        ));
                    }
                    continue;
                }
                let reason = format!("plan {plan}: {reason}");
                log(format!("SPEND HALT ({}): {reason}", HaltKind::Mismatch));
                self.db.latch_halt(HaltKind::Mismatch, &reason, now_s)?;
                self.conclude_settlement(&plan, now_s)?;
                continue;
            }
            match step {
                Reconciliation::Postpaid { ledger } => log(format!(
                    "plan {plan} spend settled: the ledger accounts for {ledger:.2} USD (POSTPAID, no \
                     prepaid balance to diff)"
                )),
                _ => {
                    let (delta, ledger) = step.figures();
                    log(format!(
                        "plan {plan} spend settled: the balance fell {delta:.2} USD, the ledger accounts \
                         for {ledger:.2} USD"
                    ));
                }
            }
            self.conclude_settlement(&plan, now_s)?;
        }
        Ok(())
    }

    /// Record `plan`'s drain settlement as concluded and stop polling it.
    fn conclude_settlement(&mut self, plan: &str, now_s: i64) -> Result<()> {
        self.db.conclude_spend_settlement(plan, now_s)?;
        self.settling.remove(plan);
        Ok(())
    }

    /// End every lease on `pod_id` with `cause` (`None`: the pod is retired by policy) and, when no lease held
    /// it, record the cause against the job the pod was rented for.
    fn end_pod_leases(
        &mut self,
        pod_id: &str,
        cause: Option<FailureCause>,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        self.transfers.cancel_pod(pod_id);
        let revoked = self.db.revoke_pod_leases_and_requeue(
            pod_id,
            &LeaseEnd {
                cause: cause.unwrap_or(FailureCause::Retired),
                detail: reason,
            },
            now_s,
        )?;
        if revoked == 0
            && let Some(cause) = cause
        {
            self.db
                .record_pod_fault_for_rented_job(pod_id, cause, reason, now_s)?;
        }
        Ok(())
    }

    fn handle_pod_gone(
        &mut self,
        pod_id: &str,
        cause: FailureCause,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        log(format!(
            "scheduler: pod {pod_id} is gone ({cause}: {reason})"
        ));
        self.end_pod_leases(pod_id, Some(cause), reason, now_s)?;
        self.db
            .mark_pool_pod_terminated(pod_id, reason, false, now_s)?;
        self.db
            .record_pod_event(pod_id, now_s, "terminated", Some(reason))?;
        Ok(())
    }

    /// Terminate a pod: end its leases, mark it `TERMINATING` and send the delete. `cause` is the failure the
    /// pod's job records (`None`: policy retired a healthy pod).
    fn handle_terminate_pod(
        &mut self,
        pod_id: &str,
        cause: Option<FailureCause>,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        let reason = match cause {
            Some(cause) => format!("{cause}: {reason}"),
            None => reason.to_string(),
        };
        // Design 4.6: a probe failure or a host fault remembers this host's key for 24 hours, so the next
        // pod landing on it is discarded at its first probe.
        if matches!(
            cause,
            Some(FailureCause::HostFault | FailureCause::Unhealthy)
        ) {
            self.record_pod_host_key(pod_id, &reason, now_s)?;
        }
        log(format!("scheduler: terminating pod {pod_id}: {reason}"));
        self.end_pod_leases(pod_id, cause, &reason, now_s)?;
        self.db.mark_pool_pod_terminating(pod_id, &reason, now_s)?;
        self.db
            .record_pod_event(pod_id, now_s, "terminating", Some(&reason))?;
        self.send_pod_delete(pod_id, &reason, now_s)
    }

    fn handle_retry_delete(&self, pod_id: &str, now_s: i64) -> Result<()> {
        self.send_pod_delete(pod_id, "deleted on retry", now_s)
    }

    /// Record this pod's host key (design 4.6) when both its ssh host and its probed hardware are known:
    /// a probe failure or a host fault remembers the host for 24 hours. A failure seen before the first
    /// hardware probe has no probed identity to record and records nothing.
    fn record_pod_host_key(&self, pod_id: &str, why: &str, now_s: i64) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let (Some(host), Some(hw)) = (pod.ssh_host.as_deref(), pod.hardware.as_ref()) else {
            return Ok(());
        };
        self.record_host_key(
            &host_key_str(pod.data_center.as_deref(), Some(host), hw),
            why,
            now_s,
        )
    }

    /// Record `key` for 24 hours with the standard log line (design 4.6).
    fn record_host_key(&self, key: &str, why: &str, now_s: i64) -> Result<()> {
        self.db.record_host_key(key, why, now_s)?;
        log(format!(
            "scheduler: host key recorded for 24 h ({why}): {key}"
        ));
        Ok(())
    }

    fn send_pod_delete(&self, pod_id: &str, reason: &str, now_s: i64) -> Result<()> {
        match delete_pod_confirmed(&self.rp, pod_id) {
            Ok(()) => {
                self.db
                    .mark_pool_pod_terminated(pod_id, reason, true, now_s)?;
                self.db
                    .record_pod_event(pod_id, now_s, "terminated", Some(reason))?;
            }
            Err(e) => {
                if is_unauthorized(&e) {
                    let _ = self.db.latch_halt(
                        HaltKind::Key,
                        &format!("RunPod answered 401 deleting pod {pod_id}: {e:#}"),
                        now_s,
                    );
                } else if crate::runpod::api_status(&e) == Some(409) {
                    log(format!(
                        "ALARM: DELETE /v2/pods/{pod_id} answered 409 (cluster member); marking terminated without retry"
                    ));
                    self.db
                        .mark_pool_pod_terminated(pod_id, "409 cluster member", false, now_s)?;
                } else {
                    log(format!(
                        "scheduler: delete pod {pod_id} refused (will retry next tick): {e:#}"
                    ));
                }
            }
        }
        Ok(())
    }

    fn handle_fetch_endpoint(&mut self, pod_id: &str, now_s: i64) -> Result<()> {
        match self.rp.get_pod(pod_id) {
            Ok(pod) => match pod.status {
                PodStatus::Terminated => {
                    self.handle_pod_gone(
                        pod_id,
                        FailureCause::BootFault,
                        "get_pod reported TERMINATED",
                        now_s,
                    )?;
                }
                PodStatus::Exited => {
                    self.handle_terminate_pod(
                        pod_id,
                        Some(FailureCause::BootFault),
                        "get_pod reported EXITED",
                        now_s,
                    )?;
                }
                PodStatus::Error => {
                    self.handle_terminate_pod(
                        pod_id,
                        Some(FailureCause::BootFault),
                        "get_pod reported ERROR",
                        now_s,
                    )?;
                }
                _ => {
                    if let Some((host, port)) = pod.ssh_endpoint() {
                        // Also verify CUDA floor reported by host (design 4.1).
                        if let Some(pool_pod) = self.db.pool_pod(pod_id)?
                            && let Some(class) = self.db.gpu_classes()?.get(&pool_pod.class_id)
                            && let Some(min_cuda_str) = class.min_cuda.as_deref()
                            && let Some(reported) = pod.reported_cuda()
                            && let (Ok(floor), Ok(found)) = (
                                min_cuda_str.parse::<crate::cuda::CudaVersion>(),
                                reported.parse::<crate::cuda::CudaVersion>(),
                            )
                            && found < floor
                        {
                            self.handle_terminate_pod(
                                pod_id,
                                Some(FailureCause::BootFault),
                                &format!("CUDA {found} below floor {floor}"),
                                now_s,
                            )?;
                            return Ok(());
                        }
                        self.db
                            .set_pool_pod_endpoint(pod_id, &host, port, None, now_s)?;
                        self.db.record_pod_event(
                            pod_id,
                            now_s,
                            "ssh_ready",
                            Some(&format!("{host}:{port}")),
                        )?;
                        log(format!(
                            "scheduler: pod {pod_id} SSH endpoint ready at {host}:{port}"
                        ));
                    }
                }
            },
            Err(e) if e.downcast_ref::<PodNotFound>().is_some() => {
                // Ghost pod: 404 on first read -> mark gone cleanly (no double DELETE!).
                self.handle_pod_gone(
                    pod_id,
                    FailureCause::BootFault,
                    "ghost pod (404 on get_pod)",
                    now_s,
                )?;
            }
            Err(e) => {
                if is_unauthorized(&e) {
                    let _ = self.db.latch_halt(
                        HaltKind::Key,
                        &format!("RunPod answered 401 on get_pod {pod_id}: {e:#}"),
                        now_s,
                    );
                } else {
                    log(format!("scheduler: get_pod {pod_id} failed: {e:#}"));
                }
            }
        }
        Ok(())
    }

    fn handle_probe_booting(
        &mut self,
        pod_id: &str,
        idle_deadline_at: i64,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let classes = self.db.gpu_classes()?;
        let min_uplink = classes
            .get(&pod.class_id)
            .map_or(1.0, |c| c.min_uplink_mbps);
        let expected_gpus = classes.get(&pod.class_id).map_or(1, |c| c.gpu_count);
        let shell = self.shells.shell_for(&pod, &self.cfg.default_ssh_key)?;

        // 1. Ping
        if let Err(err) = shell.run(PodOp::Ping, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            let fails = self.db.increment_pool_pod_ssh_fails(pod_id, now_s)?;
            log(format!(
                "scheduler: pod {pod_id} boot SSH ping failed ({fails}/4): {err}"
            ));
            return Ok(());
        }
        // 2. GPU visibility + count
        match shell.run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Gpu { devices }) if devices.len() == expected_gpus as usize => {}
            Ok(PodReply::Gpu { devices }) => {
                let why = format!("expected {expected_gpus} GPUs, found {}", devices.len());
                self.db
                    .record_pod_event(pod_id, now_s, "probe_fail", Some(&why))?;
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &why,
                    now_s,
                );
            }
            Ok(other) => {
                let why = format!("unexpected gpu reply {other:?}");
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &why,
                    now_s,
                );
            }
            Err(err) => {
                self.db
                    .record_pod_event(pod_id, now_s, "probe_fail", Some(&err.to_string()))?;
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &err.to_string(),
                    now_s,
                );
            }
        }
        // 3. Health (VRAM, disk, leftover tmux)
        match shell.run(PodOp::ProbeHealth, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Health(h)) => {
                if h.free_vram_pct < MIN_FREE_VRAM_PCT || !h.active_sessions.is_empty() {
                    let why = format!(
                        "free_vram={:.1}%, active_sessions={:?}",
                        h.free_vram_pct, h.active_sessions
                    );
                    self.db
                        .record_pod_event(pod_id, now_s, "probe_fail", Some(&why))?;
                    return self.handle_terminate_pod(
                        pod_id,
                        Some(FailureCause::Unhealthy),
                        &why,
                        now_s,
                    );
                }
            }
            Ok(other) => {
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &format!("unexpected health reply {other:?}"),
                    now_s,
                );
            }
            Err(err) => {
                self.db
                    .record_pod_event(pod_id, now_s, "probe_fail", Some(&err.to_string()))?;
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &err.to_string(),
                    now_s,
                );
            }
        }
        // 4. Hardware identity
        let hw = match shell.run(PodOp::ProbeHardware, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Hardware(hw)) => hw,
            Ok(other) => {
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &format!("unexpected hardware reply {other:?}"),
                    now_s,
                );
            }
            Err(err) => {
                return self.handle_terminate_pod(
                    pod_id,
                    Some(FailureCause::Unhealthy),
                    &err.to_string(),
                    now_s,
                );
            }
        };
        // 4b. Discard on landing (design 4.6): a pod that landed on a host a probe failure or a host fault
        //     recorded in the last 24 hours is discarded at its first probe and counts as a capacity
        //     miss - never excluded at create (v2 has no machine id and no host-exclusion filter).
        let key = host_key_str(pod.data_center.as_deref(), pod.ssh_host.as_deref(), &hw);
        if let Some(recorded) = self.db.active_host_key(&key, now_s)? {
            let why = format!(
                "landed on a recorded bad host (discarded on landing): {}",
                recorded.reason
            );
            self.db
                .record_pod_event(pod_id, now_s, "host_key_discard", Some(&why))?;
            if let Some(job_id) = pod.created_for_job.as_deref() {
                self.db.record_instant_attempt(
                    job_id,
                    Some(pod_id),
                    now_s,
                    FailureCause::Capacity,
                    &why,
                )?;
            }
            // A capacity miss (design 6.3): the class backs off before it rents the same host again.
            self.db.upsert_backoff(&BackoffRow {
                class_id: pod.class_id.clone(),
                cloud: pod.cloud.clone(),
                next_try_at: now_s + capacity_backoff_secs(0, self.next_jitter_unit()),
                pass: 0,
                same_400_detail: None,
                same_400_passes: 0,
            })?;
            log(format!(
                "scheduler: pod {pod_id} discarded on landing (host key recorded until {}): {key}",
                recorded.until
            ));
            return self.handle_terminate_pod(pod_id, None, &why, now_s);
        }
        // 5. Uplink probe (15 s CDN probe)
        let uplink_mbps =
            match shell.run(PodOp::MeasureUplink, self.clock.deadline(SHORT_OP_TIMEOUT)) {
                Ok(PodReply::Uplink { mbps }) => {
                    if mbps < min_uplink {
                        let why = format!("uplink {mbps:.2} MB/s < {min_uplink:.2} MB/s");
                        self.db
                            .record_pod_event(pod_id, now_s, "probe_fail", Some(&why))?;
                        // Design 4.6: a probe failure records the host key (the hardware is probed
                        // now, though not yet committed to the pod's row).
                        self.record_host_key(&key, &format!("Unhealthy: {why}"), now_s)?;
                        return self.handle_terminate_pod(
                            pod_id,
                            Some(FailureCause::Unhealthy),
                            &why,
                            now_s,
                        );
                    }
                    mbps
                }
                Ok(other) => {
                    let why = format!("unexpected uplink reply {other:?}");
                    self.record_host_key(&key, &format!("Unhealthy: {why}"), now_s)?;
                    return self.handle_terminate_pod(
                        pod_id,
                        Some(FailureCause::Unhealthy),
                        &why,
                        now_s,
                    );
                }
                Err(err) => {
                    let why = err.to_string();
                    self.record_host_key(&key, &format!("Unhealthy: {why}"), now_s)?;
                    return self.handle_terminate_pod(
                        pod_id,
                        Some(FailureCause::Unhealthy),
                        &why,
                        now_s,
                    );
                }
            };

        // 6. Write IDLE pod deadline BEFORE committing IDLE (design 4.5), never extending past ledger.expires_at.
        let mut clamped_idle_dl = idle_deadline_at.min(pod.max_age_at);
        if let Some(lp) = self.db.spend_live_pod(pod_id)? {
            clamped_idle_dl = clamped_idle_dl.min(lp.expires_at);
        }
        if let Err(err) = shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(clamped_idle_dl)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            // Design 4.6: a probe failure records the host key (the hardware is probed above, though
            // not yet committed to the pod's row).
            self.record_host_key(
                &key,
                &format!("Unhealthy: failed to write IDLE deadline: {err}"),
                now_s,
            )?;
            return self.handle_terminate_pod(
                pod_id,
                Some(FailureCause::Unhealthy),
                &format!("failed to write IDLE deadline: {err}"),
                now_s,
            );
        }
        self.db.spend_update_pod_deadline(pod_id, clamped_idle_dl)?;

        self.db.transition_pool_pod_idle(
            pod_id,
            clamped_idle_dl,
            Some(&hw),
            Some(&key),
            Some(uplink_mbps),
            now_s,
        )?;
        self.db.record_pod_event(
            pod_id,
            now_s,
            "probe_ok",
            Some(&format!(
                "uplink={uplink_mbps:.2} MB/s, deadline={clamped_idle_dl}"
            )),
        )?;
        log(format!(
            "scheduler: pod {pod_id} is IDLE (uplink={uplink_mbps:.2} MB/s, deadline={clamped_idle_dl})"
        ));
        Ok(())
    }

    fn probe_before_or_after_lease(
        &self,
        pod: &PoolPod,
        ssh_key: &str,
    ) -> std::result::Result<(), LeaseProbeError> {
        let shell = self
            .shells
            .shell_for(pod, ssh_key)
            .map_err(LeaseProbeError::Shell)?;
        shell
            .run(PodOp::Ping, self.clock.deadline(SHORT_OP_TIMEOUT))
            .map_err(LeaseProbeError::Ping)?;
        let expected_gpus = pod.created_shape.as_ref().map_or(1, |s| s.gpu_count);
        match shell.run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Gpu { devices }) if devices.len() == expected_gpus as usize => {}
            Ok(PodReply::Gpu { devices }) => {
                return Err(LeaseProbeError::GpuCountMismatch {
                    expected: expected_gpus,
                    found: devices.len(),
                });
            }
            Ok(other) => {
                return Err(LeaseProbeError::UnexpectedReply {
                    reply: format!("{other:?}"),
                });
            }
            Err(e) => return Err(LeaseProbeError::Gpu(e)),
        }
        match shell.run(PodOp::ProbeHealth, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Health(h)) => {
                if h.free_vram_pct < MIN_FREE_VRAM_PCT {
                    return Err(LeaseProbeError::LowFreeVram {
                        free_vram_pct: h.free_vram_pct,
                    });
                }
                if !h.active_sessions.is_empty() {
                    return Err(LeaseProbeError::LeftoverSessions {
                        sessions: h.active_sessions,
                    });
                }
                Ok(())
            }
            Ok(other) => Err(LeaseProbeError::UnexpectedReply {
                reply: format!("{other:?}"),
            }),
            Err(e) => Err(LeaseProbeError::Health(e)),
        }
    }

    fn return_pod_to_idle_or_terminate(
        &mut self,
        pod: &PoolPod,
        idle_deadline_at: i64,
        ssh_key: &str,
        now_s: i64,
    ) -> Result<()> {
        if let Err(why) = self.probe_before_or_after_lease(pod, ssh_key) {
            return self.handle_terminate_pod(
                &pod.id,
                Some(FailureCause::Unhealthy),
                &format!("re-probe failed: {why}"),
                now_s,
            );
        }
        let mut clamped_dl = idle_deadline_at.min(pod.max_age_at);
        if let Some(lp) = self.db.spend_live_pod(&pod.id)? {
            clamped_dl = clamped_dl.min(lp.expires_at);
        }
        let shell = self.shells.shell_for(pod, ssh_key)?;
        if let Err(err) = shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(clamped_dl)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            return self.handle_terminate_pod(
                &pod.id,
                Some(FailureCause::Unhealthy),
                &format!("failed to write IDLE deadline on return: {err}"),
                now_s,
            );
        }
        self.db.spend_update_pod_deadline(&pod.id, clamped_dl)?;
        self.db
            .transition_pool_pod_idle(&pod.id, clamped_dl, None, None, None, now_s)?;
        self.db.record_pod_event(
            &pod.id,
            now_s,
            "released",
            Some(&format!("idle_deadline={clamped_dl}")),
        )?;
        log(format!(
            "scheduler: pod {} returned to IDLE (deadline={clamped_dl})",
            pod.id
        ));
        Ok(())
    }

    fn handle_reconcile_idle_deadline(
        &mut self,
        pod_id: &str,
        idle_deadline_at: i64,
        ssh_key: &str,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let clamped_dl = idle_deadline_at.min(pod.max_age_at);
        let shell = self.shells.shell_for(&pod, ssh_key)?;
        if let Err(err) = shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(clamped_dl)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            return self.handle_terminate_pod(
                pod_id,
                Some(FailureCause::Unhealthy),
                &format!("failed to reconcile IDLE deadline: {err}"),
                now_s,
            );
        }
        self.db.spend_update_pod_deadline(pod_id, clamped_dl)?;
        self.db
            .transition_pool_pod_idle(pod_id, clamped_dl, None, None, None, now_s)?;
        log(format!(
            "scheduler: reconciled IDLE pod {pod_id} deadline down to {clamped_dl}"
        ));
        Ok(())
    }

    fn handle_grant_lease(
        &mut self,
        pod_id: &str,
        job_id: &str,
        pod_deadline_at: i64,
        lease_expires_at: i64,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let Some(job) = self.db.job(job_id)? else {
            return Ok(());
        };
        let classes = self.db.gpu_classes()?;
        let class_cfg = classes.get(&pod.class_id);
        if let Some(why) = pod.shape_mismatch(class_cfg) {
            return self.handle_terminate_pod(pod_id, None, &why, now_s);
        }
        if !pod_fits_price_cap(&pod, class_cfg, &job) {
            log(format!(
                "scheduler: refusing to lease pod {pod_id} ({:?}/h) to job {job_id} (cap={:?}/h)",
                pod.cost_per_hr,
                effective_job_price_cap(class_cfg, &job)
            ));
            return Ok(());
        }
        let ssh_key = self.job_ssh_key(&job);

        // 1. Pre-lease probe (design 4.1).
        if let Err(why) = self.probe_before_or_after_lease(&pod, &ssh_key) {
            self.db.record_instant_attempt(
                job_id,
                Some(pod_id),
                now_s,
                FailureCause::Unhealthy,
                &format!("pre-lease probe failed: {why}"),
            )?;
            // Design 4.6: this probe failure records the host key too.
            self.record_pod_host_key(
                pod_id,
                &format!("Unhealthy: pre-lease probe failed: {why}"),
                now_s,
            )?;
            return self.handle_terminate_pod(
                pod_id,
                None,
                &format!("Unhealthy: pre-lease probe failed: {why}"),
                now_s,
            );
        }

        // 2. Admit spend through SpendGuard (invariant 4: halt clear, live balance, plan budget, reserve, burn).
        let clock_for_guard = Arc::clone(&self.clock);
        let guard = SpendGuard::new(
            self.rp.clone(),
            self.db,
            SpendPolicy {
                budget_usd: job.budget_usd,
                max_burn_usd_per_hour: job.max_burn_usd_per_hour,
                max_pod_age: Duration::from_secs((pod.max_age_at - pod.created_at).max(60) as u64),
            },
            self.cfg.spend_limits,
            move || clock_for_guard.now().as_secs(),
        );
        let admitted_deadline = match guard.admit_pool_deadline(
            pod_id,
            &job.plan_id,
            pod_deadline_at,
            pod.max_age_at,
        )? {
            Ok(dl) => dl,
            Err(SpendRefusal::Halted(halts)) => {
                log(format!(
                    "scheduler: lease for job {job_id} refused (halted: {})",
                    crate::runpod::format_halts(&halts)
                ));
                return Ok(());
            }
            Err(
                refusal @ (SpendRefusal::PodAgeExceeded { .. } | SpendRefusal::NoPodPrice { .. }),
            ) => {
                // Pod-scoped refusal (aged-out or missing ledger row): terminate the pod and leave the healthy
                // job `Queued` so the scheduler provisions a fresh pod.
                return self.handle_terminate_pod(
                    pod_id,
                    None,
                    &format!("pod not leasable: {refusal}"),
                    now_s,
                );
            }
            Err(refusal) => {
                let reason = format!("lease refused by spend guard: {refusal}");
                log(format!("scheduler: blocking job {job_id}: {reason}"));
                self.db
                    .update_job_state(job_id, JobState::Blocked, None, Some(&reason), now_s)?;
                return Ok(());
            }
        };

        // 3. Commit lease atomically BEFORE extending `/run/poot/deadline` so a crash never leaves an `IDLE`
        //    pod carrying a `LEASED` deadline (SC-014); if `WriteDeadline` fails below, we revoke & terminate.
        let holder = match job.kind {
            JobKind::Hold => None,
            JobKind::Exec | JobKind::Bench => self.owner.as_ref(),
        };
        let Some(token) = self.db.grant_lease(&NewLease {
            pod_id,
            job_id,
            kind: job.kind,
            holder,
            granted_at: now_s,
            lease_expires_at,
            pod_deadline_at: admitted_deadline,
        })?
        else {
            // Pod or job state raced; reconcile pod's IDLE deadline back down if needed.
            let idle_ttl = self
                .db
                .gpu_classes()?
                .get(&pod.class_id)
                .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
            let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
            return self.handle_reconcile_idle_deadline(pod_id, idle_dl, &ssh_key, now_s);
        };

        self.db.open_job_attempt(&NewAttempt {
            job_id,
            pod_id: Some(pod_id),
            lease_token: Some(token),
            host_identity: pod.hardware.as_ref(),
            started_at: now_s,
        })?;

        // 4. Write leased pod deadline on the pod; on failure revoke lease (requeueing job) and terminate pod.
        let shell = self.shells.shell_for(&pod, &ssh_key)?;
        if let Err(err) = shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(admitted_deadline)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            return self.handle_terminate_pod(
                pod_id,
                Some(FailureCause::PodLost),
                &format!("failed to write leased pod deadline: {err}"),
                now_s,
            );
        }

        self.db.record_pod_event(
            pod_id,
            now_s,
            "leased",
            Some(&format!(
                "token={token} job={job_id} deadline={admitted_deadline}"
            )),
        )?;
        log(format!(
            "scheduler: granted lease {token} on pod {pod_id} to {} job {job_id} (deadline={admitted_deadline}, expiry={lease_expires_at})",
            job.kind.as_str()
        ));
        Ok(())
    }

    fn handle_release_hold(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        idle_deadline_at: i64,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let ssh_key = self
            .db
            .job(job_id)?
            .map(|j| self.job_ssh_key(&j))
            .unwrap_or_else(|| self.cfg.default_ssh_key.clone());
        self.db
            .end_lease(pod_id, token, LeaseState::Released, reason, now_s)?;
        self.finish_attempt(job_id, token, None, reason, now_s)?;
        self.db
            .update_job_state(job_id, JobState::Done, Some(0), Some(reason), now_s)?;
        log(format!(
            "scheduler: released hold lease {token} (job {job_id}) on pod {pod_id}: {reason}"
        ));
        self.return_pod_to_idle_or_terminate(&pod, idle_deadline_at, &ssh_key, now_s)
    }

    fn handle_create_pod(&mut self, class_id: &str, job_id: &str, now_s: i64) -> Result<()> {
        let classes = self.db.gpu_classes()?;
        let Some(class) = classes.get(class_id) else {
            return Ok(());
        };
        let Some(job) = self.db.job(job_id)? else {
            return Ok(());
        };
        let owner = self.db.pod_owner_prefix()?;
        let backoffs = self.db.backoffs()?;
        let catalog = self.rp.gpu_catalog().ok();

        let max_age_at = now_s + class.max_age_secs.min(super::decide::DEFAULT_MAX_AGE_SECS);
        let boot_dl = boot_pod_deadline(now_s, class.boot_deadline_secs, max_age_at);
        let boot_window = Duration::from_secs((boot_dl - now_s).max(60) as u64);

        let clock_for_guard = Arc::clone(&self.clock);
        let guard = SpendGuard::new(
            self.rp.clone(),
            self.db,
            SpendPolicy {
                budget_usd: job.budget_usd,
                max_burn_usd_per_hour: job.max_burn_usd_per_hour,
                max_pod_age: boot_window,
            },
            self.cfg.spend_limits,
            move || clock_for_guard.now().as_secs(),
        );

        let mut env = class.env.clone();
        env.entry("NVIDIA_DRIVER_CAPABILITIES".to_string())
            .or_insert_with(|| "compute,utility,graphics".to_string());
        if !self.cfg.default_pubkey.is_empty() {
            env.insert("PUBLIC_KEY".to_string(), self.cfg.default_pubkey.clone());
        }
        env.insert("POOT_DEADLINE_UNIX".to_string(), boot_dl.to_string());
        env.insert("POOT_MAX_AGE_UNIX".to_string(), max_age_at.to_string());

        let dc_refs: Vec<&str> = class.data_centers.iter().map(String::as_str).collect();
        let pinned_dc = (dc_refs.len() == 1).then(|| dc_refs[0]);
        let min_cuda_wire = class.min_cuda.as_deref().and_then(|raw| {
            raw.parse::<crate::cuda::CudaVersion>()
                .ok()
                .map(crate::cuda::CudaVersion::major_minor)
        });

        let effective_price_cap = effective_job_price_cap(Some(class), &job);
        let mut capacity_clouds: Vec<String> = Vec::new();
        let mut last_400_detail: Option<String> = None;

        for cloud_type in class.cloud_types() {
            let cloud_str = cloud_type.to_string();
            if backoffs
                .get(&(class_id.to_string(), cloud_str.clone()))
                .is_some_and(|b| now_s < b.next_try_at)
            {
                continue;
            }
            for gpu_raw in &class.gpu_types {
                let gpu_id = normalize_gpu_type_id(gpu_raw);
                // Pre-check catalog price against effective cap before hitting SpendGuard/RunPod.
                if let (Some(cat), Some(cap)) = (&catalog, effective_price_cap) {
                    match cat.price(gpu_id, cloud_type, class.gpu_count) {
                        CatalogPrice::PerHour(price) if price > cap + 1e-9 => {
                            capacity_clouds.push(cloud_str.clone());
                            continue;
                        }
                        CatalogPrice::NotOffered => {
                            capacity_clouds.push(cloud_str.clone());
                            continue;
                        }
                        _ => {}
                    }
                }
                let spec = CreateSpec {
                    owner: &owner,
                    run_id: &job.plan_id,
                    class: class_id,
                    image: &class.image,
                    gpu_type_id: gpu_id,
                    cloud_type,
                    gpu_count: class.gpu_count,
                    container_disk_gb: class.container_disk_gb,
                    ports: &["22/tcp"],
                    env: &env,
                    network_volume_id: None,
                    data_center_ids: &dc_refs,
                    min_cuda_version: min_cuda_wire.as_deref(),
                };
                match guard.create_pod(&spec) {
                    Ok(pod) => {
                        let clamped_boot = class.boot_deadline_secs.clamp(
                            super::decide::MIN_BOOT_DEADLINE_SECS,
                            super::decide::MAX_BOOT_DEADLINE_SECS,
                        );
                        // Post-create backstop: delete immediately if reported price exceeds effective cap.
                        if let (Some(cap), Some(actual)) = (effective_price_cap, pod.cost_per_hr)
                            && actual > cap + 1e-9
                        {
                            log(format!(
                                "scheduler: deleting newly created pod {} ({gpu_id}, {cloud_str}): reported ${actual:.3}/h exceeds cap ${cap:.3}/h",
                                pod.id
                            ));
                            self.db.insert_pool_pod(
                                &NewPoolPod {
                                    id: &pod.id,
                                    intent_id: None,
                                    class_id,
                                    gpu_type: gpu_id,
                                    cloud: &cloud_str,
                                    data_center: pinned_dc,
                                    cost_per_hr: pod.cost_per_hr,
                                    image: &class.image,
                                    created_at: now_s,
                                    deadline_at: boot_dl,
                                    max_age_at,
                                    boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
                                    for_job: Some(job_id),
                                },
                                now_s,
                            )?;
                            self.handle_terminate_pod(
                                &pod.id,
                                None,
                                &format!("over price cap (${actual:.3}/h > ${cap:.3}/h)"),
                                now_s,
                            )?;
                            capacity_clouds.push(cloud_str.clone());
                            continue;
                        }
                        // Post-create CUDA floor verification: if RunPod already reported a host CUDA version
                        // below `class.min_cuda`, terminate the pod immediately as a capacity miss.
                        if let Some(min_cuda_str) = class.min_cuda.as_deref()
                            && let Some(reported) = pod.reported_cuda()
                            && let (Ok(floor), Ok(found)) = (
                                min_cuda_str.parse::<crate::cuda::CudaVersion>(),
                                reported.parse::<crate::cuda::CudaVersion>(),
                            )
                            && found < floor
                        {
                            log(format!(
                                "scheduler: deleting newly created pod {} ({gpu_id}, {cloud_str}): reported CUDA {found} below floor {floor}",
                                pod.id
                            ));
                            self.db.insert_pool_pod(
                                &NewPoolPod {
                                    id: &pod.id,
                                    intent_id: None,
                                    class_id,
                                    gpu_type: gpu_id,
                                    cloud: &cloud_str,
                                    data_center: pinned_dc,
                                    cost_per_hr: pod.cost_per_hr,
                                    image: &class.image,
                                    created_at: now_s,
                                    deadline_at: boot_dl,
                                    max_age_at,
                                    boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
                                    for_job: Some(job_id),
                                },
                                now_s,
                            )?;
                            self.handle_terminate_pod(
                                &pod.id,
                                Some(FailureCause::BootFault),
                                &format!("CUDA {found} below floor {floor}"),
                                now_s,
                            )?;
                            capacity_clouds.push(cloud_str.clone());
                            continue;
                        }
                        self.db.clear_class_backoff(class_id)?;
                        self.db.insert_pool_pod(
                            &NewPoolPod {
                                id: &pod.id,
                                intent_id: None,
                                class_id,
                                gpu_type: gpu_id,
                                cloud: &cloud_str,
                                data_center: pinned_dc,
                                cost_per_hr: pod.cost_per_hr,
                                image: &class.image,
                                created_at: now_s,
                                deadline_at: boot_dl,
                                max_age_at,
                                boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
                                for_job: Some(job_id),
                            },
                            now_s,
                        )?;
                        self.db.record_pod_event(
                            &pod.id,
                            now_s,
                            "created",
                            Some(&format!("{gpu_id} {cloud_str} deadline={boot_dl}")),
                        )?;
                        log(format!(
                            "scheduler: created pool pod {} for class {class_id} ({gpu_id}, {cloud_str}, deadline={boot_dl})",
                            pod.id
                        ));
                        return Ok(());
                    }
                    Err(e) if e.downcast_ref::<CreateHold>().is_some() => {
                        log(format!(
                            "scheduler: class {class_id} held on ambiguous create: {e:#}"
                        ));
                        return Ok(());
                    }
                    Err(e) if e.downcast_ref::<CandidateDenied>().is_some() => {
                        log(format!(
                            "scheduler: skipping denied candidate ({gpu_id}, {cloud_str}): {e:#}"
                        ));
                        continue;
                    }
                    Err(e) if is_rate_limited(&e) => {
                        // Design 6.1: 429 paused the whole client; no class backoff recorded.
                        return Ok(());
                    }
                    Err(e) if e.downcast_ref::<SpendRefusal>().is_some() => {
                        let refusal = e.downcast_ref::<SpendRefusal>().unwrap();
                        match refusal {
                            SpendRefusal::NoCatalogPrice { .. } => {
                                capacity_clouds.push(cloud_str.clone());
                                continue;
                            }
                            SpendRefusal::Halted(_) | SpendRefusal::Breaker(_) => {
                                // Design 4.2: a job the budget, a halt or a refused class stops is BLOCKED -
                                // visible, not failed, and it stops asking for a create every tick.
                                let why = format!("create refused ({refusal})");
                                log(format!("scheduler: blocking job {job_id}: {why}"));
                                self.db.update_job_state(
                                    job_id,
                                    JobState::Blocked,
                                    None,
                                    Some(&why),
                                    now_s,
                                )?;
                                return Ok(());
                            }
                            SpendRefusal::NoPodPrice { .. } => {
                                log(format!("scheduler: create refused ({refusal})"));
                                return Ok(());
                            }
                            _ => {
                                let why = format!("create refused by spend guard: {refusal}");
                                log(format!("scheduler: blocking job {job_id}: {why}"));
                                self.db.update_job_state(
                                    job_id,
                                    JobState::Blocked,
                                    None,
                                    Some(&why),
                                    now_s,
                                )?;
                                return Ok(());
                            }
                        }
                    }
                    Err(e) => {
                        if let Some(ce) = e.downcast_ref::<CreateError>()
                            && ce.status == 400
                        {
                            last_400_detail = Some(ce.body.clone());
                            capacity_clouds.push(cloud_str.clone());
                            continue;
                        }
                        log(format!(
                            "scheduler: create failed for class {class_id} ({gpu_id}, {cloud_str}): {e:#}"
                        ));
                        capacity_clouds.push(cloud_str.clone());
                    }
                }
            }
        }

        // Record per-(class, cloud) backoff when candidates saw capacity misses.
        capacity_clouds.sort();
        capacity_clouds.dedup();
        if !capacity_clouds.is_empty() {
            self.db.record_instant_attempt(
                job_id,
                None,
                now_s,
                FailureCause::Capacity,
                &format!("no capacity in {}", capacity_clouds.join(", ")),
            )?;
        }
        for cloud in capacity_clouds {
            let prev = backoffs.get(&(class_id.to_string(), cloud.clone()));
            let pass = prev.map_or(0, |b| b.pass.saturating_add(1));
            let jitter = self.next_jitter_unit();
            let delay = capacity_backoff_secs(pass, jitter);
            let same_400_passes = match (
                prev.and_then(|b| b.same_400_detail.as_deref()),
                last_400_detail.as_deref(),
            ) {
                (Some(prev_d), Some(cur_d)) if prev_d == cur_d => {
                    prev.map_or(1, |b| b.same_400_passes.saturating_add(1))
                }
                (_, Some(_)) => 1,
                _ => 0,
            };
            if same_400_passes >= 3 {
                log(format!(
                    "ALARM: class {class_id} ({cloud}) answered 400 with the same detail for {same_400_passes} passes (check request): {:?}",
                    last_400_detail
                ));
            }
            self.db.upsert_backoff(&BackoffRow {
                class_id: class_id.to_string(),
                cloud,
                next_try_at: now_s + delay,
                pass,
                same_400_detail: last_400_detail.clone(),
                same_400_passes,
            })?;
        }
        Ok(())
    }

    /// Close the open attempt of lease `token` as an outcome the job itself decided: `cause` `None` is a normal
    /// end, a cause is the failure it ended with (design 6.3). Not charged here: charged failures go through
    /// [`Db::charge_job`] where the engine decides them.
    fn finish_attempt(
        &self,
        job_id: &str,
        token: i64,
        cause: Option<FailureCause>,
        detail: &str,
        now_s: i64,
    ) -> Result<()> {
        if let Some(attempt) = self.db.open_attempt_for_lease(job_id, token)? {
            self.db.close_job_attempt(
                attempt.id,
                &AttemptEnd {
                    ended_at: now_s,
                    repeats_gathered: attempt.repeats_gathered,
                    cause,
                    detail: Some(detail),
                    charged: false,
                    failure_key: None,
                },
            )?;
        }
        Ok(())
    }

    fn job_ssh_key(&self, job: &PoolJob) -> String {
        match job.kind {
            JobKind::Exec => job
                .exec_payload()
                .ok()
                .map(|p| p.ssh_key)
                .filter(|k| !k.is_empty())
                .unwrap_or_else(|| self.cfg.default_ssh_key.clone()),
            JobKind::Hold => job
                .hold_payload()
                .ok()
                .map(|p| p.ssh_key)
                .filter(|k| !k.is_empty())
                .unwrap_or_else(|| self.cfg.default_ssh_key.clone()),
            JobKind::Bench => job
                .bench_payload()
                .ok()
                .map(|p| p.ssh_key)
                .filter(|k| !k.is_empty())
                .unwrap_or_else(|| self.cfg.default_ssh_key.clone()),
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum LeaseProbeError {
    #[error("shell probe failed")]
    Shell(#[source] anyhow::Error),
    #[error("ping failed")]
    Ping(#[source] PodError),
    #[error("gpu probe failed")]
    Gpu(#[source] PodError),
    #[error("expected {expected} GPUs, found {found}")]
    GpuCountMismatch { expected: u32, found: usize },
    #[error("health probe failed")]
    Health(#[source] PodError),
    #[error("free VRAM {free_vram_pct:.1}% < {MIN_FREE_VRAM_PCT}%")]
    LowFreeVram { free_vram_pct: f64 },
    #[error("leftover tmux sessions: {sessions:?}")]
    LeftoverSessions { sessions: Vec<String> },
    #[error("unexpected health reply: {reply}")]
    UnexpectedReply { reply: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{JobKind, JobState, NewIntent, PoolJob};
    use crate::runpod::{BillingBalance, BillingMode};
    use crate::scheduler::transfers::{FetchJob, TransferStatus, UploadJob};
    use crate::sim::mock_v2::SimEnv;
    use crate::sim::world::{SimWorld, WorldFault};

    /// The scheduler's drain settle only needs a store and a provider, so its shells and transfers never run.
    struct NoShells;
    impl PodShellFactory for NoShells {
        fn shell_for(&self, _pod: &PoolPod, _ssh_key: &str) -> Result<Box<dyn PodShell>> {
            anyhow::bail!("no shell in a drain-settle test")
        }

        fn transfer_endpoint(
            &self,
            _pod: &PoolPod,
            _ssh_key: &str,
        ) -> Option<(String, u16, String, PathBuf)> {
            None
        }
    }

    struct NoTransfers;
    impl TransferPool for NoTransfers {
        fn enqueue_upload(&mut self, _job: UploadJob, _now: Tick) {}
        fn enqueue_fetch(&mut self, _job: FetchJob, _now: Tick) {}
        fn cancel(&mut self, _db_op_id: i64) {}
        fn cancel_pod(&mut self, _pod_id: &str) {}
        fn poll(&mut self, _now: Tick) -> HashMap<i64, TransferStatus> {
            HashMap::new()
        }
    }

    fn done_job(plan: &str) -> PoolJob {
        PoolJob {
            id: format!("{plan}-1"),
            plan_id: plan.to_string(),
            kind: JobKind::Exec,
            class_id: "class".to_string(),
            state: JobState::Done,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 60,
            budget_s: 60,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: 0,
            updated_at: 0,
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

    /// A drained plan with a 1.00 USD deleted-pod ledger span and a 10.00 USD balance baseline. The caller sets
    /// the account balance to make the delta agree, fall short or overshoot that ledger.
    fn drained_plan(db: &Db, plan: &str) {
        let baseline = BillingBalance {
            amount: 10.0,
            mode: BillingMode::Prepaid,
        };
        db.insert_budget(plan, 5.0, 2.0, 0, Some((&baseline, 0)))
            .unwrap();
        db.insert_job(&done_job(plan)).unwrap();
        let id = db
            .insert_intent(
                &NewIntent {
                    plan_id: plan,
                    class: "class",
                    gpu: "gpu",
                    cloud: "COMMUNITY",
                    rate: 3.6,
                    expires_at: 1000,
                },
                0,
            )
            .unwrap();
        let pod = format!("pod-{plan}");
        db.intent_created(id, &pod, 3.6, 0).unwrap();
        db.pod_confirmed_deleted(&pod, 1000).unwrap();
    }

    fn scheduler<'a>(db: &'a Db, world: &Arc<SimWorld>, env: &SimEnv) -> Scheduler<'a> {
        let owner = ExecOwner {
            pid: 1,
            hostname: "test-host".to_string(),
            boot_id: "test-boot".to_string(),
            pid_ns: "test-ns".to_string(),
            start_ticks: "1".to_string(),
        };
        Scheduler::new(
            db,
            env.client().unwrap(),
            Arc::new(world.clock()),
            Box::new(NoShells),
            Box::new(NoTransfers),
            Some(owner),
            SchedulerConfig {
                identity_check: |_, _| Ok(Vec::new()),
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: "ssh-ed25519 SIM".to_string(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits {
                    settle_window: Duration::from_secs(60),
                    settle_poll: Duration::from_secs(15),
                    ..SpendLimits::STANDARD
                },
            },
            1,
        )
    }

    /// POOT-1739 (review finding 1): a balance that trails the ledger is held pending across ticks, not halted,
    /// and the settlement concludes once the charge posts inside `settle_window`. The 10 s tick below is shorter
    /// than `settle_poll` (15 s), pinning that the drain path polls once per tick.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: invert `waited < window` to `waited > window` in
    /// `settle_drained_plans` -> `SPEND HALT (mismatch): plan run-lag: the balance fell by 0.60 USD but the ledger
    /// accounts for 1.00 (tolerance 0.10)` and `a short balance inside the window must not halt`.
    #[test]
    fn a_lagging_balance_is_polled_until_it_catches_up_inside_the_window() {
        let world = Arc::new(SimWorld::new(1, 10.0));
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        drained_plan(&db, "run-lag");
        let mut scheduler = scheduler(&db, &world, &env);

        // Delta 0.60 against the 1.00 ledger: short, inside the tolerance's other side.
        world.state().balance_usd = 9.4;
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(
            db.spend_halts().unwrap().is_empty(),
            "a short balance inside the window must not halt"
        );
        assert!(!db.spend_settlement_concluded("run-lag").unwrap());
        assert!(scheduler.settling.contains_key("run-lag"));

        // One 10 s tick later it is still pending: the cadence is the tick, not `settle_poll`.
        world.clock().advance(Duration::from_secs(10));
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(db.spend_halts().unwrap().is_empty());

        // The charge posts: the balance now agrees with the ledger and the settlement concludes.
        world.state().balance_usd = 9.0;
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(db.spend_halts().unwrap().is_empty());
        assert!(db.spend_settlement_concluded("run-lag").unwrap());
        assert!(scheduler.settling.is_empty());
    }

    /// POOT-1739 (review finding 1): a short balance that has not caught up when `settle_window` ends latches
    /// one `mismatch` halt, with the comparison's figures, and a later pass adds no second one.
    ///
    /// The same inverted-window mutation as the test above makes the first (in-window) pass latch and the test's
    /// `spend_halts().is_empty()` assertion fail.
    #[test]
    fn a_short_balance_past_the_settle_window_latches_one_mismatch() {
        let world = Arc::new(SimWorld::new(1, 10.0));
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        drained_plan(&db, "run-late");
        let mut scheduler = scheduler(&db, &world, &env);

        world.state().balance_usd = 9.4;
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(db.spend_halts().unwrap().is_empty());

        world.clock().advance(Duration::from_secs(61));
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        let halts = db.spend_halts().unwrap();
        assert_eq!(halts.len(), 1, "{halts:?}");
        assert_eq!(halts[0].kind, HaltKind::Mismatch);
        assert!(
            halts[0].reason.contains("the balance fell by 0.60 USD"),
            "{}",
            halts[0].reason
        );
        assert!(
            halts[0].reason.starts_with("plan run-late: "),
            "the latched reason names the plan: {}",
            halts[0].reason
        );
        assert!(db.spend_settlement_concluded("run-late").unwrap());

        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert_eq!(db.spend_halts().unwrap().len(), 1);
    }

    /// POOT-1739 (review finding 1): an unreadable balance inside the window is retried and is not concluded;
    /// the next readable, agreeing read concludes without a halt.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: return the balance error as `SettleError::Other` from
    /// `settle_step` (or rethrow it from the scheduler's `Balance` arm) -> `called Result::unwrap() on an Err
    /// value: balance after the drain / Caused by: balance failed (503): Service Unavailable: billing
    /// unavailable`.
    #[test]
    fn an_unreadable_balance_is_retried_and_not_concluded() {
        let world = Arc::new(SimWorld::new(1, 10.0));
        world.add_fault(WorldFault::HttpStatus {
            at_secs: 0,
            method: "GET".to_string(),
            path_prefix: "/v2/billing/balance".to_string(),
            status: 503,
            remaining: 1,
            detail: "billing unavailable".to_string(),
        });
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        drained_plan(&db, "run-flaky");
        let mut scheduler = scheduler(&db, &world, &env);

        world.state().balance_usd = 9.0;
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(
            db.spend_halts().unwrap().is_empty(),
            "an unreadable balance must not latch a halt"
        );
        assert!(!db.spend_settlement_concluded("run-flaky").unwrap());
        assert!(scheduler.settling.contains_key("run-flaky"));

        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(db.spend_halts().unwrap().is_empty());
        assert!(db.spend_settlement_concluded("run-flaky").unwrap());
    }

    /// POOT-1739 (review finding 1): an unreadable balance past `settle_window` is given up: the plan is
    /// logged as unsettled and concluded, with no halt, and nothing is left to settle.
    ///
    /// Mutation shown RED and restored GREEN: drop the `waited >= window` arm of the `Balance` case in
    /// `settle_drained_plans` -> the plan stays in `scheduler.settling` and the concluded assertion fails.
    #[test]
    fn an_unreadable_balance_past_the_settle_window_is_given_up_without_a_halt() {
        let world = Arc::new(SimWorld::new(1, 10.0));
        world.add_fault(WorldFault::HttpStatus {
            at_secs: 0,
            method: "GET".to_string(),
            path_prefix: "/v2/billing/balance".to_string(),
            status: 503,
            remaining: 5,
            detail: "billing unavailable".to_string(),
        });
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        drained_plan(&db, "run-blind");
        let mut scheduler = scheduler(&db, &world, &env);

        world.state().balance_usd = 9.0;
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(db.spend_halts().unwrap().is_empty());
        assert!(!db.spend_settlement_concluded("run-blind").unwrap());

        // Past the window the balance is still unreadable: the settlement is given up, not halted.
        world.clock().advance(Duration::from_secs(61));
        scheduler
            .settle_drained_plans(world.clock().now().as_secs())
            .unwrap();
        assert!(
            db.spend_halts().unwrap().is_empty(),
            "a plan whose balance never became readable is given up, not halted"
        );
        assert!(db.spend_settlement_concluded("run-blind").unwrap());
        assert!(scheduler.settling.is_empty());
    }
}
