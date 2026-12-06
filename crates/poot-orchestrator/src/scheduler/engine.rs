//! Single-threaded pool scheduler loop: Observe -> Decide -> Act (ADR-0121 stage 2, design 4.1-4.5, 5).
//!
//! All time reads and waits go through [`Clock`] (zero direct `SystemTime::now`, `Instant::now`, or
//! `std::thread::sleep` calls; enforced by `clippy.toml` `disallowed-methods`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};

use crate::clock::{Clock, Timestamp};
use crate::db::pool::{NewLease, NewOperation, NewPoolPod};
use crate::db::runs::OwnerLiveness;
use crate::db::{
    BackoffRow, Db, ExecOwner, HaltKind, JobKind, JobState, LeaseState, OperationKind,
    OperationState, PoolJob, PoolPod, PoolPodState,
};
use crate::logging::log;
use crate::runpod::{
    CandidateDenied, CatalogPrice, CreateError, CreateHold, CreateSpec, PodNotFound, PodStatus,
    RunPod, SpendGuard, SpendLimits, SpendPolicy, SpendRefusal, check_account_burn_violation,
    is_rate_limited, is_unauthorized, normalize_gpu_type_id, resolve_intents,
};
use crate::shell::{
    Detached, PodError, PodOp, PodReply, PodShell, SessionState, SshShell, shell_quote,
};
use crate::ssh;
use crate::workflow::{PodCreate, delete_pod_confirmed, reconcile_listed};

use super::decide::{
    Action, MIN_FREE_VRAM_PCT, ObservedPod, SchedulerPolicy, WorldSnapshot, boot_pod_deadline,
    capacity_backoff_secs, decide, idle_pod_deadline,
};
use super::leader::{LeaderAcquire, acquire_leader, release_leader, renew_leader};
use super::transfers::{TransferPool, TransferStatus, UploadJob};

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

/// Summary of one [`Scheduler::tick`] execution.
#[derive(Debug, Clone)]
pub(crate) struct TickOutcome {
    pub(crate) actions_decided: usize,
    pub(crate) virtual_duration: Duration,
    pub(crate) heartbeats_sent: usize,
    pub(crate) shadow: bool,
}

/// Configuration for a [`Scheduler`] instance.
#[derive(Debug, Clone)]
pub(crate) struct SchedulerConfig {
    pub(crate) shadow: bool,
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
                    "pod missing or terminated before scheduler takeover",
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
            let session_name = format!("exec-{}", lease.token);
            let still_running = self
                .shells
                .shell_for(&pod, &self.cfg.default_ssh_key)
                .ok()
                .and_then(|sh| {
                    sh.run(
                        PodOp::SessionStatus(&session_name),
                        self.clock.deadline(SHORT_OP_TIMEOUT),
                    )
                    .ok()
                })
                .is_some_and(|reply| {
                    matches!(reply, PodReply::SessionStatus(SessionState::Running))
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
                self.db.end_lease(
                    &lease.pod_id,
                    lease.token,
                    LeaseState::Expired,
                    "orphaned on scheduler restart",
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
                let default_key = self.cfg.default_ssh_key.clone();
                self.return_pod_to_idle_or_terminate(&pod, idle_dl, &default_key, now_s)?;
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
            is_leader: true,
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
                shadow: true,
            });
        }

        // --- 3. ACT ---
        let mut heartbeats_sent = 0usize;
        for action in actions {
            match action {
                Action::Alarm { message } => {
                    log(format!("ALARM: {message}"));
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
                Action::MarkPodGone { pod_id, reason } => {
                    self.handle_pod_gone(&pod_id, &reason, now_s)?;
                }
                Action::TerminatePod { pod_id, reason } => {
                    self.handle_terminate_pod(&pod_id, &reason, now_s)?;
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
                Action::ReleaseCancelledExec {
                    pod_id,
                    job_id,
                    token,
                    idle_deadline_at,
                    reason,
                } => {
                    self.handle_release_cancelled_exec(
                        &pod_id,
                        &job_id,
                        token,
                        idle_deadline_at,
                        &reason,
                        now_s,
                    )?;
                }
                Action::AdvanceExecJob {
                    pod_id,
                    job_id,
                    token,
                } => {
                    self.handle_advance_exec(&pod_id, &job_id, token, now_s)?;
                }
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
        }

        Ok(TickOutcome {
            actions_decided,
            virtual_duration: self.clock.monotonic().saturating_duration_since(tick_start),
            heartbeats_sent,
            shadow: false,
        })
    }

    fn revoke_pod_leases_and_requeue(&self, pod_id: &str, reason: &str, now_s: i64) -> Result<()> {
        let _ = self
            .db
            .revoke_pod_leases_and_requeue(pod_id, reason, now_s)?;
        Ok(())
    }

    fn handle_pod_gone(&mut self, pod_id: &str, reason: &str, now_s: i64) -> Result<()> {
        log(format!("scheduler: pod {pod_id} is gone ({reason})"));
        self.transfers.cancel_pod(pod_id);
        self.revoke_pod_leases_and_requeue(pod_id, reason, now_s)?;
        self.db
            .mark_pool_pod_terminated(pod_id, reason, false, now_s)?;
        self.db
            .record_pod_event(pod_id, now_s, "terminated", Some(reason))?;
        Ok(())
    }

    fn handle_terminate_pod(&mut self, pod_id: &str, reason: &str, now_s: i64) -> Result<()> {
        log(format!("scheduler: terminating pod {pod_id}: {reason}"));
        self.transfers.cancel_pod(pod_id);
        self.revoke_pod_leases_and_requeue(pod_id, reason, now_s)?;
        self.db.mark_pool_pod_terminating(pod_id, reason, now_s)?;
        self.db
            .record_pod_event(pod_id, now_s, "terminating", Some(reason))?;
        self.send_pod_delete(pod_id, reason, now_s)
    }

    fn handle_retry_delete(&self, pod_id: &str, now_s: i64) -> Result<()> {
        self.send_pod_delete(pod_id, "deleted on retry", now_s)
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
                    self.handle_pod_gone(pod_id, "get_pod reported TERMINATED", now_s)?;
                }
                PodStatus::Exited => {
                    self.handle_terminate_pod(pod_id, "BootFault: get_pod reported EXITED", now_s)?;
                }
                PodStatus::Error => {
                    self.handle_terminate_pod(pod_id, "BootFault: get_pod reported ERROR", now_s)?;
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
                                &format!("BootFault: CUDA {found} below floor {floor}"),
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
                self.handle_pod_gone(pod_id, "ghost pod (404 on get_pod)", now_s)?;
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
        let shell = self.shells.shell_for(&pod, &self.cfg.default_ssh_key)?;

        // 1. Ping
        if let Err(err) = shell.run(PodOp::Ping, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            let fails = self.db.increment_pool_pod_ssh_fails(pod_id, now_s)?;
            log(format!(
                "scheduler: pod {pod_id} boot SSH ping failed ({fails}/4): {err}"
            ));
            return Ok(());
        }
        // 2. GPU visibility
        if let Err(err) = shell.run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            self.db
                .record_pod_event(pod_id, now_s, "probe_fail", Some(&err.to_string()))?;
            return self.handle_terminate_pod(pod_id, &format!("Unhealthy: {err}"), now_s);
        }
        // 3. Health (VRAM, disk, leftover tmux)
        match shell.run(PodOp::ProbeHealth, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Health(h)) => {
                if h.free_vram_pct < MIN_FREE_VRAM_PCT || !h.active_sessions.is_empty() {
                    let why = format!(
                        "Unhealthy: free_vram={:.1}%, active_sessions={:?}",
                        h.free_vram_pct, h.active_sessions
                    );
                    self.db
                        .record_pod_event(pod_id, now_s, "probe_fail", Some(&why))?;
                    return self.handle_terminate_pod(pod_id, &why, now_s);
                }
            }
            Ok(other) => {
                return self.handle_terminate_pod(
                    pod_id,
                    &format!("Unhealthy: unexpected health reply {other:?}"),
                    now_s,
                );
            }
            Err(err) => {
                self.db
                    .record_pod_event(pod_id, now_s, "probe_fail", Some(&err.to_string()))?;
                return self.handle_terminate_pod(pod_id, &format!("Unhealthy: {err}"), now_s);
            }
        }
        // 4. Hardware identity
        let hw = match shell.run(PodOp::ProbeHardware, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Hardware(hw)) => hw,
            Ok(other) => {
                return self.handle_terminate_pod(
                    pod_id,
                    &format!("Unhealthy: unexpected hardware reply {other:?}"),
                    now_s,
                );
            }
            Err(err) => {
                return self.handle_terminate_pod(pod_id, &format!("Unhealthy: {err}"), now_s);
            }
        };
        // 5. Uplink probe (15 s CDN probe)
        let uplink_mbps = match shell
            .run(PodOp::MeasureUplink, self.clock.deadline(SHORT_OP_TIMEOUT))
        {
            Ok(PodReply::Uplink { mbps }) => {
                if mbps < min_uplink {
                    let why = format!("Unhealthy: uplink {mbps:.2} MB/s < {min_uplink:.2} MB/s");
                    self.db
                        .record_pod_event(pod_id, now_s, "probe_fail", Some(&why))?;
                    return self.handle_terminate_pod(pod_id, &why, now_s);
                }
                mbps
            }
            Ok(other) => {
                return self.handle_terminate_pod(
                    pod_id,
                    &format!("Unhealthy: unexpected uplink reply {other:?}"),
                    now_s,
                );
            }
            Err(err) => {
                return self.handle_terminate_pod(pod_id, &format!("Unhealthy: {err}"), now_s);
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
            return self.handle_terminate_pod(
                pod_id,
                &format!("failed to write IDLE deadline: {err}"),
                now_s,
            );
        }
        self.db.spend_update_pod_deadline(pod_id, clamped_idle_dl)?;

        let host_key = format!(
            "{}|{}|{}|{}|{}",
            pod.data_center.as_deref().unwrap_or(""),
            pod.ssh_host.as_deref().unwrap_or(""),
            hw.gpu_name,
            hw.gpu_driver,
            hw.cpu
        );
        self.db.transition_pool_pod_idle(
            pod_id,
            clamped_idle_dl,
            Some(&hw),
            Some(&host_key),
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
        shell
            .run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT))
            .map_err(LeaseProbeError::Gpu)?;
        match shell.run(PodOp::ProbeHealth, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(PodReply::Health(h)) => {
                if h.free_vram_pct < MIN_FREE_VRAM_PCT {
                    return Err(LeaseProbeError::LowFreeVram {
                        free_vram_pct: h.free_vram_pct,
                    });
                }
                if !h.active_sessions.is_empty() {
                    return Err(LeaseProbeError::LeftoverSessions(h.active_sessions));
                }
                Ok(())
            }
            Ok(other) => Err(LeaseProbeError::UnexpectedReply(format!("{other:?}"))),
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
            return self.handle_terminate_pod(&pod.id, &format!("re-probe failed: {why}"), now_s);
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
        // Defense-in-depth per-job price cap check.
        if let (Some(cap), Some(price)) = (job.max_price_per_hour, pod.cost_per_hr)
            && price > cap + 1e-9
        {
            log(format!(
                "scheduler: refusing to lease pod {pod_id} (${price:.3}/h) to job {job_id} (max_price=${cap:.3}/h)"
            ));
            return Ok(());
        }
        let ssh_key = self.job_ssh_key(&job);

        // 1. Pre-lease probe (design 4.1).
        if let Err(why) = self.probe_before_or_after_lease(&pod, &ssh_key) {
            return self.handle_terminate_pod(
                pod_id,
                &format!("pre-lease probe failed: {why}"),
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

        // 4. Write leased pod deadline on the pod; on failure revoke lease (requeueing job) and terminate pod.
        let shell = self.shells.shell_for(&pod, &ssh_key)?;
        if let Err(err) = shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(admitted_deadline)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            return self.handle_terminate_pod(
                pod_id,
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
        self.db
            .update_job_state(job_id, JobState::Done, Some(0), Some(reason), now_s)?;
        log(format!(
            "scheduler: released hold lease {token} (job {job_id}) on pod {pod_id}: {reason}"
        ));
        self.return_pod_to_idle_or_terminate(&pod, idle_deadline_at, &ssh_key, now_s)
    }

    fn handle_release_cancelled_exec(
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
        let session_name = format!("exec-{token}");
        let remote_log = format!("/tmp/poot-exec-{token}.log");
        let cancelled_ops = self
            .db
            .cancel_operations_for_lease(job_id, token, reason, now_s)?;
        for op_id in cancelled_ops {
            self.transfers.cancel(op_id);
        }

        if let Ok(shell) = self.shells.shell_for(&pod, &ssh_key) {
            let _ = shell.run(
                PodOp::StopSession(&session_name),
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
            let cleanup = exec_scratch_cleanup_cmd(token, &remote_log);
            let _ = shell.run(
                PodOp::Exec { cmd: &cleanup },
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }

        self.db
            .end_lease(pod_id, token, LeaseState::Released, reason, now_s)?;
        log(format!(
            "scheduler: released cancelled exec lease {token} (job {job_id}) on pod {pod_id}: {reason}"
        ));
        self.return_pod_to_idle_or_terminate(&pod, idle_deadline_at, &ssh_key, now_s)
    }

    fn handle_advance_exec(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let Some(job) = self.db.job(job_id)? else {
            return Ok(());
        };
        let Some(lease) = self.db.lease_by_token(token)? else {
            return Ok(());
        };
        let payload = job.exec_payload()?;
        let ssh_key = if payload.ssh_key.is_empty() {
            self.cfg.default_ssh_key.clone()
        } else {
            payload.ssh_key.clone()
        };
        let session_name = format!("exec-{token}");
        let remote_log = format!("/tmp/poot-exec-{token}.log");

        match job.state {
            JobState::Setup => {
                // Ensure every upload is tracked in `operations` and enqueued non-blockingly on `TransferPool`.
                let existing_ops = self.db.operations_for_lease(job_id, token)?;
                let mut all_done = true;
                let mut failed_detail: Option<String> = None;

                for up in &payload.uploads {
                    let matching = existing_ops.iter().find(|op| {
                        op.kind == OperationKind::Upload
                            && op.remote_path.as_deref() == Some(up.remote_path.as_str())
                            && op.sha256.as_deref() == Some(up.sha256.as_str())
                    });
                    let (op_id, op_state) = match matching {
                        Some(op) => (op.id, op.state),
                        None => {
                            let op_deadline_s = now_s + job.budget_s.max(1800);
                            let id = self.db.insert_operation(&NewOperation {
                                kind: OperationKind::Upload,
                                pod_id,
                                job_id,
                                lease_token: token,
                                local_path: Some(&up.local_path),
                                remote_path: Some(&up.remote_path),
                                sha256: Some(&up.sha256),
                                session_name: None,
                                started_at: now_s,
                                deadline_at: op_deadline_s,
                                total_bytes: up.bytes,
                            })?;
                            (id, OperationState::Queued)
                        }
                    };
                    match op_state {
                        OperationState::Completed => {}
                        OperationState::Failed | OperationState::Cancelled => {
                            failed_detail = matching
                                .and_then(|o| o.detail.clone())
                                .or_else(|| Some("upload failed".to_string()));
                            all_done = false;
                        }
                        OperationState::Queued | OperationState::Running => {
                            if let Some(op) = matching
                                && now_s >= op.deadline_at
                            {
                                self.transfers.cancel(op_id);
                                self.db.update_operation(
                                    op_id,
                                    OperationState::Failed,
                                    op.transferred_bytes,
                                    false,
                                    Some("upload deadline exceeded"),
                                    now_s,
                                )?;
                                failed_detail = Some("upload deadline exceeded".to_string());
                                all_done = false;
                            } else {
                                let rem_s = matching
                                    .map(|o| (o.deadline_at - now_s) as u64)
                                    .unwrap_or(job.budget_s.max(1800) as u64);
                                self.transfers.enqueue_upload(
                                    UploadJob {
                                        db_op_id: op_id,
                                        pod_id: pod_id.to_string(),
                                        endpoint: self.shells.transfer_endpoint(&pod, &ssh_key),
                                        local_path: PathBuf::from(&up.local_path),
                                        remote_path: up.remote_path.clone(),
                                        sha256: up.sha256.clone(),
                                        total_bytes: up.bytes,
                                        deadline: self.clock.deadline(Duration::from_secs(rem_s)),
                                    },
                                    self.clock.monotonic(),
                                );
                                all_done = false;
                            }
                        }
                    }
                }

                if let Some(detail) = failed_detail {
                    log(format!(
                        "scheduler: job {job_id} upload failed on pod {pod_id}: {detail}"
                    ));
                    let sibling_ops = self
                        .db
                        .cancel_operations_for_lease(job_id, token, &detail, now_s)?;
                    for op_id in sibling_ops {
                        self.transfers.cancel(op_id);
                    }
                    self.db
                        .end_lease(pod_id, token, LeaseState::Released, &detail, now_s)?;
                    self.db.update_job_state(
                        job_id,
                        JobState::Failed,
                        Some(1),
                        Some(&format!("Transient upload error: {detail}")),
                        now_s,
                    )?;
                    let idle_ttl = self
                        .db
                        .gpu_classes()?
                        .get(&pod.class_id)
                        .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
                    let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
                    return self.return_pod_to_idle_or_terminate(&pod, idle_dl, &ssh_key, now_s);
                }

                if !all_done {
                    // Transfers still running in background; return immediately so tick stays non-blocking!
                    return Ok(());
                }

                // All uploads complete! Patch any `--bin` uploads, create a fresh kernel cache, and start detached exec.
                let shell = self.shells.shell_for(&pod, &ssh_key)?;
                for up in payload.uploads.iter().filter(|u| u.patchelf) {
                    let patch_cmd = crate::workflow::patch_command(&up.remote_path);
                    if let Err(err) = shell.run(
                        PodOp::Exec { cmd: &patch_cmd },
                        self.clock.deadline(SHORT_OP_TIMEOUT),
                    ) {
                        return self.handle_exec_transport_error(pod_id, job_id, token, err, now_s);
                    }
                }

                let mut full_cmd = String::new();
                full_cmd.push_str(&format!(
                    "export POOT_BENCH_IMAGE_DIGEST={}; ",
                    shell_quote(&payload.image_digest)
                ));
                full_cmd.push_str(&format!(
                    "export POOT_KERNEL_CACHE_DIR=$(mkdir -p -m 0700 /tmp/poot-exec-{token} && printf '%s' /tmp/poot-exec-{token}); "
                ));
                if let Some(setup) = &payload.setup {
                    full_cmd.push_str(&format!("( {setup} ) && "));
                }
                full_cmd.push_str(&payload.cmd);

                match shell.run(
                    PodOp::StartDetached {
                        session: &session_name,
                        job: Detached::Exec {
                            cmd: &full_cmd,
                            log_file: &remote_log,
                        },
                    },
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                ) {
                    Ok(_) => {
                        self.db.insert_operation(&NewOperation {
                            kind: OperationKind::Detached,
                            pod_id,
                            job_id,
                            lease_token: token,
                            local_path: None,
                            remote_path: Some(&remote_log),
                            sha256: None,
                            session_name: Some(&session_name),
                            started_at: now_s,
                            deadline_at: lease.granted_at + job.budget_s,
                            total_bytes: 0,
                        })?;
                        self.db.update_leased_job_state(
                            job_id,
                            pod_id,
                            token,
                            JobState::Running,
                            now_s,
                        )?;
                        log(format!(
                            "scheduler: started detached exec session {session_name} for job {job_id} on pod {pod_id}"
                        ));
                    }
                    Err(err) => {
                        self.handle_exec_transport_error(pod_id, job_id, token, err, now_s)?;
                    }
                }
            }
            JobState::Running => {
                let shell = self.shells.shell_for(&pod, &ssh_key)?;
                match shell.run(
                    PodOp::SessionStatus(&session_name),
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                ) {
                    Ok(PodReply::SessionStatus(SessionState::Running)) => {
                        if now_s >= lease.granted_at + job.budget_s {
                            let _ = shell.run(
                                PodOp::StopSession(&session_name),
                                self.clock.deadline(SHORT_OP_TIMEOUT),
                            );
                            let reason = format!("exec exceeded --max-cmd ({}s)", job.budget_s);
                            self.finish_exec_and_return_pod(ExecFinish {
                                pod: &pod,
                                job: &job,
                                local_log_path: &payload.log_path,
                                remote_log: &remote_log,
                                token,
                                ssh_key: &ssh_key,
                                final_state: JobState::Failed,
                                exit_code: Some(124),
                                reason: Some(&reason),
                                now_s,
                            })?;
                        } else if !lease.extended
                            && lease.deadline_at - now_s <= 5 * 60
                            && lease.deadline_at < pod.max_age_at
                        {
                            // Single allowed mid-lease deadline extension through SpendGuard (design 4.5).
                            let target = (lease.deadline_at + job.budget_s / 2).min(pod.max_age_at);
                            let clock_for_guard = Arc::clone(&self.clock);
                            let guard = SpendGuard::new(
                                self.rp.clone(),
                                self.db,
                                SpendPolicy {
                                    budget_usd: job.budget_usd,
                                    max_burn_usd_per_hour: job.max_burn_usd_per_hour,
                                    max_pod_age: Duration::from_secs(
                                        (pod.max_age_at - pod.created_at).max(60) as u64,
                                    ),
                                },
                                self.cfg.spend_limits,
                                move || clock_for_guard.now().as_secs(),
                            );
                            if let Ok(Ok(admitted)) = guard.admit_pool_deadline(
                                pod_id,
                                &job.plan_id,
                                target,
                                pod.max_age_at,
                            ) && shell
                                .run(
                                    PodOp::WriteDeadline(Timestamp::from_secs(admitted)),
                                    self.clock.deadline(SHORT_OP_TIMEOUT),
                                )
                                .is_ok()
                            {
                                let _ = self
                                    .db
                                    .extend_lease_deadline(pod_id, token, admitted, now_s);
                            }
                        }
                    }
                    Ok(PodReply::SessionStatus(SessionState::Exited(code))) => {
                        let final_state = if code == 0 {
                            JobState::Done
                        } else {
                            JobState::Failed
                        };
                        let reason = (code != 0).then(|| format!("command exited with rc={code}"));
                        self.finish_exec_and_return_pod(ExecFinish {
                            pod: &pod,
                            job: &job,
                            local_log_path: &payload.log_path,
                            remote_log: &remote_log,
                            token,
                            ssh_key: &ssh_key,
                            final_state,
                            exit_code: Some(code),
                            reason: reason.as_deref(),
                            now_s,
                        })?;
                    }
                    Ok(PodReply::SessionStatus(SessionState::Missing)) => {
                        self.handle_terminate_pod(
                            pod_id,
                            &format!("PodLost: detached session {session_name} disappeared"),
                            now_s,
                        )?;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        self.handle_exec_transport_error(pod_id, job_id, token, err, now_s)?;
                    }
                }
            }
            _ => {
                // Defensive guard if job transitioned to terminal (e.g. Cancelled) between Observe and Act.
                let idle_ttl = self
                    .db
                    .gpu_classes()?
                    .get(&pod.class_id)
                    .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
                let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
                return self.handle_release_cancelled_exec(
                    pod_id,
                    job_id,
                    token,
                    idle_dl,
                    "exec job terminal during advance",
                    now_s,
                );
            }
        }
        Ok(())
    }

    fn finish_exec_and_return_pod(&mut self, finish: ExecFinish<'_>) -> Result<()> {
        let ExecFinish {
            pod,
            job,
            local_log_path,
            remote_log,
            token,
            ssh_key,
            final_state,
            exit_code,
            reason,
            now_s,
        } = finish;
        // Fetch captured output log and clean up exec scratch dirs (owner Q6) before returning pod to IDLE.
        if let Ok(shell) = self.shells.shell_for(pod, ssh_key) {
            let read_cmd = format!("cat {} 2>/dev/null || true", shell_quote(remote_log));
            if let Ok(PodReply::Exec(run)) = shell.run(
                PodOp::Exec { cmd: &read_cmd },
                self.clock.deadline(SHORT_OP_TIMEOUT),
            ) && !local_log_path.is_empty()
                && !run.stdout.is_empty()
            {
                if let Some(parent) = std::path::Path::new(local_log_path).parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(local_log_path)
                {
                    use std::io::Write as _;
                    let _ = f.write_all(run.stdout.as_bytes());
                }
            }
            // Owner Q6: remove exec scratch dirs on pod return.
            let cleanup_cmd = exec_scratch_cleanup_cmd(token, remote_log);
            let _ = shell.run(
                PodOp::Exec { cmd: &cleanup_cmd },
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }

        // Complete detached operation row(s) and release lease.
        for op in self.db.operations_for_lease(&job.id, token)? {
            if op.kind == OperationKind::Detached
                && matches!(op.state, OperationState::Queued | OperationState::Running)
            {
                let op_st = if exit_code == Some(0) {
                    OperationState::Completed
                } else {
                    OperationState::Failed
                };
                self.db
                    .update_operation(op.id, op_st, 0, false, reason, now_s)?;
            }
        }
        self.db.end_lease(
            &pod.id,
            token,
            LeaseState::Released,
            reason.unwrap_or("exec completed"),
            now_s,
        )?;
        self.db
            .update_job_state(&job.id, final_state, exit_code, reason, now_s)?;
        log(format!(
            "scheduler: exec job {} finished ({:?}, rc={:?}) on pod {}",
            job.id, final_state, exit_code, pod.id
        ));

        // Return pod to IDLE (re-probe + write IDLE deadline).
        let idle_ttl = self
            .db
            .gpu_classes()?
            .get(&pod.class_id)
            .map_or(super::decide::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
        let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
        self.return_pod_to_idle_or_terminate(pod, idle_dl, ssh_key, now_s)
    }

    fn handle_exec_transport_error(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        err: PodError,
        now_s: i64,
    ) -> Result<()> {
        match err {
            PodError::HostFault(why) => {
                self.handle_terminate_pod(pod_id, &format!("HostFault: {why}"), now_s)
            }
            PodError::Unreachable(why) => {
                self.handle_terminate_pod(pod_id, &format!("PodLost: {why}"), now_s)
            }
            other => {
                log(format!(
                    "scheduler: exec job {job_id} (lease {token}) step error on pod {pod_id}: {other}"
                ));
                Ok(())
            }
        }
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
        let min_cuda_wire = class.min_cuda.as_deref().and_then(|raw| {
            raw.parse::<crate::cuda::CudaVersion>()
                .ok()
                .map(crate::cuda::CudaVersion::major_minor)
        });

        let effective_price_cap = match (class.max_price_per_hour, job.max_price_per_hour) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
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
                                    data_center: None,
                                    cost_per_hr: pod.cost_per_hr,
                                    image: &class.image,
                                    created_at: now_s,
                                    deadline_at: boot_dl,
                                    max_age_at,
                                    boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
                                },
                                now_s,
                            )?;
                            self.handle_terminate_pod(
                                &pod.id,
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
                                    data_center: None,
                                    cost_per_hr: pod.cost_per_hr,
                                    image: &class.image,
                                    created_at: now_s,
                                    deadline_at: boot_dl,
                                    max_age_at,
                                    boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
                                },
                                now_s,
                            )?;
                            self.handle_terminate_pod(
                                &pod.id,
                                &format!("BootFault: CUDA {found} below floor {floor}"),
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
                                data_center: None,
                                cost_per_hr: pod.cost_per_hr,
                                image: &class.image,
                                created_at: now_s,
                                deadline_at: boot_dl,
                                max_age_at,
                                boot_deadline_at: (now_s + clamped_boot).min(max_age_at),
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
                            SpendRefusal::Halted(_)
                            | SpendRefusal::Breaker(_)
                            | SpendRefusal::NoPodPrice { .. } => {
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
            JobKind::Bench => self.cfg.default_ssh_key.clone(),
        }
    }
}

fn exec_scratch_cleanup_cmd(token: i64, remote_log: &str) -> String {
    format!(
        "rm -rf /tmp/poot-exec-{token} {} /tmp/poot-session-exec-{token}.rc 2>/dev/null || true",
        shell_quote(remote_log)
    )
}

struct ExecFinish<'a> {
    pod: &'a PoolPod,
    job: &'a PoolJob,
    local_log_path: &'a str,
    remote_log: &'a str,
    token: i64,
    ssh_key: &'a str,
    final_state: JobState,
    exit_code: Option<i32>,
    reason: Option<&'a str>,
    now_s: i64,
}

#[derive(Debug, thiserror::Error)]
enum LeaseProbeError {
    #[error("{0:#}")]
    Shell(#[source] anyhow::Error),
    #[error("ping: {0}")]
    Ping(#[source] PodError),
    #[error("gpu probe: {0}")]
    Gpu(#[source] PodError),
    #[error("health probe: {0}")]
    Health(#[source] PodError),
    #[error("free VRAM {free_vram_pct:.1}% < {MIN_FREE_VRAM_PCT}%")]
    LowFreeVram { free_vram_pct: f64 },
    #[error("leftover tmux sessions: {0:?}")]
    LeftoverSessions(Vec<String>),
    #[error("unexpected health reply: {0}")]
    UnexpectedReply(String),
}
