//! Scenario harness and crash-at-every-action-boundary runner (design 9.4, 9.5, SC-011, SC-012).
//!
//! - [`ScenarioMode::ProvisionExec`] drives today's real [`provision_pod`], [`SpendGuard`],
//!   [`reconcile_listed`], and [`SimShell`] over real HTTP to [`MockV2Server`] (scenarios `a`, `b`, `e`, `p`).
//! - [`ScenarioMode::ActionLoop`] drives the commit-before-act lifecycle loop with numbered action boundaries
//!   and deterministic crash injection across seeds (scenario `k`, SC-011).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};

use crate::clock::{Clock, RealWallStopwatch, Timestamp};
use crate::db::pool::{ExecJobPayload, HoldJobPayload, UploadSpec};
use crate::db::runs::OwnerLiveness;
use crate::db::{
    Db, ExecOwner, GpuClassConfig, HaltKind, JobKind, JobState, PoolJob, PoolPod, Run,
};
use crate::hardware::Hardware;
use crate::runpod::{
    CreateSpec, PodStatus, SpendGuard, SpendLimits, SpendPolicy, gpu_class, normalize_gpu_type_id,
    resolve_intents,
};
use crate::scheduler::{
    LeaderAcquire, PodShellFactory, Scheduler, SchedulerConfig, SchedulerPolicy, SimTransferPool,
    acquire_leader,
};
use crate::shell::{Detached, PodOp, PodReply, PodShell, SessionState};
use crate::workflow::{
    DeadmanLimits, PodApi, PodCreate, ProvisionCfg, provision_pod, reap, reconcile_listed,
};

use super::checker::{ActiveLease, TickSnapshot, check_end_of_scenario, check_tick_invariants};
use super::mock_v2::SimEnv;
use super::scenario::{Scenario, ScenarioMode};
use super::shell::{BackgroundOpRunner, BackgroundOpState, SimShell, TransferRequest};
use super::world::{SimGpuOffer, SimPodProfile, SimWorld};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

struct SimScratch {
    dir: PathBuf,
    db_path: PathBuf,
    results_dir: PathBuf,
}

impl SimScratch {
    fn new(tag: &str) -> Result<Self> {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("poot-sim-{tag}-{}-{seq}", std::process::id()));
        let results_dir = dir.join("results");
        std::fs::create_dir_all(&results_dir)
            .with_context(|| format!("create sim scratch {}", dir.display()))?;
        let db_path = dir.join("state.db");
        Ok(Self {
            dir,
            db_path,
            results_dir,
        })
    }
}

impl Drop for SimScratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Extra pool-scheduler metrics returned on [`ScenarioReport`] in `PoolScheduler` mode.
#[derive(Debug, Clone, Default)]
pub(crate) struct PoolMetrics {
    pub(crate) max_tick_virtual_secs: u64,
    pub(crate) total_heartbeats: usize,
    pub(crate) cache_hits: usize,
    pub(crate) job_start_gaps_secs: Vec<i64>,
    pub(crate) second_scheduler_refused: bool,
    pub(crate) leader_unknown_halted: bool,
}

/// Result of running one scenario to completion.
#[derive(Debug, Clone)]
pub(crate) struct ScenarioReport {
    pub(crate) id: String,
    pub(crate) seed: u64,
    pub(crate) outcome: String,
    pub(crate) pods_created: usize,
    pub(crate) virtual_elapsed_secs: u64,
    pub(crate) real_elapsed_ms: u64,
    pub(crate) boundaries: Vec<String>,
    pub(crate) guard_ledger_usd: f64,
    pub(crate) mock_ledger_usd: f64,
    pub(crate) pool: PoolMetrics,
}

/// Result of running the crash-at-every-boundary matrix across multiple seeds (SC-011).
#[derive(Debug, Clone)]
pub(crate) struct CrashMatrixReport {
    pub(crate) scenario_id: String,
    pub(crate) seeds_run: usize,
    pub(crate) boundaries_per_seed: usize,
    pub(crate) total_crash_runs: usize,
    pub(crate) real_elapsed_ms: u64,
}

/// Tracks numbered action boundaries and triggers a simulated abrupt crash at `crash_at`.
struct CrashInjector {
    crash_at: Option<usize>,
    seen: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
#[error("simulated crash at action boundary {boundary} ({name})")]
struct SimCrash {
    boundary: usize,
    name: String,
}

impl CrashInjector {
    fn new(crash_at: Option<usize>) -> Self {
        Self {
            crash_at,
            seen: Vec::new(),
        }
    }

    fn hit(&mut self, name: &str) -> Result<()> {
        self.seen.push(name.to_string());
        let idx = self.seen.len();
        if self.crash_at == Some(idx) {
            return Err(SimCrash {
                boundary: idx,
                name: name.to_string(),
            }
            .into());
        }
        Ok(())
    }
}

fn build_world(scenario: &Scenario, seed: u64) -> Arc<SimWorld> {
    let world = SimWorld::new(seed, scenario.balance_usd);
    {
        let mut st = world.state();
        st.billing_mode = scenario.billing_mode.clone();
        st.spend_rate_limit = Some(scenario.spend_rate_limit);
        st.disk_usd_per_gb_hr = scenario.disk_usd_per_gb_hr;
        if !scenario.gpu_catalog.is_empty() {
            st.catalog = scenario.gpu_catalog.iter().map(SimGpuOffer::from).collect();
        }
        if !scenario.pod_profiles.is_empty() {
            let mut profiles: Vec<SimPodProfile> = scenario
                .pod_profiles
                .iter()
                .map(SimPodProfile::from)
                .collect();
            st.default_profile = profiles.last().cloned().unwrap_or_default();
            // Add slight deterministic seed-dependent boot jitter (0..4 s) for seed diversity.
            for p in &mut profiles {
                let jitter = world.next_random(5);
                p.running_after_secs = p.running_after_secs.saturating_add(jitter);
                if let Some(ssh) = p.ssh_publish_after_secs.as_mut() {
                    *ssh = ssh.saturating_add(jitter);
                }
            }
            st.next_pod_profiles = profiles;
        }
    }
    for fp in &scenario.foreign_pods {
        world.seed_foreign_pod(&fp.id, &fp.name);
    }
    for ev in &scenario.events {
        if let Some(fault) = ev.to_world_fault() {
            world.add_fault(fault);
        }
    }
    world
}

/// Run a single scenario end-to-end with per-tick invariant checks and end-of-scenario leak/ledger checks.
pub(crate) fn run_scenario(
    scenario: &Scenario,
    seed_override: Option<u64>,
) -> Result<ScenarioReport> {
    let seed = seed_override.unwrap_or(scenario.seed);
    let world = build_world(scenario, seed);
    let env = SimEnv::start(world)?;
    run_scenario_in_env(scenario, seed, scenario.crash_boundary(), &env)
}

fn run_scenario_in_env(
    scenario: &Scenario,
    seed: u64,
    crash_at: Option<usize>,
    env: &SimEnv,
) -> Result<ScenarioReport> {
    let key_reads_before = crate::workflow::api_key_read_count();
    let wall = RealWallStopwatch::start();
    let scratch = SimScratch::new(&scenario.id)?;
    let world = env.world();

    let (outcome, boundaries, pool) = match scenario.mode {
        ScenarioMode::ProvisionExec => {
            let (o, b) = run_provision_exec(scenario, &scratch, env)?;
            (o, b, PoolMetrics::default())
        }
        ScenarioMode::ActionLoop => {
            let (o, b) = run_action_loop_with_crash(scenario, &scratch, env, crash_at)?;
            (o, b, PoolMetrics::default())
        }
        ScenarioMode::PoolScheduler => run_pool_scheduler(scenario, &scratch, env, seed)?,
    };

    let db = Db::open_sim(scratch.db_path.to_str().unwrap())?;
    let owner = db.pod_owner_prefix()?;
    let now = world.clock().now();
    let owned_pods: usize = world
        .state()
        .pods
        .iter()
        .filter(|p| owner.owns(&p.name))
        .count();
    let guard_ledger_usd: f64 = db
        .spend_holds(None, None)?
        .iter()
        .map(|h| h.accrued(now.as_secs()))
        .sum();
    let client = env.client()?;
    let billing_resp = client.pod_billing(None, None)?;
    let billed_records_total: f64 = billing_resp
        .records
        .iter()
        .filter(|r| {
            world
                .state()
                .pods
                .iter()
                .any(|p| p.id == r.pod_id && owner.owns(&p.name))
        })
        .map(|r| {
            debug_assert!((r.total_amount - (r.gpu_amount + r.disk_amount)).abs() < 1e-6);
            let _ = r.time_billed_ms;
            r.total_amount
        })
        .sum();
    let mock_ledger_usd = world.independent_ledger_usd(&owner);
    if (billed_records_total - mock_ledger_usd).abs() > 1e-6 {
        bail!(
            "GET /v2/billing/pods total ({billed_records_total:.6}) disagreed with mock ledger ({mock_ledger_usd:.6})"
        );
    }

    // End-of-scenario leak & ledger checks (design 9.4).
    if let Err(err) = check_end_of_scenario(&db, world, &scratch.results_dir, &owner, &[], false) {
        bail!(
            "scenario {} [seed={seed}] failed end-of-scenario assertions:\n  - {err}",
            scenario.id
        );
    }

    // Check declarative expectations from `[expect]`.
    if let Some(expected_outcome) = &scenario.expect.outcome
        && &outcome != expected_outcome
    {
        bail!(
            "scenario {} [seed={seed}]: expected outcome {expected_outcome:?}, got {outcome:?}",
            scenario.id
        );
    }
    if let Some(min) = scenario.expect.pods_created_min
        && owned_pods < min
    {
        bail!(
            "scenario {} [seed={seed}]: expected at least {min} created pod(s), got {owned_pods}",
            scenario.id
        );
    }
    if let Some(max) = scenario.expect.pods_created_max
        && owned_pods > max
    {
        bail!(
            "scenario {} [seed={seed}]: expected at most {max} created pod(s), got {owned_pods}",
            scenario.id
        );
    }
    if scenario.expect.expect_zero_spend && (guard_ledger_usd > 0.0 || mock_ledger_usd > 0.0) {
        bail!(
            "scenario {} [seed={seed}]: expected zero spend, got guard={guard_ledger_usd:.4} mock={mock_ledger_usd:.4}",
            scenario.id
        );
    }
    if let Some(expected_halt) = &scenario.expect.expect_halt {
        let halts = db.spend_halts()?;
        if !halts.iter().any(|h| h.kind.as_str() == expected_halt) {
            bail!(
                "scenario {} [seed={seed}]: expected halt {expected_halt:?}, active halts={halts:?}",
                scenario.id
            );
        }
    }

    if crate::workflow::api_key_read_count() != key_reads_before {
        bail!(
            "simulate-mode isolation violated: RUNPOD_API_KEY was read during scenario {}",
            scenario.id
        );
    }

    Ok(ScenarioReport {
        id: scenario.id.clone(),
        seed,
        outcome,
        pods_created: owned_pods,
        virtual_elapsed_secs: world.clock().monotonic().as_secs(),
        real_elapsed_ms: u64::try_from(wall.elapsed().as_millis()).unwrap_or(u64::MAX),
        boundaries,
        guard_ledger_usd,
        mock_ledger_usd,
        pool,
    })
}

/// Run a scenario across `seeds`, crashing and restarting at EVERY discovered action boundary `1..=N` (SC-011).
pub(crate) fn run_crash_matrix(scenario: &Scenario, seeds: &[u64]) -> Result<CrashMatrixReport> {
    let wall = RealWallStopwatch::start();
    let mut env = SimEnv::start(build_world(scenario, seeds[0]))?;
    let discovery = run_scenario_in_env(scenario, seeds[0], None, &env)?;
    let boundary_count = discovery.boundaries.len();
    if boundary_count == 0 {
        bail!(
            "scenario {} recorded 0 action boundaries; cannot run crash matrix",
            scenario.id
        );
    }
    let mut total = 0usize;
    for &seed in seeds {
        for boundary in 1..=boundary_count {
            let name = discovery
                .boundaries
                .get(boundary - 1)
                .map(String::as_str)
                .unwrap_or("?");
            env.swap_world(build_world(scenario, seed));
            run_scenario_in_env(scenario, seed, Some(boundary), &env).with_context(|| {
                format!(
                    "crash-matrix failure: scenario={} seed={seed} boundary={boundary}/{boundary_count} ({name})",
                    scenario.id
                )
            })?;
            total += 1;
        }
    }
    Ok(CrashMatrixReport {
        scenario_id: scenario.id.clone(),
        seeds_run: seeds.len(),
        boundaries_per_seed: boundary_count,
        total_crash_runs: total,
        real_elapsed_ms: u64::try_from(wall.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// Return the default 8 seeds (or `0..POOT_SIM_SEEDS` when overridden via env var, design 9.4).
pub(crate) fn default_crash_seeds() -> Vec<u64> {
    let count = std::env::var("POOT_SIM_SEEDS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(8);
    (0..count).collect()
}

fn spend_policy_for(scenario: &Scenario, max_price: Option<f64>) -> SpendPolicy {
    let max_burn = scenario
        .max_burn_usd_per_hour
        .or_else(|| max_price.map(|p| p + 0.5))
        .unwrap_or(5.0);
    SpendPolicy {
        budget_usd: scenario.budget_usd,
        max_burn_usd_per_hour: max_burn,
        max_pod_age: Duration::from_secs(scenario.max_pod_age_min.saturating_mul(60)),
    }
}

/// Driver 1: exercises today's real `provision_pod` + `SpendGuard` + `reconcile_listed` + `SimShell`
/// (`scenarios/a-*.toml`, `b-*.toml`, `e-*.toml`, `p-*.toml`).
fn run_provision_exec(
    scenario: &Scenario,
    scratch: &SimScratch,
    env: &SimEnv,
) -> Result<(String, Vec<String>)> {
    let world = env.world();
    let clock = world.clock();
    let db = Db::open_sim(scratch.db_path.to_str().unwrap())?;
    let owner = db.pod_owner_prefix()?;
    let job = scenario
        .jobs
        .first()
        .ok_or_else(|| anyhow!("scenario {} has no jobs", scenario.id))?;
    let plan_id = job.id.as_str();
    let policy = spend_policy_for(scenario, job.max_price_per_hour);
    let max_pod_age_secs = policy.max_pod_age.as_secs() as i64;
    let clock_guard = clock.clone();
    let guard = SpendGuard::new(
        env.client()?,
        &db,
        policy,
        SpendLimits::for_jobs(scenario.jobs.len().max(1) as u32),
        move || clock_guard.now().as_secs(),
    );

    let mut create_env = HashMap::new();
    create_env.insert("PUBLIC_KEY".to_string(), "ssh-ed25519 SIM".to_string());
    let now_s = clock.now().as_secs();
    create_env.insert(
        "POOT_DEADLINE_UNIX".to_string(),
        (now_s + scenario.provision_timeout_s as i64 + 300).to_string(),
    );
    create_env.insert(
        "POOT_MAX_AGE_UNIX".to_string(),
        (now_s + max_pod_age_secs).to_string(),
    );

    let cfg = ProvisionCfg {
        gpu_types: &job.gpu_types,
        gpu_count: 1,
        cloud: job.cloud_choice(),
        max_price_per_hour: job.max_price_per_hour,
        image: &job.image,
        container_disk_gb: job.container_disk_gb,
        network_volume_id: None,
        data_center_ids: &[],
        give_up_after: scenario
            .give_up_after_min
            .map(|m| Duration::from_secs(m * 60)),
        timeout_s: scenario.provision_timeout_s,
        poll_interval: Duration::from_secs(scenario.poll_interval_s),
        owner: &owner,
        run_id: plan_id,
        min_cuda: None,
        deadman: DeadmanLimits {
            boot_cap: policy.max_pod_age,
            max_age: policy.max_pod_age,
        },
    };

    let job_hosts: HashMap<String, Vec<Hardware>> = HashMap::new();
    let check_now = |leases: &[ActiveLease], tick_dur: Duration| -> Result<()> {
        let snap = TickSnapshot {
            tick_virtual_duration: tick_dur,
            max_tick_virtual_duration: Duration::from_secs(scenario.expect.max_tick_virtual_secs),
            active_leases: leases,
            job_hosts: &job_hosts,
            plan_budget_usd: scenario.budget_usd,
            plan_id,
            max_pod_age_secs,
            owner: &owner,
            require_lease_for_running_sweeps: false,
        };
        check_tick_invariants(&db, world, &snap).map_err(|err| {
            anyhow!(
                "scenario {} [seed={}] invariant violation:\n  - {err}",
                scenario.id,
                world.seed()
            )
        })
    };

    check_now(&[], Duration::ZERO)?;

    // For ghost-pod scenarios (`p`): if the first pod 404s on `get_pod` after create, `provision_pod` detects
    // the failure via `wait_for_ssh_endpoint` (or we explicitly reconcile past listing grace and retry cleanly
    // without double-deleting!).
    let outcome = match provision_pod(&guard, &cfg, &create_env, |_| {}, &clock) {
        Ok(prov) => {
            // Reconcile any pods that vanished during boot (e.g., ghost pod in scenario `p` or failed first try in `b`).
            let listed = guard.list_pods()?;
            let _ = reconcile_listed(&db, &listed, clock.now().as_secs());

            let shell = SimShell::new(Arc::clone(world), &prov.pod_id);
            let tick_start = clock.monotonic();
            shell.run(PodOp::Ping, clock.deadline(Duration::from_secs(30)))?;
            shell.run(PodOp::ProbeGpu, clock.deadline(Duration::from_secs(30)))?;
            let _health = shell.run(PodOp::ProbeHealth, clock.deadline(Duration::from_secs(30)))?;
            let _hw = shell.run(
                PodOp::ProbeHardware,
                clock.deadline(Duration::from_secs(30)),
            )?;
            let _uplink = shell.run(
                PodOp::MeasureUplink,
                clock.deadline(Duration::from_secs(30)),
            )?;
            let granted_at = clock.now();
            let pod_cap = db
                .spend_live_pod(&prov.pod_id)?
                .map_or(granted_at.as_secs() + max_pod_age_secs, |p| p.expires_at);
            let deadline_ts = Timestamp::from_secs(
                (granted_at.as_secs() + job.job_budget_secs as i64 + 900).min(pod_cap),
            );
            shell.run(
                PodOp::WriteDeadline(deadline_ts),
                clock.deadline(Duration::from_secs(30)),
            )?;
            let lease = ActiveLease {
                token: 1,
                pod_id: prov.pod_id.clone(),
                job_id: job.id.clone(),
                granted_at,
                job_budget_secs: job.job_budget_secs,
            };
            check_now(
                std::slice::from_ref(&lease),
                clock.monotonic().saturating_duration_since(tick_start),
            )?;

            let exec_start = clock.monotonic();
            let reply = shell.run(
                PodOp::Exec { cmd: &job.cmd },
                clock.deadline(Duration::from_secs(job.job_budget_secs)),
            )?;
            let PodReply::Exec(run) = reply else {
                bail!("unexpected reply from Exec");
            };
            if !run.ok() {
                bail!("simulated exec failed with rc={}", run.code);
            }
            check_now(
                std::slice::from_ref(&lease),
                clock.monotonic().saturating_duration_since(exec_start),
            )?;

            // Teardown: delete pod and confirm in DB ledger.
            guard.delete_pod(&prov.pod_id)?;
            db.pod_confirmed_deleted(&prov.pod_id, clock.now().as_secs())?;
            // Also reconcile any earlier ghost/failed pods past listing grace so ledger `deleted_at` is settled.
            if !db.spend_live_pods()?.is_empty() {
                clock.advance(Duration::from_secs(
                    crate::clock::LISTING_GRACE_SECS as u64 + 5,
                ));
                let listed = guard.list_pods()?;
                let _ = reconcile_listed(&db, &listed, clock.now().as_secs());
            }
            let _ = reap(&db, &guard, false)?;
            check_now(&[], Duration::ZERO)?;
            "completed".to_string()
        }
        Err(e) => {
            // Clean up any pods still live (e.g., if a ghost pod vanished, reconcile past listing grace).
            if !db.spend_live_pods()?.is_empty() {
                clock.advance(Duration::from_secs(
                    crate::clock::LISTING_GRACE_SECS as u64 + 5,
                ));
                let listed = guard.list_pods()?;
                let _ = reconcile_listed(&db, &listed, clock.now().as_secs());
                let _ = reap(&db, &guard, false)?;
            }
            check_now(&[], Duration::ZERO)?;
            if e.downcast_ref::<crate::heal::Cancelled>().is_some() {
                "gave_up".to_string()
            } else if !db.spend_halts()?.is_empty() {
                "halted".to_string()
            } else {
                return Err(e);
            }
        }
    };

    Ok((outcome, Vec::new()))
}

/// Durable lease marker stored inside schema 9's `pods.current_run` column (`"lease:<token>:<granted_unix>:<job_id>"`).
fn format_lease_marker(token: u64, granted_at: Timestamp, job_id: &str) -> String {
    format!("lease:{token}:{}:{job_id}", granted_at.as_secs())
}

fn parse_lease_marker(raw: &str) -> Option<(u64, Timestamp, String)> {
    let rest = raw.strip_prefix("lease:")?;
    let (tok, rest) = rest.split_once(':')?;
    let (granted, job_id) = rest.split_once(':')?;
    Some((
        tok.parse().ok()?,
        Timestamp::from_secs(granted.parse().ok()?),
        job_id.to_string(),
    ))
}

/// Driver 2: Commit-before-act action-boundary loop with crash injection + DB reopen recovery (SC-011).
fn run_action_loop_with_crash(
    scenario: &Scenario,
    scratch: &SimScratch,
    env: &SimEnv,
    crash_at: Option<usize>,
) -> Result<(String, Vec<String>)> {
    let mut injector = CrashInjector::new(crash_at);
    let mut job_hosts: HashMap<String, Vec<Hardware>> = HashMap::new();
    let mut next_lease_token = 1u64;

    // Pass 1: run until completion or simulated crash at `crash_at`.
    match run_action_loop_pass(
        scenario,
        scratch,
        env,
        &mut injector,
        &mut job_hosts,
        &mut next_lease_token,
    ) {
        Ok(outcome) => Ok((outcome, injector.seen)),
        Err(err) => {
            if err.downcast_ref::<SimCrash>().is_none() {
                return Err(err);
            }
            // Simulated abrupt crash! Every in-memory runner object, Db connection, SpendGuard, and
            // BackgroundOpRunner from Pass 1 has been DROPPED. Reopen the same on-disk SQLite DB against the
            // same SimWorld and MockV2Server and recover cleanly (design 9.4, invariant 6, SC-011).
            let mut recovery_injector = CrashInjector::new(None);
            let outcome = run_action_loop_pass(
                scenario,
                scratch,
                env,
                &mut recovery_injector,
                &mut job_hosts,
                &mut next_lease_token,
            )?;
            Ok((outcome, injector.seen))
        }
    }
}

fn run_action_loop_pass(
    scenario: &Scenario,
    scratch: &SimScratch,
    env: &SimEnv,
    injector: &mut CrashInjector,
    job_hosts: &mut HashMap<String, Vec<Hardware>>,
    next_lease_token: &mut u64,
) -> Result<String> {
    let world = env.world();
    let clock = world.clock();
    let db = Db::open_sim(scratch.db_path.to_str().unwrap())?;
    let owner = db.pod_owner_prefix()?;
    let job = scenario
        .jobs
        .first()
        .ok_or_else(|| anyhow!("scenario {} has no jobs", scenario.id))?;
    let plan_id = job.id.as_str();
    let policy = spend_policy_for(scenario, job.max_price_per_hour);
    let max_pod_age_secs = policy.max_pod_age.as_secs() as i64;
    let clock_guard = clock.clone();
    let guard = SpendGuard::new(
        env.client()?,
        &db,
        policy,
        SpendLimits::for_jobs(scenario.jobs.len().max(1) as u32),
        move || clock_guard.now().as_secs(),
    );

    // Ensure a durable `runs` row exists for this job so state survives a crash across DB reopen.
    if db.dashboard_run(&job.id)?.is_none() {
        db.create_run_with_owner(
            &Run {
                id: job.id.clone(),
                kind: "sweep".to_string(),
                git_ref: "HEAD=sim".to_string(),
                scenario: scenario.id.clone(),
                repeats: job.repeats,
                models: vec!["qwen3-0.6b".to_string()],
                gpu_types: job.gpu_types.clone(),
                image: job.image.clone(),
                status: "queued".to_string(),
                pod_id: None,
            },
            None,
        )?;
    }

    // Reconstruct any committed active leases from SQLite on startup (after a crash or fresh start).
    let reconstruct_leases = |db: &Db| -> Result<Vec<ActiveLease>> {
        let mut leases = Vec::new();
        for pod in db.live_pods()? {
            if pod.status == "busy"
                && let Some(marker) = pod.current_run.as_deref()
                && let Some((token, granted_at, jid)) = parse_lease_marker(marker)
            {
                leases.push(ActiveLease {
                    token,
                    pod_id: pod.id,
                    job_id: jid,
                    granted_at,
                    job_budget_secs: job.job_budget_secs,
                });
            }
        }
        Ok(leases)
    };

    let mut active_leases = reconstruct_leases(&db)?;
    let check_tick = |db: &Db,
                      leases: &[ActiveLease],
                      hosts: &HashMap<String, Vec<Hardware>>,
                      tick_dur: Duration|
     -> Result<()> {
        let snap = TickSnapshot {
            tick_virtual_duration: tick_dur,
            max_tick_virtual_duration: Duration::from_secs(scenario.expect.max_tick_virtual_secs),
            active_leases: leases,
            job_hosts: hosts,
            plan_budget_usd: scenario.budget_usd,
            plan_id,
            max_pod_age_secs,
            owner: &owner,
            require_lease_for_running_sweeps: true,
        };
        check_tick_invariants(db, world, &snap).map_err(|err| {
            anyhow!(
                "scenario {} [seed={}] tick invariant failure:\n  - {err}",
                scenario.id,
                world.seed()
            )
        })
    };

    // Immediate invariant check on start / post-crash recovery!
    check_tick(&db, &active_leases, job_hosts, Duration::ZERO)?;

    // Step 1: Resolve any open create intents FIRST before any other action (design 5.7, scenario k).
    while !db.open_intents()?.is_empty() {
        let tick_start = clock.monotonic();
        clock.advance(Duration::from_secs(30));
        if let Ok(listed) = guard.list_pods() {
            resolve_intents(&db, &listed, clock.now().as_secs())?;
            let _ = reconcile_listed(&db, &listed, clock.now().as_secs());
        }
        active_leases = reconstruct_leases(&db)?;
        check_tick(
            &db,
            &active_leases,
            job_hosts,
            clock.monotonic().saturating_duration_since(tick_start),
        )?;
    }
    injector.hit("after_resolve_open_intents")?;

    // Check if the job already completed before the crash!
    let job_already_done = db
        .dashboard_run(&job.id)?
        .is_some_and(|r| r.status == "done");

    // Step 2: Acquire or recover the pod.
    let pod_id = if let Some(existing) = db.live_pods()?.into_iter().next() {
        existing.id
    } else if job_already_done {
        // Job already finished and pod already terminated before crash.
        return Ok("completed".to_string());
    } else {
        injector.hit("before_create_pod")?;
        let mut create_env = HashMap::new();
        create_env.insert("PUBLIC_KEY".to_string(), "ssh-ed25519 SIM".to_string());
        let now_s = clock.now().as_secs();
        create_env.insert(
            "POOT_DEADLINE_UNIX".to_string(),
            (now_s + scenario.provision_timeout_s as i64 + 300).to_string(),
        );
        create_env.insert(
            "POOT_MAX_AGE_UNIX".to_string(),
            (now_s + max_pod_age_secs).to_string(),
        );
        let class = gpu_class(&job.gpu_types);
        let gpu_id = job
            .gpu_types
            .split(',')
            .next()
            .unwrap_or("NVIDIA GeForce RTX 3090")
            .trim();
        let cloud = job.cloud_choice().tiers()[0];
        let spec = CreateSpec {
            owner: &owner,
            run_id: &job.id,
            class: &class,
            image: &job.image,
            gpu_type_id: gpu_id,
            cloud_type: cloud,
            gpu_count: 1,
            container_disk_gb: job.container_disk_gb,
            ports: &["22/tcp"],
            env: &create_env,
            network_volume_id: None,
            data_center_ids: &[],
            min_cuda_version: None,
        };
        let pod_id = loop {
            match guard.create_pod(&spec) {
                Ok(pod) => break pod.id,
                Err(e) if crate::runpod::is_rate_limited(&e) => {
                    // Design 6.1: 429 paused the client for Retry-After; retry without class fault.
                    check_tick(&db, &active_leases, job_hosts, Duration::ZERO)?;
                }
                Err(e) if e.downcast_ref::<crate::runpod::CreateHold>().is_some() => {
                    // Ambiguous 500: resolve via list after 2 * LISTING_GRACE_SECS.
                    injector.hit("after_ambiguous_create")?;
                    loop {
                        let tick_start = clock.monotonic();
                        clock.advance(Duration::from_secs(30));
                        if let Ok(listed) = guard.list_pods() {
                            resolve_intents(&db, &listed, clock.now().as_secs())?;
                        }
                        check_tick(
                            &db,
                            &active_leases,
                            job_hosts,
                            clock.monotonic().saturating_duration_since(tick_start),
                        )?;
                        if db.open_intents()?.is_empty() {
                            break;
                        }
                    }
                    break db
                        .live_pods()?
                        .into_iter()
                        .next()
                        .map(|p| p.id)
                        .ok_or_else(|| anyhow!("ambiguous create resolved absent with no pod"))?;
                }
                Err(e) => return Err(e),
            }
        };
        check_tick(&db, &active_leases, job_hosts, Duration::ZERO)?;
        injector.hit("after_create_pod")?;
        pod_id
    };

    if !job_already_done {
        // Step 3: Wait until the pod is RUNNING with SSH published (bounded ticks <= 60s).
        loop {
            let tick_start = clock.monotonic();
            let pod = guard.get_pod(&pod_id)?;
            if pod.status == PodStatus::Running && pod.ssh_endpoint().is_some() {
                check_tick(
                    &db,
                    &active_leases,
                    job_hosts,
                    clock.monotonic().saturating_duration_since(tick_start),
                )?;
                break;
            }
            clock.advance(Duration::from_secs(scenario.poll_interval_s.min(30)));
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
        }
        injector.hit("after_pod_ssh_ready")?;

        let shell = SimShell::new(Arc::clone(world), &pod_id);
        let hw = {
            let tick_start = clock.monotonic();
            shell.run(PodOp::Ping, clock.deadline(Duration::from_secs(30)))?;
            shell.run(PodOp::ProbeGpu, clock.deadline(Duration::from_secs(30)))?;
            let PodReply::Hardware(hw) = shell.run(
                PodOp::ProbeHardware,
                clock.deadline(Duration::from_secs(30)),
            )?
            else {
                bail!("expected Hardware reply");
            };
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
            hw
        };

        // Step 4: Non-blocking background upload (if configured), advancing across 30s ticks.
        if job.upload_bytes > 0 {
            let mut bg = BackgroundOpRunner::new();
            let start = clock.monotonic();
            let op_id = bg.start_upload(
                TransferRequest {
                    pod_id: pod_id.clone(),
                    total_bytes: job.upload_bytes,
                    now: start,
                    deadline: start.saturating_add(Duration::from_secs(3600)),
                },
                format!("sha256-{}", job.id),
                "/opt/poot/lane.tar",
            );
            loop {
                let tick_start = clock.monotonic();
                bg.poll(world, tick_start);
                check_tick(
                    &db,
                    &active_leases,
                    job_hosts,
                    clock.monotonic().saturating_duration_since(tick_start),
                )?;
                match bg.get(op_id).map(|op| &op.state) {
                    Some(BackgroundOpState::Completed { .. }) => break,
                    Some(BackgroundOpState::Failed(e)) => {
                        bail!("background upload failed: {e}");
                    }
                    _ => {
                        clock.advance(Duration::from_secs(30));
                    }
                }
            }
            injector.hit("after_background_upload")?;
        }

        // Step 5: Commit lease + write pod deadline + start detached sweep (reattaching if already running!).
        let session_name = format!("sweep-{}", job.id);
        let expected_sets: Vec<String> = (1..=job.repeats)
            .map(|r| format!("{session_name}-r{r}"))
            .collect();
        let sweep_args: Vec<String> = expected_sets
            .iter()
            .flat_map(|s| ["--set".to_string(), s.clone()])
            .collect();

        let existing_lease = active_leases
            .iter()
            .find(|l| l.pod_id == pod_id && l.job_id == job.id)
            .cloned();

        let pod_session = {
            let tick_start = clock.monotonic();
            let PodReply::SessionStatus(st) = shell.run(
                PodOp::SessionStatus(&session_name),
                clock.deadline(Duration::from_secs(30)),
            )?
            else {
                bail!("expected SessionStatus");
            };
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
            st
        };

        let lease = if let Some(lease) = existing_lease {
            // Reattach to existing committed lease!
            if pod_session == SessionState::Missing {
                let tick_start = clock.monotonic();
                shell.run(
                    PodOp::StartDetached {
                        session: &session_name,
                        job: Detached::Sweep { args: &sweep_args },
                    },
                    clock.deadline(Duration::from_secs(30)),
                )?;
                check_tick(
                    &db,
                    &active_leases,
                    job_hosts,
                    clock.monotonic().saturating_duration_since(tick_start),
                )?;
                injector.hit("after_start_sweep")?;
            }
            lease
        } else {
            // Commit-before-act order (invariant 6, SC-011):
            // 1. Write pod deadline covering lease budget + 15 min margin (capped by pod max age).
            // 2. Commit active lease durably in SQLite BEFORE starting the sweep.
            // 3. Start detached sweep.
            let token = *next_lease_token;
            *next_lease_token += 1;
            let tick_start = clock.monotonic();
            let granted_at = clock.now();
            let pod_cap = db
                .spend_live_pod(&pod_id)?
                .map_or(granted_at.as_secs() + max_pod_age_secs, |p| p.expires_at);
            let dl_ts = Timestamp::from_secs(
                (granted_at.as_secs() + job.job_budget_secs as i64 + 900).min(pod_cap),
            );
            shell.run(
                PodOp::WriteDeadline(dl_ts),
                clock.deadline(Duration::from_secs(30)),
            )?;
            let marker = format_lease_marker(token, granted_at, &job.id);
            db.assign_pod(&pod_id, &marker)?;
            db.set_pod(&job.id, &pod_id, None, None)?;
            db.set_status(&job.id, "sweeping")?;
            let lease = ActiveLease {
                token,
                pod_id: pod_id.clone(),
                job_id: job.id.clone(),
                granted_at,
                job_budget_secs: job.job_budget_secs,
            };
            active_leases.push(lease.clone());
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
            injector.hit("after_commit_lease")?;

            let tick_start = clock.monotonic();
            shell.run(
                PodOp::StartDetached {
                    session: &session_name,
                    job: Detached::Sweep { args: &sweep_args },
                },
                clock.deadline(Duration::from_secs(30)),
            )?;
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
            injector.hit("after_start_sweep")?;
            lease
        };

        // Step 6: Poll detached sweep across ticks, writing & clearing `.partial` mirror, then gather sets.
        let partial_path = scratch.results_dir.join(format!("{}.partial", job.id));
        std::fs::write(&partial_path, "in-flight\n")?;
        loop {
            let tick_start = clock.monotonic();
            let PodReply::SessionStatus(st) = shell.run(
                PodOp::SessionStatus(&session_name),
                clock.deadline(Duration::from_secs(30)),
            )?
            else {
                bail!("expected SessionStatus");
            };
            check_tick(
                &db,
                &active_leases,
                job_hosts,
                clock.monotonic().saturating_duration_since(tick_start),
            )?;
            match st {
                SessionState::Running => {
                    clock.advance(Duration::from_secs(30));
                }
                SessionState::Exited(0) => break,
                SessionState::Exited(code) => bail!("sweep exited with code {code}"),
                SessionState::Missing => bail!("sweep session vanished unexpectedly"),
            }
        }
        injector.hit("after_sweep_finished")?;

        // Step 7: List and fetch completed sets via BackgroundOpRunner, record host identity, remove `.partial`.
        let tick_start = clock.monotonic();
        let PodReply::CompleteSets(done) = shell.run(
            PodOp::ListCompleteSets(&expected_sets),
            clock.deadline(Duration::from_secs(30)),
        )?
        else {
            bail!("expected CompleteSets");
        };
        let mut bg = BackgroundOpRunner::new();
        for set in &done {
            let now_t = clock.monotonic();
            let fetch_id = bg.start_fetch(
                TransferRequest {
                    pod_id: pod_id.clone(),
                    total_bytes: 2_000_000,
                    now: now_t,
                    deadline: now_t.saturating_add(Duration::from_secs(120)),
                },
                format!("/opt/benchmarks/results/{set}"),
                scratch.results_dir.join(set).to_string_lossy().into_owned(),
            );
            loop {
                bg.poll(world, clock.monotonic());
                if matches!(
                    bg.get(fetch_id).map(|o| &o.state),
                    Some(BackgroundOpState::Completed { .. })
                ) {
                    break;
                }
                clock.advance(Duration::from_secs(1));
            }
            job_hosts
                .entry(job.id.clone())
                .or_default()
                .push(hw.clone());
        }
        let _ = std::fs::remove_file(&partial_path);
        check_tick(
            &db,
            &active_leases,
            job_hosts,
            clock.monotonic().saturating_duration_since(tick_start),
        )?;
        injector.hit("after_gather_sets")?;

        // Step 8: Release lease durably in SQLite.
        db.release_pod(&pod_id)?;
        db.set_status(&job.id, "done")?;
        active_leases.retain(|l| l.token != lease.token);
        check_tick(&db, &active_leases, job_hosts, Duration::ZERO)?;
        injector.hit("after_release_lease")?;
    }

    // Step 9: Teardown pod (idempotent on crash-recovery: 404 counts as gone).
    injector.hit("before_delete_pod")?;
    guard.delete_pod(&pod_id)?;
    db.pod_confirmed_deleted(&pod_id, clock.now().as_secs())?;
    check_tick(&db, &active_leases, job_hosts, Duration::ZERO)?;
    injector.hit("after_delete_pod")?;

    Ok("completed".to_string())
}

/// [`PodShellFactory`] backed by [`SimShell`] and [`SimWorld`] for `ScenarioMode::PoolScheduler`.
struct SimShellFactory {
    world: Arc<SimWorld>,
}

impl PodShellFactory for SimShellFactory {
    fn shell_for(&self, pod: &PoolPod, _ssh_key: &str) -> Result<Box<dyn PodShell>> {
        Ok(Box::new(SimShell::new(
            Arc::clone(&self.world),
            pod.id.clone(),
        )))
    }

    fn transfer_endpoint(
        &self,
        _pod: &PoolPod,
        _ssh_key: &str,
    ) -> Option<(String, u16, String, PathBuf)> {
        None
    }
}

fn run_pool_scheduler(
    scenario: &Scenario,
    scratch: &SimScratch,
    env: &SimEnv,
    seed: u64,
) -> Result<(String, Vec<String>, PoolMetrics)> {
    use super::scenario::ScenarioEvent;

    let db = Db::open_sim(scratch.db_path.to_str().unwrap())?;
    let owner_prefix = db.pod_owner_prefix()?;
    let world = env.world();
    let clock = world.clock();
    let start_s = clock.now().as_secs();

    let sched_owner = ExecOwner {
        pid: 1001,
        hostname: "sim-host".to_string(),
        boot_id: "sim-boot".to_string(),
        pid_ns: "sim-ns".to_string(),
        start_ticks: "1001".to_string(),
    };
    let dyn_clock: Arc<dyn Clock + Send + Sync> = Arc::new(clock.clone());
    let mut scheduler = Scheduler::new(
        &db,
        env.client()?,
        dyn_clock,
        Box::new(SimShellFactory {
            world: Arc::clone(world),
        }),
        Box::new(SimTransferPool::new(Arc::clone(world))),
        Some(sched_owner.clone()),
        SchedulerConfig {
            shadow: false,
            default_ssh_key: "sim-key".to_string(),
            default_pubkey: "ssh-ed25519 SIM".to_string(),
            policy: SchedulerPolicy::default(),
            spend_limits: SpendLimits::for_jobs(scenario.jobs.len().max(1) as u32),
        },
        seed,
    );
    match scheduler.acquire_leadership(|_| OwnerLiveness::Dead)? {
        LeaderAcquire::Acquired { .. } => {}
        other => bail!("primary scheduler failed to acquire leadership: {other:?}"),
    }

    let mut submitted = vec![false; scenario.jobs.len()];
    let mut hold_released = vec![false; scenario.jobs.len()];
    let second_events: Vec<(u64, String)> = scenario
        .events
        .iter()
        .filter_map(|e| match e {
            ScenarioEvent::SecondScheduler { at_secs, liveness } => {
                Some((*at_secs, liveness.clone()))
            }
            _ => None,
        })
        .collect();
    let mut second_fired = vec![false; second_events.len()];
    let mut metrics = PoolMetrics::default();
    let mut boundaries = Vec::new();
    let mut primary_frozen = false;

    let max_pod_age_secs = (scenario.max_pod_age_min * 60) as i64;
    let tick_step = Duration::from_secs(scenario.tick_secs.max(1));

    for tick_idx in 0..4000usize {
        world.sync();
        let now_s = clock.now().as_secs();
        let elapsed_secs = (now_s - start_s).max(0) as u64;

        // 1. Submit any scenario jobs whose virtual submit time has arrived.
        for (i, sjob) in scenario.jobs.iter().enumerate() {
            if submitted[i] || elapsed_secs < sjob.submit_at_secs {
                continue;
            }
            submitted[i] = true;
            let class_id = sjob
                .class_id
                .clone()
                .unwrap_or_else(|| format!("sim:{}", gpu_class(&sjob.gpu_types)));
            let gpu_types: Vec<String> = sjob
                .gpu_types
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| normalize_gpu_type_id(s).to_string())
                .collect();
            let clouds: Vec<String> = sjob
                .cloud_choice()
                .tiers()
                .iter()
                .map(ToString::to_string)
                .collect();
            let class_cfg = GpuClassConfig {
                id: class_id.clone(),
                gpu_types,
                clouds,
                image: sjob.image.clone(),
                container_disk_gb: sjob.container_disk_gb,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: sjob.max_price_per_hour,
                idle_ttl_secs: scenario.idle_ttl_secs,
                boot_deadline_secs: scenario.provision_timeout_s as i64,
                max_age_secs: max_pod_age_secs,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            };
            db.upsert_gpu_class(&class_cfg, now_s)?;

            let job_budget_usd = sjob.budget_usd.unwrap_or(scenario.budget_usd);
            let max_burn = scenario
                .max_burn_usd_per_hour
                .or(sjob.max_price_per_hour.map(|p| p + 0.5))
                .unwrap_or(2.0);
            let (kind, budget_s, payload_json) = if sjob.kind == "hold" {
                let dur = sjob.hold_duration_secs.unwrap_or(sjob.job_budget_secs) as i64;
                let payload = HoldJobPayload {
                    duration_secs: dur,
                    ssh_key: "sim-key".to_string(),
                    release_requested: false,
                };
                (JobKind::Hold, dur, serde_json::to_string(&payload)?)
            } else {
                let mut uploads = Vec::new();
                if sjob.upload_bytes > 0 {
                    let sha = sjob
                        .upload_sha256
                        .clone()
                        .unwrap_or_else(|| format!("sha256-{}", sjob.id));
                    uploads.push(UploadSpec {
                        local_path: format!("/tmp/sim-{}.bin", sjob.id),
                        remote_path: format!("/root/{}.bin", sjob.id),
                        sha256: sha,
                        bytes: sjob.upload_bytes,
                        patchelf: false,
                    });
                }
                let payload = ExecJobPayload {
                    cmd: sjob.cmd.clone(),
                    setup: None,
                    uploads,
                    ssh_key: "sim-key".to_string(),
                    log_path: scratch
                        .dir
                        .join(format!("{}.log", sjob.id))
                        .to_string_lossy()
                        .into_owned(),
                    image_digest: "sha256:sim".to_string(),
                };
                (
                    JobKind::Exec,
                    sjob.job_budget_secs as i64,
                    serde_json::to_string(&payload)?,
                )
            };

            let pool_job = PoolJob {
                id: sjob.id.clone(),
                plan_id: sjob.id.clone(),
                kind,
                class_id,
                state: JobState::Queued,
                budget_usd: job_budget_usd,
                max_burn_usd_per_hour: max_burn,
                max_price_per_hour: None,
                est_s: budget_s,
                budget_s,
                give_up_at: scenario.give_up_after_min.map(|m| now_s + (m as i64) * 60),
                payload_json,
                pod_id: None,
                lease_token: None,
                exit_code: None,
                reason: None,
                created_at: now_s,
                updated_at: now_s,
                started_at: None,
                ended_at: None,
            };
            db.insert_job(&pool_job)?;
            boundaries.push(format!("submit:{}", sjob.id));
        }

        // 2. Request early release for any `hold` job with `hold_release_after_secs`.
        for (i, sjob) in scenario.jobs.iter().enumerate() {
            if hold_released[i] || sjob.kind != "hold" {
                continue;
            }
            let Some(after) = sjob.hold_release_after_secs else {
                continue;
            };
            if let Some(cur) = db.job(&sjob.id)?
                && cur.state == JobState::Running
                && let Some(started) = cur.started_at
                && now_s >= started + after as i64
            {
                db.request_hold_release(&sjob.id, now_s)?;
                hold_released[i] = true;
                boundaries.push(format!("release:{}", sjob.id));
            }
        }

        // 3. Inject `SecondScheduler` events (SC-016).
        for (idx, (at_secs, liveness_str)) in second_events.iter().enumerate() {
            if second_fired[idx] || elapsed_secs < *at_secs {
                continue;
            }
            second_fired[idx] = true;
            let contender = ExecOwner {
                pid: 2000 + idx as i64,
                hostname: "other-host".to_string(),
                boot_id: "other-boot".to_string(),
                pid_ns: "other-ns".to_string(),
                start_ticks: format!("{}", 2000 + idx),
            };
            match liveness_str.as_str() {
                "live" => {
                    let res = acquire_leader(&db, &contender, now_s, |_| OwnerLiveness::Live)?;
                    match res {
                        LeaderAcquire::RefusedHeld { .. } => {
                            metrics.second_scheduler_refused = true;
                            boundaries.push("second_scheduler:live_refused".to_string());
                        }
                        other => {
                            bail!(
                                "SC-016 violated: live second scheduler got {other:?}, expected RefusedHeld"
                            );
                        }
                    }
                }
                "unknown" => {
                    // Simulate primary scheduler partition/stall so its heartbeat goes stale (> LEADER_STALE_SECS = 180 s).
                    primary_frozen = true;
                    clock.advance(Duration::from_secs(240));
                    world.sync();
                    let stale_now = clock.now().as_secs();
                    let res =
                        acquire_leader(&db, &contender, stale_now, |_| OwnerLiveness::Unknown)?;
                    match res {
                        LeaderAcquire::LatchedUnknown { .. } => {
                            metrics.leader_unknown_halted = true;
                            // Verify leader row is STILL primary (never two leaders / no takeover).
                            let leader = db
                                .scheduler_leader()?
                                .ok_or_else(|| anyhow!("leader row disappeared"))?;
                            if leader.owner != sched_owner {
                                bail!(
                                    "SC-016 violated: Unknown takeover overwrote leader {:?} with {:?}",
                                    sched_owner,
                                    leader.owner
                                );
                            }
                            let halts = db.spend_halts()?;
                            if !halts.iter().any(|h| h.kind == HaltKind::LeaderUnknown) {
                                bail!("SC-016 violated: leader-unknown halt was not latched");
                            }
                            boundaries.push("second_scheduler:unknown_latched".to_string());
                        }
                        other => {
                            bail!(
                                "SC-016 violated: Unknown second scheduler got {other:?}, expected LatchedUnknown"
                            );
                        }
                    }
                }
                other => bail!("unsupported SecondScheduler liveness {other:?}"),
            }
        }

        // 4. Execute one scheduler tick (or reconcile-only after primary froze in SC-016 Unknown test).
        let tick_virtual_duration = if !primary_frozen {
            let out = scheduler.tick()?;
            let dur_s = out.virtual_duration.as_secs();
            metrics.max_tick_virtual_secs = metrics.max_tick_virtual_secs.max(dur_s);
            metrics.total_heartbeats += out.heartbeats_sent;
            if out.actions_decided > 0 && !out.shadow {
                boundaries.push(format!("tick:{tick_idx}:actions={}", out.actions_decided));
            }
            out.virtual_duration
        } else {
            // Primary is frozen after leader-unknown; simulate passive reconcile observing dead-man self-delete.
            let client = env.client()?;
            let listed = client.list_pods()?;
            reconcile_listed(&db, &listed, clock.now().as_secs())?;
            Duration::ZERO
        };

        // 5. Run per-tick invariant checker (Invariants 1-8 + SC-014 per-state deadlines).
        let db_leases = db.active_leases()?;
        let mut active_leases = Vec::with_capacity(db_leases.len());
        for lease in &db_leases {
            let job_budget_secs = db
                .job(&lease.job_id)?
                .map_or(0, |j| j.budget_s.max(0) as u64);
            active_leases.push(ActiveLease {
                token: lease.token as u64,
                pod_id: lease.pod_id.clone(),
                job_id: lease.job_id.clone(),
                granted_at: Timestamp::from_secs(lease.granted_at),
                job_budget_secs,
            });
        }
        let job_hosts = HashMap::new();
        if let Err(err) = check_tick_invariants(
            &db,
            world,
            &TickSnapshot {
                tick_virtual_duration,
                max_tick_virtual_duration: Duration::from_secs(
                    scenario.expect.max_tick_virtual_secs,
                ),
                active_leases: &active_leases,
                job_hosts: &job_hosts,
                plan_budget_usd: scenario.budget_usd,
                plan_id: "",
                max_pod_age_secs,
                owner: &owner_prefix,
                require_lease_for_running_sweeps: true,
            },
        ) {
            bail!(
                "scenario {} [seed={seed}] tick {tick_idx} invariant failure:\n  - {err}",
                scenario.id
            );
        }

        // 6. Check termination: all jobs submitted & settled, all owned pods terminated, no open intents.
        let all_submitted = submitted.iter().all(|&s| s);
        let all_second_done = second_fired.iter().all(|&f| f);
        let all_jobs = db.all_jobs()?;
        let jobs_settled = all_jobs.iter().all(|j| {
            j.state.is_terminal()
                || (j.state == JobState::Blocked
                    && !db.spend_halts().unwrap_or_default().is_empty())
        });
        let no_mock_live = world.state().pods.iter().all(|p| {
            !owner_prefix.owns(&p.name) || p.status == super::world::SimPodStatus::Terminated
        });
        let no_db_live = db.live_pool_pods()?.is_empty() && db.open_intents()?.is_empty();
        if all_submitted && all_second_done && jobs_settled && no_mock_live && no_db_live {
            break;
        }

        clock.advance(tick_step);
    }

    if !primary_frozen {
        scheduler.release_leadership()?;
    }

    // Collect post-run pool metrics.
    metrics.cache_hits = db.cached_upload_count()?;
    let all_jobs = db.all_jobs()?;
    for pair in all_jobs.windows(2) {
        if let (Some(prev_end), Some(next_start)) = (pair[0].ended_at, pair[1].started_at) {
            metrics.job_start_gaps_secs.push(next_start - prev_end);
        }
    }

    let halts = db.spend_halts()?;
    let outcome = if !halts.is_empty() {
        "halted".to_string()
    } else if all_jobs.iter().all(|j| j.state == JobState::Done) {
        "completed".to_string()
    } else {
        "gave_up".to_string()
    };

    Ok((outcome, boundaries, metrics))
}

/// CLI handler for `poot-orchestrator dev sim <scenario.toml>`.
///
/// Runs entirely inside [`SimEnv`] (never reads `RUNPOD_API_KEY`, never touches host `state.db`).
pub(crate) fn cmd_dev_sim(path: &Path, seed: Option<u64>, crash_matrix: bool) -> Result<()> {
    let scenario = Scenario::from_file(path)?;
    for job in &scenario.jobs {
        if !matches!(job.kind.as_str(), "bench" | "exec" | "hold") {
            bail!(
                "scenario {} job {} has unsupported kind {:?}",
                scenario.id,
                job.id,
                job.kind
            );
        }
    }
    println!("scenario {}: {}", scenario.id, scenario.description);
    if crash_matrix {
        let seeds = match seed {
            Some(s) => vec![s],
            None => default_crash_seeds(),
        };
        let report = run_crash_matrix(&scenario, &seeds)?;
        println!(
            "scenario {} crash-matrix PASS: {} seed(s) x {} boundaries = {} runs in {} ms",
            report.scenario_id,
            report.seeds_run,
            report.boundaries_per_seed,
            report.total_crash_runs,
            report.real_elapsed_ms
        );
    } else {
        let report = run_scenario(&scenario, seed)?;
        println!(
            "scenario {} [seed={}] PASS: outcome={} pods={} virtual={}s real={}ms ledger(guard=${:.4}, mock=${:.4})",
            report.id,
            report.seed,
            report.outcome,
            report.pods_created,
            report.virtual_elapsed_secs,
            report.real_elapsed_ms,
            report.guard_ledger_usd,
            report.mock_ledger_usd
        );
        if scenario.mode == ScenarioMode::PoolScheduler {
            println!(
                "  pool: max_tick={}s heartbeats={} cache_hits={} gaps={:?} second_refused={} leader_unknown_halted={}",
                report.pool.max_tick_virtual_secs,
                report.pool.total_heartbeats,
                report.pool.cache_hits,
                report.pool.job_start_gaps_secs,
                report.pool.second_scheduler_refused,
                report.pool.leader_unknown_halted
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scenario_path(name: &str) -> PathBuf {
        PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for tests"),
        )
        .join("scenarios")
        .join(name)
    }

    /// Scenarios a, b, e, p on today's `provision_pod`/`exec` paths, plus scenario k across 8 seeds with a
    /// crash at every action boundary (SC-011, SC-012 timing: `< 60 s` whole suite, `< 2 s` per scenario).
    #[test]
    fn scenarios_a_b_e_p_pass_with_invariants_and_under_two_seconds_each() {
        let suite_wall = RealWallStopwatch::start();
        for file in [
            "a-capacity-drought.toml",
            "b-ssh-never-published.toml",
            "e-slow-image-pull.toml",
            "p-ghost-pod.toml",
        ] {
            let scenario = Scenario::from_file(&scenario_path(file)).unwrap();
            let report = run_scenario(&scenario, None)
                .unwrap_or_else(|e| panic!("scenario {file} failed: {e:#}"));
            assert!(
                report.real_elapsed_ms < 2000,
                "SC-012: scenario {file} took {} ms (>= 2000 ms)",
                report.real_elapsed_ms
            );
        }
        assert!(
            suite_wall.elapsed() < Duration::from_secs(60),
            "SC-012: scenario suite exceeded 60 s"
        );
    }

    /// SC-011: scenario `k` rerun with a crash at EVERY action boundary across 8 seeds preserves invariants
    /// 1-8 and end-of-scenario leak/ledger assertions.
    #[test]
    fn sc011_scenario_k_crash_at_every_action_boundary_across_eight_seeds() {
        let scenario = Scenario::from_file(&scenario_path("k-restart-mid-plan.toml")).unwrap();
        let seeds = default_crash_seeds();
        assert!(seeds.len() >= 8, "SC-011 requires at least 8 seeds");
        let report = run_crash_matrix(&scenario, &seeds).unwrap();
        assert!(
            report.boundaries_per_seed >= 5,
            "expected >= 5 action boundaries, got {}",
            report.boundaries_per_seed
        );
        assert!(
            report.real_elapsed_ms < 60_000,
            "SC-012: 8-seed crash matrix took {} ms (>= 60 s)",
            report.real_elapsed_ms
        );
    }

    /// SC-011 regression: starting a detached sweep without committing its lease in SQLite and reopening
    /// after a crash fails invariant 6 (`NO committed active lease`).
    #[test]
    fn sc011_unleased_running_sweep_after_crash_fails_invariant_6() {
        let scratch = SimScratch::new("sc011-unleased").unwrap();
        let world = SimWorld::new(0, 25.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let clock = world.clock();

        // Pass 1: create pod, wait for SSH, start a detached sweep WITHOUT committing a lease in SQLite.
        let pod_id = {
            let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
            let owner = db.pod_owner_prefix().unwrap();
            let cg = clock.clone();
            let guard = SpendGuard::new(
                env.client().unwrap(),
                &db,
                SpendPolicy {
                    budget_usd: 5.0,
                    max_burn_usd_per_hour: 2.0,
                    max_pod_age: Duration::from_secs(7200),
                },
                SpendLimits::STANDARD,
                move || cg.now().as_secs(),
            );
            let mut pod_env = HashMap::new();
            pod_env.insert(
                "POOT_MAX_AGE_UNIX".to_string(),
                (clock.now().as_secs() + 7200).to_string(),
            );
            let pod = guard
                .create_pod(&CreateSpec {
                    owner: &owner,
                    run_id: "job-k",
                    class: "NVIDIA GeForce RTX 3090",
                    image: "ghcr.io/kikijiki/poot-bench:latest",
                    gpu_type_id: "NVIDIA GeForce RTX 3090",
                    cloud_type: crate::runpod::CloudType::Community,
                    gpu_count: 1,
                    container_disk_gb: 40,
                    ports: &["22/tcp"],
                    env: &pod_env,
                    network_volume_id: None,
                    data_center_ids: &[],
                    min_cuda_version: None,
                })
                .unwrap();
            clock.advance(Duration::from_secs(60));
            let shell = SimShell::new(Arc::clone(&world), &pod.id);
            let args = vec!["--set".to_string(), "sweep-job-k-r1".to_string()];
            shell
                .run(
                    PodOp::StartDetached {
                        session: "sweep-job-k",
                        job: Detached::Sweep { args: &args },
                    },
                    clock.deadline(Duration::from_secs(30)),
                )
                .unwrap();
            // Simulate crash here (Db dropped without calling db.assign_pod).
            pod.id
        };

        // Pass 2: reopen SQLite after crash; no active lease exists while the sweep is running on the pod.
        let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let hosts = HashMap::new();
        let snap = TickSnapshot {
            tick_virtual_duration: Duration::ZERO,
            max_tick_virtual_duration: Duration::from_secs(60),
            active_leases: &[],
            job_hosts: &hosts,
            plan_budget_usd: 5.0,
            plan_id: "job-k",
            max_pod_age_secs: 7200,
            owner: &owner,
            require_lease_for_running_sweeps: true,
        };
        let err = check_tick_invariants(&db, &world, &snap)
            .expect_err("unleased running sweep after crash must fail invariant 6");
        let msg = err.to_string();
        assert!(
            msg.contains("invariant 6")
                && msg.contains("NO committed active lease")
                && msg.contains(&pod_id),
            "expected invariant 6 unleased-sweep violation for {pod_id}, got: {msg}"
        );
    }

    /// Design 9.3 isolation via CLI entry: `dev sim` never reads `RUNPOD_API_KEY` and never creates `state.db`.
    #[test]
    fn cmd_dev_sim_cli_entry_never_reads_api_key_or_creates_host_db() {
        use clap::Parser as _;

        let scratch = SimScratch::new("cli-isolation").unwrap();
        let host_db = scratch.dir.join("host-state.db");
        let scenario = scenario_path("a-capacity-drought.toml");
        let before = crate::workflow::api_key_read_count();

        let cli = crate::cli::Cli::parse_from([
            "poot-orchestrator",
            "--state-db",
            host_db.to_str().unwrap(),
            "dev",
            "sim",
            scenario.to_str().unwrap(),
        ]);
        crate::run(cli).unwrap();
        cmd_dev_sim(&scenario, None, false).unwrap();

        let after = crate::workflow::api_key_read_count();
        assert_eq!(
            before, after,
            "dev sim CLI entry must never read RUNPOD_API_KEY (before={before}, after={after})"
        );
        assert!(
            !host_db.exists(),
            "dev sim CLI entry must never create host state.db at {}",
            host_db.display()
        );
    }

    /// Exercise all provider fault events in the Scenario DSL (`http_status`, `retry_after`,
    /// `create_500_but_created`, `list_fails_for`, `delete_refused_for`, `external_stop`, `external_delete`,
    /// `balance_zero`, `key_lost`, `second_scheduler`, `crash_at`).
    #[test]
    fn scenario_dsl_parses_and_exercises_every_provider_fault_event() {
        let toml = r#"
id = "faults-smoke"
description = "exercises all Section 9.4 provider fault event kinds"
mode = "provision_exec"
balance_usd = 25.0
budget_usd = 5.0

[[jobs]]
id = "job-1"
gpu_types = "NVIDIA GeForce RTX 3090"

[[events]]
kind = "http_status"
at_secs = 0
method = "POST"
path_prefix = "/v2/pods"
status = 400
count = 1
detail = "There are no instances available with the requested specifications"

[[events]]
kind = "retry_after"
at_secs = 0
seconds = 5
count = 1

[[events]]
kind = "create_500_but_created"
at_secs = 0
listing_lag_secs = 10
count = 1

[[events]]
kind = "list_fails_for"
at_secs = 500
duration_secs = 60

[[events]]
kind = "delete_refused_for"
at_secs = 600
duration_secs = 60

[[events]]
kind = "external_stop"
at_secs = 700
pod_index = 0

[[events]]
kind = "external_delete"
at_secs = 750
pod_index = 0

[[events]]
kind = "balance_zero"
at_secs = 800

[[events]]
kind = "key_lost"
at_secs = 900

[[events]]
kind = "second_scheduler"
at_secs = 950
liveness = "unknown"

[[events]]
kind = "crash_at"
boundary = 1
"#;
        let scenario = Scenario::from_toml(toml).unwrap();
        assert_eq!(scenario.events.len(), 11);
        assert_eq!(scenario.crash_boundary(), Some(1));

        // Prove `create_500_but_created` + `retry_after` execute end-to-end through real `SpendGuard` + Mock v2
        // with zero double-buy and zero contract violations!
        let t_toml = r#"
id = "t-ambiguous-500-and-429"
description = "429 Retry-After followed by 500 that still created a pod adopts the single pod cleanly"
mode = "action_loop"
balance_usd = 25.0
budget_usd = 5.0
max_pod_age_min = 60
provision_timeout_s = 300
poll_interval_s = 15

[[jobs]]
id = "job-t"
gpu_types = "NVIDIA GeForce RTX 3090"
cloud = "community"
max_price_per_hour = 0.40
repeats = 1

[[events]]
kind = "retry_after"
at_secs = 0
seconds = 5
count = 1

[[events]]
kind = "create_500_but_created"
at_secs = 0
listing_lag_secs = 10
count = 1

[expect]
outcome = "completed"
pods_created_min = 1
pods_created_max = 1
"#;
        let t_scenario = Scenario::from_toml(t_toml).unwrap();
        let report = run_scenario(&t_scenario, Some(0)).unwrap();
        assert_eq!(report.pods_created, 1, "ambiguous 500 must not double-buy");
        assert!(report.real_elapsed_ms < 2000);
    }

    /// Prove `delete_refused_for` + pod-side dead-man + independent mock disk/EXITED billing all work in SimWorld.
    #[test]
    fn mock_world_independent_ledger_bills_disk_on_exited_and_deadman_self_deletes() {
        let world = SimWorld::new(5, 10.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let clock = world.clock();
        let cg = clock.clone();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 5.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || cg.now().as_secs(),
        );
        let mut pod_env = HashMap::new();
        let dl = clock.now().as_secs() + 1800;
        pod_env.insert("POOT_DEADLINE_UNIX".to_string(), dl.to_string());
        pod_env.insert("POOT_MAX_AGE_UNIX".to_string(), (dl + 1800).to_string());
        let pod = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-u",
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: crate::runpod::CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 100,
                ports: &["22/tcp"],
                env: &pod_env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap();

        // Advance 10 min running, then external_stop -> EXITED, then advance 10 min EXITED:
        // compute must stop accruing while EXITED, while disk keeps accruing!
        clock.advance(Duration::from_secs(600));
        let (compute_before_stop, disk_before_stop) = world.independent_ledger_breakdown(&owner);
        world.add_fault(super::super::world::WorldFault::ExternalStop {
            at_secs: 600,
            pod_index: 0,
            applied: false,
        });
        world.add_fault(super::super::world::WorldFault::DeleteRefusedFor {
            at_secs: 600,
            duration_secs: 3600,
            applied: false,
        });
        world.sync();
        assert_eq!(
            world.state().pods[0].status,
            super::super::world::SimPodStatus::Exited
        );
        assert!(
            guard.delete_pod(&pod.id).is_err(),
            "delete_refused_for must refuse API DELETE"
        );
        clock.advance(Duration::from_secs(600));
        let (compute_after_exited, disk_after_exited) = world.independent_ledger_breakdown(&owner);
        assert!(
            (compute_after_exited - compute_before_stop).abs() < 1e-9,
            "EXITED pod must not bill compute"
        );
        assert!(
            disk_after_exited > disk_before_stop,
            "EXITED pod must still bill container disk"
        );

        // Advance past pod-side dead-man deadline (1800 s): pod self-deletes even while API DELETE is refused!
        clock.advance(Duration::from_secs(610));
        assert_eq!(
            world.state().pods[0].status,
            super::super::world::SimPodStatus::Terminated
        );
        assert!(env.client().unwrap().list_pods().unwrap().is_empty());
        assert!(world.state().contract_violations.is_empty());
    }

    /// SC-013: two sequential `exec` jobs on one GPU class reuse a single warm pool pod (1 pod created,
    /// second job starts < 3 min after first returns), pod idle-expires after 15 min TTL, 0 leaks, ledger exact.
    #[test]
    fn sc013_pool_lease_and_reuse_within_three_minutes() {
        let scenario = Scenario::from_file(&scenario_path("n-pool-reuse.toml")).unwrap();
        let report = run_scenario(&scenario, Some(1)).unwrap();
        assert_eq!(report.outcome, "completed");
        assert_eq!(report.pods_created, 1, "two execs must share one warm pod");
        assert_eq!(report.pool.job_start_gaps_secs.len(), 1);
        let gap = report.pool.job_start_gaps_secs[0];
        assert!(
            (0..180).contains(&gap),
            "second exec must start within 3 min of first return, got {gap}s"
        );
        assert!(
            report.pool.max_tick_virtual_secs <= 60,
            "max tick {}s > 60s",
            report.pool.max_tick_virtual_secs
        );
        assert!(
            report.real_elapsed_ms < 2000,
            "simulated run took {}ms wall time",
            report.real_elapsed_ms
        );
    }

    /// SC-014: every tick verifies per-state pod-side deadlines (BOOTING <= boot+5m, IDLE <= now+idle+5m,
    /// LEASED >= min(granted+budget, max_age), all <= max_age); scenario `y` (setting a leased pod's deadline
    /// to lease expiry instead of job budget + margin) fails `check_tick_invariants` RED.
    #[test]
    fn sc014_per_state_deadlines_and_scenario_y_guard() {
        // 1. Positive path: full pool lifecycle (BOOTING -> IDLE -> LEASED -> IDLE -> TERMINATED) passes SC-014
        //    on every single tick (and fails RED if `lease_pod_deadline` is mutated to lease expiry!).
        let scenario = Scenario::from_file(&scenario_path("n-pool-reuse.toml")).unwrap();
        let report = run_scenario(&scenario, Some(2)).unwrap();
        assert_eq!(report.outcome, "completed");
        assert_eq!(report.pods_created, 1);

        // 2. Negative path (scenario `y`): arming a leased pod's `/run/poot/deadline` to lease expiry (120 s)
        //    instead of job budget (1800 s) is caught immediately by `check_tick_invariants`.
        let world = SimWorld::new(14, 10.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let clock = world.clock();
        let cg = clock.clone();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 5.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(7200),
            },
            SpendLimits::STANDARD,
            move || cg.now().as_secs(),
        );
        let now_s = clock.now().as_secs();
        let mut pod_env = HashMap::new();
        pod_env.insert("POOT_DEADLINE_UNIX".to_string(), (now_s + 120).to_string());
        pod_env.insert("POOT_MAX_AGE_UNIX".to_string(), (now_s + 7200).to_string());
        let pod = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "job-y",
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: crate::runpod::CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 30,
                ports: &["22/tcp"],
                env: &pod_env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap();
        clock.advance(Duration::from_secs(40));
        world.sync();
        let lease = ActiveLease {
            token: 1,
            pod_id: pod.id.clone(),
            job_id: "job-y".to_string(),
            granted_at: clock.now(),
            job_budget_secs: 1800,
        };
        let err = check_tick_invariants(
            &db,
            &world,
            &TickSnapshot {
                tick_virtual_duration: Duration::from_secs(1),
                max_tick_virtual_duration: Duration::from_secs(60),
                active_leases: &[lease],
                job_hosts: &HashMap::new(),
                plan_budget_usd: 5.0,
                plan_id: "job-y",
                max_pod_age_secs: 7200,
                owner: &owner,
                require_lease_for_running_sweeps: false,
            },
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("invariant 3: leased pod")
                && msg.contains("is earlier than lease coverage"),
            "expected scenario y invariant 3 failure, got: {msg}"
        );
    }

    /// SC-015: 1.8 GB upload on a 3 MB/s simulated link spans 600 s across 20 scheduler ticks; every tick stays
    /// <= 60 s virtual time, lease heartbeats continue throughout, and a second job with the same SHA-256 hits
    /// `/workspace/cache/<sha256>` on the reused pod.
    #[test]
    fn sc015_nonblocking_1800mb_upload_with_heartbeats_and_cache_hit() {
        let scenario = Scenario::from_file(&scenario_path("q-nonblocking-upload.toml")).unwrap();
        let report = run_scenario(&scenario, Some(1)).unwrap();
        assert_eq!(report.outcome, "completed");
        assert_eq!(report.pods_created, 1);
        assert!(
            report.pool.max_tick_virtual_secs <= 60,
            "upload blocked a tick: max={}s",
            report.pool.max_tick_virtual_secs
        );
        assert!(
            report.pool.total_heartbeats >= 5,
            "lease heartbeats must continue during upload, got {}",
            report.pool.total_heartbeats
        );
        assert!(
            report.pool.cache_hits >= 1,
            "second job with identical SHA-256 must hit pod cache, got {}",
            report.pool.cache_hits
        );
    }

    /// SC-016: live second scheduler refuses cleanly (`RefusedHeld`); `Unknown` holder with stale heartbeat
    /// refuses takeover, latches `leader-unknown` halt, keeps single leader row, and existing pod still ends
    /// cleanly via its own pod-side deadline (zero leaks).
    #[test]
    fn sc016_two_schedulers_live_refuses_and_unknown_latches_halt() {
        let scenario = Scenario::from_file(&scenario_path("ab-two-schedulers.toml")).unwrap();
        let report = run_scenario(&scenario, Some(1)).unwrap();
        assert_eq!(report.outcome, "halted");
        assert!(
            report.pool.second_scheduler_refused,
            "live second scheduler must be refused"
        );
        assert!(
            report.pool.leader_unknown_halted,
            "Unknown stale holder must latch leader-unknown halt"
        );
        assert_eq!(report.pods_created, 1);
    }

    /// `hold --for` protects a pooled pod past its idle TTL; `release` returns it to `IDLE` so a follow-up `exec`
    /// reuses the same pod (1 pod total).
    #[test]
    fn pool_hold_and_release_protects_and_returns_pod_to_idle() {
        let scenario = Scenario::from_file(&scenario_path("j-hold-lease.toml")).unwrap();
        let report = run_scenario(&scenario, Some(1)).unwrap();
        assert_eq!(report.outcome, "completed");
        assert_eq!(
            report.pods_created, 1,
            "exec after hold release must reuse the held pod"
        );
    }

    /// ADR-0121 section 9.6: `--shadow` mode observes RunPod + state DB and decides actions, without acquiring
    /// leadership, mutating DB rows, or creating/deleting any pods.
    #[test]
    fn scheduler_shadow_mode_observes_without_mutating() {
        let world = SimWorld::new(96, 10.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        // Seed a class and queued job so shadow mode would normally decide `CreatePod`.
        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "shadow-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();
        db.insert_job(&PoolJob {
            id: "exec-shadow".to_string(),
            plan_id: "exec-shadow".to_string(),
            kind: JobKind::Exec,
            class_id: "shadow-class".to_string(),
            state: JobState::Queued,
            budget_usd: 2.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 300,
            budget_s: 3600,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo hi".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/shadow.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        let dyn_clock: Arc<dyn Clock + Send + Sync> = Arc::new(clock.clone());
        let mut shadow = Scheduler::new(
            &db,
            env.client().unwrap(),
            dyn_clock,
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            None,
            SchedulerConfig {
                shadow: true,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            96,
        );
        assert!(matches!(
            shadow.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));
        let out = shadow.tick().unwrap();
        assert!(out.shadow);
        assert!(
            out.actions_decided >= 1,
            "shadow must decide actions on queued job"
        );
        assert!(
            world.state().pods.is_empty(),
            "shadow mode must never create pods"
        );
        assert!(
            db.scheduler_leader().unwrap().is_none(),
            "shadow mode must not write scheduler leader row"
        );
        assert!(
            db.scheduler_heartbeat().unwrap().is_none(),
            "shadow mode must not write scheduler_heartbeat_unix"
        );
        assert_eq!(
            db.job("exec-shadow").unwrap().unwrap().state,
            JobState::Queued,
            "shadow mode must not mutate job rows"
        );
    }

    /// Finding 1 (rv1679): a leased `exec` pod disappearing from RunPod (past listing grace) must revoke its
    /// active lease, requeue the job, and complete it on a replacement pod; an externally deleted leased `hold`
    /// pod (`pod_confirmed_deleted` / takeover) must revoke its lease and end the hold job cleanly (never
    /// stranding active leases or blocking `state reset`).
    #[test]
    fn finding1_vanished_leased_exec_and_hold_pods_do_not_strand_leases() {
        // --- Part A: leased exec pod vanishes externally from RunPod ---
        let world = SimWorld::new(101, 20.0);
        world.state().default_profile.exec_duration_secs = 600;
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "f1-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();
        db.insert_job(&PoolJob {
            id: "exec-f1".to_string(),
            plan_id: "exec-f1".to_string(),
            kind: JobKind::Exec,
            class_id: "f1-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 600,
            budget_s: 1200,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo f1".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/poot-sim-f1.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        let owner_a = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1101,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1101".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let dyn_clock: Arc<dyn Clock + Send + Sync> = Arc::new(clock.clone());
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            dyn_clock,
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner_a),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            101,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        // Drive until exec-f1 is actively Running on simpod-1.
        for _ in 0..10 {
            sched.tick().unwrap();
            if db.job("exec-f1").unwrap().unwrap().state == JobState::Running {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let job_running = db.job("exec-f1").unwrap().unwrap();
        assert_eq!(job_running.state, JobState::Running);
        let first_pod = job_running.pod_id.clone().expect("leased pod");
        assert_eq!(db.active_leases().unwrap().len(), 1);

        // Externally delete the leased pod at RunPod and advance past LISTING_GRACE_SECS.
        env.client().unwrap().delete_pod(&first_pod).unwrap();
        clock.advance(Duration::from_secs(120));

        // Next tick observes disappearance via reconcile_listed -> must revoke lease & requeue job!
        sched.tick().unwrap();
        let leases_on_first: Vec<_> = db
            .active_leases()
            .unwrap()
            .into_iter()
            .filter(|l| l.pod_id == first_pod)
            .collect();
        assert!(
            leases_on_first.is_empty(),
            "vanished leased pod {first_pod} must NOT strand an active lease: {leases_on_first:?}"
        );

        // Continue ticking: replacement pod must be provisioned and exec-f1 must finish Done.
        for _ in 0..40 {
            sched.tick().unwrap();
            if db.job("exec-f1").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let done = db.job("exec-f1").unwrap().unwrap();
        assert_eq!(
            done.state,
            JobState::Done,
            "requeued exec job must complete on replacement pod: {done:?}"
        );
        assert_ne!(
            done.pod_id.as_deref(),
            Some(first_pod.as_str()),
            "job must have moved to a replacement pod"
        );

        // --- Part B: leased hold pod externally deleted via pod_confirmed_deleted (watchdog/halt/reap) ---
        let t_hold = clock.now().as_secs();
        db.insert_job(&PoolJob {
            id: "hold-f1".to_string(),
            plan_id: "hold-f1".to_string(),
            kind: JobKind::Hold,
            class_id: "f1-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 1800,
            budget_s: 1800,
            give_up_at: None,
            payload_json: serde_json::to_string(&HoldJobPayload {
                duration_secs: 1800,
                ssh_key: "sim-key".to_string(),
                release_requested: false,
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t_hold,
            updated_at: t_hold,
            started_at: None,
            ended_at: None,
        })
        .unwrap();
        for _ in 0..5 {
            sched.tick().unwrap();
            if db.job("hold-f1").unwrap().unwrap().state == JobState::Running {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let hold_running = db.job("hold-f1").unwrap().unwrap();
        assert_eq!(hold_running.state, JobState::Running);
        let held_pod = hold_running.pod_id.clone().expect("held pod");

        // External watchdog / halt --now / reap --all confirms deletion directly.
        env.client().unwrap().delete_pod(&held_pod).unwrap();
        db.pod_confirmed_deleted(&held_pod, clock.now().as_secs())
            .unwrap();
        assert!(
            db.active_leases().unwrap().is_empty(),
            "pod_confirmed_deleted on a leased hold pod must not strand an active lease"
        );
        assert_eq!(
            db.job("hold-f1").unwrap().unwrap().state,
            JobState::Failed,
            "hold job whose pod was externally deleted must transition to Failed"
        );

        // --- Part C: takeover when a Hold lease points at an already-terminated pod ---
        let t_takeover = clock.now().as_secs();
        db.insert_job(&PoolJob {
            id: "hold-f1-stale".to_string(),
            plan_id: "hold-f1-stale".to_string(),
            kind: JobKind::Hold,
            class_id: "f1-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 600,
            budget_s: 600,
            give_up_at: None,
            payload_json: serde_json::to_string(&HoldJobPayload {
                duration_secs: 600,
                ssh_key: "sim-key".to_string(),
                release_requested: false,
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t_takeover,
            updated_at: t_takeover,
            started_at: None,
            ended_at: None,
        })
        .unwrap();
        // Manually insert an orphaned active Hold lease against the already-terminated `held_pod`
        // (simulating a crash or out-of-band DB update before takeover).
        let _ = db.insert_pool_pod(
            &crate::db::pool::NewPoolPod {
                id: "pod-already-gone",
                intent_id: Some(999),
                class_id: "f1-class",
                gpu_type: "NVIDIA GeForce RTX 3090",
                cloud: "COMMUNITY",
                cost_per_hr: Some(0.22),
                image: "ghcr.io/kikijiki/poot-bench:latest",
                data_center: None,
                deadline_at: t_takeover + 600,
                max_age_at: t_takeover + 3600,
                boot_deadline_at: t_takeover + 600,
                created_at: t_takeover,
            },
            t_takeover,
        );
        db.transition_pool_pod_idle(
            "pod-already-gone",
            t_takeover + 600,
            None,
            None,
            Some(5.0),
            t_takeover,
        )
        .unwrap();
        db.grant_lease(&crate::db::pool::NewLease {
            pod_id: "pod-already-gone",
            job_id: "hold-f1-stale",
            kind: JobKind::Hold,
            holder: None,
            granted_at: t_takeover,
            lease_expires_at: t_takeover + 600,
            pod_deadline_at: t_takeover + 900,
        })
        .unwrap()
        .expect("grant hold lease");
        // Mark pod terminated directly without touching leases to test takeover recovery.
        db.mark_pool_pod_terminated("pod-already-gone", "crashed externally", false, t_takeover)
            .unwrap();

        let owner_b = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1102,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1102".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let mut sched_b = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner_b),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            102,
        );
        assert!(matches!(
            sched_b.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));
        assert!(
            db.active_leases().unwrap().is_empty(),
            "dead-scheduler takeover must revoke Hold lease on already-terminated pod"
        );
        assert_eq!(
            db.job("hold-f1-stale").unwrap().unwrap().state,
            JobState::Failed,
            "hold job on terminated pod must end Failed on takeover"
        );
    }

    /// Finding 2 (rv1679): cancelling a leased `exec` job during `Setup` (upload in flight) or `Running`
    /// (tmux session active) must stop the session, cancel in-flight uploads, release the lease, and return
    /// the pod to `IDLE` immediately (never stranding it in `LEASED` with infinite heartbeats).
    #[test]
    fn finding2_cancelled_exec_in_setup_and_running_releases_pod_immediately() {
        let world = SimWorld::new(102, 20.0);
        world.state().default_profile.exec_duration_secs = 1200;
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "f2-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        // Part A: exec job with large upload cancelled during Setup.
        db.insert_job(&PoolJob {
            id: "exec-f2-setup".to_string(),
            plan_id: "exec-f2-setup".to_string(),
            kind: JobKind::Exec,
            class_id: "f2-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 1200,
            budget_s: 1800,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo f2-setup".to_string(),
                setup: None,
                uploads: vec![crate::db::pool::UploadSpec {
                    local_path: "/tmp/sim-f2-big.bin".to_string(),
                    remote_path: "/root/big.bin".to_string(),
                    sha256: "a".repeat(64),
                    bytes: 1_800_000_000,
                    patchelf: false,
                }],
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/poot-sim-f2-setup.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        let owner = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1201,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1201".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            102,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        for _ in 0..10 {
            sched.tick().unwrap();
            let job = db.job("exec-f2-setup").unwrap().unwrap();
            if job.state == JobState::Setup && !db.active_operations().unwrap().is_empty() {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let setup_job = db.job("exec-f2-setup").unwrap().unwrap();
        assert_eq!(setup_job.state, JobState::Setup);
        let pod_id = setup_job.pod_id.clone().expect("leased pod");
        assert_eq!(db.active_leases().unwrap().len(), 1);

        // User sends Ctrl-C -> client marks job Cancelled.
        db.update_job_state(
            "exec-f2-setup",
            JobState::Cancelled,
            Some(130),
            Some("cancelled by user signal"),
            clock.now().as_secs(),
        )
        .unwrap();

        // Next tick MUST release the lease, cancel in-flight uploads, and return pod to IDLE.
        clock.advance(Duration::from_secs(30));
        sched.tick().unwrap();
        assert!(
            db.active_leases().unwrap().is_empty(),
            "cancelled Setup exec must release its lease immediately"
        );
        assert_eq!(
            db.pool_pod(&pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle,
            "pod must return to IDLE after cancelled Setup exec"
        );
        assert!(
            db.active_operations().unwrap().is_empty(),
            "in-flight upload operation must be cancelled on job cancellation"
        );

        // Part B: second exec job reuses the warm IDLE pod, enters Running, then is cancelled.
        let t2 = clock.now().as_secs();
        db.insert_job(&PoolJob {
            id: "exec-f2-run".to_string(),
            plan_id: "exec-f2-run".to_string(),
            kind: JobKind::Exec,
            class_id: "f2-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 1200,
            budget_s: 1800,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo f2-run".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/poot-sim-f2-run.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t2,
            updated_at: t2,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        for _ in 0..5 {
            sched.tick().unwrap();
            if db.job("exec-f2-run").unwrap().unwrap().state == JobState::Running {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let run_job = db.job("exec-f2-run").unwrap().unwrap();
        assert_eq!(run_job.state, JobState::Running);
        assert_eq!(run_job.pod_id.as_deref(), Some(pod_id.as_str()));
        let token = run_job.lease_token.expect("lease token");

        // User sends Ctrl-C during Running.
        db.update_job_state(
            "exec-f2-run",
            JobState::Cancelled,
            Some(130),
            Some("cancelled by user signal"),
            clock.now().as_secs(),
        )
        .unwrap();

        clock.advance(Duration::from_secs(30));
        sched.tick().unwrap();
        assert!(
            db.active_leases().unwrap().is_empty(),
            "cancelled Running exec must release its lease immediately"
        );
        assert_eq!(
            db.pool_pod(&pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle,
            "pod must return to IDLE after cancelled Running exec"
        );
        let sess_name = format!("exec-{token}");
        let stopped = world
            .state()
            .pods
            .iter()
            .find(|p| p.id == pod_id)
            .and_then(|p| p.sessions.get(&sess_name))
            .is_some_and(|s| s.stopped);
        assert!(
            stopped,
            "remote tmux session {sess_name} must be stopped on job cancellation"
        );
    }

    /// Finding 3 (rv1679): an upload operation whose `deadline_at <= now_s` must fail immediately instead of
    /// getting re-enqueued with `.max(60)` fresh seconds.
    #[test]
    fn finding3_expired_upload_operation_fails_instead_of_extending_by_60s() {
        let world = SimWorld::new(103, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "f3-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();
        let sha = "b".repeat(64);
        db.insert_job(&PoolJob {
            id: "exec-f3-exp".to_string(),
            plan_id: "exec-f3-exp".to_string(),
            kind: JobKind::Exec,
            class_id: "f3-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 300,
            budget_s: 3600,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo f3".to_string(),
                setup: None,
                uploads: vec![crate::db::pool::UploadSpec {
                    local_path: "/tmp/sim-f3.bin".to_string(),
                    remote_path: "/root/f3.bin".to_string(),
                    sha256: sha.clone(),
                    bytes: 1_800_000_000,
                    patchelf: false,
                }],
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/poot-sim-f3.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        let owner = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1301,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1301".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            103,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        for _ in 0..10 {
            sched.tick().unwrap();
            let j = db.job("exec-f3-exp").unwrap().unwrap();
            if j.state == JobState::Setup && !db.active_operations().unwrap().is_empty() {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let setup_job = db.job("exec-f3-exp").unwrap().unwrap();
        assert_eq!(setup_job.state, JobState::Setup);
        let pod_id = setup_job.pod_id.clone().expect("pod");
        let token = setup_job.lease_token.expect("token");

        // Advance virtual time past `ops[0].deadline_at` (simulating a stalled upload after restart)
        // while still inside the pod's own max_age/deadline, then run a fresh scheduler tick.
        let ops = db.operations_for_lease("exec-f3-exp", token).unwrap();
        assert_eq!(ops.len(), 1);
        let jump_s = (ops[0].deadline_at - clock.now().as_secs()).max(0) as u64 + 10;
        clock.advance(Duration::from_secs(jump_s));
        let mut sched2 = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1301,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1301".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            103,
        );
        sched2.tick().unwrap();
        let after = db.job("exec-f3-exp").unwrap().unwrap();
        assert_eq!(
            after.state,
            JobState::Failed,
            "expired upload op must fail job immediately instead of extending by 60s: {after:?}"
        );
        assert_eq!(
            db.pool_pod(&pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle
        );
    }

    /// Finding 4a (rv1679): scheduler burn check must use `max_burn(self) + sum_{P != self} min(db_live_rate(P),
    /// max_burn(P))` (never summing full `max_burn` across plans to multiply outside-spend slack) and must fail
    /// closed when an active holder has `max_burn == 0.0`.
    #[test]
    fn finding4_scheduler_burn_rate_formula_does_not_multiply_slack_or_fail_open() {
        let world = SimWorld::new(104, 50.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        // Two concurrent plans, each with live_rate = 1.0 USD/h and max_burn = 5.0 USD/h.
        // Effective burn ceiling = 5.0 + min(1.0, 5.0) = 6.0 USD/h (NOT 5.0 + 5.0 = 10.0 USD/h!).
        let i1 = db
            .insert_intent(
                &crate::db::NewIntent {
                    plan_id: "plan-a",
                    class: "c",
                    gpu: "g",
                    cloud: "COMMUNITY",
                    rate: 1.0,
                    expires_at: now_s + 3600,
                },
                now_s,
            )
            .unwrap();
        db.intent_created(i1, "pod-a", 1.0, now_s + 3600).unwrap();
        db.upsert_plan_limit("plan-a", 5.0, now_s).unwrap();

        let i2 = db
            .insert_intent(
                &crate::db::NewIntent {
                    plan_id: "plan-b",
                    class: "c",
                    gpu: "g",
                    cloud: "COMMUNITY",
                    rate: 1.0,
                    expires_at: now_s + 3600,
                },
                now_s,
            )
            .unwrap();
        db.intent_created(i2, "pod-b", 1.0, now_s + 3600).unwrap();
        db.upsert_plan_limit("plan-b", 5.0, now_s).unwrap();

        // Outside spend pushes account spendRate.current to 7.5 USD/h (> 6.0 effective, < buggy 10.0 sum).
        world.state().outside_spend_rate = 7.5;

        let owner = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1401,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1401".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            104,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));
        sched.tick().unwrap();
        assert!(
            db.spend_halts()
                .unwrap()
                .iter()
                .any(|h| h.kind == HaltKind::Burn),
            "account spend 7.5 USD/h > 6.0 USD/h effective ceiling must latch HaltKind::Burn (must not sum full max_burn = 10.0)"
        );

        // Fail-closed test: unrecorded holder (max_burn == 0.0, live_rate = 0.5) must ALSO latch Burn!
        let db2 = Db::open(":memory:").unwrap();
        let i3 = db2
            .insert_intent(
                &crate::db::NewIntent {
                    plan_id: "unrecorded-plan",
                    class: "c",
                    gpu: "g",
                    cloud: "COMMUNITY",
                    rate: 0.5,
                    expires_at: now_s + 3600,
                },
                now_s,
            )
            .unwrap();
        db2.intent_created(i3, "pod-u", 0.5, now_s + 3600).unwrap();
        world.state().outside_spend_rate = 0.5;
        let mut sched2 = Scheduler::new(
            &db2,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1402,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1402".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            104,
        );
        assert!(matches!(
            sched2.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));
        sched2.tick().unwrap();
        assert!(
            db2.spend_halts()
                .unwrap()
                .iter()
                .any(|h| h.kind == HaltKind::Burn),
            "unrecorded holder with max_burn=0.0 and live_rate=0.5 must fail closed and latch HaltKind::Burn"
        );
    }

    /// Finding 4b (rv1679): an unledgered/aged-out candidate pod must be terminated instead of marking a
    /// healthy job `Blocked`, and repeated `SpendGuard` admissions for one `plan_id` must not insert duplicate
    /// identical rows in `budgets`.
    #[test]
    fn finding4_aged_out_pod_does_not_block_healthy_job_and_budgets_are_idempotent() {
        let world = SimWorld::new(105, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "f4-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        // Seed an IDLE pool pod with NO ledger row (simulating stale/missing ledger entry) while still listed.
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1403,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1403".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            105,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        // Create a real pod via a first job, let it become IDLE, then simulate missing ledger entry
        // (e.g. spend_pod_deleted while pool_pod is still IDLE) so admit_pool_deadline refuses with NoPodPrice.
        let mk_exec = |id: &str, t: i64| PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind: JobKind::Exec,
            class_id: "f4-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: None,
            est_s: 300,
            budget_s: 600,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo ok".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: "/tmp/poot-sim-f4.log".to_string(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t,
            updated_at: t,
            started_at: None,
            ended_at: None,
        };
        db.insert_job(&mk_exec("exec-f4-seed", now_s)).unwrap();
        for _ in 0..10 {
            sched.tick().unwrap();
            if db.job("exec-f4-seed").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let seed_pod = db
            .job("exec-f4-seed")
            .unwrap()
            .unwrap()
            .pod_id
            .expect("seed pod");
        assert_eq!(
            db.pool_pod(&seed_pod).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle
        );
        // Simulate missing ledger row on `seed_pod` while it is still IDLE in `pods`.
        db.spend_pod_deleted(&seed_pod, clock.now().as_secs())
            .unwrap();

        // Submit a healthy job: must NOT end Blocked when seed_pod fails `admit_pool_deadline`!
        let t2 = clock.now().as_secs();
        db.insert_job(&mk_exec("exec-f4-ok", t2)).unwrap();

        sched.tick().unwrap();
        let after = db.job("exec-f4-ok").unwrap().unwrap();
        assert_ne!(
            after.state,
            JobState::Blocked,
            "unledgered/aged-out candidate pod must be terminated, never blocking a healthy job: {after:?}"
        );
        assert_eq!(
            db.pool_pod(&seed_pod).unwrap().unwrap().state,
            crate::db::PoolPodState::Terminated,
            "unleasable candidate pod must be terminated"
        );
    }

    /// Finding 4c (rv1679): per-job `max_price_per_hour` prevents leasing an over-cap idle pod, and a fresh
    /// `SpendGuard` admission for the same `plan_id` never inserts duplicate identical `budgets` rows.
    /// Finding 4d (rv1679): an `IDLE` pod whose deadline was left extended (simulating a crash between
    /// `admit_pool_deadline` and `grant_lease`) is pulled back down to `idle_pod_deadline` on takeover/tick.
    #[test]
    fn finding4_price_cap_enforcement_budget_idempotency_and_idle_deadline_reconcile() {
        let scratch = SimScratch::new("f4cd").unwrap();
        let db = Db::open(scratch.db_path.to_str().unwrap()).unwrap();

        let world = SimWorld::new(106, 30.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "f4cd-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        let mk_exec = |id: &str, max_price: Option<f64>, t: i64| PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind: JobKind::Exec,
            class_id: "f4cd-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: max_price,
            est_s: 300,
            budget_s: 600,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "echo ok".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: scratch.dir.join("f4cd.log").to_string_lossy().into_owned(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t,
            updated_at: t,
            started_at: None,
            ended_at: None,
        };

        db.insert_job(&mk_exec("exec-f4cd-1", Some(0.50), now_s))
            .unwrap();
        let owner = ExecOwner {
            hostname: "sim-host".to_string(),
            pid: 1410,
            boot_id: "sim-boot".to_string(),
            start_ticks: "1410".to_string(),
            pid_ns: "sim-ns".to_string(),
        };
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(owner),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            106,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        for _ in 0..10 {
            sched.tick().unwrap();
            if db.job("exec-f4cd-1").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let pod_id = db.job("exec-f4cd-1").unwrap().unwrap().pod_id.expect("pod");
        // Verify budgets row idempotency: create_pod + admit_pool_deadline on two fresh SpendGuards wrote ONLY 1 row!
        {
            let raw = rusqlite::Connection::open(&scratch.db_path).unwrap();
            let count: i64 = raw
                .query_row(
                    "SELECT COUNT(*) FROM budgets WHERE plan_id = 'exec-f4cd-1'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(
                count, 1,
                "fresh SpendGuards across create + lease for one plan_id must not insert duplicate budgets rows"
            );
        }

        // Finding 4d: simulate a crash between `admit_pool_deadline` and `grant_lease` leaving `pod_id` IDLE
        // with an overly long leased deadline (+4 h). Next tick must reconcile it down to <= now + idle_ttl + 5m!
        let t_crash = clock.now().as_secs();
        let inflated_dl = t_crash + 4 * 3600;
        db.spend_update_pod_deadline(&pod_id, inflated_dl).unwrap();
        db.transition_pool_pod_idle(&pod_id, inflated_dl, None, None, None, t_crash)
            .unwrap();
        sched.tick().unwrap();
        let reconciled_pod = db.pool_pod(&pod_id).unwrap().unwrap();
        let expected_idle_bound = clock.now().as_secs() + 900 + 5 * 60;
        assert!(
            reconciled_pod.deadline_at <= expected_idle_bound,
            "IDLE pod deadline {} must be reconciled down to <= {}",
            reconciled_pod.deadline_at,
            expected_idle_bound
        );
        assert!(
            db.spend_live_pod(&pod_id).unwrap().unwrap().expires_at <= expected_idle_bound,
            "ledger expires_at must also be reconciled down"
        );

        // Finding 4c: submit a job with max_price_per_hour = $0.10 (below RTX 3090's $0.22/hr!).
        // Scheduler must NEVER lease the $0.22/hr pod to this job; it terminates the over-cap idle pod.
        let t_cap = clock.now().as_secs();
        db.insert_job(&mk_exec("exec-f4cd-cheap", Some(0.10), t_cap))
            .unwrap();
        sched.tick().unwrap();
        let cheap_job = db.job("exec-f4cd-cheap").unwrap().unwrap();
        assert_eq!(
            cheap_job.state,
            JobState::Queued,
            "job with max_price=0.10 must NOT lease $0.22/hr pod: {cheap_job:?}"
        );
        assert!(cheap_job.pod_id.is_none());
        assert_eq!(
            db.pool_pod(&pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Terminated,
            "idle pod dearer than queued job's max_price_per_hour must be terminated"
        );
    }

    /// Pool replacement for POOT-1705 + POOT-1692 + owner Q6: across consecutive `exec`s on a warm pooled pod
    /// (both normally completed and user-cancelled), each `exec` receives a fresh, isolated
    /// `POOT_KERNEL_CACHE_DIR=/tmp/poot-exec-{token}` and returning the pod to `IDLE` removes that lease's
    /// `/tmp/poot-exec-{token}` kernel cache directory, log file, and detached `.rc` file so per-exec kernel
    /// caches never accumulate on reused pool pods.
    #[test]
    fn per_exec_kernel_caches_older_than_the_last_exec_are_removed() {
        use std::sync::Mutex;

        struct RecordingShell {
            inner: SimShell,
            detached_cmds: Arc<Mutex<Vec<String>>>,
            exec_cmds: Arc<Mutex<Vec<String>>>,
        }

        impl crate::shell::PodShell for RecordingShell {
            fn run(
                &self,
                op: PodOp<'_>,
                deadline: crate::clock::Deadline,
            ) -> std::result::Result<crate::shell::PodReply, crate::shell::PodError> {
                match &op {
                    PodOp::StartDetached {
                        job: Detached::Exec { cmd, .. },
                        ..
                    } => {
                        self.detached_cmds.lock().unwrap().push((*cmd).to_string());
                    }
                    PodOp::Exec { cmd } => {
                        self.exec_cmds.lock().unwrap().push((*cmd).to_string());
                    }
                    _ => {}
                }
                self.inner.run(op, deadline)
            }
        }

        struct RecordingShellFactory {
            world: Arc<SimWorld>,
            detached_cmds: Arc<Mutex<Vec<String>>>,
            exec_cmds: Arc<Mutex<Vec<String>>>,
        }

        impl crate::scheduler::engine::PodShellFactory for RecordingShellFactory {
            fn shell_for(
                &self,
                pod: &crate::db::PoolPod,
                _ssh_key: &str,
            ) -> anyhow::Result<Box<dyn crate::shell::PodShell>> {
                Ok(Box::new(RecordingShell {
                    inner: SimShell::new(Arc::clone(&self.world), pod.id.clone()),
                    detached_cmds: Arc::clone(&self.detached_cmds),
                    exec_cmds: Arc::clone(&self.exec_cmds),
                }))
            }

            fn transfer_endpoint(
                &self,
                _pod: &crate::db::PoolPod,
                _ssh_key: &str,
            ) -> Option<(String, u16, String, std::path::PathBuf)> {
                None
            }
        }

        let scratch = SimScratch::new("kcache-pool").unwrap();
        let world = SimWorld::new(107, 25.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "kcache-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench:latest".to_string(),
                container_disk_gb: 30,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        let mk_exec = |id: &str, t: i64| PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind: JobKind::Exec,
            class_id: "kcache-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: Some(0.50),
            est_s: 300,
            budget_s: 600,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: format!("echo {id}"),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: scratch
                    .dir
                    .join(format!("{id}.log"))
                    .to_string_lossy()
                    .into_owned(),
                image_digest: "sha256:sim".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t,
            updated_at: t,
            started_at: None,
            ended_at: None,
        };

        let detached_cmds = Arc::new(Mutex::new(Vec::new()));
        let exec_cmds = Arc::new(Mutex::new(Vec::new()));
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(RecordingShellFactory {
                world: Arc::clone(&world),
                detached_cmds: Arc::clone(&detached_cmds),
                exec_cmds: Arc::clone(&exec_cmds),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1705,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1705".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            107,
        );
        assert!(matches!(
            sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired { .. }
        ));

        // 1. First exec completes normally -> isolated /tmp/poot-exec-{t1} created then removed on pod return.
        db.insert_job(&mk_exec("exec-kcache-1", now_s)).unwrap();
        for _ in 0..15 {
            sched.tick().unwrap();
            if db.job("exec-kcache-1").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let j1 = db.job("exec-kcache-1").unwrap().unwrap();
        assert_eq!(j1.state, JobState::Done);
        let pod_id = j1.pod_id.clone().expect("pod_id");
        let t1 = j1.lease_token.expect("token 1");

        // 2. Second exec reuses the warm pod, starts Running, then is cancelled -> /tmp/poot-exec-{t2} must ALSO be removed!
        let now2 = clock.now().as_secs();
        db.insert_job(&mk_exec("exec-kcache-2", now2)).unwrap();
        for _ in 0..6 {
            sched.tick().unwrap();
            if db.job("exec-kcache-2").unwrap().unwrap().state == JobState::Running {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let j2 = db.job("exec-kcache-2").unwrap().unwrap();
        assert_eq!(j2.state, JobState::Running);
        assert_eq!(j2.pod_id.as_deref(), Some(pod_id.as_str()));
        let t2 = j2.lease_token.expect("token 2");
        assert_ne!(t1, t2);
        db.update_job_state(
            "exec-kcache-2",
            JobState::Cancelled,
            Some(130),
            Some("cancelled by user"),
            clock.now().as_secs(),
        )
        .unwrap();
        clock.advance(Duration::from_secs(30));
        sched.tick().unwrap();
        assert_eq!(
            db.pool_pod(&pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle
        );

        // 3. Third exec reuses the same warm pod and completes -> distinct /tmp/poot-exec-{t3} created then removed.
        let now3 = clock.now().as_secs();
        db.insert_job(&mk_exec("exec-kcache-3", now3)).unwrap();
        for _ in 0..15 {
            sched.tick().unwrap();
            if db.job("exec-kcache-3").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(30));
        }
        let j3 = db.job("exec-kcache-3").unwrap().unwrap();
        assert_eq!(j3.state, JobState::Done);
        assert_eq!(j3.pod_id.as_deref(), Some(pod_id.as_str()));
        let t3 = j3.lease_token.expect("token 3");
        assert_ne!(t2, t3);

        let detached = detached_cmds.lock().unwrap().clone();
        let execs = exec_cmds.lock().unwrap().clone();
        for tok in [t1, t2, t3] {
            let expected_export = format!(
                "POOT_KERNEL_CACHE_DIR=$(mkdir -p -m 0700 /tmp/poot-exec-{tok} && printf '%s' /tmp/poot-exec-{tok})"
            );
            assert!(
                detached.iter().any(|c| c.contains(&expected_export)),
                "exec lease {tok} must isolate POOT_KERNEL_CACHE_DIR in /tmp/poot-exec-{tok}, got: {detached:?}"
            );
            let dir_arg = format!(" /tmp/poot-exec-{tok} ");
            let rc_arg = format!("/tmp/poot-session-exec-{tok}.rc");
            assert!(
                execs.iter().any(|c| c.starts_with("rm -rf ")
                    && c.contains(&dir_arg)
                    && c.contains(&rc_arg)),
                "pod return after exec lease {tok} (completed or cancelled) must remove /tmp/poot-exec-{tok} and {rc_arg}; got: {execs:?}"
            );
        }
    }

    /// Canary 1679 regression: a pooled `exec` job with `--give-up-after-min 10` and `--provision-timeout-s 1500`
    /// (25m) whose pod takes 15m11s to cold-pull the 34.9 GB image must NOT be cancelled at 10m while its class
    /// pod is actively `Booting`; it leases that pod once boot probe finishes and completes cleanly.
    /// Conversely, if that pod fails to boot (never publishes SSH by 25m) or if RunPod has a true capacity drought
    /// (0 pods created), the job cancels cleanly on `--give-up-after-min` with zero queue wedge and no extra pod.
    #[test]
    fn booting_pod_defers_capacity_give_up_until_boot_settles() {
        // Part A: 15m11s cold image pull (< 25m provision_timeout_s) with 10m give_up_after_min -> completes on 1 pod!
        let cold_boot_toml = r#"
id = "canary1679-cold-boot"
description = "15m11s cold image pull (< 25m provision timeout) completes despite 10m capacity give-up"
mode = "pool_scheduler"
seed = 1679
balance_usd = 30.0
billing_mode = "PREPAID"
budget_usd = 0.50
max_burn_usd_per_hour = 0.78
spend_rate_limit = 80.0
give_up_after_min = 10
max_pod_age_min = 120
provision_timeout_s = 1500
idle_ttl_secs = 900
tick_secs = 30

[[gpu_catalog]]
id = "NVIDIA RTX 2000 Ada Generation"
name = "RTX 2000 Ada"
secure = true
community = false
secure_price = 0.24
community_price = 0.24
cuda_version = "13.2"

[[pod_profiles]]
running_after_secs = 900
ssh_publish_after_secs = 911
uplink_mbps = 5.0
exec_duration_secs = 10

[[jobs]]
id = "exec-canary-ok"
kind = "exec"
class_id = "rtx2000ada-canary"
gpu_types = "NVIDIA RTX 2000 Ada Generation"
cloud = "secure"
max_price_per_hour = 0.28
container_disk_gb = 50
cmd = "nvidia-smi -L && uname -a"
job_budget_secs = 480
submit_at_secs = 0

[expect]
outcome = "completed"
pods_created_min = 1
pods_created_max = 1
max_tick_virtual_secs = 60
"#;
        let cold_boot = Scenario::from_toml(cold_boot_toml).unwrap();
        let ok_report = run_scenario(&cold_boot, None).unwrap();
        assert_eq!(ok_report.outcome, "completed");
        assert_eq!(ok_report.pods_created, 1);

        // Part B: pod never publishes SSH (hits 25m boot deadline past 10m give-up) -> gives up without creating a 2nd pod!
        let boot_timeout_toml = r#"
id = "canary1679-boot-timeout-gives-up"
description = "Boot failure past give_up_after_min cancels job without creating a second pod"
mode = "pool_scheduler"
seed = 1679
balance_usd = 30.0
billing_mode = "PREPAID"
budget_usd = 2.00
max_burn_usd_per_hour = 0.78
spend_rate_limit = 80.0
give_up_after_min = 10
max_pod_age_min = 120
provision_timeout_s = 1500
idle_ttl_secs = 900
tick_secs = 30

[[gpu_catalog]]
id = "NVIDIA RTX 2000 Ada Generation"
name = "RTX 2000 Ada"
secure = true
community = false
secure_price = 0.24
community_price = 0.24
cuda_version = "13.2"

[[pod_profiles]]
running_after_secs = 30
uplink_mbps = 5.0
exec_duration_secs = 10

[[pod_profiles]]
running_after_secs = 20
ssh_publish_after_secs = 30
uplink_mbps = 5.0
exec_duration_secs = 10

[[jobs]]
id = "exec-canary-bootfail"
kind = "exec"
class_id = "rtx2000ada-canary"
gpu_types = "NVIDIA RTX 2000 Ada Generation"
cloud = "secure"
max_price_per_hour = 0.28
container_disk_gb = 50
cmd = "nvidia-smi -L"
job_budget_secs = 480
submit_at_secs = 0

[expect]
outcome = "gave_up"
pods_created_min = 1
pods_created_max = 1
max_tick_virtual_secs = 60
"#;
        let boot_timeout = Scenario::from_toml(boot_timeout_toml).unwrap();
        let fail_report = run_scenario(&boot_timeout, None).unwrap();
        assert_eq!(fail_report.outcome, "gave_up");
        assert_eq!(
            fail_report.pods_created, 1,
            "must not rent a second pod when boot failed after give_up_after_min"
        );

        // Part C: true capacity drought (0 pods available) still cancels promptly at 10m despite 25m provision_timeout_s.
        let drought_toml = r#"
id = "canary1679-pool-drought"
description = "Pool capacity drought cancels at 10m give_up_after_min with zero spend"
mode = "pool_scheduler"
seed = 1679
balance_usd = 30.0
billing_mode = "PREPAID"
budget_usd = 0.50
max_burn_usd_per_hour = 0.78
spend_rate_limit = 80.0
give_up_after_min = 10
max_pod_age_min = 120
provision_timeout_s = 1500
idle_ttl_secs = 900
tick_secs = 30

[[gpu_catalog]]
id = "NVIDIA RTX 2000 Ada Generation"
name = "RTX 2000 Ada"
secure = true
community = false
secure_price = 0.24
community_price = 0.24
cuda_version = "13.2"

[[jobs]]
id = "exec-canary-drought"
kind = "exec"
class_id = "rtx2000ada-canary"
gpu_types = "NVIDIA RTX 2000 Ada Generation"
cloud = "secure"
max_price_per_hour = 0.28
container_disk_gb = 50
cmd = "nvidia-smi -L"
job_budget_secs = 480
submit_at_secs = 0

[[events]]
kind = "capacity_drought"
at_secs = 0
duration_secs = 1800
gpu_type = "NVIDIA RTX 2000 Ada Generation"
cloud = "SECURE"

[expect]
outcome = "gave_up"
pods_created_min = 0
pods_created_max = 0
expect_zero_spend = true
max_tick_virtual_secs = 60
"#;
        let drought = Scenario::from_toml(drought_toml).unwrap();
        let drought_report = run_scenario(&drought, None).unwrap();
        assert_eq!(drought_report.outcome, "gave_up");
        assert_eq!(drought_report.pods_created, 0);
        assert!(
            drought_report.virtual_elapsed_secs <= 660,
            "capacity drought must cancel at 10m give-up, not 25m provision timeout: elapsed={}s",
            drought_report.virtual_elapsed_secs
        );
    }

    /// POOT-1674 (item 2): when `--max-cmd` (`budget_s`) fires on a running `exec` job, finished steps'
    /// output is streamed incrementally while running and pulled back in full at timeout, while the job
    /// still ends `Failed` (`rc=124`, naming `--max-cmd`) rather than turning into a silent exit-0 pass.
    #[test]
    fn exec_timeout_pulls_back_finished_step_results_and_fails_cleanly() {
        let scratch = SimScratch::new("exec-timeout-pullback").unwrap();
        let world = SimWorld::new(1674, 25.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "timeout-class".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
                container_disk_gb: 40,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(0.50),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        let local_log = scratch.dir.join("exec-timeout.log");
        let job = PoolJob {
            id: "exec-timeout-1".to_string(),
            plan_id: "exec-timeout-1".to_string(),
            kind: JobKind::Exec,
            class_id: "timeout-class".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: Some(0.50),
            est_s: 60,
            budget_s: 60, // --max-cmd 60s
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "bash /root/ptx-pod-lane-remote.sh".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: local_log.to_string_lossy().into_owned(),
                image_digest: "sha256:abc".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        };
        db.insert_job(&job).unwrap();

        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1674,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1674".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            1674,
        );
        sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap();

        // Tick 1 creates the pod; adjust pod's exec_duration to 300s (> 60s budget_s) with step-1 output.
        sched.tick().unwrap();
        let finished_step_out = "===CHECKPOINT-RESULTS-BEGIN===\ngreen-checkpoint-xml\n===CHECKPOINT-RESULTS-END===\nCHECKPOINT_EXIT=0\n";
        {
            let mut st = world.state();
            st.pods[0].exec_duration = Duration::from_secs(300);
            st.pods[0].exec_stdout = finished_step_out.to_string();
        }

        // Advance until the job enters Running (before --max-cmd 60s expires).
        for _ in 0..8 {
            clock.advance(Duration::from_secs(15));
            sched.tick().unwrap();
            if db.job("exec-timeout-1").unwrap().unwrap().state == JobState::Running {
                break;
            }
        }
        assert_eq!(
            db.job("exec-timeout-1").unwrap().unwrap().state,
            JobState::Running
        );

        // One tick into Running (at +20s < 60s budget_s): finished step 1 output is already streamed locally!
        clock.advance(Duration::from_secs(20));
        sched.tick().unwrap();
        assert_eq!(
            db.job("exec-timeout-1").unwrap().unwrap().state,
            JobState::Running
        );
        let streamed_mid_run = std::fs::read_to_string(&local_log).unwrap_or_default();
        assert!(
            streamed_mid_run.contains("CHECKPOINT_EXIT=0")
                && streamed_mid_run.contains("green-checkpoint-xml"),
            "finished step output must be pulled back while Running before timeout; got: {streamed_mid_run:?}"
        );

        // Now step 2 writes another line before --max-cmd (60s) fires.
        {
            let mut st = world.state();
            st.pods[0]
                .exec_stdout
                .push_str("===SPEED-BEGIN===\nabba\n===SPEED-END===\nSPEED_1_EXIT=0\n");
        }
        clock.advance(Duration::from_secs(50));
        sched.tick().unwrap();

        let ended = db.job("exec-timeout-1").unwrap().unwrap();
        assert_eq!(
            ended.state,
            JobState::Failed,
            "timed-out exec must fail, never succeed"
        );
        assert_eq!(ended.exit_code, Some(124));
        assert!(
            ended
                .reason
                .as_deref()
                .unwrap_or_default()
                .contains("exceeded --max-cmd"),
            "reason must name --max-cmd: {:?}",
            ended.reason
        );
        let full_pulled = std::fs::read_to_string(&local_log).unwrap_or_default();
        assert!(
            full_pulled.contains("green-checkpoint-xml") && full_pulled.contains("SPEED_1_EXIT=0"),
            "all finished steps' output must be present without duplication after --max-cmd timeout: {full_pulled:?}"
        );
        assert_eq!(
            full_pulled.matches("CHECKPOINT_EXIT=0").count(),
            1,
            "incremental + final pull must not duplicate earlier output: {full_pulled:?}"
        );
    }

    /// POOT-1674 (item 3): a warm `IDLE` pool pod must match the full requested pod shape (image, GPU count,
    /// GPU type, cloud, container disk, data center, CUDA floor, env, and known price within cap), or be
    /// refused/replaced instead of matching on image + price cap alone.
    #[test]
    fn warm_pod_must_match_full_shape_or_be_refused() {
        let scratch = SimScratch::new("warm-pod-full-shape").unwrap();
        let world = SimWorld::new(1675, 25.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        // 1. Run a 1-GPU, 40 GB disk, COMMUNITY RTX 3090 job on class "shared-pool" so the pod becomes warm IDLE.
        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "shared-pool".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
                container_disk_gb: 40,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(1.0),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        let mk_job = |id: &str, t: i64| PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind: JobKind::Exec,
            class_id: "shared-pool".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: Some(1.0),
            est_s: 60,
            budget_s: 60,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "true".to_string(),
                setup: None,
                uploads: Vec::new(),
                ssh_key: "sim-key".to_string(),
                log_path: scratch
                    .dir
                    .join(format!("{id}.log"))
                    .to_string_lossy()
                    .into_owned(),
                image_digest: "sha256:abc".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: t,
            updated_at: t,
            started_at: None,
            ended_at: None,
        };

        db.insert_job(&mk_job("job-warm-1", now_s)).unwrap();
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(SimShellFactory {
                world: Arc::clone(&world),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1675,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1675".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            1675,
        );
        sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap();

        for _ in 0..12 {
            sched.tick().unwrap();
            if db.job("job-warm-1").unwrap().unwrap().state == JobState::Done {
                break;
            }
            clock.advance(Duration::from_secs(15));
        }
        let j1 = db.job("job-warm-1").unwrap().unwrap();
        assert_eq!(j1.state, JobState::Done);
        let warm_pod_id = j1.pod_id.unwrap();
        assert_eq!(
            db.pool_pod(&warm_pod_id).unwrap().unwrap().state,
            crate::db::PoolPodState::Idle
        );

        // 2. Now request a 2-GPU, 150 GB disk, SECURE RTX 4090 pod with the SAME image and price cap!
        let now2 = clock.now().as_secs();
        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "shared-pool".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 4090".to_string()],
                clouds: vec!["SECURE".to_string()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
                container_disk_gb: 150,
                gpu_count: 2,
                min_cuda: None,
                max_price_per_hour: Some(1.0),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now2,
        )
        .unwrap();
        db.insert_job(&mk_job("job-mismatch-2", now2)).unwrap();

        clock.advance(Duration::from_secs(15));
        sched.tick().unwrap();
        let j2 = db.job("job-mismatch-2").unwrap().unwrap();
        assert_ne!(
            j2.pod_id.as_deref(),
            Some(warm_pod_id.as_str()),
            "warm 1-GPU 40GB COMMUNITY RTX 3090 pod must NOT be leased to a 2-GPU 150GB SECURE RTX 4090 job!"
        );
    }

    /// Regression for POOT-1679 Round-4 review (Finding 1): a non-zero `patchelf` exit on a `--bin`
    /// upload must immediately fail the `exec` job (`JobState::Failed`, `exit_code = Some(1)`), release
    /// the lease (`LeaseState::Released`) without ever calling `StartDetached` or wedging `JobState::Setup`
    /// until pod dead-man kill + requeue, and return the healthy pod to `PoolPodState::Idle`.
    #[test]
    fn patchelf_failure_fails_exec_job_immediately_and_returns_pod_to_idle() {
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::clock::Deadline;
        use crate::db::pool::{ExecJobPayload, GpuClassConfig, LeaseState, PoolJob, UploadSpec};
        use crate::scheduler::decide::SchedulerPolicy;
        use crate::shell::{PodError, PodOp, PodReply, PodShell};

        struct PatchelfFailingShell {
            inner: SimShell,
            start_detached_calls: Arc<AtomicUsize>,
        }

        impl PodShell for PatchelfFailingShell {
            fn run(
                &self,
                op: PodOp<'_>,
                deadline: Deadline,
            ) -> std::result::Result<PodReply, PodError> {
                match &op {
                    PodOp::Exec { cmd } if cmd.contains("patchelf") => {
                        Ok(PodReply::Exec(crate::ssh::Run {
                            code: 1,
                            stdout: String::new(),
                            stderr: "patchelf: not an ELF executable".to_string(),
                        }))
                    }
                    PodOp::StartDetached { .. } => {
                        self.start_detached_calls.fetch_add(1, Ordering::SeqCst);
                        self.inner.run(op, deadline)
                    }
                    _ => self.inner.run(op, deadline),
                }
            }
        }

        struct PatchelfFailingShellFactory {
            world: Arc<SimWorld>,
            start_detached_calls: Arc<AtomicUsize>,
        }

        impl PodShellFactory for PatchelfFailingShellFactory {
            fn shell_for(&self, pod: &PoolPod, _ssh_key: &str) -> Result<Box<dyn PodShell>> {
                Ok(Box::new(PatchelfFailingShell {
                    inner: SimShell::new(Arc::clone(&self.world), pod.id.clone()),
                    start_detached_calls: Arc::clone(&self.start_detached_calls),
                }))
            }

            fn transfer_endpoint(
                &self,
                _pod: &PoolPod,
                _ssh_key: &str,
            ) -> Option<(String, u16, String, PathBuf)> {
                None
            }
        }

        let scratch = SimScratch::new("patchelf-fail").unwrap();
        let bin_path = scratch.dir.join("not-an-elf.bin");
        std::fs::write(&bin_path, b"not-an-elf").unwrap();
        let local_log = scratch.dir.join("patchelf-fail.log");

        let world = SimWorld::new(1679, 50.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open_sim(scratch.db_path.to_str().unwrap()).unwrap();
        let clock = world.clock();
        let now_s = clock.now().as_secs();

        db.upsert_gpu_class(
            &GpuClassConfig {
                id: "ada-pool".to_string(),
                gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
                clouds: vec!["COMMUNITY".to_string()],
                image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
                container_disk_gb: 40,
                gpu_count: 1,
                min_cuda: None,
                max_price_per_hour: Some(1.0),
                idle_ttl_secs: 900,
                boot_deadline_secs: 1200,
                max_age_secs: 12 * 3600,
                data_centers: Vec::new(),
                env: HashMap::new(),
                min_uplink_mbps: 1.0,
            },
            now_s,
        )
        .unwrap();

        db.insert_job(&PoolJob {
            id: "exec-patchelf-fail".to_string(),
            plan_id: "exec:exec-patchelf-fail".to_string(),
            kind: JobKind::Exec,
            class_id: "ada-pool".to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 5.0,
            max_price_per_hour: Some(1.0),
            est_s: 60,
            budget_s: 480,
            give_up_at: None,
            payload_json: serde_json::to_string(&ExecJobPayload {
                cmd: "/root/not-an-elf.bin".to_string(),
                setup: None,
                uploads: vec![UploadSpec {
                    local_path: bin_path.to_string_lossy().into_owned(),
                    remote_path: "/root/not-an-elf.bin".to_string(),
                    sha256: "b".repeat(64),
                    bytes: 10,
                    patchelf: true,
                }],
                ssh_key: "sim-key".to_string(),
                log_path: local_log.to_string_lossy().into_owned(),
                image_digest: "sha256:abc".to_string(),
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now_s,
            updated_at: now_s,
            started_at: None,
            ended_at: None,
        })
        .unwrap();

        let start_detached_calls = Arc::new(AtomicUsize::new(0));
        let mut sched = Scheduler::new(
            &db,
            env.client().unwrap(),
            Arc::new(clock.clone()),
            Box::new(PatchelfFailingShellFactory {
                world: Arc::clone(&world),
                start_detached_calls: Arc::clone(&start_detached_calls),
            }),
            Box::new(SimTransferPool::new(Arc::clone(&world))),
            Some(ExecOwner {
                hostname: "sim-host".to_string(),
                pid: 1679,
                boot_id: "sim-boot".to_string(),
                start_ticks: "1679".to_string(),
                pid_ns: "sim-ns".to_string(),
            }),
            SchedulerConfig {
                shadow: false,
                default_ssh_key: "sim-key".to_string(),
                default_pubkey: String::new(),
                policy: SchedulerPolicy::default(),
                spend_limits: SpendLimits::STANDARD,
            },
            1679,
        );
        sched.acquire_leadership(|_| OwnerLiveness::Dead).unwrap();

        for _ in 0..10 {
            sched.tick().unwrap();
            if db
                .job("exec-patchelf-fail")
                .unwrap()
                .unwrap()
                .state
                .is_terminal()
            {
                break;
            }
            clock.advance(Duration::from_secs(15));
        }

        let job = db.job("exec-patchelf-fail").unwrap().unwrap();
        assert_eq!(
            job.state,
            JobState::Failed,
            "patchelf failure must deterministically fail the exec job instead of wedging Setup: {job:?}"
        );
        assert_eq!(job.exit_code, Some(1));
        let reason = job.reason.as_deref().unwrap_or("");
        assert!(
            reason.contains("patchelf") && reason.contains("not an ELF executable"),
            "job failure reason must report patchelf stderr, got: {reason:?}"
        );
        assert_eq!(
            start_detached_calls.load(Ordering::SeqCst),
            0,
            "StartDetached must never run an unpatched --bin upload"
        );
        let pod_id = job.pod_id.expect("job had a leased pod");
        let token = job.lease_token.expect("job had a lease token");
        let lease = db.lease_by_token(token).unwrap().unwrap();
        assert_eq!(lease.state, LeaseState::Released);
        let pod = db.pool_pod(&pod_id).unwrap().unwrap();
        assert_eq!(pod.state, crate::db::PoolPodState::Idle);
        assert_eq!(
            world.state().pods.len(),
            1,
            "deterministic patchelf failure must not requeue or rent replacement pods"
        );
    }
}
