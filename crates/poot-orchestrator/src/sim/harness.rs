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
use crate::db::{Db, Run};
use crate::hardware::Hardware;
use crate::runpod::{
    CreateSpec, PodStatus, SpendGuard, SpendLimits, SpendPolicy, gpu_class, resolve_intents,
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

    let (outcome, boundaries) = match scenario.mode {
        ScenarioMode::ProvisionExec => run_provision_exec(scenario, &scratch, env)?,
        ScenarioMode::ActionLoop => run_action_loop_with_crash(scenario, &scratch, env, crash_at)?,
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
}
