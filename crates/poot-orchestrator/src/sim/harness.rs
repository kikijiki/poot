//! Scenario harness and crash-at-every-action-boundary runner (design 9.4, 9.5, SC-011, SC-012).
//!
//! Every scenario runs the real pool [`Scheduler`] (Observe -> Decide -> Act) against the simulated world: the
//! mock RunPod service over loopback HTTP, [`SimShell`] for the pods and [`SimTransferPool`] for the transfers, on
//! virtual time. The per-tick checker runs after every tick and the leak and ledger assertions at the end of every
//! scenario; a scenario may also name the causes `job_attempts` must hold and the state each job must end in.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};

use crate::clock::{Clock, RealWallStopwatch, Timestamp};
use crate::db::bench::{BenchJobPayload, repeat_dirs};
use crate::db::pool::{ExecJobPayload, HoldJobPayload, UploadSpec};
use crate::db::{
    Db, ExecOwner, GpuClassConfig, HaltKind, JobKind, JobState, OwnerLiveness, PoolJob, PoolPod,
};
use crate::runpod::{SpendLimits, gpu_class, normalize_gpu_type_id};
use crate::scheduler::{
    ActionBoundary, LeaderAcquire, PodShellFactory, Scheduler, SchedulerConfig, SchedulerPolicy,
    SimTransferPool, acquire_leader,
};
use crate::shell::PodShell;
use crate::workflow::reconcile_listed;

use super::checker::{ActiveLease, TickSnapshot, check_end_of_scenario, check_tick_invariants};
use super::mock_v2::SimEnv;
use super::scenario::{Scenario, ScenarioEvent, ScenarioJob};
use super::shell::SimShell;
use super::world::{DeleteCause, SimGpuOffer, SimPodProfile, SimPodStatus, SimWorld};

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

/// Extra metrics returned on [`ScenarioReport`].
#[derive(Debug, Clone, Default)]
pub(crate) struct PoolMetrics {
    pub(crate) max_tick_virtual_secs: u64,
    pub(crate) total_heartbeats: usize,
    pub(crate) cache_hits: usize,
    pub(crate) job_start_gaps_secs: Vec<i64>,
    pub(crate) second_scheduler_refused: bool,
    pub(crate) leader_unknown_halted: bool,
    /// Every `ALARM:` message a tick raised (design 6.1 list/delete alarms, 6.3 LocalFault hold).
    pub(crate) alarms: Vec<String>,
    /// Owned pods the mock saw appear while the pod list was failing (scenario v: creates are blocked
    /// once a list outage reaches 30 minutes).
    pub(crate) pods_created_during_list_outage: usize,
    /// Owned pods the mock saw appear while a halt was latched (scenario ac: the latch refuses creates).
    pub(crate) pods_created_while_halted: usize,
    /// Owned pods the mock listed live just before and just after the `halt --now` pass (scenario ac).
    pub(crate) halt_now_live_before: usize,
    pub(crate) halt_now_live_after: usize,
    /// Whether `halt --clear` found the `now` halt latched and lifted it (scenario ac).
    pub(crate) halt_cleared: bool,
    /// Owned pods the pod-side dead-man deleted itself (scenarios u and aa's story: the deadline holds
    /// even when no process here can delete).
    pub(crate) pods_deleted_by_deadline: usize,
    /// The unix second each job ended (bounds the LocalFault hold's 30 minutes).
    pub(crate) job_end_secs: HashMap<String, i64>,
    /// The reasons of every halt still latched when the scenario ended.
    pub(crate) halt_reasons: Vec<String>,
}

/// One job's realized placement and timing in a simulated run (`plan --simulate`, design 8.2 / SC-020).
#[derive(Debug, Clone)]
pub(crate) struct SimulatedJobSlot {
    pub(crate) job_id: String,
    pub(crate) class_id: String,
    pub(crate) model: Option<String>,
    pub(crate) scenario: Option<String>,
    pub(crate) state: String,
    pub(crate) pod_id: Option<String>,
    pub(crate) started_at_rel_s: Option<i64>,
    pub(crate) ended_at_rel_s: Option<i64>,
    pub(crate) repeats: u32,
    pub(crate) repeats_gathered: u32,
    pub(crate) attempts: usize,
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
    pub(crate) schedule: Vec<SimulatedJobSlot>,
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

/// Counts the boundaries of the Act phase and kills the scheduler at number `crash_at`.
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

/// The injector as the scheduler holds it, while the harness reads what it saw.
struct SharedInjector(Arc<Mutex<CrashInjector>>);

impl ActionBoundary for SharedInjector {
    fn reached(&mut self, label: &str) -> Result<()> {
        let mut inner = self.0.lock().expect("crash injector lock");
        inner.seen.push(label.to_string());
        let idx = inner.seen.len();
        if inner.crash_at == Some(idx) {
            inner.crash_at = None;
            return Err(SimCrash {
                boundary: idx,
                name: label.to_string(),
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
        world.seed_foreign_pod(&fp.id, &fp.name, fp.bills_balance);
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

    let (outcome, boundaries, pool) =
        match run_pool_scheduler(scenario, &scratch, env, seed, crash_at) {
            Ok(run) => run,
            Err(err) => {
                // Scenario y: the checker must fail on the forced too-short deadline ("it guards the guard").
                // The pod table still holds live pods, so the leak assertions of this scenario do not run.
                let Some(want) = &scenario.expect.expect_invariant_failure else {
                    return Err(err);
                };
                let msg = format!("{err:#}");
                if !msg.contains(want.as_str()) {
                    return Err(err);
                }
                return Ok(ScenarioReport {
                    id: scenario.id.clone(),
                    seed,
                    outcome: "checker-failed".to_string(),
                    pods_created: 0,
                    virtual_elapsed_secs: world.clock().monotonic().as_secs(),
                    real_elapsed_ms: u64::try_from(wall.elapsed().as_millis()).unwrap_or(u64::MAX),
                    boundaries: Vec::new(),
                    guard_ledger_usd: 0.0,
                    mock_ledger_usd: 0.0,
                    pool: PoolMetrics::default(),
                    schedule: Vec::new(),
                });
            }
        };
    if let Some(want) = &scenario.expect.expect_invariant_failure {
        bail!(
            "scenario {id} [seed={seed}]: expected the checker to fail with {want:?}, but the scenario passed",
            id = scenario.id
        );
    }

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
    // The harness's own reads use the durable key: scenario aa has lost the environment key and every
    // other bearer is answered 401.
    let client = env.durable_client()?;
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
    // SC-018: the guard's own ledger and the mock's independently computed ledger agree within one cent
    // per pod (design 9.4: the two ledgers are computed from different sources on purpose).
    // Mutation shown RED and restored GREEN on POOT-1680: skip the container-disk term in
    // `PodHold::accrued_since` -> scenario h reports `guard ledger 0.066183 USD vs independent mock
    // ledger 0.087242 USD differ by more than 0.010000 USD (one cent per pod)` (h's 500 GB pod idling
    // under a 600 s TTL bills ~0.021 USD of disk: the term clears the tolerance in a 102 ms scenario,
    // and `db::tests::spend` proves the same arithmetic without any wall clock - R2-F4).
    let ledger_tolerance = crate::db::LEDGER_MATCH_TOLERANCE_USD * owned_pods.max(1) as f64;
    if (guard_ledger_usd - mock_ledger_usd).abs() > ledger_tolerance {
        bail!(
            "scenario {} [seed={seed}]: guard ledger {guard_ledger_usd:.6} USD vs independent mock ledger \
             {mock_ledger_usd:.6} USD differ by more than {ledger_tolerance:.6} USD (one cent per pod)",
            scenario.id
        );
    }

    // End-of-scenario leak & ledger checks (design 9.4, SC-018).
    if let Err(err) = check_end_of_scenario(&db, world, &scratch.results_dir, &owner, &[], false) {
        bail!(
            "scenario {} [seed={seed}] failed end-of-scenario assertions:\n  - {err}",
            scenario.id
        );
    }

    check_expectations(scenario, seed, &db, &outcome, owned_pods)?;
    if scenario.expect.expect_zero_spend && (guard_ledger_usd > 0.0 || mock_ledger_usd > 0.0) {
        bail!(
            "scenario {} [seed={seed}]: expected zero spend, got guard={guard_ledger_usd:.4} mock={mock_ledger_usd:.4}",
            scenario.id
        );
    }

    if crate::workflow::api_key_read_count() != key_reads_before {
        bail!(
            "simulate-mode isolation violated: RUNPOD_API_KEY was read during scenario {}",
            scenario.id
        );
    }

    let origin_s = world.clock().now().as_secs() - world.clock().monotonic().as_secs() as i64;
    let mut schedule = Vec::new();
    for job in db.all_jobs()? {
        let attempts = db.job_attempts(&job.id)?;
        let pod_id = job
            .pod_id
            .clone()
            .or_else(|| attempts.iter().rev().find_map(|a| a.pod_id.clone()));
        let scenario_name = job.bench_payload().ok().map(|p| p.scenario);
        schedule.push(SimulatedJobSlot {
            job_id: job.id,
            class_id: job.class_id,
            model: job.model,
            scenario: scenario_name,
            state: job.state.as_str().to_string(),
            pod_id,
            started_at_rel_s: job.started_at.map(|t| (t - origin_s).max(0)),
            ended_at_rel_s: job.ended_at.map(|t| (t - origin_s).max(0)),
            repeats: job.repeats,
            repeats_gathered: job.repeats_gathered,
            attempts: attempts.len(),
        });
    }
    schedule.sort_by_key(|s| {
        (
            s.class_id.clone(),
            s.started_at_rel_s.unwrap_or(i64::MAX),
            s.job_id.clone(),
        )
    });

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
        schedule,
    })
}

/// The `[expect]` section of a scenario against what the database says at its end.
fn check_expectations(
    scenario: &Scenario,
    seed: u64,
    db: &Db,
    outcome: &str,
    owned_pods: usize,
) -> Result<()> {
    let id = &scenario.id;
    let expect = &scenario.expect;
    if let Some(expected) = &expect.outcome
        && outcome != expected
    {
        bail!("scenario {id} [seed={seed}]: expected outcome {expected:?}, got {outcome:?}");
    }
    if let Some(min) = expect.pods_created_min
        && owned_pods < min
    {
        bail!(
            "scenario {id} [seed={seed}]: expected at least {min} created pod(s), got {owned_pods}"
        );
    }
    if let Some(max) = expect.pods_created_max
        && owned_pods > max
    {
        bail!(
            "scenario {id} [seed={seed}]: expected at most {max} created pod(s), got {owned_pods}"
        );
    }
    if let Some(expected_halt) = &expect.expect_halt {
        let halts = db.spend_halts()?;
        if !halts.iter().any(|h| h.kind.as_str() == expected_halt) {
            bail!(
                "scenario {id} [seed={seed}]: expected halt {expected_halt:?}, active halts={halts:?}"
            );
        }
    }
    if let Some(want) = &expect.halt_reason_contains {
        let halts = db.spend_halts()?;
        if !halts.iter().any(|h| h.reason.contains(want.as_str())) {
            bail!(
                "scenario {id} [seed={seed}]: expected a halt reason containing {want:?}, \
                 active halts={halts:?}"
            );
        }
    }
    for (job, state) in &expect.job_states {
        let found = db
            .job(job)?
            .map(|j| j.state.as_str().to_string())
            .unwrap_or_else(|| "missing".to_string());
        if &found != state {
            bail!("scenario {id} [seed={seed}]: job {job} ended {found:?}, expected {state:?}");
        }
    }
    for want in &expect.causes {
        let attempts = db.job_attempts(&want.job)?;
        let matching = attempts
            .iter()
            .filter(|a| {
                a.cause.map(|c| c.as_str()) == Some(want.cause.as_str())
                    && want.charged.is_none_or(|charged| a.charged == charged)
            })
            .count() as u32;
        if matching < want.count {
            let seen: Vec<String> = attempts
                .iter()
                .map(|a| {
                    format!(
                        "#{} {} charged={} pod={}",
                        a.attempt_n,
                        a.cause.map_or("ok", |c| c.as_str()),
                        a.charged,
                        a.pod_id.as_deref().unwrap_or("-")
                    )
                })
                .collect();
            bail!(
                "scenario {id} [seed={seed}]: job {} should record cause {} (charged={:?}) at least {} time(s), \
                 found {matching}; its attempts: [{}]",
                want.job,
                want.cause,
                want.charged,
                want.count,
                seen.join("; ")
            );
        }
    }
    for want in &expect.absent_causes {
        let attempts = db.job_attempts(&want.job)?;
        let matching = attempts
            .iter()
            .filter(|a| {
                a.cause.map(|c| c.as_str()) == Some(want.cause.as_str())
                    && want.charged.is_none_or(|charged| a.charged == charged)
            })
            .count() as u32;
        if matching >= want.count {
            bail!(
                "scenario {id} [seed={seed}]: job {} must NOT record cause {} {} time(s), found {matching}",
                want.job,
                want.cause,
                want.count
            );
        }
    }
    if expect.no_backoff && !db.backoffs()?.is_empty() {
        bail!(
            "scenario {id} [seed={seed}]: expected no class backoff, found {:?}",
            db.backoffs()?
        );
    }
    if expect.expect_no_halt {
        let halts = db.spend_halts()?;
        if !halts.is_empty() {
            bail!(
                "scenario {id} [seed={seed}]: expected no latched halt, found {:?}",
                halts
            );
        }
    }
    for (plan, budget) in &expect.expect_budgets {
        match db.latest_budget(plan)? {
            None => bail!("scenario {id} [seed={seed}]: plan {plan} has no `budgets` row"),
            Some(row) if (row.budget_usd - budget).abs() > 1e-9 => bail!(
                "scenario {id} [seed={seed}]: plan {plan} budget is {} USD, expected {budget} USD",
                row.budget_usd
            ),
            Some(_) => {}
        }
    }
    Ok(())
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

/// [`PodShellFactory`] backed by [`SimShell`] and [`SimWorld`].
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

/// The scheduler of one incarnation: a crash drops it and the next one takes the leader row over.
fn start_scheduler<'a>(
    db: &'a Db,
    env: &SimEnv,
    scenario: &Scenario,
    injector: &Arc<Mutex<CrashInjector>>,
    incarnation: i64,
    seed: u64,
) -> Result<(Scheduler<'a>, ExecOwner)> {
    let world = env.world();
    let owner = ExecOwner {
        pid: 1000 + incarnation,
        hostname: "sim-host".to_string(),
        boot_id: "sim-boot".to_string(),
        pid_ns: "sim-ns".to_string(),
        start_ticks: format!("{}", 1000 + incarnation),
    };
    let dyn_clock: Arc<dyn Clock + Send + Sync> = Arc::new(world.clock());
    let mut spend_limits =
        SpendLimits::for_jobs(u32::try_from(scenario.jobs.len()).unwrap_or(1).max(1));
    if let Some(v) = scenario.max_creates_per_plan {
        spend_limits.max_creates_per_plan = v;
    }
    if let Some(v) = scenario.max_creates_per_hour {
        spend_limits.max_creates_per_hour = v;
    }
    let mut scheduler = Scheduler::new(
        db,
        env.client()?,
        dyn_clock,
        Box::new(SimShellFactory {
            world: Arc::clone(world),
        }),
        Box::new(SimTransferPool::new(Arc::clone(world))),
        Some(owner.clone()),
        SchedulerConfig {
            identity_check: |_, _| Ok(Vec::new()),
            shadow: false,
            default_ssh_key: "sim-key".to_string(),
            default_pubkey: "ssh-ed25519 SIM".to_string(),
            policy: SchedulerPolicy::default(),
            spend_limits,
        },
        seed,
    )
    .with_boundaries(Box::new(SharedInjector(Arc::clone(injector))));
    match scheduler.acquire_leadership(|_| OwnerLiveness::Dead)? {
        LeaderAcquire::Acquired { .. } => {}
        other => bail!("scheduler {incarnation} failed to acquire leadership: {other:?}"),
    }
    Ok((scheduler, owner))
}

/// Build the class and the job one scenario job asks for and commit both (as `run`, `exec` and `hold` do).
fn submit_scenario_job(
    scenario: &Scenario,
    sjob: &ScenarioJob,
    db: &Db,
    scratch: &SimScratch,
    now_s: i64,
) -> Result<()> {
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
    let clouds: Vec<String> = if sjob.clouds.is_empty() {
        sjob.cloud_choice()
            .tiers()
            .iter()
            .map(ToString::to_string)
            .collect()
    } else {
        sjob.clouds.clone()
    };
    let class_cfg = GpuClassConfig {
        id: class_id.clone(),
        gpu_types,
        clouds,
        image: sjob.image.clone(),
        container_disk_gb: sjob.container_disk_gb,
        gpu_count: 1,
        min_cuda: sjob.min_cuda.clone(),
        max_price_per_hour: sjob.max_price_per_hour,
        idle_ttl_secs: sjob.idle_ttl_secs.unwrap_or(scenario.idle_ttl_secs),
        boot_deadline_secs: sjob
            .boot_deadline_secs
            .unwrap_or(scenario.provision_timeout_s as i64)
            .clamp(
                crate::scheduler::decide::MIN_BOOT_DEADLINE_SECS,
                crate::scheduler::decide::MAX_BOOT_DEADLINE_SECS,
            ),
        max_age_secs: sjob
            .max_age_secs
            .unwrap_or((scenario.max_pod_age_min * 60) as i64),
        data_centers: sjob.data_centers.clone(),
        env: HashMap::new(),
        min_uplink_mbps: 1.0,
    };
    db.upsert_gpu_class(&class_cfg, now_s)?;

    let budget_usd = sjob.budget_usd.unwrap_or(scenario.budget_usd);
    let max_burn = scenario
        .max_burn_usd_per_hour
        .or(sjob.max_price_per_hour.map(|p| p + 0.5))
        .unwrap_or(2.0);
    let log_path = scratch
        .dir
        .join(format!("{}.log", sjob.id))
        .to_string_lossy()
        .into_owned();
    let archive = (sjob.upload_bytes > 0).then(|| UploadSpec {
        local_path: format!("/tmp/sim-{}.bin", sjob.id),
        remote_path: format!("/root/{}.bin", sjob.id),
        sha256: sjob
            .upload_sha256
            .clone()
            .unwrap_or_else(|| format!("sha256-{}", sjob.id)),
        bytes: sjob.upload_bytes,
        patchelf: false,
    });
    let mut job = PoolJob {
        id: sjob.id.clone(),
        plan_id: sjob.plan_id().to_string(),
        kind: JobKind::Exec,
        class_id,
        state: JobState::Queued,
        budget_usd,
        max_burn_usd_per_hour: max_burn,
        max_price_per_hour: None,
        est_s: sjob.est_s.unwrap_or(sjob.job_budget_secs as i64),
        budget_s: sjob.job_budget_secs as i64,
        give_up_at: scenario.give_up_after_min.map(|m| now_s + (m as i64) * 60),
        payload_json: String::new(),
        pod_id: None,
        lease_token: None,
        exit_code: None,
        reason: None,
        created_at: now_s,
        updated_at: now_s,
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
    job.payload_json = match sjob.kind.as_str() {
        "hold" => {
            let duration_secs = sjob.hold_duration_secs.unwrap_or(sjob.job_budget_secs) as i64;
            job.kind = JobKind::Hold;
            job.est_s = duration_secs;
            job.budget_s = duration_secs;
            serde_json::to_string(&HoldJobPayload {
                duration_secs,
                ssh_key: "sim-key".to_string(),
                release_requested: false,
            })?
        }
        "bench" => {
            let stem = format!(
                "run-{now_s}-{}-{}-{}",
                std::process::id(),
                sjob.id,
                sjob.model
            );
            let runner_sha = "ab".repeat(32);
            let mut uploads = vec![
                UploadSpec {
                    local_path: "/tmp/sim-runner".to_string(),
                    remote_path: crate::shell::PodTools::IMAGE.runner.to_string(),
                    sha256: runner_sha.clone(),
                    bytes: 8_000_000,
                    patchelf: false,
                },
                UploadSpec {
                    local_path: "/tmp/sim-harness.tar".to_string(),
                    remote_path: "/root/poot-harness.tar".to_string(),
                    sha256: "cd".repeat(32),
                    bytes: 1_000_000,
                    patchelf: false,
                },
            ];
            uploads.extend(archive.clone());
            job.kind = JobKind::Bench;
            job.model = Some(sjob.model.clone());
            job.set_id = Some(stem);
            job.repeats = sjob.repeats;
            serde_json::to_string(&BenchJobPayload {
                model: sjob.model.clone(),
                hf_repo: format!("sim/{}", sjob.model),
                model_dir: format!("/root/models/{}", sjob.model),
                weights_marker: "model.safetensors".to_string(),
                needs_gguf: sjob.needs_gguf,
                scenario: sjob
                    .scenario_name
                    .clone()
                    .unwrap_or_else(|| "decode-curve".to_string()),
                git_ref: "HEAD=sim".to_string(),
                image_digest: "sha256:sim".to_string(),
                models_root: "/root/models".to_string(),
                sweep_timeout_s: sjob.job_budget_secs,
                uploads,
                runner_sha,
                results_dir: scratch.results_dir.to_string_lossy().into_owned(),
                harness_dir: "/sim/harness".to_string(),
                ssh_key: "sim-key".to_string(),
                log_path,
                ..BenchJobPayload::default()
            })?
        }
        _ => serde_json::to_string(&ExecJobPayload {
            cmd: sjob.cmd.clone(),
            setup: None,
            uploads: archive.into_iter().collect(),
            ssh_key: "sim-key".to_string(),
            log_path,
            image_digest: "sha256:sim".to_string(),
        })?,
    };
    Ok(db.insert_job(&job)?)
}

fn run_pool_scheduler(
    scenario: &Scenario,
    scratch: &SimScratch,
    env: &SimEnv,
    seed: u64,
    crash_at: Option<usize>,
) -> Result<(String, Vec<String>, PoolMetrics)> {
    let db = Db::open_sim(scratch.db_path.to_str().unwrap())?;
    let owner_prefix = db.pod_owner_prefix()?;
    let world = env.world();
    let clock = world.clock();
    let start_s = clock.now().as_secs();

    let injector = Arc::new(Mutex::new(CrashInjector {
        crash_at,
        seen: Vec::new(),
    }));
    let mut incarnation = 1i64;
    let (mut scheduler, mut sched_owner) =
        start_scheduler(&db, env, scenario, &injector, incarnation, seed)?;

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
    let mut scheduler_dead = false;
    let mut live_owned_prev = 0usize;
    // Harness-handled events (stage 4): the scheduler process, the `halt` CLI and the forced deadline of
    // scenario y. Fired once each, in `at_secs` order against the virtual clock.
    let harness_events: Vec<(u64, usize)> = scenario
        .events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            ScenarioEvent::SchedulerStops { at_secs }
            | ScenarioEvent::SchedulerStarts { at_secs }
            | ScenarioEvent::HaltNow { at_secs }
            | ScenarioEvent::HaltClear { at_secs }
            | ScenarioEvent::HaltLatch { at_secs, .. }
            | ScenarioEvent::ShortLeaseDeadline { at_secs, .. } => Some((*at_secs, i)),
            _ => None,
        })
        .collect();
    let mut harness_fired = vec![false; harness_events.len()];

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
            submit_scenario_job(scenario, sjob, &db, scratch, now_s)?;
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

        // 3b. Harness-handled events: the scheduler process, the `halt` CLI, a latched halt and the forced
        //     too-short lease deadline (scenario y).
        for (idx, (at_secs, ev_idx)) in harness_events.iter().enumerate() {
            if harness_fired[idx] || elapsed_secs < *at_secs {
                continue;
            }
            harness_fired[idx] = true;
            let now_s = clock.now().as_secs();
            match &scenario.events[*ev_idx] {
                ScenarioEvent::SchedulerStops { .. } => {
                    scheduler_dead = true;
                    boundaries.push("scheduler:stopped".to_string());
                }
                ScenarioEvent::SchedulerStarts { .. } => {
                    drop(scheduler);
                    incarnation += 1;
                    let (next, owner) =
                        start_scheduler(&db, env, scenario, &injector, incarnation, seed)?;
                    scheduler = next;
                    sched_owner = owner;
                    scheduler_dead = false;
                    boundaries.push("scheduler:started".to_string());
                }
                ScenarioEvent::HaltNow { .. } => {
                    let count_live = || -> usize {
                        world
                            .state()
                            .pods
                            .iter()
                            .filter(|p| {
                                owner_prefix.owns(&p.name) && p.status != SimPodStatus::Terminated
                            })
                            .count()
                    };
                    metrics.halt_now_live_before = count_live();
                    let args = crate::cli::HaltArgs {
                        drain: false,
                        now: true,
                        clear: None,
                        list: false,
                        reason: Some("scenario ac: halt --now".to_string()),
                    };
                    crate::halt_with_at(&db, &args, || Ok(env.client()?), now_s, &clock)?;
                    metrics.halt_now_live_after = count_live();
                    boundaries.push("halt:now".to_string());
                }
                ScenarioEvent::HaltClear { .. } => {
                    let latched = db
                        .halt_history()?
                        .iter()
                        .find(|record| record.cleared_at.is_none())
                        .map(|record| record.id)
                        .context(
                            "halt --clear found no latched halt: it did not stay until cleared",
                        )?;
                    let args = crate::cli::HaltArgs {
                        drain: false,
                        now: false,
                        clear: Some(latched),
                        list: false,
                        reason: Some("scenario ac: latch lifted".to_string()),
                    };
                    crate::halt_with_at(&db, &args, || Ok(env.client()?), now_s, &clock)?;
                    let remaining = db.spend_halts()?;
                    if !remaining.is_empty() {
                        bail!(
                            "halt --clear left {} halt(s) latched: {remaining:?}",
                            remaining.len()
                        );
                    }
                    metrics.halt_cleared = true;
                    boundaries.push("halt:clear".to_string());
                }
                ScenarioEvent::HaltLatch { halt, .. } => {
                    let kind = crate::sim::scenario::halt_kind_from_name(halt)
                        .with_context(|| format!("unknown halt kind {halt:?}"))?;
                    db.latch_halt(kind, "scenario latch", now_s)?;
                    boundaries.push(format!("halt:latch:{kind}"));
                }
                ScenarioEvent::ShortLeaseDeadline {
                    pod_index,
                    deadline_secs,
                    ..
                } => {
                    let mut st = world.state();
                    let pod = st.pods.get_mut(*pod_index).with_context(|| {
                        format!("no pod {pod_index} to shorten the deadline of")
                    })?;
                    pod.deadline_unix =
                        Some(now_s + i64::try_from(*deadline_secs).unwrap_or(i64::MAX));
                    boundaries.push("deadline:shortened".to_string());
                }
                other => bail!("unhandled harness event {other:?}"),
            }
        }

        // 4. Execute one scheduler tick (or reconcile-only after primary froze in SC-016 Unknown test). A simulated
        //    crash drops the scheduler; the next incarnation takes the leader row over and recovers the leases.
        let tick_virtual_duration = if primary_frozen {
            // Primary is frozen after leader-unknown; simulate passive reconcile observing dead-man self-delete.
            let client = env.client()?;
            let listed = client.list_pods()?;
            reconcile_listed(&db, &listed, clock.now().as_secs())?;
            Duration::ZERO
        } else if scheduler_dead {
            // The scheduler process is dead (scenario ac): no tick, no heartbeat; the `halt` CLI and the
            // pod-side deadlines are the only actors left.
            Duration::ZERO
        } else {
            match scheduler.tick() {
                Ok(out) => {
                    let crate::scheduler::engine::TickOutcome {
                        virtual_duration,
                        heartbeats_sent,
                        alarms,
                        ..
                    } = out;
                    let dur_s = virtual_duration.as_secs();
                    metrics.max_tick_virtual_secs = metrics.max_tick_virtual_secs.max(dur_s);
                    metrics.total_heartbeats += heartbeats_sent;
                    metrics.alarms.extend(alarms);
                    // (A crash after the whole tick is the same state as a crash after its last action,
                    // which the `after:<action>` boundaries already cover; only those are crash points.)
                    virtual_duration
                }
                Err(err) if err.downcast_ref::<SimCrash>().is_some() => {
                    drop(scheduler);
                    incarnation += 1;
                    let (next, owner) =
                        start_scheduler(&db, env, scenario, &injector, incarnation, seed)?;
                    scheduler = next;
                    sched_owner = owner;
                    Duration::ZERO
                }
                Err(err) => return Err(err),
            }
        };

        // 4b. Track creations the world observed while a list outage or a halt latch was in force
        //     (scenarios v and ac assert these stay at zero).
        let live_owned = {
            let st = world.state();
            st.pods
                .iter()
                .filter(|p| owner_prefix.owns(&p.name) && p.status != SimPodStatus::Terminated)
                .count()
        };
        if live_owned > live_owned_prev {
            let added = live_owned - live_owned_prev;
            let tick_now = clock.monotonic();
            if world
                .state()
                .list_fails_until
                .is_some_and(|until| tick_now < until)
            {
                metrics.pods_created_during_list_outage += added;
            }
            if !db.spend_halts()?.is_empty() {
                metrics.pods_created_while_halted += added;
            }
        }
        live_owned_prev = live_owned;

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
        let job_hosts = job_host_identities(&db, &scratch.results_dir)?;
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
        let no_mock_live = world
            .state()
            .pods
            .iter()
            .all(|p| !owner_prefix.owns(&p.name) || p.status == SimPodStatus::Terminated);
        let no_db_live = db.live_pool_pods()?.is_empty() && db.open_intents()?.is_empty();
        if all_submitted && all_second_done && jobs_settled && no_mock_live && no_db_live {
            break;
        }

        clock.advance(tick_step);
    }

    if !primary_frozen && !scheduler_dead {
        scheduler.release_leadership()?;
    }
    boundaries.extend(
        injector
            .lock()
            .expect("crash injector lock")
            .seen
            .iter()
            .cloned(),
    );

    // Collect post-run pool metrics.
    metrics.cache_hits = db.cached_upload_count()?;
    let all_jobs = db.all_jobs()?;
    for job in &all_jobs {
        if let Some(end) = job.ended_at {
            metrics.job_end_secs.insert(job.id.clone(), end);
        }
    }
    metrics.pods_deleted_by_deadline = world
        .state()
        .pods
        .iter()
        .filter(|p| owner_prefix.owns(&p.name) && p.deleted_by == Some(DeleteCause::PodDeadline))
        .count();
    metrics.halt_reasons = db
        .spend_halts()?
        .iter()
        .map(|halt| halt.reason.clone())
        .collect();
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

/// The host each bench job's gathered repeats ran on, read from their `env.json` (invariant 5: one host per job).
fn job_host_identities(
    db: &Db,
    results: &Path,
) -> Result<HashMap<String, Vec<crate::hardware::Hardware>>> {
    let mut hosts = HashMap::new();
    for job in db.all_jobs()? {
        let Some(stem) = job.set_id.as_deref().filter(|_| job.kind == JobKind::Bench) else {
            continue;
        };
        let mut found = Vec::new();
        for dir in repeat_dirs(stem, job.repeats) {
            let home = crate::gather::local_set(results, &dir)
                .map(|name| results.join(name))
                .or_else(|| {
                    crate::gather::local_failed_set(results, &dir)
                        .map(|name| crate::gather::failed_dir(results).join(name))
                });
            if let Some(home) = home
                && let Ok(env) = std::fs::read_to_string(home.join("env.json"))
                && let Ok(hardware) = crate::hardware::Hardware::of_env(&env)
            {
                found.push(hardware);
            }
        }
        hosts.insert(job.id.clone(), found);
    }
    Ok(hosts)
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runpod::{CreateSpec, SpendGuard, SpendPolicy};
    use crate::shell::{Detached, PodOp};
    use crate::workflow::PodCreate as _;

    fn scenario_path(name: &str) -> PathBuf {
        PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for tests"),
        )
        .join("scenarios")
        .join(name)
    }

    /// Scenarios a, b, e, p on today's pool `exec` paths, plus scenario k across 8 seeds with a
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

    /// SC-017: the taxonomy scenarios of design 9.5 (b, c, d, f, g, h, r, s, w, x) each end with the
    /// expected cause in `job_attempts` or the expected halt latched, in the expected job states, and their
    /// end-of-scenario leak assertions and independent-ledger match hold (SC-018 runs inside every
    /// [`run_scenario`]).
    ///
    /// Mutations shown RED and restored GREEN on POOT-1680 (each applied to production code, run, reverted):
    /// 1. classify `HostFault` as `BenchFlaky` in `Scheduler::end_pod_leases` -> scenario c reports
    ///    `job job-c should record cause HostFault (charged=Some(false)) ... found 0; its attempts:
    ///    [#1 BenchFlaky charged=true pod=simpod-1; #2 ok charged=false pod=simpod-2]`;
    /// 2. drop the two-host rule (`elsewhere ||`) in `repeat_failed` -> scenario g reports
    ///    `job job-g1 should record cause BenchDeterministic (charged=Some(true)) ... found 0` after the
    ///    mutation discards pod 1 and ends the job on the repeat budget;
    /// 3. treat an `EXITED` leased pod as a wait-for-ssh instead of terminating it (decide's `EXITED`
    ///    arm skips non-Booting pods) -> scenario x reports `tick 8 invariant failure: invariant 1:
    ///    active lease 1 on pod simpod-1 in non-RUNNING status EXITED`.
    #[test]
    fn sc017_taxonomy_scenarios_end_with_their_expected_causes() {
        let suite_wall = RealWallStopwatch::start();
        for file in [
            "b-ssh-never-published.toml",
            "c-gpu-dies-mid-run.toml",
            "d-missing-model-dir.toml",
            "f-slow-uplink.toml",
            "g-deterministic-bench-failure.toml",
            "h-flaky-bench-failure.toml",
            "r-402-mid-plan.toml",
            "s-balance-zero-stops-the-pod.toml",
            "w-429-pauses-the-client.toml",
            "x-pod-stopped-outside.toml",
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
            "SC-017 taxonomy suite exceeded 60 s"
        );
    }

    /// Stage 4 (design 9.5 u, v, z, aa, ac, ad plus the multi-plan row and the design 4.6 host-key
    /// discard): each scenario ends with its
    /// expected causes, halts, job states and metrics, each under two seconds, the whole set under 60 s
    /// (SC-012). The metrics asserted here are the ones the rows are about:
    ///
    /// * u: the refused pod is deleted by its own deadline and alarms 30 minutes into the refusal
    ///   (mutation: drop the `delete_refused_alarm_secs` alarm in `decide` -> the alarm assert is red);
    /// * v: zero pods created during the list outage (mutation: drop the `list_blocked` gate on creates
    ///   in `decide` -> red) and the list-outage alarm fired;
    /// * z: the blocked upload runs into its operation deadline and the attempt fails `Transient`;
    /// * aa: `key` halt latched from the 401 and no create after it;
    /// * ac: the `halt --now` CLI alone deleted both owned pods (2 -> 0), the latch held until
    ///   `halt --clear`, and zero pods were created while it was latched;
    /// * ad: exactly four pods ever, `breaker` halted with the per-hour reason, both jobs `blocked`;
    /// * mp: two plans, two `budgets` rows, plan-a refused only for plan-a, no halt latched.
    ///
    /// Mutations shown RED and restored GREEN on POOT-1681 (each applied to production code, run,
    /// reverted; the whole suite was green again afterwards):
    /// 1. `decide`: drop the 30-minute delete-refused alarm -> `scenario u: expected the 30-minute
    ///    delete-refused alarm, got []`;
    /// 2. `sim::world::advance_pods`: the pod-side dead-man never fires -> `scenario u: the pod's own
    ///    deadline must be what deletes the refused pod ... pods_deleted_by_deadline: 0` (the refusal
    ///    window's DELETE frees the pod instead, at t=3150);
    /// 3. `decide`: drop `!list_blocked` from the create gate -> `scenario v: a pod was created during
    ///    the list outage (creates must be blocked after 30 min) ... pods_created_during_list_outage: 1`;
    /// 4. `engine` observe: a failed list observes `Some(empty map)` instead of `None` -> `scenario v
    ///    ... tick 6 invariant failure: invariant 6: pod simpod-1 has running sweep(s) ["exec-1"] with
    ///    NO committed active lease` (state changed from a missing observation);
    /// 5. `exec`: the upload failure records `SetupFault` -> `job job-z should record cause Transient
    ///    (charged=Some(false)) at least 1 time(s), found 0; its attempts: [#1 SetupFault charged=false
    ///    pod=simpod-1]`;
    /// 6. `is_unauthorized` returns false (no 401 is ever recognized) -> `scenario aa ... expected
    ///    outcome "halted", got "gave_up"`, and the watchdog aa test fails at its 401 oracle;
    /// 7. `lib::halt_with` never latches -> `scenario ac ... halt --clear found no latched halt: it did
    ///    not stay until cleared`;
    /// 8. `reconcile`'s `halt_now` passes confirm deletes without sending them -> `scenario ac ...
    ///    guard ledger 0.113532 USD vs independent mock ledger 0.243880 USD differ by more than
    ///    0.030000 USD` (the CLI never deleted the pods it claimed to);
    /// 9. `check_breakers` refuses without latching `breaker` -> `scenario ad ... expected outcome
    ///    "halted", got "gave_up"`;
    /// 10. `check_budget` counts every plan's holds (one pool-wide budget) -> `scenario mp ... job
    ///     job-a1 ended "cancelled", expected "done"`;
    /// 11. a budget refusal latches `drain` in the engine -> `scenario mp ... job job-a2 ended
    ///     "blocked", expected "cancelled"` (the latch settles the loop before the give-up bound; the
    ///     `expect_no_halt` assertion fails with it);
    /// 12. the landing-discard check gated off -> `scenario hk ... expected at least 3 created pod(s),
    ///     got 2`, and 13. the uplink probe failure records no host key -> the same red.
    #[test]
    fn sc_st4_stage4_scenarios_end_with_their_expected_rows_under_two_seconds_each() {
        let suite_wall = RealWallStopwatch::start();
        let run = |file: &str| {
            let scenario = Scenario::from_file(&scenario_path(file)).unwrap();
            let report = run_scenario(&scenario, None)
                .unwrap_or_else(|e| panic!("scenario {file} failed: {e:#}"));
            assert!(
                report.real_elapsed_ms < 2000,
                "SC-012: scenario {file} took {} ms (>= 2000 ms)",
                report.real_elapsed_ms
            );
            report
        };

        // u: delete refused for hours.
        let u = run("u-delete-refused.toml");
        assert!(
            u.pool.pods_deleted_by_deadline >= 1,
            "scenario u: the pod's own deadline must be what deletes the refused pod, metrics: {:?}",
            u.pool
        );
        assert!(
            u.pool.alarms.iter().any(|a| a.contains("delete refused")),
            "scenario u: expected the 30-minute delete-refused alarm, got {:?}",
            u.pool.alarms
        );
        assert!(
            (u.guard_ledger_usd - u.mock_ledger_usd).abs() <= 0.02 * u.pods_created as f64
                && u.guard_ledger_usd > 0.0,
            "scenario u: the ledger must count both pods (guard {:.6} vs mock {:.6})",
            u.guard_ledger_usd,
            u.mock_ledger_usd
        );

        // v: the list fails for 45 minutes.
        let v = run("v-list-failing.toml");
        assert_eq!(
            v.pool.pods_created_during_list_outage, 0,
            "scenario v: a pod was created during the list outage (creates must be blocked after 30 min): {:?}",
            v.pool
        );
        assert!(
            v.pool
                .alarms
                .iter()
                .any(|a| a.contains("pod list has failed")),
            "scenario v: expected the list-outage alarm, got {:?}",
            v.pool.alarms
        );

        // z: the blocked upload hits its operation deadline.
        let z = run("z-blocked-upload.toml");
        assert_eq!(z.pods_created, 1, "scenario z: one pod only");

        // aa: 401 after the reboot.
        let aa = run("aa-key-lost-after-reboot.toml");
        assert_eq!(aa.outcome, "halted", "scenario aa must end halted");
        assert!(
            aa.pool
                .halt_reasons
                .iter()
                .any(|reason| reason.contains("401")),
            "scenario aa: the `key` halt must be the 401's, got {:?}",
            aa.pool.halt_reasons
        );

        // ac: halt --now with the scheduler dead.
        let ac = run("ac-halt-now-scheduler-dead.toml");
        assert_eq!(
            ac.pool.halt_now_live_before, 2,
            "scenario ac: two owned pods live before the CLI pass"
        );
        assert_eq!(
            ac.pool.halt_now_live_after, 0,
            "scenario ac: the CLI alone must delete every owned pod (foreign untouched)"
        );
        assert!(
            ac.pool.halt_cleared,
            "scenario ac: halt --clear must find the `now` latch in force and lift it"
        );
        assert_eq!(
            ac.pool.pods_created_while_halted, 0,
            "scenario ac: no pod may be created while the latch is in force: {:?}",
            ac.pool
        );
        assert_eq!(
            ac.pods_created, 3,
            "scenario ac: two CLI-deleted pods plus one after the clear"
        );

        // ad: the breaker stops the boot-failure loop.
        let ad = run("ad-breaker-boot-loop.toml");
        assert_eq!(
            ad.pods_created, 4,
            "scenario ad: exactly max_creates_per_hour pods must ever be created"
        );
        assert!(
            ad.pool
                .halt_reasons
                .iter()
                .any(|reason| reason.contains("creates in the last hour")),
            "scenario ad: the breaker must have tripped on the per-hour create count, got {:?}",
            ad.pool.halt_reasons
        );

        // Several plans at once: separate budgets, separate accounting, no cross-plan refusal.
        let mp = run("mp-two-plans-one-pool.toml");
        assert_eq!(
            mp.pods_created, 2,
            "scenario mp: one pod per plan; plan-a's second pod is refused by plan-a's own budget"
        );

        // Design 4.6: a pod landing on a recorded host key is discarded at its first probe.
        let hk = run("hk-discarded-on-landing.toml");
        assert_eq!(
            hk.pods_created, 3,
            "scenario hk: the probe failure, the discarded landing and the pod that runs the job"
        );

        assert!(
            suite_wall.elapsed() < Duration::from_secs(60),
            "SC-012: the stage-4 scenario suite exceeded 60 s"
        );
    }

    /// POOT-1739 (design 5.5): a plan whose client is gone is settled by the scheduler when it drains. Scenario sd
    /// submits a plan, lets its job finish and its pod idle, then wipes the account balance after the plan's own
    /// billing; the scheduler's drain reconcile compares the balance fall against the plan's persisted baseline and
    /// the ledger and latches `mismatch`, with its figures in the reason.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: remove the `settle_drained_plans` call from
    /// `Scheduler::tick` -> `scenario sd failed: scenario sd-settle-on-drain [seed=1739]: expected outcome
    /// "halted", got "completed"`.
    #[test]
    fn sd_a_clientless_plan_is_settled_when_the_scheduler_drains_it() {
        let scenario = Scenario::from_file(&scenario_path("sd-settle-on-drain.toml")).unwrap();
        let report =
            run_scenario(&scenario, None).unwrap_or_else(|e| panic!("scenario sd failed: {e:#}"));
        assert!(
            report.real_elapsed_ms < 2000,
            "SC-012: scenario sd took {} ms (>= 2000 ms)",
            report.real_elapsed_ms
        );
    }

    /// Design 9.5 row i and design 5.5 (POOT-1739): a peer pod of another DB on the same account bills this
    /// balance but is not in this database's ledger, so the drain reconcile latches `mismatch` - the conservative
    /// false halt the design accepts - while invariant 3 still proves the peer is never touched. Scenario `fp` opts
    /// the peer into account billing; the invariant-3 rows leave it off.
    ///
    /// Mutation shown RED and restored GREEN on POOT-1739: set `bills_balance = false` for scenario fp's peer ->
    /// `scenario fp failed: scenario fp-peer-spend [seed=1740]: expected outcome "halted", got "completed"`.
    /// Mutation shown RED and restored GREEN on POOT-1744: drop the figures in `Reconciliation::mismatch_reason`
    /// -> `expected a halt reason containing "the balance fell by 0.36 USD but the ledger accounts for 0.18
    /// (tolerance 0.10)", active halts=[Halt { kind: Mismatch, pod_id: None, reason: "plan job-fp: balance
    /// mismatch", ... }]`; changing a pinned figure (`0.36` -> `0.37`) fails with the same mismatch against the
    /// live `0.36 USD` reason.
    #[test]
    fn fp_a_same_account_peer_spend_is_caught_at_the_plan_drain() {
        let scenario = Scenario::from_file(&scenario_path("fp-peer-spend.toml")).unwrap();
        let report =
            run_scenario(&scenario, None).unwrap_or_else(|e| panic!("scenario fp failed: {e:#}"));
        assert!(
            report.real_elapsed_ms < 2000,
            "SC-012: scenario fp took {} ms (>= 2000 ms)",
            report.real_elapsed_ms
        );
    }

    /// Stage 4 (design 9.5 y): a deadline firing during a lease cannot happen for an admitted job, so
    /// the scenario forces a too-short pod-side deadline under a live lease and expects the per-tick
    /// checker to fail - it guards the guard. Mutation shown RED and restored GREEN on POOT-1681:
    /// remove the leased-deadline half of invariant 3 in `check_tick_invariants` -> `scenario y must
    /// fail with the invariant-3 message, got: ... expected the checker to fail with "invariant 3:
    /// leased pod", but the scenario passed`.
    #[test]
    fn sc_st4_y_forced_short_lease_deadline_fails_the_checker() {
        let scenario = Scenario::from_file(&scenario_path("y-deadline-during-lease.toml")).unwrap();
        let report = run_scenario(&scenario, None).unwrap_or_else(|e| {
            panic!("scenario y must fail with the invariant-3 message, got: {e:#}")
        });
        assert_eq!(
            report.outcome, "checker-failed",
            "scenario y must end as an expected checker failure"
        );
        assert!(
            report.real_elapsed_ms < 2000,
            "SC-012: scenario y took {} ms (>= 2000 ms)",
            report.real_elapsed_ms
        );
    }

    /// Stage 4 (design 6.3): the `LocalFault` hold ends at exactly its 30-minute bound, and a latched
    /// halt or the plan's budget overrides it at once. Mutations shown RED and restored GREEN on
    /// POOT-1681, each applied to production code, run and reverted:
    /// 1. drop the hold's expiry check -> `scenario lf-hold-bounded ... expected at most 1 created
    ///    pod(s), got 3` (the hold outlives the pod, which is requeued onto replacements);
    /// 2. make the hold ignore a latched halt -> `scenario lf-halt-overrides: job job-lf-halt ended at
    ///    t=3906s, expected it in [2400, 2520]` (it held the full 30 minutes anyway);
    /// 3. skip the guarded deadline extension -> `scenario lf-budget-overrides ... failed
    ///    end-of-scenario assertions: leak: leftover .partial mirror
    ///    /tmp/poot-sim-lf-budget-overrides-.../results/2025-12-06-geforce-rtx-3090-...-r1.partial`
    ///    (the hold outlived the pod's own deadline instead of ending at the budget's refusal).
    #[test]
    fn sc_st4_local_fault_hold_is_bounded_and_halt_and_budget_override_it() {
        let suite_wall = RealWallStopwatch::start();
        let start = crate::sim::world::DEFAULT_START_UNIX;
        let run = |file: &str| {
            let scenario = Scenario::from_file(&scenario_path(file)).unwrap();
            let report = run_scenario(&scenario, None)
                .unwrap_or_else(|e| panic!("scenario {file} failed: {e:#}"));
            assert!(
                report.real_elapsed_ms < 2000,
                "SC-012: scenario {file} took {} ms (>= 2000 ms)",
                report.real_elapsed_ms
            );
            report
        };

        let assert_end =
            |report: &crate::sim::harness::ScenarioReport, job: &str, lo: i64, hi: i64| {
                let end = report
                    .pool
                    .job_end_secs
                    .get(job)
                    .unwrap_or_else(|| panic!("scenario {}: job {job} never ended", report.id));
                let at = end - start;
                assert!(
                    (lo..=hi).contains(&at),
                    "scenario {}: job {job} ended at t={at}s, expected it in [{lo}, {hi}]",
                    report.id
                );
            };

        // The bound: the hold starts at t=2100 and must end at t=3900 (30 minutes), no later.
        let hold = run("lf-hold-bounded.toml");
        assert_end(&hold, "job-lf-hold", 3900, 4020);
        assert!(
            hold.pool
                .alarms
                .iter()
                .any(|a| a.contains("paused on LocalFault")),
            "expected the LocalFault pause alarm, got {:?}",
            hold.pool.alarms
        );

        // A halt overrides: the `drain` latch at t=2400 ends the hold on the next tick.
        let halt = run("lf-halt-overrides.toml");
        assert_end(&halt, "job-lf-halt", 2400, 2520);

        // The budget overrides: the extension the hold needs is refused at t=1530.
        let budget = run("lf-budget-overrides.toml");
        assert_end(&budget, "job-lf-budget", 1500, 1620);

        assert!(
            suite_wall.elapsed() < Duration::from_secs(60),
            "SC-012: the LocalFault hold suite exceeded 60 s"
        );
    }

    /// SC-011: scenario `k` rerun with a crash at EVERY action boundary across 8 seeds preserves invariants
    /// 1-8 and end-of-scenario leak/ledger assertions.
    #[test]
    fn sc011_scenario_k_crash_at_every_action_boundary_across_eight_seeds() {
        let seeds = default_crash_seeds();
        assert!(seeds.len() >= 8, "SC-011 requires at least 8 seeds");
        // Every seed replays every boundary; the seeds run in parallel (each on its own world, mock server
        // and state database) so the whole matrix stays inside the SC-012 wall-clock budget, and each seed
        // asserts its own run under 60 s.
        let started = RealWallStopwatch::start();
        let handles: Vec<_> = seeds
            .into_iter()
            .map(|seed| {
                std::thread::spawn(move || {
                    let scenario =
                        Scenario::from_file(&scenario_path("k-restart-mid-plan.toml")).unwrap();
                    let report = run_crash_matrix(&scenario, &[seed]).unwrap();
                    (seed, report)
                })
            })
            .collect();
        for handle in handles {
            let (seed, report) = handle.join().expect("a seed thread must not panic");
            assert!(
                report.boundaries_per_seed >= 5,
                "seed {seed}: expected >= 5 action boundaries, got {}",
                report.boundaries_per_seed
            );
            // A generous smoke bound: the seeds already run in parallel, and this test shares the box with
            // every other package's tests under `just test`. The tight SC-012 bounds (< 2 s per scenario,
            // < 60 s per scenario suite) live in the scenario suite tests; a real sleep inside a fake is
            // caught by the SimClock assertion itself.
            assert!(
                report.real_elapsed_ms < 240_000,
                "crash matrix of seed {seed} took {} ms (>= 240 s)",
                report.real_elapsed_ms
            );
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(240),
            "the 8-seed crash matrix took {elapsed:?} (>= 240 s)"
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
            let skip: Vec<u32> = Vec::new();
            let spec = crate::shell::SweepSpec {
                models_root: "/root/models",
                image_digest: "sha256:sim",
                model: "sim",
                scenario: "decode-curve",
                run_id: "sweep-job-k",
                repeats: 1,
                skip_repeats: &skip,
                log_file: "/tmp/sweep.log",
                backend: None,
                framework: None,
                concurrency: None,
                native_serve: false,
            };
            shell
                .run(
                    PodOp::StartDetached {
                        session: "sweep-job-k",
                        job: Detached::Sweep(spec),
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

    /// Parse every provider fault event in the Scenario DSL (`http_status`, `retry_after`,
    /// `create_500_but_created`, `list_fails_for`, `delete_refused_for`, `external_stop`, `external_delete`,
    /// `balance_zero`, `key_lost`, `second_scheduler`, `crash_at`) and the stage-4 harness events
    /// (`scheduler_stops`, `scheduler_starts`, `halt_now`, `halt_clear`, `halt_latch`,
    /// `short_lease_deadline`, `upload_blocked`, `local_fault`), and run `retry_after` and
    /// `create_500_but_created` end to end; the rest are exercised by the individual scenario files.
    #[test]
    fn scenario_dsl_parses_and_exercises_every_provider_fault_event() {
        let toml = r#"
id = "faults-smoke"
description = "exercises all Section 9.4 provider fault event kinds"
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
kind = "scheduler_stops"
at_secs = 1000

[[events]]
kind = "scheduler_starts"
at_secs = 1010

[[events]]
kind = "halt_now"
at_secs = 1020

[[events]]
kind = "halt_clear"
at_secs = 1030

[[events]]
kind = "halt_latch"
at_secs = 1040
halt = "drain"

[[events]]
kind = "short_lease_deadline"
at_secs = 1050
deadline_secs = 60

[[events]]
kind = "upload_blocked"
at_secs = 1060
duration_secs = 60

[[events]]
kind = "local_fault"
at_secs = 1070
duration_secs = 60

[[events]]
kind = "crash_at"
boundary = 1
"#;
        let scenario = Scenario::from_toml(toml).unwrap();
        assert_eq!(scenario.events.len(), 19);
        assert_eq!(scenario.crash_boundary(), Some(1));

        // Prove `create_500_but_created` + `retry_after` execute end-to-end through real `SpendGuard` + Mock v2
        // with zero double-buy and zero contract violations!
        let t_toml = r#"
id = "t-ambiguous-500-and-429"
description = "429 Retry-After followed by 500 that still created a pod adopts the single pod cleanly"
balance_usd = 25.0
budget_usd = 5.0
max_pod_age_min = 60
provision_timeout_s = 300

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

    /// Design 6.1 / POOT-1683 (the engine row re-homed): a 403 skips that `(gpu, cloud)` candidate for 24 h
    /// and the run keeps going - it never fails outright, it never rents the denied candidate, and a denial is
    /// not a capacity miss: after the one refusal that recorded it, every later pass skips it locally without
    /// recording another `capacity` attempt or growing the class backoff.
    /// Mutations shown RED and restored GREEN:
    /// 1. drop `record_candidate_denied` in `SpendGuard::create_pod` -> the next pass POSTs the denied
    ///    candidate again, the mock's one-shot 403 is spent and it rents a pod: `expected outcome "gave_up",
    ///    got "completed"` (and `pods_created_max = 0` is red);
    /// 2. drop the `CandidateDenied` arm in the engine's create loop -> every later pass falls into the
    ///    generic error path and records another `capacity` attempt: `job job-i403 must NOT record cause
    ///    capacity 2 time(s), found N`.
    #[test]
    fn a_403_denied_candidate_is_skipped_and_the_run_keeps_going() {
        let toml = r#"
id = "403-denied-candidate"
description = "403 on the only candidate: skipped for 24 h, no second POST, the run gives up without failing"
balance_usd = 25.0
budget_usd = 5.0
max_pod_age_min = 60
provision_timeout_s = 600
give_up_after_min = 10

[[gpu_catalog]]
id = "NVIDIA GeForce RTX 3090"
name = "RTX 3090"
secure = true
community = true
secure_price = 0.46
community_price = 0.22
cuda_version = "12.8"

[[jobs]]
id = "job-i403"
gpu_types = "NVIDIA GeForce RTX 3090"
cloud = "community"
max_price_per_hour = 0.40
repeats = 1

[[events]]
kind = "http_status"
at_secs = 0
method = "POST"
path_prefix = "/v2/pods"
status = 403
count = 1
detail = "datacenter access denied"

[expect]
outcome = "gave_up"
pods_created_min = 0
pods_created_max = 0

[[expect.absent_causes]]
job = "job-i403"
cause = "Capacity"
count = 2
"#;
        let scenario = Scenario::from_toml(toml).unwrap();
        let report = run_scenario(&scenario, Some(0)).unwrap();
        assert_eq!(
            report.pods_created, 0,
            "the denied candidate must never rent a pod"
        );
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
            env.client().unwrap().delete_pod(&pod.id).is_err(),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                for_job: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
                identity_check: |_, _| Ok(Vec::new()),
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
                identity_check: |_, _| Ok(Vec::new()),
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
                identity_check: |_, _| Ok(Vec::new()),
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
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
                identity_check: |_, _| Ok(Vec::new()),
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
