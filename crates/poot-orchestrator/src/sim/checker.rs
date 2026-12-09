//! Per-tick invariant checker (invariants 1-8 of design Section 3) and end-of-scenario leak/ledger
//! assertions (design 9.4).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

use crate::clock::{Clock, Timestamp};
use crate::db::{Db, PodOwnerPrefix};
use crate::hardware::Hardware;

use super::world::{DeleteCause, SimPodStatus, SimWorld};

/// Active lease tracked by the scheduler / action-boundary runner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveLease {
    pub(crate) token: u64,
    pub(crate) pod_id: String,
    pub(crate) job_id: String,
    pub(crate) granted_at: Timestamp,
    pub(crate) job_budget_secs: u64,
}

/// Snapshot observed after one scheduler / harness tick.
pub(crate) struct TickSnapshot<'a> {
    pub(crate) tick_virtual_duration: Duration,
    pub(crate) max_tick_virtual_duration: Duration,
    pub(crate) active_leases: &'a [ActiveLease],
    pub(crate) job_hosts: &'a HashMap<String, Vec<Hardware>>,
    pub(crate) plan_budget_usd: f64,
    pub(crate) plan_id: &'a str,
    pub(crate) max_pod_age_secs: i64,
    pub(crate) owner: &'a PodOwnerPrefix,
    /// When true (action-boundary loop), every running detached sweep on a live owned pod must have a
    /// matching committed active lease (invariant 6 / SC-011).
    pub(crate) require_lease_for_running_sweeps: bool,
}

/// One or more invariant violations detected by [`check_tick_invariants`] or [`check_end_of_scenario`].
#[derive(Debug, Clone, thiserror::Error)]
#[error("{}", self.violations.join("\n  - "))]
pub(crate) struct InvariantFailure {
    pub(crate) violations: Vec<String>,
}

/// Check invariants 1 through 8 of design Section 3 plus OpenAPI contract conformance on one tick.
pub(crate) fn check_tick_invariants(
    db: &Db,
    world: &SimWorld,
    snap: &TickSnapshot<'_>,
) -> Result<(), InvariantFailure> {
    world.sync();
    let mut violations = Vec::new();
    let now = world.clock().now();
    let tick = world.clock().monotonic();
    let st = world.state();

    // Contract conformance (SC-010).
    for cv in &st.contract_violations {
        violations.push(format!("contract: {cv}"));
    }

    // Invariant 1: at most one active lease per pod, and no lease on a terminated/non-running pod.
    let mut leased_pods: HashMap<&str, u64> = HashMap::new();
    for lease in snap.active_leases {
        if let Some(prev_token) = leased_pods.insert(lease.pod_id.as_str(), lease.token) {
            violations.push(format!(
                "invariant 1: pod {} has multiple active leases (tokens {prev_token} and {})",
                lease.pod_id, lease.token
            ));
        }
        match st.pods.iter().find(|p| p.id == lease.pod_id) {
            None => {
                violations.push(format!(
                    "invariant 1: active lease {} references unknown pod {}",
                    lease.token, lease.pod_id
                ));
            }
            Some(pod) if !matches!(pod.status, SimPodStatus::Running) => {
                violations.push(format!(
                    "invariant 1: active lease {} on pod {} in non-RUNNING status {}",
                    lease.token,
                    lease.pod_id,
                    pod.status.as_str()
                ));
            }
            Some(_) => {}
        }
    }

    // Invariant 2: every create request sent to mock carries `<owner>i<id>` with a committed create_intent,
    // and every live owned pod in the mock is either in DB ledger/pods or resolves an open intent.
    let open_intents = db.open_intents().unwrap_or_default();
    let open_intent_names: HashSet<String> = open_intents
        .iter()
        .map(|i| snap.owner.intent_name(i.id))
        .collect();
    let live_ledger_pods = db.spend_live_pods().unwrap_or_default();
    let all_holds = db.spend_holds(None, None).unwrap_or_default();
    let known_ledger_ids: HashSet<&str> = all_holds.iter().map(|h| h.pod_id.as_str()).collect();

    let mut seen_create_names: HashSet<&str> = HashSet::new();
    for body in &st.create_bodies {
        let name = body.get("name").and_then(|v| v.as_str()).unwrap_or("");
        if !snap.owner.owns(name) {
            violations.push(format!(
                "invariant 2: create request pod name {name:?} does not start with owner prefix"
            ));
        }
        if !seen_create_names.insert(name) {
            violations.push(format!(
                "invariant 2: duplicate create request pod name {name:?}"
            ));
        }
    }
    for pod in &st.pods {
        if !snap.owner.owns(&pod.name) || !pod.is_live_for_list(tick) {
            continue;
        }
        let in_ledger = known_ledger_ids.contains(pod.id.as_str());
        let in_open_intent = open_intent_names.contains(&pod.name);
        let in_pods_table = db.pod_record(&pod.id).ok().flatten().is_some();
        if !in_ledger && !in_open_intent && !in_pods_table {
            violations.push(format!(
                "invariant 2: live owned pod {} ({}) has no DB pod/ledger row and no open create intent",
                pod.id, pod.name
            ));
        }
    }

    // Invariant 3: no foreign pod was touched; every leased pod's deadline covers its job budget (up to max_age).
    for pod in &st.pods {
        if !snap.owner.owns(&pod.name) && pod.delete_requests > 0 {
            violations.push(format!(
                "invariant 3: foreign pod {} ({}) received {} DELETE request(s)",
                pod.id, pod.name, pod.delete_requests
            ));
        }
    }
    for lease in snap.active_leases {
        if let Some(pod) = st.pods.iter().find(|p| p.id == lease.pod_id) {
            let max_age_cap = pod.created_at.as_secs() + snap.max_pod_age_secs;
            let wanted =
                (lease.granted_at.as_secs() + lease.job_budget_secs as i64).min(max_age_cap);
            match pod.effective_deadline_unix() {
                Some(dl) if dl < wanted => {
                    violations.push(format!(
                        "invariant 3: leased pod {} deadline {dl} is earlier than lease coverage {wanted}",
                        pod.id
                    ));
                }
                None => {
                    violations.push(format!(
                        "invariant 3/7: leased pod {} has no pod-side deadline",
                        pod.id
                    ));
                }
                _ => {}
            }
        }
    }

    // Invariant 4: plan accrued spend + remaining liability does not exceed plan budget.
    if !snap.plan_id.is_empty() {
        let plan_holds = db.spend_holds(Some(snap.plan_id), None).unwrap_or_default();
        let mut plan_committed = 0.0_f64;
        for h in &plan_holds {
            plan_committed += h.accrued(now.as_secs());
            if h.held_until.is_none() && h.deleted_at.is_none() {
                plan_committed += h.remaining_commitment(now.as_secs());
            }
        }
        for intent in &open_intents {
            if intent.plan_id == snap.plan_id {
                plan_committed += intent.liability();
            }
        }
        if plan_committed > snap.plan_budget_usd + 1e-4 {
            violations.push(format!(
                "invariant 4: plan {} committed spend {:.4} USD exceeds plan budget {:.4} USD",
                snap.plan_id, plan_committed, snap.plan_budget_usd
            ));
        }
    }
    // Also check every pool job's plan budget (multi-job pool scenarios).
    for job in db.all_jobs().unwrap_or_default() {
        let plan_holds = db.spend_holds(Some(&job.plan_id), None).unwrap_or_default();
        let mut committed = 0.0_f64;
        for h in &plan_holds {
            committed += h.accrued(now.as_secs());
            if h.held_until.is_none() && h.deleted_at.is_none() {
                committed += h.remaining_commitment(now.as_secs());
            }
        }
        for intent in &open_intents {
            if intent.plan_id == job.plan_id {
                committed += intent.liability();
            }
        }
        if committed > job.budget_usd + 1e-4 {
            violations.push(format!(
                "invariant 4: pool job {} plan {} committed spend {:.4} USD exceeds budget {:.4} USD",
                job.id, job.plan_id, committed, job.budget_usd
            ));
        }
    }

    // Invariant 5: all repeats of a single job share one host identity (GPU name, driver, CPU).
    for (job_id, hosts) in snap.job_hosts {
        if let Some(first) = hosts.first()
            && let Some(other) = hosts.iter().find(|h| *h != first)
        {
            violations.push(format!(
                "invariant 5: job {job_id} mixed repeats from two hosts: {first} vs {other}"
            ));
        }
    }

    // Invariant 6: commit-before-act: every running detached sweep on a live owned pod must be backed by a
    // committed active lease, and a pod must never run two concurrent active sweeps. A pod already
    // `TERMINATING` (its lease deliberately revoked, its DELETE in flight or refused, no new lease able
    // to reach it) keeps the sessions it was left with until the delete lands: that is not an unleased
    // sweep of the kind SC-011 catches.
    if snap.require_lease_for_running_sweeps {
        let live_pool = db.live_pool_pods().unwrap_or_default();
        let terminating: HashSet<&str> = live_pool
            .iter()
            .filter(|p| p.state == crate::db::PoolPodState::Terminating)
            .map(|p| p.id.as_str())
            .collect();
        for pod in &st.pods {
            if !snap.owner.owns(&pod.name) || pod.status == SimPodStatus::Terminated {
                continue;
            }
            if terminating.contains(pod.id.as_str()) {
                continue;
            }
            let running_sessions: Vec<&String> = pod
                .sessions
                .iter()
                .filter(|(_, s)| !s.stopped && tick < s.finishes_at)
                .map(|(name, _)| name)
                .collect();
            if running_sessions.len() > 1 {
                violations.push(format!(
                    "invariant 1/6: pod {} has {} concurrent running sweeps ({running_sessions:?})",
                    pod.id,
                    running_sessions.len()
                ));
            }
            if !running_sessions.is_empty() && !leased_pods.contains_key(pod.id.as_str()) {
                violations.push(format!(
                    "invariant 6: pod {} has running sweep(s) {running_sessions:?} with NO committed active lease",
                    pod.id
                ));
            }
        }
    }

    // Invariant 7: every live owned pod has a pod-side deadline <= created_at + max_age,
    // and every live ledger pod has expires_at <= created_at + max_age.
    for lpod in &live_ledger_pods {
        let cap = lpod.created_at + snap.max_pod_age_secs;
        if lpod.expires_at > cap {
            violations.push(format!(
                "invariant 7: live ledger pod {} expires_at {} exceeds created_at + max_age ({cap})",
                lpod.pod_id, lpod.expires_at
            ));
        }
    }
    for spod in &st.pods {
        if !snap.owner.owns(&spod.name) || spod.status == SimPodStatus::Terminated {
            continue;
        }
        let cap = spod.created_at.as_secs() + snap.max_pod_age_secs;
        match spod.effective_deadline_unix() {
            None => {
                violations.push(format!(
                    "invariant 7: live owned pod {} ({}) has no pod-side deadline",
                    spod.id, spod.name
                ));
            }
            Some(dl) if dl > cap => {
                violations.push(format!(
                    "invariant 7: live owned pod {} deadline {dl} exceeds created_at + max_age ({cap})",
                    spod.id
                ));
            }
            Some(_) => {}
        }
    }

    // Invariant 7 & SC-014: per-state pod-side deadlines on pool pods (BOOTING <= boot + 5 min; IDLE <= now +
    // idle_ttl + 5 min; LEASED >= min(granted + budget, max_age); every state <= created + max_age).
    let classes = db.gpu_classes().unwrap_or_default();
    for ppod in db.live_pool_pods().unwrap_or_default() {
        let Some(spod) = st.pods.iter().find(|p| p.id == ppod.id) else {
            continue;
        };
        if spod.status == SimPodStatus::Terminated {
            continue;
        }
        let Some(dl) = spod.effective_deadline_unix() else {
            continue;
        };
        let idle_ttl = classes
            .get(&ppod.class_id)
            .map_or(crate::scheduler::DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
        let boot_dl_secs = classes
            .get(&ppod.class_id)
            .map_or(1200, |c| c.boot_deadline_secs)
            .clamp(
                crate::scheduler::decide::MIN_BOOT_DEADLINE_SECS,
                crate::scheduler::decide::MAX_BOOT_DEADLINE_SECS,
            );
        match ppod.state {
            crate::db::PoolPodState::Booting => {
                let cap = (ppod.created_at + boot_dl_secs + 5 * 60).min(ppod.max_age_at);
                if dl > cap {
                    violations.push(format!(
                        "invariant 7 (SC-014): BOOTING pool pod {} deadline {dl} exceeds boot cap {cap}",
                        ppod.id
                    ));
                }
            }
            crate::db::PoolPodState::Idle => {
                let cap_from_now = (now.as_secs() + idle_ttl + 5 * 60).min(ppod.max_age_at);
                let cap_from_idle = (ppod.idle_since.unwrap_or(now.as_secs()) + idle_ttl + 5 * 60)
                    .min(ppod.max_age_at);
                let cap = cap_from_now.min(cap_from_idle);
                if dl > cap {
                    violations.push(format!(
                        "invariant 7 (SC-014): IDLE pool pod {} deadline {dl} exceeds idle cap {cap}",
                        ppod.id
                    ));
                }
            }
            crate::db::PoolPodState::Leased
            | crate::db::PoolPodState::Terminating
            | crate::db::PoolPodState::Terminated => {}
        }
    }

    // Invariant 8: virtual duration of every tick is bounded (<= 60 s).
    if snap.tick_virtual_duration > snap.max_tick_virtual_duration {
        violations.push(format!(
            "invariant 8: tick virtual duration {:?} exceeded bound {:?}",
            snap.tick_virtual_duration, snap.max_tick_virtual_duration
        ));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(InvariantFailure { violations })
    }
}

/// End-of-scenario leak and independent-ledger assertions (design 9.4).
pub(crate) fn check_end_of_scenario(
    db: &Db,
    world: &SimWorld,
    results_dir: &Path,
    owner: &PodOwnerPrefix,
    active_leases: &[ActiveLease],
    allow_open_intents: bool,
) -> Result<(), InvariantFailure> {
    world.sync();
    let mut violations = Vec::new();
    let now = world.clock().now();
    let tick = world.clock().monotonic();
    let st = world.state();

    for cv in &st.contract_violations {
        violations.push(format!("contract: {cv}"));
    }

    // 1. Mock lists no pod with this DB's prefix.
    for pod in &st.pods {
        if owner.owns(&pod.name) && pod.is_live_for_list(tick) {
            violations.push(format!(
                "leak: mock still lists owned pod {} ({}) in status {}",
                pod.id,
                pod.name,
                pod.status.as_str()
            ));
        }
    }

    // 2. Every created owned pod was terminated and received at most one DELETE request
    //    (and exactly one when deleted via API; no double delete, no live leak).
    let owned_pods: Vec<_> = st.pods.iter().filter(|p| owner.owns(&p.name)).collect();
    for pod in &owned_pods {
        if pod.status != SimPodStatus::Terminated {
            violations.push(format!(
                "leak: owned pod {} ended in non-TERMINATED status {}",
                pod.id,
                pod.status.as_str()
            ));
        }
        if pod.delete_requests > 1 {
            violations.push(format!(
                "leak: owned pod {} received {} DELETE requests (expected <= 1)",
                pod.id, pod.delete_requests
            ));
        } else if pod.deleted_by == Some(DeleteCause::ApiDelete) && pod.delete_requests != 1 {
            violations.push(format!(
                "leak: owned pod {} deleted via API with {} DELETE requests (expected 1)",
                pod.id, pod.delete_requests
            ));
        }
    }

    // 3. No open create intent remains.
    if !allow_open_intents {
        let open = db.open_intents().unwrap_or_default();
        if !open.is_empty() {
            violations.push(format!(
                "leak: {} open create intent(s) remain at end of scenario",
                open.len()
            ));
        }
    }

    // 4. No active lease remains (neither in caller snapshot nor in DB `leases` table).
    if !active_leases.is_empty() {
        violations.push(format!(
            "leak: {} active lease(s) remain at end of scenario",
            active_leases.len()
        ));
    }
    let db_leases = db.active_leases().unwrap_or_default();
    if !db_leases.is_empty() {
        violations.push(format!(
            "leak: {} active DB lease(s) remain at end of scenario",
            db_leases.len()
        ));
    }

    // 5. No `.partial` mirror remains in results_dir.
    if let Ok(entries) = std::fs::read_dir(results_dir) {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().ends_with(".partial") {
                violations.push(format!(
                    "leak: leftover .partial mirror {}",
                    entry.path().display()
                ));
            }
        }
    }

    // 6. Guard's ledger equals mock's independent ledger within $0.01 per created pod (design 9.4).
    let guard_ledger: f64 = db
        .spend_holds(None, None)
        .unwrap_or_default()
        .iter()
        .map(|h| h.accrued(now.as_secs()))
        .sum();
    let mock_ledger: f64 = owned_pods
        .iter()
        .map(|p| p.compute_billed_usd + p.disk_billed_usd)
        .sum();
    let tolerance = 0.01 * (owned_pods.len().max(1) as f64);
    let diff = (guard_ledger - mock_ledger).abs();
    if diff > tolerance {
        violations.push(format!(
            "ledger mismatch: guard={guard_ledger:.4} USD vs mock_independent={mock_ledger:.4} USD \
             (diff={diff:.4} > tolerance={tolerance:.4} across {} pod(s))",
            owned_pods.len()
        ));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(InvariantFailure { violations })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::runpod::{CloudType, CreateSpec, SpendGuard, SpendLimits, SpendPolicy};
    use crate::sim::mock_v2::SimEnv;
    use crate::workflow::PodCreate;

    fn empty_snap<'a>(
        owner: &'a PodOwnerPrefix,
        leases: &'a [ActiveLease],
        job_hosts: &'a HashMap<String, Vec<Hardware>>,
    ) -> TickSnapshot<'a> {
        TickSnapshot {
            tick_virtual_duration: Duration::ZERO,
            max_tick_virtual_duration: Duration::from_secs(60),
            active_leases: leases,
            job_hosts,
            plan_budget_usd: 10.0,
            plan_id: "plan-1",
            max_pod_age_secs: 3600,
            owner,
            require_lease_for_running_sweeps: true,
        }
    }

    #[test]
    fn end_of_scenario_rejects_duplicate_delete_on_live_and_ghost_pods() {
        let dir =
            std::env::temp_dir().join(format!("poot-checker-double-del-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Case 1: duplicate DELETE on a live pod (first returns 204, second returns 404).
        let world = SimWorld::new(1, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let clock = world.clock();
        let cg = clock.clone();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 10.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || cg.now().as_secs(),
        );
        let mut pod_env = HashMap::new();
        pod_env.insert(
            "POOT_MAX_AGE_UNIX".to_string(),
            (clock.now().as_secs() + 3600).to_string(),
        );
        let pod = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-live",
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 40,
                ports: &["22/tcp"],
                env: &pod_env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap();
        env.client().unwrap().delete_pod(&pod.id).unwrap();
        db.pod_confirmed_deleted(&pod.id, clock.now().as_secs())
            .unwrap();
        assert!(
            check_end_of_scenario(&db, &world, &dir, &owner, &[], false).is_ok(),
            "single DELETE must pass check_end_of_scenario"
        );
        // Send a duplicate DELETE directly over HTTP (returns 404, increments delete_requests to 2).
        env.client().unwrap().delete_pod(&pod.id).unwrap();
        let err = check_end_of_scenario(&db, &world, &dir, &owner, &[], false)
            .expect_err("duplicate DELETE on live pod must fail check_end_of_scenario");
        assert!(
            err.to_string().contains("2 DELETE requests"),
            "unexpected error: {err}"
        );

        // Case 2: duplicate DELETE on a ghost pod (both return 404).
        let world2 = SimWorld::new(2, 20.0);
        world2.state().default_profile.ghost_after_reads = Some(1);
        let env2 = SimEnv::start(Arc::clone(&world2)).unwrap();
        let db2 = Db::open(":memory:").unwrap();
        let owner2 = db2.pod_owner_prefix().unwrap();
        let clock2 = world2.clock();
        let cg2 = clock2.clone();
        let guard2 = SpendGuard::new(
            env2.client().unwrap(),
            &db2,
            SpendPolicy {
                budget_usd: 10.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || cg2.now().as_secs(),
        );
        let ghost = guard2
            .create_pod(&CreateSpec {
                owner: &owner2,
                run_id: "run-ghost",
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 40,
                ports: &["22/tcp"],
                env: &pod_env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap();
        // Trigger ghost transition via get_pod -> 404.
        assert!(env2.client().unwrap().get_pod(&ghost.id).is_err());
        env2.client().unwrap().delete_pod(&ghost.id).unwrap();
        db2.pod_confirmed_deleted(&ghost.id, clock2.now().as_secs())
            .unwrap();
        assert!(
            check_end_of_scenario(&db2, &world2, &dir, &owner2, &[], false).is_ok(),
            "single DELETE on ghost pod must pass check_end_of_scenario"
        );
        // Second DELETE on ghost pod -> fails check_end_of_scenario.
        env2.client().unwrap().delete_pod(&ghost.id).unwrap();
        let err2 = check_end_of_scenario(&db2, &world2, &dir, &owner2, &[], false)
            .expect_err("duplicate DELETE on ghost pod must fail check_end_of_scenario");
        assert!(
            err2.to_string().contains("2 DELETE requests"),
            "unexpected error: {err2}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tick_invariant_7_rejects_live_owned_pod_without_deadline_or_past_max_age() {
        let world = SimWorld::new(3, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let clock = world.clock();
        let cg = clock.clone();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            &db,
            SpendPolicy {
                budget_usd: 10.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || cg.now().as_secs(),
        );
        // Create a live owned pod with NO POOT_DEADLINE_UNIX and NO POOT_MAX_AGE_UNIX.
        let empty = HashMap::new();
        let pod = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "plan-1",
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 40,
                ports: &["22/tcp"],
                env: &empty,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap();
        let hosts = HashMap::new();
        let snap = empty_snap(&owner, &[], &hosts);
        let err = check_tick_invariants(&db, &world, &snap)
            .expect_err("live owned pod without deadline must fail invariant 7");
        assert!(
            err.to_string().contains("invariant 7")
                && err.to_string().contains("no pod-side deadline"),
            "unexpected error: {err}"
        );

        // Set a deadline beyond created_at + max_age -> still fails invariant 7.
        {
            let mut st = world.state();
            let p = st.pods.iter_mut().find(|p| p.id == pod.id).unwrap();
            p.deadline_unix = Some(p.created_at.as_secs() + 7200);
        }
        let err2 = check_tick_invariants(&db, &world, &snap)
            .expect_err("deadline past created_at + max_age must fail invariant 7");
        assert!(
            err2.to_string().contains("invariant 7")
                && err2.to_string().contains("exceeds created_at + max_age"),
            "unexpected error: {err2}"
        );

        // Set a valid deadline within created_at + max_age -> passes.
        {
            let mut st = world.state();
            let p = st.pods.iter_mut().find(|p| p.id == pod.id).unwrap();
            p.deadline_unix = Some(p.created_at.as_secs() + 1800);
        }
        check_tick_invariants(&db, &world, &snap).unwrap();
    }

    #[test]
    fn tick_invariants_1_and_2_reject_unknown_leased_pod_and_duplicate_create_names() {
        let world = SimWorld::new(4, 20.0);
        let db = Db::open(":memory:").unwrap();
        let owner = db.pod_owner_prefix().unwrap();
        let hosts = HashMap::new();

        // Invariant 1: ActiveLease referencing a pod_id that does not exist in world.pods.
        let ghost_lease = ActiveLease {
            token: 42,
            pod_id: "simpod-nonexistent".to_string(),
            job_id: "job-1".to_string(),
            granted_at: world.clock().now(),
            job_budget_secs: 600,
        };
        let snap = empty_snap(&owner, std::slice::from_ref(&ghost_lease), &hosts);
        let err = check_tick_invariants(&db, &world, &snap)
            .expect_err("lease on unknown pod_id must fail invariant 1");
        assert!(
            err.to_string().contains("invariant 1") && err.to_string().contains("unknown pod"),
            "unexpected error: {err}"
        );

        // Invariant 2: duplicate pod name across create_bodies.
        let dup_name = owner.intent_name(1);
        {
            let mut st = world.state();
            st.create_bodies.push(json!({ "name": dup_name }));
            st.create_bodies.push(json!({ "name": dup_name }));
        }
        let snap2 = empty_snap(&owner, &[], &hosts);
        let err2 = check_tick_invariants(&db, &world, &snap2)
            .expect_err("duplicate create pod names must fail invariant 2");
        assert!(
            err2.to_string().contains("invariant 2")
                && err2
                    .to_string()
                    .contains("duplicate create request pod name"),
            "unexpected error: {err2}"
        );
    }
}
