//! Independent safety watchdog (`poot-orchestrator watchdog`, POOT-ADR-0121 section 4.5, owner Q9, SC-009).
//!
//! Designed to run on a periodic systemd user timer (`poot-watchdog.timer`, every 5 minutes) with a durable
//! API key (`EnvironmentFile=%t/secrets/poot-runpod-env`). It lists all pods once, runs [`reconcile_listed`]
//! first on that list, and inspects ONLY pods this state database can prove it created (carrying this DB's
//! [`PodOwnerPrefix`] or recorded in `ledger`; foreign pods are never touched).
//!
//! An owned pod is deleted when:
//! - (a) its age exceeds `MAX_POD_AGE + 10 min` (the pod-side hard cap failed), regardless of heartbeat; OR
//! - (b) the scheduler heartbeat (`state_meta['scheduler_heartbeat_unix']`, or when absent, no live local
//!   holder owns the pod) is stale (`> 15 min` old) AND the pod's recorded deadline (`ledger.expires_at`) has
//!   passed by `>= 10 min` (a fresh scheduler heartbeat `<= 15 min` suppresses rule (b)); OR
//! - (c) it carries this DB's [`PodOwnerPrefix`], has no active `pods` row (or is marked `reaping`), has no
//!   open `create_intent`, and is older than [`LISTING_GRACE_SECS`] (claimed atomically via
//!   [`Db::take_orphan_pod`]).
//!
//! A failed `DELETE` latches a `teardown` spend halt (or `key` halt on HTTP 401), matching `reconcile`/`reap`.

use std::collections::{HashMap, HashSet};

use super::{
    Context, Db, ExecOwner, HaltKind, LISTING_GRACE_SECS, MAX_POD_AGE, OwnerLiveness, PodApi,
    Result, anyhow, bail, delete_pod_confirmed, is_unauthorized, log, now_secs, reconcile_listed,
    secs_from_iso, secs_from_rfc3339_utc,
};

/// Grace past [`MAX_POD_AGE`] before the watchdog deletes a pod under rule (a) (design 4.5: 10 min).
pub(crate) const WATCHDOG_MAX_AGE_GRACE_SECS: i64 = 10 * 60;

/// Grace past a pod's recorded deadline (`ledger.expires_at`) before the watchdog deletes it under rule (b)
/// (design 4.5: 10 min).
pub(crate) const WATCHDOG_DEADLINE_GRACE_SECS: i64 = 10 * 60;

/// Maximum age of `state_meta['scheduler_heartbeat_unix']` considered fresh (design 4.5: 15 min). A heartbeat
/// `<= 15 min` old suppresses rule (b).
pub(crate) const WATCHDOG_HEARTBEAT_STALE_SECS: i64 = 15 * 60;

/// Why the watchdog deleted one owned pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WatchdogReason {
    /// Rule (a): pod age exceeded `MAX_POD_AGE + 10 min`.
    MaxAge,
    /// Rule (b): scheduler heartbeat stale (> 15 min) or no live holder, and recorded deadline passed >= 10 min.
    DeadlineExpired,
    /// Rule (c): prefixed orphan with no active `pods` row (or `reaping`) and no open intent past listing grace.
    Orphan,
}

impl std::fmt::Display for WatchdogReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WatchdogReason::MaxAge => "past max age (+10 min)",
            WatchdogReason::DeadlineExpired => {
                "past recorded deadline (+10 min) with stale scheduler heartbeat"
            }
            WatchdogReason::Orphan => "prefixed orphan past listing grace",
        })
    }
}

/// Summary of one [`watchdog`] pass.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct WatchdogReport {
    /// Pods the DB called live that RunPod no longer listed, now recorded `terminated`.
    pub(crate) pods_gone: Vec<String>,
    /// Owned pods deleted by the watchdog, with the rule that triggered each deletion.
    pub(crate) deleted: Vec<(String, WatchdogReason)>,
}

/// CLI entry point for `poot-orchestrator watchdog`.
///
/// If no RunPod client can be built (for example, missing `RUNPOD_API_KEY`), any live ledger pod already past
/// rule (a) or rule (b) latches a `teardown` halt so new creates stay refused until the key is restored.
pub(crate) fn cmd_watchdog<P: PodApi>(db: &Db, rp: Result<P>) -> Result<()> {
    let rp = match rp {
        Ok(rp) => rp,
        Err(no_api) => {
            latch_due_without_client(db, now_secs(), &no_api, |o| o.local_liveness())?;
            return Err(no_api.context("watchdog cannot reach RunPod, so it inspected nothing"));
        }
    };
    let report = watchdog(db, &rp)?;
    log(format!(
        "watchdog: {} pod(s) deleted, {} pod(s) recorded gone",
        report.deleted.len(),
        report.pods_gone.len()
    ));
    Ok(())
}

/// Production [`watchdog_at`] using the wall clock and local process liveness.
pub(crate) fn watchdog<P: PodApi + ?Sized>(db: &Db, rp: &P) -> Result<WatchdogReport> {
    watchdog_at(db, rp, now_secs(), |o| o.local_liveness())
}

/// Run one watchdog pass at timestamp `now` (unix seconds) with injected owner `liveness`.
pub(crate) fn watchdog_at<P: PodApi + ?Sized>(
    db: &Db,
    rp: &P,
    now: i64,
    liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
) -> Result<WatchdogReport> {
    let listed = rp
        .list_pods()
        .inspect_err(|e| {
            if is_unauthorized(e) {
                let _ = db.latch_halt(
                    HaltKind::Key,
                    &format!("Runpod answered 401 on list_pods during watchdog: {e:#}"),
                    now,
                );
            }
        })
        .context("watchdog could not list RunPod pods, so it changed nothing")?;

    let pods_gone = reconcile_listed(db, &listed, now)?;

    let owner = db.pod_owner_prefix()?;
    let ledger_pods: HashMap<String, crate::db::LedgerPod> = db
        .watchdog_ledger_pods()?
        .into_iter()
        .map(|pod| (pod.pod_id.clone(), pod))
        .collect();
    let open_intent_names: HashSet<String> = db
        .open_intents()?
        .into_iter()
        .map(|intent| owner.intent_name(intent.id))
        .collect();
    let scheduler_hb = db.scheduler_heartbeat()?;
    let scheduler_is_stale = scheduler_hb.map(|hb| now - hb > WATCHDOG_HEARTBEAT_STALE_SECS);

    let max_age_cutoff = MAX_POD_AGE.as_secs() as i64 + WATCHDOG_MAX_AGE_GRACE_SECS;
    let mut deleted = Vec::new();
    let mut failed = Vec::new();

    for pod in &listed {
        let is_prefixed = owner.owns(&pod.name);
        let ledger = ledger_pods.get(&pod.id);
        // Owner Q9: NEVER touch foreign pods without ownership proof (DB prefix or ledger create).
        if !is_prefixed && ledger.is_none() {
            continue;
        }

        let pod_record = db.pod_record(&pod.id)?;
        let created_at = ledger
            .map(|l| l.created_at)
            .or_else(|| {
                pod_record
                    .as_ref()
                    .and_then(|r| secs_from_iso(&r.created_at))
            })
            .or_else(|| pod.created_at.as_deref().and_then(secs_from_rfc3339_utc));

        let max_age_exceeded = created_at.is_some_and(|created| now - created > max_age_cutoff);

        let deadline_passed =
            ledger.is_some_and(|l| now - l.expires_at >= WATCHDOG_DEADLINE_GRACE_SECS);
        let stale_for_pod = match scheduler_is_stale {
            Some(stale) => stale,
            None => !db.pod_has_live_holder(&pod.id, &liveness)?,
        };
        let deadline_rule = stale_for_pod && deadline_passed;

        let no_active_pod_row = match &pod_record {
            None => true,
            Some(rec) => matches!(rec.status.as_str(), "reaping" | "terminated"),
        };
        let older_than_grace = created_at.is_none_or(|created| now - created > LISTING_GRACE_SECS);
        let is_orphan = is_prefixed
            && no_active_pod_row
            && !open_intent_names.contains(&pod.name)
            && older_than_grace;

        let reason = if max_age_exceeded {
            db.fence_pod_reaping(&pod.id)?;
            WatchdogReason::MaxAge
        } else if deadline_rule {
            db.fence_pod_reaping(&pod.id)?;
            WatchdogReason::DeadlineExpired
        } else if is_orphan {
            if !db.take_orphan_pod(&pod.id)? {
                log(format!(
                    "watchdog: pod {} became protected since list; leaving it alone",
                    pod.id
                ));
                continue;
            }
            WatchdogReason::Orphan
        } else {
            continue;
        };

        log(format!("watchdog: deleting pod {} ({reason})", pod.id));
        match delete_pod_confirmed(rp, &pod.id) {
            Ok(()) => {
                db.pod_confirmed_deleted(&pod.id, now)?;
                deleted.push((pod.id.clone(), reason));
            }
            Err(e) => {
                if is_unauthorized(&e) {
                    let _ = db.latch_halt(
                        HaltKind::Key,
                        &format!(
                            "Runpod answered 401 deleting pod {} in watchdog: {e:#}",
                            pod.id
                        ),
                        now,
                    );
                } else {
                    let detail = format!("watchdog delete ({reason}) failed: {e:#}");
                    let gone = db.spend_atomically(|| {
                        let gone = db.spend_pod_is_gone(&pod.id)?;
                        if !gone {
                            db.latch_teardown_halt(&pod.id, &detail, now)?;
                        }
                        Ok(gone)
                    })?;
                    if !gone {
                        log(format!(
                            "SPEND HALT ({}): pod {} could not be deleted by watchdog: {detail}",
                            HaltKind::Teardown,
                            pod.id
                        ));
                    }
                }
                failed.push(format!("pod {} ({reason}): {e:#}", pod.id));
            }
        }
    }

    if !failed.is_empty() {
        bail!(
            "watchdog could not delete {} owned pod(s): {}",
            failed.len(),
            failed.join("; ")
        );
    }

    Ok(WatchdogReport { pods_gone, deleted })
}

/// When `cmd_watchdog` cannot build a RunPod client, latch a `teardown` halt for any live ledger pod already
/// due for deletion under rule (a) or rule (b).
fn latch_due_without_client(
    db: &Db,
    now: i64,
    no_api: &anyhow::Error,
    liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
) -> Result<()> {
    let scheduler_hb = db.scheduler_heartbeat()?;
    let scheduler_is_stale = scheduler_hb.map(|hb| now - hb > WATCHDOG_HEARTBEAT_STALE_SECS);
    let max_age_cutoff = MAX_POD_AGE.as_secs() as i64 + WATCHDOG_MAX_AGE_GRACE_SECS;

    for pod in db.spend_live_pods()? {
        let max_age_exceeded = now - pod.created_at > max_age_cutoff;
        let deadline_passed = now - pod.expires_at >= WATCHDOG_DEADLINE_GRACE_SECS;
        let stale_for_pod = match scheduler_is_stale {
            Some(stale) => stale,
            None => !db.pod_has_live_holder(&pod.pod_id, &liveness)?,
        };
        let reason = if max_age_exceeded {
            Some(WatchdogReason::MaxAge)
        } else if stale_for_pod && deadline_passed {
            Some(WatchdogReason::DeadlineExpired)
        } else {
            None
        };
        if let Some(reason) = reason {
            let detail = format!(
                "watchdog could not send delete ({reason}): {}",
                anyhow!("{no_api:#}")
            );
            db.spend_atomically(|| {
                if !db.spend_pod_is_gone(&pod.pod_id)? {
                    db.latch_teardown_halt(&pod.pod_id, &detail, now)?;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::clock::{Clock, iso_from_secs};
    use crate::db::{NewIntent, Run};
    use crate::runpod::{
        ApiError, CloudType, CreateSpec, GpuCatalog, Pod, PodSsh, PodStatus, SpendGuard,
        SpendLimits, SpendPolicy,
    };
    use crate::sim::mock_v2::SimEnv;
    use crate::sim::world::{SimWorld, WorldFault};
    use crate::workflow::{DeadmanLimits, PodCreate as _, ProvisionCfg, provision_pod};

    struct WatchdogCloud {
        pods: RefCell<Vec<Pod>>,
        deleted: RefCell<Vec<String>>,
        list_calls: Cell<usize>,
        refuse_delete_status: Cell<Option<u16>>,
        refuse_list_status: Cell<Option<u16>>,
    }

    impl Default for WatchdogCloud {
        fn default() -> Self {
            Self {
                pods: RefCell::new(Vec::new()),
                deleted: RefCell::new(Vec::new()),
                list_calls: Cell::new(0),
                refuse_delete_status: Cell::new(None),
                refuse_list_status: Cell::new(None),
            }
        }
    }

    impl WatchdogCloud {
        fn add(&self, id: &str, name: &str, created_at: i64) {
            self.pods.borrow_mut().push(Pod {
                id: id.to_string(),
                name: name.to_string(),
                status: PodStatus::Running,
                ssh: PodSsh::default(),
                cuda_version: None,
                cost_per_hr: Some(0.22),
                created_at: Some(iso_from_secs(created_at)),
            });
        }
    }

    impl PodApi for WatchdogCloud {
        fn get_pod(&self, id: &str) -> Result<Pod> {
            Err(anyhow!("unexpected get_pod({id}) in watchdog"))
        }

        fn list_pods(&self) -> Result<Vec<Pod>> {
            self.list_calls.set(self.list_calls.get() + 1);
            if let Some(status) = self.refuse_list_status.get() {
                return Err(ApiError {
                    op: "list_pods".to_string(),
                    status,
                    body: format!("injected {status}"),
                }
                .into());
            }
            Ok(self
                .pods
                .borrow()
                .iter()
                .map(|p| Pod {
                    id: p.id.clone(),
                    name: p.name.clone(),
                    status: p.status,
                    ssh: p.ssh.clone(),
                    cuda_version: p.cuda_version.clone(),
                    cost_per_hr: p.cost_per_hr,
                    created_at: p.created_at.clone(),
                })
                .collect())
        }

        fn gpu_catalog(&self) -> Result<GpuCatalog> {
            Err(anyhow!("unexpected gpu_catalog in watchdog"))
        }

        fn delete_pod(&self, id: &str) -> Result<()> {
            if let Some(status) = self.refuse_delete_status.get() {
                return Err(ApiError {
                    op: format!("delete_pod {id}"),
                    status,
                    body: format!("injected {status}"),
                }
                .into());
            }
            self.deleted.borrow_mut().push(id.to_string());
            self.pods.borrow_mut().retain(|p| p.id != id);
            Ok(())
        }
    }

    fn seed_ledger_pod(
        db: &Db,
        cloud: &WatchdogCloud,
        pod_id: &str,
        plan_id: &str,
        created_at: i64,
        expires_at: i64,
    ) -> String {
        let owner = db.pod_owner_prefix().unwrap();
        let intent_id = db
            .insert_intent(
                &NewIntent {
                    plan_id,
                    class: "NVIDIA GeForce RTX 3090",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.22,
                    expires_at,
                },
                created_at,
            )
            .unwrap();
        db.intent_created(intent_id, pod_id, 0.22, created_at)
            .unwrap();
        // Ensure an active `pods` row exists (as a live provisioned pod has) so tests exercise rules (a)/(b)
        // rather than rule (c) reaping an unrecorded/reaping orphan.
        db.create_pod_record(
            pod_id,
            "NVIDIA GeForce RTX 3090",
            "COMMUNITY",
            Some(0.22),
            "img",
        )
        .unwrap();
        db.set_pod_status(pod_id, "busy").unwrap();
        let name = owner.intent_name(intent_id);
        cloud.add(pod_id, &name, created_at);
        name
    }

    fn seed_run_with_owner(db: &Db, run_id: &str, pod_id: &str, owner: &ExecOwner) {
        let run = Run {
            id: run_id.to_string(),
            kind: "exec".to_string(),
            git_ref: "abc".to_string(),
            scenario: "cmd".to_string(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA GeForce RTX 3090".to_string(),
            image: "img".to_string(),
            status: "running".to_string(),
            pod_id: Some(pod_id.to_string()),
        };
        db.create_run_with_owner(&run, Some(owner)).unwrap();
        db.set_pod(run_id, pod_id, Some("1.2.3.4"), Some(22000))
            .unwrap();
    }

    fn fake_owner() -> ExecOwner {
        ExecOwner {
            hostname: "host-a".to_string(),
            pid: 4242,
            boot_id: "boot-1".to_string(),
            start_ticks: "100".to_string(),
            pid_ns: "pid:[1]".to_string(),
        }
    }

    /// SC-009 (core): with a stale scheduler heartbeat (> 15 min), an owned pod past its recorded deadline by
    /// at least 10 min is deleted; an owned pod only 9 min past deadline is spared; a foreign pod past deadline
    /// and past max age is NEVER touched.
    #[test]
    fn sc009_watchdog_deletes_past_deadline_when_heartbeat_stale_and_spares_young_and_foreign() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let now = 1_800_000_000;

        // Scheduler heartbeat is 16 min old -> stale (> 15 min).
        db.set_scheduler_heartbeat(now - 16 * 60).unwrap();

        // 1. Owned pod past deadline by 10 min -> MUST be deleted under rule (b).
        seed_ledger_pod(
            &db,
            &cloud,
            "pod-expired",
            "run-1",
            now - 3600,
            now - 10 * 60,
        );
        // 2. Owned pod past deadline by only 9 min -> MUST be spared.
        seed_ledger_pod(&db, &cloud, "pod-grace", "run-2", now - 3600, now - 9 * 60);
        // 3. Owned pod whose deadline is still in the future -> MUST be spared.
        seed_ledger_pod(&db, &cloud, "pod-fresh", "run-3", now - 1200, now + 600);
        // 4. Foreign pod (no prefix, no ledger row), even 24 h old -> MUST NEVER be touched (Q9).
        cloud.add("pod-foreign", "someone-elses-pod", now - 24 * 3600);

        let report = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).unwrap();
        assert_eq!(
            cloud.list_calls.get(),
            1,
            "watchdog lists pods exactly once"
        );
        assert_eq!(
            report.deleted,
            vec![("pod-expired".to_string(), WatchdogReason::DeadlineExpired)]
        );
        assert_eq!(*cloud.deleted.borrow(), vec!["pod-expired"]);
        assert!(db.spend_pod_is_gone("pod-expired").unwrap());
        assert!(!db.spend_pod_is_gone("pod-grace").unwrap());
        assert!(!db.spend_pod_is_gone("pod-fresh").unwrap());
        assert!(
            cloud.pods.borrow().iter().any(|p| p.id == "pod-foreign"),
            "foreign pod must never be touched"
        );
    }

    /// SC-009 (mutation target): a fresh scheduler heartbeat (<= 15 min) MUST suppress rule (b) even when the
    /// pod's recorded deadline has passed by >= 10 min. Mutation: drop the heartbeat-staleness check -> this
    /// test goes RED because `pod-expired` gets deleted despite the fresh heartbeat.
    #[test]
    fn sc009_watchdog_suppresses_deadline_deletion_when_scheduler_heartbeat_is_fresh() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let now = 1_800_000_000;

        // Scheduler heartbeat is 15 min old (at boundary, still fresh: `now - hb <= 15 min`).
        db.set_scheduler_heartbeat(now - WATCHDOG_HEARTBEAT_STALE_SECS)
            .unwrap();
        seed_ledger_pod(
            &db,
            &cloud,
            "pod-expired",
            "run-1",
            now - 3600,
            now - 20 * 60,
        );

        let report = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).unwrap();
        assert!(
            report.deleted.is_empty(),
            "fresh scheduler heartbeat must suppress rule (b), got {:?}",
            report.deleted
        );
        assert!(cloud.deleted.borrow().is_empty());

        // One second past the 15 min threshold -> stale -> rule (b) now deletes the pod.
        let report_stale = watchdog_at(&db, &cloud, now + 1, |_| OwnerLiveness::Dead).unwrap();
        assert_eq!(
            report_stale.deleted,
            vec![("pod-expired".to_string(), WatchdogReason::DeadlineExpired)]
        );
    }

    /// When no `scheduler_heartbeat_unix` exists in `state_meta`, rule (b) falls back to whether a live local
    /// holder owns the pod: a live holder suppresses rule (b); a dead holder allows deletion.
    #[test]
    fn sc009_watchdog_without_scheduler_heartbeat_respects_live_holder() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let now = 1_800_000_000;

        seed_ledger_pod(
            &db,
            &cloud,
            "pod-held",
            "run-live",
            now - 3600,
            now - 15 * 60,
        );
        seed_run_with_owner(&db, "run-live", "pod-held", &fake_owner());

        // Live holder owns the pod -> suppressed.
        let report_live = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Live).unwrap();
        assert!(report_live.deleted.is_empty());

        // Holder died -> rule (b) fires and deletes the pod.
        let report_dead = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).unwrap();
        assert_eq!(
            report_dead.deleted,
            vec![("pod-held".to_string(), WatchdogReason::DeadlineExpired)]
        );
    }

    /// Rule (a): an owned pod older than `MAX_POD_AGE + 10 min` is deleted unconditionally, even when the
    /// scheduler heartbeat is fresh and the deadline has not passed.
    #[test]
    fn sc009_watchdog_deletes_pod_past_max_age_even_with_fresh_heartbeat() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let now = 1_800_000_000;

        db.set_scheduler_heartbeat(now - 30).unwrap();
        let too_old = now - (MAX_POD_AGE.as_secs() as i64 + WATCHDOG_MAX_AGE_GRACE_SECS + 1);
        seed_ledger_pod(&db, &cloud, "pod-ancient", "run-old", too_old, now + 3600);

        let report = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Live).unwrap();
        assert_eq!(
            report.deleted,
            vec![("pod-ancient".to_string(), WatchdogReason::MaxAge)]
        );
    }

    /// Rule (c): a prefixed orphan pod older than `LISTING_GRACE_SECS` with no active `pods` row and no open
    /// `create_intent` is deleted via `take_orphan_pod`; a younger orphan and a pod with an open intent are
    /// spared.
    #[test]
    fn sc009_watchdog_deletes_aged_prefixed_orphan_and_spares_young_and_open_intent() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let owner = db.pod_owner_prefix().unwrap();
        let now = 1_800_000_000;

        // 1. Aged prefixed orphan -> deleted under rule (c).
        cloud.add(
            "pod-orphan-old",
            &owner.intent_name(101),
            now - LISTING_GRACE_SECS - 10,
        );
        // 2. Young prefixed pod inside listing grace -> spared.
        cloud.add(
            "pod-orphan-young",
            &owner.intent_name(102),
            now - LISTING_GRACE_SECS + 10,
        );
        // 3. Prefixed pod matching an open create intent (not yet old enough to resolve) -> spared.
        let open_id = db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-open",
                    class: "NVIDIA GeForce RTX 3090",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.22,
                    expires_at: now + 3600,
                },
                now - 10,
            )
            .unwrap();
        cloud.add("pod-open-intent", &owner.intent_name(open_id), now - 90);

        let report = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).unwrap();
        assert_eq!(
            report.deleted,
            vec![("pod-orphan-old".to_string(), WatchdogReason::Orphan)]
        );
        assert!(
            cloud
                .pods
                .borrow()
                .iter()
                .any(|p| p.id == "pod-orphan-young")
        );
        assert!(
            cloud
                .pods
                .borrow()
                .iter()
                .any(|p| p.id == "pod-open-intent")
        );
    }

    /// Failed deletes in watchdog latch `HaltKind::Teardown` (and 401 latches `HaltKind::Key`), and missing
    /// client latches `teardown` for pods already due under rule (a)/(b).
    #[test]
    fn sc009_watchdog_latches_halts_on_delete_and_auth_failures() {
        let db = Db::open(":memory:").unwrap();
        let cloud = WatchdogCloud::default();
        let now = 1_800_000_000;
        db.set_scheduler_heartbeat(now - 20 * 60).unwrap();
        seed_ledger_pod(&db, &cloud, "pod-stuck", "run-1", now - 3600, now - 15 * 60);

        // 500 on DELETE -> latches Teardown halt.
        cloud.refuse_delete_status.set(Some(500));
        let err = watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).unwrap_err();
        assert!(format!("{err:#}").contains("pod-stuck"), "{err:#}");
        let halts = db.spend_halts().unwrap();
        assert!(halts.iter().any(|h| h.kind == HaltKind::Teardown));

        // 401 on list_pods -> latches Key halt.
        cloud.refuse_list_status.set(Some(401));
        assert!(watchdog_at(&db, &cloud, now, |_| OwnerLiveness::Dead).is_err());
        let halts = db.spend_halts().unwrap();
        assert!(halts.iter().any(|h| h.kind == HaltKind::Key));

        // Missing API key when a pod is due -> latches Teardown halt via cmd_watchdog.
        let db2 = Db::open(":memory:").unwrap();
        let cloud2 = WatchdogCloud::default();
        let real_now = now_secs();
        db2.set_scheduler_heartbeat(real_now - 20 * 60).unwrap();
        seed_ledger_pod(
            &db2,
            &cloud2,
            "pod-no-key",
            "run-2",
            real_now - 3600,
            real_now - 15 * 60,
        );
        let no_client: Result<WatchdogCloud> = Err(anyhow!("RUNPOD_API_KEY is not set"));
        assert!(cmd_watchdog(&db2, no_client).is_err());
        assert_eq!(db2.spend_halts().unwrap()[0].kind, HaltKind::Teardown);
    }

    fn deadman_script_path() -> PathBuf {
        PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR")
                .expect("CARGO_MANIFEST_DIR must be set during cargo test"),
        )
        .join("../../benchmarks/docker/poot-deadman")
    }

    fn make_sim_pod(env: &SimEnv, db: &Db, run_id: &str) -> Pod {
        let clock = env.world().clock();
        let owner = db.pod_owner_prefix().unwrap();
        let guard = SpendGuard::new(
            env.client().unwrap(),
            db,
            SpendPolicy {
                budget_usd: 10.0,
                max_burn_usd_per_hour: 5.0,
                max_pod_age: Duration::from_secs(3600),
            },
            SpendLimits::STANDARD,
            move || clock.now().as_secs(),
        );
        let mut pod_env = HashMap::new();
        let now = env.world().clock().now().as_secs();
        pod_env.insert("POOT_DEADLINE_UNIX".to_string(), (now + 1800).to_string());
        pod_env.insert("POOT_MAX_AGE_UNIX".to_string(), (now + 3600).to_string());
        guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id,
                class: "NVIDIA GeForce RTX 3090",
                image: "ghcr.io/kikijiki/poot-bench:latest",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 30,
                ports: &["22/tcp"],
                env: &pod_env,
                network_volume_id: None,
                data_center_ids: &[],
                min_cuda_version: None,
            })
            .unwrap()
    }

    /// SC-008 (local image script proof): the real `benchmarks/docker/poot-deadman` script deletes its pod via
    /// `DELETE /v2/pods/{id}` at `POOT_DEADLINE_UNIX`, logs `[poot-deadman]` lines without leaking the API key,
    /// and leaves 0 listed pods in `MockV2Server` with zero OpenAPI contract violations.
    /// Mutation: remove the `DELETE` call in `benchmarks/docker/poot-deadman` -> the pod remains listed past
    /// its deadline and this test goes RED.
    #[test]
    fn sc008_deadman_deletes_pod_at_boot_env_deadline_via_v2_api() {
        let script = deadman_script_path();
        assert!(script.is_file(), "missing {}", script.display());

        let world = SimWorld::new(101, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let pod = make_sim_pod(&env, &db, "run-sc008-boot");

        let api_origin = env.base_url().strip_suffix("/v2").unwrap().to_string();
        let tmp =
            std::env::temp_dir().join(format!("poot-sc008-boot-{}-{}", std::process::id(), pod.id));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let deadline_file = tmp.join("deadline");
        let secret_key = "rpa_SUPER_SECRET_NEVER_LOG_ME_1652";
        let now = now_secs();

        let output = Command::new("bash")
            .arg(&script)
            .env("RUNPOD_POD_ID", &pod.id)
            .env("RUNPOD_API_KEY", secret_key)
            .env("POOT_DEADLINE_UNIX", (now + 1).to_string())
            .env("POOT_MAX_AGE_UNIX", (now + 3600).to_string())
            .env("POOT_DEADMAN_API_BASE", &api_origin)
            .env("POOT_DEADMAN_DEADLINE_FILE", &deadline_file)
            .env("POOT_DEADMAN_POLL_SECS", "0.1")
            .env("POOT_DEADMAN_RETRY_SECS", "0.1")
            .env("POOT_DEADMAN_RUNPODCTL", "/nonexistent-runpodctl")
            .output()
            .expect("spawn poot-deadman");
        let _ = std::fs::remove_dir_all(&tmp);

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "poot-deadman exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        assert!(stdout.contains("[poot-deadman]"), "{stdout}");
        assert!(stdout.contains("started pod_id="), "{stdout}");
        assert!(stdout.contains("deadline reached"), "{stdout}");
        assert!(stdout.contains("http=204"), "{stdout}");
        assert!(
            !stdout.contains(secret_key) && !stderr.contains(secret_key),
            "API key must never appear in logs"
        );

        let remaining = env.client().unwrap().list_pods().unwrap();
        assert!(
            remaining.is_empty(),
            "pod must be self-deleted from MockV2Server, still listed: {remaining:?}"
        );
        assert!(
            world.state().contract_violations.is_empty(),
            "OpenAPI contract violations: {:?}",
            world.state().contract_violations
        );
    }

    /// SC-008: `/run/poot/deadline` file updates move the pod's deadline, and immutable `POOT_MAX_AGE_UNIX`
    /// caps any later file deadline.
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "real child process test for benchmarks/docker/poot-deadman script"
    )]
    fn sc008_deadman_honors_deadline_file_update_and_immutable_max_age_cap() {
        let script = deadman_script_path();
        let world = SimWorld::new(102, 20.0);
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();

        // Subcase A: file update moves a distant env deadline to `now`.
        let pod_a = make_sim_pod(&env, &db, "run-sc008-file");
        let api_origin = env.base_url().strip_suffix("/v2").unwrap().to_string();
        let tmp = std::env::temp_dir().join(format!("poot-sc008-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let deadline_file = tmp.join("deadline");
        let now = now_secs();

        let child = Command::new("bash")
            .arg(&script)
            .env("RUNPOD_POD_ID", &pod_a.id)
            .env("RUNPOD_API_KEY", "test-key")
            .env("POOT_DEADLINE_UNIX", (now + 3600).to_string())
            .env("POOT_MAX_AGE_UNIX", (now + 7200).to_string())
            .env("POOT_DEADMAN_API_BASE", &api_origin)
            .env("POOT_DEADMAN_DEADLINE_FILE", &deadline_file)
            .env("POOT_DEADMAN_POLL_SECS", "0.1")
            .env("POOT_DEADMAN_RETRY_SECS", "0.1")
            .env("POOT_DEADMAN_RUNPODCTL", "/nonexistent-runpodctl")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn poot-deadman");

        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(
            env.client().unwrap().list_pods().unwrap().len(),
            1,
            "pod must stay alive while deadline is in the future"
        );
        // Atomically update the deadline file to expire immediately.
        let tmp_dl = tmp.join("deadline.tmp");
        std::fs::write(&tmp_dl, format!("{now}\n")).unwrap();
        std::fs::rename(&tmp_dl, &deadline_file).unwrap();

        let out_a = child.wait_with_output().unwrap();
        assert!(out_a.status.success(), "{:?}", out_a.status);
        let stdout_a = String::from_utf8_lossy(&out_a.stdout);
        assert!(stdout_a.contains("deadline updated"), "{stdout_a}");
        assert!(env.client().unwrap().list_pods().unwrap().is_empty());

        // Subcase B: file writes a far-future deadline, but POOT_MAX_AGE_UNIX hard cap still fires immediately.
        let pod_b = make_sim_pod(&env, &db, "run-sc008-cap");
        let now_b = now_secs();
        std::fs::write(&deadline_file, format!("{}\n", now_b + 86400)).unwrap();
        let out_b = Command::new("bash")
            .arg(&script)
            .env("RUNPOD_POD_ID", &pod_b.id)
            .env("RUNPOD_API_KEY", "test-key")
            .env("POOT_DEADLINE_UNIX", (now_b + 3600).to_string())
            .env("POOT_MAX_AGE_UNIX", now_b.to_string())
            .env("POOT_DEADMAN_API_BASE", &api_origin)
            .env("POOT_DEADMAN_DEADLINE_FILE", &deadline_file)
            .env("POOT_DEADMAN_POLL_SECS", "0.1")
            .env("POOT_DEADMAN_RETRY_SECS", "0.1")
            .env("POOT_DEADMAN_RUNPODCTL", "/nonexistent-runpodctl")
            .output()
            .unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(out_b.status.success(), "{:?}", out_b.status);
        assert!(
            env.client().unwrap().list_pods().unwrap().is_empty(),
            "immutable POOT_MAX_AGE_UNIX must cap a later /run/poot/deadline"
        );
    }

    /// SC-008: when RunPod REST v2 `DELETE` refuses the pod-injected key (401/403), `poot-deadman` logs the
    /// HTTP status and immediately falls back to `RUNPOD_API_KEY=... runpodctl remove pod <id>`.
    #[test]
    fn sc008_deadman_falls_back_to_runpodctl_when_v2_delete_returns_403() {
        use std::os::unix::fs::PermissionsExt as _;

        let script = deadman_script_path();
        let world = SimWorld::new(103, 20.0);
        world.state().faults.push(WorldFault::HttpStatus {
            at_secs: 0,
            method: "DELETE".to_string(),
            path_prefix: "/v2/pods/".to_string(),
            status: 403,
            remaining: 1,
            detail: "pod key lacks pods:write".to_string(),
        });
        let env = SimEnv::start(Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let pod = make_sim_pod(&env, &db, "run-sc008-fallback");
        let api_origin = env.base_url().strip_suffix("/v2").unwrap().to_string();

        let tmp = std::env::temp_dir().join(format!("poot-sc008-ctl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let marker = tmp.join("runpodctl.called");
        let fake_ctl = tmp.join("fake-runpodctl");
        let secret_key = "rpa_FALLBACK_KEY_1652";
        // Fake runpodctl records its invocation and deletes the pod via the mock (whose 1-shot 403 is now spent),
        // so the subsequent retry sees 404 and poot-deadman exits cleanly with 0.
        std::fs::write(
            &fake_ctl,
            format!(
                "#!/usr/bin/env bash\n\
                 set -euo pipefail\n\
                 printf '%s|%s\\n' \"$*\" \"${{RUNPOD_API_KEY:-}}\" > \"{}\"\n\
                 curl -fsS -X DELETE \"{}/v2/pods/$3\"\n\
                 echo \"pod $3 removed via fallback\"\n",
                marker.display(),
                api_origin
            ),
        )
        .unwrap();
        std::fs::set_permissions(&fake_ctl, std::fs::Permissions::from_mode(0o755)).unwrap();

        let now = now_secs();
        let output = Command::new("bash")
            .arg(&script)
            .env("RUNPOD_POD_ID", &pod.id)
            .env("RUNPOD_API_KEY", secret_key)
            .env("POOT_DEADLINE_UNIX", now.to_string())
            .env("POOT_MAX_AGE_UNIX", (now + 3600).to_string())
            .env("POOT_DEADMAN_API_BASE", &api_origin)
            .env("POOT_DEADMAN_DEADLINE_FILE", tmp.join("deadline"))
            .env("POOT_DEADMAN_POLL_SECS", "0.1")
            .env("POOT_DEADMAN_RETRY_SECS", "0.1")
            .env("POOT_DEADMAN_RUNPODCTL", &fake_ctl)
            .output()
            .expect("spawn poot-deadman");

        let recorded = std::fs::read_to_string(&marker).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&tmp);

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "poot-deadman exited {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        assert_eq!(
            recorded.trim(),
            format!("remove pod {}|{secret_key}", pod.id)
        );
        assert!(stdout.contains("http=403"), "{stdout}");
        assert!(stdout.contains("running fallback"), "{stdout}");
        assert!(stdout.contains("runpodctl remove pod exit=0"), "{stdout}");
        assert!(
            !stdout.contains(secret_key) && !stderr.contains(secret_key),
            "API key must never appear in logs"
        );
        assert!(env.client().unwrap().list_pods().unwrap().is_empty());
    }

    /// Provisioning injects `POOT_DEADLINE_UNIX` and `POOT_MAX_AGE_UNIX` into `POST /v2/pods` env, overwriting
    /// any user-supplied values, and the v2 `pod_logs` and `pod_billing(..., Some("hour"))` helpers conform to
    /// the committed OpenAPI snapshot.
    #[test]
    fn provision_injects_deadman_env_and_v2_logs_billing_conform_to_openapi() {
        let world = SimWorld::new(104, 20.0);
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
        let cfg = ProvisionCfg {
            gpu_types: "NVIDIA GeForce RTX 3090",
            gpu_count: 1,
            cloud: crate::cli::CloudChoice::Community,
            max_price_per_hour: Some(0.50),
            image: "ghcr.io/kikijiki/poot-bench:latest",
            container_disk_gb: 30,
            network_volume_id: None,
            data_center_ids: &[],
            give_up_after: Some(Duration::from_secs(600)),
            timeout_s: 600,
            poll_interval: Duration::from_secs(5),
            owner: &owner,
            run_id: "run-deadman-env",
            min_cuda: None,
            deadman: DeadmanLimits {
                boot_cap: Duration::from_secs(1800),
                max_age: MAX_POD_AGE,
            },
        };
        let mut user_env = HashMap::new();
        user_env.insert("PUBLIC_KEY".to_string(), "ssh-ed25519 AAAA".to_string());
        user_env.insert("POOT_DEADLINE_UNIX".to_string(), "99999999999".to_string());
        user_env.insert("POOT_MAX_AGE_UNIX".to_string(), "99999999999".to_string());

        let create_now = clock.now().as_secs();
        let prov = provision_pod(&guard, &cfg, &user_env, |_| {}, &clock).unwrap();

        let body = world.state().create_bodies[0].clone();
        let dl: i64 = body["env"]["POOT_DEADLINE_UNIX"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let max_age: i64 = body["env"]["POOT_MAX_AGE_UNIX"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(dl, create_now + 600 + 300);
        assert_eq!(max_age, create_now + MAX_POD_AGE.as_secs() as i64);

        let logs = env
            .client()
            .unwrap()
            .pod_logs(
                &prov.pod_id,
                Some("container"),
                Some(100),
                Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].source, "container");
        assert!(logs[0].line.contains("[poot-deadman]"), "{logs:?}");

        let billing = env
            .client()
            .unwrap()
            .pod_billing(Some(&prov.pod_id), Some("hour"))
            .unwrap();
        assert_eq!(billing.records.len(), 1);
        assert_eq!(billing.records[0].pod_id, prov.pod_id);

        assert!(
            world.state().contract_violations.is_empty(),
            "OpenAPI contract violations: {:?}",
            world.state().contract_violations
        );
    }
}
