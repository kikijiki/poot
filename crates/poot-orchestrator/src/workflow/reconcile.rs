//! Reconciling the database with the pods the provider lists, and reaping.

use super::{
    Context, Db, ExecReapReport, LISTING_GRACE_SECS, Pod, PodApi, ReapProtection, Result, bail,
    created_within_listing_grace, delete_pod_confirmed, iso_from_secs, log, now_secs, reap_targets,
};

/// What one [`reconcile`] changed in the state DB.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ReconcileReport {
    /// Pods the DB called live that RunPod no longer lists, now `terminated`.
    pub(crate) pods_gone: Vec<String>,
    /// Expired kept-warm exec runs whose pod is gone, now `aborted`.
    pub(crate) warm_runs_aborted: Vec<String>,
}

/// Bring the state DB in line with RunPod: every pod record not `terminated` that a SUCCESSFUL list does not show
/// (and that is older than the listing grace) is recorded `terminated`, and an expired kept-warm exec run whose
/// pod is gone is aborted. DB only: it never deletes anything at RunPod. A failed list is an error and changes
/// nothing, so an outage cannot make every live pod read gone. `now` is read before the list: a pod created after
/// it is inside the grace.
pub(crate) fn reconcile<P: PodApi + ?Sized>(db: &Db, rp: &P) -> Result<ReconcileReport> {
    let now = now_secs();
    let pods = rp
        .list_pods()
        .context("reconcile could not list RunPod pods, so it changed nothing")?;
    reconcile_listed(db, &pods, now)
}

/// [`reconcile`] against a list the caller already read successfully at `now` (`reap` shares its own).
pub(crate) fn reconcile_listed(db: &Db, pods: &[Pod], now: i64) -> Result<ReconcileReport> {
    let listed: std::collections::HashSet<&str> = pods.iter().map(|p| p.id.as_str()).collect();
    let mut report = ReconcileReport::default();
    for pod in db.live_pods()? {
        if listed.contains(pod.id.as_str()) || created_within_listing_grace(&pod.created_at, now) {
            continue;
        }
        if db.mark_pod_gone(&pod.id)? {
            log(format!(
                "pod {} ({}) is no longer listed at RunPod: recorded terminated",
                pod.id, pod.status
            ));
            report.pods_gone.push(pod.id);
        }
    }
    // The spend ledger follows the same rule: a pod a successful list no longer shows is gone and stops accruing.
    // (An ambiguous create has no pod id yet: the guard's `tick` resolves it by name.)
    for pod in db.spend_live_pods()? {
        if let Some(pod_id) = &pod.pod_id
            && !listed.contains(pod_id.as_str())
            && pod.created_at <= now - LISTING_GRACE_SECS
        {
            db.spend_pod_deleted(pod_id, now)?;
        }
    }
    for warm in db.expired_warm_execs(&iso_from_secs(now))? {
        if !listed.contains(warm.pod_id.as_str()) && db.try_abort_warm_exec(&warm)? {
            log(format!(
                "expired warm run {} had pod {}, which RunPod no longer lists: aborted",
                warm.run_id, warm.pod_id
            ));
            report.warm_runs_aborted.push(warm.run_id);
        }
    }
    Ok(report)
}

/// Terminate this state database's orphan pods. Returns how many the API confirmed deleted; a pod it
/// would not delete is an error after every target has been tried.
pub(crate) fn reap<P: PodApi + ?Sized>(db: &Db, rp: &P, force: bool) -> Result<usize> {
    // Finalize killed exec rows first, only once their owner process is provably gone: a concurrent
    // exec may be provisioning in the same DB. `--all` overrides. Split into a helper so the DB half is
    // testable without a RunPod client.
    finalize_stale_claims(db, force)?;
    let listed_at = now_secs();
    // Reap is the leak safety net, so a listing failure means orphans were not reaped either.
    let pods = rp.list_pods().context(
        "reap could not list RunPod pods, so it ALSO could not verify or terminate orphan pods right \
         now - any pod still running keeps billing. Check pods directly (RunPod dashboard, or the \
         RunPod API / `list-pods` MCP tool) as soon as credentials/connectivity are restored, and \
         delete any orphan by hand",
    )?;
    // The cloud snapshot must come first: a pod created after it cannot be in `targets`, and a pod
    // already visible is protected by the later DB snapshot (recorded id, run-specific name, or the
    // unrecorded-claim gate). Reading ids before `list_pods` caused the card 149 / 266 incident.
    // Recording the gone pods first keeps the orphan pass off rows RunPod no longer has.
    reconcile_listed(db, &pods, listed_at)?;
    let protection = if force {
        ReapProtection::default()
    } else {
        db.reap_protection()?
    };
    if protection.has_unrecorded {
        log("kept owned pods protected because a nonterminal run has not recorded its pod id yet");
    }
    let targets = reap_targets(&pods, &db.pod_owner_prefix()?, &protection, force);
    let mut failed = Vec::new();
    for id in &targets {
        log(format!("reaping orphan pod {id}"));
        match delete_pod_confirmed(rp, id) {
            Ok(()) => db.spend_pod_deleted(id, now_secs())?,
            Err(e) => {
                log(format!("  {e:#}"));
                failed.push(id.as_str());
            }
        }
    }
    if !failed.is_empty() {
        bail!(
            "reap could not delete {} of {} orphan pod(s): {}",
            failed.len(),
            targets.len(),
            failed.join(", ")
        );
    }
    Ok(targets.len())
}

/// Finalize dead-owner claims before the cloud snapshot: killed `exec` runs via `abort_stale_execs`.
/// `force` is `reap --all`. Split from [`reap`] so tests exercise this DB half without a RunPod client.
pub(crate) fn finalize_stale_claims(db: &Db, force: bool) -> Result<ExecReapReport> {
    let report = db.abort_stale_execs(force)?;
    if report.aborted > 0 {
        log(format!(
            "finalized {} stale exec run(s) as aborted",
            report.aborted
        ));
    }
    if report.kept_unknown > 0 {
        log(format!(
            "kept {} exec run(s) protected because owner liveness could not be proven dead; use reap --all only for explicit force cleanup",
            report.kept_unknown
        ));
    }
    Ok(report)
}
