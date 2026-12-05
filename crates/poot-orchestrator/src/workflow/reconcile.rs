//! Reconciling the database with the pods the provider lists, and reaping.

use std::collections::BTreeSet;

use super::{
    Clock, Context, Db, ExecReapReport, ExpiredWarm, HaltKind, INTENT_POLL, LISTING_GRACE_SECS,
    Pod, PodApi, ReapProtection, Result, anyhow, bail, created_within_listing_grace,
    delete_pod_confirmed, is_unauthorized, iso_from_secs, log, now_secs, reap_targets,
    resolve_intents,
};

/// What one [`reconcile`] changed.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ReconcileReport {
    /// Kept-warm pods past their window, deleted at RunPod.
    pub(crate) warm_pods_deleted: Vec<String>,
    /// Pods the DB called live that RunPod no longer lists, now `terminated`.
    pub(crate) pods_gone: Vec<String>,
}

/// The periodic pass (`poot-orchestrator reconcile`, which a timer runs with no session): delete the kept-warm
/// pods whose window has ended, record the pods RunPod no longer lists (resolving due create intents), and delete
/// any ledger pod marked `reaping` (such as a pod whose create resolved after its run ended or died without
/// arming a pod-side TTL, or after its intent closed `absent`). Neither half is skipped because another failed.
pub(crate) fn reconcile<P: PodApi + ?Sized>(db: &Db, rp: &P) -> Result<ReconcileReport> {
    let deleted = delete_expired_warm_pods(db, now_secs(), |id| delete_pod_confirmed(rp, id));
    let gone = record_gone_pods(db, rp);
    let reaping = delete_reaping_ledger_pods(db, now_secs(), |id| delete_pod_confirmed(rp, id));
    let mut errors = Vec::new();
    let warm_pods_deleted = match deleted {
        Ok(ids) => ids,
        Err(e) => {
            errors.push(e);
            Vec::new()
        }
    };
    let pods_gone = match gone {
        Ok(ids) => ids,
        Err(e) => {
            errors.push(e);
            Vec::new()
        }
    };
    if let Err(e) = reaping {
        errors.push(e);
    }
    let mut iter = errors.into_iter();
    if let Some(mut first) = iter.next() {
        for next in iter {
            first = first.context(format!("and {next:#}"));
        }
        return Err(first);
    }
    Ok(ReconcileReport {
        warm_pods_deleted,
        pods_gone,
    })
}

/// [`reconcile`] as the CLI runs it. Without a RunPod client nothing can be deleted, which for a kept-warm pod
/// past its window or a ledger pod marked `reaping` is a failed delete like any other.
pub(crate) fn cmd_reconcile<P: PodApi>(db: &Db, rp: Result<P>) -> Result<()> {
    let rp = match rp {
        Ok(rp) => rp,
        Err(no_api) => {
            let now = now_secs();
            let warm_err = delete_expired_warm_pods(db, now, |id| {
                Err(anyhow!("no delete of pod {id} could be sent: {no_api:#}"))
            });
            let reaping_err = delete_reaping_ledger_pods(db, now, |id| {
                Err(anyhow!("no delete of pod {id} could be sent: {no_api:#}"))
            });
            warm_err?;
            reaping_err?;
            return Err(no_api.context("reconcile cannot reach RunPod, so it deleted nothing"));
        }
    };
    let report = reconcile(db, &rp)?;
    log(format!(
        "reconciled: {} kept-warm pod(s) past their window deleted, {} pod(s) recorded gone",
        report.warm_pods_deleted.len(),
        report.pods_gone.len()
    ));
    Ok(())
}

/// Delete every ledger-backed pod marked `reaping` whose `DELETE` has not yet been confirmed (for example, an
/// unresolved create adopted after its run ended or died without arming a pod-side TTL, or a pod that appeared
/// after its intent closed `absent`). A failed delete latches a `teardown` halt when the ledger still counts the
/// pod as live, and leaves the `reaping` status so the next pass retries by id.
pub(crate) fn delete_reaping_ledger_pods(
    db: &Db,
    now: i64,
    delete: impl Fn(&str) -> Result<()>,
) -> Result<Vec<String>> {
    let mut deleted = Vec::new();
    let mut failed = Vec::new();
    for pod_id in db.reaping_ledger_pods()? {
        log(format!(
            "deleting pod {pod_id}: marked reaping in the ledger with no confirmed delete"
        ));
        match delete(&pod_id) {
            Ok(()) => {
                db.pod_confirmed_deleted(&pod_id, now)?;
                deleted.push(pod_id);
            }
            Err(e) => {
                let detail = format!("marked reaping, it may still be billing: {e:#}");
                let gone = db.spend_atomically(|| {
                    let gone = db.spend_pod_is_gone(&pod_id)?;
                    if !gone {
                        db.latch_teardown_halt(&pod_id, &detail, now)?;
                    }
                    Ok(gone)
                })?;
                if gone {
                    log(format!(
                        "pod {pod_id} is already recorded gone, so its failed delete halts nothing; the next pass \
                         tries again: {e:#}"
                    ));
                    continue;
                }
                log(format!(
                    "SPEND HALT ({}): pod {pod_id} could not be deleted: {detail}. Creates stay refused until the \
                     owner runs `poot-orchestrator halt --clear <id> --reason <text>`; running pods are left alone",
                    HaltKind::Teardown
                ));
                failed.push(format!("pod {pod_id}: {detail}"));
            }
        }
    }
    if !failed.is_empty() {
        bail!(
            "{} reaping ledger pod(s) were not deleted, and the spend halt is latched: {}",
            failed.len(),
            failed.join("; ")
        );
    }
    Ok(deleted)
}

/// Delete every pod whose keep-warm window has ended by `now`, through `delete`. The one place an expired warm pod
/// is deleted: the timer's [`reconcile`] and every [`reap`] run it. Nobody can adopt such a pod, so its owner's
/// liveness does not matter.
///
/// Only a pod this database can show it created (its spend ledger holds the create) is deleted; another warm row is
/// closed and its pod left to `reap` (POOT-ADR-0121 Q9). A delete that fails latches a `teardown` halt, which
/// refuses creates and deletes nothing else, keeps the row, so the next pass tries again, and is returned as an
/// error after every pod has been tried. A pod already gone counts as deleted. When a delete fails for a pod the
/// ledger already has as gone (it removed itself, another process deleted it, or a list omitted it) nothing is
/// latched and the row is kept: only a delete that succeeds, a 404 included, closes it.
pub(crate) fn delete_expired_warm_pods(
    db: &Db,
    now: i64,
    delete: impl Fn(&str) -> Result<()>,
) -> Result<Vec<String>> {
    let mut deleted = Vec::new();
    let mut failed = Vec::new();
    for warm in db.expired_warm_execs(&iso_from_secs(now))? {
        let ExpiredWarm {
            run_id,
            pod_id,
            warm_until,
            ..
        } = &warm;
        if !warm.created_here {
            log(format!(
                "pod {pod_id} (kept warm by {run_id} until {warm_until}) has no create in the spend ledger, so it is \
                 not deleted automatically; closing the record and leaving the pod to `reap`"
            ));
            db.close_expired_warm(&warm)?;
            continue;
        }
        log(format!(
            "deleting pod {pod_id}: the window {run_id} kept it warm for ended at {warm_until}"
        ));
        match delete(pod_id) {
            Ok(()) => {
                db.pod_confirmed_deleted(pod_id, now)?;
                db.close_expired_warm(&warm)?;
                deleted.push(pod_id.clone());
            }
            Err(e) => {
                let detail = format!(
                    "kept warm by {run_id} until {warm_until}, it may still be billing: {e:#}"
                );
                // The ledger is read again under the write lock the latch is written under.
                let gone = db.spend_atomically(|| {
                    let gone = db.spend_pod_is_gone(pod_id)?;
                    if !gone {
                        db.latch_teardown_halt(pod_id, &detail, now)?;
                    }
                    Ok(gone)
                })?;
                if gone {
                    log(format!(
                        "pod {pod_id} is already recorded gone, so its failed delete halts nothing; the next pass \
                         tries again: {e:#}"
                    ));
                    continue;
                }
                log(format!(
                    "SPEND HALT ({}): pod {pod_id} could not be deleted: {detail}. Creates stay refused until the \
                     owner runs `poot-orchestrator halt --clear <id> --reason <text>`; running pods are left alone",
                    HaltKind::Teardown
                ));
                failed.push(format!("pod {pod_id}: {detail}"));
            }
        }
    }
    if !failed.is_empty() {
        bail!(
            "{} kept-warm pod(s) past their window were not deleted, and the spend halt is latched: {}",
            failed.len(),
            failed.join("; ")
        );
    }
    Ok(deleted)
}

/// Bring the state DB in line with RunPod: every pod record not `terminated` that a SUCCESSFUL list does not show
/// (and that is older than the listing grace) is recorded `terminated`. DB only: it never deletes anything at
/// RunPod. A failed list is an error and changes nothing, so an outage cannot make every live pod read gone. The
/// clock is read before the list: a pod created after it is inside the grace.
pub(crate) fn record_gone_pods<P: PodApi + ?Sized>(db: &Db, rp: &P) -> Result<Vec<String>> {
    let now = now_secs();
    let pods = rp
        .list_pods()
        .inspect_err(|e| {
            if is_unauthorized(e) {
                let _ = db.latch_halt(
                    HaltKind::Key,
                    &format!("Runpod answered 401 on list_pods: {e:#}"),
                    now,
                );
            }
        })
        .context("reconcile could not list RunPod pods, so it recorded no pod gone")?;
    reconcile_listed(db, &pods, now)
}

/// [`record_gone_pods`] against a list the caller already read successfully at `now` (`reap` shares its own). It
/// first resolves the create intents the list is late enough to judge: a pod it adopts is recorded before the
/// gone pods are looked for. Returns the pods newly recorded gone.
pub(crate) fn reconcile_listed(db: &Db, pods: &[Pod], now: i64) -> Result<Vec<String>> {
    resolve_intents(db, pods, now)?;
    let listed: std::collections::HashSet<&str> = pods.iter().map(|p| p.id.as_str()).collect();
    let mut gone = Vec::new();
    // The listing grace counts from when a pod was first known. For a pod of the ledger that is when its
    // create's outcome was recorded, not when the create was sent: an adopted pod is minutes old by then, and
    // this list may have been requested before another observer's list showed it. The records are read before
    // the ledger: one commit writes both, so a record seen here has its ledger row in the second read.
    let records = db.live_pods()?;
    let just_known: std::collections::HashSet<String> = db
        .spend_live_pods()?
        .into_iter()
        .filter(|pod| pod.known_at > now - LISTING_GRACE_SECS)
        .map(|pod| pod.pod_id)
        .collect();
    for pod in records {
        if listed.contains(pod.id.as_str())
            || just_known.contains(&pod.id)
            || created_within_listing_grace(&pod.created_at, now)
        {
            continue;
        }
        if db.mark_pod_gone(&pod.id)? {
            log(format!(
                "pod {} ({}) is no longer listed at RunPod: recorded terminated",
                pod.id, pod.status
            ));
            gone.push(pod.id);
        }
    }
    // The spend ledger follows the same rule: a pod a successful list no longer shows is gone and stops accruing.
    for pod in db.spend_live_pods()? {
        if !listed.contains(pod.pod_id.as_str()) && pod.known_at <= now - LISTING_GRACE_SECS {
            db.spend_pod_deleted(&pod.pod_id, now)?;
        }
    }
    Ok(gone)
}

/// Delete the kept-warm pods past their window, then terminate this state database's orphan pods. Returns how
/// many the API confirmed deleted; a pod it would not delete is an error after every target has been tried.
pub(crate) fn reap<P: PodApi + ?Sized>(db: &Db, rp: &P, force: bool) -> Result<usize> {
    let expired = delete_expired_warm_pods(db, now_secs(), |id| delete_pod_confirmed(rp, id));
    // Finalize killed exec rows next, only once their owner process is provably gone: a concurrent
    // exec may be provisioning in the same DB. `--all` overrides. Split into a helper so the DB half is
    // testable without a RunPod client.
    finalize_stale_claims(db, force)?;
    let pass = delete_listed(
        db,
        rp,
        &list_for_reap(rp).inspect_err(|e| {
            if is_unauthorized(e) {
                let _ = db.latch_halt(
                    HaltKind::Key,
                    &format!("Runpod answered 401 on list_pods: {e:#}"),
                    now_secs(),
                );
            }
        })?,
        force,
    )?;
    let expired = expired?;
    if !pass.failed.is_empty() {
        bail!(
            "reap could not delete {} of {} orphan pod(s): {}",
            pass.failed.len(),
            pass.failed.len() + pass.confirmed.len(),
            pass.failed.join(", ")
        );
    }
    Ok(expired.len() + pass.confirmed.len())
}

/// A successful pod list and the time its request was sent.
struct Listing {
    pods: Vec<Pod>,
    listed_at: i64,
}

fn list_for_reap<P: PodApi + ?Sized>(rp: &P) -> Result<Listing> {
    let listed_at = now_secs();
    // Reap is the leak safety net, so a listing failure means orphans were not reaped either.
    let pods = rp.list_pods().context(
        "reap could not list RunPod pods, so it ALSO could not verify or terminate orphan pods right \
         now - any pod still running keeps billing. Check pods directly (RunPod dashboard, or the \
         RunPod API / `list-pods` MCP tool) as soon as credentials/connectivity are restored, and \
         delete any orphan by hand",
    )?;
    Ok(Listing { pods, listed_at })
}

/// What one pass over a listing did: the pods the API confirmed deleted, and those it would not delete.
struct ReapPass {
    confirmed: Vec<String>,
    failed: Vec<String>,
}

/// Delete every orphan of `listing`. Each non-forced target is taken in its own transaction before its
/// `DELETE` is sent ([`Db::take_orphan_pod`]), so a pod another process claimed since [`Db::reap_protection`]
/// was read is left alone and no claim can take the pod while the delete is at RunPod. A refused delete does
/// not stop the pass.
fn delete_listed<P: PodApi + ?Sized>(
    db: &Db,
    rp: &P,
    listing: &Listing,
    force: bool,
) -> Result<ReapPass> {
    let pods = &listing.pods;
    // The cloud snapshot must come first: a pod created after it cannot be in `targets`, and a pod
    // already visible is protected by the later DB snapshot (its open create intent, or the run it
    // became the pod of). Reading ids before `list_pods` caused the card 149 / 266 incident.
    // Recording the gone pods first keeps the orphan pass off rows RunPod no longer has.
    reconcile_listed(db, pods, listing.listed_at)?;
    let protection = if force {
        ReapProtection::default()
    } else {
        db.reap_protection()?
    };
    let owner = db.pod_owner_prefix()?;
    let targets = reap_targets(pods, &owner, &protection, force);
    let mut pass = ReapPass {
        confirmed: Vec::new(),
        failed: Vec::new(),
    };
    for id in &targets {
        if force {
            // Only a forced pass reaches a pod whose create is unresolved. It was rented, so it goes into the
            // ledger before it is deleted: the money it billed is accounted for.
            let listed = pods.iter().find(|pod| &pod.id == id);
            for intent in db.open_intents()? {
                if let Some(pod) = listed.filter(|pod| pod.name == owner.intent_name(intent.id)) {
                    let price = pod
                        .cost_per_hr
                        .filter(|cost| *cost > 0.0)
                        .unwrap_or(intent.rate);
                    db.intent_created(intent.id, id, price, now_secs())?;
                }
            }
            db.fence_pod_reaping(id)?;
        } else if !db.take_orphan_pod(id)? {
            log(format!(
                "pod {id} became protected since the list was read; leaving it alone"
            ));
            continue;
        }
        log(format!("reaping orphan pod {id}"));
        match delete_pod_confirmed(rp, id) {
            Ok(()) => {
                db.pod_confirmed_deleted(id, now_secs())?;
                pass.confirmed.push(id.clone());
            }
            Err(e) => {
                log(format!("  {e:#}"));
                pass.failed.push(id.clone());
            }
        }
    }
    Ok(pass)
}

/// `halt --now`: delete every pod of this database, listed or still to appear. Before the first list, and
/// again before each later one, it sends a DELETE by id for every pod in the ledger with no confirmed DELETE
/// (`ledger.delete_confirmed = 0`), even if an earlier `status`, `reconcile`, or interrupted `halt --now`
/// already recorded an omitted pod as gone (`deleted_at IS NOT NULL`): a list omission never stands in for a
/// confirmed DELETE (a 404 counts). A create with no known outcome may have rented a pod nobody has seen. So
/// it goes on until every ledger pod has a confirmed DELETE, a pass over a fresh list deletes all it targets,
/// the ledger has no live pod and no intent is open. Deleted pod ids are deduplicated across by-id and list
/// passes so one pod is never counted twice. Only a first list that fails returns early, after those first
/// deletes, naming any pod not confirmed. Every later failure, a refused delete included, is logged and tried
/// again.
pub(crate) fn halt_now<P: PodApi + ?Sized>(db: &Db, rp: &P, clock: &dyn Clock) -> Result<usize> {
    let mut unconfirmed = BTreeSet::new();
    let mut deleted = BTreeSet::new();
    delete_known(db, rp, &mut unconfirmed, &mut deleted);
    let first = list_for_reap(rp).map_err(|e| {
        if unconfirmed.is_empty() {
            e
        } else {
            let ids: Vec<&str> = unconfirmed.iter().map(String::as_str).collect();
            e.context(format!(
                "these pods are not confirmed deleted and may still be billing: {}",
                ids.join(", ")
            ))
        }
    })?;
    let mut listing = Some(first);
    loop {
        match halt_pass(db, rp, listing.as_ref(), &mut unconfirmed, &mut deleted) {
            Ok(true) => return Ok(deleted.len()),
            Ok(false) => {}
            Err(e) => log(format!("  {e:#}")),
        }
        log(format!(
            "not everything is deleted yet; looking again in {}s",
            INTENT_POLL.as_secs()
        ));
        clock.sleep(INTENT_POLL);
        delete_known(db, rp, &mut unconfirmed, &mut deleted);
        listing = list_for_reap(rp)
            .inspect_err(|e| log(format!("  {e:#}")))
            .ok();
    }
}

/// Add every ledger pod with `delete_confirmed = 0` to `unconfirmed`. Returns the read error so [`halt_pass`]
/// never reconciles or declares completion when the ledger could not be read.
fn remember_unconfirmed(db: &Db, unconfirmed: &mut BTreeSet<String>) -> Result<()> {
    unconfirmed.extend(db.spend_unconfirmed_pods()?);
    Ok(())
}

/// DELETE by id every pod the ledger created that has not had a confirmed DELETE (`delete_confirmed = 0`), plus
/// any pod seen earlier whose confirmation write has not committed yet. It needs no list and nothing of the
/// database but the ledger, and an id comes only from there: the pods this database's creates rented.
fn delete_known<P: PodApi + ?Sized>(
    db: &Db,
    rp: &P,
    unconfirmed: &mut BTreeSet<String>,
    deleted: &mut BTreeSet<String>,
) {
    if let Err(e) = remember_unconfirmed(db, unconfirmed) {
        log(format!("  the ledger could not be read: {e:#}"));
    }
    unconfirmed.retain(|id| match delete_pod_confirmed(rp, id) {
        Ok(()) => {
            deleted.insert(id.clone());
            if let Err(e) = db.pod_confirmed_deleted(id, now_secs()) {
                log(format!(
                    "  pod {id} is deleted but not recorded so yet: {e:#}"
                ));
                return true;
            }
            false
        }
        Err(e) => {
            log(format!("  {e:#}"));
            true
        }
    });
}

/// One pass of [`halt_now`] over `listing`: delete what it shows, and say whether nothing is left. Without a
/// list or a readable ledger there is no saying so.
fn halt_pass<P: PodApi + ?Sized>(
    db: &Db,
    rp: &P,
    listing: Option<&Listing>,
    unconfirmed: &mut BTreeSet<String>,
    deleted: &mut BTreeSet<String>,
) -> Result<bool> {
    // Propagate any ledger read failure here so nothing is reconciled over an unreadable ledger.
    remember_unconfirmed(db, unconfirmed)?;
    finalize_stale_claims(db, true)?;
    let listed_clean = match listing {
        Some(listing) => {
            let pass = delete_listed(db, rp, listing, true)?;
            for id in &pass.confirmed {
                deleted.insert(id.clone());
                unconfirmed.remove(id);
            }
            pass.failed.is_empty()
        }
        None => false,
    };
    // A pod this pass adopted and could not delete is remembered too.
    remember_unconfirmed(db, unconfirmed)?;
    // The intents first: one that closes between the two reads has put its pod in the ledger.
    let open = db.open_intents()?.len();
    let live = db.spend_live_pods()?.len();
    let unconfirmed_in_db = db.spend_unconfirmed_pods()?.len();
    let remaining_unconfirmed = unconfirmed.len().max(unconfirmed_in_db);
    if open > 0 || live > 0 || remaining_unconfirmed > 0 {
        log(format!(
            "{remaining_unconfirmed} ledger pod(s) with no confirmed delete, {live} live in the ledger, {open} \
             create(s) with no known outcome"
        ));
    }
    Ok(listed_clean && open == 0 && live == 0 && unconfirmed_in_db == 0 && unconfirmed.is_empty())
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
