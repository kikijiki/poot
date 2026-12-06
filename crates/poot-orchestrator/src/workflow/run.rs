//! `run`: one sweep from resolving the run to finalizing it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    ClaimRefused, Clock, Context, Cursor, Db, DigestResolver, Duration, ExecOwner, Healing,
    LocalFault, Model, Offer, Outcome, OwnerLiveness, PROVISION_POLL_INTERVAL, Path, PodApi,
    PodClaim, PodCreate, PodState, RegistryV2Resolver, Replacement, Result, Resume, Run, RunArgs,
    RunPod, SSH_GRACE, Scratch, SessionPlan, SpendGuard, SpendLimits, SystemClock, SystemTime,
    TICK_INTERVAL, Ticker, UNIX_EPOCH, Unrecoverable, Watch, bail, build_poot_runner,
    delete_pod_confirmed, expand_tilde, gather, hardware, heal, iso_from_secs, log, log_taken_from,
    logs_dir, now_secs, offered_pod, over_price_cap, parse_manifest_models, patchelf_for_pod,
    pin_image, pod_state, postprocess, provision, ready_pod, reap, repo_root, resolve_open_intents,
    results_dir, resume_decision, runpod_api_key, select_models, set_log_sink, settle_spend,
    setup_pod, sh, spend_session, ssh, stop_sweep_command, sweep, sweep_pod_ttl, sweep_run_id,
    terminate_recorded_pod, wait_for_ssh_endpoint, warn_unresolved_creates,
};

pub(crate) fn cmd_run(db: Db, state_db: String, a: RunArgs) -> Result<()> {
    // Refuse a plan with no burn limit before the (long) build. A dry run rents nothing, so it needs none.
    if !a.dry_run {
        a.spend.max_burn(a.max_price_per_hour)?;
    }
    let repo = repo_root()?;
    // models
    let manifest_path = repo.join("benchmarks").join("manifest.toml");
    let manifest = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let all = parse_manifest_models(&manifest)?;
    let models = select_models(&all, a.models.as_deref())?;
    if models.is_empty() {
        bail!("no models selected");
    }
    log(format!(
        "models: {:?}",
        models.iter().map(|m| &m.id).collect::<Vec<_>>()
    ));
    // Refused here, before anything is built or rented (and by `--dry-run`).
    if let Some(set) = a.extend_set.as_deref() {
        extension_set(&results_dir()?, set, &models)?;
    }

    // Build the poot runner locally, always (cheap; a resume picks up local fixes).
    let sha = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "--short", &a.git_ref])
            .current_dir(&repo),
        "git rev-parse",
    )?
    .trim()
    .to_string();
    let scratch = Scratch::new("run")?;
    let poot_bin = match &a.poot_bin {
        // patchelf a prebuilt binary too: a nix-built one would fail execve on the pod (missing nix loader).
        Some(p) => patchelf_for_pod(Path::new(p), &scratch)?,
        None => build_poot_runner(&a.git_ref, &sha, &scratch)?,
    };
    log(format!(
        "poot runner: {} (ref {} = {sha})",
        poot_bin.display(),
        a.git_ref
    ));

    if a.dry_run {
        log("--dry-run: built + validated; not touching RunPod. Done.");
        return Ok(());
    }

    // The image is pinned to a digest before any run row or pod exists: the pod is created from the digest and the
    // sweep records it in `env.json`, so a result names the image it ran.
    let a = pin_run_image(&RegistryV2Resolver::new()?, a)?;
    let key = runpod_api_key()?;
    let SweepSession {
        rp,
        ticker,
        run,
        endpoint,
    } = open_sweep_session(&db, &state_db, &key, crate::runpod::BASE, &a, &models, &sha)?;
    // Tee progress to a log file for the dashboard and `logs`.
    set_log_sink(&logs_dir().join(format!("{}.log", run.id)));

    // Card 230: tear down this run's pod on SIGINT/SIGTERM, then exit. Otherwise a killed sweep leaks
    // its pod: the inline `teardown_pod` below only runs on the run_phases Ok/Err arms, and `reap`
    // excludes a killed sweep's pod because its run row stays non-terminal. `ctrlc` runs the handler on
    // a dedicated thread, so the DB read and network delete are safe. Best-effort; failures fall back to
    // resume / `reap --all` / manual delete. `--keep-pod` is honored. The pod id is read from a fresh Db
    // connection because it is only known after provisioning.
    let finalized = Arc::new(AtomicBool::new(false));
    {
        let state_db = state_db.clone();
        let key = key.clone();
        let run_id = run.id.clone();
        let keep_pod = a.keep_pod;
        let finalized = Arc::clone(&finalized);
        if let Err(e) = ctrlc::set_handler(move || {
            run_signal_handler(&finalized, &state_db, &run_id, keep_pod, || {
                RunPod::new(key.clone())
            });
            std::process::exit(130);
        }) {
            log(format!(
                "could not install SIGINT/SIGTERM teardown handler ({e}); a kill will leak this run's pod \
                 until `reap --force` or manual delete"
            ));
        }
    }

    let mut guard = RunGuard {
        state_db: state_db.clone(),
        key: key.clone(),
        base: crate::runpod::BASE.to_string(),
        run_id: run.id.clone(),
        keep_pod: a.keep_pod,
        armed: true,
    };
    // Zombies of earlier processes are cleaned up now that this run has its pod or resumed run.
    gc_zombies(&db);
    gc_orphan_partials(&db);
    // Supervise the run: a lost pod is replaced and only the missing cells are run again; the run ends when it
    // is done, when the user bounds it, or on an error waiting cannot fix. Teardown always follows.
    let cursor = Cursor::default();
    let mut live = LiveRun {
        db: &db,
        rp: &rp,
        run: &run,
        models: &models,
        scratch: &scratch,
        a: &a,
        endpoint,
        cursor: &cursor,
        clock: SystemClock::start(),
    };
    let result = heal::supervise(&mut live, &cursor, a.max_replacements);
    // With --keep-pod the pod is released to idle for a later run to adopt; otherwise it is terminated. A failure of
    // this machine (not the pod) keeps the pod too: it may hold the only copy of the results.
    let keep_pod = keep_pod_after(&result, a.keep_pod);
    if keep_pod
        && !a.keep_pod
        && let Some((host, port)) = &live.endpoint
    {
        log(format!(
            "the pod is kept (released to idle) so the results can be pulled by hand; pull the sets with:\n{}",
            ssh::pull_hint(
                &a.ssh_key,
                host,
                *port,
                &format!("{}/run-*", gather::POD_RESULTS),
                &format!("{}/", results_dir()?.display())
            )
        ));
    }
    let pid = run.pod_id_now(&db);
    // A run whose supervision ended is only DONE when every requested model has all its valid sets.
    let incomplete = match &result {
        Ok(Outcome::Done) => incomplete_models(&run, &models, &results_dir()?, &db)?,
        _ => None,
    };
    let status = match (&result, &incomplete) {
        (Ok(Outcome::Done), None) => "done".to_string(),
        (Ok(Outcome::Done), Some(missing)) => {
            log(format!("run incomplete: {missing}"));
            format!("incomplete: {missing}")
        }
        (Ok(Outcome::Cancelled(why)), _) => {
            log(format!("run cancelled: {why}"));
            "cancelled".to_string()
        }
        (Err(e), _) => {
            log(format!("run failed: {e:#}"));
            "failed".to_string()
        }
    };
    let finished = finish_run(&db, &rp, &run.id, pid.as_deref(), keep_pod, &status);
    let finished = settle_finished_run(
        finished,
        &finalized,
        &mut guard,
        &rp,
        ticker,
        &SystemClock::start(),
    );
    if let Err(teardown_error) = finished {
        return Err(match result {
            Ok(_) => teardown_error,
            Err(e) => teardown_error.context(format!("the run also failed: {e:#}")),
        });
    }
    match result {
        Ok(Outcome::Done) => match incomplete {
            None => {
                log("DONE");
                Ok(())
            }
            Some(missing) => bail!("run incomplete: {missing}"),
        },
        Ok(Outcome::Cancelled(why)) => bail!("run cancelled: {why}"),
        Err(e) => Err(e),
    }
}

/// The requested models that lack valid sets, as `model valid/requested` joined by commas, or `None` when each
/// has all of its repeats under `results`. A set recorded as failed is not a valid one.
pub(super) fn incomplete_models(
    run: &Run,
    models: &[Model],
    results: &Path,
    db: &Db,
) -> Result<Option<String>> {
    let mut missing = Vec::new();
    for m in models {
        let dirs = run.model_snapshot_dirs(&sweep_run_id(db, run, &m.id)?);
        let valid = dirs
            .iter()
            .filter(|dir| gather::local_set(results, dir).is_some())
            .count();
        if valid < dirs.len() {
            missing.push(format!("{} {valid}/{}", m.id, dirs.len()));
        }
    }
    Ok((!missing.is_empty()).then(|| missing.join(", ")))
}

/// Does the run's pod outlive it? With `--keep-pod`, and after a failure of this machine ([`LocalFault`]): then the
/// pod is fine and may hold results that were not copied.
pub(super) fn keep_pod_after(result: &Result<Outcome>, keep_pod: bool) -> bool {
    keep_pod || matches!(result, Err(e) if e.downcast_ref::<LocalFault>().is_some())
}

/// A run that is being interrupted (SIGINT/SIGTERM, a panic, an early return): delete or release its pod and
/// record it `cancelled`. The pod `DELETE` is sent before any SQLite write so a contending database writer
/// cannot delay teardown by `busy_timeout`. A pod the API will not delete is logged and left to `reap`, which
/// takes it as soon as its run is terminal; the run is `cancelled` either way, never left looking busy.
pub(crate) fn finalize_on_signal<P: PodApi + ?Sized>(
    db: &Db,
    pods: &P,
    run_id: &str,
    keep_pod: bool,
) -> Result<()> {
    let pod_id = db.pod_id_for_run(run_id)?;
    let deleted = match (&pod_id, keep_pod) {
        (Some(pid), false) => match delete_pod_confirmed(pods, pid) {
            Ok(()) => true,
            Err(e) => {
                log(format!("  {e:#}"));
                false
            }
        },
        _ => false,
    };
    warn_unresolved_creates(db, run_id);
    if let Some(pid) = &pod_id {
        if keep_pod {
            db.release_pod(pid)?;
        } else if deleted {
            db.pod_confirmed_deleted(pid, now_secs())?;
        }
    }
    db.set_status(run_id, "cancelled")
}

/// Why a run that ended without finishing is shown greyed on the dashboard.
pub(crate) const ABANDONED_REASON: &str = "owner exited without finalizing";

/// How [`close_left_run`] ended.
enum LeftRun {
    /// The run is closed.
    Closed,
    /// Another process took, finished or changed the run since the caller read it: nothing was touched.
    Changed,
    /// Its pod was not ended: the run is as it was.
    Kept(anyhow::Error),
}

/// Close `run`, a sweep the caller read as unfinished and recorded as `recorded`'s, as `status`, once `end_pod` has
/// ended the pod it records, if it records one. RunPod may have been asked about the pod since that read, so the run
/// is first taken for `owner` by a compare-and-swap on what was read ([`Db::swap_run_owner`]): a process that has
/// claimed the run or its pod since keeps both. From the take on the run is this live process's, so nothing claims it
/// or its pod while `end_pod` is at RunPod. When `end_pod` fails the run is handed back, to be taken again.
fn close_left_run(
    db: &Db,
    run: &Run,
    recorded: &ExecOwner,
    owner: &ExecOwner,
    status: &str,
    end_pod: impl FnOnce(&str) -> Result<()>,
) -> Result<LeftRun> {
    let pod = run.pod_id.as_deref();
    if !db.swap_run_owner(&run.id, pod, recorded, owner)? {
        log(format!(
            "run {} changed meanwhile; leaving it and its pod alone",
            run.id
        ));
        return Ok(LeftRun::Changed);
    }
    if let Some(pid) = pod
        && let Err(e) = end_pod(pid)
    {
        // A failed hand-back must not hide that the pod was not ended and may still bill.
        if let Err(back) = db.swap_run_owner(&run.id, pod, owner, recorded) {
            return Err(e.context(format!(
                "run {} could not be handed back ({back:#}), and its pod was not ended",
                run.id
            )));
        }
        return Ok(LeftRun::Kept(e));
    }
    db.set_status(&run.id, status)?;
    Ok(LeftRun::Closed)
}

/// Abandon the unfinished sweeps nobody drives any more: owner provably dead, and nothing to resume onto
/// (no pod, or RunPod says it is gone) or older than the resume window (its pod, if alive, is terminated).
/// A run with a live, unknown or unrecorded owner is never touched, nor a dead-owner run whose pod is alive
/// inside the window (a matching `run` reattaches to it), nor a run whose pod RunPod cannot be asked about, nor one
/// another process takes while this pass reads ([`close_left_run`]).
pub(crate) fn abandon_zombies<P: PodApi + ?Sized>(
    db: &Db,
    pods: Option<&P>,
    now_epoch_s: u64,
    window_s: u64,
    liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
) -> Result<usize> {
    let owner = ExecOwner::current().context("claim run owner identity")?;
    let mut abandoned = 0;
    for (run, recorded) in db.unfinished_sweeps()? {
        let Some(gone) = recorded.filter(|o| liveness(o) == OwnerLiveness::Dead) else {
            continue;
        };
        let too_old = run
            .id
            .strip_prefix("run-")
            .and_then(|rest| rest.split('-').next())
            .and_then(|secs| secs.parse::<u64>().ok())
            .is_some_and(|started| now_epoch_s.saturating_sub(started) > window_s);
        // What to delete the run's pod through, when it is alive and past the window.
        let mut delete_through = None;
        if let Some(pid) = &run.pod_id {
            let Some(pods) = pods else { continue };
            match pod_state(pods, pid, true) {
                PodState::Unknown => continue,
                PodState::Gone => {}
                PodState::Ready(..) | PodState::Booting => {
                    if !too_old {
                        continue;
                    }
                    delete_through = Some(pods);
                }
            }
        }
        let closed = close_left_run(
            db,
            &run,
            &gone,
            &owner,
            "abandoned",
            |pid| match delete_through {
                Some(pods) => terminate_recorded_pod(db, pods, pid),
                None => db.set_pod_status(pid, "terminated"),
            },
        )?;
        match closed {
            LeftRun::Closed => {
                log(format!("run {} abandoned: {ABANDONED_REASON}", run.id));
                abandoned += 1;
            }
            LeftRun::Changed => {}
            LeftRun::Kept(e) => log(format!("  {e:#}")),
        }
    }
    Ok(abandoned)
}

/// [`abandon_zombies`] for the CLI: asks RunPod about pods when an API key is set.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy zombie cleanup outside pool scheduler"
)]
pub(crate) fn gc_zombies(db: &Db) {
    let rp = runpod_api_key().ok().and_then(|key| RunPod::new(key).ok());
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Err(e) = abandon_zombies(db, rp.as_ref(), now, RESUME_WINDOW_S, |o| {
        o.local_liveness()
    }) {
        log(format!("zombie cleanup: {e:#}"));
    }
}

/// Remove the live-results mirrors (`results/*.partial`) that no run still in flight is sweeping: a run that
/// crashed or was killed leaves its mirror behind and nothing would ever gather or clear it.
pub(super) fn gc_orphan_partials(db: &Db) {
    let removed = (|| -> Result<Vec<String>> {
        let mut active = Vec::new();
        for id in db.unfinished_run_ids()? {
            active.extend(db.snapshot_dirs(&id)?);
        }
        gather::remove_orphan_partials(&results_dir()?, &active)
    })();
    match removed {
        Ok(names) => names
            .iter()
            .for_each(|name| log(format!("removed orphan live-results mirror {name}"))),
        Err(e) => log(format!("orphan mirrors: {e:#}")),
    }
}

/// Finalizes the run as `cancelled` if `cmd_run` is left any way but the normal end (a panic, an early `?`).
pub(super) struct RunGuard {
    pub(super) state_db: String,
    pub(super) key: String,
    pub(super) base: String,
    pub(super) run_id: String,
    pub(super) keep_pod: bool,
    pub(super) armed: bool,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let (Ok(db), Ok(rp)) = (
            Db::open(&self.state_db),
            RunPod::with_base(self.key.clone(), &self.base),
        ) {
            let _ = finalize_on_signal(&db, &rp, &self.run_id, self.keep_pod);
        }
    }
}

/// Post-run settlement for `cmd_run`: once [`finish_run`] succeeded, disarm signal teardown and [`RunGuard`]
/// before waiting on [`settle_spend`], then stop `ticker`.
pub(super) fn settle_finished_run(
    finished: Result<()>,
    finalized: &AtomicBool,
    guard: &mut RunGuard,
    rp: &SpendGuard<'_>,
    ticker: Ticker,
    clock: &dyn Clock,
) -> Result<()> {
    if finished.is_ok() {
        finalized.store(true, Ordering::SeqCst);
        guard.armed = false;
    }
    settle_spend(rp, clock);
    drop(ticker);
    guard.armed = false;
    finished
}

/// Signal handler body for `cmd_run`: skip [`finalize_on_signal`] once [`finish_run`] has finalized the pod and
/// run status, so a signal during [`settle_spend`] does not delete a `LocalFault` pod, release an adopted
/// `--keep-pod` pod, or overwrite `"done"`.
pub(super) fn run_signal_handler<P: PodApi>(
    finalized: &AtomicBool,
    state_db: &str,
    run_id: &str,
    keep_pod: bool,
    make_rp: impl FnOnce() -> Result<P>,
) {
    if finalized.load(Ordering::SeqCst) {
        log(format!(
            "signal received while settling spend for run {run_id}; run is already finalized"
        ));
        return;
    }
    log(format!(
        "signal received: finalizing run {run_id} as cancelled"
    ));
    match (Db::open(state_db), make_rp()) {
        (Ok(hdb), Ok(hrp)) => {
            if let Err(e) = finalize_on_signal(&hdb, &hrp, run_id, keep_pod) {
                log(format!("  {e:#}"));
            }
        }
        (Ok(hdb), Err(e)) => {
            log(format!(
                "  RunPod client: {e:#}; the pod was not deleted and may still be billing"
            ));
            let _ = hdb.set_status(run_id, "cancelled");
        }
        _ => log("  could not open the state database to finalize the run"),
    }
}

/// Release (`--keep-pod`) or delete the run's pod, then record the run's final `status`. The run and its
/// pod record change only after the API confirms the deletion: if it refuses, both stay live (the next
/// `run` resumes or aborts the run, and `reap` sees the pod as protected) and the error is returned.
pub(super) fn finish_run<P: PodApi + ?Sized>(
    db: &Db,
    pods: &P,
    run_id: &str,
    pod_id: Option<&str>,
    keep_pod: bool,
    status: &str,
) -> Result<()> {
    if let Some(pid) = pod_id {
        if keep_pod {
            log(format!(
                "--keep-pod: releasing pod {pid} to idle (a later run can adopt it)"
            ));
            db.release_pod(pid)?;
        } else {
            log(format!("tearing down pod {pid} (run {status})"));
            terminate_recorded_pod(db, pods, pid)?;
        }
    }
    db.set_status(run_id, status)
}

/// How long after a failed run's start a new run of the same request continues its result set.
pub(super) const RESUME_WINDOW_S: u64 = 24 * 3600;

/// The set id `--extend-set` names, if every model already has a gathered repeat of it under `results`: extending
/// sets that are not here would silently start new ones.
pub(super) fn extension_set(results: &Path, set: &str, models: &[Model]) -> Result<String> {
    for model in models {
        // A run of one repeat names its set without the `-r<N>` suffix.
        let bare = format!("{set}-{}", model.id);
        if !gather::set_is_complete(results, &bare)
            && !(1..=gather::MAX_EXTENDED_REPEATS)
                .any(|n| gather::set_is_complete(results, &format!("{bare}-r{n}")))
        {
            bail!(
                "--extend-set {set}: no gathered set of {} under {} (expected <date>-<gpu>-{}-<time>-r<N>)",
                model.id,
                results.display(),
                model.id
            );
        }
    }
    Ok(set.to_string())
}

/// `a` with its image tag resolved to the digest reference the pods are created from and the run records, so a tag
/// that moves mid-run cannot change the image.
pub(super) fn pin_run_image(resolver: &dyn DigestResolver, mut a: RunArgs) -> Result<RunArgs> {
    let image = pin_image(resolver, &a.image)
        .with_context(|| format!("pin image {} to a digest", a.image))?;
    log(format!("image {} pinned to {image}", a.image));
    a.image = image;
    Ok(a)
}

/// Dead-owner unfinished sweeps of the same request that [`resolve_run`] may resume.
pub(super) fn resumable_candidate_ids(
    db: &Db,
    a: &RunArgs,
    models: &[Model],
    sha: &str,
) -> Result<Vec<String>> {
    let probe = requested_run(a, models, sha, String::new());
    Ok(db
        .resumable_runs(&probe, |o| o.local_liveness())?
        .into_iter()
        .filter(|(candidate, _)| match a.reuse_pod.as_deref() {
            Some(named) => !candidate
                .pod_id
                .as_deref()
                .is_some_and(|held| held != named),
            None => true,
        })
        .map(|(run, _)| run.id)
        .collect())
}

pub(super) struct SweepSession<'a> {
    pub(super) rp: SpendGuard<'a>,
    pub(super) ticker: Ticker,
    pub(super) run: Run,
    pub(super) endpoint: Option<(String, u16)>,
}

/// Start a `run`'s spend session (seeding `SharedPlan` in memory with `PlanScope::Candidates` before [`Ticker::start`],
/// without writing `plan_limits` yet), resolve open create intents, reap orphans, resolve or create the sweep run, and
/// bind `SharedPlan` to `PlanScope::Bound(run.id)` via `bind_plan`.
pub(super) fn open_sweep_session<'a>(
    db: &'a Db,
    state_db: &str,
    key: &str,
    base: &str,
    a: &RunArgs,
    models: &[Model],
    sha: &str,
) -> Result<SweepSession<'a>> {
    let policy = a.spend.policy(
        a.max_price_per_hour,
        sweep_pod_ttl(a, models.len()).saturating_add(Duration::from_secs(a.provision_timeout_s)),
    )?;
    let limits = SpendLimits::for_jobs(u32::try_from(models.len()).unwrap_or(u32::MAX));
    let candidates = resumable_candidate_ids(db, a, models, sha)?;
    // Keeps ticking through setup, downloads and gathers, which the sweep's own probe does not cover.
    let (rp, ticker) = spend_session(
        db,
        state_db,
        RunPod::with_base(key.to_string(), base)?,
        policy,
        limits,
        SessionPlan::Candidates(candidates),
        TICK_INTERVAL,
    )?;
    // A pod whose create has no known outcome is found or ruled out before anything else is done.
    resolve_open_intents(
        db,
        &rp,
        &SystemClock::start(),
        a.give_up_after_min.map(|m| Duration::from_secs(m * 60)),
    )?;
    // Reap orphans from a previous dead run (also finalizes killed exec rows).
    reap(db, &rp, false)?;

    // Resume an in-progress run or create a new one.
    let (run, endpoint) = resolve_run(db, &rp, a, models, sha, PROVISION_POLL_INTERVAL)?;
    if endpoint.is_none() {
        let halts = db.spend_halts()?;
        if !halts.is_empty() {
            let _ = db.set_status(&run.id, "failed");
            return Err(Unrecoverable(format!(
                "run {}: {}",
                run.id,
                crate::runpod::SpendRefusal::Halted(halts),
            ))
            .into());
        }
    }
    rp.bind_plan(&run.id)?;
    Ok(SweepSession {
        rp,
        ticker,
        run,
        endpoint,
    })
}

/// The run a `run` command line asks for, under `id`.
pub(super) fn requested_run(a: &RunArgs, models: &[Model], sha: &str, id: String) -> Run {
    Run {
        id,
        kind: "sweep".into(),
        git_ref: format!("{}={sha}", a.git_ref),
        scenario: a.scenario.clone(),
        repeats: a.repeats,
        models: models.iter().map(|m| m.id.clone()).collect(),
        gpu_types: a.gpu_types.clone(),
        image: a.image.clone(),
        status: "new".into(),
        pod_id: None,
    }
}

/// Resolve which run this `run` operates on, a resumed one or a new one, with the ssh endpoint of the pod it
/// already has, if it has one. Every pod another process left is taken through [`Db::claim_pod`], so it is held for
/// this run's own time, and a dead sweep this does not resume is closed only once taken ([`close_left_run`]).
/// `--reuse-pod` binds a resumed run as much as a new one: this returns that pod or fails, and never a run left to
/// provision. A new run this fails to resolve is closed, so no later `run` resumes it.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy run-id generation outside pool scheduler"
)]
pub(super) fn resolve_run<P: PodCreate + ?Sized>(
    db: &Db,
    rp: &P,
    a: &RunArgs,
    models: &[Model],
    sha: &str,
    poll_interval: Duration,
) -> Result<(Run, Option<(String, u16)>)> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let run = requested_run(a, models, sha, format!("run-{now}-{}", std::process::id()));
    let owner = ExecOwner::current().context("claim run owner identity")?;
    // Another process's run is never touched: only an unfinished run of this same request whose owner process
    // is gone is resumed. A different request, or a live owner, gets this process its own run.
    let provision_window = a.provision_timeout_s.saturating_add(a.ssh_timeout_s);
    let cutoff = iso_from_secs(i64::try_from(now.saturating_sub(provision_window)).unwrap_or(0));
    for (candidate, gone) in db.resumable_runs(&run, |o| o.local_liveness())? {
        let state = match &candidate.pod_id {
            Some(pid) => {
                let within = db
                    .pod_created_at(pid)?
                    .is_none_or(|created| created > cutoff);
                pod_state(rp, pid, within)
            }
            None => PodState::Unknown,
        };
        if let (Some(named), Some(held)) = (&a.reuse_pod, &candidate.pod_id)
            && named != held
            && state != PodState::Gone
        {
            log(format!(
                "run {} holds pod {held}, not the {named} that --reuse-pod names; leaving it alone",
                candidate.id
            ));
            continue;
        }
        let takeover = Takeover {
            db,
            rp,
            a,
            owner: &owner,
        };
        match resume_decision(&candidate, state) {
            Resume::Reattach(h, p) => {
                log(format!(
                    "resuming run {} (reattaching to pod {} at {h}:{p})",
                    candidate.id,
                    candidate.pod_id.as_deref().unwrap_or("?")
                ));
                if takeover.resume_on_its_pod(&candidate, &gone, Some((&h, p)))? {
                    return Ok((candidate, Some((h, p))));
                }
            }
            Resume::Reprovision if a.reuse_pod.is_some() => {
                log(format!("resuming run {} (it has no pod yet)", candidate.id));
                return takeover.take_left_pod(candidate, &gone);
            }
            Resume::Reprovision => {
                let halts = db.spend_halts()?;
                if !halts.is_empty() {
                    return Err(Unrecoverable(format!(
                        "resuming run {}: {}; nothing is rented, run the same command again",
                        candidate.id,
                        crate::runpod::SpendRefusal::Halted(halts),
                    ))
                    .into());
                }
                log(format!(
                    "resuming run {} (no live pod yet; will provision)",
                    candidate.id
                ));
                if !db.swap_run_owner(&candidate.id, None, &gone, &owner)? {
                    return Err(Unrecoverable(format!(
                        "resuming run {}: {}; nothing is rented, run the same command again",
                        candidate.id,
                        ClaimRefused::Changed
                    ))
                    .into());
                }
                return Ok((candidate, None));
            }
            Resume::AbortStale => {
                log(format!(
                    "run {}'s pod is gone per RunPod; aborting it",
                    candidate.id
                ));
                takeover.abort_stale_run(&candidate, &gone)?;
            }
            Resume::AwaitBoot => {
                let pid = candidate.pod_id.as_deref().unwrap_or_default();
                log(format!(
                    "resuming run {}: its pod {pid} is still booting, waiting up to {}s for it",
                    candidate.id, a.provision_timeout_s
                ));
                // Claimed before the wait, so no second process resumes the same run.
                if !takeover.resume_on_its_pod(&candidate, &gone, None)? {
                    continue;
                }
                match wait_for_ssh_endpoint(
                    |id| rp.get_pod(id),
                    pid,
                    Duration::from_secs(a.provision_timeout_s),
                    poll_interval,
                    &SystemClock::start(),
                ) {
                    Ok(endpoint) => return Ok((candidate, Some(endpoint))),
                    Err(e) => {
                        log(format!("  {e}; aborting run {}", candidate.id));
                        takeover.abort_stale_run(&candidate, &owner)?;
                    }
                }
            }
            Resume::Leave => {
                let pid = candidate.pod_id.as_deref().unwrap_or("?");
                return Err(Unrecoverable(format!(
                    "resuming run {}: RunPod could not be asked about its pod {pid}, so the pod may still be alive; \
                     the run and its pod are left as they are and nothing is rented. Run the same command again once \
                     RunPod answers",
                    candidate.id
                ))
                .into());
            }
        }
    }
    db.create_run_with_owner(&run, Some(&owner))?;
    log(format!("created run {}", run.id));
    let id = run.id.clone();
    let takeover = Takeover {
        db,
        rp,
        a,
        owner: &owner,
    };
    takeover.start_new_run(run, models, now).inspect_err(|_| {
        // Left unfinished, the row would be resumed by the next `run` of the request, which would provision.
        if let Err(e) = db.set_status(&id, "failed") {
            log(format!("  run {id} could not be closed: {e:#}"));
        }
    })
}

/// What [`resolve_run`] takes pods for: this process, running `a`.
struct Takeover<'a, P: ?Sized> {
    db: &'a Db,
    rp: &'a P,
    a: &'a RunArgs,
    owner: &'a ExecOwner,
}

impl<P: PodCreate + ?Sized> Takeover<'_, P> {
    /// Finish a run [`resolve_run`] just recorded: name its result set and take it a pod.
    fn start_new_run(
        &self,
        run: Run,
        models: &[Model],
        now: u64,
    ) -> Result<(Run, Option<(String, u16)>)> {
        // A failed or aborted run of the same request in the last day is the one this resumes: its result sets and
        // this run's are one set (`<set>-<model>-rN`), and the repeats already gathered are not run again.
        // `--extend-set` names the sets instead: a finished run's, to which this run adds repeats.
        let set = match self.a.extend_set.as_deref() {
            Some(set) => Some(extension_set(&results_dir()?, set, models)?),
            None => self.db.resumable_set_id(&run, now, RESUME_WINDOW_S)?,
        };
        if let Some(set) = set {
            self.db.set_set_id(&run.id, &set)?;
            log(format!(
                "continuing result set {set}: repeats already gathered are skipped"
            ));
        }
        self.take_left_pod(run, self.owner)
    }

    /// Give `run`, recorded with the owner `recorded`, the pod `--reuse-pod` names, or without it the oldest idle pod
    /// of the run's image that it can take: this skips the image pull and model download (spec 030). With
    /// `--reuse-pod` anything but taking that pod is an error. Without it a pod that cannot be taken is passed over
    /// for the next, and the run provisions when none is left. A pod passed over stays recorded as it was, so `reap`
    /// goes on sparing an idle one; only one RunPod answers is gone ([`Offer::Gone`]) is recorded terminated.
    fn take_left_pod(
        &self,
        mut run: Run,
        recorded: &ExecOwner,
    ) -> Result<(Run, Option<(String, u16)>)> {
        let (db, a) = (self.db, self.a);
        let named = a.reuse_pod.as_deref();
        let live = db.live_pods()?;
        let offered: Vec<_> = match named {
            Some(id) => vec![live.iter().find(|p| p.id == id).ok_or_else(|| {
                Unrecoverable(format!(
                    "--reuse-pod {id}: this state database has no such live pod"
                ))
            })?],
            None => crate::db::idle_pods(&live, &run.image).collect(),
        };
        for pod in offered {
            let passed_over = |why: String| -> Result<()> {
                if named.is_some() {
                    return Err(Unrecoverable(format!("--reuse-pod {}: {why}", pod.id)).into());
                }
                log(format!("idle pod {} not adopted: {why}", pod.id));
                Ok(())
            };
            if over_price_cap(pod.cost_per_hr, a.max_price_per_hour).is_some() {
                passed_over(format!(
                    "it bills {:.2} per hour, over --max-price-per-hour {}",
                    pod.cost_per_hr.unwrap_or_default(),
                    a.max_price_per_hour.unwrap_or_default()
                ))?;
                continue;
            }
            let (host, port) = match offered_pod(self.rp, &pod.id) {
                Offer::Up(host, port) => (host, port),
                Offer::NotNow(why) => {
                    passed_over(why)?;
                    continue;
                }
                Offer::Gone => {
                    passed_over("RunPod says it is gone".into())?;
                    if db.mark_pod_gone(&pod.id)? {
                        log(format!("pod {} is recorded terminated", pod.id));
                    }
                    continue;
                }
            };
            let claim = PodClaim {
                run_id: &run.id,
                recorded,
                owner: self.owner,
                pod_id: &pod.id,
                endpoint: Some((&host, port)),
                warm: None,
            };
            match db.claim_pod(&claim, self.rp.claim_admission())? {
                Ok(aborted) => {
                    log_taken_from(&aborted, &pod.id, &run.id);
                    log(format!(
                        "adopting pod {} for run {} ({host}:{port})",
                        pod.id, run.id
                    ));
                    run.pod_id = Some(pod.id.clone());
                    return Ok((run, Some((host, port))));
                }
                Err(refused) => passed_over(refused.to_string())?,
            }
        }
        Ok((run, None))
    }

    /// Delete the pod of a sweep whose pod is gone, unreachable or past its limit, then abort the run, provided it
    /// is still `recorded`'s with that pod, as this process read it ([`close_left_run`]): a run that changed is left
    /// alone with its pod. If the API refuses the delete the run stays active with its pod recorded, so the next
    /// `run` retries.
    fn abort_stale_run(&self, run: &Run, recorded: &ExecOwner) -> Result<()> {
        let closed = close_left_run(self.db, run, recorded, self.owner, "aborted", |pid| {
            terminate_recorded_pod(self.db, self.rp, pid)?;
            log(format!("  terminated stale pod {pid}"));
            Ok(())
        })?;
        match closed {
            LeftRun::Closed | LeftRun::Changed => Ok(()),
            LeftRun::Kept(e) => Err(e),
        }
    }

    /// Take a dead sweep and its pod over for this process, through the claim that holds the pod for this run's
    /// time. False when the pod is past its limit: it is deleted, as any tick would delete it, and the run aborted,
    /// unless another process took the run meanwhile. Every other refusal is the error, and leaves the run, its owner
    /// and its pod as they were.
    fn resume_on_its_pod(
        &self,
        run: &Run,
        gone: &ExecOwner,
        endpoint: Option<(&str, u16)>,
    ) -> Result<bool> {
        let pod_id = run
            .pod_id
            .as_deref()
            .with_context(|| format!("run {} has no pod to resume on", run.id))?;
        let claim = PodClaim {
            run_id: &run.id,
            recorded: gone,
            owner: self.owner,
            pod_id,
            endpoint,
            warm: None,
        };
        match self.db.claim_pod(&claim, self.rp.claim_admission())? {
            Ok(aborted) => {
                log_taken_from(&aborted, pod_id, &run.id);
                Ok(true)
            }
            Err(ClaimRefused::PastLimit) => {
                log(format!(
                    "run {}'s pod {pod_id} is past the time it may live to: deleting it and aborting the run",
                    run.id
                ));
                self.abort_stale_run(run, gone)?;
                Ok(false)
            }
            Err(refused) => {
                let held = match self.db.spend_live_pod(pod_id)? {
                    Some(pod) => format!(
                        "may live to {}, after which any `run` or `exec` deletes it",
                        iso_from_secs(pod.expires_at)
                    ),
                    None => "has no limit here: delete it on the RunPod dashboard".to_string(),
                };
                let at = endpoint.map_or_else(String::new, |(host, port)| {
                    format!(" Results not gathered yet are on it at {host}:{port}.")
                });
                Err(Unrecoverable(format!(
                    "resuming run {}: it may not take its pod {pod_id}: {refused}. The run and the pod are left as \
                     they are and nothing is rented; the pod {held}.{at} Remove the cause and run the same command \
                     again. A resume asks for its whole time anew (every repeat's --sweep-timeout-s plus 30 minutes, \
                     plus --provision-timeout-s); only if all of that fits what the pod has left does it ask for no \
                     more time",
                    run.id
                ))
                .into())
            }
        }
    }
}

pub(super) fn run_phases(live: &mut LiveRun<'_>) -> Result<()> {
    let (db, rp, run, models, scratch, a, cursor) = (
        live.db,
        live.rp,
        live.run,
        live.models,
        live.scratch,
        live.a,
        live.cursor,
    );
    let (endpoint, clock) = (&mut live.endpoint, &live.clock);
    let ssh_key = expand_tilde(&a.ssh_key);
    // Provision if there is no live endpoint.
    cursor.set(None, "provision");
    if endpoint.is_none() {
        db.set_status(&run.id, "provisioning")?;
        let pubkey = std::fs::read_to_string(expand_tilde(&format!("{}.pub", a.ssh_key)))
            .map_err(|e| Unrecoverable(format!("read SSH public key {}.pub: {e}", a.ssh_key)))?;
        let (pid, host, port) = provision(
            rp,
            a,
            pubkey.trim(),
            &run.id,
            db,
            clock,
            PROVISION_POLL_INTERVAL,
        )?;
        db.set_pod(&run.id, &pid, Some(&host), Some(port))?;
        *endpoint = Some((host, port));
    }
    let pod_id = db
        .pod_id_for_run(&run.id)?
        .with_context(|| format!("run {} has a pod endpoint but records no pod", run.id))?;
    let (host, port) = endpoint.clone().unwrap();
    // This run now holds the pod: record its endpoint and mark it busy (from `provisioning` or `idle`).
    let _ = db.set_pod_endpoint(&pod_id, &host, port);
    let _ = db.assign_pod(&pod_id, &run.id);
    let ep = ssh::Endpoint::new(host, port, ssh_key, scratch.known_hosts());
    cursor.set(None, "ready");
    ready_pod(
        db,
        &pod_id,
        &ep,
        Duration::from_secs(a.ssh_timeout_s),
        sweep_pod_ttl(a, models.len()),
    )?;
    let gpu = ep
        .ssh("nvidia-smi --query-gpu=name --format=csv,noheader")
        .map(|r| r.stdout.trim().to_string())
        .unwrap_or_default();
    log(format!("pod GPU: {gpu}"));
    // An extension adds repeats to sets measured elsewhere: on other hardware they would be another population.
    if let Some(set) = a.extend_set.as_deref() {
        hardware::require_same_hardware(&ep, &results_dir()?, set, models)?;
    }

    db.set_status(&run.id, "setup")?;
    setup_pod(db, run, models, &scratch.runner(), &ep, a, cursor)?;

    db.set_status(&run.id, "sweeping")?;
    let watch = Watch {
        pod_id: Some(&pod_id),
        cursor,
    };
    sweep(db, rp, run, models, &ep, a, &watch)?;

    db.set_status(&run.id, "gathering")?;
    cursor.set(None, "gather");
    gather(db, run, models, &ep)?;

    postprocess()?;
    Ok(())
}

/// The production [`Healing`]: one `run`'s pod, phases and local result sets.
pub(super) struct LiveRun<'a> {
    pub(super) db: &'a Db,
    pub(super) rp: &'a SpendGuard<'a>,
    pub(super) run: &'a Run,
    pub(super) models: &'a [Model],
    pub(super) scratch: &'a Scratch,
    pub(super) a: &'a RunArgs,
    pub(super) endpoint: Option<(String, u16)>,
    pub(super) cursor: &'a Cursor,
    pub(super) clock: SystemClock,
}

impl LiveRun<'_> {
    /// Repeats gathered locally and repeats wanted, over all models.
    fn gathered(&self) -> (usize, usize) {
        let results = results_dir().unwrap_or_default();
        self.models.iter().fold((0, 0), |(have, want), m| {
            let dirs = sweep_run_id(self.db, self.run, &m.id)
                .map(|base| self.run.model_snapshot_dirs(&base))
                .unwrap_or_default();
            (
                have + gather::repeats_present(&results, &dirs).len(),
                want + dirs.len(),
            )
        })
    }
}

impl Healing for LiveRun<'_> {
    fn attempt(&mut self, fresh_pod: bool) -> Result<()> {
        if fresh_pod {
            self.endpoint = None;
        }
        run_phases(self)
    }

    fn pod_reachable(&mut self) -> bool {
        let Some((host, port)) = self.endpoint.clone() else {
            return false;
        };
        let Ok(Some(pid)) = self.db.pod_id_for_run(&self.run.id) else {
            return false;
        };
        let ep = ssh::Endpoint::new(
            host,
            port,
            expand_tilde(&self.a.ssh_key),
            self.scratch.known_hosts(),
        );
        let mut wait = Duration::from_secs(10);
        let mut waited = Duration::ZERO;
        loop {
            if matches!(pod_state(self.rp, &pid, false), PodState::Gone) {
                return false;
            }
            if ep.ssh("true").is_ok_and(|r| r.ok()) {
                return true;
            }
            if waited >= SSH_GRACE {
                return false;
            }
            log(format!(
                "  pod {pid} not answering ssh; retrying in {}s",
                wait.as_secs()
            ));
            #[expect(
                clippy::disallowed_methods,
                reason = "legacy per-run supervision loop; deleted in ADR-0121 stage 3"
            )]
            std::thread::sleep(wait);
            waited += wait;
            wait = (wait * 3 / 2).min(Duration::from_secs(60));
        }
    }

    fn reset_setup(&mut self, model: Option<&str>) -> Result<()> {
        let Some(model) = model else { return Ok(()) };
        self.db.set_model_setup(&self.run.id, model, false)?;
        // The sweep that hit the missing model keeps running on the pod: stop it and drop its log, so the next
        // attempt starts it again after the setup.
        if let Some((host, port)) = self.endpoint.clone() {
            let ep = ssh::Endpoint::new(
                host,
                port,
                expand_tilde(&self.a.ssh_key),
                self.scratch.known_hosts(),
            );
            let _ = ep.ssh(&stop_sweep_command(model));
        }
        Ok(())
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "legacy per-run supervision loop; deleted in ADR-0121 stage 3"
    )]
    fn discard_pod(&mut self, why: Replacement) {
        // A new pod has none of the models: every model's setup is done again before any repeat.
        for m in self.models {
            if let Err(e) = self.db.set_model_setup(&self.run.id, &m.id, false) {
                log(format!("  could not re-arm the setup of {}: {e:#}", m.id));
            }
        }
        let (have, want) = self.gathered();
        let (what, status) = match why {
            Replacement::Lost => ("lost", "provisioning (replacing a lost pod)"),
            Replacement::HostFault => ("has no working GPU", "provisioning (host fault, replaced)"),
        };
        if let Ok(Some(pid)) = self.db.pod_id_for_run(&self.run.id) {
            log(format!(
                "pod {pid} {what}, provisioning replacement, {have} of {want} repeats already gathered"
            ));
            for _ in 0..3 {
                match terminate_recorded_pod(self.db, self.rp, &pid) {
                    Ok(()) => break,
                    Err(e) => {
                        log(format!("  {e:#}"));
                        std::thread::sleep(Duration::from_secs(10));
                    }
                }
            }
        }
        let _ = self.db.clear_run_pod(&self.run.id);
        self.endpoint = None;
        let _ = self.db.set_status(&self.run.id, status);
    }

    fn skip_cell(&mut self, model: Option<&str>, phase: &str, reason: &str) -> Result<()> {
        let Some(model) = model else {
            return Ok(());
        };
        let results = results_dir()?;
        let dirs = self
            .run
            .model_snapshot_dirs(&sweep_run_id(self.db, self.run, model)?);
        let missing: Vec<&String> = dirs
            .iter()
            .filter(|dir| !gather::set_is_complete(&results, dir))
            .collect();
        // A sweep failure is one repeat's; a setup failure leaves every repeat of the model unrunnable.
        let doomed = if phase == "sweep" {
            &missing[..missing.len().min(1)]
        } else {
            &missing[..]
        };
        for dir in doomed {
            log(format!("recording {dir} as failed: {reason}"));
            heal::record_failed_cell(&results, dir, model, &self.run.scenario, reason)?;
        }
        Ok(())
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "legacy per-run supervision loop; deleted in ADR-0121 stage 3"
    )]
    fn pause(&mut self, d: Duration) {
        std::thread::sleep(d);
    }
}
