//! `exec`: one command on a (possibly warm) pod, with its TTL, spend and teardown.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    Cancelled, Clock, Context, Db, DigestResolver, Duration, ExecArgs, ExecOwner, HashMap, Instant,
    MAX_POD_AGE, PROVISION_POLL_INTERVAL, Path, PathBuf, PodApi, PodClaim, PodCreate, PodState,
    ProvisionCfg, Provisioned, RegistryV2Resolver, Remote, Result, Run, RunArgs, RunPod,
    SpendGuard, SpendLimits, SpendPolicy, SystemClock, SystemTime, TICK_INTERVAL, Ticker,
    UNIX_EPOCH, WarmExec, Write, anyhow, bail, build_exec_create_env, cuda_floor,
    delete_pod_confirmed, expand_tilde, iso_from_secs, log, log_taken_from, logs_dir,
    new_exec_run_id, now_iso, now_secs, pin_image, pinned_digest, pod_state, provision_pod, reap,
    resolve_open_intents, runpod_api_key, set_log_sink, sh, ssh, warm_pod_over_cap,
    warn_unresolved_creates,
};

/// Margin on top of `--max-cmd` and `--keep-warm` in the default pod TTL: the upload, patch and setup
/// steps that run before the command's own deadline starts.
pub(super) const POD_TTL_MARGIN: Duration = Duration::from_secs(30 * 60);

/// How long after a keep-warm window ends the pod removes itself: an `exec` that adopts it inside the window has at
/// least this long to arm its own removal over the window's (POOT-ADR-0121, design 4.5). While this machine runs,
/// [`reconcile`](super::reconcile) deletes the pod at its first pass after the window.
pub(super) const WARM_REMOVAL_GRACE: Duration = Duration::from_secs(5 * 60);

/// Budget for the short fixed remote steps (arming the TTL, patching the binary), which run before the
/// command's own `--max-cmd` deadline starts.
pub(super) const REMOTE_STEP_BUDGET: Duration = Duration::from_secs(5 * 60);

/// Where the pod-side TTL records the process group of its sleeper, so a later `exec` that adopts the
/// pod can replace it.
pub(super) const POD_TTL_PID_FILE: &str = "/root/.poot-pod-ttl.pid";

/// The directory on the pod that holds one kernel cache directory per `exec`.
pub(super) const POD_KERNEL_CACHES: &str = "/root/.poot-kernel-caches";

/// The remote command that prunes `exec.*` directories older than the pod's last `exec`, makes a new, empty kernel
/// cache directory for this `exec`, records it as the last one, and prints its path. A kept-warm pod outlives the
/// exec that ran on it, and the next exec may run another build of poot: an exec gets a cache no other exec ever
/// used (POOT-1692), while keeping at most the previous exec's directory bounds disk across warm re-adoptions
/// (POOT-1705).
pub(super) fn fresh_kernel_cache_command() -> String {
    format!(
        "mkdir -p -m 0700 {POD_KERNEL_CACHES} \
         && last=$(cat {POD_KERNEL_CACHES}/last 2>/dev/null || true) \
         && for d in {POD_KERNEL_CACHES}/exec.*; do \
              if [ -d \"$d\" ] && [ ! -L \"$d\" ] && [ \"$d\" != \"$last\" ]; then rm -rf -- \"$d\" || exit; fi; \
            done \
         && dir=$(mktemp -d {POD_KERNEL_CACHES}/exec.XXXXXXXX) \
         && printf '%s\\n' \"$dir\" > {POD_KERNEL_CACHES}/last \
         && printf '%s\\n' \"$dir\""
    )
}

/// How long the pod lives before it removes itself: `--pod-ttl`, else the longest this `exec` can run, capped at
/// [`MAX_POD_AGE`] (12 h).
pub(super) fn pod_ttl(a: &ExecArgs) -> Duration {
    let raw = match a.pod_ttl {
        Some(minutes) => Duration::from_secs(minutes.saturating_mul(60)),
        None => a.max_cmd + Duration::from_secs(a.keep_warm.unwrap_or(0) * 60) + POD_TTL_MARGIN,
    };
    raw.min(MAX_POD_AGE)
}

/// The remote command that makes the pod remove itself after `ttl`, independent of this machine: a
/// detached sleeper that runs `runpodctl remove pod` with the pod's own credentials (RunPod's REST
/// DELETE refuses the pod's key). An ssh session does not inherit the container's environment, so the
/// sleeper reads the pod id and key from the container's init process. It replaces an earlier sleeper
/// (this `exec`'s own when it keeps the pod warm, an earlier `exec`'s on an adopted pod), and the command
/// fails unless `runpodctl` exists and the new sleeper has started.
pub(super) fn pod_ttl_command(ttl: Duration) -> String {
    let secs = ttl.as_secs();
    format!(
        "command -v runpodctl >/dev/null || {{ echo 'runpodctl is missing: the pod cannot remove itself' >&2; exit 1; }}; \
         if [ -s {POD_TTL_PID_FILE} ]; then kill -- \"-$(cat {POD_TTL_PID_FILE})\" 2>/dev/null; fi; \
         rm -f {POD_TTL_PID_FILE}; \
         setsid sh -c 'echo $$ > {POD_TTL_PID_FILE}; \
         pod_env() {{ tr \"\\0\" \"\\n\" </proc/1/environ | sed -n \"s/^$1=//p\"; }}; \
         sleep {secs}; \
         RUNPOD_API_KEY=$(pod_env RUNPOD_API_KEY) runpodctl remove pod \"$(pod_env RUNPOD_POD_ID)\"' \
         </dev/null >/root/.poot-pod-ttl.log 2>&1 & \
         for i in 1 2 3 4 5 6 7 8 9 10; do [ -s {POD_TTL_PID_FILE} ] && exit 0; sleep 0.2; done; \
         echo 'the pod TTL sleeper did not start' >&2; exit 1"
    )
}

/// The remote command that points an uploaded binary at the pod's glibc loader and makes it executable.
/// Each step runs only if the one before succeeded, and none hides its errors: a binary that was not
/// patched must fail the exec, not run and die with a misleading ENOENT.
pub(super) fn patch_command(remote: &str) -> String {
    format!(
        "{{ command -v patchelf >/dev/null || {{ apt-get update -qq && apt-get install -y -qq patchelf; }}; }} \
         && patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 {remote} \
         && chmod +x {remote}"
    )
}

/// Run `cmd` on the remote, killing it at `deadline`. A timeout is the typed [`ssh::DeadlineError`]
/// under the context, so callers can `downcast_ref` it.
pub(super) fn remote_run<R: Remote + ?Sized>(
    remote: &R,
    cmd: &str,
    deadline: Instant,
    what: &str,
) -> Result<ssh::Run> {
    remote
        .ssh_until(cmd, deadline)
        .with_context(|| format!("remote {what}"))
}

/// [`remote_run`], and fail on a non-zero exit with the command's stderr. Returns stdout.
pub(super) fn remote_checked<R: Remote + ?Sized>(
    remote: &R,
    cmd: &str,
    deadline: Instant,
    what: &str,
) -> Result<String> {
    let run = remote_run(remote, cmd, deadline, what)?;
    if !run.ok() {
        bail!(
            "remote {what} failed (rc={}): {cmd}\n{}",
            run.code,
            run.stderr.trim()
        );
    }
    Ok(run.stdout)
}

/// A per-run scratch directory: the patched runner binary, the build worktree and the run's ssh
/// known-hosts file live here, so two runs never share a path. Removed when dropped.
pub(super) struct Scratch(PathBuf);

impl Scratch {
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy scratch directory uniqueness outside pool scheduler"
    )]
    pub(super) fn new(tag: &str) -> Result<Scratch> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir =
            std::env::temp_dir().join(format!("poot-orch-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&dir).with_context(|| format!("create {}", dir.display()))?;
        Ok(Scratch(dir))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    pub(super) fn known_hosts(&self) -> PathBuf {
        self.0.join("known_hosts")
    }

    /// Where [`patchelf_for_pod`](super::build::patchelf_for_pod) puts the runner that `run` uploads.
    pub(super) fn runner(&self) -> PathBuf {
        self.0.join("poot-bench-runner-pod")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            log(format!("could not remove {}: {e}", self.0.display()));
        }
    }
}

/// Provision a pod, optionally scp a binary, run a command, tear down. Reuses the bench pod machinery
/// for poot tests on real NVIDIA hardware. SIGINT and SIGTERM tear the run's pod down; the pod also
/// removes itself after its TTL even if this process is gone.
pub(crate) fn cmd_exec(db: &Db, state_db: &str, a: ExecArgs) -> Result<()> {
    // The burn limit is checked before anything else happens: a plan without one never starts.
    let policy = a.spend.policy(
        a.max_price_per_hour,
        pod_ttl(&a).saturating_add(Duration::from_secs(a.provision_timeout_s)),
    )?;
    let key = runpod_api_key()?;
    // Track the exec like a sweep: a `runs` row (kind='exec') records the pod at creation and shows the
    // job on the dashboard, plus a tailable log. `resumable_runs` filters kind='sweep', so it is never
    // resumed; reap protects its pod while the row is non-terminal.
    let run_id = new_exec_run_id();
    // Keeps ticking while `--cmd` runs, which can be hours.
    let (rp, ticker) = spend_session(
        db,
        state_db,
        RunPod::with_base(key.clone(), crate::runpod::BASE)?,
        policy,
        SpendLimits::for_jobs(1),
        SessionPlan::Bound(&run_id),
        TICK_INTERVAL,
    )?;
    // A pod whose create has no known outcome is found or ruled out before anything else is done.
    resolve_open_intents(
        db,
        &rp,
        &SystemClock::start(),
        a.give_up_after_min.map(|m| Duration::from_secs(m * 60)),
    )?;
    // Finalize and reap any killed prior exec (stale row, leaked pod) next.
    reap(db, &rp, false)?;
    let ssh_key = expand_tilde(&a.ssh_key);
    let pubkey = std::fs::read_to_string(expand_tilde(&format!("{}.pub", a.ssh_key)))
        .map_err(|e| anyhow!("read {}.pub: {e}", a.ssh_key))?;
    let env = build_exec_create_env(pubkey.trim(), &a.env)?;

    let logpath = logs_dir().join(format!("{run_id}.log"));
    set_log_sink(&logpath);
    let scratch = Scratch::new("exec")?;
    let finalized = Arc::new(AtomicBool::new(false));
    {
        let state_db = state_db.to_string();
        let run_id = run_id.clone();
        let keep = a.keep;
        let finalized = Arc::clone(&finalized);
        let installed = install_signal_teardown(
            move || {
                exec_signal_handler(&finalized, &run_id, keep, || {
                    Ok((Db::open(&state_db)?, RunPod::new(key.clone())?))
                });
            },
            || std::process::exit(130),
        );
        if let Err(e) = installed {
            log(format!(
                "could not install SIGINT/SIGTERM teardown handler ({e}); a kill will leak this \
                 run's pod until its TTL, `reap` or manual delete"
            ));
        }
    }
    let resolver = RegistryV2Resolver::new()?;
    let pod = acquire_exec_pod(
        db,
        &rp,
        &resolver,
        &a,
        &run_id,
        &WarmProbe {
            reachable: &|host, port| {
                ssh::Endpoint::new(host.to_string(), port, &ssh_key, scratch.known_hosts())
                    .wait_ssh(WARM_PROBE_TIMEOUT)
                    .is_ok()
            },
            pause: WARM_PROBE_PAUSE,
        },
        &env,
        PROVISION_POLL_INTERVAL,
    )?;
    let remote = ssh::Endpoint::new(pod.host.clone(), pod.port, ssh_key, scratch.known_hosts());
    let end = exec_on_pod(db, &rp, &remote, &a, &run_id, &logpath, &pod);
    settle_exec_end(end, &finalized, &rp, ticker, &SystemClock::start())
}

/// How [`spend_session`] binds or seeds [`SpendGuard`]'s plan identity before starting [`Ticker`].
pub(super) enum SessionPlan<'a> {
    /// Known single plan id (`exec`): persist `plan_limits` and bind `SharedPlan` before [`Ticker::start`].
    Bound(&'a str),
    /// Dead-owner resumable sweep candidate id(s) (`run` before `resolve_run`): seed `SharedPlan` in memory before
    /// [`Ticker::start`] without touching `plan_limits` until `admit_claim` or `bind_plan` commits.
    Candidates(Vec<String>),
}

/// What every spending command runs under: the one guard that creates pods and the ticker that keeps looking at the
/// account while the command blocks (an `exec`'s `--cmd`, a model download). Both commands start here, so neither
/// can have the guard without the ticker or start the ticker with an unbound `SharedPlan`.
pub(super) fn spend_session<'a>(
    db: &'a Db,
    state_db: &str,
    client: RunPod,
    policy: SpendPolicy,
    limits: SpendLimits,
    plan: SessionPlan<'_>,
    interval: Duration,
) -> Result<(SpendGuard<'a>, Ticker)> {
    let guard = SpendGuard::new(client.clone(), db, policy, limits, now_secs);
    match plan {
        SessionPlan::Bound(run_id) => guard.bind_plan(run_id)?,
        SessionPlan::Candidates(candidates) => guard.seed_candidates(candidates),
    }
    let ticker = Ticker::start(
        state_db.to_string(),
        client,
        policy,
        limits,
        guard.shared_plan(),
        interval,
        now_secs,
    );
    Ok((guard, ticker))
}

/// After the work drains, compare the balance delta with the ledger. A failed read is logged, never fatal: the
/// work is already done and the next create re-reads the balance.
pub(super) fn settle_spend(guard: &SpendGuard<'_>, clock: &dyn Clock) {
    match guard.settle(clock) {
        Ok((delta, ledger)) => log(format!(
            "spend settled: the balance fell {delta:.2} USD, the ledger accounts for {ledger:.2} USD"
        )),
        Err(e) => log(format!("spend not settled: {e:#}")),
    }
}

/// Post-command settlement for `exec`: once the pod's normal end succeeded, disarm signal pod-teardown and
/// print any kept-pod notice before waiting on [`settle_spend`], then stop `ticker`.
pub(super) fn settle_exec_end(
    end: ExecEnd,
    finalized: &AtomicBool,
    rp: &SpendGuard<'_>,
    ticker: Ticker,
    clock: &dyn Clock,
) -> Result<()> {
    if end.teardown_ok {
        finalized.store(true, Ordering::SeqCst);
    }
    if let Some(line) = end.pod_left {
        log(line);
    }
    settle_spend(rp, clock);
    drop(ticker);
    end.result
}

/// Signal handler body for `cmd_exec`: skip pod teardown and status rewrite once [`exec_on_pod`] has finalized
/// the pod, so a signal during [`settle_spend`] does not delete a kept-warm or adopted pod or overwrite `"done"`.
pub(super) fn exec_signal_handler<P: PodApi>(
    finalized: &AtomicBool,
    run_id: &str,
    keep: bool,
    open: impl FnOnce() -> Result<(Db, P)>,
) {
    if finalized.load(Ordering::SeqCst) {
        log(format!(
            "signal received while settling spend for exec {run_id}; pod is already finalized"
        ));
        return;
    }
    match open() {
        Ok((hdb, hrp)) => {
            if let Err(e) = exec_signal_teardown(&hdb, &hrp, run_id, keep) {
                log(format!("  {e:#}"));
            }
        }
        Err(e) => log(format!(
            "signal received but run {run_id} could not be torn down and its pod may still \
             be billing: {e:#}"
        )),
    }
}

/// Run `teardown` when the process gets SIGINT or SIGTERM, then `then`. The handler runs on its own
/// thread, so it works while the main thread is blocked in a network call.
pub(super) fn install_signal_teardown(
    teardown: impl Fn() + Send + 'static,
    then: impl Fn() + Send + 'static,
) -> Result<(), ctrlc::Error> {
    ctrlc::set_handler(move || {
        teardown();
        then();
    })
}

/// What the signal handler does for an `exec`: delete the run's pod (unless `--keep`) and mark the run
/// terminal. The pod id comes from the run row, so a pod created a moment before the signal is found
/// too. A refused delete leaves the run non-terminal, like the normal teardown.
pub(super) fn exec_signal_teardown<P: PodApi + ?Sized>(
    db: &Db,
    pods: &P,
    run_id: &str,
    keep: bool,
) -> Result<()> {
    match (db.pod_id_for_run(run_id)?, keep) {
        (Some(pod_id), false) => {
            log(format!(
                "signal received: tearing down pod {pod_id} for exec {run_id}"
            ));
            let result = finish_exec_pod(db, pods, run_id, &pod_id, "aborted");
            warn_unresolved_creates(db, run_id);
            result
        }
        (Some(pod_id), true) => {
            log(format!(
                "signal received: --keep leaves pod {pod_id} alive (reaped on the next run)"
            ));
            warn_unresolved_creates(db, run_id);
            db.set_status(run_id, "aborted")
        }
        (None, _) => {
            if !warn_unresolved_creates(db, run_id) {
                log("signal received: no pod to tear down (not yet provisioned)");
            }
            db.set_status(run_id, "aborted")
        }
    }
}

/// How [`exec_on_pod`] ended.
pub(super) struct ExecEnd {
    pub(super) result: Result<()>,
    /// Whether the pod's normal end (delete, `--keep-warm` or `--keep`) succeeded, so a later signal must not
    /// tear it down or rewrite the run's status.
    pub(super) teardown_ok: bool,
    /// For a pod the exec left alive on purpose: what removes it, and when.
    pub(super) pod_left: Option<String>,
}

/// Everything `exec` does on the pod once it has one: arm the pod-side TTL, upload, set up, run the
/// command under `--max-cmd`, then tear the pod down (or keep it) and record the run's status.
pub(super) fn exec_on_pod<P: PodApi + ?Sized, R: Remote + ?Sized>(
    db: &Db,
    pods: &P,
    remote: &R,
    a: &ExecArgs,
    run_id: &str,
    logpath: &Path,
    pod: &ExecPod,
) -> ExecEnd {
    let pod_id = pod.pod_id.as_str();
    // The pod's own removal is armed before anything else runs on it.
    let armed = ready_pod(
        db,
        pod_id,
        remote,
        Duration::from_secs(a.ssh_timeout_s),
        pod_ttl(a),
    );
    let lifetime_end = armed.as_ref().ok().copied();
    // Run the body, capturing the result so the pod is always torn down (unless kept).
    // `Ok((bool, _))` means the command ran over SSH (so the pod's control plane is healthy) and the bool
    // is its exit status; `Err` is a transport/environment failure (`wait_ssh`, `scp_up`, a failed
    // remote step, the `--max-cmd` timeout) before the command's result was known, i.e. a possibly
    // half-broken pod. Card 407.
    let result = armed.and_then(|lifetime_end| {
        let command_ok = exec_body(remote, a, logpath, &pod.image_digest)?;
        Ok((command_ok, lifetime_end))
    });

    // Cap on keep-warm minutes after a non-zero exit: callers are likelier to abandon a red run than
    // come back and adopt the pod. An unmeasured guess (card 407).
    const KEEP_WARM_RED_CEILING_MINUTES: u64 = 5;

    // Teardown and finalize the tracked status (the log classifier reads the EXEC_EXIT marker).
    // `Ok(_)` (clean or non-zero exit) proves the control plane is healthy, so it is eligible for
    // `--keep-warm`. `Err` always tears the pod down unless `--keep`.
    let mut teardown: Result<()> = Ok(());
    let mut not_kept: Option<anyhow::Error> = None;
    let mut pod_left = None;
    match &result {
        Ok((command_ok, lifetime_end)) => {
            let status = if *command_ok { "done" } else { "failed" };
            // Status handling differs per branch on purpose: a pod kept warm never calls `set_status`
            // (`set_warm` tracks the row), while `keep` and teardown set "done"/"failed". Card 437: a
            // 'failed' row with `warm_until` in the future would be unadoptable and reapable. A red
            // command's result stays visible via EXEC_EXIT.
            if let Some(m) = a.keep_warm {
                let minutes = if *command_ok {
                    m
                } else {
                    m.min(KEEP_WARM_RED_CEILING_MINUTES)
                };
                let window = Duration::from_secs(minutes * 60);
                match keep_pod_warm(db, remote, run_id, window, *lifetime_end) {
                    Ok(kept) => {
                        if !*command_ok {
                            log(format!(
                                "--keep-warm: command exited non-zero, but the pod's control plane answered, \
                                 so it is kept warm for at most {minutes} min, capped from {m}"
                            ));
                        }
                        pod_left = Some(kept.line(pod_id, &a.image));
                    }
                    Err(e) => {
                        log(format!(
                            "KEEP_WARM_FAILED: pod {pod_id} could not be kept warm, so it is torn down now: {e:#}"
                        ));
                        teardown = finish_exec_pod(db, pods, run_id, pod_id, status);
                        // A pod that stayed gets a window that has ended: every `reconcile` and `reap` tries
                        // its delete again, and a failure there latches the halt.
                        if teardown.is_err()
                            && let Err(e) = db.set_warm(run_id, &now_iso())
                        {
                            log(format!("pod {pod_id} is left to `reap`: {e:#}"));
                        }
                        not_kept = Some(e);
                    }
                }
            } else if a.keep {
                db.set_status(run_id, status).ok();
                pod_left = Some(debug_pod_line(pod_id, Some(*lifetime_end)));
            } else {
                log(format!("tearing down pod {pod_id}"));
                teardown = finish_exec_pod(db, pods, run_id, pod_id, status);
            }
            log(format!("EXEC_EXIT={}", if *command_ok { 0 } else { 1 }));
        }
        Err(e) => {
            if a.keep {
                db.set_status(run_id, "failed").ok();
                pod_left = Some(debug_pod_line(pod_id, lifetime_end));
            } else {
                log(format!("tearing down pod {pod_id}"));
                teardown = finish_exec_pod(db, pods, run_id, pod_id, "failed");
            }
            log(format!("EXEC_EXIT=1 ({e:#})"));
        }
    }

    // A non-zero remote command still makes `exec` return `Err` (the CLI exit code).
    let command = match result {
        Ok((true, _)) => Ok(()),
        Ok((false, _)) => Err(anyhow!("command exited non-zero")),
        Err(e) => Err(e),
    };
    let teardown_ok = teardown.is_ok();
    let result = match (teardown, command) {
        // A pod that could not be deleted is the louder failure: it keeps billing.
        (Err(teardown_error), command) => {
            log(format!("TEARDOWN_FAILED: {teardown_error:#}"));
            Err(match command {
                Ok(()) => teardown_error,
                Err(e) => teardown_error.context(format!("the command also failed: {e:#}")),
            })
        }
        (Ok(()), Ok(())) => match not_kept {
            Some(e) => Err(e.context("the command succeeded, but the pod could not be kept warm")),
            None => Ok(()),
        },
        (Ok(()), command) => command,
    };
    ExecEnd {
        result,
        teardown_ok,
        pod_left,
    }
}

/// A pod kept warm: for how long it may be adopted, until when, and when it removes itself (unix seconds).
struct KeptWarm {
    window: Duration,
    until: i64,
    removal: i64,
}

impl KeptWarm {
    /// What removes the pod, and when.
    fn line(&self, pod_id: &str, image: &str) -> String {
        let until = iso_from_secs(self.until);
        format!(
            "--keep-warm: pod {pod_id} is kept warm until {until} ({} min) and the next exec with image {image} \
             adopts it before then. It is removed without any session, even if you are still using it by ssh: \
             `poot-orchestrator reconcile` (the timer's pass, while this machine is up and has RUNPOD_API_KEY), \
             `reap` or the next `exec` delete it at their first run after {until}; the pod's own timer removes it \
             at {} whether or not this machine is running",
            self.window.as_secs().div_ceil(60),
            iso_from_secs(self.removal)
        )
    }
}

/// Keep the pod of `run_id` warm for `window`: move the pod's own removal to [`WARM_REMOVAL_GRACE`] after the
/// window, then record the window. The removal is never moved past `lifetime_end`, the one armed when this exec
/// started, which `--pod-ttl` and the plan's budget bound: a window that does not fit is cut short, and one that
/// leaves no time at all is an error.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy keep-warm path; deleted in ADR-0121 stage 2"
)]
fn keep_pod_warm<R: Remote + ?Sized>(
    db: &Db,
    remote: &R,
    run_id: &str,
    window: Duration,
    lifetime_end: Instant,
) -> Result<KeptWarm> {
    let left = lifetime_end.saturating_duration_since(Instant::now());
    let lifetime = (window + WARM_REMOVAL_GRACE).min(left);
    let window = lifetime.saturating_sub(WARM_REMOVAL_GRACE);
    if window.as_secs() == 0 {
        bail!(
            "the pod removes itself in {} s (`--pod-ttl`), and a warm window ends {} s before that",
            left.as_secs(),
            WARM_REMOVAL_GRACE.as_secs()
        );
    }
    // Read before the pod is told, so the pod never removes itself sooner than the grace after the window.
    let from = now_secs();
    arm_pod_ttl(remote, lifetime)?;
    let until = from + window.as_secs() as i64;
    db.set_warm(run_id, &iso_from_secs(until))?;
    Ok(KeptWarm {
        window,
        until,
        removal: from + lifetime.as_secs() as i64,
    })
}

/// What removes a pod `--keep` left alive, and when; `lifetime_end` is `None` when arming its own timer failed.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy --keep path; deleted in ADR-0121 stage 2"
)]
fn debug_pod_line(pod_id: &str, lifetime_end: Option<Instant>) -> String {
    let own = match lifetime_end {
        Some(end) => {
            let left = end.saturating_duration_since(Instant::now()).as_secs() as i64;
            format!(
                "its own timer removes it at {}",
                iso_from_secs(now_secs() + left)
            )
        }
        None => "its own timer could not be armed".to_string(),
    };
    format!(
        "--keep: pod {pod_id} is left alive and bills until it is removed: {own}, and the next `run`, `exec` or \
         `reap` deletes it"
    )
}

/// Wait for ssh, then arm the pod-side TTL before anything else runs, so every later failure (and this
/// process dying) is bounded by it. Shared by `exec` and the sweep. The timer is `ttl`, cut to what is left of the
/// pod's limit in the ledger, so the pod is never told to live past the instant every process deletes it at, also
/// when ssh was slow to come up or an attempt arms it again. Returns when the pod removes itself.
pub(super) fn ready_pod<R: Remote + ?Sized>(
    db: &Db,
    pod_id: &str,
    remote: &R,
    ssh_timeout: Duration,
    ttl: Duration,
) -> Result<Instant> {
    remote.wait_ssh(ssh_timeout)?;
    let ttl = match db.spend_live_pod(pod_id)? {
        Some(pod) => ttl.min(Duration::from_secs(
            (pod.expires_at - now_secs()).max(0).unsigned_abs(),
        )),
        None => ttl,
    };
    arm_pod_ttl(remote, ttl)
}

/// Make the pod remove itself `ttl` from now, replacing the timer armed before. Returns that time by this
/// machine's clock, read before the pod is told, so the pod's timer never fires earlier.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy ssh-armed TTL path; replaced by dead-man watcher in ADR-0121 stage 0c/2"
)]
fn arm_pod_ttl<R: Remote + ?Sized>(remote: &R, ttl: Duration) -> Result<Instant> {
    log(format!(
        "pod removes itself after {} min",
        ttl.as_secs() / 60
    ));
    let removal = Instant::now() + ttl;
    remote_checked(
        remote,
        &pod_ttl_command(ttl),
        Instant::now() + REMOTE_STEP_BUDGET,
        "pod TTL",
    )?;
    Ok(removal)
}

/// How long a sweep pod lives: every model's repeats at the full `--sweep-timeout-s`, plus the margin
/// for upload and setup, capped at [`MAX_POD_AGE`] (12 h).
pub(super) fn sweep_pod_ttl(a: &RunArgs, models: usize) -> Duration {
    let sweeps = a
        .sweep_timeout_s
        .saturating_mul(u64::from(a.repeats))
        .saturating_mul(models as u64);
    Duration::from_secs(sweeps)
        .saturating_add(POD_TTL_MARGIN)
        .min(MAX_POD_AGE)
}

/// The remote half of `exec`, on a pod [`ready_pod`] has readied. Setup and `--cmd` share one `--max-cmd`
/// budget; the steps before it have a fixed one. Returns whether `--cmd` exited zero.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy Remote::ssh_until path; replaced by PodShell in ADR-0121 stage 2"
)]
pub(super) fn exec_body<R: Remote + ?Sized>(
    remote: &R,
    a: &ExecArgs,
    logpath: &Path,
    image_digest: &str,
) -> Result<bool> {
    if let Some(bin) = &a.bin {
        let base = std::path::Path::new(bin)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "binary".to_string());
        let remote_path = format!("/root/{base}");
        log(format!("scp {bin} -> {remote_path}"));
        remote.scp_up(bin, &remote_path)?;
        remote_checked(
            remote,
            &patch_command(&remote_path),
            Instant::now() + REMOTE_STEP_BUDGET,
            "binary patch",
        )?;
    }
    for up in &a.uploads {
        let (local, remote_path) = up
            .split_once(':')
            .ok_or_else(|| anyhow!("--upload must be local:remote, got {up:?}"))?;
        log(format!("scp {local} -> {remote_path}"));
        remote.scp_up(local, remote_path)?;
    }
    let deadline = Instant::now() + a.max_cmd;
    let kernel_cache = remote_checked(
        remote,
        &fresh_kernel_cache_command(),
        Instant::now() + REMOTE_STEP_BUDGET,
        "kernel cache",
    )?
    .trim()
    .to_owned();
    log(format!("kernel cache: {kernel_cache}"));
    let environment = ExecEnvironment {
        image_digest,
        kernel_cache: &kernel_cache,
    };
    if let Some(setup) = &a.setup {
        log(format!("setup: {setup}"));
        let out = remote_checked(remote, &environment.command(setup), deadline, "setup")?;
        if !out.trim().is_empty() {
            log(out);
        }
    }
    log(format!("exec: {} (at most {:?})", a.cmd, a.max_cmd));
    let run = remote_run(remote, &environment.command(&a.cmd), deadline, "command")?;
    // Raw stdout goes to our stdout (callers parse the JSON last line) and verbatim into the run log.
    print!("{}", run.stdout);
    if !run.stderr.trim().is_empty() {
        eprint!("{}", run.stderr);
    }
    append_raw(logpath, "=== command stdout ===\n");
    append_raw(logpath, &run.stdout);
    if !run.stderr.trim().is_empty() {
        append_raw(logpath, "=== command stderr ===\n");
        append_raw(logpath, &run.stderr);
    }
    // A non-zero exit is reported through the bool, not `Err`, to stay distinct from transport failures.
    Ok(run.ok())
}

/// What an exec's setup and command are given besides the command: the ssh shell drops the container's
/// environment, so each variable has to be exported in the command that needs it.
pub(super) struct ExecEnvironment<'a> {
    /// The digest of the image the pod runs, for `POOT_BENCH_IMAGE_DIGEST`: a result the command records can name
    /// its image only if the command is given it.
    pub(super) image_digest: &'a str,
    /// The kernel cache directory of this exec, for `POOT_KERNEL_CACHE_DIR` ([`fresh_kernel_cache_command`]).
    pub(super) kernel_cache: &'a str,
}

impl ExecEnvironment<'_> {
    /// `cmd` run in this environment.
    pub(super) fn command(&self, cmd: &str) -> String {
        format!(
            "export POOT_BENCH_IMAGE_DIGEST={} POOT_KERNEL_CACHE_DIR={}; {cmd}",
            self.image_digest, self.kernel_cache
        )
    }
}

/// How a kept-warm pod is probed before `exec` adopts it.
pub(super) struct WarmProbe<'a> {
    /// One attempt to reach the pod's ssh endpoint (host, port).
    pub(super) reachable: &'a dyn Fn(&str, u16) -> bool,
    /// The wait between two attempts.
    pub(super) pause: Duration,
}

/// Attempts to reach a kept-warm pod before it counts as not answering: one failed probe is a busy host, not a
/// dead one (sshd is slow while a large model loads).
pub(super) const WARM_PROBES: u32 = 4;
/// Time one attempt waits for ssh, and the pause between attempts: about four minutes of trying in all.
pub(super) const WARM_PROBE_TIMEOUT: Duration = Duration::from_secs(20);
pub(super) const WARM_PROBE_PAUSE: Duration = Duration::from_secs(45);

/// How long an unresponsive kept-warm pod is not probed again: every probe round costs minutes, and the pod is
/// not likely to recover within a few more.
pub(super) const WARM_MISS_MINUTES: i64 = 10;

/// What the probes of a kept-warm pod found.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum WarmVerdict {
    /// ssh answered: the pod can be adopted.
    Reachable,
    /// RunPod says the pod no longer exists: only its record is left to close.
    Gone,
    /// RunPod lists the pod running but publishes no ssh endpoint for it, so it cannot be adopted. It is left
    /// alone, like an unresponsive one: its window ends it.
    NoEndpoint,
    /// RunPod lists the pod but ssh did not answer in any attempt. Whoever holds it may be busy with it, so it
    /// is left alone: never adopted, never deleted, not probed again for [`WARM_MISS_MINUTES`].
    Unresponsive,
}

/// Judge a kept-warm pod. RunPod is asked first and last (a pod it no longer lists is gone whatever ssh says,
/// and needs no delete call); ssh is tried [`WARM_PROBES`] times in between.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy warm probe path; deleted in ADR-0121 stage 2"
)]
pub(super) fn judge_warm_pod<P: PodApi + ?Sized>(
    pods: &P,
    warm: &WarmExec,
    probe: &WarmProbe<'_>,
) -> WarmVerdict {
    let listed = || match pod_state(pods, &warm.pod_id, true) {
        PodState::Gone => Some(WarmVerdict::Gone),
        PodState::Booting => Some(WarmVerdict::NoEndpoint),
        PodState::Ready(..) | PodState::Unknown => None,
    };
    for attempt in 1..=WARM_PROBES {
        if let Some(verdict) = listed() {
            return verdict;
        }
        if (probe.reachable)(&warm.host, warm.port) {
            return WarmVerdict::Reachable;
        }
        log(format!(
            "  warm pod {} (kept by {}): ssh probe {attempt}/{WARM_PROBES} failed",
            warm.pod_id, warm.run_id
        ));
        if attempt < WARM_PROBES {
            std::thread::sleep(probe.pause);
        }
    }
    listed().unwrap_or(WarmVerdict::Unresponsive)
}

/// Was the kept-warm pod found unresponsive within [`WARM_MISS_MINUTES`]? (Recorded as the pod's status.)
pub(super) fn missed_recently(db: &Db, pod_id: &str) -> Result<bool> {
    Ok(db.pod_record(pod_id)?.is_some_and(|pod| {
        pod.status == "unresponsive"
            && pod.updated_at > crate::clock::iso_in_minutes(-WARM_MISS_MINUTES)
    }))
}

/// Try to adopt a kept-warm pod (a prior `--keep-warm` exec with the same image); it already has the image
/// pulled. Candidates are tried newest first, so one stuck pod does not hide an older reachable one. Adoption moves
/// the pod claim in one DB transaction, so two concurrent execs cannot take the same pod, and that claim gives the
/// pod this exec's own time to live ([`PodCreate::claim_admission`]). Nothing is deleted here: a pod past its
/// window is [`delete_expired_warm_pods`](super::delete_expired_warm_pods)'s; a pod RunPod no longer lists only has
/// its record closed; a listed pod that cannot be reached is left alone until its window ends, and one that did not
/// answer ssh is not probed again for a while. Pods of running jobs are never candidates.
pub(super) fn adopt_warm_pod<P: PodCreate + ?Sized>(
    db: &Db,
    pods: &P,
    a: &ExecArgs,
    warm: &WarmProbe<'_>,
    image: &str,
    run_id: &str,
    owner: &ExecOwner,
) -> Result<Option<ExecPod>> {
    for w in db.find_warm_execs(image)? {
        if w.warm_until.as_str() <= now_iso().as_str() {
            log(format!(
                "warm pod {} (kept by {}) is past its window (until {}); not adopting it",
                w.pod_id, w.run_id, w.warm_until
            ));
            continue;
        }
        if warm_pod_over_cap(db, &w.pod_id, a.max_price_per_hour)? {
            log(format!(
                "warm pod {} is over --max-price-per-hour; not reusing it (it stays until it expires)",
                w.pod_id
            ));
            continue;
        }
        if missed_recently(db, &w.pod_id)? {
            log(format!(
                "warm pod {} (kept by {}) did not answer ssh in the last {WARM_MISS_MINUTES} minutes; not probing it again yet",
                w.pod_id, w.run_id
            ));
            continue;
        }
        match judge_warm_pod(pods, &w, warm) {
            WarmVerdict::Reachable => {
                let claim = PodClaim {
                    run_id,
                    recorded: owner,
                    owner,
                    pod_id: &w.pod_id,
                    endpoint: Some((&w.host, w.port)),
                    warm: Some(&w),
                };
                match db.claim_pod(&claim, pods.claim_admission())? {
                    Ok(aborted) => {
                        log_taken_from(&aborted, &w.pod_id, run_id);
                        log(format!(
                            "reusing warm pod {} at {}:{} (warm until {}) - skipping provision + image pull",
                            w.pod_id, w.host, w.port, w.warm_until
                        ));
                        if !a.env.is_empty() {
                            log(
                                "note: --env is create-time only; ignored when adopting a warm pod",
                            );
                        }
                        return Ok(Some(ExecPod {
                            pod_id: w.pod_id,
                            host: w.host,
                            port: w.port,
                            image_digest: pinned_digest(image)?.to_string(),
                        }));
                    }
                    Err(refused) => {
                        log(format!("warm pod {} not adopted: {refused}", w.pod_id));
                    }
                }
            }
            WarmVerdict::Gone => {
                log(format!(
                    "warm pod {} (kept by {}) no longer exists on RunPod; closing its record",
                    w.pod_id, w.run_id
                ));
                if db.try_abort_warm_exec(&w)? {
                    db.set_pod_status(&w.pod_id, "terminated")?;
                }
            }
            WarmVerdict::NoEndpoint => {
                log(format!(
                    "warm pod {} (kept by {}) is running on RunPod but publishes no ssh endpoint, so it cannot be \
                     adopted; leaving it until its window ends ({})",
                    w.pod_id, w.run_id, w.warm_until
                ));
            }
            WarmVerdict::Unresponsive => {
                log(format!(
                    "warm pod {} (kept by {}) is listed by RunPod but did not answer ssh {WARM_PROBES} times; \
                     leaving it alone (it is not mine to delete, it expires {})",
                    w.pod_id, w.run_id, w.warm_until
                ));
                db.set_pod_status(&w.pod_id, "unresponsive")?;
            }
        }
    }
    Ok(None)
}

/// The pod an `exec` runs on.
pub(super) struct ExecPod {
    pub(super) pod_id: String,
    pub(super) host: String,
    pub(super) port: u16,
    /// The `sha256:` digest of the image the pod runs.
    pub(super) image_digest: String,
}

/// Everything `exec` does before it has a pod to run on: pin the image, record the run, then adopt a
/// kept-warm pod or provision one.
///
/// The image tag is resolved to a digest first, before the run row or any pod exists, and the pod is
/// created from the digest reference: a tag that moves during the run cannot change the image. The run
/// row records the digest reference, so only a pod kept warm for that same image is adopted.
#[expect(
    clippy::too_many_arguments,
    reason = "the pod-acquisition step's collaborators (database, pod API, resolver, run identity, warm policy, environment, poll cadence) are injected separately so each is replaceable in tests"
)]
pub(super) fn acquire_exec_pod<P: PodCreate + ?Sized>(
    db: &Db,
    pods: &P,
    resolver: &dyn DigestResolver,
    a: &ExecArgs,
    run_id: &str,
    warm: &WarmProbe<'_>,
    env: &HashMap<String, String>,
    poll_interval: Duration,
) -> Result<ExecPod> {
    let image = match pin_image(resolver, &a.image) {
        Ok(image) => image,
        Err(e) => {
            log(format!("EXEC_EXIT=1 (image {} not pinned: {e})", a.image));
            return Err(anyhow!(e).context(format!("pin image {} to a digest", a.image)));
        }
    };
    log(format!("image {} pinned to {image}", a.image));
    let sha = sh(
        std::process::Command::new("git").args(["rev-parse", "--short", "HEAD"]),
        "git rev-parse",
    )
    .map(|s| s.trim().to_string())
    .unwrap_or_else(|_| "exec".into());
    let summary: String = a.cmd.split_whitespace().collect::<Vec<_>>().join(" ");
    let summary = summary.chars().take(120).collect::<String>();
    let exec_run = Run {
        id: run_id.to_string(),
        kind: "exec".into(),
        git_ref: sha,
        scenario: summary,
        repeats: 1,
        models: vec![],
        gpu_types: a.gpu_types.clone(),
        image: image.clone(),
        status: "new".into(),
        pod_id: None,
    };
    let owner = ExecOwner::current().context("claim exec owner identity")?;
    db.create_run_with_owner(&exec_run, Some(&owner))?;
    log(format!("exec {run_id}: {}", a.cmd));

    // Try to adopt a kept-warm pod (a prior `--keep-warm` exec with the same image); it already has the
    // image pulled. An expired or unreachable warm pod is reaped, then we provision fresh. Adoption moves
    // the pod claim in one DB transaction, so two concurrent execs cannot take the same pod.
    let adopted = adopt_warm_pod(db, pods, a, warm, &image, run_id, &owner)?;

    if let Some(pod) = adopted {
        return Ok(pod);
    }
    // Same provisioning as the sweep.
    let min_cuda = cuda_floor(a.min_cuda_version, &image);
    let data_center_ids: Vec<&str> = a.data_center.iter().map(String::as_str).collect();
    let owner_prefix = db.pod_owner_prefix()?;
    let cfg = ProvisionCfg {
        gpu_types: &a.gpu_types,
        gpu_count: a.gpu_count,
        cloud: a.cloud,
        max_price_per_hour: a.max_price_per_hour,
        image: &image,
        container_disk_gb: a.container_disk_gb,
        network_volume_id: None,
        data_center_ids: &data_center_ids,
        give_up_after: a.give_up_after_min.map(|m| Duration::from_secs(m * 60)),
        timeout_s: a.provision_timeout_s,
        poll_interval,
        owner: &owner_prefix,
        run_id,
        min_cuda,
    };
    let Provisioned {
        pod_id,
        host,
        port,
        placement,
    } = match provision_pod(pods, &cfg, env, |_| {}, &SystemClock::start()) {
        Ok(pod) => pod,
        Err(e) => {
            let status = if e.downcast_ref::<Cancelled>().is_some() {
                "cancelled"
            } else {
                "failed"
            };
            db.set_status(run_id, status).ok();
            log(format!("EXEC_EXIT=1 (provision failed: {e})"));
            return Err(e);
        }
    };
    db.set_pod(run_id, &pod_id, Some(&host), Some(port)).ok();
    db.set_pod_endpoint(&pod_id, &host, port).ok();
    db.assign_pod(&pod_id, run_id).ok();
    db.set_status(run_id, "running").ok();
    log(format!(
        "endpoint up: {host}:{port} (pod {pod_id}, {placement})"
    ));
    Ok(ExecPod {
        pod_id,
        host,
        port,
        image_digest: pinned_digest(&image)?.to_string(),
    })
}

/// Delete an `exec` pod, then record the run's final status. If the API refuses the delete the run row
/// stays non-terminal, so the pod stays protected as live (and `reap` retries it once the owner is
/// provably dead) instead of being recorded as gone while it still bills.
pub(super) fn finish_exec_pod<P: PodApi + ?Sized>(
    db: &Db,
    pods: &P,
    run_id: &str,
    pod_id: &str,
    status: &str,
) -> Result<()> {
    delete_pod_confirmed(pods, pod_id)?;
    db.pod_confirmed_deleted(pod_id, now_secs())?;
    db.set_status(run_id, status)
}

/// Append text verbatim (no timestamp prefix) to a log file, to capture a remote command's raw output.
pub(super) fn append_raw(path: &Path, text: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(text.as_bytes());
        let _ = f.flush();
    }
}
