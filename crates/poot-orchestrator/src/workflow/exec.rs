//! Shared pod-session helpers used by `run` (sweep) and the pool scheduler.

use super::{
    Clock, Context, Db, Duration, Instant, MAX_POD_AGE, Path, PathBuf, Remote, Result, RunArgs,
    RunPod, SpendGuard, SpendLimits, SpendPolicy, SystemTime, Ticker, Timestamp, UNIX_EPOCH, bail,
    iso_from_secs, log, now_secs, ssh,
};
use crate::shell::write_deadline_command;

/// Margin on top of a sweep's timeout budget in the default pod TTL: upload and setup steps that run before
/// the sweep itself starts.
pub(super) const POD_TTL_MARGIN: Duration = Duration::from_secs(30 * 60);

/// Budget for short fixed remote steps (updating the deadline file, patching the binary).
pub(super) const REMOTE_STEP_BUDGET: Duration = Duration::from_secs(5 * 60);

/// The remote command that points an uploaded binary at the pod's glibc loader and makes it executable.
/// Each step runs only if the one before succeeded, and none hides its errors: a binary that was not
/// patched must fail the exec, not run and die with a misleading ENOENT.
pub(crate) fn patch_command(remote: &str) -> String {
    let q = crate::shell::shell_quote(remote);
    format!(
        "{{ command -v patchelf >/dev/null || {{ apt-get update -qq && apt-get install -y -qq patchelf; }}; }} \
         && patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 {q} \
         && chmod +x {q}"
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

/// How [`spend_session`] binds or seeds [`SpendGuard`]'s plan identity before starting [`Ticker`].
pub(super) enum SessionPlan<'a> {
    /// Known single plan id: persist `plan_limits` and bind `SharedPlan` before [`Ticker::start`].
    #[cfg_attr(not(test), expect(dead_code, reason = "used by spend session tests"))]
    Bound(&'a str),
    /// Dead-owner resumable sweep candidate id(s) (`run` before `resolve_run`): seed `SharedPlan` in memory before
    /// [`Ticker::start`] without touching `plan_limits` until `admit_claim` or `bind_plan` commits.
    Candidates(Vec<String>),
}

/// What a legacy `run` command runs under: the guard that creates pods and the ticker that keeps looking at
/// the account while the command blocks.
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

/// Wait for ssh, then atomically write `/run/poot/deadline` for `poot-deadman` before anything else runs, so
/// every later failure (and this process dying) is bounded by it. The deadline is `now + ttl`, capped to the
/// pod's limit in the ledger (`ledger.expires_at`), so the pod is never told to live past the instant every
/// process deletes it at. Returns the written unix timestamp.
pub(super) fn ready_pod<R: Remote + ?Sized>(
    db: &Db,
    pod_id: &str,
    remote: &R,
    ssh_timeout: Duration,
    ttl: Duration,
) -> Result<i64> {
    remote.wait_ssh(ssh_timeout)?;
    let now = now_secs();
    let mut deadline_unix = now.saturating_add(ttl.as_secs() as i64);
    if let Some(pod) = db.spend_live_pod(pod_id)? {
        deadline_unix = deadline_unix.min(pod.expires_at);
    }
    write_pod_deadline(remote, deadline_unix)?;
    Ok(deadline_unix)
}

/// Atomically write `/run/poot/deadline` on the pod so `poot-deadman` deletes the pod at `deadline_unix`
/// (unix seconds).
#[expect(
    clippy::disallowed_methods,
    reason = "legacy Remote::ssh_until step timeout; deleted when `run` moves to pool in ADR-0121 stage 3"
)]
fn write_pod_deadline<R: Remote + ?Sized>(remote: &R, deadline_unix: i64) -> Result<()> {
    let remaining_min = (deadline_unix - now_secs()).max(0) / 60;
    log(format!(
        "pod removes itself at {} (in ~{remaining_min} min; /run/poot/deadline={deadline_unix})",
        iso_from_secs(deadline_unix)
    ));
    remote_checked(
        remote,
        &write_deadline_command(Timestamp::from_secs(deadline_unix)),
        Instant::now() + REMOTE_STEP_BUDGET,
        "pod deadline",
    )?;
    Ok(())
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
