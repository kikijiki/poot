//! Running a sweep on a pod and gathering its results.

use super::{
    Context, Cursor, Db, Duration, HostFault, Instant, Model, POD_PATH, PodLost, Result, Run,
    RunArgs, SSH_UNREACHABLE, SetupFault, SpendGuard, bail, heal, log, pinned_digest, pod_alive,
    repo_root, results_dir, sh, ssh, sweep_run_id,
};
use crate::gather::{self, Gathered};

/// One incremental gather pass over `dirs`: the complete sets on the pod that are not yet local are copied,
/// each checked with the harness's identity rule.
pub(super) fn gather_pass(ep: &dyn gather::PodFiles, dirs: &[String]) -> Result<Gathered> {
    let results = results_dir()?;
    let harness = repo_root()?.join("benchmarks").join("harness");
    let (staging, rejected) = gather::side_dirs(&results);
    gather::gather_sets(ep, &results, &staging, &rejected, dirs, &|set| {
        gather::harness_identity_errors(&harness, set)
    })
}

/// The shell command that sweeps one model on the pod. The poot runner embeds its own build sha at build time and
/// reports it, with its backend, on every result row; the image the pod runs is not visible to the harness, so
/// its `sha256:` digest is passed in and lands in `env.json`.
/// `POD_PATH` restores uv, the poot bin and cuda that the ssh shell drops.
pub(super) fn sweep_command(
    image_digest: &str,
    models_root: &str,
    model: &str,
    run_id: &str,
    scenario: &str,
    repeats: u32,
    present: &[u32],
) -> String {
    // Repeats whose sets are already local are not run again: the sets of a resumed run are one set.
    let skip = if present.is_empty() {
        String::new()
    } else {
        let list: Vec<String> = present.iter().map(u32::to_string).collect();
        format!(" --skip-repeats {}", list.join(","))
    };
    format!(
        "{POD_PATH} cd /opt/benchmarks && MODELS_DIR={models_root} POOT_BENCH_IMAGE_DIGEST={image_digest} POOT_BENCH_POOT_BIN=/root/poot-bench-runner \
         ./run-sweep.sh --model {model} --scenario {scenario} --run-id {run_id} --repeats {repeats}{skip} --skip-unsupported"
    )
}

/// The tmux session and the log file of one model's sweep on the pod.
pub(super) fn sweep_session(model: &str) -> String {
    format!("sweep_{}", model.replace(['.', '-'], "_"))
}

pub(super) fn sweep_log(model: &str) -> String {
    format!("/tmp/sweep-{model}.log")
}

/// The shell command that stops a model's sweep on the pod and drops its log, so the sweep starts again from scratch.
pub(super) fn stop_sweep_command(model: &str) -> String {
    format!(
        "tmux kill-session -t {} 2>/dev/null; rm -f {}",
        sweep_session(model),
        sweep_log(model)
    )
}

/// What the sweep loop reports to and reads about the pod it watches.
pub(super) struct Watch<'a> {
    pub(super) pod_id: Option<&'a str>,
    pub(super) cursor: &'a Cursor,
}

pub(super) fn sweep(
    db: &Db,
    rp: &SpendGuard<'_>,
    run: &Run,
    models: &[Model],
    ep: &ssh::Endpoint,
    a: &RunArgs,
    watch: &Watch<'_>,
) -> Result<()> {
    let (pod_id, cursor) = (watch.pod_id, watch.cursor);
    let image_digest = pinned_digest(&run.image).with_context(|| {
        format!(
            "run {} names an image that is not pinned to a digest",
            run.id
        )
    })?;
    for m in models {
        cursor.set(Some(&m.id), "sweep");
        let st = db.model_state(&run.id, &m.id)?;
        if st.sweep_done {
            log(format!("  {} sweep already done", m.id));
            continue;
        }
        let base = sweep_run_id(db, run, &m.id)?;
        let dirs = run.model_snapshot_dirs(&base);
        let present = gather::repeats_present(&results_dir()?, &dirs);
        if present.len() == dirs.len() {
            log(format!(
                "  {}: all {} repeat(s) already gathered locally; nothing to sweep",
                m.id,
                dirs.len()
            ));
            db.set_model_sweep(&run.id, &m.id, true, Some(&base))?;
            db.set_model_gathered(&run.id, &m.id)?;
            continue;
        }
        let remaining = u64::try_from(dirs.len() - present.len()).unwrap_or(1);
        let sess = sweep_session(&m.id);
        let logf = sweep_log(&m.id);
        // Done only if the wrapper appended SWEEP_EXIT=0. A non-zero marker is a failed prior attempt and
        // is re-run, not reported as complete.
        let succeeded = ep
            .ssh(&format!(
                "grep -q 'SWEEP_EXIT=0' {logf} 2>/dev/null && echo Y || echo N"
            ))?
            .stdout
            .contains('Y');
        // A live tmux session means a sweep is in flight; resume reattaches.
        let running = ep
            .ssh(&format!(
                "tmux has-session -t {sess} 2>/dev/null && echo Y || echo N"
            ))?
            .stdout
            .contains('Y');
        if !succeeded {
            if !running {
                log(format!("=== sweep: {} (tmux {sess}) ===", m.id));
                let cmd = sweep_command(
                    image_digest,
                    a.models_root(),
                    &m.id,
                    &base,
                    &run.scenario,
                    run.repeats,
                    &present,
                );
                start_sweep(ep, &sess, &logf, &cmd)?;
            } else {
                log(format!(
                    "=== sweep: {} (reattaching to live tmux {sess}) ===",
                    m.id
                ));
            }
        } else {
            log(format!("  {} sweep already complete (SWEEP_EXIT=0)", m.id));
        }
        // Poll the logfile for progress and completion (skipped if the sweep already succeeded).
        if !succeeded {
            #[expect(
                clippy::disallowed_methods,
                reason = "legacy per-run sweep poll loop; replaced in ADR-0121 stage 3"
            )]
            let deadline =
                Instant::now() + Duration::from_secs(a.sweep_timeout_s.saturating_mul(remaining));
            let mut offset = 0usize;
            // Pod-liveness watchdog: probe the RunPod API every PROBE_EVERY iterations (20s each, ~3 min)
            // and abort after MAX_STRIKES consecutive down readings (~9 min), so a deleted pod fails
            // fast while a transient API blip is forgiven.
            const PROBE_EVERY: u32 = 9;
            const MAX_STRIKES: u32 = 3;
            // Copy the sets the harness has finished every GATHER_EVERY iterations (~2 min), so a pod that
            // vanishes loses only the repeat in flight.
            const GATHER_EVERY: u32 = 6;
            let mut iters = 0u32;
            let mut strikes = 0u32;
            let mut unreachable_since: Option<Instant> = None;
            let mut mirroring = gather::Mirroring::default();
            #[expect(
                clippy::disallowed_methods,
                reason = "legacy per-run sweep poll loop; replaced in ADR-0121 stage 3"
            )]
            loop {
                if Instant::now() >= deadline {
                    gather_quietly(ep, &dirs)?;
                    return Err(PodLost {
                        pod_id: pod_id.unwrap_or("?").to_string(),
                        reason: "the sweep timed out",
                    }
                    .into());
                }
                std::thread::sleep(Duration::from_secs(20));
                iters += 1;
                if iters.is_multiple_of(GATHER_EVERY) {
                    gather_and_probe(ep, &dirs)?;
                }
                if iters.is_multiple_of(PROBE_EVERY)
                    && let Some(pid) = pod_id
                {
                    rp.tick()?;
                    if pod_alive(rp, pid) {
                        strikes = 0;
                    } else {
                        strikes += 1;
                        log(format!(
                            "  {}: pod {pid} not alive per RunPod API (strike {strikes}/{MAX_STRIKES})",
                            m.id
                        ));
                        if strikes >= MAX_STRIKES {
                            // The pod is gone: nothing more to copy, and a fault in what it wrote changes nothing.
                            let _ = gather_quietly(ep, &dirs);
                            return Err(PodLost {
                                pod_id: pid.to_string(),
                                reason: "RunPod says it is not running",
                            }
                            .into());
                        }
                    }
                }
                let polled = ep.ssh(&format!("tail -c +{} {logf} 2>/dev/null", offset + 1))?;
                // ssh exits 255 when it cannot connect. A pod that stays unreachable past the grace window is
                // lost; shorter trouble is waited out.
                if polled.code == SSH_UNREACHABLE {
                    let since = *unreachable_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= SSH_GRACE {
                        let _ = gather_quietly(ep, &dirs);
                        return Err(PodLost {
                            pod_id: pod_id.unwrap_or("?").to_string(),
                            reason: "ssh unreachable beyond the grace window",
                        }
                        .into());
                    }
                    if let Some(line) = mirroring.tick(ep, &results_dir()?, &dirs, &polled) {
                        log(line);
                    }
                    log(format!(
                        "  {}: ssh unreachable for {}s (grace {}s)",
                        m.id,
                        since.elapsed().as_secs(),
                        SSH_GRACE.as_secs()
                    ));
                    continue;
                }
                unreachable_since = None;
                let tail = polled.stdout.as_str();
                for line in tail.lines() {
                    if line.contains("[progress]")
                        || line.contains("[run]")
                        || line.trim_start().starts_with("->")
                    {
                        log(format!("  {}: {}", m.id, line.trim()));
                    }
                    if line.contains("[progress]") {
                        record_progress(&run.id, &m.id, line.trim());
                    }
                }
                offset += tail.len();
                // The cells finished so far, for the dashboard: after the poll, only when the pod answered it.
                if let Some(line) = mirroring.tick(ep, &results_dir()?, &dirs, &polled) {
                    log(line);
                }
                let done = ep
                    .ssh(&format!("grep -q SWEEP_EXIT {logf} && echo Y || echo N"))?
                    .stdout
                    .contains('Y');
                if done {
                    let exit = ep.ssh(&format!("grep SWEEP_EXIT {logf} | tail -1"))?.stdout;
                    let exit = exit.trim();
                    // The wrapper finished; bail on non-zero rather than gather an empty result set.
                    if !exit.contains("SWEEP_EXIT=0") {
                        bail!(
                            "{} sweep FAILED ({exit}); last log lines:\n{}",
                            m.id,
                            ep.ssh(&format!("tail -15 {logf}"))?.stdout.trim()
                        );
                    }
                    log(format!("  {} sweep finished ({exit})", m.id));
                    // A host that cannot run CUDA fails every cell with an error row, and the sweep still exits 0:
                    // read the log before gathering sets of errors, and replace the pod.
                    let tail = ep.ssh(&format!("tail -n 400 {logf} 2>/dev/null"))?.stdout;
                    if let Some(fault) = heal::host_fault_in(&tail) {
                        return Err(fault.into());
                    }
                    gather_quietly(ep, &dirs)?;
                    break;
                }
            }
        }
        // The harness wrote the run directories named by `sweep_run_id` (see `Run::model_snapshot_dirs`).
        db.set_model_sweep(&run.id, &m.id, true, Some(&base))?;
    }
    Ok(())
}

/// How long a pod may stay unreachable over ssh before it counts as lost.
pub(super) const SSH_GRACE: Duration = Duration::from_secs(10 * 60);

/// Start a model's sweep in a detached tmux session on the pod. A dead GPU is caught here, before a repeat starts,
/// not after the harness has swept a repeat of errors.
pub(super) fn start_sweep(
    pod: &dyn gather::PodFiles,
    sess: &str,
    logf: &str,
    cmd: &str,
) -> Result<()> {
    heal::require_gpu(pod)?;
    // `tee` truncates a stale failed log; pipefail makes SWEEP_EXIT=$? the sweep's exit, not tee's.
    let launch = format!(
        "tmux new-session -d -s {sess} 'set -o pipefail; {cmd} 2>&1 | tee {logf}; echo SWEEP_EXIT=$? >> {logf}'"
    );
    let started = pod.ssh(&launch)?;
    if !started.ok() {
        bail!(
            "remote command failed (rc={}): {launch}\n{}",
            started.code,
            started.stderr.trim()
        );
    }
    Ok(())
}

/// The periodic step of the sweep loop: copy the finished sets, then check the pod still has its GPU.
pub(super) fn gather_and_probe(pod: &dyn gather::PodFiles, dirs: &[String]) -> Result<()> {
    gather_quietly(pod, dirs)?;
    heal::require_gpu(pod)
}

/// A gather pass during the sweep: a failure is logged, not fatal (the final gather reports what is missing),
/// except a [`HostFault`] in a copied set (the pod's GPU is gone: the sweep ends there and the pod is replaced) or a
/// [`SetupFault`] (the model is not on the pod: the sweep ends there and the model is set up again).
pub(super) fn gather_quietly(ep: &dyn gather::PodFiles, dirs: &[String]) -> Result<()> {
    match gather_pass(ep, dirs) {
        Err(e)
            if e.downcast_ref::<HostFault>().is_some()
                || e.downcast_ref::<SetupFault>().is_some() =>
        {
            Err(e)
        }
        Err(e) => {
            log(format!("  incremental gather: {e:#}"));
            Ok(())
        }
        Ok(_) => Ok(()),
    }
}

/// Keep the harness's latest progress line where the dashboard can read it.
pub(super) fn record_progress(run_id: &str, model: &str, line: &str) {
    let written = results_dir()
        .and_then(|results| gather::write_progress(&results, run_id, &format!("{model}: {line}")));
    if let Err(e) = written {
        log(format!("  progress line: {e:#}"));
    }
}

pub(super) fn gather(db: &Db, run: &Run, models: &[Model], ep: &ssh::Endpoint) -> Result<()> {
    let results = results_dir()?;
    std::fs::create_dir_all(&results)?;
    for m in models {
        let st = db.model_state(&run.id, &m.id)?;
        let Some(base) = st.pod_run_id else { continue };
        if st.gathered {
            continue;
        }
        // Sets the sweep loop already copied are skipped; this pass takes what is left.
        let dirs = run.model_snapshot_dirs(&base);
        let got = gather_pass(ep, &dirs)?;
        let missing: Vec<&String> = dirs
            .iter()
            .filter(|dir| !gather::set_is_complete(&results, dir))
            .collect();
        if !missing.is_empty() {
            bail!(
                "{}: sets {missing:?} are not gathered (rejected by the identity check: {:?})",
                m.id,
                got.rejected
            );
        }
        db.set_model_gathered(&run.id, &m.id)?;
    }
    Ok(())
}

pub(super) fn postprocess() -> Result<()> {
    let bench = repo_root()?.join("benchmarks");
    log("regenerating results/INDEX.md");
    let _ = sh(
        std::process::Command::new("uv")
            .args(["run", "bench", "index"])
            .current_dir(&bench),
        "bench index",
    );
    Ok(())
}

// The pod id may have been set mid-run, so re-read it from the DB.
impl Run {
    pub(crate) fn pod_id_now(&self, db: &Db) -> Option<String> {
        db.pod_id_for_run(&self.id)
            .ok()
            .flatten()
            .or_else(|| self.pod_id.clone())
    }
}
