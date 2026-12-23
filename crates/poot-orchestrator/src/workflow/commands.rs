//! The `image`, `logs` and `status` commands.

use super::{
    Context, Db, Duration, ImageArgs, LogsArgs, Result, RunPod, anyhow, bail, list_logs, log,
    logs_dir, read_log_tail, record_gone_pods, repo_root, run_streaming, set_log_sink,
};

/// Build (and optionally push) the bench image with podman, logging to stdout and
/// `<state_dir>/logs/image-<tag>.log`.
pub(crate) fn cmd_image(a: &ImageArgs) -> Result<()> {
    let image = format!("ghcr.io/{}/poot-bench:{}", a.owner, a.tag);
    set_log_sink(&logs_dir().join(format!("image-{}.log", a.tag)));
    let ctx = repo_root()?.join("benchmarks");
    let mut smoke_done = false;
    if !a.no_build {
        log(format!(
            "building {image}  (dockerfile={}, context={})",
            a.dockerfile,
            ctx.display()
        ));
        // --format docker for compatibility with RunPod's puller.
        let rc = run_streaming(&format!(
            "cd {} && podman build --format docker -f {} -t {} .",
            ctx.display(),
            a.dockerfile,
            image
        ))?;
        if rc != 0 {
            bail!(
                "podman build failed (rc={rc}) - see {}/image-{}.log",
                logs_dir().display(),
                a.tag
            );
        }
        log(format!("build complete: {image}"));
        smoke_image(&image)?;
        smoke_done = true;
    }
    if a.push {
        if !smoke_done {
            smoke_image(&image)?;
        }
        log(format!("pushing {image} (needs `podman login ghcr.io`)"));
        let rc = run_streaming(&format!("podman push {image}"))?;
        if rc != 0 {
            bail!("podman push failed (rc={rc})");
        }
        log(format!("push complete: {image}"));
    }
    if !a.push {
        log("not pushed (pass --push to publish)");
    }
    Ok(())
}

pub(super) fn smoke_image(image: &str) -> Result<()> {
    log(format!("smoke checking {image}"));
    // Ubuntu's `vulkaninfo --help` prints usage and may return 1, so require the text, not just rc=0.
    let smoke = concat!(
        r#"set -euo pipefail; "#,
        r#"ldconfig -p | grep -q "libvulkan.so.1"; "#,
        r#"command -v vulkaninfo >/dev/null; "#,
        r#"help_rc=0; vulkaninfo --help >/tmp/vulkaninfo-help 2>&1 || help_rc=$?; "#,
        r#"test "$help_rc" -eq 0 -o "$help_rc" -eq 1; grep -q "USAGE" /tmp/vulkaninfo-help; "#,
        r#"test -x /usr/local/bin/poot-deadman; bash -n /usr/local/bin/poot-deadman; "#,
        r#"/usr/local/bin/runpodctl --version | grep -q "3.2.0"; "#,
        r#"/opt/tf-venv/bin/python -c "import transformers, torch; print(\"tf\", transformers.__version__)"; "#,
        "ls /opt/vllm-venv/bin/python ",
        "/opt/llama.cpp/build/bin/llama-bench ",
        "/opt/benchmarks/runners/candle/target/release/bench-candle-runner",
    );
    let rc = run_streaming(&format!("podman run --rm {image} bash -lc '{smoke}'"))?;
    if rc != 0 {
        log(format!("image smoke failed (rc={rc})"));
        bail!("image smoke failed (rc={rc})");
    }
    log(format!("image smoke complete: {image}"));
    Ok(())
}

/// Tail a run/build log, or list available logs when no name is given.
#[expect(
    clippy::disallowed_methods,
    reason = "interactive `logs --follow` CLI tail loop outside pool scheduler"
)]
pub(crate) fn cmd_logs(a: &LogsArgs) -> Result<()> {
    let Some(name) = &a.name else {
        for (name, size, mtime) in list_logs() {
            println!("{name}\t{:>8} KB\t(mtime {mtime})", size / 1024);
        }
        return Ok(());
    };
    let tail = read_log_tail(name, a.tail).ok_or_else(|| anyhow!("no such log: {name}"))?;
    println!("{tail}");
    if a.follow {
        let mut seen = tail.len();
        loop {
            std::thread::sleep(Duration::from_secs(2));
            if let Some(full) = read_log_tail(name, usize::MAX)
                && full.len() > seen
            {
                print!("{}", &full[seen..]);
                use std::io::Write as _;
                let _ = std::io::stdout().flush();
                seen = full.len();
            }
        }
    }
    Ok(())
}

static API_KEY_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Number of times [`runpod_api_key`] has been called in this process (checked by simulate-mode isolation in
/// both production `dev sim` and tests, design 9.3).
pub(crate) fn api_key_read_count() -> usize {
    API_KEY_READS.load(std::sync::atomic::Ordering::SeqCst)
}

/// The RunPod API key, read from `RUNPOD_API_KEY` only: a key given as a command-line argument is
/// visible to every local user in the process list.
pub(crate) fn runpod_api_key() -> Result<String> {
    API_KEY_READS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    std::env::var("RUNPOD_API_KEY")
        .ok()
        .filter(|k| !k.is_empty())
        .ok_or_else(|| anyhow!("RUNPOD_API_KEY is not set"))
}

/// `status` shows the DB, so first record the pods RunPod no longer lists when that can be asked. It deletes
/// nothing. Best effort: no API key or a failed list is logged and the DB is shown as it is (nothing is marked on a
/// failed list).
pub(crate) fn reconcile_for_status(db: &Db) {
    let outcome = runpod_api_key()
        .and_then(|key| Ok(RunPod::new(key)?))
        .and_then(|rp| record_gone_pods(db, &rp));
    if let Err(e) = outcome {
        log(format!("status shows the DB unreconciled: {e:#}"));
    }
}

pub(crate) fn cmd_status(db: &Db, state_db: &str) -> Result<()> {
    let stdout = std::io::stdout();
    write_status(db, state_db, &mut stdout.lock())
}

pub(crate) fn write_status(db: &Db, state_db: &str, out: &mut impl std::io::Write) -> Result<()> {
    let results_opt = super::results_dir().ok();
    write_status_with_results(db, state_db, results_opt.as_deref(), out)
}

pub(crate) fn write_status_with_results(
    db: &Db,
    state_db: &str,
    results: Option<&std::path::Path>,
    out: &mut impl std::io::Write,
) -> Result<()> {
    let state_id = db.state_id()?;
    let pod_prefix = db.pod_owner_prefix()?;
    let attempts = db.recent_attempts(10)?;
    let pods = db.live_pods()?;
    let leader = db.scheduler_leader()?;
    let active_jobs = db.active_jobs()?;
    let active_leases = db.active_leases()?;
    let known_ids: Vec<String> = active_jobs
        .iter()
        .flat_map(|j| [j.id.clone(), j.plan_id.clone()])
        .collect();
    let standalone_local = results
        .map(|r| {
            crate::progress::discover_active_local(
                r,
                &known_ids,
                crate::progress::is_local_pid_alive,
            )
        })
        .unwrap_or_default();
    let write_result = (|| -> std::io::Result<()> {
        // Print the resolved DB path, state id, and pod prefix so a split-state bug or foreign pod is visible.
        writeln!(out, "state db: {state_db}")?;
        writeln!(out, "state id: {state_id} (pod prefix: {pod_prefix})")?;
        if let Some(l) = &leader {
            writeln!(
                out,
                "scheduler: pid {} on {} (hb {}, liveness {:?})",
                l.owner.pid,
                l.owner.hostname,
                crate::clock::iso_from_secs(l.heartbeat_at),
                l.owner.local_liveness()
            )?;
        }
        for job in &active_jobs {
            writeln!(
                out,
                "job {}  {:6}  {:10}  class={}  pod={}  lease={}  repeats={}/{}  charged={}",
                job.id,
                job.kind.as_str(),
                job.state.as_str(),
                job.class_id,
                job.pod_id.as_deref().unwrap_or("-"),
                job.lease_token
                    .map_or_else(|| "-".to_string(), |t| t.to_string()),
                job.repeats_gathered,
                job.repeats,
                job.attempts_charged,
            )?;
            if let Some(res_dir) = results {
                let live = crate::progress::read_progress_json(res_dir, &job.id)
                    .or_else(|| crate::progress::read_progress_json(res_dir, &job.plan_id));
                if let Some(prog) = live {
                    writeln!(out, "  live: {}", prog.summary_line())?;
                } else if let Some(txt) = crate::gather::read_progress(res_dir, &job.id)
                    .or_else(|| crate::gather::read_progress(res_dir, &job.plan_id))
                {
                    writeln!(out, "  live: {txt}")?;
                }
            }
        }
        for prog in &standalone_local {
            writeln!(
                out,
                "local {}  pid={}  {}",
                prog.run_id,
                prog.pid.map_or_else(|| "-".to_string(), |p| p.to_string()),
                prog.summary_line()
            )?;
        }
        for attempt in &attempts {
            writeln!(
                out,
                "attempt {}#{}  {:18}  pod={}  charged={}  {}",
                attempt.job_id,
                attempt.attempt_n,
                attempt.cause.map_or("ok", |cause| cause.as_str()),
                attempt.pod_id.as_deref().unwrap_or("-"),
                attempt.charged,
                attempt.detail.as_deref().unwrap_or(""),
            )?;
        }
        for lease in &active_leases {
            writeln!(
                out,
                "lease #{}  {:8}  job={}  pod={}  expires={}  deadman={}",
                lease.token,
                lease.state.as_str(),
                lease.job_id,
                lease.pod_id,
                crate::clock::iso_from_secs(lease.expires_at),
                crate::clock::iso_from_secs(lease.deadline_at),
            )?;
        }
        for pod in &pods {
            writeln!(out, "{}", pod_status_line(pod))?;
        }
        Ok(())
    })();
    finish_status_output(write_result)
}

/// One live pod as `status` prints it: its cloud and what it bills per hour.
pub(super) fn pod_status_line(pod: &crate::db::Pod) -> String {
    let price = pod.cost_per_hr.map_or_else(
        || "price unknown".to_string(),
        |cost| format!("{cost:.2} per hour"),
    );
    format!(
        "pod {}  {:11}  {}  {}  {price}",
        pod.id, pod.status, pod.gpu_type, pod.cloud
    )
}

pub(crate) fn finish_status_output(write_result: std::io::Result<()>) -> Result<()> {
    match write_result {
        // A pager or `head` closing stdout is a successful short read, not an
        // orchestrator failure. The standard print macros panic in this case.
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error).context("write status output"),
        Ok(()) => Ok(()),
    }
}
