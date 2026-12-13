//! Client commands (`scheduler`, `exec`, `hold`, `release`) for the pool of one (design 4.4, 8.2, 9.6).
//!
//! Clients (`exec`, `hold`) NEVER spawn the scheduler service: they validate inputs, resolve image digests,
//! compute SHA-256 digests for local uploads, commit job + class rows to SQLite, and follow progress until
//! completion or lease grant.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use ring::digest::{Context as ShaContext, SHA256};

use crate::cli::{ExecArgs, HoldArgs, ReleaseArgs, SchedulerArgs};
use crate::clock::{Clock, SystemClock, iso_from_secs, new_exec_run_id};
use crate::db::pool::{ExecJobPayload, HoldJobPayload, UploadSpec};
use crate::db::{Db, ExecOwner, GpuClassConfig, JobKind, JobState, PodShapeSnapshot, PoolJob};
use crate::image_resolve::{ImageLabels, RegistryV2Resolver, pin_image, pinned_digest};
use crate::logging::{log, logs_dir};
use crate::runpod::{RunPod, SpendLimits, gpu_class, normalize_gpu_type_id};
use crate::workflow::{build_exec_create_env, expand_tilde, runpod_api_key};

use super::decide::{
    DEFAULT_IDLE_TTL_SECS, DEFAULT_MAX_AGE_SECS, MAX_BOOT_DEADLINE_SECS, MIN_BOOT_DEADLINE_SECS,
    SchedulerPolicy,
};
use super::engine::{SCHEDULER_TICK_INTERVAL, Scheduler, SchedulerConfig, SshShellFactory};
use super::leader::LeaderAcquire;
use super::transfers::LocalTransferPool;

/// How often `exec` and `hold` poll SQLite while following a submitted job.
const CLIENT_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Compute the lowercase hex SHA-256 digest and byte size of a local file for content-addressed uploads.
pub(crate) fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("open upload file {}", path.display()))?;
    let bytes = file.metadata()?.len();
    let mut ctx = ShaContext::new(&SHA256);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let digest = ctx.finish();
    let mut hex = String::with_capacity(64);
    for b in digest.as_ref() {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok((hex, bytes))
}

/// Derive a deterministic class id when `--gpu-class` is omitted: canonicalizes the full pod shape
/// (`gpu_types`, `gpu_count`, `clouds`, `image`, `container_disk_gb`, `min_cuda`, `data_centers`, `env`)
/// so two invocations with the exact same pod shape share one warm pool pod while any shape difference
/// gets a separate class id.
pub(crate) fn derive_class_id(explicit: Option<&str>, cfg: &GpuClassConfig) -> String {
    if let Some(id) = explicit {
        return id.to_string();
    }
    let norm_gpus: Vec<String> = cfg
        .gpu_types
        .iter()
        .map(|g| normalize_gpu_type_id(g).to_string())
        .collect();
    let norm_clouds: Vec<String> = cfg.clouds.iter().map(|c| c.to_ascii_uppercase()).collect();
    let snap = PodShapeSnapshot::from_class(cfg);
    let canonical = serde_json::to_vec(&(
        &norm_gpus,
        &norm_clouds,
        &cfg.image,
        snap.container_disk_gb,
        snap.gpu_count,
        &snap.min_cuda,
        &snap.data_centers,
        &snap.env_sha256,
    ))
    .unwrap_or_default();
    let digest = ring::digest::digest(&SHA256, &canonical);
    let mut short_hex = String::with_capacity(12);
    for b in &digest.as_ref()[..6] {
        short_hex.push_str(&format!("{b:02x}"));
    }
    let gpu_slug = gpu_class(&norm_gpus.join(","));
    let cloud_slug = norm_clouds.join("+").to_ascii_lowercase();
    format!(
        "ad-hoc:{gpu_slug}:x{}:{cloud_slug}:{}g:{short_hex}",
        cfg.gpu_count, cfg.container_disk_gb
    )
}

/// Run the continuous scheduler service (`poot-orchestrator scheduler [--shadow]`).
pub(crate) fn cmd_scheduler(db: &Db, a: SchedulerArgs) -> Result<()> {
    let key = runpod_api_key()?;
    let rp = RunPod::new(key)?;
    let clock: Arc<dyn Clock + Send + Sync> = Arc::new(SystemClock::start());
    let ssh_key = expand_tilde(&a.ssh_key);
    let pubkey = std::fs::read_to_string(expand_tilde(&format!("{}.pub", a.ssh_key)))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let known_hosts = logs_dir().join("scheduler-known-hosts");
    let shells = Box::new(SshShellFactory::new(Arc::clone(&clock), known_hosts));
    let transfers = Box::new(LocalTransferPool::start(Arc::clone(&clock)));
    let owner = if a.shadow {
        None
    } else {
        Some(ExecOwner::current().context("read scheduler owner identity")?)
    };

    let mut scheduler = Scheduler::new(
        db,
        rp,
        Arc::clone(&clock),
        shells,
        transfers,
        owner,
        SchedulerConfig {
            shadow: a.shadow,
            identity_check: crate::gather::harness_identity_errors,
            default_ssh_key: ssh_key,
            default_pubkey: pubkey,
            policy: SchedulerPolicy::default(),
            spend_limits: SpendLimits::STANDARD,
        },
        clock.now().as_secs() as u64,
    );

    match scheduler.acquire_leadership(|o| o.local_liveness())? {
        LeaderAcquire::Acquired { .. } => {}
        LeaderAcquire::RefusedHeld { holder } => {
            bail!(
                "another scheduler is already active (pid {} on {}, last heartbeat {}); refusing to start",
                holder.owner.pid,
                holder.owner.hostname,
                iso_from_secs(holder.heartbeat_at)
            );
        }
        LeaderAcquire::LatchedUnknown { holder } => {
            bail!(
                "existing scheduler leader (pid {} on {}, ns {}) has unknown liveness and stale heartbeat ({}); \
                 latched `leader-unknown` halt and refusing takeover",
                holder.owner.pid,
                holder.owner.hostname,
                holder.owner.pid_ns,
                iso_from_secs(holder.heartbeat_at)
            );
        }
    }

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        let _ = ctrlc::set_handler(move || {
            stop.store(true, Ordering::SeqCst);
        });
    }

    let tick_interval = Duration::from_secs(a.tick_secs.max(1));
    log(format!(
        "scheduler started (shadow={}, tick={}s)",
        a.shadow,
        tick_interval.as_secs()
    ));

    while !stop.load(Ordering::SeqCst) {
        if let Err(err) = scheduler.tick() {
            log(format!("scheduler tick error: {err:#}"));
        }
        if a.once || stop.load(Ordering::SeqCst) {
            break;
        }
        let target = clock.monotonic().saturating_add(tick_interval);
        while !stop.load(Ordering::SeqCst) && clock.monotonic() < target {
            let step = clock
                .monotonic()
                .saturating_add(Duration::from_secs(1))
                .min(target);
            clock.sleep_until(step);
        }
    }

    scheduler.release_leadership()?;
    log("scheduler stopped cleanly");
    Ok(())
}

/// Resolve the effective CUDA floor for a pool job (`--min-cuda-version` when passed, else the image's
/// `org.poot.bench.min-cuda` label, else none).
fn resolve_min_cuda(
    explicit: Option<crate::cuda::CudaVersion>,
    pinned_image: &str,
    labels: &dyn ImageLabels,
) -> Option<String> {
    if explicit.is_some() {
        return explicit.map(|v| v.to_string());
    }
    match crate::image_resolve::image_min_cuda(labels, pinned_image) {
        Ok(Some(floor)) => {
            log(format!(
                "  {pinned_image} declares a host CUDA floor of {floor}"
            ));
            Some(floor.to_string())
        }
        Ok(None) => None,
        Err(e) => {
            log(format!("  image CUDA floor: {e}; no floor"));
            None
        }
    }
}

/// Submit an `exec` job to the pool and follow it until completion (design 8.2).
pub(crate) fn cmd_exec_pool(db: &Db, a: ExecArgs) -> Result<()> {
    let clock = SystemClock::start();
    let now_s = clock.now().as_secs();
    let max_burn = a.spend.max_burn(a.max_price_per_hour)?;

    // Validate and SHA-256 hash every local upload upfront before making any network calls.
    let mut uploads = Vec::new();
    if let Some(bin) = &a.bin {
        let path = PathBuf::from(bin);
        let base = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "binary".to_string());
        let (sha256, bytes) = sha256_file(&path)?;
        uploads.push(UploadSpec {
            local_path: path
                .canonicalize()
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned(),
            remote_path: format!("/root/{base}"),
            sha256,
            bytes,
            patchelf: true,
        });
    }
    for raw in &a.uploads {
        let (local, remote) = raw
            .split_once(':')
            .ok_or_else(|| anyhow!("--upload must be local:remote, got {raw:?}"))?;
        let path = PathBuf::from(local);
        let (sha256, bytes) = sha256_file(&path)?;
        uploads.push(UploadSpec {
            local_path: path
                .canonicalize()
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned(),
            remote_path: remote.to_string(),
            sha256,
            bytes,
            patchelf: false,
        });
    }

    // Resolve image to digest before recording anything.
    let resolver = RegistryV2Resolver::new()?;
    let pinned_image = pin_image(&resolver, &a.image)
        .with_context(|| format!("pin image {} to a digest", a.image))?;
    let image_digest = pinned_digest(&pinned_image)
        .unwrap_or(&pinned_image)
        .to_string();

    let mut env = HashMap::new();
    if !a.env.is_empty() {
        env = build_exec_create_env("", &a.env)?;
        env.remove("PUBLIC_KEY");
    }
    let gpu_types: Vec<String> = a
        .gpu_types
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| normalize_gpu_type_id(s).to_string())
        .collect();
    let clouds: Vec<String> = a.cloud.tiers().iter().map(ToString::to_string).collect();
    let boot_deadline_secs =
        (a.provision_timeout_s as i64).clamp(MIN_BOOT_DEADLINE_SECS, MAX_BOOT_DEADLINE_SECS);
    let min_cuda = resolve_min_cuda(a.min_cuda_version, &pinned_image, &resolver);
    let mut class_cfg = GpuClassConfig {
        id: String::new(),
        gpu_types,
        clouds,
        image: pinned_image,
        container_disk_gb: a.container_disk_gb,
        gpu_count: a.gpu_count,
        min_cuda,
        max_price_per_hour: a.max_price_per_hour,
        idle_ttl_secs: DEFAULT_IDLE_TTL_SECS,
        boot_deadline_secs,
        max_age_secs: DEFAULT_MAX_AGE_SECS,
        data_centers: a.data_center.clone(),
        env,
        min_uplink_mbps: 1.0,
    };
    let class_id = derive_class_id(a.gpu_class.as_deref(), &class_cfg);
    class_cfg.id.clone_from(&class_id);

    let job_id = new_exec_run_id();
    let log_path = logs_dir().join(format!("{job_id}.log"));
    let payload = ExecJobPayload {
        cmd: a.cmd.clone(),
        setup: a.setup.clone(),
        uploads,
        ssh_key: a.ssh_key.clone(),
        log_path: log_path.to_string_lossy().into_owned(),
        image_digest,
    };
    let budget_s = a.max_cmd.as_secs() as i64;
    let job = PoolJob {
        id: job_id.clone(),
        plan_id: job_id.clone(),
        kind: JobKind::Exec,
        class_id: class_id.clone(),
        state: JobState::Queued,
        budget_usd: a.spend.budget_usd,
        max_burn_usd_per_hour: max_burn,
        max_price_per_hour: a.max_price_per_hour,
        est_s: budget_s,
        budget_s,
        give_up_at: a.give_up_after_min.map(|m| now_s + (m as i64) * 60),
        payload_json: serde_json::to_string(&payload)?,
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

    db.spend_atomically(|| {
        db.admit_gpu_class(&class_cfg, now_s)?;
        db.insert_job(&job)?;
        Ok(())
    })?;

    log(format!(
        "submitted exec job {job_id} on class {class_id} (budget={:.2} USD, max_cmd={}s)",
        a.spend.budget_usd, budget_s
    ));
    warn_if_scheduler_absent(db, now_s);

    // Follow job output and state until terminal.
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = Arc::clone(&cancel);
        let _ = ctrlc::set_handler(move || {
            cancel.store(true, Ordering::SeqCst);
        });
    }
    let mut log_offset = 0u64;
    loop {
        if cancel.load(Ordering::SeqCst) {
            let now = clock.now().as_secs();
            db.update_job_state(
                &job_id,
                JobState::Cancelled,
                Some(130),
                Some("cancelled by user signal"),
                now,
            )?;
            bail!("exec job {job_id} cancelled");
        }
        let mut stdout = std::io::stdout().lock();
        if poll_exec_job_once(db, &job_id, &log_path, &mut log_offset, &mut stdout)? {
            return Ok(());
        }
        drop(stdout);
        clock.sleep(CLIENT_POLL_INTERVAL);
    }
}

/// Submit a `hold` lease request and wait until the scheduler grants it, printing the SSH endpoint (design 8.2).
pub(crate) fn cmd_hold(db: &Db, a: HoldArgs) -> Result<()> {
    let clock = SystemClock::start();
    let now_s = clock.now().as_secs();
    let max_burn = a.spend.max_burn(a.max_price_per_hour)?;

    let resolver = RegistryV2Resolver::new()?;
    let pinned_image = pin_image(&resolver, &a.image)
        .with_context(|| format!("pin image {} to a digest", a.image))?;

    let gpu_types: Vec<String> = a
        .gpu_types
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| normalize_gpu_type_id(s).to_string())
        .collect();
    let clouds: Vec<String> = a.cloud.tiers().iter().map(ToString::to_string).collect();
    let boot_deadline_secs =
        (a.provision_timeout_s as i64).clamp(MIN_BOOT_DEADLINE_SECS, MAX_BOOT_DEADLINE_SECS);
    let min_cuda = resolve_min_cuda(a.min_cuda_version, &pinned_image, &resolver);
    let mut class_cfg = GpuClassConfig {
        id: String::new(),
        gpu_types,
        clouds,
        image: pinned_image,
        container_disk_gb: a.container_disk_gb,
        gpu_count: a.gpu_count,
        min_cuda,
        max_price_per_hour: a.max_price_per_hour,
        idle_ttl_secs: DEFAULT_IDLE_TTL_SECS,
        boot_deadline_secs,
        max_age_secs: DEFAULT_MAX_AGE_SECS,
        data_centers: a.data_center.clone(),
        env: HashMap::new(),
        min_uplink_mbps: 1.0,
    };
    let class_id = derive_class_id(a.gpu_class.as_deref(), &class_cfg);
    class_cfg.id.clone_from(&class_id);

    let duration_secs = a.duration.as_secs() as i64;
    let job_id = format!("hold-{now_s}-{}", std::process::id());
    let payload = HoldJobPayload {
        duration_secs,
        ssh_key: a.ssh_key.clone(),
        release_requested: false,
    };
    let job = PoolJob {
        id: job_id.clone(),
        plan_id: job_id.clone(),
        kind: JobKind::Hold,
        class_id: class_id.clone(),
        state: JobState::Queued,
        budget_usd: a.spend.budget_usd,
        max_burn_usd_per_hour: max_burn,
        max_price_per_hour: a.max_price_per_hour,
        est_s: duration_secs,
        budget_s: duration_secs,
        give_up_at: a.give_up_after_min.map(|m| now_s + (m as i64) * 60),
        payload_json: serde_json::to_string(&payload)?,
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

    db.spend_atomically(|| {
        db.admit_gpu_class(&class_cfg, now_s)?;
        db.insert_job(&job)?;
        Ok(())
    })?;

    log(format!(
        "submitted hold {job_id} on class {class_id} for {}s (budget={:.2} USD)",
        duration_secs, a.spend.budget_usd
    ));
    warn_if_scheduler_absent(db, now_s);

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = Arc::clone(&cancel);
        let _ = ctrlc::set_handler(move || {
            cancel.store(true, Ordering::SeqCst);
        });
    }
    loop {
        if cancel.load(Ordering::SeqCst) {
            let now = clock.now().as_secs();
            cancel_queued_hold(db, &job_id, now)?;
            bail!("hold job {job_id} cancelled");
        }
        let Some(cur) = db.job(&job_id)? else {
            bail!("hold job {job_id} disappeared from state DB");
        };
        if cur.state == JobState::Running
            && let (Some(pod_id), Some(token)) = (&cur.pod_id, cur.lease_token)
            && let Some(pod) = db.pool_pod(pod_id)?
            && let Some(lease) = db.lease_by_token(token)?
        {
            let host = pod.ssh_host.as_deref().unwrap_or("?");
            let port = pod.ssh_port.unwrap_or(22);
            println!("hold job:    {job_id}");
            println!("lease token: {token}");
            println!("pod id:      {pod_id}");
            println!("ssh:         ssh -i {} -p {port} root@{host}", a.ssh_key);
            println!("expires at:  {}", iso_from_secs(lease.expires_at));
            println!("pod deadman: {}", iso_from_secs(lease.deadline_at));
            println!("release:     poot-orchestrator release {job_id}");
            return Ok(());
        }
        if cur.state.is_terminal() || cur.state == JobState::Blocked {
            bail!(
                "hold job {job_id} ended {:?}: {}",
                cur.state,
                cur.reason.as_deref().unwrap_or("unknown")
            );
        }
        clock.sleep(CLIENT_POLL_INTERVAL);
    }
}

/// Cancel a `hold` job when the user hits Ctrl-C while waiting for a pod: if still `Queued`, marks it
/// `Cancelled` so the scheduler never provisions a pod for it; if it raced into `Running`, requests early
/// release so the pod returns to `IDLE`.
pub(crate) fn cancel_queued_hold(db: &Db, job_id: &str, now_s: i64) -> Result<()> {
    let Some(cur) = db.job(job_id)? else {
        return Ok(());
    };
    if cur.state == JobState::Queued {
        db.update_job_state(
            job_id,
            JobState::Cancelled,
            Some(130),
            Some("cancelled by user signal while queued"),
            now_s,
        )?;
    } else if !cur.state.is_terminal() {
        let _ = db.request_hold_release(job_id, now_s)?;
    }
    Ok(())
}

/// Request early release of an active `hold` lease so the scheduler re-probes and returns the pod to `IDLE`
/// (design 4.3, 4.5, 8.2).
pub(crate) fn cmd_release(db: &Db, a: ReleaseArgs) -> Result<()> {
    let clock = SystemClock::start();
    let now_s = clock.now().as_secs();

    // Accept either a hold job id or a numeric lease token.
    let job_id = if let Ok(token) = a.target.parse::<i64>() {
        db.lease_by_token(token)?
            .map(|l| l.job_id)
            .ok_or_else(|| anyhow!("no lease with token {token}"))?
    } else {
        a.target.clone()
    };

    if !db.request_hold_release(&job_id, now_s)? {
        bail!("no active hold job {job_id} to release");
    }
    log(format!(
        "release requested for hold {job_id}; waiting for scheduler to return pod to IDLE"
    ));
    let deadline = clock.deadline(SCHEDULER_TICK_INTERVAL * 3);
    while clock.monotonic() < deadline {
        if let Some(cur) = db.job(&job_id)?
            && cur.state.is_terminal()
        {
            log(format!("hold {job_id} released"));
            return Ok(());
        }
        clock.sleep(CLIENT_POLL_INTERVAL);
    }
    log(format!(
        "release recorded for hold {job_id}; scheduler will complete return on its next tick"
    ));
    Ok(())
}

pub(crate) fn warn_if_scheduler_absent(db: &Db, now_s: i64) {
    let fresh = db
        .scheduler_heartbeat()
        .ok()
        .flatten()
        .is_some_and(|hb| now_s - hb <= 120);
    if !fresh {
        log(
            "WARNING: no fresh scheduler heartbeat in state DB; ensure `poot-scheduler.service` \
             (or `poot-orchestrator scheduler`) is running",
        );
    }
}

fn poll_exec_job_once(
    db: &Db,
    job_id: &str,
    log_path: &Path,
    log_offset: &mut u64,
    out: &mut dyn std::io::Write,
) -> Result<bool> {
    stream_log_tail_to(log_path, log_offset, out);
    let Some(cur) = db.job(job_id)? else {
        bail!("exec job {job_id} disappeared from state DB");
    };
    if cur.state.is_terminal() {
        stream_log_tail_to(log_path, log_offset, out);
        if cur.state == JobState::Done && cur.exit_code.unwrap_or(0) == 0 {
            return Ok(true);
        }
        bail!(
            "exec job {job_id} ended {:?} (rc={:?}): {}",
            cur.state,
            cur.exit_code,
            cur.reason.as_deref().unwrap_or("unknown")
        );
    }
    if cur.state == JobState::Blocked {
        bail!(
            "exec job {job_id} blocked: {}",
            cur.reason.as_deref().unwrap_or("spend refusal")
        );
    }
    Ok(false)
}

pub(crate) fn stream_log_tail_to(path: &Path, offset: &mut u64, out: &mut dyn std::io::Write) {
    let Ok(mut file) = std::fs::File::open(path) else {
        return;
    };
    if file.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_ok() && !buf.is_empty() {
        let _ = out.write_all(&buf);
        let _ = out.flush();
        *offset += buf.len() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::pool::ClassShapeError;

    fn stream_log_tail(path: &Path, offset: &mut u64) {
        let mut sink = Vec::new();
        stream_log_tail_to(path, offset, &mut sink);
    }

    /// Finding 2 (rv1679): Ctrl-C while `hold` is queued cancels it so the scheduler never provisions for it;
    /// if it raced into `Running`, `cancel_queued_hold` requests early release instead.
    #[test]
    fn finding2_cancel_queued_hold_cancels_queued_and_releases_running() {
        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        let mk_hold = |id: &str, state: JobState| PoolJob {
            id: id.to_string(),
            plan_id: id.to_string(),
            kind: JobKind::Hold,
            class_id: "c1".to_string(),
            state,
            budget_usd: 2.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 600,
            budget_s: 600,
            give_up_at: None,
            payload_json: serde_json::to_string(&HoldJobPayload {
                duration_secs: 600,
                ssh_key: "k".to_string(),
                release_requested: false,
            })
            .unwrap(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now,
            updated_at: now,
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
        db.insert_job(&mk_hold("hold-q", JobState::Queued)).unwrap();
        db.insert_job(&mk_hold("hold-r", JobState::Running))
            .unwrap();

        cancel_queued_hold(&db, "hold-q", now + 10).unwrap();
        assert_eq!(
            db.job("hold-q").unwrap().unwrap().state,
            JobState::Cancelled
        );

        cancel_queued_hold(&db, "hold-r", now + 10).unwrap();
        let raced = db.job("hold-r").unwrap().unwrap();
        assert_eq!(raced.state, JobState::Running);
        assert!(raced.hold_payload().unwrap().release_requested);
    }

    /// Finding 5 (rv1679): `exec`/`hold` resolve `org.poot.bench.min-cuda` from the pinned image when
    /// `--min-cuda-version` is omitted, while an explicit flag still overrides the image label.
    #[test]
    fn finding5_resolve_min_cuda_uses_image_label_default_and_explicit_override() {
        struct FakeLabels(&'static str);
        impl ImageLabels for FakeLabels {
            fn labels(
                &self,
                _image: &str,
            ) -> std::result::Result<
                std::collections::BTreeMap<String, String>,
                crate::image_resolve::ImageResolveError,
            > {
                Ok(std::collections::BTreeMap::from([(
                    "org.poot.bench.min-cuda".to_string(),
                    self.0.to_string(),
                )]))
            }
        }
        let labels = FakeLabels("13.0");
        assert_eq!(
            resolve_min_cuda(None, "ghcr.io/kikijiki/poot-bench@sha256:abc", &labels).as_deref(),
            Some("13.0"),
            "omitted --min-cuda-version must inherit org.poot.bench.min-cuda label"
        );
        assert_eq!(
            resolve_min_cuda(
                Some("12.8".parse().unwrap()),
                "ghcr.io/kikijiki/poot-bench@sha256:abc",
                &labels,
            )
            .as_deref(),
            Some("12.8"),
            "explicit --min-cuda-version must override image label"
        );
    }

    /// POOT-1674: when `--max-cmd` kills a command mid-write (leaving non-UTF-8 or truncated multi-byte
    /// bytes at the end of the log), streaming the log tail must still emit every finished step's output
    /// instead of failing `read_to_string` and dropping everything.
    #[test]
    fn stream_log_tail_preserves_finished_steps_even_with_truncated_utf8_on_timeout() {
        let dir =
            std::env::temp_dir().join(format!("poot-client-tail-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("exec.log");
        let mut raw =
            b"===RESULTS-BEGIN===\ngreen-xml\n===RESULTS-END===\nNEXTEST_EXIT=0\n".to_vec();
        // Simulate process killed mid-UTF-8 sequence by `--max-cmd`.
        raw.extend_from_slice(&[0xf0, 0x9f]);
        std::fs::write(&log_path, &raw).unwrap();

        let mut offset = 0u64;
        let mut captured = Vec::new();
        stream_log_tail_to(&log_path, &mut offset, &mut captured);
        // Also exercise the test helper alias.
        let mut offset2 = 0u64;
        stream_log_tail(&log_path, &mut offset2);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            offset,
            raw.len() as u64,
            "stream_log_tail must advance past and emit the captured bytes even after a mid-UTF-8 timeout kill"
        );
        assert_eq!(captured, raw);
        assert_eq!(offset2, raw.len() as u64);
    }

    #[test]
    fn derive_class_id_and_admit_gpu_class_enforce_full_pod_shape() {
        let base = GpuClassConfig {
            id: String::new(),
            gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
            clouds: vec!["SECURE".to_string()],
            image: "ghcr.io/kikijiki/poot-bench@sha256:111".to_string(),
            container_disk_gb: 60,
            gpu_count: 1,
            min_cuda: Some("12.8".to_string()),
            max_price_per_hour: Some(0.50),
            idle_ttl_secs: DEFAULT_IDLE_TTL_SECS,
            boot_deadline_secs: 1200,
            max_age_secs: DEFAULT_MAX_AGE_SECS,
            data_centers: vec!["EU-RO-1".to_string()],
            env: HashMap::from([("A".to_string(), "1".to_string())]),
            min_uplink_mbps: 1.0,
        };
        let base_id = derive_class_id(None, &base);
        assert_eq!(base_id, derive_class_id(None, &base));

        let mut diff_img = base.clone();
        diff_img.image = "ghcr.io/kikijiki/poot-bench@sha256:222".to_string();
        assert_ne!(base_id, derive_class_id(None, &diff_img));

        let mut diff_cuda = base.clone();
        diff_cuda.min_cuda = Some("13.0".to_string());
        assert_ne!(base_id, derive_class_id(None, &diff_cuda));

        let mut diff_dc = base.clone();
        diff_dc.data_centers = vec!["US-TX-3".to_string()];
        assert_ne!(base_id, derive_class_id(None, &diff_dc));

        let mut diff_env = base.clone();
        diff_env.env.insert("B".to_string(), "2".to_string());
        assert_ne!(base_id, derive_class_id(None, &diff_env));

        // Explicit `--gpu-class` refuses shape mutation while an active job/pod exists.
        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        let mut named = base.clone();
        named.id = "shared-named".to_string();
        db.admit_gpu_class(&named, now).unwrap();
        db.insert_job(&PoolJob {
            id: "j-active".to_string(),
            plan_id: "j-active".to_string(),
            kind: JobKind::Exec,
            class_id: "shared-named".to_string(),
            state: JobState::Queued,
            budget_usd: 2.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 60,
            budget_s: 60,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at: now,
            updated_at: now,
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

        let mut mutated = named.clone();
        mutated.gpu_count = 2;
        let err = db.admit_gpu_class(&mutated, now + 5).unwrap_err();
        assert!(
            matches!(
                err,
                crate::db::DbError::ClassShape(ClassShapeError::ActiveMismatch { ref class_id, .. })
                    if class_id == "shared-named"
            ),
            "expected ClassShapeError::ActiveMismatch, got {err:#}"
        );
    }

    #[test]
    fn poll_exec_job_once_flushes_finished_steps_and_fails_on_timeout() {
        let db = Db::open(":memory:").unwrap();
        let now = 1_800_000_000;
        let dir =
            std::env::temp_dir().join(format!("poot-poll-timeout-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("job.log");
        std::fs::write(
            &log_path,
            b"STEP1=ok\n===RESULTS-BEGIN===\nxml\n===RESULTS-END===\n",
        )
        .unwrap();

        db.insert_job(&PoolJob {
            id: "j-timeout".to_string(),
            plan_id: "j-timeout".to_string(),
            kind: JobKind::Exec,
            class_id: "c1".to_string(),
            state: JobState::Failed,
            budget_usd: 2.0,
            max_burn_usd_per_hour: 1.0,
            max_price_per_hour: None,
            est_s: 30,
            budget_s: 30,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: Some("pod-1".to_string()),
            lease_token: Some(1),
            exit_code: Some(124),
            reason: Some("exec exceeded --max-cmd (30s)".to_string()),
            created_at: now,
            updated_at: now + 30,
            started_at: Some(now),
            ended_at: Some(now + 30),
            model: None,
            set_id: None,
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        })
        .unwrap();

        let mut offset = 0u64;
        let mut out = Vec::new();
        let err = poll_exec_job_once(&db, "j-timeout", &log_path, &mut offset, &mut out)
            .expect_err("timed-out exec job must return an error, never exit 0");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            String::from_utf8_lossy(&out).contains("===RESULTS-BEGIN==="),
            "client poll must flush finished steps' output before bailing on timeout; got {out:?}"
        );
        assert!(
            err.to_string().contains("--max-cmd") && err.to_string().contains("124"),
            "client error must report timeout and rc=124; got {err:#}"
        );
    }
}
