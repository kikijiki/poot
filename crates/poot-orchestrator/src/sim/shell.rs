//! Simulated typed pod transport (`SimShell`) and non-blocking [`BackgroundOpRunner`] (design 5, 9.2).
//!
//! `SimShell` applies each [`PodOp`] to a simulated pod inside [`SimWorld`] while charging virtual time through
//! `SimClock`. `BackgroundOpRunner` executes `Upload` and `FetchSet` transfers incrementally across ticks
//! (bounded at 2 concurrent uploads, design 5 step 3) so a 1.8 GB upload at 3 MB/s never blocks a scheduler
//! tick past its 60 s virtual duration bound.

use std::sync::Arc;
use std::time::Duration;

use crate::clock::{Clock, Deadline, Tick};
use crate::shell::{Detached, PodError, PodHealth, PodOp, PodReply, PodShell, SessionState};
use crate::ssh;

use super::world::{SimPodStatus, SimSession, SimWorld};

/// Maximum concurrent local-to-pod uploads (design 5 step 3: local uplink is ~3 MB/s).
pub(crate) const MAX_CONCURRENT_UPLOADS: usize = 2;

/// Simulated [`PodShell`] backed by [`SimWorld`] and [`super::clock::SimClock`].
pub(crate) struct SimShell {
    world: Arc<SimWorld>,
    pod_id: String,
}

impl SimShell {
    pub(crate) fn new(world: Arc<SimWorld>, pod_id: impl Into<String>) -> Self {
        Self {
            world,
            pod_id: pod_id.into(),
        }
    }

    fn charge(&self, latency: Duration, deadline: Deadline) -> Result<(), PodError> {
        let clock = self.world.clock();
        let now = clock.monotonic();
        if now >= deadline {
            return Err(PodError::Timeout);
        }
        let target = now.saturating_add(latency);
        if target > deadline {
            clock.sleep_until(deadline);
            return Err(PodError::Timeout);
        }
        clock.sleep_until(target);
        Ok(())
    }

    fn check_reachable(&self) -> Result<(), PodError> {
        self.world.sync();
        let tick = self.world.clock().monotonic();
        let st = self.world.state();
        let Some(pod) = st.pods.iter().find(|p| p.id == self.pod_id) else {
            return Err(PodError::Unreachable(format!(
                "pod {} does not exist",
                self.pod_id
            )));
        };
        if pod.status != SimPodStatus::Running || pod.is_ghost {
            return Err(PodError::Unreachable(format!(
                "pod {} is {}",
                self.pod_id,
                pod.status.as_str()
            )));
        }
        if !pod
            .ssh_publish_tick
            .is_some_and(|publish_at| tick >= publish_at)
        {
            return Err(PodError::Unreachable(format!(
                "pod {} has not published SSH endpoint yet",
                self.pod_id
            )));
        }
        Ok(())
    }
}

impl PodShell for SimShell {
    fn run(&self, op: PodOp<'_>, deadline: Deadline) -> Result<PodReply, PodError> {
        self.check_reachable()?;
        match op {
            PodOp::Ping => {
                self.charge(Duration::from_millis(200), deadline)?;
                Ok(PodReply::Pong)
            }
            PodOp::ProbeGpu => {
                self.charge(Duration::from_millis(500), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                if !pod.gpu_healthy {
                    return Err(PodError::HostFault(
                        "simulated GPU missing / NO_DEVICE".into(),
                    ));
                }
                Ok(PodReply::Gpu {
                    devices: (0..pod.gpu_count.max(1))
                        .map(|i| format!("GPU {i}: {}", pod.hardware.gpu_name))
                        .collect(),
                })
            }
            PodOp::ProbeHealth => {
                self.charge(Duration::from_secs(1), deadline)?;
                let tick = self.world.clock().monotonic();
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                if !pod.gpu_healthy {
                    return Err(PodError::HostFault("simulated GPU unhealthy".into()));
                }
                let active_sessions: Vec<String> = pod
                    .sessions
                    .iter()
                    .filter(|(_, s)| !s.stopped && tick < s.finishes_at)
                    .map(|(name, _)| name.clone())
                    .collect();
                Ok(PodReply::Health(PodHealth {
                    free_vram_pct: pod.vram_free_pct,
                    free_disk_gb: pod.disk_free_gb,
                    active_sessions,
                }))
            }
            PodOp::ProbeHardware => {
                self.charge(Duration::from_secs(1), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                Ok(PodReply::Hardware(pod.hardware.clone()))
            }
            PodOp::MeasureUplink => {
                self.charge(Duration::from_secs(15), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                Ok(PodReply::Uplink {
                    mbps: pod.uplink_mbps,
                })
            }
            PodOp::WriteDeadline(ts) => {
                self.charge(Duration::from_millis(300), deadline)?;
                let clock = self.world.clock();
                let now = clock.now();
                let tick = clock.monotonic();
                let mut st = self.world.state();
                let pod = st
                    .pods
                    .iter_mut()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                pod.deadline_unix = Some(ts.as_secs());
                if let Some(limit) = pod.effective_deadline_unix() {
                    let delta = (limit - now.as_secs()).max(0) as u64;
                    clock.schedule_event(tick.saturating_add(Duration::from_secs(delta)));
                }
                Ok(PodReply::DeadlineWritten(ts))
            }
            PodOp::Upload {
                local,
                remote,
                sha256,
            } => {
                let bytes = std::fs::metadata(local)
                    .map(|m| m.len())
                    .unwrap_or(1_000_000);
                let (cached, uplink_mbps) = {
                    let st = self.world.state();
                    let pod = st
                        .pods
                        .iter()
                        .find(|p| p.id == self.pod_id)
                        .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                    (pod.cached_uploads.contains_key(sha256), pod.uplink_mbps)
                };
                if cached {
                    self.charge(Duration::from_millis(200), deadline)?;
                    let mut st = self.world.state();
                    if let Some(pod) = st.pods.iter_mut().find(|p| p.id == self.pod_id) {
                        pod.bench
                            .installed
                            .insert(remote.to_string(), sha256.to_string());
                    }
                    return Ok(PodReply::Uploaded {
                        bytes,
                        cached: true,
                    });
                }
                let bps = (uplink_mbps * 1_000_000.0).max(1.0);
                let secs = (bytes as f64 / bps).ceil() as u64;
                self.charge(Duration::from_secs(secs.max(1)), deadline)?;
                let mut st = self.world.state();
                if let Some(pod) = st.pods.iter_mut().find(|p| p.id == self.pod_id) {
                    pod.cached_uploads.insert(sha256.to_string(), bytes);
                    pod.bench
                        .installed
                        .insert(remote.to_string(), sha256.to_string());
                }
                Ok(PodReply::Uploaded {
                    bytes,
                    cached: false,
                })
            }
            PodOp::StartDetached { session, job } => {
                self.charge(Duration::from_millis(500), deadline)?;
                let clock = self.world.clock();
                let tick = clock.monotonic();
                let mut st = self.world.state();
                let pod = st
                    .pods
                    .iter_mut()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let mut new = SimSession {
                    finishes_at: tick,
                    exit_code: 0,
                    stopped: false,
                    produces: Vec::new(),
                    log_path: None,
                    final_log: String::new(),
                    finalized: false,
                    creates_dir: None,
                    started_at: tick,
                };
                match job {
                    Detached::Download { dest, log_file, .. } => {
                        pod.bench.downloads_started += 1;
                        let knobs = pod.bench.knobs.clone();
                        let empty = pod.bench.downloads_started <= knobs.empty_downloads;
                        new.finishes_at = tick.saturating_add(Duration::from_secs(60));
                        new.exit_code = knobs.download_exit_code;
                        if knobs.download_exit_code != 0 {
                            new.final_log = knobs.download_log;
                        } else if !empty {
                            new.creates_dir = Some((*dest).to_string());
                        }
                        new.log_path = Some((*log_file).to_string());
                    }
                    Detached::Convert { log_file, .. } => {
                        new.finishes_at = tick.saturating_add(Duration::from_secs(30));
                        new.log_path = Some((*log_file).to_string());
                    }
                    Detached::Sweep(spec) => {
                        let knobs = pod.bench.knobs.clone();
                        let failing = knobs.sweep_exit_code != 0
                            && (knobs.sweep_failures == 0
                                || pod.bench.sweep_failures_used < knobs.sweep_failures);
                        if failing {
                            pod.bench.sweep_failures_used += 1;
                        }
                        let to_run: Vec<u32> = (1..=spec.repeats)
                            .filter(|n| !spec.skip_repeats.contains(n))
                            .collect();
                        let per_repeat = pod
                            .sweep_duration
                            .checked_div(spec.repeats.max(1))
                            .unwrap_or(pod.sweep_duration)
                            .max(Duration::from_secs(1));
                        let produced = if failing {
                            (knobs.fail_after_repeats as usize).min(to_run.len())
                        } else {
                            to_run.len()
                        };
                        for (i, n) in to_run.iter().take(produced).enumerate() {
                            let dir = if spec.repeats == 1 {
                                spec.run_id.to_string()
                            } else {
                                format!("{}-r{n}", spec.run_id)
                            };
                            let at = tick.saturating_add(per_repeat * (i as u32 + 1));
                            new.produces.push((dir, at));
                        }
                        let steps = if failing {
                            produced + 1
                        } else {
                            produced.max(1)
                        };
                        new.finishes_at = tick.saturating_add(per_repeat * steps as u32);
                        new.exit_code = if failing { knobs.sweep_exit_code } else { 0 };
                        new.final_log = if failing {
                            knobs.sweep_log.clone()
                        } else {
                            String::new()
                        };
                        new.log_path = Some(spec.log_file.to_string());
                        pod.bench.logs.insert(
                            spec.log_file.to_string(),
                            format!("[progress] sweep of {} started\n", spec.model),
                        );
                    }
                    Detached::Exec { .. } => {
                        new.finishes_at = tick.saturating_add(pod.exec_duration);
                        new.exit_code = pod.exec_exit_code;
                    }
                }
                clock.schedule_event(new.finishes_at);
                for (_, at) in &new.produces {
                    clock.schedule_event(*at);
                }
                pod.sessions.insert(session.to_string(), new);
                Ok(PodReply::DetachedStarted {
                    session: session.to_string(),
                })
            }
            PodOp::SessionStatus(session) => {
                self.charge(Duration::from_millis(300), deadline)?;
                self.world.sync();
                let tick = self.world.clock().monotonic();
                // This machine failed while polling a bench session (a local parse/permission error, the
                // `PodError::Local` classification of stage 4's LocalFault hold); only the window drives it.
                if session.starts_with("bench-") && self.world.local_fault_active(tick) {
                    return Err(PodError::Local(format!(
                        "reading the state of session {session} failed on this machine"
                    )));
                }
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let state = match pod.sessions.get(session) {
                    None => SessionState::Missing,
                    Some(s) if s.stopped => SessionState::Exited(137),
                    Some(s) if tick >= s.finishes_at => SessionState::Exited(s.exit_code),
                    Some(_) => SessionState::Running,
                };
                Ok(PodReply::SessionStatus(state))
            }
            PodOp::StopSession(session) => {
                self.charge(Duration::from_millis(300), deadline)?;
                let mut st = self.world.state();
                if let Some(pod) = st.pods.iter_mut().find(|p| p.id == self.pod_id)
                    && let Some(s) = pod.sessions.get_mut(session)
                {
                    s.stopped = true;
                }
                Ok(PodReply::SessionStopped)
            }
            PodOp::ListCompleteSets(expected) => {
                self.charge(Duration::from_millis(400), deadline)?;
                self.world.sync();
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let done: Vec<String> = expected
                    .iter()
                    .filter(|s| pod.completed_sets.contains(*s))
                    .cloned()
                    .collect();
                Ok(PodReply::CompleteSets(done))
            }
            PodOp::FetchSet { remote, local } => {
                let bytes = 4 * 1024 * 1024;
                self.charge(Duration::from_secs(1), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                materialize_set(pod, remote, local)?;
                Ok(PodReply::FetchedSet { bytes })
            }
            PodOp::FileExists(path) => {
                self.charge(Duration::from_millis(200), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let in_model_dir = pod
                    .bench
                    .model_dirs
                    .iter()
                    .any(|dir| path.starts_with(&format!("{dir}/")));
                Ok(PodReply::FileExists(
                    in_model_dir || pod.bench.files.contains(path),
                ))
            }
            PodOp::TailLog { path, bytes } => {
                self.charge(Duration::from_millis(200), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let raw = pod
                    .bench
                    .logs
                    .get(path)
                    .map_or(&[][..], |text| text.as_bytes());
                let start = raw.len().saturating_sub(bytes as usize);
                Ok(PodReply::LogChunk(raw[start..].to_vec()))
            }
            PodOp::MirrorSets(dirs) => {
                self.charge(Duration::from_millis(300), deadline)?;
                self.world.sync();
                let tick = self.world.clock().monotonic();
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                // A set still being swept shows the one row it has written so far.
                let sets: Vec<(String, Vec<String>, Option<String>)> = dirs
                    .iter()
                    .filter(|dir| !pod.completed_sets.contains(dir))
                    .filter(|dir| {
                        pod.sessions.values().any(|s| {
                            !s.stopped
                                && s.produces.iter().any(|(d, _)| d == *dir)
                                && tick > s.started_at
                        })
                    })
                    .map(|dir| {
                        (
                            dir.clone(),
                            vec![
                                r#"{"framework":"poot","scenario":"decode-curve","status":"ok","model":"sim"}"#
                                    .to_string(),
                            ],
                            Some(format!(
                                "{{\"gpu_name\":{:?},\"gpu_driver\":{:?},\"cpu\":{:?}}}",
                                pod.hardware.gpu_name, pod.hardware.gpu_driver, pod.hardware.cpu
                            )),
                        )
                    })
                    .collect();
                Ok(PodReply::Frames(crate::gather::partial::render_frames(
                    &sets,
                )))
            }
            PodOp::PrepareBench {
                runner_sha256,
                harness_bundle,
            } => {
                self.charge(Duration::from_secs(2), deadline)?;
                let st = self.world.state();
                let pod = st
                    .pods
                    .iter()
                    .find(|p| p.id == self.pod_id)
                    .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                let runner_ok = pod
                    .bench
                    .installed
                    .get(crate::shell::PodTools::IMAGE.runner)
                    .is_some_and(|sha| sha == runner_sha256);
                if !runner_ok {
                    return Err(PodError::CommandFailed {
                        code: crate::shell::PREPARE_STALE_EXIT,
                        stderr: "runner checksum mismatch".to_string(),
                    });
                }
                if !pod.bench.installed.contains_key(harness_bundle) {
                    return Err(PodError::CommandFailed {
                        code: 2,
                        stderr: format!("tar: {harness_bundle}: Cannot open"),
                    });
                }
                Ok(PodReply::Prepared)
            }
            PodOp::ReadLog {
                path,
                offset,
                max_bytes,
            } => {
                self.charge(Duration::from_millis(200), deadline)?;
                let chunk = {
                    let st = self.world.state();
                    let pod = st
                        .pods
                        .iter()
                        .find(|p| p.id == self.pod_id)
                        .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                    let raw = pod
                        .bench
                        .logs
                        .get(path)
                        .map_or(pod.exec_stdout.as_bytes(), |text| text.as_bytes());
                    let start = (offset as usize).min(raw.len());
                    let end = start.saturating_add(max_bytes as usize).min(raw.len());
                    raw[start..end].to_vec()
                };
                Ok(PodReply::LogChunk(chunk))
            }
            PodOp::Exec { .. } => {
                let (duration, code, stdout) = {
                    let st = self.world.state();
                    let pod = st
                        .pods
                        .iter()
                        .find(|p| p.id == self.pod_id)
                        .ok_or_else(|| PodError::Unreachable(self.pod_id.clone()))?;
                    (
                        pod.exec_duration,
                        pod.exec_exit_code,
                        pod.exec_stdout.clone(),
                    )
                };
                self.charge(duration, deadline)?;
                Ok(PodReply::Exec(ssh::Run {
                    code,
                    stdout,
                    stderr: String::new(),
                }))
            }
        }
    }
}

/// Write the simulated pod's result set named by the last component of `remote` into `<local>/<name>/`, the way a
/// recursive copy off a real pod would (a set the pod does not have is a failed copy).
pub(crate) fn materialize_set(
    pod: &super::world::SimPod,
    remote: &str,
    local: &std::path::Path,
) -> Result<(), PodError> {
    let name = remote.rsplit('/').next().unwrap_or(remote);
    let set = pod
        .bench
        .sets
        .get(name)
        .ok_or_else(|| PodError::CommandFailed {
            code: 1,
            stderr: format!("scp: {remote}: No such file or directory"),
        })?;
    let dir = local.join(name);
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("env.json"),
            serde_json::json!({
                "gpu_name": set.env.gpu_name,
                "gpu_driver": set.env.gpu_driver,
                "cpu": set.env.cpu,
            })
            .to_string(),
        )?;
        std::fs::write(
            dir.join("results.jsonl"),
            format!("{}\n", set.rows.join("\n")),
        )?;
        std::fs::write(dir.join("report.md"), "# simulated report\n")
    };
    write().map_err(|e| PodError::Local(format!("write {}: {e}", dir.display())))
}

/// Kind of non-blocking background transfer managed by [`BackgroundOpRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BackgroundOpKind {
    Upload { sha256: String, remote: String },
    FetchSet { remote: String, local: String },
}

/// Lifecycle state of a tracked background operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BackgroundOpState {
    Queued,
    Running,
    Completed { cached: bool },
    Failed(PodError),
}

/// One background transfer tracked across scheduler ticks (design 5 step 3, 9.2).
#[derive(Debug, Clone)]
pub(crate) struct BackgroundOp {
    pub(crate) id: u64,
    pub(crate) kind: BackgroundOpKind,
    pub(crate) pod_id: String,
    pub(crate) deadline: Deadline,
    pub(crate) total_bytes: u64,
    pub(crate) transferred_bytes: u64,
    pub(crate) last_polled: Tick,
    pub(crate) state: BackgroundOpState,
}

/// Parameters for enqueuing a non-blocking transfer on [`BackgroundOpRunner`].
pub(crate) struct TransferRequest {
    pub(crate) pod_id: String,
    pub(crate) total_bytes: u64,
    pub(crate) now: Tick,
    pub(crate) deadline: Deadline,
}

/// Non-blocking transfer runner polled by the scheduler loop on each tick.
#[derive(Default)]
pub(crate) struct BackgroundOpRunner {
    next_id: u64,
    ops: Vec<BackgroundOp>,
}

impl BackgroundOpRunner {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Enqueue a background upload without blocking the current tick.
    pub(crate) fn start_upload(
        &mut self,
        req: TransferRequest,
        sha256: impl Into<String>,
        remote: impl Into<String>,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.ops.push(BackgroundOp {
            id,
            kind: BackgroundOpKind::Upload {
                sha256: sha256.into(),
                remote: remote.into(),
            },
            pod_id: req.pod_id,
            deadline: req.deadline,
            total_bytes: req.total_bytes,
            transferred_bytes: 0,
            last_polled: req.now,
            state: BackgroundOpState::Queued,
        });
        id
    }

    /// Enqueue a background result-set fetch without blocking the current tick.
    pub(crate) fn start_fetch(
        &mut self,
        req: TransferRequest,
        remote: impl Into<String>,
        local: impl Into<String>,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.ops.push(BackgroundOp {
            id,
            kind: BackgroundOpKind::FetchSet {
                remote: remote.into(),
                local: local.into(),
            },
            pod_id: req.pod_id,
            deadline: req.deadline,
            total_bytes: req.total_bytes,
            transferred_bytes: 0,
            last_polled: req.now,
            state: BackgroundOpState::Queued,
        });
        id
    }

    pub(crate) fn get(&self, id: u64) -> Option<&BackgroundOp> {
        self.ops.iter().find(|op| op.id == id)
    }

    pub(crate) fn cancel(&mut self, id: u64) {
        self.ops.retain(|op| op.id != id);
    }

    pub(crate) fn cancel_pod(&mut self, pod_id: &str) {
        self.ops.retain(|op| op.pod_id != pod_id);
    }

    /// Advance all queued/running transfers to `now` using each pod's simulated bandwidth (never sleeps).
    pub(crate) fn poll(&mut self, world: &SimWorld, now: Tick) {
        let mut active_uploads = self
            .ops
            .iter()
            .filter(|op| {
                matches!(op.kind, BackgroundOpKind::Upload { .. })
                    && op.state == BackgroundOpState::Running
            })
            .count();

        // A blocked window (scenario z): the transfer neither progresses nor fails here; the operation's
        // own deadline, checked in `drive_uploads`, is what ends it.
        let blocked = world.upload_blocked(now);
        let mut st = world.state();
        for op in &mut self.ops {
            if matches!(
                op.state,
                BackgroundOpState::Completed { .. } | BackgroundOpState::Failed(_)
            ) {
                continue;
            }
            if blocked {
                op.last_polled = now;
                continue;
            }
            // Start queued ops up to the bounded upload worker pool limit.
            if op.state == BackgroundOpState::Queued {
                if now >= op.deadline {
                    op.last_polled = now;
                    op.state = BackgroundOpState::Failed(PodError::Timeout);
                    continue;
                }
                match &op.kind {
                    BackgroundOpKind::Upload { .. } => {
                        if active_uploads >= MAX_CONCURRENT_UPLOADS {
                            op.last_polled = now;
                            continue;
                        }
                        active_uploads += 1;
                    }
                    BackgroundOpKind::FetchSet { .. } => {}
                }
                op.state = BackgroundOpState::Running;
                op.last_polled = now;
            }

            let is_upload = matches!(op.kind, BackgroundOpKind::Upload { .. });
            let Some(pod) = st.pods.iter_mut().find(|p| p.id == op.pod_id) else {
                op.state = BackgroundOpState::Failed(PodError::Unreachable(format!(
                    "pod {} vanished",
                    op.pod_id
                )));
                if is_upload {
                    active_uploads = active_uploads.saturating_sub(1);
                }
                continue;
            };
            if pod.status != SimPodStatus::Running || pod.is_ghost {
                op.state = BackgroundOpState::Failed(PodError::Unreachable(format!(
                    "pod {} is {}",
                    op.pod_id,
                    pod.status.as_str()
                )));
                if is_upload {
                    active_uploads = active_uploads.saturating_sub(1);
                }
                continue;
            }

            // Content-addressed cache hit completes immediately without transferring bytes.
            if let BackgroundOpKind::Upload { sha256, remote } = &op.kind
                && pod.cached_uploads.contains_key(sha256)
            {
                pod.bench.installed.insert(remote.clone(), sha256.clone());
                op.transferred_bytes = op.total_bytes;
                op.last_polled = now;
                op.state = BackgroundOpState::Completed { cached: true };
                active_uploads = active_uploads.saturating_sub(1);
                continue;
            }

            let elapsed_s = now.saturating_duration_since(op.last_polled).as_secs_f64();
            op.last_polled = now;
            let bytes_per_sec = (pod.uplink_mbps * 1_000_000.0).max(0.0);
            let added = (elapsed_s * bytes_per_sec) as u64;
            op.transferred_bytes = op
                .transferred_bytes
                .saturating_add(added)
                .min(op.total_bytes);

            if op.transferred_bytes >= op.total_bytes {
                match &op.kind {
                    BackgroundOpKind::Upload { sha256, remote } => {
                        pod.cached_uploads.insert(sha256.clone(), op.total_bytes);
                        pod.bench.installed.insert(remote.clone(), sha256.clone());
                    }
                    BackgroundOpKind::FetchSet { remote, local } => {
                        if let Err(err) = materialize_set(pod, remote, std::path::Path::new(local))
                        {
                            op.state = BackgroundOpState::Failed(err);
                            continue;
                        }
                    }
                }
                op.state = BackgroundOpState::Completed { cached: false };
                if is_upload {
                    active_uploads = active_uploads.saturating_sub(1);
                }
            } else if now >= op.deadline {
                op.state = BackgroundOpState::Failed(PodError::Timeout);
                if is_upload {
                    active_uploads = active_uploads.saturating_sub(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::Timestamp;

    #[test]
    fn background_upload_1800mb_at_3mbps_spans_ticks_and_reused_pod_hits_cache() {
        let world = SimWorld::new(9, 20.0);
        world.seed_foreign_pod("simpod-1", "poot-orch-test-i1", false);
        {
            let mut st = world.state();
            st.pods[0].uplink_mbps = 3.0;
        }
        let clock = world.clock();
        let mut runner = BackgroundOpRunner::new();
        let start = clock.monotonic();
        let op_id = runner.start_upload(
            TransferRequest {
                pod_id: "simpod-1".to_string(),
                total_bytes: 1_800_000_000,
                now: start,
                deadline: start.saturating_add(Duration::from_secs(1200)),
            },
            "sha256-lane-archive",
            "/opt/poot/lane.tar",
        );

        let mut ticks = 0u32;
        loop {
            let tick_start = clock.monotonic();
            runner.poll(&world, tick_start);
            let tick_virtual = clock.monotonic().saturating_duration_since(tick_start);
            assert!(
                tick_virtual <= Duration::from_secs(60),
                "background poll must not block tick (took {tick_virtual:?})"
            );
            if let BackgroundOpState::Completed { cached } = runner.get(op_id).unwrap().state {
                assert!(!cached, "first upload must not be a cache hit");
                break;
            }
            ticks += 1;
            assert!(
                ticks < 40,
                "1.8 GB at 3 MB/s must finish in ~20 ticks of 30s"
            );
            clock.advance(Duration::from_secs(30));
        }
        assert!(
            ticks >= 15,
            "1.8 GB at 3 MB/s must span many 30s ticks, got {ticks}"
        );

        // Second upload with the same sha256 hits the content-addressed cache on the very first poll.
        let now2 = clock.monotonic();
        let op2 = runner.start_upload(
            TransferRequest {
                pod_id: "simpod-1".to_string(),
                total_bytes: 1_800_000_000,
                now: now2,
                deadline: now2.saturating_add(Duration::from_secs(120)),
            },
            "sha256-lane-archive",
            "/opt/poot/lane.tar",
        );
        runner.poll(&world, now2);
        assert_eq!(
            runner.get(op2).unwrap().state,
            BackgroundOpState::Completed { cached: true }
        );

        // Verify SimShell WriteDeadline updates the pod's deadline and self-deletes on virtual time advance.
        let shell = SimShell::new(Arc::clone(&world), "simpod-1");
        let target_ts = Timestamp::from_secs(clock.now().as_secs() + 60);
        let reply = shell
            .run(
                PodOp::WriteDeadline(target_ts),
                clock.deadline(Duration::from_secs(10)),
            )
            .unwrap();
        assert_eq!(reply, PodReply::DeadlineWritten(target_ts));
        clock.advance(Duration::from_secs(65));
        assert_eq!(world.state().pods[0].status, SimPodStatus::Terminated);
    }

    #[test]
    fn queued_upload_behind_full_slots_times_out_at_deadline() {
        let world = SimWorld::new(10, 20.0);
        world.seed_foreign_pod("simpod-1", "poot-orch-test-i1", false);
        {
            let mut st = world.state();
            st.pods[0].uplink_mbps = 1.0;
        }
        let clock = world.clock();
        let mut runner = BackgroundOpRunner::new();
        let start = clock.monotonic();

        // Fill both MAX_CONCURRENT_UPLOADS slots with long-running uploads (1000s each at 1 MB/s).
        let op1 = runner.start_upload(
            TransferRequest {
                pod_id: "simpod-1".to_string(),
                total_bytes: 1_000_000_000,
                now: start,
                deadline: start.saturating_add(Duration::from_secs(2000)),
            },
            "sha-1",
            "/opt/poot/1.tar",
        );
        let op2 = runner.start_upload(
            TransferRequest {
                pod_id: "simpod-1".to_string(),
                total_bytes: 1_000_000_000,
                now: start,
                deadline: start.saturating_add(Duration::from_secs(2000)),
            },
            "sha-2",
            "/opt/poot/2.tar",
        );
        // 3rd upload stays Queued behind the 2 active uploads with a short 60s deadline.
        let op3 = runner.start_upload(
            TransferRequest {
                pod_id: "simpod-1".to_string(),
                total_bytes: 100_000_000,
                now: start,
                deadline: start.saturating_add(Duration::from_secs(60)),
            },
            "sha-3",
            "/opt/poot/3.tar",
        );

        runner.poll(&world, start);
        assert_eq!(runner.get(op1).unwrap().state, BackgroundOpState::Running);
        assert_eq!(runner.get(op2).unwrap().state, BackgroundOpState::Running);
        assert_eq!(runner.get(op3).unwrap().state, BackgroundOpState::Queued);

        // Advance past op3's deadline while op1 and op2 are still running: op3 must time out.
        clock.advance(Duration::from_secs(60));
        runner.poll(&world, clock.monotonic());
        assert_eq!(runner.get(op1).unwrap().state, BackgroundOpState::Running);
        assert_eq!(runner.get(op2).unwrap().state, BackgroundOpState::Running);
        assert_eq!(
            runner.get(op3).unwrap().state,
            BackgroundOpState::Failed(PodError::Timeout)
        );
    }
}
