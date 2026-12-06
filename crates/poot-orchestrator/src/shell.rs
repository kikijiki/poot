//! Typed pod operation transport (`PodOp`, `PodShell`, `SshShell`) for the pool and scheduler paths
//! (design 9.2).
//!
//! [`SshShell`] renders each typed operation to a pinned shell command (or SCP transfer) and runs it against
//! an [`ssh::Endpoint`] bounded by a monotonic [`Deadline`]. In simulated tests, [`crate::sim::SimShell`]
//! implements the same trait over a simulated pod while charging virtual time.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::clock::{Clock, Deadline, Timestamp};
use crate::gather::POD_RESULTS;
use crate::hardware::{Hardware, PROBE_COMMAND};
use crate::ssh::{self, DeadlineError, SSH_UNREACHABLE};

/// Where the pod-side dead-man watcher reads its updated deadline (design 4.5).
pub(crate) const POD_DEADLINE_PATH: &str = "/run/poot/deadline";

/// Atomic shell command that updates [`POD_DEADLINE_PATH`] to `deadline_unix` (unix seconds).
pub(crate) fn write_deadline_command(deadline_unix: Timestamp) -> String {
    format!(
        "mkdir -p /run/poot && printf '%s\\n' '{}' > {POD_DEADLINE_PATH}.tmp && mv -f {POD_DEADLINE_PATH}.tmp {POD_DEADLINE_PATH}",
        deadline_unix.as_secs()
    )
}

/// Where content-addressed uploaded artifacts live on a pool pod (design 2).
pub(crate) const POD_CACHE_DIR: &str = "/workspace/cache";

/// Public HF CDN probe URL used by [`PodOp::MeasureUplink`] (15 s timed read to `/dev/null`).
pub(crate) const UPLINK_PROBE_URL: &str =
    "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors";

/// Long pod-side work launched detached in `tmux` by [`PodOp::StartDetached`] (design 9.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Detached<'a> {
    /// Download a HuggingFace model into `dest`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "held for POOT-1680 (ADR-0121 stage 3 bench jobs)")
    )]
    Download { model_id: &'a str, dest: &'a str },
    /// Convert a downloaded model to GGUF (`quant`) into `dest`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "held for POOT-1680 (ADR-0121 stage 3 bench jobs)")
    )]
    Convert {
        model_id: &'a str,
        quant: &'a str,
        dest: &'a str,
    },
    /// Run a benchmark sweep with the given harness arguments.
    Sweep { args: &'a [String] },
    /// Run an `exec` job command detached in `tmux`, capturing output to `log_file`.
    Exec { cmd: &'a str, log_file: &'a str },
}

/// Typed operation executed against one pod (design 9.2).
#[derive(Debug, Clone)]
pub(crate) enum PodOp<'a> {
    /// Verify SSH responds.
    Ping,
    /// Check GPU visibility (`nvidia-smi -L`).
    ProbeGpu,
    /// Check free VRAM, free disk space, and leftover `tmux` sessions before a lease.
    ProbeHealth,
    /// Read host GPU name, driver version, and CPU model for host-equivalence checks.
    ProbeHardware,
    /// Measure pod download uplink speed (MB/s) over a 15 s CDN probe.
    MeasureUplink,
    /// Atomically update `/run/poot/deadline` for the pod-side dead-man watcher.
    WriteDeadline(Timestamp),
    /// Upload a local artifact into the pod's content-addressed cache and link/copy to `remote`.
    /// Intended to be driven through the background operation runner so scheduler ticks never block.
    Upload {
        local: &'a Path,
        remote: &'a str,
        sha256: &'a str,
    },
    /// Start detached long-running pod work inside a named `tmux` session.
    StartDetached { session: &'a str, job: Detached<'a> },
    /// Query whether a detached `tmux` session is still running or exited.
    SessionStatus(&'a str),
    /// Terminate a detached `tmux` session.
    StopSession(&'a str),
    /// List which of the expected result set directories under `/opt/benchmarks/results` are complete.
    ListCompleteSets(&'a [String]),
    /// Copy a completed result set directory off the pod into `local`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "held for POOT-1680 (ADR-0121 stage 3 bench result fetches)"
        )
    )]
    FetchSet { remote: &'a str, local: &'a Path },
    /// Read the partial progress file of an in-flight result set.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "held for POOT-1680 (ADR-0121 stage 3 bench jobs)")
    )]
    ReadPartial(&'a str),
    /// Run a short bounded command on the pod.
    Exec { cmd: &'a str },
}

/// Observed state of a detached `tmux` session on the pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionState {
    Running,
    Exited(i32),
    Missing,
}

/// Typed health snapshot returned by [`PodOp::ProbeHealth`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PodHealth {
    pub(crate) free_vram_pct: f64,
    pub(crate) free_disk_gb: u64,
    pub(crate) active_sessions: Vec<String>,
}

/// Typed reply for each [`PodOp`] variant.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PodReply {
    Pong,
    Gpu { devices: Vec<String> },
    Health(PodHealth),
    Hardware(Hardware),
    Uplink { mbps: f64 },
    DeadlineWritten(Timestamp),
    Uploaded { bytes: u64, cached: bool },
    DetachedStarted { session: String },
    SessionStatus(SessionState),
    SessionStopped,
    CompleteSets(Vec<String>),
    FetchedSet { bytes: u64 },
    Partial(Option<String>),
    Exec(ssh::Run),
}

/// Typed transport and remote failure taxonomy for [`PodShell`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum PodError {
    #[error("pod operation exceeded its deadline")]
    Timeout,
    #[error("pod unreachable over SSH: {0}")]
    Unreachable(String),
    #[error("remote command failed (rc={code}): {stderr}")]
    CommandFailed { code: i32, stderr: String },
    #[error("pod host fault: {0}")]
    HostFault(String),
    #[error("parse error on pod reply: {0}")]
    Parse(String),
    #[error("local transfer error: {0}")]
    Local(String),
}

/// Typed operation transport over a pod (design 9.2).
pub(crate) trait PodShell {
    fn run(&self, op: PodOp<'_>, deadline: Deadline) -> Result<PodReply, PodError>;
}

/// POSIX single-quote escaping for shell arguments rendered by [`SshShell`].
pub(crate) fn shell_quote(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('\'');
    for ch in raw.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Exact rendered shell / SCP invocation for one [`PodOp`], pinned by unit tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RenderedOp {
    Ssh(String),
    Upload {
        check_cache_cmd: String,
        cache_path: String,
        link_cmd: String,
    },
    Fetch {
        remote_path: String,
        local_path: String,
    },
}

/// Validate that `sha256` is strictly 64 lowercase hexadecimal characters before constructing cache paths.
pub(crate) fn is_valid_sha256_hex(sha256: &str) -> bool {
    sha256.len() == 64
        && sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

static UPLOAD_NONCE: AtomicU64 = AtomicU64::new(1);

/// Render a [`PodOp`] to the exact command string(s) [`SshShell`] sends over SSH/SCP.
pub(crate) fn render_op_command(op: &PodOp<'_>) -> RenderedOp {
    match op {
        PodOp::Ping => RenderedOp::Ssh("echo ok".to_string()),
        PodOp::ProbeGpu => RenderedOp::Ssh("nvidia-smi -L".to_string()),
        PodOp::ProbeHealth => RenderedOp::Ssh(
            "nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits; \
             echo '---DISK---'; \
             df -BG --output=avail /workspace | tail -n1 | tr -dc '0-9'; echo; \
             echo '---TMUX---'; \
             tmux list-sessions -F '#{session_name}' 2>/dev/null || true"
                .to_string(),
        ),
        PodOp::ProbeHardware => RenderedOp::Ssh(PROBE_COMMAND.to_string()),
        PodOp::MeasureUplink => RenderedOp::Ssh(format!(
            "curl -fsS --max-time 15 -o /dev/null -w '%{{speed_download}}\\n' {}",
            shell_quote(UPLINK_PROBE_URL)
        )),
        PodOp::WriteDeadline(ts) => RenderedOp::Ssh(write_deadline_command(*ts)),
        PodOp::Upload { remote, sha256, .. } => {
            let cache_path = format!("{POD_CACHE_DIR}/{sha256}");
            let q_cache = shell_quote(&cache_path);
            let q_remote = shell_quote(remote);
            // Always materialize with an independent copy (reflink when supported) so mutating `remote`
            // (e.g. `patchelf` / `chmod +x` on `--bin`) NEVER mutates the shared `/workspace/cache/<sha256>` entry.
            let materialize_cmd = format!(
                "mkdir -p \"$(dirname {q_remote})\" && (cp -f --reflink=auto {q_cache} {q_remote} 2>/dev/null || cp -f {q_cache} {q_remote})"
            );
            let check_cache_cmd = format!(
                "mkdir -p {POD_CACHE_DIR} && if [ -f {q_cache} ]; then {materialize_cmd} && echo HIT; else echo MISS; fi"
            );
            RenderedOp::Upload {
                check_cache_cmd,
                cache_path,
                link_cmd: materialize_cmd,
            }
        }
        PodOp::StartDetached { session, job } => {
            let q_session = shell_quote(session);
            let rc_file = format!("/tmp/poot-session-{session}.rc");
            let q_rc = shell_quote(&rc_file);
            let inner = match job {
                Detached::Download { model_id, dest } => format!(
                    "hf download {} --local-dir {}",
                    shell_quote(model_id),
                    shell_quote(dest)
                ),
                Detached::Convert {
                    model_id,
                    quant,
                    dest,
                } => format!(
                    "python3 /opt/benchmarks/convert.py --model {} --quant {} --out {}",
                    shell_quote(model_id),
                    shell_quote(quant),
                    shell_quote(dest)
                ),
                Detached::Sweep { args } => {
                    let joined: Vec<String> = args.iter().map(|a| shell_quote(a)).collect();
                    format!("python3 /opt/benchmarks/bench.py run {}", joined.join(" "))
                }
                Detached::Exec { cmd, log_file } => {
                    format!("( {cmd} ) > {} 2>&1", shell_quote(log_file))
                }
            };
            let wrapped = format!("{inner}; echo $? > {q_rc}");
            RenderedOp::Ssh(format!(
                "rm -f {q_rc} && tmux new-session -d -s {q_session} {}",
                shell_quote(&wrapped)
            ))
        }
        PodOp::SessionStatus(session) => {
            let q_session = shell_quote(session);
            let q_rc = shell_quote(&format!("/tmp/poot-session-{session}.rc"));
            RenderedOp::Ssh(format!(
                "if tmux has-session -t {q_session} 2>/dev/null; then echo RUNNING; \
                 elif [ -f {q_rc} ]; then printf 'EXITED %s\\n' \"$(cat {q_rc})\"; \
                 else echo MISSING; fi"
            ))
        }
        PodOp::StopSession(session) => {
            let q_session = shell_quote(session);
            RenderedOp::Ssh(format!(
                "tmux kill-session -t {q_session} 2>/dev/null || true"
            ))
        }
        PodOp::ListCompleteSets(expected) => {
            let quoted: Vec<String> = expected.iter().map(|s| shell_quote(s)).collect();
            RenderedOp::Ssh(format!(
                "for d in {}; do \
                 if [ -s {POD_RESULTS}/\"$d\"/env.json ] && [ -s {POD_RESULTS}/\"$d\"/results.jsonl ] && [ -s {POD_RESULTS}/\"$d\"/report.md ]; then \
                 printf '%s\\n' \"$d\"; fi; done",
                quoted.join(" ")
            ))
        }
        PodOp::FetchSet { remote, local } => RenderedOp::Fetch {
            remote_path: remote.to_string(),
            local_path: local.to_string_lossy().into_owned(),
        },
        PodOp::ReadPartial(set) => {
            let q_path = shell_quote(&format!("{POD_RESULTS}/{set}/results.jsonl"));
            RenderedOp::Ssh(format!("if [ -f {q_path} ]; then cat {q_path}; fi"))
        }
        PodOp::Exec { cmd } => RenderedOp::Ssh((*cmd).to_string()),
    }
}

/// Production [`PodShell`] backed by OpenSSH (`ssh::Endpoint`) and a [`Clock`].
pub(crate) struct SshShell {
    endpoint: ssh::Endpoint,
    clock: Arc<dyn Clock + Send + Sync>,
}

impl SshShell {
    pub(crate) fn new(endpoint: ssh::Endpoint, clock: Arc<dyn Clock + Send + Sync>) -> Self {
        Self { endpoint, clock }
    }

    fn run_ssh(&self, cmd: &str, deadline: Deadline) -> Result<ssh::Run, PodError> {
        let now = self.clock.monotonic();
        if now >= deadline {
            return Err(PodError::Timeout);
        }
        let budget = deadline.saturating_duration_since(now);
        let run = self
            .endpoint
            .ssh_for(cmd, budget)
            .map_err(|err| match err {
                DeadlineError::Timeout => PodError::Timeout,
                DeadlineError::Spawn(e) | DeadlineError::Wait(e) => PodError::Local(e),
            })?;
        if run.code == SSH_UNREACHABLE {
            return Err(PodError::Unreachable(run.stderr.trim().to_string()));
        }
        Ok(run)
    }
}

impl PodShell for SshShell {
    fn run(&self, op: PodOp<'_>, deadline: Deadline) -> Result<PodReply, PodError> {
        match render_op_command(&op) {
            RenderedOp::Ssh(cmd) => {
                let run = self.run_ssh(&cmd, deadline)?;
                match op {
                    PodOp::Exec { .. } => Ok(PodReply::Exec(run)),
                    other => {
                        if !run.ok() {
                            return Err(PodError::CommandFailed {
                                code: run.code,
                                stderr: run.stderr.trim().to_string(),
                            });
                        }
                        parse_ssh_reply(&other, &run.stdout)
                    }
                }
            }
            RenderedOp::Upload {
                check_cache_cmd,
                cache_path,
                link_cmd,
            } => {
                let PodOp::Upload { local, sha256, .. } = op else {
                    unreachable!("RenderedOp::Upload only comes from PodOp::Upload");
                };
                if !is_valid_sha256_hex(sha256) {
                    return Err(PodError::Local(format!(
                        "invalid sha256 digest {sha256:?} (expected 64 lowercase hex chars)"
                    )));
                }
                let bytes = std::fs::metadata(local)
                    .map_err(|e| PodError::Local(format!("stat {}: {e}", local.display())))?
                    .len();
                let check = self.run_ssh(&check_cache_cmd, deadline)?;
                if !check.ok() {
                    return Err(PodError::CommandFailed {
                        code: check.code,
                        stderr: check.stderr.trim().to_string(),
                    });
                }
                if check.stdout.trim() == "HIT" {
                    return Ok(PodReply::Uploaded {
                        bytes,
                        cached: true,
                    });
                }
                // Stage upload to a unique temp file and atomically rename into `/workspace/cache/<sha256>`
                // only after `scp_up_for` completes cleanly, preventing partial-upload cache poisoning.
                let nonce = UPLOAD_NONCE.fetch_add(1, Ordering::Relaxed);
                let tmp_path = format!(
                    "{POD_CACHE_DIR}/.{sha256}.tmp.{}.{nonce}",
                    std::process::id()
                );
                let q_tmp = shell_quote(&tmp_path);
                let q_cache = shell_quote(&cache_path);

                let now = self.clock.monotonic();
                if now >= deadline {
                    return Err(PodError::Timeout);
                }
                let budget = deadline.saturating_duration_since(now);
                let scp_res = self
                    .endpoint
                    .scp_up_for(&local.to_string_lossy(), &tmp_path, budget);
                let scp_err = match scp_res {
                    Ok(run) if run.ok() => None,
                    Ok(run) => Some(if run.code == SSH_UNREACHABLE {
                        PodError::Unreachable(run.stderr.trim().to_string())
                    } else {
                        PodError::CommandFailed {
                            code: run.code,
                            stderr: run.stderr.trim().to_string(),
                        }
                    }),
                    Err(DeadlineError::Timeout) => Some(PodError::Timeout),
                    Err(DeadlineError::Spawn(e) | DeadlineError::Wait(e)) => {
                        Some(PodError::Local(e))
                    }
                };
                if let Some(err) = scp_err {
                    // Best-effort cleanup of partial staging file so it never accumulates on disk.
                    let cleanup_dl = self.clock.deadline(Duration::from_secs(10));
                    let _ = self.run_ssh(&format!("rm -f {q_tmp}"), cleanup_dl);
                    return Err(err);
                }

                let commit_cmd = format!("mv -f {q_tmp} {q_cache} && {link_cmd}");
                let committed = self.run_ssh(&commit_cmd, deadline)?;
                if !committed.ok() {
                    let cleanup_dl = self.clock.deadline(Duration::from_secs(10));
                    let _ = self.run_ssh(&format!("rm -f {q_tmp}"), cleanup_dl);
                    return Err(PodError::CommandFailed {
                        code: committed.code,
                        stderr: committed.stderr.trim().to_string(),
                    });
                }
                Ok(PodReply::Uploaded {
                    bytes,
                    cached: false,
                })
            }
            RenderedOp::Fetch {
                remote_path,
                local_path,
            } => {
                let now = self.clock.monotonic();
                if now >= deadline {
                    return Err(PodError::Timeout);
                }
                let budget = deadline.saturating_duration_since(now);
                let run = self
                    .endpoint
                    .scp_down_for(&remote_path, &local_path, budget)
                    .map_err(|err| match err {
                        DeadlineError::Timeout => PodError::Timeout,
                        DeadlineError::Spawn(e) | DeadlineError::Wait(e) => PodError::Local(e),
                    })?;
                if !run.ok() {
                    return Err(if run.code == SSH_UNREACHABLE {
                        PodError::Unreachable(run.stderr.trim().to_string())
                    } else {
                        PodError::CommandFailed {
                            code: run.code,
                            stderr: run.stderr.trim().to_string(),
                        }
                    });
                }
                let bytes = dir_size(Path::new(&local_path));
                Ok(PodReply::FetchedSet { bytes })
            }
        }
    }
}

fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries.flatten().map(|entry| dir_size(&entry.path())).sum()
}

pub(crate) fn parse_ssh_reply(op: &PodOp<'_>, stdout: &str) -> Result<PodReply, PodError> {
    match op {
        PodOp::Ping => {
            if stdout.contains("ok") {
                Ok(PodReply::Pong)
            } else {
                Err(PodError::Parse(format!(
                    "ping reply missing ok: {stdout:?}"
                )))
            }
        }
        PodOp::ProbeGpu => {
            let devices: Vec<String> = stdout
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(String::from)
                .collect();
            if devices.is_empty() {
                return Err(PodError::HostFault("nvidia-smi -L returned no GPUs".into()));
            }
            Ok(PodReply::Gpu { devices })
        }
        PodOp::ProbeHealth => {
            let (gpu_part, rest) = stdout
                .split_once("---DISK---")
                .ok_or_else(|| PodError::Parse(format!("missing ---DISK--- marker: {stdout:?}")))?;
            let (disk_part, tmux_part) = rest
                .split_once("---TMUX---")
                .ok_or_else(|| PodError::Parse(format!("missing ---TMUX--- marker: {stdout:?}")))?;
            let mut min_free_pct = 100.0_f64;
            let mut saw_gpu = false;
            for line in gpu_part.lines().map(str::trim).filter(|l| !l.is_empty()) {
                let (free_s, total_s) = line
                    .split_once(',')
                    .ok_or_else(|| PodError::Parse(format!("bad VRAM line {line:?}")))?;
                let free: f64 = free_s
                    .trim()
                    .parse()
                    .map_err(|_| PodError::Parse(format!("bad VRAM free {free_s:?}")))?;
                let total: f64 = total_s
                    .trim()
                    .parse()
                    .map_err(|_| PodError::Parse(format!("bad VRAM total {total_s:?}")))?;
                if total <= 0.0 {
                    return Err(PodError::HostFault("GPU reported total VRAM <= 0".into()));
                }
                saw_gpu = true;
                min_free_pct = min_free_pct.min((free / total) * 100.0);
            }
            if !saw_gpu {
                return Err(PodError::HostFault("health probe saw no GPUs".into()));
            }
            let free_disk_gb: u64 = disk_part
                .trim()
                .parse()
                .map_err(|_| PodError::Parse(format!("bad free disk GB {disk_part:?}")))?;
            let active_sessions: Vec<String> = tmux_part
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect();
            Ok(PodReply::Health(PodHealth {
                free_vram_pct: min_free_pct,
                free_disk_gb,
                active_sessions,
            }))
        }
        PodOp::ProbeHardware => Hardware::of_probe(stdout)
            .map(PodReply::Hardware)
            .map_err(|e| PodError::Parse(format!("{e:#}"))),
        PodOp::MeasureUplink => {
            let bytes_per_sec: f64 = stdout
                .trim()
                .parse()
                .map_err(|_| PodError::Parse(format!("bad curl speed_download {stdout:?}")))?;
            Ok(PodReply::Uplink {
                mbps: bytes_per_sec / 1_000_000.0,
            })
        }
        PodOp::WriteDeadline(ts) => Ok(PodReply::DeadlineWritten(*ts)),
        PodOp::StartDetached { session, .. } => Ok(PodReply::DetachedStarted {
            session: (*session).to_string(),
        }),
        PodOp::SessionStatus(_) => {
            let trimmed = stdout.trim();
            if trimmed == "RUNNING" {
                Ok(PodReply::SessionStatus(SessionState::Running))
            } else if let Some(code_str) = trimmed.strip_prefix("EXITED ") {
                let code = code_str
                    .trim()
                    .parse::<i32>()
                    .map_err(|_| PodError::Parse(format!("bad session exit code {trimmed:?}")))?;
                Ok(PodReply::SessionStatus(SessionState::Exited(code)))
            } else if trimmed == "MISSING" {
                Ok(PodReply::SessionStatus(SessionState::Missing))
            } else {
                Err(PodError::Parse(format!(
                    "unexpected SessionStatus output {trimmed:?}"
                )))
            }
        }
        PodOp::StopSession(_) => Ok(PodReply::SessionStopped),
        PodOp::ListCompleteSets(_) => Ok(PodReply::CompleteSets(
            stdout
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect(),
        )),
        PodOp::ReadPartial(_) => {
            if stdout.is_empty() {
                Ok(PodReply::Partial(None))
            } else {
                Ok(PodReply::Partial(Some(stdout.to_string())))
            }
        }
        PodOp::Upload { .. } | PodOp::FetchSet { .. } | PodOp::Exec { .. } => {
            unreachable!("handled directly by SshShell::run")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    /// Pin the exact shell strings rendered by `SshShell` for every `PodOp` variant (design 9.2).
    #[test]
    fn ssh_shell_renders_exact_commands_for_every_pod_op() {
        assert_eq!(
            render_op_command(&PodOp::Ping),
            RenderedOp::Ssh("echo ok".into())
        );
        assert_eq!(
            render_op_command(&PodOp::ProbeGpu),
            RenderedOp::Ssh("nvidia-smi -L".into())
        );
        assert_eq!(
            render_op_command(&PodOp::ProbeHardware),
            RenderedOp::Ssh(PROBE_COMMAND.into())
        );
        assert_eq!(
            render_op_command(&PodOp::WriteDeadline(Timestamp::from_secs(1_700_000_000))),
            RenderedOp::Ssh(
                "mkdir -p /run/poot && printf '%s\\n' '1700000000' > /run/poot/deadline.tmp && mv -f /run/poot/deadline.tmp /run/poot/deadline"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::Upload {
                local: Path::new("/tmp/runner.tar"),
                remote: "/opt/poot/runner.tar",
                sha256: "deadbeef",
            }),
            RenderedOp::Upload {
                check_cache_cmd: "mkdir -p /workspace/cache && if [ -f '/workspace/cache/deadbeef' ]; then mkdir -p \"$(dirname '/opt/poot/runner.tar')\" && (cp -f --reflink=auto '/workspace/cache/deadbeef' '/opt/poot/runner.tar' 2>/dev/null || cp -f '/workspace/cache/deadbeef' '/opt/poot/runner.tar') && echo HIT; else echo MISS; fi".into(),
                cache_path: "/workspace/cache/deadbeef".into(),
                link_cmd: "mkdir -p \"$(dirname '/opt/poot/runner.tar')\" && (cp -f --reflink=auto '/workspace/cache/deadbeef' '/opt/poot/runner.tar' 2>/dev/null || cp -f '/workspace/cache/deadbeef' '/opt/poot/runner.tar')".into(),
            }
        );
        assert_eq!(
            render_op_command(&PodOp::StartDetached {
                session: "sweep-1",
                job: Detached::Sweep {
                    args: &["--model".into(), "qwen3-0.6b".into()],
                },
            }),
            RenderedOp::Ssh(
                "rm -f '/tmp/poot-session-sweep-1.rc' && tmux new-session -d -s 'sweep-1' 'python3 /opt/benchmarks/bench.py run '\\''--model'\\'' '\\''qwen3-0.6b'\\''; echo $? > '\\''/tmp/poot-session-sweep-1.rc'\\'''"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::SessionStatus("sweep-1")),
            RenderedOp::Ssh(
                "if tmux has-session -t 'sweep-1' 2>/dev/null; then echo RUNNING; \
                 elif [ -f '/tmp/poot-session-sweep-1.rc' ]; then printf 'EXITED %s\\n' \"$(cat '/tmp/poot-session-sweep-1.rc')\"; \
                 else echo MISSING; fi"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::StopSession("sweep-1")),
            RenderedOp::Ssh("tmux kill-session -t 'sweep-1' 2>/dev/null || true".into())
        );
        assert_eq!(
            render_op_command(&PodOp::ListCompleteSets(&["run-1-m-r1".into()])),
            RenderedOp::Ssh(
                "for d in 'run-1-m-r1'; do \
                 if [ -s /opt/benchmarks/results/\"$d\"/env.json ] && [ -s /opt/benchmarks/results/\"$d\"/results.jsonl ] && [ -s /opt/benchmarks/results/\"$d\"/report.md ]; then \
                 printf '%s\\n' \"$d\"; fi; done"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::FetchSet {
                remote: "/opt/benchmarks/results/run-1-m-r1",
                local: Path::new("/tmp/out"),
            }),
            RenderedOp::Fetch {
                remote_path: "/opt/benchmarks/results/run-1-m-r1".into(),
                local_path: "/tmp/out".into(),
            }
        );
        assert_eq!(
            render_op_command(&PodOp::ReadPartial("run-1-m-r1")),
            RenderedOp::Ssh(
                "if [ -f '/opt/benchmarks/results/run-1-m-r1/results.jsonl' ]; then cat '/opt/benchmarks/results/run-1-m-r1/results.jsonl'; fi"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::Exec { cmd: "nvidia-smi" }),
            RenderedOp::Ssh("nvidia-smi".into())
        );
    }

    /// Finding 3 (rv1679): upload must never symlink directly into `/workspace/cache/<sha256>` (which lets
    /// `patchelf` / `chmod` mutate the shared cache in place), must ensure destination parent directories exist,
    /// and `patch_command` must shell-quote paths containing spaces or metacharacters.
    #[test]
    fn finding3_upload_copies_immutably_and_quotes_patch_command() {
        let sha = "a".repeat(64);
        let rendered = render_op_command(&PodOp::Upload {
            local: Path::new("/tmp/runner"),
            remote: "/opt/nested dir/runner",
            sha256: &sha,
        });
        match rendered {
            RenderedOp::Upload {
                check_cache_cmd,
                link_cmd,
                ..
            } => {
                assert!(
                    !check_cache_cmd.contains("ln -sf") && !link_cmd.contains("ln -sf"),
                    "upload must copy, never symlink directly into shared cache: check={check_cache_cmd} link={link_cmd}"
                );
                assert!(
                    check_cache_cmd.contains("mkdir -p") && link_cmd.contains("mkdir -p"),
                    "upload must create destination parent dir: check={check_cache_cmd} link={link_cmd}"
                );
            }
            other => panic!("expected Upload, got {other:?}"),
        }

        let cmd = crate::workflow::patch_command("/tmp/my bin; touch /tmp/pwn");
        assert!(
            cmd.contains("'/tmp/my bin; touch /tmp/pwn'"),
            "patch_command must single-quote remote path: {cmd}"
        );
        assert!(is_valid_sha256_hex(&"0123456789abcdef".repeat(4)));
        assert!(!is_valid_sha256_hex("../escape"));
        assert!(!is_valid_sha256_hex(&"A".repeat(64)));
        assert!(!is_valid_sha256_hex("deadbeef"));
    }

    #[test]
    fn parse_ssh_reply_handles_health_uplink_and_session_states() {
        let health = parse_ssh_reply(
            &PodOp::ProbeHealth,
            "23500, 24576\n---DISK---\n112\n---TMUX---\nsweep-1\n",
        )
        .unwrap();
        match health {
            PodReply::Health(h) => {
                assert!(h.free_vram_pct > 95.0);
                assert_eq!(h.free_disk_gb, 112);
                assert_eq!(h.active_sessions, vec!["sweep-1"]);
            }
            other => panic!("expected Health, got {other:?}"),
        }

        assert_eq!(
            parse_ssh_reply(&PodOp::MeasureUplink, "25000000\n").unwrap(),
            PodReply::Uplink { mbps: 25.0 }
        );
        assert_eq!(
            parse_ssh_reply(&PodOp::SessionStatus("s"), "RUNNING\n").unwrap(),
            PodReply::SessionStatus(SessionState::Running)
        );
        assert_eq!(
            parse_ssh_reply(&PodOp::SessionStatus("s"), "EXITED 0\n").unwrap(),
            PodReply::SessionStatus(SessionState::Exited(0))
        );
        assert_eq!(
            parse_ssh_reply(&PodOp::SessionStatus("s"), "MISSING\n").unwrap(),
            PodReply::SessionStatus(SessionState::Missing)
        );

        // Exercise SshShell deadline guard (returns Timeout without spawning ssh when deadline <= now).
        let clock = Arc::new(crate::sim::clock::SimClock::new(1_700_000_000, 1));
        let shell = SshShell::new(
            ssh::Endpoint::new("127.0.0.1", 2222, "/dev/null", "/dev/null"),
            clock,
        );
        assert_eq!(
            shell.run(PodOp::Ping, crate::clock::Tick::ZERO),
            Err(PodError::Timeout)
        );
        // Exercise Detached Download/Convert command rendering.
        assert!(matches!(
            render_op_command(&PodOp::StartDetached {
                session: "dl",
                job: Detached::Download {
                    model_id: "Qwen/Qwen3-0.6B",
                    dest: "/workspace/models/qwen",
                },
            }),
            RenderedOp::Ssh(s) if s.contains("hf download")
        ));
        assert!(matches!(
            render_op_command(&PodOp::StartDetached {
                session: "cv",
                job: Detached::Convert {
                    model_id: "Qwen/Qwen3-0.6B",
                    quant: "Q4_K_M",
                    dest: "/workspace/gguf",
                },
            }),
            RenderedOp::Ssh(s) if s.contains("convert.py")
        ));
    }
}
