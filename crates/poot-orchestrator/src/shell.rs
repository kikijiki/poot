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
use crate::logging::format_error_chain;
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

/// Public HF resolve URL used by [`PodOp::MeasureUplink`] (`302` -> CDN `16 MiB` range read to `/dev/null`).
pub(crate) const UPLINK_PROBE_URL: &str =
    "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors";

/// Byte sample requested by [`PodOp::MeasureUplink`] (`16 MiB`, `Range: bytes=0-16777215`).
const UPLINK_PROBE_RANGE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum transfer wall time (seconds) passed to `curl --max-time` by [`PodOp::MeasureUplink`].
const UPLINK_PROBE_MAX_TIME_SECS: u64 = 15;

/// Where the pod image keeps the tools the detached bench commands run (`benchmarks/docker/Dockerfile`). A
/// non-interactive ssh shell and a tmux session see only sshd's reset `PATH`, so every command names these
/// directories itself instead of trusting the environment; tests point them at a directory of fakes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PodTools {
    /// Where `uv tool install` put `hf` and `uv` (`/root/.local/bin`).
    pub(crate) user_bin: &'static str,
    /// The harness directory: `run-sweep.sh` and the runners live under it.
    pub(crate) benchmarks_dir: &'static str,
    /// The poot runner the orchestrator uploads.
    pub(crate) runner: &'static str,
    /// llama.cpp's GGUF converter and the venv python that runs it.
    pub(crate) convert_script: &'static str,
    pub(crate) convert_python: &'static str,
}

impl PodTools {
    /// The layout of the published bench image.
    pub(crate) const IMAGE: PodTools = PodTools {
        user_bin: "/root/.local/bin",
        benchmarks_dir: "/opt/benchmarks",
        runner: "/root/poot-bench-runner",
        convert_script: "/opt/llama.cpp/convert_hf_to_gguf.py",
        convert_python: "/opt/tf-venv/bin/python",
    };
}

/// One model's sweep invocation on the pod: its result sets are `<run_id>` (one repeat) or
/// `<run_id>-r1 ..`, under the harness's results directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SweepSpec<'a> {
    pub(crate) models_root: &'a str,
    pub(crate) image_digest: &'a str,
    pub(crate) model: &'a str,
    pub(crate) scenario: &'a str,
    pub(crate) run_id: &'a str,
    pub(crate) repeats: u32,
    /// Repeats (1-based) whose sets are already local: not run again.
    pub(crate) skip_repeats: &'a [u32],
    pub(crate) log_file: &'a str,
    /// Optional explicit poot backend (`ptx`, `vulkan`, `rocm`).
    pub(crate) backend: Option<&'a str>,
    /// Optional framework selector (`poot`, `llamacpp`, `vllm`).
    pub(crate) framework: Option<&'a str>,
    /// Optional concurrency level selector for serving scenarios.
    pub(crate) concurrency: Option<u32>,
    /// When true, execute `/root/poot-orchestrator bench-worker` directly in Rust (zero Python runner scripts).
    pub(crate) native_serve: bool,
}

/// Long pod-side work launched detached in `tmux` by [`PodOp::StartDetached`] (design 9.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Detached<'a> {
    /// `hf download` of one model into `dest`: its `include` files only (all of the repo when empty), at
    /// `revision` when it pins one.
    Download {
        repo: &'a str,
        revision: Option<&'a str>,
        include: &'a [String],
        dest: &'a str,
        log_file: &'a str,
    },
    /// Convert the model in `src_dir` to an f16 GGUF at `outfile` for llama.cpp.
    Convert {
        src_dir: &'a str,
        outfile: &'a str,
        log_file: &'a str,
    },
    /// Run a model's decode-curve sweep.
    Sweep(SweepSpec<'a>),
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
    /// Measure pod download uplink speed (MB/s) over a bounded 16 MiB CDN range probe.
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
    FetchSet { remote: &'a str, local: &'a Path },
    /// Read a byte range `[offset, offset + max_bytes)` of a remote log file without corrupting raw bytes.
    ReadLog {
        path: &'a str,
        offset: u64,
        max_bytes: u64,
    },
    /// Read the last `bytes` bytes of a log file without corrupting raw bytes.
    TailLog { path: &'a str, bytes: u64 },
    /// Whether a regular file exists on the pod.
    FileExists(&'a str),
    /// The rows so far and the environment of each named result set that has rows (the live-results frames of
    /// [`crate::gather::partial::mirror_command`]).
    MirrorSets(&'a [String]),
    /// Install the uploaded runner and harness bundle: verify the runner's SHA-256 (exit status
    /// [`PREPARE_STALE_EXIT`] when it differs), make it executable and unpack the bundle under the harness
    /// directory.
    PrepareBench {
        runner_sha256: &'a str,
        harness_bundle: &'a str,
    },
    /// Run a short bounded command on the pod.
    Exec { cmd: &'a str },
}

/// The exit status of [`PodOp::PrepareBench`] when the runner on the pod is not the build the plan pins.
pub(crate) const PREPARE_STALE_EXIT: i32 = 3;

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
    Gpu {
        devices: Vec<String>,
    },
    Health(PodHealth),
    Hardware(Hardware),
    Uplink {
        mbps: f64,
    },
    DeadlineWritten(Timestamp),
    Uploaded {
        bytes: u64,
        cached: bool,
    },
    DetachedStarted {
        session: String,
    },
    SessionStatus(SessionState),
    SessionStopped,
    CompleteSets(Vec<String>),
    FetchedSet {
        bytes: u64,
    },
    LogChunk(Vec<u8>),
    FileExists(bool),
    /// The raw frames a [`PodOp::MirrorSets`] printed.
    Frames(String),
    Prepared,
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

/// Render the read-only health-probe shell command, probing `workspace_dir` when mounted/present and
/// falling back to `/` when no network volume is mounted and `/workspace` has not been created yet.
fn render_probe_health_command(workspace_dir: &str) -> String {
    let q_ws = shell_quote(workspace_dir);
    format!(
        "nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits; \
         echo '---DISK---'; \
         df -BG --output=avail \"$( [ -d {q_ws} ] && printf '%s' {q_ws} || printf / )\" | tail -n1 | tr -dc '0-9'; echo; \
         echo '---TMUX---'; \
         tmux list-sessions -F '#{{session_name}}' 2>/dev/null || true"
    )
}

/// Render the [`PodOp::MeasureUplink`] shell command: follows HTTP redirects (`-L`), requests a bounded
/// `[0, range_bytes - 1]` byte range (`HTTP 206` when supported, `HTTP 200` otherwise), and accepts
/// `curl` exit code `28` (`--max-time` expiry) only when `200`/`206` payload bytes were actively streaming
/// so slow links report measured throughput rather than `CommandFailed { code: 28 }`.
pub(crate) fn render_measure_uplink_command(
    url: &str,
    max_time_secs: u64,
    range_bytes: u64,
) -> String {
    let range_end = range_bytes.saturating_sub(1);
    let q_url = shell_quote(url);
    format!(
        "out=$(curl -fsSL --connect-timeout 5 --max-time {max_time_secs} -r 0-{range_end} -o /dev/null \
         -w '%{{http_code}} %{{size_download}} %{{speed_download}}\\n' {q_url}); \
         rc=$?; \
         set -f; set -- $out; set +f; \
         code=${{1:-000}}; size=${{2:-0}}; speed=${{3:-0}}; size_int=${{size%.*}}; \
         if {{ [ \"$rc\" -eq 0 ] || [ \"$rc\" -eq 28 ]; }} \
         && {{ [ \"$code\" = \"200\" ] || [ \"$code\" = \"206\" ]; }} \
         && [ \"${{size_int:-0}}\" -gt 0 ] 2>/dev/null; then \
         printf '%s\\n' \"$speed\"; \
         else \
         printf 'uplink probe failed: rc=%s http=%s size=%s\\n' \"$rc\" \"$code\" \"$size\" >&2; \
         if [ \"$rc\" -eq 0 ]; then exit 1; else exit \"$rc\"; fi; \
         fi"
    )
}

/// The `PATH` every detached bench command starts with: sshd's reset `PATH` has none of the image's tool
/// directories (`uv`, `hf`, the CUDA toolkit).
fn pod_path_export(tools: &PodTools) -> String {
    format!(
        "export PATH={}:/root/.cargo/bin:/usr/local/cuda/bin:\"$PATH\"",
        shell_quote(tools.user_bin)
    )
}

/// The shell text of one detached job, run in a subshell with all its output sent to `log_file` (a command that
/// cannot start is reported there too). POSIX `sh` only: tmux runs it with the pod's `/bin/sh`, which is `dash`.
fn render_detached_inner(tools: &PodTools, job: &Detached<'_>) -> (String, String) {
    let path = pod_path_export(tools);
    match job {
        Detached::Download {
            repo,
            revision,
            include,
            dest,
            log_file,
        } => {
            let revision = revision
                .map(|r| format!(" --revision {}", shell_quote(r)))
                .unwrap_or_default();
            let include: String = include
                .iter()
                .map(|pattern| format!(" --include {}", shell_quote(pattern)))
                .collect();
            let hf = shell_quote(&format!("{}/hf", tools.user_bin));
            (
                format!(
                    "{path}; mkdir -p {dest_q} && {hf} download {repo_q}{revision} --local-dir {dest_q}{include}",
                    dest_q = shell_quote(dest),
                    repo_q = shell_quote(repo),
                ),
                (*log_file).to_string(),
            )
        }
        Detached::Convert {
            src_dir,
            outfile,
            log_file,
        } => {
            let script = shell_quote(tools.convert_script);
            let python = shell_quote(tools.convert_python);
            (
                format!(
                    "{path}; mkdir -p \"$(dirname {outfile_q})\" && test -f {script} && {python} {script} {src_q} --outfile {outfile_q} --outtype f16",
                    outfile_q = shell_quote(outfile),
                    src_q = shell_quote(src_dir),
                ),
                (*log_file).to_string(),
            )
        }
        Detached::Sweep(spec) => {
            let skip = if spec.skip_repeats.is_empty() {
                String::new()
            } else {
                let list: Vec<String> = spec.skip_repeats.iter().map(u32::to_string).collect();
                format!(" --skip-repeats {}", list.join(","))
            };
            let bench_q = shell_quote(tools.benchmarks_dir);
            let models_q = shell_quote(spec.models_root);
            if spec.native_serve {
                let backend_flag = spec
                    .backend
                    .map(|b| format!(" --backend {}", shell_quote(b)))
                    .unwrap_or_else(|| " --backend 'ptx'".to_string());
                let fw_flag = spec
                    .framework
                    .map(|fw| format!(" --framework {}", shell_quote(fw)))
                    .unwrap_or_default();
                let conc_flag = spec
                    .concurrency
                    .map(|c| format!(" --concurrency {c}"))
                    .unwrap_or_default();
                let results_path = format!("{}/results", tools.benchmarks_dir);
                let manifest_path = format!("{}/manifest.toml", tools.benchmarks_dir);
                (
                    format!(
                        "{path}; mkdir -p {bench_q} {models_q} {} && POOT_BENCH_IMAGE_DIGEST={} POOT_SERVE_BIN='/root/poot-serve' /root/poot-orchestrator bench-worker --manifest {} --models-dir {models_q} --results-dir {} --model {} --scenario {} --run-id {} --repeats {}{skip}{backend_flag}{fw_flag}{conc_flag} --poot-serve-bin '/root/poot-serve'",
                        shell_quote(&results_path),
                        shell_quote(spec.image_digest),
                        shell_quote(&manifest_path),
                        shell_quote(&results_path),
                        shell_quote(spec.model),
                        shell_quote(spec.scenario),
                        shell_quote(spec.run_id),
                        spec.repeats,
                    ),
                    spec.log_file.to_string(),
                )
            } else {
                let backend_env = spec
                    .backend
                    .map(|b| format!(" POOT_BENCH_BACKEND={}", shell_quote(b)))
                    .unwrap_or_default();
                let fw_flag = spec
                    .framework
                    .map(|fw| format!(" --framework {}", shell_quote(fw)))
                    .unwrap_or_default();
                (
                    format!(
                        "{path}; mkdir -p {bench_q} {models_q} && cd {bench_q} && MODELS_DIR={models_q} POOT_BENCH_IMAGE_DIGEST={} POOT_BENCH_POOT_BIN={}{backend_env} ./run-sweep.sh --model {} --scenario {} --run-id {} --repeats {}{skip}{fw_flag} --skip-unsupported",
                        shell_quote(spec.image_digest),
                        shell_quote(tools.runner),
                        shell_quote(spec.model),
                        shell_quote(spec.scenario),
                        shell_quote(spec.run_id),
                        spec.repeats,
                    ),
                    spec.log_file.to_string(),
                )
            }
        }
        Detached::Exec { cmd, log_file } => ((*cmd).to_string(), (*log_file).to_string()),
    }
}

/// The ssh command that starts `job` in a detached `tmux` session named `session`. The job's exit status lands in
/// `/tmp/poot-session-<session>.rc`, which [`PodOp::SessionStatus`] reads once the session is gone.
pub(crate) fn render_start_detached(tools: &PodTools, session: &str, job: &Detached<'_>) -> String {
    let q_session = shell_quote(session);
    let q_rc = shell_quote(&format!("/tmp/poot-session-{session}.rc"));
    let (inner, log_file) = render_detached_inner(tools, job);
    let wrapped = format!(
        "( {inner} ) > {} 2>&1; echo $? > {q_rc}",
        shell_quote(&log_file)
    );
    format!(
        "rm -f {q_rc} && tmux new-session -d -s {q_session} {}",
        shell_quote(&wrapped)
    )
}

/// Render a [`PodOp`] to the exact command string(s) [`SshShell`] sends over SSH/SCP.
pub(crate) fn render_op_command(op: &PodOp<'_>) -> RenderedOp {
    match op {
        PodOp::Ping => RenderedOp::Ssh("echo ok".to_string()),
        PodOp::ProbeGpu => RenderedOp::Ssh("nvidia-smi -L".to_string()),
        PodOp::ProbeHealth => RenderedOp::Ssh(render_probe_health_command("/workspace")),
        PodOp::ProbeHardware => RenderedOp::Ssh(PROBE_COMMAND.to_string()),
        PodOp::MeasureUplink => RenderedOp::Ssh(render_measure_uplink_command(
            UPLINK_PROBE_URL,
            UPLINK_PROBE_MAX_TIME_SECS,
            UPLINK_PROBE_RANGE_BYTES,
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
            RenderedOp::Ssh(render_start_detached(&PodTools::IMAGE, session, job))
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
                "p=$(tmux list-panes -t {q_session} -F '#{{pane_pid}}' 2>/dev/null | head -n1); \
                 if [ -n \"$p\" ] && [ \"$p\" -gt 1 ] 2>/dev/null; then \
                 kill -TERM -\"$p\" 2>/dev/null || kill -TERM \"$p\" 2>/dev/null || true; \
                 for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
                 kill -0 -\"$p\" 2>/dev/null || break; sleep 0.2; done; \
                 kill -KILL -\"$p\" 2>/dev/null || kill -KILL \"$p\" 2>/dev/null || true; fi; \
                 tmux kill-session -t {q_session} 2>/dev/null || true"
            ))
        }
        PodOp::ListCompleteSets(expected) => {
            RenderedOp::Ssh(render_list_complete_sets(POD_RESULTS, expected))
        }
        PodOp::FetchSet { remote, local } => RenderedOp::Fetch {
            remote_path: remote.to_string(),
            local_path: local.to_string_lossy().into_owned(),
        },
        PodOp::ReadLog {
            path,
            offset,
            max_bytes,
        } => {
            let q_path = shell_quote(path);
            let start = offset.saturating_add(1);
            RenderedOp::Ssh(format!(
                "if [ -f {q_path} ]; then tail -c +{start} {q_path} | head -c {max_bytes}; fi"
            ))
        }
        PodOp::TailLog { path, bytes } => {
            let q_path = shell_quote(path);
            RenderedOp::Ssh(format!(
                "if [ -f {q_path} ]; then tail -c {bytes} {q_path}; fi"
            ))
        }
        PodOp::FileExists(path) => RenderedOp::Ssh(format!(
            "if [ -f {} ]; then echo Y; else echo N; fi",
            shell_quote(path)
        )),
        PodOp::MirrorSets(dirs) => {
            RenderedOp::Ssh(crate::gather::partial::mirror_command(POD_RESULTS, dirs))
        }
        PodOp::PrepareBench {
            runner_sha256,
            harness_bundle,
        } => RenderedOp::Ssh(render_prepare_bench(
            &PodTools::IMAGE,
            runner_sha256,
            harness_bundle,
        )),
        PodOp::Exec { cmd } => RenderedOp::Ssh((*cmd).to_string()),
    }
}

/// The command that prints which of `expected` hold a complete set under `root` (all three files present):
/// a POSIX `sh` loop with no tools beyond `test` and `printf`, so it runs on the pod's `/bin/sh` (`dash`).
/// Parameterised by `root` so a test can point it at a temporary results tree.
pub(crate) fn render_list_complete_sets(root: &str, expected: &[String]) -> String {
    let quoted: Vec<String> = expected.iter().map(|s| shell_quote(s)).collect();
    format!(
        "for d in {}; do \
         if [ -s {root}/\"$d\"/env.json ] && [ -s {root}/\"$d\"/results.jsonl ] && [ -s {root}/\"$d\"/report.md ]; then \
         printf '%s\\n' \"$d\"; fi; done",
        quoted.join(" ")
    )
}

/// The command that checks the uploaded runner, makes it executable and unpacks the harness bundle under the
/// harness directory (creating it first: a pod made without a volume has none of the paths the job needs).
pub(crate) fn render_prepare_bench(
    tools: &PodTools,
    runner_sha256: &str,
    harness_bundle: &str,
) -> String {
    let runner = shell_quote(tools.runner);
    let dir = shell_quote(tools.benchmarks_dir);
    format!(
        "set -e; printf '%s  %s\\n' {} {runner} | sha256sum -c --status - || exit {PREPARE_STALE_EXIT}; \
         chmod +x {runner}; chmod +x /root/poot-orchestrator /root/poot-serve 2>/dev/null || true; \
         mkdir -p {dir}; tar -xf {} -C {dir}; chmod +x {dir}/run-sweep.sh",
        shell_quote(runner_sha256),
        shell_quote(harness_bundle),
    )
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

    fn run_ssh_bytes(&self, cmd: &str, deadline: Deadline) -> Result<Vec<u8>, PodError> {
        let now = self.clock.monotonic();
        if now >= deadline {
            return Err(PodError::Timeout);
        }
        let budget = deadline.saturating_duration_since(now);
        let out = self
            .endpoint
            .ssh_output_for(cmd, budget)
            .map_err(|err| match err {
                DeadlineError::Timeout => PodError::Timeout,
                DeadlineError::Spawn(e) | DeadlineError::Wait(e) => PodError::Local(e),
            })?;
        let code = out.status.code().unwrap_or(-1);
        if code == SSH_UNREACHABLE {
            return Err(PodError::Unreachable(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        if !out.status.success() {
            return Err(PodError::CommandFailed {
                code,
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
            });
        }
        Ok(out.stdout)
    }
}

impl PodShell for SshShell {
    fn run(&self, op: PodOp<'_>, deadline: Deadline) -> Result<PodReply, PodError> {
        match render_op_command(&op) {
            RenderedOp::Ssh(cmd) => match op {
                PodOp::ReadLog { .. } | PodOp::TailLog { .. } => {
                    let bytes = self.run_ssh_bytes(&cmd, deadline)?;
                    Ok(PodReply::LogChunk(bytes))
                }
                PodOp::Exec { .. } => {
                    let run = self.run_ssh(&cmd, deadline)?;
                    Ok(PodReply::Exec(run))
                }
                other => {
                    let run = self.run_ssh(&cmd, deadline)?;
                    if !run.ok() {
                        return Err(PodError::CommandFailed {
                            code: run.code,
                            stderr: run.stderr.trim().to_string(),
                        });
                    }
                    parse_ssh_reply(&other, &run.stdout)
                }
            },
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
            .map_err(|e| PodError::Parse(format_error_chain(&e))),
        PodOp::MeasureUplink => {
            let bytes_per_sec: f64 = stdout
                .trim()
                .parse()
                .map_err(|_| PodError::Parse(format!("bad curl speed_download {stdout:?}")))?;
            if !bytes_per_sec.is_finite() || bytes_per_sec < 0.0 {
                return Err(PodError::Parse(format!(
                    "non-finite or negative curl speed_download {stdout:?}"
                )));
            }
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
        PodOp::FileExists(_) => match stdout.trim() {
            "Y" => Ok(PodReply::FileExists(true)),
            "N" => Ok(PodReply::FileExists(false)),
            other => Err(PodError::Parse(format!(
                "unexpected file test output {other:?}"
            ))),
        },
        PodOp::MirrorSets(_) => Ok(PodReply::Frames(stdout.to_string())),
        PodOp::PrepareBench { .. } => Ok(PodReply::Prepared),
        PodOp::Upload { .. }
        | PodOp::FetchSet { .. }
        | PodOp::ReadLog { .. }
        | PodOp::TailLog { .. }
        | PodOp::Exec { .. } => {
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
            render_op_command(&PodOp::ProbeHealth),
            RenderedOp::Ssh(
                "nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits; \
                 echo '---DISK---'; \
                 df -BG --output=avail \"$( [ -d '/workspace' ] && printf '%s' '/workspace' || printf / )\" | tail -n1 | tr -dc '0-9'; echo; \
                 echo '---TMUX---'; \
                 tmux list-sessions -F '#{session_name}' 2>/dev/null || true"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::ProbeHardware),
            RenderedOp::Ssh(PROBE_COMMAND.into())
        );
        assert_eq!(
            render_op_command(&PodOp::MeasureUplink),
            RenderedOp::Ssh(render_measure_uplink_command(
                UPLINK_PROBE_URL,
                15,
                16 * 1024 * 1024,
            ))
        );
        if let RenderedOp::Ssh(uplink_cmd) = render_op_command(&PodOp::MeasureUplink) {
            assert!(
                uplink_cmd.contains("curl -fsSL --connect-timeout 5 --max-time 15 -r 0-16777215")
            );
            assert!(uplink_cmd.contains(&shell_quote(UPLINK_PROBE_URL)));
        } else {
            panic!("MeasureUplink must render as RenderedOp::Ssh");
        }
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
        let skip: &[u32] = &[];
        let rendered = render_op_command(&PodOp::StartDetached {
            session: "sweep-1",
            job: Detached::Sweep(SweepSpec {
                models_root: "/root/models",
                image_digest: "sha256:abc",
                model: "qwen3-0.6b",
                scenario: "decode-curve",
                run_id: "run-1-qwen3-0.6b",
                repeats: 1,
                skip_repeats: skip,
                log_file: "/tmp/sweep.log",
                backend: None,
                framework: None,
                concurrency: None,
                native_serve: false,
            }),
        });
        let RenderedOp::Ssh(sweep_cmd) = &rendered else {
            panic!("a detached sweep renders to one ssh command: {rendered:?}");
        };
        assert!(
            sweep_cmd.starts_with(
                "rm -f '/tmp/poot-session-sweep-1.rc' && tmux new-session -d -s 'sweep-1' '"
            ) && sweep_cmd.contains("run-sweep.sh")
                && sweep_cmd.contains("run-1-qwen3-0.6b"),
            "{sweep_cmd}"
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
            RenderedOp::Ssh(
                "p=$(tmux list-panes -t 'sweep-1' -F '#{pane_pid}' 2>/dev/null | head -n1); \
                 if [ -n \"$p\" ] && [ \"$p\" -gt 1 ] 2>/dev/null; then \
                 kill -TERM -\"$p\" 2>/dev/null || kill -TERM \"$p\" 2>/dev/null || true; \
                 for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
                 kill -0 -\"$p\" 2>/dev/null || break; sleep 0.2; done; \
                 kill -KILL -\"$p\" 2>/dev/null || kill -KILL \"$p\" 2>/dev/null || true; fi; \
                 tmux kill-session -t 'sweep-1' 2>/dev/null || true"
                    .into()
            )
        );
        assert_eq!(
            render_op_command(&PodOp::ReadLog {
                path: "/tmp/poot-exec-1.log",
                offset: 100,
                max_bytes: 4096,
            }),
            RenderedOp::Ssh(
                "if [ -f '/tmp/poot-exec-1.log' ]; then tail -c +101 '/tmp/poot-exec-1.log' | head -c 4096; fi"
                    .into()
            )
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
            parse_ssh_reply(&PodOp::MeasureUplink, "1250000.000\n").unwrap(),
            PodReply::Uplink { mbps: 1.25 }
        );
        assert!(parse_ssh_reply(&PodOp::MeasureUplink, "NaN\n").is_err());
        assert!(parse_ssh_reply(&PodOp::MeasureUplink, "-1\n").is_err());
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
                    repo: "Qwen/Qwen3-0.6B",
                    revision: None,
                    include: &[],
                    dest: "/root/models/qwen",
                    log_file: "/tmp/dl.log",
                },
            }),
            RenderedOp::Ssh(s) if s.contains("hf") && s.contains("Qwen/Qwen3-0.6B")
        ));
        assert!(matches!(
            render_op_command(&PodOp::StartDetached {
                session: "cv",
                job: Detached::Convert {
                    src_dir: "/root/models/qwen",
                    outfile: "/root/models/qwen/f16.gguf",
                    log_file: "/tmp/cv.log",
                },
            }),
            RenderedOp::Ssh(s) if s.contains("convert_hf_to_gguf.py")
        ));
    }

    /// Canary 1679 regression: on RunPod REST v2 pods created without a network volume (`mounts: {}`),
    /// `/workspace` does not exist at container boot (`Dockerfile` sets `WORKDIR /opt/benchmarks` and
    /// `mkdir -p /workspace/cache` runs only later in `PodOp::Upload`). Executing the rendered `PodOp::ProbeHealth`
    /// command via `sh -c` with no `/workspace` directory must stay side-effect-free, emit zero stderr, and
    /// produce valid free-disk output for `parse_ssh_reply`.
    #[test]
    fn probe_health_succeeds_without_workspace_dir_via_real_sh() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        static TEST_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("poot-probe-health-sh-{}-{seq}", std::process::id()));
        let bin_dir = dir.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();

        let fake_smi = bin_dir.join("nvidia-smi");
        std::fs::write(&fake_smi, "#!/bin/sh\nprintf '23500, 24576\\n'\n").unwrap();
        std::fs::set_permissions(&fake_smi, std::fs::Permissions::from_mode(0o755)).unwrap();

        let fake_tmux = bin_dir.join("tmux");
        std::fs::write(&fake_tmux, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&fake_tmux, std::fs::Permissions::from_mode(0o755)).unwrap();

        let host_path = std::env::var("PATH").unwrap_or_default();
        let test_path = format!("{}:{host_path}", bin_dir.display());
        let workspace_existed_before = Path::new("/workspace").exists();

        let RenderedOp::Ssh(cmd) = render_op_command(&PodOp::ProbeHealth) else {
            panic!("expected RenderedOp::Ssh for ProbeHealth");
        };
        let run_and_check = |shell_cmd: &str, label: &str| {
            let out = Command::new("sh")
                .arg("-c")
                .arg(shell_cmd)
                .env("PATH", &test_path)
                .output()
                .expect("spawn sh -c ProbeHealth");
            assert!(
                out.status.success(),
                "ProbeHealth ({label}) sh -c exited non-zero: {:?}",
                out.status
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let reply = parse_ssh_reply(&PodOp::ProbeHealth, &stdout).unwrap_or_else(|err| {
                panic!(
                    "ProbeHealth ({label}) reply failed to parse: {err} (stdout={stdout:?}, stderr={stderr:?})"
                )
            });
            assert!(
                stderr.trim().is_empty(),
                "ProbeHealth ({label}) must not emit df errors to stderr: {stderr:?}"
            );
            match reply {
                PodReply::Health(h) => {
                    assert!(h.free_vram_pct > 95.0, "unexpected free_vram_pct: {h:?}");
                    assert!(h.free_disk_gb > 0, "expected positive free_disk_gb: {h:?}");
                    assert!(
                        h.active_sessions.is_empty(),
                        "expected no tmux sessions: {h:?}"
                    );
                }
                other => panic!("expected PodReply::Health, got {other:?}"),
            }
        };

        // 1. Direct production `PodOp::ProbeHealth` command.
        run_and_check(&cmd, "production /workspace");
        if !workspace_existed_before {
            assert!(
                !Path::new("/workspace").exists(),
                "ProbeHealth must remain read-only and never create /workspace"
            );
        }

        // 2. Guaranteed-missing directory (fallback to `/`, 100% read-only even on a host with `/workspace`).
        let missing_ws = dir.join("missing-workspace");
        run_and_check(
            &render_probe_health_command(missing_ws.to_str().unwrap()),
            "missing workspace fallback",
        );
        assert!(
            !missing_ws.exists(),
            "ProbeHealth must never create a missing workspace directory"
        );

        // 3. Mounted/present workspace directory.
        let mounted_ws = dir.join("mounted-workspace");
        std::fs::create_dir_all(&mounted_ws).unwrap();
        run_and_check(
            &render_probe_health_command(mounted_ws.to_str().unwrap()),
            "mounted workspace present",
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Finding 1 (rv1674): when `PodOp::StartDetached` runs `( cmd ) > log 2>&1; echo $? > rc`, the pane's
    /// initial process (`sh -c`) dies immediately on `SIGTERM` (and pty teardown delivers `SIGHUP`), making
    /// `tmux has-session` return false at 0 ms while the child's `EXIT` trap is still flushing output.
    /// `PodOp::StopSession` must poll process-group liveness (`kill -0 -"$p"`) rather than `tmux has-session`
    /// so the trapped child finishes flushing its `===...-BEGIN===` block before `SIGKILL` fires.
    #[test]
    fn stop_session_waits_for_process_group_trap_flush_before_sigkill() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir =
            std::env::temp_dir().join(format!("poot-stop-session-flush-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin_dir = dir.join("bin");
        let tmux_state = dir.join("tmux-state");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&tmux_state).unwrap();

        // Fake `tmux` faithfully reproducing real tmux's session + process-group lifecycle on Linux:
        // - `new-session -d -s S W`: launches `setsid sh -c W` (`pane_pid == pgid`), and as soon as `pane_pid`
        //   exits (e.g. immediately on `SIGTERM`), marks the session gone and delivers `SIGHUP` to `-pane_pid`
        //   just like tmux pty teardown.
        // - `list-panes -t S -F '#{pane_pid}'`: prints `pane_pid`.
        // - `has-session -t S`: true iff `pane_pid` is still alive.
        // - `kill-session -t S`: kills `pane_pid` if still alive and deletes session state.
        let fake_tmux = bin_dir.join("tmux");
        std::fs::write(
            &fake_tmux,
            r#"#!/usr/bin/env bash
set -u
sub=${1:-}; shift || true
case "$sub" in
  new-session)
    sess=; cmd=
    while [ $# -gt 0 ]; do
      case "$1" in
        -d) shift ;;
        -s) sess=$2; shift 2 ;;
        *) cmd=$1; shift ;;
      esac
    done
    setsid sh -c "$cmd" >/dev/null 2>&1 </dev/null &
    p=$!
    printf '%s\n' "$p" > "$FAKE_TMUX_DIR/$sess.pid"
    (
      tail --pid="$p" -f /dev/null 2>/dev/null || true
      rm -f "$FAKE_TMUX_DIR/$sess.pid"
      kill -HUP -"$p" 2>/dev/null || true
    ) >/dev/null 2>&1 </dev/null &
    ;;
  list-panes)
    sess=
    while [ $# -gt 0 ]; do
      case "$1" in
        -t) sess=$2; shift 2 ;;
        *) shift ;;
      esac
    done
    [ -f "$FAKE_TMUX_DIR/$sess.pid" ] && cat "$FAKE_TMUX_DIR/$sess.pid"
    ;;
  has-session)
    sess=
    while [ $# -gt 0 ]; do
      case "$1" in
        -t) sess=$2; shift 2 ;;
        *) shift ;;
      esac
    done
    [ -f "$FAKE_TMUX_DIR/$sess.pid" ] && kill -0 "$(cat "$FAKE_TMUX_DIR/$sess.pid")" 2>/dev/null
    ;;
  kill-session)
    sess=
    while [ $# -gt 0 ]; do
      case "$1" in
        -t) sess=$2; shift 2 ;;
        *) shift ;;
      esac
    done
    if [ -f "$FAKE_TMUX_DIR/$sess.pid" ]; then
      p=$(cat "$FAKE_TMUX_DIR/$sess.pid")
      rm -f "$FAKE_TMUX_DIR/$sess.pid"
      kill -HUP -"$p" 2>/dev/null || true
    fi
    ;;
esac
"#,
        )
        .unwrap();
        std::fs::set_permissions(&fake_tmux, std::fs::Permissions::from_mode(0o755)).unwrap();

        let ready_fifo = dir.join("ready.fifo");
        let mkfifo_status = std::process::Command::new("mkfifo")
            .arg(&ready_fifo)
            .status()
            .unwrap();
        assert!(mkfifo_status.success());

        let child_script = dir.join("remote.sh");
        std::fs::write(
            &child_script,
            format!(
                "#!/usr/bin/env bash\n\
                 flush_on_exit() {{\n\
                   trap '' TERM HUP INT\n\
                   echo FLUSH_START\n\
                   sleep 0.35\n\
                   echo '===BANK-BEGIN==='\n\
                   echo 'flushed-payload'\n\
                   echo '===BANK-END==='\n\
                 }}\n\
                 trap flush_on_exit EXIT\n\
                 trap 'exit 143' TERM HUP INT\n\
                 echo ready > {}\n\
                 sleep 30\n",
                shell_quote(&ready_fifo.to_string_lossy())
            ),
        )
        .unwrap();
        std::fs::set_permissions(&child_script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let log_file = dir.join("exec.log");
        let sess_name = format!("rv1674-flush-{}", std::process::id());
        let cmd_str = format!("bash {}", shell_quote(&child_script.to_string_lossy()));
        let RenderedOp::Ssh(start_sh) = render_op_command(&PodOp::StartDetached {
            session: &sess_name,
            job: Detached::Exec {
                cmd: &cmd_str,
                log_file: &log_file.to_string_lossy(),
            },
        }) else {
            panic!("expected RenderedOp::Ssh for StartDetached");
        };
        let RenderedOp::Ssh(stop_sh) = render_op_command(&PodOp::StopSession(&sess_name)) else {
            panic!("expected RenderedOp::Ssh for StopSession");
        };

        let path_env = format!(
            "{}:{}",
            bin_dir.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let start_out = std::process::Command::new("sh")
            .arg("-c")
            .arg(&start_sh)
            .env("PATH", &path_env)
            .env("FAKE_TMUX_DIR", &tmux_state)
            .output()
            .unwrap();
        assert!(start_out.status.success(), "start failed: {start_out:?}");

        // Block until the child script has armed its traps (`ready.fifo`).
        let ready = std::fs::read_to_string(&ready_fifo).unwrap();
        assert_eq!(ready.trim(), "ready");

        let stop_out = std::process::Command::new("sh")
            .arg("-c")
            .arg(&stop_sh)
            .env("PATH", &path_env)
            .env("FAKE_TMUX_DIR", &tmux_state)
            .output()
            .unwrap();
        assert!(stop_out.status.success(), "stop failed: {stop_out:?}");

        let captured = std::fs::read_to_string(&log_file).unwrap_or_default();
        let _ = std::fs::remove_file(format!("/tmp/poot-session-{sess_name}.rc"));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            captured.contains("===BANK-BEGIN===\nflushed-payload\n===BANK-END==="),
            "StopSession killed the process group before EXIT trap finished flushing; got: {captured:?}"
        );
    }

    fn accept_until_done(
        listener: &std::net::TcpListener,
        done: &std::sync::atomic::AtomicBool,
    ) -> Option<std::net::TcpStream> {
        let (stream, _) = listener.accept().ok()?;
        if done.load(Ordering::Acquire) {
            return None;
        }
        Some(stream)
    }

    fn finish_listeners(done: &std::sync::atomic::AtomicBool, addrs: &[std::net::SocketAddr]) {
        done.store(true, Ordering::Release);
        for addr in addrs {
            let _ = std::net::TcpStream::connect_timeout(addr, Duration::from_millis(50));
        }
    }

    fn read_http_request_headers(stream: &mut std::net::TcpStream) -> String {
        use std::io::Read as _;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut buf = Vec::with_capacity(1024);
        let mut byte = [0u8; 1];
        while buf.len() < 16 * 1024 {
            match stream.read(&mut byte) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    buf.push(byte[0]);
                    if buf.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn hold_until_client_closes(stream: &mut std::net::TcpStream) {
        use std::io::Read as _;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut sink = [0u8; 16];
        while matches!(stream.read(&mut sink), Ok(n) if n > 0) {}
    }

    fn run_local_shell_no_proxy(cmd: &str) -> std::process::Output {
        let mut child = std::process::Command::new("sh");
        child.arg("-c").arg(cmd);
        for key in [
            "http_proxy",
            "HTTP_PROXY",
            "https_proxy",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
            "no_proxy",
            "NO_PROXY",
        ] {
            child.env_remove(key);
        }
        child.output().expect("spawn sh -c for MeasureUplink test")
    }

    /// Canary 1679 Attempt 2 regression (a): HuggingFace `/resolve/main/model.safetensors` responds with
    /// `HTTP 302` (`~1 KB` body) redirecting to the XetHub CDN (`Accept-Ranges: bytes`). `MeasureUplink`
    /// must follow the redirect (`-L`), send `Range: bytes=0-16777215`, measure the 16 MiB `206 Partial Content`
    /// payload rather than the tiny `302` body, and fail RED when `-L` is removed.
    #[test]
    fn measure_uplink_follows_302_redirect_with_range_206_and_fails_without_location_flag() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let cdn_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_addr = cdn_listener.local_addr().unwrap();
        let cdn_port = cdn_addr.port();
        let hub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub_addr = hub_listener.local_addr().unwrap();
        let hub_port = hub_addr.port();

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_hub = Arc::clone(&done);
        let hub_handle = std::thread::spawn(move || {
            let mut stream = accept_until_done(&hub_listener, &done_hub)?;
            let req = read_http_request_headers(&mut stream);
            let body = b"Found. Redirecting to XetHub CDN safetensors";
            let resp = format!(
                "HTTP/1.1 302 Found\r\n\
                 Location: http://127.0.0.1:{cdn_port}/xet-blob\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
            Some(req)
        });

        let payload_len = UPLINK_PROBE_RANGE_BYTES as usize;
        let done_cdn = Arc::clone(&done);
        let cdn_handle = std::thread::spawn(move || {
            let mut stream = accept_until_done(&cdn_listener, &done_cdn)?;
            let req = read_http_request_headers(&mut stream);
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\n\
                 Accept-Ranges: bytes\r\n\
                 Content-Range: bytes 0-{}/1503300328\r\n\
                 Content-Length: {payload_len}\r\n\
                 Connection: close\r\n\r\n",
                payload_len - 1
            );
            let _ = stream.write_all(resp.as_bytes());
            let chunk = vec![0x5au8; 64 * 1024];
            let mut remaining = payload_len;
            while remaining > 0 {
                let n = remaining.min(chunk.len());
                if stream.write_all(&chunk[..n]).is_err() {
                    break;
                }
                remaining -= n;
            }
            let _ = stream.flush();
            Some(req)
        });

        let hub_url =
            format!("http://127.0.0.1:{hub_port}/Qwen/Qwen3-0.6B/resolve/main/model.safetensors");
        let cmd = render_measure_uplink_command(
            &hub_url,
            UPLINK_PROBE_MAX_TIME_SECS,
            UPLINK_PROBE_RANGE_BYTES,
        );
        let out = run_local_shell_no_proxy(&cmd);
        finish_listeners(&done, &[hub_addr, cdn_addr]);
        let hub_req = hub_handle.join().unwrap();
        let cdn_req = cdn_handle.join().unwrap();

        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "MeasureUplink 302 -> 206 failed: status={:?} stdout={stdout:?} stderr={stderr:?}",
            out.status
        );
        let hub_req = hub_req.expect("hub listener did not receive initial request");
        let cdn_req = cdn_req.expect("CDN listener did not receive redirected request");
        assert!(
            hub_req
                .lines()
                .any(|l| l.eq_ignore_ascii_case("range: bytes=0-16777215")),
            "initial hub request missing Range: bytes=0-16777215 header:\n{hub_req}"
        );
        assert!(
            cdn_req
                .lines()
                .any(|l| l.eq_ignore_ascii_case("range: bytes=0-16777215")),
            "redirected CDN request missing Range: bytes=0-16777215 header:\n{cdn_req}"
        );

        let reply = parse_ssh_reply(&PodOp::MeasureUplink, &stdout).unwrap();
        match reply {
            PodReply::Uplink { mbps } => {
                assert!(
                    mbps > 1.0,
                    "expected realistic > 1.0 MB/s loopback throughput on 16 MiB 206 payload, got {mbps:.3} MB/s"
                );
            }
            other => panic!("expected PodReply::Uplink, got {other:?}"),
        }

        // Mutation guard: removing `-L` (`-fsSL` -> `-fsS`) against the same `302` response must fail RED.
        let red_hub = TcpListener::bind("127.0.0.1:0").unwrap();
        let red_addr = red_hub.local_addr().unwrap();
        let red_port = red_addr.port();
        let red_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let red_done_hub = Arc::clone(&red_done);
        let red_handle = std::thread::spawn(move || {
            let Some(mut stream) = accept_until_done(&red_hub, &red_done_hub) else {
                return;
            };
            let _ = read_http_request_headers(&mut stream);
            let body = b"Found. Redirecting to XetHub CDN safetensors";
            let resp = format!(
                "HTTP/1.1 302 Found\r\n\
                 Location: http://127.0.0.1:9/unreachable\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        });
        let red_url =
            format!("http://127.0.0.1:{red_port}/Qwen/Qwen3-0.6B/resolve/main/model.safetensors");
        let cmd_without_location = render_measure_uplink_command(
            &red_url,
            UPLINK_PROBE_MAX_TIME_SECS,
            UPLINK_PROBE_RANGE_BYTES,
        )
        .replace("-fsSL", "-fsS");
        let red_out = run_local_shell_no_proxy(&cmd_without_location);
        finish_listeners(&red_done, &[red_addr]);
        red_handle.join().unwrap();
        assert!(
            !red_out.status.success(),
            "MeasureUplink without -L must fail on unfollowed 302 redirect: stdout={:?} stderr={:?}",
            String::from_utf8_lossy(&red_out.stdout),
            String::from_utf8_lossy(&red_out.stderr),
        );
        assert!(
            String::from_utf8_lossy(&red_out.stderr).contains("http=302"),
            "expected http=302 diagnostic on unfollowed redirect, got stderr={:?}",
            String::from_utf8_lossy(&red_out.stderr),
        );
    }

    /// Canary 1679 Attempt 2 regression (b): when a slow link streams `206` payload bytes (e.g. `64 KiB`)
    /// after `302 -> 206` headers and hits `--max-time 1` mid-body (`curl` exit `28`), the shell command
    /// must exit `0` with the measured throughput (`~0.06 MB/s`) so `engine.rs` compares `mbps < min_uplink`
    /// cleanly instead of failing with `CommandFailed { code: 28 }`.
    #[test]
    fn measure_uplink_slow_streaming_body_at_max_time_reports_throughput_instead_of_rc28() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let cdn_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let cdn_addr = cdn_listener.local_addr().unwrap();
        let cdn_port = cdn_addr.port();
        let hub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub_addr = hub_listener.local_addr().unwrap();
        let hub_port = hub_addr.port();

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready = Arc::new(std::sync::Barrier::new(3));
        let ready_hub = Arc::clone(&ready);
        let done_hub = Arc::clone(&done);
        let hub_handle = std::thread::spawn(move || {
            ready_hub.wait();
            let Some(mut stream) = accept_until_done(&hub_listener, &done_hub) else {
                return;
            };
            let _ = read_http_request_headers(&mut stream);
            let body = b"redirecting";
            let resp = format!(
                "HTTP/1.1 302 Found\r\n\
                 Location: http://127.0.0.1:{cdn_port}/slow-blob\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        });

        let total_range = UPLINK_PROBE_RANGE_BYTES as usize;
        let ready_cdn = Arc::clone(&ready);
        let done_cdn = Arc::clone(&done);
        let cdn_handle = std::thread::spawn(move || {
            ready_cdn.wait();
            let mut stream = accept_until_done(&cdn_listener, &done_cdn)?;
            let req = read_http_request_headers(&mut stream);
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\n\
                 Accept-Ranges: bytes\r\n\
                 Content-Range: bytes 0-{}/1503300328\r\n\
                 Content-Length: {total_range}\r\n\r\n",
                total_range - 1
            );
            let _ = stream.write_all(resp.as_bytes());
            // Stream 64 KiB immediately, then hold the connection open past `--max-time 1`.
            let _ = stream.write_all(&vec![0x42u8; 64 * 1024]);
            let _ = stream.flush();
            hold_until_client_closes(&mut stream);
            Some(req)
        });

        ready.wait();
        let hub_url = format!("http://127.0.0.1:{hub_port}/resolve/main/model.safetensors");
        let cmd = render_measure_uplink_command(&hub_url, 1, UPLINK_PROBE_RANGE_BYTES);
        let out = run_local_shell_no_proxy(&cmd);
        finish_listeners(&done, &[hub_addr, cdn_addr]);
        hub_handle.join().unwrap();
        let cdn_req = cdn_handle.join().unwrap();

        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "partial 206 transfer at --max-time must exit 0 instead of rc=28: status={:?} stdout={stdout:?} stderr={stderr:?}",
            out.status
        );
        let cdn_req = cdn_req.expect("slow CDN listener did not receive redirected request");
        assert!(
            cdn_req
                .lines()
                .any(|l| l.eq_ignore_ascii_case("range: bytes=0-16777215")),
            "slow CDN request missing Range header:\n{cdn_req}"
        );
        let reply = parse_ssh_reply(&PodOp::MeasureUplink, &stdout).unwrap();
        match reply {
            PodReply::Uplink { mbps } => {
                assert!(
                    (0.01..0.5).contains(&mbps),
                    "expected ~0.06 MB/s (0.01..0.5 MB/s) for 64 KiB over 1 s timeout, got {mbps:.4} MB/s (stdout={stdout:?})"
                );
            }
            other => panic!("expected PodReply::Uplink, got {other:?}"),
        }
    }

    /// Canary 1679 Attempt 2 regression (c): when `curl` times out (`rc=28`) before receiving any `200`/`206`
    /// payload bytes (hung TCP accept with `http=000`, `302` redirect to a hung target with `http=302`, or
    /// `206` headers with `0` body bytes), the shell command must exit `28` so `SshShell::run` reports
    /// `CommandFailed { code: 28 }`.
    #[test]
    fn measure_uplink_hung_before_payload_exits_28() {
        use std::io::Write as _;
        use std::net::TcpListener;

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready = Arc::new(std::sync::Barrier::new(5));

        // Subcase 1: TCP accept hangs with zero HTTP response bytes (`http=000`, `size=0`).
        let hung_accept = TcpListener::bind("127.0.0.1:0").unwrap();
        let hung_accept_addr = hung_accept.local_addr().unwrap();
        let hung_accept_port = hung_accept_addr.port();
        let r1 = Arc::clone(&ready);
        let d1 = Arc::clone(&done);
        let srv1 = std::thread::spawn(move || {
            r1.wait();
            if let Some(mut stream) = accept_until_done(&hung_accept, &d1) {
                let _ = read_http_request_headers(&mut stream);
                hold_until_client_closes(&mut stream);
            }
        });

        // Subcase 2: `302` redirect (with non-empty 302 body) whose target accepts TCP and hangs (`http=302`, `size=0`).
        let hung_cdn = TcpListener::bind("127.0.0.1:0").unwrap();
        let hung_cdn_addr = hung_cdn.local_addr().unwrap();
        let hung_cdn_port = hung_cdn_addr.port();
        let hub_302 = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub_302_addr = hub_302.local_addr().unwrap();
        let hub_302_port = hub_302_addr.port();
        let r2_hub = Arc::clone(&ready);
        let d2_hub = Arc::clone(&done);
        let srv2_hub = std::thread::spawn(move || {
            r2_hub.wait();
            let Some(mut stream) = accept_until_done(&hub_302, &d2_hub) else {
                return;
            };
            let _ = read_http_request_headers(&mut stream);
            let body = b"redirecting to hung cdn";
            let resp = format!(
                "HTTP/1.1 302 Found\r\n\
                 Location: http://127.0.0.1:{hung_cdn_port}/hung\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        });
        let r2_cdn = Arc::clone(&ready);
        let d2_cdn = Arc::clone(&done);
        let srv2_cdn = std::thread::spawn(move || {
            r2_cdn.wait();
            if let Some(mut stream) = accept_until_done(&hung_cdn, &d2_cdn) {
                let _ = read_http_request_headers(&mut stream);
                hold_until_client_closes(&mut stream);
            }
        });

        // Subcase 3: `206` headers sent, zero payload bytes sent before `--max-time 1` (`http=206`, `size=0`).
        let zero_body_cdn = TcpListener::bind("127.0.0.1:0").unwrap();
        let zero_body_addr = zero_body_cdn.local_addr().unwrap();
        let zero_body_port = zero_body_addr.port();
        let r3 = Arc::clone(&ready);
        let d3 = Arc::clone(&done);
        let srv3 = std::thread::spawn(move || {
            r3.wait();
            if let Some(mut stream) = accept_until_done(&zero_body_cdn, &d3) {
                let _ = read_http_request_headers(&mut stream);
                let resp = "HTTP/1.1 206 Partial Content\r\n\
                            Content-Range: bytes 0-16777215/1503300328\r\n\
                            Content-Length: 16777216\r\n\r\n";
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                hold_until_client_closes(&mut stream);
            }
        });

        ready.wait();

        // Run all three 1s timeout checks concurrently so wall time stays ~1s.
        let run1 = std::thread::spawn(move || {
            let url = format!("http://127.0.0.1:{hung_accept_port}/model.safetensors");
            run_local_shell_no_proxy(&render_measure_uplink_command(
                &url,
                1,
                UPLINK_PROBE_RANGE_BYTES,
            ))
        });
        let run2 = std::thread::spawn(move || {
            let url = format!("http://127.0.0.1:{hub_302_port}/model.safetensors");
            run_local_shell_no_proxy(&render_measure_uplink_command(
                &url,
                1,
                UPLINK_PROBE_RANGE_BYTES,
            ))
        });
        let run3 = std::thread::spawn(move || {
            let url = format!("http://127.0.0.1:{zero_body_port}/model.safetensors");
            run_local_shell_no_proxy(&render_measure_uplink_command(
                &url,
                1,
                UPLINK_PROBE_RANGE_BYTES,
            ))
        });

        let out1 = run1.join().unwrap();
        let out2 = run2.join().unwrap();
        let out3 = run3.join().unwrap();
        finish_listeners(
            &done,
            &[
                hung_accept_addr,
                hub_302_addr,
                hung_cdn_addr,
                zero_body_addr,
            ],
        );
        srv1.join().unwrap();
        srv2_hub.join().unwrap();
        srv2_cdn.join().unwrap();
        srv3.join().unwrap();

        for (label, expected_http, out) in [
            ("hung TCP accept", "http=000", out1),
            ("302 to hung target", "http=302", out2),
            ("206 headers with 0 body bytes", "http=206", out3),
        ] {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(28),
                "{label} must exit 28: status={:?} stdout={stdout:?} stderr={stderr:?}",
                out.status
            );
            assert!(
                stdout.is_empty(),
                "{label} must not emit speed stdout on failure: {stdout:?}"
            );
            assert!(
                stderr.contains("uplink probe failed: rc=28") && stderr.contains(expected_http),
                "{label} stderr missing expected diagnostic ({expected_http}): {stderr:?}"
            );
        }
    }

    /// The shell the pod's tmux runs these commands under: `dash` where this host has it (that is the
    /// bench image's `/bin/sh`), else the local `/bin/sh`. The commands themselves are POSIX `sh`.
    fn posix_shell() -> &'static str {
        static SHELL: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
        SHELL
            .get_or_init(|| {
                match std::process::Command::new("dash")
                    .arg("-c")
                    .arg("exit 0")
                    .status()
                {
                    Ok(status) if status.success() => "dash",
                    _ => "sh",
                }
            })
            .to_owned()
    }

    /// A fake `tmux` that runs the session command inline (so the `.rc` file is complete when this
    /// returns) and reports no live session afterwards: enough for hermetic StartDetached tests.
    fn write_sync_tmux(bin_dir: &Path) {
        use std::os::unix::fs::PermissionsExt as _;
        let tmux = bin_dir.join("tmux");
        std::fs::write(
            &tmux,
            r#"#!/bin/sh
sub=$1; shift
case "$sub" in
  new-session)
    cmd=
    while [ $# -gt 0 ]; do
      case "$1" in
        -d) shift ;;
        -s) shift 2 ;;
        *) cmd=$1; shift ;;
      esac
    done
    sh -c "$cmd"
    ;;
  has-session) exit 1 ;;
  *) exit 0 ;;
esac
"#,
        )
        .unwrap();
        std::fs::set_permissions(&tmux, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// A unique scratch directory with a `bin/` for fake tools.
    fn toolchain_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("poot-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        dir
    }

    /// The rendered Download command must carry `hf` by exact path (a non-login `/bin/sh` on the pod has
    /// none of the image's tool directories on `PATH`: sshd resets it), create the destination before
    /// invoking it, and run to completion under the POSIX shell. `PATH` here holds only the system
    /// directories, so `hf` can only be reached through the command's own PATH export.
    #[test]
    fn detached_download_resolves_hf_on_its_path_and_creates_the_destination() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = toolchain_dir("dl-sh");
        let bin_dir = dir.join("bin");
        let hf_args = dir.join("hf-args");
        let fake_hf = bin_dir.join("hf");
        std::fs::write(
            &fake_hf,
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$FAKE_HF_ARGS\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&fake_hf, std::fs::Permissions::from_mode(0o755)).unwrap();

        let tools = PodTools {
            user_bin: Box::leak(bin_dir.to_string_lossy().into_owned().into_boxed_str()),
            benchmarks_dir: "/opt/benchmarks",
            runner: "/root/poot-bench-runner",
            convert_script: "/opt/llama.cpp/convert_hf_to_gguf.py",
            convert_python: "/opt/tf-venv/bin/python",
        };
        let dest = dir.join("models").join("qwen");
        let log = dir.join("dl.log");
        let dest_str = dest.to_string_lossy().into_owned();
        let log_str = log.to_string_lossy().into_owned();
        let job = Detached::Download {
            repo: "org/qwen3-0.6b",
            revision: Some("abc123"),
            include: &["*.safetensors".to_string()],
            dest: &dest_str,
            log_file: &log_str,
        };
        let (inner, _) = render_detached_inner(&tools, &job);

        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&inner)
            .env("FAKE_HF_ARGS", &hf_args)
            .output()
            .expect("spawn posix shell for the Download command");
        assert!(
            out.status.success(),
            "Download command failed under {}: {:?} stderr={:?}",
            posix_shell(),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let args = std::fs::read_to_string(&hf_args).expect("hf must have run with its arguments");
        assert!(
            args.contains("org/qwen3-0.6b")
                && args.contains("--revision")
                && args.contains("abc123")
                && args.contains("--include")
                && args.contains("*.safetensors")
                && args.contains(dest_str.as_str()),
            "unexpected hf arguments: {args:?}"
        );
        assert!(
            dest.is_dir(),
            "the rendered command must create the destination before downloading into it"
        );
    }

    /// The rendered Convert command runs the image's pinned venv python on the exact converter script,
    /// creates the outfile's directory first, and fails (session exit 1) when the script is absent.
    #[test]
    fn detached_convert_uses_the_exact_venv_and_creates_the_outfile_dir() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = toolchain_dir("convert-sh");
        let bin_dir = dir.join("bin");
        write_sync_tmux(&bin_dir);

        let script = dir.join("convert_hf_to_gguf.py");
        std::fs::write(&script, "# fake converter\n").unwrap();
        let py_args = dir.join("py-args");
        let fake_python = bin_dir.join("fake-python");
        std::fs::write(
            &fake_python,
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$FAKE_PY_ARGS\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&fake_python, std::fs::Permissions::from_mode(0o755)).unwrap();

        let tools = PodTools {
            user_bin: "/root/.local/bin",
            benchmarks_dir: "/opt/benchmarks",
            runner: "/root/poot-bench-runner",
            convert_script: Box::leak(script.to_string_lossy().into_owned().into_boxed_str()),
            convert_python: Box::leak(fake_python.to_string_lossy().into_owned().into_boxed_str()),
        };
        // The model directory does not exist yet: the command must create the outfile's directory.
        let outfile = dir.join("models").join("qwen").join("f16.gguf");
        let log = dir.join("convert.log");
        let outfile_str = outfile.to_string_lossy().into_owned();
        let log_str = log.to_string_lossy().into_owned();
        let session = format!("cv-{}", std::process::id());
        let start = render_start_detached(
            &tools,
            &session,
            &Detached::Convert {
                src_dir: "/root/models/qwen",
                outfile: &outfile_str,
                log_file: &log_str,
            },
        );
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&start)
            .env(
                "PATH",
                format!(
                    "{}:{}",
                    bin_dir.display(),
                    std::env::var("PATH").unwrap_or_default()
                ),
            )
            .env("FAKE_PY_ARGS", &py_args)
            .output()
            .expect("spawn posix shell for the Convert command");
        assert!(out.status.success(), "start failed: {out:?}");
        let rc = std::fs::read_to_string(format!("/tmp/poot-session-{session}.rc")).unwrap();
        assert_eq!(rc.trim(), "0", "the convert session must succeed");
        assert!(
            outfile.parent().unwrap().is_dir(),
            "the rendered command must create the outfile's directory"
        );
        let args = std::fs::read_to_string(&py_args).expect("the venv python must have run");
        let script_str = script.to_string_lossy().into_owned();
        assert!(
            args.contains(&script_str)
                && args.contains("/root/models/qwen")
                && args.contains("--outfile")
                && args.contains("--outtype")
                && args.contains("f16"),
            "unexpected converter arguments: {args:?}"
        );
        let _ = std::fs::remove_file(format!("/tmp/poot-session-{session}.rc"));

        // A converter script that is not on the pod: the session must exit non-zero, never silently succeed.
        let session = format!("cv-missing-{}", std::process::id());
        let mut tools_missing = tools;
        tools_missing.convert_script = "/no/such/convert.py";
        let start = render_start_detached(
            &tools_missing,
            &session,
            &Detached::Convert {
                src_dir: "/root/models/qwen",
                outfile: &outfile_str,
                log_file: &log_str,
            },
        );
        let _ = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&start)
            .env(
                "PATH",
                format!(
                    "{}:{}",
                    bin_dir.display(),
                    std::env::var("PATH").unwrap_or_default()
                ),
            )
            .output()
            .expect("spawn posix shell for the failing Convert command");
        let rc = std::fs::read_to_string(format!("/tmp/poot-session-{session}.rc")).unwrap();
        assert_eq!(
            rc.trim(),
            "1",
            "a missing converter script must fail the session"
        );
        let _ = std::fs::remove_file(format!("/tmp/poot-session-{session}.rc"));
    }

    /// The rendered Sweep command runs the image's `run-sweep.sh` from the harness directory with the
    /// model root, image digest and runner as exact environment/arguments, creating the directories it
    /// enters first, under the POSIX shell.
    #[test]
    fn detached_sweep_runs_the_harness_with_the_exact_environment() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = toolchain_dir("sweep-sh");
        let bin_dir = dir.join("bin");
        write_sync_tmux(&bin_dir);
        let bench_dir = dir.join("bench");
        std::fs::create_dir_all(&bench_dir).unwrap();
        let sweep_out = dir.join("sweep-env");
        let stub = bench_dir.join("run-sweep.sh");
        std::fs::write(
            &stub,
            "#!/bin/sh\n{ printf 'PWD=%s\\n' \"$PWD\"; printf 'MODELS=%s\\n' \"$MODELS_DIR\"; \
             printf 'DIGEST=%s\\n' \"$POOT_BENCH_IMAGE_DIGEST\"; printf 'RUNNER=%s\\n' \"$POOT_BENCH_POOT_BIN\"; \
             printf 'ARGS=%s\\n' \"$*\"; } > \"$SWEEP_STUB_OUT\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let tools = PodTools {
            user_bin: "/root/.local/bin",
            benchmarks_dir: Box::leak(bench_dir.to_string_lossy().into_owned().into_boxed_str()),
            runner: "/root/poot-bench-runner",
            convert_script: "/opt/llama.cpp/convert_hf_to_gguf.py",
            convert_python: "/opt/tf-venv/bin/python",
        };
        let models_root = dir.join("models-root");
        let log = dir.join("sweep.log");
        let models_root_str = models_root.to_string_lossy().into_owned();
        let log_str = log.to_string_lossy().into_owned();
        let session = format!("sweep-{}", std::process::id());
        let spec = SweepSpec {
            models_root: &models_root_str,
            image_digest: "sha256:feedface",
            model: "qwen3-0.6b",
            scenario: "decode-curve",
            run_id: "run-1-qwen3-0.6b",
            repeats: 2,
            skip_repeats: &[1],
            log_file: &log_str,
            backend: None,
            framework: None,
            concurrency: None,
            native_serve: false,
        };
        let start = render_start_detached(&tools, &session, &Detached::Sweep(spec));
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&start)
            .env(
                "PATH",
                format!(
                    "{}:{}",
                    bin_dir.display(),
                    std::env::var("PATH").unwrap_or_default()
                ),
            )
            .env("SWEEP_STUB_OUT", &sweep_out)
            .output()
            .expect("spawn posix shell for the Sweep command");
        assert!(
            out.status.success(),
            "Sweep start failed: {out:?} stderr={:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        let rc = std::fs::read_to_string(format!("/tmp/poot-session-{session}.rc")).unwrap();
        assert_eq!(rc.trim(), "0");
        let _ = std::fs::remove_file(format!("/tmp/poot-session-{session}.rc"));

        let env = std::fs::read_to_string(&sweep_out).expect("run-sweep.sh must have run");
        assert!(
            env.contains(&format!("PWD={}", bench_dir.display())),
            "the command must cd into the harness directory: {env:?}"
        );
        assert!(
            env.contains(&format!("MODELS={}", models_root.display())),
            "MODELS_DIR must be the job's model root: {env:?}"
        );
        assert!(env.contains("DIGEST=sha256:feedface"), "{env:?}");
        assert!(env.contains("RUNNER=/root/poot-bench-runner"), "{env:?}");
        assert!(
            env.contains("--model qwen3-0.6b")
                && env.contains("--scenario decode-curve")
                && env.contains("--run-id run-1-qwen3-0.6b")
                && env.contains("--repeats 2")
                && env.contains("--skip-repeats 1")
                && env.contains("--skip-unsupported"),
            "unexpected sweep arguments: {env:?}"
        );
        assert!(
            models_root.is_dir(),
            "the rendered command must create the model root before the harness reads it"
        );
    }

    /// The gather-side commands (`ListCompleteSets` and the partial mirror) are POSIX `sh` over a
    /// temporary results tree: only complete sets are listed, and the mirror prints the frames of the
    /// set still being swept.
    #[test]
    fn list_complete_sets_and_mirror_run_under_posix_sh() {
        let dir = toolchain_dir("gather-sh");
        let root = dir.join("results");
        let complete = "run-1-model-r1";
        let incomplete = "run-1-model-r2";
        for (name, files) in [
            (complete, vec!["env.json", "results.jsonl", "report.md"]),
            (incomplete, vec!["env.json"]),
        ] {
            let set = root.join(name);
            std::fs::create_dir_all(&set).unwrap();
            for file in files {
                std::fs::write(
                    set.join(file),
                    if file == "results.jsonl" {
                        "{\"status\":\"ok\"}\n".to_string()
                    } else if file == "env.json" {
                        r#"{"gpu_name":"GPU"}"#.to_string()
                    } else {
                        "report".to_string()
                    },
                )
                .unwrap();
            }
        }

        let root_str = root.to_string_lossy().into_owned();
        let cmd =
            render_list_complete_sets(&root_str, &[complete.to_string(), incomplete.to_string()]);
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&cmd)
            .output()
            .expect("spawn posix shell for ListCompleteSets");
        assert!(out.status.success(), "ListCompleteSets failed: {out:?}",);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), complete, "only complete sets are listed");

        let mirror = crate::gather::partial::mirror_command(
            &root_str,
            &[complete.to_string(), incomplete.to_string()],
        );
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&mirror)
            .output()
            .expect("spawn posix shell for the mirror command");
        assert!(out.status.success(), "mirror command failed: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(complete) && stdout.contains(r#"{"status":"ok"}"#),
            "the mirror must print the swept set's frames: {stdout:?}"
        );
    }

    /// `PrepareBench` verifies the uploaded runner's SHA-256, unpacks the harness bundle under the
    /// harness directory (creating it first) and makes `run-sweep.sh` executable, under the POSIX shell;
    /// a runner that is not the pinned build exits `PREPARE_STALE_EXIT` without touching the pod.
    #[test]
    fn prepare_bench_unpacks_the_bundle_and_refuses_a_stale_runner() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = toolchain_dir("prepare-sh");
        let runner = dir.join("poot-bench-runner");
        std::fs::write(&runner, "#!/bin/sh\necho runner\n").unwrap();
        std::fs::set_permissions(&runner, std::fs::Permissions::from_mode(0o755)).unwrap();
        let (sha, _) = crate::scheduler::client::sha256_file(&runner).unwrap();

        let stage = dir.join("stage");
        std::fs::create_dir_all(&stage).unwrap();
        std::fs::write(stage.join("run-sweep.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(stage.join("manifest.toml"), "[]\n").unwrap();
        let bundle = dir.join("harness.tar");
        let tar_ok = std::process::Command::new("tar")
            .arg("-cf")
            .arg(&bundle)
            .arg("-C")
            .arg(&stage)
            .arg("run-sweep.sh")
            .arg("manifest.toml")
            .status()
            .unwrap();
        assert!(tar_ok.success(), "test fixture tar failed");

        let tools = PodTools {
            user_bin: "/root/.local/bin",
            benchmarks_dir: Box::leak(
                dir.join("bench")
                    .to_string_lossy()
                    .into_owned()
                    .into_boxed_str(),
            ),
            runner: Box::leak(runner.to_string_lossy().into_owned().into_boxed_str()),
            convert_script: "/opt/llama.cpp/convert_hf_to_gguf.py",
            convert_python: "/opt/tf-venv/bin/python",
        };
        let cmd = render_prepare_bench(&tools, &sha, &bundle.to_string_lossy());
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&cmd)
            .output()
            .expect("spawn posix shell for PrepareBench");
        assert!(
            out.status.success(),
            "PrepareBench failed: {out:?} stderr={:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(dir.join("bench").join("manifest.toml").is_file());
        assert!(dir.join("bench").join("run-sweep.sh").is_file());

        // A runner that is not the pinned build: refused with the stale exit code, nothing unpacked.
        let bench_before = std::fs::read(dir.join("bench").join("manifest.toml")).unwrap();
        std::fs::write(&runner, "#!/bin/sh\necho other\n").unwrap();
        let out = std::process::Command::new(posix_shell())
            .arg("-c")
            .arg(&cmd)
            .output()
            .expect("spawn posix shell for the stale PrepareBench");
        assert_eq!(
            out.status.code(),
            Some(PREPARE_STALE_EXIT),
            "a stale runner must exit PREPARE_STALE_EXIT"
        );
        assert_eq!(
            std::fs::read(dir.join("bench").join("manifest.toml")).unwrap(),
            bench_before,
            "a stale runner must not re-unpack the bundle"
        );
    }

    #[test]
    fn native_serve_sweep_renders_rust_bench_worker_with_zero_python_invocations() {
        let rendered = render_op_command(&PodOp::StartDetached {
            session: "sweep-serve",
            job: Detached::Sweep(SweepSpec {
                models_root: "/workspace/models",
                image_digest: "sha256:1234",
                model: "qwen4-35b-a3b-q6",
                scenario: "real-usage-serve",
                run_id: "run-9-qwen4",
                repeats: 3,
                skip_repeats: &[1],
                log_file: "/tmp/serve.log",
                backend: Some("ptx"),
                framework: Some("poot"),
                concurrency: Some(1),
                native_serve: true,
            }),
        });
        let RenderedOp::Ssh(cmd) = rendered else {
            panic!("expected Ssh command");
        };
        assert!(
            cmd.contains("/root/poot-orchestrator bench-worker"),
            "must invoke Rust bench-worker: {cmd}"
        );
        assert!(
            !cmd.contains("run-sweep.sh") && !cmd.contains("python"),
            "native_serve sweep must not invoke run-sweep.sh or python: {cmd}"
        );
        assert!(cmd.contains("--concurrency 1"), "{cmd}");
        assert!(cmd.contains("--framework") && cmd.contains("poot"), "{cmd}");
        assert!(cmd.contains("--backend") && cmd.contains("ptx"), "{cmd}");
    }
}
