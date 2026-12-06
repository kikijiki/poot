//! Incremental and end-of-lease pull-back of detached `exec` output logs (`POOT-1674`).
//!
//! Pulling raw byte chunks starting at the local log file's current length both while a session is
//! `Running` and when it exits or exceeds `--max-cmd` ensures finished steps' output is preserved on
//! disk without single-call SSH timeouts or UTF-8 boundary corruption.

use std::io::Write as _;
use std::path::Path;

use crate::clock::Clock;
use crate::shell::{PodError, PodOp, PodReply, PodShell};

use super::engine::SHORT_OP_TIMEOUT;

/// Maximum bytes transferred per `PodOp::ReadLog` call so each chunk comfortably fits inside
/// [`SHORT_OP_TIMEOUT`] (30 s) even on a 1 MB/s uplink.
pub(crate) const EXEC_LOG_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

/// Safety bound on consecutive chunks drained at lease end (256 MiB).
const MAX_DRAIN_CHUNKS: usize = 64;

fn local_log_len(local_log_path: &Path) -> u64 {
    if local_log_path.as_os_str().is_empty() {
        return 0;
    }
    std::fs::metadata(local_log_path)
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Pull at most one [`EXEC_LOG_CHUNK_BYTES`] slice from `remote_log` starting at the current byte
/// length of `local_log_path` and append it verbatim.
pub(crate) fn pull_exec_log_once(
    shell: &dyn PodShell,
    clock: &dyn Clock,
    remote_log: &str,
    local_log_path: &Path,
) -> Result<usize, PodError> {
    if local_log_path.as_os_str().is_empty() {
        return Ok(0);
    }
    let offset = local_log_len(local_log_path);
    let reply = shell.run(
        PodOp::ReadLog {
            path: remote_log,
            offset,
            max_bytes: EXEC_LOG_CHUNK_BYTES,
        },
        clock.deadline(SHORT_OP_TIMEOUT),
    )?;
    let PodReply::LogChunk(chunk) = reply else {
        return Err(PodError::Parse(format!(
            "unexpected ReadLog reply: {reply:?}"
        )));
    };
    if chunk.is_empty() {
        return Ok(0);
    }
    if let Some(parent) = local_log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(local_log_path)
        .map_err(|e| PodError::Local(format!("open {}: {e}", local_log_path.display())))?;
    file.write_all(&chunk)
        .map_err(|e| PodError::Local(format!("write {}: {e}", local_log_path.display())))?;
    let _ = file.flush();
    Ok(chunk.len())
}

/// Drain all remaining unread bytes from `remote_log` into `local_log_path` before scratch cleanup.
pub(crate) fn drain_exec_log(
    shell: &dyn PodShell,
    clock: &dyn Clock,
    remote_log: &str,
    local_log_path: &Path,
) {
    if local_log_path.as_os_str().is_empty() {
        return;
    }
    for _ in 0..MAX_DRAIN_CHUNKS {
        match pull_exec_log_once(shell, clock, remote_log, local_log_path) {
            Ok(n) if (n as u64) < EXEC_LOG_CHUNK_BYTES => break,
            Ok(_) => {}
            Err(_) => break,
        }
    }
}
