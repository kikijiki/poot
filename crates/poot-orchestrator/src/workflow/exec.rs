//! Small helpers shared by the pool paths: the patchelf step for an uploaded binary and the per-run scratch
//! directory the runner build uses.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::log;

/// Typed errors creating a per-run scratch directory.
#[derive(Debug, thiserror::Error)]
pub(super) enum ScratchError {
    #[error("system clock before UNIX epoch")]
    Clock(#[from] std::time::SystemTimeError),
    #[error("create {path}")]
    CreateDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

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

/// A per-run scratch directory: the patched runner binary, the build worktree and the run's ssh
/// known-hosts file live here, so two runs never share a path. Removed when dropped.
pub(super) struct Scratch(PathBuf);

impl Scratch {
    #[expect(
        clippy::disallowed_methods,
        reason = "scratch directory uniqueness needs a wall clock outside the pool scheduler's Clock"
    )]
    pub(super) fn new(tag: &str) -> Result<Scratch, ScratchError> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir =
            std::env::temp_dir().join(format!("poot-orch-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&dir).map_err(|source| ScratchError::CreateDir {
            path: dir.clone(),
            source,
        })?;
        Ok(Scratch(dir))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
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
