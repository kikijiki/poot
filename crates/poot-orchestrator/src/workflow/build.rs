//! Building the poot runner binary that runs on the pod.

use super::{Context, Path, PathBuf, Result, Scratch, anyhow, bail, log, repo_root, sh};

/// A detached git worktree of the requested ref, removed when dropped.
pub(super) struct Worktree {
    repo: PathBuf,
    path: PathBuf,
}

impl Worktree {
    fn add(repo: &Path, path: PathBuf, sha: &str) -> Result<Worktree> {
        sh(
            std::process::Command::new("git")
                .args(["worktree", "add", "--detach"])
                .arg(&path)
                .arg(sha)
                .current_dir(repo),
            "git worktree add",
        )?;
        Ok(Worktree {
            repo: repo.to_path_buf(),
            path,
        })
    }
}

impl Drop for Worktree {
    fn drop(&mut self) {
        if let Err(e) = sh(
            std::process::Command::new("git")
                .args(["worktree", "remove", "--force"])
                .arg(&self.path)
                .current_dir(&self.repo),
            "git worktree remove",
        ) {
            log(format!("{e:#}"));
        }
    }
}

/// Build the runner at `git_ref` and return the patched copy in `scratch`. A ref other than HEAD builds in
/// a throwaway worktree under `scratch` that is removed before this returns.
pub(super) fn build_poot_runner(git_ref: &str, sha: &str, scratch: &Scratch) -> Result<PathBuf> {
    let repo = repo_root()?;
    let head = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .current_dir(&repo),
        "git rev-parse HEAD",
    )?
    .trim()
    .to_string();
    // Build in place for HEAD; otherwise in a clean worktree of the requested ref (cold target, reproducible).
    let worktree = if git_ref == "HEAD" || sha == head {
        None
    } else {
        let wt = scratch.path().join("worktree");
        log(format!(
            "adding worktree for {git_ref} at {} (cold build)",
            wt.display()
        ));
        Some(Worktree::add(&repo, wt, sha)?)
    };
    let build_repo = worktree.as_ref().map_or(repo, |wt| wt.path.clone());

    // The runner generates kernels at runtime, so a release build with no extra features suffices.
    // When `cargo-zigbuild` and `zig` are on PATH (provided by the devshell), link against Ubuntu
    // 24.04's glibc 2.39 so a newer host glibc cannot emit incompatible `GLIBC_*` symbol versions.
    let runner_dir = build_repo.join("benchmarks").join("runners").join("poot");
    if has_zigbuild() {
        log(format!(
            "building the poot bench runner (release, target {POD_GLIBC_TARGET}) in {}...",
            runner_dir.display()
        ));
    } else {
        log(format!(
            "building the poot bench runner (release, host glibc; cargo-zigbuild/zig not found) in {}...",
            runner_dir.display()
        ));
    }
    let built = build_runner_artifact("cargo", &runner_dir)?;
    patchelf_for_pod(&built, scratch)
}

pub(super) const RUNNER_BIN: &str = "poot-bench-runner";

/// RunPod bench images (`ghcr.io/kikijiki/poot-bench:latest`) are Ubuntu 24.04 (glibc 2.39).
/// Targeting this glibc floor via `cargo-zigbuild` prevents a newer host glibc (for example,
/// NixOS unstable glibc 2.44) from leaking `GLIBC_2.43`/`2.44` symbols into the uploaded binary.
pub(super) const POD_GLIBC_TARGET: &str = "x86_64-unknown-linux-gnu.2.39";

/// Whether both `cargo-zigbuild` and `zig` are available on `PATH`.
pub(super) fn has_zigbuild() -> bool {
    which("cargo-zigbuild") && which("zig")
}

/// Cargo arguments to build the release runner artifact.
pub(super) fn runner_build_args(use_zigbuild: bool) -> &'static [&'static str] {
    if use_zigbuild {
        &[
            "zigbuild",
            "--release",
            "--target",
            POD_GLIBC_TARGET,
            "--message-format=json",
        ]
    } else {
        &["build", "--release", "--message-format=json"]
    }
}

/// Build the runner package in `runner_dir` with `cargo` and return the executable cargo reports having
/// built for it. The path comes from cargo's own JSON messages, never from a guess at the target
/// directory: an exported `CARGO_TARGET_DIR` puts the binary elsewhere, and whatever stale binary sits
/// under `runner_dir/target` must not be uploaded as this build's.
pub(super) fn build_runner_artifact(cargo: &str, runner_dir: &Path) -> Result<PathBuf> {
    build_runner_artifact_for_mode(cargo, runner_dir, has_zigbuild())
}

/// Build the runner package in `runner_dir` with `cargo`, explicitly selecting `cargo zigbuild`
/// (pinned to [`POD_GLIBC_TARGET`]) or plain `cargo build`.
pub(super) fn build_runner_artifact_for_mode(
    cargo: &str,
    runner_dir: &Path,
    use_zigbuild: bool,
) -> Result<PathBuf> {
    let args = runner_build_args(use_zigbuild);
    let label = if use_zigbuild {
        "cargo zigbuild --release"
    } else {
        "cargo build --release"
    };
    let messages = sh(
        std::process::Command::new(cargo)
            .args(args)
            .current_dir(runner_dir),
        label,
    )?;
    runner_executable(&messages, &runner_dir.join("Cargo.toml"))
}

/// The runner executable named by a `cargo build --message-format=json` stream for the package at
/// `manifest`. Refuses when cargo reported none: nothing else is known to come from this build.
pub(super) fn runner_executable(cargo_messages: &str, manifest: &Path) -> Result<PathBuf> {
    let manifest = manifest
        .canonicalize()
        .with_context(|| format!("resolve {}", manifest.display()))?;
    let mut executable = None;
    for message in cargo_messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
    {
        if message["reason"] != "compiler-artifact" || message["target"]["name"] != RUNNER_BIN {
            continue;
        }
        let is_bin = message["target"]["kind"]
            .as_array()
            .is_some_and(|kinds| kinds.iter().any(|kind| kind == "bin"));
        let same_package = message["manifest_path"]
            .as_str()
            .and_then(|path| Path::new(path).canonicalize().ok())
            .is_some_and(|path| path == manifest);
        if let (true, true, Some(path)) = (is_bin, same_package, message["executable"].as_str()) {
            executable = Some(PathBuf::from(path));
        }
    }
    let executable = executable.ok_or_else(|| {
        anyhow!(
            "cargo did not report a `{RUNNER_BIN}` executable for {}; refusing to upload a binary \
             found by path",
            manifest.display()
        )
    })?;
    if !executable.is_file() {
        bail!(
            "cargo reported {} as the runner, but it is not a file",
            executable.display()
        );
    }
    Ok(executable)
}

/// Copy a locally built binary into `scratch` and patchelf its interpreter to the pod's glibc loader.
/// A nix-built binary names the nix loader, absent on the pod, so `execve` fails with ENOENT (surfacing
/// in the harness's Python as a misleading `FileNotFoundError`). Both the build-from-ref path and
/// `--poot-bin` go through here (a `--poot-bin` that skipped it broke run-1781808494). Without
/// `patchelf` there is no binary to upload, so this refuses.
pub(super) fn patchelf_for_pod(src: &Path, scratch: &Scratch) -> Result<PathBuf> {
    if !src.exists() {
        bail!("poot runner not found: {}", src.display());
    }
    if !which("patchelf") {
        bail!(
            "patchelf not found: the runner would keep the nix loader and fail on the pod with rc 127 \
             (install patchelf, or enter the devshell that provides it)"
        );
    }
    let pod_bin = scratch.runner();
    std::fs::copy(src, &pod_bin)?;
    sh(
        std::process::Command::new("patchelf")
            .args(["--set-interpreter", "/lib64/ld-linux-x86-64.so.2"])
            .arg(&pod_bin),
        "patchelf",
    )?;
    Ok(pod_bin)
}

pub(super) fn which(name: &str) -> bool {
    std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("command -v {name}"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}
