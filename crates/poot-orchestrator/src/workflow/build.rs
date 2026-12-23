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
    let expected_full_sha = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(&build_repo),
        "git rev-parse HEAD (full)",
    )?
    .trim()
    .to_string();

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
    let embedded_sha = verify_runner_build_sha(&built, &expected_full_sha, worktree.is_none())?;
    log(format!("verified {RUNNER_BIN} build_sha: {embedded_sha}"));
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
    // Strip inherited build-identity env vars so git inside `runner_dir` is the sole source of truth and
    // a caller's exported `POOT_BUILD_SHA` or `POOT_CHECKOUT_ROOT` cannot disagree with a worktree ref build.
    let messages = sh(
        std::process::Command::new(cargo)
            .args(args)
            .env_remove("POOT_BUILD_SHA")
            .env_remove("POOT_CHECKOUT_ROOT")
            .current_dir(runner_dir),
        label,
    )?;
    runner_executable(&messages, &runner_dir.join("Cargo.toml"))
}

/// Typed refusal when a built runner binary's embedded `build_sha` fails verification.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(super) enum RunnerBuildShaError {
    #[error(
        "unexpected `{} --version` output from {}: {line:?}",
        RUNNER_BIN,
        bin.display()
    )]
    UnexpectedVersionOutput { bin: PathBuf, line: String },
    #[error(
        "{} reported malformed build_sha {embedded:?} (expected 40 lowercase hex digits)",
        bin.display()
    )]
    MalformedBuildSha { bin: PathBuf, embedded: String },
    #[error(
        "{} embedded stale build_sha {embedded:?}, expected commit {expected}",
        bin.display()
    )]
    StaleBuildSha {
        bin: PathBuf,
        embedded: String,
        expected: String,
    },
    #[error(
        "{} embedded dirty build_sha {embedded:?} for a clean ref checkout ({expected})",
        bin.display()
    )]
    DirtyBuildSha {
        bin: PathBuf,
        embedded: String,
        expected: String,
    },
    #[error(
        "cargo did not report a `{bin_name}` executable for {}",
        manifest.display()
    )]
    MissingCargoExecutable { bin_name: String, manifest: PathBuf },
}

/// Run `<bin> --version` and verify its embedded `build_sha` matches `expected_full_sha`.
/// Catches any stale cache hit (for example under `kache` or a shared target dir) before the binary is
/// uploaded to a pod. A clean worktree ref build (`allow_dirty = false`) also refuses `-dirty`.
pub(super) fn verify_runner_build_sha(
    bin: &Path,
    expected_full_sha: &str,
    allow_dirty: bool,
) -> Result<String> {
    let version = sh(
        std::process::Command::new(bin).arg("--version"),
        "poot-bench-runner --version",
    )?;
    let line = version.lines().next().unwrap_or("").trim();
    let embedded = line
        .strip_prefix(&format!("{RUNNER_BIN} "))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| RunnerBuildShaError::UnexpectedVersionOutput {
            bin: bin.to_path_buf(),
            line: line.to_string(),
        })?;
    let (commit, dirty) = match embedded.strip_suffix("-dirty") {
        Some(prefix) => (prefix, true),
        None => (embedded, false),
    };
    let is_hex40 = commit.len() == 40
        && commit
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    if !is_hex40 {
        return Err(RunnerBuildShaError::MalformedBuildSha {
            bin: bin.to_path_buf(),
            embedded: embedded.to_string(),
        }
        .into());
    }
    if commit != expected_full_sha {
        return Err(RunnerBuildShaError::StaleBuildSha {
            bin: bin.to_path_buf(),
            embedded: embedded.to_string(),
            expected: expected_full_sha.to_string(),
        }
        .into());
    }
    if dirty && !allow_dirty {
        return Err(RunnerBuildShaError::DirtyBuildSha {
            bin: bin.to_path_buf(),
            embedded: embedded.to_string(),
            expected: expected_full_sha.to_string(),
        }
        .into());
    }
    Ok(embedded.to_string())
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
    patchelf_named_for_pod(src, &scratch.runner())
}

/// Copy `src` to `dest_in_scratch` and patch its dynamic loader to `/lib64/ld-linux-x86-64.so.2`.
pub(super) fn patchelf_named_for_pod(src: &Path, dest_in_scratch: &Path) -> Result<PathBuf> {
    if !src.exists() {
        bail!("binary not found: {}", src.display());
    }
    if !which("patchelf") {
        bail!(
            "patchelf not found: the binary would keep the nix loader and fail on the pod with rc 127 \
             (install patchelf, or enter the devshell that provides it)"
        );
    }
    std::fs::copy(src, dest_in_scratch)?;
    sh(
        std::process::Command::new("patchelf")
            .args(["--set-interpreter", "/lib64/ld-linux-x86-64.so.2"])
            .arg(dest_in_scratch),
        "patchelf",
    )?;
    Ok(dest_in_scratch.to_path_buf())
}

/// Cross-build a workspace binary (`poot-serve` or `poot-orchestrator`) for Ubuntu 24.04 (`glibc 2.39`)
/// and patch its ELF interpreter for pod execution.
pub(super) fn build_workspace_pod_binary(
    pkg_name: &str,
    bin_name: &str,
    git_ref: &str,
    sha: &str,
    scratch: &Scratch,
) -> Result<PathBuf> {
    let repo = repo_root()?;
    let head = sh(
        std::process::Command::new("git")
            .args(["rev-parse", "--short", "HEAD"])
            .current_dir(&repo),
        "git rev-parse HEAD",
    )?
    .trim()
    .to_string();
    let worktree = if git_ref == "HEAD" || sha == head {
        None
    } else {
        let wt = scratch.path().join(format!("worktree-{bin_name}"));
        Some(Worktree::add(&repo, wt, sha)?)
    };
    let build_repo = worktree.as_ref().map_or(repo, |wt| wt.path.clone());
    let use_zig = has_zigbuild();
    let mut cmd = std::process::Command::new("cargo");
    cmd.args(runner_build_args(use_zig))
        .args(["-p", pkg_name, "--bin", bin_name])
        .env_remove("POOT_BUILD_SHA")
        .env_remove("POOT_CHECKOUT_ROOT")
        .current_dir(&build_repo);
    log(format!(
        "building {bin_name} (release, zigbuild={use_zig}) in {}...",
        build_repo.display()
    ));
    let messages = sh(&mut cmd, &format!("cargo build -p {pkg_name}"))?;
    let pkg_manifest = build_repo
        .join("crates")
        .join(pkg_name)
        .join("Cargo.toml")
        .canonicalize()
        .with_context(|| format!("resolve crates/{pkg_name}/Cargo.toml"))?;
    let mut executable = None;
    for message in messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
    {
        if message["reason"] != "compiler-artifact" || message["target"]["name"] != bin_name {
            continue;
        }
        let is_bin = message["target"]["kind"]
            .as_array()
            .is_some_and(|kinds| kinds.iter().any(|k| k == "bin"));
        let same_pkg = message["manifest_path"]
            .as_str()
            .and_then(|p| Path::new(p).canonicalize().ok())
            .is_some_and(|p| p == pkg_manifest);
        if let (true, true, Some(path)) = (is_bin, same_pkg, message["executable"].as_str()) {
            executable = Some(PathBuf::from(path));
        }
    }
    let built = executable.ok_or_else(|| RunnerBuildShaError::MissingCargoExecutable {
        bin_name: bin_name.to_string(),
        manifest: pkg_manifest,
    })?;
    patchelf_named_for_pod(&built, &scratch.path().join(bin_name))
}

pub(super) fn which(name: &str) -> bool {
    std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("command -v {name}"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}
