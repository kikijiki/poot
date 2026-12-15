//! [`KernelCache`]: the persistent, epoch-scoped on-disk cache of compiled kernels (card 211).
//!
//! The cache needs a stable root: `nix develop -c` assigns a fresh `TMPDIR` per invocation, so a cache under
//! `std::env::temp_dir()` was never reused across processes. A stable root would keep stale artifacts across
//! toolchain bumps and emitter edits, and a stale artifact silently runs the wrong kernel (a correctness bug), so
//! the toolchain/codegen epoch below is mandatory.
//!
//! What the cache holds is code a device runs, so it keeps it only in directories that are the running user's
//! alone, held open and worked through their handles ([`PrivateDir`]), and loads only an entry that nobody else
//! can have written. An external compiler is never given a path in them ([`WorkDir`]).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Write};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, SystemTime};

use poot_kernel_ir::Body;
use poot_runtime_common::{PrivateDir, PrivateDirError, PrivateFile};

use crate::{
    CodegenError, CodegenTarget, CompiledArtifact, EmitError, Toolchain, capability,
    codegen_source_hash,
};
use poot_target::{Backend, KernelCompiler};

/// The 128-bit content identity of one compiled kernel: a blake3 hash over the target (its whole `Debug`
/// form, so an AMD arch's wavefront width counts), the target's [`CodegenSupport`](crate::CodegenSupport) (what
/// shapes a body for it) and the body's `Debug` text. Two bodies with equal text for different targets are
/// different kernels, so they have different ids. The id names the cache entry and rides inside the
/// [`CompiledArtifact`] token, which is how a handle refuses an artifact compiled from another body.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KernelId([u8; 16]);

impl KernelId {
    /// The id of `body` compiled for `target`.
    pub(crate) fn of(body: &Body, target: CodegenTarget) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"poot-kernel-id-v2\0");
        hasher.update(format!("{target:?}\0{:?}\0", capability(target)).as_bytes());
        hasher.update(format!("{body:?}").as_bytes());
        Self::truncated(hasher.finalize())
    }

    fn truncated(hash: blake3::Hash) -> Self {
        Self(
            hash.as_bytes()[..16]
                .try_into()
                .expect("a blake3 hash is 32 bytes"),
        )
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Some(Self(bytes.try_into().ok()?))
    }
}

/// The id of an artifact an external compiler (the NPU's linker) names itself, as the 128 bits of its own
/// identity digest.
impl From<[u8; 16]> for KernelId {
    fn from(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }
}

impl std::fmt::Display for KernelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

impl std::fmt::Debug for KernelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KernelId({self})")
    }
}

/// Resolve which compiler binary [`compile`] would invoke for `target`, without running it. `"unset"` when the
/// target's toolchain is not configured: `compile` fails for it, so the epoch only needs a stable value.
fn resolve_tool(target: CodegenTarget, toolchain: &Toolchain) -> String {
    toolchain
        .binary(target)
        .map_or_else(|_| "unset".to_string(), str::to_owned)
}

/// The lines of a tool's `--version` report that describe the machine it runs on, not the build: an `llc` prints
/// the host's default target and CPU. Neither changes what it emits for SPIR-V or PTX, so they stay out of the
/// epoch, and a pod on another CPU does not start cold.
const HOST_LINES: [&str; 2] = ["Default target:", "Host CPU:"];

/// What `<tool> --version` reports about the build, or `"unknown"` if the tool cannot be run. Its first paragraph
/// without the [`HOST_LINES`], not its first line: a plain `llc` opens with `LLVM (http://llvm.org/):` and states
/// its version on the next line, and a clang states the commit it was built from after its version line. (An `llc`
/// follows its paragraph with the list of targets it was built with, which says nothing more about what it emits.)
/// The epoch needs a value when the tool cannot be run, and "unknown" becoming a real version later is a correct
/// epoch change. Memoized per tool string for the life of the process (a toolchain is not swapped under a running
/// process), so opening a [`KernelCache`] does not spawn the compiler each time.
fn tool_version(tool: &str) -> String {
    static VERSIONS: LazyLock<Mutex<HashMap<String, String>>> = LazyLock::new(Mutex::default);
    let mut versions = VERSIONS.lock().unwrap_or_else(|e| e.into_inner());
    versions
        .entry(tool.to_owned())
        .or_insert_with(|| query_tool_version(tool))
        .clone()
}

/// [`tool_version`] without the memo: the report's first paragraph less the [`HOST_LINES`], its lines trimmed and
/// joined onto one, so the `EPOCH` sidecar keeps a `name=value` line per field.
fn query_tool_version(tool: &str) -> String {
    Command::new(tool)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .skip_while(|line| line.is_empty())
                .take_while(|line| !line.is_empty())
                .filter(|line| !HOST_LINES.iter().any(|host| line.starts_with(host)))
                .collect::<Vec<_>>()
                .join("; ")
        })
        .filter(|version| !version.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// The canonical, newline-joined epoch string for `target` (card 211, "Cache key"). Separate from
/// [`epoch`] so the `EPOCH` sidecar file can hold the readable form.
fn epoch_canonical(target: CodegenTarget, toolchain: &Toolchain) -> String {
    let tool = resolve_tool(target, toolchain);
    epoch_text(target, toolchain, &tool, &tool_version(&tool))
}

/// [`epoch_canonical`] for a tool that reports `tool_version`.
fn epoch_text(
    target: CodegenTarget,
    toolchain: &Toolchain,
    tool: &str,
    tool_version: &str,
) -> String {
    let device_libs = toolchain.rocm_device_libs.as_deref().unwrap_or_default();
    let flags = target.llc_args().join(" ");
    let opt_line = match target.opt_args() {
        Some(opt_args) => {
            let opt_tool = toolchain.opt_binary();
            let opt_ver = self::tool_version(opt_tool);
            let opt_flags = opt_args.join(" ");
            format!("\nopt={opt_tool}\nopt_version={opt_ver}\nopt_flags={opt_flags}")
        }
        None => String::new(),
    };
    // v2: an entry is also named by the IR it emits, and the version report is the build's, not its first line
    // (POOT-1692). Entries of the old layout are never read; this tag records that the epoch text changed.
    format!(
        "poot-kernel-cache-v2\ncodegen_src={}\ntool={tool}\ntool_version={tool_version}\ndevice_libs={device_libs}\nflags={flags}{opt_line}",
        codegen_source_hash()
    )
}

/// The toolchain/codegen epoch for `target`: a 16-hex-digit fingerprint of the compiler binary and its
/// version report, linked device libs, codegen flags, and the source of `poot-codegen`, which runs the tool and
/// post-processes its output. Artifacts from a different epoch are never consulted (see `open_shared`). The
/// tools are the process environment's ([`Toolchain::from_env`]).
///
/// The epoch is the half of an entry's name that describes how the emitted IR is lowered. The other half is the
/// IR itself ([`KernelKey`]), which carries every input of emission, whichever crate it comes from.
pub fn epoch(target: CodegenTarget) -> String {
    epoch_with(target, &Toolchain::from_env())
}

/// [`epoch`] for the tools of `toolchain`.
fn epoch_with(target: CodegenTarget, toolchain: &Toolchain) -> String {
    format!(
        "{:016x}",
        poot_runtime_common::fnv1a_bytes(epoch_canonical(target, toolchain).as_bytes())
    )
}

/// How many epoch directories besides the current one a kind root keeps, newest first by [`epoch_recency`] (last use).
/// Every emitter edit and toolchain bump mints a directory, and parallel worktrees at different codegen
/// hashes each use their own, so the bound has to cover the lanes that run at once.
const RETAINED_EPOCHS: usize = 8;

/// An epoch directory is never removed while its `EPOCH` sidecar is younger than this, whatever its rank.
/// The sidecar's mtime is the epoch's last use: a cache hit or an adoption at open refreshes it (at most
/// once per [`SIDECAR_REFRESH_INTERVAL`]), so a long-running process keeps its epoch alive against another
/// process's prune, and only an epoch idle for this long is removable.
const EPOCH_MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// The sidecar is only rewritten when older than this, bounding the cost of tracking use to one `stat` per
/// hit and one write per hour per epoch.
const SIDECAR_REFRESH_INTERVAL: Duration = Duration::from_secs(60 * 60);

const EPOCH_SIDECAR: &str = "EPOCH";

/// The temporary of an entry being published ([`PrivateDir::publish`]) is only removed once it is this old.
/// An entry is written in seconds, so an older one belongs to a process that died.
const TEMPORARY_MIN_AGE: Duration = Duration::from_secs(60 * 60);

/// A regular entry (a compiled kernel, an AIE linked bundle or a register verdict) inside a surviving epoch
/// directory is removed once nothing has loaded or written it for this long. Edits outside `poot-codegen`
/// (`poot-kernel-ir`, `poot-tensor`, `poot-target`) change the emitted IR and add entries under the same
/// epoch while keeping the epoch's sidecar warm; aging individual entries bounds what an active epoch holds.
const ENTRY_MIN_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// How old an entry's modification time gets before a hit sets it to now, bounding last-use tracking to the
/// `fstat` the read already does and at most one `futimens` per hour per entry.
const ENTRY_REFRESH_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// The subdirectory beside an `<mcpu>` directory's kernel entries where register verdicts are kept
/// (`<mcpu>/register-verdicts/<compiler>/<lowering>`).
const REGISTER_VERDICTS_DIR: &str = "register-verdicts";

/// What one prune of a kind root did. Failures are counted and logged, never returned as errors: cleanup
/// is housekeeping and must not fail the compile that triggered it.
#[derive(Debug, Default, PartialEq, Eq)]
struct PruneReport {
    removed_epochs: usize,
    removed_entries: usize,
    removed_temporaries: usize,
    failures: usize,
}

/// Record that the open cache entry `file` was read as a hit, refreshing its modification time once the
/// recorded one is at least [`ENTRY_REFRESH_INTERVAL`] old. Shared by kernel entries and register verdicts.
pub fn record_entry_use(file: &File) -> io::Result<()> {
    refresh_modified(file, SystemTime::now(), ENTRY_REFRESH_INTERVAL)
}

fn refresh_modified(file: &File, now: SystemTime, interval: Duration) -> io::Result<()> {
    let modified = file.metadata()?.modified()?;
    if age(now, modified) >= interval {
        file.set_modified(now)?;
    }
    Ok(())
}

/// When epoch directory `dir` was last in use: the mtime of its `EPOCH` sidecar, which creation writes and
/// every cache hit refreshes ([`refresh_epoch_sidecar`]). `None` if it cannot be read, which the caller
/// treats as "keep".
fn epoch_recency(dir: &Path) -> Option<SystemTime> {
    std::fs::metadata(dir.join(EPOCH_SIDECAR))
        .ok()?
        .modified()
        .ok()
}

/// Mark `epoch` as in use: set its sidecar's mtime to now when it is older than
/// [`SIDECAR_REFRESH_INTERVAL`]. One write per interval per epoch. Best effort: a missing sidecar is nothing to
/// refresh, and a failure is logged (with `entries`, the cache's directory as named) and never fails the hit.
fn refresh_epoch_sidecar(epoch: &PrivateDir, entries: &Path) {
    let now = SystemTime::now();
    let refreshed = match epoch.open_file(EPOCH_SIDECAR) {
        Ok(PrivateFile::Open(sidecar)) => refresh_modified(&sidecar, now, SIDECAR_REFRESH_INTERVAL),
        Ok(PrivateFile::Absent) => Ok(()),
        Ok(PrivateFile::Refused(refused)) => Err(io::Error::other(refused)),
        Err(error) => Err(error),
    };
    if let Err(error) = refreshed {
        tracing::warn!(?entries, %error, "could not refresh a kernel cache epoch's last-use time");
    }
}

/// Record that `epoch` is in use as a cache opens over it: refresh its sidecar, or, where it has none to refresh,
/// write one holding the readable form of the epoch (`canonical`), so a mismatch can be diagnosed by hand.
fn adopt_epoch(epoch: &PrivateDir, entries: &Path, canonical: impl FnOnce() -> String) {
    if matches!(epoch.open_file(EPOCH_SIDECAR), Ok(PrivateFile::Open(_))) {
        refresh_epoch_sidecar(epoch, entries);
        return;
    }
    // Best effort: a failed write must not stop compilation.
    if let Err(error) = epoch.publish(EPOCH_SIDECAR, |file| file.write_all(canonical().as_bytes()))
    {
        tracing::warn!(?entries, %error, "could not write a kernel cache epoch's sidecar");
    }
}

fn age(now: SystemTime, modified: SystemTime) -> Duration {
    now.duration_since(modified).unwrap_or_default()
}

/// Bound the disk the held kind root `kind` (`<base>/<kind>`, `root` as named) holds: remove epoch directories
/// beyond the newest [`RETAINED_EPOCHS`] that are also older than [`EPOCH_MIN_AGE`], then unused entries
/// ([`ENTRY_MIN_AGE`]) and abandoned temporaries ([`TEMPORARY_MIN_AGE`]) inside the epoch directories that
/// remain. `current` is never removed as a whole epoch.
///
/// Only a real directory (not a symlink) directly under the root that carries a regular `EPOCH` sidecar
/// is an epoch; anything else under the root is left alone, and every walk and removal goes through the held
/// [`PrivateDir`] handles. A failed removal is counted and logged and the walk continues.
fn prune_kind_root(kind: &PrivateDir, root: &Path, current: &str, now: SystemTime) -> PruneReport {
    let mut report = PruneReport::default();
    let Ok(entries) = kind.entries() else {
        return report;
    };
    let mut surviving: Vec<String> = Vec::new();
    let mut epochs: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    for entry in entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
    {
        let dir = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name == current {
            surviving.push(name);
        } else if std::fs::symlink_metadata(dir.join(EPOCH_SIDECAR))
            .is_ok_and(|m| m.file_type().is_file())
            && let Some(recency) = epoch_recency(&dir)
        {
            epochs.push((recency, name, dir));
        }
    }
    // Newest first; the name breaks ties so the order is deterministic.
    epochs.sort_by(|a, b| b.cmp(a));

    let mut doomed = Vec::new();
    for (rank, (recency, name, dir)) in epochs.into_iter().enumerate() {
        if rank >= RETAINED_EPOCHS && age(now, recency) >= EPOCH_MIN_AGE {
            doomed.push(dir);
        } else {
            surviving.push(name);
        }
    }
    // Oldest first, so a failure part way leaves the newest directories in place.
    for dir in doomed.into_iter().rev() {
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => report.removed_epochs += 1,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(?root, epoch = ?dir.file_name(), %error, "could not remove an old kernel cache epoch");
                report.failures += 1;
            }
        }
    }
    for epoch_name in surviving {
        match kind.open_existing_dir(&epoch_name) {
            Ok(Some(epoch_dir)) => prune_epoch_dir(&epoch_dir, root, now, &mut report),
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(?root, epoch = epoch_name, %error, "could not open a kernel cache epoch directory to prune it");
                report.failures += 1;
            }
        }
    }
    report
}

/// Prune unused entries ([`ENTRY_MIN_AGE`]) and abandoned temporaries ([`TEMPORARY_MIN_AGE`]) from one
/// surviving epoch directory (`EPOCH` temporaries) and its `<mcpu>` directories (entries and their
/// `register-verdicts/<compiler>` subdirectories).
fn prune_epoch_dir(epoch_dir: &PrivateDir, root: &Path, now: SystemTime, report: &mut PruneReport) {
    prune_dir_files(
        epoch_dir,
        root,
        now,
        |_| false,
        |name| PrivateDir::temporary_for(name) == Some(EPOCH_SIDECAR),
        report,
    );
    let Ok(arch_dirs) = epoch_dir.entries() else {
        return;
    };
    for arch_entry in arch_dirs
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
    {
        let Some(arch_name) = arch_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let arch_dir = match epoch_dir.open_existing_dir(&arch_name) {
            Ok(Some(dir)) => dir,
            Ok(None) => continue,
            Err(error) => {
                tracing::warn!(?root, arch = arch_name, %error, "could not open a kernel cache target directory to prune it");
                report.failures += 1;
                continue;
            }
        };
        prune_dir_files(
            &arch_dir,
            root,
            now,
            is_cache_entry_name,
            |name| PrivateDir::temporary_for(name).is_some(),
            report,
        );
        prune_verdicts_in(&arch_dir, root, now, report);
    }
}

fn prune_verdicts_in(
    arch_dir: &PrivateDir,
    root: &Path,
    now: SystemTime,
    report: &mut PruneReport,
) {
    let verdicts_dir = match arch_dir.open_existing_dir(REGISTER_VERDICTS_DIR) {
        Ok(Some(dir)) => dir,
        Ok(None) | Err(PrivateDirError::NotADirectory(_)) => return,
        Err(error) => {
            tracing::warn!(?root, %error, "could not open register-verdicts cache directory to prune it");
            report.failures += 1;
            return;
        }
    };
    let Ok(compilers) = verdicts_dir.entries() else {
        return;
    };
    for compiler_entry in compilers
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
    {
        let Some(compiler_name) = compiler_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_verdict_compiler_dir_name(&compiler_name) {
            continue;
        }
        let compiler_dir = match verdicts_dir.open_existing_dir(&compiler_name) {
            Ok(Some(dir)) => dir,
            Ok(None) => continue,
            Err(error) => {
                tracing::warn!(?root, compiler = compiler_name, %error, "could not open register-verdicts compiler directory to prune it");
                report.failures += 1;
                continue;
            }
        };
        prune_dir_files(
            &compiler_dir,
            root,
            now,
            is_verdict_entry_name,
            |name| PrivateDir::temporary_for(name).is_some_and(is_verdict_entry_name),
            report,
        );
    }
}

/// Remove from `dir` the regular entry files (`is_entry`) unused for at least [`ENTRY_MIN_AGE`] and the
/// regular temporary files (`is_temporary`) untouched for at least [`TEMPORARY_MIN_AGE`].
/// Foreign regular files, symlinks and subdirectories are never touched.
fn prune_dir_files(
    dir: &PrivateDir,
    root: &Path,
    now: SystemTime,
    is_entry: fn(&str) -> bool,
    is_temporary: fn(&str) -> bool,
    report: &mut PruneReport,
) {
    let Ok(files) = dir.entries() else {
        return;
    };
    for file in files.flatten() {
        // `DirEntry::file_type` and `DirEntry::metadata` inspect the link itself and never follow a symlink.
        if !file.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let Some(name) = file.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let (min_age, is_temp) = if is_entry(&name) {
            (ENTRY_MIN_AGE, false)
        } else if is_temporary(&name) {
            (TEMPORARY_MIN_AGE, true)
        } else {
            continue;
        };
        let stale = file
            .metadata()
            .ok()
            .filter(std::fs::Metadata::is_file)
            .and_then(|m| m.modified().ok())
            .is_some_and(|modified| age(now, modified) >= min_age);
        if !stale {
            continue;
        }
        match dir.remove_file(&name) {
            Ok(()) if is_temp => report.removed_temporaries += 1,
            Ok(()) => report.removed_entries += 1,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(?root, name, %error, "could not remove a stale kernel cache file");
                report.failures += 1;
            }
        }
    }
}

/// Prune `root` once per process: `open_shared` runs for every executor, and one walk per process is
/// enough to bound growth across processes.
fn prune_kind_root_once(kind: &PrivateDir, root: &Path, current: &str) {
    static PRUNED: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Mutex::default);
    let first = PRUNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(root.to_path_buf());
    if first {
        let report = prune_kind_root(kind, root, current, SystemTime::now());
        if report != PruneReport::default() {
            tracing::info!(?root, ?report, "pruned the kernel cache");
        }
    }
}

/// What the environment says about where the shared kernel cache lives: the kill switch and the directories its
/// root is searched in. Built from the process environment ([`Self::from_env`]) or from any lookup function, so
/// a test presents an environment without mutating the process's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheEnv {
    /// `POOT_KERNEL_CACHE` is `0`, `off` or `false` (case-insensitive): the shared cache is disabled, without a
    /// rebuild.
    disabled: bool,
    /// `$POOT_KERNEL_CACHE_DIR`, used verbatim as the base directory.
    dir: Option<PathBuf>,
    /// `$XDG_CACHE_HOME`: the base is `<it>/poot/kernels`.
    xdg_cache_home: Option<PathBuf>,
    /// `$HOME`: the base is `<it>/.cache/poot/kernels`.
    home: Option<PathBuf>,
}

impl CacheEnv {
    /// The cache location the process environment describes.
    pub fn from_env() -> Self {
        Self::from_env_with(crate::environment::lookup)
    }

    /// The cache location `lookup` describes. An empty value counts as unset.
    pub fn from_env_with(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let path = |name: &str| lookup(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        Self {
            disabled: lookup("POOT_KERNEL_CACHE")
                .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false")),
            dir: path("POOT_KERNEL_CACHE_DIR"),
            xdg_cache_home: path("XDG_CACHE_HOME"),
            home: path("HOME"),
        }
    }

    /// Base directory for the shared cache (before the `<kind>/<epoch>/<mcpu>` split), independent of
    /// `target`. Order: the explicit directory verbatim, else `$XDG_CACHE_HOME/poot/kernels`, else
    /// `$HOME/.cache/poot/kernels`. `None` when none of them is set: a shared temp directory is not a place
    /// to keep executable kernels, so there is no further fallback.
    fn base_dir(&self) -> Option<PathBuf> {
        if let Some(dir) = &self.dir {
            return Some(dir.clone());
        }
        if let Some(xdg) = &self.xdg_cache_home {
            return Some(xdg.join("poot").join("kernels"));
        }
        self.home
            .as_ref()
            .map(|home| home.join(".cache").join("poot").join("kernels"))
    }

    /// Cached artifacts (`is_cache_entry_name`) already inside `$POOT_KERNEL_CACHE_DIR` when the cache is
    /// enabled and that directory is private (`0` when it does not exist yet); `None` when the cache is
    /// disabled, no explicit directory is named, or the named directory is not private
    /// ([`PrivateDir::open_existing`]).
    pub fn explicit_dir_entries(&self) -> Option<u64> {
        if self.disabled {
            return None;
        }
        let dir = self.dir.as_deref()?;
        match PrivateDir::open_existing(dir) {
            Ok(Some(base)) => Some(count_private_entries(&base)),
            Ok(None) => Some(0),
            Err(_) => None,
        }
    }
}

fn count_private_entries(dir: &PrivateDir) -> u64 {
    let Ok(entries) = dir.entries() else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if kind.is_file() && is_cache_entry_name(&name) {
            total += 1;
        } else if kind.is_dir()
            && let Ok(Some(child)) = dir.open_existing_dir(&name)
        {
            total += count_private_entries(&child);
        }
    }
    total
}

/// The directories an enabled cache works in, each held open and the user's alone ([`PrivateDir`]).
#[derive(Debug)]
struct CacheDirs {
    /// The entries' directory as it was named, for what is said of it. Nothing is read or written by it.
    path: PathBuf,
    /// Where the entries and their temporaries are.
    entries: PrivateDir,
    /// The epoch's directory in the shared layout, whose sidecar records its last use. A cache at an explicit
    /// directory has none.
    epoch: Option<PrivateDir>,
}

/// Open the persistent, epoch-scoped directories of a kernel artifact cache, creating what is absent, or `None`
/// when there is no safe place for them. `kind` names the caller's kernel family (e.g. `"rocm"`) so
/// backends sharing a base directory do not collide on the same epoch directory.
///
/// The entries are in `<base>/<kind>/<epoch>/<mcpu-or-target>`. The base and the three directories under it must
/// each be the user's alone as [`PrivateDir::open`] requires (created `0700`; else a real directory, owned by the
/// user, that no one else can use), and each is opened through the handle of the one above it. A directory that
/// is anything else is left as it is: the cache does not mend a directory others could write, whose contents
/// nobody judged. A plaintext `EPOCH` sidecar records the epoch and its last use. The first call per process for
/// a `<kind>` also prunes that root's old epochs and abandoned temporaries ([`RETAINED_EPOCHS`],
/// [`EPOCH_MIN_AGE`], [`TEMPORARY_MIN_AGE`]); a failed removal never fails the call.
///
/// `None` is a disabled cache, not a degraded one: `POOT_KERNEL_CACHE=0`/`off`/`false`, no base directory
/// in the environment, or a directory of the layout that cannot be created or is not the user's alone. The cause
/// is logged with `tracing::warn!`. Nothing is written anywhere else.
fn open_shared(
    kind: &str,
    target: CodegenTarget,
    toolchain: &Toolchain,
    env: &CacheEnv,
) -> Option<CacheDirs> {
    if env.disabled {
        return None;
    }
    let Some(base_dir) = env.base_dir() else {
        tracing::warn!(
            "no kernel cache directory (POOT_KERNEL_CACHE_DIR, XDG_CACHE_HOME, HOME all unset); the cache is disabled"
        );
        return None;
    };

    let epoch_hex = epoch_with(target, toolchain);
    let arch_component = match target {
        CodegenTarget::AmdGcn(arch) => arch.mcpu().to_string(),
        other => format!("{other:?}"),
    };
    let root = base_dir.join(kind);
    let path = root.join(&epoch_hex).join(&arch_component);

    let opened = PrivateDir::open(&base_dir).and_then(|base| {
        let kind_dir = base.open_dir(kind)?;
        let epoch = kind_dir.open_dir(&epoch_hex)?;
        let entries = epoch.open_dir(&arch_component)?;
        Ok((kind_dir, epoch, entries))
    });
    let (kind_dir, epoch, entries) = match opened {
        Ok(opened) => opened,
        Err(error) => {
            tracing::warn!(dir = ?path, %error, "kernel cache directory is unusable; the cache is disabled");
            return None;
        }
    };
    adopt_epoch(&epoch, &path, || epoch_canonical(target, toolchain));
    prune_kind_root_once(&kind_dir, &root, &epoch_hex);
    Some(CacheDirs {
        path,
        entries,
        epoch: Some(epoch),
    })
}

/// The per-target directory family under the shared base, so backends sharing a base directory do not
/// collide.
fn cache_kind(target: CodegenTarget) -> &'static str {
    match target {
        CodegenTarget::Nvptx => "ptx",
        CodegenTarget::SpirvVulkan => "spirv",
        CodegenTarget::AmdGcn(_) => "rocm",
        CodegenTarget::AieCore => "aie",
    }
}

/// Every cache entry starts with this magic, then the [`KernelId`] the entry was stored for, then the
/// [`entry_digest`], then the artifact.
const ENTRY_MAGIC: &[u8; 8] = b"POOTKC02";
const ENTRY_ID_LEN: usize = size_of::<KernelId>();
const ENTRY_DIGEST_LEN: usize = blake3::OUT_LEN;
const ENTRY_HEADER_LEN: usize = ENTRY_MAGIC.len() + ENTRY_ID_LEN + ENTRY_DIGEST_LEN;

/// The name of one cache entry: the codegen epoch, the kernel's content id and a digest of the LLVM IR the
/// kernel emits. The IR is what the toolchain is given, so two kernels share a key only if the same toolchain
/// would produce the same artifact from the same text, whichever code (this crate's, `poot-kernel-ir`'s,
/// `poot-tensor`'s, `poot-target`'s) made it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelKey {
    name: String,
    id: KernelId,
}

impl KernelKey {
    /// The key of an artifact an external compiler (the NPU's linker) builds and names itself: `name` is the
    /// entry's file name (`a<32-hex digest>.aie`) and `id` its identity. The epoch is not part of it, so
    /// every input to that compiler's output must be in `id`.
    pub fn artifact(name: String, id: KernelId) -> Self {
        debug_assert!(
            is_cache_entry_name(&name),
            "external kernel cache entry {name:?} is not a canonical entry name"
        );
        Self { name, id }
    }

    /// The entry's file name (`k<epoch>-<kernel id>-<ir digest>.<ext>`).
    pub fn as_str(&self) -> &str {
        &self.name
    }

    /// The content id half of the key: the id of the body the entry is for, on the cache's target.
    pub fn id(&self) -> KernelId {
        self.id
    }
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Whether `name` is a canonical entry file name [`KernelCache`] writes in `<mcpu>`: either a byte kernel
/// (`k<16-hex epoch>-<32-hex kernel id>-<32-hex IR digest>.<ext>`) or an AIE linked bundle
/// (`a<32-hex core+link digest>.aie`).
fn is_cache_entry_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix('k') {
        let Some((stem, ext)) = rest.rsplit_once('.') else {
            return false;
        };
        if !matches!(ext, "ptx" | "spv" | "o" | "hsaco") {
            return false;
        }
        let mut parts = stem.split('-');
        return matches!(
            (parts.next(), parts.next(), parts.next(), parts.next()),
            (Some(epoch), Some(id), Some(ir), None)
                if is_lower_hex(epoch, 16) && is_lower_hex(id, 32) && is_lower_hex(ir, 32)
        );
    }
    name.strip_prefix('a')
        .and_then(|rest| rest.strip_suffix(".aie"))
        .is_some_and(|digest| is_lower_hex(digest, 32))
}

/// Directory name under `register-verdicts/` for `compiler`'s verdicts (16 lowercase hex digits).
pub fn verdict_compiler_dir(compiler: KernelCompiler) -> String {
    let name = blake3::hash(format!("{compiler:?}").as_bytes()).to_hex()[..16].to_owned();
    debug_assert!(is_verdict_compiler_dir_name(&name));
    name
}

fn is_verdict_compiler_dir_name(name: &str) -> bool {
    is_lower_hex(name, 16)
}

/// Entry file name inside `register-verdicts/<compiler>/` for a probe `lowering` (64 lowercase hex digits).
pub fn verdict_entry_name(lowering: &str) -> String {
    let name = blake3::hash(lowering.as_bytes()).to_hex().to_string();
    debug_assert!(is_verdict_entry_name(&name));
    name
}

fn is_verdict_entry_name(name: &str) -> bool {
    is_lower_hex(name, blake3::OUT_LEN * 2)
}

/// The 128-bit blake3 digest of emitted LLVM IR, in hex: the half of an entry's name that says what emission
/// produced.
fn ir_digest(ir: &str) -> String {
    blake3::hash(ir.as_bytes()).to_hex()[..32].to_owned()
}

/// The one key function every backend's disk cache uses. Pure: it reads no environment and touches no disk,
/// so the epoch, target and IR it is given are exactly what scopes the entry.
fn kernel_entry_key(epoch: &str, target: CodegenTarget, id: KernelId, ir: &str) -> KernelKey {
    let name = format!("k{epoch}-{id}-{}.{}", ir_digest(ir), target.output_ext());
    debug_assert!(
        is_cache_entry_name(&name),
        "kernel cache key {name:?} is not a canonical entry name"
    );
    KernelKey { name, id }
}

/// blake3 over the key name, the key's id and the artifact bytes. Binding the name means an entry copied or
/// renamed to another key (say, out of an older epoch's directory) fails its check instead of being loaded.
fn entry_digest(key: &KernelKey, artifact: &[u8]) -> [u8; ENTRY_DIGEST_LEN] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(key.name.len() as u64).to_le_bytes());
    hasher.update(key.name.as_bytes());
    hasher.update(&key.id.0);
    hasher.update(artifact);
    *hasher.finalize().as_bytes()
}

/// A compiled artifact is longer than the caller's `max_artifact_bytes`. Raised before the bytes are
/// loaded into host memory, handed to a runtime or published to the cache; an external compiler's own
/// memory and time are outside what this limit bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("kernel artifact of {bytes} bytes exceeds the {limit}-byte limit")]
pub struct ArtifactTooLarge {
    /// The artifact's length, or the first length past the limit when the source was read bounded.
    pub bytes: u64,
    /// The byte limit the artifact was checked against.
    pub limit: u64,
}

impl ArtifactTooLarge {
    /// `Ok` when an artifact of `bytes` fits `limit`, else the refusal.
    fn check(bytes: u64, limit: NonZeroU64) -> Result<(), Self> {
        if bytes > limit.get() {
            return Err(Self {
                bytes,
                limit: limit.get(),
            });
        }
        Ok(())
    }
}

/// Read all of an open file of at most `limit` bytes. The length is checked from metadata first and the read
/// itself is bounded one byte past the limit, so a file that grows or lies about its size is still
/// refused without being held in memory.
fn read_bounded(file: &File, limit: u64) -> io::Result<Result<Vec<u8>, ArtifactTooLarge>> {
    let length = file.metadata()?.len();
    if length > limit {
        return Ok(Err(ArtifactTooLarge {
            bytes: length,
            limit,
        }));
    }
    let mut bytes = Vec::with_capacity(length as usize);
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Ok(Err(ArtifactTooLarge {
            bytes: bytes.len() as u64,
            limit,
        }));
    }
    Ok(Ok(bytes))
}

/// A cache entry's bytes and whether this call had to build them (a build, as opposed to a verified hit).
/// What an external compiler (the NPU's linker) reads back from [`KernelCache::load_or_build`]; a byte
/// kernel leaves this crate as a [`CompiledArtifact`], which carries the id of the body it was compiled from.
#[derive(Debug)]
pub struct CachedArtifact {
    /// The artifact bytes.
    pub bytes: Vec<u8>,
    /// `true` when this call ran the builder, `false` when a verified cache entry was served.
    pub built: bool,
}

/// One target's persistent kernel artifact cache, scoped by the codegen [`epoch`] both by directory (an
/// old epoch's directory is never consulted) and by key (an entry carries its epoch in its name and its
/// digest). An entry is also named by the LLVM IR its body emits, so code that emission runs in any crate
/// changes the key. Every entry is verified on read: a truncated, corrupted, misplaced or foreign-body file is a
/// miss, never a load. Shared by the wgpu and PTX backends; entries are content-addressed, so concurrent
/// processes writing the same key write the same bytes.
///
/// A cache may be disabled (`dir()` is `None`): it then keeps nothing, and every kernel is compiled. One whose
/// directory is removed while it is open keeps nothing from then on, and does not make the directory again.
///
/// The cache compiles with the tools its epoch names ([`Toolchain`]), never with another environment's.
#[derive(Debug, Clone)]
pub struct KernelCache {
    dirs: Option<Arc<CacheDirs>>,
    builds: Arc<AtomicU64>,
    epoch: String,
    target: CodegenTarget,
    toolchain: Toolchain,
}

impl KernelCache {
    /// The cache under the shared persistent root for `target` (see `open_shared`), or a disabled
    /// cache when that root cannot be a safe, private directory. The tools and the root come from the process
    /// environment ([`Toolchain::from_env`], [`CacheEnv::from_env`]).
    pub fn open(target: CodegenTarget) -> Self {
        Self::open_in(target, &Toolchain::from_env(), &CacheEnv::from_env())
    }

    /// [`Self::open`] for explicit `toolchain` and `env`: the epoch folds in `toolchain`'s tool for `target`
    /// and the root is searched where `env` says.
    pub fn open_in(target: CodegenTarget, toolchain: &Toolchain, env: &CacheEnv) -> Self {
        Self {
            dirs: open_shared(cache_kind(target), target, toolchain, env).map(Arc::new),
            builds: Arc::default(),
            epoch: epoch_with(target, toolchain),
            target,
            toolchain: toolchain.clone(),
        }
    }

    /// The cache whose entries are in the directory `dir` instead of the shared layout, keyed by `target`'s
    /// epoch. `dir` must be the user's alone as [`PrivateDir::open`] requires, else the cache is disabled.
    pub fn at(dir: impl Into<PathBuf>, target: CodegenTarget) -> Self {
        Self::with_epoch(dir.into(), epoch(target), target)
    }

    fn with_epoch(path: PathBuf, epoch: String, target: CodegenTarget) -> Self {
        let dirs = match PrivateDir::open(&path) {
            Ok(entries) => Some(Arc::new(CacheDirs {
                path,
                entries,
                epoch: None,
            })),
            Err(error) => {
                tracing::warn!(dir = ?path, %error, "kernel cache directory is unusable; the cache is disabled");
                None
            }
        };
        Self {
            dirs,
            builds: Arc::default(),
            epoch,
            target,
            toolchain: Toolchain::from_env(),
        }
    }

    /// The path the cache's entries were opened at, which names them in what is said of the cache; `None` when it
    /// is disabled (it keeps nothing, and still compiles). The cache itself works through the directory it holds.
    pub fn dir(&self) -> Option<&Path> {
        self.dirs.as_ref().map(|dirs| dirs.path.as_path())
    }

    /// Artifacts this cache (and its clones) built by running the compiler rather than serving a cache hit.
    pub fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    /// The directory beside the entries where the planner's register verdicts are kept, as private as the
    /// entries are, and pruned alongside them. `None` on a disabled cache, and where it cannot be had (logged).
    pub fn register_verdicts(&self) -> Option<PrivateDir> {
        let dirs = self.dirs.as_ref()?;
        dirs.entries
            .open_dir(REGISTER_VERDICTS_DIR)
            .inspect_err(|error| {
                tracing::warn!(
                    dir = ?dirs.path,
                    name = REGISTER_VERDICTS_DIR,
                    %error,
                    "kernel cache register-verdicts directory is unusable"
                );
            })
            .ok()
    }

    /// The content id of `body` on this cache's target: what a loaded kernel is checked against, and what
    /// names it inside one process. It does not change with the code that emits the body.
    pub fn kernel_id(&self, body: &Body) -> KernelId {
        KernelId::of(body, self.target)
    }

    /// The entry key for `body` under this cache's epoch and target: the epoch, the body's id and the digest of
    /// the LLVM IR the body emits now. Emission is pure Rust, so asking for a key runs no tool.
    pub fn key(&self, body: &Body) -> Result<KernelKey, EmitError> {
        let ir = crate::emit_llvm_ir(body, self.target)?;
        Ok(self.entry_key(body, &ir))
    }

    /// The key of the entry for `body`, which emitted `ir`.
    fn entry_key(&self, body: &Body, ir: &str) -> KernelKey {
        kernel_entry_key(&self.epoch, self.target, self.kernel_id(body), ir)
    }

    /// The verified artifact for `key`, or `None` on a miss (and always on a disabled cache). An entry is read
    /// only if nobody but the user can have written it ([`PrivateDir::open_file`]). One that is not, or that
    /// fails the magic, id or digest check, is a miss (logged), so the caller rebuilds and
    /// [`store`](Self::store) replaces it. The id recorded in the entry must be the id `key` names: an
    /// entry written for another body is never served as this one. An entry whose artifact is longer than
    /// `max_artifact_bytes` is [`ArtifactTooLarge`], never read whole: a rebuild would produce the same
    /// oversize artifact, so it is not a miss either.
    pub(crate) fn load(
        &self,
        key: &KernelKey,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<Option<Vec<u8>>, ArtifactTooLarge> {
        let Some(dirs) = &self.dirs else {
            return Ok(None);
        };
        let path = dirs.path.join(key.as_str());
        let unreadable = |error: io::Error| {
            tracing::warn!(?path, %error, "kernel cache entry unreadable; treating as a miss");
        };
        let file = match dirs.entries.open_file(key.as_str()) {
            Ok(PrivateFile::Open(file)) => file,
            Ok(PrivateFile::Absent) => return Ok(None),
            Ok(PrivateFile::Refused(refused)) => {
                tracing::warn!(?path, %refused, "not loading a kernel cache entry; rebuilding");
                return Ok(None);
            }
            Err(error) => {
                unreadable(error);
                return Ok(None);
            }
        };
        let entry_limit = max_artifact_bytes
            .get()
            .saturating_add(ENTRY_HEADER_LEN as u64);
        let mut bytes = match read_bounded(&file, entry_limit) {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(oversize)) => {
                return Err(ArtifactTooLarge {
                    bytes: oversize.bytes.saturating_sub(ENTRY_HEADER_LEN as u64),
                    limit: max_artifact_bytes.get(),
                });
            }
            Err(error) => {
                unreadable(error);
                return Ok(None);
            }
        };
        if bytes.len() < ENTRY_HEADER_LEN || !bytes.starts_with(ENTRY_MAGIC) {
            tracing::warn!(?path, "kernel cache entry has no valid header; rebuilding");
            return Ok(None);
        }
        let id_end = ENTRY_MAGIC.len() + ENTRY_ID_LEN;
        if KernelId::from_bytes(&bytes[ENTRY_MAGIC.len()..id_end]) != Some(key.id) {
            tracing::warn!(
                ?path,
                "kernel cache entry was stored for another kernel; rebuilding"
            );
            return Ok(None);
        }
        if bytes[id_end..ENTRY_HEADER_LEN] != entry_digest(key, &bytes[ENTRY_HEADER_LEN..]) {
            tracing::warn!(
                ?path,
                "kernel cache entry failed its digest check; rebuilding"
            );
            return Ok(None);
        }
        bytes.drain(..ENTRY_HEADER_LEN);
        if let Err(error) = record_entry_use(&file) {
            tracing::warn!(?path, %error, "could not refresh a kernel cache entry's last-use time");
        }
        if let Some(epoch) = &dirs.epoch {
            refresh_epoch_sidecar(epoch, &dirs.path);
        }
        Ok(Some(bytes))
    }

    /// Publish `artifact` under `key` as a file of the user's alone, whole or not at all
    /// ([`PrivateDir::publish`]), so a concurrent reader never sees a partial one. A disabled cache publishes
    /// nothing, and so does one whose directory was removed after it was opened (logged).
    pub(crate) fn store(&self, key: &KernelKey, artifact: &[u8]) -> io::Result<()> {
        let Some(dirs) = &self.dirs else {
            return Ok(());
        };
        let published = dirs.entries.publish(key.as_str(), |file| {
            file.write_all(ENTRY_MAGIC)?;
            file.write_all(&key.id.0)?;
            file.write_all(&entry_digest(key, artifact))?;
            file.write_all(artifact)
        });
        match published {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                tracing::warn!(dir = ?dirs.path, %error, "the kernel cache directory is gone; keeping nothing");
                Ok(())
            }
            published => published,
        }
    }

    /// Lower `ir` to bytes with this cache's tools, without touching the cache: the tools work in a [`WorkDir`],
    /// removed before returning. The artifact is read under `max_artifact_bytes`: a longer one is
    /// [`ArtifactTooLarge`] and is never held in memory.
    fn compile_ir(
        &self,
        ir: &str,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<Vec<u8>, CodegenError> {
        let work = WorkDir::new()?;
        let scratch = work.path().join("out");
        crate::lower(ir, self.target, &scratch, &self.toolchain)?;
        read_bounded(&File::open(&scratch)?, max_artifact_bytes.get())?.map_err(CodegenError::from)
    }

    /// The artifact for `key`: a verified hit, else `build`'s output, stored before it is returned. A hit
    /// or a build longer than `max_artifact_bytes` is [`ArtifactTooLarge`] and nothing is published.
    pub fn load_or_build<E: From<std::io::Error> + From<ArtifactTooLarge>>(
        &self,
        key: &KernelKey,
        max_artifact_bytes: NonZeroU64,
        build: impl FnOnce() -> Result<Vec<u8>, E>,
    ) -> Result<CachedArtifact, E> {
        if let Some(bytes) = self.load(key, max_artifact_bytes)? {
            return Ok(CachedArtifact {
                bytes,
                built: false,
            });
        }
        let bytes = build()?;
        ArtifactTooLarge::check(bytes.len() as u64, max_artifact_bytes)?;
        self.store(key, &bytes)?;
        self.builds.fetch_add(1, Ordering::Relaxed);
        Ok(CachedArtifact { bytes, built: true })
    }

    /// The compiled kernel for `body`: a verified hit, else an `llc` compile, stored before it is
    /// returned, all under `max_artifact_bytes`. The result is the only thing [`kernel_handle`] accepts,
    /// and it carries the id of `body` on this cache's target.
    ///
    /// [`kernel_handle`]: crate::kernel_handle
    pub fn load_or_compile(
        &self,
        body: &Body,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<CompiledArtifact, CodegenError> {
        let target = Backend::try_from(self.target)?;
        // The IR is emitted before the lookup: it is what the entry is named by, and what a miss compiles.
        let ir = crate::emit_llvm_ir(body, self.target).map_err(CodegenError::Emit)?;
        let key = self.entry_key(body, &ir);
        let artifact = self.load_or_build(&key, max_artifact_bytes, || {
            self.compile_ir(&ir, max_artifact_bytes)
        })?;
        Ok(CompiledArtifact::new(
            key.id,
            target,
            artifact.bytes,
            artifact.built,
        ))
    }
}

/// A working directory for one build, removed when dropped: a new directory under the system's temporary
/// directory that only this user can enter. An external compiler is given its files here and never in a cache's
/// directory, since it is given a path, and what is at a cache's path need not be the directory the cache holds.
/// The temporary directory is trusted not to let another user rename what is in it, as a sticky `/tmp` does not.
pub struct WorkDir(PathBuf);

impl WorkDir {
    /// A new, empty working directory. A name already taken, as by a killed process that had this one's id, is
    /// passed over.
    pub fn new() -> io::Result<Self> {
        use std::os::unix::fs::DirBuilderExt;
        static NONCE: AtomicU64 = AtomicU64::new(0);
        loop {
            let nonce = NONCE.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("poot-scratch-{}-{nonce}", std::process::id()));
            // `create` fails on an existing path, symlink included, so the directory is ours.
            match std::fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// The directory.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AmdArch;
    use std::sync::Mutex;

    // Only the one test that points `TMPDIR` at a directory it can inspect mutates the process environment;
    // nextest isolates tests per process, and the lock guards against `cargo test`, which runs them as threads
    // in one process. Every other test presents its environment as values.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// The cache location of an environment that sets exactly `vars`.
    fn cache_env(vars: &[(&str, &Path)]) -> CacheEnv {
        CacheEnv::from_env_with(|name| {
            vars.iter()
                .find(|(var, _)| *var == name)
                .map(|(_, value)| value.to_str().expect("a unicode path").to_string())
        })
    }

    /// The cache location of an environment whose explicit cache directory is `dir`.
    fn cache_dir_env(dir: &Path) -> CacheEnv {
        cache_env(&[("POOT_KERNEL_CACHE_DIR", dir)])
    }

    /// The tools of an environment that sets exactly `vars`.
    fn toolchain_of(vars: &[(&str, &str)]) -> Toolchain {
        Toolchain::from_env_with(|name| {
            vars.iter()
                .find(|(var, _)| *var == name)
                .map(|(_, value)| (*value).to_string())
        })
    }

    /// The tools of an environment that sets none of them.
    fn bare_toolchain() -> Toolchain {
        toolchain_of(&[])
    }

    /// [`KernelCache::open_in`] with no tool configured and the cache under `dir`.
    fn open_under(dir: &Path, target: CodegenTarget) -> KernelCache {
        KernelCache::open_in(target, &bare_toolchain(), &cache_dir_env(dir))
    }

    fn unique_tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "poot-codegen-cache-test-{name}-{}",
            std::process::id()
        ))
    }

    #[test]
    fn cache_root_prefers_poot_kernel_cache_dir() {
        let want = unique_tmp("prefers-explicit-dir");
        let _ = std::fs::remove_dir_all(&want);
        let xdg = unique_tmp("prefers-explicit-dir-xdg");
        let env = cache_env(&[
            ("POOT_KERNEL_CACHE_DIR", &want),
            ("XDG_CACHE_HOME", &xdg),
            ("HOME", &xdg),
        ]);

        let dir = open_shared(
            "rocm",
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            &bare_toolchain(),
            &env,
        )
        .expect("an explicit, creatable directory is a cache root")
        .path;
        assert!(
            dir.starts_with(&want),
            "POOT_KERNEL_CACHE_DIR must take priority over XDG/HOME: got {dir:?}, want under {want:?}"
        );
        assert!(dir.exists(), "the cache creates the directory it holds");

        let _ = std::fs::remove_dir_all(&want);
    }

    #[test]
    fn cache_root_honors_xdg_cache_home() {
        let want = unique_tmp("xdg-cache-home");
        let _ = std::fs::remove_dir_all(&want);
        let env = cache_env(&[("XDG_CACHE_HOME", &want), ("HOME", &want)]);

        let dir = open_shared(
            "rocm",
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            &bare_toolchain(),
            &env,
        )
        .expect("a creatable XDG cache home is a cache root")
        .path;
        assert!(
            dir.starts_with(want.join("poot").join("kernels")),
            "must root under $XDG_CACHE_HOME/poot/kernels when POOT_KERNEL_CACHE_DIR is unset: {dir:?}"
        );

        let _ = std::fs::remove_dir_all(&want);
    }

    /// SC-004: a cache directory that cannot be created disables the cache; it does not move it to a shared
    /// temp directory. The kernel still compiles, in a private scratch directory that is gone afterwards, so
    /// nothing is left under `temp_dir()`. Mutation: fall back to `temp_dir()/poot-<kind>` when the
    /// directory cannot be created; the cache reports enabled and a directory is left under the temp dir.
    #[test]
    fn an_unwritable_cache_dir_disables_the_cache_and_still_compiles() {
        // A path under a regular file always fails `create_dir_all` with ENOTDIR, without needing root
        // or chmod.
        let blocker = unique_tmp("unwritable-blocker-file");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let impossible = blocker.join("sub").join("dir");

        let (left, (dir, compiled)) = in_temp_dir("unwritable", || {
            let cache = open_under(&impossible, CodegenTarget::Nvptx);
            let compiled = cache.load_or_compile(&sample_body("unwritable_cache"), ROOMY);
            (cache.dir().map(Path::to_path_buf), compiled)
        });
        let _ = std::fs::remove_file(&blocker);

        assert_eq!(dir, None, "an unwritable root disables the cache");
        let compiled = compiled.expect("a disabled cache still compiles");
        assert!(compiled.built() && !compiled.is_empty());
        assert!(
            left.is_empty(),
            "nothing may be left under the temp dir: {left:?}"
        );
    }

    /// With no cache location in the environment at all the cache is disabled, not placed in `temp_dir()`.
    #[test]
    fn no_cache_location_in_the_environment_disables_the_cache() {
        let opened = open_shared(
            "rocm",
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            &bare_toolchain(),
            &CacheEnv::from_env_with(|_| None),
        );
        assert!(opened.is_none(), "{opened:?}");
    }

    /// Every directory the cache creates is the user's alone, the missing parents of the base included, and a
    /// directory of the layout that is a symlink is refused. Mutation: open the kind directory by following the
    /// link; the cache opens through it.
    #[test]
    fn cache_directories_are_private_and_never_symlinks() {
        let root = unique_tmp("private-dirs");
        let _ = std::fs::remove_dir_all(&root);
        let base = root.join("parent").join("base");
        let cache = open_under(&base, CodegenTarget::Nvptx);
        for private in layout(&cache).iter().chain([&root.join("parent"), &root]) {
            assert_eq!(mode_of(private), 0o700, "{private:?}");
        }
        assert_eq!(
            mode_of(&layout(&cache)[1].join(EPOCH_SIDECAR)),
            0o600,
            "the sidecar"
        );

        let elsewhere = root.join("elsewhere");
        private_dirs(&elsewhere);
        std::os::unix::fs::symlink(&elsewhere, base.join("spirv")).unwrap();
        assert_eq!(
            open_under(&base, CodegenTarget::SpirvVulkan).dir(),
            None,
            "a symlinked kind directory is not the user's own"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Create `path` and its missing parents as the cache would, each the user's alone, whatever the umask.
    fn private_dirs(path: &Path) {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
            .unwrap();
    }

    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o7777
    }

    /// The directories of the shared layout under which `cache` keeps its entries: the entries' own, the epoch's,
    /// the kind's and the base directory the environment names.
    fn layout(cache: &KernelCache) -> [PathBuf; 4] {
        let mut above = cache.dir().expect("an enabled cache").ancestors();
        std::array::from_fn(|_| above.next().unwrap().to_path_buf())
    }

    /// What comes to be at a cache's path after it was opened is not read, whichever directory of the layout was
    /// swapped: the cache reads and writes the directories it judged. The other tree is as private as the cache's
    /// own, and its entry is a good one for the key, so nothing but the swap tells them apart.
    #[test]
    fn a_directory_swapped_in_after_the_open_is_neither_read_nor_written() {
        for level in 0..4 {
            let root = unique_tmp(&format!("swapped-{level}"));
            let _ = std::fs::remove_dir_all(&root);
            let cache = open_under(&root.join("base"), CodegenTarget::Nvptx);
            let key = cache.key(&sample_body("swapped")).unwrap();
            let dir = cache.dir().unwrap().to_path_buf();
            let swapped = layout(&cache)[level].clone();

            std::fs::rename(&swapped, root.join("moved")).unwrap();
            let other = KernelCache::with_epoch(dir, cache.epoch.clone(), CodegenTarget::Nvptx);
            other.store(&key, b"planted").unwrap();

            assert_eq!(load(&cache, &key), None, "{swapped:?} was swapped");
            cache.store(&key, b"own").unwrap();
            assert_eq!(load(&cache, &key).as_deref(), Some(&b"own"[..]));
            assert_eq!(
                load(&other, &key).as_deref(),
                Some(&b"planted"[..]),
                "{swapped:?}: a publish must not reach the directory that took the path"
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// An entry is loaded only if nobody but the user can have written it: one the group or others can write and a
    /// symlink to a good one are misses, however good their bytes are, and the rebuild replaces them with a file
    /// of the user's alone.
    #[test]
    fn an_entry_others_could_have_written_is_not_loaded() {
        let root = unique_tmp("entry-writable");
        let _ = std::fs::remove_dir_all(&root);
        let cache = open_under(&root.join("base"), CodegenTarget::Nvptx);
        let key = cache.key(&sample_body("entry_writable")).unwrap();
        let path = cache.dir().unwrap().join(key.as_str());
        cache.store(&key, b"cached").unwrap();
        let published = mode_of(&path);

        for writable in [0o620, 0o602] {
            set_mode(&path, writable);
            assert_eq!(load(&cache, &key), None, "mode {writable:o}");
        }
        assert_eq!(published, 0o600, "an entry is the user's alone");
        set_mode(&path, 0o600);
        assert_eq!(load(&cache, &key).as_deref(), Some(&b"cached"[..]));

        let elsewhere = root.join("elsewhere");
        std::fs::rename(&path, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &path).unwrap();
        assert_eq!(load(&cache, &key), None, "a symlink to a good entry");

        let rebuilt = cache
            .load_or_build(&key, ROOMY, || Ok::<_, CodegenError>(b"rebuilt".to_vec()))
            .unwrap();
        assert!(rebuilt.built);
        assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
        assert_eq!(mode_of(&path), 0o600);
        assert_eq!(load(&cache, &key).as_deref(), Some(&b"rebuilt"[..]));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A directory of the layout that others could use, the base the environment names included, disables the
    /// cache: what was put in it while it was shared is not loaded, and it is left as it was found.
    #[test]
    fn a_shared_directory_is_refused_with_what_was_put_in_it() {
        for level in 0..4 {
            let root = unique_tmp(&format!("shared-{level}"));
            let _ = std::fs::remove_dir_all(&root);
            let base = root.join("base");
            let cache = open_under(&base, CodegenTarget::Nvptx);
            let key = cache.key(&sample_body("shared")).unwrap();
            cache.store(&key, b"planted").unwrap();
            let shared = layout(&cache)[level].clone();
            for mode in [0o777, 0o770, 0o755] {
                set_mode(&shared, mode);
                let again = open_under(&base, CodegenTarget::Nvptx);
                assert_eq!(load(&again, &key), None, "{shared:?} at mode {mode:o}");
                assert_eq!(again.dir(), None, "{shared:?} at mode {mode:o}");
                assert_eq!(mode_of(&shared), mode, "{shared:?} is left as it was");
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// A base directory that is a symlink is refused, wherever it leads.
    #[test]
    fn a_base_directory_that_is_a_symlink_is_refused() {
        let root = unique_tmp("base-link");
        let _ = std::fs::remove_dir_all(&root);
        let cache = open_under(&root.join("base"), CodegenTarget::Nvptx);
        assert!(cache.dir().is_some());
        std::os::unix::fs::symlink(root.join("base"), root.join("link")).unwrap();

        let linked = open_under(&root.join("link"), CodegenTarget::Nvptx);

        assert_eq!(linked.dir(), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A cache whose directory was removed after it was opened still compiles, and keeps nothing: it makes no
    /// directory again, whose permissions would be the umask's and which nobody would have judged.
    #[test]
    fn a_removed_directory_is_not_made_again() {
        for level in 0..4 {
            let root = unique_tmp(&format!("removed-{level}"));
            let _ = std::fs::remove_dir_all(&root);
            let llc = scripted_llc(&root.join("tools"), "22.1.5");
            let toolchain = toolchain_of(&[("POOT_LLC", llc.to_str().unwrap())]);
            let env = cache_dir_env(&root.join("base"));
            let cache = KernelCache::open_in(CodegenTarget::Nvptx, &toolchain, &env);
            let removed = layout(&cache)[level].clone();
            std::fs::remove_dir_all(&removed).unwrap();

            let body = sample_body("removed");
            for _ in 0..2 {
                let compiled = cache
                    .load_or_compile(&body, ROOMY)
                    .expect("a cache without its directory still compiles");
                assert!(compiled.built(), "nothing is kept");
                assert!(!removed.exists(), "{removed:?} was made again");
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn the_kill_switch_disables_the_cache() {
        let base = unique_tmp("kill-switch");
        for value in ["0", "off", "FALSE"] {
            let env = CacheEnv::from_env_with(|name| match name {
                "POOT_KERNEL_CACHE" => Some(value.to_string()),
                "POOT_KERNEL_CACHE_DIR" => Some(base.to_str().unwrap().to_string()),
                _ => None,
            });
            assert!(
                open_shared(
                    "rocm",
                    CodegenTarget::AmdGcn(AmdArch::gfx1151()),
                    &bare_toolchain(),
                    &env
                )
                .is_none(),
                "POOT_KERNEL_CACHE={value}"
            );
            assert!(
                KernelCache::open_in(CodegenTarget::SpirvVulkan, &bare_toolchain(), &env)
                    .dir()
                    .is_none(),
                "POOT_KERNEL_CACHE={value}"
            );
        }
        assert!(
            !base.exists(),
            "a disabled cache creates nothing under its configured directory"
        );
    }

    #[test]
    fn epoch_changes_when_amd_clang_path_changes() {
        let target = CodegenTarget::AmdGcn(AmdArch::gfx1151());

        let epoch_a = epoch_with(
            target,
            &toolchain_of(&[("POOT_AMD_CLANG", "/nix/store/aaaa-clang/bin/clang")]),
        );
        let epoch_b = epoch_with(
            target,
            &toolchain_of(&[("POOT_AMD_CLANG", "/nix/store/bbbb-clang/bin/clang")]),
        );

        assert_ne!(
            epoch_a, epoch_b,
            "a toolchain path change (e.g. a flake bump) must change the epoch"
        );
    }

    #[test]
    fn epoch_changes_when_device_libs_change() {
        let target = CodegenTarget::AmdGcn(AmdArch::gfx1151());

        let epoch_unset = epoch_with(target, &bare_toolchain());
        let epoch_set = epoch_with(
            target,
            &toolchain_of(&[("POOT_ROCM_DEVICE_LIBS", "/nix/store/xxxx/amdgcn/bitcode")]),
        );

        assert_ne!(
            epoch_unset, epoch_set,
            "a device-libs path change must change the epoch"
        );
    }

    #[test]
    fn epoch_changes_when_llc_args_change() {
        // `llc_args()` for AmdGcn embeds `-mcpu=<mcpu>`, so two archs differ in the folded-in flags.
        let toolchain = bare_toolchain();
        let epoch_1151 = epoch_with(CodegenTarget::AmdGcn(AmdArch::gfx1151()), &toolchain);
        let epoch_1100 = epoch_with(
            CodegenTarget::AmdGcn(AmdArch::new("gfx1100", 32)),
            &toolchain,
        );

        assert_ne!(
            epoch_1151, epoch_1100,
            "a codegen-flag change (here, -mcpu) must change the epoch"
        );
    }

    /// A `llc` that reports `version` and "lowers" IR by copying it, so the artifact it publishes is the text it
    /// was given. It opens its report as the real one does (`LLVM (http://llvm.org/):`) and states the version
    /// on the next line. Returns its path; `version` is rewritten by [`set_llc_version`].
    fn scripted_llc(dir: &Path, version: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir).unwrap();
        let llc = dir.join("llc");
        std::fs::write(
            &llc,
            "#!/bin/sh\n\
             if [ \"$1\" = --version ]; then cat \"$0.version\"; exit 0; fi\n\
             # the arguments end in `<ir> -o <out>`\n\
             for arg do ll=$p2; p2=$p1; p1=$arg; out=$arg; done\n\
             cp \"$ll\" \"$out\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&llc, std::fs::Permissions::from_mode(0o755)).unwrap();
        set_llc_version(&llc, version);
        // Place a pass-through `opt` sibling beside the scripted `llc` so `Toolchain` discovers it and hands
        // `scripted_llc` the emitted IR unchanged during cache unit tests.
        let opt = dir.join("opt");
        std::fs::write(
            &opt,
            "#!/bin/sh\n\
             if [ \"$1\" = --version ]; then cat \"$(dirname \"$0\")/llc.version\"; exit 0; fi\n\
             for arg do ll=$p2; p2=$p1; p1=$arg; out=$arg; done\n\
             cp \"$ll\" \"$out\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&opt, std::fs::Permissions::from_mode(0o755)).unwrap();
        llc
    }

    fn set_llc_version(llc: &Path, version: &str) {
        set_llc_report(llc, version, "znver5");
    }

    /// The report of an `llc` of `version` on a machine whose CPU is `host_cpu`.
    fn set_llc_report(llc: &Path, version: &str, host_cpu: &str) {
        let mut report = llc.as_os_str().to_owned();
        report.push(".version");
        std::fs::write(
            report,
            format!(
                "LLVM (http://llvm.org/):\n  LLVM version {version}\n  Optimized build.\n  Default target: x86_64-unknown-linux-gnu\n  Host CPU: {host_cpu}\n\n  Registered Targets:\n    nvptx - NVIDIA PTX 32-bit\n"
            ),
        )
        .unwrap();
    }

    /// An LLVM upgrade changes the epoch (POOT-1692 F2). A plain `llc` opens its report with
    /// `LLVM (http://llvm.org/):`, so the first line says nothing about the version and an upgrade kept the epoch.
    /// The tool string is the same before and after, as it is when the devshell's `llc` on `PATH` is upgraded.
    /// Mutation: take the first line of the report in `query_tool_version`; both reports read
    /// `LLVM (http://llvm.org/):` and this goes red.
    #[test]
    fn an_llvm_upgrade_changes_the_epoch() {
        let dir = unique_tmp("llvm-upgrade");
        let _ = std::fs::remove_dir_all(&dir);
        let llc = scripted_llc(&dir, "22.1.5");
        let tool = llc.to_str().unwrap();
        let toolchain = toolchain_of(&[("POOT_LLC", tool)]);

        for target in TARGETS {
            set_llc_version(&llc, "22.1.5");
            let before = query_tool_version(tool);
            set_llc_version(&llc, "23.0.0");
            let after = query_tool_version(tool);

            assert!(before.contains("22.1.5"), "{before}");
            assert!(after.contains("23.0.0"), "{after}");
            let epoch_of = |version: &str| {
                poot_runtime_common::fnv1a_bytes(
                    epoch_text(target, &toolchain, tool, version).as_bytes(),
                )
            };
            assert_ne!(
                epoch_of(&before),
                epoch_of(&after),
                "{target:?}: the same tool at another LLVM version must be another epoch"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same `llc` build on another CPU is the same epoch: the host's default target and CPU do not change what it
    /// emits, and a pod on another CPU would otherwise start cold. The version still counts.
    /// Mutation: leave the `HOST_LINES` filter out of `query_tool_version`; the two reports differ and this goes red.
    #[test]
    fn the_host_cpu_is_not_in_the_epoch() {
        let dir = unique_tmp("host-cpu");
        let _ = std::fs::remove_dir_all(&dir);
        let llc = scripted_llc(&dir, "22.1.5");
        let tool = llc.to_str().unwrap();

        set_llc_report(&llc, "22.1.5", "znver5");
        let here = query_tool_version(tool);
        set_llc_report(&llc, "22.1.5", "skylake-avx512");
        let there = query_tool_version(tool);

        assert_eq!(here, there, "another host CPU");
        assert!(here.contains("LLVM version 22.1.5"), "{here}");
        assert!(
            !here.contains("Host CPU") && !here.contains("Default target"),
            "{here}"
        );
        assert!(
            !here.contains("Registered Targets"),
            "only the first paragraph: {here}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The report of the devshell's own `llc` states its version number somewhere: the epoch records it.
    #[test]
    fn the_devshells_llc_reports_a_version_number() {
        poot_test_util::toolchain::require_tools(&["llc"]);
        let version = query_tool_version("llc");
        assert!(
            version.contains("LLVM version "),
            "the epoch's tool version must hold the LLVM version: {version:?}"
        );
    }

    /// An artifact limit no fixture here comes near.
    const ROOMY: NonZeroU64 = NonZeroU64::new(1 << 20).unwrap();

    fn load(cache: &KernelCache, key: &KernelKey) -> Option<Vec<u8>> {
        cache.load(key, ROOMY).unwrap()
    }

    /// A complete, valid kernel (the kernel-ir fixture) renamed to `name`, so each test's key is its own.
    fn sample_body(name: &str) -> Body {
        let mut body = poot_kernel_ir::fixtures::add_kernel();
        body.name = name.to_string();
        body
    }

    const TARGETS: [CodegenTarget; 2] = [CodegenTarget::SpirvVulkan, CodegenTarget::Nvptx];

    /// SC-001: an entry written under one codegen epoch is a miss under another, for the wgpu (SPIR-V) and
    /// the PTX key paths, even from the same directory.
    #[test]
    fn entry_from_an_older_epoch_is_a_miss() {
        for target in TARGETS {
            let dir = unique_tmp(&format!("stale-epoch-{target:?}"));
            let _ = std::fs::remove_dir_all(&dir);
            let body = sample_body("stale_epoch");
            let old = KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), target);
            let new = KernelCache::with_epoch(dir.clone(), "0000000000000002".into(), target);

            let old_key = old.key(&body).unwrap();
            old.store(&old_key, b"old artifact").unwrap();
            assert_eq!(load(&old, &old_key).as_deref(), Some(&b"old artifact"[..]));

            assert_eq!(
                load(&new, &new.key(&body).unwrap()),
                None,
                "{target:?}: a bumped epoch must not load the older epoch's entry"
            );
            assert_ne!(
                old_key,
                new.key(&body).unwrap(),
                "{target:?}: the epoch must be in the key"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A kernel is cached under the IR it emits, so code that emission runs in any crate can change the entry's
    /// name (POOT-1692 F1). `emit/value.rs` computes constants with `poot_tensor::float::e4m3fn_to_f32` and
    /// `emit/wmma.rs` takes its lane layout from `poot_kernel_ir::accumulator_map`: a change to either changed the
    /// IR of a body and kept the epoch and the entry's name, and the old kernel was served. Another build's emission
    /// is planted here as an entry under the key the same body would have for other IR, in the epoch and directory
    /// this cache reads; the body then compiles the IR it emits now, and the entry that is there is not its own.
    /// The scripted `llc` publishes the text it is given, so the artifact shows which IR was compiled.
    /// Mutation: leave the IR out of `kernel_entry_key`; the planted entry has this body's key, and this goes red.
    #[test]
    fn an_entry_made_from_other_ir_is_not_served_for_this_ir() {
        let base = unique_tmp("other-ir");
        let _ = std::fs::remove_dir_all(&base);
        let llc = scripted_llc(&base.join("tools"), "22.1.5");
        let toolchain = toolchain_of(&[("POOT_LLC", llc.to_str().unwrap())]);
        let env = cache_dir_env(&base.join("cache"));
        let body = sample_body("other_ir");

        for target in TARGETS {
            let cache = KernelCache::open_in(target, &toolchain, &env);
            let ir = crate::emit_llvm_ir(&body, target).unwrap();
            let other = cache.entry_key(&body, "; the IR another build emitted for this body");
            assert_ne!(other, cache.key(&body).unwrap(), "{target:?}");
            assert_eq!(other.id(), cache.kernel_id(&body), "{target:?}");
            cache.store(&other, b"another build's kernel").unwrap();

            let key = cache.key(&body).unwrap();
            let first = cache.load_or_compile(&body, ROOMY).unwrap();
            assert!(first.built(), "{target:?}: no entry is this IR's");
            assert!(
                load(&cache, &key).as_deref() == Some(ir.as_bytes()),
                "{target:?}: the entry holds the IR the scripted llc was given"
            );
            let second = cache.load_or_compile(&body, ROOMY).unwrap();
            assert!(!second.built(), "{target:?}: the entry just made is a hit");
            assert_eq!(
                load(&cache, &other).as_deref(),
                Some(&b"another build's kernel"[..]),
                "{target:?}: the other build's entry is left as it was"
            );
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The entry a cache reads is named by the IR its own emission produced, not by a digest taken of the body
    /// alone: the key follows `emit_llvm_ir`'s text. Mutation: compute `KernelCache::key`'s digest from the
    /// body's `Debug` text; the IR digest is not in the name.
    #[test]
    fn an_entry_key_holds_the_digest_of_the_emitted_ir() {
        for target in TARGETS {
            let cache = KernelCache::at(unique_tmp("key-digest"), target);
            let body = sample_body("key_digest");
            let ir = crate::emit_llvm_ir(&body, target).unwrap();
            let key = cache.key(&body).unwrap();
            assert!(
                key.as_str().contains(&ir_digest(&ir)),
                "{target:?}: {} must hold {}",
                key.as_str(),
                ir_digest(&ir)
            );
            assert_eq!(key.id(), KernelId::of(&body, target));
            assert_ne!(
                ir_digest(&ir),
                ir_digest(&format!("{ir}\n; changed")),
                "{target:?}"
            );
        }
    }

    /// The tools a cache compiles with are the tools its epoch names. A cache opened over one toolchain used to
    /// compile with the process environment's, so an artifact built by one tool sat under the epoch of another.
    /// The scripted `llc` publishes its input; the environment's `llc` would publish SPIR-V or PTX.
    #[test]
    fn a_cache_compiles_with_the_tools_it_was_opened_over() {
        let base = unique_tmp("own-tools");
        let _ = std::fs::remove_dir_all(&base);
        let llc = scripted_llc(&base.join("tools"), "22.1.5");
        let toolchain = toolchain_of(&[("POOT_LLC", llc.to_str().unwrap())]);
        let cache = KernelCache::open_in(
            CodegenTarget::Nvptx,
            &toolchain,
            &cache_dir_env(&base.join("cache")),
        );
        let body = sample_body("own_tools");

        cache.load_or_compile(&body, ROOMY).unwrap();

        let ir = crate::emit_llvm_ir(&body, CodegenTarget::Nvptx).unwrap();
        let key = cache.key(&body).unwrap();
        assert!(
            load(&cache, &key).as_deref() == Some(ir.as_bytes()),
            "the scripted llc this cache was opened over publishes the IR it was given"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// SC-001, end to end: changing an epoch input (the compiler path) moves `open` to a different root and
    /// a different key, so the artifact stored before the change is not consulted.
    #[test]
    fn changing_epoch_inputs_misses_the_shared_cache() {
        let base = unique_tmp("epoch-inputs");
        let _ = std::fs::remove_dir_all(&base);
        let env = cache_dir_env(&base);
        let body = sample_body("epoch_inputs");

        for target in TARGETS {
            let before = KernelCache::open_in(
                target,
                &toolchain_of(&[("POOT_LLC", "/nix/store/aaaa-llvm/bin/llc")]),
                &env,
            );
            before
                .store(&before.key(&body).unwrap(), b"artifact")
                .unwrap();
            assert!(load(&before, &before.key(&body).unwrap()).is_some());

            let after = KernelCache::open_in(
                target,
                &toolchain_of(&[("POOT_LLC", "/nix/store/bbbb-llvm/bin/llc")]),
                &env,
            );
            assert_ne!(before.dir(), after.dir(), "{target:?}");
            assert_eq!(
                load(&after, &after.key(&body).unwrap()),
                None,
                "{target:?}: a toolchain change must miss the older epoch's entry"
            );
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// SC-002: a cached file that no longer matches its digest is a miss and is rebuilt, not loaded.
    #[test]
    fn corrupted_entry_is_rebuilt_not_loaded() {
        let dir = unique_tmp("corrupt-entry");
        let _ = std::fs::remove_dir_all(&dir);
        let cache =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let key = cache.key(&sample_body("corrupt_entry")).unwrap();
        cache.store(&key, b"good artifact").unwrap();
        let path = dir.join(key.as_str());

        let mut on_disk = std::fs::read(&path).unwrap();
        *on_disk.last_mut().unwrap() ^= 0xff;
        std::fs::write(&path, &on_disk).unwrap();
        assert_eq!(
            load(&cache, &key),
            None,
            "a flipped payload byte must be a miss"
        );

        let mut builds = 0;
        let rebuilt = cache
            .load_or_build(&key, ROOMY, || {
                builds += 1;
                Ok::<_, CodegenError>(b"rebuilt artifact".to_vec())
            })
            .unwrap();
        assert!(rebuilt.built, "a corrupted entry must rebuild");
        assert_eq!(builds, 1);
        assert_eq!(rebuilt.bytes, b"rebuilt artifact");
        assert_eq!(
            load(&cache, &key).as_deref(),
            Some(&b"rebuilt artifact"[..])
        );

        let hit = cache
            .load_or_build(&key, ROOMY, || -> Result<Vec<u8>, CodegenError> {
                panic!("a verified hit must not rebuild")
            })
            .unwrap();
        assert!(!hit.built);

        std::fs::write(&path, &on_disk[..ENTRY_HEADER_LEN - 1]).unwrap();
        assert_eq!(
            load(&cache, &key),
            None,
            "a truncated header must be a miss"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An entry copied to another key's name (e.g. out of an older epoch's directory) fails its digest.
    #[test]
    fn entry_moved_to_another_key_is_a_miss() {
        let dir = unique_tmp("moved-entry");
        let _ = std::fs::remove_dir_all(&dir);
        let old =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let new =
            KernelCache::with_epoch(dir.clone(), "0000000000000002".into(), CodegenTarget::Nvptx);
        let body = sample_body("moved_entry");
        old.store(&old.key(&body).unwrap(), b"artifact").unwrap();
        std::fs::copy(
            dir.join(old.key(&body).unwrap().as_str()),
            dir.join(new.key(&body).unwrap().as_str()),
        )
        .unwrap();
        assert_eq!(load(&new, &new.key(&body).unwrap()), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SC-003: one body on two targets is two kernels. The caches share an epoch string and a file
    /// extension, so only the target half of the id tells two AMD arches' keys apart; and
    /// different bodies on one target differ. Mutation: leave the target out of `KernelId::of`; the keys
    /// are equal.
    #[test]
    fn one_body_on_two_targets_has_two_keys() {
        let dir = unique_tmp("target-in-key");
        let body = sample_body("target_in_key");
        let epoch = "0000000000000001";
        let gfx1100 = CodegenTarget::AmdGcn(AmdArch::new("gfx1100", 32));
        let gfx1151 = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        let first = KernelCache::with_epoch(dir.clone(), epoch.into(), gfx1100);
        let second = KernelCache::with_epoch(dir.clone(), epoch.into(), gfx1151);
        assert_eq!(
            gfx1100.output_ext(),
            gfx1151.output_ext(),
            "the fixture needs two targets that share an extension"
        );

        assert_ne!(
            first.key(&body).unwrap().id(),
            second.key(&body).unwrap().id()
        );
        assert_ne!(first.key(&body).unwrap(), second.key(&body).unwrap());
        let other = first.key(&sample_body("some_other_kernel")).unwrap();
        assert_ne!(first.key(&body).unwrap().id(), other.id());
        let gfx1100 = KernelId::of(&body, CodegenTarget::AmdGcn(AmdArch::new("gfx1100", 32)));
        let gfx1151 = KernelId::of(&body, CodegenTarget::AmdGcn(AmdArch::gfx1151()));
        assert_ne!(gfx1100, gfx1151, "an AMD arch is part of the target");
    }

    /// SC-002: an entry whose recorded id is another kernel's is a miss even when its digest is intact (the
    /// digest binds the key, which a file copied between two keys' names can satisfy). Mutation: skip the
    /// id comparison in `load`; the foreign artifact is served.
    #[test]
    fn an_entry_stored_for_another_body_is_a_miss() {
        let dir = unique_tmp("foreign-id");
        let _ = std::fs::remove_dir_all(&dir);
        let cache =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let key = cache.key(&sample_body("wanted")).unwrap();
        let foreign = cache.key(&sample_body("foreign")).unwrap().id();
        assert_ne!(foreign, key.id());

        let artifact = b"artifact of the foreign body";
        let mut entry = ENTRY_MAGIC.to_vec();
        entry.extend_from_slice(&foreign.0);
        entry.extend_from_slice(&entry_digest(&key, artifact));
        entry.extend_from_slice(artifact);
        std::fs::write(dir.join(key.as_str()), &entry).unwrap();

        assert_eq!(load(&cache, &key), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn limit(bytes: u64) -> NonZeroU64 {
        NonZeroU64::new(bytes).unwrap()
    }

    /// Card 666 SC-002, the artifact charge: an artifact of exactly `max_artifact_bytes` is admitted and
    /// published, one byte more is refused with the typed error and nothing is published, so a later
    /// lookup misses. Mutation: remove the `ArtifactTooLarge::check` in `load_or_build`; the 65-byte
    /// build is stored and returned, and both the refusal and the not-published assertions fail.
    #[test]
    fn an_artifact_over_the_limit_is_refused_before_it_is_published() {
        let dir = unique_tmp("artifact-limit");
        let _ = std::fs::remove_dir_all(&dir);
        let cache =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let fits = cache.key(&sample_body("artifact_fits")).unwrap();
        let over = cache.key(&sample_body("artifact_over")).unwrap();

        let artifact = cache
            .load_or_build(&fits, limit(64), || Ok::<_, CodegenError>(vec![7u8; 64]))
            .expect("64 bytes fit a 64-byte limit");
        assert!(artifact.built);
        assert_eq!(load(&cache, &fits).as_deref(), Some(&[7u8; 64][..]));

        let refused = cache
            .load_or_build(&over, limit(64), || Ok::<_, CodegenError>(vec![7u8; 65]))
            .unwrap_err();
        assert!(
            matches!(
                refused,
                CodegenError::ArtifactTooLarge(ArtifactTooLarge {
                    bytes: 65,
                    limit: 64
                })
            ),
            "65 bytes against a 64-byte limit: {refused}"
        );
        assert_eq!(
            load(&cache, &over),
            None,
            "a refused artifact is never published"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An oversize entry already on disk is refused from its length, not read whole, and the build is not
    /// retried: it would produce the same artifact. The same entry loads under a limit that admits it.
    /// Mutation: read the entry with no limit (`entry_limit = u64::MAX` in `load`); the 65-byte entry
    /// loads under a 64-byte limit and the first assertion fails.
    #[test]
    fn an_oversize_cached_entry_is_refused_and_not_rebuilt() {
        let dir = unique_tmp("artifact-oversize-entry");
        let _ = std::fs::remove_dir_all(&dir);
        let cache =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let key = cache.key(&sample_body("artifact_oversize_entry")).unwrap();
        cache.store(&key, &[9u8; 65]).unwrap();

        assert_eq!(
            cache.load(&key, limit(64)),
            Err(ArtifactTooLarge {
                bytes: 65,
                limit: 64
            })
        );
        let mut builds = 0;
        let refused = cache.load_or_build(&key, limit(64), || {
            builds += 1;
            Ok::<_, CodegenError>(vec![9u8; 4])
        });
        assert!(refused.is_err());
        assert_eq!(
            builds, 0,
            "an oversize hit does not fall through to a build"
        );
        assert_eq!(
            cache
                .load(&key, limit(65))
                .unwrap()
                .map(|bytes| bytes.len()),
            Some(65),
            "the same entry loads under a limit that admits it"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The compiler's output is read under the limit: an artifact the toolchain produced longer than
    /// `max_artifact_bytes` is refused and its working directory is removed. Mutation: read the output with
    /// `std::fs::read`; the typed refusal disappears and the compile returns the oversize artifact.
    #[test]
    fn a_compiled_artifact_over_the_limit_is_refused_and_its_scratch_removed() {
        let dir = unique_tmp("artifact-compile-limit");
        let _ = std::fs::remove_dir_all(&dir);
        let cache =
            KernelCache::with_epoch(dir.clone(), "0000000000000001".into(), CodegenTarget::Nvptx);
        let body = sample_body("artifact_compile_limit");
        let ir = crate::emit_llvm_ir(&body, CodegenTarget::Nvptx).unwrap();
        let (temp, (whole, refused)) = in_temp_dir("artifact-compile-limit", || {
            let whole = cache
                .compile_ir(&ir, ROOMY)
                .expect("the sample body compiles");
            let refused = cache.compile_ir(&ir, limit(whole.len() as u64 - 1));
            (whole, refused.unwrap_err())
        });
        assert!(
            matches!(refused, CodegenError::ArtifactTooLarge(over) if over.limit == whole.len() as u64 - 1),
            "{refused}"
        );
        assert_eq!(temp, Vec::<String>::new(), "no scratch survives a refusal");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An external compiler works in a new directory of the user's alone under the temporary directory, never in
    /// the cache's: it is given a path, and what is at the cache's path need not be what the cache holds. The
    /// scripted `llc` records where it was told to write and that directory's mode. A name already taken there is
    /// passed over.
    /// Mutations, each red: compile beside the cache's entries; give up on the first name that is taken.
    #[test]
    fn the_compiler_works_outside_the_cache_in_a_directory_of_the_users_own() {
        use std::os::unix::fs::PermissionsExt;
        let root = unique_tmp("scratch-outside");
        let _ = std::fs::remove_dir_all(&root);
        let llc = scripted_llc(&root.join("tools"), "22.1.5");
        let told = root.join("told");
        std::fs::write(
            &llc,
            format!(
                "#!/bin/sh\n\
                 if [ \"$1\" = --version ]; then cat \"$0.version\"; exit 0; fi\n\
                 for arg do ll=$p2; p2=$p1; p1=$arg; out=$arg; done\n\
                 printf '%s\\n%s\\n' \"$out\" \"$(stat -c %a \"$(dirname \"$out\")\")\" > '{}'\n\
                 cp \"$ll\" \"$out\"\n",
                told.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&llc, std::fs::Permissions::from_mode(0o755)).unwrap();
        let toolchain = toolchain_of(&[("POOT_LLC", llc.to_str().unwrap())]);
        let base = root.join("cache");
        let cache = KernelCache::open_in(CodegenTarget::Nvptx, &toolchain, &cache_dir_env(&base));

        let taken: Vec<String> = (0..4)
            .map(|nonce| format!("poot-scratch-{}-{nonce}", std::process::id()))
            .collect();

        let (left, ()) = in_temp_dir("scratch-outside", || {
            for name in &taken {
                std::fs::write(std::env::temp_dir().join(name), b"taken").unwrap();
            }
            cache
                .load_or_compile(&sample_body("scratch_outside"), ROOMY)
                .expect("a taken name is passed over");
        });

        let report = std::fs::read_to_string(&told).unwrap();
        let (out, mode) = report.trim().split_once('\n').unwrap();
        assert!(!Path::new(out).starts_with(&base), "{out}");
        assert!(out.contains("/poot-scratch-"), "{out}");
        assert_eq!(mode, "700", "{out}");
        assert!(
            !Path::new(out).parent().unwrap().exists(),
            "{out} is removed"
        );
        assert_eq!(left, taken, "only the taken names are left");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Run `work` with `TMPDIR` at a new, empty directory, and return the names left in it with `work`'s result.
    fn in_temp_dir<T>(name: &str, work: impl FnOnce() -> T) -> (Vec<String>, T) {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let temp = unique_tmp(&format!("{name}-tmp"));
        let _ = std::fs::remove_dir_all(&temp);
        std::fs::create_dir_all(&temp).unwrap();
        let outer_temp = std::env::var_os("TMPDIR");
        // SAFETY: nextest gives every test its own process and `ENV_LOCK` serializes `cargo test` threads, so
        // nothing else reads or writes the environment while this one does.
        unsafe { std::env::set_var("TMPDIR", &temp) };

        let done = work();

        match outer_temp {
            // SAFETY: as above.
            Some(outer) => unsafe { std::env::set_var("TMPDIR", outer) },
            // SAFETY: as above.
            None => unsafe { std::env::remove_var("TMPDIR") },
        }
        let mut left: Vec<String> = std::fs::read_dir(&temp)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        let _ = std::fs::remove_dir_all(&temp);
        (left, done)
    }

    #[test]
    fn compile_scratch_lies_beside_the_artifact_it_is_renamed_onto() {
        let target = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        let artifact_path = crate::artifact_path(Path::new("/out"), "some_kernel_abc123", target);
        let (scratch_ll, scratch_tmp) = crate::compile_scratch_paths(&artifact_path, 12345, 0);

        assert_eq!(
            scratch_ll.parent(),
            artifact_path.parent(),
            "scratch .ll must live in the same dir as the published artifact, or the final \
             rename onto it is a cross-filesystem copy and not atomic"
        );
        assert_eq!(
            scratch_tmp.parent(),
            artifact_path.parent(),
            "scratch .tmp must live in the same dir as the published artifact, same reason"
        );
    }

    const DAY: Duration = Duration::from_secs(24 * 60 * 60);

    fn set_mtime(path: &Path, modified: SystemTime) {
        std::fs::File::open(path)
            .and_then(|f| f.set_modified(modified))
            .unwrap();
    }

    /// `<root>/<name>/{EPOCH,gfx1151/entry.hsaco}`, the epoch last changed `age` before `now`. Returns the
    /// `<mcpu>` directory.
    fn make_epoch(root: &Path, name: &str, age: Duration, now: SystemTime) -> PathBuf {
        let epoch_dir = root.join(name);
        let arch = epoch_dir.join("gfx1151");
        private_dirs(&arch);
        std::fs::write(epoch_dir.join("EPOCH"), name).unwrap();
        std::fs::write(arch.join("entry.hsaco"), name).unwrap();
        set_mtime(&arch, now - age);
        set_mtime(&epoch_dir.join("EPOCH"), now - age);
        set_mtime(&epoch_dir, now - age);
        arch
    }

    fn write_aged(path: &Path, age: Duration, now: SystemTime) {
        std::fs::write(path, b"scratch").unwrap();
        set_mtime(path, now - age);
    }

    /// [`prune_kind_root`] of the directory at `root`.
    fn prune(root: &Path, current: &str, now: SystemTime) -> PruneReport {
        prune_kind_root(&PrivateDir::open(root).unwrap(), root, current, now)
    }

    // SC-001
    #[test]
    fn prune_keeps_current_and_newest_epochs_and_only_abandoned_temporaries_go() {
        let root = unique_tmp("prune-retention");
        let _ = std::fs::remove_dir_all(&root);
        let now = SystemTime::now();
        let current = make_epoch(&root, "cur", DAY, now);
        // RETAINED_EPOCHS + 2 older epochs, epoch `i` last used `2 + i` days ago.
        let older: Vec<(String, PathBuf)> = (0..RETAINED_EPOCHS + 2)
            .map(|i| {
                let name = format!("old{i:02}");
                let arch = make_epoch(&root, &name, DAY * (2 + i as u32), now);
                (name, arch)
            })
            .collect();
        write_aged(&current.join("k1-0000000000000001.hsaco"), 5 * DAY, now);
        write_aged(
            &current.join("kernel.hsaco.4242.0.tmp"),
            2 * TEMPORARY_MIN_AGE,
            now,
        );
        write_aged(
            &current.join("kernel.hsaco.4242.1.tmp"),
            2 * TEMPORARY_MIN_AGE,
            now,
        );
        write_aged(
            &current.join("kernel.hsaco.4243.0.tmp"),
            Duration::from_secs(60),
            now,
        );
        write_aged(&current.join("notes.tmp"), 5 * DAY, now);

        let report = prune(&root, "cur", now);

        assert_eq!(
            report,
            PruneReport {
                removed_epochs: 2,
                removed_entries: 0,
                removed_temporaries: 2,
                failures: 0
            }
        );
        assert!(root.join("cur").is_dir(), "the current epoch is kept");
        for (i, (name, _)) in older.iter().enumerate() {
            assert_eq!(
                root.join(name).exists(),
                i < RETAINED_EPOCHS,
                "{name}: only the {RETAINED_EPOCHS} newest old epochs survive"
            );
        }
        assert!(
            current.join("kernel.hsaco.4243.0.tmp").exists(),
            "a recent temporary may belong to a live writer and must stay"
        );
        assert!(!current.join("kernel.hsaco.4242.0.tmp").exists());
        assert!(!current.join("kernel.hsaco.4242.1.tmp").exists());
        assert!(
            current.join("k1-0000000000000001.hsaco").exists(),
            "an old published entry is not a temporary"
        );
        assert!(current.join("notes.tmp").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_epoch_used_within_the_day_survives_beyond_the_retained_count() {
        let root = unique_tmp("prune-live-epoch");
        let _ = std::fs::remove_dir_all(&root);
        let now = SystemTime::now();
        make_epoch(&root, "cur", Duration::ZERO, now);
        let names: Vec<String> = (0..RETAINED_EPOCHS + 3)
            .map(|i| format!("old{i:02}"))
            .collect();
        for name in &names {
            make_epoch(&root, name, Duration::from_secs(3600), now);
        }

        let report = prune(&root, "cur", now);

        assert_eq!(report, PruneReport::default());
        assert!(names.iter().all(|n| root.join(n).is_dir()));
        let _ = std::fs::remove_dir_all(&root);
    }

    // SC-002
    #[test]
    fn prune_never_leaves_its_kind_root() {
        let base = unique_tmp("prune-containment");
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("rocm");
        let now = SystemTime::now();
        make_epoch(&root, "cur", Duration::ZERO, now);
        for i in 0..RETAINED_EPOCHS {
            make_epoch(&root, &format!("keep{i:02}"), DAY * (2 + i as u32), now);
        }
        // Past retention by name and age, but not epochs of this root.
        let old = DAY * 90;
        make_epoch(&root, "old-real", old, now);
        make_epoch(&base, "old-real", old, now); // `<base>/<epoch>`: the parent of the root
        make_epoch(&base.join("rocm-other"), "old-real", old, now); // a sibling kind
        let outside = unique_tmp("prune-containment-outside");
        let _ = std::fs::remove_dir_all(&outside);
        make_epoch(&outside, "target", old, now);
        std::os::unix::fs::symlink(outside.join("target"), root.join("linked")).unwrap();
        // Epoch-named but without the sidecar: not ours to delete.
        std::fs::create_dir_all(root.join("no-sidecar").join("gfx1151")).unwrap();
        set_mtime(&root.join("no-sidecar"), now - old);

        let report = prune(&root, "cur", now);

        assert_eq!(report.removed_epochs, 1, "{report:?}");
        assert!(!root.join("old-real").exists());
        assert!(base.join("old-real/gfx1151/entry.hsaco").exists());
        assert!(
            base.join("rocm-other/old-real/gfx1151/entry.hsaco")
                .exists()
        );
        assert!(outside.join("target/gfx1151/entry.hsaco").exists());
        assert!(root.join("linked").is_symlink());
        assert!(root.join("no-sidecar/gfx1151").is_dir());
        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::remove_dir_all(&outside);
    }

    // SC-003
    #[test]
    fn a_removal_failure_does_not_fail_the_cache_that_triggered_the_prune() {
        use std::os::unix::fs::PermissionsExt;

        let base = unique_tmp("prune-failure");
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("rocm");
        let now = SystemTime::now();
        // The two oldest epochs are removable; the oldest cannot be (its `<mcpu>` directory is read-only,
        // so its entry cannot be unlinked) and is pruned first.
        let stuck = make_epoch(&root, "stuck", 90 * DAY, now);
        make_epoch(&root, "plain", 80 * DAY, now);
        let kept: Vec<PathBuf> = (0..RETAINED_EPOCHS)
            .map(|i| make_epoch(&root, &format!("keep{i:02}"), DAY * (2 + i as u32), now))
            .collect();
        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o555)).unwrap();

        let target = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        let cache = open_under(&base, target);

        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            stuck.join("entry.hsaco").exists(),
            "the fixture must really make the removal fail (a root user ignores permissions)"
        );
        assert!(
            !root.join("plain").exists(),
            "one failed removal must not stop the next"
        );
        assert!(kept.iter().all(|arch| arch.join("entry.hsaco").exists()));
        let body = sample_body("prune_failure");
        let key = cache.key(&body).unwrap();
        let built = cache
            .load_or_build(&key, ROOMY, || Ok::<_, CodegenError>(b"artifact".to_vec()))
            .unwrap();
        assert!(built.built);
        assert_eq!(
            cache.load(&key, ROOMY).unwrap().as_deref(),
            Some(&b"artifact"[..])
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A prune removes from the kind directory it holds, not from what is at its path since. Mutation: walk the
    /// path the directory was named by; the other tree's old epoch goes.
    #[test]
    fn a_prune_removes_from_the_directory_it_holds() {
        let base = unique_tmp("prune-held");
        let _ = std::fs::remove_dir_all(&base);
        let (root, moved) = (base.join("rocm"), base.join("moved"));
        let now = SystemTime::now();
        let fill = || {
            make_epoch(&root, "cur", Duration::ZERO, now);
            for i in 0..=RETAINED_EPOCHS {
                make_epoch(&root, &format!("old{i:02}"), DAY * (2 + i as u32), now);
            }
        };
        fill();
        let held = PrivateDir::open(&root).unwrap();
        std::fs::rename(&root, &moved).unwrap();
        fill();
        let oldest = format!("old{RETAINED_EPOCHS:02}");

        let report = prune_kind_root(&held, &root, "cur", now);

        assert_eq!(report.removed_epochs, 1, "{report:?}");
        assert!(!moved.join(&oldest).exists());
        assert!(root.join(&oldest).exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The epoch directory and its sidecar of the cache over `base`.
    fn epoch_of_cache(base: &Path) -> (KernelCache, PathBuf, PathBuf) {
        let cache = open_under(base, CodegenTarget::SpirvVulkan);
        let epoch = layout(&cache)[1].clone();
        let sidecar = epoch.join(EPOCH_SIDECAR);
        (cache, epoch, sidecar)
    }

    // A hit refreshes the epoch's last-use time.
    #[test]
    fn an_idle_epoch_whose_sidecar_a_hit_refreshed_survives_the_prune() {
        let base = unique_tmp("prune-refreshed");
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("spirv");
        let now = SystemTime::now();
        let (cache, used, sidecar) = epoch_of_cache(&base);
        make_epoch(&root, "cur", Duration::ZERO, now);
        for i in 0..RETAINED_EPOCHS {
            make_epoch(&root, &format!("keep{i:02}"), DAY * (2 + i as u32), now);
        }
        make_epoch(&root, "unused", 30 * DAY, now);
        let key = cache.key(&sample_body("refreshed")).unwrap();
        cache.store(&key, b"artifact").unwrap();
        set_mtime(&sidecar, now - 30 * DAY);

        assert_eq!(load(&cache, &key).as_deref(), Some(&b"artifact"[..]));
        let report = prune(&root, "cur", SystemTime::now());

        assert!(used.is_dir(), "a used epoch must survive: {report:?}");
        assert!(!root.join("unused").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_hit_within_the_refresh_interval_does_not_write_the_sidecar() {
        let base = unique_tmp("refresh-interval");
        let _ = std::fs::remove_dir_all(&base);
        let now = SystemTime::now();
        let (cache, _, sidecar) = epoch_of_cache(&base);
        let key = cache.key(&sample_body("interval")).unwrap();
        cache.store(&key, b"artifact").unwrap();
        let recent = now - Duration::from_secs(10 * 60);
        set_mtime(&sidecar, recent);

        assert!(load(&cache, &key).is_some());
        let mtime = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
        assert_eq!(
            mtime(&sidecar),
            recent,
            "a hit inside the interval must not write"
        );

        let stale = now - 2 * SIDECAR_REFRESH_INTERVAL;
        set_mtime(&sidecar, stale);
        assert!(load(&cache, &key).is_some());
        assert!(
            mtime(&sidecar) > stale,
            "a hit past the interval must refresh"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Unused regular entries inside a surviving epoch directory (byte kernels, AIE bundles and register
    /// verdicts) are removed once their modification time exceeds [`ENTRY_MIN_AGE`], while the active epoch
    /// itself and younger or future-dated entries stay.
    ///
    /// Mutations, each red: skip `prune_dir_files` for entries (keep only temporary pruning); treat a time
    /// ahead of `now` as old.
    #[test]
    fn unused_entries_inside_a_live_epoch_are_pruned_while_recent_ones_stay() {
        let base = unique_tmp("prune-intra-epoch");
        let _ = std::fs::remove_dir_all(&base);
        let now = SystemTime::now();
        let cache = open_under(&base, CodegenTarget::Nvptx);
        let root = base.join("ptx");
        let entries_dir = cache.dir().unwrap();
        let sidecar = layout(&cache)[1].join(EPOCH_SIDECAR);
        set_mtime(&sidecar, now);

        let stale_key = cache.key(&sample_body("stale_kernel")).unwrap();
        let recent_key = cache.key(&sample_body("recent_kernel")).unwrap();
        let future_key = cache.key(&sample_body("future_kernel")).unwrap();
        cache.store(&stale_key, b"stale").unwrap();
        cache.store(&recent_key, b"recent").unwrap();
        cache.store(&future_key, b"future").unwrap();
        let stale_path = entries_dir.join(stale_key.as_str());
        let recent_path = entries_dir.join(recent_key.as_str());
        let future_path = entries_dir.join(future_key.as_str());
        set_mtime(&stale_path, now - ENTRY_MIN_AGE - DAY);
        set_mtime(&recent_path, now - ENTRY_MIN_AGE + DAY);
        set_mtime(&future_path, now + 365 * DAY);

        let stale_aie = KernelKey::artifact(format!("a{:032x}.aie", 1u128), KernelId([1; 16]));
        let recent_aie = KernelKey::artifact(format!("a{:032x}.aie", 2u128), KernelId([2; 16]));
        cache.store(&stale_aie, b"stale aie").unwrap();
        cache.store(&recent_aie, b"recent aie").unwrap();
        let stale_aie_path = entries_dir.join(stale_aie.as_str());
        let recent_aie_path = entries_dir.join(recent_aie.as_str());
        set_mtime(&stale_aie_path, now - ENTRY_MIN_AGE - DAY);
        set_mtime(&recent_aie_path, now - ENTRY_MIN_AGE + DAY);

        let verdicts = cache.register_verdicts().unwrap();
        let compiler = KernelCompiler {
            release: 13_020,
            compute_capability: (12, 0),
        };
        let compiler_name = verdict_compiler_dir(compiler);
        let compiler_dir = verdicts.open_dir(&compiler_name).unwrap();
        let stale_verdict = verdict_entry_name("stale-lowering");
        let recent_verdict = verdict_entry_name("recent-lowering");
        compiler_dir
            .publish(&stale_verdict, |f| f.write_all(b"32 0\n"))
            .unwrap();
        compiler_dir
            .publish(&recent_verdict, |f| f.write_all(b"64 0\n"))
            .unwrap();
        let compiler_path = entries_dir.join(REGISTER_VERDICTS_DIR).join(&compiler_name);
        let stale_verdict_path = compiler_path.join(&stale_verdict);
        let recent_verdict_path = compiler_path.join(&recent_verdict);
        set_mtime(&stale_verdict_path, now - ENTRY_MIN_AGE - DAY);
        set_mtime(&recent_verdict_path, now - ENTRY_MIN_AGE + DAY);
        write_aged(
            &compiler_path.join(format!("{stale_verdict}.9999.0.tmp")),
            2 * TEMPORARY_MIN_AGE,
            now,
        );
        write_aged(
            &compiler_path.join(format!("{recent_verdict}.9999.1.tmp")),
            Duration::from_secs(60),
            now,
        );

        let report = prune(&root, &cache.epoch, now);

        assert_eq!(
            report,
            PruneReport {
                removed_epochs: 0,
                removed_entries: 3,
                removed_temporaries: 1,
                failures: 0,
            }
        );
        assert!(
            layout(&cache)[1].is_dir() && sidecar.is_file(),
            "the active epoch stays: {report:?}"
        );
        assert!(
            !stale_path.exists(),
            "an unused kernel entry past the idle limit must be removed: {report:?}"
        );
        assert_eq!(load(&cache, &stale_key), None);
        assert_eq!(load(&cache, &recent_key).as_deref(), Some(&b"recent"[..]));
        assert_eq!(load(&cache, &future_key).as_deref(), Some(&b"future"[..]));
        assert!(!stale_aie_path.exists(), "stale AIE bundle must be removed");
        assert!(recent_aie_path.exists(), "recent AIE bundle must stay");
        assert!(
            !stale_verdict_path.exists(),
            "stale register verdict must be removed"
        );
        assert!(
            recent_verdict_path.exists(),
            "recent register verdict must stay"
        );
        assert!(
            !compiler_path
                .join(format!("{stale_verdict}.9999.0.tmp"))
                .exists()
        );
        assert!(
            compiler_path
                .join(format!("{recent_verdict}.9999.1.tmp"))
                .exists()
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A verified cache hit (`load_or_compile` and `load_or_build`) refreshes an aging entry's modification
    /// time once it is past [`ENTRY_REFRESH_INTERVAL`], so a later prune keeps the used entry while removing
    /// an unhit sibling of the same initial age. Hits within the interval and corrupted misses do not write.
    ///
    /// Mutations, each red: make `record_entry_use` a no-op; refresh on every hit; refresh before verifying
    /// the header/digest.
    #[test]
    fn a_cache_hit_refreshes_an_aging_entry_so_the_prune_keeps_it() {
        let root = unique_tmp("hit-refreshes-entry");
        let _ = std::fs::remove_dir_all(&root);
        let now = SystemTime::now();
        let llc = scripted_llc(&root.join("tools"), "22.1.5");
        let toolchain = toolchain_of(&[("POOT_LLC", llc.to_str().unwrap())]);
        let base = root.join("cache");
        let cache = KernelCache::open_in(CodegenTarget::Nvptx, &toolchain, &cache_dir_env(&base));
        let kind_root = base.join("ptx");
        let entries_dir = cache.dir().unwrap();
        let mtime = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();

        let used_body = sample_body("hit_kept");
        let unused_body = sample_body("unhit_pruned");
        assert!(cache.load_or_compile(&used_body, ROOMY).unwrap().built());
        assert!(cache.load_or_compile(&unused_body, ROOMY).unwrap().built());

        let used_aie = KernelKey::artifact(format!("a{:032x}.aie", 10u128), KernelId([10; 16]));
        cache
            .load_or_build(&used_aie, ROOMY, || {
                Ok::<_, CodegenError>(b"bundle".to_vec())
            })
            .unwrap();

        let used_path = entries_dir.join(cache.key(&used_body).unwrap().as_str());
        let unused_path = entries_dir.join(cache.key(&unused_body).unwrap().as_str());
        let used_aie_path = entries_dir.join(used_aie.as_str());
        let aged = now - (ENTRY_MIN_AGE - DAY);
        set_mtime(&used_path, aged);
        set_mtime(&unused_path, aged);
        set_mtime(&used_aie_path, aged);

        let hit = cache.load_or_compile(&used_body, ROOMY).unwrap();
        assert!(!hit.built(), "the cached entry is served");
        let aie_hit = cache
            .load_or_build(&used_aie, ROOMY, || -> Result<Vec<u8>, CodegenError> {
                panic!("cached AIE bundle must hit")
            })
            .unwrap();
        assert!(!aie_hit.built);

        // Corrupted file: miss, no mtime refresh.
        let corrupt_key = cache.key(&sample_body("corrupt_unhit")).unwrap();
        let corrupt_path = entries_dir.join(corrupt_key.as_str());
        std::fs::write(&corrupt_path, b"corrupt").unwrap();
        set_mtime(&corrupt_path, aged);
        assert_eq!(load(&cache, &corrupt_key), None);
        assert_eq!(mtime(&corrupt_path), aged);
        std::fs::remove_file(&corrupt_path).unwrap();

        prune(&kind_root, &cache.epoch, now + 2 * DAY);

        assert!(
            used_path.exists() && used_aie_path.exists(),
            "the hit-refreshed entries must survive the prune"
        );
        assert!(
            !unused_path.exists(),
            "the unhit sibling of the same initial age must be removed"
        );
        assert!(!cache.load_or_compile(&used_body, ROOMY).unwrap().built());
        assert!(cache.load_or_compile(&unused_body, ROOMY).unwrap().built());

        // Within ENTRY_REFRESH_INTERVAL: no write.
        let recent = now - Duration::from_secs(10 * 60);
        set_mtime(&used_path, recent);
        assert!(!cache.load_or_compile(&used_body, ROOMY).unwrap().built());
        assert_eq!(mtime(&used_path), recent);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Intra-epoch pruning removes only regular files whose names match canonical kernel, AIE or verdict
    /// entries: foreign regular files, symlinks (even under canonical entry names or `register-verdicts`) and
    /// subdirectories (even under canonical entry names) are left untouched.
    ///
    /// Mutation: make `is_cache_entry_name` accept any regular file name; foreign regular files are removed.
    #[test]
    fn pruning_inside_an_epoch_leaves_foreign_files_symlinks_and_subdirectories_alone() {
        let base = unique_tmp("prune-foreign-safe");
        let _ = std::fs::remove_dir_all(&base);
        let outside = unique_tmp("prune-foreign-outside");
        let _ = std::fs::remove_dir_all(&outside);
        private_dirs(&outside.join("verdicts"));
        let outside_file = outside.join("keep.bin");
        std::fs::write(&outside_file, b"outside").unwrap();
        let outside_verdict = outside.join("verdicts").join("c".repeat(64));
        std::fs::write(&outside_verdict, b"32 0\n").unwrap();

        let now = SystemTime::now();
        let cache = open_under(&base, CodegenTarget::Nvptx);
        let root = base.join("ptx");
        let entries_dir = cache.dir().unwrap();

        // Positive controls: one real stale kernel entry and one real stale verdict entry.
        let real_stale = cache.key(&sample_body("real_stale")).unwrap();
        cache.store(&real_stale, b"stale").unwrap();
        let verdicts = cache.register_verdicts().unwrap();
        let compiler_name = verdict_compiler_dir(KernelCompiler {
            release: 13_020,
            compute_capability: (12, 0),
        });
        let compiler_dir = verdicts.open_dir(&compiler_name).unwrap();
        let real_stale_verdict = verdict_entry_name("real-stale-verdict");
        compiler_dir
            .publish(&real_stale_verdict, |f| f.write_all(b"16 0\n"))
            .unwrap();
        let compiler_path = entries_dir.join(REGISTER_VERDICTS_DIR).join(&compiler_name);

        // Foreign regular files inside `<mcpu>`.
        let foreign_files = [
            "notes.txt".to_string(),
            "entry.hsaco".to_string(),
            "k1-0000000000000001.hsaco".to_string(),
            format!(
                "k{}-{}-{}.ptx",
                "0".repeat(16),
                "A".repeat(32),
                "0".repeat(32)
            ),
            "a0123.aie".to_string(),
            "notes.tmp".to_string(),
        ];
        for name in &foreign_files {
            std::fs::write(entries_dir.join(name), b"foreign").unwrap();
        }

        // Symlink and subdirectory under valid canonical kernel entry names.
        let symlink_key = cache.key(&sample_body("symlink_entry")).unwrap();
        std::os::unix::fs::symlink(&outside_file, entries_dir.join(symlink_key.as_str())).unwrap();
        let subdir_key = cache.key(&sample_body("subdir_entry")).unwrap();
        private_dirs(&entries_dir.join(subdir_key.as_str()));
        std::fs::write(entries_dir.join(subdir_key.as_str()).join("child"), b"x").unwrap();
        private_dirs(&entries_dir.join("custom-subdir"));
        std::fs::write(entries_dir.join("custom-subdir").join("data"), b"y").unwrap();

        // Foreign items inside `register-verdicts/` and `register-verdicts/<compiler>/`.
        private_dirs(
            &entries_dir
                .join(REGISTER_VERDICTS_DIR)
                .join("not-a-compiler"),
        );
        std::fs::write(
            entries_dir
                .join(REGISTER_VERDICTS_DIR)
                .join("not-a-compiler")
                .join("d".repeat(64)),
            b"32 0\n",
        )
        .unwrap();
        std::fs::write(compiler_path.join("README"), b"keep").unwrap();
        std::fs::write(compiler_path.join("A".repeat(64)), b"32 0\n").unwrap();
        std::os::unix::fs::symlink(&outside_file, compiler_path.join("e".repeat(64))).unwrap();
        private_dirs(&compiler_path.join("f".repeat(64)));

        // Sibling `<mcpu>` directory whose `register-verdicts` is a symlink to `outside/verdicts`.
        let sibling_arch = layout(&cache)[1].join("SpirvVulkan");
        private_dirs(&sibling_arch);
        std::os::unix::fs::symlink(
            outside.join("verdicts"),
            sibling_arch.join(REGISTER_VERDICTS_DIR),
        )
        .unwrap();

        let report = prune(&root, &cache.epoch, now + 90 * DAY);

        assert_eq!(
            report,
            PruneReport {
                removed_epochs: 0,
                removed_entries: 2,
                removed_temporaries: 0,
                failures: 0,
            }
        );
        assert!(!entries_dir.join(real_stale.as_str()).exists());
        assert!(!compiler_path.join(&real_stale_verdict).exists());
        for name in &foreign_files {
            assert!(entries_dir.join(name).is_file(), "{name} must stay");
        }
        assert!(entries_dir.join(symlink_key.as_str()).is_symlink());
        assert!(
            entries_dir
                .join(subdir_key.as_str())
                .join("child")
                .is_file()
        );
        assert!(entries_dir.join("custom-subdir").join("data").is_file());
        assert!(
            entries_dir
                .join(REGISTER_VERDICTS_DIR)
                .join("not-a-compiler")
                .join("d".repeat(64))
                .is_file()
        );
        assert!(compiler_path.join("README").is_file());
        assert!(compiler_path.join("A".repeat(64)).is_file());
        assert!(compiler_path.join("e".repeat(64)).is_symlink());
        assert!(compiler_path.join("f".repeat(64)).is_dir());
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"outside");
        assert!(outside_verdict.is_file());
        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::remove_dir_all(&outside);
    }

    /// Abandoned `EPOCH` temporaries in an epoch directory and abandoned verdict temporaries in
    /// `<mcpu>/register-verdicts/<compiler>/` are pruned once past [`TEMPORARY_MIN_AGE`], while the `EPOCH`
    /// sidecar itself (even past [`ENTRY_MIN_AGE`]), recent temporaries of live writers, symlinks under
    /// temporary names, and foreign `.tmp` files are never removed.
    ///
    /// Mutations, each red: skip pruning `epoch_dir` files in `prune_epoch_dir`; accept any `temporary_for`
    /// target instead of `EPOCH_SIDECAR` / `is_verdict_entry_name`.
    #[test]
    fn abandoned_epoch_and_verdict_temporaries_are_pruned_without_touching_live_or_foreign_ones() {
        let base = unique_tmp("prune-epoch-verdict-temps");
        let _ = std::fs::remove_dir_all(&base);
        let outside = unique_tmp("prune-epoch-verdict-outside");
        let _ = std::fs::remove_dir_all(&outside);
        private_dirs(&outside);
        let outside_file = outside.join("keep");
        std::fs::write(&outside_file, b"keep").unwrap();

        let now = SystemTime::now();
        let cache = open_under(&base, CodegenTarget::Nvptx);
        let root = base.join("ptx");
        let epoch_path = layout(&cache)[1].clone();
        let entries_dir = cache.dir().unwrap();
        let sidecar = epoch_path.join(EPOCH_SIDECAR);
        // Age `EPOCH` past `ENTRY_MIN_AGE` so a bug that treated `EPOCH` as an entry would delete it.
        set_mtime(&sidecar, now - ENTRY_MIN_AGE - 2 * DAY);

        let epoch_held = PrivateDir::open(&epoch_path).unwrap();
        let (stale_epoch_tmp, _) = epoch_held.create_temporary(EPOCH_SIDECAR).unwrap();
        let (live_epoch_tmp, _) = epoch_held.create_temporary(EPOCH_SIDECAR).unwrap();
        set_mtime(
            &epoch_path.join(&stale_epoch_tmp),
            now - 2 * TEMPORARY_MIN_AGE,
        );
        set_mtime(
            &epoch_path.join(&live_epoch_tmp),
            now - Duration::from_secs(60),
        );
        let symlink_epoch_tmp = format!("{EPOCH_SIDECAR}.8888.0.tmp");
        std::os::unix::fs::symlink(&outside_file, epoch_path.join(&symlink_epoch_tmp)).unwrap();
        let foreign_epoch_tmp = "notes.8888.1.tmp";
        write_aged(
            &epoch_path.join(foreign_epoch_tmp),
            2 * TEMPORARY_MIN_AGE,
            now,
        );

        let verdicts = cache.register_verdicts().unwrap();
        let compiler_name = verdict_compiler_dir(KernelCompiler {
            release: 13_020,
            compute_capability: (12, 0),
        });
        let compiler_dir = verdicts.open_dir(&compiler_name).unwrap();
        let compiler_path = entries_dir.join(REGISTER_VERDICTS_DIR).join(&compiler_name);
        let verdict_name = verdict_entry_name("probe-lowering");
        let (stale_verdict_tmp, _) = compiler_dir.create_temporary(&verdict_name).unwrap();
        let (live_verdict_tmp, _) = compiler_dir.create_temporary(&verdict_name).unwrap();
        set_mtime(
            &compiler_path.join(&stale_verdict_tmp),
            now - 2 * TEMPORARY_MIN_AGE,
        );
        set_mtime(
            &compiler_path.join(&live_verdict_tmp),
            now - Duration::from_secs(60),
        );
        let symlink_verdict_tmp = format!("{verdict_name}.8888.2.tmp");
        std::os::unix::fs::symlink(&outside_file, compiler_path.join(&symlink_verdict_tmp))
            .unwrap();
        let foreign_verdict_tmp = "notes.8888.3.tmp";
        write_aged(
            &compiler_path.join(foreign_verdict_tmp),
            2 * TEMPORARY_MIN_AGE,
            now,
        );

        let report = prune(&root, &cache.epoch, now);

        assert_eq!(
            report,
            PruneReport {
                removed_epochs: 0,
                removed_entries: 0,
                removed_temporaries: 2,
                failures: 0,
            }
        );
        assert!(
            sidecar.is_file(),
            "EPOCH sidecar itself must never be pruned"
        );
        assert!(
            !epoch_path.join(&stale_epoch_tmp).exists(),
            "abandoned EPOCH temporary must be pruned"
        );
        assert!(
            epoch_path.join(&live_epoch_tmp).is_file(),
            "recent EPOCH temporary of a live writer must stay"
        );
        assert!(epoch_path.join(&symlink_epoch_tmp).is_symlink());
        assert!(epoch_path.join(foreign_epoch_tmp).is_file());

        assert!(
            !compiler_path.join(&stale_verdict_tmp).exists(),
            "abandoned verdict temporary must be pruned"
        );
        assert!(
            compiler_path.join(&live_verdict_tmp).is_file(),
            "recent verdict temporary of a live writer must stay"
        );
        assert!(compiler_path.join(&symlink_verdict_tmp).is_symlink());
        assert!(compiler_path.join(foreign_verdict_tmp).is_file());
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"keep");

        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::remove_dir_all(&outside);
    }
}
