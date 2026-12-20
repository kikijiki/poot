//! The build-script half: resolve the sha, profile, features and compiler of the binary being built and export
//! them as `POOT_BUILD_SHA`, `POOT_BUILD_PROFILE`, `POOT_BUILD_FEATURES` (sorted, comma-separated, empty when
//! none) and `POOT_RUSTC_VERSION`. A benchmark runner refuses to measure when the profile is not `release`.
//!
//! Inside a git checkout the sha is the checkout's HEAD, with a `-dirty` suffix when a tracked build input
//! differs from HEAD; git is the only source of truth there. A build from a source export with no `.git`
//! supplies the sha in the `POOT_BUILD_SHA` environment variable instead. In a checkout that variable is only
//! cross-checked: a value that is not HEAD fails the build, so a stale exported variable cannot mislabel a
//! binary. With neither source the build fails: a binary with no known origin must not be benchmarked.
//! A sha must be 40 lowercase hex digits, optionally followed by `-dirty` (the harness enforces the same in
//! `result_contract.py`).
//!
//! Cargo reruns a build script for the inputs it declares, and judges a watched file by its time alone. Both the
//! watched paths and the sha belong to one checkout, so the checkout is an input too: `POOT_CHECKOUT_ROOT`, which
//! the repository's `.cargo/config.toml` sets to the checkout cargo runs in. Without it, several checkouts that
//! share a target directory got the identity of whichever built first (POOT-1686). [`emit`] fails when the variable
//! does not name the checkout it builds. It can only do so when cargo runs it: cargo started inside checkout A to
//! build checkout B (`--manifest-path`) reads A's config, and where A's build-script record is already in the target
//! directory the value is unchanged. Run cargo from inside the checkout being built.
//!
//! `harness/tests/test_build_sha.py` compiles this crate and runs [`emit`] against temporary checkouts, and
//! `scripts/check-cargo-freshness.sh` builds two checkouts into one target directory through cargo.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The root of the checkout cargo runs in (`[env]` of the repository's `.cargo/config.toml`).
const CHECKOUT_ROOT_VAR: &str = "POOT_CHECKOUT_ROOT";

/// Paths whose contents decide the binary. Also the paths cargo watches, so the `-dirty` suffix is
/// recomputed when one of them changes.
const BUILD_INPUTS: [&str; 4] = ["crates", "benchmarks/runners", "Cargo.toml", "Cargo.lock"];

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    // `--no-optional-locks` keeps read-only probes like `git status` from rewriting `.git/index`'s
    // stat cache during the build script (which would bump `.git/index`'s mtime after cargo's
    // fingerprint timestamp and make every build look dirty).
    let out = Command::new("git")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Why the build identity could not be resolved. The build script panics with this text; the crate keeps no
/// dependency, because it runs in every binary's build.
#[derive(Debug)]
enum BuildIdentityError {
    /// `POOT_CHECKOUT_ROOT` is absent.
    CheckoutRootUnset,
    /// A path could not be canonicalized.
    Resolve {
        /// The path that failed.
        path: PathBuf,
        /// Why it failed.
        source: std::io::Error,
    },
    /// The declared root is not the checkout being built.
    NotTheCheckout {
        /// The root the variable named.
        declared: PathBuf,
        /// The package cargo builds.
        manifest_dir: PathBuf,
    },
    /// The exported sha is not a sha.
    ExportedNotSha {
        /// The exported value.
        value: String,
    },
    /// The exported sha and the checkout disagree.
    ExportedDisagrees {
        /// The exported value.
        value: String,
        /// The checkout's sha.
        sha: String,
    },
    /// There is no checkout and no exported sha.
    NoSource,
}

impl std::fmt::Display for BuildIdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let remedy = "run cargo from inside the checkout being built, so that its .cargo/config.toml applies";
        match self {
            BuildIdentityError::CheckoutRootUnset => {
                write!(f, "{CHECKOUT_ROOT_VAR} is not set; {remedy}")
            }
            BuildIdentityError::Resolve { path, source } => {
                write!(f, "cannot resolve {}: {source}", path.display())
            }
            BuildIdentityError::NotTheCheckout {
                declared,
                manifest_dir,
            } => write!(
                f,
                "{CHECKOUT_ROOT_VAR}={} is not the checkout of {}; {remedy}",
                declared.display(),
                manifest_dir.display()
            ),
            BuildIdentityError::ExportedNotSha { value } => write!(
                f,
                "POOT_BUILD_SHA={value:?} is not 40 lowercase hex digits (optionally followed by -dirty)"
            ),
            BuildIdentityError::ExportedDisagrees { value, sha } => write!(
                f,
                "POOT_BUILD_SHA={value} disagrees with the checkout ({sha}); unset it, git is the source in a checkout"
            ),
            BuildIdentityError::NoSource => {
                f.write_str("the source is not in a git checkout and POOT_BUILD_SHA is not set")
            }
        }
    }
}

/// Refuses a build whose [`CHECKOUT_ROOT_VAR`] does not name the checkout being built: the git toplevel, or for
/// a source export a directory above the package. Cargo reruns this script for another checkout because that value
/// differs, so a build where it does not follow the checkout could keep another one's identity.
fn require_checkout_root(
    declared: Option<&Path>,
    manifest_dir: &Path,
    toplevel: Option<&Path>,
) -> Result<(), BuildIdentityError> {
    let canonical = |path: &Path| {
        path.canonicalize()
            .map_err(|source| BuildIdentityError::Resolve {
                path: path.to_path_buf(),
                source,
            })
    };
    let Some(declared) = declared else {
        return Err(BuildIdentityError::CheckoutRootUnset);
    };
    let root = canonical(declared)?;
    let own = match toplevel {
        Some(toplevel) => root == canonical(toplevel)?,
        None => canonical(manifest_dir)?.starts_with(&root),
    };
    if own {
        Ok(())
    } else {
        Err(BuildIdentityError::NotTheCheckout {
            declared: declared.to_path_buf(),
            manifest_dir: manifest_dir.to_path_buf(),
        })
    }
}

/// The checkout's state: its HEAD and whether a build input differs from it.
struct Checkout {
    head: String,
    dirty: bool,
}

/// Run in a binary's `build.rs`: resolve the identity of the build and export it as the compile-time
/// environment `build_identity!` reads.
pub fn emit() {
    println!("cargo:rerun-if-env-changed={CHECKOUT_ROOT_VAR}");
    println!("cargo:rerun-if-env-changed=POOT_BUILD_SHA");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let declared_root = std::env::var_os(CHECKOUT_ROOT_VAR).map(PathBuf::from);
    let toplevel = toplevel(&manifest_dir);
    require_checkout_root(declared_root.as_deref(), &manifest_dir, toplevel.as_deref())
        .unwrap_or_else(|reason| panic!("cannot determine the build sha: {reason}"));
    let exported = std::env::var("POOT_BUILD_SHA")
        .ok()
        .filter(|sha| !sha.trim().is_empty());

    let state = toplevel.as_deref().map(checkout);
    let sha = resolve_sha(state, exported.as_deref())
        .unwrap_or_else(|reason| panic!("cannot determine the build sha: {reason}"));
    println!("cargo:rustc-env=POOT_BUILD_SHA={sha}");

    let profile = cargo_variable("PROFILE");
    println!("cargo:rustc-env=POOT_BUILD_PROFILE={profile}");
    println!(
        "cargo:rustc-env=POOT_BUILD_FEATURES={}",
        enabled_features(std::env::vars())
    );
    println!(
        "cargo:rustc-env=POOT_RUSTC_VERSION={}",
        rustc_version(&cargo_variable("RUSTC"))
    );
}

/// A variable cargo sets for every build script; its absence means this is not running under cargo.
fn cargo_variable(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("cargo sets {name} for a build script"))
}

/// The package's enabled features, from cargo's `CARGO_FEATURE_<NAME>` variables: lowercase with `_` for `-`,
/// sorted, comma-separated.
fn enabled_features(vars: impl Iterator<Item = (String, String)>) -> String {
    let mut features: Vec<String> = vars
        .filter_map(|(name, _)| {
            name.strip_prefix("CARGO_FEATURE_")
                .map(|feature| feature.to_lowercase())
        })
        .collect();
    features.sort();
    features.join(",")
}

/// `rustc --version` of the compiler cargo builds this package with.
fn rustc_version(rustc: &str) -> String {
    let out = Command::new(rustc)
        .arg("--version")
        .output()
        .unwrap_or_else(|error| panic!("cannot run {rustc} --version: {error}"));
    assert!(out.status.success(), "{rustc} --version failed");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn is_sha(value: &str) -> bool {
    let hex = value.strip_suffix("-dirty").unwrap_or(value);
    hex.len() == 40 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The sha to embed, from the checkout when there is one and from the exported variable otherwise.
fn resolve_sha(
    checkout: Option<Checkout>,
    exported: Option<&str>,
) -> Result<String, BuildIdentityError> {
    let exported = exported.map(str::trim);
    if let Some(value) = exported
        && !is_sha(value)
    {
        return Err(BuildIdentityError::ExportedNotSha {
            value: value.to_string(),
        });
    }
    match (checkout, exported) {
        (Some(Checkout { head, dirty }), exported) => {
            let sha = if dirty {
                format!("{head}-dirty")
            } else {
                head.clone()
            };
            match exported {
                Some(value) if value != sha && value != head => {
                    Err(BuildIdentityError::ExportedDisagrees {
                        value: value.to_string(),
                        sha,
                    })
                }
                _ => Ok(sha),
            }
        }
        (None, Some(value)) => Ok(value.to_string()),
        (None, None) => Err(BuildIdentityError::NoSource),
    }
}

/// The root of the git checkout holding `manifest_dir`, or `None` outside one (a source export).
fn toplevel(manifest_dir: &Path) -> Option<PathBuf> {
    git(manifest_dir, &["rev-parse", "HEAD"])?;
    Some(PathBuf::from(
        git(manifest_dir, &["rev-parse", "--show-toplevel"])
            .expect("git cannot name the toplevel of a git checkout"),
    ))
}

/// Resolve a git-internal path (`HEAD`, `index`, `packed-refs`, `refs/...`) relative to `root`.
/// In a linked worktree `git rev-parse --git-path` returns an absolute path (`Path::join` keeps it); in a
/// primary checkout it returns a path relative to `root`.
fn git_path(root: &Path, name: &str) -> Option<PathBuf> {
    git(root, &["rev-parse", "--git-path", name]).map(|file| root.join(file))
}

/// Nearest existing ancestor directory of `loose` inside `refs_dir` (never walking above `refs_dir` into
/// `.git`, which holds `objects/`). Watching that directory catches creation of a new loose ref while keeping
/// a packed checkout fresh on repeated builds.
fn packed_ref_anchor(loose: &Path, refs_dir: &Path) -> Option<PathBuf> {
    let mut cur = loose.parent();
    while let Some(dir) = cur {
        if !dir.starts_with(refs_dir) {
            break;
        }
        if dir.exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// Every path that determines `HEAD` and `dirty` for `root`, watched by both cargo and compile caches
/// (such as `kache`'s hermetic build-script cache, which keys cached `build.rs` outputs solely by declared
/// `rerun-if-changed` paths and `rerun-if-env-changed` variables).
fn checkout_watch_paths(root: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(head_file) = git_path(root, "HEAD") {
        paths.push(head_file);
    }
    if let Some(sym) = git(root, &["symbolic-ref", "-q", "HEAD"])
        && let Some(loose) = git_path(root, &sym)
    {
        if loose.exists() {
            // A loose ref strictly shadows `packed-refs`; deleting it on `git pack-refs` invalidates the
            // watch and re-enters the packed branch below.
            paths.push(loose);
        } else {
            if let Some(packed) = git_path(root, "packed-refs")
                && packed.exists()
            {
                paths.push(packed);
            }
            if let Some(refs_dir) = git_path(root, "refs")
                && let Some(anchor) = packed_ref_anchor(&loose, &refs_dir)
            {
                paths.push(anchor);
            }
        }
    }
    // `git status --porcelain` compares HEAD, the index, and the working tree; watching `index` ensures
    // staging or unstaging (`git add` / `git reset`) invalidates cargo and build-script caches even when
    // working-tree files match HEAD.
    if let Some(index) = git_path(root, "index")
        && index.exists()
    {
        paths.push(index);
    }
    for input in BUILD_INPUTS {
        paths.push(root.join(input));
    }
    paths
}

/// The state of the checkout at `root`, watching every file it is read from.
fn checkout(root: &Path) -> Checkout {
    let head = git(root, &["rev-parse", "HEAD"]).expect("git cannot name HEAD in a git checkout");

    for path in checkout_watch_paths(root) {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let mut status = vec!["status", "--porcelain", "--untracked-files=no", "--"];
    status.extend(BUILD_INPUTS);
    // It is a checkout: failing to read its state is an error, never a fall back to the variable.
    let dirty = !git(root, &status)
        .expect("git status failed in a git checkout")
        .is_empty();
    Checkout { head, dirty }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_repo(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "poot-build-identity-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("crates")).unwrap();
        std::fs::create_dir_all(dir.join("benchmarks/runners")).unwrap();
        std::fs::write(dir.join("benchmarks/runners/keep"), "").unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[workspace]\n").unwrap();
        std::fs::write(dir.join("Cargo.lock"), "").unwrap();
        std::fs::write(dir.join("crates/lib.rs"), "// v1\n").unwrap();
        let run_git = |args: &[&str]| {
            let out = Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args([
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@t",
                    "-c",
                    "commit.gpgsign=false",
                ])
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run_git(&["init", "-q"]);
        run_git(&["add", "-A"]);
        run_git(&["commit", "-q", "-m", "init"]);
        dir
    }

    #[test]
    fn checkout_watches_packed_refs_and_index_without_missing_loose_ref() {
        let dir = temp_repo("packed");
        let loose_watches = checkout_watch_paths(&dir);
        assert!(
            loose_watches.iter().any(|p| p.ends_with("index")),
            "loose checkout must watch git index: {loose_watches:?}"
        );
        assert!(
            loose_watches.iter().all(|p| p.exists()),
            "every watched path in a loose checkout must exist: {loose_watches:?}"
        );

        let pack = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["pack-refs", "--all"])
            .output()
            .expect("git pack-refs");
        assert!(pack.status.success());

        let packed_watches = checkout_watch_paths(&dir);
        assert!(
            packed_watches.iter().any(|p| p.ends_with("packed-refs")),
            "packed checkout must watch packed-refs: {packed_watches:?}"
        );
        assert!(
            packed_watches.iter().any(|p| p.ends_with("index")),
            "packed checkout must watch git index: {packed_watches:?}"
        );
        assert!(
            packed_watches.iter().all(|p| p.exists()),
            "packed checkout must not watch a missing loose ref file: {packed_watches:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn linked_worktree_watches_common_packed_refs_and_worktree_index() {
        let repo = temp_repo("wt-main");
        let wt = repo.with_file_name(format!(
            "{}-wt",
            repo.file_name().unwrap().to_string_lossy()
        ));
        let _ = std::fs::remove_dir_all(&wt);
        let out = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["branch", "packed-br"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let out = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["pack-refs", "--all"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let out = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["worktree", "add", "-q"])
            .arg(&wt)
            .arg("packed-br")
            .output()
            .unwrap();
        assert!(out.status.success());

        let watches = checkout_watch_paths(&wt);
        assert!(
            watches.iter().any(|p| p.ends_with("packed-refs")),
            "{watches:?}"
        );
        assert!(
            watches
                .iter()
                .any(|p| p.ends_with("index") && p.to_string_lossy().contains("worktrees")),
            "linked worktree must watch its own worktree index: {watches:?}"
        );
        assert!(watches.iter().all(|p| p.exists()), "{watches:?}");

        let _ = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["worktree", "remove", "--force"])
            .arg(&wt)
            .output();
        let _ = std::fs::remove_dir_all(&repo);
    }
}
