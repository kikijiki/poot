//! Process-level contract tests for the `pootc` rustc driver.

use poot_test_util::contained_child::ContainChild;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, OnceLock};

static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// `CARGO_BIN_EXE_pootc`, read at runtime for the same reason as [`poot_test_util::manifest_dir`].
fn pootc_exe() -> &'static str {
    static EXE: OnceLock<String> = OnceLock::new();
    EXE.get_or_init(|| {
        std::env::var("CARGO_BIN_EXE_pootc")
            .expect("CARGO_BIN_EXE_pootc must be set by cargo for test binaries")
    })
    .as_str()
}

/// Build `poot-kernel-intrinsics` from this checkout and return its `.rmeta` path (cargo builds rlibs without
/// embedded metadata, so the metadata a `--crate-type lib` compile reads lives in the `.rmeta`), memoized for the process
/// (every `pootc_command` needs `--extern poot_kernel_intrinsics=...`; kernel sources depend on it instead
/// of redeclaring their own intrinsic stubs, card 531c). The target directory is keyed by the checkout so
/// no other worktree's build lands in a shared slot target dir (mirrors `macro_kernel.rs`'s
/// `build_proc_macro`).
fn kernel_intrinsics_rmeta() -> &'static Path {
    static RLIB: OnceLock<PathBuf> = OnceLock::new();
    RLIB.get_or_init(|| {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let manifest_dir = poot_test_util::manifest_dir();
        let mut checkout = DefaultHasher::new();
        manifest_dir.hash(&mut checkout);
        let target_dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("kernel-intrinsics-{:016x}", checkout.finish()));
        let output = Command::new(env!("CARGO"))
            .args([
                "build",
                "--locked",
                "--message-format=json-render-diagnostics",
            ])
            .arg("--manifest-path")
            .arg(manifest_dir.join("../poot-kernel-intrinsics/Cargo.toml"))
            .arg("--target-dir")
            .arg(&target_dir)
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .output()
            .expect("run cargo to build poot-kernel-intrinsics");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "building poot-kernel-intrinsics failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        let libraries: Vec<PathBuf> = stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|message| message["reason"] == "compiler-artifact")
            .filter(|message| message["target"]["name"] == "poot_kernel_intrinsics")
            .filter(|message| message["target"]["kind"] == serde_json::json!(["lib"]))
            .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
            .filter_map(|name| name.as_str().map(PathBuf::from))
            .filter(|path| path.extension().is_some_and(|ext| ext == "rmeta"))
            .collect();
        let [library] = libraries.as_slice() else {
            panic!(
                "cargo reported {} rmeta files for poot-kernel-intrinsics, wanted exactly one: {libraries:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
                libraries.len()
            );
        };
        library.clone()
    })
}

/// `--extern poot_kernel_intrinsics=<rmeta>`, appended to every pootc invocation that compiles a kernel
/// source (they all depend on the crate now; card 531c).
fn kernel_intrinsics_extern() -> String {
    format!(
        "poot_kernel_intrinsics={}",
        kernel_intrinsics_rmeta().display()
    )
}

struct TestDir(PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "pootc-probe-{label}-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&path).expect("create isolated pootc test directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn kernel(stem: &str) -> PathBuf {
    poot_test_util::manifest_dir()
        .join("tests/kernels")
        .join(format!("{stem}.rs"))
}

fn run_pootc(
    source: &Path,
    work: &TestDir,
    kernel_out: Option<&Path>,
    llc: Option<&Path>,
) -> Output {
    run_pootc_with(source, work, kernel_out, llc, None, &[])
}

fn run_pootc_with(
    source: &Path,
    work: &TestDir,
    kernel_out: Option<&Path>,
    llc: Option<&Path>,
    host_out: Option<&Path>,
    environment: &[(&str, &str)],
) -> Output {
    pootc_command(source, work, kernel_out, llc, host_out, environment)
        .output()
        .expect("run pootc")
}

fn pootc_command(
    source: &Path,
    work: &TestDir,
    kernel_out: Option<&Path>,
    llc: Option<&Path>,
    host_out: Option<&Path>,
    environment: &[(&str, &str)],
) -> Command {
    let mut command = Command::new(pootc_exe());
    command.contained();
    command
        // 2021 (uniform paths): kernel sources `use poot_kernel_intrinsics::...;` without a leading
        // `extern crate` (card 531c); the pre-2018 default edition rejects that as an unresolved import.
        .args(["--edition", "2021", "--crate-type", "lib"])
        .arg(source)
        .arg("-o")
        .arg(host_out.unwrap_or(&work.path().join("host.rlib")))
        .arg("--extern")
        .arg(kernel_intrinsics_extern())
        .env_remove("POOT_KERNEL_OUT")
        .env_remove("POOT_LLC")
        .env_remove("POOTC_TEST_FAIL_AFTER_FIRST_PUBLISH")
        .env_remove("POOTC_TEST_FAIL_FIRST_ROLLBACK_RESTORE");
    if let Some(out) = kernel_out {
        command.env("POOT_KERNEL_OUT", out);
    }
    if let Some(llc) = llc {
        command.env("POOT_LLC", llc);
    }
    command.envs(environment.iter().copied());
    command
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_no_success_manifest(out: &Path) {
    assert!(
        !out.join("pootc-artifacts.txt").is_file(),
        "failed pootc invocation must not publish a success manifest in {}",
        out.display()
    );
}

fn assert_no_kernel_artifacts(out: &Path, source_names: &[&str]) {
    for source_name in source_names {
        for extension in ["kir.json", "spv", "ptx"] {
            let artifact = out.join(format!("{source_name}.{extension}"));
            assert!(
                !artifact.exists(),
                "failed pootc invocation published partial artifact {}",
                artifact.display()
            );
        }
    }
    assert_no_success_manifest(out);
    assert_no_internal_directories(out);
}

fn assert_no_internal_directories(out: &Path) {
    let internal: Vec<_> = std::fs::read_dir(out)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with(".pootc-stage-") || name.starts_with(".pootc-recovery-")
        })
        .collect();
    assert!(
        internal.is_empty(),
        "pootc staging/recovery directories leaked: {internal:?}"
    );
}

fn artifact_bytes(out: &Path, source_names: &[&str]) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    for source_name in source_names {
        for extension in ["kir.json", "spv", "ptx"] {
            let name = format!("{source_name}.{extension}");
            files.push((
                name.clone(),
                std::fs::read(out.join(&name)).unwrap_or_else(|error| {
                    panic!("read artifact {}: {error}", out.join(name).display())
                }),
            ));
        }
    }
    files.push((
        "pootc-artifacts.txt".to_string(),
        std::fs::read(out.join("pootc-artifacts.txt")).expect("read pootc manifest"),
    ));
    files
}

fn assert_artifact_bytes(out: &Path, expected: &[(String, Vec<u8>)]) {
    for (name, bytes) in expected {
        assert_eq!(
            std::fs::read(out.join(name)).unwrap_or_else(|error| {
                panic!("read artifact {}: {error}", out.join(name).display())
            }),
            *bytes,
            "artifact {name} changed"
        );
    }
}

#[test]
fn valid_kernel_import_only_succeeds_without_artifacts() {
    let work = TestDir::new("import-only");
    let output = run_pootc(&kernel("add"), &work, None, None);
    let stderr = stderr(&output);

    assert!(output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("found 1 kernel(s)")
            && stderr.contains("__poot_kernel_add: imported -> Body { 3 params")
            && stderr.contains("import-only success"),
        "pootc should discover and import the kernel without requesting artifacts; stderr:\n{stderr}"
    );
    assert_no_kernel_artifacts(work.path(), &["add"]);
}

#[test]
fn rejection_fixtures_exit_nonzero_with_named_diagnostics_and_no_manifest() {
    let cases = [
        ("reject", "__poot_kernel_bad", "helper"),
        ("reject_rev", "__poot_kernel_rev", "`.rev()`/`.step_by()`"),
        // Card 531c SC-004 (R468-009): a kernel-local `fn workgroup_barrier()` is not the shared
        // `poot_kernel_intrinsics` declaration, so pootc rejects the call as an ordinary (unsupported)
        // function call rather than silently lowering it as the workgroup-barrier terminator. Mutation:
        // revert the importer to recognize an intrinsic by the callee's last path segment again
        // (`kernel_intrinsic_name` -> `callee_last_seg` in `thread_index_axis`/the workgroup-barrier
        // match in `crates/pootc/src/import.rs`); this fixture then wrongly imports and the row goes red.
        (
            "fake_workgroup_barrier",
            "__poot_kernel_fake_workgroup_barrier",
            "workgroup_barrier",
        ),
        // POOT-1237 (R2-L03-008): the launch is a declaration, never inferred. An LDS array nobody declared,
        // one accessed as another element type than it was declared with, and a lane index with no declared
        // workgroup shape are each a named rejection. Mutation: have the importer size an undeclared array
        // from the workgroup width again (or default the shape), and the matching row imports and goes red.
        (
            "lds_undeclared",
            "__poot_kernel_lds_undeclared",
            "workgroup-local array 0 is used but not declared",
        ),
        (
            "lds_type_mismatch",
            "__poot_kernel_lds_type_mismatch",
            "workgroup-local array 0 is declared U32 but accessed as F32",
        ),
        (
            "workgroup_undeclared",
            "__poot_kernel_workgroup_undeclared",
            "needs a declared workgroup shape",
        ),
        // POOT-1237 (R2-L03-007): iterator plumbing is recognized by the `core` item's exact path, never by a
        // word in a type's name. Mutation: match `Range`/`Option`/`Iter` by substring in
        // `is_iter_support_ty` again; the local is mapped to nothing and this row no longer names the type.
        (
            "range_like_type",
            "__poot_kernel_range_like_type",
            "RangeOptionIter",
        ),
    ];
    for (fixture, kernel_name, reason) in cases {
        let work = TestDir::new(fixture);
        let output = run_pootc(&kernel(fixture), &work, Some(work.path()), None);
        let stderr = stderr(&output);

        assert!(
            !output.status.success(),
            "{fixture} must fail the pootc process; stderr:\n{stderr}"
        );
        assert!(
            stderr.contains("error[pootc::kernel-import]")
                && stderr.contains(kernel_name)
                && stderr.contains("unsupported in kernel")
                && stderr.contains(reason),
            "{fixture} should have a named import diagnostic; stderr:\n{stderr}"
        );
        assert_no_success_manifest(work.path());
    }
}

/// POOT-1237 (R2-L03-008): a kernel's workgroup shape and workgroup-local arrays are exactly what it declared,
/// including a 2-D workgroup and arrays of different element types and lengths.
///
/// Mutation: read `declare_lds` as `f32` regardless of its type argument, or fix every array's length to the
/// first one's; the declared `u32`/32 and `f32`/16 arrays no longer come back.
#[test]
fn a_declared_launch_is_the_launch_of_the_imported_body() {
    let work = TestDir::new("declared-launch");
    let output = run_pootc(&kernel("declare_launch"), &work, Some(work.path()), None);
    let stderr = stderr(&output);
    assert!(output.status.success(), "stderr:\n{stderr}");
    let json = std::fs::read_to_string(work.path().join("declare_launch.kir.json"))
        .unwrap_or_else(|error| panic!("declare_launch.kir.json: {error}\nstderr:\n{stderr}"));
    let body: poot_kernel_ir::Body = serde_json::from_str(&json).expect("the staged Body parses");
    assert_eq!(body.workgroup_size, [8, 4, 1]);
    let arrays: Vec<_> = body
        .workgroup_locals
        .iter()
        .map(|array| (array.elem_ty.clone(), array.len))
        .collect();
    assert_eq!(
        arrays,
        [(poot_kernel_ir::Ty::U32, 32), (poot_kernel_ir::Ty::F32, 16)]
    );
}

#[test]
fn mixed_valid_invalid_module_publishes_nothing() {
    let work = TestDir::new("mixed");
    let output = run_pootc(
        &kernel("mixed_valid_invalid"),
        &work,
        Some(work.path()),
        None,
    );
    let stderr = stderr(&output);

    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("error[pootc::kernel-import]")
            && stderr.contains("__poot_kernel_bad_sibling")
            && stderr.contains("unsupported_helper"),
        "invalid sibling should be named; stderr:\n{stderr}"
    );
    assert_no_kernel_artifacts(work.path(), &["good", "bad_sibling"]);
}

#[test]
fn invalid_output_directory_exits_nonzero_without_manifest() {
    let work = TestDir::new("invalid-output");
    let not_directory = work.path().join("not-a-directory");
    std::fs::write(&not_directory, "occupied").unwrap();
    let output = run_pootc(&kernel("add"), &work, Some(&not_directory), None);
    let stderr = stderr(&output);

    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("error[pootc::artifact-publication]")
            && stderr.contains("POOT_KERNEL_OUT")
            && stderr.contains("not a directory"),
        "invalid output path should have a named publication diagnostic; stderr:\n{stderr}"
    );
    assert_eq!(std::fs::read_to_string(&not_directory).unwrap(), "occupied");
}

#[test]
fn backend_lowering_failure_exits_nonzero_and_publishes_nothing() {
    let work = TestDir::new("lowering-failure");
    let missing_llc = work.path().join("llc-does-not-exist");
    let output = run_pootc(&kernel("add"), &work, Some(work.path()), Some(&missing_llc));
    let stderr = stderr(&output);

    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("error[pootc::backend-lowering]")
            && stderr.contains("__poot_kernel_add")
            && stderr.contains("backend spirv-vulkan")
            && stderr.contains("No such file or directory"),
        "backend failure should name its class, kernel, and backend; stderr:\n{stderr}"
    );
    assert_no_kernel_artifacts(work.path(), &["add"]);
}

#[test]
fn unusable_manifest_destination_keeps_prior_state_and_publishes_no_artifacts() {
    let work = TestDir::new("manifest-destination");
    let manifest_destination = work.path().join("pootc-artifacts.txt");
    std::fs::create_dir(&manifest_destination).unwrap();
    let sentinel = manifest_destination.join("sentinel");
    std::fs::write(&sentinel, "prior state").unwrap();
    let output = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    let stderr = stderr(&output);

    assert!(!output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("error[pootc::artifact-publication]")
            && stderr.contains("pootc-artifacts.txt")
            && stderr.contains("not a replaceable file"),
        "manifest publication failure should be named; stderr:\n{stderr}"
    );
    assert_eq!(std::fs::read_to_string(sentinel).unwrap(), "prior state");
    assert_no_kernel_artifacts(work.path(), &["add"]);
}

#[test]
fn requested_artifact_set_succeeds_and_is_complete() {
    let work = TestDir::new("artifact-success");
    let output = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    let stderr = stderr(&output);

    assert!(output.status.success(), "stderr:\n{stderr}");
    for extension in ["kir.json", "spv", "ptx"] {
        assert!(
            work.path().join(format!("add.{extension}")).is_file(),
            "successful requested set is missing add.{extension}"
        );
    }
    let manifest = std::fs::read_to_string(work.path().join("pootc-artifacts.txt"))
        .expect("successful requested set has a manifest");
    assert!(manifest.lines().any(|line| line == "add.spv"));
    assert!(stderr.contains("published 1 kernel(s) and pootc-artifacts.txt"));
    assert!(manifest.lines().any(|line| line == "add.kir.json"));
}

#[test]
fn host_only_crate_succeeds_without_kernel_manifest() {
    let work = TestDir::new("host-only");
    let output = run_pootc(&kernel("host_only"), &work, Some(work.path()), None);
    let stderr = stderr(&output);

    assert!(output.status.success(), "stderr:\n{stderr}");
    assert!(
        stderr.contains("no #[kernel] functions found; host compilation only"),
        "host-only mode should be explicit; stderr:\n{stderr}"
    );
    assert!(work.path().join("host.rlib").is_file());
    assert_no_success_manifest(work.path());
}

#[test]
fn late_host_output_failure_publishes_nothing_and_preserves_prior_set_byte_for_byte() {
    let work = TestDir::new("late-host-failure");
    let initial = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    assert!(initial.status.success(), "stderr:\n{}", stderr(&initial));
    let prior = artifact_bytes(work.path(), &["add"]);

    let missing_host_parent = work.path().join("missing-host-parent/host.rlib");
    let failed = run_pootc_with(
        &kernel("scale"),
        &work,
        Some(work.path()),
        None,
        Some(&missing_host_parent),
        &[],
    );
    let failed_stderr = stderr(&failed);

    assert!(!failed.status.success(), "stderr:\n{failed_stderr}");
    assert!(
        failed_stderr.contains("couldn't create") || failed_stderr.contains("No such file"),
        "rustc should fail while writing the late host output; stderr:\n{failed_stderr}"
    );
    assert_artifact_bytes(work.path(), &prior);
    for extension in ["kir.json", "spv", "ptx"] {
        assert!(!work.path().join(format!("scale.{extension}")).exists());
    }
    assert_no_internal_directories(work.path());
}

#[test]
fn successful_host_only_reuse_clears_prior_owned_set() {
    let work = TestDir::new("host-only-reuse");
    let initial = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    assert!(initial.status.success(), "stderr:\n{}", stderr(&initial));

    let host_only = run_pootc(&kernel("host_only"), &work, Some(work.path()), None);
    let host_stderr = stderr(&host_only);
    assert!(host_only.status.success(), "stderr:\n{host_stderr}");
    assert!(host_stderr.contains("host-only success cleared prior kernel outputs"));
    assert_no_kernel_artifacts(work.path(), &["add"]);
}

#[test]
fn successful_reduced_set_reuse_removes_stale_entries_and_files() {
    let work = TestDir::new("reduced-set-reuse");
    let initial = run_pootc(&kernel("two_valid"), &work, Some(work.path()), None);
    assert!(initial.status.success(), "stderr:\n{}", stderr(&initial));
    for source_name in ["add", "scale"] {
        for extension in ["kir.json", "spv", "ptx"] {
            assert!(
                work.path()
                    .join(format!("{source_name}.{extension}"))
                    .is_file()
            );
        }
    }
    let initial_manifest =
        std::fs::read_to_string(work.path().join("pootc-artifacts.txt")).unwrap();
    assert!(initial_manifest.contains("add") && initial_manifest.contains("scale"));

    let reduced = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    let reduced_stderr = stderr(&reduced);
    assert!(reduced.status.success(), "stderr:\n{reduced_stderr}");
    for extension in ["kir.json", "spv", "ptx"] {
        assert!(work.path().join(format!("add.{extension}")).is_file());
        assert!(!work.path().join(format!("scale.{extension}")).exists());
    }
    let manifest = std::fs::read_to_string(work.path().join("pootc-artifacts.txt")).unwrap();
    assert!(manifest.lines().any(|line| line == "add.spv"));
    assert!(
        !manifest.contains("scale"),
        "stale manifest entry remained:\n{manifest}"
    );
    assert_no_internal_directories(work.path());
}

#[test]
fn normal_binary_ignores_removed_publication_fault_environment_variables() {
    let work = TestDir::new("removed-fault-environment");
    let initial = run_pootc(&kernel("add"), &work, Some(work.path()), None);
    assert!(initial.status.success(), "stderr:\n{}", stderr(&initial));

    let scaled = run_pootc_with(
        &kernel("scale"),
        &work,
        Some(work.path()),
        None,
        None,
        &[
            ("POOTC_TEST_FAIL_AFTER_FIRST_PUBLISH", "1"),
            ("POOTC_TEST_FAIL_FIRST_ROLLBACK_RESTORE", "1"),
        ],
    );
    let scaled_stderr = stderr(&scaled);
    assert!(
        scaled.status.success(),
        "removed test variables must not alter the production binary; stderr:\n{scaled_stderr}"
    );
    for extension in ["kir.json", "spv", "ptx"] {
        assert!(!work.path().join(format!("add.{extension}")).exists());
        assert!(work.path().join(format!("scale.{extension}")).is_file());
    }
    let manifest = std::fs::read_to_string(work.path().join("pootc-artifacts.txt")).unwrap();
    assert!(manifest.lines().any(|line| line == "scale.spv"));
    assert!(!manifest.contains("add"));
    assert_no_internal_directories(work.path());
}

#[test]
fn concurrent_publishers_never_leave_mixed_artifact_sets() {
    let work = TestDir::new("concurrent-publication");

    for round in 0..12 {
        let out = work.path().join(format!("round-{round}"));
        std::fs::create_dir(&out).unwrap();
        let barrier = Arc::new(Barrier::new(3));
        let run = |mut command: Command, barrier: Arc<Barrier>| {
            std::thread::spawn(move || {
                barrier.wait();
                command.output().expect("run concurrent pootc publisher")
            })
        };
        let add_host = work.path().join(format!("add-{round}.rlib"));
        let scale_host = work.path().join(format!("scale-{round}.rlib"));
        let add = run(
            pootc_command(
                &kernel("add"),
                &work,
                Some(&out),
                None,
                Some(&add_host),
                &[],
            ),
            Arc::clone(&barrier),
        );
        let scale = run(
            pootc_command(
                &kernel("scale"),
                &work,
                Some(&out),
                None,
                Some(&scale_host),
                &[],
            ),
            Arc::clone(&barrier),
        );
        barrier.wait();
        let add = add.join().expect("join add publisher");
        let scale = scale.join().expect("join scale publisher");
        assert!(
            add.status.success(),
            "round {round} add stderr:\n{}",
            stderr(&add)
        );
        assert!(
            scale.status.success(),
            "round {round} scale stderr:\n{}",
            stderr(&scale)
        );

        let manifest = std::fs::read_to_string(out.join("pootc-artifacts.txt")).unwrap();
        let owns_add = manifest.lines().any(|line| line == "add.spv");
        let owns_scale = manifest.lines().any(|line| line == "scale.spv");
        assert_ne!(
            owns_add, owns_scale,
            "round {round} manifest must describe exactly one winning set:\n{manifest}"
        );
        for extension in ["kir.json", "spv", "ptx"] {
            assert_eq!(
                out.join(format!("add.{extension}")).is_file(),
                owns_add,
                "round {round} add files disagree with manifest"
            );
            assert_eq!(
                out.join(format!("scale.{extension}")).is_file(),
                owns_scale,
                "round {round} scale files disagree with manifest"
            );
        }
        assert_no_internal_directories(&out);
        let unexpected: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .flatten()
            .filter(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name != "pootc-artifacts.txt"
                    && !name.starts_with("add.")
                    && !name.starts_with("scale.")
            })
            .collect();
        assert!(
            unexpected.is_empty(),
            "round {round} left lock/private debris: {unexpected:?}"
        );
    }
}
