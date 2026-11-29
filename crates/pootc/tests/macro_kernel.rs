//! Verify the `#[kernel]` attribute end to end: a kernel authored with `#[kernel] fn add(..)` is renamed
//! by the macro into `__poot_kernel_add`, which `pootc` discovers, imports, and compiles to a dispatchable
//! SPIR-V module that runs on the GPU. The proc-macro artifact is wired in via `--extern`.

use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_test_util::contained_child::ContainChild;
use std::collections::hash_map::DefaultHasher;
use std::env::consts::DLL_EXTENSION;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

use poot_kernel_ir::Body;
use poot_wgpu_runtime::{KernelBuffer, WgpuContext};

/// `<manifest dir>/<rel>`, leaked to `&'static str` to match the call-site type these tests need
/// (`concat!(env!(...), ..)`'s old return type); test binaries exit after the process runs, so the leak is
/// bounded and cheap.
fn manifest_path(rel: &str) -> &'static str {
    Box::leak(format!("{}/{rel}", poot_test_util::manifest_dir().display()).into_boxed_str())
}

/// `CARGO_BIN_EXE_pootc`, read at runtime for the same reason as [`poot_test_util::manifest_dir`].
fn pootc_exe() -> &'static str {
    static EXE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    EXE.get_or_init(|| {
        std::env::var("CARGO_BIN_EXE_pootc")
            .expect("CARGO_BIN_EXE_pootc must be set by cargo for test binaries")
    })
    .as_str()
}

/// Build `poot-kernel-attr` from this checkout and return the proc-macro library cargo reports for it.
///
/// The target directory is keyed by the checkout, so no other worktree's build lands in it: slot target
/// directories are shared, and picking `libpoot_kernel_attr-*` out of a shared `deps/` by mtime can link
/// another worktree's stale proc-macro. The path is the `filenames` entry of the package's
/// `compiler-artifact` message; a build that fails, or reports no or several proc-macro libraries, fails the
/// test with cargo's output.
fn build_proc_macro() -> PathBuf {
    let manifest_dir = poot_test_util::manifest_dir();
    let mut checkout = DefaultHasher::new();
    manifest_dir.hash(&mut checkout);
    let target_dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("kernel-attr-{:016x}", checkout.finish()));
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args([
        "build",
        "--locked",
        "--message-format=json-render-diagnostics",
    ])
    .arg("--manifest-path")
    .arg(manifest_dir.join("../poot-kernel-attr/Cargo.toml"))
    .arg("--target-dir")
    .arg(&target_dir)
    // A lint wrapper has no business in a support build.
    .env_remove("RUSTC_WORKSPACE_WRAPPER");
    let output = cmd.output().expect("run cargo to build poot-kernel-attr");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "building poot-kernel-attr failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );

    let libraries: Vec<PathBuf> = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| message["reason"] == "compiler-artifact")
        .filter(|message| message["target"]["name"] == "poot_kernel_attr")
        .filter(|message| message["target"]["kind"] == serde_json::json!(["proc-macro"]))
        .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
        .filter_map(|name| name.as_str().map(PathBuf::from))
        .filter(|path| path.extension().is_some_and(|ext| ext == DLL_EXTENSION))
        .collect();
    let [library] = libraries.as_slice() else {
        panic!(
            "cargo reported {} proc-macro libraries for poot-kernel-attr, wanted exactly one: {libraries:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            libraries.len()
        );
    };
    library.clone()
}

/// Build `poot-kernel-intrinsics` from this checkout and return its `.rmeta` path (cargo builds rlibs without
/// embedded metadata, so the metadata a `--crate-type lib` compile reads lives in the `.rmeta`): `add_macro.rs` calls
/// `poot_kernel_intrinsics::thread_index` (card 531c), which needs `--extern` alongside the proc-macro.
fn build_kernel_intrinsics_rmeta() -> PathBuf {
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
}

#[test]
fn kernel_attribute_is_discovered_by_pootc() {
    let exe = PathBuf::from(pootc_exe());
    let pm = build_proc_macro();
    let intrinsics = build_kernel_intrinsics_rmeta();

    let kernel = manifest_path("tests/kernels/add_macro.rs");
    let out_dir = std::env::temp_dir().join("pootc-macro-add");
    std::fs::create_dir_all(&out_dir).unwrap();
    let output = Command::new(&exe)
        .contained()
        .args(["--edition", "2021", "--crate-type", "lib", kernel, "-o"])
        .arg(out_dir.join("add.out"))
        .arg("--extern")
        .arg(format!("poot_kernel_attr={}", pm.display()))
        .arg("--extern")
        .arg(format!("poot_kernel_intrinsics={}", intrinsics.display()))
        .env("POOT_KERNEL_OUT", &out_dir)
        .output()
        .expect("run pootc");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        stderr.contains("found 1 kernel(s)")
            && stderr.contains("__poot_kernel_add: imported -> Body { 3 params"),
        "the #[kernel] macro should rename add -> __poot_kernel_add for pootc to import; stderr:\n{stderr}"
    );

    // pootc published its manifest and add.spv; read the SPIR-V directly and dispatch it.
    let manifest = std::fs::read_to_string(out_dir.join("pootc-artifacts.txt"))
        .expect("the manifest is published");
    assert!(
        manifest.lines().any(|line| line == "add.spv"),
        "the manifest should list the add kernel:\n{manifest}"
    );
    let spv = std::fs::read(out_dir.join("add.spv")).expect("add.spv emitted");
    // `a[i]`/`b[i]`'s MIR-inserted bounds Asserts check against `a`/`b`'s own lengths, not `c`'s (the
    // explicit `if i < c.len()` guard's slice), so they are not provably redundant and stay live traps
    // (card 531c): the compiled module needs the reserved SpirvVulkan error-word binding.
    let kir_json =
        std::fs::read_to_string(out_dir.join("add.kir.json")).expect("add.kir.json emitted");
    let body: Body = serde_json::from_str(&kir_json).expect("add.kir.json parses");
    // A handle is built only from a sealed artifact: recompile the Body, and require the staged SPIR-V to be
    // byte-identical to it, so the kernel that runs is both what pootc published and what the Body compiles to.
    let sealed_out = out_dir.join("add.sealed.spv");
    let artifact =
        poot_codegen::compile_kernel(&body, poot_target::Backend::SpirvVulkan, &sealed_out)
            .expect("recompile the add Body");
    assert_eq!(
        std::fs::read(&sealed_out).unwrap(),
        spv,
        "the artifact pootc staged is not what its Body compiles to"
    );
    let kernel = poot_codegen::kernel_handle(&body, &artifact).unwrap();

    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let b = [10.0f32, 20.0, 30.0, 40.0, 50.0];
    let mut bufs = [
        KernelBuffer::read_only_f32(&a),
        KernelBuffer::read_only_f32(&b),
        KernelBuffer::write_f32(a.len()),
    ];
    ctx.dispatch(
        "test",
        &kernel,
        [64, 1, 1],
        [a.len() as u32, 1, 1],
        &mut bufs,
    )
    .expect("dispatch #[kernel]-authored add");
    assert_eq!(bufs[2].as_f32(), &[11.0, 22.0, 33.0, 44.0, 55.0]);
    eprintln!("#[kernel] fn add authored in Rust -> pootc -> SPIR-V -> GPU = a+b");
}

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
