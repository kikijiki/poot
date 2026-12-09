//! ROCm/HSA execution check: load poot-emitted HSACO via poot-rocm-runtime
//! and verify against the CPU oracle. Analog of `ptx-check` for the AMD path.
//!
//! The `--add` invocation:
//!  1. Compiles `fixtures::add_kernel` to HSACO via `poot-codegen::CodegenTarget::AmdGcn`.
//!  2. Opens a `RocmContext` (hsa_init + agent pick + queue + memory pools) on the AMD iGPU.
//!  3. Uploads a/b f32 arrays (HMM/SVM: the same pointer is host + device visible).
//!  4. Allocates c + the kernarg buffer.
//!  5. Writes the kernarg layout: 3 pointers + 3 i64 lengths (48 bytes).
//!  6. Loads the HSACO via `hsa_executable_load_agent_code_object`, looks up the `add` symbol.
//!  7. Submits one AQL packet via `hsa_queue_add_write_index_relaxed` + doorbell ring.
//!  8. Waits on the per-launch completion signal.
//!  9. Downloads c, compares element-wise to the CPU oracle `a[i] + b[i]`.
//! 10. Prints `OK: c[0]=4.0 c[255]=259.0 (oracle=cpu)` and exits 0.
//!
//! The `--agent-list` mode lists every HSA agent (CPU + GPU + AIE), like `rocminfo`.
//!
//! Usage: `rocm-check [--add | --agent-list]`

use std::path::PathBuf;

use poot_codegen::{
    ArtifactMismatch, CodegenError, CodegenTarget, artifact_path, compile_kernel, kernel_handle,
};
use poot_kernel_ir::fixtures;
use poot_rocm_runtime::{KernargSlot, RocmContext, RocmError};
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::AmdArch;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = if args.iter().any(|a| a == "--agent-list") {
        Mode::AgentList
    } else {
        Mode::Add
    };
    let res = match mode {
        Mode::Add => run_add(),
        Mode::AgentList => run_agent_list(),
    };
    if let Err(e) = res {
        let kfd_present = std::path::Path::new(KFD_DEVICE_NODE).exists();
        if let CheckError::Rocm(error) = &e
            && no_device_is_a_non_result(error, kfd_present, |name| std::env::var(name).ok())
        {
            eprintln!(
                "no ROCm device: {}",
                poot_runtime_common::error_chain(error)
            );
            std::process::exit(EXIT_NO_DEVICE);
        }
        eprintln!("{}", poot_runtime_common::error_chain(&e));
        std::process::exit(EXIT_FAILURE);
    }
}

/// Exit status of a check that failed for any reason other than the host having no ROCm device.
const EXIT_FAILURE: i32 = 1;

/// Exit status of a check that could not run because the host offers no ROCm device: the HSA
/// library is absent, HSA sees no GPU agent, or the KFD node is missing. Distinct from
/// [`EXIT_FAILURE`] so a caller on a device-less host can tell "nothing to check" from "the check failed".
const EXIT_NO_DEVICE: i32 = 2;

/// The kernel driver node `hsa_init` opens first; its absence is what a host without an AMD device
/// looks like to the ROCm runtime.
const KFD_DEVICE_NODE: &str = "/dev/kfd";

/// `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, the status `hsa_init` returns when it cannot open the KFD node.
const HSA_STATUS_ERROR_OUT_OF_RESOURCES: u32 = 0x1008;

/// Whether `error` means this host has no ROCm device, as opposed to a device that failed.
/// `hsa_init` reports a missing KFD node as `OUT_OF_RESOURCES`, a status that also means real resource
/// exhaustion, so it counts as "no device" only while the KFD node is actually absent.
fn is_no_device(error: &RocmError, kfd_present: bool) -> bool {
    match error {
        RocmError::LibraryNotFound(_) | RocmError::NoGpuAgent => true,
        RocmError::Driver(status) => {
            status.code == HSA_STATUS_ERROR_OUT_OF_RESOURCES && !kfd_present
        }
        _ => false,
    }
}

/// Whether `error` is the "nothing to check here" outcome ([`EXIT_NO_DEVICE`]) rather than a failure: the host has
/// no ROCm device and ROCm is not required. A lane that requires ROCm (`POOT_REQUIRE_ROCM=1`) gets
/// [`EXIT_FAILURE`] for a missing device too, so a lane never passes on a check that could not run.
fn no_device_is_a_non_result(
    error: &RocmError,
    kfd_present: bool,
    get: impl Fn(&str) -> Option<String>,
) -> bool {
    is_no_device(error, kfd_present) && !DeviceBackend::Rocm.required(get)
}

enum Mode {
    Add,
    AgentList,
}

fn artifact_dir() -> PathBuf {
    let d = std::env::temp_dir().join("rocm-check");
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Compile `fixtures::add_kernel` to HSACO, dispatch it on the AMD iGPU, verify == CPU oracle.
/// SC-001 of spec 063.
fn run_add() -> Result<(), CheckError> {
    let body = fixtures::add_kernel();
    let dir = artifact_dir();
    // Open the context first so codegen targets the device ISA (spec 120), not a constant.
    let ctx = RocmContext::new()?;
    eprintln!(
        "RocmContext ready (gfx={}, upload_strategy={:?})",
        ctx.isa_name(),
        ctx.upload_strategy()
    );
    let arch = AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront()).unwrap_or_else(|_| {
        eprintln!(
            "could not classify ISA {:?}; defaulting to gfx1151",
            ctx.isa_name()
        );
        AmdArch::gfx1151()
    });
    let target = CodegenTarget::AmdGcn(arch);
    let out = artifact_path(&dir, "add", target);
    let artifact = compile_kernel(&body, poot_target::Backend::AmdGcn(arch), &out)?;
    eprintln!(
        "compiled `add` to {} ({} bytes)",
        out.display(),
        artifact.len()
    );
    let kernel = kernel_handle(&body, &artifact)?;

    // SC-001 inputs: a = 1..=64, b = 3*1..=64, c = a + b (64 elements, one workgroup).
    //
    // Strix Halo's iGPU only schedules 1 workgroup per AQL packet on the current gfx1151 / ROCm 7.2.3 combo,
    // capped at 64 work-items (2 wavefronts of 32). This
    // exercises one workgroup per dispatch and checks the IR's global-id computation
    // (`workgroup_id * workgroup_size + workitem_id`). Reports
    // `OK: c[0]=4.0 c[63]=67.0 (oracle=cpu, 1 workgroup of 64)`.
    let n: usize = 64;
    let a: Vec<f32> = (1..=n).map(|i| i as f32).collect();
    let b: Vec<f32> = vec![3.0; n];
    let mut c: Vec<f32> = vec![0.0; n];
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();

    // Load the HSACO + look up the `add` kernel (ctx opened above).
    let module = ctx.load_hsaco(&kernel)?;
    let kernel = ctx.lookup_kernel(&module, kernel.entry_point())?;
    eprintln!(
        "kernel `add` loaded: kernarg_size={} group_segment={} private_segment={}",
        kernel.kernarg_size(),
        kernel.group_segment_size(),
        kernel.private_segment_size()
    );

    // Upload a + b, allocate c (HMM/SVM: same pointer is host + device).
    let a_buf = ctx.upload_f32(&a, BufferRole::Input)?;
    let b_buf = ctx.upload_f32(&b, BufferRole::Input)?;
    let c_buf = ctx.allocate_f32(n, BufferRole::Output)?;
    // Kernarg layout: ptr a, i64 n_a, ptr b, i64 n_b, ptr c, i64 n_c (48 bytes).
    let kernarg_buf = ctx.bind_kernarg(
        &kernel,
        &[
            KernargSlot::at_base(&a_buf, n as u64),
            KernargSlot::at_base(&b_buf, n as u64),
            KernargSlot::at_base(&c_buf, n as u64),
        ],
    )?;

    // Dispatch: 64 work-items in one workgroup (see the SC-001 note above).
    let elements = [a_buf.element(), b_buf.element(), c_buf.element()];
    ctx.dispatch(
        &kernel,
        &kernarg_buf,
        &elements,
        (n as u32, 1, 1),
        (n as u32, 1, 1),
    )?;
    ctx.synchronize()?;

    // Download + oracle compare.
    ctx.download_f32(&c_buf, &mut c)?;
    let mut failures = 0u32;
    for (i, (g, w)) in c.iter().zip(&want).enumerate() {
        if (g - w).abs() > 1e-5 {
            eprintln!("  c[{i}] = {g}, want {w}");
            failures += 1;
        }
    }
    if failures == 0 {
        println!(
            "OK: c[0]={} c[{}]={} (oracle=cpu, 1 workgroup of {})",
            c[0],
            n - 1,
            c[n - 1],
            n
        );
        Ok(())
    } else {
        Err(CheckError::Disagreement { failures })
    }
}

/// Print every HSA agent visible to the runtime (like `rocminfo`), to check the iGPU is present before
/// `--add`.
fn run_agent_list() -> Result<(), CheckError> {
    let ctx = RocmContext::new()?;
    println!(
        "chosen GPU: {} (upload_strategy={:?})",
        ctx.isa_name(),
        ctx.upload_strategy()
    );
    Ok(())
}

#[derive(Debug, thiserror::Error)]
enum CheckError {
    #[error(transparent)]
    Codegen(#[from] CodegenError),
    #[error(transparent)]
    Artifact(#[from] ArtifactMismatch),
    #[error(transparent)]
    Rocm(#[from] RocmError),
    #[error("io")]
    Io(#[from] std::io::Error),
    #[error("{failures} element(s) disagreed with CPU oracle")]
    Disagreement { failures: u32 },
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_rocm_runtime::HsaStatus;
    use poot_runtime_common::{Library, LoadScope};

    /// A host without a ROCm device is a non-result only while ROCm is not required.
    #[test]
    fn a_missing_device_is_a_failure_when_rocm_is_required() {
        let required = |name: &str| (name == DeviceBackend::Rocm.variable()).then(|| "1".into());
        assert!(no_device_is_a_non_result(
            &RocmError::NoGpuAgent,
            true,
            |_| None
        ));
        assert!(!no_device_is_a_non_result(
            &RocmError::NoGpuAgent,
            true,
            required
        ));
    }

    fn out_of_resources() -> RocmError {
        RocmError::Driver(HsaStatus {
            code: HSA_STATUS_ERROR_OUT_OF_RESOURCES,
        })
    }

    /// A missing KFD node makes `hsa_init`'s OUT_OF_RESOURCES a no-device outcome; with the node
    /// present the same status is a real failure, and so is any other driver status.
    #[test]
    #[expect(
        unsafe_code,
        reason = "only the loader makes a DlError, and opening a library is unsafe"
    )]
    fn out_of_resources_is_no_device_only_without_the_kfd_node() {
        assert!(is_no_device(&out_of_resources(), false));
        assert!(!is_no_device(&out_of_resources(), true));
        let other = RocmError::Driver(HsaStatus { code: 0x1000 });
        assert!(!is_no_device(&other, false));
        assert!(is_no_device(&RocmError::NoGpuAgent, true));
        // SAFETY: the name resolves to no file, so nothing is loaded and no initializer runs.
        let missing = unsafe {
            Library::open(c"libpoot-no-such-library.so.0", LoadScope::Local)
                .err()
                .expect("no such library")
        };
        assert!(is_no_device(&RocmError::LibraryNotFound(missing), true));
        assert!(!is_no_device(&RocmError::DeviceMemoryRing, false));
    }
}
