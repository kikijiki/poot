//! POOT-1659: `RocmDevice::abort` completes the batches a failed step left in flight. It can be the first
//! call to see what the device did to them, so its error is what that drain found.

use poot_executor::{Arg, Device, DeviceDispatch, LaunchKind};
use poot_rocm_device::RocmGpuError;
use poot_rocm_device::device::RocmDevice;
use poot_rocm_runtime::{RocmContext, RocmContextOptions, RocmError};
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::BufferStorage;

/// A kernarg pointer is its buffer's address plus the argument's offset, and the device trusts the offset
/// (the engine checks it). This far past a buffer is past the end of the user address space, so no
/// allocation maps it. On gfx1151 the store fails the queue with a memory aperture violation, not a page
/// fault, and the kernel logs nothing.
const PAST_USER_SPACE: u64 = 1 << 46;

/// An enqueued batch that faults, then `abort`, as the engine calls it after a step that failed for some
/// other reason: the error is the device loss, with the batch in its report. Mutation: in
/// `RocmDevice::abort`, hold the drain's result and answer `ContextPoisoned` whenever the context is
/// poisoned; the fault is gone.
#[test]
fn abort_returns_the_loss_its_drain_finds() {
    // A bound on the wait, so a fault the device never reports fails the row instead of holding it.
    let context = RocmContext::new_with_options(RocmContextOptions {
        wait_timeout: std::time::Duration::from_secs(20),
        ..RocmContextOptions::default()
    });
    let Some(context) = open_or_skip(DeviceBackend::Rocm, context) else {
        return;
    };
    let mut device = RocmDevice::from_context(context).expect("the ROCm device");
    let poot_graph_plan::Target::Gpu {
        backend: poot_target::Backend::AmdGcn(arch),
        ..
    } = device.target()
    else {
        panic!("a ROCm device targets AMDGCN");
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let artifact = poot_codegen::KernelCache::open(poot_codegen::CodegenTarget::AmdGcn(arch))
        .load_or_compile(
            &body,
            poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
        )
        .expect("add compiles to HSACO");
    let compiled = poot_codegen::kernel_handle(&body, &artifact).expect("kernel handle");
    let kernel = device
        .load_kernel("poot1659_add", compiled)
        .expect("load add");
    let [a, b, out] = [(); 3].map(|()| {
        device
            .allocate(BufferRole::Activation, BufferStorage::f32(), 4)
            .expect("allocate")
    });
    let at_base = |buffer| Arg {
        buffer,
        offset: 0,
        elems: 4,
    };

    device.begin().expect("begin");
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[at_base(&a), at_base(&b)],
            output: Arg {
                buffer: &out,
                offset: PAST_USER_SPACE,
                elems: 4,
            },
            launch: LaunchKind::Grid {
                threads: [4, 1, 1],
                workgroup: [4, 1, 1],
            },
            work: 1,
        })
        .expect("record the faulting dispatch");
    let recording = device.finish().expect("finish");
    device.replay(&recording).expect("replay enqueues");

    let aborted = device.abort();

    let Err(RocmGpuError::Rocm(error)) = &aborted else {
        panic!("the abort of a faulting batch must fail with the runtime's error, got {aborted:?}");
    };
    let RocmError::DeviceLost { in_flight, .. } = &**error else {
        panic!("got {error:?}");
    };
    assert_eq!(in_flight.dispatches, 1, "{in_flight}");
}
