//! POOT-1164: the Intel NPU `Device`'s own contract, on the real device and driver: the checks only the device
//! can make before it touches the driver, the failure it owes when a replay does not finish, and the vendor
//! compiler's refusals. Rows drive `VpuDevice` directly with the artifacts the engine would hand it, so a
//! refusal is the device's own and not an earlier layer's.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test-threads=1
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use std::time::Duration;

use poot_executor::{Arg, Device, DeviceDispatch, LaunchKind};
use poot_l0_runtime::L0Error;
use poot_npu::vpu_kernel_handle;
use poot_npu::{VpuBuffer, VpuConfig, VpuDevice, VpuError, VpuRecording};
use poot_npu::{VpuElem, VpuInput, VpuNode, VpuOp, VpuRegion, VpuTensor, VpuValue, emit_vpu};
use poot_npu_artifacts::{AieInvocation, VpuInvocation};
use poot_npu_artifacts::{VpuBinding, VpuGraphArtifact, VpuLayer};
use poot_runtime_common::BufferRole;
use poot_target::{BufferStorage, VpuTargetId};
use poot_tensor::float::f32_to_f16;

use vpu_common::{add_artifact, device};

const N: usize = 16;

fn words(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(|v| f32_to_f16(v).to_le_bytes()).collect()
}

/// The artifact `a + b` over `[1, 16]`, loaded on `device`.
fn load_add(
    device: &mut VpuDevice,
    artifact: VpuGraphArtifact,
) -> Result<poot_npu::VpuKernel, VpuError> {
    device.load_kernel("add", vpu_kernel_handle(artifact))
}

/// The compiled graph's arguments are compared with the region's ABI, argument by argument, and each way they can
/// disagree is its own refusal with its own reason: the name (this row), the argument count, the direction, the
/// extents and the precision (the rows below). The same region with an honest ABI loads.
///
/// Mutation: drop the name comparison in `check_abi`; the graph's `a` is accepted as `zz` and the load succeeds.
#[test]
fn a_compiled_graph_that_disagrees_with_the_regions_abi_is_refused_before_it_runs() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    // The IR names its first input `a`; the region's ABI claims `zz`. The compiled graph reports `a`.
    let Err(error) = load_add(&mut device, add_artifact("zz", &[1, N])) else {
        panic!("a graph whose argument names differ from the region's ABI must be refused");
    };
    let VpuError::Abi { key, reason } = error else {
        panic!("expected an ABI refusal, got {error:?}");
    };
    assert_eq!(key, "add");
    assert!(
        reason.contains("argument 0 is `a` in the graph, `zz` in the region"),
        "{reason}"
    );
    // The same region with an honest ABI loads: the refusal is the disagreement, not the region.
    load_add(&mut device, add_artifact("a", &[1, N])).expect("the honest ABI loads");
}

/// A region of more than five dimensions is refused at load, naming the argument: the driver reports every
/// argument in five, so a sixth cannot be checked against the ABI.
///
/// Mutation: drop the rank check in `VpuDevice::load_kernel`; the region reaches the compiler instead.
#[test]
fn a_region_past_five_dimensions_is_refused_at_load() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let Err(error) = load_add(&mut device, add_artifact("a", &[1, 1, 1, 1, 1, N])) else {
        panic!("a rank-six region must be refused");
    };
    let VpuError::Abi { reason, .. } = error else {
        panic!("expected an ABI refusal, got {error:?}");
    };
    assert!(reason.contains("more than 5 dimensions"), "{reason}");
}

/// The vendor compiler's rejection is a typed error carrying the compiler's own log, not a panic or a bare
/// status: here a layer type the compiler's opset does not contain.
#[test]
fn a_vendor_compile_failure_is_a_typed_error_with_the_compilers_log() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let good = add_artifact("a", &[1, N]);
    let xml = String::from_utf8(good.xml().to_vec())
        .unwrap()
        .replace("type=\"Add\"", "type=\"Bucketize\"");
    let bad = VpuGraphArtifact::new(
        good.target(),
        xml.into_bytes(),
        good.weights().to_vec(),
        good.inputs().to_vec(),
        good.outputs().to_vec(),
        good.layers().to_vec(),
    )
    .unwrap();
    let Err(error) = load_add(&mut device, bad) else {
        panic!("a layer the compiler does not know must be refused");
    };
    let VpuError::L0 { source, .. } = &error else {
        panic!("expected a Level Zero error carrying the compiler's log, got {error:?}");
    };
    let L0Error::GraphBuild { log, .. } = source else {
        panic!("expected a graph build failure, got {source:?}");
    };
    assert!(log.contains("Bucketize"), "the log names the layer: {log}");
}

/// A dispatch that is not the loaded graph's ABI is refused by the device before anything is recorded: a launch
/// of another domain, an invocation of another artifact, a wrong argument count, a buffer of another storage, a
/// wrong element count. The honest dispatch then still runs and returns the sum, so the refusals changed nothing.
///
/// Whether a buffer holds the element count a dispatch asserts is not the device's question: the engine bounds it
/// by `buffer_elems` for every backend (`poot_executor::DispatchError::ArgExceedsBuffer`).
///
/// Mutation: drop `check_invocation` in `VpuDevice::dispatch`; the invocation row accepts a foreign digest.
#[test]
fn a_dispatch_that_is_not_the_graphs_abi_is_refused_before_it_runs() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let artifact = add_artifact("a", &[1, N]);
    let digest = artifact.digest();
    let kernel = load_add(&mut device, artifact).expect("the add loads");
    let f16 = BufferStorage::f16();
    let alloc = |device: &mut VpuDevice, storage: BufferStorage, elems: usize| {
        device
            .allocate(BufferRole::Staging, storage, elems)
            .unwrap()
    };
    let a = alloc(&mut device, f16, N);
    let b = alloc(&mut device, f16, N);
    let out = alloc(&mut device, f16, N);
    let wide = alloc(&mut device, BufferStorage::f32(), N);
    let honest = LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest));
    let arg = |buffer, elems| Arg {
        buffer,
        offset: 0,
        elems,
    };

    device.begin().unwrap();
    let mut dispatch = |launch: LaunchKind, inputs: &[Arg<'_, VpuDevice>], output| {
        device.dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs,
            output,
            launch,
            work: 1,
        })
    };
    let two = [arg(&a, N), arg(&b, N)];

    assert!(matches!(
        dispatch(
            LaunchKind::Grid {
                threads: [1, 1, 1],
                workgroup: [1, 1, 1]
            },
            &two,
            arg(&out, N)
        ),
        Err(VpuError::GridLaunch { .. })
    ));
    assert!(matches!(
        dispatch(
            LaunchKind::Aie(AieInvocation::new(
                poot_target::AieTargetId::Xdna2,
                std::num::NonZeroU32::new(8).unwrap()
            )),
            &two,
            arg(&out, N)
        ),
        Err(VpuError::AieLaunch)
    ));
    assert!(matches!(
        dispatch(
            LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest ^ 1)),
            &two,
            arg(&out, N)
        ),
        Err(VpuError::InvocationMismatch { .. })
    ));
    assert!(matches!(
        dispatch(honest, &two[..1], arg(&out, N)),
        Err(VpuError::Bindings { reason, .. }) if reason.contains("graph has 3 arguments, the dispatch binds 2")
    ));
    assert!(matches!(
        dispatch(honest, &[arg(&wide, N), arg(&b, N)], arg(&out, N)),
        Err(VpuError::Bindings { reason, .. }) if reason.contains("argument 0")
    ));
    assert!(matches!(
        dispatch(honest, &two, arg(&out, N - 1)),
        Err(VpuError::Bindings { reason, .. }) if reason.contains("argument 2 is 16 elements, the dispatch binds 15")
    ));

    // The honest dispatch runs after all of those.
    dispatch(honest, &two, arg(&out, N)).expect("the honest dispatch records");
    device
        .write_with(&a, 0, 32, &mut |_, bytes| {
            bytes.copy_from_slice(&words((0..N).map(|i| i as f32)))
        })
        .unwrap();
    device
        .write_with(&b, 0, 32, &mut |_, bytes| {
            bytes.copy_from_slice(&words((0..N).map(|i| 100.0 + i as f32)))
        })
        .unwrap();
    let recording = device.finish().unwrap();
    device.replay(&recording).unwrap();
    let mut got = [0u8; 32];
    device.read(&out, &mut got).unwrap();
    assert_eq!(got.to_vec(), words((0..N).map(|i| 100.0 + 2.0 * i as f32)));
}

/// A replay that does not finish in time is a typed failure, and it poisons the device: the graph may still be
/// running, so every later call is refused and the buffers stay allocated. A `[2048, 2048]` F16 matmul takes far
/// longer than the microsecond the deadline allows.
///
/// Mutation: drop the `self.poison(..)` call in `VpuDevice::replay`; the later calls succeed.
#[test]
fn a_replay_that_misses_its_deadline_poisons_the_device() {
    let config = VpuConfig {
        run_timeout: Duration::from_micros(1),
        ..VpuConfig::default()
    };
    let Some((_lock, mut device)) = device(config) else {
        return;
    };
    let dim = 2048;
    let tensor = VpuTensor {
        elem: VpuElem::F16,
        shape: vec![dim, dim],
    };
    let region = VpuRegion {
        name: "heavy".into(),
        inputs: ["a", "b"]
            .into_iter()
            .map(|name| VpuInput {
                name: name.into(),
                tensor: tensor.clone(),
            })
            .collect(),
        nodes: vec![VpuNode {
            origin: 2,
            op: VpuOp::MatMul,
            inputs: vec![VpuValue(0), VpuValue(1)],
            out: tensor,
        }],
        outputs: vec![VpuValue(2)],
    };
    let ir = emit_vpu(&region).unwrap();
    let binding = |name: &str| VpuBinding::new(name, BufferStorage::f16(), vec![dim, dim]);
    let artifact = VpuGraphArtifact::new(
        VpuTargetId::Npu4,
        ir.xml.into_bytes(),
        ir.weights,
        vec![binding("a"), binding("b")],
        vec![binding("v2")],
        vec![VpuLayer::new("v2", 2)],
    )
    .unwrap();
    let digest = artifact.digest();
    let kernel = load_add(&mut device, artifact).expect("the matmul compiles");
    let elems = dim * dim;
    let buffers: Vec<_> = (0..3)
        .map(|_| {
            device
                .allocate(BufferRole::Staging, BufferStorage::f16(), elems)
                .unwrap()
        })
        .collect();
    device.begin().unwrap();
    let n = elems;
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[
                Arg {
                    buffer: &buffers[0],
                    offset: 0,
                    elems: n,
                },
                Arg {
                    buffer: &buffers[1],
                    offset: 0,
                    elems: n,
                },
            ],
            output: Arg {
                buffer: &buffers[2],
                offset: 0,
                elems: n,
            },
            launch: LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest)),
            work: 1,
        })
        .unwrap();
    let recording = device.finish().unwrap();

    let Err(VpuError::L0 { source, .. }) = device.replay(&recording) else {
        panic!("a 1 microsecond deadline cannot hold a 2048-cube matmul");
    };
    assert!(matches!(source, L0Error::Timeout { .. }), "{source:?}");
    assert!(matches!(device.replay(&recording), Err(VpuError::Poisoned)));
    assert!(matches!(
        device.allocate(BufferRole::Staging, BufferStorage::f16(), 1),
        Err(VpuError::Poisoned)
    ));
    let mut out = [0u8; 2];
    assert!(matches!(
        device.read(&buffers[2], &mut out),
        Err(VpuError::Poisoned)
    ));
    let live: u64 = device
        .memory()
        .iter()
        .map(|(_, counters)| counters.live_bytes)
        .sum();
    assert!(live > 0, "the failed replay's buffers stay allocated");
}

/// An artifact with `good`'s IR and the given declared ABI.
fn rebuilt(
    good: &VpuGraphArtifact,
    inputs: Vec<VpuBinding>,
    outputs: Vec<VpuBinding>,
) -> VpuGraphArtifact {
    VpuGraphArtifact::new(
        good.target(),
        good.xml().to_vec(),
        good.weights().to_vec(),
        inputs,
        outputs,
        good.layers().to_vec(),
    )
    .unwrap()
}

/// Load `artifact` and return the reason of the ABI refusal it must get.
fn abi_reason(device: &mut VpuDevice, artifact: VpuGraphArtifact) -> String {
    match load_add(device, artifact) {
        Err(VpuError::Abi { key, reason }) => {
            assert_eq!(key, "add");
            reason
        }
        Err(other) => panic!("expected an ABI refusal, got {other:?}"),
        Ok(_) => panic!("a graph that disagrees with the region's ABI must be refused"),
    }
}

/// A region that declares fewer arguments than the compiled graph has is refused for its count.
///
/// Mutation: drop the argument-count comparison in `check_abi`; the zip stops at the shorter list and the load
/// succeeds.
#[test]
fn a_graph_with_more_arguments_than_the_region_declares_is_refused_for_its_count() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let good = add_artifact("a", &[1, N]);
    let missing_input = rebuilt(
        &good,
        vec![good.inputs()[0].clone()],
        good.outputs().to_vec(),
    );
    let reason = abi_reason(&mut device, missing_input);
    assert!(
        reason.contains("the region has 2 arguments, the graph 3"),
        "{reason}"
    );
}

/// An argument the region calls an output but the graph reads is refused for its direction. The names and the
/// count agree (`a`, `b`, `v2`), so only the direction differs.
///
/// Mutation: drop the direction comparison in `check_abi`; the load succeeds.
#[test]
fn an_argument_read_by_the_graph_but_declared_an_output_is_refused_for_its_direction() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let good = add_artifact("a", &[1, N]);
    let swapped = rebuilt(
        &good,
        vec![good.inputs()[0].clone()],
        vec![good.inputs()[1].clone(), good.outputs()[0].clone()],
    );
    let reason = abi_reason(&mut device, swapped);
    assert!(
        reason.contains("argument 1 (`b`) is Input in the graph, Output in the region"),
        "{reason}"
    );
}

/// A region that declares other extents than the IR compiled with is refused for its dimensions: the compiled
/// graph reports `[1, 16]` padded to five, the region says `[1, 8]`.
///
/// Mutation: drop the extents comparison in `check_abi` (`if false && argument.dims != padded`); the load
/// succeeds.
#[test]
fn a_region_whose_extents_differ_from_the_compiled_graphs_is_refused_for_its_dimensions() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let good = add_artifact("a", &[1, N]);
    let narrow = VpuBinding::new("a", BufferStorage::f16(), vec![1, N / 2]);
    let wrong = rebuilt(
        &good,
        vec![narrow, good.inputs()[1].clone()],
        good.outputs().to_vec(),
    );
    let reason = abi_reason(&mut device, wrong);
    assert!(
        reason.contains(
            "argument 0 (`a`) has dimensions [1, 16, 1, 1, 1] in the graph, [1, 8] in the region"
        ),
        "{reason}"
    );
}

/// A region that declares another precision than the IR's is refused for it, for an input and for an output: the
/// vendor compiler keeps the IR's FP16 at the boundary whatever the option string asks, and the device does not
/// accept a conversion it did not plan.
///
/// Mutation: drop the precision comparison in `check_abi`; both loads succeed.
#[test]
fn a_region_whose_precision_differs_from_the_compiled_graphs_is_refused_for_its_precision() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let good = add_artifact("a", &[1, N]);
    let wide_input = rebuilt(
        &good,
        vec![
            VpuBinding::new("a", BufferStorage::f32(), vec![1, N]),
            good.inputs()[1].clone(),
        ],
        good.outputs().to_vec(),
    );
    let reason = abi_reason(&mut device, wide_input);
    assert!(
        reason.contains("argument 0 (`a`) is Fp16 in the compiled graph, Fp32 in the region"),
        "{reason}"
    );
    let int_output = rebuilt(
        &good,
        good.inputs().to_vec(),
        vec![VpuBinding::new("v2", BufferStorage::i32(), vec![1, N])],
    );
    let reason = abi_reason(&mut device, int_output);
    assert!(
        reason.contains("argument 2 (`v2`) is Fp16 in the compiled graph, Int32 in the region"),
        "{reason}"
    );
}

/// `x + x` over an F32 `[1, 16]` argument, narrowed at the boundary the way the planner emits it
/// (`Convert`, `Add`, `Convert`): the input `a` and the result `v3` are F32 arguments the narrowing
/// contract's range constrains.
fn doubling_f32_artifact() -> VpuGraphArtifact {
    let tensor = |elem| VpuTensor {
        elem,
        shape: vec![1, N],
    };
    let node = |op, input: u32, elem| VpuNode {
        origin: input + 1,
        op,
        inputs: vec![VpuValue(input)],
        out: tensor(elem),
    };
    let region = VpuRegion {
        name: "double".into(),
        inputs: vec![VpuInput {
            name: "a".into(),
            tensor: tensor(VpuElem::F32),
        }],
        nodes: vec![
            node(VpuOp::Convert, 0, VpuElem::F16),
            VpuNode {
                origin: 2,
                op: VpuOp::Add,
                inputs: vec![VpuValue(1), VpuValue(1)],
                out: tensor(VpuElem::F16),
            },
            node(VpuOp::Convert, 2, VpuElem::F32),
        ],
        outputs: vec![VpuValue(3)],
    };
    let ir = emit_vpu(&region).unwrap();
    let binding = |name: &str| VpuBinding::new(name, BufferStorage::f32(), vec![1, N]);
    VpuGraphArtifact::new(
        VpuTargetId::Npu4,
        ir.xml.into_bytes(),
        ir.weights,
        vec![binding("a")],
        vec![binding("v3")],
        vec![VpuLayer::new("v2", 2)],
    )
    .unwrap()
}

/// A region with two results over an F32 `[1, 16]` argument, narrowed at the boundary: `sqrt(a)`, which it
/// writes first, and `a - a`. The engine binds such a region's dispatch as the argument it reads, then every
/// argument it writes, the last of them as the dispatch's `output`.
///
/// The first result leaves the contract's range as a NaN, from a negative `a`, and not by overflowing: on the
/// NPU4 an FP16 overflow comes back as a value past the range at some shapes and saturated to 65504 at others
/// (`[1, 16]` among them), while the square root of a negative number was a NaN at every shape tried: the row
/// does not depend on the shape.
fn two_results_f32_artifact() -> VpuGraphArtifact {
    let tensor = |elem| VpuTensor {
        elem,
        shape: vec![1, N],
    };
    let node = |origin, op, inputs: &[u32], elem| VpuNode {
        origin,
        op,
        inputs: inputs.iter().map(|&value| VpuValue(value)).collect(),
        out: tensor(elem),
    };
    let region = VpuRegion {
        name: "two".into(),
        inputs: vec![VpuInput {
            name: "a".into(),
            tensor: tensor(VpuElem::F32),
        }],
        nodes: vec![
            node(1, VpuOp::Convert, &[0], VpuElem::F16),
            node(2, VpuOp::Sqrt, &[1], VpuElem::F16),
            node(3, VpuOp::Convert, &[2], VpuElem::F32),
            node(4, VpuOp::Subtract, &[1, 1], VpuElem::F16),
            node(5, VpuOp::Convert, &[4], VpuElem::F32),
        ],
        outputs: vec![VpuValue(3), VpuValue(5)],
    };
    let ir = emit_vpu(&region).unwrap();
    let binding = |name: &str| VpuBinding::new(name, BufferStorage::f32(), vec![1, N]);
    VpuGraphArtifact::new(
        VpuTargetId::Npu4,
        ir.xml.into_bytes(),
        ir.weights,
        vec![binding("a")],
        vec![binding("v3"), binding("v5")],
        vec![VpuLayer::new("v2", 2), VpuLayer::new("v4", 4)],
    )
    .unwrap()
}

/// One recording of [`two_results_f32_artifact`] reading `a`, writing the square root to `root` and the
/// difference to `difference`.
fn record_two_results(
    device: &mut VpuDevice,
    a: &VpuBuffer,
    root: &VpuBuffer,
    difference: &VpuBuffer,
) -> VpuRecording {
    let artifact = two_results_f32_artifact();
    let digest = artifact.digest();
    let kernel = device
        .load_kernel("two", vpu_kernel_handle(artifact))
        .expect("the graph of two results loads");
    let arg = |buffer| Arg {
        buffer,
        offset: 0,
        elems: N,
    };
    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[arg(a), arg(root)],
            output: arg(difference),
            launch: LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest)),
            work: 1,
        })
        .unwrap();
    device.finish().unwrap()
}

/// An F32 buffer of `N` elements, each `value`.
fn f32_buffer(device: &mut VpuDevice, value: f32) -> VpuBuffer {
    let buffer = device
        .allocate(BufferRole::Staging, BufferStorage::f32(), N)
        .unwrap();
    device
        .write_with(&buffer, 0, 4 * N, &mut |_, bytes| {
            for word in bytes.as_chunks_mut::<4>().0 {
                *word = value.to_le_bytes();
            }
        })
        .unwrap();
    buffer
}

fn first_f32(device: &mut VpuDevice, buffer: &VpuBuffer) -> f32 {
    let mut bytes = [0u8; 4 * N];
    device.read(buffer, &mut bytes).unwrap();
    f32::from_le_bytes(bytes[..4].try_into().unwrap())
}

/// Every result a graph computes is range-checked, not only the one the dispatch names as its `output`: here the
/// first result, written in place over the argument it was computed from, which no commit copy follows. From
/// `a = -1`, which is in range, the square root is a NaN while the other result, 0, is not: the replay is refused
/// naming argument 1 as a result. (The engine does not record this shape for F32 today: a computed F32 value is
/// published through a conversion back to F32, which is never written over a state. It is the `Device` contract.)
///
/// Mutation: in `VpuDevice::dispatch`, split the arguments before the last one instead of at the kernel's read
/// count; the first result is taken for an input and the replay is accepted.
#[test]
fn a_result_written_in_place_before_the_last_one_is_range_checked() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let a = f32_buffer(&mut device, -1.0);
    let difference = f32_buffer(&mut device, 0.0);
    let recording = record_two_results(&mut device, &a, &a, &difference);
    let replayed = device.replay(&recording);
    let Err(VpuError::NarrowingRange {
        role,
        binding,
        value,
        ..
    }) = replayed
    else {
        panic!(
            "the result past the range is refused, got {replayed:?} and {}",
            first_f32(&mut device, &a)
        );
    };
    assert_eq!((role, binding), ("result", 1));
    assert!(value.is_nan(), "{value}");
}

/// A result's buffer is never read before the replay: it holds whatever was last there, here a NaN, and the
/// replay overwrites it.
///
/// Mutation: the same split before the last argument; the NaN is refused as an input.
#[test]
fn what_a_result_buffer_held_before_the_replay_is_never_refused() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let a = f32_buffer(&mut device, 4.0);
    let root = f32_buffer(&mut device, f32::NAN);
    let difference = f32_buffer(&mut device, f32::NAN);
    let recording = record_two_results(&mut device, &a, &root, &difference);
    device
        .replay(&recording)
        .expect("a result's stale contents are not an input");
    assert_eq!(first_f32(&mut device, &root), 2.0);
    assert_eq!(first_f32(&mut device, &difference), 0.0);
}

/// The narrowing contract's range binds an argument at the point the host can see it. A recording of two graph
/// executions, `a -> mid -> out`, writes `mid` itself: `mid` is the first execution's result and the second's
/// input, so it is range-checked as a result, after the replay, and never before it as an input, when it still
/// holds whatever the last replay (or nothing) left there. The row seeds `mid` with a NaN no execution reads: the
/// replay runs and the result is the sum. A value past the range in `a` is still refused before the replay.
///
/// Mutation: record a range check for every F32 input in `VpuDevice::dispatch`, written or not; the stale NaN in
/// `mid` is refused as an input before the replay.
#[test]
fn an_argument_a_recorded_execution_writes_is_range_checked_as_its_result() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let artifact = doubling_f32_artifact();
    let digest = artifact.digest();
    let kernel = device
        .load_kernel("double", vpu_kernel_handle(artifact))
        .expect("the doubling graph loads");
    let alloc = |device: &mut VpuDevice| {
        device
            .allocate(BufferRole::Staging, BufferStorage::f32(), N)
            .unwrap()
    };
    let (a, mid, out) = (alloc(&mut device), alloc(&mut device), alloc(&mut device));
    let launch = LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest));
    device.begin().unwrap();
    for (input, output) in [(&a, &mid), (&mid, &out)] {
        device
            .dispatch(DeviceDispatch {
                kernel: &kernel,
                inputs: &[Arg {
                    buffer: input,
                    offset: 0,
                    elems: N,
                }],
                output: Arg {
                    buffer: output,
                    offset: 0,
                    elems: N,
                },
                launch,
                work: 1,
            })
            .unwrap();
    }
    let recording = device.finish().unwrap();
    let write = |device: &mut VpuDevice, buffer: &_, value: f32| {
        device
            .write_with(buffer, 0, 4 * N, &mut |_, bytes| {
                bytes.copy_from_slice(
                    &(0..N)
                        .flat_map(|_| value.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            })
            .unwrap()
    };
    let read = |device: &mut VpuDevice| {
        let mut bytes = [0u8; 4 * N];
        device.read(&out, &mut bytes).unwrap();
        f32::from_le_bytes(bytes[..4].try_into().unwrap())
    };

    // The stale NaN in `mid` is the first execution's to overwrite; it is not an input of the replay.
    write(&mut device, &mid, f32::NAN);
    write(&mut device, &a, 1.0);
    device
        .replay(&recording)
        .expect("a written argument is not an input");
    assert_eq!(read(&mut device), 4.0);

    // `a` is the replay's own input: past the range it is refused before anything runs.
    write(&mut device, &a, 65_520.0);
    let Err(VpuError::NarrowingRange {
        role,
        binding,
        value,
        ..
    }) = device.replay(&recording)
    else {
        panic!("an input past the range must be refused");
    };
    assert_eq!((role, binding, value), ("input", 0, 65_520.0));
}

/// A constant's range is read once, as it is uploaded, and never again: a weight bound as a graph input is
/// not re-read on every replay (R2-L02-015), while the result is checked after each. A weight past the range is
/// refused at its upload, before any replay exists.
///
/// Mutation: drop the `BufferRole::Weight` exemption in `RangeGuard::executed`; the weight is range-checked on
/// every replay and the replay count goes from 3 to 6.
#[test]
fn a_constant_is_range_checked_at_its_upload_and_not_on_every_replay() {
    let Some((_lock, mut device)) = device(VpuConfig::default()) else {
        return;
    };
    let artifact = doubling_f32_artifact();
    let digest = artifact.digest();
    let kernel = device
        .load_kernel("double", vpu_kernel_handle(artifact))
        .expect("the doubling graph loads");
    let weight = device
        .allocate(BufferRole::Weight, BufferStorage::f32(), N)
        .unwrap();
    let out = device
        .allocate(BufferRole::Staging, BufferStorage::f32(), N)
        .unwrap();
    let write = |device: &mut VpuDevice, value: f32| {
        device.write_with(&weight, 0, 4 * N, &mut |_, bytes| {
            for word in bytes.as_chunks_mut::<4>().0 {
                *word = value.to_le_bytes();
            }
        })
    };
    assert!(matches!(
        write(&mut device, 65_520.0),
        Err(VpuError::NarrowingRangeUpload { index: 0, .. })
    ));
    write(&mut device, 1.0).expect("a weight inside the range uploads");
    assert_eq!(device.constant_range_checks(), 2, "one check per upload");

    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &[Arg {
                buffer: &weight,
                offset: 0,
                elems: N,
            }],
            output: Arg {
                buffer: &out,
                offset: 0,
                elems: N,
            },
            launch: LaunchKind::VpuGraph(VpuInvocation::new(VpuTargetId::Npu4, digest)),
            work: 1,
        })
        .unwrap();
    let recording = device.finish().unwrap();
    for _ in 0..3 {
        device.replay(&recording).expect("the weight is in range");
    }
    assert_eq!(
        device.replay_range_checks(),
        3,
        "the result, once per replay"
    );
    assert_eq!(
        device.constant_range_checks(),
        2,
        "no replay re-reads the weight"
    );
}
