//! POOT-641: the XDNA2 NPU `Device` under the shared `Engine`, on the real device.
//!
//! Every row here runs the ordinary route: the planner admits an equation for the AIE target, `poot-codegen`
//! links it with the real Peano and IRON driver (`$POOT_AIE_LLC`, `$POOT_AIE_IRON`, exported by
//! `nix develop .#npu`), the engine loads the linked artifact and the device runs it through XRT. A box
//! without the NPU or the toolchain fails these rows; it never skips them. Rows take `/tmp/poot-npu.lock`
//! so two runs never share the device.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine};
use poot_executor_parity::Fixture;
use poot_graph_ir::{Builder, ElementwiseBinOp, Graph, Outputs, Slot, StateRole, TensorType};
use poot_npu::{XdnaConfig, XdnaDevice};
use poot_quant::weights::WeightStore;

use common::{Row, assert_matches, constant, device, npu, refusal_of, store, x_step};

/// `a + b` over two `[2, 3]` constants.
fn add_consts() -> Row {
    let b = Builder::for_tests();
    let x = b.constant("a", TensorType::f32(vec![2, 3])).unwrap();
    let y = b.constant("b", TensorType::f32(vec![2, 3])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("a", &[2, 3], |i| i as f32 + 1.0),
        constant("b", &[2, 3], |i| 10.0 * (i as f32 + 1.0)),
    ]);
    Row {
        fixture: Fixture {
            name: "add_consts",
            graph,
            store,
            steps: vec![Vec::new(), Vec::new()],
        },
        exact: true,
    }
}

/// `a - b`: not commutative, so a swapped argument order flips the sign of every element.
fn sub_consts() -> Row {
    let b = Builder::for_tests();
    let x = b.constant("a", TensorType::f32(vec![2, 3])).unwrap();
    let y = b.constant("b", TensorType::f32(vec![2, 3])).unwrap();
    let out = b.binary(ElementwiseBinOp::Sub, x, y).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("a", &[2, 3], |i| 100.0 + i as f32),
        constant("b", &[2, 3], |i| 3.0 * i as f32),
    ]);
    Row {
        fixture: Fixture {
            name: "sub_consts",
            graph,
            store,
            steps: vec![Vec::new()],
        },
        exact: true,
    }
}

/// `x * w + b` over a `[4, 8]` activation slot and two constants: three steps with different `x`, so the
/// recording is replayed over inputs the device had not seen when it recorded.
fn scale_shift_slot() -> Row {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![4, 8]))
        .unwrap();
    let w = b.constant("w", TensorType::f32(vec![4, 8])).unwrap();
    let bias = b.constant("bias", TensorType::f32(vec![4, 8])).unwrap();
    let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, scaled, bias).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("w", &[4, 8], |i| (i % 7) as f32 - 3.0),
        constant("bias", &[4, 8], |i| (i % 5) as f32),
    ]);
    let steps = (0..3)
        .map(|s| x_step("x", &[4, 8], move |i| ((i * (s + 2)) % 11) as f32 - 5.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "scale_shift_slot",
            graph,
            store,
            steps,
        },
        exact: true,
    }
}

/// `x * w - d` over a `[3, 5]` slot with fractional values (the AIE core's float rounding is not asserted
/// bit for bit).
fn mul_sub_fractional() -> Row {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![3, 5]))
        .unwrap();
    let w = b.constant("w", TensorType::f32(vec![3, 5])).unwrap();
    let d = b.constant("d", TensorType::f32(vec![3, 5])).unwrap();
    let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
    let out = b.binary(ElementwiseBinOp::Sub, scaled, d).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("w", &[3, 5], |i| 0.37 * i as f32 - 2.0),
        constant("d", &[3, 5], |i| 1.5 + 0.25 * i as f32),
    ]);
    let steps = (0..2)
        .map(|s| x_step("x", &[3, 5], move |i| 0.113 * (i + 3 * s) as f32 - 0.9))
        .collect();
    Row {
        fixture: Fixture {
            name: "mul_sub_fractional",
            graph,
            store,
            steps,
        },
        exact: false,
    }
}

/// A carried running sum: `state' = state + x`, output `state'`. Every step reads the state the previous
/// step committed, so a dropped commit or a stale read shows in the output.
fn running_sum_state() -> Row {
    let b = Builder::for_tests();
    let state = b
        .state_input("acc", TensorType::f32(vec![2, 4]), StateRole::Recurrent)
        .unwrap();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![2, 4]))
        .unwrap();
    let next = b.binary(ElementwiseBinOp::Add, state, x).unwrap();
    let graph: Graph = b
        .finish(Outputs::new(next).with_state(&[(state, next)]))
        .unwrap();
    let steps = (0..4)
        .map(|s| x_step("x", &[2, 4], move |i| (i + 1) as f32 * (s + 1) as f32))
        .collect();
    Row {
        fixture: Fixture {
            name: "running_sum_state",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: true,
    }
}

fn bank() -> Vec<Row> {
    vec![
        add_consts(),
        sub_consts(),
        scale_shift_slot(),
        mul_sub_fractional(),
        running_sum_state(),
    ]
}

/// SC-001: the declared fixture bank, through the ordinary route onto the NPU, every step's output (which
/// is the carried state for the running sum) against the shared CPU oracle, element by element.
///
/// Mutation (device): in `XdnaDevice::replay` run the dispatch's buffers in reversed order (ABI argument
/// order corrupted) or skip `Op::Dispatch` (a dropped dispatch). The `sub_consts` row sees `b - a`, every
/// row sees a zero output where the dispatch was dropped.
#[test]
fn the_fixture_bank_matches_the_oracle_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    for row in bank() {
        let fixture = &row.fixture;
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
            .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        assert_eq!(outputs.len(), fixture.steps.len());
        for (i, (got, step)) in outputs.iter().zip(&fixture.steps).enumerate() {
            let want = oracle(step);
            assert_matches(fixture.name, i, got, &want, row.exact);
        }
    }
}

/// POOT-1254: the profile of a real XDNA device states the host cost of every replay call, and the waits for
/// the runs each replay executes are taken out of it. Mutations: remove `XdnaDevice::blocked_time` (the
/// trait's `None`), and no cost is stated; drop the `*blocked +=` in `XrtRun::start_and_wait`, and the
/// blocked time below is zero.
#[test]
fn xdna_replays_report_their_host_cost_without_their_runs() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let fixture = add_consts().fixture;
    let replay = poot_executor_parity::replay_cost::run_replay_host_cost_is_reported(
        &mut npu.engine,
        target,
        &fixture,
    )
    .unwrap();
    assert!(
        !replay.blocked.is_zero(),
        "an XDNA replay waits for its runs: {replay:?}"
    );
    eprintln!("xdna replay cost: {replay:?}");
}

/// POOT-1254: a replay builds no run object. Record builds one per dispatch, with its arguments set, and every
/// later step starts those same objects again: 64 steps of one recording, each over an input the step before
/// did not see, each result bit-exact against the oracle (a restart that reported the previous start's
/// completion would hand back the previous step's output). Mutation: build the run in `XdnaDevice::replay`
/// (`XrtRun::new` over the dispatch's arenas) and start that one; the device has built one run object per
/// start.
#[test]
fn xdna_replays_start_the_run_objects_record_built() {
    const STEPS: usize = 64;
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let mut row = scale_shift_slot();
    row.fixture.steps = (0..STEPS)
        .map(|s| {
            x_step("x", &[4, 8], move |i| {
                ((i * (s + 2) + s) % 23) as f32 - 11.0
            })
        })
        .collect();
    let fixture = &row.fixture;
    let (built, started) = (
        npu.engine.device().run_objects_built(),
        npu.engine.device().kernel_runs(),
    );

    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture).unwrap();
    assert_eq!(outputs.len(), STEPS);
    for (i, (got, step)) in outputs.iter().zip(&fixture.steps).enumerate() {
        let want = oracle(step);
        assert_matches(fixture.name, i, got, &want, row.exact);
    }

    let built = npu.engine.device().run_objects_built() - built;
    let started = npu.engine.device().kernel_runs() - started;
    assert!(built > 0, "record builds the run objects");
    assert_eq!(
        started,
        built * STEPS as u64,
        "{built} run objects for {STEPS} steps: each is started once per step, and no step builds another"
    );
}

/// `a + b` over two `[n]` constants.
fn add_of(name: &'static str, n: usize) -> Row {
    let b = Builder::for_tests();
    let x = b.constant("a", TensorType::f32(vec![n])).unwrap();
    let y = b.constant("b", TensorType::f32(vec![n])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("a", &[n], |i| (i % 97) as f32),
        constant("b", &[n], |i| (i % 13) as f32 * 2.0),
    ]);
    Row {
        fixture: Fixture {
            name,
            graph,
            store,
            steps: vec![Vec::new()],
        },
        exact: true,
    }
}

/// The elements of each of an add's three bindings that fill the tile: 2688 four-byte elements, double
/// buffered, three FIFOs, is 64512 bytes, 64 KiB less the core's 1 KiB stack. Measured on this device: 2688
/// links and runs, 2689 is refused by `aiecc` ("Failed to allocate buffer ... Not all requested buffers fit
/// in the available memory").
const FULL_TILE_ELEMENTS: usize = 2688;

/// The device's `tile_local_bytes` is the measured limit: an add that exactly fills the tile (2688 elements,
/// 64512 bytes) runs uncut and matches the oracle, and one element more per binding in an un-cuttable
/// single-row RMSNorm (`[1, 2689]` with weight `[2689]`, 64536 bytes) is refused by `package` as a typed
/// tile-local limit naming the equation before the toolchain runs (not as an `aiecc` allocation failure).
///
/// Mutation (limit): drop the `validate_recipe_tile_local` call in `validate_region_recipe`. The 2689-column
/// norm is admitted, linked, and `aiecc` fails with "Failed to allocate buffer"; the refusal assertion goes
/// red. Mutation (caps): `TILE_LOCAL_BYTES` of 65536; the first assertion fails.
#[test]
fn the_declared_tile_memory_is_the_size_that_links_and_runs() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let reserved = (3 * FULL_TILE_ELEMENTS * 4 * 2) as u32;
    let poot_graph_plan::Target::Npu(poot_graph_plan::NpuTarget::Aie { caps, .. }) = target else {
        panic!("the device's target is an AIE target");
    };
    assert_eq!(
        caps.tile_local_bytes,
        poot_target::Queried::Known(reserved),
        "the declared tile-local limit is what a full-tile add reserves"
    );

    let full = add_of("full_tile_add", FULL_TILE_ELEMENTS);
    let mut oracle = oracle_for(&full.fixture.graph, &full.fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &full.fixture)
        .expect("an add that fills the tile runs");
    assert_matches(
        full.fixture.name,
        0,
        &outputs[0],
        &oracle(&full.fixture.steps[0]),
        true,
    );

    // One row of RMSNorm of 2689 columns with a weight needs 3 * 2689 * 4 * 2 = 64536 bytes and cannot be
    // cut across columns: refused by packaging against the declared 64512-byte tile memory.
    let over_norm = {
        let cols = FULL_TILE_ELEMENTS + 1;
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1, cols])).unwrap();
        let w = b.constant("w", TensorType::f32(vec![cols])).unwrap();
        let out = poot_graph_ir::ops::rmsnorm(&b, x, w, 1e-5).unwrap();
        b.finish(out).unwrap()
    };
    let refusal = refusal_of(over_norm, target);
    let reserved_over = 3 * (FULL_TILE_ELEMENTS + 1) * 4 * 2;
    assert_eq!(
        refusal.missing,
        poot_graph_plan::Capability::AieLimit(poot_npu_artifacts::AieLimitRefusal::Exceeded {
            resource: "link recipe tile-local bytes",
            needed: reserved_over as u64,
            available: u64::from(reserved),
        }),
        "{refusal:?}"
    );
}

/// SC-002: equations the NPU has no lowering for are refused by the planner with a typed capability naming
/// the equation and the target, before any buffer is allocated or kernel linked. There is no matcher that
/// admits them and no panic: each is a `Refusal` value.
///
/// Mutation: in `plan_aie` (poot-graph-plan's matmul planner) let a batched matmul through as its last two
/// dimensions. It is admitted for the NPU and this row's `AieSchedule` expectation fails.
#[test]
fn equations_the_npu_cannot_lower_are_refused_with_typed_capabilities() {
    use poot_graph_ir::RedOp;
    use poot_graph_plan::Capability;

    let Some(npu) = npu() else { return };
    let target = npu.engine.device().target();
    let f32s = |shape: &[usize]| TensorType::f32(shape.to_vec());

    let narrowing_cast = {
        let b = Builder::for_tests();
        let x = b.constant("x", f32s(&[2, 3])).unwrap();
        let out = b.cast(x, poot_tensor::DType::BF16).unwrap();
        b.finish(out).unwrap()
    };
    let gpu_only = {
        let b = Builder::for_tests();
        let seed = b
            .constant("seed", TensorType::new(vec![2], poot_tensor::DType::I32))
            .unwrap();
        let out = b.random_uniform(seed, 4).unwrap();
        b.finish(out).unwrap()
    };
    // A dense or matching-batch matmul has a schedule (`aie_contraction.rs`); a non-trivial batch broadcast has none.
    let matmul = {
        let b = Builder::for_tests();
        let x = b.constant("x", f32s(&[2, 1, 2, 3])).unwrap();
        let y = b.constant("y", f32s(&[1, 3, 3, 2])).unwrap();
        let out = b.matmul(x, y).unwrap();
        b.finish(out).unwrap()
    };
    let collective = {
        let b = Builder::for_tests();
        let x = b.constant("x", f32s(&[2, 3])).unwrap();
        let out = b.all_reduce(x, RedOp::Sum, 0).unwrap();
        b.finish(out).unwrap()
    };

    let narrowing_cast = refusal_of(narrowing_cast, target);
    assert_eq!(
        narrowing_cast.missing,
        Capability::DtypeLowering,
        "{narrowing_cast:?}"
    );
    let gpu_only = refusal_of(gpu_only, target);
    assert_eq!(gpu_only.missing, Capability::GpuOnly, "{gpu_only:?}");
    let matmul = refusal_of(matmul, target);
    assert_eq!(matmul.missing, Capability::AieSchedule, "{matmul:?}");
    let collective = refusal_of(collective, target);
    assert_eq!(
        collective.missing,
        Capability::CollectiveInStage,
        "{collective:?}"
    );
    for refusal in [&narrowing_cast, &gpu_only, &matmul, &collective] {
        assert_eq!(
            refusal.target,
            poot_target::TargetId::Aie(poot_target::AieTargetId::Xdna2)
        );
    }
    assert!(
        npu.engine.device().memory().is_empty(),
        "no buffer was allocated for a refused plan"
    );
}

/// The device's byte accounting is its own and returns to zero: with an entry loaded and stepped the
/// device holds live bytes in the weight, input and activation roles, and after `unload` every buffer the
/// engine allocated, and the clones the recording held, is freed.
///
/// Mutation: keep the recording's buffers alive in `XdnaDevice::replay` (push each `Op::Dispatch` buffer
/// into `quarantine`). `live_bytes` stays nonzero after unload and this row fails.
#[test]
fn every_buffer_is_released_when_the_executable_is_unloaded() {
    use poot_executor::{Executor, NoSync, StepInputs};
    use std::sync::Arc;

    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let row = scale_shift_slot();
    let fixture = &row.fixture;
    let live = |engine: &Engine<XdnaDevice>| -> u64 {
        engine
            .device()
            .memory()
            .iter()
            .map(|(_, counters)| counters.live_bytes)
            .sum()
    };

    let exe = npu
        .engine
        .load_weights(
            Arc::new(fixture.store.clone()),
            poot_executor_parity::fixture_weights(fixture),
            None,
        )
        .expect("the weights load");
    let program = poot_executor_parity::staged_on(&npu.engine, fixture, target);
    let entry = npu
        .engine
        .add_entry(exe, &program)
        .expect("the entry compiles and loads");
    let mut inputs = StepInputs::new();
    for step in &fixture.steps[0] {
        inputs.push(step.key.clone(), step.tensor.shape(), step.tensor.view());
    }
    npu.engine
        .step(exe, entry, &inputs, &mut NoSync)
        .expect("the step runs");
    assert!(
        live(&npu.engine) > 0,
        "a loaded and stepped entry holds device buffers"
    );

    npu.engine.unload(exe).expect("the executable unloads");
    let memory = npu.engine.device().memory();
    assert!(!memory.is_empty(), "the device counted its allocations");
    for (role, counters) in &memory {
        assert!(counters.allocations > 0, "{role:?}");
        assert_eq!(
            counters.live_bytes, 0,
            "{role:?} holds {} bytes after unload",
            counters.live_bytes
        );
    }
}

/// Capture-and-replay: the second pass replays the recording over reset state and equals the first pass bit
/// for bit, for a stateless kernel over changing inputs and for the carried running sum.
///
/// Mutation: in `XdnaDevice::write_with` skip the `sync_to_device` (or the `fill`) so a reset or an input
/// write never reaches the buffer; the second pass reads stale state and differs.
#[test]
fn replaying_a_recording_over_reset_state_is_bit_identical() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    for row in [scale_shift_slot(), running_sum_state()] {
        let fixture = &row.fixture;
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_capture_replay(&mut npu.engine, target, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// A real linked elementwise add of `n` elements: the compiler's output for the ordinary sequential request,
/// linked by the real Peano and IRON driver, wrapped by the ordinary handle.
struct LinkedAdd {
    kernel: poot_codegen::CompiledKernel,
    words: std::num::NonZeroU32,
}

fn linked_add(n: usize) -> LinkedAdd {
    use poot_codegen::{CodegenTarget, KernelCache, Toolchain};
    use poot_kernelgen::{
        BodyLimits, Fold, FusedInput, FusedKernel, FusedScalarOp, KernelRequest, Layout, LeafId,
        LeafTy, PointwiseForm, PointwiseSpec, ViewOperand,
    };
    use poot_npu::aie_kernel_handle;
    use poot_npu::compile_aie;
    use poot_npu::test_support::single_tile_recipe;
    use poot_npu_artifacts::{AieBinding, AieShapeAbi};
    use poot_target::ArgAccess;
    use poot_target::{AieTargetId, BufferStorage};

    let shape = vec![n];
    let operand = || ViewOperand {
        shape: shape.clone(),
        layout: Layout::contiguous(&shape),
    };
    let leaf = |index| FusedInput::Leaf(LeafId::new(index));
    let request = KernelRequest::Pointwise(PointwiseSpec {
        out_shape: shape.clone(),
        numel: n,
        leaves: vec![operand(), operand()],
        kernel: FusedKernel::one_step(
            FusedScalarOp::Binary(poot_kernel_ir::BinOp::Add),
            vec![LeafTy::F32; 2],
            vec![leaf(0), leaf(1)],
        ),
        form: PointwiseForm::Float {
            fold: Fold {
                numel: n,
                two_d: false,
                width: 256,
            },
        },
    });
    let limits = BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(4096).unwrap(),
        max_locals: std::num::NonZeroUsize::new(256).unwrap(),
    };
    let generated = poot_kernelgen::serialized_schedule(&request, &limits).unwrap();
    let bindings = generated
        .accesses
        .iter()
        .enumerate()
        .map(|(index, a)| {
            let access = if a.writes {
                ArgAccess::Write
            } else {
                ArgAccess::Read
            };
            AieBinding::new(index, BufferStorage::f32(), access, &[n as u64], a.accessed).unwrap()
        })
        .collect();
    let abi = AieShapeAbi::new(bindings).unwrap();
    let dir = poot_test_util::unique_temp_path("npu-linked-add");
    std::fs::create_dir_all(&*dir).unwrap();
    let compiled = compile_aie(
        &[(&generated.body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &Toolchain::from_env(),
        &KernelCache::at(dir.join("cache"), CodegenTarget::AieCore),
        std::num::NonZeroU64::new(1 << 24).unwrap(),
    )
    .unwrap_or_else(|e| panic!("the real Peano and IRON toolchain links the add: {e}"));
    let words = std::num::NonZeroU32::new((compiled.artifact.instructions().len() / 4) as u32)
        .expect("a linked artifact has an instruction stream");
    let kernel = aie_kernel_handle(compiled.artifact);
    LinkedAdd { kernel, words }
}

fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

/// SC-002, the device's own side: everything it can refuse before XRT runs anything, on a real linked
/// kernel. A grid launch, an invocation of another stream, an argument count or element count that is not
/// the shape ABI, and a written output that is not last are each a typed [`XdnaError`]; the refusal leaves
/// the device healthy, and the valid dispatch that follows runs and computes the sum.
///
/// Whether a buffer holds the element count a dispatch asserts is not the device's question: the engine
/// bounds it by `buffer_elems` for every backend (`poot_executor::DispatchError::ArgExceedsBuffer`).
///
/// Mutation: delete the `check_bindings` call in `XdnaDevice::dispatch`. The one-element-short dispatch is
/// recorded, runs, and the device fails or computes over the wrong length instead of returning `Bindings`.
#[test]
fn a_dispatch_that_is_not_the_kernels_abi_is_refused_before_it_runs() {
    use poot_executor::{Arg, DeviceDispatch, LaunchKind};
    use poot_npu::XdnaError;
    use poot_npu_artifacts::AieInvocation;
    use poot_runtime_common::BufferRole;
    use poot_target::{AieTargetId, BufferStorage};

    const N: usize = 6;
    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    let linked = linked_add(N);
    let kernel = device
        .load_kernel("add", linked.kernel)
        .expect("the kernel loads");
    let alloc = |device: &mut XdnaDevice, role, n| {
        device
            .allocate(role, BufferStorage::f32(), n)
            .expect("allocate")
    };
    let a = alloc(&mut device, BufferRole::Weight, N);
    let b = alloc(&mut device, BufferRole::Weight, N);
    let out = alloc(&mut device, BufferRole::Activation, N);
    poot_executor::write_slice(&mut device, &a, 0, &f32_bytes((0..N).map(|i| i as f32))).unwrap();
    poot_executor::write_slice(
        &mut device,
        &b,
        0,
        &f32_bytes((0..N).map(|i| 100.0 + i as f32)),
    )
    .unwrap();

    let invocation = AieInvocation::new(AieTargetId::Xdna2, linked.words);
    let aie = LaunchKind::Aie(invocation);
    let arg = |buffer, elems| Arg {
        buffer,
        offset: 0,
        elems,
    };
    let try_dispatch = |device: &mut XdnaDevice,
                        launch: LaunchKind,
                        inputs: &[Arg<'_, XdnaDevice>],
                        output: Arg<'_, XdnaDevice>| {
        device.begin().unwrap();
        let result = device.dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs,
            output,
            launch,
            work: 0,
        });
        device.abort().unwrap();
        result
    };
    let inputs = [arg(&a, N), arg(&b, N)];

    let grid = LaunchKind::Grid {
        threads: [N as u32, 1, 1],
        workgroup: [1, 1, 1],
    };
    assert!(matches!(
        try_dispatch(&mut device, grid, &inputs, arg(&out, N)),
        Err(XdnaError::GridLaunch { threads: [6, 1, 1] })
    ));
    let graph = LaunchKind::VpuGraph(poot_npu_artifacts::VpuInvocation::new(
        poot_target::VpuTargetId::Npu4,
        0,
    ));
    assert!(matches!(
        try_dispatch(&mut device, graph, &inputs, arg(&out, N)),
        Err(XdnaError::GraphLaunch)
    ));
    let other_stream = LaunchKind::Aie(AieInvocation::new(
        AieTargetId::Xdna2,
        std::num::NonZeroU32::new(linked.words.get() + 1).unwrap(),
    ));
    assert!(matches!(
        try_dispatch(&mut device, other_stream, &inputs, arg(&out, N)),
        Err(XdnaError::InvocationMismatch { .. })
    ));
    assert!(matches!(
        try_dispatch(&mut device, aie, &inputs[..1], arg(&out, N)),
        Err(XdnaError::Bindings { .. })
    ));
    assert!(matches!(
        try_dispatch(&mut device, aie, &inputs, arg(&out, N - 1)),
        Err(XdnaError::Bindings { .. })
    ));

    // The refusals left the device usable: the valid dispatch runs and computes a + b.
    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &inputs,
            output: arg(&out, N),
            launch: aie,
            work: 0,
        })
        .expect("the valid dispatch is recorded");
    let recording = device.finish().unwrap();
    device.begin_step().unwrap();
    device.replay(&recording).expect("the recording runs");
    device.synchronize().unwrap();
    let mut bytes = vec![0u8; N * 4];
    device.read(&out, &mut bytes).unwrap();
    let got: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let want: Vec<f32> = (0..N).map(|i| 100.0 + 2.0 * i as f32).collect();
    assert_eq!(got, want);
}

/// SC-002, load side: a kernel that is not a linked AIE artifact is refused by the device before XRT is
/// touched, a typed [`XdnaError::NotAnAieKernel`] naming the kernel and its target.
///
/// Mutation: in `XdnaDevice::load_kernel` replace the `let ... else` refusal with `unreachable!()`-free
/// handling that proceeds (returns `Ok` with a dummy kernel); the row's `Err` assertion goes red.
#[test]
fn a_byte_artifact_kernel_is_refused_at_load() {
    use poot_codegen::{compile_kernel, kernel_handle};
    use poot_npu::XdnaError;
    use poot_target::Backend;

    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let dir = std::env::temp_dir().join(format!("poot-xdna-byte-kernel-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let artifact = compile_kernel(
        &body,
        Backend::Nvptx,
        &poot_codegen::artifact_path(&dir, "ptx_add", poot_codegen::CodegenTarget::Nvptx),
    )
    .expect("the add kernel compiles to PTX");
    let _ = std::fs::remove_dir_all(&dir);
    let handle = kernel_handle(&body, &artifact).unwrap();
    let error = device
        .load_kernel("ptx_add", handle)
        .err()
        .expect("refused");
    assert!(
        matches!(&error, XdnaError::NotAnAieKernel { key, .. } if key == "ptx_add"),
        "{error:?}"
    );
    assert!(device.memory().is_empty(), "nothing was allocated");
}

/// SC-002, load side, the region ABI: a dispatch ends with its written `output`, so an artifact whose last
/// binding is read-only has no tensor to pass there and is refused by the device before XRT is touched, a
/// typed [`XdnaError::LastBindingRead`] naming the kernel. The artifact here is synthetic (an `xclbin2` magic
/// and one instruction word): the refusal is raised before the device reads either.
///
/// Mutation: delete the last-binding check in `XdnaDevice::load_artifact`. The load reaches XRT, which
/// rejects the synthetic xclbin as an `Xrt` error, and the match below goes red.
#[test]
fn an_artifact_whose_last_binding_is_read_only_is_refused_at_load() {
    use poot_npu::XdnaError;
    use poot_npu_artifacts::{AieBinding, AieLinkedArtifact, AieShapeAbi};
    use poot_target::ArgAccess;
    use poot_target::{AieTargetId, BufferStorage};

    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    let binding = |i, access| AieBinding::new(i, BufferStorage::f32(), access, &[4], 4).unwrap();
    let abi = AieShapeAbi::new(vec![
        binding(0, ArgAccess::Write),
        binding(1, ArgAccess::Read),
    ])
    .unwrap();
    let artifact = AieLinkedArtifact::new(
        b"xclbin2\0synthetic".to_vec(),
        b"IIII".to_vec(),
        "MLIR_AIE",
        abi,
        AieTargetId::Xdna2,
        "synthetic toolchain",
        0,
    )
    .unwrap();
    let error = device
        .load_kernel("read_last", poot_npu::aie_kernel_handle(artifact))
        .err()
        .expect("refused");
    assert!(
        matches!(&error, XdnaError::LastBindingRead { key } if key == "read_last"),
        "{error:?}"
    );
    assert_eq!(
        device.kernels_loaded(),
        0,
        "nothing reached a hardware context"
    );
    assert!(device.memory().is_empty(), "nothing was allocated");
}

/// POOT-1738: upfront xclbin validation happens at `load_kernel` with zero open hardware contexts, never
/// deferred to replay. Corrupt xclbin bytes and a valid xclbin missing the requested kernel name are both
/// refused at `load_kernel`, leaving the device healthy with zero resident contexts.
///
/// Mutation: omit the `if (!k)` check in `poot_xrt_kernel_register`; loading `"MISSING_KERNEL"` crashes or
/// returns an unvalidated kernel instead of `"kernel not found in xclbin"`.
#[test]
fn a_corrupt_xclbin_is_refused_at_load() {
    use poot_codegen::KernelCode;
    use poot_npu::XdnaError;
    use poot_npu_artifacts::{AieBinding, AieLinkedArtifact, AieShapeAbi};
    use poot_target::{AieTargetId, ArgAccess, BufferStorage};

    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    let binding = |i, access| AieBinding::new(i, BufferStorage::f32(), access, &[4], 4).unwrap();
    let abi = AieShapeAbi::new(vec![
        binding(0, ArgAccess::Read),
        binding(1, ArgAccess::Write),
    ])
    .unwrap();
    let corrupt = AieLinkedArtifact::new(
        b"xclbin2\0corrupt_payload".to_vec(),
        b"IIII".to_vec(),
        "MLIR_AIE",
        abi,
        AieTargetId::Xdna2,
        "synthetic toolchain",
        0,
    )
    .unwrap();
    let err = device
        .load_kernel("corrupt", poot_npu::aie_kernel_handle(corrupt))
        .err()
        .expect("corrupt xclbin refused at load");
    assert!(
        matches!(
            &err,
            XdnaError::Xrt {
                operation: "kernel load",
                ..
            }
        ),
        "{err:?}"
    );
    assert_eq!(device.kernels_loaded(), 0);
    assert_eq!(device.resident_hw_contexts(), 0);

    // Valid xclbin with a missing kernel entry name: refused upfront by `if (!k)` before opening a context.
    let valid = linked_add(6);
    let KernelCode::Aie(artifact) = valid.kernel.code() else {
        panic!("expected AIE artifact");
    };
    let missing_name = AieLinkedArtifact::new(
        artifact.xclbin().to_vec(),
        artifact.instructions().to_vec(),
        "MISSING_KERNEL",
        artifact.abi().clone(),
        artifact.target(),
        artifact.toolchain(),
        0,
    )
    .unwrap();
    let err = device
        .load_kernel("missing_name", poot_npu::aie_kernel_handle(missing_name))
        .err()
        .expect("missing kernel name refused at load");
    assert!(
        matches!(
            &err,
            XdnaError::Xrt { operation: "kernel load", source }
                if source.to_string().contains("kernel not found in xclbin")
        ),
        "{err:?}"
    );
    assert_eq!(device.kernels_loaded(), 0);
    assert_eq!(device.resident_hw_contexts(), 0);
    // The device stays healthy after both load refusals.
    device.synchronize().expect("device remains healthy");
}

/// Failure lifetime: a run that does not complete within the device's deadline is a typed `Xrt` error, the
/// device is poisoned (every later call is `Poisoned`, none touches XRT), and the buffers the run named stay
/// allocated and charged: nothing the hardware may still write is freed under it.
///
/// The deadline is one microsecond from the run's start, which no completion is seen within: one the host
/// sees later, because it was held up or because the run was still going when it stopped waiting, is a miss
/// all the same. The run itself completes harmlessly.
///
/// Mutation: in `XdnaDevice::run` drop the `self.poisoned = true` assignment (or the arenas' quarantine). The replay after the timeout
/// is attempted again instead of returning `Poisoned`. Mutation: in `poot_xrt_run_start_and_wait` return success on
/// `ERT_CMD_STATE_COMPLETED` before looking at the clock; on a loaded host the replay sometimes succeeds
/// (repeat the row beside more busy processes than the host has cores).
#[test]
fn a_run_that_misses_its_deadline_poisons_the_device_and_keeps_its_buffers() {
    use poot_executor::{Arg, DeviceDispatch, LaunchKind};
    use poot_npu::XdnaError;
    use poot_npu_artifacts::AieInvocation;
    use poot_runtime_common::BufferRole;
    use poot_target::{AieTargetId, BufferStorage};

    const N: usize = 6;
    let config = XdnaConfig {
        run_timeout: std::time::Duration::from_micros(1),
        ..XdnaConfig::default()
    };
    let Some((_lock, mut device)) = device(config) else {
        return;
    };
    let linked = linked_add(N);
    let kernel = device
        .load_kernel("add", linked.kernel)
        .expect("the kernel loads");
    let a = device
        .allocate(BufferRole::Weight, BufferStorage::f32(), N)
        .unwrap();
    let b = device
        .allocate(BufferRole::Weight, BufferStorage::f32(), N)
        .unwrap();
    let out = device
        .allocate(BufferRole::Activation, BufferStorage::f32(), N)
        .unwrap();
    let inputs = [
        Arg {
            buffer: &a,
            offset: 0,
            elems: N,
        },
        Arg {
            buffer: &b,
            offset: 0,
            elems: N,
        },
    ];
    device.begin().unwrap();
    device
        .dispatch(DeviceDispatch {
            kernel: &kernel,
            inputs: &inputs,
            output: Arg {
                buffer: &out,
                offset: 0,
                elems: N,
            },
            launch: LaunchKind::Aie(AieInvocation::new(AieTargetId::Xdna2, linked.words)),
            work: 0,
        })
        .unwrap();
    let recording = device.finish().unwrap();
    device.begin_step().unwrap();

    let error = device
        .replay(&recording)
        .expect_err("the deadline is missed");
    assert!(
        matches!(&error, XdnaError::Xrt { operation: "kernel run", source } if source.to_string().contains("timed out")),
        "{error:?}"
    );
    assert!(matches!(
        device.replay(&recording),
        Err(XdnaError::Poisoned)
    ));
    assert!(matches!(device.synchronize(), Err(XdnaError::Poisoned)));
    assert!(matches!(
        device.allocate(BufferRole::Activation, BufferStorage::f32(), 1),
        Err(XdnaError::Poisoned)
    ));

    drop((inputs, recording));
    drop((a, b, out));
    let live: u64 = device.memory().iter().map(|(_, c)| c.live_bytes).sum();
    // The three tensors, and the two arenas the run gathered them into: the two reads share one, the
    // written output has the other.
    assert_eq!(
        live,
        (3 * N * 4 + 3 * N * 4) as u64,
        "the failed run's three buffers and two arenas stay charged after every handle to them dropped"
    );
}

/// POOT-1276 SC-005: the device exports exactly the mechanisms its topology declares for export, and
/// answers `Unsupported` for every other. It declares none until POOT-1280.
///
/// Mutation: declare `DmaBuf` for export in `XdnaDevice::memory_topology` without implementing
/// `Device::export`; the row goes red.
#[test]
fn the_xdna_device_exports_exactly_the_mechanisms_it_declares() {
    let Some((_lock, mut device)) = device(XdnaConfig::default()) else {
        return;
    };
    poot_executor::test_support::assert_shares_as_declared(&mut device);
}

/// The XDNA device reports the `Host` memory domain (its buffers are system DRAM, the memory the iGPU
/// shares), declares `DmaBuf` import, states the host's memory size, and calibrates its staging,
/// visibility and completion-wait costs at open (POOT-1280). A target set holding it keys it with a `Host`
/// GPU.
/// Mutation: make `XdnaDevice::memory_topology` report `Local`, omit `DmaBuf` import, or skip `calibrate`
/// at open; this row goes red.
#[test]
fn the_xdna_device_reports_the_host_domain_and_keys_with_a_host_gpu() {
    use poot_graph_plan::multi_device::DomainKey;
    use poot_graph_plan::staged::{DeviceId, TargetSet};
    use poot_runtime_common::host_memory::meminfo_bytes;
    use poot_target::{MemoryDomain, MemoryTopology, Queried, ShareMechanism};

    let Some((_lock, device)) = device(XdnaConfig::default()) else {
        return;
    };
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("Linux states its memory");
    let total = meminfo_bytes(&meminfo, "MemTotal").expect("a total");
    let topology = device.memory_topology();
    assert_eq!(topology.domain, MemoryDomain::Host);
    assert_eq!(topology.host_memory_bytes, Queried::Known(total));
    assert!(topology.share.export.is_empty());
    assert_eq!(topology.share.import, &[ShareMechanism::DmaBuf]);
    let Queried::Known(staging) = topology.staging else {
        panic!("staging cost is calibrated at open: {topology:?}");
    };
    assert!(
        staging.bytes_per_second.get() > 0,
        "staging bandwidth must be positive: {staging:?}"
    );
    assert_eq!(topology.visibility_ns, Queried::Known(0));
    let Queried::Known(wait_ns) = topology.completion_wait_ns else {
        panic!("completion wait is calibrated at open: {topology:?}");
    };
    assert!(wait_ns > 0, "completion wait must be positive: {wait_ns}");

    let host = MemoryTopology::unmeasured(MemoryDomain::Host).on_host_of(Queried::Known(total));
    let set = TargetSet::new(vec![
        (DeviceId(0), device.target(), topology),
        // The iGPU of the same box: its rocm row asserts this domain.
        (DeviceId(1), device.target(), host),
    ])
    .expect("distinct devices");
    assert_eq!(set.domain_key(DeviceId(0)), Some(DomainKey::Host));
    assert_eq!(set.domain_key(DeviceId(0)), set.domain_key(DeviceId(1)));
}

/// POOT-1727: `XdnaConfig::step_widths` flows into `AieCaps::step_widths` on the real XDNA2 device; a model
/// step whose width is not configured is refused with `PlanError::StepWidth` before any linking or hardware
/// context load (`kernels_loaded() == 0`), while a configured width compiles, links, loads one hardware
/// context and runs on `/dev/accel/accel0` matching the CPU oracle.
///
/// Mutation: ignore `config.step_widths` in `XdnaDevice::open_with` (leave `StepWidths::NONE`); the
/// `caps().step_widths` check and the configured-width compile fail.
/// Mutation: drop the `target.step_widths()` check in `compile_in_homes`; the 128-token step compiles instead
/// of returning `PlanError::StepWidth`.
#[test]
fn a_step_of_a_width_the_operator_did_not_configure_is_refused_before_linking() {
    use poot_eval::test_support::StepFixture;
    use poot_eval::test_support::weight_map_oracle::oracle_for;
    use poot_executor::{Engine, Executor};
    use poot_executor_parity::Fixture;
    use poot_graph_ir::{Builder, IndexRange, Slot, SlotKey, TensorType};
    use poot_graph_plan::staged::StagedCompileError;
    use poot_graph_plan::{CompileError, CompileLimits, PlanError};
    use poot_quant::weights::WeightStore;
    use poot_target::StepWidths;
    use poot_tensor::{DType, HostTensor};

    let step_fixture = |tokens: usize| -> Fixture {
        let b = Builder::for_tests();
        let pos = b
            .slot_ranged(
                Slot::Pos,
                TensorType::new(vec![1, tokens], DType::I32),
                IndexRange::below(256).unwrap(),
            )
            .unwrap();
        let out = b.cast(pos, DType::F32).unwrap();
        let graph = b.finish(out).unwrap();
        let values: Vec<i32> = (0..tokens as i32).collect();
        Fixture {
            name: "xdna_step_width",
            graph,
            store: WeightStore::builder().build(),
            steps: vec![vec![StepFixture {
                key: SlotKey::new(Slot::Pos, None),
                tensor: HostTensor::i32(vec![1, tokens], values),
            }]],
        }
    };

    let configured = StepWidths::new([64]).expect("64 is a power of two");
    let Some((_lock, dev)) = device(XdnaConfig {
        step_widths: configured,
        ..XdnaConfig::default()
    }) else {
        return;
    };
    assert_eq!(dev.caps().step_widths, configured);
    let mut engine = Engine::new(dev);
    let target = engine.device().target();

    // Unconfigured width: refused at compile time before any linking or hardware-context load.
    let refused = step_fixture(128);
    let error = poot_graph_plan::test_support::compile_single(
        &refused.graph,
        target,
        &engine.compile_options(CompileLimits::STANDARD),
    );
    match &error {
        Err(StagedCompileError::Compile(CompileError::Plan(plan))) => assert!(
            matches!(
                &**plan,
                PlanError::StepWidth { width: 128, configured: got } if *got == configured
            ),
            "{plan:?}"
        ),
        Err(other) => panic!("expected PlanError::StepWidth, got {other:?}"),
        Ok(_) => panic!("a 128-token step compiled on a device configured for {configured:?}"),
    }
    assert_eq!(
        engine.device().kernels_loaded(),
        0,
        "no hardware context loaded for the refused width"
    );

    // Configured width: compiles, links, loads one hardware context and matches the CPU oracle.
    let accepted = step_fixture(64);
    let mut oracle = oracle_for(&accepted.graph, &accepted.store);
    let outputs = poot_executor_parity::run_outputs(&mut engine, target, &accepted)
        .unwrap_or_else(|e| panic!("configured width failed on XDNA2: {e}"));
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0], oracle(&accepted.steps[0]));
    assert_eq!(
        engine.device().kernels_loaded(),
        1,
        "one hardware context loaded for the configured step width"
    );
}
