//! POOT-1280: zero-copy shared memory between AMD ROCm (`gfx1151`) and AMD XDNA2 (`/dev/accel/accel0`) on
//! Strix Halo.
//!
//! On Linux 7.3.5 + ROCm 7.13, KFD refuses foreign `amdxdna` dma-buf imports (`AMDKFD_IOC_GET_DMABUF_INFO =
//! -EINVAL`), while ROCm's `hsa_amd_portable_export_dmabuf` exports GPU-pool allocations (at a byte offset
//! inside ROCr's backing TTM slab) that `amdxdna` (`xrt::bo(device, fd)`) and Vulkan
//! (`VK_EXT_external_memory_dma_buf`) both import with zero copy.
//!
//! These rows verify:
//! - SC-001: both directions over one shared home (XDNA2 writes -> ROCm kernel reads, ROCm kernel writes ->
//!   XDNA2 reads) with zero staging bytes and exact element parity, exporter lifetime retention until the last
//!   importer and recording drop, zero file-descriptor leaks across sub-allocated slab offsets, host-write
//!   visibility after export, and ROCm -> wgpu import at both zero and non-zero offsets with Vulkan validation
//!   silent.
//! - SC-002: explicit system-scope visibility (`HSA_FENCE_SCOPE_SYSTEM` on ROCm AQL packets; coherent imported
//!   pages on XDNA2) over L2-resident 64 KiB buffers across 16 rounds.
//! - SC-003: open-time link calibration on both `RocmDevice` and `XdnaDevice` (`staging`, `visibility_ns`,
//!   `completion_wait_ns`) feeding `StateExchange::Shared` (`SharedCost::seconds`) and `RouteCost::seconds`.
//!
//! ```text
//! flock /tmp/poot-gpu.lock \
//!   nix develop .#npu -c cargo nextest run -p poot-npu-rows --features xdna --test xdna_shared --test-threads=1 --no-capture
//! ```

#![cfg(feature = "xdna")]
#![expect(
    unsafe_code,
    reason = "asking the Vulkan loader for its layers is an unsafe call"
)]

mod common;

use std::os::fd::AsFd;
use std::sync::Arc;

use poot_executor::{
    Coordinator, CoordinatorDevice, Device, Executor, NoSync, StepInputs, write_slice,
};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, Graph, Outputs, Slot, SlotKey, StateRole, TensorType,
};
use poot_graph_plan::CompileLimits;
use poot_graph_plan::multi_device::{
    Allocation, DeviceId, ReaderOrdering, Route, StateExchange, plan_residency, state_exchange,
};
use poot_graph_plan::staged::TargetSet;
use poot_graph_plan::test_support::compile_homed;
use poot_npu::XdnaDevice;
use poot_quant::weights::WeightStore;
use poot_rocm_device::device::RocmDevice;
use poot_runtime_common::device_skip::{fail_if_required, open_or_skip};
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::{BufferStorage, MemoryTopology, Queried, ShareMechanism, ShareMechanisms};
use poot_tensor::HostTensor;
use poot_weights::WeightMap;
use poot_wgpu_device::device::WgpuDevice;

/// XDNA2's device id: the importer.
const XDNA: DeviceId = DeviceId(0);
/// ROCm's device id: the exporter.
const ROCM: DeviceId = DeviceId(1);
/// 64 x 256 f32 = 16,384 elements = 64 KiB: fits cleanly inside gfx1151 L2 cache so stale GPU cache lines
/// surface immediately if system-scope visibility fences are dropped (SC-002), while remaining exact on both
/// AIE2p and gfx1151 for integer-valued floats.
const ROWS: usize = 64;
const WIDTH: usize = 256;
const ELEMS: usize = ROWS * WIDTH;

fn check_toolchain() -> bool {
    let get = |name: &str| std::env::var(name).ok();
    for variable in ["POOT_AIE_LLC", "POOT_AIE_IRON"] {
        if get(variable).is_none() {
            let missing = format!("${variable} is unset (run under `nix develop .#npu`)");
            let reason = fail_if_required(DeviceBackend::Npu, get, missing);
            eprintln!("POOT-SKIP: NPU toolchain unavailable: {reason}");
            return false;
        }
    }
    true
}

fn xdna() -> Option<XdnaDevice> {
    if !check_toolchain() {
        return None;
    }
    open_or_skip(DeviceBackend::Npu, XdnaDevice::open())
}

fn rocm() -> Option<RocmDevice> {
    open_or_skip(DeviceBackend::Rocm, RocmDevice::open(false, None))
}

fn wgpu_device() -> Option<WgpuDevice> {
    open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())
}

fn require_validation() {
    if !cfg!(debug_assertions) {
        panic!("wgpu-hal records validation errors in a debug build only");
    }
    // SAFETY: loading the Vulkan loader and enumerating its layers, which retains nothing.
    let layers = unsafe {
        let entry = ash::Entry::load().expect("the Vulkan loader");
        entry
            .enumerate_instance_layer_properties()
            .expect("the layers")
    };
    assert!(
        layers
            .iter()
            .any(|layer| layer.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation")),
        "VK_LAYER_KHRONOS_validation is not installed"
    );
}

#[track_caller]
fn assert_validation_silent() {
    let reported = wgpu_hal::VALIDATION_CANARY.get_and_reset();
    assert!(reported.is_empty(), "Vulkan validation: {reported:#?}");
}

fn open_fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("/proc/self/fd readable")
        .count()
}

fn state(b: &Builder) -> poot_graph_ir::Traced {
    b.state_input(
        "s",
        TensorType::f32(vec![ROWS, WIDTH]),
        StateRole::Recurrent,
    )
    .expect("a state")
}

/// A step that writes `next = a + b` into the carried state. With integer-valued f32 inputs well below 2^24,
/// `a + b` is exact bit-for-bit on both AIE2p and gfx1151.
fn writing_step() -> Graph {
    let b = Builder::for_tests();
    let carried = state(&b);
    let a = b
        .slot_named(Slot::Activation, "a", TensorType::f32(vec![ROWS, WIDTH]))
        .expect("a");
    let delta = b
        .slot_named(Slot::Activation, "b", TensorType::f32(vec![ROWS, WIDTH]))
        .expect("b");
    let next = b.binary(ElementwiseBinOp::Add, a, delta).expect("an add");
    b.finish(Outputs::new(next).with_state(&[(carried, next)]))
        .expect("the writing step")
}

/// A step that reads the carried state in a real compute kernel (`out = carried + bias`) and leaves it
/// unchanged.
fn reading_step() -> Graph {
    let b = Builder::for_tests();
    let carried = state(&b);
    let bias = b
        .slot_named(Slot::Activation, "bias", TensorType::f32(vec![ROWS, WIDTH]))
        .expect("bias");
    let out = b
        .binary(ElementwiseBinOp::Add, carried, bias)
        .expect("an add");
    b.finish(Outputs::new(out).with_state(&[(carried, carried)]))
        .expect("the reading step")
}

fn key(name: &str) -> SlotKey {
    SlotKey::new(Slot::Activation, Some(name))
}

/// Over a coordinator of XDNA2 and ROCm, the planner gives the state one shared home exported by ROCm and
/// imported by XDNA2. 16 rounds each write fresh values on `writer` and read them through a compute kernel on
/// `reader`: every word arrives exact, with zero transfers, zero staged bytes, zero staging allocations, and
/// zero coordinator host waits.
fn exchange_through_the_shared_home(writer: DeviceId, reader: DeviceId) {
    let _lock = common::xdna_lock();
    let Some((xdna_dev, rocm_dev)) = xdna().zip(rocm()) else {
        return;
    };
    let mut coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(XDNA, xdna_dev),
        CoordinatorDevice::new(ROCM, rocm_dev),
    ])
    .expect("the two devices form a coordinator");
    let targets = coordinator.target_set();
    let options = coordinator.compile_options(CompileLimits::STANDARD);
    let plan = Arc::new(
        plan_residency(&writing_step(), &targets, &[XDNA, ROCM], &options)
            .expect("the split is planned"),
    );
    let [homed] = plan.states() else {
        panic!("one state: {:?}", plan.states());
    };
    let [home] = homed.homes.as_slice() else {
        panic!("one home: {:?}", homed.homes);
    };
    assert_eq!(
        home.allocation,
        Allocation::Shared {
            exporter: ROCM,
            importers: vec![XDNA],
            mechanism: ShareMechanism::DmaBuf,
        }
    );

    let compile = |graph: Graph, device| {
        compile_homed(&graph, &targets, device, Some(Arc::clone(&plan)), &options)
            .expect("the step compiles over its home")
    };
    let (writing, reading) = (
        compile(writing_step(), writer),
        compile(reading_step(), reader),
    );
    let exe = coordinator
        .load_weights(
            Arc::new(WeightStore::builder().build()),
            Arc::new(WeightMap::default()),
            Some(plan),
        )
        .expect("the homes are made");
    let writing = coordinator
        .add_entry(exe, &writing)
        .expect("the writer's step");
    let reading = coordinator
        .add_entry(exe, &reading)
        .expect("the reader's step");

    for round in 0..16usize {
        let base: Vec<f32> = (0..ELEMS)
            .map(|i| ((round * 17 + i) % 4096) as f32)
            .collect();
        let delta: Vec<f32> = (0..ELEMS)
            .map(|i| ((round * 31 + (i % 97)) % 1024) as f32)
            .collect();
        let bias: Vec<f32> = (0..ELEMS).map(|i| ((round + i) % 256) as f32).collect();

        let a_tensor = HostTensor::f32(vec![ROWS, WIDTH], base.clone());
        let b_tensor = HostTensor::f32(vec![ROWS, WIDTH], delta.clone());
        let mut write_inputs = StepInputs::new();
        write_inputs.push(key("a"), a_tensor.shape(), a_tensor.view());
        write_inputs.push(key("b"), b_tensor.shape(), b_tensor.view());
        coordinator
            .step(exe, writing, &write_inputs, &mut NoSync)
            .expect("the writer writes");

        let bias_tensor = HostTensor::f32(vec![ROWS, WIDTH], bias.clone());
        let mut read_inputs = StepInputs::new();
        read_inputs.push(key("bias"), bias_tensor.shape(), bias_tensor.view());
        let read = coordinator
            .step(exe, reading, &read_inputs, &mut NoSync)
            .expect("the reader reads")
            .to_host()
            .expect("the output reads");
        let got = read.to_f32().expect("f32 words");

        let wrong = (0..ELEMS)
            .filter(|&i| {
                let expected = base[i] + delta[i] + bias[i];
                got[i].to_bits() != expected.to_bits()
            })
            .count();
        assert_eq!(
            wrong, 0,
            "round {round} ({writer:?} -> {reader:?}): {wrong} / {ELEMS} mismatched elements"
        );
    }

    for device in coordinator.counters().devices {
        assert_eq!(
            (
                device.transfers,
                device.staged_bytes,
                device.staging_allocations,
                device.host_waits,
            ),
            (0, 0, 0, 0),
            "{device:?}"
        );
    }
    coordinator.unload(exe).expect("unloads");
}

/// SC-001 + SC-002: XDNA2 writes the shared home (imported from ROCm's dma-buf export) and ROCm's compute
/// kernel reads it back across 16 rounds with zero staging bytes and exact element parity.
///
/// Mutations, each red:
/// - Copy once at `XdnaDevice::import` into an owned `XrtBo`: later XDNA2 writes never reach ROCm's home.
/// - Replace `HSA_FENCE_SCOPE_SYSTEM` with `HSA_FENCE_SCOPE_AGENT` in `poot-rocm-runtime/src/aql.rs`:
///   ROCm reads stale L2 cache lines from earlier rounds.
#[test]
fn what_xdna2_writes_into_a_shared_home_rocm_reads_with_nothing_staged() {
    exchange_through_the_shared_home(XDNA, ROCM);
}

/// SC-001 + SC-002 (reverse direction): ROCm's compute kernel writes the shared home and XDNA2 reads it back
/// across 16 rounds with zero staging bytes and exact element parity.
///
/// Mutations, each red:
/// - Copy once at `XdnaDevice::import` into an owned `XrtBo`: later ROCm writes never reach XDNA2.
/// - Replace `HSA_FENCE_SCOPE_SYSTEM` with `HSA_FENCE_SCOPE_AGENT` in `poot-rocm-runtime/src/aql.rs`:
///   ROCm's writes remain dirty in GPU L2 and XDNA2 reads stale words.
#[test]
fn what_rocm_writes_into_a_shared_home_xdna2_reads_with_nothing_staged() {
    exchange_through_the_shared_home(ROCM, XDNA);
}

/// SC-003: both `RocmDevice` and `XdnaDevice` declare their dma-buf share capabilities and calibrated link
/// costs (`staging`, `visibility_ns`, `completion_wait_ns`) at open. `state_exchange` returns
/// `StateExchange::Shared` with ROCm as exporter, `ReaderOrdering::HostWait`, and a measured positive
/// `SharedCost::seconds()`, and a staged route over the same calibrated topologies returns a measured positive
/// `RouteCost::seconds()`.
///
/// Mutations, each red: leave `links` uncalibrated in `RocmContext::new_with_options`, or omit `calibrate`
/// in `XdnaDevice::open_with` (the costs turn `Unknown`).
#[test]
fn both_devices_declare_the_dma_buf_they_share_and_what_it_costs() {
    let _lock = common::xdna_lock();
    let Some((xdna_dev, rocm_dev)) = xdna().zip(rocm()) else {
        return;
    };
    let (wide, narrow) = (xdna_dev.memory_topology(), rocm_dev.memory_topology());
    println!("RECEIPT xdna {:?}: {wide:?}", xdna_dev.identity());
    println!("RECEIPT rocm {:?}: {narrow:?}", rocm_dev.identity());

    let dma_buf: &[ShareMechanism] = &[ShareMechanism::DmaBuf];
    assert_eq!(
        (wide.share.export, wide.share.import),
        ([].as_slice(), dma_buf),
        "XDNA2 imports dma-buf on Strix Halo"
    );
    assert_eq!(
        (narrow.share.export, narrow.share.import),
        (dma_buf, [].as_slice()),
        "ROCm exports dma-buf on Strix Halo"
    );

    let assert_calibrated = |name: &str, topology: MemoryTopology| {
        let staging = topology
            .staging
            .known()
            .unwrap_or_else(|| panic!("{name}: staging cost unknown: {topology:?}"));
        assert!(
            staging.bytes_per_second.get() > 0,
            "{name}: staging bandwidth must be positive: {staging:?}"
        );
        assert_eq!(
            topology.visibility_ns,
            Queried::Known(0),
            "{name}: visibility_ns should be Known(0): {topology:?}"
        );
        let wait = topology
            .completion_wait_ns
            .known()
            .unwrap_or_else(|| panic!("{name}: completion_wait_ns unknown: {topology:?}"));
        assert!(
            wait > 0,
            "{name}: completion_wait_ns must be positive: {topology:?}"
        );
    };
    assert_calibrated("xdna", wide);
    assert_calibrated("rocm", narrow);

    let targets = TargetSet::new(vec![
        (XDNA, xdna_dev.target(), wide),
        (ROCM, rocm_dev.target(), narrow),
    ])
    .expect("two devices");
    for (writer, reader) in [(XDNA, ROCM), (ROCM, XDNA)] {
        let Some(StateExchange::Shared {
            mechanism,
            exporter,
            cost,
        }) = state_exchange(&targets, writer, reader)
        else {
            panic!("{writer:?} to {reader:?} is not shared");
        };
        assert_eq!(
            (mechanism, exporter, cost.ordering()),
            (ShareMechanism::DmaBuf, ROCM, ReaderOrdering::HostWait)
        );
        let seconds = cost.seconds().expect("every shared-cost term measured");
        assert!(seconds > 0.0, "{writer:?} to {reader:?}");
        println!(
            "RECEIPT shared exchange {writer:?} to {reader:?}: {:.2} us",
            seconds * 1e6
        );
    }

    // Verify `RouteCost::seconds` is also `Ok(positive)` over both devices' calibrated staging and wait costs.
    let mut wide_no_share = wide;
    wide_no_share.share = ShareMechanisms::NONE;
    let mut narrow_no_share = narrow;
    narrow_no_share.share = ShareMechanisms::NONE;
    let staged_targets = TargetSet::new(vec![
        (XDNA, xdna_dev.target(), wide_no_share),
        (ROCM, rocm_dev.target(), narrow_no_share),
    ])
    .expect("two devices");
    for (writer, reader) in [(XDNA, ROCM), (ROCM, XDNA)] {
        let Some(StateExchange::Staged { route, cost }) =
            state_exchange(&staged_targets, writer, reader)
        else {
            panic!("{writer:?} to {reader:?} should be staged when share is cleared");
        };
        assert_eq!(route, Route::HostStaged);
        let seconds = cost
            .seconds(16 << 20)
            .expect("every staged route-cost term measured");
        assert!(seconds > 0.0, "{writer:?} to {reader:?}");
        println!(
            "RECEIPT staged route cost (16 MiB) {writer:?} to {reader:?}: {:.2} ms",
            seconds * 1e3
        );
    }
}

/// SC-001 (lifetime, host-write drain, sub-allocated slab offsets, and zero fd leak):
/// 1. ROCm's exported allocation stays charged while XDNA2's imported buffer and then only XDNA2's recording
///    hold it, and releases as soon as the recording drops.
/// 2. A host `write_slice` to an exported ROCm buffer drains immediately so XDNA2 reads the exact words.
/// 3. 50 simultaneous 64 KiB exports from ROCm's 2 MiB TTM slabs (exercising non-zero `DmaBuf::offset`) keep
///    distinct contents when imported by XDNA2 and leak zero file descriptors.
///
/// Mutation: pass `exporter: Rc::new(())` in `RocmDevice::export`; the ROCm memory charge drops to 0 as soon
/// as the exported buffer drops, turning the lifetime assertion red.
#[test]
fn the_rocm_allocation_lives_until_the_xdna2_recording_over_it_drops() {
    const BIG_ELEMS: usize = 1 << 20;
    const BIG_BYTES: u64 = 4 * BIG_ELEMS as u64;
    let _lock = common::xdna_lock();
    let Some((mut xdna_dev, mut rocm_dev)) = xdna().zip(rocm()) else {
        return;
    };
    let charged = |rocm: &RocmDevice| -> u64 {
        rocm.memory()
            .into_iter()
            .map(|(_, counted)| counted.live_bytes)
            .sum()
    };

    let words: Vec<u8> = (0..BIG_ELEMS as u32)
        .flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes())
        .collect();
    let exported = rocm_dev
        .allocate(BufferRole::State, BufferStorage::i32(), BIG_ELEMS)
        .expect("ROCm allocates");
    let with_export = charged(&rocm_dev);
    assert!(with_export >= BIG_BYTES, "{with_export} < {BIG_BYTES}");

    let memory = rocm_dev
        .export(&exported, ShareMechanism::DmaBuf)
        .expect("ROCm exports");
    // Host write AFTER export must drain its upload-ring DMA before returning.
    write_slice(&mut rocm_dev, &exported, 0, &words).expect("ROCm host write drains");

    let imported = xdna_dev
        .import(&memory, BufferStorage::i32(), BIG_ELEMS)
        .expect("XDNA2 imports");
    assert_eq!(
        xdna_dev
            .memory()
            .into_iter()
            .map(|(_, counted)| counted.live_bytes)
            .sum::<u64>(),
        0,
        "an imported buffer charges zero to XDNA2's counters"
    );
    drop(memory);

    let copy = xdna_dev
        .allocate(BufferRole::Output, BufferStorage::i32(), BIG_ELEMS)
        .expect("XDNA2 allocates copy destination");
    xdna_dev.begin().expect("records");
    xdna_dev.copy(&imported, 0, &copy).expect("copies");
    let recording = xdna_dev.finish().expect("the recording");

    drop(exported);
    assert_eq!(
        charged(&rocm_dev),
        with_export,
        "held for the imported XDNA2 buffer"
    );
    drop(imported);
    assert_eq!(
        charged(&rocm_dev),
        with_export,
        "held for the XDNA2 recording"
    );

    xdna_dev.replay(&recording).expect("replays");
    xdna_dev.synchronize().expect("completes");
    let mut out = vec![0u8; words.len()];
    xdna_dev.read(&copy, &mut out).expect("reads");
    assert!(
        out == words,
        "XDNA2 read other words than ROCm wrote after export"
    );

    drop(recording);
    assert_eq!(
        charged(&rocm_dev),
        0,
        "freed once the XDNA2 recording drops"
    );
    drop(copy);

    // 50 simultaneous 64 KiB buffers out of ROCr's 2 MiB slabs: verifies non-zero `DmaBuf::offset` isolation
    // and zero fd leaks.
    let fds_before = open_fd_count();
    let mut saw_zero = false;
    let mut saw_nonzero = false;
    {
        const SLAB_ELEMS: usize = 16_384;
        let mut pairs = Vec::with_capacity(50);
        for idx in 0..50usize {
            let rocm_buf = rocm_dev
                .allocate(BufferRole::State, BufferStorage::i32(), SLAB_ELEMS)
                .expect("slab alloc");
            let mem = rocm_dev
                .export(&rocm_buf, ShareMechanism::DmaBuf)
                .expect("slab export");
            let offset = match &mem {
                poot_executor::SharedMemory::DmaBuf(d) => d.offset,
                _ => panic!("expected DmaBuf"),
            };
            if offset == 0 {
                saw_zero = true;
            } else {
                saw_nonzero = true;
            }
            let pattern: Vec<u8> = (0..SLAB_ELEMS as u32)
                .flat_map(|w| (w ^ ((idx as u32 + 1).wrapping_mul(0x9e37_79b9))).to_le_bytes())
                .collect();
            write_slice(&mut rocm_dev, &rocm_buf, 0, &pattern).expect("slab write");
            if idx == 0 {
                let err = match xdna_dev.import(&mem, BufferStorage::i32(), SLAB_ELEMS + 1) {
                    Ok(_) => panic!("oversized XDNA2 slab import must fail"),
                    Err(err) => err,
                };
                match err {
                    poot_executor::ShareError::Device(inner) => {
                        let xerr = inner
                            .downcast_ref::<poot_npu::XdnaError>()
                            .expect("expected XdnaError");
                        assert!(
                            matches!(
                                xerr,
                                poot_npu::XdnaError::ImportRange {
                                    bytes: 65_540,
                                    held: 65_536,
                                    ..
                                }
                            ),
                            "unexpected oversized XDNA2 import error: {xerr:?}"
                        );
                    }
                    other => panic!("expected ShareError::Device(XdnaError), got {other:?}"),
                }
            }
            let xdna_buf = xdna_dev
                .import(&mem, BufferStorage::i32(), SLAB_ELEMS)
                .expect("slab import");
            drop(mem);
            pairs.push((rocm_buf, xdna_buf, pattern));
        }
        for (idx, (_rocm_buf, xdna_buf, expected)) in pairs.iter().enumerate() {
            let mut got = vec![0u8; expected.len()];
            xdna_dev.read(xdna_buf, &mut got).expect("slab read");
            assert!(
                got == *expected,
                "slab buffer {idx}: imported data mismatched"
            );
        }
    }
    assert!(
        saw_zero && saw_nonzero,
        "expected both zero and non-zero slab offsets"
    );
    assert_eq!(
        open_fd_count(),
        fds_before,
        "50 export/import/drop cycles must leak zero file descriptors"
    );
}

/// SC-001 (ROCm -> wgpu interaction on Strix Halo): once ROCm declares `DmaBuf` export, a ROCm+wgpu
/// coordinator also plans `Shared` over ROCm's sub-allocated TTM slabs. Verify `WgpuDevice::import` handles
/// both `offset == 0` and `offset > 0` with exact zero-copy data parity and Vulkan validation completely
/// silent.
#[test]
fn rocm_exported_dma_buf_imports_into_wgpu_at_zero_and_nonzero_offsets() {
    const BUF_ELEMS: usize = 16_384;
    let Some((mut rocm_dev, mut wgpu_dev)) = rocm().zip(wgpu_device()) else {
        return;
    };
    require_validation();

    let mut saw_zero = false;
    let mut saw_nonzero = false;
    let mut rocm_bufs = Vec::new();
    let mut wgpu_bufs = Vec::new();
    let mut patterns = Vec::new();

    for idx in 0..8usize {
        let rbuf = rocm_dev
            .allocate(BufferRole::State, BufferStorage::i32(), BUF_ELEMS)
            .expect("ROCm alloc");
        let mem = rocm_dev
            .export(&rbuf, ShareMechanism::DmaBuf)
            .expect("ROCm export");
        let offset = match &mem {
            poot_executor::SharedMemory::DmaBuf(d) => d.offset,
            _ => panic!("expected DmaBuf"),
        };
        if offset == 0 {
            saw_zero = true;
        } else {
            saw_nonzero = true;
        }
        let pattern: Vec<u8> = (0..BUF_ELEMS as u32)
            .flat_map(|w| {
                (w.wrapping_mul(17) ^ ((idx as u32 + 1).wrapping_mul(0x517c_c1b7))).to_le_bytes()
            })
            .collect();
        write_slice(&mut rocm_dev, &rbuf, 0, &pattern).expect("ROCm write");
        if idx == 0 {
            // Oversized element counts must be rejected against `dma_buf.bytes` (not the 2 MiB backing slab),
            // preventing out-of-slice aliasing into neighboring ROCm sub-allocations.
            let err = match wgpu_dev.import(&mem, BufferStorage::i32(), BUF_ELEMS + 1) {
                Ok(_) => panic!("oversized wgpu slab import must fail"),
                Err(err) => err,
            };
            match err {
                poot_executor::ShareError::Device(inner) => {
                    let werr = inner
                        .downcast_ref::<poot_wgpu_runtime::WgpuError>()
                        .expect("expected WgpuError");
                    assert!(
                        matches!(
                            werr,
                            poot_wgpu_runtime::WgpuError::DmaBufTooSmall {
                                need: 65_540,
                                held: 65_536,
                            }
                        ),
                        "unexpected oversized import error: {werr:?}"
                    );
                }
                other => panic!("expected ShareError::Device(WgpuError), got {other:?}"),
            }
            let misaligned_fd = match &mem {
                poot_executor::SharedMemory::DmaBuf(d) => {
                    d.fd.as_fd().try_clone_to_owned().expect("dup fd")
                }
                _ => unreachable!(),
            };
            let misaligned = poot_executor::SharedMemory::DmaBuf(poot_executor::DmaBuf {
                fd: misaligned_fd,
                offset: offset + 1,
                bytes: (BUF_ELEMS * 4) as u64,
                exporter: std::rc::Rc::new(()),
            });
            let align_err = match wgpu_dev.import(&misaligned, BufferStorage::i32(), BUF_ELEMS) {
                Ok(_) => panic!("unaligned wgpu slab import must fail"),
                Err(err) => err,
            };
            match align_err {
                poot_executor::ShareError::Device(inner) => {
                    let werr = inner
                        .downcast_ref::<poot_wgpu_runtime::WgpuError>()
                        .expect("expected WgpuError");
                    assert!(
                        matches!(
                            werr,
                            poot_wgpu_runtime::WgpuError::DmaBufAlignment { offset: off, .. }
                            if *off == offset + 1
                        ),
                        "unexpected unaligned import error: {werr:?}"
                    );
                }
                other => panic!("expected ShareError::Device(WgpuError), got {other:?}"),
            }
        }
        let wbuf = wgpu_dev
            .import(&mem, BufferStorage::i32(), BUF_ELEMS)
            .expect("wgpu import");
        drop(mem);
        rocm_bufs.push(rbuf);
        wgpu_bufs.push(wbuf);
        patterns.push(pattern);
    }
    assert!(
        saw_zero && saw_nonzero,
        "expected both offset == 0 and offset > 0 across 8 64 KiB ROCm allocations"
    );

    for (idx, (wbuf, expected)) in wgpu_bufs.iter().zip(&patterns).enumerate() {
        let mut got = vec![0u8; expected.len()];
        wgpu_dev.read(wbuf, &mut got).expect("wgpu read");
        assert!(
            got == *expected,
            "wgpu imported ROCm buffer {idx}: bytes mismatched"
        );
    }

    drop(wgpu_bufs);
    wgpu_dev.synchronize().expect("wgpu drains");
    drop(wgpu_dev);
    drop(rocm_bufs);
    assert_validation_silent();
}
