//! POOT-1279: one allocation the Intel NPU and the Intel Arc iGPU over wgpu share. The NPU exports its host
//! allocation as a dma-buf and the iGPU imports it, so what one writes the other reads with no staging copy; both
//! devices state what sharing costs; and the allocation lives until the last importer lets go of it.
//!
//! The rows need the NPU and a wgpu adapter, and a box without them fails them in the lane. The rows that hold
//! the Vulkan validation layer to silence need the Khronos layer (the devshell provides it) and a debug build,
//! where wgpu-hal records what the layer reports.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu-rows --features vpu --test vpu_shared --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]
#![expect(
    unsafe_code,
    reason = "asking the Vulkan loader for its layers is an unsafe call"
)]

mod common;

use std::sync::Arc;

use poot_executor::{
    Coordinator, CoordinatorDevice, Device, Executor, NoSync, StepInputs, write_slice,
};
use poot_graph_ir::{Builder, Graph, Outputs, Slot, SlotKey, StateRole, TensorType};
use poot_graph_plan::CompileLimits;
use poot_graph_plan::multi_device::{
    Allocation, DeviceId, ReaderOrdering, StateExchange, plan_residency, state_exchange,
};
use poot_graph_plan::staged::TargetSet;
use poot_graph_plan::test_support::compile_homed;
use poot_npu::VpuDevice;
use poot_quant::weights::WeightStore;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::{BufferStorage, MemoryTopology, Queried, ShareMechanism};
use poot_tensor::{DType, HostTensor};
use poot_weights::WeightMap;
use poot_wgpu_device::device::WgpuDevice;

/// The NPU's id in every split: the exporter.
const NPU: DeviceId = DeviceId(0);
/// The iGPU's: the importer.
const IGPU: DeviceId = DeviceId(1);
/// The shared state's rows and width: small enough that the iGPU's caches hold all of it between steps.
const ROWS: usize = 64;
const WIDTH: usize = 256;

fn npu() -> Option<VpuDevice> {
    open_or_skip(DeviceBackend::IntelNpu, VpuDevice::open())
}

fn igpu() -> Option<WgpuDevice> {
    open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())
}

/// The Vulkan validation layer, which wgpu loads in a debug build and whose errors wgpu-hal keeps for a row to
/// read: a row that holds it to silence fails where it cannot be loaded.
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

/// What the validation layer reported since the last read.
#[track_caller]
fn assert_validation_silent() {
    let reported = wgpu_hal::VALIDATION_CANARY.get_and_reset();
    assert!(reported.is_empty(), "Vulkan validation: {reported:#?}");
}

fn state(b: &Builder) -> poot_graph_ir::Traced {
    b.state_input(
        "s",
        TensorType::f32(vec![ROWS, WIDTH]),
        StateRole::Recurrent,
    )
    .expect("a state")
}

/// A step that writes the state: it becomes the rows of `v` that `ids` name, a movement, so every word arrives
/// as it was.
fn writing_step() -> Graph {
    let b = Builder::for_tests();
    let carried = state(&b);
    let v = b
        .slot_named(Slot::Activation, "v", TensorType::f32(vec![ROWS, WIDTH]))
        .expect("v");
    let ids = b
        .slot_named(
            Slot::Activation,
            "ids",
            TensorType::new(vec![ROWS], DType::I32),
        )
        .expect("ids");
    let next = b.gather(v, 0, ids).expect("a gather");
    b.finish(Outputs::new(next).with_state(&[(carried, next)]))
        .expect("the writing step")
}

/// A step the iGPU runs: a kernel that reads the state, turning it, and leaves it as it is.
fn turning_step() -> Graph {
    let b = Builder::for_tests();
    let carried = state(&b);
    let turned = b.transpose(carried, vec![1, 0]).expect("a transpose");
    b.finish(Outputs::new(turned).with_state(&[(carried, carried)]))
        .expect("the turning step")
}

/// A step the NPU runs: it reads the state's rows that `ids` name and leaves the state as it is.
fn gathering_step() -> Graph {
    let b = Builder::for_tests();
    let carried = state(&b);
    let ids = b
        .slot_named(
            Slot::Activation,
            "ids",
            TensorType::new(vec![ROWS], DType::I32),
        )
        .expect("ids");
    let rows = b.gather(carried, 0, ids).expect("a gather");
    b.finish(Outputs::new(rows).with_state(&[(carried, carried)]))
        .expect("the gathering step")
}

fn key(name: &str) -> SlotKey {
    SlotKey::new(Slot::Activation, Some(name))
}

/// Over a coordinator of the two devices, the planner gives the state `writing_step()` carries one home both
/// address, exported by the NPU. 16 rounds each write new words into it on `writer`, through ids that shuffle
/// their rows, and read it back on `reader` by `reading` with `reading_inputs`, whose output holds the state's
/// word at `(row, column)` at `position(row, column)`: every word arrives as it was written. No transfer runs,
/// nothing is staged, and the validation layer reports nothing.
fn exchange_through_the_shared_home(
    writer: DeviceId,
    reader: DeviceId,
    reading: Graph,
    reading_inputs: &StepInputs<'_>,
    position: impl Fn(usize, usize) -> usize,
) {
    let _lock = common::lock();
    let Some((npu, igpu)) = npu().zip(igpu()) else {
        return;
    };
    require_validation();
    let mut coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(NPU, npu),
        CoordinatorDevice::new(IGPU, igpu),
    ])
    .expect("the two devices form a coordinator");
    let targets = coordinator.target_set();
    let options = coordinator.compile_options(CompileLimits::STANDARD);
    let plan = Arc::new(
        plan_residency(&writing_step(), &targets, &[NPU, IGPU], &options)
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
            exporter: NPU,
            importers: vec![IGPU],
            mechanism: ShareMechanism::DmaBuf,
        }
    );
    let compile = |graph: Graph, device| {
        compile_homed(&graph, &targets, device, Some(Arc::clone(&plan)), &options)
            .expect("the step compiles over its home")
    };
    let (writing, reading) = (compile(writing_step(), writer), compile(reading, reader));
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

    for round in 0..16 {
        let words: Vec<f32> = (0..ROWS * WIDTH)
            .map(|i| (round * 100_000 + i) as f32 + 0.25)
            .collect();
        let ids: Vec<i32> = (0..ROWS)
            .map(|row| ((row * 5 + round) % ROWS) as i32)
            .collect();
        let v = HostTensor::f32(vec![ROWS, WIDTH], words.clone());
        let names = HostTensor::i32(vec![ROWS], ids.clone());
        let mut inputs = StepInputs::new();
        inputs.push(key("v"), v.shape(), v.view());
        inputs.push(key("ids"), names.shape(), names.view());
        coordinator
            .step(exe, writing, &inputs, &mut NoSync)
            .expect("the writer writes");
        let read = coordinator
            .step(exe, reading, reading_inputs, &mut NoSync)
            .expect("the reader reads")
            .to_host()
            .expect("the output reads");
        let got = read.to_f32().expect("f32 words");
        let wrong = (0..ROWS)
            .flat_map(|row| (0..WIDTH).map(move |column| (row, column)))
            .filter(|&(row, column)| {
                let written = words[ids[row] as usize * WIDTH + column];
                got[position(row, column)].to_bits() != written.to_bits()
            })
            .count();
        assert_eq!(
            wrong, 0,
            "round {round}: words read from the shared home that were not written there"
        );
    }

    for device in coordinator.counters().devices {
        assert_eq!(
            (
                device.transfers,
                device.staged_bytes,
                device.staging_allocations,
                device.host_waits
            ),
            (0, 0, 0, 0),
            "{device:?}"
        );
    }
    coordinator.unload(exe).expect("unloads");
    drop(coordinator);
    assert_validation_silent();
}

/// SC-001: a home of a state the NPU exports and the iGPU imports is one allocation: the NPU's step writes it
/// and the iGPU's kernel reads it back exactly, each round over what the iGPU read the round before
/// ([`exchange_through_the_shared_home`]).
///
/// Mutations, each red: make `WgpuDevice::import` copy the dma-buf into a buffer of its own once, at the import
/// (the NPU's later writes are not seen: the iGPU reads zeros); in `record_transfer`, name queue family 7 in
/// place of the device's own (the validation layer reports the barrier).
#[test]
fn what_the_npu_writes_into_a_shared_home_the_igpu_reads_with_nothing_staged() {
    exchange_through_the_shared_home(
        NPU,
        IGPU,
        turning_step(),
        &StepInputs::new(),
        |row, column| column * ROWS + row,
    );
}

/// The other way, as a wide step after narrow ones reads what the iGPU wrote into the state: the iGPU's step
/// writes the shared home and the NPU's step reads it back exactly ([`exchange_through_the_shared_home`]).
///
/// Mutation: make `WgpuDevice::import` give a buffer of its own in place of the dma-buf's: what the iGPU writes
/// never reaches the NPU.
#[test]
fn what_the_igpu_writes_into_a_shared_home_the_npu_reads_with_nothing_staged() {
    let identity = HostTensor::i32(vec![ROWS], (0..ROWS as i32).collect());
    let mut inputs = StepInputs::new();
    inputs.push(key("ids"), identity.shape(), identity.view());
    exchange_through_the_shared_home(IGPU, NPU, gathering_step(), &inputs, |row, column| {
        row * WIDTH + column
    });
}

/// A coherent iGPU shows no value an ownership transfer would change, so the row counts them: this device uses
/// an imported buffer between one acquire and one release. A replay of a recording over two imported buffers,
/// one bound twice, acquires and releases two, and so does the next replay; a host write and a host read of an
/// imported buffer transfer it once each way; a read, and a replay, that touch no imported buffer transfer
/// nothing. The values arrive as written, and the validation layer reports nothing.
///
/// Mutations, each red: drop the `Ownership::Acquire`, then the `Ownership::Release`, of `WgpuDevice::replay`,
/// of `WgpuContext::submit_readback` and of `WgpuContext::write_with`.
#[test]
fn an_imported_buffer_is_acquired_and_released_around_each_use() {
    const ELEMS: usize = 1024;
    let _lock = common::lock();
    let Some((mut npu, mut igpu)) = npu().zip(igpu()) else {
        return;
    };
    require_validation();
    let mut shared = || {
        let exported = npu
            .allocate(BufferRole::State, BufferStorage::i32(), ELEMS)
            .expect("the NPU allocates");
        let memory = npu
            .export(&exported, ShareMechanism::DmaBuf)
            .expect("the NPU exports");
        igpu.import(&memory, BufferStorage::i32(), ELEMS)
            .expect("the iGPU imports")
    };
    let (a, b) = (shared(), shared());
    let mut own = || {
        igpu.allocate(BufferRole::Output, BufferStorage::i32(), ELEMS)
            .expect("the iGPU allocates")
    };
    let (x, y) = (own(), own());
    let words = |salt: u32| -> Vec<u8> {
        (0..ELEMS as u32)
            .flat_map(|i| (i.wrapping_mul(2_654_435_761) ^ salt).to_le_bytes())
            .collect()
    };
    let transferred = |igpu: &WgpuDevice| {
        let counted = igpu.context().counters().snapshot();
        (counted.ownership_acquires, counted.ownership_releases)
    };
    let mut last = transferred(&igpu);
    let mut since = |igpu: &WgpuDevice| {
        let now = transferred(igpu);
        let delta = (now.0 - last.0, now.1 - last.1);
        last = now;
        delta
    };

    write_slice(&mut igpu, &a, 0, &words(1)).expect("writes");
    assert_eq!(since(&igpu), (1, 1), "a host write of an imported buffer");
    write_slice(&mut igpu, &b, 0, &words(2)).expect("writes");
    assert_eq!(since(&igpu), (1, 1), "a host write of an imported buffer");

    igpu.begin().expect("records");
    igpu.acquire(&a).expect("acquires");
    igpu.acquire(&b).expect("acquires");
    igpu.acquire(&a).expect("acquires again");
    igpu.copy(&a, 0, &x).expect("copies");
    igpu.copy(&b, 0, &y).expect("copies");
    let over_imports = igpu.finish().expect("the recording");
    for replay in 0..2 {
        igpu.replay(&over_imports).expect("replays");
        igpu.synchronize().expect("completes");
        assert_eq!(
            since(&igpu),
            (2, 2),
            "replay {replay} over two imported buffers"
        );
    }

    let mut read = |igpu: &mut WgpuDevice, buffer| {
        let mut out = vec![0u8; 4 * ELEMS];
        igpu.read(buffer, &mut out).expect("reads");
        (out, since(igpu))
    };
    let (out, counted) = read(&mut igpu, &a);
    assert_eq!(counted, (1, 1), "a host read of an imported buffer");
    assert!(out == words(1), "the imported buffer's words");
    let (out, counted) = read(&mut igpu, &y);
    assert_eq!(counted, (0, 0), "a host read of the iGPU's own buffer");
    assert!(out == words(2), "the copied words");

    igpu.begin().expect("records");
    igpu.copy(&x, 0, &y).expect("copies");
    let over_its_own = igpu.finish().expect("the recording");
    igpu.replay(&over_its_own).expect("replays");
    igpu.synchronize().expect("completes");
    let (out, counted) = read(&mut igpu, &y);
    assert_eq!(counted, (0, 0), "a replay over no imported buffer");
    assert!(out == words(1), "the copied words");

    drop((over_imports, over_its_own, a, b, x, y));
    igpu.synchronize().expect("drains");
    drop(igpu);
    assert_validation_silent();
}

/// SC-002: both devices declare how they share and what it costs, timed as each opened: the NPU exports a
/// dma-buf and imports nothing, the iGPU imports one and exports nothing, and each states a staging hop, a
/// visibility cost and a completion wait. The planner's exchange between them is the shared allocation, ordered
/// by a host wait, and costed either way. The figures are printed.
///
/// Mutations, each red: leave the topology uncalibrated in `VpuDevice::open_with`, then in
/// `WgpuContext::memory_topology` (the costs are `Unknown`).
#[test]
fn both_devices_declare_the_dma_buf_they_share_and_what_it_costs() {
    let _lock = common::lock();
    let Some((npu, igpu)) = npu().zip(igpu()) else {
        return;
    };
    let (wide, narrow) = (npu.memory_topology(), igpu.memory_topology());
    println!("RECEIPT npu {:?}: {wide:?}", npu.identity());
    println!("RECEIPT igpu {:?}: {narrow:?}", igpu.identity());
    let dma_buf: &[ShareMechanism] = &[ShareMechanism::DmaBuf];
    assert_eq!(
        (wide.share.export, wide.share.import),
        (dma_buf, [].as_slice())
    );
    assert_eq!(
        (narrow.share.export, narrow.share.import),
        ([].as_slice(), dma_buf)
    );
    let costs = |name: &str, topology: MemoryTopology| {
        let known = (
            topology.staging.known().is_some(),
            topology.visibility_ns.known().is_some(),
            topology.completion_wait_ns.known().is_some(),
        );
        assert_eq!(known, (true, true, true), "{name}: {topology:?}");
    };
    costs("npu", wide);
    costs("igpu", narrow);
    assert_eq!(
        wide.visibility_ns,
        Queried::Known(0),
        "the NPU's memory is snooped"
    );
    assert!(
        narrow.visibility_ns.known() > Some(0),
        "the iGPU's ownership transfers cost the host time: {narrow:?}"
    );
    let targets = TargetSet::new(vec![
        (NPU, npu.target(), wide),
        (IGPU, igpu.target(), narrow),
    ])
    .expect("two devices");
    for (writer, reader) in [(NPU, IGPU), (IGPU, NPU)] {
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
            (ShareMechanism::DmaBuf, NPU, ReaderOrdering::HostWait)
        );
        let seconds = cost.seconds().expect("every term measured");
        assert!(seconds > 0.0, "{writer:?} to {reader:?}");
        println!(
            "RECEIPT exchange {writer:?} to {reader:?}: {:.1} us",
            seconds * 1e6
        );
    }
}

/// SC-004: the NPU's allocation lives until the iGPU's recording over it drops. The NPU drops its buffer first:
/// the driver still counts the allocation, and the NPU's own counter still charges it, while the iGPU's imported
/// buffer, and then only its recording, hold it. The recording reads the NPU's words back from it. Dropping the
/// recording frees it. The validation layer reports nothing throughout.
///
/// Mutation: give the exported handle no hold on the allocation (`exporter: Rc::new(())` in
/// `VpuDevice::export`): the allocation is freed as the NPU's buffer drops.
#[test]
fn the_npus_allocation_lives_until_the_igpus_recording_over_it_drops() {
    const ELEMS: usize = 4 << 20;
    const BYTES: u64 = 4 * ELEMS as u64;
    let _lock = common::lock();
    let Some((mut npu, mut igpu)) = npu().zip(igpu()) else {
        return;
    };
    require_validation();
    let held = |npu: &VpuDevice| npu.driver_allocated_bytes().expect("the driver counts");
    let charged = |npu: &VpuDevice| {
        npu.memory()
            .into_iter()
            .map(|(_, counted)| counted.live_bytes)
            .sum::<u64>()
    };
    let before = held(&npu);
    let words: Vec<u8> = (0..ELEMS as u32)
        .flat_map(|i| (i.wrapping_mul(2_654_435_761)).to_le_bytes())
        .collect();
    let exported = npu
        .allocate(BufferRole::State, BufferStorage::i32(), ELEMS)
        .expect("the NPU allocates");
    write_slice(&mut npu, &exported, 0, &words).expect("the NPU's words");
    let with = held(&npu);
    assert!(with >= before + BYTES, "{with} after {before}");
    let memory = npu
        .export(&exported, ShareMechanism::DmaBuf)
        .expect("the NPU exports");
    let imported = igpu
        .import(&memory, BufferStorage::i32(), ELEMS)
        .expect("the iGPU imports");
    drop(memory);
    let copy = igpu
        .allocate(BufferRole::Output, BufferStorage::i32(), ELEMS)
        .expect("the iGPU allocates");
    igpu.begin().expect("records");
    igpu.acquire(&imported).expect("acquires");
    igpu.copy(&imported, 0, &copy).expect("copies");
    let recording = igpu.finish().expect("the recording");

    drop(exported);
    assert_eq!(
        (held(&npu), charged(&npu)),
        (with, BYTES),
        "held for the importer"
    );
    drop(imported);
    assert_eq!(
        (held(&npu), charged(&npu)),
        (with, BYTES),
        "held for the recording"
    );
    igpu.replay(&recording).expect("replays");
    igpu.synchronize().expect("completes");
    let mut out = vec![0u8; words.len()];
    igpu.read(&copy, &mut out).expect("reads");
    assert!(
        out == words,
        "the recording read other words than the NPU wrote"
    );
    drop(recording);
    assert_eq!(
        (held(&npu), charged(&npu)),
        (before, 0),
        "freed with the recording"
    );
    igpu.synchronize().expect("drains");
    drop(copy);
    drop(igpu);
    assert_validation_silent();
}
