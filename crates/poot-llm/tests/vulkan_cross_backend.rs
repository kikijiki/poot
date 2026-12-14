//! Raw Vulkan against wgpu: the one executor-contract row that opens both devices. It lives in poot-llm's
//! tests because poot-vulkan-device and poot-wgpu-device are same-rank siblings and neither may depend on the other,
//! even for tests. A row skips when a device does not open (`POOT_REQUIRE_VULKAN=1` and `POOT_REQUIRE_WGPU=1`
//! turn that into a failure); rows run serially under `/tmp/poot-gpu.lock`.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_executor::Device;
use poot_graph_plan::{CompileLimits, CompileOptions};
use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, Driver, DriverOptions, EntrySuffix, LoadOptions, ModelHandle,
    PreparedSetLimits, ServingShapes, Warm, open_executor, program_retention,
};
use poot_models::registry::Registry;
use poot_quant::weights::WeightEntry;
use poot_runtime_common::device_skip::open_or_skip;
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_vulkan_device::VulkanDevice;
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

fn vulkan() -> Option<VulkanDevice> {
    open_or_skip(DeviceBackend::Vulkan, VulkanDevice::new())
}

fn qwen2_fixture_checkpoint() -> poot_test_util::UniqueTempPath {
    let registry = Registry::builtin().unwrap();
    let fixture = poot_models::test_support::family_fixtures::base(registry.entries()[0].family);
    let mut config = fixture.config.clone();
    config["eos_token_id"] = serde_json::json!(999);
    let dir = poot_test_util::unique_temp_path("poot_vulkan_cross_backend_qwen2");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (key, weight) in fixture.store.iter() {
        let WeightEntry::Dense(dense) = weight else {
            panic!("the fixture is dense");
        };
        let start = data.len();
        data.extend_from_slice(dense.bytes().as_slice());
        header.insert(
            key.as_str().to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": dense.shape(),
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut archive = (header.len() as u64).to_le_bytes().to_vec();
    archive.extend_from_slice(&header);
    archive.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), archive).unwrap();
    let vocab: ahash::AHashMap<String, u32> = (0..48u32).map(|i| (format!("t{i}"), i)).collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".to_string())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
    dir
}

/// The Weight and State roles charge the same live bytes on raw Vulkan and wgpu for the same prepared
/// `Driver` decode entry (the device's own counters, not the engine's tally).
///
/// Mutation: charge every allocation as `Activation` in `VulkanContext::alloc_storage`'s caller
/// (`VulkanDevice::allocate` passes a fixed role); the Weight row reads 0 on Vulkan and goes red.
#[test]
fn memory_counters_charge_the_roles_a_decode_entry_allocates_as_wgpu_does() {
    let Some(vulkan_exec) =
        open_or_skip(DeviceBackend::Vulkan, open_executor(BackendChoice::Vulkan))
    else {
        return;
    };
    let Some(wgpu_exec) = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu))
    else {
        return;
    };
    let dir = qwen2_fixture_checkpoint();
    let handle = Arc::new(
        ModelHandle::load(&dir, &Registry::builtin().unwrap(), &LoadOptions::default()).unwrap(),
    );
    let nz = |n| NonZeroUsize::new(n).unwrap();
    let compile = CompileOptions::new(CompileLimits::STANDARD);
    let options = || DriverOptions {
        kv_dtype: None,
        prefill: compile.clone(),
        decode: compile.clone(),
        capacity: nz(8),
        prefill_chunk: nz(1),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(16)),
        prepared: PreparedSetLimits {
            max_entries: nz(16),
            max_retained_bytes: NonZeroU64::new(1 << 32).unwrap(),
        },
        charge: program_retention,
        draft: poot_llm::driver::DraftPolicy::Off,
        hidden_window: None,
        matmul_precision: Some(poot_llm::driver::MatmulPrecision::Exact),
    };
    let heads = [EntrySuffix::GREEDY];
    let rows = [nz(1)];
    let shapes = ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &rows,
        heads: &heads,
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    };
    let vulkan_driver = Driver::new(Arc::clone(&handle), vulkan_exec, options())
        .unwrap()
        .prepare(&shapes)
        .unwrap_or_else(|refused| panic!("vulkan prepare: {}", refused.error));
    let wgpu_driver = Driver::new(Arc::clone(&handle), wgpu_exec, options())
        .unwrap()
        .prepare(&shapes)
        .unwrap_or_else(|refused| panic!("wgpu prepare: {}", refused.error));
    let on_vulkan = vulkan_driver.executor_stats().memory;
    let on_wgpu = wgpu_driver.executor_stats().memory;
    let live = |memory: &[(BufferRole, poot_runtime_common::MemoryCounterSnapshot)], role| {
        memory
            .iter()
            .find(|(r, _)| *r == role)
            .map_or(0, |(_, s)| s.live_bytes)
    };
    for role in [BufferRole::Weight, BufferRole::State] {
        assert!(
            live(&on_vulkan, role) > 0,
            "{role:?} is charged: {on_vulkan:?}"
        );
        assert_eq!(
            live(&on_vulkan, role),
            live(&on_wgpu, role),
            "{role:?} live bytes: vulkan {on_vulkan:?} wgpu {on_wgpu:?}"
        );
    }
}

/// A decode attention of `hq` heads over a `cap`-key cache of head width `d`, with K and V as activation
/// inputs so no constant size gate applies.
fn decode_attention(hq: usize, cap: usize, d: usize) -> poot_graph_ir::Graph {
    use poot_graph_ir::{Builder, Slot, TensorType};
    let b = Builder::for_tests();
    let q = b
        .slot_named(Slot::Activation, "q", TensorType::f32(vec![1, hq, 1, d]))
        .unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![1, 1, 1, cap]))
        .unwrap();
    let k = b
        .slot_named(Slot::Activation, "k", TensorType::f32(vec![1, hq, cap, d]))
        .unwrap();
    let v = b
        .slot_named(Slot::Activation, "v", TensorType::f32(vec![1, hq, cap, d]))
        .unwrap();
    let out = poot_graph_ir::ops::attention_masked(&b, q, k, v, 1, 0.125, mask).unwrap();
    b.finish(out).unwrap()
}

/// POOT-1232 SC-003: wgpu and raw Vulkan on the same GPU plan the same attention. Each device's own measured
/// target compiles the same decode attention; the workgroup memory, the workgroup limits and the lane count of the
/// planned schedule agree, at a value width where workgroup memory decides the lane count (256: 4 * lanes * 258
/// bytes must fit). Mutation: open the wgpu device with `wgpu::Limits::downlevel_defaults()` workgroup storage
/// (16 KiB) as it did before: wgpu plans 8 lanes where raw Vulkan plans 32, and the lane assertion goes red.
#[test]
fn the_same_gpu_plans_the_same_attention_lanes_on_wgpu_and_raw_vulkan() {
    use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, compile};
    use poot_kernelgen::KernelRequest;
    let Some(vulkan) = vulkan() else {
        return;
    };
    let Some(wgpu) = open_or_skip(DeviceBackend::Wgpu, poot_wgpu_device::WgpuDevice::new()) else {
        return;
    };
    let (vulkan_target, wgpu_target) = (vulkan.target(), wgpu.target());
    let caps = |target: &poot_graph_plan::Target| match target {
        poot_graph_plan::Target::Gpu { caps, .. } => *caps,
        other => panic!("a GPU target: {other:?}"),
    };
    let (on_vulkan, on_wgpu) = (caps(&vulkan_target), caps(&wgpu_target));
    eprintln!("vulkan caps {on_vulkan:?}\nwgpu caps {on_wgpu:?}");
    let wgpu_adapter = wgpu.identity().map(|identity| identity.adapter);
    if wgpu_adapter.as_deref() != Some(vulkan.context().device_name().as_str()) {
        eprintln!(
            "POOT-SKIP: the two runtimes did not open one GPU (vulkan {:?}, wgpu {wgpu_adapter:?})",
            vulkan.context().device_name()
        );
        return;
    }
    assert_eq!(on_vulkan.lds_bytes, on_wgpu.lds_bytes, "workgroup memory");
    assert_eq!(on_vulkan.max_workgroup_size, on_wgpu.max_workgroup_size);
    assert_eq!(
        on_vulkan.max_workgroup_invocations,
        on_wgpu.max_workgroup_invocations
    );
    let options = CompileOptions::new(CompileLimits::STANDARD);
    for d in [64, 256] {
        let graph = decode_attention(2, 1024, d);
        let lanes = |target: &poot_graph_plan::Target| {
            let program = compile(&graph, target, &options).expect("the decode attention plans");
            let (eqn, _) = program
                .planned()
                .find(|(eqn, _)| matches!(eqn.op, poot_graph_ir::OpKind::Attention(_)))
                .expect("an attention equation");
            let KernelChoice::Generated(KernelRequest::Attention(spec)) =
                program.kernel_choice(eqn)
            else {
                panic!("generated attention expected");
            };
            spec.schedule.lanes()
        };
        assert_eq!(
            lanes(&vulkan_target),
            lanes(&wgpu_target),
            "attention lanes at value width {d}: raw Vulkan and wgpu on one GPU"
        );
    }
}
