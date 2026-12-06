//! POOT-1736 SC-002: header/tensor-directory plan and budget verification for `Qwen4-35B-A3B-UD-Q6_K_XL`
//! (GGUF arch `qwen4exp`, 52.21 GB across two shards, zero tensor bytes read).
//!
//! Asserts that `per_layer_token_embd.weight` (`21,760,487,424` B = `20.27 GiB` `Q8_0`, logical
//! `[160_003_584, 128]`) is hosted (`POOT-1423`/`POOT-1424`) with **0 device `Weight` bytes**,
//! leaving ~`27.8-28.4 GiB` of device `Weight` bytes (including the `nextn_predict_layers = 1` MTP
//! block), fitting well within both 48 GiB PTX and 96 GiB Strix Halo budgets, and planning cleanly
//! across `wgpu`, `Vulkan`, `ROCm`, and `PTX`.
//!
//! Mutation: skip `hosted::apply` in `compile_staged` (or include `w.l1.ple.table` on device);
//! `per_layer_token_embd.weight` adds 20.27 GiB of device weights, `Vulkan`/`wgpu` refuses 32-bit
//! packed addressing, and the 48 GiB PTX budget and `Weight` byte assertions go red.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_graph_plan::staged::{StagedCompileError, SyncAction, TargetSet};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, IndexSource, PlanError, Target,
    WeightFormats, multi_device::topology::DeviceId,
};
use poot_llm::driver::capacity::{
    Budget, CapacityRefusal, DeviceObservation, Footprint, Ledger, Observation, Planner,
    SUPPORT_RESERVE_BYTES,
};
use poot_llm::driver::placement::Placement;
use poot_llm::driver::{
    AdmittedKvLayout, DraftPolicy, DriverOptions, EntrySuffix, LoadOptions, ModelHandle,
    PreparedSetLimits, ServingShapes, Warm,
};
use poot_models::model::{StepShape, StepSpec};
use poot_models::registry::{RawConfig, Registry};
use poot_models::test_support::qwen4_35b_a3b::SparseSet;
use poot_quant::SourceRole;
use poot_quant::format::WeightFormat;
use poot_quant::weights::WeightEntry;
use poot_runtime_common::BufferRole;
use poot_target::{AmdArch, Backend, DeviceCaps, ElementKind};
use poot_tensor::DType;

const GIB: f64 = (1u64 << 30) as f64;
const PTX_48_GIB_BYTES: u64 = 48 << 30;
const STRIX_HALO_96_GIB_BYTES: u64 = 96 << 30;

fn handle() -> (Arc<ModelHandle>, SparseSet) {
    let set = SparseSet::create();
    let registry = Registry::builtin().unwrap();
    let handle = ModelHandle::load(&set.paths[0], &registry, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("Qwen4-35B-A3B header load failed: {e}"));
    (Arc::new(handle), set)
}

fn target_set(backend: Backend, mut caps: DeviceCaps, budget_bytes: u64) -> TargetSet {
    caps.memory_budget_bytes = Some(budget_bytes);
    if backend == Backend::Nvptx || matches!(backend, Backend::AmdGcn(_)) {
        caps.max_buffer_bytes = caps.max_buffer_bytes.max(budget_bytes);
    }
    TargetSet::single(DeviceId(0), Target::Gpu { backend, caps })
}

fn driver_options(isl: usize, osl: usize, chunk: usize, draft: DraftPolicy) -> DriverOptions {
    let capacity = NonZeroUsize::new(isl + osl).unwrap();
    DriverOptions {
        trace: poot_llm::driver::serving_trace_limits(capacity),
        prepared: PreparedSetLimits {
            max_entries: NonZeroUsize::new(64).unwrap(),
            max_retained_bytes: NonZeroU64::new(8 << 30).unwrap(),
        },
        hidden_window: draft.carry_window(),
        draft,
        ..DriverOptions::generation(capacity, NonZeroUsize::new(chunk).unwrap())
    }
}

fn shapes(prompts: &[usize]) -> ServingShapes<'_> {
    ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &[NonZeroUsize::MIN],
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Prompts(prompts),
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

fn plan_on(
    handle: &Arc<ModelHandle>,
    targets: &TargetSet,
    isl: usize,
    osl: usize,
    chunk: usize,
    draft: DraftPolicy,
) -> Footprint {
    let prompts = [isl];
    Planner::new(
        Arc::clone(handle),
        targets,
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(targets),
    )
    .unwrap()
    .plan(
        driver_options(isl, osl, chunk, draft),
        &shapes(&prompts),
        &[],
    )
    .unwrap_or_else(|e| panic!("plan failed on {targets:?}: {e}"))
    .footprint
}

fn role_bytes(footprint: &Footprint, wanted: BufferRole) -> u64 {
    footprint
        .role_bytes(DeviceId(0))
        .unwrap()
        .into_iter()
        .find(|(role, _)| *role == wanted)
        .map_or(0, |(_, bytes)| bytes)
}

#[test]
fn qwen4_35b_a3b_q6_engram_hosted_and_plans_across_wgpu_vulkan_rocm_and_ptx() {
    let (handle, set) = handle();
    let index = set.index();
    let model = Registry::builtin()
        .unwrap()
        .build(&RawConfig::Gguf(&index), handle.store())
        .unwrap()
        .model;
    assert!(
        model.schema().draft().is_some(),
        "Qwen4-35B-A3B declares the nextn_predict_layers=1 MTP draft program"
    );

    // Verify stored checkpoint metadata: 20.27 GiB Q8_0 per_layer_token_embd.weight + F16 ple_conv1d.
    let WeightEntry::Packed(engram) = handle
        .store()
        .get("per_layer_token_embd.weight")
        .expect("per_layer_token_embd.weight in shard 2")
    else {
        panic!("per_layer_token_embd.weight must be Packed(Q8_0)");
    };
    assert_eq!(engram.weight().format(), WeightFormat::Q8_0);
    assert_eq!(engram.weight().shape(), [160_003_584, 128]);
    assert_eq!(engram.bytes(SourceRole::Blocks).len(), 21_760_487_424);

    let WeightEntry::Dense(ple_conv) = handle
        .store()
        .get("blk.1.ple_conv1d.weight")
        .expect("blk.1.ple_conv1d.weight")
    else {
        panic!("blk.1.ple_conv1d.weight must be Dense(F16)");
    };
    assert_eq!(ple_conv.dtype(), DType::F16);
    assert_eq!(ple_conv.shape(), [8192, 4]);

    // 1a. Decode stage-level check on 64-bit GPU backends (ROCm, PTX): zero device bytes for
    //     w.l1.ple.table, one device-indexed GatherRows sync of [16, 136] I8 (2,176 stored Q8_0 bytes
    //     per token), and F16 w.l1.ple.conv kept as ElementKind::F16.
    let decode_shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::MIN,
        NonZeroUsize::new(256).unwrap(),
    );
    let traced = model
        .trace(
            &StepSpec::step(decode_shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let bound = poot_graph_plan::bind_packed_weights(
        &traced,
        &WeightFormats::from_weight_map(model.weights()),
    )
    .unwrap();
    for (name, backend, caps) in [
        (
            "ROCm",
            Backend::AmdGcn(AmdArch::gfx1151()),
            poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
        ),
        ("PTX", Backend::Nvptx, DeviceCaps::ptx_default()),
    ] {
        let caps = DeviceCaps {
            memory_budget_bytes: Some(STRIX_HALO_96_GIB_BYTES),
            max_buffer_bytes: caps.max_buffer_bytes.max(STRIX_HALO_96_GIB_BYTES),
            ..caps
        };
        let program = poot_graph_plan::test_support::compile_single(
            &bound,
            Target::Gpu { backend, caps },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{name}: decode compile failed: {e}"));
        let mut saw_f16_conv = false;
        for (_, _, stage) in program.stages() {
            let g = stage.graph();
            for &cid in g.consts() {
                let cname = g.meta(cid).name();
                assert!(
                    cname
                        .as_deref()
                        .is_none_or(|n| !n.starts_with("w.l1.ple.table")),
                    "{name}: w.l1.ple.table must not reside on device"
                );
                if cname.as_deref() == Some("w.l1.ple.conv") {
                    assert_eq!(
                        stage.storage().storage(cid).buffer_storage().element(),
                        ElementKind::F16,
                        "{name}: w.l1.ple.conv must stay F16 on device"
                    );
                    saw_f16_conv = true;
                }
            }
        }
        assert!(saw_f16_conv, "{name}: w.l1.ple.conv present as F16");
        let device_indexed: Vec<_> = program
            .hosted()
            .iter()
            .filter(|site| matches!(site.index, IndexSource::Device(_)))
            .collect();
        let [site] = device_indexed[..] else {
            panic!(
                "{name}: expected 1 device-indexed hosted gather, got {}",
                device_indexed.len()
            );
        };
        let [rows] = site.rows.as_slice() else {
            panic!("{name}: Q8_0 has 1 source");
        };
        assert_eq!(
            (rows.aval.shape.clone(), rows.aval.dtype),
            (vec![16, 136], DType::I8),
            "{name}: 16 rows x 136 stored Q8_0 bytes (4 blocks x 34 B) per decode token"
        );
        assert!(
            program
                .sync_points()
                .iter()
                .any(|s| matches!(&s.action, SyncAction::GatherRows(g) if g == site)),
            "{name}: GatherRows sync point wired"
        );
    }

    // 1b. wgpu and Vulkan (`SpirvVulkan`, 32-bit bit-offset kernels): `per_layer_token_embd.weight`
    //     (174,083,899,424 bits) IS hosted off-device, so compilation reaches `output.weight`
    //     (`[248_320, 2048]` Q8_0 = 540,344,320 B + 1 guard word = 4,322,754,592 bits), where both
    //     wgpu and Vulkan refuse typed with `PackedSourceAddressing` against `u32::MAX` (4,294,967,295 bits).
    for (name, caps) in [
        ("wgpu", poot_test_util::device_caps::wgpu_rdna3_igpu()),
        ("Vulkan", poot_test_util::device_caps::vulkan_rdna3_igpu()),
    ] {
        let caps = DeviceCaps {
            memory_budget_bytes: Some(STRIX_HALO_96_GIB_BYTES),
            ..caps
        };
        let err = poot_graph_plan::test_support::compile_single(
            &bound,
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps,
            },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .expect_err("SpirvVulkan must refuse 540.3 MB Q8_0 output.weight > u32::MAX bits");
        let StagedCompileError::Compile(CompileError::Plan(plan_err)) = err else {
            panic!("{name}: expected stage Plan refusal, got {err:?}");
        };
        let PlanError::Refused(refusal) = *plan_err else {
            panic!("{name}: expected PlanError::Refused, got {plan_err:?}");
        };
        assert_eq!(
            refusal.missing,
            Capability::PackedSourceAddressing {
                format: WeightFormat::Q8_0,
                source_bits: 4_322_754_592,
                max_bits: u64::from(u32::MAX),
            },
            "{name}: exact Q8_0 output.weight 32-bit addressing refusal (engram already hosted)"
        );
    }

    // 2. Full Planner footprint & budget checks across ROCm (96 GiB Strix Halo) and PTX (48 GiB),
    //    including MTP (`DraftPolicy::Mtp { k: 2 }`).
    let mtp = DraftPolicy::Mtp {
        k: NonZeroUsize::new(2).unwrap(),
    };
    let targets = [
        (
            "ROCm-StrixHalo-96GiB",
            target_set(
                Backend::AmdGcn(AmdArch::gfx1151()),
                poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
                STRIX_HALO_96_GIB_BYTES,
            ),
            STRIX_HALO_96_GIB_BYTES,
        ),
        (
            "PTX-48GiB",
            target_set(Backend::Nvptx, DeviceCaps::ptx_default(), PTX_48_GIB_BYTES),
            PTX_48_GIB_BYTES,
        ),
    ];

    for (label, tset, card_bytes) in &targets {
        let fp = plan_on(&handle, tset, 1024, 256, 1024, mtp.clone());
        let weight_bytes = role_bytes(&fp, BufferRole::Weight);
        let weight_gib = weight_bytes as f64 / GIB;
        let total_bytes = fp.device_bytes(DeviceId(0)).unwrap();
        eprintln!(
            "== {label} (isl=1024, osl=256, mtp k=2): weights={weight_gib:.3} GiB ({weight_bytes} B), total={:.3} GiB of {:.1} GiB",
            total_bytes as f64 / GIB,
            *card_bytes as f64 / GIB,
        );
        // Total file bytes are 48.62 GiB; hosting the 20.27 GiB Q8_0 engram table (and 0.50 GiB token_embd)
        // leaves ~27.85-28.45 GiB of device Weight bytes (including blk.40 MTP).
        assert!(
            (27.5..28.6).contains(&weight_gib),
            "{label}: expected ~27.8-28.4 GiB device Weight bytes (0 for 20.27 GiB engram), got {weight_gib:.3} GiB"
        );
        assert!(
            total_bytes + SUPPORT_RESERVE_BYTES <= *card_bytes,
            "{label}: total {:.2} GiB + reserve exceeds {:.2} GiB budget",
            total_bytes as f64 / GIB,
            *card_bytes as f64 / GIB,
        );
        assert!(
            fp.largest(DeviceId(0), 32)
                .iter()
                .all(|owner| !owner.id.starts_with("w.l1.ple.table")),
            "{label}: hosted per_layer_token_embd.weight must have 0 device allocations"
        );

        let obs = |free: u64| Observation {
            devices: vec![DeviceObservation {
                device: DeviceId(0),
                target: tset.devices()[0].1,
                pci_address: poot_target::Queried::Unknown,
                free_bytes: Some(free),
                held_bytes: 0,
            }],
            host: None,
        };
        assert_eq!(
            Budget::observed(
                &obs(total_bytes + SUPPORT_RESERVE_BYTES),
                SUPPORT_RESERVE_BYTES
            )
            .admit(&fp, &Ledger::default()),
            Ok(())
        );
        let Err(CapacityRefusal::OverBudget { largest, .. }) = Budget::observed(
            &obs(total_bytes + SUPPORT_RESERVE_BYTES - 1),
            SUPPORT_RESERVE_BYTES,
        )
        .admit(&fp, &Ledger::default()) else {
            panic!("{label}: 1 byte short must refuse OverBudget");
        };
        assert!(
            largest
                .iter()
                .all(|owner| !owner.id.starts_with("w.l1.ple.table")),
            "{label}: OverBudget report must not name hosted w.l1.ple.table"
        );
    }

    // Long-context decode-curve cell (isl=8192, osl=256, chunk=2048) also fits inside 48 GiB PTX.
    let ptx_48 = &targets[1].1;
    let long_fp = plan_on(&handle, ptx_48, 8192, 256, 2048, DraftPolicy::Off);
    let long_total = long_fp.device_bytes(DeviceId(0)).unwrap();
    eprintln!(
        "== PTX-48GiB (isl=8192, osl=256, chunk=2048): weights={:.3} GiB, total={:.3} GiB of 48.0 GiB",
        role_bytes(&long_fp, BufferRole::Weight) as f64 / GIB,
        long_total as f64 / GIB,
    );
    assert!(
        long_total + SUPPORT_RESERVE_BYTES <= PTX_48_GIB_BYTES,
        "isl=8192 chunk=2048 must fit 48 GiB PTX: {:.2} GiB",
        long_total as f64 / GIB,
    );
}
