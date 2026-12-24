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

use poot_graph_plan::staged::{SyncAction, TargetSet};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, IndexSource, PlanError, Target,
    WeightFormats, compile, multi_device::topology::DeviceId,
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
use poot_model_rows::qwen4_35b_a3b::SparseSet;
use poot_models::model::{StepShape, StepSpec};
use poot_models::registry::{RawConfig, Registry};
use poot_quant::SourceRole;
use poot_quant::WeightFormat;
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

    // 1a. Decode stage-level check across all four GPU backends (`ROCm`, `PTX`, `wgpu`, `Vulkan`):
    //     zero device bytes for `w.l1.ple.table`, one device-indexed `GatherRows` sync of `[16, 136]`
    //     `I8` (2,176 stored `Q8_0` bytes per token), `F16` `w.l1.ple.conv` kept as `ElementKind::F16`,
    //     and `[248_320, 2048]` `Q8_0` `output.weight` (`540,344,320` B = `515.31 MiB` > `u32::MAX` bits)
    //     planned cleanly on 32-bit `SpirvVulkan` (`wgpu` and `Vulkan`) via word+bit packed addressing.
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
        (
            "wgpu",
            Backend::SpirvVulkan,
            poot_test_util::device_caps::wgpu_rdna3_igpu(),
        ),
        (
            "Vulkan",
            Backend::SpirvVulkan,
            poot_test_util::device_caps::vulkan_rdna3_igpu(),
        ),
    ] {
        let max_buffer_bytes = if backend == Backend::SpirvVulkan {
            caps.max_buffer_bytes
        } else {
            caps.max_buffer_bytes.max(STRIX_HALO_96_GIB_BYTES)
        };
        let caps = DeviceCaps {
            memory_budget_bytes: Some(STRIX_HALO_96_GIB_BYTES),
            max_buffer_bytes,
            ..caps
        };
        let program = poot_graph_plan::test_support::compile_single(
            &bound,
            Target::Gpu { backend, caps },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{name}: decode compile failed: {e}"));
        let mut saw_f16_conv = false;
        let mut saw_output_weight = false;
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
                if cname.as_deref().is_some_and(|n| n.starts_with("w.head")) {
                    saw_output_weight = true;
                }
            }
        }
        assert!(saw_f16_conv, "{name}: w.l1.ple.conv present as F16");
        assert!(
            saw_output_weight,
            "{name}: 515.3 MiB Q8_0 output.weight resides and plans on device"
        );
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

    // 1b. Without hosting (plain single-stage `compile` with a roomy buffer limit), the 20.27 GiB
    //     `per_layer_token_embd.weight` (`[160_003_584, 128]` Q8_0 = `5,440,121,857` u32 words >
    //     `u32::MAX` = `4,294,967,295` words) is STILL refused by name on 32-bit `SpirvVulkan` with
    //     `Capability::PackedSourceAddressing`, proving hosting is required for >16 GiB tables.
    {
        let b = poot_graph_ir::Builder::for_tests();
        let ids = b
            .slot(
                poot_graph_ir::Slot::Token,
                poot_graph_ir::TensorType::new(vec![16], DType::I32),
            )
            .unwrap();
        let engram_desc = engram.weight();
        let sources: Vec<_> = poot_graph_ir::packed_source_constants("w.l1.ple.table", engram_desc)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();
        let deq = b.packed_dequant(&sources, engram_desc).unwrap();
        let gathered = b.gather(deq, 0, ids).unwrap();
        let unhosted_engram = b.finish(gathered).unwrap();
        let roomy_vulkan_caps = DeviceCaps {
            max_buffer_bytes: u64::MAX / 2,
            memory_budget_bytes: Some(STRIX_HALO_96_GIB_BYTES),
            ..poot_test_util::device_caps::vulkan_rdna3_igpu()
        };
        let err = compile(
            &unhosted_engram,
            &Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: roomy_vulkan_caps,
            },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .expect_err("unhosted 20.27 GiB Q8_0 engram > u32::MAX words must refuse on SpirvVulkan");
        let CompileError::Plan(plan_err) = err else {
            panic!("expected Plan refusal, got {err:?}");
        };
        let PlanError::Refused(refusal) = *plan_err else {
            panic!("expected PlanError::Refused, got {plan_err:?}");
        };
        assert_eq!(
            refusal.missing,
            Capability::PackedSourceAddressing {
                format: WeightFormat::Q8_0,
                source_words: 5_440_121_857,
                max_words: u64::from(u32::MAX),
            }
        );
    }

    // 2. Full Planner footprint & budget checks across ROCm, Vulkan, and wgpu (96 GiB Strix Halo)
    //    plus PTX (48 GiB), including MTP (`DraftPolicy::Mtp { k: 2 }`).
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
        (
            "Vulkan-StrixHalo-96GiB",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::vulkan_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
            STRIX_HALO_96_GIB_BYTES,
        ),
        (
            "wgpu-StrixHalo-96GiB",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::wgpu_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
            STRIX_HALO_96_GIB_BYTES,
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

fn workspace_bytes(footprint: &Footprint) -> u64 {
    footprint
        .role_bytes(DeviceId(0))
        .unwrap()
        .into_iter()
        .filter(|(role, _)| {
            matches!(
                role,
                BufferRole::Activation | BufferRole::Input | BufferRole::Output | BufferRole::Meta
            )
        })
        .map(|(_, bytes)| bytes)
        .sum()
}

/// Planned `decode-curve-large` (`isl = 8192, osl = 128`, `PrefillChunkPolicy::Auto`) GPU workspace for
/// `Qwen4-35B-A3B-UD-Q6_K_XL` stays under `450 MiB` (`~0.35 GiB`, well under the `0.75 GiB` budget) across
/// ROCm, PTX, Vulkan, and wgpu because every layer's dead-input GDN/PLE conv-window and SSM state-commit
/// copy executes inline and shares the untyped activation arena across all 40 layers.
///
/// Mutation: pass `allow_inline = false` in `poot_graph_plan::planner::plan_graph`; all 31 `[1, 1024, 8192]`
/// conv-window roots and 30 `2 MiB` SSM outputs stay pinned until the stage epilogue, driving `workspace_bytes`
/// back to `1.43 GiB` (`1.34 GiB` on wgpu) and turning the `<= 450 MiB` (`<= 0.75 GiB`) assertion red.
#[test]
fn qwen4_35b_a3b_q6_decode_curve_workspace_stays_under_budget_across_backends() {
    use poot_llm::driver::capacity::{PrefillChunkPolicy, chunk_candidates, fit_prefill_chunk};

    const ISL: usize = 8192;
    const OSL: usize = 128;
    const MAX_WORKSPACE_BYTES: u64 = 450 << 20;

    let (handle, _set) = handle();
    let candidates = chunk_candidates(
        NonZeroUsize::new(ISL).unwrap(),
        handle.config().prefill_granule,
    );
    let prompts = [ISL];
    let serving = shapes(&prompts);
    let targets = [
        (
            "ROCm-StrixHalo",
            target_set(
                Backend::AmdGcn(AmdArch::gfx1151()),
                poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "PTX-Sm120",
            target_set(
                Backend::Nvptx,
                poot_test_util::device_caps::ptx_sm120(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "Vulkan-StrixHalo",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::vulkan_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "wgpu-StrixHalo",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::wgpu_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
    ];

    let base_opts = driver_options(ISL, OSL, ISL, DraftPolicy::Off);
    for (label, tset) in &targets {
        let obs = || Observation {
            devices: vec![DeviceObservation {
                device: DeviceId(0),
                target: tset.devices()[0].1,
                pci_address: poot_target::Queried::Unknown,
                free_bytes: Some(STRIX_HALO_96_GIB_BYTES),
                held_bytes: 0,
            }],
            host: None,
        };
        let fitted = fit_prefill_chunk(
            &handle,
            tset,
            poot_graph_plan::DeviceOptions::none_for(tset),
            obs,
            &base_opts,
            &serving,
            PrefillChunkPolicy::Auto(&candidates),
        )
        .unwrap_or_else(|e| panic!("{label}: fit_prefill_chunk failed: {e}"));
        assert_eq!(
            fitted.chunk.get(),
            1024,
            "{label}: Auto prefill chunk for Qwen4-35B-A3B isl=8192"
        );

        let fp = fitted.footprint.expect("admitted against a known budget");
        let ws = workspace_bytes(&fp);
        let weights = role_bytes(&fp, BufferRole::Weight);
        let state = role_bytes(&fp, BufferRole::State);
        eprintln!(
            "== {label} qwen4-35b-a3b-q6 (isl={ISL}, osl={OSL}, chunk={}): weights={:.3} GiB, state={:.3} GiB, workspace={:.3} GiB ({ws} B)",
            fitted.chunk,
            weights as f64 / GIB,
            state as f64 / GIB,
            ws as f64 / GIB,
        );
        assert!(
            ws <= MAX_WORKSPACE_BYTES,
            "{label}: planned workspace {:.3} GiB ({ws} B) exceeds {:.3} GiB budget",
            ws as f64 / GIB,
            MAX_WORKSPACE_BYTES as f64 / GIB,
        );
    }
}

fn sparse_qwen3_4b_q4km_handle() -> (Arc<ModelHandle>, poot_test_util::UniqueTempPath) {
    use poot_load::gguf::GgufValue;
    use std::os::unix::fs::FileExt;

    struct TensorEntry {
        name: String,
        ne: Vec<u64>,
        ggml_type: u32,
        offset: u64,
    }

    const GGML_F32: u32 = 0;
    const GGML_Q4_K: u32 = 12;
    const GGML_Q6_K: u32 = 14;

    let tensor_bytes = |ne: &[u64], ggml_type: u32| -> u64 {
        let elems: u64 = ne.iter().product();
        match ggml_type {
            GGML_F32 => elems * 4,
            GGML_Q4_K => (elems / 256) * 144,
            GGML_Q6_K => (elems / 256) * 210,
            other => unreachable!("unexpected ggml_type {other}"),
        }
    };

    let mut tensors = Vec::with_capacity(398);
    let mut offset = 0u64;
    let mut push = |name: String, ne: Vec<u64>, ggml_type: u32| {
        offset = offset.next_multiple_of(32);
        let bytes = tensor_bytes(&ne, ggml_type);
        tensors.push(TensorEntry {
            name,
            ne,
            ggml_type,
            offset,
        });
        offset += bytes;
    };

    push("output_norm.weight".into(), vec![2560], GGML_F32);
    push("token_embd.weight".into(), vec![2560, 151_936], GGML_Q6_K);
    for l in 0..36u32 {
        let v_down_ty = if !(4..31).contains(&l) || l.is_multiple_of(3) {
            GGML_Q6_K
        } else {
            GGML_Q4_K
        };
        push(
            format!("blk.{l}.attn_k.weight"),
            vec![2560, 1024],
            GGML_Q4_K,
        );
        push(format!("blk.{l}.attn_k_norm.weight"), vec![128], GGML_F32);
        push(format!("blk.{l}.attn_norm.weight"), vec![2560], GGML_F32);
        push(
            format!("blk.{l}.attn_output.weight"),
            vec![4096, 2560],
            GGML_Q4_K,
        );
        push(
            format!("blk.{l}.attn_q.weight"),
            vec![2560, 4096],
            GGML_Q4_K,
        );
        push(format!("blk.{l}.attn_q_norm.weight"), vec![128], GGML_F32);
        push(
            format!("blk.{l}.attn_v.weight"),
            vec![2560, 1024],
            v_down_ty,
        );
        push(
            format!("blk.{l}.ffn_down.weight"),
            vec![9728, 2560],
            v_down_ty,
        );
        push(
            format!("blk.{l}.ffn_gate.weight"),
            vec![2560, 9728],
            GGML_Q4_K,
        );
        push(format!("blk.{l}.ffn_norm.weight"), vec![2560], GGML_F32);
        push(
            format!("blk.{l}.ffn_up.weight"),
            vec![2560, 9728],
            GGML_Q4_K,
        );
    }

    let n = GgufValue::U32;
    let kvs: Vec<(&str, GgufValue)> = vec![
        ("general.architecture", GgufValue::Str("qwen3".into())),
        ("qwen3.block_count", n(36)),
        ("qwen3.context_length", n(40_960)),
        ("qwen3.embedding_length", n(2560)),
        ("qwen3.feed_forward_length", n(9728)),
        ("qwen3.attention.head_count", n(32)),
        ("qwen3.attention.head_count_kv", n(8)),
        ("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0)),
        (
            "qwen3.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        ),
        ("qwen3.attention.key_length", n(128)),
        ("qwen3.attention.value_length", n(128)),
        ("tokenizer.ggml.model", GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre", GgufValue::Str("qwen2".into())),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                (0..151_936)
                    .map(|id| GgufValue::Str(format!("t{id}")))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::Str("t1 t2".into())]),
        ),
        ("tokenizer.ggml.eos_token_id", n(151_645)),
    ];

    let gstr = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let scalar = |out: &mut Vec<u8>, v: &GgufValue| match v {
        GgufValue::U32(x) => out.extend(x.to_le_bytes()),
        GgufValue::F32(x) => out.extend(x.to_le_bytes()),
        GgufValue::Str(s) => gstr(out, s),
        other => panic!("{other:?}"),
    };
    let tag = |v: &GgufValue| -> u32 {
        match v {
            GgufValue::U32(_) => 4,
            GgufValue::F32(_) => 6,
            GgufValue::Str(_) => 8,
            other => panic!("{other:?}"),
        }
    };
    let mut head = b"GGUF".to_vec();
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((kvs.len() as u64).to_le_bytes());
    for (key, value) in &kvs {
        gstr(&mut head, key);
        match value {
            GgufValue::Array(items) => {
                head.extend(9u32.to_le_bytes());
                head.extend(tag(&items[0]).to_le_bytes());
                head.extend((items.len() as u64).to_le_bytes());
                items.iter().for_each(|item| scalar(&mut head, item));
            }
            other => {
                head.extend(tag(other).to_le_bytes());
                scalar(&mut head, other);
            }
        }
    }
    for t in &tensors {
        gstr(&mut head, &t.name);
        head.extend((t.ne.len() as u32).to_le_bytes());
        t.ne.iter().for_each(|d| head.extend(d.to_le_bytes()));
        head.extend(t.ggml_type.to_le_bytes());
        head.extend(t.offset.to_le_bytes());
    }
    while !head.len().is_multiple_of(32) {
        head.push(0);
    }

    let path = poot_test_util::unique_temp_path("qwen3-4b-q4km.gguf");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(&path).unwrap();
    file.write_all_at(&head, 0).unwrap();
    file.set_len(head.len() as u64 + offset.next_multiple_of(32))
        .unwrap();

    let registry = Registry::builtin().unwrap();
    let handle = ModelHandle::load(&path, &registry, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("Qwen3-4B-Q4_K_M sparse header load failed: {e}"));
    (Arc::new(handle), path)
}

/// Planned `decode-curve` (`isl = 8192, osl = 128`, `PrefillChunkPolicy::Auto`) footprint for
/// `Qwen3-4B-Q4_K_M` on Strix Halo ROCm and Vulkan selects `chunk = 512` (`chunk = 1024` on PTX `sm_120`),
/// keeping `workspace_bytes <= 128 MiB` (`~0.06-0.10 GiB`, well under `0.45 GiB`) and total planned device
/// allocations `<= 3.70 GiB` (well under `4.55 GiB`).
#[test]
fn qwen3_4b_q4km_strix_halo_decode_curve_workspace_and_vram_stay_under_budget() {
    use poot_llm::driver::capacity::{PrefillChunkPolicy, chunk_candidates, fit_prefill_chunk};

    const ISL: usize = 8192;
    const OSL: usize = 128;
    const MAX_WORKSPACE_BYTES: u64 = 128 << 20;
    const MAX_TOTAL_BYTES: u64 = 3_972_844_748; // 3.70 GiB

    let (handle, _file) = sparse_qwen3_4b_q4km_handle();
    let candidates = chunk_candidates(
        NonZeroUsize::new(ISL).unwrap(),
        handle.config().prefill_granule,
    );
    let prompts = [ISL];
    let serving = shapes(&prompts);
    let targets = [
        (
            "ROCm-StrixHalo",
            target_set(
                Backend::AmdGcn(AmdArch::gfx1151()),
                poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
                STRIX_HALO_96_GIB_BYTES,
            ),
            512usize,
        ),
        (
            "Vulkan-StrixHalo",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::vulkan_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
            512usize,
        ),
        (
            "PTX-Sm120",
            target_set(
                Backend::Nvptx,
                poot_test_util::device_caps::ptx_sm120(),
                STRIX_HALO_96_GIB_BYTES,
            ),
            1024usize,
        ),
    ];

    let base_opts = driver_options(ISL, OSL, ISL, DraftPolicy::Off);
    for (label, tset, expected_chunk) in &targets {
        let obs = || Observation {
            devices: vec![DeviceObservation {
                device: DeviceId(0),
                target: tset.devices()[0].1,
                pci_address: poot_target::Queried::Unknown,
                free_bytes: Some(STRIX_HALO_96_GIB_BYTES),
                held_bytes: 0,
            }],
            host: None,
        };
        let fitted = fit_prefill_chunk(
            &handle,
            tset,
            poot_graph_plan::DeviceOptions::none_for(tset),
            obs,
            &base_opts,
            &serving,
            PrefillChunkPolicy::Auto(&candidates),
        )
        .unwrap_or_else(|e| panic!("{label}: fit_prefill_chunk failed: {e}"));
        assert_eq!(
            fitted.chunk.get(),
            *expected_chunk,
            "{label}: Auto prefill chunk for Qwen3-4B-Q4_K_M isl=8192"
        );

        let fp = fitted.footprint.expect("admitted against a known budget");
        let ws = workspace_bytes(&fp);
        let total = fp.device_bytes(DeviceId(0)).unwrap();
        let weights = role_bytes(&fp, BufferRole::Weight);
        let state = role_bytes(&fp, BufferRole::State);
        eprintln!(
            "== {label} qwen3-4b-q4km (isl={ISL}, osl={OSL}, chunk={}): weights={:.3} GiB, state={:.3} GiB, workspace={:.4} GiB ({ws} B), total={:.3} GiB",
            fitted.chunk,
            weights as f64 / GIB,
            state as f64 / GIB,
            ws as f64 / GIB,
            total as f64 / GIB,
        );
        assert!(
            ws <= MAX_WORKSPACE_BYTES,
            "{label}: workspace {:.4} GiB ({ws} B) exceeds 128 MiB budget",
            ws as f64 / GIB,
        );
        assert!(
            total <= MAX_TOTAL_BYTES,
            "{label}: total device footprint {:.3} GiB exceeds 3.70 GiB budget",
            total as f64 / GIB,
        );
    }
}

/// POOT-1796 SC-002: `Qwen4-35B-A3B-UD-Q6_K_XL` staged paged decode (`capacity = 8832, rows = 1,
/// seqs = 1, pool_slots = 8848`) across ROCm, PTX, Vulkan, and wgpu lowers all 10 full-attention
/// layers in post-sync stages directly to 6-ary `OpKind::SelectedAttention` with
/// `KeyLayout::Paged { block: 16 }`, emits zero `ops::paged_view` full-capacity KV `Gather` or
/// `Transpose` copies (matching contiguous decode's transpose count), emits zero
/// `DynamicUpdateSlice` equations on `StateRole::Blocked` `kv.l*.index_blocks`, and folds all
/// `[0, 1)` unit-sequence state-table gathers (`gdn.l*.ssm`, `kv.l*.index_blocks`, `kv.l*.index_tail*`).
///
/// Mutations:
/// - Strip `IndexRange` across `split_stages` or restrict `selection::selected_attention` to
///   `KeyLayout::Single`; paged decode re-introduces 20 `[8832, 2, 256]` `Gather` + `Transpose`
///   copies and `paged_selected == 10` goes red.
/// - Disable `fold_unit_table_gathers`; 60 unit-sequence `Gather` dispatches reappear and the
///   `unit_state_gathers` assertion goes red.
#[test]
fn qwen4_35b_a3b_q6_paged_decode_eliminates_paged_view_copies_and_unit_seq_gathers() {
    use poot_graph_ir::{Atom, KeyLayout, OpKind};
    use poot_models::model::KvLayout;

    let (handle, set) = handle();
    let index = set.index();
    let model = Registry::builtin()
        .unwrap()
        .build(&RawConfig::Gguf(&index), handle.store())
        .unwrap()
        .model;
    let formats = WeightFormats::from_weight_map(model.weights());

    let capacity = NonZeroUsize::new(8832).unwrap();
    let contig_traced = model
        .trace(
            &StepSpec::step(StepShape::new(
                NonZeroUsize::MIN,
                NonZeroUsize::MIN,
                capacity,
            )),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let contig_bound = poot_graph_plan::bind_packed_weights(&contig_traced, &formats).unwrap();

    let paged_shape =
        StepShape::new(NonZeroUsize::MIN, NonZeroUsize::MIN, capacity).with_kv(KvLayout::Paged {
            pool_slots: NonZeroUsize::new(8848).unwrap(),
            seqs: NonZeroUsize::MIN,
        });
    let paged_traced = model
        .trace(
            &StepSpec::step(paged_shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let paged_bound = poot_graph_plan::bind_packed_weights(&paged_traced, &formats).unwrap();

    let compile_opts = CompileOptions::new(CompileLimits::STANDARD);

    for (label, tset) in [
        (
            "ROCm-StrixHalo",
            target_set(
                Backend::AmdGcn(AmdArch::gfx1151()),
                poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "PTX-Sm120",
            target_set(
                Backend::Nvptx,
                poot_test_util::device_caps::ptx_sm120(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "Vulkan-StrixHalo",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::vulkan_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
        (
            "wgpu-StrixHalo",
            target_set(
                Backend::SpirvVulkan,
                poot_test_util::device_caps::wgpu_rdna3_igpu(),
                STRIX_HALO_96_GIB_BYTES,
            ),
        ),
    ] {
        let target = tset.devices()[0].1;
        let contig_prog =
            poot_graph_plan::test_support::compile_single(&contig_bound, target, &compile_opts)
                .unwrap_or_else(|e| {
                    panic!("{label}: contiguous single-device compile failed: {e}")
                });
        let paged_prog =
            poot_graph_plan::test_support::compile_single(&paged_bound, target, &compile_opts)
                .unwrap_or_else(|e| panic!("{label}: paged single-device compile failed: {e}"));
        assert!(
            paged_prog.stages().count() >= 2,
            "{label}: hosted w.l1.ple.table GatherRows must split stages before layers 1..39"
        );

        let contig_transposes: usize = contig_prog
            .stages()
            .map(|(_, _, s)| {
                s.graph()
                    .eqns()
                    .iter()
                    .filter(|e| matches!(e.op, OpKind::Transpose { .. }))
                    .count()
            })
            .sum();

        let mut paged_selected = 0usize;
        let mut paged_transposes = 0usize;
        let mut large_gathers = 0usize;
        let mut dus_count = 0usize;
        let mut unit_state_gathers = Vec::new();
        for (_, _, stage) in paged_prog.stages() {
            let g = stage.graph();
            for eqn in g.eqns() {
                match &eqn.op {
                    OpKind::SelectedAttention(attrs) => {
                        assert_eq!(
                            attrs.key,
                            KeyLayout::Paged {
                                block: NonZeroUsize::new(16).unwrap()
                            },
                            "{label}: SelectedAttention must use KeyLayout::Paged"
                        );
                        paged_selected += 1;
                    }
                    OpKind::Transpose { .. } => {
                        paged_transposes += 1;
                    }
                    OpKind::DynamicUpdateSlice { .. } => {
                        dus_count += 1;
                    }
                    OpKind::Gather { axis: 0 } => {
                        if g.aval(eqn.out).numel() >= (1 << 18) {
                            large_gathers += 1;
                        }
                        if let Some(Atom::Value(table_id)) = eqn.inputs.first()
                            && let Some(name) = g.meta(*table_id).name()
                            && (name.ends_with(".ssm")
                                || name.contains(".index_blocks")
                                || name.contains(".index_tail"))
                        {
                            unit_state_gathers.push(name.into_owned());
                        }
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(
            paged_selected, 10,
            "{label}: all 10 full-attention layers must lower to paged SelectedAttention"
        );
        assert_eq!(
            large_gathers, 0,
            "{label}: paged decode must emit 0 >=1 MiB KV/SSM Gather copies"
        );
        assert_eq!(
            paged_transposes, contig_transposes,
            "{label}: paged decode must emit 0 extra paged_view Transposes vs contiguous decode"
        );
        assert_eq!(
            dus_count, 0,
            "{label}: paged StateRole::Blocked must scatter touched blocks directly without DynamicUpdateSlice"
        );
        assert!(
            unit_state_gathers.is_empty(),
            "{label}: unit-sequence state gathers must fold at seqs=1, left: {unit_state_gathers:?}"
        );
    }
}
