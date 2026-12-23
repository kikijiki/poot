use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_graph_plan::multi_device::topology::DeviceId;
use poot_graph_plan::{DeviceOptions, Target, staged::TargetSet};
use poot_models::registry::{Fixture, RawConfig, Registry};
use poot_models::test_support::dense::{Dense, Family};
use poot_target::calibration::{Calibrated, SM_120_LLC_BYTES, STRIX_HALO_LLC_BYTES};
use poot_target::{AmdArch, Backend, DeviceCaps, Queried};

use super::*;
use crate::driver::capacity::{
    DeviceObservation, Observation, Planner, chunk_candidates, fit_prefill_chunk,
};
use crate::driver::device_tests::{mixtral_handle, options as mixtral_options};
use crate::driver::placement::Placement;
use crate::driver::tests::tiny_text;
use crate::driver::{DriverOptions, ModelHandle};

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn dense_4b_layer() -> Arc<ModelHandle> {
    dense_layer(2560, 9728, 32, 8)
}

fn dense_27b_layer() -> Arc<ModelHandle> {
    dense_layer(5120, 17408, 40, 8)
}

fn dense_tiny_layer() -> Arc<ModelHandle> {
    dense_layer(128, 256, 4, 2)
}

fn dense_layer(
    hidden: usize,
    intermediate: usize,
    heads: usize,
    kv_heads: usize,
) -> Arc<ModelHandle> {
    let head_dim = hidden / heads;
    let dense = Dense::new(Family::Qwen3)
        .vocab(64)
        .dims(hidden, intermediate, 1)
        .heads(heads, kv_heads)
        .head_dim(head_dim)
        .max_positions(8192);
    let fixture = Fixture::zeroed_bf16(dense.config(), dense.tensors());
    let raw = RawConfig::HfJson {
        config: &fixture.config,
        generation: None,
        preprocessor: None,
    };
    let registry = Registry::builtin().unwrap();
    Arc::new(
        ModelHandle::from_checkpoint(&raw, fixture.store, &registry, |_| Ok(tiny_text())).unwrap(),
    )
}

fn observe_target(targets: &TargetSet, free_bytes: u64) -> Observation {
    Observation {
        devices: vec![DeviceObservation {
            device: DeviceId(0),
            target: targets.devices()[0].1,
            pci_address: Queried::Unknown,
            free_bytes: Some(free_bytes),
            held_bytes: 0,
        }],
        host: None,
    }
}

/// Pure formula invariants for LLC/L2-aware chunk sizing:
/// (a) On a 32 MiB LLC with matrix units (`m_floor = 512`), dense 4B-width `F32` (`S = 38 KiB/tok`)
///     selects `512` while 27B-width `F32` (`S = 68 KiB/tok`, `S(512) = 34 MiB > 32 MiB`) steps down
///     to `256` via the single-slot guard; without matrix units (`m_floor = 0`), `F16` exceeds `F32`.
/// (b) On a 128 MiB L2 with matrix units, dense 4B-width selects `1024` and 27B-width selects `512`.
/// (c) High-expert routed MoE rounds `m_floor` up to the next power of two (`512/10 -> 2048`,
///     `256/8 -> 1024`) while low-expert MoE (`8/2`) stays LLC-bound at `1024`.
/// (d) `apply_llc_cap` with `None` returns `candidates` verbatim, a tiny LLC retains the smallest
///     candidate, and `rows > 1` scales `total_tokens = M * rows`.
///
/// Mutations, each red: drop single-slot check -> 27B-width on 32 MiB LLC returns `512`; drop
/// `next_power_of_two` on `m_floor` -> 512-expert MoE drops to `1024`; drop `m_cu` -> dense 4B
/// `F32` on 32 MiB LLC drops to `256`.
#[test]
fn llc_chunk_cap_balances_dense_cache_residency_and_moe_expert_sparsity() {
    let candidates_2048 = chunk_candidates(nz(2048), nz(1));
    let candidates_8192 = chunk_candidates(nz(8192), nz(1));

    // (a) 32 MiB LLC: dense 4B F32 selects 512 (wave-fill floor with S(512) = 19 MiB <= 32 MiB),
    // while 27B F32 (S(512) = 34 MiB > 32 MiB) steps down to 256 via the single-slot guard.
    let dense_4b_f32 = PrefillActivationProfile {
        arena_bytes_per_token: 107_520,
        largest_slot_bytes_per_token: 9_728 * 4,
        moe: None,
    };
    let dense_4b_f16 = PrefillActivationProfile {
        arena_bytes_per_token: 53_760,
        largest_slot_bytes_per_token: 9_728 * 2,
        moe: None,
    };
    let dense_27b_f32 = PrefillActivationProfile {
        arena_bytes_per_token: 180_224,
        largest_slot_bytes_per_token: 17_408 * 4,
        moe: None,
    };
    assert_eq!(
        apply_llc_cap(
            &candidates_2048,
            Some(STRIX_HALO_LLC_BYTES),
            dense_4b_f32,
            nz(1),
            true,
        )[0]
        .get(),
        512
    );
    assert_eq!(
        apply_llc_cap(
            &candidates_2048,
            Some(STRIX_HALO_LLC_BYTES),
            dense_27b_f32,
            nz(1),
            true,
        )[0]
        .get(),
        256
    );
    // Without matrix units (m_floor = 0), arena residency bounds both and F16 allows a wider chunk than F32.
    let no_mu_f32 = apply_llc_cap(
        &candidates_2048,
        Some(STRIX_HALO_LLC_BYTES),
        dense_4b_f32,
        nz(1),
        false,
    )[0]
    .get();
    let no_mu_f16 = apply_llc_cap(
        &candidates_2048,
        Some(STRIX_HALO_LLC_BYTES),
        dense_4b_f16,
        nz(1),
        false,
    )[0]
    .get();
    assert_eq!(no_mu_f32, 256);
    assert_eq!(no_mu_f16, 512);

    // (b) 128 MiB L2: dense 4B-width selects 1024 and 27B-width selects 512.
    let dense_4b_sm120 = PrefillActivationProfile {
        arena_bytes_per_token: 88_064,
        largest_slot_bytes_per_token: 9_728 * 4,
        moe: None,
    };
    let dense_27b_sm120 = PrefillActivationProfile {
        arena_bytes_per_token: 160_000,
        largest_slot_bytes_per_token: 17_408 * 4,
        moe: None,
    };
    assert_eq!(
        apply_llc_cap(
            &candidates_8192,
            Some(SM_120_LLC_BYTES),
            dense_4b_sm120,
            nz(1),
            true,
        )[0]
        .get(),
        1024
    );
    assert_eq!(
        apply_llc_cap(
            &candidates_8192,
            Some(SM_120_LLC_BYTES),
            dense_27b_sm120,
            nz(1),
            true,
        )[0]
        .get(),
        512
    );

    // (c) High-expert routed MoE rounds m_floor to the next power of two: 512/10 -> 2048, 256/8 -> 1024.
    let moe_512 = PrefillActivationProfile {
        arena_bytes_per_token: 2 << 20,
        largest_slot_bytes_per_token: 112_640,
        moe: Some(MoeSparsity {
            experts: 512,
            routed_rows_per_token: 10,
        }),
    };
    let moe_256 = PrefillActivationProfile {
        arena_bytes_per_token: 512 << 10,
        largest_slot_bytes_per_token: 131_072,
        moe: Some(MoeSparsity {
            experts: 256,
            routed_rows_per_token: 8,
        }),
    };
    let moe_8 = PrefillActivationProfile {
        arena_bytes_per_token: 88_064,
        largest_slot_bytes_per_token: 38_912,
        moe: Some(MoeSparsity {
            experts: 8,
            routed_rows_per_token: 2,
        }),
    };
    assert_eq!(
        apply_llc_cap(
            &candidates_8192,
            Some(SM_120_LLC_BYTES),
            moe_512,
            nz(1),
            true,
        )[0]
        .get(),
        2048
    );
    assert_eq!(
        apply_llc_cap(
            &candidates_8192,
            Some(SM_120_LLC_BYTES),
            moe_256,
            nz(1),
            true,
        )[0]
        .get(),
        1024
    );
    assert_eq!(
        apply_llc_cap(&candidates_8192, Some(SM_120_LLC_BYTES), moe_8, nz(1), true,)[0].get(),
        1024,
        "low-expert MoE remains LLC-bound"
    );

    // (d) Unknown LLC leaves candidates verbatim; tiny LLC keeps the smallest candidate; rows scales total_tokens.
    assert_eq!(
        apply_llc_cap(&candidates_8192, None, dense_4b_f32, nz(1), true),
        candidates_8192.as_slice()
    );
    assert_eq!(
        apply_llc_cap(&[nz(2048), nz(1024)], Some(1024), dense_4b_f32, nz(1), true),
        &[nz(1024)]
    );
    assert_eq!(
        apply_llc_cap(
            &candidates_2048,
            Some(STRIX_HALO_LLC_BYTES),
            dense_27b_f32,
            nz(4),
            true,
        )[0]
        .get(),
        64
    );
}

/// End-to-end `fit_prefill_chunk` over real compiled dense 4B-width (`hidden=2560, inter=9728`)
/// and 27B-width (`hidden=5120, inter=17408`) layers:
/// (a) Strix Halo Vulkan (32 MiB LLC, `F32` intermediates) selects `512` for 4B-width and `256`
///     for 27B-width (single-slot guard), and has strictly larger per-token activation bytes than
///     ROCm (`F16` narrowed contraction inputs).
/// (b) `sm_120` (128 MiB L2, 96 GiB VRAM) selects `1024` for 4B-width at `ISL=8192`.
/// (c) `PrefillChunkPolicy::Explicit` over multi-element candidate ladders (`&candidates_2048` /
///     `&candidates_8192`) bypasses the LLC cap on both 32 MiB and 128 MiB targets.
/// (d) Unknown `llc_bytes: None` (`Calibrated::Portable`) keeps the whole `8192` chunk unchanged.
///
/// Mutations, each red: make `PrefillChunkPolicy::is_auto` return `true` unconditionally -> (c)
/// fails on multi-element ladders; drop single-slot guard -> 27B-width on Strix Halo returns `512`;
/// drop matrix-unit dense floor -> 4B-width on Strix Halo drops to `256`; treat `None` LLC as a
/// cap -> (d) fails.
#[test]
fn fit_prefill_chunk_caps_auto_by_llc_and_preserves_explicit_and_unknown_llc() {
    let handle = dense_4b_layer();
    let handle_27b = dense_27b_layer();
    let big_vram = 96u64 << 30;
    let capacity = nz(8192);
    let options = DriverOptions {
        trace: crate::driver::serving_trace_limits(capacity),
        ..DriverOptions::generation(capacity, nz(2048))
    };
    const PROMPTS_2048: &[usize] = &[2048];
    const PROMPTS_8192: &[usize] = &[8192];
    let shapes_of = |prompts: &'static [usize]| ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &[NonZeroUsize::MIN],
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Prompts(prompts),
        windows: &[],
        adapters: &[],
        chain: None,
    };
    let granule = handle.config().prefill_granule;
    let candidates_2048 = chunk_candidates(nz(2048), granule);
    let candidates_8192 = chunk_candidates(nz(8192), granule);

    let vulkan_caps = DeviceCaps {
        memory_budget_bytes: Some(big_vram),
        ..poot_test_util::device_caps::vulkan_rdna3_igpu()
    };
    let vulkan_f32_caps = DeviceCaps {
        two_byte_floats: poot_target::TwoByteFloats::NONE,
        ..vulkan_caps
    };
    let rocm_caps = DeviceCaps {
        memory_budget_bytes: Some(big_vram),
        ..poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()))
    };
    let sm120_caps = DeviceCaps {
        memory_budget_bytes: Some(big_vram),
        max_buffer_bytes: big_vram,
        ..poot_test_util::device_caps::ptx_sm120()
    };
    let portable_caps = DeviceCaps {
        memory_budget_bytes: Some(big_vram),
        max_buffer_bytes: big_vram,
        perf_calibration: Calibrated::Portable,
        ..DeviceCaps::ptx_default()
    };

    // Measure Vulkan F32 vs ROCm F16-narrowed per-token activation bytes directly on the same model.
    let measure_profile = |model: &Arc<ModelHandle>, backend: Backend, caps: DeviceCaps| {
        let targets = TargetSet::single(DeviceId(0), Target::Gpu { backend, caps });
        let planner = Planner::new(
            Arc::clone(model),
            &targets,
            Placement::Single,
            DeviceOptions::none_for(&targets),
        )
        .unwrap();
        let probe = probe_tokens(nz(2048), granule);
        let (probe_opts, prompt, row, head) =
            probe_plan_inputs(&options, &shapes_of(PROMPTS_2048), probe);
        let ps = probe_shapes(AdmittedKvLayout::Contiguous, &prompt, &row, &head);
        let (_, programs) = planner
            .plan_workload_keeping(probe_opts, Some((&ps, &[])), None)
            .unwrap();
        extract_profile(&programs).unwrap()
    };
    let vulkan_profile = measure_profile(&handle, Backend::SpirvVulkan, vulkan_caps);
    let vulkan_f32_profile = measure_profile(&handle, Backend::SpirvVulkan, vulkan_f32_caps);
    let rocm_profile = measure_profile(&handle, Backend::AmdGcn(AmdArch::gfx1151()), rocm_caps);
    assert_eq!(vulkan_profile.moe, None);
    assert_eq!(rocm_profile.moe, None);
    assert_eq!(
        vulkan_profile.arena_bytes_per_token, rocm_profile.arena_bytes_per_token,
        "Vulkan F16-narrowed ({}) must match ROCm F16-narrowed ({})",
        vulkan_profile.arena_bytes_per_token, rocm_profile.arena_bytes_per_token
    );
    assert!(
        vulkan_f32_profile.arena_bytes_per_token > rocm_profile.arena_bytes_per_token,
        "F32-only SPIR-V ({}) must exceed ROCm F16-narrowed ({})",
        vulkan_f32_profile.arena_bytes_per_token,
        rocm_profile.arena_bytes_per_token
    );

    // (a) Strix Halo 32 MiB LLC without two-byte float storage (F32): 4B-width selects 512, 27B-width steps down to 256.
    let vulkan_f32_targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: vulkan_f32_caps,
        },
    );
    let vulkan_targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: vulkan_caps,
        },
    );
    let vulkan_auto = fit_prefill_chunk(
        &handle,
        &vulkan_f32_targets,
        DeviceOptions::none_for(&vulkan_f32_targets),
        || observe_target(&vulkan_f32_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_2048),
        PrefillChunkPolicy::Auto(&candidates_2048),
    )
    .unwrap();
    assert_eq!(
        vulkan_auto.chunk.get(),
        512,
        "Strix Halo 4B F32 auto chunk must equal 512 (profile={vulkan_f32_profile:?})"
    );

    let vulkan_27b_auto = fit_prefill_chunk(
        &handle_27b,
        &vulkan_f32_targets,
        DeviceOptions::none_for(&vulkan_f32_targets),
        || observe_target(&vulkan_f32_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_2048),
        PrefillChunkPolicy::Auto(&candidates_2048),
    )
    .unwrap();
    assert_eq!(
        vulkan_27b_auto.chunk.get(),
        256,
        "Strix Halo 27B F32 auto chunk must step down to 256 via single-slot guard"
    );

    // (b) RTX PRO 6000 sm_120 (128 MiB L2, 96 GiB VRAM): Auto at ISL=8192 selects 1024.
    let sm120_targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: sm120_caps,
        },
    );
    let sm120_auto = fit_prefill_chunk(
        &handle,
        &sm120_targets,
        DeviceOptions::none_for(&sm120_targets),
        || observe_target(&sm120_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_8192),
        PrefillChunkPolicy::Auto(&candidates_8192),
    )
    .unwrap();
    assert_eq!(
        sm120_auto.chunk.get(),
        1024,
        "sm_120 128 MiB L2 4B auto chunk must equal 1024"
    );

    // (c) Explicit override over multi-element candidate ladders bypasses the LLC cap on both targets.
    let vulkan_explicit_ladder = fit_prefill_chunk(
        &handle,
        &vulkan_targets,
        DeviceOptions::none_for(&vulkan_targets),
        || observe_target(&vulkan_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_2048),
        PrefillChunkPolicy::Explicit(&candidates_2048),
    )
    .unwrap();
    assert_eq!(vulkan_explicit_ladder.chunk.get(), 2048);

    let sm120_explicit_ladder = fit_prefill_chunk(
        &handle,
        &sm120_targets,
        DeviceOptions::none_for(&sm120_targets),
        || observe_target(&sm120_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_8192),
        PrefillChunkPolicy::Explicit(&candidates_8192),
    )
    .unwrap();
    assert_eq!(sm120_explicit_ladder.chunk.get(), 8192);

    let explicit_single = [nz(2048)];
    let vulkan_explicit_single = fit_prefill_chunk(
        &handle,
        &vulkan_targets,
        DeviceOptions::none_for(&vulkan_targets),
        || observe_target(&vulkan_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_2048),
        PrefillChunkPolicy::Explicit(&explicit_single),
    )
    .unwrap();
    assert_eq!(vulkan_explicit_single.chunk.get(), 2048);

    // (d) Unknown LLC (`Calibrated::Portable`, `llc_bytes: None`): Auto leaves 8192 unchanged.
    let portable_targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: portable_caps,
        },
    );
    let portable_auto = fit_prefill_chunk(
        &handle,
        &portable_targets,
        DeviceOptions::none_for(&portable_targets),
        || observe_target(&portable_targets, big_vram),
        &options,
        &shapes_of(PROMPTS_8192),
        PrefillChunkPolicy::Auto(&candidates_8192),
    )
    .unwrap();
    assert_eq!(portable_auto.chunk.get(), 8192);
}

/// `extract_profile` filters strictly to `ModelRole::Target` (ignoring smaller `ModelRole::Draft`
/// entries even if a draft entry has a wider step shape), and `probe_plan_inputs` forces
/// `DraftPolicy::Off` so probing compiles only the target model.
/// Mutation: drop `key.role == ModelRole::Target` from `extract_profile`; the wider synthetic
/// `ModelRole::Draft` entry wins `max_by_key` and returns the tiny draft profile.
#[test]
fn extract_profile_ignores_draft_model_entries_and_probe_disables_draft() {
    let target_handle = dense_4b_layer();
    let draft_handle = dense_tiny_layer();
    let caps = DeviceCaps {
        memory_budget_bytes: Some(96u64 << 30),
        ..poot_test_util::device_caps::vulkan_rdna3_igpu()
    };
    let targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps,
        },
    );
    let planner = Planner::new(
        Arc::clone(&target_handle),
        &targets,
        Placement::Single,
        DeviceOptions::none_for(&targets),
    )
    .unwrap();
    let capacity = nz(512);
    let probe = nz(128);
    let prompt = [probe.get()];
    let row = [NonZeroUsize::MIN];
    let head = [EntrySuffix::GREEDY];
    let shapes = probe_shapes(AdmittedKvLayout::Contiguous, &prompt, &row, &head);

    let target_only_options = DriverOptions {
        trace: crate::driver::serving_trace_limits(capacity),
        ..DriverOptions::generation(capacity, probe)
    };
    let (_, target_only_programs) = planner
        .plan_workload_keeping(target_only_options.clone(), Some((&shapes, &[])), None)
        .unwrap();
    let target_profile = extract_profile(&target_only_programs).unwrap();

    let draft_options = DriverOptions {
        draft: DraftPolicy::DraftModel {
            handle: Arc::clone(&draft_handle),
            k: nz(2),
        },
        ..target_only_options
    };
    let (_, mut combined_programs) = planner
        .plan_workload_keeping(draft_options.clone(), Some((&shapes, &[])), None)
        .unwrap();
    let (draft_key, draft_program) = combined_programs
        .programs
        .iter()
        .find(|(key, _)| key.role == ModelRole::Draft && key.program == ProgramRole::Step)
        .map(|(&key, prog)| (key, Arc::clone(prog)))
        .expect("DraftPolicy::DraftModel plans ModelRole::Draft step entries");
    let draft_profile = profile_of_program(&draft_program, probe.get()).unwrap();
    assert!(
        draft_profile.arena_bytes_per_token < target_profile.arena_bytes_per_token,
        "tiny draft ({draft_profile:?}) must be smaller than target ({target_profile:?})"
    );

    // Insert a wider Draft entry (256 > 128) so dropping `key.role == ModelRole::Target`
    // deterministically selects the draft program instead of the target program.
    let mut wider_draft_key = draft_key;
    wider_draft_key.shape.tokens = nz(256);
    combined_programs
        .programs
        .insert(wider_draft_key, draft_program);

    assert_eq!(extract_profile(&combined_programs), Some(target_profile));

    // `probe_plan_inputs` forces `DraftPolicy::Off`, compiling no Draft programs.
    let (probe_opts, probe_prompt, probe_row, probe_head) =
        probe_plan_inputs(&draft_options, &shapes, probe);
    assert!(matches!(probe_opts.draft, DraftPolicy::Off));
    let ps = probe_shapes(
        AdmittedKvLayout::Contiguous,
        &probe_prompt,
        &probe_row,
        &probe_head,
    );
    let (_, probe_programs) = planner
        .plan_workload_keeping(probe_opts, Some((&ps, &[])), None)
        .unwrap();
    assert!(
        probe_programs
            .programs
            .keys()
            .all(|key| key.role == ModelRole::Target),
        "probe must not compile non-Target entries"
    );
}

/// When caller `shapes.rows` has `rows > 1` under a tight `trace.max_tokens` budget (e.g.
/// `rows = [4]`, `trace.max_tokens = 256`, `candidates = [256, 128, 64]`), `fit_prefill_chunk`
/// probes at `rows = [1]` without hitting `TraceBudgetExceeded`, then applies the LLC cap scaled
/// by `max_rows = 4` to select `64` (`4 * 64 = 256`).
/// Mutation: copy `shapes.rows[0]` instead of `NonZeroUsize::MIN` in `probe_plan_inputs`; probing
/// at `rows = 4, probe = 128` traces `512 > 256` tokens and fails with `TraceBudgetExceeded`.
#[test]
fn fit_prefill_chunk_probes_at_single_row_under_tight_multi_row_trace_budget() {
    let handle = dense_27b_layer();
    let big_vram = 96u64 << 30;
    let capacity = nz(256);
    let mut options = DriverOptions {
        trace: crate::driver::serving_trace_limits(capacity),
        ..DriverOptions::generation(capacity, nz(256))
    };
    options.trace.max_tokens = nz(256);

    let rows = [nz(4)];
    let prompts = [256usize];
    let heads = [EntrySuffix::GREEDY];
    let shapes = ServingShapes {
        layout: AdmittedKvLayout::Paged(crate::driver::PoolShape {
            blocks: nz(64),
            max_seqs: nz(4),
        }),
        rows: &rows,
        heads: &heads,
        warm: Warm::Prompts(&prompts),
        windows: &[],
        adapters: &[],
        chain: None,
    };
    let candidates = [nz(256), nz(128), nz(64)];
    let vulkan_caps = DeviceCaps {
        memory_budget_bytes: Some(big_vram),
        ..poot_test_util::device_caps::vulkan_rdna3_igpu()
    };
    let vulkan_targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: vulkan_caps,
        },
    );
    let fitted = fit_prefill_chunk(
        &handle,
        &vulkan_targets,
        DeviceOptions::none_for(&vulkan_targets),
        || observe_target(&vulkan_targets, big_vram),
        &options,
        &shapes,
        PrefillChunkPolicy::Auto(&candidates),
    )
    .expect("single-row probe must not exceed multi-row trace.max_tokens");
    assert_eq!(fitted.chunk.get(), 64);
}

/// `extract_profile` detects routed MoE expert sparsity directly from compiled graph ops
/// (`IndexedMatMul` / `PackedContraction(Indexed)` / `ExpertGroup`) with zero model-name checks.
/// Mutation: skip `IndexedMatMul` in `profile_of_program` -> `profile.moe` becomes `None`.
#[test]
fn extract_profile_detects_routed_moe_sparsity_from_compiled_graph() {
    let handle = mixtral_handle();
    let targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: poot_test_util::device_caps::ptx_sm120(),
        },
    );
    let planner = Planner::new(
        Arc::clone(&handle),
        &targets,
        Placement::Single,
        DeviceOptions::none_for(&targets),
    )
    .unwrap();
    let prompt = [4usize];
    let shapes = ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &[NonZeroUsize::MIN],
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Prompts(&prompt),
        windows: &[],
        adapters: &[],
        chain: None,
    };
    let (_, programs) = planner
        .plan_workload_keeping(mixtral_options(8, 32), Some((&shapes, &[])), None)
        .unwrap();
    let profile = extract_profile(&programs).unwrap();
    let moe = profile
        .moe
        .expect("Mixtral must report routed MoE sparsity");
    assert!(
        moe.experts >= 4,
        "expected >= 4 routed experts, got {moe:?}"
    );
    assert!(
        moe.routed_rows_per_token >= 2,
        "expected top_k >= 2 routed rows/token, got {moe:?}"
    );
}
