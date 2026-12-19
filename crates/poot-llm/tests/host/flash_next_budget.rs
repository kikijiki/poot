//! POOT-1327: what Qwen3.8-Flash-Next UD-Q2_K_XL (arch `qwen4exp`, 78.87 GB over three shards) allocates on an
//! RTX PRO 6000 Blackwell (96 GB), planned without a GPU and without a tensor byte.
//!
//! The checkpoint is the real tensor directory and metadata as three sparse shard files
//! ([`poot_models::test_support::flash_next`]); the model is the registry's, loaded through
//! `ModelHandle::load`; the plan is the production `prepare` over a recording PTX device
//! ([`Planner`]), so the allocations are the ones the engine would make. Run with `--nocapture` for the
//! report: per-role totals and the biggest allocations at each context.
//!
//! Mutation (`the_budget_refuses_flash_next_before_any_allocation`): make `Footprint::largest` return the
//! smallest allocations first; the first-named allocation is no longer the per-layer embedding table.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_graph_plan::{Target, multi_device::topology::DeviceId, staged::TargetSet};
use poot_llm::driver::capacity::{
    AdmitError, Budget, CapacityRefusal, DeviceObservation, Footprint, Ledger, Observation,
    Planner, PrefillChunkPolicy, SUPPORT_RESERVE_BYTES, chunk_candidates, fit_prefill_chunk,
};
use poot_llm::driver::placement::Placement;
use poot_llm::driver::{
    AdmittedKvLayout, DriverOptions, EntrySuffix, LoadOptions, ModelHandle, PreparedSetLimits,
    ServingShapes, Warm,
};
use poot_models::registry::Registry;
use poot_models::test_support::flash_next::SparseSet;
use poot_runtime_common::BufferRole;
use poot_target::{Backend, DeviceCaps};

const GIB: f64 = (1u64 << 30) as f64;

/// `nvidia-smi`'s total of an RTX PRO 6000 Blackwell Server Edition (97,887 MiB). The pod's `cuMemGetInfo`
/// is the truth; this is the figure the card quotes as "96 GB".
const RTX_PRO_6000_BYTES: u64 = 97_887 << 20;

/// The PTX target of that card: the default Ampere-class descriptor with the card's memory. The tile and
/// arena choices of the plan do not read the tensor-core generation, the footprint does not depend on it.
fn rtx_pro_6000() -> TargetSet {
    let caps = DeviceCaps {
        max_buffer_bytes: RTX_PRO_6000_BYTES,
        memory_budget_bytes: Some(RTX_PRO_6000_BYTES),
        ..DeviceCaps::ptx_default()
    };
    TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::Nvptx,
            caps,
        },
    )
}

fn handle() -> (Arc<ModelHandle>, SparseSet) {
    let set = SparseSet::create();
    let registry = Registry::builtin().unwrap();
    let handle = ModelHandle::load(&set.paths[0], &registry, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("{e}"));
    (Arc::new(handle), set)
}

/// What the benchmark runner prepares for one cell: capacity `isl + osl`, one row, the prompt's own pieces warmed.
fn cell(isl: usize, osl: usize, chunk: usize) -> (DriverOptions, [usize; 1]) {
    let capacity = NonZeroUsize::new(isl + osl).unwrap();
    let options = DriverOptions {
        trace: poot_llm::driver::serving_trace_limits(capacity),
        prepared: PreparedSetLimits {
            max_entries: NonZeroUsize::new(64).unwrap(),
            max_retained_bytes: NonZeroU64::new(8 << 30).unwrap(),
        },
        ..DriverOptions::generation(capacity, NonZeroUsize::new(chunk).unwrap())
    };
    (options, [isl])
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

fn plan(handle: &Arc<ModelHandle>, isl: usize, osl: usize, chunk: usize) -> Footprint {
    let (options, prompts) = cell(isl, osl, chunk);
    Planner::new(
        Arc::clone(handle),
        &rtx_pro_6000(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&rtx_pro_6000()),
    )
    .unwrap()
    .plan(options, &shapes(&prompts), &[])
    .unwrap_or_else(|e| panic!("{e}"))
    .footprint
}

/// An idle card with `free` bytes free, as the runtime reports it.
fn observe(free: u64) -> Observation {
    Observation {
        devices: vec![DeviceObservation {
            device: DeviceId(0),
            target: rtx_pro_6000().devices()[0].1,
            pci_address: poot_target::Queried::Unknown,
            free_bytes: Some(free),
            held_bytes: 0,
        }],
        host: None,
    }
}

fn report(label: &str, footprint: &Footprint) {
    let device = DeviceId(0);
    let total = footprint.device_bytes(device).unwrap();
    eprintln!(
        "== {label}: {:.2} GiB planned of {:.2} GiB",
        total as f64 / GIB,
        RTX_PRO_6000_BYTES as f64 / GIB
    );
    for (role, bytes) in footprint.role_bytes(device).unwrap() {
        eprintln!("   {role:?}: {:.2} GiB", bytes as f64 / GIB);
    }
    for owner in footprint.largest(device, 12) {
        eprintln!("   {}", owner.describe());
    }
}

/// The per-allocation report at the contexts the card names, and what dominates it.
#[test]
fn flash_next_q2_footprint_on_a_96_gb_card() {
    let (handle, _set) = handle();
    let cases = [
        ("isl 128, osl 128", 128, 128, 128),
        ("isl 1024, osl 256", 1024, 256, 1024),
        ("isl 8192, osl 256", 8192, 256, 8192),
    ];
    let mut weights = Vec::new();
    for (label, isl, osl, chunk) in cases {
        let footprint = plan(&handle, isl, osl, chunk);
        report(label, &footprint);
        let roles = footprint.role_bytes(DeviceId(0)).unwrap();
        weights.push(
            roles
                .iter()
                .find(|(role, _)| *role == BufferRole::Weight)
                .map(|&(_, bytes)| bytes)
                .unwrap(),
        );
    }
    assert!(
        weights.windows(2).all(|pair| pair[0] == pair[1]),
        "the weights do not depend on the context: {weights:?}"
    );
    // POOT-1423: the per-layer table (26.82 GiB) and the vocabulary table (0.41 GiB) are hosted, so the device
    // holds 73.44 - 27.23 GiB of weights (the engine's own counter reads the mapped bytes as `Hosted`).
    let weight = weights[0] as f64 / GIB;
    assert!(
        (46.0..46.5).contains(&weight),
        "the device weights exclude both hosted tables: {weight:.2} GiB"
    );
}

/// A Vulkan target with the memory of a 128 GiB unified-memory machine (the Strix Halo box): the device limits
/// are the preset's (a 32-bit-offset backend with the raw `maxBufferSize`), the memory budget is not the point.
fn vulkan_128_gib() -> TargetSet {
    let caps = DeviceCaps {
        memory_budget_bytes: Some(128 << 30),
        ..poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan)
    };
    TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps,
        },
    )
}

/// POOT-1423 SC-002: the per-layer table is a 7,200,034,561-word (26.82 GiB) packed source, past the 32-bit
/// word offsets the Vulkan kernels address (without hosting, planning Flash-Next on roomy wgpu/Vulkan fails
/// with `PackedSourceAddressing` naming it). Because the table is hosted, it is never a device source: the whole
/// model plans, and the device weights are the 46.21 GiB of everything else.
///
/// Mutation: skip the hosting pass on wgpu (`hosted::apply` in `compile_staged`); the plan is refused with
/// `PackedSourceAddressing` on `w.l1.ple.table` again and the `unwrap_or_else` goes red.
#[test]
fn flash_next_plans_on_vulkan_with_its_gather_tables_hosted() {
    let (handle, _set) = handle();
    let (options, prompts) = cell(128, 128, 128);
    let footprint = Planner::new(
        Arc::clone(&handle),
        &vulkan_128_gib(),
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&vulkan_128_gib()),
    )
    .unwrap()
    .plan(options, &shapes(&prompts), &[])
    .unwrap_or_else(|e| panic!("Flash-Next must plan on Vulkan: {e}"))
    .footprint;
    let roles = footprint.role_bytes(DeviceId(0)).unwrap();
    let weight = roles
        .iter()
        .find(|(role, _)| *role == BufferRole::Weight)
        .map(|&(_, bytes)| bytes as f64 / GIB)
        .unwrap();
    assert!(
        (46.0..46.5).contains(&weight),
        "the device weights exclude both hosted tables: {weight:.2} GiB"
    );
}

/// SC-001: the budget refuses before any allocation, typed, naming the biggest allocation and the shortfall.
/// A card that holds the plan admits it; one byte under refuses naming the biggest allocation, which is no
/// longer the per-layer embedding table (POOT-1423 hosts it: it is never a device allocation).
#[test]
fn the_budget_refuses_flash_next_before_any_allocation() {
    let (handle, _set) = handle();
    let footprint = plan(&handle, 1024, 256, 1024);
    let device = DeviceId(0);
    let need = footprint.device_bytes(device).unwrap();
    let budget = |free: u64| Budget::observed(&observe(free), SUPPORT_RESERVE_BYTES);
    let fits = budget(need + SUPPORT_RESERVE_BYTES);
    assert_eq!(fits.admit(&footprint, &Ledger::default()), Ok(()));

    let short = budget(need + SUPPORT_RESERVE_BYTES - 1);
    let Err(CapacityRefusal::OverBudget {
        required,
        available,
        largest,
        ..
    }) = short.admit(&footprint, &Ledger::default())
    else {
        panic!("one byte short must be refused over budget");
    };
    assert_eq!((required, available), (need, need - 1));
    assert!(
        largest
            .iter()
            .all(|owner| !owner.id.starts_with("w.l1.ple.table")),
        "the per-layer embedding table (GGUF `per_layer_token_embd.weight`) is hosted, so no allocation names it: {:?}",
        largest
            .iter()
            .map(|owner| owner.describe())
            .collect::<Vec<_>>()
    );
}

/// The decode-curve cell's longest context (isl 8192, osl 256) planned at each prefill chunk size: the arena
/// is set by the chunk, not by the prompt, and the largest chunk that fits the card is the one a budgeted
/// prefill would pick. Run with `--nocapture` for the table.
/// Mutation: plan every case at the whole-prompt chunk; the arena stops shrinking and the first assertion
/// fails.
#[test]
fn the_prefill_arena_is_set_by_the_chunk_not_the_prompt() {
    let (handle, _set) = handle();
    let device = DeviceId(0);
    let mut rows = Vec::new();
    for chunk in [8192usize, 4096, 2048, 1024, 512, 256, 128] {
        let footprint = plan(&handle, 8192, 256, chunk);
        let roles = footprint.role_bytes(device).unwrap();
        let of = |wanted| {
            roles
                .iter()
                .find(|(role, _)| *role == wanted)
                .map_or(0, |&(_, bytes)| bytes)
        };
        let total = footprint.device_bytes(device).unwrap();
        eprintln!(
            "chunk {chunk:>5}: weights {:.2} GiB, state {:.2} GiB, activations {:.2} GiB, total {:.2} GiB ({})",
            of(BufferRole::Weight) as f64 / GIB,
            of(BufferRole::State) as f64 / GIB,
            of(BufferRole::Activation) as f64 / GIB,
            total as f64 / GIB,
            if total + SUPPORT_RESERVE_BYTES <= RTX_PRO_6000_BYTES {
                "fits"
            } else {
                "over the card"
            }
        );
        rows.push((chunk, of(BufferRole::Activation), total));
    }
    assert!(
        rows.windows(2).all(|pair| pair[0].1 > pair[1].1),
        "a smaller chunk plans a smaller arena: {rows:?}"
    );
    assert!(
        rows.iter()
            .any(|&(_, _, total)| total + SUPPORT_RESERVE_BYTES <= RTX_PRO_6000_BYTES),
        "some chunk fits the card: {rows:?}"
    );
    // POOT-1433: the stages of the prefill share one arena and each stage's slots are sized to the values
    // that need them, so the whole 8192-token prompt is a chunk the card holds (18.63 GiB of activations;
    // 74.40 GiB when every stage kept an arena of its own).
    assert!(
        rows[0].1 < 20 << 30 && rows[0].2 + SUPPORT_RESERVE_BYTES <= RTX_PRO_6000_BYTES,
        "the whole-prompt chunk fits the card: {rows:?}"
    );
}

/// The chunk the benchmark runner runs a cell with on the 96 GB card, through the production choice
/// (`fit_prefill_chunk`): isl 8192 fits whole, since the prefill's stages share one activation arena
/// (POOT-1433: 65.21 GiB planned of 95.59, 4096 and 83.89 GiB at 2048 before); isl 1024 fits whole and keeps
/// its whole-prompt chunk; a card without room for the chunk is the typed refusal.
/// Mutation: make `fit_prefill_chunk` fit over `&candidates[1..]`; the first assertion reports chunk 4096.
#[test]
fn the_decode_curve_cell_runs_at_the_largest_chunk_that_fits_the_card() {
    let (handle, _set) = handle();
    let targets = rtx_pro_6000();
    let granule = handle.config().prefill_granule;
    let fit = |isl: usize, free: u64, candidates: &[NonZeroUsize]| {
        let (options, prompts) = cell(isl, 256, isl);
        fit_prefill_chunk(
            &handle,
            &targets,
            poot_graph_plan::DeviceOptions::none_for(&targets),
            || observe(free),
            &options,
            &shapes(&prompts),
            PrefillChunkPolicy::Auto(candidates),
        )
    };
    let desired = |isl: usize| chunk_candidates(NonZeroUsize::new(isl).unwrap(), granule);

    let fitted = fit(8192, RTX_PRO_6000_BYTES, &desired(8192)).unwrap_or_else(|e| panic!("{e}"));
    let total = fitted
        .footprint
        .as_ref()
        .unwrap()
        .device_bytes(DeviceId(0))
        .unwrap();
    eprintln!(
        "isl 8192 on the 96 GB card: chunk {} ({:.2} GiB planned of {:.2} GiB)",
        fitted.chunk,
        total as f64 / GIB,
        RTX_PRO_6000_BYTES as f64 / GIB
    );
    assert_eq!(
        fitted.chunk.get(),
        8192,
        "the whole prompt fits since the stages of the prefill share one activation arena (POOT-1433)"
    );

    let whole = fit(1024, RTX_PRO_6000_BYTES, &desired(1024)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        whole.chunk.get(),
        1024,
        "a cell that fits whole is unchanged"
    );

    let no_room = 40 << 30;
    let candidates = &desired(8192)[..2];
    let Err(AdmitError::NoChunkFits {
        chunk,
        refusal: CapacityRefusal::OverBudget { largest, .. },
    }) = fit(8192, no_room, candidates)
    else {
        panic!("a card without room for the weights must be refused over budget");
    };
    assert_eq!(chunk.get(), 4096, "the smallest candidate tried");
    assert!(
        largest
            .iter()
            .all(|owner| !owner.id.starts_with("w.l1.ple.table")),
        "{}",
        largest[0].describe()
    );
}

/// POOT-1347: the correctness scorer's window (two heads, capacity 2112, 2048 desired) on the 96 GB card. Its
/// turns extend the prepared set to every admitted piece of both heads (`ServingShapes::turn`), which plans
/// 67.23 GiB at the whole window chunk 2048 (85.87 GiB at chunk 1024 before the stages shared one activation
/// arena, POOT-1433; 106.85 GiB before POOT-1423 hosted the two gather tables): fitted for the turn set the chunk is the largest whose whole set fits the card, and a card too small for
/// the set is the typed refusal.
/// Mutation: give `ServingShapes::turn` `Warm::Prompts(&[])`; the fit stops counting the turn pieces and
/// the first assertion fails.
#[test]
fn the_score_window_chunk_is_fitted_to_the_turn_set() {
    let (handle, _set) = handle();
    let targets = rtx_pro_6000();
    let scored = poot_llm::Sampler::greedy().with_logprobs(20);
    let heads = [EntrySuffix::serving(&scored), EntrySuffix::GREEDY];
    let capacity = NonZeroUsize::new(2112).unwrap();
    let wanted = NonZeroUsize::new(2048).unwrap();
    let options = DriverOptions {
        trace: poot_llm::driver::serving_trace_limits(capacity),
        ..cell(2048, 64, 2048).0
    };
    let candidates = chunk_candidates(wanted, handle.config().prefill_granule);
    let fit = |free: u64, candidates: &[NonZeroUsize]| {
        fit_prefill_chunk(
            &handle,
            &targets,
            poot_graph_plan::DeviceOptions::none_for(&targets),
            || observe(free),
            &options,
            &ServingShapes::turn(AdmittedKvLayout::Contiguous, &heads),
            PrefillChunkPolicy::Auto(candidates),
        )
    };

    let fitted = fit(RTX_PRO_6000_BYTES, &candidates).unwrap_or_else(|e| panic!("{e}"));
    let planned = fitted
        .footprint
        .as_ref()
        .unwrap()
        .device_bytes(DeviceId(0))
        .unwrap();
    eprintln!(
        "score window turn set: chunk {} ({:.2} GiB planned of {:.2} GiB)",
        fitted.chunk,
        planned as f64 / GIB,
        RTX_PRO_6000_BYTES as f64 / GIB
    );
    assert_eq!(
        fitted.chunk.get(),
        2048,
        "the whole turn set (67.23 GiB) fits the card at the whole window since the stages share one arena"
    );
    assert!(
        planned + SUPPORT_RESERVE_BYTES <= RTX_PRO_6000_BYTES,
        "the fitted turn set fits the card: {planned}"
    );

    let Err(AdmitError::NoChunkFits {
        refusal:
            CapacityRefusal::OverBudget {
                required,
                available,
                ..
            },
        ..
    }) = fit(40 << 30, &candidates[..2])
    else {
        panic!("a card without room for the weights must be refused over budget");
    };
    assert!(
        required > available,
        "the shortfall is named: {required} vs {available}"
    );
}

/// On a calibrated RTX PRO 6000 Blackwell (`Calibrated::SM_120`, 128 MiB L2, 96 GiB VRAM),
/// `Flash-Next` (`512` routed experts, `top_k = 10`) caps `Auto` at `ISL = 8192` to `2048`
/// (`ceil(32 * 512 / 10) = 1639` rounded up to `2048` = `40` rows/expert, avoiding both the 18+ GiB
/// whole-prompt L2 blowout at `8192` and expert starvation below `32` rows/expert), while
/// `PrefillChunkPolicy::Explicit` over the same multi-element candidate ladder bypasses the LLC cap
/// and selects `8192`.
/// Mutations, each red: drop routed MoE sparsity from `apply_llc_cap` -> `Auto` collapses below
/// `2048`; make `PrefillChunkPolicy::is_auto` return `true` unconditionally -> `Explicit(&candidates)`
/// drops from `8192` to `2048`.
#[test]
fn flash_next_auto_chunk_retains_moe_row_fill_on_sm120_l2() {
    let (handle, _set) = handle();
    let caps = DeviceCaps {
        max_buffer_bytes: RTX_PRO_6000_BYTES,
        memory_budget_bytes: Some(RTX_PRO_6000_BYTES),
        ..poot_test_util::device_caps::ptx_sm120()
    };
    let targets = TargetSet::single(
        DeviceId(0),
        Target::Gpu {
            backend: Backend::Nvptx,
            caps,
        },
    );
    let observe_sm120 = || Observation {
        devices: vec![DeviceObservation {
            device: DeviceId(0),
            target: targets.devices()[0].1,
            pci_address: poot_target::Queried::Unknown,
            free_bytes: Some(RTX_PRO_6000_BYTES),
            held_bytes: 0,
        }],
        host: None,
    };
    let granule = handle.config().prefill_granule;
    let candidates = chunk_candidates(NonZeroUsize::new(8192).unwrap(), granule);
    let (options, prompts) = cell(8192, 256, 8192);
    let fitted = fit_prefill_chunk(
        &handle,
        &targets,
        poot_graph_plan::DeviceOptions::none_for(&targets),
        observe_sm120,
        &options,
        &shapes(&prompts),
        PrefillChunkPolicy::Auto(&candidates),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        fitted.chunk.get(),
        2048,
        "512-expert Flash-Next on sm_120 128 MiB L2 must select 2048"
    );

    let overridden_ladder = fit_prefill_chunk(
        &handle,
        &targets,
        poot_graph_plan::DeviceOptions::none_for(&targets),
        observe_sm120,
        &options,
        &shapes(&prompts),
        PrefillChunkPolicy::Explicit(&candidates),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        overridden_ladder.chunk.get(),
        8192,
        "Explicit policy over a multi-element ladder must bypass the LLC cap"
    );

    let explicit_single = [NonZeroUsize::new(2048).unwrap()];
    let (explicit_options, explicit_prompts) = cell(2048, 256, 2048);
    let overridden_single = fit_prefill_chunk(
        &handle,
        &targets,
        poot_graph_plan::DeviceOptions::none_for(&targets),
        observe_sm120,
        &explicit_options,
        &shapes(&explicit_prompts),
        PrefillChunkPolicy::Explicit(&explicit_single),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(overridden_single.chunk.get(), 2048);
}
