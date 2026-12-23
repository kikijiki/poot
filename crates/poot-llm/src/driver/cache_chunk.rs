//! Last-level-cache (LLC / L2) aware default prefill chunk sizing (POOT-1386 Sec 1.4 & M6).
//!
//! When the caller does not pass an explicit `--prefill-chunk` override (`PrefillChunkPolicy::Auto`),
//! sizing a prefill chunk purely by total VRAM lets large-memory GPUs expand to whole-prompt chunks
//! (e.g. `8192` tokens) whose intermediate activation arena spills out of L2 / Infinity Cache into DRAM
//! on every producer-consumer handoff. Conversely, shrinking a high-expert routed MoE model to fit a
//! small LLC starves each routed expert of active rows and drops contractions back to scalar GEMV.
//!
//! This module derives a general, model-neutral default chunk ceiling from three observed facts:
//! 1. The device's last-level cache capacity (`DeviceCaps::llc_bytes`), when known (`None` leaves
//!    chunk selection unchanged).
//! 2. The planned prefill program's actual per-token intermediate activation footprint, measured from
//!    its compiled [`EntryArena`] at a small tiled probe chunk (no model-name or shape hardcoding).
//! 3. Any routed MoE expert sparsity present in the compiled graph (`experts` and `routed_rows / tokens`),
//!    preserving at least [`MOE_TARGET_ROWS_PER_EXPERT`] average active rows per routed expert so grouped
//!    expert contractions keep matrix-unit tiles filled when VRAM permits.

use std::num::NonZeroUsize;

use poot_graph_ir::{Atom, ContractionHead, ContractionRows, OpKind};
use poot_graph_plan::{EntryArena, Target, staged::StagedProgram, staged::TargetSet};
use poot_target::BufferStorage;
use poot_target::calibration::FILL_WORKGROUPS_PER_UNIT;

use super::programs::PlannedPrograms;
use super::{
    AdmittedKvLayout, DraftPolicy, DriverOptions, EntrySuffix, ModelRole, ProgramRole,
    ServingShapes, Warm,
};

/// Smallest probe chunk width used to measure a model's tiled prefill activation storage: wide enough
/// that tiled contractions (not `M = 1` GEMV) run `store_narrowed_activations` so the measured per-token
/// bytes reflect the device's real prefill activation dtype (`F16`/`BF16` vs `F32`).
const PROBE_MIN_TOKENS: usize = 128;

/// Target average active rows per routed expert for high-expert MoE prefill: matches one `32`-row
/// grouped MoE tile height (`PackedRows::Grouped`), keeping sparse routed experts above the GEMV
/// crossover when device memory permits.
const MOE_TARGET_ROWS_PER_EXPERT: usize = 32;

/// Widest matrix-unit fragment tile row height (`128` rows per workgroup tile).
const MAX_FRAGMENT_TILE_ROWS: usize = 128;

/// Dense matrix-unit wave-fill floor (`2 * FILL_WORKGROUPS_PER_UNIT * MAX_FRAGMENT_TILE_ROWS = 512`):
/// keeps matrix-unit CUs saturated with at least two waves of `128`-row workgroups while the largest
/// single intermediate slot still fits in the LLC.
const MATRIX_UNIT_DENSE_FLOOR_TOKENS: usize =
    2 * FILL_WORKGROUPS_PER_UNIT as usize * MAX_FRAGMENT_TILE_ROWS;

/// How [`super::capacity::fit_prefill_chunk`] chooses among candidate prefill chunk sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillChunkPolicy<'a> {
    /// Automatic default selection over `candidates` (largest first): cap the default performance chunk
    /// using the device's last-level cache (`llc_bytes`, when known), the model's planned per-token
    /// activation working set, and any routed MoE expert sparsity, then pick the largest candidate at or
    /// below that cap whose footprint fits device memory.
    Auto(&'a [NonZeroUsize]),
    /// Explicit caller override (`--prefill-chunk` or fixed chunk): honor `candidates` in order, subject
    /// only to device memory fit, never applying the LLC/L2 cap.
    Explicit(&'a [NonZeroUsize]),
}

impl<'a> PrefillChunkPolicy<'a> {
    /// The caller's candidate chunks, largest first.
    pub(crate) fn candidates(self) -> &'a [NonZeroUsize] {
        match self {
            Self::Auto(candidates) | Self::Explicit(candidates) => candidates,
        }
    }

    /// Whether the caller left chunk selection automatic (eligible for the LLC/L2 performance cap).
    pub(crate) fn is_auto(self) -> bool {
        matches!(self, Self::Auto(_))
    }
}

/// Routed mixture-of-experts sparsity observed in the compiled prefill graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeSparsity {
    /// Total routed experts in the sparsest routed layer (`E`).
    pub(crate) experts: usize,
    /// Active routed expert rows per input token (`top_k`).
    pub(crate) routed_rows_per_token: usize,
}

impl MoeSparsity {
    /// Minimum total step tokens needed so each routed expert averages at least `target_rows` active rows.
    pub(crate) fn min_tokens_for_rows(self, target_rows: usize) -> usize {
        if self.routed_rows_per_token == 0 {
            return 0;
        }
        target_rows
            .saturating_mul(self.experts)
            .div_ceil(self.routed_rows_per_token)
    }

    /// Whether `self` is strictly sparser (larger `experts / routed_rows_per_token`) than `other`.
    fn sparser_than(self, other: Self) -> bool {
        (self.experts as u128).saturating_mul(other.routed_rows_per_token as u128)
            > (other.experts as u128).saturating_mul(self.routed_rows_per_token as u128)
    }
}

/// Measured activation and MoE routing properties of one compiled prefill step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillActivationProfile {
    /// Shared intermediate activation arena bytes per input token (`EntryArena` untyped bytes / tokens).
    pub(crate) arena_bytes_per_token: u64,
    /// Largest single shared intermediate activation slot bytes per input token.
    pub(crate) largest_slot_bytes_per_token: u64,
    /// Sparsest routed MoE layer present in the compiled graph, if any.
    pub(crate) moe: Option<MoeSparsity>,
}

/// Last-level cache capacity reported by `targets`, in bytes (`None` if unknown or not a GPU target).
pub(crate) fn target_llc_bytes(targets: &TargetSet) -> Option<u64> {
    targets
        .devices()
        .iter()
        .filter_map(|&(_, target)| match target {
            Target::Gpu { caps, .. } => caps.llc_bytes(),
            _ => None,
        })
        .min()
}

/// Whether any active GPU target in `targets` exposes matrix units.
pub(crate) fn target_has_matrix_units(targets: &TargetSet) -> bool {
    targets.devices().iter().any(|&(_, target)| match target {
        Target::Gpu { caps, .. } => caps
            .matrix_units
            .known()
            .is_some_and(|units| !units.is_empty()),
        _ => false,
    })
}

/// Granule-aligned probe chunk width at or below `max_chunk`, wide enough for tiled prefill planning.
pub(crate) fn probe_tokens(max_chunk: NonZeroUsize, granule: NonZeroUsize) -> NonZeroUsize {
    let g = granule.get();
    let desired = PROBE_MIN_TOKENS.max(g).next_multiple_of(g);
    let chosen = if desired <= max_chunk.get() {
        desired
    } else {
        max_chunk.get()
    };
    NonZeroUsize::new(chosen).expect("probe chunk is nonzero")
}

/// Measure [`PrefillActivationProfile`] from the target prefill step entry compiled in `planned`.
pub(crate) fn extract_profile(planned: &PlannedPrograms) -> Option<PrefillActivationProfile> {
    let (key, staged) = planned
        .programs
        .iter()
        .filter(|(key, _)| key.role == ModelRole::Target && key.program == ProgramRole::Step)
        .max_by_key(|(key, _)| key.shape.rows.get().saturating_mul(key.shape.tokens.get()))?;
    let step_tokens = key.shape.rows.get().saturating_mul(key.shape.tokens.get());
    profile_of_program(staged, step_tokens)
}

/// Measure [`PrefillActivationProfile`] from one compiled `StagedProgram` covering `step_tokens`.
pub(crate) fn profile_of_program(
    staged: &StagedProgram,
    step_tokens: usize,
) -> Option<PrefillActivationProfile> {
    if step_tokens == 0 {
        return None;
    }
    let arena = EntryArena::plan(staged.stages().map(|(_, _, stage)| stage.buffer_plan()));
    let mut untyped_total = 0u64;
    let mut untyped_max = 0u64;
    for &(storage, elems) in arena.buffers() {
        if storage == BufferStorage::untyped() {
            let bytes = (elems as u64).saturating_mul(storage.element().byte_width() as u64);
            untyped_total = untyped_total.saturating_add(bytes);
            untyped_max = untyped_max.max(bytes);
        }
    }
    let (total, largest) = if untyped_total > 0 {
        (untyped_total, untyped_max)
    } else {
        let fallback = arena.bytes() as u64;
        (fallback, fallback)
    };
    if total == 0 {
        return None;
    }

    let arena_bytes_per_token = total.div_ceil(step_tokens as u64);
    let largest_slot_bytes_per_token = largest.div_ceil(step_tokens as u64);

    let mut moe: Option<MoeSparsity> = None;
    for (_, _, stage) in staged.stages() {
        let g = stage.graph();
        for eqn in g.eqns() {
            let found = match &eqn.op {
                OpKind::IndexedMatMul { rows, .. }
                | OpKind::ContractionEpilogue {
                    head: ContractionHead::Indexed { rows, .. },
                    ..
                } => {
                    let x_rows = first_dim(g, eqn.inputs.first())
                        .and_then(|r| r.checked_mul(rows.row_divisor()));
                    let experts = first_dim(g, eqn.inputs.get(1));
                    x_rows.zip(experts)
                }
                OpKind::PackedContraction {
                    rows: ContractionRows::Indexed { experts, rows },
                    ..
                }
                | OpKind::ContractionEpilogue {
                    head:
                        ContractionHead::Packed {
                            rows: ContractionRows::Indexed { experts, rows },
                            ..
                        },
                    ..
                } => first_dim(g, eqn.inputs.first())
                    .and_then(|r| r.checked_mul(rows.row_divisor()))
                    .map(|x_rows| (x_rows, *experts)),
                OpKind::ExpertGroup { experts, .. } => {
                    first_dim(g, eqn.inputs.first()).map(|id_rows| (id_rows, *experts))
                }
                _ => None,
            };
            if let Some((routed_rows, experts)) = found
                && experts > 0
                && routed_rows >= step_tokens
            {
                let candidate = MoeSparsity {
                    experts,
                    routed_rows_per_token: routed_rows / step_tokens,
                };
                if moe.is_none_or(|best| candidate.sparser_than(best)) {
                    moe = Some(candidate);
                }
            }
        }
    }

    Some(PrefillActivationProfile {
        arena_bytes_per_token,
        largest_slot_bytes_per_token,
        moe,
    })
}

fn first_dim(graph: &poot_graph_ir::Graph, atom: Option<&Atom>) -> Option<usize> {
    let Atom::Value(value) = atom? else {
        return None;
    };
    graph.aval(*value).shape.first().copied()
}

/// Power-of-two saturation floor (total tokens across active rows) combining dense matrix-unit wave
/// fill (`512` when `has_matrix_units`, else `0`) and routed MoE expert-bucket fill
/// (`ceil(32 * E / top_k)`).
pub(crate) fn saturation_floor_tokens(moe: Option<MoeSparsity>, has_matrix_units: bool) -> usize {
    let m_cu = if has_matrix_units {
        MATRIX_UNIT_DENSE_FLOOR_TOKENS
    } else {
        0
    };
    let m_moe = moe.map_or(0, |m| m.min_tokens_for_rows(MOE_TARGET_ROWS_PER_EXPERT));
    let raw_floor = m_cu.max(m_moe);
    if raw_floor == 0 {
        0
    } else {
        raw_floor.checked_next_power_of_two().unwrap_or(usize::MAX)
    }
}

/// Whether candidate `chunk` (tokens per row across `rows` active rows) satisfies both LLC residency
/// rules:
/// 1. Largest single shared activation slot divided by MoE fan-out (`1` for dense, `top_k` for MoE)
///    fits in `llc_bytes` (`S * total_tokens <= llc_bytes * fanout`).
/// 2. Either `total_tokens` is at or below the power-of-two saturation floor (`m_floor`), or the full
///    shared activation arena fits in `llc_bytes` (`A * total_tokens <= llc_bytes`).
pub(crate) fn fits_last_level_cache(
    chunk: NonZeroUsize,
    llc_bytes: u64,
    profile: PrefillActivationProfile,
    rows: NonZeroUsize,
    has_matrix_units: bool,
) -> bool {
    if llc_bytes == 0 || profile.arena_bytes_per_token == 0 {
        return true;
    }
    let total_tokens = chunk.get().saturating_mul(rows.get());
    let total_tokens_u128 = total_tokens as u128;
    let llc_u128 = u128::from(llc_bytes);
    let fanout = profile
        .moe
        .map_or(1usize, |moe| moe.routed_rows_per_token.max(1)) as u128;

    let largest_slot_bytes =
        u128::from(profile.largest_slot_bytes_per_token).saturating_mul(total_tokens_u128);
    let largest_slot_per_fanout_fits = largest_slot_bytes <= llc_u128.saturating_mul(fanout);

    let m_floor = saturation_floor_tokens(profile.moe, has_matrix_units);
    let arena_bytes = u128::from(profile.arena_bytes_per_token).saturating_mul(total_tokens_u128);
    let arena_or_floor_fits = total_tokens <= m_floor || arena_bytes <= llc_u128;

    largest_slot_per_fanout_fits && arena_or_floor_fits
}

/// Restrict `candidates` (largest first) to chunks that satisfy [`fits_last_level_cache`] under
/// `llc_bytes`, keeping the smallest candidate if none fit so admission still evaluates a valid chunk.
pub(crate) fn apply_llc_cap(
    candidates: &[NonZeroUsize],
    llc_bytes: Option<u64>,
    profile: PrefillActivationProfile,
    rows: NonZeroUsize,
    has_matrix_units: bool,
) -> &[NonZeroUsize] {
    let Some(llc_bytes) = llc_bytes else {
        return candidates;
    };
    if llc_bytes == 0 || profile.arena_bytes_per_token == 0 || candidates.is_empty() {
        return candidates;
    }
    let Some(first) = candidates.iter().position(|&chunk| {
        fits_last_level_cache(chunk, llc_bytes, profile, rows, has_matrix_units)
    }) else {
        return candidates.last().map_or(candidates, std::slice::from_ref);
    };
    &candidates[first..]
}

/// Minimal single-row, non-speculative probe shapes for measuring a target model's prefill activation
/// profile without warming every admitted power-of-two piece or hitting multi-row trace budgets.
pub(crate) fn probe_plan_inputs(
    options: &DriverOptions,
    shapes: &ServingShapes<'_>,
    probe: NonZeroUsize,
) -> (
    DriverOptions,
    [usize; 1],
    [NonZeroUsize; 1],
    [EntrySuffix; 1],
) {
    let probe_options = DriverOptions {
        prefill_chunk: probe,
        draft: DraftPolicy::Off,
        ..options.clone()
    };
    let prompt = [probe.get()];
    let row = [NonZeroUsize::MIN];
    let head = [shapes.heads.first().copied().unwrap_or(EntrySuffix::GREEDY)];
    (probe_options, prompt, row, head)
}

/// Build the `ServingShapes` referencing the probe arrays from [`probe_plan_inputs`].
pub(crate) fn probe_shapes<'a>(
    layout: AdmittedKvLayout,
    prompt: &'a [usize; 1],
    rows: &'a [NonZeroUsize; 1],
    heads: &'a [EntrySuffix; 1],
) -> ServingShapes<'a> {
    ServingShapes {
        layout,
        rows,
        heads,
        warm: Warm::Prompts(prompt),
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

#[cfg(test)]
mod tests;
