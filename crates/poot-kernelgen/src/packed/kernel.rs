//! `packed_kernel`: the public entry point. One generated [`Body`] per `(format, op)`
//! ([`PackedKernelSpec`]) serves every shape: `K` and the launch extent ride in the `metadata`
//! parameter (a `&[usize]` buffer the planner fills per call), never baked into the body, so the
//! codegen cache keys on the spec alone (dquant.md 3.2, 5).

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, IndexAxis, Local, Operand, Place, Rvalue, Statement,
    Terminator, Ty,
};
use poot_quant::{OperandStorage, WeightFormat};

use super::decode_plan::DecodePlan;
use super::indexed::{ExpertRows, SelectedRows};
use super::planar::{PlanarPlan, PlanarRow};
use super::source::Source;
use crate::KernelGenError;
use crate::PackedRows;
use crate::contraction::{
    ActivationSource, BoundEpilogue, Epilogue, EpilogueInput, GemvActivation, GemvBodyCost,
    GemvLaunch, GemvParams, GemvPrologue, GemvPrologueEmit, GemvRows, LoadDepth,
    META_PACKED_SLAB_WORDS, Phased, RunAt, RunRead, Schedule, SiblingGemvMode, SiblingGemvSpec,
    SiblingGemvWeights, StagedWeight, TiledBody, TiledExtents, TiledLaunch, TiledRead, TiledWeight,
    gemv_body, sibling_contraction, tiled_body,
};
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLayout, elem, guard, ld, local, slice_dtype, slice_f32};
use crate::precision::{ProductRead, require_exact, stored_ty};
use poot_target::RoundingConversions;

/// What one generated packed kernel computes (dquant.md 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedKernelSpec {
    /// The weight format whose descriptor drives the decode.
    pub format: WeightFormat,
    /// The operation the kernel performs on the decoded weights.
    pub op: PackedKernelOp,
}

/// The operation a generated packed kernel performs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedKernelOp {
    /// `out[r, :] = decode(ids[r], :)`: `Gather(axis 0)` over `PackedDequant`.
    RowGather,
}

/// `metadata[0]`: every generated body reads `K` (and further shape facts, by op) from this
/// parameter rather than baking a shape into the body (see the module docs).
const META_K: usize = 0;

/// The body of the packed kernel `spec` names, named `name`. A descriptor the decode emitter cannot state is a typed [`KernelGenError`].
pub(crate) fn packed_kernel(name: &str, spec: PackedKernelSpec) -> Result<Body, KernelGenError> {
    match spec.op {
        PackedKernelOp::RowGather => row_gather(name, spec.format),
    }
}

/// What the elements of one Gemv lane run (`count` aligned `K` elements of one weight row) share in a packed
/// decode: the fact the planner sizes the run from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedRunSharing {
    /// The decode decodes the run's factors (scale, sub-scale, min, sub-min) once when `count` divides
    /// `factor_run` (the aligned elements whose factor bits are all the same); a run that does not divide it
    /// decodes every element's factors. Block storage also addresses the run's block once and reads its codes
    /// through shared 32-bit windows; planar storage with one code per stored element reads them contiguously, and
    /// takes `factor_run` from its scale group (an FP8 block).
    FactorRun {
        /// The length of the aligned runs that share one set of factors.
        factor_run: usize,
    },
    /// Every element of a weight row shares its factors (a per-channel scale) and its codes are read
    /// contiguously, so any run decodes its factors once. Planar storage.
    WholeRow,
    /// The decode addresses every element's codes through its own chain (a planar code packed into words, or a
    /// group named per element), so a run shares at most its scale (a group the run lies in decodes it once). Planar
    /// storage.
    Elementwise,
}

/// What a Gemv lane run of `format`'s decode shares ([`PackedRunSharing`]). A descriptor the decode cannot
/// state is the typed error its kernel would be.
pub fn packed_run_sharing(format: WeightFormat) -> Result<PackedRunSharing, KernelGenError> {
    let descriptor = format.descriptor();
    Ok(match descriptor.storage {
        OperandStorage::Planar(_) => PlanarPlan::of(&descriptor)?.run_sharing(),
        OperandStorage::Blocks(_) => PackedRunSharing::FactorRun {
            factor_run: DecodePlan::of(&descriptor)?.factor_run(),
        },
    })
}

/// The bits one value of `format` occupies in global memory, rounded up ([`crate::StagedWeight::bits`]): a
/// block format's block bits over its values, a planar one's code width.
pub(crate) fn packed_value_bits(format: WeightFormat) -> u32 {
    match format.descriptor().storage {
        OperandStorage::Blocks(layout) => (layout.bytes * 8).div_ceil(layout.values.max(1)) as u32,
        OperandStorage::Planar(layout) => layout
            .operands
            .iter()
            .find(|operand| operand.role == poot_quant::PlanarRole::Codes)
            .map_or(32, |operand| operand.bits),
    }
}

/// The cost of one trip of the Gemv `schedule` over a `format` weight, read off the body it generates
/// ([`GemvBodyCost`], POOT-1562): the planner's input for scoring a launch geometry. A schedule whose lane would hold
/// more registers than `caps` budgets for a loop is the same typed refusal its generator gives, so a planner
/// enumerating candidates reads the register bound from here and holds none of its own.
///
/// A trip's instructions and loads depend on the run, the rows, the depth and the activation read, not on the
/// workgroup's column count, and the register bound on those and the width: one answer per such key serves every
/// `cols`, and a planner scores hundreds of candidates per site, so it is memoized per thread.
pub fn packed_gemv_body_cost(
    format: WeightFormat,
    schedule: Schedule,
    caps: &poot_target::DeviceCaps,
) -> Result<GemvBodyCost, KernelGenError> {
    use std::cell::RefCell;
    use std::collections::HashMap;

    const GENERATOR: &str = "packed_gemv_body_cost";
    let Schedule::Gemv {
        width,
        unroll,
        activation,
        rows,
        depth,
        ..
    } = schedule
    else {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "only a Gemv has a trip cost",
        });
    };
    type Key = (
        WeightFormat,
        (u32, u32),
        (GemvActivation, GemvRows, LoadDepth),
        RoundingConversions,
        u32,
    );
    thread_local! {
        static COSTS: RefCell<HashMap<Key, Result<GemvBodyCost, KernelGenError>>> = RefCell::new(HashMap::new());
    }
    let budget = caps.gemm_launch().register_budget.loop_registers(width);
    let key = (
        format,
        (width, unroll),
        (activation, rows, depth),
        caps.rounding_conversions,
        budget,
    );
    if let Some(cost) = COSTS.with(|costs| costs.borrow().get(&key).cloned()) {
        return cost;
    }
    let cost = (|| {
        schedule.require_gemv_registers(StagedWeight::Packed(format), caps, GENERATOR)?;
        // One lane on one column: the trip's statements do not depend on the lane map.
        let launch = GemvLaunch::new(1, 1, unroll, activation, rows, depth)?;
        let body = contraction_gemv(
            GENERATOR,
            format,
            launch,
            Some(unroll as usize),
            &[],
            1,
            None,
            None,
            PackedRows::Blocks,
            caps.rounding_conversions,
            caps.lds_bytes,
        )?;
        let weight_stride = f64::from(unroll) * f64::from(packed_value_bits(format)) / 8.0;
        let activation_stride = f64::from(unroll) * size_of::<f32>() as f64;
        GemvBodyCost::of_trip(&body, weight_stride, activation_stride).ok_or(
            KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "the generated Gemv has no K loop",
            },
        )
    })();
    COSTS.with(|costs| costs.borrow_mut().insert(key, cost.clone()));
    cost
}

/// The cost of one trip of a co-located `Combined` sibling Gemv `schedule` over `siblings` equal-`N` `format`
/// weights, read off the body it generates ([`GemvBodyCost`]). Checks the combined register budget and workgroup
/// LDS limit so the planner scores only non-spilling, feasible geometries.
pub(crate) fn packed_sibling_gemv_body_cost(
    format: WeightFormat,
    siblings: usize,
    schedule: Schedule,
    caps: &poot_target::DeviceCaps,
) -> Result<GemvBodyCost, KernelGenError> {
    use std::cell::RefCell;
    use std::collections::HashMap;

    const GENERATOR: &str = "packed_sibling_gemv_body_cost";
    let Schedule::Gemv {
        width,
        unroll,
        activation,
        rows,
        depth,
        ..
    } = schedule
    else {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "only a Gemv has a trip cost",
        });
    };
    type Key = (
        WeightFormat,
        usize,
        (u32, u32),
        (GemvActivation, GemvRows, LoadDepth),
        RoundingConversions,
        u32,
        u32,
    );
    thread_local! {
        static COSTS: RefCell<HashMap<Key, Result<GemvBodyCost, KernelGenError>>> = RefCell::new(HashMap::new());
    }
    let budget = caps.gemm_launch().register_budget.loop_registers(width);
    let key = (
        format,
        siblings,
        (width, unroll),
        (activation, rows, depth),
        caps.rounding_conversions,
        budget,
        caps.lds_bytes,
    );
    if let Some(cost) = COSTS.with(|costs| costs.borrow().get(&key).cloned()) {
        return cost;
    }
    let cost = (|| {
        schedule.require_sibling_gemv_registers(
            StagedWeight::Packed(format),
            siblings,
            caps,
            GENERATOR,
        )?;
        let lds_bytes = (siblings as u64)
            .saturating_mul(u64::from(rows.get()))
            .saturating_mul(u64::from(width))
            .saturating_mul(size_of::<f32>() as u64);
        if lds_bytes > u64::from(caps.lds_bytes) {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroup LDS bytes for combined sibling Gemv".to_string(),
                value: lds_bytes as usize,
                bound: caps.lds_bytes as usize,
            });
        }
        let dummy_epilogue = Epilogue {
            dt: Ty::F32,
            out_shape: vec![1, 1],
            leaves: Vec::new(),
            steps: Vec::new(),
            output: EpilogueInput::Head,
        };
        let one_lane = Schedule::Gemv {
            width: 1,
            cols: 1,
            unroll,
            activation,
            rows,
            depth,
        };
        let body = sibling_contraction(
            GENERATOR,
            &SiblingGemvSpec {
                weights: SiblingGemvWeights::Packed(format),
                mode: SiblingGemvMode::Combined {
                    siblings,
                    n: rows.get() as usize,
                    epilogue: dummy_epilogue,
                },
                schedule: one_lane,
                k: unroll as usize,
                prologue: None,
            },
            caps,
        )?;
        let weight_stride = f64::from(unroll) * f64::from(packed_value_bits(format)) / 8.0;
        let activation_stride = f64::from(unroll) * size_of::<f32>() as f64;
        GemvBodyCost::of_trip(&body, weight_stride, activation_stride).ok_or(
            KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "the generated combined sibling Gemv has no K loop",
            },
        )
    })();
    COSTS.with(|costs| costs.borrow_mut().insert(key, cost.clone()));
    cost
}

/// Coordinates and extents of one tiled packed weight run emitted by [`PackedSiblingPlan::emit_tiled_run`].
pub(crate) struct TiledPackedRun {
    pub(crate) row: Local,
    pub(crate) k0: Local,
    pub(crate) count: usize,
    pub(crate) k: Local,
    pub(crate) weight_rows: Local,
}

/// Shared descriptor-driven decode plan for a packed [`SiblingGemvSpec`], serving one [`RunRead`] per sibling weight.
pub(crate) enum PackedSiblingPlan {
    Blocks(DecodePlan),
    Planar(PlanarPlan),
}

impl PackedSiblingPlan {
    pub(crate) fn of(
        format: WeightFormat,
        k: usize,
        conversions: RoundingConversions,
    ) -> Result<Self, KernelGenError> {
        let descriptor = format.descriptor();
        Ok(match descriptor.storage {
            OperandStorage::Planar(_) => {
                Self::Planar(PlanarPlan::of(&descriptor)?.on(conversions).with_k(Some(k)))
            }
            OperandStorage::Blocks(_) => Self::Blocks(DecodePlan::of(&descriptor)?.on(conversions)),
        })
    }

    pub(crate) fn sources_per_sibling(&self) -> usize {
        match self {
            Self::Blocks(_) => 1,
            Self::Planar(plan) => plan.source_count(),
        }
    }

    pub(crate) fn constant_tables(&self) -> Vec<poot_kernel_ir::ConstantTableDecl> {
        match self {
            Self::Blocks(plan) => plan.constant_tables(),
            Self::Planar(_) => Vec::new(),
        }
    }

    pub(crate) fn reader(&self, first_param: u32) -> PackedSiblingReader<'_> {
        let sources: Vec<Source> = (0..self.sources_per_sibling() as u32)
            .map(|offset| Source::plain(local(first_param + offset)))
            .collect();
        PackedSiblingReader {
            plan: self,
            sources,
            indexed: None,
        }
    }

    /// Emit a tiled weight run reading from `source_params`.
    pub(crate) fn emit_tiled_run(
        &self,
        e: &mut Emit,
        source_params: &[Local],
        run: TiledPackedRun,
    ) -> Vec<Local> {
        match self {
            Self::Blocks(plan) => plan.emit_run(
                e,
                Source::plain(source_params[0]),
                run.row,
                run.k0,
                run.count,
                run.k,
            ),
            Self::Planar(plan) => {
                let sources: Vec<Source> =
                    source_params.iter().copied().map(Source::plain).collect();
                plan.emit_run(
                    e,
                    PlanarRow {
                        src: &sources,
                        o: run.row,
                        k_total: run.k,
                        out_total: run.weight_rows,
                    },
                    run.k0,
                    run.count,
                )
            }
        }
    }

    /// Emit a tiled weight run reading from `source_params` relative to per-source expert slab word
    /// offsets `slab_words` (with proven bit alignments `slab_align_bits`, defaulting to `32`).
    pub(crate) fn emit_tiled_indexed_run(
        &self,
        e: &mut Emit,
        source_params: &[Local],
        slab_words: &[Local],
        slab_align_bits: &[u32],
        run: TiledPackedRun,
    ) -> Vec<Local> {
        match self {
            Self::Blocks(plan) => {
                let align = slab_align_bits.first().copied().unwrap_or(32);
                plan.emit_run(
                    e,
                    Source::in_slab(source_params[0], slab_words[0], align),
                    run.row,
                    run.k0,
                    run.count,
                    run.k,
                )
            }
            Self::Planar(plan) => {
                let sources: Vec<Source> = source_params
                    .iter()
                    .zip(slab_words)
                    .enumerate()
                    .map(|(i, (&words, &slab))| {
                        let align = slab_align_bits.get(i).copied().unwrap_or(32);
                        Source::in_slab(words, slab, align)
                    })
                    .collect();
                plan.emit_run(
                    e,
                    PlanarRow {
                        src: &sources,
                        o: run.row,
                        k_total: run.k,
                        out_total: run.weight_rows,
                    },
                    run.k0,
                    run.count,
                )
            }
        }
    }

    /// Resolve per-lane expert selection once before the `K` loop for an indexed packed sibling
    /// contraction, returning `(m, poison, readers)` with all `siblings` sharing the hoisted
    /// within-expert rows, `N`, and per-source slab word offsets.
    pub(crate) fn indexed_readers(
        &self,
        e: &mut Emit,
        selection: ExpertRows<'_>,
        weight_rows: &[Local],
        siblings: usize,
        first_weight_param: u32,
    ) -> (Local, Local, Vec<PackedSiblingReader<'_>>) {
        let sources_per = self.sources_per_sibling();
        let selected = selection.select_rows(e, weight_rows, sources_per);
        let mapped_rows = selected.weight_rows().to_vec();
        let out_rows = selected.out_rows;
        let readers = (0..siblings)
            .map(|s| {
                let base = first_weight_param + (s * sources_per) as u32;
                let sources: Vec<Source> = (0..sources_per)
                    .map(|idx| selected.source(idx, local(base + idx as u32)))
                    .collect();
                PackedSiblingReader {
                    plan: self,
                    sources,
                    indexed: Some(IndexedSiblingRows {
                        weight_rows: mapped_rows.clone(),
                        out_rows,
                    }),
                }
            })
            .collect();
        (selected.m, selected.poison, readers)
    }
}

struct IndexedSiblingRows {
    weight_rows: Vec<Local>,
    out_rows: Local,
}

/// Per-sibling [`RunRead`] over one packed weight's source buffer parameter(s).
pub(crate) struct PackedSiblingReader<'a> {
    plan: &'a PackedSiblingPlan,
    sources: Vec<Source>,
    indexed: Option<IndexedSiblingRows>,
}

impl RunRead for PackedSiblingReader<'_> {
    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local> {
        let (row, out_total) = match &self.indexed {
            Some(indexed) => (indexed.weight_rows[at.row_index], indexed.out_rows),
            None => (at.row, at.out_total),
        };
        match self.plan {
            PackedSiblingPlan::Blocks(plan) => {
                plan.emit_run_load(e, self.sources[0], row, at.k0, at.count, at.k)
            }
            PackedSiblingPlan::Planar(plan) => plan.emit_run_load(
                e,
                PlanarRow {
                    src: &self.sources,
                    o: row,
                    k_total: at.k,
                    out_total,
                },
                at.k0,
                at.count,
            ),
        }
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local> {
        let (row, out_total) = match &self.indexed {
            Some(indexed) => (indexed.weight_rows[at.row_index], indexed.out_rows),
            None => (at.row, at.out_total),
        };
        match self.plan {
            PackedSiblingPlan::Blocks(plan) => {
                plan.emit_run_decode(e, self.sources[0], (row, at.k0), at.count, at.k, loaded)
            }
            PackedSiblingPlan::Planar(plan) => plan.emit_run_decode(
                e,
                PlanarRow {
                    src: &self.sources,
                    o: row,
                    k_total: at.k,
                    out_total,
                },
                at.k0,
                at.count,
                loaded,
            ),
        }
    }
}

/// The packed operand load of a [`crate::ContractionSpec`]: `format`'s descriptor-driven decode served to
/// `schedule`'s loop nest, with `epilogue` applied to each output element's sum before its store. Both the
/// Gemv and the block-diagonal register-tiled schedule carry an epilogue (its leaves ride between the weight
/// sources and the metadata) for any block count (`b >= 1`). `rows` says how output rows meet weight rows: an
/// [`PackedRows::Indexed`] table is a Gemv (decode, per-row ids) or the register-tiled schedule over the rows
/// grouped by expert (prefill), both with an epilogue. `meta` is the request's metadata; a tiled body reads its
/// extents from it ([`TiledExtents::of_meta`]).
#[expect(
    clippy::too_many_arguments,
    reason = "contraction recipe, schedule, epilogue, read contract, and hardware LDS cap"
)]
pub(crate) fn packed_contraction(
    name: &str,
    format: WeightFormat,
    schedule: Schedule,
    meta: &[u32],
    epilogue: Option<&Epilogue>,
    rows: PackedRows,
    read: TiledRead,
    lds_bytes: u32,
) -> Result<Body, KernelGenError> {
    packed_contraction_with_gemv_opts(
        name, format, schedule, meta, epilogue, rows, read, lds_bytes, false, None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "contraction recipe, schedule, epilogue, read contract, hardware LDS cap, broadcast activation, and optional prologue"
)]
pub(crate) fn packed_contraction_with_gemv_opts(
    name: &str,
    format: WeightFormat,
    schedule: Schedule,
    meta: &[u32],
    epilogue: Option<&Epilogue>,
    rows: PackedRows,
    read: TiledRead,
    lds_bytes: u32,
    broadcast_activation: bool,
    prologue: Option<&GemvPrologue>,
) -> Result<Body, KernelGenError> {
    let TiledRead {
        precision,
        activation_stored,
        conversions,
    } = read;
    const GENERATOR: &str = "packed_contraction";
    if let Some(epilogue) = epilogue {
        epilogue.require_f32(GENERATOR)?;
    }
    let source_count = match format.descriptor().storage {
        OperandStorage::Planar(_) => PlanarPlan::of(&format.descriptor())?.source_count(),
        OperandStorage::Blocks(_) => 1,
    };
    let act_row_divisor = if rows == PackedRows::Indexed {
        match meta.get(META_PACKED_SLAB_WORDS + source_count).copied() {
            None => 1usize,
            Some(0) => {
                return Err(KernelGenError::BelowMinimum {
                    generator: GENERATOR,
                    what: "act_row_divisor".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            Some(d) => d as usize,
        }
    } else {
        1usize
    };
    let slab_strides = meta
        .get(META_PACKED_SLAB_WORDS..(META_PACKED_SLAB_WORDS + source_count))
        .unwrap_or_else(|| meta.get(META_PACKED_SLAB_WORDS..).unwrap_or(&[]));
    // A packed weight is decoded to f32 inside the nest, so a narrowed precision rounds it: decoded
    // directly to the fragment dtype through the device's rounding (POOT-1458).
    let read = ProductRead {
        activation_stored,
        ..ProductRead::decoded(precision, conversions)
    };
    match schedule {
        Schedule::Gemv {
            width,
            cols,
            unroll,
            activation,
            rows: lane_rows,
            depth,
        } => {
            require_exact(precision, GENERATOR)?;
            if activation_stored.is_some() {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "a packed Gemv reads an f32 activation",
                });
            }
            if let Some(epilogue) = epilogue {
                epilogue.refuse_narrow_store(GENERATOR)?;
            }
            if broadcast_activation && rows != PackedRows::Indexed {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "broadcast activation applies only to indexed packed Gemv",
                });
            }
            if prologue.is_some() && rows == PackedRows::Indexed {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "indexed packed Gemv does not accept a single-row prologue",
                });
            }
            contraction_gemv(
                name,
                format,
                GemvLaunch::new(width, cols, unroll, activation, lane_rows, depth)?
                    .with_broadcast_activation(broadcast_activation),
                meta.first().map(|&k| k as usize),
                slab_strides,
                act_row_divisor,
                epilogue,
                prologue,
                rows,
                conversions,
                lds_bytes,
            )
        }
        Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. }
            if rows == PackedRows::Indexed =>
        {
            if broadcast_activation || prologue.is_some() {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "tiled indexed packed contraction does not accept broadcast activation or GEMV prologue",
                });
            }
            let extents = TiledExtents::of_meta(GENERATOR, meta)?;
            super::indexed::indexed_register_tiled(
                name,
                format,
                TiledLaunch::of(schedule, WeightLayout::Nk, precision, extents, lds_bytes)?,
                (extents.k, act_row_divisor),
                epilogue,
                read,
                conversions,
            )
        }
        Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
            if broadcast_activation || prologue.is_some() {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "tiled packed contraction does not accept broadcast activation or GEMV prologue",
                });
            }
            let extents = TiledExtents::of_meta_split_k(GENERATOR, meta)?;
            if extents.split_k > 1 && epilogue.is_some() {
                return Err(KernelGenError::Unsupported {
                    request: GENERATOR,
                    reason: "a Split-K partial contraction writes FP32 partials and runs its epilogue after reduction",
                });
            }
            contraction_register_tiled(
                name,
                format,
                TiledLaunch::of(schedule, WeightLayout::Nk, precision, extents, lds_bytes)?,
                extents.k,
                epilogue,
                read,
                conversions,
            )
        }
    }
}

/// `block = row*(k/values) + k_index/values`, `i_in_block = k_index % values`: the block-32 address
/// of logical `(row, k_index)` for a weight whose row holds `k` (total) logical values in blocks of
/// `values` (`DecodePlan::values`). Shared by every op ([`row_gather`],
/// [`contraction_gemv`], `contraction_register_tiled`) so the row-major block layout has one KIR
/// implementation, matching [`poot_quant::PackedWeight::source_shape`]'s host-side accounting.
pub(super) fn emit_block_address(
    e: &mut Emit,
    values: usize,
    row: Local,
    k_index: Local,
    k: Local,
) -> (Local, Local) {
    let row_blocks = bin(e, Ty::Usize, BinOp::Div, copy(k), cu(values));
    let block_in_row = bin(e, Ty::Usize, BinOp::Div, copy(k_index), cu(values));
    let row_base = bin(e, Ty::Usize, BinOp::Mul, copy(row), copy(row_blocks));
    let block = bin(e, Ty::Usize, BinOp::Add, copy(row_base), copy(block_in_row));
    let i_in_block = bin(e, Ty::Usize, BinOp::Rem, copy(k_index), cu(values));
    (block, i_in_block)
}

/// `out[r, :] = decode(ids[r], :)` for a `[R, K]` output, `ids` an `R`-length `I32` row index:
/// [`PackedKernelOp::RowGather`], the axis-0 `Gather` fused directly onto a `PackedDequant` producer
/// (GGUF token embeddings). Params `(words, ids, metadata, out)`, one thread per output
/// element; the row comes from `ids[r]`.
fn row_gather(name: &str, format: WeightFormat) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    if let OperandStorage::Planar(_) = descriptor.storage {
        return Err(KernelGenError::UnsupportedDescriptor {
            format,
            reason: "planar RowGather (only Contraction is admitted for planar storage; \
                     no production consumer gathers planar-format rows today)",
        });
    }
    let plan = DecodePlan::of(&descriptor)?;
    let values = plan.values();

    let mut al = Alloc::new(vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::U32, false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(Ty::U32, false), false),
        ld(slice_f32(true), true),
    ]);
    let (words, ids, metadata, out) = (local(1), local(2), local(3), local(4));
    let i = al.add(Ty::Usize, false);
    let len = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);

    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(i),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(Place::local(len), Rvalue::Len(Place::local(out))),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(i), copy(len)),
            ),
        ],
        terminator: guard(cmp, 3, 2),
    };

    let mut emit = Emit::new(&mut al);
    let k = emit_read_meta(&mut emit, metadata, META_K);
    let r = emit.let_(Ty::Usize, Rvalue::BinaryOp(BinOp::Div, copy(i), copy(k)));
    let kk = emit.let_(Ty::Usize, Rvalue::BinaryOp(BinOp::Rem, copy(i), copy(k)));
    let row_id = emit.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(ids, r))));
    let row = emit.let_(
        Ty::Usize,
        Rvalue::Cast {
            to: Ty::Usize,
            operand: copy(row_id),
        },
    );
    let (block, i_in_block) = emit_block_address(&mut emit, values, row, kk, k);

    let factors = plan.emit_factors(&mut emit, Source::plain(words), block, i_in_block);
    let value = plan.emit_value(&mut emit, Source::plain(words), block, i_in_block, &factors);
    emit.assign(elem(out, i), Rvalue::Use(copy(value)));

    let bb2 = BasicBlock {
        statements: emit.take(),
        terminator: Terminator::Return,
    };
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    let mut body = Body::new(name, 4, al.locals, vec![bb0, bb1, bb2, bb3]);
    body.constant_tables = plan.constant_tables();
    Ok(body)
}

/// `out[col_flat] = sum over k of activation[b, k] * decode(col_flat, k)`, `M == 1`:
/// [`Schedule::Gemv`] over the block-storage front end. `col_flat` ranges over `blocks *
/// out_per_block` (the flattened `[blocks, out_per_block]` output, which is also the weight row
/// index; `blocks == 1` is the ordinary dense GEMV) and `b = col_flat / out_per_block`. Params
/// `(activation, words, metadata, out)` - activation first, matching `OpKind::PackedContraction`'s
/// own operand order (card 542a production wiring, D9). `metadata` is `[K, out_per_block]`;
/// `activation` is `[blocks, K]` (one row per block, `M == 1`). With an `epilogue` its leaves are
/// parameters between `words` and `metadata`, and it runs over each column's sum before the store.
///
/// [`PackedRows::Indexed`] is the same loop over a stacked table: params `(activation, ids, words, ..)`,
/// flat column `m * N + n` (`N = out_per_block`) reads weight row `n` of the slab of expert `ids[m]`
/// ([`ExpertRows`]), and `metadata` is `[K, N, E, slab_words]`.
struct BlockGemvRead<'a> {
    plan: &'a DecodePlan,
    words: Local,
    selection: Option<ExpertRows<'a>>,
    act_row_divisor: usize,
    selected: Option<SelectedRows>,
}

impl RunRead for BlockGemvRead<'_> {
    fn setup(
        &mut self,
        e: &mut Emit,
        weight_rows: &[Local],
        _k: Local,
        _out_total: Local,
    ) -> Option<Local> {
        let selection = self.selection?;
        let selected = selection.select_rows_with_divisor(e, weight_rows, 1, self.act_row_divisor);
        let poison = selected.poison;
        self.selected = Some(selected);
        Some(poison)
    }

    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local> {
        let (src, row) = match &self.selected {
            Some(selected) => (
                selected.source(0, self.words),
                selected.weight_row(at.row_index),
            ),
            None => (Source::plain(self.words), at.row),
        };
        self.plan.emit_run_load(e, src, row, at.k0, at.count, at.k)
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local> {
        let (src, row) = match &self.selected {
            Some(selected) => (
                selected.source(0, self.words),
                selected.weight_row(at.row_index),
            ),
            None => (Source::plain(self.words), at.row),
        };
        self.plan
            .emit_run_decode(e, src, (row, at.k0), at.count, at.k, loaded)
    }
}

struct PlanarGemvRead<'a> {
    plan: &'a PlanarPlan,
    words: Vec<Local>,
    plain: Vec<Source>,
    selection: Option<ExpertRows<'a>>,
    act_row_divisor: usize,
    selected: Option<SelectedRows>,
    selected_sources: Vec<Source>,
}

impl RunRead for PlanarGemvRead<'_> {
    fn setup(
        &mut self,
        e: &mut Emit,
        weight_rows: &[Local],
        _k: Local,
        _out_total: Local,
    ) -> Option<Local> {
        let selection = self.selection?;
        let selected = selection.select_rows_with_divisor(
            e,
            weight_rows,
            self.words.len(),
            self.act_row_divisor,
        );
        let poison = selected.poison;
        self.selected_sources = self
            .words
            .iter()
            .enumerate()
            .map(|(index, &words)| selected.source(index, words))
            .collect();
        self.selected = Some(selected);
        Some(poison)
    }

    fn load(&mut self, e: &mut Emit, at: RunAt) -> Vec<Local> {
        let (src, o, out_total) = match &self.selected {
            Some(selected) => (
                self.selected_sources.as_slice(),
                selected.weight_row(at.row_index),
                selected.out_rows,
            ),
            None => (self.plain.as_slice(), at.row, at.out_total),
        };
        self.plan.emit_run_load(
            e,
            PlanarRow {
                src,
                o,
                k_total: at.k,
                out_total,
            },
            at.k0,
            at.count,
        )
    }

    fn decode(&mut self, e: &mut Emit, at: RunAt, loaded: &[Local]) -> Vec<Local> {
        let (src, o, out_total) = match &self.selected {
            Some(selected) => (
                self.selected_sources.as_slice(),
                selected.weight_row(at.row_index),
                selected.out_rows,
            ),
            None => (self.plain.as_slice(), at.row, at.out_total),
        };
        self.plan.emit_run_decode(
            e,
            PlanarRow {
                src,
                o,
                k_total: at.k,
                out_total,
            },
            at.k0,
            at.count,
            loaded,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Gemv front end takes body name, format, launch, known K, slab strides, row divisor, epilogue, optional prologue, row mode, conversions, and LDS cap"
)]
fn contraction_gemv(
    name: &str,
    format: WeightFormat,
    launch: GemvLaunch,
    k_known: Option<usize>,
    slab_strides: &[u32],
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    prologue: Option<&GemvPrologue>,
    rows: PackedRows,
    conversions: RoundingConversions,
    lds_bytes: u32,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    if let OperandStorage::Planar(_) = descriptor.storage {
        return contraction_gemv_planar(
            name,
            format,
            launch,
            k_known,
            slab_strides,
            act_row_divisor,
            epilogue,
            prologue,
            rows,
            conversions,
            lds_bytes,
        );
    }
    let plan = DecodePlan::of(&descriptor)?.on(conversions);
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let mut params = vec![ld(Ty::Unit, false)];
    let (pro_lanes, pro_lds, activation) = match prologue {
        Some(pro) => {
            let k_val = k_known.unwrap_or(pro.kernel.n_cols);
            let p_lanes = pro.validate(k_val, launch.width, "packed_contraction")?;
            let existing_arrays = if launch.lanes_per_col() == 1 {
                0
            } else {
                launch.rows
            };
            let lds = pro.plan_lds(
                existing_arrays,
                launch.width,
                lds_bytes,
                "packed_contraction",
            )?;
            GemvPrologue::push_leaf_params(&p_lanes, &mut params);
            let act = ActivationSource::Lds(lds.act_array);
            (Some(p_lanes), Some(lds), act)
        }
        None => {
            params.push(ld(slice_f32(false), false));
            (None, None, ActivationSource::Global(local(1)))
        }
    };
    let ids_local = (rows == PackedRows::Indexed).then(|| {
        let id_l = local(params.len() as u32);
        params.push(ld(slice_dtype(Ty::I32, false), false));
        id_l
    });
    let words = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let leaves_start = params.len() as u32;
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let out = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let param_count = (params.len() - 1) as u32;
    let al = Alloc::new(params);
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(leaves_start + j as u32))
        .collect();
    let selection = ids_local.map(|ids| ExpertRows {
        ids,
        metadata,
        slab_strides,
    });
    let pro_emit = match (prologue, &pro_lanes, pro_lds) {
        (Some(pro), Some(p_lanes), Some(lds)) => Some(GemvPrologueEmit {
            prologue: pro,
            lanes: p_lanes,
            lds,
        }),
        _ => None,
    };
    let gemv_params = GemvParams {
        al,
        count: param_count,
        activation,
        prologue: pro_emit,
        metadata,
        out,
    };
    let bound_epilogue = epilogue.map(|epilogue| BoundEpilogue {
        epilogue,
        leaves: &leaves,
        lanes: &lanes,
    });
    let mut body = match selection {
        Some(selection) => gemv_body(
            name,
            gemv_params,
            launch,
            conversions,
            bound_epilogue,
            BlockGemvRead {
                plan: &plan,
                words,
                selection: Some(selection),
                act_row_divisor,
                selected: None,
            },
        )?,
        None => gemv_body(
            name,
            gemv_params,
            launch,
            conversions,
            bound_epilogue,
            Phased {
                load: |e: &mut Emit, at: RunAt| {
                    plan.emit_run_load(e, Source::plain(words), at.row, at.k0, at.count, at.k)
                },
                decode: |e: &mut Emit, at: RunAt, loaded: &[Local]| {
                    plan.emit_run_decode(
                        e,
                        Source::plain(words),
                        (at.row, at.k0),
                        at.count,
                        at.k,
                        loaded,
                    )
                },
            },
        )?,
    };
    body.constant_tables = plan.constant_tables();
    Ok(body)
}

/// [`contraction_gemv`]'s planar front end (card 542c): the same schedule, `words` becomes
/// `PlanarPlan::source_count()` parameters, the per-element decode reads `PlanarPlan` off
/// `(weight_row, k)`. `out_total` is `len(out)` (`M == 1` gives `rows == blocks`, so `out`'s
/// `[blocks, out_per_block]` flattens to exactly the weight's true row count); an indexed table's `out`
/// is `[M, N]`, so its decode reads `N` from the metadata instead, and each source is read relative to the
/// selected expert's slab (hoisted once per lane before the `K` loop).
#[expect(
    clippy::too_many_arguments,
    reason = "planar Gemv front end takes body name, format, launch, known K, slab strides, row divisor, epilogue, optional prologue, row mode, conversions, and LDS cap"
)]
fn contraction_gemv_planar(
    name: &str,
    format: WeightFormat,
    launch: GemvLaunch,
    k_known: Option<usize>,
    slab_strides: &[u32],
    act_row_divisor: usize,
    epilogue: Option<&Epilogue>,
    prologue: Option<&GemvPrologue>,
    rows: PackedRows,
    conversions: RoundingConversions,
    lds_bytes: u32,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    let plan = PlanarPlan::of(&descriptor)?.on(conversions).with_k(k_known);
    let n = plan.source_count();
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let mut params = vec![ld(Ty::Unit, false)];
    let (pro_lanes, pro_lds, activation) = match prologue {
        Some(pro) => {
            let k_val = k_known.unwrap_or(pro.kernel.n_cols);
            let p_lanes = pro.validate(k_val, launch.width, "packed_contraction")?;
            let existing_arrays = if launch.lanes_per_col() == 1 {
                0
            } else {
                launch.rows
            };
            let lds = pro.plan_lds(
                existing_arrays,
                launch.width,
                lds_bytes,
                "packed_contraction",
            )?;
            GemvPrologue::push_leaf_params(&p_lanes, &mut params);
            let act = ActivationSource::Lds(lds.act_array);
            (Some(p_lanes), Some(lds), act)
        }
        None => {
            params.push(ld(slice_f32(false), false));
            (None, None, ActivationSource::Global(local(1)))
        }
    };
    let ids_local = (rows == PackedRows::Indexed).then(|| {
        let id_l = local(params.len() as u32);
        params.push(ld(slice_dtype(Ty::I32, false), false));
        id_l
    });
    let words_start = params.len() as u32;
    for _ in 0..n {
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    let leaves_start = params.len() as u32;
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let out = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let param_count = (params.len() - 1) as u32;
    let al = Alloc::new(params);
    let words: Vec<Local> = (0..n as u32).map(|idx| local(words_start + idx)).collect();
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(leaves_start + j as u32))
        .collect();
    let selection = ids_local.map(|ids| ExpertRows {
        ids,
        metadata,
        slab_strides,
    });
    let plain: Vec<Source> = words.iter().copied().map(Source::plain).collect();
    let read = PlanarGemvRead {
        plan: &plan,
        words,
        plain,
        selection,
        act_row_divisor,
        selected: None,
        selected_sources: Vec::new(),
    };
    let pro_emit = match (prologue, &pro_lanes, pro_lds) {
        (Some(pro), Some(p_lanes), Some(lds)) => Some(GemvPrologueEmit {
            prologue: pro,
            lanes: p_lanes,
            lds,
        }),
        _ => None,
    };
    gemv_body(
        name,
        GemvParams {
            al,
            count: param_count,
            activation,
            prologue: pro_emit,
            metadata,
            out,
        },
        launch.with_known_k(k_known),
        conversions,
        epilogue.map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        read,
    )
}

/// `out[row, col] = sum over k of activation[row, k] * decode(weight_row(row, col), k)`, `M > 1`:
/// [`Schedule::RegisterTiled`], the block-diagonal loop nest of [`tiled_body`] over `format`'s
/// descriptor-driven decode, with `epilogue` applied to each output before its store (the shared tiled epilogue
/// the dense and indexed schedules run). A workgroup cooperatively stages one activation tile and one decoded
/// weight tile into LDS per K round (each lane decodes `slots` weight elements through [`DecodePlan`] or
/// [`PlanarPlan`], never a per-format unpack) and every lane accumulates a register tile of the output; the tile
/// geometry, masks and fold-aware grid are [`tiled_body`]'s. Params `(activation, words.., epilogue leaves..,
/// metadata, out)` - activation first, matching `OpKind::PackedContraction`'s own operand order; a block-storage
/// format has one `words` source, a planar one `PlanarPlan::source_count()`.
fn contraction_register_tiled(
    name: &str,
    format: WeightFormat,
    launch: TiledLaunch,
    k: usize,
    epilogue: Option<&Epilogue>,
    read: ProductRead,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    let (source_count, block_plan, planar_plan) = match descriptor.storage {
        OperandStorage::Planar(_) => {
            let plan = PlanarPlan::of(&descriptor)?.on(conversions).with_k(Some(k));
            (plan.source_count(), None, Some(plan))
        }
        _ => (1, Some(DecodePlan::of(&descriptor)?.on(conversions)), None),
    };
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let store = epilogue.and_then(Epilogue::store);
    let mut params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(stored_ty(read.activation_stored), false), false),
    ];
    for _ in 0..source_count {
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_dtype(stored_ty(store), true), true));
    let sources: Vec<Source> = (0..source_count as u32)
        .map(|idx| Source::plain(local(2 + idx)))
        .collect();
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(2 + (source_count + j) as u32))
        .collect();
    let spec = TiledBody {
        name,
        params,
        activation: local(1),
        metadata: local(2 + (source_count + leaf_count) as u32),
        out: local(3 + (source_count + leaf_count) as u32),
        epilogue: epilogue.map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        grouped: None,
        read,
    };
    let mut body = match (&block_plan, &planar_plan) {
        (Some(plan), _) => tiled_body(
            spec,
            launch,
            TiledWeight::Rows(&mut |e, _step, row, k0, count, k, _weight_rows| {
                plan.emit_run(e, sources[0], row, k0, count, k)
            }),
        ),
        (None, Some(plan)) => tiled_body(
            spec,
            launch,
            TiledWeight::Rows(&mut |e, _step, row, k0, count, k, weight_rows| {
                plan.emit_run(
                    e,
                    PlanarRow {
                        src: &sources,
                        o: row,
                        k_total: k,
                        out_total: weight_rows,
                    },
                    k0,
                    count,
                )
            }),
        ),
        (None, None) => unreachable!("a storage is block or planar"),
    };
    if let Some(plan) = &block_plan {
        body.constant_tables = plan.constant_tables();
    }
    Ok(body)
}

#[cfg(test)]
mod tile_size_tests {
    use super::*;
    use crate::TileSize;

    /// Card 658: `TileSize::new` no longer takes a `blocks` argument (the tiled body now serves any
    /// block count, `tiled_body`'s per-block grid doc) - a zero tile is the only refusal left.
    /// Mutation: dropping the `tile == 0` check turns this red.
    #[test]
    fn a_tiled_schedule_refuses_only_a_zero_tile() {
        assert_eq!(TileSize::new(8).map(TileSize::get), Ok(8));
        assert!(matches!(
            TileSize::new(0),
            Err(KernelGenError::BelowMinimum { .. })
        ));
        assert_eq!(format!("{:?}", TileSize(8)), "8");
    }

    /// SC-002 (POOT-1754): `Blocks(b > 1)` packed contractions with a closed-diamond `silu` epilogue
    /// execute cleanly and match the CPU oracle on both `M = 1` (`Schedule::Gemv`) and `M > 1`
    /// (`Schedule::RegisterTiled`), for both block-32 (`Q8_0`) and K-quant (`Q4_K`) formats.
    #[test]
    fn packed_blocks_gt1_silu_epilogue_matches_cpu_oracle_on_gemv_and_tiled() {
        use poot_kernel_ir::interp::{Buffer, run};
        use poot_kernel_ir::test_support::workgroups_covering;
        use poot_kernel_ir::{BinOp, MathOp, UnOp};

        use crate::contraction::{Epilogue, EpilogueInput as In, EpilogueStep as Step};
        use crate::fused::FusedScalarOp as Op;
        use crate::packed::fixtures::{
            GEMV_SCHEDULES, assert_close, contraction_fixture, pack_words, register_tiled,
        };
        use crate::{FloatOp, PackedRows};

        let silu_epilogue = |out_shape: Vec<usize>| Epilogue {
            dt: Ty::F32,
            out_shape,
            leaves: Vec::new(),
            steps: vec![
                Step {
                    op: FloatOp::new(Op::Unary(UnOp::Neg)).unwrap(),
                    inputs: vec![In::Head],
                },
                Step {
                    op: FloatOp::new(Op::Math(MathOp::Exp)).unwrap(),
                    inputs: vec![In::Step(0)],
                },
                Step {
                    op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                    inputs: vec![In::Step(1), In::Lit(1.0)],
                },
                Step {
                    op: FloatOp::new(Op::Binary(BinOp::Div)).unwrap(),
                    inputs: vec![In::Head, In::Step(2)],
                },
            ],
            output: In::Step(3),
        };
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let blocks = 4usize;
        let out_per_block = 12usize;

        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            // M = 1 (Gemv) with Blocks(4) + silu epilogue across every Gemv schedule.
            let (k, bytes, activation, head) =
                contraction_fixture(format, blocks, 1, out_per_block);
            let activation: Vec<f32> = activation.iter().map(|v| v * 0.02).collect();
            let expected: Vec<f32> = head.iter().map(|v| silu(v * 0.02)).collect();
            let epilogue = silu_epilogue(vec![blocks, 1, out_per_block]);
            let words = pack_words(&bytes);
            for (index, schedule) in GEMV_SCHEDULES.into_iter().enumerate() {
                let body = packed_contraction(
                    &format!("blocks4_gemv_silu_{format:?}_{index}"),
                    format,
                    schedule,
                    &[],
                    Some(&epilogue),
                    PackedRows::Blocks,
                    TiledRead {
                        precision: poot_graph_ir::OperandPrecision::Exact,
                        activation_stored: None,
                        conversions: RoundingConversions::NONE,
                    },
                    65_536,
                )
                .unwrap_or_else(|e| panic!("{format:?} gemv {index}: {e}"));
                body.verify().expect("gemv blocks>1 silu body verifies");
                let mut buffers = [
                    Buffer::from_f32s(&activation),
                    Buffer::from_u32s(&words),
                    Buffer::from_u32s(&[k as u32, out_per_block as u32]),
                    Buffer::from_f32s(&vec![0.0; blocks * out_per_block]),
                ];
                run(
                    &body,
                    workgroups_covering(&body, schedule.grid_threads(blocks, 1, out_per_block)),
                    &mut buffers,
                )
                .unwrap_or_else(|e| panic!("{format:?} gemv interp: {e}"));
                assert_close(
                    format,
                    "blocks=4 gemv silu",
                    &buffers[3].to_f32s().unwrap(),
                    &expected,
                );
            }

            // M > 1 (RegisterTiled) with Blocks(4) + silu epilogue.
            let m_per_block = 5usize;
            let (k, bytes, activation, head) =
                contraction_fixture(format, blocks, m_per_block, out_per_block);
            let activation: Vec<f32> = activation.iter().map(|v| v * 0.02).collect();
            let expected: Vec<f32> = head.iter().map(|v| silu(v * 0.02)).collect();
            let epilogue = silu_epilogue(vec![blocks, m_per_block, out_per_block]);
            let schedule = register_tiled(2, 32);
            let meta = [k as u32, out_per_block as u32, m_per_block as u32, 0, 0];
            let body = packed_contraction(
                &format!("blocks4_tiled_silu_{format:?}"),
                format,
                schedule,
                &meta[..2],
                Some(&epilogue),
                PackedRows::Blocks,
                TiledRead {
                    precision: poot_graph_ir::OperandPrecision::Exact,
                    activation_stored: None,
                    conversions: RoundingConversions::NONE,
                },
                65_536,
            )
            .unwrap_or_else(|e| panic!("{format:?} tiled: {e}"));
            body.verify().expect("tiled blocks>1 silu body verifies");
            let words = pack_words(&bytes);
            let mut buffers = [
                Buffer::from_f32s(&activation),
                Buffer::from_u32s(&words),
                Buffer::from_u32s(&meta),
                Buffer::from_f32s(&vec![0.0; blocks * m_per_block * out_per_block]),
            ];
            run(
                &body,
                workgroups_covering(
                    &body,
                    schedule.grid_threads(blocks, m_per_block, out_per_block),
                ),
                &mut buffers,
            )
            .unwrap_or_else(|e| panic!("{format:?} tiled interp: {e}"));
            assert_close(
                format,
                "blocks=4 tiled silu",
                &buffers[3].to_f32s().unwrap(),
                &expected,
            );
        }
    }

    /// POOT-1339 Option A (KIR interpreter, model-free): `PackedContraction { rows: Blocks }` (`blocks = 1` and
    /// `blocks = 2`, `Q8_0` and `Q4_K`) reading narrowed `f16`/`bf16` activations and storing through a narrow
    /// epilogue matches the CPU oracle and the wide f32-activation narrowed body on both `FragmentTiled` and
    /// `RegisterTiled` schedules; `M == 1` (`Schedule::Gemv`) refuses narrowed activations and narrow stores while
    /// exact `M == 1` Gemv matches the CPU oracle.
    #[test]
    fn packed_blocks_narrow_activation_and_store_match_cpu_oracle() {
        use poot_graph_ir::{FragmentDtype, OperandPrecision};
        use poot_kernel_ir::interp::{Buffer, run};
        use poot_kernel_ir::test_support::workgroups_covering;
        use poot_target::{
            DeviceCaps, FragmentConfig, FragmentLayout, LaneMap, MatrixUnits, Queried,
            SubgroupSupport,
        };

        use crate::contraction::{
            Epilogue, EpilogueInput, EpilogueStep, RegisterTiling, TiledShape,
        };
        use crate::fused::FusedScalarOp;
        use crate::packed::fixtures::{
            GEMV_SCHEDULES, assert_close, contraction_fixture, pack_words, register_tiled,
        };
        use crate::{FloatOp, PackedRows};

        let mut caps = DeviceCaps::rocm_default();
        caps.matrix_units = Queried::Known(MatrixUnits::of([
            FragmentConfig::m16n16k16(
                FragmentDtype::F16,
                FragmentLayout::Declared(LaneMap::Rdna3),
                32,
                FragmentConfig::ANY_WAVES,
                Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
            ),
            FragmentConfig::m16n16k16(
                FragmentDtype::Bf16,
                FragmentLayout::Declared(LaneMap::Rdna3),
                32,
                FragmentConfig::ANY_WAVES,
                Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
            ),
        ]));
        caps.subgroup = Queried::Known(SubgroupSupport::Present {
            min_size: 32,
            max_size: 32,
        });

        let narrow_epilogue = |dtype: FragmentDtype, out_shape: Vec<usize>| Epilogue {
            dt: Ty::F32,
            out_shape,
            leaves: Vec::new(),
            steps: vec![EpilogueStep {
                op: FloatOp::new(FusedScalarOp::Narrow(dtype))
                    .expect("a narrowing has an f32 form"),
                inputs: vec![EpilogueInput::Head],
            }],
            output: EpilogueInput::Step(0),
        };

        // M == 1 Gemv refuses narrowed activation storage and narrow epilogue store, while exact M == 1 matches oracle.
        for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
            let err_act = packed_contraction(
                "gemv_narrow_act",
                WeightFormat::Q8_0,
                GEMV_SCHEDULES[0],
                &[64, 8],
                None,
                PackedRows::Blocks,
                TiledRead {
                    precision: OperandPrecision::Exact,
                    activation_stored: Some(dtype),
                    conversions: RoundingConversions::NONE,
                },
                caps.lds_bytes,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err_act,
                    KernelGenError::Unsupported {
                        request: "packed_contraction",
                        ..
                    }
                ),
                "Gemv must refuse narrow activation {dtype:?}: {err_act}"
            );
            let ep = narrow_epilogue(dtype, vec![1, 8]);
            let err_store = packed_contraction(
                "gemv_narrow_store",
                WeightFormat::Q8_0,
                GEMV_SCHEDULES[0],
                &[64, 8],
                Some(&ep),
                PackedRows::Blocks,
                TiledRead {
                    precision: OperandPrecision::Exact,
                    activation_stored: None,
                    conversions: RoundingConversions::NONE,
                },
                caps.lds_bytes,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err_store,
                    KernelGenError::Unsupported {
                        request: "packed_contraction",
                        ..
                    }
                ),
                "Gemv must refuse narrow store {dtype:?}: {err_store}"
            );
        }

        // Exact M == 1 Gemv parity against CPU oracle.
        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            let (k, bytes, activation, expected) = contraction_fixture(format, 2, 1, 12);
            let words = pack_words(&bytes);
            let schedule = GEMV_SCHEDULES[1];
            let body = packed_contraction(
                &format!("exact_m1_{format:?}"),
                format,
                schedule,
                &[k as u32, 12],
                None,
                PackedRows::Blocks,
                TiledRead {
                    precision: OperandPrecision::Exact,
                    activation_stored: None,
                    conversions: RoundingConversions::NONE,
                },
                caps.lds_bytes,
            )
            .unwrap();
            let mut buffers = [
                Buffer::from_f32s(&activation),
                Buffer::from_u32s(&words),
                Buffer::from_u32s(&[k as u32, 12]),
                Buffer::from_f32s(&[0.0; 24]),
            ];
            run(
                &body,
                workgroups_covering(&body, schedule.grid_threads(2, 1, 12)),
                &mut buffers,
            )
            .unwrap();
            assert_close(
                format,
                "exact m=1 gemv",
                &buffers[3].to_f32s().unwrap(),
                &expected,
            );
        }

        // M > 1 narrowed activation + narrow store on both RegisterTiled and FragmentTiled, blocks = 1 and 2.
        for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
            for blocks in [1usize, 2] {
                let (m_per_block, out_per_block) = (17usize, 19usize);
                let (k, bytes, raw_act, _) =
                    contraction_fixture(format, blocks, m_per_block, out_per_block);
                // Perturb activations so they are not already exact in f16/bf16.
                let activation: Vec<f32> = raw_act
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v * 0.1 + (i % 11) as f32 * 1.13e-3)
                    .collect();
                let words = pack_words(&bytes);
                let out_shape = if blocks == 1 {
                    vec![m_per_block, out_per_block]
                } else {
                    vec![blocks, m_per_block, out_per_block]
                };

                for dtype in [FragmentDtype::F16, FragmentDtype::Bf16] {
                    let precision = OperandPrecision::Narrow(dtype);
                    let half_ty = match dtype {
                        FragmentDtype::F16 => Ty::F16,
                        FragmentDtype::Bf16 => Ty::BF16,
                    };
                    let epilogue = narrow_epilogue(dtype, out_shape.clone());
                    let shape = TiledShape {
                        blocks,
                        m_per_block,
                        out_per_block,
                        k,
                        layout: WeightLayout::Nk,
                        rows: crate::TiledRows::Dense,
                        narrowed: Some(dtype),
                        weight: StagedWeight::Packed(format),
                        activation_stored: Some(dtype),
                    };
                    let fragment_schedule = RegisterTiling::choose(shape, &caps).schedule();
                    assert!(
                        matches!(fragment_schedule, Schedule::FragmentTiled { .. }),
                        "{format:?} {dtype:?}: expected FragmentTiled, got {fragment_schedule:?}"
                    );

                    // Verify FragmentTiled body IR: narrowed param/out types, valid KIR, and strictly fewer
                    // statements than the f32-activation body (activation rounding eliminated).
                    let wide_frag = packed_contraction(
                        "wide_frag",
                        format,
                        fragment_schedule,
                        &[k as u32, out_per_block as u32],
                        None,
                        PackedRows::Blocks,
                        TiledRead {
                            precision,
                            activation_stored: None,
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    let narrow_frag = packed_contraction(
                        "narrow_frag",
                        format,
                        fragment_schedule,
                        &[k as u32, out_per_block as u32],
                        Some(&epilogue),
                        PackedRows::Blocks,
                        TiledRead {
                            precision,
                            activation_stored: Some(dtype),
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    narrow_frag
                        .verify()
                        .expect("narrow FragmentTiled body verifies");
                    assert_eq!(
                        narrow_frag.local_ty(local(1)),
                        &slice_dtype(half_ty.clone(), false),
                        "{format:?} {dtype:?}: FragmentTiled activation param must be {half_ty:?}"
                    );
                    assert_eq!(
                        narrow_frag.local_ty(local(narrow_frag.param_count)),
                        &slice_dtype(half_ty.clone(), true),
                        "{format:?} {dtype:?}: FragmentTiled out param must be {half_ty:?}"
                    );
                    let stmt_count =
                        |b: &Body| -> usize { b.blocks.iter().map(|bb| bb.statements.len()).sum() };
                    // Compare without epilogue so only the activation staging path differs.
                    let narrow_frag_no_ep = packed_contraction(
                        "narrow_frag_no_ep",
                        format,
                        fragment_schedule,
                        &[k as u32, out_per_block as u32],
                        None,
                        PackedRows::Blocks,
                        TiledRead {
                            precision,
                            activation_stored: Some(dtype),
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    narrow_frag_no_ep
                        .verify()
                        .expect("narrow FragmentTiled (no epilogue) verifies");
                    assert!(
                        stmt_count(&narrow_frag_no_ep) < stmt_count(&wide_frag),
                        "{format:?} {dtype:?}: narrow activation should eliminate per-element activation rounding ({} vs {})",
                        stmt_count(&narrow_frag_no_ep),
                        stmt_count(&wide_frag),
                    );

                    // Execute RegisterTiled in the KIR interpreter against the wide body and CPU oracle.
                    let schedule = register_tiled(2, k);
                    let wide = packed_contraction(
                        "wide",
                        format,
                        schedule,
                        &[k as u32, out_per_block as u32],
                        None,
                        PackedRows::Blocks,
                        TiledRead {
                            precision,
                            activation_stored: None,
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    let narrow = packed_contraction(
                        "narrow",
                        format,
                        schedule,
                        &[k as u32, out_per_block as u32],
                        Some(&epilogue),
                        PackedRows::Blocks,
                        TiledRead {
                            precision,
                            activation_stored: Some(dtype),
                            conversions: caps.rounding_conversions,
                        },
                        caps.lds_bytes,
                    )
                    .unwrap();
                    narrow.verify().expect("narrow packed blocks body verifies");

                    let (tile_rows, tile_cols) = schedule.output_tile().unwrap();
                    let tiles = blocks
                        * m_per_block.div_ceil(tile_rows)
                        * out_per_block.div_ceil(tile_cols);
                    let meta = [
                        k as u32,
                        out_per_block as u32,
                        m_per_block as u32,
                        tiles as u32,
                        0,
                    ];
                    let total_out = blocks * m_per_block * out_per_block;

                    let mut wide_bufs = [
                        Buffer::from_f32s(&activation),
                        Buffer::from_u32s(&words),
                        Buffer::from_u32s(&meta),
                        Buffer::from_f32s(&vec![0.0; total_out]),
                    ];
                    run(&wide, [tiles as u32, 1, 1], &mut wide_bufs).unwrap();
                    let want = wide_bufs[3].to_f32s().unwrap();

                    let mut narrow_bufs = [
                        Buffer::from_halves(half_ty.clone(), &activation),
                        Buffer::from_u32s(&words),
                        Buffer::from_u32s(&meta),
                        Buffer::from_halves(half_ty.clone(), &vec![0.0; total_out]),
                    ];
                    run(&narrow, [tiles as u32, 1, 1], &mut narrow_bufs).unwrap();
                    let got = narrow_bufs[3].to_halves().unwrap();

                    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            poot_eval::round_to_fragment(dtype, *w).to_bits(),
                            "{format:?} blocks={blocks} {dtype:?} {schedule:?} out[{idx}]: {g} vs rounded({w})"
                        );
                    }
                }
            }
        }
    }
}
