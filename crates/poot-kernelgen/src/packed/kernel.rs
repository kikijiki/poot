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
use super::indexed::ExpertRows;
use super::planar::{PlanarPlan, PlanarRow};
use super::source::Source;
use crate::KernelGenError;
use crate::PackedRows;
use crate::contraction::{
    BoundEpilogue, Epilogue, GemvActivation, GemvBodyCost, GemvLaunch, GemvParams, GemvRows,
    LoadDepth, Phased, RunAt, Schedule, StagedWeight, TiledBody, TiledExtents, TiledLaunch,
    TiledWeight, gemv_body, tiled_body,
};
use crate::emit::{Emit, bin, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLayout, elem, guard, ld, local, slice_dtype, slice_f32};
use crate::precision::{ProductRead, require_exact};
use poot_graph_ir::OperandPrecision;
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
            None,
            PackedRows::Blocks,
            caps.rounding_conversions,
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

/// The packed operand load of a [`crate::ContractionSpec`]: `format`'s descriptor-driven decode served to
/// `schedule`'s loop nest, with `epilogue` applied to each output element's sum before its store. Both the
/// Gemv and the block-diagonal register-tiled schedule carry an epilogue (its leaves ride between the weight
/// sources and the metadata) for any block count (`b >= 1`). `rows` says how output rows meet weight rows: an
/// [`PackedRows::Indexed`] table is a Gemv (decode, per-row ids) or the register-tiled schedule over the rows
/// grouped by expert (prefill), both with an epilogue. `meta` is the request's metadata; a tiled body reads its
/// extents from it ([`TiledExtents::of_meta`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the format, schedule, rows and epilogue of one body, and how it rounds"
)]
pub(crate) fn packed_contraction(
    name: &str,
    format: WeightFormat,
    schedule: Schedule,
    meta: &[u32],
    epilogue: Option<&Epilogue>,
    rows: PackedRows,
    precision: OperandPrecision,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    const GENERATOR: &str = "packed_contraction";
    if let Some(epilogue) = epilogue {
        epilogue.require_f32("packed_contraction")?;
        epilogue.refuse_narrow_store("packed_contraction")?;
    }
    // A packed weight is decoded to f32 inside the nest, so a narrowed precision rounds it: decoded
    // directly to the fragment dtype through the device's rounding (POOT-1458).
    let read = ProductRead::decoded(precision, conversions);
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
            contraction_gemv(
                name,
                format,
                GemvLaunch::new(width, cols, unroll, activation, lane_rows, depth)?,
                epilogue,
                rows,
                conversions,
            )
        }
        Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. }
            if rows == PackedRows::Indexed =>
        {
            super::indexed::indexed_register_tiled(
                name,
                format,
                TiledLaunch::of(
                    schedule,
                    WeightLayout::Nk,
                    precision,
                    TiledExtents::of_meta(GENERATOR, meta)?,
                )?,
                epilogue,
                read,
                conversions,
            )
        }
        Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
            contraction_register_tiled(
                name,
                format,
                TiledLaunch::of(
                    schedule,
                    WeightLayout::Nk,
                    precision,
                    TiledExtents::of_meta(GENERATOR, meta)?,
                )?,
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
fn contraction_gemv(
    name: &str,
    format: WeightFormat,
    launch: GemvLaunch,
    epilogue: Option<&Epilogue>,
    rows: PackedRows,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    if let OperandStorage::Planar(_) = descriptor.storage {
        return contraction_gemv_planar(name, format, launch, epilogue, rows, conversions);
    }
    let plan = DecodePlan::of(&descriptor)?.on(conversions);
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let lead = rows.leading_params();
    let mut params = vec![ld(Ty::Unit, false), ld(slice_f32(false), false)];
    if rows == PackedRows::Indexed {
        params.push(ld(slice_dtype(Ty::I32, false), false));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_f32(true), true));
    let al = Alloc::new(params);
    let activation = local(1);
    let words = local(lead);
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(lead + 1 + j as u32))
        .collect();
    let (metadata, out) = (
        local(lead + 1 + leaf_count as u32),
        local(lead + 2 + leaf_count as u32),
    );
    let selection = (rows == PackedRows::Indexed).then(|| ExpertRows {
        ids: local(2),
        metadata,
    });
    // An indexed run first selects its row's expert slab (the id read, carried with the run's state), then loads and
    // decodes against the slab; a plain run is the weight's own.
    let read = Phased {
        load: |e: &mut Emit, at: RunAt| match selection {
            Some(selection) => {
                let selected = selection.select(e, at.row, 1);
                let mut loaded = vec![selected.weight_row, selected.poison, selected.slab_bit(0)];
                loaded.extend(plan.emit_run_load(
                    e,
                    selected.source(0, words),
                    selected.weight_row,
                    at.k0,
                    at.count,
                    at.k,
                ));
                loaded
            }
            None => plan.emit_run_load(e, Source::plain(words), at.row, at.k0, at.count, at.k),
        },
        decode: |e: &mut Emit, at: RunAt, loaded: &[Local]| match selection {
            Some(_) => {
                let (row, poison, slab_bit) = (loaded[0], loaded[1], loaded[2]);
                let src = Source {
                    words,
                    slab_bit: Some(slab_bit),
                };
                let decoded =
                    plan.emit_run_decode(e, src, (row, at.k0), at.count, at.k, &loaded[3..]);
                poisoned(e, decoded, Some(poison))
            }
            None => plan.emit_run_decode(
                e,
                Source::plain(words),
                (at.row, at.k0),
                at.count,
                at.k,
                loaded,
            ),
        },
    };
    let mut body = gemv_body(
        name,
        GemvParams {
            al,
            count: lead + 2 + leaf_count as u32,
            activation,
            metadata,
            out,
        },
        launch,
        conversions,
        epilogue.map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        read,
    );
    body.constant_tables = plan.constant_tables();
    Ok(body)
}

/// `values` with `poison` (`0.0` or NaN, [`ExpertRows`]) added to the first, so an invalid expert id makes the
/// whole column NaN; `values` unchanged for a contraction with no row selection.
fn poisoned(e: &mut Emit, mut values: Vec<Local>, poison: Option<Local>) -> Vec<Local> {
    if let (Some(poison), Some(first)) = (poison, values.first_mut()) {
        *first = bin(e, Ty::F32, BinOp::Add, copy(*first), copy(poison));
    }
    values
}

/// [`contraction_gemv`]'s planar front end (card 542c): the same schedule, `words` becomes
/// `PlanarPlan::source_count()` parameters, the per-element decode reads `PlanarPlan` off
/// `(weight_row, k)`. `out_total` is `len(out)` (`M == 1` gives `rows == blocks`, so `out`'s
/// `[blocks, out_per_block]` flattens to exactly the weight's true row count); an indexed table's `out`
/// is `[M, N]`, so its decode reads `N` from the metadata instead, and each source is read relative to the
/// selected expert's slab.
fn contraction_gemv_planar(
    name: &str,
    format: WeightFormat,
    launch: GemvLaunch,
    epilogue: Option<&Epilogue>,
    rows: PackedRows,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    let plan = PlanarPlan::of(&descriptor)?.on(conversions);
    let n = plan.source_count();
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => epilogue.lanes("packed_contraction")?,
        None => Vec::new(),
    };
    let lead = rows.leading_params();
    let mut params = vec![ld(Ty::Unit, false), ld(slice_f32(false), false)];
    if rows == PackedRows::Indexed {
        params.push(ld(slice_dtype(Ty::I32, false), false));
    }
    for _ in 0..n {
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_f32(true), true));
    let al = Alloc::new(params);
    let activation = local(1);
    let words: Vec<Local> = (0..n as u32).map(|idx| local(lead + idx)).collect();
    let leaves: Vec<Local> = (0..leaf_count)
        .map(|j| local(lead + (n + j) as u32))
        .collect();
    let metadata = local(lead + (n + leaf_count) as u32);
    let out = local(lead + 1 + (n + leaf_count) as u32);
    let selection = (rows == PackedRows::Indexed).then(|| ExpertRows {
        ids: local(2),
        metadata,
    });
    // An indexed run first selects its row's expert slab (the id read and one slab offset per source, carried with the
    // run's state), then loads and decodes against the slabs; a plain run is the weight's own. The run's own loads
    // (`PlanarPlan::emit_run_load`: the scale it shares and the field of codes it slices) are what a deeper pipeline
    // issues ahead; a run that reads per element carries nothing and decodes where it is used.
    let plain: Vec<Source> = words.iter().copied().map(Source::plain).collect();
    let read = Phased {
        load: |e: &mut Emit, at: RunAt| match selection {
            Some(selection) => {
                let selected = selection.select(e, at.row, n);
                let sources: Vec<Source> = words
                    .iter()
                    .enumerate()
                    .map(|(index, &words)| selected.source(index, words))
                    .collect();
                let mut loaded = vec![selected.weight_row, selected.out_rows, selected.poison];
                loaded.extend((0..n).map(|index| selected.slab_bit(index)));
                loaded.extend(plan.emit_run_load(
                    e,
                    PlanarRow {
                        src: &sources,
                        o: selected.weight_row,
                        k_total: at.k,
                        out_total: selected.out_rows,
                    },
                    at.k0,
                    at.count,
                ));
                loaded
            }
            None => plan.emit_run_load(
                e,
                PlanarRow {
                    src: &plain,
                    o: at.row,
                    k_total: at.k,
                    out_total: at.out_total,
                },
                at.k0,
                at.count,
            ),
        },
        decode: |e: &mut Emit, at: RunAt, loaded: &[Local]| match selection {
            Some(_) => {
                let (row, out_rows, poison) = (loaded[0], loaded[1], loaded[2]);
                let sources: Vec<Source> = words
                    .iter()
                    .zip(&loaded[3..3 + n])
                    .map(|(&words, &slab_bit)| Source {
                        words,
                        slab_bit: Some(slab_bit),
                    })
                    .collect();
                let decoded = plan.emit_run_decode(
                    e,
                    PlanarRow {
                        src: &sources,
                        o: row,
                        k_total: at.k,
                        out_total: out_rows,
                    },
                    at.k0,
                    at.count,
                    &loaded[3 + n..],
                );
                poisoned(e, decoded, Some(poison))
            }
            None => plan.emit_run_decode(
                e,
                PlanarRow {
                    src: &plain,
                    o: at.row,
                    k_total: at.k,
                    out_total: at.out_total,
                },
                at.k0,
                at.count,
                loaded,
            ),
        },
    };
    Ok(gemv_body(
        name,
        GemvParams {
            al,
            count: lead + 1 + (n + leaf_count) as u32,
            activation,
            metadata,
            out,
        },
        launch,
        conversions,
        epilogue.map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &leaves,
            lanes: &lanes,
        }),
        read,
    ))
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
    epilogue: Option<&Epilogue>,
    read: ProductRead,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let descriptor = format.descriptor();
    let (source_count, block_plan, planar_plan) = match descriptor.storage {
        OperandStorage::Planar(_) => {
            let plan = PlanarPlan::of(&descriptor)?.on(conversions);
            (plan.source_count(), None, Some(plan))
        }
        _ => (1, Some(DecodePlan::of(&descriptor)?.on(conversions)), None),
    };
    let leaf_count = epilogue.map_or(0, Epilogue::leaf_count);
    let lanes = match epilogue {
        Some(epilogue) => {
            epilogue.refuse_narrow_store("packed_contraction")?;
            epilogue.lanes("packed_contraction")?
        }
        None => Vec::new(),
    };
    let mut params = vec![ld(Ty::Unit, false), ld(slice_f32(false), false)];
    for _ in 0..source_count {
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    if let Some(epilogue) = epilogue {
        params.extend(lanes.iter().map(|&lane| epilogue.leaf_param(lane)));
    }
    params.push(ld(slice_dtype(Ty::U32, false), false));
    params.push(ld(slice_f32(true), true));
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
                    OperandPrecision::Exact,
                    RoundingConversions::NONE,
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
                OperandPrecision::Exact,
                RoundingConversions::NONE,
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
}
