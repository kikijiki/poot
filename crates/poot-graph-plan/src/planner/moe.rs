//! MoE equation planning: the indexed matmul (with its fused gate-weighting epilogue), the ArgTopK rank
//! inversion and the expert grouping of the routed rows.

use super::matmul::{TiledDispatch, planned_dispatches, register_tiled_launch};
use super::{
    Capability, ContractionHead, ContractionSpec, DType, Eqn, KernelRequest, OpKind, PlanError,
    Planned, TopKSpec, ValueId, kg, matmul, value_ids,
};
use crate::planner::{GraphTables, PlanCtx, StorageDtypes, finalize};
use crate::predicates::Views;
use crate::predicates::{
    IndexedRows, LayoutDemand, gemv_wins, indexed_gemv_in, indexed_matmul_lowers, view_source,
};
use crate::refusal::Site;
use crate::types::{Binding, ScratchDecl, ScratchId, Sink, Source};
use poot_target::{Backend, BufferStorage, DeviceCaps};

/// Whether this family lowers these storage dtypes: the indexed matmul and the rank inversion are f32/i32
/// bodies (`indexed_matmul_lowers`), so a 2-byte float or a packed E4M3FN payload is refused by name.
pub(super) fn admits_dtypes(dtypes: StorageDtypes) -> Result<(), Capability> {
    dtypes.refuse_unwired()
}

/// What this family needs of the layout it reads operand `position` (the value `value`) through. The indexed
/// contraction reads its stacked weight (operand 1 only) strided, so a `Transpose` of the stack is never
/// materialized; the weight is read in place only where it is read once. As the activation, the ids or an
/// epilogue leaf it is read flat, and so is everything `ArgTopK` and the expert grouping read.
pub(super) fn layout_demand(eqn: &Eqn, position: usize, value: ValueId) -> LayoutDemand {
    match &eqn.op {
        OpKind::IndexedMatMul { .. }
        | OpKind::ContractionEpilogue {
            head: ContractionHead::Indexed { .. },
            ..
        } if position == 1 && value_ids(eqn).iter().filter(|&&v| v == value).count() == 1 => {
            LayoutDemand::IndexedWeight
        }
        _ => LayoutDemand::Dense,
    }
}

/// Plan one MoE-family equation (IndexedMatMul, its `ContractionEpilogue`, or ArgTopK).
pub(super) fn plan(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_numel,
        views,
        ..
    } = *ctx;
    let site = ctx.site(backend);
    let shape = |vid: ValueId| g.aval(vid).shape.clone();
    let ids = value_ids(eqn);
    let mut planned = match &eqn.op {
        // card 088: x[M,K], W[E,K,N], idx[M] -> [M,N]; each row reads its own expert's slab in-kernel. With a
        // routed gate weighting fused behind it (`ContractionEpilogue`), the epilogue runs over each sum.
        OpKind::IndexedMatMul { .. } => plan_indexed(site, g, eqn, backend, views, caps, None)?,
        OpKind::ContractionEpilogue {
            head: head @ ContractionHead::Indexed { .. },
            prologue: _,
            region,
        } => {
            let epilogue = matmul::epilogue_of(
                site,
                ctx,
                head.operands(),
                region,
                // Only the dense tiled body stores a narrowed output (POOT-1448).
                poot_target::TwoByteFloats::NONE,
            )?;
            plan_indexed(site, g, eqn, backend, views, caps, Some(epilogue))?
        }
        OpKind::ArgTopK { k } => {
            // Workgroup-parallel batched rank inversion: one workgroup per row stages chunks of
            // `rank` in LDS (`min(e, 256) * 4` bytes) and extracts the `k` indices in parallel.
            let rank_shape = shape(ids[0]);
            let Some(&e) = rank_shape.last() else {
                return Err(site.refuse(Capability::OperandRank {
                    value: ids[0],
                    rank: 0,
                    min: 1,
                }));
            };
            let fits_wide = caps.max_workgroup_size[0] as usize >= 256
                && caps.max_workgroup_invocations as usize >= 256;
            let workgroup = if e > kg::Workgroup::NARROW_LANES && fits_wide {
                kg::Workgroup::Wide
            } else {
                kg::Workgroup::Narrow
            };
            Planned::generated(
                site,
                KernelRequest::TopK(TopKSpec {
                    e,
                    k: *k,
                    numel: out_numel,
                    workgroup,
                }),
                backend,
                caps,
            )?
        }
        OpKind::ExpertGroup { experts, block } => {
            let rows = g.aval(ids[0]).shape.first().copied().unwrap_or(0);
            plan_expert_group(site, rows, *experts, *block, backend, caps)?
        }
        OpKind::Iota { .. } => {
            unreachable!("plan_eqn refuses an unfolded Iota before dispatching to a family")
        }
        imported_ops!()
        | side_output_ops!()
        | packed_ops!()
        | sibling_ops!()
        | elementwise_ops!()
        | matmul_ops!()
        | attention_ops!()
        | scan_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!()
        | cast_ops!()
        | movement_ops!()
        | sampling_ops!() => unreachable!("plan_eqn routes only MoE ops here"),
    };
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

/// Plan `OpKind::ExpertGroup` for `rows` input rows over `experts` experts in tiles of `block`.
///
/// Small row counts (`rows < EXPERT_GROUP_PARALLEL_MIN_ROWS`) keep the single-workgroup kernel
/// (`grid = (1, 1)`) so decode and short prompts incur zero extra dispatch overhead. Larger row
/// counts lower to the 3-dispatch deterministic parallel pipeline (Histogram -> Prefix -> Scatter)
/// over two `i32` scratch buffers whenever the grid, scratch buffers, and LDS fit `caps`.
fn plan_expert_group(
    site: Site<'_>,
    rows: usize,
    experts: usize,
    block: usize,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    if rows >= kg::EXPERT_GROUP_PARALLEL_MIN_ROWS {
        let buckets = experts.checked_add(1);
        let groups = rows.div_ceil(kg::EXPERT_GROUP_TILE_ROWS);
        let total_lanes = groups.checked_mul(kg::EXPERT_GROUP_TILE_ROWS);
        let counts_elems = buckets.and_then(|b| groups.checked_mul(b));
        let offsets_elems = buckets.and_then(|b| {
            groups
                .checked_add(1)
                .and_then(|g1| g1.checked_mul(b))
                .and_then(|n| n.checked_add(1))
        });
        if let (Some(buckets), Some(total_lanes), Some(counts_elems), Some(offsets_elems)) =
            (buckets, total_lanes, counts_elems, offsets_elems)
        {
            let fits_indices = i32::try_from(rows).is_ok()
                && i32::try_from(experts).is_ok()
                && u32::try_from(buckets).is_ok()
                && u32::try_from(total_lanes).is_ok()
                && u32::try_from(
                    poot_graph_ir::ExpertGrouping {
                        rows,
                        experts,
                        block,
                    }
                    .positions(),
                )
                .is_ok();
            let counts_decl = ScratchDecl::new(BufferStorage::i32(), counts_elems);
            let offsets_decl = ScratchDecl::new(BufferStorage::i32(), offsets_elems);
            let fits_grid = groups <= caps.max_grid[0] as usize;
            let fits_scratch = counts_decl.bytes() <= caps.max_buffer_bytes
                && offsets_decl.bytes() <= caps.max_buffer_bytes;
            let fits_lds =
                kg::ExpertGroupSpec::prefix_lds_bytes(experts) <= u64::from(caps.lds_bytes);
            if fits_indices && fits_grid && fits_scratch && fits_lds {
                let scratch_counts = ScratchId::new(0);
                let scratch_offsets = ScratchId::new(1);
                let hist = Planned::generated_dispatch(
                    site,
                    KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
                        experts,
                        block,
                        stage: kg::ExpertGroupStage::Histogram { groups },
                    }),
                    backend,
                    caps,
                )?
                .bound(Binding::new(
                    vec![Source::Operand(0)],
                    Sink::Scratch(scratch_counts),
                ));
                let prefix = Planned::generated_dispatch(
                    site,
                    KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
                        experts,
                        block,
                        stage: kg::ExpertGroupStage::Prefix,
                    }),
                    backend,
                    caps,
                )?
                .bound(Binding::new(
                    vec![Source::Scratch(scratch_counts)],
                    Sink::Scratch(scratch_offsets),
                ));
                let scatter = Planned::generated_dispatch(
                    site,
                    KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
                        experts,
                        block,
                        stage: kg::ExpertGroupStage::Scatter { groups },
                    }),
                    backend,
                    caps,
                )?
                .bound(Binding::new(
                    vec![Source::Operand(0), Source::Scratch(scratch_offsets)],
                    Sink::Out,
                ));
                return Planned::pipeline(
                    vec![hist, prefix, scatter],
                    vec![counts_decl, offsets_decl],
                );
            }
        }
    }
    Planned::generated(
        site,
        KernelRequest::ExpertGroup(kg::ExpertGroupSpec {
            experts,
            block,
            stage: kg::ExpertGroupStage::Single,
        }),
        backend,
        caps,
    )
}

/// How the stacked weight `w` sits in its buffer: row-major `[E, K, N]` when it is no view, and the checkpoint's
/// `[E, N, K]` when it is the view a `Transpose { perm: [0, 2, 1] }` of such a stack became
/// ([`crate::predicates::compute_views`]), which the contraction reads in place. [`LayoutDemand::IndexedWeight`] admits no
/// other view, so none reaches here ([`crate::predicates::check_operand_layouts`] proves it on every compile).
fn weight_layout(value: ValueId, views: &Views) -> kg::WeightLayout {
    if views.contains_key(&value) {
        kg::WeightLayout::Nk
    } else {
        kg::WeightLayout::Kn
    }
}

/// The storage the stacked weight `w` is read in: f32, or BF16 packed lanes, which only a const upload (or a view
/// of one, read in place) has; `None` for any other.
fn stack_storage(g: GraphTables<'_>, views: &Views, w: ValueId) -> Option<BufferStorage> {
    match g.aval(w).dtype {
        DType::F32 => Some(BufferStorage::f32()),
        DType::BF16
            if g.values[view_source(g, views, w)]
                .storage
                .holds_weight_bytes() =>
        {
            Some(BufferStorage::bf16_packed())
        }
        _ => None,
    }
}

/// The tiled shape of a dense indexed contraction of `m` rows of `k` against `experts` stacked `[K, n]` weights
/// stored in `layout` and `weight`, its rows meeting the tiles as `rows` says. The one description both the planner
/// and the `group_expert_rows` pass's block choice read.
fn indexed_tiled_shape(
    (m, k, n, _experts): (usize, usize, usize, usize),
    layout: kg::WeightLayout,
    weight: BufferStorage,
    precision: poot_graph_ir::OperandPrecision,
    rows: kg::TiledRows,
) -> kg::TiledShape {
    kg::TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout,
        rows,
        narrowed: precision.fragment_dtype(),
        weight: kg::StagedWeight::of_dense(weight),
        activation_stored: None,
    }
}

/// The tiled shape of a per-row dense indexed contraction (`IndexedMatMul`) the planner would tile on `caps` (its
/// rows past the Gemv's), as grouped rows over its `experts + 1` buckets (the block is the caller's to choose);
/// `None` for one it runs as a Gemv (the cheaper of the two, or the one `pin` names) or cannot plan. What the
/// `group_expert_rows` pass groups.
pub(crate) fn grouping_candidate(
    g: &poot_graph_ir::Graph,
    eqn: &Eqn,
    views: &Views,
    caps: &DeviceCaps,
    pin: Option<IndexedRows>,
) -> Option<kg::TiledShape> {
    let OpKind::IndexedMatMul { rows, precision } = eqn.op else {
        return None;
    };
    if !rows.is_per_row() {
        return None;
    }
    let tables = GraphTables::from(g);
    let ids = value_ids(eqn);
    if !indexed_matmul_lowers(tables, eqn) {
        return None;
    }
    let (x, w) = (&tables.aval(ids[0]).shape, &tables.aval(ids[1]).shape);
    let (m, k, experts, n) = (x[0] * rows.row_divisor(), x[1], w[0], w[2]);
    if experts == 0 || pin == Some(IndexedRows::Gemv) {
        return None;
    }
    let grouped = indexed_tiled_shape(
        (m, k, n, experts),
        weight_layout(ids[1], views),
        stack_storage(tables, views, ids[1])?,
        precision,
        kg::TiledRows::Grouped {
            groups: experts + 1,
            block: 0,
        },
    );
    let gemv = indexed_gemv_in(m, k, n, caps).map(|launch| launch.cost_shape(m * n, k));
    (!gemv_wins(pin, gemv, grouped, caps)).then_some(grouped)
}

/// One generated indexed contraction ([`ContractionSpec::Indexed`]): `x[M, K]` against the stacked `W[E, K, N]`
/// (or its checkpoint `[E, N, K]` view), optionally with an epilogue over each sum. Per-row ids run the Gemv at
/// the row counts where the Gemv costs less than the grouping ([`gemv_wins`], from shapes and the device alone) and
/// are refused past them; rows grouped
/// by expert ([`ExpertRows::Grouped`]) run the tiled schedule over the grouping ([`register_tiled_launch`] over one
/// block of the grouping's positions, the tiling's output tile the grouping's block), split and folded as every
/// tiled contraction is.
fn plan_indexed(
    site: Site<'_>,
    g: GraphTables<'_>,
    eqn: &Eqn,
    backend: Backend,
    views: &Views,
    caps: &DeviceCaps,
    epilogue: Option<kg::Epilogue>,
) -> Result<Planned, PlanError> {
    let ids = value_ids(eqn);
    let precision = eqn.op.operand_precision().unwrap_or_default();
    if !indexed_matmul_lowers(g, eqn) {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let rows = match &eqn.op {
        OpKind::IndexedMatMul { rows, .. }
        | OpKind::ContractionEpilogue {
            head: ContractionHead::Indexed { rows, .. },
            ..
        } => *rows,
        _ => unreachable!("plan_indexed plans an indexed head"),
    };
    let divisor = rows.row_divisor();
    let (x, w) = (g.aval(ids[0]).shape.clone(), g.aval(ids[1]).shape.clone());
    let (m, k, experts, n) = (x[0] * divisor, x[1], w[0], w[2]);
    let layout = weight_layout(ids[1], views);
    let weight =
        stack_storage(g, views, ids[1]).ok_or_else(|| site.refuse(Capability::DtypeLowering))?;
    if experts == 0 {
        return Err(site.refuse(Capability::OperandShape {
            value: ids[1],
            shape: w,
            expected: vec![1, k, n],
        }));
    }
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    let word = |extent: usize| u32::try_from(extent).map_err(|_| overflow());
    let per_row_gemv = if rows.is_per_row() {
        let grouped = indexed_tiled_shape(
            (m, k, n, experts),
            layout,
            weight,
            precision,
            kg::TiledRows::Grouped {
                groups: experts + 1,
                block: 0,
            },
        );
        indexed_gemv_in(m, k, n, caps).filter(|launch| {
            gemv_wins(
                site.indexed_rows_pin(),
                Some(launch.cost_shape(m * n, k)),
                grouped,
                caps,
            )
        })
    } else {
        None
    };
    let (schedule, dispatches) = match (rows.grouped_block(), per_row_gemv) {
        (None, Some(launch)) => {
            super::matmul::refuse_unless_exact(site, precision)?;
            let schedule = launch.schedule(backend, k);
            let threads = word(schedule.grid_threads(1, m, n))?;
            let n_meta = word(n.checked_mul(divisor).ok_or_else(overflow)?)?;
            let mut meta = vec![word(k)?, n_meta, word(m)?, 0, 0, word(experts)?];
            if divisor > 1 {
                meta.push(word(divisor)?);
            }
            (
                schedule,
                vec![TiledDispatch {
                    grid: [threads, 1, 1],
                    meta,
                }],
            )
        }
        (None, None) => return Err(site.refuse(Capability::UngroupedExpertRows)),
        (Some(block), _) => {
            let shape = indexed_tiled_shape(
                (m, k, n, experts),
                layout,
                weight,
                precision,
                kg::TiledRows::Grouped {
                    groups: experts + 1,
                    block,
                },
            );
            let (tiling, mut dispatches) = register_tiled_launch(site, shape, caps)?;
            let experts = word(experts)?;
            let divisor_word = (divisor > 1).then(|| word(divisor)).transpose()?;
            for dispatch in &mut dispatches {
                dispatch.meta.push(experts);
                if let Some(d) = divisor_word {
                    dispatch.meta.push(d);
                }
            }
            (tiling.schedule(), dispatches)
        }
    };
    planned_dispatches(
        site,
        backend,
        caps,
        dispatches,
        |TiledDispatch { grid, meta }| {
            KernelRequest::Contraction(ContractionSpec::Indexed(kg::IndexedContraction {
                schedule,
                layout,
                weight,
                epilogue: epilogue.clone(),
                grid,
                meta,
                precision,
            }))
        },
    )
}
