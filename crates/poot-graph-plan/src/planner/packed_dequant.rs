//! Card 542a: planning for `PackedRowGather`/`PackedContraction` when the descriptor-driven table
//! (`packed_block_float::PACKED_LOWERING`) admits the descriptor's format (every block-storage
//! format for both ops, and planar formats for `PackedContraction`). A format the table does not
//! admit for this op is refused by name with `Capability::PackedLowering`, naming the format and the op.
//!
//! `OpKind::PackedRowGather`/`PackedContraction` carry their carrier operands in
//! `descriptor.sources()`'s role order (`op/infer.rs`'s shape inference proves this at graph-build time), so
//! the ordinary metadata-launch consumer (`value_ids(eqn)` bound to kernel params 1..=n, in every
//! executor's typed-value walk and its own `run()`) already binds every source in role order: D9's
//! "role-ordered source binding" is this convention, not new per-executor code. The one place role
//! order has to be threaded by hand is the generated kernel's own declared parameter order
//! (`poot_kernelgen::packed_kernel`), which must match `eqn.inputs`'s order exactly - `PackedRowGather`
//! declares `(words, ids, metadata, out)`, `PackedContraction` declares `(activation, words, metadata,
//! out)` (activation is `eqn.inputs[0]`, the carrier is `eqn.inputs[1]`). A standalone `PackedDequant`
//! has no kernel: nothing materializes a packed weight.

use super::gemv_geometry::{GemvSite, NO_GEOMETRY, build_gemv_prologue, packed_gemv_geometry};
use super::matmul::TiledDispatch;
use super::{
    Binding, BodyLimits, Capability, ContractionHead, ContractionSpec, DType, Eqn, FusedRegion,
    KernelRequest, OpKind, PackedRequest, PlanError, Planned, PlannedDispatch, ScratchId, Sink,
    Source, ValueId, matmul, value_ids,
};
use crate::device_validation::ResourceRefusal;
use crate::planner::{GraphTables, PlanCtx, finalize};
use crate::predicates::{IndexedRows, LayoutDemand, gemv_wins, packed_contraction_m_per_block};
use crate::refusal::{Pins, Site};
use crate::types::ScratchDecl;
use poot_graph_ir::{
    ActivationQuant, ContractionRows, ExpertGrouping, ExpertRows, FragmentDtype, OperandPrecision,
    RowRegion,
};
use poot_kernelgen::{
    PackedContraction, PackedKernelOp, PackedKernelSpec, PackedQ8_1Contraction, PackedRows,
    Q8_1Schedule, Q8_1Shape, QuantizeActivationQ8_1Spec, Schedule, TiledRows, TiledShape,
    WeightLayout,
};
use poot_target::{Backend, DeviceCaps};

/// Layout demand for packed ops:
/// - prologue F32 leaves read through arbitrary views;
/// - operand 0 (`activation`) of an exact per-row indexed packed GEMV admits a 2-D stride-0
///   broadcast view (`strides == [0, 1]`, `offset == 0`) so `[1, k, K] -> [k, K]` needs no copy;
/// - all other operands read flat.
pub(super) fn layout_demand(
    g: GraphTables<'_>,
    eqn: &Eqn,
    position: usize,
    value: ValueId,
) -> LayoutDemand {
    match &eqn.op {
        OpKind::ContractionEpilogue {
            prologue: Some(pro),
            ..
        } if position < pro.n_inputs && g.aval(value).dtype == DType::F32 => LayoutDemand::Any,
        OpKind::PackedContraction {
            rows:
                ContractionRows::Indexed {
                    rows: ExpertRows::PerRow,
                    ..
                },
            precision: OperandPrecision::Exact,
            ..
        }
        | OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    rows:
                        ContractionRows::Indexed {
                            rows: ExpertRows::PerRow,
                            ..
                        },
                    precision: OperandPrecision::Exact,
                    ..
                },
            prologue: None,
            ..
        } if position == 0 => LayoutDemand::RowBroadcastOrDense,
        _ => LayoutDemand::Dense,
    }
}

/// Plan one imported packed equation. A descriptor card 542a's table does not admit for this op is
/// refused with `Capability::PackedLowering`; a standalone `PackedDequant`, which no kernel lowers, with
/// `Capability::ImportedKernelPlanning`.
pub(super) fn plan(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    match &ctx.eqn.op {
        // No standalone dequantize kernel exists: a `PackedDequant` that no contraction or row gather claims is
        // refused by `compile`'s escape gate, and one that reaches planning is the same by-name refusal.
        OpKind::PackedDequant { .. } => {
            Err(ctx.site(backend).refuse(Capability::ImportedKernelPlanning))
        }
        OpKind::QuantizeActivationQ8_1 => try_plan_quantize_q8_1(ctx, backend, caps),
        OpKind::PackedContraction {
            descriptor,
            rows,
            precision,
        } => try_plan_contraction(
            ctx,
            backend,
            caps,
            *descriptor,
            *rows,
            *precision,
            None,
            None,
        ),
        // A packed contraction followed by its pointwise epilogue (`fuse_contraction_epilogues`): the same
        // Gemv as above with the epilogue applied to each column's sum before its store.
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    descriptor,
                    rows,
                    precision,
                },
            prologue,
            region,
        } => try_plan_contraction(
            ctx,
            backend,
            caps,
            *descriptor,
            *rows,
            *precision,
            prologue.as_deref(),
            Some(region),
        ),
        OpKind::PackedRowGather { descriptor } => {
            try_plan_row_gather(ctx, backend, caps, *descriptor)
        }
        _ => unreachable!("plan is called only for imported_ops!()"),
    }
}

/// `out[.., :] = decode(ids[..], :)`: the `PackedRowGather` equation (quantized token
/// embeddings). Params `(words, ids, metadata, out)` - `eqn.inputs` is the one `Blocks` carrier then
/// the row ids, bound to kernel params 1..=n in that order; one thread per output element.
fn try_plan_row_gather(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    descriptor: poot_quant::PackedWeight,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_numel,
        limits,
        ..
    } = *ctx;
    let site = Site::new(g, eqn, backend, limits);
    let format = crate::packed_block_float::admit_packed(
        crate::packed_block_float::PACKED_LOWERING,
        descriptor,
        crate::packed_block_float::PackedKernelOpKind::RowGather,
        caps,
    )
    .map_err(|missing| site.refuse(missing))?;
    crate::packed_block_float::check_source_addressable(descriptor, backend)
        .map_err(|missing| site.refuse(missing))?;
    let spec = PackedKernelSpec {
        format,
        op: PackedKernelOp::RowGather,
    };
    let k = descriptor.shape()[1];
    let mut planned = Planned::generated(
        site,
        KernelRequest::Packed(PackedRequest {
            name: "packed_row_gather",
            spec,
            grid: [
                u32::try_from(out_numel)
                    .map_err(|_| site.refuse(Capability::DispatchSizeOverflow))?,
                1,
                1,
            ],
            meta: vec![
                u32::try_from(k).map_err(|_| site.refuse(Capability::DispatchSizeOverflow))?,
            ],
        }),
        backend,
        caps,
    )?;
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

/// `out[row, col] = sum over k of activation[row, k] * decode(weight_row(row, col), k)`: the
/// `PackedContraction` equation, or a `ContractionEpilogue` over a packed head (`epilogue`). Params
/// `(activation, words, metadata, out)` - `eqn.inputs[0]` is the activation, `eqn.inputs[1]` the one
/// `Blocks` carrier (with an epilogue, its leaves sit between the carriers and the metadata). The schedule is
/// chosen from shapes alone
/// (dquant.md D3, section 5): `M == 1` (one activation row per block) is `Schedule::Gemv`, its launch
/// shape from the output count and the device's compute units ([`packed_gemv_geometry`], POOT-1562); `M > 1`
/// is `Schedule::RegisterTiled` (card 542b, dquant.md D6/Q9; POOT-1193). Its lanes each
/// accumulate a register tile, so one workgroup computes a [`Schedule::output_tile`]-sized output tile (chosen
/// from `m_per_block`, `K` and the device by [`Schedule::register_tiled`]) and decodes each staged weight element
/// once for all of its rows.
/// Card 658: the row-tiles are laid out per block (`poot_kernelgen`'s `tiled_body` doc), so a block-diagonal
/// split (`blocks > 1`) needs no `m_per_block` multiple of the tile edge and always uses the cooperatively
/// loaded tiled schedule, independent of the weight format.
///
/// **Card 658 review F1/F2/F7: the tiled grid is folded and checked, never truncated.** `tiles =
/// blocks * ceil(m_per_block/tile_rows) * ceil(out_per_block/tile_cols)` (the output tile's extents) is this
/// schedule's real workgroup count ([`Schedule::grid_threads`] divided by the lane grid's `lanes*lanes`); above
/// `caps.max_grid[0]` it is folded
/// onto a 2-D `(x_groups, y_groups)` grid the body reconstructs as `gy*x_groups+gx`
/// (`poot_kernelgen`'s `tiled_body` doc - the same `GroupY`-spill convention `attn_scores_v_gemv_lds`/
/// `attention_body` use, `x_groups` riding in `metadata[3]` rather than baked, matching this
/// kernel family's own shape-in-metadata design). Above `caps.max_grid[1]` too, or on any `usize ->
/// u32` overflow along the way, `try_plan_contraction` refuses with `Capability::DispatchGridLimit`/
/// `DispatchSizeOverflow` naming the equation, before any dispatch - no widening ever touches this arm
/// (a packed contraction request owns its launch, `LaunchOwnership::OwnsLaunch`), since widening the baked
/// 64-lane workgroup would corrupt the fixed-size LDS tile regardless of the grid.
#[expect(
    clippy::too_many_arguments,
    reason = "packed contraction planning takes ctx, backend, caps, descriptor, rows, precision, optional prologue, and optional epilogue"
)]
fn try_plan_contraction(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    descriptor: poot_quant::PackedWeight,
    rows: ContractionRows,
    precision: OperandPrecision,
    prologue: Option<&RowRegion>,
    epilogue: Option<&FusedRegion>,
) -> Result<Planned, PlanError> {
    if matches!(
        precision,
        OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)
    ) {
        if prologue.is_some() {
            return Err(ctx.site(backend).refuse(Capability::DtypeLowering));
        }
        return try_plan_q8_1_contraction(ctx, backend, caps, descriptor, rows, epilogue);
    }
    let PlanCtx {
        g, eqn, out_numel, ..
    } = *ctx;
    let site = ctx.site(backend);
    let format = crate::packed_block_float::admit_packed(
        crate::packed_block_float::PACKED_LOWERING,
        descriptor,
        crate::packed_block_float::PackedKernelOpKind::Contraction,
        caps,
    )
    .map_err(|missing| site.refuse(missing))?;
    // An indexed table's source is bounded by `max_stack_experts` (the stack's bit offsets), a plain one by
    // its own size.
    if matches!(rows, ContractionRows::Blocks(_)) {
        crate::packed_block_float::check_source_addressable(descriptor, backend)
            .map_err(|missing| site.refuse(missing))?;
    }
    let k = descriptor.shape()[1];
    let out = descriptor.shape()[0];
    let ids = value_ids(eqn);
    // The fragment dtype the activation is stored in, when the planner stored it narrow (POOT-1448, POOT-1339):
    // read as stored by the tiled body, which needs native two-byte elements for it.
    let activation_stored = if prologue.is_some() {
        None
    } else {
        match ids.first() {
            Some(&activation) => match g.aval(activation).dtype {
                DType::BF16 if caps.two_byte_floats.bf16 => Some(FragmentDtype::Bf16),
                DType::F16 if caps.two_byte_floats.f16 => Some(FragmentDtype::F16),
                DType::BF16 | DType::F16 => return Err(site.refuse(Capability::DtypeLowering)),
                _ => None,
            },
            None => None,
        }
    };
    if activation_stored.is_some() && precision.fragment_dtype() != activation_stored {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let (schedule, split_k, launches) = match rows {
        ContractionRows::Blocks(blocks) => {
            if prologue.is_some() && blocks != 1 {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let out_per_block = out / blocks;
            let m_per_block = if prologue.is_some() {
                1
            } else {
                packed_contraction_m_per_block(g, eqn, descriptor, blocks)
            };
            let rows = blocks * m_per_block;
            let tiled = packed_blocks_shape(
                descriptor,
                blocks,
                (m_per_block, k, out_per_block),
                precision,
                activation_stored,
            );
            // A decode row takes the Gemv unless the read is narrowed: that runs on a matrix unit or is refused.
            let gemv = if m_per_block == 1 && precision.is_exact() {
                let shape = GemvSite {
                    outputs: rows * out_per_block,
                    out_per_block,
                    k,
                    workgroup_limit: None,
                };
                // With no workgroup limit a geometry always fits: the first of the model's candidates.
                let launch = packed_gemv_geometry(site, shape, format, backend, caps)?
                    .ok_or_else(|| site.refuse(Capability::KernelGen(NO_GEOMETRY)))?;
                Some(launch.schedule(backend, k))
            } else {
                None
            };
            if let Some(schedule) = gemv {
                if activation_stored.is_some() {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                let overflow = || site.refuse(Capability::DispatchSizeOverflow);
                let grid = [
                    u32::try_from(schedule.grid_threads(blocks, m_per_block, out_per_block))
                        .map_err(|_| overflow())?,
                    1,
                    1,
                ];
                let launch = PackedLaunch {
                    grid,
                    meta: vec![
                        u32::try_from(k).map_err(|_| overflow())?,
                        u32::try_from(out_per_block).map_err(|_| overflow())?,
                    ],
                };
                (schedule, 1, vec![launch])
            } else {
                if prologue.is_some() {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                let (tiling, split_k, dispatches) =
                    matmul::register_tiled_launch_split_k(site, tiled, caps)?;
                let launches = dispatches
                    .into_iter()
                    .map(|TiledDispatch { grid, meta }| PackedLaunch { grid, meta })
                    .collect();
                (tiling.schedule(), split_k, launches)
            }
        }
        ContractionRows::Indexed { experts, rows } => {
            if prologue.is_some() {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let (schedule, launches) = plan_indexed(
                site,
                g,
                eqn,
                descriptor,
                (experts, rows),
                activation_stored,
                backend,
                caps,
            )?;
            (schedule, 1, launches)
        }
    };
    let head_operands = ContractionHead::Packed {
        descriptor,
        rows,
        precision,
    }
    .operands_with_prologue(prologue);
    let broadcast_activation = matches!(
        (rows, schedule),
        (
            ContractionRows::Indexed {
                rows: ExpertRows::PerRow,
                ..
            },
            Schedule::Gemv { .. }
        )
    ) && prologue.is_none()
        && ids.first().is_some_and(|&act_id| {
            let shape = &g.aval(act_id).shape;
            shape.len() == 2
                && shape[0] > 1
                && ctx
                    .views
                    .get(&act_id)
                    .is_some_and(|view| view.layout.strides.first().copied() == Some(0))
        });
    let kg_prologue = match (prologue, schedule) {
        (Some(pro), Schedule::Gemv { width, .. }) => Some(Box::new(build_gemv_prologue(
            site,
            ctx,
            pro,
            k,
            width as usize,
            backend,
            caps,
        )?)),
        (Some(_), _) => return Err(site.refuse(Capability::DtypeLowering)),
        (None, _) => None,
    };
    let epilogue = match epilogue {
        Some(region) if prologue.is_some() && ContractionHead::is_identity_epilogue(region) => None,
        // Both schedules carry the epilogue (the Gemv in its column store, the tiled body in the shared tiled
        // epilogue), so the fuse rule forms one over every packed head (`epilogue_head_lowers`). Only the tiled
        // body stores a narrowed output, into a buffer of native two-byte elements.
        Some(region) => Some(matmul::epilogue_of(
            site,
            ctx,
            head_operands,
            region,
            if !matches!(schedule, Schedule::Gemv { .. }) {
                caps.two_byte_floats
            } else {
                poot_target::TwoByteFloats::NONE
            },
        )?),
        None => None,
    };
    let request = |PackedLaunch { grid, meta }: PackedLaunch,
                   epilogue: Option<poot_kernelgen::Epilogue>,
                   prologue: Option<Box<poot_kernelgen::GemvPrologue>>| {
        KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format,
            rows: match rows {
                ContractionRows::Blocks(_) => PackedRows::Blocks,
                ContractionRows::Indexed { .. } => PackedRows::Indexed,
            },
            schedule,
            epilogue,
            grid,
            meta,
            precision,
            activation_stored,
            broadcast_activation,
            prologue,
        }))
    };
    // The longest binding a dispatch makes: each weight source at its uploaded word count (the guard word
    // included; multiplied by `experts` for an indexed expert stack), every other value operand (the
    // activation, row ids/grouping, and any epilogue leaves) at its element count, the output (or Split-K
    // partial scratch) and the metadata.
    let pro_ops = ContractionHead::prologue_operands(prologue);
    let lead = pro_ops + rows.leading_operands() - 1;
    let carriers = lead..head_operands;
    let stack_experts: u64 = match rows {
        ContractionRows::Blocks(_) => 1,
        ContractionRows::Indexed { experts, .. } => experts as u64,
    };
    let operand_elems: Vec<u64> = value_ids(eqn)
        .into_iter()
        .enumerate()
        .filter(|(position, _)| !carriers.contains(position))
        .map(|(position, id)| {
            if position == 0 && broadcast_activation {
                k as u64
            } else {
                g.aval(id).shape.iter().map(|&d| d as u64).product()
            }
        })
        .collect();
    let out_or_partial = (out_numel as u64).saturating_mul(split_k as u64);
    let longest = |meta: &[u32]| -> u64 {
        descriptor
            .sources()
            .into_iter()
            .map(|role| {
                (descriptor.slab_words(role) as u64)
                    .saturating_mul(stack_experts)
                    .saturating_add(1)
            })
            .chain(operand_elems.iter().copied())
            .chain([out_or_partial, meta.len() as u64])
            .max()
            .unwrap_or(0)
    };
    let mut planned = if split_k > 1 {
        let scratch = ScratchId::new(0);
        let stage_one_binding = Binding::new(
            (0..head_operands).map(Source::Operand).collect(),
            Sink::Scratch(scratch),
        );
        let mut stages: Vec<PlannedDispatch> = launches
            .into_iter()
            .map(|launch| {
                let longest = longest(&launch.meta);
                Ok(Planned::generated_dispatch_bounded(
                    site,
                    request(launch, None, None),
                    backend,
                    caps,
                    longest,
                )?
                .bound(stage_one_binding.clone()))
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        stages.push(matmul::split_k_reduce_dispatch(
            site,
            out_numel,
            split_k,
            epilogue.as_ref(),
            head_operands,
            backend,
            caps,
        )?);
        Planned::pipeline(
            stages,
            vec![ScratchDecl::new(
                poot_target::BufferStorage::f32(),
                split_k * out_numel,
            )],
        )?
    } else {
        match <[PackedLaunch; 1]>::try_from(launches) {
            Ok([launch]) => {
                let longest = longest(&launch.meta);
                Planned::generated_bounded(
                    site,
                    request(launch, epilogue, kg_prologue),
                    backend,
                    caps,
                    longest,
                )?
            }
            Err(launches) => Planned::split(
                launches
                    .into_iter()
                    .map(|launch| {
                        let longest = longest(&launch.meta);
                        Planned::generated_dispatch_bounded(
                            site,
                            request(launch, epilogue.clone(), kg_prologue.clone()),
                            backend,
                            caps,
                            longest,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )?,
        }
    };
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

/// One dispatch of a packed contraction: its thread grid and metadata buffer.
struct PackedLaunch {
    grid: [u32; 3],
    meta: Vec<u32>,
}

/// The tiled shape of an indexed packed contraction of `m` rows against `descriptor`'s stacked experts, its rows
/// meeting the tiles as `rows` says: what the planner tiles and the `group_expert_rows` pass's block choice weighs.
fn packed_indexed_shape(
    descriptor: poot_quant::PackedWeight,
    m: usize,
    precision: OperandPrecision,
    activation_stored: Option<FragmentDtype>,
    rows: TiledRows,
) -> TiledShape {
    let [out, k] = descriptor.shape();
    TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: out,
        k,
        layout: WeightLayout::Nk,
        rows,
        narrowed: precision.fragment_dtype(),
        weight: poot_kernelgen::StagedWeight::Packed(descriptor.format()),
        activation_stored,
    }
}

/// The tiled shape of a per-row indexed packed contraction the planner would tile on `caps` (no packed Gemv runs
/// its rows), as grouped rows over its `experts + 1` buckets (the block is the caller's to choose); `None` for one
/// it runs as a Gemv (the cheaper of the two, or the one `pin` names) or cannot plan. What the `group_expert_rows`
/// pass groups.
pub(crate) fn packed_grouping_candidate(
    g: &poot_graph_ir::Graph,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
    pin: Option<IndexedRows>,
) -> Option<TiledShape> {
    let OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Indexed { experts, rows },
        precision,
    } = eqn.op
    else {
        return None;
    };
    if !rows.is_per_row() {
        return None;
    }
    let tables = GraphTables::from(g);
    let site = Site::new(tables, eqn, backend, limits).pinned(Pins {
        indexed_rows: pin,
        ..Pins::default()
    });
    let m = tables.aval(value_ids(eqn)[0]).shape[0] * rows.row_divisor();
    if matches!(
        precision,
        OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)
    ) {
        return Some(packed_indexed_shape(
            descriptor,
            m,
            precision,
            None,
            TiledRows::Grouped {
                groups: experts + 1,
                block: 0,
            },
        ));
    }
    if pin == Some(IndexedRows::Gemv) {
        return None;
    }
    match packed_indexed_gemv(site, backend, m, (descriptor, experts, precision), caps) {
        Ok(None) => Some(packed_indexed_shape(
            descriptor,
            m,
            precision,
            None,
            TiledRows::Grouped {
                groups: experts + 1,
                block: 0,
            },
        )),
        Ok(Some(_)) | Err(_) => None,
    }
}

/// The launch of an indexed packed contraction, chosen from shapes and the device alone, as the dense indexed
/// contraction's is ([`gemv_wins`]): per-row ids run the packed Gemv over `M * N` flat output columns where it costs
/// less than the grouping of the rows (flat column `m * N + n` reads weight row `n` of expert `ids[m]`) and are
/// refused where it does not; rows grouped by expert ([`ExpertRows::Grouped`]) run the tiled schedule over the grouping
/// ([`matmul::register_tiled_launch`] over one block of the grouping's positions), whose tiles each decode one
/// expert's weight tile for all their rows and whose dispatches split and fold as every tiled contraction's do.
/// Metadata: `[K, N, M, x_groups, tile_offset, E]` (`M` the grid's rows), then each source's per-expert slab stride
/// in words ([`poot_quant::PackedWeight::slab_words`]).
///
/// The decode/prefill boundary is the dense indexed contraction's: one cost comparison ([`gemv_wins`]).
#[expect(
    clippy::too_many_arguments,
    reason = "indexed packed launch planning takes the site, graph tables, equation, weight, rows, activation storage, backend, and caps"
)]
fn plan_indexed(
    site: Site<'_>,
    g: GraphTables<'_>,
    eqn: &Eqn,
    descriptor: poot_quant::PackedWeight,
    (experts, rows): (usize, ExpertRows),
    activation_stored: Option<FragmentDtype>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<(Schedule, Vec<PackedLaunch>), PlanError> {
    let precision = eqn.op.operand_precision().unwrap_or_default();
    let ids = value_ids(eqn);
    if g.aval(ids[1]).dtype != DType::I32 {
        return Err(site.refuse(Capability::IndexOperand));
    }
    let [out, k] = descriptor.shape();
    let divisor = rows.row_divisor();
    let m = g.aval(ids[0]).shape[0] * divisor;
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    // The kernel addresses a source by `u32`-word offsets in the backend's index type (`expert * slab_words` plus
    // the in-slab word): a source past `max_word_offset` (2^32 - 1 words, ~16 GiB, on a 32-bit backend) cannot be
    // addressed, so it is refused, never wrapped. `legalize` splits a larger stack into expert ranges that each
    // pass this; what reaches here over the bound is a single expert's slab beyond it.
    if experts > descriptor.max_stack_experts(backend.max_word_offset()) {
        return Err(overflow());
    }
    let word = |extent: usize| u32::try_from(extent).map_err(|_| overflow());
    let mut tail = vec![word(experts)?];
    for role in descriptor.sources() {
        tail.push(word(descriptor.slab_words(role))?);
    }
    if divisor > 1 {
        tail.push(word(divisor)?);
    }
    match rows.grouped_block() {
        None => {
            let Some(schedule) =
                packed_indexed_gemv(site, backend, m, (descriptor, experts, precision), caps)?
            else {
                return Err(site.refuse(Capability::UngroupedExpertRows));
            };
            matmul::refuse_unless_exact(site, precision)?;
            if activation_stored.is_some() {
                return Err(site.refuse(Capability::DtypeLowering));
            }
            let threads = word(schedule.grid_threads(1, m, out))?;
            let out_meta = word(out.checked_mul(divisor).ok_or_else(overflow)?)?;
            let mut meta = vec![word(k)?, out_meta, word(m)?, 0, 0];
            meta.extend(&tail);
            Ok((
                schedule,
                vec![PackedLaunch {
                    grid: [threads, 1, 1],
                    meta,
                }],
            ))
        }
        Some(block) => {
            let (tiling, dispatches) = matmul::register_tiled_launch(
                site,
                packed_indexed_shape(
                    descriptor,
                    m,
                    precision,
                    activation_stored,
                    TiledRows::Grouped {
                        groups: experts + 1,
                        block,
                    },
                ),
                caps,
            )?;
            let launches = dispatches
                .into_iter()
                .map(|TiledDispatch { grid, mut meta }| {
                    meta.extend(&tail);
                    PackedLaunch { grid, meta }
                })
                .collect();
            Ok((tiling.schedule(), launches))
        }
    }
}

/// The tiled shape of `blocks` block-diagonal packed contractions of `m` activation rows against `[n, k]` weights.
fn packed_blocks_shape(
    descriptor: poot_quant::PackedWeight,
    blocks: usize,
    (m_per_block, k, out_per_block): (usize, usize, usize),
    precision: OperandPrecision,
    activation_stored: Option<FragmentDtype>,
) -> TiledShape {
    TiledShape {
        blocks,
        m_per_block,
        out_per_block,
        k,
        layout: WeightLayout::Nk,
        rows: poot_kernelgen::TiledRows::Dense,
        narrowed: precision.fragment_dtype(),
        weight: poot_kernelgen::StagedWeight::Packed(descriptor.format()),
        activation_stored,
    }
}

/// The shapes the cost model ranks for a block-diagonal packed contraction `eqn` read as it declares: the tiled shape
/// it runs at `M > 1` and, at `M == 1`, the exact Gemv it would otherwise run (POOT-1476). `None` for any other op.
pub(super) fn packed_cost_shapes(
    g: GraphTables<'_>,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Option<(TiledShape, Option<poot_kernelgen::GemvShape>)> {
    let OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Blocks(blocks),
        precision,
    } = eqn.op
    else {
        return None;
    };
    let [out, k] = descriptor.shape();
    let out_per_block = out / blocks;
    let m_per_block = packed_contraction_m_per_block(g, eqn, descriptor, blocks);
    let tiled = packed_blocks_shape(
        descriptor,
        blocks,
        (m_per_block, k, out_per_block),
        precision,
        None,
    );
    let gemv = (m_per_block == 1)
        .then(|| {
            let site = Site::new(g, eqn, backend, limits);
            let outputs = blocks * m_per_block * out_per_block;
            let shape = GemvSite {
                outputs,
                out_per_block,
                k,
                workgroup_limit: None,
            };
            packed_gemv_geometry(site, shape, descriptor.format(), backend, caps)
                .ok()
                .flatten()
                .map(|launch| launch.cost_shape(outputs, k))
        })
        .flatten();
    Some((tiled, gemv))
}

/// The packed Gemv of an indexed contraction of `m` rows against `descriptor`'s `experts` experts, or `None` when
/// its launch would not fit the device's X grid even at one lane per column, or the rows grouped by expert cost less
/// ([`gemv_wins`]). The launch is [`packed_gemv_geometry`]'s, over the geometries whose workgroup count fits the
/// device's X grid.
fn packed_indexed_gemv(
    site: Site<'_>,
    backend: Backend,
    m: usize,
    (descriptor, experts, precision): (poot_quant::PackedWeight, usize, OperandPrecision),
    caps: &DeviceCaps,
) -> Result<Option<Schedule>, PlanError> {
    let [n, k] = descriptor.shape();
    if m == 0 || n == 0 {
        return Ok(None);
    }
    let Some(outputs) = m.checked_mul(n) else {
        return Ok(None);
    };
    let shape = GemvSite {
        outputs,
        out_per_block: n,
        k,
        workgroup_limit: Some(caps.max_grid[0].max(1) as usize),
    };
    let launch = packed_gemv_geometry(site, shape, descriptor.format(), backend, caps)?;
    let grouped = packed_indexed_shape(
        descriptor,
        m,
        precision,
        None,
        TiledRows::Grouped {
            groups: experts + 1,
            block: 0,
        },
    );
    let gemv = launch.map(|launch| launch.cost_shape(outputs, k));
    Ok(gemv_wins(site.indexed_rows_pin(), gemv, grouped, caps)
        .then(|| launch.map(|launch| launch.schedule(backend, k)))
        .flatten())
}

/// Capability-gated cost predicate (`FR-003`) for `select_operand_precision` under
/// `MatmulPrecision::QuantizedActivation`.
pub(super) fn runs_quantized_activation(
    g: GraphTables<'_>,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> bool {
    let OpKind::PackedContraction {
        descriptor, rows, ..
    } = eqn.op
    else {
        return false;
    };
    let format = descriptor.format();
    let [out, k] = descriptor.shape();
    if !Q8_1Shape::is_eligible(format, k) {
        return false;
    }
    if crate::packed_block_float::admit_packed(
        crate::packed_block_float::PACKED_LOWERING,
        descriptor,
        crate::packed_block_float::PackedKernelOpKind::Contraction,
        caps,
    )
    .is_err()
    {
        return false;
    }
    let ids = value_ids(eqn);
    let Some(&act_id) = ids.first() else {
        return false;
    };
    match g.aval(act_id).dtype {
        DType::F32 => {}
        DType::BF16 if caps.two_byte_floats.bf16 => {}
        DType::F16 if caps.two_byte_floats.f16 => {}
        _ => return false,
    }
    match rows {
        ContractionRows::Blocks(blocks) => {
            if crate::packed_block_float::check_source_addressable(descriptor, backend).is_err() {
                return false;
            }
            let out_per_block = out / blocks;
            let m_per_block = packed_contraction_m_per_block(g, eqn, descriptor, blocks);
            Q8_1Shape {
                format,
                blocks,
                m_per_block,
                out_per_block,
                k,
                rows: TiledRows::Dense,
            }
            .runs_quantized_activation(caps)
        }
        ContractionRows::Indexed { experts, rows } => {
            if experts > descriptor.max_stack_experts(backend.max_word_offset()) {
                return false;
            }
            let m = g.aval(act_id).shape[0] * rows.row_divisor();
            // Single-row or low-density decode (average <= 1 row per expert) stays bandwidth-bound
            // on the per-row GEMV rather than paying QuantizeActivationQ8_1 + ExpertGroup + tiled padding.
            if rows.is_per_row() && (m <= 1 || m <= experts) {
                return false;
            }
            let _ = limits;
            let block = rows.grouped_block().unwrap_or(0);
            Q8_1Shape {
                format,
                blocks: 1,
                m_per_block: m,
                out_per_block: out,
                k,
                rows: TiledRows::Grouped {
                    groups: experts + 1,
                    block,
                },
            }
            .runs_quantized_activation(caps)
        }
    }
}

/// Plan `OpKind::QuantizeActivationQ8_1` (`FR-005`, `FR-006`).
fn try_plan_quantize_q8_1(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g, eqn, out_numel, ..
    } = *ctx;
    let site = ctx.site(backend);
    let ids = value_ids(eqn);
    let Some(&x_id) = ids.first() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let x_aval = g.aval(x_id);
    let input_ty = match x_aval.dtype {
        DType::F32 => poot_kernel_ir::Ty::F32,
        DType::BF16 if caps.two_byte_floats.bf16 => poot_kernel_ir::Ty::BF16,
        DType::F16 if caps.two_byte_floats.f16 => poot_kernel_ir::Ty::F16,
        _ => return Err(site.refuse(Capability::DtypeLowering)),
    };
    let Some((&k, leading)) = x_aval.shape.split_last() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    let rows = leading
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| site.refuse(Capability::DispatchSizeOverflow))?;
    let (grid, meta) = QuantizeActivationQ8_1Spec::launch(rows, k, caps)
        .ok_or_else(|| site.refuse(Capability::DispatchSizeOverflow))?;
    let x_numel = rows.saturating_mul(k) as u64;
    let longest = x_numel.max(out_numel as u64).max(meta.len() as u64);
    let mut planned = Planned::generated_bounded(
        site,
        KernelRequest::QuantizeActivationQ8_1(QuantizeActivationQ8_1Spec {
            input_ty,
            grid,
            meta,
        }),
        backend,
        caps,
        longest,
    )?;
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

/// Choose Split-K slices for a non-grouped `Q8_1` `Blocks` contraction (`1` when unsplit, `>= 2`
/// when splitting across weight blocks fills an under-utilized device).
fn choose_q8_1_split_k(
    shape: Q8_1Shape,
    schedule: Q8_1Schedule,
    base_tiles: usize,
    caps: &DeviceCaps,
) -> usize {
    let Some(cu) = caps.compute_units.known() else {
        return 1;
    };
    let cu = cu as usize;
    if cu < 2 || shape.k < 256 || base_tiles == 0 || base_tiles * 4 >= cu * 3 {
        return 1;
    }
    let poot_quant::OperandStorage::Blocks(layout) = shape.format.descriptor().storage else {
        return 1;
    };
    let total_wblocks = shape.k / layout.values.max(1);
    if total_wblocks < 2 {
        return 1;
    }
    let Some(out_numel) = shape
        .blocks
        .checked_mul(shape.m_per_block)
        .and_then(|v| v.checked_mul(shape.out_per_block))
    else {
        return 1;
    };
    if out_numel == 0 || (out_numel as u64).saturating_mul(shape.k as u64) < 131_072 {
        return 1;
    }
    let wanted = cu.div_ceil(base_tiles).max(2);
    let max_by_k = total_wblocks.min(shape.k / 64);
    let max_by_wg = caps
        .known_miscompiles
        .tiled_gemm_max_workgroups
        .map_or(usize::MAX, |ceiling| {
            (ceiling as usize).saturating_sub(1).max(1) / base_tiles
        });
    let Some(slice_bytes) = (out_numel as u64).checked_mul(std::mem::size_of::<f32>() as u64)
    else {
        return 1;
    };
    let max_by_buffer = usize::try_from(caps.max_buffer_bytes / slice_bytes).unwrap_or(usize::MAX);
    let max_grid_tiles = (caps.max_grid[0].max(1) as u64)
        .saturating_mul(caps.max_grid[1].max(1) as u64)
        .min(u32::MAX as u64);
    let max_by_grid = usize::try_from(max_grid_tiles / base_tiles as u64).unwrap_or(usize::MAX);
    let _ = schedule;
    let split_k = wanted
        .min(max_by_k)
        .min(max_by_wg)
        .min(max_by_buffer)
        .min(max_by_grid);
    if split_k >= 2 { split_k } else { 1 }
}

/// Plan a `PackedContraction` or `ContractionEpilogue` with
/// `OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)`.
fn try_plan_q8_1_contraction(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
    descriptor: poot_quant::PackedWeight,
    rows: ContractionRows,
    epilogue: Option<&FusedRegion>,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g, eqn, out_numel, ..
    } = *ctx;
    let site = ctx.site(backend);
    let format = crate::packed_block_float::admit_packed(
        crate::packed_block_float::PACKED_LOWERING,
        descriptor,
        crate::packed_block_float::PackedKernelOpKind::Contraction,
        caps,
    )
    .map_err(|missing| site.refuse(missing))?;
    let [out, k] = descriptor.shape();
    if !Q8_1Shape::is_eligible(format, k) {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let ids = value_ids(eqn);
    let Some(&act_id) = ids.first() else {
        return Err(site.refuse(Capability::DtypeLowering));
    };
    if g.aval(act_id).dtype != DType::I32 {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let overflow = || site.refuse(Capability::DispatchSizeOverflow);
    let word = |v: usize| u32::try_from(v).map_err(|_| overflow());

    let (schedule, split_k, launches) = match rows {
        ContractionRows::Blocks(blocks) => {
            crate::packed_block_float::check_source_addressable(descriptor, backend)
                .map_err(|missing| site.refuse(missing))?;
            let out_per_block = out / blocks;
            let m_per_block = out_numel / out.max(1);
            let q8_shape = Q8_1Shape {
                format,
                blocks,
                m_per_block,
                out_per_block,
                k,
                rows: TiledRows::Dense,
            };
            let Some(schedule) = q8_shape.choose_schedule(caps) else {
                let refusal = if !caps.shader_features.integer_dot_product {
                    Capability::KernelResources(ResourceRefusal::IntegerDotUnavailable)
                } else {
                    Capability::DtypeLowering
                };
                return Err(site.refuse(refusal));
            };
            let (edge_m, edge_n) = schedule.output_tile();
            let base_tiles = blocks
                .checked_mul(m_per_block.div_ceil(edge_m).max(1))
                .and_then(|v| v.checked_mul(out_per_block.div_ceil(edge_n).max(1)))
                .ok_or_else(overflow)?;
            let split_k = choose_q8_1_split_k(q8_shape, schedule, base_tiles, caps);
            let tiles = base_tiles.checked_mul(split_k).ok_or_else(overflow)?;
            let folded = matmul::folded_tile_grid(site, tiles, schedule.workgroup_lanes(), caps)?;
            let meta = vec![
                word(k)?,
                word(out_per_block)?,
                word(m_per_block)?,
                folded.x_groups,
                0,
                word(split_k)?,
            ];
            (
                schedule,
                split_k,
                vec![PackedLaunch {
                    grid: folded.grid,
                    meta,
                }],
            )
        }
        ContractionRows::Indexed { experts, rows } => {
            let Some(block) = rows.grouped_block() else {
                return Err(site.refuse(Capability::UngroupedExpertRows));
            };
            if g.aval(ids[1]).dtype != DType::I32 {
                return Err(site.refuse(Capability::IndexOperand));
            }
            if experts > descriptor.max_stack_experts(backend.max_word_offset()) {
                return Err(overflow());
            }
            let divisor = rows.row_divisor();
            let m = g.aval(act_id).shape[0] * divisor;
            let q8_shape = Q8_1Shape {
                format,
                blocks: 1,
                m_per_block: m,
                out_per_block: out,
                k,
                rows: TiledRows::Grouped {
                    groups: experts + 1,
                    block,
                },
            };
            let Some(schedule) = q8_shape.choose_schedule(caps) else {
                let refusal = if !caps.shader_features.integer_dot_product {
                    Capability::KernelResources(ResourceRefusal::IntegerDotUnavailable)
                } else {
                    Capability::DtypeLowering
                };
                return Err(site.refuse(refusal));
            };
            let (edge_m, edge_n) = schedule.output_tile();
            let padded_positions = ExpertGrouping {
                rows: m,
                experts,
                block,
            }
            .positions();
            let tiles = padded_positions
                .div_ceil(edge_m)
                .max(1)
                .checked_mul(out.div_ceil(edge_n).max(1))
                .ok_or_else(overflow)?;
            let folded = matmul::folded_tile_grid(site, tiles, schedule.workgroup_lanes(), caps)?;
            let slab_words = descriptor.slab_words(poot_quant::SourceRole::Blocks);
            let mut meta = vec![
                word(k)?,
                word(out)?,
                word(padded_positions)?,
                folded.x_groups,
                0,
                word(experts)?,
                word(slab_words)?,
            ];
            if divisor > 1 {
                meta.push(word(divisor)?);
            }
            (
                schedule,
                1,
                vec![PackedLaunch {
                    grid: folded.grid,
                    meta,
                }],
            )
        }
    };

    let head = ContractionHead::Packed {
        descriptor,
        rows,
        precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
    };
    let head_operands = head.operands();
    let epilogue = match epilogue {
        Some(region) => Some(matmul::epilogue_of(
            site,
            ctx,
            head_operands,
            region,
            caps.two_byte_floats,
        )?),
        None => None,
    };
    let packed_rows = match rows {
        ContractionRows::Blocks(_) => PackedRows::Blocks,
        ContractionRows::Indexed { .. } => PackedRows::Indexed,
    };
    let request = |PackedLaunch { grid, meta }: PackedLaunch,
                   epilogue: Option<poot_kernelgen::Epilogue>| {
        KernelRequest::Contraction(ContractionSpec::PackedQ8_1(PackedQ8_1Contraction {
            format,
            rows: packed_rows,
            schedule,
            epilogue,
            grid,
            meta,
        }))
    };

    let carriers = match rows {
        ContractionRows::Blocks(_) => 1..(1 + descriptor.sources().len()),
        ContractionRows::Indexed { .. } => 2..(2 + descriptor.sources().len()),
    };
    let stack_experts: u64 = match rows {
        ContractionRows::Blocks(_) => 1,
        ContractionRows::Indexed { experts, .. } => experts as u64,
    };
    let operand_elems: Vec<u64> = value_ids(eqn)
        .into_iter()
        .enumerate()
        .filter(|(position, _)| !carriers.contains(position))
        .map(|(_, id)| g.aval(id).shape.iter().map(|&d| d as u64).product())
        .collect();
    let out_or_partial = (out_numel as u64).saturating_mul(split_k as u64);
    let longest = |meta: &[u32]| -> u64 {
        descriptor
            .sources()
            .into_iter()
            .map(|role| {
                (descriptor.slab_words(role) as u64)
                    .saturating_mul(stack_experts)
                    .saturating_add(1)
            })
            .chain(operand_elems.iter().copied())
            .chain([out_or_partial, meta.len() as u64])
            .max()
            .unwrap_or(0)
    };

    let mut planned = if split_k > 1 {
        let scratch = ScratchId::new(0);
        let stage_one_binding = Binding::new(
            (0..head_operands).map(Source::Operand).collect(),
            Sink::Scratch(scratch),
        );
        let mut stages: Vec<PlannedDispatch> = launches
            .into_iter()
            .map(|launch| {
                let longest = longest(&launch.meta);
                Ok(Planned::generated_dispatch_bounded(
                    site,
                    request(launch, None),
                    backend,
                    caps,
                    longest,
                )?
                .bound(stage_one_binding.clone()))
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        stages.push(matmul::split_k_reduce_dispatch(
            site,
            out_numel,
            split_k,
            epilogue.as_ref(),
            head_operands,
            backend,
            caps,
        )?);
        Planned::pipeline(
            stages,
            vec![ScratchDecl::new(
                poot_target::BufferStorage::f32(),
                split_k * out_numel,
            )],
        )?
    } else {
        let [launch] = <[PackedLaunch; 1]>::try_from(launches)
            .unwrap_or_else(|_| unreachable!("unsplit Q8_1 launch has one dispatch"));
        let longest = longest(&launch.meta);
        Planned::generated_bounded(site, request(launch, epilogue), backend, caps, longest)?
    };
    finalize(&mut planned, ctx, backend, caps)?;
    Ok(planned)
}

#[cfg(test)]
mod tests {
    use crate::types::Launch;
    use poot_graph_ir::{Builder, OpKind, Slot, TensorType};
    use poot_kernelgen::{
        ContractionSpec, KernelRequest, PackedContraction, PackedRunSharing, RegisterTiling,
        Schedule, TiledShape, WeightLayout,
    };
    use poot_quant::PackedWeight;
    use poot_quant::WeightFormat;
    use poot_target::{Backend, DeviceCaps};

    use crate::{Capability, PlanError};

    use crate::{CompileError, CompileOptions, Dispatch, KernelChoice, Target, compile};

    /// SC-003 (card 653, rewritten by POOT-1562): a decode (`M == 1`) packed contraction compiled for a device with a
    /// fixture `DeviceCaps::compute_units` plans a Gemv whose launch, key and body agree whatever geometry the cost
    /// model chose: 256 lanes, `rows` adjacent outputs per lane over `cols` columns per workgroup, so `n / (cols * rows)`
    /// workgroups, and `rows` dividing the outputs of the block. `N = 1280`, `1264` and `896` straddle the points the
    /// geometry changes on a small device. Driven through `compile`. Mutation: compute the grid from `cols` alone in
    /// `try_plan_contraction`; a row whose plan has `rows > 1` goes red.
    #[test]
    fn packed_decode_gemv_launch_agrees_with_its_planned_geometry() {
        let k = 256;
        let mut seen_rows = std::collections::BTreeSet::new();
        for (compute_units, n) in [
            (Some(40), 151_936),
            (Some(40), 4864),
            (Some(40), 1280),
            (Some(40), 1264),
            (Some(40), 896),
            (Some(40), 128),
            (Some(4), 896),
            (None, 151_936),
            (None, 896),
        ] {
            let what = format!("compute_units={compute_units:?} N={n}");
            let builder = Builder::for_tests();
            let x = builder
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let weight = PackedWeight::try_new(WeightFormat::Q8_0, [n, k]).unwrap();
            let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &builder, x, "layer", weight, None, None,
            )
            .unwrap();
            let target = Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: DeviceCaps {
                    compute_units: compute_units
                        .map_or(poot_target::Queried::Unknown, poot_target::Queried::Known),
                    memory_budget_bytes: None,
                    ..poot_test_util::device_caps::wgpu_rdna3_igpu()
                },
            };
            let options = CompileOptions::new(crate::CompileLimits::STANDARD)
                .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
            let program = compile(&builder.finish(out).unwrap(), &target, &options)
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let (eqn, plan) = program
                .planned()
                .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
                .unwrap_or_else(|| panic!("{what}: no PackedContraction planned"));
            let Some(Dispatch { body, launch, .. }) = plan.single() else {
                panic!("{what}: expected a single dispatch, got {plan:?}");
            };
            let grid = launch.grid;
            let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                PackedContraction {
                    format,
                    schedule:
                        Schedule::Gemv {
                            width, cols, rows, ..
                        },
                    epilogue: None,
                    ..
                },
            ))) = program.kernel_choice(eqn)
            else {
                panic!("{what}: a decode packed contraction is a generated Gemv request");
            };
            assert_eq!(*format, WeightFormat::Q8_0, "{what}");
            assert_eq!(*width, 256, "{what}");
            assert!(
                n.is_multiple_of(rows.get() as usize),
                "{what}: rows {rows:?}"
            );
            assert_eq!(
                grid,
                [n.div_ceil((*cols * rows.get()) as usize) as u32 * 256, 1, 1],
                "{what}"
            );
            assert_eq!(body.workgroup_size, [256, 1, 1], "{what}");
            seen_rows.insert(rows.get());
        }
        assert!(
            seen_rows.iter().any(|&rows| rows > 1),
            "the fixtures reach a plan with several rows per lane: {seen_rows:?}"
        );
    }

    /// Every packed format the Gemv admits.
    fn packed_gemv_formats() -> Vec<WeightFormat> {
        poot_quant::test_support::formats::packed_formats()
    }

    /// The `unroll` (a lane's contiguous run of K elements per trip) of the decode Gemv `compile` plans for a
    /// `[n, 512]` packed linear of `format` on `target`.
    fn planned_gemv_run(format: WeightFormat, target: &Target) -> u32 {
        let (n, k) = (4096, 512);
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let weight = PackedWeight::try_new(format, [n, k]).unwrap();
        let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
            &builder, x, "layer", weight, None, None,
        )
        .unwrap();
        let options = CompileOptions::new(crate::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
        let program = compile(&builder.finish(out).unwrap(), target, &options)
            .unwrap_or_else(|error| panic!("{format:?}: {error}"));
        let (eqn, _) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
            .unwrap_or_else(|| panic!("{format:?}: no PackedContraction planned"));
        let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
            PackedContraction {
                schedule: Schedule::Gemv { unroll, .. },
                ..
            },
        ))) = program.kernel_choice(eqn)
        else {
            panic!("{format:?}: a decode packed contraction is a generated Gemv request");
        };
        *unroll
    }

    /// POOT-1398 (B1 of designs/quant-matmul-1390.md), GPU-free, as POOT-1562 states it: the decode Gemv's lane run is a
    /// run the cost model chose among those the format's decode admits. For every block-storage format (whose decode
    /// shares a run's block address, factors and code windows) and every calibration the planned run divides the factor
    /// run, so a run never straddles a factor boundary (the 1390 cliff: Q6_K at run 32 decodes every element's factors,
    /// 60 GB/s against 190 at 16); any other decode takes one of the runs the model offers. There is no device cap: the
    /// model's register bound and its cost say how long a run is worth. Driven through `compile`. Mutation: let
    /// `runs_of` offer every run to a decode that shares a factor run; Q6_K (factor run 16) plans run 32 and the
    /// divisibility goes red.
    #[test]
    fn the_packed_decode_gemv_run_divides_the_factor_run() {
        let wgpu = DeviceCaps {
            memory_budget_bytes: None,
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        };
        let targets = [
            (
                "hsa",
                Target::Gpu {
                    backend: Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
                    caps: poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(
                        poot_target::AmdArch::gfx1151(),
                    )),
                },
            ),
            (
                "vulkan",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: wgpu,
                },
            ),
            (
                "vulkan-portable",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: DeviceCaps {
                        perf_calibration: poot_target::calibration::Calibrated::Portable,
                        ..wgpu
                    },
                },
            ),
            (
                "cuda",
                Target::Gpu {
                    backend: Backend::Nvptx,
                    caps: DeviceCaps {
                        perf_calibration: poot_target::calibration::Calibrated::SM_120,
                        ..DeviceCaps::ptx_default()
                    },
                },
            ),
            (
                "cuda-portable",
                Target::Gpu {
                    backend: Backend::Nvptx,
                    caps: DeviceCaps::ptx_default(),
                },
            ),
        ];
        for (class, target) in &targets {
            for format in packed_gemv_formats() {
                let what = format!("{class} {format:?}");
                let run = planned_gemv_run(format, target) as usize;
                let sharing = poot_kernelgen::packed_run_sharing(format)
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                assert!([4, 8, 16, 32, 1].contains(&run), "{what}: run {run}");
                if let PackedRunSharing::FactorRun { factor_run } = sharing {
                    assert!(
                        factor_run.is_multiple_of(run),
                        "{what}: run {run} does not divide the factor run {factor_run}"
                    );
                }
            }
        }
    }

    /// SC-001 (card 658, GPU-free): a block-diagonal `PackedContraction` (`blocks = 4`) whose
    /// `m_per_block = 5` is not a multiple of the 8-row lane grid compiles to
    /// `Schedule::RegisterTiled`. Driven through `compile`, over
    /// `packed_graphs::packed_block_diagonal_linear` (Card 385's block-diagonal builder, the same chain
    /// `packed_block_diagonal_chain_is_recognized_as_one_contraction` proves folds to one
    /// `PackedContraction`). Mutation: restore the old `else if blocks == 1 { Tiled } else { Serial
    /// }` arm in `try_plan_contraction`; the plan key goes from `...:RegisterTiled { lanes: 8 }:4` to
    /// `...:Serial:4` and this test goes red.
    #[test]
    fn block_diagonal_ragged_m_per_block_compiles_to_tiled_not_serial() {
        let (blocks, m_per_block, out_per_block, k) = (4usize, 5usize, 2usize, 35usize);
        let out = blocks * out_per_block;
        let descriptor = PackedWeight::try_new(WeightFormat::E2m1Row32, [out, k]).unwrap();
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::f32(vec![blocks, m_per_block, k]),
            )
            .unwrap();
        let out_value = poot_graph_ir::test_support::packed_graphs::packed_block_diagonal_linear(
            &builder, x, "layer", descriptor, blocks, None,
        )
        .unwrap();
        let target = Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        let options = CompileOptions::new(crate::CompileLimits::STANDARD);
        let program = compile(&builder.finish(out_value).unwrap(), &target, &options).unwrap();
        let (eqn, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
            .unwrap_or_else(|| panic!("no PackedContraction planned"));
        let Some(Dispatch { launch, .. }) = plan.single() else {
            panic!("expected a single dispatch, got {plan:?}");
        };
        let grid = launch.grid;
        let schedule = RegisterTiling::choose(
            TiledShape {
                blocks,
                m_per_block,
                out_per_block,
                k,
                layout: WeightLayout::Nk,
                rows: poot_kernelgen::TiledRows::Dense,
                narrowed: None,
                weight: poot_kernelgen::StagedWeight::Packed(WeightFormat::E2m1Row32),
                activation_stored: None,
            },
            &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        )
        .schedule();
        let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
            PackedContraction {
                format,
                schedule: planned,
                epilogue: None,
                ..
            },
        ))) = program.kernel_choice(eqn)
        else {
            panic!("a packed contraction is a generated contraction request");
        };
        assert_eq!((*format, *planned), (WeightFormat::E2m1Row32, schedule));
        assert_eq!(
            grid,
            [
                schedule.grid_threads(blocks, m_per_block, out_per_block) as u32,
                1,
                1
            ]
        );
    }

    /// POOT-1193, GPU-free: the FP8 prefill linear of Qwen3.8-27B on gfx1151 (`[128, 5120] x [17408, 5120]^T`,
    /// block-scaled E4M3 with bf16 scales) plans the register-tiled GEMM and not the one-output-per-lane tile
    /// that ran it at ~12 tok/s. POOT-1403's occupancy model sizes it: a 16x16 lane grid whose lanes each own an
    /// 8x8 register tile, so the 128 rows are one row-tile of [`Schedule::output_tile`] and the 17408 columns
    /// 136 column-tiles (enough to fill the device three times over, so the tile that stages least per FMA
    /// wins), and `K = 5120` stages as four-value runs.
    /// Driven through `compile` with the real ROCm capabilities. Mutation: drop the launch-lanes factor from
    /// `RegisterTiling::cost` (cost the lane step alone); the smallest tile wins and this row goes red.
    #[test]
    fn a_fp8_prefill_linear_plans_the_register_tiled_gemm_on_gfx1151() {
        let (m, k, n) = (128usize, 5120usize, 17408usize);
        let target = Target::Gpu {
            backend: Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
            caps: DeviceCaps::rocm_default(),
        };
        let Fp8PrefillPlan {
            schedule,
            tiles,
            launches,
            workgroup,
        } = plan_fp8_prefill_linear(&target, m, k, n);
        assert_eq!(workgroup, [256, 1, 1]);
        let Schedule::RegisterTiled {
            lanes,
            rows,
            cols,
            run,
        } = schedule
        else {
            panic!("a prefill linear is the register-tiled GEMM, got {schedule:?}");
        };
        assert_eq!(
            (lanes.get(), rows.get(), cols.get(), run.get()),
            (16, 8, 8, 4),
            "128 rows by 17408 columns fill the device three times over at 128 x 128 tiles, the tile that stages \
             least per FMA; K = 5120 stages as word-sized runs of byte codes"
        );
        assert_eq!(schedule.output_tile(), Some((128, 128)));
        assert_eq!(tiles, 136, "one row-tile of 128 by 136 column-tiles of 128");
        let [(grid, meta)] = &launches[..] else {
            panic!("expected a single dispatch, got {launches:?}");
        };
        assert_eq!(*grid, [tiles as u32 * 256, 1, 1]);
        assert_eq!(meta[..], [k as u32, n as u32, m as u32, tiles as u32, 0]);
    }

    /// POOT-1264 (GPU-free): the same FP8 prefill linear on the wgpu device (Vulkan, RDNA3 iGPU caps) plans the
    /// same register-tiled GEMM as ROCm, not the one-output-per-lane tile that ran it at 3.9 tok/s, and, under
    /// wgpu's watchdog budget, as contiguous tile ranges that together cover all 136 tiles. Driven through
    /// `compile`. Mutation: make `RegisterTiling::choose` always pick the narrow grid's smallest tile; the
    /// register tile, output tile and tile count go red.
    #[test]
    fn a_fp8_prefill_linear_plans_the_register_tiled_gemm_on_wgpu() {
        let (m, k, n) = (128usize, 5120usize, 17408usize);
        let target = Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        };
        let Fp8PrefillPlan {
            schedule,
            tiles,
            launches,
            workgroup,
        } = plan_fp8_prefill_linear(&target, m, k, n);
        assert_eq!(workgroup, [256, 1, 1]);
        let Schedule::RegisterTiled {
            lanes,
            rows,
            cols,
            run,
        } = schedule
        else {
            panic!("a wgpu prefill linear is the register-tiled GEMM, got {schedule:?}");
        };
        assert_eq!(
            (lanes.get(), rows.get(), cols.get(), run.get()),
            (16, 8, 8, 4)
        );
        assert_eq!(schedule.output_tile(), Some((128, 128)));
        assert_eq!(tiles, 136);
        let mut next = 0usize;
        for (grid, meta) in &launches {
            let [kk, nn, mm, x_groups, offset] = meta[..] else {
                panic!("tiled metadata is [K, N, M, x_groups, tile_offset]: {meta:?}");
            };
            assert_eq!(
                (kk as usize, nn as usize, mm as usize),
                (k, n, m),
                "{meta:?}"
            );
            assert_eq!(offset as usize, next, "ranges are contiguous: {meta:?}");
            next += ((x_groups * grid[1]) as usize).min(tiles - next);
        }
        assert_eq!(next, tiles, "the ranges cover every tile");
    }

    /// What the planner gives one `[m, k] x [n, k]` E4M3 block-scaled packed linear on `target`.
    struct Fp8PrefillPlan {
        schedule: Schedule,
        tiles: usize,
        /// Each dispatch's `(grid, meta)`.
        launches: Vec<([u32; 3], Vec<u32>)>,
        /// The first dispatch's workgroup size.
        workgroup: [u32; 3],
    }

    fn plan_fp8_prefill_linear(target: &Target, m: usize, k: usize, n: usize) -> Fp8PrefillPlan {
        let descriptor = PackedWeight::try_new(
            WeightFormat::E4m3Block128 {
                scale: poot_quant::ScaleEncoding::Bf16,
            },
            [n, k],
        )
        .unwrap();
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
            &builder, x, "up_proj", descriptor, None, None,
        )
        .unwrap();
        let options = CompileOptions::new(crate::CompileLimits::STANDARD);
        let program = compile(&builder.finish(out).unwrap(), target, &options).unwrap();
        let (eqn, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
            .unwrap_or_else(|| panic!("no PackedContraction planned"));
        let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
            PackedContraction { schedule, .. },
        ))) = program.kernel_choice(eqn)
        else {
            panic!("a packed contraction is a generated contraction request");
        };
        let (tile_rows, tile_cols) = schedule.output_tile().expect("a tiled schedule");
        let tiles = m.div_ceil(tile_rows) * n.div_ceil(tile_cols);
        let launches = plan
            .dispatches()
            .iter()
            .map(|dispatch| (dispatch.launch().grid, dispatch.launch().meta.clone()))
            .collect();
        let workgroup = plan.dispatches()[0].body().workgroup_size;
        Fp8PrefillPlan {
            schedule: *schedule,
            tiles,
            launches,
            workgroup,
        }
    }

    /// POOT-1263 (GPU-free): a packed tiled contraction (E4M3 here; the split is format-agnostic) whose multiply-accumulates exceed the device's
    /// `packed_tiled_work` plans several dispatches over disjoint, contiguous, exhaustive tile ranges (each
    /// dispatch's metadata carries its first tile), each within the budget; the same shape on a device with no
    /// watchdog budget is one dispatch with offset 0. Driven through `compile`. Mutation: make
    /// `tiles_per_dispatch` return `tiles` regardless of the budget; the wgpu row goes red (one dispatch). The tiles are the register-tiled schedule's (a 128 x 64 tile).
    #[test]
    fn a_packed_tiled_contraction_over_the_watchdog_budget_splits_into_tile_ranges() {
        let (m, n, k) = (2048usize, 16_384usize, 512usize);
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let format = WeightFormat::E4m3Block128 {
            scale: poot_quant::ScaleEncoding::Bf16,
        };
        let shape = TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout: WeightLayout::Nk,
            rows: poot_kernelgen::TiledRows::Dense,
            narrowed: None,
            weight: poot_kernelgen::StagedWeight::Packed(format),
            activation_stored: None,
        };
        let (tile_rows, tile_cols) = RegisterTiling::choose(shape, &caps).output_tile();
        let tiles = m.div_ceil(tile_rows) * n.div_ceil(tile_cols);
        let descriptor = PackedWeight::try_new(format, [n, k]).unwrap();
        let plan_for = |caps: DeviceCaps| {
            let builder = Builder::for_tests();
            let x = builder
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
                .unwrap();
            let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &builder, x, "layer", descriptor, None, None,
            )
            .unwrap();
            let target = Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps,
            };
            let options = CompileOptions::new(crate::CompileLimits::STANDARD);
            let program = compile(&builder.finish(out).unwrap(), &target, &options).unwrap();
            let (_, plan) = program
                .planned()
                .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
                .expect("a PackedContraction is planned");
            plan.dispatches()
                .iter()
                .map(|dispatch| (dispatch.launch().grid, dispatch.launch().meta.clone()))
                .collect::<Vec<_>>()
        };

        let budget = caps.watchdog_budget.unwrap().packed_tiled_work;
        let launches = plan_for(caps);
        assert!(launches.len() > 1, "{} dispatch(es)", launches.len());
        let mut next = 0usize;
        for (grid, meta) in &launches {
            let [_, out_per_block, m_per_block, x_groups, offset] = meta[..] else {
                panic!("tiled metadata is [K, N, M, x_groups, tile_offset]: {meta:?}");
            };
            assert_eq!(offset as usize, next, "ranges are contiguous: {meta:?}");
            let count = (x_groups * grid[1]) as usize;
            let count = count.min(tiles - next);
            assert!(
                (count * tile_rows * tile_cols * k) as u64 <= budget,
                "{count} tiles exceed the budget"
            );
            assert_eq!((out_per_block, m_per_block), (n as u32, m as u32));
            next += count;
        }
        assert_eq!(next, tiles, "the ranges cover every tile");

        let unbudgeted = plan_for(DeviceCaps {
            watchdog_budget: None,
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        });
        assert_eq!(unbudgeted.len(), 1);
        assert_eq!(unbudgeted[0].1[4], 0);
    }

    /// POOT-1775 / POOT-1778 SC-002 + SC-003 (GPU-free): on Strix Halo raw Vulkan (`vulkan_rdna3_igpu`),
    /// `WatchdogBudget::fragment_tiled_work` (`128e9`) keeps `M=1024` `FragmentTiled` `Q6_K` (`Indexed`,
    /// `8192` routed rows, `256` experts, `[512, 2048]` and `[2048, 512]`) and dense `Q8_0` (`Blocks`,
    /// `[8192, 2048]`, `[4096, 2048]`, `[2048, 4096]`) unsplit (`1` dispatch per contraction), while
    /// scalar `RegisterTiled` (`MatmulPrecision::Exact`) on `[1024, 8192, 2048]` (`17.2e9 > 8e9`) still
    /// splits at `packed_tiled_work`, and an oversized `FragmentTiled` contraction (`> 128e9` MACs) splits
    /// at `fragment_tiled_work`. Calibrated `STRIX_HALO_VULKAN` `CostRatios` select depth `64`
    /// over depth `32` on grouped `Q6_K` (`Indexed`).
    /// Mutation: use `packed_tiled_work` for `FragmentTiled` or `PORTABLE_COST_RATIOS` on
    /// `STRIX_HALO_VULKAN`; the unsplit count or depth `64` assertions go red.
    #[test]
    fn radv_fragment_tiled_contractions_stay_unsplit_and_select_d64_on_grouped_q6k() {
        use poot_graph_ir::{ContractionRows, OperandPrecision};
        use poot_tensor::DType;
        let caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
        let target = Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps,
        };
        let narrow = CompileOptions::new(crate::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Narrow);
        let exact = CompileOptions::new(crate::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

        // 1. Grouped Q6_K:Indexed at M=8192 routed rows (1024 tokens * top_k=8), 256 experts:
        //    unsplit (1 dispatch) and selects d64 (fragment_tiled2x4x1x2r4d64).
        let experts = 256usize;
        let routed_rows = 8192usize;
        for (n, k) in [(512usize, 2048usize), (2048usize, 512usize)] {
            let desc = PackedWeight::try_new(WeightFormat::Q6_K, [n, k]).unwrap();
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![routed_rows, k]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![routed_rows], DType::I32),
                    poot_graph_ir::IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let mut operands = vec![
                poot_graph_ir::Atom::Value(x.id()),
                poot_graph_ir::Atom::Value(ids.id()),
            ];
            for ((name, _), role) in poot_graph_ir::packed_source_constants("moe.w", desc)
                .into_iter()
                .zip(desc.sources())
            {
                let carrier = b
                    .constant(
                        name.as_str(),
                        poot_graph_ir::packed_stack_source_type(desc, experts, role),
                    )
                    .unwrap();
                operands.push(poot_graph_ir::Atom::Value(carrier.id()));
            }
            let mut plan_builder = b.append_plan(0).unwrap();
            let out = plan_builder
                .equation(
                    OpKind::PackedContraction {
                        descriptor: desc,
                        rows: ContractionRows::per_row(experts),
                        precision: OperandPrecision::Exact,
                    },
                    operands,
                )
                .unwrap();
            plan_builder.declare_result(out).unwrap();
            let mut prepared = b.preflight_append(plan_builder).unwrap();
            let out = b.commit_append(&mut prepared).unwrap();
            let program = compile(&b.finish(out).unwrap(), &target, &narrow).unwrap();
            let (eqn, plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                .expect("packed indexed contraction planned");
            assert_eq!(
                plan.dispatches().len(),
                1,
                "Q6_K:Indexed [{routed_rows}, {n}, {k}] must stay unsplit under fragment_tiled_work"
            );
            let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(spec))) =
                program.kernel_choice(eqn)
            else {
                panic!("expected packed contraction");
            };
            match spec.schedule {
                Schedule::FragmentTiled {
                    waves_m,
                    waves_n,
                    tile,
                    depth,
                    ..
                } => {
                    assert_eq!(
                        (waves_m.get(), waves_n.get(), tile.rows, tile.cols, depth),
                        (2, 4, 1, 2, 64),
                        "Q6_K:Indexed [{routed_rows}, {n}, {k}] must select fragment_tiled2x4x1x2r4d64"
                    );
                }
                other => panic!("expected FragmentTiled d64, got {other:?}"),
            }
        }

        // 2. Dense Q8_0:Blocks at M=1024 stay unsplit under Narrow (FragmentTiled), while Exact
        //    (scalar RegisterTiled) on [1024, 8192, 2048] (17.2e9 MACs > 8e9) still splits.
        for (n, k) in [(8192usize, 2048usize), (4096, 2048), (2048, 4096)] {
            let desc = PackedWeight::try_new(WeightFormat::Q8_0, [n, k]).unwrap();
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1024, k]))
                .unwrap();
            let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b, x, "layer", desc, None, None,
            )
            .unwrap();
            let g = b.finish(out).unwrap();
            let program = compile(&g, &target, &narrow).unwrap();
            let (eqn, plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                .expect("Q8_0 contraction planned");
            assert_eq!(
                plan.dispatches().len(),
                1,
                "Q8_0:Blocks [1024, {n}, {k}] FragmentTiled must stay unsplit"
            );
            let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(spec))) =
                program.kernel_choice(eqn)
            else {
                panic!("expected packed contraction");
            };
            assert!(
                matches!(spec.schedule, Schedule::FragmentTiled { .. }),
                "expected FragmentTiled on Q8_0:Blocks [1024, {n}, {k}]"
            );

            if (n, k) == (8192, 2048) {
                let exact_prog = compile(&g, &target, &exact).unwrap();
                let (e_eqn, e_plan) = exact_prog
                    .planned()
                    .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                    .expect("Exact Q8_0 contraction planned");
                let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                    e_spec,
                ))) = exact_prog.kernel_choice(e_eqn)
                else {
                    panic!("expected packed contraction");
                };
                assert!(matches!(e_spec.schedule, Schedule::RegisterTiled { .. }));
                assert!(
                    e_plan.dispatches().len() > 1,
                    "scalar RegisterTiled [1024, 8192, 2048] (17.2e9 MACs) must still split at packed_tiled_work"
                );
            }
        }

        // 3. A FragmentTiled contraction exceeding fragment_tiled_work (128e9 MACs) splits at it.
        {
            let desc = PackedWeight::try_new(WeightFormat::Q8_0, [8192, 4096]).unwrap();
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![8192, 4096]))
                .unwrap();
            let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
                &b, x, "huge", desc, None, None,
            )
            .unwrap();
            let program = compile(&b.finish(out).unwrap(), &target, &narrow).unwrap();
            let (_, plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                .expect("huge Q8_0 contraction planned");
            assert!(
                plan.dispatches().len() > 1,
                "FragmentTiled over 128e9 MACs (2.75e11) must split at fragment_tiled_work"
            );
        }
    }

    /// Builds a `[blocks, m_per_block, k]` block-diagonal activation against a `[blocks*out_per_block,
    /// k]` descriptor, folded to one `PackedContraction` eqn via the real recognizer
    /// (`transform::recognize_packed_contractions`, the same pass `compile` runs) - not through
    /// `compile` itself, since `compile`'s pipeline reverts a rewrite the target cannot plan (treating
    /// an over-cap `PackedContraction` like any other unplannable rewrite)
    /// and re-reports it as an unrelated "escaped dequant" error, burying the refusal this test wants
    /// to observe. [`crate::planner::test_only::plan_eqn`], the still-production entry point every wgpu executor
    /// call site and test now uses, drives `try_plan_contraction` directly off the already-recognized
    /// eqn instead, the real entry point one level below the rewrite pipeline.
    /// The index (not a clone) of the one `PackedContraction` eqn: `plan_eqn` checks the equation's
    /// address against the analyzed graph's own `eqns` storage (card 671), so a cloned `Eqn` detached
    /// from that storage is rejected.
    fn over_cap_tiled_eqn(
        blocks: usize,
        m_per_block: usize,
        out_per_block: usize,
    ) -> (poot_graph_ir::Graph, usize) {
        let k = 32;
        let out = blocks * out_per_block;
        let descriptor = PackedWeight::try_new(WeightFormat::Q4_0, [out, k]).unwrap();
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::f32(vec![blocks, m_per_block, k]),
            )
            .unwrap();
        let out_value = poot_graph_ir::test_support::packed_graphs::packed_block_diagonal_linear(
            &builder, x, "layer", descriptor, blocks, None,
        )
        .unwrap();
        let graph =
            crate::passes::recognize_packed_contractions(&builder.finish(out_value).unwrap())
                .unwrap();
        let index = graph
            .eqns()
            .iter()
            .position(|eqn| matches!(eqn.op, OpKind::PackedContraction { .. }))
            .unwrap_or_else(|| panic!("not recognized as one PackedContraction"));
        (graph, index)
    }

    /// Fixture `DeviceCaps` whose `max_grid` is tiny (`[4, 4, 4]`, never the real wgpu `65_535` - the
    /// mechanism this exercises is cap-size-agnostic, so a small cap keeps the fixture tiny rather
    /// than needing a multi-hundred-thousand-row activation to cross the real cap).
    fn tiny_grid_caps() -> DeviceCaps {
        DeviceCaps {
            max_grid: [4, 4, 4],
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        }
    }

    /// SC-001 (card 658 review F1/F2, GPU-free): a contraction of `80 x 8` outputs takes the register tiling's
    /// smallest tile (16 x 32, a 64-lane grid), so `tiles = ceil(80/16) * ceil(8/32) = 5` exceeds a fixture
    /// `max_grid[0] = 4`, and `try_plan_contraction` folds onto `(x_groups, y_groups) = (4, 2)` rather
    /// than refusing or truncating - `y_groups <= max_grid[1] = 4`, so the fold fits. The plan's `grid`
    /// carries the folded dims and `body.workgroup_size` stays the tiled body's baked `[64, 1, 1]`:
    /// no widening ever corrupts the LDS tile for this arm (a contraction request owns its launch by type).
    ///
    /// Mutation: in `folded_tile_grid`, drop the `tiles_u32 <= limit_x` fold and always use
    /// `(tiles_u32, 1)` - `grid` goes from `[256, 2, 1]` to `[320, 1, 1]` and this test goes red.
    #[test]
    fn over_cap_tiled_contraction_folds_onto_a_2d_grid_and_keeps_its_workgroup() {
        let (m, out) = (80usize, 8usize);
        let tiling = RegisterTiling::choose(
            TiledShape {
                blocks: 1,
                m_per_block: m,
                out_per_block: out,
                k: 32,
                layout: WeightLayout::Nk,
                rows: poot_kernelgen::TiledRows::Dense,
                narrowed: None,
                weight: poot_kernelgen::StagedWeight::Dense { bits: 32 },
                activation_stored: None,
            },
            &tiny_grid_caps(),
        );
        assert_eq!(
            (tiling.workgroup_lanes(), tiling.output_tile()),
            (64, (16, 32)),
            "the fixture's tile"
        );
        let (graph, index) = over_cap_tiled_eqn(1, m, out);
        let eqn = &graph.eqns()[index];
        let plan = crate::planner::test_only::plan_eqn(
            &graph,
            eqn,
            Backend::SpirvVulkan,
            &tiny_grid_caps(),
            &crate::test_support::roomy_body_limits(),
        )
        .unwrap();
        let Some(Dispatch {
            body,
            launch: Launch { grid, meta },
            ..
        }) = plan.single()
        else {
            panic!("expected a single dispatch, got {plan:?}");
        };
        let grid = *grid;
        assert_eq!(grid, [4 * 64, 2, 1], "folded grid: x_groups=4, y_groups=2");
        assert_eq!(
            body.workgroup_size,
            [64, 1, 1],
            "no widening may touch this arm's baked 64-lane workgroup"
        );
        assert_eq!(
            meta.get(3),
            Some(&4),
            "metadata[3] carries the folded x_groups"
        );
    }

    /// SC-001 (card 658 review F1/F2, GPU-free): `tiles = ceil(3200/128) * ceil(8/64) = 25` exceeds the
    /// fixture `max_grid[0] = 4`, and even folded (`y_groups = ceil(25/4) = 7`) exceeds `max_grid[1] =
    /// 4` too - no 2-D grid can address every tile, so `try_plan_contraction` refuses with
    /// `Capability::DispatchGridLimit` naming the equation, before any dispatch (SC-001's named
    /// alternative to a bounded schedule).
    ///
    /// Mutation: in `try_plan_contraction`, drop the `y_groups > caps.max_grid[1]` check and always
    /// accept the fold - `plan_eqn` returns `Ok` instead of `Err(Refused(DispatchGridLimit))` and this
    /// test goes red.
    #[test]
    fn over_cap_tiled_contraction_refuses_when_even_the_fold_cannot_address_every_tile() {
        let (graph, index) = over_cap_tiled_eqn(1, 3200, 8);
        let eqn = &graph.eqns()[index];
        let error = crate::planner::test_only::plan_eqn(
            &graph,
            eqn,
            Backend::SpirvVulkan,
            &tiny_grid_caps(),
            &crate::test_support::roomy_body_limits(),
        )
        .err()
        .unwrap_or_else(|| panic!("expected a refusal, plan_eqn succeeded"));
        let PlanError::Refused(refusal) = error else {
            panic!("expected PlanError::Refused, got {error:?}");
        };
        assert!(
            matches!(refusal.op, OpKind::PackedContraction { .. }),
            "refusal must name the PackedContraction equation, got {:?}",
            refusal.op
        );
        assert!(
            matches!(refusal.missing, Capability::DispatchGridLimit { .. }),
            "expected Capability::DispatchGridLimit, got {:?}",
            refusal.missing
        );
    }

    /// SC-001 (card 669, GPU-free): the refusal `try_plan_contraction` raises while probing a claimed
    /// over-cap block-diagonal contraction (`blocks = 2`, `m_per_block = 1200`, `out_per_block = 8`,
    /// `K = 32`, Q4_0: `tiles = 20`, `y_groups = 5` above the fixture `max_grid = [4, 4, 4]`) reaches
    /// the `compile()` caller as the typed `Capability::DispatchGridLimit` refusal naming the
    /// contracted equation. When `revert_unplannable_rewrites` puts the decomposition back, the
    /// recorded root refusal is preserved instead of being masked by the restored graph's downstream
    /// escape refusal (card 658, ADR-0104's pipeline-entry diagnostic).
    ///
    /// Mutation: drop the recorded refusal in the revert path (card 669); this row sees the movement
    /// escape error above and fails.
    #[test]
    fn over_cap_block_diagonal_compile_reports_the_grid_refusal_not_the_escape_symptom() {
        let (blocks, m_per_block, out_per_block, k) = (2usize, 1200usize, 8usize, 32usize);
        let descriptor =
            PackedWeight::try_new(WeightFormat::Q4_0, [blocks * out_per_block, k]).unwrap();
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::f32(vec![blocks, m_per_block, k]),
            )
            .unwrap();
        let out_value = poot_graph_ir::test_support::packed_graphs::packed_block_diagonal_linear(
            &builder, x, "layer", descriptor, blocks, None,
        )
        .unwrap();
        let out_id = out_value.id();
        let graph = builder.finish(out_value).unwrap();
        let target = Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: tiny_grid_caps(),
        };
        let options = CompileOptions::new(crate::CompileLimits::STANDARD);
        let Err(error) = compile(&graph, &target, &options) else {
            panic!("the over-cap contraction must not compile");
        };
        match error {
            CompileError::Plan(plan_error) => match *plan_error {
                PlanError::Refused(refusal) => {
                    assert_eq!(
                        refusal.eqn, out_id,
                        "the refusal must name the contracted equation"
                    );
                    assert!(
                        matches!(refusal.op, OpKind::PackedContraction { .. }),
                        "refusal must name the PackedContraction, got {:?}",
                        refusal.op
                    );
                    assert!(
                        matches!(refusal.missing, Capability::DispatchGridLimit { .. }),
                        "expected Capability::DispatchGridLimit, got {:?}",
                        refusal.missing
                    );
                }
                other => panic!("expected PlanError::Refused, got {other:?}"),
            },
            other => panic!(
                "expected the typed planner refusal behind the reverted claim, got {other:?}"
            ),
        }
    }

    /// The graph and equation index of one claimed indexed packed contraction: `rows` rows of an `experts`-expert
    /// stacked Q8_0 table of `out` outputs over `k` inputs.
    fn indexed_eqn(
        rows: usize,
        experts: usize,
        out: usize,
        k: usize,
    ) -> (poot_graph_ir::Graph, usize) {
        let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [out, k]).unwrap();
        let table = poot_graph_ir::test_support::packed_graphs::PackedExpertStack {
            stack: poot_graph_ir::test_support::packed_graphs::TEST_STACK,
            descriptor,
            experts,
        };
        let builder = Builder::for_tests();
        let x = builder
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![rows, k]))
            .unwrap();
        let ids = builder
            .slot_named(
                Slot::Activation,
                "ids",
                TensorType::new(vec![rows], poot_tensor::DType::I32),
            )
            .unwrap();
        let y = poot_graph_ir::test_support::packed_graphs::packed_indexed_linear(
            &builder, x, ids, &table,
        )
        .unwrap();
        let graph = builder.finish(y).unwrap();
        let index = graph
            .eqns()
            .iter()
            .position(|eqn| matches!(eqn.op, OpKind::PackedContraction { .. }))
            .expect("the builder emits the claimed contraction");
        (graph, index)
    }

    /// The plan of equation `index` as `compile` sees it: after the production `group_expert_rows` pass, which groups
    /// the rows of a contraction the planner tiles (POOT-1451) and leaves a Gemv's per row.
    fn plan_indexed(
        graph: &poot_graph_ir::Graph,
        index: usize,
        caps: &DeviceCaps,
    ) -> Result<crate::Plan, PlanError> {
        let limits = crate::test_support::roomy_body_limits();
        let backend = Backend::SpirvVulkan;
        let grouped = crate::passes::group_expert_rows(
            graph,
            |g, eqn| super::packed_grouping_candidate(g, eqn, backend, caps, limits, None),
            |_, shapes| poot_kernelgen::RegisterTiling::grouped_block(shapes, caps),
        )
        .expect("the grouping commits");
        let out = graph.eqns()[index].out;
        let eqn = grouped
            .eqns()
            .iter()
            .find(|eqn| eqn.out == out)
            .expect("the contraction keeps its value");
        crate::planner::test_only::plan_eqn(&grouped, eqn, backend, caps, &limits)
    }

    /// A decode-sized indexed packed contraction (few enough rows that the cost model picks the per-row Gemv) is the Gemv. Its metadata is `[K,
    /// N, M, x_groups, tile_offset, E, slab_words..]` (the planner's stride is the descriptor's word-padded slab), and a row
    /// count whose workgroups exceed the device's X extent widens `cols` (columns per workgroup) until the grid
    /// fits, rather than folding or refusing. Mutation: leave `cols` at the occupancy choice (`find(|_| true)`);
    /// the grid exceeds the fixture limit of 4 and this row goes red.
    #[test]
    fn an_indexed_contraction_widens_its_gemv_columns_to_fit_the_grid() {
        let (graph, index) = indexed_eqn(5, 4, 8, 64);
        let plan = plan_indexed(&graph, index, &tiny_grid_caps()).unwrap();
        let Some(Dispatch {
            launch: Launch { grid, meta },
            ..
        }) = plan.single()
        else {
            panic!("expected a single dispatch, got {plan:?}");
        };
        let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [8, 64]).unwrap();
        let slab = descriptor.slab_words(poot_quant::SourceRole::Blocks) as u32;
        assert_eq!(
            meta.as_slice(),
            [64, 8, 5, 0, 0, 4, slab],
            "[K, N, M, x_groups, tile_offset, E, slab_words]"
        );
        let workgroups = grid[0] / 256;
        assert!(
            (1..=4).contains(&workgroups) && grid[1] == 1,
            "40 outputs fit the 4-workgroup X extent: {grid:?}"
        );
    }

    /// Tiles past what the folded grid can address (here 63 tiles of 16 rows against a 4 x 4 fixture grid) are a typed
    /// `DispatchGridLimit` refusal naming the equation, never a truncated launch; a source whose expert slabs
    /// exceed 32-bit word offsets (~16 GiB) is a typed `DispatchSizeOverflow`, never wrapped offsets, while a
    /// 570 MB stack (past 2^32 bits / 512 MiB, within 2^32 - 1 words) plans cleanly. Mutation: drop the
    /// word-offset check in `plan_indexed`; the 18.25 GB table plans and this row goes red.
    #[test]
    fn an_indexed_contraction_beyond_the_grid_or_the_word_range_is_a_typed_refusal() {
        let refusal =
            |graph: &poot_graph_ir::Graph, index: usize, caps: &DeviceCaps| match plan_indexed(
                graph, index, caps,
            ) {
                Err(PlanError::Refused(refusal)) => {
                    assert!(
                        matches!(refusal.op, OpKind::PackedContraction { .. }),
                        "{:?}",
                        refusal.op
                    );
                    refusal.missing
                }
                other => panic!("expected a refusal, got {other:?}"),
            };
        let (graph, index) = indexed_eqn(1000, 4, 8, 64);
        assert!(matches!(
            refusal(&graph, index, &tiny_grid_caps()),
            Capability::DispatchGridLimit { .. }
        ));
        // 16 experts of Q8_0 `[4096, 8192]`: 35.6 MB each, 570 MB as one source (past 2^32 bits, within 2^32 - 1 words).
        let (graph_570m, index_570m) = indexed_eqn(1, 16, 4096, 8192);
        let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [4096, 8192]).unwrap();
        assert!(
            16 * descriptor.slab_words(poot_quant::SourceRole::Blocks) * 32 > u32::MAX as usize,
            "the 570 MB fixture is past 2^32 bits"
        );
        plan_indexed(
            &graph_570m,
            index_570m,
            &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        )
        .expect("570 MB expert stack plans with 32-bit word offsets");
        // 512 experts of Q8_0 `[4096, 8192]`: 18.25 GB (4.56 G words), past `u32::MAX` words.
        let (graph, index) = indexed_eqn(1, 512, 4096, 8192);
        assert!(
            512 * descriptor.slab_words(poot_quant::SourceRole::Blocks) > u32::MAX as usize,
            "the 18.25 GB fixture is past 2^32 - 1 words"
        );
        assert!(matches!(
            refusal(
                &graph,
                index,
                &poot_test_util::device_caps::wgpu_rdna3_igpu()
            ),
            Capability::DispatchSizeOverflow
        ));
    }

    /// SC-001 (card 658, GPU-free): the real `wgpu_rdna3_igpu` grid cap, not a
    /// fixture - `blocks = 8, m_per_block = 65536, out_per_block = 2048` is `out_numel = 1,073,741,824 >
    /// 4,194,240`, past the `out_numel.div_ceil(64) > 65_535` threshold where an elementwise request is widened
    /// from 64 to 256 lanes - round 1's own reproduction showed a widened Tiled body computes wrong values
    /// at this scale (`element 0: got
    /// 120.47945 want 570.88153`). `tiles = 8 * ceil(65536/128) * ceil(2048/128) = 65,536` (the 128 x 128
    /// tile the occupancy model gives so long a contraction) exceeds `max_grid[0] = 65_535`, folding to
    /// `(x_groups, y_groups) = (65_535, 2)`. This is the one test
    /// that actually exercises a contraction request's ownership of its launch at the scale the
    /// hazard fires at - the fold-success/refusal rows above use a `max_grid: [4, 4, 4]` fixture four
    /// orders of magnitude below it, so a widened launch left them green.
    ///
    /// Mutation: make `KernelRequest::launch` (poot-kernelgen `request/spec.rs`) declare
    /// `Elementwise { workgroup_x: 1 }` for `Contraction` requests. Red: planning refuses with
    /// `WorkgroupNotDeclared { declared: 1, actual: 256 }` - the declared launch does not match the
    /// tiled body's baked 256 lanes. Restored; green.
    #[test]
    fn over_cap_tiled_contraction_at_real_wgpu_caps_keeps_the_baked_workgroup() {
        let (blocks, m_per_block, out_per_block) = (8usize, 65536usize, 2048usize);
        let out_numel = blocks * m_per_block * out_per_block;
        assert!(
            out_numel > 4_194_240,
            "fixture must be above the widening threshold: {out_numel}"
        );
        let (graph, index) = over_cap_tiled_eqn(blocks, m_per_block, out_per_block);
        let eqn = &graph.eqns()[index];
        let plan = crate::planner::test_only::plan_eqn(
            &graph,
            eqn,
            Backend::SpirvVulkan,
            // No watchdog budget and no tile ceiling: this row is the fold at real grid scale as one dispatch,
            // not a split (`a_packed_tiled_contraction_over_the_watchdog_budget_splits_into_tile_ranges`).
            &DeviceCaps {
                watchdog_budget: None,
                known_miscompiles: poot_target::KnownMiscompiles::NONE,
                ..poot_test_util::device_caps::wgpu_rdna3_igpu()
            },
            &crate::test_support::roomy_body_limits(),
        )
        .unwrap_or_else(|error| panic!("expected a bounded plan, got a refusal: {error}"));
        let Some(Dispatch {
            body,
            launch: Launch { grid, meta },
            ..
        }) = plan.single()
        else {
            panic!("expected a single dispatch, got {plan:?}");
        };
        let grid = *grid;
        assert_eq!(
            body.workgroup_size,
            [256, 1, 1],
            "no widening may touch this arm's baked 256-lane workgroup at real scale"
        );
        assert_eq!(
            grid,
            [65_535 * 256, 2, 1],
            "folded grid at real wgpu caps: x_groups=65_535, y_groups=2"
        );
        assert_eq!(
            meta.get(3),
            Some(&65_535),
            "metadata[3] carries the folded x_groups"
        );
    }

    /// An indexed packed contraction above the decode row count is the register-tiled schedule over its rows grouped
    /// by expert, and above the device's X extent its grid folds onto `GroupY` (the wgpu Gemv-body route refused such
    /// a prefill as `DispatchGridLimit` once it passed 16.7M outputs): `M = 4096` rows of an `N = 8192` Q8_0 table is
    /// 33.5M outputs; grouped at a 128-row block (the 16x16 lane grid of 8x8 register tiles) its 36 row tiles by 64
    /// column tiles fold onto a fixture X extent of 1024 as `(1024, 3)`, the workgroup staying the baked 256 lanes and
    /// the metadata carrying the grid's rows (the grouping's positions), `x_groups` and `E`. The fixture drops the watchdog budget and the workgroup ceiling, so the fold is one
    /// dispatch rather than a split. Mutation: in `plan_indexed` answer `packed_indexed_gemv` with `Some` for every
    /// `m`; the plan is a Gemv whose grid is refused, and this row goes red.
    #[test]
    fn a_prefill_indexed_contraction_above_the_gemv_grid_plans_a_folded_tiled_schedule() {
        let (rows, out) = (4096usize, 8192usize);
        let (graph, index) = indexed_eqn(rows, 4, out, 64);
        let caps = DeviceCaps {
            max_grid: [1024, 65_535, 65_535],
            watchdog_budget: None,
            known_miscompiles: poot_target::KnownMiscompiles::NONE,
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        };
        assert!(
            rows * out > 65_535 * 256,
            "the fixture is past the Gemv-body route's {} outputs",
            65_535 * 256
        );
        let plan = plan_indexed(&graph, index, &caps).unwrap_or_else(|error| panic!("{error}"));
        let Some(Dispatch {
            body,
            launch: Launch { grid, meta },
            ..
        }) = plan.single()
        else {
            panic!("expected a single dispatch, got {plan:?}");
        };
        // The grid's rows are the grouping's padded positions at the 128-row block (POOT-1451).
        let positions = poot_graph_ir::ExpertGrouping {
            rows,
            experts: 4,
            block: 128,
        }
        .positions();
        let tiles = positions.div_ceil(128) * out.div_ceil(128);
        assert_eq!(tiles, 36 * 64);
        assert_eq!(grid, &[1024 * 256, 3, 1], "folded grid");
        assert_eq!(body.workgroup_size, [256, 1, 1], "the baked tile workgroup");
        let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [out, 64]).unwrap();
        let slab = descriptor.slab_words(poot_quant::SourceRole::Blocks) as u32;
        assert_eq!(
            meta.as_slice(),
            [64, out as u32, positions as u32, 1024, 0, 4, slab],
            "[K, N, M, x_groups, tile_offset, E, slab_words]"
        );
    }

    /// The Gemv-or-grouped split follows the cost model, not a row count (POOT-1489): as the routed rows of a fixed table
    /// double, the plan is the Gemv (`x_groups` 0 in its metadata, one row of workgroups) and then, from one row count on,
    /// the register-tiled schedule over the rows grouped by expert (`x_groups` the tile count, the grid's rows the
    /// grouping's padded positions), and never the Gemv again. The table is 4 experts of 1024 outputs, so the many
    /// rows of the sweep share each expert's weight tile. Mutation: answer `gemv_wins` with `true` for every row count;
    /// the sweep never leaves the Gemv and this row goes red. Answer `false`; it never starts as one.
    #[test]
    fn an_indexed_contraction_is_a_gemv_until_the_cost_models_boundary_and_tiled_above_it() {
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let plan_of = |rows: usize| {
            let (graph, index) = indexed_eqn(rows, 4, 1024, 64);
            let plan = plan_indexed(&graph, index, &caps).unwrap();
            let Some(Dispatch {
                launch: Launch { grid, meta },
                ..
            }) = plan.single()
            else {
                panic!("expected a single dispatch at {rows} rows, got {plan:?}");
            };
            (grid.to_vec(), meta.clone())
        };
        // Up to 8192 rows: past 16384 rows of 1024 outputs the Gemv's workgroups no longer fit the device's X grid at any
        // width, and the rows are grouped for want of a Gemv, not for cost.
        let counts: Vec<usize> = std::iter::successors(Some(1usize), |rows| Some(rows * 2))
            .take_while(|&rows| rows <= 1 << 13)
            .collect();
        let tiled: Vec<bool> = counts.iter().map(|&rows| plan_of(rows).1[3] != 0).collect();
        assert!(!tiled[0], "one row is a Gemv: {tiled:?}");
        assert!(
            tiled[tiled.len() - 1],
            "many rows per expert are tiled: {tiled:?}"
        );
        let boundary = tiled.iter().position(|&tiled| tiled).unwrap();
        assert!(
            tiled[boundary..].iter().all(|&tiled| tiled),
            "the Gemv does not come back past the boundary: {tiled:?}"
        );
        let (gemv_grid, gemv_meta) = plan_of(counts[boundary - 1]);
        assert_eq!(gemv_meta[3], 0, "a Gemv carries no x_groups: {gemv_meta:?}");
        assert_eq!(gemv_grid[1], 1);
        let rows = counts[boundary];
        let (tiled_grid, tiled_meta) = plan_of(rows);
        // The grid's rows are the grouping's padded positions, so at least the routed rows.
        assert!(
            tiled_meta[2] as usize >= rows,
            "[M, x_groups]: {tiled_meta:?}"
        );
        assert!(
            tiled_meta[3] > 0 && tiled_grid[0] > 0,
            "{tiled_grid:?} {tiled_meta:?}"
        );
    }
}
