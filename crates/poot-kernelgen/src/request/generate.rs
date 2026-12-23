//! The one generator dispatch from a request to a body and its launch.

use super::{
    AttentionCombineSpec, AttentionSpec, BlockTopKSpec, Body, BodyBudget, BodyLimits, BodySize,
    BodyStage, CastSpec, ContractionSpec, DeltaChunkSpec, DenseTiledContraction, DeviceCaps, ENTRY,
    Generated, IndexedContraction, KernelGenError, KernelLaunch, KernelRequest, Layout,
    MovementSpec, PackedContraction, PackedRows, PointwiseForm, PointwiseSpec, RowGrid, RowSpec,
    ScanSpec, Schedule, SiblingGemvMode, SiblingGemvWeights, SiblingTiledWeights, StableRankSpec,
    StagedWeight, TiledExtents, TiledRead, ViewOperand, Workgroup, arg_top_k_dt, attention_body,
    attention_combine_body, attn_scores_v_gemv_lds, block_top_k_body, cast_bf16_to_f32,
    cast_f16_to_f32, cast_f32_to_bf16, cast_f32_to_f16, cast_i32_to_f32, delta_chunk_body,
    dense_contraction, dense_tiled_contraction, e4m3fn_packed_to_f32, expert_group,
    expert_group_histogram, expert_group_lanes, expert_group_prefix, expert_group_scatter,
    f32_to_e4m3fn_packed, fold_groups, fused_i32_views_grid, fused_i32_views_grid_pack,
    fused_row_parallel_views, fused_views, fused_views_vec4, generate_packed_q8_1,
    generate_sibling_q8_1, indexed_contraction, matmul_batched_accumulate_grid,
    matmul_batched_dt_grid, matmul_batched_epilogue_dt_grid, movement_body,
    packed_contraction_with_gemv_opts, packed_kernel, pointwise_size,
    quantize_activation_q8_1_body, reduce_last_dt, rope_dt, row_size, scan_body,
    sibling_contraction, sibling_tiled_contraction, stable_rank_body,
};

pub(super) fn leaf_shapes(leaves: &[ViewOperand]) -> Vec<&[usize]> {
    leaves.iter().map(|leaf| leaf.shape.as_slice()).collect()
}

pub(super) fn leaf_layouts(leaves: &[ViewOperand]) -> Vec<Layout> {
    leaves.iter().map(|leaf| leaf.layout.clone()).collect()
}

pub(super) fn unsupported(request: &'static str, reason: &'static str) -> KernelGenError {
    KernelGenError::Unsupported { request, reason }
}

pub(super) fn with(body: Body, launch: KernelLaunch) -> Result<Generated, KernelGenError> {
    Ok(Generated { body, launch })
}

/// The bound every [`poot_kernel_ir::Ty::Usize`] value of `req`'s generated body stays under, as a function of the
/// longest element count bound to any of its params (POOT-1405, POOT-1759), or `None` for a body that forms an
/// unbounded index from a value it reads out of a buffer, or whose index structure no generator here vouches for.
/// The planner narrows a dispatch's index math to 32 bits only under such a bound
/// ([`poot_kernel_ir::IndexWidth::U32`]).
///
/// Covered families:
/// - Decode Gemv (`DenseGemv`, `Packed` `Blocks` + `OperandStorage::Blocks`, `SiblingGemv`): indices are formed
///   from launch, metadata, and buffer lengths; `scale` is `per_word` (dense) or `1` (word-addressed packed
///   blocks), plus run, column, local block-bit, and 64-bit window slack.
/// - Tiled contractions (`DenseTiled`, `Packed` `Blocks` + `OperandStorage::Blocks` `RegisterTiled`/`FragmentTiled`):
///   all tile/block/round coordinates and buffer indices are formed from launch, metadata, and `out.len()`; when
///   `grid[1] > 1` (2-D grid fold), padding workgroups can form unclamped `row` up to `3 * n + 2 * edge` before
///   clamping, so `scale` is at least `3` when `grid[1] > 1`. Planar formats and `PackedRows::Indexed` return `None`.
/// - Dense/split-key `Attention`, `AttentionRows`, and `AttentionCombine`: all buffer indices stay within their
///   bound lengths (`KeyLayout::Paged` reads unclamped block ids from a buffer and returns `None`).
/// - `Scan` and `DeltaChunk`: all sequence, state, scratch, and LDS indices stay within the bound
///   parameter lengths (`scale = 2` for 2-D grid fold).
pub fn index_bound(req: &KernelRequest) -> Option<poot_kernel_ir::IndexBound> {
    let packed_format_slack = |format: poot_quant::WeightFormat| -> Option<u32> {
        match format.descriptor().storage {
            poot_quant::OperandStorage::Blocks(layout) => {
                u32::try_from(layout.bytes.checked_mul(8)?.checked_add(256)?).ok()
            }
            poot_quant::OperandStorage::Planar(_) => {
                let group_slack: usize = match format {
                    poot_quant::WeightFormat::Gptq {
                        groups: poot_quant::GroupMap::Indexed { .. },
                    } => return None,
                    poot_quant::WeightFormat::Gptq {
                        groups: poot_quant::GroupMap::Contiguous { size },
                    }
                    | poot_quant::WeightFormat::Awq { group_size: size } => size.get(),
                    _ => 128,
                };
                u32::try_from(group_slack.checked_add(512)?).ok()
            }
        }
    };
    let gemv_slack = |width: u32, unroll: u32| {
        width
            .checked_mul(unroll)?
            .checked_add(unroll)?
            .checked_add(width)?
            .checked_add(64)
    };
    let tiled_slack = |schedule: Schedule| -> Option<u32> {
        let tiling = crate::RegisterTiling::of(schedule)?;
        let (edge_m, edge_n) = tiling.output_tile();
        let depth = tiling.depth();
        let run = tiling.run().get() as usize;
        let stages = match tiling.pipeline() {
            crate::StagePipeline::Single => 1,
            crate::StagePipeline::DoubleAsync => 2,
        };
        let lds_elems = edge_m
            .checked_add(edge_n)?
            .checked_mul(depth.checked_add(16)?)?
            .checked_mul(stages)?;
        let slack = edge_m
            .max(edge_n)
            .checked_mul(2)?
            .checked_add(depth.checked_mul(2)?)?
            .checked_add(run)?
            .checked_add(lds_elems)?
            .checked_add(64)?;
        u32::try_from(slack).ok()
    };
    let attention_bound = |spec: &AttentionSpec| -> Option<poot_kernel_ir::IndexBound> {
        if matches!(spec.key, poot_graph_ir::KeyLayout::Paged { .. }) {
            return None;
        }
        let mask_slack: usize = match spec.mask {
            crate::MaskKind::Broadcast | crate::MaskKind::PerHead => 0,
            crate::MaskKind::Causal { window } => window.unwrap_or(0),
            crate::MaskKind::Blocks { ratio, k } => k.checked_add(2)?.checked_mul(ratio)?,
        };
        let sched_slack: usize = match spec.schedule {
            crate::AttentionSchedule::Tiled { br, bc, .. } => {
                let lds_elems = spec
                    .tiled_lds_bytes()
                    .and_then(Result::ok)
                    .map_or(0, |bytes| bytes / 2);
                br.checked_add(bc)?.checked_add(lds_elems)?
            }
            crate::AttentionSchedule::Streaming { lanes, walk } => spec
                .dk
                .checked_add(spec.dv)?
                .checked_add(lanes)?
                .checked_add(walk.cluster)?
                .checked_add(walk.run)?
                .checked_add(256)?,
            crate::AttentionSchedule::SplitKv { lanes, splits, .. } => spec
                .dk
                .checked_add(spec.dv)?
                .checked_add(lanes)?
                .checked_add(splits)?
                .checked_add(256)?,
        };
        let slack = mask_slack.checked_add(sched_slack)?.checked_add(64)?;
        Some(poot_kernel_ir::IndexBound {
            scale: 2,
            slack: u32::try_from(slack).ok()?,
        })
    };
    match req {
        KernelRequest::Contraction(ContractionSpec::DenseGemv {
            weight,
            schedule: Schedule::Gemv { width, unroll, .. },
            k,
            prologue,
            ..
        }) => {
            let pro_slack = prologue
                .as_ref()
                .map_or(0u32, |_| u32::try_from(*k).unwrap_or(u32::MAX));
            Some(poot_kernel_ir::IndexBound {
                scale: crate::helpers::WeightLane::of("index_bound", *weight)
                    .ok()?
                    .per_word() as u32,
                slack: gemv_slack(*width, *unroll)?.checked_add(pro_slack)?,
            })
        }
        KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule,
            grid,
            ..
        })) => {
            let per_word = match weight {
                crate::DenseTiledWeight::Nk(storage) => {
                    crate::helpers::WeightLane::of("index_bound", *storage)
                        .ok()?
                        .per_word() as u32
                }
                crate::DenseTiledWeight::KnF32 => 1,
            };
            let scale = if grid[1] > 1 {
                per_word.max(3)
            } else {
                per_word
            };
            Some(poot_kernel_ir::IndexBound {
                scale,
                slack: tiled_slack(*schedule)?,
            })
        }
        KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format,
            rows: PackedRows::Blocks | PackedRows::Indexed,
            schedule: Schedule::Gemv { width, unroll, .. },
            prologue,
            ..
        })) => {
            let format_slack = packed_format_slack(*format)?;
            let pro_slack = prologue
                .as_ref()
                .map_or(0u32, |p| u32::try_from(p.kernel.n_cols).unwrap_or(u32::MAX));
            Some(poot_kernel_ir::IndexBound {
                scale: 1,
                slack: gemv_slack(*width, *unroll)?
                    .checked_add(format_slack)?
                    .checked_add(pro_slack)?,
            })
        }
        KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format,
            rows: PackedRows::Blocks,
            schedule: schedule @ (Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. }),
            grid,
            ..
        })) => {
            let format_slack = packed_format_slack(*format)?;
            Some(poot_kernel_ir::IndexBound {
                scale: if grid[1] > 1 { 3 } else { 1 },
                slack: tiled_slack(*schedule)?.checked_add(format_slack)?,
            })
        }
        KernelRequest::Contraction(ContractionSpec::Indexed(IndexedContraction {
            weight,
            schedule: Schedule::Gemv { width, unroll, .. },
            ..
        })) => Some(poot_kernel_ir::IndexBound {
            scale: crate::helpers::WeightLane::of("index_bound", *weight)
                .ok()?
                .per_word() as u32,
            slack: gemv_slack(*width, *unroll)?,
        }),
        KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec)) => {
            let Schedule::Gemv { width, unroll, .. } = spec.schedule else {
                return None;
            };
            let (scale, block_slack) = match spec.weights {
                SiblingGemvWeights::Dense(weight) => (
                    crate::helpers::WeightLane::of("index_bound", weight)
                        .ok()?
                        .per_word() as u32,
                    0,
                ),
                SiblingGemvWeights::Packed(format)
                | SiblingGemvWeights::PackedIndexed { format, .. } => {
                    (1, packed_format_slack(format)?)
                }
            };
            let wg_slack = match &spec.mode {
                SiblingGemvMode::Separate { .. } => u32::try_from(spec.workgroups()?).ok()?,
                SiblingGemvMode::Combined { .. } => 0,
            };
            let pro_slack = spec
                .prologue
                .as_ref()
                .map_or(0u32, |_| u32::try_from(spec.k).unwrap_or(u32::MAX));
            Some(poot_kernel_ir::IndexBound {
                scale,
                slack: gemv_slack(width, unroll)?
                    .checked_add(block_slack)?
                    .checked_add(wg_slack)?
                    .checked_add(pro_slack)?,
            })
        }
        KernelRequest::Contraction(ContractionSpec::SiblingTiled(spec)) => {
            let (base_scale, format_slack) = match spec.weights {
                SiblingTiledWeights::Dense(storage) => (
                    crate::helpers::WeightLane::of("index_bound", storage)
                        .ok()?
                        .per_word() as u32,
                    0u32,
                ),
                SiblingTiledWeights::Packed(format) => (1u32, packed_format_slack(format)?),
                SiblingTiledWeights::PackedIndexed { .. } => return None,
            };
            let scale = if spec.grid[1] > 1 {
                base_scale.max(3)
            } else {
                base_scale
            };
            let tiling = crate::RegisterTiling::of(spec.schedule)?;
            let (_, edge_n) = tiling.output_tile();
            let (total_n_tiles, extra_b_lds): (u32, u32) = if spec.combined.is_some() {
                let n_0 = spec.ns.first().copied()?;
                let extra_sibs = spec.ns.len().saturating_sub(1);
                let extra_elems = extra_sibs
                    .checked_mul(edge_n)?
                    .checked_mul(tiling.depth().checked_add(16)?)?;
                (
                    u32::try_from(n_0.div_ceil(edge_n)).ok()?,
                    u32::try_from(extra_elems).ok()?,
                )
            } else {
                let tiles = spec
                    .ns
                    .iter()
                    .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s.div_ceil(edge_n)))
                    .and_then(|v| u32::try_from(v).ok())?;
                (tiles, 0u32)
            };
            Some(poot_kernel_ir::IndexBound {
                scale,
                slack: tiled_slack(spec.schedule)?
                    .checked_add(format_slack)?
                    .checked_add(total_n_tiles)?
                    .checked_add(extra_b_lds)?,
            })
        }
        KernelRequest::Attention(spec) => attention_bound(spec),
        KernelRequest::AttentionRows(run) => attention_bound(&run.spec),
        KernelRequest::AttentionCombine(spec) => {
            let slack = spec.dv.checked_add(spec.lanes)?.checked_add(64)?;
            Some(poot_kernel_ir::IndexBound {
                scale: 2,
                slack: u32::try_from(slack).ok()?,
            })
        }
        KernelRequest::Scan(spec) => {
            let state_cols = spec.state_cols();
            let lds_elems = spec.rows.checked_mul(state_cols)?.checked_add(
                2usize
                    .checked_mul(spec.row_split)?
                    .checked_mul(state_cols)?,
            )?;
            let slack = lds_elems
                .checked_add(state_cols)?
                .checked_add(spec.width)?
                .checked_add(spec.rows)?
                .checked_add(64)?;
            Some(poot_kernel_ir::IndexBound {
                scale: 2,
                slack: u32::try_from(slack).ok()?,
            })
        }
        KernelRequest::DeltaChunk(_) => Some(poot_kernel_ir::IndexBound {
            scale: 2,
            slack: 32_768,
        }),
        _ => None,
    }
}

/// Generate the kernel `req` names.
///
/// A pure function of its arguments. A request the target cannot state returns
/// [`KernelGenError::Unsupported`]; a request that violates a generator's own precondition returns that
/// generator's error. Neither panics.
///
/// `limits` caps the body (instructions and locals). A request whose size follows from its recipe (a
/// fused pointwise or row region, where one graph can ask for any number of steps) is refused from its
/// checked conservative size before a generator builds anything; every other body is measured once built
/// and refused rather than returned. Either way the refusal is [`KernelGenError::BodyLimit`].
pub fn generate(
    req: &KernelRequest,
    caps: &DeviceCaps,
    limits: &BodyLimits,
) -> Result<Generated, KernelGenError> {
    if let Some(size) = recipe_size(req) {
        BodyBudget::new(*limits).reserve(req.family(), BodyStage::Sizing, size)?;
    }
    let generated = build(req, caps)?;
    BodyBudget::new(*limits).reserve(
        req.family(),
        BodyStage::Finished,
        BodySize::of(&generated.body),
    )?;
    Ok(generated)
}

/// The checked size bound of a request whose body grows with its recipe, before it is generated.
pub(super) fn recipe_size(req: &KernelRequest) -> Option<BodySize> {
    match req {
        KernelRequest::Pointwise(spec) => {
            let pack_lanes = match &spec.form {
                PointwiseForm::ExactI32Packed { pack, .. } => pack.len(),
                PointwiseForm::Float { .. }
                | PointwiseForm::FloatVec4 { .. }
                | PointwiseForm::ExactI32 { .. } => 0,
            };
            let vec4 = matches!(spec.form, PointwiseForm::FloatVec4 { .. });
            Some(pointwise_size(
                &spec.kernel,
                spec.out_shape.len(),
                pack_lanes,
                vec4,
            ))
        }
        KernelRequest::Row(RowSpec::Fused {
            row_shape,
            kernel,
            width,
            schedule,
            ..
        }) => Some(row_size(kernel, row_shape.len(), *width, *schedule)),
        KernelRequest::Row(RowSpec::FusedArms(spec)) => Some(crate::fused::row_arms_size(spec)),
        _ => None,
    }
}

pub(super) fn build(req: &KernelRequest, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    match req {
        KernelRequest::Cast(spec, workgroup) => cast(spec, *workgroup),
        KernelRequest::Pointwise(spec) => pointwise(spec, caps),
        KernelRequest::Row(spec) => row(spec, caps),
        KernelRequest::Contraction(spec) => contraction(spec, caps),
        KernelRequest::Attention(spec) => attention(spec, 0..spec.workgroups(), caps),
        KernelRequest::AttentionRows(run) => attention(
            &run.spec,
            run.first..run.first.saturating_add(run.count),
            caps,
        ),
        KernelRequest::AttentionCombine(spec) => attention_combine(spec, caps),
        KernelRequest::Scan(spec) => scan(spec, caps),
        KernelRequest::DeltaChunk(spec) => delta_chunk(spec, caps),
        KernelRequest::BlockTopK(spec) => block_top_k(spec, caps),
        KernelRequest::StableRank(spec) => stable_rank(spec, caps),
        KernelRequest::Movement(spec) => movement(spec, caps),
        KernelRequest::Packed(spec) => {
            let body = packed_kernel(spec.name, spec.spec)?;
            Ok(Generated {
                body,
                launch: KernelLaunch {
                    grid: spec.grid,
                    meta: Some(spec.meta.clone()),
                },
            })
        }
        KernelRequest::Rope(spec) => {
            let body = rope_dt(
                ENTRY,
                spec.dt.clone(),
                &spec.x_shape,
                &spec.cos_shape,
                spec.rot,
            )?;
            with(spec.workgroup.shape(body), KernelLaunch::flat(spec.numel))
        }
        KernelRequest::TopK(spec) => {
            let rows = spec.numel.checked_div(spec.k).unwrap_or(0);
            let (x, y) = fold_groups(rows.max(1), caps.max_grid[0]);
            let cap_wg = caps
                .max_workgroup_invocations
                .min(caps.max_workgroup_size[0]) as usize;
            let wg = spec
                .e
                .next_power_of_two()
                .clamp(32, spec.workgroup.lanes())
                .min(cap_wg)
                .max(1);
            with(
                arg_top_k_dt(ENTRY, spec.e, spec.k, rows, wg, x),
                KernelLaunch::grid([(x * wg) as u32, y as u32, 1]),
            )
        }
        KernelRequest::ExpertGroup(spec) => match spec.stage {
            super::ExpertGroupStage::Single => with(
                expert_group(ENTRY, spec.experts, spec.block),
                KernelLaunch::flat(expert_group_lanes()),
            ),
            super::ExpertGroupStage::Histogram { groups } => {
                let threads = groups.saturating_mul(expert_group_lanes());
                with(
                    expert_group_histogram(ENTRY, spec.experts),
                    KernelLaunch::flat(threads),
                )
            }
            super::ExpertGroupStage::Prefix => with(
                expert_group_prefix(ENTRY, spec.experts, spec.block),
                KernelLaunch::flat(expert_group_lanes()),
            ),
            super::ExpertGroupStage::Scatter { groups } => {
                let threads = groups.saturating_mul(expert_group_lanes());
                with(
                    expert_group_scatter(ENTRY, spec.experts, spec.block),
                    KernelLaunch::flat(threads),
                )
            }
        },
        KernelRequest::QuantizeActivationQ8_1(spec) => {
            let body = quantize_activation_q8_1_body(
                ENTRY,
                spec.input_ty.clone(),
                caps.rounding_conversions,
            )?;
            with(
                body,
                KernelLaunch {
                    grid: spec.grid,
                    meta: Some(spec.meta.clone()),
                },
            )
        }
        KernelRequest::GreedyPick(_) => Err(unsupported(
            "greedy_pick",
            "greedy pick is an AIE serialized schedule; GPU targets use the imported argmax kernels",
        )),
    }
}

pub(super) fn cast(spec: &CastSpec, workgroup: Workgroup) -> Result<Generated, KernelGenError> {
    let body = match spec {
        CastSpec::F32ToBf16 { .. } => cast_f32_to_bf16(ENTRY),
        CastSpec::F32ToF16 { .. } => cast_f32_to_f16(ENTRY),
        CastSpec::F16ToF32 { .. } => cast_f16_to_f32(ENTRY),
        CastSpec::Bf16ToF32 { .. } => cast_bf16_to_f32(ENTRY),
        CastSpec::I32ToF32 { .. } => cast_i32_to_f32(ENTRY),
        CastSpec::F32ToE4m3 { row_len, .. } => f32_to_e4m3fn_packed(ENTRY, *row_len)?,
        CastSpec::E4m3ToF32 { row_len, .. } => e4m3fn_packed_to_f32(ENTRY, *row_len)?,
    };
    with(workgroup.shape(body), KernelLaunch::flat(spec.threads()))
}

pub(super) fn pointwise(
    spec: &PointwiseSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let shapes = leaf_shapes(&spec.leaves);
    let layouts = leaf_layouts(&spec.leaves);
    match &spec.form {
        PointwiseForm::Float { fold } => with(
            fold.shape(fused_views(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                fold.x_groups(caps),
                caps.rounding_conversions,
            )?),
            fold.launch(caps),
        ),
        PointwiseForm::FloatVec4 { fold } => with(
            fold.shape(fused_views_vec4(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                fold.x_groups(caps),
            )?),
            fold.launch(caps),
        ),
        PointwiseForm::ExactI32 { fold } => with(
            fold.shape(fused_i32_views_grid(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                fold.x_groups(caps),
            )?),
            fold.launch(caps),
        ),
        PointwiseForm::ExactI32Packed { pack, workgroup } => {
            let body = fused_i32_views_grid_pack(
                ENTRY,
                &spec.out_shape,
                &shapes,
                &layouts,
                &spec.kernel,
                None,
                pack,
            )?;
            let threads = packed_threads(spec.numel, pack.len());
            with(workgroup.shape(body), KernelLaunch::flat(threads))
        }
    }
}

/// The threads of an exact-I32 region over `numel` outputs whose row-folded pack builds each word from `lanes`
/// outputs: one per packed word, not one per output element. An unpacked region (`lanes == 0`) launches one
/// per element.
pub fn packed_threads(numel: usize, lanes: usize) -> usize {
    numel.checked_div(lanes).map_or(numel, |words| words.max(1))
}

pub(super) fn row(spec: &RowSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    match spec {
        RowSpec::Fused {
            row_shape,
            numel,
            leaves,
            kernel,
            width,
            schedule,
        } => {
            // One workgroup of `width` lanes per row, or `width` independent rows per workgroup
            // when `schedule.multi_row` is set; workgroups fold onto a 2-D grid past the X cap.
            let rows = (numel / kernel.n_cols.max(1)).max(1);
            let workgroups = if schedule.multi_row {
                rows.div_ceil((*width).max(1)).max(1)
            } else {
                rows
            };
            let (x, y) = fold_groups(workgroups, caps.max_grid[0]);
            let body = fused_row_parallel_views(
                ENTRY,
                row_shape,
                &leaf_shapes(leaves),
                &leaf_layouts(leaves),
                kernel,
                RowGrid {
                    width: *width,
                    x_groups: x,
                    schedule: *schedule,
                },
                caps.rounding_conversions,
            )?;
            with(body, KernelLaunch::grid([(x * width) as u32, y as u32, 1]))
        }
        RowSpec::FusedArms(spec) => {
            let total_rows: usize = spec
                .arms
                .iter()
                .map(|arm| arm.num_rows)
                .sum::<usize>()
                .max(1);
            let (x, y) = fold_groups(total_rows, caps.max_grid[0]);
            let body = crate::fused::fused_row_arms(ENTRY, spec, x, caps.rounding_conversions)?;
            let threads_x = x.saturating_mul(spec.width);
            with(body, KernelLaunch::grid([threads_x as u32, y as u32, 1]))
        }
        RowSpec::ReduceLast {
            dt,
            op,
            input,
            cols,
            init_bits,
            numel,
            workgroup,
        } => with(
            workgroup.shape(reduce_last_dt(
                ENTRY,
                dt.clone(),
                *op,
                input,
                *cols,
                f32::from_bits(*init_bits),
            )?),
            KernelLaunch::flat(*numel),
        ),
    }
}

pub(super) fn contraction(
    spec: &ContractionSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let require_async_support = |schedule: Schedule, request: &'static str| {
        if matches!(
            schedule,
            Schedule::FragmentTiled {
                pipeline: crate::StagePipeline::DoubleAsync,
                ..
            }
        ) && !caps.async_global_to_lds
        {
            Err(unsupported(
                request,
                "device does not support async global-to-LDS copy",
            ))
        } else {
            Ok(())
        }
    };
    match spec {
        ContractionSpec::Serial {
            dt,
            epilogue,
            shapes,
            fold,
        } => {
            let body = match epilogue {
                Some(epilogue) => matmul_batched_epilogue_dt_grid(
                    ENTRY,
                    dt.clone(),
                    shapes,
                    epilogue,
                    fold.x_groups(caps),
                    caps.rounding_conversions,
                )?,
                None => matmul_batched_dt_grid(
                    ENTRY,
                    dt.clone(),
                    &shapes.out_shape,
                    &shapes.a_shape,
                    &shapes.b_shape,
                    fold.x_groups(caps),
                    caps.rounding_conversions,
                ),
            };
            fold.contraction(body, caps)
        }
        ContractionSpec::Accumulate { shapes, fold } => fold.contraction(
            matmul_batched_accumulate_grid(
                ENTRY,
                &shapes.out_shape,
                &shapes.a_shape,
                &shapes.b_shape,
                fold.x_groups(caps),
            ),
            caps,
        ),
        ContractionSpec::AieFragment(_) | ContractionSpec::AieScalarTransposed { .. } => {
            Err(unsupported(
                "contraction",
                "an AIE core's tile program has no thread-grid schedule: serialized_schedule builds it",
            ))
        }
        ContractionSpec::DenseGemv {
            weight,
            schedule,
            k,
            n,
            epilogue,
            prologue,
        } => {
            schedule.require_gemv_registers(
                StagedWeight::Dense {
                    bits: crate::dense_value_bits(*weight),
                },
                caps,
                ENTRY,
            )?;
            let body = dense_contraction(
                ENTRY,
                *weight,
                *schedule,
                *k,
                epilogue.as_ref(),
                prologue.as_deref(),
                caps.rounding_conversions,
                caps.lds_bytes,
            )?;
            let threads = schedule.grid_threads(1, 1, *n);
            with(
                body,
                KernelLaunch {
                    grid: [threads as u32, 1, 1],
                    meta: Some(vec![*k as u32, *n as u32]),
                },
            )
        }
        ContractionSpec::Packed(PackedContraction {
            format,
            rows,
            schedule,
            epilogue,
            grid,
            meta,
            precision,
            activation_stored,
            broadcast_activation,
            prologue,
        }) => {
            require_async_support(*schedule, "packed_contraction")?;
            schedule.require_gemv_registers(
                StagedWeight::Packed(*format),
                caps,
                "packed_contraction",
            )?;
            let body = packed_contraction_with_gemv_opts(
                "packed_contraction",
                *format,
                *schedule,
                meta,
                epilogue.as_ref(),
                *rows,
                TiledRead {
                    precision: *precision,
                    activation_stored: *activation_stored,
                    conversions: caps.rounding_conversions,
                },
                caps.lds_bytes,
                *broadcast_activation,
                prologue.as_deref(),
            )?;
            with(
                body,
                KernelLaunch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
        ContractionSpec::AttnScoresVGemv {
            cap,
            d,
            width,
            numel,
        } => {
            let (x, y) = fold_groups(*numel, caps.max_grid[0]);
            with(
                attn_scores_v_gemv_lds(ENTRY, *cap, *d, *width, x),
                KernelLaunch::grid([(x * width) as u32, y as u32, 1]),
            )
        }
        ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule,
            epilogue,
            grid,
            meta,
            precision,
            activation_stored,
        }) => {
            require_async_support(*schedule, "dense_tiled_contraction")?;
            let extents = TiledExtents::of_meta_split_k("dense_tiled_contraction", meta)?;
            with(
                dense_tiled_contraction(
                    "dense_tiled",
                    *weight,
                    *schedule,
                    extents,
                    epilogue.as_ref(),
                    TiledRead {
                        precision: *precision,
                        activation_stored: *activation_stored,
                        conversions: caps.rounding_conversions,
                    },
                    caps.lds_bytes,
                )?,
                KernelLaunch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
        ContractionSpec::Indexed(IndexedContraction {
            schedule,
            layout,
            weight,
            epilogue,
            grid,
            meta,
            precision,
        }) => {
            require_async_support(*schedule, "indexed_contraction")?;
            schedule.require_gemv_registers(
                StagedWeight::Dense {
                    bits: crate::dense_value_bits(*weight),
                },
                caps,
                ENTRY,
            )?;
            with(
                indexed_contraction(
                    ENTRY,
                    *schedule,
                    *layout,
                    *weight,
                    meta,
                    epilogue.as_ref(),
                    *precision,
                    caps.rounding_conversions,
                    caps.lds_bytes,
                )?,
                KernelLaunch {
                    grid: *grid,
                    meta: Some(meta.clone()),
                },
            )
        }
        ContractionSpec::PackedQ8_1(spec) => with(
            generate_packed_q8_1(ENTRY, spec, caps)?,
            KernelLaunch {
                grid: spec.grid,
                meta: Some(spec.meta.clone()),
            },
        ),
        ContractionSpec::SiblingQ8_1(spec) => with(
            generate_sibling_q8_1(ENTRY, spec, caps)?,
            KernelLaunch {
                grid: spec.grid,
                meta: Some(spec.meta.clone()),
            },
        ),
        ContractionSpec::SiblingTiled(spec) => {
            let body = sibling_tiled_contraction("sibling_tiled", spec, caps)?;
            with(
                body,
                KernelLaunch {
                    grid: spec.grid,
                    meta: Some(spec.meta.clone()),
                },
            )
        }
        ContractionSpec::SiblingGemv(spec) => {
            let body = sibling_contraction(ENTRY, spec, caps)?;
            let threads = spec
                .grid_threads()
                .and_then(|t| u32::try_from(t).ok())
                .ok_or_else(|| KernelGenError::ExceedsBound {
                    generator: "sibling_gemv",
                    what: "total launch threads".to_string(),
                    value: usize::MAX,
                    bound: u32::MAX as usize,
                })?;
            with(
                body,
                KernelLaunch {
                    grid: [threads, 1, 1],
                    meta: Some(spec.metadata()),
                },
            )
        }
    }
}

/// The 2-D workgroup fold of `workgroups` onto `caps`' grid, refused when the Y extent it needs is past
/// the device's Y cap (a launch the device cannot make is not a launch).
pub(super) fn fold_within_grid(
    generator: &'static str,
    workgroups: usize,
    caps: &DeviceCaps,
) -> Result<(usize, usize), KernelGenError> {
    let (x, y) = fold_groups(workgroups, caps.max_grid[0]);
    if y > caps.max_grid[1] as usize {
        return Err(KernelGenError::ExceedsBound {
            generator,
            what: "workgroup rows".to_string(),
            value: y,
            bound: caps.max_grid[1] as usize,
        });
    }
    Ok((x, y))
}

pub(super) fn attention(
    spec: &AttentionSpec,
    rows: std::ops::Range<usize>,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    if matches!(
        spec.schedule,
        crate::AttentionSchedule::Tiled {
            micro: crate::AttentionMicro::Fragment {
                pipeline: crate::StagePipeline::DoubleAsync,
                ..
            },
            ..
        }
    ) && !caps.async_global_to_lds
    {
        return Err(unsupported(
            "attention_body",
            "device does not support async global-to-LDS copy",
        ));
    }
    let lanes = spec.schedule.lanes();
    // One workgroup of `lanes` threads per (batch, head, row[, split]) of the run, folded onto a 2-D grid past
    // the X cap.
    let (x, y) = fold_within_grid("attention_body", rows.len(), caps)?;
    with(
        attention_body(ENTRY, spec, rows, x, caps.rounding_conversions)?,
        KernelLaunch::grid([(x * lanes) as u32, y as u32, 1]),
    )
}

pub(super) fn attention_combine(
    spec: &AttentionCombineSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_within_grid("attention_combine_body", spec.rows, caps)?;
    with(
        attention_combine_body(ENTRY, spec, x)?,
        KernelLaunch::grid([(x * spec.lanes) as u32, y as u32, 1]),
    )
}

pub(super) fn scan(spec: &ScanSpec, caps: &DeviceCaps) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.workgroups(), caps.max_grid[0]);
    with(
        scan_body(ENTRY, spec, x)?,
        KernelLaunch::grid([(x * spec.cols) as u32, y as u32, 1]),
    )
}

pub(super) fn delta_chunk(
    spec: &DeltaChunkSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let body = delta_chunk_body(ENTRY, spec, caps.rounding_conversions)?;
    let lanes = spec.stage.lanes();
    if spec.x_groups > caps.max_grid[0] as usize {
        return Err(KernelGenError::ExceedsBound {
            generator: "delta_chunk_body",
            what: "workgroup columns".to_string(),
            value: spec.x_groups,
            bound: caps.max_grid[0] as usize,
        });
    }
    let workgroups = spec.workgroups().max(1);
    let y = workgroups.div_ceil(spec.x_groups);
    if y > caps.max_grid[1] as usize {
        return Err(KernelGenError::ExceedsBound {
            generator: "delta_chunk_body",
            what: "workgroup rows".to_string(),
            value: y,
            bound: caps.max_grid[1] as usize,
        });
    }
    let x_threads = spec
        .x_groups
        .checked_mul(lanes)
        .and_then(|t| u32::try_from(t).ok())
        .ok_or_else(|| KernelGenError::ExceedsBound {
            generator: "delta_chunk_body",
            what: "grid x threads".to_string(),
            value: spec.x_groups.saturating_mul(lanes),
            bound: u32::MAX as usize,
        })?;
    let y_u32 = u32::try_from(y).map_err(|_| KernelGenError::ExceedsBound {
        generator: "delta_chunk_body",
        what: "workgroup rows".to_string(),
        value: y,
        bound: caps.max_grid[1] as usize,
    })?;
    let launch = KernelLaunch {
        grid: [x_threads, y_u32, 1],
        meta: None,
    };
    with(body, launch)
}

pub(super) fn block_top_k(
    spec: &BlockTopKSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.queries, caps.max_grid[0]);
    let lanes = crate::block_top_k::LANES;
    with(
        block_top_k_body(ENTRY, spec, x)?,
        KernelLaunch::grid([(x * lanes) as u32, y as u32, 1]),
    )
}

pub(super) fn stable_rank(
    spec: &StableRankSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    let (x, y) = fold_groups(spec.rows, caps.max_grid[0]);
    with(
        stable_rank_body(ENTRY, spec, x)?,
        KernelLaunch::grid([(x * spec.lanes()) as u32, y as u32, 1]),
    )
}

pub(super) fn movement(
    spec: &MovementSpec,
    caps: &DeviceCaps,
) -> Result<Generated, KernelGenError> {
    with(
        spec.fold
            .shape(movement_body(ENTRY, spec, spec.fold.x_groups(caps))?),
        spec.fold.launch(caps),
    )
}
