//! Attention equation planning: one generated online-softmax kernel for every phase, its shape read from
//! the equation and its lane count from the device.

use super::{
    Binding, BodyLimits, Capability, Eqn, KernelRequest, OpKind, PlanError, Planned, ScratchId,
    Sink, Source, value_ids,
};
use crate::graph_validation::flash_mask_per_head;
use crate::planner::{GraphTables, StorageDtypes};
use crate::predicates::{
    attention_key_walk, attention_rows_per_dispatch, attention_splits, attention_tiling,
};
use crate::refusal::Site;
use crate::types::ScratchDecl;
use poot_graph_ir::{
    AttentionAttrs, KeyLayout, KvBound, MaskOperand, SelectedAttentionAttrs, SinkOperand,
};
use poot_kernelgen::{
    AttentionCombineSpec, AttentionMicro, AttentionRows, AttentionSchedule, AttentionSink,
    AttentionSpec, KeyBound, KvLane, MaskKind, QOperand, ScoreTransform, StagePipeline, WaveTile,
};
use poot_target::{Backend, BufferStorage, DeviceCaps, FragmentLayout, LaneMap};
use poot_tensor::DType;

/// Whether this family lowers these storage dtypes: its output is f32, so a 2-byte float output or a packed
/// E4M3FN payload is refused by name. A two-byte key or value is admitted here and given its lane by
/// [`kv_lane`].
pub(super) fn admits_dtypes(dtypes: StorageDtypes) -> Result<(), Capability> {
    dtypes.refuse_unwired()
}

/// Plan one attention equation and record the kernel it takes.
///
/// `q[B,Hq,Lq,Dk]`, `k[B,Hkv,Lk,Dk]` (or its split parts), `v[B,Hkv,Lk,Dv]` (or the `[S,Hkv,D]` pools a paged key
/// reads through its `[B,Lk]` slot map), `mask[B,Hm,Lq,Lk]`: `Lq` and `Lk` are
/// independent (decode `Lq == 1`, prefill `Lq == Lk`, prefill into a cache `1 < Lq < Lk`), and all are the same
/// request. A live bound reads the `len [B]` operand at run time; the grid never depends on it. A multi-row
/// attention whose rows fill the device takes the tiled schedule ([`attention_tiling`]); otherwise the streaming
/// schedule runs one workgroup of `lanes` threads per `(b, h, i)`, `lanes` the widest power of two whose partials
/// fit the device's workgroup memory, and the equation is refused only when not even one lane's fit.
pub(super) fn plan(
    g: GraphTables<'_>,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Result<Planned, PlanError> {
    if let OpKind::SelectedAttention(attrs) = &eqn.op {
        return plan_selected(g, eqn, attrs, backend, caps, limits);
    }
    let OpKind::Attention(AttentionAttrs {
        n_rep,
        scale,
        softcap,
        mask: mask_operand,
        key,
        bound,
        sink,
        precision,
    }) = &eqn.op
    else {
        unreachable!("plan_eqn routes only attention ops here")
    };
    let site = Site::new(g, eqn, backend, limits);
    let ids = value_ids(eqn);
    let shape = |operand: usize| g.aval(ids[operand]).shape.clone();
    let (q, k, v, mask) = (shape(0), shape(1), shape(2), shape(3));
    let k_dtype = |operand: usize| g.aval(ids[operand]).dtype;
    let [batch, hq, lq, dk] = q[..] else {
        unreachable!("`infer` types attention over a rank-4 query")
    };
    // A dense key carries the extents itself; a paged one is `[S,Hkv,D]` pools and the `[B,Lk]` slot map.
    let (lk, dv) = match key {
        KeyLayout::Paged { block } => (shape(4)[1] * block.get(), v[2]),
        KeyLayout::Single | KeyLayout::Split { .. } => (k[2], v[3]),
    };
    let mask_kind = match mask_operand {
        MaskOperand::Additive
            if flash_mask_per_head(&mask, hq).map_err(|missing| site.refuse(missing))? =>
        {
            MaskKind::PerHead
        }
        MaskOperand::Additive => MaskKind::Broadcast,
        MaskOperand::Causal { window } => MaskKind::Causal { window: *window },
    };
    let score = match softcap {
        None => ScoreTransform::Scale {
            scale_bits: scale.to_bits(),
        },
        Some(cap) => ScoreTransform::ScaleSoftcap {
            scale_bits: scale.to_bits(),
            cap_bits: cap.to_bits(),
        },
    };
    // The key, the value and (a split key's) shared key part are read through one lane.
    let mut stored = vec![k_dtype(1), k_dtype(2)];
    if let KeyLayout::Split { .. } = key {
        stored.push(k_dtype(4));
    }
    let kv = kv_lane(&site, &stored, caps)?;
    let shared_dim = match key {
        KeyLayout::Split { shared_dim } => *shared_dim,
        KeyLayout::Single | KeyLayout::Paged { .. } => 0,
    };
    let (lanes, walk) = attention_key_walk((dk, dv, shared_dim), *n_rep, kv.bytes(), backend, caps)
        .map_err(|missing| site.refuse(missing))?;
    let sink_spec = match sink {
        SinkOperand::Absent => AttentionSink::Absent,
        SinkOperand::PerHead => sink_lane(g, &site, *ids.last().expect("sink operand"), caps)?,
    };
    let streaming = AttentionSpec {
        kv,
        batch,
        hq,
        n_rep: *n_rep,
        lq,
        lk,
        dk,
        dv,
        key: *key,
        score,
        mask: mask_kind,
        bound: match bound {
            KvBound::Capacity => KeyBound::Static,
            KvBound::Live => KeyBound::Live,
        },
        sink: sink_spec,
        schedule: AttentionSchedule::Streaming { lanes, walk },
        precision: *precision,
    };
    let longest: u64 = ids
        .iter()
        .map(|&id| {
            g.aval(id)
                .shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
        })
        .chain([streaming.rows().saturating_mul(dv) as u64])
        .max()
        .unwrap_or(0);
    // This is the GPU planner: an AIE target never reaches it (an NPU target plans through its own schedule).
    // A multi-row attention whose rows can share staged key blocks takes the tiled schedule; a decode row may
    // split its keys instead.
    if let Some(schedule) = attention_tiling(&streaming, caps) {
        let schedule = refine_fragment_tiling(&streaming, schedule, caps);
        let tiled = AttentionSpec {
            schedule,
            ..streaming
        };
        return row_runs(site, tiled, longest, backend, caps);
    }
    // The streaming and split-KV schedules are exact: a narrowed read with no matrix-unit tiling is refused.
    super::matmul::refuse_unless_exact(site, *precision)?;
    match attention_splits(&streaming, caps) {
        None => row_runs(site, streaming, longest, backend, caps),
        Some(schedule) => split_kv(site, streaming, schedule, ids.len(), longest, backend, caps),
    }
}

/// Plan a block-selected attention: the streaming kernel with its mask derived from the selection operands.
/// The `n_rep` query heads of a key/value head read the same selected keys (the ids are per query, not per
/// head), so a workgroup serves all of them: each key and value row is loaded once for the group, not once per
/// head (the group-centric loading of Native Sparse Attention, arXiv 2502.11089 section 3.4).
fn plan_selected(
    g: GraphTables<'_>,
    eqn: &Eqn,
    attrs: &SelectedAttentionAttrs,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Result<Planned, PlanError> {
    let site = Site::new(g, eqn, backend, limits);
    let operand_types: Vec<_> = value_ids(eqn)
        .iter()
        .map(|&id| g.aval(id).clone())
        .collect();
    let layout = attrs
        .layout(&operand_types)
        .map_err(|e| site.refuse(Capability::OpLayout(e)))?;
    let score = match attrs.softcap {
        None => ScoreTransform::Scale {
            scale_bits: attrs.scale.to_bits(),
        },
        Some(cap) => ScoreTransform::ScaleSoftcap {
            scale_bits: attrs.scale.to_bits(),
            cap_bits: cap.to_bits(),
        },
    };
    let kv = kv_lane(
        &site,
        &[operand_types[1].dtype, operand_types[2].dtype],
        caps,
    )?;
    let probe = AttentionSpec {
        kv,
        batch: layout.batch,
        hq: layout.hq,
        n_rep: attrs.n_rep,
        lq: layout.lq,
        lk: layout.lk,
        dk: layout.dk,
        dv: layout.dv,
        key: attrs.key,
        score,
        mask: MaskKind::Blocks {
            ratio: attrs.ratio,
            k: attrs.k,
        },
        bound: KeyBound::Static,
        sink: AttentionSink::Absent,
        schedule: AttentionSchedule::Streaming {
            lanes: poot_kernel_ir::COLLECTIVE_LANES as usize,
            walk: poot_kernelgen::KeyWalk {
                cluster: poot_kernel_ir::COLLECTIVE_LANES as usize,
                run: 1,
            },
        },
        precision: attrs.precision,
    };
    let longest: u64 = operand_types
        .iter()
        .map(|aval| {
            aval.shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
        })
        .chain([probe.rows().saturating_mul(layout.dv) as u64])
        .max()
        .unwrap_or(0);
    if let Some(schedule) = attention_tiling(&probe, caps) {
        return row_runs(
            site,
            AttentionSpec { schedule, ..probe },
            longest,
            backend,
            caps,
        );
    }
    super::matmul::refuse_unless_exact(site, attrs.precision)?;
    let (lanes, walk) = attention_key_walk(
        (layout.dk, layout.dv, 0),
        attrs.n_rep,
        kv.bytes(),
        backend,
        caps,
    )
    .map_err(|missing| site.refuse(missing))?;
    let spec = AttentionSpec {
        schedule: AttentionSchedule::Streaming { lanes, walk },
        ..probe
    };
    // A decode row considers `(K + 1) * ratio` positions however deep the cache is, but a few heads still leave a
    // many-CU device idle: the same split-KV rule divides the candidates.
    match attention_splits(&spec, caps) {
        None => row_runs(site, spec, longest, backend, caps),
        Some(schedule) => split_kv(
            site,
            spec,
            schedule,
            operand_types.len(),
            longest,
            backend,
            caps,
        ),
    }
}

/// Refine a non-selected fragment `AttentionSchedule::Tiled` from hardware residency and subgroup ownership:
/// 1. On `async_global_to_lds` targets whose KV storage matches the fragment dtype, select a 2-CTA-resident
///    `StagePipeline::DoubleAsync` schedule (`lds <= two_stage_lds_cap` and held fragment registers within the
///    concurrent `fill_workgroups_per_unit * lanes` share of `caps.register_file`), admitting `lanes` down to
///    `saturating_lanes / fill_workgroups_per_unit` so multiple co-resident CTAs saturate the SM without
///    collapsing to 1-CTA `StagePipeline::Single`.
/// 2. On `Declared` fragment targets (`NvptxM16N8K16`, `Rdna3`), prefer Split-Q row-disjoint wave ownership
///    (`waves_m = waves, waves_n = 1`) whenever `tile_rows` covers at least one fragment row per wave, so each
///    wave reduces row maxima and sums in registers via subgroup shuffles with zero cross-warp softmax LDS.
fn refine_fragment_tiling(
    spec: &AttentionSpec,
    base: AttentionSchedule,
    caps: &DeviceCaps,
) -> AttentionSchedule {
    const MAX_FRAGMENT_ROWS: usize = 128;
    const CANDIDATE_LANES: [usize; 4] = [64, 128, 256, 512];
    const CANDIDATE_KEY_BLOCKS: [usize; 3] = [16, 32, 64];

    if matches!(spec.mask, MaskKind::Blocks { .. }) {
        return base;
    }
    let AttentionSchedule::Tiled {
        br: base_br,
        bc: base_bc,
        lanes: base_lanes,
        micro:
            AttentionMicro::Fragment {
                dtype,
                layout,
                q: base_q,
                k_chunk: base_k_chunk,
                v_chunk: base_v_chunk,
                pipeline: base_pipeline,
                ..
            },
    } = base
    else {
        return base;
    };
    let (Some(units_cfg), Some(units)) = (
        caps.matrix_units
            .known()
            .and_then(|u| u.config(dtype).copied()),
        caps.compute_units.known().map(|u| u as usize),
    ) else {
        return base;
    };
    let edge = units_cfg.shape.m as usize;
    let subgroup = units_cfg.subgroup as usize;
    if edge == 0 || subgroup == 0 {
        return base;
    }
    let launch = caps.gemm_launch();
    let held_registers = |score: WaveTile, out: WaveTile, q: QOperand| -> usize {
        let acc = ((score.rows * score.cols + out.rows * out.cols) as usize)
            * (layout.accumulator_elements() as usize);
        let q_regs = match q {
            QOperand::Staged => 0,
            QOperand::Held => {
                let per_frag = match layout {
                    FragmentLayout::Declared(LaneMap::CdnaMfma) => 2,
                    FragmentLayout::Declared(LaneMap::NvptxM16N8K16) => 4,
                    FragmentLayout::Declared(LaneMap::Rdna3) | FragmentLayout::Opaque => 8,
                };
                (spec.dk / edge) * (score.rows as usize) * per_frag
            }
        };
        acc + q_regs
    };
    let split_q_waves =
        |tile_rows: usize, bc: usize, lanes: usize| -> Option<(WaveTile, WaveTile)> {
            if !lanes.is_multiple_of(subgroup)
                || !bc.is_multiple_of(edge)
                || !spec.dv.is_multiple_of(edge)
            {
                return None;
            }
            let waves = lanes / subgroup;
            if waves == 0 || !tile_rows.is_multiple_of(waves * edge) {
                return None;
            }
            let row_frags = (tile_rows / (waves * edge)) as u32;
            Some((
                WaveTile {
                    waves_m: waves,
                    waves_n: 1,
                    rows: row_frags,
                    cols: (bc / edge) as u32,
                },
                WaveTile {
                    waves_m: waves,
                    waves_n: 1,
                    rows: row_frags,
                    cols: (spec.dv / edge) as u32,
                },
            ))
        };

    let shared_dim = match spec.key {
        KeyLayout::Split { shared_dim } => shared_dim,
        KeyLayout::Single | KeyLayout::Paged { .. } => 0,
    };
    let matching_kv = match dtype {
        poot_graph_ir::FragmentDtype::F16 => KvLane::F16,
        poot_graph_ir::FragmentDtype::Bf16 => KvLane::Bf16,
    };
    let async_eligible = caps.async_global_to_lds
        && !matches!(spec.key, KeyLayout::Paged { .. })
        && spec.kv == matching_kv
        && spec.dk.is_multiple_of(edge)
        && (shared_dim == 0 || (shared_dim * 2).is_multiple_of(4));

    if async_eligible {
        let fill_wgs = (launch.fill_workgroups_per_unit as usize).max(1);
        let min_lanes = ((launch.saturating_lanes / launch.fill_workgroups_per_unit) as usize)
            .max(2 * subgroup);
        let max_lanes =
            (caps.max_workgroup_size[0] as usize).min(caps.max_workgroup_invocations as usize);
        let two_stage_cap = caps.two_stage_lds_cap();
        type AsyncRank = (usize, usize, usize, usize, usize);
        let mut best: Option<(AsyncRank, AttentionSchedule)> = None;
        let mut br = 1usize;
        while br * spec.n_rep <= MAX_FRAGMENT_ROWS && br < 2 * spec.lq {
            let rows = br * spec.n_rep;
            let tile_rows = rows.next_multiple_of(edge);
            for &lanes in &CANDIDATE_LANES {
                if !(min_lanes..=max_lanes).contains(&lanes) {
                    continue;
                }
                let Ok(resident_lanes) = u32::try_from(fill_wgs * lanes) else {
                    continue;
                };
                let Some(reg_budget) = launch.register_budget.held(resident_lanes) else {
                    continue;
                };
                for &bc in &CANDIDATE_KEY_BLOCKS {
                    let Some((score, out)) = split_q_waves(tile_rows, bc, lanes) else {
                        continue;
                    };
                    for q in [QOperand::Staged, QOperand::Held] {
                        if held_registers(score, out, q) > reg_budget as usize {
                            continue;
                        }
                        let schedule = AttentionSchedule::Tiled {
                            br,
                            bc,
                            lanes,
                            micro: AttentionMicro::Fragment {
                                dtype,
                                layout,
                                score,
                                out,
                                q,
                                k_chunk: spec.dk,
                                v_chunk: bc,
                                pipeline: StagePipeline::DoubleAsync,
                            },
                        };
                        let probe = AttentionSpec {
                            schedule,
                            ..spec.clone()
                        };
                        let Some(Ok(lds)) = probe.tiled_lds_bytes() else {
                            continue;
                        };
                        if lds > two_stage_cap || probe.row_groups() < units {
                            continue;
                        }
                        let rank = (
                            rows,
                            usize::MAX - lanes,
                            usize::from(q == QOperand::Held),
                            bc,
                            usize::MAX - lds,
                        );
                        if best.as_ref().is_none_or(|&(prev_rank, _)| rank > prev_rank) {
                            best = Some((rank, schedule));
                        }
                    }
                }
            }
            br *= 2;
        }
        if let Some((_, schedule)) = best {
            return schedule;
        }
    }

    if matches!(layout, FragmentLayout::Declared(_)) {
        let tile_rows = (base_br * spec.n_rep).next_multiple_of(edge);
        if let (Some((score, out)), Some(reg_budget)) = (
            split_q_waves(tile_rows, base_bc, base_lanes),
            u32::try_from(base_lanes)
                .ok()
                .and_then(|l| launch.register_budget.held(l)),
        ) && held_registers(score, out, base_q) <= reg_budget as usize
        {
            let schedule = AttentionSchedule::Tiled {
                br: base_br,
                bc: base_bc,
                lanes: base_lanes,
                micro: AttentionMicro::Fragment {
                    dtype,
                    layout,
                    score,
                    out,
                    q: base_q,
                    k_chunk: base_k_chunk,
                    v_chunk: base_v_chunk,
                    pipeline: base_pipeline,
                },
            };
            let probe = AttentionSpec {
                schedule,
                ..spec.clone()
            };
            if let Some(Ok(lds)) = probe.tiled_lds_bytes()
                && lds <= caps.lds_bytes as usize
            {
                return schedule;
            }
        }
    }

    base
}

/// The lane the kernel reads the key and value operands (`dtypes`, the shared key part's too) through: f32,
/// or a two-byte float widened on load (a narrow KV cache, POOT-1395). The operands must share one dtype. An
/// F16 lane is native on every GPU; a BF16 lane needs the device's native two-byte lanes, so a BF16 cache on
/// SPIR-V (no bf16 type) is refused by name.
fn kv_lane(site: &Site<'_>, dtypes: &[DType], caps: &DeviceCaps) -> Result<KvLane, PlanError> {
    let Some((&first, rest)) = dtypes.split_first() else {
        unreachable!("an attention reads a key and a value")
    };
    if rest.iter().any(|&dtype| dtype != first) {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    match (first, caps.two_byte_floats.bf16) {
        (DType::F32, _) => Ok(KvLane::F32),
        (DType::F16, _) => Ok(KvLane::F16),
        (DType::BF16, true) => Ok(KvLane::Bf16),
        _ => Err(site.refuse(Capability::DtypeLowering)),
    }
}

/// The lane the kernel reads a per-head sink operand through: `F32`, `F16`, native `BF16`, or
/// packed `BF16` words for BF16 weight constants (`BufferStorage::bf16_packed`).
fn sink_lane(
    g: GraphTables<'_>,
    site: &Site<'_>,
    sink_id: poot_graph_ir::ValueId,
    caps: &DeviceCaps,
) -> Result<AttentionSink, PlanError> {
    match g.aval(sink_id).dtype {
        DType::F32 => Ok(AttentionSink::PerHead(KvLane::F32)),
        DType::F16 => Ok(AttentionSink::PerHead(KvLane::F16)),
        DType::BF16 => {
            if g.values[sink_id].storage.holds_weight_bytes() {
                if !caps.two_byte_floats.bf16
                    || crate::passes::dtype_widen::bf16_const_eqns_only_packed(g, sink_id)
                {
                    return Ok(AttentionSink::PerHeadBf16Packed);
                }
                return Ok(AttentionSink::PerHead(KvLane::Bf16));
            }
            if caps.two_byte_floats.bf16 {
                Ok(AttentionSink::PerHead(KvLane::Bf16))
            } else {
                Err(site.refuse(Capability::DtypeLowering))
            }
        }
        _ => Err(site.refuse(Capability::DtypeLowering)),
    }
}

/// A streaming or tiled attention as one dispatch, or, where its whole grid would run past the device's display
/// watchdog ([`attention_rows_per_dispatch`]), as dispatches over disjoint runs of its row groups: one body, each
/// writing its own rows of the output.
fn row_runs(
    site: Site<'_>,
    spec: AttentionSpec,
    longest: u64,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let Some(per_dispatch) = attention_rows_per_dispatch(&spec, caps) else {
        return Planned::generated_bounded(
            site,
            KernelRequest::Attention(spec),
            backend,
            caps,
            longest,
        );
    };
    let groups = spec.row_groups();
    let runs = (0..groups.div_ceil(per_dispatch))
        .map(|run| {
            let first = run * per_dispatch;
            let count = per_dispatch.min(groups - first);
            let request = KernelRequest::AttentionRows(AttentionRows {
                spec: spec.clone(),
                first,
                count,
            });
            Planned::generated_dispatch_bounded(site, request, backend, caps, longest)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Planned::split(runs)
}

/// The split-KV plan of a decode attention (POOT-1113): stage one writes the partial `(o, m, l)` states of the
/// splits each row has, up to `schedule`'s `splits`, and that count, into one scratch buffer, stage two combines them into the output. The scratch is the
/// equation's own (`ScratchDecl`), colored by the buffer plan with the values, so it is budgeted and reused
/// across layers with no allocator of its own.
fn split_kv(
    site: Site<'_>,
    streaming: AttentionSpec,
    schedule: AttentionSchedule,
    operands: usize,
    longest: u64,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let partials = AttentionSpec {
        schedule,
        ..streaming
    };
    let combine =
        AttentionCombineSpec::of(&partials).expect("a split schedule has a combine stage");
    let elems = partials
        .partial_elems()
        .expect("a split schedule has a partial state");
    let stage_one_longest = longest.max(elems as u64);
    let combine_longest = (elems as u64).max(partials.rows().saturating_mul(partials.dv) as u64);
    let scratch = ScratchId::new(0);
    let stage_one = Planned::generated_dispatch_bounded(
        site,
        KernelRequest::Attention(partials),
        backend,
        caps,
        stage_one_longest,
    )?;
    // Stage one reads the equation's operands in order, as the streaming kernel does, and writes the
    // scratch; its default binding names the output, so it is rebound with the scratch as the sink.
    let reads = (0..operands).map(Source::Operand).collect();
    let partials = stage_one.bound(Binding::new(reads, Sink::Scratch(scratch)));
    let combine = Planned::generated_dispatch_bounded(
        site,
        KernelRequest::AttentionCombine(combine),
        backend,
        caps,
        combine_longest,
    )?
    .bound(Binding::new(vec![Source::Scratch(scratch)], Sink::Out));
    Planned::pipeline(
        vec![partials, combine],
        vec![ScratchDecl::new(BufferStorage::f32(), elems)],
    )
}
