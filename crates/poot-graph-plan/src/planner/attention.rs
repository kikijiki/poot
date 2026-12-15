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
    AttentionCombineSpec, AttentionRows, AttentionSchedule, AttentionSink, AttentionSpec, KeyBound,
    KvLane, MaskKind, ScoreTransform,
};
use poot_target::{Backend, BufferStorage, DeviceCaps};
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
        sink: match sink {
            SinkOperand::Absent => AttentionSink::Absent,
            SinkOperand::PerHead => AttentionSink::PerHead,
        },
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
        key: KeyLayout::Single,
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
    match (first, caps.native_two_byte_floats) {
        (DType::F32, _) => Ok(KvLane::F32),
        (DType::F16, _) => Ok(KvLane::F16),
        (DType::BF16, true) => Ok(KvLane::Bf16),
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
