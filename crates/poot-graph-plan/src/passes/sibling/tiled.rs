//! Phase 3: `M >= 1` tiled sibling contractions (`ContractionSpec::SiblingTiled`):
//! - `fuse_tiled_combined_siblings`: co-located grouped `PackedIndexed` dual-accumulator pairs
//!   (e.g. routed MoE `gate + up -> SwiGLU`) into `SiblingOutput::Combined`.
//! - `fuse_tiled_siblings`: independent horizontal projections (`Dense`, `Packed`, or grouped
//!   `PackedIndexed`) into `SiblingOutput::Separate`.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{
    Atom, ContractionHead, ContractionRows, EditError, Eqn, ExpertGrouping, ExpertRows,
    FragmentDtype, FusedRegion, Graph, LayerIndex, MAX_SIBLINGS, MIN_SIBLINGS, OpKind,
    OperandPrecision, SiblingKind, SiblingOutput, TensorType, ValueId, ValueTable,
};
use poot_kernelgen::{
    Feasibility, RegisterTiling, StagedWeight, TiledRows, TiledShape, WeightLayout,
};
use poot_quant::PackedWeight;
use poot_target::{Backend, BufferStorage, DeviceCaps};
use poot_tensor::DType;

use super::{
    CandidateWeight, ContractedDag, FamilyKey, compose_combined_region, contiguous_layer_runs,
    has_indirect_path,
};
use crate::packed_block_float::{
    PACKED_LOWERING, PackedKernelOpKind, admit_packed, check_source_addressable,
};
use crate::passes::{narrow_storage, with_eqns};
use crate::planner::choose_split_k;
use crate::register_feedback::{RegisterFeedback, feasibility as feedback_feasibility};
use crate::storage_analysis::dense_contraction_weight_storage;
use crate::types::{StorageKind, ValueStorage};

#[derive(Clone, Debug)]
struct TiledCandidate {
    eqn_idx: usize,
    out: ValueId,
    layer: Option<LayerIndex>,
    activation: ValueId,
    activation_stored: Option<FragmentDtype>,
    m: usize,
    k: usize,
    n: usize,
    lead_shape: Vec<usize>,
    precision: OperandPrecision,
    weight: CandidateWeight,
    region: Option<FusedRegion>,
    extras: Vec<ValueId>,
}

impl TiledCandidate {
    fn staged_weight(&self) -> StagedWeight {
        match &self.weight {
            CandidateWeight::Dense { storage, .. } => StagedWeight::of_dense(*storage),
            CandidateWeight::Packed { format, .. }
            | CandidateWeight::PackedIndexed { format, .. } => StagedWeight::Packed(*format),
        }
    }

    fn tiled_rows(&self) -> TiledRows {
        match &self.weight {
            CandidateWeight::PackedIndexed { experts, rows, .. } => TiledRows::Grouped {
                groups: experts + 1,
                block: rows.grouped_block().unwrap_or(0),
            },
            CandidateWeight::Dense { .. } | CandidateWeight::Packed { .. } => TiledRows::Dense,
        }
    }

    fn is_grouped_indexed(&self) -> bool {
        matches!(
            &self.weight,
            CandidateWeight::PackedIndexed { rows, .. } if rows.grouped_block().is_some()
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct TiledBucketKey {
    activation: ValueId,
    layer: Option<LayerIndex>,
    run_id: usize,
    k: usize,
    family: FamilyKey,
    precision: OperandPrecision,
    lead_shape: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
struct SingleTiledPlan {
    depth: usize,
    wave_cost: f64,
    fused_base_cost: f64,
}

fn dense_tiled_storage(dtype: DType) -> Option<BufferStorage> {
    let kind = match dtype {
        DType::BF16 => StorageKind::Bf16Packed,
        other => dense_contraction_weight_storage(other)?,
    };
    Some(ValueStorage::new(kind).buffer_storage())
}

fn parse_tiled_candidate(
    g: &Graph,
    eqn_idx: usize,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
    predicted_narrow: &HashMap<ValueId, FragmentDtype>,
) -> Option<TiledCandidate> {
    let out_aval = g.aval(eqn.out);
    if out_aval.dtype != DType::F32 || out_aval.shape.len() < 2 {
        return None;
    }
    let &n = out_aval.shape.last()?;
    let out_numel = out_aval
        .shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)?;
    let grouped_rows = match &eqn.op {
        OpKind::PackedContraction {
            rows: ContractionRows::Indexed { rows, .. },
            ..
        }
        | OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    rows: ContractionRows::Indexed { rows, .. },
                    ..
                },
            prologue: None,
            ..
        } if rows.grouped_block().is_some() => Some(*rows),
        _ => None,
    };
    if n == 0 || (grouped_rows.is_none() && out_numel <= n) || out_numel == 0 {
        return None;
    }
    if !out_numel.is_multiple_of(n) {
        return None;
    }
    let m = out_numel / n;
    if grouped_rows.is_some() && out_aval.shape.len() != 2 {
        return None;
    }

    let mut input_ids = Vec::with_capacity(eqn.inputs.len());
    for atom in &eqn.inputs {
        let Atom::Value(id) = atom else {
            return None;
        };
        input_ids.push(*id);
    }
    let &activation = input_ids.first()?;
    let act_aval = g.aval(activation);
    if act_aval.shape.len() < 2 {
        return None;
    }
    let &k = act_aval.shape.last()?;
    let act_numel = act_aval
        .shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)?;
    let lead_shape = out_aval.shape[..out_aval.shape.len() - 1].to_vec();
    if let Some(rows) = grouped_rows {
        let &[act_rows, _] = act_aval.shape.as_slice() else {
            return None;
        };
        if k == 0 || rows.routed_rows(act_rows).ok()? != m {
            return None;
        }
    } else {
        if k == 0 || act_numel != m.checked_mul(k)? {
            return None;
        }
        if act_aval.shape[..act_aval.shape.len() - 1] != lead_shape[..] {
            return None;
        }
    }

    let parse_grouped_indexed = |descriptor: PackedWeight, experts: usize, rows: ExpertRows| {
        let block = rows.grouped_block()?;
        if experts == 0 || descriptor.shape() != [n, k] {
            return None;
        }
        let &groups_id = input_ids.get(1)?;
        let groups_aval = g.aval(groups_id);
        let grouping_len = ExpertGrouping {
            rows: m,
            experts,
            block,
        }
        .len();
        if groups_aval.dtype != DType::I32 || groups_aval.shape.as_slice() != [grouping_len] {
            return None;
        }
        let format = admit_packed(
            PACKED_LOWERING,
            descriptor,
            PackedKernelOpKind::Contraction,
            caps,
        )
        .ok()?;
        if experts > descriptor.max_stack_experts(backend.max_word_offset()) {
            return None;
        }
        let src_len = descriptor.sources().len();
        let carriers = input_ids.get(2..(2 + src_len))?.to_vec();
        Some((
            CandidateWeight::PackedIndexed {
                format,
                descriptor,
                experts,
                rows,
                ids: groups_id,
                carriers,
            },
            2 + src_len,
        ))
    };

    let (precision, weight, head_ops, region) = match &eqn.op {
        OpKind::DenseContraction {
            weight: dtype,
            precision,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_)) => {
            let storage = dense_tiled_storage(*dtype)?;
            let &w_id = input_ids.get(1)?;
            if g.aval(w_id).shape.as_slice() != [n, k] {
                return None;
            }
            (
                *precision,
                CandidateWeight::Dense {
                    dtype: *dtype,
                    storage,
                    weight: w_id,
                },
                2usize,
                None,
            )
        }
        OpKind::PackedContraction {
            descriptor,
            rows: ContractionRows::Blocks(1),
            precision,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_)) => {
            let format = admit_packed(
                PACKED_LOWERING,
                *descriptor,
                PackedKernelOpKind::Contraction,
                caps,
            )
            .ok()?;
            check_source_addressable(*descriptor, backend).ok()?;
            if descriptor.shape() != [n, k] {
                return None;
            }
            let src_len = descriptor.sources().len();
            let carriers = input_ids.get(1..(1 + src_len))?.to_vec();
            (
                *precision,
                CandidateWeight::Packed {
                    format,
                    descriptor: *descriptor,
                    carriers,
                },
                1 + src_len,
                None,
            )
        }
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Dense {
                    weight: dtype,
                    precision,
                },
            prologue: None,
            region,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_)) => {
            if !region.pack.is_empty() || region.narrowed_output().is_some() {
                return None;
            }
            let storage = dense_tiled_storage(*dtype)?;
            let &w_id = input_ids.get(1)?;
            if g.aval(w_id).shape.as_slice() != [n, k] {
                return None;
            }
            (
                *precision,
                CandidateWeight::Dense {
                    dtype: *dtype,
                    storage,
                    weight: w_id,
                },
                2usize,
                Some(region.clone()),
            )
        }
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    descriptor,
                    rows: ContractionRows::Blocks(1),
                    precision,
                },
            prologue: None,
            region,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_)) => {
            if !region.pack.is_empty() || region.narrowed_output().is_some() {
                return None;
            }
            let format = admit_packed(
                PACKED_LOWERING,
                *descriptor,
                PackedKernelOpKind::Contraction,
                caps,
            )
            .ok()?;
            check_source_addressable(*descriptor, backend).ok()?;
            if descriptor.shape() != [n, k] {
                return None;
            }
            let src_len = descriptor.sources().len();
            let carriers = input_ids.get(1..(1 + src_len))?.to_vec();
            (
                *precision,
                CandidateWeight::Packed {
                    format,
                    descriptor: *descriptor,
                    carriers,
                },
                1 + src_len,
                Some(region.clone()),
            )
        }
        OpKind::PackedContraction {
            descriptor,
            rows: ContractionRows::Indexed { experts, rows },
            precision,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_))
            && rows.grouped_block().is_some() =>
        {
            let (weight, head_ops) = parse_grouped_indexed(*descriptor, *experts, *rows)?;
            (*precision, weight, head_ops, None)
        }
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    descriptor,
                    rows: ContractionRows::Indexed { experts, rows },
                    precision,
                },
            prologue: None,
            region,
        } if !matches!(precision, OperandPrecision::QuantizedActivation(_))
            && rows.grouped_block().is_some() =>
        {
            if !region.pack.is_empty() || region.narrowed_output().is_some() {
                return None;
            }
            let (weight, head_ops) = parse_grouped_indexed(*descriptor, *experts, *rows)?;
            (*precision, weight, head_ops, Some(region.clone()))
        }
        _ => return None,
    };

    let activation_stored = match act_aval.dtype {
        DType::F32 => predicted_narrow.get(&activation).copied(),
        DType::F16 if caps.two_byte_floats.f16 => Some(FragmentDtype::F16),
        DType::BF16 if caps.two_byte_floats.bf16 => Some(FragmentDtype::Bf16),
        _ => return None,
    };
    if activation_stored.is_some() && precision.fragment_dtype() != activation_stored {
        return None;
    }

    let extras = input_ids.get(head_ops..)?.to_vec();
    Some(TiledCandidate {
        eqn_idx,
        out: eqn.out,
        layer: eqn.layer,
        activation,
        activation_stored,
        m,
        k,
        n,
        lead_shape,
        precision,
        weight,
        region,
        extras,
    })
}

fn single_tiled_plan(
    cand: &TiledCandidate,
    caps: &DeviceCaps,
    feasibility: Feasibility<'_>,
    tiling_pin: Option<RegisterTiling>,
) -> Option<SingleTiledPlan> {
    let shape = TiledShape {
        blocks: 1,
        m_per_block: cand.m,
        out_per_block: cand.n,
        k: cand.k,
        layout: WeightLayout::Nk,
        rows: cand.tiled_rows(),
        narrowed: cand.precision.fragment_dtype(),
        weight: cand.staged_weight(),
        activation_stored: cand.activation_stored,
    };
    let tiling = match tiling_pin {
        Some(pin) => (shape.admits_tile_rows(pin.output_tile().0) && pin.runs_over(shape, caps))
            .then_some(pin)?,
        None => RegisterTiling::tiling_of(shape, caps, feasibility)?,
    };
    if matches!(
        tiling.schedule(),
        poot_kernelgen::Schedule::FragmentTiled {
            pipeline: poot_kernelgen::StagePipeline::DoubleAsync,
            ..
        }
    ) {
        // Never degrade a 2-stage cp.async DoubleAsync contraction down to Single-stage SiblingTiled.
        return None;
    }
    let (edge_m, edge_n) = tiling.output_tile();
    let working_m_tiles = shape.working_row_tiles(edge_m);
    let base_tiles = working_m_tiles.checked_mul(cand.n.div_ceil(edge_n))?;
    let split_k = if matches!(shape.rows, TiledRows::Dense) {
        choose_split_k(shape, tiling, base_tiles, caps, false)
    } else {
        1
    };
    let total_tiles = base_tiles.checked_mul(split_k)?;
    let one_wave_cost = tiling.tiled_wave_cost(shape, 1, caps);
    let wave_cost = if split_k > 1 {
        // Split-K divides the K-loop work across `split_k` slices and adds a reduction dispatch.
        tiling.tiled_wave_cost(shape, total_tiles, caps) / (split_k as f64) + 0.05 * one_wave_cost
    } else {
        tiling.tiled_wave_cost(shape, total_tiles, caps)
    };
    Some(SingleTiledPlan {
        depth: tiling.depth(),
        wave_cost,
        fused_base_cost: tiling.tiled_wave_cost(shape, base_tiles, caps),
    })
}

fn combined_tiled_plan(
    cand: &TiledCandidate,
    siblings: usize,
    caps: &DeviceCaps,
    feasibility: Feasibility<'_>,
    tiling_pin: Option<RegisterTiling>,
) -> Option<(usize, f64)> {
    let shape = TiledShape {
        blocks: 1,
        m_per_block: cand.m,
        out_per_block: cand.n,
        k: cand.k,
        layout: WeightLayout::Nk,
        rows: cand.tiled_rows(),
        narrowed: cand.precision.fragment_dtype(),
        weight: cand.staged_weight(),
        activation_stored: cand.activation_stored,
    };
    let tiling = match tiling_pin {
        Some(pin) => (shape.admits_tile_rows(pin.output_tile().0)
            && pin.runs_over_combined(shape, siblings, caps))
        .then_some(pin)?,
        None => RegisterTiling::combined_sibling_tiling(shape, siblings, caps, feasibility)?,
    };
    let (edge_m, edge_n) = tiling.output_tile();
    let grid_m_tiles = shape.grid_rows().div_ceil(edge_m);
    let n_tiles = cand.n.div_ceil(edge_n);
    let grid_tiles = grid_m_tiles.checked_mul(n_tiles)?;
    u32::try_from(grid_tiles).ok()?;
    let limit_x = caps.max_grid[0].max(1) as usize;
    let y_groups = grid_tiles.div_ceil(limit_x);
    if y_groups > caps.max_grid[1] as usize {
        return None;
    }
    let x_groups = grid_tiles.min(limit_x);
    u32::try_from(x_groups.checked_mul(tiling.workgroup_lanes())?).ok()?;
    let working_tiles = shape.working_row_tiles(edge_m).checked_mul(n_tiles)?;
    let mut sibling_caps = *caps;
    sibling_caps.async_global_to_lds = false;
    Some((
        tiling.depth(),
        tiling.combined_tiled_wave_cost(shape, siblings, working_tiles, &sibling_caps),
    ))
}

fn fused_tiled_plan(
    first: &TiledCandidate,
    ns: &[usize],
    caps: &DeviceCaps,
    feasibility: Feasibility<'_>,
    tiling_pin: Option<RegisterTiling>,
) -> Option<(usize, f64)> {
    let total_n = ns
        .iter()
        .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s))?;
    let rep_shape = TiledShape {
        blocks: 1,
        m_per_block: first.m,
        out_per_block: total_n,
        k: first.k,
        layout: WeightLayout::Nk,
        rows: first.tiled_rows(),
        narrowed: first.precision.fragment_dtype(),
        weight: first.staged_weight(),
        activation_stored: first.activation_stored,
    };
    let tiling = match tiling_pin {
        Some(pin) => {
            let mut sibling_caps = *caps;
            sibling_caps.async_global_to_lds = false;
            (rep_shape.admits_tile_rows(pin.output_tile().0)
                && pin.runs_over(rep_shape, &sibling_caps))
            .then_some(pin)?
        }
        None => RegisterTiling::sibling_tiling(rep_shape, ns, caps, feasibility)?,
    };
    let (edge_m, edge_n) = tiling.output_tile();
    let grid_m_tiles = rep_shape.grid_rows().div_ceil(edge_m);
    let total_n_tiles = ns
        .iter()
        .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s.div_ceil(edge_n)))?;
    let grid_fused_tiles = grid_m_tiles.checked_mul(total_n_tiles)?;
    u32::try_from(grid_fused_tiles).ok()?;
    let limit_x = caps.max_grid[0].max(1) as usize;
    let y_groups = grid_fused_tiles.div_ceil(limit_x);
    if y_groups > caps.max_grid[1] as usize {
        return None;
    }
    let x_groups = grid_fused_tiles.min(limit_x);
    u32::try_from(x_groups.checked_mul(tiling.workgroup_lanes())?).ok()?;
    let working_tiles = rep_shape
        .working_row_tiles(edge_m)
        .checked_mul(total_n_tiles)?;
    let mut sibling_caps = *caps;
    sibling_caps.async_global_to_lds = false;
    let wave_cost = tiling.tiled_wave_cost(rep_shape, working_tiles, &sibling_caps);
    Some((grid_fused_tiles, wave_cost))
}

pub(super) fn fuse_tiled_combined_siblings(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    feedback: Option<&RegisterFeedback>,
    tiling_pin: Option<RegisterTiling>,
) -> Result<Graph, EditError> {
    let feasibility = feedback_feasibility(feedback);
    let predicted_narrow = narrow_storage::predicted_narrow_activations(g, caps);
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut uses: ValueTable<usize> = ValueTable::filled(g.values().len(), 0);
    for (idx, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(idx);
        for atom in &eqn.inputs {
            if let Atom::Value(v) = atom {
                uses[*v] += 1;
            }
        }
    }
    let run_ids = contiguous_layer_runs(g);
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let candidates: Vec<Option<TiledCandidate>> = g
        .eqns()
        .iter()
        .enumerate()
        .map(|(idx, eqn)| {
            parse_tiled_candidate(g, idx, eqn, backend, caps, &predicted_narrow)
                .filter(TiledCandidate::is_grouped_indexed)
        })
        .collect();

    let mut absorbed: HashSet<usize> = HashSet::new();
    let mut replaced: HashMap<usize, Eqn> = HashMap::new();

    for (b_idx, cand_b) in candidates.iter().enumerate() {
        if absorbed.contains(&b_idx) {
            continue;
        }
        let Some(b) = cand_b.as_ref() else {
            continue;
        };
        let Some(region_b) = b.region.as_ref() else {
            continue;
        };
        let Some(plan_b) = single_tiled_plan(b, caps, feasibility, tiling_pin) else {
            continue;
        };

        let mut matched = None;
        for &extra_val in &b.extras {
            if uses[extra_val] != 1 || pinned.contains(&extra_val) {
                continue;
            }
            let Some(a_idx) = producer[extra_val] else {
                continue;
            };
            if a_idx >= b_idx || absorbed.contains(&a_idx) || replaced.contains_key(&a_idx) {
                continue;
            }
            let Some(a) = candidates[a_idx].as_ref() else {
                continue;
            };
            if a.activation != b.activation
                || a.layer != b.layer
                || run_ids[a_idx] != run_ids[b_idx]
                || a.m != b.m
                || a.k != b.k
                || a.n != b.n
                || a.lead_shape != b.lead_shape
                || a.precision != b.precision
                || a.weight.family() != b.weight.family()
            {
                continue;
            }
            if has_indirect_path(g, &producer, a_idx, b_idx, extra_val) {
                continue;
            }
            let Some(plan_a) = single_tiled_plan(a, caps, feasibility, tiling_pin) else {
                continue;
            };
            let Some((comb_depth, comb_cost)) =
                combined_tiled_plan(b, 2, caps, feasibility, tiling_pin)
            else {
                continue;
            };
            // Never trade away K-loop round depth (doubling workgroup barriers across the GPU, e.g.
            // `block = 16` single-wave `d = 32` vs unfused `d = 64`) for combined fusion.
            if comb_depth < plan_a.depth.min(plan_b.depth)
                || comb_cost > plan_a.wave_cost + plan_b.wave_cost
            {
                continue;
            }
            let Some((combined_region, combined_extras)) = compose_combined_region(
                a.region.as_ref(),
                &a.extras,
                region_b,
                &b.extras,
                extra_val,
            ) else {
                continue;
            };

            let (
                CandidateWeight::PackedIndexed {
                    descriptor: d_a,
                    experts,
                    rows,
                    ids,
                    carriers: c_a,
                    ..
                },
                CandidateWeight::PackedIndexed {
                    descriptor: d_b,
                    carriers: c_b,
                    ..
                },
            ) = (&a.weight, &b.weight)
            else {
                continue;
            };
            let mut inputs = Vec::with_capacity(2 + c_a.len() + c_b.len() + combined_extras.len());
            inputs.push(Atom::Value(b.activation));
            inputs.extend(c_a.iter().copied().map(Atom::Value));
            inputs.extend(c_b.iter().copied().map(Atom::Value));
            inputs.push(Atom::Value(*ids));
            inputs.extend(combined_extras.iter().copied().map(Atom::Value));

            let op = OpKind::SiblingContraction {
                kind: SiblingKind::PackedIndexed {
                    descriptors: vec![*d_a, *d_b],
                    experts: *experts,
                    rows: *rows,
                },
                prologue: None,
                output: SiblingOutput::Combined {
                    siblings: 2,
                    region: combined_region,
                },
                precision: b.precision,
            };
            let operand_types: Vec<TensorType> = inputs
                .iter()
                .filter_map(|atom| match atom {
                    Atom::Value(v) => Some(g.aval(*v).clone()),
                    Atom::Lit(_) => None,
                })
                .collect();
            if op.infer(&operand_types).as_ref() != Ok(g.aval(b.out)) {
                continue;
            }
            matched = Some((
                a_idx,
                Eqn {
                    op,
                    inputs,
                    out: b.out,
                    layer: b.layer,
                },
            ));
            break;
        }

        if let Some((a_idx, fused_eqn)) = matched {
            absorbed.insert(a_idx);
            replaced.insert(b_idx, fused_eqn);
        }
    }

    if replaced.is_empty() {
        return Ok(g.clone());
    }
    let eqns: Vec<Eqn> = g
        .eqns()
        .iter()
        .enumerate()
        .filter(|(idx, _)| !absorbed.contains(idx))
        .map(|(idx, eqn)| replaced.remove(&idx).unwrap_or_else(|| eqn.clone()))
        .collect();
    with_eqns(g, eqns)
}

fn build_tiled_separate_equations(g: &Graph, members: &[&TiledCandidate]) -> Option<Vec<Eqn>> {
    let first = members[0];
    let siblings = members.len();
    let kind = match &first.weight {
        CandidateWeight::Dense { dtype, .. } => SiblingKind::Dense { weight: *dtype },
        CandidateWeight::Packed { .. } => {
            let mut descriptors = Vec::with_capacity(siblings);
            for member in members {
                let CandidateWeight::Packed { descriptor, .. } = &member.weight else {
                    return None;
                };
                descriptors.push(*descriptor);
            }
            SiblingKind::Packed { descriptors }
        }
        CandidateWeight::PackedIndexed { experts, rows, .. } => {
            let mut descriptors = Vec::with_capacity(siblings);
            for member in members {
                let CandidateWeight::PackedIndexed { descriptor, .. } = &member.weight else {
                    return None;
                };
                descriptors.push(*descriptor);
            }
            SiblingKind::PackedIndexed {
                descriptors,
                experts: *experts,
                rows: *rows,
            }
        }
    };

    let mut inputs = vec![Atom::Value(first.activation)];
    for member in members {
        match &member.weight {
            CandidateWeight::Dense { weight, .. } => inputs.push(Atom::Value(*weight)),
            CandidateWeight::Packed { carriers, .. }
            | CandidateWeight::PackedIndexed { carriers, .. } => {
                inputs.extend(carriers.iter().copied().map(Atom::Value));
            }
        }
    }
    if let CandidateWeight::PackedIndexed { ids, .. } = &first.weight {
        inputs.push(Atom::Value(*ids));
    }
    let mut epilogues = Vec::with_capacity(siblings);
    for member in members {
        epilogues.push(member.region.clone());
        inputs.extend(member.extras.iter().copied().map(Atom::Value));
    }

    let op = OpKind::SiblingContraction {
        kind,
        prologue: None,
        output: SiblingOutput::Separate { epilogues },
        precision: first.precision,
    };
    let operand_types: Vec<TensorType> = inputs
        .iter()
        .filter_map(|atom| match atom {
            Atom::Value(v) => Some(g.aval(*v).clone()),
            Atom::Lit(_) => None,
        })
        .collect();
    if op.infer(&operand_types).as_ref() != Ok(g.aval(first.out)) {
        return None;
    }

    let mut emitted = Vec::with_capacity(siblings);
    emitted.push(Eqn {
        op,
        inputs,
        out: first.out,
        layer: first.layer,
    });
    for (s, member) in members.iter().enumerate().skip(1) {
        emitted.push(Eqn {
            op: OpKind::SideOutput {
                index: s - 1,
                ty: g.aval(member.out).clone(),
            },
            inputs: vec![Atom::Value(first.out)],
            out: member.out,
            layer: first.layer,
        });
    }
    Some(emitted)
}

pub(super) fn fuse_tiled_siblings(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    feedback: Option<&RegisterFeedback>,
    tiling_pin: Option<RegisterTiling>,
) -> Result<Graph, EditError> {
    let n_eqns = g.eqns().len();
    let run_ids = contiguous_layer_runs(g);
    let feasibility = feedback_feasibility(feedback);
    let predicted_narrow = narrow_storage::predicted_narrow_activations(g, caps);

    let mut buckets: HashMap<TiledBucketKey, Vec<TiledCandidate>> = HashMap::new();
    let mut bucket_order: Vec<TiledBucketKey> = Vec::new();
    for (idx, eqn) in g.eqns().iter().enumerate() {
        let Some(cand) = parse_tiled_candidate(g, idx, eqn, backend, caps, &predicted_narrow)
        else {
            continue;
        };
        let key = TiledBucketKey {
            activation: cand.activation,
            layer: cand.layer,
            run_id: run_ids[idx],
            k: cand.k,
            family: cand.weight.family(),
            precision: cand.precision,
            lead_shape: cand.lead_shape.clone(),
        };
        if !buckets.contains_key(&key) {
            bucket_order.push(key.clone());
        }
        buckets.entry(key).or_default().push(cand);
    }

    bucket_order.retain(|key| buckets.get(key).is_some_and(|b| b.len() >= MIN_SIBLINGS));
    if bucket_order.is_empty() {
        return Ok(g.clone());
    }

    let mut dag = ContractedDag::from_graph(g, &run_ids);
    let mut fused_supernodes: HashMap<usize, Vec<Eqn>> = HashMap::new();

    for key in bucket_order {
        let Some(cands) = buckets.get(&key) else {
            continue;
        };
        let single_plans: Vec<Option<SingleTiledPlan>> = cands
            .iter()
            .map(|c| single_tiled_plan(c, caps, feasibility, tiling_pin))
            .collect();
        // Visit wider-N anchors first so wide projections absorb narrow tail siblings regardless of trace order.
        let mut visit_order: Vec<usize> = (0..cands.len()).collect();
        visit_order.sort_by(|&a, &b| cands[b].n.cmp(&cands[a].n).then_with(|| a.cmp(&b)));
        let mut used = vec![false; cands.len()];

        for &start in &visit_order {
            if used[start] {
                continue;
            }
            let Some(start_plan) = single_plans[start] else {
                continue;
            };
            let mut group_indices = vec![start];
            let mut group_supernodes = vec![dag.owner(cands[start].eqn_idx)];
            let mut group_ns = vec![cands[start].n];
            let mut group_fused_cost = start_plan.fused_base_cost;
            let mut sum_single_cost = start_plan.wave_cost;

            for &next in &visit_order {
                if next == start || used[next] || group_indices.len() >= MAX_SIBLINGS {
                    continue;
                }
                let Some(next_plan) = single_plans[next] else {
                    continue;
                };
                let next_super = dag.owner(cands[next].eqn_idx);
                if !dag.independent_of_group(&group_supernodes, next_super) {
                    continue;
                }
                let mut trial_ns = group_ns.clone();
                trial_ns.push(cands[next].n);
                let Some((_trial_tiles, trial_cost)) =
                    fused_tiled_plan(&cands[start], &trial_ns, caps, feasibility, tiling_pin)
                else {
                    continue;
                };
                if trial_cost < group_fused_cost + next_plan.wave_cost {
                    group_indices.push(next);
                    group_supernodes.push(next_super);
                    group_ns = trial_ns;
                    group_fused_cost = trial_cost;
                    sum_single_cost += next_plan.wave_cost;
                }
            }

            if group_indices.len() >= MIN_SIBLINGS && group_fused_cost < sum_single_cost {
                // Restore program order so sibling 0 is the earliest original equation.
                group_indices.sort_unstable();
                let ordered_supernodes: Vec<usize> = group_indices
                    .iter()
                    .map(|&idx| dag.owner(cands[idx].eqn_idx))
                    .collect();
                let members: Vec<&TiledCandidate> =
                    group_indices.iter().map(|&idx| &cands[idx]).collect();
                let Some(emitted) = build_tiled_separate_equations(g, &members) else {
                    continue;
                };
                for &idx in &group_indices {
                    used[idx] = true;
                }
                let anchor = dag.contract(&ordered_supernodes);
                fused_supernodes.insert(anchor, emitted);
            }
        }
    }

    if fused_supernodes.is_empty() {
        return Ok(g.clone());
    }
    let order = dag.topological_order();
    let mut new_eqns = Vec::with_capacity(n_eqns);
    for supernode in order {
        if let Some(emitted) = fused_supernodes.remove(&supernode) {
            new_eqns.extend(emitted);
        } else {
            new_eqns.push(g.eqns()[supernode].clone());
        }
    }
    with_eqns(g, new_eqns)
}
