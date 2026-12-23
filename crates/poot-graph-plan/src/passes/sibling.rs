//! Horizontal decode contraction fusion (`fuse_sibling_contractions`, POOT-1756).
//!
//! Scheduled immediately after `fuse_contraction_epilogues` and before `fuse`:
//! 1. **Combined mode ([`SiblingOutput::Combined`])**: When a decode-GEMV [`OpKind::ContractionEpilogue`] `B` reads a
//!    single-use, unpinned decode-GEMV contraction/epilogue `A` sharing the exact same `activation` [`ValueId`],
//!    layer, `K`, output shape (`M == 1`, equal `N`), and weight family (dense `DType` or packed `WeightFormat` with
//!    `Blocks(1)`), with no other indirect path `A ->+ mid ->+ B` and a non-spilling co-located GEMV schedule within
//!    `caps`'s loop-register budget, LDS limit, and X-grid cap, `(A, B)` fuse in place at `B` into one
//!    [`OpKind::SiblingContraction`] combining both accumulators in registers (handling SwiGLU, GeGLU, biased GLU, or
//!    any closed pointwise DAG over equal-`N` siblings without naming an activation).
//! 2. **Separate mode ([`SiblingOutput::Separate`])**: Remaining decode-GEMV contractions sharing the same
//!    `activation` [`ValueId`], layer, `K`, leading output axes (`M == 1`), and weight family are grouped into maximal
//!    mutually-independent horizontal antichains (`2..=8`) in the contracted equation DAG whenever the target's
//!    `GemvDevice` cycles model scores each added sibling strictly cheaper than running separate dispatches (with
//!    valid `rows` dividing `gcd(N_i)` and `total_workgroups <= caps.max_grid[0]`). Emitted via layer-monotone
//!    topological sort of the contracted DAG with `S - 1` [`OpKind::SideOutput`] projections.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use poot_graph_ir::{
    Atom, ContractionHead, ContractionRows, EditError, Eqn, ExpertRows, FragmentDtype,
    FusedOperand, FusedRegion, FusedStep, Graph, LayerIndex, LocalId, MAX_SIBLINGS, MIN_SIBLINGS,
    OpKind, OperandPrecision, SiblingKind, SiblingOutput, TensorType, ValueId, ValueTable,
};
use poot_kernelgen::{
    Feasibility, RegisterTiling, StagedWeight, TiledRows, TiledShape, WeightLayout,
};
use poot_quant::{PackedWeight, WeightFormat};
use poot_target::{Backend, BufferStorage, DeviceCaps};
use poot_tensor::DType;

use super::with_eqns;
use crate::packed_block_float::{
    PACKED_LOWERING, PackedKernelOpKind, admit_packed, check_source_addressable,
};
use crate::planner::{
    GemvSite, choose_split_k, dense_sibling_combined_launch, dense_sibling_separate_launch,
    packed_sibling_combined_geometry, packed_sibling_separate_geometry,
};
use crate::predicates::gemv_wins;
use crate::register_feedback::{RegisterFeedback, feasibility as feedback_feasibility};
use crate::storage_analysis::dense_contraction_weight_storage;
use crate::types::{StorageKind, ValueStorage};

/// Weight family key shared by compatible decode-GEMV sibling candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FamilyKey {
    Dense(DType),
    Packed(WeightFormat),
    PackedIndexed {
        format: WeightFormat,
        experts: usize,
        ids: ValueId,
    },
}

#[derive(Clone, Debug)]
enum CandidateWeight {
    Dense {
        dtype: DType,
        storage: BufferStorage,
        weight: ValueId,
    },
    Packed {
        format: WeightFormat,
        descriptor: PackedWeight,
        carriers: Vec<ValueId>,
    },
    PackedIndexed {
        format: WeightFormat,
        descriptor: PackedWeight,
        experts: usize,
        ids: ValueId,
        carriers: Vec<ValueId>,
    },
}

impl CandidateWeight {
    fn family(&self) -> FamilyKey {
        match self {
            Self::Dense { dtype, .. } => FamilyKey::Dense(*dtype),
            Self::Packed { format, .. } => FamilyKey::Packed(*format),
            Self::PackedIndexed {
                format,
                experts,
                ids,
                ..
            } => FamilyKey::PackedIndexed {
                format: *format,
                experts: *experts,
                ids: *ids,
            },
        }
    }
}

/// Parsed facts of one eligible decode-GEMV contraction or contraction epilogue (`M == 1` for
/// `Dense`/`Packed`, `M >= 1` per-row MoE for `PackedIndexed`).
#[derive(Clone, Debug)]
struct Candidate {
    eqn_idx: usize,
    out: ValueId,
    layer: Option<LayerIndex>,
    activation: ValueId,
    m: usize,
    k: usize,
    n: usize,
    lead_shape: Vec<usize>,
    weight: CandidateWeight,
    region: Option<FusedRegion>,
    extras: Vec<ValueId>,
}

/// True iff an individual per-row indexed packed contraction `[M, K] x [E, N, K]` plans as a
/// packed GEMV rather than grouped tiled on `(backend, caps)`.
fn packed_indexed_plans_as_gemv(
    m: usize,
    descriptor: PackedWeight,
    experts: usize,
    backend: Backend,
    caps: &DeviceCaps,
) -> bool {
    let [n, k] = descriptor.shape();
    let Some(outputs) = m.checked_mul(n) else {
        return false;
    };
    let ns = vec![n; m];
    let Some((launch, _)) =
        packed_sibling_separate_geometry(None, &ns, k, descriptor.format(), backend, caps)
            .ok()
            .flatten()
    else {
        return false;
    };
    let grouped = TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout: WeightLayout::Nk,
        rows: TiledRows::Grouped {
            groups: experts + 1,
            block: 0,
        },
        narrowed: None,
        weight: StagedWeight::Packed(descriptor.format()),
        activation_stored: None,
    };
    gemv_wins(None, Some(launch.cost_shape(outputs, k)), grouped, caps)
}

/// Inspect `eqn` at `eqn_idx`; returns `Some(Candidate)` iff it is an exact F32 decode-GEMV
/// contraction or contraction epilogue that `backend`/`caps` can lower.
fn parse_candidate(
    g: &Graph,
    eqn_idx: usize,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
) -> Option<Candidate> {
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
    if n == 0 {
        return None;
    }

    // All operands of a lowered contraction/epilogue must be Value atoms.
    let mut input_ids = Vec::with_capacity(eqn.inputs.len());
    for atom in &eqn.inputs {
        let Atom::Value(id) = atom else {
            return None;
        };
        input_ids.push(*id);
    }
    let &activation = input_ids.first()?;
    let act_aval = g.aval(activation);
    if act_aval.dtype != DType::F32 || act_aval.shape.len() < 2 {
        return None;
    }
    let &k = act_aval.shape.last()?;
    let act_numel = act_aval
        .shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)?;
    if k == 0 {
        return None;
    }
    let lead_shape = out_aval.shape[..out_aval.shape.len() - 1].to_vec();
    if act_aval.shape[..act_aval.shape.len() - 1] != lead_shape[..] {
        return None;
    }

    let is_indexed_op = matches!(
        &eqn.op,
        OpKind::PackedContraction {
            rows: ContractionRows::Indexed {
                rows: ExpertRows::PerRow,
                ..
            },
            ..
        } | OpKind::ContractionEpilogue {
            head: ContractionHead::Packed {
                rows: ContractionRows::Indexed {
                    rows: ExpertRows::PerRow,
                    ..
                },
                ..
            },
            ..
        }
    );
    let m = if is_indexed_op {
        if out_aval.shape.len() != 2 || act_aval.shape.len() != 2 || out_aval.shape[0] == 0 {
            return None;
        }
        out_aval.shape[0]
    } else {
        if out_numel != n || act_numel != k {
            return None;
        }
        1
    };

    let dense_storage = |dtype: DType| -> Option<BufferStorage> {
        let kind = match dtype {
            DType::BF16 => StorageKind::Bf16Packed,
            other => dense_contraction_weight_storage(other)?,
        };
        Some(ValueStorage::new(kind).buffer_storage())
    };

    let parse_packed_indexed = |descriptor: PackedWeight, experts: usize| {
        if experts == 0 || descriptor.shape() != [n, k] {
            return None;
        }
        let &ids_id = input_ids.get(1)?;
        let ids_aval = g.aval(ids_id);
        if ids_aval.dtype != DType::I32 || ids_aval.shape.as_slice() != [m] {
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
        if !packed_indexed_plans_as_gemv(m, descriptor, experts, backend, caps) {
            return None;
        }
        let src_len = descriptor.sources().len();
        let carriers = input_ids.get(2..(2 + src_len))?.to_vec();
        Some((
            CandidateWeight::PackedIndexed {
                format,
                descriptor,
                experts,
                ids: ids_id,
                carriers,
            },
            2 + src_len,
        ))
    };

    let (weight, head_ops, region) = match &eqn.op {
        OpKind::DenseContraction {
            weight: dtype,
            precision,
        } if precision.is_exact() => {
            let storage = dense_storage(*dtype)?;
            let &w_id = input_ids.get(1)?;
            if g.aval(w_id).shape.as_slice() != [n, k] {
                return None;
            }
            (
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
        } if precision.is_exact() => {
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
                CandidateWeight::Packed {
                    format,
                    descriptor: *descriptor,
                    carriers,
                },
                1 + src_len,
                None,
            )
        }
        OpKind::PackedContraction {
            descriptor,
            rows:
                ContractionRows::Indexed {
                    experts,
                    rows: ExpertRows::PerRow,
                },
            precision,
        } if precision.is_exact() => {
            let (weight, head_ops) = parse_packed_indexed(*descriptor, *experts)?;
            (weight, head_ops, None)
        }
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Dense {
                    weight: dtype,
                    precision,
                },
            prologue: None,
            region,
        } if precision.is_exact() => {
            if !region.pack.is_empty() || region.narrowed_output().is_some() {
                return None;
            }
            let storage = dense_storage(*dtype)?;
            let &w_id = input_ids.get(1)?;
            if g.aval(w_id).shape.as_slice() != [n, k] {
                return None;
            }
            (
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
        } if precision.is_exact() => {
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
                CandidateWeight::Packed {
                    format,
                    descriptor: *descriptor,
                    carriers,
                },
                1 + src_len,
                Some(region.clone()),
            )
        }
        OpKind::ContractionEpilogue {
            head:
                ContractionHead::Packed {
                    descriptor,
                    rows:
                        ContractionRows::Indexed {
                            experts,
                            rows: ExpertRows::PerRow,
                        },
                    precision,
                },
            prologue: None,
            region,
        } if precision.is_exact() => {
            if !region.pack.is_empty() || region.narrowed_output().is_some() {
                return None;
            }
            let (weight, head_ops) = parse_packed_indexed(*descriptor, *experts)?;
            (weight, head_ops, Some(region.clone()))
        }
        _ => return None,
    };

    let extras = input_ids.get(head_ops..)?.to_vec();
    Some(Candidate {
        eqn_idx,
        out: eqn.out,
        layer: eqn.layer,
        activation,
        m,
        k,
        n,
        lead_shape,
        weight,
        region,
        extras,
    })
}

/// Fuse horizontal decode-GEMV (`M == 1`) and tiled (`M > 1`) sibling contractions on `g` for `(backend, caps)`.
pub(crate) fn fuse_sibling_contractions(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    feedback: Option<&RegisterFeedback>,
) -> Result<Graph, EditError> {
    let after_combined = fuse_combined_siblings(g, backend, caps)?;
    let after_separate = fuse_separate_siblings(&after_combined, backend, caps)?;
    fuse_tiled_siblings(&after_separate, backend, caps, feedback)
}

// ---------------------------------------------------------------------------------------------
// Phase 1: Combined mode (co-located equal-N paired contractions, e.g. SwiGLU / GeGLU)
// ---------------------------------------------------------------------------------------------

/// True iff there is a directed path from equation `a_idx` to equation `b_idx` in `g` OTHER than the direct operand
/// edge `direct_val -> eqns[b_idx]`.
fn has_indirect_path(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    a_idx: usize,
    b_idx: usize,
    direct_val: ValueId,
) -> bool {
    if a_idx >= b_idx {
        return false;
    }
    let span = b_idx - a_idx + 1;
    let mut reachable = vec![false; span];
    reachable[0] = true;
    for idx in (a_idx + 1)..=b_idx {
        let eqn = &g.eqns()[idx];
        let hit = eqn.inputs.iter().any(|atom| {
            let Atom::Value(v) = atom else {
                return false;
            };
            if idx == b_idx && *v == direct_val {
                return false;
            }
            producer[*v]
                .filter(|&p| p >= a_idx && p < idx)
                .is_some_and(|p| reachable[p - a_idx])
        });
        reachable[idx - a_idx] = hit;
    }
    reachable[b_idx - a_idx]
}

/// Contiguous tag-run ID for each equation: increments whenever `eqn.layer != prev.layer`.
/// Isolates Prologue (`None` before layer 0), each `LayerIndex(l)` run, and Epilogue (`None` after
/// the last layer) even in 1-layer graphs so cross-stage sibling fusion cannot split a layer run.
fn contiguous_layer_runs(g: &Graph) -> Vec<usize> {
    let mut run_ids = Vec::with_capacity(g.eqns().len());
    let mut run_id = 0usize;
    for (idx, eqn) in g.eqns().iter().enumerate() {
        if idx > 0 && eqn.layer != g.eqns()[idx - 1].layer {
            run_id += 1;
        }
        run_ids.push(run_id);
    }
    run_ids
}

/// Compose optional `region_a` (over `[head_A, extras_a..]`) and `region_b` (over `[head_B, extras_b..]`, where one
/// entry of `extras_b` is `a_out`) into a single 2-sibling combined [`FusedRegion`] over
/// `[head_A, head_B, deduplicated(extras_a, extras_b \\ {a_out})..]`.
fn compose_combined_region(
    region_a: Option<&FusedRegion>,
    extras_a: &[ValueId],
    region_b: &FusedRegion,
    extras_b: &[ValueId],
    a_out: ValueId,
) -> Option<(FusedRegion, Vec<ValueId>)> {
    let a_positions: Vec<usize> = extras_b
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == a_out).then_some(i))
        .collect();
    let &[a_pos_in_b] = a_positions.as_slice() else {
        return None;
    };

    let len_a = extras_a.len();
    let len_b_rem = extras_b.len() - 1;
    let mut combined_extras = Vec::with_capacity(len_a + len_b_rem);
    let mut extra_pos_of: HashMap<ValueId, usize> = HashMap::with_capacity(len_a + len_b_rem);
    let mut intern_extra = |id: ValueId| -> usize {
        if let Some(&pos) = extra_pos_of.get(&id) {
            pos
        } else {
            let pos = combined_extras.len();
            combined_extras.push(id);
            extra_pos_of.insert(id, pos);
            pos
        }
    };
    for &id in extras_a {
        intern_extra(id);
    }
    for (i, &id) in extras_b.iter().enumerate() {
        if i != a_pos_in_b {
            intern_extra(id);
        }
    }
    let combined_n_inputs = 2 + combined_extras.len();

    let mut combined_steps = Vec::new();
    let (steps_a_len, a_result_local) = match region_a {
        None => (0usize, LocalId::new(0)),
        Some(ra) => {
            if !ra.pack.is_empty() || ra.n_inputs != 1 + len_a {
                return None;
            }
            let map_a = |id: LocalId| -> LocalId {
                let idx = id.index();
                if idx == 0 {
                    LocalId::new(0)
                } else if idx < ra.n_inputs {
                    let ext_id = extras_a[idx - 1];
                    LocalId::new(2 + extra_pos_of[&ext_id])
                } else {
                    LocalId::new(combined_n_inputs + (idx - ra.n_inputs))
                }
            };
            for step in &ra.steps {
                let mut inputs = Vec::with_capacity(step.inputs.len());
                for operand in &step.inputs {
                    match operand {
                        FusedOperand::Local(id) => inputs.push(FusedOperand::Local(map_a(*id))),
                        FusedOperand::Lit(s) => inputs.push(FusedOperand::Lit(*s)),
                        FusedOperand::PackLane { .. } => return None,
                    }
                }
                combined_steps.push(FusedStep {
                    op: step.op,
                    inputs,
                });
            }
            (ra.steps.len(), map_a(ra.output))
        }
    };

    if !region_b.pack.is_empty() || region_b.n_inputs != 1 + extras_b.len() {
        return None;
    }
    let map_b = |id: LocalId| -> LocalId {
        let idx = id.index();
        if idx == 0 {
            LocalId::new(1)
        } else if idx < region_b.n_inputs {
            let k = idx - 1;
            if k == a_pos_in_b {
                a_result_local
            } else {
                let ext_id = extras_b[k];
                LocalId::new(2 + extra_pos_of[&ext_id])
            }
        } else {
            LocalId::new(combined_n_inputs + steps_a_len + (idx - region_b.n_inputs))
        }
    };
    for step in &region_b.steps {
        let mut inputs = Vec::with_capacity(step.inputs.len());
        for operand in &step.inputs {
            match operand {
                FusedOperand::Local(id) => inputs.push(FusedOperand::Local(map_b(*id))),
                FusedOperand::Lit(s) => inputs.push(FusedOperand::Lit(*s)),
                FusedOperand::PackLane { .. } => return None,
            }
        }
        combined_steps.push(FusedStep {
            op: step.op,
            inputs,
        });
    }
    let combined_region = FusedRegion {
        n_inputs: combined_n_inputs,
        steps: combined_steps,
        output: map_b(region_b.output),
        pack: Vec::new(),
    };
    if !combined_region.reads_input(LocalId::new(0))
        || !combined_region.reads_input(LocalId::new(1))
    {
        return None;
    }
    Some((combined_region, combined_extras))
}

fn fuse_combined_siblings(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Graph, EditError> {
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
    let candidates: Vec<Option<Candidate>> = g
        .eqns()
        .iter()
        .enumerate()
        .map(|(idx, eqn)| parse_candidate(g, idx, eqn, backend, caps))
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
                || a.k != b.k
                || a.n != b.n
                || a.lead_shape != b.lead_shape
                || a.weight.family() != b.weight.family()
            {
                continue;
            }
            if has_indirect_path(g, &producer, a_idx, b_idx, extra_val) {
                continue;
            }
            let feasible = match (&a.weight, &b.weight) {
                (CandidateWeight::Dense { storage, .. }, CandidateWeight::Dense { .. }) => {
                    dense_sibling_combined_launch(b.n, b.k, *storage, 2, None, backend, caps)
                        .is_some()
                }
                (CandidateWeight::Packed { format, .. }, CandidateWeight::Packed { .. }) => {
                    packed_sibling_combined_geometry(
                        None,
                        GemvSite {
                            outputs: b.n,
                            out_per_block: b.n,
                            k: b.k,
                            workgroup_limit: Some(caps.max_grid[0] as usize),
                        },
                        *format,
                        2,
                        backend,
                        caps,
                    )
                    .ok()
                    .flatten()
                    .is_some()
                }
                (
                    CandidateWeight::PackedIndexed { format, .. },
                    CandidateWeight::PackedIndexed { .. },
                ) => b.m.checked_mul(b.n).is_some_and(|outputs| {
                    packed_sibling_combined_geometry(
                        None,
                        GemvSite {
                            outputs,
                            out_per_block: b.n,
                            k: b.k,
                            workgroup_limit: Some(caps.max_grid[0] as usize),
                        },
                        *format,
                        2,
                        backend,
                        caps,
                    )
                    .ok()
                    .flatten()
                    .is_some()
                }),
                _ => false,
            };
            if !feasible {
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

            let (kind, mut inputs) = match (&a.weight, &b.weight) {
                (
                    CandidateWeight::Dense {
                        dtype, weight: w_a, ..
                    },
                    CandidateWeight::Dense { weight: w_b, .. },
                ) => (
                    SiblingKind::Dense { weight: *dtype },
                    vec![
                        Atom::Value(b.activation),
                        Atom::Value(*w_a),
                        Atom::Value(*w_b),
                    ],
                ),
                (
                    CandidateWeight::Packed {
                        descriptor: d_a,
                        carriers: c_a,
                        ..
                    },
                    CandidateWeight::Packed {
                        descriptor: d_b,
                        carriers: c_b,
                        ..
                    },
                ) => {
                    let mut ins =
                        Vec::with_capacity(1 + c_a.len() + c_b.len() + combined_extras.len());
                    ins.push(Atom::Value(b.activation));
                    ins.extend(c_a.iter().copied().map(Atom::Value));
                    ins.extend(c_b.iter().copied().map(Atom::Value));
                    (
                        SiblingKind::Packed {
                            descriptors: vec![*d_a, *d_b],
                        },
                        ins,
                    )
                }
                (
                    CandidateWeight::PackedIndexed {
                        descriptor: d_a,
                        experts,
                        ids,
                        carriers: c_a,
                        ..
                    },
                    CandidateWeight::PackedIndexed {
                        descriptor: d_b,
                        carriers: c_b,
                        ..
                    },
                ) => {
                    let mut ins =
                        Vec::with_capacity(2 + c_a.len() + c_b.len() + combined_extras.len());
                    ins.push(Atom::Value(b.activation));
                    ins.extend(c_a.iter().copied().map(Atom::Value));
                    ins.extend(c_b.iter().copied().map(Atom::Value));
                    ins.push(Atom::Value(*ids));
                    (
                        SiblingKind::PackedIndexed {
                            descriptors: vec![*d_a, *d_b],
                            experts: *experts,
                        },
                        ins,
                    )
                }
                _ => continue,
            };
            inputs.extend(combined_extras.iter().copied().map(Atom::Value));
            let op = OpKind::SiblingContraction {
                kind,
                prologue: None,
                output: SiblingOutput::Combined {
                    siblings: 2,
                    region: combined_region,
                },
                precision: OperandPrecision::Exact,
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

// ---------------------------------------------------------------------------------------------
// Phase 2: Separate mode (grid-partitioned multi-output GEMV via SideOutput)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BucketKey {
    activation: ValueId,
    layer: Option<LayerIndex>,
    run_id: usize,
    k: usize,
    family: FamilyKey,
    lead_shape: Vec<usize>,
}

/// Supernode DAG for incremental antichain contraction and layer-monotone topological emission.
struct ContractedDag {
    /// Active supernodes (`true` while unmerged into another supernode).
    active: Vec<bool>,
    /// Outgoing supernode edges (`u -> v`).
    succs: Vec<Vec<usize>>,
    /// Contiguous tag-run ID inherited from the original equation sequence.
    run_id: Vec<usize>,
    /// Smallest original equation index contained in this supernode (tie-breaker preserving program order).
    min_orig_idx: Vec<usize>,
    /// Current supernode owning each original equation index `0..n_eqns`.
    owner_of_eqn: Vec<usize>,
}

impl ContractedDag {
    fn from_graph(g: &Graph, run_ids: &[usize]) -> Self {
        let n = g.eqns().len();
        let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
        let mut succs = vec![Vec::new(); n];
        for (v, eqn) in g.eqns().iter().enumerate() {
            producer[eqn.out] = Some(v);
            for atom in &eqn.inputs {
                let Atom::Value(val) = atom else {
                    continue;
                };
                if let Some(u) = producer[*val]
                    && u != v
                    && !succs[u].contains(&v)
                {
                    succs[u].push(v);
                }
            }
        }
        Self {
            active: vec![true; n],
            succs,
            run_id: run_ids.to_vec(),
            min_orig_idx: (0..n).collect(),
            owner_of_eqn: (0..n).collect(),
        }
    }

    fn owner(&self, eqn_idx: usize) -> usize {
        self.owner_of_eqn[eqn_idx]
    }

    /// True iff `start` reaches `goal` through directed edges of the active supernode DAG.
    fn reaches(&self, start: usize, goal: usize) -> bool {
        if start == goal {
            return true;
        }
        let mut visited = vec![false; self.active.len()];
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            for &v in &self.succs[u] {
                if !self.active[v] || visited[v] {
                    continue;
                }
                if v == goal {
                    return true;
                }
                visited[v] = true;
                stack.push(v);
            }
        }
        false
    }

    /// True iff `candidate` has no directed path to or from any supernode in `group`.
    fn independent_of_group(&self, group: &[usize], candidate: usize) -> bool {
        group.iter().all(|&member| {
            member != candidate
                && !self.reaches(member, candidate)
                && !self.reaches(candidate, member)
        })
    }

    /// Contract antichain `members` into `members[0]`, updating all incident edges and `owner_of_eqn`.
    fn contract(&mut self, members: &[usize]) -> usize {
        let anchor = members[0];
        let member_set: HashSet<usize> = members.iter().copied().collect();
        for &m in &members[1..] {
            self.active[m] = false;
            self.min_orig_idx[anchor] = self.min_orig_idx[anchor].min(self.min_orig_idx[m]);
            let moved = std::mem::take(&mut self.succs[m]);
            for dst in moved {
                if !member_set.contains(&dst) && !self.succs[anchor].contains(&dst) {
                    self.succs[anchor].push(dst);
                }
            }
        }
        self.succs[anchor].retain(|dst| !member_set.contains(dst) && self.active[*dst]);
        for u in 0..self.active.len() {
            if !self.active[u] || u == anchor {
                continue;
            }
            let mut points_to_group = false;
            self.succs[u].retain(|dst| {
                if member_set.contains(dst) {
                    points_to_group = true;
                    false
                } else {
                    self.active[*dst]
                }
            });
            if points_to_group && !self.succs[u].contains(&anchor) {
                self.succs[u].push(anchor);
            }
        }
        for owner in &mut self.owner_of_eqn {
            if member_set.contains(owner) {
                *owner = anchor;
            }
        }
        anchor
    }

    /// Layer-monotone topological order of all active supernodes, breaking ties by `min_orig_idx`.
    /// When every contracted group is an antichain, every active supernode has zero in-degree at pop time;
    /// any cyclic supernodes left by a broken reachability invariant are appended in index order so
    /// `with_eqns` surfaces the cycle as an `EditError` instead of silently hiding it.
    fn topological_order(&self) -> Vec<usize> {
        let total_active = self.active.iter().filter(|&&a| a).count();
        let mut in_degree = vec![0usize; self.active.len()];
        for (u, succs) in self.succs.iter().enumerate() {
            if !self.active[u] {
                continue;
            }
            for &v in succs {
                if self.active[v] {
                    in_degree[v] += 1;
                }
            }
        }
        let mut ready = BinaryHeap::new();
        for u in 0..self.active.len() {
            if self.active[u] && in_degree[u] == 0 {
                ready.push(Reverse((self.run_id[u], self.min_orig_idx[u], u)));
            }
        }
        let mut emitted = vec![false; self.active.len()];
        let mut order = Vec::with_capacity(total_active);
        while let Some(Reverse((_, _, u))) = ready.pop() {
            emitted[u] = true;
            order.push(u);
            for &v in &self.succs[u] {
                if !self.active[v] {
                    continue;
                }
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    ready.push(Reverse((self.run_id[v], self.min_orig_idx[v], v)));
                }
            }
        }
        if order.len() < total_active {
            for (u, &is_active) in self.active.iter().enumerate() {
                if is_active && !emitted[u] {
                    order.push(u);
                }
            }
        }
        order
    }
}

fn single_candidate_cycles(cand: &Candidate, backend: Backend, caps: &DeviceCaps) -> Option<f64> {
    match &cand.weight {
        CandidateWeight::Dense { storage, .. } => {
            dense_sibling_separate_launch(&[cand.n], cand.k, *storage, None, backend, caps)
                .map(|(_, cycles)| cycles)
        }
        CandidateWeight::Packed { format, .. } => {
            packed_sibling_separate_geometry(None, &[cand.n], cand.k, *format, backend, caps)
                .ok()
                .flatten()
                .map(|(_, cycles)| cycles)
        }
        CandidateWeight::PackedIndexed { .. } => None,
    }
}

fn separate_group_cycles(
    first: &Candidate,
    ns: &[usize],
    backend: Backend,
    caps: &DeviceCaps,
) -> Option<f64> {
    match &first.weight {
        CandidateWeight::Dense { storage, .. } => {
            dense_sibling_separate_launch(ns, first.k, *storage, None, backend, caps)
                .map(|(_, cycles)| cycles)
        }
        CandidateWeight::Packed { format, .. } => {
            packed_sibling_separate_geometry(None, ns, first.k, *format, backend, caps)
                .ok()
                .flatten()
                .map(|(_, cycles)| cycles)
        }
        CandidateWeight::PackedIndexed { .. } => None,
    }
}

fn build_separate_equations(g: &Graph, members: &[&Candidate]) -> Option<Vec<Eqn>> {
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
        CandidateWeight::PackedIndexed { .. } => return None,
    };

    let mut inputs = vec![Atom::Value(first.activation)];
    for member in members {
        match &member.weight {
            CandidateWeight::Dense { weight, .. } => inputs.push(Atom::Value(*weight)),
            CandidateWeight::Packed { carriers, .. } => {
                inputs.extend(carriers.iter().copied().map(Atom::Value));
            }
            CandidateWeight::PackedIndexed { .. } => return None,
        }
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
        precision: OperandPrecision::Exact,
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

fn fuse_separate_siblings(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Graph, EditError> {
    let n_eqns = g.eqns().len();
    let run_ids = contiguous_layer_runs(g);

    let mut buckets: HashMap<BucketKey, Vec<Candidate>> = HashMap::new();
    let mut bucket_order: Vec<BucketKey> = Vec::new();
    for (idx, eqn) in g.eqns().iter().enumerate() {
        let Some(cand) = parse_candidate(g, idx, eqn, backend, caps) else {
            continue;
        };
        let key = BucketKey {
            activation: cand.activation,
            layer: cand.layer,
            run_id: run_ids[idx],
            k: cand.k,
            family: cand.weight.family(),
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
        let single_costs: Vec<Option<f64>> = cands
            .iter()
            .map(|c| single_candidate_cycles(c, backend, caps))
            .collect();
        let mut used = vec![false; cands.len()];

        for start in 0..cands.len() {
            if used[start] {
                continue;
            }
            let Some(mut group_cycles) = single_costs[start] else {
                continue;
            };
            let mut group_indices = vec![start];
            let mut group_supernodes = vec![dag.owner(cands[start].eqn_idx)];
            let mut group_ns = vec![cands[start].n];

            for next in (start + 1)..cands.len() {
                if used[next] || group_indices.len() >= MAX_SIBLINGS {
                    continue;
                }
                let Some(next_single) = single_costs[next] else {
                    continue;
                };
                let next_super = dag.owner(cands[next].eqn_idx);
                if !dag.independent_of_group(&group_supernodes, next_super) {
                    continue;
                }
                let mut trial_ns = group_ns.clone();
                trial_ns.push(cands[next].n);
                let Some(trial_cycles) =
                    separate_group_cycles(&cands[start], &trial_ns, backend, caps)
                else {
                    continue;
                };
                // Marginal cost gate: adding `next` must beat keeping the current group and `next` separate.
                if trial_cycles < group_cycles + next_single {
                    group_indices.push(next);
                    group_supernodes.push(next_super);
                    group_ns = trial_ns;
                    group_cycles = trial_cycles;
                }
            }

            if group_indices.len() >= MIN_SIBLINGS {
                let members: Vec<&Candidate> =
                    group_indices.iter().map(|&idx| &cands[idx]).collect();
                let Some(emitted) = build_separate_equations(g, &members) else {
                    continue;
                };
                for &idx in &group_indices {
                    used[idx] = true;
                }
                let anchor = dag.contract(&group_supernodes);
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

// ---------------------------------------------------------------------------------------------
// Phase 3: M > 1 Horizontal Tiled Siblings (Separate mode -> ContractionSpec::SiblingTiled)
// ---------------------------------------------------------------------------------------------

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
            CandidateWeight::Packed { format, .. } => StagedWeight::Packed(*format),
            CandidateWeight::PackedIndexed { .. } => {
                unreachable!("tiled sibling candidates exclude PackedIndexed")
            }
        }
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
    if n == 0 || out_numel <= n {
        return None;
    }
    let m = out_numel / n;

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
    if k == 0 || act_numel != m.checked_mul(k)? {
        return None;
    }
    let lead_shape = out_aval.shape[..out_aval.shape.len() - 1].to_vec();
    if act_aval.shape[..act_aval.shape.len() - 1] != lead_shape[..] {
        return None;
    }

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
) -> Option<SingleTiledPlan> {
    let shape = TiledShape {
        blocks: 1,
        m_per_block: cand.m,
        out_per_block: cand.n,
        k: cand.k,
        layout: WeightLayout::Nk,
        rows: TiledRows::Dense,
        narrowed: cand.precision.fragment_dtype(),
        weight: cand.staged_weight(),
        activation_stored: cand.activation_stored,
    };
    let tiling = RegisterTiling::tiling_of(shape, caps, feasibility)?;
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
    let base_tiles = cand
        .m
        .div_ceil(edge_m)
        .checked_mul(cand.n.div_ceil(edge_n))?;
    let split_k = choose_split_k(shape, tiling, base_tiles, caps, false);
    let total_tiles = base_tiles.checked_mul(split_k)?;
    let one_wave_cost = tiling.tiled_wave_cost(shape, 1, caps);
    let wave_cost = if split_k > 1 {
        // Split-K divides the K-loop work across `split_k` slices and adds a reduction dispatch.
        tiling.tiled_wave_cost(shape, total_tiles, caps) / (split_k as f64) + 0.05 * one_wave_cost
    } else {
        tiling.tiled_wave_cost(shape, total_tiles, caps)
    };
    Some(SingleTiledPlan {
        wave_cost,
        fused_base_cost: tiling.tiled_wave_cost(shape, base_tiles, caps),
    })
}

fn fused_tiled_plan(
    first: &TiledCandidate,
    ns: &[usize],
    caps: &DeviceCaps,
    feasibility: Feasibility<'_>,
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
        rows: TiledRows::Dense,
        narrowed: first.precision.fragment_dtype(),
        weight: first.staged_weight(),
        activation_stored: first.activation_stored,
    };
    let tiling = RegisterTiling::sibling_tiling(rep_shape, ns, caps, feasibility)?;
    let (edge_m, edge_n) = tiling.output_tile();
    let m_tiles = first.m.div_ceil(edge_m);
    let total_n_tiles = ns
        .iter()
        .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s.div_ceil(edge_n)))?;
    let fused_tiles = m_tiles.checked_mul(total_n_tiles)?;
    u32::try_from(fused_tiles).ok()?;
    let limit_x = caps.max_grid[0].max(1) as usize;
    let y_groups = fused_tiles.div_ceil(limit_x);
    if y_groups > caps.max_grid[1] as usize {
        return None;
    }
    let x_groups = fused_tiles.min(limit_x);
    u32::try_from(x_groups.checked_mul(tiling.workgroup_lanes())?).ok()?;
    let mut sibling_caps = *caps;
    sibling_caps.async_global_to_lds = false;
    let wave_cost = tiling.tiled_wave_cost(rep_shape, fused_tiles, &sibling_caps);
    Some((fused_tiles, wave_cost))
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
        CandidateWeight::PackedIndexed { .. } => return None,
    };

    let mut inputs = vec![Atom::Value(first.activation)];
    for member in members {
        match &member.weight {
            CandidateWeight::Dense { weight, .. } => inputs.push(Atom::Value(*weight)),
            CandidateWeight::Packed { carriers, .. } => {
                inputs.extend(carriers.iter().copied().map(Atom::Value));
            }
            CandidateWeight::PackedIndexed { .. } => return None,
        }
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

fn fuse_tiled_siblings(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    feedback: Option<&RegisterFeedback>,
) -> Result<Graph, EditError> {
    let n_eqns = g.eqns().len();
    let run_ids = contiguous_layer_runs(g);
    let feasibility = feedback_feasibility(feedback);
    let predicted_narrow = super::narrow_storage::predicted_narrow_activations(g, caps);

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
            .map(|c| single_tiled_plan(c, caps, feasibility))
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
                    fused_tiled_plan(&cands[start], &trial_ns, caps, feasibility)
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
