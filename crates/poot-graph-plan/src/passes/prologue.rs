//! Cost-scored fusion of single-row [`OpKind::FusedRow`] reductions (e.g. `RMSNorm` / `LayerNorm`)
//! into the workgroup prologue of consuming `M == 1` decode GEMVs (`ContractionEpilogue` /
//! `SiblingContraction`, Option C Pillar `a3`).
//!
//! Only fires when:
//! - the `FusedRow` producer is unpinned, has no side outputs, produces a single `F32` row of width
//!   `K <= 8192`, and all of its leaves lower cleanly through the prologue's `WeightLane` reader;
//! - every ultimate reader of the row (walking through unpinned equal-numel `Reshape`s) is operand
//!   `0` of `1..=2` exact `M == 1` GEMV contractions (`DenseContraction`, `PackedContraction(Blocks(1))`,
//!   `ContractionEpilogue`, or `SiblingContraction(Dense | Packed)`), so the standalone `FusedRow`
//!   dispatch vanishes completely; and
//! - the joint `GemvDevice` cycle cost model ([`prologue_fusion_wins`]) predicts strictly fewer
//!   cycles fused than standalone `FusedRow` + unfused GEMV(s), factoring in `act_lds[0..K]`
//!   occupancy throttling, eliminated global `Stream::Activation` L1 traffic, and per-round
//!   redundant prologue compute across all consumer workgroups.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{
    Atom, ContractionHead, ContractionRows, EditError, Eqn, Graph, LocalId, OpKind, RowRegion,
    RowStep, SiblingKind, SiblingOutput, Storage, TensorType, ValueId, ValueMeta, ValueTable,
};
use poot_kernelgen::BodyLimits;
use poot_target::{Backend, DeviceCaps};
use poot_tensor::DType;

use crate::packed_block_float::{
    PACKED_LOWERING, PackedKernelOpKind, admit_packed, check_source_addressable,
};
use crate::passes::dtype_widen::{Bf16ConstLane, bf16_const_lane};
use crate::planner::gemv_geometry::{
    GemvSite, PrologueConsumerPlan, PrologueWorkSummary, dense_sibling_combined_launch,
    dense_sibling_separate_launch, packed_gemv_geometry, packed_sibling_combined_geometry,
    packed_sibling_separate_geometry, prologue_fusion_wins,
};
use crate::predicates::{GraphTables, Views, dense_decode_gemv_in};
use crate::refusal::Site;
use crate::storage_analysis::dense_contraction_weight_storage;
use crate::types::{StorageKind, ValueStorage};

/// Maximum single-row reduction width `K` considered for `act_lds[0..K]` workgroup staging.
const MAX_PROLOGUE_K: usize = 8192;

/// Maximum number of `M == 1` GEMV consumers a single-row reduction prologue may fold into.
const MAX_PROLOGUE_CONSUMERS: usize = 2;

/// Structural consumer match for one `M == 1` decode GEMV that can absorb a single-row prologue.
struct ConsumerMatch {
    eqn_idx: usize,
    act_shape: Vec<usize>,
    plan: PrologueConsumerPlan,
}

fn dense_storage(dtype: DType) -> Option<poot_target::BufferStorage> {
    let kind = match dtype {
        DType::BF16 => StorageKind::Bf16Packed,
        other => dense_contraction_weight_storage(other)?,
    };
    Some(ValueStorage::new(kind).buffer_storage())
}

/// Evaluate whether `eqn` is an eligible `M == 1` exact decode GEMV consumer of depth `k` and
/// return its planned [`PrologueConsumerPlan`] for the joint `GemvDevice` cost model.
fn match_gemv_consumer(
    g: &Graph,
    eqn: &Eqn,
    k: usize,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Option<PrologueConsumerPlan> {
    let tables = GraphTables::from(g);
    let site = Site::new(tables, eqn, backend, limits);
    let out_shape = &g.aval(eqn.out).shape;
    let &n = out_shape.last()?;
    let out_numel: usize = out_shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    if out_shape.len() < 2 || n == 0 || out_numel != n {
        return None;
    }

    match &eqn.op {
        OpKind::DenseContraction { weight, precision } if precision.is_exact() => {
            let storage = dense_storage(*weight)?;
            let launch = dense_decode_gemv_in(eqn, out_shape, out_numel, None, caps)?;
            let body =
                poot_kernelgen::GemvBodyCost::of_dense(storage, launch.schedule(backend, k), caps)
                    .ok()?;
            let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
            let workgroups = n.div_ceil(cols_per_wg);
            let existing_lds_arrays = if launch.width / launch.cols == 1 {
                0
            } else {
                launch.rows.get() as usize
            };
            Some(PrologueConsumerPlan {
                launch,
                workgroups,
                existing_lds_arrays,
                body,
            })
        }
        OpKind::ContractionEpilogue {
            head: ContractionHead::Dense {
                weight, precision, ..
            },
            prologue: None,
            region,
        } if precision.is_exact()
            && region.pack.is_empty()
            && region.narrowed_output().is_none() =>
        {
            let storage = dense_storage(*weight)?;
            let launch = dense_decode_gemv_in(eqn, out_shape, out_numel, None, caps)?;
            let body =
                poot_kernelgen::GemvBodyCost::of_dense(storage, launch.schedule(backend, k), caps)
                    .ok()?;
            let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
            let workgroups = n.div_ceil(cols_per_wg);
            let existing_lds_arrays = if launch.width / launch.cols == 1 {
                0
            } else {
                launch.rows.get() as usize
            };
            Some(PrologueConsumerPlan {
                launch,
                workgroups,
                existing_lds_arrays,
                body,
            })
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
            let shape = GemvSite {
                outputs: n,
                out_per_block: n,
                k,
                workgroup_limit: None,
            };
            let launch = packed_gemv_geometry(site, shape, format, backend, caps).ok()??;
            let body =
                poot_kernelgen::packed_gemv_body_cost(format, launch.schedule(backend, k), caps)
                    .ok()?;
            let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
            let workgroups = n.div_ceil(cols_per_wg);
            let existing_lds_arrays = if launch.width / launch.cols == 1 {
                0
            } else {
                launch.rows.get() as usize
            };
            Some(PrologueConsumerPlan {
                launch,
                workgroups,
                existing_lds_arrays,
                body,
            })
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
        } if precision.is_exact()
            && region.pack.is_empty()
            && region.narrowed_output().is_none() =>
        {
            let format = admit_packed(
                PACKED_LOWERING,
                *descriptor,
                PackedKernelOpKind::Contraction,
                caps,
            )
            .ok()?;
            check_source_addressable(*descriptor, backend).ok()?;
            let shape = GemvSite {
                outputs: n,
                out_per_block: n,
                k,
                workgroup_limit: None,
            };
            let launch = packed_gemv_geometry(site, shape, format, backend, caps).ok()??;
            let body =
                poot_kernelgen::packed_gemv_body_cost(format, launch.schedule(backend, k), caps)
                    .ok()?;
            let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
            let workgroups = n.div_ceil(cols_per_wg);
            let existing_lds_arrays = if launch.width / launch.cols == 1 {
                0
            } else {
                launch.rows.get() as usize
            };
            Some(PrologueConsumerPlan {
                launch,
                workgroups,
                existing_lds_arrays,
                body,
            })
        }
        OpKind::SiblingContraction {
            kind,
            prologue: None,
            output,
            precision,
        } if precision.is_exact() => {
            let siblings = output.siblings();
            match (kind, output) {
                (SiblingKind::Dense { weight }, SiblingOutput::Separate { .. }) => {
                    let storage = dense_storage(*weight)?;
                    let mut ns = Vec::with_capacity(siblings);
                    for s in 0..siblings {
                        let Atom::Value(w_id) = *eqn.inputs.get(1 + s)? else {
                            return None;
                        };
                        ns.push(*g.aval(w_id).shape.first()?);
                    }
                    let (launch, _) =
                        dense_sibling_separate_launch(&ns, k, storage, None, backend, caps)?;
                    let body = poot_kernelgen::GemvBodyCost::of_dense(
                        storage,
                        launch.schedule(backend, k),
                        caps,
                    )
                    .ok()?;
                    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
                    let workgroups = ns.iter().try_fold(0usize, |acc, &n_s| {
                        acc.checked_add(n_s.div_ceil(cols_per_wg))
                    })?;
                    Some(PrologueConsumerPlan {
                        launch,
                        workgroups,
                        existing_lds_arrays: launch.rows.get() as usize,
                        body,
                    })
                }
                (SiblingKind::Dense { weight }, SiblingOutput::Combined { siblings, .. }) => {
                    let storage = dense_storage(*weight)?;
                    let launch = dense_sibling_combined_launch(
                        n, k, storage, *siblings, None, backend, caps,
                    )?;
                    let base = poot_kernelgen::GemvBodyCost::of_dense(
                        storage,
                        launch.schedule(backend, k),
                        caps,
                    )
                    .ok()?;
                    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
                    let workgroups = n.div_ceil(cols_per_wg);
                    Some(PrologueConsumerPlan {
                        launch,
                        workgroups,
                        existing_lds_arrays: siblings.saturating_mul(launch.rows.get() as usize),
                        body: base,
                    })
                }
                (SiblingKind::Packed { descriptors }, SiblingOutput::Separate { .. }) => {
                    let format = admit_packed(
                        PACKED_LOWERING,
                        *descriptors.first()?,
                        PackedKernelOpKind::Contraction,
                        caps,
                    )
                    .ok()?;
                    let ns: Vec<usize> = descriptors.iter().map(|d| d.shape()[0]).collect();
                    let (launch, _) =
                        packed_sibling_separate_geometry(None, &ns, k, format, backend, caps)
                            .ok()??;
                    let body = poot_kernelgen::packed_gemv_body_cost(
                        format,
                        launch.schedule(backend, k),
                        caps,
                    )
                    .ok()?;
                    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
                    let workgroups = ns.iter().try_fold(0usize, |acc, &n_s| {
                        acc.checked_add(n_s.div_ceil(cols_per_wg))
                    })?;
                    Some(PrologueConsumerPlan {
                        launch,
                        workgroups,
                        existing_lds_arrays: launch.rows.get() as usize,
                        body,
                    })
                }
                (SiblingKind::Packed { descriptors }, SiblingOutput::Combined { siblings, .. }) => {
                    let format = admit_packed(
                        PACKED_LOWERING,
                        *descriptors.first()?,
                        PackedKernelOpKind::Contraction,
                        caps,
                    )
                    .ok()?;
                    let (launch, _) = packed_sibling_combined_geometry(
                        None,
                        GemvSite {
                            outputs: n,
                            out_per_block: n,
                            k,
                            workgroup_limit: Some(caps.max_grid[0] as usize),
                        },
                        format,
                        *siblings,
                        backend,
                        caps,
                    )
                    .ok()??;
                    let body = poot_kernelgen::GemvBodyCost::of_packed_sibling(
                        format,
                        *siblings,
                        launch.schedule(backend, k),
                        caps,
                    )
                    .ok()?;
                    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
                    let workgroups = n.div_ceil(cols_per_wg);
                    Some(PrologueConsumerPlan {
                        launch,
                        workgroups,
                        existing_lds_arrays: siblings.saturating_mul(launch.rows.get() as usize),
                        body,
                    })
                }
                (SiblingKind::PackedIndexed { .. }, _) => None,
            }
        }
        _ => None,
    }
}

/// Check that every external leaf of `pro` (`eqn.inputs`) lowers cleanly inside a GEMV prologue on
/// `(backend, caps)` and return the sum of distinct leaf byte footprints.
fn check_prologue_leaves(
    g: &Graph,
    views: &Views,
    eqn: &Eqn,
    pro: &RowRegion,
    backend: Backend,
    caps: &DeviceCaps,
) -> Option<usize> {
    if eqn.inputs.len() != pro.n_inputs || pro.n_inputs == 0 {
        return None;
    }
    let target = crate::Target::Gpu {
        backend,
        caps: *caps,
    };
    let mut seen: HashSet<ValueId> = HashSet::new();
    let mut input_bytes = 0usize;
    for (pos, atom) in eqn.inputs.iter().enumerate() {
        let Atom::Value(v) = *atom else {
            return None;
        };
        let aval = g.aval(v);
        match aval.dtype {
            DType::F32 => {}
            DType::BF16 => {
                if !pro.widens_input(LocalId::new(pos)) {
                    return None;
                }
                if !g.meta(v).storage.holds_weight_bytes() {
                    return None;
                }
                if bf16_const_lane(g, views, v, &target) != Bf16ConstLane::Packed {
                    return None;
                }
            }
            _ => return None,
        }
        if seen.insert(v) {
            let numel = aval
                .shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))?;
            input_bytes = input_bytes.checked_add(numel.checked_mul(aval.dtype.byte_size())?)?;
        }
    }
    Some(input_bytes)
}

/// Trace all ultimate readers of `root` through unpinned single-row `Reshape` equations of width `k`.
/// Returns `None` if any value along the chain is pinned, any consumer reads it at a non-0 operand
/// position, any consumer is not an eligible `M == 1` GEMV, or `consumers.len() > MAX_PROLOGUE_CONSUMERS`.
#[expect(
    clippy::too_many_arguments,
    reason = "consumer tracer threads graph, consumer map, pinned set, already-claimed equations, root value, k, backend, caps, and limits"
)]
fn collect_gemv_consumers(
    g: &Graph,
    uses: &ValueTable<Vec<(usize, usize)>>,
    pinned: &HashSet<ValueId>,
    claimed_eqns: &HashSet<usize>,
    root: ValueId,
    k: usize,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Option<(Vec<ConsumerMatch>, Vec<usize>)> {
    let mut worklist = vec![root];
    let mut visited_vals = HashSet::from([root]);
    let mut dead_reshapes = Vec::new();
    let mut consumers: Vec<ConsumerMatch> = Vec::new();
    let mut consumer_eqn_set: HashSet<usize> = HashSet::new();

    while let Some(val) = worklist.pop() {
        if pinned.contains(&val) {
            return None;
        }
        let val_uses = &uses[val];
        if val_uses.is_empty() {
            return None;
        }
        for &(eqn_idx, pos) in val_uses {
            if claimed_eqns.contains(&eqn_idx) {
                return None;
            }
            let eqn = &g.eqns()[eqn_idx];
            if matches!(eqn.op, OpKind::Reshape { .. }) && pos == 0 {
                let out_aval = g.aval(eqn.out);
                let out_numel = out_aval
                    .shape
                    .iter()
                    .try_fold(1usize, |a, &d| a.checked_mul(d))?;
                if out_aval.dtype != DType::F32
                    || out_aval.shape.last().copied() != Some(k)
                    || out_numel != k
                {
                    return None;
                }
                if visited_vals.insert(eqn.out) {
                    dead_reshapes.push(eqn_idx);
                    worklist.push(eqn.out);
                }
                continue;
            }
            // Must be operand 0 of a distinct eligible GEMV contraction.
            if pos != 0 || !consumer_eqn_set.insert(eqn_idx) {
                return None;
            }
            if consumers.len() >= MAX_PROLOGUE_CONSUMERS {
                return None;
            }
            let plan = match_gemv_consumer(g, eqn, k, backend, caps, limits)?;
            consumers.push(ConsumerMatch {
                eqn_idx,
                act_shape: g.aval(val).shape.clone(),
                plan,
            });
        }
    }

    if consumers.is_empty() {
        return None;
    }
    // Reject if any consumer also reads `root` or an intermediate reshape at another operand position.
    for consumer in &consumers {
        let eqn = &g.eqns()[consumer.eqn_idx];
        for atom in eqn.inputs.iter().skip(1) {
            if let Atom::Value(v) = atom
                && visited_vals.contains(v)
            {
                return None;
            }
        }
    }
    Some((consumers, dead_reshapes))
}

/// Adapt `pro` and its external inputs `pro_inputs` to produce `target_shape` (a single-row shape
/// ending in `K` with all leading extents equal to `1`). Inserts zero-dispatch leading-1 `Reshape`
/// equations into `inserted_eqns` (cached in `reshape_cache`) only when an input's rank exceeds
/// `target_shape.len()`.
fn adapt_prologue_to_shape(
    g: &Graph,
    edit: &mut poot_graph_ir::GraphEdit,
    pro: &RowRegion,
    pro_eqn: &Eqn,
    target_shape: &[usize],
    reshape_cache: &mut HashMap<(ValueId, Vec<usize>), ValueId>,
    inserted_eqns: &mut Vec<Eqn>,
) -> Option<(RowRegion, Vec<Atom>)> {
    let pro_inputs = &pro_eqn.inputs;
    let layer = pro_eqn.layer;
    let target_rank = target_shape.len();
    if target_rank == 0 {
        return None;
    }
    let mut adapted = pro.clone();
    adapted.axis = target_rank - 1;
    let mut adapted_inputs = Vec::with_capacity(pro_inputs.len());
    let mut adapted_types = Vec::with_capacity(pro_inputs.len());

    for atom in pro_inputs {
        let Atom::Value(v) = *atom else {
            return None;
        };
        let aval = g.aval(v);
        if aval.shape.len() <= target_rank {
            // Trailing-aligned numpy broadcast already matches `target_shape`.
            adapted_inputs.push(Atom::Value(v));
            adapted_types.push(aval.clone());
        } else {
            // Strip excess leading unit dimensions so the rank matches `target_rank`.
            let drop = aval.shape.len() - target_rank;
            if !aval.shape[..drop].iter().all(|&d| d == 1) {
                return None;
            }
            let new_shape = aval.shape[drop..].to_vec();
            let new_aval = TensorType::new(new_shape.clone(), aval.dtype);
            let reshaped_id = *reshape_cache
                .entry((v, new_shape.clone()))
                .or_insert_with(|| {
                    let id =
                        edit.push_value(ValueMeta::new(new_aval.clone(), Storage::Device, None));
                    inserted_eqns.push(Eqn {
                        op: OpKind::Reshape { shape: new_shape },
                        inputs: vec![Atom::Value(v)],
                        out: id,
                        layer,
                    });
                    id
                });
            adapted_inputs.push(Atom::Value(reshaped_id));
            adapted_types.push(new_aval);
        }
    }

    let inferred = adapted.infer(&adapted_types).ok()?;
    if inferred.dtype != DType::F32 || inferred.shape.as_slice() != target_shape {
        return None;
    }
    Some((adapted, adapted_inputs))
}

/// Build the rewritten consumer equation with `prologue` attached, verifying `OpKind::infer` agrees
/// with `g.aval(eqn.out)`.
fn rewrite_consumer(
    g: &Graph,
    edit: &poot_graph_ir::GraphEdit,
    eqn: &Eqn,
    pro: RowRegion,
    pro_inputs: Vec<Atom>,
) -> Option<Eqn> {
    let boxed = Some(Box::new(pro));
    let new_op = match &eqn.op {
        OpKind::DenseContraction { weight, precision } => OpKind::ContractionEpilogue {
            head: ContractionHead::Dense {
                weight: *weight,
                precision: *precision,
            },
            prologue: boxed,
            region: ContractionHead::identity_epilogue(),
        },
        OpKind::PackedContraction {
            descriptor,
            rows,
            precision,
        } => OpKind::ContractionEpilogue {
            head: ContractionHead::Packed {
                descriptor: *descriptor,
                rows: *rows,
                precision: *precision,
            },
            prologue: boxed,
            region: ContractionHead::identity_epilogue(),
        },
        OpKind::ContractionEpilogue {
            head,
            prologue: None,
            region,
        } => OpKind::ContractionEpilogue {
            head: *head,
            prologue: boxed,
            region: region.clone(),
        },
        OpKind::SiblingContraction {
            kind,
            prologue: None,
            output,
            precision,
        } => OpKind::SiblingContraction {
            kind: kind.clone(),
            prologue: boxed,
            output: output.clone(),
            precision: *precision,
        },
        _ => return None,
    };

    let mut new_inputs = pro_inputs;
    new_inputs.extend_from_slice(eqn.inputs.get(1..)?);
    let operand_types: Vec<TensorType> = new_inputs
        .iter()
        .map(|atom| match atom {
            Atom::Value(v) => edit.values()[*v].aval.clone(),
            Atom::Lit(s) => s.ty(),
        })
        .collect();
    if new_op.infer(&operand_types).ok().as_ref() != Some(g.aval(eqn.out)) {
        return None;
    }
    Some(Eqn {
        op: new_op,
        inputs: new_inputs,
        out: eqn.out,
        layer: eqn.layer,
    })
}

/// Fold cost-beneficial single-row [`OpKind::FusedRow`] producers into the workgroup prologue of
/// their consuming `M == 1` GEMV / `SiblingContraction` equation(s).
pub(crate) fn fuse_contraction_prologues(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    limits: BodyLimits,
) -> Result<Graph, EditError> {
    let target = crate::Target::Gpu {
        backend,
        caps: *caps,
    };
    let views = crate::predicates::compute_views(g, &target);
    let pinned: HashSet<ValueId> = g.pinned_values().collect();

    let mut uses: ValueTable<Vec<(usize, usize)>> =
        ValueTable::filled(g.values().len(), Vec::new());
    for (eqn_idx, eqn) in g.eqns().iter().enumerate() {
        for (pos, atom) in eqn.inputs.iter().enumerate() {
            if let Atom::Value(v) = atom {
                uses[*v].push((eqn_idx, pos));
            }
        }
    }

    let mut edit = g.edit();
    let mut inserted_at: HashMap<usize, Vec<Eqn>> = HashMap::new();
    let mut replaced_at: HashMap<usize, Eqn> = HashMap::new();
    let mut removed: HashSet<usize> = HashSet::new();
    let mut claimed_eqns: HashSet<usize> = HashSet::new();
    let mut reshape_cache: HashMap<(ValueId, Vec<usize>), ValueId> = HashMap::new();

    for (pro_idx, pro_eqn) in g.eqns().iter().enumerate() {
        let OpKind::FusedRow(pro) = &pro_eqn.op else {
            continue;
        };
        if !pro.side_outputs.is_empty() || pro.has_post_ops() || pro.narrowed_output().is_some() {
            continue;
        }
        let pro_out = g.aval(pro_eqn.out);
        if pro_out.dtype != DType::F32 || pro_out.shape.is_empty() {
            continue;
        }
        let k = *pro_out.shape.last().expect("non-empty shape");
        let Some(pro_numel) = pro_out
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
        else {
            continue;
        };
        if k == 0 || pro_numel != k || k > MAX_PROLOGUE_K {
            continue;
        }
        let n_reduces = pro
            .steps
            .iter()
            .filter(|s| matches!(s, RowStep::Reduce { .. }))
            .count();
        if n_reduces == 0 {
            continue;
        }
        let Some(input_bytes) = check_prologue_leaves(g, &views, pro_eqn, pro, backend, caps)
        else {
            continue;
        };
        let Some((consumers, dead_reshapes)) = collect_gemv_consumers(
            g,
            &uses,
            &pinned,
            &claimed_eqns,
            pro_eqn.out,
            k,
            backend,
            caps,
            limits,
        ) else {
            continue;
        };

        let summary = PrologueWorkSummary {
            k,
            input_bytes,
            n_reduces,
            n_pointwise: pro.steps.len().saturating_sub(n_reduces),
        };
        let plans: Vec<PrologueConsumerPlan> = consumers.iter().map(|c| c.plan.clone()).collect();
        if !prologue_fusion_wins(summary, &plans, backend, caps) {
            continue;
        }

        // Transactional staging: adapt inputs and verify every consumer's `infer` before committing.
        let values_before = edit.values().len();
        let cache_snapshot = reshape_cache.clone();
        let mut local_inserts = Vec::new();
        let mut local_rewrites = Vec::with_capacity(consumers.len());
        let mut all_ok = true;

        for consumer in &consumers {
            let Some((adapted_pro, adapted_ins)) = adapt_prologue_to_shape(
                g,
                &mut edit,
                pro,
                pro_eqn,
                &consumer.act_shape,
                &mut reshape_cache,
                &mut local_inserts,
            ) else {
                all_ok = false;
                break;
            };
            let Some(new_eqn) = rewrite_consumer(
                g,
                &edit,
                &g.eqns()[consumer.eqn_idx],
                adapted_pro,
                adapted_ins,
            ) else {
                all_ok = false;
                break;
            };
            local_rewrites.push((consumer.eqn_idx, new_eqn));
        }

        if !all_ok {
            edit.truncate_values(values_before);
            reshape_cache = cache_snapshot;
            continue;
        }

        removed.insert(pro_idx);
        removed.extend(dead_reshapes.iter().copied());
        claimed_eqns.insert(pro_idx);
        claimed_eqns.extend(dead_reshapes.iter().copied());
        if !local_inserts.is_empty() {
            inserted_at.insert(pro_idx, local_inserts);
        }
        for (idx, new_eqn) in local_rewrites {
            claimed_eqns.insert(idx);
            replaced_at.insert(idx, new_eqn);
        }
    }

    if removed.is_empty() {
        return Ok(g.clone());
    }

    let mut final_eqns = Vec::with_capacity(g.eqns().len());
    for (idx, eqn) in g.eqns().iter().enumerate() {
        if let Some(inserts) = inserted_at.remove(&idx) {
            final_eqns.extend(inserts);
        }
        if let Some(new_eqn) = replaced_at.remove(&idx) {
            final_eqns.push(new_eqn);
        } else if !removed.contains(&idx) {
            final_eqns.push(eqn.clone());
        }
    }
    edit.set_eqns(final_eqns);
    edit.commit()
}
