//! Unit-axis sum-reduce folding and equal-numel view shape alignment for [`super::fuse`] and
//! [`super::fuse_contraction_epilogues`].

use super::{
    Atom, DType, EditError, ElementwiseBinOp, ElementwiseUnOp, Eqn, FUSABLE_FLOAT_UNARY_OPS, Graph,
    HashMap, HashSet, OpKind, RedOp, Scalar, Storage, TensorType, ValueId, ValueMeta, ValueTable,
    broadcasts_to, collapse_reshape_chains, dce, epilogue_head, is_fusable, is_row_candidate,
    with_eqns,
};

pub(super) fn shape_numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn non_unit_dims_eq(a: &[usize], b: &[usize]) -> bool {
    a.iter()
        .copied()
        .filter(|&d| d != 1)
        .eq(b.iter().copied().filter(|&d| d != 1))
}

/// Target shape for an external F32 operand `ext` of shape `ext_shape` used by a trailing scalar
/// pointwise step at `cur_shape` after a `keepdim=false` last-axis reduction whose leading shape is
/// `reduce_lead` (`kd_shape == reduce_lead ++ [1]`).
///
/// Returns `None` if `ext` cannot be aligned with exact broadcast semantics, `Some(None)` if `ext`
/// already broadcasts identically into `kd_shape` without a `Reshape`, or `Some(Some(shape))` for
/// the equal-numel `Reshape` shape that aligns `ext` into `kd_shape` with `col_stride == 0`.
fn trailing_scalar_ext_shape(
    ext_shape: &[usize],
    cur_shape: &[usize],
    reduce_lead: &[usize],
    kd_shape: &[usize],
) -> Option<Option<Vec<usize>>> {
    if !broadcasts_to(ext_shape, cur_shape) {
        return None;
    }
    let ext_numel = shape_numel(ext_shape);
    if ext_numel == 0 {
        return None;
    }
    if ext_numel == 1 {
        return if ext_shape.len() <= kd_shape.len() {
            Some(None)
        } else {
            Some(Some(vec![1]))
        };
    }
    if cur_shape == reduce_lead {
        let mut target = ext_shape.to_vec();
        target.push(1);
        return Some(Some(target));
    }
    if ext_numel == shape_numel(cur_shape) {
        return if ext_shape == kd_shape {
            Some(None)
        } else {
            Some(Some(kd_shape.to_vec()))
        };
    }
    None
}

/// Canonicalize fusable last-axis F32 `Reduce { keepdim: false }` into
/// `Reshape(L, Reduce { keepdim: true })`, and hoist the trailing `Reshape` below any single-use
/// unpinned trailing scalar pointwise chain (including across single-use equal-numel `Reshape`
/// boundaries and absorbing external shape-`L` operands such as residual or shared-expert adds via
/// zero-dispatch `[.., 1]` reshapes), so `fuse` admits `mean_streams`, `router::by_slot`,
/// `group_eligible`, `hash_routes`, and MoE combine + residual add into `OpKind::FusedRow`.
/// Standalone `Reduce` equations with neither a fusable producer nor a fusable trailing scalar
/// consumer are left untouched.
pub(super) fn canonicalize_keepdim_false_reduces(g: &Graph) -> Result<Graph, EditError> {
    let n_vals = g.values().len();
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(n_vals, None);
    let mut readers: ValueTable<Vec<usize>> = ValueTable::filled(n_vals, Vec::new());
    let mut strided_views: HashSet<ValueId> = HashSet::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        let is_expanding_bcast = matches!(eqn.op, OpKind::Broadcast { .. })
            && matches!(eqn.inputs.as_slice(), [Atom::Value(src)]
                if shape_numel(&g.aval(*src).shape) != shape_numel(&g.aval(eqn.out).shape));
        if matches!(eqn.op, OpKind::Transpose { .. } | OpKind::Slice { .. }) || is_expanding_bcast {
            strided_views.insert(eqn.out);
        }
        for o in &eqn.inputs {
            if let Atom::Value(v) = o
                && readers[*v].last() != Some(&e)
            {
                readers[*v].push(e);
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let mut out = g.edit();
    let mut replacements: HashMap<usize, Vec<Eqn>> = HashMap::new();
    let mut claimed: HashSet<usize> = HashSet::new();

    for (idx, eqn) in g.eqns().iter().enumerate() {
        if claimed.contains(&idx) {
            continue;
        }
        let OpKind::Reduce {
            op,
            axis,
            keepdim: false,
        } = eqn.op
        else {
            continue;
        };
        let Some(Atom::Value(input)) = eqn.inputs.first().copied() else {
            continue;
        };
        let input_aval = g.aval(input);
        let reduce_out_aval = g.aval(eqn.out);
        if input_aval.dtype != DType::F32
            || reduce_out_aval.dtype != DType::F32
            || axis + 1 != input_aval.shape.len()
        {
            continue;
        }
        let has_producer = producer[input]
            .is_some_and(|pe| !pinned.contains(&input) && is_row_candidate(g, &g.eqns()[pe]));
        // Respect an explicit unpinned `Reshape` preserving the reduction's last axis directly over
        // an unpinned fusable pointwise producer: callers place that reshape alias as a barrier to
        // keep the reduction serial (`ReduceLast`, `Unfused`) rather than parallel (`FusedRow`,
        // `Reassociating`).
        let explicit_serial_barrier = !has_producer
            && producer[input].is_some_and(|pe| {
                !pinned.contains(&input)
                    && matches!(g.eqns()[pe].op, OpKind::Reshape { .. })
                    && matches!(g.eqns()[pe].inputs.as_slice(), [Atom::Value(src)]
                        if !pinned.contains(src)
                            && g.aval(*src).shape.last() == input_aval.shape.last()
                            && producer[*src].is_some_and(|spe| is_row_candidate(g, &g.eqns()[spe])))
            });
        if explicit_serial_barrier {
            continue;
        }
        let Ok(kd_aval) = OpKind::Reduce {
            op,
            axis,
            keepdim: true,
        }
        .infer(std::slice::from_ref(input_aval)) else {
            continue;
        };
        let reduce_lead = &reduce_out_aval.shape;
        let reduce_numel = shape_numel(reduce_lead);
        if reduce_numel == 0 {
            continue;
        }

        let committed_before = out.values().len();
        let reduce_kd_id = out.push_value(ValueMeta::new(kd_aval.clone(), Storage::Device, None));
        let reduce_kd_eqn = Eqn {
            op: OpKind::Reduce {
                op,
                axis,
                keepdim: true,
            },
            inputs: eqn.inputs.clone(),
            out: reduce_kd_id,
            layer: eqn.layer,
        };
        let mut chain_steps: Vec<(usize, Vec<Eqn>)> = vec![(idx, vec![reduce_kd_eqn])];
        let mut dropped_reshapes: Vec<usize> = Vec::new();
        let mut pending_reshapes: Vec<usize> = Vec::new();
        let mut absorbed_pointwise = 0usize;

        let mut cur_orig_out = eqn.out;
        let mut cur_shape = reduce_lead.clone();
        let mut cur_kd_id = reduce_kd_id;
        let mut last_committed_orig_out = eqn.out;
        let mut last_committed_kd_id = reduce_kd_id;
        let mut last_committed_layer = eqn.layer;

        let allow_ext_or_reshape = has_producer || reduce_numel > 1;
        while readers[cur_orig_out].len() == 1 && !pinned.contains(&cur_orig_out) {
            let c_idx = readers[cur_orig_out][0];
            if claimed.contains(&c_idx) {
                break;
            }
            let c_eqn = &g.eqns()[c_idx];
            if allow_ext_or_reshape
                && matches!(c_eqn.op, OpKind::Reshape { .. })
                && matches!(c_eqn.inputs.as_slice(), [Atom::Value(src)] if *src == cur_orig_out)
                && g.aval(c_eqn.out).dtype == DType::F32
                && shape_numel(&g.aval(c_eqn.out).shape) == reduce_numel
            {
                pending_reshapes.push(c_idx);
                cur_orig_out = c_eqn.out;
                cur_shape = g.aval(c_eqn.out).shape.clone();
                continue;
            }
            if !is_fusable(g, c_eqn)
                || matches!(c_eqn.op, OpKind::Select)
                || g.aval(c_eqn.out).dtype != DType::F32
                || g.aval(c_eqn.out).shape != cur_shape
            {
                break;
            }
            if !allow_ext_or_reshape
                && !c_eqn.inputs.iter().all(|op| {
                    matches!(op, Atom::Lit(_)) || matches!(op, Atom::Value(v) if *v == cur_orig_out)
                })
            {
                break;
            }

            let step_vals_before = out.values().len();
            let mut pre_reshapes: Vec<Eqn> = Vec::new();
            let mut ext_reshaped: HashMap<ValueId, ValueId> = HashMap::new();
            let mut new_inputs: Vec<Atom> = Vec::with_capacity(c_eqn.inputs.len());
            let mut op_types: Vec<TensorType> = Vec::with_capacity(c_eqn.inputs.len());
            let mut ok = true;

            for operand in &c_eqn.inputs {
                match operand {
                    Atom::Lit(s) => {
                        new_inputs.push(Atom::Lit(*s));
                        op_types.push(s.ty());
                    }
                    Atom::Value(v) if *v == cur_orig_out => {
                        new_inputs.push(Atom::Value(cur_kd_id));
                        op_types.push(kd_aval.clone());
                    }
                    Atom::Value(ext) => {
                        let ext_aval = g.aval(*ext);
                        if ext_aval.dtype != DType::F32 {
                            ok = false;
                            break;
                        }
                        if let Some(&cached) = ext_reshaped.get(ext) {
                            new_inputs.push(Atom::Value(cached));
                            op_types.push(out.values()[cached].aval.clone());
                            continue;
                        }
                        let Some(target_shape) = trailing_scalar_ext_shape(
                            &ext_aval.shape,
                            &cur_shape,
                            reduce_lead,
                            &kd_aval.shape,
                        ) else {
                            ok = false;
                            break;
                        };
                        match target_shape {
                            None => {
                                new_inputs.push(Atom::Value(*ext));
                                op_types.push(ext_aval.clone());
                            }
                            Some(shape) => {
                                if strided_views.contains(ext)
                                    && !non_unit_dims_eq(&ext_aval.shape, &shape)
                                {
                                    ok = false;
                                    break;
                                }
                                let r_op = OpKind::Reshape {
                                    shape: shape.clone(),
                                };
                                let expected = TensorType::new(shape, DType::F32);
                                if r_op.infer(std::slice::from_ref(ext_aval)).as_ref()
                                    != Ok(&expected)
                                {
                                    ok = false;
                                    break;
                                }
                                let r_id = out.push_value(ValueMeta::new(
                                    expected.clone(),
                                    Storage::Device,
                                    None,
                                ));
                                pre_reshapes.push(Eqn {
                                    op: r_op,
                                    inputs: vec![Atom::Value(*ext)],
                                    out: r_id,
                                    layer: c_eqn.layer,
                                });
                                ext_reshaped.insert(*ext, r_id);
                                new_inputs.push(Atom::Value(r_id));
                                op_types.push(expected);
                            }
                        }
                    }
                }
            }
            if !ok || c_eqn.op.infer(&op_types).as_ref() != Ok(&kd_aval) {
                out.truncate_values(step_vals_before);
                break;
            }
            let next_kd = out.push_value(ValueMeta::new(kd_aval.clone(), Storage::Device, None));
            pre_reshapes.push(Eqn {
                op: c_eqn.op.clone(),
                inputs: new_inputs,
                out: next_kd,
                layer: c_eqn.layer,
            });
            dropped_reshapes.append(&mut pending_reshapes);
            chain_steps.push((c_idx, pre_reshapes));
            absorbed_pointwise += 1;
            last_committed_orig_out = c_eqn.out;
            last_committed_kd_id = next_kd;
            last_committed_layer = c_eqn.layer;
            cur_orig_out = c_eqn.out;
            cur_kd_id = next_kd;
        }

        if !has_producer && absorbed_pointwise == 0 {
            out.truncate_values(committed_before);
            continue;
        }
        let target_aval = g.aval(last_committed_orig_out);
        let reshape_op = OpKind::Reshape {
            shape: target_aval.shape.clone(),
        };
        if reshape_op.infer(std::slice::from_ref(&kd_aval)).as_ref() != Ok(target_aval) {
            out.truncate_values(committed_before);
            continue;
        }
        claimed.insert(idx);
        for r_idx in dropped_reshapes {
            claimed.insert(r_idx);
            replacements.insert(r_idx, Vec::new());
        }
        let last_pos = chain_steps.len() - 1;
        for (pos, (e_idx, mut eqns)) in chain_steps.into_iter().enumerate() {
            claimed.insert(e_idx);
            if pos == last_pos {
                eqns.push(Eqn {
                    op: reshape_op.clone(),
                    inputs: vec![Atom::Value(last_committed_kd_id)],
                    out: last_committed_orig_out,
                    layer: last_committed_layer,
                });
            }
            replacements.insert(e_idx, eqns);
        }
    }

    if replacements.is_empty() {
        return Ok(g.clone());
    }
    out.set_eqns(
        g.eqns()
            .iter()
            .enumerate()
            .flat_map(|(e_idx, eqn)| {
                replacements
                    .get(&e_idx)
                    .cloned()
                    .unwrap_or_else(|| vec![eqn.clone()])
            })
            .collect(),
    );
    out.commit()
}

fn is_fusable_in_values(values: &ValueTable<ValueMeta>, eqn: &Eqn) -> bool {
    let dtype = values[eqn.out].aval.dtype;
    match &eqn.op {
        OpKind::Binary(_) => true,
        OpKind::Unary(u) if dtype == DType::I32 => *u == ElementwiseUnOp::Not,
        OpKind::Unary(u) => FUSABLE_FLOAT_UNARY_OPS.contains(u),
        OpKind::Select => true,
        _ => false,
    }
}

fn is_equal_numel_view_in_values(values: &ValueTable<ValueMeta>, eqn: &Eqn) -> Option<ValueId> {
    let [Atom::Value(src)] = eqn.inputs.as_slice() else {
        return None;
    };
    let in_ty = &values[*src].aval;
    let out_ty = &values[eqn.out].aval;
    if in_ty.dtype != out_ty.dtype || !matches!(in_ty.dtype, DType::F32 | DType::I32) {
        return None;
    }
    let numel = shape_numel(&in_ty.shape);
    if numel == 0 || numel != shape_numel(&out_ty.shape) {
        return None;
    }
    matches!(eqn.op, OpKind::Reshape { .. } | OpKind::Broadcast { .. }).then_some(*src)
}

fn is_equal_shape_pointwise_in_values(
    values: &ValueTable<ValueMeta>,
    eqn: &Eqn,
    f32_only: bool,
) -> bool {
    let out_ty = &values[eqn.out].aval;
    if f32_only {
        if out_ty.dtype != DType::F32 {
            return false;
        }
    } else if !matches!(out_ty.dtype, DType::F32 | DType::I32) {
        return false;
    }
    if !is_fusable_in_values(values, eqn) || shape_numel(&out_ty.shape) == 0 {
        return false;
    }
    let mut has_value = false;
    for operand in &eqn.inputs {
        if let Atom::Value(v) = operand {
            has_value = true;
            let v_ty = &values[*v].aval;
            if v_ty.shape != out_ty.shape || !matches!(v_ty.dtype, DType::F32 | DType::I32) {
                return false;
            }
            if f32_only && v_ty.dtype != DType::F32 {
                return false;
            }
        }
    }
    has_value
}

/// Elide unpinned identity `Reshape` equations whose source value is in `created_sources`: cleans
/// up round-trip reshapes (`pulled: S_1 -> S_2 -> S_1`) introduced by shape alignment after
/// [`collapse_reshape_chains`] without touching explicit user-traced identity `Reshape` boundaries.
fn elide_created_identity_reshapes(
    g: &Graph,
    created_sources: &HashSet<ValueId>,
) -> Result<Graph, EditError> {
    if created_sources.is_empty() {
        return Ok(g.clone());
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let mut alias_of: HashMap<ValueId, ValueId> = HashMap::new();
    let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    let mut changed = false;
    for eqn in g.eqns() {
        let mut rewritten = eqn.clone();
        for operand in &mut rewritten.inputs {
            if let Atom::Value(v) = operand
                && let Some(&root) = alias_of.get(v)
            {
                *v = root;
                changed = true;
            }
        }
        if !pinned.contains(&rewritten.out)
            && matches!(rewritten.op, OpKind::Reshape { .. })
            && let [Atom::Value(src)] = rewritten.inputs.as_slice()
            && created_sources.contains(src)
            && g.aval(*src) == g.aval(rewritten.out)
        {
            alias_of.insert(rewritten.out, *src);
            changed = true;
            continue;
        }
        eqns.push(rewritten);
    }
    if !changed {
        return Ok(g.clone());
    }
    dce(&with_eqns(g, eqns)?)
}

/// Fold connected unit-axis F32 `Reduce(RedOp::Sum)` equations (`input_shape[axis] == 1`) into
/// `Binary(Add, input, 0.0f32)` (plus a trailing `Reshape` when `!keepdim`). Runs inside [`fuse`]
/// under [`RowOutputs::Multiple`] (after validation witness admission), preserving IEEE-754
/// `0.0f32 + x` bit-identity for every `f32` bit pattern (`-0.0f32` canonicalization and `NaN`
/// propagation) while eliminating 1-element-per-row reduction launches in validation witnesses.
pub(super) fn fold_unit_axis_sum_reduces(g: &Graph) -> Result<Graph, EditError> {
    let n_vals = g.values().len();
    let mut has_producer = ValueTable::filled(n_vals, false);
    for eqn in g.eqns() {
        has_producer[eqn.out] = true;
    }

    let mut out = g.edit();
    let mut new_eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    let mut changed = false;
    let mut created_sources: HashSet<ValueId> = HashSet::new();

    for eqn in g.eqns() {
        let OpKind::Reduce {
            op: RedOp::Sum,
            axis,
            keepdim,
        } = eqn.op
        else {
            new_eqns.push(eqn.clone());
            continue;
        };
        let [Atom::Value(input)] = eqn.inputs.as_slice() else {
            new_eqns.push(eqn.clone());
            continue;
        };
        let in_aval = g.aval(*input);
        let out_aval = g.aval(eqn.out);
        if in_aval.dtype != DType::F32
            || out_aval.dtype != DType::F32
            || in_aval.shape.get(axis) != Some(&1)
            || !has_producer[*input]
        {
            new_eqns.push(eqn.clone());
            continue;
        }
        let add_op = OpKind::Binary(ElementwiseBinOp::Add);
        let zero_lit = Scalar::F32(0.0);
        if add_op.infer(&[in_aval.clone(), zero_lit.ty()]).as_ref() != Ok(in_aval) {
            new_eqns.push(eqn.clone());
            continue;
        }
        if keepdim {
            if in_aval != out_aval {
                new_eqns.push(eqn.clone());
                continue;
            }
            new_eqns.push(Eqn {
                op: add_op,
                inputs: vec![Atom::Value(*input), Atom::Lit(zero_lit)],
                out: eqn.out,
                layer: eqn.layer,
            });
            changed = true;
        } else {
            let reshape_op = OpKind::Reshape {
                shape: out_aval.shape.clone(),
            };
            if reshape_op.infer(std::slice::from_ref(in_aval)).as_ref() != Ok(out_aval) {
                new_eqns.push(eqn.clone());
                continue;
            }
            let sum_id = out.push_value(ValueMeta::new(in_aval.clone(), Storage::Device, None));
            created_sources.insert(sum_id);
            new_eqns.push(Eqn {
                op: add_op,
                inputs: vec![Atom::Value(*input), Atom::Lit(zero_lit)],
                out: sum_id,
                layer: eqn.layer,
            });
            new_eqns.push(Eqn {
                op: reshape_op,
                inputs: vec![Atom::Value(sum_id)],
                out: eqn.out,
                layer: eqn.layer,
            });
            changed = true;
        }
    }

    if !changed {
        return Ok(g.clone());
    }
    out.set_eqns(new_eqns);
    let committed = out.commit()?;
    elide_created_identity_reshapes(&collapse_reshape_chains(&committed)?, &created_sources)
}

#[derive(Clone, Copy)]
enum ComputeAnchor {
    Contraction {
        head_idx: usize,
        activation: Option<ValueId>,
    },
    /// Shape-anchored compute (`Reduce` or broadcasting pointwise, or pointwise reading one).
    Anchored,
    /// Movable equal-shape pointwise op.
    Movable,
}

impl ComputeAnchor {
    fn fuse_priority(self, dtype: DType) -> u8 {
        match self {
            Self::Anchored => 2,
            Self::Movable if dtype == DType::I32 => 1,
            Self::Movable | Self::Contraction { .. } => 0,
        }
    }
}

/// Pull equal-shape pointwise equations backward across unpinned equal-numel `Reshape` / unit
/// `Broadcast` boundaries toward upstream fusable producers (`ContractionHead` when
/// `epilogue_heads_only` is `Some`, or `Reduce` / pointwise producers inside [`fuse`]).
pub(super) fn pull_pointwise_across_equal_numel_views(
    g: &Graph,
    epilogue_heads_only: Option<&dyn Fn(&Eqn) -> bool>,
) -> Result<Graph, EditError> {
    let mut orig_uses: HashMap<ValueId, usize> = HashMap::new();
    for eqn in g.eqns() {
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                *orig_uses.entry(*v).or_insert(0) += 1;
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let f32_only = epilogue_heads_only.is_some();

    // Precompute which F32 values feed a last-axis `Reduce` at their own shape without crossing a
    // movement boundary, so backward pull never detaches a pre-reduction feed (like `sq = h * h`)
    // from its own downstream `Reduce`.
    let mut feeds_same_shape_reduce: HashSet<ValueId> = HashSet::new();
    if !f32_only {
        for eqn in g.eqns().iter().rev() {
            let out_ty = g.aval(eqn.out);
            if out_ty.dtype != DType::F32 {
                continue;
            }
            if let OpKind::Reduce { axis, .. } = eqn.op
                && let Some(Atom::Value(v)) = eqn.inputs.first()
                && g.aval(*v).dtype == DType::F32
                && axis + 1 == g.aval(*v).shape.len()
            {
                feeds_same_shape_reduce.insert(*v);
            } else if feeds_same_shape_reduce.contains(&eqn.out) && is_fusable(g, eqn) {
                for operand in &eqn.inputs {
                    if let Atom::Value(v) = operand
                        && g.aval(*v).dtype == DType::F32
                        && g.aval(*v).shape == out_ty.shape
                    {
                        feeds_same_shape_reduce.insert(*v);
                    }
                }
            }
        }
    }

    let mut activation_head_counts: HashMap<ValueId, usize> = HashMap::new();
    if f32_only {
        for eqn in g.eqns() {
            if epilogue_head(g, eqn).is_some()
                && let Some(Atom::Value(act)) = eqn.inputs.first()
            {
                *activation_head_counts.entry(*act).or_insert(0) += 1;
            }
        }
    }

    let mut out = g.edit();
    let mut new_eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    let mut view_src: HashMap<ValueId, ValueId> = HashMap::new();
    let mut anchor_of: HashMap<ValueId, ComputeAnchor> = HashMap::new();
    let mut strided_views: HashSet<ValueId> = HashSet::new();
    let mut reshaped_cache: HashMap<(ValueId, Vec<usize>), ValueId> = HashMap::new();
    let mut created_sources: HashSet<ValueId> = HashSet::new();
    let mut changed = false;

    for (eqn_idx, eqn) in g.eqns().iter().enumerate() {
        if !pinned.contains(&eqn.out) {
            let is_expanding_bcast = matches!(eqn.op, OpKind::Broadcast { .. })
                && is_equal_numel_view_in_values(out.values(), eqn).is_none();
            if matches!(eqn.op, OpKind::Transpose { .. } | OpKind::Slice { .. })
                || is_expanding_bcast
            {
                strided_views.insert(eqn.out);
            }
            if let Some(src) = is_equal_numel_view_in_values(out.values(), eqn) {
                let root = view_src.get(&src).copied().unwrap_or(src);
                if !pinned.contains(&root) {
                    view_src.insert(eqn.out, root);
                }
                new_eqns.push(eqn.clone());
                continue;
            }
        }

        if !is_equal_shape_pointwise_in_values(out.values(), eqn, f32_only) {
            if epilogue_heads_only.is_some() {
                if epilogue_head(g, eqn).is_some() {
                    let activation = match eqn.inputs.first() {
                        Some(Atom::Value(v)) => Some(*v),
                        _ => None,
                    };
                    anchor_of.insert(
                        eqn.out,
                        ComputeAnchor::Contraction {
                            head_idx: eqn_idx,
                            activation,
                        },
                    );
                }
            } else if let OpKind::Reduce {
                axis,
                keepdim: true,
                ..
            } = eqn.op
                && out.values()[eqn.out].aval.dtype == DType::F32
                && let Some(Atom::Value(red_in)) = eqn.inputs.first()
                && axis + 1 == out.values()[*red_in].aval.shape.len()
            {
                anchor_of.insert(eqn.out, ComputeAnchor::Anchored);
            } else if is_fusable_in_values(out.values(), eqn)
                && matches!(out.values()[eqn.out].aval.dtype, DType::F32 | DType::I32)
            {
                anchor_of.insert(eqn.out, ComputeAnchor::Anchored);
            }
            new_eqns.push(eqn.clone());
            continue;
        }

        let orig_out_aval = out.values()[eqn.out].aval.clone();
        let s_c = orig_out_aval.shape.clone();

        let target_pull: Option<(Vec<usize>, ComputeAnchor)> = match epilogue_heads_only {
            Some(admits_head) => {
                let mut found = None;
                for operand in &eqn.inputs {
                    let Atom::Value(v) = operand else {
                        continue;
                    };
                    if orig_uses.get(v).copied().unwrap_or(0) != 1 {
                        continue;
                    };
                    let Some(&root) = view_src.get(v) else {
                        continue;
                    };
                    if orig_uses.get(&root).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    let s_p = out.values()[root].aval.shape.clone();
                    if s_p == s_c {
                        continue;
                    }
                    let Some(
                        anchor @ ComputeAnchor::Contraction {
                            head_idx,
                            activation,
                        },
                    ) = anchor_of.get(&root).copied()
                    else {
                        continue;
                    };
                    let has_sibling_head = activation.is_some_and(|act| {
                        activation_head_counts.get(&act).copied().unwrap_or(0) > 1
                    });
                    if !has_sibling_head && admits_head(&g.eqns()[head_idx]) {
                        found = Some((s_p, anchor));
                        break;
                    }
                }
                found
            }
            None => {
                if orig_out_aval.dtype == DType::F32 && feeds_same_shape_reduce.contains(&eqn.out) {
                    None
                } else {
                    let mut max_direct_prio = 0u8;
                    let mut best_view: Option<(u8, Vec<usize>, ComputeAnchor)> = None;
                    for operand in &eqn.inputs {
                        let Atom::Value(v) = operand else {
                            continue;
                        };
                        if let Some(&root) = view_src.get(v) {
                            let single_use_ok = orig_out_aval.dtype == DType::I32
                                || orig_uses.get(v).copied().unwrap_or(0) == 1;
                            let s_p = out.values()[root].aval.shape.clone();
                            let shape_ok = orig_out_aval.dtype == DType::I32
                                || s_p.last().copied().unwrap_or(0) > 1
                                || shape_numel(&s_p) == 1;
                            if single_use_ok
                                && shape_ok
                                && s_p != s_c
                                && let Some(&anchor) = anchor_of.get(&root)
                            {
                                let prio = anchor.fuse_priority(orig_out_aval.dtype);
                                if prio > 0 && best_view.as_ref().is_none_or(|(b, _, _)| prio > *b)
                                {
                                    best_view = Some((prio, s_p, anchor));
                                }
                            }
                        } else if !pinned.contains(v)
                            && orig_uses.get(v).copied().unwrap_or(0) == 1
                            && let Some(&anchor) = anchor_of.get(v)
                        {
                            max_direct_prio =
                                max_direct_prio.max(anchor.fuse_priority(orig_out_aval.dtype));
                        }
                    }
                    match best_view {
                        Some((prio, s_p, anchor)) if prio > max_direct_prio => Some((s_p, anchor)),
                        _ => None,
                    }
                }
            }
        };

        let Some((s_p, winning_anchor)) = target_pull else {
            if epilogue_heads_only.is_some() {
                let mut direct_contraction = None;
                for operand in &eqn.inputs {
                    let Atom::Value(v) = operand else {
                        continue;
                    };
                    if orig_uses.get(v).copied().unwrap_or(0) == 1
                        && !pinned.contains(v)
                        && let Some(anchor @ ComputeAnchor::Contraction { .. }) =
                            anchor_of.get(v).copied()
                    {
                        direct_contraction = Some(anchor);
                        break;
                    }
                }
                if let Some(anchor) = direct_contraction {
                    anchor_of.insert(eqn.out, anchor);
                }
            } else {
                let anchored = eqn.inputs.iter().any(|op| match op {
                    Atom::Value(v) if !view_src.contains_key(v) => {
                        strided_views.contains(v)
                            || matches!(anchor_of.get(v), Some(ComputeAnchor::Anchored))
                    }
                    _ => false,
                });
                anchor_of.insert(
                    eqn.out,
                    if anchored {
                        ComputeAnchor::Anchored
                    } else {
                        ComputeAnchor::Movable
                    },
                );
            }
            new_eqns.push(eqn.clone());
            continue;
        };

        let committed_vals = out.values().len();
        let mut pre_reshapes: Vec<(Eqn, (ValueId, Vec<usize>), ValueId)> = Vec::new();
        let mut pulled_inputs: Vec<Atom> = Vec::with_capacity(eqn.inputs.len());
        let mut pulled_in_types: Vec<TensorType> = Vec::with_capacity(eqn.inputs.len());
        let mut ok = true;

        for operand in &eqn.inputs {
            match operand {
                Atom::Lit(s) => {
                    pulled_inputs.push(Atom::Lit(*s));
                    pulled_in_types.push(s.ty());
                }
                Atom::Value(v) => {
                    let base = view_src.get(v).copied().unwrap_or(*v);
                    let base_aval = out.values()[base].aval.clone();
                    if base_aval.shape == s_p {
                        pulled_inputs.push(Atom::Value(base));
                        pulled_in_types.push(base_aval);
                    } else if let Some(&cached) = reshaped_cache.get(&(base, s_p.clone())) {
                        let cached_aval = out.values()[cached].aval.clone();
                        pulled_inputs.push(Atom::Value(cached));
                        pulled_in_types.push(cached_aval);
                    } else if let Some(pending_id) = pre_reshapes
                        .iter()
                        .find_map(|(_, key, id)| (*key == (base, s_p.clone())).then_some(*id))
                    {
                        let pending_aval = out.values()[pending_id].aval.clone();
                        pulled_inputs.push(Atom::Value(pending_id));
                        pulled_in_types.push(pending_aval);
                    } else {
                        let r_op = OpKind::Reshape { shape: s_p.clone() };
                        let expected_in = TensorType::new(s_p.clone(), base_aval.dtype);
                        if strided_views.contains(&base)
                            || r_op.infer(std::slice::from_ref(&base_aval)).as_ref()
                                != Ok(&expected_in)
                        {
                            ok = false;
                            break;
                        }
                        let r_id = out.push_value(ValueMeta::new(
                            expected_in.clone(),
                            Storage::Device,
                            None,
                        ));
                        pre_reshapes.push((
                            Eqn {
                                op: r_op,
                                inputs: vec![Atom::Value(base)],
                                out: r_id,
                                layer: eqn.layer,
                            },
                            (base, s_p.clone()),
                            r_id,
                        ));
                        pulled_inputs.push(Atom::Value(r_id));
                        pulled_in_types.push(expected_in);
                    }
                }
            }
        }

        let pulled_aval = TensorType::new(s_p.clone(), orig_out_aval.dtype);
        let back_reshape_op = OpKind::Reshape { shape: s_c.clone() };
        if !ok
            || eqn.op.infer(&pulled_in_types).as_ref() != Ok(&pulled_aval)
            || back_reshape_op
                .infer(std::slice::from_ref(&pulled_aval))
                .as_ref()
                != Ok(&orig_out_aval)
        {
            out.truncate_values(committed_vals);
            if epilogue_heads_only.is_none() {
                let anchored = eqn.inputs.iter().any(|op| match op {
                    Atom::Value(v) if !view_src.contains_key(v) => {
                        strided_views.contains(v)
                            || matches!(anchor_of.get(v), Some(ComputeAnchor::Anchored))
                    }
                    _ => false,
                });
                anchor_of.insert(
                    eqn.out,
                    if anchored {
                        ComputeAnchor::Anchored
                    } else {
                        ComputeAnchor::Movable
                    },
                );
            }
            new_eqns.push(eqn.clone());
            continue;
        }

        for (r_eqn, key, r_id) in pre_reshapes {
            reshaped_cache.insert(key, r_id);
            new_eqns.push(r_eqn);
        }
        let pulled_id = out.push_value(ValueMeta::new(pulled_aval, Storage::Device, None));
        created_sources.insert(pulled_id);
        new_eqns.push(Eqn {
            op: eqn.op.clone(),
            inputs: pulled_inputs,
            out: pulled_id,
            layer: eqn.layer,
        });
        anchor_of.insert(pulled_id, winning_anchor);
        new_eqns.push(Eqn {
            op: back_reshape_op,
            inputs: vec![Atom::Value(pulled_id)],
            out: eqn.out,
            layer: eqn.layer,
        });
        if !pinned.contains(&eqn.out) {
            view_src.insert(eqn.out, pulled_id);
            if let Some(&u) = orig_uses.get(&eqn.out) {
                orig_uses.insert(pulled_id, u);
            }
            reshaped_cache.insert((pulled_id, s_c), eqn.out);
        }
        changed = true;
    }

    if !changed {
        return Ok(g.clone());
    }
    out.set_eqns(new_eqns);
    let committed = out.commit()?;
    elide_created_identity_reshapes(&collapse_reshape_chains(&committed)?, &created_sources)
}

/// Push closed unanchored equal-shape pointwise trees forward across a single-use equal-numel
/// `Reshape` / unit `Broadcast` (`S_p -> S_c`) into a downstream fusable pointwise or `Reduce`
/// consumer at `S_c`.
fn push_pointwise_across_equal_numel_views(g: &Graph) -> Result<Graph, EditError> {
    let n_vals = g.values().len();
    let n_eqns = g.eqns().len();
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(n_vals, None);
    let mut consumers: ValueTable<Vec<usize>> = ValueTable::filled(n_vals, Vec::new());
    for (idx, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(idx);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                consumers[*v].push(idx);
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let mut claimed: HashSet<usize> = HashSet::new();
    let mut out = g.edit();
    let mut replacements: HashMap<usize, Vec<Eqn>> = HashMap::new();
    let mut dropped: HashSet<usize> = HashSet::new();
    let mut created_sources: HashSet<ValueId> = HashSet::new();

    for view_idx in 0..n_eqns {
        if claimed.contains(&view_idx) {
            continue;
        }
        let view_eqn = &g.eqns()[view_idx];
        let v_view = view_eqn.out;
        if pinned.contains(&v_view) {
            continue;
        }
        let Some(tree_exit) = is_equal_numel_view_in_values(g.values(), view_eqn) else {
            continue;
        };
        if pinned.contains(&tree_exit) || consumers[tree_exit].as_slice() != [view_idx] {
            continue;
        }
        let s_p = &g.aval(tree_exit).shape;
        let s_c = &g.aval(v_view).shape;
        if s_p == s_c {
            continue;
        }
        let tree_dtype = g.aval(tree_exit).dtype;
        let feeds_fusable = consumers[v_view].iter().any(|&r| {
            let r_eqn = &g.eqns()[r];
            is_fusable(g, r_eqn)
                || (tree_dtype == DType::F32
                    && s_p.last() == Some(&1)
                    && s_c.last().copied().unwrap_or(0) > 1
                    && g.aval(r_eqn.out).dtype == DType::F32
                    && matches!(r_eqn.op, OpKind::Reduce { axis, .. } if axis + 1 == s_c.len()))
        });
        if !feeds_fusable {
            continue;
        }
        let Some(exit_idx) = producer[tree_exit] else {
            continue;
        };
        if claimed.contains(&exit_idx)
            || !is_equal_shape_pointwise_in_values(g.values(), &g.eqns()[exit_idx], false)
            || g.aval(g.eqns()[exit_idx].out).dtype != tree_dtype
        {
            continue;
        }

        let mut member_set: HashSet<usize> = HashSet::from([exit_idx]);
        let mut stack = vec![exit_idx];
        while let Some(cur) = stack.pop() {
            for operand in &g.eqns()[cur].inputs {
                let Atom::Value(v) = operand else {
                    continue;
                };
                if pinned.contains(v) || g.aval(*v).dtype != tree_dtype || &g.aval(*v).shape != s_p
                {
                    continue;
                }
                let Some(p_idx) = producer[*v] else {
                    continue;
                };
                if claimed.contains(&p_idx)
                    || member_set.contains(&p_idx)
                    || !is_equal_shape_pointwise_in_values(g.values(), &g.eqns()[p_idx], false)
                {
                    continue;
                }
                member_set.insert(p_idx);
                stack.push(p_idx);
            }
        }
        // Prune any ancestor whose output escapes outside `member_set`, keeping a closed sub-DAG
        // rooted at `exit_idx`.
        loop {
            let escaping: Vec<usize> = member_set
                .iter()
                .copied()
                .filter(|&m| {
                    m != exit_idx
                        && consumers[g.eqns()[m].out]
                            .iter()
                            .any(|c| !member_set.contains(c))
                })
                .collect();
            if escaping.is_empty() {
                break;
            }
            for m in escaping {
                member_set.remove(&m);
            }
        }

        // Do not push away from an unpinned fusable, Reduce, or strided-view producer anchored at `s_p`.
        let anchored_at_sp = member_set.iter().any(|&m| {
            g.eqns()[m].inputs.iter().any(|operand| {
                let Atom::Value(v) = operand else {
                    return false;
                };
                if pinned.contains(v) {
                    return false;
                }
                let Some(p_idx) = producer[*v] else {
                    return false;
                };
                if member_set.contains(&p_idx) {
                    return false;
                }
                let p_eqn = &g.eqns()[p_idx];
                let is_strided_view =
                    matches!(p_eqn.op, OpKind::Transpose { .. } | OpKind::Slice { .. })
                        || (matches!(p_eqn.op, OpKind::Broadcast { .. })
                            && is_equal_numel_view_in_values(g.values(), p_eqn).is_none());
                is_strided_view
                    || (&g.aval(*v).shape == s_p
                        && (is_fusable(g, p_eqn) || matches!(p_eqn.op, OpKind::Reduce { .. })))
            })
        });
        if anchored_at_sp {
            continue;
        }

        let mut members: Vec<usize> = member_set.iter().copied().collect();
        members.sort_unstable();

        let committed_vals = out.values().len();
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        let mut per_member: Vec<(usize, Vec<Eqn>)> = Vec::with_capacity(members.len());
        let mut ok = true;

        for &m_idx in &members {
            let m_eqn = &g.eqns()[m_idx];
            let mut m_emitted: Vec<Eqn> = Vec::new();
            let mut new_inputs: Vec<Atom> = Vec::with_capacity(m_eqn.inputs.len());
            let mut new_in_types: Vec<TensorType> = Vec::with_capacity(m_eqn.inputs.len());

            for operand in &m_eqn.inputs {
                match operand {
                    Atom::Lit(s) => {
                        new_inputs.push(Atom::Lit(*s));
                        new_in_types.push(s.ty());
                    }
                    Atom::Value(v) => {
                        if let Some(&mapped) = val_map.get(v) {
                            let mapped_aval = out.values()[mapped].aval.clone();
                            new_inputs.push(Atom::Value(mapped));
                            new_in_types.push(mapped_aval);
                        } else {
                            let v_aval = g.aval(*v);
                            let r_op = OpKind::Reshape { shape: s_c.clone() };
                            let expected = TensorType::new(s_c.clone(), v_aval.dtype);
                            if r_op.infer(std::slice::from_ref(v_aval)).as_ref() != Ok(&expected) {
                                ok = false;
                                break;
                            }
                            let r_id = out.push_value(ValueMeta::new(
                                expected.clone(),
                                Storage::Device,
                                None,
                            ));
                            m_emitted.push(Eqn {
                                op: r_op,
                                inputs: vec![Atom::Value(*v)],
                                out: r_id,
                                layer: m_eqn.layer,
                            });
                            val_map.insert(*v, r_id);
                            new_inputs.push(Atom::Value(r_id));
                            new_in_types.push(expected);
                        }
                    }
                }
            }
            if !ok {
                break;
            }
            let expected_out = TensorType::new(s_c.clone(), g.aval(m_eqn.out).dtype);
            if m_eqn.op.infer(&new_in_types).as_ref() != Ok(&expected_out) {
                ok = false;
                break;
            }
            let new_out = if m_idx == exit_idx {
                if &expected_out != g.aval(v_view) {
                    ok = false;
                    break;
                }
                created_sources.insert(v_view);
                v_view
            } else {
                let fresh = out.push_value(ValueMeta::new(expected_out, Storage::Device, None));
                val_map.insert(m_eqn.out, fresh);
                fresh
            };
            m_emitted.push(Eqn {
                op: m_eqn.op.clone(),
                inputs: new_inputs,
                out: new_out,
                layer: m_eqn.layer,
            });
            per_member.push((m_idx, m_emitted));
        }

        if !ok {
            out.truncate_values(committed_vals);
            continue;
        }
        claimed.extend(member_set);
        claimed.insert(view_idx);
        dropped.insert(view_idx);
        for (m_idx, eqns_for_m) in per_member {
            replacements.insert(m_idx, eqns_for_m);
        }
    }

    if replacements.is_empty() {
        return Ok(g.clone());
    }
    let new_eqns: Vec<Eqn> = g
        .eqns()
        .iter()
        .enumerate()
        .filter(|(idx, _)| !dropped.contains(idx))
        .flat_map(|(idx, eqn)| {
            replacements
                .remove(&idx)
                .unwrap_or_else(|| vec![eqn.clone()])
        })
        .collect();
    out.set_eqns(new_eqns);
    let committed = out.commit()?;
    elide_created_identity_reshapes(&collapse_reshape_chains(&committed)?, &created_sources)
}

pub(super) fn align_equal_numel_pointwise_shapes(g: &Graph) -> Result<Graph, EditError> {
    let pulled = pull_pointwise_across_equal_numel_views(g, None)?;
    let pushed_once = push_pointwise_across_equal_numel_views(&pulled)?;
    push_pointwise_across_equal_numel_views(&pushed_once)
}
