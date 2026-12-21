use poot_graph_ir::{FusedOp, FusedOperand, FusedStep, LocalId, TensorType, ValueMeta};

use super::fuse::{is_i32_pointwise, lone_pointwise_region};
use super::{
    Atom, DType, EditError, Eqn, FusedRegion, Graph, HashMap, HashSet, OpKind, RowRegion, RowStep,
    Storage, ValueId, with_eqns,
};
use poot_graph_ir::GraphEdit;
use poot_graph_ir::ValueTable;

/// Fold the widening `Cast` of a narrow weight into the fused region that reads it.
///
/// A norm scale or a bias is stored BF16 and read as F32 by the arithmetic around it, so the traced graph
/// widens it with a `Cast` to F32 before the [`OpKind::FusedRow`] or [`OpKind::ContractionEpilogue`] that
/// uses it. Left alone, that cast is a dispatch per weight per token that materializes an f32 copy of a
/// weight the checkpoint stores in two bytes. This pass makes the cast a [`FusedOp::Cast`] step of the
/// region instead: the region reads the BF16 const through its packed lane and widens it in registers, so
/// the stored weight is the only copy and the dispatch is gone. Widening is exact, so the region computes
/// what it computed over the cast value.
///
/// Folds a cast only when nothing else could read it: the cast's result has the region as its one
/// reader and is not pinned, and the BF16 const it widens has the cast as its one reader, so the const's
/// every reader is a packed reader ([`crate::bf16_const_feeds_only_packed_readers`]). Pointwise
/// [`OpKind::Fused`] regions are left as they are: their kernels read every leaf as f32.
pub(crate) fn fuse_widening_casts(g: &Graph) -> Result<Graph, EditError> {
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut uses: ValueTable<usize> = ValueTable::filled(g.values().len(), 0);
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                uses[*v] += 1;
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    // The narrow const a single-use widening `Cast` produces `value` from, and the cast's equation.
    let widened_const = |value: ValueId| -> Option<(usize, ValueId)> {
        let cast = producer[value]?;
        let eqn = &g.eqns()[cast];
        let [Atom::Value(source)] = eqn.inputs.as_slice() else {
            return None;
        };
        let foldable = matches!(eqn.op, OpKind::Cast { to: DType::F32 })
            && uses[value] == 1
            && !pinned.contains(&value)
            && g.meta(*source).storage == Storage::Const
            && g.aval(*source).dtype == DType::BF16
            && uses[*source] == 1
            && !pinned.contains(source);
        foldable.then_some((cast, *source))
    };

    let mut folded: HashMap<usize, Eqn> = HashMap::new();
    let mut dropped: HashSet<usize> = HashSet::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        let mut rewritten = eqn.clone();
        let mut changed = false;
        for position in 0..eqn.inputs.len() {
            let Atom::Value(value) = eqn.inputs[position] else {
                continue;
            };
            // The region's local that operand `position` is: a row region's inputs are its operands, an
            // epilogue's local `n >= 1` is the operand after the head's two, and its local 0 is the head.
            let target_region = match &eqn.op {
                OpKind::FusedRow(_) => Some((0usize, LocalId::new(position))),
                OpKind::ContractionEpilogue { head, .. } if position >= head.operands() => {
                    Some((0usize, LocalId::new(position - head.operands() + 1)))
                }
                OpKind::SiblingContraction { kind, output, .. } => output
                    .extra_input_at(kind.head_operands(output.siblings()), position)
                    .map(|(region_idx, _, local)| (region_idx, local)),
                _ => None,
            };
            let Some((region_idx, local)) = target_region else {
                continue;
            };
            let Some((cast, source)) = widened_const(value) else {
                continue;
            };
            match &mut rewritten.op {
                OpKind::FusedRow(region) => widen_row_input(region, local, DType::F32),
                OpKind::ContractionEpilogue { region, .. } => {
                    widen_region_input(region, local, DType::F32);
                }
                OpKind::SiblingContraction { output, .. } => {
                    let Some(region) = output.region_mut(region_idx) else {
                        continue;
                    };
                    widen_region_input(region, local, DType::F32);
                }
                _ => unreachable!("only region ops reach the rewrite"),
            }
            rewritten.inputs[position] = Atom::Value(source);
            dropped.insert(cast);
            changed = true;
        }
        if changed {
            folded.insert(e, rewritten);
        }
    }
    if folded.is_empty() {
        return Ok(g.clone());
    }
    let eqns = g
        .eqns()
        .iter()
        .enumerate()
        .filter(|(e, _)| !dropped.contains(e))
        .map(|(e, eqn)| folded.remove(&e).unwrap_or_else(|| eqn.clone()))
        .collect();
    with_eqns(g, eqns)
}

/// Renumber a region's locals after [`FusedStep`] `Cast` of input `input` is inserted as the first step: the
/// cast result takes local `n_inputs`, every step result shifts up by one, and every read of `input` moves to
/// the cast result.
fn widened_local(local: LocalId, input: LocalId, n_inputs: usize) -> LocalId {
    if local == input {
        LocalId::new(n_inputs)
    } else if local.index() >= n_inputs {
        LocalId::new(local.index() + 1)
    } else {
        local
    }
}

fn widened_operand(operand: &FusedOperand, input: LocalId, n_inputs: usize) -> FusedOperand {
    match operand {
        FusedOperand::Local(local) => FusedOperand::Local(widened_local(*local, input, n_inputs)),
        other => *other,
    }
}

/// The widening step itself: a `Cast` to `to` of region input `input`.
fn widening_step(input: LocalId, to: DType) -> FusedStep {
    FusedStep {
        op: FusedOp::Cast { to },
        inputs: vec![FusedOperand::Local(input)],
    }
}

/// Insert a `Cast` of input `input` to `to` as `region`'s first step, and read its result wherever the region
/// read the input.
fn widen_region_input(region: &mut FusedRegion, input: LocalId, to: DType) {
    let n = region.n_inputs;
    for step in &mut region.steps {
        for operand in &mut step.inputs {
            *operand = widened_operand(operand, input, n);
        }
    }
    region.steps.insert(0, widening_step(input, to));
    region.output = widened_local(region.output, input, n);
    for lane in &mut region.pack {
        *lane = widened_local(*lane, input, n);
    }
}

/// [`widen_region_input`] for a row region.
fn widen_row_input(region: &mut RowRegion, input: LocalId, to: DType) {
    let n = region.n_inputs;
    for step in &mut region.steps {
        match step {
            RowStep::Pointwise { inputs, .. } => {
                for operand in inputs {
                    *operand = widened_operand(operand, input, n);
                }
            }
            RowStep::Reduce { input: reduced, .. } => {
                *reduced = widened_operand(reduced, input, n);
            }
            RowStep::Reshape { input: src, .. } => {
                *src = widened_local(*src, input, n);
            }
            RowStep::Rope {
                input: src,
                cos,
                sin,
                ..
            } => {
                *src = widened_local(*src, input, n);
                *cos = widened_local(*cos, input, n);
                *sin = widened_local(*sin, input, n);
            }
            RowStep::WriteSlice {
                base,
                update,
                index,
                ..
            } => {
                *base = widened_local(*base, input, n);
                *update = widened_local(*update, input, n);
                *index = widened_operand(index, input, n);
            }
            RowStep::ScatterRows { base, src, slots } => {
                *base = widened_local(*base, input, n);
                *src = widened_local(*src, input, n);
                *slots = widened_local(*slots, input, n);
            }
        }
    }
    region.steps.insert(
        0,
        RowStep::Pointwise {
            op: FusedOp::Cast { to },
            inputs: vec![FusedOperand::Local(input)],
        },
    );
    region.output = widened_local(region.output, input, n);
    for side in &mut region.side_outputs {
        *side = widened_local(*side, input, n);
    }
}

/// Fold the `Cast` of an I32 value to F32 into the pointwise kernel that reads it or the one that writes it.
///
/// A position, a witness flag or a one-hot is an exact I32 word that float arithmetic reads as a number, so
/// the traced graph casts it. Left alone the cast is a dispatch (`I32ToF32`) and a stored f32 copy of a word
/// that is already in memory. Two folds remove it:
///
/// * The **producer** is an exact-I32 pointwise equation (a [`OpKind::Fused`] region or a lone `GeU`, `Sub`,
///   `Select`, ...) whose only reader is the cast. The cast becomes the region's last step
///   ([`FusedOp::Cast`]), so the I32 kernel writes the f32 result itself.
/// * The **consumers** are float pointwise equations ([`OpKind::Fused`] regions or lone pointwise steps),
///   directly or through `Reshape`/`Broadcast` views, which cost no dispatch and carry any dtype. The views
///   become I32 and each consumer region casts the input as its first step, reading the I32 word and
///   converting in a register. A consumer that is not a float pointwise equation (a contraction, a row
///   region, a movement) keeps the cast: no fold is half-applied.
///
/// The conversion is the standalone cast kernel's own (`Cast` to f32 rounds to nearest), so every consumer
/// computes what it computed over the stored value. A producer fold needs the cast to be the producer's one
/// reader and the producer's output unpinned; the cast's own result may be pinned (it reuses the region's
/// output). A consumer fold needs the cast's result and each view's unpinned.
pub(crate) fn fuse_index_casts(g: &Graph) -> Result<Graph, EditError> {
    let mut folded = g.edit();
    while let Some(next) = fold_one_index_cast(&folded) {
        folded = next;
    }
    folded.commit()
}

/// The graph with the first foldable I32-to-F32 cast folded, or `None` when none is.
fn fold_one_index_cast(g: &Graph) -> Option<GraphEdit> {
    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut readers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(e);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                readers[*v].push(e);
            }
        }
    }
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    g.eqns().iter().enumerate().find_map(|(cast, eqn)| {
        let (OpKind::Cast { to: DType::F32 }, [Atom::Value(source)]) =
            (&eqn.op, eqn.inputs.as_slice())
        else {
            return None;
        };
        if g.aval(*source).dtype != DType::I32 {
            return None;
        }
        fold_into_producer(g, cast, &producer, &readers, &pinned)
            .or_else(|| fold_into_consumers(g, cast, &readers, &pinned))
    })
}

/// The cast `cast` as the last step of its producer (directly or across single-use unpinned
/// `Reshape` boundaries, since `Reshape` commutes with `Cast`), which then writes the cast's value.
/// When the value's one reader (directly or across single-use unpinned `Reshape`s) is a float
/// pointwise equation, the region joins it: one kernel computes the exact words, converts them and
/// runs the arithmetic that reads them.
fn fold_into_producer(
    g: &Graph,
    cast: usize,
    producer: &ValueTable<Option<usize>>,
    readers: &ValueTable<Vec<usize>>,
    pinned: &HashSet<ValueId>,
) -> Option<GraphEdit> {
    let Atom::Value(source) = g.eqns()[cast].inputs[0] else {
        return None;
    };
    let mut pre_reshapes: Vec<usize> = Vec::new();
    let mut cur = source;
    let p = loop {
        if readers[cur].len() != 1 || pinned.contains(&cur) {
            return None;
        }
        let prod = producer[cur]?;
        let prod_eqn = &g.eqns()[prod];
        if matches!(prod_eqn.op, OpKind::Reshape { .. })
            && let [Atom::Value(prev)] = prod_eqn.inputs.as_slice()
            && g.aval(*prev).dtype == DType::I32
        {
            pre_reshapes.push(prod);
            cur = *prev;
            continue;
        }
        break prod;
    };
    let produced = &g.eqns()[p];
    if g.aval(produced.out).dtype != DType::I32 {
        return None;
    }
    let (mut region, leaves) = match &produced.op {
        OpKind::Fused(region) if region.pack.is_empty() => {
            (region.clone(), produced.inputs.clone())
        }
        _ if is_i32_pointwise(g, produced) => {
            let (region, leaves) = lone_pointwise_region(g, produced)?;
            (region, leaves.into_iter().map(Atom::Value).collect())
        }
        _ => return None,
    };
    // A packed lane is an exact-I32 region's own store: a float region has no lane read.
    let reads_lane = region.steps.iter().any(|step| {
        step.inputs
            .iter()
            .any(|input| matches!(input, FusedOperand::PackLane { .. }))
    });
    if reads_lane {
        return None;
    }
    region.steps.push(FusedStep {
        op: FusedOp::Cast { to: DType::F32 },
        inputs: vec![FusedOperand::Local(region.output)],
    });
    region.output = LocalId::new(region.n_inputs + region.steps.len() - 1);
    let cast_out = g.eqns()[cast].out;
    let prod_shape = g.aval(cur).shape.clone();

    let mut folded = g.edit();
    let mut post_reshapes: Vec<usize> = Vec::new();
    let mut fwd_val = cast_out;
    let mut joined: Option<(usize, Vec<Eqn>, Eqn)> = None;
    while !pinned.contains(&fwd_val) && readers[fwd_val].len() == 1 {
        let reader = readers[fwd_val][0];
        let reader_eqn = &g.eqns()[reader];
        if matches!(reader_eqn.op, OpKind::Reshape { .. })
            && matches!(reader_eqn.inputs.as_slice(), [Atom::Value(src)] if *src == fwd_val)
        {
            post_reshapes.push(reader);
            fwd_val = reader_eqn.out;
            continue;
        }
        if g.aval(reader_eqn.out).shape == prod_shape {
            joined = join_reader(g, reader, fwd_val, &region, &leaves)
                .map(|(r, merged)| (r, Vec::new(), merged));
        } else {
            joined = join_reader_reshaped(
                &mut folded,
                g,
                producer,
                reader,
                fwd_val,
                &region,
                &leaves,
                &prod_shape,
            );
        }
        break;
    }

    if let Some((reader, leaf_reshapes, merged)) = joined {
        let mut removed: HashSet<usize> = HashSet::from([p, cast]);
        removed.extend(pre_reshapes);
        removed.extend(post_reshapes);
        let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len() + leaf_reshapes.len());
        for (idx, eqn) in g.eqns().iter().enumerate() {
            if idx == reader {
                eqns.extend(leaf_reshapes.iter().cloned());
                eqns.push(merged.clone());
            } else if !removed.contains(&idx) {
                eqns.push(eqn.clone());
            }
        }
        folded.set_eqns(eqns);
        return Some(folded);
    }

    let mut eqns = g.eqns().to_vec();
    let mut removed = vec![cast];
    if let Some(&last_pre) = pre_reshapes.first() {
        folded.set_value_dtype(cur, DType::F32);
        eqns[p] = Eqn {
            op: OpKind::Fused(region),
            inputs: leaves,
            out: cur,
            layer: produced.layer,
        };
        eqns[last_pre] = Eqn {
            op: OpKind::Reshape {
                shape: g.aval(cast_out).shape.clone(),
            },
            inputs: vec![Atom::Value(cur)],
            out: cast_out,
            layer: g.eqns()[last_pre].layer,
        };
        removed.extend(&pre_reshapes[1..]);
    } else {
        eqns[p] = Eqn {
            op: OpKind::Fused(region),
            inputs: leaves,
            out: cast_out,
            layer: produced.layer,
        };
    }
    removed.sort_unstable();
    for index in removed.into_iter().rev() {
        eqns.remove(index);
    }
    folded.set_eqns(eqns);
    Some(folded)
}

/// Like [`join_reader`], when `producer` ran at `prod_shape` and reached `reader` (at `target_shape`)
/// through equal-numel `Reshape` boundaries: reshape each `prod_shape` leaf of `producer` to
/// `target_shape` (leaving scalar/unit leaves as-is) and inline `producer` into `reader` when the
/// merged region infers identically to `reader`.
#[expect(
    clippy::too_many_arguments,
    reason = "carries graph edit state, producer table, and both regions to align across reshape"
)]
fn join_reader_reshaped(
    folded: &mut GraphEdit,
    g: &Graph,
    producer_of: &ValueTable<Option<usize>>,
    reader: usize,
    value: ValueId,
    producer: &FusedRegion,
    producer_leaves: &[Atom],
    prod_shape: &[usize],
) -> Option<(usize, Vec<Eqn>, Eqn)> {
    let eqn = &g.eqns()[reader];
    if !reads_float_pointwise(g, eqn) {
        return None;
    }
    let target_aval = g.aval(eqn.out);
    let target_shape = &target_aval.shape;
    if g.aval(value).shape != *target_shape {
        return None;
    }
    let prod_numel: usize = prod_shape.iter().product();
    let target_numel: usize = target_shape.iter().product();
    if prod_numel == 0 || prod_numel != target_numel {
        return None;
    }
    let committed_vals = folded.values().len();
    let mut leaf_reshapes: Vec<Eqn> = Vec::new();
    let mut reshaped_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut aligned_leaves: Vec<Atom> = Vec::with_capacity(producer_leaves.len());
    for leaf in producer_leaves {
        match leaf {
            Atom::Lit(s) => aligned_leaves.push(Atom::Lit(*s)),
            Atom::Value(v) => {
                let v_aval = g.aval(*v);
                let v_numel: usize = v_aval.shape.iter().product();
                if v_aval.shape == *target_shape
                    || (v_numel == 1 && v_aval.shape.len() <= target_shape.len())
                {
                    aligned_leaves.push(Atom::Value(*v));
                } else if v_aval.shape == *prod_shape {
                    if let Some(&cached) = reshaped_map.get(v) {
                        aligned_leaves.push(Atom::Value(cached));
                        continue;
                    }
                    let is_strided = producer_of[*v].is_some_and(|p_idx| {
                        let p_eqn = &g.eqns()[p_idx];
                        matches!(p_eqn.op, OpKind::Transpose { .. } | OpKind::Slice { .. })
                            || (matches!(p_eqn.op, OpKind::Broadcast { .. })
                                && matches!(p_eqn.inputs.as_slice(), [Atom::Value(src)]
                                    if g.aval(*src).shape.iter().product::<usize>() != v_numel))
                    });
                    if is_strided {
                        folded.truncate_values(committed_vals);
                        return None;
                    }
                    let r_op = OpKind::Reshape {
                        shape: target_shape.clone(),
                    };
                    let expected = TensorType::new(target_shape.clone(), v_aval.dtype);
                    if r_op.infer(std::slice::from_ref(v_aval)).as_ref() != Ok(&expected) {
                        folded.truncate_values(committed_vals);
                        return None;
                    }
                    let r_id = folded.push_value(ValueMeta::new(expected, Storage::Device, None));
                    leaf_reshapes.push(Eqn {
                        op: r_op,
                        inputs: vec![Atom::Value(*v)],
                        out: r_id,
                        layer: eqn.layer,
                    });
                    reshaped_map.insert(*v, r_id);
                    aligned_leaves.push(Atom::Value(r_id));
                } else {
                    folded.truncate_values(committed_vals);
                    return None;
                }
            }
        }
    }
    let Some((reader, merged)) = join_reader(g, reader, value, producer, &aligned_leaves) else {
        folded.truncate_values(committed_vals);
        return None;
    };
    let OpKind::Fused(merged_reg) = &merged.op else {
        folded.truncate_values(committed_vals);
        return None;
    };
    let in_tys: Vec<TensorType> = merged
        .inputs
        .iter()
        .map(|a| match a {
            Atom::Value(v) => folded.values()[*v].aval.clone(),
            Atom::Lit(s) => s.ty(),
        })
        .collect();
    if merged_reg.infer(&in_tys).as_ref() != Ok(target_aval) {
        folded.truncate_values(committed_vals);
        return None;
    }
    Some((reader, leaf_reshapes, merged))
}

/// `reader` with the region `producer` (over `producer_leaves`, writing `value`) inlined: the reader's one
/// operand `value` becomes the producer's steps, so the producer's output is never stored. Only an equation
/// of the producer's shape joins it, so the steps keep one output shape; `None` for any other reader.
fn join_reader(
    g: &Graph,
    reader: usize,
    value: ValueId,
    producer: &FusedRegion,
    producer_leaves: &[Atom],
) -> Option<(usize, Eqn)> {
    let eqn = &g.eqns()[reader];
    if !reads_float_pointwise(g, eqn) || g.aval(eqn.out).shape != g.aval(value).shape {
        return None;
    }
    let (consumer, consumer_leaves): (FusedRegion, Vec<Atom>) = match &eqn.op {
        OpKind::Fused(region) => (region.clone(), eqn.inputs.clone()),
        _ => {
            let (region, leaves) = lone_pointwise_region(g, eqn)?;
            (region, leaves.into_iter().map(Atom::Value).collect())
        }
    };
    let slot = consumer_leaves
        .iter()
        .position(|leaf| matches!(leaf, Atom::Value(v) if *v == value))?;
    // The merged leaves: the consumer's but the one joined, then the producer's not already among them.
    let mut leaves: Vec<Atom> = Vec::new();
    let mut consumer_local: Vec<usize> = Vec::with_capacity(consumer_leaves.len());
    for (index, leaf) in consumer_leaves.iter().enumerate() {
        if index == slot {
            consumer_local.push(usize::MAX);
        } else {
            consumer_local.push(leaves.len());
            leaves.push(*leaf);
        }
    }
    let mut producer_local: Vec<usize> = Vec::with_capacity(producer_leaves.len());
    for leaf in producer_leaves {
        let at = leaves
            .iter()
            .position(|other| matches!((other, leaf), (Atom::Value(a), Atom::Value(b)) if a == b))
            .unwrap_or_else(|| {
                leaves.push(*leaf);
                leaves.len() - 1
            });
        producer_local.push(at);
    }
    let n_inputs = leaves.len();
    let producer_step = |local: LocalId| {
        let local = local.index();
        LocalId::new(match local < producer.n_inputs {
            true => producer_local[local],
            false => n_inputs + (local - producer.n_inputs),
        })
    };
    let produced = n_inputs + producer.steps.len();
    let consumer_step = |local: LocalId| {
        if local.index() == slot {
            producer_step(producer.output)
        } else if local.index() < consumer.n_inputs {
            LocalId::new(consumer_local[local.index()])
        } else {
            LocalId::new(produced + (local.index() - consumer.n_inputs))
        }
    };
    let map = |operand: &FusedOperand, local: &dyn Fn(LocalId) -> LocalId| match operand {
        FusedOperand::Local(l) => FusedOperand::Local(local(*l)),
        other => *other,
    };
    let mut steps: Vec<FusedStep> = producer
        .steps
        .iter()
        .map(|step| FusedStep {
            op: step.op,
            inputs: step.inputs.iter().map(|o| map(o, &producer_step)).collect(),
        })
        .collect();
    steps.extend(consumer.steps.iter().map(|step| FusedStep {
        op: step.op,
        inputs: step.inputs.iter().map(|o| map(o, &consumer_step)).collect(),
    }));
    let region = FusedRegion {
        n_inputs,
        steps,
        output: consumer_step(consumer.output),
        pack: Vec::new(),
    };
    let merged = Eqn {
        op: OpKind::Fused(region),
        inputs: leaves,
        out: eqn.out,
        layer: eqn.layer,
    };
    Some((reader, merged))
}

/// The cast `cast` as a first step of every float pointwise equation that reads its value, through views.
fn fold_into_consumers(
    g: &Graph,
    cast: usize,
    readers: &ValueTable<Vec<usize>>,
    pinned: &HashSet<ValueId>,
) -> Option<GraphEdit> {
    let (cast_out, Atom::Value(source)) = (g.eqns()[cast].out, g.eqns()[cast].inputs[0]) else {
        return None;
    };
    // The values the cast result reaches through views, and the equations that read one of them: the views
    // retype to I32, the readers cast.
    let mut views: Vec<usize> = Vec::new();
    let mut terminals: Vec<usize> = Vec::new();
    let mut reached: HashSet<ValueId> = HashSet::from([cast_out]);
    let mut frontier = vec![cast_out];
    while let Some(value) = frontier.pop() {
        if pinned.contains(&value) || readers[value].is_empty() {
            return None;
        }
        for &reader in &readers[value] {
            let eqn = &g.eqns()[reader];
            let is_view = matches!(eqn.op, OpKind::Reshape { .. } | OpKind::Broadcast { .. });
            if is_view && eqn.inputs.len() == 1 {
                if !views.contains(&reader) {
                    views.push(reader);
                    reached.insert(eqn.out);
                    frontier.push(eqn.out);
                }
            } else if reads_float_pointwise(g, eqn) {
                if !terminals.contains(&reader) {
                    terminals.push(reader);
                }
            } else {
                return None;
            }
        }
    }
    // A terminal that already reads the I32 source as itself (a select condition, say) shares one leaf
    // between that read and the cast: casting the leaf would cast the condition too.
    let reads_source = |eqn: &Eqn| {
        eqn.inputs
            .iter()
            .any(|operand| matches!(operand, Atom::Value(v) if *v == source))
    };
    if terminals
        .iter()
        .any(|&terminal| reads_source(&g.eqns()[terminal]))
    {
        return None;
    }
    let mut folded = g.edit();
    for &view in &views {
        folded.set_value_dtype(g.eqns()[view].out, DType::I32);
    }
    // The cast result is the I32 source from here on.
    let uncast = |operand: &Atom| match operand {
        Atom::Value(v) if *v == cast_out => Atom::Value(source),
        other => *other,
    };
    let mut rewritten: HashMap<usize, Eqn> = HashMap::new();
    for &view in &views {
        let mut eqn = g.eqns()[view].clone();
        eqn.inputs = eqn.inputs.iter().map(uncast).collect();
        rewritten.insert(view, eqn);
    }
    for &terminal in &terminals {
        let eqn = &g.eqns()[terminal];
        let (mut region, leaves) = match &eqn.op {
            OpKind::Fused(region) => (region.clone(), eqn.inputs.clone()),
            _ => {
                let (region, leaves) = lone_pointwise_region(g, eqn)?;
                (region, leaves.into_iter().map(Atom::Value).collect())
            }
        };
        for (slot, leaf) in leaves.iter().enumerate() {
            if matches!(leaf, Atom::Value(v) if reached.contains(v)) {
                widen_region_input(&mut region, LocalId::new(slot), DType::F32);
            }
        }
        rewritten.insert(
            terminal,
            Eqn {
                op: OpKind::Fused(region),
                inputs: leaves.iter().map(uncast).collect(),
                out: eqn.out,
                layer: eqn.layer,
            },
        );
    }
    folded.set_eqns(
        g.eqns()
            .iter()
            .enumerate()
            .filter(|(e, _)| *e != cast)
            .map(|(e, eqn)| rewritten.remove(&e).unwrap_or_else(|| eqn.clone()))
            .collect(),
    );
    Some(folded)
}

/// Whether `eqn` is a float pointwise equation a cast of one of its operands can fold into: a fused region
/// or a lone pointwise step, computing in f32.
fn reads_float_pointwise(g: &Graph, eqn: &Eqn) -> bool {
    if g.aval(eqn.out).dtype != DType::F32 {
        return false;
    }
    match &eqn.op {
        OpKind::Fused(region) => region.pack.is_empty(),
        _ => lone_pointwise_region(g, eqn).is_some(),
    }
}
