//! `store_narrowed_activations` (POOT-1448, POOT-1339): a value whose
//! every reader narrows it is stored narrow, rounded once by the kernel that computes it.
//!
//! Under a narrowed precision a dense or packed contraction reads its activation rounded to the fragment dtype. When
//! every reader of an f32 value does that, to one dtype, the value's f32 bits are never read: the pass gives the region
//! that computes it a final `Cast` to that dtype and retypes the value, so the producer's kernel rounds each value
//! once, where it computes it, and stores half the bytes; the readers read it as stored. The rounding is the one
//! the readers applied (`Cast` and the operand narrowing are both round to nearest even, non-saturating, NaN
//! kept), and a value already of the fragment dtype enters a narrowed product unrounded, so the program computes
//! what it computed.
//!
//! The pass reads the graph and the planner, and nothing else: no model, shape, kernel name or threshold. A value
//! is narrowed only where the target plans the rewritten producer and every reader (`plans`, the probe every pass
//! revert uses); a target without native two-byte elements, a GEMV reader or a producer whose body has no narrow
//! store refuses by name, and the value stays f32. It never adds an equation, so the plan's dispatches are the
//! same, and under an exact policy no reader narrows, so it changes nothing.

use super::{Atom, DType, EditError, Eqn, FusedRegion, Graph, HashMap, HashSet, OpKind, ValueId};
use poot_graph_ir::{ContractionHead, LocalId, SiblingKind, SiblingOutput, TensorType};

/// Intermediate unpinned `OpKind::Reshape` aliases and transitive non-`Reshape` leaf reads rooted
/// at one candidate `F32` producer value.
struct AliasTree {
    /// Unpinned `OpKind::Reshape` equation indices whose outputs must be retyped alongside the root.
    reshapes: Vec<usize>,
    /// All transitive non-`Reshape`, non-`SideOutput` `(eqn_idx, operand_pos)` reads across the tree.
    leaves: Vec<(usize, usize)>,
}

/// Walk the alias tree of unpinned `OpKind::Reshape` equations rooted at `root`. Returns `None` if
/// any intermediate `Reshape` output is pinned or non-`F32`, or if the tree has no leaf readers.
fn collect_alias_tree(
    g: &Graph,
    reads: &HashMap<ValueId, Vec<(usize, usize)>>,
    pinned: &HashSet<ValueId>,
    root: ValueId,
) -> Option<AliasTree> {
    let mut reshapes = Vec::new();
    let mut leaves = Vec::new();
    let mut seen_values = HashSet::new();
    let mut stack = vec![root];
    seen_values.insert(root);

    while let Some(val) = stack.pop() {
        let Some(direct) = reads.get(&val) else {
            continue;
        };
        for &(r_eqn, pos) in direct {
            if matches!(g.eqns()[r_eqn].op, OpKind::Reshape { .. }) {
                let alias_out = g.eqns()[r_eqn].out;
                if pinned.contains(&alias_out) || g.aval(alias_out).dtype != DType::F32 {
                    return None;
                }
                if seen_values.insert(alias_out) {
                    reshapes.push(r_eqn);
                    stack.push(alias_out);
                }
            } else {
                leaves.push((r_eqn, pos));
            }
        }
    }

    if leaves.is_empty() {
        return None;
    }
    reshapes.sort_unstable();
    Some(AliasTree { reshapes, leaves })
}

/// `g` with every value whose readers all narrow it to one dtype stored in that dtype, where `plans` (whether the
/// target plans every one of these equations of a graph) admits the rewritten producer and every reader.
///
/// Looks through trees of unpinned `OpKind::Reshape` aliases: when every transitive non-`Reshape`,
/// non-`SideOutput` reader across the whole alias tree narrows to one dtype (and no intermediate
/// `Reshape` output is pinned), the producer and every intermediate `Reshape` value are retyped
/// together and probed through `plans`.
pub(crate) fn store_narrowed_activations(
    g: &Graph,
    plans: impl Fn(&Graph, &[&Eqn]) -> bool,
) -> Result<Graph, EditError> {
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    // Every read of each value: the reading equation's index and the operand position. A side output projection
    // names a value its region writes and reads none of its operand's data (POOT-1456), so it is no reader.
    let mut reads: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut producer_eqn: HashMap<ValueId, usize> = HashMap::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer_eqn.insert(eqn.out, e);
        if matches!(eqn.op, OpKind::SideOutput { .. }) {
            continue;
        }
        for (position, operand) in eqn.inputs.iter().enumerate() {
            if let Atom::Value(value) = operand {
                reads.entry(*value).or_default().push((e, position));
            }
        }
    }
    let mut graph = g.clone();
    for e in 0..g.eqns().len() {
        let eqn = &graph.eqns()[e];
        let value = eqn.out;
        if graph.aval(value).dtype != DType::F32 || pinned.contains(&value) {
            continue;
        }
        let Some(tree) = collect_alias_tree(&graph, &reads, &pinned, value) else {
            continue;
        };
        let Some(dtype) = narrowing_dtype(&graph, &tree.leaves) else {
            continue;
        };
        if let OpKind::SideOutput { index, ty } = &eqn.op {
            let [Atom::Value(parent_val)] = eqn.inputs.as_slice() else {
                continue;
            };
            let Some(&parent_idx) = producer_eqn.get(parent_val) else {
                continue;
            };
            let Some(new_parent_op) =
                narrowing_sibling_output(&graph.eqns()[parent_idx].op, index + 1, dtype)
            else {
                continue;
            };
            let mut edit = graph.edit();
            edit.eqn_mut(parent_idx).op = new_parent_op;
            edit.eqn_mut(e).op = OpKind::SideOutput {
                index: *index,
                ty: TensorType::new(ty.shape.clone(), dtype),
            };
            edit.set_value_dtype(value, dtype);
            for &r_eqn in &tree.reshapes {
                let alias_out = graph.eqns()[r_eqn].out;
                edit.set_value_dtype(alias_out, dtype);
            }
            let trial = edit.commit()?;
            let probed: Vec<&Eqn> = [parent_idx, e]
                .into_iter()
                .chain(tree.reshapes.iter().copied())
                .chain(tree.leaves.iter().map(|&(r, _)| r))
                .map(|i| &trial.eqns()[i])
                .collect();
            if plans(&trial, &probed) {
                graph = trial;
            }
            continue;
        }
        let Some(op) = narrowing_producer(&eqn.op, dtype) else {
            continue;
        };
        let mut edit = graph.edit();
        edit.eqn_mut(e).op = op;
        edit.set_value_dtype(value, dtype);
        for &r_eqn in &tree.reshapes {
            let alias_out = graph.eqns()[r_eqn].out;
            edit.set_value_dtype(alias_out, dtype);
        }
        let trial = edit.commit()?;
        let probed: Vec<&Eqn> = std::iter::once(e)
            .chain(tree.reshapes.iter().copied())
            .chain(tree.leaves.iter().map(|&(r, _)| r))
            .map(|i| &trial.eqns()[i])
            .collect();
        if plans(&trial, &probed) {
            graph = trial;
        }
    }
    Ok(graph)
}

/// Predict which `F32` graph values [`store_narrowed_activations`] will narrow on `caps`, so passes running
/// earlier in the pipeline (such as [`super::sibling::fuse_sibling_contractions`]) score candidate tilings and
/// `StagePipeline::DoubleAsync` eligibility against the post-narrowing stored activation dtype.
pub(super) fn predicted_narrow_activations(
    g: &Graph,
    caps: &poot_target::DeviceCaps,
) -> HashMap<ValueId, poot_graph_ir::FragmentDtype> {
    let pinned: HashSet<ValueId> = g.pinned_values().collect();
    let mut reads: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut producer_eqn: HashMap<ValueId, usize> = HashMap::new();
    for (e, eqn) in g.eqns().iter().enumerate() {
        producer_eqn.insert(eqn.out, e);
        if matches!(eqn.op, OpKind::SideOutput { .. }) {
            continue;
        }
        for (position, operand) in eqn.inputs.iter().enumerate() {
            if let Atom::Value(value) = operand {
                reads.entry(*value).or_default().push((e, position));
            }
        }
    }
    let mut out = HashMap::new();
    for e in 0..g.eqns().len() {
        let eqn = &g.eqns()[e];
        let value = eqn.out;
        if g.aval(value).dtype != DType::F32 || pinned.contains(&value) {
            continue;
        }
        let Some(tree) = collect_alias_tree(g, &reads, &pinned, value) else {
            continue;
        };
        let Some(dtype) = narrowing_dtype(g, &tree.leaves) else {
            continue;
        };
        let frag = match dtype {
            DType::F16 if caps.two_byte_floats.f16 => poot_graph_ir::FragmentDtype::F16,
            DType::BF16 if caps.two_byte_floats.bf16 => poot_graph_ir::FragmentDtype::Bf16,
            _ => continue,
        };
        let producer_ok = if let OpKind::SideOutput { index, .. } = &eqn.op {
            let [Atom::Value(parent_val)] = eqn.inputs.as_slice() else {
                continue;
            };
            producer_eqn.get(parent_val).is_some_and(|&parent_idx| {
                narrowing_sibling_output(&g.eqns()[parent_idx].op, index + 1, dtype).is_some()
            })
        } else {
            narrowing_producer(&eqn.op, dtype).is_some()
                || matches!(
                    eqn.op,
                    OpKind::Binary(_) | OpKind::Unary(_) | OpKind::Select
                )
        };
        if producer_ok {
            out.insert(value, frag);
            for &r_eqn in &tree.reshapes {
                out.insert(g.eqns()[r_eqn].out, frag);
            }
        }
    }
    out
}

/// The one dtype every read in `readers` narrows its value to, if each is the activation operand of a dense,
/// packed, or separate tiled sibling contraction whose precision narrows it
/// ([`poot_graph_ir::OperandPrecision::stored_activation`]) and all agree.
fn narrowing_dtype(g: &Graph, readers: &[(usize, usize)]) -> Option<DType> {
    let mut dtypes = readers.iter().map(|&(e, position)| {
        let op = &g.eqns()[e].op;
        let contraction = match op {
            OpKind::DenseContraction { .. }
            | OpKind::GroupedDenseContraction { .. }
            | OpKind::PackedContraction { .. }
            | OpKind::ContractionEpilogue {
                head: ContractionHead::Dense { .. } | ContractionHead::Packed { .. },
                prologue: None,
                ..
            }
            | OpKind::SiblingContraction {
                kind: SiblingKind::Dense { .. } | SiblingKind::Packed { .. },
                prologue: None,
                output: SiblingOutput::Separate { .. },
                ..
            } => true,
            OpKind::SiblingContraction {
                kind: SiblingKind::PackedIndexed { rows, .. },
                prologue: None,
                ..
            } if rows.grouped_block().is_some() => true,
            _ => false,
        };
        (contraction && position == 0)
            .then(|| op.operand_precision()?.stored_activation())
            .flatten()
    });
    let first = dtypes.next()??;
    dtypes.all(|dtype| dtype == Some(first)).then_some(first)
}

/// Rewrite sibling `sibling` of a `Separate` `SiblingContraction` (`prologue: None`) or output `0`
/// of a grouped `PackedIndexed` `Combined` `SiblingContraction` (`prologue: None`) so its epilogue
/// stores narrowed `dtype`. Returns `None` if `op` is not such a sibling contraction or that output's
/// epilogue already narrows or packs its output.
fn narrowing_sibling_output(op: &OpKind, sibling: usize, dtype: DType) -> Option<OpKind> {
    let OpKind::SiblingContraction {
        kind,
        prologue: None,
        output,
        precision,
    } = op
    else {
        return None;
    };
    let is_grouped_indexed = matches!(
        kind,
        SiblingKind::PackedIndexed { rows, .. } if rows.grouped_block().is_some()
    );
    match output {
        SiblingOutput::Separate { epilogues }
            if matches!(kind, SiblingKind::Dense { .. } | SiblingKind::Packed { .. })
                || is_grouped_indexed =>
        {
            let slot = epilogues.get(sibling)?;
            let new_region = match slot {
                None => ContractionHead::identity_epilogue().narrowing_output(dtype),
                Some(region) if region.narrowed_output().is_none() && region.pack.is_empty() => {
                    region.clone().narrowing_output(dtype)
                }
                Some(_) => return None,
            };
            let mut new_epilogues = epilogues.clone();
            new_epilogues[sibling] = Some(new_region);
            Some(OpKind::SiblingContraction {
                kind: kind.clone(),
                prologue: None,
                output: SiblingOutput::Separate {
                    epilogues: new_epilogues,
                },
                precision: *precision,
            })
        }
        SiblingOutput::Combined { siblings, region }
            if sibling == 0
                && is_grouped_indexed
                && region.narrowed_output().is_none()
                && region.pack.is_empty() =>
        {
            Some(OpKind::SiblingContraction {
                kind: kind.clone(),
                prologue: None,
                output: SiblingOutput::Combined {
                    siblings: *siblings,
                    region: region.clone().narrowing_output(dtype),
                },
                precision: *precision,
            })
        }
        _ => None,
    }
}

/// The producer `op` with its result narrowed to `dtype` by a final `Cast`: a pointwise, row or epilogue region
/// gains the step; a plain dense, packed, or separate sibling contraction adds that narrowing step to its
/// primary output. `None` for any other op (a movement, an attention, a gather), whose body has no narrow store,
/// and for a region already narrowing.
fn narrowing_producer(op: &OpKind, dtype: DType) -> Option<OpKind> {
    Some(match op {
        OpKind::Fused(region) if region.narrowed_output().is_none() && region.pack.is_empty() => {
            OpKind::Fused(region.clone().narrowing_output(dtype))
        }
        OpKind::FusedRow(region) if region.narrowed_output().is_none() => {
            OpKind::FusedRow(region.clone().narrowing_output(dtype))
        }
        OpKind::ContractionEpilogue {
            head,
            prologue,
            region,
        } if region.narrowed_output().is_none() => OpKind::ContractionEpilogue {
            head: *head,
            prologue: prologue.clone(),
            region: region.clone().narrowing_output(dtype),
        },
        OpKind::DenseContraction { weight, precision } => OpKind::ContractionEpilogue {
            head: ContractionHead::Dense {
                weight: *weight,
                precision: *precision,
            },
            prologue: None,
            region: FusedRegion {
                n_inputs: 1,
                steps: Vec::new(),
                output: LocalId::new(0),
                pack: Vec::new(),
            }
            .narrowing_output(dtype),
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
            prologue: None,
            region: FusedRegion {
                n_inputs: 1,
                steps: Vec::new(),
                output: LocalId::new(0),
                pack: Vec::new(),
            }
            .narrowing_output(dtype),
        },
        OpKind::SiblingContraction { .. } => return narrowing_sibling_output(op, 0, dtype),
        _ => return None,
    })
}
