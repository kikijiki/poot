//! `fold_unit_table_gathers`: fold axis-0 `Gather` equations whose table has unit leading extent
//! (`table.shape[0] == 1`), whose index operand has shape `[1]`, and whose index word is proven by
//! [`poot_graph_ir::value_ranges`] to lie in `[0, 1)` without an unobserved clamp into a zero-cost
//! `Reshape` alias.
//!
//! Under `KvLayout::Paged { seqs: 1, .. }`, every `PoolSeqs` state (`Recurrent`, `Blocked`, and a
//! single-stage `BlockTable`) has leading extent `1`, while `state_read` is declared with checked
//! slot range `IndexRange::below(1)` (`[0, 1)`). Folding proven `[0, 1)` unit-table gathers removes
//! the redundant device-to-device copy and its transient arena slot while preserving IEEE-754 bit
//! patterns (including `NaN` payloads and `-0.0`), stage-export aliasing invariants, and in-place
//! state donation preconditions.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{
    Atom, EditError, Eqn, Graph, IndexRange, OpKind, Storage, ValueId, ValueTable, value_ranges,
};

use super::{first_unobserved_clamp, with_eqns};

/// Fold eligible `OpKind::Gather { axis: 0 }` equations over `[1, ..]` tables and `[0, 1)`-proven
/// `[1]` index vectors into `OpKind::Reshape` aliases.
pub(crate) fn fold_unit_table_gathers(g: &Graph) -> Result<Graph, EditError> {
    let Some(zero_only) = IndexRange::below(1) else {
        return Ok(g.clone());
    };
    let facts = value_ranges(g);

    // Follow movement/view producers backward to identify whether a table originates from a
    // `Storage::State` input, and track movement/view descendants + consumer equation indices so
    // folding a `State`-backed gather never creates a state-aliasing stage export or extends the
    // state input's lifetime past its paired in-place state update.
    let mut roots: ValueTable<ValueId> = g.values().ids().collect();
    let mut def_eqn: HashMap<ValueId, usize> = HashMap::with_capacity(g.eqns().len());
    for (idx, eqn) in g.eqns().iter().enumerate() {
        def_eqn.insert(eqn.out, idx);
        let src = match (&eqn.op, eqn.inputs.as_slice()) {
            (
                OpKind::Reshape { .. }
                | OpKind::Slice { .. }
                | OpKind::Transpose { .. }
                | OpKind::Broadcast { .. },
                [Atom::Value(src)],
            ) => Some(*src),
            (OpKind::Cast { to }, [Atom::Value(src)]) if g.aval(*src).dtype == *to => Some(*src),
            _ => None,
        };
        if let Some(src) = src {
            roots[eqn.out] = roots[src];
        }
    }

    let observable_roots: HashSet<ValueId> = g.observable_values().map(|val| roots[val]).collect();
    let state_out_roots: HashSet<ValueId> =
        g.state().map(|(_, state_out)| roots[state_out]).collect();
    let state_pair_for_in: HashMap<ValueId, ValueId> = g.state().collect();

    let mut last_read_of_root: HashMap<ValueId, usize> = HashMap::new();
    for (idx, eqn) in g.eqns().iter().enumerate() {
        for operand in &eqn.inputs {
            if let Atom::Value(val) = operand {
                let r = roots[*val];
                last_read_of_root
                    .entry(r)
                    .and_modify(|last| *last = (*last).max(idx))
                    .or_insert(idx);
            }
        }
    }

    let mut changed = false;
    let mut eqns: Vec<Eqn> = Vec::with_capacity(g.eqns().len());
    for eqn in g.eqns() {
        if let (OpKind::Gather { axis: 0 }, &[Atom::Value(table), Atom::Value(indices)]) =
            (&eqn.op, eqn.inputs.as_slice())
            && g.aval(table).shape.first() == Some(&1)
            && g.aval(indices).shape.as_slice() == [1]
            && g.aval(eqn.out) == g.aval(table)
            && facts[indices].is_some_and(|range| range.within(&zero_only))
            && first_unobserved_clamp(g, &facts, indices).is_none()
        {
            let table_root = roots[table];
            let safe_state_alias = if g.meta(table_root).storage == Storage::State {
                let not_observable = !observable_roots.contains(&eqn.out);
                let not_state_source = !state_out_roots.contains(&eqn.out);
                let dead_before_commit = match state_pair_for_in.get(&table_root) {
                    None => true,
                    Some(&state_out) => {
                        let out_root = roots[state_out];
                        out_root == table_root
                            || def_eqn
                                .get(&out_root)
                                .map(|&idx| {
                                    match (&g.eqns()[idx].op, g.eqns()[idx].inputs.as_slice()) {
                                        (OpKind::SideOutput { .. }, [Atom::Value(region_out)]) => {
                                            def_eqn.get(region_out).copied().unwrap_or(idx)
                                        }
                                        _ => idx,
                                    }
                                })
                                .is_some_and(|writer_idx| {
                                    last_read_of_root
                                        .get(&eqn.out)
                                        .is_none_or(|&last| last < writer_idx)
                                })
                    }
                };
                not_observable && not_state_source && dead_before_commit
            } else {
                true
            };
            if safe_state_alias {
                changed = true;
                eqns.push(Eqn {
                    op: OpKind::Reshape {
                        shape: g.aval(eqn.out).shape.clone(),
                    },
                    inputs: vec![Atom::Value(table)],
                    out: eqn.out,
                    layer: eqn.layer,
                });
                continue;
            }
        }
        eqns.push(eqn.clone());
    }

    if changed {
        with_eqns(g, eqns)
    } else {
        Ok(g.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_graph_ir::{
        BoundaryId, Builder, ElementwiseBinOp, Outputs, Scalar, Slot, StateRole, TensorType,
    };
    use poot_tensor::DType;

    #[test]
    fn folds_proven_zero_index_unit_table_gather_and_leaves_wider_ranges_or_exported_states_intact()
    {
        // 1. Proven `[0, 1)` slot index over `[1, 4]` state folds to `Reshape` before in-place `ScatterUpdate`.
        let b = Builder::for_tests();
        let pool = b
            .state_input("pool", TensorType::f32(vec![1, 4]), StateRole::Recurrent)
            .unwrap();
        let read = b
            .slot_named_ranged(
                Slot::Activation,
                "state_read",
                TensorType::new(vec![1], DType::I32),
                IndexRange::below(1).unwrap(),
            )
            .unwrap();
        let write = b.write_map("state_write", 1, 1).unwrap();
        let cur = b.gather(pool, 0, read).unwrap();
        let next = b
            .binary_scalar(ElementwiseBinOp::Add, cur, Scalar::F32(1.0))
            .unwrap();
        let committed = b.scatter_update(pool, next, write).unwrap();
        let g = b
            .finish(Outputs::new(next).with_state(&[(pool, committed)]))
            .unwrap();
        let folded = fold_unit_table_gathers(&g).unwrap();
        assert!(
            !folded
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Gather { .. })),
            "proven [0, 1) unit-table gather must fold to Reshape"
        );

        // 2. Unranged `[1]` slot (`IndexRange::I32`) must NOT fold.
        let b = Builder::for_tests();
        let tbl = b.constant("tbl", TensorType::f32(vec![1, 4])).unwrap();
        let idx = b
            .slot(Slot::Activation, TensorType::new(vec![1], DType::I32))
            .unwrap();
        let out = b.gather(tbl, 0, idx).unwrap();
        let g_unranged = b.finish(Outputs::new(out)).unwrap();
        let kept = fold_unit_table_gathers(&g_unranged).unwrap();
        assert_eq!(
            kept.eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::Gather { .. }))
                .count(),
            1,
            "unproven index range must remain a Gather"
        );

        // 3. Stage-exported `Gather` of a `Storage::State` input must NOT fold (preserves `export_aliasing_state == None`).
        let b = Builder::for_tests();
        let kv_table = b
            .block_table_state(
                "kv.table",
                TensorType::new(vec![1, 8], DType::I32),
                IndexRange::below(16).unwrap(),
            )
            .unwrap();
        let read = b
            .slot_named_ranged(
                Slot::Activation,
                "state_read",
                TensorType::new(vec![1], DType::I32),
                IndexRange::below(1).unwrap(),
            )
            .unwrap();
        let exported = b.gather(kv_table, 0, read).unwrap();
        let res = b
            .binary_scalar(ElementwiseBinOp::Add, exported, Scalar::I32(1))
            .unwrap();
        let g_exp = b
            .finish(
                Outputs::new(res)
                    .with_state(&[(kv_table, kv_table)])
                    .with_export(BoundaryId(exported.id()), exported),
            )
            .unwrap();
        let kept_exp = fold_unit_table_gathers(&g_exp).unwrap();
        assert_eq!(
            kept_exp
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::Gather { .. }))
                .count(),
            1,
            "exported state gather must stay materialized"
        );
    }
}
