//! Backend-neutral planning for native captured-state commit.
//!
//! A graph state transition is simultaneous assignment. Native executors may donate a state input buffer to
//! its producing equation only when overwriting that input cannot change any later graph read, any value the
//! caller observes (the primary output, a validation witness or an export), or another state source. Every remaining non-identity edge is committed by the backend through a
//! two-phase device copy after equation execution.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{Atom, Graph, OpKind, ValueId, ValueTable};
use poot_target::TargetId;

use crate::multi_device::DeviceId;
use crate::multi_device::residency::StageHomes;
use crate::predicates::GraphTables;
use crate::refusal::refusal_at;
use crate::{Capability, PlanError, value_ids};

/// Check that the planned `graph` stores every carried state it reads and commits in its home's form: the
/// dtype and shape of the state input, which its next value shares ([`check_state_shapes`]). The buffer
/// storage follows from them: a state holds no weight bytes, so every target stores it densely in its dtype.
pub(crate) fn check_state_homes(
    g: &Graph,
    target: TargetId,
    homes: &StageHomes,
) -> Result<(), PlanError> {
    for pair in g.state_pairs() {
        let name = g.meta(pair.input).name().unwrap_or_default();
        if homes.states.get(name.as_ref()) != Some(g.aval(pair.input)) {
            return Err(state_storage_refusal(
                g,
                pair.input,
                None,
                target,
                &name,
                homes.device,
            ));
        }
    }
    Ok(())
}

/// `target` cannot store the carried state of input `state` in its home on `device`: the refusal of the
/// equation at `blocker` where the caller knows which one stands in the way, else of the first equation that
/// reads the state or computes its next value. A state no equation touches has none to name.
pub(crate) fn state_storage_refusal(
    g: &Graph,
    state: ValueId,
    blocker: Option<usize>,
    target: TargetId,
    name: &str,
    device: DeviceId,
) -> PlanError {
    let next = g
        .state()
        .find(|&(input, _)| input == state)
        .map(|pair| pair.1);
    let reads = |eqn: &&poot_graph_ir::Eqn| {
        eqn.inputs
            .iter()
            .any(|operand| matches!(operand, Atom::Value(value) if *value == state))
    };
    let eqn = blocker
        .map(|index| &g.eqns()[index])
        .or_else(|| g.eqns().iter().find(reads))
        .or_else(|| g.eqns().iter().find(|eqn| Some(eqn.out) == next));
    match eqn {
        Some(eqn) => refusal_at(
            GraphTables::from(g),
            eqn,
            target,
            Capability::StateStorage {
                state: name.to_string(),
                device,
            },
        ),
        None => PlanError::UntouchedStateStorage {
            state: name.to_string(),
            device,
        },
    }
}

/// One explicit state assignment that the backend must commit after graph equations finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateCommitCopy {
    /// The graph input the state is read from.
    pub state_input: ValueId,
    /// The graph value that holds the state's next contents.
    pub state_output: ValueId,
}

/// Native state execution plan. `inplace` maps the materializing equation output to the paired state input;
/// `copies` retains graph value ids so each backend can resolve the final buffers after aliases are bound.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateCommitPlan {
    /// Materializing equation output mapped to the state input it overwrites in place.
    pub inplace: HashMap<ValueId, ValueId>,
    /// Assignments that cannot be made in place and are copied after the equations finish.
    pub copies: Vec<StateCommitCopy>,
    /// The primary output aliases a destination that explicit commit overwrites and must be snapshotted.
    pub preserve_output: bool,
}

fn update_base(eqn: &poot_graph_ir::Eqn) -> Option<ValueId> {
    if !matches!(
        eqn.op,
        OpKind::DynamicUpdateSlice { .. } | OpKind::ScatterUpdate
    ) {
        return None;
    }
    match eqn.inputs.first() {
        Some(Atom::Value(base)) => Some(*base),
        _ => None,
    }
}

/// Derive donation and explicit-commit decisions from the program's own aliasing, index-aligned with
/// `g.eqns`: `aliases[i]` is the value whose buffer equation `i`'s output shares (a planned alias or
/// strided view, [`crate::Plan::aliased_source`]), `None` when it materializes its output. `plan_graph` calls
/// this between planning every other equation and planning the updates, whose lowering reads the
/// decision (an update always materializes, so its aliasing is known before it is planned); no equation
/// is planned twice (spike-546 F7).
///
/// A state output that is a view (an offset-only window of a larger value, [`crate::predicates::compute_views`]) is followed to
/// its root like an alias, and its commit copy reads the root from the view's offset ([`crate::Plan::View`]'s
/// `bound`); a state output that is any other strided view materializes. Planner aliases such as `Reshape` and
/// same-dtype `Cast` are followed to their storage root. Donation is narrow: only DynamicUpdateSlice
/// and ScatterUpdate have an overlapping base/output kernel contract, and for ScatterUpdate it is a
/// precondition: a graph whose scatter cannot be donated is refused with [`PlanError::ScatterNotInPlace`].
pub(crate) fn state_commit_from_aliases(
    g: &Graph,
    aliases: &[Option<ValueId>],
) -> Result<StateCommitPlan, PlanError> {
    check_state_shapes(g)?;

    let mut roots: ValueTable<ValueId> = g.values().ids().collect();
    let mut producers: HashMap<ValueId, usize> = HashMap::new();

    for (eqn_idx, (eqn, alias)) in g.eqns().iter().zip(aliases).enumerate() {
        match alias {
            Some(source) => roots[eqn.out] = roots[*source],
            None => {
                roots[eqn.out] = eqn.out;
                producers.insert(eqn.out, eqn_idx);
            }
        }
    }

    let commit = commit_from_roots(g, &roots, &producers);
    // `ScatterUpdate`'s kernel writes only the named rows into its output buffer, so the output must be
    // the base's own state buffer: an undonated scatter would leave every unnamed row unwritten.
    if let Some(scatter) = g
        .eqns()
        .iter()
        .find(|eqn| eqn.op == OpKind::ScatterUpdate && !commit.inplace.contains_key(&eqn.out))
    {
        return Err(PlanError::ScatterNotInPlace { value: scatter.out });
    }
    Ok(commit)
}

fn check_state_shapes(g: &Graph) -> Result<(), PlanError> {
    for (state_input, state_output) in g.state() {
        let input = g.aval(state_input);
        let output = g.aval(state_output);
        if input.shape != output.shape || input.dtype != output.dtype {
            return Err(PlanError::StateShape {
                state_input,
                state_output,
                input: Box::new(input.clone()),
                output: Box::new(output.clone()),
            });
        }
    }
    Ok(())
}

/// [`state_commit_from_aliases`]'s tail: donation and explicit-commit decisions from each state edge's
/// alias root and producer.
fn commit_from_roots(
    g: &Graph,
    roots: &ValueTable<ValueId>,
    producers: &HashMap<ValueId, usize>,
) -> StateCommitPlan {
    let state_roots: Vec<ValueId> = g
        .state()
        .map(|(_, state_output)| roots[state_output])
        .collect();
    let mut root_counts: HashMap<ValueId, usize> = HashMap::new();
    for &root in &state_roots {
        *root_counts.entry(root).or_default() += 1;
    }

    let output_root = roots[g.result()];
    // Everything read after the equations: the epilogue reads each by a whole buffer, so none may be the
    // bytes a donation overwrites.
    let observed_roots: HashSet<ValueId> =
        g.observable_values().map(|value| roots[value]).collect();
    let mut result = StateCommitPlan::default();
    for (edge_idx, ((state_input, state_output), &state_root)) in
        g.state().zip(&state_roots).enumerate()
    {
        if state_root == state_input {
            continue;
        }

        let can_donate = producers.get(&state_root).is_some_and(|&producer_idx| {
            let producer = &g.eqns()[producer_idx];
            let paired_base = update_base(producer).is_some_and(|base| roots[base] == state_input);
            let independent_update_inputs = value_ids(producer)
                .into_iter()
                .skip(1)
                .all(|value| roots[value] != state_input);
            let unique_state_source = root_counts.get(&state_root) == Some(&1);
            let input_is_not_another_state_source = state_roots
                .iter()
                .enumerate()
                .all(|(other_idx, &root)| other_idx == edge_idx || root != state_input);
            let input_is_not_observed = !observed_roots.contains(&state_input);
            let input_dead_after_update = g.eqns()[producer_idx + 1..].iter().all(|eqn| {
                value_ids(eqn)
                    .into_iter()
                    .all(|value| roots[value] != state_input)
            });

            paired_base
                && independent_update_inputs
                && unique_state_source
                && input_is_not_another_state_source
                && input_is_not_observed
                && input_dead_after_update
        });

        if can_donate {
            result.inplace.insert(state_root, state_input);
        } else {
            result.copies.push(StateCommitCopy {
                state_input,
                state_output,
            });
        }
    }
    result.preserve_output = result
        .copies
        .iter()
        .any(|copy| copy.state_input == output_root);

    result
}

#[cfg(test)]
mod tests {
    use crate::compute_views;
    use crate::planner::test_only::plan_eqn_views;
    use poot_graph_ir::Builder;
    use poot_graph_ir::ElementwiseBinOp;
    use poot_graph_ir::StateRole;
    use poot_graph_ir::{Scalar, TensorType};
    use poot_target::{Backend, DeviceCaps};
    use poot_test_util::device_caps::default_caps_for;

    use super::*;

    #[test]
    fn native_state_plan_classifies_pass_through_alias_and_identity_edges() {
        let builder = Builder::for_tests();
        let a = builder
            .state_input("a", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let b = builder
            .state_input("b", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let output = builder.binary(ElementwiseBinOp::Sub, a, b).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(output).with_state(&[(a, b), (b, a)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(plan.inplace.is_empty());
        assert!(!plan.preserve_output);
        assert_eq!(
            plan.copies,
            [
                StateCommitCopy {
                    state_input: a.id(),
                    state_output: b.id(),
                },
                StateCommitCopy {
                    state_input: b.id(),
                    state_output: a.id(),
                },
            ]
        );

        let builder = Builder::for_tests();
        let a = builder
            .state_input("a", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let b = builder
            .state_input("b", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(a).with_state(&[(a, b), (b, a)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(
            plan.preserve_output,
            "commit overwrites the primary output alias"
        );

        let builder = Builder::for_tests();
        let state = builder
            .state_input("state", TensorType::f32(vec![1, 1]), StateRole::Recurrent)
            .unwrap();
        let reshaped = builder.reshape(state, vec![1, 1]).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(reshaped).with_state(&[(state, reshaped)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(plan.inplace.is_empty());
        assert!(plan.copies.is_empty(), "reshape identity needs no copy");

        let builder = Builder::for_tests();
        let a = builder
            .state_input("a", TensorType::f32(vec![1, 2]), StateRole::Recurrent)
            .unwrap();
        let b = builder
            .state_input("b", TensorType::f32(vec![2]), StateRole::Recurrent)
            .unwrap();
        let reshaped = builder.reshape(b, vec![1, 2]).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(a).with_state(&[(a, reshaped), (b, b)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(plan.inplace.is_empty());
        assert_eq!(
            plan.copies,
            [StateCommitCopy {
                state_input: a.id(),
                state_output: reshaped.id(),
            }]
        );

        let builder = Builder::for_tests();
        let a = builder
            .state_input("a", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let b = builder
            .state_input("b", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let c = builder
            .state_input("c", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let output = builder.binary(ElementwiseBinOp::Add, a, b).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(output).with_state(&[(a, b), (b, c), (c, a)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(plan.inplace.is_empty());
        assert_eq!(plan.copies.len(), 3, "a three-cycle needs three snapshots");

        let builder = Builder::for_tests();
        let a = builder
            .state_input("a", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let b = builder
            .state_input("b", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let source = builder
            .state_input("source", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let output = builder.binary(ElementwiseBinOp::Add, a, b).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(output).with_state(&[
                (a, source),
                (b, source),
                (source, source),
            ]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(plan.inplace.is_empty());
        assert_eq!(
            plan.copies.len(),
            2,
            "both shared-source destinations need snapshots"
        );
    }

    #[test]
    fn native_state_plan_donates_only_proved_dead_paired_updates() {
        let builder = Builder::for_tests();
        let state = builder
            .state_input("state", TensorType::f32(vec![2]), StateRole::Recurrent)
            .unwrap();
        let update = builder
            .slot(poot_graph_ir::Slot::Activation, TensorType::f32(vec![1]))
            .unwrap();
        let updated = builder.dynamic_update_slice(state, update, 1, 0).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(updated).with_state(&[(state, updated)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert_eq!(plan.inplace, HashMap::from([(updated.id(), state.id())]));
        assert!(plan.copies.is_empty());

        let builder = Builder::for_tests();
        let state = builder
            .state_input("state", TensorType::f32(vec![2]), StateRole::Recurrent)
            .unwrap();
        let update = builder
            .slot(poot_graph_ir::Slot::Activation, TensorType::f32(vec![1]))
            .unwrap();
        let updated = builder.dynamic_update_slice(state, update, 1, 0).unwrap();
        let old_state_sum = builder
            .binary_scalar(ElementwiseBinOp::Mul, state, Scalar::F32(2.0))
            .unwrap();
        let output = builder
            .binary(ElementwiseBinOp::Add, updated, old_state_sum)
            .unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(output).with_state(&[(state, updated)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert!(
            plan.inplace.is_empty(),
            "a later old-state read must disable donation"
        );
        assert_eq!(plan.copies.len(), 1);
    }

    /// The production paged-KV write shape (`write_paged`): the pool is scatter-updated by this step's new
    /// rows, then the step reads the pool back through a gather of the post-write value. The pool is read by
    /// nothing else, so the scatter's output is donated to the pool's own buffer and no copy is committed.
    #[test]
    fn a_paged_pool_write_read_back_after_the_scatter_is_donated_in_place() {
        let builder = Builder::for_tests();
        let pool = builder
            .state_input(
                "pool",
                TensorType::f32(vec![8, 2, 4]),
                StateRole::Positional { axis: 0 },
            )
            .unwrap();
        let new = builder
            .slot(
                poot_graph_ir::Slot::Activation,
                TensorType::f32(vec![3, 2, 4]),
            )
            .unwrap();
        let write = builder.write_map("write", 3, 8).unwrap();
        let read = builder
            .slot_named(
                poot_graph_ir::Slot::SlotMap,
                "read",
                TensorType::new(vec![5], poot_tensor::DType::I32),
            )
            .unwrap();
        let written = builder.scatter_update(pool, new, write).unwrap();
        let viewed = builder.gather(written, 0, read).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(viewed).with_state(&[(pool, written)]))
            .unwrap();
        let plan =
            commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)).unwrap();
        assert_eq!(plan.inplace, HashMap::from([(written.id(), pool.id())]));
        assert!(
            plan.copies.is_empty(),
            "a donated pool needs no commit copy"
        );
    }

    /// A step that also reads the pool as it was before the write cannot donate it: overwriting the pool
    /// would change that read. The scatter kernel writes only the named rows, so an undonated scatter would
    /// leave the rest of its output unwritten: the graph is refused, naming the scatter's output.
    #[test]
    fn a_paged_pool_read_before_the_write_is_refused_not_copied() {
        let builder = Builder::for_tests();
        let pool = builder
            .state_input(
                "pool",
                TensorType::f32(vec![8, 2, 4]),
                StateRole::Positional { axis: 0 },
            )
            .unwrap();
        let new = builder
            .slot(
                poot_graph_ir::Slot::Activation,
                TensorType::f32(vec![3, 2, 4]),
            )
            .unwrap();
        let write = builder.write_map("write", 3, 8).unwrap();
        let read = builder
            .slot_named(
                poot_graph_ir::Slot::SlotMap,
                "read",
                TensorType::new(vec![5], poot_tensor::DType::I32),
            )
            .unwrap();
        let written = builder.scatter_update(pool, new, write).unwrap();
        let stale = builder.gather(pool, 0, read).unwrap();
        let fresh = builder.gather(written, 0, read).unwrap();
        let viewed = builder.binary(ElementwiseBinOp::Add, stale, fresh).unwrap();
        let graph = builder
            .finish(poot_graph_ir::Outputs::new(viewed).with_state(&[(pool, written)]))
            .unwrap();
        match commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)) {
            Err(PlanError::ScatterNotInPlace { value }) => assert_eq!(value, written.id()),
            other => panic!("expected ScatterNotInPlace, got {other:?}"),
        }
    }

    /// A scatter whose base is not a carried state has no buffer to write in place: refused, naming it.
    #[test]
    fn a_scatter_over_a_value_that_is_not_state_is_refused() {
        let builder = Builder::for_tests();
        let base = builder
            .slot(poot_graph_ir::Slot::Activation, TensorType::f32(vec![8, 2]))
            .unwrap();
        let new = builder
            .slot(poot_graph_ir::Slot::Activation, TensorType::f32(vec![3, 2]))
            .unwrap();
        let write = builder.write_map("write", 3, 8).unwrap();
        let written = builder.scatter_update(base, new, write).unwrap();
        let graph = builder.finish(written).unwrap();
        match commit_for_test(&graph, Backend::Nvptx, &default_caps_for(Backend::Nvptx)) {
            Err(PlanError::ScatterNotInPlace { value }) => assert_eq!(value, written.id()),
            other => panic!("expected ScatterNotInPlace, got {other:?}"),
        }
    }

    /// Card 626 deleted `plan_native_state_commit`, the production executors' own
    /// re-planning entry point: `state_commit_from_aliases` (the live `compile` path) reads the aliasing of
    /// the plans `plan_graph` computed instead of planning each equation again. This module's fixtures want
    /// "plan a graph and derive its state-commit plan" in one call, so this plans each equation here
    /// (test-only) and routes the plans' aliasing through the real production function instead of
    /// restating `commit_from_roots`'s logic a second time.
    fn commit_for_test(
        g: &Graph,
        backend: Backend,
        caps: &DeviceCaps,
    ) -> Result<StateCommitPlan, PlanError> {
        let views = compute_views(
            g,
            &crate::Target::Gpu {
                backend,
                caps: *caps,
            },
        );
        let aliases: Vec<Option<ValueId>> = g
            .eqns()
            .iter()
            .map(|eqn| {
                plan_eqn_views(
                    g,
                    eqn,
                    backend,
                    &views,
                    caps,
                    &crate::test_support::roomy_body_limits(),
                )
                .map(|plan| plan.aliased_source())
            })
            .collect::<Result<_, _>>()?;
        state_commit_from_aliases(g, &aliases)
    }
}
