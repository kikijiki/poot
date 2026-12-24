use super::{Identity, RenameError};
use crate::builder::Builder;
use crate::graph::LayerOrderError;
use crate::op::{ElementwiseBinOp, OpKind};
use crate::types::{Scalar, TensorType};
use crate::{
    Atom, EditError, GraphEdit, GraphValidationError, OwnedSlot, Slot, StateRole, Storage,
    ValidationId, ValidationPacketError, ValidationPacketLayout, ValueId, ValueMeta,
};
use crate::{BuilderError, ComputedConst, LayerIndex};
use poot_tensor::DType;
use std::num::NonZeroU32;

/// Roles an owner defines, as the pool and adapter passes do: the IR registers none of them.
const POOL_MAP: OwnedSlot = OwnedSlot::i32_tensor("poolmap");
const ADAPTER: OwnedSlot = OwnedSlot::i32_tensor("adapter");
const POOL: OwnedSlot = OwnedSlot::new("pool", true, |aval, _| {
    aval.shape.is_empty().then_some("a tensor with a pool axis")
});

/// The typed validity error a draft's commit refuses with.
fn commit_invalid(draft: GraphEdit) -> GraphValidationError {
    match draft.commit() {
        Err(EditError::Invalid(error)) => error,
        other => panic!("expected an invalid draft, got {other:?}"),
    }
}

#[derive(Clone, Copy)]
struct BindingFixtureIds {
    weight: ValueId,
    first_pool: ValueId,
    first_state: ValueId,
    output: ValueId,
}

fn binding_fixture() -> (super::Graph, BindingFixtureIds) {
    let b = Builder::for_tests();
    let weight = b.constant("weight", TensorType::f32(vec![1])).unwrap();
    let first_pool = b
        .slot_named(
            Slot::Owned(POOL_MAP),
            "layer_0",
            TensorType::new(vec![1], DType::I32),
        )
        .unwrap();
    let _second_pool = b
        .slot_named(
            Slot::Owned(POOL_MAP),
            "layer_1",
            TensorType::new(vec![1], DType::I32),
        )
        .unwrap();
    let first_state = b
        .state_input(
            "first_state",
            TensorType::f32(vec![1]),
            StateRole::Recurrent,
        )
        .unwrap();
    let second_state = b
        .state_input(
            "second_state",
            TensorType::f32(vec![1]),
            StateRole::Recurrent,
        )
        .unwrap();
    let output = b
        .binary(ElementwiseBinOp::Add, first_state, second_state)
        .unwrap();
    let graph = b
        .finish(
            crate::Outputs::new(output)
                .with_state(&[(first_state, second_state), (second_state, first_state)]),
        )
        .unwrap();
    (
        graph,
        BindingFixtureIds {
            weight: weight.id(),
            first_pool: first_pool.id(),
            first_state: first_state.id(),
            output: output.id(),
        },
    )
}

#[test]
fn validate_accepts_a_well_formed_graph() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, x, x).unwrap();
    let g = b.finish(out).unwrap();
    crate::test_support::verdict(&g).expect("a well-formed graph must validate");
}

#[test]
fn validation_layout_is_ordered_and_bounded() {
    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let pair = b.constant("pair", TensorType::f32([2])).unwrap();
    let scalar = b.constant("scalar", TensorType::f32([])).unwrap();
    let graph = crate::test_support::graph_fixtures::finish_with_validations(
        b,
        primary,
        &[
            (ValidationId(7), "pair-check", pair),
            (ValidationId(9), "scalar-check", scalar),
        ],
    )
    .unwrap();

    let layout = ValidationPacketLayout::for_graph(&graph);
    assert_eq!(layout.lane_count, 3);
    assert_eq!(layout.entries[0].id, ValidationId(7));
    assert_eq!(layout.entries[0].name, "pair-check");
    assert_eq!(layout.entries[0].first_lane, 0);
    assert_eq!(layout.entries[0].lane_count, 2);
    assert_eq!(layout.entries[1].id, ValidationId(9));
    assert_eq!(layout.entries[1].name, "scalar-check");
    assert_eq!(layout.entries[1].first_lane, 2);
    assert_eq!(layout.entries[1].lane_count, 1);
    assert_eq!(
        layout.validate_f32_bits(&[0, 0]),
        Err(ValidationPacketError::Length {
            expected: 3,
            actual: 2,
        })
    );
    assert!(matches!(
        layout.validate_f32_bits(&[1.0f32.to_bits(), 0, 1.0f32.to_bits()]),
        Err(ValidationPacketError::Failure(
            super::ExecutionValidationFailure {
                id: ValidationId(7),
                lane: 0,
                ..
            }
        ))
    ));
}

#[test]
fn validation_bits_accept_only_signed_zero() {
    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b.constant("witness", TensorType::f32([2])).unwrap();
    let graph = crate::test_support::graph_fixtures::finish_with_validations(
        b,
        primary,
        &[(ValidationId(7), "check", witness)],
    )
    .unwrap();
    let layout = ValidationPacketLayout::for_graph(&graph);

    layout
        .validate_f32_bits(&[0.0f32.to_bits(), (-0.0f32).to_bits()])
        .unwrap();
    for bits in [
        1.0f32.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NAN.to_bits(),
    ] {
        assert_eq!(
            layout.validate_f32_bits(&[0, bits]),
            Err(ValidationPacketError::Failure(
                super::ExecutionValidationFailure {
                    id: ValidationId(7),
                    name: "check".into(),
                    lane: 1,
                    observed_bits: bits,
                }
            ))
        );
    }
}

#[test]
fn validation_declarations_and_packet_bound_are_checked() {
    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let mut graph = b.finish(primary).unwrap().into_draft();
    graph.push_witness(ValidationId(1), "range", ValueId::new(u32::MAX));
    assert!(matches!(
        commit_invalid(graph.clone()),
        GraphValidationError::ValidationValueOutOfRange { value, .. }
            if value == ValueId::new(u32::MAX)
    ));

    let undefined = ValueId::from_index(graph.values().len()).unwrap();
    graph.values_mut().push(ValueMeta::with_identity(
        TensorType::f32([1]),
        Storage::Device,
        Identity::Anonymous,
    ));
    graph.remap_results(|value| {
        if value == ValueId::new(u32::MAX) {
            undefined
        } else {
            value
        }
    });
    assert!(matches!(
        commit_invalid(graph),
        GraphValidationError::ValidationOutputNotDefined {
            id: ValidationId(1),
            ..
        }
    ));

    let declare = |cases: [(ValidationId, &str); 2]| {
        let mut draft = GraphEdit::new();
        let value =
            draft
                .values_mut()
                .push(ValueMeta::new(TensorType::f32([1]), Storage::Device, None));
        draft.set_result(value);
        for (id, name) in cases {
            draft.push_witness(id, name, value);
        }
        draft
    };
    let mut graph = declare([(ValidationId(1), ""), (ValidationId(1), "same")]);
    assert!(matches!(
        commit_invalid(graph.clone()),
        GraphValidationError::EmptyValidationName {
            id: ValidationId(1)
        }
    ));

    graph = declare([(ValidationId(1), "same"), (ValidationId(1), "same")]);
    assert!(matches!(
        commit_invalid(graph.clone()),
        GraphValidationError::DuplicateValidationId {
            id: ValidationId(1)
        }
    ));
    graph = declare([(ValidationId(1), "same"), (ValidationId(2), "same")]);
    assert!(matches!(
        commit_invalid(graph),
        GraphValidationError::DuplicateValidationName { ref name } if name == "same"
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b
        .constant("invalid", TensorType::new([1], DType::I32))
        .unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(b, primary, &[(ValidationId(1), "invalid", witness)]),
        Err(GraphValidationError::ValidationDtype {
            id: ValidationId(1),
            value,
            actual: DType::I32,
        }) if value == witness.id()
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let first = b.constant("first", TensorType::f32([usize::MAX])).unwrap();
    let second = b.constant("second", TensorType::f32([1])).unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(
            b,
            primary,
            &[
                (ValidationId(1), "first", first),
                (ValidationId(2), "second", second),
            ],
        ),
        Err(GraphValidationError::ValidationPacketLaneOverflow)
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b
        .constant(
            "byte-overflow",
            TensorType::f32([usize::MAX / std::mem::size_of::<f32>() + 1]),
        )
        .unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(
            b,
            primary,
            &[(ValidationId(1), "byte-overflow", witness)]
        ),
        Err(GraphValidationError::ValidationPacketByteOverflow)
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b.constant("invalid", TensorType::f32([0])).unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(b, primary, &[(ValidationId(1), "invalid", witness)]),
        Err(GraphValidationError::EmptyValidationValue {
            id: ValidationId(1),
            value,
        }) if value == witness.id()
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b
        .constant("invalid", TensorType::f32([usize::MAX, 2]))
        .unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(b, primary, &[(ValidationId(1), "invalid", witness)]),
        Err(GraphValidationError::ValidationShapeOverflow {
            id: ValidationId(1),
            value,
            ..
        }) if value == witness.id()
    ));

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    // Spec 375 fixes the payload at 4,096 bytes: 1,024 f32 lanes pass and 1,025 do not. Literal lane
    // counts keep this test sensitive to a change of the bound itself.
    let witness = b.constant("bounded", TensorType::f32([1024])).unwrap();
    crate::test_support::graph_fixtures::finish_with_validations(
        b,
        primary,
        &[(ValidationId(1), "bounded", witness)],
    )
    .unwrap();

    let b = Builder::for_tests();
    let primary = b.constant("primary", TensorType::f32([1])).unwrap();
    let witness = b.constant("too-large", TensorType::f32([1025])).unwrap();
    assert!(matches!(
        crate::test_support::graph_fixtures::finish_with_validations(
            b,
            primary,
            &[(ValidationId(1), "too-large", witness)]
        ),
        Err(GraphValidationError::ValidationPacketTooLarge {
            byte_len: 4100,
            max_bytes: 4096,
        })
    ));
}

#[test]
fn validate_accepts_named_same_kind_slots_and_valid_state_topologies() {
    let (graph, _) = binding_fixture();
    assert_eq!(
        graph
            .slots()
            .iter()
            .filter(|(_, slot)| *slot == Slot::Owned(POOL_MAP))
            .count(),
        2,
        "fixture must exercise two separately named slots of one kind"
    );
    assert_ne!(
        graph.meta(graph.slots()[0].0).name(),
        graph.meta(graph.slots()[1].0).name(),
        "the same-kind slots must remain distinguishable by name"
    );
    crate::test_support::verdict(&graph).expect("same-kind named slots and a state swap are valid");

    for (label, state) in [
        ("identity", [(0, 0), (1, 1)]),
        ("shared source", [(0, 0), (1, 0)]),
    ] {
        let b = Builder::for_tests();
        let first = b
            .state_input("first", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let second = b
            .state_input("second", TensorType::f32(vec![1]), StateRole::Recurrent)
            .unwrap();
        let output = b.binary(ElementwiseBinOp::Add, first, second).unwrap();
        let values = [first, second];
        let state = state.map(|(destination, source)| (values[destination], values[source]));
        let graph = b
            .finish(crate::Outputs::new(output).with_state(&state))
            .unwrap();
        crate::test_support::verdict(&graph)
            .unwrap_or_else(|error| panic!("{label} state topology must validate: {error}"));
    }
}

#[test]
fn validate_rejects_inconsistent_binding_and_state_tables() {
    #[derive(Clone, Copy, Debug)]
    enum Corruption {
        ConstIdOutOfRange,
        SlotIdOutOfRange,
        DuplicateInput,
        DuplicateConst,
        DuplicateSlot,
        ConstMissingFromInputs,
        SlotMissingFromInputs,
        ConstStorageMismatch,
        SlotStorageMismatch,
        SlotKindMismatch,
        MissingConstBinding,
        MissingStateBinding,
        MissingSlotBinding,
        DeviceInput,
        ConflictingStateDestination,
    }

    let cases = [
        Corruption::ConstIdOutOfRange,
        Corruption::SlotIdOutOfRange,
        Corruption::DuplicateInput,
        Corruption::DuplicateConst,
        Corruption::DuplicateSlot,
        Corruption::ConstMissingFromInputs,
        Corruption::SlotMissingFromInputs,
        Corruption::ConstStorageMismatch,
        Corruption::SlotStorageMismatch,
        Corruption::SlotKindMismatch,
        Corruption::MissingConstBinding,
        Corruption::MissingStateBinding,
        Corruption::MissingSlotBinding,
        Corruption::DeviceInput,
        Corruption::ConflictingStateDestination,
    ];

    for corruption in cases {
        let (graph, ids) = binding_fixture();
        let mut graph = graph.into_draft();
        let expected = match corruption {
            Corruption::ConstIdOutOfRange => {
                graph.consts_mut().push(ValueId::new(u32::MAX));
                GraphValidationError::ConstOutOfRange {
                    value: ValueId::new(u32::MAX),
                    value_count: graph.values().len(),
                }
            }
            Corruption::SlotIdOutOfRange => {
                graph
                    .slots_mut()
                    .push((ValueId::new(u32::MAX), Slot::Owned(POOL_MAP)));
                GraphValidationError::SlotOutOfRange {
                    value: ValueId::new(u32::MAX),
                    value_count: graph.values().len(),
                }
            }
            Corruption::DuplicateInput => {
                graph.inputs_mut().push(ids.weight);
                GraphValidationError::DuplicateInput { value: ids.weight }
            }
            Corruption::DuplicateConst => {
                graph.consts_mut().push(ids.weight);
                GraphValidationError::DuplicateConst { value: ids.weight }
            }
            Corruption::DuplicateSlot => {
                graph
                    .slots_mut()
                    .push((ids.first_pool, Slot::Owned(POOL_MAP)));
                GraphValidationError::DuplicateSlot {
                    value: ids.first_pool,
                }
            }
            Corruption::ConstMissingFromInputs => {
                graph.inputs_mut().retain(|&id| id != ids.weight);
                GraphValidationError::ConstNotInput { value: ids.weight }
            }
            Corruption::SlotMissingFromInputs => {
                graph.inputs_mut().retain(|&id| id != ids.first_pool);
                GraphValidationError::SlotNotInput {
                    value: ids.first_pool,
                }
            }
            Corruption::ConstStorageMismatch => {
                graph.consts_mut().push(ids.first_pool);
                GraphValidationError::ConstStorageMismatch {
                    value: ids.first_pool,
                    storage: Storage::Slot(Slot::Owned(POOL_MAP)),
                }
            }
            Corruption::SlotStorageMismatch => {
                graph.slots_mut().push((ids.weight, Slot::Owned(POOL_MAP)));
                GraphValidationError::SlotStorageMismatch {
                    value: ids.weight,
                    table_slot: Slot::Owned(POOL_MAP),
                    storage: Storage::Const,
                }
            }
            Corruption::SlotKindMismatch => {
                graph
                    .slots_mut()
                    .iter_mut()
                    .find(|(id, _)| *id == ids.first_pool)
                    .unwrap()
                    .1 = Slot::Token;
                GraphValidationError::SlotStorageMismatch {
                    value: ids.first_pool,
                    table_slot: Slot::Token,
                    storage: Storage::Slot(Slot::Owned(POOL_MAP)),
                }
            }
            Corruption::MissingConstBinding => {
                graph.consts_mut().retain(|&id| id != ids.weight);
                GraphValidationError::MissingConstBinding {
                    value: ids.weight,
                    storage: Storage::Const,
                }
            }
            Corruption::MissingStateBinding => {
                graph.consts_mut().retain(|&id| id != ids.first_state);
                GraphValidationError::MissingConstBinding {
                    value: ids.first_state,
                    storage: Storage::State,
                }
            }
            Corruption::MissingSlotBinding => {
                graph.slots_mut().retain(|&(id, _)| id != ids.first_pool);
                GraphValidationError::MissingSlotBinding {
                    value: ids.first_pool,
                    slot: Slot::Owned(POOL_MAP),
                }
            }
            Corruption::DeviceInput => {
                graph.inputs_mut().push(ids.output);
                GraphValidationError::DeviceInput { value: ids.output }
            }
            Corruption::ConflictingStateDestination => {
                graph.push_state(ids.first_state, ids.first_state);
                GraphValidationError::DuplicateStateDestination {
                    value: ids.first_state,
                }
            }
        };

        assert_eq!(
            crate::test_support::verdict(&graph),
            Err(expected),
            "{corruption:?}"
        );
    }
}

#[test]
fn validate_rejects_out_of_range_graph_input_id() {
    let b = Builder::for_tests();
    let output = b.constant("output", TensorType::f32(vec![1])).unwrap();
    let mut graph = b.finish(output).unwrap().into_draft();
    graph.inputs_mut().push(ValueId::new(u32::MAX));

    assert_eq!(
        crate::test_support::verdict(&graph),
        Err(GraphValidationError::InputOutOfRange {
            value: ValueId::new(u32::MAX),
            value_count: graph.values().len(),
        })
    );
}

#[test]
fn result_tables_precede_unrelated_equation_errors() {
    #[derive(Clone, Copy, Debug)]
    enum ResultCorruption {
        DuplicateStateDestination,
        StateStorage,
        StateType,
        OutputNotDefined,
        ValidationOutputNotDefined,
        StateOutputNotDefined,
    }

    for corruption in [
        ResultCorruption::DuplicateStateDestination,
        ResultCorruption::StateStorage,
        ResultCorruption::StateType,
        ResultCorruption::OutputNotDefined,
        ResultCorruption::ValidationOutputNotDefined,
        ResultCorruption::StateOutputNotDefined,
    ] {
        let (graph, ids) = binding_fixture();
        let mut graph = graph.into_draft();
        graph.eqns_mut()[0].inputs[0] = Atom::Value(ValueId::new(u32::MAX));
        // An in-range, correctly typed value with neither an input binder nor a producer.
        let undefined = ValueId::from_index(graph.values().len()).unwrap();
        graph.values_mut().push(ValueMeta::with_identity(
            TensorType::f32([1]),
            Storage::Device,
            Identity::Anonymous,
        ));
        let expected = match corruption {
            ResultCorruption::DuplicateStateDestination => {
                let first = graph.state().next().unwrap();
                graph.push_state(first.0, first.1);
                GraphValidationError::DuplicateStateDestination {
                    value: ids.first_state,
                }
            }
            ResultCorruption::StateStorage => {
                // Clear the role too (R-644-1: a non-State value carries none), isolating this
                // corruption to the storage-table mismatch the row below still exercises.
                graph.values_mut()[ids.first_state].storage = Storage::Const;
                graph.values_mut()[ids.first_state].state_role = None;
                GraphValidationError::StateInputStorageMismatch {
                    value: ids.first_state,
                    storage: Storage::Const,
                }
            }
            ResultCorruption::StateType => {
                let state_output = graph.state().next().unwrap().1;
                graph.values_mut()[state_output].aval = TensorType::f32([2]);
                GraphValidationError::StateTypeMismatch {
                    state_input: ids.first_state,
                    state_output,
                    input_type: TensorType::f32([1]),
                    output_type: TensorType::f32([2]),
                }
            }
            ResultCorruption::OutputNotDefined => {
                graph.set_result(undefined);
                GraphValidationError::OutputNotDefined { value: undefined }
            }
            ResultCorruption::ValidationOutputNotDefined => {
                graph.push_witness(ValidationId(12), "undefined", undefined);
                GraphValidationError::ValidationOutputNotDefined {
                    id: ValidationId(12),
                    value: undefined,
                }
            }
            ResultCorruption::StateOutputNotDefined => {
                let input = graph.state().next().unwrap().0;
                graph.set_state_next(input, undefined);
                GraphValidationError::StateOutputNotDefined { value: undefined }
            }
        };

        assert_eq!(
            crate::test_support::verdict(&graph),
            Err(expected),
            "{corruption:?}"
        );
    }
}

#[test]
fn validate_rejects_state_input_absent_from_inputs_and_consts() {
    let b = Builder::for_tests();
    let state = b
        .state_input("state", TensorType::f32(vec![1]), StateRole::Recurrent)
        .unwrap();
    let output = b.constant("output", TensorType::f32(vec![1])).unwrap();
    let mut graph = b
        .finish(crate::Outputs::new(output).with_state(&[(state, output)]))
        .unwrap()
        .into_draft();
    graph.inputs_mut().retain(|&id| id != state.id());
    graph.consts_mut().retain(|&id| id != state.id());

    assert_eq!(
        crate::test_support::verdict(&graph),
        Err(GraphValidationError::StateInputNotInput { value: state.id() })
    );
}

/// POOT-1456: a multi-output row region and its projections pair one to one. The graph `x / rowmax(|x|)` as one
/// region writing the row max as a side output, projected once and read by the result, validates; a projection
/// of the wrong type, a region whose side output has no projection, and a projection of a value no region
/// defines are refused with the typed reason. Mutation: delete the `check_side_outputs` call in `Graph::check`;
/// the three refusals validate.
#[test]
fn validate_pairs_a_row_regions_side_outputs_with_one_projection_each() {
    use crate::error::SideOutputReason;
    use crate::op::{ElementwiseUnOp, FusedOp, FusedOperand, LocalId, RedOp, RowRegion, RowStep};
    use crate::{Atom, Eqn};

    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
    let magnitude = b
        .binary(
            ElementwiseBinOp::Max,
            x,
            b.unary(ElementwiseUnOp::Neg, x).unwrap(),
        )
        .unwrap();
    let rowmax = b.reduce(RedOp::Max, magnitude, 1, true).unwrap();
    let divided = b.binary(ElementwiseBinOp::Div, x, rowmax).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, divided, rowmax).unwrap();
    let traced = b.finish(out).unwrap();
    let local = |i| FusedOperand::Local(LocalId::new(i));
    let region = RowRegion {
        n_inputs: 1,
        axis: 1,
        steps: vec![
            RowStep::Pointwise {
                op: FusedOp::Unary(ElementwiseUnOp::Neg),
                inputs: vec![local(0)],
            },
            RowStep::Pointwise {
                op: FusedOp::Binary(ElementwiseBinOp::Max),
                inputs: vec![local(0), local(1)],
            },
            RowStep::Reduce {
                op: RedOp::Max,
                input: local(2),
            },
            RowStep::Pointwise {
                op: FusedOp::Binary(ElementwiseBinOp::Div),
                inputs: vec![local(0), local(3)],
            },
        ],
        output: LocalId::new(4),
        side_outputs: vec![LocalId::new(3)],
    };
    let fused = Eqn {
        op: OpKind::FusedRow(region),
        inputs: vec![Atom::Value(x.id())],
        out: divided.id(),
        layer: None,
    };
    let projection = |ty: TensorType, of: crate::ValueId| Eqn {
        op: OpKind::SideOutput { index: 0, ty },
        inputs: vec![Atom::Value(of)],
        out: rowmax.id(),
        layer: None,
    };
    let sum = traced.eqns().last().unwrap().clone();
    let with = |eqns: Vec<Eqn>| {
        let mut draft = traced.clone().into_draft();
        *draft.eqns_mut() = eqns;
        crate::test_support::verdict(&draft)
    };
    let scalar = TensorType::f32(vec![4, 1]);

    assert_eq!(
        with(vec![
            fused.clone(),
            projection(scalar.clone(), divided.id()),
            sum.clone()
        ]),
        Ok(())
    );
    let pairing = |equation, reason| {
        Err(GraphValidationError::SideOutputPairing {
            equation,
            operation: match equation {
                0 => fused.op.name(),
                _ => projection(scalar.clone(), divided.id()).op.name(),
            },
            reason,
        })
    };
    // A projection whose type is not the local's: the stored value retyped with it, so only the pairing differs.
    let mut retyped = traced.clone().into_draft();
    retyped.values_mut()[rowmax.id()].aval = TensorType::f32(vec![4, 8]);
    *retyped.eqns_mut() = vec![
        fused.clone(),
        projection(TensorType::f32(vec![4, 8]), divided.id()),
    ];
    retyped.set_result(divided.id());
    assert_eq!(
        crate::test_support::verdict(&retyped),
        Err(GraphValidationError::SideOutputPairing {
            equation: 1,
            operation: projection(TensorType::f32(vec![4, 8]), divided.id())
                .op
                .name(),
            reason: SideOutputReason::TypeMismatch {
                index: 0,
                declared: TensorType::f32(vec![4, 8]),
                local: scalar.clone(),
            },
        })
    );
    // The side output unprojected: nothing would name the buffer its kernel writes.
    let mut unprojected = traced.clone().into_draft();
    *unprojected.eqns_mut() = vec![fused.clone()];
    unprojected.set_result(divided.id());
    assert_eq!(
        crate::test_support::verdict(&unprojected),
        pairing(0, SideOutputReason::NotProjected { index: 0 })
    );
    // A projection of a value no region defines (the constant).
    assert_eq!(
        with(vec![
            Eqn {
                op: OpKind::FusedRow(RowRegion {
                    side_outputs: Vec::new(),
                    ..match &fused.op {
                        OpKind::FusedRow(region) => region.clone(),
                        _ => unreachable!(),
                    }
                }),
                ..fused.clone()
            },
            projection(scalar.clone(), x.id()),
            sum
        ]),
        pairing(1, SideOutputReason::NotARegionResult)
    );
}

/// POOT-1535: `declare_bound` puts one bound on a const: declaring it again is a no-op, a different bound or a
/// value that is no const is refused, because a const is an index table or a weight, never both.
///
/// Mutation: drop the `declared != bound` arm (always overwrite); the conflicting declaration succeeds.
#[test]
fn declare_bound_gives_a_const_one_bound_and_refuses_a_second_different_one() {
    let b = Builder::for_tests();
    let w = b
        .constant("w", TensorType::new(vec![2, 2], DType::BF16))
        .unwrap();
    let out = b.cast(w, DType::F32).unwrap();
    let graph = b.finish(out).unwrap();
    let finite = crate::ValueBound::FiniteIn(crate::FragmentDtype::F16);
    let mut edit = graph.edit();
    assert_eq!(graph.meta(w.id()).bound(), None);
    edit.declare_bound(w.id(), finite).unwrap();
    edit.declare_bound(w.id(), finite).unwrap();
    let other = crate::ValueBound::Index(crate::IndexRange::below(4).unwrap());
    assert_eq!(
        edit.declare_bound(w.id(), other),
        Err(EditError::BoundConflict {
            value: w.id(),
            declared: Some(finite)
        })
    );
    assert_eq!(
        edit.declare_bound(out.id(), finite),
        Err(EditError::BoundConflict {
            value: out.id(),
            declared: None
        })
    );
    let bounded = edit.commit().unwrap();
    assert_eq!(bounded.meta(w.id()).bound(), Some(finite));
    assert_eq!(bounded.meta(w.id()).range(), None);
}

#[test]
fn validate_rejects_a_weight_reference_on_a_value_that_is_not_a_constant() {
    use poot_weights::{WeightId, WeightRole};

    let b = Builder::for_tests();
    let w = b
        .weight(
            crate::WeightRef::whole(WeightId::model(WeightRole::Head)),
            TensorType::f32(vec![2]),
        )
        .unwrap();
    let out = b.unary(crate::op::ElementwiseUnOp::Neg, w).unwrap();
    let mut graph = b.finish(out).unwrap().into_draft();
    graph.values_mut()[out.id()]
        .bind_weight(crate::WeightRef::whole(WeightId::model(WeightRole::Embed)));

    assert_eq!(
        crate::test_support::verdict(&graph),
        Err(GraphValidationError::UnexpectedWeightRef {
            value: out.id(),
            storage: Storage::Device,
        })
    );
}

/// A slot input is identified by its key: a `Slot` value whose identity was reduced to a bare name has no role
/// for a binder to fill, and `validate` refuses it.
///
/// Mutation: delete the `(Storage::Slot(slot), None)` arm of the identity check in `Graph::check`; it validates.
#[test]
fn validate_rejects_a_slot_input_that_has_only_a_name() {
    let b = Builder::for_tests();
    let token = b
        .slot(Slot::Token, TensorType::new(vec![4], DType::I32))
        .unwrap();
    let out = b.cast(token, DType::F32).unwrap();
    let mut graph = b.finish(out).unwrap().into_draft();
    assert_eq!(crate::test_support::verdict(&graph), Ok(()));
    graph.values_mut()[token.id()].spell_as("token");

    assert_eq!(
        crate::test_support::verdict(&graph),
        Err(GraphValidationError::SlotWithoutKey {
            value: token.id(),
            slot: Slot::Token,
        })
    );
}

/// SC-002: a computed constant is the tensor its payload materializes into, so a declared type that
/// disagrees (a shape a pass retyped, a dtype another consumer reads) is refused rather than bound.
///
/// Mutation: delete the `Storage::Computed` arm of the type check in `Graph::check`; both rows validate.
#[test]
fn validate_rejects_a_computed_constant_whose_payload_disagrees_with_its_type() {
    for (retyped, computed) in [
        (TensorType::f32(vec![5]), TensorType::f32(vec![4])),
        (
            TensorType::new(vec![4], DType::I32),
            TensorType::f32(vec![4]),
        ),
    ] {
        let b = Builder::for_tests();
        let iota = b
            .computed(ComputedConst::Iota {
                len: 4,
                dtype: DType::F32,
            })
            .unwrap();
        // The constant is the result, so no equation re-infers its retyped value: only the payload
        // check can see the disagreement.
        let mut graph = b.finish(iota).unwrap().into_draft();
        graph.values_mut()[iota.id()].aval = retyped.clone();
        assert_eq!(
            crate::test_support::verdict(&graph),
            Err(GraphValidationError::ComputedTypeMismatch {
                value: iota.id(),
                declared: retyped,
                computed,
            })
        );
    }
}

/// A slot input is filled by the binder its role names, so a role declared at a type it cannot bind is
/// refused at declaration and again by `validate`, through the one rule [`SlotKey::admits`].
///
/// Mutation: make `SlotKey::admits` return `Ok(())` for `Slot::WriteMap`; the writemap rows go red.
#[test]
fn a_slot_role_declared_at_a_type_it_cannot_bind_is_refused_by_the_builder_and_validate() {
    let i32s = |shape: &[usize]| TensorType::new(shape.to_vec(), DType::I32);
    let rows: [(Slot, Option<&str>, TensorType, TensorType); 5] = [
        (Slot::Token, None, i32s(&[4]), TensorType::f32(vec![4])),
        (Slot::MropePosition, None, i32s(&[3, 4]), i32s(&[2, 4])),
        (
            Slot::SlotMap,
            Some("read"),
            i32s(&[2, 8]),
            TensorType::f32(vec![2, 8]),
        ),
        (
            Slot::WriteMap,
            Some("write"),
            i32s(&[8]),
            TensorType::f32(vec![8]),
        ),
        (
            Slot::Owned(ADAPTER),
            None,
            i32s(&[2]),
            TensorType::f32(vec![2]),
        ),
    ];
    for (slot, tag, good, bad) in rows {
        let declare = |b: &Builder, aval: TensorType| match tag {
            Some(tag) => b.slot_named(slot, tag, aval),
            None => b.slot(slot, aval),
        };
        // The builder refuses the type at declaration.
        let b = Builder::for_tests();
        assert!(
            matches!(declare(&b, bad.clone()), Err(BuilderError::SlotType(_))),
            "{slot:?} {tag:?}: {bad}"
        );
        // A graph retyped after the fact is refused by `validate`.
        let b = Builder::for_tests();
        let input = declare(&b, good).unwrap();
        let out = b
            .unary(
                crate::op::ElementwiseUnOp::Neg,
                b.cast(input, DType::F32).unwrap(),
            )
            .unwrap();
        let mut graph = b.finish(out).unwrap().into_draft();
        graph.values_mut()[input.id()].aval = bad.clone();
        let verdict = crate::test_support::verdict(&graph);
        assert!(
            matches!(
                &verdict,
                Err(GraphValidationError::SlotType { value, source })
                    if *value == input.id() && source.actual == bad
            ),
            "{slot:?} {tag:?}: {verdict:?}"
        );
    }
}

/// The edits a pass makes to a finished graph's inputs return typed errors rather than panicking: pooling
/// a value that is no named const with a leading axis, declaring a slot twice, and declaring a slot at a
/// type its role cannot bind.
///
/// Mutation: turn the validation in `GraphEdit::rebind_const_as_slot` into a panic; the non-const
/// or scalar row panics instead of returning `EditError::NotRebindable` / `EditError::SlotType`.
#[test]
fn graph_edits_of_inputs_return_typed_errors() {
    let b = Builder::for_tests();
    let table = b.constant("table", TensorType::f32(vec![4, 2])).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, table, table).unwrap();
    let g = b.finish(out).unwrap();

    let pooled = TensorType::f32(vec![2, 2]);
    let mut edit = g.edit();
    assert_eq!(
        edit.rebind_const_as_slot(out.id(), Slot::Owned(POOL), pooled.clone()),
        Err(EditError::NotRebindable {
            value: out.id(),
            reason: "it is not a const",
        })
    );
    assert!(matches!(
        edit.rebind_const_as_slot(
            table.id(),
            Slot::Owned(POOL),
            TensorType::scalar(DType::F32)
        ),
        Err(EditError::SlotType(_))
    ));

    let pool = edit
        .rebind_const_as_slot(table.id(), Slot::Owned(POOL), pooled)
        .unwrap();
    assert_eq!(pool.role(), Slot::Owned(POOL));
    let map = TensorType::new(vec![4], DType::I32);
    edit.declare_slot(Slot::Owned(POOL_MAP), "site.0", map.clone())
        .unwrap();
    assert_eq!(
        edit.declare_slot(Slot::Owned(POOL_MAP), "site.0", map),
        Err(EditError::DuplicateSlotTag {
            slot: Slot::Owned(POOL_MAP),
            tag: "site.0".into(),
        })
    );
    assert!(matches!(
        edit.declare_slot(Slot::Owned(POOL_MAP), "site.1", TensorType::f32(vec![4])),
        Err(EditError::SlotType(_))
    ));
}

/// A layer's equations never follow a later layer's: tags that run backwards are a defect of the graph
/// itself, caught by `validate`, not only by a later `layer_runs` query.
///
/// Mutation: ignore the result of the `check_layer_order` call at the end of `Graph::check`; the row validates.
#[test]
fn validate_rejects_layer_tags_that_are_not_one_run_per_layer_in_order() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![2])).unwrap();
    let first = {
        let _layer = b.layer_scope(0);
        b.unary(crate::op::ElementwiseUnOp::Neg, x).unwrap()
    };
    let second = {
        let _layer = b.layer_scope(1);
        b.unary(crate::op::ElementwiseUnOp::Neg, first).unwrap()
    };
    let mut graph = b.finish(second).unwrap().into_draft();
    crate::test_support::verdict(&graph).expect("layers 0 then 1 are in order");
    // Layer 1 first, then layer 0: layer 0's equation follows a later layer's.
    graph.eqns_mut()[0].layer = Some(LayerIndex(1));
    graph.eqns_mut()[1].layer = Some(LayerIndex(0));
    assert_eq!(
        crate::test_support::verdict(&graph),
        Err(GraphValidationError::LayerOrder(LayerOrderError {
            equation: 1,
            layer: 0,
            previous: 1,
        }))
    );
    // A stage graph that starts at a later layer, or holds an untagged equation between two layers'
    // equations, is valid.
    graph.eqns_mut()[0].layer = Some(LayerIndex(3));
    graph.eqns_mut()[1].layer = None;
    crate::test_support::verdict(&graph)
        .expect("a later first layer and an untagged equation are valid");
}

#[test]
fn validate_rejects_positional_axis_out_of_range_for_rank() {
    let b = Builder::for_tests();
    let state = b
        .state_input(
            "state",
            TensorType::f32(vec![1, 2, 3, 4]),
            StateRole::Positional { axis: 4 },
        )
        .unwrap();
    let output = b.constant("output", TensorType::f32(vec![1])).unwrap();
    let refused = b.finish(crate::Outputs::new(output).with_state(&[(state, state)]));

    assert_eq!(
        refused.err(),
        Some(crate::BuilderError::from(EditError::Invalid(
            GraphValidationError::StateRoleAxis {
                value: state.id(),
                axis: 4,
                rank: 4,
            }
        )))
    );
}

#[test]
fn validate_rejects_blocked_axis_out_of_range_for_rank() {
    let b = Builder::for_tests();
    let state = b
        .state_input(
            "state",
            TensorType::f32(vec![1, 2, 3, 4]),
            StateRole::Blocked {
                axis: 4,
                ratio: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let output = b.constant("output", TensorType::f32(vec![1])).unwrap();
    let refused = b.finish(crate::Outputs::new(output).with_state(&[(state, state)]));

    assert_eq!(
        refused.err(),
        Some(crate::BuilderError::from(EditError::Invalid(
            GraphValidationError::StateRoleAxis {
                value: state.id(),
                axis: 4,
                rank: 4,
            }
        )))
    );
}

#[test]
fn state_role_blocked_policy_pools_by_sequence_and_marks_seq_tokens_with_stale_hidden() {
    let blocked = StateRole::Blocked {
        axis: 2,
        ratio: NonZeroU32::new(32).unwrap(),
    }
    .policy();
    assert_eq!(
        blocked,
        crate::StatePolicy {
            rows: crate::StateRows::PoolSeqs,
            rollback: false,
            handoff: false,
            stale_hidden: true,
            host_written: false,
            seq_tokens: true,
        }
    );
    assert!(!StateRole::Positional { axis: 0 }.policy().seq_tokens);
    assert!(!StateRole::Positional { axis: 2 }.policy().seq_tokens);
    assert!(StateRole::Recurrent.policy().seq_tokens);
    assert!(!StateRole::Handoff.policy().seq_tokens);
    assert!(!StateRole::Sampler.policy().seq_tokens);
    assert!(!StateRole::BlockTable.policy().seq_tokens);
}

#[test]
fn validate_rejects_out_of_range_eqn_output_without_panicking() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, x, x).unwrap();
    let mut g = b.finish(out).unwrap().into_draft();
    // Corrupt an equation's output id to point past the value table. validate() must return an Err, not panic on
    // the out-of-bounds `self.values[eqn.out]` index.
    let bad = ValueId::from_index(g.values().len() + 5).unwrap();
    g.eqns_mut().last_mut().unwrap().out = bad;
    assert_eq!(
        crate::test_support::verdict(&g),
        Err(GraphValidationError::EquationOutputOutOfRange {
            equation: 0,
            operation: "mul".into(),
            value: bad,
            value_count: g.values().len(),
        })
    );
}

#[test]
fn validate_rejects_a_duplicate_ssa_producer() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
    let internal = b.binary(ElementwiseBinOp::Mul, x, x).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, internal, internal).unwrap();
    let mut g = b.finish(out).unwrap().into_draft();
    let first = g.eqns()[0].clone();
    g.eqns_mut().push(first);

    assert!(matches!(
        crate::test_support::verdict(&g),
        Err(GraphValidationError::EquationOutputRedefined {
            equation: 2,
            value,
            ..
        }) if value == internal.id()
    ));
}

#[test]
fn validate_rejects_state_const_missing_from_input_binders() {
    let b = Builder::for_tests();
    let state = b
        .state_input(
            "state",
            TensorType::new(vec![2, 5], DType::E4M3FN),
            StateRole::Recurrent,
        )
        .unwrap();
    let replacement = b
        .constant("replacement", TensorType::new(vec![2, 5], DType::E4M3FN))
        .unwrap();
    let mut g = b
        .finish(crate::Outputs::new(replacement).with_state(&[(state, replacement)]))
        .unwrap()
        .into_draft();
    g.inputs_mut().retain(|&id| id != state.id());

    assert_eq!(
        crate::test_support::verdict(&g),
        Err(GraphValidationError::ConstNotInput { value: state.id() })
    );
}

#[test]
fn validate_preserves_literal_first_binary_contract() {
    let b = Builder::for_tests();
    let float = b.constant("float", TensorType::f32(vec![2])).unwrap();
    let out = b
        .binary_scalar(ElementwiseBinOp::Add, float, Scalar::F32(1.0))
        .unwrap();
    let mut g = b.finish(out).unwrap().into_draft();
    g.eqns_mut()[0].inputs.swap(0, 1);
    // Card 149 deliberately makes literal-first Binary graph-valid. Consumers with a narrower operand
    // grammar must reject it locally without changing Graph's general validity contract.
    g.values_mut()[out.id()].aval = OpKind::Binary(ElementwiseBinOp::Add)
        .infer(&[Scalar::F32(1.0).ty(), TensorType::f32(vec![2])])
        .unwrap();
    crate::test_support::verdict(&g).expect("literal-first Binary remains graph-valid");
}

/// POOT-1301 SC-001: a matmul's stored output is exactly what `infer` returns, with no widening exemption: a
/// BF16 matmul whose output is declared F32 is refused.
#[test]
fn validate_holds_a_matmul_to_the_inferred_dtype() {
    let b = Builder::for_tests();
    let a = b
        .constant("a", TensorType::new(vec![2, 3], DType::BF16))
        .unwrap();
    let w = b
        .constant("w", TensorType::new(vec![3, 4], DType::BF16))
        .unwrap();
    let out = b.matmul(a, w).unwrap();
    let mut g = b.finish(out).unwrap().into_draft();
    let inferred = g.values()[out.id()].aval.clone();
    assert_eq!(inferred.dtype, DType::BF16);
    let widened = TensorType::new(inferred.shape.clone(), DType::F32);
    g.values_mut()[out.id()].aval = widened.clone();
    assert_eq!(
        crate::test_support::verdict(&g),
        Err(GraphValidationError::EquationOutputTypeMismatch {
            equation: 0,
            operation: "matmul".into(),
            stored: widened.clone(),
            inferred,
        })
    );
}

#[test]
fn validate_rejects_mismatched_binary_value_operands_including_scalars() {
    let b = Builder::for_tests();
    let float = b.constant("float", TensorType::scalar(DType::F32)).unwrap();
    let int = b.constant("int", TensorType::scalar(DType::I32)).unwrap();
    let out = b
        .binary_scalar(ElementwiseBinOp::Add, float, Scalar::F32(1.0))
        .unwrap();
    let mut g = b.finish(out).unwrap().into_draft();
    g.eqns_mut()[0].inputs = vec![Atom::Value(float.id()), Atom::Value(int.id())];

    assert_eq!(
        crate::test_support::verdict(&g),
        Err(GraphValidationError::EquationInference {
            equation: 0,
            operation: "add".into(),
            source: crate::error::ShapeError::Dtype {
                a: TensorType::scalar(DType::F32),
                b: TensorType::scalar(DType::I32),
            },
        })
    );
}

/// Card 529 (R466-011, SC-001): `infer` rejects `Add` on a packed (I8) or storage-only (E4M3FN)
/// operand pair, so `Graph::validate` (which calls `infer` on every eqn) does too. Both operands
/// share a dtype here, so the binary dtype-agreement rule never fires; this is `infer`'s
/// own arithmetic-class rejection at work. The baseline (before Card 529) accepted this graph.
#[test]
fn validate_rejects_arithmetic_on_a_packed_or_storage_only_dtype() {
    for dtype in [DType::I8, DType::E4M3FN] {
        let b = Builder::for_tests();
        let float = b.constant("float", TensorType::f32(vec![2])).unwrap();
        let packed = b
            .constant("packed", TensorType::new(vec![2], dtype))
            .unwrap();
        let out = b
            .binary_scalar(ElementwiseBinOp::Add, float, Scalar::F32(1.0))
            .unwrap();
        let mut g = b.finish(out).unwrap().into_draft();
        g.eqns_mut()[0].inputs = vec![Atom::Value(packed.id()), Atom::Value(packed.id())];

        assert_eq!(
            crate::test_support::verdict(&g),
            Err(GraphValidationError::EquationInference {
                equation: 0,
                operation: "add".into(),
                source: crate::error::ShapeError::DtypeOp {
                    op: "Binary",
                    dtype
                },
            }),
            "{dtype:?}"
        );
    }
}

/// Card 528b (R466-013), SC-001. Two graphs built by the identical deterministic call
/// sequence key their `Token` input equal; a graph differing in one role (`Pos` instead of
/// `Token`) keys differently. Asserted on `Graph::input_key`, never on the two graphs' raw
/// `ValueId`s (which coincide below only because both graphs allocate their first value at id
/// 0 - an allocator fact, not a role fact).
///
/// Mutation (observed red, then reverted): `Graph::input_key` changed to
/// `Some(InputKey::Const(format!("v{id}")))` unconditionally, ignoring `meta.storage` -
/// identity by `ValueId` (and its `Debug`-ish rendering) instead of by role. `g1`'s `Token`
/// key and `g3`'s `Pos` key both became `Some(Const("v0"))` at the shared id 0, so the
/// "differing role" assertion failed: `assertion \`left != right\` failed: a graph differing
/// in one role must key differently, even at the same ValueId` (`left`/`right`:
/// `Some(Const("v0"))`). Restored, re-run green.
#[test]
fn input_key_is_structured_not_debug_formatted_and_not_by_value_id() {
    let token_graph = || {
        let b = Builder::for_tests();
        let t = b.slot(Slot::Token, TensorType::scalar(DType::I32)).unwrap();
        b.finish(t).unwrap()
    };
    let g1 = token_graph();
    let g2 = token_graph();
    let token_id = g1.slots[0].0;
    assert_eq!(
        token_id, g2.slots[0].0,
        "both graphs allocate their Token slot at the same id; the key assertion below must not \
             be able to pass merely because the ids happen to coincide"
    );
    assert_eq!(
        g1.input_key(token_id),
        g2.input_key(token_id),
        "two graphs built the same way must key their Token input equal"
    );

    let b = Builder::for_tests();
    let p = b.slot(Slot::Pos, TensorType::scalar(DType::I32)).unwrap();
    let g3 = b.finish(p).unwrap();
    assert_eq!(
        g3.slots[0].0, token_id,
        "same allocated id, a different role"
    );
    assert_ne!(
        g1.input_key(token_id),
        g3.input_key(token_id),
        "a graph differing in one role must key differently, even at the same ValueId"
    );
}

/// Card 528b (R466-013), SC-001. `Builder::slot_named` lets one graph hold several inputs of
/// the same `Slot` kind (for example, one per-layer slot table per MoE layer); the structured key
/// must tell them apart by their typed tag, not collapse them to their shared role.
///
/// Mutation (observed red, then reverted): `Graph::input_key`'s `Storage::Slot` arm changed to
/// `Some(InputKey::Slot(SlotKey::new(role, None)))` unconditionally, discarding the parsed tag.
/// `key0 == key1` fails (`assertion \`left != right\` failed`, both sides sharing `tag: None`).
/// Restored, re-run green.
#[test]
fn input_key_distinguishes_same_role_tagged_slots() {
    let b = Builder::for_tests();
    let layer0 = b
        .slot_named(
            Slot::Owned(POOL_MAP),
            "layer_0",
            TensorType::new(vec![4], DType::I32),
        )
        .unwrap();
    let layer1 = b
        .slot_named(
            Slot::Owned(POOL_MAP),
            "layer_1",
            TensorType::new(vec![4], DType::I32),
        )
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, layer0, layer0).unwrap();
    let g = b.finish(out).unwrap();

    let key0 = g.input_key(layer0.id()).expect("declared slot input");
    let key1 = g.input_key(layer1.id()).expect("declared slot input");
    assert_ne!(
        key0, key1,
        "same role, different Builder::slot_named tag, must key differently"
    );
}

/// POOT-1301: a keyed slot and a mapped weight have no name beside their identity: the name is derived from
/// the key or the reference, so the two cannot disagree, and renaming one is refused rather than leaving the
/// typed identity pointing at a different spelling. A plain named value renames freely.
///
/// Mutation: make `ValueMeta::rename` replace the identity of a keyed slot with the new name; the first
/// refusal assertion goes red.
#[test]
fn a_typed_identity_has_no_name_beside_it() {
    use poot_weights::{WeightId, WeightRole};

    let b = Builder::for_tests();
    let layer0 = b
        .slot_named(
            Slot::Owned(POOL_MAP),
            "layer_0",
            TensorType::new(vec![4], DType::I32),
        )
        .unwrap();
    let weight = crate::WeightRef::whole(WeightId::model(WeightRole::Head));
    let head = b.weight(weight, TensorType::f32(vec![4])).unwrap();
    let plain = b.constant("plain", TensorType::f32(vec![4])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, head, plain).unwrap();
    let mut g = b.finish(out).unwrap().into_draft();

    let slot = g.values_mut()[layer0.id()].clone();
    let key = slot
        .slot_key()
        .expect("a declared slot has its key")
        .clone();
    assert_eq!(slot.name().as_deref(), Some(key.to_string().as_str()));
    let mut renamed = slot;
    assert_eq!(
        renamed.rename("elsewhere"),
        Err(RenameError { kind: "slot" })
    );
    assert_eq!(renamed.slot_key(), Some(&key));

    let mut head = g.values_mut()[head.id()].clone();
    assert_eq!(head.name().as_deref(), Some(weight.name().as_str()));
    assert_eq!(
        head.rename("elsewhere"),
        Err(RenameError { kind: "weight" })
    );
    assert_eq!(head.weight(), Some(weight));

    let mut plain = g.values_mut()[plain.id()].clone();
    assert_eq!(plain.rename("renamed"), Ok(()));
    assert_eq!(plain.name().as_deref(), Some("renamed"));
}

/// SC-003 (POOT-1251): materializing a computed constant that has no exact value is the typed error typing
/// raises, never a panic. Mutation: replace the `?` after `check_iota` in `ComputedConst::tensor` with
/// `.expect("typing checked it")`; this row panics.
#[test]
fn an_iota_with_no_exact_range_is_an_error_not_a_panic() {
    use crate::error::ShapeError;
    for (len, dtype) in [
        (4, DType::F16),
        ((1 << f32::MANTISSA_DIGITS) + 1, DType::F32),
        (i32::MAX as usize + 1, DType::I32),
    ] {
        let refused = crate::ComputedConst::Iota { len, dtype }.tensor();
        assert!(
            matches!(&refused, Err(ShapeError::IotaRange { len: l, dtype: d }) if *l == len && *d == dtype),
            "{len} {dtype:?}: {refused:?}"
        );
    }
    let range = crate::ComputedConst::Iota {
        len: 3,
        dtype: DType::I32,
    };
    assert_eq!(
        range.tensor().expect("an exact range").as_i32(),
        Some(&[0, 1, 2][..])
    );
}
