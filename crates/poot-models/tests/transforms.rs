//! Integration of `poot-graph-ir`'s graph transforms with a real model graph. These live here rather than in
//! `poot-graph-ir` because they need a model tracer, which depends on the IR crate.

use poot_tensor::DType;
use std::collections::HashMap;

use poot_eval::{EvalError, EvalOptions, Value, eval};
use poot_graph_ir::{
    Atom, ElementwiseBinOp, Eqn, ExecutionValidationFailure, Graph, MAX_VALIDATION_PACKET_BYTES,
    OpKind, Storage, ValidationId, ValueId, ValueMeta, ValueTable,
};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::test_support::dense::{Dense, Family, step};
use poot_tensor::HostTensor;

/// A tiny qwen2 decode graph: `layers` layers over a cache of `cap` positions.
fn qwen2_decode(dense: &Dense, cap: usize) -> Graph {
    dense
        .f32_model()
        .model
        .trace(
            &StepSpec::step(step(1, 1, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .expect("the qwen2 decode traces")
}

/// The qwen2 decode the transform rows run over: repeated layers, so CSE has work.
fn deep_qwen2_decode() -> Graph {
    qwen2_decode(
        &Dense::new(Family::Qwen2)
            .vocab(32)
            .dims(32, 64, 4)
            .heads(4, 2)
            .max_positions(16),
        9,
    )
}

fn compiled(g: &Graph) -> Graph {
    poot_graph_plan::test_support::compiled_graph(
        g,
        poot_target::Backend::SpirvVulkan,
        &poot_test_util::device_caps::wgpu_rdna3_igpu(),
        poot_graph_ir::MatmulPrecision::Exact,
    )
    .expect("compile qwen2 decode graph")
}

#[test]
fn cse_shrinks_qwen2_and_stays_valid() {
    let g = deep_qwen2_decode();
    let c = compiled(&g);
    assert!(
        c.eqns().len() < g.eqns().len(),
        "compile should remove eqns: {} -> {}",
        g.eqns().len(),
        c.eqns().len()
    );
    // output type unchanged.
    assert_eq!(c.aval(c.result()).shape, g.aval(g.result()).shape);
}

#[test]
fn cse_is_idempotent_on_qwen2() {
    let g = deep_qwen2_decode();
    let c1 = compiled(&g);
    let c2 = compiled(&c1);
    assert_eq!(c1.eqns().len(), c2.eqns().len());
}

#[test]
fn dce_keeps_qwen2_valid() {
    let g = deep_qwen2_decode();
    let d = compiled(&g);
    assert_eq!(d.aval(d.result()).shape, g.aval(g.result()).shape);
}

#[test]
fn qwen2_value_preserving_transforms_keep_validation_bits() {
    let traced = qwen2_decode(
        &Dense::new(Family::Qwen2)
            .vocab(16)
            .dims(8, 16, 1)
            .heads(2, 2)
            .head_dim(4)
            .max_positions(8),
        2,
    );

    // Canonical count witnesses downstream of a real MatMul: `obs = (h >= h)` is 1.0 for finite `h` (a canonical
    // observation); `exact = obs - obs` is 0.0; `fused = exact * obs` is a single-use pointwise consumer that fusion
    // would absorb `exact` into unless validation roots are pinned; `duplicate = obs - obs` is a structural duplicate
    // CSE must remap; `failing = obs + obs` is a nonzero witness declared by a second graph so the reported failure
    // pins real nonzero bits across transforms.
    let h = traced
        .eqns()
        .iter()
        .filter(|eqn| {
            matches!(
                eqn.op,
                OpKind::MatMul { .. } | OpKind::ContractionEpilogue { .. }
            )
        })
        .map(|eqn| eqn.out)
        .filter(|&value| traced.aval(value).dtype == DType::F32)
        .min_by_key(|&value| traced.aval(value).numel())
        .expect("tiny qwen2 decode has an F32 matmul output");
    let lanes = traced.aval(h).numel();
    assert!(
        (1..=MAX_VALIDATION_PACKET_BYTES / 16).contains(&lanes),
        "four witnesses of {lanes} lanes must fit the packet"
    );
    let h_aval = traced.aval(h).clone();
    let first_new = traced.values().next_id().expect("the table has room");
    // The five new equations, appended in order; each result is the next value id.
    let (obs, exact, fused, duplicate, failing) = (
        first_new,
        ValueId::new(first_new.index() as u32 + 1),
        ValueId::new(first_new.index() as u32 + 2),
        ValueId::new(first_new.index() as u32 + 3),
        ValueId::new(first_new.index() as u32 + 4),
    );
    let appended = [
        (ElementwiseBinOp::Ge, h, h, obs),
        (ElementwiseBinOp::Sub, obs, obs, exact),
        (ElementwiseBinOp::Mul, exact, obs, fused),
        (ElementwiseBinOp::Sub, obs, obs, duplicate),
        (ElementwiseBinOp::Add, obs, obs, failing),
    ];
    let with_equations = |graph: &Graph| -> poot_graph_ir::GraphEdit {
        let mut draft = poot_graph_ir::GraphEdit::new();
        draft.copy_tables_from(graph);
        draft.set_result(graph.result());
        for (input, next) in graph.state() {
            draft.push_state(input, next);
        }
        for &(op, left, right, out) in &appended {
            let id = draft.push_value(ValueMeta::new(h_aval.clone(), Storage::Device, None));
            assert_eq!(id, out, "the appended ids are consecutive");
            draft.push_eqn(Eqn {
                op: OpKind::Binary(op),
                inputs: vec![Atom::Value(left), Atom::Value(right)],
                out,
                layer: None,
            });
        }
        draft
    };
    let passing = [
        (ValidationId(31), "exact", exact),
        (ValidationId(32), "fused", fused),
        (ValidationId(33), "duplicate", duplicate),
    ];
    let declare = |entries: &[(ValidationId, &str, ValueId)]| -> Graph {
        let mut draft = with_equations(&traced);
        for &(id, name, value) in entries {
            draft.push_witness(id, name, value);
        }
        draft.commit().expect("the witnessed graph is well formed")
    };
    let failing_graph =
        declare(&[&passing[..], &[(ValidationId(34), "failing", failing)]].concat());
    let graph = declare(&passing);

    let inputs: HashMap<ValueId, HostTensor> = graph
        .inputs()
        .iter()
        .map(|&value| {
            let shape = graph.aval(value).shape.clone();
            let is_slot = matches!(graph.meta(value).storage, Storage::Slot(_));
            let tensor = if graph.aval(value).dtype == DType::I32 {
                let ints = if is_slot {
                    vec![0i32; graph.aval(value).numel()]
                } else {
                    (0..graph.aval(value).numel())
                        .map(|lane| ((value.index().wrapping_mul(17) + lane * 13) % 11) as i32 - 5)
                        .collect()
                };
                HostTensor::i32(shape, ints)
            } else {
                let data = if is_slot {
                    vec![0.0; graph.aval(value).numel()]
                } else {
                    (0..graph.aval(value).numel())
                        .map(|lane| {
                            let centered =
                                ((value.index().wrapping_mul(17) + lane * 13) % 11) as f32 - 5.0;
                            centered * 0.01
                        })
                        .collect()
                };
                HostTensor::f32(shape, data)
            };
            (value, tensor)
        })
        .collect();

    fn bind_inputs(
        graph: &Graph,
        inputs: &HashMap<ValueId, HostTensor>,
    ) -> HashMap<ValueId, Value> {
        let mut bound: HashMap<ValueId, Value> =
            inputs.iter().map(|(&k, v)| (k, v.clone().into())).collect();
        for &id in graph.inputs() {
            if let Storage::Computed(computed) = graph.meta(id).storage {
                bound
                    .entry(id)
                    .or_insert_with(|| computed.tensor().expect("computed constant").into());
            }
        }
        bound
    }

    fn execution_snapshot(
        graph: &Graph,
        inputs: &HashMap<ValueId, HostTensor>,
    ) -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
        let inputs_v = bind_inputs(graph, inputs);
        let result = eval(graph, &inputs_v, EvalOptions::default().keep_environment())
            .expect("validation-bearing graph evaluates");
        let environment: ValueTable<Option<HostTensor>> = result
            .environment
            .expect("keep_environment was set")
            .into_iter()
            .map(|slot| slot.map(|v| v.into_host().expect("dense environment slot")))
            .collect();
        let packet = graph
            .witnesses()
            .flat_map(|validation| {
                environment[validation.value]
                    .as_ref()
                    .expect("validation result is materialized")
                    .as_f32()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
            })
            .collect();
        let primary = result.output.into_host().expect("dense primary output");
        let state: Vec<HostTensor> = result
            .state
            .into_iter()
            .map(|v| v.into_host().expect("dense state"))
            .collect();
        (
            primary
                .as_f32()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect(),
            packet,
            state
                .iter()
                .map(|tensor| {
                    tensor
                        .as_f32()
                        .unwrap()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect()
                })
                .collect(),
        )
    }

    let expected = execution_snapshot(&graph, &inputs);
    let failure = |graph: &Graph| -> ExecutionValidationFailure {
        let inputs_v = bind_inputs(graph, &inputs);
        match eval(graph, &inputs_v, EvalOptions::default()) {
            Err(EvalError::Validation(failure)) => failure,
            other => panic!("expected a validation failure, got {other:?}"),
        }
    };
    let expected_failure = failure(&failing_graph);
    assert_eq!(expected_failure.id, ValidationId(34));
    assert_ne!(
        expected_failure.observed_bits & 0x7fff_ffff,
        0,
        "the failing witness must report nonzero bits"
    );
    let transformed = compiled(&graph);
    assert_eq!(
        poot_graph_ir::ValidationPacketLayout::for_graph(&transformed),
        poot_graph_ir::ValidationPacketLayout::for_graph(&graph),
        "compile changed the canonical packet layout"
    );
    assert_eq!(
        execution_snapshot(&transformed, &inputs),
        expected,
        "compile changed primary values, validation bits, or state"
    );
    assert_eq!(
        failure(&compiled(&failing_graph)),
        expected_failure,
        "compile changed the reported validation failure"
    );
    assert_eq!(
        transformed.witnesses().nth(2).unwrap().value,
        exact,
        "compile's CSE must remap the duplicate witness to its canonical producer"
    );
}
