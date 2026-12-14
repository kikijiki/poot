//! Numerical legality through the production compiler and the existing primitive oracle.

use poot_tensor::DType;
use std::collections::HashMap;

use crate::passes::test_only::canonicalize;
use crate::{CompileOptions, Target, compile};
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, OpKind, Scalar, StateRole, TensorType,
    ValueId, ValueTable,
};
use poot_target::{Backend, DeviceCaps};
use poot_tensor::HostTensor;

/// Card 554d: `eval`'s full environment, dense at every slot this suite ever reads
/// back, inlined at each call site below rather than kept behind a renamed `eval_all` shim - the
/// deleted convenience's call shape (`env[value_id]` as `&Tensor`), rebuilt from
/// `eval(..).environment` plus `Value::into_dense`.
/// Bitwise corner corpora and literal-shape assertions hold under the exact lowering, never the narrow default.
const OPTIONS: CompileOptions = CompileOptions::new(crate::CompileLimits::STANDARD)
    .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

fn target(backend: Backend) -> Target {
    Target::Gpu {
        backend,
        caps: match backend {
            Backend::SpirvVulkan => poot_test_util::device_caps::wgpu_rdna3_igpu(),
            Backend::Nvptx => DeviceCaps::ptx_default(),
            Backend::AmdGcn(_) => DeviceCaps::rocm_default(),
        },
    }
}

/// Compare every word of every published result, including both carried-state buffers. A NaN is
/// never accepted as numerical parity. Non-finite input semantics have separate classification tests.
fn assert_observables(graph: &Graph, transformed: &Graph, inputs: &HashMap<ValueId, HostTensor>) {
    let values: HashMap<ValueId, Value> = inputs
        .iter()
        .map(|(&k, v)| (k, Value::from(v.clone())))
        .collect();
    let before: ValueTable<Option<HostTensor>> =
        eval(graph, &values, EvalOptions::default().keep_environment())
            .expect("primitive oracle")
            .environment
            .unwrap()
            .into_iter()
            .map(|v| v.map(|v| v.into_host().unwrap()))
            .collect();
    let after: ValueTable<Option<HostTensor>> = eval(
        transformed,
        &values,
        EvalOptions::default().keep_environment(),
    )
    .expect("transformed oracle")
    .environment
    .unwrap()
    .into_iter()
    .map(|v| v.map(|v| v.into_host().unwrap()))
    .collect();
    let roots: Vec<_> = graph.liveness_roots().collect();
    let mapped: Vec<_> = transformed.liveness_roots().collect();
    assert_eq!(roots.len(), mapped.len(), "all outputs and states survive");
    for (root, mapped) in roots.into_iter().zip(mapped) {
        assert_eq!(
            graph.aval(root),
            transformed.aval(mapped),
            "result dtype and shape"
        );
        let a = before[root].as_ref().expect("primitive result");
        let b = after[mapped].as_ref().expect("transformed result");
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.as_f32().unwrap().len(), b.as_f32().unwrap().len());
        for (index, (&a, &b)) in a
            .as_f32()
            .unwrap()
            .iter()
            .zip(b.as_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                !a.is_nan() && !b.is_nan(),
                "NaN at result {root}, word {index}"
            );
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "result {root}, word {index}: {a} -> {b}"
            );
        }
    }
}

fn with_states(b: Builder, output: poot_graph_ir::Traced) -> Graph {
    let ty = b.aval(output).unwrap();
    let first = b
        .state_input("first", ty.clone(), StateRole::Recurrent)
        .unwrap();
    let second = b.state_input("second", ty, StateRole::Recurrent).unwrap();
    let next_first = b.binary(ElementwiseBinOp::Add, output, first).unwrap();
    let next_second = b.binary(ElementwiseBinOp::Sub, second, output).unwrap();
    b.finish(
        poot_graph_ir::Outputs::new(output)
            .with_state(&[(first, next_first), (second, next_second)]),
    )
    .unwrap()
}

fn bind_states(graph: &Graph, inputs: &mut HashMap<ValueId, HostTensor>) {
    for (index, pair) in graph.state_pairs().enumerate() {
        let shape = graph.aval(pair.input).shape.clone();
        let count = shape.iter().product();
        inputs.insert(
            pair.input,
            HostTensor::f32(shape, vec![index as f32 + 2.0; count]),
        );
    }
}

#[test]
fn finite_scaled_contraction_survives_compile() {
    // The preserved review reproduction, unchanged in size and arithmetic.
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32([1, 1])).unwrap();
    let w = b.constant("w", TensorType::f32([1, 1])).unwrap();
    let scaled = b
        .binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(1.0e-30))
        .unwrap();
    let output = b.matmul(scaled, w).unwrap();
    let graph = with_states(b, output);
    let mut inputs = HashMap::from([
        (x.id(), HostTensor::f32(vec![1, 1], vec![1.0e30])),
        (w.id(), HostTensor::f32(vec![1, 1], vec![1.0e30])),
    ]);
    bind_states(&graph, &mut inputs);
    let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
    let values: HashMap<ValueId, Value> = inputs
        .iter()
        .map(|(&k, v)| (k, Value::from(v.clone())))
        .collect();
    let original: ValueTable<Option<HostTensor>> =
        eval(&graph, &values, EvalOptions::default().keep_environment())
            .unwrap()
            .environment
            .unwrap()
            .into_iter()
            .map(|v| v.map(|v| v.into_host().unwrap()))
            .collect();
    let compiled: ValueTable<Option<HostTensor>> = eval(
        program.graph(),
        &values,
        EvalOptions::default().keep_environment(),
    )
    .unwrap()
    .environment
    .unwrap()
    .into_iter()
    .map(|v| v.map(|v| v.into_host().unwrap()))
    .collect();
    let original = &original[graph.result()].as_ref().unwrap().as_f32().unwrap();
    let compiled = &compiled[program.graph().result()]
        .as_ref()
        .unwrap()
        .as_f32()
        .unwrap();
    println!("original={original:?} compiled={compiled:?}");
    assert_eq!(original[0].to_bits(), 1e30f32.to_bits());
    assert!(
        compiled[0].is_finite(),
        "compiler changed finite result to infinity"
    );
    assert_observables(&graph, program.graph(), &inputs);
}

#[test]
fn scalar_contraction_corner_corpus_is_bitwise() {
    let cases = [
        ("overflow", vec![1e30, 1e30], vec![1e30, -1e30], 1e-30),
        ("underflow lhs", vec![1e-30, 0.0], vec![1e30, 1e30], 1e-20),
        ("underflow rhs", vec![1e30, 1e30], vec![1e-30, 0.0], 1e-20),
        ("cancellation", vec![1.0000001, -1.0], vec![1.0, 1.0], 3.0),
        ("signed zero", vec![0.0, -0.0], vec![1.0, 1.0], -1.0),
        (
            "subnormal",
            vec![f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
            vec![1.0, 0.5],
            0.5,
        ),
        (
            "identity",
            vec![f32::from_bits(1), -0.0],
            vec![1.0, -1.0],
            1.0,
        ),
    ];
    for (name, x_data, w_data, scale) in cases {
        for scale_rhs in [false, true] {
            let b = Builder::for_tests();
            let x = b.constant("x", TensorType::f32([2, 2])).unwrap();
            let w = b.constant("w", TensorType::f32([2, 2])).unwrap();
            let scaled = b
                .binary_scalar(
                    ElementwiseBinOp::Mul,
                    if scale_rhs { w } else { x },
                    Scalar::F32(scale),
                )
                .unwrap();
            let result = if scale_rhs {
                b.matmul(x, scaled).unwrap()
            } else {
                b.matmul(scaled, w).unwrap()
            };
            let graph = with_states(b, result);
            let mut inputs = HashMap::from([
                (x.id(), HostTensor::f32(vec![2, 2], x_data.repeat(2))),
                (
                    w.id(),
                    HostTensor::f32(vec![2, 2], vec![w_data[0], w_data[0], w_data[1], w_data[1]]),
                ),
            ]);
            bind_states(&graph, &mut inputs);
            println!("case={name}, scale_rhs={scale_rhs}");
            assert_observables(&graph, &canonicalize(&graph).unwrap(), &inputs);
            let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
            assert_observables(&graph, program.graph(), &inputs);
        }
    }
}

#[test]
fn reciprocal_rounding_is_not_division() {
    let b = Builder::for_tests();
    let a = b.constant("a", TensorType::f32([4])).unwrap();
    let d = b.constant("d", TensorType::f32([4])).unwrap();
    let reciprocal = b.unary(ElementwiseUnOp::Recip, d).unwrap();
    let output = b.binary(ElementwiseBinOp::Mul, a, reciprocal).unwrap();
    let graph = with_states(b, output);
    let mut inputs = HashMap::from([
        (a.id(), HostTensor::f32(vec![4], vec![3.0, -3.0, 0.0, -0.0])),
        (d.id(), HostTensor::f32(vec![4], vec![7.0, 7.0, -3.0, -3.0])),
    ]);
    bind_states(&graph, &mut inputs);
    let values: HashMap<ValueId, Value> = inputs
        .iter()
        .map(|(&k, v)| (k, Value::from(v.clone())))
        .collect();
    let before: ValueTable<Option<HostTensor>> =
        eval(&graph, &values, EvalOptions::default().keep_environment())
            .unwrap()
            .environment
            .unwrap()
            .into_iter()
            .map(|v| v.map(|v| v.into_host().unwrap()))
            .collect();
    assert_ne!(
        before[output.id()].as_ref().unwrap().as_f32().unwrap()[0].to_bits(),
        (3.0f32 / 7.0).to_bits(),
        "the pinned reciprocal counterexample must distinguish division"
    );
    assert_observables(&graph, &canonicalize(&graph).unwrap(), &inputs);
    let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
    assert_observables(&graph, program.graph(), &inputs);
}

#[test]
fn narrow_contraction_rounds_before_fused_epilogue() {
    for (dtype, half_ulp) in [(DType::BF16, 1.0 / 256.0), (DType::F16, 1.0 / 2048.0)] {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32([2, 2])).unwrap();
        let w = b.constant("w", TensorType::f32([2, 2])).unwrap();
        let nx = b.cast(x, dtype).unwrap();
        let nw = b.cast(w, dtype).unwrap();
        let product = b.matmul(nx, nw).unwrap();
        assert_eq!(
            b.aval(product).unwrap().dtype,
            dtype,
            "a real narrow contraction result"
        );
        let wide = b.cast(product, DType::F32).unwrap();
        let bias = b.constant("bias", TensorType::f32([2])).unwrap();
        let sum = b.binary(ElementwiseBinOp::Add, wide, bias).unwrap();
        let output = b
            .binary_scalar(ElementwiseBinOp::Mul, sum, Scalar::F32(1.0))
            .unwrap();
        let graph = with_states(b, output);
        let mut inputs = HashMap::from([
            (
                x.id(),
                HostTensor::f32(vec![2, 2], vec![1.0, 1.0, -1.0, -1.0]),
            ),
            (
                w.id(),
                HostTensor::f32(vec![2, 2], vec![1.0, 2.0, half_ulp, half_ulp * 2.0]),
            ),
            (bias.id(), HostTensor::f32(vec![2], vec![-1.0, -2.0])),
        ]);
        bind_states(&graph, &mut inputs);
        let program = compile(&graph, &target(Backend::Nvptx), &OPTIONS).unwrap();
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|eqn| matches!(eqn.op, OpKind::Fused(_))),
            "the real compiler must select the F32 epilogue region"
        );
        let values: HashMap<ValueId, Value> = inputs
            .iter()
            .map(|(&k, v)| (k, Value::from(v.clone())))
            .collect();
        let compiled: ValueTable<Option<HostTensor>> = eval(
            program.graph(),
            &values,
            EvalOptions::default().keep_environment(),
        )
        .unwrap()
        .environment
        .unwrap()
        .into_iter()
        .map(|v| v.map(|v| v.into_host().unwrap()))
        .collect();
        let actual = &compiled[program.graph().result()]
            .as_ref()
            .unwrap()
            .as_f32()
            .unwrap();
        println!("{dtype:?} narrow contraction epilogue={actual:?}");
        assert_eq!(
            actual,
            &[0.0, 0.0, -2.0, -4.0],
            "round 1 + half-ulp before adding -1"
        );
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|eqn| matches!(eqn.op, OpKind::MatMul { .. })
                    && program.graph().aval(eqn.out).dtype == dtype),
            "the contraction's narrow result remains a boundary"
        );
        assert_observables(&graph, program.graph(), &inputs);
    }
}

#[test]
fn explicit_narrow_casts_remain_between_contraction_and_epilogue() {
    for (dtype, half_ulp) in [(DType::BF16, 1.0 / 256.0), (DType::F16, 1.0 / 2048.0)] {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32([1, 2])).unwrap();
        let w = b.constant("w", TensorType::f32([2, 2])).unwrap();
        let product = b.matmul(x, w).unwrap();
        let narrow = b.cast(product, dtype).unwrap();
        let wide = b.cast(narrow, DType::F32).unwrap();
        let sum = b
            .binary_scalar(ElementwiseBinOp::Add, wide, Scalar::F32(-1.0))
            .unwrap();
        let output = b
            .binary_scalar(ElementwiseBinOp::Mul, sum, Scalar::F32(1.0))
            .unwrap();
        let graph = with_states(b, output);
        let mut inputs = HashMap::from([
            (x.id(), HostTensor::f32(vec![1, 2], vec![1.0, 1.0])),
            (
                w.id(),
                HostTensor::f32(vec![2, 2], vec![1.0, 1.0, half_ulp, half_ulp * 3.0]),
            ),
        ]);
        bind_states(&graph, &mut inputs);
        let program = compile(&graph, &target(Backend::Nvptx), &OPTIONS).unwrap();
        let values: HashMap<ValueId, Value> = inputs
            .iter()
            .map(|(&k, v)| (k, Value::from(v.clone())))
            .collect();
        let result: ValueTable<Option<HostTensor>> = eval(
            program.graph(),
            &values,
            EvalOptions::default().keep_environment(),
        )
        .unwrap()
        .environment
        .unwrap()
        .into_iter()
        .map(|v| v.map(|v| v.into_host().unwrap()))
        .collect();
        let actual = &result[program.graph().result()]
            .as_ref()
            .unwrap()
            .as_f32()
            .unwrap();
        println!("{dtype:?} explicit cast epilogue={actual:?}");
        assert_eq!(actual, &[0.0, half_ulp * 4.0]);
        assert_observables(&graph, program.graph(), &inputs);
    }
}

#[test]
fn nonfinite_inputs_keep_ieee_classification() {
    // This asserts defined IEEE classifications, not NaN equality or a device tolerance success.
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32([1, 2])).unwrap();
    let w = b.constant("w", TensorType::f32([2, 2])).unwrap();
    let scaled = b
        .binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.5))
        .unwrap();
    let output = b.matmul(scaled, w).unwrap();
    let graph = b.finish(output).unwrap();
    let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
    for data in [vec![f32::INFINITY, 1.0], vec![f32::NAN, 1.0]] {
        let inputs = HashMap::from([
            (x.id(), HostTensor::f32(vec![1, 2], data.clone())),
            (
                w.id(),
                HostTensor::f32(vec![2, 2], vec![1.0, 0.0, 1.0, 1.0]),
            ),
        ]);
        let values: HashMap<ValueId, Value> = inputs
            .iter()
            .map(|(&k, v)| (k, Value::from(v.clone())))
            .collect();
        for candidate in [&graph, &canonicalize(&graph).unwrap(), program.graph()] {
            let env: ValueTable<Option<HostTensor>> = eval(
                candidate,
                &values,
                EvalOptions::default().keep_environment(),
            )
            .unwrap()
            .environment
            .unwrap()
            .into_iter()
            .map(|v| v.map(|v| v.into_host().unwrap()))
            .collect();
            let actual = &env[candidate.result()].as_ref().unwrap().as_f32().unwrap();
            if data[0].is_infinite() {
                assert_eq!(actual[0], f32::INFINITY);
            } else {
                assert!(actual[0].is_nan());
            }
            assert!(actual[1].is_nan(), "zero times infinity/NaN stays NaN");
        }
    }
}

#[test]
fn legal_attention_regions_keep_selection_and_prescaled_query() {
    use poot_graph_ir::analysis::NumericalRewriteReason;
    use poot_graph_ir::{Atom, RedOp};

    for (name, prescale, reciprocal, commute) in [
        ("standard", false, false, false),
        ("commuted mask", false, false, true),
        ("prescaled query", true, false, false),
        ("reciprocal near-miss", false, true, false),
    ] {
        let b = Builder::for_tests();
        let q = b.constant("q", TensorType::f32([1, 2, 1, 4])).unwrap();
        let k = b.constant("k", TensorType::f32([1, 2, 3, 4])).unwrap();
        let v = b.constant("v", TensorType::f32([1, 2, 3, 4])).unwrap();
        let mask = b.constant("mask", TensorType::f32([1, 1, 1, 3])).unwrap();
        let query = if prescale {
            b.binary_scalar(ElementwiseBinOp::Mul, q, Scalar::F32(1e-30))
                .unwrap()
        } else {
            q
        };
        let kt = b.transpose(k, vec![0, 1, 3, 2]).unwrap();
        let qk = b.matmul(query, kt).unwrap();
        let scaled = if prescale {
            qk
        } else {
            b.binary_scalar(ElementwiseBinOp::Mul, qk, Scalar::F32(0.5))
                .unwrap()
        };
        let scores = if commute {
            b.binary(ElementwiseBinOp::Add, mask, scaled).unwrap()
        } else {
            b.binary(ElementwiseBinOp::Add, scaled, mask).unwrap()
        };
        let max = b.reduce(RedOp::Max, scores, 3, true).unwrap();
        let shifted = b.binary(ElementwiseBinOp::Sub, scores, max).unwrap();
        let exp = b.unary(ElementwiseUnOp::Exp, shifted).unwrap();
        let denom = b.reduce(RedOp::Sum, exp, 3, true).unwrap();
        let p = if reciprocal {
            let recip = b.unary(ElementwiseUnOp::Recip, denom).unwrap();
            b.binary(ElementwiseBinOp::Mul, exp, recip).unwrap()
        } else {
            b.binary(ElementwiseBinOp::Div, exp, denom).unwrap()
        };
        let output = b.matmul(p, v).unwrap();
        let graph = with_states(b, output);
        let mut inputs = HashMap::from([
            (
                q.id(),
                HostTensor::f32(
                    vec![1, 2, 1, 4],
                    if prescale {
                        vec![1e30; 8]
                    } else {
                        vec![0.25, -0.5, 0.75, 1.0, -0.75, 0.25, 1.25, -0.5]
                    },
                ),
            ),
            (
                k.id(),
                HostTensor::f32(
                    vec![1, 2, 3, 4],
                    (0..24)
                        .map(|i| {
                            if prescale {
                                (i % 3) as f32 * 1e30
                            } else {
                                (i as f32 - 11.0) * 0.125
                            }
                        })
                        .collect(),
                ),
            ),
            (
                v.id(),
                HostTensor::f32(
                    vec![1, 2, 3, 4],
                    (0..24).map(|i| (i as f32 - 12.0) * 0.2).collect(),
                ),
            ),
            (
                mask.id(),
                HostTensor::f32(vec![1, 1, 1, 3], vec![0.0, -0.125, 0.25]),
            ),
        ]);
        bind_states(&graph, &mut inputs);
        let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
        let flash: Vec<_> = program
            .graph()
            .eqns()
            .iter()
            .filter(|eqn| matches!(eqn.op, OpKind::Attention(_)))
            .collect();
        assert_eq!(
            flash.len(),
            usize::from(!reciprocal),
            "{name}: real compile region selection"
        );
        if prescale {
            assert!(
                matches!(flash[0].inputs[0], Atom::Value(id) if id == query.id()),
                "the fused kernel must consume the already-scaled query"
            );
            assert!(matches!(&flash[0].op, OpKind::Attention(attrs) if attrs.scale == 1.0));
        }
        if reciprocal {
            assert!(
                program
                    .numerical_declines()
                    .iter()
                    .any(|d| d.reason == NumericalRewriteReason::ReciprocalRounding)
            );
        }
        // The general "a reassociating pass publishes `Tier2Class::Reassociating`" mechanism (read
        // through `Program::numerics_class`) is covered in-crate by
        // `compile::tests::compile_publishes_the_class_of_the_passes_that_changed_the_graph`.
        println!(
            "{name}: flash regions={}, diagnostics={:?}",
            flash.len(),
            program.numerical_declines()
        );
        assert_observables(&graph, program.graph(), &inputs);
    }
}

#[test]
fn softcap_requires_the_exact_reciprocal_literal() {
    use poot_graph_ir::{Atom, ops::MaskedAttention, ops::masked_attention};
    let b = Builder::for_tests();
    let q = b.constant("q", TensorType::f32([1, 2, 3, 4])).unwrap();
    let k = b.constant("k", TensorType::f32([1, 2, 3, 4])).unwrap();
    let v = b.constant("v", TensorType::f32([1, 2, 3, 4])).unwrap();
    let mask = b.constant("mask", TensorType::f32([1, 1, 3, 3])).unwrap();
    let out = masked_attention(
        &b,
        MaskedAttention {
            attn_logit_softcap: Some(2.0),
            ..MaskedAttention::new(q, k, v, 1, 0.25, mask)
        },
    )
    .unwrap();
    let original = with_states(b, out);
    let mut inputs = HashMap::from([
        (
            q.id(),
            HostTensor::f32(
                vec![1, 2, 3, 4],
                (0..24).map(|i| (i as f32 * 0.31).sin()).collect(),
            ),
        ),
        (
            k.id(),
            HostTensor::f32(
                vec![1, 2, 3, 4],
                (0..24).map(|i| (i as f32 * 0.71).cos()).collect(),
            ),
        ),
        (
            v.id(),
            HostTensor::f32(
                vec![1, 2, 3, 4],
                (0..24).map(|i| i as f32 * 0.13 - 1.0).collect(),
            ),
        ),
        (mask.id(), HostTensor::f32(vec![1, 1, 3, 3], vec![0.0; 9])),
    ]);
    bind_states(&original, &mut inputs);
    for exact in [true, false] {
        let graph = if exact {
            original.clone()
        } else {
            let mut changed = 0;
            let perturbed =
                poot_graph_ir::test_support::graph_fixtures::derive(&original, |draft| {
                    draft.for_each_eqn_mut(|eqn| {
                        if matches!(eqn.op, OpKind::Binary(ElementwiseBinOp::Mul)) {
                            for operand in &mut eqn.inputs {
                                if matches!(operand, Atom::Lit(Scalar::F32(0.5))) {
                                    *operand = Atom::Lit(Scalar::F32(f32::from_bits(
                                        0.5f32.to_bits() + 1,
                                    )));
                                    changed += 1;
                                }
                            }
                        }
                    });
                })
                .unwrap();
            assert_eq!(changed, 1, "exactly the reciprocal is perturbed by one ULP");
            perturbed
        };
        let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
        let flash = program
            .graph()
            .eqns()
            .iter()
            .filter(|eqn| matches!(eqn.op, OpKind::Attention(_)))
            .count();
        assert_eq!(
            flash,
            usize::from(exact),
            "only the exact softcap composition is representable"
        );
        assert_observables(&graph, program.graph(), &inputs);
    }
}

fn underflow_before_contraction(scale_rhs: bool) {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32([2, 2])).unwrap();
    let w = b.constant("w", TensorType::f32([2, 2])).unwrap();
    let scaled = b
        .binary_scalar(
            ElementwiseBinOp::Mul,
            if scale_rhs { w } else { x },
            Scalar::F32(1e-20),
        )
        .unwrap();
    let output = if scale_rhs {
        b.matmul(x, scaled).unwrap()
    } else {
        b.matmul(scaled, w).unwrap()
    };
    let graph = with_states(b, output);
    let (x_data, w_data) = if scale_rhs {
        (vec![1e30; 4], vec![1e-30, 1e-30, 0.0, 0.0])
    } else {
        (vec![1e-30, 0.0, 1e-30, 0.0], vec![1e30; 4])
    };
    let mut inputs = HashMap::from([
        (x.id(), HostTensor::f32(vec![2, 2], x_data)),
        (w.id(), HostTensor::f32(vec![2, 2], w_data)),
    ]);
    bind_states(&graph, &mut inputs);
    let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
    let values: HashMap<ValueId, Value> = inputs
        .iter()
        .map(|(&k, v)| (k, Value::from(v.clone())))
        .collect();
    let before: ValueTable<Option<HostTensor>> =
        eval(&graph, &values, EvalOptions::default().keep_environment())
            .unwrap()
            .environment
            .unwrap()
            .into_iter()
            .map(|v| v.map(|v| v.into_host().unwrap()))
            .collect();
    let after: ValueTable<Option<HostTensor>> = eval(
        program.graph(),
        &values,
        EvalOptions::default().keep_environment(),
    )
    .unwrap()
    .environment
    .unwrap()
    .into_iter()
    .map(|v| v.map(|v| v.into_host().unwrap()))
    .collect();
    let expected = &before[graph.result()].as_ref().unwrap().as_f32().unwrap();
    let actual = &after[program.graph().result()]
        .as_ref()
        .unwrap()
        .as_f32()
        .unwrap();
    println!("underflow scale_rhs={scale_rhs}: primitive={expected:?}, compiled={actual:?}");
    assert_eq!(
        expected, &[0.0; 4],
        "each tiny operand underflows before contraction"
    );
    assert_observables(&graph, program.graph(), &inputs);
}

#[test]
fn lhs_underflow_is_not_factored_out_of_contraction() {
    underflow_before_contraction(false);
}

#[test]
fn rhs_underflow_is_not_factored_out_of_contraction() {
    underflow_before_contraction(true);
}

#[test]
fn reciprocal_identity_reports_no_numerical_decline() {
    let b = Builder::for_tests();
    let denominator = b.constant("denominator", TensorType::f32([2, 2])).unwrap();
    let weight = b.constant("weight", TensorType::f32([2, 2])).unwrap();
    let reciprocal = b.unary(ElementwiseUnOp::Recip, denominator).unwrap();
    let identity = b
        .binary_scalar(ElementwiseBinOp::Mul, reciprocal, Scalar::F32(1.0))
        .unwrap();
    let output = b.matmul(identity, weight).unwrap();
    let graph = with_states(b, output);
    let mut inputs = HashMap::from([
        (
            denominator.id(),
            HostTensor::f32(vec![2, 2], vec![2.0, 4.0, 8.0, 16.0]),
        ),
        (
            weight.id(),
            HostTensor::f32(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        ),
    ]);
    bind_states(&graph, &mut inputs);
    let program = compile(&graph, &target(Backend::SpirvVulkan), &OPTIONS).unwrap();
    assert!(
        program.numerical_declines().is_empty(),
        "a proved identity was optimized, not declined: {:?}",
        program.numerical_declines()
    );
    assert!(program.passes().any(|pass| pass == "canonicalize"));
    assert_observables(&graph, program.graph(), &inputs);
}
