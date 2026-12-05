//! POOT-1704: what the Intel NPU does with a divide, through the ordinary route (planner under the device's
//! `NarrowingContract`, `emit_vpu`, the vendor graph compiler, Level Zero).
//!
//! The vendor compiler clamps a computed FP16 divisor from below, so before this card the device answered `1/0`,
//! `1/0.00003` and `1/-7` with 10000, and an RMS norm whose root something else read with a wrong finite value.
//! Those are refused at compile now, and every divide the lowering still admits is held to the F32 oracle here: a
//! literal divisor, a computed divisor at the edges of the proven range, a square-root divisor over a proven
//! value, a softmax's divisor, the RMS norm as the compiler's own `RMS` op and the SiLU as its `Swish`.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test vpu_divide --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, NoSync};
use poot_executor_parity::{Fixture, fixture_weights, staged_on};
use poot_graph_ir::ops::{layernorm_no_bias, rmsnorm, rmsnorm_no_weight, silu, softmax};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, RedOp, Scalar, Slot, TensorType, Traced,
};
use poot_graph_plan::staged::StagedCompileError;
use poot_graph_plan::{Capability, CompileError, CompileLimits, CompileOptions, PlanError, Target};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_tensor::{DType, HostTensor};

use vpu_common::{Npu, npu, slot_key};

/// What builds a case's result from its slots.
type Build = dyn Fn(&Builder, &[Traced]) -> Traced;

/// A graph over named F32 activation slots and its weights.
struct Case {
    slots: Vec<(&'static str, Vec<usize>)>,
    store: WeightStore,
    build: Box<Build>,
}

impl Case {
    fn new(
        slots: &[(&'static str, &[usize])],
        build: impl Fn(&Builder, &[Traced]) -> Traced + 'static,
    ) -> Case {
        Case {
            slots: slots
                .iter()
                .map(|&(name, shape)| (name, shape.to_vec()))
                .collect(),
            store: WeightStore::builder().build(),
            build: Box::new(build),
        }
    }

    /// The case with the F32 weight `name` of `shape`, element `i` being `value(i)`.
    fn weight(mut self, name: &'static str, shape: &[usize], value: impl Fn(usize) -> f32) -> Case {
        let numel: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..numel).flat_map(|i| value(i).to_le_bytes()).collect();
        let dense =
            DenseWeight::try_new(DType::F32, shape.to_vec(), StoredBytes::from(bytes)).unwrap();
        let mut store = WeightStore::builder();
        store.insert(name, WeightEntry::Dense(dense)).unwrap();
        self.store = store.build();
        self
    }

    fn fixture(&self) -> Fixture {
        let b = Builder::for_tests();
        let slots: Vec<Traced> = self
            .slots
            .iter()
            .map(|(name, shape)| {
                b.slot_named(Slot::Activation, name, TensorType::f32(shape.clone()))
                    .unwrap()
            })
            .collect();
        let out = (self.build)(&b, &slots);
        Fixture {
            name: "divide_case",
            graph: b.finish(out).unwrap(),
            store: self.store.clone(),
            steps: Vec::new(),
        }
    }

    /// One step's inputs: slot `s`'s element `i` is `value(s, i)`.
    fn step(&self, value: impl Fn(usize, usize) -> f32) -> Vec<StepFixture> {
        self.slots
            .iter()
            .enumerate()
            .map(|(s, (name, shape))| {
                let numel = shape.iter().product();
                StepFixture {
                    key: slot_key(name),
                    tensor: HostTensor::f32(
                        shape.clone(),
                        (0..numel).map(|i| value(s, i)).collect(),
                    ),
                }
            })
            .collect()
    }
}

/// What the NPU's compile of a case comes to: the planner's typed refusal, or the program's results over the
/// steps with the F32 oracle's.
enum Outcome {
    Refused(Capability),
    Ran(Vec<(Vec<f32>, Vec<f32>)>),
}

fn outcome(npu: &mut Npu, case: &Case, steps: &[Vec<StepFixture>]) -> Outcome {
    let fixture = case.fixture();
    let target: Target = npu.engine.device().target();
    let compiled = poot_graph_plan::test_support::compile_single(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    );
    match compiled {
        Ok(_) => {}
        Err(StagedCompileError::Compile(CompileError::Plan(plan))) => match *plan {
            PlanError::Refused(refusal) => return Outcome::Refused(refusal.missing),
            other => panic!("expected a typed refusal, got {other:?}"),
        },
        Err(other) => panic!("expected a planner refusal, got {other:?}"),
    }
    let exe = poot_executor::Executor::load_weights(
        &mut npu.engine,
        std::sync::Arc::new(fixture.store.clone()),
        fixture_weights(&fixture),
        None,
    )
    .unwrap();
    let program = staged_on(&npu.engine, &fixture, target);
    let entry = poot_executor::Executor::add_entry(&mut npu.engine, exe, &program).unwrap();
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let results = steps
        .iter()
        .map(|step| {
            let mut inputs = poot_executor::StepInputs::new();
            for v in step {
                inputs.push(v.key.clone(), v.tensor.shape(), v.tensor.view());
            }
            let got =
                poot_executor::Executor::step(&mut npu.engine, exe, entry, &inputs, &mut NoSync)
                    .unwrap_or_else(|error| panic!("the step runs: {error}"))
                    .to_host()
                    .unwrap();
            let want = oracle(step);
            (
                got.to_f32().unwrap().to_vec(),
                want.to_f32().unwrap().to_vec(),
            )
        })
        .collect();
    poot_executor::Executor::unload(&mut npu.engine, exe).unwrap();
    Outcome::Ran(results)
}

/// The results of a case the NPU must plan.
fn ran(
    npu: &mut Npu,
    name: &str,
    case: &Case,
    steps: &[Vec<StepFixture>],
) -> Vec<(Vec<f32>, Vec<f32>)> {
    match outcome(npu, case, steps) {
        Outcome::Ran(results) => results,
        Outcome::Refused(missing) => panic!("{name}: refused: {missing}"),
    }
}

/// Every element of every step's result is within `relative` of the oracle's, or within `absolute` of it.
fn assert_close(name: &str, results: &[(Vec<f32>, Vec<f32>)], relative: f32, absolute: f32) {
    for (step, (got, want)) in results.iter().enumerate() {
        assert_eq!(got.len(), want.len(), "{name} step {step}");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= relative * w.abs() + absolute,
                "{name} step {step} element {i}: the NPU computed {g}, the oracle {w}"
            );
        }
    }
}

const DIVISOR: Capability = Capability::DivisorRange {
    floor_log2: -13,
    ceiling: 65_504,
};

const RADICAND: Capability = Capability::RadicandRange {
    floor_log2: -13,
    ceiling: 65_504,
};

/// The acceptance row: the divides the NPU answered with a wrong finite value are refused by name at compile. A
/// divide by an input that holds `0`, `0.00003` or `-7` at run time (the device returned 10000 for each, and 49984
/// for `5/0`), a divide by the square root of `max(y, 1e-6)` (returned 100 for `1/0.001`) and an RMS norm whose
/// square root the graph also returns (the compiler then does not fuse it, and a zero row read a root of 0.01
/// instead of 0.001).
///
/// Mutation: in `lower_eqn` do not call `admit_divisor`; every case runs, and the row fails listing the value the
/// NPU computed for each against the IEEE one.
#[test]
fn the_divides_the_npu_answered_wrongly_are_refused_by_name() {
    let Some(mut npu) = npu() else {
        return;
    };
    let by_input = || {
        Case::new(&[("a", &[1, 16]), ("b", &[1, 16])], |b, s| {
            b.binary(ElementwiseBinOp::Div, s[0], s[1]).unwrap()
        })
    };
    let by_root = Case::new(&[("a", &[1, 16]), ("b", &[1, 16])], |b, s| {
        let bounded = b
            .binary_scalar(ElementwiseBinOp::Max, s[1], Scalar::F32(1.0e-6))
            .unwrap();
        let root = b.unary(ElementwiseUnOp::Sqrt, bounded).unwrap();
        b.binary(ElementwiseBinOp::Div, s[0], root).unwrap()
    });
    // The quotient of an RMS norm followed, row by row, by the square root the norm divides by.
    let norm_read_twice = Case::new(&[("x", &[8, 896])], |b, s| {
        let square = b.binary(ElementwiseBinOp::Mul, s[0], s[0]).unwrap();
        let total = b.reduce(RedOp::Sum, square, 1, true).unwrap();
        let mean = b
            .binary_scalar(ElementwiseBinOp::Mul, total, Scalar::F32(1.0 / 896.0))
            .unwrap();
        let shifted = b
            .binary_scalar(ElementwiseBinOp::Add, mean, Scalar::F32(1.0e-6))
            .unwrap();
        let root = b.unary(ElementwiseUnOp::Sqrt, shifted).unwrap();
        let normed = b.binary(ElementwiseBinOp::Div, s[0], root).unwrap();
        b.concat(1, &[normed, root]).unwrap()
    });
    let pair = |a: f32, divisor: f32| move |s: usize, _| if s == 0 { a } else { divisor };
    let cases: [(&str, Case, Vec<StepFixture>, Capability); 6] = {
        let step = |a, divisor| by_input().step(pair(a, divisor));
        [
            ("1/0", by_input(), step(1.0, 0.0), DIVISOR),
            ("5/0", by_input(), step(5.0, 0.0), DIVISOR),
            ("1/0.00003", by_input(), step(1.0, 3.0e-5), DIVISOR),
            ("1/-7", by_input(), step(1.0, -7.0), DIVISOR),
            (
                "0.001/sqrt(max(1e-6, 1e-6))",
                by_root,
                by_input().step(pair(0.001, 1.0e-6)),
                RADICAND,
            ),
            (
                "an RMS norm whose root is read again, over a zero row",
                norm_read_twice,
                vec![StepFixture {
                    key: slot_key("x"),
                    tensor: HostTensor::f32(vec![8, 896], vec![0.0; 8 * 896]),
                }],
                RADICAND,
            ),
        ]
    };
    let mut failures = Vec::new();
    for (name, case, step, missing) in cases {
        match outcome(&mut npu, &case, &[step]) {
            Outcome::Refused(refused) if refused == missing => {}
            Outcome::Refused(refused) => failures.push(format!("{name}: refused for {refused}")),
            Outcome::Ran(results) => {
                let (got, want) = &results[0];
                let (got, want) = got
                    .iter()
                    .zip(want)
                    .find(|(g, w)| g != w)
                    .unwrap_or((&got[0], &want[0]));
                failures.push(format!(
                    "{name}: the NPU ran it and returned {got}, the F32 oracle gives {want}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A finite literal divisor with a finite FP16 reciprocal returns the IEEE quotient whatever its sign, `0.00003`
/// included, which the device answered with 10000 where the divisor was an input; a literal zero or one whose
/// reciprocal overflows FP16 (`1e-6`, `1e-5`) is refused at compile. (A quotient past FP16's range is refused
/// after the step by the narrowing contract.)
///
/// Mutation: in `admit_divisor` refuse a literal below `2^-13`; the row fails on the refusal of `0.00003`.
#[test]
fn a_literal_divisor_returns_the_ieee_quotient_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    for divisor in [
        -7.0f32, -0.5, 3.0e-5, -3.0e-5, 1.0e-3, 7.0, 20_000.0, -20_000.0, 50_000.0, -50_000.0,
        65_504.0, -65_504.0,
    ] {
        for shape in [&[1usize, 16][..], &[8, 896]] {
            let case = Case::new(&[("x", shape)], move |b, s| {
                b.binary_scalar(ElementwiseBinOp::Div, s[0], Scalar::F32(divisor))
                    .unwrap()
            });
            let mut numerators = vec![1.0f32, -1.0, 0.5];
            if divisor.abs() >= 1.0 {
                numerators.extend([60_000.0, -60_000.0, 4.0]);
            }
            let steps: Vec<_> = numerators
                .into_iter()
                .map(|x| case.step(move |_, _| x))
                .collect();
            let name = format!("x / {divisor:e} at {shape:?}");
            let results = ran(&mut npu, &name, &case, &steps);
            assert_close(&name, &results, 3.0e-3, 1.0e-7);
        }
    }
    for divisor in [0.0f32, 1.0e-6, 1.0e-5] {
        let refused = Case::new(&[("x", &[1, 16])], move |b, s| {
            b.binary_scalar(ElementwiseBinOp::Div, s[0], Scalar::F32(divisor))
                .unwrap()
        });
        let Outcome::Refused(missing) = outcome(&mut npu, &refused, &[refused.step(|_, _| 1.0)])
        else {
            panic!("x / {divisor:e} is refused");
        };
        assert_eq!(missing, DIVISOR, "x / {divisor:e}");
    }
}

/// Computed divisors the lowering admits are right on the NPU at both ends of the proven range: `max(ge(y, 0) *
/// 16384, 2^-13)`, a divisor that is `2^-13` or `16384` at run time, same-shaped and broadcast over the rows; and
/// `x / sqrt(max(y, 2^-13))` over F32 inputs from `-5` to `65000`, whose value under the root the vendor compiler
/// clamps no further.
///
/// Mutation: in `lower_node` (poot-npu `vpu_ir`) emit `Divide` as `Multiply`; the large-divisor step overflows
/// FP16 and fails the step's range check.
#[test]
fn computed_divisors_at_the_edges_of_the_proven_range_are_right_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    for (shape, divisor_shape) in [
        (&[1usize, 16][..], &[1usize, 16][..]),
        (&[8, 896], &[8, 896]),
        (&[8, 896], &[8, 1]),
        (&[1, 512], &[1, 1]),
    ] {
        let case = Case::new(&[("x", shape), ("y", divisor_shape)], |b, s| {
            let flag = b
                .binary_scalar(ElementwiseBinOp::Ge, s[1], Scalar::F32(0.0))
                .unwrap();
            let scaled = b
                .binary_scalar(ElementwiseBinOp::Mul, flag, Scalar::F32(16_384.0))
                .unwrap();
            let divisor = b
                .binary_scalar(ElementwiseBinOp::Max, scaled, Scalar::F32(2.0f32.powi(-13)))
                .unwrap();
            b.binary(ElementwiseBinOp::Div, s[0], divisor).unwrap()
        });
        // The small divisor takes numerators whose quotient stays inside FP16, the large one any.
        let steps: Vec<_> = [
            (1.0f32, -1.0f32),
            (-5.0, -1.0),
            (7.5, -1.0),
            (1.0, 1.0),
            (60_000.0, 1.0),
        ]
        .map(|(x, y)| case.step(move |s, _| if s == 0 { x } else { y }))
        .to_vec();
        let name = format!("x {shape:?} / (2^-13 or 16384) {divisor_shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_close(&name, &results, 2.0e-3, 1.0e-7);
    }
    for shape in [&[1usize, 16][..], &[8, 896]] {
        let case = Case::new(&[("x", shape), ("y", shape)], |b, s| {
            let bounded = b
                .binary_scalar(ElementwiseBinOp::Max, s[1], Scalar::F32(2.0f32.powi(-13)))
                .unwrap();
            let root = b.unary(ElementwiseUnOp::Sqrt, bounded).unwrap();
            b.binary(ElementwiseBinOp::Div, s[0], root).unwrap()
        });
        let steps: Vec<_> = [-5.0f32, 0.0, 1.0e-5, 2.0e-4, 1.0e-2, 1.0, 1_000.0, 65_000.0]
            .map(|y| case.step(move |s, i| if s == 0 { 1.0 + (i % 7) as f32 } else { y }))
            .to_vec();
        let name = format!("x / sqrt(max(y, 2^-13)) at {shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_close(&name, &results, 4.0e-3, 1.0e-7);
    }
}

/// A softmax's divisor, which the lowering proves at least one and at most its axis length, is right on the NPU:
/// rows of equal scores, of one dominant score, of scores far below zero and of mixed ones, along axes of 896 and of
/// 16384, the longest admitted.
///
/// Mutation: in `lower_node` emit `ReduceSum` as `ReduceMax`; every row's weights are off.
#[test]
fn a_softmax_divides_by_its_proven_divisor_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    for shape in [&[8usize, 896][..], &[2, 16_384]] {
        let width = shape[1];
        let case = Case::new(&[("x", shape)], |b, s| softmax(b, s[0]).unwrap());
        let steps = vec![
            case.step(|_, _| 3.0),
            case.step(move |_, i| if i % width == 17 { 100.0 } else { 0.0 }),
            case.step(|_, _| -60_000.0),
            case.step(|_, i| ((i * 31) % 23) as f32 * 0.25 - 3.0),
        ];
        let name = format!("softmax at {shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_close(&name, &results, 5.0e-3, 2.0e-4);
    }
}

/// The scales of the rows the norm rows run: a zero row, rows whose mean square is far below FP16's smallest normal,
/// ordinary rows, rows whose sum of squares is far past FP16's range, and rows whose RMS exceeds 16384 (POOT-1716).
const ROW_SCALES: [f32; 11] = [
    0.0, 1.0e-3, 5.0e-3, 1.0e-2, 1.0, 30.0, 800.0, 10_000.0, 20_000.0, 40_000.0, 65_504.0,
];

/// Row `r` of `width` elements is its scale times a repeating pattern of magnitudes in `[0.5, 1]`, so every
/// element of a nonzero row is a normal FP16 value.
fn row_value(i: usize, width: usize, shift: usize) -> f32 {
    let pattern = [1.0f32, -0.5, 0.75, -1.0];
    ROW_SCALES[(i / width + shift) % ROW_SCALES.len()] * pattern[i % pattern.len()]
}

/// Every row (last axis, `width` wide) of every step's result is within `bound` of the oracle's, relative to the
/// largest magnitude of that row.
fn assert_rows_close(name: &str, results: &[(Vec<f32>, Vec<f32>)], width: usize, bound: f32) {
    for (step, (got, want)) in results.iter().enumerate() {
        for (row, (g, w)) in got.chunks(width).zip(want.chunks(width)).enumerate() {
            let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let error = g
                .iter()
                .zip(w)
                .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
            assert!(
                error <= bound * scale,
                "{name} step {step} row {row}: error {error:e} of {scale:e} (first element {} against {})",
                g[0],
                w[0]
            );
        }
    }
}

/// The RMS norms and the layer norm, planned as the compiler's `RMS` with per-row pre-scaling (POOT-1716), match
/// the F32 oracle on the NPU row by row within the fragment bound of the narrowing contract, from a zero row to rows
/// of RMS up to 65504, for epsilons of `1e-7`, `1e-6` and `1e-5`, at ranks one to four, with and without a scale.
///
/// Mutation: in `lower_rms` (poot-npu `vpu_ir`) pass a hundred times the epsilon; the small rows are off. Mutation:
/// drop the `form_native_ops` pass from `compile`; the scaled norm is refused at its divide. Mutation: drop the
/// per-row pre-scaling in `lower_rms`; the rows of scale `20000` to `65504` return zeros.
#[test]
fn the_norms_run_as_the_compilers_rms_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    let shapes: [&[usize]; 5] = [&[896], &[8, 896], &[1, 8, 896], &[1, 8, 2, 64], &[8, 64]];
    for epsilon in [1.0e-7f32, 1.0e-6, 1.0e-5] {
        for shape in shapes {
            let width = shape[shape.len() - 1];
            let case = Case::new(&[("x", shape)], move |b, s| {
                rmsnorm_no_weight(b, s[0], epsilon).unwrap()
            });
            let steps: Vec<_> = (0..ROW_SCALES.len())
                .map(|shift| case.step(move |_, i| row_value(i, width, shift)))
                .collect();
            let name = format!("rmsnorm eps {epsilon:e} at {shape:?}");
            let results = ran(&mut npu, &name, &case, &steps);
            assert_rows_close(&name, &results, width, 5.0e-3);
        }
    }
    let width = 896;
    let scaled = Case::new(&[("x", &[1, 8, 896])], |b, s| {
        let w = b.constant("w", TensorType::f32(vec![896])).unwrap();
        rmsnorm(b, s[0], w, 1.0e-6).unwrap()
    })
    .weight("w", &[896], |i| 1.0 + (i % 5) as f32 * 0.25);
    let steps: Vec<_> = (0..ROW_SCALES.len())
        .map(|shift| scaled.step(move |_, i| row_value(i, width, shift)))
        .collect();
    let results = ran(&mut npu, "rmsnorm with a scale", &scaled, &steps);
    assert_rows_close("rmsnorm with a scale", &results, width, 5.0e-3);
    // A layer norm subtracts the row's mean first, in the graph's own arithmetic, so its rows are ordinary ones:
    // a sum of elements of scale 10000 is past FP16, which is the contract's interior limit.
    let layer = Case::new(&[("x", &[8, 64])], |b, s| {
        let w = b.constant("w", TensorType::f32(vec![64])).unwrap();
        layernorm_no_bias(b, s[0], w, 1.0e-6).unwrap()
    })
    .weight("w", &[64], |i| 1.0 + (i % 3) as f32 * 0.5);
    let steps = vec![layer.step(|_, i| ((i * 7) % 13) as f32 * 0.5 - 2.0)];
    let results = ran(&mut npu, "layernorm", &layer, &steps);
    assert_rows_close("layernorm", &results, 64, 5.0e-3);
}

/// The SiLU, planned as the compiler's `Swish`, on the NPU for `x` from `-30` to `20` and across the full FP16
/// range (`-65000` to `65000`): within FP16 precision of the F32 oracle from `x = -9` up (including large positive
/// inputs past `16384`), exact zero at large negative inputs, and within `6e-4` below `-9` where the device returns
/// zero once the sigmoid of `x` is under FP16's smallest normal (from about `-9.7` down).
///
/// Mutation: in `lower_node` emit `Swish` as `Exp`; the positive tail overflows FP16 and fails the step's range
/// check.
#[test]
fn the_silu_runs_as_the_compilers_swish_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    const POINTS: usize = 501;
    let x = |i: usize| -30.0 + (i % POINTS) as f32 * 0.1;
    for shape in [&[1usize, 512][..], &[8, 4864]] {
        let case = Case::new(&[("x", shape)], |b, s| silu(b, s[0]).unwrap());
        let steps = vec![case.step(move |_, i| x(i))];
        let results = ran(&mut npu, &format!("silu at {shape:?}"), &case, &steps);
        let (got, want) = &results[0];
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let bound = if x(i) < -9.0 {
                6.0e-4
            } else {
                4.0e-3 * w.abs() + 6.2e-5
            };
            assert!(
                (g - w).abs() <= bound,
                "silu({}) at {shape:?}: the NPU computed {g}, the oracle {w}",
                x(i)
            );
        }
    }
    let extremes: [f32; 16] = [
        -65_000.0, -60_000.0, -20_000.0, -16_384.0, -100.0, -15.0, -10.0, -9.0, 0.0, 5.0, 20.0,
        100.0, 16_384.0, 20_000.0, 50_000.0, 65_000.0,
    ];
    let wide = Case::new(&[("x", &[1, 16])], |b, s| silu(b, s[0]).unwrap());
    let results = ran(
        &mut npu,
        "silu full FP16 range",
        &wide,
        &[wide.step(move |_, i| extremes[i])],
    );
    let (got, want) = &results[0];
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let bound = if extremes[i] < -9.0 {
            6.0e-4
        } else {
            4.0e-3 * w.abs() + 6.2e-5
        };
        assert!(
            (g - w).abs() <= bound,
            "silu({}): the NPU computed {g}, the oracle {w}",
            extremes[i]
        );
    }
}

/// POOT-1716 acceptance row: divides whose divisor is above 16384 (or negative) return the correct quotient on the
/// NPU instead of flushing to zero (or clamping to `1e-4`), and native `RMS` returns the normalized row instead of
/// zeros for rows whose RMS is `16384` to `65504`.
///
/// Covers:
/// - `ScaledDivide { negative: false }` on broadcast and equal-shape tensors (`60000 / 50000 = 1.2`,
///   `60000 / 65504`, `60000 / 16400`, `4 / 65504`, plus small numerators when `d <= 8192`);
/// - `ScaledDivide { negative: true }` on broadcast and equal-shape tensors (`60000 / -50000 = -1.2`,
///   `-60000 / -50000 = 1.2`, `60000 / -65504`, `1 / -7`);
/// - `softmax` over an axis of `20000` (divisor past `16384`);
/// - `RMS` over uniform rows of `16384`, `16400`, `20000`, `30000`, `60000`, `65504` (both `1e-6` and large
///   `epsilon = 65504`), and `layernorm` over zero-mean large rows (`+-60000`).
///
/// Mutation: lower `ScaledDivide` as bare `Divide` (or drop pre-scaling in `lower_rms`); `60000 / 50000` and large
/// `RMS` rows return `0`, and `60000 / -50000` clamps to `1e-4` and overflows the range check.
#[test]
fn divisors_above_16384_and_large_rms_rows_return_the_quotient_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    // 1. Positive computed divisors up to 65504 (broadcast and equal-shape, including 60000 / 50000 -> 1.2).
    for (shape, divisor_shape) in [
        (&[1usize, 16][..], &[1usize, 16][..]),
        (&[8, 896], &[8, 896]),
        (&[8, 896], &[8, 1]),
        (&[1, 512], &[1, 1]),
    ] {
        let case = Case::new(&[("x", shape), ("y", divisor_shape)], |b, s| {
            let d = b
                .binary_scalar(ElementwiseBinOp::Max, s[1], Scalar::F32(1.0))
                .unwrap();
            b.binary(ElementwiseBinOp::Div, s[0], d).unwrap()
        });
        let steps: Vec<_> = [
            (60_000.0f32, 50_000.0f32),
            (-60_000.0, 50_000.0),
            (60_000.0, 65_504.0),
            (60_000.0, 16_400.0),
            (60_000.0, 16_384.0),
            (4.0, 50_000.0),
            (4.0, 65_504.0),
            (1.0, 8_192.0),
            (1.0e-3, 1.0),
        ]
        .map(|(x, y)| case.step(move |s, _| if s == 0 { x } else { y }))
        .to_vec();
        let name = format!("x {shape:?} / max(y, 1) {divisor_shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_close(&name, &results, 3.0e-3, 1.0e-7);
    }
    // Rank-0 scalar computed divisor past 16384 (sum of 16 elements in [0, 3125] -> [1, 50000]).
    {
        let case = Case::new(&[("x", &[16]), ("y", &[16])], |b, s| {
            let flag = b
                .binary_scalar(ElementwiseBinOp::Ge, s[1], Scalar::F32(0.0))
                .unwrap();
            let scaled = b
                .binary_scalar(ElementwiseBinOp::Mul, flag, Scalar::F32(3_125.0))
                .unwrap();
            let total = b.reduce(RedOp::Sum, scaled, 0, false).unwrap();
            let d = b
                .binary_scalar(ElementwiseBinOp::Max, total, Scalar::F32(1.0))
                .unwrap();
            b.binary(ElementwiseBinOp::Div, s[0], d).unwrap()
        });
        let steps = vec![
            case.step(|s, _| if s == 0 { 60_000.0 } else { 1.0 }),
            case.step(|s, _| if s == 0 { 1.0 } else { -1.0 }),
        ];
        let results = ran(&mut npu, "x [16] / rank-0 divisor 50000", &case, &steps);
        assert_close("x [16] / rank-0 divisor 50000", &results, 3.0e-3, 1.0e-7);
    }
    // 2. Negative computed divisors down to -65504 (broadcast and equal-shape).
    for (shape, divisor_shape) in [
        (&[8usize, 896][..], &[8usize, 1][..]),
        (&[8, 896], &[8, 896]),
        (&[1, 16], &[1, 16]),
    ] {
        let case = Case::new(&[("x", shape), ("y", divisor_shape)], |b, s| {
            let pos = b
                .binary_scalar(ElementwiseBinOp::Max, s[1], Scalar::F32(1.0))
                .unwrap();
            let neg = b.unary(ElementwiseUnOp::Neg, pos).unwrap();
            b.binary(ElementwiseBinOp::Div, s[0], neg).unwrap()
        });
        let steps: Vec<_> = [
            (60_000.0f32, 50_000.0f32),
            (-60_000.0, 50_000.0),
            (60_000.0, 65_504.0),
            (-60_000.0, 65_504.0),
            (1.0, 7.0),
            (-5.0, 7.0),
            (4.0, 50_000.0),
        ]
        .map(|(x, y)| case.step(move |s, _| if s == 0 { x } else { y }))
        .to_vec();
        let name = format!("x {shape:?} / -max(y, 1) {divisor_shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_close(&name, &results, 3.0e-3, 1.0e-7);
    }
    // 3. Softmax over an axis longer than 16384 (divisor up to 20000, lowered via ScaledDivide).
    {
        let width = 20_000;
        let case = Case::new(&[("x", &[2, width])], |b, s| softmax(b, s[0]).unwrap());
        let steps = vec![
            case.step(|_, _| 3.0),
            case.step(move |_, i| if i % width == 17 { 100.0 } else { 0.0 }),
            case.step(move |_, i| if i % width == 17 { 0.1 } else { 0.0 }),
            case.step(move |_, i| if i % width < 4 { 0.0 } else { -1.0 }),
        ];
        let results = ran(&mut npu, "softmax at [2, 20000]", &case, &steps);
        assert_close("softmax at [2, 20000]", &results, 5.0e-3, 2.0e-4);
    }
    // 4. Uniform large-magnitude RMS rows from 16384 up to 65504 (standard epsilon and large epsilon 65504).
    for shape in [&[8usize, 896][..], &[1, 16]] {
        let width = shape[shape.len() - 1];
        let case = Case::new(&[("x", shape)], |b, s| {
            rmsnorm_no_weight(b, s[0], 1.0e-6).unwrap()
        });
        let steps: Vec<_> = [
            16_384.0f32,
            16_400.0,
            20_000.0,
            30_000.0,
            60_000.0,
            65_504.0,
        ]
        .map(|scale| case.step(move |_, _| scale))
        .to_vec();
        let name = format!("rmsnorm uniform large rows at {shape:?}");
        let results = ran(&mut npu, &name, &case, &steps);
        assert_rows_close(&name, &results, width, 5.0e-3);
    }
    // Large epsilon (Regime 2: two RMS ops selected per row, scaling epsilon by 1/64 on large rows).
    {
        let width = 16;
        let case = Case::new(&[("x", &[1, width])], |b, s| {
            rmsnorm_no_weight(b, s[0], 65_504.0).unwrap()
        });
        let mut steps: Vec<_> = [0.0f32, 1.0, 100.0, 10_000.0, 20_000.0, 60_000.0, 65_504.0]
            .map(|scale| case.step(move |_, _| scale))
            .to_vec();
        steps.push(case.step(|_, i| if i == 0 { 60_000.0 } else { 0.0 }));
        let results = ran(&mut npu, "rmsnorm eps=65504", &case, &steps);
        assert_rows_close("rmsnorm eps=65504", &results, width, 5.0e-3);
    }
    // LayerNorm on zero-mean large rows (`mean(x) = 0`, RMS = 20000 and 60000).
    {
        let width = 64;
        let case = Case::new(&[("x", &[2, width])], move |b, s| {
            let w = b.constant("w", TensorType::f32(vec![width])).unwrap();
            layernorm_no_bias(b, s[0], w, 1.0e-6).unwrap()
        })
        .weight("w", &[width], |_| 1.0);
        let steps: Vec<_> = [20_000.0f32, 60_000.0]
            .map(|scale| case.step(move |_, i| if i % 2 == 0 { scale } else { -scale }))
            .to_vec();
        let results = ran(&mut npu, "layernorm zero-mean large rows", &case, &steps);
        assert_rows_close("layernorm zero-mean large rows", &results, width, 5.0e-3);
    }
}
