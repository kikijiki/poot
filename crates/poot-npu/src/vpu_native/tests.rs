//! Model-free rows of the Intel NPU's native norm and SiLU and of its divide rules (POOT-1704), each through the
//! production `compile` for the device. What the device computes with them is `tests/vpu_divide.rs`.

use poot_graph_ir::ops::{gelu, layernorm, rmsnorm, rmsnorm_no_weight, silu, softmax};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, OpKind, RedOp, Scalar, Slot, TensorType, Traced,
};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, NpuTarget, PlanError, Program,
    Refusal, Target, compile,
};
use poot_target::{NarrowingContract, Queried, StepWidths, VendorCompilerId, VpuCaps, VpuTargetId};
use poot_tensor::DType;

use crate::{VpuOp, emit_vpu, npu_lowering};

/// SYNTHETIC: an NPU4 with a made-up driver compiler version and a placeholder bound; the planner reads only that
/// a contract exists.
fn caps(narrowing: bool) -> VpuCaps {
    VpuCaps {
        target: VpuTargetId::Npu4,
        compiler: Queried::Known(VendorCompilerId { major: 7, minor: 5 }),
        memory_budget_bytes: Queried::Unknown,
        narrowing: narrowing.then(|| NarrowingContract::new(10_000, 65_504)),
        step_widths: StepWidths::NONE,
    }
}

/// A named F32 activation slot of `shape`.
fn slot(b: &Builder, name: &'static str, shape: &[usize]) -> Traced {
    b.slot_named(Slot::Activation, name, TensorType::f32(shape.to_vec()))
        .unwrap()
}

fn scalar(b: &Builder, op: ElementwiseBinOp, x: Traced, literal: f32) -> Traced {
    b.binary_scalar(op, x, Scalar::F32(literal)).unwrap()
}

fn binary(b: &Builder, op: ElementwiseBinOp, x: Traced, y: Traced) -> Traced {
    b.binary(op, x, y).unwrap()
}

fn unary(b: &Builder, op: ElementwiseUnOp, x: Traced) -> Traced {
    b.unary(op, x).unwrap()
}

fn sum(b: &Builder, x: Traced, axis: usize) -> Traced {
    b.reduce(RedOp::Sum, x, axis, true).unwrap()
}

/// `build`'s graph compiled for an Intel NPU through the production route.
fn compiled_on(
    narrowing: bool,
    build: &dyn Fn(&Builder) -> Traced,
) -> Result<Program, CompileError> {
    let b = Builder::for_tests();
    let out = build(&b);
    let graph = b.finish(out).unwrap();
    let options = CompileOptions {
        npu: Some(npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
    };
    let target = Target::Npu(NpuTarget::Vpu {
        target: VpuTargetId::Npu4,
        caps: caps(narrowing),
    });
    compile(&graph, &target, &options)
}

fn compiled(build: &dyn Fn(&Builder) -> Traced) -> Result<Program, CompileError> {
    compiled_on(true, build)
}

/// The typed refusal the planner raises for `build`'s graph; panics, naming `case`, when it plans.
fn refusal(case: &str, build: &dyn Fn(&Builder) -> Traced) -> Refusal {
    match compiled(build) {
        Ok(program) => panic!(
            "{case}: planned for the NPU: {:?}",
            program
                .graph()
                .eqns()
                .iter()
                .map(|e| &e.op)
                .collect::<Vec<_>>()
        ),
        Err(CompileError::Plan(plan)) => match *plan {
            PlanError::Refused(refusal) => *refusal,
            other => panic!("{case}: expected a typed refusal, got {other:?}"),
        },
        Err(other) => panic!("{case}: expected a planner refusal, got {other:?}"),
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

/// `build`'s divide is refused for `missing`.
fn refused_divide(case: &str, missing: Capability, build: &dyn Fn(&Builder) -> Traced) {
    let refusal = refusal(case, build);
    assert_eq!(
        (&refusal.op, &refusal.missing),
        (&OpKind::Binary(ElementwiseBinOp::Div), &missing),
        "{case}"
    );
}

/// The device ops of `program`'s region, in order, without the conversions and constants.
fn device_ops(program: &Program) -> Vec<VpuOp> {
    let region =
        crate::vpu_lowering::plan_vpu_region(program.graph(), &program.regions()[0], &caps(true))
            .unwrap();
    region
        .nodes
        .into_iter()
        .map(|node| node.op)
        .filter(|op| !matches!(op, VpuOp::Convert | VpuOp::Scalar(_)))
        .collect()
}

/// The RMS norms `poot_graph_ir` traces (with a scale, without one, and the layer norm with its bias) each plan
/// with the norm as the compiler's one `RMS` op over the value the norm squares, with the traced epsilon, no
/// square root and no divide left; a layer norm's mean stays as its own equations.
///
/// Mutation: drop the `form_native_ops` pass from `compile`; the scaled RMS norm and the layer norm are refused
/// at their divide for the value under the root.
#[test]
fn the_traced_rms_and_layer_norms_plan_as_the_compilers_rms() {
    type Norm = fn(&Builder) -> Traced;
    let rms = VpuOp::Rms {
        epsilon: 1.0e-6f32.to_bits(),
    };
    let norms: [(&str, Norm, Vec<VpuOp>); 3] = [
        (
            "rmsnorm",
            |b| rmsnorm(b, slot(b, "x", &[4, 16]), slot(b, "w", &[16]), 1.0e-6).unwrap(),
            vec![rms.clone(), VpuOp::Multiply],
        ),
        (
            "rmsnorm without a scale, rank four",
            |b| rmsnorm_no_weight(b, slot(b, "x", &[1, 8, 2, 32]), 1.0e-6).unwrap(),
            vec![rms.clone()],
        ),
        (
            "layernorm",
            |b| {
                let (x, w, bias) = (
                    slot(b, "x", &[4, 16]),
                    slot(b, "w", &[16]),
                    slot(b, "bias", &[16]),
                );
                layernorm(b, x, w, bias, 1.0e-6).unwrap()
            },
            vec![
                VpuOp::ReduceSum {
                    axis: 1,
                    keepdim: true,
                },
                VpuOp::Multiply,
                VpuOp::Subtract,
                rms.clone(),
                VpuOp::Multiply,
                VpuOp::Add,
            ],
        ),
    ];
    for (name, build, ops) in norms {
        let program = compiled(&build).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(device_ops(&program), ops, "{name}");
        let region = crate::vpu_lowering::plan_vpu_region(
            program.graph(),
            &program.regions()[0],
            &caps(true),
        )
        .unwrap();
        let xml = emit_vpu(&region).unwrap().xml;
        assert!(
            xml.contains(r#"type="RMS" version="ie_internal_opset"><data axis="-1" elementwise_affine="true" epsilon="0.0000009999999974752427" output_type="f16"/>"#),
            "{name}: {xml}"
        );
        // Standard small-epsilon norms emit one RMS over the conditionally pre-scaled input.
        assert_eq!(xml.matches(r#"type="RMS""#).count(), 1, "{name}: {xml}");
        assert!(xml.contains(r#"type="ReduceMax""#), "{name}: {xml}");
    }
    // Large-epsilon RMS (where 64 * epsilon would shift the root under 0.125 scaling) emits two RMS layers
    // selected per row, with epsilon and epsilon / 64.
    let big_eps =
        compiled(&|b| rmsnorm_no_weight(b, slot(b, "x", &[4, 16]), 65_504.0).unwrap()).unwrap();
    let big_region =
        crate::vpu_lowering::plan_vpu_region(big_eps.graph(), &big_eps.regions()[0], &caps(true))
            .unwrap();
    let big_xml = emit_vpu(&big_region).unwrap().xml;
    assert_eq!(big_xml.matches(r#"type="RMS""#).count(), 2, "{big_xml}");
    assert!(big_xml.contains(r#"epsilon="65504""#), "{big_xml}");
    assert!(big_xml.contains(r#"epsilon="1023.5""#), "{big_xml}");
}

/// The traced SiLU plans as one `Swish` layer, with no exponential and no divide left, alone and before the
/// product of a gated MLP (`fuse` would otherwise fold the product into the region and revert it).
///
/// Mutation: in `form_native_ops` filter out `silu_chain`'s match; the gated SiLU is refused at its divide.
#[test]
fn the_traced_silu_plans_as_the_compilers_swish() {
    let program = compiled(&|b| silu(b, slot(b, "x", &[4, 16])).unwrap()).unwrap();
    assert_eq!(device_ops(&program), [VpuOp::Swish]);
    let region =
        crate::vpu_lowering::plan_vpu_region(program.graph(), &program.regions()[0], &caps(true))
            .unwrap();
    let xml = emit_vpu(&region).unwrap().xml;
    assert!(xml.contains(r#"type="Swish" version="opset4""#), "{xml}");

    let gated = compiled(&|b| {
        let s = silu(b, slot(b, "gate", &[4, 16])).unwrap();
        binary(b, ElementwiseBinOp::Mul, s, slot(b, "up", &[4, 16]))
    })
    .unwrap();
    assert_eq!(device_ops(&gated), [VpuOp::Swish, VpuOp::Multiply]);
}

/// Which part of the norm chain a case reads a second time.
#[derive(Clone, Copy, PartialEq)]
enum Second {
    Nothing,
    Square,
    Sum,
    Mean,
    Shifted,
    Root,
}

/// The parts of an RMS-norm chain a case changes: the value squared (`None`: the numerator itself), the axis
/// summed, the scale's width, the epsilon and what is read a second time.
struct Norm {
    squared_other: bool,
    axis: usize,
    width: usize,
    epsilon: f32,
    second: Second,
}

impl Norm {
    const EXACT: Norm = Norm {
        squared_other: false,
        axis: 1,
        width: 8,
        epsilon: 1.0e-6,
        second: Second::Nothing,
    };

    /// `x / sqrt(sum(s * s) / width + epsilon)` over an `[8, 8]` slot, plus the part read a second time.
    fn build(&self, b: &Builder) -> Traced {
        let x = slot(b, "x", &[8, 8]);
        let squared = if self.squared_other {
            slot(b, "y", &[8, 8])
        } else {
            x
        };
        let square = binary(b, ElementwiseBinOp::Mul, squared, squared);
        let total = sum(b, square, self.axis);
        let mean = scalar(b, ElementwiseBinOp::Mul, total, 1.0 / self.width as f32);
        let shifted = scalar(b, ElementwiseBinOp::Add, mean, self.epsilon);
        let root = unary(b, ElementwiseUnOp::Sqrt, shifted);
        let normed = binary(b, ElementwiseBinOp::Div, x, root);
        let again = match self.second {
            Second::Nothing => return normed,
            Second::Square => square,
            Second::Sum => total,
            Second::Mean => mean,
            Second::Shifted => shifted,
            Second::Root => root,
        };
        let again = b.broadcast(again, vec![8, 8]).unwrap();
        binary(b, ElementwiseBinOp::Add, normed, again)
    }
}

/// Only the exact chain is the compiler's RMS: a chain that squares another value, sums another axis, scales by
/// another width, has an epsilon FP16 rounds to zero, or reads its square, sum, mean, shifted mean or square root
/// a second time is left as its primitives, and its divide is refused, since nothing bounds the value under the
/// root from above. The exact chain of the same builder plans.
///
/// The second reader of the square root was a silently wrong norm on the NPU: the compiler fuses the chain only
/// while the root has one reader.
///
/// Mutation, one per condition of `rms_chain`: take any squared value (drop `squares_x`); sum any axis; take any
/// scale; admit an epsilon that rounds to zero (`admitted_epsilon` without the FP16 test); admit rank five in
/// `rms_axis`. Each plans its case. Drop the reader count in `Readers::interior`; replacing a chain whose
/// interior is read again fails graph validation instead of refusing the divide. Do not call `admit_divisor` in
/// `lower_eqn`; every case plans.
#[test]
fn a_chain_that_is_not_exactly_the_rms_norm_is_refused_at_its_divide() {
    let program = compiled(&|b| Norm::EXACT.build(b)).unwrap();
    assert_eq!(
        device_ops(&program),
        [VpuOp::Rms {
            epsilon: 1.0e-6f32.to_bits()
        }]
    );
    let exact = || Norm::EXACT;
    let cases = [
        (
            "the square of another value",
            Norm {
                squared_other: true,
                ..exact()
            },
        ),
        ("a sum over another axis", Norm { axis: 0, ..exact() }),
        (
            "a scale of another width",
            Norm {
                width: 16,
                ..exact()
            },
        ),
        (
            "an epsilon FP16 rounds to zero",
            Norm {
                epsilon: 1.0e-8,
                ..exact()
            },
        ),
        (
            "a second reader of the square",
            Norm {
                second: Second::Square,
                ..exact()
            },
        ),
        (
            "a second reader of the sum",
            Norm {
                second: Second::Sum,
                ..exact()
            },
        ),
        (
            "a second reader of the mean",
            Norm {
                second: Second::Mean,
                ..exact()
            },
        ),
        (
            "a second reader of the shifted mean",
            Norm {
                second: Second::Shifted,
                ..exact()
            },
        ),
        (
            "a second reader of the square root",
            Norm {
                second: Second::Root,
                ..exact()
            },
        ),
    ];
    for (case, norm) in cases {
        refused_divide(case, RADICAND, &|b| norm.build(b));
    }
    // At rank five the vendor stack faults on a norm, so it is not formed there.
    refused_divide("a norm of rank five", RADICAND, &|b| {
        rmsnorm_no_weight(b, slot(b, "x", &[1, 1, 1, 8, 8]), 1.0e-6).unwrap()
    });
}

/// Only the exact chain is the compiler's Swish: another literal beside the exponential, the exponential of another
/// value, or a second reader of the negation, the exponential or the divisor leaves the divide, which is refused
/// because nothing bounds `1 + exp(-x)` from above. So is the tanh GELU, whose divisor is the same shape over
/// another value.
///
/// Mutation, one per condition of `silu_chain`: take any literal; take any negated value; each plans its case.
/// Drop the reader count in `Readers::interior`; replacing a chain whose interior is read again fails graph
/// validation instead of refusing the divide.
#[test]
fn a_chain_that_is_not_exactly_silu_is_refused_at_its_divide() {
    #[derive(Clone, Copy, PartialEq)]
    enum Case {
        Literal,
        Other,
        Negation,
        Exponential,
        Divisor,
    }
    let build = |case: Case, b: &Builder| {
        let x = slot(b, "x", &[4, 16]);
        let negated_value = if case == Case::Other {
            slot(b, "y", &[4, 16])
        } else {
            x
        };
        let negated = unary(b, ElementwiseUnOp::Neg, negated_value);
        let exponential = unary(b, ElementwiseUnOp::Exp, negated);
        let one = if case == Case::Literal { 2.0 } else { 1.0 };
        let divisor = scalar(b, ElementwiseBinOp::Add, exponential, one);
        let quotient = binary(b, ElementwiseBinOp::Div, x, divisor);
        let again = match case {
            Case::Literal | Case::Other => return quotient,
            Case::Negation => negated,
            Case::Exponential => exponential,
            Case::Divisor => divisor,
        };
        binary(b, ElementwiseBinOp::Add, quotient, again)
    };
    for (name, case) in [
        ("another literal", Case::Literal),
        ("the exponential of another value", Case::Other),
        ("a second reader of the negation", Case::Negation),
        ("a second reader of the exponential", Case::Exponential),
        ("a second reader of the divisor", Case::Divisor),
    ] {
        refused_divide(name, DIVISOR, &|b| build(case, b));
    }
    refused_divide("the tanh GELU", DIVISOR, &|b| {
        gelu(b, slot(b, "x", &[4, 16])).unwrap()
    });
}

/// `x / d` for a divisor `build` makes from the `[4, 16]` F32 slot `y`.
fn quotient(b: &Builder, build: &dyn Fn(&Builder, Traced) -> Traced) -> Traced {
    let x = slot(b, "x", &[4, 16]);
    let y = slot(b, "y", &[4, 16]);
    let d = build(b, y);
    binary(b, ElementwiseBinOp::Div, x, d)
}

/// `max(ge(y, 0) * scale, floor)`: a computed divisor of the two values `floor` and `scale`.
fn two_valued(b: &Builder, y: Traced, scale: f32, floor: f32) -> Traced {
    let flag = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
    let scaled = scalar(b, ElementwiseBinOp::Mul, flag, scale);
    scalar(b, ElementwiseBinOp::Max, scaled, floor)
}

/// A computed divisor is admitted only where the graph proves it inside `[2^-13, 65504]` or `[-65504, -2^-13]`:
///
/// - Refused: an unbounded input, a comparison (`[0, 1]`), a divisor reaching below `2^-13` (positive or negative),
///   a divisor crossing zero, or a divisor that can overflow `+-65504`.
/// - Admitted as bare `VpuOp::Divide`: a positive divisor proven inside `[2^-13, 16384]`.
/// - Admitted as `VpuOp::ScaledDivide { negative: false }`: a positive divisor proven inside `[2^-13, 65504]` whose
///   upper bound exceeds `16384` (including `max(y, 1.0)` over a narrowed F32 input).
/// - Admitted as `VpuOp::ScaledDivide { negative: true }`: a negative divisor proven inside `[-65504, -2^-13]`.
///
/// Mutation: in `lower_eqn` do not call `admit_divisor`; every refused case plans. Mutation: in `admit_divisor`
/// drop the floor test, then the ceiling test; the cases below the floor, then past the ceiling, plan. Mutation: set
/// `DIVISOR_FLOOR_LOG2` to -12; the divisor at the floor is refused.
#[test]
fn a_computed_divisor_is_admitted_only_inside_the_proven_range() {
    type Divisor = fn(&Builder, Traced) -> Traced;
    let floor = || 2.0f32.powi(-13);
    let refused: [(&str, Divisor); 7] = [
        ("an input", |_, y| y),
        ("a comparison", |b, y| {
            scalar(b, ElementwiseBinOp::Ge, y, 0.0)
        }),
        ("a divisor below the floor", |b, y| {
            two_valued(b, y, 100.0, 2.0f32.powi(-14))
        }),
        ("a negative divisor reaching above -2^-13", |b, y| {
            let d = two_valued(b, y, 100.0, 2.0f32.powi(-14));
            unary(b, ElementwiseUnOp::Neg, d)
        }),
        ("a divisor crossing zero", |b, y| {
            let flag = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let scaled = scalar(b, ElementwiseBinOp::Mul, flag, 20.0);
            scalar(b, ElementwiseBinOp::Sub, scaled, 10.0)
        }),
        ("a positive divisor past 65504", |b, y| {
            let bounded = scalar(b, ElementwiseBinOp::Max, y, 1.0);
            scalar(b, ElementwiseBinOp::Add, bounded, 1.0)
        }),
        ("a negative divisor past -65504", |b, y| {
            let bounded = scalar(b, ElementwiseBinOp::Max, y, 1.0);
            let overflow = scalar(b, ElementwiseBinOp::Add, bounded, 1.0);
            unary(b, ElementwiseUnOp::Neg, overflow)
        }),
    ];
    for (case, divisor) in refused {
        refused_divide(case, DIVISOR, &|b| quotient(b, &divisor));
    }
    // The refusal states the range it holds a computed divisor to.
    assert_eq!(
        refusal("an input", &|b| quotient(b, &|_, y| y)).missing,
        Capability::DivisorRange {
            floor_log2: -13,
            ceiling: 65_504
        }
    );
    let direct = compiled(&|b| quotient(b, &|b, y| two_valued(b, y, 16_384.0, floor())))
        .expect("a divisor of 2^-13 or 16384 is admitted");
    assert!(
        device_ops(&direct).contains(&VpuOp::Divide),
        "divisor <= 16384 lowers to bare Divide"
    );
    for (name, divisor, expected) in [
        (
            "a narrowed input bounded below by 1",
            (|b, y| scalar(b, ElementwiseBinOp::Max, y, 1.0)) as Divisor,
            VpuOp::ScaledDivide { negative: false },
        ),
        (
            "a positive divisor up to 16400",
            (|b, y| two_valued(b, y, 16_400.0, 1.0)) as Divisor,
            VpuOp::ScaledDivide { negative: false },
        ),
        (
            "a positive divisor up to 65504",
            (|b, y| two_valued(b, y, 65_504.0, 2.0f32.powi(-13))) as Divisor,
            VpuOp::ScaledDivide { negative: false },
        ),
        (
            "a negative divisor in [-100, -7]",
            (|b, y| {
                let d = two_valued(b, y, 100.0, 7.0);
                unary(b, ElementwiseUnOp::Neg, d)
            }) as Divisor,
            VpuOp::ScaledDivide { negative: true },
        ),
        (
            "a negated bounded input in [-65504, -1]",
            (|b, y| {
                let d = scalar(b, ElementwiseBinOp::Max, y, 1.0);
                unary(b, ElementwiseUnOp::Neg, d)
            }) as Divisor,
            VpuOp::ScaledDivide { negative: true },
        ),
    ] {
        let program =
            compiled(&|b| quotient(b, &divisor)).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(
            device_ops(&program).contains(&expected),
            "{name}: expected {expected:?}, got {:?}",
            device_ops(&program)
        );
    }
}

/// A softmax's divisor, the sum of `exp(x - max(x))` along the axis the maximum is taken over, is at least one and
/// at most the axis length: up to 16384 it lowers to bare `Divide` (preserving vendor attention fusion), from 16385
/// to 65504 it lowers to `ScaledDivide`, and past 65504 it is refused because the sum can overflow FP16. A sum that
/// is not over its own maximum is refused: the maximum of another value, or the sum along another axis.
///
/// Mutation: in `transfer` give `Sub` of a maximum no lanes; the softmax is refused. Mutation: take the lanes
/// whatever the maximum is of; the maximum of another value plans. Mutation: take the lanes whatever axis is summed;
/// the table lowers the sum along another axis and lists no refusal. Mutation: admit a reduction over an axis of
/// extent zero; the empty axis plans.
#[test]
fn a_softmax_divisor_is_proven_up_to_an_axis_of_65504() {
    let direct =
        compiled(&|b| softmax(b, slot(b, "x", &[2, 16_384])).unwrap()).expect("an axis of 16384");
    assert!(device_ops(&direct).contains(&VpuOp::Divide));
    for width in [16_385, 65_504] {
        let scaled = compiled(&|b| softmax(b, slot(b, "x", &[2, width])).unwrap())
            .unwrap_or_else(|error| panic!("an axis of {width}: {error}"));
        assert!(
            device_ops(&scaled).contains(&VpuOp::ScaledDivide { negative: false }),
            "axis {width} should use ScaledDivide"
        );
    }
    refused_divide("an axis of 65505", DIVISOR, &|b| {
        softmax(b, slot(b, "x", &[2, 65_505])).unwrap()
    });
    refused_divide("an empty axis", DIVISOR, &|b| {
        let x = slot(b, "x", &[2, 16]);
        let empty = slot(b, "empty", &[2, 0]);
        let maximum = b.reduce(RedOp::Max, empty, 1, true).unwrap();
        let shifted = binary(b, ElementwiseBinOp::Sub, empty, maximum);
        let exponential = unary(b, ElementwiseUnOp::Exp, shifted);
        let total = sum(b, exponential, 1);
        binary(b, ElementwiseBinOp::Div, x, total)
    });
    let shifted = |b: &Builder, other: bool, axis: usize| {
        let x = slot(b, "x", &[8, 8]);
        let over = if other { slot(b, "y", &[8, 8]) } else { x };
        let maximum = b.reduce(RedOp::Max, over, 1, true).unwrap();
        let shifted = binary(b, ElementwiseBinOp::Sub, x, maximum);
        let exponential = unary(b, ElementwiseUnOp::Exp, shifted);
        let total = sum(b, exponential, axis);
        binary(b, ElementwiseBinOp::Div, exponential, total)
    };
    compiled(&|b| shifted(b, false, 1)).expect("the softmax itself");
    refused_divide("the maximum of another value", DIVISOR, &|b| {
        shifted(b, true, 1)
    });
    // A sum along another axis is asked of the table itself, on the narrowed graph: `compile` first rewrites such a
    // sum into a transpose and a sum over the last axis, which ends the proof on its own.
    let b = Builder::for_tests();
    let out = shifted(&b, false, 0);
    let across = b.finish(out).unwrap();
    let refused: Vec<_> = crate::vpu_refusals(&across, &caps(true))
        .unwrap()
        .into_iter()
        .map(|refusal| (refusal.op, refusal.missing))
        .collect();
    assert_eq!(
        refused,
        [(OpKind::Binary(ElementwiseBinOp::Div), DIVISOR)],
        "a sum along another axis"
    );
}

/// A square-root divisor is admitted only where the value under the root is proven inside `[2^-13, 65504]`: a floor
/// of `2^-13` under an input plans (an F32 input is held to the contract's range, which bounds it from above), a
/// lower floor, no floor, or a sum nothing bounds from above is refused. A divisor found through a movement is the
/// same root.
///
/// Mutation: in `admit_divisor` take no divisor as a square root (`radicand_of` returns `None`); `max(y, 2^-14)`
/// plans, its root being inside a divisor's range. Mutation: drop the floor of the radicand test; the same case
/// plans.
#[test]
fn a_square_root_divisor_is_admitted_only_over_a_proven_value() {
    let root_of = |b: &Builder, y: Traced, floor: f32| {
        let bounded = scalar(b, ElementwiseBinOp::Max, y, floor);
        unary(b, ElementwiseUnOp::Sqrt, bounded)
    };
    compiled(&|b| quotient(b, &|b, y| root_of(b, y, 2.0f32.powi(-13))))
        .expect("a value under the root of at least 2^-13");
    refused_divide("a floor below 2^-13", RADICAND, &|b| {
        quotient(b, &|b, y| root_of(b, y, 2.0f32.powi(-14)))
    });
    let unfloored = refusal("no floor", &|b| {
        quotient(b, &|b, y| unary(b, ElementwiseUnOp::Sqrt, y))
    });
    assert_eq!(
        unfloored.missing,
        Capability::RadicandRange {
            floor_log2: -13,
            ceiling: 65_504
        }
    );
    refused_divide("a sum of squares nothing bounds", RADICAND, &|b| {
        quotient(b, &|b, y| {
            let square = binary(b, ElementwiseBinOp::Mul, y, y);
            let total = sum(b, square, 1);
            let shifted = scalar(b, ElementwiseBinOp::Add, total, 1.0);
            let root = unary(b, ElementwiseUnOp::Sqrt, shifted);
            b.broadcast(root, vec![4, 16]).unwrap()
        })
    });
}

/// A literal divisor is admitted where both it and its FP16 reciprocal are finite (`|d| >= 1 / 65504`), whatever
/// its sign, and refused where it is zero in FP16 (`0`, `-0`, `1e-8`), where its reciprocal overflows FP16
/// (`1e-6`, `1e-5`, `2^-16`), or where it is infinite on a native FP16 graph.
///
/// Mutation: drop the `value.is_finite()` check in `admitted_literal_divisor`; `x / +inf` plans on native FP16.
/// Mutation: drop the reciprocal bound; `x / 1e-6` and `x / 1e-5` plan.
#[test]
fn a_literal_divisor_needs_a_finite_fp16_reciprocal() {
    let by = |literal: f32| {
        move |b: &Builder| scalar(b, ElementwiseBinOp::Div, slot(b, "x", &[4, 16]), literal)
    };
    let by_f16 = |literal: f32| {
        move |b: &Builder| {
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::new(vec![4], DType::F16))
                .unwrap();
            scalar(b, ElementwiseBinOp::Div, x, literal)
        }
    };
    for literal in [
        -7.0,
        257.0 * 2.0f32.powi(-24),
        3.0e-5,
        -3.0e-5,
        20_000.0,
        65_504.0,
        -65_504.0,
    ] {
        compiled(&by(literal)).unwrap_or_else(|error| panic!("{literal:e}: {error}"));
        compiled_on(false, &by_f16(literal))
            .unwrap_or_else(|error| panic!("native f16 {literal:e}: {error}"));
    }
    for literal in [0.0, -0.0, 1.0e-8, 1.0e-6, -1.0e-6, 1.0e-5, 2.0f32.powi(-16)] {
        refused_divide(&format!("{literal:e}"), DIVISOR, &by(literal));
    }
    for literal in [
        0.0,
        1.0e-6,
        1.0e-5,
        2.0f32.powi(-16),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        match compiled_on(false, &by_f16(literal)) {
            Err(CompileError::Plan(plan)) => match *plan {
                PlanError::Refused(refusal) => assert_eq!(
                    (&refusal.op, &refusal.missing),
                    (&OpKind::Binary(ElementwiseBinOp::Div), &DIVISOR),
                    "native f16 {literal:e}"
                ),
                other => panic!("native f16 {literal:e}: expected a typed refusal, got {other:?}"),
            },
            other => panic!(
                "native f16 {literal:e}: expected a refusal, got {:?}",
                other.map(|_| "a program")
            ),
        }
    }
}

/// On a native FP16 graph (`caps.narrowing == None`), an RMS norm whose literal epsilon overflows FP16 (`1e9`,
/// `65520`) is not rewritten to `RMS`, so `lower_eqn` refuses its overflowing `Add` literal instead of feeding
/// `sqrt(epsilon) > 16384` into `RMS`. An epsilon finite and nonzero in FP16 still plans as `RMS`.
///
/// Mutation: in `admitted_epsilon` check only `bits != 0` without `f16_to_f32(bits).is_finite()`; `1e9` plans.
#[test]
fn a_native_f16_rms_norm_with_an_overflowing_epsilon_is_refused() {
    let build = |epsilon: f32| {
        move |b: &Builder| {
            let x = b
                .slot_named(
                    Slot::Activation,
                    "x",
                    TensorType::new(vec![4, 16], DType::F16),
                )
                .unwrap();
            rmsnorm_no_weight(b, x, epsilon).unwrap()
        }
    };
    for epsilon in [1.0e-6f32, 65_504.0] {
        let program = compiled_on(false, &build(epsilon))
            .unwrap_or_else(|error| panic!("eps {epsilon:e}: {error}"));
        assert_eq!(
            device_ops(&program),
            [VpuOp::Rms {
                epsilon: epsilon.to_bits()
            }]
        );
    }
    for epsilon in [65_520.0f32, 1.0e9] {
        match compiled_on(false, &build(epsilon)) {
            Err(CompileError::Plan(plan)) => match *plan {
                PlanError::Refused(refusal) => assert_eq!(
                    (&refusal.op, &refusal.missing),
                    (
                        &OpKind::Binary(ElementwiseBinOp::Add),
                        &Capability::DtypeLowering
                    ),
                    "eps {epsilon:e}"
                ),
                other => panic!("eps {epsilon:e}: expected a typed refusal, got {other:?}"),
            },
            other => panic!(
                "eps {epsilon:e}: expected a refusal, got {:?}",
                other.map(|_| "a program")
            ),
        }
    }
}

/// Interval bounds account for FP16 overflow and DPU saturation (`+-65504`), IEEE binary16 rounding (`ULP = 16`
/// at `16384`), and `0 * inf = NaN` in `Mul`: none of these can manufacture a proven `[2^-13, 16384]` divisor for
/// an expression that evaluates to `0`, `+inf` or `NaN` on hardware. Clamping a genuinely finite narrowed input
/// with `Neg` and `Max` still plans.
///
/// Mutation: drop the `hi > MAX_FINITE` or `lo < -MAX_FINITE` widening in `Bounds::flushed`; the overflow-then-shift
/// cases plan. Mutation: drop `f16_floor` or `f16_ceil` in `Bounds::flushed`; the `16384` rounding cases plan.
/// Mutation: collapse `0.0 * inf` to `0.0` in `product` or let `Max` mask an unproven operand; the `ge * exp`
/// cases plan.
#[test]
fn fp16_overflow_rounding_and_nan_cannot_forge_a_proven_divisor() {
    type Divisor = fn(&Builder, Traced) -> Traced;
    fn clamp_one_to_ten(b: &Builder, v: Traced) -> Traced {
        let neg_v = unary(b, ElementwiseUnOp::Neg, v);
        let capped_neg = scalar(b, ElementwiseBinOp::Max, neg_v, -10.0);
        let capped = unary(b, ElementwiseUnOp::Neg, capped_neg);
        scalar(b, ElementwiseBinOp::Max, capped, 1.0)
    }
    let cases: [(&str, Divisor); 8] = [
        ("add positive overflow saturating to 65504", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let a = scalar(b, ElementwiseBinOp::Add, f, 40_000.0);
            let s = binary(b, ElementwiseBinOp::Add, a, a);
            scalar(b, ElementwiseBinOp::Sub, s, 65_504.0)
        }),
        ("add negative overflow saturating to -65504", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let a = unary(
                b,
                ElementwiseUnOp::Neg,
                scalar(b, ElementwiseBinOp::Add, f, 40_000.0),
            );
            let s = binary(b, ElementwiseBinOp::Add, a, a);
            let shifted = scalar(b, ElementwiseBinOp::Add, s, 65_504.0);
            unary(b, ElementwiseUnOp::Neg, shifted)
        }),
        ("mul overflow saturating to 65504", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let a = scalar(b, ElementwiseBinOp::Add, f, 270.0);
            let p = scalar(b, ElementwiseBinOp::Mul, a, 270.0);
            scalar(b, ElementwiseBinOp::Sub, p, 65_504.0)
        }),
        ("square overflow saturating to 65504", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let a = scalar(b, ElementwiseBinOp::Add, f, 270.0);
            let p = binary(b, ElementwiseBinOp::Mul, a, a);
            scalar(b, ElementwiseBinOp::Sub, p, 65_504.0)
        }),
        ("reduce-sum overflow saturating to -65504", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let a = unary(
                b,
                ElementwiseUnOp::Neg,
                scalar(b, ElementwiseBinOp::Add, f, 5_000.0),
            );
            let s = sum(b, a, 1);
            let pos = unary(b, ElementwiseUnOp::Neg, s);
            let d = scalar(b, ElementwiseBinOp::Sub, pos, 65_504.0);
            b.broadcast(d, vec![4, 16]).unwrap()
        }),
        ("binary16 floor rounding at 16384", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let u = scalar(b, ElementwiseBinOp::Add, f, 16_384.0);
            let v = scalar(b, ElementwiseBinOp::Add, u, 1.0);
            scalar(b, ElementwiseBinOp::Sub, v, 16_384.0)
        }),
        ("binary16 ceil rounding past 16392", |b, y| {
            let f = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let u = scalar(b, ElementwiseBinOp::Add, f, 16_384.0);
            let v = scalar(b, ElementwiseBinOp::Add, u, 9.0);
            let neg_v = unary(b, ElementwiseUnOp::Neg, v);
            scalar(b, ElementwiseBinOp::Add, neg_v, 16_400.0)
        }),
        ("0 * inf in mul clamped via neg and max", |b, y| {
            let flag = scalar(b, ElementwiseBinOp::Ge, y, 0.0);
            let huge = unary(b, ElementwiseUnOp::Exp, y);
            let p = binary(b, ElementwiseBinOp::Mul, flag, huge);
            clamp_one_to_ten(b, p)
        }),
    ];
    for (case, divisor) in cases {
        refused_divide(case, DIVISOR, &|b| quotient(b, &divisor));
    }
    refused_divide("ge(z, 0) * exp(y) clamped to [1, 10]", DIVISOR, &|b| {
        let x = slot(b, "x", &[4, 16]);
        let y = slot(b, "y", &[4, 16]);
        let z = slot(b, "z", &[4, 16]);
        let flag = scalar(b, ElementwiseBinOp::Ge, z, 0.0);
        let huge = unary(b, ElementwiseUnOp::Exp, y);
        let p = binary(b, ElementwiseBinOp::Mul, flag, huge);
        binary(b, ElementwiseBinOp::Div, x, clamp_one_to_ten(b, p))
    });
    compiled(&|b| quotient(b, &|b, y| clamp_one_to_ten(b, y)))
        .expect("a finite narrowed input clamped to [1, 10] is admitted");
}

/// Without a narrowing contract nothing bounds an F16 input, so a native FP16 divide by one is refused for its
/// divisor and not for its dtype.
///
/// Mutation: in `lower_eqn` do not call `admit_divisor`; the divide plans.
#[test]
fn a_native_f16_divide_by_an_input_is_refused() {
    let build = |b: &Builder| {
        let input = |name| {
            b.slot_named(Slot::Activation, name, TensorType::new(vec![4], DType::F16))
                .unwrap()
        };
        binary(b, ElementwiseBinOp::Div, input("x"), input("y"))
    };
    match compiled_on(false, &build) {
        Err(CompileError::Plan(plan)) => match *plan {
            PlanError::Refused(refusal) => assert_eq!(refusal.missing, DIVISOR),
            other => panic!("expected a typed refusal, got {other:?}"),
        },
        other => panic!("expected a refusal, got {:?}", other.map(|_| "a program")),
    }
}
