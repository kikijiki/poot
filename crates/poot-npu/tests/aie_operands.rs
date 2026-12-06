//! POOT-1723: binary ops over broadcast and literal operands, and the casts of BF16 and I32 to F32, on the XDNA2
//! NPU.
//!
//! Each row drives the production route: the graph is compiled for the AIE target (`poot_graph_plan::compile`),
//! linked by the real Peano and IRON driver, loaded by the engine and run through XRT. The result is compared with
//! the CPU oracle's under the contract the planner attached to the equation (read back from the compiled program,
//! not restated here). The cases are the operand structures a Qwen2.5 step reads (POOT-1282): its attention mask,
//! rotary embedding, softmax and norm inputs, scaled by literals, and the positions and BF16 values it casts. An
//! equation runs on one core over whole tensors, so a case keeps the model's structure at extents one tile holds,
//! and the model's own shapes where those fit. A box without the NPU or the toolchain fails these rows when
//! `POOT_REQUIRE_NPU=1`; it never passes them silently.
//!
//! ```text
//! nix develop .#npu -c cargo nextest run -p poot-npu --features xdna --test aie_operands --test-threads=1
//! ```

#![cfg(feature = "xdna")]

mod common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::{Builder, ElementwiseBinOp, IndexRange, Scalar, Slot, TensorType};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Target, compile};
use poot_kernelgen::NumericalContract;
use poot_npu::test_support::worst_against;
use poot_tensor::{DType, HostTensor};

use common::{Npu, Stream, constant, constant_bf16_words, npu, slot_key, store};

/// The contract the planner attached to the one equation of `fixture`'s graph.
fn planned_contract(fixture: &Fixture, target: &Target) -> NumericalContract {
    let program = compile(
        &fixture.graph,
        target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
    let [eqn] = program.graph().eqns() else {
        panic!(
            "{}: expected one equation, found {}",
            fixture.name,
            program.graph().eqns().len()
        );
    };
    match program.kernel_choice(eqn) {
        KernelChoice::Serialized { contract, .. } => *contract,
        other => panic!("{}: the equation is planned as {other:?}", fixture.name),
    }
}

/// The second operand of a binary case: a tensor of its own shape and values, or an inline literal.
enum Second {
    Tensor(Vec<usize>, Vec<f32>),
    Literal(f32),
}

struct Binary {
    name: &'static str,
    op: ElementwiseBinOp,
    shape: Vec<usize>,
    first: Vec<f32>,
    second: Second,
}

/// `values` of a tensor of `shape` as the elements of a tensor of `out`, which `shape` broadcasts into.
fn broadcast(values: &[f32], shape: &[usize], out: &[usize]) -> Vec<f32> {
    let lead = out.len() - shape.len();
    (0..out.iter().product::<usize>())
        .map(|index| {
            let mut rest = index;
            let mut at = 0;
            let mut stride = 1;
            for axis in (0..out.len()).rev() {
                let coordinate = rest % out[axis];
                rest /= out[axis];
                if axis >= lead && shape[axis - lead] != 1 {
                    at += coordinate * stride;
                    stride *= shape[axis - lead];
                }
            }
            values[at]
        })
        .collect()
}

/// The shape two operands broadcast to.
fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let dim = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |i| shape[i])
    };
    (0..rank)
        .map(|axis| dim(a, axis).max(dim(b, axis)))
        .collect()
}

impl Binary {
    fn out_shape(&self) -> Vec<usize> {
        match &self.second {
            Second::Tensor(shape, _) => broadcast_shape(&self.shape, shape),
            Second::Literal(_) => self.shape.clone(),
        }
    }

    /// Both operands at the result's shape, which an `OperandUlps` bound is relative to.
    fn operands(&self) -> [Vec<f32>; 2] {
        let out = self.out_shape();
        let first = broadcast(&self.first, &self.shape, &out);
        let second = match &self.second {
            Second::Tensor(shape, values) => broadcast(values, shape, &out),
            Second::Literal(value) => vec![*value; first.len()],
        };
        [first, second]
    }

    fn fixture(&self) -> Fixture {
        let b = Builder::for_tests();
        let x = b
            .constant("x", TensorType::f32(self.shape.clone()))
            .unwrap();
        let first = self.first.clone();
        let mut consts = vec![constant("x", &self.shape, move |i| first[i])];
        let out = match &self.second {
            Second::Tensor(shape, values) => {
                let y = b.constant("y", TensorType::f32(shape.clone())).unwrap();
                let values = values.clone();
                consts.push(constant("y", shape, move |i| values[i]));
                b.binary(self.op, x, y).unwrap()
            }
            Second::Literal(value) => b.binary_scalar(self.op, x, Scalar::F32(*value)).unwrap(),
        };
        Fixture {
            name: self.name,
            graph: b.finish(out).unwrap(),
            store: store(&consts),
            steps: vec![Vec::new()],
        }
    }
}

/// One case for each operand structure of the step's binaries, and two at the step's own shapes that one tile
/// holds. The extents the broadcast unravels by stay ones that are not powers of two where the model's are not
/// (14 heads, 896 channels).
fn binaries() -> Vec<Binary> {
    use ElementwiseBinOp::{Add, Div, Ge, Mul, Sub};
    let mut s = Stream(0x9E37_79B9_7F4A_7C15);
    let numel = |shape: &[usize]| shape.iter().product::<usize>();
    let mut tensors = |name, op, a: &[usize], b: &[usize], lo: f32, hi: f32| Binary {
        name,
        op,
        shape: a.to_vec(),
        first: s.logarithmic(numel(a), lo, hi),
        second: Second::Tensor(b.to_vec(), s.logarithmic(numel(b), lo, hi)),
    };
    let mut cases = vec![
        tensors(
            "mask added over the heads",
            Add,
            &[1, 4, 8, 64],
            &[1, 1, 8, 64],
            1e-3,
            1e6,
        ),
        tensors(
            "scores over each row's sum",
            Div,
            &[1, 4, 8, 64],
            &[1, 4, 8, 1],
            1e-15,
            1e15,
        ),
        tensors(
            "scores less each row's maximum",
            Sub,
            &[1, 14, 4, 32],
            &[1, 14, 4, 1],
            1.0,
            2.0,
        ),
        tensors(
            "rotary embedding over 14 heads",
            Mul,
            &[1, 14, 8, 16],
            &[1, 1, 8, 16],
            1e-15,
            1e15,
        ),
        tensors(
            "rotary embedding over 2 heads",
            Mul,
            &[1, 2, 16, 64],
            &[1, 1, 16, 64],
            1e-15,
            1e15,
        ),
        tensors(
            "norm weight over 896 channels",
            Mul,
            &[1, 3, 896],
            &[896],
            1e-3,
            1e3,
        ),
        tensors(
            "norm weight over one row of 896 channels",
            Add,
            &[1, 1, 896],
            &[896],
            1e-3,
            1e3,
        ),
        tensors(
            "one scalar over 896 channels",
            Div,
            &[1, 1, 896],
            &[1, 1, 1],
            1e-3,
            1e3,
        ),
    ];
    // The causal mask's comparison: both operands broadcast, and equal positions among them.
    cases.push(Binary {
        name: "positions against indices",
        op: Ge,
        shape: vec![1, 1, 32, 1],
        first: (0..32).map(|i| i as f32).collect(),
        second: Second::Tensor(vec![1, 1, 1, 64], (0..64).map(|i| i as f32).collect()),
    });
    let literal = |name, op, shape: &[usize], first: Vec<f32>, value: f32| Binary {
        name,
        op,
        shape: shape.to_vec(),
        first,
        second: Second::Literal(value),
    };
    cases.push(literal(
        "mask factor times 1e9",
        Mul,
        &[1, 1, 32, 64],
        (0..2048).map(|i| (i % 3) as f32 - 1.0).collect(),
        1e9,
    ));
    cases.push(literal(
        "mask factor less one",
        Sub,
        &[1, 1, 32, 64],
        s.linear(2048, 0.0, 2.0),
        1.0,
    ));
    cases.push(literal(
        "scores times the attention scale",
        Mul,
        &[1, 4, 8, 64],
        s.logarithmic(2048, 1e-20, 1e20),
        0.125,
    ));
    cases.push(literal(
        "activation plus one",
        Add,
        &[1, 8, 304],
        s.linear(2432, -2.0, 0.0),
        1.0,
    ));
    cases
}

/// Every binary structure the step reads, over broadcast operands and literals, through the production route onto
/// the NPU, against the CPU oracle: each element within the contract the planner attached to the equation.
///
/// Mutation: in `serialized_pointwise` generate every leaf at the output's shape (give `fused_views` the output
/// shape for each leaf): the broadcast cases read the wrong elements. Mutation: in `elementwise::plan` give a
/// literal operand the value 1.0: the literal cases other than the subtraction and addition of one differ.
#[test]
fn broadcast_and_literal_binaries_meet_their_contracts_on_the_npu() {
    let mut failures = Vec::new();
    for case in binaries() {
        let Some(mut npu) = npu() else { return };
        let target = npu.engine.device().target();
        let fixture = case.fixture();
        let contract = planned_contract(&fixture, &target);
        let operands = case.operands();
        let operands: [&[f32]; 2] = [&operands[0], &operands[1]];
        let (lo, hi) = contract.domain;
        assert!(
            operands
                .iter()
                .all(|op| op.iter().all(|v| (lo..=hi).contains(v))),
            "{}: the case's inputs leave the contract's domain",
            case.name
        );
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let want = oracle(&fixture.steps[0]);
        assert_eq!(outputs[0].shape(), case.out_shape(), "{}: shape", case.name);
        let (got, want) = (outputs[0].to_f32().unwrap(), want.to_f32().unwrap());
        let (worst, at) = worst_against(&contract, &operands, &[], &got, &want);
        eprintln!(
            "{}: {} worst error/allowed {worst:.3}",
            case.name, contract.id
        );
        if worst > 1.0 {
            failures.push(format!(
                "{} ({}): element {at} of {}: the NPU computed {}, the exact result is {}, \
                 the contract allows {:?}",
                case.name,
                contract.id,
                got.len(),
                got[at],
                want[at],
                contract.bound
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Run `fixture` over its steps on `npu` and require every element the oracle does not hold as a NaN bit for
/// bit, under the exact contract the planner attached.
fn assert_exact(npu: &mut Npu, fixture: &Fixture) {
    let target = npu.engine.device().target();
    let contract = planned_contract(fixture, &target);
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
    assert_eq!(outputs.len(), fixture.steps.len(), "{}", fixture.name);
    for (step, got) in outputs.iter().enumerate() {
        let want = oracle(&fixture.steps[step]);
        assert_eq!(got.dtype(), DType::F32, "{} step {step}", fixture.name);
        assert_eq!(got.shape(), want.shape(), "{} step {step}", fixture.name);
        let (got, want) = (got.to_f32().unwrap(), want.to_f32().unwrap());
        // A NaN is outside the contract's domain.
        let (got, want): (Vec<f32>, Vec<f32>) = got
            .iter()
            .zip(want.iter())
            .filter(|(_, want)| !want.is_nan())
            .map(|(&got, &want)| (got, want))
            .unzip();
        let (worst, at) = worst_against(&contract, &[], &[], &got, &want);
        assert!(
            worst <= 1.0,
            "{} step {step} ({}): compared element {at}: the NPU computed {:e} ({:#010x}), the oracle {:e} \
             ({:#010x})",
            fixture.name,
            contract.id,
            got[at],
            got[at].to_bits(),
            want[at],
            want[at].to_bits()
        );
    }
}

/// A cast to F32 of the BF16 constant `w` of `shape` holding `words`.
fn cast_of_weight(name: &'static str, shape: &[usize], words: Vec<u16>) -> Fixture {
    let b = Builder::for_tests();
    let x = b
        .constant("w", TensorType::new(shape.to_vec(), DType::BF16))
        .unwrap();
    let out = b.cast(x, DType::F32).unwrap();
    Fixture {
        name,
        graph: b.finish(out).unwrap(),
        store: store(&[constant_bf16_words("w", shape, move |i| words[i])]),
        steps: vec![Vec::new()],
    }
}

/// A BF16 value cast to F32 on the NPU is that value, bit for bit: all 65536 patterns but the NaNs, subnormals
/// and infinities among them, 2048 to a weight, and weights spanning many binades at the step's norm and bias
/// shapes and at a tile's cut of its embedding rows and key-value cache.
///
/// Mutation: in `cast::plan_aie` plan the BF16 source as `CastSpec::I32ToF32`; the planner refuses a body whose
/// parameter is not the buffer's element. Mutation: in `serialized_cast` drop the body's store; the comparison
/// fails.
#[test]
fn a_cast_of_bf16_to_f32_is_exact_on_the_npu() {
    const LANES: usize = 2048;
    let Some(mut npu) = npu() else { return };
    for chunk in 0..65536 / LANES {
        let words = (0..LANES).map(|i| (chunk * LANES + i) as u16).collect();
        let fixture = cast_of_weight("bf16 patterns", &[LANES], words);
        assert_exact(&mut npu, &fixture);
    }
    let weights: [(&'static str, &[usize]); 4] = [
        ("bf16 norm weight [896]", &[896]),
        ("bf16 projection bias [128]", &[128]),
        ("bf16 embedding rows", &[1, 2, 896]),
        ("bf16 key-value cache", &[1, 2, 16, 64]),
    ];
    let mut s = Stream(0xC2B2_AE3D_27D4_EB4F);
    for (name, shape) in weights {
        let words = s
            .heavy_tailed(shape.iter().product())
            .into_iter()
            .map(poot_tensor::float::f32_to_bf16)
            .collect();
        assert_exact(&mut npu, &cast_of_weight(name, shape, words));
    }
}

/// A cast to F32 of the BF16 activation slot `x` of `shape`, replayed over one step per word list of `steps`.
fn cast_of_bf16_slot(name: &'static str, shape: &[usize], steps: Vec<Vec<u16>>) -> Fixture {
    let b = Builder::for_tests();
    let x = b
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(shape.to_vec(), DType::BF16),
        )
        .unwrap();
    let out = b.cast(x, DType::F32).unwrap();
    Fixture {
        name,
        graph: b.finish(out).unwrap(),
        store: store(&[]),
        steps: steps
            .into_iter()
            .map(|words| {
                vec![StepFixture {
                    key: slot_key("x"),
                    tensor: HostTensor::bf16(shape.to_vec(), words),
                }]
            })
            .collect(),
    }
}

/// POOT-1731: a BF16 activation slot binds and replays through `Cast BF16 -> F32` on the XDNA2 NPU, matching the
/// CPU oracle bit for bit across all 65536 BF16 bit patterns (except NaNs) in 32 steps of one loaded entry and
/// over multi-rank step shapes. A wrong-dtype view bound to the same slot is still refused with `BindError::Lane`.
///
/// Mutation: drop the `DType::BF16` arm of `lanes::lane_holds_host`; binding `activation.x` fails at step 0.
#[test]
fn a_bf16_activation_slot_casts_to_f32_exactly_on_the_npu() {
    use poot_executor::{BindError, ExecError, Executor, NoSync, StepInputs};
    use poot_graph_plan::multi_device::topology::DeviceId;
    use poot_graph_plan::staged::StagedProgram;
    use poot_weights::WeightMap;
    use std::sync::Arc;

    const LANES: usize = 2048;
    let Some(mut npu) = npu() else { return };
    let chunks: Vec<Vec<u16>> = (0..65536 / LANES)
        .map(|chunk| (0..LANES).map(|i| (chunk * LANES + i) as u16).collect())
        .collect();
    let patterns = cast_of_bf16_slot("bf16 slot patterns [2048]", &[LANES], chunks);
    assert_exact(&mut npu, &patterns);

    let mut s = Stream(0xD1B5_4A32_D192_ED03);
    for (name, shape) in [
        ("bf16 activation [1, 2, 896]", &[1usize, 2, 896][..]),
        ("bf16 activation [1, 2, 16, 64]", &[1usize, 2, 16, 64][..]),
    ] {
        let len: usize = shape.iter().product();
        let steps = (0..2)
            .map(|_| {
                s.heavy_tailed(len)
                    .into_iter()
                    .map(poot_tensor::float::f32_to_bf16)
                    .collect()
            })
            .collect();
        assert_exact(&mut npu, &cast_of_bf16_slot(name, shape, steps));
    }

    let target = npu.engine.device().target();
    let program = compile(
        &patterns.graph,
        &target,
        &CompileOptions {
            npu: Some(poot_npu::npu_lowering()),
            ..CompileOptions::new(CompileLimits::STANDARD)
        },
    )
    .unwrap();
    let staged = StagedProgram::single(program, DeviceId(0));
    let empty_store = Arc::new(store(&[]));
    let empty_map = Arc::new(WeightMap::builder(&empty_store).build());
    let exe = npu
        .engine
        .load_weights(empty_store, empty_map, None)
        .unwrap();
    let entry = npu.engine.add_entry(exe, &staged).unwrap();
    let wrong_f32 = HostTensor::f32(vec![LANES], vec![0.0f32; LANES]);
    let shape = [LANES];
    let mut wrong = StepInputs::new();
    wrong.push(slot_key("x"), &shape, wrong_f32.view());
    let err = npu
        .engine
        .step(exe, entry, &wrong, &mut NoSync)
        .err()
        .expect("F32 view for BF16 slot must fail");
    assert!(
        matches!(
            &err,
            ExecError::Bind(b)
                if matches!(
                    **b,
                    BindError::Lane {
                        expected: DType::BF16,
                        got: DType::F32,
                        ..
                    }
                )
        ),
        "{err}"
    );
    npu.engine.unload(exe).unwrap();
}

/// A cast to F32 of the I32 activation slot `x` of `shape`, declared in the integers F32 holds (the range a
/// compile requires of an `I32` it converts), replayed over one step per word list of `steps`.
fn cast_of_slot(name: &'static str, shape: &[usize], steps: Vec<Vec<i32>>) -> Fixture {
    let b = Builder::for_tests();
    let x = b
        .slot_named_ranged(
            Slot::Activation,
            "x",
            TensorType::new(shape.to_vec(), DType::I32),
            IndexRange::F32_EXACT,
        )
        .unwrap();
    let out = b.cast(x, DType::F32).unwrap();
    Fixture {
        name,
        graph: b.finish(out).unwrap(),
        store: store(&[]),
        steps: steps
            .into_iter()
            .map(|words| {
                vec![StepFixture {
                    key: slot_key("x"),
                    tensor: HostTensor::i32(shape.to_vec(), words),
                }]
            })
            .collect(),
    }
}

/// An I32 within the integers F32 holds cast to F32 on the NPU is that integer: the step's positions, both ends of
/// the range, the values around the powers of two inside it and a sweep over it, at the step's position shape and
/// over a wider one.
///
/// Mutation: in `cast::plan_aie` plan the I32 source as `CastSpec::Bf16ToF32`; the planner refuses a body whose
/// parameter is not the buffer's element. Mutation: in `serialized_cast` drop the body's store; the comparison
/// fails.
#[test]
fn a_cast_of_i32_to_f32_is_exact_on_the_npu() {
    const LIMIT: i32 = 1 << 24;
    let Some(mut npu) = npu() else { return };
    let positions = cast_of_slot(
        "positions [1, 64]",
        &[1, 64],
        vec![(0..64).collect(), (192..256).collect()],
    );
    assert_exact(&mut npu, &positions);
    const LANES: usize = 2048;
    let mut edges: Vec<i32> = vec![0, 1, -1, LIMIT, -LIMIT, LIMIT - 1, 1 - LIMIT];
    for bit in 1..24 {
        let power = 1i32 << bit;
        edges.extend([power - 1, power, power + 1, 1 - power, -power, -power - 1]);
    }
    edges.resize(LANES, 0);
    let mut s = Stream(0x1656_67B1_9E37_79F9);
    let mut sweep = || {
        s.linear(LANES, -(LIMIT as f32), LIMIT as f32)
            .into_iter()
            .enumerate()
            // The stream's values are multiples of 2: odd lanes take the odd integers below them.
            .map(|(i, v)| (v as i32 - (i % 2) as i32).max(-LIMIT))
            .collect::<Vec<i32>>()
    };
    let integers = cast_of_slot(
        "the exact integers",
        &[LANES],
        vec![edges, sweep(), sweep()],
    );
    assert_exact(&mut npu, &integers);
}
