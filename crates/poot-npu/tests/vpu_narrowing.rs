//! POOT-1178: the narrowing contract of the Intel NPU, measured on the device.
//!
//! The NPU computes in FP16, so a program that stores F32 is planned over F16 values with an explicit
//! `Convert` at each region boundary (`narrow_to_device_precision`), under the numerical contract the device's
//! capabilities record. The rows here are the measurement that contract rests on: the Qwen2.5-0.5B MLP and
//! attention-core fragments (the same graphs as `vpu_qwen`, at the real dimensions) are built in F32, run on
//! the device through the ordinary route and compared with the F32 CPU oracle. The error is normwise,
//! `max |npu - oracle| / max |oracle|` over each step's result, which is the quantity the contract bounds; the
//! worst of the steps is printed as a `RECEIPT` and must stay within the recorded bound. Weights are
//! synthetic; no checkpoint is loaded.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test vpu_narrowing --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use poot_eval::test_support::StepFixture;
use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, NoSync};
use poot_executor_parity::{Fixture, fixture_weights, staged_on};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, Outputs, RedOp, Scalar, Slot, StateRole,
    TensorType, Traced,
};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore, WeightStoreBuilder};
use poot_tensor::{DType, HostTensor};

use vpu_common::{npu, slot_key};

const HIDDEN: usize = 896;
const INTER: usize = 4864;
const HEADS: usize = 14;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const TOKENS: usize = 8;

fn f32s(shape: &[usize]) -> TensorType {
    TensorType::f32(shape.to_vec())
}

/// `x @ w^T` for an HF-layout `[out, in]` weight.
fn linear(b: &Builder, x: Traced, w: Traced) -> Traced {
    let wt = b.transpose(w, vec![1, 0]).unwrap();
    b.matmul(x, wt).unwrap()
}

/// A named dense F32 weight whose element `i` is `scale * u` with `u` a deterministic value in about `[-1, 1]`.
fn weight(builder: &mut WeightStoreBuilder, name: &str, shape: &[usize], seed: usize, scale: f32) {
    let numel: usize = shape.iter().product();
    let bytes: Vec<u8> = (0..numel)
        .flat_map(|i| {
            let h = (i.wrapping_mul(2_654_435_761).wrapping_add(seed * 40_503)) % 2003;
            (scale * (h as f32 / 1001.0 - 1.0)).to_le_bytes()
        })
        .collect();
    let dense = DenseWeight::try_new(DType::F32, shape.to_vec(), StoredBytes::from(bytes)).unwrap();
    builder.insert(name, WeightEntry::Dense(dense)).unwrap();
}

/// Three steps of the `[TOKENS, HIDDEN]` activation `x`.
fn x_steps(modulus: usize, stride: usize, divisor: f32) -> Vec<Vec<StepFixture>> {
    (0..3)
        .map(|s| {
            vec![StepFixture {
                key: slot_key("x"),
                tensor: HostTensor::f32(
                    vec![TOKENS, HIDDEN],
                    (0..TOKENS * HIDDEN)
                        .map(|i| ((i * (s + stride)) % modulus) as f32 / divisor - 1.0)
                        .collect(),
                ),
            }]
        })
        .collect()
}

/// The MLP of the block with its residual, `x + down(gate(x) * up(x))`, over F32 values.
fn mlp_fragment() -> Fixture {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", f32s(&[TOKENS, HIDDEN]))
        .unwrap();
    let gate_w = b.constant("gate", f32s(&[INTER, HIDDEN])).unwrap();
    let up_w = b.constant("up", f32s(&[INTER, HIDDEN])).unwrap();
    let down_w = b.constant("down", f32s(&[HIDDEN, INTER])).unwrap();
    let gate = linear(&b, x, gate_w);
    let up = linear(&b, x, up_w);
    let hidden = b.binary(ElementwiseBinOp::Mul, gate, up).unwrap();
    let down = linear(&b, hidden, down_w);
    let out = b.binary(ElementwiseBinOp::Add, down, x).unwrap();
    let graph = b.finish(out).unwrap();
    let mut store = WeightStore::builder();
    weight(&mut store, "gate", &[INTER, HIDDEN], 1, 0.05);
    weight(&mut store, "up", &[INTER, HIDDEN], 2, 0.05);
    weight(&mut store, "down", &[HIDDEN, INTER], 3, 0.02);
    Fixture {
        name: "qwen2_mlp_f32",
        graph,
        store: store.build(),
        steps: x_steps(17, 3, 8.0),
    }
}

/// The attention core with its biases, grouped-query expansion, the score scale, the softmax numerator and the
/// output projection, `o(exp(q k^T / 8) v)`, over F32 values.
fn attention_fragment() -> Fixture {
    let b = Builder::for_tests();
    let (q_width, kv_width) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let group = HEADS / KV_HEADS;
    let x = b
        .slot_named(Slot::Activation, "x", f32s(&[TOKENS, HIDDEN]))
        .unwrap();
    let project = |name: &str, width: usize| {
        let w = b
            .constant(&format!("{name}_w"), f32s(&[width, HIDDEN]))
            .unwrap();
        let bias = b.constant(&format!("{name}_b"), f32s(&[1, width])).unwrap();
        let bias = b.broadcast(bias, vec![TOKENS, width]).unwrap();
        b.binary(ElementwiseBinOp::Add, linear(&b, x, w), bias)
            .unwrap()
    };
    let q = project("q", q_width);
    let k = project("k", kv_width);
    let v = project("v", kv_width);
    let to_heads = |t: Traced, heads: usize| {
        let t = b.reshape(t, vec![1, TOKENS, heads, HEAD_DIM]).unwrap();
        b.transpose(t, vec![0, 2, 1, 3]).unwrap()
    };
    let expand = |t: Traced| {
        let t = b
            .reshape(t, vec![1, KV_HEADS, 1, TOKENS, HEAD_DIM])
            .unwrap();
        let t = b
            .broadcast(t, vec![1, KV_HEADS, group, TOKENS, HEAD_DIM])
            .unwrap();
        b.reshape(t, vec![1, HEADS, TOKENS, HEAD_DIM]).unwrap()
    };
    let q = to_heads(q, HEADS);
    let k = expand(to_heads(k, KV_HEADS));
    let v = expand(to_heads(v, KV_HEADS));
    let kt = b.transpose(k, vec![0, 1, 3, 2]).unwrap();
    let scores = b.matmul(q, kt).unwrap();
    let scores = b
        .binary_scalar(ElementwiseBinOp::Mul, scores, Scalar::F32(0.125))
        .unwrap();
    let weights = b.unary(ElementwiseUnOp::Exp, scores).unwrap();
    let mixed = b.matmul(weights, v).unwrap();
    let mixed = b.transpose(mixed, vec![0, 2, 1, 3]).unwrap();
    let mixed = b.reshape(mixed, vec![TOKENS, q_width]).unwrap();
    let o_w = b.constant("o_w", f32s(&[HIDDEN, q_width])).unwrap();
    let out = linear(&b, mixed, o_w);
    let graph = b.finish(out).unwrap();
    let mut store = WeightStore::builder();
    weight(&mut store, "q_w", &[q_width, HIDDEN], 4, 0.05);
    weight(&mut store, "q_b", &[1, q_width], 5, 0.1);
    weight(&mut store, "k_w", &[kv_width, HIDDEN], 6, 0.05);
    weight(&mut store, "k_b", &[1, kv_width], 7, 0.1);
    weight(&mut store, "v_w", &[kv_width, HIDDEN], 8, 0.05);
    weight(&mut store, "v_b", &[1, kv_width], 9, 0.1);
    weight(&mut store, "o_w", &[HIDDEN, q_width], 10, 0.02);
    Fixture {
        name: "qwen2_attention_core_f32",
        graph,
        store: store.build(),
        steps: x_steps(19, 5, 9.0),
    }
}

/// Run `fixture` on the NPU and return its worst normwise error against the F32 oracle over the steps, and the
/// bound the device's capabilities record; `None` when the device is absent (a printed skip).
fn measure(fixture: &Fixture) -> Option<(f32, f32)> {
    let mut npu = npu()?;
    let target = npu.engine.device().target();
    let poot_graph_plan::Target::Npu(poot_graph_plan::NpuTarget::Vpu { caps, .. }) = target else {
        panic!("the NPU device plans for a Vpu target");
    };
    let recorded = caps.narrowing.expect("the device records its contract");
    let bound = recorded.max_relative_error_ppm() as f32 * 1.0e-6;
    let exec = &mut npu.engine;
    let exe = poot_executor::Executor::load_weights(
        exec,
        std::sync::Arc::new(fixture.store.clone()),
        fixture_weights(fixture),
        None,
    )
    .unwrap();
    let program = staged_on(&*exec, fixture, target);
    let entry = poot_executor::Executor::add_entry(exec, exe, &program).unwrap();
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let mut worst = 0.0f32;
    for (i, step) in fixture.steps.iter().enumerate() {
        let mut inputs = poot_executor::StepInputs::new();
        for v in step {
            inputs.push(v.key.clone(), v.tensor.shape(), v.tensor.view());
        }
        let got = poot_executor::Executor::step(exec, exe, entry, &inputs, &mut NoSync)
            .unwrap()
            .to_host()
            .unwrap();
        let want = oracle(step);
        assert_eq!(
            got.dtype(),
            DType::F32,
            "{} step {i}: the result keeps the program's F32",
            fixture.name
        );
        assert_eq!(
            got.shape(),
            want.shape(),
            "{} step {i}: shape",
            fixture.name
        );
        let (got, want) = (got.to_f32().unwrap(), want.to_f32().unwrap());
        let scale = want.iter().fold(0.0f32, |m, w| m.max(w.abs()));
        let error = got.iter().zip(&*want).fold(0.0f32, |m, (&g, &w)| {
            if g.is_nan() {
                f32::INFINITY
            } else {
                m.max((g - w).abs())
            }
        });
        worst = worst.max(error / scale);
    }
    poot_executor::Executor::unload(exec, exe).unwrap();
    println!(
        "RECEIPT {}: worst normwise error {worst:.3e} over {} steps; recorded bound {bound:.3e}",
        fixture.name,
        fixture.steps.len()
    );
    Some((worst, bound))
}

/// The F32 fragments run through the narrowed region and stay within the contract the device records.
///
/// Mutation: lower the recorded bound in `NPU4_F32_NARROWING` (poot-npu) below the measured worst; this row
/// fails with the measured error and the bound.
#[test]
fn the_f32_fragments_stay_within_the_recorded_narrowing_contract() {
    for fixture in [mlp_fragment(), attention_fragment()] {
        let Some((worst, bound)) = measure(&fixture) else {
            return;
        };
        assert!(
            worst <= bound,
            "{}: the narrowed region's normwise error {worst:.3e} exceeds the recorded contract {bound:.3e}",
            fixture.name
        );
    }
}

/// A step of the state `s` (F32 `[rows, width]`, every element 300) whose next value is `s * s` and whose returned
/// result is `s + s`; the product is defined first, so the region writes it ahead of the returned sum, and the state
/// commit copies it into `s` afterwards. The sum is 600, in range, while the product, 90000, is past FP16. The
/// typed range refusal of the step as `(role, index, value)`; `None` when the device is absent.
fn squared_state_refusal(rows: usize, width: usize) -> Option<(&'static str, usize, f32)> {
    let b = Builder::for_tests();
    let state = b
        .state_input("s", f32s(&[rows, width]), StateRole::Recurrent)
        .unwrap();
    let squared = b.binary(ElementwiseBinOp::Mul, state, state).unwrap();
    let doubled = b.binary(ElementwiseBinOp::Add, state, state).unwrap();
    let fixture = Fixture {
        name: "squared_state_f32",
        graph: b
            .finish(Outputs::new(doubled).with_state(&[(state, squared)]))
            .unwrap(),
        store: WeightStore::builder().build(),
        steps: Vec::new(),
    };
    let mut npu = npu()?;
    let target = npu.engine.device().target();
    let exe = poot_executor::Executor::load_weights(
        &mut npu.engine,
        std::sync::Arc::new(fixture.store.clone()),
        fixture_weights(&fixture),
        None,
    )
    .unwrap();
    let program = staged_on(&npu.engine, &fixture, target);
    let entry = poot_executor::Executor::add_entry(&mut npu.engine, exe, &program).unwrap();
    let row = HostTensor::f32(vec![width], vec![300.0; width]);
    for at in 0..rows {
        poot_executor::Executor::write_state_range(&mut npu.engine, exe, "s", at, 0, row.view())
            .unwrap();
    }
    let stepped = poot_executor::Executor::step(
        &mut npu.engine,
        exe,
        entry,
        &poot_executor::StepInputs::new(),
        &mut NoSync,
    )
    .map(|mut out| out.to_host().unwrap().to_f32().unwrap()[0]);
    let Err(poot_executor::ExecError::Device(device)) = &stepped else {
        panic!("the overflowing state is refused, got {stepped:?}");
    };
    let error = device
        .source
        .downcast_ref::<poot_npu::VpuError>()
        .expect("the NPU's own error");
    let poot_npu::VpuError::NarrowingRange {
        role, index, value, ..
    } = error
    else {
        panic!("a NarrowingRange error, got {error}");
    };
    let refusal = (*role, *index, *value);
    poot_executor::Executor::unload(&mut npu.engine, exe).unwrap();
    Some(refusal)
}

/// A step's overflow is refused in whichever result it lands, not only in the primary one: from `s = 300` the
/// returned sum is 600, in range, while the committed product, 90000, is past FP16, so the step is refused naming
/// that result. A copy checks nothing it moves, so the graph's own check of the result is the one that stands
/// between the overflow and the state, which a host read or a handoff would carry on unchecked. At this shape,
/// `[4, 128]`, the NPU returns the product as infinity; the next row runs the same step where it saturates.
///
/// Mutation: in `VpuDevice::dispatch`, split the arguments before the last one instead of at the kernel's read
/// count, so the guard takes the product for an input; the step is accepted and returns 600.
#[test]
fn an_overflow_in_a_state_the_step_commits_is_refused_as_a_result() {
    let Some((role, index, value)) = squared_state_refusal(4, 128) else {
        return;
    };
    assert_eq!((role, index), ("result", 0));
    assert!(value > 65_504.0, "{value}");
}

/// The same committed state at the shapes where the NPU saturates the product to exactly 65504 instead of
/// returning it past the range (`[1, 16]` and `[1, 512]`, measured for the vendor compiler of `npu-stack.pin`): the
/// step is refused naming the result with the value 65504, so the state commit is held to the strict result
/// comparison and not only to the range.
///
/// Mutation: change `NarrowingContract::admits_result` to `<=`, or make `RangeGuard::verify` ignore
/// `check.computed`; the step is accepted and the row fails on the missing refusal.
#[test]
fn a_committed_state_the_device_saturates_to_65504_is_refused_as_a_result() {
    for (rows, width) in [(1, 16), (1, 512)] {
        let Some(refusal) = squared_state_refusal(rows, width) else {
            return;
        };
        assert_eq!(refusal, ("result", 0, 65_504.0), "state [{rows}, {width}]");
    }
}

/// `out = x + x` over F32 `[4]`, where `scale` multiplies it: the smallest program whose F32 input and result
/// both cross the narrowing boundary.
fn doubling_fixture() -> Fixture {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f32s(&[4])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
    Fixture {
        name: "doubling_f32",
        graph: b.finish(out).unwrap(),
        store: WeightStore::builder().build(),
        steps: Vec::new(),
    }
}

fn run_step(
    npu: &mut vpu_common::Npu,
    exe: poot_executor::ExecutableId,
    entry: poot_executor::EntryId,
    x: [f32; 4],
) -> Result<Vec<f32>, poot_executor::ExecError> {
    let tensor = HostTensor::f32(vec![4], x.to_vec());
    let mut inputs = poot_executor::StepInputs::new();
    inputs.push(slot_key("x"), tensor.shape(), tensor.view());
    match poot_executor::Executor::step(&mut npu.engine, exe, entry, &inputs, &mut NoSync) {
        Ok(mut out) => Ok(out.to_host().unwrap().to_f32().unwrap().to_vec()),
        Err(error) => {
            // A failed step leaves the executable needing a reset before its next one.
            poot_executor::Executor::reset_state(
                &mut npu.engine,
                exe,
                poot_executor::StateScope::All,
            )
            .unwrap();
            Err(error)
        }
    }
}

/// The range the contract records is enforced at the device, on the range edge: an F32 input of 65504 (the
/// largest finite FP16) runs; an input of 65520, which FP16 rounds to infinity, is a typed `NarrowingRange`
/// error before the replay, as is a NaN. A computed result is admitted only strictly below 65504: a sum of 65440
/// is returned, a sum of exactly 65504 is refused after the replay (the device saturates some overflows to it),
/// and so is a result that overflows FP16 from in-range inputs (`40000 + 40000`). Measured on the laptop NPU:
/// that sum comes back as the finite F32 `80000`, not infinity, at this shape. None of them poisons the device:
/// after a reset the next in-range step runs.
///
/// Mutation: drop the `RangeCheck` loop over inputs in `VpuDevice::replay` (poot-npu); 65520 runs and the row
/// fails on the missing error. Drop the loop over results; the out-of-range sum comes back as a plain F32.
/// Change `NarrowingContract::admits_result` to `<=`; the sum of 65504 is returned and the row fails on the
/// missing error.
#[test]
fn an_f32_value_outside_the_narrowing_range_is_a_typed_error() {
    let fixture = doubling_fixture();
    let Some(mut npu) = npu() else {
        return;
    };
    let target = npu.engine.device().target();
    let poot_graph_plan::Target::Npu(poot_graph_plan::NpuTarget::Vpu { caps, .. }) = target else {
        panic!("the NPU device plans for a Vpu target");
    };
    let contract = caps.narrowing.expect("the device records its contract");
    assert_eq!(contract.max_magnitude, 65_504);
    let exe = poot_executor::Executor::load_weights(
        &mut npu.engine,
        std::sync::Arc::new(fixture.store.clone()),
        fixture_weights(&fixture),
        None,
    )
    .unwrap();
    let program = staged_on(&npu.engine, &fixture, target);
    let entry = poot_executor::Executor::add_entry(&mut npu.engine, exe, &program).unwrap();

    let range_error = |result: Result<Vec<f32>, poot_executor::ExecError>| {
        let poot_executor::ExecError::Device(device) =
            result.as_ref().expect_err("the value is refused")
        else {
            panic!("a device refusal, got {result:?}");
        };
        let error = device
            .source
            .downcast_ref::<poot_npu::VpuError>()
            .expect("the NPU's own error");
        let poot_npu::VpuError::NarrowingRange {
            role,
            index,
            value,
            max_magnitude,
            ..
        } = error
        else {
            panic!("a NarrowingRange error, got {error}");
        };
        assert_eq!(*max_magnitude, 65_504, "{error}");
        (*role, *index, *value)
    };

    // The result edge: 32720 doubles to 65440, the largest FP16 below 65504, which is admitted; 32752 doubles to
    // exactly 65504, which a result may not be (the device saturates some overflows to it), so it is refused.
    let edge = run_step(&mut npu, exe, entry, [1.0, 2.0, 3.0, 32_720.0]).unwrap();
    assert_eq!(edge, [2.0, 4.0, 6.0, 65_440.0]);
    assert_eq!(
        range_error(run_step(&mut npu, exe, entry, [1.0, 2.0, 3.0, 32_752.0])),
        ("result", 3, 65_504.0)
    );
    // An input of exactly 65504 is admitted (its double is outside the range: a result error).
    assert_eq!(
        range_error(run_step(&mut npu, exe, entry, [0.0, 0.0, 0.0, 65_504.0])),
        ("result", 3, 131_008.0)
    );
    let (role, index, value) =
        range_error(run_step(&mut npu, exe, entry, [0.0, 65_520.0, 0.0, 0.0]));
    assert_eq!((role, index, value), ("input", 1, 65_520.0));
    let (role, index, value) =
        range_error(run_step(&mut npu, exe, entry, [f32::NAN, 0.0, 0.0, 0.0]));
    assert_eq!((role, index), ("input", 0));
    assert!(value.is_nan());
    assert_eq!(
        range_error(run_step(&mut npu, exe, entry, [40_000.0, 0.0, 0.0, 0.0])),
        ("result", 0, 80_000.0)
    );
    // A refusal is not a failed replay: the device is healthy and the next in-range step runs.
    let after = run_step(&mut npu, exe, entry, [4.0, 5.0, 6.0, 7.0]).unwrap();
    assert_eq!(after, [8.0, 10.0, 12.0, 14.0]);
    poot_executor::Executor::unload(&mut npu.engine, exe).unwrap();
}

/// What one F32 step of a graph of two activation inputs `a` and `b`, filled with one value each, comes to
/// through the production route: the first element of its result, or the typed range refusal as
/// `(role, value)`. The graph is `build(a, b)`.
fn overflow_outcome(
    npu: &mut vpu_common::Npu,
    (a_shape, a_value): (&[usize], f32),
    (b_shape, b_value): (&[usize], f32),
    build: impl Fn(&Builder, Traced, Traced) -> Traced,
) -> Result<f32, (&'static str, f32)> {
    let b = Builder::for_tests();
    let a = b.slot_named(Slot::Activation, "a", f32s(a_shape)).unwrap();
    let bb = b.slot_named(Slot::Activation, "b", f32s(b_shape)).unwrap();
    let out = build(&b, a, bb);
    let fixture = Fixture {
        name: "overflow_outcome",
        graph: b.finish(out).unwrap(),
        store: WeightStore::builder().build(),
        steps: Vec::new(),
    };
    let target = npu.engine.device().target();
    let exe = poot_executor::Executor::load_weights(
        &mut npu.engine,
        std::sync::Arc::new(fixture.store.clone()),
        fixture_weights(&fixture),
        None,
    )
    .unwrap();
    let program = staged_on(&npu.engine, &fixture, target);
    let entry = poot_executor::Executor::add_entry(&mut npu.engine, exe, &program).unwrap();
    let ta = HostTensor::f32(a_shape.to_vec(), vec![a_value; a_shape.iter().product()]);
    let tb = HostTensor::f32(b_shape.to_vec(), vec![b_value; b_shape.iter().product()]);
    let mut inputs = poot_executor::StepInputs::new();
    inputs.push(slot_key("a"), ta.shape(), ta.view());
    inputs.push(slot_key("b"), tb.shape(), tb.view());
    let stepped = poot_executor::Executor::step(&mut npu.engine, exe, entry, &inputs, &mut NoSync)
        .map(|mut out| out.to_host().unwrap().to_f32().unwrap()[0]);
    let outcome = match stepped {
        Ok(first) => Ok(first),
        Err(poot_executor::ExecError::Device(device)) => {
            match device.source.downcast_ref::<poot_npu::VpuError>() {
                Some(poot_npu::VpuError::NarrowingRange { role, value, .. }) => {
                    Err((*role, *value))
                }
                other => panic!("a NarrowingRange error, got {other:?}"),
            }
        }
        Err(other) => panic!("a device refusal, got {other:?}"),
    };
    poot_executor::Executor::reset_state(&mut npu.engine, exe, poot_executor::StateScope::All)
        .unwrap();
    poot_executor::Executor::unload(&mut npu.engine, exe).unwrap();
    outcome
}

/// POOT-1701: `300 * 300` over F32 `[1, 16]` is refused as a result. The true product, 90000, is past FP16; the
/// vendor compiler runs the product on the DPU, whose FP16 output clamp saturates it, and the NPU returns exactly
/// 65504, which the range check used to admit as a valid result (the row was red there: `Ok(65504.0)`). It is
/// refused now, naming the result, with the value 65504.
///
/// Mutation: change `NarrowingContract::admits_result` to `<=`; the step returns 65504 and the row fails.
#[test]
fn a_product_the_device_saturates_to_65504_is_refused() {
    let Some(mut npu) = npu() else {
        return;
    };
    let outcome = overflow_outcome(&mut npu, (&[1, 16], 300.0), (&[1, 16], 300.0), |b, x, y| {
        b.binary(ElementwiseBinOp::Mul, x, y).unwrap()
    });
    assert_eq!(outcome, Err(("result", 65_504.0)));
}

/// The other measured saturating shapes and operations are refused as well, each at a shape where the NPU4
/// compiled for it returned exactly +-65504 (measured with the vendor compiler of `npu-stack.pin`, POOT-1701): a
/// sum and a difference at `[1, 512]` and `[1, 16]`, a negative product at `[4]`, a sum over a last axis of 128 at
/// `[4, 128]`, and a contraction of `[1, 16]` by `[16, 16]`. A vendor compiler that places one of them elsewhere
/// fails this row and forces the shapes to be re-measured, like the rest of the contract.
///
/// Mutation: change `NarrowingContract::admits_result` to `<=`; every case returns +-65504 and the row fails on
/// the first.
#[test]
fn the_other_saturating_operations_and_shapes_are_refused_too() {
    let Some(mut npu) = npu() else {
        return;
    };
    let mut run = |a: (&[usize], f32),
                   b: (&[usize], f32),
                   build: &dyn Fn(&Builder, Traced, Traced) -> Traced| {
        overflow_outcome(&mut npu, a, b, build)
    };
    let add = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let sub = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Sub, x, y).unwrap();
    let mul = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Mul, x, y).unwrap();
    assert_eq!(
        run((&[1, 512], 40_000.0), (&[1, 512], 40_000.0), &add),
        Err(("result", 65_504.0)),
        "40000 + 40000 at [1, 512]"
    );
    assert_eq!(
        run((&[1, 16], 40_000.0), (&[1, 16], -40_000.0), &sub),
        Err(("result", 65_504.0)),
        "40000 - -40000 at [1, 16]"
    );
    assert_eq!(
        run((&[4], 300.0), (&[4], -300.0), &mul),
        Err(("result", -65_504.0)),
        "300 * -300 at [4]"
    );
    assert_eq!(
        run((&[4, 128], 10_000.0), (&[4, 128], 0.0), &|b, x, _| b
            .reduce(RedOp::Sum, x, 1, false)
            .unwrap()),
        Err(("result", 65_504.0)),
        "the sum of 128 values of 10000 at [4, 128]"
    );
    assert_eq!(
        run((&[1, 16], 300.0), (&[16, 16], 300.0), &|b, x, y| b
            .matmul(x, y)
            .unwrap()),
        Err(("result", 65_504.0)),
        "[1, 16] x [16, 16] of 300s"
    );
}

/// What the stricter result comparison leaves alone: a result just inside the range is returned, a small one is
/// returned, and an overflow the device returns past the range at its shape (`300 * 300` at `[4, 128]` comes back
/// as infinity) is still refused, with its own value and not as 65504.
///
/// Mutation: change `NarrowingContract::admits_result` to `value.abs() < 60_000.0`; the 64000 sum is refused and
/// the row fails on the first assertion.
#[test]
fn results_inside_the_range_stay_accepted_and_an_overflow_returned_past_it_stays_refused() {
    let Some(mut npu) = npu() else {
        return;
    };
    let mul = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Mul, x, y).unwrap();
    let add = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    assert_eq!(
        overflow_outcome(&mut npu, (&[1, 16], 32_000.0), (&[1, 16], 32_000.0), add),
        Ok(64_000.0),
        "32000 + 32000 at [1, 16]"
    );
    assert_eq!(
        overflow_outcome(&mut npu, (&[1, 16], 200.0), (&[1, 16], 200.0), mul),
        Ok(40_000.0),
        "200 * 200 at [1, 16]"
    );
    assert_eq!(
        overflow_outcome(&mut npu, (&[4, 128], 300.0), (&[4, 128], 300.0), mul),
        Err(("result", f32::INFINITY)),
        "300 * 300 at [4, 128] returns infinity"
    );
}

/// An input of exactly 65504 is admitted, but one the graph returns is a computed result and is refused: the
/// guard cannot tell a value the graph computed from one that passed through a converting operation. `a + 0`
/// with `a = 65504` is refused at `[1, 16]` as a result of 65504, while the same input beside a zero that the
/// graph does not add to it (`65504 * 0`) returns 0 and runs, so the refusal is of the result and not of the input.
///
/// Mutation: change `NarrowingContract::admits_result` to `<=`; the identity returns 65504 and the row fails.
#[test]
fn an_input_of_65504_the_graph_returns_unchanged_is_refused_as_a_result() {
    let Some(mut npu) = npu() else {
        return;
    };
    let add = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let mul = |b: &Builder, x, y| b.binary(ElementwiseBinOp::Mul, x, y).unwrap();
    assert_eq!(
        overflow_outcome(&mut npu, (&[1, 16], 65_504.0), (&[1, 16], 0.0), add),
        Err(("result", 65_504.0)),
        "65504 + 0"
    );
    assert_eq!(
        overflow_outcome(&mut npu, (&[1, 16], 65_504.0), (&[1, 16], 0.0), mul),
        Ok(0.0),
        "65504 * 0: the input of 65504 is admitted"
    );
}
