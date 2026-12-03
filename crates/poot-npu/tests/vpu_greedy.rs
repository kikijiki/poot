//! POOT-1710: the greedy `SampleToken` pick on the Intel NPU, through the ordinary route (planner under the
//! device's `NarrowingContract`, `emit_vpu`, the vendor graph compiler, Level Zero).
//!
//! The contract is poot's (`poot_executor_parity::sample_token`): the lowest index among the largest values;
//! token 0 and the lowest non-finite index on a row that holds a NaN or an infinity. On this device a
//! magnitude at the edge of the narrowing contract's range (65504) or past it is non-finite too, because the
//! NPU saturates overflows to it.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test vpu_greedy --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use poot_eval::test_support::StepFixture;
use poot_executor::Device;
use poot_executor_parity::sample_token::{GreedyCase, greedy_cases, greedy_pair};
use poot_executor_parity::{Fixture, run_outputs};
use poot_graph_ir::op::SampleRule;
use poot_graph_ir::{Builder, ElementwiseUnOp, Slot, TensorType};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_tensor::float::round_to_f16;
use poot_tensor::{DType, HostTensor};

use vpu_common::{npu, slot_key};

/// The vocabulary of the Qwen2.5 family, the width the decode step's greedy pick runs over.
const PRODUCTION_VOCAB: usize = 151_936;

/// The magnitude from which a value is not finite to this device's pick: the range edge of its narrowing
/// contract.
const EDGE: f32 = 65_504.0;

fn f32s(shape: &[usize]) -> TensorType {
    TensorType::f32(shape.to_vec())
}

fn x_step(shape: &[usize], values: &[f32]) -> Vec<StepFixture> {
    vec![StepFixture {
        key: slot_key("x"),
        tensor: HostTensor::f32(shape.to_vec(), values.to_vec()),
    }]
}

/// The contract's pair over one row as the device reads it: each value rounded to FP16, and one at the edge of
/// the contract's range or past it taken as not finite.
fn device_pair(row: &[f32]) -> (i32, i32) {
    let seen: Vec<f32> = row
        .iter()
        .map(|&v| {
            let v = round_to_f16(v);
            if v.abs() >= EDGE { f32::INFINITY } else { v }
        })
        .collect();
    greedy_pair(&seen)
}

fn pairs(outputs: &HostTensor) -> Vec<(i32, i32)> {
    outputs
        .as_i32()
        .expect("SampleToken publishes I32 pairs")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[token, flag]| (token, flag))
        .collect()
}

/// The logits a graph computes inside itself, `sqrt(x)` over `[rows, V]` at the decode step's vocabulary,
/// so the pick reads them as the device computed them and no range check sees them: ties across a chunk
/// boundary and far apart, a row of equal values, and negative inputs, whose NaN square roots are flagged at
/// the lowest of their indices. Two steps, so the one recording replays over new inputs.
///
/// Mutation: give the pick's `TopK` the flag of the largest value instead of the first flag (`first_bad` to
/// `largest` in `lower_greedy_pick`); the NaN row flags its largest value's index. Mutation: in
/// `lower_greedy_pick` choose the token from `first_bad` on a clean row; the clean rows pick 0.
#[test]
fn the_greedy_pick_over_computed_logits_is_the_contracts_pick_on_the_npu() {
    let Some(mut npu) = npu() else {
        return;
    };
    const ROWS: usize = 4;
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", f32s(&[ROWS, PRODUCTION_VOCAB]))
        .unwrap();
    let logits = b.unary(ElementwiseUnOp::Sqrt, x).unwrap();
    let picked = b
        .sample_token(SampleRule::Greedy, logits, None, None, None)
        .unwrap();
    let graph = b.finish(picked).unwrap();
    // A ramp in [1, 1.5), so every row's largest values are the ones planted.
    let ramp = |shift: usize| {
        (0..PRODUCTION_VOCAB)
            .map(move |i| 1.0 + ((i + shift) % 500) as f32 / 1000.0)
            .collect::<Vec<f32>>()
    };
    let planted = |shift: usize, edits: &[(usize, f32)]| {
        let mut row = ramp(shift);
        for &(i, v) in edits {
            row[i] = v;
        }
        row
    };
    let steps: Vec<Vec<f32>> = [0, 7]
        .map(|shift| {
            [
                planted(shift, &[(PRODUCTION_VOCAB - 1 - shift, 100.0)]),
                planted(
                    shift,
                    &[
                        (1023 + shift, 100.0),
                        (1024 + shift, 100.0),
                        (70_000, 100.0),
                        (PRODUCTION_VOCAB - 1, 100.0),
                    ],
                ),
                vec![4.0 + shift as f32; PRODUCTION_VOCAB],
                planted(
                    shift,
                    &[(151_900, -1.0), (70_000 + shift, -4.0), (3, 100.0)],
                ),
            ]
            .concat()
        })
        .to_vec();
    let fixture = Fixture {
        name: "greedy_over_sqrt",
        graph,
        store: WeightStore::builder().build(),
        steps: steps
            .iter()
            .map(|values| x_step(&[ROWS, PRODUCTION_VOCAB], values))
            .collect(),
    };
    let target = npu.engine.device().target();
    let outputs = run_outputs(&mut npu.engine, target, &fixture).unwrap();
    for (step, (got, values)) in outputs.iter().zip(&steps).enumerate() {
        let want: Vec<_> = values
            .as_chunks::<PRODUCTION_VOCAB>()
            .0
            .iter()
            .map(|row| device_pair(&row.iter().map(|v| v.sqrt()).collect::<Vec<_>>()))
            .collect();
        assert_eq!(pairs(got), want, "step {step}");
    }
}

/// A logit the graph overflows, upward or downward, is flagged and never picked, and so is a logit of FP16's
/// largest value (65504, either sign): only a magnitude below it is finite to the pick. The device saturates the
/// matrix product's overflows here to exactly +-65504, so nothing but the strict edge flags them.
///
/// Mutation: compare with `LessEqual` instead of `Less` in `lower_greedy_pick`; the saturated overflows and the
/// inputs of 65504 are picked with no flag. Mutation: take the flag from the largest value's index (`first_bad`
/// to `largest` in `lower_greedy_pick`); the downward overflow flags another index. (An infinite edge in
/// `lower_eqn` is no mutation on the device: the pick behaves as with 65504, as though the vendor compiler
/// saturated the constant too.)
#[test]
fn an_overflow_or_a_logit_at_the_range_edge_is_flagged_and_never_picked() {
    let Some(mut npu) = npu() else {
        return;
    };
    const V: usize = 5000;
    let w: Vec<f32> = (0..2 * V)
        .map(|i| match i {
            17 => 400.0,
            i if i == V + 33 => 2.0,
            i => (i % 11) as f32 * 0.01,
        })
        .collect();
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f32s(&[3, 2])).unwrap();
    let weight = b.constant("w", f32s(&[2, V])).unwrap();
    let logits = b.matmul(x, weight).unwrap();
    let picked = b
        .sample_token(SampleRule::Greedy, logits, None, None, None)
        .unwrap();
    let graph = b.finish(picked).unwrap();
    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = WeightStore::builder();
    store
        .insert(
            "w",
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, vec![2, V], StoredBytes::from(bytes)).unwrap(),
            ),
        )
        .unwrap();
    let activations = [200.0, 0.0, 0.0, 1.0, -200.0, 0.0];
    let fixture = Fixture {
        name: "greedy_over_overflow",
        graph,
        store: store.build(),
        steps: vec![x_step(&[3, 2], &activations)],
    };
    let target = npu.engine.device().target();
    let outputs = run_outputs(&mut npu.engine, target, &fixture).unwrap();
    // Row 0 overflows upward at 17 and row 2 downward, row 1 is the second weight row's pick.
    assert_eq!(pairs(&outputs[0]), [(0, 17), (33, -1), (0, 17)]);

    // Logits an input carries, which the range check admits up to 65504 itself: at the edge they are not
    // finite to the pick, and the largest FP16 value below it is.
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f32s(&[1, 16])).unwrap();
    let picked = b
        .sample_token(SampleRule::Greedy, x, None, None, None)
        .unwrap();
    let graph = b.finish(picked).unwrap();
    let spiked = |at: usize, value: f32| {
        let mut row = [1.0f32; 16];
        row[at] = value;
        x_step(&[1, 16], &row)
    };
    let fixture = Fixture {
        name: "greedy_at_the_edge",
        graph,
        store: WeightStore::builder().build(),
        steps: vec![spiked(9, EDGE), spiked(3, -EDGE), spiked(11, 65_472.0)],
    };
    let outputs = run_outputs(&mut npu.engine, target, &fixture).unwrap();
    assert_eq!(pairs(&outputs[0]), [(0, 9)], "at the edge");
    assert_eq!(pairs(&outputs[1]), [(0, 3)], "at the negative edge");
    assert_eq!(pairs(&outputs[2]), [(11, -1)], "below the edge");
}

/// The parity cases over constant logits: those inside the contract's range pick exactly (their narrowing to
/// FP16 keeps the planted maxima), and one holding a value outside it, a NaN or a masked logit, is refused at
/// its upload. Signed zeros are equal, so the lowest index of either wins.
///
/// Mutation: in `lower_greedy_pick` swap the branches of the token's select (`zero_token` for `largest`); a
/// clean row picks 0.
#[test]
fn constant_logits_pick_exactly_or_are_refused_at_their_upload() {
    let Some(mut npu) = npu() else {
        return;
    };
    let mut admitted = Vec::new();
    for GreedyCase { fixture, expected } in greedy_cases() {
        let inside = fixture.store.iter().all(|(_, weight)| match weight {
            WeightEntry::Dense(dense) => dense
                .bytes()
                .as_slice()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| f32::from_le_bytes(word))
                .all(|v| v.abs() <= EDGE),
            other => panic!("the parity cases are dense: {other:?}"),
        });
        let target = npu.engine.device().target();
        let ran = run_outputs(&mut npu.engine, target, &fixture);
        if inside {
            let outputs = ran.unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
            assert_eq!(pairs(&outputs[0]), expected, "{}", fixture.name);
            admitted.push(fixture.name);
        } else {
            let error = format!("{:?}", ran.expect_err(fixture.name));
            assert!(
                error.contains("NarrowingRangeUpload"),
                "{}: {error}",
                fixture.name
            );
        }
    }
    assert_eq!(
        admitted,
        ["greedy_unique_maxima", "greedy_tie_across_a_chunk_boundary"]
    );

    let zeros: Vec<f32> = {
        let mut rows = vec![-1.0f32; 3 * 5000];
        for (row, edits) in [
            [(3000, 0.0), (2000, -0.0)],
            [(10, 0.0), (4000, -0.0)],
            [(4999, -0.0), (1024, -0.0)],
        ]
        .iter()
        .enumerate()
        {
            for &(i, v) in edits {
                rows[row * 5000 + i] = v;
            }
        }
        rows
    };
    let b = Builder::for_tests();
    let logits = b.constant("logits", f32s(&[3, 5000])).unwrap();
    let picked = b
        .sample_token(SampleRule::Greedy, logits, None, None, None)
        .unwrap();
    let graph = b.finish(picked).unwrap();
    let bytes: Vec<u8> = zeros.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = WeightStore::builder();
    store
        .insert(
            "logits",
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, vec![3, 5000], StoredBytes::from(bytes)).unwrap(),
            ),
        )
        .unwrap();
    let fixture = Fixture {
        name: "greedy_signed_zeros",
        graph,
        store: store.build(),
        steps: vec![Vec::new()],
    };
    let target = npu.engine.device().target();
    let outputs = run_outputs(&mut npu.engine, target, &fixture).unwrap();
    assert_eq!(pairs(&outputs[0]), [(2000, -1), (10, -1), (1024, -1)]);
}
