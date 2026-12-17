//! Tier-1 rows of the AIE contraction schedule: every tiling's tile programs, run on the kernel IR interpreter in
//! the order the cores run them, assemble the sequential contraction bit for bit. Model-free.

use std::num::NonZeroUsize;

use poot_eval::{EvalOptions, Value};
use poot_graph_ir::{Builder, FragmentDtype, OperandPrecision, Slot, TensorType};
use poot_kernel_ir::interp::{Buffer, run};
use poot_tensor::float::{bf16_to_f32, f32_to_bf16};
use poot_tensor::{DType, HostTensor};

use super::*;

fn roomy() -> BodyLimits {
    BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 16).unwrap(),
    }
}

/// `n` values of a xorshift stream: small integers when `integers`, else floats in `[-1, 1)` whose sums round.
fn values(n: usize, seed: u64, integers: bool) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if integers {
                (state % 17) as f32 - 8.0
            } else {
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            }
        })
        .collect()
}

/// The contraction as defined: for each output the products are added in `k` order in f32.
fn sequential(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    (0..m * n)
        .map(|i| {
            (0..k).fold(0.0f32, |sum, kk| {
                sum + a[(i / n) * k + kk] * b[kk * n + i % n]
            })
        })
        .collect()
}

/// `tiling` as its cores run it: each tile takes its columns of `B`, then runs the first program over the first
/// run of `K` and the carried program over every later run, into the tile's own output.
fn tiled(tiling: ContractionTiling, a: &[f32], b: &[f32]) -> Vec<f32> {
    let schedule = aie_contraction_schedule(tiling, AieMultiply::ScalarF32, &roomy()).unwrap();
    let (m, k, n) = (tiling.m(), tiling.k(), tiling.n());
    let (run_k, tile_n) = (tiling.run_k(), tiling.tile_n());
    assert_eq!(schedule.carried.is_some(), tiling.steps() > 1);
    let mut out = vec![f32::NAN; m * n];
    for tile in 0..tiling.tiles() {
        // The tile's output holds garbage before its first run, as a fifo buffer does.
        let mut c = Buffer::from_f32s(&vec![f32::NAN; m * tile_n]);
        for step in 0..tiling.steps() {
            let k0 = step * run_k;
            let a_run: Vec<f32> = (0..m)
                .flat_map(|row| a[row * k + k0..row * k + k0 + run_k].to_vec())
                .collect();
            let b_run: Vec<f32> = (k0..k0 + run_k)
                .flat_map(|kk| b[kk * n + tile * tile_n..kk * n + (tile + 1) * tile_n].to_vec())
                .collect();
            let body = match (step, &schedule.carried) {
                (0, _) => &schedule.first.body,
                (_, Some(carried)) => carried,
                (_, None) => unreachable!("one run has no later run"),
            };
            let mut buffers = [Buffer::from_f32s(&a_run), Buffer::from_f32s(&b_run), c];
            run(body, [1, 1, 1], &mut buffers).unwrap();
            let [_, _, produced] = buffers;
            c = produced;
        }
        for (i, value) in c.to_f32s().unwrap().into_iter().enumerate() {
            out[(i / tile_n) * n + tile * tile_n + i % tile_n] = value;
        }
    }
    out
}

/// Every tiling of one contraction (one tile and one run, runs of `K` alone, tiles of `N` alone, both) assembles
/// the sequential contraction: exactly for small integers, and bit for bit for floats whose sums round, which is
/// why one contract describes every tiling. Mutation: start the carried program's accumulator at zero (the
/// `AccumulatorStart::Carried` arm of `matmul_batched_impl` reading `0.0`); every tiling of more than one run
/// goes red. Mutation: swap the K-loop operand index in `matmul_batched_impl` (read `a[pb]` and `b[pa]`); every
/// tiling goes red.
#[test]
fn every_tiling_assembles_the_sequential_contraction() {
    let (m, k, n) = (3, 12, 8);
    for integers in [true, false] {
        let a = values(m * k, 0x9E37_79B9, integers);
        let b = values(k * n, 0x517C_C1B7, integers);
        let want = sequential(&a, &b, m, k, n);
        for (tiles, steps) in [(1, 1), (1, 3), (1, 12), (2, 1), (4, 1), (2, 4), (8, 6)] {
            let tiling = ContractionTiling::new(m, k, n, tiles, steps).unwrap();
            let got = tiled(tiling, &a, &b);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&got),
                bits(&want),
                "{tiles} tiles x {steps} runs (integers: {integers})"
            );
        }
    }
}

/// `n` values spread over 24 binades, of both signs, with random mantissas: their f32 sums round, so any other
/// order of the adds, or any other rounding of an operand, computes different bits.
fn heavy_tailed(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mantissa = 1.0 + (state & 0x7f_ffff) as f32 / (1u64 << 23) as f32;
            let exponent = ((state >> 24) % 25) as i32 - 12;
            let sign = if state >> 63 == 0 { 1.0 } else { -1.0 };
            sign * mantissa * 2f32.powi(exponent)
        })
        .collect()
}

/// The CPU oracle of `[m, k] x [k, n]` read as bf16: `poot-eval`'s evaluation of the narrowed `MatMul`, over
/// the operands as bound.
fn narrowed_oracle(
    [m, k, n]: [usize; 3],
    (a_operand, a): (FragmentOperand, &[f32]),
    (b_operand, b): (FragmentOperand, &[f32]),
) -> Vec<f32> {
    let builder = Builder::for_tests();
    let dtype = |operand| match operand {
        FragmentOperand::F32 => DType::F32,
        FragmentOperand::Bf16 => DType::BF16,
    };
    let slot = |name, shape: Vec<usize>, operand| {
        builder
            .slot_named(
                Slot::Activation,
                name,
                TensorType::new(shape, dtype(operand)),
            )
            .unwrap()
    };
    let (x, y) = (
        slot("a", vec![m, k], a_operand),
        slot("b", vec![k, n], b_operand),
    );
    // A `MatMul` stores its first operand's dtype, so a BF16 `A` is compared on the F32 sums before its
    // store, which the F32 spelling of the same words has.
    let x = if a_operand == FragmentOperand::Bf16 {
        builder.cast(x, DType::F32).unwrap()
    } else {
        x
    };
    let out = builder
        .matmul_as(x, y, OperandPrecision::Narrow(FragmentDtype::Bf16))
        .unwrap();
    let graph = builder.finish(out).unwrap();
    let host = |shape: Vec<usize>, operand, values: &[f32]| match operand {
        FragmentOperand::F32 => HostTensor::f32(shape, values.to_vec()),
        FragmentOperand::Bf16 => {
            HostTensor::bf16(shape, values.iter().map(|&v| f32_to_bf16(v)).collect())
        }
    };
    let inputs = graph
        .inputs()
        .iter()
        .map(|&id| {
            let value = match graph.meta(id).name().as_deref() {
                Some("activation.a") => host(vec![m, k], a_operand, a),
                Some("activation.b") => host(vec![k, n], b_operand, b),
                other => panic!("an unexpected input {other:?}"),
            };
            (id, Value::Host(value))
        })
        .collect();
    let evaluation = poot_eval::eval(&graph, &inputs, EvalOptions::default()).unwrap();
    let Value::Host(output) = evaluation.output else {
        panic!("a host result");
    };
    output.to_f32().unwrap().to_vec()
}

fn operand_buffer(operand: FragmentOperand, values: &[f32]) -> Buffer {
    match operand {
        FragmentOperand::F32 => Buffer::from_f32s(values),
        FragmentOperand::Bf16 => Buffer::from_halves(poot_kernel_ir::Ty::BF16, values),
    }
}

/// `tiling` over the matrix unit as its cores run it: each run of each tile laid out in the order of its
/// [`FragmentBlocks`] (which `A` and `B` fragment each element of a run is in), the first program over the first run and the carried program over every later one, into
/// the tile's own output.
fn tiled_fragments(
    tiling: ContractionTiling,
    operands: [FragmentOperand; 2],
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let [a_operand, b_operand] = operands;
    let schedule = aie_contraction_schedule(
        tiling,
        AieMultiply::Bf16Fragments {
            a: a_operand,
            b: b_operand,
            out: FragmentOperand::F32,
        },
        &roomy(),
    )
    .unwrap();
    let (m, k, n) = (tiling.m(), tiling.k(), tiling.n());
    let (run_k, tile_n) = (tiling.run_k(), tiling.tile_n());
    let blocks = tiling.fragment_blocks().unwrap();
    let (a_fragment, b_fragment) = FragmentBlocks::fragment_elements();
    assert_eq!(schedule.carried.is_some(), tiling.steps() > 1);
    let mut out = vec![f32::NAN; m * n];
    for tile in 0..tiling.tiles() {
        let mut c = Buffer::from_f32s(&vec![f32::NAN; m * tile_n]);
        for step in 0..tiling.steps() {
            let k0 = step * run_k;
            let mut a_run = vec![f32::NAN; m * run_k];
            let mut b_run = vec![f32::NAN; run_k * tile_n];
            for kb in 0..blocks.k_blocks {
                for mb in 0..blocks.full_row_blocks() {
                    let at = blocks.a_fragment(mb, kb);
                    for i in 0..a_fragment {
                        let (row, column) = (mb * 4 + i / 8, k0 + kb * 8 + i % 8);
                        a_run[at + i] = a[row * k + column];
                    }
                }
                for nb in 0..blocks.column_blocks {
                    let at = blocks.b_fragment(kb, nb);
                    for i in 0..b_fragment {
                        let (row, column) = (k0 + kb * 8 + i / 8, tile * tile_n + nb * 8 + i % 8);
                        b_run[at + i] = b[row * n + column];
                    }
                }
            }
            let body = match (step, &schedule.carried) {
                (0, _) => &schedule.first.body,
                (_, Some(carried)) => carried,
                (_, None) => unreachable!("one run has no later run"),
            };
            let mut buffers = [
                operand_buffer(a_operand, &a_run),
                operand_buffer(b_operand, &b_run),
                c,
            ];
            run(body, [1, 1, 1], &mut buffers).unwrap();
            let [_, _, produced] = buffers;
            c = produced;
        }
        for (i, value) in c.to_f32s().unwrap().into_iter().enumerate() {
            out[(i / tile_n) * n + tile * tile_n + i % tile_n] = value;
        }
    }
    out
}

/// POOT-1665: every tiling of a contraction over the matrix unit assembles the CPU oracle's narrowed `MatMul`
/// bit for bit on the interpreter, over heavy-tailed operands bound as BF16 or as F32 (which the program rounds
/// to nearest even): the operands are read in the unit's blocks, every element accumulated in `k` order across
/// blocks and runs. This also pins the interpreter against `poot-eval` on rounding data (POOT-1664 review),
/// which is what makes it the unit's oracle: the data is asserted to tell a reversed `k` order apart.
///
/// Mutation: swap the K-loop operand index in `tile_program` (find `A`'s fragment with `B`'s blocks and
/// `B`'s with `A`'s); every case goes red. Mutation: start the carried program's accumulator at zero
/// (`WmmaZero` when initializing the accumulator whatever `carried`); every streamed case goes red. Mutation: reverse the
/// interpreter's `k` loop in `wmma_mma`; every case goes red.
#[test]
fn every_fragment_tiling_assembles_the_narrowed_oracle_bit_for_bit() {
    use FragmentOperand::{Bf16, F32};
    let [m, k, n] = [8, 32, 24];
    let (a, b) = (
        heavy_tailed(m * k, 0x9E37_79B9),
        heavy_tailed(k * n, 0x517C_C1B7),
    );
    for operands in [[F32, Bf16], [F32, F32], [Bf16, Bf16]] {
        let want = narrowed_oracle([m, k, n], (operands[0], &a), (operands[1], &b));
        for (tiles, steps) in [(1, 1), (1, 2), (1, 4), (3, 1), (3, 4)] {
            let tiling = ContractionTiling::new(m, k, n, tiles, steps).unwrap();
            let got = tiled_fragments(tiling, operands, &a, &b);
            let differing: Vec<usize> = (0..m * n)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .collect();
            assert!(
                differing.is_empty(),
                "{operands:?} {tiles} tiles x {steps} runs: {} of {} elements differ, first {}: {} where the \
                 oracle has {}",
                differing.len(),
                m * n,
                differing[0],
                got[differing[0]],
                want[differing[0]]
            );
        }
        // The data tells the order of the adds apart: the same products added from the last `k` to the first
        // round to other bits.
        let rounded = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let reversed: Vec<f32> = (0..m * n)
            .map(|i| {
                (0..k).rev().fold(0.0f32, |sum, kk| {
                    sum + rounded(a[(i / n) * k + kk]) * rounded(b[kk * n + i % n])
                })
            })
            .collect();
        assert!(
            reversed
                .iter()
                .zip(&want)
                .any(|(r, w)| r.to_bits() != w.to_bits()),
            "{operands:?}: the data does not tell a reversed k order apart"
        );
    }
}

/// A matrix-unit schedule cuts `K` and `N` into whole 8-element fragments (any positive `M >= 1` is admitted,
/// with partial tail row blocks padded in staging).
///
/// Mutation: round an extent up to a whole fragment in `FragmentBlocks::new`.
#[test]
fn a_fragment_schedule_that_does_not_cut_into_whole_fragments_is_refused() {
    let multiply = AieMultiply::Bf16Fragments {
        a: FragmentOperand::F32,
        b: FragmentOperand::Bf16,
        out: FragmentOperand::F32,
    };
    // A run of K of 12, and a tile of 4 columns.
    for (m, k, n, tiles, steps) in [(4, 24, 8, 1, 2), (4, 16, 8, 2, 1)] {
        let tiling = ContractionTiling::new(m, k, n, tiles, steps).unwrap();
        assert_eq!(tiling.fragment_blocks(), None);
        let error = aie_contraction_schedule(tiling, multiply, &roomy()).unwrap_err();
        assert!(
            matches!(error, KernelGenError::Unsupported { .. }),
            "{error}"
        );
    }
}

/// Tail-row (`M = 1` vocab head, `M = 6` full + partial) and transposed row-major `B` (`[run_n, run_k]`)
/// fragment programs match the CPU narrowed oracle bit for bit across both single-step and carried runs.
#[test]
fn tail_row_and_transposed_fragment_programs_match_oracle_bit_for_bit() {
    use FragmentOperand::{Bf16, F32};
    for (m, k, n, steps) in [
        (1, 32, 16, 1),
        (1, 32, 16, 4),
        (6, 32, 16, 1),
        (6, 32, 16, 4),
    ] {
        let a = heavy_tailed(m * k, 0x1234_5678 + m as u64);
        let b = heavy_tailed(k * n, 0x8765_4321 + steps as u64);
        let b_ref = &b;
        let b_t: Vec<f32> = (0..n)
            .flat_map(|col| (0..k).map(move |row| b_ref[row * n + col]))
            .collect();
        for operands in [[F32, Bf16], [Bf16, Bf16], [F32, F32]] {
            let want = narrowed_oracle([m, k, n], (operands[0], &a), (operands[1], &b));
            let tiling = ContractionTiling::new(m, k, n, 1, steps).unwrap();
            let blocks = tiling.fragment_blocks().unwrap();
            let run_k = tiling.run_k();
            for transposed in [false, true] {
                let multiply = if transposed {
                    AieMultiply::Bf16FragmentsTransposed {
                        a: operands[0],
                        b: operands[1],
                        out: FragmentOperand::F32,
                    }
                } else {
                    AieMultiply::Bf16Fragments {
                        a: operands[0],
                        b: operands[1],
                        out: FragmentOperand::F32,
                    }
                };
                let schedule = aie_contraction_schedule(tiling, multiply, &roomy()).unwrap();
                let mut c = Buffer::from_f32s(&vec![f32::NAN; m * n]);
                for step in 0..steps {
                    let k0 = step * run_k;
                    // A layout: [run_k / 8, m, 8].
                    let mut a_run = Vec::with_capacity(m * run_k);
                    for kb in 0..blocks.k_blocks {
                        for row in 0..m {
                            for ki in 0..8 {
                                a_run.push(a[row * k + k0 + kb * 8 + ki]);
                            }
                        }
                    }
                    // B layout: untransposed [n/8, run_k, 8]; transposed row-major [n, run_k].
                    let mut b_run = Vec::with_capacity(run_k * n);
                    if transposed {
                        for col in 0..n {
                            b_run.extend_from_slice(&b_t[col * k + k0..col * k + k0 + run_k]);
                        }
                    } else {
                        for nb in 0..blocks.column_blocks {
                            for kk in 0..run_k {
                                for ni in 0..8 {
                                    b_run.push(b[(k0 + kk) * n + nb * 8 + ni]);
                                }
                            }
                        }
                    }
                    let body = match (step, &schedule.carried) {
                        (0, _) => &schedule.first.body,
                        (_, Some(carried)) => carried,
                        (_, None) => unreachable!(),
                    };
                    let mut buffers = [
                        operand_buffer(operands[0], &a_run),
                        operand_buffer(operands[1], &b_run),
                        c,
                    ];
                    run(body, [1, 1, 1], &mut buffers).unwrap();
                    c = buffers.into_iter().nth(2).unwrap();
                }
                let got = c.to_f32s().unwrap();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "m={m} k={k} n={n} steps={steps} operands={operands:?} transposed={transposed}"
                );
            }
        }
    }
}

/// A tiling cuts evenly or is not a tiling. Mutation: drop a divisibility check in `ContractionTiling::new`.
#[test]
fn a_tiling_that_does_not_cut_evenly_is_not_a_tiling() {
    assert!(ContractionTiling::new(3, 12, 8, 3, 1).is_none());
    assert!(ContractionTiling::new(3, 12, 8, 1, 5).is_none());
    assert!(ContractionTiling::new(3, 12, 8, 0, 1).is_none());
    assert!(ContractionTiling::new(0, 12, 8, 1, 1).is_none());
    let tiling = ContractionTiling::new(3, 12, 8, 4, 3).unwrap();
    assert_eq!((tiling.run_k(), tiling.tile_n()), (4, 2));
}

/// CPU oracle of `MatMul(BF16, BF16) -> BF16` (`poot-eval` accumulates in `f32` in `k` order and narrows once
/// to RNE `BF16` on store), returning the raw `u16` BF16 bit patterns.
fn bf16_output_oracle([m, k, n]: [usize; 3], a: &[f32], b: &[f32]) -> Vec<u16> {
    let builder = Builder::for_tests();
    let x = builder
        .slot_named(
            Slot::Activation,
            "a",
            TensorType::new(vec![m, k], DType::BF16),
        )
        .unwrap();
    let y = builder
        .slot_named(
            Slot::Activation,
            "b",
            TensorType::new(vec![k, n], DType::BF16),
        )
        .unwrap();
    let out = builder
        .matmul_as(x, y, OperandPrecision::Narrow(FragmentDtype::Bf16))
        .unwrap();
    let graph = builder.finish(out).unwrap();
    let to_bf16 = |shape: Vec<usize>, values: &[f32]| {
        HostTensor::bf16(shape, values.iter().map(|&v| f32_to_bf16(v)).collect())
    };
    let inputs = graph
        .inputs()
        .iter()
        .map(|&id| {
            let value = match graph.meta(id).name().as_deref() {
                Some("activation.a") => to_bf16(vec![m, k], a),
                Some("activation.b") => to_bf16(vec![k, n], b),
                other => panic!("unexpected input {other:?}"),
            };
            (id, Value::Host(value))
        })
        .collect();
    let evaluation = poot_eval::eval(&graph, &inputs, EvalOptions::default()).unwrap();
    let Value::Host(output) = evaluation.output else {
        panic!("expected a host result");
    };
    assert_eq!(output.dtype(), DType::BF16);
    output
        .to_f32()
        .unwrap()
        .iter()
        .map(|&v| f32_to_bf16(v))
        .collect()
}

/// Execute a BF16-output fragment contraction tiling (`k_steps == 1`, `k_steps == 2`, or `k_steps > 2`,
/// untransposed or transposed `B`, full or tail rows) on the kernel IR interpreter and return the `u16` BF16
/// bits.
fn run_bf16_fragment_tiling(
    tiling: ContractionTiling,
    b_transposed: bool,
    a: &[f32],
    b: &[f32],
) -> Vec<u16> {
    let multiply = if b_transposed {
        AieMultiply::Bf16FragmentsTransposed {
            a: FragmentOperand::Bf16,
            b: FragmentOperand::Bf16,
            out: FragmentOperand::Bf16,
        }
    } else {
        AieMultiply::Bf16Fragments {
            a: FragmentOperand::Bf16,
            b: FragmentOperand::Bf16,
            out: FragmentOperand::Bf16,
        }
    };
    let schedule = aie_contraction_schedule(tiling, multiply, &roomy()).unwrap();
    assert_eq!(
        schedule.first.contract.id,
        "bf16-contraction-aie2p-mmul-bf16-v1"
    );
    assert_eq!(schedule.first.accesses.len(), 3);
    assert_eq!(
        schedule.first.accesses[2].element,
        poot_target::ElementKind::Bf16
    );
    let steps = tiling.k_steps();
    assert_eq!(schedule.last.is_some(), steps > 1);
    assert_eq!(schedule.carried.is_some(), steps > 2);
    let expected_params = if steps > 1 { 4 } else { 3 };
    assert_eq!(schedule.first.body.param_count, expected_params);
    if let Some(carried) = &schedule.carried {
        assert_eq!(carried.param_count, expected_params);
    }
    if let Some(last) = &schedule.last {
        assert_eq!(last.param_count, expected_params);
    }

    let (m, k, n) = (tiling.m(), tiling.k(), tiling.n());
    let (run_k, tile_n) = (tiling.run_k(), tiling.tile_n());
    let blocks = tiling.fragment_blocks().unwrap();
    let b_t: Vec<f32> = (0..n)
        .flat_map(|col| (0..k).map(move |row| b[row * n + col]))
        .collect();
    let mut out = vec![0u16; m * n];
    for tile in 0..tiling.tiles() {
        let mut c = Buffer::from_halves(poot_kernel_ir::Ty::BF16, &vec![f32::NAN; m * tile_n]);
        let mut scratch = Buffer::from_f32s(&vec![f32::NAN; m * tile_n]);
        for step in 0..steps {
            let k0 = step * run_k;
            let mut a_run = Vec::with_capacity(m * run_k);
            for kb in 0..blocks.k_blocks {
                for row in 0..m {
                    for ki in 0..8 {
                        a_run.push(a[row * k + k0 + kb * 8 + ki]);
                    }
                }
            }
            let mut b_run = Vec::with_capacity(run_k * tile_n);
            if b_transposed {
                for col in 0..tile_n {
                    let gcol = tile * tile_n + col;
                    b_run.extend_from_slice(&b_t[gcol * k + k0..gcol * k + k0 + run_k]);
                }
            } else {
                for nb in 0..blocks.column_blocks {
                    for kk in 0..run_k {
                        for ni in 0..8 {
                            b_run.push(b[(k0 + kk) * n + tile * tile_n + nb * 8 + ni]);
                        }
                    }
                }
            }
            let body = if step == 0 {
                &schedule.first.body
            } else if step + 1 == steps {
                schedule.last.as_ref().expect("last body for steps > 1")
            } else {
                schedule
                    .carried
                    .as_ref()
                    .expect("carried body for steps > 2")
            };
            if steps > 1 {
                let mut buffers = [
                    operand_buffer(FragmentOperand::Bf16, &a_run),
                    operand_buffer(FragmentOperand::Bf16, &b_run),
                    c,
                    scratch,
                ];
                run(body, [1, 1, 1], &mut buffers).unwrap();
                let [_, _, out_buf, scratch_buf] = buffers;
                c = out_buf;
                scratch = scratch_buf;
            } else {
                let mut buffers = [
                    operand_buffer(FragmentOperand::Bf16, &a_run),
                    operand_buffer(FragmentOperand::Bf16, &b_run),
                    c,
                ];
                run(body, [1, 1, 1], &mut buffers).unwrap();
                let [_, _, out_buf] = buffers;
                c = out_buf;
            }
        }
        let tile_bits: Vec<u16> = c
            .to_halves()
            .unwrap()
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        for (i, bits) in tile_bits.into_iter().enumerate() {
            out[(i / tile_n) * n + tile * tile_n + i % tile_n] = bits;
        }
    }
    out
}

/// POOT-1666: BF16-result fragment schedules (`SingleBf16` for `k_steps == 1`, `FirstScratchBf16` +
/// `LastScratchBf16` for `k_steps == 2`, and `FirstScratchBf16` + `CarriedScratchBf16` + `LastScratchBf16` for
/// `k_steps > 2`, over full and tail rows, multi-tile, and untransposed/transposed `B`) accumulate in `f32`
/// across K steps and narrow once to RNE `BF16` on the final step, matching the CPU oracle bit for bit.
///
/// Includes targeted data where step 0 produces `256.75` (rounds to `256.0` in BF16) and later steps add
/// `0.75` each: rounding once gives `258.0` / `260.0`, while per-step BF16 rounding stays at `256.0`.
///
/// Mutation: keep the running sum in the BF16 output buffer (round every step instead of accumulating in F32
/// scratch); the K-streamed rounding-once assertions fail.
#[test]
fn bf16_result_fragment_tilings_narrow_once_and_match_oracle_bit_for_bit() {
    // 1. Heavy-tailed random data over full rows, tail rows (M = 1, M = 6), multi-tile, and transposed B.
    for (m, k, n, tiles, steps) in [
        (8, 32, 24, 1, 1),
        (8, 32, 24, 1, 2),
        (8, 32, 24, 1, 4),
        (8, 32, 24, 3, 4),
        (1, 32, 16, 1, 1),
        (1, 32, 16, 1, 2),
        (1, 32, 16, 1, 4),
        (6, 32, 16, 1, 1),
        (6, 32, 16, 1, 2),
        (6, 32, 16, 1, 4),
    ] {
        let a = heavy_tailed(m * k, 0x1666_0001 + m as u64);
        let b = heavy_tailed(k * n, 0x1666_0002 + steps as u64);
        let want = bf16_output_oracle([m, k, n], &a, &b);
        let tiling = ContractionTiling::new(m, k, n, tiles, steps).unwrap();
        for b_transposed in [false, true] {
            let got = run_bf16_fragment_tiling(tiling, b_transposed, &a, &b);
            assert_eq!(
                got, want,
                "m={m} k={k} n={n} tiles={tiles} steps={steps} transposed={b_transposed}"
            );
        }
    }

    // 2. Targeted data where per-step BF16 rounding disagrees with rounding once (both k_steps = 2 and 4).
    for steps in [2usize, 4] {
        let (m, k, n) = (4, steps * 8, 8);
        let mut a = vec![0.0f32; m * k];
        let b = vec![1.0f32; k * n];
        for r in 0..m {
            // Step 0 sums to 256.0 + 0.75 = 256.75 (rounds to 256.0 in BF16 since ULP at 256 is 2.0).
            a[r * k] = 256.0;
            a[r * k + 1] = 0.75;
            // Every later step adds 0.75 (exact in BF16 and F32; lost if rounded per step against 256.0).
            for s in 1..steps {
                a[r * k + s * 8] = 0.75;
            }
        }
        let want = bf16_output_oracle([m, k, n], &a, &b);
        let per_step_bf16: Vec<u16> = (0..m * n)
            .map(|i| {
                let r = i / n;
                let mut acc = 0.0f32;
                for s in 0..steps {
                    let mut step_sum = acc;
                    for kk in s * 8..(s + 1) * 8 {
                        step_sum += a[r * k + kk] * b[kk * n + i % n];
                    }
                    acc = bf16_to_f32(f32_to_bf16(step_sum));
                }
                f32_to_bf16(acc)
            })
            .collect();
        assert_ne!(
            want, per_step_bf16,
            "steps={steps}: test data must distinguish per-step BF16 rounding from rounding once"
        );
        let tiling = ContractionTiling::new(m, k, n, 1, steps).unwrap();
        let got = run_bf16_fragment_tiling(tiling, false, &a, &b);
        assert_eq!(got, want, "steps={steps}: must match oracle bit for bit");
    }
}
