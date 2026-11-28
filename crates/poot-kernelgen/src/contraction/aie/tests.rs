//! Tier-1 rows of the AIE contraction schedule: every tiling's tile programs, run on the kernel IR interpreter in
//! the order the cores run them, assemble the sequential contraction bit for bit. Model-free.

use std::num::NonZeroUsize;

use poot_kernel_ir::interp::{Buffer, run};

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
    let schedule = aie_contraction_schedule(tiling, &roomy()).unwrap();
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
