//! The AIE schedules of a dense contraction to F32 (POOT-1283, POOT-1665): `[M, K] x [K, N]` cut into tiles
//! that AIE cores run one after the other and side by side.
//!
//! The cut has two directions. Along `N` the output is split over `tiles` compute tiles: each owns `N / tiles`
//! adjacent output columns and the matching columns of `B`, and every tile reads the whole `A`. Along `K` the
//! operands are streamed in `steps` runs of `K / steps`: a tile holds its `[M, N / tiles]` output while the runs
//! arrive, the first run computes it and every later one adds to it. `M` is not cut.
//!
//! What a tile multiplies with is its [`AieMultiply`]:
//!
//! - The scalar F32 schedule's tile program is the ordinary serial matmul over one run's shapes, serialized by
//!   [`crate::serialized_schedule`]: there is no second generator. Because the partial sum a tile holds is
//!   exactly the accumulator the uncut loop carries, every tiling of one contraction computes the same bits, and
//!   one numerical contract ([`contraction_contract`]) describes them all.
//! - The matrix-unit schedule multiplies bf16 fragments into f32 accumulators ([`fragment`]), over operands
//!   that arrive in the unit's blocks ([`FragmentBlocks`]); it is the schedule of a contraction narrowed to
//!   bf16. A tiling's tiles and runs must cut into whole fragments ([`ContractionTiling::fragment_blocks`]).
//!   Its sums are in `k` order too, but the unit's adds are faithful rather than correctly rounded
//!   ([`fragment_contraction_contract`]).
//!
//! Which cut fits a part is the NPU's question (its tile memory and DMA limits), not this module's: it takes the
//! tiling as given.

mod fragment;

use poot_kernel_ir::Body;

use crate::KernelGenError;
use crate::helpers::BodyLimits;
use crate::request::{
    AieFragmentContraction, ContractionSpec, Fold, KernelRequest, MatmulShapes, SerializedGenerated,
};
use crate::{ErrorBound, NumericalContract, serialized_schedule};

pub(crate) use fragment::tile_program as fragment_tile_program;
pub use fragment::{FRAGMENT, FragmentBlocks, FragmentOperand};

/// How a `[M, K] x [K, N]` contraction is cut for AIE cores: `tiles` cores over `N`, `steps` runs over `K`.
/// Every constructed value cuts evenly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContractionTiling {
    m: usize,
    k: usize,
    n: usize,
    tiles: usize,
    steps: usize,
}

impl ContractionTiling {
    /// The cut of `[m, k] x [k, n]` into `tiles` slices of `n` and `steps` runs of `k`; `None` unless every
    /// extent is positive, `tiles` divides `n` and `steps` divides `k`.
    pub fn new(m: usize, k: usize, n: usize, tiles: usize, steps: usize) -> Option<Self> {
        let positive = [m, k, n, tiles, steps].iter().all(|&extent| extent > 0);
        (positive && n.is_multiple_of(tiles) && k.is_multiple_of(steps)).then_some(Self {
            m,
            k,
            n,
            tiles,
            steps,
        })
    }

    /// Output rows.
    pub const fn m(&self) -> usize {
        self.m
    }

    /// The contracted extent.
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Output columns.
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Compute tiles the output columns are split over.
    pub const fn tiles(&self) -> usize {
        self.tiles
    }

    /// Runs the contracted extent is streamed in.
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// The contracted extent of one run.
    pub const fn run_k(&self) -> usize {
        self.k / self.steps
    }

    /// The output columns of one tile.
    pub const fn tile_n(&self) -> usize {
        self.n / self.tiles
    }

    /// The matrix-unit blocks of one tile's run; `None` unless the rows, a run of `K` and a tile's columns are
    /// each whole fragments.
    pub fn fragment_blocks(&self) -> Option<FragmentBlocks> {
        FragmentBlocks::new(self.m, self.run_k(), self.tile_n())
    }
}

/// What the tiles of an AIE contraction multiply with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AieMultiply {
    /// The core's scalar F32 multiply-add, on exact F32 operands.
    ScalarF32,
    /// The core's bf16 matrix unit, `C[4, 8] += A[4, 8] @ B[8, 8]` into f32 accumulators, on operands read as
    /// bf16, each as bound.
    Bf16Fragments {
        /// How the left operand is bound.
        a: FragmentOperand,
        /// How the right operand is bound.
        b: FragmentOperand,
    },
}

/// The numerical contract of a serial F32 contraction over `k` terms on an AIE core. Each of the `k` products
/// rounds once to nearest and each of the `k` additions is faithful to within two units of the larger operand
/// ([`crate::AieOp`]'s add), and no partial sum exceeds the sum of the product magnitudes; `3k + 1` units of that
/// sum cover both, with the reference's own rounding. It does not depend on the tiling: every tiling adds the
/// products in the same order.
pub fn contraction_contract(k: usize) -> NumericalContract {
    NumericalContract {
        id: "f32-contraction-sequential-v1",
        bound: ErrorBound::TermsUlps(
            u32::try_from(k.saturating_mul(3).saturating_add(1)).unwrap_or(u32::MAX),
        ),
        domain: (f32::MIN, f32::MAX),
    }
}

/// The numerical contract of a contraction over `k` terms on the AIE core's bf16 matrix unit, against the CPU
/// oracle of the same narrowed contraction: the operands rounded to bf16 to nearest even (the core's own
/// conversion of an F32 operand under the mode every core sets, bit for bit), the products exact, and the sums
/// in f32 in `k` order. The sum of the product magnitudes is `S`.
///
/// The unit's adds are faithful, within one unit in the last place of the result (measured, POOT-1656), where
/// the oracle's round to nearest: each add errs by at most `2^-23 S` on the core and `2^-24 S` in the oracle,
/// so the two sums are within `1.5 k * 2^-23 S`. The unit also flushes a result below `2^-126` to zero, once
/// per term, which the second part covers. The terms are the narrowed operands' products. The largest
/// error `poot-npu`'s `aie_contraction` rows measured on XDNA2 (2026-12-01, data of both signs over 25
/// binades) is `0.124 k * 2^-23 S`.
///
/// **Domain.** The bound is promised while every product and every partial sum of the oracle is finite in f32,
/// and past that nothing is. The unit adds a product to its accumulator before it rounds, so a product of
/// magnitude `2^128` or more need not become an infinity: the unit may give a finite value where the oracle gives
/// an infinity, or an infinity where the oracle gives NaN. So a step that leaves the f32 range under the declared
/// semantics need not show as a non-finite result. [`NumericalContract::domain`], a range of operands, cannot
/// state this, since finite operands inside it do it. `poot-npu`'s
/// `past_the_f32_range_the_matrix_unit_need_not_match_the_oracle` pins it on XDNA2.
pub fn fragment_contraction_contract(k: usize) -> NumericalContract {
    let k = u32::try_from(k).unwrap_or(u32::MAX);
    NumericalContract {
        id: "bf16-contraction-aie2p-mmul-v1",
        bound: ErrorBound::FlushedTermsUlps {
            ulps: k.saturating_add(k.div_ceil(2)),
            flushes: k,
        },
        domain: (f32::MIN, f32::MAX),
    }
}

/// The tile programs of one [`ContractionTiling`]. Each takes the parameters `(A run [M, K'], B run [K', N'],
/// C tile [M, N'])` with `K' = K / steps` and `N' = N / tiles`, the matrix-unit programs' runs in the order of
/// their [`FragmentBlocks`].
#[derive(Debug)]
pub struct AieContractionSchedule {
    /// The request of the first run's program: the identity of the schedule's tile kernel.
    pub request: KernelRequest,
    /// The program of the first run, `C = A @ B`; its contract is the whole contraction's.
    pub first: SerializedGenerated,
    /// The program of every later run, `C += A @ B`; `None` when the whole `K` arrives in one run.
    pub carried: Option<Body>,
}

/// The tile programs of `tiling` multiplying with `multiply`.
pub fn aie_contraction_schedule(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    limits: &BodyLimits,
) -> Result<AieContractionSchedule, KernelGenError> {
    let (m, run_k, tile_n) = (tiling.m, tiling.run_k(), tiling.tile_n());
    let shapes = MatmulShapes {
        out_shape: vec![m, tile_n],
        a_shape: vec![m, run_k],
        b_shape: vec![run_k, tile_n],
    };
    let fold = Fold::flat(m.saturating_mul(tile_n));
    // The request of a run: the first one's, or a carried one's.
    let run = |carried: bool| {
        KernelRequest::Contraction(match multiply {
            AieMultiply::ScalarF32 if carried => ContractionSpec::Accumulate {
                shapes: shapes.clone(),
                fold,
            },
            AieMultiply::ScalarF32 => ContractionSpec::Serial {
                dt: poot_kernel_ir::Ty::F32,
                epilogue: None,
                shapes: shapes.clone(),
                fold,
            },
            AieMultiply::Bf16Fragments { a, b } => {
                ContractionSpec::AieFragment(AieFragmentContraction {
                    a,
                    b,
                    shapes: shapes.clone(),
                    carried,
                })
            }
        })
    };
    let request = run(false);
    let mut first = serialized_schedule(&request, limits)?;
    first.contract = match multiply {
        AieMultiply::ScalarF32 => contraction_contract(tiling.k),
        AieMultiply::Bf16Fragments { .. } => fragment_contraction_contract(tiling.k),
    };
    let carried = (tiling.steps > 1)
        .then(|| serialized_schedule(&run(true), limits).map(|schedule| schedule.body))
        .transpose()?;
    Ok(AieContractionSchedule {
        request,
        first,
        carried,
    })
}

#[cfg(test)]
mod tests;
