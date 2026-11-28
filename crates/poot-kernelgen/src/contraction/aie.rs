//! The AIE schedule of a dense F32 contraction (POOT-1283): `[M, K] x [K, N]` cut into tiles that AIE cores run
//! one after the other and side by side.
//!
//! The cut has two directions. Along `N` the output is split over `tiles` compute tiles: each owns `N / tiles`
//! adjacent output columns and the matching columns of `B`, and every tile reads the whole `A`. Along `K` the
//! operands are streamed in `steps` runs of `K / steps`: a tile holds its `[M, N / tiles]` output while the runs
//! arrive, the first run computes it and every later one adds to it. `M` is not cut.
//!
//! A tile program is the ordinary serial matmul over one run's shapes, serialized by
//! [`crate::serialized_schedule`]: there is no second generator. Because the partial sum a tile holds is exactly
//! the accumulator the uncut loop carries, every tiling of one contraction computes the same bits, and one
//! numerical contract ([`contraction_contract`]) describes them all.
//!
//! Which cut fits a part is the NPU's question (its tile memory and DMA limits), not this module's: it takes the
//! tiling as given.

use poot_kernel_ir::Body;

use crate::KernelGenError;
use crate::helpers::BodyLimits;
use crate::request::{ContractionSpec, Fold, KernelRequest, MatmulShapes, SerializedGenerated};
use crate::{ErrorBound, NumericalContract, serialized_schedule};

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

/// The tile programs of one [`ContractionTiling`]. Each takes the parameters `(A run [M, K'], B run [K', N'],
/// C tile [M, N'])` with `K' = K / steps` and `N' = N / tiles`.
#[derive(Debug)]
pub struct AieContractionSchedule {
    /// The request of the first run's program: the identity of the schedule's tile kernel.
    pub request: KernelRequest,
    /// The program of the first run, `C = A @ B`; its contract is the whole contraction's.
    pub first: SerializedGenerated,
    /// The program of every later run, `C += A @ B`; `None` when the whole `K` arrives in one run.
    pub carried: Option<Body>,
}

/// The tile programs of `tiling`.
pub fn aie_contraction_schedule(
    tiling: ContractionTiling,
    limits: &BodyLimits,
) -> Result<AieContractionSchedule, KernelGenError> {
    let (m, run_k, tile_n) = (tiling.m, tiling.run_k(), tiling.tile_n());
    let shapes = MatmulShapes {
        out_shape: vec![m, tile_n],
        a_shape: vec![m, run_k],
        b_shape: vec![run_k, tile_n],
    };
    let fold = Fold::flat(m.saturating_mul(tile_n));
    let request = KernelRequest::Contraction(ContractionSpec::Serial {
        dt: poot_kernel_ir::Ty::F32,
        epilogue: None,
        shapes: shapes.clone(),
        fold,
    });
    let mut first = serialized_schedule(&request, limits)?;
    first.contract = contraction_contract(tiling.k);
    let carried = (tiling.steps > 1)
        .then(|| {
            serialized_schedule(
                &KernelRequest::Contraction(ContractionSpec::Accumulate { shapes, fold }),
                limits,
            )
            .map(|schedule| schedule.body)
        })
        .transpose()?;
    Ok(AieContractionSchedule {
        request,
        first,
        carried,
    })
}

#[cfg(test)]
mod tests;
