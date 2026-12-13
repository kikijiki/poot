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
    AieFragmentContraction, AieFragmentStep, ContractionSpec, Fold, KernelRequest, MatmulShapes,
    SerializedGenerated,
};
use crate::{ErrorBound, NumericalContract, serialized_schedule};

pub(crate) use fragment::tile_program as fragment_tile_program;
pub use fragment::{FRAGMENT, FragmentBlocks, FragmentOperand};

/// One run's scalar F32 tile program over a transposed checkpoint weight `W[N, K]`:
/// `C[m, n] = A[m, k] @ W[n, k]^T` (or `+=` when `carried`). When `b == FragmentOperand::Bf16`,
/// each BF16 weight element is widened to F32 on load.
pub(crate) fn scalar_transposed_tile_program(
    name: &str,
    b: FragmentOperand,
    m: usize,
    k: usize,
    n: usize,
    carried: bool,
) -> Body {
    use crate::data_movement::Cfg;
    use crate::emit::{copy, cu};
    use crate::helpers::{elem, ld, local, slice_dtype, slice_f32};
    use poot_kernel_ir::{BinOp, Constant, Operand, Place, Rvalue, Ty};

    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false),
        ld(slice_dtype(b.ty(), false), false),
        ld(slice_f32(true), true),
    ];
    let (a_buf, b_buf, out_buf) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let r = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(r), cu(m)),
        |cfg| {
            let a_row = cfg.bin(Ty::Usize, BinOp::Mul, copy(r), cu(k));
            let c_row = cfg.bin(Ty::Usize, BinOp::Mul, copy(r), cu(n));
            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(n)),
                |cfg| {
                    let b_row = cfg.bin(Ty::Usize, BinOp::Mul, copy(c), cu(k));
                    let c_idx = cfg.bin(Ty::Usize, BinOp::Add, copy(c_row), copy(c));
                    let init = if carried {
                        cfg.let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(out_buf, c_idx))))
                    } else {
                        cfg.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(0.0))))
                    };
                    let acc = cfg.var(Ty::F32, Rvalue::Use(copy(init)));
                    let p = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    cfg.while_(
                        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(p), cu(k)),
                        |cfg| {
                            let a_idx = cfg.bin(Ty::Usize, BinOp::Add, copy(a_row), copy(p));
                            let b_idx = cfg.bin(Ty::Usize, BinOp::Add, copy(b_row), copy(p));
                            let av =
                                cfg.let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(a_buf, a_idx))));
                            let bv = match b {
                                FragmentOperand::F32 => cfg
                                    .let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(b_buf, b_idx)))),
                                FragmentOperand::Bf16 => {
                                    let raw = cfg.let_(
                                        Ty::BF16,
                                        Rvalue::Use(Operand::Copy(elem(b_buf, b_idx))),
                                    );
                                    cfg.let_(
                                        Ty::F32,
                                        Rvalue::Cast {
                                            to: Ty::F32,
                                            operand: copy(raw),
                                        },
                                    )
                                }
                            };
                            let prod = cfg.bin(Ty::F32, BinOp::Mul, copy(av), copy(bv));
                            let sum = cfg.bin(Ty::F32, BinOp::Add, copy(acc), copy(prod));
                            cfg.assign(Place::local(acc), Rvalue::Use(copy(sum)));
                            let next_p = cfg.bin(Ty::Usize, BinOp::Add, copy(p), cu(1));
                            cfg.assign(Place::local(p), Rvalue::Use(copy(next_p)));
                        },
                    );
                    cfg.assign(elem(out_buf, c_idx), Rvalue::Use(copy(acc)));
                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                },
            );
            let next_r = cfg.bin(Ty::Usize, BinOp::Add, copy(r), cu(1));
            cfg.assign(Place::local(r), Rvalue::Use(copy(next_r)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    body
}

/// How a `[B, M, K] x [B, K, N]` (or `[M, K] x [N, K]` when transposed) contraction is cut for AIE cores:
///
/// - Sequential host invocations `[inv_b, inv_m, inv_n]` replay one linked chunk artifact over disjoint slices
///   of `[B, M, N]` (`inv_m == 1 || chunk_b == 1`).
/// - Inside one invocation, a 3D compute-tile grid `[tiles_b, tiles_m, tiles_n]` splits the chunk across
///   `tiles_b * tiles_m * tiles_n` cores.
/// - Inside one tile, at most one streaming dimension (`b_per_tile`, `m_steps`, `n_steps`, or `k_steps`) runs
///   multiple steps per invocation: only `k_steps > 1` accumulates into a held output via a `carried` body.
///
/// Every constructed value cuts evenly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContractionTiling {
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    inv_b: usize,
    inv_m: usize,
    inv_n: usize,
    tiles_b: usize,
    tiles_m: usize,
    tiles_n: usize,
    m_steps: usize,
    n_steps: usize,
    k_steps: usize,
}

impl ContractionTiling {
    /// The cut of `[m, k] x [k, n]` into `tiles` slices of `n` and `steps` runs of `k`; `None` unless every
    /// extent is positive, `tiles` divides `n` and `steps` divides `k`.
    pub fn new(m: usize, k: usize, n: usize, tiles: usize, steps: usize) -> Option<Self> {
        Self::with_grid([1, m, k, n], [1, 1, 1], [1, 1, tiles], [1, 1, steps])
    }

    /// The general cut of `[batch, m, k, n]` into sequential invocations `[inv_b, inv_m, inv_n]`, a per-invocation
    /// tile grid `[tiles_b, tiles_m, tiles_n]`, and per-tile streaming `[m_steps, n_steps, k_steps]` (with
    /// `b_per_tile = (batch / inv_b) / tiles_b` streaming batch slices when `> 1`).
    ///
    /// Returns `None` unless every extent and split is positive, every split divides its extent evenly,
    /// `inv_m == 1 || batch / inv_b == 1`, at most one per-tile streaming count (`b_per_tile`, `m_steps`,
    /// `n_steps`, `k_steps`) exceeds 1, and neither the invocation count nor the tile count overflows `usize`.
    pub fn with_grid(
        [batch, m, k, n]: [usize; 4],
        [inv_b, inv_m, inv_n]: [usize; 3],
        [tiles_b, tiles_m, tiles_n]: [usize; 3],
        [m_steps, n_steps, k_steps]: [usize; 3],
    ) -> Option<Self> {
        let positive = [
            batch, m, k, n, inv_b, inv_m, inv_n, tiles_b, tiles_m, tiles_n, m_steps, n_steps,
            k_steps,
        ]
        .iter()
        .all(|&extent| extent > 0);
        if !positive {
            return None;
        }
        inv_b.checked_mul(inv_m)?.checked_mul(inv_n)?;
        tiles_b.checked_mul(tiles_m)?.checked_mul(tiles_n)?;
        let inv_tiles_b = inv_b.checked_mul(tiles_b)?;
        let inv_tiles_m = inv_m.checked_mul(tiles_m)?.checked_mul(m_steps)?;
        let inv_tiles_n = inv_n.checked_mul(tiles_n)?.checked_mul(n_steps)?;
        if !batch.is_multiple_of(inv_tiles_b)
            || !m.is_multiple_of(inv_tiles_m)
            || !n.is_multiple_of(inv_tiles_n)
            || !k.is_multiple_of(k_steps)
        {
            return None;
        }
        let chunk_b = batch / inv_b;
        if inv_m > 1 && chunk_b > 1 {
            return None;
        }
        let b_per_tile = chunk_b / tiles_b;
        let streamed_axes = [b_per_tile > 1, m_steps > 1, n_steps > 1, k_steps > 1]
            .into_iter()
            .filter(|&streamed| streamed)
            .count();
        if streamed_axes > 1 {
            return None;
        }
        Some(Self {
            batch,
            m,
            k,
            n,
            inv_b,
            inv_m,
            inv_n,
            tiles_b,
            tiles_m,
            tiles_n,
            m_steps,
            n_steps,
            k_steps,
        })
    }

    /// Leading batch extent.
    pub const fn batch(&self) -> usize {
        self.batch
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

    /// Sequential invocations along batch.
    pub const fn inv_b(&self) -> usize {
        self.inv_b
    }

    /// Sequential invocations along `M`.
    pub const fn inv_m(&self) -> usize {
        self.inv_m
    }

    /// Sequential invocations along `N`.
    pub const fn inv_n(&self) -> usize {
        self.inv_n
    }

    /// Total sequential invocations of the linked chunk artifact (`inv_b * inv_m * inv_n`).
    pub const fn invocations(&self) -> usize {
        self.inv_b * self.inv_m * self.inv_n
    }

    /// Batch extent of one invocation (`batch / inv_b`).
    pub const fn chunk_b(&self) -> usize {
        self.batch / self.inv_b
    }

    /// Row extent of one invocation (`m / inv_m`).
    pub const fn chunk_m(&self) -> usize {
        self.m / self.inv_m
    }

    /// Column extent of one invocation (`n / inv_n`).
    pub const fn chunk_n(&self) -> usize {
        self.n / self.inv_n
    }

    /// Compute tiles along batch inside one invocation.
    pub const fn tiles_b(&self) -> usize {
        self.tiles_b
    }

    /// Compute tiles along `M` inside one invocation.
    pub const fn tiles_m(&self) -> usize {
        self.tiles_m
    }

    /// Compute tiles along `N` inside one invocation.
    pub const fn tiles_n(&self) -> usize {
        self.tiles_n
    }

    /// Total compute tiles placed per invocation (`tiles_b * tiles_m * tiles_n`).
    pub const fn tiles(&self) -> usize {
        self.tiles_b * self.tiles_m * self.tiles_n
    }

    /// Batch slices streamed per tile (`chunk_b / tiles_b`).
    pub const fn b_per_tile(&self) -> usize {
        self.chunk_b() / self.tiles_b
    }

    /// Row slices streamed per tile.
    pub const fn m_steps(&self) -> usize {
        self.m_steps
    }

    /// Column slices streamed per tile.
    pub const fn n_steps(&self) -> usize {
        self.n_steps
    }

    /// Contracted slices streamed per tile.
    pub const fn k_steps(&self) -> usize {
        self.k_steps
    }

    /// Runs executed per tile in one invocation (the single active streaming count, or 1).
    pub const fn steps(&self) -> usize {
        self.b_per_tile() * self.m_steps * self.n_steps * self.k_steps
    }

    /// Output rows owned by one tile across its `m_steps` runs (`chunk_m / tiles_m`).
    pub const fn tile_m(&self) -> usize {
        self.chunk_m() / self.tiles_m
    }

    /// Output columns owned by one tile across its `n_steps` runs (`chunk_n / tiles_n`).
    pub const fn tile_n(&self) -> usize {
        self.chunk_n() / self.tiles_n
    }

    /// Output rows computed in one run of one tile (`tile_m / m_steps`).
    pub const fn run_m(&self) -> usize {
        self.tile_m() / self.m_steps
    }

    /// The contracted extent of one run (`k / k_steps`).
    pub const fn run_k(&self) -> usize {
        self.k / self.k_steps
    }

    /// Output columns computed in one run of one tile (`tile_n / n_steps`).
    pub const fn run_n(&self) -> usize {
        self.tile_n() / self.n_steps
    }

    /// Whether the entire contraction executes in one invocation on one tile in one step.
    pub const fn is_single_tile_whole(&self) -> bool {
        self.invocations() == 1 && self.tiles() == 1 && self.steps() == 1
    }

    /// The matrix-unit blocks of one tile's run; `None` unless the run's rows are positive and its `K` and
    /// columns are positive multiples of 8.
    pub fn fragment_blocks(&self) -> Option<FragmentBlocks> {
        FragmentBlocks::new(self.run_m(), self.run_k(), self.run_n())
    }
}

/// What the tiles of an AIE contraction multiply with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AieMultiply {
    /// The core's scalar F32 multiply-add, on exact F32 operands (`A[M, K] @ B[K, N]`).
    ScalarF32,
    /// The core's scalar F32 multiply-add over a transposed checkpoint weight `W[N, K]`
    /// (`DenseContraction`, reading `W` directly without copying or transposing it): `b` is F32 or BF16
    /// (widened to F32 on load).
    ScalarTransposed {
        /// How the `[N, K]` weight is bound.
        b: FragmentOperand,
    },
    /// The core's bf16 matrix unit, `C[4, 8] += A[4, 8] @ B[8, 8]` into f32 accumulators, on operands read as
    /// bf16, each as bound (`A[M, K] @ B[K, N]`), storing `F32` or narrowing once to `BF16`.
    Bf16Fragments {
        /// How the left operand is bound.
        a: FragmentOperand,
        /// How the right operand is bound.
        b: FragmentOperand,
        /// How the result is stored (`F32` or `Bf16`).
        out: FragmentOperand,
    },
    /// The core's bf16 matrix unit over a transposed checkpoint weight `W[N, K]` (`DenseContraction`),
    /// reading `W` directly without transposing it into a separate buffer.
    Bf16FragmentsTransposed {
        /// How the left operand is bound.
        a: FragmentOperand,
        /// How the `[N, K]` right operand is bound.
        b: FragmentOperand,
        /// How the result is stored (`F32` or `Bf16`).
        out: FragmentOperand,
    },
}

impl AieMultiply {
    /// Whether the right operand is bound in transposed `[N, K]` checkpoint layout (`DenseContraction`).
    pub const fn b_transposed(self) -> bool {
        matches!(
            self,
            Self::ScalarTransposed { .. } | Self::Bf16FragmentsTransposed { .. }
        )
    }

    /// Whether this multiply uses the bf16 matrix unit.
    pub const fn is_fragments(self) -> bool {
        matches!(
            self,
            Self::Bf16Fragments { .. } | Self::Bf16FragmentsTransposed { .. }
        )
    }

    /// How the contraction's result is stored (`F32` or `Bf16`).
    pub const fn output(self) -> FragmentOperand {
        match self {
            Self::ScalarF32 | Self::ScalarTransposed { .. } => FragmentOperand::F32,
            Self::Bf16Fragments { out, .. } | Self::Bf16FragmentsTransposed { out, .. } => out,
        }
    }

    /// Whether the contraction stores a narrowed `BF16` result (requiring a tile-local `F32` scratch buffer and
    /// a final narrowing `last` step whenever `k_steps > 1`).
    pub const fn narrow_output(self) -> bool {
        matches!(self.output(), FragmentOperand::Bf16)
    }
}

/// The numerical contract of a serial F32 contraction over `k` terms on an AIE core. Each of the `k` products
/// rounds once to nearest and each of the `k` additions is faithful to within two units of the larger operand
/// ([`crate::AieOp`]'s add), and no partial sum exceeds the sum of the product magnitudes; `3k + 1` units of that
/// sum cover both, with the reference's own rounding. It does not depend on the tiling: every tiling adds the
/// products in the same order.
pub(crate) fn contraction_contract(k: usize) -> NumericalContract {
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
pub(crate) fn fragment_contraction_contract(k: usize) -> NumericalContract {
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

/// [`fragment_contraction_contract`] for a contraction whose result is narrowed once (RNE) to `BF16` on store
/// (POOT-1666): `f32` accumulation across every K step in the tile-local `F32` scratch buffer (or directly in the
/// accumulator when `k_steps == 1`), plus one final RNE rounding to `BF16`.
pub(crate) fn fragment_contraction_bf16_contract(k: usize) -> NumericalContract {
    let k = u32::try_from(k).unwrap_or(u32::MAX);
    NumericalContract {
        id: "bf16-contraction-aie2p-mmul-bf16-v1",
        bound: ErrorBound::FlushedTermsUlpsBf16 {
            ulps: k.saturating_add(k.div_ceil(2)),
            flushes: k,
        },
        domain: (f32::MIN, f32::MAX),
    }
}

/// The tile programs of one [`ContractionTiling`]. Each takes the parameters `(A run [M, K'], B run [K', N'],
/// C tile [M, N'])` (plus a 4th tile-local `F32` scratch buffer `[M, N']` when `out == Bf16` and `k_steps > 1`)
/// with `K' = K / k_steps` and `N' = N / tiles_n`, the matrix-unit programs' runs in the order of their
/// [`FragmentBlocks`].
#[derive(Debug)]
pub struct AieContractionSchedule {
    /// The request of the first run's program: the identity of the schedule's tile kernel.
    pub request: KernelRequest,
    /// The program of the first run, `C = A @ B` (or `scratch = A @ B` for K-streamed `BF16`); its contract is
    /// the whole contraction's.
    pub first: SerializedGenerated,
    /// The program of every middle run, `C += A @ B` (or `scratch += A @ B` for K-streamed `BF16` with
    /// `k_steps > 2`); `None` when there are no middle runs.
    pub carried: Option<Body>,
    /// The program of the final run, `C = bf16(scratch + A @ B)` for K-streamed `BF16` (`k_steps > 1`);
    /// `None` when `k_steps == 1` or the output is `F32`.
    pub last: Option<Body>,
}

/// The tile programs of `tiling` multiplying with `multiply`.
pub fn aie_contraction_schedule(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    limits: &BodyLimits,
) -> Result<AieContractionSchedule, KernelGenError> {
    let (m, run_k, run_n) = (tiling.run_m(), tiling.run_k(), tiling.run_n());
    let b_shape = if multiply.b_transposed() {
        vec![run_n, run_k]
    } else {
        vec![run_k, run_n]
    };
    let shapes = MatmulShapes {
        out_shape: vec![m, run_n],
        a_shape: vec![m, run_k],
        b_shape,
    };
    let fold = Fold::flat(m.saturating_mul(run_n));
    let k_steps = tiling.k_steps();
    let fragment_req = |a, b, b_transposed, step| {
        KernelRequest::Contraction(ContractionSpec::AieFragment(AieFragmentContraction {
            a,
            b,
            b_transposed,
            shapes: shapes.clone(),
            step,
        }))
    };
    let scalar_req = |carried: bool| {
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
            AieMultiply::ScalarTransposed { b } => ContractionSpec::AieScalarTransposed {
                b,
                shapes: shapes.clone(),
                carried,
            },
            AieMultiply::Bf16Fragments { .. } | AieMultiply::Bf16FragmentsTransposed { .. } => {
                unreachable!("handled by fragment arm")
            }
        })
    };
    let (request, carried_req, last_req) = match multiply {
        AieMultiply::ScalarF32 | AieMultiply::ScalarTransposed { .. } => (
            scalar_req(false),
            (k_steps > 1).then(|| scalar_req(true)),
            None,
        ),
        AieMultiply::Bf16Fragments { a, b, out }
        | AieMultiply::Bf16FragmentsTransposed { a, b, out } => {
            let b_t = multiply.b_transposed();
            match out {
                FragmentOperand::F32 => (
                    fragment_req(a, b, b_t, AieFragmentStep::FirstF32),
                    (k_steps > 1).then(|| fragment_req(a, b, b_t, AieFragmentStep::CarriedF32)),
                    None,
                ),
                FragmentOperand::Bf16 if k_steps == 1 => (
                    fragment_req(a, b, b_t, AieFragmentStep::SingleBf16),
                    None,
                    None,
                ),
                FragmentOperand::Bf16 => (
                    fragment_req(a, b, b_t, AieFragmentStep::FirstScratchBf16),
                    (k_steps > 2)
                        .then(|| fragment_req(a, b, b_t, AieFragmentStep::CarriedScratchBf16)),
                    Some(fragment_req(a, b, b_t, AieFragmentStep::LastScratchBf16)),
                ),
            }
        }
    };
    let mut first = serialized_schedule(&request, limits)?;
    first.contract = match multiply {
        AieMultiply::ScalarF32 | AieMultiply::ScalarTransposed { .. } => {
            contraction_contract(tiling.k)
        }
        AieMultiply::Bf16Fragments { out, .. }
        | AieMultiply::Bf16FragmentsTransposed { out, .. } => match out {
            FragmentOperand::F32 => fragment_contraction_contract(tiling.k),
            FragmentOperand::Bf16 => fragment_contraction_bf16_contract(tiling.k),
        },
    };
    let carried = carried_req
        .as_ref()
        .map(|req| serialized_schedule(req, limits).map(|schedule| schedule.body))
        .transpose()?;
    let last = last_req
        .as_ref()
        .map(|req| serialized_schedule(req, limits).map(|schedule| schedule.body))
        .transpose()?;
    Ok(AieContractionSchedule {
        request,
        first,
        carried,
        last,
    })
}

#[cfg(test)]
mod tests;
