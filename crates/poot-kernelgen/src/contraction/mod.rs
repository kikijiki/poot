//! The contraction lowering (Card 727): one loop structure ([`Schedule`]) per
//! contraction shape, and one body per schedule that serves every operand load. A load supplies only the
//! read of a run of weight values: the dense loader (an f32, f16-packed or bf16-packed
//! `[N, K]` weight) here, the descriptor-driven block decode in `crate::packed`. The planner picks the schedule and
//! its launch from shapes and the device ([`poot_target::DeviceCaps::compute_units`]); the generator only
//! implements it.

mod aie;
mod cost;
mod dense;
mod epilogue;
#[cfg(any(test, feature = "test-support"))]
mod fit;
mod gemv;
mod gemv_cost;
mod indexed;
#[cfg(test)]
mod invariant;
mod probe;
mod prologue;
mod sibling;
mod sibling_tiled;
mod tiled;

pub use aie::{
    AieContractionSchedule, AieMultiply, ContractionTiling, FRAGMENT, FragmentBlocks,
    FragmentOperand, aie_contraction_schedule,
};
pub(crate) use aie::{
    contraction_contract, fragment_contraction_bf16_contract, fragment_contraction_contract,
    fragment_tile_program, scalar_transposed_tile_program,
};
use cost::ContractionCost;
pub use cost::GemvShape;
pub use dense::DenseTiledWeight;
pub(crate) use dense::{
    TiledRead, dense_contraction, dense_gemv_body_cost, dense_tiled_contraction,
};
pub(crate) use epilogue::{BoundEpilogue, emit_combined_epilogue, emit_epilogue};
pub use epilogue::{Epilogue, EpilogueInput, EpilogueLeaf, EpilogueStep};
pub(crate) use gemv::{
    ActivationSource, GemvLaunch, GemvParams, GemvPrologueEmit, Phased, RunAt, RunRead, gemv_body,
};
pub use gemv_cost::{GemvBodyCost, WarpLaneMap};
pub(crate) use indexed::{
    META_EXPERTS, META_N, META_PACKED_SLAB_WORDS, RowExpert, emit_poison, emit_row_expert,
    indexed_contraction,
};
pub use probe::{Feasibility, SpillCheck};
pub use prologue::GemvPrologue;
pub(crate) use sibling::sibling_contraction;
pub use sibling::{SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights};
pub(crate) use sibling_tiled::sibling_tiled_contraction;
pub use sibling_tiled::{SiblingTiledSpec, SiblingTiledWeights};
#[cfg(any(test, feature = "test-support"))]
pub use {
    cost::CostTerms,
    fit::{CostFit, fit_cost_ratios},
};

pub(crate) use tiled::{
    GroupedRows, TiledBody, TiledExtents, TiledLaunch, TiledWeight, held_registers,
    register_words_of, tiled_body,
};

use poot_graph_ir::FragmentDtype;
use poot_target::FragmentLayout;

use crate::KernelGenError;
use crate::helpers::WeightLayout;
use crate::microtile::{
    FRAGMENT_LANES, FragmentTile, LaneRows, MicroCols, MicroTile, StagePipeline,
};

/// How a [`Schedule::Gemv`] lane reads the `unroll` activation values of a full run. Both read the same values
/// and feed them to the same products in the same order, so the output is bit-identical; they differ only in the
/// loads the target issues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemvActivation {
    /// One scalar load per value.
    Scalar,
    /// One 4-lane [`poot_kernel_ir::Rvalue::VectorLoad`] per four values of a full run; the element-by-element tail
    /// past the last full run stays scalar, so the activation param is read both ways. The planner picks it only for
    /// a target whose codegen lowers that (`poot_codegen::CodegenSupport::mixed_vector_reads`) and only when every full
    /// run starts on a 4-element boundary of a 16-byte-aligned buffer: `K % 4 == 0` and `unroll % 4 == 0`, with the
    /// executor's binding alignment (`poot_executor`'s binding contract). [`Schedule::Gemv`] refuses it for an
    /// `unroll` that is not a multiple of four.
    Vec4,
}

impl GemvActivation {
    /// The values one [`GemvActivation::Vec4`] group read carries: four f32, the 16 bytes of the executors' binding
    /// alignment.
    pub const VEC4_LANES: usize = 4;
}

/// The adjacent output rows one [`Schedule::Gemv`] lane accumulates over the same `K` runs (POOT-1550 D2), built
/// only by [`GemvRows::new`]. A lane reads one activation run per trip and one weight run per row, so the activation
/// loads per weight byte divide by the rows. Each row's sum is the sum it has at one row per lane: same runs, same
/// order, so the output bits do not depend on this count.
///
/// More than one row needs every lane's rows to meet one activation row: the rows of a lane lie in one block of
/// `out_per_block` outputs, so `out_per_block` is a multiple of the rows. The planner chooses only such counts; a
/// launch whose metadata says otherwise computes NaN rather than a sum over the wrong activation.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemvRows(u32);

impl GemvRows {
    /// One row per lane: the loop nest without row sharing.
    pub const ONE: Self = Self(1);
    /// The most rows one lane accumulates: each is a run of loaded weight values and an accumulator in registers.
    pub const MAX: u32 = 4;

    /// `rows` per lane: refused outside `1 ..= MAX`.
    pub fn new(rows: u32) -> Result<Self, KernelGenError> {
        const GENERATOR: &str = "contraction_gemv";
        if rows == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "rows".to_string(),
                value: 0,
                min: 1,
            });
        }
        if rows > Self::MAX {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "rows".to_string(),
                value: rows as usize,
                bound: Self::MAX as usize,
            });
        }
        Ok(Self(rows))
    }

    /// The rows per lane, at least 1.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The bare count, so a schedule's `Debug` (part of the planner's kernel key) reads `rows: 2`.
impl std::fmt::Debug for GemvRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The trips of weight loads one [`Schedule::Gemv`] lane keeps in flight (POOT-1550 D2), built only by
/// [`LoadDepth::new`]. At depth `d` the loads of the next `d - 1` trips are issued before the current trip's decode,
/// rotating through `d` sets of registers, so the lane has `d` runs of weight bytes outstanding where a trip of the
/// loop nest has one. The decode and the sums keep their order: the output bits do not depend on the depth. A front
/// end whose run cannot issue its loads apart from its decode (a per-element address, a planar scale) carries
/// nothing across trips, so its depth changes no body.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoadDepth(u32);

impl LoadDepth {
    /// One trip: a trip loads, decodes and sums before the next loads.
    pub const ONE: Self = Self(1);
    /// The deepest pipeline: each extra trip holds a set of loaded registers across the loop.
    pub const MAX: u32 = 3;

    /// A pipeline of `depth` trips: refused outside `1 ..= MAX`.
    pub fn new(depth: u32) -> Result<Self, KernelGenError> {
        const GENERATOR: &str = "contraction_gemv";
        if depth == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "depth".to_string(),
                value: 0,
                min: 1,
            });
        }
        if depth > Self::MAX {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "depth".to_string(),
                value: depth as usize,
                bound: Self::MAX as usize,
            });
        }
        Ok(Self(depth))
    }

    /// The trips in flight, at least 1.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The bare count, so a schedule's `Debug` (part of the planner's kernel key) reads `depth: 2`.
impl std::fmt::Debug for LoadDepth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The contraction's loop structure, chosen by the planner from shapes, never from the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Schedule {
    /// `M == 1`: one workgroup of `width` lanes owns `cols * rows` adjacent output columns (weight rows), `rows`
    /// to each of `cols` column groups, `width / cols` lanes per group; each lane reads `unroll` contiguous `K`
    /// elements of each of its `rows` rows per trip, and one LDS tree per row folds each group's lanes. `cols` is
    /// the launch-grid knob the planner picks per shape; `width` must be a multiple of `cols`.
    Gemv {
        /// Lanes in the workgroup; a multiple of `cols`.
        width: u32,
        /// Column groups the workgroup owns.
        cols: u32,
        /// Contiguous `K` elements each lane reads per trip.
        unroll: u32,
        /// How a full run reads its activation values.
        activation: GemvActivation,
        /// Adjacent output columns each lane accumulates, sharing one activation read.
        rows: GemvRows,
        /// Trips of weight loads each lane keeps in flight.
        depth: LoadDepth,
    },
    /// `M > 1`, every contraction (block-diagonal, or indexed with each row reading its own expert's weight):
    /// LDS-staged tiles with a register tile per lane. A workgroup
    /// of `lanes x lanes` lanes computes the [`Schedule::output_tile`] its lanes interleave, each accumulating a
    /// `rows x cols` part of it, so one staged weight value feeds `rows` FMAs and one activation value `cols`. `K`
    /// is staged in runs of `run` consecutive values, which the weight's decode shares an address chain, word load
    /// and scale across. [`RegisterTiling::choose`] picks the geometry from the shapes and the device.
    RegisterTiled {
        /// The edge of the square lane grid one workgroup runs.
        lanes: TileSize,
        /// Output rows each lane accumulates.
        rows: LaneRows,
        /// Output columns each lane accumulates.
        cols: MicroCols,
        /// Consecutive `K` values one lane loads and decodes at a time; divides `K`.
        run: RunLength,
    },
    /// `M > 1` on matrix units (POOT-1436): the [`Schedule::RegisterTiled`] loop nest with a [`MicroTile::Fragment`].
    /// A workgroup of `waves_m x waves_n` waves of 32 lanes computes the [`Schedule::output_tile`] its waves
    /// interleave, each wave accumulating `tile.rows x tile.cols` fragments of 16x16 outputs from narrow operand
    /// tiles in workgroup memory. The request's operand precision must narrow to `tile.dtype`
    /// ([`TiledLaunch::of`]). `run` is as for `RegisterTiled`. [`RegisterTiling::choose`] picks it where the
    /// device has a matrix unit for the operands.
    FragmentTiled {
        /// Waves along the output rows.
        waves_m: TileSize,
        /// Waves along the output columns.
        waves_n: TileSize,
        /// What each wave accumulates, and the fragment dtype and layout.
        tile: FragmentTile,
        /// Consecutive `K` values one lane loads and decodes at a time; divides `K`.
        run: RunLength,
        /// The `K` values one barrier round stages: a whole number of fragment steps, sized so a round reads whole
        /// global requests of every operand row ([`RegisterTiling::choose`]).
        depth: u32,
        /// Shared-memory staging pipeline depth (`Single` 1x LDS or `DoubleAsync` 2-stage `cp.async` ring).
        pipeline: StagePipeline,
    },
}

/// The run of consecutive `K` values a [`Schedule::RegisterTiled`] lane stages at a time, built only by
/// [`RunLength::dividing`]: the longest run that divides `K`, so every run of a row is whole.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunLength(u32);

impl RunLength {
    /// The longest run (at most four values: one word of byte codes) that divides `k`.
    pub fn dividing(k: usize) -> Self {
        Self(match k {
            k if k.is_multiple_of(4) => 4,
            k if k.is_multiple_of(2) => 2,
            _ => 1,
        })
    }

    /// The run's length, at least 1.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// The bare length, so a schedule's `Debug` (part of the planner's kernel key) reads `run: 4`.
impl std::fmt::Debug for RunLength {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The lane-grid edge of a [`Schedule::RegisterTiled`] contraction, built only by [`TileSize::new`]. Card 658: a
/// row-tile is laid out per block ([`Schedule::grid_threads`], `tiled_body`'s grid derivation), so it never
/// straddles two blocks' weights and the schedule serves any `blocks >= 1`: `m_per_block` need not be a multiple
/// of the tile.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileSize(pub(crate) u32);

impl TileSize {
    /// A `tile x tile` schedule: refused unless `tile >= 1`.
    pub fn new(tile: u32) -> Result<Self, KernelGenError> {
        if tile == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: "contraction_tiled",
                what: "tile".to_string(),
                value: 0,
                min: 1,
            });
        }
        Ok(Self(tile))
    }

    /// The tile edge, at least 1.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Schedule {
    /// The launch extent, in total threads (executors divide by the body's `workgroup_size`), of a
    /// contraction over `blocks` block-diagonal blocks of `m_per_block` activation rows each and
    /// `out_per_block` weight rows per block: `width` lanes per `cols` outputs for `Gemv`, `lanes^2` lanes per
    /// output tile for `RegisterTiled`, laid out per block (`blocks * ceil(m_per_block / tile_rows) *
    /// ceil(out_per_block / tile_cols)` tiles), card 658, so a row-tile never spans two blocks. The one owner of each
    /// body's grid convention.
    pub fn grid_threads(self, blocks: usize, m_per_block: usize, out_per_block: usize) -> usize {
        let rows = blocks * m_per_block;
        let outputs = rows * out_per_block;
        match self {
            Schedule::Gemv {
                width, cols, rows, ..
            } => outputs.div_ceil((cols * rows.get()) as usize) * width as usize,
            Schedule::RegisterTiled { .. } | Schedule::FragmentTiled { .. } => {
                let tiling = RegisterTiling::of(self).expect("a tiled schedule has a tiling");
                let (tile_rows, tile_cols) = tiling.output_tile();
                blocks
                    * m_per_block.div_ceil(tile_rows)
                    * out_per_block.div_ceil(tile_cols)
                    * tiling.workgroup_lanes()
            }
        }
    }

    /// The 32-bit registers one lane of a [`Schedule::Gemv`] holds at once across its `K` loop over `weight`, or `None`
    /// for a tiled schedule or a weight whose run the decode emitter cannot state (POOT-1560). Per row: its
    /// accumulator, the run in flight ([`StagedWeight::in_flight_run`])
    /// and the `depth - 1` runs a pipeline carries ahead of it ([`StagedWeight::carried_run`]: what their loads
    /// return); and, while a trip multiplies, the
    /// `unroll` decoded values of each row and the `unroll` activation values they meet. The rest of the decode's
    /// temporaries are what [`poot_target::RegisterBudget::loop_registers`] leaves the other half of the lane for.
    /// Evidence: `register_budget`'s Gemv sweep compiles every geometry this admits for gfx1151.
    pub(crate) fn gemv_loop_registers(self, weight: StagedWeight) -> Option<u32> {
        let Schedule::Gemv {
            unroll,
            rows,
            depth,
            ..
        } = self
        else {
            return None;
        };
        let carried = weight.carried_run(unroll as usize)?;
        let in_flight = weight.in_flight_run(unroll as usize)?;
        Some(rows.get() * (1 + unroll + (depth.get() - 1) * carried + in_flight) + unroll)
    }

    /// Refuses a [`Schedule::Gemv`] whose lane would hold more than `caps` budgets for a loop
    /// ([`poot_target::RegisterBudget::loop_registers`] of its workgroup): rows and depth multiply the registers a
    /// lane keeps in flight, and a plan over the budget spills. Any other schedule, and a weight whose run the decode
    /// emitter cannot state (which its own generator refuses by name), passes.
    pub(crate) fn require_gemv_registers(
        self,
        weight: StagedWeight,
        caps: &poot_target::DeviceCaps,
        generator: &'static str,
    ) -> Result<(), KernelGenError> {
        let (Some(held), Schedule::Gemv { width, .. }) = (self.gemv_loop_registers(weight), self)
        else {
            return Ok(());
        };
        let budget = caps.gemm_launch().register_budget.loop_registers(width);
        if held > budget {
            return Err(KernelGenError::ExceedsBound {
                generator,
                what: "registers a Gemv lane holds across its K loop".to_string(),
                value: held as usize,
                bound: budget as usize,
            });
        }
        Ok(())
    }

    /// The `(rows, columns)` of the output tile one workgroup of a tiled schedule computes, or `None` for the Gemv.
    pub fn output_tile(self) -> Option<(usize, usize)> {
        RegisterTiling::of(self).map(RegisterTiling::output_tile)
    }
}

/// The register tiles a [`Schedule::RegisterTiled`] lane may accumulate: rows and columns per lane.
const LANE_ROWS: [u32; 3] = [2, 4, 8];
const LANE_COLS: [u32; 2] = [4, 8];

/// The bytes one global memory request reads: the cache line of every target poot generates for (the L2 and L0/L1
/// lines of AMD gfx9-12, NVIDIA's lines). A round whose segment of an operand row is shorter pays a whole request
/// for part of a line, and the vector memory path is bound by requests, not bytes (POOT-1445:
/// halving the bytes of every activation request left the cycles where they were; halving the requests per multiply
/// took a third of them).
const GLOBAL_REQUEST_BYTES: usize = 128;

/// The round depths a fragment tiling may stage, shallowest first: one and two pairs of fragment steps. The
/// pipelined loop holds one round's loaded values in registers while it multiplies the previous one, so a deeper
/// round holds more: at 64 the 128 x 128 tile of a narrowed bf16 projection is 225 VGPRs on gfx1151, near the 256 a
/// wave32 lane holds (`RegisterTiling::loop_registers` bounds what a round holds). A shape that holds no fragment
/// tiling at either stages one fragment step a round ([`RegisterTiling::candidates`]).
const FRAGMENT_DEPTHS: [usize; 2] = [32, 64];

/// How the activation rows of a [`TiledShape`]'s blocks meet the tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TiledRows {
    /// A block's rows are contiguous activation rows, every tile reading its block's weight.
    Dense,
    /// One block of rows grouped by expert in tiles of `block` positions (POOT-1451,
    /// [`poot_graph_ir::ExpertGrouping`]): `groups` buckets (the experts and the invalid one), each tile one bucket's.
    /// Only a tiling whose output tile is `block` rows runs it.
    Grouped {
        /// The buckets, `experts + 1`.
        groups: usize,
        /// The positions of one tile.
        block: usize,
    },
}

/// What a tiled contraction's weight values are staged from (POOT-1505): what decides how deep a round reads whole
/// requests of a weight row and what one staged run holds in registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StagedWeight {
    /// A dense element of `bits` in global memory, rounded up: 32 for f32, 16 for a packed half. A staged value is
    /// the value its load reads.
    Dense {
        /// The bits one element occupies.
        bits: u32,
    },
    /// A dense 16-bit packed weight stored in the named fragment dtype (`Bf16Packed` or `F16Packed`): when it
    /// matches `TiledShape::narrowed` under `[N, K]` layout, its packed words copy directly into LDS via
    /// `Statement::AsyncCopyGlobalToLds` with zero conversion or held staging registers.
    DenseStored(FragmentDtype),
    /// A packed weight of this format, decoded as it is staged ([`crate::packed::packed_value_bits`] bits per value).
    Packed(poot_quant::WeightFormat),
}

impl StagedWeight {
    /// Classify a dense weight's planned `storage`: `DenseStored(Bf16/F16)` for packed half-precision formats
    /// eligible for direct async copy, otherwise `Dense { bits }`.
    pub fn of_dense(storage: poot_target::BufferStorage) -> Self {
        if storage == poot_target::BufferStorage::bf16_packed() {
            Self::DenseStored(FragmentDtype::Bf16)
        } else if storage == poot_target::BufferStorage::f16_packed() {
            Self::DenseStored(FragmentDtype::F16)
        } else {
            Self::Dense {
                bits: crate::dense_value_bits(storage),
            }
        }
    }

    /// The bits one weight value occupies in global memory, rounded up.
    pub fn bits(self) -> u32 {
        match self {
            Self::Dense { bits } => bits,
            Self::DenseStored(_) => 16,
            Self::Packed(format) => crate::packed::packed_value_bits(format),
        }
    }

    /// The 32-bit registers one run of `run` weight values holds once loaded, before it is decoded: a dense run its
    /// bits; a packed run the reads its decode issues ahead of a multiply ([`crate::packed::packed_run_held_registers`]).
    /// `None` for a format the decode emitter cannot state.
    fn held_run(self, run: usize) -> Option<u32> {
        match self {
            Self::Dense { bits } => Some((run as u32 * bits).div_ceil(32)),
            Self::DenseStored(_) => Some((run as u32 * 16).div_ceil(32)),
            Self::Packed(format) => crate::packed::packed_run_held_registers(format, run).ok(),
        }
    }

    /// The 32-bit registers one run of `run` weight values has loaded while a Gemv trip decodes it: a dense run its
    /// bits; a packed run the reads its decode issues ahead of the multiply ([`Self::held_run`]), except that a planar
    /// run whose codes are one stored element per `K` index ([`crate::PackedRunSharing::FactorRun`] or `WholeRow`: FP8)
    /// counts 1.5 registers per element beside what its loads carry, where `held_run` counts the full word pair its
    /// reads of an element's code address (`u32 r1` fits in ~151 VGPRs on gfx1151, while `u16 r3 d1` spills 20 VGPRs
    /// on `E4m3Block128` under AMD clang 24 and must be refused). `None` for a format the decode emitter cannot state.
    pub(super) fn in_flight_run(self, run: usize) -> Option<u32> {
        let held = self.held_run(run)?;
        match self {
            Self::Packed(format)
                if matches!(
                    format.descriptor().storage,
                    poot_quant::OperandStorage::Planar(_)
                ) && !matches!(
                    crate::packed_run_sharing(format),
                    Ok(crate::PackedRunSharing::Elementwise) | Err(_)
                ) =>
            {
                Some(held.min(run as u32 + (run as u32) / 2 + self.carried_run(run)?))
            }
            _ => Some(held),
        }
    }

    /// The 32-bit registers one run of `run` weight values carries from its loads to its decode in a Gemv trip, which a
    /// pipeline of depth `d` keeps `d` of: a dense run its bits; a packed run what its loads return
    /// ([`crate::packed_run_carried_registers`]). `None` for a format the decode emitter cannot state.
    pub(super) fn carried_run(self, run: usize) -> Option<u32> {
        match self {
            Self::Dense { bits } => Some((run as u32 * bits).div_ceil(32)),
            Self::DenseStored(_) => Some((run as u32 * 16).div_ceil(32)),
            Self::Packed(format) => crate::packed::packed_run_carried_registers(format, run).ok(),
        }
    }

    /// The 32-bit registers one staged run of `run` weight values holds in a tiled round: a dense run its loaded
    /// bits; a packed run the reads its decode issues ahead of the round's multiply ([`Self::held_run`]) and the
    /// `run` f32 values the decode then computes from them, which stay live until the round's staged write. `None`
    /// for a format the decode emitter cannot state.
    pub(crate) fn run_registers(self, run: usize) -> Option<u32> {
        let held = self.held_run(run)?;
        Some(match self {
            Self::Dense { .. } | Self::DenseStored(_) => held,
            Self::Packed(_) => held + run as u32,
        })
    }
}

/// The shape of an `M > 1` contraction: `blocks` independent products of `m_per_block` activation rows against
/// `out_per_block` weight rows of `k` values (one block is a plain GEMM), the weight read in `layout`, and how the
/// rows meet the tiles (`rows`: contiguous, or an indexed contraction's rows grouped by expert). What
/// [`RegisterTiling::choose`] sizes a tiling for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiledShape {
    /// Independent products, one weight block (or slab) each.
    pub blocks: usize,
    /// Activation rows per block.
    pub m_per_block: usize,
    /// Output columns (weight rows) per block.
    pub out_per_block: usize,
    /// The contraction depth.
    pub k: usize,
    /// How the weight is stored, which decides how its tile is staged.
    pub layout: WeightLayout,
    /// How the rows meet the tiles.
    pub rows: TiledRows,
    /// The fragment dtype the operands narrow to (a matrix unit multiplies them in it), `None` for exact operands.
    /// Whether a fragment tiling is offered, and the rounding the cost model charges every staged value.
    pub narrowed: Option<FragmentDtype>,
    /// What the weight's staged values are read from: a dense element of some bits, or a packed format's decode.
    /// Its bits decide how deep a fragment round must be to read whole requests of a weight row, and its read
    /// decides the registers a round holds ([`StagedWeight::run_registers`]).
    pub weight: StagedWeight,
    /// The fragment dtype the activation is stored in global memory, or `None` for an f32 activation (POOT-1448).
    /// Its bit width (`16` vs `32`) decides the activation's side of the round depth rule, and matching `narrowed`
    /// qualifies the activation for direct `Statement::AsyncCopyGlobalToLds` under `StagePipeline::DoubleAsync`.
    pub activation_stored: Option<FragmentDtype>,
}

impl TiledShape {
    /// Whether a tiling whose output tile is `tile_rows` rows runs these rows: any for dense rows, exactly `block`
    /// for grouped ones (a tile of the grouping is one output tile).
    pub fn admits_tile_rows(self, tile_rows: usize) -> bool {
        match self.rows {
            TiledRows::Dense => true,
            TiledRows::Grouped { block, .. } => tile_rows == block,
        }
    }

    /// The rows of one block's tile grid: its activation rows, or the grouping's padded positions (the bound the
    /// launch covers; a tile past the padded total returns at once).
    pub fn grid_rows(self) -> usize {
        match self.rows {
            TiledRows::Dense => self.m_per_block,
            TiledRows::Grouped { groups, block } => poot_graph_ir::ExpertGrouping {
                rows: self.m_per_block,
                experts: groups.saturating_sub(1),
                block,
            }
            .positions(),
        }
    }

    /// The row tiles of one block that compute, at `tile_rows` rows a tile: the rows' tiles, or for grouped rows
    /// spread evenly over the buckets the rows are expected to touch ([`expected_touched_buckets`]), each bucket's
    /// whole tiles. The model of the cost, from the shape alone.
    pub fn working_row_tiles(self, tile_rows: usize) -> usize {
        match self.rows {
            TiledRows::Dense => self.m_per_block.div_ceil(tile_rows),
            TiledRows::Grouped { groups, .. } => {
                let buckets = expected_touched_buckets(groups, self.m_per_block);
                buckets * self.m_per_block.div_ceil(buckets).div_ceil(tile_rows)
            }
        }
    }
    /// The bits one activation element occupies in global memory (`16` when stored in a fragment dtype, `32` for f32).
    fn activation_bits(self) -> u32 {
        crate::precision::activation_bits(self.activation_stored)
    }

    /// Whether the activation operand is already stored in `self.narrowed` and can be
    /// copied straight into packed `Ty::U32` LDS via `Statement::AsyncCopyGlobalToLds`.
    fn activation_direct_async(self) -> bool {
        matches!(
            (self.activation_stored, self.narrowed),
            (Some(stored), Some(narrow)) if stored == narrow
        )
    }

    /// Whether the weight operand is an `[N, K]` packed-half buffer whose stored dtype matches `self.narrowed`
    /// and can be copied straight into packed `Ty::U32` LDS via `Statement::AsyncCopyGlobalToLds`.
    fn weight_direct_async(self) -> bool {
        self.layout == WeightLayout::Nk
            && matches!(
                (self.weight, self.narrowed),
                (StagedWeight::DenseStored(stored), Some(narrow)) if stored == narrow
            )
    }
}
/// costs tie exactly in the model (a tile of twice the columns at half the depth is the same lane step over the
/// same lanes), and a tie must not be broken by the last bit of a product. Over the POOT-1547 corpus the deeper round
/// takes the cell to within 1.02 of its fastest schedule where the larger tile took it to 1.12 to 1.49 (fewer barriers:
/// better in 4 of the 6 packed cells, equal in 2).
fn same_cost(a: f64, b: f64) -> std::cmp::Ordering {
    if (a - b).abs() <= 1e-9 * a.abs().max(b.abs()) {
        std::cmp::Ordering::Equal
    } else {
        a.total_cmp(&b)
    }
}

/// The buckets `rows` rows are expected to touch among `groups` when each picks one uniformly: `G (1 - (1 - 1/G)^M)`,
/// rounded up, at least one and at most `rows`. A shape carries no routing, so uniform routing is the documented prior
/// (llama.cpp sizes an RDNA MoE tile against the average tokens per expert, `mmq.cu:299-304`; vLLM uses `M / E`): rows
/// share buckets long before `M` reaches `G`, at `M = G` about 37 % of them do.
pub(crate) fn expected_touched_buckets(groups: usize, rows: usize) -> usize {
    let groups = groups.max(1) as f64;
    let touched = groups * (1.0 - (1.0 - 1.0 / groups).powf(rows as f64));
    // Round off the float noise of a whole count before taking the ceiling.
    ((touched - 1e-9).ceil() as usize).clamp(1, rows.max(1))
}

/// The geometry of a [`Schedule::RegisterTiled`] or [`Schedule::FragmentTiled`] contraction, chosen from the shapes
/// and the device by [`RegisterTiling::choose`]. It is the schedule's fields before they are wrapped, so a planner
/// reads the workgroup and output tile it launches without destructuring the [`Schedule`] again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterTiling {
    /// Owners along the output rows and columns: lanes for a scalar micro-tile, waves for a fragment one.
    owners_m: TileSize,
    owners_n: TileSize,
    micro: MicroTile,
    run: RunLength,
    /// The `K` values one barrier round stages ([`Self::depth`]).
    depth: usize,
    /// Shared-memory staging pipeline depth (`Single` 1x LDS or `DoubleAsync` 2-stage `cp.async` ring).
    pipeline: StagePipeline,
}

/// The wave grids a fragment tiling may run, `(waves along rows, waves along columns)`: one to eight waves. Two
/// grids of one output tile load alike (every fragment operand is staged `X`-major), so they cost the same and the
/// earlier grid here wins the tie.
const WAVE_GRIDS: [(u32, u32); 6] = [(1, 1), (2, 1), (1, 2), (2, 2), (4, 2), (2, 4)];
/// The fragments a wave may accumulate along each axis.
const WAVE_FRAGMENTS: [u32; 3] = [1, 2, 4];
/// The f32 registers one lane of a wave holds for an accumulator fragment: the 16x16 values of its tile over the
/// 32 lanes of the wave.
const FRAGMENT_ACCUMULATOR_REGISTERS: u32 = 16 * 16 / FRAGMENT_LANES as u32;

/// The 32-bit registers one staged run of each operand of a shape holds in a tiled round (POOT-1505), at the run
/// every tiling of the shape stages: an activation run its loaded bits, a weight run what
/// [`StagedWeight::run_registers`] says. Computed once per shape for [`RegisterTiling::candidates`]; `None` for a
/// weight whose decode the emitter cannot state, which no tiling runs.
#[derive(Clone, Copy, Debug)]
struct RunRegisters {
    activation: u32,
    weight: u32,
}

impl RunRegisters {
    fn of(shape: TiledShape, run: RunLength) -> Option<Self> {
        let run = run.get() as usize;
        Some(Self {
            activation: (run as u32 * shape.activation_bits()).div_ceil(32),
            weight: shape.weight.run_registers(run)?,
        })
    }
}

/// The register bound a candidate's count is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bound {
    /// The register model decides: accumulators within their share, the loop's registers within the held share.
    HeldShare,
    /// A compiler decides: the loop's registers within the lane's whole file, the least a lane could hold.
    Lane,
}

/// The schedule [`RegisterTiling::select`] chose for a contraction, which also says at which precision it reads its
/// operands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Selection {
    /// A scalar tiling of the exact read (for grouped rows, its output-tile rows are the block it was costed at).
    Exact(RegisterTiling),
    /// The per-row Gemv of the exact read.
    Gemv,
    /// A fragment tiling of the narrowed read (for grouped rows, its output-tile rows are the block).
    Narrowed(RegisterTiling),
}

impl Selection {
    /// Whether the contraction reads its operands narrowed: its fragment tiling was the cheapest schedule.
    pub fn narrows(self) -> bool {
        matches!(self, Self::Narrowed(_))
    }
}

impl RegisterTiling {
    /// The tiling of `shape` on `caps`, from an occupancy cost model over every geometry the device can run.
    ///
    /// - Scalar: the narrow and wide lane grids of `caps.gemm_launch()`, each with every register tile of
    ///   [`LANE_ROWS`] x [`LANE_COLS`].
    /// - Fragment, where the operands narrow to a dtype the device has a matrix unit for
    ///   ([`TiledShape::narrowed`]): every wave grid of [`WAVE_GRIDS`] with every [`WAVE_FRAGMENTS`] tile. Its
    ///   round depth is the
    ///   shallowest of [`FRAGMENT_DEPTHS`] at which one round's segment of every operand row is a whole global
    ///   request ([`GLOBAL_REQUEST_BYTES`]; the deepest when none is), or the deepest shallower one it runs
    ///   ([`Self::fragment_depth`]); where no geometry runs at either depth, every geometry at one fragment step.
    ///
    /// A candidate must have a workgroup that fits the device, accumulators and the registers it holds across the
    /// loop within the lane's register budget ([`poot_target::RegisterBudget`], [`Self::loop_registers`]), two staged
    /// tiles that fit its LDS and stage in whole
    /// slots ([`tiled::stages_evenly`]), and an output tile the shape's rows admit (a grouping's block,
    /// [`TiledShape::admits_tile_rows`]). Each is costed by [`ContractionCost::tiled`] and the cheapest wins, a tie going to the
    /// larger output tile and then to the earlier candidate (the scalar grids, then [`WAVE_GRIDS`] in order: two wave
    /// grids of one output tile load alike and tie). Chosen from shapes, storage widths and device limits alone, never
    /// from the format or a model; the run is the longest that divides `k`.
    pub fn choose(shape: TiledShape, caps: &poot_target::DeviceCaps) -> Self {
        let launch = caps.gemm_launch();
        let run = RunLength::dividing(shape.k);
        // The narrow grid's smallest tile stages evenly at any run and fits every device that runs a 64-lane
        // workgroup; it is the tiling of a device the filter leaves nothing for (a grouped shape's planner then
        // refuses it unless its rows are the block).
        Self::cheapest(shape, caps, Feasibility::Model).map_or(
            Self::scalar(
                TileSize(launch.register_lane_edge),
                LaneRows(LANE_ROWS[0]),
                MicroCols::new(LANE_COLS[0]),
                run,
            ),
            |(_, tiling)| tiling,
        )
    }

    /// The cheapest candidate of `shape` on `caps` and its modelled cost, as [`Self::choose`] ranks them; `None`
    /// when the device runs none. Under [`Feasibility::Compiled`] the candidates are compiled in cost order (a tie
    /// going to the deeper round, which runs fewer barriers, then the larger output tile, then the earlier candidate)
    /// and the first whose probe holds its registers is the cheapest: usually the first compile, the kernel the plan
    /// runs.
    fn cheapest(
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<(f64, Self)> {
        let mut ranked: Vec<(f64, Self)> = Self::prefiltered(shape, caps, feasibility)
            .into_iter()
            .map(|tiling| (ContractionCost::tiled(tiling, shape, caps), tiling))
            .collect();
        // Stable: equal costs prefer DoubleAsync (zero staging registers, 2-CTA/SM residency), then deeper rounds,
        // then larger tiles, keeping candidates' order on full ties.
        ranked.sort_by(|(a_cost, a), (b_cost, b)| {
            same_cost(*a_cost, *b_cost)
                .then(b.is_async().cmp(&a.is_async()))
                .then(b.depth().cmp(&a.depth()))
                .then(b.outputs_per_tile().cmp(&a.outputs_per_tile()))
        });
        match feasibility {
            Feasibility::Model => ranked.into_iter().next(),
            Feasibility::Compiled(check) => ranked.into_iter().find(|&(_, tiling)| {
                probe::probe_body(shape, tiling, caps).is_ok_and(|body| check.holds(&body))
            }),
        }
    }

    /// The block of one expert grouping several contractions read (POOT-1451): the output-tile rows for which the
    /// sum of the contractions' cheapest tilings with exactly that many rows ([`Self::choose`]'s cost model over
    /// each `shape` grouped at that block) is least, a tie going to the larger block (fewer tiles). Only rows every
    /// contraction has a tiling for are weighed; `None` when there are none. Each shape's `rows` gives the buckets
    /// (`TiledRows::Grouped { groups, .. }`; a dense shape counts one bucket); its block is replaced.
    pub fn grouped_block(shapes: &[TiledShape], caps: &poot_target::DeviceCaps) -> Option<usize> {
        let grouped = |shape: TiledShape, block: usize| TiledShape {
            rows: TiledRows::Grouped {
                groups: match shape.rows {
                    TiledRows::Grouped { groups, .. } => groups,
                    TiledRows::Dense => 1,
                },
                block,
            },
            ..shape
        };
        let mut best: Option<(f64, usize)> = None;
        for block in Self::blocks_of(shapes, caps) {
            let total = shapes.iter().try_fold(0.0, |total, &shape| {
                Self::cheapest(grouped(shape, block), caps, Feasibility::Model)
                    .map(|(cost, _)| total + cost)
            });
            if let Some(total) = total
                && best.is_none_or(|(best_total, _)| total <= best_total)
            {
                best = Some((total, block));
            }
        }
        best.map(|(_, block)| block)
    }

    fn scalar(lanes: TileSize, rows: LaneRows, cols: MicroCols, run: RunLength) -> Self {
        let micro = MicroTile::Scalar { rows, cols };
        Self {
            owners_m: lanes,
            owners_n: lanes,
            micro,
            run,
            depth: micro.block_k(),
            pipeline: StagePipeline::Single,
        }
    }

    /// The tiling a tiled schedule runs, or `None` for a Gemv.
    pub fn of(schedule: Schedule) -> Option<Self> {
        match schedule {
            Schedule::Gemv { .. } => None,
            Schedule::RegisterTiled {
                lanes,
                rows,
                cols,
                run,
            } => Some(Self::scalar(lanes, rows, cols, run)),
            Schedule::FragmentTiled {
                waves_m,
                waves_n,
                tile,
                run,
                depth,
                pipeline,
            } => Some(Self {
                owners_m: waves_m,
                owners_n: waves_n,
                micro: MicroTile::Fragment(tile),
                run,
                depth: depth as usize,
                pipeline,
            }),
        }
    }

    /// The fragment config `caps` offers for operands of `dtype`: a 16x16x16 multiply held across the 32 lanes of a
    /// wave, the one shape and collective every fragment micro-tile lowers. Its layout, and the most waves of one
    /// workgroup.
    fn fragment_config(
        dtype: FragmentDtype,
        caps: &poot_target::DeviceCaps,
    ) -> Option<(FragmentLayout, u32)> {
        let units = caps.matrix_units.known()?;
        let config = units.config(dtype)?;
        (config.shape == poot_target::FragmentShape::M16N16K16
            && config.subgroup as usize == FRAGMENT_LANES)
            .then_some((config.layout, config.waves))
    }

    /// Every tiling [`Self::choose`] weighs for `shape` on `caps` under the register model: the tilings the device
    /// can run, which a pin ([`Self::runs_over`]) and the calibration sweep enumerate.
    pub fn candidates(
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
    ) -> impl Iterator<Item = Self> + '_ {
        Self::prefiltered(shape, caps, Feasibility::Model).into_iter()
    }

    /// The candidates `feasibility` weighs: under [`Feasibility::Model`] each fragment geometry at the depth
    /// [`Self::fragment_depth`] gives it and every tiling within the held share; under [`Feasibility::Compiled`] each
    /// geometry at every whole-request depth, deepest first, and every tiling whose count fits the lane's registers at
    /// all (the compiler decides the rest, [`Self::cheapest`]).
    fn prefiltered(
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Vec<Self> {
        let bound = match feasibility {
            Feasibility::Model => Bound::HeldShare,
            Feasibility::Compiled(_) => Bound::Lane,
        };
        let launch = caps.gemm_launch();
        let run = RunLength::dividing(shape.k);
        let runs = RunRegisters::of(shape, run);
        let scalar = [launch.register_lane_edge, launch.register_lane_edge_wide]
            .into_iter()
            .flat_map(move |lanes| {
                LANE_ROWS.into_iter().flat_map(move |rows| {
                    LANE_COLS.into_iter().map(move |cols| {
                        Self::scalar(TileSize(lanes), LaneRows(rows), MicroCols::new(cols), run)
                    })
                })
            });
        // Every fragment geometry the device runs, its depth chosen by `fragment_depth` (or, for the fallback below, set).
        let geometries = move || {
            shape
                .narrowed
                .and_then(|dtype| Some((dtype, Self::fragment_config(dtype, caps)?)))
                .into_iter()
                .flat_map(move |(dtype, (layout, waves))| {
                    WAVE_GRIDS.into_iter().flat_map(move |(waves_m, waves_n)| {
                        WAVE_FRAGMENTS.into_iter().flat_map(move |rows| {
                            WAVE_FRAGMENTS.into_iter().filter_map(move |cols| {
                                (waves_m * waves_n <= waves).then_some(Self {
                                    owners_m: TileSize(waves_m),
                                    owners_n: TileSize(waves_n),
                                    micro: MicroTile::Fragment(FragmentTile {
                                        dtype,
                                        layout,
                                        rows,
                                        cols,
                                    }),
                                    run,
                                    depth: FRAGMENT_DEPTHS[0],
                                    pipeline: StagePipeline::Single,
                                })
                            })
                        })
                    })
                })
        };
        let admitted = move |tiling: &Self| {
            runs.is_some_and(|runs| tiling.runs_on(shape, caps, runs, bound))
                && shape.admits_tile_rows(tiling.output_tile().0)
        };
        let mut fragment: Vec<Self> = match bound {
            Bound::HeldShare => geometries()
                .filter_map(|tiling| tiling.fragment_depth(shape, caps, runs))
                .filter(admitted)
                .collect(),
            Bound::Lane => geometries()
                .flat_map(|tiling| {
                    let pipelines: &[StagePipeline] = if caps.async_global_to_lds {
                        &[StagePipeline::DoubleAsync, StagePipeline::Single]
                    } else {
                        &[StagePipeline::Single]
                    };
                    pipelines.iter().flat_map(move |&pipeline| {
                        Self::whole_request_depths(shape)
                            .iter()
                            .rev()
                            .map(move |&depth| Self {
                                depth,
                                pipeline,
                                ..tiling
                            })
                    })
                })
                .filter(admitted)
                .collect(),
        };
        // A shape no fragment tiling holds at a whole-request depth stages one fragment step a round (POOT-1505): the
        // round holds half of what the shallowest whole-request one does, at twice its barriers, which the cost model
        // does not price, so it is the round only of a shape that has no deeper one (a one-wave tile over an act-order
        // GPTQ weight).
        if fragment.is_empty() {
            let pipelines: &[StagePipeline] = if caps.async_global_to_lds {
                &[StagePipeline::DoubleAsync, StagePipeline::Single]
            } else {
                &[StagePipeline::Single]
            };
            fragment = geometries()
                .flat_map(|tiling| {
                    pipelines.iter().map(move |&pipeline| Self {
                        depth: tiling.micro.kappa(),
                        pipeline,
                        ..tiling
                    })
                })
                .filter(admitted)
                .collect();
        }
        // The units follow the precision (POOT-1476): an exact shape runs on lanes, a narrowed one on a
        // matrix unit. A narrowed op never has a scalar tiling, which would round for no speed.
        let narrowed = shape.narrowed.is_some();
        scalar
            .filter(move |_| !narrowed)
            .filter(admitted)
            .chain(fragment)
            .collect()
    }

    /// Whether `caps` runs this tiling over `shape`: it is one of [`Self::candidates`]. A caller that pins a tiling
    /// (the calibration sweep) asks this and refuses by name when it is not.
    pub fn runs_over(self, shape: TiledShape, caps: &poot_target::DeviceCaps) -> bool {
        Self::candidates(shape, caps).any(|tiling| tiling == self)
    }

    /// The cheapest tiling of `shape` at its own precision and rows (the scalar tilings of an exact shape, the
    /// fragment tilings of a narrowed one), or `None` when the device runs none. What the planner plans a
    /// contraction with once [`Self::select`] has chosen its precision: the precision is that choice's output, so a
    /// narrowed contraction is one whose fragment tiling won.
    pub fn tiling_of(
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<Self> {
        Self::cheapest(shape, caps, feasibility).map(|(_, tiling)| tiling)
    }

    /// Choose the cheapest single-stage [`RegisterTiling`] for a horizontal [`SiblingTiledSpec`] over siblings of
    /// widths `ns` (`2..=8`), scoring every candidate by its exact fused tile count
    /// `m_tiles * sum_s ceil(N_s / edge_n)` and respecting `feasibility` (including compiled `RegisterFeedback`).
    pub fn sibling_tiling(
        shape: TiledShape,
        ns: &[usize],
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<Self> {
        if ns.is_empty() || ns.contains(&0) {
            return None;
        }
        let mut sibling_caps = *caps;
        sibling_caps.async_global_to_lds = false;
        let mut candidates = Self::prefiltered(shape, &sibling_caps, feasibility);
        if matches!(feasibility, Feasibility::Model) {
            // `fragment_depth` picks only the deepest whole-request depth (`d = 64` on 16-bit weights), which on
            // `128x128` requires `36,864` B LDS (`> 32,768` B = 1 WG/CU on 64 KiB per-CU LDS). Include any
            // shallower whole-request depth (`d = 32` -> `20,480` B LDS = 3 WGs/CU) that restores
            // `fill_workgroups_per_unit` LDS co-residency so `ContractionCost` weighs `128x128 d=32` against
            // narrower `d=64` tiles.
            let fill_wgs = sibling_caps.gemm_launch().fill_workgroups_per_unit.max(1) as usize;
            let per_cu_lds = sibling_caps
                .lds_bytes_per_compute_unit
                .known()
                .unwrap_or(u64::from(sibling_caps.lds_bytes)) as usize;
            let co_resident_lds = per_cu_lds / fill_wgs;
            let run = RunLength::dividing(shape.k);
            let runs = RunRegisters::of(shape, run);
            let mut extras = Vec::new();
            for &tiling in &candidates {
                if !matches!(tiling.micro, MicroTile::Fragment(_)) {
                    continue;
                }
                let wg_lds = tiled::lds_bytes(tiling.launch_shape(sibling_caps.lds_bytes as usize));
                if wg_lds <= co_resident_lds {
                    continue;
                }
                for &depth in Self::whole_request_depths(shape).iter().rev() {
                    if depth >= tiling.depth {
                        continue;
                    }
                    let alt = Self { depth, ..tiling };
                    let alt_lds =
                        tiled::lds_bytes(alt.launch_shape(sibling_caps.lds_bytes as usize));
                    if alt_lds <= co_resident_lds
                        && runs
                            .is_some_and(|r| alt.runs_on(shape, &sibling_caps, r, Bound::HeldShare))
                    {
                        extras.push(alt);
                        break;
                    }
                }
            }
            candidates.extend(extras);
        }
        let mut ranked: Vec<(f64, Self)> = candidates
            .into_iter()
            .filter_map(|tiling| {
                let (edge_m, edge_n) = tiling.output_tile();
                let m_tiles = shape.working_row_tiles(edge_m);
                let total_n_tiles = ns
                    .iter()
                    .try_fold(0usize, |acc, &n_s| acc.checked_add(n_s.div_ceil(edge_n)))?;
                let total_tiles = m_tiles.checked_mul(total_n_tiles)?;
                let cost =
                    ContractionCost::tiled_for_tiles(tiling, shape, total_tiles, &sibling_caps);
                Some((cost, tiling))
            })
            .collect();
        let total_n = ns.iter().copied().try_fold(0usize, usize::checked_add)?;
        let act_bits = shape
            .m_per_block
            .saturating_mul(shape.activation_bits() as usize);
        let weight_bits = total_n.saturating_mul(shape.weight.bits() as usize);
        let prefer_tall_m = weight_bits > act_bits;
        ranked.sort_by(|(a_cost, a), (b_cost, b)| {
            let (am, an) = a.output_tile();
            let (bm, bn) = b.output_tile();
            let reuse_tie = if prefer_tall_m {
                bm.cmp(&am)
            } else {
                bn.cmp(&an)
            };
            same_cost(*a_cost, *b_cost)
                .then(b.depth().cmp(&a.depth()))
                .then(b.outputs_per_tile().cmp(&a.outputs_per_tile()))
                .then(reuse_tie)
        });
        match feasibility {
            Feasibility::Model => ranked.into_iter().next().map(|(_, t)| t),
            Feasibility::Compiled(check) => ranked
                .into_iter()
                .find(|&(_, tiling)| {
                    probe::probe_body(shape, tiling, &sibling_caps)
                        .is_ok_and(|body| check.holds(&body))
                })
                .map(|(_, t)| t),
        }
    }

    /// CU-wave-quantized modelled time of launching `total_tiles` workgroups of `self` on `caps` (plus a small
    /// per-dispatch launch/activation-stream term), in the same unit across different tilings and across
    /// separate vs fused `SiblingTiled` launches.
    pub fn tiled_wave_cost(
        self,
        shape: TiledShape,
        total_tiles: usize,
        caps: &poot_target::DeviceCaps,
    ) -> f64 {
        let tile_cost = ContractionCost::tiled_for_tiles(self, shape, total_tiles, caps);
        let one_wave_cost = ContractionCost::tiled_for_tiles(self, shape, 1, caps);
        tile_cost + 0.01 * one_wave_cost
    }

    /// CU-wave-quantized modelled time of launching `total_tiles` workgroups of a co-located `Combined`
    /// tiled sibling contraction (`siblings` equal-`N` siblings) under `self` on `caps`.
    pub fn combined_tiled_wave_cost(
        self,
        shape: TiledShape,
        siblings: usize,
        total_tiles: usize,
        caps: &poot_target::DeviceCaps,
    ) -> f64 {
        let tile_cost =
            ContractionCost::combined_tiled_for_tiles(self, shape, siblings, total_tiles, caps);
        let one_wave_cost =
            ContractionCost::combined_tiled_for_tiles(self, shape, siblings, 1, caps);
        tile_cost + 0.01 * one_wave_cost
    }

    /// Whether `caps` runs `self` over `shape` as a co-located `Combined` tiled sibling contraction of
    /// `siblings` equal-`N` accumulators under the register model (`Bound::HeldShare`) and LDS cap.
    pub fn runs_over_combined(
        self,
        shape: TiledShape,
        siblings: usize,
        caps: &poot_target::DeviceCaps,
    ) -> bool {
        if !(poot_graph_ir::MIN_SIBLINGS..=poot_graph_ir::MAX_SIBLINGS).contains(&siblings)
            || matches!(self.pipeline, StagePipeline::DoubleAsync)
        {
            return false;
        }
        let mut sibling_caps = *caps;
        sibling_caps.async_global_to_lds = false;
        let Some(runs) = RunRegisters::of(shape, self.run) else {
            return false;
        };
        self.runs_on_combined(shape, siblings, &sibling_caps, runs, Bound::HeldShare)
            && shape.admits_tile_rows(self.output_tile().0)
    }

    /// Choose the cheapest single-stage [`RegisterTiling`] for a co-located `Combined` [`SiblingTiledSpec`]
    /// over `siblings` (`2..=8`) equal-`N` siblings (`shape.out_per_block == N`), enforcing multi-accumulator
    /// register and multi-`B`-tile LDS bounds and respecting `feasibility` (including compiled `RegisterFeedback`).
    pub fn combined_sibling_tiling(
        shape: TiledShape,
        siblings: usize,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<Self> {
        if !(poot_graph_ir::MIN_SIBLINGS..=poot_graph_ir::MAX_SIBLINGS).contains(&siblings)
            || shape.out_per_block == 0
        {
            return None;
        }
        let mut sibling_caps = *caps;
        sibling_caps.async_global_to_lds = false;
        let bound = match feasibility {
            Feasibility::Model => Bound::HeldShare,
            Feasibility::Compiled(_) => Bound::Lane,
        };
        let launch = sibling_caps.gemm_launch();
        let run = RunLength::dividing(shape.k);
        let runs = RunRegisters::of(shape, run)?;
        let narrowed = shape.narrowed.is_some();

        let mut candidates: Vec<Self> = Vec::new();
        if !narrowed {
            for lanes in [launch.register_lane_edge, launch.register_lane_edge_wide] {
                for rows in LANE_ROWS {
                    for cols in LANE_COLS {
                        let tiling = Self::scalar(
                            TileSize(lanes),
                            LaneRows(rows),
                            MicroCols::new(cols),
                            run,
                        );
                        if tiling.runs_on_combined(shape, siblings, &sibling_caps, runs, bound)
                            && shape.admits_tile_rows(tiling.output_tile().0)
                        {
                            candidates.push(tiling);
                        }
                    }
                }
            }
        } else if let Some((dtype, (layout, waves))) = shape
            .narrowed
            .and_then(|dt| Some((dt, Self::fragment_config(dt, &sibling_caps)?)))
        {
            let fill_wgs = sibling_caps.gemm_launch().fill_workgroups_per_unit.max(1) as usize;
            let per_cu_lds = sibling_caps
                .lds_bytes_per_compute_unit
                .known()
                .unwrap_or(u64::from(sibling_caps.lds_bytes)) as usize;
            let co_resident_lds = per_cu_lds / fill_wgs;

            for (waves_m, waves_n) in WAVE_GRIDS {
                if waves_m * waves_n > waves {
                    continue;
                }
                for rows in WAVE_FRAGMENTS {
                    for cols in WAVE_FRAGMENTS {
                        let base = Self {
                            owners_m: TileSize(waves_m),
                            owners_n: TileSize(waves_n),
                            micro: MicroTile::Fragment(FragmentTile {
                                dtype,
                                layout,
                                rows,
                                cols,
                            }),
                            run,
                            depth: FRAGMENT_DEPTHS[0],
                            pipeline: StagePipeline::Single,
                        };
                        if !shape.admits_tile_rows(base.output_tile().0) {
                            continue;
                        }
                        match bound {
                            Bound::HeldShare => {
                                let mut deepest: Option<Self> = None;
                                for &depth in Self::whole_request_depths(shape).iter().rev() {
                                    let cand = Self { depth, ..base };
                                    if cand.runs_on_combined(
                                        shape,
                                        siblings,
                                        &sibling_caps,
                                        runs,
                                        Bound::HeldShare,
                                    ) {
                                        deepest = Some(cand);
                                        break;
                                    }
                                }
                                if let Some(d_tiling) = deepest {
                                    candidates.push(d_tiling);
                                    let wg_lds = tiled::combined_lds_bytes(
                                        d_tiling.launch_shape(sibling_caps.lds_bytes as usize),
                                        siblings,
                                    );
                                    if wg_lds > co_resident_lds {
                                        for &depth in Self::whole_request_depths(shape).iter().rev()
                                        {
                                            if depth >= d_tiling.depth {
                                                continue;
                                            }
                                            let alt = Self { depth, ..d_tiling };
                                            let alt_lds = tiled::combined_lds_bytes(
                                                alt.launch_shape(sibling_caps.lds_bytes as usize),
                                                siblings,
                                            );
                                            if alt_lds <= co_resident_lds
                                                && alt.runs_on_combined(
                                                    shape,
                                                    siblings,
                                                    &sibling_caps,
                                                    runs,
                                                    Bound::HeldShare,
                                                )
                                            {
                                                candidates.push(alt);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            Bound::Lane => {
                                for &depth in Self::whole_request_depths(shape).iter().rev() {
                                    let cand = Self { depth, ..base };
                                    if cand.runs_on_combined(
                                        shape,
                                        siblings,
                                        &sibling_caps,
                                        runs,
                                        Bound::Lane,
                                    ) {
                                        candidates.push(cand);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if candidates.is_empty() {
                for (waves_m, waves_n) in WAVE_GRIDS {
                    if waves_m * waves_n > waves {
                        continue;
                    }
                    for rows in WAVE_FRAGMENTS {
                        for cols in WAVE_FRAGMENTS {
                            let cand = Self {
                                owners_m: TileSize(waves_m),
                                owners_n: TileSize(waves_n),
                                micro: MicroTile::Fragment(FragmentTile {
                                    dtype,
                                    layout,
                                    rows,
                                    cols,
                                }),
                                run,
                                depth: FRAGMENT_LANES / 2,
                                pipeline: StagePipeline::Single,
                            };
                            if shape.admits_tile_rows(cand.output_tile().0)
                                && cand.runs_on_combined(
                                    shape,
                                    siblings,
                                    &sibling_caps,
                                    runs,
                                    bound,
                                )
                            {
                                candidates.push(cand);
                            }
                        }
                    }
                }
            }
        }

        let mut ranked: Vec<(f64, Self)> = candidates
            .into_iter()
            .filter_map(|tiling| {
                let (edge_m, edge_n) = tiling.output_tile();
                let m_tiles = shape.working_row_tiles(edge_m);
                let n_tiles = shape.out_per_block.div_ceil(edge_n);
                let total_tiles = shape.blocks.checked_mul(m_tiles)?.checked_mul(n_tiles)?;
                let cost = ContractionCost::combined_tiled_for_tiles(
                    tiling,
                    shape,
                    siblings,
                    total_tiles,
                    &sibling_caps,
                );
                Some((cost, tiling))
            })
            .collect();
        ranked.sort_by(|(a_cost, a), (b_cost, b)| {
            same_cost(*a_cost, *b_cost)
                .then(b.depth().cmp(&a.depth()))
                .then(b.outputs_per_tile().cmp(&a.outputs_per_tile()))
        });
        match feasibility {
            Feasibility::Model => ranked.into_iter().next().map(|(_, t)| t),
            Feasibility::Compiled(check) => ranked
                .into_iter()
                .find(|&(_, tiling)| {
                    probe::combined_sibling_probe_body(shape, tiling, siblings, &sibling_caps)
                        .is_ok_and(|body| check.holds(&body))
                })
                .map(|(_, t)| t),
        }
    }

    /// The schedule of a contraction (POOT-1505): the cheapest, by the
    /// one [`ContractionCost`] model, of every candidate the device runs:
    /// - the scalar tilings of `shape` read exactly;
    /// - the per-row Gemv `gemv`, where the planner has one;
    /// - the fragment tilings of `shape` at its narrowed precision, where `shape.narrowed` permits one.
    ///
    /// Every tiling passes the one feasibility rule, `feasibility` (the register model, or the device's compiler on
    /// the candidate's probe, [`Feasibility`]). Each is costed over `shape`'s rows as
    /// the plan runs them: a grouped shape at every block a tiling of its precision has, the block chosen with the
    /// tiling, so the empty rows of a short expert tile are in every cost. A tie goes
    /// to the exact schedule: a narrowing rounds, so it must win. `None` when the device runs no candidate.
    ///
    /// The precision is this choice's output: a contraction reads its operands narrowed exactly when the choice is
    /// [`Selection::Narrowed`]. A precision policy that permits narrowing never obliges it.
    pub fn select(
        shape: TiledShape,
        gemv: Option<GemvShape>,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<Selection> {
        let exact = TiledShape {
            narrowed: None,
            ..shape
        };
        let tiled = Self::cheapest_grouping(exact, caps, feasibility)
            .map(|(cost, tiling)| (cost, Selection::Exact(tiling)));
        let gemv = gemv.map(|gemv| (ContractionCost::gemv(gemv, caps), Selection::Gemv));
        let narrowed = shape.narrowed.and_then(|dtype| {
            // Auto-narrowing requires multi-wave fragment support: a 1-wave cooperative-matrix
            // workgroup (wgpu's COOPMAT_WORKGROUP_SUBGROUPS == 1) loses to multi-wave scalar
            // register tiles on device clock (receipts/1436, 1439: 0.22x-0.61x of exact). A
            // declared narrowing on such a device still runs via `tiling_of`.
            let (_, max_waves) = Self::fragment_config(dtype, caps)?;
            (max_waves > 1).then_some(())?;
            Self::cheapest_grouping(shape, caps, feasibility)
                .map(|(cost, tiling)| (cost, Selection::Narrowed(tiling)))
        });
        Self::first_cheapest([tiled, gemv, narrowed].into_iter().flatten())
    }

    /// The cheapest of `ranked` (cost, schedule) pairs, a tie going to the earlier one: [`Self::select`] lists the
    /// exact schedules first, so a tie stays exact.
    fn first_cheapest(ranked: impl Iterator<Item = (f64, Selection)>) -> Option<Selection> {
        ranked
            .reduce(|best, next| if next.0 < best.0 { next } else { best })
            .map(|(_, selection)| selection)
    }

    /// The cheapest tiling of `shape` and its cost: over its rows as given when they are dense, and for grouped rows
    /// at every block a tiling of its precision has ([`Self::blocks_of`]), as a grouping of this contraction alone
    /// would take it (a tie going to the larger block, which runs fewer tiles). `None` when the device runs none.
    fn cheapest_grouping(
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        feasibility: Feasibility<'_>,
    ) -> Option<(f64, Self)> {
        let TiledRows::Grouped { groups, .. } = shape.rows else {
            return Self::cheapest(shape, caps, feasibility);
        };
        Self::blocks_of(&[shape], caps)
            .into_iter()
            .filter_map(|block| {
                Self::cheapest(
                    TiledShape {
                        rows: TiledRows::Grouped { groups, block },
                        ..shape
                    },
                    caps,
                    feasibility,
                )
            })
            .reduce(|best, next| if next.0 <= best.0 { next } else { best })
    }

    /// The output-tile rows some tiling of any of `shapes` has when its rows are free: the blocks a grouping can take,
    /// ascending.
    fn blocks_of(shapes: &[TiledShape], caps: &poot_target::DeviceCaps) -> Vec<usize> {
        let mut blocks: Vec<usize> = shapes
            .iter()
            .flat_map(|&shape| {
                let free = TiledShape {
                    rows: TiledRows::Dense,
                    ..shape
                };
                Self::candidates(free, caps).map(|tiling| tiling.output_tile().0)
            })
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        blocks
    }

    /// Whether the per-row Gemv `gemv` of an indexed contraction costs no more than the tiling of the same rows
    /// grouped by expert (`grouped`: its `rows` are `TiledRows::Grouped`, its block replaced by the cheapest one for
    /// this contraction alone, as a grouping of it by itself would take). Both are costed by the one
    /// [`ContractionCost`] model, the grouped one over the buckets the rows are expected to touch
    /// ([`TiledShape::working_row_tiles`]); a grouped shape the device runs no tiling for loses to any Gemv. The one
    /// question that decides where an indexed contraction stops being a Gemv, from the dimensions and the device
    /// alone.
    pub fn gemv_beats_grouped(
        gemv: GemvShape,
        grouped: TiledShape,
        caps: &poot_target::DeviceCaps,
    ) -> bool {
        if !matches!(grouped.rows, TiledRows::Grouped { .. }) {
            return false;
        }
        Self::cheapest_grouping(grouped, caps, Feasibility::Model)
            .is_none_or(|(grouped, _)| ContractionCost::gemv(gemv, caps) <= grouped)
    }

    /// The `K` values one barrier round of this tiling stages.
    pub fn depth(self) -> usize {
        self.depth
    }

    /// The shared-memory staging pipeline depth of this tiling.
    pub fn pipeline(self) -> StagePipeline {
        self.pipeline
    }

    fn is_async(self) -> bool {
        matches!(self.pipeline, StagePipeline::DoubleAsync)
    }

    /// This fragment geometry at its round depth, or `None` when the device runs it at none: the shallowest of
    /// [`FRAGMENT_DEPTHS`] whose round segment of every operand row (the activation's rows at
    /// `shape.activation_bits()` per value, the weight's at `shape.weight`'s bits) is at least one
    /// [`GLOBAL_REQUEST_BYTES`] request, the deepest when none is; and if [`Self::runs_on`] refuses that depth (its
    /// staged tiles outgrow the LDS, or the round it holds outgrows the lane's registers), the deepest shallower one
    /// it runs. When `caps.async_global_to_lds` holds, `StagePipeline::DoubleAsync` (within `two_stage_lds_cap`) is
    /// preferred ahead of falling back to `StagePipeline::Single`.
    fn fragment_depth(
        self,
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        runs: Option<RunRegisters>,
    ) -> Option<Self> {
        let pipelines: &[StagePipeline] = if caps.async_global_to_lds {
            &[StagePipeline::DoubleAsync, StagePipeline::Single]
        } else {
            &[StagePipeline::Single]
        };
        pipelines.iter().find_map(|&pipeline| {
            Self::whole_request_depths(shape)
                .iter()
                .rev()
                .map(|&depth| Self {
                    depth,
                    pipeline,
                    ..self
                })
                .find(|tiling| {
                    runs.is_some_and(|runs| tiling.runs_on(shape, caps, runs, Bound::HeldShare))
                })
        })
    }

    /// [`FRAGMENT_DEPTHS`] up to the shallowest at which one round's segment of every operand row of `shape` is a
    /// whole [`GLOBAL_REQUEST_BYTES`] request (all of them when none is): the depths a fragment geometry may run.
    fn whole_request_depths(shape: TiledShape) -> &'static [usize] {
        let narrowest = shape.activation_bits().min(shape.weight.bits()).max(1) as usize;
        let whole = FRAGMENT_DEPTHS
            .iter()
            .position(|&depth| depth * narrowest >= GLOBAL_REQUEST_BYTES * 8)
            .unwrap_or(FRAGMENT_DEPTHS.len() - 1);
        &FRAGMENT_DEPTHS[..=whole]
    }

    /// The f32 registers each lane of this tiling holds across the `K` loop: a scalar tile's accumulators, a
    /// fragment tile's accumulator fragments.
    pub(crate) fn accumulator_registers(self) -> u32 {
        match self.micro {
            MicroTile::Scalar { rows, cols } => rows.get() * cols.get(),
            MicroTile::Fragment(tile) => tile.rows * tile.cols * FRAGMENT_ACCUMULATOR_REGISTERS,
        }
    }

    /// Whether the `(activation, weight)` operands of `shape` qualify for direct `AsyncCopyGlobalToLds`
    /// under `self` (when `self.pipeline == StagePipeline::DoubleAsync`).
    fn async_operands(self, shape: TiledShape) -> (bool, bool) {
        if !matches!(self.pipeline, StagePipeline::DoubleAsync)
            || !matches!(self.micro, MicroTile::Fragment(_))
        {
            return (false, false);
        }
        let lanes = self.workgroup_lanes();
        let (rows, cols) = self.output_tile();
        let act = shape.activation_direct_async()
            && tiled::async_copy_width(shape.k, rows, self.depth, lanes).is_some();
        let wt = shape.weight_direct_async()
            && tiled::async_copy_width(shape.k, cols, self.depth, lanes).is_some();
        (act, wt)
    }

    /// The 32-bit registers each lane of this tiling holds at once across its `K` loop (POOT-1505): its
    /// accumulators, and its share of a round of both operands, `runs` registers per staged run of each. Under
    /// `StagePipeline::DoubleAsync`, operands copied directly via `AsyncCopyGlobalToLds` contribute `0` held
    /// staging registers.
    fn loop_registers(self, shape: TiledShape, runs: RunRegisters) -> u32 {
        let lanes = self.workgroup_lanes();
        let (rows, cols) = self.output_tile();
        let run = self.run.get() as usize;
        let lane_runs = |extent: usize| (extent * self.depth).div_ceil(lanes).div_ceil(run) as u32;
        let (act_async, wt_async) = self.async_operands(shape);
        let act_regs = if act_async {
            0
        } else {
            lane_runs(rows) * runs.activation
        };
        let wt_regs = if wt_async {
            0
        } else {
            lane_runs(cols) * runs.weight
        };
        self.accumulator_registers() + act_regs + wt_regs
    }

    pub(crate) fn combined_accumulator_registers(self, siblings: usize) -> u32 {
        (siblings as u32).saturating_mul(self.accumulator_registers())
    }

    fn combined_loop_registers(self, runs: RunRegisters, siblings: usize) -> u32 {
        let lanes = self.workgroup_lanes();
        let (rows, cols) = self.output_tile();
        let run = self.run.get() as usize;
        let lane_runs = |extent: usize| (extent * self.depth).div_ceil(lanes).div_ceil(run) as u32;
        let act_regs = lane_runs(rows).saturating_mul(runs.activation);
        let wt_regs = (siblings as u32)
            .saturating_mul(lane_runs(cols))
            .saturating_mul(runs.weight);
        self.combined_accumulator_registers(siblings)
            .saturating_add(act_regs)
            .saturating_add(wt_regs)
    }

    fn runs_on_combined(
        self,
        shape: TiledShape,
        siblings: usize,
        caps: &poot_target::DeviceCaps,
        runs: RunRegisters,
        bound: Bound,
    ) -> bool {
        if matches!(self.pipeline, StagePipeline::DoubleAsync) || shape.layout != WeightLayout::Nk {
            return false;
        }
        let lane_count = self.workgroup_lanes();
        let budget = caps.gemm_launch().register_budget;
        let launch = self.launch_shape(caps.lds_bytes as usize);
        let lds_cap = caps.lds_bytes as usize;
        u32::try_from(lane_count).is_ok_and(|lanes| match bound {
            Bound::HeldShare => {
                self.combined_accumulator_registers(siblings) <= budget.accumulators(lanes)
                    && self.combined_loop_registers(runs, siblings) <= budget.loop_registers(lanes)
            }
            Bound::Lane => {
                self.combined_loop_registers(runs, siblings) <= budget.lane_registers(lanes)
            }
        }) && lane_count <= caps.max_workgroup_invocations as usize
            && lane_count <= caps.max_workgroup_size[0] as usize
            && tiled::combined_lds_bytes(launch, siblings) <= lds_cap
            && tiled::stages_evenly(
                launch,
                self.run.get() as usize,
                shape.layout,
                shape.out_per_block,
            )
    }

    /// Whether `caps` runs this tiling over `shape`: its workgroup fits, a lane's accumulators fit its register
    /// budget (`caps.gemm_launch().register_budget`, a quarter of what a lane of this workgroup keeps resident) and
    /// so do all the registers it holds across the loop ([`Self::loop_registers`] within the budget's
    /// [`poot_target::RegisterBudget::loop_registers`], half of it: a tiling over it spills, POOT-1505), its staged
    /// tiles (and the scratch an `Opaque` fragment spills to) fit the LDS (capped by `caps.two_stage_lds_cap()` for
    /// `StagePipeline::DoubleAsync`) and stage in whole slots. Under [`Bound::Lane`] (a compiler decides the spill)
    /// the registers it holds need only fit the lane's whole file.
    fn runs_on(
        self,
        shape: TiledShape,
        caps: &poot_target::DeviceCaps,
        runs: RunRegisters,
        bound: Bound,
    ) -> bool {
        let lane_count = self.workgroup_lanes();
        let budget = caps.gemm_launch().register_budget;
        let launch = self.launch_shape(caps.lds_bytes as usize);
        let lds_cap = match self.pipeline {
            StagePipeline::Single => caps.lds_bytes as usize,
            StagePipeline::DoubleAsync => {
                if !caps.async_global_to_lds {
                    return false;
                }
                let (act_async, wt_async) = self.async_operands(shape);
                if !(act_async || wt_async) {
                    return false;
                }
                caps.two_stage_lds_cap()
            }
        };
        u32::try_from(lane_count).is_ok_and(|lanes| match bound {
            Bound::HeldShare => {
                self.accumulator_registers() <= budget.accumulators(lanes)
                    && self.loop_registers(shape, runs) <= budget.loop_registers(lanes)
            }
            Bound::Lane => self.loop_registers(shape, runs) <= budget.lane_registers(lanes),
        }) && lane_count <= caps.max_workgroup_invocations as usize
            && lane_count <= caps.max_workgroup_size[0] as usize
            && tiled::lds_bytes(launch) <= lds_cap
            && tiled::stages_evenly(
                launch,
                self.run.get() as usize,
                shape.layout,
                shape.out_per_block,
            )
    }

    pub(crate) fn run(self) -> RunLength {
        self.run
    }

    fn launch_shape(self, lds_bytes: usize) -> tiled::LaunchShape {
        let owners = (self.owners_m.get() as usize, self.owners_n.get() as usize);
        tiled::LaunchShape {
            owners,
            micro: self.micro,
            depth: self.depth,
            alias_scratch: tiled::aliases_scratch(owners, self.micro, lds_bytes),
            pipeline: self.pipeline,
        }
    }

    /// The terms of this tiling's modelled time for `shape` on `caps`, before the device's
    /// [`poot_target::calibration::CostRatios`] weigh them: what the calibration fit regresses a measured time on.
    #[cfg(any(test, feature = "test-support"))]
    pub fn cost_terms(self, shape: TiledShape, caps: &poot_target::DeviceCaps) -> CostTerms {
        ContractionCost::tiled_terms(self, shape, caps)
    }

    /// The schedule that runs this tiling.
    pub fn schedule(self) -> Schedule {
        match self.micro {
            MicroTile::Scalar { rows, cols } => Schedule::RegisterTiled {
                lanes: self.owners_m,
                rows,
                cols,
                run: self.run,
            },
            MicroTile::Fragment(tile) => Schedule::FragmentTiled {
                waves_m: self.owners_m,
                waves_n: self.owners_n,
                tile,
                run: self.run,
                depth: self.depth as u32,
                pipeline: self.pipeline,
            },
        }
    }

    /// The lanes of the workgroup that computes one output tile.
    pub fn workgroup_lanes(self) -> usize {
        self.owners_m.get() as usize * self.owners_n.get() as usize * self.micro.owner_lanes()
    }

    /// The `(rows, columns)` of the output tile one workgroup computes.
    pub fn output_tile(self) -> (usize, usize) {
        self.micro
            .output_tile(self.owners_m.get() as usize, self.owners_n.get() as usize)
    }

    fn outputs_per_tile(self) -> usize {
        let (rows, cols) = self.output_tile();
        rows * cols
    }
}

/// The bare edge, so a schedule's `Debug` (part of the planner's kernel key) reads `Tiled { tile: 8 }`.
impl std::fmt::Debug for TileSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::probe::probe_body;
    use super::*;
    use poot_target::FragmentConfig;

    impl RegisterTiling {
        /// [`Self::loop_registers`] of this tiling over `shape`, `None` for a weight whose decode the emitter cannot
        /// state: what the register spill rows (`register_budget`) hold the compiler's count against.
        pub(crate) fn loop_registers_over(self, shape: TiledShape) -> Option<u32> {
            RunRegisters::of(shape, self.run).map(|runs| self.loop_registers(shape, runs))
        }
    }

    fn shape(m: usize, k: usize, n: usize) -> TiledShape {
        TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout: WeightLayout::Nk,
            rows: crate::TiledRows::Dense,
            narrowed: None,
            weight: crate::StagedWeight::Dense { bits: 32 },
            activation_stored: None,
        }
    }

    /// Whether the selection over `shape`'s exact and narrowed schedules chooses its fragment tiling.
    fn narrows(shape: TiledShape, gemv: Option<GemvShape>, caps: &poot_target::DeviceCaps) -> bool {
        RegisterTiling::select(shape, gemv, caps, Feasibility::Model)
            .is_some_and(Selection::narrows)
    }

    /// A one-row dense decode contraction stays on the Gemv on gfx1151 through HSA at every output count, the vocabulary
    /// head's (150 000 columns and up) included: past the point where both launches fill the device, the Gemv costs
    /// `1 + (1 + 1 / cols) * direct_value` issues per output and a fragment tiling a fixed 20, so the Gemv's direct
    /// value must stay under the crossover (15.2 for four columns per workgroup). The direct value POOT-1489 fitted
    /// on the indexed corpus alone (16.8) sat above it, so the head moved onto a matrix unit that reads the same
    /// weight bytes through an LDS stage and decode went 8 % slower (POOT-1503). Mutation: restore
    /// `STRIX_HALO_HSA_COST_RATIOS.direct_value` to 16.8; the rows from 16 384 columns up go red (observed: `[1, 1024] x [16384, 1024]^T moved onto a matrix unit`).
    #[test]
    fn a_one_row_dense_decode_stays_on_the_gemv_at_every_output_count() {
        let caps = poot_target::DeviceCaps {
            matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32)),
            compute_units: poot_target::Queried::Known(40),
            perf_calibration: poot_target::calibration::Calibrated::STRIX_HALO_HSA,
            ..poot_target::DeviceCaps::rocm_default()
        };
        for (n, k) in [
            (1024, 1024),
            (16384, 1024),
            (65536, 1024),
            (128_256, 4096),
            (151_936, 1024),
            (151_936, 2560),
            (262_144, 2048),
        ] {
            let narrow = TiledShape {
                narrowed: Some(FragmentDtype::F16),
                weight: crate::StagedWeight::Dense { bits: 16 },
                ..shape(1, k, n)
            };
            let gemv = GemvShape {
                outputs: n,
                k,
                width: 128,
                cols: 4,
            };
            assert!(
                !narrows(narrow, Some(gemv), &caps),
                "[1, {k}] x [{n}, {k}]^T moved onto a matrix unit"
            );
        }
    }

    /// A long prefill projection (`[2048, 1024] x [3072, 1024]^T`) fills the device many times over, so the
    /// tiling that stages least per FMA wins: the wide lane grid of 8x8 register tiles, a 128 x 128 output tile,
    /// on the ROCm, PTX and wgpu caps. Mutation: cost the lane step alone (drop the launch-lanes factor in
    /// `RegisterTiling::cost`); the smallest register tile wins and this row goes red.
    #[test]
    fn a_long_prefill_takes_the_widest_tile() {
        for caps in [
            poot_target::DeviceCaps::rocm_default(),
            poot_target::DeviceCaps::ptx_default(),
            poot_test_util::device_caps::wgpu_rdna3_igpu(),
        ] {
            let tiling = RegisterTiling::choose(shape(2048, 1024, 3072), &caps);
            assert_eq!(
                (tiling.workgroup_lanes(), tiling.output_tile()),
                (256, (128, 128)),
                "{tiling:?}"
            );
        }
    }

    /// Rows spread uniformly over buckets touch `G (1 - (1 - 1/G)^M)` of them, rounded up: 82 of 129 buckets at
    /// `M = 129` (rows share long before `M` reaches `G`), every bucket at `M >> G`, and never more than the rows or
    /// fewer than one. Mutation: answer `groups.min(rows)` (the old even spread); the `M = G` row goes red.
    #[test]
    fn rows_expected_to_touch_fewer_buckets_than_they_have() {
        assert_eq!(expected_touched_buckets(129, 129), 82);
        assert_eq!(expected_touched_buckets(129, 4), 4);
        assert_eq!(expected_touched_buckets(129, 4096), 129);
        assert_eq!(expected_touched_buckets(1, 5), 1);
        assert_eq!(expected_touched_buckets(129, 0), 1);
        // The working tiles follow: 129 rows over 129 buckets are 82 buckets of 2 rows, each its own 16-row tile.
        let grouped = TiledShape {
            rows: TiledRows::Grouped {
                groups: 129,
                block: 16,
            },
            ..shape(129, 2048, 1024)
        };
        assert_eq!(grouped.working_row_tiles(16), 82);
    }

    /// A routed projection of `rows` rows over `experts` experts of a bf16 `[N, K]` stack: the grouped tiled shape and
    /// the Gemv launch the planner would cost against it.
    fn routed(rows: usize, experts: usize) -> (GemvShape, TiledShape) {
        let grouped = TiledShape {
            blocks: 1,
            m_per_block: rows,
            out_per_block: 1024,
            k: 1024,
            layout: WeightLayout::Nk,
            rows: TiledRows::Grouped {
                groups: experts + 1,
                block: 0,
            },
            narrowed: None,
            weight: crate::StagedWeight::Dense { bits: 16 },
            activation_stored: None,
        };
        let gemv = GemvShape {
            outputs: rows * 1024,
            k: 1024,
            width: 256,
            cols: 4,
        };
        (gemv, grouped)
    }

    /// Where an indexed contraction stops being a Gemv is the cost model's (POOT-1489), and on gfx1151 through HSA it
    /// is where `calibrate-launch indexed` measured it for a `1024 x 1024` bf16 expert: 16 rows over 8 experts are a
    /// Gemv (the grouping timed 2.1x slower), 256 over 8 are grouped (it timed 0.6x), 256 over 128 are a Gemv (2.1x),
    /// 4096 over 128 grouped again (0.16x). The retired 32-row switch had the third row wrong. Mutation: compare
    /// `gemv > grouped` in `gemv_beats_grouped`; every row inverts and goes red.
    #[test]
    fn the_gemv_gives_way_to_the_grouping_where_the_rows_share_their_experts() {
        let backend = poot_target::Backend::AmdGcn(poot_target::AmdArch::gfx1151());
        let caps = poot_test_util::device_caps::default_caps_for(backend);
        for (rows, experts, gemv_wins) in [
            (16, 8, true),
            (256, 8, false),
            (256, 128, true),
            (4096, 128, false),
        ] {
            let (gemv, grouped) = routed(rows, experts);
            assert_eq!(
                RegisterTiling::gemv_beats_grouped(gemv, grouped, &caps),
                gemv_wins,
                "{rows} rows over {experts} experts"
            );
        }
    }

    /// A grouped shape the device runs no tiling for loses to any Gemv, and a dense shape is never the grouping's:
    /// the comparison answers only for rows grouped by expert. Mutation: answer `true` for a dense shape; the second
    /// assertion goes red.
    #[test]
    fn the_comparison_is_for_grouped_rows_on_a_device_that_tiles_them() {
        let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let (gemv, grouped) = routed(256, 8);
        let dense = TiledShape {
            rows: TiledRows::Dense,
            ..grouped
        };
        assert!(!RegisterTiling::gemv_beats_grouped(gemv, dense, &caps));
        let no_tiling = poot_target::DeviceCaps {
            max_workgroup_invocations: 1,
            max_workgroup_size: [1, 1, 1],
            ..caps
        };
        assert!(
            RegisterTiling::gemv_beats_grouped(gemv, grouped, &no_tiling),
            "a device that runs no tile of the grouping runs the Gemv"
        );
    }

    /// Grouped rows compute whole tiles per bucket and launch the grouping's padded positions: 4096 rows over 64
    /// experts (65 buckets) at a 128-row block are 65 working tiles (63 rows a bucket, one tile each), against 32 for
    /// the same rows dense, and a grid of `(4096 + 65 * 127) / 128 * 128` positions. Mutation: count a grouped
    /// shape's working tiles as the dense rows' in `TiledShape::working_row_tiles`; this row goes red.
    #[test]
    fn grouped_rows_count_whole_tiles_per_bucket() {
        let grouped = TiledShape {
            rows: TiledRows::Grouped {
                groups: 65,
                block: 128,
            },
            ..shape(4096, 2048, 1024)
        };
        assert_eq!(grouped.working_row_tiles(128), 65);
        assert_eq!(shape(4096, 2048, 1024).working_row_tiles(128), 32);
        assert_eq!(grouped.grid_rows(), (4096 + 65 * 127) / 128 * 128);
        assert!(grouped.admits_tile_rows(128) && !grouped.admits_tile_rows(64));
    }

    /// A grouping's block is the tile rows its contractions run cheapest together, and every tiling of a grouped
    /// shape has exactly those rows: with four rows per expert (512 rows over 128 experts) the block is shorter than
    /// the dense shape's tile, since a taller tile computes mostly padding. Mutation: as above (count a grouped
    /// shape's working tiles as the dense rows'); the block becomes the dense tile and this row goes red.
    #[test]
    fn a_grouping_with_few_rows_per_expert_takes_a_short_block() {
        let caps = poot_target::DeviceCaps::rocm_default();
        let dense = RegisterTiling::choose(shape(512, 2048, 1024), &caps);
        let shapes = [shape(512, 2048, 1024), shape(512, 1024, 2048)].map(|shape| TiledShape {
            rows: TiledRows::Grouped {
                groups: 129,
                block: 0,
            },
            ..shape
        });
        let block = RegisterTiling::grouped_block(&shapes, &caps).expect("a block");
        assert!(
            block < dense.output_tile().0,
            "block {block} vs dense {dense:?}"
        );
        for shape in shapes {
            let tiling = RegisterTiling::choose(
                TiledShape {
                    rows: TiledRows::Grouped { groups: 129, block },
                    ..shape
                },
                &caps,
            );
            assert_eq!(tiling.output_tile().0, block, "{tiling:?}");
        }
    }

    /// A contraction too small to fill the device costs one lane's own steps whatever its tile, so the cheapest
    /// lane step wins: sixteen rows of 1024 columns take the narrow grid's smallest tile (16 x 32), not the
    /// 128 x 128 tile whose lanes would each do four times the work. Mutation: drop the `max(1.0)` floor in
    /// `RegisterTiling::cost`; every tiling then scales with its padded lanes, the 16 x 64 tile wins and this
    /// row goes red.
    #[test]
    fn a_contraction_below_the_device_takes_the_cheapest_lane_step() {
        let tiling = RegisterTiling::choose(
            shape(16, 1024, 1024),
            &poot_target::DeviceCaps::rocm_default(),
        );
        assert_eq!(
            (tiling.workgroup_lanes(), tiling.output_tile()),
            (64, (16, 32)),
            "{tiling:?}"
        );
    }

    /// A narrowed contraction on a device whose fragment workgroup is one wave (`wgpu`:
    /// `COOPMAT_WORKGROUP_SUBGROUPS == 1`) stays on the exact scalar tiling, while raw Vulkan (`ANY_WAVES`,
    /// multi-wave) narrows onto `128 x 128` `FragmentTiled` within `65,536` B LDS (`rounding = 1.0`).
    /// Mutation: disable scratch LDS aliasing (`staged + scratch` in `tiled::lds_bytes`); the `128 x 128` tile
    /// exceeds `65,536` B and this row goes red.
    #[test]
    fn a_fragment_tile_of_one_wave_loses_to_the_exact_tiling() {
        use poot_target::{CooperativeMatrixConfig, FragmentShape, MatrixUnits, Queried};
        let device = |waves| poot_target::DeviceCaps {
            matrix_units: Queried::Known(MatrixUnits::cooperative_matrix(
                [CooperativeMatrixConfig {
                    shape: FragmentShape::M16N16K16,
                    ab_f16: true,
                    result_f32: true,
                }],
                32,
                waves,
                Queried::Known(poot_target::calibration::GFX11_MATRIX_FMA_RATE),
            )),
            ..poot_test_util::device_caps::wgpu_rdna3_igpu()
        };
        let narrow = TiledShape {
            narrowed: Some(FragmentDtype::F16),
            ..shape(2048, 1024, 3072)
        };
        let wgpu_caps = device(1);
        assert!(!narrows(narrow, None, &wgpu_caps));
        let held = RegisterTiling::tiling_of(narrow, &wgpu_caps, Feasibility::Model)
            .expect("a declared narrowing runs");
        assert!(matches!(held.micro, MicroTile::Fragment(_)), "{held:?}");

        let many_waves = FragmentConfig::ANY_WAVES;
        let vulkan_caps = device(many_waves);
        assert!(narrows(narrow, None, &vulkan_caps));
        let tiling =
            RegisterTiling::tiling_of(narrow, &vulkan_caps, Feasibility::Model).expect("fragments");
        assert!(
            matches!(tiling.micro, MicroTile::Fragment(_))
                && tiling.workgroup_lanes() > FRAGMENT_LANES,
            "{tiling:?}"
        );
        assert_eq!(tiling.output_tile(), (128, 128), "{tiling:?}");
        assert!(
            tiled::lds_bytes(tiling.launch_shape(vulkan_caps.lds_bytes as usize)) <= 65_536,
            "128x128 Opaque FragmentTiled must fit 64 KiB LDS, got {} B",
            tiled::lds_bytes(tiling.launch_shape(vulkan_caps.lds_bytes as usize))
        );
        assert_eq!(tiling.cost_terms(narrow, &vulkan_caps).rounding, 1.0);
    }

    /// The matrix unit is the cheapest schedule of a prefill contraction on gfx1151, and the per-row Gemv is the
    /// cheapest of a decode row: the Gemv's cost (`ContractionCost::gemv`, the same unit as the tilings') beats the
    /// fragment tiling of one row, and loses to it once the launch covers enough rows to fill the device. A narrowed
    /// shape has no scalar candidate. Mutation: drop the Gemv alternative from `RegisterTiling::select`; the one-row
    /// contraction wins on a matrix unit and this row goes red.
    #[test]
    fn the_gemv_beats_a_matrix_unit_at_one_row_and_loses_at_many() {
        let caps = poot_target::DeviceCaps {
            matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32)),
            compute_units: poot_target::Queried::Known(40),
            ..poot_target::DeviceCaps::rocm_default()
        };
        let narrow = |m| TiledShape {
            narrowed: Some(FragmentDtype::F16),
            weight: crate::StagedWeight::Dense { bits: 16 },
            ..shape(m, 2048, 2048)
        };
        let gemv = |rows: usize| GemvShape {
            outputs: rows * 2048,
            k: 2048,
            width: 256,
            cols: 4,
        };
        assert!(!narrows(narrow(1), Some(gemv(1)), &caps));
        assert!(
            narrows(narrow(1), None, &caps),
            "the Gemv term is what keeps one row exact"
        );
        assert!(narrows(narrow(2048), Some(gemv(2048)), &caps));
        assert!(
            RegisterTiling::candidates(narrow(512), &caps)
                .all(|tiling| matches!(tiling.micro, MicroTile::Fragment(_))),
            "a narrowed shape tiles on fragments alone"
        );
    }

    /// The matrix unit's rate is the device's, read from its fragment config: the same fragment tiling on the same
    /// shape issues a quarter of the multiply FMAs at rate 4 that it does at rate 1, and an unknown rate gives the
    /// unit no credit (rate 1). The scalar tilings' terms do not move with it.
    /// Mutation: read a constant 4 instead of `fma_rate` in `cost_terms`; the rate-1 and rate-16 rows go red.
    #[test]
    fn the_matrix_units_rate_discounts_the_fragment_multiply() {
        use poot_target::{FragmentLayout, LaneMap, MatrixUnits, Queried};
        let caps_with = |fma_rate| poot_target::DeviceCaps {
            matrix_units: Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
                FragmentDtype::Bf16,
                FragmentLayout::Declared(LaneMap::Rdna3),
                32,
                FragmentConfig::ANY_WAVES,
                fma_rate,
            )])),
            ..poot_target::DeviceCaps::rocm_default()
        };
        let narrow = TiledShape {
            narrowed: Some(FragmentDtype::Bf16),
            ..shape(2048, 1024, 3072)
        };
        let fragment_fma = |rate, caps: &poot_target::DeviceCaps| {
            let tiling = RegisterTiling::candidates(narrow, caps)
                .find(|t| matches!(t.micro, MicroTile::Fragment(_)))
                .expect("a fragment candidate");
            (tiling, tiling.cost_terms(narrow, caps).fma, rate)
        };
        let (tiling, unknown, _) =
            fragment_fma(Queried::<u8>::Unknown, &caps_with(Queried::Unknown));
        let (_, one, _) = fragment_fma(Queried::Known(1), &caps_with(Queried::Known(1)));
        let (same, four, _) = fragment_fma(Queried::Known(4), &caps_with(Queried::Known(4)));
        let (_, sixteen, _) = fragment_fma(Queried::Known(16), &caps_with(Queried::Known(16)));
        assert_eq!(tiling, same, "the same candidate is costed at every rate");
        assert_eq!(unknown, one, "an unknown rate is no credit");
        assert_eq!(four * 4.0, one);
        assert_eq!(sixteen * 16.0, one);
        // A narrowed read takes fragment tilings only, so the scalar tilings are the exact shape's.
        let exact = shape(2048, 1024, 3072);
        let scalar = |caps: &poot_target::DeviceCaps| {
            RegisterTiling::candidates(exact, caps)
                .find(|t| matches!(t.micro, MicroTile::Scalar { .. }))
                .expect("a scalar candidate")
                .cost_terms(exact, caps)
        };
        assert_eq!(
            scalar(&caps_with(Queried::Known(1))),
            scalar(&caps_with(Queried::Known(16)))
        );
    }

    /// A fragment round stages whole global requests of every operand row: over a bf16 `[N, K]` weight (64 bytes a
    /// row at 32 values) the round is 64 deep, over an f32 `[K, N]` weight (128 bytes at 32) it stays 32; and a
    /// device whose LDS cannot hold the 64-deep tiles takes the deepest that fits. The planner's long-prefill tile is
    /// the same 128 x 128 of 4 x 2 waves for both layouts: every fragment operand is staged `X`-major, so the two
    /// grids of that tile load alike and the first wins. An activation the planner stored bf16 (POOT-1448) is a
    /// 64-byte row at 32 values too, so over an f32 `[N, K]` weight its round is 64 deep. Mutation: size the depth from
    /// the activation alone (drop `shape.weight.bits()` from `fragment_depth`'s `narrowest`); the bf16 weight row takes
    /// 32 and goes red. Mutation: size it from the weight alone (drop `shape.activation_bits()`); the bf16 activation
    /// row takes 32 and goes red.
    #[test]
    fn a_fragment_round_stages_whole_requests_of_every_operand_row() {
        let caps = poot_target::DeviceCaps {
            matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32)),
            ..poot_target::DeviceCaps::rocm_default()
        };
        let planned = |layout, (weight_bits, activation_stored), caps: &poot_target::DeviceCaps| {
            RegisterTiling::choose(
                TiledShape {
                    layout,
                    narrowed: Some(FragmentDtype::Bf16),
                    weight: StagedWeight::Dense { bits: weight_bits },
                    activation_stored,
                    ..shape(2048, 1024, 3072)
                },
                caps,
            )
        };
        for (layout, bits, depth) in [
            (WeightLayout::Nk, (16, None), 64),
            (WeightLayout::Kn, (32, None), 32),
            (WeightLayout::Nk, (32, Some(FragmentDtype::Bf16)), 64),
        ] {
            let tiling = planned(layout, bits, &caps);
            let MicroTile::Fragment(tile) = tiling.micro else {
                panic!("{layout:?}: {tiling:?}");
            };
            assert_eq!(
                (
                    tiling.depth(),
                    (tiling.owners_m.get(), tiling.owners_n.get()),
                    (tile.rows, tile.cols)
                ),
                (depth, (4, 2), (2, 4)),
                "{layout:?}: {tiling:?}"
            );
        }
        // The 36 KiB of a 128 x 128 tile 64 deep do not fit a 32 KiB LDS; its 20 KiB 32 deep do.
        let small_lds = poot_target::DeviceCaps {
            lds_bytes: 32 * 1024,
            ..caps
        };
        let tiling = planned(WeightLayout::Nk, (16, None), &small_lds);
        assert!(
            matches!(tiling.micro, MicroTile::Fragment(_)) && tiling.depth() == 32,
            "{tiling:?}"
        );
    }

    /// The candidates are the tilings the device runs: a device whose workgroup holds 64 invocations is offered
    /// only the narrow (8x8) lane grid, and one whose LDS holds 8 KiB none whose two staged tiles need more.
    /// Mutation: drop the `lds_bytes` clause of `RegisterTiling::runs_on`; the 64 x 64 tiles (8.3 KiB) are
    /// offered on the small-LDS device and this row goes red.
    #[test]
    fn the_candidates_are_the_tilings_the_device_runs() {
        let small_workgroup = poot_target::DeviceCaps {
            max_workgroup_invocations: 64,
            ..poot_target::DeviceCaps::rocm_default()
        };
        assert!(
            RegisterTiling::candidates(shape(512, 1024, 1024), &small_workgroup)
                .all(|tiling| tiling.workgroup_lanes() == 64)
        );
        let small_lds = poot_target::DeviceCaps {
            lds_bytes: 8 * 1024,
            ..poot_target::DeviceCaps::rocm_default()
        };
        let offered: Vec<RegisterTiling> =
            RegisterTiling::candidates(shape(512, 1024, 1024), &small_lds).collect();
        assert!(!offered.is_empty());
        for tiling in offered {
            assert!(
                tiled::lds_bytes(tiling.launch_shape(small_lds.lds_bytes as usize)) <= 8 * 1024,
                "{tiling:?}"
            );
        }
    }

    /// POOT-1505: a fragment tiling of a short-prompt projection over a packed expert stack holds no more registers
    /// across its loop than the lane's held share. The Flash-Next expert up projection at 128 tokens (1280 IQ2_XS rows
    /// routed to 512 experts, K 2560, N 640) narrowed to f16 on gfx1151 grouped in 16-row tiles: the 16 x 128 tile at
    /// a 64-deep round the planner took before (two waves; 432 registers a lane holds across the loop against the
    /// held share of 128, 720 VGPRs spilled when compiled; the 128-token first token took twice the exact plan's,
    /// POOT-1504) is no candidate, and neither is its 32-deep round (232). A 16-row fragment tiling remains (the
    /// 16 x 64 tile at a 32-deep round, 120), so the contraction still narrows. Mutation: drop the
    /// `loop_registers` clause of `RegisterTiling::runs_on`; the 16 x 128 tile at 64 is a candidate again and the
    /// row names it.
    #[test]
    fn a_packed_expert_round_stays_within_the_lanes_held_registers() {
        let backend = poot_target::Backend::AmdGcn(poot_target::AmdArch::gfx1151());
        let caps = poot_test_util::device_caps::default_caps_for(backend);
        let precision = poot_graph_ir::OperandPrecision::Narrow(FragmentDtype::F16);
        let grouped = TiledShape {
            blocks: 1,
            m_per_block: 1280,
            out_per_block: 640,
            k: 2560,
            layout: WeightLayout::Nk,
            rows: TiledRows::Grouped {
                groups: 513,
                block: 16,
            },
            narrowed: precision.fragment_dtype(),
            weight: StagedWeight::Packed(poot_quant::WeightFormat::Iq2_Xs),
            activation_stored: None,
        };
        let (layout, _) = RegisterTiling::fragment_config(FragmentDtype::F16, &caps)
            .expect("gfx1151 has an f16 matrix unit");
        let tile = |cols, depth| RegisterTiling {
            owners_m: TileSize(1),
            owners_n: TileSize(2),
            micro: MicroTile::Fragment(FragmentTile {
                dtype: FragmentDtype::F16,
                layout,
                rows: 1,
                cols,
            }),
            run: RunLength::dividing(2560),
            depth,
            pipeline: StagePipeline::Single,
        };
        let candidates: Vec<RegisterTiling> = RegisterTiling::candidates(grouped, &caps).collect();
        for refused in [tile(4, 64), tile(4, 32)] {
            assert!(
                !candidates.contains(&refused),
                "a tiling that spills its round is a candidate: {:?}",
                refused.schedule()
            );
        }
        assert!(
            candidates.contains(&tile(2, 32)),
            "the 16 x 64 tile at 32 holds its round: {candidates:?}"
        );
        assert!(RegisterTiling::tiling_of(grouped, &caps, Feasibility::Model).is_some());
    }

    /// POOT-1505: a shape no fragment tiling holds at a whole-request depth stages one fragment step a round, and only
    /// such a shape. On a one-wave fragment workgroup a narrowed packed linear of 4 rows over an act-order GPTQ weight
    /// (8 columns of 256, 4 groups) fits a 32-deep round on the default 256-VGPR SPIR-V caps (held share 128), and on
    /// a tightened 160-register lane file (held share 80) it falls back to one 16-deep fragment step while the same
    /// linear over Q8_0 still holds a whole 32-deep round (and 64 on the 256-VGPR lane). Mutation: drop the one-step
    /// fallback of `RegisterTiling::candidates`; the 160-register GPTQ row has no fragment tiling and reads `None`.
    #[test]
    fn a_shape_no_whole_round_holds_stages_one_fragment_step() {
        use poot_quant::{GroupMap, WeightFormat};
        let caps_256 =
            poot_test_util::device_caps::default_caps_for(poot_target::Backend::SpirvVulkan);
        let caps_160 = poot_target::DeviceCaps {
            register_file: poot_target::Queried::Known(poot_target::RegisterFile {
                per_lane: 160,
                per_workgroup: 160 * 32,
            }),
            ..caps_256
        };
        let linear = |format| TiledShape {
            blocks: 1,
            m_per_block: 4,
            out_per_block: 8,
            k: 256,
            layout: WeightLayout::Nk,
            rows: TiledRows::Dense,
            narrowed: Some(FragmentDtype::F16),
            weight: StagedWeight::Packed(format),
            activation_stored: None,
        };
        let act_order = WeightFormat::Gptq {
            groups: GroupMap::Indexed {
                groups: std::num::NonZeroUsize::new(4).unwrap(),
            },
        };
        let depth = |format, caps: &poot_target::DeviceCaps| {
            RegisterTiling::tiling_of(linear(format), caps, Feasibility::Model)
                .map(RegisterTiling::depth)
        };
        assert_eq!(
            depth(act_order, &caps_256),
            Some(32),
            "the act-order GPTQ linear fits a 32-deep round on a 256-VGPR lane"
        );
        assert_eq!(
            depth(act_order, &caps_160),
            Some(16),
            "the act-order GPTQ linear falls back to one 16-deep fragment step on an 80-register held share"
        );
        assert_eq!(
            depth(WeightFormat::Q8_0, &caps_160),
            Some(32),
            "the Q8_0 linear still holds a whole 32-deep round on an 80-register held share"
        );
        assert_eq!(
            depth(WeightFormat::Q8_0, &caps_256),
            Some(64),
            "the Q8_0 linear holds its 64-deep round on a 256-VGPR lane"
        );
    }

    /// The selection costs a grouped contraction at the blocks its grouping can take, not over its ungrouped rows
    /// (POOT-1505): the Flash-Next expert projection at a 128-token prompt (IQ2_XS, `K` 2560, `N` 640, 1280 rows
    /// routed over 513 buckets) on gfx1151 narrows onto a 16-row fragment tile, the block its buckets fill, and the
    /// grouped plan runs that tiling at that block. Over 1280 dense rows the cheapest fragment tile is 128 rows tall,
    /// which no grouping of these buckets would plan. Mutation: cost the narrowed candidates over `TiledRows::Dense` in
    /// `RegisterTiling::select`; the selection reads a 128-row tile (observed: `selected FragmentTiled { waves_m: 4, waves_n: 2,
    /// .. rows: 2, cols: 4 }, run: 4, depth: 32 }`, left 128, right 16).
    #[test]
    fn a_grouped_contraction_is_selected_at_the_block_its_grouping_takes() {
        let caps = poot_target::DeviceCaps {
            matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::amd("gfx1151", 32)),
            register_file: poot_target::Queried::Known(
                poot_target::RegisterFile::amd("gfx1151", 32).expect("gfx1151's file"),
            ),
            compute_units: poot_target::Queried::Known(40),
            perf_calibration: poot_target::calibration::Calibrated::STRIX_HALO_HSA,
            ..poot_target::DeviceCaps::rocm_default()
        };
        let grouped = |block| TiledShape {
            blocks: 1,
            m_per_block: 1280,
            out_per_block: 640,
            k: 2560,
            layout: WeightLayout::Nk,
            rows: TiledRows::Grouped { groups: 513, block },
            narrowed: Some(FragmentDtype::F16),
            weight: StagedWeight::Packed(poot_quant::WeightFormat::Iq2_Xs),
            activation_stored: None,
        };
        let Some(Selection::Narrowed(tiling)) =
            RegisterTiling::select(grouped(16), None, &caps, Feasibility::Model)
        else {
            panic!("the expert projection stays exact");
        };
        let rows = tiling.output_tile().0;
        assert_eq!(rows, 16, "selected {:?}", tiling.schedule());
        assert!(
            tiling.runs_over(grouped(rows), &caps),
            "{:?}",
            tiling.schedule()
        );
        assert_eq!(
            RegisterTiling::tiling_of(grouped(rows), &caps, Feasibility::Model),
            Some(tiling)
        );
    }

    /// A check that holds every probe but counts them, and refuses the probes whose names contain `refused`.
    struct Counted {
        refused: Option<String>,
        asked: std::cell::Cell<usize>,
    }

    impl SpillCheck for Counted {
        fn holds(&self, probe: &poot_kernel_ir::Body) -> bool {
            self.asked.set(self.asked.get() + 1);
            self.refused
                .as_ref()
                .is_none_or(|refused| !probe.name.contains(refused.as_str()))
        }
    }

    /// The gfx1151 ROCm caps with the agent's register file.
    fn gfx1151() -> poot_target::DeviceCaps {
        poot_test_util::device_caps::default_caps_for(poot_target::Backend::AmdGcn(
            poot_target::AmdArch::gfx1151(),
        ))
    }

    /// The narrowed bf16 prefill projection of the bank (2048 rows of a 3072 x 1024 weight).
    fn narrowed_prefill() -> TiledShape {
        TiledShape {
            narrowed: Some(FragmentDtype::F16),
            weight: StagedWeight::Dense { bits: 16 },
            ..shape(2048, 1024, 3072)
        }
    }

    /// Under compile feedback the candidates are compiled in cost order and the first that holds is the tiling: a
    /// compiler that holds everything is asked once, and one that spills that tiling is asked again and gets the next
    /// candidate, which costs no less. Mutation: in `RegisterTiling::cheapest`, take the first candidate in the
    /// candidates' order instead of the cost order; the first compile is not the model's cheapest.
    #[test]
    fn a_compiled_selection_takes_the_cheapest_candidate_that_holds() {
        let caps = gfx1151();
        let shape = narrowed_prefill();
        let all = Counted {
            refused: None,
            asked: Default::default(),
        };
        let (first_cost, first) =
            RegisterTiling::cheapest(shape, &caps, Feasibility::Compiled(&all))
                .expect("a tiling holds");
        assert_eq!(all.asked.get(), 1, "the cheapest holds: one compile");
        let lane = RegisterTiling::prefiltered(shape, &caps, Feasibility::Compiled(&all));
        let least = lane
            .iter()
            .map(|&tiling| ContractionCost::tiled(tiling, shape, &caps))
            .fold(f64::INFINITY, f64::min);
        assert_eq!(
            first_cost, least,
            "the first compile is the cheapest candidate"
        );
        let name = probe_body(shape, first, &caps).unwrap().name;
        let spills_first = Counted {
            refused: Some(name),
            asked: Default::default(),
        };
        let (next_cost, next) =
            RegisterTiling::cheapest(shape, &caps, Feasibility::Compiled(&spills_first))
                .expect("another tiling holds");
        assert_ne!(next, first);
        assert!(next_cost >= first_cost);
        assert!(spills_first.asked.get() >= 2);
    }

    /// The compiler, not the held share, decides: the Flash-Next expert projection's one-wave 16 x 32 tile at a 64-deep
    /// round counts 208 registers on an sm_120 lane, over the held share (127), so the register model never weighs
    /// it, and under compile feedback it is a candidate. (The one-wave 16 x 16 tile POOT-1509 measured at 2.00 ms
    /// against the exact 2.35 ms, unspilled, counted 136 until POOT-1559's static-alignment reads shrank the decode's
    /// held reads; it counts 120 and the model weighs it.) Mutation: hold `Bound::Lane` to
    /// `RegisterBudget::loop_registers` in `RegisterTiling::runs_on`; the
    /// tile is no candidate.
    #[test]
    fn compile_feedback_weighs_a_tiling_the_held_share_refuses() {
        let caps = poot_target::DeviceCaps {
            matrix_units: poot_target::Queried::Known(poot_target::MatrixUnits::nvidia((12, 0))),
            register_file: poot_target::RegisterFile::nvidia(12)
                .map_or(poot_target::Queried::Unknown, poot_target::Queried::Known),
            ..poot_target::DeviceCaps::ptx_default()
        };
        let grouped = TiledShape {
            blocks: 1,
            m_per_block: 1280,
            out_per_block: 640,
            k: 2560,
            layout: WeightLayout::Nk,
            rows: TiledRows::Grouped {
                groups: 513,
                block: 16,
            },
            narrowed: Some(FragmentDtype::F16),
            weight: StagedWeight::Packed(poot_quant::WeightFormat::Iq2_Xs),
            activation_stored: None,
        };
        let layout = caps
            .matrix_units
            .known()
            .and_then(|units| Some(units.config(FragmentDtype::F16)?.layout))
            .unwrap();
        let tile = RegisterTiling {
            owners_m: TileSize(1),
            owners_n: TileSize(1),
            micro: MicroTile::Fragment(FragmentTile {
                dtype: FragmentDtype::F16,
                layout,
                rows: 1,
                cols: 2,
            }),
            run: RunLength::dividing(2560),
            depth: 64,
            pipeline: StagePipeline::Single,
        };
        assert!(!RegisterTiling::candidates(grouped, &caps).any(|t| t == tile));
        let all = Counted {
            refused: None,
            asked: Default::default(),
        };
        assert!(
            RegisterTiling::prefiltered(grouped, &caps, Feasibility::Compiled(&all))
                .contains(&tile),
            "the compiler is asked about the 64-deep 16 x 32 tile"
        );
    }

    /// The probe of a tiling is a body for each kind of contraction the planner tiles: a dense weight read as `[N, K]`
    /// or grouped by expert, and a packed weight over plain or grouped rows. Mutation: return an error for the
    /// grouped dense arm of `probe_body`; that row reads `Err`.
    #[test]
    fn every_tiled_contraction_has_a_probe() {
        let caps = gfx1151();
        let grouped = |shape: TiledShape| TiledShape {
            rows: TiledRows::Grouped {
                groups: 9,
                block: 16,
            },
            ..shape
        };
        let packed = TiledShape {
            weight: StagedWeight::Packed(poot_quant::WeightFormat::Q4_K),
            ..shape(512, 2560, 768)
        };
        for shape in [
            narrowed_prefill(),
            grouped(shape(512, 1024, 512)),
            packed,
            grouped(packed),
        ] {
            let tiling = RegisterTiling::tiling_of(shape, &caps, Feasibility::Model)
                .expect("the model tiles it");
            assert!(
                probe_body(shape, tiling, &caps).is_ok(),
                "{shape:?} under {:?}",
                tiling.schedule()
            );
        }
    }

    /// A tie between an exact schedule and the narrowed one stays exact: a narrowing rounds, so it must win.
    /// Mutation: let a later candidate replace the best on `<=` in `RegisterTiling::first_cheapest`; the narrowed
    /// tiling is chosen.
    #[test]
    fn a_tie_between_exact_and_narrowed_stays_exact() {
        let tiling =
            RegisterTiling::choose(shape(64, 64, 64), &poot_target::DeviceCaps::rocm_default());
        let ranked = [
            (2.0, Selection::Exact(tiling)),
            (1.0, Selection::Gemv),
            (1.0, Selection::Narrowed(tiling)),
        ];
        assert_eq!(
            RegisterTiling::first_cheapest(ranked.into_iter()),
            Some(Selection::Gemv)
        );
    }

    /// `FR-302`: `RegisterTiling::loop_registers` charges `0` held staging registers for `DirectAsyncCopy`
    /// operands under `StagePipeline::DoubleAsync` (`loop_registers == accumulator_registers` when both A and B
    /// copy directly, and drops only B's staging registers for hybrid F32 A + BF16 B).
    /// Mutation: charge `lane_runs * runs` for async operands; `async_tiling.loop_registers_over(both_direct)`
    /// jumps above `accumulator_registers()`.
    #[test]
    fn double_async_loop_registers_charges_zero_for_direct_async_operands() {
        let sm120 = poot_test_util::device_caps::ptx_sm120();
        let both_direct = TiledShape {
            blocks: 1,
            m_per_block: 512,
            out_per_block: 4096,
            k: 2560,
            layout: WeightLayout::Nk,
            rows: TiledRows::Dense,
            narrowed: Some(FragmentDtype::Bf16),
            weight: StagedWeight::of_dense(poot_target::BufferStorage::bf16_packed()),
            activation_stored: Some(FragmentDtype::Bf16),
        };
        let hybrid = TiledShape {
            activation_stored: None,
            ..both_direct
        };
        let async_tiling = RegisterTiling::choose(both_direct, &sm120);
        assert_eq!(async_tiling.pipeline(), StagePipeline::DoubleAsync);
        let single_tiling = RegisterTiling {
            pipeline: StagePipeline::Single,
            ..async_tiling
        };
        let async_both_regs = async_tiling.loop_registers_over(both_direct).unwrap();
        let single_both_regs = single_tiling.loop_registers_over(both_direct).unwrap();
        assert_eq!(
            async_both_regs,
            async_tiling.accumulator_registers(),
            "DirectAsyncCopy for both A and B must charge 0 staging registers"
        );
        assert!(
            async_both_regs < single_both_regs,
            "DoubleAsync ({async_both_regs}) must hold fewer registers than Single ({single_both_regs})"
        );
        let async_hybrid_regs = async_tiling.loop_registers_over(hybrid).unwrap();
        let single_hybrid_regs = single_tiling.loop_registers_over(hybrid).unwrap();
        assert!(
            async_hybrid_regs > async_tiling.accumulator_registers()
                && async_hybrid_regs < single_hybrid_regs,
            "hybrid F32 A + BF16 B ({async_hybrid_regs}) must charge A staging regs and 0 B staging regs \
             (accumulators={}, single={single_hybrid_regs})",
            async_tiling.accumulator_registers()
        );
    }

    /// Regression (POOT-150b B2): a stored 16-bit activation whose dtype disagrees with `narrowed`
    /// (`BF16` activation under `Narrow(F16)`) is NOT eligible for `activation_direct_async()`, does NOT
    /// select a zero-`cp.async` `DoubleAsync` body when the weight is also non-direct, and `probe_body`
    /// emits a `Ty::BF16` activation buffer matching the real contraction rather than fabricating `Ty::F16`.
    ///
    /// Mutation: weaken `activation_direct_async()` to `self.narrowed.is_some() && self.activation_bits() == 16`
    /// or synthesize `activation_stored = shape.narrowed` in `probe_body`.
    #[test]
    fn mismatched_16bit_activation_refuses_direct_async_and_probes_stored_dtype() {
        use poot_kernel_ir::{Statement, Ty};
        let sm120 = poot_test_util::device_caps::ptx_sm120();
        let mismatched = TiledShape {
            blocks: 1,
            m_per_block: 512,
            out_per_block: 4096,
            k: 2560,
            layout: WeightLayout::Nk,
            rows: TiledRows::Dense,
            narrowed: Some(FragmentDtype::F16),
            weight: StagedWeight::of_dense(poot_target::BufferStorage::bf16_packed()),
            activation_stored: Some(FragmentDtype::Bf16),
        };
        assert!(
            !mismatched.activation_direct_async(),
            "BF16 stored activation under Narrow(F16) must not qualify for direct async copy"
        );
        assert!(
            !mismatched.weight_direct_async(),
            "Bf16Packed weight under Narrow(F16) must not qualify for direct async copy"
        );
        assert!(
            RegisterTiling::candidates(mismatched, &sm120)
                .all(|t| t.pipeline() == StagePipeline::Single),
            "mismatched 16-bit activation + Bf16Packed weight under Narrow(F16) must admit zero DoubleAsync candidates"
        );
        let chosen = RegisterTiling::choose(mismatched, &sm120);
        assert_eq!(chosen.pipeline(), StagePipeline::Single);

        let probed = probe_body(mismatched, chosen, &sm120).expect("probe mismatched body");
        assert_eq!(
            probed.locals[1].ty,
            crate::helpers::slice_dtype(Ty::BF16, false),
            "probe_body must probe exact stored BF16 activation, not fabricate F16"
        );
        let probe_has_async = probed.blocks.iter().any(|b| {
            b.statements
                .iter()
                .any(|s| matches!(s, Statement::AsyncCopyGlobalToLds { .. }))
        });
        assert!(
            !probe_has_async,
            "mismatched probe body must not emit AsyncCopyGlobalToLds"
        );

        // Contrast: matching F16 activation + Bf16Packed weight under Narrow(F16) runs hybrid DoubleAsync.
        let matching = TiledShape {
            activation_stored: Some(FragmentDtype::F16),
            ..mismatched
        };
        assert!(matching.activation_direct_async());
        assert!(!matching.weight_direct_async());
        let hybrid = RegisterTiling::choose(matching, &sm120);
        assert_eq!(hybrid.pipeline(), StagePipeline::DoubleAsync);
        let hybrid_probed = probe_body(matching, hybrid, &sm120).expect("probe hybrid body");
        assert_eq!(
            hybrid_probed.locals[1].ty,
            crate::helpers::slice_dtype(Ty::F16, false)
        );
        assert!(
            hybrid_probed.blocks.iter().any(|b| {
                b.statements
                    .iter()
                    .any(|s| matches!(s, Statement::AsyncCopyGlobalToLds { .. }))
            }),
            "hybrid Narrow(F16) + F16 activation + Bf16Packed weight probe must emit AsyncCopyGlobalToLds"
        );
    }

    /// SC-002 (POOT-1784 / POOT-1785): `RegisterTiling::sibling_tiling` and `ContractionCost::tiled_for_tiles`
    /// score per-CU LDS co-residency and `fill_workgroups_per_unit` CU wave-fill across ragged `ns`:
    /// - `Q8_0` `M=1024, K=8192, ns=[256, 4]` on Strix Halo ROCm selects a `<= 32,768` B LDS schedule with
    ///   `>= 80` workgroups (`>= 2` WGs/CU on `40` CUs: `64x64`, `18,432` B LDS, `80` WGs) instead of the
    ///   `40`-WG 1-WG/CU `128x64` schedule.
    /// - `Bf16` `M=1024, K=2048, ns=[512, 128]` and `ns=[8192, 2048]` on Strix Halo ROCm select `<= 32,768` B
    ///   LDS schedules (`27,648` B, `>= 2` WGs/CU) instead of the `36,864` B 1-WG/CU `128x128` schedule,
    ///   breaking equal-cost ties in favor of fewer re-reads of the larger operand (`64x128` vs `128x64`).
    /// - `Q8_0` GDN `M=1024, K=2048, ns=[8192, 4096, 32, 32]` keeps `128x128` `d=32` (`20,480` B LDS, `784` WGs).
    /// - Explicit `lds_bytes_per_compute_unit` bounds per-CU residency when `Known`.
    ///
    /// Mutation: revert `ContractionCost::tiled_for_tiles` to ignore per-CU LDS co-residency and
    /// `fill_workgroups_per_unit`; `Q8_0 [256, 4]` reverts to `40` WGs and `Bf16 [512, 128]` reverts to
    /// `36,864` B LDS (`> 32,768` B), failing this test.
    #[test]
    fn sibling_tiling_scores_lds_co_residency_and_wave_fill_on_strix_halo() {
        use poot_quant::WeightFormat;
        use poot_target::{AmdArch, Backend, Queried};

        let rocm_caps =
            poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));
        let vk_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
        let cu = rocm_caps.compute_units.known().expect("40 CUs") as usize;
        assert_eq!(cu, 40);
        let fill_wgs = rocm_caps.gemm_launch().fill_workgroups_per_unit as usize;
        assert_eq!(fill_wgs, 2);
        let half_lds = (rocm_caps.lds_bytes as usize) / fill_wgs;
        assert_eq!(half_lds, 32_768);

        let tiles_of = |t: RegisterTiling, m: usize, ns: &[usize]| -> usize {
            let (em, en) = t.output_tile();
            m.div_ceil(em) * ns.iter().map(|&n| n.div_ceil(en)).sum::<usize>()
        };

        // 1. Q8_0 M=1024, K=8192, ns=[256, 4] (both F16 and F32 activation storage).
        for act_stored in [Some(FragmentDtype::F16), None] {
            let sh = TiledShape {
                blocks: 1,
                m_per_block: 1024,
                out_per_block: 260,
                k: 8192,
                layout: WeightLayout::Nk,
                rows: TiledRows::Dense,
                narrowed: Some(FragmentDtype::F16),
                weight: StagedWeight::Packed(WeightFormat::Q8_0),
                activation_stored: act_stored,
            };
            let t = RegisterTiling::sibling_tiling(sh, &[256, 4], &rocm_caps, Feasibility::Model)
                .expect("rocm q8_0 [256, 4] tiling");
            let lds = tiled::lds_bytes(t.launch_shape(rocm_caps.lds_bytes as usize));
            let tiles = tiles_of(t, 1024, &[256, 4]);
            assert!(
                lds <= half_lds,
                "Q8_0 [256, 4] act={act_stored:?} must fit 2 WGs/CU LDS (<= {half_lds}), got {lds} ({t:?})"
            );
            assert!(
                tiles >= fill_wgs * cu,
                "Q8_0 [256, 4] act={act_stored:?} must launch >= {} WGs (>= 2 WGs/CU), got {tiles} ({t:?})",
                fill_wgs * cu
            );
            assert_eq!(t.output_tile(), (64, 64), "act={act_stored:?}: {t:?}");
            assert_eq!(t.workgroup_lanes(), 128, "act={act_stored:?}: {t:?}");

            // Vulkan still picks a valid FragmentTiled schedule without starving 4-wave >32 KiB WGs.
            let vt = RegisterTiling::sibling_tiling(sh, &[256, 4], &vk_caps, Feasibility::Model)
                .expect("vulkan q8_0 [256, 4] tiling");
            let v_lds = tiled::lds_bytes(vt.launch_shape(vk_caps.lds_bytes as usize));
            let v_wgs_per_cu = (vk_caps.lds_bytes as usize / v_lds).max(1);
            assert!(
                v_wgs_per_cu * vt.workgroup_lanes()
                    >= vk_caps.gemm_launch().saturating_lanes as usize,
                "Vulkan Q8_0 [256, 4] must not starve resident lanes per CU: {vt:?} lds={v_lds}"
            );
        }

        // 2. Bf16 M=1024, K=2048, ns=[512, 128] (A footprint > B footprint -> 64x128, 27,648 B, 80 WGs).
        {
            let sh = TiledShape {
                blocks: 1,
                m_per_block: 1024,
                out_per_block: 640,
                k: 2048,
                layout: WeightLayout::Nk,
                rows: TiledRows::Dense,
                narrowed: Some(FragmentDtype::F16),
                weight: StagedWeight::DenseStored(FragmentDtype::Bf16),
                activation_stored: Some(FragmentDtype::F16),
            };
            let t = RegisterTiling::sibling_tiling(sh, &[512, 128], &rocm_caps, Feasibility::Model)
                .expect("rocm bf16 [512, 128] tiling");
            let lds = tiled::lds_bytes(t.launch_shape(rocm_caps.lds_bytes as usize));
            let tiles = tiles_of(t, 1024, &[512, 128]);
            assert!(
                lds <= half_lds,
                "Bf16 [512, 128] must use <= {half_lds} B LDS for 2-WG/CU residency, got {lds} ({t:?})"
            );
            assert!(
                tiles >= fill_wgs * cu,
                "Bf16 [512, 128] must launch >= {} WGs, got {tiles} ({t:?})",
                fill_wgs * cu
            );
            assert_eq!(t.output_tile(), (64, 128), "{t:?}");
        }

        // 3. Bf16 M=1024, K=2048, ns=[8192, 2048] steps 128x128 from d=64 (36,864 B, 1 WG/CU) to d=32
        //    (20,480 B <= 32,768 B, 3 WGs/CU), while M=512, ns=[1024, 256] (40 WGs at 128x128, B > A) picks
        //    128x64 (80 WGs, 27,648 B) over 64x128.
        {
            let sh = TiledShape {
                blocks: 1,
                m_per_block: 1024,
                out_per_block: 10240,
                k: 2048,
                layout: WeightLayout::Nk,
                rows: TiledRows::Dense,
                narrowed: Some(FragmentDtype::F16),
                weight: StagedWeight::DenseStored(FragmentDtype::Bf16),
                activation_stored: Some(FragmentDtype::F16),
            };
            let t =
                RegisterTiling::sibling_tiling(sh, &[8192, 2048], &rocm_caps, Feasibility::Model)
                    .expect("rocm bf16 [8192, 2048] tiling");
            let lds = tiled::lds_bytes(t.launch_shape(rocm_caps.lds_bytes as usize));
            assert!(
                lds <= half_lds,
                "Bf16 [8192, 2048] must use <= {half_lds} B LDS for 2-WG/CU residency, got {lds} ({t:?})"
            );
            assert_eq!(t.output_tile(), (128, 128), "{t:?}");
            assert_eq!(t.depth(), 32, "{t:?}");

            let sh_tie = TiledShape {
                m_per_block: 512,
                out_per_block: 1280,
                ..sh
            };
            let t_tie = RegisterTiling::sibling_tiling(
                sh_tie,
                &[1024, 256],
                &rocm_caps,
                Feasibility::Model,
            )
            .expect("rocm bf16 [1024, 256] tiling");
            let tie_lds = tiled::lds_bytes(t_tie.launch_shape(rocm_caps.lds_bytes as usize));
            assert!(tie_lds <= half_lds, "tie LDS={tie_lds}");
            assert_eq!(t_tie.output_tile(), (128, 64), "{t_tie:?}");
        }

        // 4. Q8_0 GDN M=1024, K=2048, ns=[8192, 4096, 32, 32] stays on 128x128 d=32 (20,480 B LDS).
        {
            let sh = TiledShape {
                blocks: 1,
                m_per_block: 1024,
                out_per_block: 8192 + 4096 + 64,
                k: 2048,
                layout: WeightLayout::Nk,
                rows: TiledRows::Dense,
                narrowed: Some(FragmentDtype::F16),
                weight: StagedWeight::Packed(WeightFormat::Q8_0),
                activation_stored: Some(FragmentDtype::F16),
            };
            let t = RegisterTiling::sibling_tiling(
                sh,
                &[8192, 4096, 32, 32],
                &rocm_caps,
                Feasibility::Model,
            )
            .expect("rocm gdn tiling");
            let lds = tiled::lds_bytes(t.launch_shape(rocm_caps.lds_bytes as usize));
            assert!(lds <= half_lds, "GDN LDS={lds} must stay <= {half_lds}");
            assert_eq!(t.output_tile(), (128, 128), "{t:?}");
        }

        // 5. Explicit `lds_bytes_per_compute_unit`: when per-CU LDS is roomy (128 KiB), 36,864 B fits
        //    3 WGs/CU so 4x2x2x4 (128x128) is no longer LDS-penalized on large tile counts.
        {
            let roomy_cu_caps = poot_target::DeviceCaps {
                lds_bytes_per_compute_unit: Queried::Known(131_072),
                ..rocm_caps
            };
            let sh = TiledShape {
                blocks: 1,
                m_per_block: 1024,
                out_per_block: 10240,
                k: 2048,
                layout: WeightLayout::Nk,
                rows: TiledRows::Dense,
                narrowed: Some(FragmentDtype::F16),
                weight: StagedWeight::DenseStored(FragmentDtype::Bf16),
                activation_stored: Some(FragmentDtype::F16),
            };
            let t = RegisterTiling::sibling_tiling(
                sh,
                &[8192, 2048],
                &roomy_cu_caps,
                Feasibility::Model,
            )
            .expect("roomy per-CU LDS tiling");
            assert_eq!(
                t.output_tile(),
                (128, 128),
                "with 128 KiB per-CU LDS, 36,864 B fits 3 WGs/CU so 128x128 d=64 wins: {t:?}"
            );
            assert_eq!(t.depth(), 64, "{t:?}");
        }
    }
}
