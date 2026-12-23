//! Launch shape, staged-tile geometry, and LDS layout sizing for [`super::tiled_body`].

use poot_graph_ir::OperandPrecision;
use poot_kernel_ir::{AsyncCopyCache, Ty, WorkgroupLocalDecl};

use super::super::{RegisterTiling, Schedule};
use crate::KernelGenError;
use crate::helpers::WeightLayout;
use crate::microtile::{MicroTile, StagePipeline, StagedMajor};

/// The workgroup an owner grid of `owners` makes out of `micro` tiles, staging `depth` values of `K` per round: what
/// decides the output tile, the staged tiles and how they are staged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct LaunchShape {
    /// Owners along the output rows and columns (lanes for a scalar tile, waves for a fragment one).
    pub(in super::super) owners: (usize, usize),
    pub(in super::super) micro: MicroTile,
    /// The `K` values one barrier round stages: a whole number of `micro`'s steps.
    pub(in super::super) depth: usize,
    /// Whether `Opaque` fragment drain scratch aliases the dead operand tiles via one packed `Ty::U32` pool
    /// (enabled for every `FragmentLayout::Opaque` contraction tile).
    pub(in super::super) alias_scratch: bool,
    /// Shared-memory staging pipeline depth (`Single` 1x LDS or `DoubleAsync` 2-stage ring).
    pub(in super::super) pipeline: StagePipeline,
}

/// Widest `AsyncCopyGlobalToLds` transfer `(bytes, cache)` (`16/BypassL1`, `8/CacheAll`, or `4/CacheAll`)
/// for cooperatively copying an `edge x depth` tile of 2-byte elements from rows of stride `k` across
/// `lane_count` lanes. Returns `None` when `k` or the tile work cannot be divided cleanly at >= 4-byte alignment.
pub(in super::super) const fn async_copy_width(
    k: usize,
    edge: usize,
    depth: usize,
    lane_count: usize,
) -> Option<(u8, AsyncCopyCache)> {
    if lane_count == 0 {
        return None;
    }
    if k.is_multiple_of(8)
        && depth.is_multiple_of(8)
        && (edge * (depth / 8)).is_multiple_of(lane_count)
    {
        Some((16, AsyncCopyCache::BypassL1))
    } else if k.is_multiple_of(4)
        && depth.is_multiple_of(4)
        && (edge * (depth / 4)).is_multiple_of(lane_count)
    {
        Some((8, AsyncCopyCache::CacheAll))
    } else if k.is_multiple_of(2)
        && depth.is_multiple_of(2)
        && (edge * (depth / 2)).is_multiple_of(lane_count)
    {
        Some((4, AsyncCopyCache::CacheAll))
    } else {
        None
    }
}

impl LaunchShape {
    pub(in super::super) const fn lane_count(self) -> usize {
        self.owners.0 * self.owners.1 * self.micro.owner_lanes()
    }

    /// The `(activation, weight)` staged tiles: the output tile rows and columns, and the stride, major and
    /// element count of each. Both are staged in the micro-tile's major, whatever the weight's global order.
    pub(in super::super) const fn tiles(self) -> [StagedTile; 2] {
        let (tile_rows, tile_cols) = self.micro.output_tile(self.owners.0, self.owners.1);
        [
            StagedTile::of(self, tile_rows),
            StagedTile::of(self, tile_cols),
        ]
    }
}

/// One operand's staged tile: `edge` output rows (activation) or columns (weight) by the round's depth.
#[derive(Clone, Copy)]
pub(in super::super) struct StagedTile {
    pub(in super::super) major: StagedMajor,
    pub(in super::super) stride: usize,
    /// Elements of one part's array.
    pub(in super::super) len: usize,
}

impl StagedTile {
    const fn of(shape: LaunchShape, edge: usize) -> Self {
        let major = shape.micro.staged_major();
        let stride = shape.micro.staged_stride(major, edge, shape.depth);
        let rows = match major {
            StagedMajor::K => shape.depth,
            StagedMajor::X => edge,
        };
        Self {
            major,
            stride,
            len: rows * stride,
        }
    }
}

/// Whether `Opaque` fragment drain scratch aliases dead operand tiles in `SHARED_POOL_ARRAY`:
/// always enabled for `FragmentLayout::Opaque` contractions (`a_tile.len` and `b_tile.len` are always even for
/// `MicroTile::Fragment`, and 1-fragment-per-wave draining needs at most `owners * 256` `u32` words).
pub(in super::super) const fn aliases_scratch(
    _owners: (usize, usize),
    micro: MicroTile,
    _device_lds_bytes: usize,
) -> bool {
    micro.needs_spill()
}

/// The workgroup-local bytes one workgroup of `shape` needs:
/// - when `shape.pipeline == StagePipeline::DoubleAsync`, a 2-stage packed `Ty::U32` shared pool holding
///   `2 * (a.len + b.len)` elements (aliased with optional `Opaque` 1-fragment-per-wave drain scratch after the
///   `K`-loop exits);
/// - when `shape.alias_scratch` is set, the 1-fragment-per-wave drain scratch aliases over the dead operand
///   tiles (`max(staged, drain_scratch)`);
/// - otherwise the two operand tiles and optional `Opaque` drain scratch sit side by side.
pub(in super::super) const fn lds_bytes(shape: LaunchShape) -> usize {
    combined_lds_bytes(shape, 1)
}

/// Workgroup-local bytes for a co-located `Combined` tiled contraction staging `1` activation tile `A` and
/// `siblings` equal-`N` weight tiles `B_0..B_{siblings-1}` simultaneously.
pub(in super::super) const fn combined_lds_bytes(shape: LaunchShape, siblings: usize) -> usize {
    let [a, b] = shape.tiles();
    let stages = match shape.pipeline {
        StagePipeline::Single => 1,
        StagePipeline::DoubleAsync => 2,
    };
    let staged = (a.len + siblings * b.len) * shape.micro.staged_elem_bytes() * stages;
    let scratch = shape
        .micro
        .drain_scratch_words(shape.owners.0 * shape.owners.1)
        * std::mem::size_of::<f32>();
    if shape.alias_scratch || matches!(shape.pipeline, StagePipeline::DoubleAsync) {
        if staged > scratch { staged } else { scratch }
    } else {
        staged + scratch
    }
}

/// The `K` values one staged run slot covers: `run`, raised to `2` when the packed `Ty::U32` shared pool
/// is used and `run == 1` (odd `K`) so one lane owns both halves of every packed word.
const fn staged_run_len(shape: LaunchShape, run: usize) -> usize {
    if (shape.alias_scratch || matches!(shape.pipeline, StagePipeline::DoubleAsync)) && run == 1 {
        2
    } else {
        run
    }
}

/// Whether a workgroup of `shape` stages both tiles in whole slots: every lane stages the same number of runs of
/// the activation tile and of an `[N, K]` weight tile (runs of `stage_run` values), or of [`ColumnBlock`]s of a
/// `[K, N]` one whose blocks are `out_per_block` wide.
pub(in super::super) const fn stages_evenly(
    shape: LaunchShape,
    run: usize,
    layout: WeightLayout,
    out_per_block: usize,
) -> bool {
    let (tile_rows, tile_cols) = shape.micro.output_tile(shape.owners.0, shape.owners.1);
    let depth = shape.depth;
    let lane_count = shape.lane_count();
    let stage_run = staged_run_len(shape, run);
    let weight_slots = match layout {
        WeightLayout::Nk => tile_cols * (depth / stage_run),
        WeightLayout::Kn => {
            let block = ColumnBlock::of(shape, out_per_block);
            (tile_cols / block.cols) * (depth / block.deep)
        }
    };
    depth.is_multiple_of(stage_run)
        && (tile_rows * (depth / stage_run)).is_multiple_of(lane_count)
        && weight_slots.is_multiple_of(lane_count)
}

/// How one slot of a `[K, N]` weight tile is staged: `cols` adjacent columns (one vector read of a `K` row; adjacent
/// lanes adjacent in `N`, the weight's coalesced direction) by `deep` consecutive `K` values (one vector write of
/// a column's `X`-major row). A fragment tile transposes the weight as it stages it, so a fragment lane loads its
/// column's 16 depth values in two reads; four columns when the block's `out_per_block` columns are a multiple of
/// four (an edge block is then wholly in range or wholly past it), else one. A scalar tile stages `K`-major, one
/// value per slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct ColumnBlock {
    pub(super) cols: usize,
    pub(super) deep: usize,
}

impl ColumnBlock {
    /// The vector width of a `[K, N]` block read and of an `X`-major column write: four 4-byte values, one
    /// 16-byte read, and four 2-byte staged values, one 8-byte write.
    const VECTOR: usize = 4;

    pub(in super::super) const fn of(shape: LaunchShape, out_per_block: usize) -> Self {
        match shape.micro.staged_major() {
            StagedMajor::K => Self { cols: 1, deep: 1 },
            StagedMajor::X => Self {
                cols: if out_per_block.is_multiple_of(Self::VECTOR) {
                    Self::VECTOR
                } else {
                    1
                },
                deep: Self::VECTOR,
            },
        }
    }
}

/// The extents a tiled body's request fixes when it is generated: the contraction depth `K`, the outputs per
/// block (the first two words of its metadata, [`super::META_K`], [`super::META_OUT_PER_BLOCK`]), and the
/// Split-K slice count (`1` when unsplit, or `metadata[5]` when `>= 2`). The body still reads all of them from
/// the metadata; these decide only what it emits (whole rounds, the `[K, N]` block width, Split-K loop bounds
/// and partial-buffer indexing), and the request that carries them is the kernel's key.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TiledExtents {
    pub(crate) k: usize,
    pub(crate) out_per_block: usize,
    pub(crate) split_k: usize,
}

impl TiledExtents {
    /// The extents an unsplit tiled request's metadata names (`split_k = 1`, e.g. grouped indexed contractions
    /// whose `metadata[5]` is the expert count).
    pub(crate) fn of_meta(generator: &'static str, meta: &[u32]) -> Result<Self, KernelGenError> {
        match meta {
            [k, out_per_block, ..] => Ok(Self {
                k: *k as usize,
                out_per_block: *out_per_block as usize,
                split_k: 1,
            }),
            _ => Err(KernelGenError::Unsupported {
                request: generator,
                reason: "the tiled metadata starts with K and the outputs per block",
            }),
        }
    }

    /// The extents a non-grouped tiled request's metadata names, reading `split_k` from `metadata[5]` when
    /// present (`[K, out_per_block, m_per_block, x_groups, tile_offset, split_k]`).
    pub(crate) fn of_meta_split_k(
        generator: &'static str,
        meta: &[u32],
    ) -> Result<Self, KernelGenError> {
        let mut extents = Self::of_meta(generator, meta)?;
        if let Some(&split_k) = meta.get(super::META_SPLIT_K) {
            if split_k == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator,
                    what: "split_k".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            extents.split_k = split_k as usize;
        }
        Ok(extents)
    }
}

/// A tiled schedule's launch shape, checked once before emission ([`stages_evenly`]).
#[derive(Clone, Copy)]
pub(crate) struct TiledLaunch {
    pub(in super::super) shape: LaunchShape,
    pub(in super::super) run: usize,
    pub(super) layout: WeightLayout,
    /// How a `[K, N]` weight tile is staged per slot.
    pub(super) columns: ColumnBlock,
    /// Whether `K` is a whole number of rounds: then no run, element or round of the loop reaches past `K` but the
    /// one past the last that the pipeline issues and never uses, and the body emits no tail mask or clamp.
    pub(in super::super) whole_rounds: bool,
    /// Power-of-two element alignment guaranteed to divide `K` (capped at 8).
    pub(super) k_align: usize,
    /// Power-of-two element alignment guaranteed to divide `out_per_block` (capped at 8).
    pub(super) out_align: usize,
    /// Number of K-reduction slices (`1` when unsplit; `>= 2` writes FP32 partials to `[split_k, rows, N]`).
    pub(super) split_k: usize,
    /// Exact contraction depth `K` from request metadata (used to select widest `AsyncCopyGlobalToLds` width).
    pub(super) extents_k: usize,
}

impl TiledLaunch {
    /// The launch of a tiled `schedule` over a weight stored in `layout` whose operands are read at `precision`,
    /// for a request of `extents`. A fragment schedule multiplies operands narrowed to its dtype, so the precision
    /// must say that dtype.
    pub(crate) fn of(
        schedule: Schedule,
        layout: WeightLayout,
        precision: OperandPrecision,
        extents: TiledExtents,
        lds_bytes: u32,
    ) -> Result<Self, KernelGenError> {
        const GENERATOR: &str = "contraction_register_tiled";
        if extents.k == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: "k".to_string(),
                value: 0,
                min: 1,
            });
        }
        let Some(tiling) = RegisterTiling::of(schedule) else {
            return Err(KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "an M > 1 contraction runs a tiled schedule",
            });
        };
        let (shape, run) = (tiling.launch_shape(lds_bytes as usize), tiling.run());
        if let MicroTile::Fragment(tile) = shape.micro
            && precision.fragment_dtype() != Some(tile.dtype)
        {
            return Err(KernelGenError::Unsupported {
                request: GENERATOR,
                reason: "a fragment schedule needs operands narrowed to its dtype",
            });
        }
        let run = run.get() as usize;
        if !stages_evenly(shape, run, layout, extents.out_per_block) {
            let (tile_rows, tile_cols) = shape.micro.output_tile(shape.owners.0, shape.owners.1);
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: format!("staged slots of a {tile_rows}x{tile_cols} tile in runs of {run}"),
                value: (tile_rows + tile_cols) * shape.depth,
                divisor: shape.lane_count(),
            });
        }
        let kt_count = extents.k.div_ceil(shape.depth);
        if extents.split_k > 1 && extents.split_k > kt_count {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "split_k slices over K rounds".to_string(),
                value: extents.split_k,
                bound: kt_count,
            });
        }
        let align_of = |extent: usize| {
            if extent == 0 {
                1
            } else {
                1usize << extent.trailing_zeros().min(3)
            }
        };
        Ok(Self {
            shape,
            run,
            layout,
            columns: ColumnBlock::of(shape, extents.out_per_block),
            whole_rounds: extents.k > 0 && extents.k.is_multiple_of(shape.depth),
            k_align: align_of(extents.k),
            out_align: align_of(extents.out_per_block),
            split_k: extents.split_k,
            extents_k: extents.k,
        })
    }

    /// The consecutive `K` values a lane stages at a time for dense/indexed weight loads (used by callers to
    /// compute `word_align`: widens to 8 when `[N, K]` `B` will be staged in 8-element runs so 16-bit packed
    /// weights get 16-byte `v4.u32` loads).
    pub(crate) fn run(self) -> usize {
        let (_, edge_n) = self
            .shape
            .micro
            .output_tile(self.shape.owners.0, self.shape.owners.1);
        if self.layout == WeightLayout::Nk && self.can_widen_run_to_8(edge_n) {
            8
        } else {
            self.run
        }
    }

    /// Whether an operand tile of `edge` rows can coalesce its `run == 4` staging slots into 8-element
    /// (16-byte for 16-bit elements) runs: requires packed `Ty::U32` LDS, whole `K` rounds, `depth` divisible
    /// by 8, and an even slot division across all lanes.
    pub(super) const fn can_widen_run_to_8(self, edge: usize) -> bool {
        self.packed_lds()
            && self.whole_rounds
            && self.run == 4
            && self.shape.depth.is_multiple_of(8)
            && (edge * (self.shape.depth / 8)).is_multiple_of(self.shape.lane_count())
    }

    /// Consecutive `K` values covered by one staged activation (`A`) run slot; widens to 8 when the
    /// activation is stored in a 16-bit dtype (`activation_stored_16bit == true`) so both global loads and
    /// packed LDS stores coalesce to 16-byte transfers.
    pub(in super::super) const fn a_stage_run(self, activation_stored_16bit: bool) -> usize {
        let (edge_m, _) = self
            .shape
            .micro
            .output_tile(self.shape.owners.0, self.shape.owners.1);
        if activation_stored_16bit && self.can_widen_run_to_8(edge_m) {
            8
        } else {
            self.stage_run()
        }
    }

    /// Consecutive `K` values covered by one staged `[N, K]` weight (`B`) run slot; widens to 8 for 16-bit
    /// stored weights (`Bf16Packed`/`F16Packed`, `weight_stored_16bit == true`) so both global loads and packed
    /// LDS stores coalesce to 16-byte (`v4.u32` / `b128`) transfers.
    pub(in super::super) const fn b_stage_run(self, weight_stored_16bit: bool) -> usize {
        let (_, edge_n) = self
            .shape
            .micro
            .output_tile(self.shape.owners.0, self.shape.owners.1);
        if weight_stored_16bit
            && matches!(self.layout, WeightLayout::Nk)
            && self.can_widen_run_to_8(edge_n)
        {
            8
        } else {
            self.stage_run()
        }
    }

    /// Whether `K` is a whole number of rounds (no tail masking needed).
    pub(crate) const fn whole_rounds(self) -> bool {
        self.whole_rounds
    }

    /// The micro-tile of this launch.
    pub(crate) const fn micro(self) -> MicroTile {
        self.shape.micro
    }

    /// Whether this launch uses the 2-stage async shared-memory ring (`StagePipeline::DoubleAsync`).
    pub(crate) const fn is_double_async(self) -> bool {
        matches!(self.shape.pipeline, StagePipeline::DoubleAsync)
    }

    /// Async copy `(bytes, cache)` for the weight (`B`) tile under `StagePipeline::DoubleAsync`, or `None` when
    /// `self` is single-stage or the weight tile geometry cannot divide into >= 4-byte async copies.
    pub(crate) fn b_async_width(self) -> Option<(u8, AsyncCopyCache)> {
        if !self.is_double_async() {
            return None;
        }
        let (_, edge_n) = self
            .shape
            .micro
            .output_tile(self.shape.owners.0, self.shape.owners.1);
        async_copy_width(
            self.extents_k,
            edge_n,
            self.shape.depth,
            self.shape.lane_count(),
        )
    }

    /// Whether operands live in the single packed `Ty::U32` `SHARED_POOL_ARRAY` (either `alias_scratch` or
    /// `StagePipeline::DoubleAsync`).
    pub(in super::super) const fn uses_shared_pool(self) -> bool {
        self.shape.alias_scratch || self.is_double_async()
    }

    /// Whether `Opaque` accumulator scratch aliases `SHARED_POOL_ARRAY` and needs a pre-drain barrier.
    pub(in super::super) const fn alias_pool(self) -> bool {
        self.shape.alias_scratch || (self.is_double_async() && self.shape.micro.needs_spill())
    }

    /// Whether staged fragment operand tiles pack two 16-bit elements per `Ty::U32` LDS word (`st.shared.u32`
    /// instead of 16-bit `st.shared.b16`), either in the aliased pool or in dedicated `[A, B]` `Ty::U32` arrays.
    pub(crate) const fn packed_lds(self) -> bool {
        self.uses_shared_pool()
            || (matches!(self.shape.micro, MicroTile::Fragment(_)) && self.run.is_multiple_of(2))
    }

    /// Consecutive `K` values covered by one staged run slot (always even under `packed_lds`).
    pub(super) const fn stage_run(self) -> usize {
        staged_run_len(self.shape, self.run)
    }
}

/// The LDS arrays:
/// - when `shape.alias_scratch` or `StagePipeline::DoubleAsync`, one `Ty::U32` word pool of
///   `max(stages * (a_tile.len + b_tile.len) / 2, drain_scratch_words)` words;
/// - else when `packed_lds`, `[activation, weight]` of `Ty::U32` (`len / 2` words each) plus optional `Ty::F32` scratch;
/// - else `[activation, weight]` of `staged_ty` followed by an `f32` scratch array when `spills` (`Opaque` fragment).
pub(in super::super) fn workgroup_locals(
    shape: LaunchShape,
    packed_lds: bool,
    spills: bool,
) -> Vec<WorkgroupLocalDecl> {
    combined_workgroup_locals(shape, 1, packed_lds, spills)
}

/// LDS array declarations for `1` staged activation tile `A` and `siblings` staged weight tiles `B_0..B_{siblings-1}`.
pub(in super::super) fn combined_workgroup_locals(
    shape: LaunchShape,
    siblings: usize,
    packed_lds: bool,
    spills: bool,
) -> Vec<WorkgroupLocalDecl> {
    let micro = shape.micro;
    let [a_tile, b_tile] = shape.tiles();
    if shape.alias_scratch || matches!(shape.pipeline, StagePipeline::DoubleAsync) {
        debug_assert_eq!(a_tile.len % 2, 0, "fragment tile length is even");
        debug_assert_eq!(b_tile.len % 2, 0, "fragment tile length is even");
        let stages = match shape.pipeline {
            StagePipeline::Single => 1,
            StagePipeline::DoubleAsync => 2,
        };
        let staged_words = stages * (a_tile.len + siblings * b_tile.len) / 2;
        let scratch_words = micro.drain_scratch_words(shape.owners.0 * shape.owners.1);
        return vec![WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: staged_words.max(scratch_words) as u32,
        }];
    }
    let mut locals: Vec<WorkgroupLocalDecl> = if packed_lds {
        debug_assert_eq!(a_tile.len % 2, 0, "fragment tile length is even");
        debug_assert_eq!(b_tile.len % 2, 0, "fragment tile length is even");
        std::iter::once(a_tile.len / 2)
            .chain(std::iter::repeat_n(b_tile.len / 2, siblings))
            .map(|len| WorkgroupLocalDecl {
                elem_ty: Ty::U32,
                len: len as u32,
            })
            .collect()
    } else {
        std::iter::once(a_tile.len)
            .chain(std::iter::repeat_n(b_tile.len, siblings))
            .map(|len| WorkgroupLocalDecl {
                elem_ty: micro.staged_ty(),
                len: len as u32,
            })
            .collect()
    };
    if spills {
        locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: micro.drain_scratch_words(shape.owners.0 * shape.owners.1) as u32,
        });
    }
    locals
}
