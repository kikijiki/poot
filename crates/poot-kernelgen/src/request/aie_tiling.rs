//! Semantic tiling descriptions for cutting non-contraction AIE equations (elementwise, cast, reduce, fused
//! row/norm, broadcast, slice, transpose, concat, gather, and dynamic slice update) over compute tiles and
//! runs per tile (POOT-1730, POOT-1724).
//!
//! Like [`crate::ContractionTiling`], these types carry only the semantic cut geometry (no DMA descriptors or
//! device limits). `poot-npu` chooses a cut against the part's measured limits (`validate_region_recipe`),
//! `poot-kernelgen` derives the per-run tile [`AieRunPrograms`] here so the ordinary serialized generator (or
//! the multi-role/step-cursor AIE movement builders) builds the core bodies, and `poot-npu` turns the same cut
//! into the region's link recipe.

use super::{
    AIE_ENTRY, Body, BodyBudget, BodyLimits, BodySize, BodyStage, CastSpec, Fold, GreedyPickSpec,
    KernelGenError, KernelRequest, LaneStorage, Layout, MovementOp, MovementRead, MovementSpec,
    PointwiseForm, PointwiseSpec, RowSpec, UpdateIndex, UpdateSliceAxisChunk, ViewOperand,
    gather_axis_chunk_body, greedy_pick_chunk_body, scatter_update_mask_body,
    scatter_update_place_body, serialized_schedule, unsupported, update_slice_axis_mask_body,
    update_slice_axis_place_body, update_slice_mask_body, update_slice_merge_body,
    update_slice_place_body,
};
use crate::helpers::row_major_strides;

/// If `MovementOp::Copy { source, from }` over `out_shape` is a pure broadcast (or identity copy) with zero
/// offset, return the right-aligned input shape of length `out_shape.len()` (with `1` on broadcast axes).
pub(crate) fn pure_broadcast_shape(
    source: &[usize],
    out_shape: &[usize],
    from: &Layout,
) -> Option<Vec<usize>> {
    if from.offset != 0 || from.strides.len() != out_shape.len() {
        return None;
    }
    let src_numel: usize = source.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    let mut aligned = vec![1usize; out_shape.len()];
    let mut expected_stride = 1usize;
    for d in (0..out_shape.len()).rev() {
        let extent = out_shape[d];
        if extent == 1 || from.strides[d] == 0 {
            aligned[d] = 1;
        } else if from.strides[d] == expected_stride {
            aligned[d] = extent;
            expected_stride = expected_stride.checked_mul(extent)?;
        } else {
            return None;
        }
    }
    (expected_stride == src_numel).then_some(aligned)
}

/// Geometry of a single-axis contiguous slice `source[outer, in_axis, inner] -> [outer, out_axis, inner]`
/// starting at `start` along the sliced axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceGeom {
    /// Product of axes before the sliced axis.
    pub outer: usize,
    /// Extent of the sliced axis in the input.
    pub in_axis: usize,
    /// Extent of the sliced axis in the output.
    pub out_axis: usize,
    /// Product of axes after the sliced axis.
    pub inner: usize,
    /// Starting index along the sliced axis.
    pub start: usize,
}

impl SliceGeom {
    /// Extract single-axis slice geometry from a `MovementOp::Copy`, or `None` if it is not one.
    pub fn from_copy(source: &[usize], out_shape: &[usize], from: &Layout) -> Option<Self> {
        if source.len() != out_shape.len() || from.strides.len() != out_shape.len() {
            return None;
        }
        if source.contains(&0) || out_shape.contains(&0) {
            return None;
        }
        let src_strides = row_major_strides(source);
        let mut sliced_axis: Option<usize> = None;
        for d in 0..source.len() {
            if out_shape[d] > source[d] {
                return None;
            }
            if out_shape[d] > 1 && from.strides[d] != src_strides[d] {
                return None;
            }
            if out_shape[d] < source[d] {
                if sliced_axis.is_some() {
                    return None;
                }
                sliced_axis = Some(d);
            }
        }
        let axis = sliced_axis?;
        let outer: usize = source[..axis].iter().product();
        let in_axis = source[axis];
        let out_axis = out_shape[axis];
        let inner: usize = source[axis + 1..].iter().product();
        if !from.offset.is_multiple_of(inner) {
            return None;
        }
        let start = from.offset / inner;
        if start.checked_add(out_axis)? > in_axis {
            return None;
        }
        Some(Self {
            outer,
            in_axis,
            out_axis,
            inner,
            start,
        })
    }
}

/// Geometry of a single 2-block transpose `[outer, r, c, inner] -> [outer, c, r, inner]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transpose2dGeom {
    /// Product of untransposed leading axes.
    pub outer: usize,
    /// Input outer swapped extent (output inner swapped extent).
    pub r: usize,
    /// Input inner swapped extent (output outer swapped extent).
    pub c: usize,
    /// Product of untransposed trailing axes.
    pub inner: usize,
}

impl Transpose2dGeom {
    /// Extract `[outer, r, c, inner] -> [outer, c, r, inner]` geometry from a `MovementOp::Copy`, or `None`
    /// if the copy is not a single 2-block swap.
    pub fn from_copy(source: &[usize], out_shape: &[usize], from: &Layout) -> Option<Self> {
        if from.offset != 0 || from.strides.len() != out_shape.len() {
            return None;
        }
        let src_numel: usize = source.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        let out_numel: usize = out_shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))?;
        if src_numel == 0 || src_numel != out_numel {
            return None;
        }
        // Drop unit output axes and merge adjacent contiguous loops.
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (&ext, &stride) in out_shape.iter().zip(&from.strides) {
            if ext == 1 {
                continue;
            }
            if let Some(prev) = merged.last_mut()
                && prev.1 == ext.checked_mul(stride)?
            {
                prev.0 = prev.0.checked_mul(ext)?;
                prev.1 = stride;
                continue;
            }
            merged.push((ext, stride));
        }
        // Strip optional trailing untransposed `inner` (stride 1).
        let inner = if merged.last().is_some_and(|&(_, s)| s == 1) {
            merged.pop().expect("checked last").0
        } else {
            1
        };
        // Expect `[outer?, (c, inner), (r, c * inner)]` (note: in output `[outer, c, r, inner]`, `c` precedes `r`).
        if merged.len() < 2 || merged.len() > 3 {
            return None;
        }
        let (r, r_stride) = merged.pop()?;
        let (c, c_stride) = merged.pop()?;
        if c_stride != inner || r_stride != c.checked_mul(inner)? {
            return None;
        }
        let outer = if let Some((o, o_stride)) = merged.pop() {
            if o_stride != r.checked_mul(c)?.checked_mul(inner)? {
                return None;
            }
            o
        } else {
            1
        };
        if outer.checked_mul(r)?.checked_mul(c)?.checked_mul(inner)? != out_numel {
            return None;
        }
        Some(Self { outer, r, c, inner })
    }
}

/// The cuttable axes of a broadcast elementwise, cast, broadcast copy, or fused-row request after dropping
/// unit output axes and merging adjacent axes with identical per-operand broadcast presence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollapsedBroadcast {
    /// Collapsed cuttable axis extents (each `>= 1`; `[1]` when every cuttable axis is 1).
    pub dims: Vec<usize>,
    /// For each read operand, whether it varies (`true`) or broadcasts (`false`) along each collapsed axis.
    pub present: Vec<Vec<bool>>,
    /// Uncut inner elements per cuttable-axis position for each read operand (`1` for pointwise/cast/copy;
    /// `1` or `n_cols` for `FusedRow`).
    pub inner_elems: Vec<usize>,
    /// Uncut inner elements per cuttable-axis position for the output (`1` for pointwise/cast/copy; `n_cols`
    /// for `FusedRow`).
    pub out_inner_elems: usize,
}

impl CollapsedBroadcast {
    /// Collapse the cuttable axes of `request`, or `None` when `request` is not a pointwise, cast, pure
    /// broadcast copy, or fused row request.
    pub fn from_request(request: &KernelRequest) -> Option<Self> {
        match request {
            KernelRequest::Pointwise(spec) => {
                let rank = spec.out_shape.len();
                let leaf_shapes: Vec<Vec<usize>> = spec
                    .leaves
                    .iter()
                    .map(|leaf| right_align(&leaf.shape, rank))
                    .collect();
                let (dims, present) = collapse_axes(&spec.out_shape, &leaf_shapes)?;
                Some(Self {
                    dims,
                    present,
                    inner_elems: vec![1; spec.leaves.len()],
                    out_inner_elems: 1,
                })
            }
            KernelRequest::Cast(
                CastSpec::Bf16ToF32 { numel } | CastSpec::I32ToF32 { numel },
                _,
            ) => Some(Self {
                dims: vec![(*numel).max(1)],
                present: vec![vec![*numel > 1]],
                inner_elems: vec![1],
                out_inner_elems: 1,
            }),
            KernelRequest::Movement(spec) => {
                let MovementOp::Copy { source, from } = &spec.op else {
                    return None;
                };
                let aligned = pure_broadcast_shape(source, &spec.out_shape, from)?;
                let (dims, present) = collapse_axes(&spec.out_shape, &[aligned])?;
                Some(Self {
                    dims,
                    present,
                    inner_elems: vec![1],
                    out_inner_elems: 1,
                })
            }
            KernelRequest::Row(RowSpec::Fused {
                row_shape,
                leaves,
                kernel,
                ..
            }) => {
                let rank = row_shape.len();
                if rank == 0 {
                    return None;
                }
                let cuttable_out = &row_shape[..rank - 1];
                let mut leaf_leading = Vec::with_capacity(leaves.len());
                let mut inner_elems = Vec::with_capacity(leaves.len());
                for leaf in leaves {
                    let aligned = right_align(&leaf.shape, rank);
                    leaf_leading.push(aligned[..rank - 1].to_vec());
                    inner_elems.push(aligned[rank - 1]);
                }
                let (dims, present) = collapse_axes(cuttable_out, &leaf_leading)?;
                Some(Self {
                    dims,
                    present,
                    inner_elems,
                    out_inner_elems: kernel.n_cols,
                })
            }
            _ => None,
        }
    }
}

fn right_align(shape: &[usize], rank: usize) -> Vec<usize> {
    let lead = rank.saturating_sub(shape.len());
    let mut out = vec![1; lead];
    out.extend_from_slice(shape);
    out
}

fn collapse_axes(out: &[usize], leaves: &[Vec<usize>]) -> Option<(Vec<usize>, Vec<Vec<bool>>)> {
    let n_leaves = leaves.len();
    let mut dims: Vec<usize> = Vec::new();
    let mut present: Vec<Vec<bool>> = vec![Vec::new(); n_leaves];
    let mut last_sig: Option<Vec<bool>> = None;
    for (axis, &extent) in out.iter().enumerate() {
        if extent == 1 {
            continue;
        }
        let mut sig = Vec::with_capacity(n_leaves);
        for leaf in leaves {
            let dim = leaf[axis];
            if dim == extent {
                sig.push(true);
            } else if dim == 1 {
                sig.push(false);
            } else {
                return None;
            }
        }
        if last_sig.as_ref() == Some(&sig) {
            *dims.last_mut().expect("non-empty when last_sig is Some") *= extent;
        } else {
            dims.push(extent);
            for (p, &flag) in sig.iter().enumerate() {
                present[p].push(flag);
            }
            last_sig = Some(sig);
        }
    }
    if dims.is_empty() {
        dims.push(1);
        for flags in &mut present {
            flags.push(false);
        }
    }
    Some((dims, present))
}

/// Which independent axis (or axis pair) a gather over `[outer, axis_dim, inner]` by `[index_numel]` is cut
/// along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GatherCut {
    /// Cut `outer = prod(in_shape[..axis])` into `tiles * steps` chunks of `chunk`.
    Outer {
        /// Outer slices processed per run.
        chunk: usize,
    },
    /// Cut `index_numel` into `tiles * steps` chunks of `chunk`.
    Index {
        /// Indices gathered per run.
        chunk: usize,
    },
    /// Cut `inner = prod(in_shape[axis + 1..])` into `tiles * steps` chunks of `chunk`.
    Inner {
        /// Inner elements gathered per run.
        chunk: usize,
    },
    /// Cut `inner` across `tiles` compute tiles (`tile_i = inner / tiles`, table slice held per tile) and
    /// `index_numel` across `steps` runs (`tile_l = index_numel / steps`, index broadcast shared).
    InnerTilesIndexSteps {
        /// Inner elements owned by each compute tile.
        tile_i: usize,
        /// Indices gathered per run on each compute tile.
        tile_l: usize,
    },
    /// Cut `inner` across `tiles` compute tiles (`tile_i = inner / tiles`) and stream the gathered axis in `steps`
    /// chunks of `chunk_v` rows while holding `index` and the tile's `[outer, index_numel, tile_i]` output
    /// buffer across all steps (using a 1-word tile-local `i32` step cursor).
    Axis {
        /// Inner elements owned by each compute tile.
        tile_i: usize,
        /// Table rows streamed per step along the gather axis.
        chunk_v: usize,
    },
}

/// How a single-axis `Slice` over `[outer, in_axis, inner] -> [outer, out_axis, inner]` is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SliceCut {
    /// Cut `outer` into `tiles * steps` chunks of `chunk_outer`; shim DMA reads only the sliced elements and
    /// the core runs a contiguous copy of `chunk_outer * out_axis * inner` elements.
    Outer {
        /// Outer slices copied per run.
        chunk_outer: usize,
    },
    /// Cut `row = out_axis * inner` into `tiles * steps` chunks of `chunk_row` (with `outer == 1`); shim DMA
    /// reads only the sliced elements and the core runs a contiguous copy of `chunk_row` elements.
    Row {
        /// Elements of `out_axis * inner` copied per run.
        chunk_row: usize,
    },
    /// Fallback for misaligned 2-byte slices whose `start * inner` or `out_axis * inner` is odd while
    /// `in_axis * inner` is even: stream `chunk_outer` full aligned rows and slice in the core.
    AlignedOuter {
        /// Outer slices processed per run.
        chunk_outer: usize,
    },
}

/// Which axis of `[outer, r, c, inner] -> [outer, c, r, inner]` is distributed across compute tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransposeTileAxis {
    /// Distribute `outer` across `tiles`; each tile runs `(outer / tiles) * (r / br) * (c / bc)` steps.
    Outer,
    /// Distribute `c / bc` column blocks across `tiles` (`outer` in steps); each tile owns `c / tiles` columns.
    Cols,
    /// Distribute `r / br` row blocks across `tiles` (`outer` in steps); each tile owns `r / tiles` rows.
    Rows,
}

/// One input tile's cut in a disjoint-drain `Concat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConcatInputCut {
    /// Steps this input's tile executes.
    pub steps: usize,
    /// Contiguous elements copied per step by this input's tile.
    pub chunk_elems: usize,
}

/// How a `Concat` over `[outer, a_k, inner]` inputs is cut.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConcatCut {
    /// Cut `outer` into `tiles * steps` chunks of `chunk_outer`; each tile reads all inputs' matching slices
    /// and runs `MovementOp::Concat` in the core (requires `inputs.len() <= tile_input_channels`).
    CoreOuter {
        /// Outer slices concatenated per run.
        chunk_outer: usize,
    },
    /// One compute tile per input `k`, reading input `k` contiguously and draining directly into its disjoint
    /// window of the output binding (supports any `inputs.len() >= 2` up to host stream limits).
    DisjointDrain {
        /// Cut parameters for each input's tile, in input order.
        per_input: Vec<ConcatInputCut>,
    },
}

/// How a greedy pick (`GreedyPickSpec`) over `[rows, vocab] F32 -> [rows, 2] I32` is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GreedyPickCut {
    /// Cut `rows` into `tiles * steps` chunks of `chunk_rows` whole rows; both `logits` and `out` stream
    /// every step with no scratch buffer.
    Rows {
        /// Rows processed per step.
        chunk_rows: usize,
    },
    /// Cut `rows` across `tiles` compute tiles (`rows_per_tile = rows / tiles`) and stream `vocab` in
    /// `vocab / chunk_v` chunks per row (`steps = rows_per_tile * (vocab / chunk_v)`), holding the tile's
    /// `[rows_per_tile, 2]` output and a 5-word `I32` scratch state across steps.
    Vocab {
        /// Logits streamed per step along the vocabulary axis.
        chunk_v: usize,
    },
}

/// The core bodies generated for an [`AieRunTiling`].
#[derive(Clone, Debug)]
pub enum AieRunPrograms {
    /// Every compute tile runs `first` on step 0, and `carried` (if `Some`, else `first`) on every later step.
    Uniform {
        /// First-step (or all-step) core body.
        first: Box<Body>,
        /// Later-step core body when it differs from `first` (e.g. `GatherCut::Axis`).
        carried: Option<Box<Body>>,
    },
    /// Tile `t` runs `roles[t % roles.len()]` (`first` on step 0, `carried` when `Some` on later steps:
    /// e.g. 3-tile runtime `UpdateSlice` / `ScatterUpdate`, or per-input disjoint-drain `Concat`).
    Roles(Vec<(Body, Option<Body>)>),
}

/// How a non-contraction AIE equation is cut over compute tiles and runs per tile so each run's FIFO buffers
/// fit tile-local memory and every shim transfer fits the part's DMA bounds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AieRunTiling {
    /// Pointwise (unary, binary with broadcast or literal), cast, broadcast copy, or fused row kernel: the
    /// collapsed cuttable axes are split at `split_axis` into runs of `chunk` elements along that axis, with
    /// the outer iteration space distributed across `tiles` compute tiles of `steps` runs each.
    Prefix {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`, with `tiles * steps > 1`).
        steps: usize,
        /// Index into [`CollapsedBroadcast::dims`] where each run cuts.
        split_axis: usize,
        /// Elements per run along `split_axis` (a proper divisor of that axis's extent).
        chunk: usize,
    },
    /// Last-axis reduction (`RowSpec::ReduceLast`): the row count is distributed across `tiles` compute tiles
    /// of `steps` runs of `chunk_rows` rows each.
    ReduceRows {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`, with `tiles * steps > 1`).
        steps: usize,
        /// Rows reduced per run.
        chunk_rows: usize,
    },
    /// Gather (`MovementOp::Gather`): cut along one of its independent extents, inner-by-tiles/index-by-steps,
    /// or inner-by-tiles/axis-by-steps.
    Gather {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`, with `tiles * steps > 1`).
        steps: usize,
        /// Which gather extent(s) are cut.
        cut: GatherCut,
    },
    /// Single-axis contiguous slice (`MovementOp::Copy` matching [`SliceGeom`]): shim DMA reads only the
    /// sliced window (or aligned rows for odd-offset BF16) and the core copies each run's chunk.
    Slice {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`).
        steps: usize,
        /// How the slice is cut.
        cut: SliceCut,
    },
    /// Single 2-block transpose (`MovementOp::Copy` matching [`Transpose2dGeom`]): 2D `[br, bc, inner]`
    /// block tiling distributed across compute tiles and runs.
    Transpose2d {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`).
        steps: usize,
        /// Which dimension distributes across `tiles`.
        axis: TransposeTileAxis,
        /// Block extent along `r`.
        br: usize,
        /// Block extent along `c`.
        bc: usize,
    },
    /// Concatenation (`MovementOp::Concat`): either core-side outer cut or multi-tile disjoint drains.
    Concat {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Maximum runs any tile executes (`>= 1`).
        steps: usize,
        /// How the concat is cut.
        cut: ConcatCut,
    },
    /// Dynamic slice update (`MovementOp::UpdateSlice`): for static index, `groups` tiles of 1 tile each;
    /// for runtime index, `groups` 3-tile pipelines `(mask_base, place_update, merge_bits)` so every tile
    /// uses at most 2 input DMA channels while reading `(base, update, index)` and writing `out`.
    UpdateSlice {
        /// Parallel tile groups (`tiles = groups * (if runtime_index { 3 } else { 1 })`).
        groups: usize,
        /// Runs each tile executes (`>= 1`).
        steps: usize,
        /// Outer slices processed per step.
        chunk_outer: usize,
        /// Axis positions processed per step (`axis_len` when uncut, or a proper divisor when streamed along the axis).
        chunk_axis: usize,
        /// Inner elements processed per step.
        chunk_inner: usize,
        /// Whether the update position comes from a runtime `I32` buffer (3-tile pipeline per group).
        runtime_index: bool,
    },
    /// Copy-form row scatter update (`MovementOp::ScatterUpdate`): `groups` 3-tile pipelines
    /// `(mask_base, place_src, merge_bits)` cutting across the inner row elements.
    ScatterUpdate {
        /// Parallel 3-tile groups (`tiles = groups * 3`).
        groups: usize,
        /// Runs each tile executes (`>= 1`).
        steps: usize,
        /// Inner elements processed per step.
        chunk_inner: usize,
    },
    /// Greedy token pick (`GreedyPickSpec`): cut across rows when one row fits tile SRAM, or streamed
    /// along the vocabulary axis using a 5-word `I32` tile-local scratch state.
    GreedyPick {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`, with `tiles * steps > 1`).
        steps: usize,
        /// How the greedy pick is cut.
        cut: GreedyPickCut,
    },
}

impl AieRunTiling {
    /// Compute tiles placed by this tiling.
    pub const fn tiles(&self) -> usize {
        match *self {
            Self::Prefix { tiles, .. }
            | Self::ReduceRows { tiles, .. }
            | Self::Gather { tiles, .. }
            | Self::Slice { tiles, .. }
            | Self::Transpose2d { tiles, .. }
            | Self::Concat { tiles, .. }
            | Self::GreedyPick { tiles, .. } => tiles,
            Self::UpdateSlice {
                groups,
                runtime_index,
                ..
            } => {
                if runtime_index {
                    groups * 3
                } else {
                    groups
                }
            }
            Self::ScatterUpdate { groups, .. } => groups * 3,
        }
    }

    /// Runs each compute tile executes (the max across tiles for per-input disjoint-drain concat).
    pub const fn steps(&self) -> usize {
        match *self {
            Self::Prefix { steps, .. }
            | Self::ReduceRows { steps, .. }
            | Self::Gather { steps, .. }
            | Self::Slice { steps, .. }
            | Self::Transpose2d { steps, .. }
            | Self::Concat { steps, .. }
            | Self::UpdateSlice { steps, .. }
            | Self::ScatterUpdate { steps, .. }
            | Self::GreedyPick { steps, .. } => steps,
        }
    }

    /// The per-run tile [`KernelRequest`] that generates one run's core body for uniform single-body tilings.
    pub(crate) fn tile_request(
        &self,
        whole: &KernelRequest,
    ) -> Result<KernelRequest, KernelGenError> {
        const GENERATOR: &str = "aie_run_tiling";
        let mismatch = || unsupported(GENERATOR, "AIE run tiling does not match the request");
        match self {
            Self::Prefix {
                split_axis, chunk, ..
            } => {
                let collapsed = CollapsedBroadcast::from_request(whole).ok_or_else(mismatch)?;
                let axis_extent = *collapsed.dims.get(*split_axis).ok_or_else(mismatch)?;
                if *chunk == 0 || *chunk >= axis_extent || !axis_extent.is_multiple_of(*chunk) {
                    return Err(mismatch());
                }
                let suffix = &collapsed.dims[split_axis + 1..];
                match whole {
                    KernelRequest::Cast(spec, wg) => {
                        if *split_axis != 0 || !suffix.is_empty() {
                            return Err(mismatch());
                        }
                        let cut_spec = match spec {
                            CastSpec::Bf16ToF32 { .. } => CastSpec::Bf16ToF32 { numel: *chunk },
                            CastSpec::I32ToF32 { .. } => CastSpec::I32ToF32 { numel: *chunk },
                            _ => return Err(mismatch()),
                        };
                        Ok(KernelRequest::Cast(cut_spec, *wg))
                    }
                    KernelRequest::Pointwise(spec) => {
                        let mut tile_out_shape = Vec::with_capacity(1 + suffix.len());
                        tile_out_shape.push(*chunk);
                        tile_out_shape.extend_from_slice(suffix);
                        let tile_out_numel: usize = tile_out_shape.iter().product();
                        let tile_leaves = collapsed
                            .present
                            .iter()
                            .map(|flags| {
                                let mut shape = Vec::with_capacity(1 + suffix.len());
                                shape.push(if flags[*split_axis] { *chunk } else { 1 });
                                for (k, &d) in suffix.iter().enumerate() {
                                    shape.push(if flags[split_axis + 1 + k] { d } else { 1 });
                                }
                                let layout = Layout::contiguous(&shape);
                                ViewOperand { shape, layout }
                            })
                            .collect();
                        Ok(KernelRequest::Pointwise(PointwiseSpec {
                            out_shape: tile_out_shape,
                            numel: tile_out_numel,
                            leaves: tile_leaves,
                            kernel: spec.kernel.clone(),
                            form: PointwiseForm::Float {
                                fold: Fold::flat(tile_out_numel),
                            },
                        }))
                    }
                    KernelRequest::Movement(spec) => {
                        let mut tile_out_shape = Vec::with_capacity(1 + suffix.len());
                        tile_out_shape.push(*chunk);
                        tile_out_shape.extend_from_slice(suffix);
                        let flags = &collapsed.present[0];
                        let mut tile_in_shape = Vec::with_capacity(1 + suffix.len());
                        tile_in_shape.push(if flags[*split_axis] { *chunk } else { 1 });
                        for (k, &d) in suffix.iter().enumerate() {
                            tile_in_shape.push(if flags[split_axis + 1 + k] { d } else { 1 });
                        }
                        let in_strides = row_major_strides(&tile_in_shape);
                        let from_strides: Vec<usize> = tile_in_shape
                            .iter()
                            .zip(&tile_out_shape)
                            .zip(&in_strides)
                            .map(|((&in_d, &out_d), &s)| if in_d == out_d { s } else { 0 })
                            .collect();
                        Ok(KernelRequest::Movement(MovementSpec::new(
                            spec.storage.clone(),
                            tile_out_shape,
                            MovementOp::Copy {
                                source: tile_in_shape,
                                from: Layout {
                                    strides: from_strides,
                                    offset: 0,
                                },
                            },
                        )))
                    }
                    KernelRequest::Row(RowSpec::Fused {
                        kernel,
                        width,
                        schedule,
                        ..
                    }) => {
                        let mut tile_row_shape = Vec::with_capacity(2 + suffix.len());
                        tile_row_shape.push(*chunk);
                        tile_row_shape.extend_from_slice(suffix);
                        tile_row_shape.push(collapsed.out_inner_elems);
                        let tile_numel: usize = tile_row_shape.iter().product();
                        let tile_leaves = collapsed
                            .present
                            .iter()
                            .zip(&collapsed.inner_elems)
                            .map(|(flags, &inner)| {
                                let mut shape = Vec::with_capacity(2 + suffix.len());
                                shape.push(if flags[*split_axis] { *chunk } else { 1 });
                                for (k, &d) in suffix.iter().enumerate() {
                                    shape.push(if flags[split_axis + 1 + k] { d } else { 1 });
                                }
                                shape.push(inner);
                                let layout = Layout::contiguous(&shape);
                                ViewOperand { shape, layout }
                            })
                            .collect();
                        Ok(KernelRequest::Row(RowSpec::Fused {
                            row_shape: tile_row_shape,
                            numel: tile_numel,
                            leaves: tile_leaves,
                            kernel: kernel.clone(),
                            width: *width,
                            schedule: *schedule,
                        }))
                    }
                    _ => Err(mismatch()),
                }
            }
            Self::ReduceRows { chunk_rows, .. } => {
                let KernelRequest::Row(RowSpec::ReduceLast {
                    dt,
                    op,
                    input,
                    cols,
                    init_bits,
                    numel,
                    workgroup,
                }) = whole
                else {
                    return Err(mismatch());
                };
                if input.layout != Layout::contiguous(&input.shape)
                    || *chunk_rows == 0
                    || *chunk_rows >= *numel
                    || !numel.is_multiple_of(*chunk_rows)
                {
                    return Err(mismatch());
                }
                let tile_shape = vec![*chunk_rows, *cols];
                let tile_layout = Layout::contiguous(&tile_shape);
                Ok(KernelRequest::Row(RowSpec::ReduceLast {
                    dt: dt.clone(),
                    op: *op,
                    input: ViewOperand {
                        shape: tile_shape,
                        layout: tile_layout,
                    },
                    cols: *cols,
                    init_bits: *init_bits,
                    numel: *chunk_rows,
                    workgroup: *workgroup,
                }))
            }
            Self::Gather { cut, .. } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Gather {
                    in_shape,
                    axis,
                    index_numel,
                } = &spec.op
                else {
                    return Err(mismatch());
                };
                let outer: usize = in_shape[..*axis].iter().product();
                let axis_len = in_shape[*axis];
                let inner: usize = in_shape[*axis + 1..].iter().product();
                let (tile_o, tile_l, tile_i) = match *cut {
                    GatherCut::Outer { chunk } => (chunk, *index_numel, inner),
                    GatherCut::Index { chunk } => (outer, chunk, inner),
                    GatherCut::Inner { chunk } => (outer, *index_numel, chunk),
                    GatherCut::InnerTilesIndexSteps { tile_i, tile_l } => (outer, tile_l, tile_i),
                    GatherCut::Axis { .. } => return Err(mismatch()),
                };
                if tile_o == 0
                    || tile_l == 0
                    || tile_i == 0
                    || !outer.is_multiple_of(tile_o)
                    || !index_numel.is_multiple_of(tile_l)
                    || !inner.is_multiple_of(tile_i)
                {
                    return Err(mismatch());
                }
                let (tile_in_shape, tile_axis, tile_out_shape) = if tile_o == 1 {
                    (vec![axis_len, tile_i], 0, vec![tile_l, tile_i])
                } else {
                    (
                        vec![tile_o, axis_len, tile_i],
                        1,
                        vec![tile_o, tile_l, tile_i],
                    )
                };
                Ok(KernelRequest::Movement(MovementSpec::new(
                    spec.storage.clone(),
                    tile_out_shape,
                    MovementOp::Gather {
                        in_shape: tile_in_shape,
                        axis: tile_axis,
                        index_numel: tile_l,
                    },
                )))
            }
            Self::Slice { cut, .. } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Copy { source, from } = &spec.op else {
                    return Err(mismatch());
                };
                let geom =
                    SliceGeom::from_copy(source, &spec.out_shape, from).ok_or_else(mismatch)?;
                let row = geom.out_axis * geom.inner;
                match *cut {
                    SliceCut::Outer { chunk_outer } => {
                        if chunk_outer == 0 || !geom.outer.is_multiple_of(chunk_outer) {
                            return Err(mismatch());
                        }
                        let elems = chunk_outer * row;
                        Ok(contiguous_copy(&spec.storage, elems))
                    }
                    SliceCut::Row { chunk_row } => {
                        if chunk_row == 0 || !row.is_multiple_of(chunk_row) {
                            return Err(mismatch());
                        }
                        Ok(contiguous_copy(&spec.storage, chunk_row))
                    }
                    SliceCut::AlignedOuter { chunk_outer } => {
                        if chunk_outer == 0 || !geom.outer.is_multiple_of(chunk_outer) {
                            return Err(mismatch());
                        }
                        let in_row = geom.in_axis * geom.inner;
                        Ok(KernelRequest::Movement(MovementSpec::new(
                            spec.storage.clone(),
                            vec![chunk_outer, row],
                            MovementOp::Copy {
                                source: vec![chunk_outer, in_row],
                                from: Layout {
                                    strides: vec![in_row, 1],
                                    offset: geom.start * geom.inner,
                                },
                            },
                        )))
                    }
                }
            }
            Self::Transpose2d { br, bc, .. } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Copy { source, from } = &spec.op else {
                    return Err(mismatch());
                };
                let geom = Transpose2dGeom::from_copy(source, &spec.out_shape, from)
                    .ok_or_else(mismatch)?;
                if *br == 0
                    || *bc == 0
                    || !geom.r.is_multiple_of(*br)
                    || !geom.c.is_multiple_of(*bc)
                {
                    return Err(mismatch());
                }
                let tile_src = if geom.inner == 1 {
                    vec![*br, *bc]
                } else {
                    vec![*br, *bc, geom.inner]
                };
                let tile_out = if geom.inner == 1 {
                    vec![*bc, *br]
                } else {
                    vec![*bc, *br, geom.inner]
                };
                let strides = if geom.inner == 1 {
                    vec![1, *bc]
                } else {
                    vec![geom.inner, *bc * geom.inner, 1]
                };
                Ok(KernelRequest::Movement(MovementSpec::new(
                    spec.storage.clone(),
                    tile_out,
                    MovementOp::Copy {
                        source: tile_src,
                        from: Layout { strides, offset: 0 },
                    },
                )))
            }
            Self::Concat {
                cut: ConcatCut::CoreOuter { chunk_outer },
                ..
            } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Concat { axis, inputs } = &spec.op else {
                    return Err(mismatch());
                };
                let outer: usize = spec.out_shape[..*axis].iter().product();
                let inner: usize = spec.out_shape[*axis + 1..].iter().product();
                if *chunk_outer == 0 || !outer.is_multiple_of(*chunk_outer) {
                    return Err(mismatch());
                }
                let out_axis = spec.out_shape[*axis];
                let tile_inputs = inputs
                    .iter()
                    .map(|inp| {
                        let a_k = inp.shape[*axis];
                        let shape = vec![*chunk_outer, a_k * inner];
                        MovementRead {
                            from: Layout::contiguous(&shape),
                            source: shape.clone(),
                            shape,
                        }
                    })
                    .collect();
                Ok(KernelRequest::Movement(MovementSpec::new(
                    spec.storage.clone(),
                    vec![*chunk_outer, out_axis * inner],
                    MovementOp::Concat {
                        axis: 1,
                        inputs: tile_inputs,
                    },
                )))
            }
            Self::UpdateSlice {
                chunk_outer,
                chunk_axis,
                chunk_inner,
                runtime_index: false,
                ..
            } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::UpdateSlice {
                    update_shape,
                    axis,
                    index,
                } = &spec.op
                else {
                    return Err(mismatch());
                };
                let outer: usize = spec.out_shape[..*axis].iter().product();
                let axis_len = spec.out_shape[*axis];
                let extent = update_shape[*axis];
                let inner: usize = spec.out_shape[*axis + 1..].iter().product();
                if *chunk_outer == 0
                    || *chunk_axis != axis_len
                    || *chunk_inner == 0
                    || !outer.is_multiple_of(*chunk_outer)
                    || !inner.is_multiple_of(*chunk_inner)
                {
                    return Err(mismatch());
                }
                let mut tile_spec = MovementSpec::new(
                    spec.storage.clone(),
                    vec![*chunk_outer, axis_len, *chunk_inner],
                    MovementOp::UpdateSlice {
                        update_shape: vec![*chunk_outer, extent, *chunk_inner],
                        axis: 1,
                        index: index.clone(),
                    },
                );
                if let Some(written) = &spec.written {
                    tile_spec = tile_spec.writing(written.clone());
                }
                Ok(KernelRequest::Movement(tile_spec))
            }
            Self::GreedyPick {
                cut: GreedyPickCut::Rows { chunk_rows },
                ..
            } => {
                let KernelRequest::GreedyPick(spec) = whole else {
                    return Err(mismatch());
                };
                if *chunk_rows == 0
                    || *chunk_rows >= spec.rows
                    || !spec.rows.is_multiple_of(*chunk_rows)
                {
                    return Err(mismatch());
                }
                Ok(KernelRequest::GreedyPick(GreedyPickSpec {
                    rows: *chunk_rows,
                    vocab: spec.vocab,
                }))
            }
            Self::Concat {
                cut: ConcatCut::DisjointDrain { .. },
                ..
            }
            | Self::UpdateSlice {
                runtime_index: true,
                ..
            }
            | Self::ScatterUpdate { .. }
            | Self::GreedyPick {
                cut: GreedyPickCut::Vocab { .. },
                ..
            } => Err(mismatch()),
        }
    }

    /// Build the core body (or per-role / carried bodies) for this tiling.
    pub fn build_programs(
        &self,
        whole: &KernelRequest,
        limits: &BodyLimits,
    ) -> Result<AieRunPrograms, KernelGenError> {
        const GENERATOR: &str = "aie_run_tiling";
        let mismatch = || unsupported(GENERATOR, "AIE run tiling does not match the request");
        match self {
            Self::Gather {
                cut: GatherCut::Axis { tile_i, chunk_v },
                ..
            } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Gather {
                    in_shape,
                    axis,
                    index_numel,
                } = &spec.op
                else {
                    return Err(mismatch());
                };
                let LaneStorage::Elements { carrier } = &spec.storage else {
                    return Err(mismatch());
                };
                let outer: usize = in_shape[..*axis].iter().product();
                let axis_len = in_shape[*axis];
                let inner: usize = in_shape[*axis + 1..].iter().product();
                if *tile_i == 0
                    || *chunk_v == 0
                    || !inner.is_multiple_of(*tile_i)
                    || !axis_len.is_multiple_of(*chunk_v)
                {
                    return Err(mismatch());
                }
                let first = gather_axis_chunk_body(
                    AIE_ENTRY,
                    carrier,
                    outer,
                    *chunk_v,
                    *tile_i,
                    *index_numel,
                    false,
                )
                .ok_or_else(mismatch)?;
                let carried = gather_axis_chunk_body(
                    AIE_ENTRY,
                    carrier,
                    outer,
                    *chunk_v,
                    *tile_i,
                    *index_numel,
                    true,
                )
                .ok_or_else(mismatch)?;
                BodyBudget::new(*limits).reserve(
                    GENERATOR,
                    BodyStage::Finished,
                    BodySize::of(&first),
                )?;
                BodyBudget::new(*limits).reserve(
                    GENERATOR,
                    BodyStage::Finished,
                    BodySize::of(&carried),
                )?;
                Ok(AieRunPrograms::Uniform {
                    first: Box::new(first),
                    carried: Some(Box::new(carried)),
                })
            }
            Self::Concat {
                cut: ConcatCut::DisjointDrain { per_input },
                ..
            } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::Concat { inputs, .. } = &spec.op else {
                    return Err(mismatch());
                };
                if per_input.len() != inputs.len() {
                    return Err(mismatch());
                }
                let mut bodies = Vec::with_capacity(per_input.len());
                for cut in per_input {
                    let req = contiguous_copy(&spec.storage, cut.chunk_elems);
                    bodies.push((serialized_schedule(&req, limits)?.body, None));
                }
                Ok(AieRunPrograms::Roles(bodies))
            }
            Self::UpdateSlice {
                chunk_outer,
                chunk_axis,
                chunk_inner,
                runtime_index: true,
                ..
            } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::UpdateSlice {
                    update_shape,
                    axis,
                    index: UpdateIndex::Runtime,
                } = &spec.op
                else {
                    return Err(mismatch());
                };
                let LaneStorage::Elements { carrier } = &spec.storage else {
                    return Err(mismatch());
                };
                let update_ty = spec.written.as_ref().unwrap_or(carrier);
                let outer: usize = spec.out_shape[..*axis].iter().product();
                let axis_len = spec.out_shape[*axis];
                let extent = update_shape[*axis];
                let inner: usize = spec.out_shape[*axis + 1..].iter().product();
                if *chunk_outer == 0
                    || *chunk_axis == 0
                    || *chunk_inner == 0
                    || !outer.is_multiple_of(*chunk_outer)
                    || !axis_len.is_multiple_of(*chunk_axis)
                    || !inner.is_multiple_of(*chunk_inner)
                    || i32::try_from(axis_len).is_err()
                {
                    return Err(mismatch());
                }
                let chunk_elems = chunk_outer
                    .checked_mul(*chunk_axis)
                    .and_then(|v| v.checked_mul(*chunk_inner))
                    .ok_or_else(mismatch)?;
                let merge = update_slice_merge_body(AIE_ENTRY, carrier, chunk_elems);
                if *chunk_axis == axis_len {
                    let mask = update_slice_mask_body(
                        AIE_ENTRY,
                        carrier,
                        *chunk_outer,
                        axis_len,
                        extent,
                        *chunk_inner,
                    )
                    .ok_or_else(mismatch)?;
                    let place = update_slice_place_body(
                        AIE_ENTRY,
                        carrier,
                        update_ty,
                        *chunk_outer,
                        axis_len,
                        extent,
                        *chunk_inner,
                    )
                    .ok_or_else(mismatch)?;
                    for body in [&mask, &place, &merge] {
                        BodyBudget::new(*limits).reserve(
                            GENERATOR,
                            BodyStage::Finished,
                            BodySize::of(body),
                        )?;
                    }
                    Ok(AieRunPrograms::Roles(vec![
                        (mask, None),
                        (place, None),
                        (merge, None),
                    ]))
                } else {
                    let chunk = UpdateSliceAxisChunk {
                        chunk_outer: *chunk_outer,
                        chunk_axis: *chunk_axis,
                        extent,
                        chunk_inner: *chunk_inner,
                    };
                    let mask_first = update_slice_axis_mask_body(AIE_ENTRY, carrier, chunk, false)
                        .ok_or_else(mismatch)?;
                    let mask_carried = update_slice_axis_mask_body(AIE_ENTRY, carrier, chunk, true)
                        .ok_or_else(mismatch)?;
                    let place_first =
                        update_slice_axis_place_body(AIE_ENTRY, carrier, update_ty, chunk, false)
                            .ok_or_else(mismatch)?;
                    let place_carried =
                        update_slice_axis_place_body(AIE_ENTRY, carrier, update_ty, chunk, true)
                            .ok_or_else(mismatch)?;
                    for body in [
                        &mask_first,
                        &mask_carried,
                        &place_first,
                        &place_carried,
                        &merge,
                    ] {
                        BodyBudget::new(*limits).reserve(
                            GENERATOR,
                            BodyStage::Finished,
                            BodySize::of(body),
                        )?;
                    }
                    Ok(AieRunPrograms::Roles(vec![
                        (mask_first, Some(mask_carried)),
                        (place_first, Some(place_carried)),
                        (merge, None),
                    ]))
                }
            }
            Self::ScatterUpdate { chunk_inner, .. } => {
                let KernelRequest::Movement(spec) = whole else {
                    return Err(mismatch());
                };
                let MovementOp::ScatterUpdate { src_shape } = &spec.op else {
                    return Err(mismatch());
                };
                let LaneStorage::Elements { carrier } = &spec.storage else {
                    return Err(mismatch());
                };
                let src_ty = spec.written.as_ref().unwrap_or(carrier);
                let pool_rows = *spec.out_shape.first().ok_or_else(mismatch)?;
                let n_rows = *src_shape.first().ok_or_else(mismatch)?;
                let inner: usize = spec.out_shape[1..].iter().product();
                if *chunk_inner == 0
                    || !inner.is_multiple_of(*chunk_inner)
                    || i32::try_from(pool_rows).is_err()
                {
                    return Err(mismatch());
                }
                let chunk_elems = pool_rows.checked_mul(*chunk_inner).ok_or_else(mismatch)?;
                let mask =
                    scatter_update_mask_body(AIE_ENTRY, carrier, pool_rows, n_rows, *chunk_inner)
                        .ok_or_else(mismatch)?;
                let place = scatter_update_place_body(
                    AIE_ENTRY,
                    carrier,
                    src_ty,
                    pool_rows,
                    n_rows,
                    *chunk_inner,
                )
                .ok_or_else(mismatch)?;
                let merge = update_slice_merge_body(AIE_ENTRY, carrier, chunk_elems);
                for body in [&mask, &place, &merge] {
                    BodyBudget::new(*limits).reserve(
                        GENERATOR,
                        BodyStage::Finished,
                        BodySize::of(body),
                    )?;
                }
                Ok(AieRunPrograms::Roles(vec![
                    (mask, None),
                    (place, None),
                    (merge, None),
                ]))
            }
            Self::GreedyPick {
                cut: GreedyPickCut::Vocab { chunk_v },
                ..
            } => {
                let KernelRequest::GreedyPick(spec) = whole else {
                    return Err(mismatch());
                };
                if *chunk_v == 0 || *chunk_v >= spec.vocab || !spec.vocab.is_multiple_of(*chunk_v) {
                    return Err(mismatch());
                }
                let first = greedy_pick_chunk_body(AIE_ENTRY, spec.vocab, *chunk_v, false)
                    .ok_or_else(mismatch)?;
                let carried = greedy_pick_chunk_body(AIE_ENTRY, spec.vocab, *chunk_v, true)
                    .ok_or_else(mismatch)?;
                BodyBudget::new(*limits).reserve(
                    GENERATOR,
                    BodyStage::Finished,
                    BodySize::of(&first),
                )?;
                BodyBudget::new(*limits).reserve(
                    GENERATOR,
                    BodyStage::Finished,
                    BodySize::of(&carried),
                )?;
                Ok(AieRunPrograms::Uniform {
                    first: Box::new(first),
                    carried: Some(Box::new(carried)),
                })
            }
            _ => {
                let tile_request = self.tile_request(whole)?;
                let tiled = serialized_schedule(&tile_request, limits)?;
                Ok(AieRunPrograms::Uniform {
                    first: Box::new(tiled.body),
                    carried: None,
                })
            }
        }
    }
}

fn contiguous_copy(storage: &LaneStorage, elems: usize) -> KernelRequest {
    KernelRequest::Movement(MovementSpec::new(
        storage.clone(),
        vec![elems],
        MovementOp::Copy {
            source: vec![elems],
            from: Layout::contiguous(&[elems]),
        },
    ))
}
