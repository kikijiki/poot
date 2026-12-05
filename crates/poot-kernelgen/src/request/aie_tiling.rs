//! Semantic tiling descriptions for cutting non-contraction AIE equations (elementwise, cast, reduce, fused
//! row/norm, and gather) over compute tiles and runs per tile (POOT-1730).
//!
//! Like [`crate::ContractionTiling`], these types carry only the semantic cut geometry (no DMA descriptors or
//! device limits). `poot-npu` chooses a cut against the part's measured limits (`validate_region_recipe`),
//! `poot-kernelgen` derives the per-run tile [`KernelRequest`] here so the ordinary serialized generator builds
//! the core body, and `poot-npu` turns the same cut into the region's link recipe.

use super::{
    CastSpec, Fold, KernelGenError, KernelRequest, Layout, MovementOp, MovementSpec, PointwiseForm,
    PointwiseSpec, RowSpec, ViewOperand, unsupported,
};

/// The cuttable axes of a broadcast elementwise, cast, or fused-row request after dropping unit output axes
/// and merging adjacent axes with identical per-operand broadcast presence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollapsedBroadcast {
    /// Collapsed cuttable axis extents (each `>= 1`; `[1]` when every cuttable axis is 1).
    pub dims: Vec<usize>,
    /// For each read operand, whether it varies (`true`) or broadcasts (`false`) along each collapsed axis.
    pub present: Vec<Vec<bool>>,
    /// Uncut inner elements per cuttable-axis position for each read operand (`1` for pointwise/cast; `1` or
    /// `n_cols` for `FusedRow`).
    pub inner_elems: Vec<usize>,
    /// Uncut inner elements per cuttable-axis position for the output (`1` for pointwise/cast; `n_cols` for
    /// `FusedRow`).
    pub out_inner_elems: usize,
}

impl CollapsedBroadcast {
    /// Collapse the cuttable axes of `request`, or `None` when `request` is not a pointwise, cast, or fused
    /// row request.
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
}

/// How a non-contraction AIE equation is cut over compute tiles and runs per tile so each run's FIFO buffers
/// fit tile-local memory and every shim transfer fits the part's DMA bounds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AieRunTiling {
    /// Pointwise (unary, binary with broadcast or literal), cast, or fused row kernel: the collapsed cuttable
    /// axes are split at `split_axis` into runs of `chunk` elements along that axis, with the outer iteration
    /// space distributed across `tiles` compute tiles of `steps` runs each.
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
    /// Gather (`MovementOp::Gather`): cut along one of its independent extents, or inner-by-tiles and
    /// index-by-steps.
    Gather {
        /// Compute tiles placed for the equation (`>= 1`).
        tiles: usize,
        /// Runs each tile executes (`>= 1`, with `tiles * steps > 1`).
        steps: usize,
        /// Which gather extent(s) are cut.
        cut: GatherCut,
    },
}

impl AieRunTiling {
    /// Compute tiles placed by this tiling.
    pub const fn tiles(&self) -> usize {
        match *self {
            Self::Prefix { tiles, .. }
            | Self::ReduceRows { tiles, .. }
            | Self::Gather { tiles, .. } => tiles,
        }
    }

    /// Runs each compute tile executes.
    pub const fn steps(&self) -> usize {
        match *self {
            Self::Prefix { steps, .. }
            | Self::ReduceRows { steps, .. }
            | Self::Gather { steps, .. } => steps,
        }
    }

    /// The per-run tile [`KernelRequest`] that generates one run's core body for `whole`.
    pub fn tile_request(&self, whole: &KernelRequest) -> Result<KernelRequest, KernelGenError> {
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
                    KernelRequest::Row(RowSpec::Fused { kernel, width, .. }) => {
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
                        }))
                    }
                    _ => Err(mismatch()),
                }
            }
            Self::ReduceRows { chunk_rows, .. } => {
                let KernelRequest::Row(RowSpec::ReduceLast {
                    dt,
                    op,
                    cols,
                    init_bits,
                    numel,
                    workgroup,
                }) = whole
                else {
                    return Err(mismatch());
                };
                if *chunk_rows == 0 || *chunk_rows >= *numel || !numel.is_multiple_of(*chunk_rows) {
                    return Err(mismatch());
                }
                Ok(KernelRequest::Row(RowSpec::ReduceLast {
                    dt: dt.clone(),
                    op: *op,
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
        }
    }
}
