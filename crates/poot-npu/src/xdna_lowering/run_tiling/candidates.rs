//! Candidate enumeration and per-tile core-work estimation for non-contraction AIE run tilings.

use poot_kernelgen::{
    AieRunTiling, CollapsedBroadcast, ConcatCut, ConcatInputCut, GREEDY_PICK_SCRATCH_WORDS,
    GatherCut, GreedyPickCut, KernelRequest, MovementOp, RowSpec, SliceCut, SliceGeom,
    Transpose2dGeom, TransposeTileAxis, UpdateIndex,
};

use crate::aie_recipe::AieLinkRecipe;
use crate::xdna_lowering::divisors;

/// Estimated work per compute tile in the unit of [`poot_target::aie::RegionLimits::core_work_per_run`].
pub(super) fn run_core_work(request: &KernelRequest, tiling: &AieRunTiling) -> u64 {
    if let (
        KernelRequest::Movement(spec),
        AieRunTiling::Gather {
            steps,
            cut: GatherCut::Axis { tile_i, .. },
            ..
        },
    ) = (request, tiling)
        && let MovementOp::Gather {
            in_shape,
            axis,
            index_numel,
        } = &spec.op
    {
        let outer: u64 = in_shape[..*axis].iter().map(|&d| d as u64).product();
        let checks = (*steps as u64).saturating_mul(*index_numel as u64);
        let copies = outer
            .saturating_mul(*index_numel as u64)
            .saturating_mul(*tile_i as u64);
        return checks.saturating_add(copies);
    }
    if let AieRunTiling::UpdateSlice { groups, .. } = *tiling
        && let KernelRequest::Movement(spec) = request
    {
        return (spec.fold.numel as u64).div_ceil(groups.max(1) as u64);
    }
    if let AieRunTiling::ScatterUpdate { groups, .. } = *tiling
        && let KernelRequest::Movement(spec) = request
    {
        return (spec.fold.numel as u64).div_ceil(groups.max(1) as u64);
    }
    if let AieRunTiling::Concat {
        cut: ConcatCut::DisjointDrain { per_input },
        ..
    } = tiling
    {
        return per_input
            .iter()
            .map(|c| (c.steps as u64).saturating_mul(c.chunk_elems as u64))
            .max()
            .unwrap_or(0);
    }
    let tiles = tiling.tiles().max(1) as u64;
    let total = match request {
        KernelRequest::Pointwise(spec) => spec.numel as u64,
        KernelRequest::Cast(spec, _) => spec.threads() as u64,
        KernelRequest::Row(RowSpec::ReduceLast { cols, numel, .. }) => {
            (*cols as u64).saturating_mul(*numel as u64)
        }
        KernelRequest::Row(RowSpec::Fused { numel, .. }) => (*numel as u64).saturating_mul(4),
        KernelRequest::Movement(spec) => spec.fold.numel as u64,
        KernelRequest::GreedyPick(spec) => (spec.rows as u64).saturating_mul(spec.vocab as u64),
        _ => 0,
    };
    total.div_ceil(tiles)
}

/// Enumerate `Prefix` tiling candidates for any request with a [`CollapsedBroadcast`].
fn push_prefix_candidates(
    collapsed: &CollapsedBroadcast,
    most_tiles: usize,
    out: &mut Vec<((usize, usize, usize), AieRunTiling)>,
) {
    for (split_axis, &axis_extent) in collapsed.dims.iter().enumerate() {
        if axis_extent <= 1 {
            continue;
        }
        let prefix_steps: Option<usize> = collapsed.dims[..split_axis]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let Some(prefix_steps) = prefix_steps else {
            continue;
        };
        for chunk in divisors(axis_extent) {
            if chunk == axis_extent {
                continue;
            }
            let outer_s = axis_extent / chunk;
            let Some(total_steps) = prefix_steps.checked_mul(outer_s) else {
                continue;
            };
            let iter0 = if split_axis == 0 {
                outer_s
            } else {
                collapsed.dims[0]
            };
            for tiles in divisors(iter0).into_iter().take_while(|&t| t <= most_tiles) {
                let steps = total_steps / tiles;
                out.push((
                    (tiles, steps, split_axis),
                    AieRunTiling::Prefix {
                        tiles,
                        steps,
                        split_axis,
                        chunk,
                    },
                ));
            }
        }
    }
}

/// Enumerate candidate [`AieRunTiling`]s for `request` up to `most_tiles`, paired with a tie-breaking
/// preference key `(tiles, steps, preference)` so smaller keys win.
pub(super) fn candidates(
    request: &KernelRequest,
    most_tiles: usize,
    tile_budget_bytes: u64,
    out_elem_bytes: u64,
) -> Vec<((usize, usize, usize), AieRunTiling)> {
    let mut out = Vec::new();
    match request {
        KernelRequest::Pointwise(_)
        | KernelRequest::Cast(_, _)
        | KernelRequest::Row(RowSpec::Fused { .. }) => {
            if let Some(collapsed) = CollapsedBroadcast::from_request(request) {
                push_prefix_candidates(&collapsed, most_tiles, &mut out);
            }
        }
        KernelRequest::Row(RowSpec::ReduceLast { numel, .. }) => {
            if *numel <= 1 {
                return out;
            }
            for chunk_rows in divisors(*numel) {
                if chunk_rows == *numel {
                    continue;
                }
                let total_steps = *numel / chunk_rows;
                for tiles in divisors(total_steps)
                    .into_iter()
                    .take_while(|&t| t <= most_tiles)
                {
                    let steps = total_steps / tiles;
                    out.push((
                        (tiles, steps, 0),
                        AieRunTiling::ReduceRows {
                            tiles,
                            steps,
                            chunk_rows,
                        },
                    ));
                }
            }
        }
        KernelRequest::Movement(spec) => match &spec.op {
            MovementOp::Copy { source, from } => {
                // 1. Pure broadcast / identity copy -> Prefix tiling.
                if let Some(collapsed) = CollapsedBroadcast::from_request(request) {
                    push_prefix_candidates(&collapsed, most_tiles, &mut out);
                }
                // 2. Single-axis slice -> Slice tiling.
                if let Some(geom) = SliceGeom::from_copy(source, &spec.out_shape, from) {
                    // Allow chunk_outer == outer (tiles=1, steps=1) so shim DMA reads only the sliced window.
                    for chunk_outer in divisors(geom.outer) {
                        let total_steps = geom.outer / chunk_outer;
                        for tiles in divisors(total_steps)
                            .into_iter()
                            .take_while(|&t| t <= most_tiles)
                        {
                            let steps = total_steps / tiles;
                            out.push((
                                (tiles, steps, 0),
                                AieRunTiling::Slice {
                                    tiles,
                                    steps,
                                    cut: SliceCut::Outer { chunk_outer },
                                },
                            ));
                            out.push((
                                (tiles, steps, 2),
                                AieRunTiling::Slice {
                                    tiles,
                                    steps,
                                    cut: SliceCut::AlignedOuter { chunk_outer },
                                },
                            ));
                        }
                    }
                    let row = geom.out_axis * geom.inner;
                    for chunk_row in divisors(row) {
                        let row_chunks = row / chunk_row;
                        for tiles in divisors(geom.outer)
                            .into_iter()
                            .take_while(|&t| t <= most_tiles)
                        {
                            let steps = (geom.outer / tiles) * row_chunks;
                            out.push((
                                (tiles, steps, 1),
                                AieRunTiling::Slice {
                                    tiles,
                                    steps,
                                    cut: SliceCut::Row { chunk_row },
                                },
                            ));
                        }
                        if geom.outer <= most_tiles {
                            for tiles_row in divisors(row_chunks)
                                .into_iter()
                                .skip(1)
                                .take_while(|&tr| geom.outer * tr <= most_tiles)
                            {
                                let tiles = geom.outer * tiles_row;
                                let steps = row_chunks / tiles_row;
                                out.push((
                                    (tiles, steps, 1),
                                    AieRunTiling::Slice {
                                        tiles,
                                        steps,
                                        cut: SliceCut::Row { chunk_row },
                                    },
                                ));
                            }
                        }
                    }
                }
                // 3. 2D block transpose -> Transpose2d tiling.
                if let Some(geom) = Transpose2dGeom::from_copy(source, &spec.out_shape, from) {
                    let max_block_elems = (tile_budget_bytes
                        / (2 * u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                        as usize;
                    let r_divs = divisors(geom.r);
                    let c_divs = divisors(geom.c);
                    for &br in &r_divs {
                        let rb = geom.r / br;
                        for &bc in &c_divs {
                            let Some(block_elems) =
                                br.checked_mul(bc).and_then(|v| v.checked_mul(geom.inner))
                            else {
                                continue;
                            };
                            if block_elems > max_block_elems {
                                continue;
                            }
                            let cb = geom.c / bc;
                            // Axis::Outer
                            if geom.outer > 1 {
                                for tiles in divisors(geom.outer)
                                    .into_iter()
                                    .take_while(|&t| t <= most_tiles)
                                {
                                    let steps = (geom.outer / tiles) * rb * cb;
                                    if tiles * steps > 1 {
                                        out.push((
                                            (tiles, steps, 0),
                                            AieRunTiling::Transpose2d {
                                                tiles,
                                                steps,
                                                axis: TransposeTileAxis::Outer,
                                                br,
                                                bc,
                                            },
                                        ));
                                    }
                                }
                            }
                            // Axis::Cols
                            for tiles in divisors(cb).into_iter().take_while(|&t| t <= most_tiles) {
                                let steps = geom.outer * (cb / tiles) * rb;
                                if tiles * steps > 1 {
                                    out.push((
                                        (tiles, steps, 1),
                                        AieRunTiling::Transpose2d {
                                            tiles,
                                            steps,
                                            axis: TransposeTileAxis::Cols,
                                            br,
                                            bc,
                                        },
                                    ));
                                }
                            }
                            // Axis::Rows
                            for tiles in divisors(rb).into_iter().take_while(|&t| t <= most_tiles) {
                                let steps = geom.outer * (rb / tiles) * cb;
                                if tiles * steps > 1 {
                                    out.push((
                                        (tiles, steps, 2),
                                        AieRunTiling::Transpose2d {
                                            tiles,
                                            steps,
                                            axis: TransposeTileAxis::Rows,
                                            br,
                                            bc,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            MovementOp::Gather {
                in_shape,
                axis,
                index_numel,
            } => {
                let outer: usize = in_shape[..*axis].iter().product();
                let axis_len = in_shape[*axis];
                let inner: usize = in_shape[*axis + 1..].iter().product();
                for (pref, extent, make) in [
                    (
                        0usize,
                        outer,
                        (|chunk| GatherCut::Outer { chunk }) as fn(usize) -> GatherCut,
                    ),
                    (1, *index_numel, |chunk| GatherCut::Index { chunk }),
                    (2, inner, |chunk| GatherCut::Inner { chunk }),
                ] {
                    if extent <= 1 {
                        continue;
                    }
                    for chunk in divisors(extent) {
                        if chunk == extent {
                            continue;
                        }
                        let total_steps = extent / chunk;
                        for tiles in divisors(total_steps)
                            .into_iter()
                            .take_while(|&t| t <= most_tiles)
                        {
                            let steps = total_steps / tiles;
                            out.push((
                                (tiles, steps, pref),
                                AieRunTiling::Gather {
                                    tiles,
                                    steps,
                                    cut: make(chunk),
                                },
                            ));
                        }
                    }
                }
                if inner > 1 && *index_numel > 1 {
                    for tiles in divisors(inner)
                        .into_iter()
                        .filter(|&t| t > 1 && t <= most_tiles)
                    {
                        let tile_i = inner / tiles;
                        for tile_l in divisors(*index_numel) {
                            if tile_l == *index_numel {
                                continue;
                            }
                            let steps = *index_numel / tile_l;
                            out.push((
                                (tiles, steps, 3),
                                AieRunTiling::Gather {
                                    tiles,
                                    steps,
                                    cut: GatherCut::InnerTilesIndexSteps { tile_i, tile_l },
                                },
                            ));
                        }
                    }
                }
                // GatherCut::Axis: split `inner` across tiles and stream `axis_len` in chunks of `chunk_v`.
                if axis_len > 1 {
                    let max_tile_elems = (tile_budget_bytes
                        / (u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                        as usize;
                    for tiles in divisors(inner).into_iter().take_while(|&t| t <= most_tiles) {
                        let tile_i = inner / tiles;
                        let out_elems = outer.saturating_mul(*index_numel).saturating_mul(tile_i);
                        if out_elems >= max_tile_elems {
                            continue;
                        }
                        let rem_table = max_tile_elems - out_elems;
                        for chunk_v in divisors(axis_len) {
                            if chunk_v == axis_len {
                                continue;
                            }
                            let table_elems = outer.saturating_mul(chunk_v).saturating_mul(tile_i);
                            if table_elems > rem_table {
                                continue;
                            }
                            let steps = axis_len / chunk_v;
                            out.push((
                                (tiles, steps, 4),
                                AieRunTiling::Gather {
                                    tiles,
                                    steps,
                                    cut: GatherCut::Axis { tile_i, chunk_v },
                                },
                            ));
                        }
                    }
                }
            }
            MovementOp::Concat { axis, inputs } => {
                let outer: usize = spec.out_shape[..*axis].iter().product();
                let inner: usize = spec.out_shape[*axis + 1..].iter().product();
                // Core-side concat along `outer` (only when `inputs.len() <= 2` can fit one tile's inputs).
                if inputs.len() <= 2 && outer > 1 {
                    for chunk_outer in divisors(outer) {
                        if chunk_outer == outer {
                            continue;
                        }
                        let total_steps = outer / chunk_outer;
                        for tiles in divisors(total_steps)
                            .into_iter()
                            .take_while(|&t| t <= most_tiles)
                        {
                            let steps = total_steps / tiles;
                            out.push((
                                (tiles, steps, 0),
                                AieRunTiling::Concat {
                                    tiles,
                                    steps,
                                    cut: ConcatCut::CoreOuter { chunk_outer },
                                },
                            ));
                        }
                    }
                }
                // Multi-tile disjoint-drain concat: 1 tile per input (works for any N >= 2).
                if inputs.len() >= 2 && inputs.len() <= most_tiles {
                    let max_chunk_elems = (tile_budget_bytes
                        / (2 * u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                        as usize;
                    let unit = (4 / out_elem_bytes.max(1)).max(1) as usize;
                    let mut per_input = Vec::with_capacity(inputs.len());
                    let mut max_steps = 1usize;
                    let mut ok = true;
                    for inp in inputs {
                        let total = outer * inp.shape[*axis] * inner;
                        // Largest divisor of `total` fitting tile SRAM and whole transfer units.
                        let best = divisors(total)
                            .into_iter()
                            .rev()
                            .find(|&c| c <= max_chunk_elems && c.is_multiple_of(unit));
                        let Some(chunk_elems) = best else {
                            ok = false;
                            break;
                        };
                        let steps_k = total / chunk_elems;
                        max_steps = max_steps.max(steps_k);
                        per_input.push(ConcatInputCut {
                            steps: steps_k,
                            chunk_elems,
                        });
                    }
                    if ok {
                        out.push((
                            (inputs.len(), max_steps, 1),
                            AieRunTiling::Concat {
                                tiles: inputs.len(),
                                steps: max_steps,
                                cut: ConcatCut::DisjointDrain { per_input },
                            },
                        ));
                    }
                }
            }
            MovementOp::UpdateSlice {
                update_shape,
                axis,
                index,
            } => {
                let outer: usize = spec.out_shape[..*axis].iter().product();
                let axis_len = spec.out_shape[*axis];
                let extent = update_shape[*axis];
                let inner: usize = spec.out_shape[*axis + 1..].iter().product();
                let runtime_index = matches!(index, UpdateIndex::Runtime);
                let tiles_per_group = if runtime_index { 3 } else { 1 };
                let max_groups = most_tiles / tiles_per_group;
                let max_chunk_elems = (tile_budget_bytes
                    / (3 * u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                    as usize;
                let o_divs = divisors(outer);
                let i_divs = divisors(inner);
                // 1. Uncut axis (`chunk_axis == axis_len`): zero scratch, arbitrary `(o, i)` grouping.
                for &chunk_outer in &o_divs {
                    let o_blocks = outer / chunk_outer;
                    for &chunk_inner in &i_divs {
                        let Some(elems) = chunk_outer
                            .checked_mul(axis_len)
                            .and_then(|v| v.checked_mul(chunk_inner))
                        else {
                            continue;
                        };
                        if elems > max_chunk_elems {
                            continue;
                        }
                        let i_blocks = inner / chunk_inner;
                        let total_steps = o_blocks * i_blocks;
                        // Group counts dividing `o_blocks`, or (when `o_blocks == 1`) dividing `i_blocks`.
                        let group_space = if o_blocks > 1 { o_blocks } else { i_blocks };
                        for groups in divisors(group_space)
                            .into_iter()
                            .take_while(|&g| g <= max_groups)
                        {
                            let steps = total_steps / groups;
                            let tiles = groups * tiles_per_group;
                            out.push((
                                (tiles, steps, 0),
                                AieRunTiling::UpdateSlice {
                                    groups,
                                    steps,
                                    chunk_outer,
                                    chunk_axis: axis_len,
                                    chunk_inner,
                                    runtime_index,
                                },
                            ));
                        }
                    }
                }
                // 2. Axis-streamed runtime update (`chunk_axis < axis_len`): each group owns one `(o, i)`
                // block, holds its `update` chunk across `a_blocks = axis_len / chunk_axis` steps, and
                // tracks `a_base` in a 1-word `I32` scratch cursor (needed when `axis_len` exceeds shim
                // loop bounds or tile SRAM, e.g. 1088+ KV cache positions).
                if runtime_index && axis_len > 1 {
                    let max_fifo_elems = (tile_budget_bytes
                        / (u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                        as usize;
                    let a_divs = divisors(axis_len);
                    for &chunk_outer in &o_divs {
                        let o_blocks = outer / chunk_outer;
                        for &chunk_inner in &i_divs {
                            let i_blocks = inner / chunk_inner;
                            let Some(groups) = o_blocks.checked_mul(i_blocks) else {
                                continue;
                            };
                            if groups == 0 || groups > max_groups {
                                continue;
                            }
                            let Some(upd_elems) = chunk_outer
                                .checked_mul(extent)
                                .and_then(|v| v.checked_mul(chunk_inner))
                            else {
                                continue;
                            };
                            if upd_elems >= max_fifo_elems {
                                continue;
                            }
                            for &chunk_axis in &a_divs {
                                if chunk_axis == axis_len {
                                    continue;
                                }
                                let Some(elems) = chunk_outer
                                    .checked_mul(chunk_axis)
                                    .and_then(|v| v.checked_mul(chunk_inner))
                                else {
                                    continue;
                                };
                                if elems > max_chunk_elems {
                                    continue;
                                }
                                let steps = axis_len / chunk_axis;
                                let tiles = groups * tiles_per_group;
                                out.push((
                                    (tiles, steps, 1),
                                    AieRunTiling::UpdateSlice {
                                        groups,
                                        steps,
                                        chunk_outer,
                                        chunk_axis,
                                        chunk_inner,
                                        runtime_index: true,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
            MovementOp::ScatterUpdate { .. } => {
                let pool_rows = *spec.out_shape.first().unwrap_or(&0);
                let inner: usize = spec.out_shape[1..].iter().product();
                if pool_rows > 0 && inner > 0 {
                    let max_groups = most_tiles / 3;
                    let max_chunk_elems = (tile_budget_bytes
                        / (3 * u64::from(AieLinkRecipe::FIFO_DEPTH) * out_elem_bytes.max(1)))
                        as usize;
                    for chunk_inner in divisors(inner) {
                        let Some(elems) = pool_rows.checked_mul(chunk_inner) else {
                            continue;
                        };
                        if elems > max_chunk_elems {
                            continue;
                        }
                        let i_blocks = inner / chunk_inner;
                        for groups in divisors(i_blocks)
                            .into_iter()
                            .take_while(|&g| g <= max_groups)
                        {
                            let steps = i_blocks / groups;
                            let tiles = groups * 3;
                            out.push((
                                (tiles, steps, 0),
                                AieRunTiling::ScatterUpdate {
                                    groups,
                                    steps,
                                    chunk_inner,
                                },
                            ));
                        }
                    }
                }
            }
            _ => {}
        },
        KernelRequest::GreedyPick(spec) => {
            if spec.rows > 1 {
                for chunk_rows in divisors(spec.rows) {
                    if chunk_rows == spec.rows {
                        continue;
                    }
                    let total_steps = spec.rows / chunk_rows;
                    for tiles in divisors(total_steps)
                        .into_iter()
                        .take_while(|&t| t <= most_tiles)
                    {
                        let steps = total_steps / tiles;
                        out.push((
                            (tiles, steps, 0),
                            AieRunTiling::GreedyPick {
                                tiles,
                                steps,
                                cut: GreedyPickCut::Rows { chunk_rows },
                            },
                        ));
                    }
                }
            }
            if spec.vocab > 1 {
                let fifo_depth = u64::from(AieLinkRecipe::FIFO_DEPTH);
                let scratch_bytes = (GREEDY_PICK_SCRATCH_WORDS as u64).saturating_mul(4);
                for tiles in divisors(spec.rows)
                    .into_iter()
                    .take_while(|&t| t <= most_tiles)
                {
                    let rows_per_tile = spec.rows / tiles;
                    let out_bytes = (rows_per_tile as u64)
                        .saturating_mul(2)
                        .saturating_mul(4)
                        .saturating_mul(fifo_depth);
                    let fixed_bytes = out_bytes.saturating_add(scratch_bytes);
                    if fixed_bytes >= tile_budget_bytes {
                        continue;
                    }
                    let max_chunk_v =
                        ((tile_budget_bytes - fixed_bytes) / (4 * fifo_depth)) as usize;
                    for chunk_v in divisors(spec.vocab) {
                        if chunk_v == spec.vocab || chunk_v > max_chunk_v {
                            continue;
                        }
                        let v_steps = spec.vocab / chunk_v;
                        let Some(steps) = rows_per_tile.checked_mul(v_steps) else {
                            continue;
                        };
                        out.push((
                            (tiles, steps, 1),
                            AieRunTiling::GreedyPick {
                                tiles,
                                steps,
                                cut: GreedyPickCut::Vocab { chunk_v },
                            },
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    out.sort_unstable_by_key(|(key, _)| *key);
    out
}
