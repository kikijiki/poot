//! Cutting non-contraction AIE equations (elementwise, cast, reduce, fused row/norm, broadcast, slice,
//! transpose, concat, gather, and dynamic slice update) into compute tiles and runs per tile
//! (POOT-1730, POOT-1724).
//!
//! Like [`super::choose_tiling`] for contractions, candidate cuts are judged against
//! [`super::validate_region_recipe`] on the exact [`AieLinkRecipe`] they will link with: fewest tiles first,
//! then fewest runs per tile (largest chunk). An equation whose whole tensors fit one tile (and whose input
//! count fits `tile_input_channels`) stays uncut so packaging can chain it with neighboring equations inside
//! one region.

mod candidates;

use poot_graph_plan::Capability;
use poot_kernelgen::{
    AieRunTiling, CollapsedBroadcast, ConcatCut, GREEDY_PICK_SCRATCH_WORDS, GatherCut,
    GreedyPickCut, KernelRequest, MovementOp, RowSpec, SerializedBinding, SliceCut, SliceGeom,
    Transpose2dGeom, TransposeTileAxis,
};
use poot_npu_artifacts::{AieAbiMismatch, AieBinding, AieLimitRefusal, AieShapeAbi};
use poot_target::{AieCaps, AieElement, AieTargetId, ArgAccess, Queried};

use crate::aie_recipe::{
    AieFifo, AieLinkRecipe, AieScratch, AieTile, DmaWindow, FifoEnd, busiest_tile_bytes,
};

use self::candidates::{candidates, run_core_work};
use super::{binding_element, validate_recipe_tile_local, validate_region_recipe, within};

/// How one port of a tiled equation is delivered between its host binding and the `tiles` compute tiles.
enum PortDelivery {
    /// One FIFO broadcast on-chip from the host to port `port` of every compute tile.
    Shared {
        window: DmaWindow,
        elements: u64,
        per_run: u32,
    },
    /// One FIFO per compute tile `t` in `0..tiles`.
    PerTile {
        windows: Vec<DmaWindow>,
        elements: u64,
        per_run: u32,
    },
}

/// Collapse a list of `(size, stride)` loops (outermost first) into the 4-loop [`DmaWindow`] form:
/// drops unit loops, merges adjacent contiguous or adjacent zero-stride loops, rejects inner zero strides or
/// more than four remaining loops, and keeps an outermost zero-stride repeat in `sizes[0]`.
fn simplify_loops(raw: &[(u64, u64)]) -> Option<([u64; 4], [u64; 4])> {
    let mut rev: Vec<(u64, u64)> = Vec::new();
    for &(size, stride) in raw.iter().rev() {
        if size == 1 {
            continue;
        }
        if let Some(inner) = rev.last_mut() {
            if stride == 0 && inner.1 == 0 {
                inner.0 = inner.0.checked_mul(size)?;
                continue;
            }
            if inner.1 > 0 && inner.0.checked_mul(inner.1) == Some(stride) {
                inner.0 = inner.0.checked_mul(size)?;
                continue;
            }
        }
        rev.push((size, stride));
    }
    rev.reverse();
    if rev.len() > 4 {
        return None;
    }
    if rev.len() > 1 && rev[1..].iter().any(|&(_, stride)| stride == 0) {
        return None;
    }
    let mut sizes = [1u64; 4];
    let mut strides = [0u64; 4];
    if rev.is_empty() {
        strides[3] = 1;
        return Some((sizes, strides));
    }
    if rev[0].1 == 0 {
        sizes[0] = rev[0].0;
        strides[0] = 0;
        let inner = &rev[1..];
        let start = 4 - inner.len();
        for (i, &(size, stride)) in inner.iter().enumerate() {
            sizes[start + i] = size;
            strides[start + i] = stride;
        }
    } else {
        let start = 4 - rev.len();
        for (i, &(size, stride)) in rev.iter().enumerate() {
            sizes[start + i] = size;
            strides[start + i] = stride;
        }
    }
    Some((sizes, strides))
}

/// Build the per-port delivery plan (read ports then the one written port) for a `Prefix` tiling.
fn prefix_ports(
    collapsed: &CollapsedBroadcast,
    split_axis: usize,
    chunk: usize,
    tiles: usize,
    steps: usize,
) -> Option<Vec<PortDelivery>> {
    let r = collapsed.dims.len();
    let axis_extent = *collapsed.dims.get(split_axis)?;
    if chunk == 0 || chunk >= axis_extent || !axis_extent.is_multiple_of(chunk) {
        return None;
    }
    let outer_s = axis_extent / chunk;
    let iter0 = if split_axis == 0 {
        outer_s
    } else {
        collapsed.dims[0]
    };
    if tiles == 0 || !iter0.is_multiple_of(tiles) {
        return None;
    }
    let total_steps = collapsed.dims[..split_axis]
        .iter()
        .try_fold(outer_s, |acc, &d| acc.checked_mul(d))?;
    if total_steps != tiles.checked_mul(steps)? {
        return None;
    }
    let iter0_per_tile = iter0 / tiles;
    let steps_u32 = u32::try_from(steps).ok()?;

    let mut ports = Vec::with_capacity(collapsed.present.len() + 1);
    for (p, flags) in collapsed.present.iter().enumerate() {
        let mut l_stride = vec![0usize; r];
        let mut running = collapsed.inner_elems[p];
        for d in (0..r).rev() {
            l_stride[d] = running;
            if flags[d] {
                running = running.checked_mul(collapsed.dims[d])?;
            }
        }
        let tile_elems =
            (if flags[split_axis] { chunk } else { 1 }).checked_mul(l_stride[split_axis])? as u64;
        let varies_on_outer0 = flags[0];
        let outer0_stride = if split_axis == 0 {
            chunk.checked_mul(l_stride[0])?
        } else {
            l_stride[0]
        };

        let mut outer_loops: Vec<(u64, u64)> = Vec::with_capacity(split_axis + 2);
        outer_loops.push((
            iter0_per_tile as u64,
            if varies_on_outer0 {
                outer0_stride as u64
            } else {
                0
            },
        ));
        for d in 1..split_axis {
            outer_loops.push((
                collapsed.dims[d] as u64,
                if flags[d] { l_stride[d] as u64 } else { 0 },
            ));
        }
        if split_axis > 0 {
            outer_loops.push((
                outer_s as u64,
                if flags[split_axis] {
                    chunk.checked_mul(l_stride[split_axis])? as u64
                } else {
                    0
                },
            ));
        }

        // If no non-unit outer loop advances this operand on a tile, hold one buffer for all steps.
        let tile_held = !outer_loops
            .iter()
            .any(|&(size, stride)| size > 1 && stride > 0);
        let (per_run, sizes, strides) = if tile_held {
            (1u32, [1, 1, 1, tile_elems], [0, 0, 0, 1])
        } else {
            outer_loops.push((tile_elems, 1));
            let (sizes, strides) = simplify_loops(&outer_loops)?;
            (steps_u32, sizes, strides)
        };

        if !varies_on_outer0 || tiles == 1 {
            ports.push(PortDelivery::Shared {
                window: DmaWindow {
                    offset: 0,
                    sizes,
                    strides,
                },
                elements: tile_elems,
                per_run,
            });
        } else {
            let tile_step = iter0_per_tile.checked_mul(outer0_stride)? as u64;
            let windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * tile_step,
                    sizes,
                    strides,
                })
                .collect();
            ports.push(PortDelivery::PerTile {
                windows,
                elements: tile_elems,
                per_run,
            });
        }
    }

    let suffix_elems = collapsed.dims[split_axis + 1..]
        .iter()
        .try_fold(collapsed.out_inner_elems, |acc, &d| acc.checked_mul(d))?;
    let tile_out_elems = chunk.checked_mul(suffix_elems)? as u64;
    let out_per_tile = (steps as u64).checked_mul(tile_out_elems)?;
    let out_windows = (0..tiles)
        .map(|t| DmaWindow {
            offset: t as u64 * out_per_tile,
            sizes: [1, 1, 1, out_per_tile],
            strides: [0, 0, 0, 1],
        })
        .collect();
    ports.push(PortDelivery::PerTile {
        windows: out_windows,
        elements: tile_out_elems,
        per_run: steps_u32,
    });
    Some(ports)
}

/// Build the per-port delivery plan for a `ReduceRows` tiling.
fn reduce_ports(
    cols: usize,
    rows: usize,
    tiles: usize,
    steps: usize,
    chunk_rows: usize,
) -> Option<Vec<PortDelivery>> {
    if tiles == 0
        || steps == 0
        || chunk_rows == 0
        || tiles.checked_mul(steps)?.checked_mul(chunk_rows)? != rows
    {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;
    let in_elems = (chunk_rows as u64).checked_mul(cols as u64)?;
    let in_per_tile = (steps as u64).checked_mul(in_elems)?;
    let out_elems = chunk_rows as u64;
    let out_per_tile = (steps as u64).checked_mul(out_elems)?;
    let in_windows = (0..tiles)
        .map(|t| DmaWindow {
            offset: t as u64 * in_per_tile,
            sizes: [1, 1, 1, in_per_tile],
            strides: [0, 0, 0, 1],
        })
        .collect();
    let out_windows = (0..tiles)
        .map(|t| DmaWindow {
            offset: t as u64 * out_per_tile,
            sizes: [1, 1, 1, out_per_tile],
            strides: [0, 0, 0, 1],
        })
        .collect();
    Some(vec![
        PortDelivery::PerTile {
            windows: in_windows,
            elements: in_elems,
            per_run: steps_u32,
        },
        PortDelivery::PerTile {
            windows: out_windows,
            elements: out_elems,
            per_run: steps_u32,
        },
    ])
}

/// Build the per-port delivery plan (and optional scratch) for a `GreedyPick` tiling.
fn greedy_pick_ports(
    rows: usize,
    vocab: usize,
    tiles: usize,
    steps: usize,
    cut: GreedyPickCut,
) -> Option<(Vec<PortDelivery>, Vec<AieScratch>)> {
    if tiles == 0 || steps == 0 {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;
    match cut {
        GreedyPickCut::Rows { chunk_rows } => {
            if chunk_rows == 0 || tiles.checked_mul(steps)?.checked_mul(chunk_rows)? != rows {
                return None;
            }
            let in_elems = (chunk_rows as u64).checked_mul(vocab as u64)?;
            let in_per_tile = (steps as u64).checked_mul(in_elems)?;
            let out_elems = (chunk_rows as u64).checked_mul(2)?;
            let out_per_tile = (steps as u64).checked_mul(out_elems)?;
            let in_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * in_per_tile,
                    sizes: [1, 1, 1, in_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            let out_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * out_per_tile,
                    sizes: [1, 1, 1, out_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: in_windows,
                        elements: in_elems,
                        per_run: steps_u32,
                    },
                    PortDelivery::PerTile {
                        windows: out_windows,
                        elements: out_elems,
                        per_run: steps_u32,
                    },
                ],
                Vec::new(),
            ))
        }
        GreedyPickCut::Vocab { chunk_v } => {
            if chunk_v == 0
                || chunk_v >= vocab
                || steps <= 1
                || !rows.is_multiple_of(tiles)
                || !vocab.is_multiple_of(chunk_v)
            {
                return None;
            }
            let rows_per_tile = rows / tiles;
            let v_steps = vocab / chunk_v;
            if rows_per_tile.checked_mul(v_steps)? != steps {
                return None;
            }
            let in_elems = chunk_v as u64;
            let in_per_tile = (rows_per_tile as u64).checked_mul(vocab as u64)?;
            let out_elems = (rows_per_tile as u64).checked_mul(2)?;
            let in_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * in_per_tile,
                    sizes: [1, 1, 1, in_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            let out_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * out_elems,
                    sizes: [1, 1, 1, out_elems],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: in_windows,
                        elements: in_elems,
                        per_run: steps_u32,
                    },
                    PortDelivery::PerTile {
                        windows: out_windows,
                        elements: out_elems,
                        per_run: 1,
                    },
                ],
                vec![AieScratch {
                    elements: GREEDY_PICK_SCRATCH_WORDS as u64,
                    element: AieElement::I32,
                }],
            ))
        }
    }
}

/// Build the per-port delivery plan for a `Gather` tiling (table, index, output).
/// Returns `(ports, scratch)` where `scratch` is non-empty for `GatherCut::Axis`.
fn gather_ports(
    in_shape: &[usize],
    axis: usize,
    index_numel: usize,
    tiles: usize,
    steps: usize,
    cut: GatherCut,
) -> Option<(Vec<PortDelivery>, Vec<AieScratch>)> {
    if tiles == 0 || steps == 0 {
        return None;
    }
    let outer: usize = in_shape[..axis].iter().product();
    let axis_len = in_shape[axis];
    let inner: usize = in_shape[axis + 1..].iter().product();
    let steps_u32 = u32::try_from(steps).ok()?;
    let (o, v, i, l) = (
        outer as u64,
        axis_len as u64,
        inner as u64,
        index_numel as u64,
    );

    match cut {
        GatherCut::Outer { chunk } => {
            if chunk == 0 || tiles.checked_mul(steps)?.checked_mul(chunk)? != outer {
                return None;
            }
            let c = chunk as u64;
            let table_elems = c.checked_mul(v)?.checked_mul(i)?;
            let table_per_tile = (steps as u64).checked_mul(table_elems)?;
            let out_elems = c.checked_mul(l)?.checked_mul(i)?;
            let out_per_tile = (steps as u64).checked_mul(out_elems)?;
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * table_per_tile,
                                sizes: [1, 1, 1, table_per_tile],
                                strides: [0, 0, 0, 1],
                            })
                            .collect(),
                        elements: table_elems,
                        per_run: steps_u32,
                    },
                    PortDelivery::Shared {
                        window: DmaWindow::whole(l),
                        elements: l,
                        per_run: 1,
                    },
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * out_per_tile,
                                sizes: [1, 1, 1, out_per_tile],
                                strides: [0, 0, 0, 1],
                            })
                            .collect(),
                        elements: out_elems,
                        per_run: steps_u32,
                    },
                ],
                Vec::new(),
            ))
        }
        GatherCut::Index { chunk } => {
            if chunk == 0 || tiles.checked_mul(steps)?.checked_mul(chunk)? != index_numel {
                return None;
            }
            let c = chunk as u64;
            let table_elems = o.checked_mul(v)?.checked_mul(i)?;
            let idx_per_tile = (steps as u64).checked_mul(c)?;
            let out_elems = o.checked_mul(c)?.checked_mul(i)?;
            let out_windows = (0..tiles)
                .map(|t| {
                    let offset = t as u64 * idx_per_tile * i;
                    if o == 1 {
                        DmaWindow {
                            offset,
                            sizes: [1, 1, 1, (steps as u64) * out_elems],
                            strides: [0, 0, 0, 1],
                        }
                    } else {
                        DmaWindow {
                            offset,
                            sizes: [1, steps as u64, o, c * i],
                            strides: [0, c * i, l * i, 1],
                        }
                    }
                })
                .collect();
            Some((
                vec![
                    PortDelivery::Shared {
                        window: DmaWindow::whole(table_elems),
                        elements: table_elems,
                        per_run: 1,
                    },
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * idx_per_tile,
                                sizes: [1, 1, 1, idx_per_tile],
                                strides: [0, 0, 0, 1],
                            })
                            .collect(),
                        elements: c,
                        per_run: steps_u32,
                    },
                    PortDelivery::PerTile {
                        windows: out_windows,
                        elements: out_elems,
                        per_run: steps_u32,
                    },
                ],
                Vec::new(),
            ))
        }
        GatherCut::Inner { chunk } => {
            if chunk == 0 || tiles.checked_mul(steps)?.checked_mul(chunk)? != inner {
                return None;
            }
            let c = chunk as u64;
            let table_elems = o.checked_mul(v)?.checked_mul(c)?;
            let out_elems = o.checked_mul(l)?.checked_mul(c)?;
            let per_tile_cols = (steps as u64).checked_mul(c)?;
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * per_tile_cols,
                                sizes: [1, steps as u64, o * v, c],
                                strides: [0, c, i, 1],
                            })
                            .collect(),
                        elements: table_elems,
                        per_run: steps_u32,
                    },
                    PortDelivery::Shared {
                        window: DmaWindow::whole(l),
                        elements: l,
                        per_run: 1,
                    },
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * per_tile_cols,
                                sizes: [1, steps as u64, o * l, c],
                                strides: [0, c, i, 1],
                            })
                            .collect(),
                        elements: out_elems,
                        per_run: steps_u32,
                    },
                ],
                Vec::new(),
            ))
        }
        GatherCut::InnerTilesIndexSteps { tile_i, tile_l } => {
            if tile_i == 0
                || tile_l == 0
                || tiles.checked_mul(tile_i)? != inner
                || steps.checked_mul(tile_l)? != index_numel
            {
                return None;
            }
            let (ti, tl) = (tile_i as u64, tile_l as u64);
            let table_elems = o.checked_mul(v)?.checked_mul(ti)?;
            let out_elems = o.checked_mul(tl)?.checked_mul(ti)?;
            let out_windows = (0..tiles)
                .map(|t| {
                    let offset = t as u64 * ti;
                    if o == 1 {
                        DmaWindow {
                            offset,
                            sizes: [1, 1, l, ti],
                            strides: [0, 0, i, 1],
                        }
                    } else {
                        DmaWindow {
                            offset,
                            sizes: [steps as u64, o, tl, ti],
                            strides: [tl * i, l * i, i, 1],
                        }
                    }
                })
                .collect();
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: (0..tiles)
                            .map(|t| DmaWindow {
                                offset: t as u64 * ti,
                                sizes: [1, 1, o * v, ti],
                                strides: [0, 0, i, 1],
                            })
                            .collect(),
                        elements: table_elems,
                        per_run: 1,
                    },
                    PortDelivery::Shared {
                        window: DmaWindow::whole(l),
                        elements: tl,
                        per_run: steps_u32,
                    },
                    PortDelivery::PerTile {
                        windows: out_windows,
                        elements: out_elems,
                        per_run: steps_u32,
                    },
                ],
                Vec::new(),
            ))
        }
        GatherCut::Axis { tile_i, chunk_v } => {
            if tile_i == 0
                || chunk_v == 0
                || steps <= 1
                || tiles.checked_mul(tile_i)? != inner
                || steps.checked_mul(chunk_v)? != axis_len
            {
                return None;
            }
            let (ti, cv) = (tile_i as u64, chunk_v as u64);
            let table_elems = o.checked_mul(cv)?.checked_mul(ti)?;
            let out_elems = o.checked_mul(l)?.checked_mul(ti)?;
            let table_windows = (0..tiles)
                .map(|t| {
                    let offset = t as u64 * ti;
                    if o == 1 {
                        DmaWindow {
                            offset,
                            sizes: [1, 1, v, ti],
                            strides: [0, 0, i, 1],
                        }
                    } else {
                        DmaWindow {
                            offset,
                            sizes: [steps as u64, o, cv, ti],
                            strides: [cv * i, v * i, i, 1],
                        }
                    }
                })
                .collect();
            let out_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * ti,
                    sizes: [1, 1, o * l, ti],
                    strides: [0, 0, i, 1],
                })
                .collect();
            Some((
                vec![
                    PortDelivery::PerTile {
                        windows: table_windows,
                        elements: table_elems,
                        per_run: steps_u32,
                    },
                    PortDelivery::Shared {
                        window: DmaWindow::whole(l),
                        elements: l,
                        per_run: 1,
                    },
                    PortDelivery::PerTile {
                        windows: out_windows,
                        elements: out_elems,
                        per_run: 1,
                    },
                ],
                vec![AieScratch {
                    elements: 1,
                    element: AieElement::I32,
                }],
            ))
        }
    }
}

/// Build the per-port delivery plan for a `Slice` tiling (input, output).
fn slice_ports(
    geom: SliceGeom,
    tiles: usize,
    steps: usize,
    cut: SliceCut,
) -> Option<Vec<PortDelivery>> {
    if tiles == 0 || steps == 0 {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;
    let in_row = (geom.in_axis as u64).checked_mul(geom.inner as u64)?;
    let out_row = (geom.out_axis as u64).checked_mul(geom.inner as u64)?;
    let base_off = (geom.start as u64).checked_mul(geom.inner as u64)?;

    match cut {
        SliceCut::Outer { chunk_outer } => {
            if chunk_outer == 0 || tiles.checked_mul(steps)?.checked_mul(chunk_outer)? != geom.outer
            {
                return None;
            }
            let outer_per_tile = (steps as u64).checked_mul(chunk_outer as u64)?;
            let elems = (chunk_outer as u64).checked_mul(out_row)?;
            let out_per_tile = outer_per_tile.checked_mul(out_row)?;
            let (in_sizes, in_strides) = simplify_loops(&[(outer_per_tile, in_row), (out_row, 1)])?;
            let in_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: (t as u64) * outer_per_tile * in_row + base_off,
                    sizes: in_sizes,
                    strides: in_strides,
                })
                .collect();
            let out_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: (t as u64) * out_per_tile,
                    sizes: [1, 1, 1, out_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            Some(vec![
                PortDelivery::PerTile {
                    windows: in_windows,
                    elements: elems,
                    per_run: steps_u32,
                },
                PortDelivery::PerTile {
                    windows: out_windows,
                    elements: elems,
                    per_run: steps_u32,
                },
            ])
        }
        SliceCut::Row { chunk_row } => {
            if geom.outer != 1
                || chunk_row == 0
                || tiles.checked_mul(steps)?.checked_mul(chunk_row)? != (out_row as usize)
            {
                return None;
            }
            let row_per_tile = (steps as u64).checked_mul(chunk_row as u64)?;
            let in_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: base_off + (t as u64) * row_per_tile,
                    sizes: [1, 1, 1, row_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            let out_windows = (0..tiles)
                .map(|t| DmaWindow {
                    offset: (t as u64) * row_per_tile,
                    sizes: [1, 1, 1, row_per_tile],
                    strides: [0, 0, 0, 1],
                })
                .collect();
            Some(vec![
                PortDelivery::PerTile {
                    windows: in_windows,
                    elements: chunk_row as u64,
                    per_run: steps_u32,
                },
                PortDelivery::PerTile {
                    windows: out_windows,
                    elements: chunk_row as u64,
                    per_run: steps_u32,
                },
            ])
        }
        SliceCut::AlignedOuter { chunk_outer } => {
            if chunk_outer == 0 || tiles.checked_mul(steps)?.checked_mul(chunk_outer)? != geom.outer
            {
                return None;
            }
            let outer_per_tile = (steps as u64).checked_mul(chunk_outer as u64)?;
            let in_elems = (chunk_outer as u64).checked_mul(in_row)?;
            let out_elems = (chunk_outer as u64).checked_mul(out_row)?;
            let in_per_tile = outer_per_tile.checked_mul(in_row)?;
            let out_per_tile = outer_per_tile.checked_mul(out_row)?;
            Some(vec![
                PortDelivery::PerTile {
                    windows: (0..tiles)
                        .map(|t| DmaWindow {
                            offset: (t as u64) * in_per_tile,
                            sizes: [1, 1, 1, in_per_tile],
                            strides: [0, 0, 0, 1],
                        })
                        .collect(),
                    elements: in_elems,
                    per_run: steps_u32,
                },
                PortDelivery::PerTile {
                    windows: (0..tiles)
                        .map(|t| DmaWindow {
                            offset: (t as u64) * out_per_tile,
                            sizes: [1, 1, 1, out_per_tile],
                            strides: [0, 0, 0, 1],
                        })
                        .collect(),
                    elements: out_elems,
                    per_run: steps_u32,
                },
            ])
        }
    }
}

/// Build the per-port delivery plan for a `Transpose2d` tiling (input, output).
fn transpose2d_ports(
    geom: Transpose2dGeom,
    tiles: usize,
    steps: usize,
    axis: TransposeTileAxis,
    br: usize,
    bc: usize,
) -> Option<Vec<PortDelivery>> {
    if tiles == 0
        || steps == 0
        || br == 0
        || bc == 0
        || !geom.r.is_multiple_of(br)
        || !geom.c.is_multiple_of(bc)
    {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;
    let (o, r, c, inner) = (
        geom.outer as u64,
        geom.r as u64,
        geom.c as u64,
        geom.inner as u64,
    );
    let (br_u, bc_u) = (br as u64, bc as u64);
    let rb = r / br_u;
    let cb = c / bc_u;
    let in_row = c.checked_mul(inner)?;
    let out_row = r.checked_mul(inner)?;
    let mat = r.checked_mul(in_row)?;
    let tile_elems = br_u.checked_mul(bc_u)?.checked_mul(inner)?;

    let (in_windows, out_windows): (Vec<DmaWindow>, Vec<DmaWindow>) = match axis {
        TransposeTileAxis::Outer => {
            if !geom.outer.is_multiple_of(tiles) {
                return None;
            }
            let o_t = o / tiles as u64;
            if o_t.checked_mul(rb)?.checked_mul(cb)? != steps as u64 {
                return None;
            }
            let (in_sizes, in_strides) = simplify_loops(&[
                (o_t, mat),
                (rb, br_u * in_row),
                (cb, bc_u * inner),
                (br_u, in_row),
                (bc_u * inner, 1),
            ])?;
            let (out_sizes, out_strides) = simplify_loops(&[
                (o_t, mat),
                (rb, br_u * inner),
                (cb, bc_u * out_row),
                (bc_u, out_row),
                (br_u * inner, 1),
            ])?;
            let in_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * o_t * mat,
                    sizes: in_sizes,
                    strides: in_strides,
                })
                .collect();
            let out_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * o_t * mat,
                    sizes: out_sizes,
                    strides: out_strides,
                })
                .collect();
            (in_w, out_w)
        }
        TransposeTileAxis::Cols => {
            if !(cb as usize).is_multiple_of(tiles) {
                return None;
            }
            let cb_t = cb / tiles as u64;
            if o.checked_mul(cb_t)?.checked_mul(rb)? != steps as u64 {
                return None;
            }
            let (in_sizes, in_strides) = simplify_loops(&[
                (o, mat),
                (cb_t, bc_u * inner),
                (rb, br_u * in_row),
                (br_u, in_row),
                (bc_u * inner, 1),
            ])?;
            let (out_sizes, out_strides) = simplify_loops(&[
                (o, mat),
                (cb_t, bc_u * out_row),
                (rb, br_u * inner),
                (bc_u, out_row),
                (br_u * inner, 1),
            ])?;
            let in_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * cb_t * bc_u * inner,
                    sizes: in_sizes,
                    strides: in_strides,
                })
                .collect();
            let out_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * cb_t * bc_u * out_row,
                    sizes: out_sizes,
                    strides: out_strides,
                })
                .collect();
            (in_w, out_w)
        }
        TransposeTileAxis::Rows => {
            if !(rb as usize).is_multiple_of(tiles) {
                return None;
            }
            let rb_t = rb / tiles as u64;
            if o.checked_mul(rb_t)?.checked_mul(cb)? != steps as u64 {
                return None;
            }
            let (in_sizes, in_strides) = simplify_loops(&[
                (o, mat),
                (rb_t, br_u * in_row),
                (cb, bc_u * inner),
                (br_u, in_row),
                (bc_u * inner, 1),
            ])?;
            let (out_sizes, out_strides) = simplify_loops(&[
                (o, mat),
                (rb_t, br_u * inner),
                (cb, bc_u * out_row),
                (bc_u, out_row),
                (br_u * inner, 1),
            ])?;
            let in_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * rb_t * br_u * in_row,
                    sizes: in_sizes,
                    strides: in_strides,
                })
                .collect();
            let out_w = (0..tiles)
                .map(|t| DmaWindow {
                    offset: t as u64 * rb_t * br_u * inner,
                    sizes: out_sizes,
                    strides: out_strides,
                })
                .collect();
            (in_w, out_w)
        }
    };

    Some(vec![
        PortDelivery::PerTile {
            windows: in_windows,
            elements: tile_elems,
            per_run: steps_u32,
        },
        PortDelivery::PerTile {
            windows: out_windows,
            elements: tile_elems,
            per_run: steps_u32,
        },
    ])
}

/// Parameters for [`concat_fifos`].
struct ConcatFifoPlan<'a> {
    out_shape: &'a [usize],
    axis: usize,
    input_axis_extents: &'a [usize],
    element: AieElement,
    read_hosts: &'a [usize],
    write_host: usize,
    tiles: usize,
    steps: usize,
    cut: &'a ConcatCut,
}

/// Build `(tiles, fifos)` for a `Concat` tiling.
fn concat_fifos(plan: &ConcatFifoPlan<'_>) -> Option<(Vec<AieTile>, Vec<AieFifo>)> {
    let ConcatFifoPlan {
        out_shape,
        axis,
        input_axis_extents,
        element,
        read_hosts,
        write_host,
        tiles,
        steps,
        cut,
    } = *plan;
    let outer: usize = out_shape[..axis].iter().product();
    let out_axis = out_shape[axis];
    let inner: usize = out_shape[axis + 1..].iter().product();
    match cut {
        ConcatCut::CoreOuter { chunk_outer } => {
            if tiles == 0
                || steps == 0
                || *chunk_outer == 0
                || tiles.checked_mul(steps)?.checked_mul(*chunk_outer)? != outer
            {
                return None;
            }
            let steps_u32 = u32::try_from(steps).ok()?;
            let outer_per_tile = (steps as u64).checked_mul(*chunk_outer as u64)?;
            let mut ports = Vec::with_capacity(input_axis_extents.len() + 1);
            for &a_k in input_axis_extents {
                let row_k = (a_k as u64).checked_mul(inner as u64)?;
                let elems = (*chunk_outer as u64).checked_mul(row_k)?;
                let per_tile = outer_per_tile.checked_mul(row_k)?;
                ports.push(PortDelivery::PerTile {
                    windows: (0..tiles)
                        .map(|t| DmaWindow {
                            offset: t as u64 * per_tile,
                            sizes: [1, 1, 1, per_tile],
                            strides: [0, 0, 0, 1],
                        })
                        .collect(),
                    elements: elems,
                    per_run: steps_u32,
                });
            }
            let out_row = (out_axis as u64).checked_mul(inner as u64)?;
            let out_elems = (*chunk_outer as u64).checked_mul(out_row)?;
            let out_per_tile = outer_per_tile.checked_mul(out_row)?;
            ports.push(PortDelivery::PerTile {
                windows: (0..tiles)
                    .map(|t| DmaWindow {
                        offset: t as u64 * out_per_tile,
                        sizes: [1, 1, 1, out_per_tile],
                        strides: [0, 0, 0, 1],
                    })
                    .collect(),
                elements: out_elems,
                per_run: steps_u32,
            });
            let elements = vec![element; input_axis_extents.len() + 1];
            Some(assemble_fifos(
                ports,
                &elements,
                read_hosts,
                write_host,
                tiles,
                steps_u32,
                &[],
            ))
        }
        ConcatCut::DisjointDrain { per_input } => {
            if tiles != input_axis_extents.len()
                || per_input.len() != input_axis_extents.len()
                || read_hosts.len() != input_axis_extents.len()
            {
                return None;
            }
            let out_row = (out_axis as u64).checked_mul(inner as u64)?;
            let mut placed = Vec::with_capacity(tiles);
            let mut fifos = Vec::with_capacity(tiles * 2);
            let mut axis_prefix = 0u64;
            for (k, (&a_k, cut_k)) in input_axis_extents.iter().zip(per_input).enumerate() {
                let row_k = (a_k as u64).checked_mul(inner as u64)?;
                let total_k = (outer as u64).checked_mul(row_k)?;
                if cut_k.steps == 0
                    || cut_k.chunk_elems == 0
                    || (cut_k.steps as u64).checked_mul(cut_k.chunk_elems as u64)? != total_k
                {
                    return None;
                }
                let steps_u32 = u32::try_from(cut_k.steps).ok()?;
                let (out_sizes, out_strides) =
                    simplify_loops(&[(outer as u64, out_row), (row_k, 1)])?;
                let in_fifo = fifos.len();
                fifos.push(AieFifo {
                    producer: FifoEnd::Host {
                        binding: read_hosts[k],
                        window: DmaWindow::whole(total_k),
                    },
                    consumers: vec![FifoEnd::Tile { tile: k, port: 0 }],
                    depth: AieLinkRecipe::FIFO_DEPTH,
                    elements: cut_k.chunk_elems as u64,
                    per_run: steps_u32,
                    element,
                });
                let out_fifo = fifos.len();
                fifos.push(AieFifo {
                    producer: FifoEnd::Tile { tile: k, port: 1 },
                    consumers: vec![FifoEnd::Host {
                        binding: write_host,
                        window: DmaWindow {
                            offset: axis_prefix.checked_mul(inner as u64)?,
                            sizes: out_sizes,
                            strides: out_strides,
                        },
                    }],
                    depth: AieLinkRecipe::FIFO_DEPTH,
                    elements: cut_k.chunk_elems as u64,
                    per_run: steps_u32,
                    element,
                });
                placed.push(AieTile {
                    ports: vec![in_fifo, out_fifo],
                    steps: steps_u32,
                    scratch: Vec::new(),
                });
                axis_prefix = axis_prefix.checked_add(a_k as u64)?;
            }
            Some((placed, fifos))
        }
    }
}

/// Parameters for [`update_slice_fifos`].
struct UpdateSliceFifoPlan<'a> {
    out_shape: &'a [usize],
    update_shape: &'a [usize],
    axis: usize,
    out_elem: AieElement,
    upd_elem: AieElement,
    read_hosts: &'a [usize],
    write_host: usize,
    groups: usize,
    steps: usize,
    chunk_outer: usize,
    chunk_inner: usize,
    runtime_index: bool,
}

/// Build `(tiles, fifos)` for an `UpdateSlice` tiling (static 1-tile/group or runtime 3-tile/group).
fn update_slice_fifos(plan: &UpdateSliceFifoPlan<'_>) -> Option<(Vec<AieTile>, Vec<AieFifo>)> {
    let UpdateSliceFifoPlan {
        out_shape,
        update_shape,
        axis,
        out_elem,
        upd_elem,
        read_hosts,
        write_host,
        groups,
        steps,
        chunk_outer,
        chunk_inner,
        runtime_index,
    } = *plan;
    if groups == 0 || steps == 0 || chunk_outer == 0 || chunk_inner == 0 {
        return None;
    }
    let outer: usize = out_shape[..axis].iter().product();
    let axis_len = out_shape[axis];
    let extent = update_shape[axis];
    let inner: usize = out_shape[axis + 1..].iter().product();
    if !outer.is_multiple_of(chunk_outer) || !inner.is_multiple_of(chunk_inner) {
        return None;
    }
    let o_blocks = outer / chunk_outer;
    let i_blocks = inner / chunk_inner;
    if o_blocks.checked_mul(i_blocks)? != groups.checked_mul(steps)? {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;

    // Distribute `groups` across `o_blocks` if divisible, else (when `o_blocks == 1`) across `i_blocks`.
    let (o_per_g, i_per_g, split_outer) = if o_blocks.is_multiple_of(groups) {
        (o_blocks / groups, i_blocks, true)
    } else if o_blocks == 1 && i_blocks.is_multiple_of(groups) {
        (1, i_blocks / groups, false)
    } else {
        return None;
    };

    let build_windows = |len_axis: usize| -> Option<Vec<DmaWindow>> {
        let (l, ci, co, inn) = (
            len_axis as u64,
            chunk_inner as u64,
            chunk_outer as u64,
            inner as u64,
        );
        let (sizes, strides) = simplify_loops(&[
            (o_per_g as u64, co * l * inn),
            (i_per_g as u64, ci),
            (co, l * inn),
            (l, inn),
            (ci, 1),
        ])?;
        let group_stride = if split_outer {
            (o_per_g as u64) * co * l * inn
        } else {
            (i_per_g as u64) * ci
        };
        Some(
            (0..groups)
                .map(|g| DmaWindow {
                    offset: g as u64 * group_stride,
                    sizes,
                    strides,
                })
                .collect(),
        )
    };

    let base_windows = build_windows(axis_len)?;
    let upd_windows = build_windows(extent)?;
    let out_windows = base_windows.clone();
    let base_elems = (chunk_outer as u64)
        .checked_mul(axis_len as u64)?
        .checked_mul(chunk_inner as u64)?;
    let upd_elems = (chunk_outer as u64)
        .checked_mul(extent as u64)?
        .checked_mul(chunk_inner as u64)?;

    if !runtime_index {
        if read_hosts.len() != 2 {
            return None;
        }
        let ports = vec![
            PortDelivery::PerTile {
                windows: base_windows,
                elements: base_elems,
                per_run: steps_u32,
            },
            PortDelivery::PerTile {
                windows: upd_windows,
                elements: upd_elems,
                per_run: steps_u32,
            },
            PortDelivery::PerTile {
                windows: out_windows,
                elements: base_elems,
                per_run: steps_u32,
            },
        ];
        return Some(assemble_fifos(
            ports,
            &[out_elem, upd_elem, out_elem],
            read_hosts,
            write_host,
            groups,
            steps_u32,
            &[],
        ));
    }

    // Runtime index: 3 tiles per group `(mask_base, place_update, merge_bits)` + 1 shared index FIFO.
    if read_hosts.len() != 3 {
        return None;
    }
    let mut fifos = Vec::with_capacity(1 + groups * 5);
    let mut placed = Vec::with_capacity(groups * 3);

    let index_consumers: Vec<FifoEnd> = (0..groups)
        .flat_map(|g| {
            [
                FifoEnd::Tile {
                    tile: g * 3,
                    port: 1,
                },
                FifoEnd::Tile {
                    tile: g * 3 + 1,
                    port: 1,
                },
            ]
        })
        .collect();
    let index_fifo = fifos.len();
    fifos.push(AieFifo {
        producer: FifoEnd::Host {
            binding: read_hosts[2],
            window: DmaWindow::whole(1),
        },
        consumers: index_consumers,
        depth: AieLinkRecipe::FIFO_DEPTH,
        elements: 1,
        per_run: 1,
        element: AieElement::I32,
    });

    for g in 0..groups {
        let mask_tile = g * 3;
        let place_tile = g * 3 + 1;
        let merge_tile = g * 3 + 2;

        let base_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Host {
                binding: read_hosts[0],
                window: base_windows[g],
            },
            consumers: vec![FifoEnd::Tile {
                tile: mask_tile,
                port: 0,
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: base_elems,
            per_run: steps_u32,
            element: out_elem,
        });
        let upd_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Host {
                binding: read_hosts[1],
                window: upd_windows[g],
            },
            consumers: vec![FifoEnd::Tile {
                tile: place_tile,
                port: 0,
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: upd_elems,
            per_run: steps_u32,
            element: upd_elem,
        });
        let t0_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Tile {
                tile: mask_tile,
                port: 2,
            },
            consumers: vec![FifoEnd::Tile {
                tile: merge_tile,
                port: 0,
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: base_elems,
            per_run: steps_u32,
            element: out_elem,
        });
        let t1_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Tile {
                tile: place_tile,
                port: 2,
            },
            consumers: vec![FifoEnd::Tile {
                tile: merge_tile,
                port: 1,
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: base_elems,
            per_run: steps_u32,
            element: out_elem,
        });
        let out_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Tile {
                tile: merge_tile,
                port: 2,
            },
            consumers: vec![FifoEnd::Host {
                binding: write_host,
                window: out_windows[g],
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: base_elems,
            per_run: steps_u32,
            element: out_elem,
        });

        placed.push(AieTile {
            ports: vec![base_fifo, index_fifo, t0_fifo],
            steps: steps_u32,
            scratch: Vec::new(),
        });
        placed.push(AieTile {
            ports: vec![upd_fifo, index_fifo, t1_fifo],
            steps: steps_u32,
            scratch: Vec::new(),
        });
        placed.push(AieTile {
            ports: vec![t0_fifo, t1_fifo, out_fifo],
            steps: steps_u32,
            scratch: Vec::new(),
        });
    }

    Some((placed, fifos))
}

/// Assemble `(tiles, fifos)` from `ports` (one entry per body parameter: reads then write).
fn assemble_fifos(
    ports: Vec<PortDelivery>,
    elements: &[AieElement],
    read_hosts: &[usize],
    write_host: usize,
    tiles_count: usize,
    steps: u32,
    scratch: &[AieScratch],
) -> (Vec<AieTile>, Vec<AieFifo>) {
    let mut tile_ports: Vec<Vec<usize>> = vec![vec![0; ports.len()]; tiles_count];
    let mut fifos: Vec<AieFifo> = Vec::new();
    let write_port = read_hosts.len();
    for (port, (delivery, &element)) in ports.into_iter().zip(elements).enumerate() {
        let is_write = port == write_port;
        match delivery {
            PortDelivery::Shared {
                window,
                elements,
                per_run,
            } => {
                debug_assert!(!is_write, "a written port is always per-tile");
                let fifo_idx = fifos.len();
                let consumers = (0..tiles_count)
                    .map(|tile| {
                        tile_ports[tile][port] = fifo_idx;
                        FifoEnd::Tile { tile, port }
                    })
                    .collect();
                fifos.push(AieFifo {
                    producer: FifoEnd::Host {
                        binding: read_hosts[port],
                        window,
                    },
                    consumers,
                    depth: AieLinkRecipe::FIFO_DEPTH,
                    elements,
                    per_run,
                    element,
                });
            }
            PortDelivery::PerTile {
                windows,
                elements,
                per_run,
            } => {
                for (tile, window) in windows.into_iter().enumerate() {
                    let fifo_idx = fifos.len();
                    tile_ports[tile][port] = fifo_idx;
                    let (producer, consumer) = if is_write {
                        (
                            FifoEnd::Tile { tile, port },
                            FifoEnd::Host {
                                binding: write_host,
                                window,
                            },
                        )
                    } else {
                        (
                            FifoEnd::Host {
                                binding: read_hosts[port],
                                window,
                            },
                            FifoEnd::Tile { tile, port },
                        )
                    };
                    fifos.push(AieFifo {
                        producer,
                        consumers: vec![consumer],
                        depth: AieLinkRecipe::FIFO_DEPTH,
                        elements,
                        per_run,
                        element,
                    });
                }
            }
        }
    }
    let placed = tile_ports
        .into_iter()
        .map(|ports| AieTile {
            ports,
            steps,
            scratch: scratch.to_vec(),
        })
        .collect();
    (placed, fifos)
}

/// The `(tiles, fifos)` of a cut non-contraction equation.
pub(super) fn run_fifos(
    request: &KernelRequest,
    bindings: &[SerializedBinding],
    tiling: &AieRunTiling,
    read_hosts: &[usize],
    write_host: usize,
) -> Option<(Vec<AieTile>, Vec<AieFifo>)> {
    let elements: Vec<AieElement> = bindings
        .iter()
        .enumerate()
        .map(|(i, b)| binding_element(i, b.element).ok())
        .collect::<Option<Vec<_>>>()?;
    if elements.len() != read_hosts.len() + 1 {
        return None;
    }
    let steps = u32::try_from(tiling.steps()).ok()?;
    match tiling {
        AieRunTiling::Concat { tiles, steps, cut } => {
            let KernelRequest::Movement(spec) = request else {
                return None;
            };
            let MovementOp::Concat { axis, inputs } = &spec.op else {
                return None;
            };
            let extents: Vec<usize> = inputs.iter().map(|i| i.shape[*axis]).collect();
            return concat_fifos(&ConcatFifoPlan {
                out_shape: &spec.out_shape,
                axis: *axis,
                input_axis_extents: &extents,
                element: *elements.last()?,
                read_hosts,
                write_host,
                tiles: *tiles,
                steps: *steps,
                cut,
            });
        }
        AieRunTiling::UpdateSlice {
            groups,
            steps,
            chunk_outer,
            chunk_inner,
            runtime_index,
        } => {
            let KernelRequest::Movement(spec) = request else {
                return None;
            };
            let MovementOp::UpdateSlice {
                update_shape, axis, ..
            } = &spec.op
            else {
                return None;
            };
            return update_slice_fifos(&UpdateSliceFifoPlan {
                out_shape: &spec.out_shape,
                update_shape,
                axis: *axis,
                out_elem: *elements.last()?,
                upd_elem: *elements.get(1)?,
                read_hosts,
                write_host,
                groups: *groups,
                steps: *steps,
                chunk_outer: *chunk_outer,
                chunk_inner: *chunk_inner,
                runtime_index: *runtime_index,
            });
        }
        _ => {}
    }

    let (ports, scratch) = match tiling {
        AieRunTiling::Prefix {
            tiles,
            steps,
            split_axis,
            chunk,
        } => {
            let collapsed = CollapsedBroadcast::from_request(request)?;
            (
                prefix_ports(&collapsed, *split_axis, *chunk, *tiles, *steps)?,
                Vec::new(),
            )
        }
        AieRunTiling::ReduceRows {
            tiles,
            steps,
            chunk_rows,
        } => {
            let KernelRequest::Row(RowSpec::ReduceLast { cols, numel, .. }) = request else {
                return None;
            };
            (
                reduce_ports(*cols, *numel, *tiles, *steps, *chunk_rows)?,
                Vec::new(),
            )
        }
        AieRunTiling::Gather { tiles, steps, cut } => {
            let KernelRequest::Movement(spec) = request else {
                return None;
            };
            let MovementOp::Gather {
                in_shape,
                axis,
                index_numel,
            } = &spec.op
            else {
                return None;
            };
            gather_ports(in_shape, *axis, *index_numel, *tiles, *steps, *cut)?
        }
        AieRunTiling::Slice { tiles, steps, cut } => {
            let KernelRequest::Movement(spec) = request else {
                return None;
            };
            let MovementOp::Copy { source, from } = &spec.op else {
                return None;
            };
            let geom = SliceGeom::from_copy(source, &spec.out_shape, from)?;
            (slice_ports(geom, *tiles, *steps, *cut)?, Vec::new())
        }
        AieRunTiling::Transpose2d {
            tiles,
            steps,
            axis,
            br,
            bc,
        } => {
            let KernelRequest::Movement(spec) = request else {
                return None;
            };
            let MovementOp::Copy { source, from } = &spec.op else {
                return None;
            };
            let geom = Transpose2dGeom::from_copy(source, &spec.out_shape, from)?;
            (
                transpose2d_ports(geom, *tiles, *steps, *axis, *br, *bc)?,
                Vec::new(),
            )
        }
        AieRunTiling::GreedyPick { tiles, steps, cut } => {
            let KernelRequest::GreedyPick(spec) = request else {
                return None;
            };
            greedy_pick_ports(spec.rows, spec.vocab, *tiles, *steps, *cut)?
        }
        AieRunTiling::Concat { .. } | AieRunTiling::UpdateSlice { .. } => unreachable!(),
    };
    if ports.len() != elements.len() {
        return None;
    }
    Some(assemble_fifos(
        ports,
        &elements,
        read_hosts,
        write_host,
        tiling.tiles(),
        steps,
        &scratch,
    ))
}

/// The link recipe of a cut non-contraction equation over `abi`.
pub(super) fn run_recipe(
    request: &KernelRequest,
    bindings: &[SerializedBinding],
    tiling: &AieRunTiling,
    abi: AieShapeAbi,
    read_hosts: &[usize],
    write_host: usize,
    target: AieTargetId,
) -> Result<AieLinkRecipe, AieAbiMismatch> {
    let (tiles, fifos) = run_fifos(request, bindings, tiling, read_hosts, write_host).ok_or(
        AieAbiMismatch::RunCount {
            steps: tiling.steps() as u64,
        },
    )?;
    AieLinkRecipe::new(target, abi, tiles, fifos)
}

/// Build the whole-tensor [`AieShapeAbi`] from `bindings`.
fn whole_abi(bindings: &[SerializedBinding]) -> Option<AieShapeAbi> {
    let declared = bindings
        .iter()
        .enumerate()
        .map(|(index, b)| {
            let elem = binding_element(index, b.element).ok()?;
            AieBinding::new(
                index,
                elem.storage(),
                if b.writes {
                    ArgAccess::Write
                } else {
                    ArgAccess::Read
                },
                &b.dims,
                b.accessed,
            )
            .ok()
        })
        .collect::<Option<Vec<_>>>()?;
    AieShapeAbi::new(declared).ok()
}

/// Choose a run/tile cut for a non-contraction serialized `request`, or `Ok(None)` when the whole-tensor
/// one-tile recipe already fits `caps` (so it may chain in a multi-equation region) or when no cut fits
/// (leaving packaging to report the limit refusal).
pub(crate) fn choose_run_tiling(
    request: &KernelRequest,
    bindings: &[SerializedBinding],
    target: AieTargetId,
    caps: &AieCaps,
) -> Result<Option<AieRunTiling>, Capability> {
    let Queried::Known(tile_budget) = caps.tile_local_bytes else {
        return Ok(None);
    };
    let n_reads = bindings.len().saturating_sub(1);
    let inputs_fit_one_tile = match caps.region.tile_input_channels {
        Queried::Known(limit) => (n_reads as u32) <= limit,
        Queried::Unknown => true,
    };
    let whole_bytes = bindings.iter().try_fold(0u64, |acc, b| {
        let elem = binding_element(0, b.element).ok()?;
        let elems = b.dims.iter().try_fold(1u64, |p, &d| p.checked_mul(d))?;
        let one = elems.checked_mul(elem.byte_width() as u64)?;
        acc.checked_add(one.checked_mul(u64::from(AieLinkRecipe::FIFO_DEPTH))?)
    });
    if inputs_fit_one_tile && whole_bytes.is_some_and(|bytes| bytes <= u64::from(tile_budget)) {
        return Ok(None);
    }
    let Queried::Known(most_tiles) = caps.region.compute_tiles else {
        return Ok(None);
    };
    let Some(abi) = whole_abi(bindings) else {
        return Ok(None);
    };
    let out_elem_bytes = bindings
        .last()
        .and_then(|b| binding_element(0, b.element).ok())
        .map_or(4, |e| e.byte_width() as u64);
    let read_hosts: Vec<usize> = (0..n_reads).collect();
    let write_host = n_reads;

    let mut too_long: Option<(u64, AieLimitRefusal)> = None;
    for (_, tiling) in candidates(
        request,
        most_tiles as usize,
        u64::from(tile_budget),
        out_elem_bytes,
    ) {
        let Some((tiles, fifos)) = run_fifos(request, bindings, &tiling, &read_hosts, write_host)
        else {
            continue;
        };
        let Ok(reserved) = busiest_tile_bytes(&tiles, &fifos) else {
            continue;
        };
        if validate_recipe_tile_local(reserved, caps).is_err() {
            continue;
        }
        let Ok(recipe) = AieLinkRecipe::new(target, abi.clone(), tiles, fifos) else {
            continue;
        };
        match validate_region_recipe(&recipe, caps) {
            Ok(()) => {}
            Err(AieLimitRefusal::Unknown { .. }) => return Ok(None),
            Err(_) => continue,
        }
        let work = run_core_work(request, &tiling);
        match within(caps.region.core_work_per_run, "core work per run", work) {
            Ok(()) => return Ok(Some(tiling)),
            Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
                return Err(Capability::AieLimit(unknown));
            }
            Err(refusal) => {
                if too_long.as_ref().is_none_or(|&(least, _)| work < least) {
                    too_long = Some((work, refusal));
                }
            }
        }
    }
    match too_long {
        Some((_, refusal)) => Err(Capability::AieLimit(refusal)),
        None => Ok(None),
    }
}
