//! Cutting non-contraction AIE equations (elementwise, cast, reduce, fused row/norm, and gather) into compute
//! tiles and runs per tile (POOT-1730).
//!
//! Like [`super::choose_tiling`] for contractions, candidate cuts are judged against
//! [`super::validate_region_recipe`] on the exact [`AieLinkRecipe`] they will link with: fewest tiles first,
//! then fewest runs per tile (largest chunk). An equation whose whole tensors fit one tile stays uncut so
//! packaging can chain it with neighboring equations inside one region.

use poot_graph_plan::Capability;
use poot_kernelgen::{
    AieRunTiling, CollapsedBroadcast, GatherCut, KernelRequest, MovementOp, RowSpec,
    SerializedBinding,
};
use poot_npu_artifacts::{AieAbiMismatch, AieBinding, AieLimitRefusal, AieShapeAbi};
use poot_target::{AieCaps, AieElement, AieTargetId, ArgAccess, Queried};

use crate::aie_recipe::{AieFifo, AieLinkRecipe, AieTile, DmaWindow, FifoEnd, busiest_tile_bytes};

use super::{
    binding_element, divisors, validate_recipe_tile_local, validate_region_recipe, within,
};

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

/// Build the per-port delivery plan for a `Gather` tiling (table, index, output).
fn gather_ports(
    in_shape: &[usize],
    axis: usize,
    index_numel: usize,
    tiles: usize,
    steps: usize,
    cut: GatherCut,
) -> Option<Vec<PortDelivery>> {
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
            Some(vec![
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
            ])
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
            Some(vec![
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
            ])
        }
        GatherCut::Inner { chunk } => {
            if chunk == 0 || tiles.checked_mul(steps)?.checked_mul(chunk)? != inner {
                return None;
            }
            let c = chunk as u64;
            let table_elems = o.checked_mul(v)?.checked_mul(c)?;
            let out_elems = o.checked_mul(l)?.checked_mul(c)?;
            let per_tile_cols = (steps as u64).checked_mul(c)?;
            Some(vec![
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
            ])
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
            Some(vec![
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
            ])
        }
    }
}

/// Assemble `(tiles, fifos)` from `ports` (one entry per body parameter: reads then write).
fn assemble_fifos(
    ports: Vec<PortDelivery>,
    elements: &[AieElement],
    read_hosts: &[usize],
    write_host: usize,
    tiles_count: usize,
    steps: u32,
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
        .map(|ports| AieTile { ports, steps })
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
    let ports = match tiling {
        AieRunTiling::Prefix {
            tiles,
            steps,
            split_axis,
            chunk,
        } => {
            let collapsed = CollapsedBroadcast::from_request(request)?;
            prefix_ports(&collapsed, *split_axis, *chunk, *tiles, *steps)?
        }
        AieRunTiling::ReduceRows {
            tiles,
            steps,
            chunk_rows,
        } => {
            let KernelRequest::Row(RowSpec::ReduceLast { cols, numel, .. }) = request else {
                return None;
            };
            reduce_ports(*cols, *numel, *tiles, *steps, *chunk_rows)?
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

/// Estimated work per compute tile in the unit of [`poot_target::aie::RegionLimits::core_work_per_run`].
fn run_core_work(request: &KernelRequest, tiles: usize) -> u64 {
    let tiles = tiles.max(1) as u64;
    let total = match request {
        KernelRequest::Pointwise(spec) => spec.numel as u64,
        KernelRequest::Cast(spec, _) => spec.threads() as u64,
        KernelRequest::Row(RowSpec::ReduceLast { cols, numel, .. }) => {
            (*cols as u64).saturating_mul(*numel as u64)
        }
        KernelRequest::Row(RowSpec::Fused { numel, .. }) => (*numel as u64).saturating_mul(4),
        KernelRequest::Movement(spec) => spec.fold.numel as u64,
        _ => 0,
    };
    total.div_ceil(tiles)
}

/// Enumerate candidate [`AieRunTiling`]s for `request` up to `most_tiles`, paired with a tie-breaking
/// preference key `(tiles, steps, preference)` so smaller keys win.
fn candidates(
    request: &KernelRequest,
    most_tiles: usize,
) -> Vec<((usize, usize, usize), AieRunTiling)> {
    let mut out = Vec::new();
    match request {
        KernelRequest::Pointwise(_)
        | KernelRequest::Cast(_, _)
        | KernelRequest::Row(RowSpec::Fused { .. }) => {
            let Some(collapsed) = CollapsedBroadcast::from_request(request) else {
                return out;
            };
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
        KernelRequest::Movement(spec) => {
            let MovementOp::Gather {
                in_shape,
                axis,
                index_numel,
            } = &spec.op
            else {
                return out;
            };
            let outer: usize = in_shape[..*axis].iter().product();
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
        }
        _ => {}
    }
    out.sort_unstable_by_key(|(key, _)| *key);
    out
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
    let whole_bytes = bindings.iter().try_fold(0u64, |acc, b| {
        let elem = binding_element(0, b.element).ok()?;
        let elems = b.dims.iter().try_fold(1u64, |p, &d| p.checked_mul(d))?;
        let one = elems.checked_mul(elem.byte_width() as u64)?;
        acc.checked_add(one.checked_mul(u64::from(AieLinkRecipe::FIFO_DEPTH))?)
    });
    if whole_bytes.is_some_and(|bytes| bytes <= u64::from(tile_budget)) {
        return Ok(None);
    }
    let Queried::Known(most_tiles) = caps.region.compute_tiles else {
        return Ok(None);
    };
    let Some(abi) = whole_abi(bindings) else {
        return Ok(None);
    };
    let n_reads = bindings.len().saturating_sub(1);
    let read_hosts: Vec<usize> = (0..n_reads).collect();
    let write_host = n_reads;

    let mut too_long: Option<(u64, AieLimitRefusal)> = None;
    for (_, tiling) in candidates(request, most_tiles as usize) {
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
        let work = run_core_work(request, tiling.tiles());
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
