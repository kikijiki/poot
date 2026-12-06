//! Three-tile-per-group FIFO builders for carried-state write equations on AIE:
//! runtime/static `DynamicUpdateSlice` (including axis-streamed updates past `shim_loop_elements`)
//! and `ScatterUpdate` (handoff and paged row writes).

use poot_target::AieElement;

use crate::aie_recipe::{AieFifo, AieLinkRecipe, AieScratch, AieTile, DmaWindow, FifoEnd};

use super::{PortDelivery, assemble_fifos, simplify_loops};

/// Parameters for [`update_slice_fifos`].
pub(super) struct UpdateSliceFifoPlan<'a> {
    pub(super) out_shape: &'a [usize],
    pub(super) update_shape: &'a [usize],
    pub(super) axis: usize,
    pub(super) out_elem: AieElement,
    pub(super) upd_elem: AieElement,
    pub(super) read_hosts: &'a [usize],
    pub(super) write_host: usize,
    pub(super) groups: usize,
    pub(super) steps: usize,
    pub(super) chunk_outer: usize,
    pub(super) chunk_axis: usize,
    pub(super) chunk_inner: usize,
    pub(super) runtime_index: bool,
}

/// Build `(tiles, fifos)` for an `UpdateSlice` tiling (static 1-tile/group, runtime 3-tile/group uncut
/// axis, or runtime 3-tile/group axis-streamed with a 1-word `I32` cursor on roles 0 and 1).
pub(super) fn update_slice_fifos(
    plan: &UpdateSliceFifoPlan<'_>,
) -> Option<(Vec<AieTile>, Vec<AieFifo>)> {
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
        chunk_axis,
        chunk_inner,
        runtime_index,
    } = *plan;
    if groups == 0 || steps == 0 || chunk_outer == 0 || chunk_axis == 0 || chunk_inner == 0 {
        return None;
    }
    let outer: usize = out_shape[..axis].iter().product();
    let axis_len = out_shape[axis];
    let extent = update_shape[axis];
    let inner: usize = out_shape[axis + 1..].iter().product();
    if !outer.is_multiple_of(chunk_outer)
        || !axis_len.is_multiple_of(chunk_axis)
        || !inner.is_multiple_of(chunk_inner)
    {
        return None;
    }
    let o_blocks = outer / chunk_outer;
    let a_blocks = axis_len / chunk_axis;
    let i_blocks = inner / chunk_inner;
    let steps_u32 = u32::try_from(steps).ok()?;

    let (base_windows, upd_windows, upd_per_run, cursor_scratch) = if chunk_axis < axis_len {
        if !runtime_index || groups != o_blocks.checked_mul(i_blocks)? || steps != a_blocks {
            return None;
        }
        let (co, ca, l, ext, ci, inn) = (
            chunk_outer as u64,
            chunk_axis as u64,
            axis_len as u64,
            extent as u64,
            chunk_inner as u64,
            inner as u64,
        );
        let (base_sizes, base_strides) = simplify_loops(&[
            (a_blocks as u64, ca * inn),
            (co, l * inn),
            (ca, inn),
            (ci, 1),
        ])?;
        let (upd_sizes, upd_strides) = simplify_loops(&[(co, ext * inn), (ext, inn), (ci, 1)])?;
        let mut base_w = Vec::with_capacity(groups);
        let mut upd_w = Vec::with_capacity(groups);
        for g in 0..groups {
            let og = (g / i_blocks) as u64;
            let ig = (g % i_blocks) as u64;
            base_w.push(DmaWindow {
                offset: og * co * l * inn + ig * ci,
                sizes: base_sizes,
                strides: base_strides,
            });
            upd_w.push(DmaWindow {
                offset: og * co * ext * inn + ig * ci,
                sizes: upd_sizes,
                strides: upd_strides,
            });
        }
        (
            base_w,
            upd_w,
            1u32,
            vec![AieScratch {
                elements: 1,
                element: AieElement::I32,
            }],
        )
    } else {
        if o_blocks.checked_mul(i_blocks)? != groups.checked_mul(steps)? {
            return None;
        }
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
        (
            build_windows(axis_len)?,
            build_windows(extent)?,
            steps_u32,
            Vec::new(),
        )
    };

    let out_windows = base_windows.clone();
    let base_elems = (chunk_outer as u64)
        .checked_mul(chunk_axis as u64)?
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
                per_run: upd_per_run,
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
            per_run: upd_per_run,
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
            scratch: cursor_scratch.clone(),
        });
        placed.push(AieTile {
            ports: vec![upd_fifo, index_fifo, t1_fifo],
            steps: steps_u32,
            scratch: cursor_scratch.clone(),
        });
        placed.push(AieTile {
            ports: vec![t0_fifo, t1_fifo, out_fifo],
            steps: steps_u32,
            scratch: Vec::new(),
        });
    }

    Some((placed, fifos))
}

/// Parameters for [`scatter_update_fifos`].
pub(super) struct ScatterUpdateFifoPlan<'a> {
    pub(super) out_shape: &'a [usize],
    pub(super) src_shape: &'a [usize],
    pub(super) out_elem: AieElement,
    pub(super) src_elem: AieElement,
    pub(super) read_hosts: &'a [usize],
    pub(super) write_host: usize,
    pub(super) groups: usize,
    pub(super) steps: usize,
    pub(super) chunk_inner: usize,
}

/// Build `(tiles, fifos)` for a 3-tile-per-group `ScatterUpdate` tiling cutting across the inner row elements.
pub(super) fn scatter_update_fifos(
    plan: &ScatterUpdateFifoPlan<'_>,
) -> Option<(Vec<AieTile>, Vec<AieFifo>)> {
    let ScatterUpdateFifoPlan {
        out_shape,
        src_shape,
        out_elem,
        src_elem,
        read_hosts,
        write_host,
        groups,
        steps,
        chunk_inner,
    } = *plan;
    if read_hosts.len() != 3 || groups == 0 || steps == 0 || chunk_inner == 0 {
        return None;
    }
    let pool_rows = *out_shape.first()?;
    let n_rows = *src_shape.first()?;
    let inner: usize = out_shape[1..].iter().product();
    if pool_rows == 0 || n_rows == 0 || !inner.is_multiple_of(chunk_inner) {
        return None;
    }
    let i_blocks = inner / chunk_inner;
    if i_blocks != groups.checked_mul(steps)? {
        return None;
    }
    let steps_u32 = u32::try_from(steps).ok()?;
    let (ci, inn) = (chunk_inner as u64, inner as u64);
    let build_windows = |rows: usize| -> Option<Vec<DmaWindow>> {
        let (sizes, strides) = simplify_loops(&[(steps as u64, ci), (rows as u64, inn), (ci, 1)])?;
        let group_stride = (steps as u64).checked_mul(ci)?;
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
    let base_windows = build_windows(pool_rows)?;
    let src_windows = build_windows(n_rows)?;
    let out_windows = base_windows.clone();
    let base_elems = (pool_rows as u64).checked_mul(ci)?;
    let src_elems = (n_rows as u64).checked_mul(ci)?;

    let mut fifos = Vec::with_capacity(1 + groups * 5);
    let mut placed = Vec::with_capacity(groups * 3);

    let slots_consumers: Vec<FifoEnd> = (0..groups)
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
    let slots_fifo = fifos.len();
    fifos.push(AieFifo {
        producer: FifoEnd::Host {
            binding: read_hosts[2],
            window: DmaWindow::whole(n_rows as u64),
        },
        consumers: slots_consumers,
        depth: AieLinkRecipe::FIFO_DEPTH,
        elements: n_rows as u64,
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
        let src_fifo = fifos.len();
        fifos.push(AieFifo {
            producer: FifoEnd::Host {
                binding: read_hosts[1],
                window: src_windows[g],
            },
            consumers: vec![FifoEnd::Tile {
                tile: place_tile,
                port: 0,
            }],
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements: src_elems,
            per_run: steps_u32,
            element: src_elem,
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
            ports: vec![base_fifo, slots_fifo, t0_fifo],
            steps: steps_u32,
            scratch: Vec::new(),
        });
        placed.push(AieTile {
            ports: vec![src_fifo, slots_fifo, t1_fifo],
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
