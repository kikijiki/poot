//! AMD XDNA contraction lowering (POOT-1283, POOT-1665, POOT-1725): choosing how `[batch, m, k] x [batch, k, n]`
//! (or transposed `[m, k] x [n, k]` when `b_transposed`) is cut across sequential host invocations, a 3D tile grid
//! `[tiles_b, tiles_m, tiles_n]`, and one per-tile streaming axis (`b_per_tile`, `m_steps`, `n_steps`, or `k_steps`),
//! then building its FIFO wiring, chunk ABI, link recipe, and optional [`AieContractionChunks`] replay metadata.

use crate::aie_recipe::{
    AieFifo, AieLinkRecipe, AieScratch, AieTile, DmaWindow, FifoEnd, busiest_tile_bytes,
};
use poot_graph_plan::{AieAbiRefusal, Capability};
use poot_kernelgen::{self as kg, AieMultiply, ContractionTiling, FragmentOperand};
use poot_npu_artifacts::{
    AieAbiMismatch, AieBinding, AieContractionChunks, AieLimitRefusal, AieShapeAbi, RecipeFault,
};
use poot_target::{AieCaps, AieElement, AieTargetId, ArgAccess, Queried};

use super::{validate_recipe_tile_local, validate_region_recipe, within};

/// Upper bound on sequential host invocations of a single linked chunk artifact. Bounds the divisor search to
/// O(1) even for arbitrarily huge extents (e.g. `1 << 40`) while easily covering model-scale contractions.
const MAX_INVOCATIONS: usize = 4096;

/// The single active per-tile streaming axis of a [`ContractionTiling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamAxis {
    /// Mode K: `A` and `B` streamed `k_steps`, `C` held (`per_run = 1`) and accumulated via `carried` when `> 1`.
    K,
    /// Mode B: `A`, `B`, `C` all streamed `b_per_tile`, fresh `C` per step.
    B,
    /// Mode M: `A` and `C` streamed `m_steps`, `B` held (`per_run = 1`), fresh `C` per step.
    M,
    /// Mode N: `A` held (`per_run = 1`), `B` and `C` streamed `n_steps`, fresh `C` per step.
    N,
}

fn stream_axis(tiling: ContractionTiling) -> StreamAxis {
    if tiling.b_per_tile() > 1 {
        StreamAxis::B
    } else if tiling.m_steps() > 1 {
        StreamAxis::M
    } else if tiling.n_steps() > 1 {
        StreamAxis::N
    } else {
        StreamAxis::K
    }
}

/// The elements `A`, `B` and the result of a contraction that multiplies with `multiply` are bound in.
pub(super) fn contraction_elements(multiply: AieMultiply) -> [AieElement; 3] {
    let bound = |operand| match operand {
        FragmentOperand::F32 => AieElement::F32,
        FragmentOperand::Bf16 => AieElement::Bf16,
    };
    match multiply {
        AieMultiply::ScalarF32 => [AieElement::F32; 3],
        AieMultiply::ScalarTransposed { b } => [AieElement::F32, bound(b), AieElement::F32],
        AieMultiply::Bf16Fragments { a, b, out }
        | AieMultiply::Bf16FragmentsTransposed { a, b, out } => [bound(a), bound(b), bound(out)],
    }
}

/// The DMA window of host `A` for tile group `(tb, tm)` (broadcast across `0..tiles_n`).
pub(super) fn a_window(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    tb: usize,
    tm: usize,
) -> DmaWindow {
    let cm = tiling.chunk_m() as u64;
    let k = tiling.k() as u64;
    let b_per_tile = tiling.b_per_tile() as u64;
    let tile_m = tiling.tile_m() as u64;
    let run_m = tiling.run_m() as u64;
    let run_k = tiling.run_k() as u64;
    let m_steps = tiling.m_steps() as u64;
    let k_steps = tiling.k_steps() as u64;
    let b0 = tb as u64 * b_per_tile;
    let m0 = tm as u64 * tile_m;
    let offset = (b0 * cm + m0) * k;

    if multiply.is_fragments() {
        let block_k = u64::from(kg::FRAGMENT.k);
        match stream_axis(tiling) {
            StreamAxis::B => DmaWindow {
                offset,
                sizes: [b_per_tile, k / block_k, run_m, block_k],
                strides: [cm * k, block_k, k, 1],
            },
            StreamAxis::M => DmaWindow {
                offset,
                sizes: [m_steps, k / block_k, run_m, block_k],
                strides: [run_m * k, block_k, k, 1],
            },
            StreamAxis::N | StreamAxis::K => DmaWindow {
                offset,
                sizes: [1, k / block_k, run_m, block_k],
                strides: [0, block_k, k, 1],
            },
        }
    } else {
        match stream_axis(tiling) {
            StreamAxis::B => DmaWindow {
                offset,
                sizes: [1, b_per_tile, run_m, k],
                strides: [0, cm * k, k, 1],
            },
            StreamAxis::M => DmaWindow {
                offset,
                sizes: [1, 1, tile_m, k],
                strides: [0, 0, k, 1],
            },
            StreamAxis::N => DmaWindow {
                offset,
                sizes: [1, 1, run_m, k],
                strides: [0, 0, k, 1],
            },
            StreamAxis::K => DmaWindow {
                offset,
                sizes: [1, k_steps, run_m, run_k],
                strides: [0, run_k, k, 1],
            },
        }
    }
}

/// The DMA window of host `B` for tile group `(tb, tn)` (broadcast across `0..tiles_m`).
pub(super) fn b_window(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    tb: usize,
    tn: usize,
) -> DmaWindow {
    let k = tiling.k() as u64;
    let cn = tiling.chunk_n() as u64;
    let b_per_tile = tiling.b_per_tile() as u64;
    let tile_n = tiling.tile_n() as u64;
    let run_k = tiling.run_k() as u64;
    let run_n = tiling.run_n() as u64;
    let n_steps = tiling.n_steps() as u64;
    let k_steps = tiling.k_steps() as u64;
    let b0 = tb as u64 * b_per_tile;
    let n0 = tn as u64 * tile_n;

    if multiply.b_transposed() {
        // Transposed `[cn, k]` (always `batch == 1`): both `ScalarTransposed` and `Bf16FragmentsTransposed`
        // consume plain row-major `[run_n, run_k]` runs.
        let offset = n0 * k;
        match stream_axis(tiling) {
            StreamAxis::B => unreachable!("transposed contraction has batch == 1"),
            StreamAxis::M => DmaWindow {
                offset,
                sizes: [1, 1, run_n, k],
                strides: [0, 0, k, 1],
            },
            StreamAxis::N => DmaWindow {
                offset,
                sizes: [1, 1, tile_n, k],
                strides: [0, 0, k, 1],
            },
            StreamAxis::K => DmaWindow {
                offset,
                sizes: [1, k_steps, run_n, run_k],
                strides: [0, run_k, k, 1],
            },
        }
    } else if multiply.is_fragments() {
        let block_n = u64::from(kg::FRAGMENT.n);
        let offset = b0 * k * cn + n0;
        match stream_axis(tiling) {
            StreamAxis::B => DmaWindow {
                offset,
                sizes: [b_per_tile, run_n / block_n, k, block_n],
                strides: [k * cn, block_n, cn, 1],
            },
            StreamAxis::M => DmaWindow {
                offset,
                sizes: [1, run_n / block_n, k, block_n],
                strides: [0, block_n, cn, 1],
            },
            StreamAxis::N => DmaWindow {
                offset,
                sizes: [1, tile_n / block_n, k, block_n],
                strides: [0, block_n, cn, 1],
            },
            StreamAxis::K => DmaWindow {
                offset,
                sizes: [k_steps, run_n / block_n, run_k, block_n],
                strides: [run_k * cn, block_n, cn, 1],
            },
        }
    } else {
        let offset = b0 * k * cn + n0;
        match stream_axis(tiling) {
            StreamAxis::B => DmaWindow {
                offset,
                sizes: [1, b_per_tile, k, run_n],
                strides: [0, k * cn, cn, 1],
            },
            StreamAxis::M => DmaWindow {
                offset,
                sizes: [1, 1, k, run_n],
                strides: [0, 0, cn, 1],
            },
            StreamAxis::N => DmaWindow {
                offset,
                sizes: [1, n_steps, k, run_n],
                strides: [0, run_n, cn, 1],
            },
            StreamAxis::K => DmaWindow {
                offset,
                sizes: [1, k_steps, run_k, run_n],
                strides: [0, run_k * cn, cn, 1],
            },
        }
    }
}

/// The DMA window of host `C` drained by tile `(tb, tm, tn)`.
fn c_window(tiling: ContractionTiling, tb: usize, tm: usize, tn: usize) -> DmaWindow {
    let cm = tiling.chunk_m() as u64;
    let cn = tiling.chunk_n() as u64;
    let b_per_tile = tiling.b_per_tile() as u64;
    let tile_m = tiling.tile_m() as u64;
    let tile_n = tiling.tile_n() as u64;
    let run_m = tiling.run_m() as u64;
    let run_n = tiling.run_n() as u64;
    let n_steps = tiling.n_steps() as u64;
    let b0 = tb as u64 * b_per_tile;
    let m0 = tm as u64 * tile_m;
    let n0 = tn as u64 * tile_n;
    let offset = (b0 * cm + m0) * cn + n0;

    match stream_axis(tiling) {
        StreamAxis::B => DmaWindow {
            offset,
            sizes: [1, b_per_tile, run_m, run_n],
            strides: [0, cm * cn, cn, 1],
        },
        StreamAxis::M => DmaWindow {
            offset,
            sizes: [1, 1, tile_m, run_n],
            strides: [0, 0, cn, 1],
        },
        StreamAxis::N => DmaWindow {
            offset,
            sizes: [1, n_steps, run_m, run_n],
            strides: [0, run_n, cn, 1],
        },
        StreamAxis::K => DmaWindow {
            offset,
            sizes: [1, 1, run_m, run_n],
            strides: [0, 0, cn, 1],
        },
    }
}

/// The tiles and FIFOs of one invocation of `tiling` multiplying with `multiply`, whose host bindings `hosts`
/// names for `A`, `B` and `C`.
pub(super) fn contraction_fifos(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    [a, b, c]: [usize; 3],
) -> Result<(Vec<AieTile>, Vec<AieFifo>), AieAbiMismatch> {
    let (tiles_b, tiles_m, tiles_n) = (tiling.tiles_b(), tiling.tiles_m(), tiling.tiles_n());
    let (run_m, run_k, run_n) = (
        tiling.run_m() as u64,
        tiling.run_k() as u64,
        tiling.run_n() as u64,
    );
    let steps = u32::try_from(tiling.steps()).map_err(|_| AieAbiMismatch::RunCount {
        steps: tiling.steps() as u64,
    })?;
    let (a_per_run, b_per_run, c_per_run) = match stream_axis(tiling) {
        StreamAxis::K => (steps, steps, 1),
        StreamAxis::B => (steps, steps, steps),
        StreamAxis::M => (steps, 1, steps),
        StreamAxis::N => (1, steps, steps),
    };
    let [a_element, b_element, c_element] = contraction_elements(multiply);
    let fifo = |producer, consumers, elements, per_run, element| AieFifo {
        producer,
        consumers,
        depth: AieLinkRecipe::FIFO_DEPTH,
        elements,
        per_run,
        element,
    };
    let tile_idx = |tb, tm, tn| (tb * tiles_m + tm) * tiles_n + tn;
    let a_count = tiles_b * tiles_m;
    let b_count = tiles_b * tiles_n;
    let total_tiles = tiles_b * tiles_m * tiles_n;
    let mut fifos = Vec::with_capacity(a_count + b_count + total_tiles);

    // FIFOs `0 .. a_count`: one `A` stream per `(tb, tm)`, broadcast across `0 .. tiles_n`.
    for tb in 0..tiles_b {
        for tm in 0..tiles_m {
            fifos.push(fifo(
                FifoEnd::Host {
                    binding: a,
                    window: a_window(tiling, multiply, tb, tm),
                },
                (0..tiles_n)
                    .map(|tn| FifoEnd::Tile {
                        tile: tile_idx(tb, tm, tn),
                        port: 0,
                    })
                    .collect(),
                run_m * run_k,
                a_per_run,
                a_element,
            ));
        }
    }
    // FIFOs `a_count .. a_count + b_count`: one `B` stream per `(tb, tn)`, broadcast across `0 .. tiles_m`.
    for tb in 0..tiles_b {
        for tn in 0..tiles_n {
            fifos.push(fifo(
                FifoEnd::Host {
                    binding: b,
                    window: b_window(tiling, multiply, tb, tn),
                },
                (0..tiles_m)
                    .map(|tm| FifoEnd::Tile {
                        tile: tile_idx(tb, tm, tn),
                        port: 1,
                    })
                    .collect(),
                run_k * run_n,
                b_per_run,
                b_element,
            ));
        }
    }
    // FIFOs `a_count + b_count ..`: each tile's output slice drained to `C`.
    for tb in 0..tiles_b {
        for tm in 0..tiles_m {
            for tn in 0..tiles_n {
                fifos.push(fifo(
                    FifoEnd::Tile {
                        tile: tile_idx(tb, tm, tn),
                        port: 2,
                    },
                    vec![FifoEnd::Host {
                        binding: c,
                        window: c_window(tiling, tb, tm, tn),
                    }],
                    run_m * run_n,
                    c_per_run,
                    c_element,
                ));
            }
        }
    }

    // A K-streamed BF16-result contraction holds its running F32 sums in a tile-local scratch buffer
    // (`aie.buffer`, no host end and no FIFO) and narrows once on the final step (POOT-1666).
    let tile_scratch = if multiply.narrow_output() && tiling.k_steps() > 1 {
        vec![AieScratch {
            elements: run_m * run_n,
            element: AieElement::F32,
        }]
    } else {
        Vec::new()
    };

    let mut placed = Vec::with_capacity(total_tiles);
    for tb in 0..tiles_b {
        for tm in 0..tiles_m {
            for tn in 0..tiles_n {
                let idx = tile_idx(tb, tm, tn);
                placed.push(AieTile {
                    ports: vec![
                        tb * tiles_m + tm,
                        a_count + tb * tiles_n + tn,
                        a_count + b_count + idx,
                    ],
                    steps,
                    scratch: tile_scratch.clone(),
                });
            }
        }
    }
    Ok((placed, fifos))
}

/// The shape ABI of one chunk invocation `[cb, cm, k] x [cb, k, cn]` (or `[cm, k] x [cn, k]` when transposed).
pub(super) fn contraction_chunk_abi(
    tiling: ContractionTiling,
    multiply: AieMultiply,
) -> Result<AieShapeAbi, AieAbiRefusal> {
    let cb = tiling.chunk_b() as u64;
    let cm = tiling.chunk_m() as u64;
    let k = tiling.k() as u64;
    let cn = tiling.chunk_n() as u64;
    let a_dims: Vec<u64> = if cb > 1 { vec![cb, cm, k] } else { vec![cm, k] };
    let b_dims: Vec<u64> = if multiply.b_transposed() {
        vec![cn, k]
    } else if cb > 1 {
        vec![cb, k, cn]
    } else {
        vec![k, cn]
    };
    let c_dims: Vec<u64> = if cb > 1 {
        vec![cb, cm, cn]
    } else {
        vec![cm, cn]
    };
    let bindings = [
        (ArgAccess::Read, a_dims),
        (ArgAccess::Read, b_dims),
        (ArgAccess::Write, c_dims),
    ]
    .into_iter()
    .zip(contraction_elements(multiply))
    .enumerate()
    .map(|(index, ((access, dims), element))| {
        let accessed = dims.iter().copied().fold(1u64, u64::saturating_mul);
        AieBinding::new(index, element.storage(), access, &dims, accessed)
    })
    .collect::<Result<Vec<_>, _>>()?;
    Ok(AieShapeAbi::new(bindings)?)
}

/// The link recipe of one invocation of `tiling`, multiplying with `multiply`, over `abi` and `hosts`.
pub(super) fn contraction_recipe(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    abi: AieShapeAbi,
    hosts: [usize; 3],
    target: AieTargetId,
) -> Result<AieLinkRecipe, AieAbiRefusal> {
    let (tiles, fifos) = contraction_fifos(tiling, multiply, hosts)?;
    Ok(AieLinkRecipe::new(target, abi, tiles, fifos)?)
}

/// Multi-invocation host replay metadata for `tiling`, or `None` when `tiling.invocations() == 1`.
pub(super) fn contraction_chunks(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    same_operand: bool,
) -> Option<AieContractionChunks> {
    if tiling.invocations() <= 1 {
        return None;
    }
    AieContractionChunks::new(
        [
            tiling.batch() as u64,
            tiling.m() as u64,
            tiling.k() as u64,
            tiling.n() as u64,
        ],
        [
            u32::try_from(tiling.inv_b()).ok()?,
            u32::try_from(tiling.inv_m()).ok()?,
            u32::try_from(tiling.inv_n()).ok()?,
        ],
        multiply.b_transposed(),
        same_operand,
    )
}

/// The work each tile of `tiling` does in one invocation, in the unit of
/// [`poot_target::aie::RegionLimits::core_work_per_run`]. Every output element the tile computes in one
/// invocation costs its `k` multiply-adds plus `2 * k_steps` per-run loop overhead.
fn core_work(tiling: ContractionTiling) -> u64 {
    let out_per_tile = (tiling.b_per_tile() as u64)
        .saturating_mul(tiling.tile_m() as u64)
        .saturating_mul(tiling.tile_n() as u64);
    let k = tiling.k() as u64;
    let k_steps = tiling.k_steps() as u64;
    out_per_tile.saturating_mul(k.saturating_add(k_steps.saturating_mul(2)))
}

/// All positive divisors of `n` that are `<= max_d`, ascending. Always O(min(n, max_d)).
fn bounded_divisors(n: usize, max_d: usize) -> Vec<usize> {
    let cap = n.min(max_d);
    (1..=cap).filter(|&d| n.is_multiple_of(d)).collect()
}

/// Outcome of checking one candidate `ContractionTiling` against tile memory, recipe limits, and core work.
enum CandidateVerdict {
    /// Fits all limits including `core_work_per_run`.
    Accept(ContractionTiling),
    /// Fits tile memory and recipe limits, but exceeds `core_work_per_run`.
    TooLong(u64, AieLimitRefusal),
    /// Does not fit tile memory, DMA bounds, or transfer granularity.
    Reject,
    /// Unmeasured hardware limit or unexpected internal fault: stop immediately.
    Fatal(Capability),
}

fn check_candidate(
    tiling: ContractionTiling,
    multiply: AieMultiply,
    target: AieTargetId,
    caps: &AieCaps,
) -> CandidateVerdict {
    if multiply.is_fragments() && tiling.fragment_blocks().is_none() {
        return CandidateVerdict::Reject;
    }
    let fault = |fault| Capability::AieAbi(AieAbiRefusal::Recipe(fault));
    let (tiles, fifos) = match contraction_fifos(tiling, multiply, [0, 1, 2]) {
        Ok(wiring) => wiring,
        Err(AieAbiMismatch::RunCount { .. }) => return CandidateVerdict::Reject,
        Err(other) => return CandidateVerdict::Fatal(fault(other)),
    };
    let reserved = match busiest_tile_bytes(&tiles, &fifos) {
        Ok(bytes) => bytes,
        Err(other) => return CandidateVerdict::Fatal(fault(other)),
    };
    match validate_recipe_tile_local(reserved, caps) {
        Ok(()) => {}
        Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
            return CandidateVerdict::Fatal(Capability::AieLimit(unknown));
        }
        Err(_) => return CandidateVerdict::Reject,
    }
    let abi = match contraction_chunk_abi(tiling, multiply) {
        Ok(abi) => abi,
        Err(AieAbiRefusal::Abi(poot_npu_artifacts::AieArtifactError::Granularity { .. })) => {
            return CandidateVerdict::Reject;
        }
        Err(other) => return CandidateVerdict::Fatal(Capability::AieAbi(other)),
    };
    let recipe = match AieLinkRecipe::new(target, abi, tiles, fifos) {
        Ok(recipe) => recipe,
        // Misaligned BF16 sub-window (e.g. odd run_k for BF16 ScalarTransposed): candidate does not fit.
        Err(AieAbiMismatch::Recipe(RecipeFault::Granularity { .. })) => {
            return CandidateVerdict::Reject;
        }
        Err(other) => return CandidateVerdict::Fatal(fault(other)),
    };
    match validate_region_recipe(&recipe, caps) {
        Ok(()) => {}
        Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
            return CandidateVerdict::Fatal(Capability::AieLimit(unknown));
        }
        Err(_) => return CandidateVerdict::Reject,
    }
    let work = core_work(tiling);
    match within(caps.region.core_work_per_run, "core work per run", work) {
        Ok(()) => CandidateVerdict::Accept(tiling),
        Err(unknown @ AieLimitRefusal::Unknown { .. }) => {
            CandidateVerdict::Fatal(Capability::AieLimit(unknown))
        }
        Err(refusal) => CandidateVerdict::TooLong(work, refusal),
    }
}

/// Measured per-invocation tile and host-stream budgets extracted from [`AieCaps`].
#[derive(Clone, Copy)]
struct SearchBudget {
    most_tiles: usize,
    max_host_in: usize,
    max_host_out: usize,
    tile_budget: usize,
}

/// Search tile grids and per-tile streaming modes for one fixed invocation split `[inv_b, inv_m, inv_n]`.
fn search_invocation(
    extents: [usize; 4],
    inv: [usize; 3],
    multiply: AieMultiply,
    target: AieTargetId,
    caps: &AieCaps,
    budget: SearchBudget,
    too_long: &mut Option<(u64, AieLimitRefusal)>,
) -> Result<Option<ContractionTiling>, Capability> {
    let SearchBudget {
        most_tiles,
        max_host_in,
        max_host_out,
        tile_budget,
    } = budget;
    let [batch, m, k, n] = extents;
    let [inv_b, inv_m, inv_n] = inv;
    let (cb, cm, cn) = (batch / inv_b, m / inv_m, n / inv_n);
    let [a_elem, b_elem, c_elem] = contraction_elements(multiply);
    let (eb_a, eb_b, eb_c) = (
        a_elem.byte_width(),
        b_elem.byte_width(),
        c_elem.byte_width(),
    );
    let depth = AieLinkRecipe::FIFO_DEPTH as usize;
    let budget_per_depth = tile_budget / depth;
    let max_grid_tiles = most_tiles.min(max_host_out);

    let tb_divs = bounded_divisors(cb, max_grid_tiles);
    let tm_divs = bounded_divisors(cm, max_grid_tiles);
    let tn_divs = bounded_divisors(cn, max_grid_tiles);

    // Collect valid 3D tile grids within compute-tile and host-stream budgets.
    let mut grids: Vec<[usize; 3]> = Vec::new();
    for &tb in &tb_divs {
        for &tm in &tm_divs {
            if tb * tm > max_grid_tiles {
                continue;
            }
            for &tn in &tn_divs {
                let total = tb * tm * tn;
                if total > max_grid_tiles {
                    continue;
                }
                let host_in = tb * (tm + tn);
                if host_in > max_host_in {
                    continue;
                }
                grids.push([tb, tm, tn]);
            }
        }
    }
    // Order: fewest tiles first; tie-break classic `(1, 1, T)` N-only cuts first, then fewest host input streams.
    grids.sort_by_key(|&[tb, tm, tn]| {
        (
            tb * tm * tn,
            !(tb == 1 && tm == 1),
            tb * (tm + tn),
            tb,
            tm,
            tn,
        )
    });

    let k_step_gran = if multiply.is_fragments() {
        usize::from(kg::FRAGMENT.k)
    } else if b_elem == AieElement::Bf16 && multiply.b_transposed() {
        b_elem.transfer_elements() as usize
    } else {
        1
    };
    let n_step_gran = if multiply.is_fragments() {
        usize::from(kg::FRAGMENT.n)
    } else if b_elem == AieElement::Bf16 && !multiply.b_transposed() {
        b_elem.transfer_elements() as usize
    } else {
        1
    };

    let mut try_tiling =
        |tiling: ContractionTiling| -> Result<Option<ContractionTiling>, Capability> {
            match check_candidate(tiling, multiply, target, caps) {
                CandidateVerdict::Accept(ok) => Ok(Some(ok)),
                CandidateVerdict::TooLong(work, refusal) => {
                    if too_long.as_ref().is_none_or(|&(least, _)| work < least) {
                        *too_long = Some((work, refusal));
                    }
                    Ok(None)
                }
                CandidateVerdict::Reject => Ok(None),
                CandidateVerdict::Fatal(err) => Err(err),
            }
        };

    // Pass 1: Mode K across all candidate tile grids (including whole-tile `k_steps == 1`), preferring fewest
    // compute tiles and classic `(1, 1, T)` N-only cuts before falling back to sequential Mode B / N / M.
    for &[tb, tm, tn] in &grids {
        if cb / tb > 1 {
            continue;
        }
        let tile_m = cm / tm;
        let tile_n = cn / tn;
        let out_elems = tile_m.saturating_mul(tile_n);
        let c_fifo_bytes = depth.saturating_mul(out_elems.saturating_mul(eb_c));
        let ab_per_k = tile_m
            .saturating_mul(eb_a)
            .saturating_add(tile_n.saturating_mul(eb_b));
        let ab_bytes_per_k = depth.saturating_mul(ab_per_k);
        // Try `k_steps == 1` (`run_k == k`) first: no tile-local scratch buffer is needed when the whole K
        // runs in one step.
        if c_fifo_bytes.saturating_add(k.saturating_mul(ab_bytes_per_k)) <= tile_budget
            && let Some(tiling) =
                ContractionTiling::with_grid(extents, inv, [tb, tm, tn], [1, 1, 1])
            && let Some(found) = try_tiling(tiling)?
        {
            return Ok(Some(found));
        }
        // For `k_steps > 1` (`run_k < k`), a BF16-result contraction reserves an `F32` scratch buffer of
        // `out_elems * 4` bytes on the tile in addition to the double-buffered FIFOs.
        let scratch_bytes = if multiply.narrow_output() {
            out_elems.saturating_mul(4)
        } else {
            0
        };
        let fixed_bytes = c_fifo_bytes.saturating_add(scratch_bytes);
        if fixed_bytes < tile_budget
            && k > k_step_gran
            && let Some(raw_k) = (tile_budget - fixed_bytes).checked_div(ab_bytes_per_k)
        {
            let max_run_k = raw_k.min(k - 1);
            let top = (max_run_k / k_step_gran) * k_step_gran;
            let mut run_k = top;
            while run_k >= k_step_gran {
                if k.is_multiple_of(run_k) {
                    let k_steps = k / run_k;
                    if let Some(tiling) =
                        ContractionTiling::with_grid(extents, inv, [tb, tm, tn], [1, 1, k_steps])
                        && let Some(found) = try_tiling(tiling)?
                    {
                        return Ok(Some(found));
                    }
                }
                run_k -= k_step_gran;
            }
        }
    }

    // Pass 2: Mode B (batch streaming), Mode N (column streaming, e.g. vocab head), and Mode M (row streaming).
    for [tb, tm, tn] in grids {
        let b_per_tile = cb / tb;
        let tile_m = cm / tm;
        let tile_n = cn / tn;

        // Mode B: batch slices streamed per tile (`b_per_tile > 1`), no other streaming axis allowed.
        if b_per_tile > 1 {
            if let Some(tiling) =
                ContractionTiling::with_grid(extents, inv, [tb, tm, tn], [1, 1, 1])
                && let Some(found) = try_tiling(tiling)?
            {
                return Ok(Some(found));
            }
            continue;
        }

        // Mode N: hold `A[tile_m, k]`, stream `B` and `C` along `N` (`n_steps > 1`, `k_steps == 1`).
        let a_bytes = tile_m.saturating_mul(k).saturating_mul(eb_a);
        let bc_per_n = k
            .saturating_mul(eb_b)
            .saturating_add(tile_m.saturating_mul(eb_c));
        if a_bytes < budget_per_depth
            && tile_n > n_step_gran
            && let Some(raw_n) = (budget_per_depth - a_bytes).checked_div(bc_per_n)
        {
            let max_run_n = raw_n.min(tile_n - 1);
            let top = (max_run_n / n_step_gran) * n_step_gran;
            let mut run_n = top;
            while run_n >= n_step_gran {
                if tile_n.is_multiple_of(run_n) {
                    let n_steps = tile_n / run_n;
                    if n_steps > 1
                        && let Some(tiling) = ContractionTiling::with_grid(
                            extents,
                            inv,
                            [tb, tm, tn],
                            [1, n_steps, 1],
                        )
                        && let Some(found) = try_tiling(tiling)?
                    {
                        return Ok(Some(found));
                    }
                }
                run_n -= n_step_gran;
            }
        }

        // Mode M: hold `B[k, tile_n]`, stream `A` and `C` along `M` (`m_steps > 1`, `k_steps == 1`).
        let b_bytes = k.saturating_mul(tile_n).saturating_mul(eb_b);
        let ac_per_m = k
            .saturating_mul(eb_a)
            .saturating_add(tile_n.saturating_mul(eb_c));
        if b_bytes < budget_per_depth
            && tile_m > 1
            && let Some(raw_m) = (budget_per_depth - b_bytes).checked_div(ac_per_m)
        {
            let max_run_m = raw_m.min(tile_m - 1);
            for run_m in (1..=max_run_m).rev() {
                if tile_m.is_multiple_of(run_m) {
                    let m_steps = tile_m / run_m;
                    if m_steps > 1
                        && let Some(tiling) = ContractionTiling::with_grid(
                            extents,
                            inv,
                            [tb, tm, tn],
                            [m_steps, 1, 1],
                        )
                        && let Some(found) = try_tiling(tiling)?
                    {
                        return Ok(Some(found));
                    }
                }
            }
        }
    }

    Ok(None)
}

/// Choose the [`ContractionTiling`] of `[batch, m, k, n]` multiplying with `multiply` for `caps`:
///
/// 1. First searches single-invocation cuts (`inv = [1, 1, 1]`): fewest compute tiles, preferring classic
///    `N`-only cuts and fewest runs per tile.
/// 2. If no single-invocation cut fits tile memory, DMA limits, and `core_work_per_run`, searches
///    multi-invocation cuts `[inv_b, inv_m, inv_n]` (`1 < inv_b * inv_m * inv_n <= MAX_INVOCATIONS`) ordered
///    by fewest sequential invocations first (preferring batch/M cuts over strided N cuts), reusing one linked
///    chunk artifact and one hardware context.
///
/// Every candidate is checked against the exact same [`validate_region_recipe`] and `core_work_per_run` rules
/// packaging and the loader enforce. Unmeasured limits refuse by name; shapes that fit memory/DMA but exceed
/// `core_work_per_run` refuse with [`Capability::AieLimit`]; shapes no cut fits refuse with
/// [`Capability::AieSchedule`].
pub(crate) fn choose_tiling(
    extents: [usize; 4],
    multiply: AieMultiply,
    target: AieTargetId,
    caps: &AieCaps,
) -> Result<ContractionTiling, Capability> {
    let [batch, m, k, n] = extents;
    if [batch, m, k, n].contains(&0) {
        return Err(Capability::AieSchedule);
    }
    if multiply.b_transposed() && batch > 1 {
        return Err(Capability::AieSchedule);
    }
    // Early unmeasured-limit checks (same order/names as before).
    let need = |limit: Queried<u32>, name: &'static str| match limit {
        Queried::Known(v) => Ok(v as usize),
        Queried::Unknown => Err(Capability::AieLimit(AieLimitRefusal::Unknown {
            limit: name,
        })),
    };
    let most_tiles = need(caps.region.compute_tiles, "compute tiles")?;
    let max_host_in = need(caps.region.host_input_streams, "host input streams")?;
    let max_host_out = need(caps.region.host_output_streams, "host output streams")?;
    let tile_budget = match caps.tile_local_bytes {
        Queried::Known(bytes) => usize::try_from(bytes).unwrap_or(usize::MAX),
        Queried::Unknown => {
            return Err(Capability::AieLimit(AieLimitRefusal::Unknown {
                limit: "link recipe tile-local bytes",
            }));
        }
    };
    let work_limit = match caps.region.core_work_per_run {
        Queried::Known(limit) => limit,
        Queried::Unknown => {
            return Err(Capability::AieLimit(AieLimitRefusal::Unknown {
                limit: "core work per run",
            }));
        }
    };

    // Quick fragment check: `k` and `n` must be multiples of 8 regardless of splitting.
    if multiply.is_fragments()
        && (!k.is_multiple_of(usize::from(kg::FRAGMENT.k))
            || !n.is_multiple_of(usize::from(kg::FRAGMENT.n)))
    {
        return Err(Capability::AieSchedule);
    }

    let budget = SearchBudget {
        most_tiles,
        max_host_in,
        max_host_out,
        tile_budget,
    };
    let mut too_long: Option<(u64, AieLimitRefusal)> = None;

    // 1. Single invocation first.
    if let Some(found) = search_invocation(
        extents,
        [1, 1, 1],
        multiply,
        target,
        caps,
        budget,
        &mut too_long,
    )? {
        return Ok(found);
    }

    // 2. Multi-invocation cuts, fewest sequential invocations first.
    let [_, b_elem, _] = contraction_elements(multiply);
    let n_chunk_gran = if multiply.is_fragments() {
        usize::from(kg::FRAGMENT.n)
    } else if b_elem == AieElement::Bf16 && !multiply.b_transposed() {
        b_elem.transfer_elements() as usize
    } else {
        1
    };
    let max_grid_tiles = most_tiles.min(max_host_out).max(1) as u64;

    let inv_b_divs = bounded_divisors(batch, MAX_INVOCATIONS);
    let mut inv_candidates: Vec<[usize; 3]> = Vec::new();
    for &inv_b in &inv_b_divs {
        let cb = batch / inv_b;
        let rem_b = MAX_INVOCATIONS / inv_b;
        let inv_m_divs = if cb == 1 {
            bounded_divisors(m, rem_b)
        } else {
            vec![1]
        };
        for &inv_m in &inv_m_divs {
            let rem_bm = rem_b / inv_m;
            for inv_n in bounded_divisors(n, rem_bm) {
                if inv_b == 1 && inv_m == 1 && inv_n == 1 {
                    continue;
                }
                let cn = n / inv_n;
                if !cn.is_multiple_of(n_chunk_gran) {
                    continue;
                }
                inv_candidates.push([inv_b, inv_m, inv_n]);
            }
        }
    }
    // Order: fewest total invocations first; tie-break keeping `inv_n == 1` (contiguous B and C) first.
    inv_candidates.sort_by_key(|&[ib, im, in_]| (ib * im * in_, in_ > 1, in_, im, ib));

    for inv @ [inv_b, inv_m, inv_n] in inv_candidates {
        // Lower-bound work prune: even with every available tile, a chunk whose minimum possible per-tile MACs
        // already exceed `work_limit` cannot pass `core_work_per_run`.
        let chunk_outputs = ((batch / inv_b) as u64)
            .saturating_mul((m / inv_m) as u64)
            .saturating_mul((n / inv_n) as u64);
        let min_tile_outputs = chunk_outputs.div_ceil(max_grid_tiles);
        let min_work = min_tile_outputs.saturating_mul((k as u64).saturating_add(2));
        if min_work > work_limit {
            continue;
        }
        if let Some(found) =
            search_invocation(extents, inv, multiply, target, caps, budget, &mut too_long)?
        {
            return Ok(found);
        }
    }

    Err(too_long.map_or(Capability::AieSchedule, |(_, refusal)| {
        Capability::AieLimit(refusal)
    }))
}

#[cfg(test)]
mod tests;
