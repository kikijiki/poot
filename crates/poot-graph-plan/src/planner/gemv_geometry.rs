//! The packed decode Gemv's launch geometry as the argmin of a cost model (POOT-1550 D4, POOT-1562).
//!
//! A geometry is `(cols, rows, run, depth)` over the device's workgroup width. The planner enumerates every one the
//! format's decode admits and the lane's registers hold ([`poot_kernelgen::packed_gemv_body_cost`] refuses the rest by
//! the generator's own bound), scores each with the model below and takes the cheapest. Nothing is keyed on a model, a
//! shape or a format: the format enters only through its descriptor's run sharing and the cost of the body its
//! descriptor emits, and the device only through [`poot_target::calibration::GemvDevice`].
//!
//! A Gemv is a loop of trips, each a lane's run of `K` elements of each of its rows. A unit holds whole workgroups
//! (`resident_lanes / width` of them), so a grid past that residency runs in as many rounds as it takes and the busiest
//! unit of a round holds the ceiling of an even share of the workgroups. The dispatch lasts its fixed cost plus its
//! rounds of trips, and a trip costs the larger of two things:
//!
//! - its work: the busiest unit's issue of its warps' instructions or its L1's service of their cache lines, whichever
//!   is more. Every column group of a warp pays its own activation read: the L1 serves an instruction by its lanes'
//!   addresses, so identical addresses in several groups are not shared for free (POOT-1611, measured on sm_120);
//! - one warp's own chain: its DRAM latency plus the dependent instructions it issues after the load lands, spread over
//!   the `depth` trips a lane keeps in flight. The unit's other warps issue meanwhile, so the chain does not grow with
//!   their number: it binds only where too few warps are resident to cover the latency (Little's law).
//!
//! The figures are `GemvDevice`'s, each with its provenance: a measured device's are identified from its geometry sweep,
//! an unmeasured one's are priors and its plan says so. Register residency (a unit holds fewer workgroups when a lane's
//! registers fill the file) is not modelled.

use poot_graph_ir::{Atom, RedOp, RowRegion, RowStep};
use poot_kernelgen::{
    GemvBodyCost, GemvPrologue, GemvRows, LoadDepth, PackedRunSharing, WarpLaneMap,
};
use poot_quant::WeightFormat;
use poot_target::calibration::GemvDevice;
use poot_target::{Backend, BufferStorage, DeviceCaps, Queried, SubgroupSupport};

use crate::kernel_mapping::{
    check_widening_step, float_region_leaf_storage, map_fused_input, map_fused_op, map_row_value,
};
use crate::planner::PlanCtx;
use crate::predicates::{GemvLaunch, gemv_launch};
use crate::refusal::Site;
use crate::{Capability, PlanError, value_ids};

/// The refusal of a launch no geometry of which fits: with no workgroup limit it is every geometry exceeding the lane's
/// registers.
pub(crate) const NO_GEOMETRY: poot_kernelgen::KernelGenError =
    poot_kernelgen::KernelGenError::Unsupported {
        request: "packed_gemv_geometry",
        reason: "no Gemv geometry fits the launch",
    };

/// The lane runs a decode Gemv offers, longest first: the runs the generator's register bound sweeps (a vector
/// activation read needs a multiple of four).
const RUNS: [u32; 4] = [32, 16, 8, 4];

/// The columns per workgroup a Gemv offers: each a power of two the workgroup width divides. A weight row is
/// contiguous along `K`, so fewer columns give each row more lanes.
const COLS: [u32; 6] = [1, 2, 4, 8, 16, 32];

/// What a packed Gemv launch is over: the dot products it computes and the extents they share.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemvSite {
    /// The dot products launched.
    pub(crate) outputs: usize,
    /// The outputs of one block (one activation row): a lane's rows lie within one, so its rows divide it.
    pub(crate) out_per_block: usize,
    /// The depth of each dot product.
    pub(crate) k: usize,
    /// The most workgroups the launch may have, where a launch past it is refused rather than folded.
    pub(crate) workgroup_limit: Option<usize>,
}

/// The lane runs the decode of a format that shares `sharing` across a run takes: a decode that shares a run's factors
/// up to a factor run takes only the runs that divide it (a run that does not decodes every element's factors, a cliff
/// the model does not see), any other the whole set. A factor run no run divides takes one element.
fn runs_of(sharing: PackedRunSharing) -> Vec<u32> {
    let runs: Vec<u32> = RUNS
        .into_iter()
        .filter(|&run| match sharing {
            PackedRunSharing::FactorRun { factor_run } => factor_run.is_multiple_of(run as usize),
            PackedRunSharing::WholeRow | PackedRunSharing::Elementwise => true,
        })
        .collect();
    if runs.is_empty() { vec![1] } else { runs }
}

/// The lanes one warp issues together: the largest subgroup the device reports, else the 32 lanes of the narrowest.
fn warp_lanes(caps: &DeviceCaps) -> u32 {
    match caps.subgroup {
        Queried::Known(SubgroupSupport::Present { max_size, .. }) if max_size > 0 => max_size,
        _ => 32,
    }
}

/// Greatest common divisor of two extents (`gcd(a, 0) == a`).
pub(crate) fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Greatest common divisor across a slice of output extents.
pub(crate) fn gcd_extents(ns: &[usize]) -> usize {
    ns.iter().copied().fold(0, gcd)
}

/// Modelled cycles of a Gemv `geometry` launching `workgroups` workgroups of depth `k` with trips costing `body` on
/// `device`, `units` compute units, with optional LDS occupancy cap (`lds_bytes` per workgroup out of `cap_lds_bytes`).
fn modelled_cycles_for_workgroups_with_lds(
    geometry: &Geometry,
    workgroups: usize,
    k: usize,
    body: &poot_kernelgen::GemvBodyCost,
    lds_bytes: u64,
    cap_lds_bytes: u64,
    (device, units, warp): (GemvDevice, u32, u32),
) -> f64 {
    let lanes_per_col = geometry.width / geometry.cols;
    let trips = k.div_ceil(lanes_per_col as usize * geometry.run as usize) as f64;
    let per_unit_lanes = (device.resident_lanes / geometry.width).max(1) as usize;
    let per_unit_lds = if lds_bytes == 0 || cap_lds_bytes == 0 {
        usize::MAX
    } else {
        (cap_lds_bytes / lds_bytes).max(1) as usize
    };
    let per_unit = per_unit_lanes.min(per_unit_lds).max(1);
    let rounds = workgroups.div_ceil(units as usize * per_unit).max(1);
    let busiest = workgroups.div_ceil(rounds).div_ceil(units as usize);
    let warps_per_unit = (busiest * geometry.width as usize) as f64 / f64::from(warp);
    let lines = body.lines_per_trip(WarpLaneMap {
        warp_lanes: warp,
        lanes_per_col,
    });
    let issue = warps_per_unit * f64::from(body.warp_instructions) / device.issue_per_cycle;
    let service = warps_per_unit * lines / device.l1_lines_per_cycle;
    let work = issue.max(service);
    let chain = (device.dram_latency_cycles
        + f64::from(body.warp_instructions) * device.dependent_issue_cycles)
        / f64::from(geometry.depth);
    let trip = work.max(chain);
    device.dispatch_cycles + rounds as f64 * trips * trip
}

/// Modelled cycles of a Gemv `geometry` launching `workgroups` workgroups of depth `k` with trips costing `body` on
/// `device`, `units` compute units.
fn modelled_cycles_for_workgroups(
    geometry: &Geometry,
    workgroups: usize,
    k: usize,
    body: &poot_kernelgen::GemvBodyCost,
    device_facts: (GemvDevice, u32, u32),
) -> f64 {
    modelled_cycles_for_workgroups_with_lds(geometry, workgroups, k, body, 0, 0, device_facts)
}

/// The modelled cycles of a Gemv `geometry` over `site` with trips costing `body` on `device`, `units` compute units.
fn modelled_cycles(
    geometry: &Geometry,
    site: GemvSite,
    body: &poot_kernelgen::GemvBodyCost,
    device_facts: (GemvDevice, u32, u32),
) -> f64 {
    let workgroups = site
        .outputs
        .div_ceil((geometry.cols * geometry.rows) as usize);
    modelled_cycles_for_workgroups(geometry, workgroups, site.k, body, device_facts)
}

/// One geometry the model scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    width: u32,
    cols: u32,
    rows: u32,
    run: u32,
    depth: u32,
}

/// The launch of the cheapest geometry the model scores for a `format` Gemv over `site`, or `None` when no geometry
/// fits the workgroup limit. Ties go to the geometry that holds fewer registers (fewer rows, then a shallower
/// pipeline), so a geometry is deepened only for a modelled gain.
///
/// A candidate the generator refuses for registers is not a candidate; any other refusal (a descriptor the decode
/// cannot state) is the site's.
pub(crate) fn packed_gemv_geometry(
    site: Site<'_>,
    shape: GemvSite,
    format: WeightFormat,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Option<GemvLaunch>, PlanError> {
    let launch = caps.gemm_launch();
    let device = launch.calibrated.figures().packed_gemv;
    let units = caps.compute_units.known().map_or(1, |units| units.max(1));
    let warp = warp_lanes(caps);
    let width = launch.gemv_width;
    let sharing = poot_kernelgen::packed_run_sharing(format)
        .map_err(|error| site.refuse(Capability::KernelGen(error)))?;
    let mut best: Option<(f64, Geometry)> = None;
    let mut refusal = None;
    for rows in 1..=GemvRows::MAX {
        if !shape.out_per_block.is_multiple_of(rows as usize) {
            continue;
        }
        for depth in 1..=LoadDepth::MAX {
            for run in runs_of(sharing) {
                for cols in COLS.into_iter().filter(|&cols| width.is_multiple_of(cols)) {
                    let geometry = Geometry {
                        width,
                        cols,
                        rows,
                        run,
                        depth,
                    };
                    let pinned = site.packed_gemv_pin().is_none_or(|pin| {
                        (pin.cols, pin.rows, pin.run, pin.depth) == (cols, rows, run, depth)
                    });
                    if !pinned {
                        continue;
                    }
                    let fits = shape.workgroup_limit.is_none_or(|limit| {
                        shape.outputs.div_ceil((cols * rows) as usize) <= limit
                    });
                    if !fits {
                        continue;
                    }
                    let candidate = launch_of(geometry);
                    let body = match poot_kernelgen::packed_gemv_body_cost(
                        format,
                        candidate.schedule(backend, shape.k),
                        caps,
                    ) {
                        Ok(body) => body,
                        Err(error) => {
                            refusal = Some(error);
                            continue;
                        }
                    };
                    let cycles = modelled_cycles(&geometry, shape, &body, (device, units, warp));
                    if best.is_none_or(|(least, _)| cycles < least * (1.0 - 1e-9)) {
                        best = Some((cycles, geometry));
                    }
                }
            }
        }
    }
    match (best, refusal) {
        (Some((_, geometry)), _) => Ok(Some(launch_of(geometry))),
        (None, Some(error)) => Err(site.refuse(Capability::KernelGen(error))),
        (None, None) => Ok(None),
    }
}

/// Best launch and modelled cycles for a grid-partitioned `Separate` packed sibling Gemv over `ns` (`rows` dividing
/// `gcd(ns)` and `sum_i ceil(N_i / (cols * rows)) <= caps.max_grid[0]`), or for a single packed Gemv when `ns = &[n]`.
pub(crate) fn packed_sibling_separate_geometry(
    pin: Option<crate::PackedGemvPin>,
    ns: &[usize],
    k: usize,
    format: WeightFormat,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Option<(GemvLaunch, f64)>, poot_kernelgen::KernelGenError> {
    let launch = caps.gemm_launch();
    let device = launch.calibrated.figures().packed_gemv;
    let units = caps.compute_units.known().map_or(1, |u| u.max(1));
    let warp = warp_lanes(caps);
    let width = launch.gemv_width;
    let limit = caps.max_grid[0] as usize;
    let gcd_n = gcd_extents(ns);
    if gcd_n == 0 {
        return Ok(None);
    }
    let sharing = poot_kernelgen::packed_run_sharing(format)?;
    let mut best: Option<(f64, Geometry)> = None;
    let mut refusal = None;
    for rows in 1..=GemvRows::MAX {
        if !gcd_n.is_multiple_of(rows as usize) {
            continue;
        }
        for depth in 1..=LoadDepth::MAX {
            for run in runs_of(sharing) {
                for cols in COLS.into_iter().filter(|&cols| width.is_multiple_of(cols)) {
                    let pinned = pin.is_none_or(|pin| {
                        (pin.cols, pin.rows, pin.run, pin.depth) == (cols, rows, run, depth)
                    });
                    if !pinned {
                        continue;
                    }
                    let cols_per_wg = (cols * rows) as usize;
                    let Some(workgroups) = ns
                        .iter()
                        .try_fold(0usize, |acc, &n| acc.checked_add(n.div_ceil(cols_per_wg)))
                    else {
                        continue;
                    };
                    if workgroups > limit {
                        continue;
                    }
                    let geometry = Geometry {
                        width,
                        cols,
                        rows,
                        run,
                        depth,
                    };
                    let candidate = launch_of(geometry);
                    let body = match poot_kernelgen::packed_gemv_body_cost(
                        format,
                        candidate.schedule(backend, k),
                        caps,
                    ) {
                        Ok(body) => body,
                        Err(error) => {
                            refusal = Some(error);
                            continue;
                        }
                    };
                    let cycles = modelled_cycles_for_workgroups(
                        &geometry,
                        workgroups,
                        k,
                        &body,
                        (device, units, warp),
                    );
                    if best.is_none_or(|(least, _)| cycles < least * (1.0 - 1e-9)) {
                        best = Some((cycles, geometry));
                    }
                }
            }
        }
    }
    match (best, refusal) {
        (Some((cycles, geometry)), _) => Ok(Some((launch_of(geometry), cycles))),
        (None, Some(error)) => Err(error),
        (None, None) => Ok(None),
    }
}

/// Best launch and modelled cycles for a co-located `Combined` packed sibling Gemv over `siblings` equal-`n` weights
/// (`site.outputs = m * site.out_per_block`, with `rows` dividing `site.out_per_block` so no lane straddles activation
/// rows), enforcing the combined loop register budget, workgroup LDS limit, and `site.workgroup_limit` / `caps.max_grid[0]`.
pub(crate) fn packed_sibling_combined_geometry(
    pin: Option<crate::PackedGemvPin>,
    site: GemvSite,
    format: WeightFormat,
    siblings: usize,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Option<(GemvLaunch, f64)>, poot_kernelgen::KernelGenError> {
    let launch = caps.gemm_launch();
    let device = launch.calibrated.figures().packed_gemv;
    let units = caps.compute_units.known().map_or(1, |u| u.max(1));
    let warp = warp_lanes(caps);
    let width = launch.gemv_width;
    let limit = site.workgroup_limit.map_or(caps.max_grid[0] as usize, |l| {
        l.min(caps.max_grid[0] as usize)
    });
    let GemvSite {
        outputs,
        out_per_block,
        k,
        ..
    } = site;
    if outputs == 0 || out_per_block == 0 {
        return Ok(None);
    }
    let sharing = poot_kernelgen::packed_run_sharing(format)?;
    let mut best: Option<(f64, Geometry)> = None;
    let mut refusal = None;
    for rows in 1..=GemvRows::MAX {
        if !out_per_block.is_multiple_of(rows as usize) {
            continue;
        }
        for depth in 1..=LoadDepth::MAX {
            for run in runs_of(sharing) {
                for cols in COLS.into_iter().filter(|&cols| width.is_multiple_of(cols)) {
                    let pinned = pin.is_none_or(|pin| {
                        (pin.cols, pin.rows, pin.run, pin.depth) == (cols, rows, run, depth)
                    });
                    if !pinned {
                        continue;
                    }
                    let workgroups = outputs.div_ceil((cols * rows) as usize);
                    if workgroups > limit {
                        continue;
                    }
                    let geometry = Geometry {
                        width,
                        cols,
                        rows,
                        run,
                        depth,
                    };
                    let candidate = launch_of(geometry);
                    let body = match poot_kernelgen::GemvBodyCost::of_packed_sibling(
                        format,
                        siblings,
                        candidate.schedule(backend, k),
                        caps,
                    ) {
                        Ok(body) => body,
                        Err(error) => {
                            refusal = Some(error);
                            continue;
                        }
                    };
                    let cycles = modelled_cycles_for_workgroups(
                        &geometry,
                        workgroups,
                        k,
                        &body,
                        (device, units, warp),
                    );
                    if best.is_none_or(|(least, _)| cycles < least * (1.0 - 1e-9)) {
                        best = Some((cycles, geometry));
                    }
                }
            }
        }
    }
    match (best, refusal) {
        (Some((cycles, geometry)), _) => Ok(Some((launch_of(geometry), cycles))),
        (None, Some(error)) => Err(error),
        (None, None) => Ok(None),
    }
}

/// Planned launch and `GemvDevice`-modelled cycles for a grid-partitioned `Separate` dense sibling Gemv over `ns` (or
/// a single dense Gemv when `ns = &[n]`).
pub(crate) fn dense_sibling_separate_launch(
    ns: &[usize],
    k: usize,
    storage: BufferStorage,
    cols_pin: Option<u32>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Option<(GemvLaunch, f64)> {
    let total_outputs = ns.iter().copied().try_fold(0usize, usize::checked_add)?;
    if total_outputs == 0 || ns.contains(&0) {
        return None;
    }
    let planned = gemv_launch(total_outputs, caps);
    let launch = match cols_pin {
        Some(cols) if cols == 0 || !planned.width.is_multiple_of(cols) => return None,
        Some(cols) => GemvLaunch { cols, ..planned },
        None => planned,
    };
    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
    let workgroups = ns
        .iter()
        .try_fold(0usize, |acc, &n| acc.checked_add(n.div_ceil(cols_per_wg)))?;
    if workgroups > caps.max_grid[0] as usize {
        return None;
    }
    let lds_bytes = u64::from(launch.rows.get())
        .saturating_mul(u64::from(launch.width))
        .saturating_mul(size_of::<f32>() as u64);
    if lds_bytes > u64::from(caps.lds_bytes) {
        return None;
    }
    let body =
        poot_kernelgen::GemvBodyCost::of_dense(storage, launch.schedule(backend, k), caps).ok()?;
    let gemm = caps.gemm_launch();
    let device = gemm.calibrated.figures().packed_gemv;
    let units = caps.compute_units.known().map_or(1, |u| u.max(1));
    let warp = warp_lanes(caps);
    let geometry = Geometry {
        width: launch.width,
        cols: launch.cols,
        rows: launch.rows.get(),
        run: launch.unroll,
        depth: launch.depth.get(),
    };
    let cycles =
        modelled_cycles_for_workgroups(&geometry, workgroups, k, &body, (device, units, warp));
    Some((launch, cycles))
}

/// Planned launch for a co-located `Combined` dense sibling Gemv over `siblings` equal-`n` weights, checking the
/// combined loop register budget, workgroup LDS limit, and `caps.max_grid[0]`.
pub(crate) fn dense_sibling_combined_launch(
    n: usize,
    k: usize,
    storage: BufferStorage,
    siblings: usize,
    cols_pin: Option<u32>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Option<GemvLaunch> {
    if n == 0 {
        return None;
    }
    let planned = gemv_launch(n, caps);
    let launch = match cols_pin {
        Some(cols) if cols == 0 || !planned.width.is_multiple_of(cols) => return None,
        Some(cols) => GemvLaunch { cols, ..planned },
        None => planned,
    };
    let cols_per_wg = (launch.cols * launch.rows.get()) as usize;
    if n.div_ceil(cols_per_wg) > caps.max_grid[0] as usize {
        return None;
    }
    let lds_bytes = (siblings as u64)
        .saturating_mul(u64::from(launch.rows.get()))
        .saturating_mul(u64::from(launch.width))
        .saturating_mul(size_of::<f32>() as u64);
    if lds_bytes > u64::from(caps.lds_bytes) {
        return None;
    }
    let schedule = launch.schedule(backend, k);
    schedule
        .require_sibling_gemv_registers(
            poot_kernelgen::StagedWeight::Dense {
                bits: poot_kernelgen::dense_value_bits(storage),
            },
            siblings,
            caps,
            "sibling_gemv",
        )
        .ok()?;
    Some(launch)
}

/// Planned GEMV consumer parameters used by the prologue-fusion cost model.
#[derive(Clone, Debug)]
pub(crate) struct PrologueConsumerPlan {
    pub(crate) launch: GemvLaunch,
    pub(crate) workgroups: usize,
    pub(crate) existing_lds_arrays: usize,
    pub(crate) body: GemvBodyCost,
}

/// Summary of the candidate single-row prologue for the joint `GemvDevice` cost model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrologueWorkSummary {
    /// Reduction width `K`.
    pub(crate) k: usize,
    /// Sum of distinct external leaf byte footprints read by the prologue.
    pub(crate) input_bytes: usize,
    /// Number of `RowStep::Reduce` steps in the prologue.
    pub(crate) n_reduces: usize,
    /// Number of `RowStep::Pointwise` steps in the prologue.
    pub(crate) n_pointwise: usize,
}

/// Whether `backend` and `caps` admit `SubgroupShuffleXor` reductions inside a GEMV prologue of
/// `width` lanes (matching `row_parallel_schedule`).
pub(crate) fn prologue_uses_subgroup_reduce(
    backend: Backend,
    caps: &DeviceCaps,
    width: usize,
) -> bool {
    let support = poot_codegen::capability(backend.into());
    let collective = poot_kernel_ir::COLLECTIVE_LANES as usize;
    let max_sg_width = collective * collective;
    let subgroup_ok = matches!(
        caps.subgroup,
        Queried::Known(SubgroupSupport::Present { min_size, max_size })
            if support.subgroup_shuffle
                && min_size >= poot_kernel_ir::COLLECTIVE_LANES
                && (max_size as usize).is_power_of_two()
                && width >= (max_size as usize).max(collective)
    );
    subgroup_ok && width >= collective && width <= max_sg_width && width.is_power_of_two()
}

/// Build the kernelgen [`GemvPrologue`] for a single-row [`RowRegion`] attached to `ctx.eqn`.
pub(super) fn build_gemv_prologue(
    site: Site<'_>,
    ctx: &PlanCtx<'_>,
    pro: &RowRegion,
    k: usize,
    width: usize,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<GemvPrologue, PlanError> {
    let PlanCtx {
        g,
        eqn,
        views,
        const_lanes,
        ..
    } = *ctx;
    let ids = value_ids(eqn);
    if !pro.side_outputs.is_empty() || pro.narrowed_output().is_some() || ids.len() < pro.n_inputs {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let leaf_ids = &ids[..pro.n_inputs];
    // Reject any literal operand inside the prologue prefix.
    if eqn.inputs.len() < pro.n_inputs
        || eqn.inputs[..pro.n_inputs]
            .iter()
            .any(|atom| !matches!(atom, Atom::Value(_)))
    {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    let steps = pro
        .steps
        .iter()
        .map(|st| {
            Ok(match st {
                RowStep::Pointwise { op, inputs } => {
                    check_widening_step(site, *op, inputs, |id| id.index() < pro.n_inputs)?;
                    poot_kernelgen::RowOp::Pointwise {
                        op: map_fused_op(site, *op)?,
                        inputs: inputs
                            .iter()
                            .map(|o| map_fused_input(site, o, pro.n_inputs))
                            .collect::<Result<Vec<_>, PlanError>>()?,
                    }
                }
                RowStep::Reduce { op, input } => poot_kernelgen::RowOp::Reduce {
                    op: match op {
                        RedOp::Sum => poot_kernelgen::RowReduce::Sum,
                        RedOp::Max => poot_kernelgen::RowReduce::Max,
                    },
                    input: map_fused_input(site, input, pro.n_inputs)?,
                },
                RowStep::Reshape { .. }
                | RowStep::Rope { .. }
                | RowStep::WriteSlice { .. }
                | RowStep::ScatterRows { .. } => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
            })
        })
        .collect::<Result<Vec<_>, PlanError>>()?;
    let leaf_storage = leaf_ids
        .iter()
        .enumerate()
        .map(|(j, &id)| {
            let packed = const_lanes.packed(j);
            float_region_leaf_storage(site, g.aval(id).dtype, packed)
        })
        .collect::<Result<Vec<_>, PlanError>>()?;
    let leaves = leaf_ids
        .iter()
        .map(|&id| {
            let shape = g.aval(id).shape.clone();
            let layout = views
                .get(&id)
                .map(|view| view.layout.clone())
                .unwrap_or_else(|| poot_kernelgen::Layout::contiguous(&shape));
            poot_kernelgen::ViewOperand { shape, layout }
        })
        .collect();
    let kernel = poot_kernelgen::RowKernel {
        n_leaves: pro.n_inputs,
        leaf_storage,
        n_cols: k,
        steps,
        output: map_row_value(pro.output, pro.n_inputs),
        side_outputs: Vec::new(),
    };
    Ok(GemvPrologue {
        kernel,
        leaves,
        subgroup_reduce: prologue_uses_subgroup_reduce(backend, caps, width),
    })
}

/// Joint `GemvDevice` cycle comparison deciding whether folding `summary` into every consumer in
/// `consumers` beats running a standalone `FusedRow` plus the unfused GEMV consumer(s).
///
/// Accounts for:
/// - Eliminating the standalone `FusedRow` dispatch (`device.dispatch_cycles` + global read/write),
/// - Eliminating global `Stream::Activation` L1 cache-line requests inside each consumer's `K` loop
///   via [`GemvBodyCost::without_activation_loads`],
/// - LDS occupancy throttling (`(caps.lds_bytes / total_lds).max(1)`) from staging `act_lds[0..K]`,
/// - Per-round redundant prologue reads, ALU, and barriers across all rounds on the busiest CU.
pub(crate) fn prologue_fusion_wins(
    summary: PrologueWorkSummary,
    consumers: &[PrologueConsumerPlan],
    backend: Backend,
    caps: &DeviceCaps,
) -> bool {
    const CACHE_LINE_BYTES: f64 = 128.0;
    const PROLOGUE_BARRIER_CYCLES: f64 = 40.0;

    if consumers.is_empty() || summary.k == 0 {
        return false;
    }
    let device = caps.gemm_launch().calibrated.figures().packed_gemv;
    let units = caps.compute_units.known().map_or(1, |u| u.max(1));
    let warp = warp_lanes(caps);
    let cap_lds = u64::from(caps.lds_bytes);
    let act_lds_bytes = (summary.k as u64).saturating_mul(size_of::<f32>() as u64);

    let input_lines = (summary.input_bytes as f64 / CACHE_LINE_BYTES)
        .ceil()
        .max(1.0);
    let output_lines = ((summary.k * size_of::<f32>()) as f64 / CACHE_LINE_BYTES)
        .ceil()
        .max(1.0);
    let step_insts = ((summary.n_reduces.max(1) + 1) * (summary.n_pointwise + 2)) as f64;
    let barriers = (summary.n_reduces as f64 * 2.0 + 1.0) * PROLOGUE_BARRIER_CYCLES;

    // Baseline: standalone FusedRow dispatch (1 workgroup on 1 CU) + all unfused GEMV consumers.
    let row_width = consumers[0].launch.width as usize;
    let row_warps = (row_width as f64 / f64::from(warp)).max(1.0);
    let standalone_row_cycles = device.dispatch_cycles
        + device.dram_latency_cycles
        + (input_lines + output_lines) / device.l1_lines_per_cycle
        + row_warps * (summary.k.div_ceil(row_width) as f64 * step_insts) / device.issue_per_cycle
        + barriers;

    let mut baseline_cycles = standalone_row_cycles;
    let mut fused_cycles = 0.0f64;

    for (idx, consumer) in consumers.iter().enumerate() {
        let width = consumer.launch.width as usize;
        let existing_lds = (consumer.existing_lds_arrays as u64)
            .saturating_mul(width as u64)
            .saturating_mul(size_of::<f32>() as u64);
        let extra_red_lds =
            if consumer.existing_lds_arrays == 0 && summary.n_reduces > 0 && width > 1 {
                let red_len = if prologue_uses_subgroup_reduce(backend, caps, width) {
                    (width / poot_kernel_ir::COLLECTIVE_LANES as usize).max(1)
                } else {
                    width
                };
                (red_len as u64).saturating_mul(size_of::<f32>() as u64)
            } else {
                0
            };
        let total_lds = existing_lds
            .saturating_add(act_lds_bytes)
            .saturating_add(extra_red_lds);
        if total_lds > cap_lds {
            return false;
        }
        let geom = Geometry {
            width: consumer.launch.width,
            cols: consumer.launch.cols,
            rows: consumer.launch.rows.get(),
            run: consumer.launch.unroll,
            depth: consumer.launch.depth.get(),
        };
        let base_gemv = modelled_cycles_for_workgroups_with_lds(
            &geom,
            consumer.workgroups,
            summary.k,
            &consumer.body,
            existing_lds,
            cap_lds,
            (device, units, warp),
        );
        baseline_cycles += base_gemv;

        let fused_body = consumer.body.without_activation_loads();
        let fused_gemv = modelled_cycles_for_workgroups_with_lds(
            &geom,
            consumer.workgroups,
            summary.k,
            &fused_body,
            total_lds,
            cap_lds,
            (device, units, warp),
        );

        let per_unit_lanes = (device.resident_lanes / geom.width).max(1) as usize;
        let per_unit_lds = (cap_lds / total_lds.max(1)).max(1) as usize;
        let per_unit = per_unit_lanes.min(per_unit_lds).max(1);
        let rounds = consumer
            .workgroups
            .div_ceil(units as usize * per_unit)
            .max(1);
        let busiest = consumer
            .workgroups
            .div_ceil(rounds)
            .div_ceil(units as usize);
        let pro_warps_per_unit = (busiest * width) as f64 / f64::from(warp);
        let pro_service_per_round = (busiest as f64 * input_lines) / device.l1_lines_per_cycle;
        let pro_issue_per_round = pro_warps_per_unit
            * (summary.k.div_ceil(width) as f64 * step_insts)
            / device.issue_per_cycle;
        let pro_round_cycles = pro_service_per_round.max(pro_issue_per_round) + barriers;
        let cold_dram = if idx == 0 {
            device.dram_latency_cycles
        } else {
            0.0
        };
        fused_cycles += fused_gemv + rounds as f64 * pro_round_cycles + cold_dram;
    }

    fused_cycles < baseline_cycles
}

/// The launch of `geometry`.
fn launch_of(geometry: Geometry) -> GemvLaunch {
    GemvLaunch {
        width: geometry.width,
        cols: geometry.cols,
        unroll: geometry.run,
        rows: GemvRows::new(geometry.rows).expect("a geometry's rows are within the generator's"),
        depth: LoadDepth::new(geometry.depth)
            .expect("a geometry's depth is within the generator's"),
    }
}
