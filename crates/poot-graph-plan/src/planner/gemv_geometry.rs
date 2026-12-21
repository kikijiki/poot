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

use poot_kernelgen::{GemvRows, LoadDepth, PackedRunSharing, WarpLaneMap};
use poot_quant::WeightFormat;
use poot_target::calibration::GemvDevice;
use poot_target::{Backend, BufferStorage, DeviceCaps, Queried, SubgroupSupport};

use crate::predicates::{GemvLaunch, gemv_launch};
use crate::refusal::Site;
use crate::{Capability, PlanError};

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
/// `device`, `units` compute units.
fn modelled_cycles_for_workgroups(
    geometry: &Geometry,
    workgroups: usize,
    k: usize,
    body: &poot_kernelgen::GemvBodyCost,
    (device, units, warp): (GemvDevice, u32, u32),
) -> f64 {
    let lanes_per_col = geometry.width / geometry.cols;
    let trips = k.div_ceil(lanes_per_col as usize * geometry.run as usize) as f64;
    // A unit holds whole workgroups: `resident_lanes / width` of them (at least one), so the grid runs in as many
    // rounds as it takes at that residency, and the busiest unit of a round holds the ceiling of an even share.
    let per_unit = (device.resident_lanes / geometry.width).max(1) as usize;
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
    // One warp's own chain is serial with its latency; the other resident warps issue meanwhile, so the latency arm is
    // not multiplied by the unit's warps: it is the warp's dependent instructions after the load, shared over the
    // `depth` trips a lane keeps in flight.
    let chain = (device.dram_latency_cycles
        + f64::from(body.warp_instructions) * device.dependent_issue_cycles)
        / f64::from(geometry.depth);
    let trip = work.max(chain);
    device.dispatch_cycles + rounds as f64 * trips * trip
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
