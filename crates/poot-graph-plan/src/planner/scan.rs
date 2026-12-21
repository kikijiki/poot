//! Scan equation planning: a bounded streaming schedule for the GDN delta rule and the Mamba2 SSD.
//!
//! A scan's packed result `[1, H, L + S, W]` is written by one launch of the streaming scan kernel.
//!
//! The workgroup shape is [`scan_geometry`]: one lane per state column, or, for a long sequence whose unsplit
//! launch leaves the device under-filled, each column's rows shared between `split` lanes so the per-token
//! serial chain is `rows / split` rows long. The rule reads the layout and the device's limits, nothing else.

use super::{Capability, KernelRequest, OpKind, PlanError, Planned, value_ids};
use crate::planner::{PlanCtx, StorageDtypes};
use poot_graph_ir::{ScanFamily, ScanLayout, ScanOutput, ScanQkRepeat};
use poot_kernelgen::{ScanKernel, ScanSpec};
use poot_target::{Backend, DeviceCaps};

mod chunked;

/// The most state columns one workgroup owns.
const MAX_COLS: usize = 64;

/// The most lanes a scan workgroup launches.
const MAX_LANES: usize = 256;

/// The fewest state rows a lane walks once a column is shared: below it the two barriers a token costs a
/// split schedule are not paid back by the shorter serial chain.
const MIN_ROWS_PER_LANE: usize = 8;

/// The shortest sequence a launch shares state columns for. The split was measured to win from 512 steps (and
/// not to be distinguishable from the unsplit schedule at 64 on the same device), so shorter sequences keep
/// one lane per column.
const MIN_SPLIT_STEPS: usize = 512;

/// Lanes per compute unit below which an unsplit launch leaves the device idle: one wave of 64 lanes. An
/// unsplit launch that already fills the device (`heads * width` lanes at least this many per compute unit)
/// gains nothing from more lanes, measured on a 64-head state.
const LANES_PER_COMPUTE_UNIT: usize = 64;

/// The shape of one scan workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanGeometry {
    /// State columns per workgroup (before the layout's width bounds them).
    pub state_cols: usize,
    /// Lanes sharing one state column's rows.
    pub split: usize,
}

/// The workgroup shape for `layout` on `caps`, or `None` when not even one column fits in workgroup memory.
///
/// The unsplit shape is one lane per column, the widest power of two of columns, at most [`MAX_COLS`], whose
/// state fits workgroup memory. A split shape is chosen only where it was measured to win: a sequence of at
/// least [`MIN_SPLIT_STEPS`] steps whose unsplit launch leaves the device under-filled
/// ([`LANES_PER_COMPUTE_UNIT`]). It is the largest power of two that divides the state's rows, leaves each
/// lane at least [`MIN_ROWS_PER_LANE`] rows and fits the workgroup limits, with the columns again the widest
/// whose state and partial-sum planes (`rows + 2 * split` floats per column) fit and whose lanes
/// (`state_cols * split`) fit the limits. A split too wide for any column to fit is halved until one does.
/// Both families share the rule and its thresholds, which are POOT-667's measured values, unchanged: the
/// SSD's one-barrier alternating-plane reduction was measured against one lane per column on wgpu, ROCm and
/// PTX at 4096 steps (3.9x to 4.8x) and at 512 steps (3.6x to 4.5x), and was indistinguishable from it at
/// 64 steps and on a device-filling head count, where the rule plans the same launch (POOT-1112 bank cases,
/// the POOT-1112 candidate runs). The rule reads the shapes and device limits only.
pub(crate) fn scan_geometry(layout: &ScanLayout, caps: &DeviceCaps) -> Option<ScanGeometry> {
    let rows = layout.state_rows;
    debug_assert!(rows > 0, "a scan layout has at least one state row");
    let limit = (caps.max_workgroup_size[0] as usize).min(caps.max_workgroup_invocations as usize);
    let lds_bytes = caps.lds_bytes as usize;
    let halves = |n: usize| std::iter::successors(Some(n), |n| (*n > 1).then_some(n / 2));
    let fit = |split: usize, lanes_limit: usize| {
        let planes = if split == 1 { 0 } else { 2 * split };
        halves(MAX_COLS)
            .find(|&cols| cols * split <= lanes_limit && 4 * cols * (rows + planes) <= lds_bytes)
            .map(|state_cols| ScanGeometry { state_cols, split })
    };
    let unsplit = fit(1, limit.min(MAX_COLS))?;
    let launched_lanes = layout.heads * layout.width.next_multiple_of(unsplit.state_cols);
    // With no compute-unit count there is no idle device to prove, so the scan stays unsplit.
    let fills_device = caps
        .compute_units
        .known()
        .is_none_or(|units| launched_lanes >= units as usize * LANES_PER_COMPUTE_UNIT);
    if layout.len < MIN_SPLIT_STEPS || fills_device {
        return Some(unsplit);
    }
    let lanes_limit = limit.min(MAX_LANES);
    let share = (rows / MIN_ROWS_PER_LANE).clamp(1, lanes_limit.max(1));
    let widest = 1usize << share.ilog2();
    // `rows > 0` (a layout has at least one state row), so the lowest set bit exists.
    let divisor = rows.isolate_lowest_one();
    Some(
        halves(widest.min(divisor))
            .find_map(|split| fit(split, lanes_limit))
            .unwrap_or(unsplit),
    )
}

/// Whether this family lowers these storage dtypes: its bodies are f32/i32 only, so a 2-byte float or a
/// packed E4M3FN payload is refused by name.
pub(super) fn admits_dtypes(dtypes: StorageDtypes) -> Result<(), Capability> {
    dtypes.refuse_unwired()
}

pub(super) fn plan(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx { g, eqn, .. } = *ctx;
    let OpKind::Scan(attrs) = &eqn.op else {
        unreachable!("plan_eqn routes only scan ops here")
    };
    let site = ctx.site(backend);
    let operand_types: Vec<_> = value_ids(eqn)
        .iter()
        .map(|&id| g.aval(id).clone())
        .collect();
    let layout = attrs
        .layout(&operand_types)
        .map_err(|e| site.refuse(Capability::OpLayout(e)))?;
    if attrs.output == ScanOutput::StateOnly {
        return Err(site.refuse(Capability::DtypeLowering));
    }
    if attrs.family == ScanFamily::DeltaRule
        && attrs.output == ScanOutput::Packed
        && attrs.qk_repeat == ScanQkRepeat::None
        && let Some(chunked_plan) = chunked::try_plan(site, &layout, backend, caps)?
    {
        return Ok(chunked_plan);
    }
    let rows = layout.state_rows;
    let ScanGeometry { state_cols, split } = scan_geometry(&layout, caps).ok_or_else(|| {
        site.refuse(Capability::ScanLds {
            rows,
            lds_bytes: caps.lds_bytes,
        })
    })?;
    let split_state = attrs.output == ScanOutput::SplitY;
    let spec = ScanSpec {
        kernel: match attrs.family {
            ScanFamily::DeltaRule => ScanKernel::DeltaRule,
            ScanFamily::Kda => ScanKernel::Kda,
            ScanFamily::Ssd => ScanKernel::Ssd,
        },
        heads: layout.heads,
        len: layout.len,
        rows,
        width: layout.width,
        cols: state_cols.min(layout.width) * split,
        row_split: split,
        qk_repeat: attrs.qk_repeat,
        split_state,
    };
    let out_elems = if split_state {
        let y_elems = (layout.heads as u64)
            .saturating_mul(layout.len as u64)
            .saturating_mul(layout.width as u64);
        let state_elems = (layout.heads as u64)
            .saturating_mul(rows as u64)
            .saturating_mul(layout.width as u64);
        y_elems.max(state_elems)
    } else {
        (layout.heads as u64)
            .saturating_mul((layout.len as u64).saturating_add(rows as u64))
            .saturating_mul(layout.width as u64)
    };
    let longest = operand_types
        .iter()
        .map(|aval| {
            aval.shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
        })
        .chain([out_elems])
        .max()
        .unwrap_or(0);
    Planned::generated_bounded(site, KernelRequest::Scan(spec), backend, caps, longest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_target::Queried;

    /// A long sequence over few heads leaves a known device idle, so the state's rows are shared between lanes; the
    /// same layout on a device whose compute units are unknown cannot show the idle device and keeps one lane per
    /// column (POOT-1468).
    ///
    /// Mutation: in `scan_geometry`, read an unknown count as not filled (`is_none_or` -> `is_some_and`); the
    /// unknown-count row shares rows and goes red.
    #[test]
    fn a_scan_on_unknown_compute_units_stays_unsplit() {
        let layout = ScanLayout {
            heads: 2,
            len: 1024,
            state_rows: 128,
            width: 8,
        };
        let known = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let unknown = DeviceCaps {
            compute_units: Queried::Unknown,
            ..known
        };
        let split =
            |caps: &DeviceCaps| scan_geometry(&layout, caps).expect("one column fits").split;
        assert!(split(&known) > 1, "the known-count control must share rows");
        assert_eq!(split(&unknown), 1);
    }
}
