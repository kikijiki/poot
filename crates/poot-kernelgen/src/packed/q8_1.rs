//! `Q8_1` quantized-activation packed contraction schedules, specs, and capability-gated cost
//! selection (POOT-1762 Part 1b).

mod lds;
mod quantize;
mod sibling;
mod tiled;

use poot_kernel_ir::{Body, LaneMap, Ty};
use poot_quant::{OperandStorage, ValueMap, WeightFormat};
use poot_target::{
    DeviceCaps, FragmentDtype, FragmentLayout, MatrixUnits, Queried, RegisterBudget,
    SubgroupSupport,
};

use crate::contraction::{Epilogue, SiblingGemvMode, TiledRows};
use crate::{KernelGenError, PackedRows};

pub(crate) use quantize::{
    QUANTIZE_Q8_1_BLOCKS_PER_WG, QUANTIZE_Q8_1_WORKGROUP, quantize_activation_q8_1_body,
};
pub(crate) use sibling::{SIBLING_Q8_1_COLS, sibling_q8_1_body};
pub(crate) use tiled::packed_q8_1_tiled_body;

/// Integer contraction schedule for `OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Q8_1Schedule {
    /// 16x16x16 signed-int8 matrix-fragment multiply-accumulate (`WmmaDtype::S8` + `WmmaLoadLds` +
    /// `WmmaPackS8`) on targets with a declared int8 matrix-unit lane map (`NvptxM16N8K16` / `Rdna3`).
    IntMma {
        /// Waves along output rows.
        waves_m: u32,
        /// Waves along output columns.
        waves_n: u32,
        /// 16x16 fragments per wave along rows.
        frag_rows: u32,
        /// 16x16 fragments per wave along columns.
        frag_cols: u32,
        /// Hardware register lane map (`LaneMap::NvptxM16N8K16` or `LaneMap::Rdna3`).
        layout: LaneMap,
    },
    /// 4-way signed-int8 dot-accumulate (`Rvalue::Dot4I8Signed`: `dp4a` / `sudot4` / `OpSDot`)
    /// over compact raw packed-block LDS staging.
    IntDot4 {
        /// Lanes along output rows.
        lanes_m: u32,
        /// Lanes along output columns.
        lanes_n: u32,
        /// Output rows accumulated per lane.
        reg_m: u32,
        /// Output columns accumulated per lane.
        reg_n: u32,
    },
}

impl Q8_1Schedule {
    /// `(edge_m, edge_n)` output tile computed by one workgroup.
    pub const fn output_tile(self) -> (usize, usize) {
        match self {
            Self::IntMma {
                waves_m,
                waves_n,
                frag_rows,
                frag_cols,
                ..
            } => (
                (waves_m * frag_rows * 16) as usize,
                (waves_n * frag_cols * 16) as usize,
            ),
            Self::IntDot4 {
                lanes_m,
                lanes_n,
                reg_m,
                reg_n,
            } => ((lanes_m * reg_m) as usize, (lanes_n * reg_n) as usize),
        }
    }

    /// Total threads per workgroup.
    pub const fn workgroup_lanes(self) -> usize {
        match self {
            Self::IntMma {
                waves_m,
                waves_n,
                layout,
                ..
            } => (waves_m * waves_n * layout.subgroup_lanes()) as usize,
            Self::IntDot4 {
                lanes_m, lanes_n, ..
            } => (lanes_m * lanes_n) as usize,
        }
    }

    /// Subgroup lane width required when this schedule uses subgroup matrix-fragment collectives.
    pub(crate) const fn fragment_subgroup_lanes(self) -> Option<u32> {
        match self {
            Self::IntMma { layout, .. } => Some(layout.subgroup_lanes()),
            Self::IntDot4 { .. } => None,
        }
    }

    /// Static LDS bytes required for `format` under this schedule (`W_lds + A_codes_lds + A_meta_lds`),
    /// staging all `n_sub = block.values / 32` `Q8_1` activation sub-blocks once per weight block.
    pub fn lds_bytes(self, format: WeightFormat) -> Result<usize, KernelGenError> {
        let info = lds::Q8_1BlockInfo::of(format)?;
        let (edge_m, edge_n) = self.output_tile();
        let n_sub = info.q8_subs_per_wblock();
        Ok(info.weight_lds_bytes(edge_n) + n_sub * edge_m * 8 * 4 + n_sub * edge_m * 2 * 4)
    }

    /// Estimated per-lane 32-bit registers held across the `wb` loop (persistent `f32`
    /// accumulators, integer accumulators, and live operand fragments), checked against
    /// `DeviceCaps::register_budget().loop_registers(wg_lanes)`.
    pub const fn estimated_registers(self) -> u32 {
        match self {
            Self::IntMma {
                frag_rows,
                frag_cols,
                layout,
                ..
            } => {
                let acc_regs = frag_rows * frag_cols * layout.accumulator_elements();
                let op_regs = match layout {
                    LaneMap::Rdna3 => 4,
                    LaneMap::NvptxM16N8K16 => 2,
                    LaneMap::CdnaMfma => 1,
                };
                acc_regs * 2 + (frag_rows + frag_cols) * op_regs
            }
            Self::IntDot4 { reg_m, reg_n, .. } => reg_m * reg_n * 2 + reg_m + reg_n,
        }
    }

    /// Weight-tile LDS bytes staged per `edge_n` weight blocks of `format` (one raw packed block
    /// per column, with at most 1 word of bank-conflict padding).
    pub fn weight_lds_bytes(self, format: WeightFormat) -> Result<usize, KernelGenError> {
        let info = lds::Q8_1BlockInfo::of(format)?;
        let (_, edge_n) = self.output_tile();
        Ok(info.weight_lds_bytes(edge_n))
    }

    /// Display label for diagnostics and plan summaries.
    pub fn label(self) -> String {
        match self {
            Self::IntMma {
                waves_m,
                waves_n,
                frag_rows,
                frag_cols,
                ..
            } => format!("q8_1_mma{waves_m}x{waves_n}x{frag_rows}x{frag_cols}"),
            Self::IntDot4 {
                lanes_m,
                lanes_n,
                reg_m,
                reg_n,
            } => format!("q8_1_dot4_{lanes_m}x{lanes_n}x{reg_m}x{reg_n}"),
        }
    }
}

/// Shape of a `Q8_1` packed contraction for capability and tile selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8_1Shape {
    /// Weight format (`ValueMap::Integer` + `OperandStorage::Blocks`).
    pub format: WeightFormat,
    /// Block-diagonal count (`1` for plain linear or grouped indexed MoE).
    pub blocks: usize,
    /// Activation rows per block (or total rows for grouped indexed MoE).
    pub m_per_block: usize,
    /// Output columns per block.
    pub out_per_block: usize,
    /// Contraction depth `K` (positive multiple of `32` and `block.values`).
    pub k: usize,
    /// Dense or expert-grouped rows.
    pub rows: TiledRows,
}

impl Q8_1Shape {
    /// Whether `format` and `k` satisfy the `Q8_1` format/shape contract (`FR-003`).
    pub fn is_eligible(format: WeightFormat, k: usize) -> bool {
        if k == 0 || !k.is_multiple_of(32) {
            return false;
        }
        let desc = format.descriptor();
        desc.value == ValueMap::Integer
            && matches!(desc.storage, OperandStorage::Blocks(b) if b.values > 0 && b.values.is_multiple_of(32) && k.is_multiple_of(b.values))
    }

    /// Choose the best `Q8_1Schedule` for `self` on `caps`, or `None` if `self` is ineligible or
    /// `caps` lacks both a declared int8 matrix unit and `integer_dot_product`.
    pub fn choose_schedule(self, caps: &DeviceCaps) -> Option<Q8_1Schedule> {
        if !Self::is_eligible(self.format, self.k) {
            return None;
        }
        let candidates = candidates_for(self.format, self.rows, caps);
        candidates.into_iter().min_by(|&a, &b| {
            let ca = score_schedule(a, self, caps);
            let cb = score_schedule(b, self, caps);
            ca.total_cmp(&cb).then_with(|| {
                let (am, an) = a.output_tile();
                let (bm, bn) = b.output_tile();
                (bm * bn).cmp(&(am * an))
            })
        })
    }

    /// Choose the `ExpertGroup` tile-row block size for a site of `Q8_1` grouped indexed
    /// contractions.
    pub fn grouped_block(shapes: &[Self], caps: &DeviceCaps) -> Option<usize> {
        if shapes.is_empty() {
            return None;
        }
        let mut best: Option<(f64, usize)> = None;
        for block in [16usize, 32, 64] {
            let mut total = 0.0f64;
            let mut ok = true;
            for &s in shapes {
                let grouped = Self {
                    rows: TiledRows::Grouped {
                        groups: match s.rows {
                            TiledRows::Grouped { groups, .. } => groups,
                            TiledRows::Dense => 1,
                        },
                        block,
                    },
                    ..s
                };
                if let Some(sched) = grouped.choose_schedule(caps) {
                    total += score_schedule(sched, grouped, caps);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && best.is_none_or(|(best_total, _)| total <= best_total) {
                best = Some((total, block));
            }
        }
        best.map(|(_, block)| block)
    }

    /// Capability-gated cost and precision predicate (`FR-003`): whether `self` on `caps` selects
    /// a `Q8_1` quantized-activation integer contraction schedule over `Exact`/`Narrow`.
    ///
    /// Bandwidth-bound single-row decode GEMVs (`m_per_block <= 1` on `Dense` rows) return `false`.
    /// When the target also has float16/bf16 matrix units (so declining `Q8_1` routes to `Narrow`
    /// `FragmentTiled`), decline `Q8_1` on shapes that underfill `IntMma` tiles or amplify 7-bit
    /// activation rounding:
    /// - `out_per_block < 64` (underfills a 64-column tile; preserves 11-bit `F16` mantissa on
    ///   small-`N` gating projections such as recurrent decay/update gates),
    /// - `m_per_block < 16` (underfills one 16-row `IntMma` wave),
    /// - sparse grouped MoE (`m_per_block < 16 * experts`, `< 16` average rows per expert).
    pub fn runs_quantized_activation(self, caps: &DeviceCaps) -> bool {
        if !Self::is_eligible(self.format, self.k) {
            return false;
        }
        if matches!(self.rows, TiledRows::Dense) && self.m_per_block <= 1 {
            return false;
        }
        let units = caps.matrix_units.known().unwrap_or(MatrixUnits::NONE);
        let has_float_mma = units.config(FragmentDtype::F16).is_some()
            || units.config(FragmentDtype::Bf16).is_some();
        if has_float_mma {
            if self.out_per_block < 64 || self.m_per_block < 16 {
                return false;
            }
            if let TiledRows::Grouped { groups, .. } = self.rows {
                // `groups` carries `experts + 1` (the trailing bucket holds out-of-range ids).
                let experts = groups.saturating_sub(1).max(1);
                if self.m_per_block < 16usize.saturating_mul(experts) {
                    return false;
                }
            }
        }
        self.choose_schedule(caps).is_some()
    }

    fn working_row_tiles(self, edge_m: usize) -> usize {
        match self.rows {
            TiledRows::Dense => self.m_per_block.div_ceil(edge_m).max(1),
            TiledRows::Grouped { groups, .. } => {
                // Upper-bound working tiles across `groups` expert buckets.
                let rows = self.m_per_block.max(1);
                rows.div_ceil(edge_m).max(1) + groups.min(rows).saturating_sub(1)
            }
        }
    }
}

/// Whether `caps` exposes a declared 16x16x16 signed-int8 matrix unit with 32-lane subgroups.
fn declared_int8_lane_map(caps: &DeviceCaps) -> Option<LaneMap> {
    let units = caps.matrix_units.known().unwrap_or(MatrixUnits::NONE);
    let cfg = units.int8_m16n16k16()?;
    let FragmentLayout::Declared(lane_map) = cfg.layout else {
        return None;
    };
    let subgroups_ok = matches!(
        caps.subgroup,
        Queried::Known(SubgroupSupport::Present { min_size, max_size })
            if (min_size..=max_size).contains(&32)
    );
    subgroups_ok.then_some(lane_map)
}

/// Candidate `Q8_1Schedule`s fitting `format`, `rows`, and `caps` (workgroup size, LDS, register
/// budget, and hardware capability). Prefers `IntMma` when a declared int8 matrix unit is present,
/// else `IntDot4` when `caps.shader_features.integer_dot_product` is true.
fn candidates_for(format: WeightFormat, rows: TiledRows, caps: &DeviceCaps) -> Vec<Q8_1Schedule> {
    let Ok(info) = lds::Q8_1BlockInfo::of(format) else {
        return Vec::new();
    };
    let n_sub = info.q8_subs_per_wblock();
    let required_block = match rows {
        TiledRows::Grouped { block, .. } if block > 0 => Some(block),
        _ => None,
    };
    let reg_budget = RegisterBudget {
        file: caps.register_file,
    };
    let fits = |sched: Q8_1Schedule| -> bool {
        let (edge_m, edge_n) = sched.output_tile();
        if let Some(block) = required_block
            && edge_m != block
        {
            return false;
        }
        let wg = sched.workgroup_lanes();
        if wg > caps.max_workgroup_size[0] as usize || wg > caps.max_workgroup_invocations as usize
        {
            return false;
        }
        let lds = info.weight_lds_bytes(edge_n) + n_sub * edge_m * 8 * 4 + n_sub * edge_m * 2 * 4;
        if lds > caps.lds_bytes as usize {
            return false;
        }
        sched.estimated_registers() <= reg_budget.loop_registers(wg as u32)
    };

    if let Some(layout) = declared_int8_lane_map(caps) {
        let mma_tiles = [
            (4, 2, 2, 2), // 128x64, 256 lanes (8 warps)
            (2, 4, 2, 2), // 64x128, 256 lanes (8 warps)
            (2, 2, 2, 2), // 64x64, 128 lanes (4 warps)
            (1, 2, 2, 2), // 32x64, 64 lanes
            (2, 1, 2, 2), // 64x32, 64 lanes
            (1, 1, 2, 2), // 32x32, 32 lanes
            (1, 2, 1, 2), // 16x64, 64 lanes
            (1, 1, 1, 2), // 16x32, 32 lanes
            (1, 1, 1, 1), // 16x16, 32 lanes
        ];
        let out: Vec<Q8_1Schedule> = mma_tiles
            .into_iter()
            .map(
                |(waves_m, waves_n, frag_rows, frag_cols)| Q8_1Schedule::IntMma {
                    waves_m,
                    waves_n,
                    frag_rows,
                    frag_cols,
                    layout,
                },
            )
            .filter(|&s| fits(s))
            .collect();
        if !out.is_empty() {
            return out;
        }
    }

    if caps.shader_features.integer_dot_product {
        let dot4_tiles = [
            (16, 16, 4, 4), // 64x64, 256 lanes
            (8, 16, 4, 4),  // 32x64, 128 lanes
            (16, 8, 4, 4),  // 64x32, 128 lanes
            (8, 8, 4, 4),   // 32x32, 64 lanes
            (8, 8, 2, 4),   // 16x32, 64 lanes
            (8, 8, 2, 2),   // 16x16, 64 lanes
        ];
        return dot4_tiles
            .into_iter()
            .map(|(lanes_m, lanes_n, reg_m, reg_n)| Q8_1Schedule::IntDot4 {
                lanes_m,
                lanes_n,
                reg_m,
                reg_n,
            })
            .filter(|&s| fits(s))
            .collect();
    }

    Vec::new()
}

/// Score a candidate `Q8_1Schedule` for `shape` on `caps` (lower is better): balances padded work,
/// actual staged activation + raw-weight bytes per output element, and compute-unit occupancy.
fn score_schedule(sched: Q8_1Schedule, shape: Q8_1Shape, caps: &DeviceCaps) -> f64 {
    let (edge_m, edge_n) = sched.output_tile();
    let tiles_m = shape.working_row_tiles(edge_m);
    let tiles_n = shape.out_per_block.div_ceil(edge_n).max(1);
    let tiles = (shape.blocks.max(1) * tiles_m * tiles_n) as f64;
    let wg_lanes = sched.workgroup_lanes() as f64;
    let cu = f64::from(caps.compute_units.known().map_or(1, |c| c.max(1)));
    let device_lanes = cu * f64::from(caps.gemm_launch().saturating_lanes.max(1));
    let occupancy = (tiles * wg_lanes / device_lanes).max(1.0);
    let tile_area = (edge_m * edge_n) as f64;
    let (n_sub, w_block_bytes) = match shape.format.descriptor().storage {
        OperandStorage::Blocks(b) => (b.values / 32, b.bytes),
        _ => (1, 32),
    };
    let a_bytes = (edge_m * n_sub * 40) as f64;
    let w_bytes = (edge_n * w_block_bytes) as f64;
    let staged_per_lane = (a_bytes + w_bytes) / (wg_lanes * (n_sub as f64 * 10.0));
    let lane_work = tile_area / wg_lanes + staged_per_lane;
    lane_work * occupancy
}

/// Generation spec for [`KernelRequest::QuantizeActivationQ8_1`].
#[derive(Clone, Debug, Hash)]
pub struct QuantizeActivationQ8_1Spec {
    /// Source activation element type (`Ty::F32`, `Ty::BF16`, or `Ty::F16`).
    pub input_ty: Ty,
    /// Total threads `[x, y, z]`.
    pub grid: [u32; 3],
    /// Metadata `[b_blocks, w_row, total_blocks, x_groups]`.
    pub meta: Vec<u32>,
}

impl QuantizeActivationQ8_1Spec {
    /// Build the launch grid and metadata for `QuantizeActivationQ8_1` over `rows` rows of width
    /// `k`.
    pub fn launch(rows: usize, k: usize, caps: &DeviceCaps) -> Option<([u32; 3], Vec<u32>)> {
        if rows == 0 || k == 0 || !k.is_multiple_of(32) {
            return None;
        }
        let b_blocks = k / 32;
        let w_row = poot_graph_ir::q8_1_row_words(k);
        let total_blocks = rows.checked_mul(b_blocks)?;
        let wgs = total_blocks.div_ceil(QUANTIZE_Q8_1_BLOCKS_PER_WG).max(1);
        let (x_groups, y_groups) = crate::fold_groups(wgs, caps.max_grid[0].max(1));
        if y_groups > caps.max_grid[1] as usize {
            return None;
        }
        let threads_x =
            u32::try_from(x_groups.checked_mul(QUANTIZE_Q8_1_WORKGROUP as usize)?).ok()?;
        let y_u32 = u32::try_from(y_groups).ok()?;
        let meta = vec![
            u32::try_from(b_blocks).ok()?,
            u32::try_from(w_row).ok()?,
            u32::try_from(total_blocks).ok()?,
            u32::try_from(x_groups).ok()?,
        ];
        Some(([threads_x, y_u32, 1], meta))
    }
}

/// Generation spec for [`ContractionSpec::PackedQ8_1`].
#[derive(Clone, Debug, Hash)]
pub struct PackedQ8_1Contraction {
    /// Weight format (`ValueMap::Integer` + `OperandStorage::Blocks`).
    pub format: WeightFormat,
    /// Block-diagonal or grouped indexed MoE.
    pub rows: PackedRows,
    /// Integer contraction schedule (`IntMma` or `IntDot4`).
    pub schedule: Q8_1Schedule,
    /// Optional fused pointwise epilogue.
    pub epilogue: Option<Epilogue>,
    /// Total threads `[x, y, z]`.
    pub grid: [u32; 3],
    /// Metadata words (`[K, out_per_block, m_per_block, x_groups, tile_offset, split_k]` for
    /// `Blocks`, or `[K, N, P, x_groups, tile_offset, E, slab_words]` for `Indexed`).
    pub meta: Vec<u32>,
}

/// Generation spec for [`ContractionSpec::SiblingQ8_1`].
#[derive(Clone, Debug, Hash)]
pub struct SiblingQ8_1Spec {
    /// Shared integer block weight format across all siblings.
    pub format: WeightFormat,
    /// Separate or combined sibling outputs and epilogues.
    pub mode: SiblingGemvMode,
    /// Logical contraction depth `K`.
    pub k: usize,
    /// Total threads `[x, y, z]`.
    pub grid: [u32; 3],
    /// Metadata words.
    pub meta: Vec<u32>,
}

impl SiblingQ8_1Spec {
    /// Compute the workgroup count and metadata for a `Separate` `SiblingQ8_1` launch.
    pub fn separate_launch(ns: &[usize], k: usize) -> Option<([u32; 3], Vec<u32>)> {
        let mut meta = Vec::with_capacity(1 + 2 * ns.len());
        meta.push(u32::try_from(k).ok()?);
        for &n in ns {
            meta.push(u32::try_from(n).ok()?);
        }
        let mut total_wgs = 0usize;
        for &n in ns {
            total_wgs = total_wgs.checked_add(n.div_ceil(SIBLING_Q8_1_COLS).max(1))?;
            meta.push(u32::try_from(total_wgs).ok()?);
        }
        let threads_x = u32::try_from(total_wgs.checked_mul(SIBLING_Q8_1_COLS)?).ok()?;
        Some(([threads_x, 1, 1], meta))
    }

    /// Compute the workgroup count and metadata for a `Combined` `SiblingQ8_1` launch.
    pub fn combined_launch(n: usize, k: usize) -> Option<([u32; 3], Vec<u32>)> {
        let wgs = n.div_ceil(SIBLING_Q8_1_COLS).max(1);
        let threads_x = u32::try_from(wgs.checked_mul(SIBLING_Q8_1_COLS)?).ok()?;
        let meta = vec![u32::try_from(k).ok()?, u32::try_from(n).ok()?];
        Some(([threads_x, 1, 1], meta))
    }
}

/// Generate the `Body` for `PackedQ8_1Contraction`.
pub(crate) fn generate_packed_q8_1(
    name: &str,
    spec: &PackedQ8_1Contraction,
    caps: &DeviceCaps,
) -> Result<Body, KernelGenError> {
    let act_row_divisor = if spec.rows == PackedRows::Indexed {
        match spec.meta.get(tiled::META_ROW_DIVISOR).copied() {
            None => 1usize,
            Some(0) => {
                return Err(KernelGenError::BelowMinimum {
                    generator: "packed_q8_1",
                    what: "act_row_divisor".to_string(),
                    value: 0,
                    min: 1,
                });
            }
            Some(d) => d as usize,
        }
    } else {
        1usize
    };
    packed_q8_1_tiled_body(
        name,
        spec.format,
        spec.rows,
        spec.schedule,
        act_row_divisor,
        spec.epilogue.as_ref(),
        caps.rounding_conversions,
    )
}

/// Generate the `Body` for `SiblingQ8_1Spec`.
pub(crate) fn generate_sibling_q8_1(
    name: &str,
    spec: &SiblingQ8_1Spec,
    caps: &DeviceCaps,
) -> Result<Body, KernelGenError> {
    sibling_q8_1_body(name, spec.format, &spec.mode, caps.rounding_conversions)
}
