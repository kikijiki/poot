//! Chunkwise `C = 64` UT/WY matrix-fragment delta-rule scan kernels (POOT-1761).
//!
//! Lowers `poot_graph_ir::ops::delta_rule_chunked` into three fused `256`-lane matrix-fragment
//! (`MicroTile::Fragment` / `WmmaMma`) stages over two plan-local scratch buffers:
//! - [`DeltaChunkStage::WyPrep`]: Hillis-Steele cumulative log-decay, `KK = K @ K^T`,
//!   `256`-lane Block-Schur `16 -> 32 -> 64` unit-lower-triangular UT/WY solver, and residual-split
//!   `v_pseudo = (T - I) @ (beta * V) + (beta * V)` + `k_cumdecay = (T - I) @ (beta * A * K) + (beta * A * K)`;
//! - [`DeltaChunkStage::StateCarry`]: single-launch persistent inter-chunk state carry over all
//!   `r = 0..n_chunks`, holding `S [D, bv]` in `F32` matrix-fragment registers across all chunks
//!   while computing `v_new = v_pseudo - k_cumdecay @ S`, `inter = ((Q / sqrt(D)) * A) @ S`, and
//!   FP16-residual-split `S <- S * exp(g_last) + k_gdiff^T @ v_new` on hardware matrix units;
//! - [`DeltaChunkStage::ChunkOut`]: `QK = Q @ K^T`, in-register causal decay score masking,
//!   `o = masked_scores @ v_new + inter`, and trailing `s_final` pack into `[1, H, L + D, D]`.

use poot_graph_ir::{FragmentDtype, OperandPrecision, ScanQkRepeat};
use poot_kernel_ir::{
    BinOp, Body, IndexAxis, Local, MathOp, Place, Rvalue, Ty, UnOp, Unrolling, WorkgroupLocalDecl,
};
use poot_target::{DeviceCaps, FragmentLayout, RoundingConversions};

use crate::KernelGenError;
use crate::attention::{
    count, count_to, f32_array, f32c, fbin, lds_read, lds_write, local_op, ubin, uc,
};
use crate::data_movement::Cfg;
use crate::emit::cu;
use crate::helpers::{copy, elem, ld, slice_f32};
use crate::microtile::{Coord, FragmentTile, MicroTile, ScratchLds, Staged};

mod state_carry;
use state_carry::build_state_carry;

/// Fixed chunk size `C = 64` for chunkwise UT/WY matrix lowering of `OpKind::Scan(DeltaRule)`.
pub const DELTA_CHUNK_SIZE: usize = 64;

/// Maximum head width `D` handled by the fused in-register matrix-fragment state carry.
pub const DELTA_CHUNK_MAX_DIM: usize = 128;

/// Lanes per workgroup (`8` subgroups of `32` lanes = `4 x 2` fragment wave grid).
const CHUNK_LANES: usize = 256;

/// Subgroup wave grid rows (`4 * 16 = 64` chunk rows, or `4 * 32 = 128` state rows).
const WAVES_M: usize = 4;

/// Subgroup wave grid columns (`2 * 32 = 64` chunk/state columns, or `2 * 16 = 32` state columns).
const WAVES_N: usize = 2;

/// Matrix-fragment edge (`16 x 16 x 16`).
const FRAG_EDGE: usize = 16;

/// Padding (`8` halves = `16` bytes) added to `X`-major staged LDS rows for aligned 128-bit loads.
const FRAG_PAD: usize = 8;

/// Staged LDS stride for depth `64` (`64 + 8 = 72` halves).
const STRIDE_64: usize = DELTA_CHUNK_SIZE + FRAG_PAD;

/// Staged LDS stride for depth `32` (`32 + 8 = 40` halves).
const STRIDE_32: usize = 32 + FRAG_PAD;

/// Padded LDS row stride for `[64, 64]` FP32 solve matrix `T` (avoids 32-way bank conflicts).
const T_STRIDE: usize = DELTA_CHUNK_SIZE + 1;

/// FP32 elements in `SOLVE_LDS` (`64 * 65 = 4,160`).
const SOLVE_FLOATS: usize = DELTA_CHUNK_SIZE * T_STRIDE;

/// FP32 elements in `SPILL_LDS` for `FragmentLayout::Opaque` (`8 waves * 2 frags * 256 = 4,096`).
const OPAQUE_SPILL_FLOATS: usize = (WAVES_M * WAVES_N) * 2 * FRAG_EDGE * FRAG_EDGE;

/// Minimum workgroup-local memory (bytes) required by [`DeltaChunkStage::WyPrep`] on `Declared`
/// matrix-unit targets (`Opaque` targets check their larger `spec.lds_bytes()` in `for_caps`).
pub const DELTA_CHUNK_MIN_LDS_BYTES: u64 = ((SOLVE_FLOATS + 64 + 64 + 128) * 4
    + (DELTA_CHUNK_SIZE * STRIDE_64 + 32 * STRIDE_64) * 2)
    as u64;

/// Minimum workgroup invocation limit required by all chunkwise stages (`256` lanes).
pub const DELTA_CHUNK_MIN_WORKGROUP: u32 = CHUNK_LANES as u32;

/// Triangular causal mask mode for intra-chunk `[64, 64]` operations:
/// - [`TriMask::Strict`]: strictly lower-triangular (`col < row`, zero diagonal) for the UT/WY
///   solve matrix `attn`.
/// - [`TriMask::Inclusive`]: lower-triangular including the diagonal (`col <= row`) for the
///   intra-chunk output score mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TriMask {
    /// Strictly lower-triangular (`col < row`, zero diagonal).
    Strict,
    /// Lower-triangular including diagonal (`col <= row`).
    Inclusive,
}

/// Which stage of the 3-kernel chunkwise `C = 64` UT/WY delta-rule pipeline a [`DeltaChunkSpec`]
/// generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeltaChunkStage {
    /// Fused cumulative log-decay + `KK = K @ K^T` + `[64, 64]` Block-Schur UT/WY solver +
    /// `v_pseudo = (T - I) @ bv + bv` + `k_cumdecay = (T - I) @ kg_raw + kg_raw`.
    /// Params: `(k, v, g, beta, prep_out)` where `prep_out` holds `[v_pseudo; k_cumdecay; cumlog]`.
    WyPrep {
        /// Matrix-unit operand dtype (`F16` or `Bf16`).
        dtype: FragmentDtype,
        /// Hardware accumulator register layout (`Declared` or `Opaque`).
        layout: FragmentLayout,
        /// Triangular mask applied to `attn` (`TriMask::Strict` for UT/WY).
        mask: TriMask,
    },
    /// Persistent single-launch inter-chunk state carry over all `r = 0..n_chunks`, holding
    /// `S [D, bv]` in `F32` matrix-fragment registers and computing `v_new`, `inter`, and `s_final`.
    /// Params: `(q, k, s_in, prep_in, out)` where `out` holds `[v_new; inter; s_final]`.
    StateCarry {
        /// Matrix-unit operand dtype (`F16` or `Bf16`).
        dtype: FragmentDtype,
        /// Hardware accumulator register layout (`Declared` or `Opaque`).
        layout: FragmentLayout,
        /// State column block width per workgroup (`32` or `64`).
        bv: u32,
    },
    /// Fused `QK = Q @ K^T` + causal decay score mask + `o = masked_scores @ v_new + inter` +
    /// trailing `s_final` pack directly into `[1, H, L + D, D]`.
    /// Params: `(q, k, prep_in, carry_in, out)`.
    ChunkOut {
        /// Matrix-unit operand dtype (`F16` or `Bf16`).
        dtype: FragmentDtype,
        /// Hardware accumulator register layout (`Declared` or `Opaque`).
        layout: FragmentLayout,
        /// Triangular mask applied to output scores (`TriMask::Inclusive` for post-update output).
        mask: TriMask,
    },
}

impl DeltaChunkStage {
    /// Workgroup width in lanes (`256` = `8` waves of `32` lanes).
    pub(crate) const fn lanes(self) -> usize {
        CHUNK_LANES
    }

    /// Select the state column tile width `bv` (`32` or `64`) for [`Self::StateCarry`]:
    /// - `dim <= 32` uses `bv = 32`;
    /// - Targets where `heads * ceil(dim / 64)` under-fills `caps.compute_units` (e.g. `64 < 188`
    ///   on `sm_120`) use `bv = 32` to double CTA parallelism across SMs;
    /// - Targets whose `caps.lds_bytes` cannot fit `bv = 64` (e.g. `< 48,384` B on `Opaque` at
    ///   `dim = 128`) fall back to `bv = 32`;
    /// - Otherwise `bv = 64` halves L2 re-reads of `k_cumdecay`, `Q`, and `K` across column blocks.
    pub fn choose_bv(heads: usize, dim: usize, layout: FragmentLayout, caps: &DeviceCaps) -> u32 {
        if dim <= 32 {
            return 32;
        }
        if caps
            .compute_units
            .known()
            .is_some_and(|cu| heads.saturating_mul(dim.div_ceil(64)) < cu as usize)
        {
            return 32;
        }
        let spec_64 = DeltaChunkSpec {
            stage: Self::StateCarry {
                dtype: FragmentDtype::F16,
                layout,
                bv: 64,
            },
            heads: heads.max(1),
            len: DELTA_CHUNK_SIZE,
            dim,
            qk_repeat: ScanQkRepeat::None,
            split_state: false,
            x_groups: 1,
        };
        if spec_64.lds_bytes() <= u64::from(caps.lds_bytes) {
            64
        } else {
            32
        }
    }
}

/// Request specification for one generated stage of the chunkwise `C = 64` UT/WY delta-rule plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeltaChunkSpec {
    /// Which pipeline stage this kernel executes.
    pub stage: DeltaChunkStage,
    /// Value head count `H`.
    pub heads: usize,
    /// Unpadded sequence length `L`.
    pub len: usize,
    /// Head width `D` (`1..=128`).
    pub dim: usize,
    /// How query and key heads map onto value heads (`None`, `Grouped`, or `Tiled`).
    pub qk_repeat: ScanQkRepeat,
    /// When `true` (`ScanOutput::SplitY`), `ChunkOut` writes `y [1, H, L, D]` to primary output
    /// and `s_final [1, H, D, D]` to side write 0 instead of one packed `[1, H, L + D, D]` buffer.
    pub split_state: bool,
    /// Workgroup columns (`group_x` bound) baked into `workgroup_index` when folding 2-D launches.
    pub x_groups: usize,
}

const GENERATOR: &str = "delta_chunk_body";

impl DeltaChunkSpec {
    /// Construct a [`DeltaChunkSpec`] with `ScanQkRepeat::None` and packed output (`split_state = false`),
    /// folded to fit `caps.max_grid`, `u32` thread extents, and `caps.lds_bytes`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_caps(
        stage: DeltaChunkStage,
        heads: usize,
        len: usize,
        dim: usize,
        caps: &DeviceCaps,
    ) -> Result<Self, KernelGenError> {
        Self::for_caps_with(stage, heads, len, dim, ScanQkRepeat::None, false, caps)
    }

    /// Construct a [`DeltaChunkSpec`] with explicit `qk_repeat` and `split_state`, folded to fit
    /// `caps.max_grid`, `u32` thread extents, and `caps.lds_bytes`.
    pub fn for_caps_with(
        stage: DeltaChunkStage,
        heads: usize,
        len: usize,
        dim: usize,
        qk_repeat: ScanQkRepeat,
        split_state: bool,
        caps: &DeviceCaps,
    ) -> Result<Self, KernelGenError> {
        let mut spec = Self {
            stage,
            heads,
            len,
            dim,
            qk_repeat,
            split_state,
            x_groups: 1,
        };
        for (what, value) in [("heads", heads), ("len", len), ("dim", dim)] {
            if value == 0 {
                return Err(KernelGenError::BelowMinimum {
                    generator: GENERATOR,
                    what: what.to_string(),
                    value,
                    min: 1,
                });
            }
        }
        if dim > DELTA_CHUNK_MAX_DIM {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "dim".to_string(),
                value: dim,
                bound: DELTA_CHUNK_MAX_DIM,
            });
        }
        let lds = spec.lds_bytes();
        if lds > u64::from(caps.lds_bytes) {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "lds_bytes".to_string(),
                value: lds as usize,
                bound: caps.lds_bytes as usize,
            });
        }
        let lanes = stage.lanes();
        if caps.max_workgroup_size[0] < lanes as u32
            || caps.max_workgroup_invocations < lanes as u32
        {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroup_lanes".to_string(),
                value: lanes,
                bound: caps.max_workgroup_size[0].min(caps.max_workgroup_invocations) as usize,
            });
        }
        let workgroups = spec
            .checked_workgroups()
            .ok_or_else(|| KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroups".to_string(),
                value: usize::MAX,
                bound: caps.max_grid[1] as usize,
            })?;
        let max_x = caps.max_grid[0].min(u32::MAX / lanes as u32);
        if max_x == 0 {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroup columns".to_string(),
                value: workgroups.max(1),
                bound: 0,
            });
        }
        let (x, y) = crate::fold_groups(workgroups.max(1), max_x);
        if y > caps.max_grid[1] as usize {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroup rows".to_string(),
                value: y,
                bound: caps.max_grid[1] as usize,
            });
        }
        if x.checked_mul(lanes)
            .and_then(|t| u32::try_from(t).ok())
            .is_none()
        {
            return Err(KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "grid x threads".to_string(),
                value: x.saturating_mul(lanes),
                bound: u32::MAX as usize,
            });
        }
        spec.x_groups = x;
        validate(&spec)?;
        Ok(spec)
    }

    /// Number of `C = 64` chunks covering `self.len`.
    const fn n_chunks(&self) -> usize {
        self.len.div_ceil(DELTA_CHUNK_SIZE)
    }

    /// Total chunk-batch count `B = heads * n_chunks`.
    const fn batches(&self) -> usize {
        self.heads * self.n_chunks()
    }

    /// Exact static workgroup-local memory (bytes) declared by this stage's generated body.
    pub const fn lds_bytes(&self) -> u64 {
        match self.stage {
            DeltaChunkStage::WyPrep { layout, .. } => {
                let f32_bytes = (SOLVE_FLOATS + DELTA_CHUNK_SIZE + DELTA_CHUNK_SIZE + 128) * 4;
                let stage_bytes = (DELTA_CHUNK_SIZE * STRIDE_64 + 32 * STRIDE_64) * 2;
                let spill_bytes = if matches!(layout, FragmentLayout::Opaque) {
                    OPAQUE_SPILL_FLOATS * 4
                } else {
                    0
                };
                (f32_bytes + stage_bytes + spill_bytes) as u64
            }
            DeltaChunkStage::StateCarry { layout, bv, .. } => {
                let rows_cov = if self.dim <= 64 { 64 } else { 128 };
                let bv_u = bv as usize;
                let s_a = bv_u * (rows_cov + FRAG_PAD);
                let s_b = rows_cov * STRIDE_32;
                let s_halves = if s_a >= s_b { s_a } else { s_b };
                let a_halves = DELTA_CHUNK_SIZE * STRIDE_32;
                let vnew_halves = bv_u * STRIDE_64;
                let g_bytes = DELTA_CHUNK_SIZE * 4;
                let spill_bytes = if matches!(layout, FragmentLayout::Opaque) {
                    let s_cols = bv_u / (WAVES_N * FRAG_EDGE);
                    (WAVES_M * WAVES_N) * s_cols * FRAG_EDGE * FRAG_EDGE * 4
                } else {
                    0
                };
                ((s_halves + a_halves + vnew_halves) * 2 + g_bytes + spill_bytes) as u64
            }
            DeltaChunkStage::ChunkOut { layout, .. } => {
                let stage_bytes = 2 * (DELTA_CHUNK_SIZE * STRIDE_64) * 2;
                let g_bytes = DELTA_CHUNK_SIZE * 4;
                let spill_bytes = if matches!(layout, FragmentLayout::Opaque) {
                    OPAQUE_SPILL_FLOATS * 4
                } else {
                    0
                };
                (stage_bytes + g_bytes + spill_bytes) as u64
            }
        }
    }

    /// Overflow-checked number of workgroups launched by this stage.
    const fn checked_workgroups(&self) -> Option<usize> {
        let Some(batches) = self.heads.checked_mul(self.n_chunks()) else {
            return None;
        };
        match self.stage {
            DeltaChunkStage::WyPrep { .. } => Some(batches),
            DeltaChunkStage::StateCarry { bv, .. } => {
                if bv == 0 {
                    return None;
                }
                self.heads.checked_mul(self.dim.div_ceil(bv as usize))
            }
            DeltaChunkStage::ChunkOut { .. } => {
                let Some(hd) = self.heads.checked_mul(self.dim) else {
                    return None;
                };
                let Some(state_elems) = hd.checked_mul(self.dim) else {
                    return None;
                };
                batches.checked_add(state_elems.div_ceil(CHUNK_LANES))
            }
        }
    }

    /// Number of workgroups launched by this stage.
    pub const fn workgroups(&self) -> usize {
        match self.checked_workgroups() {
            Some(groups) => groups,
            None => usize::MAX,
        }
    }
}

fn validate(spec: &DeltaChunkSpec) -> Result<(), KernelGenError> {
    for (what, value) in [
        ("heads", spec.heads),
        ("len", spec.len),
        ("dim", spec.dim),
        ("x_groups", spec.x_groups),
    ] {
        if value == 0 {
            return Err(KernelGenError::BelowMinimum {
                generator: GENERATOR,
                what: what.to_string(),
                value,
                min: 1,
            });
        }
    }
    if spec.dim > DELTA_CHUNK_MAX_DIM {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "dim".to_string(),
            value: spec.dim,
            bound: DELTA_CHUNK_MAX_DIM,
        });
    }
    match spec.qk_repeat {
        ScanQkRepeat::None => {}
        ScanQkRepeat::Grouped(rep) | ScanQkRepeat::Tiled(rep)
            if rep >= 2 && spec.heads.is_multiple_of(rep) => {}
        ScanQkRepeat::Grouped(rep) | ScanQkRepeat::Tiled(rep) => {
            return Err(KernelGenError::NotDivisible {
                generator: GENERATOR,
                dim: "heads".to_string(),
                value: spec.heads,
                divisor: rep.max(2),
            });
        }
    }
    if let DeltaChunkStage::StateCarry { bv, .. } = spec.stage
        && bv != 32
        && bv != 64
    {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "StateCarry bv must be 32 or 64",
        });
    }
    let workgroups = spec
        .checked_workgroups()
        .ok_or_else(|| KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "workgroups".to_string(),
            value: usize::MAX,
            bound: u32::MAX as usize,
        })?;
    let lanes = spec.stage.lanes();
    if spec
        .x_groups
        .checked_mul(lanes)
        .and_then(|t| u32::try_from(t).ok())
        .is_none()
    {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "grid x threads".to_string(),
            value: spec.x_groups.saturating_mul(lanes),
            bound: u32::MAX as usize,
        });
    }
    let y = workgroups.max(1).div_ceil(spec.x_groups);
    if u32::try_from(y).is_err() {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "workgroup rows".to_string(),
            value: y,
            bound: u32::MAX as usize,
        });
    }
    Ok(())
}

/// Build the kernel IR body for `spec` folded onto a 2-D grid `spec.x_groups` workgroups wide.
pub(crate) fn delta_chunk_body(
    name: &str,
    spec: &DeltaChunkSpec,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    validate(spec)?;
    let x_groups = spec.x_groups;
    Ok(match spec.stage {
        DeltaChunkStage::WyPrep {
            dtype,
            layout,
            mask,
        } => build_wy_prep(name, spec, dtype, layout, mask, x_groups, conversions),
        DeltaChunkStage::StateCarry { dtype, layout, bv } => build_state_carry(
            name,
            spec,
            dtype,
            layout,
            bv as usize,
            x_groups,
            conversions,
        ),
        DeltaChunkStage::ChunkOut {
            dtype,
            layout,
            mask,
        } => build_chunk_out(name, spec, dtype, layout, mask, x_groups, conversions),
    })
}

fn f32_params(reads: usize) -> Vec<poot_kernel_ir::LocalDecl> {
    let mut params = Vec::with_capacity(reads + 2);
    params.push(ld(Ty::Unit, false));
    for _ in 0..reads {
        params.push(ld(slice_f32(false), false));
    }
    params.push(ld(slice_f32(true), true));
    params
}

fn param(index: usize) -> Local {
    Local {
        index: index as u32 + 1,
    }
}

fn half_array(dtype: FragmentDtype, len: usize) -> WorkgroupLocalDecl {
    WorkgroupLocalDecl {
        elem_ty: crate::precision::fragment_ty(dtype),
        len: len as u32,
    }
}

fn workgroup_index(c: &mut Cfg, x_groups: usize) -> (Local, Local) {
    let gx = c.index(IndexAxis::GroupX);
    let gy = c.index(IndexAxis::GroupY);
    let lane = c.index(IndexAxis::LocalX);
    let row = uc(c, BinOp::Mul, gy, x_groups);
    let gi = ubin(c, BinOp::Add, row, gx);
    (gi, lane)
}

pub(super) fn qk_head_index(c: &mut Cfg, h: Local, heads: usize, qk_repeat: ScanQkRepeat) -> Local {
    match qk_repeat {
        ScanQkRepeat::None => h,
        ScanQkRepeat::Grouped(rep) => uc(c, BinOp::Div, h, rep),
        ScanQkRepeat::Tiled(rep) => uc(c, BinOp::Rem, h, heads / rep),
    }
}

fn mask_active(c: &mut Cfg, mask: TriMask, col: Local, row: Local) -> Local {
    let op = match mask {
        TriMask::Strict => BinOp::Lt,
        TriMask::Inclusive => BinOp::Le,
    };
    c.bin(Ty::Bool, op, local_op(col), local_op(row))
}

fn stage_narrow(
    c: &mut Cfg,
    micro: MicroTile,
    dtype: FragmentDtype,
    conversions: RoundingConversions,
    x: Local,
) -> Local {
    c.emit(|e| micro.stage_operand(e, OperandPrecision::Narrow(dtype), None, conversions, x))
}

/// Extract elements of `acc` into `(Coord, Local)` pairs, handling `FragmentLayout::Opaque` spill
/// and reload barriers cleanly.
fn extract_elements(
    c: &mut Cfg,
    micro: MicroTile,
    geom: &crate::microtile::Geometry,
    acc: crate::microtile::Acc,
    spill_lds: Option<ScratchLds>,
) -> Vec<(Coord, Local)> {
    if micro.needs_spill() {
        c.emit(|e| micro.spill(e, geom, &acc, spill_lds));
        c.barrier();
    }
    let elems = c.emit(|e| micro.elements(e, geom, acc, spill_lds));
    let mut out = Vec::new();
    elems.for_each(|coord, val| out.push((coord, val)));
    if micro.needs_spill() {
        c.barrier();
    }
    out
}

/// Build Stage 1 (`WyPrep`): cumulative log-decay + `KK = K @ K^T` + Block-Schur `[64, 64]` UT solve +
/// `v_pseudo = (T - I) @ bv + bv` + `k_cumdecay = (T - I) @ kg_raw + kg_raw`.
fn build_wy_prep(
    name: &str,
    spec: &DeltaChunkSpec,
    dtype: FragmentDtype,
    layout: FragmentLayout,
    mask: TriMask,
    x_groups: usize,
    conversions: RoundingConversions,
) -> Body {
    const SOLVE_LDS: u8 = 0;
    const STAGE_A: u8 = 1;
    const STAGE_B: u8 = 2;
    const G_LDS: u8 = 3;
    const BETA_LDS: u8 = 4;
    const SCAN_LDS: u8 = 5;
    const SPILL_LDS: u8 = 6;

    let (n_chunks, batches, len, dim) = (spec.n_chunks(), spec.batches(), spec.len, spec.dim);
    let seq_elems = batches * DELTA_CHUNK_SIZE * dim;
    let d_tiles = dim.div_ceil(DELTA_CHUNK_SIZE);
    let d_tiles_32 = dim.div_ceil(32);

    let tile = FragmentTile {
        dtype,
        layout,
        rows: 1,
        cols: 2,
    };
    let tile_32 = FragmentTile {
        dtype,
        layout,
        rows: 1,
        cols: 1,
    };
    let micro = MicroTile::Fragment(tile);
    let micro_32 = MicroTile::Fragment(tile_32);
    let spill_lds = micro.needs_spill().then_some(ScratchLds::f32(SPILL_LDS));

    let mut c = Cfg::new(f32_params(4));
    let (k_in, v_in, g_in, beta_in, prep_out) = (param(0), param(1), param(2), param(3), param(4));
    let (b, lane) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(b), cu(batches));
    c.if_then(in_range, |c| {
        let h = uc(c, BinOp::Div, b, n_chunks);
        let qk_h = qk_head_index(c, h, spec.heads, spec.qk_repeat);
        let r = uc(c, BinOp::Rem, b, n_chunks);
        let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);
        let h_len = uc(c, BinOp::Mul, h, len);
        let qk_h_len = if spec.qk_repeat == ScanQkRepeat::None {
            h_len
        } else {
            uc(c, BinOp::Mul, qk_h, len)
        };
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);

        let geom = c.emit(|e| micro.geometry(e, lane, WAVES_M, WAVES_N));
        let load_r0 = uc(c, BinOp::Div, lane, DELTA_CHUNK_SIZE);
        let load_c = uc(c, BinOp::Rem, lane, DELTA_CHUNK_SIZE);

        // 1. Load `g` and `beta` on lanes 0..64 and run 6-round Hillis-Steele prefix sum for `G`.
        let is_lane64 = c.bin(Ty::Bool, BinOp::Lt, local_op(lane), cu(DELTA_CHUNK_SIZE));
        c.if_then(is_lane64, |c| {
            let t = ubin(c, BinOp::Add, r_base, lane);
            let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
            let g_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            let beta_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(valid, |c| {
                let pos = ubin(c, BinOp::Add, h_len, t);
                let gl = c.let_(Ty::F32, Rvalue::Use(copy(elem(g_in, pos))));
                let bl = c.let_(Ty::F32, Rvalue::Use(copy(elem(beta_in, pos))));
                c.assign(Place::local(g_val), Rvalue::Use(local_op(gl)));
                c.assign(Place::local(beta_val), Rvalue::Use(local_op(bl)));
            });
            lds_write(c, SCAN_LDS, lane, local_op(g_val));
            lds_write(c, BETA_LDS, lane, local_op(beta_val));
        });
        c.barrier();

        for round in 0..6usize {
            let step = 1usize << round;
            let src_plane = (round & 1) * DELTA_CHUNK_SIZE;
            let dst_plane = ((round + 1) & 1) * DELTA_CHUNK_SIZE;
            c.if_then(is_lane64, |c| {
                let src_idx = uc(c, BinOp::Add, lane, src_plane);
                let cur = lds_read(c, SCAN_LDS, src_idx);
                let acc = c.var(Ty::F32, Rvalue::Use(local_op(cur)));
                let has_prev = c.bin(Ty::Bool, BinOp::Ge, local_op(lane), cu(step));
                c.if_then(has_prev, |c| {
                    let prev_i = uc(c, BinOp::Sub, lane, step);
                    let prev_idx = uc(c, BinOp::Add, prev_i, src_plane);
                    let prev = lds_read(c, SCAN_LDS, prev_idx);
                    let sum = fbin(c, BinOp::Add, cur, prev);
                    c.assign(Place::local(acc), Rvalue::Use(local_op(sum)));
                });
                let dst_idx = uc(c, BinOp::Add, lane, dst_plane);
                lds_write(c, SCAN_LDS, dst_idx, local_op(acc));
            });
            c.barrier();
        }

        c.if_then(is_lane64, |c| {
            let final_g = lds_read(c, SCAN_LDS, lane);
            lds_write(c, G_LDS, lane, local_op(final_g));
            let cum_base = uc(c, BinOp::Add, b_c, 2 * seq_elems);
            let cum_idx = ubin(c, BinOp::Add, cum_base, lane);
            c.assign(elem(prep_out, cum_idx), Rvalue::Use(local_op(final_g)));
        });
        c.barrier();

        // 2. Accumulate `KK = K @ K^T` ([64, 64]) across `d_tiles` of width 64.
        let mut acc_kk = c.emit(|e| micro.accumulator(e.parts().0));
        c.emit(|e| micro.zero(e, &mut acc_kk));

        count(c, cu(0), d_tiles, 1, |c, d_tile| {
            let d0 = uc(c, BinOp::Mul, d_tile, DELTA_CHUNK_SIZE);
            let col = ubin(c, BinOp::Add, d0, load_c);
            let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));

            count(c, cu(0), 4, 1, |c, grp| {
                let grp_base = uc(c, BinOp::Mul, grp, 16);
                for sub in 0..4usize {
                    let row = uc(c, BinOp::Add, grp_base, sub * 4);
                    let row = ubin(c, BinOp::Add, row, load_r0);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, col_ok);
                    let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let pos = ubin(c, BinOp::Add, qk_h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, col);
                        let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, idx))));
                        c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
                    });
                    let narrow = stage_narrow(c, micro, dtype, conversions, val);
                    let lds_row = uc(c, BinOp::Mul, row, STRIDE_64);
                    let lds_slot = ubin(c, BinOp::Add, lds_row, load_c);
                    lds_write(c, STAGE_A, lds_slot, local_op(narrow));
                }
            });
            c.barrier();

            let staged_k = Staged::x_major(STAGE_A, STRIDE_64);
            for k_off in (0..DELTA_CHUNK_SIZE).step_by(FRAG_EDGE) {
                c.emit(|e| micro.step(e, &geom, &mut acc_kk, staged_k, staged_k, k_off));
            }
            c.barrier();
        });

        // 3. Populate `A = mask(col, row) * beta_row * exp(G_row - G_col) * KK` in `SOLVE_LDS`
        //    and run the 256-lane Block-Schur `16 -> 32 -> 64` UT solver.
        let kk_cells = extract_elements(c, micro, &geom, acc_kk, spill_lds);
        for (coord, kk_val) in kk_cells {
            let t_row = ubin(c, BinOp::Add, r_base, coord.row);
            let valid_row = c.bin(Ty::Bool, BinOp::Lt, local_op(t_row), cu(len));
            let active = mask_active(c, mask, coord.col, coord.row);
            let ok = c.both(valid_row, active);
            let a_ij = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(ok, |c| {
                let g_i = lds_read(c, G_LDS, coord.row);
                let g_j = lds_read(c, G_LDS, coord.col);
                let beta_i = lds_read(c, BETA_LDS, coord.row);
                let diff = fbin(c, BinOp::Sub, g_i, g_j);
                let dec = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(diff)));
                let prod = fbin(c, BinOp::Mul, beta_i, dec);
                let scaled = fbin(c, BinOp::Mul, prod, kk_val);
                c.assign(Place::local(a_ij), Rvalue::Use(local_op(scaled)));
            });
            let s_row = uc(c, BinOp::Mul, coord.row, T_STRIDE);
            let s_slot = ubin(c, BinOp::Add, s_row, coord.col);
            lds_write(c, SOLVE_LDS, s_slot, local_op(a_ij));
        }
        c.barrier();

        // Phase S1: Invert 4 diagonal 16x16 blocks in parallel on lanes 0..64.
        let blk16 = uc(c, BinOp::Div, lane, 16);
        let j_loc16 = uc(c, BinOp::Rem, lane, 16);
        let base16 = uc(c, BinOp::Mul, blk16, 16);
        let j16 = ubin(c, BinOp::Add, base16, j_loc16);

        c.if_then(is_lane64, |c| {
            let is_j0 = c.bin(Ty::Bool, BinOp::Eq, local_op(j_loc16), cu(0));
            c.if_then(is_j0, |c| {
                let d0_row = uc(c, BinOp::Mul, base16, T_STRIDE);
                let d0_slot = ubin(c, BinOp::Add, d0_row, base16);
                let a00 = lds_read(c, SOLVE_LDS, d0_slot);
                let t00 = c.bin(Ty::F32, BinOp::Sub, f32c(1.0), local_op(a00));
                lds_write(c, SOLVE_LDS, d0_slot, local_op(t00));
            });
        });
        c.barrier();

        count(c, cu(1), 16, 1, |c, i_loc| {
            let parity = uc(c, BinOp::Rem, i_loc, 2);
            let plane = uc(c, BinOp::Mul, parity, DELTA_CHUNK_SIZE);
            let i16 = ubin(c, BinOp::Add, base16, i_loc);
            let a_ij_hold = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(is_lane64, |c| {
                let row_off = uc(c, BinOp::Mul, i16, T_STRIDE);
                let cell = ubin(c, BinOp::Add, row_off, j16);
                let a_val = lds_read(c, SOLVE_LDS, cell);
                c.assign(Place::local(a_ij_hold), Rvalue::Use(local_op(a_val)));
                let p_slot = ubin(c, BinOp::Add, plane, lane);
                lds_write(c, SCAN_LDS, p_slot, local_op(a_val));
            });
            c.barrier();

            c.if_then(is_lane64, |c| {
                let t_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                let is_lower = c.bin(Ty::Bool, BinOp::Lt, local_op(j_loc16), local_op(i_loc));
                c.if_else(
                    is_lower,
                    |c| {
                        let jj_row = uc(c, BinOp::Mul, j16, T_STRIDE);
                        let jj_slot = ubin(c, BinOp::Add, jj_row, j16);
                        let t_jj = lds_read(c, SOLVE_LDS, jj_slot);
                        let a_tjj = fbin(c, BinOp::Mul, a_ij_hold, t_jj);
                        let neg_a = c.let_(Ty::F32, Rvalue::UnaryOp(UnOp::Neg, local_op(a_tjj)));
                        let acc = c.var(Ty::F32, Rvalue::Use(local_op(neg_a)));
                        let k_start = uc(c, BinOp::Add, j_loc16, 1);
                        let blk_plane = ubin(c, BinOp::Add, plane, base16);
                        count_to(c, local_op(k_start), local_op(i_loc), 1, |c, k_loc| {
                            let a_slot = ubin(c, BinOp::Add, blk_plane, k_loc);
                            let a_ik = lds_read(c, SCAN_LDS, a_slot);
                            let k_abs = ubin(c, BinOp::Add, base16, k_loc);
                            let k_row = uc(c, BinOp::Mul, k_abs, T_STRIDE);
                            let t_slot = ubin(c, BinOp::Add, k_row, j16);
                            let t_kj = lds_read(c, SOLVE_LDS, t_slot);
                            let prod = fbin(c, BinOp::Mul, a_ik, t_kj);
                            let next = fbin(c, BinOp::Sub, acc, prod);
                            c.assign(Place::local(acc), Rvalue::Use(local_op(next)));
                        });
                        c.assign(Place::local(t_val), Rvalue::Use(local_op(acc)));
                    },
                    |c| {
                        let is_diag =
                            c.bin(Ty::Bool, BinOp::Eq, local_op(j_loc16), local_op(i_loc));
                        c.if_then(is_diag, |c| {
                            let diag = c.bin(Ty::F32, BinOp::Sub, f32c(1.0), local_op(a_ij_hold));
                            c.assign(Place::local(t_val), Rvalue::Use(local_op(diag)));
                        });
                    },
                );
                let row_off = uc(c, BinOp::Mul, i16, T_STRIDE);
                let cell = ubin(c, BinOp::Add, row_off, j16);
                lds_write(c, SOLVE_LDS, cell, local_op(t_val));
            });
            c.barrier();
        });

        // Phase S2: Merge 16x16 -> 32x32 (top [16:32, 0:16] and bottom [48:64, 32:48] in parallel).
        let half128 = uc(c, BinOp::Div, lane, 128);
        let in_half128 = uc(c, BinOp::Rem, lane, 128);
        let c_base16 = uc(c, BinOp::Mul, half128, 32);
        let r_base16 = uc(c, BinOp::Add, c_base16, 16);
        let r0_16 = uc(c, BinOp::Div, in_half128, 16);
        let c_loc16 = uc(c, BinOp::Rem, in_half128, 16);
        let r1_16 = uc(c, BinOp::Add, r0_16, 8);
        let row0_16 = ubin(c, BinOp::Add, r_base16, r0_16);
        let row1_16 = ubin(c, BinOp::Add, r_base16, r1_16);
        let col_16 = ubin(c, BinOp::Add, c_base16, c_loc16);

        let u0 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        let u1 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        count(c, cu(0), 16, 1, |c, k| {
            let ck = ubin(c, BinOp::Add, c_base16, k);
            let tk_row = uc(c, BinOp::Mul, ck, T_STRIDE);
            let tk_slot = ubin(c, BinOp::Add, tk_row, col_16);
            let t_kc = lds_read(c, SOLVE_LDS, tk_slot);

            let a0_row = uc(c, BinOp::Mul, row0_16, T_STRIDE);
            let a0_slot = ubin(c, BinOp::Add, a0_row, ck);
            let a0 = lds_read(c, SOLVE_LDS, a0_slot);
            let p0 = fbin(c, BinOp::Mul, a0, t_kc);
            let n0 = fbin(c, BinOp::Add, u0, p0);
            c.assign(Place::local(u0), Rvalue::Use(local_op(n0)));

            let a1_row = uc(c, BinOp::Mul, row1_16, T_STRIDE);
            let a1_slot = ubin(c, BinOp::Add, a1_row, ck);
            let a1 = lds_read(c, SOLVE_LDS, a1_slot);
            let p1 = fbin(c, BinOp::Mul, a1, t_kc);
            let n1 = fbin(c, BinOp::Add, u1, p1);
            c.assign(Place::local(u1), Rvalue::Use(local_op(n1)));
        });
        c.barrier();
        {
            let s0_row = uc(c, BinOp::Mul, row0_16, T_STRIDE);
            let s0 = ubin(c, BinOp::Add, s0_row, col_16);
            lds_write(c, SOLVE_LDS, s0, local_op(u0));
            let s1_row = uc(c, BinOp::Mul, row1_16, T_STRIDE);
            let s1 = ubin(c, BinOp::Add, s1_row, col_16);
            lds_write(c, SOLVE_LDS, s1, local_op(u1));
        }
        c.barrier();

        let t0_16 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        let t1_16 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        count(c, cu(0), 16, 1, |c, k| {
            let rk = ubin(c, BinOp::Add, r_base16, k);
            let uk_row = uc(c, BinOp::Mul, rk, T_STRIDE);
            let uk_slot = ubin(c, BinOp::Add, uk_row, col_16);
            let u_kc = lds_read(c, SOLVE_LDS, uk_slot);

            let l0_row = uc(c, BinOp::Mul, row0_16, T_STRIDE);
            let l0_slot = ubin(c, BinOp::Add, l0_row, rk);
            let l0 = lds_read(c, SOLVE_LDS, l0_slot);
            let p0 = fbin(c, BinOp::Mul, l0, u_kc);
            let n0 = fbin(c, BinOp::Sub, t0_16, p0);
            c.assign(Place::local(t0_16), Rvalue::Use(local_op(n0)));

            let l1_row = uc(c, BinOp::Mul, row1_16, T_STRIDE);
            let l1_slot = ubin(c, BinOp::Add, l1_row, rk);
            let l1 = lds_read(c, SOLVE_LDS, l1_slot);
            let p1 = fbin(c, BinOp::Mul, l1, u_kc);
            let n1 = fbin(c, BinOp::Sub, t1_16, p1);
            c.assign(Place::local(t1_16), Rvalue::Use(local_op(n1)));
        });
        c.barrier();
        {
            let s0_row = uc(c, BinOp::Mul, row0_16, T_STRIDE);
            let s0 = ubin(c, BinOp::Add, s0_row, col_16);
            lds_write(c, SOLVE_LDS, s0, local_op(t0_16));
            let s1_row = uc(c, BinOp::Mul, row1_16, T_STRIDE);
            let s1 = ubin(c, BinOp::Add, s1_row, col_16);
            lds_write(c, SOLVE_LDS, s1, local_op(t1_16));
        }
        c.barrier();

        // Phase S3: Merge 32x32 -> 64x64 (bottom-left [32:64, 0:32] across all 256 lanes).
        let r0_32 = uc(c, BinOp::Div, lane, 32);
        let c_32 = uc(c, BinOp::Rem, lane, 32);
        let rows32: [Local; 4] = std::array::from_fn(|m| uc(c, BinOp::Add, r0_32, 32 + m * 8));

        let w32: [Local; 4] = std::array::from_fn(|_| c.var(Ty::F32, Rvalue::Use(f32c(0.0))));
        count(c, cu(0), 32, 1, |c, k| {
            let tk_row = uc(c, BinOp::Mul, k, T_STRIDE);
            let tk_slot = ubin(c, BinOp::Add, tk_row, c_32);
            let t_kc = lds_read(c, SOLVE_LDS, tk_slot);
            for m in 0..4usize {
                let a_row = uc(c, BinOp::Mul, rows32[m], T_STRIDE);
                let a_slot = ubin(c, BinOp::Add, a_row, k);
                let a_mk = lds_read(c, SOLVE_LDS, a_slot);
                let prod = fbin(c, BinOp::Mul, a_mk, t_kc);
                let next = fbin(c, BinOp::Add, w32[m], prod);
                c.assign(Place::local(w32[m]), Rvalue::Use(local_op(next)));
            }
        });
        c.barrier();
        for m in 0..4usize {
            let s_row = uc(c, BinOp::Mul, rows32[m], T_STRIDE);
            let s_slot = ubin(c, BinOp::Add, s_row, c_32);
            lds_write(c, SOLVE_LDS, s_slot, local_op(w32[m]));
        }
        c.barrier();

        let t32: [Local; 4] = std::array::from_fn(|_| c.var(Ty::F32, Rvalue::Use(f32c(0.0))));
        count(c, cu(0), 32, 1, |c, k| {
            let rk = uc(c, BinOp::Add, k, 32);
            let wk_row = uc(c, BinOp::Mul, rk, T_STRIDE);
            let wk_slot = ubin(c, BinOp::Add, wk_row, c_32);
            let w_kc = lds_read(c, SOLVE_LDS, wk_slot);
            for m in 0..4usize {
                let l_row = uc(c, BinOp::Mul, rows32[m], T_STRIDE);
                let l_slot = ubin(c, BinOp::Add, l_row, rk);
                let l_mk = lds_read(c, SOLVE_LDS, l_slot);
                let prod = fbin(c, BinOp::Mul, l_mk, w_kc);
                let next = fbin(c, BinOp::Sub, t32[m], prod);
                c.assign(Place::local(t32[m]), Rvalue::Use(local_op(next)));
            }
        });
        c.barrier();
        for m in 0..4usize {
            let s_row = uc(c, BinOp::Mul, rows32[m], T_STRIDE);
            let s_slot = ubin(c, BinOp::Add, s_row, c_32);
            lds_write(c, SOLVE_LDS, s_slot, local_op(t32[m]));
        }
        c.barrier();

        // Stage `(T - I)` into `STAGE_A` (`X`-major, stride 72) so the dominant identity diagonal
        // stays exact FP32 in the residual addition while `(T - I)` multiplies on matrix units.
        count(c, cu(0), 4, 1, |c, grp| {
            let grp_base = uc(c, BinOp::Mul, grp, 16);
            for sub in 0..4usize {
                let row = uc(c, BinOp::Add, grp_base, sub * 4);
                let row = ubin(c, BinOp::Add, row, load_r0);
                let s_row = uc(c, BinOp::Mul, row, T_STRIDE);
                let s_slot = ubin(c, BinOp::Add, s_row, load_c);
                let t_raw = lds_read(c, SOLVE_LDS, s_slot);
                let t_mi = c.var(Ty::F32, Rvalue::Use(local_op(t_raw)));
                let is_diag = c.bin(Ty::Bool, BinOp::Eq, local_op(row), local_op(load_c));
                c.if_then(is_diag, |c| {
                    let sub1 = c.bin(Ty::F32, BinOp::Sub, local_op(t_raw), f32c(1.0));
                    c.assign(Place::local(t_mi), Rvalue::Use(local_op(sub1)));
                });
                let narrow = stage_narrow(c, micro, dtype, conversions, t_mi);
                let a_row = uc(c, BinOp::Mul, row, STRIDE_64);
                let a_slot = ubin(c, BinOp::Add, a_row, load_c);
                lds_write(c, STAGE_A, a_slot, local_op(narrow));
            }
        });
        c.barrier();

        // 4. Compute `v_pseudo = (T - I) @ bv + bv` and `k_cumdecay = (T - I) @ kg_raw + kg_raw`
        //    in `[64, 32]` strips so `STAGE_B` takes `4.5 KiB` and total LDS stays `<= 32 KiB`.
        let geom_32 = c.emit(|e| micro_32.geometry(e, lane, WAVES_M, WAVES_N));
        let load32_r0 = uc(c, BinOp::Div, lane, 32);
        let load32_c = uc(c, BinOp::Rem, lane, 32);
        let staged_t = Staged::x_major(STAGE_A, STRIDE_64);
        let staged_b = Staged::x_major(STAGE_B, STRIDE_64);

        count(c, cu(0), d_tiles_32, 1, |c, d_tile| {
            let d0 = uc(c, BinOp::Mul, d_tile, 32);
            let col = ubin(c, BinOp::Add, d0, load32_c);
            let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));

            // 4a. `v_pseudo` strip
            let mut acc_vp = c.emit(|e| micro_32.accumulator(e.parts().0));
            c.emit(|e| micro_32.zero(e, &mut acc_vp));
            count(c, cu(0), 2, 1, |c, grp| {
                let grp_base = uc(c, BinOp::Mul, grp, 32);
                for sub in 0..4usize {
                    let row = uc(c, BinOp::Add, grp_base, sub * 8);
                    let row = ubin(c, BinOp::Add, row, load32_r0);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, col_ok);
                    let bv_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let beta_t = lds_read(c, BETA_LDS, row);
                        let pos = ubin(c, BinOp::Add, h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, col);
                        let v_raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(v_in, idx))));
                        let prod = fbin(c, BinOp::Mul, beta_t, v_raw);
                        c.assign(Place::local(bv_val), Rvalue::Use(local_op(prod)));
                    });
                    let exact_row = uc(c, BinOp::Mul, row, T_STRIDE);
                    let exact_slot = ubin(c, BinOp::Add, exact_row, load32_c);
                    lds_write(c, SOLVE_LDS, exact_slot, local_op(bv_val));

                    let narrow = stage_narrow(c, micro_32, dtype, conversions, bv_val);
                    let b_col = uc(c, BinOp::Mul, load32_c, STRIDE_64);
                    let b_slot = ubin(c, BinOp::Add, b_col, row);
                    lds_write(c, STAGE_B, b_slot, local_op(narrow));
                }
            });
            c.barrier();

            for k_off in (0..DELTA_CHUNK_SIZE).step_by(FRAG_EDGE) {
                c.emit(|e| micro_32.step(e, &geom_32, &mut acc_vp, staged_t, staged_b, k_off));
            }
            let vp_cells = extract_elements(c, micro_32, &geom_32, acc_vp, spill_lds);
            for (coord, corr) in vp_cells {
                let d = ubin(c, BinOp::Add, d0, coord.col);
                let d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(d), cu(dim));
                c.if_then(d_ok, |c| {
                    let exact_row = uc(c, BinOp::Mul, coord.row, T_STRIDE);
                    let exact_slot = ubin(c, BinOp::Add, exact_row, coord.col);
                    let bv_exact = lds_read(c, SOLVE_LDS, exact_slot);
                    let vp = fbin(c, BinOp::Add, corr, bv_exact);
                    let out_row = ubin(c, BinOp::Add, b_c, coord.row);
                    let out_base = uc(c, BinOp::Mul, out_row, dim);
                    let out_idx = ubin(c, BinOp::Add, out_base, d);
                    c.assign(elem(prep_out, out_idx), Rvalue::Use(local_op(vp)));
                });
            }
            c.barrier();

            // 4b. `k_cumdecay` strip
            let mut acc_kcd = c.emit(|e| micro_32.accumulator(e.parts().0));
            c.emit(|e| micro_32.zero(e, &mut acc_kcd));
            count(c, cu(0), 2, 1, |c, grp| {
                let grp_base = uc(c, BinOp::Mul, grp, 32);
                for sub in 0..4usize {
                    let row = uc(c, BinOp::Add, grp_base, sub * 8);
                    let row = ubin(c, BinOp::Add, row, load32_r0);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, col_ok);
                    let kg_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let beta_t = lds_read(c, BETA_LDS, row);
                        let g_t = lds_read(c, G_LDS, row);
                        let a_t = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_t)));
                        let pos = ubin(c, BinOp::Add, qk_h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, col);
                        let k_raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, idx))));
                        let bk = fbin(c, BinOp::Mul, beta_t, k_raw);
                        let prod = fbin(c, BinOp::Mul, bk, a_t);
                        c.assign(Place::local(kg_val), Rvalue::Use(local_op(prod)));
                    });
                    let exact_row = uc(c, BinOp::Mul, row, T_STRIDE);
                    let exact_slot = ubin(c, BinOp::Add, exact_row, load32_c);
                    lds_write(c, SOLVE_LDS, exact_slot, local_op(kg_val));

                    let narrow = stage_narrow(c, micro_32, dtype, conversions, kg_val);
                    let b_col = uc(c, BinOp::Mul, load32_c, STRIDE_64);
                    let b_slot = ubin(c, BinOp::Add, b_col, row);
                    lds_write(c, STAGE_B, b_slot, local_op(narrow));
                }
            });
            c.barrier();

            for k_off in (0..DELTA_CHUNK_SIZE).step_by(FRAG_EDGE) {
                c.emit(|e| micro_32.step(e, &geom_32, &mut acc_kcd, staged_t, staged_b, k_off));
            }
            let kcd_cells = extract_elements(c, micro_32, &geom_32, acc_kcd, spill_lds);
            for (coord, corr) in kcd_cells {
                let d = ubin(c, BinOp::Add, d0, coord.col);
                let d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(d), cu(dim));
                c.if_then(d_ok, |c| {
                    let exact_row = uc(c, BinOp::Mul, coord.row, T_STRIDE);
                    let exact_slot = ubin(c, BinOp::Add, exact_row, coord.col);
                    let kg_exact = lds_read(c, SOLVE_LDS, exact_slot);
                    let kcd = fbin(c, BinOp::Add, corr, kg_exact);
                    let out_row = ubin(c, BinOp::Add, b_c, coord.row);
                    let out_base = uc(c, BinOp::Mul, out_row, dim);
                    let out_col = ubin(c, BinOp::Add, out_base, d);
                    let out_idx = uc(c, BinOp::Add, out_col, seq_elems);
                    c.assign(elem(prep_out, out_idx), Rvalue::Use(local_op(kcd)));
                });
            }
            c.barrier();
        });
    });

    let mut body = c.finish(name);
    body.workgroup_size = [CHUNK_LANES as u32, 1, 1];
    body.unrolling = Unrolling::Generator;
    body.workgroup_locals = vec![
        f32_array(SOLVE_FLOATS),
        half_array(dtype, DELTA_CHUNK_SIZE * STRIDE_64),
        half_array(dtype, 32 * STRIDE_64),
        f32_array(DELTA_CHUNK_SIZE),
        f32_array(DELTA_CHUNK_SIZE),
        f32_array(2 * DELTA_CHUNK_SIZE),
    ];
    if micro.needs_spill() {
        body.workgroup_locals.push(f32_array(OPAQUE_SPILL_FLOATS));
    }
    body
}

/// Build Stage 3 (`ChunkOut`): `QK = Q @ K^T` + causal decay score masking +
/// `o = masked_scores @ v_new + inter` + trailing `s_final` pack into `[1, H, L + D, D]`.
fn build_chunk_out(
    name: &str,
    spec: &DeltaChunkSpec,
    dtype: FragmentDtype,
    layout: FragmentLayout,
    mask: TriMask,
    x_groups: usize,
    conversions: RoundingConversions,
) -> Body {
    const STAGE_A: u8 = 0;
    const STAGE_B: u8 = 1;
    const G_LDS: u8 = 2;
    const SPILL_LDS: u8 = 3;

    let (heads, n_chunks, batches, len, dim) = (
        spec.heads,
        spec.n_chunks(),
        spec.batches(),
        spec.len,
        spec.dim,
    );
    let seq_elems = batches * DELTA_CHUNK_SIZE * dim;
    let state_elems = heads * dim * dim;
    let d_tiles = dim.div_ceil(DELTA_CHUNK_SIZE);
    let head_out_elems = if spec.split_state {
        len * dim
    } else {
        (len + dim) * dim
    };
    let len_out_elems = len * dim;
    let scale = 1.0 / (dim as f32).sqrt();

    let tile = FragmentTile {
        dtype,
        layout,
        rows: 1,
        cols: 2,
    };
    let micro = MicroTile::Fragment(tile);
    let spill_lds = micro.needs_spill().then_some(ScratchLds::f32(SPILL_LDS));

    let params = if spec.split_state {
        let mut p = Vec::with_capacity(7);
        p.push(ld(Ty::Unit, false));
        for _ in 0..4 {
            p.push(ld(slice_f32(false), false));
        }
        p.push(ld(slice_f32(true), true));
        p.push(ld(slice_f32(true), true));
        p
    } else {
        f32_params(4)
    };
    let mut c = Cfg::new(params);
    let (q_in, k_in, prep_in, carry_in) = (param(0), param(1), param(2), param(3));
    let (out_state, out) = if spec.split_state {
        (Some(param(4)), param(5))
    } else {
        (None, param(4))
    };
    let (gi, lane) = workgroup_index(&mut c, x_groups);
    let is_chunk_group = c.bin(Ty::Bool, BinOp::Lt, local_op(gi), cu(batches));
    c.if_else(
        is_chunk_group,
        |c| {
            let b = gi;
            let h = uc(c, BinOp::Div, b, n_chunks);
            let qk_h = qk_head_index(c, h, heads, spec.qk_repeat);
            let r = uc(c, BinOp::Rem, b, n_chunks);
            let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);
            let qk_h_len = uc(c, BinOp::Mul, qk_h, len);
            let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
            let h_out_base = uc(c, BinOp::Mul, h, head_out_elems);

            let geom = c.emit(|e| micro.geometry(e, lane, WAVES_M, WAVES_N));
            let load_r0 = uc(c, BinOp::Div, lane, DELTA_CHUNK_SIZE);
            let load_c = uc(c, BinOp::Rem, lane, DELTA_CHUNK_SIZE);

            let is_lane64 = c.bin(Ty::Bool, BinOp::Lt, local_op(lane), cu(DELTA_CHUNK_SIZE));
            c.if_then(is_lane64, |c| {
                let cum_base = uc(c, BinOp::Add, b_c, 2 * seq_elems);
                let cum_idx = ubin(c, BinOp::Add, cum_base, lane);
                let g_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(prep_in, cum_idx))));
                lds_write(c, G_LDS, lane, local_op(g_val));
            });

            // 1. Accumulate `QK = Q @ K^T` ([64, 64]).
            let mut acc_qk = c.emit(|e| micro.accumulator(e.parts().0));
            c.emit(|e| micro.zero(e, &mut acc_qk));
            count(c, cu(0), d_tiles, 1, |c, d_tile| {
                let d0 = uc(c, BinOp::Mul, d_tile, DELTA_CHUNK_SIZE);
                let col = ubin(c, BinOp::Add, d0, load_c);
                let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));

                count(c, cu(0), 4, 1, |c, grp| {
                    let grp_base = uc(c, BinOp::Mul, grp, 16);
                    for sub in 0..4usize {
                        let row = uc(c, BinOp::Add, grp_base, sub * 4);
                        let row = ubin(c, BinOp::Add, row, load_r0);
                        let t = ubin(c, BinOp::Add, r_base, row);
                        let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                        let ok = c.both(t_ok, col_ok);
                        let q_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                        let k_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                        c.if_then(ok, |c| {
                            let pos = ubin(c, BinOp::Add, qk_h_len, t);
                            let pos_d = uc(c, BinOp::Mul, pos, dim);
                            let idx = ubin(c, BinOp::Add, pos_d, col);
                            let ql = c.let_(Ty::F32, Rvalue::Use(copy(elem(q_in, idx))));
                            let kl = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, idx))));
                            c.assign(Place::local(q_val), Rvalue::Use(local_op(ql)));
                            c.assign(Place::local(k_val), Rvalue::Use(local_op(kl)));
                        });
                        let qn = stage_narrow(c, micro, dtype, conversions, q_val);
                        let kn = stage_narrow(c, micro, dtype, conversions, k_val);
                        let lds_row = uc(c, BinOp::Mul, row, STRIDE_64);
                        let lds_slot = ubin(c, BinOp::Add, lds_row, load_c);
                        lds_write(c, STAGE_A, lds_slot, local_op(qn));
                        lds_write(c, STAGE_B, lds_slot, local_op(kn));
                    }
                });
                c.barrier();

                let staged_q = Staged::x_major(STAGE_A, STRIDE_64);
                let staged_k = Staged::x_major(STAGE_B, STRIDE_64);
                for k_off in (0..DELTA_CHUNK_SIZE).step_by(FRAG_EDGE) {
                    c.emit(|e| micro.step(e, &geom, &mut acc_qk, staged_q, staged_k, k_off));
                }
                c.barrier();
            });

            // 2. Fused causal decay score masking directly into `STAGE_A` (`X`-major, stride 72).
            let qk_cells = extract_elements(c, micro, &geom, acc_qk, spill_lds);
            for (coord, qk_val) in qk_cells {
                let t_row = ubin(c, BinOp::Add, r_base, coord.row);
                let valid_row = c.bin(Ty::Bool, BinOp::Lt, local_op(t_row), cu(len));
                let active = mask_active(c, mask, coord.col, coord.row);
                let ok = c.both(valid_row, active);
                let ms_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                c.if_then(ok, |c| {
                    let g_i = lds_read(c, G_LDS, coord.row);
                    let g_j = lds_read(c, G_LDS, coord.col);
                    let diff = fbin(c, BinOp::Sub, g_i, g_j);
                    let dec = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(diff)));
                    let qs = c.bin(Ty::F32, BinOp::Mul, local_op(qk_val), f32c(scale));
                    let prod = fbin(c, BinOp::Mul, qs, dec);
                    c.assign(Place::local(ms_val), Rvalue::Use(local_op(prod)));
                });
                let narrow = stage_narrow(c, micro, dtype, conversions, ms_val);
                let a_row = uc(c, BinOp::Mul, coord.row, STRIDE_64);
                let a_slot = ubin(c, BinOp::Add, a_row, coord.col);
                lds_write(c, STAGE_A, a_slot, local_op(narrow));
            }
            c.barrier();

            // 3. `o = masked_scores @ v_new + inter` -> write directly into `out[h, 0..L, 0..D]`.
            let staged_ms = Staged::x_major(STAGE_A, STRIDE_64);
            let staged_vn = Staged::x_major(STAGE_B, STRIDE_64);
            count(c, cu(0), d_tiles, 1, |c, d_tile| {
                let d0 = uc(c, BinOp::Mul, d_tile, DELTA_CHUNK_SIZE);
                let col = ubin(c, BinOp::Add, d0, load_c);
                let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));

                let mut acc_o = c.emit(|e| micro.accumulator(e.parts().0));
                c.emit(|e| micro.zero(e, &mut acc_o));
                count(c, cu(0), 4, 1, |c, grp| {
                    let grp_base = uc(c, BinOp::Mul, grp, 16);
                    for sub in 0..4usize {
                        let row = uc(c, BinOp::Add, grp_base, sub * 4);
                        let row = ubin(c, BinOp::Add, row, load_r0);
                        let vn_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                        c.if_then(col_ok, |c| {
                            let f_row = ubin(c, BinOp::Add, b_c, row);
                            let f_base = uc(c, BinOp::Mul, f_row, dim);
                            let f_idx = ubin(c, BinOp::Add, f_base, col);
                            let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(carry_in, f_idx))));
                            c.assign(Place::local(vn_val), Rvalue::Use(local_op(loaded)));
                        });
                        let narrow = stage_narrow(c, micro, dtype, conversions, vn_val);
                        let b_col = uc(c, BinOp::Mul, load_c, STRIDE_64);
                        let b_slot = ubin(c, BinOp::Add, b_col, row);
                        lds_write(c, STAGE_B, b_slot, local_op(narrow));
                    }
                });
                c.barrier();

                for k_off in (0..DELTA_CHUNK_SIZE).step_by(FRAG_EDGE) {
                    c.emit(|e| micro.step(e, &geom, &mut acc_o, staged_ms, staged_vn, k_off));
                }
                let o_cells = extract_elements(c, micro, &geom, acc_o, spill_lds);
                for (coord, intra_val) in o_cells {
                    let t = ubin(c, BinOp::Add, r_base, coord.row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let d = ubin(c, BinOp::Add, d0, coord.col);
                    let d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(d), cu(dim));
                    let ok = c.both(t_ok, d_ok);
                    c.if_then(ok, |c| {
                        let f_row = ubin(c, BinOp::Add, b_c, coord.row);
                        let f_base = uc(c, BinOp::Mul, f_row, dim);
                        let f_col = ubin(c, BinOp::Add, f_base, d);
                        let inter_idx = uc(c, BinOp::Add, f_col, seq_elems);
                        let inter_val =
                            c.let_(Ty::F32, Rvalue::Use(copy(elem(carry_in, inter_idx))));
                        let sum = fbin(c, BinOp::Add, intra_val, inter_val);

                        let t_off = uc(c, BinOp::Mul, t, dim);
                        let out_base = ubin(c, BinOp::Add, h_out_base, t_off);
                        let out_idx = ubin(c, BinOp::Add, out_base, d);
                        c.assign(elem(out, out_idx), Rvalue::Use(local_op(sum)));
                    });
                }
                c.barrier();
            });
        },
        |c| {
            // Trailing workgroups publish `s_final [H, D, D]` into side write 0 (`out_state`) when
            // split, or pack it into `out[h, L..L+D, 0..D]` when packed.
            let sg = uc(c, BinOp::Sub, gi, batches);
            let sg_base = uc(c, BinOp::Mul, sg, CHUNK_LANES);
            let s_idx = ubin(c, BinOp::Add, sg_base, lane);
            let in_state = c.bin(Ty::Bool, BinOp::Lt, local_op(s_idx), cu(state_elems));
            c.if_then(in_state, |c| {
                let src_idx = uc(c, BinOp::Add, s_idx, 2 * seq_elems);
                let val = c.let_(Ty::F32, Rvalue::Use(copy(elem(carry_in, src_idx))));
                if let Some(state_dst) = out_state {
                    c.assign(elem(state_dst, s_idx), Rvalue::Use(local_op(val)));
                } else {
                    let h = uc(c, BinOp::Div, s_idx, dim * dim);
                    let rem = uc(c, BinOp::Rem, s_idx, dim * dim);
                    let h_base = uc(c, BinOp::Mul, h, head_out_elems);
                    let state_base = uc(c, BinOp::Add, h_base, len_out_elems);
                    let dst_idx = ubin(c, BinOp::Add, state_base, rem);
                    c.assign(elem(out, dst_idx), Rvalue::Use(local_op(val)));
                }
            });
        },
    );

    let mut body = c.finish(name);
    body.workgroup_size = [CHUNK_LANES as u32, 1, 1];
    body.unrolling = Unrolling::Generator;
    body.workgroup_locals = vec![
        half_array(dtype, DELTA_CHUNK_SIZE * STRIDE_64),
        half_array(dtype, DELTA_CHUNK_SIZE * STRIDE_64),
        f32_array(DELTA_CHUNK_SIZE),
    ];
    if micro.needs_spill() {
        body.workgroup_locals.push(f32_array(OPAQUE_SPILL_FLOATS));
    }
    body
}
