//! Chunkwise `C = 64` UT/WY delta-rule scan kernels (POOT-1761).
//!
//! Each stage implements one piece of `poot_graph_ir::ops::delta_rule_chunked` over chunk-batched
//! `[H, n_chunks, 64, ..]` scratch buffers so that the matrix contractions (`K @ K^T`, `Q @ K^T`,
//! `T @ (beta * V)`, `T @ (beta * A * K)`, `[k_cumdecay; Q * A] @ S`, `masked_scores @ v_new`)
//! execute as batched `Schedule::FragmentTiled` dense tiled matmuls while the intra-chunk
//! `[64, 64]` cumulative-decay + unit-lower-triangular UT/WY solver and inter-chunk FP32 state
//! carry run in compact LDS-backed generated kernels.

use std::hash::{Hash, Hasher};

use poot_kernel_ir::{BinOp, Body, IndexAxis, Local, MathOp, Place, Rvalue, Ty, UnOp};

use crate::KernelGenError;
use crate::attention::{
    count, count_to, f32_array, f32c, fbin, lds_read, lds_write, local_op, ubin, uc,
};
use crate::data_movement::Cfg;
use crate::emit::{cu, emit_read_meta};
use crate::helpers::{copy, elem, ld, slice_dtype, slice_f32};

/// Fixed chunk size `C = 64` for chunkwise UT/WY matrix lowering of `OpKind::Scan(DeltaRule)`.
pub const DELTA_CHUNK_SIZE: usize = 64;

/// Lanes per workgroup for flat elementwise and movement stages of the chunkwise pipeline.
const FLAT_LANES: usize = 256;

/// Tile edge (`16 x 16 = 256` lanes) for the exact FP32 inter-chunk state-update kernel.
const STATE_TILE: usize = 16;

/// Padded LDS row stride for `[64, 64]` triangular matrix `T` (avoids 32-way bank conflicts).
const T_STRIDE: usize = DELTA_CHUNK_SIZE + 1;

/// Padded LDS row stride for `[64, 16]` staged tiles in `StateUpdate`.
const STATE_TILE_STRIDE: usize = STATE_TILE + 1;

/// Minimum workgroup-local memory (bytes) required by [`DeltaChunkStage::UtSolve`].
pub const DELTA_CHUNK_MIN_LDS_BYTES: u64 = ((DELTA_CHUNK_SIZE * T_STRIDE
    + DELTA_CHUNK_SIZE
    + 2 * DELTA_CHUNK_SIZE
    + DELTA_CHUNK_SIZE)
    * 4) as u64;

/// Minimum workgroup invocation limit required by [`DeltaChunkStage::StateUpdate`] and flat stages.
pub const DELTA_CHUNK_MIN_WORKGROUP: u32 = FLAT_LANES as u32;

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

/// Which stage of the chunkwise `C = 64` UT/WY delta-rule pipeline a [`DeltaChunkSpec`] generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeltaChunkStage {
    /// Hillis-Steele cumulative log-decay `G[b, i] = cumsum(g)[i]`, zero-padded past `L`.
    /// Params: `(g, cumlog)`.
    Cumlog,
    /// Zero-pad `[1, H, L, D]` to `[H, n_chunks, 64, D]`.
    /// Params: `(src, dst)`.
    PadSeq,
    /// Fused `[64, 64]` intra-chunk UT/WY solver in LDS (`T = (I + attn)^{-1}`).
    /// Params: `(kk, cumlog, beta, t_out)`.
    UtSolve {
        /// Triangular mask applied to `attn` (`TriMask::Strict` for UT/WY).
        mask: TriMask,
    },
    /// Intra-chunk output score mask: `mask(i, j) * (1 / sqrt(D)) * exp(G_i - G_j) * QK[i, j]`.
    /// Params: `(qk, cumlog, masked_out)`.
    MaskScores {
        /// Triangular mask applied to output scores (`TriMask::Inclusive` for post-update output).
        mask: TriMask,
    },
    /// `bv[b, i, d] = (t < L) ? beta[h, t] * v[h, t, d] : 0.0`.
    /// Params: `(v, beta, bv_out)`.
    ScaleBetaV,
    /// `kg_raw[b, i, d] = (t < L) ? beta[h, t] * exp(G[b, i]) * k[h, t, d] : 0.0`.
    /// Params: `(k, cumlog, beta, kg_out)`.
    ScaleBetaAK,
    /// `qa[b, i, d] = (t < L) ? q[h, t, d] * (1 / sqrt(D)) * exp(G[b, i]) : 0.0`.
    /// Params: `(q, cumlog, qa_out)`.
    ScaleQA,
    /// Gather chunk `r = meta[0]` of `k_cumdecay` and `qa` into `[H, 128, D]`.
    /// Params: `(k_cumdecay, qa, meta, pair_out)`.
    GatherCarryPair,
    /// Write `v_new[h, r, i, d] = v_pseudo[h, r, i, d] - pair_out[h, i, d]` for `r = meta[0]`.
    /// Params: `(v_pseudo, pair_out, meta, v_new_all)`.
    SubVNew,
    /// Copy `inter[h, r, i, d] = pair_out[h, 64 + i, d]` for `r = meta[0]`.
    /// Params: `(pair_out, meta, inter_all)`.
    CopyInter,
    /// Exact FP32 inter-chunk state carry for `r = meta[0]`:
    /// `S_next = S_cur * exp(G[r, 63]) + (K[r] * exp(G[r, 63] - G[r]))^T @ v_new[r]`.
    /// Params: `(s_cur, k, cumlog, v_new_all, meta, s_next)`.
    StateUpdate,
    /// Pack unpadded `o [H, 0..L, D]` and final `s_out [H, D, D]` into `[1, H, L + D, D]`.
    /// Params: `(o_padded, s_final, out)`.
    PackOutput,
}

impl DeltaChunkStage {
    /// Whether this stage reads a 1-word runtime chunk index from `meta[0]`.
    pub const fn takes_chunk_meta(self) -> bool {
        matches!(
            self,
            Self::GatherCarryPair | Self::SubVNew | Self::CopyInter | Self::StateUpdate
        )
    }

    /// Workgroup width in lanes for this stage.
    pub const fn lanes(self) -> usize {
        match self {
            Self::Cumlog | Self::UtSolve { .. } | Self::MaskScores { .. } => DELTA_CHUNK_SIZE,
            Self::PadSeq
            | Self::ScaleBetaV
            | Self::ScaleBetaAK
            | Self::ScaleQA
            | Self::GatherCarryPair
            | Self::SubVNew
            | Self::CopyInter
            | Self::StateUpdate
            | Self::PackOutput => FLAT_LANES,
        }
    }
}

/// Request specification for one generated stage of the chunkwise `C = 64` UT/WY delta-rule plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaChunkSpec {
    /// Which pipeline stage this kernel executes.
    pub stage: DeltaChunkStage,
    /// Value head count `H`.
    pub heads: usize,
    /// Unpadded sequence length `L`.
    pub len: usize,
    /// Head width `D`.
    pub dim: usize,
    /// Workgroup columns (`group_x` bound) baked into `workgroup_index` when folding 2-D launches.
    /// Kept in the spec and [`Hash`] so targets with differing `max_grid[0]` never collide on one
    /// cached body.
    pub x_groups: usize,
    /// Runtime chunk index `r` passed via a 1-word metadata buffer (`meta = [r]`) for per-chunk
    /// carry stages. Excluded from [`Hash`] (only its presence is hashed) so all `n_chunks`
    /// invocations share one compiled kernel binary.
    pub chunk_meta: Option<u32>,
}

impl Hash for DeltaChunkSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.stage.hash(state);
        self.heads.hash(state);
        self.len.hash(state);
        self.dim.hash(state);
        self.x_groups.hash(state);
        self.chunk_meta.is_some().hash(state);
    }
}

impl DeltaChunkSpec {
    /// Construct a [`DeltaChunkSpec`] with `x_groups` folded to fit `caps.max_grid` and `u32`
    /// thread extents (`x_groups * lanes <= u32::MAX`).
    pub fn for_caps(
        stage: DeltaChunkStage,
        heads: usize,
        len: usize,
        dim: usize,
        chunk_meta: Option<u32>,
        caps: &poot_target::DeviceCaps,
    ) -> Result<Self, KernelGenError> {
        let mut spec = Self {
            stage,
            heads,
            len,
            dim,
            x_groups: 1,
            chunk_meta,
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
        let workgroups = spec
            .checked_workgroups()
            .ok_or_else(|| KernelGenError::ExceedsBound {
                generator: GENERATOR,
                what: "workgroups".to_string(),
                value: usize::MAX,
                bound: caps.max_grid[1] as usize,
            })?;
        let lanes = stage.lanes();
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
    pub const fn n_chunks(&self) -> usize {
        self.len.div_ceil(DELTA_CHUNK_SIZE)
    }

    /// Total chunk-batch count `B = heads * n_chunks`.
    pub const fn batches(&self) -> usize {
        self.heads * self.n_chunks()
    }

    /// Overflow-checked number of workgroups launched by this stage.
    pub const fn checked_workgroups(&self) -> Option<usize> {
        let Some(batches) = self.heads.checked_mul(self.n_chunks()) else {
            return None;
        };
        match self.stage {
            DeltaChunkStage::Cumlog
            | DeltaChunkStage::UtSolve { .. }
            | DeltaChunkStage::MaskScores { .. } => Some(batches),
            DeltaChunkStage::PadSeq
            | DeltaChunkStage::ScaleBetaV
            | DeltaChunkStage::ScaleBetaAK
            | DeltaChunkStage::ScaleQA => {
                let Some(bc) = batches.checked_mul(DELTA_CHUNK_SIZE) else {
                    return None;
                };
                let Some(elems) = bc.checked_mul(self.dim) else {
                    return None;
                };
                Some(elems.div_ceil(FLAT_LANES))
            }
            DeltaChunkStage::GatherCarryPair => {
                let Some(hc) = self.heads.checked_mul(2 * DELTA_CHUNK_SIZE) else {
                    return None;
                };
                let Some(elems) = hc.checked_mul(self.dim) else {
                    return None;
                };
                Some(elems.div_ceil(FLAT_LANES))
            }
            DeltaChunkStage::SubVNew | DeltaChunkStage::CopyInter => {
                let Some(hc) = self.heads.checked_mul(DELTA_CHUNK_SIZE) else {
                    return None;
                };
                let Some(elems) = hc.checked_mul(self.dim) else {
                    return None;
                };
                Some(elems.div_ceil(FLAT_LANES))
            }
            DeltaChunkStage::StateUpdate => {
                let tiles = self.dim.div_ceil(STATE_TILE);
                let Some(ht) = self.heads.checked_mul(tiles) else {
                    return None;
                };
                ht.checked_mul(tiles)
            }
            DeltaChunkStage::PackOutput => {
                let Some(head_rows) = self.len.checked_add(self.dim) else {
                    return None;
                };
                let Some(rows) = self.heads.checked_mul(head_rows) else {
                    return None;
                };
                let Some(elems) = rows.checked_mul(self.dim) else {
                    return None;
                };
                Some(elems.div_ceil(FLAT_LANES))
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

const GENERATOR: &str = "delta_chunk_body";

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
    if spec.stage.takes_chunk_meta() != spec.chunk_meta.is_some() {
        return Err(KernelGenError::Unsupported {
            request: GENERATOR,
            reason: "chunk_meta presence must match stage requirements",
        });
    }
    if let Some(chunk) = spec.chunk_meta
        && chunk as usize >= spec.n_chunks()
    {
        return Err(KernelGenError::ExceedsBound {
            generator: GENERATOR,
            what: "chunk_meta".to_string(),
            value: chunk as usize,
            bound: spec.n_chunks() - 1,
        });
    }
    Ok(())
}

/// Build the kernel IR body for `spec` folded onto a 2-D grid `spec.x_groups` workgroups wide.
pub(crate) fn delta_chunk_body(name: &str, spec: &DeltaChunkSpec) -> Result<Body, KernelGenError> {
    validate(spec)?;
    let x_groups = spec.x_groups;
    Ok(match spec.stage {
        DeltaChunkStage::Cumlog => build_cumlog(name, spec, x_groups),
        DeltaChunkStage::PadSeq => build_pad_seq(name, spec, x_groups),
        DeltaChunkStage::UtSolve { mask } => build_ut_solve(name, spec, mask, x_groups),
        DeltaChunkStage::MaskScores { mask } => build_mask_scores(name, spec, mask, x_groups),
        DeltaChunkStage::ScaleBetaV => build_scale_beta_v(name, spec, x_groups),
        DeltaChunkStage::ScaleBetaAK => build_scale_beta_ak(name, spec, x_groups),
        DeltaChunkStage::ScaleQA => build_scale_qa(name, spec, x_groups),
        DeltaChunkStage::GatherCarryPair => build_gather_carry_pair(name, spec, x_groups),
        DeltaChunkStage::SubVNew => build_sub_vnew(name, spec, x_groups),
        DeltaChunkStage::CopyInter => build_copy_inter(name, spec, x_groups),
        DeltaChunkStage::StateUpdate => build_state_update(name, spec, x_groups),
        DeltaChunkStage::PackOutput => build_pack_output(name, spec, x_groups),
    })
}

fn f32_params(reads: usize, has_meta: bool) -> Vec<poot_kernel_ir::LocalDecl> {
    let mut params = Vec::with_capacity(reads + usize::from(has_meta) + 2);
    params.push(ld(Ty::Unit, false));
    for _ in 0..reads {
        params.push(ld(slice_f32(false), false));
    }
    if has_meta {
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    params.push(ld(slice_f32(true), true));
    params
}

fn param(index: usize) -> Local {
    Local {
        index: index as u32 + 1,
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

fn flat_index(c: &mut Cfg, x_groups: usize) -> Local {
    let (gi, lane) = workgroup_index(c, x_groups);
    let base = uc(c, BinOp::Mul, gi, FLAT_LANES);
    ubin(c, BinOp::Add, base, lane)
}

fn read_meta_u32(c: &mut Cfg, meta: Local, idx: usize) -> Local {
    c.emit(|e| emit_read_meta(e, meta, idx))
}

fn mask_active(c: &mut Cfg, mask: TriMask, col: Local, row: Local) -> Local {
    let op = match mask {
        TriMask::Strict => BinOp::Lt,
        TriMask::Inclusive => BinOp::Le,
    };
    c.bin(Ty::Bool, op, local_op(col), local_op(row))
}

fn build_cumlog(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let n_chunks = spec.n_chunks();
    let batches = spec.batches();
    let len = spec.len;
    let mut c = Cfg::new(f32_params(1, false));
    let (g_in, cumlog_out) = (param(0), param(1));
    let (b, i) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(b), cu(batches));
    c.if_then(in_range, |c| {
        let h = uc(c, BinOp::Div, b, n_chunks);
        let r = uc(c, BinOp::Rem, b, n_chunks);
        let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);
        let t = ubin(c, BinOp::Add, r_base, i);
        let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let idx = ubin(c, BinOp::Add, h_base, t);
            let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(g_in, idx))));
            c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
        });
        lds_write(c, 0, i, local_op(val));
        c.barrier();
        // 6-round Hillis-Steele doubling scan (ping-pong across planes 0 and 64).
        for round in 0..6usize {
            let step = 1usize << round;
            let src_plane = (round & 1) * DELTA_CHUNK_SIZE;
            let dst_plane = ((round + 1) & 1) * DELTA_CHUNK_SIZE;
            let src_idx = uc(c, BinOp::Add, i, src_plane);
            let cur = lds_read(c, 0, src_idx);
            let acc = c.var(Ty::F32, Rvalue::Use(local_op(cur)));
            let has_prev = c.bin(Ty::Bool, BinOp::Ge, local_op(i), cu(step));
            c.if_then(has_prev, |c| {
                let prev_i = uc(c, BinOp::Sub, i, step);
                let prev_idx = uc(c, BinOp::Add, prev_i, src_plane);
                let prev = lds_read(c, 0, prev_idx);
                let sum = fbin(c, BinOp::Add, cur, prev);
                c.assign(Place::local(acc), Rvalue::Use(local_op(sum)));
            });
            let dst_idx = uc(c, BinOp::Add, i, dst_plane);
            lds_write(c, 0, dst_idx, local_op(acc));
            c.barrier();
        }
        // After 6 (even) rounds, final prefix sum sits in plane 0 (`0..64`).
        let final_val = lds_read(c, 0, i);
        let out_base = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let out_idx = ubin(c, BinOp::Add, out_base, i);
        c.assign(elem(cumlog_out, out_idx), Rvalue::Use(local_op(final_val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [DELTA_CHUNK_SIZE as u32, 1, 1];
    body.workgroup_locals = vec![f32_array(2 * DELTA_CHUNK_SIZE)];
    body
}

fn build_pad_seq(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (n_chunks, len, dim) = (spec.n_chunks(), spec.len, spec.dim);
    let total = spec.batches() * DELTA_CHUNK_SIZE * dim;
    let mut c = Cfg::new(f32_params(1, false));
    let (src, dst) = (param(0), param(1));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let d = uc(c, BinOp::Rem, idx, dim);
        let row = uc(c, BinOp::Div, idx, dim);
        let lp = n_chunks * DELTA_CHUNK_SIZE;
        let h = uc(c, BinOp::Div, row, lp);
        let t = uc(c, BinOp::Rem, row, lp);
        let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let pos = ubin(c, BinOp::Add, h_base, t);
            let pos_d = uc(c, BinOp::Mul, pos, dim);
            let src_idx = ubin(c, BinOp::Add, pos_d, d);
            let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(src, src_idx))));
            c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
        });
        c.assign(elem(dst, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_ut_solve(name: &str, spec: &DeltaChunkSpec, mask: TriMask, x_groups: usize) -> Body {
    const T_LDS: u8 = 0;
    const G_LDS: u8 = 1;
    const ROW_LDS: u8 = 2;
    const BETA_LDS: u8 = 3;

    let (n_chunks, batches, len) = (spec.n_chunks(), spec.batches(), spec.len);
    let mut c = Cfg::new(f32_params(3, false));
    let (kk_in, cumlog_in, beta_in, t_out) = (param(0), param(1), param(2), param(3));
    let (b, j) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(b), cu(batches));
    c.if_then(in_range, |c| {
        let h = uc(c, BinOp::Div, b, n_chunks);
        let r = uc(c, BinOp::Rem, b, n_chunks);
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let b_cc = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE * DELTA_CHUNK_SIZE);
        let g_idx = ubin(c, BinOp::Add, b_c, j);
        let g_j = c.let_(Ty::F32, Rvalue::Use(copy(elem(cumlog_in, g_idx))));
        lds_write(c, G_LDS, j, local_op(g_j));

        let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);
        let t_j = ubin(c, BinOp::Add, r_base, j);
        let valid_j = c.bin(Ty::Bool, BinOp::Lt, local_op(t_j), cu(len));
        let beta_j = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid_j, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let b_idx = ubin(c, BinOp::Add, h_base, t_j);
            let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(beta_in, b_idx))));
            c.assign(Place::local(beta_j), Rvalue::Use(local_op(loaded)));
        });
        lds_write(c, BETA_LDS, j, local_op(beta_j));
        c.barrier();

        // Solve row `i = 0..64` in parallel across columns `j = 0..64`, 1 barrier per row via
        // alternating 64-float planes in `ROW_LDS`.
        count(c, cu(0), DELTA_CHUNK_SIZE, 1, |c, i| {
            let g_i = lds_read(c, G_LDS, i);
            let beta_i = lds_read(c, BETA_LDS, i);
            let row_off = uc(c, BinOp::Mul, i, DELTA_CHUNK_SIZE);
            let cell_base = ubin(c, BinOp::Add, b_cc, row_off);
            let cell_idx = ubin(c, BinOp::Add, cell_base, j);
            let t_i = ubin(c, BinOp::Add, r_base, i);
            let valid_i = c.bin(Ty::Bool, BinOp::Lt, local_op(t_i), cu(len));

            let active = mask_active(c, mask, j, i);
            let a_ij = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(valid_i, |c| {
                c.if_then(active, |c| {
                    let kk_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(kk_in, cell_idx))));
                    let diff = fbin(c, BinOp::Sub, g_i, g_j);
                    let decay = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(diff)));
                    let prod = fbin(c, BinOp::Mul, beta_i, decay);
                    let scaled = fbin(c, BinOp::Mul, prod, kk_val);
                    c.assign(Place::local(a_ij), Rvalue::Use(local_op(scaled)));
                });
            });

            let parity = uc(c, BinOp::Rem, i, 2);
            let plane = uc(c, BinOp::Mul, parity, DELTA_CHUNK_SIZE);
            let row_slot = ubin(c, BinOp::Add, plane, j);
            lds_write(c, ROW_LDS, row_slot, local_op(a_ij));
            c.barrier();

            let t_ij = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            let is_strict_lower = c.bin(Ty::Bool, BinOp::Lt, local_op(j), local_op(i));
            c.if_else(
                is_strict_lower,
                |c| {
                    let neg_a = c.let_(Ty::F32, Rvalue::UnaryOp(UnOp::Neg, local_op(a_ij)));
                    let acc = c.var(Ty::F32, Rvalue::Use(local_op(neg_a)));
                    let k_start = uc(c, BinOp::Add, j, 1);
                    count_to(c, local_op(k_start), local_op(i), 1, |c, k| {
                        let a_slot = ubin(c, BinOp::Add, plane, k);
                        let a_ik = lds_read(c, ROW_LDS, a_slot);
                        let t_row = uc(c, BinOp::Mul, k, T_STRIDE);
                        let t_slot = ubin(c, BinOp::Add, t_row, j);
                        let t_kj = lds_read(c, T_LDS, t_slot);
                        let prod = fbin(c, BinOp::Mul, a_ik, t_kj);
                        let next = fbin(c, BinOp::Sub, acc, prod);
                        c.assign(Place::local(acc), Rvalue::Use(local_op(next)));
                    });
                    c.assign(Place::local(t_ij), Rvalue::Use(local_op(acc)));
                },
                |c| {
                    let is_diag = c.bin(Ty::Bool, BinOp::Eq, local_op(j), local_op(i));
                    c.if_then(is_diag, |c| {
                        // Emit `T - I` (residual identity split: `T @ X = X + (T - I) @ X`) so the
                        // dominant identity term stays exact FP32 in the matmul epilogue rather than
                        // rounding through F16 fragments. Under `TriMask::Strict`, `a_ii == 0.0` so
                        // `t_out[i, i] == 0.0`; under an erroneous inclusive mask, `-a_ii != 0.0`.
                        let diag = c.let_(Ty::F32, Rvalue::UnaryOp(UnOp::Neg, local_op(a_ij)));
                        c.assign(Place::local(t_ij), Rvalue::Use(local_op(diag)));
                    });
                },
            );

            let t_row = uc(c, BinOp::Mul, i, T_STRIDE);
            let t_slot = ubin(c, BinOp::Add, t_row, j);
            lds_write(c, T_LDS, t_slot, local_op(t_ij));
            c.assign(elem(t_out, cell_idx), Rvalue::Use(local_op(t_ij)));
        });
    });
    let mut body = c.finish(name);
    body.workgroup_size = [DELTA_CHUNK_SIZE as u32, 1, 1];
    body.workgroup_locals = vec![
        f32_array(DELTA_CHUNK_SIZE * T_STRIDE),
        f32_array(DELTA_CHUNK_SIZE),
        f32_array(2 * DELTA_CHUNK_SIZE),
        f32_array(DELTA_CHUNK_SIZE),
    ];
    body
}

fn build_mask_scores(name: &str, spec: &DeltaChunkSpec, mask: TriMask, x_groups: usize) -> Body {
    let batches = spec.batches();
    let scale = 1.0 / (spec.dim as f32).sqrt();
    let mut c = Cfg::new(f32_params(2, false));
    let (qk_in, cumlog_in, masked_out) = (param(0), param(1), param(2));
    let (b, j) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(b), cu(batches));
    c.if_then(in_range, |c| {
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let b_cc = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE * DELTA_CHUNK_SIZE);
        let g_idx = ubin(c, BinOp::Add, b_c, j);
        let g_j = c.let_(Ty::F32, Rvalue::Use(copy(elem(cumlog_in, g_idx))));
        lds_write(c, 0, j, local_op(g_j));
        c.barrier();

        count(c, cu(0), DELTA_CHUNK_SIZE, 1, |c, i| {
            let row_off = uc(c, BinOp::Mul, i, DELTA_CHUNK_SIZE);
            let cell_base = ubin(c, BinOp::Add, b_cc, row_off);
            let cell_idx = ubin(c, BinOp::Add, cell_base, j);
            let active = mask_active(c, mask, j, i);
            let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(active, |c| {
                let g_i = lds_read(c, 0, i);
                let diff = fbin(c, BinOp::Sub, g_i, g_j);
                let decay = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(diff)));
                let qk_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(qk_in, cell_idx))));
                let scaled = c.bin(Ty::F32, BinOp::Mul, local_op(qk_val), f32c(scale));
                let prod = fbin(c, BinOp::Mul, scaled, decay);
                c.assign(Place::local(val), Rvalue::Use(local_op(prod)));
            });
            c.assign(elem(masked_out, cell_idx), Rvalue::Use(local_op(val)));
        });
    });
    let mut body = c.finish(name);
    body.workgroup_size = [DELTA_CHUNK_SIZE as u32, 1, 1];
    body.workgroup_locals = vec![f32_array(DELTA_CHUNK_SIZE)];
    body
}

fn build_scale_beta_v(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (n_chunks, len, dim) = (spec.n_chunks(), spec.len, spec.dim);
    let lp = n_chunks * DELTA_CHUNK_SIZE;
    let total = spec.batches() * DELTA_CHUNK_SIZE * dim;
    let mut c = Cfg::new(f32_params(2, false));
    let (v_in, beta_in, out) = (param(0), param(1), param(2));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let d = uc(c, BinOp::Rem, idx, dim);
        let row = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row, lp);
        let t = uc(c, BinOp::Rem, row, lp);
        let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let pos = ubin(c, BinOp::Add, h_base, t);
            let beta_t = c.let_(Ty::F32, Rvalue::Use(copy(elem(beta_in, pos))));
            let pos_d = uc(c, BinOp::Mul, pos, dim);
            let v_idx = ubin(c, BinOp::Add, pos_d, d);
            let v_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(v_in, v_idx))));
            let prod = fbin(c, BinOp::Mul, beta_t, v_val);
            c.assign(Place::local(val), Rvalue::Use(local_op(prod)));
        });
        c.assign(elem(out, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_scale_beta_ak(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (n_chunks, len, dim) = (spec.n_chunks(), spec.len, spec.dim);
    let lp = n_chunks * DELTA_CHUNK_SIZE;
    let total = spec.batches() * DELTA_CHUNK_SIZE * dim;
    let mut c = Cfg::new(f32_params(3, false));
    let (k_in, cumlog_in, beta_in, out) = (param(0), param(1), param(2), param(3));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let d = uc(c, BinOp::Rem, idx, dim);
        let row = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row, lp);
        let t = uc(c, BinOp::Rem, row, lp);
        let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let pos = ubin(c, BinOp::Add, h_base, t);
            let beta_t = c.let_(Ty::F32, Rvalue::Use(copy(elem(beta_in, pos))));
            let g_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(cumlog_in, row))));
            let a_val = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_val)));
            let pos_d = uc(c, BinOp::Mul, pos, dim);
            let k_idx = ubin(c, BinOp::Add, pos_d, d);
            let k_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, k_idx))));
            let bk = fbin(c, BinOp::Mul, beta_t, k_val);
            let prod = fbin(c, BinOp::Mul, bk, a_val);
            c.assign(Place::local(val), Rvalue::Use(local_op(prod)));
        });
        c.assign(elem(out, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_scale_qa(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (n_chunks, len, dim) = (spec.n_chunks(), spec.len, spec.dim);
    let lp = n_chunks * DELTA_CHUNK_SIZE;
    let total = spec.batches() * DELTA_CHUNK_SIZE * dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut c = Cfg::new(f32_params(2, false));
    let (q_in, cumlog_in, out) = (param(0), param(1), param(2));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let d = uc(c, BinOp::Rem, idx, dim);
        let row = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row, lp);
        let t = uc(c, BinOp::Rem, row, lp);
        let valid = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_then(valid, |c| {
            let h_base = uc(c, BinOp::Mul, h, len);
            let pos = ubin(c, BinOp::Add, h_base, t);
            let g_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(cumlog_in, row))));
            let a_val = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_val)));
            let pos_d = uc(c, BinOp::Mul, pos, dim);
            let q_idx = ubin(c, BinOp::Add, pos_d, d);
            let q_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(q_in, q_idx))));
            let qs = c.bin(Ty::F32, BinOp::Mul, local_op(q_val), f32c(scale));
            let prod = fbin(c, BinOp::Mul, qs, a_val);
            c.assign(Place::local(val), Rvalue::Use(local_op(prod)));
        });
        c.assign(elem(out, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_gather_carry_pair(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (heads, n_chunks, dim) = (spec.heads, spec.n_chunks(), spec.dim);
    let pair_rows = 2 * DELTA_CHUNK_SIZE;
    let total = heads * pair_rows * dim;
    let mut c = Cfg::new(f32_params(2, true));
    let (kcd_in, qa_in, meta, pair_out) = (param(0), param(1), param(2), param(3));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let r = read_meta_u32(c, meta, 0);
        let d = uc(c, BinOp::Rem, idx, dim);
        let row_all = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row_all, pair_rows);
        let pr = uc(c, BinOp::Rem, row_all, pair_rows);
        let h_nc = uc(c, BinOp::Mul, h, n_chunks);
        let b = ubin(c, BinOp::Add, h_nc, r);
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let is_kcd = c.bin(Ty::Bool, BinOp::Lt, local_op(pr), cu(DELTA_CHUNK_SIZE));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_else(
            is_kcd,
            |c| {
                let src_row = ubin(c, BinOp::Add, b_c, pr);
                let src_base = uc(c, BinOp::Mul, src_row, dim);
                let src_idx = ubin(c, BinOp::Add, src_base, d);
                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(kcd_in, src_idx))));
                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
            },
            |c| {
                let i = uc(c, BinOp::Sub, pr, DELTA_CHUNK_SIZE);
                let src_row = ubin(c, BinOp::Add, b_c, i);
                let src_base = uc(c, BinOp::Mul, src_row, dim);
                let src_idx = ubin(c, BinOp::Add, src_base, d);
                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(qa_in, src_idx))));
                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
            },
        );
        c.assign(elem(pair_out, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_sub_vnew(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (heads, n_chunks, dim) = (spec.heads, spec.n_chunks(), spec.dim);
    let total = heads * DELTA_CHUNK_SIZE * dim;
    let mut c = Cfg::new(f32_params(2, true));
    let (vp_in, pair_out_in, meta, vnew_all) = (param(0), param(1), param(2), param(3));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let r = read_meta_u32(c, meta, 0);
        let d = uc(c, BinOp::Rem, idx, dim);
        let row_all = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row_all, DELTA_CHUNK_SIZE);
        let i = uc(c, BinOp::Rem, row_all, DELTA_CHUNK_SIZE);

        let h_nc = uc(c, BinOp::Mul, h, n_chunks);
        let b = ubin(c, BinOp::Add, h_nc, r);
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let full_row = ubin(c, BinOp::Add, b_c, i);
        let full_base = uc(c, BinOp::Mul, full_row, dim);
        let full_idx = ubin(c, BinOp::Add, full_base, d);

        let pair_head = uc(c, BinOp::Mul, h, 2 * DELTA_CHUNK_SIZE);
        let pair_row = ubin(c, BinOp::Add, pair_head, i);
        let pair_base = uc(c, BinOp::Mul, pair_row, dim);
        let pair_idx = ubin(c, BinOp::Add, pair_base, d);

        let vp = c.let_(Ty::F32, Rvalue::Use(copy(elem(vp_in, full_idx))));
        let kcd_s = c.let_(Ty::F32, Rvalue::Use(copy(elem(pair_out_in, pair_idx))));
        let diff = fbin(c, BinOp::Sub, vp, kcd_s);
        c.assign(elem(vnew_all, full_idx), Rvalue::Use(local_op(diff)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_copy_inter(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (heads, n_chunks, dim) = (spec.heads, spec.n_chunks(), spec.dim);
    let total = heads * DELTA_CHUNK_SIZE * dim;
    let mut c = Cfg::new(f32_params(1, true));
    let (pair_out_in, meta, inter_all) = (param(0), param(1), param(2));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let r = read_meta_u32(c, meta, 0);
        let d = uc(c, BinOp::Rem, idx, dim);
        let row_all = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row_all, DELTA_CHUNK_SIZE);
        let i = uc(c, BinOp::Rem, row_all, DELTA_CHUNK_SIZE);

        let h_nc = uc(c, BinOp::Mul, h, n_chunks);
        let b = ubin(c, BinOp::Add, h_nc, r);
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
        let full_row = ubin(c, BinOp::Add, b_c, i);
        let full_base = uc(c, BinOp::Mul, full_row, dim);
        let full_idx = ubin(c, BinOp::Add, full_base, d);

        let pair_head = uc(c, BinOp::Mul, h, 2 * DELTA_CHUNK_SIZE);
        let inter_row = uc(c, BinOp::Add, i, DELTA_CHUNK_SIZE);
        let pair_row = ubin(c, BinOp::Add, pair_head, inter_row);
        let pair_base = uc(c, BinOp::Mul, pair_row, dim);
        let pair_idx = ubin(c, BinOp::Add, pair_base, d);

        let val = c.let_(Ty::F32, Rvalue::Use(copy(elem(pair_out_in, pair_idx))));
        c.assign(elem(inter_all, full_idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}

fn build_state_update(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    const K_TILE: u8 = 0;
    const V_TILE: u8 = 1;
    const G_LDS: u8 = 2;

    let (n_chunks, len, dim) = (spec.n_chunks(), spec.len, spec.dim);
    let tiles = dim.div_ceil(STATE_TILE);
    let tiles_per_head = tiles * tiles;
    let total_groups = spec.heads * tiles_per_head;

    let mut c = Cfg::new(f32_params(4, true));
    let (s_cur, k_in, cumlog_in, vnew_all, meta, s_next) =
        (param(0), param(1), param(2), param(3), param(4), param(5));
    let (gi, lane) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(gi), cu(total_groups));
    c.if_then(in_range, |c| {
        let r = read_meta_u32(c, meta, 0);
        let h = uc(c, BinOp::Div, gi, tiles_per_head);
        let rem = uc(c, BinOp::Rem, gi, tiles_per_head);
        let tr = uc(c, BinOp::Div, rem, tiles);
        let tc = uc(c, BinOp::Rem, rem, tiles);
        let lr = uc(c, BinOp::Div, lane, STATE_TILE);
        let lc = uc(c, BinOp::Rem, lane, STATE_TILE);

        let h_nc = uc(c, BinOp::Mul, h, n_chunks);
        let b = ubin(c, BinOp::Add, h_nc, r);
        let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);

        let load_g = c.bin(Ty::Bool, BinOp::Lt, local_op(lane), cu(DELTA_CHUNK_SIZE));
        c.if_then(load_g, |c| {
            let g_idx = ubin(c, BinOp::Add, b_c, lane);
            let g_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(cumlog_in, g_idx))));
            lds_write(c, G_LDS, lane, local_op(g_val));
        });
        c.barrier();

        let last_slot = c.usize_const(DELTA_CHUNK_SIZE - 1);
        let g_last = lds_read(c, G_LDS, last_slot);
        let tr_base = uc(c, BinOp::Mul, tr, STATE_TILE);
        let tc_base = uc(c, BinOp::Mul, tc, STATE_TILE);
        let k_col = ubin(c, BinOp::Add, tr_base, lc);
        let v_col = ubin(c, BinOp::Add, tc_base, lc);
        let k_col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(k_col), cu(dim));
        let v_col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(v_col), cu(dim));
        let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);
        let h_len = uc(c, BinOp::Mul, h, len);

        // Cooperatively load `K_TILE[64, 16]` (decayed by `exp(g_last - G_i)`) and `V_TILE[64, 16]`.
        count(c, cu(0), DELTA_CHUNK_SIZE / STATE_TILE, 1, |c, p| {
            let p_rows = uc(c, BinOp::Mul, p, STATE_TILE);
            let i = ubin(c, BinOp::Add, p_rows, lr);
            let t = ubin(c, BinOp::Add, r_base, i);
            let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
            let k_ok = c.both(t_ok, k_col_ok);

            let k_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(k_ok, |c| {
                let g_i = lds_read(c, G_LDS, i);
                let g_diff = fbin(c, BinOp::Sub, g_last, g_i);
                let dec = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_diff)));
                let pos = ubin(c, BinOp::Add, h_len, t);
                let pos_d = uc(c, BinOp::Mul, pos, dim);
                let k_idx = ubin(c, BinOp::Add, pos_d, k_col);
                let raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, k_idx))));
                let scaled = fbin(c, BinOp::Mul, raw, dec);
                c.assign(Place::local(k_val), Rvalue::Use(local_op(scaled)));
            });

            let v_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
            c.if_then(v_col_ok, |c| {
                let row = ubin(c, BinOp::Add, b_c, i);
                let row_d = uc(c, BinOp::Mul, row, dim);
                let v_idx = ubin(c, BinOp::Add, row_d, v_col);
                let raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(vnew_all, v_idx))));
                c.assign(Place::local(v_val), Rvalue::Use(local_op(raw)));
            });

            let tile_row = uc(c, BinOp::Mul, i, STATE_TILE_STRIDE);
            let tile_slot = ubin(c, BinOp::Add, tile_row, lc);
            lds_write(c, K_TILE, tile_slot, local_op(k_val));
            lds_write(c, V_TILE, tile_slot, local_op(v_val));
        });
        c.barrier();

        let dr = ubin(c, BinOp::Add, tr_base, lr);
        let dc = ubin(c, BinOp::Add, tc_base, lc);
        let dr_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dr), cu(dim));
        let dc_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dc), cu(dim));
        let out_ok = c.both(dr_ok, dc_ok);
        c.if_then(out_ok, |c| {
            let s_head = uc(c, BinOp::Mul, h, dim * dim);
            let s_row = uc(c, BinOp::Mul, dr, dim);
            let s_base = ubin(c, BinOp::Add, s_head, s_row);
            let s_idx = ubin(c, BinOp::Add, s_base, dc);
            let prev_s = c.let_(Ty::F32, Rvalue::Use(copy(elem(s_cur, s_idx))));
            let g_last_exp = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_last)));
            let decayed = fbin(c, BinOp::Mul, prev_s, g_last_exp);
            let acc = c.var(Ty::F32, Rvalue::Use(local_op(decayed)));
            count(c, cu(0), DELTA_CHUNK_SIZE, 1, |c, i| {
                let row_off = uc(c, BinOp::Mul, i, STATE_TILE_STRIDE);
                let ks = ubin(c, BinOp::Add, row_off, lr);
                let vs = ubin(c, BinOp::Add, row_off, lc);
                let kv = lds_read(c, K_TILE, ks);
                let vv = lds_read(c, V_TILE, vs);
                let prod = fbin(c, BinOp::Mul, kv, vv);
                let next = fbin(c, BinOp::Add, acc, prod);
                c.assign(Place::local(acc), Rvalue::Use(local_op(next)));
            });
            c.assign(elem(s_next, s_idx), Rvalue::Use(local_op(acc)));
        });
    });

    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body.workgroup_locals = vec![
        f32_array(DELTA_CHUNK_SIZE * STATE_TILE_STRIDE),
        f32_array(DELTA_CHUNK_SIZE * STATE_TILE_STRIDE),
        f32_array(DELTA_CHUNK_SIZE),
    ];
    body
}

fn build_pack_output(name: &str, spec: &DeltaChunkSpec, x_groups: usize) -> Body {
    let (heads, n_chunks, len, dim) = (spec.heads, spec.n_chunks(), spec.len, spec.dim);
    let lp = n_chunks * DELTA_CHUNK_SIZE;
    let head_rows = len + dim;
    let total = heads * head_rows * dim;
    let mut c = Cfg::new(f32_params(2, false));
    let (o_padded, s_final, out) = (param(0), param(1), param(2));
    let idx = flat_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(idx), cu(total));
    c.if_then(in_range, |c| {
        let d = uc(c, BinOp::Rem, idx, dim);
        let row_all = uc(c, BinOp::Div, idx, dim);
        let h = uc(c, BinOp::Div, row_all, head_rows);
        let row = uc(c, BinOp::Rem, row_all, head_rows);
        let is_y = c.bin(Ty::Bool, BinOp::Lt, local_op(row), cu(len));
        let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
        c.if_else(
            is_y,
            |c| {
                let h_lp = uc(c, BinOp::Mul, h, lp);
                let o_row = ubin(c, BinOp::Add, h_lp, row);
                let o_base = uc(c, BinOp::Mul, o_row, dim);
                let o_idx = ubin(c, BinOp::Add, o_base, d);
                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(o_padded, o_idx))));
                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
            },
            |c| {
                let sr = uc(c, BinOp::Sub, row, len);
                let s_head = uc(c, BinOp::Mul, h, dim * dim);
                let s_row = uc(c, BinOp::Mul, sr, dim);
                let s_base = ubin(c, BinOp::Add, s_head, s_row);
                let s_idx = ubin(c, BinOp::Add, s_base, d);
                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(s_final, s_idx))));
                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
            },
        );
        c.assign(elem(out, idx), Rvalue::Use(local_op(val)));
    });
    let mut body = c.finish(name);
    body.workgroup_size = [FLAT_LANES as u32, 1, 1];
    body
}
