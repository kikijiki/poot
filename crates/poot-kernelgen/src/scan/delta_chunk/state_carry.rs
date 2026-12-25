//! Stage 2 (`StateCarry`) of the chunkwise `C = 64` UT/WY matrix-fragment delta-rule scan.
//!
//! Persistent single-launch inter-chunk state carry over all `r = 0..n_chunks`, holding
//! `S [rows_cov, bv]` in `F32` matrix-fragment registers across all chunks while computing
//! `v_new = v_pseudo - k_cumdecay @ S`, `inter = ((Q / sqrt(D)) * exp(G)) @ S`, and 22-bit
//! FP16-residual-split `S <- S * exp(g_last) + k_gdiff^T @ v_new` on hardware matrix units.

use poot_graph_ir::FragmentDtype;
use poot_kernel_ir::{
    BinOp, Body, FragmentMajor, FragmentRole, FragmentTy, Local, MathOp, Place, Rvalue, Statement,
    Ty, Unrolling, WmmaDtype, WmmaMat, WmmaShape,
};
use poot_target::{FragmentLayout, LaneMap, RoundingConversions};

use super::{
    CHUNK_LANES, DELTA_CHUNK_SIZE, DeltaChunkSpec, FRAG_EDGE, FRAG_PAD, STRIDE_32, STRIDE_64,
    WAVES_M, WAVES_N, extract_elements, f32_params, half_array, param, qk_head_index, stage_narrow,
    workgroup_index,
};
use crate::attention::{count, f32_array, f32c, fbin, lds_read, lds_write, local_op, ubin, uc};
use crate::data_movement::Cfg;
use crate::emit::{bin as emit_bin, copy as emit_copy, cu};
use crate::helpers::{copy, elem};
use crate::microtile::{FragmentTile, MicroTile, ScratchLds, Staged};

fn lds_read_f16_as_f32(c: &mut Cfg, dtype: FragmentDtype, array: u8, idx: Local) -> Local {
    let elem_ty = crate::precision::fragment_ty(dtype);
    let raw = c.emit(|e| e.read_lds(elem_ty, array, local_op(idx)));
    c.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: local_op(raw),
        },
    )
}

/// Persistent `F32` matrix-fragment accumulator for `S [rows_cov, bv]` in [`build_state_carry`],
/// supporting non-consuming reads, in-place decay scaling, and `X`-major matrix-fragment steps
/// across both `Declared` (`Rdna3`, `NvptxM16N8K16`) and `Opaque` fragment layouts.
struct StateAcc {
    dtype: FragmentDtype,
    wmma_dtype: WmmaDtype,
    layout: FragmentLayout,
    s_rows: usize,
    s_cols: usize,
    frags: Vec<Local>,
    wave: Local,
    row_origin: Local,
    col_origin: Local,
    half_or_group: Local,
    col_or_tid: Local,
    spill_array: Option<u8>,
}

impl StateAcc {
    fn new(
        c: &mut Cfg,
        dtype: FragmentDtype,
        layout: FragmentLayout,
        lane: Local,
        s_rows: usize,
        s_cols: usize,
        spill_array: Option<u8>,
    ) -> Self {
        let wmma_dtype = match dtype {
            FragmentDtype::Bf16 => WmmaDtype::Bf16,
            FragmentDtype::F16 => WmmaDtype::F16,
        };
        let shape = WmmaShape::M16N16K16;
        let frags: Vec<Local> = (0..s_rows * s_cols)
            .map(|_| {
                c.emit(|e| {
                    e.fresh(
                        Ty::Fragment(FragmentTy::accumulator(wmma_dtype, shape)),
                        false,
                    )
                })
            })
            .collect();
        let subgroup = layout.subgroup_lanes() as usize;
        let wave = uc(c, BinOp::Div, lane, subgroup);
        let in_wave = uc(c, BinOp::Rem, lane, subgroup);
        let wave_row = uc(c, BinOp::Div, wave, WAVES_N);
        let wave_col = uc(c, BinOp::Rem, wave, WAVES_N);
        let row_origin = uc(c, BinOp::Mul, wave_row, s_rows * FRAG_EDGE);
        let col_origin = uc(c, BinOp::Mul, wave_col, s_cols * FRAG_EDGE);
        let (half_or_group, col_or_tid) = match layout {
            FragmentLayout::Declared(LaneMap::NvptxM16N8K16) => {
                (uc(c, BinOp::Div, in_wave, 4), uc(c, BinOp::Rem, in_wave, 4))
            }
            FragmentLayout::Declared(LaneMap::CdnaMfma) => {
                let group = uc(c, BinOp::Div, in_wave, 16);
                (uc(c, BinOp::Mul, group, 4), uc(c, BinOp::Rem, in_wave, 16))
            }
            FragmentLayout::Declared(LaneMap::Rdna3) | FragmentLayout::Opaque => (
                uc(c, BinOp::Div, in_wave, 16),
                uc(c, BinOp::Rem, in_wave, 16),
            ),
        };
        Self {
            dtype,
            wmma_dtype,
            layout,
            s_rows,
            s_cols,
            frags,
            wave,
            row_origin,
            col_origin,
            half_or_group,
            col_or_tid,
            spill_array,
        }
    }

    fn scratch_base(&self, c: &mut Cfg, fj: usize) -> Local {
        let within = fj * FRAG_EDGE * FRAG_EDGE;
        let by_wave = uc(
            c,
            BinOp::Mul,
            self.wave,
            self.s_cols * FRAG_EDGE * FRAG_EDGE,
        );
        uc(c, BinOp::Add, by_wave, within)
    }

    fn load_initial(&self, c: &mut Cfg, s_in: Local, s_head_base: Local, j0: Local, dim: usize) {
        let shape = WmmaShape::M16N16K16;
        for &frag in &self.frags {
            c.emit(|e| {
                e.push(Statement::WmmaZero {
                    dtype: self.wmma_dtype,
                    shape,
                    dst: frag,
                });
            });
        }
        match self.layout {
            FragmentLayout::Declared(LaneMap::NvptxM16N8K16) => {
                let tid2 = uc(c, BinOp::Mul, self.col_or_tid, 2);
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, tid2);
                for fi in 0..self.s_rows {
                    for r_idx in 0..2usize {
                        let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + r_idx * 8);
                        let dr_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dr), cu(dim));
                        for fj in 0..self.s_cols {
                            let frag = self.frags[fi * self.s_cols + fj];
                            for c_idx in 0..4usize {
                                let ev = ((c_idx / 2) * 4 + r_idx * 2 + (c_idx % 2)) as u8;
                                let dc = uc(
                                    c,
                                    BinOp::Add,
                                    c_base,
                                    fj * FRAG_EDGE + (c_idx / 2) * 8 + (c_idx % 2),
                                );
                                let col = ubin(c, BinOp::Add, j0, dc);
                                let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
                                let ok = c.both(dr_ok, col_ok);
                                let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                                c.if_then(ok, |c| {
                                    let r_off = uc(c, BinOp::Mul, dr, dim);
                                    let base = ubin(c, BinOp::Add, s_head_base, r_off);
                                    let idx = ubin(c, BinOp::Add, base, col);
                                    let loaded =
                                        c.let_(Ty::F32, Rvalue::Use(copy(elem(s_in, idx))));
                                    c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
                                });
                                c.emit(|e| {
                                    e.push(Statement::WmmaElemWrite {
                                        dst: frag,
                                        idx: ev,
                                        value: emit_copy(val),
                                    });
                                });
                            }
                        }
                    }
                }
            }
            FragmentLayout::Declared(LaneMap::Rdna3 | LaneMap::CdnaMfma) => {
                let elems = self.layout.accumulator_elements() as usize;
                let row_step = if self.layout == FragmentLayout::Declared(LaneMap::CdnaMfma) {
                    1
                } else {
                    2
                };
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, self.col_or_tid);
                for fi in 0..self.s_rows {
                    for ev in 0..elems {
                        let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + row_step * ev);
                        let dr_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dr), cu(dim));
                        for fj in 0..self.s_cols {
                            let frag = self.frags[fi * self.s_cols + fj];
                            let dc = uc(c, BinOp::Add, c_base, fj * FRAG_EDGE);
                            let col = ubin(c, BinOp::Add, j0, dc);
                            let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
                            let ok = c.both(dr_ok, col_ok);
                            let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                            c.if_then(ok, |c| {
                                let r_off = uc(c, BinOp::Mul, dr, dim);
                                let base = ubin(c, BinOp::Add, s_head_base, r_off);
                                let idx = ubin(c, BinOp::Add, base, col);
                                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(s_in, idx))));
                                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
                            });
                            c.emit(|e| {
                                e.push(Statement::WmmaElemWrite {
                                    dst: frag,
                                    idx: ev as u8,
                                    value: emit_copy(val),
                                });
                            });
                        }
                    }
                }
            }
            FragmentLayout::Opaque => {
                let spill = self.spill_array.expect("Opaque StateAcc has spill_array");
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, self.col_or_tid);
                for fi in 0..self.s_rows {
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let dc = uc(c, BinOp::Add, c_base, fj * FRAG_EDGE);
                        let col = ubin(c, BinOp::Add, j0, dc);
                        let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
                        for ev in 0..8usize {
                            let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + 2 * ev);
                            let dr_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dr), cu(dim));
                            let ok = c.both(dr_ok, col_ok);
                            let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                            c.if_then(ok, |c| {
                                let r_off = uc(c, BinOp::Mul, dr, dim);
                                let gbase = ubin(c, BinOp::Add, s_head_base, r_off);
                                let idx = ubin(c, BinOp::Add, gbase, col);
                                let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(s_in, idx))));
                                c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
                            });
                            let s_row = uc(c, BinOp::Add, self.half_or_group, 2 * ev);
                            let s_off = uc(c, BinOp::Mul, s_row, FRAG_EDGE);
                            let s_col = ubin(c, BinOp::Add, s_off, self.col_or_tid);
                            let s_idx = ubin(c, BinOp::Add, base, s_col);
                            lds_write(c, spill, s_idx, local_op(val));
                        }
                    }
                    c.barrier();
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let frag = self.frags[fi * self.s_cols + fj];
                        c.emit(|e| {
                            e.push(Statement::WmmaLoadLds {
                                role: FragmentRole::Accumulator,
                                dtype: self.wmma_dtype,
                                shape,
                                array: spill,
                                base: emit_copy(base),
                                major: FragmentMajor::Row,
                                stride: FRAG_EDGE as u32,
                                dst: frag,
                            });
                        });
                    }
                    c.barrier();
                }
            }
        }
    }

    fn read_elements(&self, c: &mut Cfg) -> Vec<(Local, Local, Local)> {
        let shape = WmmaShape::M16N16K16;
        let mut out = Vec::with_capacity(self.s_rows * self.s_cols * 8);
        match self.layout {
            FragmentLayout::Declared(LaneMap::NvptxM16N8K16) => {
                let tid2 = uc(c, BinOp::Mul, self.col_or_tid, 2);
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, tid2);
                for fi in 0..self.s_rows {
                    for r_idx in 0..2usize {
                        let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + r_idx * 8);
                        for fj in 0..self.s_cols {
                            let frag = self.frags[fi * self.s_cols + fj];
                            for c_idx in 0..4usize {
                                let ev = ((c_idx / 2) * 4 + r_idx * 2 + (c_idx % 2)) as u8;
                                let dc = uc(
                                    c,
                                    BinOp::Add,
                                    c_base,
                                    fj * FRAG_EDGE + (c_idx / 2) * 8 + (c_idx % 2),
                                );
                                let val = c.emit(|e| {
                                    let dst = e.fresh(Ty::F32, false);
                                    e.push(Statement::WmmaElemRead {
                                        src: frag,
                                        idx: ev,
                                        dst,
                                    });
                                    dst
                                });
                                out.push((dr, dc, val));
                            }
                        }
                    }
                }
            }
            FragmentLayout::Declared(LaneMap::Rdna3 | LaneMap::CdnaMfma) => {
                let elems = self.layout.accumulator_elements() as usize;
                let row_step = if self.layout == FragmentLayout::Declared(LaneMap::CdnaMfma) {
                    1
                } else {
                    2
                };
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, self.col_or_tid);
                for fi in 0..self.s_rows {
                    for ev in 0..elems {
                        let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + row_step * ev);
                        for fj in 0..self.s_cols {
                            let frag = self.frags[fi * self.s_cols + fj];
                            let dc = uc(c, BinOp::Add, c_base, fj * FRAG_EDGE);
                            let val = c.emit(|e| {
                                let dst = e.fresh(Ty::F32, false);
                                e.push(Statement::WmmaElemRead {
                                    src: frag,
                                    idx: ev as u8,
                                    dst,
                                });
                                dst
                            });
                            out.push((dr, dc, val));
                        }
                    }
                }
            }
            FragmentLayout::Opaque => {
                let spill = self.spill_array.expect("Opaque StateAcc has spill_array");
                let r_base = ubin(c, BinOp::Add, self.row_origin, self.half_or_group);
                let c_base = ubin(c, BinOp::Add, self.col_origin, self.col_or_tid);
                for fi in 0..self.s_rows {
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let frag = self.frags[fi * self.s_cols + fj];
                        c.emit(|e| {
                            e.push(Statement::WmmaStoreLds {
                                dtype: self.wmma_dtype,
                                shape,
                                array: spill,
                                base: emit_copy(base),
                                major: FragmentMajor::Row,
                                stride: FRAG_EDGE as u32,
                                src: frag,
                            });
                        });
                    }
                    c.barrier();
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let dc = uc(c, BinOp::Add, c_base, fj * FRAG_EDGE);
                        for ev in 0..8usize {
                            let dr = uc(c, BinOp::Add, r_base, fi * FRAG_EDGE + 2 * ev);
                            let s_row = uc(c, BinOp::Add, self.half_or_group, 2 * ev);
                            let s_off = uc(c, BinOp::Mul, s_row, FRAG_EDGE);
                            let s_col = ubin(c, BinOp::Add, s_off, self.col_or_tid);
                            let s_idx = ubin(c, BinOp::Add, base, s_col);
                            let val = lds_read(c, spill, s_idx);
                            out.push((dr, dc, val));
                        }
                    }
                    c.barrier();
                }
            }
        }
        out
    }

    fn scale_all(&self, c: &mut Cfg, factor: Local) {
        let shape = WmmaShape::M16N16K16;
        match self.layout {
            FragmentLayout::Declared(_) => {
                let elems = self.layout.accumulator_elements() as u8;
                for &frag in &self.frags {
                    for ev in 0..elems {
                        c.emit(|e| {
                            let cur = e.fresh(Ty::F32, false);
                            e.push(Statement::WmmaElemRead {
                                src: frag,
                                idx: ev,
                                dst: cur,
                            });
                            let scaled =
                                emit_bin(e, Ty::F32, BinOp::Mul, emit_copy(cur), emit_copy(factor));
                            e.push(Statement::WmmaElemWrite {
                                dst: frag,
                                idx: ev,
                                value: emit_copy(scaled),
                            });
                        });
                    }
                }
            }
            FragmentLayout::Opaque => {
                let spill = self.spill_array.expect("Opaque StateAcc has spill_array");
                for fi in 0..self.s_rows {
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let frag = self.frags[fi * self.s_cols + fj];
                        c.emit(|e| {
                            e.push(Statement::WmmaStoreLds {
                                dtype: self.wmma_dtype,
                                shape,
                                array: spill,
                                base: emit_copy(base),
                                major: FragmentMajor::Row,
                                stride: FRAG_EDGE as u32,
                                src: frag,
                            });
                        });
                    }
                    c.barrier();
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        for ev in 0..8usize {
                            let s_row = uc(c, BinOp::Add, self.half_or_group, 2 * ev);
                            let s_off = uc(c, BinOp::Mul, s_row, FRAG_EDGE);
                            let s_col = ubin(c, BinOp::Add, s_off, self.col_or_tid);
                            let s_idx = ubin(c, BinOp::Add, base, s_col);
                            let cur = lds_read(c, spill, s_idx);
                            let scaled = fbin(c, BinOp::Mul, cur, factor);
                            lds_write(c, spill, s_idx, local_op(scaled));
                        }
                    }
                    c.barrier();
                    for fj in 0..self.s_cols {
                        let base = self.scratch_base(c, fj);
                        let frag = self.frags[fi * self.s_cols + fj];
                        c.emit(|e| {
                            e.push(Statement::WmmaLoadLds {
                                role: FragmentRole::Accumulator,
                                dtype: self.wmma_dtype,
                                shape,
                                array: spill,
                                base: emit_copy(base),
                                major: FragmentMajor::Row,
                                stride: FRAG_EDGE as u32,
                                dst: frag,
                            });
                        });
                    }
                    c.barrier();
                }
            }
        }
    }

    fn step_x_major(
        &self,
        c: &mut Cfg,
        (a_array, a_stride, ka): (u8, usize, usize),
        (b_array, b_stride, kb): (u8, usize, usize),
    ) {
        let _ = self.dtype;
        let shape = WmmaShape::M16N16K16;
        let dtype = self.wmma_dtype;
        c.emit(|e| {
            let a_frags: Vec<Local> = (0..self.s_rows)
                .map(|fi| {
                    let x = emit_bin(
                        e,
                        Ty::Usize,
                        BinOp::Add,
                        emit_copy(self.row_origin),
                        cu(fi * FRAG_EDGE),
                    );
                    let by_x = emit_bin(e, Ty::Usize, BinOp::Mul, emit_copy(x), cu(a_stride));
                    let base = emit_bin(e, Ty::Usize, BinOp::Add, emit_copy(by_x), cu(ka));
                    let frag = e.fresh(
                        Ty::Fragment(FragmentTy::matrix_major(
                            WmmaMat::A,
                            dtype,
                            shape,
                            FragmentMajor::Row,
                        )),
                        false,
                    );
                    e.push(Statement::WmmaLoadLds {
                        role: FragmentRole::Matrix(WmmaMat::A),
                        dtype,
                        shape,
                        array: a_array,
                        base: emit_copy(base),
                        major: FragmentMajor::Row,
                        stride: a_stride as u32,
                        dst: frag,
                    });
                    frag
                })
                .collect();
            let b_frags: Vec<Local> = (0..self.s_cols)
                .map(|fj| {
                    let x = emit_bin(
                        e,
                        Ty::Usize,
                        BinOp::Add,
                        emit_copy(self.col_origin),
                        cu(fj * FRAG_EDGE),
                    );
                    let by_x = emit_bin(e, Ty::Usize, BinOp::Mul, emit_copy(x), cu(b_stride));
                    let base = emit_bin(e, Ty::Usize, BinOp::Add, emit_copy(by_x), cu(kb));
                    let frag = e.fresh(
                        Ty::Fragment(FragmentTy::matrix_major(
                            WmmaMat::B,
                            dtype,
                            shape,
                            FragmentMajor::Col,
                        )),
                        false,
                    );
                    e.push(Statement::WmmaLoadLds {
                        role: FragmentRole::Matrix(WmmaMat::B),
                        dtype,
                        shape,
                        array: b_array,
                        base: emit_copy(base),
                        major: FragmentMajor::Col,
                        stride: b_stride as u32,
                        dst: frag,
                    });
                    frag
                })
                .collect();
            for (fi, &af) in a_frags.iter().enumerate() {
                for (fj, &bf) in b_frags.iter().enumerate() {
                    let cell = self.frags[fi * self.s_cols + fj];
                    e.push(Statement::WmmaMma {
                        dtype,
                        shape,
                        a: af,
                        b: bf,
                        c: cell,
                        dst: cell,
                    });
                }
            }
        });
    }
}

/// Build Stage 2 (`StateCarry`): persistent single-launch inter-chunk state carry across all
/// `r = 0..n_chunks`, holding `S [rows_cov, bv]` in `F32` matrix-fragment registers.
pub(super) fn build_state_carry(
    name: &str,
    spec: &DeltaChunkSpec,
    dtype: FragmentDtype,
    layout: FragmentLayout,
    bv: usize,
    x_groups: usize,
    conversions: RoundingConversions,
) -> Body {
    const S_LDS: u8 = 0;
    const A_LDS: u8 = 1;
    const VNEW_LDS: u8 = 2;
    const G_LDS: u8 = 3;
    const SPILL_LDS: u8 = 4;

    let (heads, n_chunks, batches, len, dim) = (
        spec.heads,
        spec.n_chunks(),
        spec.batches(),
        spec.len,
        spec.dim,
    );
    let seq_elems = batches * DELTA_CHUNK_SIZE * dim;
    let rows_cov = if dim <= 64 { 64 } else { 128 };
    let s_stride = rows_cov + FRAG_PAD;
    let k_rounds = rows_cov / 32;
    let s_rows = rows_cov / (WAVES_M * FRAG_EDGE);
    let s_cols = bv / (WAVES_N * FRAG_EDGE);
    let col_blocks = dim.div_ceil(bv);
    let total_groups = heads * col_blocks;
    let q_scale = 1.0 / (dim as f32).sqrt();

    let o_tile = FragmentTile {
        dtype,
        layout,
        rows: 1,
        cols: s_cols as u32,
    };
    let o_micro = MicroTile::Fragment(o_tile);
    let needs_spill = o_micro.needs_spill();
    let spill_lds = needs_spill.then_some(ScratchLds::f32(SPILL_LDS));

    let mut c = Cfg::new(f32_params(4));
    let (q_in, k_in, s_in, prep_in, carry_out) = (param(0), param(1), param(2), param(3), param(4));
    let (gi, lane) = workgroup_index(&mut c, x_groups);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(gi), cu(total_groups));
    c.if_then(in_range, |c| {
        let h = uc(c, BinOp::Div, gi, col_blocks);
        let qk_h = qk_head_index(c, h, heads, spec.qk_repeat);
        let cb = uc(c, BinOp::Rem, gi, col_blocks);
        let j0 = uc(c, BinOp::Mul, cb, bv);
        let h_nc = uc(c, BinOp::Mul, h, n_chunks);
        let qk_h_len = uc(c, BinOp::Mul, qk_h, len);
        let s_head_base = uc(c, BinOp::Mul, h, dim * dim);

        let o_geom = c.emit(|e| o_micro.geometry(e, lane, WAVES_M, WAVES_N));
        let state_acc = StateAcc::new(
            c,
            dtype,
            layout,
            lane,
            s_rows,
            s_cols,
            needs_spill.then_some(SPILL_LDS),
        );
        state_acc.load_initial(c, s_in, s_head_base, j0, dim);

        let is_lane64 = c.bin(Ty::Bool, BinOp::Lt, local_op(lane), cu(DELTA_CHUNK_SIZE));
        let k32_r0 = uc(c, BinOp::Div, lane, 32);
        let k32_c = uc(c, BinOp::Rem, lane, 32);

        let v_cols_per_step = bv;
        let v_rows_per_step = CHUNK_LANES / v_cols_per_step;
        let v_steps = 32 / v_rows_per_step;
        let v_r0 = uc(c, BinOp::Div, lane, v_cols_per_step);
        let v_c = uc(c, BinOp::Rem, lane, v_cols_per_step);

        let kd_rows_per_step = CHUNK_LANES / rows_cov;
        let kd_steps = 32 / kd_rows_per_step;
        let kd_i0 = uc(c, BinOp::Div, lane, rows_cov);
        let kd_d = uc(c, BinOp::Rem, lane, rows_cov);
        let kd_d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(kd_d), cu(dim));

        count(c, cu(0), n_chunks, 1, |c, r| {
            let b = ubin(c, BinOp::Add, h_nc, r);
            let b_c = uc(c, BinOp::Mul, b, DELTA_CHUNK_SIZE);
            let r_base = uc(c, BinOp::Mul, r, DELTA_CHUNK_SIZE);

            // 1. Stage `S` -> `S_LDS` (`[bv, rows_cov + 8]`, `X`-major for `WmmaMat::B`) and load `G`.
            c.if_then(is_lane64, |c| {
                let cum_base = uc(c, BinOp::Add, b_c, 2 * seq_elems);
                let cum_idx = ubin(c, BinOp::Add, cum_base, lane);
                let g_val = c.let_(Ty::F32, Rvalue::Use(copy(elem(prep_in, cum_idx))));
                lds_write(c, G_LDS, lane, local_op(g_val));
            });
            let s_elems = state_acc.read_elements(c);
            for (dr, dc, s_val) in s_elems {
                let narrow = stage_narrow(c, o_micro, dtype, conversions, s_val);
                let dc_row = uc(c, BinOp::Mul, dc, s_stride);
                let slot = ubin(c, BinOp::Add, dc_row, dr);
                lds_write(c, S_LDS, slot, local_op(narrow));
            }
            c.barrier();

            // 2. `kcd_s = k_cumdecay @ S` -> `v_new = v_pseudo - kcd_s` (global write + `VNEW_LDS`).
            let mut acc_kcd_s = c.emit(|e| o_micro.accumulator(e.parts().0));
            c.emit(|e| o_micro.zero(e, &mut acc_kcd_s));
            count(c, cu(0), k_rounds, 1, |c, kr| {
                let k0 = uc(c, BinOp::Mul, kr, 32);
                let d_col = ubin(c, BinOp::Add, k0, k32_c);
                let d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(d_col), cu(dim));
                for step in 0..8usize {
                    let row = uc(c, BinOp::Add, k32_r0, step * 8);
                    let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(d_ok, |c| {
                        let f_row = ubin(c, BinOp::Add, b_c, row);
                        let f_base = uc(c, BinOp::Mul, f_row, dim);
                        let f_col = ubin(c, BinOp::Add, f_base, d_col);
                        let idx = uc(c, BinOp::Add, f_col, seq_elems);
                        let loaded = c.let_(Ty::F32, Rvalue::Use(copy(elem(prep_in, idx))));
                        c.assign(Place::local(val), Rvalue::Use(local_op(loaded)));
                    });
                    let narrow = stage_narrow(c, o_micro, dtype, conversions, val);
                    let a_row = uc(c, BinOp::Mul, row, STRIDE_32);
                    let a_slot = ubin(c, BinOp::Add, a_row, k32_c);
                    lds_write(c, A_LDS, a_slot, local_op(narrow));
                }
                c.barrier();

                for dk in [0usize, FRAG_EDGE] {
                    let ka = c.usize_const(dk);
                    let kb = uc(c, BinOp::Add, k0, dk);
                    c.emit(|e| {
                        o_micro.step_at_pair(
                            e,
                            &o_geom,
                            &mut acc_kcd_s,
                            (Staged::x_major(A_LDS, STRIDE_32), ka),
                            (Staged::x_major(S_LDS, s_stride), kb),
                        );
                    });
                }
                c.barrier();
            });

            let kcds_cells = extract_elements(c, o_micro, &o_geom, acc_kcd_s, spill_lds);
            for (coord, kcds_val) in kcds_cells {
                let col = ubin(c, BinOp::Add, j0, coord.col);
                let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
                let t = ubin(c, BinOp::Add, r_base, coord.row);
                let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                let valid = c.both(t_ok, col_ok);
                let vn = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                c.if_then(valid, |c| {
                    let f_row = ubin(c, BinOp::Add, b_c, coord.row);
                    let f_base = uc(c, BinOp::Mul, f_row, dim);
                    let f_idx = ubin(c, BinOp::Add, f_base, col);
                    let vp = c.let_(Ty::F32, Rvalue::Use(copy(elem(prep_in, f_idx))));
                    let diff = fbin(c, BinOp::Sub, vp, kcds_val);
                    c.assign(Place::local(vn), Rvalue::Use(local_op(diff)));
                });
                c.if_then(col_ok, |c| {
                    let f_row = ubin(c, BinOp::Add, b_c, coord.row);
                    let f_base = uc(c, BinOp::Mul, f_row, dim);
                    let f_idx = ubin(c, BinOp::Add, f_base, col);
                    c.assign(elem(carry_out, f_idx), Rvalue::Use(local_op(vn)));
                });
                let vn_narrow = stage_narrow(c, o_micro, dtype, conversions, vn);
                let v_col = uc(c, BinOp::Mul, coord.col, STRIDE_64);
                let v_slot = ubin(c, BinOp::Add, v_col, coord.row);
                lds_write(c, VNEW_LDS, v_slot, local_op(vn_narrow));
            }

            // 3. `inter = ((Q / sqrt(D)) * exp(G)) @ S` -> global write.
            let mut acc_inter = c.emit(|e| o_micro.accumulator(e.parts().0));
            c.emit(|e| o_micro.zero(e, &mut acc_inter));
            count(c, cu(0), k_rounds, 1, |c, kr| {
                let k0 = uc(c, BinOp::Mul, kr, 32);
                let d_col = ubin(c, BinOp::Add, k0, k32_c);
                let d_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(d_col), cu(dim));
                for step in 0..8usize {
                    let row = uc(c, BinOp::Add, k32_r0, step * 8);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, d_ok);
                    let qa_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let g_t = lds_read(c, G_LDS, row);
                        let a_t = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_t)));
                        let pos = ubin(c, BinOp::Add, qk_h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, d_col);
                        let q_raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(q_in, idx))));
                        let qs = c.bin(Ty::F32, BinOp::Mul, local_op(q_raw), f32c(q_scale));
                        let prod = fbin(c, BinOp::Mul, qs, a_t);
                        c.assign(Place::local(qa_val), Rvalue::Use(local_op(prod)));
                    });
                    let narrow = stage_narrow(c, o_micro, dtype, conversions, qa_val);
                    let a_row = uc(c, BinOp::Mul, row, STRIDE_32);
                    let a_slot = ubin(c, BinOp::Add, a_row, k32_c);
                    lds_write(c, A_LDS, a_slot, local_op(narrow));
                }
                c.barrier();

                for dk in [0usize, FRAG_EDGE] {
                    let ka = c.usize_const(dk);
                    let kb = uc(c, BinOp::Add, k0, dk);
                    c.emit(|e| {
                        o_micro.step_at_pair(
                            e,
                            &o_geom,
                            &mut acc_inter,
                            (Staged::x_major(A_LDS, STRIDE_32), ka),
                            (Staged::x_major(S_LDS, s_stride), kb),
                        );
                    });
                }
                c.barrier();
            });

            let inter_cells = extract_elements(c, o_micro, &o_geom, acc_inter, spill_lds);
            for (coord, inter_val) in inter_cells {
                let col = ubin(c, BinOp::Add, j0, coord.col);
                let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
                let t = ubin(c, BinOp::Add, r_base, coord.row);
                let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                c.if_then(col_ok, |c| {
                    let val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(t_ok, |c| {
                        c.assign(Place::local(val), Rvalue::Use(local_op(inter_val)));
                    });
                    let f_row = ubin(c, BinOp::Add, b_c, coord.row);
                    let f_base = uc(c, BinOp::Mul, f_row, dim);
                    let f_col = ubin(c, BinOp::Add, f_base, col);
                    let f_idx = uc(c, BinOp::Add, f_col, seq_elems);
                    c.assign(elem(carry_out, f_idx), Rvalue::Use(local_op(val)));
                });
            }

            // 4. `S <- S * exp(G[63]) + k_gdiff^T @ v_new` via 22-bit FP16-residual-split WMMA.
            let last_slot = c.usize_const(DELTA_CHUNK_SIZE - 1);
            let g_last = lds_read(c, G_LDS, last_slot);
            let decay_last = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_last)));
            state_acc.scale_all(c, decay_last);
            c.barrier();

            for i_half in [0usize, 32] {
                // Stage `v_lo = narrow(v_new - f32(v_hi))` into `A_LDS [bv, 40]`.
                let vc_col = ubin(c, BinOp::Add, j0, v_c);
                let vc_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(vc_col), cu(dim));
                for step in 0..v_steps {
                    let i_loc = uc(c, BinOp::Add, v_r0, step * v_rows_per_step);
                    let row = uc(c, BinOp::Add, i_loc, i_half);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, vc_ok);
                    let vlo_f32 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let f_row = ubin(c, BinOp::Add, b_c, row);
                        let f_base = uc(c, BinOp::Mul, f_row, dim);
                        let f_idx = ubin(c, BinOp::Add, f_base, vc_col);
                        let vn_exact = c.let_(Ty::F32, Rvalue::Use(copy(elem(carry_out, f_idx))));
                        let vh_col = uc(c, BinOp::Mul, v_c, STRIDE_64);
                        let vh_slot = ubin(c, BinOp::Add, vh_col, row);
                        let v_hi = lds_read_f16_as_f32(c, dtype, VNEW_LDS, vh_slot);
                        let rem = fbin(c, BinOp::Sub, vn_exact, v_hi);
                        c.assign(Place::local(vlo_f32), Rvalue::Use(local_op(rem)));
                    });
                    let vlo_narrow = stage_narrow(c, o_micro, dtype, conversions, vlo_f32);
                    let a_col = uc(c, BinOp::Mul, v_c, STRIDE_32);
                    let a_slot = ubin(c, BinOp::Add, a_col, i_loc);
                    lds_write(c, A_LDS, a_slot, local_op(vlo_narrow));
                }

                // Stage `k_hi = narrow(k_gdiff)` into `S_LDS [rows_cov, 40]`.
                for step in 0..kd_steps {
                    let i_loc = uc(c, BinOp::Add, kd_i0, step * kd_rows_per_step);
                    let row = uc(c, BinOp::Add, i_loc, i_half);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, kd_d_ok);
                    let kg_val = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let g_i = lds_read(c, G_LDS, row);
                        let g_diff = fbin(c, BinOp::Sub, g_last, g_i);
                        let dec = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_diff)));
                        let pos = ubin(c, BinOp::Add, qk_h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, kd_d);
                        let k_raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, idx))));
                        let scaled = fbin(c, BinOp::Mul, k_raw, dec);
                        c.assign(Place::local(kg_val), Rvalue::Use(local_op(scaled)));
                    });
                    let khi_narrow = stage_narrow(c, o_micro, dtype, conversions, kg_val);
                    let s_row = uc(c, BinOp::Mul, kd_d, STRIDE_32);
                    let s_slot = ubin(c, BinOp::Add, s_row, i_loc);
                    lds_write(c, S_LDS, s_slot, local_op(khi_narrow));
                }
                c.barrier();

                for dk in [0usize, FRAG_EDGE] {
                    state_acc.step_x_major(
                        c,
                        (S_LDS, STRIDE_32, dk),
                        (VNEW_LDS, STRIDE_64, i_half + dk),
                    );
                    state_acc.step_x_major(c, (S_LDS, STRIDE_32, dk), (A_LDS, STRIDE_32, dk));
                }
                c.barrier();

                // Stage `k_lo = narrow(k_gdiff - f32(k_hi))` into `S_LDS [rows_cov, 40]`.
                for step in 0..kd_steps {
                    let i_loc = uc(c, BinOp::Add, kd_i0, step * kd_rows_per_step);
                    let row = uc(c, BinOp::Add, i_loc, i_half);
                    let t = ubin(c, BinOp::Add, r_base, row);
                    let t_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(t), cu(len));
                    let ok = c.both(t_ok, kd_d_ok);
                    let s_row = uc(c, BinOp::Mul, kd_d, STRIDE_32);
                    let s_slot = ubin(c, BinOp::Add, s_row, i_loc);
                    let klo_f32 = c.var(Ty::F32, Rvalue::Use(f32c(0.0)));
                    c.if_then(ok, |c| {
                        let g_i = lds_read(c, G_LDS, row);
                        let g_diff = fbin(c, BinOp::Sub, g_last, g_i);
                        let dec = c.let_(Ty::F32, Rvalue::MathUnary(MathOp::Exp, local_op(g_diff)));
                        let pos = ubin(c, BinOp::Add, qk_h_len, t);
                        let pos_d = uc(c, BinOp::Mul, pos, dim);
                        let idx = ubin(c, BinOp::Add, pos_d, kd_d);
                        let k_raw = c.let_(Ty::F32, Rvalue::Use(copy(elem(k_in, idx))));
                        let kg = fbin(c, BinOp::Mul, k_raw, dec);
                        let k_hi = lds_read_f16_as_f32(c, dtype, S_LDS, s_slot);
                        let rem = fbin(c, BinOp::Sub, kg, k_hi);
                        c.assign(Place::local(klo_f32), Rvalue::Use(local_op(rem)));
                    });
                    let klo_narrow = stage_narrow(c, o_micro, dtype, conversions, klo_f32);
                    lds_write(c, S_LDS, s_slot, local_op(klo_narrow));
                }
                c.barrier();

                for dk in [0usize, FRAG_EDGE] {
                    state_acc.step_x_major(
                        c,
                        (S_LDS, STRIDE_32, dk),
                        (VNEW_LDS, STRIDE_64, i_half + dk),
                    );
                }
                c.barrier();
            }
        });

        // Write `s_final [H, D, D]` into `carry_out[2 * seq_elems ..]`.
        let final_elems = state_acc.read_elements(c);
        for (dr, dc, s_val) in final_elems {
            let dr_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(dr), cu(dim));
            let col = ubin(c, BinOp::Add, j0, dc);
            let col_ok = c.bin(Ty::Bool, BinOp::Lt, local_op(col), cu(dim));
            let ok = c.both(dr_ok, col_ok);
            c.if_then(ok, |c| {
                let r_off = uc(c, BinOp::Mul, dr, dim);
                let base = ubin(c, BinOp::Add, s_head_base, r_off);
                let idx = ubin(c, BinOp::Add, base, col);
                let out_idx = uc(c, BinOp::Add, idx, 2 * seq_elems);
                c.assign(elem(carry_out, out_idx), Rvalue::Use(local_op(s_val)));
            });
        }
    });

    let s_halves = (bv * s_stride).max(rows_cov * STRIDE_32);
    let mut body = c.finish(name);
    body.workgroup_size = [CHUNK_LANES as u32, 1, 1];
    body.unrolling = Unrolling::Generator;
    body.workgroup_locals = vec![
        half_array(dtype, s_halves),
        half_array(dtype, DELTA_CHUNK_SIZE * STRIDE_32),
        half_array(dtype, bv * STRIDE_64),
        f32_array(DELTA_CHUNK_SIZE),
    ];
    if needs_spill {
        let spill_len = (WAVES_M * WAVES_N) * s_cols * FRAG_EDGE * FRAG_EDGE;
        body.workgroup_locals.push(f32_array(spill_len));
    }
    body
}
