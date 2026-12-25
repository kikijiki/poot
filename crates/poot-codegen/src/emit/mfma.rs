//! CDNA3 (`gfx942`, wave64) 16x16x16 MFMA fragment lowering (`AmdTensorCore::CdnaMfma`, `LaneMap::CdnaMfma`).
//!
//! Hardware register layout across a 64-lane wavefront (`lane = workitem.id.x & 63`, `group = lane / 16` in
//! `0..4`, `rc = lane % 16` in `0..16`):
//! - Matrix A (`16 x 16`, `M x K`): 4 two-byte values (`<2 x i32>` alloca, bitcast to `<4 x i16>` for `Bf16`
//!   or `<4 x half>` for `F16`) holding `A[row = rc, k = 4 * group + j]` for `j in 0..4`.
//! - Matrix B (`16 x 16`, `K x N`): 4 two-byte values (`<2 x i32>` alloca) holding
//!   `B[k = 4 * group + j, col = rc]` for `j in 0..4`.
//! - Accumulator C / D (`16 x 16`, `M x N`, F32): 4 `f32` registers (`<4 x float>` alloca) holding
//!   `D[row = 4 * group + ev, col = rc]` for `ev in 0..4`.

use std::fmt::Write as _;

use poot_kernel_ir::{FragmentMajor, Operand, Ty, WmmaDtype, WmmaMat};

use super::{
    EmitError, EmitRefusal, Emitter, Local, Place,
    wmma::{AmdTilePtr, MmaOperands},
};

/// Accumulator elements each lane owns under [`poot_target::LaneMap::CdnaMfma`].
pub(super) const CDNA_MFMA_ACC_ELEMENTS: u8 = 4;

impl<'a> Emitter<'a> {
    /// `(4 * (lane / 16), lane % 16)` for `lane = workitem.id.x & 63` within a 64-lane CDNA wavefront.
    fn cdna_mfma_lane_parts(&mut self, w: &mut String) -> (String, String) {
        self.declares
            .insert("declare i32 @llvm.amdgcn.workitem.id.x()".into());
        let lane_raw = self.fresh();
        let _ = writeln!(w, "  {lane_raw} = call i32 @llvm.amdgcn.workitem.id.x()");
        let lane = self.fresh();
        let _ = writeln!(w, "  {lane} = and i32 {lane_raw}, 63");
        let rc = self.fresh();
        let _ = writeln!(w, "  {rc} = and i32 {lane}, 15");
        let group = self.fresh();
        let _ = writeln!(w, "  {group} = lshr i32 {lane}, 4");
        let group4 = self.fresh();
        let _ = writeln!(w, "  {group4} = shl i32 {group}, 2");
        (group4, rc)
    }

    /// Global `WmmaLoad` of a row-major A or B 16x16 matrix tile on CDNA3 MFMA (`gfx942`, wave64).
    pub(super) fn emit_mfma_load_global(
        &mut self,
        which: WmmaMat,
        tile: &Place,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (base_ptr, elem_llty, addr) = self.element_ptr(tile, w)?;
        let gptr = self.wmma_generic_ptr(&base_ptr, addr, w);
        self.emit_mfma_load_ab(
            which,
            FragmentMajor::Row,
            stride,
            AmdTilePtr::generic(&gptr, &elem_llty),
            dst,
            w,
        )
    }

    /// CDNA3 MFMA A/B fragment load (`<4 x elem>` bitcast to `<2 x i32>`) from `tile` in layout `major`.
    pub(super) fn emit_mfma_load_ab(
        &mut self,
        which: WmmaMat,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let (group4, rc) = self.cdna_mfma_lane_parts(w);
        let us = self.usize_llty();
        let k_contiguous = matches!(
            (which, major),
            (WmmaMat::A, FragmentMajor::Row) | (WmmaMat::B, FragmentMajor::Col)
        );
        let base_off = if k_contiguous {
            let rc_stride = self.fresh();
            let _ = writeln!(w, "  {rc_stride} = mul i32 {rc}, {stride}");
            let b = self.fresh();
            let _ = writeln!(w, "  {b} = add i32 {rc_stride}, {group4}");
            b
        } else {
            let g_stride = self.fresh();
            let _ = writeln!(w, "  {g_stride} = mul i32 {group4}, {stride}");
            let b = self.fresh();
            let _ = writeln!(w, "  {b} = add i32 {g_stride}, {rc}");
            b
        };

        let vec_ty = format!("<4 x {elem_llty}>");
        let mut cur_vec = String::new();
        for j in 0..4u32 {
            let addend = if k_contiguous { j } else { j * stride };
            let offset = if addend == 0 {
                base_off.clone()
            } else {
                let o = self.fresh();
                let _ = writeln!(w, "  {o} = add i32 {base_off}, {addend}");
                o
            };
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr_j = self.fresh();
            let _ = writeln!(
                w,
                "  {addr_j} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr_j}");
            let next_vec = self.fresh();
            let prev = if j == 0 { "poison" } else { cur_vec.as_str() };
            let _ = writeln!(
                w,
                "  {next_vec} = insertelement {vec_ty} {prev}, {elem_llty} {val}, i32 {j}"
            );
            cur_vec = next_vec;
        }

        let frag_ty = "<2 x i32>";
        let frag = self.fresh();
        let _ = writeln!(w, "  {frag} = bitcast {vec_ty} {cur_vec} to {frag_ty}");
        self.store_place(&Place::local(dst), &frag, frag_ty, w)
    }

    /// Memory offset (in elements) of CDNA3 MFMA accumulator element `ev in 0..4` (`row = group4 + ev`,
    /// `col = rc`) in a 16x16 tile of layout `major` and `stride`.
    fn cdna_mfma_acc_offset(
        &mut self,
        ev: u32,
        group4: &str,
        rc: &str,
        major: FragmentMajor,
        stride: u32,
        w: &mut String,
    ) -> String {
        let row = if ev == 0 {
            group4.to_string()
        } else {
            let r = self.fresh();
            let _ = writeln!(w, "  {r} = add i32 {group4}, {ev}");
            r
        };
        let (major_idx, minor_idx) = match major {
            FragmentMajor::Row => (row.as_str(), rc),
            FragmentMajor::Col => (rc, row.as_str()),
        };
        let scaled = self.fresh();
        let _ = writeln!(w, "  {scaled} = mul i32 {major_idx}, {stride}");
        let offset = self.fresh();
        let _ = writeln!(w, "  {offset} = add i32 {scaled}, {minor_idx}");
        offset
    }

    /// CDNA3 MFMA accumulator load (`<4 x float>`) from `tile` in layout `major`.
    pub(super) fn emit_mfma_load_acc(
        &mut self,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let (group4, rc) = self.cdna_mfma_lane_parts(w);
        let us = self.usize_llty();
        let mut cur = "poison".to_string();
        for ev in 0..u32::from(CDNA_MFMA_ACC_ELEMENTS) {
            let offset = self.cdna_mfma_acc_offset(ev, &group4, &rc, major, stride, w);
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr}");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <4 x float> {cur}, float {val}, i32 {ev}"
            );
            cur = next;
        }
        self.store_place(&Place::local(dst), &cur, "<4 x float>", w)
    }

    /// CDNA3 MFMA global `WmmaStore` (row-major `<4 x float>` accumulator).
    pub(super) fn emit_mfma_store_global(
        &mut self,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (base_ptr, elem_llty, addr) = self.element_ptr(tile, w)?;
        let gptr = self.wmma_generic_ptr(&base_ptr, addr, w);
        self.emit_mfma_store_acc(
            FragmentMajor::Row,
            stride,
            AmdTilePtr::generic(&gptr, &elem_llty),
            src,
            w,
        )
    }

    /// CDNA3 MFMA accumulator store (`<4 x float>`) to `tile` in layout `major`.
    pub(super) fn emit_mfma_store_acc(
        &mut self,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let (src_val, _) = self.load_place(&Place::local(src), w)?;
        let (group4, rc) = self.cdna_mfma_lane_parts(w);
        let us = self.usize_llty();
        for ev in 0..u32::from(CDNA_MFMA_ACC_ELEMENTS) {
            let v = self.fresh();
            let _ = writeln!(w, "  {v} = extractelement <4 x float> {src_val}, i32 {ev}");
            let offset = self.cdna_mfma_acc_offset(ev, &group4, &rc, major, stride, w);
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let _ = writeln!(w, "  store {elem_llty} {v}, {ptr_ty} {addr}");
        }
        Ok(())
    }

    /// CDNA3 MFMA accumulator element read (`<4 x float>`, `idx in 0..4`).
    pub(super) fn emit_mfma_elem_read(
        &mut self,
        src: Local,
        idx: u8,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let dtype = match self.body.local_ty(src) {
            Ty::Fragment(f) => f.dtype,
            _ => WmmaDtype::F16,
        };
        if dtype == WmmaDtype::S8 {
            return Err(EmitRefusal::IntMatrixUnsupported {
                target: self.target,
            }
            .into());
        }
        if idx >= CDNA_MFMA_ACC_ELEMENTS {
            return Err(EmitRefusal::FragmentElementIndex {
                idx,
                elements: CDNA_MFMA_ACC_ELEMENTS,
                target: self.target,
            }
            .into());
        }
        let (acc, _) = self.load_place(&Place::local(src), w)?;
        let v = self.fresh();
        let _ = writeln!(w, "  {v} = extractelement <4 x float> {acc}, i32 {idx}");
        self.store_place(&Place::local(dst), &v, "float", w)
    }

    /// CDNA3 MFMA accumulator element write (`<4 x float>`, `idx in 0..4`).
    pub(super) fn emit_mfma_elem_write(
        &mut self,
        dst: Local,
        idx: u8,
        value: &Operand,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let dtype = match self.body.local_ty(dst) {
            Ty::Fragment(f) => f.dtype,
            _ => WmmaDtype::F16,
        };
        if dtype == WmmaDtype::S8 {
            return Err(EmitRefusal::IntMatrixUnsupported {
                target: self.target,
            }
            .into());
        }
        if idx >= CDNA_MFMA_ACC_ELEMENTS {
            return Err(EmitRefusal::FragmentElementIndex {
                idx,
                elements: CDNA_MFMA_ACC_ELEMENTS,
                target: self.target,
            }
            .into());
        }
        let (v, _) = self.operand(value, w)?;
        let (acc, _) = self.load_place(&Place::local(dst), w)?;
        let next = self.fresh();
        let _ = writeln!(
            w,
            "  {next} = insertelement <4 x float> {acc}, float {v}, i32 {idx}"
        );
        self.store_place(&Place::local(dst), &next, "<4 x float>", w)
    }

    /// CDNA3 MFMA 16x16x16 multiply-accumulate (`v_mfma_f32_16x16x16_{bf16,f16}`).
    pub(super) fn emit_mfma_mma(
        &mut self,
        dtype: WmmaDtype,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let MmaOperands {
            a,
            b,
            accumulator: c,
            dst,
        } = operands;
        let (a_raw, _) = self.load_place(&Place::local(a), w)?;
        let (b_raw, _) = self.load_place(&Place::local(b), w)?;
        let (c_val, _) = self.load_place(&Place::local(c), w)?;
        let (op_ty, intrin) = match dtype {
            WmmaDtype::Bf16 => ("<4 x i16>", "llvm.amdgcn.mfma.f32.16x16x16bf16.1k"),
            WmmaDtype::F16 => ("<4 x half>", "llvm.amdgcn.mfma.f32.16x16x16f16"),
            WmmaDtype::S8 => {
                return Err(EmitRefusal::IntMatrixUnsupported {
                    target: self.target,
                }
                .into());
            }
        };
        let a_vec = self.fresh();
        let _ = writeln!(w, "  {a_vec} = bitcast <2 x i32> {a_raw} to {op_ty}");
        let b_vec = self.fresh();
        let _ = writeln!(w, "  {b_vec} = bitcast <2 x i32> {b_raw} to {op_ty}");

        let ret_ty = "<4 x float>";
        self.declares.insert(format!(
            "declare {ret_ty} @{intrin}({op_ty}, {op_ty}, <4 x float>, i32 immarg, i32 immarg, i32 immarg)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = call {ret_ty} @{intrin}({op_ty} {a_vec}, {op_ty} {b_vec}, <4 x float> {c_val}, i32 0, i32 0, i32 0)"
        );
        self.store_place(&Place::local(dst), &d, ret_ty, w)
    }
}
