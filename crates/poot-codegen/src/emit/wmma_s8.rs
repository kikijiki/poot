//! `WmmaDtype::S8` and `Statement::WmmaPackS8` fragment lowering for NVPTX (`sm_80+`, paired
//! `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` + `ldmatrix.sync.aligned.m8n8.x2.b16`) and
//! AMDGCN GFX11 wave32 (`v_wmma_i32_16x16x16_iu8` + `ds_read_b128`).

use std::fmt::Write as _;

use poot_kernel_ir::{FragmentMajor, LaneMap, Operand, WmmaDtype, WmmaMat, WmmaShape};

use super::{
    CodegenTarget, EmitError, EmitRefusal, Emitter, Local, Place,
    wmma::{MmaOperands, StridedTile},
};

impl<'a> Emitter<'a> {
    /// NVPTX `ldmatrix.sync.aligned.m8n8.x2.b16` LDS load of a 16x16 `WmmaDtype::S8` tile stored
    /// K-contiguously in a `Ty::U32` LDS array (`stride` in `u32` words, 4 words = 16 bytes along K).
    /// Lanes `0..16` supply `&lds[base + lane * stride]` (rows 0..7 for matrix 0, rows 8..15 for
    /// matrix 1); lanes `16..32` pass `&lds[base]`. Lowers to `ldmatrix.sync.aligned.m8n8.x2.shared.b16`
    /// producing `<2 x i32>` matching `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`.
    pub(super) fn emit_wmma_load_lds_ab_s8_nvptx(
        &mut self,
        lds_ptr: &str,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let lane = self.nvptx_lane(w);
        let in_lo = self.fresh();
        let _ = writeln!(w, "  {in_lo} = icmp ult i32 {lane}, 16");
        let row = self.fresh();
        let _ = writeln!(w, "  {row} = select i1 {in_lo}, i32 {lane}, i32 0");
        let offset = self.fresh();
        let _ = writeln!(w, "  {offset} = mul i32 {row}, {stride}");
        let offset_us = self.nvptx_i32_as_usize(&offset, w);
        let us = self.usize_llty();
        let lane_ptr = self.fresh();
        let _ = writeln!(
            w,
            "  {lane_ptr} = getelementptr i32, ptr addrspace(3) {lds_ptr}, {us} {offset_us}"
        );
        let intrin = "llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.b16.p3";
        self.declares.insert(format!(
            "declare {{ i32, i32 }} @{intrin}(ptr addrspace(3))"
        ));
        let loaded = self.fresh();
        let _ = writeln!(
            w,
            "  {loaded} = call {{ i32, i32 }} @{intrin}(ptr addrspace(3) {lane_ptr})"
        );
        let mut vec = "poison".to_string();
        for i in 0..2 {
            let word = self.fresh();
            let _ = writeln!(w, "  {word} = extractvalue {{ i32, i32 }} {loaded}, {i}");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <2 x i32> {vec}, i32 {word}, i32 {i}"
            );
            vec = next;
        }
        self.store_place(&Place::local(dst), &vec, "<2 x i32>", w)
    }

    /// Scalar-pack NVPTX `WmmaDtype::S8` A/B fragment load (`<2 x i32>`) for global `WmmaLoad` or
    /// unaligned/non-K-contiguous LDS fallback, matching `mma.sync.aligned.m16n8k16.row.col.s8`.
    pub(super) fn emit_wmma_load_ab_scalar_s8_nvptx(
        &mut self,
        which: WmmaMat,
        major: FragmentMajor,
        tile: StridedTile<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let StridedTile {
            ptr_ty,
            ptr,
            stride,
        } = tile;
        let lane = self.nvptx_lane(w);
        let group = self.fresh();
        let _ = writeln!(w, "  {group} = lshr i32 {lane}, 2");
        let tid = self.fresh();
        let _ = writeln!(w, "  {tid} = and i32 {lane}, 3");
        let us = self.usize_llty();
        let k_contiguous = matches!(
            (which, major),
            (WmmaMat::A, FragmentMajor::Row) | (WmmaMat::B, FragmentMajor::Col)
        );
        let mut frag = "poison".to_string();
        for r in 0..2u32 {
            let outer = if r == 0 {
                group.clone()
            } else {
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = add i32 {group}, 8");
                t
            };
            let word = if k_contiguous {
                let scaled = self.fresh();
                let _ = writeln!(w, "  {scaled} = mul i32 {outer}, {stride}");
                let offset = self.fresh();
                let _ = writeln!(w, "  {offset} = add i32 {scaled}, {tid}");
                let offset_us = self.nvptx_i32_as_usize(&offset, w);
                let addr = self.fresh();
                let _ = writeln!(
                    w,
                    "  {addr} = getelementptr i32, {ptr_ty} {ptr}, {us} {offset_us}"
                );
                let val = self.fresh();
                let _ = writeln!(w, "  {val} = load i32, {ptr_ty} {addr}, align 4");
                val
            } else {
                let k_base = self.fresh();
                let _ = writeln!(w, "  {k_base} = shl i32 {tid}, 2");
                let byte_stride = stride * 4;
                let mut bytes_vec = "poison".to_string();
                for b in 0..4u32 {
                    let k_idx = if b == 0 {
                        k_base.clone()
                    } else {
                        let t = self.fresh();
                        let _ = writeln!(w, "  {t} = add i32 {k_base}, {b}");
                        t
                    };
                    let scaled = self.fresh();
                    let _ = writeln!(w, "  {scaled} = mul i32 {k_idx}, {byte_stride}");
                    let offset = self.fresh();
                    let _ = writeln!(w, "  {offset} = add i32 {scaled}, {outer}");
                    let offset_us = self.nvptx_i32_as_usize(&offset, w);
                    let addr = self.fresh();
                    let _ = writeln!(
                        w,
                        "  {addr} = getelementptr i8, {ptr_ty} {ptr}, {us} {offset_us}"
                    );
                    let byte = self.fresh();
                    let _ = writeln!(w, "  {byte} = load i8, {ptr_ty} {addr}, align 1");
                    let next = self.fresh();
                    let _ = writeln!(
                        w,
                        "  {next} = insertelement <4 x i8> {bytes_vec}, i8 {byte}, i32 {b}"
                    );
                    bytes_vec = next;
                }
                let packed = self.fresh();
                let _ = writeln!(w, "  {packed} = bitcast <4 x i8> {bytes_vec} to i32");
                packed
            };
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <2 x i32> {frag}, i32 {word}, i32 {r}"
            );
            frag = next;
        }
        self.store_place(&Place::local(dst), &frag, "<2 x i32>", w)
    }

    /// Pack per-lane `Ty::U32` (`s8x4`) words unpacked in registers directly into a `WmmaDtype::S8`
    /// `16x16x16` matrix fragment following `layout` (`2` words for `NvptxM16N8K16`, `4` words for
    /// `Rdna3`).
    pub(super) fn emit_wmma_pack_s8(
        &mut self,
        _which: WmmaMat,
        layout: LaneMap,
        words: &[Operand],
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(WmmaDtype::S8, WmmaShape::M16N16K16)?;
        let (vec_ty, expected) = match (self.target, layout) {
            (CodegenTarget::Nvptx, LaneMap::NvptxM16N8K16) => ("<2 x i32>", 2usize),
            (CodegenTarget::AmdGcn(_), LaneMap::Rdna3) => {
                self.require_amd_wmma()?;
                ("<4 x i32>", 4usize)
            }
            _ => {
                return Err(EmitRefusal::WmmaPackLayout {
                    layout,
                    target: self.target,
                }
                .into());
            }
        };
        debug_assert_eq!(words.len(), expected);
        let mut frag = "poison".to_string();
        for (i, word_op) in words.iter().take(expected).enumerate() {
            let (word, _) = self.operand(word_op, w)?;
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement {vec_ty} {frag}, i32 {word}, i32 {i}"
            );
            frag = next;
        }
        self.store_place(&Place::local(dst), &frag, vec_ty, w)
    }

    /// AMDGPU GFX11 wave32 `WmmaDtype::S8` A/B fragment load (`<4 x i32>`): lane `l` holds 16 signed
    /// bytes (4 `i32` words) for row `m = l % 16` (A) or column `n = l % 16` (B), replicated across
    /// half-waves. When K-contiguous and 16-byte aligned in LDS, emits `load <4 x i32>, align 16`
    /// (`ds_read_b128`).
    pub(super) fn emit_wmma_load_ab_s8_amdgcn(
        &mut self,
        which: WmmaMat,
        major: FragmentMajor,
        tile: StridedTile<'_>,
        aligned_16: bool,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let StridedTile {
            ptr_ty,
            ptr,
            stride,
        } = tile;
        let lane = self.amdgcn_lane(w);
        let r = self.fresh();
        let _ = writeln!(w, "  {r} = and i32 {lane}, 15");
        let us = self.usize_llty();
        let k_contiguous = matches!(
            (which, major),
            (WmmaMat::A, FragmentMajor::Row) | (WmmaMat::B, FragmentMajor::Col)
        );
        if k_contiguous && aligned_16 {
            let offset = self.fresh();
            let _ = writeln!(w, "  {offset} = mul i32 {r}, {stride}");
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr i32, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let frag = self.fresh();
            let _ = writeln!(w, "  {frag} = load <4 x i32>, {ptr_ty} {addr}, align 16");
            return self.store_place(&Place::local(dst), &frag, "<4 x i32>", w);
        }
        if k_contiguous {
            let r_stride = self.fresh();
            let _ = writeln!(w, "  {r_stride} = mul i32 {r}, {stride}");
            let mut frag = "poison".to_string();
            for j in 0..4u32 {
                let offset = if j == 0 {
                    r_stride.clone()
                } else {
                    let o = self.fresh();
                    let _ = writeln!(w, "  {o} = add i32 {r_stride}, {j}");
                    o
                };
                let offset_us = self.fresh();
                let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
                let addr = self.fresh();
                let _ = writeln!(
                    w,
                    "  {addr} = getelementptr i32, {ptr_ty} {ptr}, {us} {offset_us}"
                );
                let val = self.fresh();
                let _ = writeln!(w, "  {val} = load i32, {ptr_ty} {addr}, align 4");
                let next = self.fresh();
                let _ = writeln!(
                    w,
                    "  {next} = insertelement <4 x i32> {frag}, i32 {val}, i32 {j}"
                );
                frag = next;
            }
            return self.store_place(&Place::local(dst), &frag, "<4 x i32>", w);
        }
        let byte_stride = stride * 4;
        let mut bytes_vec = "poison".to_string();
        for j in 0..16u32 {
            let offset = self.fresh();
            let _ = writeln!(w, "  {offset} = add i32 {r}, {}", j * byte_stride);
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr i8, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load i8, {ptr_ty} {addr}, align 1");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <16 x i8> {bytes_vec}, i8 {val}, i32 {j}"
            );
            bytes_vec = next;
        }
        let frag = self.fresh();
        let _ = writeln!(w, "  {frag} = bitcast <16 x i8> {bytes_vec} to <4 x i32>");
        self.store_place(&Place::local(dst), &frag, "<4 x i32>", w)
    }

    /// NVPTX paired `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` forming one 16x16x16 signed
    /// int8 multiply-accumulate: left half (`cols 0..8`) uses `(a0, a1, b0, c0..c3) -> d0..d3` and
    /// right half (`cols 8..16`) uses `(a0, a1, b1, c4..c7) -> d4..d7`.
    pub(super) fn emit_wmma_mma_s8_nvptx(
        &mut self,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let MmaOperands {
            a,
            b,
            accumulator: c,
            dst,
        } = operands;
        let (a_val, _) = self.load_place(&Place::local(a), w)?;
        let (b_val, _) = self.load_place(&Place::local(b), w)?;
        let (c_val, _) = self.load_place(&Place::local(c), w)?;
        let a_regs: [String; 2] = std::array::from_fn(|i| {
            let e = self.fresh();
            let _ = writeln!(w, "  {e} = extractelement <2 x i32> {a_val}, i32 {i}");
            e
        });
        let b_regs: [String; 2] = std::array::from_fn(|i| {
            let e = self.fresh();
            let _ = writeln!(w, "  {e} = extractelement <2 x i32> {b_val}, i32 {i}");
            e
        });
        let c_regs: [String; 8] = std::array::from_fn(|i| {
            let e = self.fresh();
            let _ = writeln!(w, "  {e} = extractelement <8 x i32> {c_val}, i32 {i}");
            e
        });
        let intrin = "llvm.nvvm.mma.m16n8k16.row.col.s8";
        let ret_ty = "{ i32, i32, i32, i32 }";
        self.declares.insert(format!(
            "declare {ret_ty} @{intrin}(i32, i32, i32, i32, i32, i32, i32)"
        ));
        let mut d_vec = "poison".to_string();
        for half in 0..2usize {
            let b_half = &b_regs[half];
            let c0 = &c_regs[half * 4];
            let c1 = &c_regs[half * 4 + 1];
            let c2 = &c_regs[half * 4 + 2];
            let c3 = &c_regs[half * 4 + 3];
            let res = self.fresh();
            let _ = writeln!(
                w,
                "  {res} = call {ret_ty} @{intrin}(i32 {}, i32 {}, i32 {b_half}, i32 {c0}, i32 {c1}, i32 {c2}, i32 {c3})",
                a_regs[0], a_regs[1]
            );
            for i in 0..4usize {
                let lane_val = self.fresh();
                let _ = writeln!(w, "  {lane_val} = extractvalue {ret_ty} {res}, {i}");
                let next = self.fresh();
                let _ = writeln!(
                    w,
                    "  {next} = insertelement <8 x i32> {d_vec}, i32 {lane_val}, i32 {}",
                    half * 4 + i
                );
                d_vec = next;
            }
        }
        self.store_place(&Place::local(dst), &d_vec, "<8 x i32>", w)
    }
}
