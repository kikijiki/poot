//! `QuantizeActivationQ8_1` kernel generator (POOT-1762, FR-005, FR-006) and binary16 codec
//! helpers shared with the `Q8_1` packed contraction schedules.
//!
//! Layout per activation row of length `K` (`K > 0 && K % 32 == 0`, `B = K / 32`,
//! `W_row = q8_1_row_words(K) = 8 * B + ceil(2 * B / 4) * 4` `i32` words):
//! - Plane 0 (`row[0 .. 8 * B]`): `32` round-to-nearest-even `int8` codes (`[-127, 127]`) packed
//!   4 per little-endian word (`8` words per 32-element block).
//! - Plane 1 (`row[8 * B .. W_row]`): `2` metadata words per 32-element block (round-to-nearest-even binary16 via `emit_pack_f32_pair_as_f16`):
//!   - word `0`: `f16(d_x) | (f16(s_32) << 16)`
//!   - word `1`: `f16(s_lo16) | (f16(s_hi16) << 16)`
//!     plus 2 zero padding words when `B` is odd so every row is 16-byte aligned.
//!
//! Non-finite inputs (`NaN`, `+-Inf`, or `amax / 127.0 > 65504.0`) never execute `fptosi` on
//! out-of-range floats (zero LLVM poison): `scaled` is guarded by `select`, while `d_x` carries the
//! non-finite binary16 scale so downstream `Q8_1` contractions propagate non-finite outputs.

use poot_graph_ir::FragmentDtype;
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, MathOp, Operand, Place, Rvalue,
    Terminator, Ty, WorkgroupLocalDecl,
};
use poot_target::RoundingConversions;

use crate::KernelGenError;
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, elem, guard, ld, local, slice_dtype};

/// Threads per workgroup for `QuantizeActivationQ8_1`: 2 blocks of 32 threads (1 thread per
/// activation element for fully coalesced global loads, zero subgroup-size assumptions).
pub(crate) const QUANTIZE_Q8_1_WORKGROUP: u32 = 64;

/// 32-element `Q8_1` blocks processed per workgroup.
pub(crate) const QUANTIZE_Q8_1_BLOCKS_PER_WG: usize = 2;

/// Metadata word indices for `QuantizeActivationQ8_1`:
/// `[b_blocks, w_row, total_blocks, x_groups]`.
const META_B_BLOCKS: usize = 0;
const META_W_ROW: usize = 1;
const META_TOTAL_BLOCKS: usize = 2;
const META_X_GROUPS: usize = 3;

/// LDS arrays used by `QuantizeActivationQ8_1`.
const LDS_AMAX: u8 = 0; // 64 x F32
const LDS_NAN: u8 = 1; // 64 x U32
const LDS_QS: u8 = 2; // 64 x I32

/// IEEE-754 binary16 bits (low 16 bits of `Ty::U32`) to `Ty::F32`, handling subnormals, normals,
/// infinities, and NaNs (`FR-006`).
///
/// Uses `FromLowBits { to: Ty::F16 } + Cast { to: Ty::F32 }` when `conversions.keeps(F16)`
/// (NVPTX / AMDGCN), and pure `Ty::U32` bit arithmetic otherwise (SPIR-V without `Float16`/`Int16`).
pub(crate) fn emit_f16_bits_to_f32(
    e: &mut Emit,
    conversions: RoundingConversions,
    bits: Local,
) -> Local {
    if conversions.keeps(FragmentDtype::F16) {
        let low = bin(e, Ty::U32, BinOp::BitAnd, copy(bits), c32(0xffff));
        let half = e.let_(
            Ty::F16,
            Rvalue::FromLowBits {
                to: Ty::F16,
                operand: copy(low),
            },
        );
        return e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(half),
            },
        );
    }
    let sign_16 = bin(e, Ty::U32, BinOp::BitAnd, copy(bits), c32(0x8000));
    let sign = bin(e, Ty::U32, BinOp::Shl, copy(sign_16), c32(16));
    let exp_raw = bin(e, Ty::U32, BinOp::Shr, copy(bits), c32(10));
    let exponent = bin(e, Ty::U32, BinOp::BitAnd, copy(exp_raw), c32(0x1f));
    let mantissa = bin(e, Ty::U32, BinOp::BitAnd, copy(bits), c32(0x03ff));

    let is_zero_exp = bin(e, Ty::Bool, BinOp::Eq, copy(exponent), c32(0));
    let is_special = bin(e, Ty::Bool, BinOp::Eq, copy(exponent), c32(0x1f));

    // Subnormal or zero: mantissa * 2^-24 with sign.
    let mant_f32 = e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(mantissa),
        },
    );
    let sub_mag = bin(
        e,
        Ty::F32,
        BinOp::Mul,
        copy(mant_f32),
        Operand::Const(Constant::F32(1.0 / 16_777_216.0)),
    );
    let sub_mag_bits = e.let_(
        Ty::U32,
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: copy(sub_mag),
        },
    );
    let sub_bits = bin(e, Ty::U32, BinOp::BitOr, copy(sub_mag_bits), copy(sign));

    // Normal: sign | ((exponent + 112) << 23) | (mantissa << 13).
    let mant_shifted = bin(e, Ty::U32, BinOp::Shl, copy(mantissa), c32(13));
    let biased = bin(e, Ty::U32, BinOp::Add, copy(exponent), c32(112));
    let exp_bits = bin(e, Ty::U32, BinOp::Shl, copy(biased), c32(23));
    let norm_se = bin(e, Ty::U32, BinOp::BitOr, copy(sign), copy(exp_bits));
    let norm_bits = bin(e, Ty::U32, BinOp::BitOr, copy(norm_se), copy(mant_shifted));

    // Special (Inf / NaN): sign | 0x7f80_0000 | (mantissa << 13).
    let spec_se = bin(e, Ty::U32, BinOp::BitOr, copy(sign), c32(0x7f80_0000));
    let spec_bits = bin(e, Ty::U32, BinOp::BitOr, copy(spec_se), copy(mant_shifted));

    let finite_bits = select_u32(e, is_zero_exp, sub_bits, norm_bits);
    let res_bits = select_u32(e, is_special, spec_bits, finite_bits);
    e.let_(
        Ty::F32,
        Rvalue::Bitcast {
            to: Ty::F32,
            operand: copy(res_bits),
        },
    )
}

/// Encode two `Ty::F32` values `(lo, hi)` into one packed `Ty::U32` of IEEE binary16 RNE halves
/// (`f16(lo) | (f16(hi) << 16)`), matching `poot_tensor::float::f32_to_f16` on all 2^32 `f32`
/// patterns including subnormals, ties-to-even, overflow to infinity, and NaN payloads.
pub(crate) fn emit_pack_f32_pair_as_f16(
    e: &mut Emit,
    conversions: RoundingConversions,
    lo: Local,
    hi: Local,
) -> Local {
    if conversions.keeps(FragmentDtype::F16) {
        let lo_h = e.let_(
            Ty::F16,
            Rvalue::Cast {
                to: Ty::F16,
                operand: copy(lo),
            },
        );
        let hi_h = e.let_(
            Ty::F16,
            Rvalue::Cast {
                to: Ty::F16,
                operand: copy(hi),
            },
        );
        return e.let_(
            Ty::U32,
            Rvalue::PackHalves {
                low: copy(lo_h),
                high: copy(hi_h),
            },
        );
    }
    let lo_bits = emit_f32_to_f16_bits_u32(e, lo);
    let hi_bits = emit_f32_to_f16_bits_u32(e, hi);
    let hi_shifted = bin(e, Ty::U32, BinOp::Shl, copy(hi_bits), c32(16));
    bin(e, Ty::U32, BinOp::BitOr, copy(lo_bits), copy(hi_shifted))
}

/// Pure `Ty::U32` bit-exact `f32 -> f16` RNE encoder matching `poot_tensor::float::f32_to_f16`
/// without `Ty::F16` or `Int16` capabilities.
fn emit_f32_to_f16_bits_u32(e: &mut Emit, v: Local) -> Local {
    let bits = e.let_(
        Ty::U32,
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: copy(v),
        },
    );
    let sign_shift = bin(e, Ty::U32, BinOp::Shr, copy(bits), c32(16));
    let sign = bin(e, Ty::U32, BinOp::BitAnd, copy(sign_shift), c32(0x8000));
    let exp_shift = bin(e, Ty::U32, BinOp::Shr, copy(bits), c32(23));
    let exp = bin(e, Ty::U32, BinOp::BitAnd, copy(exp_shift), c32(0xff));
    let mant = bin(e, Ty::U32, BinOp::BitAnd, copy(bits), c32(0x007f_ffff));

    // Special: exp == 255 -> Inf if mant == 0, else quiet NaN keeping top payload bits.
    let is_special = bin(e, Ty::Bool, BinOp::Eq, copy(exp), c32(0xff));
    let mant_zero = bin(e, Ty::Bool, BinOp::Eq, copy(mant), c32(0));
    let nan_payload = bin(e, Ty::U32, BinOp::Shr, copy(mant), c32(13));
    let nan_bits = bin(e, Ty::U32, BinOp::BitOr, copy(nan_payload), c32(0x7e00));
    let inf_bits = e.let_(Ty::U32, Rvalue::Use(c32(0x7c00)));
    let special_mag = select_u32(e, mant_zero, inf_bits, nan_bits);

    // Normal range: 113 <= exp < 143 (half_exp in 1..=30).
    let is_ge_113 = bin(e, Ty::Bool, BinOp::Ge, copy(exp), c32(113));
    let is_ge_143 = bin(e, Ty::Bool, BinOp::Ge, copy(exp), c32(143));
    let c113 = e.let_(Ty::U32, Rvalue::Use(c32(113)));
    let clamped_exp = select_u32(e, is_ge_113, exp, c113);
    let half_exp_norm = bin(e, Ty::U32, BinOp::Sub, copy(clamped_exp), c32(112));
    let norm_exp_bits = bin(e, Ty::U32, BinOp::Shl, copy(half_exp_norm), c32(10));
    let norm_mant_bits = bin(e, Ty::U32, BinOp::Shr, copy(mant), c32(13));
    let norm_base = bin(
        e,
        Ty::U32,
        BinOp::BitOr,
        copy(norm_exp_bits),
        copy(norm_mant_bits),
    );
    let norm_rbit = bin(e, Ty::U32, BinOp::BitAnd, copy(mant), c32(0x1000));
    let norm_rset = bin(e, Ty::Bool, BinOp::Ne, copy(norm_rbit), c32(0));
    let norm_tie_mask = bin(e, Ty::U32, BinOp::BitAnd, copy(mant), c32(0x2fff));
    let norm_tie_nz = bin(e, Ty::Bool, BinOp::Ne, copy(norm_tie_mask), c32(0));
    let norm_round_up = bin(
        e,
        Ty::Bool,
        BinOp::BitAnd,
        copy(norm_rset),
        copy(norm_tie_nz),
    );
    let norm_inc = bin(e, Ty::U32, BinOp::Add, copy(norm_base), c32(1));
    let normal_mag = select_u32(e, norm_round_up, norm_inc, norm_base);

    // Subnormal range: 102 <= exp <= 112 (half_exp in -10..=0, shift = 126 - exp in 14..=24).
    let is_ge_102 = bin(e, Ty::Bool, BinOp::Ge, copy(exp), c32(102));
    let is_lt_113 = bin(e, Ty::Bool, BinOp::Lt, copy(exp), c32(113));
    let in_sub = bin(e, Ty::Bool, BinOp::BitAnd, copy(is_ge_102), copy(is_lt_113));
    let c112 = e.let_(Ty::U32, Rvalue::Use(c32(112)));
    let safe_exp = select_u32(e, in_sub, exp, c112);
    let shift = bin(e, Ty::U32, BinOp::Sub, c32(126), copy(safe_exp));
    let full = bin(e, Ty::U32, BinOp::BitOr, copy(mant), c32(0x0080_0000));
    let half_mant = bin(e, Ty::U32, BinOp::Shr, copy(full), copy(shift));
    let shift_m1 = bin(e, Ty::U32, BinOp::Sub, copy(shift), c32(1));
    let round_bit = bin(e, Ty::U32, BinOp::Shl, c32(1), copy(shift_m1));
    let three_rb = bin(e, Ty::U32, BinOp::Mul, copy(round_bit), c32(3));
    let tie_mask = bin(e, Ty::U32, BinOp::Sub, copy(three_rb), c32(1));
    let sub_r = bin(e, Ty::U32, BinOp::BitAnd, copy(full), copy(round_bit));
    let sub_rset = bin(e, Ty::Bool, BinOp::Ne, copy(sub_r), c32(0));
    let sub_t = bin(e, Ty::U32, BinOp::BitAnd, copy(full), copy(tie_mask));
    let sub_tnz = bin(e, Ty::Bool, BinOp::Ne, copy(sub_t), c32(0));
    let sub_round_up = bin(e, Ty::Bool, BinOp::BitAnd, copy(sub_rset), copy(sub_tnz));
    let sub_inc = bin(e, Ty::U32, BinOp::Add, copy(half_mant), c32(1));
    let sub_mag = select_u32(e, sub_round_up, sub_inc, half_mant);

    let zero = e.let_(Ty::U32, Rvalue::Use(c32(0)));
    let small_mag = select_u32(e, in_sub, sub_mag, zero);
    let fin_or_sub = select_u32(e, is_ge_113, normal_mag, small_mag);
    let non_spec = select_u32(e, is_ge_143, inf_bits, fin_or_sub);
    let mag = select_u32(e, is_special, special_mag, non_spec);
    bin(e, Ty::U32, BinOp::BitOr, copy(sign), copy(mag))
}

fn select_u32(e: &mut Emit, cond: Local, if_true: Local, if_false: Local) -> Local {
    e.let_(
        Ty::U32,
        Rvalue::Select {
            condition: copy(cond),
            if_true: copy(if_true),
            if_false: copy(if_false),
        },
    )
}

fn select_f32(e: &mut Emit, cond: Local, if_true: Local, if_false: Local) -> Local {
    e.let_(
        Ty::F32,
        Rvalue::Select {
            condition: copy(cond),
            if_true: copy(if_true),
            if_false: copy(if_false),
        },
    )
}

fn select_i32(e: &mut Emit, cond: Local, if_true: Local, if_false: Local) -> Local {
    e.let_(
        Ty::I32,
        Rvalue::Select {
            condition: copy(cond),
            if_true: copy(if_true),
            if_false: copy(if_false),
        },
    )
}

/// Exact IEEE round-to-nearest-even from finite `x: Ty::F32` (guaranteed in `[-127.0, 127.0]`) to
/// `Ty::I32`, matching `f32::round_ties_even() as i8 as i32` on every `f32` in `[-127.0, 127.0]`.
fn emit_round_ties_even_i32(e: &mut Emit, x: Local) -> Local {
    let f = e.let_(Ty::F32, Rvalue::MathUnary(MathOp::Floor, copy(x)));
    let frac = bin(e, Ty::F32, BinOp::Sub, copy(x), copy(f));
    let f_i32 = e.let_(
        Ty::I32,
        Rvalue::Cast {
            to: Ty::I32,
            operand: copy(f),
        },
    );
    let half = Operand::Const(Constant::F32(0.5));
    let gt_half = bin(e, Ty::Bool, BinOp::Gt, copy(frac), half.clone());
    let eq_half = bin(e, Ty::Bool, BinOp::Eq, copy(frac), half);
    let lsb = bin(
        e,
        Ty::I32,
        BinOp::BitAnd,
        copy(f_i32),
        Operand::Const(Constant::I32(1)),
    );
    let is_odd = bin(
        e,
        Ty::Bool,
        BinOp::Ne,
        copy(lsb),
        Operand::Const(Constant::I32(0)),
    );
    let tie_up = bin(e, Ty::Bool, BinOp::BitAnd, copy(eq_half), copy(is_odd));
    let round_up = bin(e, Ty::Bool, BinOp::BitOr, copy(gt_half), copy(tie_up));
    let f_plus_1 = bin(
        e,
        Ty::I32,
        BinOp::Add,
        copy(f_i32),
        Operand::Const(Constant::I32(1)),
    );
    select_i32(e, round_up, f_plus_1, f_i32)
}

/// Generate the `QuantizeActivationQ8_1` kernel body (params: `(x, metadata, out)`).
///
/// `input_ty` must be `Ty::F32`, `Ty::BF16`, or `Ty::F16`. `metadata` holds
/// `[b_blocks, w_row, total_blocks, x_groups]`. `out` is a writable `Ty::I32` buffer of length
/// `rows * w_row`.
pub(crate) fn quantize_activation_q8_1_body(
    name: &str,
    input_ty: Ty,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    if !matches!(input_ty, Ty::F32 | Ty::BF16 | Ty::F16) {
        return Err(KernelGenError::Unsupported {
            request: "quantize_activation_q8_1",
            reason: "input dtype must be F32, BF16, or F16",
        });
    }
    let mut al = Alloc::new(vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(input_ty.clone(), false), false),
        ld(slice_dtype(Ty::U32, false), false),
        ld(slice_dtype(Ty::I32, true), true),
    ]);
    let (x_buf, metadata, out_buf) = (local(1), local(2), local(3));

    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lx = al.add(Ty::Usize, false);

    // Block 0..2: read GroupX, GroupY, LocalX.
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gx),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gy),
            dim: IndexAxis::GroupY,
            target: BlockId { index: 2 },
        },
    };
    let bb2 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lx),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 3 },
        },
    };

    // Block 3: compute indices, load element, write initial abs and nan flag into LDS.
    let mut e = Emit::new(&mut al);
    let b_blocks = emit_read_meta(&mut e, metadata, META_B_BLOCKS);
    let w_row = emit_read_meta(&mut e, metadata, META_W_ROW);
    let total_blocks = emit_read_meta(&mut e, metadata, META_TOTAL_BLOCKS);
    let x_groups = emit_read_meta(&mut e, metadata, META_X_GROUPS);

    let sub = bin(&mut e, Ty::Usize, BinOp::Div, copy(lx), cu(32));
    let lane = bin(&mut e, Ty::Usize, BinOp::Rem, copy(lx), cu(32));
    let sub_base = bin(&mut e, Ty::Usize, BinOp::Mul, copy(sub), cu(32));

    let wg_flat = {
        let y_part = bin(&mut e, Ty::Usize, BinOp::Mul, copy(gy), copy(x_groups));
        bin(&mut e, Ty::Usize, BinOp::Add, copy(y_part), copy(gx))
    };
    let global_block = {
        let base = bin(
            &mut e,
            Ty::Usize,
            BinOp::Mul,
            copy(wg_flat),
            cu(QUANTIZE_Q8_1_BLOCKS_PER_WG),
        );
        bin(&mut e, Ty::Usize, BinOp::Add, copy(base), copy(sub))
    };
    let in_bounds = bin(
        &mut e,
        Ty::Bool,
        BinOp::Lt,
        copy(global_block),
        copy(total_blocks),
    );
    let last_block = bin(&mut e, Ty::Usize, BinOp::Sub, copy(total_blocks), cu(1));
    let clamped_block = bin(
        &mut e,
        Ty::Usize,
        BinOp::Min,
        copy(global_block),
        copy(last_block),
    );
    let elem_idx = {
        let blk_base = bin(&mut e, Ty::Usize, BinOp::Mul, copy(clamped_block), cu(32));
        bin(&mut e, Ty::Usize, BinOp::Add, copy(blk_base), copy(lane))
    };
    let raw_v = e.let_(
        input_ty.clone(),
        Rvalue::Use(Operand::Copy(elem(x_buf, elem_idx))),
    );
    let v = if input_ty == Ty::F32 {
        raw_v
    } else {
        e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(raw_v),
            },
        )
    };
    let is_nan = bin(&mut e, Ty::Bool, BinOp::Ne, copy(v), copy(v));
    let abs_v = e.let_(Ty::F32, Rvalue::MathUnary(MathOp::Abs, copy(v)));
    let zero_f32 = e.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(0.0))));
    let safe_abs = select_f32(&mut e, is_nan, zero_f32, abs_v);
    let one_u32 = e.let_(Ty::U32, Rvalue::Use(c32(1)));
    let zero_u32 = e.let_(Ty::U32, Rvalue::Use(c32(0)));
    let nan_u32 = select_u32(&mut e, is_nan, one_u32, zero_u32);
    e.write_lds(LDS_AMAX, copy(lx), copy(safe_abs));
    e.write_lds(LDS_NAN, copy(lx), copy(nan_u32));
    let bb3 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: 4 },
        },
    };

    // Blocks 4..14: 5-step tree reduction (strides 16, 8, 4, 2, 1), 2 blocks per step (guard + update, barrier).
    let mut blocks = vec![bb0, bb1, bb2, bb3];
    for stride in [16usize, 8, 4, 2, 1] {
        let cur = blocks.len() as u32;
        let update_bb = cur + 1;
        let join_bb = cur + 2;

        let mut e = Emit::new(&mut al);
        let active = bin(&mut e, Ty::Bool, BinOp::Lt, copy(lane), cu(stride));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(active, join_bb, update_bb),
        });

        let mut e = Emit::new(&mut al);
        let partner = bin(&mut e, Ty::Usize, BinOp::Add, copy(lx), cu(stride));
        let a0 = e.read_lds(Ty::F32, LDS_AMAX, copy(lx));
        let a1 = e.read_lds(Ty::F32, LDS_AMAX, copy(partner));
        let amax_m = bin(&mut e, Ty::F32, BinOp::Max, copy(a0), copy(a1));
        e.write_lds(LDS_AMAX, copy(lx), copy(amax_m));
        let n0 = e.read_lds(Ty::U32, LDS_NAN, copy(lx));
        let n1 = e.read_lds(Ty::U32, LDS_NAN, copy(partner));
        let nan_or = bin(&mut e, Ty::U32, BinOp::BitOr, copy(n0), copy(n1));
        e.write_lds(LDS_NAN, copy(lx), copy(nan_or));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: join_bb },
            },
        });

        let next_bb = join_bb + 1;
        blocks.push(BasicBlock {
            statements: vec![],
            terminator: Terminator::Barrier {
                target: BlockId { index: next_bb },
            },
        });
    }

    // Block quantize: compute d_x, zero-poison scaled quantization, store q_i32 to LDS_QS.
    let mut e = Emit::new(&mut al);
    let amax_raw = e.read_lds(Ty::F32, LDS_AMAX, copy(sub_base));
    let any_nan_u32 = e.read_lds(Ty::U32, LDS_NAN, copy(sub_base));
    let any_nan = bin(&mut e, Ty::Bool, BinOp::Ne, copy(any_nan_u32), c32(0));
    let qnan_f32 = e.let_(
        Ty::F32,
        Rvalue::Bitcast {
            to: Ty::F32,
            operand: c32(0x7fc0_0000),
        },
    );
    let amax = select_f32(&mut e, any_nan, qnan_f32, amax_raw);

    let inf_f32 = e.let_(
        Ty::F32,
        Rvalue::Bitcast {
            to: Ty::F32,
            operand: c32(0x7f80_0000),
        },
    );
    let inv_d = bin(
        &mut e,
        Ty::F32,
        BinOp::Div,
        Operand::Const(Constant::F32(127.0)),
        copy(amax),
    );
    let amax_pos = bin(
        &mut e,
        Ty::Bool,
        BinOp::Gt,
        copy(amax),
        Operand::Const(Constant::F32(0.0)),
    );
    let amax_fin = bin(&mut e, Ty::Bool, BinOp::Lt, copy(amax), copy(inf_f32));
    let inv_fin = bin(&mut e, Ty::Bool, BinOp::Lt, copy(inv_d), copy(inf_f32));
    let valid_0 = bin(
        &mut e,
        Ty::Bool,
        BinOp::BitAnd,
        copy(amax_pos),
        copy(amax_fin),
    );
    let scale_valid = bin(
        &mut e,
        Ty::Bool,
        BinOp::BitAnd,
        copy(valid_0),
        copy(inv_fin),
    );

    let prod = bin(&mut e, Ty::F32, BinOp::Mul, copy(v), copy(inv_d));
    let hi_clamped = bin(
        &mut e,
        Ty::F32,
        BinOp::Min,
        copy(prod),
        Operand::Const(Constant::F32(127.0)),
    );
    let clamped = bin(
        &mut e,
        Ty::F32,
        BinOp::Max,
        copy(hi_clamped),
        Operand::Const(Constant::F32(-127.0)),
    );
    // Zero-poison guard (FR-006): select 0.0 whenever amax is 0, Inf, NaN, or inv_d overflows,
    // so `fptosi` never receives NaN, Inf, or an out-of-range float.
    let scaled = select_f32(&mut e, scale_valid, clamped, zero_f32);
    let q_i32 = emit_round_ties_even_i32(&mut e, scaled);
    e.write_lds(LDS_QS, copy(lx), copy(q_i32));

    let post_qs_bb = blocks.len() as u32 + 1;
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: Terminator::Barrier {
            target: BlockId { index: post_qs_bb },
        },
    });

    // Block post_qs: guard in_bounds, then:
    // - lanes 0..8 pack 4 i8 codes each and store Plane 0 word;
    // - lane 0 computes sum_lo16 / sum_hi16 / sum_32, encodes binary16 metadata, stores Plane 1
    //   (plus 2 zero padding words on the last block of each row when b_blocks is odd).
    let pack_check_bb = post_qs_bb + 1;
    let pack_store_bb = post_qs_bb + 2;
    let meta_check_bb = post_qs_bb + 3;
    let meta_store_bb = post_qs_bb + 4;
    let pad_store_bb = post_qs_bb + 5;
    let ret_bb = post_qs_bb + 6;

    let mut e = Emit::new(&mut al);
    let row = bin(
        &mut e,
        Ty::Usize,
        BinOp::Div,
        copy(clamped_block),
        copy(b_blocks),
    );
    let b_in_row = bin(
        &mut e,
        Ty::Usize,
        BinOp::Rem,
        copy(clamped_block),
        copy(b_blocks),
    );
    let row_base = bin(&mut e, Ty::Usize, BinOp::Mul, copy(row), copy(w_row));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: guard(in_bounds, ret_bb, pack_check_bb),
    });

    let mut e = Emit::new(&mut al);
    let is_packer = bin(&mut e, Ty::Bool, BinOp::Lt, copy(lane), cu(8));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: guard(is_packer, meta_check_bb, pack_store_bb),
    });

    // pack_store_bb: lane in 0..8 packs 4 int8 codes into 1 i32 word.
    let mut e = Emit::new(&mut al);
    let q_base = {
        let l4 = bin(&mut e, Ty::Usize, BinOp::Mul, copy(lane), cu(4));
        bin(&mut e, Ty::Usize, BinOp::Add, copy(sub_base), copy(l4))
    };
    let mut packed_u32: Option<Local> = None;
    for byte in 0..4usize {
        let idx = if byte == 0 {
            q_base
        } else {
            bin(&mut e, Ty::Usize, BinOp::Add, copy(q_base), cu(byte))
        };
        let qi = e.read_lds(Ty::I32, LDS_QS, copy(idx));
        let qu = e.let_(
            Ty::U32,
            Rvalue::Bitcast {
                to: Ty::U32,
                operand: copy(qi),
            },
        );
        let b = bin(&mut e, Ty::U32, BinOp::BitAnd, copy(qu), c32(0xff));
        let shifted = if byte == 0 {
            b
        } else {
            bin(&mut e, Ty::U32, BinOp::Shl, copy(b), c32((byte * 8) as u32))
        };
        packed_u32 = Some(match packed_u32 {
            None => shifted,
            Some(prev) => bin(&mut e, Ty::U32, BinOp::BitOr, copy(prev), copy(shifted)),
        });
    }
    let packed_i32 = e.let_(
        Ty::I32,
        Rvalue::Bitcast {
            to: Ty::I32,
            operand: copy(packed_u32.expect("4 bytes")),
        },
    );
    let dst_word = {
        let b8 = bin(&mut e, Ty::Usize, BinOp::Mul, copy(b_in_row), cu(8));
        let off = bin(&mut e, Ty::Usize, BinOp::Add, copy(b8), copy(lane));
        bin(&mut e, Ty::Usize, BinOp::Add, copy(row_base), copy(off))
    };
    e.assign(elem(out_buf, dst_word), Rvalue::Use(copy(packed_i32)));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId {
                index: meta_check_bb,
            },
        },
    });

    // meta_check_bb: only lane 0 computes and stores Plane 1 metadata.
    let mut e = Emit::new(&mut al);
    let is_lane0 = bin(&mut e, Ty::Bool, BinOp::Eq, copy(lane), cu(0));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: guard(is_lane0, ret_bb, meta_store_bb),
    });

    // meta_store_bb: sum lo16 and hi16 from LDS_QS, round d_x to f16, compute s_32/s_lo16/s_hi16.
    let mut e = Emit::new(&mut al);
    let sum_half = |e: &mut Emit, start: usize| -> Local {
        let mut acc: Option<Local> = None;
        for j in 0..16usize {
            let idx = if start + j == 0 {
                sub_base
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(sub_base), cu(start + j))
            };
            let q = e.read_lds(Ty::I32, LDS_QS, copy(idx));
            acc = Some(match acc {
                None => q,
                Some(prev) => bin(e, Ty::I32, BinOp::Add, copy(prev), copy(q)),
            });
        }
        acc.expect("16 elements")
    };
    let sum_lo16 = sum_half(&mut e, 0);
    let sum_hi16 = sum_half(&mut e, 16);
    let sum_32 = bin(&mut e, Ty::I32, BinOp::Add, copy(sum_lo16), copy(sum_hi16));

    let d_raw = bin(
        &mut e,
        Ty::F32,
        BinOp::Div,
        copy(amax),
        Operand::Const(Constant::F32(127.0)),
    );
    // Round d_x to IEEE binary16 and widen back so s_* use the exact binary16 d_x value (FR-005).
    let d_x_f32 = {
        let d_pair = emit_pack_f32_pair_as_f16(&mut e, conversions, d_raw, zero_f32);
        let d_bits = bin(&mut e, Ty::U32, BinOp::BitAnd, copy(d_pair), c32(0xffff));
        emit_f16_bits_to_f32(&mut e, conversions, d_bits)
    };
    let sum_32_f32 = e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(sum_32),
        },
    );
    let sum_lo16_f32 = e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(sum_lo16),
        },
    );
    let sum_hi16_f32 = e.let_(
        Ty::F32,
        Rvalue::Cast {
            to: Ty::F32,
            operand: copy(sum_hi16),
        },
    );
    let s_32 = bin(&mut e, Ty::F32, BinOp::Mul, copy(d_x_f32), copy(sum_32_f32));
    let s_lo16 = bin(
        &mut e,
        Ty::F32,
        BinOp::Mul,
        copy(d_x_f32),
        copy(sum_lo16_f32),
    );
    let s_hi16 = bin(
        &mut e,
        Ty::F32,
        BinOp::Mul,
        copy(d_x_f32),
        copy(sum_hi16_f32),
    );

    let meta0_u32 = emit_pack_f32_pair_as_f16(&mut e, conversions, d_raw, s_32);
    let meta1_u32 = emit_pack_f32_pair_as_f16(&mut e, conversions, s_lo16, s_hi16);
    let meta0_i32 = e.let_(
        Ty::I32,
        Rvalue::Bitcast {
            to: Ty::I32,
            operand: copy(meta0_u32),
        },
    );
    let meta1_i32 = e.let_(
        Ty::I32,
        Rvalue::Bitcast {
            to: Ty::I32,
            operand: copy(meta1_u32),
        },
    );

    let meta_base = bin(&mut e, Ty::Usize, BinOp::Mul, copy(b_blocks), cu(8));
    let meta_off = {
        let b2 = bin(&mut e, Ty::Usize, BinOp::Mul, copy(b_in_row), cu(2));
        let off = bin(&mut e, Ty::Usize, BinOp::Add, copy(meta_base), copy(b2));
        bin(&mut e, Ty::Usize, BinOp::Add, copy(row_base), copy(off))
    };
    let meta_off1 = bin(&mut e, Ty::Usize, BinOp::Add, copy(meta_off), cu(1));
    e.assign(elem(out_buf, meta_off), Rvalue::Use(copy(meta0_i32)));
    e.assign(elem(out_buf, meta_off1), Rvalue::Use(copy(meta1_i32)));

    // If this is the last block in the row and b_blocks is odd, zero the 2 trailing padding words
    // so the 16-byte-aligned row matches `poot-eval` bit-for-bit.
    let last_b = bin(&mut e, Ty::Usize, BinOp::Sub, copy(b_blocks), cu(1));
    let is_last_b = bin(&mut e, Ty::Bool, BinOp::Eq, copy(b_in_row), copy(last_b));
    let odd_b = {
        let rem = bin(&mut e, Ty::Usize, BinOp::Rem, copy(b_blocks), cu(2));
        bin(&mut e, Ty::Bool, BinOp::Ne, copy(rem), cu(0))
    };
    let needs_pad = bin(
        &mut e,
        Ty::Bool,
        BinOp::BitAnd,
        copy(is_last_b),
        copy(odd_b),
    );
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: guard(needs_pad, ret_bb, pad_store_bb),
    });

    let mut e = Emit::new(&mut al);
    let pad0 = bin(&mut e, Ty::Usize, BinOp::Add, copy(meta_off), cu(2));
    let pad1 = bin(&mut e, Ty::Usize, BinOp::Add, copy(meta_off), cu(3));
    e.assign(
        elem(out_buf, pad0),
        Rvalue::Use(Operand::Const(Constant::I32(0))),
    );
    e.assign(
        elem(out_buf, pad1),
        Rvalue::Use(Operand::Const(Constant::I32(0))),
    );
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: ret_bb },
        },
    });

    blocks.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });

    let mut body = Body::new(name, 3, al.locals, blocks);
    body.workgroup_size = [QUANTIZE_Q8_1_WORKGROUP, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: QUANTIZE_Q8_1_WORKGROUP,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: QUANTIZE_Q8_1_WORKGROUP,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::I32,
            len: QUANTIZE_Q8_1_WORKGROUP,
        },
    ];
    Ok(body)
}
