//! Little-endian two-limb u64 helpers for hash-style compositions (the n-gram hash of per-layer embeddings).
//!
//! Values are I32 `[..., 2]` bit patterns, low limb first. Limb
//! intermediates are kept as `[..., 1]` lanes so a later last-axis `Concat` packs them without a
//! reshape barrier. Multiplies split through 16-bit halves so
//! every multiplication operand is under 2^16. The remainder path is Horner in base 16: each step is
//! `(r * 16 + nibble) % modulus` with `r < modulus`, so intermediates stay below `16 * modulus`. A
//! modulus under 2^28 therefore never overflows a u32 lane (checked by `u64_rem_u32`).

use poot_graph_ir::error::Requirement;
use poot_graph_ir::{Builder, BuilderError, ElementwiseBinOp, Scalar, TensorType, Traced};
use poot_tensor::DType;

/// The leading axes of a packed little-endian u64 `ty`: I32 words whose last axis is `[low, high]`.
fn word_pair_prefix(operation: &'static str, ty: &TensorType) -> Result<Vec<usize>, BuilderError> {
    if ty.dtype != DType::I32 {
        return Err(BuilderError::Requirement {
            operation,
            requirement: Requirement::Dtype {
                expected: DType::I32,
                found: ty.dtype,
            },
        });
    }
    match ty.shape.split_last() {
        Some((&2, prefix)) => Ok(prefix.to_vec()),
        _ => Err(BuilderError::Requirement {
            operation,
            requirement: Requirement::TrailingWordPair {
                found: ty.shape.clone(),
            },
        }),
    }
}

#[derive(Clone, Copy)]
struct U64Words {
    low: Traced,
    high: Traced,
}

/// Limb slices kept as `[..., 1]` so a later last-axis Concat can pack them without a reshape barrier.
fn counter_lanes(b: &Builder, value: Traced) -> Result<U64Words, BuilderError> {
    let axis = counter_prefix(b, value)?.len();
    Ok(U64Words {
        low: b.slice(value, axis, 0, 1)?,
        high: b.slice(value, axis, 1, 2)?,
    })
}

fn pack_i32_lanes(b: &Builder, parts: &[Traced]) -> Result<Traced, BuilderError> {
    let axis = b.aval(parts[0])?.shape.len() - 1;
    b.concat(axis, parts)
}

fn zero_like(b: &Builder, value: Traced) -> Result<Traced, BuilderError> {
    b.binary_scalar(ElementwiseBinOp::And, value, Scalar::I32(0))
}

fn i32_lit(b: &Builder, like: Traced, value: i32) -> Result<Traced, BuilderError> {
    b.binary_scalar(
        ElementwiseBinOp::Add,
        zero_like(b, like)?,
        Scalar::I32(value),
    )
}

fn counter_prefix(b: &Builder, value: Traced) -> Result<Vec<usize>, BuilderError> {
    let ty = b.aval(value)?;
    word_pair_prefix("u64 counter", &ty)
}

/// Why a u64-hash graph cannot be built for the requested modulus.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum U64HashError {
    /// The modulus is outside `1..2^28`, the range for which the base-16 Horner remainder stays within a u32 lane.
    #[error(
        "u64_rem_u32 modulus must be in 1..2^28 so Horner intermediates stay below 2^32; got {modulus}"
    )]
    ModulusOutOfRange {
        /// The refused modulus.
        modulus: u32,
    },
    /// Appending one of the hash graph's equations failed.
    #[error(transparent)]
    Build(#[from] BuilderError),
}

/// Widen an I32 lane of shape `S` to `[low, high]` lanes of shape `S ++ [1]` (zero-extended u32 ->
/// u64). A scalar becomes `[1]`.
fn u64_lanes_from_i32(b: &Builder, token: Traced) -> Result<U64Words, BuilderError> {
    let ty = b.aval(token)?;
    if ty.dtype != DType::I32 {
        return Err(BuilderError::Requirement {
            operation: "u64_lanes_from_i32",
            requirement: Requirement::Dtype {
                expected: DType::I32,
                found: ty.dtype,
            },
        });
    }
    let low = if ty.shape.is_empty() {
        b.reshape(token, vec![1])?
    } else {
        let mut s = ty.shape.clone();
        s.push(1);
        b.reshape(token, s)?
    };
    Ok(U64Words {
        low,
        high: zero_like(b, low)?,
    })
}

/// Split a packed `[..., 2]` value into `[low, high]` lanes of shape `[..., 1]`.
fn unpack(b: &Builder, value: Traced) -> Result<U64Words, BuilderError> {
    counter_lanes(b, value)
}

/// Pack `[low, high]` lanes of shape `[..., 1]` back to `[..., 2]`.
fn pack(b: &Builder, value: U64Words) -> Result<Traced, BuilderError> {
    pack_i32_lanes(b, &[value.low, value.high])
}

/// One 32x32 -> 64 unsigned product of I32 storage words shaped `[..., 1]`, split through 16-bit
/// halves so every multiplication operand is under 2^16 and every product fits in a u32 lane.
fn u32_mul_wide(b: &Builder, left: Traced, right: Traced) -> Result<U64Words, BuilderError> {
    let l0 = b.binary_scalar(ElementwiseBinOp::And, left, Scalar::I32(0xffff))?;
    let l1 = b.binary_scalar(ElementwiseBinOp::Shr, left, Scalar::I32(16))?;
    let r0 = b.binary_scalar(ElementwiseBinOp::And, right, Scalar::I32(0xffff))?;
    let r1 = b.binary_scalar(ElementwiseBinOp::Shr, right, Scalar::I32(16))?;
    let p00 = b.binary(ElementwiseBinOp::Mul, l0, r0)?;
    let p01 = b.binary(ElementwiseBinOp::Mul, l0, r1)?;
    let p10 = b.binary(ElementwiseBinOp::Mul, l1, r0)?;
    let p11 = b.binary(ElementwiseBinOp::Mul, l1, r1)?;
    // mid = (p00 >> 16) + (p01 & 0xffff) + (p10 & 0xffff), at most 3*(2^16-1) < 2^18.
    let mid = b.binary_scalar(ElementwiseBinOp::Shr, p00, Scalar::I32(16))?;
    let mid = b.binary(
        ElementwiseBinOp::Add,
        mid,
        b.binary_scalar(ElementwiseBinOp::And, p01, Scalar::I32(0xffff))?,
    )?;
    let mid = b.binary(
        ElementwiseBinOp::Add,
        mid,
        b.binary_scalar(ElementwiseBinOp::And, p10, Scalar::I32(0xffff))?,
    )?;
    let low = b.binary(
        ElementwiseBinOp::Or,
        b.binary_scalar(ElementwiseBinOp::And, p00, Scalar::I32(0xffff))?,
        b.binary_scalar(ElementwiseBinOp::Shl, mid, Scalar::I32(16))?,
    )?;
    let carry = b.binary_scalar(ElementwiseBinOp::Shr, mid, Scalar::I32(16))?;
    let high = b.binary(
        ElementwiseBinOp::Add,
        p11,
        b.binary_scalar(ElementwiseBinOp::Shr, p01, Scalar::I32(16))?,
    )?;
    let high = b.binary(
        ElementwiseBinOp::Add,
        high,
        b.binary_scalar(ElementwiseBinOp::Shr, p10, Scalar::I32(16))?,
    )?;
    let high = b.binary(ElementwiseBinOp::Add, high, carry)?;
    Ok(U64Words { low, high })
}

fn u64_mul_const_lanes(
    b: &Builder,
    value: U64Words,
    multiplier: u64,
) -> Result<U64Words, BuilderError> {
    let mult_low = (multiplier as u32) as i32;
    let mult_high = ((multiplier >> 32) as u32) as i32;
    // Schoolbook on 32-bit limbs; only the low 64 product bits are kept (callers keep the
    // mathematical product inside u64).
    let vl = value.low;
    let vh = value.high;
    let ml = i32_lit(b, vl, mult_low)?;
    let mh = i32_lit(b, vl, mult_high)?;
    let p00 = u32_mul_wide(b, vl, ml)?;
    let p01 = u32_mul_wide(b, vl, mh)?;
    let p10 = u32_mul_wide(b, vh, ml)?;
    // low64 = p00 + ((p01 + p10) << 32), so low = p00.low, high = p00.high + p01.low + p10.low
    // (wrapping: the overflow past bit 64 is discarded).
    let high = b.binary(ElementwiseBinOp::Add, p00.high, p01.low)?;
    let high = b.binary(ElementwiseBinOp::Add, high, p10.low)?;
    Ok(U64Words { low: p00.low, high })
}

/// Widen an I32 lane of shape `S` and multiply by a `u64` constant to packed u64 `S ++ [2]`.
pub(crate) fn u64_mul_i32_const(
    b: &Builder,
    token: Traced,
    multiplier: u64,
) -> Result<Traced, BuilderError> {
    pack(
        b,
        u64_mul_const_lanes(b, u64_lanes_from_i32(b, token)?, multiplier)?,
    )
}

/// Bitwise XOR of two packed little-endian u64 values of matching shape.
pub(crate) fn u64_xor(b: &Builder, left: Traced, right: Traced) -> Result<Traced, BuilderError> {
    let (l, r) = (unpack(b, left)?, unpack(b, right)?);
    pack(
        b,
        U64Words {
            low: b.binary(ElementwiseBinOp::Xor, l.low, r.low)?,
            high: b.binary(ElementwiseBinOp::Xor, l.high, r.high)?,
        },
    )
}

/// Horner base-16 `rem_euclid` of a packed little-endian u64 by a nonzero `modulus`, as a
/// non-negative I32 of the prefix shape. Every intermediate is `(r * 16 + nibble)` with
/// `r < modulus`, so `modulus` must be `< 2^28` to keep that sum inside a u32 lane.
pub(crate) fn u64_rem_u32(
    b: &Builder,
    value: Traced,
    modulus: u32,
) -> Result<Traced, U64HashError> {
    if modulus == 0 || modulus >= (1 << 28) {
        return Err(U64HashError::ModulusOutOfRange { modulus });
    }
    let ty = b.aval(value)?;
    let prefix = word_pair_prefix("u64_rem_u32", &ty)?;
    let lanes = unpack(b, value)?;
    let mod_lit = Scalar::I32(modulus as i32);
    // Seed `r` as a prefix-shaped zero (the low lane is zero, reshaped off the trailing unit axis).
    let mut r = b.reshape(zero_like(b, lanes.low)?, prefix.clone())?;
    // Most-significant nibble first: high word shifts 28..0, then low word shifts 28..0.
    for word in [lanes.high, lanes.low] {
        for shift in (0..=28u32).rev().step_by(4) {
            let nibble = b.binary_scalar(
                ElementwiseBinOp::And,
                b.binary_scalar(ElementwiseBinOp::Shr, word, Scalar::I32(shift as i32))?,
                Scalar::I32(0xf),
            )?;
            let nibble = b.reshape(nibble, prefix.clone())?;
            let scaled = b.binary_scalar(ElementwiseBinOp::Mul, r, Scalar::I32(16))?;
            let step = b.binary(ElementwiseBinOp::Add, scaled, nibble)?;
            r = b.binary_scalar(ElementwiseBinOp::RemU, step, mod_lit)?;
        }
    }
    Ok(r)
}
