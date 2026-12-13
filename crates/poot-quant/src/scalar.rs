//! The bit-exact decoders for the block-scale and sub-byte float formats a weight code or scale is stored
//! in. The f16, bf16 and e4m3fn codecs are [`poot_tensor::float`]'s (the leaf `poot-tensor` and this crate
//! both sit on).
//!
//! Each function is a total conversion of the stored bits to the f32 with the same value: NaN
//! encodings decode to NaN (callers that must refuse NaN check [`f32::is_nan`]), and signed zeros
//! keep their sign.
#![cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "scalar codecs are exposed outside poot-quant only under test-support"
    )
)]

use crate::format::FloatFormat;
use poot_tensor::float::{bf16_to_f32, e4m3fn_to_f32, f16_to_f32};

/// OCP E2M1 (FP4) to f32 from the low four bits of `code`: bias 1, one mantissa bit, no
/// infinities or NaN. Code `0b1000` is `-0.0` (see the MXFP4 note in [`crate::FormatDescriptor`]).
pub const fn e2m1_to_f32(code: u8) -> f32 {
    let sign = ((code & 0x08) as u32) << 28;
    let exponent = ((code >> 1) & 0x03) as u32;
    let mantissa = (code & 0x01) as u32;
    let magnitude = if exponent == 0 {
        // Zero or subnormal: mantissa * 0.5.
        mantissa as f32 * 0.5
    } else {
        f32::from_bits(((exponent + 126) << 23) | (mantissa << 22))
    };
    f32::from_bits(magnitude.to_bits() | sign)
}

/// OCP E8M0 to f32: `2^(byte - 127)`; `0x00` is the f32 subnormal `2^-127`; `0xff` is NaN.
pub const fn e8m0_to_f32(byte: u8) -> f32 {
    match byte {
        0x00 => f32::from_bits(0x0040_0000),
        0xff => f32::from_bits(0x7fc0_0000),
        _ => f32::from_bits((byte as u32) << 23),
    }
}

/// `(bits + 1/2) * 2^exponent`, the value of a [`crate::format::FieldEncoding::HalfStep`] field.
/// `bits` is a few bits wide and `exponent` a normal f32 exponent, so both the half step and the
/// scaling are exact.
#[cfg(any(test, feature = "test-support"))]
pub const fn half_step_to_f32(bits: u32, exponent: i32) -> f32 {
    assert!(
        -126 <= exponent && exponent <= 127,
        "a normal f32 power of two"
    );
    (bits as f32 + 0.5) * f32::from_bits(((127 + exponent) as u32) << 23)
}

/// `(-1)^bits * 2^exponent`, the value of a one-bit [`crate::format::FieldEncoding::SignedPowerOfTwo`] field.
#[cfg(any(test, feature = "test-support"))]
pub const fn signed_power_of_two_to_f32(bits: u32, exponent: i32) -> f32 {
    assert!(bits <= 1, "a one-bit field");
    assert!(
        -126 <= exponent && exponent <= 127,
        "a normal f32 power of two"
    );
    f32::from_bits((bits << 31) | (((127 + exponent) as u32) << 23))
}

/// Decode `bits` (the low [`FloatFormat::bits`] bits) of a stored float.
pub const fn float_to_f32(format: FloatFormat, bits: u32) -> f32 {
    match format {
        FloatFormat::F32 => f32::from_bits(bits),
        FloatFormat::F16 => f16_to_f32(bits as u16),
        FloatFormat::Bf16 => bf16_to_f32(bits as u16),
        FloatFormat::E4m3Fn => e4m3fn_to_f32(bits as u8),
        FloatFormat::E2m1 => e2m1_to_f32(bits as u8),
        FloatFormat::E8m0 => e8m0_to_f32(bits as u8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-bit shift field is `(-1)^bit * 2^exponent`, exact: ggml's `IQ1S_DELTA` is `+/-0.125`, and the sign
    /// bit of the result is the stored bit. Mutation: return `+2^exponent` for bit 1; the second assertion fails
    /// with `left: 0.125, right: -0.125`.
    #[test]
    fn a_signed_power_of_two_is_the_sign_of_its_bit() {
        assert_eq!(signed_power_of_two_to_f32(0, -3), 0.125);
        assert_eq!(signed_power_of_two_to_f32(1, -3), -0.125);
        assert_eq!(
            signed_power_of_two_to_f32(1, 2).to_bits(),
            (-4.0f32).to_bits()
        );
        assert_eq!(signed_power_of_two_to_f32(0, 0), 1.0);
    }

    #[test]
    fn e8m0_edges_are_the_ocp_values() {
        for (byte, expected) in [
            (0x00, 0x0040_0000), // 2^-127, an f32 subnormal
            (0x01, 0x0080_0000),
            (0x7f, 0x3f80_0000),
            (0x80, 0x4000_0000),
            (0xfe, 0x7f00_0000),
        ] {
            assert_eq!(e8m0_to_f32(byte).to_bits(), expected, "E8M0 {byte:#04x}");
        }
        assert!(e8m0_to_f32(0xff).is_nan());
    }

    #[test]
    fn e2m1_codes_are_the_ocp_values_with_negative_zero() {
        let expected: [u32; 16] = [
            0.0f32.to_bits(),
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            1.5f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
            6.0f32.to_bits(),
            0x8000_0000, // -0.0
            (-0.5f32).to_bits(),
            (-1.0f32).to_bits(),
            (-1.5f32).to_bits(),
            (-2.0f32).to_bits(),
            (-3.0f32).to_bits(),
            (-4.0f32).to_bits(),
            (-6.0f32).to_bits(),
        ];
        for (code, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                e2m1_to_f32(code as u8).to_bits(),
                expected,
                "E2M1 code {code}"
            );
        }
    }
}
