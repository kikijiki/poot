//! The comparison of an NPU result with the CPU oracle under a [`NumericalContract`].

use poot_kernelgen::{ErrorBound, NumericalContract};

/// The worst `error / allowed` over a result's elements, with the element that attains it. A ratio above 1
/// is outside the contract. `operands` are the pointwise operands an `OperandUlps` bound is relative to;
/// `terms[i]` is the sum of the magnitudes the `i`th result adds, which a `TermsUlps` bound is relative to.
///
/// A comparison that cannot be judged fails, with an infinite ratio (ADR-0101 decision 4):
///
/// - under `Exact`, anything but the oracle's bits;
/// - where the oracle is not finite, anything but its own class and sign: that infinity, or a NaN of that sign;
/// - where the oracle is finite, a result that is not finite, and any other result than the oracle's when the
///   allowance is not a finite number of positive sign.
///
/// Panics on an empty result, or one whose length is not the oracle's: neither can be judged.
#[must_use]
pub(crate) fn worst_against(
    contract: &NumericalContract,
    operands: &[&[f32]],
    terms: &[f32],
    got: &[f32],
    want: &[f32],
) -> (f32, usize) {
    assert_eq!(got.len(), want.len(), "result and oracle lengths differ");
    assert!(!got.is_empty(), "nothing to compare");
    let agrees_when = |agrees: bool| if agrees { 0.0 } else { f32::INFINITY };
    let ratio = |i: usize| -> f32 {
        let (g, w) = (got[i], want[i]);
        if contract.bound == ErrorBound::Exact {
            return agrees_when(g.to_bits() == w.to_bits());
        }
        if !w.is_finite() {
            let same_sign = g.is_sign_negative() == w.is_sign_negative();
            let same_class = g.is_nan() == w.is_nan() && g.is_infinite() == w.is_infinite();
            return agrees_when(same_class && same_sign);
        }
        if !g.is_finite() {
            return f32::INFINITY;
        }
        let error = (g - w).abs();
        if error == 0.0 {
            return 0.0;
        }
        let allowed = match contract.bound {
            ErrorBound::Exact => unreachable!("judged by its bits above"),
            ErrorBound::OperandUlps(ulps) => {
                let larger = operands
                    .iter()
                    .map(|op| op[i].abs())
                    .max_by(f32::total_cmp)
                    .unwrap_or(0.0);
                ulps as f32 * larger * f32::EPSILON
            }
            ErrorBound::TermsUlps(ulps) => ulps as f32 * terms[i] * f32::EPSILON,
            ErrorBound::FlushedTermsUlps { ulps, flushes } => {
                ulps as f32 * terms[i] * f32::EPSILON + flushes as f32 * f32::MIN_POSITIVE
            }
            ErrorBound::FlushedTermsUlpsBf16 { ulps, flushes } => {
                // One final RNE rounding to BF16: at most 1 BF16 ULP (`2^-7 * |w|`, or `2^-133` for
                // subnormals) on top of the f32 accumulation bound.
                const BF16_SUBNORMAL_ULP: f32 = f32::from_bits(0x0001_0000);
                const BF16_REL_ULP: f32 = 1.0 / 128.0;
                let bf16_ulp = (w.abs() * BF16_REL_ULP).max(BF16_SUBNORMAL_ULP);
                ulps as f32 * terms[i] * f32::EPSILON
                    + flushes as f32 * f32::MIN_POSITIVE
                    + bf16_ulp
            }
            ErrorBound::Result { abs, rel } => abs + rel * w.abs(),
        };
        // Only a finite allowance of positive sign judges: a NaN one gives a NaN ratio, an infinite one a ratio
        // of zero, and a negative one, -0 among them, a ratio below zero.
        if allowed.is_finite() && allowed.is_sign_positive() {
            error / allowed
        } else {
            f32::INFINITY
        }
    };
    (0..got.len())
        .map(|i| (ratio(i), i))
        .fold(
            (0.0, 0),
            |worst, next| {
                if next.0 > worst.0 { next } else { worst }
            },
        )
}
