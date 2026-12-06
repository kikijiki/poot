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
pub fn worst_against(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn contract(bound: ErrorBound) -> NumericalContract {
        NumericalContract {
            id: "judge-row",
            bound,
            domain: (f32::MIN, f32::MAX),
        }
    }

    /// The ratio of one element against its oracle, after an element that agrees: the judge must name the
    /// second whenever it fails.
    fn judged(bound: ErrorBound, got: f32, want: f32, term: f32) -> (f32, usize) {
        worst_against(
            &contract(bound),
            &[&[1.0, 1.0], &[1.0, 1.0]],
            &[1.0, term],
            &[1.0, got],
            &[1.0, want],
        )
    }

    const BOUNDS: [ErrorBound; 5] = [
        ErrorBound::OperandUlps(1),
        ErrorBound::TermsUlps(12),
        ErrorBound::FlushedTermsUlps {
            ulps: 12,
            flushes: 8,
        },
        ErrorBound::FlushedTermsUlpsBf16 {
            ulps: 12,
            flushes: 8,
        },
        ErrorBound::Result { abs: 1.0, rel: 1.0 },
    ];

    /// POOT-1665 review F1: an oracle that is infinite or NaN admits its own class and sign and nothing else,
    /// whatever the bound. The matrix unit gave `8.5070592e37` where the oracle had `+inf`, and the judge
    /// passed it.
    ///
    /// Mutation: remove both the non-finite-oracle branch and the allowance guard, so that `error / allowed`
    /// judges every oracle: the NaN ratio of a finite result against a NaN oracle is dropped by the fold, which
    /// reports `(0.0, 0)`.
    #[test]
    fn a_non_finite_oracle_admits_only_its_own_class_and_sign() {
        let nan = f32::NAN;
        let finite = 8.507_059e37_f32;
        for bound in BOUNDS.into_iter().chain([ErrorBound::Exact]) {
            for (got, want) in [
                (finite, f32::INFINITY),
                (finite, f32::NEG_INFINITY),
                (finite, nan),
                (f32::NEG_INFINITY, f32::INFINITY),
                (nan, f32::INFINITY),
                (f32::INFINITY, nan),
                (-nan, nan),
            ] {
                for term in [1.0, f32::INFINITY, nan] {
                    assert_eq!(
                        judged(bound, got, want, term),
                        (f32::INFINITY, 1),
                        "{bound:?}: {got} against an oracle of {want}, magnitude sum {term}"
                    );
                }
            }
            for same in [f32::INFINITY, f32::NEG_INFINITY, nan, -nan] {
                assert_eq!(
                    judged(bound, same, same, f32::INFINITY),
                    (0.0, 0),
                    "{bound:?}: {same} agrees with itself"
                );
            }
        }
    }

    /// Where the oracle is finite, a non-finite result fails, and so does a comparison whose allowance cannot
    /// judge: a magnitude sum that is NaN, infinite or of negative sign admits nothing but the oracle's own value.
    ///
    /// Mutations: divide by whatever the allowance is: the element of a NaN or infinite sum passes. Require only
    /// a finite allowance: the ratio below zero of the sum -1 passes.
    #[test]
    fn a_comparison_that_cannot_be_judged_fails() {
        let relative_to_terms = ErrorBound::TermsUlps(12);
        for got in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for bound in BOUNDS {
                assert_eq!(judged(bound, got, 2.0, 1.0), (f32::INFINITY, 1), "{got}");
            }
        }
        for term in [f32::NAN, f32::INFINITY, -1.0, -0.0] {
            assert_eq!(
                judged(relative_to_terms, 3.0, 2.0, term),
                (f32::INFINITY, 1),
                "magnitude sum {term}"
            );
            assert_eq!(
                judged(relative_to_terms, 2.0, 2.0, term),
                (0.0, 0),
                "the oracle's value needs no allowance"
            );
        }
        // Inside the bound the ratio is the error over the allowance.
        let (ratio, at) = judged(relative_to_terms, 1.0 + f32::EPSILON, 1.0, 1.0);
        assert!(at == 1 && (ratio - 1.0 / 12.0).abs() < 1e-6, "{ratio} {at}");
    }

    /// An exact contract compares bits, so values that compare equal can still differ.
    ///
    /// Mutation: drop the `Exact` early return: -0 against +0 is an error of zero and passes.
    #[test]
    fn an_exact_contract_admits_only_the_oracles_bits() {
        for (got, want) in [(-0.0, 0.0), (0.0, -0.0), (1.0 + f32::EPSILON, 1.0)] {
            assert_eq!(
                judged(ErrorBound::Exact, got, want, 1.0),
                (f32::INFINITY, 1),
                "{got} against {want}"
            );
        }
    }

    /// Mutation: drop the length assertion: a result shorter than the oracle passes on its prefix.
    #[test]
    #[should_panic(expected = "result and oracle lengths differ")]
    fn a_result_of_another_length_than_the_oracle_is_refused() {
        let _ = worst_against(&contract(ErrorBound::Exact), &[], &[], &[1.0], &[1.0, 2.0]);
    }

    /// Mutation: drop the emptiness assertion: an empty result is judged to agree.
    #[test]
    #[should_panic(expected = "nothing to compare")]
    fn an_empty_result_is_refused() {
        let _ = worst_against(&contract(ErrorBound::Exact), &[], &[], &[], &[]);
    }
}
