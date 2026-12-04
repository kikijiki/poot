//! The comparison the Intel NPU fixture rows make with the CPU oracle (`vpu_common::assert_matches`), judged on
//! host values: no device and no `vpu` feature.

mod vpu_common;

use poot_tensor::HostTensor;
use vpu_common::assert_matches;

const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

/// Compare a two-element result whose first element agrees and whose second is `got` against `want`: the
/// refusal's message, or `None` when the comparison passes.
fn refusal(got: f32, want: f32, exact: bool) -> Option<String> {
    let result = |second| HostTensor::f32(vec![2], vec![1.0, second]);
    let (got, want) = (result(got), result(want));
    std::panic::catch_unwind(|| assert_matches("row", 0, &got, &want, exact))
        .err()
        .map(|panic| *panic.downcast::<String>().expect("a formatted refusal"))
}

/// The refusal must name the element that differs, not the one that agrees.
#[track_caller]
fn assert_refused(got: f32, want: f32, exact: bool) {
    let Some(message) = refusal(got, want, exact) else {
        panic!("exact {exact}: {got} passed against an oracle of {want}");
    };
    let element = if exact { "element 1:" } else { "index 1:" };
    assert!(
        message.contains(element),
        "exact {exact}: {got} against {want} was refused as: {message}"
    );
}

/// ADR-0101 decision 4: an oracle that is infinite or NaN admits no finite device value.
///
/// Mutation: judge a non-exact element by `(got - want).abs() <= TOLERANCE * want.abs().max(1.0)` in `f32`:
/// the allowance of an infinite oracle value is infinite, and 65504 passes against it.
#[test]
fn a_finite_device_value_never_matches_a_non_finite_oracle() {
    for exact in [false, true] {
        for (got, want) in [
            (65_504.0, INF),
            (-65_504.0, -INF),
            (0.0, INF),
            (1.0, -INF),
            (1.0, NAN),
        ] {
            assert_refused(got, want, exact);
        }
    }
}

/// A device value that is not finite passes only as the oracle's own infinity; a NaN never passes.
///
/// Mutation: drop `!g.is_nan()` from the exact branch: a NaN passes against a NaN of the same bits.
#[test]
fn a_non_finite_device_value_matches_only_the_oracles_own_infinity() {
    for exact in [false, true] {
        for (got, want) in [
            (-INF, INF),
            (INF, -INF),
            (NAN, INF),
            (INF, NAN),
            (NAN, NAN),
            (NAN, 1.0),
            (INF, 1.0),
        ] {
            assert_refused(got, want, exact);
        }
        for same in [INF, -INF] {
            assert_eq!(refusal(same, same, exact), None, "exact {exact}: {same}");
        }
    }
}

/// Finite values: a non-exact row holds each element to `2e-3 * max(|oracle|, 1)`, an exact row to the bits.
///
/// Mutation: widen the non-exact tolerance to `3.0e-3`; 100.25 passes against 100.
#[test]
fn a_finite_value_is_held_to_the_rows_bound() {
    assert_eq!(refusal(100.15, 100.0, false), None);
    assert_refused(100.25, 100.0, false);
    assert_eq!(refusal(0.0015, 0.0, false), None);
    assert_refused(0.0025, 0.0, false);
    assert_eq!(refusal(100.0, 100.0, true), None);
    assert_refused(1.0 + f32::EPSILON, 1.0, true);
    assert_refused(-0.0, 0.0, true);
}
