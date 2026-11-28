//! Whether the shim transfers that drain one host binding write any element of it twice, decided from their
//! loops (POOT-1283).
//!
//! A [`DmaWindow`] names the elements `offset + Σ i_d s_d` for `i_d < n_d`. One window repeats an element when
//! two index tuples have the same sum, and two windows meet when a tuple of each does. Both are one question:
//! has `Σ s x = target` a solution with every integer `x` in its range, where each `x` is the difference of two
//! loop indices. [`solve`] answers it without listing the elements, so what it holds is a few numbers per loop
//! whatever the loops' lengths. Its time depends on how the strides relate, not on how many elements move: it
//! tries one value per unknown, or two, where each stride is longer than all that the shorter ones reach
//! together, and goes straight to a value for the last two unknowns however they relate. Strides that
//! interleave beyond those two make it walk through loops, and the walks nest, one level for each further
//! interleaving stride: with loops of about `n` elements, up to about `n` steps for three such strides and `n^2`
//! for four. Nothing bounds that time for every recipe [`AieLinkRecipe::new`](crate::AieLinkRecipe::new)
//! accepts. The planner's recipes never walk: a contraction's drains have no strides but `1` and `N`, so each
//! equation has at most two unknowns, and every other region drains [`DmaWindow::whole`], which has one.
//!
//! Every window given here must lie inside a binding that [`AieBinding`](poot_npu_artifacts::AieBinding)
//! admits, whose byte length fits a `u64`. With four-byte elements, its offset, every element it moves and the
//! stride of every loop of more than one element are then below `2^62`. The arithmetic relies on that bound:
//! the congruence step of the search multiplies two numbers below a stride, which stays below `2^124` in an
//! `i128` and would overflow it for strides past about `2^63.5`.

use crate::DmaWindow;

/// One unknown of the equation: `x` in `min..=max`, counted `stride` times.
#[derive(Clone, Copy, Debug)]
struct Unknown {
    stride: i128,
    min: i128,
    max: i128,
}

/// An element that two of `windows` both move, or that one of them moves twice; `None` when every element is
/// moved at most once. Every window must lie inside an admitted binding, which puts its elements and the strides
/// that move it below `2^62` (see the module doc).
pub(crate) fn drained_twice(windows: &[DmaWindow]) -> Option<u64> {
    windows.iter().enumerate().find_map(|(index, window)| {
        repeated(window).or_else(|| {
            windows[..index]
                .iter()
                .find_map(|earlier| shared(earlier, window))
        })
    })
}

/// An element `window` moves twice.
fn repeated(window: &DmaWindow) -> Option<u64> {
    let loops: Vec<(u64, u64)> = window.loops().collect();
    // A loop that does not move, or two loops of one stride, repeat an element outright.
    for (index, &(_, stride)) in loops.iter().enumerate() {
        if stride == 0 {
            return Some(window.offset);
        }
        if loops[..index].iter().any(|&(_, other)| other == stride) {
            return Some(window.offset + stride);
        }
    }
    // Two index tuples differ last in some loop `k`: their difference is positive there, anything in the
    // loops before it, and zero after.
    (0..loops.len()).find_map(|k| {
        let unknowns: Vec<Unknown> = loops[..=k]
            .iter()
            .enumerate()
            .map(|(index, &(size, stride))| {
                let most = i128::from(size) - 1;
                Unknown {
                    stride: i128::from(stride),
                    min: if index == k { 1 } else { -most },
                    max: most,
                }
            })
            .collect();
        let difference = solve(&unknowns, 0)?;
        Some(element(window.offset, &unknowns, &difference))
    })
}

/// An element both `a` and `b` move, neither of which repeats one of its own.
fn shared(a: &DmaWindow, b: &DmaWindow) -> Option<u64> {
    // `a.offset + Σ i s = b.offset + Σ j t`. Loops of one stride merge into the difference `i - j`.
    let mut unknowns: Vec<Unknown> = Vec::new();
    for (size, stride) in a.loops() {
        unknowns.push(Unknown {
            stride: i128::from(stride),
            min: 0,
            max: i128::from(size) - 1,
        });
    }
    for (size, stride) in b.loops() {
        let (stride, most) = (i128::from(stride), i128::from(size) - 1);
        match unknowns.iter_mut().find(|u| u.stride == stride) {
            Some(both) => both.min -= most,
            None => unknowns.push(Unknown {
                stride,
                min: -most,
                max: 0,
            }),
        }
    }
    let apart = i128::from(b.offset) - i128::from(a.offset);
    let difference = solve(&unknowns, apart)?;
    Some(element(a.offset, &unknowns, &difference))
}

/// The element the first of two index tuples with these differences reaches from `offset`, taking each index
/// as small as the difference allows: the difference where it is positive, zero where it is not.
fn element(offset: u64, unknowns: &[Unknown], difference: &[i128]) -> u64 {
    let along: i128 = unknowns
        .iter()
        .zip(difference)
        .map(|(unknown, &x)| unknown.stride * x.max(0))
        .sum();
    u64::try_from(i128::from(offset) + along).expect("an element of a window inside its binding")
}

/// Values, one per unknown and each in its range, with `Σ stride x = target`. Every stride is positive.
fn solve(unknowns: &[Unknown], target: i128) -> Option<Vec<i128>> {
    // Search over `x - min`, which starts at zero, longest stride first.
    let mut order: Vec<usize> = (0..unknowns.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(unknowns[index].stride));
    let terms: Vec<(i128, i128)> = order
        .iter()
        .map(|&index| {
            let unknown = unknowns[index];
            (unknown.stride, unknown.max - unknown.min)
        })
        .collect();
    let shift: i128 = unknowns.iter().map(|u| u.stride * u.min).sum();
    let mut found = Vec::with_capacity(terms.len());
    if !search(&terms, target - shift, &mut found) {
        return None;
    }
    let mut values = vec![0; unknowns.len()];
    for (&index, above_min) in order.iter().zip(found) {
        values[index] = unknowns[index].min + above_min;
    }
    Some(values)
}

/// Push onto `found` a `u` in `0..=most` for each `(stride, most)` of `terms` with `Σ stride u = target`.
fn search(terms: &[(i128, i128)], target: i128, found: &mut Vec<i128>) -> bool {
    let Some((&(stride, most), rest)) = terms.split_first() else {
        return target == 0;
    };
    // The first unknown leaves the others something they can reach: at least nothing, at most all of them.
    let reach: i128 = rest.iter().map(|&(stride, most)| stride * most).sum();
    let low = (target - reach + stride - 1).div_euclid(stride).max(0);
    let high = target.div_euclid(stride).min(most);
    // And something they can add up to: a multiple of the divisor their strides share.
    let divisor = rest.iter().fold(0, |divisor, &(s, _)| gcd(divisor, s));
    let (first, step) = if divisor == 0 {
        (low, 1)
    } else {
        // `stride u ≡ target (mod divisor)`.
        let common = gcd(stride, divisor);
        if target % common != 0 {
            return false;
        }
        let modulus = divisor / common;
        let residue =
            (target / common).rem_euclid(modulus) * inverse(stride / common, modulus) % modulus;
        (low + (residue - low).rem_euclid(modulus), modulus)
    };
    let mut u = first;
    while u <= high {
        found.push(u);
        if search(rest, target - stride * u, found) {
            return true;
        }
        found.pop();
        u += step;
    }
    false
}

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The inverse of `a` modulo `modulus`, which share no divisor but one.
fn inverse(a: i128, modulus: i128) -> i128 {
    let (mut r, mut next_r) = (modulus, a.rem_euclid(modulus));
    let (mut t, mut next_t) = (0, 1);
    while next_r != 0 {
        let quotient = r / next_r;
        (r, next_r) = (next_r, r - quotient * next_r);
        (t, next_t) = (next_t, t - quotient * next_t);
    }
    t.rem_euclid(modulus)
}

#[cfg(test)]
mod tests;
