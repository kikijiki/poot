//! POOT-1283: the loop-level overlap decision against listing every element. Model-free.

use std::collections::HashSet;

use super::drained_twice;
use crate::DmaWindow;

/// A fixed pseudo-random sequence (SplitMix64), so a failure reproduces.
struct Draw(u64);

impl Draw {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) % bound
    }

    fn window(&mut self, strides: u64) -> DmaWindow {
        DmaWindow {
            offset: self.below(12),
            sizes: std::array::from_fn(|_| 1 + self.below(4).saturating_sub(self.below(2))),
            strides: std::array::from_fn(|_| self.below(strides)),
        }
    }
}

/// Every element `window` moves, once per time it moves it.
fn elements(window: &DmaWindow) -> Vec<u64> {
    window.sizes.iter().zip(&window.strides).fold(
        vec![window.offset],
        |starts, (&size, &stride)| {
            starts
                .iter()
                .flat_map(|&start| (0..size).map(move |i| start + i * stride))
                .collect()
        },
    )
}

/// Over random sets of one to three windows of up to four loops, short strides (which collide and interleave)
/// and long ones (which mostly do not): an element is reported exactly when listing every element finds one
/// moved twice, and the one reported is one of those. Both answers occur often.
///
/// Mutation: in `search` try only the first candidate (`high.min(first)`); in `shared` drop the merge of
/// equal strides' ranges (`both.min -= most`).
#[test]
fn drains_meet_exactly_when_listing_their_elements_says_so() {
    let mut draw = Draw(0x1283);
    let (mut met, mut apart) = (0, 0);
    for case in 0..60_000 {
        let strides = [4, 12, 60][case % 3];
        let windows: Vec<DmaWindow> = (0..1 + draw.below(3))
            .map(|_| draw.window(strides))
            .collect();
        let mut seen = HashSet::new();
        let twice: HashSet<u64> = windows
            .iter()
            .flat_map(elements)
            .filter(|&element| !seen.insert(element))
            .collect();
        match drained_twice(&windows) {
            Some(element) => {
                assert!(
                    twice.contains(&element),
                    "case {case}: {element} is not moved twice by {windows:?}"
                );
                met += 1;
            }
            None => {
                assert!(
                    twice.is_empty(),
                    "case {case}: missed {twice:?} of {windows:?}"
                );
                apart += 1;
            }
        }
    }
    assert!(met > 5_000 && apart > 5_000, "{met} met, {apart} apart");
}

/// Loops of 2^40 whose strides interleave: with two unknowns the answer comes from the strides, not from
/// walking a loop. `3 i = 1 + 5 j` first holds at `i = 2`, `j = 1`; `4 i = 1 + 6 j` never does.
#[test]
fn two_interleaved_strides_of_any_length_are_decided_from_the_strides() {
    let column = |offset, stride| DmaWindow {
        offset,
        sizes: [1, 1, 1, 1 << 40],
        strides: [0, 0, 0, stride],
    };
    let element = drained_twice(&[column(0, 3), column(1, 5)]).expect("they meet");
    assert!(
        element.is_multiple_of(3) && element % 5 == 1,
        "{element} is in both"
    );
    assert_eq!(drained_twice(&[column(0, 4), column(1, 6)]), None);
}
