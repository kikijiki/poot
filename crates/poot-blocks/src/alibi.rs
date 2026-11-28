//! The per-head slopes of ALiBi (Press et al. 2022), the constant
//! [`ops::alibi_mask_from_pos`](poot_graph_ir::ops::alibi_mask_from_pos) scales a position's distance by.

use poot_graph_ir::{ComputedConst, ConstTable, TableConst};

/// The slope table of a model with `heads` attention heads, shape `[heads]`: `2^(-8 (i + 1) / n)` for `n`
/// the largest power of two not above `heads`, then the odd-indexed slopes of the `2n` series for the
/// remaining heads (BLOOM's and MPT's rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlibiSlopes {
    /// The model's attention head count.
    pub heads: usize,
}

impl AlibiSlopes {
    /// The table as a graph constant ([`poot_graph_ir::Builder::computed`]).
    pub fn constant(self) -> ComputedConst {
        ComputedConst::Table(TableConst::intern(self))
    }
}

fn series(n: usize) -> impl Iterator<Item = f32> {
    let start = 2f32.powf(-8.0 / n as f32);
    (0..n).map(move |i| start.powi(i as i32 + 1))
}

impl ConstTable for AlibiSlopes {
    fn shape(&self) -> Vec<usize> {
        vec![self.heads]
    }

    fn values(&self) -> Vec<f32> {
        let heads = self.heads;
        if heads == 0 {
            return Vec::new();
        }
        let below = if heads.is_power_of_two() {
            heads
        } else {
            heads.next_power_of_two() / 2
        };
        let mut slopes: Vec<f32> = series(below).collect();
        slopes.extend(series(2 * below).step_by(2).take(heads - below));
        slopes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ALiBi slopes of a power-of-two head count are `2^(-8 (i + 1) / n)`; a head count between
    /// powers takes the closest lower power's series, then every other slope of the doubled series
    /// (BLOOM's published rule, checked against hand-computed values).
    #[test]
    fn alibi_slopes_follow_the_published_series() {
        let slopes = |heads| AlibiSlopes { heads }.values();
        let close = |got: Vec<f32>, want: Vec<f64>| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!((f64::from(*g) - w).abs() < 1e-7, "{got:?} vs {want:?}");
            }
        };
        close(slopes(4), (1..=4).map(|i| 2f64.powi(-2 * i)).collect());
        close(slopes(8), (1..=8).map(|i| 2f64.powi(-i)).collect());
        let mut twelve: Vec<f64> = (1..=8).map(|i| 2f64.powi(-i)).collect();
        twelve.extend([0.5, 1.5, 2.5, 3.5].map(|e| 2f64.powf(-e)));
        close(slopes(12), twelve);
        assert_eq!(AlibiSlopes { heads: 12 }.constant().shape(), vec![12]);
    }
}
