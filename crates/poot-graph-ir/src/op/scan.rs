//! The scan (linear recurrence) attributes and layout.

use super::{DType, ScanReason, ShapeError, TensorType, arity};

/// The recurrence a [`OpKind::Scan`](crate::OpKind::Scan) computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ScanFamily {
    /// The gated delta rule. Operands `[q, k, v, g, beta, s_in]`: `q`, `k`, `v` `[1,H,L,D]` (already at
    /// the value-head count, `q` unscaled), `g` and `beta` `[1,H,L,1]` (`g` log-domain), `s_in`
    /// `[1,H,D,D]`. Result `[1,H,L+D,D]`.
    DeltaRule,
    /// The Mamba2 SSD. Operands `[x, b, c, delta, a, d, h_in]`: `x` `[1,H,L,P]`, `b` and `c` `[1,H,L,N]`
    /// (already at the head count), `delta` `[1,H,L,1]`, `a` and `d` `[1,H,1,1]`, `h_in` `[1,H,N,P]`.
    /// Result `[1,H,L+N,P]`.
    Ssd,
    /// The Kimi delta rule: the delta rule with a decay per key channel. Operands `[q, k, v, g, beta, s_in]`:
    /// `q`, `k`, `v` `[1,H,L,D]` (`q` used as given, with no `1/sqrt(D)`), `g` `[1,H,L,D]` (log-domain: row `i`
    /// of the state decays by `exp(g[t, i])` before token `t`'s update), `beta` `[1,H,L,1]`, `s_in` `[1,H,D,D]`.
    /// Result `[1,H,L+D,D]`. Its reference definition is the token-by-token recurrence
    /// ([`crate::ops::scan_kda_packed`]).
    Kda,
}

impl ScanFamily {
    /// How many operands the family takes.
    pub const fn operands(self) -> usize {
        match self {
            Self::DeltaRule | Self::Kda => 6,
            Self::Ssd => 7,
        }
    }

    /// The operands with a sequence axis (axis 2, length `L`), a prefix of the operand list: a chunk window of
    /// the scan slices exactly these. The remaining operands are per-head parameters, then the carried state
    /// (always the last operand).
    #[cfg(any(test, feature = "test-support"))]
    pub const fn sequence_operands(self) -> std::ops::Range<usize> {
        match self {
            Self::DeltaRule | Self::Kda => 0..5,
            Self::Ssd => 0..4,
        }
    }

    /// A stable lowercase name, for plan labels and summaries.
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeltaRule => "delta_rule",
            Self::Kda => "kda",
            Self::Ssd => "ssd",
        }
    }
}

/// The attributes of [`OpKind::Scan`](crate::OpKind::Scan).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct ScanAttrs {
    /// Which recurrence the scan computes.
    pub family: ScanFamily,
    /// The chunk length (a power of two) of the reference decomposition. A device schedule is free to
    /// differ; the semantics do not depend on it beyond rounding.
    pub chunk: usize,
}

/// The row layout of a scan's packed result `[1, heads, len + state_rows, width]`: the sequence output
/// `y [1,heads,len,width]` first, then the carried state `s_out [1,heads,state_rows,width]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct ScanLayout {
    /// The head count `H`.
    pub heads: usize,
    /// The sequence length `L`.
    pub len: usize,
    /// The rows of the carried state per head.
    pub state_rows: usize,
    /// The head width, the last axis.
    pub width: usize,
}

impl ScanAttrs {
    /// The layout the operand types `ins` imply, or why they are not a scan of this family.
    pub fn layout(&self, ins: &[TensorType]) -> Result<ScanLayout, ShapeError> {
        let bad = ShapeError::Scan;
        arity(ins, self.family.operands())?;
        if ins.iter().any(|t| t.dtype != DType::F32) {
            return Err(bad(ScanReason::NotF32));
        }
        let first = &ins[0];
        if first.shape.len() != 4 || first.shape[0] != 1 {
            return Err(bad(ScanReason::LeadOperand {
                shape: first.shape.clone(),
            }));
        }
        let (h, l, w) = (first.shape[1], first.shape[2], first.shape[3]);
        if h == 0 || l == 0 || w == 0 || !self.chunk.is_power_of_two() {
            return Err(bad(ScanReason::Extents {
                shape: first.shape.clone(),
                chunk: self.chunk,
            }));
        }
        let (state_rows, expected): (usize, Vec<(&str, Vec<usize>)>) = match self.family {
            ScanFamily::DeltaRule => (
                w,
                vec![
                    ("k", vec![1, h, l, w]),
                    ("v", vec![1, h, l, w]),
                    ("g", vec![1, h, l, 1]),
                    ("beta", vec![1, h, l, 1]),
                    ("s_in", vec![1, h, w, w]),
                ],
            ),
            ScanFamily::Kda => (
                w,
                vec![
                    ("k", vec![1, h, l, w]),
                    ("v", vec![1, h, l, w]),
                    ("g", vec![1, h, l, w]),
                    ("beta", vec![1, h, l, 1]),
                    ("s_in", vec![1, h, w, w]),
                ],
            ),
            ScanFamily::Ssd => {
                let n = ins[1].shape.get(3).copied().unwrap_or(0);
                (
                    n,
                    vec![
                        ("b", vec![1, h, l, n]),
                        ("c", vec![1, h, l, n]),
                        ("delta", vec![1, h, l, 1]),
                        ("a", vec![1, h, 1, 1]),
                        ("d", vec![1, h, 1, 1]),
                        ("h_in", vec![1, h, n, w]),
                    ],
                )
            }
        };
        if state_rows == 0 {
            return Err(bad(ScanReason::NoStateRows));
        }
        for (i, (name, want)) in expected.into_iter().enumerate() {
            if ins[i + 1].shape != want {
                return Err(bad(ScanReason::Operand {
                    name,
                    want,
                    got: ins[i + 1].shape.clone(),
                }));
            }
        }
        Ok(ScanLayout {
            heads: h,
            len: l,
            state_rows,
            width: w,
        })
    }
}

impl ScanLayout {
    /// The packed result's shape.
    pub fn packed_shape(&self) -> Vec<usize> {
        vec![1, self.heads, self.len + self.state_rows, self.width]
    }

    /// The packed rows holding the sequence output `y`.
    pub fn y_rows(&self) -> std::ops::Range<usize> {
        0..self.len
    }

    /// The packed rows holding the carried state `s_out`.
    pub fn state_rows(&self) -> std::ops::Range<usize> {
        self.len..self.len + self.state_rows
    }
}
