//! The block top-k and stable-rank attributes and typing rules.

use super::{DType, ShapeError, TensorType, arity};

/// The attributes of [`OpKind::BlockTopK`](crate::OpKind::BlockTopK).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct BlockTopKAttrs {
    /// The positions each block covers.
    pub ratio: usize,
    /// The blocks kept per query.
    pub k: usize,
}

/// The attributes of [`OpKind::StableRank`](crate::OpKind::StableRank).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct StableRankAttrs {
    /// Whether a second operand, the eligibility, ranks the eligible elements before the ineligible ones.
    pub masked: bool,
    /// When `Some(k)`, the op also publishes the top-`k` sorted indices `[..leading, k]` (`I32`) as
    /// `SideOutput(0)`, matching `ArgTopK { k }` over the rank output.
    pub top_k: Option<usize>,
}

impl StableRankAttrs {
    /// Attributes without a fused top-`k` side output.
    pub const fn new(masked: bool) -> Self {
        Self {
            masked,
            top_k: None,
        }
    }

    /// Number of [`OpKind::SideOutput`](crate::OpKind::SideOutput) projections paired with this op.
    pub const fn side_output_count(&self) -> usize {
        self.top_k.is_some() as usize
    }

    /// Declared side-output types for operands `ins`.
    pub fn side_output_types(&self, ins: &[TensorType]) -> Result<Vec<TensorType>, ShapeError> {
        let primary = infer_stable_rank(ins, self)?;
        let Some(k) = self.top_k else {
            return Ok(Vec::new());
        };
        let mut shape = primary.shape;
        *shape.last_mut().expect("inferred rank has a last axis") = k;
        Ok(vec![TensorType::new(shape, DType::I32)])
    }

    /// Short display name for graph dumps.
    pub(super) fn base_name(&self) -> String {
        match self.top_k {
            None => format!("stable_rank masked={}", self.masked),
            Some(k) => format!("stable_rank masked={} top_k={k}", self.masked),
        }
    }
}

/// The two halves of a [`OpKind::BlockTopK`](crate::OpKind::BlockTopK) result `[R, 1, T, K + NB]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct BlockTopKLayout {
    /// Rows `R`.
    pub rows: usize,
    /// Queries per row `T`.
    pub tokens: usize,
    /// The blocks `NB` the scores rank.
    pub blocks: usize,
    /// The blocks kept `K`.
    pub k: usize,
}

impl BlockTopKLayout {
    /// The packed result's shape `[R, 1, T, K + NB]`.
    pub fn packed_shape(&self) -> Vec<usize> {
        vec![self.rows, 1, self.tokens, self.k + self.blocks]
    }

    /// The selected block ids' columns, `0..K`.
    pub fn ids(&self) -> std::ops::Range<usize> {
        0..self.k
    }

    /// The keep indicator's columns, `K..K + NB`.
    pub fn keep(&self) -> std::ops::Range<usize> {
        self.k..self.k + self.blocks
    }
}

impl BlockTopKAttrs {
    /// The layout `ins` (`[scores, pos]`) imply, or the typing error.
    pub fn layout(&self, ins: &[TensorType]) -> Result<BlockTopKLayout, ShapeError> {
        arity(ins, 2)?;
        let (scores, pos) = (&ins[0], &ins[1]);
        if scores.dtype != DType::F32 {
            return Err(ShapeError::DtypeOp {
                op: "BlockTopK",
                dtype: scores.dtype,
            });
        }
        if pos.dtype != DType::I32 {
            return Err(ShapeError::DtypeOp {
                op: "BlockTopK",
                dtype: pos.dtype,
            });
        }
        let &[rows, one, tokens, blocks] = scores.shape.as_slice() else {
            return Err(ShapeError::OperandRank {
                op: "BlockTopK",
                operand: "scores",
                expected: 4,
                actual: scores.shape.len(),
            });
        };
        if one != 1 {
            return Err(ShapeError::OperandDim {
                op: "BlockTopK",
                operand: "scores",
                dim: 1,
                expected: 1,
                actual: one,
            });
        }
        if pos.shape != [rows, tokens] {
            return Err(match pos.shape.as_slice() {
                &[r, t] => ShapeError::OperandDim {
                    op: "BlockTopK",
                    operand: "pos",
                    dim: usize::from(r == rows),
                    expected: if r == rows { tokens } else { rows },
                    actual: if r == rows { t } else { r },
                },
                other => ShapeError::OperandRank {
                    op: "BlockTopK",
                    operand: "pos",
                    expected: 2,
                    actual: other.len(),
                },
            });
        }
        if self.ratio == 0 || self.k == 0 || self.k > blocks {
            return Err(ShapeError::BlockTopK {
                ratio: self.ratio,
                k: self.k,
                blocks,
            });
        }
        Ok(BlockTopKLayout {
            rows,
            tokens,
            blocks,
            k: self.k,
        })
    }
}

/// The typing rule of `BlockTopK`: the packed I32 result of the layout the operands imply.
pub(super) fn infer_block_top_k(
    ins: &[TensorType],
    attrs: &BlockTopKAttrs,
) -> Result<TensorType, ShapeError> {
    Ok(TensorType::new(
        attrs.layout(ins)?.packed_shape(),
        DType::I32,
    ))
}

/// The typing rule of `StableRank`: the F32 rank of the scores, whose last axis holds at least one element,
/// beside an eligibility of the same type when masked.
pub(super) fn infer_stable_rank(
    ins: &[TensorType],
    attrs: &StableRankAttrs,
) -> Result<TensorType, ShapeError> {
    arity(ins, 1 + usize::from(attrs.masked))?;
    let scores = &ins[0];
    for operand in ins {
        if operand.dtype != DType::F32 {
            return Err(ShapeError::DtypeOp {
                op: "StableRank",
                dtype: operand.dtype,
            });
        }
    }
    let extent = match scores.shape.last() {
        None => {
            return Err(ShapeError::RankTooLow {
                op: "StableRank",
                operand: "scores",
                min: 1,
                actual: 0,
            });
        }
        Some(0) => return Err(ShapeError::StableRankNoExperts),
        Some(&e) => e,
    };
    if let Some(k) = attrs.top_k
        && k > extent
    {
        return Err(ShapeError::TopK { k, extent });
    }
    if let Some(eligible) = ins.get(1)
        && eligible.shape != scores.shape
    {
        return Err(ShapeError::StableRankEligibility {
            expected: scores.shape.clone(),
            actual: eligible.shape.clone(),
        });
    }
    Ok(scores.clone())
}
