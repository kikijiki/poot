//! Contraction rows, expert grouping, op classes and contraction heads.

use super::{DType, OpKind, OperandPrecision, PackedWeight, ShapeError};

/// Whether an [`OpKind`] is defined directly or by its decomposition into primitives (see
/// [`OpKind::class`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpClass {
    /// The oracle and every lowering define it directly.
    Primitive,
    /// Defined by [`crate::decompose::decompose`]: the oracle evaluates that decomposition. Today a
    /// `compile` pass forms every composite from the primitive chain its decomposition restates, and
    /// `Builder` has no method that emits one.
    Composite,
}

/// How a [`OpKind::PackedContraction`] pairs activation rows with weight rows.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ContractionRows {
    /// The weight's `out` axis is split into this many contiguous, equal-width blocks, each contracted only
    /// against its own activation block (Card 385). `Blocks(1)` is the ordinary dense contraction: the activation
    /// may be any rank ending in `K`, and operands are `[activation, carriers..]`.
    Blocks(usize),
    /// A stacked table of `experts` packed weights of one descriptor, output row `m` reading expert `ids[m]`:
    /// `out[m, n] = sum over k of x[m, k] * decode(expert ids[m], n, k)`. Operands are `[x [M, K], ids [M],
    /// carriers..]`, each carrier the expert-stacked, word-padded source `[experts, slab_bytes]`
    /// ([`crate::packed_source::packed_stack_source_type`]). An id outside `0..experts`, or not an integer, makes
    /// that row NaN (R-632-4), as for [`OpKind::IndexedMatMul`].
    Indexed {
        /// The number of experts stacked in the table; row ids index `0..experts`.
        experts: usize,
        /// How each row names its expert: the ids, or an [`OpKind::ExpertGroup`] grouping of them.
        rows: ExpertRows,
    },
}

/// How the rows of an indexed contraction ([`OpKind::IndexedMatMul`], [`ContractionRows::Indexed`]) name the expert
/// they read: the operand after the activation (and, for a dense stack, the weight) is either the per-row ids or
/// their block-aligned grouping (POOT-1451).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ExpertRows {
    /// `ids [M]` (I32): row `m` reads expert `ids[m]`.
    #[default]
    PerRow,
    /// An [`OpKind::ExpertGroup`] value of the same `experts` and `block`: row `r` reads the expert of the tile its
    /// padded position is in, and the result is in row order ([`ExpertGrouping`] has the layout). A compile pass
    /// forms it for a contraction the planner tiles, so every tile reads one expert's weight.
    Grouped {
        /// The positions of one tile: the output tile rows of the contraction's tiling.
        block: usize,
    },
}

impl ExpertRows {
    /// The length of the expert operand of `rows` rows over `experts` experts: `rows` ids, or the grouping's words.
    ///
    /// # Errors
    /// [`ShapeError::ExpertGroup`] for a zero block.
    pub(crate) fn operand_len(self, rows: usize, experts: usize) -> Result<usize, ShapeError> {
        match self {
            Self::PerRow => Ok(rows),
            Self::Grouped { block: 0 } => Err(ShapeError::ExpertGroup {
                experts,
                block: 0,
                ids: vec![rows],
            }),
            Self::Grouped { block } => Ok(ExpertGrouping {
                rows,
                experts,
                block,
            }
            .len()),
        }
    }

    /// The suffix an op's dump carries: none for per-row ids (the op's name says it all), ` grouped block=B`.
    pub fn label(self) -> String {
        match self {
            Self::PerRow => String::new(),
            Self::Grouped { block } => format!(" grouped block={block}"),
        }
    }
}

/// The layout of an [`OpKind::ExpertGroup`] value for `rows` rows over `experts` experts in tiles of `block`
/// positions: `positions()` words of padded order (the rows of each bucket in row order, bucket `experts` holding the
/// ids outside `0..experts`, each bucket's run padded with the sentinel `rows` to whole tiles, and every position past
/// the last run the sentinel), then `tiles()` words, tile `t`'s bucket (`experts` for the invalid bucket and the
/// empty tiles at the end).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertGrouping {
    /// The rows grouped, `M`.
    pub rows: usize,
    /// The expert count `E`; `E + 1` buckets.
    pub experts: usize,
    /// Positions per tile.
    pub block: usize,
}

impl ExpertGrouping {
    /// The most tiles any ids can fill: each of at most `min(experts + 1, rows)` non-empty buckets pads at most
    /// `block - 1` positions, and the padded total is a whole number of tiles.
    pub const fn tiles(self) -> usize {
        if self.block == 0 {
            return 0;
        }
        let buckets = if self.experts + 1 < self.rows {
            self.experts + 1
        } else {
            self.rows
        };
        (self.rows + buckets * (self.block - 1)) / self.block
    }

    /// The padded positions, `tiles() * block`.
    pub const fn positions(self) -> usize {
        self.tiles() * self.block
    }

    /// The words of the value: the padded order, then the tile buckets.
    pub const fn len(self) -> usize {
        self.positions() + self.tiles()
    }

    /// Whether the value has no words (no rows).
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

impl ContractionRows {
    /// A stacked table of `experts` whose rows name their experts by per-row ids.
    pub const fn per_row(experts: usize) -> Self {
        Self::Indexed {
            experts,
            rows: ExpertRows::PerRow,
        }
    }

    /// The operands before the carriers: the activation, and the row ids for an indexed table.
    pub const fn leading_operands(self) -> usize {
        match self {
            Self::Blocks(_) => 1,
            Self::Indexed { .. } => 2,
        }
    }

    /// The block count of a block-diagonal contraction, `None` for an indexed one.
    pub const fn blocks(self) -> Option<usize> {
        match self {
            Self::Blocks(blocks) => Some(blocks),
            Self::Indexed { .. } => None,
        }
    }
}

impl OpKind {
    /// Whether this is a matmul over exact operands: the form every tracer emits and every pattern pass
    /// recognizes.
    pub const fn is_plain_matmul(&self) -> bool {
        matches!(
            self,
            OpKind::MatMul {
                precision: OperandPrecision::Exact,
            }
        )
    }

    /// A matmul over exact operands, which stores A's dtype.
    pub const fn matmul() -> Self {
        OpKind::MatMul {
            precision: OperandPrecision::Exact,
        }
    }

    /// A dense contraction over exact operands.
    pub const fn dense_contraction(weight: DType) -> Self {
        OpKind::DenseContraction {
            weight,
            precision: OperandPrecision::Exact,
        }
    }

    /// A grouped dense contraction over exact operands.
    #[cfg(any(test, feature = "test-support"))]
    pub const fn grouped_dense_contraction(weight: DType, groups: usize) -> Self {
        OpKind::GroupedDenseContraction {
            weight,
            groups,
            precision: OperandPrecision::Exact,
        }
    }

    /// A packed contraction over exact operands.
    pub const fn packed_contraction(descriptor: PackedWeight, rows: ContractionRows) -> Self {
        OpKind::PackedContraction {
            descriptor,
            rows,
            precision: OperandPrecision::Exact,
        }
    }

    /// An indexed matmul over exact operands.
    pub const fn indexed_matmul() -> Self {
        OpKind::IndexedMatMul {
            rows: ExpertRows::PerRow,
            precision: OperandPrecision::Exact,
        }
    }

    /// How this op reads its two float operands: `Some` for every op that carries an [`OperandPrecision`] (the
    /// matmul and contraction family, attention, and a contraction epilogue through its head), `None` for the rest.
    pub fn operand_precision(&self) -> Option<OperandPrecision> {
        match self {
            OpKind::MatMul { precision, .. }
            | OpKind::PackedContraction { precision, .. }
            | OpKind::DenseContraction { precision, .. }
            | OpKind::GroupedDenseContraction { precision, .. }
            | OpKind::IndexedMatMul { precision, .. } => Some(*precision),
            OpKind::ContractionEpilogue { head, .. } => Some(head.precision()),
            OpKind::Attention(attrs) => Some(attrs.precision),
            OpKind::SelectedAttention(attrs) => Some(attrs.precision),
            _ => None,
        }
    }

    /// This op reading its operands as `precision` says; the op unchanged when it carries none.
    #[must_use]
    pub fn with_operand_precision(&self, precision: OperandPrecision) -> Self {
        let mut op = self.clone();
        match &mut op {
            OpKind::MatMul { precision: p, .. }
            | OpKind::PackedContraction { precision: p, .. }
            | OpKind::DenseContraction { precision: p, .. }
            | OpKind::GroupedDenseContraction { precision: p, .. }
            | OpKind::IndexedMatMul { precision: p, .. } => *p = precision,
            OpKind::ContractionEpilogue { head, .. } => *head = head.with_precision(precision),
            OpKind::Attention(attrs) => attrs.precision = precision,
            OpKind::SelectedAttention(attrs) => attrs.precision = precision,
            _ => {}
        }
        op
    }
}

/// The contraction an [`OpKind::ContractionEpilogue`] runs before its pointwise region: the heads the planner
/// lowers with an epilogue. Each names the primitive op whose result local 0 of the region reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ContractionHead {
    /// [`OpKind::MatMul`] over `A[.., M, K]` and `B[.., K, N]`.
    MatMul {
        /// How the two operands are read.
        precision: OperandPrecision,
    },
    /// [`OpKind::DenseContraction`] over an activation and a `[N, K]` weight of dtype `weight`.
    Dense {
        /// The weight's storage dtype, an arithmetic float.
        weight: DType,
        /// How the activation and the weight are read.
        precision: OperandPrecision,
    },
    /// [`OpKind::PackedContraction`] over an f32 activation and the carriers of the packed weight
    /// `descriptor`, its rows selected as `rows` says. Its result is f32, so the head applies no
    /// narrowing before the region reads it.
    Packed {
        /// The packed weight the activation is contracted against.
        descriptor: PackedWeight,
        /// How activation rows meet weight rows.
        rows: ContractionRows,
        /// How the activation and the decoded weight are read.
        precision: OperandPrecision,
    },
    /// [`OpKind::IndexedMatMul`] over an activation `x [M, K]`, a stacked weight `W [E, K, N]` and the per-row
    /// expert ids `idx [M]`: a routed expert matmul followed by its gate weighting.
    Indexed {
        /// How each row names its expert.
        rows: ExpertRows,
        /// How the activation and the weight are read.
        precision: OperandPrecision,
    },
}

impl ContractionHead {
    /// The number of operands the head reads: its activation and its weight, which for a packed weight is one
    /// carrier per source role of its descriptor, and for an indexed head the weight and the row ids.
    pub fn operands(self) -> usize {
        match self {
            Self::MatMul { .. } | Self::Dense { .. } => 2,
            Self::Indexed { .. } => 3,
            Self::Packed {
                descriptor, rows, ..
            } => rows.leading_operands() + descriptor.sources().len(),
        }
    }

    /// The primitive op that computes the head's result.
    pub fn op(self) -> OpKind {
        match self {
            Self::MatMul { precision } => OpKind::matmul().with_operand_precision(precision),
            Self::Dense { weight, precision } => OpKind::DenseContraction { weight, precision },
            Self::Indexed { rows, precision } => OpKind::IndexedMatMul { rows, precision },
            Self::Packed {
                descriptor,
                rows,
                precision,
            } => OpKind::PackedContraction {
                descriptor,
                rows,
                precision,
            },
        }
    }

    /// How the head reads its operands.
    pub const fn precision(self) -> OperandPrecision {
        match self {
            Self::MatMul { precision }
            | Self::Dense { precision, .. }
            | Self::Packed { precision, .. }
            | Self::Indexed { precision, .. } => precision,
        }
    }

    /// The head reading its operands as `precision` says.
    #[must_use]
    pub(crate) const fn with_precision(self, precision: OperandPrecision) -> Self {
        match self {
            Self::MatMul { .. } => Self::MatMul { precision },
            Self::Dense { weight, .. } => Self::Dense { weight, precision },
            Self::Packed {
                descriptor, rows, ..
            } => Self::Packed {
                descriptor,
                rows,
                precision,
            },
            Self::Indexed { rows, .. } => Self::Indexed { rows, precision },
        }
    }
}
