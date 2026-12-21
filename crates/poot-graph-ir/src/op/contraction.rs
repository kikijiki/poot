//! Contraction rows, expert grouping, op classes and contraction heads.

use std::ops::Range;

use super::{DType, FusedRegion, LocalId, OpKind, OperandPrecision, PackedWeight, ShapeError};

/// Whether an [`OpKind`] is defined directly or by its decomposition into primitives (see
/// [`OpKind::class`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpClass {
    /// The oracle and every lowering define it directly.
    Primitive,
    /// Defined by [`crate::decompose::decompose`]: the oracle evaluates that decomposition. Pass-only
    /// composites are formed by `compile` passes from primitive chains, while bounded structural
    /// composites (such as `Scan` via [`crate::Builder::scan`]) are emitted directly by [`crate::Builder`].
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
            | OpKind::SiblingContraction { precision, .. }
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
            | OpKind::SiblingContraction { precision: p, .. }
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

/// The least siblings an [`OpKind::SiblingContraction`] contracts at once.
pub const MIN_SIBLINGS: usize = 2;

/// The most siblings an [`OpKind::SiblingContraction`] contracts at once.
pub const MAX_SIBLINGS: usize = 8;

/// The weight family shared by every sibling of an [`OpKind::SiblingContraction`].
///
/// Every sibling keeps its own resident weight buffer(s); no weights are concatenated.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum SiblingKind {
    /// Each sibling has one rank-2 `[N_i, K]` weight of arithmetic float dtype `weight` (`F32`, `F16` or `BF16`).
    Dense {
        /// The shared storage dtype of every sibling's weight.
        weight: DType,
    },
    /// Each sibling has its own [`PackedWeight`] descriptor and `descriptor.sources()` I8 byte carriers, all sharing
    /// one [`poot_quant::WeightFormat`], one contracting extent `K`, and [`ContractionRows::Blocks`]`(1)`.
    Packed {
        /// One descriptor per sibling, in sibling order `0..S`.
        descriptors: Vec<PackedWeight>,
    },
    /// Each sibling has its own expert-stacked [`PackedWeight`] descriptor and `descriptor.sources()` I8 byte
    /// carriers (`[experts, slab_bytes]`), all sharing one [`poot_quant::WeightFormat`], one contracting extent
    /// `K`, one `experts` count, and per-row expert ids `ids [M]` (`I32`) at operand `1 + weight_operands`.
    PackedIndexed {
        /// One descriptor per sibling, in sibling order `0..S`.
        descriptors: Vec<PackedWeight>,
        /// Number of experts stacked in every sibling's table; `ids[m]` indexes `0..experts`.
        experts: usize,
    },
}

impl SiblingKind {
    /// Total weight source operands across `siblings` siblings.
    pub fn weight_operands(&self, siblings: usize) -> usize {
        match self {
            Self::Dense { .. } => siblings,
            Self::Packed { descriptors } | Self::PackedIndexed { descriptors, .. } => {
                descriptors.iter().map(|d| d.sources().len()).sum()
            }
        }
    }

    /// Total head operands preceding epilogue extra inputs: `1 + weight_operands` (`[activation, W_0..]`)
    /// for `Dense`/`Packed`, and `2 + weight_operands` (`[activation, W_0.., ids]`) for `PackedIndexed`.
    pub fn head_operands(&self, siblings: usize) -> usize {
        let weights = self.weight_operands(siblings);
        match self {
            Self::Dense { .. } | Self::Packed { .. } => 1 + weights,
            Self::PackedIndexed { .. } => 2 + weights,
        }
    }

    /// Equation operand index of the per-row expert `ids` tensor for `PackedIndexed`, `None` otherwise.
    pub fn ids_operand(&self, siblings: usize) -> Option<usize> {
        match self {
            Self::PackedIndexed { .. } => Some(1 + self.weight_operands(siblings)),
            Self::Dense { .. } | Self::Packed { .. } => None,
        }
    }

    /// Equation operand range (`1..` after `activation` at `0`) holding sibling `sibling`'s weight source(s).
    pub fn sibling_weight_range(&self, siblings: usize, sibling: usize) -> Option<Range<usize>> {
        match self {
            Self::Dense { .. } => (sibling < siblings).then_some((1 + sibling)..(2 + sibling)),
            Self::Packed { descriptors } | Self::PackedIndexed { descriptors, .. } => {
                if descriptors.len() != siblings || sibling >= siblings {
                    return None;
                }
                let start = 1 + descriptors[..sibling]
                    .iter()
                    .map(|d| d.sources().len())
                    .sum::<usize>();
                let len = descriptors[sibling].sources().len();
                Some(start..(start + len))
            }
        }
    }
}

/// How an [`OpKind::SiblingContraction`] publishes or combines its `S` sibling contractions.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum SiblingOutput {
    /// `S` independent outputs of arbitrary `N_i`: sibling `0` is the equation's primary output (`eqn.out`), and
    /// siblings `1..S` are projected via [`OpKind::SideOutput`] (`index = i - 1`). Each sibling `i` optionally runs
    /// its own pointwise epilogue over `(sum_i, extras_i..)`.
    Separate {
        /// One optional pointwise epilogue per sibling, in sibling order `0..S`.
        epilogues: Vec<Option<FusedRegion>>,
    },
    /// `S` equal-`N` siblings computed in the same workgroup and combined in registers by `region` (locals `0..S`
    /// bound to the `S` sibling sums, locals `S..` bound to extra broadcastable leaves) into one F32 output (`0`
    /// [`OpKind::SideOutput`]s).
    Combined {
        /// Number of co-located equal-`N` siblings (`2..=8`).
        siblings: usize,
        /// Closed pointwise region combining locals `0..siblings` and any extra leaves `siblings..n_inputs`.
        region: FusedRegion,
    },
}

impl SiblingOutput {
    /// Number of sibling contractions `S`.
    pub fn siblings(&self) -> usize {
        match self {
            Self::Separate { epilogues } => epilogues.len(),
            Self::Combined { siblings, .. } => *siblings,
        }
    }

    /// Number of [`OpKind::SideOutput`] projections paired with this equation (`S - 1` for `Separate`, `0` for
    /// `Combined`).
    pub fn side_output_count(&self) -> usize {
        match self {
            Self::Separate { epilogues } => epilogues.len().saturating_sub(1),
            Self::Combined { .. } => 0,
        }
    }

    /// Number of trailing epilogue extra operands after `[activation, W_0.., ..., W_{S-1}..]`.
    pub fn extra_operands(&self) -> usize {
        match self {
            Self::Separate { epilogues } => epilogues
                .iter()
                .flatten()
                .map(|r| r.n_inputs.saturating_sub(1))
                .sum(),
            Self::Combined { siblings, region } => region.n_inputs.saturating_sub(*siblings),
        }
    }

    /// For `Separate`, the equation operand range of sibling `sibling`'s epilogue extras (`empty` when `None`),
    /// given `head_operands` ([`SiblingKind::head_operands`]).
    pub fn separate_extra_range(
        &self,
        head_operands: usize,
        sibling: usize,
    ) -> Option<Range<usize>> {
        let Self::Separate { epilogues } = self else {
            return None;
        };
        if sibling >= epilogues.len() {
            return None;
        }
        let mut start = head_operands;
        for region in epilogues[..sibling].iter().flatten() {
            start += region.n_inputs.saturating_sub(1);
        }
        let len = epilogues[sibling]
            .as_ref()
            .map_or(0, |region| region.n_inputs.saturating_sub(1));
        Some(start..(start + len))
    }

    /// Locate which epilogue region and region local an equation operand at `operand_index` feeds, given
    /// `head_operands` ([`SiblingKind::head_operands`]).
    ///
    /// For `Separate`, returns `(sibling_index, region, LocalId(1 + offset))`; for `Combined`, returns
    /// `(0, region, LocalId(siblings + offset))`. Returns `None` for the head operands.
    pub fn extra_input_at(
        &self,
        head_operands: usize,
        operand_index: usize,
    ) -> Option<(usize, &FusedRegion, LocalId)> {
        if operand_index < head_operands {
            return None;
        }
        match self {
            Self::Separate { epilogues } => {
                let mut cursor = head_operands;
                for (sibling, epilogue) in epilogues.iter().enumerate() {
                    let Some(region) = epilogue.as_ref() else {
                        continue;
                    };
                    let count = region.n_inputs.saturating_sub(1);
                    if operand_index < cursor + count {
                        return Some((sibling, region, LocalId::new(1 + (operand_index - cursor))));
                    }
                    cursor += count;
                }
                None
            }
            Self::Combined { siblings, region } => {
                let count = region.n_inputs.saturating_sub(*siblings);
                let offset = operand_index - head_operands;
                (offset < count).then(|| (0, region, LocalId::new(*siblings + offset)))
            }
        }
    }

    /// Mutably borrow the epilogue region at `region_index` (the sibling index for `Separate`, `0` for `Combined`).
    pub fn region_mut(&mut self, region_index: usize) -> Option<&mut FusedRegion> {
        match self {
            Self::Separate { epilogues } => epilogues.get_mut(region_index)?.as_mut(),
            Self::Combined { region, .. } => (region_index == 0).then_some(region),
        }
    }
}

#[cfg(test)]
mod tests {
    use poot_quant::{PackedWeight, WeightFormat};
    use poot_tensor::DType;

    use super::{MAX_SIBLINGS, OperandPrecision, SiblingKind, SiblingOutput};
    use crate::error::SideOutputReason;
    use crate::{
        Atom, Builder, EditError, ElementwiseBinOp, Eqn, FragmentDtype, FusedOp, FusedOperand,
        FusedRegion, FusedStep, GraphValidationError, LocalId, OpKind, ShapeError, TensorType,
        packed_source_constants,
    };

    fn combined_mul_region(siblings: usize) -> FusedRegion {
        FusedRegion {
            n_inputs: siblings,
            steps: vec![FusedStep {
                op: FusedOp::Binary(ElementwiseBinOp::Mul),
                inputs: vec![
                    FusedOperand::Local(LocalId::new(0)),
                    FusedOperand::Local(LocalId::new(1)),
                ],
            }],
            output: LocalId::new(siblings),
            pack: Vec::new(),
        }
    }

    #[test]
    fn sibling_contraction_infer_checks_precision_count_format_shape_and_region() {
        let act = TensorType::f32(vec![1, 256]);
        let w0 = TensorType::new(vec![64, 256], DType::BF16);
        let w1 = TensorType::new(vec![32, 256], DType::BF16);

        // Exact precision is required for decode GEMV sibling contractions.
        let narrowed = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
        };
        assert!(matches!(
            narrowed.infer(&[act.clone(), w0.clone(), w1.clone()]),
            Err(ShapeError::SiblingContractionPrecision { .. })
        ));

        // Sibling count must lie in 2..=8.
        for bad_count in [1usize, MAX_SIBLINGS + 1] {
            let op = OpKind::SiblingContraction {
                kind: SiblingKind::Dense {
                    weight: DType::BF16,
                },
                output: SiblingOutput::Separate {
                    epilogues: vec![None; bad_count],
                },
                precision: OperandPrecision::Exact,
            };
            let mut ins = vec![act.clone()];
            ins.extend((0..bad_count).map(|_| w0.clone()));
            assert!(matches!(
                op.infer(&ins),
                Err(ShapeError::SiblingContractionCount { siblings }) if siblings == bad_count
            ));
        }

        // Packed descriptor count must match sibling count, and formats must match.
        let q4 = PackedWeight::try_new(WeightFormat::Q4_K, [64, 256]).unwrap();
        let q6 = PackedWeight::try_new(WeightFormat::Q6_K, [64, 256]).unwrap();
        let mismatch_desc = OpKind::SiblingContraction {
            kind: SiblingKind::Packed {
                descriptors: vec![q4],
            },
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Exact,
        };
        assert!(matches!(
            mismatch_desc.infer(std::slice::from_ref(&act)),
            Err(ShapeError::SiblingContractionDescriptors {
                expected: 2,
                actual: 1
            })
        ));

        let mismatch_fmt = OpKind::SiblingContraction {
            kind: SiblingKind::Packed {
                descriptors: vec![q4, q6],
            },
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Exact,
        };
        let mut packed_ins = vec![act.clone()];
        for (i, d) in [q4, q6].into_iter().enumerate() {
            for (_, ty) in packed_source_constants(&format!("s{i}"), d) {
                packed_ins.push(ty);
            }
        }
        assert!(matches!(
            mismatch_fmt.infer(&packed_ins),
            Err(ShapeError::SiblingContractionFormat {
                expected_format: WeightFormat::Q4_K,
                actual_format: WeightFormat::Q6_K,
                ..
            })
        ));

        // M != 1 and unequal N in Combined mode both fail SiblingContractionShape.
        let prefill_act = TensorType::f32(vec![2, 256]);
        let valid_sep = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Exact,
        };
        assert!(matches!(
            valid_sep.infer(&[prefill_act, w0.clone(), w1.clone()]),
            Err(ShapeError::SiblingContractionShape { .. })
        ));

        let combined_op = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            output: SiblingOutput::Combined {
                siblings: 2,
                region: combined_mul_region(2),
            },
            precision: OperandPrecision::Exact,
        };
        assert!(matches!(
            combined_op.infer(&[act.clone(), w0.clone(), w1.clone()]),
            Err(ShapeError::SiblingContractionShape { .. })
        ));

        // Combined region must declare at least `siblings` inputs.
        let short_region = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            output: SiblingOutput::Combined {
                siblings: 2,
                region: FusedRegion {
                    n_inputs: 1,
                    steps: Vec::new(),
                    output: LocalId::new(0),
                    pack: Vec::new(),
                },
            },
            precision: OperandPrecision::Exact,
        };
        assert!(matches!(
            short_region.infer(&[act, w0.clone(), w0]),
            Err(ShapeError::SiblingContractionRegion { packed: false })
        ));
    }

    #[test]
    fn check_side_outputs_pairs_separate_siblings_and_refuses_combined_or_mismatched_sides() {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![1, 16])).unwrap();
        let w0 = b
            .constant("w0", TensorType::new(vec![32, 16], DType::BF16))
            .unwrap();
        let w1 = b
            .constant("w1", TensorType::new(vec![8, 16], DType::BF16))
            .unwrap();
        let mut plan = b.append_plan(0).unwrap();
        let s0 = plan
            .equation(
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense {
                        weight: DType::BF16,
                    },
                    output: SiblingOutput::Separate {
                        epilogues: vec![None, None],
                    },
                    precision: OperandPrecision::Exact,
                },
                vec![
                    Atom::Value(x.id()),
                    Atom::Value(w0.id()),
                    Atom::Value(w1.id()),
                ],
            )
            .unwrap();
        let s1 = plan
            .equation(
                OpKind::SideOutput {
                    index: 0,
                    ty: TensorType::f32(vec![1, 8]),
                },
                vec![Atom::Value(s0.id())],
            )
            .unwrap();
        let sum = plan
            .equation(
                OpKind::Reduce {
                    op: crate::RedOp::Sum,
                    axis: 1,
                    keepdim: false,
                },
                vec![Atom::Value(s0.id())],
            )
            .unwrap();
        let sum1 = plan
            .equation(
                OpKind::Reduce {
                    op: crate::RedOp::Sum,
                    axis: 1,
                    keepdim: false,
                },
                vec![Atom::Value(s1.id())],
            )
            .unwrap();
        let total = plan
            .equation(
                OpKind::Binary(ElementwiseBinOp::Add),
                vec![Atom::Value(sum.id()), Atom::Value(sum1.id())],
            )
            .unwrap();
        plan.declare_result(total).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let out = b.commit_append(&mut prepared).unwrap();
        let g = b.finish(out).unwrap();

        // Out-of-range side index on Separate (only 1 side output exists for 2 siblings).
        let mut edit = g.edit();
        edit.eqn_mut(1).op = OpKind::SideOutput {
            index: 1,
            ty: TensorType::f32(vec![1, 8]),
        };
        assert!(matches!(
            edit.commit(),
            Err(EditError::Invalid(
                GraphValidationError::SideOutputPairing {
                    reason: SideOutputReason::NoSuchSideOutput { index: 1, sides: 1 },
                    ..
                }
            ))
        ));

        // Combined mode exposes 0 side outputs.
        let b2 = Builder::for_tests();
        let x2 = b2.constant("x", TensorType::f32(vec![1, 16])).unwrap();
        let wa = b2
            .constant("wa", TensorType::new(vec![16, 16], DType::BF16))
            .unwrap();
        let wb = b2
            .constant("wb", TensorType::new(vec![16, 16], DType::BF16))
            .unwrap();
        let mut plan2 = b2.append_plan(0).unwrap();
        let comb = plan2
            .equation(
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense {
                        weight: DType::BF16,
                    },
                    output: SiblingOutput::Combined {
                        siblings: 2,
                        region: combined_mul_region(2),
                    },
                    precision: OperandPrecision::Exact,
                },
                vec![
                    Atom::Value(x2.id()),
                    Atom::Value(wa.id()),
                    Atom::Value(wb.id()),
                ],
            )
            .unwrap();
        plan2.declare_result(comb).unwrap();
        let mut prep2 = b2.preflight_append(plan2).unwrap();
        let out2 = b2.commit_append(&mut prep2).unwrap();
        let g2 = b2.finish(out2).unwrap();

        let comb_id = g2.eqns()[0].out;
        let comb_layer = g2.eqns()[0].layer;
        let mut edit2 = g2.edit();
        let side_meta = edit2.values()[comb_id].clone();
        let side_val = edit2.push_value(side_meta);
        edit2.insert_eqn(
            1,
            Eqn {
                op: OpKind::SideOutput {
                    index: 0,
                    ty: TensorType::f32(vec![1, 16]),
                },
                inputs: vec![Atom::Value(comb_id)],
                out: side_val,
                layer: comb_layer,
            },
        );
        assert!(matches!(
            edit2.commit(),
            Err(EditError::Invalid(
                GraphValidationError::SideOutputPairing {
                    reason: SideOutputReason::NoSuchSideOutput { index: 0, sides: 0 },
                    ..
                }
            ))
        ));
    }
}
