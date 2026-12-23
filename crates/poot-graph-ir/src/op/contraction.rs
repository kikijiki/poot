//! Contraction rows, expert grouping, op classes and contraction heads.

use std::ops::Range;

use super::{
    DType, FusedRegion, LocalId, OpKind, OperandPrecision, PackedWeight, RowRegion, ShapeError,
    TensorType, arity, infer_dense_contraction, infer_packed_contraction, reject_i32_region,
};
use crate::precision::ActivationQuant;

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
/// their block-aligned grouping (POOT-1451), optionally with each activation row repeated `divisor >= 2` times
/// along the routed row axis (`m` reads `x[m / divisor, :]`, POOT-1782).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ExpertRows {
    /// `ids [M]` (I32): row `m` reads `x[m, :]` and expert `ids[m]`.
    #[default]
    PerRow,
    /// An [`OpKind::ExpertGroup`] value of the same `experts` and `block`: row `r` reads `x[r, :]` and the expert
    /// of the tile its padded position is in, and the result is in row order ([`ExpertGrouping`] has the layout).
    /// A compile pass forms it for a contraction the planner tiles, so every tile reads one expert's weight.
    Grouped {
        /// The positions of one tile: the output tile rows of the contraction's tiling.
        block: usize,
    },
    /// `ids [M]` (I32) with repeated activation rows (`x [T, K]`, `M = T * divisor`, `divisor >= 2`):
    /// routed row `m` reads `x[m / divisor, :]` and expert `ids[m]`.
    PerRowRepeated {
        /// Number of consecutive routed rows that read each activation row (`>= 2`).
        divisor: usize,
    },
    /// Block-aligned grouping of `M = T * divisor` routed rows (`x [T, K]`, `divisor >= 2`) in tiles of `block`
    /// positions: routed row `m` reads `x[m / divisor, :]` and the expert of its tile.
    GroupedRepeated {
        /// The positions of one tile: the output tile rows of the contraction's tiling.
        block: usize,
        /// Number of consecutive routed rows that read each activation row (`>= 2`).
        divisor: usize,
    },
}

impl ExpertRows {
    /// Number of consecutive routed output rows reading each activation row (`1` for `PerRow`/`Grouped`,
    /// `divisor` for `PerRowRepeated`/`GroupedRepeated`).
    pub const fn row_divisor(self) -> usize {
        match self {
            Self::PerRow | Self::Grouped { .. } => 1,
            Self::PerRowRepeated { divisor } | Self::GroupedRepeated { divisor, .. } => divisor,
        }
    }

    /// Whether rows are indexed directly by per-row expert ids (not yet grouped into tiles).
    pub const fn is_per_row(self) -> bool {
        matches!(self, Self::PerRow | Self::PerRowRepeated { .. })
    }

    /// Tile block height when rows are grouped by expert, `None` for per-row ids.
    pub const fn grouped_block(self) -> Option<usize> {
        match self {
            Self::Grouped { block } | Self::GroupedRepeated { block, .. } => Some(block),
            Self::PerRow | Self::PerRowRepeated { .. } => None,
        }
    }

    /// Return this row mode with activation repeat `divisor` (`1` normalizes to `PerRow`/`Grouped`).
    #[must_use]
    pub const fn with_divisor(self, divisor: usize) -> Self {
        match (self, divisor) {
            (Self::PerRow | Self::PerRowRepeated { .. }, 1) => Self::PerRow,
            (Self::PerRow | Self::PerRowRepeated { .. }, divisor) => {
                Self::PerRowRepeated { divisor }
            }
            (Self::Grouped { block } | Self::GroupedRepeated { block, .. }, 1) => {
                Self::Grouped { block }
            }
            (Self::Grouped { block } | Self::GroupedRepeated { block, .. }, divisor) => {
                Self::GroupedRepeated { block, divisor }
            }
        }
    }

    /// Return this row mode grouped into tiles of `block` positions, preserving any repeat divisor.
    #[must_use]
    pub const fn with_grouped(self, block: usize) -> Self {
        match self {
            Self::PerRow | Self::Grouped { .. } => Self::Grouped { block },
            Self::PerRowRepeated { divisor } | Self::GroupedRepeated { divisor, .. } => {
                Self::GroupedRepeated { block, divisor }
            }
        }
    }

    /// Routed output row count `M` from activation row count `T`: `T` when unrepeated, or `T * divisor` when
    /// repeated (`divisor >= 2` without overflow).
    ///
    /// # Errors
    /// [`ShapeError::ExpertRowDivisor`] when a repeated variant carries `divisor < 2` or `T * divisor` overflows.
    pub fn routed_rows(self, act_rows: usize) -> Result<usize, ShapeError> {
        match self {
            Self::PerRow | Self::Grouped { .. } => Ok(act_rows),
            Self::PerRowRepeated { divisor } | Self::GroupedRepeated { divisor, .. } => {
                if divisor < 2 {
                    return Err(ShapeError::ExpertRowDivisor { act_rows, divisor });
                }
                act_rows
                    .checked_mul(divisor)
                    .ok_or(ShapeError::ExpertRowDivisor { act_rows, divisor })
            }
        }
    }

    /// The length of the expert operand of `rows` rows over `experts` experts: `rows` ids, or the grouping's words.
    ///
    /// # Errors
    /// [`ShapeError::ExpertGroup`] for a zero block.
    pub(crate) fn operand_len(self, rows: usize, experts: usize) -> Result<usize, ShapeError> {
        match self {
            Self::PerRow | Self::PerRowRepeated { .. } => Ok(rows),
            Self::Grouped { block: 0 } | Self::GroupedRepeated { block: 0, .. } => {
                Err(ShapeError::ExpertGroup {
                    experts,
                    block: 0,
                    ids: vec![rows],
                })
            }
            Self::Grouped { block } | Self::GroupedRepeated { block, .. } => Ok(ExpertGrouping {
                rows,
                experts,
                block,
            }
            .len()),
        }
    }

    /// The suffix an op's dump carries: none for per-row ids (the op's name says it all), ` grouped block=B`,
    /// or ` repeat=R`.
    pub fn label(self) -> String {
        match self {
            Self::PerRow => String::new(),
            Self::Grouped { block } => format!(" grouped block={block}"),
            Self::PerRowRepeated { divisor } => format!(" repeat={divisor}"),
            Self::GroupedRepeated { block, divisor } => {
                format!(" grouped block={block} repeat={divisor}")
            }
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

/// Validate a single-row [`RowRegion`] prologue attached to a contraction and infer its virtual `M == 1`
/// activation type (`F32`, rank >= 1, last extent `K > 0`, `numel == K`, empty `side_outputs`, exact precision).
fn infer_prologue_activation(
    ins: &[TensorType],
    pro: &RowRegion,
    precision: OperandPrecision,
    op_name: &'static str,
) -> Result<TensorType, ShapeError> {
    if matches!(precision, OperandPrecision::QuantizedActivation(_)) {
        return Err(ShapeError::PrecisionOp {
            op: op_name,
            precision,
        });
    }
    if !precision.is_exact() {
        return Err(ShapeError::PrecisionOp {
            op: op_name,
            precision,
        });
    }
    if !pro.side_outputs.is_empty() || pro.n_inputs == 0 || ins.len() < pro.n_inputs {
        return Err(ShapeError::ContractionEpilogueRegion { packed: false });
    }
    let out = reject_i32_region(op_name, pro.infer(&ins[..pro.n_inputs])?)?;
    if out.dtype != DType::F32 {
        return Err(ShapeError::DtypeOp {
            op: op_name,
            dtype: out.dtype,
        });
    }
    let Some(&k) = out.shape.last() else {
        return Err(ShapeError::ContractionEpilogueRegion { packed: false });
    };
    let numel = out
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .unwrap_or(0);
    if k == 0 || numel != k {
        return Err(ShapeError::ContractionEpilogueRegion { packed: false });
    }
    Ok(out)
}

/// [`OpKind::ContractionEpilogue`]: optional single-row prologue, then head over its operands, then the
/// pointwise region over the head's output shape.
pub(super) fn infer_contraction_epilogue(
    ins: &[TensorType],
    head: &ContractionHead,
    prologue: Option<&RowRegion>,
    region: &FusedRegion,
) -> Result<TensorType, ShapeError> {
    let pro_ops = ContractionHead::prologue_operands(prologue);
    let head_operands = pro_ops + head.operands() - 1;
    arity(ins, head_operands + region.n_inputs.saturating_sub(1))?;
    if !region.pack.is_empty() || !region.reads_input(LocalId::new(0)) {
        return Err(ShapeError::ContractionEpilogueRegion {
            packed: !region.pack.is_empty(),
        });
    }
    let head_ty = match prologue {
        None => head.op().infer(&ins[..head_operands])?,
        Some(pro) => {
            if matches!(head, ContractionHead::Indexed { .. }) {
                return Err(ShapeError::ContractionEpilogueRegion { packed: false });
            }
            let act_ty =
                infer_prologue_activation(ins, pro, head.precision(), "ContractionEpilogue")?;
            let mut virtual_head = Vec::with_capacity(head.operands());
            virtual_head.push(act_ty);
            virtual_head.extend_from_slice(&ins[pro_ops..head_operands]);
            head.op().infer(&virtual_head)?
        }
    };
    let mut region_ins = vec![head_ty.clone()];
    region_ins.extend_from_slice(&ins[head_operands..]);
    let out = region.infer(&region_ins)?;
    if out.shape != head_ty.shape {
        return Err(ShapeError::EpilogueShape {
            head: head_ty.shape,
            region: out.shape,
        });
    }
    Ok(out)
}

/// Infer all output types of a [`OpKind::SiblingContraction`]: `[out_0, out_1, .., out_{S-1}]` for
/// [`SiblingOutput::Separate`] and `[out]` for [`SiblingOutput::Combined`].
pub(crate) fn sibling_output_types(
    ins: &[TensorType],
    kind: &SiblingKind,
    prologue: Option<&RowRegion>,
    output: &SiblingOutput,
    precision: &OperandPrecision,
) -> Result<Vec<TensorType>, ShapeError> {
    let is_grouped_indexed = matches!(
        kind,
        SiblingKind::PackedIndexed { rows, .. } if rows.grouped_block().is_some()
    );
    let allows_tiled_separate = prologue.is_none()
        && matches!(output, SiblingOutput::Separate { .. })
        && (matches!(kind, SiblingKind::Dense { .. } | SiblingKind::Packed { .. })
            || is_grouped_indexed);
    let allows_tiled_combined = prologue.is_none()
        && matches!(output, SiblingOutput::Combined { .. })
        && is_grouped_indexed;
    let precision_ok = precision.is_exact()
        || (prologue.is_none()
            && matches!(
                (kind, precision),
                (
                    SiblingKind::Packed { .. },
                    OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                )
            ))
        || ((allows_tiled_separate || allows_tiled_combined)
            && matches!(precision, OperandPrecision::Narrow(_)));
    if !precision_ok {
        return Err(ShapeError::SiblingContractionPrecision { actual: *precision });
    }
    let siblings = output.siblings();
    if !(MIN_SIBLINGS..=MAX_SIBLINGS).contains(&siblings) {
        return Err(ShapeError::SiblingContractionCount { siblings });
    }
    if let SiblingKind::Packed { descriptors } | SiblingKind::PackedIndexed { descriptors, .. } =
        kind
    {
        if descriptors.len() != siblings {
            return Err(ShapeError::SiblingContractionDescriptors {
                expected: siblings,
                actual: descriptors.len(),
            });
        }
        let first_format = descriptors[0].format();
        let first_k = descriptors[0].shape()[1];
        for desc in &descriptors[1..] {
            if desc.format() != first_format || desc.shape()[1] != first_k {
                return Err(ShapeError::SiblingContractionFormat {
                    expected_format: first_format,
                    expected_k: first_k,
                    actual_format: desc.format(),
                    actual_k: desc.shape()[1],
                });
            }
        }
    }
    match output {
        SiblingOutput::Separate { epilogues } => {
            for region in epilogues.iter().flatten() {
                if region.n_inputs == 0
                    || !region.pack.is_empty()
                    || !region.reads_input(LocalId::new(0))
                {
                    return Err(ShapeError::SiblingContractionRegion {
                        packed: !region.pack.is_empty(),
                    });
                }
            }
        }
        SiblingOutput::Combined { siblings, region } => {
            if region.n_inputs < *siblings
                || !region.pack.is_empty()
                || !(0..*siblings).all(|s| region.reads_input(LocalId::new(s)))
            {
                return Err(ShapeError::SiblingContractionRegion {
                    packed: !region.pack.is_empty(),
                });
            }
        }
    }
    let pro_ops = ContractionHead::prologue_operands(prologue);
    let head_ops = kind.head_operands_with_prologue(siblings, prologue);
    let extra_ops = output.extra_operands();
    arity(ins, head_ops + extra_ops)?;

    let act_ty = match prologue {
        None => ins[0].clone(),
        Some(pro) => {
            if matches!(kind, SiblingKind::PackedIndexed { .. }) {
                return Err(ShapeError::SiblingContractionRegion { packed: false });
            }
            infer_prologue_activation(ins, pro, *precision, "SiblingContraction")?
        }
    };

    let mut head_tys = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let range = kind
            .sibling_weight_range_with_prologue(siblings, s, prologue)
            .ok_or(ShapeError::SiblingContractionCount { siblings })?;
        let head_ty = match kind {
            SiblingKind::Dense { weight } => {
                let pair = [act_ty.clone(), ins[range.start].clone()];
                infer_dense_contraction(&pair, weight, precision)?
            }
            SiblingKind::Packed { descriptors } => {
                let mut sub = Vec::with_capacity(1 + range.len());
                sub.push(act_ty.clone());
                sub.extend_from_slice(&ins[range]);
                infer_packed_contraction(
                    &sub,
                    &descriptors[s],
                    &ContractionRows::Blocks(1),
                    precision,
                )?
            }
            SiblingKind::PackedIndexed {
                descriptors,
                experts,
                rows,
            } => {
                let ids_pos = kind
                    .ids_operand_with_prologue(siblings, prologue)
                    .ok_or(ShapeError::SiblingContractionCount { siblings })?;
                let mut sub = Vec::with_capacity(2 + range.len());
                sub.push(act_ty.clone());
                sub.push(ins[ids_pos].clone());
                sub.extend_from_slice(&ins[range]);
                infer_packed_contraction(
                    &sub,
                    &descriptors[s],
                    &ContractionRows::Indexed {
                        experts: *experts,
                        rows: *rows,
                    },
                    precision,
                )?
            }
        };
        if !matches!(kind, SiblingKind::PackedIndexed { .. }) {
            let leading: usize = head_ty.shape[..head_ty.shape.len().saturating_sub(1)]
                .iter()
                .product();
            let admits_multi_row = allows_tiled_separate
                && !matches!(precision, OperandPrecision::QuantizedActivation(_));
            let shape_ok = if admits_multi_row {
                leading >= 1
            } else {
                leading == 1
            };
            if !shape_ok {
                let mut expected = vec![1; head_ty.shape.len().saturating_sub(1)];
                if let Some(&n) = head_ty.shape.last() {
                    expected.push(n);
                }
                return Err(ShapeError::SiblingContractionShape {
                    expected,
                    actual: head_ty.shape,
                });
            }
        }
        head_tys.push(head_ty);
    }

    let _ = pro_ops;
    match output {
        SiblingOutput::Separate { epilogues } => {
            let mut outs = Vec::with_capacity(siblings);
            for (s, (head_ty, epilogue)) in head_tys.into_iter().zip(epilogues).enumerate() {
                let out_ty = match epilogue {
                    None => head_ty,
                    Some(region) => {
                        let extra_range = output.separate_extra_range(head_ops, s).unwrap_or(0..0);
                        let mut region_ins = Vec::with_capacity(1 + extra_range.len());
                        region_ins.push(head_ty.clone());
                        region_ins.extend_from_slice(&ins[extra_range]);
                        let out = region.infer(&region_ins)?;
                        if out.shape != head_ty.shape {
                            return Err(ShapeError::EpilogueShape {
                                head: head_ty.shape,
                                region: out.shape,
                            });
                        }
                        let expected_dtype = region.narrowed_output().unwrap_or(DType::F32);
                        if out.dtype != expected_dtype {
                            return Err(ShapeError::DtypeOp {
                                op: "SiblingContraction",
                                dtype: out.dtype,
                            });
                        }
                        out
                    }
                };
                outs.push(out_ty);
            }
            Ok(outs)
        }
        SiblingOutput::Combined { region, .. } => {
            let first_shape = head_tys[0].shape.clone();
            for head_ty in &head_tys[1..] {
                if head_ty.shape != first_shape {
                    return Err(ShapeError::SiblingContractionShape {
                        expected: first_shape,
                        actual: head_ty.shape.clone(),
                    });
                }
            }
            let mut region_ins = head_tys;
            region_ins.extend_from_slice(&ins[head_ops..]);
            let out = region.infer(&region_ins)?;
            if out.shape != first_shape {
                return Err(ShapeError::EpilogueShape {
                    head: first_shape,
                    region: out.shape,
                });
            }
            let expected_dtype = if allows_tiled_combined {
                region.narrowed_output().unwrap_or(DType::F32)
            } else {
                DType::F32
            };
            if out.dtype != expected_dtype {
                return Err(ShapeError::DtypeOp {
                    op: "SiblingContraction",
                    dtype: out.dtype,
                });
            }
            Ok(vec![out])
        }
    }
}

/// [`OpKind::SiblingContraction`]: primary output type (`out_0` for `Separate`, combined output for `Combined`).
pub(super) fn infer_sibling_contraction(
    ins: &[TensorType],
    kind: &SiblingKind,
    prologue: Option<&RowRegion>,
    output: &SiblingOutput,
    precision: &OperandPrecision,
) -> Result<TensorType, ShapeError> {
    let mut outs = sibling_output_types(ins, kind, prologue, output, precision)?;
    Ok(outs.swap_remove(0))
}

impl ContractionHead {
    /// Number of leading operands consumed to produce the contraction's activation: `pro.n_inputs` when a
    /// single-row prologue is attached, or `1` for an ordinary activation operand.
    pub fn prologue_operands(prologue: Option<&RowRegion>) -> usize {
        prologue.map_or(1, |pro| pro.n_inputs)
    }

    /// The identity 0-step pointwise epilogue (`local 0 -> local 0`), used when attaching a workgroup prologue to a
    /// contraction that has no trailing pointwise chain.
    pub fn identity_epilogue() -> FusedRegion {
        FusedRegion {
            n_inputs: 1,
            steps: Vec::new(),
            output: LocalId::new(0),
            pack: Vec::new(),
        }
    }

    /// Whether `region` is the identity 0-step epilogue (`n_inputs == 1`, no steps, output local 0, no pack).
    pub fn is_identity_epilogue(region: &FusedRegion) -> bool {
        region.n_inputs == 1
            && region.steps.is_empty()
            && region.output == LocalId::new(0)
            && region.pack.is_empty()
    }

    /// Total head operands including any attached single-row `prologue`.
    pub fn operands_with_prologue(self, prologue: Option<&RowRegion>) -> usize {
        Self::prologue_operands(prologue) + self.operands() - 1
    }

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
    /// `K`, one `experts` count, and shared expert `ids` / [`OpKind::ExpertGroup`] grouping (`I32`) at operand
    /// `1 + weight_operands` interpreted according to `rows`.
    PackedIndexed {
        /// One descriptor per sibling, in sibling order `0..S`.
        descriptors: Vec<PackedWeight>,
        /// Number of experts stacked in every sibling's table; row ids index `0..experts`.
        experts: usize,
        /// How each row names its expert (`PerRow` / `PerRowRepeated` or block-aligned `Grouped` / `GroupedRepeated`).
        rows: ExpertRows,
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

    /// Total head operands preceding epilogue extra inputs, accounting for an optional `prologue`.
    pub fn head_operands_with_prologue(
        &self,
        siblings: usize,
        prologue: Option<&RowRegion>,
    ) -> usize {
        ContractionHead::prologue_operands(prologue) + self.head_operands(siblings) - 1
    }

    /// Equation operand index of the per-row expert `ids` tensor for `PackedIndexed`, accounting for `prologue`.
    pub fn ids_operand_with_prologue(
        &self,
        siblings: usize,
        prologue: Option<&RowRegion>,
    ) -> Option<usize> {
        let shift = ContractionHead::prologue_operands(prologue) - 1;
        self.ids_operand(siblings).map(|pos| pos + shift)
    }

    /// Equation operand range holding sibling `sibling`'s weight source(s), accounting for an optional `prologue`.
    pub fn sibling_weight_range_with_prologue(
        &self,
        siblings: usize,
        sibling: usize,
        prologue: Option<&RowRegion>,
    ) -> Option<Range<usize>> {
        let shift = ContractionHead::prologue_operands(prologue) - 1;
        self.sibling_weight_range(siblings, sibling)
            .map(|r| (r.start + shift)..(r.end + shift))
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

        // Separate Dense/Packed with prologue: None admits Narrow and M > 1.
        let narrowed_sep = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
        };
        assert_eq!(
            narrowed_sep.infer(&[act.clone(), w0.clone(), w1.clone()]),
            Ok(TensorType::f32(vec![1, 64]))
        );
        let prefill_act_f16 = TensorType::new(vec![8, 256], DType::F16);
        let narrowed_sep_f16 = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
        };
        assert_eq!(
            narrowed_sep_f16.infer(&[prefill_act_f16, w0.clone(), w1.clone()]),
            Ok(TensorType::f32(vec![8, 64]))
        );

        // Combined mode refuses Narrow precision.
        let narrowed_combined = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Combined {
                siblings: 2,
                region: combined_mul_region(2),
            },
            precision: OperandPrecision::Narrow(FragmentDtype::Bf16),
        };
        assert!(matches!(
            narrowed_combined.infer(&[act.clone(), w0.clone(), w0.clone()]),
            Err(ShapeError::SiblingContractionPrecision { .. })
        ));

        // Sibling count must lie in 2..=8.
        for bad_count in [1usize, MAX_SIBLINGS + 1] {
            let op = OpKind::SiblingContraction {
                kind: SiblingKind::Dense {
                    weight: DType::BF16,
                },
                prologue: None,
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
            prologue: None,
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
            prologue: None,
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

        // M > 1 succeeds for Separate Dense/Packed with prologue: None, while Combined refuses M > 1 and unequal N.
        let prefill_act = TensorType::f32(vec![2, 256]);
        let valid_sep = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Exact,
        };
        assert_eq!(
            valid_sep.infer(&[prefill_act.clone(), w0.clone(), w1.clone()]),
            Ok(TensorType::f32(vec![2, 64]))
        );

        let combined_op = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Combined {
                siblings: 2,
                region: combined_mul_region(2),
            },
            precision: OperandPrecision::Exact,
        };
        assert!(matches!(
            combined_op.infer(&[prefill_act, w0.clone(), w0.clone()]),
            Err(ShapeError::SiblingContractionShape { .. })
        ));
        assert!(matches!(
            combined_op.infer(&[act.clone(), w0.clone(), w1.clone()]),
            Err(ShapeError::SiblingContractionShape { .. })
        ));

        // Combined region must declare at least `siblings` inputs.
        let short_region = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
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
                    prologue: None,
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
                    prologue: None,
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

    #[test]
    fn sibling_contraction_separate_admits_narrow_m_gt_1_and_per_sibling_narrow_outputs() {
        let act = TensorType::new(vec![4, 256], DType::F16);
        let q4_0 = PackedWeight::try_new(WeightFormat::Q4_K, [64, 256]).unwrap();
        let q4_1 = PackedWeight::try_new(WeightFormat::Q4_K, [4, 256]).unwrap();
        let mut packed_ins = vec![act.clone()];
        for (i, d) in [q4_0, q4_1].into_iter().enumerate() {
            for (_, ty) in packed_source_constants(&format!("s{i}"), d) {
                packed_ins.push(ty);
            }
        }
        let packed_narrow = OpKind::SiblingContraction {
            kind: SiblingKind::Packed {
                descriptors: vec![q4_0, q4_1],
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
        };
        assert_eq!(
            packed_narrow.infer(&packed_ins),
            Ok(TensorType::f32(vec![4, 64]))
        );

        // PerRow PackedIndexed refuses Narrow.
        let indexed_narrow = OpKind::SiblingContraction {
            kind: SiblingKind::PackedIndexed {
                descriptors: vec![q4_0, q4_0],
                experts: 4,
                rows: super::ExpertRows::PerRow,
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
        };
        assert!(matches!(
            indexed_narrow.infer(&packed_ins),
            Err(ShapeError::SiblingContractionPrecision { .. })
        ));

        // prologue.is_some() refuses Narrow.
        let pro = crate::RowRegion {
            axis: 1,
            n_inputs: 1,
            steps: Vec::new(),
            output: LocalId::new(0),
            side_outputs: Vec::new(),
        };
        let pro_narrow = OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: Some(Box::new(pro)),
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: OperandPrecision::Narrow(FragmentDtype::F16),
        };
        assert!(matches!(
            pro_narrow.infer(&[
                TensorType::f32(vec![1, 256]),
                TensorType::new(vec![64, 256], DType::BF16),
                TensorType::new(vec![4, 256], DType::BF16),
            ]),
            Err(ShapeError::SiblingContractionPrecision { .. })
        ));

        // Per-sibling independent narrow output dtypes (F16 primary, F32 side 0, BF16 side 1).
        let b = Builder::for_tests();
        let x = b
            .constant("x", TensorType::new(vec![8, 16], DType::F16))
            .unwrap();
        let w0 = b
            .constant("w0", TensorType::new(vec![32, 16], DType::BF16))
            .unwrap();
        let w1 = b
            .constant("w1", TensorType::new(vec![4, 16], DType::BF16))
            .unwrap();
        let w2 = b
            .constant("w2", TensorType::new(vec![12, 16], DType::BF16))
            .unwrap();
        let narrow_to =
            |to: DType| crate::ContractionHead::identity_epilogue().narrowing_output(to);
        let mut plan = b.append_plan(0).unwrap();
        let s0 = plan
            .equation(
                OpKind::SiblingContraction {
                    kind: SiblingKind::Dense {
                        weight: DType::BF16,
                    },
                    prologue: None,
                    output: SiblingOutput::Separate {
                        epilogues: vec![
                            Some(narrow_to(DType::F16)),
                            None,
                            Some(narrow_to(DType::BF16)),
                        ],
                    },
                    precision: OperandPrecision::Narrow(FragmentDtype::F16),
                },
                vec![
                    Atom::Value(x.id()),
                    Atom::Value(w0.id()),
                    Atom::Value(w1.id()),
                    Atom::Value(w2.id()),
                ],
            )
            .unwrap();
        let s1 = plan
            .equation(
                OpKind::SideOutput {
                    index: 0,
                    ty: TensorType::f32(vec![8, 4]),
                },
                vec![Atom::Value(s0.id())],
            )
            .unwrap();
        let s2 = plan
            .equation(
                OpKind::SideOutput {
                    index: 1,
                    ty: TensorType::new(vec![8, 12], DType::BF16),
                },
                vec![Atom::Value(s0.id())],
            )
            .unwrap();
        let c0 = plan
            .equation(OpKind::Cast { to: DType::F32 }, vec![Atom::Value(s0.id())])
            .unwrap();
        let c2 = plan
            .equation(OpKind::Cast { to: DType::F32 }, vec![Atom::Value(s2.id())])
            .unwrap();
        let r0 = plan
            .equation(
                OpKind::Reduce {
                    op: crate::RedOp::Sum,
                    axis: 1,
                    keepdim: false,
                },
                vec![Atom::Value(c0.id())],
            )
            .unwrap();
        let r1 = plan
            .equation(
                OpKind::Reduce {
                    op: crate::RedOp::Sum,
                    axis: 1,
                    keepdim: false,
                },
                vec![Atom::Value(s1.id())],
            )
            .unwrap();
        let r2 = plan
            .equation(
                OpKind::Reduce {
                    op: crate::RedOp::Sum,
                    axis: 1,
                    keepdim: false,
                },
                vec![Atom::Value(c2.id())],
            )
            .unwrap();
        let sum01 = plan
            .equation(
                OpKind::Binary(ElementwiseBinOp::Add),
                vec![Atom::Value(r0.id()), Atom::Value(r1.id())],
            )
            .unwrap();
        let total = plan
            .equation(
                OpKind::Binary(ElementwiseBinOp::Add),
                vec![Atom::Value(sum01.id()), Atom::Value(r2.id())],
            )
            .unwrap();
        plan.declare_result(total).unwrap();
        let mut prep = b.preflight_append(plan).unwrap();
        let out = b.commit_append(&mut prep).unwrap();
        let g = b.finish(out).unwrap();
        assert_eq!(g.aval(s0.id()), &TensorType::new(vec![8, 32], DType::F16));
        assert_eq!(g.aval(s1.id()), &TensorType::f32(vec![8, 4]));
        assert_eq!(g.aval(s2.id()), &TensorType::new(vec![8, 12], DType::BF16));
    }
}
