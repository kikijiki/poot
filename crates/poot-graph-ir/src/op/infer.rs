//! Result-type inference: the one typing rule of each op.

// A typing rule reports a bad graph as a [`ShapeError`], never by panicking.
#![deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::ops::Range;

use crate::precision::{ActivationQuant, q8_1_row_words};
use poot_quant::{OperandStorage, ValueMap};

use super::{
    ContractionHead, ContractionRows, DType, DTypeClass, DTypeClassExt, ElementwiseBinOp,
    ElementwiseUnOp, ExpertGrouping, ExpertRows, FusedOp, FusedOperand, FusedRegion, FusedStep,
    LocalId, MAX_SIBLINGS, MIN_SIBLINGS, NonZeroU32, OpClass, OpKind, OperandPrecision, Operands,
    PackedWeight, RowStep, SampleRule, ScanAttrs, ShapeError, SiblingKind, SiblingOutput,
    TensorType, broadcast_shapes, infer_attention, infer_block_top_k, infer_selected_attention,
    infer_stable_rank, reject_i32_region,
};

/// Card 529 (R466-011): reject a `DTypeClass::StorageOnly` or `DTypeClass::Packed` operand of an
/// arithmetic op (`Unary`, `Binary`, `Reduce`). Only `Cast` and the movement ops, which never read a
/// value's bit pattern, admit those dtypes; `DTypeClass::Index` (I32) stays admitted here alongside
/// `DTypeClass::Arithmetic`, since these ops still need exact-integer arithmetic (position math, hash
/// bit ops).
pub(super) fn reject_non_arithmetic(op: &'static str, dtype: DType) -> Result<(), ShapeError> {
    match dtype.class() {
        DTypeClass::StorageOnly | DTypeClass::Packed => Err(ShapeError::DtypeOp { op, dtype }),
        DTypeClass::Arithmetic | DTypeClass::Index => Ok(()),
    }
}

/// The two-byte float a region step narrows to, if it is a `Cast` to one.
pub(super) fn narrowing_cast(op: FusedOp) -> Option<DType> {
    match op {
        FusedOp::Cast {
            to: to @ (DType::BF16 | DType::F16),
        } => Some(to),
        _ => None,
    }
}

/// Whether a contraction read at `precision` takes an activation of `dtype`: f32, or the fragment dtype of a
/// narrowed read (POOT-1448, POOT-1339: [`OperandPrecision::stored_activation`], a value the planner stores narrow
/// because every reader narrows it). `QuantizedActivation(_)` is packed-only and never admitted here.
pub(super) fn admits_activation(precision: OperandPrecision, dtype: DType) -> bool {
    !matches!(precision, OperandPrecision::QuantizedActivation(_))
        && (dtype == DType::F32 || precision.stored_activation() == Some(dtype))
}

/// Reject [`OperandPrecision::QuantizedActivation`] on non-packed ops (`MatMul`, `DenseContraction`,
/// `GroupedDenseContraction`, `IndexedMatMul`, `Attention`, `SelectedAttention`, and dense/matmul/indexed
/// `ContractionEpilogue` heads).
pub(super) fn reject_quantized_activation(
    op: &'static str,
    precision: OperandPrecision,
) -> Result<(), ShapeError> {
    if matches!(precision, OperandPrecision::QuantizedActivation(_)) {
        return Err(ShapeError::PrecisionOp { op, precision });
    }
    Ok(())
}

/// Card 529 (R466-010), POOT-725: reject an index-role operand (`Gather`'s index,
/// `ScatterUpdate`'s `slots`, `IndexedMatMul`'s and friends' `idx`, `DynamicUpdateSlice`'s runtime index)
/// that is not I32. I32 is the only index dtype.
pub(super) fn check_index_dtype(op: &'static str, dtype: DType) -> Result<(), ShapeError> {
    if dtype == DType::I32 {
        Ok(())
    } else {
        Err(ShapeError::DtypeOp { op, dtype })
    }
}

/// The positive table of `Cast` pairs: a conversion is a value-level definition between the graph's own
/// dtypes (the floats `F32`/`BF16`/`F16`, the exact integers `I32`/`I8` and the FP8 storage `E4M3FN`), so a
/// pair outside this table is not a cast at all, whatever a checkpoint can store. An integer converts to
/// the floats and to the integers, never to FP8; a half-width float or FP8 converts among the floats and
/// FP8, never to an integer; only `F32` converts to `I32` (the exact-integer path), and nothing converts
/// to `I8` from a float.
pub(super) fn cast_admitted(from: DType, to: DType) -> bool {
    use DType::{BF16, E4M3FN, F16, F32, I8, I32};
    match from {
        F32 => matches!(to, F32 | BF16 | F16 | I32 | E4M3FN),
        BF16 | F16 | E4M3FN => matches!(to, F32 | BF16 | F16 | E4M3FN),
        I32 | I8 => matches!(to, F32 | BF16 | F16 | I32 | I8),
        _ => false,
    }
}

/// The operands of an op that move or combine values of one dtype (`Concat`'s parts, `ScatterUpdate`'s base and
/// source rows, `DynamicUpdateSlice`'s operand and update, a `Binary` pair of values) must agree on it: the
/// result has one dtype, and a lowering reads every part as that dtype.
/// The dtype rule of a write into a carried buffer (`DynamicUpdateSlice`, `ScatterUpdate`): the written values
/// are the buffer's dtype, or f32 values a two-byte float buffer stores narrowed to its dtype (round to nearest
/// even), a narrow KV cache's new entries (POOT-1395). The narrowing is the write's own: one write, no
/// intermediate narrowed copy of the update.
pub(crate) fn stores_as(base: &TensorType, update: &TensorType) -> Result<(), ShapeError> {
    let narrowing = update.dtype == DType::F32 && matches!(base.dtype, DType::F16 | DType::BF16);
    if narrowing {
        Ok(())
    } else {
        check_same_dtype(base, update)
    }
}

pub(super) fn check_same_dtype(a: &TensorType, b: &TensorType) -> Result<(), ShapeError> {
    if a.dtype == b.dtype {
        Ok(())
    } else {
        Err(ShapeError::Dtype {
            a: a.clone(),
            b: b.clone(),
        })
    }
}

/// Card 623 (R466-011, SC-001): the closed set of `MatMul` operand-dtype pairings `infer` accepts. Not
/// strict equality: two passes deliberately build a genuinely mismatched F32-activation x BF16/F16-weight
/// `MatMul` on purpose, so this is a stated exception, not a gap. `poot_graph_plan`'s `fold_dense_contractions`
/// folds exactly that pair (behind a `Transpose`) into `DenseContraction` (its own `weight` dtype table is
/// `DenseContraction` weight dtype); the planner
/// refuses any mixed pair that is not folded that way by name (`Capability::DtypeLowering`): no pass
/// widens a weight with a Cast (POOT-1628). Every other pairing (F16 x BF16, I32 x
/// F32, a BF16 activation x F32 weight, two different storage/packed dtypes, ...) is rejected.
pub(super) fn matmul_operand_dtypes_allowed(a: DType, b: DType) -> bool {
    (a.class() == DTypeClass::Arithmetic && a == b)
        || (a == DType::F32 && matches!(b, DType::BF16 | DType::F16))
}

impl OpKind {
    /// Infer the output type from the operand types. Pure, host-only, no data. The single source of
    /// truth for every eqn's result shape/dtype.
    pub fn infer<'a>(&self, operands: impl Into<Operands<'a>>) -> Result<TensorType, ShapeError> {
        let operands = operands.into();
        let ins = operands.types();
        match self {
            OpKind::Unary(op) => infer_unary(ins, op),
            OpKind::Binary(op) => infer_binary(operands, op),
            OpKind::Select => infer_select(ins),
            OpKind::Reduce { axis, keepdim, .. } => infer_reduce(ins, axis, keepdim),
            OpKind::Broadcast { shape } => infer_broadcast(ins, shape),
            OpKind::Cast { to } => infer_cast(ins, to),
            OpKind::Reshape { shape } => infer_reshape(ins, shape),
            OpKind::Transpose { perm } => infer_transpose(ins, perm),
            OpKind::Slice { axis, start, end } => infer_slice(ins, axis, *start..*end),
            OpKind::Concat { axis } => infer_concat(ins, axis),
            OpKind::Iota { len, dtype } => infer_iota(ins, len, dtype),
            OpKind::Gather { axis } => infer_gather(ins, axis),
            OpKind::ArgTopK { k } => infer_arg_top_k(ins, k),
            OpKind::ExpertGroup { experts, block } => infer_expert_group(
                ins,
                &ExpertGroupAttrs {
                    experts: *experts,
                    block: *block,
                },
            ),
            OpKind::ScatterUpdate => infer_scatter_update(ins),
            OpKind::MatMul { precision } => infer_matmul(ins, *precision),
            OpKind::PackedDequant { descriptor } => infer_packed_dequant(ins, descriptor),
            OpKind::PackedContraction {
                descriptor,
                rows,
                precision,
            } => infer_packed_contraction(ins, descriptor, rows, precision),
            OpKind::QuantizeActivationQ8_1 => infer_quantize_activation_q8_1(ins),
            OpKind::PackedRowGather { descriptor } => infer_packed_row_gather(ins, descriptor),
            OpKind::DenseContraction { weight, precision } => {
                infer_dense_contraction(ins, weight, precision)
            }
            OpKind::GroupedDenseContraction {
                weight,
                groups,
                precision,
            } => infer_grouped_dense_contraction(ins, weight, groups, precision),
            OpKind::DenseRowGather { source } => infer_dense_row_gather(ins, source),
            OpKind::ContractionEpilogue { head, region } => {
                infer_contraction_epilogue(ins, head, region)
            }
            OpKind::SiblingContraction {
                kind,
                output,
                precision,
            } => infer_sibling_contraction(ins, kind, output, precision),
            OpKind::IndexedMatMul { rows, precision } => {
                infer_indexed_matmul(ins, rows, *precision)
            }
            OpKind::DynamicUpdateSlice { axis } => infer_dynamic_update_slice(ins, axis),
            OpKind::Fused(region) => region.infer(ins),
            OpKind::FusedRow(region) => reject_i32_region("FusedRow", region.infer(ins)?),
            OpKind::SideOutput { ty, .. } => {
                arity(ins, 1)?;
                Ok(ty.clone())
            }
            OpKind::Attention(attrs) => infer_attention(ins, attrs),
            OpKind::Rope { rot } => infer_rope(ins, *rot),
            OpKind::Scan(attrs) => infer_scan(ins, attrs),
            OpKind::BlockTopK(attrs) => infer_block_top_k(ins, attrs),
            OpKind::StableRank(attrs) => infer_stable_rank(ins, attrs),
            OpKind::SelectedAttention(attrs) => infer_selected_attention(ins, attrs),
            OpKind::AllReduce { .. } => infer_all_reduce(ins),
            OpKind::AllGather { axis, world } => {
                arity(ins, 1)?;
                infer_all_gather(&ins[0], *axis, *world)
            }
            OpKind::RandomUniform { cols } => infer_random_uniform(ins, cols),
            OpKind::SampleToken { rule } => infer_sample_token(ins, *rule),
        }
    }
}

/// Elementwise unary: the operand's own type. I32 takes `Not` alone, and only I32 does.
fn infer_unary(ins: &[TensorType], op: &ElementwiseUnOp) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    reject_non_arithmetic("Unary", ins[0].dtype)?;
    if ins[0].dtype == DType::I32 {
        if *op != ElementwiseUnOp::Not {
            return Err(ShapeError::DtypeOp {
                op: "Unary",
                dtype: DType::I32,
            });
        }
        return Ok(ins[0].clone());
    }
    if *op == ElementwiseUnOp::Not {
        return Err(ShapeError::DtypeOp {
            op: "Unary(Not)",
            dtype: ins[0].dtype,
        });
    }
    Ok(ins[0].clone())
}

/// Elementwise binary: the broadcast of the operand shapes in the first operand's dtype.
fn infer_binary(operands: Operands<'_>, op: &ElementwiseBinOp) -> Result<TensorType, ShapeError> {
    let ins = operands.types();
    arity(ins, 2)?;
    reject_non_arithmetic("Binary", ins[0].dtype)?;
    reject_non_arithmetic("Binary", ins[1].dtype)?;
    // A literal right operand is the baked immediate of `Builder::binary_scalar`: a float tensor
    // takes either form (the immediate converts), an I32 tensor only an I32 immediate. A value must
    // have the left operand's dtype exactly, rank 0 or not.
    let agrees = if operands.is_literal(1) {
        ins[0].dtype != DType::I32 || ins[1].dtype == DType::I32
    } else {
        ins[0].dtype == ins[1].dtype
    };
    if !agrees {
        return Err(ShapeError::Dtype {
            a: ins[0].clone(),
            b: ins[1].clone(),
        });
    }
    if ins[0].dtype == DType::I32 {
        if *op == ElementwiseBinOp::Div {
            return Err(ShapeError::DtypeOp {
                op: "Binary(Div)",
                dtype: DType::I32,
            });
        }
    } else {
        if matches!(
            op,
            ElementwiseBinOp::GeU
                | ElementwiseBinOp::RemU
                | ElementwiseBinOp::And
                | ElementwiseBinOp::Or
                | ElementwiseBinOp::Xor
                | ElementwiseBinOp::Shl
                | ElementwiseBinOp::Shr
        ) {
            return Err(ShapeError::DtypeOp {
                op: match op {
                    ElementwiseBinOp::GeU => "Binary(GeU)",
                    ElementwiseBinOp::RemU => "Binary(RemU)",
                    ElementwiseBinOp::And => "Binary(And)",
                    ElementwiseBinOp::Or => "Binary(Or)",
                    ElementwiseBinOp::Xor => "Binary(Xor)",
                    ElementwiseBinOp::Shl => "Binary(Shl)",
                    ElementwiseBinOp::Shr => "Binary(Shr)",
                    _ => "Binary",
                },
                dtype: ins[0].dtype,
            });
        }
    }
    let shape =
        broadcast_shapes(&ins[0].shape, &ins[1].shape).ok_or_else(|| ShapeError::Broadcast {
            a: ins[0].shape.clone(),
            b: ins[1].shape.clone(),
        })?;
    // dtype follows the first operand (the tensor); scalar literals adopt it.
    Ok(TensorType::new(shape, ins[0].dtype))
}

/// [`OpKind::Select`]: an I32 condition over two branches of one dtype.
fn infer_select(ins: &[TensorType]) -> Result<TensorType, ShapeError> {
    arity(ins, 3)?;
    // The condition is an I32 word (nonzero picks `if_true`); the branches share one
    // arithmetic or I32 dtype, and the result is that dtype.
    if ins[0].dtype != DType::I32 {
        return Err(ShapeError::DtypeOp {
            op: "Select",
            dtype: ins[0].dtype,
        });
    }
    for branch in &ins[1..] {
        if !matches!(
            branch.dtype.class(),
            DTypeClass::Arithmetic | DTypeClass::Index
        ) {
            return Err(ShapeError::DtypeOp {
                op: "Select",
                dtype: branch.dtype,
            });
        }
    }
    if ins[1].dtype != ins[2].dtype {
        return Err(ShapeError::Dtype {
            a: ins[1].clone(),
            b: ins[2].clone(),
        });
    }
    let ab =
        broadcast_shapes(&ins[1].shape, &ins[2].shape).ok_or_else(|| ShapeError::Broadcast {
            a: ins[1].shape.clone(),
            b: ins[2].shape.clone(),
        })?;
    let shape = broadcast_shapes(&ins[0].shape, &ab).ok_or_else(|| ShapeError::Broadcast {
        a: ins[0].shape.clone(),
        b: ab,
    })?;
    Ok(TensorType::new(shape, ins[1].dtype))
}

/// [`OpKind::Reduce`]: an arithmetic operand with one axis dropped, or kept at extent 1.
fn infer_reduce(
    ins: &[TensorType],
    axis: &usize,
    keepdim: &bool,
) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    // Reduce is strictly arithmetic (unlike Unary/Binary, it has no exact-integer form), so
    // DTypeClass::Index (I32) is rejected here too, not just StorageOnly/Packed (R466-011).
    if ins[0].dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "Reduce",
            dtype: ins[0].dtype,
        });
    }
    let mut shape = ins[0].shape.clone();
    check_axis(*axis, shape.len())?;
    if *keepdim {
        shape[*axis] = 1;
    } else {
        shape.remove(*axis);
    }
    Ok(TensorType::new(shape, ins[0].dtype))
}

/// [`OpKind::Broadcast`]: the requested shape, which the operand may only expand to.
fn infer_broadcast(ins: &[TensorType], shape: &[usize]) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    // `broadcast_shapes` is symmetric, but this op is directional: the source may only expand to the requested
    // target. Some compatible joint shape would also accept rank or non-unit extent shrinking when that joint
    // shape is larger than `shape`.
    let joint = broadcast_shapes(&ins[0].shape, shape).ok_or_else(|| ShapeError::Broadcast {
        a: ins[0].shape.clone(),
        b: shape.to_vec(),
    })?;
    if joint != *shape {
        return Err(ShapeError::Broadcast {
            a: ins[0].shape.clone(),
            b: shape.to_vec(),
        });
    }
    Ok(TensorType::new(shape.to_vec(), ins[0].dtype))
}

/// [`OpKind::Cast`]: the operand's shape in an admitted target dtype.
fn infer_cast(ins: &[TensorType], to: &DType) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    let from = ins[0].dtype;
    if !cast_admitted(from, *to) {
        return Err(ShapeError::CastUnsupported { from, to: *to });
    }
    // same shape, new dtype.
    Ok(TensorType::new(ins[0].shape.clone(), *to))
}

/// [`OpKind::Reshape`]: the requested shape, of the operand's element count.
fn infer_reshape(ins: &[TensorType], shape: &[usize]) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    let checked_numel = |shape: &[usize]| {
        shape
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or_else(|| ShapeError::ReshapeElementCountOverflow {
                shape: shape.to_vec(),
            })
    };
    let from_numel = checked_numel(&ins[0].shape)?;
    let to_numel = checked_numel(shape)?;
    if to_numel != from_numel {
        return Err(ShapeError::Reshape {
            from: ins[0].shape.clone(),
            to: shape.to_vec(),
            from_numel,
            to_numel,
        });
    }
    Ok(TensorType::new(shape.to_vec(), ins[0].dtype))
}

/// [`OpKind::Transpose`]: the operand's axes in `perm` order.
fn infer_transpose(ins: &[TensorType], perm: &[usize]) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    let rank = ins[0].rank();
    // `perm` must be a permutation of `0..rank`: correct length, every entry in range, no duplicates. infer is a
    // validator: an out-of-range perm must return ShapeError::Perm, never panic on `ins[0].shape[p]`, and a
    // duplicate like `[0, 0]` must not silently drop an axis.
    let is_permutation = perm.len() == rank && {
        let mut seen = vec![false; rank];
        perm.iter()
            .all(|&p| p < rank && !std::mem::replace(&mut seen[p], true))
    };
    if !is_permutation {
        return Err(ShapeError::Perm {
            perm: perm.to_vec(),
            rank,
        });
    }
    let shape = perm.iter().map(|&p| ins[0].shape[p]).collect::<Vec<_>>();
    Ok(TensorType::new(shape, ins[0].dtype))
}

/// [`OpKind::Slice`]: `range` of one axis.
fn infer_slice(
    ins: &[TensorType],
    axis: &usize,
    range: Range<usize>,
) -> Result<TensorType, ShapeError> {
    let (start, end) = (&range.start, &range.end);
    arity(ins, 1)?;
    check_axis(*axis, ins[0].rank())?;
    let len = ins[0].shape[*axis];
    if start > end || *end > len {
        return Err(ShapeError::Slice {
            start: *start,
            end: *end,
            len,
        });
    }
    let mut shape = ins[0].shape.clone();
    shape[*axis] = end - start;
    Ok(TensorType::new(shape, ins[0].dtype))
}

/// [`OpKind::Concat`]: operands of one dtype and rank, summed along `axis`.
fn infer_concat(ins: &[TensorType], axis: &usize) -> Result<TensorType, ShapeError> {
    if ins.is_empty() {
        return Err(ShapeError::Arity {
            expected: 1,
            got: 0,
        });
    }
    let rank = ins[0].rank();
    check_axis(*axis, rank)?;
    let mut shape = ins[0].shape.clone();
    let mut total = 0;
    for t in ins {
        check_same_dtype(&ins[0], t)?;
        // Every operand must share ins[0]'s rank: otherwise the zip dim-check below ignores the extra dims of a
        // longer operand, and `t.shape[*axis]` panics when a shorter operand has rank <= axis.
        if t.rank() != rank {
            return Err(ShapeError::OperandRank {
                op: "Concat",
                operand: "input",
                expected: rank,
                actual: t.rank(),
            });
        }
        for (d, (&a, &b)) in t.shape.iter().zip(shape.iter()).enumerate() {
            if d != *axis && a != b {
                return Err(ShapeError::Concat { dim: d, a, b });
            }
        }
        total += t.shape[*axis];
    }
    shape[*axis] = total;
    Ok(TensorType::new(shape, ins[0].dtype))
}

/// [`OpKind::Iota`]: the range `[len]` in `dtype`.
fn infer_iota(ins: &[TensorType], len: &usize, dtype: &DType) -> Result<TensorType, ShapeError> {
    // Nullary: a compile-time-computed range, shape [len]. `fold_iota` replaces every
    // Iota with a computed graph constant before planning.
    arity(ins, 0)?;
    crate::graph::ComputedConst::check_iota(*len, *dtype)?;
    Ok(TensorType::new(vec![*len], *dtype))
}

/// [`OpKind::Gather`]: the index's shape in place of the gathered axis.
fn infer_gather(ins: &[TensorType], axis: &usize) -> Result<TensorType, ShapeError> {
    arity(ins, 2)?;
    let (data, index) = (&ins[0], &ins[1]);
    check_index_dtype("Gather", index.dtype)?;
    check_axis(*axis, data.rank())?;
    // out = data.shape[..axis] ++ index.shape ++ data.shape[axis+1..]. A scalar index (shape []) drops the axis
    // (embedding/RoPE-row lookup); a vector index [L] replaces the axis with L (e.g. a whole prompt's embeddings).
    let mut shape = data.shape[..*axis].to_vec();
    shape.extend_from_slice(&index.shape);
    shape.extend_from_slice(&data.shape[*axis + 1..]);
    Ok(TensorType::new(shape, data.dtype))
}

/// [`OpKind::ArgTopK`]: the operand with its last axis replaced by `k` I32 ids.
fn infer_arg_top_k(ins: &[TensorType], k: &usize) -> Result<TensorType, ShapeError> {
    // rank [..,E] -> [..,k]: same leading dims, last axis replaced by k. The ids are I32, the index dtype
    // `IndexedMatMul` and the other index consumers read.
    arity(ins, 1)?;
    // The input is the rank, a count computed by arithmetic, never a storage dtype or an index.
    if ins[0].dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "ArgTopK",
            dtype: ins[0].dtype,
        });
    }
    let mut shape = ins[0].shape.clone();
    let extent = last_axis_mut(&mut shape, "ArgTopK", "input")?;
    if *k > *extent {
        return Err(ShapeError::TopK {
            k: *k,
            extent: *extent,
        });
    }
    *extent = *k;
    Ok(TensorType::new(shape, DType::I32))
}

/// The attributes of [`OpKind::ExpertGroup`].
struct ExpertGroupAttrs {
    experts: usize,
    block: usize,
}

/// [`OpKind::ExpertGroup`]: the I32 vector [`ExpertGrouping`] lays out over the ids.
fn infer_expert_group(
    ins: &[TensorType],
    attrs: &ExpertGroupAttrs,
) -> Result<TensorType, ShapeError> {
    let ExpertGroupAttrs { experts, block } = attrs;
    arity(ins, 1)?;
    check_index_dtype("ExpertGroup", ins[0].dtype)?;
    if ins[0].rank() != 1 || *experts == 0 || *block == 0 {
        return Err(ShapeError::ExpertGroup {
            experts: *experts,
            block: *block,
            ids: ins[0].shape.clone(),
        });
    }
    let grouping = ExpertGrouping {
        rows: ins[0].shape[0],
        experts: *experts,
        block: *block,
    };
    Ok(TensorType::new(vec![grouping.len()], DType::I32))
}

/// [`OpKind::ScatterUpdate`]: the base's type.
fn infer_scatter_update(ins: &[TensorType]) -> Result<TensorType, ShapeError> {
    // base[POOL,..rest], src[N,..rest], slots[N] -> base's type. Source row t is written to
    // pool slot slots[t]; every other pool row passes through from base.
    arity(ins, 3)?;
    let (base, src, slots) = (&ins[0], &ins[1], &ins[2]);
    check_index_dtype("ScatterUpdate", slots.dtype)?;
    stores_as(base, src)?;
    let Some((_, rest)) = base.shape.split_first() else {
        return Err(ShapeError::RankTooLow {
            op: "ScatterUpdate",
            operand: "base",
            min: 1,
            actual: 0,
        });
    };
    if src.rank() != base.rank() {
        return Err(ShapeError::OperandRank {
            op: "ScatterUpdate",
            operand: "src",
            expected: base.rank(),
            actual: src.rank(),
        });
    }
    let &[slots_len] = slots.shape.as_slice() else {
        return Err(ShapeError::OperandRank {
            op: "ScatterUpdate",
            operand: "slots",
            expected: 1,
            actual: slots.rank(),
        });
    };
    for (dim, (&expected, &actual)) in rest.iter().zip(src.shape.iter().skip(1)).enumerate() {
        if expected != actual {
            return Err(ShapeError::OperandDim {
                op: "ScatterUpdate",
                operand: "src",
                dim: dim + 1,
                expected,
                actual,
            });
        }
    }
    if slots_len != src.shape[0] {
        return Err(ShapeError::OperandDim {
            op: "ScatterUpdate",
            operand: "slots",
            dim: 0,
            expected: src.shape[0],
            actual: slots_len,
        });
    }
    Ok(base.clone())
}

/// [`OpKind::MatMul`]: the broadcast batch axes, then `[M, N]`, in the left operand's dtype.
fn infer_matmul(ins: &[TensorType], precision: OperandPrecision) -> Result<TensorType, ShapeError> {
    arity(ins, 2)?;
    reject_quantized_activation("MatMul", precision)?;
    let (a, b) = (&ins[0], &ins[1]);
    reject_non_arithmetic("MatMul", a.dtype)?;
    reject_non_arithmetic("MatMul", b.dtype)?;
    if !matmul_operand_dtypes_allowed(a.dtype, b.dtype) {
        return Err(ShapeError::MatMulOperandDtype {
            a: a.dtype,
            b: b.dtype,
        });
    }
    if a.rank() < 2 || b.rank() < 2 {
        return Err(ShapeError::MatMulRank {
            a: a.shape.clone(),
            b: b.shape.clone(),
        });
    }
    let (ra, rb) = (a.rank(), b.rank());
    let (m, k) = (a.shape[ra - 2], a.shape[ra - 1]);
    let (k2, n) = (b.shape[rb - 2], b.shape[rb - 1]);
    if k != k2 {
        return Err(ShapeError::MatMulContract {
            a: a.shape.clone(),
            b: b.shape.clone(),
        });
    }
    let batch = broadcast_shapes(&a.shape[..ra - 2], &b.shape[..rb - 2]).ok_or_else(|| {
        ShapeError::Broadcast {
            a: a.shape[..ra - 2].to_vec(),
            b: b.shape[..rb - 2].to_vec(),
        }
    })?;
    let mut shape = batch;
    shape.push(m);
    shape.push(n);
    Ok(TensorType::new(shape, a.dtype))
}

/// [`OpKind::PackedDequant`]: the descriptor's F32 shape over its I8 carriers.
fn infer_packed_dequant(
    ins: &[TensorType],
    descriptor: &PackedWeight,
) -> Result<TensorType, ShapeError> {
    let roles = descriptor.sources();
    arity(ins, roles.len())?;
    for (input, role) in ins.iter().zip(roles.iter().copied()) {
        let expected = Box::new(TensorType::new(
            descriptor.source_shape(role).to_vec(),
            DType::I8,
        ));
        if input.dtype != DType::I8 {
            return Err(ShapeError::PackedDequantOperand {
                role,
                field: "dtype",
                expected,
                actual: Box::new(input.clone()),
            });
        }
        if input.shape != expected.shape {
            return Err(ShapeError::PackedDequantOperand {
                role,
                field: "shape",
                expected,
                actual: Box::new(input.clone()),
            });
        }
    }
    Ok(TensorType::f32(descriptor.shape().to_vec()))
}

/// [`OpKind::QuantizeActivationQ8_1`]: `[.., K]` (`F32`/`BF16`/`F16`, `K > 0`, `K % 32 == 0`) ->
/// `[.., q8_1_row_words(K)]` (`I32`).
fn infer_quantize_activation_q8_1(ins: &[TensorType]) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    let x = &ins[0];
    if x.dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "QuantizeActivationQ8_1",
            dtype: x.dtype,
        });
    }
    let mut shape = x.shape.clone();
    let last = last_axis_mut(&mut shape, "QuantizeActivationQ8_1", "activation")?;
    let k = *last;
    if k == 0 || !k.is_multiple_of(32) {
        return Err(ShapeError::QuantizeActivationK {
            actual: x.shape.clone(),
        });
    }
    *last = q8_1_row_words(k);
    Ok(TensorType::new(shape, DType::I32))
}

/// [`OpKind::PackedContraction`]: an activation (`F32`, the fragment dtype of a narrowed read, or
/// planar-row `I32` `[.., q8_1_row_words(K)]` for `QuantizedActivation(Q8_1)`) against a packed
/// weight, by blocks or by expert.
fn infer_packed_contraction(
    ins: &[TensorType],
    descriptor: &PackedWeight,
    rows: &ContractionRows,
    precision: &OperandPrecision,
) -> Result<TensorType, ShapeError> {
    let lead = rows.leading_operands();
    arity(ins, lead + descriptor.sources().len())?;
    let carriers = &ins[lead..];
    match rows {
        ContractionRows::Blocks(_) => {
            OpKind::PackedDequant {
                descriptor: *descriptor,
            }
            .infer(carriers)?;
        }
        ContractionRows::Indexed { experts, .. } => {
            check_packed_stack(*descriptor, *experts, carriers)?;
        }
    }
    let activation = &ins[0];
    let [out, k] = descriptor.shape();
    let expected_k = match *precision {
        OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1) => {
            let fmt_desc = descriptor.format().descriptor();
            if fmt_desc.value != ValueMap::Integer
                || !matches!(fmt_desc.storage, OperandStorage::Blocks(_))
                || k == 0
                || !k.is_multiple_of(32)
            {
                return Err(ShapeError::QuantizedActivationFormat {
                    format: descriptor.format(),
                    k,
                });
            }
            if activation.dtype != DType::I32 {
                return Err(ShapeError::PackedContractionDtype {
                    operand: "activation",
                    actual: activation.dtype,
                });
            }
            q8_1_row_words(k)
        }
        OperandPrecision::Exact | OperandPrecision::Narrow(_) => {
            if !admits_activation(*precision, activation.dtype) {
                return Err(ShapeError::PackedContractionDtype {
                    operand: "activation",
                    actual: activation.dtype,
                });
            }
            k
        }
    };
    match *rows {
        ContractionRows::Blocks(blocks) => {
            if blocks == 0 || out % blocks != 0 {
                return Err(ShapeError::PackedContractionBlocks { out, blocks });
            }
            let block_out = out / blocks;
            if blocks == 1 {
                let mut shape = activation.shape.clone();
                match shape.last_mut() {
                    Some(last) if activation.rank() >= 2 && *last == expected_k => *last = out,
                    _ => {
                        return Err(ShapeError::PackedContractionActivation {
                            expected_k,
                            actual: activation.clone(),
                        });
                    }
                }
                Ok(TensorType::f32(shape))
            } else {
                let shape = activation.shape.as_slice();
                if shape.len() != 3 || shape[0] != blocks || shape[2] != expected_k {
                    return Err(ShapeError::PackedContractionActivation {
                        expected_k,
                        actual: activation.clone(),
                    });
                }
                Ok(TensorType::f32(vec![blocks, shape[1], block_out]))
            }
        }
        ContractionRows::Indexed {
            experts,
            rows: expert_rows,
        } => {
            let ids = &ins[1];
            check_index_dtype("PackedContraction", ids.dtype)?;
            let &[rows, activation_k] = activation.shape.as_slice() else {
                return Err(ShapeError::PackedContractionActivation {
                    expected_k,
                    actual: activation.clone(),
                });
            };
            if activation_k != expected_k {
                return Err(ShapeError::PackedContractionActivation {
                    expected_k,
                    actual: activation.clone(),
                });
            }
            let &[ids_len] = ids.shape.as_slice() else {
                return Err(ShapeError::OperandRank {
                    op: "PackedContraction",
                    operand: "ids",
                    expected: 1,
                    actual: ids.rank(),
                });
            };
            let expected = expert_rows.operand_len(rows, experts)?;
            if ids_len != expected {
                return Err(ShapeError::OperandDim {
                    op: "PackedContraction",
                    operand: "ids",
                    dim: 0,
                    expected,
                    actual: ids_len,
                });
            }
            Ok(TensorType::f32(vec![rows, out]))
        }
    }
}

/// [`OpKind::PackedRowGather`]: the ids' shape, then the weight's `K`.
fn infer_packed_row_gather(
    ins: &[TensorType],
    descriptor: &PackedWeight,
) -> Result<TensorType, ShapeError> {
    let roles = descriptor.sources().len();
    arity(ins, roles + 1)?;
    OpKind::PackedDequant {
        descriptor: *descriptor,
    }
    .infer(&ins[..roles])?;
    let ids = &ins[roles];
    check_index_dtype("PackedRowGather", ids.dtype)?;
    let mut shape = ids.shape.clone();
    shape.push(descriptor.shape()[1]);
    Ok(TensorType::f32(shape))
}

/// [`OpKind::DenseContraction`]: `[.., M, K]` against a `[N, K]` weight.
fn infer_dense_contraction(
    ins: &[TensorType],
    weight: &DType,
    precision: &OperandPrecision,
) -> Result<TensorType, ShapeError> {
    // activation [..,M,K] F32 x weight [N,K] (`weight` dtype) -> [..,M,N] F32. The weight is in checkpoint order,
    // so its contraction axis is the last one, not the second to last.
    arity(ins, 2)?;
    reject_quantized_activation("DenseContraction", *precision)?;
    if weight.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DenseContractionWeightDtype { actual: *weight });
    }
    let (activation, source) = (&ins[0], &ins[1]);
    if !admits_activation(*precision, activation.dtype) {
        return Err(ShapeError::DenseContractionDtype {
            operand: "activation",
            actual: activation.dtype,
        });
    }
    if source.dtype != *weight {
        return Err(ShapeError::DenseContractionDtype {
            operand: "weight",
            actual: source.dtype,
        });
    }
    if source.rank() != 2 {
        return Err(ShapeError::DenseContractionWeightRank {
            actual: source.clone(),
        });
    }
    let &[n, k] = source.shape.as_slice() else {
        return Err(ShapeError::DenseContractionWeightRank {
            actual: source.clone(),
        });
    };
    let mut shape = activation.shape.clone();
    match shape.last_mut() {
        Some(last) if activation.rank() >= 2 && *last == k => *last = n,
        _ => {
            return Err(ShapeError::DenseContractionActivation {
                expected_k: k,
                actual: activation.clone(),
            });
        }
    }
    Ok(TensorType::f32(shape))
}

/// [`OpKind::GroupedDenseContraction`]: `groups` contractions, each over its own rows of one weight.
fn infer_grouped_dense_contraction(
    ins: &[TensorType],
    weight: &DType,
    groups: &usize,
    precision: &OperandPrecision,
) -> Result<TensorType, ShapeError> {
    // activation [G, M, K] F32 x weight [G * N, K] (an arithmetic float) -> [G, M, N] F32.
    arity(ins, 2)?;
    reject_quantized_activation("GroupedDenseContraction", *precision)?;
    if weight.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DenseContractionWeightDtype { actual: *weight });
    }
    let (activation, source) = (&ins[0], &ins[1]);
    if !admits_activation(*precision, activation.dtype) {
        return Err(ShapeError::DenseContractionDtype {
            operand: "activation",
            actual: activation.dtype,
        });
    }
    if source.dtype != *weight {
        return Err(ShapeError::DenseContractionDtype {
            operand: "weight",
            actual: source.dtype,
        });
    }
    if source.rank() != 2 {
        return Err(ShapeError::DenseContractionWeightRank {
            actual: source.clone(),
        });
    }
    let (rows, k) = (source.shape[0], source.shape[1]);
    if *groups == 0 || rows % groups != 0 {
        return Err(ShapeError::GroupedDenseContractionGroups {
            groups: *groups,
            rows,
        });
    }
    if activation.rank() != 3 || activation.shape[0] != *groups || activation.shape[2] != k {
        return Err(ShapeError::DenseContractionActivation {
            expected_k: k,
            actual: activation.clone(),
        });
    }
    Ok(TensorType::f32(vec![
        *groups,
        activation.shape[1],
        rows / groups,
    ]))
}

/// [`OpKind::DenseRowGather`]: the rows of a dense table, widened to F32.
fn infer_dense_row_gather(ins: &[TensorType], dtype: &DType) -> Result<TensorType, ShapeError> {
    // table [V, R] (`source` dtype) x index [S..] I32 -> [S.., R] F32. Same row selection as `Gather { axis: 0 }`
    // with the widening decode folded in, so the output is F32 whatever the table's storage is.
    arity(ins, 2)?;
    if dtype.class() != DTypeClass::Arithmetic && *dtype != DType::E4M3FN {
        return Err(ShapeError::DenseRowGatherSourceDtype { actual: *dtype });
    }
    let (table, index) = (&ins[0], &ins[1]);
    if table.dtype != *dtype {
        return Err(ShapeError::DenseRowGatherDtype {
            operand: "table",
            actual: table.dtype,
        });
    }
    if index.dtype != DType::I32 {
        return Err(ShapeError::DenseRowGatherDtype {
            operand: "index",
            actual: index.dtype,
        });
    }
    if table.rank() != 2 {
        return Err(ShapeError::DenseRowGatherTableRank {
            actual: table.clone(),
        });
    }
    let mut shape = index.shape.clone();
    shape.push(table.shape[1]);
    Ok(TensorType::f32(shape))
}

/// [`OpKind::ContractionEpilogue`]: the region's type over the head's output shape.
fn infer_contraction_epilogue(
    ins: &[TensorType],
    head: &ContractionHead,
    region: &FusedRegion,
) -> Result<TensorType, ShapeError> {
    // The head's operands, then the region's inputs after local 0 (the head's result). The region
    // runs over the head's output shape, so the epilogue never reshapes or reduces it.
    let head_operands = head.operands();
    arity(ins, head_operands + region.n_inputs.saturating_sub(1))?;
    if !region.pack.is_empty() || !region.reads_input(LocalId::new(0)) {
        return Err(ShapeError::ContractionEpilogueRegion {
            packed: !region.pack.is_empty(),
        });
    }
    let head_ty = head.op().infer(&ins[..head_operands])?;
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
    output: &SiblingOutput,
    precision: &OperandPrecision,
) -> Result<Vec<TensorType>, ShapeError> {
    let precision_ok = precision.is_exact()
        || matches!(
            (kind, precision),
            (
                SiblingKind::Packed { .. },
                OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            )
        );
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
    let head_ops = kind.head_operands(siblings);
    let extra_ops = output.extra_operands();
    arity(ins, head_ops + extra_ops)?;

    let mut head_tys = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let range = kind
            .sibling_weight_range(siblings, s)
            .ok_or(ShapeError::SiblingContractionCount { siblings })?;
        let head_ty = match kind {
            SiblingKind::Dense { weight } => {
                let pair = [ins[0].clone(), ins[range.start].clone()];
                infer_dense_contraction(&pair, weight, precision)?
            }
            SiblingKind::Packed { descriptors } => {
                let mut sub = Vec::with_capacity(1 + range.len());
                sub.push(ins[0].clone());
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
            } => {
                let ids_pos = kind
                    .ids_operand(siblings)
                    .ok_or(ShapeError::SiblingContractionCount { siblings })?;
                let mut sub = Vec::with_capacity(2 + range.len());
                sub.push(ins[0].clone());
                sub.push(ins[ids_pos].clone());
                sub.extend_from_slice(&ins[range]);
                infer_packed_contraction(
                    &sub,
                    &descriptors[s],
                    &ContractionRows::per_row(*experts),
                    precision,
                )?
            }
        };
        if !matches!(kind, SiblingKind::PackedIndexed { .. }) {
            let leading: usize = head_ty.shape[..head_ty.shape.len().saturating_sub(1)]
                .iter()
                .product();
            if leading != 1 {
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
                        if out.dtype != DType::F32 {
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
            if out.dtype != DType::F32 {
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
fn infer_sibling_contraction(
    ins: &[TensorType],
    kind: &SiblingKind,
    output: &SiblingOutput,
    precision: &OperandPrecision,
) -> Result<TensorType, ShapeError> {
    let mut outs = sibling_output_types(ins, kind, output, precision)?;
    Ok(outs.swap_remove(0))
}

/// [`OpKind::IndexedMatMul`]: each row of `x` against its expert's slab of `w`.
fn infer_indexed_matmul(
    ins: &[TensorType],
    rows: &ExpertRows,
    precision: OperandPrecision,
) -> Result<TensorType, ShapeError> {
    // x[M,K], W[E,K,N], idx[M] -> [M,N]. Each row m contracts x[m] against expert W[idx[m]] (or, grouped,
    // the expert of its tile: idx is then the ExpertGroup value of the same E and block).
    arity(ins, 3)?;
    reject_quantized_activation("IndexedMatMul", precision)?;
    let (x, w, idx) = (&ins[0], &ins[1], &ins[2]);
    check_index_dtype("IndexedMatMul", idx.dtype)?;
    reject_non_arithmetic("IndexedMatMul", x.dtype)?;
    reject_non_arithmetic("IndexedMatMul", w.dtype)?;
    if !matmul_operand_dtypes_allowed(x.dtype, w.dtype) {
        return Err(ShapeError::MatMulOperandDtype {
            a: x.dtype,
            b: w.dtype,
        });
    }
    let rank_error = |operand, expected, actual| ShapeError::OperandRank {
        op: "IndexedMatMul",
        operand,
        expected,
        actual,
    };
    let &[m, k] = x.shape.as_slice() else {
        return Err(rank_error("x", 2, x.rank()));
    };
    let &[experts, w_k, n] = w.shape.as_slice() else {
        return Err(rank_error("w", 3, w.rank()));
    };
    let &[idx_len] = idx.shape.as_slice() else {
        return Err(rank_error("idx", 1, idx.rank()));
    };
    if w_k != k {
        return Err(ShapeError::OperandDim {
            op: "IndexedMatMul",
            operand: "w",
            dim: 1,
            expected: k,
            actual: w_k,
        });
    }
    let expected = rows.operand_len(m, experts)?;
    if idx_len != expected {
        return Err(ShapeError::OperandDim {
            op: "IndexedMatMul",
            operand: "idx",
            dim: 0,
            expected,
            actual: idx_len,
        });
    }
    Ok(TensorType::new(vec![m, n], x.dtype))
}

/// [`OpKind::DynamicUpdateSlice`]: the written operand's type.
fn infer_dynamic_update_slice(ins: &[TensorType], axis: &usize) -> Result<TensorType, ShapeError> {
    arity(ins, 3)?;
    let (operand, update, index) = (&ins[0], &ins[1], &ins[2]);
    check_index_dtype("DynamicUpdateSlice", index.dtype)?;
    stores_as(operand, update)?;
    check_axis(*axis, operand.rank())?;
    if update.rank() != operand.rank() {
        return Err(ShapeError::OperandRank {
            op: "DynamicUpdateSlice",
            operand: "update",
            expected: operand.rank(),
            actual: update.rank(),
        });
    }
    if !index.shape.is_empty() {
        return Err(ShapeError::OperandRank {
            op: "DynamicUpdateSlice",
            operand: "index",
            expected: 0,
            actual: index.rank(),
        });
    }
    // every non-axis dim must match; the axis extent must fit (bound checked against the
    // index at eval time, where the concrete index is known).
    for (dim, (&expected, &actual)) in operand.shape.iter().zip(&update.shape).enumerate() {
        if dim != *axis && expected != actual {
            return Err(ShapeError::OperandDim {
                op: "DynamicUpdateSlice",
                operand: "update",
                dim,
                expected,
                actual,
            });
        }
    }
    if update.shape.get(*axis) > operand.shape.get(*axis) {
        return Err(ShapeError::UpdateSlice {
            operand: operand.shape.clone(),
            update: update.shape.clone(),
            axis: *axis,
        });
    }
    Ok(operand.clone())
}

/// [`OpKind::AllReduce`]: the operand's own type.
fn infer_all_reduce(ins: &[TensorType]) -> Result<TensorType, ShapeError> {
    // Shape-preserving: each rank holds a same-shaped partial; the collective combines across ranks and returns
    // the full result in the same shape and dtype.
    arity(ins, 1)?;
    if ins[0].dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "AllReduce",
            dtype: ins[0].dtype,
        });
    }
    Ok(ins[0].clone())
}

/// [`OpKind::RandomUniform`]: `cols` F32 draws per I32 seed.
fn infer_random_uniform(ins: &[TensorType], cols: &usize) -> Result<TensorType, ShapeError> {
    arity(ins, 1)?;
    let seed = &ins[0];
    if seed.dtype != DType::I32 {
        return Err(ShapeError::RandomUniformSeedDtype { actual: seed.dtype });
    }
    let mut shape = seed.shape.clone();
    shape.push(*cols);
    Ok(TensorType::new(shape, DType::F32))
}

impl OpKind {
    /// Whether this op is defined directly (a primitive) or by its decomposition into primitives (a
    /// composite), ADR-0101 tier 1. ADR-0007, ADR-0039: kernel choice is a plan property, so no op
    /// records one.
    ///
    /// `class() == Composite` exactly when [`crate::decompose::decompose`] returns `Some` for the op's
    /// operand types, whichever producer built the equation (Card 556's consistency row): the oracle
    /// evaluates a composite from that decomposition, so the composite and the chain it replaces are
    /// one definition, bit for bit.
    ///
    /// The IR primitives are the elementwise, select, reduce, broadcast, cast, movement, gather and
    /// scatter, update-slice, iota and matmul ops. The composites, each formed by a `compile` pass from
    /// the primitive chain its decomposition restates:
    ///
    /// | Op | Formed by |
    /// | --- | --- |
    /// | `Attention` | `flash_attention` from the attention chain |
    /// | `Rope` | `rope_fusion` from the half-split rotation chain |
    /// | `BlockTopK` | `form_selection` from [`crate::ops::block_top_k_packed`], the rank chain a sparse indexer's tracer states |
    /// | `StableRank` | `form_selection` from [`crate::ops::stable_descending_rank`] and its masked variant, the pairwise rank a router states |
    /// | `SelectedAttention` | `form_selection` from an additive `Attention` whose mask is [`crate::ops::selected_block_mask`] |
    /// | `ContractionEpilogue` | `fuse` from a contraction and the single-use pointwise chain that consumes it |
    /// | `Fused`, `FusedRow` | `fuse` from pointwise chains and their last-axis reductions |
    ///
    /// The ops that are neither an IR primitive above nor a composite, and why each stays primitive:
    ///
    /// | Op | Reason |
    /// | --- | --- |
    /// | `PackedDequant` | the one quantized primitive (ADR-0103 decision 2); its definition is `poot-quant`'s decoder |
    /// | `PackedRowGather` | the packed gather claim; the oracle defines it directly and decodes only the rows it gathers |
    /// | `ArgTopK` | inverts a rank permutation without the `[.., E]` scatter a decomposition would need |
    /// | `AllReduce`, `AllGather` | cross-rank collectives; `AllReduce` keeps the shape, `AllGather` multiplies `axis` by `world` |
    /// | `IndexedMatMul` | the row-indexed MoE contraction |
    /// | `RandomUniform`, `SampleToken` | the sampling primitives (Card 719): counter-based noise and the token rule |
    /// | `SideOutput` | names a value a multi-output `FusedRow` writes; the oracle evaluates the region's definition of that local |
    ///
    /// The match is exhaustive: a new variant states its class here.
    pub fn class(&self) -> OpClass {
        match self {
            Self::Unary(_)
            | Self::Binary(_)
            | Self::Select
            | Self::Reduce { .. }
            | Self::Broadcast { .. }
            | Self::Cast { .. }
            | Self::Reshape { .. }
            | Self::Transpose { .. }
            | Self::Slice { .. }
            | Self::Concat { .. }
            | Self::Iota { .. }
            | Self::Gather { .. }
            | Self::ScatterUpdate
            | Self::MatMul { .. }
            | Self::DynamicUpdateSlice { .. }
            | Self::PackedDequant { .. }
            | Self::ArgTopK { .. }
            | Self::ExpertGroup { .. }
            | Self::AllReduce { .. }
            | Self::AllGather { .. }
            | Self::IndexedMatMul { .. }
            | Self::RandomUniform { .. }
            | Self::SampleToken { .. }
            | Self::SideOutput { .. }
            | Self::PackedRowGather { .. }
            | Self::QuantizeActivationQ8_1
            | Self::PackedContraction {
                rows: ContractionRows::Indexed { .. },
                ..
            }
            | Self::PackedContraction {
                precision: OperandPrecision::QuantizedActivation(_),
                ..
            } => OpClass::Primitive,
            Self::PackedContraction {
                rows: ContractionRows::Blocks(_),
                ..
            }
            | Self::DenseContraction { .. }
            | Self::GroupedDenseContraction { .. }
            | Self::DenseRowGather { .. }
            | Self::Attention(_)
            | Self::Rope { .. }
            | Self::Scan(_)
            | Self::BlockTopK(_)
            | Self::StableRank(_)
            | Self::SelectedAttention(_)
            | Self::ContractionEpilogue { .. }
            | Self::SiblingContraction { .. }
            | Self::Fused(_)
            | Self::FusedRow(_) => OpClass::Composite,
        }
    }

    /// The weight dtype when this equation contracts an activation against a `[N, K]` dense weight: a
    /// [`OpKind::DenseContraction`], a [`OpKind::GroupedDenseContraction`], or a
    /// [`OpKind::ContractionEpilogue`] over a dense head. The weight is input 1 in all three.
    pub fn dense_weight(&self) -> Option<DType> {
        match self {
            Self::DenseContraction { weight, .. }
            | Self::GroupedDenseContraction { weight, .. }
            | Self::ContractionEpilogue {
                head: ContractionHead::Dense { weight, .. },
                ..
            } => Some(*weight),
            _ => None,
        }
    }

    /// The semantic report key for device-time/telemetry buckets (Card 552, R-552-2): the variant
    /// name alone, with no parameters - `&'static str` so it can never be a formatted, allocated
    /// per-call string like [`Self::name`]. Two equations whose `OpKind` differs land in two buckets
    /// even if the planner happens to give them the same kernel key; one `OpKind` planned to two
    /// different kernel keys (a shape-free plan widened at a large extent) still lands in one
    /// bucket, because this is a property of the op, not the plan (`DispatchTiming`'s optional plan
    /// display label is the separate, non-aggregating column for that).
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Unary(_) => "unary",
            Self::Binary(_) => "binary",
            Self::Select => "select",
            Self::Reduce { .. } => "reduce",
            Self::Broadcast { .. } => "broadcast",
            Self::Cast { .. } => "cast",
            Self::Reshape { .. } => "reshape",
            Self::Transpose { .. } => "transpose",
            Self::Slice { .. } => "slice",
            Self::Concat { .. } => "concat",
            Self::Iota { .. } => "iota",
            Self::Gather { .. } => "gather",
            Self::ScatterUpdate => "scatter_update",
            Self::MatMul { .. } => "matmul",
            Self::PackedDequant { .. } => "packed_dequant",
            Self::PackedContraction { .. } => "packed_contraction",
            Self::QuantizeActivationQ8_1 => "quantize_activation_q8_1",
            Self::PackedRowGather { .. } => "packed_row_gather",
            Self::DenseContraction { .. } => "dense_contraction",
            Self::GroupedDenseContraction { .. } => "grouped_dense_contraction",
            Self::DenseRowGather { .. } => "dense_row_gather",
            Self::ContractionEpilogue { .. } => "contraction_epilogue",
            Self::SiblingContraction { .. } => "sibling_contraction",
            Self::ArgTopK { .. } => "arg_top_k",
            Self::ExpertGroup { .. } => "expert_group",
            Self::IndexedMatMul { .. } => "indexed_matmul",
            Self::DynamicUpdateSlice { .. } => "dynamic_update_slice",
            Self::Fused(_) => "fused",
            Self::FusedRow(_) => "fused_row",
            Self::SideOutput { .. } => "side_output",
            Self::Attention(_) => "attention",
            Self::Rope { .. } => "rope",
            Self::Scan(_) => "scan",
            Self::BlockTopK(_) => "block_top_k",
            Self::StableRank(_) => "stable_rank",
            Self::SelectedAttention(_) => "selected_attention",
            Self::AllReduce { .. } => "all_reduce",
            Self::AllGather { .. } => "all_gather",
            Self::RandomUniform { .. } => "random_uniform",
            Self::SampleToken { .. } => "sample_token",
        }
    }

    /// The bytes of heap storage this operation's attributes own beyond its inline size: the shape
    /// and permutation lists, and the step lists of a fused region. `None` when the sum overflows
    /// `u64`. The tracer's owned-byte budget charges this with the record that holds the operation.
    pub(crate) fn owned_heap_bytes(&self) -> Option<u64> {
        const WORD: u64 = std::mem::size_of::<usize>() as u64;
        fn list(len: usize, element: usize) -> Option<u64> {
            (len as u64).checked_mul(element as u64)
        }
        fn fused(region: &FusedRegion) -> Option<u64> {
            let mut total = list(region.pack.len(), std::mem::size_of::<usize>())?;
            total =
                total.checked_add(list(region.steps.len(), std::mem::size_of::<FusedStep>())?)?;
            for step in &region.steps {
                total = total.checked_add(list(
                    step.inputs.len(),
                    std::mem::size_of::<FusedOperand>(),
                )?)?;
            }
            Some(total)
        }
        match self {
            OpKind::Broadcast { shape } | OpKind::Reshape { shape } => {
                (shape.len() as u64).checked_mul(WORD)
            }
            OpKind::Transpose { perm } => (perm.len() as u64).checked_mul(WORD),
            OpKind::SideOutput { ty, .. } => (ty.shape.len() as u64).checked_mul(WORD),
            OpKind::Fused(region) => fused(region),
            OpKind::ContractionEpilogue { region, .. } => fused(region),
            OpKind::SiblingContraction { kind, output, .. } => {
                let kind_bytes = match kind {
                    SiblingKind::Dense { .. } => 0,
                    SiblingKind::Packed { descriptors }
                    | SiblingKind::PackedIndexed { descriptors, .. } => {
                        list(descriptors.len(), std::mem::size_of::<PackedWeight>())?
                    }
                };
                let output_bytes = match output {
                    SiblingOutput::Separate { epilogues } => {
                        let mut total =
                            list(epilogues.len(), std::mem::size_of::<Option<FusedRegion>>())?;
                        for region in epilogues.iter().flatten() {
                            total = total.checked_add(fused(region)?)?;
                        }
                        total
                    }
                    SiblingOutput::Combined { region, .. } => fused(region)?,
                };
                kind_bytes.checked_add(output_bytes)
            }
            OpKind::FusedRow(region) => {
                let mut total = list(region.steps.len(), std::mem::size_of::<RowStep>())?
                    .checked_add(list(
                        region.side_outputs.len(),
                        std::mem::size_of::<LocalId>(),
                    )?)?;
                for step in &region.steps {
                    if let RowStep::Pointwise { inputs, .. } = step {
                        total = total.checked_add(list(
                            inputs.len(),
                            std::mem::size_of::<FusedOperand>(),
                        )?)?;
                    }
                }
                Some(total)
            }
            OpKind::Unary(_)
            | OpKind::Binary(_)
            | OpKind::Select
            | OpKind::Reduce { .. }
            | OpKind::Cast { .. }
            | OpKind::Slice { .. }
            | OpKind::Concat { .. }
            | OpKind::Iota { .. }
            | OpKind::Gather { .. }
            | OpKind::ScatterUpdate
            | OpKind::MatMul { .. }
            | OpKind::PackedDequant { .. }
            | OpKind::PackedContraction { .. }
            | OpKind::QuantizeActivationQ8_1
            | OpKind::PackedRowGather { .. }
            | OpKind::DenseContraction { .. }
            | OpKind::GroupedDenseContraction { .. }
            | OpKind::DenseRowGather { .. }
            | OpKind::ArgTopK { .. }
            | OpKind::ExpertGroup { .. }
            | OpKind::IndexedMatMul { .. }
            | OpKind::DynamicUpdateSlice { .. }
            | OpKind::Attention(_)
            | OpKind::Rope { .. }
            | OpKind::Scan(_)
            | OpKind::BlockTopK(_)
            | OpKind::StableRank(_)
            | OpKind::SelectedAttention(_)
            | OpKind::AllReduce { .. }
            | OpKind::AllGather { .. }
            | OpKind::RandomUniform { .. }
            | OpKind::SampleToken { .. } => Some(0),
        }
    }

    /// The short name shown in a graph dump: the op and its parameters, then ` precision=..` when the op narrows
    /// its operands (an exact op prints as it always did).
    pub fn name(&self) -> String {
        let base = self.base_name();
        match self.operand_precision() {
            Some(precision) if !precision.is_exact() => format!("{base} precision={precision}"),
            _ => base,
        }
    }

    fn base_name(&self) -> String {
        match self {
            OpKind::Unary(u) => format!("{u:?}").to_lowercase(),
            OpKind::Binary(b) => format!("{b:?}").to_lowercase(),
            OpKind::Select => "select".to_string(),
            OpKind::Reduce { op, axis, keepdim } => {
                format!(
                    "reduce.{} ax={axis} keep={keepdim}",
                    format!("{op:?}").to_lowercase()
                )
            }
            OpKind::Broadcast { shape } => format!("broadcast {shape:?}"),
            OpKind::Cast { to } => format!("cast {to:?}").to_lowercase(),
            OpKind::Reshape { shape } => format!("reshape {shape:?}"),
            OpKind::Transpose { perm } => format!("transpose {perm:?}"),
            OpKind::Slice { axis, start, end } => format!("slice ax={axis} {start}..{end}"),
            OpKind::Concat { axis } => format!("concat ax={axis}"),
            OpKind::Iota { len, dtype } => format!("iota len={len} {dtype}"),
            OpKind::Gather { axis } => format!("gather ax={axis}"),
            OpKind::ArgTopK { k } => format!("arg_top_k k={k}"),
            OpKind::ExpertGroup { experts, block } => {
                format!("expert_group experts={experts} block={block}")
            }
            OpKind::ScatterUpdate => "scatter_update".to_string(),
            OpKind::MatMul { .. } => "matmul".to_string(),
            OpKind::PackedDequant { descriptor } => {
                format!("packed_dequant {:?}", descriptor.format()).to_lowercase()
            }
            OpKind::PackedContraction {
                descriptor, rows, ..
            } => {
                let base = format!("packed_contraction {:?}", descriptor.format()).to_lowercase();
                match rows {
                    ContractionRows::Blocks(1) => base,
                    ContractionRows::Blocks(blocks) => format!("{base} blocks={blocks}"),
                    ContractionRows::Indexed { experts, rows } => {
                        format!("{base} experts={experts}{}", rows.label())
                    }
                }
            }
            OpKind::PackedRowGather { descriptor } => {
                format!("packed_row_gather {:?}", descriptor.format()).to_lowercase()
            }
            OpKind::QuantizeActivationQ8_1 => "quantize_activation_q8_1".to_string(),
            OpKind::DenseContraction { weight, .. } => {
                format!("dense_contraction {weight:?}").to_lowercase()
            }
            OpKind::GroupedDenseContraction { weight, groups, .. } => {
                format!("grouped_dense_contraction {weight:?} groups={groups}").to_lowercase()
            }
            OpKind::DenseRowGather { source } => {
                format!("dense_row_gather {source:?}").to_lowercase()
            }
            // The head's own parameters; its precision is the dump's suffix, as for every op.
            OpKind::ContractionEpilogue { head, region } => format!(
                "contraction_epilogue {} n_in={} steps={}",
                format!("{:?}", head.with_precision(OperandPrecision::Exact))
                    .replace(" { rows: PerRow, precision: Exact }", "")
                    .replace(", rows: PerRow", "")
                    .replace(" { precision: Exact }", "")
                    .replace(", precision: Exact", ""),
                region.n_inputs,
                region.steps.len()
            ),
            OpKind::SiblingContraction { kind, output, .. } => {
                let kind_tag = match kind {
                    SiblingKind::Dense { weight } => format!("{weight:?}").to_lowercase(),
                    SiblingKind::Packed { descriptors } => match descriptors.first() {
                        Some(first) => format!("{:?}", first.format()).to_lowercase(),
                        None => "packed".to_string(),
                    },
                    SiblingKind::PackedIndexed {
                        descriptors,
                        experts,
                    } => match descriptors.first() {
                        Some(first) => {
                            format!("{:?} experts={experts}", first.format()).to_lowercase()
                        }
                        None => format!("packed experts={experts}"),
                    },
                };
                match output {
                    SiblingOutput::Separate { epilogues } => {
                        let steps: usize = epilogues.iter().flatten().map(|r| r.steps.len()).sum();
                        format!(
                            "sibling_contraction {kind_tag} separate s={} steps={steps}",
                            epilogues.len()
                        )
                    }
                    SiblingOutput::Combined { siblings, region } => format!(
                        "sibling_contraction {kind_tag} combined s={siblings} n_in={} steps={}",
                        region.n_inputs,
                        region.steps.len()
                    ),
                }
            }
            OpKind::IndexedMatMul { rows, .. } => format!("indexed_matmul{}", rows.label()),
            OpKind::DynamicUpdateSlice { axis } => format!("dyn_update_slice ax={axis}"),
            OpKind::Fused(r) => format!("fused n_in={} steps={}", r.n_inputs, r.steps.len()),
            OpKind::FusedRow(r) if r.side_outputs.is_empty() => {
                format!("fused_row n_in={} steps={}", r.n_inputs, r.steps.len())
            }
            OpKind::FusedRow(r) => format!(
                "fused_row n_in={} steps={} side_outputs={}",
                r.n_inputs,
                r.steps.len(),
                r.side_outputs.len()
            ),
            OpKind::SideOutput { index, ty } => format!("side_output {index} {ty:?}"),
            OpKind::Attention(a) => format!(
                "attention n_rep={} scale={} softcap={:?} mask={:?} key={:?} bound={:?} sink={:?}",
                a.n_rep, a.scale, a.softcap, a.mask, a.key, a.bound, a.sink
            ),
            OpKind::Rope { rot } => format!("rope rot={rot}"),
            OpKind::Scan(attrs) => format!("scan {} chunk={}", attrs.family.name(), attrs.chunk),
            OpKind::BlockTopK(attrs) => format!("block_top_k ratio={} k={}", attrs.ratio, attrs.k),
            OpKind::StableRank(attrs) => format!("stable_rank masked={}", attrs.masked),
            OpKind::SelectedAttention(a) => format!(
                "selected_attention n_rep={} scale={} softcap={:?} ratio={} k={}",
                a.n_rep, a.scale, a.softcap, a.ratio, a.k
            ),
            OpKind::AllReduce { op, axis } => {
                format!("all_reduce.{} ax={axis}", format!("{op:?}").to_lowercase())
            }
            OpKind::AllGather { axis, world } => format!("all_gather ax={axis} world={world}"),
            OpKind::RandomUniform { cols } => format!("random_uniform cols={cols}"),
            OpKind::SampleToken { rule } => format!("sample_token rule={rule:?}").to_lowercase(),
        }
    }
}

/// `AllGather`: the output is the input with `axis` multiplied by `world`; the dtype is unchanged.
pub(super) fn infer_all_gather(
    input: &TensorType,
    axis: usize,
    world: NonZeroU32,
) -> Result<TensorType, ShapeError> {
    let mut shape = input.shape.clone();
    let rank = shape.len();
    let len = shape.get_mut(axis).ok_or(ShapeError::Axis { axis, rank })?;
    let gathered = len
        .checked_mul(world.get() as usize)
        .ok_or(ShapeError::AllGatherOverflow {
            axis,
            len: *len,
            world,
        })?;
    *len = gathered;
    Ok(TensorType::new(shape, input.dtype))
}

/// The typing rule of `Scan`: the packed result of the layout the operands imply.
pub(super) fn infer_scan(ins: &[TensorType], attrs: &ScanAttrs) -> Result<TensorType, ShapeError> {
    Ok(TensorType::new(
        attrs.layout(ins)?.packed_shape(),
        DType::F32,
    ))
}

/// The typing rule of `Rope { rot }`: inputs `[x, cos, sin]`, output x's type. `rot` is even and within
/// `1..=D`; cos/sin broadcast into the rotated slice `x[.., ..rot]` without growing it (the rotation is
/// shape-preserving, so a table that would broadcast x up to more heads or rows is not this op).
pub(super) fn infer_rope(ins: &[TensorType], rot: usize) -> Result<TensorType, ShapeError> {
    arity(ins, 3)?;
    let x = &ins[0];
    // Float operands only: the decomposition's `Neg` and products do not type over I32.
    if x.dtype.class() != DTypeClass::Arithmetic {
        return Err(ShapeError::DtypeOp {
            op: "Rope",
            dtype: x.dtype,
        });
    }
    for (operand, t) in [("cos", &ins[1]), ("sin", &ins[2])] {
        if t.dtype != x.dtype {
            return Err(ShapeError::RopeDtype {
                operand,
                expected: x.dtype,
                actual: t.dtype,
            });
        }
    }
    let d = x.shape.last().copied().unwrap_or(0);
    if rot == 0 || !rot.is_multiple_of(2) || rot > d {
        return Err(ShapeError::RopeWidth {
            rot,
            x: x.shape.clone(),
        });
    }
    let mut rotated = x.shape.clone();
    match rotated.last_mut() {
        Some(last) => *last = rot,
        None => {
            return Err(ShapeError::RopeWidth {
                rot,
                x: x.shape.clone(),
            });
        }
    }
    for (operand, t) in [("cos", &ins[1]), ("sin", &ins[2])] {
        if broadcast_shapes(&rotated, &t.shape).as_ref() != Some(&rotated) {
            return Err(ShapeError::RopeTable {
                operand,
                rotated,
                actual: t.shape.clone(),
            });
        }
    }
    Ok(x.clone())
}

/// [`OpKind::SampleToken`]'s shape/dtype admission (SC-008): the operand list and arity are fixed by
/// `rule` (R472-007, deval.md section 8.1): `logits` only for [`SampleRule::Greedy`]; `logits, noise,
/// params` for [`SampleRule::Gumbel`]; `logits, noise, params, top_k` for the two `TopK` rules.
/// `logits` is F32 (every other dtype is refused: the oracle and every lowering are F32-only); `noise`
/// matches `logits`' shape exactly; `params`' leading dims match `logits`' leading (all but the last)
/// axis with a trailing `3` column (`inv_temp, floor_offset, noise_scale`), widened to `4` for
/// [`SampleRule::GumbelTopKTopP`] (`+ top_p`); `top_k` is I32, shaped like `logits`' leading dims (one
/// scalar per row). Output `[.., 2]` I32 (`token, non_finite_index`), leading dims from `logits`.
pub(super) fn infer_sample_token(
    ins: &[TensorType],
    rule: SampleRule,
) -> Result<TensorType, ShapeError> {
    let expected_arity = match rule {
        SampleRule::Greedy => 1,
        SampleRule::Gumbel => 3,
        SampleRule::GumbelTopK | SampleRule::GumbelTopKTopP => 4,
    };
    arity(ins, expected_arity)?;
    let logits = &ins[0];
    if logits.dtype != DType::F32 {
        return Err(ShapeError::SampleTokenDtype {
            operand: "logits",
            expected: DType::F32,
            actual: logits.dtype,
        });
    }
    let Some((_, leading)) = logits.shape.split_last() else {
        return Err(ShapeError::RankTooLow {
            op: "SampleToken",
            operand: "logits",
            min: 1,
            actual: 0,
        });
    };
    if !matches!(rule, SampleRule::Greedy) {
        let noise = &ins[1];
        if noise.dtype != DType::F32 {
            return Err(ShapeError::SampleTokenDtype {
                operand: "noise",
                expected: DType::F32,
                actual: noise.dtype,
            });
        }
        if noise.shape != logits.shape {
            return Err(ShapeError::SampleTokenShape {
                operand: "noise",
                expected: logits.shape.clone(),
                actual: noise.shape.clone(),
            });
        }
        let params = &ins[2];
        if params.dtype != DType::F32 {
            return Err(ShapeError::SampleTokenDtype {
                operand: "params",
                expected: DType::F32,
                actual: params.dtype,
            });
        }
        let params_cols = if matches!(rule, SampleRule::GumbelTopKTopP) {
            4
        } else {
            3
        };
        let mut expected_params_shape = leading.to_vec();
        expected_params_shape.push(params_cols);
        if params.shape != expected_params_shape {
            return Err(ShapeError::SampleTokenShape {
                operand: "params",
                expected: expected_params_shape,
                actual: params.shape.clone(),
            });
        }
    }
    if matches!(rule, SampleRule::GumbelTopK | SampleRule::GumbelTopKTopP) {
        let top_k = &ins[3];
        if top_k.dtype != DType::I32 {
            return Err(ShapeError::SampleTokenDtype {
                operand: "top_k",
                expected: DType::I32,
                actual: top_k.dtype,
            });
        }
        if top_k.shape != leading {
            return Err(ShapeError::SampleTokenShape {
                operand: "top_k",
                expected: leading.to_vec(),
                actual: top_k.shape.clone(),
            });
        }
    }
    let mut out_shape = leading.to_vec();
    out_shape.push(2);
    Ok(TensorType::new(out_shape, DType::I32))
}

/// Check the carriers of an indexed packed contraction: one I8 `[experts, slab_bytes]` source per role of
/// `descriptor`, in role order ([`crate::packed_source::packed_stack_source_type`]).
pub(super) fn check_packed_stack(
    descriptor: PackedWeight,
    experts: usize,
    carriers: &[TensorType],
) -> Result<(), ShapeError> {
    if experts == 0 {
        return Err(ShapeError::PackedStackExperts);
    }
    for (carrier, role) in carriers.iter().zip(descriptor.sources()) {
        let expected = crate::packed_source::packed_stack_source_type(descriptor, experts, role);
        if *carrier != expected {
            return Err(ShapeError::PackedStackOperand {
                role,
                expected: Box::new(expected),
                actual: Box::new(carrier.clone()),
            });
        }
    }
    Ok(())
}

pub(super) fn arity(ins: &[TensorType], expected: usize) -> Result<(), ShapeError> {
    if ins.len() != expected {
        return Err(ShapeError::Arity {
            expected,
            got: ins.len(),
        });
    }
    Ok(())
}

/// The last-axis extent of `shape`, or [`ShapeError::RankTooLow`] for a scalar.
pub(super) fn last_axis_mut<'a>(
    shape: &'a mut [usize],
    op: &'static str,
    operand: &'static str,
) -> Result<&'a mut usize, ShapeError> {
    shape.last_mut().ok_or(ShapeError::RankTooLow {
        op,
        operand,
        min: 1,
        actual: 0,
    })
}

pub(super) fn check_axis(axis: usize, rank: usize) -> Result<(), ShapeError> {
    if axis >= rank {
        return Err(ShapeError::Axis { axis, rank });
    }
    Ok(())
}
