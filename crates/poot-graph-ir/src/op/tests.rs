use super::*;
use crate::types::DType;
use poot_quant::WeightFormat;
use poot_quant::test_support::formats::two_source_formats;
use poot_quant::{PackedWeight, PlanarRole, SourceRole};

fn f(shape: &[usize]) -> TensorType {
    TensorType::f32(shape.to_vec())
}

/// POOT-747 SC-002 (R466-015): `AllGather` over `world` ranks multiplies the gather axis by `world`.
/// The baseline returned the input type for every `world`.
#[test]
fn all_gather_grows_the_gather_axis_by_world() {
    let world = |n| NonZeroU32::new(n).unwrap();
    let gather = |axis, n| OpKind::AllGather {
        axis,
        world: world(n),
    };
    assert_eq!(gather(1, 2).infer(&[f(&[3, 5])]), Ok(f(&[3, 10])));
    assert_eq!(gather(0, 4).infer(&[f(&[3, 5])]), Ok(f(&[12, 5])));
    assert_eq!(gather(1, 1).infer(&[f(&[3, 5])]), Ok(f(&[3, 5])));
    assert_eq!(
        gather(2, 2).infer(&[f(&[3, 5])]),
        Err(ShapeError::Axis { axis: 2, rank: 2 })
    );
    assert_eq!(
        gather(0, 2).infer(&[f(&[usize::MAX, 1])]),
        Err(ShapeError::AllGatherOverflow {
            axis: 0,
            len: usize::MAX,
            world: world(2)
        })
    );
    // The world is part of the op's identity: two worlds never share a hash or a label.
    assert_ne!(gather(1, 2).name(), gather(1, 4).name());
}

/// Card 552 (R-552-2): `kind_name` ignores parameters (two `Reduce`s with different axes share
/// one key) and distinguishes different variants (a `Reduce` and a `MatMul` never share a key),
/// independent of any planner kernel key.
#[test]
fn kind_name_ignores_params_and_distinguishes_variants() {
    let reduce_ax0 = OpKind::Reduce {
        op: RedOp::Sum,
        axis: 0,
        keepdim: false,
    };
    let reduce_ax1 = OpKind::Reduce {
        op: RedOp::Max,
        axis: 1,
        keepdim: true,
    };
    assert_eq!(reduce_ax0.kind_name(), reduce_ax1.kind_name());
    assert_eq!(reduce_ax0.kind_name(), "reduce");
    assert_ne!(reduce_ax0.kind_name(), OpKind::matmul().kind_name());
    assert_eq!(OpKind::matmul().kind_name(), "matmul");
    // Every call is the same `&'static str` pointer: no per-call formatting/allocation.
    assert_eq!(
        OpKind::matmul().kind_name().as_ptr(),
        OpKind::matmul().kind_name().as_ptr()
    );
}

/// POOT-725: I32 is the only index dtype. Every index-role operand refuses an F32 index with the typed
/// `DtypeOp` error naming the op, and `ArgTopK` produces I32 ids.
///
/// Mutation: admit `F32` in `check_index_dtype`; every row below goes red.
#[test]
fn every_index_role_operand_refuses_an_f32_index() {
    let refused = |op: &'static str, result: Result<TensorType, ShapeError>| {
        assert!(
            matches!(
                result,
                Err(ShapeError::DtypeOp { op: got, dtype: DType::F32 }) if got == op
            ),
            "{op}: {result:?}"
        );
    };
    refused(
        "Gather",
        OpKind::Gather { axis: 0 }.infer(&[f(&[4, 5]), f(&[2])]),
    );
    refused(
        "ScatterUpdate",
        OpKind::ScatterUpdate.infer(&[f(&[4, 5]), f(&[2, 5]), f(&[2])]),
    );
    refused(
        "IndexedMatMul",
        OpKind::indexed_matmul().infer(&[f(&[2, 3]), f(&[4, 3, 5]), f(&[2])]),
    );
    refused(
        "DynamicUpdateSlice",
        OpKind::DynamicUpdateSlice { axis: 0 }.infer(&[f(&[4, 5]), f(&[2, 5]), f(&[])]),
    );
    assert_eq!(
        OpKind::ArgTopK { k: 2 }.infer(&[f(&[3, 8])]),
        Ok(TensorType::new(vec![3, 2], DType::I32))
    );
}

/// Card 529 (R466-010, SC-002): `infer` rejects an index-role operand outside the index dtype. The baseline
/// (before Card 529) returned `Ok` for `Gather` and `IndexedMatMul` with a BF16 index; both are typed
/// errors now.
#[test]
fn gather_and_indexed_matmul_reject_a_bf16_index() {
    let err = OpKind::Gather { axis: 0 }
        .infer(&[f(&[4, 5]), TensorType::new(vec![2], DType::BF16)])
        .expect_err("Gather with a BF16 index must be rejected");
    assert!(matches!(
        err,
        ShapeError::DtypeOp {
            op: "Gather",
            dtype: DType::BF16
        }
    ));

    let err = OpKind::indexed_matmul()
        .infer(&[
            f(&[2, 3]),
            f(&[4, 3, 5]),
            TensorType::new(vec![2], DType::BF16),
        ])
        .expect_err("IndexedMatMul with a BF16 idx must be rejected");
    assert!(matches!(
        err,
        ShapeError::DtypeOp {
            op: "IndexedMatMul",
            dtype: DType::BF16
        }
    ));
}

#[test]
fn matmul_batch_broadcast() {
    let out = OpKind::matmul()
        .infer(&[f(&[1, 14, 1, 64]), f(&[1, 14, 64, 10])])
        .unwrap();
    assert_eq!(out.shape, vec![1, 14, 1, 10]);
    // linear: [1,1,896] x [896,896] -> [1,1,896]
    let out = OpKind::matmul()
        .infer(&[f(&[1, 1, 896]), f(&[896, 896])])
        .unwrap();
    assert_eq!(out.shape, vec![1, 1, 896]);
}

/// Card 380 FR-001. The weight is in checkpoint `[N, K]` order, so the contraction axis is its last one:
/// `[.., M, K] x [N, K] -> [.., M, N]`. A plain `MatMul` would need `[K, N]`, the transpose this operation
/// exists to avoid materializing.
#[test]
fn dense_contraction_infers_over_a_checkpoint_order_weight() {
    for dtype in [DType::BF16, DType::F32, DType::F16] {
        let op = OpKind::DenseContraction {
            weight: dtype,
            precision: crate::precision::OperandPrecision::Exact,
        };
        let weight = TensorType::new(vec![7, 5], dtype);
        assert_eq!(
            op.infer(&[f(&[1, 3, 5]), weight.clone()]),
            Ok(f(&[1, 3, 7])),
            "{dtype:?}"
        );
        // The same operand pair read in contraction order would not type-check as a MatMul: these are
        // different equations over the same buffer.
        assert!(OpKind::matmul().infer(&[f(&[1, 3, 5]), weight]).is_err());
    }
}

/// POOT-1241 SC-003: `Cast` is a positive table. Over all 15 x 15 dtype pairs, exactly the 27 pairs among
/// the graph's float, exact-integer and FP8 dtypes that have a defined conversion are admitted, and every
/// other pair is a typed `CastUnsupported` naming it: a storage-only dtype (`U8`, `Bool`, `F64`, ...) is not
/// a `Cast` operand or target at all, however a checkpoint can store it.
///
/// Mutation: make the final arm of `cast_admitted` return `true` (the shape of the old deny-list, which
/// admitted every pair it did not name); `F32 -> U8` and the other storage-only pairs are admitted and the
/// row goes red.
#[test]
fn cast_admits_exactly_the_positive_table() {
    use DType::{BF16, E4M3FN, F16, F32, I8, I32};
    let admitted: [(DType, &[DType]); 6] = [
        (F32, &[F32, BF16, F16, I32, E4M3FN]),
        (BF16, &[F32, BF16, F16, E4M3FN]),
        (F16, &[F32, BF16, F16, E4M3FN]),
        (I32, &[F32, BF16, F16, I32, I8]),
        (I8, &[F32, BF16, F16, I32, I8]),
        (E4M3FN, &[F32, BF16, F16, E4M3FN]),
    ];
    let all = [
        DType::Bool,
        DType::I8,
        DType::U8,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::E4M3FN,
        DType::E8M0,
    ];
    let mut pairs = 0;
    for from in all {
        let want: &[DType] = admitted
            .iter()
            .find(|(source, _)| *source == from)
            .map_or(&[], |(_, targets)| targets);
        for to in all {
            let result = OpKind::Cast { to }.infer(&[TensorType::new(vec![2], from)]);
            if want.contains(&to) {
                pairs += 1;
                assert_eq!(result, Ok(TensorType::new(vec![2], to)), "{from} -> {to}");
            } else {
                assert_eq!(
                    result,
                    Err(ShapeError::CastUnsupported { from, to }),
                    "{from} -> {to}"
                );
            }
        }
    }
    assert_eq!(pairs, 27);
    assert_eq!(
        OpKind::Cast { to: DType::U8 }.infer(&[TensorType::f32(vec![2])]),
        Err(ShapeError::CastUnsupported {
            from: DType::F32,
            to: DType::U8,
        })
    );
}

/// Card 380 FR-002. A dense contraction reads an arithmetic float weight, and `infer` is the only gate on
/// it: an integer or storage-only weight is refused, a float one is typed (a target's lack of a body for it
/// is the planner's refusal).
#[test]
fn dense_contraction_rejects_a_weight_that_is_not_an_arithmetic_float() {
    for dtype in [DType::BF16, DType::F32, DType::F16] {
        let op = OpKind::DenseContraction {
            weight: dtype,
            precision: crate::precision::OperandPrecision::Exact,
        };
        assert_eq!(
            op.infer(&[f(&[1, 3, 5]), TensorType::new(vec![7, 5], dtype)]),
            Ok(f(&[1, 3, 7])),
            "{dtype:?}"
        );
    }
    for dtype in [DType::I32, DType::I8, DType::E4M3FN] {
        let op = OpKind::DenseContraction {
            weight: dtype,
            precision: crate::precision::OperandPrecision::Exact,
        };
        assert!(matches!(
            op.infer(&[f(&[1, 3, 5]), TensorType::new(vec![7, 5], dtype)]),
            Err(ShapeError::DenseContractionWeightDtype { actual }) if actual == dtype
        ));
    }
}

/// Card 381 FR-001. The row gather selects rows the way `Gather { axis: 0 }` does and widens them, so
/// its output is F32 whatever the table stores: `[V, R] x [S..] -> [S.., R]`.
#[test]
fn dense_row_gather_infers_widened_rows() {
    let op = OpKind::DenseRowGather {
        source: DType::BF16,
    };
    let table = TensorType::new(vec![7, 5], DType::BF16);
    let index = TensorType::new(vec![3], DType::I32);
    assert_eq!(op.infer(&[table.clone(), index]), Ok(f(&[3, 5])));
    // A scalar index is the decode step: one row, no leading axis.
    let scalar = TensorType::scalar(DType::I32);
    assert_eq!(op.infer(&[table, scalar]), Ok(f(&[5])));
}

/// Card 381 FR-002. A row gather widens its rows to F32, so a source needs a defined decode: `infer` is the
/// only gate on it, and an integer source has none.
#[test]
fn dense_row_gather_rejects_a_source_without_a_decode_to_f32() {
    for dtype in [DType::I32, DType::I8] {
        let op = OpKind::DenseRowGather { source: dtype };
        assert!(matches!(
            op.infer(&[
                TensorType::new(vec![7, 5], dtype),
                TensorType::new(vec![3], DType::I32)
            ]),
            Err(ShapeError::DenseRowGatherSourceDtype { actual }) if actual == dtype
        ));
    }
}

/// Card 381 FR-002. The index dtype is pinned to I32 rather than inherited from the f32-token
/// convention, because the wgpu typed walk stores an I32 value as `Ty::I32` and the kernel reads it
/// there.
#[test]
fn dense_row_gather_rejects_a_non_i32_index() {
    let op = OpKind::DenseRowGather {
        source: DType::BF16,
    };
    let table = TensorType::new(vec![7, 5], DType::BF16);
    for dtype in [DType::F32, DType::BF16, DType::I8] {
        assert!(matches!(
            op.infer(&[table.clone(), TensorType::new(vec![3], dtype)]),
            Err(ShapeError::DenseRowGatherDtype { operand: "index", actual }) if actual == dtype
        ));
    }
}

/// Card 381 FR-002. The table is `[V, R]`; any other rank has no row width to gather.
#[test]
fn dense_row_gather_rejects_a_rank_1_table() {
    let op = OpKind::DenseRowGather {
        source: DType::BF16,
    };
    let index = TensorType::new(vec![3], DType::I32);
    assert!(matches!(
        op.infer(&[TensorType::new(vec![7], DType::BF16), index.clone()]),
        Err(ShapeError::DenseRowGatherTableRank { .. })
    ));
    assert!(matches!(
        op.infer(&[TensorType::new(vec![7, 5, 2], DType::BF16), index]),
        Err(ShapeError::DenseRowGatherTableRank { .. })
    ));
    // A mismatched declared source is rejected by name too, so the operation cannot lie about the storage its
    // kernel reads.
    assert!(matches!(
        OpKind::DenseRowGather {
            source: DType::BF16
        }
        .infer(&[
            TensorType::f32(vec![7, 5]),
            TensorType::new(vec![3], DType::I32)
        ]),
        Err(ShapeError::DenseRowGatherDtype {
            operand: "table",
            actual: DType::F32
        })
    ));
}

/// Card 405 FR-001. `DType::E4M3FN` is a second admitted `DenseRowGather` source through the same gate BF16
/// uses: no new `OpKind` variant or hand-written branch.
#[test]
fn dense_row_gather_e4m3_source_is_admitted() {
    let op = OpKind::DenseRowGather {
        source: DType::E4M3FN,
    };
    let table = TensorType::new(vec![2, 5], DType::E4M3FN);
    let index = TensorType::new(vec![1], DType::I32);
    assert_eq!(op.infer(&[table, index]), Ok(f(&[1, 5])));
}

/// POOT-1048. The grouped contraction types `[G, M, K] x [G * N, K] -> [G, M, N]`, and every malformed
/// operand is rejected by name, so a grouped chain that does not block the weight the way the activation
/// groups can never reach a planner or a kernel.
#[test]
fn grouped_dense_contraction_types_blocks_and_rejects_malformed_operands() {
    let op = OpKind::GroupedDenseContraction {
        weight: DType::BF16,
        groups: 3,
        precision: crate::precision::OperandPrecision::Exact,
    };
    let weight = TensorType::new(vec![12, 5], DType::BF16);
    assert_eq!(
        op.infer(&[f(&[3, 2, 5]), weight.clone()]),
        Ok(f(&[3, 2, 4]))
    );
    // The activation groups differently from the op.
    assert!(matches!(
        op.infer(&[f(&[2, 2, 5]), weight.clone()]),
        Err(ShapeError::DenseContractionActivation { expected_k: 5, .. })
    ));
    // Not a `[groups, M, K]` activation.
    assert!(matches!(
        op.infer(&[f(&[3, 5]), weight.clone()]),
        Err(ShapeError::DenseContractionActivation { .. })
    ));
    // Weight rows that do not split into the groups.
    assert!(matches!(
        op.infer(&[f(&[3, 2, 5]), TensorType::new(vec![10, 5], DType::BF16)]),
        Err(ShapeError::GroupedDenseContractionGroups {
            groups: 3,
            rows: 10
        })
    ));
    // A weight already blocked: the op blocks it itself.
    assert!(matches!(
        op.infer(&[f(&[3, 2, 5]), TensorType::new(vec![3, 4, 5], DType::BF16)]),
        Err(ShapeError::DenseContractionWeightRank { .. })
    ));
    // A weight dtype that is not the op's own table row.
    assert!(matches!(
        op.infer(&[f(&[3, 2, 5]), f(&[12, 5])]),
        Err(ShapeError::DenseContractionDtype {
            operand: "weight",
            ..
        })
    ));
    // Any arithmetic float weight types; whether a target has grouped device rows for it is the planner's
    // refusal. An integer or storage-only weight is not a weight.
    for dtype in [DType::F32, DType::F16] {
        assert_eq!(
            OpKind::GroupedDenseContraction {
                weight: dtype,
                groups: 3,
                precision: crate::precision::OperandPrecision::Exact
            }
            .infer(&[f(&[3, 2, 5]), TensorType::new(vec![12, 5], dtype)]),
            Ok(f(&[3, 2, 4])),
            "{dtype:?}"
        );
    }
    for dtype in [DType::I32, DType::E4M3FN] {
        assert!(matches!(
            OpKind::GroupedDenseContraction { weight: dtype, groups: 3, precision: crate::precision::OperandPrecision::Exact }
                .infer(&[f(&[3, 2, 5]), TensorType::new(vec![12, 5], dtype)]),
            Err(ShapeError::DenseContractionWeightDtype { actual }) if actual == dtype
        ));
    }
    // No groups at all.
    assert!(matches!(
        OpKind::GroupedDenseContraction {
            weight: DType::BF16,
            groups: 0,
            precision: crate::precision::OperandPrecision::Exact
        }
        .infer(&[f(&[0, 2, 5]), weight]),
        Err(ShapeError::GroupedDenseContractionGroups { groups: 0, .. })
    ));
}

/// Card 380 FR-001. Every other operand condition is rejected by name, so a malformed contraction can
/// never reach a planner or a kernel.
#[test]
fn dense_contraction_rejects_malformed_operands() {
    let op = OpKind::DenseContraction {
        weight: DType::BF16,
        precision: crate::precision::OperandPrecision::Exact,
    };
    let weight = TensorType::new(vec![7, 5], DType::BF16);
    // A narrowed activation: the card 376 definition keeps it F32 and never rounds it.
    assert!(matches!(
        op.infer(&[TensorType::new(vec![1, 3, 5], DType::BF16), weight.clone()]),
        Err(ShapeError::DenseContractionDtype {
            operand: "activation",
            ..
        })
    ));
    // A weight whose declared dtype disagrees with the operation's own table row.
    assert!(matches!(
        op.infer(&[f(&[1, 3, 5]), f(&[7, 5])]),
        Err(ShapeError::DenseContractionDtype {
            operand: "weight",
            ..
        })
    ));
    // A batched weight: the kernel indexes one `[N, K]` matrix.
    assert!(matches!(
        op.infer(&[f(&[1, 3, 5]), TensorType::new(vec![2, 7, 5], DType::BF16)]),
        Err(ShapeError::DenseContractionWeightRank { .. })
    ));
    // A contraction-axis mismatch.
    assert!(matches!(
        op.infer(&[f(&[1, 3, 4]), weight.clone()]),
        Err(ShapeError::DenseContractionActivation { expected_k: 5, .. })
    ));
    // A rank-1 activation has no M axis.
    assert!(matches!(
        op.infer(&[f(&[5]), weight.clone()]),
        Err(ShapeError::DenseContractionActivation { .. })
    ));
    assert!(op.infer(&[f(&[1, 3, 5])]).is_err());
}

#[test]
fn packed_dequant_inference_uses_two_source_packed_formats() {
    for (index, format) in two_source_formats().into_iter().enumerate() {
        let logical = if index % 2 == 0 { [2, 256] } else { [3, 129] };
        let descriptor = PackedWeight::try_new(format, logical).unwrap();
        let inputs = [
            TensorType::new(
                descriptor
                    .source_shape(SourceRole::Planar(PlanarRole::Codes))
                    .to_vec(),
                DType::I8,
            ),
            TensorType::new(
                descriptor
                    .source_shape(SourceRole::Planar(PlanarRole::Scale))
                    .to_vec(),
                DType::I8,
            ),
        ];
        assert_eq!(
            OpKind::PackedDequant { descriptor }.infer(&inputs),
            Ok(TensorType::f32(logical.to_vec()))
        );
        let mut wrong = inputs.clone();
        wrong[1].shape[1] += 1;
        assert!(matches!(
            OpKind::PackedDequant { descriptor }.infer(&wrong),
            Err(ShapeError::PackedDequantOperand {
                role: SourceRole::Planar(PlanarRole::Scale),
                field: "shape",
                ..
            })
        ));

        let mut malformed = Vec::new();
        let mut weight_dtype = inputs.clone();
        weight_dtype[0].dtype = DType::F32;
        malformed.push((SourceRole::Planar(PlanarRole::Codes), "dtype", weight_dtype));
        let mut weight_shape = inputs.clone();
        weight_shape[0].shape[1] += 1;
        malformed.push((SourceRole::Planar(PlanarRole::Codes), "shape", weight_shape));
        let mut scale_dtype = inputs.clone();
        scale_dtype[1].dtype = DType::F32;
        malformed.push((SourceRole::Planar(PlanarRole::Scale), "dtype", scale_dtype));
        for (expected_role, expected_field, malformed_inputs) in malformed {
            assert!(matches!(
                OpKind::PackedDequant { descriptor }.infer(&malformed_inputs),
                Err(ShapeError::PackedDequantOperand { role, field, .. })
                    if role == expected_role && field == expected_field
            ));
        }
        assert_eq!(
            OpKind::PackedDequant { descriptor }.infer(&inputs[..1]),
            Err(ShapeError::Arity {
                expected: 2,
                got: 1,
            })
        );
    }
}

/// SC-002: `PackedDequant::infer` has no positional slots - operand `i` is checked against
/// `descriptor.sources()[i]`'s role, so a block format (one `Blocks` source), a registered
/// E4M3/E2M1 cell (`Codes`, `Scale`), and GPTQ/AWQ (`Codes`, `Zero`, `Scale`, and act-order's
/// `GroupIndex`) all infer through the same code with the arity their own descriptor names - not
/// a hardcoded two. Mutation: drop the per-role loop and go back to reading `ins[0]`/`ins[1]` as
/// `Codes`/`Scale` unconditionally; a one-source block format's single operand would then be
/// checked against `Codes`'s shape instead of `Blocks`'s and this row goes red (a block format's
/// `Blocks` source shape differs from any planar `Codes` shape it could be confused with).
#[test]
fn packed_dequant_inference_has_no_positional_slots() {
    use poot_quant::{GroupMap, WeightFormat};

    fn nonzero(value: usize) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(value).unwrap()
    }

    for (format, shape) in [
        (WeightFormat::Q4_0, [3, 64]),
        (WeightFormat::Q6_K, [2, 256]),
        (
            WeightFormat::Gptq {
                groups: GroupMap::Contiguous { size: nonzero(8) },
            },
            [8, 16],
        ),
        (
            WeightFormat::Gptq {
                groups: GroupMap::Indexed { groups: nonzero(2) },
            },
            [8, 16],
        ),
        (
            WeightFormat::Awq {
                group_size: nonzero(8),
            },
            [8, 16],
        ),
    ] {
        let descriptor = PackedWeight::try_new(format, shape).unwrap();
        let roles = descriptor.sources();
        let inputs: Vec<TensorType> = roles
            .iter()
            .map(|&role| TensorType::new(descriptor.source_shape(role).to_vec(), DType::I8))
            .collect();
        assert_eq!(
            OpKind::PackedDequant { descriptor }.infer(&inputs),
            Ok(TensorType::f32(shape.to_vec())),
            "{format:?}"
        );
        assert_eq!(
            OpKind::PackedDequant { descriptor }.infer(&inputs[..inputs.len() - 1]),
            Err(ShapeError::Arity {
                expected: roles.len(),
                got: roles.len() - 1,
            }),
            "{format:?}"
        );
        // Mutating the dtype of the LAST operand must name that operand's own role, not the
        // first role a hardcoded two-slot reading would report.
        let mut wrong_dtype = inputs.clone();
        let last = wrong_dtype.len() - 1;
        wrong_dtype[last].dtype = DType::F32;
        assert_eq!(
            OpKind::PackedDequant { descriptor }.infer(&wrong_dtype),
            Err(ShapeError::PackedDequantOperand {
                role: roles[last],
                field: "dtype",
                expected: Box::new(inputs[last].clone()),
                actual: Box::new(wrong_dtype[last].clone()),
            }),
            "{format:?}"
        );
    }
}

#[test]
fn packed_contraction_requires_f32_activation_and_output() {
    let descriptor = PackedWeight::try_new(WeightFormat::E2m1Row32, [3, 35]).unwrap();
    let carriers = [
        TensorType::new(
            descriptor
                .source_shape(SourceRole::Planar(PlanarRole::Codes))
                .to_vec(),
            DType::I8,
        ),
        TensorType::new(
            descriptor
                .source_shape(SourceRole::Planar(PlanarRole::Scale))
                .to_vec(),
            DType::I8,
        ),
    ];
    let operation = OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Blocks(1),
        precision: crate::precision::OperandPrecision::Exact,
    };
    let output = operation
        .infer(&[
            TensorType::f32(vec![2, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ])
        .unwrap();
    assert_eq!(output, TensorType::f32(vec![2, 3]));
    for dtype in [DType::BF16, DType::F16, DType::I32, DType::I8] {
        assert_eq!(
            operation.infer(&[
                TensorType::new(vec![2, 35], dtype),
                carriers[0].clone(),
                carriers[1].clone(),
            ]),
            Err(ShapeError::PackedContractionDtype {
                operand: "activation",
                actual: dtype,
            })
        );
    }
}

#[test]
fn packed_contraction_blocks_require_rank_three_activation() {
    let descriptor = PackedWeight::try_new(WeightFormat::E2m1Row32, [8, 35]).unwrap();
    let carriers = [
        TensorType::new(
            descriptor
                .source_shape(SourceRole::Planar(PlanarRole::Codes))
                .to_vec(),
            DType::I8,
        ),
        TensorType::new(
            descriptor
                .source_shape(SourceRole::Planar(PlanarRole::Scale))
                .to_vec(),
            DType::I8,
        ),
    ];
    let blocked = OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Blocks(4),
        precision: crate::precision::OperandPrecision::Exact,
    };
    // out=8, blocks=4 -> block_out=2. A well-formed [blocks, m, k] activation infers
    // [blocks, m, block_out].
    let output = blocked
        .infer(&[
            TensorType::f32(vec![4, 5, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ])
        .unwrap();
    assert_eq!(output, TensorType::f32(vec![4, 5, 2]));

    // Rank 2 (the dense shape) is rejected once blocks > 1: the leading block axis is required.
    assert!(matches!(
        blocked.infer(&[
            TensorType::f32(vec![5, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ]),
        Err(ShapeError::PackedContractionActivation { expected_k: 35, .. })
    ));
    // A leading extent that disagrees with `blocks` is rejected too.
    assert!(matches!(
        blocked.infer(&[
            TensorType::f32(vec![3, 5, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ]),
        Err(ShapeError::PackedContractionActivation { expected_k: 35, .. })
    ));

    let indivisible = OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Blocks(3),
        precision: crate::precision::OperandPrecision::Exact,
    };
    assert_eq!(
        indivisible.infer(&[
            TensorType::f32(vec![3, 5, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ]),
        Err(ShapeError::PackedContractionBlocks { out: 8, blocks: 3 })
    );
    let zero_blocks = OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::Blocks(0),
        precision: crate::precision::OperandPrecision::Exact,
    };
    assert_eq!(
        zero_blocks.infer(&[
            TensorType::f32(vec![5, 35]),
            carriers[0].clone(),
            carriers[1].clone(),
        ]),
        Err(ShapeError::PackedContractionBlocks { out: 8, blocks: 0 })
    );
}

/// An indexed packed contraction (`rows: Indexed`) types `x [M, K]`, ids `[M]` and one expert-stacked,
/// word-padded carrier per source role to `[M, out]`; a carrier of the per-expert (unstacked) type, one
/// with the wrong expert count, or ids of the wrong length is refused by name.
#[test]
fn indexed_packed_contraction_types_stacked_carriers() {
    // Q8_0, out=3, K=32: 102 bytes per expert, padded to 104.
    let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [3, 32]).unwrap();
    let experts = 3;
    let slab = descriptor.slab_bytes(SourceRole::Blocks);
    assert_eq!(slab, 104);
    let stacked = TensorType::new(vec![experts, slab], DType::I8);
    let operation = OpKind::PackedContraction {
        descriptor,
        rows: ContractionRows::per_row(experts),
        precision: crate::precision::OperandPrecision::Exact,
    };
    let x = TensorType::f32(vec![5, 32]);
    let ids = TensorType::new(vec![5], DType::I32);
    assert_eq!(
        operation.infer(&[x.clone(), ids.clone(), stacked.clone()]),
        Ok(TensorType::f32(vec![5, 3]))
    );
    let per_expert = TensorType::new(
        descriptor.source_shape(SourceRole::Blocks).to_vec(),
        DType::I8,
    );
    for (label, carrier) in [
        ("per-expert shape", per_expert),
        ("two experts", TensorType::new(vec![2, slab], DType::I8)),
        ("unpadded", TensorType::new(vec![experts, 102], DType::I8)),
    ] {
        assert!(
            matches!(
                operation.infer(&[x.clone(), ids.clone(), carrier]),
                Err(ShapeError::PackedStackOperand { .. })
            ),
            "{label}"
        );
    }
    assert_eq!(
        operation.infer(&[
            x.clone(),
            TensorType::new(vec![4], DType::I32),
            stacked.clone()
        ]),
        Err(ShapeError::OperandDim {
            op: "PackedContraction",
            operand: "ids",
            dim: 0,
            expected: 5,
            actual: 4,
        })
    );
    assert_eq!(
        OpKind::PackedContraction {
            descriptor,
            rows: ContractionRows::per_row(0),
            precision: crate::precision::OperandPrecision::Exact
        }
        .infer(&[x, ids, stacked]),
        Err(ShapeError::PackedStackExperts)
    );
}

#[test]
fn e4m3fn_cast_preserves_logical_shape() {
    let input = TensorType::new(vec![2, 5], DType::F32);
    let stored = OpKind::Cast { to: DType::E4M3FN }
        .infer(std::slice::from_ref(&input))
        .unwrap();
    assert_eq!(stored, TensorType::new(vec![2, 5], DType::E4M3FN));
    let widened = OpKind::Cast { to: DType::F32 }
        .infer(std::slice::from_ref(&stored))
        .unwrap();
    assert_eq!(widened, input);
}

#[test]
fn reshape_rejects_input_or_output_element_count_overflow_without_panicking() {
    let overflowing = vec![usize::MAX, 2];
    assert!(matches!(
        OpKind::Reshape {
            shape: vec![1]
        }
        .infer(&[f(&overflowing)]),
        Err(ShapeError::ReshapeElementCountOverflow { shape }) if shape == overflowing
    ));
    assert!(matches!(
        OpKind::Reshape {
            shape: overflowing.clone()
        }
        .infer(&[f(&[1])]),
        Err(ShapeError::ReshapeElementCountOverflow { shape }) if shape == overflowing
    ));
}

#[test]
fn matmul_contract_mismatch() {
    let e = OpKind::matmul()
        .infer(&[f(&[1, 1, 896]), f(&[897, 896])])
        .unwrap_err();
    assert!(matches!(e, ShapeError::MatMulContract { .. }));
}

/// Card 623 (R466-011 follow-up, SC-002): `MatMul` rejects a storage-only (`E4M3FN`) or packed
/// (`I8`) operand the same way `Unary`/`Binary`/`Reduce` already do (Card 529). The baseline (before
/// this card) accepted either dtype from `MatMul`, per the 529 review's probe.
#[test]
fn matmul_rejects_a_storage_only_or_packed_operand() {
    for bad_dtype in [DType::E4M3FN, DType::I8] {
        let bad = TensorType::new(vec![2, 3], bad_dtype);
        assert!(matches!(
            OpKind::matmul().infer(&[bad.clone(), f(&[3, 4])]),
            Err(ShapeError::DtypeOp { op: "MatMul", dtype }) if dtype == bad_dtype
        ));
        assert!(matches!(
            OpKind::matmul().infer(&[f(&[2, 3]), bad]),
            Err(ShapeError::DtypeOp { op: "MatMul", dtype }) if dtype == bad_dtype
        ));
    }
}

/// Card 623 (R466-011, SC-001): `MatMul` accepts same-arithmetic-dtype operands and the one stated
/// mixed exception (F32 activation x BF16/F16 weight, per `matmul_operand_dtypes_allowed`'s doc
/// comment), and rejects every other pairing with a typed error naming both dtypes. The baseline
/// (before this card) followed operand A's dtype with no comparison at all, so a mismatched pair like
/// F32 x BF16 (in either direction) or F16 x BF16 was silently accepted.
#[test]
fn matmul_accepts_only_the_closed_operand_dtype_set() {
    // Allowed: same arithmetic dtype.
    for dt in [DType::F32, DType::BF16, DType::F16] {
        assert!(
            OpKind::matmul()
                .infer(&[
                    TensorType::new(vec![2, 3], dt),
                    TensorType::new(vec![3, 4], dt)
                ])
                .is_ok(),
            "{dt} x {dt} must be allowed"
        );
    }
    // Allowed: the stated F32-activation x BF16/F16-weight exception (fold_dense_contractions,
    // to_f16).
    for weight_dt in [DType::BF16, DType::F16] {
        assert!(
            OpKind::matmul()
                .infer(&[f(&[2, 3]), TensorType::new(vec![3, 4], weight_dt)])
                .is_ok(),
            "F32 x {weight_dt} must be allowed"
        );
    }
    // Rejected: the exception does not run in reverse, and unrelated arithmetic pairs are not
    // silently widened either.
    let rejected = [
        (DType::BF16, DType::F32), // reverse of the stated exception
        (DType::F16, DType::BF16),
        (DType::I32, DType::F32),
    ];
    for (a_dt, b_dt) in rejected {
        assert!(
            matches!(
                OpKind::matmul().infer(&[
                    TensorType::new(vec![2, 3], a_dt),
                    TensorType::new(vec![3, 4], b_dt)
                ]),
                Err(ShapeError::MatMulOperandDtype { a, b }) if a == a_dt && b == b_dt
            ),
            "{a_dt} x {b_dt} must be rejected"
        );
    }
}

/// A matmul over two operands of one narrow float dtype stores that dtype.
#[test]
fn a_matmul_stores_its_first_operands_dtype() {
    assert_eq!(
        OpKind::matmul()
            .infer(&[
                TensorType::new(vec![2, 3], DType::BF16),
                TensorType::new(vec![3, 4], DType::BF16)
            ])
            .unwrap()
            .dtype,
        DType::BF16
    );
}

#[test]
fn attention_rejects_a_kv_or_mask_dtype_mismatch() {
    let op = OpKind::Attention(AttentionAttrs::new(1, 1.0, None));
    let (q, k, v, mask) = (
        f(&[1, 1, 1, 4]),
        f(&[1, 1, 3, 4]),
        f(&[1, 1, 3, 4]),
        f(&[1, 1, 1, 3]),
    );
    assert!(
        op.infer(&[q.clone(), k.clone(), v.clone(), mask.clone()])
            .is_ok()
    );

    // POOT-1395: an F32 attention reads a half-width cache, widening on load; any other key or value
    // dtype is a typed refusal naming the operand.
    let narrow = |dtype| TensorType::new(vec![1, 1, 3, 4], dtype);
    for dtype in [DType::F16, DType::BF16] {
        assert!(
            op.infer(&[q.clone(), narrow(dtype), narrow(dtype), mask.clone()])
                .is_ok(),
            "{dtype:?} cache"
        );
    }
    assert!(matches!(
        op.infer(&[q.clone(), narrow(DType::I32), v.clone(), mask.clone()]),
        Err(ShapeError::AttentionDtype {
            operand: "k",
            expected: DType::F32,
            actual: DType::I32
        })
    ));
    assert!(matches!(
        op.infer(&[q.clone(), k.clone(), narrow(DType::F64), mask.clone()]),
        Err(ShapeError::AttentionDtype {
            operand: "v",
            expected: DType::F32,
            actual: DType::F64
        })
    ));
    // Only an F32 query widens: a BF16 query reads no F16 cache.
    let bf16_q = TensorType::new(vec![1, 1, 1, 4], DType::BF16);
    assert!(matches!(
        op.infer(&[
            bf16_q,
            narrow(DType::F16),
            narrow(DType::BF16),
            narrow(DType::BF16)
        ]),
        Err(ShapeError::AttentionDtype {
            operand: "k",
            expected: DType::BF16,
            actual: DType::F16
        })
    ));

    let bf16_mask = TensorType::new(vec![1, 1, 1, 3], DType::BF16);
    assert!(matches!(
        op.infer(&[q, k, v, bf16_mask]),
        Err(ShapeError::AttentionDtype {
            operand: "mask",
            expected: DType::F32,
            actual: DType::BF16
        })
    ));
}

/// A sink types over the per-head `[Hq]` logits that follow every other operand: the output is the
/// sinkless one's, and a missing operand, a logit vector of another width and one of another dtype are
/// typed refusals naming it.
#[test]
fn a_sink_attention_types_over_per_head_logits_and_refuses_each_disagreement() {
    let op = OpKind::Attention(AttentionAttrs {
        sink: SinkOperand::PerHead,
        ..AttentionAttrs::new(2, 1.0, None)
    });
    let ok = [
        f(&[2, 4, 1, 8]),
        f(&[2, 2, 6, 8]),
        f(&[2, 2, 6, 8]),
        f(&[2, 1, 1, 6]),
        f(&[4]),
    ];
    assert_eq!(op.infer(&ok).unwrap(), f(&[2, 4, 1, 8]));
    assert!(matches!(op.infer(&ok[..4]), Err(ShapeError::Arity { .. })));
    let mut wide = ok.clone();
    wide[4] = f(&[2]);
    assert!(matches!(
        op.infer(&wide),
        Err(ShapeError::AttentionOperand {
            operand: "sinks",
            ..
        })
    ));
    for narrow in [DType::BF16, DType::F16] {
        let mut narrow_sinks = ok.clone();
        narrow_sinks[4] = TensorType::new(vec![4], narrow);
        assert_eq!(op.infer(&narrow_sinks).unwrap(), f(&[2, 4, 1, 8]));
    }
    let mut bad_dtype = ok.clone();
    bad_dtype[4] = TensorType::new(vec![4], DType::I32);
    assert!(matches!(
        op.infer(&bad_dtype),
        Err(ShapeError::AttentionDtype {
            operand: "sinks",
            ..
        })
    ));
    // With a live bound the logits follow the length.
    let live = OpKind::Attention(AttentionAttrs {
        sink: SinkOperand::PerHead,
        bound: KvBound::Live,
        ..AttentionAttrs::new(2, 1.0, None)
    });
    let with_len = [
        ok[0].clone(),
        ok[1].clone(),
        ok[2].clone(),
        ok[3].clone(),
        TensorType::new(vec![2], DType::I32),
        ok[4].clone(),
    ];
    assert_eq!(live.infer(&with_len).unwrap(), f(&[2, 4, 1, 8]));
}

/// A causal mask types over the I32 `[B,Lq]` positions in the mask's place: the output is the additive
/// one's, and positions of another dtype, another shape or a zero window are typed refusals naming them.
#[test]
fn a_causal_attention_types_over_query_positions_and_refuses_each_disagreement() {
    let causal = |window| {
        OpKind::Attention(AttentionAttrs {
            mask: MaskOperand::Causal { window },
            ..AttentionAttrs::new(2, 1.0, None)
        })
    };
    let positions = |shape: &[usize], dtype| TensorType::new(shape.to_vec(), dtype);
    let operands = |positions: TensorType| {
        [
            f(&[2, 4, 3, 8]),
            f(&[2, 2, 6, 8]),
            f(&[2, 2, 6, 8]),
            positions,
        ]
    };
    let ok = operands(positions(&[2, 3], DType::I32));
    assert_eq!(causal(None).infer(&ok).unwrap(), f(&[2, 4, 3, 8]));
    assert_eq!(causal(Some(4)).infer(&ok).unwrap(), f(&[2, 4, 3, 8]));
    assert!(matches!(
        causal(None).infer(&operands(f(&[2, 3]))),
        Err(ShapeError::AttentionDtype {
            operand: "positions",
            ..
        })
    ));
    for wrong in [&[1usize, 3][..], &[2, 1], &[2, 1, 3, 6]] {
        assert!(
            matches!(
                causal(None).infer(&operands(positions(wrong, DType::I32))),
                Err(ShapeError::AttentionOperand {
                    operand: "positions",
                    ..
                })
            ),
            "{wrong:?}"
        );
    }
    assert!(matches!(
        causal(Some(0)).infer(&ok),
        Err(ShapeError::AttentionOperand {
            operand: "positions",
            ..
        })
    ));
}

/// A paged key types over `[S,Hkv,D]` pools and the `[B,Lk/block]` I32 block table: the output is the dense one's,
/// and every operand that disagrees with the pool or the map is a typed refusal naming it.
#[test]
fn a_paged_attention_types_over_pools_and_a_block_table_and_refuses_each_disagreement() {
    let op = OpKind::Attention(AttentionAttrs {
        key: KeyLayout::Paged {
            block: NonZeroUsize::new(2).unwrap(),
        },
        ..AttentionAttrs::new(2, 1.0, None)
    });
    let i32_map = |shape: &[usize]| TensorType::new(shape.to_vec(), DType::I32);
    let q = f(&[2, 4, 1, 8]);
    let mask = f(&[2, 1, 1, 6]);
    let ok = [
        q.clone(),
        f(&[9, 2, 8]),
        f(&[9, 2, 5]),
        mask.clone(),
        i32_map(&[2, 3]),
    ];
    assert_eq!(op.infer(&ok).unwrap(), f(&[2, 4, 1, 5]));

    let refused = |operand: usize, replacement: TensorType| {
        let mut ins = ok.clone();
        ins[operand] = replacement;
        op.infer(&ins)
    };
    // The key pool's head width must be the query's, its head count `Hq / n_rep`.
    assert!(matches!(
        refused(1, f(&[9, 2, 7])),
        Err(ShapeError::AttentionOperand { operand: "k", .. })
    ));
    assert!(matches!(
        refused(1, f(&[9, 3, 8])),
        Err(ShapeError::AttentionOperand { operand: "k", .. })
    ));
    // The value pool has the key pool's slots and head count.
    assert!(matches!(
        refused(2, f(&[8, 2, 5])),
        Err(ShapeError::AttentionOperand { operand: "v", .. })
    ));
    // The block table is I32 `[B, Lk / block]`, `Lk` the mask's key width.
    assert!(matches!(
        refused(4, f(&[2, 3])),
        Err(ShapeError::AttentionDtype {
            operand: "read",
            expected: DType::I32,
            actual: DType::F32
        })
    ));
    assert!(matches!(
        refused(4, i32_map(&[3, 3])),
        Err(ShapeError::AttentionOperand {
            operand: "read",
            ..
        })
    ));
    assert!(matches!(
        refused(3, f(&[2, 1, 1, 7])),
        Err(ShapeError::AttentionOperand {
            operand: "mask",
            ..
        })
    ));
    // A paged key without its block table is an arity error, not a dense read of the pool.
    assert!(matches!(op.infer(&ok[..4]), Err(ShapeError::Arity { .. })));
}

/// Card 623 (R466-011 follow-up, SC-004): `Rope` rejects a dtype mismatch between `x` and
/// `cos`/`sin`, naming the mismatched operand. The baseline (before this card) accepted any dtype
/// pairing since `infer_rope` never checked operand dtypes at all.
#[test]
fn rope_rejects_a_cos_or_sin_dtype_mismatch() {
    let op = OpKind::Rope { rot: 4 };
    let (x, cos, sin) = (f(&[1, 1, 1, 4]), f(&[4]), f(&[4]));
    assert!(op.infer(&[x.clone(), cos.clone(), sin.clone()]).is_ok());

    let bf16_cos = TensorType::new(vec![4], DType::BF16);
    assert!(matches!(
        op.infer(&[x.clone(), bf16_cos, sin.clone()]),
        Err(ShapeError::RopeDtype {
            operand: "cos",
            expected: DType::F32,
            actual: DType::BF16
        })
    ));

    let bf16_sin = TensorType::new(vec![4], DType::BF16);
    assert!(matches!(
        op.infer(&[x, cos, bf16_sin]),
        Err(ShapeError::RopeDtype {
            operand: "sin",
            expected: DType::F32,
            actual: DType::BF16
        })
    ));
}

#[test]
fn reduce_keepdim() {
    let out = OpKind::Reduce {
        op: RedOp::Sum,
        axis: 2,
        keepdim: true,
    }
    .infer(&[f(&[1, 1, 896])])
    .unwrap();
    assert_eq!(out.shape, vec![1, 1, 1]);
}

#[test]
fn exact_i32_binary_inference_is_typed_and_broadcasts_normally() {
    let i = |shape: &[usize]| TensorType::new(shape.to_vec(), DType::I32);
    for op in [
        ElementwiseBinOp::Add,
        ElementwiseBinOp::Sub,
        ElementwiseBinOp::Mul,
        ElementwiseBinOp::Max,
        ElementwiseBinOp::Ge,
        ElementwiseBinOp::GeU,
        ElementwiseBinOp::RemU,
        ElementwiseBinOp::And,
        ElementwiseBinOp::Or,
        ElementwiseBinOp::Xor,
        ElementwiseBinOp::Shl,
        ElementwiseBinOp::Shr,
    ] {
        let out = OpKind::Binary(op).infer(&[i(&[2, 1]), i(&[3])]).unwrap();
        assert_eq!(out, i(&[2, 3]), "{op:?}");
    }

    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::Div).infer(&[i(&[2]), i(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Binary(Div)",
            dtype: DType::I32
        })
    ));
    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::GeU).infer(&[f(&[2]), f(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Binary(GeU)",
            dtype: DType::F32
        })
    ));
    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::RemU).infer(&[f(&[2]), f(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Binary(RemU)",
            dtype: DType::F32
        })
    ));
    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::And).infer(&[f(&[2]), f(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Binary(And)",
            dtype: DType::F32
        })
    ));
    assert!(matches!(
        OpKind::Unary(ElementwiseUnOp::Not).infer(&[f(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Unary(Not)",
            dtype: DType::F32
        })
    ));
    assert_eq!(
        OpKind::Unary(ElementwiseUnOp::Not)
            .infer(&[i(&[2])])
            .unwrap(),
        i(&[2])
    );
    assert_eq!(
        OpKind::Select
            .infer(&[i(&[2, 1]), i(&[3]), i(&[])])
            .unwrap(),
        i(&[2, 3])
    );
    // The condition is an I32 word; the branches share one dtype and the result carries it.
    assert_eq!(
        OpKind::Select
            .infer(&[i(&[2, 1]), f(&[3]), f(&[])])
            .unwrap(),
        f(&[2, 3])
    );
    assert!(matches!(
        OpKind::Select.infer(&[f(&[2]), f(&[2]), f(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Select",
            dtype: DType::F32
        })
    ));
    assert!(matches!(
        OpKind::Select.infer(&[i(&[2]), f(&[2]), i(&[2])]),
        Err(ShapeError::Dtype { .. })
    ));
    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::Add).infer(&[i(&[2]), TensorType::scalar(DType::F32)]),
        Err(ShapeError::Dtype { .. })
    ));
    assert!(matches!(
        OpKind::Binary(ElementwiseBinOp::Add).infer(&[f(&[2]), i(&[2])]),
        Err(ShapeError::Dtype { .. })
    ));
    assert!(matches!(
        OpKind::Unary(ElementwiseUnOp::Neg).infer(&[i(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Unary",
            dtype: DType::I32
        })
    ));
    assert!(matches!(
        OpKind::Reduce {
            op: RedOp::Sum,
            axis: 0,
            keepdim: false
        }
        .infer(&[i(&[2])]),
        Err(ShapeError::DtypeOp {
            op: "Reduce",
            dtype: DType::I32
        })
    ));

    // The established float-tensor/I32-literal coercion remains valid, and only for a literal: the same
    // rank-0 I32 as a value is a real tensor and must agree with the float one (R2-L01-005).
    let operand_types = [f(&[2]), TensorType::scalar(DType::I32)];
    let second_is_literal = |index: usize| index == 1;
    assert_eq!(
        OpKind::Binary(ElementwiseBinOp::Add)
            .infer(Operands::new(&operand_types, &second_is_literal))
            .unwrap(),
        f(&[2])
    );
    assert_eq!(
        OpKind::Binary(ElementwiseBinOp::Add).infer(&operand_types),
        Err(ShapeError::Dtype {
            a: f(&[2]),
            b: TensorType::scalar(DType::I32),
        })
    );
}

#[test]
fn broadcast_rejects_rank_and_non_unit_extent_shrinking() {
    for (source, target) in [(vec![2, 3], vec![3]), (vec![2, 1], vec![1, 3])] {
        let err = OpKind::Broadcast {
            shape: target.clone(),
        }
        .infer(&[f(&source)])
        .unwrap_err();
        assert_eq!(
            err,
            ShapeError::Broadcast {
                a: source,
                b: target,
            }
        );
    }
}

#[test]
fn broadcast_accepts_directional_expansion_edge_cases() {
    for (source, target) in [
        (vec![], vec![]),
        (vec![], vec![2, 3]),
        (vec![3], vec![2, 3]),
        (vec![2, 1], vec![2, 3]),
        (vec![1, 3, 1], vec![2, 3, 4]),
        (vec![2, 3], vec![2, 3]),
    ] {
        let out = OpKind::Broadcast {
            shape: target.clone(),
        }
        .infer(&[TensorType::new(source, DType::BF16)])
        .unwrap();
        assert_eq!(out, TensorType::new(target, DType::BF16));
    }
}

#[test]
fn e4m3fn_broadcast_keeps_the_generic_directional_shape_rejections() {
    for (source, target) in [(vec![2, 3], vec![3]), (vec![2, 1], vec![1, 3])] {
        let err = OpKind::Broadcast {
            shape: target.clone(),
        }
        .infer(&[TensorType::new(source.clone(), DType::E4M3FN)])
        .unwrap_err();
        assert_eq!(
            err,
            ShapeError::Broadcast {
                a: source,
                b: target,
            }
        );
    }
}

#[test]
fn gather_scalar_drops_axis() {
    let out = OpKind::Gather { axis: 0 }
        .infer(&[f(&[151936, 896]), TensorType::scalar(DType::I32)])
        .unwrap();
    assert_eq!(out.shape, vec![896]);
}

#[test]
fn concat_sums_axis() {
    let out = OpKind::Concat { axis: 2 }
        .infer(&[f(&[1, 2, 9, 64]), f(&[1, 2, 1, 64])])
        .unwrap();
    assert_eq!(out.shape, vec![1, 2, 10, 64]);
}

#[test]
fn concat_rejects_rank_mismatch_without_panicking() {
    // A later operand with rank <= axis would panic on `t.shape[axis]`; infer must return a ShapeError instead.
    // axis=2 is valid for the rank-3 first operand but out of range for the rank-2 second.
    let e = OpKind::Concat { axis: 2 }.infer(&[f(&[1, 2, 3]), f(&[1, 2])]);
    assert!(
        matches!(
            e,
            Err(ShapeError::OperandRank {
                expected: 3,
                actual: 2,
                ..
            })
        ),
        "got {e:?}"
    );
    // A rank mismatch that does not put axis out of range must also be rejected.
    let e2 = OpKind::Concat { axis: 0 }.infer(&[f(&[2, 3]), f(&[2, 3, 4])]);
    assert!(
        matches!(
            e2,
            Err(ShapeError::OperandRank {
                expected: 2,
                actual: 3,
                ..
            })
        ),
        "got {e2:?}"
    );
}

#[test]
fn transpose_permutes_and_rejects_bad_perm() {
    // a valid permutation reorders the shape.
    let out = OpKind::Transpose { perm: vec![1, 0] }
        .infer(&[f(&[3, 4])])
        .unwrap();
    assert_eq!(out.shape, vec![4, 3]);
    let out3 = OpKind::Transpose {
        perm: vec![2, 0, 1],
    }
    .infer(&[f(&[3, 4, 5])])
    .unwrap();
    assert_eq!(out3.shape, vec![5, 3, 4]);
    // right length but an OUT-OF-RANGE index: must be ShapeError::Perm, not an OOB panic.
    let e = OpKind::Transpose { perm: vec![0, 2] }.infer(&[f(&[3, 4])]);
    assert!(matches!(e, Err(ShapeError::Perm { .. })), "got {e:?}");
    // right length, in range, but a DUPLICATE index: not a permutation (would drop an axis) -> Perm.
    let e2 = OpKind::Transpose { perm: vec![0, 0] }.infer(&[f(&[3, 4])]);
    assert!(matches!(e2, Err(ShapeError::Perm { .. })), "got {e2:?}");
    // wrong length is still rejected.
    let e3 = OpKind::Transpose { perm: vec![0] }.infer(&[f(&[3, 4])]);
    assert!(matches!(e3, Err(ShapeError::Perm { .. })), "got {e3:?}");
}

#[test]
fn dyn_update_slice_keeps_operand_type() {
    // write a [2,1,4] slot into a [2,16,4] cache at axis 1: result is the cache's type.
    let out = OpKind::DynamicUpdateSlice { axis: 1 }
        .infer(&[
            f(&[2, 16, 4]),
            f(&[2, 1, 4]),
            TensorType::scalar(DType::I32),
        ])
        .unwrap();
    assert_eq!(out.shape, vec![2, 16, 4]);
}

#[test]
fn dyn_update_slice_rejects_oversize_update() {
    // update extent on the axis exceeds the operand: error.
    let e = OpKind::DynamicUpdateSlice { axis: 1 }
        .infer(&[
            f(&[2, 16, 4]),
            f(&[2, 17, 4]),
            TensorType::scalar(DType::I32),
        ])
        .unwrap_err();
    assert!(matches!(e, ShapeError::UpdateSlice { .. }));
    // non-axis dim mismatch: error.
    let e = OpKind::DynamicUpdateSlice { axis: 1 }
        .infer(&[
            f(&[2, 16, 4]),
            f(&[3, 1, 4]),
            TensorType::scalar(DType::I32),
        ])
        .unwrap_err();
    assert!(matches!(e, ShapeError::OperandDim { dim: 0, .. }));
}

fn i32_ty(shape: &[usize]) -> TensorType {
    TensorType::new(shape.to_vec(), DType::I32)
}

/// `n_inputs` external inputs, one step `op(operands)`, the step result as output.
fn one_step_fused(n_inputs: usize, op: FusedOp, operands: Vec<FusedOperand>) -> FusedRegion {
    FusedRegion {
        n_inputs,
        steps: vec![FusedStep {
            op,
            inputs: operands,
        }],
        output: LocalId::new(n_inputs),
        pack: Vec::new(),
    }
}

/// SC-002 (R466-025): a `PackLane` operand in a row region is a typed error. The baseline panicked
/// (`panic!("PackLane cannot appear in an f32 FusedRow region")`), which a malformed region from a
/// buggy pass reached through `infer`.
#[test]
fn row_region_pack_lane_is_a_typed_error_not_a_panic() {
    let region = RowRegion {
        n_inputs: 1,
        axis: 1,
        steps: vec![RowStep::Pointwise {
            op: FusedOp::Unary(ElementwiseUnOp::Neg),
            inputs: vec![FusedOperand::PackLane {
                input: LocalId::new(0),
                lane: LaneId::new(0),
            }],
        }],
        output: LocalId::new(1),
        side_outputs: Vec::new(),
    };
    assert_eq!(
        region.infer(&[i32_ty(&[2, 4])]),
        Err(ShapeError::FusedOperand(
            FusedOperandReason::PackLaneInRowRegion
        ))
    );
    let reduce = RowRegion {
        n_inputs: 1,
        axis: 1,
        steps: vec![RowStep::Reduce {
            op: RedOp::Sum,
            input: FusedOperand::PackLane {
                input: LocalId::new(0),
                lane: LaneId::new(0),
            },
        }],
        output: LocalId::new(1),
        side_outputs: Vec::new(),
    };
    assert_eq!(
        reduce.infer(&[i32_ty(&[2, 4])]),
        Err(ShapeError::FusedOperand(
            FusedOperandReason::PackLaneInRowRegion
        ))
    );
}

/// SC-003 (R466-024): each shape-failure class returns its own `ShapeError` variant, asserted
/// exactly. The rows are the classes the baseline folded into `Arity`, `Concat`, `MatMulRank`,
/// `MatMulContract`, `Broadcast`, `UpdateSlice` and `PackedContractionActivation`.
#[test]
fn each_shape_failure_class_has_its_own_variant() {
    let scalar = TensorType::scalar(DType::F32);
    let i32_scalar = TensorType::scalar(DType::I32);
    let local_neg = |local| {
        OpKind::Fused(one_step_fused(
            1,
            FusedOp::Unary(ElementwiseUnOp::Neg),
            vec![FusedOperand::Local(LocalId::new(local))],
        ))
    };
    let pack_neg = |input, lane| {
        OpKind::Fused(one_step_fused(
            1,
            FusedOp::Unary(ElementwiseUnOp::Neg),
            vec![FusedOperand::PackLane {
                input: LocalId::new(input),
                lane: LaneId::new(lane),
            }],
        ))
    };
    let pack_of = |locals: Vec<usize>| {
        let locals = locals.into_iter().map(LocalId::new).collect();
        OpKind::Fused(FusedRegion {
            n_inputs: 2,
            steps: Vec::new(),
            output: LocalId::new(0),
            pack: locals,
        })
    };
    let rank_too_low = |op, operand| ShapeError::RankTooLow {
        op,
        operand,
        min: 1,
        actual: 0,
    };
    let operand_rank = |op, operand, expected, actual| ShapeError::OperandRank {
        op,
        operand,
        expected,
        actual,
    };
    let operand_dim = |op, operand, dim, expected, actual| ShapeError::OperandDim {
        op,
        operand,
        dim,
        expected,
        actual,
    };
    let epilogue = OpKind::ContractionEpilogue {
        head: ContractionHead::MatMul {
            precision: crate::precision::OperandPrecision::Exact,
        },
        prologue: None,
        region: one_step_fused(
            2,
            FusedOp::Binary(ElementwiseBinOp::Add),
            vec![
                FusedOperand::Local(LocalId::new(0)),
                FusedOperand::Local(LocalId::new(1)),
            ],
        ),
    };
    let cases: Vec<(&str, OpKind, Vec<TensorType>, ShapeError)> = vec![
        (
            "arg_top_k of a scalar",
            OpKind::ArgTopK { k: 1 },
            vec![scalar.clone()],
            rank_too_low("ArgTopK", "input"),
        ),
        (
            "scatter_update of a scalar base",
            OpKind::ScatterUpdate,
            vec![scalar.clone(), f(&[1]), i32_ty(&[1])],
            rank_too_low("ScatterUpdate", "base"),
        ),
        (
            "sample_token of scalar logits",
            OpKind::SampleToken {
                rule: SampleRule::Greedy,
            },
            vec![scalar.clone()],
            rank_too_low("SampleToken", "logits"),
        ),
        (
            "scatter_update src rank",
            OpKind::ScatterUpdate,
            vec![f(&[4, 2]), f(&[4]), i32_ty(&[4])],
            operand_rank("ScatterUpdate", "src", 2, 1),
        ),
        (
            "scatter_update slots rank",
            OpKind::ScatterUpdate,
            vec![f(&[4, 2]), f(&[3, 2]), i32_ty(&[3, 1])],
            operand_rank("ScatterUpdate", "slots", 1, 2),
        ),
        (
            "concat operand rank",
            OpKind::Concat { axis: 0 },
            vec![f(&[2, 3]), f(&[2, 3, 4])],
            operand_rank("Concat", "input", 2, 3),
        ),
        (
            "indexed_matmul x rank",
            OpKind::indexed_matmul(),
            vec![f(&[2, 3, 4]), f(&[5, 4, 6]), i32_ty(&[2])],
            operand_rank("IndexedMatMul", "x", 2, 3),
        ),
        (
            "indexed_matmul w rank",
            OpKind::indexed_matmul(),
            vec![f(&[2, 4]), f(&[4, 6]), i32_ty(&[2])],
            operand_rank("IndexedMatMul", "w", 3, 2),
        ),
        (
            "indexed_matmul idx rank",
            OpKind::indexed_matmul(),
            vec![f(&[2, 4]), f(&[5, 4, 6]), i32_ty(&[2, 1])],
            operand_rank("IndexedMatMul", "idx", 1, 2),
        ),
        (
            "dynamic_update_slice update rank",
            OpKind::DynamicUpdateSlice { axis: 0 },
            vec![f(&[2, 4]), f(&[1]), i32_scalar.clone()],
            operand_rank("DynamicUpdateSlice", "update", 2, 1),
        ),
        (
            "dynamic_update_slice index rank",
            OpKind::DynamicUpdateSlice { axis: 0 },
            vec![f(&[2, 4]), f(&[1, 4]), i32_ty(&[1])],
            operand_rank("DynamicUpdateSlice", "index", 0, 1),
        ),
        (
            "scatter_update src trailing dim",
            OpKind::ScatterUpdate,
            vec![f(&[4, 2]), f(&[3, 5]), i32_ty(&[3])],
            operand_dim("ScatterUpdate", "src", 1, 2, 5),
        ),
        (
            "scatter_update slots extent",
            OpKind::ScatterUpdate,
            vec![f(&[4, 2]), f(&[3, 2]), i32_ty(&[4])],
            operand_dim("ScatterUpdate", "slots", 0, 3, 4),
        ),
        (
            "indexed_matmul contraction extent",
            OpKind::indexed_matmul(),
            vec![f(&[2, 4]), f(&[5, 3, 6]), i32_ty(&[2])],
            operand_dim("IndexedMatMul", "w", 1, 4, 3),
        ),
        (
            "indexed_matmul idx extent",
            OpKind::indexed_matmul(),
            vec![f(&[2, 4]), f(&[5, 4, 6]), i32_ty(&[3])],
            operand_dim("IndexedMatMul", "idx", 0, 2, 3),
        ),
        (
            "dynamic_update_slice non-axis extent",
            OpKind::DynamicUpdateSlice { axis: 1 },
            vec![f(&[2, 16, 4]), f(&[3, 1, 4]), i32_scalar.clone()],
            operand_dim("DynamicUpdateSlice", "update", 0, 2, 3),
        ),
        (
            "dynamic_update_slice axis extent",
            OpKind::DynamicUpdateSlice { axis: 1 },
            vec![f(&[2, 16, 4]), f(&[2, 17, 4]), i32_scalar.clone()],
            ShapeError::UpdateSlice {
                operand: vec![2, 16, 4],
                update: vec![2, 17, 4],
                axis: 1,
            },
        ),
        (
            "concat non-axis extent",
            OpKind::Concat { axis: 0 },
            vec![f(&[2, 3]), f(&[2, 4])],
            ShapeError::Concat { dim: 1, a: 4, b: 3 },
        ),
        (
            "fused local not defined",
            local_neg(5),
            vec![f(&[2])],
            ShapeError::FusedOperand(FusedOperandReason::LocalNotDefined {
                local: LocalId::new(5),
                defined: 1,
            }),
        ),
        (
            "fused pack lane input",
            pack_neg(3, 0),
            vec![i32_ty(&[2, 4])],
            ShapeError::FusedOperand(FusedOperandReason::PackLaneInput {
                input: LocalId::new(3),
                inputs: 1,
            }),
        ),
        (
            "fused pack lane width",
            pack_neg(0, 4),
            vec![i32_ty(&[2, 4])],
            ShapeError::FusedOperand(FusedOperandReason::PackLaneWidth {
                input: LocalId::new(0),
                lane: LaneId::new(4),
                width: 4,
            }),
        ),
        (
            "fused pack member without a unit last axis",
            pack_of(vec![0]),
            vec![f(&[2, 3]), f(&[2, 3])],
            ShapeError::FusedPack {
                local: LocalId::new(0),
                expected: Box::new(f(&[2, 1])),
                actual: Box::new(f(&[2, 3])),
            },
        ),
        (
            "fused pack members of different types",
            pack_of(vec![0, 1]),
            vec![f(&[2, 1]), f(&[3, 1])],
            ShapeError::FusedPack {
                local: LocalId::new(1),
                expected: Box::new(f(&[2, 1])),
                actual: Box::new(f(&[3, 1])),
            },
        ),
        (
            "contraction epilogue region result shape",
            epilogue,
            vec![f(&[2, 3]), f(&[3, 4]), f(&[5, 2, 4])],
            ShapeError::EpilogueShape {
                head: vec![2, 4],
                region: vec![5, 2, 4],
            },
        ),
    ];
    for (class, op, ins, expected) in cases {
        assert_eq!(op.infer(&ins), Err(expected), "{class}");
    }
}

fn params_hash(op: &OpKind) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(op, &mut h);
    h.finish()
}

/// One `local[1] = op(local[0], lit)` region over a single input.
fn fused_literal_step(op: ElementwiseBinOp, lit: Scalar) -> OpKind {
    OpKind::Fused(FusedRegion {
        n_inputs: 1,
        steps: vec![FusedStep {
            op: FusedOp::Binary(op),
            inputs: vec![FusedOperand::Local(LocalId::new(0)), FusedOperand::Lit(lit)],
        }],
        output: LocalId::new(1),
        pack: Vec::new(),
    })
}

/// A row region `local[1] = reduce(local[0])`, `local[2] = local[0] op local[1]`.
fn row_region(reduce: RedOp, combine: ElementwiseBinOp, output: usize) -> OpKind {
    OpKind::FusedRow(RowRegion {
        n_inputs: 1,
        axis: 1,
        steps: vec![
            RowStep::Reduce {
                op: reduce,
                input: FusedOperand::Local(LocalId::new(0)),
            },
            RowStep::Pointwise {
                op: FusedOp::Binary(combine),
                inputs: vec![
                    FusedOperand::Local(LocalId::new(0)),
                    FusedOperand::Local(LocalId::new(1)),
                ],
            },
        ],
        output: LocalId::new(output),
        side_outputs: Vec::new(),
    })
}

/// R469-005-style key correctness for the nullary `Iota`: `Hash` fingerprints the op's content, so two
/// iotas of different lengths or dtypes must not hash alike while equal ones do.
#[test]
fn iota_hash_distinguishes_lengths_and_dtypes() {
    use std::hash::Hasher;

    fn hash(op: &OpKind) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&op, &mut hasher);
        hasher.finish()
    }

    let iota = |len, dtype| OpKind::Iota { len, dtype };
    assert_eq!(hash(&iota(4, DType::F32)), hash(&iota(4, DType::F32)));
    assert_ne!(hash(&iota(4, DType::F32)), hash(&iota(5, DType::F32)));
    assert_ne!(hash(&iota(4, DType::F32)), hash(&iota(4, DType::I32)));
}

/// Card 528a SC-003. `Hash` is the content fingerprint that guards the wgpu CSE memo and decode
/// cache, so two fused regions that differ anywhere must not hash alike. The first pair is the R466-020
/// collision: `x + 1` and `x * 2` share input count, output local and step count, which is all the baseline
/// hashed.
#[test]
fn distinct_fused_regions_hash_differently() {
    let one = Scalar::F32(1.0);
    let pairs: Vec<(&str, OpKind, OpKind)> = vec![
        (
            "x+1 versus x*2 (the R466-020 pair)",
            fused_literal_step(ElementwiseBinOp::Add, one),
            fused_literal_step(ElementwiseBinOp::Mul, Scalar::F32(2.0)),
        ),
        (
            "same op, different literal",
            fused_literal_step(ElementwiseBinOp::Add, one),
            fused_literal_step(ElementwiseBinOp::Add, Scalar::F32(2.0)),
        ),
        (
            "same op, literals differ only in sign of zero",
            fused_literal_step(ElementwiseBinOp::Add, Scalar::F32(0.0)),
            fused_literal_step(ElementwiseBinOp::Add, Scalar::F32(-0.0)),
        ),
        (
            "F32 literal versus I32 literal with the same bits",
            fused_literal_step(ElementwiseBinOp::Add, Scalar::F32(f32::from_bits(1))),
            fused_literal_step(ElementwiseBinOp::Add, Scalar::I32(1)),
        ),
        (
            "pack list differs",
            OpKind::Fused(FusedRegion {
                n_inputs: 1,
                steps: vec![FusedStep {
                    op: FusedOp::Unary(ElementwiseUnOp::Neg),
                    inputs: vec![FusedOperand::Local(LocalId::new(0))],
                }],
                output: LocalId::new(1),
                pack: vec![LocalId::new(1)],
            }),
            OpKind::Fused(FusedRegion {
                n_inputs: 1,
                steps: vec![FusedStep {
                    op: FusedOp::Unary(ElementwiseUnOp::Neg),
                    inputs: vec![FusedOperand::Local(LocalId::new(0))],
                }],
                output: LocalId::new(1),
                pack: Vec::new(),
            }),
        ),
        (
            "row region, sum versus max reduction",
            row_region(RedOp::Sum, ElementwiseBinOp::Sub, 2),
            row_region(RedOp::Max, ElementwiseBinOp::Sub, 2),
        ),
        (
            "row region, different pointwise op after the reduction",
            row_region(RedOp::Sum, ElementwiseBinOp::Sub, 2),
            row_region(RedOp::Sum, ElementwiseBinOp::Div, 2),
        ),
        (
            "row region, different output local",
            row_region(RedOp::Sum, ElementwiseBinOp::Sub, 2),
            row_region(RedOp::Sum, ElementwiseBinOp::Sub, 1),
        ),
    ];
    for (what, a, b) in pairs {
        // `PartialEq` compares f32 by value (`0.0 == -0.0`), so the precondition is `Debug` text.
        assert_ne!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{what}: the pair must be distinct regions"
        );
        assert_ne!(
            params_hash(&a),
            params_hash(&b),
            "{what}: distinct fused regions must not share a fingerprint"
        );
    }
}

#[test]
fn equal_fused_regions_hash_equally() {
    let region = fused_literal_step(ElementwiseBinOp::Add, Scalar::F32(1.0));
    assert_eq!(params_hash(&region), params_hash(&region.clone()));
    let row = row_region(RedOp::Sum, ElementwiseBinOp::Sub, 2);
    assert_eq!(params_hash(&row), params_hash(&row.clone()));
}

/// SC-008 (card 551a): `RandomUniform` rejects a non-I32 seed with a typed `ShapeError`.
#[test]
fn random_uniform_rejects_a_non_i32_seed() {
    let err = OpKind::RandomUniform { cols: 4 }
        .infer(&[f(&[2])])
        .expect_err("a F32 seed must be rejected");
    assert!(matches!(
        err,
        ShapeError::RandomUniformSeedDtype { actual: DType::F32 }
    ));
}

/// SC-008: `SampleToken` rejects non-F32 logits, a mismatched-shape noise operand, and a
/// non-I32 `top_k`, each with a typed `ShapeError`. Mutation (recorded, not left in the tree):
/// drop the noise shape check (replace `if noise.shape != logits.shape` with `if false`) - the
/// mismatched graph type-checks and this row goes red.
#[test]
fn sample_token_rejects_non_f32_logits_mismatched_noise_shape_and_non_i32_top_k() {
    let err = OpKind::SampleToken {
        rule: SampleRule::Greedy,
    }
    .infer(&[TensorType::new(vec![4], DType::I32)])
    .expect_err("I32 logits must be rejected");
    assert!(matches!(
        err,
        ShapeError::SampleTokenDtype {
            operand: "logits",
            expected: DType::F32,
            actual: DType::I32,
        }
    ));

    let err = OpKind::SampleToken {
        rule: SampleRule::Gumbel,
    }
    .infer(&[f(&[4]), f(&[5]), f(&[3])])
    .expect_err("a noise operand of another shape must be rejected");
    assert!(matches!(
        err,
        ShapeError::SampleTokenShape {
            operand: "noise",
            ..
        }
    ));

    let err = OpKind::SampleToken {
        rule: SampleRule::GumbelTopK,
    }
    .infer(&[
        f(&[4]),
        f(&[4]),
        f(&[3]),
        TensorType::new(vec![], DType::F32),
    ])
    .expect_err("a non-I32 top_k must be rejected");
    assert!(matches!(
        err,
        ShapeError::SampleTokenDtype {
            operand: "top_k",
            expected: DType::I32,
            actual: DType::F32,
        }
    ));
}

/// Card 551a: `SampleToken`'s output is `[.., 2]` I32, leading dims from `logits`, for every rule.
#[test]
fn sample_token_output_is_leading_dims_plus_two_columns_i32() {
    let out = OpKind::SampleToken {
        rule: SampleRule::Greedy,
    }
    .infer(&[f(&[3, 7])])
    .unwrap();
    assert_eq!(out, TensorType::new(vec![3, 2], DType::I32));

    let out = OpKind::SampleToken {
        rule: SampleRule::GumbelTopKTopP,
    }
    .infer(&[
        f(&[3, 7]),
        f(&[3, 7]),
        f(&[3, 4]),
        TensorType::new(vec![3], DType::I32),
    ])
    .unwrap();
    assert_eq!(out, TensorType::new(vec![3, 2], DType::I32));
}

/// Card 551a: `RandomUniform`'s output is the seed's shape with one trailing `cols` axis.
#[test]
fn random_uniform_output_is_seed_shape_plus_cols() {
    let out = OpKind::RandomUniform { cols: 5 }
        .infer(&[TensorType::new(vec![3], DType::I32)])
        .unwrap();
    assert_eq!(out, TensorType::new(vec![3, 5], DType::F32));
}

/// Every non-packed op that carries `OperandPrecision` must reject
/// `OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)` in `OpKind::infer` with a typed
/// `ShapeError`.
#[test]
fn non_packed_ops_reject_quantized_activation_precision() {
    let q8_1 = OperandPrecision::QuantizedActivation(crate::ActivationQuant::Q8_1);
    let assert_precision_op = |expected_op: &'static str, res: Result<TensorType, ShapeError>| {
        assert_eq!(
            res,
            Err(ShapeError::PrecisionOp {
                op: expected_op,
                precision: q8_1,
            }),
            "{expected_op}: {res:?}"
        );
    };

    // MatMul
    assert_precision_op(
        "MatMul",
        OpKind::MatMul { precision: q8_1 }.infer(&[f(&[2, 32]), f(&[32, 4])]),
    );

    // DenseContraction
    assert_precision_op(
        "DenseContraction",
        OpKind::DenseContraction {
            weight: DType::BF16,
            precision: q8_1,
        }
        .infer(&[f(&[2, 32]), TensorType::new(vec![4, 32], DType::BF16)]),
    );

    // GroupedDenseContraction
    assert_precision_op(
        "GroupedDenseContraction",
        OpKind::GroupedDenseContraction {
            weight: DType::BF16,
            groups: 2,
            precision: q8_1,
        }
        .infer(&[f(&[2, 3, 32]), TensorType::new(vec![8, 32], DType::BF16)]),
    );

    // IndexedMatMul
    assert_precision_op(
        "IndexedMatMul",
        OpKind::IndexedMatMul {
            rows: ExpertRows::PerRow,
            precision: q8_1,
        }
        .infer(&[
            f(&[2, 32]),
            f(&[4, 32, 8]),
            TensorType::new(vec![2], DType::I32),
        ]),
    );

    // Attention
    let mut attn = AttentionAttrs::new(1, 0.25, None);
    attn.precision = q8_1;
    assert_precision_op(
        "Attention",
        OpKind::Attention(attn).infer(&[
            f(&[1, 2, 4, 8]),
            f(&[1, 2, 4, 8]),
            f(&[1, 2, 4, 8]),
            f(&[1, 1, 4, 4]),
        ]),
    );

    // SelectedAttention
    let sel_attn = SelectedAttentionAttrs {
        n_rep: 1,
        scale: 0.25,
        softcap: None,
        ratio: 4,
        k: 1,
        key: KeyLayout::Single,
        precision: q8_1,
    };
    assert_precision_op(
        "SelectedAttention",
        OpKind::SelectedAttention(sel_attn).infer(&[
            f(&[1, 2, 2, 8]),
            f(&[1, 2, 8, 8]),
            f(&[1, 2, 8, 8]),
            TensorType::new(vec![1, 1, 2, 1], DType::I32),
            TensorType::new(vec![1, 2], DType::I32),
        ]),
    );

    // ContractionEpilogue with non-packed heads (MatMul, Dense, Indexed).
    let identity_region = FusedRegion {
        n_inputs: 1,
        steps: vec![FusedStep {
            op: FusedOp::Unary(ElementwiseUnOp::Neg),
            inputs: vec![FusedOperand::Local(LocalId::new(0))],
        }],
        output: LocalId::new(1),
        pack: Vec::new(),
    };
    assert_precision_op(
        "MatMul",
        OpKind::ContractionEpilogue {
            head: ContractionHead::MatMul { precision: q8_1 },
            prologue: None,
            region: identity_region.clone(),
        }
        .infer(&[f(&[2, 32]), f(&[32, 4])]),
    );
    assert_precision_op(
        "DenseContraction",
        OpKind::ContractionEpilogue {
            head: ContractionHead::Dense {
                weight: DType::BF16,
                precision: q8_1,
            },
            prologue: None,
            region: identity_region.clone(),
        }
        .infer(&[f(&[2, 32]), TensorType::new(vec![4, 32], DType::BF16)]),
    );
    assert_precision_op(
        "IndexedMatMul",
        OpKind::ContractionEpilogue {
            head: ContractionHead::Indexed {
                rows: ExpertRows::PerRow,
                precision: q8_1,
            },
            prologue: None,
            region: identity_region,
        }
        .infer(&[
            f(&[2, 32]),
            f(&[4, 32, 8]),
            TensorType::new(vec![2], DType::I32),
        ]),
    );

    // Dense SiblingContraction (also rejects Q8_1 with SiblingContractionPrecision).
    assert_eq!(
        OpKind::SiblingContraction {
            kind: SiblingKind::Dense {
                weight: DType::BF16,
            },
            prologue: None,
            output: SiblingOutput::Separate {
                epilogues: vec![None, None],
            },
            precision: q8_1,
        }
        .infer(&[
            f(&[1, 32]),
            TensorType::new(vec![4, 32], DType::BF16),
            TensorType::new(vec![4, 32], DType::BF16),
        ]),
        Err(ShapeError::SiblingContractionPrecision { actual: q8_1 })
    );
}

#[test]
fn packed_indexed_sibling_contraction_infer_checks_shapes_ids_and_precision() {
    let experts = 4usize;
    let m = 4usize;
    let desc =
        poot_quant::PackedWeight::try_new(poot_quant::WeightFormat::E2m1Row32, [32, 64]).unwrap();
    let kind = SiblingKind::PackedIndexed {
        descriptors: vec![desc, desc],
        experts,
        rows: crate::ExpertRows::PerRow,
    };
    let region = FusedRegion {
        n_inputs: 2,
        steps: vec![FusedStep {
            op: FusedOp::Binary(ElementwiseBinOp::Mul),
            inputs: vec![
                FusedOperand::Local(LocalId::new(0)),
                FusedOperand::Local(LocalId::new(1)),
            ],
        }],
        output: LocalId::new(2),
        pack: Vec::new(),
    };
    let op = OpKind::SiblingContraction {
        kind: kind.clone(),
        prologue: None,
        output: SiblingOutput::Combined {
            siblings: 2,
            region: region.clone(),
        },
        precision: OperandPrecision::Exact,
    };

    // Operands: [activation [M, K], W_0 carriers.., W_1 carriers.., ids [M]].
    let mut ins = vec![f(&[m, 64])];
    for _ in 0..2 {
        for role in desc.sources() {
            ins.push(crate::packed_stack_source_type(desc, experts, role));
        }
    }
    ins.push(TensorType::new(vec![m], DType::I32));
    assert_eq!(kind.head_operands(2), 6);
    assert_eq!(kind.ids_operand(2), Some(5));
    assert_eq!(op.infer(&ins), Ok(f(&[m, 32])));

    // Rejects non-Exact precision (Q8_1).
    let q8_1 = OperandPrecision::QuantizedActivation(crate::ActivationQuant::Q8_1);
    let bad_prec = OpKind::SiblingContraction {
        kind,
        prologue: None,
        output: SiblingOutput::Combined {
            siblings: 2,
            region,
        },
        precision: q8_1,
    };
    assert_eq!(
        bad_prec.infer(&ins),
        Err(ShapeError::SiblingContractionPrecision { actual: q8_1 })
    );
}

#[test]
fn repeated_expert_rows_infer_checks_divisor_and_mismatched_ids() {
    let experts = 4usize;
    let k = 64usize;
    let n = 32usize;
    let desc = poot_quant::PackedWeight::try_new(poot_quant::WeightFormat::Q8_0, [n, k]).unwrap();
    let packed_carrier = crate::packed_stack_source_type(desc, experts, desc.sources()[0]);

    for divisor in [2usize, 6, 8] {
        for act_rows in [1usize, 4] {
            let m = act_rows * divisor;
            let dense_per = OpKind::IndexedMatMul {
                rows: ExpertRows::PerRowRepeated { divisor },
                precision: OperandPrecision::Exact,
            };
            assert_eq!(
                dense_per.infer(&[
                    f(&[act_rows, k]),
                    f(&[experts, k, n]),
                    TensorType::new(vec![m], DType::I32),
                ]),
                Ok(f(&[m, n]))
            );

            let block = 16usize;
            let group_len = crate::ExpertGrouping {
                rows: m,
                experts,
                block,
            }
            .len();
            let dense_grp = OpKind::IndexedMatMul {
                rows: ExpertRows::GroupedRepeated { block, divisor },
                precision: OperandPrecision::Exact,
            };
            assert_eq!(
                dense_grp.infer(&[
                    f(&[act_rows, k]),
                    f(&[experts, k, n]),
                    TensorType::new(vec![group_len], DType::I32),
                ]),
                Ok(f(&[m, n]))
            );

            let packed_per = OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Indexed {
                    experts,
                    rows: ExpertRows::PerRowRepeated { divisor },
                },
                precision: OperandPrecision::Narrow(crate::FragmentDtype::F16),
            };
            assert_eq!(
                packed_per.infer(&[
                    TensorType::new(vec![act_rows, k], DType::F16),
                    TensorType::new(vec![m], DType::I32),
                    packed_carrier.clone(),
                ]),
                Ok(f(&[m, n]))
            );

            let packed_grp = OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Indexed {
                    experts,
                    rows: ExpertRows::GroupedRepeated { block, divisor },
                },
                precision: OperandPrecision::Narrow(crate::FragmentDtype::F16),
            };
            assert_eq!(
                packed_grp.infer(&[
                    TensorType::new(vec![act_rows, k], DType::F16),
                    TensorType::new(vec![group_len], DType::I32),
                    packed_carrier.clone(),
                ]),
                Ok(f(&[m, n]))
            );

            // Wrong ids length is refused with OperandDim.
            assert_eq!(
                dense_per.infer(&[
                    f(&[act_rows, k]),
                    f(&[experts, k, n]),
                    TensorType::new(vec![m + 1], DType::I32),
                ]),
                Err(ShapeError::OperandDim {
                    op: "IndexedMatMul",
                    operand: "idx",
                    dim: 0,
                    expected: m,
                    actual: m + 1,
                })
            );
        }
    }

    // Repeated variants reject divisor < 2.
    for bad in [0usize, 1] {
        let op = OpKind::IndexedMatMul {
            rows: ExpertRows::PerRowRepeated { divisor: bad },
            precision: OperandPrecision::Exact,
        };
        assert_eq!(
            op.infer(&[
                f(&[2, k]),
                f(&[experts, k, n]),
                TensorType::new(vec![2], DType::I32),
            ]),
            Err(ShapeError::ExpertRowDivisor {
                act_rows: 2,
                divisor: bad,
            })
        );
    }

    // R == 1 (PerRow) still rejects mismatched activation and ids row counts.
    assert_eq!(
        OpKind::indexed_matmul().infer(&[
            f(&[2, k]),
            f(&[experts, k, n]),
            TensorType::new(vec![3], DType::I32),
        ]),
        Err(ShapeError::OperandDim {
            op: "IndexedMatMul",
            operand: "idx",
            dim: 0,
            expected: 2,
            actual: 3,
        })
    );
}
