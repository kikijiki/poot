//! POOT-1451 oracle rows: the block-aligned expert grouping (`ExpertGroup { experts, block }`) and the indexed
//! contraction over it (`IndexedMatMul { rows: Grouped }`). The grouped contraction is the per-row one, bit for bit,
//! at every block; an id outside `0..E` is the typed refusal it is per row; a grouping that is not a partition of
//! the rows has no defined result and is refused by name.

use std::collections::HashMap;

use crate::{EvalError, EvalOptions, GroupingFault, IndexFault, Value, eval};
use poot_graph_ir::Builder;
use poot_graph_ir::TensorType;
use poot_graph_ir::{ExpertGrouping, Graph, ValueId};
use poot_tensor::{DType, HostTensor};

const EXPERTS: usize = 4;
const K: usize = 5;
const N: usize = 3;

struct Fixture {
    graph: Graph,
    inputs: HashMap<ValueId, Value>,
}

/// `x [rows, K]` against an `[E, K, N]` stack through `ids`: per row when `block` is `None`, else through the
/// grouping of the ids in tiles of `block`.
fn contraction(ids: &[i32], block: Option<usize>) -> Fixture {
    let rows = ids.len();
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![rows, K])).unwrap();
    let w = b
        .constant("w", TensorType::f32(vec![EXPERTS, K, N]))
        .unwrap();
    let id = b
        .constant("ids", TensorType::new(vec![rows], DType::I32))
        .unwrap();
    let out = match block {
        None => b.indexed_matmul(x, w, id).unwrap(),
        Some(block) => {
            let groups = b.expert_group(id, EXPERTS, block).unwrap();
            b.grouped_indexed_matmul(x, w, groups, block).unwrap()
        }
    };
    let graph = b.finish(out).unwrap();
    let inputs = HashMap::from([
        (
            x.id(),
            Value::from(HostTensor::f32(
                vec![rows, K],
                (0..rows * K)
                    .map(|i| ((i * 7) % 13) as f32 * 0.37 - 2.0)
                    .collect(),
            )),
        ),
        (
            w.id(),
            Value::from(HostTensor::f32(
                vec![EXPERTS, K, N],
                (0..EXPERTS * K * N)
                    .map(|i| ((i * 5) % 11) as f32 * 0.29 - 1.4)
                    .collect(),
            )),
        ),
        (
            id.id(),
            Value::from(HostTensor::i32(vec![rows], ids.to_vec())),
        ),
    ]);
    Fixture { graph, inputs }
}

fn run(fixture: &Fixture) -> Result<HostTensor, EvalError> {
    Ok(
        eval(&fixture.graph, &fixture.inputs, EvalOptions::default())?
            .output
            .into_host()
            .expect("a dense result"),
    )
}

fn bits(t: &HostTensor) -> Vec<u32> {
    t.as_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// The grouped contraction is the per-row contraction bit for bit at every block (one row a tile, partial tiles,
/// one tile per expert), over routings with empty experts, one expert taking every row and more experts than rows.
///
/// Mutation (observed red): in `row_experts` read a grouped row's expert from the tile after its own (`position /
/// block + 1`); the rows read another expert's weight and the bits differ.
#[test]
fn a_grouped_contraction_is_the_per_row_one_at_every_block() {
    for ids in [
        vec![2, 0, 3, 3, 1, 0, 2, 2, 2, 1, 0],
        vec![1; 9],
        vec![3, 0],
    ] {
        let direct = run(&contraction(&ids, None)).unwrap();
        for block in [1, 2, 4, 16] {
            let grouped = run(&contraction(&ids, Some(block))).unwrap();
            assert_eq!(bits(&grouped), bits(&direct), "{ids:?} at block {block}");
        }
    }
}

/// An id outside `0..E` is the per-row contraction's typed refusal through the grouping too: its row lands in the
/// invalid bucket, whose tile names no expert, and the contraction refuses it as an index fault (on a device, the
/// row is NaN).
///
/// Mutation (observed red): send invalid ids to bucket 0 in `expert_group` (`unwrap_or(0)`); the row reads expert
/// 0 and the grouped contraction evaluates instead of refusing.
#[test]
fn an_invalid_id_is_refused_through_the_grouping() {
    for bad in [-1, EXPERTS as i32, i32::MAX] {
        let ids = [1, bad, 0, 2];
        assert!(matches!(
            run(&contraction(&ids, None)),
            Err(EvalError::Index(_))
        ));
        let refusal = run(&contraction(&ids, Some(2))).expect_err("an invalid id has no expert");
        let EvalError::Index(fault) = &refusal else {
            panic!("{bad}: {refusal}");
        };
        let IndexFault { len, .. } = **fault;
        assert_eq!(len, EXPERTS, "{bad}: {refusal}");
    }
}

/// The grouping's own layout: buckets in order, each bucket's rows in row order padded with the sentinel to whole
/// tiles, invalid ids last, the tail past the padded total all sentinels and tiles of no expert.
///
/// Mutation (observed red): pad a bucket's run to `placed / block * block` in `expert_group` (round down); expert
/// 0's three rows at block 2 leave its second tile out and the layout differs.
#[test]
fn the_grouping_pads_each_buckets_rows_to_whole_tiles() {
    let ids = [2, 0, -3, 0, 2, 0];
    let b = Builder::for_tests();
    let id = b
        .constant("ids", TensorType::new(vec![ids.len()], DType::I32))
        .unwrap();
    let grouping = b.expert_group(id, 3, 2).unwrap();
    let graph = b.finish(grouping).unwrap();
    let inputs = HashMap::from([(
        id.id(),
        Value::from(HostTensor::i32(vec![ids.len()], ids.to_vec())),
    )]);
    let out = eval(&graph, &inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap();
    let layout = ExpertGrouping {
        rows: 6,
        experts: 3,
        block: 2,
    };
    assert_eq!(layout.tiles(), 5, "(6 rows + 4 buckets * 1) / 2");
    let s = 6;
    assert_eq!(
        out.as_i32().unwrap(),
        [
            // bucket 0: rows 1 3 5; bucket 2: rows 0 4; bucket 3 (invalid): row 2; then the empty tail
            1, 3, 5, s, 0, 4, 2, s, s, s, //
            // tile buckets, the last an empty tile of no expert
            0, 0, 2, 3, 3,
        ]
    );
}

/// A grouping that is not a partition of the rows has no defined contraction: a row placed twice, a row never
/// placed and a word outside `0..=rows` are each refused by name.
///
/// Mutation (observed red): skip the `Repeated` check in `row_experts`; the twice-placed row evaluates and the first
/// case goes red.
#[test]
fn a_grouping_that_is_not_a_partition_is_refused_by_name() {
    let rows = 3;
    let layout = ExpertGrouping {
        rows,
        experts: EXPERTS,
        block: 2,
    };
    let run_with = |order: [i32; 6]| {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![rows, K])).unwrap();
        let w = b
            .constant("w", TensorType::f32(vec![EXPERTS, K, N]))
            .unwrap();
        let groups = b
            .constant("groups", TensorType::new(vec![layout.len()], DType::I32))
            .unwrap();
        let out = b.grouped_indexed_matmul(x, w, groups, 2).unwrap();
        let graph = b.finish(out).unwrap();
        let mut words = order.to_vec();
        words.resize(layout.positions(), rows as i32);
        words.extend((0..layout.tiles()).map(|t| (t % EXPERTS) as i32));
        let inputs = HashMap::from([
            (
                x.id(),
                Value::from(HostTensor::f32(vec![rows, K], vec![1.0; rows * K])),
            ),
            (
                w.id(),
                Value::from(HostTensor::f32(
                    vec![EXPERTS, K, N],
                    vec![1.0; EXPERTS * K * N],
                )),
            ),
            (
                groups.id(),
                Value::from(HostTensor::i32(vec![layout.len()], words)),
            ),
        ]);
        eval(&graph, &inputs, EvalOptions::default()).map(|_| ())
    };
    let fault = |order| match run_with(order) {
        Err(EvalError::ExpertGrouping { fault, .. }) => fault,
        other => panic!("{order:?}: {other:?}"),
    };
    let s = rows as i32;
    assert_eq!(
        fault([0, 1, 1, s, 2, s]),
        GroupingFault::Repeated { row: 1 }
    );
    assert_eq!(fault([0, 1, s, s, s, s]), GroupingFault::Missing { row: 2 });
    assert_eq!(
        fault([0, 1, 2, 9, s, s]),
        GroupingFault::Word {
            position: 3,
            word: 9
        }
    );
    assert!(
        run_with([0, 1, 2, s, s, s]).is_ok(),
        "a partition evaluates"
    );
}

/// POOT-1782 (FR-001): repeated-row `ExpertRows::{PerRowRepeated, GroupedRepeated}` evaluates
/// bit-for-bit identically to an explicit `Reshape(Broadcast(Reshape(x, [T, 1, K]), [T, R, K]), [T*R, K])`
/// across dense `IndexedMatMul`, packed `PackedContraction(Indexed)` (`Q6_K`, `Q8_0`), and `Q8_1`
/// quantized activations for `R in {2, 6, 8}` and both `T == 1` and `T > 1`.
#[test]
fn repeated_row_indexed_contractions_match_explicit_broadcast_bit_for_bit() {
    use poot_graph_ir::{
        ActivationQuant, Atom, ContractionRows, ExpertRows, OpKind, OperandPrecision,
        PackedSourceName,
    };
    use poot_quant::{PackedPayload, PackedStack, PackedStackComponentRef, WeightFormat};
    use std::sync::Arc;

    const PK: usize = 256;
    const PN: usize = 16;

    for divisor in [2usize, 6, 8] {
        for act_rows in [1usize, 3] {
            let m = act_rows * divisor;
            let ids: Vec<i32> = (0..m).map(|r| ((r * 3 + 1) % EXPERTS) as i32).collect();
            let x_vals: Vec<f32> = (0..act_rows * PK)
                .map(|i| ((i * 7) % 19) as f32 * 0.125 - 1.0)
                .collect();
            let w_vals: Vec<f32> = (0..EXPERTS * PK * PN)
                .map(|i| ((i * 5) % 13) as f32 * 0.25 - 1.5)
                .collect();

            // 1. Dense IndexedMatMul: explicit broadcast reference vs PerRowRepeated and GroupedRepeated.
            let dense_ref = {
                let b = Builder::for_tests();
                let x = b
                    .constant("x", TensorType::f32(vec![act_rows, PK]))
                    .unwrap();
                let w = b
                    .constant("w", TensorType::f32(vec![EXPERTS, PK, PN]))
                    .unwrap();
                let id = b
                    .constant("ids", TensorType::new(vec![m], DType::I32))
                    .unwrap();
                let bc = b
                    .reshape(
                        b.broadcast(
                            b.reshape(x, vec![act_rows, 1, PK]).unwrap(),
                            vec![act_rows, divisor, PK],
                        )
                        .unwrap(),
                        vec![m, PK],
                    )
                    .unwrap();
                let out = b.indexed_matmul(bc, w, id).unwrap();
                let g = b.finish(out).unwrap();
                let inputs = HashMap::from([
                    (
                        x.id(),
                        Value::from(HostTensor::f32(vec![act_rows, PK], x_vals.clone())),
                    ),
                    (
                        w.id(),
                        Value::from(HostTensor::f32(vec![EXPERTS, PK, PN], w_vals.clone())),
                    ),
                    (id.id(), Value::from(HostTensor::i32(vec![m], ids.clone()))),
                ]);
                bits(
                    &eval(&g, &inputs, EvalOptions::default())
                        .unwrap()
                        .output
                        .into_host()
                        .unwrap(),
                )
            };

            for grouped in [None, Some(4usize)] {
                let b = Builder::for_tests();
                let x = b
                    .constant("x", TensorType::f32(vec![act_rows, PK]))
                    .unwrap();
                let w = b
                    .constant("w", TensorType::f32(vec![EXPERTS, PK, PN]))
                    .unwrap();
                let id = b
                    .constant("ids", TensorType::new(vec![m], DType::I32))
                    .unwrap();
                let (rows_mode, expert_in) = match grouped {
                    None => (ExpertRows::PerRowRepeated { divisor }, id),
                    Some(block) => (
                        ExpertRows::GroupedRepeated { block, divisor },
                        b.expert_group(id, EXPERTS, block).unwrap(),
                    ),
                };
                let mut plan = b.append_plan(0).unwrap();
                let out = plan
                    .equation(
                        OpKind::IndexedMatMul {
                            rows: rows_mode,
                            precision: OperandPrecision::Exact,
                        },
                        vec![
                            Atom::Value(x.id()),
                            Atom::Value(w.id()),
                            Atom::Value(expert_in.id()),
                        ],
                    )
                    .unwrap();
                plan.declare_result(out).unwrap();
                let mut prep = b.preflight_append(plan).unwrap();
                let out = b.commit_append(&mut prep).unwrap();
                let g = b.finish(out).unwrap();
                let inputs = HashMap::from([
                    (
                        x.id(),
                        Value::from(HostTensor::f32(vec![act_rows, PK], x_vals.clone())),
                    ),
                    (
                        w.id(),
                        Value::from(HostTensor::f32(vec![EXPERTS, PK, PN], w_vals.clone())),
                    ),
                    (id.id(), Value::from(HostTensor::i32(vec![m], ids.clone()))),
                ]);
                let got = bits(
                    &eval(&g, &inputs, EvalOptions::default())
                        .unwrap()
                        .output
                        .into_host()
                        .unwrap(),
                );
                assert_eq!(
                    got, dense_ref,
                    "dense divisor={divisor} T={act_rows} grouped={grouped:?}"
                );
            }

            // 2. PackedContraction(Indexed) for Q8_0 and Q6_K, Exact and Q8_1.
            for format in [WeightFormat::Q8_0, WeightFormat::Q6_K] {
                let owners: Vec<Arc<PackedPayload>> = (0..EXPERTS)
                    .map(|e| {
                        Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
                            format,
                            [PN, PK],
                            41 + 11 * e as u64,
                        ))
                    })
                    .collect();
                let stack = Arc::new(PackedStack::try_new(owners).unwrap());
                let desc = stack.weight();

                for precision in [
                    OperandPrecision::Exact,
                    OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                ] {
                    let run_packed = |explicit_bc: bool, grouped: Option<usize>| {
                        let b = Builder::for_tests();
                        let mut inputs = HashMap::new();
                        let x = b
                            .constant("x", TensorType::f32(vec![act_rows, PK]))
                            .unwrap();
                        inputs.insert(
                            x.id(),
                            Value::from(HostTensor::f32(vec![act_rows, PK], x_vals.clone())),
                        );
                        let id = b
                            .constant("ids", TensorType::new(vec![m], DType::I32))
                            .unwrap();
                        inputs.insert(id.id(), Value::from(HostTensor::i32(vec![m], ids.clone())));
                        let carriers: Vec<_> = desc
                            .sources()
                            .into_iter()
                            .map(|role| {
                                let name = PackedSourceName::new("w", role).to_string();
                                let c = b
                                    .constant(
                                        &name,
                                        TensorType::new(
                                            vec![EXPERTS, desc.slab_bytes(role)],
                                            DType::I8,
                                        ),
                                    )
                                    .unwrap();
                                inputs.insert(
                                    c.id(),
                                    Value::PackedStack(PackedStackComponentRef::new(
                                        Arc::clone(&stack),
                                        role,
                                    )),
                                );
                                c
                            })
                            .collect();
                        let act_f32 = if explicit_bc {
                            b.reshape(
                                b.broadcast(
                                    b.reshape(x, vec![act_rows, 1, PK]).unwrap(),
                                    vec![act_rows, divisor, PK],
                                )
                                .unwrap(),
                                vec![m, PK],
                            )
                            .unwrap()
                        } else {
                            x
                        };
                        let expert_in = match grouped {
                            None => id,
                            Some(block) => b.expert_group(id, EXPERTS, block).unwrap(),
                        };
                        let mut plan = b.append_plan(0).unwrap();
                        let act_in = if matches!(
                            precision,
                            OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)
                        ) {
                            plan.equation(
                                OpKind::QuantizeActivationQ8_1,
                                vec![Atom::Value(act_f32.id())],
                            )
                            .unwrap()
                        } else {
                            act_f32
                        };
                        let rows_mode = match (explicit_bc, grouped) {
                            (true, None) => ExpertRows::PerRow,
                            (true, Some(block)) => ExpertRows::Grouped { block },
                            (false, None) => ExpertRows::PerRowRepeated { divisor },
                            (false, Some(block)) => ExpertRows::GroupedRepeated { block, divisor },
                        };
                        let mut ops = vec![Atom::Value(act_in.id()), Atom::Value(expert_in.id())];
                        ops.extend(carriers.iter().map(|c| Atom::Value(c.id())));
                        let out = plan
                            .equation(
                                OpKind::PackedContraction {
                                    descriptor: desc,
                                    rows: ContractionRows::Indexed {
                                        experts: EXPERTS,
                                        rows: rows_mode,
                                    },
                                    precision,
                                },
                                ops,
                            )
                            .unwrap();
                        plan.declare_result(out).unwrap();
                        let mut prep = b.preflight_append(plan).unwrap();
                        let out = b.commit_append(&mut prep).unwrap();
                        let g = b.finish(out).unwrap();
                        bits(
                            &eval(&g, &inputs, EvalOptions::default())
                                .unwrap()
                                .output
                                .into_host()
                                .unwrap(),
                        )
                    };

                    let expected = run_packed(true, None);
                    assert_eq!(
                        run_packed(false, None),
                        expected,
                        "packed {format:?} {precision:?} divisor={divisor} T={act_rows} PerRow"
                    );
                    assert_eq!(
                        run_packed(false, Some(4)),
                        expected,
                        "packed {format:?} {precision:?} divisor={divisor} T={act_rows} Grouped"
                    );
                }
            }
        }
    }
}
