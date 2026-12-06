//! POOT-1164: the Intel NPU `Device` under the shared `Engine`, on the real device.
//!
//! Every row here runs the ordinary route: the planner lowers an F16 graph to OpenVINO opset ops for the
//! Intel NPU target, `poot-codegen` emits the IR, the engine hands the region to the device, the driver's
//! vendor graph compiler builds the blob and the NPU runs it through Level Zero. A box without the NPU or the
//! driver stack fails these rows when `POOT_REQUIRE_INTEL_NPU=1`; it never passes on them. Rows take
//! `/tmp/poot-vpu.lock` so two runs never share the device.
//!
//! ```text
//! nix develop .#npu-intel -c cargo nextest run -p poot-npu --features vpu --test-threads=1
//! ```

#![cfg(feature = "vpu")]

mod vpu_common;

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Device;
use poot_executor_parity::Fixture;
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, Outputs, RedOp, Scalar, Slot, StateRole,
    TensorType,
};
use poot_quant::weights::WeightStore;
use poot_tensor::DType;

use vpu_common::{Row, assert_matches, constant, npu, refusal_of, store, x_step};

fn f16(shape: &[usize]) -> TensorType {
    TensorType::new(shape.to_vec(), DType::F16)
}

/// `a + b` over two `[2, 3]` F16 constants.
fn add_consts() -> Row {
    let b = Builder::for_tests();
    let x = b.constant("a", f16(&[2, 3])).unwrap();
    let y = b.constant("b", f16(&[2, 3])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("a", &[2, 3], |i| i as f32 + 1.0),
        constant("b", &[2, 3], |i| 10.0 * (i as f32 + 1.0)),
    ]);
    Row {
        fixture: Fixture {
            name: "add_consts",
            graph,
            store,
            steps: vec![Vec::new(), Vec::new()],
        },
        exact: true,
    }
}

/// `x * w + b` over a `[4, 8]` F16 activation slot and two constants: three steps with different `x`, so the
/// recording is replayed over inputs the device had not seen when it recorded.
fn scale_shift_slot() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[4, 8])).unwrap();
    let w = b.constant("w", f16(&[4, 8])).unwrap();
    let bias = b.constant("bias", f16(&[4, 8])).unwrap();
    let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, scaled, bias).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[
        constant("w", &[4, 8], |i| (i % 7) as f32 - 3.0),
        constant("bias", &[4, 8], |i| (i % 5) as f32),
    ]);
    let steps = (0..3)
        .map(|s| x_step("x", &[4, 8], move |i| ((i * (s + 2)) % 11) as f32 - 5.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "scale_shift_slot",
            graph,
            store,
            steps,
        },
        exact: true,
    }
}

/// A carried running sum: `state' = state + x`, output `state'`. Every step reads the state the previous
/// step committed, so a dropped commit or a stale read shows in the output.
fn running_sum_state() -> Row {
    let b = Builder::for_tests();
    let state = b
        .state_input("acc", f16(&[2, 4]), StateRole::Recurrent)
        .unwrap();
    let x = b.slot_named(Slot::Activation, "x", f16(&[2, 4])).unwrap();
    let next = b.binary(ElementwiseBinOp::Add, state, x).unwrap();
    let graph: Graph = b
        .finish(Outputs::new(next).with_state(&[(state, next)]))
        .unwrap();
    let steps = (0..4)
        .map(|s| x_step("x", &[2, 4], move |i| (i + 1) as f32 * (s + 1) as f32))
        .collect();
    Row {
        fixture: Fixture {
            name: "running_sum_state",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: true,
    }
}

/// `exp(x)` over a `[3, 5]` slot: a transcendental, so compared within FP16 tolerance, not bit for bit.
fn exp_slot() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 5])).unwrap();
    let out = b.unary(ElementwiseUnOp::Exp, x).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| x_step("x", &[3, 5], move |i| ((i + 4 * s) % 9) as f32 * 0.25 - 1.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "exp_slot",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: false,
    }
}

/// Row sums over a `[4, 6]` slot, reduced along the last axis and along the first.
fn reduce_sum_rows() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[4, 6])).unwrap();
    let rows = b.reduce(RedOp::Sum, x, 1, false).unwrap();
    let cols = b.reduce(RedOp::Sum, x, 0, false).unwrap();
    let total_rows = b.reduce(RedOp::Sum, rows, 0, false).unwrap();
    let total_cols = b.reduce(RedOp::Sum, cols, 0, false).unwrap();
    let out = b
        .binary(ElementwiseBinOp::Add, total_rows, total_cols)
        .unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| x_step("x", &[4, 6], move |i| ((i * (s + 3)) % 7) as f32 - 3.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "reduce_sum_rows",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: true,
    }
}

/// `x @ w` over a `[3, 8]` slot and a `[8, 5]` constant, small integers throughout, so every product and
/// partial sum is exact in FP16.
fn matmul_const() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 8])).unwrap();
    let w = b.constant("w", f16(&[8, 5])).unwrap();
    let out = b.matmul(x, w).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[constant("w", &[8, 5], |i| (i % 5) as f32 - 2.0)]);
    let steps = (0..2)
        .map(|s| x_step("x", &[3, 8], move |i| ((i + s) % 4) as f32 - 1.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "matmul_const",
            graph,
            store,
            steps,
        },
        exact: true,
    }
}

/// Layout and movement ops in one chain over a `[2, 3, 4]` slot: transpose, reshape, slice, concat and a
/// broadcast, each moving bits without changing them.
fn movement_chain() -> Row {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", f16(&[2, 3, 4]))
        .unwrap();
    let t = b.transpose(x, vec![2, 0, 1]).unwrap();
    let flat = b.reshape(t, vec![4, 6]).unwrap();
    let head = b.slice(flat, 1, 0, 3).unwrap();
    let tail = b.slice(flat, 1, 3, 6).unwrap();
    let swapped = b.concat(1, &[tail, head]).unwrap();
    let bias = b.constant("bias", f16(&[1, 6])).unwrap();
    let wide = b.broadcast(bias, vec![4, 6]).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, swapped, wide).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[constant("bias", &[1, 6], |i| 100.0 * i as f32)]);
    let steps = (0..3)
        .map(|s| x_step("x", &[2, 3, 4], move |i| ((i * (s + 1)) % 13) as f32))
        .collect();
    Row {
        fixture: Fixture {
            name: "movement_chain",
            graph,
            store,
            steps,
        },
        exact: true,
    }
}

/// A four-dimensional add: the driver pads every argument to five dimensions, and the row layout must survive.
fn rank_four_add() -> Row {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", f16(&[2, 3, 2, 2]))
        .unwrap();
    let w = b.constant("w", f16(&[2, 3, 2, 2])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, w).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[constant("w", &[2, 3, 2, 2], |i| 10.0 * i as f32)]);
    Row {
        fixture: Fixture {
            name: "rank_four_add",
            graph,
            store,
            steps: vec![x_step("x", &[2, 3, 2, 2], |i| i as f32)],
        },
        exact: true,
    }
}

/// F32 data crossing the boundary: an F32 slot is converted to F16, added, and converted back, so the region's
/// arguments are F32 and its arithmetic F16.
fn f32_boundary() -> Row {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![2, 4]))
        .unwrap();
    let narrow = b.cast(x, DType::F16).unwrap();
    let w = b.constant("w", f16(&[2, 4])).unwrap();
    let sum = b.binary(ElementwiseBinOp::Add, narrow, w).unwrap();
    let out = b.cast(sum, DType::F32).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[constant("w", &[2, 4], |i| i as f32)]);
    let steps = (0..2)
        .map(|s| {
            vec![poot_eval::test_support::StepFixture {
                key: vpu_common::slot_key("x"),
                tensor: poot_tensor::HostTensor::f32(
                    vec![2, 4],
                    (0..8).map(|i| (i as f32 - 3.0) * (s + 1) as f32).collect(),
                ),
            }]
        })
        .collect();
    Row {
        fixture: Fixture {
            name: "f32_boundary",
            graph,
            store,
            steps,
        },
        exact: true,
    }
}

/// `x / sum(exp(y - max(y)))` over two `[3, 5]` F16 slots: a divide by a computed divisor the lowering proves
/// inside its range, a softmax's, one per row and broadcast along it.
fn computed_divide_slots() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 5])).unwrap();
    let y = b.slot_named(Slot::Activation, "y", f16(&[3, 5])).unwrap();
    let maximum = b.reduce(RedOp::Max, y, 1, true).unwrap();
    let shifted = b.binary(ElementwiseBinOp::Sub, y, maximum).unwrap();
    let exponential = b.unary(ElementwiseUnOp::Exp, shifted).unwrap();
    let divisor = b.reduce(RedOp::Sum, exponential, 1, true).unwrap();
    let out = b.binary(ElementwiseBinOp::Div, x, divisor).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| {
            let mut step = x_step("x", &[3, 5], move |i| ((i + 3 * s) % 9) as f32 - 4.0);
            step.extend(x_step("y", &[3, 5], move |i| {
                ((i * 2 + s) % 7) as f32 * 0.5 + 0.5
            }));
            step
        })
        .collect();
    Row {
        fixture: Fixture {
            name: "computed_divide_slots",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: false,
    }
}

/// `op(x, y)` over two `[3, 5]` F16 slots whose values stay small enough that every step is exactly
/// representable (or, when `exact` is false, within FP16 tolerance).
fn binary_slots(name: &'static str, op: ElementwiseBinOp, exact: bool) -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 5])).unwrap();
    let y = b.slot_named(Slot::Activation, "y", f16(&[3, 5])).unwrap();
    let out = b.binary(op, x, y).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| {
            let mut step = x_step("x", &[3, 5], move |i| ((i + 3 * s) % 9) as f32 - 4.0);
            step.extend(x_step("y", &[3, 5], move |i| {
                ((i * 2 + s) % 7) as f32 * 0.5 + 0.5
            }));
            step
        })
        .collect();
    Row {
        fixture: Fixture {
            name,
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact,
    }
}

/// `op(x)` over a `[3, 5]` F16 slot of positive values, so a square root is defined and a negation has no zero
/// to disagree on: measured on Lunar Lake, the NPU's `Negative` of `+0` is `+0` where the oracle's is `-0`
/// (the sign of a zero, nothing else).
fn unary_slot(name: &'static str, op: ElementwiseUnOp, exact: bool) -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 5])).unwrap();
    let out = b.unary(op, x).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| {
            x_step("x", &[3, 5], move |i| {
                ((i + 5 * s) % 12) as f32 * 0.75 + 0.25
            })
        })
        .collect();
    Row {
        fixture: Fixture {
            name,
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact,
    }
}

/// Row and column maxima of a `[4, 6]` slot, kept apart by `keepdim` and combined by a broadcasting subtract.
fn reduce_max_rows() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[4, 6])).unwrap();
    let rows = b.reduce(RedOp::Max, x, 1, true).unwrap();
    let cols = b.reduce(RedOp::Max, x, 0, true).unwrap();
    let out = b.binary(ElementwiseBinOp::Sub, rows, cols).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..3)
        .map(|s| x_step("x", &[4, 6], move |i| ((i * (s + 3)) % 13) as f32 - 6.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "reduce_max_rows",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: true,
    }
}

/// Inline scalar literals as operands: `max(x * 0.5 + 1.5 - 2.0, 0.0)` and the indicator `ge(x, 1.0)`, added.
/// Every literal is a constant the planner defines for its consumer.
fn literal_operands() -> Row {
    let b = Builder::for_tests();
    let x = b.slot_named(Slot::Activation, "x", f16(&[3, 5])).unwrap();
    let scaled = b
        .binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.5))
        .unwrap();
    let shifted = b
        .binary_scalar(ElementwiseBinOp::Add, scaled, Scalar::F32(1.5))
        .unwrap();
    let lowered = b
        .binary_scalar(ElementwiseBinOp::Sub, shifted, Scalar::F32(2.0))
        .unwrap();
    let relu = b
        .binary_scalar(ElementwiseBinOp::Max, lowered, Scalar::F32(0.0))
        .unwrap();
    let flag = b
        .binary_scalar(ElementwiseBinOp::Ge, x, Scalar::F32(1.0))
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, relu, flag).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| x_step("x", &[3, 5], move |i| ((i + 4 * s) % 11) as f32 - 5.0))
        .collect();
    Row {
        fixture: Fixture {
            name: "literal_operands",
            graph,
            store: WeightStore::builder().build(),
            steps,
        },
        exact: true,
    }
}

/// An iota as a gather index: rows `0..4` of a `[6, 4]` table, the index range a constant the graph defines.
fn iota_gather() -> Row {
    let b = Builder::for_tests();
    let table = b.constant("table", f16(&[6, 4])).unwrap();
    let ids = b.iota_i32(4).unwrap();
    let out = b.gather(table, 0, ids).unwrap();
    let graph = b.finish(out).unwrap();
    Row {
        fixture: Fixture {
            name: "iota_gather",
            graph,
            store: store(&[constant("table", &[6, 4], |i| i as f32 * 0.5)]),
            steps: vec![Vec::new(), Vec::new()],
        },
        exact: true,
    }
}

/// The KV-cache slot write: a two-row update written into a `[6, 4]` cache at a literal row index.
fn update_slice_literal() -> Row {
    let b = Builder::for_tests();
    let cache = b.constant("cache", f16(&[6, 4])).unwrap();
    let row = b.slot_named(Slot::Activation, "row", f16(&[2, 4])).unwrap();
    let out = b.dynamic_update_slice(cache, row, 3, 0).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = (0..2)
        .map(|s| x_step("row", &[2, 4], move |i| (i + 1 + 10 * s) as f32))
        .collect();
    Row {
        fixture: Fixture {
            name: "update_slice_literal",
            graph,
            store: store(&[constant("cache", &[6, 4], |i| -(i as f32))]),
            steps,
        },
        exact: true,
    }
}

/// The same write at an I32 position slot that differs on every step: one recording, three positions.
fn update_slice_runtime() -> Row {
    let b = Builder::for_tests();
    let cache = b.constant("cache", f16(&[6, 4])).unwrap();
    let row = b.slot_named(Slot::Activation, "row", f16(&[2, 4])).unwrap();
    let pos = b
        .slot_named(
            Slot::Activation,
            "pos",
            TensorType::new(Vec::new(), DType::I32),
        )
        .unwrap();
    let out = b.dynamic_update_slice_dyn(cache, row, pos, 0).unwrap();
    let graph = b.finish(out).unwrap();
    let steps = [0, 2, 4]
        .into_iter()
        .map(|at: i32| {
            let mut step = x_step("row", &[2, 4], move |i| (i + 1) as f32 + 10.0 * at as f32);
            step.push(poot_eval::test_support::StepFixture {
                key: vpu_common::slot_key("pos"),
                tensor: poot_tensor::HostTensor::i32(Vec::new(), vec![at]),
            });
            step
        })
        .collect();
    Row {
        fixture: Fixture {
            name: "update_slice_runtime",
            graph,
            store: store(&[constant("cache", &[6, 4], |i| -(i as f32))]),
            steps,
        },
        exact: true,
    }
}

fn bank() -> Vec<Row> {
    vec![
        add_consts(),
        scale_shift_slot(),
        running_sum_state(),
        exp_slot(),
        reduce_sum_rows(),
        matmul_const(),
        movement_chain(),
        rank_four_add(),
        f32_boundary(),
        binary_slots("sub_slots", ElementwiseBinOp::Sub, true),
        binary_slots("max_slots", ElementwiseBinOp::Max, true),
        binary_slots("ge_slots", ElementwiseBinOp::Ge, true),
        computed_divide_slots(),
        unary_slot("neg_slot", ElementwiseUnOp::Neg, true),
        unary_slot("sqrt_slot", ElementwiseUnOp::Sqrt, false),
        reduce_max_rows(),
        literal_operands(),
        iota_gather(),
        update_slice_literal(),
        update_slice_runtime(),
    ]
}

/// The declared fixture bank, through the ordinary route onto the NPU, every step's output (which is the
/// carried state for the running sum) against the shared CPU oracle, element by element.
#[test]
fn the_fixture_bank_matches_the_oracle_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    for row in bank() {
        let fixture = &row.fixture;
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
            .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
        assert_eq!(outputs.len(), fixture.steps.len());
        for (i, (got, step)) in outputs.iter().zip(&fixture.steps).enumerate() {
            let want = oracle(step);
            assert_matches(fixture.name, i, got, &want, row.exact);
        }
    }
}

/// Rows of an embedding lookup: a `[6, 4]` F16 table gathered by an I32 index slot, two steps with different
/// indices so the recording replays over indices it had not seen.
fn gather_rows() -> Row {
    let b = Builder::for_tests();
    let table = b.constant("table", f16(&[6, 4])).unwrap();
    let ids = b
        .slot_named(
            Slot::Activation,
            "ids",
            TensorType::new(vec![3], DType::I32),
        )
        .unwrap();
    let out = b.gather(table, 0, ids).unwrap();
    let graph = b.finish(out).unwrap();
    let store = store(&[constant("table", &[6, 4], |i| i as f32)]);
    let step = |ids: [i32; 3]| {
        vec![poot_eval::test_support::StepFixture {
            key: vpu_common::slot_key("ids"),
            tensor: poot_tensor::HostTensor::i32(vec![3], ids.to_vec()),
        }]
    };
    Row {
        fixture: Fixture {
            name: "gather_rows",
            graph,
            store,
            steps: vec![step([4, 0, 5]), step([1, 1, 2])],
        },
        exact: true,
    }
}

/// SC-gather: an embedding gather by I32 indices, F16 rows moved bit for bit.
///
/// Mutation (planner): lower `Gather` to `VpuOp::Reshape` in `opset_op`; the rows differ.
#[test]
fn a_gather_by_i32_indices_returns_its_rows_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let row = gather_rows();
    let fixture = &row.fixture;
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
    assert_matches(
        fixture.name,
        0,
        &outputs[0],
        &oracle(&fixture.steps[0]),
        true,
    );
}

/// One step's I32 activation `name` of `shape`.
fn i32_step(name: &str, shape: &[usize], words: Vec<i32>) -> poot_eval::test_support::StepFixture {
    poot_eval::test_support::StepFixture {
        key: vpu_common::slot_key(name),
        tensor: poot_tensor::HostTensor::i32(shape.to_vec(), words),
    }
}

/// I32 sums and products are exact words that wrap, over the whole range: past FP16's and FP32's exact
/// integers, and past the ends of the range. Two operands from slots and one literal, as a block address is
/// computed.
///
/// Mutation: lower the I32 `Multiply` to `VpuOp::Add` in `lower_eqn`'s word arm; the products differ.
#[test]
fn i32_sums_and_products_are_exact_words_that_wrap_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let b = Builder::for_tests();
    let words = |name: &str| {
        b.slot_named(
            Slot::Activation,
            name,
            TensorType::new(vec![1, 12], DType::I32),
        )
        .unwrap()
    };
    let (x, y) = (words("x"), words("y"));
    let sum = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    let product = b.binary(ElementwiseBinOp::Mul, x, y).unwrap();
    let address = b
        .binary_scalar(ElementwiseBinOp::Mul, x, Scalar::I32(16))
        .unwrap();
    let out = b.concat(0, &[sum, product, address]).unwrap();
    let graph = b.finish(out).unwrap();
    let x_words = vec![
        0,
        1,
        -1,
        2047,
        2049,
        65_537,
        16_777_217,
        123_456_789,
        1 << 30,
        i32::MAX,
        i32::MIN,
        134_217_727,
    ];
    let y_words = vec![
        7,
        2_147_483_646,
        -1,
        2049,
        2049,
        65_537,
        3,
        -987_654_321,
        5,
        1,
        -1,
        16,
    ];
    let steps = [(x_words.clone(), y_words.clone()), (y_words, x_words)]
        .into_iter()
        .map(|(x, y)| vec![i32_step("x", &[1, 12], x), i32_step("y", &[1, 12], y)])
        .collect();
    let fixture = Fixture {
        name: "i32_words",
        graph,
        store: WeightStore::builder().build(),
        steps,
    };
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outputs.len(), fixture.steps.len());
    for (step, (got, inputs)) in outputs.iter().zip(&fixture.steps).enumerate() {
        assert_eq!(
            got.as_i32().expect("I32 words"),
            oracle(inputs).as_i32().expect("I32 words"),
            "step {step}"
        );
    }
}

/// The paged cache's logical view, as the models trace it: the pool read through a block table, the slot of
/// every position computed in I32 on the device. The pool holds 65536 slots, so a slot address computed in FP16
/// would name another row, and the table names the last block, a block past FP16's exact integers' slots and the
/// first.
///
/// Mutation: lower the I32 `Add` to `VpuOp::Multiply` in `lower_eqn`'s word arm; other rows are read.
#[test]
fn a_paged_cache_view_reads_the_blocks_its_table_names_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    const SLOTS: usize = 65_536;
    const BLOCK: usize = 16;
    let b = Builder::for_tests();
    let pool = b.constant("pool", f16(&[SLOTS, 2, 4])).unwrap();
    let table = b
        .slot_named(
            Slot::Activation,
            "table",
            TensorType::new(vec![2, 4], DType::I32),
        )
        .unwrap();
    let view = poot_graph_ir::ops::paged_view(
        &b,
        pool,
        table,
        std::num::NonZeroUsize::new(BLOCK).unwrap(),
    )
    .unwrap();
    let graph = b.finish(view).unwrap();
    // Every value is an exact FP16 integer, and neighbouring slots differ.
    let store = store(&[constant("pool", &[SLOTS, 2, 4], |i| (i % 2039) as f32)]);
    let steps = [
        vec![4095, 0, 2049, 257, 1, 4094, 128, 3000],
        vec![7, 4095, 4095, 0, 2048, 2047, 513, 1025],
    ]
    .into_iter()
    .map(|blocks| vec![i32_step("table", &[2, 4], blocks)])
    .collect();
    let fixture = Fixture {
        name: "paged_view",
        graph,
        store,
        steps,
    };
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outputs.len(), fixture.steps.len());
    for (step, (got, inputs)) in outputs.iter().zip(&fixture.steps).enumerate() {
        assert_matches(fixture.name, step, got, &oracle(inputs), true);
    }
}

/// POOT-1735: updating a non-leading cache axis (`DynamicUpdateSlice` on `axis = 2`) from per-row slices of a
/// transposed projection (`MatMul -> Reshape([2, 8, 2, 64]) -> Transpose([0, 2, 1, 3]) -> Slice(axis = 0)`) writes
/// each row's own slice on the NPU.
///
/// Mutation: emit `ScatterUpdate` directly on `axis = 2` in `lower_update_slice` without flattening `0..=axis` into
/// axis 0; `vpux-compiler` 8.3's `ResolveScatterUpdateByTranspose` + `UpstreamSlice` miscomputes the second row's
/// slice offset as `1 * 64` instead of `1 * 8 * 2 * 64` and writes the first row's elements into row 1.
#[test]
fn a_sliced_transposed_row_updates_a_non_leading_axis_on_the_npu() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", f16(&[2, 8, 128]))
        .unwrap();
    let st = b
        .slot_named(Slot::Activation, "st", f16(&[2, 2, 32, 64]))
        .unwrap();
    let p0 = b
        .slot_named(Slot::Activation, "p0", TensorType::new(vec![], DType::I32))
        .unwrap();
    let p1 = b
        .slot_named(Slot::Activation, "p1", TensorType::new(vec![], DType::I32))
        .unwrap();
    let w = b.constant("w", f16(&[128, 128])).unwrap();
    let mm = b.matmul(x, w).unwrap();
    let rs = b.reshape(mm, vec![2, 8, 2, 64]).unwrap();
    let tr = b.transpose(rs, vec![0, 2, 1, 3]).unwrap();
    let s0 = b.slice(tr, 0, 0, 1).unwrap();
    let s1 = b.slice(tr, 0, 1, 2).unwrap();
    let c0 = b.slice(st, 0, 0, 1).unwrap();
    let c1 = b.slice(st, 0, 1, 2).unwrap();
    let u0 = b.dynamic_update_slice_dyn(c0, s0, p0, 2).unwrap();
    let u1 = b.dynamic_update_slice_dyn(c1, s1, p1, 2).unwrap();
    let out = b.concat(0, &[u0, u1]).unwrap();
    let graph = b.finish(out).unwrap();
    // Small integer inputs and weights keep every dot product exact in FP16.
    let store = store(&[constant("w", &[128, 128], |i| ((i % 7) as f32) - 3.0)]);
    let steps = [(0, 8), (4, 16)]
        .into_iter()
        .enumerate()
        .map(|(s, (at0, at1))| {
            let mut step = x_step("x", &[2, 8, 128], move |i| {
                (((i + s * 17) % 11) as f32) - 5.0
            });
            step.extend(x_step("st", &[2, 2, 32, 64], move |i| {
                ((i + s * 5) % 13) as f32
            }));
            step.push(i32_step("p0", &[], vec![at0]));
            step.push(i32_step("p1", &[], vec![at1]));
            step
        })
        .collect();
    let fixture = Fixture {
        name: "sliced_transposed_dus",
        graph,
        store,
        steps,
    };
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(outputs.len(), fixture.steps.len());
    for (step, (got, inputs)) in outputs.iter().zip(&fixture.steps).enumerate() {
        assert_matches(fixture.name, step, got, &oracle(inputs), true);
    }
}

/// The whole program is one graph: the vendor compiler runs once however many equations it holds, and each
/// step is one replay of one recording. The movement chain has eight equations; three steps are three
/// replays.
///
/// Mutation: make `poot-graph-plan`'s `package` return no region for `ArtifactGranularity::Graph`. The
/// engine finds a graph node outside any region and the load is refused ("a graph node outside any region").
#[test]
fn a_program_is_one_compiled_graph_and_one_replay_per_step() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let fixture = movement_chain().fixture;
    assert_eq!(fixture.steps.len(), 3);
    poot_executor_parity::run_outputs(&mut npu.engine, target, &fixture)
        .unwrap_or_else(|e| panic!("{e}"));
    let device = npu.engine.device();
    assert_eq!(device.compiles(), 1, "eight equations compile as one graph");
    assert_eq!(device.replays(), 3, "one replay per step");
}

/// POOT-1254: the profile of a real Intel NPU states the host cost of every replay call, and the queue wait of
/// each execution is taken out of it. Mutations: remove `VpuDevice::blocked_time` (the trait's `None`), and no
/// cost is stated; drop `self.record_blocked(..)` in `L0Context::execute`, and the blocked time below is zero.
#[test]
fn vpu_replays_report_their_host_cost_without_their_executions() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let fixture = add_consts().fixture;
    let replay = poot_executor_parity::replay_cost::run_replay_host_cost_is_reported(
        &mut npu.engine,
        target,
        &fixture,
    )
    .unwrap();
    assert!(
        !replay.blocked.is_zero(),
        "an NPU replay waits for its execution: {replay:?}"
    );
    eprintln!("vpu replay cost: {replay:?}");
}

/// Equations the NPU's lowering cannot take are typed refusals naming the equation and the target, before any
/// buffer is allocated: a BF16 add is not computed in FP16, an F32 add is refused naming the missing contract
/// once the target records none, `Log` has no opset op, a literal FP16 cannot hold is not saturated, a
/// conversion through BF16 changes the value.
///
/// Mutation: drop the arithmetic check in `lower_eqn` (poot-graph-plan); the BF16 add is admitted and the
/// first assertion fails.
#[test]
fn equations_the_npu_cannot_lower_are_refused_with_typed_capabilities() {
    use poot_graph_plan::Capability;
    let Some(npu) = npu() else { return };
    let target = npu.engine.device().target();
    let poot_graph_plan::Target::Npu(poot_graph_plan::NpuTarget::Vpu { target: id, caps }) = target
    else {
        panic!("the NPU device plans for a Vpu target");
    };
    let add_of = |dtype: DType| {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::new(vec![2, 3], dtype)).unwrap();
        let y = b.constant("y", TensorType::new(vec![2, 3], dtype)).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
        b.finish(out).unwrap()
    };
    let refusal = refusal_of(add_of(DType::BF16), target);
    assert_eq!(
        refusal.missing,
        Capability::Arithmetic { dtype: DType::BF16 }
    );
    assert_eq!(
        refusal.target,
        poot_target::TargetId::Vpu(poot_target::VpuTargetId::Npu4)
    );
    let uncontracted = poot_graph_plan::Target::Npu(poot_graph_plan::NpuTarget::Vpu {
        target: id,
        caps: poot_target::VpuCaps {
            narrowing: None,
            ..caps
        },
    });
    assert_eq!(
        refusal_of(add_of(DType::F32), uncontracted).missing,
        Capability::NarrowingContract { dtype: DType::F32 }
    );

    let log = {
        let b = Builder::for_tests();
        let x = b.constant("x", f16(&[2, 3])).unwrap();
        let out = b.unary(ElementwiseUnOp::Log, x).unwrap();
        b.finish(out).unwrap()
    };
    let log_refusal = refusal_of(log, target);
    assert_eq!(log_refusal.missing, Capability::VpuOpset);

    let literal = {
        let b = Builder::for_tests();
        let x = b.constant("x", f16(&[2, 3])).unwrap();
        let out = b
            .binary_scalar(ElementwiseBinOp::Add, x, poot_graph_ir::Scalar::F32(1.0e10))
            .unwrap();
        b.finish(out).unwrap()
    };
    assert_eq!(
        refusal_of(literal, target).missing,
        Capability::DtypeLowering
    );

    let through_bf16 = {
        let b = Builder::for_tests();
        let x = b.constant("x", f16(&[2, 3])).unwrap();
        let out = b.cast(x, DType::BF16).unwrap();
        b.finish(out).unwrap()
    };
    assert_eq!(
        refusal_of(through_bf16, target).missing,
        Capability::DtypeLowering
    );
}

/// Unloading an executable releases every buffer it allocated: the device's live byte count returns to zero
/// for every buffer role.
///
/// Mutation: in `VpuDevice::allocate` forget the charge (`std::mem::forget(charge)`); live bytes stay
/// non-zero after unload.
#[test]
fn every_buffer_is_released_when_the_executable_is_unloaded() {
    use poot_executor::{Executor, NoSync, StepInputs};
    use std::sync::Arc;

    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    let row = scale_shift_slot();
    let fixture = &row.fixture;
    let live = |engine: &poot_executor::Engine<poot_npu::VpuDevice>| -> u64 {
        engine
            .device()
            .memory()
            .iter()
            .map(|(_, counters)| counters.live_bytes)
            .sum()
    };
    let exe = npu
        .engine
        .load_weights(
            Arc::new(fixture.store.clone()),
            poot_executor_parity::fixture_weights(fixture),
            None,
        )
        .expect("the weights load");
    let program = poot_executor_parity::staged_on(&npu.engine, fixture, target);
    let entry = npu
        .engine
        .add_entry(exe, &program)
        .expect("the entry compiles and loads");
    let mut inputs = StepInputs::new();
    for step in &fixture.steps[0] {
        inputs.push(step.key.clone(), step.tensor.shape(), step.tensor.view());
    }
    npu.engine
        .step(exe, entry, &inputs, &mut NoSync)
        .expect("the step runs");
    assert!(
        live(&npu.engine) > 0,
        "a loaded and stepped entry holds device buffers"
    );
    npu.engine.unload(exe).expect("the executable unloads");
    let memory = npu.engine.device().memory();
    assert!(!memory.is_empty(), "the device counted its allocations");
    for (role, counters) in &memory {
        assert!(counters.allocations > 0, "{role:?}");
        assert_eq!(
            counters.live_bytes, 0,
            "{role:?} holds {} bytes after unload",
            counters.live_bytes
        );
    }
}

/// Capture-and-replay: the second pass replays the recording over reset state and equals the first pass bit
/// for bit, for a stateless graph over changing inputs and for the carried running sum.
///
/// Mutation: in `VpuDevice::write_with` skip the `fill`, so a reset or an input write never reaches the
/// buffer; the second pass reads stale state and differs.
#[test]
fn replaying_a_recording_over_reset_state_is_bit_identical() {
    let Some(mut npu) = npu() else { return };
    let target = npu.engine.device().target();
    for row in [scale_shift_slot(), running_sum_state()] {
        let fixture = &row.fixture;
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        poot_executor_parity::run_capture_replay(&mut npu.engine, target, fixture, &mut oracle)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// The one blob file in a cache directory.
fn only_blob(dir: &std::path::Path) -> std::path::PathBuf {
    let mut blobs: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "blob"))
        .collect();
    assert_eq!(
        blobs.len(),
        1,
        "the cache holds exactly one compiled region: {blobs:?}"
    );
    blobs.pop().unwrap()
}

/// Run the scale-and-shift fixture on a fresh engine over a device opened with `cache_dir`, comparing every
/// step with the oracle, and return `(compiles, cache_hits)`.
fn run_scale_shift_with_cache(cache_dir: &std::path::Path) -> Option<(u64, u64)> {
    run_scale_shift_over_stack(cache_dir, |_| {}).map(|(counts, _)| counts)
}

/// [`run_scale_shift_with_cache`], with the driver and compiler files of the process that ran it.
/// `before_the_run` is given those files as the device opened, before anything is compiled.
fn run_scale_shift_over_stack(
    cache_dir: &std::path::Path,
    before_the_run: impl FnOnce(&[std::path::PathBuf]),
) -> Option<((u64, u64), Vec<std::path::PathBuf>)> {
    let mut npu = vpu_common::npu_with(poot_npu::VpuConfig {
        cache_dir: Some(cache_dir.to_owned()),
        ..poot_npu::VpuConfig::default()
    })?;
    let opened = npu
        .engine
        .device()
        .user_mode_libraries()
        .expect("the stack is found");
    before_the_run(&opened);
    let target = npu.engine.device().target();
    let row = scale_shift_slot();
    let fixture = &row.fixture;
    let mut oracle = oracle_for(&fixture.graph, &fixture.store);
    let outputs = poot_executor_parity::run_outputs(&mut npu.engine, target, fixture)
        .unwrap_or_else(|e| panic!("{}: {e}", fixture.name));
    for (i, (got, step)) in outputs.iter().zip(&fixture.steps).enumerate() {
        assert_matches(fixture.name, i, got, &oracle(step), true);
    }
    let device = npu.engine.device();
    let stack = device
        .user_mode_libraries()
        .expect("the loaded stack is found");
    Some(((device.compiles(), device.cache_hits()), stack))
}

/// Set in the processes a row starts as its children (over a copied user-mode stack, or under an environment):
/// the blob cache each runs over.
const STACK_CHILD_CACHE: &str = "POOT_VPU_TEST_STACK_CHILD_CACHE";
/// The line such a process reports with.
const STACK_CHILD: &str = "STACK-CHILD";

/// Run `row` in a process of its own, as the child [`STACK_CHILD_CACHE`] makes it, over `cache`, its loader
/// finding the user-mode stack in `stack` first; fail where it fails, and return what it reports.
fn run_row_under(row: &str, cache: &std::path::Path, stack: &std::path::Path) -> String {
    let mut path = stack.as_os_str().to_owned();
    if let Some(rest) = std::env::var_os("LD_LIBRARY_PATH") {
        path.push(":");
        path.push(rest);
    }
    let report = run_row_with(row, cache, "LD_LIBRARY_PATH", &path);
    println!("RECEIPT under {}:{report}", stack.display());
    report
}

/// Run `row` in a process of its own, as the child [`STACK_CHILD_CACHE`] makes it, over `cache`, with the
/// environment variable `name` set to `value`; fail where it fails, and return what it reports.
fn run_row_with(
    row: &str,
    cache: &std::path::Path,
    name: &str,
    value: impl AsRef<std::ffi::OsStr>,
) -> String {
    let output = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .args([row, "--exact", "--nocapture", "--test-threads=1"])
        .env(STACK_CHILD_CACHE, cache)
        .env(name, value)
        .output()
        .expect("the process starts");
    let text = String::from_utf8_lossy(&output.stdout);
    let report = text
        .lines()
        .find_map(|line| line.split_once(STACK_CHILD))
        .unwrap_or_else(|| {
            panic!(
                "no report from the process: {text}\n{}",
                String::from_utf8_lossy(&output.stderr)
            )
        })
        .1;
    assert!(
        output.status.success(),
        "{text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    report.to_owned()
}

/// The child of a row over a copied stack: [`run_scale_shift_over_stack`] over `cache`, reported as its counts
/// and the stack's files; returns the files.
fn report_stack_child(
    cache: &std::path::Path,
    before_the_run: impl FnOnce(&[std::path::PathBuf]),
) -> Vec<std::path::PathBuf> {
    let ((compiles, hits), stack) = run_scale_shift_over_stack(cache, before_the_run)
        .expect("the device the row's first process opened");
    let words: Vec<_> = stack.iter().map(|p| p.to_str().unwrap()).collect();
    println!("{STACK_CHILD} {compiles} {hits} {}", words.join(" "));
    stack
}

/// The counts of [`report_stack_child`] run as `row` under `stack`. Fails if the process names any of the
/// stack's files elsewhere.
fn run_scale_shift_under(
    row: &str,
    cache: &std::path::Path,
    stack: &std::path::Path,
) -> (u64, u64) {
    let report = run_row_under(row, cache, stack);
    let mut words = report.split_whitespace();
    let mut count = || words.next().unwrap().parse().unwrap();
    let counts = (count(), count());
    let loaded: Vec<_> = words.collect();
    assert!(
        !loaded.is_empty()
            && loaded
                .iter()
                .all(|library| std::path::Path::new(library).parent() == Some(stack)),
        "the process loads the stack under test: {loaded:?}"
    );
    counts
}

/// A copy of the user-mode stack `libraries` in a fresh directory, the compiler's file grown by `grown` bytes:
/// the loader still maps it, and it still reports the compiler version it did.
fn copy_stack(name: &str, libraries: &[std::path::PathBuf], grown: usize) -> std::path::PathBuf {
    let dir = vpu_common::fresh_cache_dir(name);
    std::fs::create_dir_all(&dir).unwrap();
    for library in libraries {
        let file = library.file_name().unwrap().to_str().unwrap();
        let mut bytes = std::fs::read(library).unwrap();
        if file.starts_with("libopenvino_intel_npu_compiler.so") {
            bytes.resize(bytes.len() + grown, 0);
        }
        std::fs::write(dir.join(file), bytes).unwrap();
        // The Level Zero loader asks for the driver by its soname.
        if let Some(version) = file.strip_prefix("libze_intel_npu.so.")
            && version != "1"
        {
            std::os::unix::fs::symlink(file, dir.join("libze_intel_npu.so.1")).unwrap();
        }
    }
    dir
}

/// The cache is keyed on the loaded driver and compiler files, not on the version the compiler reports: a
/// process that loads a copy of the stack from another directory loads the blob, and one whose copy of the
/// compiler differs by one appended byte, the same compiler version to Level Zero, compiles again.
///
/// Mutation: leave the `library=` lines out of `BlobOrigin::new`; the changed compiler loads the cached blob.
#[test]
fn a_blob_is_loaded_only_by_the_driver_and_compiler_files_that_built_it() {
    const ROW: &str = "a_blob_is_loaded_only_by_the_driver_and_compiler_files_that_built_it";
    if let Some(cache) = std::env::var_os(STACK_CHILD_CACHE) {
        report_stack_child(std::path::Path::new(&cache), |_| {});
        return;
    }
    let cache = vpu_common::fresh_cache_dir("stack");
    let Some((first, libraries)) = run_scale_shift_over_stack(&cache, |_| {}) else {
        return;
    };
    assert_eq!(first, (1, 0));
    println!("RECEIPT the user-mode stack: {libraries:?}");
    // The key was made before the compiler was loaded: what the compile then loaded is the file it names.
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    assert_eq!(libraries.len(), 3, "{libraries:?}");
    for library in &libraries {
        assert!(
            maps.contains(library.to_str().unwrap()),
            "{} is mapped after a compile",
            library.display()
        );
    }
    let same = copy_stack("stack-copy", &libraries, 0);
    let changed = copy_stack("stack-changed", &libraries, 1);
    assert_eq!(
        run_scale_shift_under(ROW, &cache, &same),
        (0, 1),
        "the same files elsewhere are the same compiler"
    );
    assert_eq!(
        run_scale_shift_under(ROW, &cache, &changed),
        (1, 0),
        "a compiler of other bytes compiles for itself"
    );
    assert_eq!(
        run_scale_shift_with_cache(&cache).unwrap(),
        (0, 1),
        "the first compiler's blob is still its own"
    );
    for dir in [cache, same, changed] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The files of the user-mode stack as a device opened here names them; `None` (a printed SKIP) without it.
fn stack_of_this_process() -> Option<Vec<std::path::PathBuf>> {
    let (_lock, device) = vpu_common::device(poot_npu::VpuConfig::default())?;
    Some(device.user_mode_libraries().expect("the stack is found"))
}

/// The compiler among a stack's files.
fn compiler_of(stack: &[std::path::PathBuf]) -> &std::path::Path {
    stack
        .iter()
        .find(|library| {
            let name = library.file_name().unwrap().to_str().unwrap();
            name.starts_with("libopenvino_intel_npu_compiler.so")
        })
        .expect("the stack has a compiler")
}

/// The inode this process maps `path` from, if it maps it.
fn mapped_inode(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string("/proc/self/maps")
        .unwrap()
        .lines()
        .find(|line| line.ends_with(path.to_str().unwrap()))
        .map(|line| line.split_whitespace().nth(4).unwrap().parse().unwrap())
}

/// The compiled regions a cache directory holds.
fn blobs_in(cache: &std::path::Path) -> usize {
    std::fs::read_dir(cache).map_or(0, |entries| {
        entries
            .filter(|entry| {
                let path = entry.as_ref().unwrap().path();
                path.extension().is_some_and(|ext| ext == "blob")
            })
            .count()
    })
}

/// A blob is not kept once a file its key names is no longer the one the key was made from. A process opens over
/// a copy of the stack, and a compiler of other bytes is renamed over its compiler before the first compile
/// loads it (a package upgrade in that window): the region is compiled by the new file, runs, and is not stored.
/// The stack that was there then compiles for itself.
///
/// Mutation: `BlobCache::put` stores without asking its origin whether it still builds: the new compiler's blob
/// is filed under the old one's key, and the old one loads it.
#[test]
fn a_blob_built_after_its_compiler_was_replaced_is_not_stored() {
    use std::os::unix::fs::MetadataExt;
    const ROW: &str = "a_blob_built_after_its_compiler_was_replaced_is_not_stored";
    if let Some(cache) = std::env::var_os(STACK_CHILD_CACHE) {
        let stack = report_stack_child(std::path::Path::new(&cache), |stack| {
            let compiler = compiler_of(stack);
            assert_eq!(mapped_inode(compiler), None, "no compiler is loaded yet");
            let mut bytes = std::fs::read(compiler).unwrap();
            bytes.push(0);
            let upgrade = compiler.with_file_name("upgrade");
            std::fs::write(&upgrade, bytes).unwrap();
            std::fs::rename(&upgrade, compiler).unwrap();
        });
        let compiler = compiler_of(&stack);
        assert_eq!(
            mapped_inode(compiler),
            Some(std::fs::metadata(compiler).unwrap().ino()),
            "the compile loaded the new file"
        );
        return;
    }
    let Some(libraries) = stack_of_this_process() else {
        return;
    };
    let cache = vpu_common::fresh_cache_dir("replaced");
    let copy = copy_stack("stack-replaced", &libraries, 0);
    assert_eq!(run_scale_shift_under(ROW, &cache, &copy), (1, 0));
    assert_eq!(
        blobs_in(&cache),
        0,
        "the blob of a compiler the key does not name is not stored"
    );
    assert_eq!(
        run_scale_shift_with_cache(&cache).unwrap(),
        (1, 0),
        "the compiler that was there compiles for itself"
    );
    assert_eq!(blobs_in(&cache), 1);
    for dir in [cache, copy] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A compiler beside its loader that is a symlink to a file elsewhere is one compiler: after a process has
/// compiled with it, a second device of that process loads the blob.
///
/// Mutation: list the compiler beside the loader by the link's own path (do not resolve it): after the first
/// compile the stack holds the link and its target, the key differs, and the second device compiles again.
#[test]
fn a_linked_compiler_loads_its_own_blob_in_the_process_that_compiled_it() {
    const ROW: &str = "a_linked_compiler_loads_its_own_blob_in_the_process_that_compiled_it";
    if let Some(cache) = std::env::var_os(STACK_CHILD_CACHE) {
        let cache = std::path::Path::new(&cache);
        let (first, before) = run_scale_shift_over_stack(cache, |_| {}).expect("the device opens");
        let (second, after) = run_scale_shift_over_stack(cache, |_| {}).expect("it opens again");
        println!("{STACK_CHILD} {first:?} {second:?} {before:?}");
        assert_eq!(
            (first, second),
            ((1, 0), (0, 1)),
            "{before:?} then {after:?}"
        );
        assert_eq!(before, after);
        assert!(
            mapped_inode(compiler_of(&after)).is_some(),
            "the compiler named is the one mapped: {after:?}"
        );
        return;
    }
    let Some(libraries) = stack_of_this_process() else {
        return;
    };
    let cache = vpu_common::fresh_cache_dir("linked");
    // A compiler of other bytes than this process's, so the first device under it compiles.
    let copy = copy_stack("stack-linked", &libraries, 1);
    let elsewhere = copy.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let beside = copy.join(compiler_of(&libraries).file_name().unwrap());
    let target = elsewhere.join(beside.file_name().unwrap());
    std::fs::rename(&beside, &target).unwrap();
    std::os::unix::fs::symlink(&target, &beside).unwrap();
    run_row_under(ROW, &cache, &copy);
    for dir in [cache, copy] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A cache directory that cannot be written is refused as the device opens, by its path: nothing is compiled
/// first and then thrown away.
///
/// Mutation: drop the write probe of `BlobCache::open`; the device opens.
#[test]
fn a_cache_directory_that_cannot_be_written_is_refused_as_the_device_opens() {
    use std::os::unix::fs::PermissionsExt;
    if stack_of_this_process().is_none() {
        return;
    }
    let dir = vpu_common::fresh_cache_dir("read-only");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    let _lock = vpu_common::lock();
    let opened = poot_npu::VpuDevice::open_with(poot_npu::VpuConfig {
        cache_dir: Some(dir.clone()),
        ..poot_npu::VpuConfig::default()
    });
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let Err(refused) = opened else {
        panic!("the device opened over a directory it cannot write");
    };
    assert!(
        matches!(&refused, poot_npu::VpuError::CacheDirectory { dir: named, .. } if *named == dir),
        "{refused}"
    );
    assert!(
        refused.to_string().contains(dir.to_str().unwrap()),
        "{refused}"
    );
}

/// A compiler renamed, to any name, while a process has it loaded keeps compiling for that process: what a second
/// device of the process then compiles is not kept under the key of the new file at the compiler's path, so a
/// process holding only that file does not load the old compiler's work.
///
/// Mutation: keep a blob without requiring the listed compiler to be the loaded one (`graph_of` asks `put` with
/// `user_mode_libraries`): the second device files the old compiler's blob under the new file's digest, and the
/// new compiler's process loads it.
#[test]
fn a_blob_built_by_a_renamed_compiler_is_not_the_new_files() {
    const ROW: &str = "a_blob_built_by_a_renamed_compiler_is_not_the_new_files";
    /// The cache of the child that renames; any other child reports what a device over its cache does.
    const RENAMING: &str = "renaming";
    if let Some(cache) = std::env::var_os(STACK_CHILD_CACHE) {
        let cache = std::path::Path::new(&cache);
        if !cache.ends_with(RENAMING) {
            report_stack_child(cache, |_| {});
            return;
        }
        let (first, stack) =
            run_scale_shift_over_stack(&cache.join("first"), |_| {}).expect("the device opens");
        assert_eq!(first, (1, 0), "the compiler is loaded");
        let compiler = compiler_of(&stack);
        let loaded = mapped_inode(compiler).expect("the compiler is mapped");
        // A name that says nothing of what the file is.
        let kept = compiler.with_file_name("kept-aside");
        let mut bytes = std::fs::read(compiler).unwrap();
        bytes.push(0);
        std::fs::rename(compiler, &kept).unwrap();
        std::fs::write(compiler, bytes).unwrap();
        let (second, stack) = run_scale_shift_over_stack(&cache.join("second"), |_| {})
            .expect("a second device opens");
        println!("{STACK_CHILD} {second:?} {stack:?}");
        assert_eq!(second, (1, 0));
        assert_eq!(
            (mapped_inode(&kept), mapped_inode(compiler)),
            (Some(loaded), None),
            "the process still compiles with the file now kept aside"
        );
        return;
    }
    let Some(libraries) = stack_of_this_process() else {
        return;
    };
    let caches = vpu_common::fresh_cache_dir("renamed");
    let renaming = caches.join(RENAMING);
    // A compiler of other bytes than this process's.
    let copy = copy_stack("stack-renamed", &libraries, 1);
    run_row_under(ROW, &renaming, &copy);
    assert_eq!(
        run_scale_shift_under(ROW, &renaming.join("second"), &copy),
        (1, 0),
        "the new file compiles for itself"
    );
    for dir in [caches, copy] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The pinned release driver appends no build flags from the environment, which the blob cache's key does not
/// cover: a region compiles under a value that names an option no compiler has. A driver built to take it would
/// hand that option to its compiler.
///
/// Mutation: append the same option to what `build_flags` returns in `poot-npu/src/vpu.rs`; the compiler refuses
/// it.
#[test]
fn the_pinned_driver_takes_no_build_flags_from_the_environment() {
    const ROW: &str = "the_pinned_driver_takes_no_build_flags_from_the_environment";
    if let Some(cache) = std::env::var_os(STACK_CHILD_CACHE) {
        report_stack_child(std::path::Path::new(&cache), |_| {});
        return;
    }
    if stack_of_this_process().is_none() {
        return;
    }
    let cache = vpu_common::fresh_cache_dir("flags");
    let report = run_row_with(
        ROW,
        &cache,
        "ZE_INTEL_NPU_COMPILER_EXTRA_BUILD_FLAGS",
        "POOT_NO_SUCH_OPTION=\"YES\"",
    );
    println!("RECEIPT under extra build flags:{report}");
    assert!(report.trim_start().starts_with("1 0 "), "{report}");
    let _ = std::fs::remove_dir_all(&cache);
}

/// The driver's platform override cannot change what is compiled behind the blob cache's key: the pinned release
/// driver is built without the null device the variable asks for, and opens none under it. A driver built with
/// that device states the overridden PCI id, revision and tiles as the device's own, which are what it hands its
/// compiler (`umd/level_zero_driver/source/{device.cpp,ext/compiler.cpp}` of `intel/linux-npu-driver` at
/// v1.38.0, retrieved 2026-12-03; external text), and all three are in the key
/// (`the_blob_key_covers_the_region_the_options_the_device_and_the_compiler_build`).
///
/// Mutation: give the child a variable of another name; it opens.
#[test]
fn the_platform_override_leaves_the_pinned_driver_without_a_device() {
    const ROW: &str = "the_platform_override_leaves_the_pinned_driver_without_a_device";
    /// `ZE_RESULT_ERROR_UNINITIALIZED`: what `zeInit` answers where no driver initializes.
    const NO_DRIVER: u32 = 0x7800_0001;
    if std::env::var_os(STACK_CHILD_CACHE).is_some() {
        match poot_npu::VpuDevice::open() {
            Ok(_) => println!("{STACK_CHILD} opened"),
            Err(poot_npu::VpuError::L0 {
                source:
                    poot_l0_runtime::L0Error::Driver {
                        call: "zeInit",
                        result: NO_DRIVER,
                    },
                ..
            }) => println!("{STACK_CHILD} no driver"),
            Err(error) => println!("{STACK_CHILD} refused otherwise: {error}"),
        }
        return;
    }
    // The lock is held while the child tries the device.
    let Some((_lock, _device)) = vpu_common::device(poot_npu::VpuConfig::default()) else {
        return;
    };
    let unused = vpu_common::fresh_cache_dir("override");
    let report = run_row_with(ROW, &unused, "ZE_INTEL_NPU_PLATFORM_OVERRIDE", "LUNARLAKE");
    println!("RECEIPT under the platform override:{report}");
    assert_eq!(report.trim(), "no driver");
}

/// A cache directory that others can use is refused as the device opens, by its path, and left as it was: what
/// they could write there would run on the device.
///
/// Mutation: tighten the directory in `BlobCache::open` instead of refusing it, as the kernel cache does its
/// own.
#[test]
fn a_cache_directory_others_can_use_is_refused_as_the_device_opens() {
    use std::os::unix::fs::PermissionsExt;
    if stack_of_this_process().is_none() {
        return;
    }
    let dir = vpu_common::fresh_cache_dir("shared");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _lock = vpu_common::lock();
    let opened = poot_npu::VpuDevice::open_with(poot_npu::VpuConfig {
        cache_dir: Some(dir.clone()),
        ..poot_npu::VpuConfig::default()
    });
    let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o7777;
    let _ = std::fs::remove_dir_all(&dir);
    let Err(refused) = opened else {
        panic!("the device opened over a directory others can use");
    };
    assert!(
        matches!(&refused, poot_npu::VpuError::CacheDirectory { dir: named, .. } if *named == dir),
        "{refused}"
    );
    assert_eq!(mode, 0o755, "the directory is left as it was");
}

/// The blob cache: the first device compiles the region and leaves its blob on disk; a second device over the
/// same directory loads that blob and never runs the vendor compiler, and its output still equals the oracle.
///
/// Mutation: make `BlobCache::get` return `Ok(None)`; the second device compiles and the hit count is zero.
#[test]
fn a_second_device_loads_the_cached_blob_without_compiling() {
    let dir = vpu_common::fresh_cache_dir("hit");
    let Some(first) = run_scale_shift_with_cache(&dir) else {
        return;
    };
    assert_eq!(first, (1, 0), "an empty cache compiles once and hits never");
    let blob = only_blob(&dir);
    assert!(
        std::fs::metadata(&blob).unwrap().len() > 1000,
        "a whole blob is on disk"
    );
    let second = run_scale_shift_with_cache(&dir).expect("the device is still there");
    assert_eq!(
        second,
        (0, 1),
        "a warm cache loads the blob and never compiles"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// An entry that is not a whole blob for this exact region is a miss, never a wrong blob: a truncated file, a
/// foreign header, and an entry whose stored key is another region's are all recompiled, and the recompile
/// replaces the entry so the next device hits.
///
/// Mutation: skip the stored-key comparison in `decode`; the foreign-key entry is loaded as this region's
/// blob and the row sees a hit where a compile is owed.
#[test]
fn a_cache_entry_that_is_not_this_regions_blob_is_recompiled_and_replaced() {
    let dir = vpu_common::fresh_cache_dir("corrupt");
    if run_scale_shift_with_cache(&dir).is_none() {
        return;
    }
    let blob = only_blob(&dir);
    let valid = std::fs::read(&blob).unwrap();
    const MAGIC_LEN: usize = "poot-vpu-blob-v2\n".len();
    let key_len = u64::from_le_bytes(valid[MAGIC_LEN..MAGIC_LEN + 8].try_into().unwrap()) as usize;
    let key_at = MAGIC_LEN + 8;

    let mut foreign_key = valid.clone();
    foreign_key[key_at + key_len - 2] ^= 1; // another region's key text
    let damages: [(&str, Vec<u8>); 3] = [
        ("truncated", valid[..40].to_vec()),
        (
            "foreign header",
            [b"not a poot cache file".as_slice(), &valid[MAGIC_LEN..]].concat(),
        ),
        ("foreign key", foreign_key),
    ];
    for (what, bytes) in damages {
        std::fs::write(&blob, bytes).unwrap();
        let counts = run_scale_shift_with_cache(&dir).unwrap();
        assert_eq!(
            counts,
            (1, 0),
            "{what}: the entry is recompiled, not loaded"
        );
        assert_eq!(
            run_scale_shift_with_cache(&dir).unwrap(),
            (0, 1),
            "{what}: the recompile replaced the entry"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A blob the driver refuses to load (the entry is whole and keyed right, but its bytes are not a blob this
/// driver reads) is a miss: the region is recompiled and the bad entry replaced, with a warning, not an error.
///
/// Mutation: propagate the `load_native_graph` error in `VpuDevice::graph_of` instead of recompiling; the row
/// sees the load fail.
#[test]
fn a_cached_blob_the_driver_rejects_is_recompiled_and_replaced() {
    let dir = vpu_common::fresh_cache_dir("rejected");
    if run_scale_shift_with_cache(&dir).is_none() {
        return;
    }
    let blob = only_blob(&dir);
    let valid = std::fs::read(&blob).unwrap();
    const MAGIC_LEN: usize = "poot-vpu-blob-v2\n".len();
    let key_len = u64::from_le_bytes(valid[MAGIC_LEN..MAGIC_LEN + 8].try_into().unwrap()) as usize;
    let header = MAGIC_LEN + 8 + key_len;
    let mut garbage = valid[..header].to_vec();
    garbage.extend_from_slice(&[0xA5; 4096]);
    std::fs::write(&blob, garbage).unwrap();
    assert_eq!(run_scale_shift_with_cache(&dir).unwrap(), (1, 0));
    assert_eq!(run_scale_shift_with_cache(&dir).unwrap(), (0, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A step graph of `width` token rows: the position slot (declared below a 256-position cache, as the model
/// tracers declare it) cast to F16 and added to an F16 activation. The position slot is what makes it a model step
/// with a width; the activation is its data.
fn step_of_width(width: usize) -> Fixture {
    let b = Builder::for_tests();
    let pos = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![1, width], DType::I32),
            poot_graph_ir::IndexRange::below(256).unwrap(),
        )
        .unwrap();
    let x = b
        .slot_named(Slot::Activation, "x", f16(&[1, width]))
        .unwrap();
    let positions = b.cast(pos, DType::F16).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, positions, x).unwrap();
    let graph = b.finish(out).unwrap();
    let mut step = x_step("x", &[1, width], |i| (i % 3) as f32);
    step.push(poot_eval::test_support::StepFixture {
        key: poot_graph_ir::SlotKey::new(Slot::Pos, None),
        tensor: poot_tensor::HostTensor::i32(
            vec![1, width],
            (0..width as i32).map(|p| p + 5).collect(),
        ),
    });
    Fixture {
        name: "step_of_width",
        graph,
        store: store(&[]),
        steps: vec![step],
    }
}

/// POOT-1278 SC-003: the widths the operator configured are the only widths the device prepares. A device opened
/// for a step width of 128 plans a 128-token step, compiles it once and runs it; a step of 64 is a typed
/// `StepWidth` refusal naming the width and the configured set, raised by the planner, so the vendor compiler
/// never ran for it (the compile counter stays at the one compile of the accepted width, and a refused step alone
/// leaves it at zero).
///
/// Mutation: in `compile_in_homes` (poot-graph-plan) accept any width; the 64-token step plans, the vendor
/// compiler runs for it and the row sees a compile where it expects a refusal.
#[test]
fn a_step_of_a_width_the_operator_did_not_configure_is_refused_before_any_vendor_compile() {
    use poot_executor::Executor;

    use poot_graph_plan::staged::StagedCompileError;
    use poot_graph_plan::{CompileError, CompileLimits, PlanError};
    let configured = poot_target::StepWidths::new([128]).unwrap();
    let Some(mut npu) = vpu_common::npu_with(poot_npu::VpuConfig {
        step_widths: configured,
        ..poot_npu::VpuConfig::default()
    }) else {
        return;
    };
    let target = npu.engine.device().target();
    // The refused width first: no compile happened and none can have.
    let refused = step_of_width(64);
    let error = poot_graph_plan::test_support::compile_single(
        &refused.graph,
        target,
        &npu.engine.compile_options(CompileLimits::STANDARD),
    );
    match &error {
        Err(StagedCompileError::Compile(CompileError::Plan(plan))) => assert!(
            matches!(
                &**plan,
                PlanError::StepWidth { width: 64, configured: got } if *got == configured
            ),
            "{plan:?}"
        ),
        Err(other) => panic!("expected the step-width refusal, got {other:?}"),
        Ok(_) => panic!("a 64-token step planned on a device configured for {configured:?}"),
    }
    assert_eq!(
        npu.engine.device().compiles(),
        0,
        "no vendor compile for the refused width"
    );
    // The configured width plans, compiles once and runs.
    let accepted = step_of_width(128);
    poot_executor_parity::run_outputs(&mut npu.engine, target, &accepted)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        npu.engine.device().compiles(),
        1,
        "the 128-token step is one vendor compile"
    );
}

/// POOT-1281: the NPU states what it could still allocate, so admission over several devices can hold a load to
/// it. The figure is no more than the driver's headroom, which moves with what this context holds, and no more
/// than what the host can still give.
///
/// Mutation: delete `VpuDevice::free_memory_bytes`; the device states none and the row goes red. Mutation: drop
/// the context's allocated bytes from `vpu_memory::free_bytes`; the figure passes the driver's headroom (red only
/// where the driver's headroom binds; the model-free rows of `vpu_memory` hold both terms everywhere).
#[test]
fn the_npu_states_free_memory_that_follows_what_the_context_holds() {
    use poot_runtime_common::BufferRole;
    use poot_runtime_common::host_memory::available_bytes;
    use poot_target::BufferStorage;

    const ELEMS: usize = 64 << 20;
    const BYTES: u64 = 4 * ELEMS as u64;
    // `MemAvailable` moves with every process on the machine, so the host's term is compared with this slack.
    const SLACK: u64 = 1 << 30;

    let Some((_lock, mut device)) = vpu_common::device(poot_npu::VpuConfig::default()) else {
        return;
    };
    let total = device
        .target()
        .memory_budget_bytes()
        .expect("the driver states a total");
    let figures = |device: &poot_npu::VpuDevice| {
        let free = device
            .free_memory_bytes()
            .expect("both figures are known on this machine");
        let allocated = device
            .driver_allocated_bytes()
            .expect("the driver answers the query");
        let host = available_bytes().expect("the host states what is available");
        assert!(
            free <= total - allocated,
            "free {free} passes the driver's headroom {total} - {allocated}"
        );
        assert!(
            free <= host + SLACK,
            "free {free} passes what the host can still give, {host}"
        );
        (free, allocated, host)
    };
    let before = figures(&device);
    let buffer = device
        .allocate(BufferRole::State, BufferStorage::f32(), ELEMS)
        .expect("a 256 MiB allocation");
    let during = figures(&device);
    drop(buffer);
    let after = figures(&device);
    eprintln!(
        "NPU free memory (free, allocated, host available): before {before:?}, holding {BYTES} {during:?}, \
         after {after:?}; driver total {total}"
    );
    assert!(
        during.1 >= before.1 + BYTES,
        "the allocation does not show in the driver's allocated bytes: {before:?}, {during:?}"
    );
    assert_eq!(
        after.1, before.1,
        "the allocated bytes return when it drops"
    );
}
