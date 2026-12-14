//! POOT-1753 SC-002: device parity for the fast single-block `FusedRow` schedule (wider workgroup,
//! subgroup shuffle reduce, direct stride, aligned Vec4 loads with tails, and register-cached
//! input leaves) across `n_cols in {64, 128, 255, 2048, 5120, 8192}`, non-multiple-of-4 tails,
//! and strided views against `poot-eval` within Tier-2 tolerance.

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::Executor;
use poot_graph_ir::{Builder, ElementwiseBinOp, RedOp, Scalar, Slot, TensorType};
use poot_graph_plan::Target;
use poot_tensor::HostTensor;

use crate::{Fixture, ParityError, StepFixture, fill, run_parity, store_for};

const EPS: f32 = 1e-6;

fn rmsnorm_contiguous_fixture(name: &'static str, shape: Vec<usize>, seed: u64) -> Fixture {
    let n_cols = *shape.last().expect("non-empty shape");
    let numel: usize = shape.iter().product();
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(shape.clone()))
        .unwrap();
    let w = b.constant("w", TensorType::f32(vec![n_cols])).unwrap();
    let out = poot_graph_ir::ops::rmsnorm(&b, x, w, EPS).unwrap();
    let graph = b.finish(out).unwrap();
    let key = graph.meta(x.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(shape.clone(), fill(numel, seed + step)),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

fn rmsnorm_sliced_fixture(
    name: &'static str,
    rows: usize,
    backing_cols: usize,
    start: usize,
    end: usize,
    seed: u64,
) -> Fixture {
    let n_cols = end - start;
    let backing_shape = vec![rows, backing_cols];
    let numel = rows * backing_cols;
    let b = Builder::for_tests();
    let x = b
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::f32(backing_shape.clone()),
        )
        .unwrap();
    let sliced = b.slice(x, 1, start, end).unwrap();
    let w = b.constant("w", TensorType::f32(vec![n_cols])).unwrap();
    let out = poot_graph_ir::ops::rmsnorm(&b, sliced, w, EPS).unwrap();
    let graph = b.finish(out).unwrap();
    let key = graph.meta(x.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(backing_shape.clone(), fill(numel, seed + step)),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

fn rmsnorm_transposed_fixture(
    name: &'static str,
    src_shape: Vec<usize>,
    perm: Vec<usize>,
    seed: u64,
) -> Fixture {
    let n_cols = src_shape[*perm.last().expect("non-empty perm")];
    let numel: usize = src_shape.iter().product();
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(src_shape.clone()))
        .unwrap();
    let transposed = b.transpose(x, perm).unwrap();
    let w = b.constant("w", TensorType::f32(vec![n_cols])).unwrap();
    let out = poot_graph_ir::ops::rmsnorm(&b, transposed, w, EPS).unwrap();
    let graph = b.finish(out).unwrap();
    let key = graph.meta(x.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(src_shape.clone(), fill(numel, seed + step)),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

/// POOT-1755 SC-001 device fixture: `mean_streams` (`Mul([1,1,4,2048]) -> Reduce(Sum, axis=2,
/// keepdim=false) -> Mul(* 0.25)`), exercising pushed-Transpose views and multi-row-per-WG FusedRow.
fn mean_streams_fixture(name: &'static str, seed: u64) -> Fixture {
    let shape = vec![1, 1, 4, 2048];
    let numel: usize = shape.iter().product();
    let b = Builder::for_tests();
    let gate = b
        .slot_named(Slot::Activation, "gate", TensorType::f32(shape.clone()))
        .unwrap();
    let normed = b
        .constant("normed", TensorType::f32(shape.clone()))
        .unwrap();
    let weighted = b.binary(ElementwiseBinOp::Mul, gate, normed).unwrap();
    let sum = b.reduce(RedOp::Sum, weighted, 2, false).unwrap();
    let mean = b
        .binary_scalar(ElementwiseBinOp::Mul, sum, Scalar::F32(0.25))
        .unwrap();
    let graph = b.finish(mean).unwrap();
    let key = graph.meta(gate.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(shape.clone(), fill(numel, seed + step)),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

/// POOT-1755 SC-002 device fixture: `router::by_slot` over `[1, 8, 256]`, exercising
/// `keepdim=false` canonicalization into 1 parallel `FusedRow` with zero materialized intermediate.
fn router_by_slot_fixture(name: &'static str, seed: u64) -> Fixture {
    let (top_k, experts) = (8usize, 256usize);
    let b = Builder::for_tests();
    let rank = b
        .slot_named(Slot::Activation, "rank", TensorType::f32(vec![1, experts]))
        .unwrap();
    let gate = b
        .constant("gate", TensorType::f32(vec![1, experts]))
        .unwrap();
    let slots = b.slice(b.iota(experts).unwrap(), 0, 0, top_k).unwrap();
    let rank_b = b
        .broadcast(
            b.reshape(rank, vec![1, 1, experts]).unwrap(),
            vec![1, top_k, experts],
        )
        .unwrap();
    let slots_b = b
        .broadcast(
            b.reshape(slots, vec![1, top_k, 1]).unwrap(),
            vec![1, top_k, experts],
        )
        .unwrap();
    let at_least = b.binary(ElementwiseBinOp::Ge, rank_b, slots_b).unwrap();
    let at_most = b.binary(ElementwiseBinOp::Ge, slots_b, rank_b).unwrap();
    let is_slot = b.binary(ElementwiseBinOp::Mul, at_least, at_most).unwrap();
    let gate_b = b
        .broadcast(
            b.reshape(gate, vec![1, 1, experts]).unwrap(),
            vec![1, top_k, experts],
        )
        .unwrap();
    let out = b
        .reduce(
            RedOp::Sum,
            b.binary(ElementwiseBinOp::Mul, is_slot, gate_b).unwrap(),
            2,
            false,
        )
        .unwrap();
    let graph = b.finish(out).unwrap();
    let key = graph.meta(rank.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            let offset = (step as usize) * 17 + (seed as usize);
            let perm: Vec<f32> = (0..experts)
                .map(|i| ((i * 37 + offset) % experts) as f32)
                .collect();
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(vec![1, experts], perm),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

/// POOT-1755 SC-003 device fixture: MoE combine (`[tokens, 8, width]` axis 1), both fused with a
/// gate-weight multiply (multi-row `FusedRow`) and standalone (strided `ReduceLast`).
fn moe_combine_fixture(
    name: &'static str,
    tokens: usize,
    width: usize,
    with_gate_mul: bool,
    seed: u64,
) -> Fixture {
    let shape = vec![tokens, 8, width];
    let numel: usize = shape.iter().product();
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(shape.clone()))
        .unwrap();
    let feed = if with_gate_mul {
        let gw = b
            .constant("gate_w", TensorType::f32(vec![tokens, 8, 1]))
            .unwrap();
        b.binary(ElementwiseBinOp::Mul, x, gw).unwrap()
    } else {
        x
    };
    let combined = b.reduce(RedOp::Sum, feed, 1, false).unwrap();
    let graph = b.finish(combined).unwrap();
    let key = graph.meta(x.id()).slot_key().unwrap().clone();
    let steps = (0..2u64)
        .map(|step| {
            vec![StepFixture {
                key: key.clone(),
                tensor: HostTensor::f32(shape.clone(), fill(numel, seed + step)),
            }]
        })
        .collect();
    let store = store_for(&graph);
    Fixture {
        name,
        graph,
        store,
        steps,
    }
}

/// SC-002 RMSNorm fixtures (POOT-1753) plus POOT-1755 strided/non-keepdim/multi-row fixtures
/// (`mean_streams`, `router::by_slot`, and MoE combine).
pub fn rmsnorm_fixtures() -> Vec<Fixture> {
    vec![
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_64", vec![1, 1, 64], 0x1753_0001),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_128", vec![1, 1, 128], 0x1753_0002),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_255", vec![1, 1, 255], 0x1753_0003),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_2048", vec![1, 1, 2048], 0x1753_0004),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_5120", vec![1, 1, 5120], 0x1753_0005),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_8192", vec![1, 1, 8192], 0x1753_0006),
        rmsnorm_contiguous_fixture("fused_row_rmsnorm_3x255", vec![3, 255], 0x1753_0007),
        rmsnorm_sliced_fixture(
            "fused_row_rmsnorm_slice_aligned",
            2,
            260,
            4,
            259,
            0x1753_0008,
        ),
        rmsnorm_sliced_fixture(
            "fused_row_rmsnorm_slice_unaligned",
            2,
            260,
            1,
            256,
            0x1753_0009,
        ),
        rmsnorm_transposed_fixture(
            "fused_row_rmsnorm_transpose_outer",
            vec![3, 2, 64],
            vec![1, 0, 2],
            0x1753_000A,
        ),
        rmsnorm_transposed_fixture(
            "fused_row_rmsnorm_transpose_cols",
            vec![64, 2],
            vec![1, 0],
            0x1753_000B,
        ),
        mean_streams_fixture("poot_1755_mean_streams_4x2048", 0x1755_0001),
        router_by_slot_fixture("poot_1755_router_by_slot_8x256", 0x1755_0002),
        moe_combine_fixture(
            "poot_1755_moe_combine_fused_1x8x2048",
            1,
            2048,
            true,
            0x1755_0003,
        ),
        moe_combine_fixture(
            "poot_1755_moe_combine_strided_1x8x2048",
            1,
            2048,
            false,
            0x1755_0004,
        ),
        moe_combine_fixture(
            "poot_1755_moe_combine_strided_3x8x256",
            3,
            256,
            false,
            0x1755_0005,
        ),
    ]
}

/// Run every SC-002 `FusedRow` RMSNorm fixture on `exec` against `poot-eval` within Tier-2
/// tolerance.
pub fn run_fused_row_parity(exec: &mut dyn Executor, target: Target) -> Result<(), ParityError> {
    for fixture in rmsnorm_fixtures() {
        let mut oracle = oracle_for(&fixture.graph, &fixture.store);
        run_parity(exec, target, &fixture, &mut oracle)?;
    }
    Ok(())
}
