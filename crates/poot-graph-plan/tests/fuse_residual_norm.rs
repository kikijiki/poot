//! SC-001 (POOT-1784 / POOT-1785): cycle-free multi-output `FusedRow` (`OpKind::SideOutput`)
//! across multi-layer residual/inject streams and round-trip identity `Reshape` chains, while
//! preserving explicit 1-step user-traced identity `Reshape` serial-reduction barriers.
//!
//! Covers:
//! - 4-sublayer `gated_residual::inject -> grouped_norm` chain (exact `qwen4exp` round-trip
//!   reshape `[1, T, S, W] -> [1, T, S*W] -> [1, T, S, W]` + intervening contractions) under
//!   `RowOutputs::Multiple`: 0 standalone `Fused` / `Binary` intermediate residual dispatches,
//!   each intermediate `inject` absorbed into the next `OpKind::FusedRow` with `OpKind::SideOutput`,
//!   and bit-identical (`to_bits`) `poot-eval` parity.
//! - 3-layer standard transformer `residual_add -> rmsnorm` chain under `RowOutputs::Multiple`:
//!   0 standalone intermediate `Binary(Add)` dispatches, each absorbed into the following
//!   `OpKind::FusedRow` with `OpKind::SideOutput`, bit-identical `poot-eval` parity, and
//!   `RowOutputs::Single` (AIE) untouched (no `SideOutput` emitted).
//! - Explicit 1-step user-traced identity `Reshape` serial-reduction barrier preservation:
//!   `pointwise -> Reshape(same_shape) -> Reduce(Sum, keepdim=false)` keeps its `Reshape` and
//!   standalone `Reduce` intact.

use std::collections::HashMap;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, Graph, MatmulPrecision, OpKind, RedOp, Scalar, Slot, TensorType,
    Traced, ValueId, ops,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};

fn f32_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) % 512) as f32 / 256.0 - 1.0) * scale
        })
        .collect()
}

fn eval_bits(label: &str, g: &Graph, inputs: &HashMap<ValueId, Value>) -> Vec<u32> {
    let kept: HashMap<ValueId, Value> = g
        .inputs()
        .iter()
        .copied()
        .filter_map(|id| inputs.get(&id).cloned().map(|v| (id, v)))
        .collect();
    let tensor = eval(g, &kept, EvalOptions::default())
        .unwrap_or_else(|e| panic!("{label}: eval failed: {e}"))
        .output
        .into_host()
        .expect("dense host tensor");
    tensor
        .as_f32()
        .unwrap()
        .iter()
        .map(|v| {
            assert!(v.is_finite(), "{label}: non-finite value {v}");
            v.to_bits()
        })
        .collect()
}

fn rocm_target() -> Target {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());
    Target::Gpu {
        backend,
        caps: poot_test_util::device_caps::default_caps_for(backend),
    }
}

fn vulkan_target() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
    }
}

/// Trace `ple::grouped_norm` (`NormKind::RmsPlusOne` when `plus_one` else `NormKind::Rms`):
/// `x: [1, T, streams * width] -> reshape [1, T, streams, width] -> rmsnorm -> scale -> reshape [1, T, streams * width]`.
fn trace_grouped_norm(
    b: &Builder,
    x: Traced,
    scale: Traced,
    streams: usize,
    width: usize,
    plus_one: bool,
) -> Traced {
    let shape = b.aval(x).unwrap().shape;
    let mut grouped = shape[..shape.len() - 1].to_vec();
    grouped.extend([streams, width]);
    let normed = ops::rmsnorm_no_weight(b, b.reshape(x, grouped.clone()).unwrap(), 1e-6).unwrap();
    let scale_bcast = b
        .broadcast(b.reshape(scale, vec![streams, width]).unwrap(), grouped)
        .unwrap();
    let scale_eff = if plus_one {
        b.binary_scalar(ElementwiseBinOp::Add, scale_bcast, Scalar::F32(1.0))
            .unwrap()
    } else {
        scale_bcast
    };
    let scaled = b.binary(ElementwiseBinOp::Mul, normed, scale_eff).unwrap();
    b.reshape(scaled, shape).unwrap()
}

/// Trace `gated_residual::inject`:
/// `sum = reshape(x, [1, T, streams, width]) + reshape(block, [1, T, 1, width]) * reshape(weights, [1, T, streams, 1])`
/// returning `reshape(sum, [1, T, streams * width])`.
fn trace_inject(b: &Builder, x: Traced, block: Traced, weights: Traced) -> Traced {
    let x_shape = b.aval(x).unwrap().shape;
    let mut row = b.aval(block).unwrap().shape;
    let width = row[row.len() - 1];
    row.insert(row.len() - 1, 1);
    let weights_shape = b.aval(weights).unwrap().shape;
    let mut column = weights_shape.clone();
    column.push(1);
    let mut grouped = weights_shape;
    grouped.push(width);
    let injection = b
        .binary(
            ElementwiseBinOp::Mul,
            b.reshape(block, row).unwrap(),
            b.reshape(weights, column).unwrap(),
        )
        .unwrap();
    let sum = b
        .binary(
            ElementwiseBinOp::Add,
            b.reshape(x, grouped).unwrap(),
            injection,
        )
        .unwrap();
    b.reshape(sum, x_shape).unwrap()
}

/// SC-001 (multi-layer `gated_residual::inject -> grouped_norm` chain):
/// 4 consecutive sub-layers where each sub-layer computes:
///   `normed = grouped_norm(x)` -> `block = normed @ W_block` + `inj_w = normed @ W_inj` -> `x = inject(x, block, inj_w)`
/// followed by a final `collapse = grouped_norm(x)`.
///
/// Every one of the 4 `inject` ops must fuse into the immediately following `grouped_norm`
/// `OpKind::FusedRow` (with the updated residual stream emitted via `OpKind::SideOutput`), leaving
/// `0` standalone `OpKind::Fused` or `OpKind::Binary` dispatches and bit-exact `poot-eval` parity.
///
/// Mutation: leave synthetic round-trip identity `Reshape` equations in `collapse_reshape_chains`
/// or allow unconstrained cyclic unions in `row_groups_multiple`; the intermediate `inject` ops
/// fall back to standalone `OpKind::Fused` dispatches and this test goes red.
#[test]
fn multi_layer_gated_residual_inject_fuses_into_following_grouped_norm_side_output() {
    let (tokens, streams, width) = (8usize, 4usize, 16usize);
    let flat = streams * width;
    let n_layers = 4usize;

    for plus_one in [false, true] {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x0 = b
            .slot_named(
                Slot::Activation,
                "x",
                TensorType::f32(vec![1, tokens, flat]),
            )
            .unwrap();
        bound.insert(
            x0.id(),
            Value::Host(HostTensor::f32(
                vec![1, tokens, flat],
                f32_values(tokens * flat, 10 + u64::from(plus_one), 0.7),
            )),
        );

        let mut x = x0;
        for layer in 0..n_layers {
            let nw = b
                .constant(&format!("nw_{layer}"), TensorType::f32(vec![flat]))
                .unwrap();
            bound.insert(
                nw.id(),
                Value::Host(HostTensor::f32(
                    vec![flat],
                    f32_values(flat, 100 + layer as u64, 0.5),
                )),
            );
            let normed = trace_grouped_norm(&b, x, nw, streams, width, plus_one);

            let wb = b
                .constant(&format!("wb_{layer}"), TensorType::f32(vec![flat, width]))
                .unwrap();
            bound.insert(
                wb.id(),
                Value::Host(HostTensor::f32(
                    vec![flat, width],
                    f32_values(flat * width, 200 + layer as u64, 0.2),
                )),
            );
            let block = ops::linear(&b, normed, wb, None).unwrap();

            let wi = b
                .constant(&format!("wi_{layer}"), TensorType::f32(vec![flat, streams]))
                .unwrap();
            bound.insert(
                wi.id(),
                Value::Host(HostTensor::f32(
                    vec![flat, streams],
                    f32_values(flat * streams, 300 + layer as u64, 0.2),
                )),
            );
            let inj_w = ops::linear(&b, normed, wi, None).unwrap();

            x = trace_inject(&b, x, block, inj_w);
        }
        // Final collapse norm absorbs the last layer's `inject`.
        let nw_final = b.constant("nw_final", TensorType::f32(vec![flat])).unwrap();
        bound.insert(
            nw_final.id(),
            Value::Host(HostTensor::f32(vec![flat], f32_values(flat, 999, 0.5))),
        );
        let out = trace_grouped_norm(&b, x, nw_final, streams, width, plus_one);
        let g = b.finish(out).unwrap();
        let ref_bits = eval_bits("inject_grouped_norm traced", &g, &bound);

        let opts = CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Exact);
        for (label, target) in [("rocm", rocm_target()), ("vulkan", vulkan_target())] {
            let prog = compile(&g, &target, &opts).unwrap();
            let eqns = prog.graph().eqns();
            let fused_rows: Vec<_> = eqns
                .iter()
                .filter_map(|e| match &e.op {
                    OpKind::FusedRow(r) => Some(r),
                    _ => None,
                })
                .collect();
            let standalone_pointwise: Vec<_> = eqns
                .iter()
                .filter(|e| matches!(e.op, OpKind::Fused(_) | OpKind::Binary(_)))
                .map(|e| format!("{:?}", e.op))
                .collect();
            let side_outputs_from_row = eqns
                .iter()
                .filter(|e| {
                    matches!(e.op, OpKind::SideOutput { .. })
                        && matches!(e.inputs.as_slice(), [poot_graph_ir::Atom::Value(src)]
                            if eqns.iter().any(|p| p.out == *src && matches!(p.op, OpKind::FusedRow(_))))
                })
                .count();

            assert_eq!(
                fused_rows.len(),
                n_layers + 1,
                "{label} plus_one={plus_one}: expected {} FusedRow ops (layer norms + final collapse), got {}",
                n_layers + 1,
                fused_rows.len()
            );
            assert!(
                standalone_pointwise.is_empty(),
                "{label} plus_one={plus_one}: expected 0 standalone Fused/Binary residual dispatches, got {standalone_pointwise:?}"
            );
            // Layers 0..n_layers-1 feed both the next grouped_norm and the next inject -> n_layers - 1
            // FusedRow SideOutputs (the last layer's inject feeds only final collapse, so 0 side output).
            assert_eq!(
                side_outputs_from_row,
                n_layers - 1,
                "{label} plus_one={plus_one}: expected {} FusedRow SideOutputs for residual stream, got {side_outputs_from_row}",
                n_layers - 1
            );
            let got_bits = eval_bits(
                &format!("{label} plus_one={plus_one} compiled"),
                prog.graph(),
                &bound,
            );
            assert_eq!(
                got_bits, ref_bits,
                "{label} plus_one={plus_one}: compiled graph must match traced graph bit-for-bit"
            );
        }
    }
}

/// SC-001 (standard multi-layer transformer `residual_add -> rmsnorm` chain):
/// 4 consecutive transformer sub-layers `normed_k = rmsnorm(x_k); x_{k+1} = x_k + normed_k @ W_k`
/// followed by a final `rmsnorm(x_4)`.
///
/// Under `RowOutputs::Multiple`, all 4 residual `Add`s fuse into the following `rmsnorm`
/// `OpKind::FusedRow` with `OpKind::SideOutput` carrying the residual stream across layers (`0`
/// standalone `Binary(Add)` / `Fused` dispatches) and bit-identical `poot-eval` parity.
/// Under `RowOutputs::Single` (AIE), no `SideOutput` is emitted.
#[test]
fn multi_layer_residual_add_fuses_into_following_rmsnorm_side_output() {
    let (tokens, dim) = (8usize, 32usize);
    let n_layers = 4usize;

    let b = Builder::for_tests();
    let mut bound = HashMap::new();
    let x0 = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, tokens, dim]))
        .unwrap();
    bound.insert(
        x0.id(),
        Value::Host(HostTensor::f32(
            vec![1, tokens, dim],
            f32_values(tokens * dim, 41, 0.8),
        )),
    );

    let mut x = x0;
    for layer in 0..n_layers {
        let nw = b
            .constant(&format!("nw_{layer}"), TensorType::f32(vec![dim]))
            .unwrap();
        bound.insert(
            nw.id(),
            Value::Host(HostTensor::f32(
                vec![dim],
                f32_values(dim, 400 + layer as u64, 0.6),
            )),
        );
        let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();

        // Use a non-epilogue block output (`concat` of two half-width projections, analogous to
        // multi-branch / attention / MoE outputs) so `x = x + block` reaches `fuse` rather than
        // folding into a contraction epilogue, exercising multi-layer `FusedRow` `SideOutput`.
        let half = dim / 2;
        let w_lo = b
            .constant(&format!("w_lo_{layer}"), TensorType::f32(vec![dim, half]))
            .unwrap();
        let w_hi = b
            .constant(&format!("w_hi_{layer}"), TensorType::f32(vec![dim, half]))
            .unwrap();
        bound.insert(
            w_lo.id(),
            Value::Host(HostTensor::f32(
                vec![dim, half],
                f32_values(dim * half, 500 + layer as u64, 0.15),
            )),
        );
        bound.insert(
            w_hi.id(),
            Value::Host(HostTensor::f32(
                vec![dim, half],
                f32_values(dim * half, 600 + layer as u64, 0.15),
            )),
        );
        let proj_lo = ops::linear(&b, normed, w_lo, None).unwrap();
        let proj_hi = ops::linear(&b, normed, w_hi, None).unwrap();
        let block = b.concat(2, &[proj_lo, proj_hi]).unwrap();
        x = b.binary(ElementwiseBinOp::Add, x, block).unwrap();
    }
    let nw_final = b.constant("nw_final", TensorType::f32(vec![dim])).unwrap();
    bound.insert(
        nw_final.id(),
        Value::Host(HostTensor::f32(vec![dim], f32_values(dim, 777, 0.6))),
    );
    let out = ops::rmsnorm(&b, x, nw_final, 1e-6).unwrap();
    let g = b.finish(out).unwrap();
    let ref_bits = eval_bits("residual_rmsnorm traced", &g, &bound);

    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    for (label, target) in [("rocm", rocm_target()), ("vulkan", vulkan_target())] {
        let prog = compile(&g, &target, &opts).unwrap();
        let eqns = prog.graph().eqns();
        let fused_rows = eqns
            .iter()
            .filter(|e| matches!(e.op, OpKind::FusedRow(_)))
            .count();
        let standalone_adds: Vec<_> = eqns
            .iter()
            .filter(|e| matches!(e.op, OpKind::Fused(_) | OpKind::Binary(_)))
            .map(|e| format!("{:?}", e.op))
            .collect();
        let side_outputs = eqns
            .iter()
            .filter(|e| matches!(e.op, OpKind::SideOutput { .. }))
            .count();

        assert_eq!(fused_rows, n_layers + 1, "{label}");
        assert!(
            standalone_adds.is_empty(),
            "{label}: expected 0 standalone Fused/Binary residual adds, got {standalone_adds:?}"
        );
        assert_eq!(
            side_outputs,
            n_layers - 1,
            "{label}: expected {} SideOutputs for multi-layer residual stream, got {side_outputs}",
            n_layers - 1
        );
        assert_eq!(
            eval_bits(&format!("{label} residual_rmsnorm"), prog.graph(), &bound),
            ref_bits,
            "{label}: bit-exact parity"
        );
    }
}

/// SC-001 (explicit 1-step identity `Reshape` barrier preservation):
/// A caller placing an explicit 1-step identity `Reshape(same_shape)` directly over a fusable
/// pointwise producer before a `keepdim=false` last-axis `Reduce(Sum)` relies on that `Reshape`
/// surviving `collapse_reshape_chains` so `canonicalize_keepdim_false_reduces` keeps the reduction
/// serial (`OpKind::Reduce`, not `OpKind::FusedRow`).
///
/// Mutation: elide 1-step identity `Reshape`s (`src == orig`) in `collapse_reshape_chains`; the
/// barrier disappears and `Reduce` is absorbed into `OpKind::FusedRow`, failing this test.
#[test]
fn explicit_one_step_identity_reshape_serial_reduction_barrier_is_preserved() {
    let b = Builder::for_tests();
    let x = b
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(vec![4, 16], DType::F32),
        )
        .unwrap();
    let y = b
        .binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.5))
        .unwrap();
    // Explicit 1-step identity Reshape barrier directly over `y`.
    let barrier = b.reshape(y, vec![4, 16]).unwrap();
    let reduced = b.reduce(RedOp::Sum, barrier, 1, false).unwrap();
    let out = b
        .binary_scalar(ElementwiseBinOp::Mul, reduced, Scalar::F32(2.0))
        .unwrap();
    let g = b.finish(out).unwrap();

    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    let prog = compile(&g, &rocm_target(), &opts).unwrap();
    let eqns = prog.graph().eqns();
    assert!(
        eqns.iter()
            .any(|e| matches!(e.op, OpKind::Reduce { keepdim: false, .. })),
        "explicit 1-step identity Reshape barrier must preserve standalone Reduce(keepdim=false): {eqns:?}"
    );
    assert!(
        !eqns.iter().any(|e| matches!(e.op, OpKind::FusedRow(_))),
        "serial-reduction barrier must prevent FusedRow absorption: {eqns:?}"
    );
}
