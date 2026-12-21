//! General graph-pass glue fusion tests:
//! 1. Pointwise-to-last-axis-reduce reshape barrier (`shape_align.rs` push).
//! 2. Multi-use direct operand priority in `pull_pointwise_across_equal_numel_views`.
//! 3. Small-factor broadcast `FusedRegion` producer inlining (`fuse.rs`) and `ratio > 8` refusal.
//! 4. External shape-`L` trailing scalar pointwise after `keepdim=false` last-axis `Reduce`
//!    (`fuse.rs` + `RowOp::ScalarLeaf` in `planner/elementwise.rs`).
//! 5. Index-cast folding across single-use equal-numel `Reshape` (`widen.rs`) and 1-input
//!    `OpKind::Concat` elimination (`slice_concat.rs`).

use std::collections::HashMap;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, MatmulPrecision, OpKind, RedOp,
    Scalar, Slot, TensorType, ValueId,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Dispatch, Plan, Program, Target, compile};
use poot_kernel_ir::interp::{Buffer, run};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::{default_caps_for, wgpu_rdna3_igpu};

fn gpu_targets() -> [(&'static str, Target); 3] {
    [
        (
            "vulkan",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: wgpu_rdna3_igpu(),
            },
        ),
        (
            "rocm",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            },
        ),
        (
            "nvptx",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: default_caps_for(Backend::Nvptx),
            },
        ),
    ]
}

fn compile_exact(g: &Graph, target: &Target) -> Program {
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(g, target, &opts).expect("compile succeeds")
}

fn dispatch_count(program: &Program) -> usize {
    program
        .planned()
        .filter_map(|(_, plan)| match plan {
            Plan::Dispatches(list) => Some(list.len()),
            _ => None,
        })
        .sum()
}

fn eval_f32(g: &Graph, inputs: &HashMap<ValueId, Value>) -> Vec<f32> {
    eval(g, inputs, EvalOptions::default())
        .expect("eval succeeds")
        .output
        .into_host()
        .expect("host tensor")
        .as_f32()
        .expect("f32 output")
        .to_vec()
}

fn f32_bits(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

fn sample_f32(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 251) as f32;
            (x - 125.0) * 0.03125
        })
        .collect()
}

fn f32_val(shape: Vec<usize>, data: Vec<f32>) -> Value {
    Value::from(HostTensor::f32(shape, data))
}

fn i32_val(shape: Vec<usize>, data: Vec<i32>) -> Value {
    Value::from(HostTensor::i32(shape, data))
}

fn single_dispatch(program: &Program) -> (&poot_graph_ir::Eqn, &Dispatch) {
    let mut found = program.planned().filter_map(|(eqn, plan)| {
        let dispatch = plan.single()?;
        Some((eqn, dispatch))
    });
    let first = found.next().expect("expected one dispatch");
    assert!(
        found.next().is_none(),
        "expected exactly one dispatch, got more"
    );
    first
}

fn interp_single_f32_dispatch(
    program: &Program,
    eqn: &poot_graph_ir::Eqn,
    dispatch: &Dispatch,
    root_data: &HashMap<ValueId, Vec<f32>>,
    out_len: usize,
) -> Vec<f32> {
    let g = program.graph();
    let resolve_root = |mut v: ValueId| -> ValueId {
        loop {
            if root_data.contains_key(&v) {
                return v;
            }
            let prod = g
                .eqns()
                .iter()
                .find(|e| e.out == v)
                .expect("alias/view chain has producer");
            let Atom::Value(prev) = prod.inputs[0] else {
                panic!("expected value operand on alias/view chain");
            };
            v = prev;
        }
    };
    let mut buffers: Vec<Buffer> = eqn
        .inputs
        .iter()
        .filter_map(|atom| match atom {
            Atom::Value(v) => Some(Buffer::from_f32s(&root_data[&resolve_root(*v)])),
            Atom::Lit(_) => None,
        })
        .collect();
    buffers.push(Buffer::from_f32s(&vec![f32::NAN; out_len]));
    let body = dispatch.body();
    let grid = dispatch.launch().grid;
    let wg = body.workgroup_size;
    let groups = [
        grid[0].div_ceil(wg[0]),
        grid[1].div_ceil(wg[1]),
        grid[2].div_ceil(wg[2]),
    ];
    run(body, groups, &mut buffers).expect("MIR interpreter executes cleanly");
    let out = buffers
        .last()
        .expect("output buffer")
        .to_f32s()
        .expect("f32 output buffer");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "interpreter output contains non-finite values"
    );
    out
}

fn assert_close_f32(label: &str, expected: &[f32], actual: &[f32], tol: f32) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert!(
            e.is_finite() && a.is_finite(),
            "{label}[{i}]: non-finite expected={e} actual={a}"
        );
        let diff = (e - a).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: expected={e} actual={a} diff={diff} > tol={tol}"
        );
    }
}

/// Witness pointwise-to-last-axis-reduce reshape barrier:
/// `[E, 1] -> pointwise -> Reshape([E]) -> Reduce { op: Sum, axis: 0, keepdim: false }`
/// pushes the pointwise op across the equal-numel reshape into a single `FusedRow` dispatch.
#[test]
fn pointwise_pushes_across_reshape_into_last_axis_reduce() {
    for commuted in [false, true] {
        let e = 8usize;
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![e, 1])).unwrap();
        let y = b.constant("y", TensorType::f32(vec![e, 1])).unwrap();
        let sum = if commuted {
            b.binary(ElementwiseBinOp::Add, y, x).unwrap()
        } else {
            b.binary(ElementwiseBinOp::Add, x, y).unwrap()
        };
        let scaled = b
            .binary_scalar(ElementwiseBinOp::Mul, sum, Scalar::F32(0.5))
            .unwrap();
        let flat = b.reshape(scaled, vec![e]).unwrap();
        let out = b.reduce(RedOp::Sum, flat, 0, false).unwrap();
        let (x_id, y_id) = (x.id(), y.id());
        let g = b.finish(out).unwrap();

        let x_data = sample_f32(e, 1);
        let y_data = sample_f32(e, 2);
        let eval_inputs = HashMap::from([
            (x_id, f32_val(vec![e, 1], x_data.clone())),
            (y_id, f32_val(vec![e, 1], y_data.clone())),
        ]);
        let expected = eval_f32(&g, &eval_inputs);
        let root_data = HashMap::from([(x_id, x_data), (y_id, y_data)]);

        for (name, target) in gpu_targets() {
            let prog = compile_exact(&g, &target);
            assert_eq!(
                dispatch_count(&prog),
                1,
                "{name} (commuted={commuted}): expected 1 FusedRow dispatch, got {:?}",
                prog.graph().eqns()
            );
            let (eqn, dispatch) = single_dispatch(&prog);
            assert!(
                matches!(eqn.op, OpKind::FusedRow(_)),
                "{name}: expected FusedRow, got {:?}",
                eqn.op
            );
            let actual_eval = eval_f32(prog.graph(), &eval_inputs);
            assert_eq!(
                f32_bits(&expected),
                f32_bits(&actual_eval),
                "{name}: Tier-1 bit parity mismatch"
            );
            let interp_out = interp_single_f32_dispatch(&prog, eqn, dispatch, &root_data, 1);
            assert_close_f32(name, &expected, &interp_out, 1e-5);
        }
    }
}

/// Multi-use direct operand priority:
/// `add(x [1, 1, 128], Reshape([1, 1, 128], mul_out [1, 1, 4, 32]))`
/// where `x` is produced by an anchored op and read twice (residual + rmsnorm) must not
/// veto pulling `add` across the single-use `Reshape` into `mul_out`.
#[test]
fn multi_use_direct_operand_does_not_block_pulling_into_broadcast_mul() {
    for commuted in [false, true] {
        let b = Builder::for_tests();
        let x0 = b.constant("x0", TensorType::f32(vec![1, 1, 128])).unwrap();
        let bias = b.constant("bias", TensorType::f32(vec![128])).unwrap();
        // Broadcasting add gives `x` ComputeAnchor::Anchored.
        let x = b.binary(ElementwiseBinOp::Add, x0, bias).unwrap();
        // Second consumer of `x` (like input_layernorm reading residual `x`) makes `x` multi-use
        // without forming a single-region diamond with `y`.
        let scale = b.constant("scale", TensorType::f32(vec![128])).unwrap();
        let normed = poot_graph_ir::ops::rmsnorm(&b, x, scale, 1e-6).unwrap();

        let a = b.constant("a", TensorType::f32(vec![1, 1, 4, 32])).unwrap();
        let gate = b
            .constant("gate", TensorType::f32(vec![1, 1, 1, 32]))
            .unwrap();
        // Broadcasting mul at [1, 1, 4, 32] is ComputeAnchor::Anchored.
        let mul_out = b.binary(ElementwiseBinOp::Mul, a, gate).unwrap();
        let reshaped = b.reshape(mul_out, vec![1, 1, 128]).unwrap();
        let y = if commuted {
            b.binary(ElementwiseBinOp::Add, reshaped, x).unwrap()
        } else {
            b.binary(ElementwiseBinOp::Add, x, reshaped).unwrap()
        };
        let out = b.binary(ElementwiseBinOp::Add, y, normed).unwrap();
        let ids = (x0.id(), bias.id(), scale.id(), a.id(), gate.id());
        let g = b.finish(out).unwrap();

        let eval_inputs = HashMap::from([
            (ids.0, f32_val(vec![1, 1, 128], sample_f32(128, 1))),
            (ids.1, f32_val(vec![128], sample_f32(128, 2))),
            (ids.2, f32_val(vec![128], sample_f32(128, 3))),
            (ids.3, f32_val(vec![1, 1, 4, 32], sample_f32(128, 4))),
            (ids.4, f32_val(vec![1, 1, 1, 32], sample_f32(32, 5))),
        ]);
        let expected = eval_f32(&g, &eval_inputs);

        let target = gpu_targets()[0].1;
        let prog = compile_exact(&g, &target);
        // `mul_out` ([1, 1, 4, 32]) and `y = add(x, reshaped)` must fuse into one Fused region at
        // shape [1, 1, 4, 32] instead of leaving `y` separate at [1, 1, 128].
        let fused_4x32 = prog
            .graph()
            .eqns()
            .iter()
            .filter(|e| {
                matches!(e.op, OpKind::Fused(ref r) if r.steps.len() >= 2)
                    && prog.graph().aval(e.out).shape == vec![1, 1, 4, 32]
            })
            .count();
        assert_eq!(
            fused_4x32,
            1,
            "commuted={commuted}: expected mul + residual add fused at [1, 1, 4, 32], eqns: {:?}",
            prog.graph().eqns()
        );
        let actual_eval = eval_f32(prog.graph(), &eval_inputs);
        assert_eq!(
            f32_bits(&expected),
            f32_bits(&actual_eval),
            "Tier-1 bit parity mismatch"
        );
    }
}

/// 3a. Small-factor broadcast `FusedRegion` producer inlining (`[1, 1, 1, 64] -> [1, 1, 4, 64]`,
/// ratio = 4 <= 8), both implicit broadcast and explicit `OpKind::Broadcast`.
#[test]
fn small_factor_broadcast_fused_producer_inlines_into_consumer() {
    for explicit_broadcast in [false, true] {
        let b = Builder::for_tests();
        let a = b.constant("a", TensorType::f32(vec![1, 1, 1, 64])).unwrap();
        let d = b.constant("d", TensorType::f32(vec![1, 1, 1, 64])).unwrap();
        let x = b.constant("x", TensorType::f32(vec![1, 1, 4, 64])).unwrap();
        let c = b.constant("c", TensorType::f32(vec![1, 1, 4, 64])).unwrap();

        let p0 = b.binary(ElementwiseBinOp::Add, a, d).unwrap();
        let p = b.unary(ElementwiseUnOp::Exp, p0).unwrap();
        let p_for_c = if explicit_broadcast {
            b.broadcast(p, vec![1, 1, 4, 64]).unwrap()
        } else {
            p
        };
        let c0 = b.binary(ElementwiseBinOp::Mul, x, p_for_c).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, c0, c).unwrap();
        let (a_id, d_id, x_id, c_id) = (a.id(), d.id(), x.id(), c.id());
        let g = b.finish(out).unwrap();

        let a_data = sample_f32(64, 1);
        let d_data = sample_f32(64, 2);
        let x_data = sample_f32(256, 3);
        let c_data = sample_f32(256, 4);
        let eval_inputs = HashMap::from([
            (a_id, f32_val(vec![1, 1, 1, 64], a_data.clone())),
            (d_id, f32_val(vec![1, 1, 1, 64], d_data.clone())),
            (x_id, f32_val(vec![1, 1, 4, 64], x_data.clone())),
            (c_id, f32_val(vec![1, 1, 4, 64], c_data.clone())),
        ]);
        let expected = eval_f32(&g, &eval_inputs);
        let root_data = HashMap::from([
            (a_id, a_data),
            (d_id, d_data),
            (x_id, x_data),
            (c_id, c_data),
        ]);

        for (name, target) in gpu_targets() {
            let prog = compile_exact(&g, &target);
            assert_eq!(
                dispatch_count(&prog),
                1,
                "{name} (explicit={explicit_broadcast}): expected 1 merged Fused dispatch, got {:?}",
                prog.graph().eqns()
            );
            let (eqn, dispatch) = single_dispatch(&prog);
            assert!(
                matches!(eqn.op, OpKind::Fused(ref r) if r.steps.len() == 4),
                "{name}: expected 4-step Fused region, got {:?}",
                eqn.op
            );
            let actual_eval = eval_f32(prog.graph(), &eval_inputs);
            assert_eq!(
                f32_bits(&expected),
                f32_bits(&actual_eval),
                "{name}: Tier-1 bit parity mismatch"
            );
            let interp_out = interp_single_f32_dispatch(&prog, eqn, dispatch, &root_data, 256);
            assert_close_f32(name, &expected, &interp_out, 1e-5);
        }
    }
}

/// 3b. Near-miss refusal: broadcast expansion ratio > 8 (`[1, 1, 1, 64] -> [1, 1, 16, 64]`,
/// ratio = 16) must stay two separate `OpKind::Fused` dispatches.
#[test]
fn high_ratio_broadcast_fused_producer_stays_separate() {
    let b = Builder::for_tests();
    let a = b.constant("a", TensorType::f32(vec![1, 1, 1, 64])).unwrap();
    let d = b.constant("d", TensorType::f32(vec![1, 1, 1, 64])).unwrap();
    let x = b
        .constant("x", TensorType::f32(vec![1, 1, 16, 64]))
        .unwrap();
    let c = b
        .constant("c", TensorType::f32(vec![1, 1, 16, 64]))
        .unwrap();

    let p = b
        .unary(
            ElementwiseUnOp::Exp,
            b.binary(ElementwiseBinOp::Add, a, d).unwrap(),
        )
        .unwrap();
    let out = b
        .binary(
            ElementwiseBinOp::Add,
            b.binary(ElementwiseBinOp::Mul, x, p).unwrap(),
            c,
        )
        .unwrap();
    let (a_id, d_id, x_id, c_id) = (a.id(), d.id(), x.id(), c.id());
    let g = b.finish(out).unwrap();

    let eval_inputs = HashMap::from([
        (a_id, f32_val(vec![1, 1, 1, 64], sample_f32(64, 1))),
        (d_id, f32_val(vec![1, 1, 1, 64], sample_f32(64, 2))),
        (x_id, f32_val(vec![1, 1, 16, 64], sample_f32(1024, 3))),
        (c_id, f32_val(vec![1, 1, 16, 64], sample_f32(1024, 4))),
    ]);
    let expected = eval_f32(&g, &eval_inputs);

    let prog = compile_exact(&g, &gpu_targets()[0].1);
    assert_eq!(
        dispatch_count(&prog),
        2,
        "ratio=16 > 8 must stay 2 dispatches, got {:?}",
        prog.graph().eqns()
    );
    let actual_eval = eval_f32(prog.graph(), &eval_inputs);
    assert_eq!(f32_bits(&expected), f32_bits(&actual_eval));
}

/// External shape-`L` trailing scalar pointwise after `keepdim=false` last-axis `Reduce`:
/// covers MoE combine (`[1, k, H] -> reduce axis=1 -> Reshape([1, 1, H]) -> + residual`) across
/// both multi-row (`num_rows >= 64, n_cols <= 16`) and parallel-row (`n_cols > 16`) schedules,
/// with MIR interpreter verification proving exact `num_rows` output buffer writes (zero OOB).
#[test]
fn keepdim_false_reduce_absorbs_trailing_residual_add_into_fused_row() {
    // Case A: MoE combine multi-row shape [1, 8, 64] -> reduce axis=1 -> Reshape([1, 1, 64]) + residual
    // Case B: Wide parallel-row shape [1, 4, 32] -> reduce axis=2 -> + shared_down (no reshape)
    for (label, in_shape, reduce_axis, reshape_to, ext_shape, commuted) in [
        (
            "moe_combine_multi_row",
            vec![1, 8, 64],
            1usize,
            Some(vec![1, 1, 64]),
            vec![1, 1, 64],
            false,
        ),
        (
            "moe_combine_multi_row_commuted",
            vec![1, 8, 64],
            1usize,
            Some(vec![1, 1, 64]),
            vec![1, 1, 64],
            true,
        ),
        (
            "wide_parallel_row_direct_add",
            vec![1, 4, 32],
            2usize,
            None,
            vec![1, 4],
            false,
        ),
    ] {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(in_shape.clone())).unwrap();
        let ext = b
            .constant("ext", TensorType::f32(ext_shape.clone()))
            .unwrap();
        let red = b.reduce(RedOp::Sum, x, reduce_axis, false).unwrap();
        let cur = match &reshape_to {
            Some(shape) => b.reshape(red, shape.clone()).unwrap(),
            None => red,
        };
        let out = if commuted {
            b.binary(ElementwiseBinOp::Add, ext, cur).unwrap()
        } else {
            b.binary(ElementwiseBinOp::Add, cur, ext).unwrap()
        };
        let (x_id, ext_id) = (x.id(), ext.id());
        let g = b.finish(out).unwrap();

        let x_len: usize = in_shape.iter().product();
        let ext_len: usize = ext_shape.iter().product();
        let x_data = sample_f32(x_len, 11);
        let ext_data = sample_f32(ext_len, 23);
        let eval_inputs = HashMap::from([
            (x_id, f32_val(in_shape.clone(), x_data.clone())),
            (ext_id, f32_val(ext_shape.clone(), ext_data.clone())),
        ]);
        let expected = eval_f32(&g, &eval_inputs);
        let root_data = HashMap::from([(x_id, x_data), (ext_id, ext_data)]);

        for (target_name, target) in gpu_targets() {
            let prog = compile_exact(&g, &target);
            assert_eq!(
                dispatch_count(&prog),
                1,
                "{label}/{target_name}: expected 1 FusedRow dispatch, got {:?}",
                prog.graph().eqns()
            );
            let (eqn, dispatch) = single_dispatch(&prog);
            assert!(
                matches!(eqn.op, OpKind::FusedRow(_)),
                "{label}/{target_name}: expected FusedRow, got {:?}",
                eqn.op
            );
            let actual_eval = eval_f32(prog.graph(), &eval_inputs);
            assert_eq!(
                f32_bits(&expected),
                f32_bits(&actual_eval),
                "{label}/{target_name}: Tier-1 bit parity mismatch"
            );
            // Output buffer is strictly `ext_len` floats (`num_rows`, NOT `num_rows * n_cols`);
            // MIR interpreter panics immediately if any lane writes out of bounds.
            let interp_out = interp_single_f32_dispatch(&prog, eqn, dispatch, &root_data, ext_len);
            assert_close_f32(
                &format!("{label}/{target_name}"),
                &expected,
                &interp_out,
                1e-5,
            );
        }
    }
}

/// 5a. Index-cast folding across single-use equal-numel `Reshape`:
/// - Reshape BEFORE `Cast(I32 -> F32)` folds the cast into the I32 producer.
/// - Reshape AFTER `Cast(I32 -> F32)` into a float pointwise consumer folds into 1 `OpKind::Fused`.
#[test]
fn index_cast_folds_across_single_use_reshape() {
    let target = gpu_targets()[0].1;

    // Case A: I32 producer -> Reshape -> Cast(F32) -> Transpose (non-pointwise consumer).
    {
        let b = Builder::for_tests();
        let a = b
            .slot_named(Slot::Token, "a", TensorType::new(vec![2, 4], DType::I32))
            .unwrap();
        let c = b
            .slot_named(Slot::Token, "c", TensorType::new(vec![2, 4], DType::I32))
            .unwrap();
        let cmp = b.binary(ElementwiseBinOp::GeU, a, c).unwrap();
        let reshaped = b.reshape(cmp, vec![4, 2]).unwrap();
        let cast = b.cast(reshaped, DType::F32).unwrap();
        let out = b.transpose(cast, vec![1, 0]).unwrap();
        let (a_id, c_id) = (a.id(), c.id());
        let g = b.finish(out).unwrap();

        let prog = compile_exact(&g, &target);
        let cast_count = prog
            .graph()
            .eqns()
            .iter()
            .filter(|e| matches!(e.op, OpKind::Cast { .. }))
            .count();
        assert_eq!(
            cast_count,
            0,
            "Cast(Reshape(I32)) must fold into I32 producer: {:?}",
            prog.graph().eqns()
        );
        let inputs = HashMap::from([
            (a_id, i32_val(vec![2, 4], vec![0, 5, 2, 9, 1, 3, 8, 4])),
            (c_id, i32_val(vec![2, 4], vec![1, 2, 2, 4, 7, 3, 2, 5])),
        ]);
        assert_eq!(
            f32_bits(&eval_f32(&g, &inputs)),
            f32_bits(&eval_f32(prog.graph(), &inputs))
        );
    }

    // Case B: I32 producer -> Cast(F32) -> Reshape -> Add(x, _) merges into 1 Fused dispatch.
    {
        let b = Builder::for_tests();
        let a = b
            .slot_named(Slot::Token, "a", TensorType::new(vec![2, 4], DType::I32))
            .unwrap();
        let c = b
            .slot_named(Slot::Token, "c", TensorType::new(vec![2, 4], DType::I32))
            .unwrap();
        let x = b.constant("x", TensorType::f32(vec![8])).unwrap();
        let cmp = b.binary(ElementwiseBinOp::GeU, a, c).unwrap();
        let cast = b.cast(cmp, DType::F32).unwrap();
        let reshaped = b.reshape(cast, vec![8]).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, x, reshaped).unwrap();
        let (a_id, c_id, x_id) = (a.id(), c.id(), x.id());
        let g = b.finish(out).unwrap();

        let prog = compile_exact(&g, &target);
        assert_eq!(
            dispatch_count(&prog),
            1,
            "I32 producer + Cast + Reshape + float Add must merge into 1 Fused dispatch: {:?}",
            prog.graph().eqns()
        );
        assert_eq!(
            prog.graph()
                .eqns()
                .iter()
                .filter(|e| matches!(e.op, OpKind::Cast { .. }))
                .count(),
            0
        );
        let inputs = HashMap::from([
            (a_id, i32_val(vec![2, 4], vec![0, 5, 2, 9, 1, 3, 8, 4])),
            (c_id, i32_val(vec![2, 4], vec![1, 2, 2, 4, 7, 3, 2, 5])),
            (x_id, f32_val(vec![8], sample_f32(8, 7))),
        ]);
        assert_eq!(
            f32_bits(&eval_f32(&g, &inputs)),
            f32_bits(&eval_f32(prog.graph(), &inputs))
        );
    }
}

/// 5b. 1-input `OpKind::Concat` elimination: both unpinned intermediate and pinned graph-output
/// 1-input concats eliminate all `OpKind::Concat` dispatches and preserve bit-exact semantics.
#[test]
fn single_input_concat_eliminates_copy_dispatch() {
    for pinned_concat in [false, true] {
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![2, 8])).unwrap();
        let y = b.constant("y", TensorType::f32(vec![2, 8])).unwrap();
        let out = if pinned_concat {
            let sum = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
            b.concat(0, &[sum]).unwrap()
        } else {
            let c = b.concat(0, &[x]).unwrap();
            b.binary(ElementwiseBinOp::Add, c, y).unwrap()
        };
        let (x_id, y_id) = (x.id(), y.id());
        let g = b.finish(out).unwrap();

        let inputs = HashMap::from([
            (x_id, f32_val(vec![2, 8], sample_f32(16, 3))),
            (y_id, f32_val(vec![2, 8], sample_f32(16, 9))),
        ]);
        let expected = eval_f32(&g, &inputs);

        for (name, target) in gpu_targets() {
            let prog = compile_exact(&g, &target);
            assert_eq!(
                prog.graph()
                    .eqns()
                    .iter()
                    .filter(|e| matches!(e.op, OpKind::Concat { .. }))
                    .count(),
                0,
                "{name} (pinned={pinned_concat}): expected 0 Concat eqns, got {:?}",
                prog.graph().eqns()
            );
            assert_eq!(
                dispatch_count(&prog),
                1,
                "{name} (pinned={pinned_concat}): expected 1 dispatch (Add only), got {:?}",
                prog.graph().eqns()
            );
            let actual = eval_f32(prog.graph(), &inputs);
            assert_eq!(
                f32_bits(&expected),
                f32_bits(&actual),
                "{name} (pinned={pinned_concat}): Tier-1 bit parity mismatch"
            );
        }
    }
}
