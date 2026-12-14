//! POOT-1755 SC-001, SC-002, SC-003: strided zero-copy non-last reductions, `keepdim=false`
//! canonicalization + trailing scalar `Reshape` hoisting, and multi-row-per-WG `FusedRow`
//! scheduling.

use std::collections::HashMap;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::{
    Atom, Builder, ElementwiseBinOp, Graph, OpKind, RedOp, Scalar, Slot, TensorType, ValueId,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Dispatch, Plan, Program, Target, compile};
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::{BinOp, Body, Rvalue, Statement, Terminator, Ty};
use poot_kernelgen::BodyUse;
use poot_target::{AmdArch, Backend};
use poot_tensor::HostTensor;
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

fn dispatch_count(program: &Program) -> usize {
    program
        .planned()
        .filter_map(|(_, plan)| match plan {
            Plan::Dispatches(list) => Some(list.len()),
            _ => None,
        })
        .sum()
}

fn dispatched_eqns<'a>(
    program: &'a Program,
    pred: impl Fn(&OpKind) -> bool + 'a,
) -> Vec<(&'a poot_graph_ir::Eqn, &'a Dispatch)> {
    program
        .planned()
        .filter_map(|(eqn, plan)| {
            if !pred(&eqn.op) {
                return None;
            }
            let dispatch = plan.single()?;
            Some((eqn, dispatch))
        })
        .collect()
}

fn barrier_count(body: &Body) -> usize {
    body.blocks
        .iter()
        .filter(|b| matches!(b.terminator, Terminator::Barrier { .. }))
        .count()
}

fn usize_div_rem_count(body: &Body) -> (usize, usize) {
    let mut divs = 0usize;
    let mut rems = 0usize;
    for block in &body.blocks {
        for stmt in &block.statements {
            if let Statement::Assign(place, Rvalue::BinaryOp(op, _, _)) = stmt
                && body.locals[place.local.index as usize].ty == Ty::Usize
            {
                match op {
                    BinOp::Div => divs += 1,
                    BinOp::Rem => rems += 1,
                    _ => {}
                }
            }
        }
    }
    (divs, rems)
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

/// Execute a single-dispatch program's kernel on the MIR interpreter, resolving any promoted
/// `Plan::View` / `Plan::Alias` inputs back to the bound root inputs.
fn interp_single_dispatch(
    program: &Program,
    dispatch: &Dispatch,
    eqn: &poot_graph_ir::Eqn,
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
                .expect("non-root input has a producing equation");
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
    run(body, groups, &mut buffers).expect("MIR interpreter executes generated body");
    buffers.last().unwrap().to_f32s().unwrap()
}

/// POOT-1755 SC-001: `mean_streams` (`Mul([1,1,4,2048]) -> Reduce(Sum, axis=2, keepdim=false) ->
/// Mul(* 0.25)`) compiles to 1 `FusedRow` dispatch with 0 materialized `Transpose` dispatches and
/// 0 LDS/barriers (`wg = [64, 1, 1]`, `grid = 32` workgroups / `2048` threads), bit-exact on
/// `poot-eval` (Tier 1).
///
/// Mutation: return `LayoutDemand::Dense` for `OpKind::Reduce` or disable `Transpose` push above
/// a single-use pointwise feed in `lower_nonlast_reduces` -> materialized `Transpose` reappears
/// and this test goes red.
#[test]
fn sc001_mean_streams_compiles_to_one_multi_row_fused_row_and_is_bit_exact() {
    let b = Builder::for_tests();
    let gate = b
        .constant("gate", TensorType::f32(vec![1, 1, 4, 2048]))
        .unwrap();
    let normed = b
        .constant("normed", TensorType::f32(vec![1, 1, 4, 2048]))
        .unwrap();
    let weighted = b.binary(ElementwiseBinOp::Mul, gate, normed).unwrap();
    let sum = b.reduce(RedOp::Sum, weighted, 2, false).unwrap();
    let mean = b
        .binary_scalar(ElementwiseBinOp::Mul, sum, Scalar::F32(0.25))
        .unwrap();
    let graph = b.finish(mean).unwrap();

    let gate_data = sample_f32(4 * 2048, 1);
    let normed_data = sample_f32(4 * 2048, 2);
    let eval_inputs = HashMap::from([
        (
            gate.id(),
            Value::from(HostTensor::f32(vec![1, 1, 4, 2048], gate_data.clone())),
        ),
        (
            normed.id(),
            Value::from(HostTensor::f32(vec![1, 1, 4, 2048], normed_data.clone())),
        ),
    ]);
    let want = eval(&graph, &eval_inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap();
    let want_f32 = want.as_f32().unwrap();

    let root_data = HashMap::from([(gate.id(), gate_data), (normed.id(), normed_data)]);

    for (label, target) in gpu_targets() {
        let program = compile(
            &graph,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));

        assert_eq!(
            dispatch_count(&program),
            1,
            "{label}: mean_streams must compile to exactly 1 dispatch"
        );
        assert_eq!(
            dispatched_eqns(&program, |op| matches!(op, OpKind::Transpose { .. })).len(),
            0,
            "{label}: 0 materialized Transpose dispatches"
        );
        assert_eq!(
            dispatched_eqns(&program, |op| matches!(op, OpKind::Reduce { .. })).len(),
            0,
            "{label}: 0 standalone Reduce dispatches"
        );
        let fused = dispatched_eqns(&program, |op| matches!(op, OpKind::FusedRow(_)));
        assert_eq!(fused.len(), 1, "{label}: exactly 1 FusedRow dispatch");
        let (eqn, dispatch) = fused[0];
        let body = dispatch.body();
        body.verify()
            .unwrap_or_else(|e| panic!("{label}: FusedRow body invalid: {e}"));
        assert_eq!(body.workgroup_size, [64, 1, 1], "{label}: wg = [64, 1, 1]");
        assert_eq!(
            dispatch.launch().grid,
            [2048, 1, 1],
            "{label}: 32 workgroups of 64 threads = 2048 threads"
        );
        assert_eq!(
            dispatch.launch().grid[0] / body.workgroup_size[0],
            32,
            "{label}: grid = 32 workgroups"
        );
        assert_eq!(
            BodyUse::measure(body).unwrap().lds_bytes,
            0,
            "{label}: 0 LDS bytes"
        );
        assert_eq!(barrier_count(body), 0, "{label}: 0 barriers");
        let (divs, rems) = usize_div_rem_count(body);
        assert_eq!((divs, rems), (0, 0), "{label}: 0 Usize Div/Rem");

        // Graph-level bit-exact parity via poot-eval.
        let compiled_out = eval(program.graph(), &eval_inputs, EvalOptions::default())
            .unwrap()
            .output
            .into_host()
            .unwrap();
        assert_eq!(
            f32_bits(compiled_out.as_f32().unwrap()),
            f32_bits(want_f32),
            "{label}: compiled graph must be bit-exact to original on poot-eval"
        );

        // Generated kernel MIR-interpreter bit-exact parity (Tier 1).
        let got = interp_single_dispatch(&program, dispatch, eqn, &root_data, 2048);
        assert_eq!(
            f32_bits(&got),
            f32_bits(want_f32),
            "{label}: generated multi-row FusedRow kernel must be bit-exact to poot-eval"
        );
    }
}

/// Build the exact `router::by_slot` graph over `[1, top_k, experts]`.
fn by_slot_graph(top_k: usize, experts: usize) -> (Graph, ValueId, ValueId) {
    let b = Builder::for_tests();
    let rank = b
        .constant("rank", TensorType::f32(vec![1, experts]))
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
    (b.finish(out).unwrap(), rank.id(), gate.id())
}

/// POOT-1755 SC-002: `router::by_slot` (`[1, 8, 256]`) compiles to 1 parallel `FusedRow` dispatch
/// (0 standalone `Reduce`, 0 materialized `[1, 8, 256]` intermediate).
///
/// Mutation: skip `keepdim=false` canonicalization in `fuse` -> standalone `Reduce` reappears and
/// this test goes red.
#[test]
fn sc002_router_by_slot_compiles_to_one_parallel_fused_row() {
    let (top_k, experts) = (8usize, 256usize);
    let (graph, rank_id, gate_id) = by_slot_graph(top_k, experts);

    // Deterministic permutation of 0..experts as exact f32 ranks.
    let rank_data: Vec<f32> = (0..experts)
        .map(|i| ((i * 37 + 13) % experts) as f32)
        .collect();
    let gate_data = sample_f32(experts, 7);
    let eval_inputs = HashMap::from([
        (
            rank_id,
            Value::from(HostTensor::f32(vec![1, experts], rank_data)),
        ),
        (
            gate_id,
            Value::from(HostTensor::f32(vec![1, experts], gate_data)),
        ),
    ]);
    let want = eval(&graph, &eval_inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap();

    for (label, target) in gpu_targets() {
        let program = compile(
            &graph,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));

        assert_eq!(
            dispatch_count(&program),
            1,
            "{label}: router::by_slot must compile to 1 dispatch (no materialized [1, 8, 256] intermediate)"
        );
        assert_eq!(
            dispatched_eqns(&program, |op| matches!(op, OpKind::Reduce { .. })).len(),
            0,
            "{label}: 0 standalone Reduce dispatches"
        );
        let fused = dispatched_eqns(&program, |op| matches!(op, OpKind::FusedRow(_)));
        assert_eq!(fused.len(), 1, "{label}: 1 FusedRow dispatch");
        let (eqn, dispatch) = fused[0];
        let body = dispatch.body();
        body.verify()
            .unwrap_or_else(|e| panic!("{label}: by_slot FusedRow body invalid: {e}"));
        assert!(
            body.workgroup_size[0] >= 32,
            "{label}: by_slot FusedRow must run parallel (wg >= 32), got {:?}",
            body.workgroup_size
        );
        // No dispatched equation may materialize a [1, 8, 256] intermediate buffer.
        for (e, plan) in program.planned() {
            if matches!(plan, Plan::Dispatches(_)) {
                assert_ne!(
                    program.graph().aval(e.out).shape,
                    vec![1, top_k, experts],
                    "{label}: materialized [1, 8, 256] intermediate on {:?}",
                    e.op
                );
            }
        }
        assert_eq!(
            program.graph().aval(eqn.out).shape,
            vec![1, top_k, 1],
            "{label}: FusedRow writes per-row scalar [1, 8, 1]"
        );

        let compiled_out = eval(program.graph(), &eval_inputs, EvalOptions::default())
            .unwrap()
            .output
            .into_host()
            .unwrap();
        assert_eq!(
            f32_bits(compiled_out.as_f32().unwrap()),
            f32_bits(want.as_f32().unwrap()),
            "{label}: compiled by_slot graph must be bit-exact to original on poot-eval"
        );
    }
}

/// POOT-1755 SC-003: MoE combine (`[1, 8, 2048]` axis 1) compiles with 0 materialized `Transpose`
/// dispatches - both when `Mul(out, gate_w)` feeds `Reduce(Sum, axis=1, false)` (fusing into 1
/// multi-row `FusedRow`) and when `Reduce(Sum, axis=1, false)` stands alone after contraction
/// epilogue fusion (lowering to 1 strided `ReduceLast`). Both are bit-exact on `poot-eval`.
#[test]
fn sc003_moe_combine_has_zero_materialized_transposes_and_is_bit_exact() {
    // Form A: Mul(out[1, 8, 2048], gate_w[1, 8, 1]) -> Reduce(Sum, axis=1, keepdim=false).
    let b = Builder::for_tests();
    let out = b
        .constant("out", TensorType::f32(vec![1, 8, 2048]))
        .unwrap();
    let gate_w = b
        .constant("gate_w", TensorType::f32(vec![1, 8, 1]))
        .unwrap();
    let weighted = b.binary(ElementwiseBinOp::Mul, out, gate_w).unwrap();
    let combined = b.reduce(RedOp::Sum, weighted, 1, false).unwrap();
    let fused_graph = b.finish(combined).unwrap();

    let out_data = sample_f32(8 * 2048, 3);
    let gw_data = sample_f32(8, 4);
    let fused_inputs = HashMap::from([
        (
            out.id(),
            Value::from(HostTensor::f32(vec![1, 8, 2048], out_data.clone())),
        ),
        (
            gate_w.id(),
            Value::from(HostTensor::f32(vec![1, 8, 1], gw_data.clone())),
        ),
    ]);
    let want_fused = eval(&fused_graph, &fused_inputs, EvalOptions::default())
        .unwrap()
        .output
        .into_host()
        .unwrap();
    let fused_roots = HashMap::from([(out.id(), out_data.clone()), (gate_w.id(), gw_data)]);

    // Form B: standalone Reduce(Sum, per_token[1, 8, 2048], axis=1, keepdim=false).
    let b2 = Builder::for_tests();
    let per_token = b2
        .constant("per_token", TensorType::f32(vec![1, 8, 2048]))
        .unwrap();
    let reduced = b2.reduce(RedOp::Sum, per_token, 1, false).unwrap();
    let standalone_graph = b2.finish(reduced).unwrap();
    let standalone_inputs = HashMap::from([(
        per_token.id(),
        Value::from(HostTensor::f32(vec![1, 8, 2048], out_data.clone())),
    )]);
    let want_standalone = eval(
        &standalone_graph,
        &standalone_inputs,
        EvalOptions::default(),
    )
    .unwrap()
    .output
    .into_host()
    .unwrap();
    let standalone_roots = HashMap::from([(per_token.id(), out_data)]);

    for (label, target) in gpu_targets() {
        // Form A: 1 multi-row FusedRow dispatch, 0 Transpose dispatches.
        let prog_a = compile(
            &fused_graph,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{label} form A compile failed: {e}"));
        assert_eq!(dispatch_count(&prog_a), 1, "{label} form A: 1 dispatch");
        assert_eq!(
            dispatched_eqns(&prog_a, |op| matches!(op, OpKind::Transpose { .. })).len(),
            0,
            "{label} form A: 0 materialized Transposes"
        );
        let fused = dispatched_eqns(&prog_a, |op| matches!(op, OpKind::FusedRow(_)));
        assert_eq!(fused.len(), 1, "{label} form A: 1 FusedRow");
        let (eqn_a, disp_a) = fused[0];
        assert_eq!(disp_a.body().workgroup_size, [64, 1, 1]);
        assert_eq!(disp_a.launch().grid, [2048, 1, 1]);
        assert_eq!(BodyUse::measure(disp_a.body()).unwrap().lds_bytes, 0);
        assert_eq!(barrier_count(disp_a.body()), 0);
        let got_a = interp_single_dispatch(&prog_a, disp_a, eqn_a, &fused_roots, 2048);
        assert_eq!(
            f32_bits(&got_a),
            f32_bits(want_fused.as_f32().unwrap()),
            "{label} form A: bit-exact parity"
        );

        // Form B: 1 strided ReduceLast dispatch, 0 Transpose dispatches.
        let prog_b = compile(
            &standalone_graph,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{label} form B compile failed: {e}"));
        assert_eq!(dispatch_count(&prog_b), 1, "{label} form B: 1 dispatch");
        assert_eq!(
            dispatched_eqns(&prog_b, |op| matches!(op, OpKind::Transpose { .. })).len(),
            0,
            "{label} form B: 0 materialized Transposes"
        );
        let reduces = dispatched_eqns(&prog_b, |op| matches!(op, OpKind::Reduce { .. }));
        assert_eq!(reduces.len(), 1, "{label} form B: 1 ReduceLast dispatch");
        let (eqn_b, disp_b) = reduces[0];
        let got_b = interp_single_dispatch(&prog_b, disp_b, eqn_b, &standalone_roots, 2048);
        assert_eq!(
            f32_bits(&got_b),
            f32_bits(want_standalone.as_f32().unwrap()),
            "{label} form B: bit-exact parity"
        );
    }
}

/// Regression (POOT-1755 / POOT-1139): a column slice `slot([128, 256]) -> slice(axis=1, 0..64)`
/// feeding a serial last-axis `Reduce` has `row_stride = 256 > 1` (not row-coalesced), so
/// `LayoutDemand::RowCoalesced` refuses zero-copy view promotion and materializes a coalesced
/// `Slice` copy instead of scattering serial 1-thread-per-row reads across distant rows.
#[test]
fn column_sliced_reduce_materializes_coalesced_copy_instead_of_uncoalesced_strided_read() {
    let b = Builder::for_tests();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![128, 256]))
        .unwrap();
    let sliced = b.slice(x, 1, 0, 64).unwrap();
    let reduced = b.reduce(RedOp::Sum, sliced, 1, false).unwrap();
    let graph = b.finish(reduced).unwrap();

    for (label, target) in gpu_targets() {
        let prog = compile(
            &graph,
            &target,
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{label} column-sliced reduce compile failed: {e}"));
        assert_eq!(
            dispatch_count(&prog),
            2,
            "{label}: expected 2 dispatches (materialized Slice + Reduce)"
        );
        assert_eq!(
            dispatched_eqns(&prog, |op| matches!(op, OpKind::Slice { .. })).len(),
            1,
            "{label}: expected 1 materialized Slice copy"
        );
        assert_eq!(
            dispatched_eqns(&prog, |op| matches!(op, OpKind::Reduce { .. })).len(),
            1,
            "{label}: expected 1 Reduce dispatch"
        );
    }
}
