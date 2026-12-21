//! Option C Pillar (a3) single-row reduction prologue fusion into decode GEMV / `SiblingGemv`,
//! plus broadcast-free stride-0 activation views in `Indexed` packed GEMV / `SiblingGemv`.
//!
//! Covers:
//! 1. Positive fusion + `decompose()` + `to_bits` CPU oracle parity + KIR interpreter parity for
//!    `RMSNorm` (with `BF16` scale weight) into `DenseContraction`, `PackedContraction(Q4_K)`,
//!    `ContractionEpilogue`, `SiblingContraction(Separate & Combined)`, and 2-consumer
//!    `Sibling(Q+K, Q4_K) + Packed(V, Q6_K)`.
//! 2. Near-miss refusals: `final_norm -> lm_head` (`N = 151936`, refused by joint `GemvDevice` cost
//!    model), prefill `M = 2`, and `FusedRow` with a live side output.
//! 3. Metamorphic leading-unit `Reshape([1, 1, K]) -> Reshape([1, K])` invariance.
//! 4. Broadcast-free `Broadcast([1, k, K]) -> Reshape([k, K])` stride-0 view elimination in
//!    `PackedContraction(Indexed)` and `SiblingContraction(PackedIndexed)` (`Q6_K` and `E2m1Row32`),
//!    with KIR interpreter execution against the `[1, K]` root activation buffer.
//! 5. All-backend codegen (`AMDGCN`, `SPIR-V`, `WGSL` via `naga`, and `NVPTX` via `opt` + `llc`)
//!    for prologue GEMV and `SiblingGemv` kernels carrying `BF16` norm scale weights.

use std::collections::HashMap;
use std::sync::Arc;

use poot_codegen::{CodegenTarget, compile as codegen_compile};
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::decompose::decompose;
use poot_graph_ir::test_support::packed_graphs::{
    PackedExpertStack, packed_indexed_linear, packed_linear,
};
use poot_graph_ir::{
    Atom, BoundaryId, Builder, ElementwiseBinOp, Graph, IndexRange, MatmulPrecision, OpKind,
    Outputs, PackedSourceName, Slot, TensorType, TraceLimits, Traced, ValueId, ops,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, KernelChoice, Plan, Program, Target, compile,
};
use poot_kernel_ir::interp::{Buffer, run};
use poot_kernel_ir::test_support::workgroups_covering;
use poot_kernelgen::{ContractionSpec, KernelRequest, SiblingGemvWeights};
use poot_quant::test_support::packed::prescribed_scale_payload;
use poot_quant::{
    PackedComponentRef, PackedPayload, PackedStack, PackedStackComponentRef, PackedWeight,
    SourceRole, WeightFormat, packed_source_words,
};
use poot_target::{AmdArch, Backend, DeviceCaps};
use poot_tensor::{DType, HostTensor};
use poot_test_util::device_caps::{default_caps_for, wgpu_rdna3_igpu};
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

const GATE_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const UP_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));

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

fn bf16_words(count: usize, seed: u64, scale: f32) -> Vec<u16> {
    f32_values(count, seed, scale)
        .into_iter()
        .map(poot_tensor::float::f32_to_bf16)
        .collect()
}

fn pack_bf16_u32(words: &[u16]) -> Vec<u32> {
    words
        .chunks(2)
        .map(|pair| {
            let lo = u32::from(pair[0]);
            let hi = u32::from(*pair.get(1).unwrap_or(&0));
            lo | (hi << 16)
        })
        .collect()
}

fn dense_weight_tensor(shape: [usize; 2], dtype: DType, seed: u64) -> HostTensor {
    let count = shape[0] * shape[1];
    match dtype {
        DType::F32 => HostTensor::f32(shape.to_vec(), f32_values(count, seed, 0.25)),
        DType::BF16 => HostTensor::bf16(shape.to_vec(), bf16_words(count, seed, 0.25)),
        other => panic!("unexpected dense weight dtype {other:?}"),
    }
}

fn packed_payload(format: WeightFormat, shape: [usize; 2], seed: u64) -> Arc<PackedPayload> {
    Arc::new(prescribed_scale_payload(format, shape, seed))
}

fn make_stack(
    format: WeightFormat,
    experts: usize,
    shape: [usize; 2],
    seed: u64,
) -> Arc<PackedStack> {
    let owners: Vec<Arc<PackedPayload>> = (0..experts)
        .map(|e| {
            Arc::new(prescribed_scale_payload(
                format,
                shape,
                seed + 13 * e as u64,
            ))
        })
        .collect();
    Arc::new(PackedStack::try_new(owners).unwrap())
}

fn stacked_source_words(stack: &PackedStack) -> Vec<Vec<u32>> {
    let weight = stack.weight();
    weight
        .sources()
        .into_iter()
        .map(|role| {
            let slab = weight.slab_bytes(role);
            let mut bytes = Vec::with_capacity(slab * stack.experts());
            for expert in 0..stack.experts() {
                bytes.extend_from_slice(stack.owner(expert).bytes(role));
                bytes.resize((expert + 1) * slab, 0);
            }
            packed_source_words(&bytes)
        })
        .collect()
}

fn compile_exact_with_caps(g: &Graph, backend: Backend, caps: DeviceCaps) -> Program {
    let target = Target::Gpu { backend, caps };
    let options =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);
    compile(g, &target, &options).expect("compile must succeed")
}

fn compile_exact(g: &Graph, backend: Backend) -> Program {
    compile_exact_with_caps(g, backend, default_caps_for(backend))
}

fn dispatch_count(program: &Program) -> usize {
    program
        .plans()
        .iter()
        .map(|plan| match plan {
            Plan::Dispatches(d) => d.len(),
            _ => 0,
        })
        .sum()
}

fn has_prologue(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::ContractionEpilogue {
            prologue: Some(_),
            ..
        } | OpKind::SiblingContraction {
            prologue: Some(_),
            ..
        }
    )
}

/// Trace `RMSNorm(x, scale_bf16)` over the last axis (`eps = 1e-6`).
fn trace_rmsnorm(b: &Builder, x: Traced, scale_name: &str, k: usize) -> Traced {
    let w_bf16 = b
        .constant(scale_name, TensorType::new(vec![k], DType::BF16))
        .unwrap();
    let w_f32 = b.cast(w_bf16, DType::F32).unwrap();
    ops::rmsnorm(b, x, w_f32, 1e-6).unwrap()
}

/// Trace `x @ W^T` in checkpoint `[N, K]` orientation (recognized as `DenseContraction`).
fn trace_dense_proj(b: &Builder, x: Traced, w_name: &str, n: usize, k: usize) -> Traced {
    let w = b
        .constant(w_name, TensorType::new(vec![n, k], DType::BF16))
        .unwrap();
    let wt = b.transpose(w, vec![1, 0]).unwrap();
    ops::linear(b, x, wt, None).unwrap()
}

fn finish_multi(b: Builder, values: &[Traced]) -> Graph {
    let mut outputs = Outputs::new(values[0]);
    for &v in &values[1..] {
        outputs.exports.push((BoundaryId(v.id()), v));
    }
    b.finish(outputs).unwrap()
}

fn bind_inputs(
    g: &Graph,
    x: &HostTensor,
    dense_weights: &HashMap<&str, HostTensor>,
    packed_weights: &HashMap<&str, Arc<PackedPayload>>,
) -> HashMap<ValueId, Value> {
    let mut bound = HashMap::new();
    for &id in g.inputs() {
        if g.meta(id).slot_key().is_some() {
            bound.insert(id, Value::Host(x.clone()));
            continue;
        }
        let name = g
            .meta(id)
            .name()
            .unwrap_or_else(|| panic!("unnamed leaf {id:?}"));
        if let Some(t) = dense_weights.get(name.as_ref()) {
            bound.insert(id, Value::Host(t.clone()));
            continue;
        }
        if let Some(parsed) = PackedSourceName::parse(&name)
            && let Some(payload) = packed_weights.get(parsed.linear_id())
        {
            bound.insert(
                id,
                Value::Packed(PackedComponentRef::new(Arc::clone(payload), parsed.role())),
            );
            continue;
        }
        panic!("missing eval input {name}");
    }
    bound
}

fn eval_single_output(
    g: &Graph,
    x: &HostTensor,
    dense_weights: &HashMap<&str, HostTensor>,
    packed_weights: &HashMap<&str, Arc<PackedPayload>>,
) -> Vec<f32> {
    let bound = bind_inputs(g, x, dense_weights, packed_weights);
    eval(g, &bound, EvalOptions::default())
        .expect("eval must succeed")
        .output
        .into_host()
        .expect("dense host output")
        .as_f32()
        .unwrap()
        .to_vec()
}

fn eval_all_outputs(
    g: &Graph,
    x: &HostTensor,
    dense_weights: &HashMap<&str, HostTensor>,
    packed_weights: &HashMap<&str, Arc<PackedPayload>>,
) -> Vec<Vec<f32>> {
    let bound = bind_inputs(g, x, dense_weights, packed_weights);
    let out =
        eval(g, &bound, EvalOptions::default().keep_environment()).expect("eval must succeed");
    let mut results = vec![
        out.output
            .into_host()
            .expect("dense primary output")
            .as_f32()
            .unwrap()
            .to_vec(),
    ];
    let env = out.environment.as_ref().expect("kept environment");
    for export in g.exports() {
        let val = env[export.value].as_ref().expect("export in env");
        results.push(
            val.clone()
                .into_host()
                .expect("dense export output")
                .as_f32()
                .unwrap()
                .to_vec(),
        );
    }
    results
}

fn assert_bits_eq(label: &str, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, (&e, &a)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            e.to_bits(),
            a.to_bits(),
            "{label}[{i}]: expected {e} ({:#010x}), got {a} ({:#010x})",
            e.to_bits(),
            a.to_bits()
        );
    }
}

fn assert_within_tol(label: &str, expected: &[f32], actual: &[f32], class: Tier2Class) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    let tol = class.tolerance();
    for (i, (&e, &a)) in expected.iter().zip(actual).enumerate() {
        assert!(
            e.is_finite() && a.is_finite(),
            "{label}[{i}]: non-finite e={e} a={a}"
        );
        let diff = (e - a).abs();
        let bound = tol * e.abs().max(a.abs()).max(1.0);
        assert!(
            diff <= bound,
            "{label}[{i}]: e={e} a={a} diff={diff} > bound={bound}"
        );
    }
}

fn verify_prologue_decomposes(program: &Program) {
    for eqn in program.graph().eqns() {
        if has_prologue(&eqn.op) {
            let operand_tys: Vec<TensorType> = eqn
                .inputs
                .iter()
                .map(|a| match a {
                    Atom::Value(v) => program.graph().aval(*v).clone(),
                    Atom::Lit(s) => s.ty(),
                })
                .collect();
            let decomp = decompose(&eqn.op, &operand_tys, TraceLimits::for_tests())
                .expect("decompose must succeed")
                .expect("prologue contraction must decompose");
            assert!(
                decomp
                    .graph
                    .eqns()
                    .iter()
                    .any(|e| matches!(e.op, OpKind::Reduce { .. })),
                "decomposed prologue contraction must re-expose Reduce"
            );
        }
    }
}

#[test]
fn rmsnorm_prologue_fuses_into_dense_packed_epilogue_and_sibling_gemvs() {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());

    // 1. RMSNorm -> DenseContraction (BF16).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = trace_dense_proj(&b, normed, "w", n, k);
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert_eq!(
            dispatch_count(&program),
            1,
            "RMSNorm -> DenseContraction must fuse into 1 dispatch"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::FusedRow(_))),
            "standalone FusedRow must vanish"
        );
        assert!(
            program.graph().eqns().iter().any(|e| has_prologue(&e.op)),
            "contraction must carry prologue"
        );
        assert!(program.numerics_class() >= Tier2Class::Reassociating);
        verify_prologue_decomposes(&program);

        let x_vec = f32_values(k, 11, 1.0);
        let norm_bf16 = bf16_words(k, 12, 1.0);
        let w_bf16 = bf16_words(n * k, 13, 0.25);
        let mut dense = HashMap::new();
        dense.insert("norm.w", HostTensor::bf16(vec![k], norm_bf16.clone()));
        dense.insert("w", HostTensor::bf16(vec![n, k], w_bf16.clone()));
        let x_t = HostTensor::f32(vec![1, k], x_vec.clone());
        let expected = eval_single_output(&g, &x_t, &dense, &HashMap::new());
        let compiled_eval = eval_single_output(program.graph(), &x_t, &dense, &HashMap::new());
        assert_bits_eq("dense prologue eval", &expected, &compiled_eval);

        // Execute the compiled KIR body on the interpreter to verify workgroup LDS prologue + barrier.
        let (_, plan) = program
            .planned()
            .find(|(e, _)| has_prologue(&e.op))
            .unwrap();
        let dispatch = plan.single().unwrap();
        let body = dispatch.body();
        body.verify().unwrap();
        let mut buffers = vec![
            Buffer::from_f32s(&x_vec),
            Buffer::from_u32s(&pack_bf16_u32(&norm_bf16)),
            Buffer::from_u32s(&pack_bf16_u32(&w_bf16)),
            Buffer::from_u32s(&dispatch.launch().meta),
            Buffer::from_f32s(&vec![0.0f32; n]),
        ];
        let last = buffers.len() - 1;
        run(
            body,
            workgroups_covering(body, dispatch.launch().grid[0] as usize),
            &mut buffers,
        )
        .expect("dense prologue KIR interp must succeed");
        let got = buffers[last].to_f32s().unwrap();
        assert_within_tol(
            "dense prologue KIR interp",
            &expected,
            &got,
            program.numerics_class(),
        );
    }

    // 2. RMSNorm -> PackedContraction(Q4_K).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
        let out = packed_linear(&b, normed, "w", desc, None, None).unwrap();
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert_eq!(dispatch_count(&program), 1);
        assert!(program.graph().eqns().iter().any(|e| has_prologue(&e.op)));
        assert!(program.numerics_class() >= Tier2Class::Reassociating);
        verify_prologue_decomposes(&program);

        let x_vec = f32_values(k, 21, 1.0);
        let norm_bf16 = bf16_words(k, 22, 1.0);
        let payload = packed_payload(WeightFormat::Q4_K, [n, k], 23);
        let mut dense = HashMap::new();
        dense.insert("norm.w", HostTensor::bf16(vec![k], norm_bf16.clone()));
        let mut packed = HashMap::new();
        packed.insert("w", Arc::clone(&payload));
        let x_t = HostTensor::f32(vec![1, k], x_vec.clone());
        let expected = eval_single_output(&g, &x_t, &dense, &packed);
        let compiled_eval = eval_single_output(program.graph(), &x_t, &dense, &packed);
        assert_bits_eq("packed Q4_K prologue eval", &expected, &compiled_eval);

        let (_, plan) = program
            .planned()
            .find(|(e, _)| has_prologue(&e.op))
            .unwrap();
        let dispatch = plan.single().unwrap();
        let body = dispatch.body();
        body.verify().unwrap();
        let mut buffers = vec![
            Buffer::from_f32s(&x_vec),
            Buffer::from_u32s(&pack_bf16_u32(&norm_bf16)),
            Buffer::from_u32s(&packed_source_words(payload.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&dispatch.launch().meta),
            Buffer::from_f32s(&vec![0.0f32; n]),
        ];
        let last = buffers.len() - 1;
        run(
            body,
            workgroups_covering(body, dispatch.launch().grid[0] as usize),
            &mut buffers,
        )
        .expect("packed Q4_K prologue KIR interp must succeed");
        let got = buffers[last].to_f32s().unwrap();
        assert_within_tol(
            "packed Q4_K prologue KIR interp",
            &expected,
            &got,
            program.numerics_class(),
        );
    }

    // 3. RMSNorm -> ContractionEpilogue (Dense BF16 + F32 bias).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let mm = trace_dense_proj(&b, normed, "w", n, k);
        let bias = b.constant("bias", TensorType::f32(vec![1, n])).unwrap();
        let out = b.binary(ElementwiseBinOp::Add, mm, bias).unwrap();
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert_eq!(dispatch_count(&program), 1);
        assert!(program.graph().eqns().iter().any(|e| {
            matches!(
                &e.op,
                OpKind::ContractionEpilogue {
                    prologue: Some(_),
                    region,
                    ..
                } if !region.steps.is_empty()
            )
        }));
        verify_prologue_decomposes(&program);
        let mut dense = HashMap::new();
        dense.insert("norm.w", HostTensor::bf16(vec![k], bf16_words(k, 31, 1.0)));
        dense.insert("w", dense_weight_tensor([n, k], DType::BF16, 32));
        dense.insert("bias", HostTensor::f32(vec![1, n], f32_values(n, 33, 0.5)));
        let x_t = HostTensor::f32(vec![1, k], f32_values(k, 34, 1.0));
        let expected = eval_single_output(&g, &x_t, &dense, &HashMap::new());
        let actual = eval_single_output(program.graph(), &x_t, &dense, &HashMap::new());
        assert_bits_eq("epilogue+prologue eval", &expected, &actual);
    }

    // 4. RMSNorm -> SiblingContraction(Separate) (Q, K, V packed Q4_K).
    {
        let (k, nq, nk, nv) = (256usize, 128usize, 64usize, 64usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let q = packed_linear(
            &b,
            normed,
            "wq",
            PackedWeight::try_new(WeightFormat::Q4_K, [nq, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let kk = packed_linear(
            &b,
            normed,
            "wk",
            PackedWeight::try_new(WeightFormat::Q4_K, [nk, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let v = packed_linear(
            &b,
            normed,
            "wv",
            PackedWeight::try_new(WeightFormat::Q4_K, [nv, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let g = finish_multi(b, &[q, kk, v]);

        let program = compile_exact(&g, backend);
        assert_eq!(dispatch_count(&program), 1);
        assert!(program.graph().eqns().iter().any(|e| {
            matches!(
                &e.op,
                OpKind::SiblingContraction {
                    prologue: Some(_),
                    ..
                }
            )
        }));
        verify_prologue_decomposes(&program);
        let x_vec = f32_values(k, 41, 1.0);
        let norm_bf16 = bf16_words(k, 42, 1.0);
        let pq = packed_payload(WeightFormat::Q4_K, [nq, k], 43);
        let pk = packed_payload(WeightFormat::Q4_K, [nk, k], 44);
        let pv = packed_payload(WeightFormat::Q4_K, [nv, k], 45);
        let mut dense = HashMap::new();
        dense.insert("norm.w", HostTensor::bf16(vec![k], norm_bf16.clone()));
        let mut packed = HashMap::new();
        packed.insert("wq", Arc::clone(&pq));
        packed.insert("wk", Arc::clone(&pk));
        packed.insert("wv", Arc::clone(&pv));
        let x_t = HostTensor::f32(vec![1, k], x_vec.clone());
        let expected = eval_all_outputs(&g, &x_t, &dense, &packed);
        let compiled_eval = eval_all_outputs(program.graph(), &x_t, &dense, &packed);
        for s in 0..3 {
            assert_bits_eq("separate sibling prologue", &expected[s], &compiled_eval[s]);
        }

        let (_, plan) = program
            .planned()
            .find(|(e, _)| has_prologue(&e.op))
            .unwrap();
        let dispatch = plan.single().unwrap();
        let body = dispatch.body();
        body.verify().unwrap();
        let mut buffers = vec![
            Buffer::from_f32s(&x_vec),
            Buffer::from_u32s(&pack_bf16_u32(&norm_bf16)),
            Buffer::from_u32s(&packed_source_words(pq.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&packed_source_words(pk.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&packed_source_words(pv.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&dispatch.launch().meta),
            // Separate SiblingGemv places side outputs (s = 1..S-1) before primary out_0 (s = 0).
            Buffer::from_f32s(&vec![0.0f32; nk]),
            Buffer::from_f32s(&vec![0.0f32; nv]),
            Buffer::from_f32s(&vec![0.0f32; nq]),
        ];
        run(
            body,
            workgroups_covering(body, dispatch.launch().grid[0] as usize),
            &mut buffers,
        )
        .expect("separate sibling prologue KIR interp must succeed");
        let n_bufs = buffers.len();
        let got_order = [
            buffers[n_bufs - 1].to_f32s().unwrap(),
            buffers[n_bufs - 3].to_f32s().unwrap(),
            buffers[n_bufs - 2].to_f32s().unwrap(),
        ];
        for (s, exp) in expected.iter().enumerate() {
            assert_within_tol(
                "separate sibling prologue KIR interp",
                exp,
                &got_order[s],
                program.numerics_class(),
            );
        }
    }

    // 5. RMSNorm -> SiblingContraction(Combined) (Gate + Up + SwiGLU packed Q4_K).
    {
        let (k, n) = (256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
        let gate = packed_linear(&b, normed, "wg", desc, None, None).unwrap();
        let up = packed_linear(&b, normed, "wu", desc, None, None).unwrap();
        let out = ops::swiglu(&b, gate, up).unwrap();
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert_eq!(dispatch_count(&program), 1);
        assert!(program.graph().eqns().iter().any(|e| {
            matches!(
                &e.op,
                OpKind::SiblingContraction {
                    prologue: Some(_),
                    ..
                }
            )
        }));
        verify_prologue_decomposes(&program);
        let x_vec = f32_values(k, 51, 1.0);
        let norm_bf16 = bf16_words(k, 52, 1.0);
        let pg = packed_payload(WeightFormat::Q4_K, [n, k], 53);
        let pu = packed_payload(WeightFormat::Q4_K, [n, k], 54);
        let mut dense = HashMap::new();
        dense.insert("norm.w", HostTensor::bf16(vec![k], norm_bf16.clone()));
        let mut packed = HashMap::new();
        packed.insert("wg", Arc::clone(&pg));
        packed.insert("wu", Arc::clone(&pu));
        let x_t = HostTensor::f32(vec![1, k], x_vec.clone());
        let expected = eval_single_output(&g, &x_t, &dense, &packed);
        let actual = eval_single_output(program.graph(), &x_t, &dense, &packed);
        assert_bits_eq("combined sibling prologue eval", &expected, &actual);

        let (_, plan) = program
            .planned()
            .find(|(e, _)| has_prologue(&e.op))
            .unwrap();
        let dispatch = plan.single().unwrap();
        let body = dispatch.body();
        body.verify().unwrap();
        let mut buffers = vec![
            Buffer::from_f32s(&x_vec),
            Buffer::from_u32s(&pack_bf16_u32(&norm_bf16)),
            Buffer::from_u32s(&packed_source_words(pg.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&packed_source_words(pu.bytes(SourceRole::Blocks))),
            Buffer::from_u32s(&dispatch.launch().meta),
            Buffer::from_f32s(&vec![0.0f32; n]),
        ];
        let last = buffers.len() - 1;
        run(
            body,
            workgroups_covering(body, dispatch.launch().grid[0] as usize),
            &mut buffers,
        )
        .expect("combined sibling prologue KIR interp must succeed");
        let got = buffers[last].to_f32s().unwrap();
        assert_within_tol(
            "combined sibling prologue KIR interp",
            &expected,
            &got,
            program.numerics_class(),
        );
    }

    // 6. 2-consumer mixed-format attention: RMSNorm -> Sibling(Q+K, Q4_K) + Packed(V, Q6_K) at K=2560.
    {
        let (k, nq, nk, nv) = (2560usize, 4096usize, 1024usize, 1024usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let q = packed_linear(
            &b,
            normed,
            "wq",
            PackedWeight::try_new(WeightFormat::Q4_K, [nq, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let kk = packed_linear(
            &b,
            normed,
            "wk",
            PackedWeight::try_new(WeightFormat::Q4_K, [nk, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let v = packed_linear(
            &b,
            normed,
            "wv",
            PackedWeight::try_new(WeightFormat::Q6_K, [nv, k]).unwrap(),
            None,
            None,
        )
        .unwrap();
        let g = finish_multi(b, &[q, kk, v]);

        let program = compile_exact(&g, backend);
        assert_eq!(
            dispatch_count(&program),
            2,
            "2-consumer RMSNorm -> Sibling(Q+K, Q4_K) + Packed(V, Q6_K) must fuse into 2 dispatches"
        );
        assert!(
            !program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::FusedRow(_))),
            "standalone FusedRow must vanish when folded into both consumers"
        );
        let pro_count = program
            .graph()
            .eqns()
            .iter()
            .filter(|e| has_prologue(&e.op))
            .count();
        assert_eq!(pro_count, 2, "both GEMV consumers must carry the prologue");
    }
}

#[test]
fn prologue_near_misses_refuse_cleanly() {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());

    // 1. final_norm -> lm_head (K = 1024, N = 151936): cost model must refuse redundant prologue.
    {
        let (k, n) = (1024usize, 151_936usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = trace_dense_proj(&b, normed, "lm_head", n, k);
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::FusedRow(_))),
            "final_norm before large lm_head must remain a standalone FusedRow"
        );
        assert!(
            !program.graph().eqns().iter().any(|e| has_prologue(&e.op)),
            "lm_head must not absorb the norm prologue"
        );
        assert_eq!(dispatch_count(&program), 2);
    }

    // 2. M = 2 prefill RMSNorm -> DenseContraction must not fuse.
    {
        let (m, k, n) = (2usize, 256usize, 128usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = trace_dense_proj(&b, normed, "w", n, k);
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::FusedRow(_))),
            "M = 2 prefill norm must stay standalone"
        );
        assert!(!program.graph().eqns().iter().any(|e| has_prologue(&e.op)));
    }

    // 3. FusedRow with a live side output (residual = x + prev read by a downstream equation) must not fuse.
    {
        let (k, n) = (256usize, 256usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let prev = b
            .slot_named(Slot::Activation, "prev", TensorType::f32(vec![1, k]))
            .unwrap();
        let residual = b.binary(ElementwiseBinOp::Add, x, prev).unwrap();
        let normed = trace_rmsnorm(&b, residual, "norm.w", k);
        let proj = trace_dense_proj(&b, normed, "w", n, k);
        let out = b.binary(ElementwiseBinOp::Add, proj, residual).unwrap();
        let g = b.finish(out).unwrap();

        let program = compile_exact(&g, backend);
        assert!(
            program
                .graph()
                .eqns()
                .iter()
                .any(|e| matches!(&e.op, OpKind::FusedRow(r) if !r.side_outputs.is_empty())),
            "FusedRow with a live side output must stay standalone"
        );
        assert!(!program.graph().eqns().iter().any(|e| has_prologue(&e.op)));
    }
}

#[test]
fn prologue_metamorphic_leading_unit_reshape_fuses_identically() {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());
    let (k, n) = (256usize, 128usize);
    let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, 1, k]))
        .unwrap();
    let normed = trace_rmsnorm(&b, x, "norm.w", k);
    let flat = b.reshape(normed, vec![1, k]).unwrap();
    let gate = packed_linear(&b, flat, "wg", desc, None, None).unwrap();
    let up = packed_linear(&b, flat, "wu", desc, None, None).unwrap();
    let out = ops::swiglu(&b, gate, up).unwrap();
    let g = b.finish(out).unwrap();

    let program = compile_exact(&g, backend);
    assert_eq!(dispatch_count(&program), 1);
    assert!(
        !program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::FusedRow(_)))
    );
    assert!(program.graph().eqns().iter().any(|e| has_prologue(&e.op)));

    let x_vec = f32_values(k, 71, 1.0);
    let mut dense = HashMap::new();
    dense.insert("norm.w", HostTensor::bf16(vec![k], bf16_words(k, 72, 1.0)));
    let mut packed = HashMap::new();
    packed.insert("wg", packed_payload(WeightFormat::Q4_K, [n, k], 73));
    packed.insert("wu", packed_payload(WeightFormat::Q4_K, [n, k], 74));
    let x_t = HostTensor::f32(vec![1, 1, k], x_vec);
    let expected = eval_single_output(&g, &x_t, &dense, &packed);
    let actual = eval_single_output(program.graph(), &x_t, &dense, &packed);
    assert_bits_eq("metamorphic leading-1 reshape prologue", &expected, &actual);
}

#[test]
fn broadcast_free_indexed_packed_gemv_and_sibling_eliminate_broadcast_dispatch() {
    let backend = Backend::AmdGcn(AmdArch::gfx1151());
    let (experts, m, k, n) = (6usize, 8usize, 256usize, 128usize);

    for format in [WeightFormat::Q6_K, WeightFormat::E2m1Row32] {
        let desc = PackedWeight::try_new(format, [n, k]).unwrap();
        let gate_stack = make_stack(format, experts, [n, k], 101);
        let up_stack = make_stack(format, experts, [n, k], 202);
        let x_vec = f32_values(k, 303, 0.75);
        let ids_vec = vec![0i32, 3, 1, 5, 2, 4, 1, 0];

        // 1. Single PackedContraction(Indexed, PerRow).
        {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let x3 = b.reshape(x, vec![1, 1, k]).unwrap();
            let bc = b.broadcast(x3, vec![1, m, k]).unwrap();
            let flat = b.reshape(bc, vec![m, k]).unwrap();
            let out = packed_indexed_linear(
                &b,
                flat,
                ids,
                &PackedExpertStack {
                    stack: GATE_ID,
                    descriptor: desc,
                    experts,
                },
            )
            .unwrap();
            let g = b.finish(out).unwrap();

            let program = compile_exact(&g, backend);
            assert_eq!(
                dispatch_count(&program),
                1,
                "{format:?}: Broadcast([1,k,K]) -> Reshape([k,K]) -> PackedContraction(Indexed) must be 1 dispatch"
            );
            let (eqn, plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::PackedContraction { .. }))
                .unwrap();
            assert!(
                matches!(
                    program.kernel_choice(eqn),
                    KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(spec)))
                        if spec.broadcast_activation
                ),
                "{format:?}: expected broadcast_activation == true, got {:?}",
                program.kernel_choice(eqn)
            );
            assert!(
                program
                    .plans()
                    .iter()
                    .any(|p| matches!(p, Plan::View { strides, .. } if strides == &[0, 1])),
                "{format:?}: expected Plan::View with strides == [0, 1]"
            );

            let eval_fn = |graph: &Graph| {
                let mut bound = HashMap::new();
                for &id in graph.inputs() {
                    let meta = graph.meta(id);
                    if meta.slot_key().is_some() {
                        if graph.aval(id).dtype == DType::F32 {
                            bound.insert(
                                id,
                                Value::Host(HostTensor::f32(vec![1, k], x_vec.clone())),
                            );
                        } else {
                            bound
                                .insert(id, Value::Host(HostTensor::i32(vec![m], ids_vec.clone())));
                        }
                    } else if let Some(wref) = meta.weight() {
                        assert_eq!(wref.id(), GATE_ID);
                        bound.insert(
                            id,
                            Value::PackedStack(PackedStackComponentRef::new(
                                Arc::clone(&gate_stack),
                                wref.source().unwrap(),
                            )),
                        );
                    } else {
                        panic!("unexpected leaf {id:?}");
                    }
                }
                eval(graph, &bound, EvalOptions::default())
                    .unwrap()
                    .output
                    .into_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec()
            };
            let expected = eval_fn(&g);
            let actual = eval_fn(program.graph());
            assert_bits_eq("broadcast indexed single eval", &expected, &actual);

            // Execute the compiled KIR body over the single-row [1, K] activation buffer!
            let dispatch = plan.single().unwrap();
            let body = dispatch.body();
            body.verify().unwrap();
            let mut buffers = vec![Buffer::from_f32s(&x_vec), Buffer::from_i32s(&ids_vec)];
            for words in stacked_source_words(&gate_stack) {
                buffers.push(Buffer::from_u32s(&words));
            }
            buffers.push(Buffer::from_u32s(&dispatch.launch().meta));
            buffers.push(Buffer::from_f32s(&vec![0.0f32; m * n]));
            let last = buffers.len() - 1;
            run(
                body,
                workgroups_covering(body, dispatch.launch().grid[0] as usize),
                &mut buffers,
            )
            .expect("broadcast indexed KIR interp must succeed");
            let got = buffers[last].to_f32s().unwrap();
            assert_within_tol(
                "broadcast indexed KIR interp",
                &expected,
                &got,
                program.numerics_class(),
            );
        }

        // 2. SiblingContraction(PackedIndexed, Combined, SwiGLU).
        {
            let b = Builder::for_tests();
            let x = b
                .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
                .unwrap();
            let ids = b
                .slot_named_ranged(
                    Slot::Activation,
                    "ids",
                    TensorType::new(vec![m], DType::I32),
                    IndexRange::below(experts).unwrap(),
                )
                .unwrap();
            let x3 = b.reshape(x, vec![1, 1, k]).unwrap();
            let bc = b.broadcast(x3, vec![1, m, k]).unwrap();
            let flat = b.reshape(bc, vec![m, k]).unwrap();
            let gate = packed_indexed_linear(
                &b,
                flat,
                ids,
                &PackedExpertStack {
                    stack: GATE_ID,
                    descriptor: desc,
                    experts,
                },
            )
            .unwrap();
            let up = packed_indexed_linear(
                &b,
                flat,
                ids,
                &PackedExpertStack {
                    stack: UP_ID,
                    descriptor: desc,
                    experts,
                },
            )
            .unwrap();
            let out = ops::swiglu(&b, gate, up).unwrap();
            let g = b.finish(out).unwrap();

            let program = compile_exact(&g, backend);
            assert_eq!(
                dispatch_count(&program),
                1,
                "{format:?}: Broadcast([1,k,K]) -> Reshape([k,K]) -> Sibling(PackedIndexed) must be 1 dispatch"
            );
            let (eqn, plan) = program
                .planned()
                .find(|(e, _)| matches!(e.op, OpKind::SiblingContraction { .. }))
                .unwrap();
            assert!(
                matches!(
                    program.kernel_choice(eqn),
                    KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec)))
                        if matches!(
                            spec.weights,
                            SiblingGemvWeights::PackedIndexed {
                                broadcast_activation: true,
                                ..
                            }
                        )
                ),
                "{format:?}: expected SiblingGemv PackedIndexed broadcast_activation == true, got {:?}",
                program.kernel_choice(eqn)
            );
            assert!(
                program
                    .plans()
                    .iter()
                    .any(|p| matches!(p, Plan::View { strides, .. } if strides == &[0, 1])),
                "{format:?}: expected Plan::View with strides == [0, 1]"
            );

            let eval_fn = |graph: &Graph| {
                let mut bound = HashMap::new();
                for &id in graph.inputs() {
                    let meta = graph.meta(id);
                    if meta.slot_key().is_some() {
                        if graph.aval(id).dtype == DType::F32 {
                            bound.insert(
                                id,
                                Value::Host(HostTensor::f32(vec![1, k], x_vec.clone())),
                            );
                        } else {
                            bound
                                .insert(id, Value::Host(HostTensor::i32(vec![m], ids_vec.clone())));
                        }
                    } else if let Some(wref) = meta.weight() {
                        let stack = if wref.id() == GATE_ID {
                            &gate_stack
                        } else if wref.id() == UP_ID {
                            &up_stack
                        } else {
                            panic!("unexpected weight {wref:?}");
                        };
                        bound.insert(
                            id,
                            Value::PackedStack(PackedStackComponentRef::new(
                                Arc::clone(stack),
                                wref.source().unwrap(),
                            )),
                        );
                    } else {
                        panic!("unexpected leaf {id:?}");
                    }
                }
                eval(graph, &bound, EvalOptions::default())
                    .unwrap()
                    .output
                    .into_host()
                    .unwrap()
                    .as_f32()
                    .unwrap()
                    .to_vec()
            };
            let expected = eval_fn(&g);
            let actual = eval_fn(program.graph());
            assert_bits_eq("broadcast indexed sibling eval", &expected, &actual);

            let dispatch = plan.single().unwrap();
            let body = dispatch.body();
            body.verify().unwrap();
            let mut buffers = vec![Buffer::from_f32s(&x_vec)];
            for words in stacked_source_words(&gate_stack) {
                buffers.push(Buffer::from_u32s(&words));
            }
            for words in stacked_source_words(&up_stack) {
                buffers.push(Buffer::from_u32s(&words));
            }
            buffers.push(Buffer::from_i32s(&ids_vec));
            buffers.push(Buffer::from_u32s(&dispatch.launch().meta));
            buffers.push(Buffer::from_f32s(&vec![0.0f32; m * n]));
            let last = buffers.len() - 1;
            run(
                body,
                workgroups_covering(body, dispatch.launch().grid[0] as usize),
                &mut buffers,
            )
            .expect("broadcast indexed sibling KIR interp must succeed");
            let got = buffers[last].to_f32s().unwrap();
            assert_within_tol(
                "broadcast indexed sibling KIR interp",
                &expected,
                &got,
                program.numerics_class(),
            );
        }
    }
}

#[test]
fn prologue_kernels_with_bf16_norm_weights_compile_on_all_four_backends() {
    let (k, n) = (256usize, 128usize);
    let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();

    let dense_graph = {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = trace_dense_proj(&b, normed, "w", n, k);
        b.finish(out).unwrap()
    };
    let packed_graph = {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let out = packed_linear(&b, normed, "w", desc, None, None).unwrap();
        b.finish(out).unwrap()
    };
    let separate_sibling_graph = {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let q = packed_linear(&b, normed, "wq", desc, None, None).unwrap();
        let kk = packed_linear(&b, normed, "wk", desc, None, None).unwrap();
        finish_multi(b, &[q, kk])
    };
    let combined_sibling_graph = {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, k]))
            .unwrap();
        let normed = trace_rmsnorm(&b, x, "norm.w", k);
        let gate = packed_linear(&b, normed, "wg", desc, None, None).unwrap();
        let up = packed_linear(&b, normed, "wu", desc, None, None).unwrap();
        let out = ops::swiglu(&b, gate, up).unwrap();
        b.finish(out).unwrap()
    };

    let graphs = [
        ("dense", &dense_graph),
        ("packed", &packed_graph),
        ("sibling_separate", &separate_sibling_graph),
        ("sibling_combined", &combined_sibling_graph),
    ];
    let targets = [
        (
            "amdgcn_gfx1151",
            Backend::AmdGcn(AmdArch::gfx1151()),
            default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
        ),
        (
            "spirv_vulkan",
            Backend::SpirvVulkan,
            default_caps_for(Backend::SpirvVulkan),
        ),
        ("spirv_wgpu", Backend::SpirvVulkan, wgpu_rdna3_igpu()),
        ("nvptx", Backend::Nvptx, default_caps_for(Backend::Nvptx)),
    ];
    let tmp_dir =
        std::env::temp_dir().join(format!("poot_prologue_codegen_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    for (target_name, backend, caps) in targets {
        for (label, g) in &graphs {
            let program = compile_exact_with_caps(g, backend, caps);
            assert_eq!(
                dispatch_count(&program),
                1,
                "{target_name} {label}: expected 1 fused prologue dispatch"
            );
            assert!(
                program.graph().eqns().iter().any(|e| has_prologue(&e.op)),
                "{target_name} {label}: expected prologue on contraction"
            );
            let (_, plan) = program
                .planned()
                .find(|(e, _)| has_prologue(&e.op))
                .unwrap();
            let dispatch = plan.single().unwrap();
            let body = dispatch.body();
            body.verify()
                .unwrap_or_else(|e| panic!("{target_name} {label}: KIR verify failed: {e}"));
            let out_path = tmp_dir.join(format!("{label}_{target_name}.bin"));
            codegen_compile(body, CodegenTarget::from(backend), &out_path).unwrap_or_else(|e| {
                panic!("{target_name} {label}: codegen compile failed: {e}");
            });
            let meta = std::fs::metadata(&out_path).unwrap();
            assert!(
                meta.len() > 0,
                "{target_name} {label}: codegen produced empty artifact"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
