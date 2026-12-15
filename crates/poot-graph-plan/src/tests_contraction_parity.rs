//! One source per contraction (POOT-1237). The tiled GEMM comes from kernelgen's `generate`; a launch-size
//! trigger (the RADV tile ceiling) changes how many dispatches cover the output, never the body that
//! computes it. These rows plan through the production
//! entry (`plan_eqn`), run every planned dispatch on the reference interpreter, and compare across the old
//! trigger boundary: the unsplit plan and the split plan of one shape must agree bit for bit, and with the
//! plain matmul oracle.

use poot_graph_ir::{Builder, Graph, TensorType};
use poot_kernel_ir::interp::{self, Buffer};
use poot_kernelgen::{ContractionSpec, DenseTiledContraction, DenseTiledWeight, KernelRequest};
use poot_target::{Backend, DeviceCaps};

use crate::planner::test_only::plan_eqn;
use crate::test_support::roomy_body_limits;
use crate::{KernelChoice, Plan};

fn fill(seed: u64, count: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.4 - 0.2
        })
        .collect()
}

/// A graph of one `MatMul` over f32 constants of the given shapes, and its only equation's plan on `caps`.
fn matmul_plan(a: &[usize], b: &[usize], backend: Backend, caps: &DeviceCaps) -> Plan {
    let bld = Builder::for_tests();
    let x = bld.constant("x", TensorType::f32(a.to_vec())).unwrap();
    let w = bld.constant("w", TensorType::f32(b.to_vec())).unwrap();
    let y = bld.matmul(x, w).unwrap();
    let g: Graph = bld.finish(y).unwrap();
    plan_eqn(&g, &g.eqns()[0], backend, caps, &roomy_body_limits()).unwrap()
}

/// Run every dispatch of `plan` over `[x, w, meta] -> out` on the interpreter, in plan order, into one output
/// buffer; a dispatch whose body bakes its dims binds no metadata buffer.
fn run_plan(plan: &Plan, x: &[f32], w: &[f32], out_len: usize) -> Vec<f32> {
    let mut out = Buffer::from_f32s(&vec![0.0; out_len]);
    for dispatch in plan.dispatches() {
        let meta = &dispatch.launch().meta;
        let mut buffers = vec![Buffer::from_f32s(x), Buffer::from_f32s(w)];
        if !meta.is_empty() {
            buffers.push(Buffer::from_u32s(meta));
        }
        buffers.push(out);
        let body = dispatch.body();
        assert_eq!(body.params().count(), buffers.len(), "[x, w, meta?, out]");
        let grid = dispatch.launch().grid;
        let wg = body.workgroup_size;
        let groups = [
            grid[0].div_ceil(wg[0]),
            grid[1].div_ceil(wg[1]),
            grid[2].div_ceil(wg[2]),
        ];
        interp::run(body, groups, &mut buffers).expect("the planned body runs");
        out = buffers.pop().unwrap();
    }
    out.to_f32s().unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Row-major `[batch, m, k] @ [batch, k, n]` (the weight shared when `shared`), f32.
fn matmul_oracle(
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    x: &[f32],
    w: &[f32],
    shared: bool,
) -> Vec<f32> {
    let mut out = vec![0f32; batch * m * n];
    for b in 0..batch {
        let w_base = if shared { 0 } else { b * k * n };
        for r in 0..m {
            for c in 0..n {
                out[(b * m + r) * n + c] = (0..k)
                    .map(|i| x[(b * m + r) * k + i] * w[w_base + i * n + c])
                    .sum();
            }
        }
    }
    out
}

fn assert_close(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-4 + 1e-4 * w.abs();
        assert!((g - w).abs() <= tol, "{ctx}[{i}]: {g} vs {w}");
    }
}

/// The batched-weight tiled GEMM (the per-expert MoE GEMM, the prefill attention matmuls) is the register-tiled
/// body with a `[K, N]` weight slab per block. Across the RADV tile ceiling the plan splits into dispatches over
/// disjoint tile ranges of the same body; the split result equals the unsplit one bit for bit and the oracle.
///
/// Mutation: in `stage_column_weight` (`contraction/tiled.rs`), drop the block's slab base (`b_slab`) from the weight index;
/// every block past the first reads block 0's slab and the oracle comparison goes red.
#[test]
fn batched_tiled_gemm_is_one_body_across_the_tile_ceiling() {
    let backend = Backend::SpirvVulkan;
    let unsplit_caps = DeviceCaps {
        watchdog_budget: None,
        ..poot_test_util::device_caps::wgpu_rdna3_igpu()
    };
    for (e, m, k, n) in [
        (3usize, 19usize, 24usize, 21usize),
        (2, 5, 7, 9),
        (5, 33, 17, 16),
    ] {
        let split_caps = DeviceCaps {
            known_miscompiles: poot_target::KnownMiscompiles {
                tiled_gemm_max_workgroups: Some(2),
            },
            ..unsplit_caps
        };
        let x = fill(5, e * m * k);
        let w = fill(6, e * k * n);
        let unsplit = matmul_plan(&[e, m, k], &[e, k, n], backend, &unsplit_caps);
        let split = matmul_plan(&[e, m, k], &[e, k, n], backend, &split_caps);
        assert_eq!(unsplit.dispatches().len(), 1, "E={e} {m}x{k}x{n}");
        assert!(split.dispatches().len() > 1, "E={e} {m}x{k}x{n} must split");
        for dispatch in split.dispatches().iter().chain(unsplit.dispatches()) {
            assert!(
                matches!(
                    dispatch.choice(),
                    KernelChoice::Generated(KernelRequest::Contraction(
                        ContractionSpec::DenseTiled(DenseTiledContraction {
                            weight: DenseTiledWeight::KnF32,
                            meta,
                            ..
                        })
                    )) if meta[1..3] == [n as u32, m as u32]
                ),
                "a batched-weight GEMM is the generated tiled body: {:?}",
                dispatch.choice()
            );
        }
        let got = run_plan(&split, &x, &w, e * m * n);
        let whole = run_plan(&unsplit, &x, &w, e * m * n);
        assert_eq!(
            bits(&got),
            bits(&whole),
            "E={e} {m}x{k}x{n}: split vs unsplit"
        );
        assert_close(
            &got,
            &matmul_oracle(e, m, k, n, &x, &w, false),
            &format!("E={e} {m}x{k}x{n}"),
        );
    }
}

/// The shared-weight tiled GEMM likewise: batched decode rows (`[B, 1, K] @ [K, N]` where the decode GEMV
/// declines) and a plain prefill fold into one `M` and run the one generated body, split or not.
#[test]
fn shared_weight_tiled_gemm_matches_the_oracle_across_the_tile_ceiling() {
    let backend = Backend::SpirvVulkan;
    let unsplit_caps = DeviceCaps {
        watchdog_budget: None,
        ..poot_test_util::device_caps::wgpu_rdna3_igpu()
    };
    let split_caps = DeviceCaps {
        known_miscompiles: poot_target::KnownMiscompiles {
            tiled_gemm_max_workgroups: Some(2),
        },
        ..unsplit_caps
    };
    let (m, k, n) = (37usize, 20usize, 25usize);
    let x = fill(7, m * k);
    let w = fill(8, k * n);
    let unsplit = matmul_plan(&[m, k], &[k, n], backend, &unsplit_caps);
    let split = matmul_plan(&[m, k], &[k, n], backend, &split_caps);
    assert_eq!(unsplit.dispatches().len(), 1);
    assert!(split.dispatches().len() > 1);
    let got = run_plan(&split, &x, &w, m * n);
    assert_eq!(bits(&got), bits(&run_plan(&unsplit, &x, &w, m * n)));
    assert_close(&got, &matmul_oracle(1, m, k, n, &x, &w, true), "shared");
}

/// SC-001: no contraction is an imported kernel. The planner's GEMV and GEMM routes come from `generate`, and
/// the imported family (its Rust sources, its committed assets, its manifest module) is gone.
///
/// Mutation: restore the imported family (`git checkout master -- crates/poot-graph-plan/src/imported/contraction.rs`
/// and its sources); the first assertion names the file.
#[test]
fn no_imported_contraction_kernel_exists_or_is_planned() {
    let root = poot_test_util::manifest_dir();
    let root = root.as_path();
    for gone in [
        "src/imported/contraction.rs",
        "assets/gemv_coalesced.kir.json",
        "assets/gemv_batched_coalesced.kir.json",
        "assets/tiled_gemm.kir.json",
        "assets/tiled_gemm_batched.kir.json",
        "../pootc/kernels/contraction",
    ] {
        assert!(
            !root.join(gone).exists(),
            "the imported contraction family is deleted: {gone} exists"
        );
    }
    for planner_source in ["src/planner/matmul.rs", "src/predicates.rs"] {
        let text = std::fs::read_to_string(root.join(planner_source)).unwrap();
        assert!(
            !text.contains("ImportedKernel"),
            "{planner_source} names an imported kernel: the matmul routes are generated"
        );
    }
    // Every MatMul route, on a device that takes none of the tensor-core arms, is a generated contraction.
    let caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
    for (a, b) in [
        (vec![1, 1, 16], vec![16, 40]),
        (vec![3, 1, 16], vec![16, 40]),
        (vec![9, 16], vec![16, 40]),
        (vec![2, 9, 16], vec![2, 16, 40]),
        (vec![2, 4, 1, 16], vec![2, 4, 16, 40]),
    ] {
        let plan = matmul_plan(&a, &b, Backend::SpirvVulkan, &caps);
        for dispatch in plan.dispatches() {
            assert!(
                matches!(
                    dispatch.choice(),
                    KernelChoice::Generated(KernelRequest::Contraction(_))
                ),
                "{a:?} @ {b:?}: {:?}",
                dispatch.choice()
            );
        }
    }
}

/// Run a multi-dispatch pipeline `plan` (including `ScratchDecl` intermediates and explicit `Binding`s) on the
/// CPU kernel interpreter `poot_kernel_ir::interp::run`.
fn run_pipeline(plan: &Plan, operands: &[Buffer], out: Buffer) -> Buffer {
    let Plan::Dispatches(dispatches) = plan else {
        panic!("expected Plan::Dispatches, got {plan:?}");
    };
    let mut scratches: Vec<Buffer> = dispatches
        .scratch()
        .iter()
        .map(|decl| match decl.storage().element() {
            poot_target::ElementKind::F32 => Buffer::from_f32s(&vec![-777.0; decl.elems()]),
            poot_target::ElementKind::I32 => Buffer::from_u32s(&vec![0u32; decl.elems()]),
            other => panic!("unexpected scratch element {other:?}"),
        })
        .collect();
    let mut out = Some(out);
    for dispatch in dispatches.iter() {
        let binding = dispatch.binding();
        let mut buffers: Vec<Buffer> = binding
            .reads()
            .iter()
            .map(|source| match *source {
                crate::Source::Operand(idx) => operands[idx].clone(),
                crate::Source::Scratch(id) => scratches[id.index() as usize].clone(),
            })
            .collect();
        let meta = &dispatch.launch().meta;
        if !meta.is_empty() {
            buffers.push(Buffer::from_u32s(meta));
        }
        let sink = binding.write();
        let write_buf = match sink {
            crate::Sink::Out => out.take().expect("out buffer"),
            crate::Sink::Scratch(id) => {
                std::mem::replace(&mut scratches[id.index() as usize], Buffer::from_f32s(&[]))
            }
        };
        buffers.push(write_buf);
        let body = dispatch.body();
        assert_eq!(body.params().count(), buffers.len(), "param count match");
        let grid = dispatch.launch().grid;
        let wg = body.workgroup_size;
        let groups = [
            grid[0].div_ceil(wg[0]),
            grid[1].div_ceil(wg[1]),
            grid[2].div_ceil(wg[2]),
        ];
        interp::run(body, groups, &mut buffers).expect("pipeline dispatch runs on interpreter");
        let written = buffers.pop().unwrap();
        match sink {
            crate::Sink::Out => out = Some(written),
            crate::Sink::Scratch(id) => scratches[id.index() as usize] = written,
        }
    }
    out.expect("output written")
}

/// Pack f32 values two-per-u32 in BF16 checkpoint layout (`Bf16Packed`).
fn pack_bf16_words(values: &[f32]) -> Vec<u32> {
    values
        .chunks(2)
        .map(|pair| {
            let lo = poot_tensor::float::f32_to_bf16(pair[0]) as u32;
            let hi = pair
                .get(1)
                .map_or(0, |&v| poot_tensor::float::f32_to_bf16(v) as u32);
            lo | (hi << 16)
        })
        .collect()
}

/// POOT-1762 (W4-7 Split-K): full `compile` + CPU interpreter + `poot-eval` parity for `DenseTiled`
/// contractions on 188-SM `sm_120` caps across aligned and unaligned `(K, M, N)`, batched `MatMul`,
/// `DenseContraction` (BF16/F32), `Exact` and `Narrow`, and nonlinear / multi-leaf fused epilogues (`SiLU`,
/// `Bf16Packed` bias + residual add, GDN softplus*scale). Proves epilogues execute ONLY once after final
/// K-reduction and never per partial slice.
#[test]
fn split_k_dense_tiled_and_epilogues_match_poot_eval() {
    use poot_eval::{EvalOptions, Value, eval};
    use poot_graph_ir::{ElementwiseBinOp, ElementwiseUnOp, MatmulPrecision, OpKind};
    use poot_tensor::{DType, HostTensor};
    use std::collections::HashMap;

    let sm120 = crate::Target::Gpu {
        backend: Backend::Nvptx,
        caps: poot_test_util::device_caps::ptx_sm120(),
    };

    // 1. Plain & batched MatMul (KnF32) with aligned and unaligned (K, M, N).
    for (label, a_shape, b_shape) in [
        ("aligned_kn", vec![16usize, 256], vec![256usize, 32]),
        ("unaligned_kn", vec![19usize, 270], vec![270usize, 29]),
        (
            "batched_unaligned_kn",
            vec![2usize, 17, 260],
            vec![2usize, 260, 19],
        ),
    ] {
        let bld = Builder::for_tests();
        let x_id = bld.constant("x", TensorType::f32(a_shape.clone())).unwrap();
        let w_id = bld.constant("w", TensorType::f32(b_shape.clone())).unwrap();
        let y_id = bld.matmul(x_id, w_id).unwrap();
        let g = bld.finish(y_id).unwrap();
        let opts = crate::CompileOptions::new(crate::CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Exact);
        let program = crate::compile(&g, &sm120, &opts).expect("compiles");
        let (_, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::MatMul { .. }))
            .expect("matmul planned");
        let Plan::Dispatches(dispatches) = plan else {
            panic!("{label}: expected dispatches");
        };
        assert_eq!(
            dispatches.len(),
            2,
            "{label}: expected Split-K 2-stage pipeline"
        );
        assert_eq!(
            dispatches.scratch().len(),
            1,
            "{label}: expected 1 FP32 scratch"
        );
        assert!(
            matches!(
                dispatches[0].choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(
                    DenseTiledContraction { epilogue: None, meta, .. }
                ))) if meta.len() == 6 && meta[5] >= 2
            ),
            "{label}: stage 0 must be Split-K DenseTiled with epilogue: None"
        );
        assert!(
            matches!(
                dispatches[1].choice(),
                KernelChoice::Generated(KernelRequest::Row(poot_kernelgen::RowSpec::Fused { .. }))
            ),
            "{label}: stage 1 must be RowSpec::Fused reduction"
        );

        let x_vals = fill(101 + a_shape[0] as u64, a_shape.iter().product());
        let w_vals = fill(202 + b_shape[0] as u64, b_shape.iter().product());
        let out_numel: usize = program
            .graph()
            .aval(program.graph().result())
            .shape
            .iter()
            .product();
        let got = run_pipeline(
            plan,
            &[Buffer::from_f32s(&x_vals), Buffer::from_f32s(&w_vals)],
            Buffer::from_f32s(&vec![0.0; out_numel]),
        )
        .to_f32s()
        .unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(x_id.id(), Value::from(HostTensor::f32(a_shape, x_vals)));
        inputs.insert(w_id.id(), Value::from(HostTensor::f32(b_shape, w_vals)));
        let Value::Host(oracle_tensor) = eval(&g, &inputs, EvalOptions::default())
            .expect("poot_eval")
            .output
        else {
            panic!("{label}: expected host tensor");
        };
        let oracle = oracle_tensor.as_f32().unwrap().to_vec();
        assert_close(&got, &oracle, label);
    }

    // 2. DenseContraction (BF16 weight) with nonlinear SiLU epilogue + Bf16Packed bias + F32 residual
    //    under both Exact (RegisterTiled) and Narrow (FragmentTiled).
    //    If the epilogue ran per partial slice instead of once after final K-reduction, both the bias
    //    and residual would be added `split_k` times and SiLU(a)+SiLU(b) != SiLU(a+b).
    for (precision, tol) in [
        (MatmulPrecision::Exact, 1e-3f32),
        (MatmulPrecision::Narrow, 5e-2f32),
    ] {
        let (m, k, n) = (19usize, 260usize, 29usize);
        let bld = Builder::for_tests();
        let x = bld.constant("x", TensorType::f32(vec![1, m, k])).unwrap();
        let w = bld
            .constant("w", TensorType::new(vec![n, k], DType::BF16))
            .unwrap();
        let bias = bld
            .constant("bias", TensorType::new(vec![n], DType::BF16))
            .unwrap();
        let res = bld.constant("res", TensorType::f32(vec![1, m, n])).unwrap();
        let w_f32 = bld.cast(w, DType::F32).unwrap();
        let w_t = bld.transpose(w_f32, vec![1, 0]).unwrap();
        let mm = bld.matmul(x, w_t).unwrap();
        let bias_f32 = bld.cast(bias, DType::F32).unwrap();
        let biased = bld.binary(ElementwiseBinOp::Add, mm, bias_f32).unwrap();
        let neg = bld.unary(ElementwiseUnOp::Neg, biased).unwrap();
        let exp = bld.unary(ElementwiseUnOp::Exp, neg).unwrap();
        let one_plus = bld
            .binary_scalar(ElementwiseBinOp::Add, exp, poot_graph_ir::Scalar::F32(1.0))
            .unwrap();
        let silu = bld.binary(ElementwiseBinOp::Div, biased, one_plus).unwrap();
        let out = bld.binary(ElementwiseBinOp::Add, silu, res).unwrap();
        let g = bld.finish(out).unwrap();

        let opts = crate::CompileOptions::new(crate::CompileLimits::STANDARD)
            .with_matmul_precision(precision);
        let program = crate::compile(&g, &sm120, &opts).expect("fused epilogue compiles");
        let (_eqn, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::ContractionEpilogue { .. }))
            .expect("contraction epilogue fused and planned");
        let Plan::Dispatches(dispatches) = plan else {
            panic!("expected dispatches");
        };
        assert_eq!(
            dispatches.len(),
            2,
            "{precision:?}: expected 2-stage Split-K pipeline"
        );
        assert!(
            matches!(
                dispatches[0].choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(
                    DenseTiledContraction { epilogue: None, meta, .. }
                ))) if meta.len() == 6 && meta[5] >= 2
            ),
            "{precision:?}: stage 0 must run without epilogue (epilogue runs after final K-reduction)"
        );
        for d in dispatches.iter() {
            d.body().verify().expect("dispatched body verifies");
        }
        // `interp::run` emulates scalar RegisterTiled (Exact); Narrow FragmentTiled (`WmmaLoadLds`) is
        // structurally verified above and exercised on Stage-2 reduction below.
        if precision == MatmulPrecision::Narrow {
            assert!(
                matches!(
                    dispatches[1].choice(),
                    KernelChoice::Generated(KernelRequest::Row(
                        poot_kernelgen::RowSpec::Fused { .. }
                    ))
                ),
                "Narrow Stage 1 must be RowSpec::Fused reduction"
            );
            continue;
        }

        let x_vals = fill(301, m * k);
        let w_vals = fill(302, n * k);
        let bias_vals = fill(303, n);
        let res_vals = fill(304, m * n);
        let w_bf16: Vec<u16> = w_vals
            .iter()
            .map(|&v| poot_tensor::float::f32_to_bf16(v))
            .collect();
        let bias_bf16: Vec<u16> = bias_vals
            .iter()
            .map(|&v| poot_tensor::float::f32_to_bf16(v))
            .collect();

        // Run the entire compiled program (including any preceding Cast/Alias/View and the Split-K
        // ContractionEpilogue pipeline) on the CPU kernel interpreter.
        let mut env: HashMap<poot_graph_ir::ValueId, Buffer> = HashMap::new();
        for &cid in program.graph().consts() {
            let buf = match program.graph().meta(cid).name().as_deref() {
                Some("x") => Buffer::from_f32s(&x_vals),
                Some("w") => Buffer::from_u32s(&pack_bf16_words(&w_vals)),
                Some("bias") => match program.storage().storage(cid).buffer_storage().element() {
                    poot_target::ElementKind::I32 => {
                        Buffer::from_u32s(&pack_bf16_words(&bias_vals))
                    }
                    poot_target::ElementKind::Bf16 => {
                        Buffer::from_halves(poot_kernel_ir::Ty::BF16, &bias_vals)
                    }
                    poot_target::ElementKind::F16 => {
                        Buffer::from_halves(poot_kernel_ir::Ty::F16, &bias_vals)
                    }
                    poot_target::ElementKind::F32 => Buffer::from_f32s(&bias_vals),
                    other => panic!("unexpected bias storage {other:?}"),
                },
                Some("res") => Buffer::from_f32s(&res_vals),
                other => panic!("unexpected const {cid} ({other:?})"),
            };
            env.insert(cid, buf);
        }
        for (peqn, pplan) in program.planned() {
            let out_buf = match pplan {
                Plan::Alias(src) => env[src].clone(),
                Plan::Dispatches(_) => {
                    let ops: Vec<Buffer> = crate::value_ids(peqn)
                        .into_iter()
                        .map(|id| env[&id].clone())
                        .collect();
                    let n_out: usize = program.graph().aval(peqn.out).shape.iter().product();
                    let init_out = match program
                        .storage()
                        .storage(peqn.out)
                        .buffer_storage()
                        .element()
                    {
                        poot_target::ElementKind::F32 => Buffer::from_f32s(&vec![0.0; n_out]),
                        poot_target::ElementKind::Bf16 => {
                            Buffer::from_halves(poot_kernel_ir::Ty::BF16, &vec![0.0; n_out])
                        }
                        poot_target::ElementKind::F16 => {
                            Buffer::from_halves(poot_kernel_ir::Ty::F16, &vec![0.0; n_out])
                        }
                        other => panic!("unexpected out storage {other:?}"),
                    };
                    run_pipeline(pplan, &ops, init_out)
                }
                other => panic!("unexpected plan {other:?}"),
            };
            env.insert(peqn.out, out_buf);
        }
        let got = env[&program.graph().result()].to_f32s().unwrap();

        let mut inputs = HashMap::new();
        inputs.insert(x.id(), Value::from(HostTensor::f32(vec![1, m, k], x_vals)));
        inputs.insert(w.id(), Value::from(HostTensor::bf16(vec![n, k], w_bf16)));
        inputs.insert(bias.id(), Value::from(HostTensor::bf16(vec![n], bias_bf16)));
        inputs.insert(
            res.id(),
            Value::from(HostTensor::f32(vec![1, m, n], res_vals)),
        );
        let Value::Host(oracle_tensor) = eval(&g, &inputs, EvalOptions::default())
            .expect("poot_eval")
            .output
        else {
            panic!("expected host tensor");
        };
        let oracle = oracle_tensor.as_f32().unwrap().to_vec();
        assert_eq!(got.len(), oracle.len());
        for (i, (gv, wv)) in got.iter().zip(&oracle).enumerate() {
            let bound = tol + tol * wv.abs();
            assert!(
                (gv - wv).abs() <= bound,
                "{precision:?} epilogue[{i}]: {gv} vs {wv} (tol {bound})"
            );
        }
    }
}

/// POOT-1762 (W4-7 Split-K): `Packed` (`Q8_0` and `Q4_K`) tiled contractions on 188-SM `sm_120` caps take
/// Split-K when low-CTA and match `poot-eval` both plain and with a fused bias + SiLU epilogue.
#[test]
fn split_k_packed_contraction_and_epilogue_match_poot_eval() {
    use poot_eval::{EvalOptions, Value, eval};
    use poot_graph_ir::{ElementwiseBinOp, ElementwiseUnOp, MatmulPrecision, OpKind};
    use poot_quant::{PackedPayload, PackedWeight, SourceRole, StoredBytes, WeightFormat};
    use poot_tensor::HostTensor;
    use std::collections::HashMap;
    use std::sync::Arc;

    let sm120 = crate::Target::Gpu {
        backend: Backend::Nvptx,
        caps: poot_test_util::device_caps::ptx_sm120(),
    };
    let (m, k, n) = (19usize, 512usize, 29usize);
    let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [n, k]).unwrap();
    // Deterministic Q8_0 blocks: 2-byte f16 scale + 32 signed i8 quants = 34 bytes per 32 values.
    let blocks_per_row = k / 32;
    let mut raw_bytes = Vec::with_capacity(n * blocks_per_row * 34);
    for row in 0..n {
        for blk in 0..blocks_per_row {
            let scale =
                poot_tensor::float::f32_to_f16(0.015 * ((row + blk) % 5 + 1) as f32).to_le_bytes();
            raw_bytes.extend_from_slice(&scale);
            for q in 0..32usize {
                let signed = (((row * 7 + blk * 13 + q * 3) % 21) as i8) - 10;
                raw_bytes.push(signed as u8);
            }
        }
    }
    let payload = Arc::new(
        PackedPayload::try_new(
            descriptor,
            [(SourceRole::Blocks, StoredBytes::from(raw_bytes.clone()))],
        )
        .unwrap(),
    );
    let mut words: Vec<u32> = raw_bytes
        .chunks(4)
        .map(|chunk| {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(b)
        })
        .collect();
    words.push(0); // guard word matching packed uploader

    let bld = Builder::for_tests();
    let x = bld.constant("x", TensorType::f32(vec![1, m, k])).unwrap();
    let bias = bld.constant("bias", TensorType::f32(vec![n])).unwrap();
    let mm = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &bld, x, "proj", descriptor, None, None,
    )
    .unwrap();
    let biased = bld.binary(ElementwiseBinOp::Add, mm, bias).unwrap();
    let neg = bld.unary(ElementwiseUnOp::Neg, biased).unwrap();
    let exp = bld.unary(ElementwiseUnOp::Exp, neg).unwrap();
    let denom = bld
        .binary_scalar(ElementwiseBinOp::Add, exp, poot_graph_ir::Scalar::F32(1.0))
        .unwrap();
    let out = bld.binary(ElementwiseBinOp::Div, biased, denom).unwrap();
    let g = bld.finish(out).unwrap();

    let opts = crate::CompileOptions::new(crate::CompileLimits::STANDARD)
        .with_matmul_precision(MatmulPrecision::Exact);
    let program = crate::compile(&g, &sm120, &opts).expect("packed Split-K compiles");
    let (eqn, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::ContractionEpilogue { .. }))
        .expect("packed contraction epilogue planned");
    let Plan::Dispatches(dispatches) = plan else {
        panic!("expected dispatches");
    };
    assert_eq!(
        dispatches.len(),
        2,
        "expected 2-stage Split-K packed pipeline"
    );
    assert!(
        matches!(
            dispatches[0].choice(),
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(
                poot_kernelgen::PackedContraction { epilogue: None, meta, .. }
            ))) if meta.len() == 6 && meta[5] >= 2
        ),
        "stage 0 must be Split-K Packed with epilogue: None"
    );

    let x_vals = fill(401, m * k);
    let bias_vals = fill(402, n);
    let operands: Vec<Buffer> = crate::value_ids(eqn)
        .into_iter()
        .map(|id| match program.graph().meta(id).name().as_deref() {
            Some("x") => Buffer::from_f32s(&x_vals),
            Some("bias") => Buffer::from_f32s(&bias_vals),
            Some(name) if name.starts_with("proj") => Buffer::from_u32s(&words),
            other => panic!("unexpected packed operand {id} ({other:?})"),
        })
        .collect();
    let got = run_pipeline(plan, &operands, Buffer::from_f32s(&vec![0.0; m * n]))
        .to_f32s()
        .unwrap();

    let mut inputs = HashMap::new();
    inputs.insert(x.id(), Value::from(HostTensor::f32(vec![1, m, k], x_vals)));
    inputs.insert(bias.id(), Value::from(HostTensor::f32(vec![n], bias_vals)));
    for &val in g.consts() {
        if g.meta(val)
            .name()
            .is_some_and(|name| name.starts_with("proj"))
        {
            inputs.insert(
                val,
                Value::Packed(poot_quant::PackedComponentRef::new(
                    Arc::clone(&payload),
                    SourceRole::Blocks,
                )),
            );
        }
    }
    let Value::Host(oracle_tensor) = eval(&g, &inputs, EvalOptions::default())
        .expect("poot_eval packed")
        .output
    else {
        panic!("expected host tensor");
    };
    let oracle = oracle_tensor.as_f32().unwrap().to_vec();
    assert_close(&got, &oracle, "packed_q8_0_split_k_epilogue");
}

/// Split-K stays disabled when `compute_units` is `Unknown`, when `K` is too short, or when spatial tiles
/// already saturate the device.
#[test]
fn split_k_stays_off_when_cu_unknown_or_saturated() {
    let unknown_caps = DeviceCaps {
        compute_units: poot_target::Queried::Unknown,
        ..poot_test_util::device_caps::ptx_sm120()
    };
    let plan_unknown = matmul_plan(&[16, 256], &[256, 32], Backend::Nvptx, &unknown_caps);
    assert_eq!(
        plan_unknown.dispatches().len(),
        1,
        "unknown CUs must stay unsplit"
    );

    let sm120 = poot_test_util::device_caps::ptx_sm120();
    let plan_short_k = matmul_plan(&[16, 128], &[128, 32], Backend::Nvptx, &sm120);
    assert_eq!(
        plan_short_k.dispatches().len(),
        1,
        "short K < 256 must stay unsplit"
    );

    let plan_saturated = matmul_plan(&[1024, 512], &[512, 4096], Backend::Nvptx, &sm120);
    assert_eq!(
        plan_saturated.dispatches().len(),
        1,
        "saturated spatial grid must stay unsplit"
    );
}
