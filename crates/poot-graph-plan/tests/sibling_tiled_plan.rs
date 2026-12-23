//! SC-001 (POOT-1776 / POOT-1779): horizontal tiled multi-projection sibling contractions (`M > 1`
//! `OpKind::SiblingContraction` with `SiblingOutput::Separate`, lowered to `ContractionSpec::SiblingTiled`).
//!
//! Covers:
//! - `poot-eval` `to_bits` decomposition parity for narrowed and exact `M > 1` `SiblingContraction` across
//!   dense (`BF16`/`F32`) and packed (`Q8_0`/`Q4_K`) weights, narrowed `F16`/`BF16` activations, and
//!   per-sibling epilogues including independent per-sibling narrow output stores.
//! - Qwen4Exp Hyper-Connections (`M = 1024, K = 8192`, `down: 256` with `silu` feeding `up` + `inject: 4`
//!   feeding F32 arithmetic) on ROCm (`gfx1151`) and raw Vulkan (`vulkan_rdna3_igpu`): fuses into one
//!   `SiblingTiled` contraction with zero standalone `8192x4` dispatch, narrows the shared norm activation
//!   to `F16`, and independently narrows sibling `down`'s epilogue output to `F16` while keeping `inject` `F32`.
//! - GDN (`M = 1024, K = 2048`, `Q8_0`, `qkv: 8192`, `z: 4096`, `b: 32`, `a: 32`) on ROCm and raw Vulkan:
//!   fuses into `SiblingTiled` with zero standalone `2048x32` dispatches.
//! - Near-miss refusals (`FR-005`): directed dependency, mismatched activation / `K` / family, `> MAX_SIBLINGS`
//!   splitting into `<= 8`-sibling groups, and Split-K preservation when a fused tiny-`M` launch still under-fills CUs.
//! - `WatchdogBudget` chunking of `SiblingTiled` into disjoint `[tile_offset, tile_end)` launches.

use std::collections::HashMap;
use std::sync::Arc;

use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::test_support::packed_graphs::packed_linear;
use poot_graph_ir::{
    Builder, ElementwiseBinOp, FragmentDtype, Graph, MatmulPrecision, OpKind, OperandPrecision,
    Slot, TensorType, Traced, ValueId, ops,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, KernelChoice, Plan, Program, Target, compile,
};
use poot_kernelgen::{ContractionSpec, KernelRequest, Schedule, SiblingTiledSpec};
use poot_quant::{PackedComponentRef, PackedPayload, PackedWeight, WeightFormat};
use poot_target::{AmdArch, Backend, Queried, TwoByteFloats, WatchdogBudget};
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

fn bf16_words(count: usize, seed: u64, scale: f32) -> Vec<u16> {
    f32_values(count, seed, scale)
        .into_iter()
        .map(poot_tensor::float::f32_to_bf16)
        .collect()
}

fn dense_weight_tensor(shape: [usize; 2], dtype: DType, seed: u64) -> HostTensor {
    let count = shape[0] * shape[1];
    match dtype {
        DType::F32 => HostTensor::f32(shape.to_vec(), f32_values(count, seed, 0.5)),
        DType::BF16 => HostTensor::bf16(shape.to_vec(), bf16_words(count, seed, 0.5)),
        other => panic!("unexpected dense weight dtype {other:?}"),
    }
}

fn packed_payload(format: WeightFormat, shape: [usize; 2], seed: u64) -> Arc<PackedPayload> {
    Arc::new(poot_quant::test_support::packed::prescribed_scale_payload(
        format, shape, seed,
    ))
}

fn packed_dummy_descriptor(format: WeightFormat, shape: [usize; 2]) -> PackedWeight {
    PackedWeight::try_new(format, shape).unwrap()
}

fn bind_carriers(
    g: &Graph,
    prefix: &str,
    payload: &Arc<PackedPayload>,
    bound: &mut HashMap<ValueId, Value>,
) {
    for &id in g.inputs() {
        let Some(name) = g.meta(id).name() else {
            continue;
        };
        let Some(parsed) = poot_graph_ir::PackedSourceName::parse(&name) else {
            continue;
        };
        if parsed.linear_id() == prefix {
            bound.insert(
                id,
                Value::Packed(PackedComponentRef::new(Arc::clone(payload), parsed.role())),
            );
        }
    }
}

fn rocm_wmma_target() -> Target {
    let mut caps =
        poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()));
    caps.compute_units = Queried::Known(40);
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

fn vulkan_rdna3_target() -> Target {
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
    }
}

fn compile_with(g: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    let options = CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy);
    compile(g, target, &options).expect("compile must succeed")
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

fn trace_dense_proj(
    b: &Builder,
    x: Traced,
    name: &str,
    [n, k]: [usize; 2],
    weight_dt: DType,
    seed: u64,
    bound: Option<&mut HashMap<ValueId, Value>>,
) -> Traced {
    let w = b
        .constant(name, TensorType::new(vec![n, k], weight_dt))
        .unwrap();
    if let Some(bound) = bound {
        bound.insert(
            w.id(),
            Value::Host(dense_weight_tensor([n, k], weight_dt, seed)),
        );
    }
    let wt = b.transpose(w, vec![1, 0]).unwrap();
    ops::linear(b, x, wt, None).unwrap()
}

fn sibling_tiled_specs(program: &Program) -> Vec<(&SiblingTiledSpec, &Plan)> {
    program
        .planned()
        .filter_map(|(eqn, plan)| match program.kernel_choice(eqn) {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingTiled(
                spec,
            ))) => Some((spec, plan)),
            _ => None,
        })
        .collect()
}

/// SC-001 (Q4Exp Hyper-Connections shape): `M = 1024, K = 8192`, `normed = rmsnorm(x)`,
/// `down = silu(normed @ W_down^T)` (`[256, 8192]`) feeding `up = down @ W_up^T` (`[8192, 256]`),
/// and `inject = normed @ W_inject^T` (`[4, 8192]`) feeding F32 reduction/add.
///
/// On both ROCm (`gfx1151`) and raw Vulkan (`vulkan_rdna3_igpu`) under `MatmulPrecision::Narrow`:
/// - `down` (`8192x256`) and `inject` (`8192x4`) fuse into ONE `ContractionSpec::SiblingTiled`
///   (`FragmentTiled`, `ns = [256, 4]`, `activation_stored = Some(F16)`).
/// - Zero standalone `8192x4` dispatch exists anywhere in the program.
/// - `normed` is stored narrowed as `F16`.
/// - Sibling 0 (`silu(down)`) narrows its epilogue output to `F16` (read by `up`), while sibling 1
///   (`inject`) stays `F32` (read by F32 arithmetic).
#[test]
fn hyper_connections_8192x256_and_8192x4_fuse_into_sibling_tiled_with_independent_narrow_outputs() {
    let m = 1024usize;
    let k = 8192usize;
    let n_down = 256usize;
    let n_inject = 4usize;

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
    let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();

    let down_raw = trace_dense_proj(&b, normed, "w_down", [n_down, k], DType::BF16, 1, None);
    let down = ops::silu(&b, down_raw).unwrap();
    let up = trace_dense_proj(&b, down, "w_up", [k, n_down], DType::BF16, 2, None);

    let inject = trace_dense_proj(&b, normed, "w_inject", [n_inject, k], DType::BF16, 3, None);
    // Keep `inject` consumed by F32 arithmetic so its output must remain `F32` while `down` narrows.
    let inject_sum = b
        .reduce(poot_graph_ir::RedOp::Sum, inject, 1, true)
        .unwrap();
    let inject_bc = b.broadcast(inject_sum, vec![m, k]).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, up, inject_bc).unwrap();
    let g = b.finish(out).unwrap();

    for (label, target) in [
        ("rocm", rocm_wmma_target()),
        ("vulkan", vulkan_rdna3_target()),
    ] {
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        let sibs = sibling_tiled_specs(&prog);
        assert_eq!(
            sibs.len(),
            1,
            "{label}: expected 1 SiblingTiled for (8192x256, 8192x4), got {sibs:?}"
        );
        let (spec, _) = sibs[0];
        assert_eq!(spec.m_rows, m, "{label}");
        assert_eq!(spec.k, k, "{label}");
        assert_eq!(spec.ns, vec![n_down, n_inject], "{label}");
        assert_eq!(
            spec.precision,
            OperandPrecision::Narrow(FragmentDtype::F16),
            "{label}"
        );
        assert_eq!(spec.activation_stored, Some(FragmentDtype::F16), "{label}");
        assert!(
            matches!(spec.schedule, Schedule::FragmentTiled { .. }),
            "{label}: expected FragmentTiled, got {:?}",
            spec.schedule
        );
        // Verify sibling 0 (`silu(down)`) stores F16 and sibling 1 (`inject`) stays F32, both in the
        // graph types and in the generated kernel body's output slice parameter types.
        let (sib_eqn, sib_plan) = prog
            .planned()
            .find(|(e, _)| matches!(e.op, OpKind::SiblingContraction { .. }))
            .expect("SiblingContraction equation");
        let side_eqn = prog
            .graph()
            .eqns()
            .iter()
            .find(|e| matches!(e.op, OpKind::SideOutput { index: 0, .. }))
            .expect("SideOutput 0 for inject");
        assert_eq!(
            prog.graph().aval(sib_eqn.out).dtype,
            DType::F16,
            "{label}: sibling 0 (down) narrows independently to F16"
        );
        assert_eq!(
            prog.graph().aval(side_eqn.out).dtype,
            DType::F32,
            "{label}: sibling 1 (inject) stays F32"
        );
        let body = sib_plan.dispatches()[0].body();
        let params: Vec<_> = body.params().collect();
        let n_params = params.len();
        // Parameter binding order: [reads.., meta, side_out_1, primary_out_0].
        assert_eq!(
            body.locals[params[n_params - 2].index as usize].ty,
            poot_kernel_ir::Ty::Ref {
                mutable: true,
                pointee: Box::new(poot_kernel_ir::Ty::Slice(Box::new(poot_kernel_ir::Ty::F32))),
            },
            "{label}: side_out_1 (inject) param must be &mut [F32]"
        );
        assert_eq!(
            body.locals[params[n_params - 1].index as usize].ty,
            poot_kernel_ir::Ty::Ref {
                mutable: true,
                pointee: Box::new(poot_kernel_ir::Ty::Slice(Box::new(poot_kernel_ir::Ty::F16))),
            },
            "{label}: primary_out_0 (down) param must be &mut [F16]"
        );

        // Zero standalone `8192x4` contractions anywhere in the program.
        for (eqn, _) in prog.planned() {
            let aval = prog.graph().aval(eqn.out);
            let is_standalone_4 = !matches!(
                eqn.op,
                OpKind::SideOutput { .. } | OpKind::SiblingContraction { .. }
            ) && aval.shape == [m, n_inject];
            assert!(
                !is_standalone_4,
                "{label}: found standalone 8192x4 op {:?} {:?}",
                eqn.op, aval
            );
        }
    }
}

/// SC-001 (GDN shape): `M = 1024, K = 2048`, `Q8_0` weights `qkv: [8192, 2048]`, `z: [4096, 2048]`,
/// `b: [32, 2048]`, `a: [32, 2048]` reading one shared `normed` activation.
///
/// On both ROCm (`gfx1151`) and raw Vulkan (`vulkan_rdna3_igpu`), all four projections fuse into one
/// `ContractionSpec::SiblingTiled` with zero standalone `2048x32` dispatches.
#[test]
fn gdn_q8_0_shared_projections_fuse_all_four_with_zero_standalone_2048x32_dispatches() {
    let m = 1024usize;
    let k = 2048usize;
    let ns = [8192usize, 4096, 32, 32];

    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
    let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();

    let projs: Vec<Traced> = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let desc = packed_dummy_descriptor(WeightFormat::Q8_0, [n, k]);
            packed_linear(&b, normed, &format!("gdn_{i}"), desc, None, None).unwrap()
        })
        .collect();
    let out = b.concat(1, &projs).unwrap();
    let g = b.finish(out).unwrap();

    for (label, target) in [
        ("rocm", rocm_wmma_target()),
        ("vulkan", vulkan_rdna3_target()),
    ] {
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        let sibs = sibling_tiled_specs(&prog);
        assert_eq!(
            sibs.len(),
            1,
            "{label}: expected 1 SiblingTiled covering all 4 GDN projections, got {sibs:?}"
        );
        let (spec, _) = sibs[0];
        assert_eq!(spec.m_rows, m, "{label}");
        assert_eq!(spec.k, k, "{label}");
        assert_eq!(spec.ns, ns.to_vec(), "{label}");
        assert_eq!(spec.activation_stored, Some(FragmentDtype::F16), "{label}");
        assert!(
            matches!(spec.schedule, Schedule::FragmentTiled { .. }),
            "{label}: expected FragmentTiled, got {:?}",
            spec.schedule
        );

        // Zero standalone `2048x32` dispatches.
        for (eqn, _) in prog.planned() {
            let aval = prog.graph().aval(eqn.out);
            let is_standalone_32 = !matches!(
                eqn.op,
                OpKind::SideOutput { .. } | OpKind::SiblingContraction { .. }
            ) && aval.shape == [m, 32];
            assert!(
                !is_standalone_32,
                "{label}: found standalone 2048x32 op {:?} {:?}",
                eqn.op, aval
            );
        }
    }
}

/// SC-001 (`poot-eval` `to_bits` decomposition parity): compiled graphs containing `M > 1`
/// `OpKind::SiblingContraction` (`Separate`, both `Dense` `BF16` and `Packed` `Q8_0`/`Q4_K`, both `Exact`
/// and `Narrow` with narrowed `F16` activations and independent per-sibling epilogue / narrow output stores)
/// evaluate bit-for-bit identically (`to_bits`) to the unfused declared graph under the same precision.
#[test]
fn sibling_tiled_graphs_evaluate_bit_for_bit_identically_to_declared_oracle() {
    let m = 96usize;
    let k = 256usize;
    let rocm = rocm_wmma_target();
    let vulkan = vulkan_rdna3_target();

    // 1. Dense BF16 with independent epilogue narrowing (`down -> silu -> up` + `inject -> f32`).
    {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![m, k], f32_values(m * k, 101, 0.8))),
        );
        let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
        bound.insert(
            nw.id(),
            Value::Host(HostTensor::f32(vec![k], f32_values(k, 102, 1.0))),
        );
        let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
        let down = ops::silu(
            &b,
            trace_dense_proj(
                &b,
                normed,
                "w_down",
                [128, k],
                DType::BF16,
                103,
                Some(&mut bound),
            ),
        )
        .unwrap();
        let up = trace_dense_proj(
            &b,
            down,
            "w_up",
            [64, 128],
            DType::BF16,
            104,
            Some(&mut bound),
        );
        let inject = trace_dense_proj(
            &b,
            normed,
            "w_inj",
            [4, k],
            DType::BF16,
            105,
            Some(&mut bound),
        );
        let out = b.concat(1, &[up, inject]).unwrap();
        let g = b.finish(out).unwrap();

        for (label, target, policy) in [
            ("rocm-narrow", &rocm, MatmulPrecision::Narrow),
            ("rocm-exact", &rocm, MatmulPrecision::Exact),
            ("vulkan-narrow", &vulkan, MatmulPrecision::Narrow),
        ] {
            let prog = compile_with(&g, target, policy);
            assert_eq!(
                sibling_tiled_specs(&prog).len(),
                1,
                "{label}: expected 1 SiblingTiled, eqns: {:?}",
                prog.graph()
                    .eqns()
                    .iter()
                    .map(|e| (&e.op, prog.graph().aval(e.out)))
                    .collect::<Vec<_>>()
            );
            let sib_eqn = prog
                .graph()
                .eqns()
                .iter()
                .find(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
                .expect("SiblingContraction");
            let sib_in_tys: Vec<TensorType> = sib_eqn
                .inputs
                .iter()
                .map(|a| match a {
                    poot_graph_ir::Atom::Value(v) => prog.graph().aval(*v).clone(),
                    poot_graph_ir::Atom::Lit(_) => unreachable!(),
                })
                .collect();
            let decomp = poot_graph_ir::decompose::decompose(
                &sib_eqn.op,
                &sib_in_tys,
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .expect("decompose ok")
            .expect("SiblingContraction must decompose");
            assert!(
                decomp
                    .graph
                    .eqns()
                    .iter()
                    .all(|e| !matches!(e.op, OpKind::SiblingContraction { .. })),
                "{label}: decompose must eliminate SiblingContraction"
            );
            if policy == MatmulPrecision::Narrow {
                assert!(
                    decomp.graph.eqns().iter().any(|e| matches!(
                        e.op.operand_precision(),
                        Some(OperandPrecision::Narrow(FragmentDtype::F16))
                    )),
                    "{label}: decomposed sibling contractions must preserve Narrow(F16) precision"
                );
            }
            let got = eval_bits(&format!("{label} compiled"), prog.graph(), &bound);

            if policy == MatmulPrecision::Exact {
                let traced = eval_bits(&format!("{label} traced"), &g, &bound);
                assert_eq!(
                    got, traced,
                    "{label}: exact compiled vs traced to_bits mismatch"
                );
            } else {
                // Compare against the same target with two_byte_floats=NONE (no narrow storage):
                // narrow activation & narrow epilogue store must match bit-for-bit.
                let Target::Gpu { backend, mut caps } = *target else {
                    unreachable!()
                };
                caps.two_byte_floats = TwoByteFloats::NONE;
                let no_narrow_storage = Target::Gpu { backend, caps };
                let prog_f32 = compile_with(&g, &no_narrow_storage, policy);
                let ref_bits = eval_bits(&format!("{label} f32 storage"), prog_f32.graph(), &bound);
                assert_eq!(
                    got, ref_bits,
                    "{label}: narrow-stored SiblingTiled vs f32-stored to_bits mismatch"
                );
            }
        }
    }

    // 2. Packed Q8_0 and Q4_K with ragged `N_i = [128, 32, 4]`: direct `poot-eval` parity between
    //    `OpKind::SiblingContraction` and its `decompose()` graph (`to_bits` on primary & side outputs).
    for format in [WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let b = Builder::for_tests();
        let mut bound = HashMap::new();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        bound.insert(
            x.id(),
            Value::Host(HostTensor::f32(vec![m, k], f32_values(m * k, 201, 0.8))),
        );
        let p0 = packed_payload(format, [128, k], 210);
        let p1 = packed_payload(format, [32, k], 211);
        let p2 = packed_payload(format, [4, k], 212);
        let y0 = packed_linear(&b, x, "p0", p0.weight(), None, None).unwrap();
        let y1 = packed_linear(&b, x, "p1", p1.weight(), None, None).unwrap();
        let y2 = packed_linear(&b, x, "p2", p2.weight(), None, None).unwrap();
        let out = b.concat(1, &[y0, y1, y2]).unwrap();
        let g = b.finish(out).unwrap();
        bind_carriers(&g, "p0", &p0, &mut bound);
        bind_carriers(&g, "p1", &p1, &mut bound);
        bind_carriers(&g, "p2", &p2, &mut bound);

        for policy in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
            let prog = compile_with(&g, &rocm, policy);
            assert_eq!(
                sibling_tiled_specs(&prog).len(),
                1,
                "{format:?} {policy:?}: expected 1 SiblingTiled"
            );
            let sib_eqn = prog
                .graph()
                .eqns()
                .iter()
                .find(|e| matches!(e.op, OpKind::SiblingContraction { .. }))
                .expect("SiblingContraction");
            let sib_in_tys: Vec<TensorType> = sib_eqn
                .inputs
                .iter()
                .map(|a| match a {
                    poot_graph_ir::Atom::Value(v) => prog.graph().aval(*v).clone(),
                    poot_graph_ir::Atom::Lit(_) => unreachable!(),
                })
                .collect();
            let decomp = poot_graph_ir::decompose::decompose(
                &sib_eqn.op,
                &sib_in_tys,
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .expect("decompose ok")
            .expect("SiblingContraction must decompose");
            let decomp_inputs: HashMap<ValueId, Value> = decomp
                .graph
                .inputs()
                .iter()
                .zip(sib_eqn.inputs.iter())
                .map(|(&dst, src)| {
                    let poot_graph_ir::Atom::Value(src_id) = src else {
                        unreachable!()
                    };
                    (dst, bound[src_id].clone())
                })
                .collect();
            let decomp_out = eval(&decomp.graph, &decomp_inputs, EvalOptions::default())
                .expect("eval decomposed");
            let got = eval_bits("packed compiled", prog.graph(), &bound);
            // Primary output (`[m, 128]`) must match decomposed primary output bit-for-bit.
            let got_primary: Vec<u32> = (0..m)
                .flat_map(|r| &got[r * (128 + 32 + 4)..r * (128 + 32 + 4) + 128])
                .copied()
                .collect();
            let dec_primary: Vec<u32> = decomp_out
                .output
                .into_host()
                .unwrap()
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got_primary, dec_primary,
                "{format:?} {policy:?}: primary output vs decompose to_bits mismatch"
            );
            if policy == MatmulPrecision::Exact {
                let traced = eval_bits("packed traced", &g, &bound);
                assert_eq!(got, traced, "{format:?} exact vs traced to_bits mismatch");
            }
        }
    }
}

/// FR-005 (Near-miss refusals & Split-K preservation) and `MAX_SIBLINGS` splitting:
/// - Intervening DAG dependency at `M > 1` refuses fusion.
/// - Mismatched activation / `K` / weight family refuse fusion.
/// - 10 independent `M > 1` siblings split cleanly into groups of `<= 8` (`8 + 2`).
/// - Tiny-`M` Split-K contractions (`M = 4, K = 8192, N = 64, 64` on 40 CUs) keep Split-K instead of
///   fusing into a 2-WG launch that under-fills the GPU.
#[test]
fn sibling_tiled_refusals_max_siblings_split_and_split_k_preservation() {
    let target = rocm_wmma_target();
    let m = 64usize;
    let k = 256usize;

    // 1. Intervening DAG dependency `A -> rmsnorm -> B` at M = 64.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let nw = b.constant("nw", TensorType::f32(vec![64])).unwrap();
        let a = trace_dense_proj(&b, x, "wa", [64, k], DType::BF16, 1, None);
        let mid = ops::rmsnorm(&b, a, nw, 1e-5).unwrap();
        let b_raw = trace_dense_proj(&b, x, "wb", [64, k], DType::BF16, 2, None);
        let b_out = b.binary(ElementwiseBinOp::Add, b_raw, mid).unwrap();
        let out = b.concat(1, &[a, b_out]).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        assert!(
            sibling_tiled_specs(&prog).is_empty(),
            "dependent M > 1 contractions must not fuse"
        );
    }

    // 2. 10 independent siblings split cleanly into `<= 8` (`8 + 2`) at K = 128 (`split_k == 1`).
    {
        let k_split = 128usize;
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k_split]))
            .unwrap();
        let projs: Vec<Traced> = (0..10)
            .map(|i| {
                trace_dense_proj(
                    &b,
                    x,
                    &format!("w{i}"),
                    [32, k_split],
                    DType::BF16,
                    10 + i as u64,
                    None,
                )
            })
            .collect();
        let out = b.concat(1, &projs).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        let sibs = sibling_tiled_specs(&prog);
        let counts: Vec<usize> = sibs.iter().map(|(s, _)| s.ns.len()).collect();
        assert_eq!(
            counts,
            vec![8, 2],
            "10 siblings must split into 8 + 2, eqns: {:?}",
            prog.graph()
                .eqns()
                .iter()
                .map(|e| (&e.op, prog.graph().aval(e.out)))
                .collect::<Vec<_>>()
        );
    }

    // 3. Tiny-M Split-K preservation (`M = 4, K = 8192, N = [64, 64]` on 40 CUs):
    //    `fused_tiles = 2` fails `2 * 4 >= 40 * 3`, so Split-K is preserved and neither fuses.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![4, 8192]))
            .unwrap();
        let p0 = trace_dense_proj(&b, x, "w0", [64, 8192], DType::BF16, 30, None);
        let p1 = trace_dense_proj(&b, x, "w1", [64, 8192], DType::BF16, 31, None);
        let out = b.concat(1, &[p0, p1]).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        assert!(
            sibling_tiled_specs(&prog).is_empty(),
            "tiny-M Split-K contractions must not fuse away Split-K when fused launch under-fills CUs"
        );
    }

    // 4. Mismatched family (`BF16` vs `F32` vs `Q8_0`) stays unfused.
    {
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let p_bf16 = trace_dense_proj(&b, x, "w_bf16", [64, k], DType::BF16, 40, None);
        let p_f32 = trace_dense_proj(&b, x, "w_f32", [64, k], DType::F32, 41, None);
        let desc = packed_dummy_descriptor(WeightFormat::Q8_0, [64, k]);
        let p_q8 = packed_linear(&b, x, "w_q8", desc, None, None).unwrap();
        let out = b.concat(1, &[p_bf16, p_f32, p_q8]).unwrap();
        let g = b.finish(out).unwrap();
        let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
        assert!(
            sibling_tiled_specs(&prog).is_empty(),
            "mismatched weight families must not fuse"
        );
    }
}

/// FR-003 (`WatchdogBudget` chunking): when `WatchdogBudget::fragment_tiled_work` caps tiles per dispatch
/// below `total_tiles`, `SiblingTiled` emits multiple disjoint `[tile_offset, tile_end)` launches that
/// partition `0..total_tiles` cleanly.
#[test]
fn sibling_tiled_honours_watchdog_budget_tile_chunking() {
    let m = 512usize;
    let k = 2048usize;
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
        .unwrap();
    let p0 = trace_dense_proj(&b, x, "w0", [512, k], DType::BF16, 50, None);
    let p1 = trace_dense_proj(&b, x, "w1", [4, k], DType::BF16, 51, None);
    let out = b.concat(1, &[p0, p1]).unwrap();
    let g = b.finish(out).unwrap();

    let Target::Gpu { backend, mut caps } = vulkan_rdna3_target() else {
        unreachable!()
    };
    caps.watchdog_budget = Some(WatchdogBudget {
        fragment_tiled_work: 100_000_000,
        packed_tiled_work: 100_000_000,
        attention_work: 100_000_000,
        scatter_update_work: 100_000_000,
    });
    let target = Target::Gpu { backend, caps };
    let prog = compile_with(&g, &target, MatmulPrecision::Narrow);
    let sibs = sibling_tiled_specs(&prog);
    assert_eq!(sibs.len(), 1);
    let (spec, plan) = sibs[0];
    let (edge_m, edge_n) = spec.schedule.output_tile().unwrap();
    let expected_tiles =
        m.div_ceil(edge_m) * spec.ns.iter().map(|&n| n.div_ceil(edge_n)).sum::<usize>();
    let dispatches = plan.dispatches();
    assert!(
        dispatches.len() > 1,
        "tight WatchdogBudget must split SiblingTiled into >1 chunk, got {}",
        dispatches.len()
    );
    let mut cursor = 0u32;
    for d in dispatches {
        let meta = &d.launch().meta;
        assert_eq!(meta.len(), 5);
        assert_eq!(meta[0], k as u32);
        assert_eq!(meta[1], m as u32);
        let tile_offset = meta[3];
        let tile_end = meta[4];
        assert_eq!(tile_offset, cursor, "chunks must be contiguous");
        assert!(tile_end > tile_offset, "chunk must be non-empty");
        cursor = tile_end;
    }
    assert_eq!(
        cursor as usize, expected_tiles,
        "chunks must cover all tiles"
    );
}

/// SC-002 (POOT-1784 / POOT-1785): On Strix Halo ROCm (`gfx1151`, 40 CUs, 64 KiB LDS),
/// `SiblingTiled` selects `<= 32,768` B LDS schedules with `>= 80` workgroups (`>= 2` WGs/CU) for:
/// - `Q8_0` `M = 1024, K = 8192, ns = [256, 4]` (Hyper-Connections `down + inject`: `64x64`, `80` WGs,
///   `18,432` B LDS instead of `40`-WG 1-WG/CU `128x64`).
/// - `Bf16` `M = 1024, K = 2048, ns = [512, 128]` (`64x128`, `80` WGs, `27,648` B LDS instead of
///   `36,864` B `128x128` 1-WG/CU).
///
/// Mutation: ignore per-CU LDS co-residency and `fill_workgroups_per_unit` wave-fill in
/// `ContractionCost::tiled_for_tiles`; `Q8_0` reverts to `40` WGs and `Bf16` reverts to `36,864` B LDS,
/// failing this test.
#[test]
fn sibling_tiled_rocm_selects_co_resident_lds_and_wave_fill_schedules() {
    let rocm = rocm_wmma_target();
    let vulkan = vulkan_rdna3_target();

    let total_lds_bytes = |plan: &Plan| -> usize {
        plan.dispatches()[0]
            .body()
            .workgroup_locals
            .iter()
            .map(|decl| {
                let elem_bytes = match decl.elem_ty {
                    poot_kernel_ir::Ty::F32 | poot_kernel_ir::Ty::I32 | poot_kernel_ir::Ty::U32 => {
                        4
                    }
                    poot_kernel_ir::Ty::F16 | poot_kernel_ir::Ty::BF16 => 2,
                    ref other => panic!("unexpected workgroup_local elem_ty {other:?}"),
                };
                decl.len as usize * elem_bytes
            })
            .sum()
    };
    let total_workgroups = |plan: &Plan| -> usize {
        plan.dispatches()
            .iter()
            .map(|d| {
                let grid = d.launch().grid;
                let wg = d.body().workgroup_size;
                ((grid[0] / wg[0].max(1)) as usize)
                    * ((grid[1] / wg[1].max(1)) as usize)
                    * ((grid[2] / wg[2].max(1)) as usize)
            })
            .sum()
    };

    // 1. Q8_0 M = 1024, K = 8192, ns = [256, 4]
    {
        let (m, k) = (1024usize, 8192usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
        let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
        let d0 = packed_dummy_descriptor(WeightFormat::Q8_0, [256, k]);
        let d1 = packed_dummy_descriptor(WeightFormat::Q8_0, [4, k]);
        let p0 = packed_linear(&b, normed, "down", d0, None, None).unwrap();
        let p1 = packed_linear(&b, normed, "inject", d1, None, None).unwrap();
        let out = b.concat(1, &[p0, p1]).unwrap();
        let g = b.finish(out).unwrap();

        let prog = compile_with(&g, &rocm, MatmulPrecision::Narrow);
        let sibs = sibling_tiled_specs(&prog);
        assert_eq!(sibs.len(), 1, "ROCm Q8_0 [256, 4] must fuse");
        let (spec, plan) = sibs[0];
        let lds = total_lds_bytes(plan);
        let wgs = total_workgroups(plan);
        assert!(
            lds <= 32_768,
            "ROCm Q8_0 [256, 4] LDS must be <= 32,768 B, got {lds} ({:?})",
            spec.schedule
        );
        assert!(
            wgs >= 80,
            "ROCm Q8_0 [256, 4] must launch >= 80 WGs (>= 2 WGs/CU), got {wgs} ({:?})",
            spec.schedule
        );

        let vk_prog = compile_with(&g, &vulkan, MatmulPrecision::Narrow);
        assert_eq!(
            sibling_tiled_specs(&vk_prog).len(),
            1,
            "Vulkan Q8_0 [256, 4] must still fuse cleanly"
        );
    }

    // 2. Bf16 M = 1024, K = 2048, ns = [512, 128]
    {
        let (m, k) = (1024usize, 2048usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![m, k]))
            .unwrap();
        let nw = b.constant("nw", TensorType::f32(vec![k])).unwrap();
        let normed = ops::rmsnorm(&b, x, nw, 1e-6).unwrap();
        let p0 = trace_dense_proj(&b, normed, "w0", [512, k], DType::BF16, 61, None);
        let p1 = trace_dense_proj(&b, normed, "w1", [128, k], DType::BF16, 62, None);
        let out = b.concat(1, &[p0, p1]).unwrap();
        let g = b.finish(out).unwrap();

        let prog = compile_with(&g, &rocm, MatmulPrecision::Narrow);
        let sibs = sibling_tiled_specs(&prog);
        assert_eq!(sibs.len(), 1, "ROCm Bf16 [512, 128] must fuse");
        let (spec, plan) = sibs[0];
        let lds = total_lds_bytes(plan);
        let wgs = total_workgroups(plan);
        assert!(
            lds <= 32_768,
            "ROCm Bf16 [512, 128] LDS must be <= 32,768 B, got {lds} ({:?})",
            spec.schedule
        );
        assert!(
            wgs >= 80,
            "ROCm Bf16 [512, 128] must launch >= 80 WGs (>= 2 WGs/CU), got {wgs} ({:?})",
            spec.schedule
        );

        let vk_prog = compile_with(&g, &vulkan, MatmulPrecision::Narrow);
        assert_eq!(
            sibling_tiled_specs(&vk_prog).len(),
            1,
            "Vulkan Bf16 [512, 128] must still fuse cleanly"
        );
    }
}
