//! POOT-1768 Part 2 planner fusion and codegen tests for MoE decode:
//! - Unit-axis (`extent == 1`) `Reduce(RedOp::Sum)` witness folding under `RowOutputs::Multiple`,
//!   multi-consumer closed `I32` selector-bounds fusion (`guard_index_bounds`), and equal-numel
//!   `Reshape` / unit-`Broadcast` pointwise and contraction-epilogue shape alignment.
//! - Proven expert-slab vector weight loads (`<4 x i32>` / `<2 x i32>`) across `Nvptx`, `AmdGcn`,
//!   and `SpirvVulkan` (including pure vector storage-buffer bindings on planar `E2m1Row32` `codes`
//!   when `K` is a multiple of `unroll`).

use std::collections::HashMap;

use poot_codegen::{CodegenTarget, emit_llvm_ir};
use poot_eval::{EvalOptions, Value, eval};
use poot_graph_ir::test_support::graph_fixtures::finish_with_validations;
use poot_graph_ir::test_support::packed_graphs::{PackedExpertStack, packed_indexed_linear};
use poot_graph_ir::{
    Atom, Builder, ContractionHead, ElementwiseBinOp, ElementwiseUnOp, Graph, IndexRange,
    MatmulPrecision, OpKind, RedOp, Scalar, Slot, TensorType, Traced, ValidationId, ValueId, ops,
};
use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
use poot_quant::{PackedWeight, WeightFormat};
use poot_target::{AmdArch, Backend};
use poot_tensor::{DType, HostTensor};
use poot_test_util::assert_close_scaled;
use poot_test_util::device_caps::{default_caps_for, ptx_sm120, vulkan_rdna3_igpu};
use poot_weights::{ExpertProj, MoeRole, WeightId, WeightRole};

const GATE_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Gate)));
const UP_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Up)));
const DOWN_ID: WeightId = WeightId::layer(0, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down)));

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

fn nonfinite_flags(b: &Builder, x: Traced) -> Traced {
    let not_below = b
        .binary_scalar(ElementwiseBinOp::Ge, x, Scalar::F32(-f32::MAX))
        .unwrap();
    let negated = b.unary(ElementwiseUnOp::Neg, x).unwrap();
    let not_above = b
        .binary_scalar(ElementwiseBinOp::Ge, negated, Scalar::F32(-f32::MAX))
        .unwrap();
    let finite = b
        .binary(ElementwiseBinOp::Mul, not_below, not_above)
        .unwrap();
    let negative = b
        .binary_scalar(ElementwiseBinOp::Mul, finite, Scalar::F32(-1.0))
        .unwrap();
    b.binary_scalar(ElementwiseBinOp::Add, negative, Scalar::F32(1.0))
        .unwrap()
}

fn build_moe_decode_fusion_fixture() -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, 1, 32]))
        .unwrap();
    let y_heads = b
        .slot_named(
            Slot::Activation,
            "y_heads",
            TensorType::f32(vec![1, 1, 2, 16]),
        )
        .unwrap();
    let head_gate = b
        .slot_named(
            Slot::Activation,
            "head_gate",
            TensorType::f32(vec![1, 1, 2, 1]),
        )
        .unwrap();
    let raw_ids = b
        .slot_named(
            Slot::Activation,
            "raw_ids",
            TensorType::new(vec![1, 2], DType::I32),
        )
        .unwrap();
    let selected_scores = b
        .slot_named(
            Slot::Activation,
            "selected_scores",
            TensorType::f32(vec![1, 2]),
        )
        .unwrap();
    let shared_h = b
        .slot_named(Slot::Activation, "shared_h", TensorType::f32(vec![1, 16]))
        .unwrap();
    let shared_gate = b
        .slot_named(Slot::Activation, "shared_gate", TensorType::f32(vec![1, 1]))
        .unwrap();

    let norm_w = b.constant("norm_w", TensorType::f32(vec![32])).unwrap();
    let router_w = b
        .constant("router_w", TensorType::f32(vec![32, 8]))
        .unwrap();
    let shared_down_w = b
        .constant("shared_down_w", TensorType::f32(vec![16, 32]))
        .unwrap();

    // 1. Router logits + RouterLogitsFinite witness with unit-axis T=1 Reduce(Sum, axis=0).
    let flat_x = b.reshape(x, vec![1, 32]).unwrap();
    let logits = b.matmul(flat_x, router_w).unwrap();
    let per_tok_bad = b
        .reduce(RedOp::Sum, nonfinite_flags(&b, logits), 1, false)
        .unwrap();
    let router_witness = b.reduce(RedOp::Sum, per_tok_bad, 0, true).unwrap();

    // 2. SelectorInRange witness via guard_index_bounds (multi-consumer I32 root + T=1 unit reduce).
    let guarded_ids = b.guard_index_bounds(raw_ids, 4).unwrap();
    let id_bias = b
        .reduce(
            RedOp::Sum,
            b.cast(guarded_ids.guarded, DType::F32).unwrap(),
            1,
            true,
        )
        .unwrap();

    // 3. SelectedSumUsable witness with two unit-axis Reduce(Sum) stages on [1, 1].
    let score_sum = b.reduce(RedOp::Sum, selected_scores, 1, true).unwrap();
    let score_bad = b
        .binary_scalar(
            ElementwiseBinOp::Ge,
            b.unary(ElementwiseUnOp::Neg, score_sum).unwrap(),
            Scalar::F32(0.0),
        )
        .unwrap();
    let score_bad_r0 = b.reduce(RedOp::Sum, score_bad, 0, true).unwrap();
    let score_witness = b
        .reshape(
            b.reduce(RedOp::Sum, score_bad_r0, 1, true).unwrap(),
            vec![1],
        )
        .unwrap();

    // 4. Grouped per-head RMSNorm [1, 1, 2, 16] -> Reshape([1, 1, 32]) * Broadcast(norm_w + 1.0).
    let mean_sq = b
        .binary_scalar(
            ElementwiseBinOp::Mul,
            b.reduce(
                RedOp::Sum,
                b.binary(ElementwiseBinOp::Mul, y_heads, y_heads).unwrap(),
                3,
                true,
            )
            .unwrap(),
            Scalar::F32(1.0 / 16.0),
        )
        .unwrap();
    let rms = b
        .unary(
            ElementwiseUnOp::Sqrt,
            b.binary_scalar(ElementwiseBinOp::Add, mean_sq, Scalar::F32(1e-6))
                .unwrap(),
        )
        .unwrap();
    let inv_rms = b.unary(ElementwiseUnOp::Recip, rms).unwrap();
    let normed_heads = b
        .binary(
            ElementwiseBinOp::Mul,
            y_heads,
            b.broadcast(inv_rms, vec![1, 1, 2, 16]).unwrap(),
        )
        .unwrap();
    let scale_plus_one = b
        .binary_scalar(ElementwiseBinOp::Add, norm_w, Scalar::F32(1.0))
        .unwrap();
    let scaled_norm = b
        .binary(
            ElementwiseBinOp::Mul,
            b.reshape(normed_heads, vec![1, 1, 32]).unwrap(),
            b.broadcast(
                b.reshape(scale_plus_one, vec![1, 1, 32]).unwrap(),
                vec![1, 1, 32],
            )
            .unwrap(),
        )
        .unwrap();

    // 5. Gated head output [1, 1, 2, 16] -> Reshape([1, 1, 32]) + residual.
    let gated_heads = b
        .binary(
            ElementwiseBinOp::Mul,
            b.reshape(scaled_norm, vec![1, 1, 2, 16]).unwrap(),
            b.broadcast(head_gate, vec![1, 1, 2, 16]).unwrap(),
        )
        .unwrap();
    let x_plus_bias = b
        .binary(
            ElementwiseBinOp::Add,
            x,
            b.broadcast(b.reshape(id_bias, vec![1, 1, 1]).unwrap(), vec![1, 1, 32])
                .unwrap(),
        )
        .unwrap();
    let injected = b
        .binary(
            ElementwiseBinOp::Add,
            b.reshape(gated_heads, vec![1, 1, 32]).unwrap(),
            x_plus_bias,
        )
        .unwrap();

    // 6. Shared-expert down_proj [1, 32] * gate [1, 1] -> Reshape([1, 1, 32]) + injected [1, 1, 32].
    let shared_down = b.matmul(shared_h, shared_down_w).unwrap();
    let gated_shared = b
        .binary(
            ElementwiseBinOp::Mul,
            shared_down,
            b.broadcast(shared_gate, vec![1, 32]).unwrap(),
        )
        .unwrap();
    let out = b
        .binary(
            ElementwiseBinOp::Add,
            b.reshape(gated_shared, vec![1, 1, 32]).unwrap(),
            injected,
        )
        .unwrap();

    finish_with_validations(
        b,
        out,
        &[
            (ValidationId(1), "router_finite", router_witness),
            (ValidationId(2), "selector_bounds", guarded_ids.witness),
            (ValidationId(3), "selected_sum", score_witness),
        ],
    )
    .unwrap()
}

#[test]
fn unit_axis_witness_reduces_and_equal_numel_reshapes_fuse_and_match_cpu_oracle() {
    let graph = build_moe_decode_fusion_fixture();
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);

    let targets = [
        (
            "spirv_vulkan",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: vulkan_rdna3_igpu(),
            },
        ),
        (
            "rocm_gfx1151",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            },
        ),
        (
            "nvptx_sm120",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: ptx_sm120(),
            },
        ),
    ];

    let build_inputs = |g: &Graph, fault_witness: Option<u32>| -> HashMap<ValueId, Value> {
        let mut map = HashMap::new();
        for &id in g.inputs() {
            let raw_name = g.meta(id).name().unwrap();
            let short_name = raw_name
                .strip_prefix("activation.")
                .unwrap_or(raw_name.as_ref());
            let shape = g.aval(id).shape.clone();
            let numel: usize = shape.iter().product();
            let val = match short_name {
                "raw_ids" => {
                    let ids = if fault_witness == Some(2) {
                        vec![-1, 7]
                    } else {
                        vec![1, 3]
                    };
                    Value::Host(HostTensor::i32(shape, ids))
                }
                "selected_scores" => {
                    let scores = if fault_witness == Some(3) {
                        vec![-0.0f32, -0.0f32]
                    } else {
                        vec![0.625f32, 0.375f32]
                    };
                    Value::Host(HostTensor::f32(shape, scores))
                }
                "x" => {
                    let mut xs = f32_values(numel, 11, 0.5);
                    xs[0] = -0.0;
                    if fault_witness == Some(1) {
                        xs[3] = f32::NAN;
                    }
                    Value::Host(HostTensor::f32(shape, xs))
                }
                "y_heads" => Value::Host(HostTensor::f32(shape, f32_values(numel, 23, 0.75))),
                "head_gate" => Value::Host(HostTensor::f32(shape, vec![0.4, -0.0])),
                "shared_h" => Value::Host(HostTensor::f32(shape, f32_values(numel, 37, 0.5))),
                "shared_gate" => Value::Host(HostTensor::f32(shape, vec![0.25])),
                "norm_w" => Value::Host(HostTensor::f32(shape, f32_values(numel, 41, 0.2))),
                "router_w" => Value::Host(HostTensor::f32(shape, f32_values(numel, 53, 0.25))),
                "shared_down_w" => Value::Host(HostTensor::f32(shape, f32_values(numel, 67, 0.25))),
                other => panic!("unexpected input {other}"),
            };
            map.insert(id, val);
        }
        map
    };

    for (label, target) in &targets {
        let prog = compile(&graph, target, &opts).unwrap();
        let cg = prog.graph();

        // Every unit-extent Reduce(Sum) must be folded away, and no unfused pointwise scalar ops
        // (including the multi-consumer I32 selector guard or Reshape-bridged F32 ops) may remain.
        let mut saw_two_step_shared_epilogue = false;
        for eqn in cg.eqns() {
            if let OpKind::Reduce {
                op: RedOp::Sum,
                axis,
                ..
            } = eqn.op
            {
                let Atom::Value(in_id) = eqn.inputs[0] else {
                    unreachable!("reduce input is a value")
                };
                assert!(
                    cg.aval(in_id).shape[axis] > 1,
                    "{label}: unit-axis Reduce(Sum) survived in compiled graph: {eqn:?}"
                );
            }
            let out_dt = cg.aval(eqn.out).dtype;
            assert!(
                !matches!(
                    eqn.op,
                    OpKind::Unary { .. } | OpKind::Select | OpKind::Binary(_)
                ) || (out_dt == DType::I32 && eqn.op == OpKind::Binary(ElementwiseBinOp::GeU)),
                "{label}: unfused scalar equation survived ({out_dt:?}): {:?}",
                eqn.op
            );
            if let OpKind::ContractionEpilogue {
                head: ContractionHead::Dense { .. } | ContractionHead::MatMul { .. },
                region,
                ..
            } = &eqn.op
                && region.steps.len() >= 2
            {
                saw_two_step_shared_epilogue = true;
            }
        }
        assert!(
            saw_two_step_shared_epilogue,
            "{label}: shared_down contraction epilogue must fuse both gate Mul and residual Add across Reshape"
        );

        let ref_eval = eval(
            &graph,
            &build_inputs(&graph, None),
            EvalOptions::default().keep_environment(),
        )
        .unwrap();
        let got_eval = eval(
            cg,
            &build_inputs(cg, None),
            EvalOptions::default().keep_environment(),
        )
        .unwrap();

        let ref_env = ref_eval.environment.as_ref().unwrap();
        let got_env = got_eval.environment.as_ref().unwrap();
        let ref_witnesses: Vec<_> = graph.witnesses().collect();
        let got_witnesses: Vec<_> = cg.witnesses().collect();
        assert_eq!(ref_witnesses.len(), got_witnesses.len());
        for (w_ref, w_got) in ref_witnesses.iter().zip(&got_witnesses) {
            assert_eq!(w_ref.id, w_got.id);
            let Value::Host(t_a) = ref_env[w_ref.value].as_ref().unwrap() else {
                unreachable!("witness is a host tensor")
            };
            let Value::Host(t_b) = got_env[w_got.value].as_ref().unwrap() else {
                unreachable!("witness is a host tensor")
            };
            let fa = t_a.as_f32().unwrap();
            let fb = t_b.as_f32().unwrap();
            assert_eq!(fa.len(), fb.len());
            for (&va, &vb) in fa.iter().zip(fb) {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "{label} witness {:?}: {va} ({:#x}) vs {vb} ({:#x})",
                    w_ref.id,
                    va.to_bits(),
                    vb.to_bits()
                );
            }
        }

        let ref_out = ref_eval.output.into_host().unwrap();
        let got_out = got_eval.output.into_host().unwrap();
        assert_close_scaled(
            got_out.as_f32().unwrap(),
            ref_out.as_f32().unwrap(),
            1e-5,
            label,
        );

        for fault_id in [1u32, 2, 3] {
            let ref_err = eval(
                &graph,
                &build_inputs(&graph, Some(fault_id)),
                EvalOptions::default(),
            )
            .expect_err("faulting witness must fail validation");
            let got_err = eval(
                cg,
                &build_inputs(cg, Some(fault_id)),
                EvalOptions::default(),
            )
            .expect_err("compiled faulting witness must fail validation");
            assert_eq!(
                format!("{got_err:?}"),
                format!("{ref_err:?}"),
                "{label} fault_id={fault_id}: validation failure mismatch"
            );
        }

        // Commuted shape-generic `dense_tiled` epilogues (`residual + proj` vs Reshape-pulled
        // `proj + bias`) must emit one canonical `Body` (`KernelCache::kernel_id`).
        let build_commuted_epilogue = |commute: bool| -> Graph {
            let b = Builder::for_tests();
            let act = b
                .slot_named(Slot::Activation, "act", TensorType::f32(vec![4, 1, 8]))
                .unwrap();
            let w = b.constant("w", TensorType::f32(vec![4, 8])).unwrap();
            let wt = b.transpose(w, vec![1, 0]).unwrap();
            let proj = b.matmul(act, wt).unwrap();
            let out = if commute {
                let leaf = b
                    .slot_named(Slot::Activation, "leaf", TensorType::f32(vec![4, 1, 4]))
                    .unwrap();
                b.binary(ElementwiseBinOp::Add, leaf, proj).unwrap()
            } else {
                let leaf = b
                    .slot_named(Slot::Activation, "leaf", TensorType::f32(vec![4, 4]))
                    .unwrap();
                let proj_2d = b.reshape(proj, vec![4, 4]).unwrap();
                b.binary(ElementwiseBinOp::Add, proj_2d, leaf).unwrap()
            };
            b.finish(out).unwrap()
        };
        let prog_lhs = compile(&build_commuted_epilogue(true), target, &opts).unwrap();
        let prog_rhs = compile(&build_commuted_epilogue(false), target, &opts).unwrap();
        let body_of = |p: &poot_graph_plan::Program| {
            let mut bodies: Vec<String> = p
                .planned()
                .flat_map(|(_, plan)| plan.dispatches().iter().map(|d| format!("{:?}", d.body())))
                .collect();
            assert_eq!(
                bodies.len(),
                1,
                "{label}: expected one fused ContractionEpilogue dispatch"
            );
            bodies.pop().unwrap()
        };
        assert_eq!(
            body_of(&prog_lhs),
            body_of(&prog_rhs),
            "{label}: commuted ContractionEpilogue Add(leaf, head) and Add(head, leaf) must emit identical Body IR"
        );
    }
}

#[test]
fn indexed_moe_decode_gemvs_emit_vector_weight_loads_and_pure_spirv_vector_bindings() {
    let opts =
        CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(MatmulPrecision::Exact);

    // 1. Split Q4_K Gate+Up+SwiGLU -> SiblingGemv(PackedIndexed): emits <4 x i32> weight vector loads on Nvptx/AmdGcn.
    let q4k_graph = {
        let (experts, top_k, width, inter) = (16usize, 4usize, 512usize, 256usize);
        let b = Builder::for_tests();
        let x = b
            .slot_named(Slot::Activation, "x", TensorType::f32(vec![top_k, width]))
            .unwrap();
        let ids = b
            .slot_named_ranged(
                Slot::Activation,
                "ids",
                TensorType::new(vec![top_k], DType::I32),
                IndexRange::below(experts).unwrap(),
            )
            .unwrap();
        let desc = PackedWeight::try_new(WeightFormat::Q4_K, [inter, width]).unwrap();
        let gate_stack = PackedExpertStack {
            stack: GATE_ID,
            descriptor: desc,
            experts,
        };
        let up_stack = PackedExpertStack {
            stack: UP_ID,
            descriptor: desc,
            experts,
        };
        let gate = packed_indexed_linear(&b, x, ids, &gate_stack).unwrap();
        let up = packed_indexed_linear(&b, x, ids, &up_stack).unwrap();
        let hidden = b
            .binary(ElementwiseBinOp::Mul, ops::silu(&b, gate).unwrap(), up)
            .unwrap();
        b.finish(hidden).unwrap()
    };

    let nvptx_target = Target::Gpu {
        backend: Backend::Nvptx,
        caps: ptx_sm120(),
    };
    let q4k_nvptx = compile(&q4k_graph, &nvptx_target, &opts).unwrap();
    let mut saw_q4k_sibling = false;
    for (_, plan) in q4k_nvptx.planned() {
        for d in plan.dispatches() {
            if matches!(d.body().workgroup_size[0], 128 | 256) {
                saw_q4k_sibling = true;
                let ir = emit_llvm_ir(d.body(), CodegenTarget::Nvptx).unwrap();
                let u32_v4_loads = ir.matches("load <4 x i32>").count();
                assert!(
                    u32_v4_loads >= 2,
                    "Q4_K SiblingGemv(PackedIndexed) on NVPTX must emit <4 x i32> weight loads for both siblings, got {u32_v4_loads}"
                );
            }
        }
    }
    assert!(saw_q4k_sibling);

    // 2. Planar E2m1Row32 Indexed down_proj + gate epilogue: emits pure <4 x i32> SPIR-V vector binding on Vulkan
    //    and <2 x i32> / <4 x i32> vector weight loads on NVPTX and AMDGCN.
    let e2m1_graph = {
        let (experts, top_k, width, inter) = (16usize, 4usize, 512usize, 1024usize);
        let b = Builder::for_tests();
        let hidden = b
            .slot_named(
                Slot::Activation,
                "hidden",
                TensorType::f32(vec![top_k, inter]),
            )
            .unwrap();
        let ids = b
            .slot_named_ranged(
                Slot::Activation,
                "ids",
                TensorType::new(vec![top_k], DType::I32),
                IndexRange::below(experts).unwrap(),
            )
            .unwrap();
        let weights = b
            .slot_named(Slot::Activation, "weights", TensorType::f32(vec![top_k, 1]))
            .unwrap();
        let desc = PackedWeight::try_new(WeightFormat::E2m1Row32, [width, inter]).unwrap();
        let down_stack = PackedExpertStack {
            stack: DOWN_ID,
            descriptor: desc,
            experts,
        };
        let proj = packed_indexed_linear(&b, hidden, ids, &down_stack).unwrap();
        let weighted = b.binary(ElementwiseBinOp::Mul, proj, weights).unwrap();
        b.finish(weighted).unwrap()
    };

    let vulkan_target = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: vulkan_rdna3_igpu(),
    };
    let e2m1_vk = compile(&e2m1_graph, &vulkan_target, &opts).unwrap();
    let mut saw_e2m1_vk = false;
    for (_, plan) in e2m1_vk.planned() {
        for d in plan.dispatches() {
            if matches!(d.body().workgroup_size[0], 128 | 256) {
                saw_e2m1_vk = true;
                let ir = emit_llvm_ir(d.body(), CodegenTarget::SpirvVulkan).unwrap();
                assert!(
                    ir.contains("load <4 x i32>, ptr addrspace(11)")
                        || ir.contains("load <2 x i32>, ptr addrspace(11)"),
                    "E2m1Row32 Indexed Gemv on SpirvVulkan must bind codes as a vector storage buffer:\n{ir}"
                );
            }
        }
    }
    assert!(saw_e2m1_vk);

    let e2m1_nvptx = compile(&e2m1_graph, &nvptx_target, &opts).unwrap();
    let mut saw_e2m1_nv = false;
    for (_, plan) in e2m1_nvptx.planned() {
        for d in plan.dispatches() {
            if matches!(d.body().workgroup_size[0], 128 | 256) {
                saw_e2m1_nv = true;
                let ir = emit_llvm_ir(d.body(), CodegenTarget::Nvptx).unwrap();
                assert!(
                    ir.contains("load <4 x i32>, ptr addrspace(1)")
                        || ir.contains("load <2 x i32>, ptr addrspace(1)"),
                    "E2m1Row32 Indexed Gemv on NVPTX must emit vector weight loads:\n{ir}"
                );
            }
        }
    }
    assert!(saw_e2m1_nv);

    let rocm_target = Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
    };
    let e2m1_rocm = compile(&e2m1_graph, &rocm_target, &opts).unwrap();
    let mut saw_e2m1_rocm = false;
    for (_, plan) in e2m1_rocm.planned() {
        for d in plan.dispatches() {
            if matches!(d.body().workgroup_size[0], 128 | 256) {
                saw_e2m1_rocm = true;
                let ir = emit_llvm_ir(d.body(), CodegenTarget::AmdGcn(AmdArch::gfx1151())).unwrap();
                assert!(
                    ir.contains("load <4 x i32>, ptr addrspace(1)")
                        || ir.contains("load <2 x i32>, ptr addrspace(1)"),
                    "E2m1Row32 Indexed Gemv on AMDGCN must emit vector weight loads:\n{ir}"
                );
            }
        }
    }
    assert!(saw_e2m1_rocm);
}
