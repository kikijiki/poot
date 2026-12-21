//! POOT-1762 Part 1b: `poot-graph-plan` integration tests covering:
//! - `SC-003`: shared `QuantizeActivationQ8_1` deduplication across multiple `PackedContraction`s
//!   reading one source activation, plus deduplication of pre-existing duplicate quantizers.
//! - `FR-002`: baseline invariance under `MatmulPrecision::Exact` and `MatmulPrecision::Narrow`.
//! - `FR-003`: capability & cost gating (`M = 1` decode stays `Exact`, incapable SPIR-V target
//!   stays `Exact` and refuses pinned `Q8_1` with `IntegerDotUnavailable`, dense / non-integer
//!   packed formats / attention follow `Narrow`, target schedule choice across ROCm / PTX / SPIR-V).
//! - `FR-004` / `FR-014`: grouped `Indexed` MoE prefill, `ContractionEpilogue` fusion, Split-K,
//!   and `SiblingContraction` under `Q8_1`.

use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::{
    ActivationQuant, Atom, AttentionAttrs, Builder, ContractionHead, ContractionRows,
    ElementwiseBinOp, ExpertRows, Graph, IndexRange, MatmulPrecision, OpKind, OperandPrecision,
    SiblingKind, SiblingOutput, TensorType, packed_source_constants,
};
use poot_graph_plan::{
    Capability, CompileError, CompileLimits, CompileOptions, KernelChoice, PlanError, Program,
    Target, compile,
};
use poot_kernel_ir::LaneMap;
use poot_kernelgen::{ContractionSpec, KernelRequest, PackedRows, Q8_1Schedule};
use poot_quant::{PackedWeight, WeightFormat};
use poot_target::{AmdArch, Backend, DeviceCaps, MatrixUnits, Queried, SubgroupSupport};
use poot_tensor::DType;

fn rocm_gfx1151() -> Target {
    let mut caps = DeviceCaps::rocm_default();
    caps.matrix_units = Queried::Known(MatrixUnits::amd("gfx1151", 32));
    caps.register_file = AmdArch::gfx1151().register_file();
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    Target::Gpu {
        backend: Backend::AmdGcn(AmdArch::gfx1151()),
        caps,
    }
}

fn ptx_sm80() -> Target {
    let mut caps = DeviceCaps::ptx_default();
    caps.matrix_units = Queried::Known(MatrixUnits::nvidia((8, 0)));
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    Target::Gpu {
        backend: Backend::Nvptx,
        caps,
    }
}

fn ptx_sm120() -> Target {
    let mut caps = DeviceCaps::ptx_default();
    caps.matrix_units = Queried::Known(MatrixUnits::nvidia((12, 0)));
    caps.register_file =
        poot_target::RegisterFile::nvidia(12).map_or(Queried::Unknown, Queried::Known);
    caps.compute_units = Queried::Known(188);
    caps.subgroup = Queried::Known(SubgroupSupport::Present {
        min_size: 32,
        max_size: 32,
    });
    Target::Gpu {
        backend: Backend::Nvptx,
        caps,
    }
}

fn spirv_dot4() -> Target {
    let mut caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    caps.shader_features.integer_dot_product = true;
    caps.matrix_units = Queried::Known(MatrixUnits::NONE);
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps,
    }
}

fn spirv_incapable() -> Target {
    let mut caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    caps.shader_features.integer_dot_product = false;
    caps.matrix_units = Queried::Known(MatrixUnits::NONE);
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps,
    }
}

fn compile_with(graph: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    let opts = CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy);
    compile(graph, target, &opts).expect("graph must compile")
}

/// Build a graph where 3 packed projections (`formats`) read the same activation `x [m, k]` and
/// sum their outputs (with equal output width `n`) so all three remain live.
fn shared_activation_packed_graph(formats: &[WeightFormat], m: usize, n: usize, k: usize) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let mut outs = Vec::with_capacity(formats.len());
    for (idx, &format) in formats.iter().enumerate() {
        let descriptor = PackedWeight::try_new(format, [n, k]).unwrap();
        let sources: Vec<_> = packed_source_constants(&format!("w{idx}"), descriptor)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();
        let mut plan = b.append_plan(0).unwrap();
        let mut ops = vec![Atom::Value(x.id())];
        ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
        let out = plan
            .equation(
                OpKind::PackedContraction {
                    descriptor,
                    rows: ContractionRows::Blocks(1),
                    precision: OperandPrecision::Exact,
                },
                ops,
            )
            .unwrap();
        plan.declare_result(out).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        outs.push(b.commit_append(&mut prepared).unwrap());
    }
    let mut acc = outs[0];
    for &next in &outs[1..] {
        acc = b.binary(ElementwiseBinOp::Add, acc, next).unwrap();
    }
    b.finish(acc).unwrap()
}

fn count_quantize_q8_1(program: &Program) -> usize {
    program
        .planned()
        .filter(|(eqn, _)| matches!(eqn.op, OpKind::QuantizeActivationQ8_1))
        .count()
}

fn packed_q8_1_schedules(program: &Program) -> Vec<Q8_1Schedule> {
    let mut out = Vec::new();
    for (_, plan) in program.planned() {
        for d in plan.dispatches() {
            if let KernelChoice::Generated(KernelRequest::Contraction(
                ContractionSpec::PackedQ8_1(spec),
            )) = d.choice()
            {
                out.push(spec.schedule);
            }
        }
    }
    out
}

/// SC-003: three eligible packed contractions (`Q4_K`, `Q2_K`, `Q8_0`) sharing one activation under
/// `MatmulPrecision::QuantizedActivation` emit exactly ONE `OpKind::QuantizeActivationQ8_1`,
/// rewrite all three contractions to consume its shared `DType::I32` output, plan `PackedQ8_1`
/// kernels with the target's optimal schedule, and publish `Tier2Class::QuantizedActivation`.
#[test]
fn sc003_shared_activation_emits_single_quantize_q8_1_and_selects_target_schedule() {
    let formats: Vec<WeightFormat> = poot_quant::test_support::formats::packed_block_formats()
        .into_iter()
        .filter(|format| {
            matches!(
                format,
                WeightFormat::Q4_K | WeightFormat::Q2_K | WeightFormat::Q8_0
            )
        })
        .collect();
    assert_eq!(formats.len(), 3);
    let graph = shared_activation_packed_graph(&formats, 64, 128, 256);

    for (label, target, check_sched) in [
        (
            "rocm_gfx1151",
            rocm_gfx1151(),
            Box::new(|s: Q8_1Schedule| {
                matches!(
                    s,
                    Q8_1Schedule::IntMma {
                        layout: LaneMap::Rdna3,
                        ..
                    }
                )
            }) as Box<dyn Fn(Q8_1Schedule) -> bool>,
        ),
        (
            "ptx_sm80",
            ptx_sm80(),
            Box::new(|s: Q8_1Schedule| {
                matches!(
                    s,
                    Q8_1Schedule::IntMma {
                        layout: LaneMap::NvptxM16N8K16,
                        ..
                    }
                )
            }),
        ),
        (
            "spirv_dot4",
            spirv_dot4(),
            Box::new(|s: Q8_1Schedule| matches!(s, Q8_1Schedule::IntDot4 { .. })),
        ),
    ] {
        let program = compile_with(&graph, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&program),
            1,
            "{label}: expected exactly 1 shared QuantizeActivationQ8_1"
        );
        assert_eq!(
            program.numerics_class(),
            Tier2Class::QuantizedActivation,
            "{label}: numerics class must be QuantizedActivation"
        );

        let quant_id = program
            .planned()
            .find_map(|(eqn, _)| {
                matches!(eqn.op, OpKind::QuantizeActivationQ8_1).then_some(eqn.out)
            })
            .expect("single QuantizeActivationQ8_1 value");
        assert_eq!(program.graph().values()[quant_id].aval.dtype, DType::I32);

        let mut q8_readers = 0usize;
        for (eqn, _) in program.planned() {
            let is_q8_reader = matches!(
                eqn.op,
                OpKind::PackedContraction {
                    precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                    ..
                } | OpKind::ContractionEpilogue {
                    head: ContractionHead::Packed {
                        precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                        ..
                    },
                    ..
                }
            );
            if is_q8_reader {
                assert_eq!(
                    eqn.inputs[0],
                    Atom::Value(quant_id),
                    "{label}: reader must consume the single shared QuantizeActivationQ8_1 value"
                );
                q8_readers += 1;
            }
        }
        assert_eq!(q8_readers, 3, "{label}: all 3 contractions must read Q8_1");

        let schedules = packed_q8_1_schedules(&program);
        assert_eq!(schedules.len(), 3, "{label}: expected 3 PackedQ8_1 kernels");
        assert!(
            schedules.iter().all(|&s| check_sched(s)),
            "{label}: unexpected schedules {schedules:?}"
        );
    }
}

/// SC-003 (dedup): pre-existing duplicate `QuantizeActivationQ8_1` equations on the same source
/// activation are deduplicated to 1 by `quantize_activations`.
#[test]
fn duplicate_preexisting_quantize_q8_1_equations_are_deduplicated() {
    let b = Builder::for_tests();
    let (m, n, k) = (32, 64, 256);
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let d0 = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
    let d1 = PackedWeight::try_new(WeightFormat::Q2_K, [n, k]).unwrap();
    let s0: Vec<_> = packed_source_constants("w0", d0)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let s1: Vec<_> = packed_source_constants("w1", d1)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let q0 = plan
        .equation(OpKind::QuantizeActivationQ8_1, vec![Atom::Value(x.id())])
        .unwrap();
    let q1 = plan
        .equation(OpKind::QuantizeActivationQ8_1, vec![Atom::Value(x.id())])
        .unwrap();
    let mut ops0 = vec![Atom::Value(q0.id())];
    ops0.extend(s0.iter().map(|s| Atom::Value(s.id())));
    let o0 = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: d0,
                rows: ContractionRows::Blocks(1),
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            },
            ops0,
        )
        .unwrap();
    let mut ops1 = vec![Atom::Value(q1.id())];
    ops1.extend(s1.iter().map(|s| Atom::Value(s.id())));
    let o1 = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: d1,
                rows: ContractionRows::Blocks(1),
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            },
            ops1,
        )
        .unwrap();
    let sum = plan
        .equation(
            OpKind::Binary(ElementwiseBinOp::Add),
            vec![Atom::Value(o0.id()), Atom::Value(o1.id())],
        )
        .unwrap();
    plan.declare_result(sum).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prepared).unwrap();
    let graph = b.finish(out).unwrap();

    let program = compile_with(&graph, &rocm_gfx1151(), MatmulPrecision::Exact);
    assert_eq!(count_quantize_q8_1(&program), 1);
    assert_eq!(packed_q8_1_schedules(&program).len(), 2);
}

/// FR-002: `Exact` and `Narrow` never insert `QuantizeActivationQ8_1` or plan `PackedQ8_1`.
#[test]
fn fr002_exact_and_narrow_never_emit_q8_1_ops_or_kernels() {
    let graph =
        shared_activation_packed_graph(&[WeightFormat::Q4_K, WeightFormat::Q2_K], 64, 128, 256);
    for target in [rocm_gfx1151(), ptx_sm80(), spirv_dot4()] {
        for policy in [MatmulPrecision::Exact, MatmulPrecision::Narrow] {
            let program = compile_with(&graph, &target, policy);
            assert_eq!(count_quantize_q8_1(&program), 0);
            assert!(packed_q8_1_schedules(&program).is_empty());
        }
    }
}

/// FR-003: `M = 1` decode GEMV stays `Exact`, incapable SPIR-V target stays `Exact` (and refuses
/// pinned `Q8_1` with `IntegerDotUnavailable`), and non-eligible formats / dense / attention
/// follow `Narrow` instead of `Q8_1`.
#[test]
fn fr003_capability_cost_and_format_gating() {
    // 1. M = 1 decode stays Exact under QuantizedActivation.
    let decode = shared_activation_packed_graph(&[WeightFormat::Q4_K], 1, 128, 256);
    let decode_prog = compile_with(
        &decode,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&decode_prog), 0);
    assert!(packed_q8_1_schedules(&decode_prog).is_empty());

    // 2. Incapable SPIR-V target (integer_dot_product=false, matrix_units=NONE) stays Exact.
    let prefill = shared_activation_packed_graph(&[WeightFormat::Q4_K], 64, 128, 256);
    let inc_prog = compile_with(
        &prefill,
        &spirv_incapable(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&inc_prog), 0);
    assert!(packed_q8_1_schedules(&inc_prog).is_empty());

    // 3. Pinning Q8_1 directly against incapable SPIR-V refuses with IntegerDotUnavailable.
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![32, 256])).unwrap();
    let desc = PackedWeight::try_new(WeightFormat::Q4_K, [64, 256]).unwrap();
    let sources: Vec<_> = packed_source_constants("w", desc)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let qx = plan
        .equation(OpKind::QuantizeActivationQ8_1, vec![Atom::Value(x.id())])
        .unwrap();
    let mut ops = vec![Atom::Value(qx.id())];
    ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Blocks(1),
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            },
            ops,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    let pinned_q8 = b.finish(res).unwrap();

    let err = compile(
        &pinned_q8,
        &spirv_incapable(),
        &CompileOptions::new(CompileLimits::STANDARD),
    )
    .expect_err("incapable SPIR-V must refuse pinned Q8_1");
    let is_int_dot_refusal = matches!(
        err,
        CompileError::Plan(ref pe)
            if matches!(
                pe.as_ref(),
                PlanError::Refused(r)
                    if matches!(r.missing, Capability::KernelResources(_))
                        && format!("{:?}", r.missing).contains("IntegerDotUnavailable")
            )
    );
    assert!(
        is_int_dot_refusal,
        "expected IntegerDotUnavailable refusal, got {err:?}"
    );

    // 4. Non-integer codebook/float packed formats (MXFP4, IQ4_NL) do not select Q8_1.
    for fmt in [WeightFormat::Mxfp4, WeightFormat::Iq4_Nl] {
        let g = shared_activation_packed_graph(&[fmt], 64, 128, 256);
        let prog = compile_with(&g, &rocm_gfx1151(), MatmulPrecision::QuantizedActivation);
        assert_eq!(count_quantize_q8_1(&prog), 0, "{fmt:?} must not use Q8_1");
        assert!(packed_q8_1_schedules(&prog).is_empty());
    }

    // 5. Dense contractions and Attention follow Narrow under QuantizedActivation (not Q8_1).
    let b = Builder::for_tests();
    let dx = b.constant("x", TensorType::f32(vec![64, 256])).unwrap();
    let dw = b.constant("w", TensorType::f32(vec![256, 256])).unwrap();
    let dout = b.matmul(dx, b.transpose(dw, vec![1, 0]).unwrap()).unwrap();
    let dense_g = b.finish(dout).unwrap();
    let dense_prog = compile_with(
        &dense_g,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&dense_prog), 0);
    let dense_prec = dense_prog
        .planned()
        .find_map(|(eqn, _)| {
            matches!(eqn.op, OpKind::DenseContraction { .. })
                .then(|| eqn.op.operand_precision())
                .flatten()
        })
        .expect("dense contraction");
    assert!(
        dense_prec.fragment_dtype().is_some(),
        "dense contraction must follow Narrow, got {dense_prec:?}"
    );

    let b = Builder::for_tests();
    let q = b
        .constant("q", TensorType::f32(vec![1, 8, 256, 64]))
        .unwrap();
    let k = b
        .constant("k", TensorType::new(vec![1, 4, 256, 64], DType::F16))
        .unwrap();
    let v = b
        .constant("v", TensorType::new(vec![1, 4, 256, 64], DType::F16))
        .unwrap();
    let mask = b
        .constant("m", TensorType::f32(vec![1, 1, 256, 256]))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let aout = plan
        .equation(
            OpKind::Attention(AttentionAttrs::new(2, 0.125, None)),
            [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
        )
        .unwrap();
    plan.declare_result(aout).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let ares = b.commit_append(&mut prepared).unwrap();
    let attn_g = b.finish(ares).unwrap();
    let attn_prog = compile_with(
        &attn_g,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&attn_prog), 0);
}

/// Grouped `Indexed` MoE prefill, fused `ContractionEpilogue`, Split-K, and pinned
/// `SiblingContraction` compile cleanly onto `Q8_1` kernels.
#[test]
fn grouped_indexed_epilogue_split_k_and_sibling_compile_under_q8_1() {
    // 1. Grouped Indexed MoE prefill (Q4_K, 4 experts, 64 rows).
    let b = Builder::for_tests();
    let (experts, m, n, k) = (4usize, 64usize, 128usize, 256usize);
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let desc = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
    let sources: Vec<_> = desc
        .sources()
        .into_iter()
        .enumerate()
        .map(|(i, role)| {
            let ty = poot_graph_ir::packed_stack_source_type(desc, experts, role);
            b.constant(&format!("we_{i}"), ty).unwrap()
        })
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let mut ops = vec![Atom::Value(x.id()), Atom::Value(ids.id())];
    ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Indexed {
                    experts,
                    rows: ExpertRows::PerRow,
                },
                precision: OperandPrecision::Exact,
            },
            ops,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    let moe_g = b.finish(res).unwrap();

    let moe_prog = compile_with(
        &moe_g,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&moe_prog), 1);
    assert!(
        moe_prog
            .planned()
            .any(|(eqn, _)| matches!(eqn.op, OpKind::ExpertGroup { .. })),
        "grouped MoE must insert ExpertGroup"
    );
    let has_indexed_q8 = moe_prog.planned().any(|(_, plan)| {
        plan.dispatches().iter().any(|d| {
            matches!(
                d.choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::PackedQ8_1(spec)))
                    if spec.rows == PackedRows::Indexed
            )
        })
    });
    assert!(has_indexed_q8, "expected PackedQ8_1(Indexed) kernel");

    // 2. ContractionEpilogue fusion onto PackedQ8_1 head (bias add).
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![64, 256])).unwrap();
    let bias = b.constant("bias", TensorType::f32(vec![128])).unwrap();
    let desc = PackedWeight::try_new(WeightFormat::Q4_K, [128, 256]).unwrap();
    let sources: Vec<_> = packed_source_constants("w", desc)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let mut ops = vec![Atom::Value(x.id())];
    ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
    let head = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Blocks(1),
                precision: OperandPrecision::Exact,
            },
            ops,
        )
        .unwrap();
    plan.declare_result(head).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let head = b.commit_append(&mut prepared).unwrap();
    let biased = b.binary(ElementwiseBinOp::Add, head, bias).unwrap();
    let epi_g = b.finish(biased).unwrap();
    let epi_prog = compile_with(
        &epi_g,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&epi_prog), 1);
    let has_epi_q8 = epi_prog.planned().any(|(_, plan)| {
        plan.dispatches().iter().any(|d| {
            matches!(
                d.choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::PackedQ8_1(spec)))
                    if spec.epilogue.is_some()
            )
        })
    });
    assert!(has_epi_q8, "bias add must fuse into PackedQ8_1 epilogue");

    // 3. Low-CTA small-N prefill (N >= 64, M >= 16) triggers Split-K (2 dispatches: stage-1
    //    PackedQ8_1 + reduce).
    let split_g = shared_activation_packed_graph(&[WeightFormat::Q4_K], 16, 64, 4096);
    let split_prog = compile_with(
        &split_g,
        &rocm_gfx1151(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(count_quantize_q8_1(&split_prog), 1);
    let has_split_k = split_prog.planned().any(|(_, plan)| {
        let ds = plan.dispatches();
        ds.len() == 2
            && matches!(
                ds[0].choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::PackedQ8_1(spec)))
                    if spec.meta.get(5).copied().unwrap_or(1) > 1
            )
    });
    assert!(
        has_split_k,
        "small-N deep-K prefill must trigger Split-K on PackedQ8_1"
    );

    // 4. Pinned SiblingContraction(Packed, Separate, Q8_1) plans onto SiblingQ8_1.
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![1, 256])).unwrap();
    let d0 = PackedWeight::try_new(WeightFormat::Q4_K, [64, 256]).unwrap();
    let d1 = PackedWeight::try_new(WeightFormat::Q4_K, [64, 256]).unwrap();
    let s0: Vec<_> = packed_source_constants("w0", d0)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let s1: Vec<_> = packed_source_constants("w1", d1)
        .into_iter()
        .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let qx = plan
        .equation(OpKind::QuantizeActivationQ8_1, vec![Atom::Value(x.id())])
        .unwrap();
    let mut ops = vec![Atom::Value(qx.id())];
    ops.extend(s0.iter().map(|s| Atom::Value(s.id())));
    ops.extend(s1.iter().map(|s| Atom::Value(s.id())));
    let sib = plan
        .equation(
            OpKind::SiblingContraction {
                kind: SiblingKind::Packed {
                    descriptors: vec![d0, d1],
                },
                prologue: None,
                output: SiblingOutput::Separate {
                    epilogues: vec![None, None],
                },
                precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
            },
            ops,
        )
        .unwrap();
    let side = plan
        .equation(
            OpKind::SideOutput {
                index: 0,
                ty: TensorType::f32(vec![1, 64]),
            },
            vec![Atom::Value(sib.id())],
        )
        .unwrap();
    let sum = plan
        .equation(
            OpKind::Binary(ElementwiseBinOp::Add),
            vec![Atom::Value(sib.id()), Atom::Value(side.id())],
        )
        .unwrap();
    plan.declare_result(sum).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    let sib_g = b.finish(res).unwrap();

    let sib_prog = compile_with(&sib_g, &rocm_gfx1151(), MatmulPrecision::Exact);
    let has_sib_q8 = sib_prog.planned().any(|(_, plan)| {
        plan.dispatches().iter().any(|d| {
            matches!(
                d.choice(),
                KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::SiblingQ8_1(
                    _
                )))
            )
        })
    });
    assert!(
        has_sib_q8,
        "pinned SiblingContraction(Q8_1) must plan SiblingQ8_1"
    );
}

/// Helper to build a single grouped `Indexed` MoE `PackedContraction` graph.
fn indexed_moe_packed_graph(
    format: WeightFormat,
    experts: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let ids = b
        .constant_ranged(
            "ids",
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).unwrap(),
        )
        .unwrap();
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let sources: Vec<_> = desc
        .sources()
        .into_iter()
        .enumerate()
        .map(|(i, role)| {
            let ty = poot_graph_ir::packed_stack_source_type(desc, experts, role);
            b.constant(&format!("we_{i}"), ty).unwrap()
        })
        .collect();
    let mut plan = b.append_plan(0).unwrap();
    let mut ops = vec![Atom::Value(x.id()), Atom::Value(ids.id())];
    ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
    let out = plan
        .equation(
            OpKind::PackedContraction {
                descriptor: desc,
                rows: ContractionRows::Indexed {
                    experts,
                    rows: ExpertRows::PerRow,
                },
                precision: OperandPrecision::Exact,
            },
            ops,
        )
        .unwrap();
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let res = b.commit_append(&mut prepared).unwrap();
    b.finish(res).unwrap()
}

/// FR-003 float-MMA cost and precision gate:
/// On targets that also have float16/bf16 matrix units (`gfx1151`, `sm_120`),
/// `MatmulPrecision::QuantizedActivation`:
/// - declines `Q8_1` and routes to `Narrow` when `N = 48 < 64` (small-`N` GDN gate shape),
/// - declines `Q8_1` and routes to `Narrow` when `M = 8 < 16` (underfills one 16-row wave),
/// - declines `Q8_1` and routes to `Narrow` on sparse grouped MoE (`M = 128, experts = 32`,
///   average `4 < 16` rows/expert),
/// - selects `Q8_1` on dense `M = 128, N = 256, K = 512` and dense grouped MoE
///   (`M = 64, experts = 4`, average `16 >= 16` rows/expert),
/// - and STILL selects `Q8_1` for `N = 48` on a target without float matrix units (`spirv_dot4`).
///
/// Mutation: remove the `out_per_block < 64`, `m_per_block < 16`, or `m_per_block < 16 * experts`
/// checks in `Q8_1Shape::runs_quantized_activation`; the corresponding decline assertion fails.
/// Mutation: apply those checks unconditionally without checking `has_float_mma`; the `spirv_dot4`
/// `N = 48` assertion fails.
#[test]
fn fr003_float_mma_cost_and_precision_gate() {
    let small_n = shared_activation_packed_graph(&[WeightFormat::Q4_K], 64, 48, 256);
    let small_m = shared_activation_packed_graph(&[WeightFormat::Q4_K], 8, 128, 256);
    let dense_ok = shared_activation_packed_graph(&[WeightFormat::Q4_K], 128, 256, 512);
    let sparse_moe = indexed_moe_packed_graph(WeightFormat::Q2_K, 32, 128, 128, 256);
    let dense_moe = indexed_moe_packed_graph(WeightFormat::Q4_K, 4, 64, 128, 256);

    for (label, target) in [("rocm_gfx1151", rocm_gfx1151()), ("ptx_sm120", ptx_sm120())] {
        // 1. N = 48 < 64 declines Q8_1 -> selects Narrow (F16/BF16 fragment).
        let prog_n48 = compile_with(&small_n, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&prog_n48),
            0,
            "{label}: N=48 must decline Q8_1"
        );
        assert!(packed_q8_1_schedules(&prog_n48).is_empty());
        let prec_n48 = prog_n48
            .planned()
            .find_map(|(eqn, _)| {
                matches!(eqn.op, OpKind::PackedContraction { .. })
                    .then(|| eqn.op.operand_precision())
                    .flatten()
            })
            .expect("packed contraction");
        assert!(
            prec_n48.fragment_dtype().is_some(),
            "{label}: N=48 must fall back to Narrow, got {prec_n48:?}"
        );

        // 2. M = 8 < 16 declines Q8_1 -> selects Narrow.
        let prog_m8 = compile_with(&small_m, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&prog_m8),
            0,
            "{label}: M=8 must decline Q8_1"
        );
        assert!(packed_q8_1_schedules(&prog_m8).is_empty());

        // 3. Sparse grouped MoE (M = 128, experts = 32 -> 4 rows/expert < 16) declines Q8_1.
        let prog_sparse = compile_with(&sparse_moe, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&prog_sparse),
            0,
            "{label}: sparse MoE (4 rows/expert) must decline Q8_1"
        );
        assert!(packed_q8_1_schedules(&prog_sparse).is_empty());

        // 4. Dense M = 128, N = 256, K = 512 selects Q8_1.
        let prog_dense = compile_with(&dense_ok, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&prog_dense),
            1,
            "{label}: dense 128x256x512 must select Q8_1"
        );
        assert_eq!(packed_q8_1_schedules(&prog_dense).len(), 1);

        // 5. Dense grouped MoE (M = 64, experts = 4 -> 16 rows/expert >= 16) selects Q8_1.
        let prog_dense_moe =
            compile_with(&dense_moe, &target, MatmulPrecision::QuantizedActivation);
        assert_eq!(
            count_quantize_q8_1(&prog_dense_moe),
            1,
            "{label}: dense MoE (16 rows/expert) must select Q8_1"
        );
        assert_eq!(packed_q8_1_schedules(&prog_dense_moe).len(), 1);
    }

    // 6. On a target without float matrix units (`spirv_dot4`), N = 48 STILL selects Q8_1.
    let dot4_n48 = compile_with(
        &small_n,
        &spirv_dot4(),
        MatmulPrecision::QuantizedActivation,
    );
    assert_eq!(
        count_quantize_q8_1(&dot4_n48),
        1,
        "non-float-MMA target must still select Q8_1 for N=48"
    );
    assert_eq!(packed_q8_1_schedules(&dot4_n48).len(), 1);
}
