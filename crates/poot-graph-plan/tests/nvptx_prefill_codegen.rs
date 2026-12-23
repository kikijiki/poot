//! POOT-1759 (SC-001): end-to-end NVPTX prefill planning and codegen verification.
//!
//! Drives the production `poot_graph_plan::compile` and `poot_codegen::compile` (`emit_llvm_ir -> opt -O2 -> llc`)
//! on `Qwen3-4B` prefill shapes over `sm_120` NVPTX caps, verifying:
//! 1. `DenseTiled` (`BF16`) and `Packed` `FragmentTiled` (`Q4_K`) prefill dispatches carry `:u32` plan keys and
//!    `IndexWidth::U32`, with zero `div.u64`/`rem.u64` in compiled `.ptx`.
//! 2. Vectorized global staging (`ld.global.v4.*` / `ld.global.v2.*`) is emitted in `.ptx`.
//! 3. Default `MatmulPrecision::Narrow` preserves `POOT-1458`'s `FragmentDtype::F16` policy on `BF16` weights
//!    where an `F16` matrix unit exists (preserving Tier-3 KL on checkpoints like `gemma-3-1b-it`), while
//!    matching `PackedWords` staging (`DType::F16` weights -> `F16` fragments, `Bf16`-only targets -> `Bf16`
//!    fragments) stages packed words directly with zero conversion ops in PTX.
//! 4. `Attention` (`Tiled`) and `Scan` (`DeltaRule`) also narrow to `:u32` on NVPTX when proven in-bounds, while
//!    unbounded/paged/indexed/oversized workloads stay on `IndexWidth::Native`.

use std::num::NonZeroUsize;

use poot_codegen::{
    CodegenTarget, compile as codegen_compile, compile_kernel, kernel_handle,
    nvptx_dynamic_shared_bytes,
};
use poot_graph_ir::test_support::scan::ScanFixture;
use poot_graph_ir::{
    Atom, AttentionAttrs, Builder, FragmentDtype, Graph, KeyLayout, MatmulPrecision, OpKind,
    OperandPrecision, TensorType,
};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Program, Target, compile};
use poot_kernel_ir::{IndexBound, IndexWidth, Terminator};
use poot_kernelgen::{
    AttentionMicro, AttentionSchedule, AttentionSink, AttentionSpec, BodyUse, ContractionSpec,
    KernelRequest, KeyBound, KeyWalk, KvLane, MaskKind, PackedRows, Schedule, ScoreTransform,
};
use poot_quant::{GroupMap, PackedWeight, WeightFormat};
use poot_target::{
    Backend, DeviceCaps, FragmentConfig, FragmentLayout, LaneMap, MatrixUnits, Queried,
    RegisterFile,
};
use poot_tensor::DType;
use poot_test_util::toolchain::require_tools;

/// `sm_120` NVPTX device caps with opt-in dynamic shared memory (`101,376` B) and declared `NvptxM16N8K16`
/// Tensor Cores (`F16` and `Bf16` at equal FMA rate).
fn ptx_sm120() -> Target {
    Target::Gpu {
        backend: Backend::Nvptx,
        caps: poot_test_util::device_caps::ptx_sm120(),
    }
}

fn compile_program(g: &Graph, target: &Target, policy: MatmulPrecision) -> Program {
    compile(
        g,
        target,
        &CompileOptions::new(CompileLimits::STANDARD).with_matmul_precision(policy),
    )
    .expect("program compiles")
}

fn dense_float_projection(m: usize, k: usize, n: usize, dtype: DType) -> Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let w = b.constant("w", TensorType::new(vec![n, k], dtype)).unwrap();
    let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
    b.finish(out).unwrap()
}

fn dense_bf16_projection(m: usize, k: usize, n: usize) -> Graph {
    dense_float_projection(m, k, n, DType::BF16)
}

fn packed_q4k_projection(m: usize, k: usize, n: usize) -> Graph {
    let descriptor = PackedWeight::try_new(WeightFormat::Q4_K, [n, k]).unwrap();
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
    let out = poot_graph_ir::test_support::packed_graphs::packed_linear(
        &b, x, "layer", descriptor, None, None,
    )
    .unwrap();
    b.finish(out).unwrap()
}

fn lower_to_ptx(body: &poot_kernel_ir::Body, tag: &str) -> String {
    let dir = std::env::temp_dir()
        .join("poot-nvptx-prefill-codegen")
        .join(format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("{tag}.ptx"));
    codegen_compile(body, CodegenTarget::Nvptx, &out).expect("NVPTX codegen succeeds");
    let ptx = std::fs::read_to_string(&out).expect("PTX output is readable UTF-8");
    let _ = std::fs::remove_dir_all(&dir);
    ptx
}

fn ptx_opcode_lines<'a>(ptx: &'a str, needle: &str) -> Vec<&'a str> {
    ptx.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//") && line.contains(needle))
        .collect()
}

fn has_vector_global_load(ptx: &str) -> bool {
    ptx.lines().map(str::trim).any(|line| {
        !line.starts_with("//")
            && line.starts_with("ld.global.")
            && (line.contains(".v4.") || line.contains(".v2."))
    })
}

/// SC-001 (BF16 dense prefill): `Qwen3-4B` `DenseTiled` `BF16` projections (`M=512`, `K=2560`, `N=9728` and
/// `N=4096`) on `sm_120` NVPTX compile to:
/// - `Schedule::FragmentTiled` with `FragmentDtype::F16` (preserving `POOT-1458`'s KL policy)
/// - `:u32` dispatch cache key and `IndexWidth::U32`
/// - zero `div.u64` / `rem.u64` in compiled PTX
/// - vectorized global staging loads (`ld.global.v4.*` / `ld.global.v2.*`)
/// - `f16` Tensor Core `mma.sync.aligned.m16n8k16` and `ldmatrix.sync.aligned.m8n8.x4` instructions.
///
/// Mutation: revert `poot_kernelgen::index_bound` for `ContractionSpec::DenseTiled` to `None`; the `:u32` key
/// assertion fails immediately and PTX re-introduces 64-bit integer division/modulo.
#[test]
fn qwen3_4b_bf16_dense_tiled_nvptx_codegen() {
    require_tools(&["llc", "opt"]);

    let target = ptx_sm120();
    for (label, m, k, n) in [
        ("gate_up_512", 512, 2560, 9728),
        ("q_proj_512", 512, 2560, 4096),
    ] {
        let program = compile_program(
            &dense_bf16_projection(m, k, n),
            &target,
            MatmulPrecision::Narrow,
        );
        let (eqn, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::DenseContraction { .. }))
            .unwrap_or_else(|| panic!("{label}: DenseContraction not planned"));
        let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(spec))) =
            program.kernel_choice(eqn)
        else {
            panic!(
                "{label}: expected DenseTiled, got {:?}",
                program.kernel_choice(eqn)
            );
        };
        let Schedule::FragmentTiled { tile, .. } = spec.schedule else {
            panic!("{label}: expected FragmentTiled, got {:?}", spec.schedule);
        };
        assert_eq!(
            tile.dtype,
            FragmentDtype::F16,
            "{label}: default Narrow on sm_120 preserves POOT-1458 F16 fragments"
        );
        assert_eq!(
            eqn.op.operand_precision(),
            Some(OperandPrecision::Narrow(FragmentDtype::F16)),
            "{label}: equation precision must be Narrow(F16)"
        );

        let dispatch = plan.single().expect("single tiled dispatch");
        assert!(
            dispatch.key().ends_with(":u32"),
            "{label}: expected :u32 dispatch cache key, got {}",
            dispatch.key()
        );
        assert!(
            matches!(dispatch.body().index_width, IndexWidth::U32(_)),
            "{label}: expected IndexWidth::U32, got {:?}",
            dispatch.body().index_width
        );

        let ptx = lower_to_ptx(dispatch.body(), &format!("bf16-{label}"));
        let div64 = ptx_opcode_lines(&ptx, "div.u64");
        let rem64 = ptx_opcode_lines(&ptx, "rem.u64");
        assert!(
            div64.is_empty() && rem64.is_empty(),
            "{label}: expected zero div.u64/rem.u64 in PTX, got div64={div64:?}, rem64={rem64:?}"
        );
        assert!(
            has_vector_global_load(&ptx),
            "{label}: expected ld.global.v4.* or ld.global.v2.* in PTX"
        );
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
            "{label}: expected f16 Tensor Core mma.sync.aligned.m16n8k16 instructions in PTX"
        );
        assert!(
            ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"),
            "{label}: expected ldmatrix.sync.aligned.m8n8.x4.shared.b16 in PTX"
        );
        assert!(
            !ptx.contains("wmma."),
            "{label}: expected zero legacy wmma.* instructions in PTX"
        );
        // POOT-1759: Single-stage NVPTX K-loop must keep next-round global loads ahead of mma.sync
        // (preventing LLVM opt -O2 from sinking ld.global past mma.sync) and coalesce BF16 weight loads/stores
        // into 128-bit ld.global.v4.b32 / st.shared.v4.b32 with zero scalar st.shared.b32 splits.
        let after_prologue_bar = ptx
            .find("bar.sync")
            .expect("prologue bar.sync before K-loop");
        let k_loop = &ptx[after_prologue_bar..];
        let first_loop_ld = k_loop
            .find("ld.global.v4.b32")
            .expect("K-loop must issue 128-bit ld.global.v4.b32");
        let first_loop_mma = k_loop
            .find("mma.sync.")
            .expect("K-loop must contain mma.sync");
        assert!(
            first_loop_ld < first_loop_mma,
            "{label}: K-loop ld.global.v4.b32 must precede mma.sync (ld={first_loop_ld}, mma={first_loop_mma})"
        );
        assert!(
            k_loop.contains("st.shared.v4.b32"),
            "{label}: BF16 weight staging must coalesce to st.shared.v4.b32"
        );
        assert!(
            !ptx.contains("ld.global.v2."),
            "{label}: whole-round BF16 staging must not emit 64-bit ld.global.v2.*"
        );
        assert!(
            !ptx.contains("st.shared.b32"),
            "{label}: must not split packed LDS stores into scalar st.shared.b32"
        );
    }
}

/// SC-001 (Q4_K packed prefill): `Qwen3-4B` `Packed` `FragmentTiled` `Q4_K` projection (`M=512`, `K=2560`, `N=9728`)
/// on `sm_120` NVPTX compiles to:
/// - `Schedule::FragmentTiled` with `FragmentDtype::F16`
/// - `:u32` dispatch cache key and `IndexWidth::U32`
/// - zero `div.u64` / `rem.u64` in compiled PTX
/// - vectorized global staging loads (`ld.global.v4.*` / `ld.global.v2.*`).
///
/// Mutation: revert `poot_kernelgen::index_bound` for `ContractionSpec::Packed` tiled schedules to `None`; the `:u32`
/// key assertion fails immediately.
#[test]
fn qwen3_4b_q4k_packed_fragment_tiled_nvptx_codegen() {
    require_tools(&["llc", "opt"]);

    let target = ptx_sm120();
    let program = compile_program(
        &packed_q4k_projection(512, 2560, 9728),
        &target,
        MatmulPrecision::Narrow,
    );
    let (eqn, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::PackedContraction { .. }))
        .expect("PackedContraction planned");
    let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(spec))) =
        program.kernel_choice(eqn)
    else {
        panic!("expected Packed, got {:?}", program.kernel_choice(eqn));
    };
    let Schedule::FragmentTiled { tile, .. } = spec.schedule else {
        panic!("expected FragmentTiled, got {:?}", spec.schedule);
    };
    assert_eq!(
        tile.dtype,
        FragmentDtype::F16,
        "Q4_K packed weights keep F16 fragments"
    );

    let dispatch = plan.single().expect("single packed tiled dispatch");
    assert!(
        dispatch.key().ends_with(":u32"),
        "expected :u32 dispatch cache key, got {}",
        dispatch.key()
    );
    assert!(
        matches!(dispatch.body().index_width, IndexWidth::U32(_)),
        "expected IndexWidth::U32, got {:?}",
        dispatch.body().index_width
    );

    let ptx = lower_to_ptx(dispatch.body(), "q4k-gate-up-512");
    let div64 = ptx_opcode_lines(&ptx, "div.u64");
    let rem64 = ptx_opcode_lines(&ptx, "rem.u64");
    assert!(
        div64.is_empty() && rem64.is_empty(),
        "expected zero div.u64/rem.u64 in Q4_K PTX, got div64={div64:?}, rem64={rem64:?}"
    );
    assert!(
        has_vector_global_load(&ptx),
        "expected vectorized global loads (ld.global.v4.* / ld.global.v2.*) in Q4_K PTX"
    );
}

/// `Attention` (`Tiled`) and `Scan` (`DeltaRule`) narrow to `:u32` on NVPTX when proven in-bounds, while unbounded
/// requests (`Paged` attention, `Indexed` packed, `Planar` GPTQ) and out-of-bounds buffer lengths stay `Native`.
#[test]
fn nvptx_index_width_narrows_attention_and_scan_and_preserves_safety_for_large_or_unbounded() {
    let target = ptx_sm120();

    // Prefill attention (Qwen3-4B head geometry: 32 Q heads, 8 KV heads, head_dim=128, seq=512).
    let attn_graph = {
        let (hq, hkv, seq, d) = (32usize, 8usize, 512usize, 128usize);
        let b = Builder::for_tests();
        let q = b
            .constant("q", TensorType::f32(vec![1, hq, seq, d]))
            .unwrap();
        let k = b
            .constant("k", TensorType::f32(vec![1, hkv, seq, d]))
            .unwrap();
        let v = b
            .constant("v", TensorType::f32(vec![1, hkv, seq, d]))
            .unwrap();
        let mask = b
            .constant("mask", TensorType::f32(vec![1, 1, seq, seq]))
            .unwrap();
        let mut plan = b.append_plan(0).unwrap();
        let out = plan
            .equation(
                OpKind::Attention(AttentionAttrs::new(
                    hq / hkv,
                    (d as f32).recip().sqrt(),
                    None,
                )),
                [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
            )
            .expect("the attention types");
        plan.declare_result(out).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let out = b.commit_append(&mut prepared).unwrap();
        b.finish(out).unwrap()
    };
    let attn_prog = compile_program(&attn_graph, &target, MatmulPrecision::Narrow);
    let (_, attn_plan) = attn_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("Attention planned");
    let attn_dispatch = attn_plan.single().expect("single tiled attention dispatch");
    assert!(
        attn_dispatch.key().ends_with(":u32"),
        "expected :u32 attention cache key, got {}",
        attn_dispatch.key()
    );
    assert!(matches!(
        attn_dispatch.body().index_width,
        IndexWidth::U32(_)
    ));

    // Streaming DeltaRule scan (16 heads, seq=48 < 64 chunk threshold, d=64, chunk=16).
    let scan_graph = ScanFixture::delta_rule(16, 48, 64, 16).packed_graph().graph;
    let scan_prog = compile_program(&scan_graph, &target, MatmulPrecision::Narrow);
    let (_, scan_plan) = scan_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Scan(_)))
        .expect("Scan planned");
    let scan_dispatch = scan_plan.single().expect("single scan dispatch");
    assert!(
        scan_dispatch.key().ends_with(":u32"),
        "expected :u32 scan cache key, got {}",
        scan_dispatch.key()
    );
    assert!(matches!(
        scan_dispatch.body().index_width,
        IndexWidth::U32(_)
    ));

    // Safety: Indexed packed, Planar GPTQ, and Paged attention have no static index bound (`None`),
    // and oversized buffer lengths exceed `IndexBound::fits_u32` so they never narrow.
    let sample_prog = compile_program(
        &packed_q4k_projection(64, 256, 256),
        &target,
        MatmulPrecision::Exact,
    );
    let tiled_sched = sample_prog
        .planned()
        .find_map(|(eqn, _)| match sample_prog.kernel_choice(eqn) {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(spec))) => {
                Some(spec.schedule)
            }
            _ => None,
        })
        .expect("sample packed tiled schedule");
    assert!(matches!(tiled_sched, Schedule::RegisterTiled { .. }));
    let indexed_req =
        KernelRequest::Contraction(ContractionSpec::Packed(poot_kernelgen::PackedContraction {
            format: WeightFormat::Q4_K,
            rows: PackedRows::Indexed,
            schedule: tiled_sched,
            epilogue: None,
            grid: [1, 1, 1],
            meta: vec![256, 256],
            precision: OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
    assert_eq!(poot_kernelgen::index_bound(&indexed_req), None);

    let planar_req =
        KernelRequest::Contraction(ContractionSpec::Packed(poot_kernelgen::PackedContraction {
            format: WeightFormat::Gptq {
                groups: GroupMap::Indexed {
                    groups: std::num::NonZeroUsize::new(2).unwrap(),
                },
            },
            rows: PackedRows::Blocks,
            schedule: tiled_sched,
            epilogue: None,
            grid: [1, 1, 1],
            meta: vec![256, 256],
            precision: OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
    assert_eq!(poot_kernelgen::index_bound(&planar_req), None);

    let paged_attn_req = KernelRequest::Attention(AttentionSpec {
        batch: 1,
        hq: 8,
        n_rep: 1,
        lq: 64,
        lk: 512,
        dk: 64,
        dv: 64,
        key: KeyLayout::Paged {
            block: NonZeroUsize::new(16).unwrap(),
        },
        score: ScoreTransform::Scale {
            scale_bits: (64.0f32).recip().sqrt().to_bits(),
        },
        mask: MaskKind::Broadcast,
        bound: KeyBound::Static,
        sink: AttentionSink::Absent,
        schedule: AttentionSchedule::Streaming {
            lanes: 64,
            walk: KeyWalk {
                cluster: 16,
                run: 4,
            },
        },
        kv: KvLane::F32,
        precision: OperandPrecision::Exact,
    });
    assert_eq!(poot_kernelgen::index_bound(&paged_attn_req), None);

    let dense_bound = IndexBound {
        scale: 2,
        slack: 1024,
    };
    assert!(dense_bound.fits_u32(1_000_000_000));
    assert!(!dense_bound.fits_u32((u32::MAX as u64) / 2));
}

/// Default `MatmulPrecision::Narrow` preserves `FragmentDtype::F16` on `sm_120` and RADV Vulkan (`POOT-1458`),
/// while matching `PackedWords` (`F16` weights under `F16` fragments, or `BF16` weights on a `Bf16`-only unit)
/// stage packed words directly with `:u32` keys, zero `div.u64`/`rem.u64`, and vectorized global loads.
#[test]
fn default_narrow_preserves_f16_and_matching_packed_words_stage_directly() {
    require_tools(&["llc", "opt"]);

    let bf16_graph = dense_bf16_projection(512, 2560, 4096);

    // 1. Default Narrow on sm_120 preserves POOT-1458's F16 fragment ranking for BF16 weights.
    let sm120 = compile_program(&bf16_graph, &ptx_sm120(), MatmulPrecision::Narrow);
    let sm120_prec = sm120
        .planned()
        .find_map(|(eqn, _)| match eqn.op {
            OpKind::DenseContraction { precision, .. } => Some(precision),
            _ => None,
        })
        .expect("sm120 DenseContraction");
    assert_eq!(sm120_prec, OperandPrecision::Narrow(FragmentDtype::F16));

    // 2. RADV Vulkan (F16-only cooperative matrix, two_byte_floats = F16_ONLY): picks F16.
    let radv_caps = poot_test_util::device_caps::vulkan_rdna3_igpu();
    assert_eq!(
        radv_caps.two_byte_floats,
        poot_target::TwoByteFloats::F16_ONLY
    );
    let radv_target = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: radv_caps,
    };
    let radv = compile_program(&bf16_graph, &radv_target, MatmulPrecision::Narrow);
    let radv_prec = radv
        .planned()
        .find_map(|(eqn, _)| match eqn.op {
            OpKind::DenseContraction { precision, .. } => Some(precision),
            _ => None,
        })
        .expect("radv DenseContraction");
    assert_eq!(radv_prec, OperandPrecision::Narrow(FragmentDtype::F16));

    // 3. Bf16-only matrix unit stages BF16Packed directly into Bf16 fragments with zero f16 conversions.
    let bf16_only_target = Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            matrix_units: Queried::Known(MatrixUnits::of([FragmentConfig::m16n16k16(
                FragmentDtype::Bf16,
                FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                32,
                FragmentConfig::ANY_WAVES,
                Queried::Known(64),
            )])),
            register_file: RegisterFile::nvidia(12).map_or(Queried::Unknown, Queried::Known),
            ..DeviceCaps::ptx_default()
        },
    };
    let bf16_prog = compile_program(&bf16_graph, &bf16_only_target, MatmulPrecision::Narrow);
    let (bf16_eqn, bf16_plan) = bf16_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::DenseContraction { .. }))
        .expect("bf16_only DenseContraction");
    let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(bf16_spec))) =
        bf16_prog.kernel_choice(bf16_eqn)
    else {
        panic!("expected DenseTiled");
    };
    assert!(matches!(
        bf16_spec.schedule,
        Schedule::FragmentTiled { tile, .. } if tile.dtype == FragmentDtype::Bf16
    ));
    let bf16_dispatch = bf16_plan.single().expect("single bf16 dispatch");
    assert!(bf16_dispatch.key().ends_with(":u32"));
    let bf16_ptx = lower_to_ptx(bf16_dispatch.body(), "bf16-direct-packed-words");
    assert!(
        ptx_opcode_lines(&bf16_ptx, "div.u64").is_empty()
            && ptx_opcode_lines(&bf16_ptx, "rem.u64").is_empty()
            && has_vector_global_load(&bf16_ptx)
            && bf16_ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
            && bf16_ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
            && !bf16_ptx.contains("wmma.")
            && ptx_opcode_lines(&bf16_ptx, ".f16.f32").is_empty(),
        "expected native bf16 direct PackedWords PTX with mma.sync.m16n8k16, ldmatrix, zero wmma.*, zero div/rem.u64, and zero .f16.f32"
    );

    // 4. F16 weights on sm_120 select F16 fragments via direct PackedWords staging.
    let f16_graph = dense_float_projection(512, 2560, 4096, DType::F16);
    let f16_prog = compile_program(&f16_graph, &ptx_sm120(), MatmulPrecision::Narrow);
    let (f16_eqn, f16_plan) = f16_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::DenseContraction { .. }))
        .expect("f16 DenseContraction");
    let KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(f16_spec))) =
        f16_prog.kernel_choice(f16_eqn)
    else {
        panic!("expected DenseTiled");
    };
    assert!(matches!(
        f16_spec.schedule,
        Schedule::FragmentTiled { tile, .. } if tile.dtype == FragmentDtype::F16
    ));
    let f16_dispatch = f16_plan.single().expect("single f16 dispatch");
    assert!(f16_dispatch.key().ends_with(":u32"));
    let f16_ptx = lower_to_ptx(f16_dispatch.body(), "f16-direct-packed-words");
    assert!(
        ptx_opcode_lines(&f16_ptx, "div.u64").is_empty()
            && ptx_opcode_lines(&f16_ptx, "rem.u64").is_empty()
            && has_vector_global_load(&f16_ptx)
            && f16_ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
            && f16_ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16")
            && !f16_ptx.contains("wmma."),
        "expected F16 direct PackedWords PTX with mma.sync.m16n8k16, ldmatrix, zero wmma.*, :u32, vector loads, and zero div/rem.u64"
    );
}

fn causal_attention_graph(hq: usize, hkv: usize, seq: usize, d: usize) -> Graph {
    let b = Builder::for_tests();
    let q = b
        .constant("q", TensorType::f32(vec![1, hq, seq, d]))
        .unwrap();
    let k = b
        .constant("k", TensorType::new(vec![1, hkv, seq, d], DType::F16))
        .unwrap();
    let v = b
        .constant("v", TensorType::new(vec![1, hkv, seq, d], DType::F16))
        .unwrap();
    let mask = b
        .constant("mask", TensorType::f32(vec![1, 1, seq, seq]))
        .unwrap();
    let mut plan = b.append_plan(0).unwrap();
    let out = plan
        .equation(
            OpKind::Attention(AttentionAttrs::new(
                hq / hkv,
                (d as f32).recip().sqrt(),
                None,
            )),
            [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
        )
        .expect("the attention types");
    plan.declare_result(out).unwrap();
    let mut prepared = b.preflight_append(plan).unwrap();
    let out = b.commit_append(&mut prepared).unwrap();
    b.finish(out).unwrap()
}

fn barrier_count(body: &poot_kernel_ir::Body) -> usize {
    body.blocks
        .iter()
        .filter(|block| matches!(block.terminator, Terminator::Barrier { .. }))
        .count()
}

/// POOT-1760 (SC-001 + SC-002 + SC-003 + mutation): on `sm_120` (`lds_bytes = 101,376`,
/// `two_stage_lds_cap = 51,200`, `Declared(NvptxM16N8K16)`), `Qwen3-4B` prefill attention
/// (`hq=32, hkv=8, dk=dv=128`, across `seq = 512, 1024, 2048, 8192`):
/// - Plans unchunked `StagePipeline::DoubleAsync` `AttentionSchedule::Tiled` with Split-Q wave ownership
///   (`score.waves_n == 1 && out.waves_n == 1`), `QOperand::Held`, `rows >= 64`, `lanes = 128`, and
///   `LDS <= 51,200` B (`22,528` B -> >= 3 CTAs/SM residency);
/// - Allocates only `[K_ARRAY, P_ARRAY, V_ARRAY]` (`3` LDS arrays: `0` B `SCRATCH_ARRAY` and `0` B
///   cross-warp softmax LDS arrays, `7` fewer arrays than `FragmentLayout::Opaque`);
/// - Eliminates `5` barriers compared to forcing `FragmentLayout::Opaque` on the same `AttentionSpec`
///   (`1` loop softmax barrier + `1` post-loop barrier + `2` loop spill barriers + `1` output spill barrier);
/// - Emits `cp.async.cg.shared.global`, `mma.sync.aligned.m16n8k16`, `ldmatrix.sync.aligned.m8n8.x4`,
///   hardware-transposed `ldmatrix.sync.aligned.m8n8.x4.trans` (`V`), and `shfl.sync.bfly` register softmax,
///   with zero `ld.shared`, zero scalar `ld.global.b16`, zero `div.rn.f32`, and zero legacy `wmma.*`.
#[test]
fn nvptx_declared_attention_eliminates_scratch_and_barriers() {
    require_tools(&["llc", "opt"]);

    let target = ptx_sm120();
    let caps = poot_test_util::device_caps::ptx_sm120();
    let two_stage_cap = caps.two_stage_lds_cap() as u64;

    for seq in [512usize, 1024, 2048, 8192] {
        let graph = causal_attention_graph(32, 8, seq, 128);
        let program = compile_program(&graph, &target, MatmulPrecision::Narrow);
        let (eqn, plan) = program
            .planned()
            .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
            .expect("Attention planned");
        let KernelChoice::Generated(KernelRequest::Attention(spec)) = program.kernel_choice(eqn)
        else {
            panic!("seq={seq}: expected single Attention request");
        };
        let AttentionSchedule::Tiled {
            br,
            bc,
            lanes,
            micro:
                AttentionMicro::Fragment {
                    dtype,
                    layout,
                    score,
                    out,
                    q,
                    k_chunk,
                    v_chunk,
                    pipeline,
                },
        } = spec.schedule
        else {
            panic!(
                "seq={seq}: expected fragment AttentionSchedule::Tiled, got {:?}",
                spec.schedule
            );
        };
        assert_eq!(dtype, FragmentDtype::F16);
        assert_eq!(layout, FragmentLayout::Declared(LaneMap::NvptxM16N8K16));
        assert_eq!(pipeline, poot_kernelgen::StagePipeline::DoubleAsync);
        assert_eq!(q, poot_kernelgen::QOperand::Held);
        assert_eq!(lanes, 128);
        assert_eq!((score.waves_m, score.waves_n), (4, 1));
        assert_eq!((out.waves_m, out.waves_n), (4, 1));
        assert_eq!(k_chunk, spec.dk, "unchunked K on sm_120");
        assert_eq!(v_chunk, bc, "unchunked V on sm_120");
        let rows = br * spec.n_rep;
        assert!(
            rows >= 64,
            "seq={seq}: expected rows >= 64 FlashAttention tiles, got {rows}"
        );
        let body = plan.single().expect("single attention dispatch").body();
        let body_use = BodyUse::measure(body).unwrap();
        assert!(
            body_use.lds_bytes <= two_stage_cap,
            "seq={seq}: DoubleAsync LDS {} B exceeds two_stage_lds_cap {two_stage_cap} B",
            body_use.lds_bytes
        );
    }

    let graph = causal_attention_graph(32, 8, 2048, 128);
    let program = compile_program(&graph, &target, MatmulPrecision::Narrow);
    let (eqn, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("causal Attention planned");
    let KernelChoice::Generated(KernelRequest::Attention(spec)) = program.kernel_choice(eqn) else {
        panic!("expected Attention request");
    };
    let declared_body = plan.single().expect("single attention dispatch").body();
    let declared_use = BodyUse::measure(declared_body).unwrap();
    let declared_barriers = barrier_count(declared_body);

    // Mutation proof: force the exact same AttentionSpec back to FragmentLayout::Opaque.
    let mut opaque_spec = spec.clone();
    if let AttentionSchedule::Tiled {
        micro: AttentionMicro::Fragment { layout, .. },
        ..
    } = &mut opaque_spec.schedule
    {
        *layout = FragmentLayout::Opaque;
    }
    let mut wide_caps = caps;
    wide_caps.lds_bytes = 256 * 1024;
    let limits = poot_kernelgen::BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: NonZeroUsize::new(1 << 16).unwrap(),
    };
    let opaque_body =
        poot_kernelgen::generate(&KernelRequest::Attention(opaque_spec), &wide_caps, &limits)
            .expect("opaque mutation generates")
            .body;
    let opaque_use = BodyUse::measure(&opaque_body).unwrap();
    let opaque_barriers = barrier_count(&opaque_body);

    assert_eq!(
        declared_body.workgroup_locals.len(),
        3,
        "Split-Q Declared Held-Q DoubleAsync declares only [K_ARRAY, P_ARRAY, V_ARRAY]"
    );
    assert_eq!(
        opaque_body.workgroup_locals.len(),
        declared_body.workgroup_locals.len() + 7,
        "Declared Split-Q drops SCRATCH_ARRAY + 6 cross-warp softmax LDS arrays"
    );
    assert!(
        opaque_use.lds_bytes > declared_use.lds_bytes,
        "Opaque SCRATCH_ARRAY + softmax LDS must exceed Declared LDS ({} vs {})",
        opaque_use.lds_bytes,
        declared_use.lds_bytes
    );
    assert_eq!(
        opaque_barriers - declared_barriers,
        5,
        "Split-Q Declared eliminates 1 loop softmax + 1 post-loop + 2 loop spill + 1 output spill barrier (declared={declared_barriers}, opaque={opaque_barriers})"
    );

    let ptx = lower_to_ptx(declared_body, "po1760-attn-declared");
    assert!(ptx.contains("cp.async.cg.shared.global"));
    assert!(ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
    assert!(ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
    assert!(ptx.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"));
    assert!(ptx.contains("shfl.sync.bfly"));
    assert!(ptx_opcode_lines(&ptx, "ld.shared").is_empty());
    assert!(ptx_opcode_lines(&ptx, "ld.global.b16").is_empty());
    assert!(ptx_opcode_lines(&ptx, "div.rn.f32").is_empty());
    assert!(!ptx.contains("wmma."));
    let dyn_bytes = nvptx_dynamic_shared_bytes(declared_body);
    assert_eq!(
        dyn_bytes, 0,
        "22,528 B DoubleAsync tile fits within 48 KiB static .shared"
    );
    assert!(!ptx.contains(".extern .shared"));
}

/// POOT-1760 (SC-001 + SC-002): on `sm_120` (`lds_bytes = 101,376` B opt-in), `Qwen3-4B` prefill
/// contractions unlock `128x128` `FragmentTiled` tiles with `Declared(LaneMap::NvptxM16N8K16)`, `0` B
/// `SCRATCH_ARRAY` (only A and B operand arrays), and emit `.extern .shared .align 16 .b8 __poot_dyn_lds[]`
/// with `CompiledKernel::dynamic_shared_bytes() > 49,152` whenever the aligned LDS footprint exceeds 48 KiB
/// (and `0` + static `.shared` when `<= 49,152` B).
#[test]
fn sm120_optin_shared_memory_unlocks_128x128_contractions_and_dynamic_shared_ptx() {
    require_tools(&["llc", "opt"]);

    let target = ptx_sm120();
    let dir = std::env::temp_dir()
        .join("poot-1760-sm120-contractions")
        .join(format!("{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut saw_128x128 = false;
    let mut saw_static = false;
    let mut saw_dynamic = false;
    for (label, graph) in [
        ("bf16_gate_up_2048", dense_bf16_projection(2048, 2560, 9728)),
        ("q4k_gate_up_2048", packed_q4k_projection(2048, 2560, 9728)),
        ("bf16_small_128", dense_bf16_projection(128, 2560, 1024)),
    ] {
        let program = compile_program(&graph, &target, MatmulPrecision::Narrow);
        let (eqn, plan) = program
            .planned()
            .find(|(eqn, _)| {
                matches!(
                    eqn.op,
                    OpKind::DenseContraction { .. } | OpKind::PackedContraction { .. }
                )
            })
            .unwrap_or_else(|| panic!("{label}: contraction not planned"));
        let schedule = match program.kernel_choice(eqn) {
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::DenseTiled(s))) => {
                s.schedule
            }
            KernelChoice::Generated(KernelRequest::Contraction(ContractionSpec::Packed(s))) => {
                s.schedule
            }
            other => panic!("{label}: unexpected choice {other:?}"),
        };
        let Schedule::FragmentTiled { tile, .. } = schedule else {
            panic!("{label}: expected FragmentTiled, got {schedule:?}");
        };
        assert_eq!(
            tile.layout,
            FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
            "{label}: expected Declared(NvptxM16N8K16)"
        );
        if schedule.output_tile() == Some((128, 128)) {
            saw_128x128 = true;
        }
        let body = plan.dispatches()[0].body();
        // Zero SCRATCH_ARRAY: only A and B staged operand arrays are declared.
        assert_eq!(
            body.workgroup_locals.len(),
            2,
            "{label}: expected only [A, B] LDS arrays (0 B SCRATCH_ARRAY), got {:?}",
            body.workgroup_locals
        );
        let out = dir.join(format!("{label}.ptx"));
        let artifact = compile_kernel(body, Backend::Nvptx, &out).unwrap();
        let kernel = kernel_handle(body, &artifact).unwrap();
        let dyn_bytes = nvptx_dynamic_shared_bytes(body);
        assert_eq!(kernel.dynamic_shared_bytes(), dyn_bytes);
        let ptx = std::fs::read_to_string(&out).unwrap();
        assert!(ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
        assert!(ptx.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
        assert!(!ptx.contains("wmma."));
        if dyn_bytes > 0 {
            assert!(
                dyn_bytes > 49_152 && dyn_bytes <= 101_376,
                "{label}: {dyn_bytes}"
            );
            assert!(
                ptx.contains(".extern .shared .align 16 .b8 __poot_dyn_lds[];"),
                "{label}: expected extern dynamic shared"
            );
            saw_dynamic = true;
        } else {
            assert!(
                !ptx.contains(".extern .shared"),
                "{label}: <= 48 KiB stays static .shared"
            );
            saw_static = true;
        }
    }
    assert!(saw_128x128, "expected 128x128 contraction tiles on sm_120");
    assert!(saw_static || saw_dynamic);

    // At ISL=8192 with F16 KV, Qwen3-4B stays on DoubleAsync within <= 48 KiB static `.shared`.
    let async_8k = causal_attention_graph(32, 8, 8192, 128);
    let async_8k_prog = compile_program(&async_8k, &target, MatmulPrecision::Narrow);
    let (_, async_8k_plan) = async_8k_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("8k attention planned");
    let async_8k_body = async_8k_plan.single().expect("single 8k attention").body();
    assert_eq!(nvptx_dynamic_shared_bytes(async_8k_body), 0);

    // Also prove a >48 KiB Single attention tile (F32 KV, staged Q + K/V/P > 49_152 B) on sm_120
    // exercises the `.extern .shared` opt-in dynamic shared memory path end-to-end.
    let f32_kv_attn = {
        let (hq, hkv, seq, d) = (32usize, 8usize, 2048usize, 128usize);
        let b = Builder::for_tests();
        let q = b
            .constant("q", TensorType::f32(vec![1, hq, seq, d]))
            .unwrap();
        let k = b
            .constant("k", TensorType::f32(vec![1, hkv, seq, d]))
            .unwrap();
        let v = b
            .constant("v", TensorType::f32(vec![1, hkv, seq, d]))
            .unwrap();
        let mask = b
            .constant("mask", TensorType::f32(vec![1, 1, seq, seq]))
            .unwrap();
        let mut plan = b.append_plan(0).unwrap();
        let out = plan
            .equation(
                OpKind::Attention(AttentionAttrs::new(
                    hq / hkv,
                    (d as f32).recip().sqrt(),
                    None,
                )),
                [q, k, v, mask].map(|t| Atom::Value(t.id())).to_vec(),
            )
            .expect("the attention types");
        plan.declare_result(out).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let out = b.commit_append(&mut prepared).unwrap();
        b.finish(out).unwrap()
    };
    let big_prog = compile_program(&f32_kv_attn, &target, MatmulPrecision::Narrow);
    let (_, big_plan) = big_prog
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::Attention(_)))
        .expect("big attention planned");
    let big_body = big_plan.single().expect("single big attention").body();
    let big_out = dir.join("big_attn.ptx");
    let big_art = compile_kernel(big_body, Backend::Nvptx, &big_out).unwrap();
    let big_kernel = kernel_handle(big_body, &big_art).unwrap();
    let big_ptx = std::fs::read_to_string(&big_out).unwrap();
    if nvptx_dynamic_shared_bytes(big_body) > 0 {
        assert!(big_kernel.dynamic_shared_bytes() > 49_152);
        assert!(big_ptx.contains(".extern .shared .align 16 .b8 __poot_dyn_lds[];"));
        saw_dynamic = true;
    }
    assert!(
        saw_dynamic,
        "expected at least one sm_120 large tile (> 48 KiB) to exercise extern dynamic shared memory"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
