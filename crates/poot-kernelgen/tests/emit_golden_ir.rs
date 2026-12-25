//! Golden-IR tests for `poot_codegen::emit` (card 671): these tests need `poot-kernelgen`'s generators,
//! and building them as part of `poot-codegen`'s own lib-test unit would compile two instances of `poot-codegen`
//! into one binary (`CodegenTarget`/`EmitError` each becoming two distinct, mismatched types). An integration test
//! under `tests/` treats its own crate
//! as an ordinary external dependency, which has no such cycle.

use poot_codegen::emit_llvm_ir;
use poot_codegen::{CodegenError, CodegenTarget, EmitError, EmitRefusal, artifact_path, compile};
use poot_kernel_ir::fixtures;
use poot_kernel_ir::test_support::{
    e4m3fn_encode_kernel, gemv_loop_kernel, vadd_loop_kernel, wmma_tile,
};
use poot_target::AmdArch;

#[test]
fn add_nvptx_shape() {
    let ir = emit_llvm_ir(&fixtures::add_kernel(), CodegenTarget::Nvptx).unwrap();
    assert!(ir.contains("define ptx_kernel void @add("));
    assert!(ir.contains("ptr addrspace(1) %p1, i64 %n1"));
    assert!(ir.contains("llvm.nvvm.read.ptx.sreg.tid.x"));
    assert!(ir.contains("getelementptr inbounds float, ptr addrspace(1) %p1"));
    assert!(ir.contains("fadd float"));
    assert!(ir.contains("ret void"));
}

#[test]
fn add_spirv_shape() {
    let ir = emit_llvm_ir(&fixtures::add_kernel(), CodegenTarget::SpirvVulkan).unwrap();
    assert!(ir.contains("define void @main() #0"));
    assert!(ir.contains("spirv.VulkanBuffer"));
    assert!(ir.contains("llvm.spv.thread.id.i32"));
    assert!(ir.contains("getpointer.p11"));
    assert!(ir.contains("\"hlsl.numthreads\"=\"64,1,1\""));
    // length buffer read-only variant present.
    assert!(ir.contains("a0i32_12_0t"));
}

/// The exact-I32 body of one `op` step over leaves of `leaf_shapes` (each broadcast into `out_shape`), with
/// the literal as its last operand when given.
fn exact_i32_step(
    name: &str,
    op: poot_kernelgen::FusedScalarOp,
    out_shape: &[usize],
    leaf_shapes: &[&[usize]],
    lit: Option<i32>,
) -> poot_kernel_ir::Body {
    let mut inputs: Vec<_> = (0..leaf_shapes.len())
        .map(|leaf| poot_kernelgen::FusedInput::Leaf(poot_kernelgen::LeafId::new(leaf)))
        .collect();
    inputs.extend(lit.map(poot_kernelgen::FusedInput::LitI32));
    let numel: usize = out_shape.iter().product();
    let leaves: Vec<_> = leaf_shapes
        .iter()
        .map(|shape| poot_kernelgen::ViewOperand {
            shape: shape.to_vec(),
            layout: poot_kernelgen::Layout::contiguous(shape),
        })
        .collect();
    let limits = poot_kernelgen::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    let mut body = poot_kernelgen::generate(
        &poot_kernelgen::KernelRequest::Pointwise(poot_kernelgen::PointwiseSpec {
            out_shape: out_shape.to_vec(),
            numel,
            leaves,
            kernel: poot_kernelgen::FusedKernel {
                leaf_tys: vec![poot_kernelgen::LeafTy::I32; leaf_shapes.len()],
                steps: vec![poot_kernelgen::ScalarStep { op, inputs }],
                output: poot_kernelgen::FusedInput::Step(poot_kernelgen::StepId::new(0)),
            },
            form: poot_kernelgen::PointwiseForm::ExactI32 {
                fold: poot_kernelgen::Fold::flat(numel),
            },
        }),
        &poot_target::DeviceCaps::ptx_default(),
        &limits,
    )
    .expect("an exact-I32 step generates")
    .body;
    body.name = name.to_string();
    body
}

#[test]
fn exact_i32_pointwise_emits_integer_arithmetic_and_unsigned_comparison() {
    let signed = [
        (poot_kernel_ir::BinOp::Add, "add i32"),
        (poot_kernel_ir::BinOp::Sub, "sub i32"),
        (poot_kernel_ir::BinOp::Mul, "mul i32"),
        (poot_kernel_ir::BinOp::Max, "llvm.smax.i32"),
        (poot_kernel_ir::BinOp::Ge, "icmp sge i32"),
    ];
    let geu = exact_i32_step(
        "exact_i32_geu",
        poot_kernelgen::FusedScalarOp::GeU,
        &[4],
        &[&[4]],
        Some(i32::MIN),
    );
    let broadcast_add = exact_i32_step(
        "exact_i32_broadcast_add",
        poot_kernelgen::FusedScalarOp::Binary(poot_kernel_ir::BinOp::Add),
        &[2, 3],
        &[&[2, 1], &[1, 3]],
        None,
    );
    let broadcast_geu = exact_i32_step(
        "exact_i32_broadcast_geu",
        poot_kernelgen::FusedScalarOp::GeU,
        &[2, 3],
        &[&[2, 1], &[1, 3]],
        None,
    );
    for target in [
        CodegenTarget::SpirvVulkan,
        CodegenTarget::Nvptx,
        CodegenTarget::AmdGcn(AmdArch::gfx1151()),
    ] {
        for (op, opcode) in signed {
            let body = exact_i32_step(
                "exact_i32_signed",
                poot_kernelgen::FusedScalarOp::Binary(op),
                &[4],
                &[&[4]],
                Some(i32::MIN),
            );
            let ir = emit_llvm_ir(&body, target).unwrap();
            assert!(ir.contains(opcode), "{op:?} {target:?}: {ir}");
            assert!(!ir.contains(" float"), "{op:?} {target:?}: {ir}");
            assert!(!ir.contains("sitofp"), "{op:?} {target:?}: {ir}");
            assert!(!ir.contains(" nsw "), "{op:?} {target:?}: {ir}");
            assert!(!ir.contains(" nuw "), "{op:?} {target:?}: {ir}");
        }

        let geu_ir = emit_llvm_ir(&geu, target).unwrap();
        assert!(geu_ir.contains("icmp uge i32"), "{target:?}: {geu_ir}");
        assert!(!geu_ir.contains("icmp sge i32"), "{target:?}: {geu_ir}");
        assert!(!geu_ir.contains("fcmp"), "{target:?}: {geu_ir}");

        let broadcast_add_ir = emit_llvm_ir(&broadcast_add, target).unwrap();
        assert!(
            broadcast_add_ir.contains("add i32"),
            "{target:?}: {broadcast_add_ir}"
        );
        assert!(
            !broadcast_add_ir.contains("fadd float"),
            "{target:?}: {broadcast_add_ir}"
        );
        let broadcast_geu_ir = emit_llvm_ir(&broadcast_geu, target).unwrap();
        assert!(
            broadcast_geu_ir.contains("icmp uge i32"),
            "{target:?}: {broadcast_geu_ir}"
        );
        assert!(
            !broadcast_geu_ir.contains("fcmp"),
            "{target:?}: {broadcast_geu_ir}"
        );
    }
}

#[test]
fn e4m3fn_software_encode_is_target_neutral_ir() {
    for target in [
        CodegenTarget::SpirvVulkan,
        CodegenTarget::Nvptx,
        CodegenTarget::AmdGcn(AmdArch::gfx1151()),
    ] {
        let encode = emit_llvm_ir(&e4m3fn_encode_kernel(), target).unwrap();
        assert!(encode.contains("fcmp uno float"), "{target:?}");
        assert!(encode.contains("select i1"), "{target:?}");
        assert!(!encode.to_lowercase().contains("fp8"), "{target:?}");
    }
}

#[test]
fn add_amdgcn_shape() {
    // The IR contract: `X` is the global work-item id, `LocalX` the per-wavefront thread id (v0), `GroupX` the
    // workgroup id. The AMDGPU backend lowers `@llvm.amdgcn.workitem.id.x` to v0, so the global id is assembled in
    // IR as `workgroup_id * workgroup_size + workitem_id`; without that, every thread in a workgroup writes
    // c[0..workgroup_size-1] and the rest of `c` is left untouched. This is the regression test for that
    // landmine.
    let ir = emit_llvm_ir(
        &fixtures::add_kernel(),
        CodegenTarget::AmdGcn(AmdArch::gfx1151()),
    )
    .unwrap();
    // kernel signature + datalayout
    assert!(ir.contains("define amdgpu_kernel void @add("));
    assert!(ir.contains("ptr addrspace(1) %p1, i64 %n1"));
    assert!(ir.contains("amdgcn-amd-amdhsa"));
    // the global X arm composes workgroup_id * workgroup_size + workitem_id
    assert!(ir.contains("llvm.amdgcn.workitem.id.x"));
    assert!(ir.contains("llvm.amdgcn.workgroup.id.x"));
    // The add_kernel fixture uses workgroup_size = [64, 1, 1], so the multiplier in the IR is the literal `64`.
    assert!(
        ir.contains("mul i32 "),
        "global-X must multiply workgroup_id by workgroup_size: {ir}"
    );
    assert!(
        ir.contains(", 64"),
        "global-X multiplier must be the workgroup_size X (64 in the add fixture): {ir}"
    );
    assert!(
        ir.contains("add i32 "),
        "global-X must add workitem_id to the workgroup base: {ir}"
    );
    // and the result is zext'd to i64 (the IR's usize width)
    assert!(ir.contains("zext i32 "));
}

// ---- AIE core (Peano aie2p) target (card 089 / spec 057) -----------------------------------

#[test]
fn vadd_loop_aie_shape() {
    let ir = emit_llvm_ir(&vadd_loop_kernel(), CodegenTarget::AieCore).unwrap();
    // a plain extern-C-shape function, flat `ptr` args, i32 lengths - no ptx_kernel, no addrspace(1).
    assert!(
        ir.contains("define void @vadd_loop(ptr %p1, i32 %n1, ptr %p2, i32 %n2, ptr %p3, i32 %n3)")
    );
    assert!(!ir.contains("ptx_kernel"));
    assert!(!ir.contains("addrspace(1)"));
    // usize is i32 on the 32-bit core; the loop index compares unsigned.
    assert!(ir.contains("icmp ult i32"));
    // flat-pointer GEP with an i32 index, the elementwise add, the store-back.
    assert!(ir.contains("getelementptr inbounds float, ptr %p1, i32"));
    assert!(ir.contains("fadd float"));
    // sequential loop: a single core walks the tile, so NO SPMD thread-index intrinsics appear.
    assert!(!ir.contains("read.ptx.sreg"));
    assert!(!ir.contains("thread.id"));
    // the length is taken from the scalar arg, not a buffer load.
    assert!(ir.contains("%n3"));
}

#[test]
fn gemv_loop_aie_shape() {
    // The harder nested-loop + accumulator kernel emits cleanly for AIE-core (no thread-index / barrier
    // / LDS), with the f32 accumulate (fmul + fadd) and flat `i*K+j` indexing the matvec needs.
    let ir = emit_llvm_ir(&gemv_loop_kernel(8, 16), CodegenTarget::AieCore).unwrap();
    assert!(ir.contains("define void @gemv_loop(ptr %p1, i32 %n1"));
    assert!(ir.contains("fmul float"));
    assert!(ir.contains("fadd float"));
    assert!(ir.contains("getelementptr inbounds float, ptr %p1, i32"));
    assert!(!ir.contains("thread.id") && !ir.contains("read.ptx.sreg"));
}

#[test]
fn aie_rejects_thread_index_by_name() {
    // The SPMD elementwise kernel uses thread_index, which a single AIE core cannot provide.
    let err = emit_llvm_ir(&fixtures::add_kernel(), CodegenTarget::AieCore).unwrap_err();
    let msg = poot_runtime_common::error_chain(&err);
    assert!(
        msg.contains("thread_index on AIE-core"),
        "diagnostic must name the construct: {msg}"
    );
}

#[test]
fn exp_amdgcn_emits_llvm_exp() {
    // MathOp::Exp on AmdGcn emits `llvm.exp.f32` (resolved to __ocml_exp_f32 by clang + device-libs at compile
    // time), the OCML follow-on for card 106. Kernel shape: `y[i] = exp(x[i])`, as poot_test_util's square_kernel.
    use poot_kernel_ir::*;
    let l = |i| Local { index: i };
    let (x, y, i, len, cmp, r) = (l(1), l(2), l(3), l(4), l(5), l(6));
    let elem = |p: Local| Place {
        local: p,
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(i)],
    };
    let slice_f32 = |m| Ty::Ref {
        mutable: m,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let body = Body::new(
        "exp_kernel",
        2,
        vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_f32(false),
                mutable: false,
            },
            LocalDecl {
                ty: slice_f32(true),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Bool,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::F32,
                mutable: false,
            },
        ],
        vec![
            BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(i),
                    dim: IndexAxis::X,
                    target: BlockId { index: 1 },
                },
            },
            BasicBlock {
                statements: vec![
                    Statement::Assign(Place::local(len), Rvalue::Len(Place::local(y))),
                    Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(
                            BinOp::Lt,
                            Operand::Copy(Place::local(i)),
                            Operand::Copy(Place::local(len)),
                        ),
                    ),
                ],
                terminator: Terminator::SwitchInt {
                    discr: Operand::Copy(Place::local(cmp)),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            },
            BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(r),
                        Rvalue::MathUnary(MathOp::Exp, Operand::Copy(elem(x))),
                    ),
                    Statement::Assign(elem(y), Rvalue::Use(Operand::Copy(Place::local(r)))),
                ],
                terminator: Terminator::Return,
            },
            BasicBlock {
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let ir = emit_llvm_ir(&body, CodegenTarget::AmdGcn(AmdArch::gfx1151())).unwrap();
    assert!(
        ir.contains("llvm.exp.f32"),
        "AmdGcn exp must emit llvm.exp.f32 (ocml resolves it): {ir}"
    );
    assert!(
        ir.contains("declare float @llvm.exp.f32"),
        "llvm.exp.f32 must be declared: {ir}"
    );
}

#[test]
fn exp_aie_emits_software_exp() {
    // MathOp::Exp on AieCore emits the software inline sequence (magic rounding + Horner poly + i32 exponent
    // scaling) with no external @expf or llvm.exp.f32 call (Peano's aie2p libm has no expf). Kernel shape:
    // sequential loop y[i] = exp(x[i]), as vadd_loop_kernel.
    use poot_kernel_ir::*;
    let l = |idx| Local { index: idx };
    let (x, y, i, len, cmp, r, i_new) = (l(1), l(2), l(3), l(4), l(5), l(6), l(7));
    let slice_f32 = |m| Ty::Ref {
        mutable: m,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let elem_x = Place {
        local: x,
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(i)],
    };
    let elem_y = Place {
        local: y,
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(i)],
    };
    let body = Body::new(
        "exp_loop",
        2,
        vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_f32(false),
                mutable: false,
            },
            LocalDecl {
                ty: slice_f32(true),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Bool,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::F32,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
        ],
        vec![
            // bb0: len = y.len(); i = 0; goto bb1.
            BasicBlock {
                statements: vec![
                    Statement::Assign(Place::local(len), Rvalue::Len(Place::local(y))),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::Use(Operand::Const(Constant::Usize(0))),
                    ),
                ],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            },
            // bb1: cmp = i < len; if 0 -> bb3, else -> bb2.
            BasicBlock {
                statements: vec![Statement::Assign(
                    Place::local(cmp),
                    Rvalue::BinaryOp(
                        BinOp::Lt,
                        Operand::Copy(Place::local(i)),
                        Operand::Copy(Place::local(len)),
                    ),
                )],
                terminator: Terminator::SwitchInt {
                    discr: Operand::Copy(Place::local(cmp)),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            },
            // bb2: r = exp(x[i]); y[i] = r; i += 1; back-edge to bb1.
            BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(r),
                        Rvalue::MathUnary(MathOp::Exp, Operand::Copy(elem_x)),
                    ),
                    Statement::Assign(elem_y, Rvalue::Use(Operand::Copy(Place::local(r)))),
                    Statement::Assign(
                        Place::local(i_new),
                        Rvalue::BinaryOp(
                            BinOp::Add,
                            Operand::Copy(Place::local(i)),
                            Operand::Const(Constant::Usize(1)),
                        ),
                    ),
                    Statement::Assign(
                        Place::local(i),
                        Rvalue::Use(Operand::Copy(Place::local(i_new))),
                    ),
                ],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            },
            // bb3: return.
            BasicBlock {
                statements: vec![],
                terminator: Terminator::Return,
            },
        ],
    );
    let ir = emit_llvm_ir(&body, CodegenTarget::AieCore).unwrap();
    // Software exp uses: clamping (fcmp + select), magic rounding (fadd/fsub),
    // Horner poly (fmul + fadd), and 2^n scaling (add i32 / shl i32 / bitcast i32 %.. to float).
    assert!(
        ir.contains("shl i32"),
        "AIE exp must emit shl i32 for 2^n scaling: {ir}"
    );
    // bitcast format is "bitcast i32 %tN to float" (register-qualified, not type-to-type)
    assert!(
        ir.contains("bitcast i32 ") && ir.contains(" to float"),
        "AIE exp must emit 'bitcast i32 %reg to float' for 2^n scaling: {ir}"
    );
    assert!(
        ir.contains("fptosi float"),
        "AIE exp must emit fptosi float for n = round(x*log2e): {ir}"
    );
    // Must NOT call external expf or llvm.exp.f32 (neither exists in Peano's aie2p libm).
    assert!(
        !ir.contains("@expf") && !ir.contains("@__expf"),
        "AIE exp must not emit external expf call: {ir}"
    );
    assert!(
        !ir.contains("llvm.exp.f32"),
        "AIE exp must not use llvm.exp.f32 (unsupported by Peano AIE2p): {ir}"
    );
}

/// Card 530 SC-001: one generator (`wmma_tile`) produces one fragment `Body`, and that same `Body`
/// lowers on every implemented target - AMDGCN WMMA, NVPTX `mma.sync`/`wmma`, and SPIR-V cooperative
/// matrix - with no per-target `Body` variant. Real device evidence (not just this compile-time check)
/// is `poot-kernelgen`'s `coopmat_dispatch_probe` (RADV coopmat) and `poot-rocm-device`'s
/// `tests::resident::probe_*_wmma_rocm` (AMDGCN WMMA), both of which dispatch this same generator on real hardware and compare against the CPU oracle.
#[test]
fn wmma_tile_is_one_body_lowered_on_every_target() {
    let body = wmma_tile("wmma_tile_neutral");
    for (target, marker) in [
        (
            CodegenTarget::SpirvVulkan,
            "__spirv_CooperativeMatrixMulAddKHR",
        ),
        (
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            "llvm.amdgcn.wmma.f32.16x16x16.f16",
        ),
        (
            CodegenTarget::Nvptx,
            "llvm.nvvm.mma.m16n8k16.row.col.f32.f32",
        ),
    ] {
        let ir = emit_llvm_ir(&body, target)
            .unwrap_or_else(|e| panic!("wmma_tile must lower on {target:?}: {e}"));
        assert!(
            ir.contains(marker),
            "wmma_tile on {target:?} must contain {marker:?}: {ir}"
        );
    }

    // Card 530: the markers above only prove an intrinsic of the right *name* was
    // emitted, not that A and B were not swapped (no layout is asserted on any of the three paths).
    // One A/B-layout fact per target, so the card's own SC-001 mutation ("swap the A/B fragment
    // layout in one target's lowering") can flip a row red:
    //
    // SPIR-V: the coopmat type's Use operand (0 = MatrixA, 1 = MatrixB, spec 154) is baked into the
    // A load's and the B load's result type text, distinct from each other.
    let spirv_ir = emit_llvm_ir(&body, CodegenTarget::SpirvVulkan).unwrap();
    assert!(
        spirv_ir.contains("target(\"spirv.CooperativeMatrixKHR\", half, 3, 16, 16, 0)"),
        "SPIR-V A fragment must be Use=0 (MatrixA): {spirv_ir}"
    );
    assert!(
        spirv_ir.contains("target(\"spirv.CooperativeMatrixKHR\", half, 3, 16, 16, 1)"),
        "SPIR-V B fragment must be Use=1 (MatrixB): {spirv_ir}"
    );

    // NVPTX: uses paired `mma.sync.aligned.m16n8k16` (zero legacy `llvm.nvvm.wmma.*`). For a row-major A
    // load (`m * stride + k`), `group = lane / 4` (`lshr i32`) is multiplied by `stride` (`16`) while
    // `tid2 = (lane % 4) * 2` (`shl i32`) is the column offset; for a row-major B load (`k * stride + n`),
    // `tid2` is multiplied by `stride` while `group` is the column offset.
    let nvptx_ir = emit_llvm_ir(&body, CodegenTarget::Nvptx).unwrap();
    assert!(
        !nvptx_ir.contains("llvm.nvvm.wmma"),
        "NVPTX must emit zero legacy llvm.nvvm.wmma intrinsics: {nvptx_ir}"
    );
    let nvptx_lane_call = "tail call i32 @llvm.nvvm.read.ptx.sreg.laneid()";
    let mut nvptx_parts = nvptx_ir.splitn(4, nvptx_lane_call);
    let _before = nvptx_parts.next().expect("text before NVPTX A lane call");
    let nvptx_a = nvptx_parts.next().expect("NVPTX A load block");
    let nvptx_b = nvptx_parts.next().expect("NVPTX B load block");
    let first_mul_lhs = |block: &str| {
        block
            .lines()
            .find_map(|line| {
                let rhs = line.split_once("= mul i32 ")?.1;
                Some(rhs.split_once(", ")?.0.trim().to_string())
            })
            .expect("mul i32 in NVPTX load block")
    };
    let def_op = |block: &str, reg: &str| {
        block
            .lines()
            .find(|line| line.trim_start().starts_with(&format!("{reg} = ")))
            .expect("register definition in NVPTX load block")
            .to_string()
    };
    assert!(
        def_op(nvptx_a, &first_mul_lhs(nvptx_a)).contains("= lshr i32 "),
        "NVPTX row-major A must multiply group (lshr) by stride: {nvptx_a}"
    );
    assert!(
        def_op(nvptx_b, &first_mul_lhs(nvptx_b)).contains("= shl i32 "),
        "NVPTX row-major B must multiply 2*tid (shl) by stride: {nvptx_b}"
    );

    // AMDGCN: `emit_wmma_load_ab_amdgcn`'s per-lane offset arithmetic differs between a row-major A and a
    // row-major B (see its doc: `k` is contiguous for A, strided for B). The A load precomputes
    // `row * stride` once (one register-operand `mul`) and adds the literal `j` for lane value `j`; the B load
    // has no multiply and adds the literal `j * stride` (up to `15 * 16 = 240`) to the lane's column.
    // Splitting on the per-load `workitem.id.x` call (emitted once per `WmmaLoad`, A's call before B's in
    // program order) isolates each load's block, so either half of a swap is caught, not just a clean full
    // exchange. `emit_wmma_store_amdgcn` (the store epilogue) calls `workitem.id.x()` once for its own lane
    // addressing, so the function has 3 such calls total (A load, B load, store); split into 4 parts and stop
    // at the 3rd so `b_block` holds only the B load's own code, not the unrelated store tail.
    let amdgcn_ir = emit_llvm_ir(&body, CodegenTarget::AmdGcn(AmdArch::gfx1151())).unwrap();
    let lane_call = "call i32 @llvm.amdgcn.workitem.id.x()";
    let mut parts = amdgcn_ir.splitn(4, lane_call);
    let _before = parts.next().expect("text before the first lane call");
    let a_block = parts
        .next()
        .expect("A load's block, up to the B load's lane call");
    let b_block = parts
        .next()
        .expect("B load's block, up to the store's lane call");
    let mul_count = |s: &str| s.matches("mul i32").count();
    // The literal right operand of every `add i32` (the lane's `and`-masked row index is not an offset).
    let add_literals = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|line| line.contains("= add i32"))
            .filter_map(|line| line.rsplit(", ").next())
            .map(|literal| literal.trim().to_string())
            .collect()
    };
    let (a_adds, b_adds) = (add_literals(a_block), add_literals(b_block));
    assert_eq!(
        mul_count(a_block),
        1,
        "AMDGCN A fragment must precompute row*stride exactly once: {a_block}"
    );
    assert!(
        a_adds.iter().any(|a| a == "15") && !a_adds.iter().any(|a| a == "240"),
        "AMDGCN A fragment steps k by 1 per lane value: {a_block}"
    );
    assert_eq!(
        mul_count(b_block),
        0,
        "AMDGCN B fragment has no per-lane multiply (its k step is the literal j*stride): {b_block}"
    );
    assert!(
        b_adds.iter().any(|b| b == "240") && !b_adds.iter().any(|b| b == "15"),
        "AMDGCN B fragment steps k by the row stride (15 * 16 = 240 for its last lane value): {b_block}"
    );
}

#[test]
fn wmma_amdgcn_emits_wmma_intrinsic() {
    // `wmma_tile` is card 530's target-neutral F16 fragment body; on AMDGCN it must emit the F16 WMMA
    // intrinsic (gfx1151 wave32: v16f16 A/B, v8f32 C). The Bf16 shape (v16i16 A/B, the same register
    // packing, different element bits) is `tests/llc.rs`'s `amd_wmma_bf16_tile_lowers_to_the_bf16_intrinsic`.
    let body = wmma_tile("wmma_amdgcn_test");
    let ir = emit_llvm_ir(&body, CodegenTarget::AmdGcn(AmdArch::gfx1151())).unwrap();
    // Must emit the typed AMDGPU WMMA MMA intrinsic (gfx1151 wave32: v16f16 A/B, v8f32 C).
    assert!(
        ir.contains("llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16"),
        "AmdGcn WMMA must emit llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16: {ir}"
    );
    // Must NOT use NVVM intrinsics.
    assert!(
        !ir.contains("llvm.nvvm.wmma"),
        "AmdGcn WMMA must not use NVVM intrinsics: {ir}"
    );
    // Must use workitem.id.x for lane addressing.
    assert!(
        ir.contains("llvm.amdgcn.workitem.id.x"),
        "AmdGcn WMMA must use workitem.id.x for lane addressing: {ir}"
    );
    // Must declare the typed WMMA intrinsic with v16f16 inputs.
    assert!(
        ir.contains("declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16(<16 x half>, <16 x half>, <8 x float>)"),
        "AmdGcn WMMA must declare the typed intrinsic: {ir}"
    );
    // A/B fragments must be <16 x half> (not <8 x half>).
    assert!(
        ir.contains("<16 x half>"),
        "AmdGcn WMMA must use <16 x half> for A/B fragments: {ir}"
    );
    // Must use lane ID for addressing.
    assert!(
        ir.contains("and i32"),
        "AmdGcn WMMA load must mask lane ID: {ir}"
    );
}

/// Spec 120 SC-003 + POOT-127: `gfx942` wave64 lowers through the CDNA3 MFMA arm (`llvm.amdgcn.mfma.*`), while
/// unimplemented AMD matrix-core families (`gfx90a`, `gfx1201`, `gfx906`, or `gfx942` at wave32) reject the
/// fragment path with a typed `EmitRefusal::AmdMatrixUnit` error instead of emitting the wrong intrinsic.
#[test]
fn wmma_unsupported_amd_family_is_typed_error() {
    let cdna_ir = emit_llvm_ir(
        &wmma_tile("mfma_gfx942_test"),
        CodegenTarget::AmdGcn(AmdArch::new("gfx942", 64)),
    )
    .expect("gfx942 wave64 emits CDNA3 MFMA IR");
    assert!(
        cdna_ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16("),
        "expected CDNA3 MFMA 16x16x16f16 intrinsic: {cdna_ir}"
    );
    assert!(
        cdna_ir.contains("and i32") && cdna_ir.contains(", 63"),
        "CDNA3 MFMA load must mask 64-lane ID: {cdna_ir}"
    );

    for (gfx, wave) in [
        ("gfx90a", 64),
        ("gfx1201", 32),
        ("gfx906", 64),
        ("gfx942", 32),
    ] {
        let body = wmma_tile("wmma_unsupported_test");
        let target = CodegenTarget::AmdGcn(AmdArch::new(gfx, wave));
        let err = emit_llvm_ir(&body, target).expect_err(&format!(
            "WMMA on {gfx} wave{wave} must be a typed error, not IR"
        ));
        assert!(
            matches!(
                &err,
                EmitError::Unsupported(EmitRefusal::AmdMatrixUnit { arch })
                    if arch.mcpu() == gfx && arch.wave == wave
            ),
            "the refusal must name the unsupported target {gfx} wave{wave}: {err:?}"
        );
    }
}

/// Card 154: the SPIR-V cooperative-matrix WMMA arms emit `__spirv_CooperativeMatrix*KHR`/
/// `__spirv_CompositeConstruct` builtin calls. `spirv-val` validation of the compiled and fixed output is
/// `tests/llc.rs`'s `coopmat_tile_spirv_validates`.
#[test]
fn coopmat_tile_emits_real_builtin_calls() {
    let body = wmma_tile("wmma_coopmat_test");
    let ir = emit_llvm_ir(&body, CodegenTarget::SpirvVulkan).unwrap();
    assert!(
        ir.contains("@_Z32__spirv_CooperativeMatrixLoadKHR_1"),
        "missing coopmat A load: {ir}"
    );
    assert!(
        ir.contains("@_Z32__spirv_CooperativeMatrixLoadKHR_2"),
        "missing coopmat B load: {ir}"
    );
    assert!(
        ir.contains("@_Z27__spirv_CompositeConstruct"),
        "missing coopmat zero-accumulator constructor: {ir}"
    );
    assert!(
        ir.contains("@_Z34__spirv_CooperativeMatrixMulAddKHR"),
        "missing coopmat mma: {ir}"
    );
    assert!(
        ir.contains("@_Z33__spirv_CooperativeMatrixStoreKHR"),
        "missing coopmat store: {ir}"
    );
    assert!(
        ir.contains("target(\"spirv.CooperativeMatrixKHR\", half, 3, 16, 16, 0)"),
        "A fragment must be a 16x16x16 Subgroup-scope half coopmat type: {ir}"
    );
    assert!(
        ir.contains("target(\"spirv.CooperativeMatrixKHR\", float, 3, 16, 16, 2)"),
        "accumulator fragment must be a 16x16x16 Subgroup-scope float coopmat type: {ir}"
    );
}

/// Card 530: F16 fragments (`wmma_tile`'s target-neutral dtype) now lower on every implemented target;
/// the one remaining WMMA dtype/target mismatch is Bf16 fragments on SpirvVulkan (RADV has no
/// `VK_KHR_shader_bfloat16`) - a typed error, not silently-wrong codegen.
#[test]
fn wmma_dtype_target_mismatch_is_typed_error() {
    // The Bf16 tile declares BF16-typed slice params, which an earlier check already rejects on SpirvVulkan
    // (SPIR-V needs SPV_KHR_bfloat16). `wmma_check_target`'s (SpirvVulkan, Bf16) arm is therefore unreachable
    // via this route; assert the mismatch is rejected (by whichever check fires first) rather than pin the
    // message.
    let bf16_body = poot_kernel_ir::test_support::wmma_tile_of(
        "wmma_bf16_wrong_target",
        poot_kernel_ir::WmmaDtype::Bf16,
        poot_kernel_ir::WmmaShape::M16N16K16,
    );
    let err = emit_llvm_ir(&bf16_body, CodegenTarget::SpirvVulkan)
        .expect_err("Bf16 fragments on SpirvVulkan must be a typed error");
    assert!(
        matches!(
            err,
            EmitError::Unsupported(EmitRefusal::Bf16OnSpirv | EmitRefusal::Bf16FragmentOnSpirv)
        ),
        "the refusal must be the bf16 one: {err:?}"
    );
}

/// Card 530: a `WmmaLoad` whose `dtype` does not match its tile's declared element
/// type must be a typed error, not a silent bit reinterpretation. Built directly (not through
/// `poot_kernelgen`, which never produces this combination) with `dtype: F16` over a BF16 tile, on
/// AmdGcn - the one target where both dtypes individually pass `wmma_check_target`, so this specific
/// cross-check is what fires, not an unrelated target/dtype rejection.
#[test]
fn wmma_dtype_tile_mismatch_is_typed_error() {
    use poot_kernel_ir::{
        BasicBlock, Body, Constant, FragmentTy, Local, LocalDecl, Operand, Place, ProjectionElem,
        Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaMat, WmmaShape,
    };
    let tile_param = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::BF16))),
    };
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: tile_param,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Fragment(FragmentTy::matrix(
                WmmaMat::A,
                WmmaDtype::F16,
                WmmaShape::M16N16K16,
            )),
            mutable: false,
        },
    ];
    let idx = Local { index: 2 };
    let dst = Local { index: 3 };
    let block = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(idx),
                Rvalue::Use(Operand::Const(Constant::Usize(0))),
            ),
            Statement::WmmaLoad {
                role: poot_kernel_ir::FragmentRole::Matrix(poot_kernel_ir::WmmaMat::A),
                dtype: WmmaDtype::F16, // the tile is BF16: a deliberate mismatch
                shape: WmmaShape::M16N16K16,
                tile: Place {
                    local: Local { index: 1 },
                    projection: vec![ProjectionElem::Deref, ProjectionElem::Index(idx)],
                },
                stride: 16,
                dst,
            },
        ],
        terminator: Terminator::Return,
    };
    let body = Body::new("wmma_dtype_tile_mismatch", 1, locals, vec![block]);
    let err = emit_llvm_ir(&body, CodegenTarget::AmdGcn(AmdArch::gfx1151()))
        .expect_err("a dtype/tile-element mismatch must be a typed error");
    assert!(
        matches!(
            err,
            EmitError::Unsupported(EmitRefusal::FragmentElement {
                dtype: WmmaDtype::F16,
                element: Ty::BF16,
                expected: Ty::F16,
            })
        ),
        "the refusal must hold the declared dtype and the tile's element type: {err:?}"
    );
}

/// R468-005: `_2 = 1.0` where `_2` is not a declared local (baseline: an index panic inside the emitter), and
/// `_2: usize = 1.0f32` (baseline: llc crashed for SPIR-V and compiled silently for NVPTX).
fn malformed_bodies() -> [(
    &'static str,
    poot_kernel_ir::Body,
    poot_kernel_ir::VerifyErrorKind,
); 2] {
    use poot_kernel_ir::{
        BasicBlock, Body, Constant, Local, LocalDecl, Operand, Place, Rvalue, Statement,
        Terminator, Ty, VerifyErrorKind,
    };
    let buffer = Ty::Ref {
        mutable: true,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let body = |extra: Option<Ty>, assigned: u32| {
        let locals = [Ty::Unit, buffer.clone()]
            .into_iter()
            .chain(extra)
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let assign = Statement::Assign(
            Place::local(Local { index: assigned }),
            Rvalue::Use(Operand::Const(Constant::F32(1.0))),
        );
        let block = BasicBlock {
            statements: vec![assign],
            terminator: Terminator::Return,
        };
        Body::new("malformed", 1, locals, vec![block])
    };
    [
        (
            "undeclared local",
            body(None, 9),
            VerifyErrorKind::UndeclaredLocal(Local { index: 9 }),
        ),
        (
            "f32 into a usize local",
            body(Some(Ty::Usize), 2),
            VerifyErrorKind::TypeMismatch {
                what: "assigned value",
                expected: Ty::Usize,
                found: Ty::F32,
            },
        ),
    ]
}

fn every_target() -> [CodegenTarget; 4] {
    [
        CodegenTarget::SpirvVulkan,
        CodegenTarget::Nvptx,
        CodegenTarget::AieCore,
        CodegenTarget::AmdGcn(AmdArch::gfx1151()),
    ]
}

#[test]
fn a_malformed_body_is_a_typed_error_on_every_target() {
    for (name, body, expected) in malformed_bodies() {
        for target in every_target() {
            let err = emit_llvm_ir(&body, target)
                .expect_err(&format!("{name} on {target:?} must be rejected"));
            let EmitError::InvalidBody(invalid) = err else {
                panic!("{name} on {target:?}: expected InvalidBody, got {err:?}")
            };
            assert_eq!(invalid.kind, expected, "{name} on {target:?}");
        }
    }
}

/// The same rejection through `compile`, before any tool runs or any file is written.
#[test]
fn compile_rejects_a_malformed_body_before_running_a_tool() {
    let dir = std::env::temp_dir().join(format!("poot-verify-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, body, expected) in malformed_bodies() {
        for target in [CodegenTarget::SpirvVulkan, CodegenTarget::Nvptx] {
            let out = artifact_path(&dir, "malformed", target);
            let err = compile(&body, target, &out)
                .expect_err(&format!("{name} on {target:?} must be rejected"));
            let CodegenError::Emit(EmitError::InvalidBody(invalid)) = err else {
                panic!("{name} on {target:?}: expected an invalid-body error, got {err:?}")
            };
            assert_eq!(invalid.kind, expected, "{name} on {target:?}");
            assert!(!out.exists(), "{name} on {target:?} published an artifact");
        }
    }
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "scratch left behind"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// POOT-1041: a `Select` over BF16 or F16 branches is one LLVM `select` over the two-byte type, loaded and
/// stored as stored: no widening to `float`, no bit-twiddling through an integer, nothing that could quiet a
/// NaN payload. Mutation: declare the region's output lane F32 instead of the select's own type
/// (`slice_dtype(region_tys.output ..)` in `fused_views`); the body no longer verifies (`assigned value:
/// expected F32, found BF16`). A select emitted through a `Cast` to F32 and back would add `fpext`/`fptrunc`
/// and fail the word assertions.
#[test]
fn a_two_byte_select_is_one_llvm_select_over_the_stored_type() {
    use poot_kernelgen as kg;
    for (leaf, llvm_ty) in [(kg::LeafTy::BF16, "bfloat"), (kg::LeafTy::F16, "half")] {
        let mut caps = poot_target::DeviceCaps::ptx_default();
        caps.rounding_conversions = poot_target::RoundingConversions::NONE;
        let limits = kg::BodyLimits {
            max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
            max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
        };
        let mut body = kg::generate(
            &kg::KernelRequest::Pointwise(kg::PointwiseSpec {
                out_shape: vec![4],
                numel: 4,
                leaves: vec![
                    kg::ViewOperand {
                        shape: vec![4],
                        layout: kg::Layout::contiguous(&[4]),
                    };
                    3
                ],
                kernel: kg::FusedKernel {
                    leaf_tys: vec![kg::LeafTy::I32, leaf, leaf],
                    steps: vec![kg::ScalarStep {
                        op: kg::FusedScalarOp::Select,
                        inputs: vec![
                            kg::FusedInput::Leaf(kg::LeafId::new(0)),
                            kg::FusedInput::Leaf(kg::LeafId::new(1)),
                            kg::FusedInput::Leaf(kg::LeafId::new(2)),
                        ],
                    }],
                    output: kg::FusedInput::Step(kg::StepId::new(0)),
                },
                form: kg::PointwiseForm::Float {
                    fold: kg::Fold::flat(4),
                },
            }),
            &caps,
            &limits,
        )
        .expect("a narrow select region generates")
        .body;
        body.name = "narrow_select".to_string();
        for target in [
            CodegenTarget::Nvptx,
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
        ] {
            let ir = emit_llvm_ir(&body, target).unwrap();
            assert!(
                ir.contains("select i1 %")
                    && ir.contains(&format!(", {llvm_ty} %"))
                    && ir.contains(&format!("load {llvm_ty}"))
                    && ir.contains(&format!("store {llvm_ty}")),
                "{llvm_ty} {target:?}: one select over the stored type\n{ir}"
            );
            let words: Vec<&str> = ir
                .split(|c: char| !c.is_alphanumeric())
                .filter(|word| !word.is_empty())
                .collect();
            for widened in ["fpext", "fptrunc", "float"] {
                assert!(
                    !words.contains(&widened),
                    "{llvm_ty} {target:?}: no `{widened}` in a move\n{ir}"
                );
            }
        }
    }
}
