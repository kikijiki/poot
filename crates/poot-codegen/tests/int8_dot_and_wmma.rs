//! POOT-1762 Part 1a: `Rvalue::Dot4I8Signed`, `WmmaDtype::S8`, and `Statement::WmmaPackS8`
//! lowering across NVPTX (`llc -mcpu=sm_80`), SPIR-V Vulkan (`llc` + `spirv-val` + `spirv-dis`),
//! and AMDGCN (`$POOT_AMD_CLANG -mcpu=gfx1151` + `llvm-objdump`), plus typed target refusals.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use poot_codegen::{CodegenTarget, EmitError, EmitRefusal, compile, emit_llvm_ir};
use poot_kernel_ir::{
    BasicBlock, BlockId, Body, Constant, FragmentMajor, FragmentRole, FragmentTy, IndexAxis,
    LaneMap, Local, LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement, Terminator, Ty,
    WmmaDtype, WmmaMat, WmmaShape, WorkgroupLocalDecl,
};
use poot_target::AmdArch;
use poot_test_util::toolchain::{require_amd_clang, require_tools};

fn out_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join("poot-codegen-test").join(tag);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn l(index: u32) -> Local {
    Local { index }
}

fn slice(elem: Ty, mutable: bool) -> Ty {
    Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(elem))),
    }
}

fn elem_place(param: u32, idx: u32) -> Place {
    Place {
        local: l(param),
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(idx))],
    }
}

/// Runtime-operand `Dot4I8Signed` kernel: `out[i] = dot4(a[i], b[i], acc[i])`.
fn dot4_runtime_kernel(name: &str) -> Body {
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::U32, false),
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::U32, false),
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::I32, false),
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::I32, true),
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: true,
        },
        LocalDecl {
            ty: Ty::I32,
            mutable: true,
        },
    ];
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(l(5)),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(l(6)),
                Rvalue::Dot4I8Signed {
                    a: Operand::Copy(elem_place(1, 5)),
                    b: Operand::Copy(elem_place(2, 5)),
                    acc: Operand::Copy(elem_place(3, 5)),
                },
            ),
            Statement::Assign(
                elem_place(4, 5),
                Rvalue::Use(Operand::Copy(Place::local(l(6)))),
            ),
        ],
        terminator: Terminator::Return,
    };
    let mut body = Body::new(name, 4, locals, vec![bb0, bb1]);
    body.workgroup_size = [32, 1, 1];
    body.verify().unwrap();
    body
}

/// Constant-operand `Dot4I8Signed` kernel with distinct `(a, b, acc)` constants so `spirv-dis`
/// proves `@llvm.spv.dot4add.i8packed(i32 %acc, i32 %a, i32 %b)` passes `%acc` as operand 0.
fn dot4_distinct_constants_kernel(name: &str, a: u32, b: u32, acc: i32) -> Body {
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::I32, true),
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: true,
        },
        LocalDecl {
            ty: Ty::I32,
            mutable: true,
        },
    ];
    let bb0 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(l(2)),
                Rvalue::Use(Operand::Const(Constant::Usize(0))),
            ),
            Statement::Assign(
                Place::local(l(3)),
                Rvalue::Dot4I8Signed {
                    a: Operand::Const(Constant::U32(a)),
                    b: Operand::Const(Constant::U32(b)),
                    acc: Operand::Const(Constant::I32(acc)),
                },
            ),
            Statement::Assign(
                elem_place(1, 2),
                Rvalue::Use(Operand::Copy(Place::local(l(3)))),
            ),
        ],
        terminator: Terminator::Return,
    };
    let mut body = Body::new(name, 1, locals, vec![bb0]);
    body.workgroup_size = [32, 1, 1];
    body.verify().unwrap();
    body
}

/// 16x16x16 `WmmaDtype::S8` kernel exercising `WmmaZero`, `WmmaLoadLds` (A from `Ty::U32` LDS
/// with 16-byte aligned stride 4), `WmmaPackS8` (B from runtime `Ty::U32` slice words under
/// `layout`), `WmmaMma`, `WmmaElemRead`, and `WmmaStore` to an `i32` output tile.
fn s8_wmma_kernel(name: &str, layout: LaneMap) -> Body {
    let shape = WmmaShape::M16N16K16;
    let word_count = match layout {
        LaneMap::CdnaMfma => 1usize,
        LaneMap::NvptxM16N8K16 => 2usize,
        LaneMap::Rdna3 => 4usize,
    };
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::U32, false), // 1: input words for LDS and B pack
            mutable: false,
        },
        LocalDecl {
            ty: slice(Ty::I32, true), // 2: output i32 tile + elem0
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize, // 3: lane index
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize, // 4: constant 0
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Fragment(FragmentTy::matrix(WmmaMat::A, WmmaDtype::S8, shape)), // 5: a_frag
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Fragment(FragmentTy::matrix(WmmaMat::B, WmmaDtype::S8, shape)), // 6: b_frag
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Fragment(FragmentTy::accumulator(WmmaDtype::S8, shape)), // 7: acc
            mutable: true,
        },
        LocalDecl {
            ty: Ty::I32, // 8: extracted accumulator element 0
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize, // 9: index 256 for elem0 write
            mutable: true,
        },
    ];
    let pack_words: Vec<Operand> = (0..word_count)
        .map(|i| {
            let _ = i;
            Operand::Copy(elem_place(1, 3))
        })
        .collect();
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(l(3)),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(l(4)),
                Rvalue::Use(Operand::Const(Constant::Usize(0))),
            ),
            Statement::Assign(
                Place::local(l(9)),
                Rvalue::Use(Operand::Const(Constant::Usize(256))),
            ),
            Statement::WorkgroupLocalWrite {
                array: 0,
                idx: Operand::Copy(Place::local(l(3))),
                value: Operand::Copy(elem_place(1, 3)),
            },
        ],
        terminator: Terminator::Barrier {
            target: BlockId { index: 2 },
        },
    };
    let bb2 = BasicBlock {
        statements: vec![
            Statement::WmmaZero {
                dtype: WmmaDtype::S8,
                shape,
                dst: l(7),
            },
            Statement::WmmaLoadLds {
                role: FragmentRole::Matrix(WmmaMat::A),
                dtype: WmmaDtype::S8,
                shape,
                array: 0,
                base: Operand::Const(Constant::Usize(0)),
                major: FragmentMajor::Row,
                stride: 4,
                dst: l(5),
            },
            Statement::WmmaPackS8 {
                which: WmmaMat::B,
                layout,
                words: pack_words.into_boxed_slice(),
                dst: l(6),
            },
            Statement::WmmaMma {
                dtype: WmmaDtype::S8,
                shape,
                a: l(5),
                b: l(6),
                c: l(7),
                dst: l(7),
            },
            Statement::WmmaElemRead {
                src: l(7),
                idx: 0,
                dst: l(8),
            },
            Statement::WmmaStore {
                dtype: WmmaDtype::S8,
                shape,
                tile: elem_place(2, 4),
                stride: 16,
                src: l(7),
            },
            Statement::Assign(
                elem_place(2, 9),
                Rvalue::Use(Operand::Copy(Place::local(l(8)))),
            ),
        ],
        terminator: Terminator::Return,
    };
    let mut body = Body::new(name, 2, locals, vec![bb0, bb1, bb2]);
    body.workgroup_size = [32, 1, 1];
    body.workgroup_locals = vec![WorkgroupLocalDecl {
        elem_ty: Ty::U32,
        len: 64,
    }];
    body.verify().unwrap();
    body
}

#[test]
fn nvptx_dot4_and_s8_wmma_compile_to_dp4a_mma_and_ldmatrix() {
    require_tools(&["llc", "opt"]);
    let dir = out_dir("q8-1-nvptx");

    let dot_body = dot4_runtime_kernel("dot4_nvptx");
    let dot_out = poot_codegen::artifact_path(&dir, "dot4_nvptx", CodegenTarget::Nvptx);
    compile(&dot_body, CodegenTarget::Nvptx, &dot_out).expect("NVPTX dot4 compile");
    let dot_ptx = std::fs::read_to_string(&dot_out).unwrap();
    assert!(dot_ptx.contains("dp4a.s32.s32"), "{dot_ptx}");

    let wmma_body = s8_wmma_kernel("s8_wmma_nvptx", LaneMap::NvptxM16N8K16);
    let wmma_out = poot_codegen::artifact_path(&dir, "s8_wmma_nvptx", CodegenTarget::Nvptx);
    compile(&wmma_body, CodegenTarget::Nvptx, &wmma_out).expect("NVPTX S8 WMMA compile");
    let wmma_ptx = std::fs::read_to_string(&wmma_out).unwrap();
    assert!(
        wmma_ptx.contains("ldmatrix.sync.aligned.m8n8.x2.shared.b16"),
        "expected ldmatrix.sync.aligned.m8n8.x2.shared.b16 in PTX:\n{wmma_ptx}"
    );
    assert!(
        wmma_ptx.contains("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32"),
        "expected mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 in PTX:\n{wmma_ptx}"
    );
}

#[test]
fn spirv_dot4_validates_and_preserves_operand_order() {
    require_tools(&["llc", "opt", "spirv-val", "spirv-dis"]);
    let dir = out_dir("q8-1-spirv");

    // Three distinct constants so OpSDot and OpIAdd operand roles are unambiguously identified.
    let a = 0x0102_0304u32;
    let b = 0x0506_0708u32;
    let acc = 1000i32;
    let body = dot4_distinct_constants_kernel("dot4_spirv_order", a, b, acc);
    let out = poot_codegen::artifact_path(&dir, "dot4_spirv_order", CodegenTarget::SpirvVulkan);
    compile(&body, CodegenTarget::SpirvVulkan, &out).expect("SPIR-V dot4 compile");

    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&val.stderr)
    );

    let dis = Command::new("spirv-dis").arg(&out).output().unwrap();
    assert!(dis.status.success(), "spirv-dis failed");
    let text = String::from_utf8_lossy(&dis.stdout);
    assert!(
        text.contains("OpExtension \"SPV_KHR_integer_dot_product\""),
        "{text}"
    );

    // Map SSA constant id -> numeric literal string from `OpConstant %uint <val>`.
    let mut const_vals: HashMap<String, String> = HashMap::new();
    let mut sdot_result: Option<String> = None;
    let mut sdot_ops: Option<(String, String)> = None;
    let mut iadd_ops: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() >= 5 && tokens[1] == "=" && tokens[2] == "OpConstant" {
            const_vals.insert(tokens[0].to_string(), tokens[4].to_string());
        } else if tokens.len() >= 6 && tokens[1] == "=" && tokens[2] == "OpSDot" {
            assert_eq!(
                tokens.get(6).copied(),
                Some("PackedVectorFormat4x8Bit"),
                "scalar OpSDot must carry PackedVectorFormat4x8Bit:\n{text}"
            );
            sdot_result = Some(tokens[0].to_string());
            sdot_ops = Some((tokens[4].to_string(), tokens[5].to_string()));
        } else if tokens.len() >= 6 && tokens[1] == "=" && tokens[2] == "OpIAdd" {
            iadd_ops.push((tokens[4].to_string(), tokens[5].to_string()));
        }
    }

    let sdot_res = sdot_result.unwrap_or_else(|| panic!("missing OpSDot in SPIR-V:\n{text}"));
    let (op0, op1) = sdot_ops.unwrap();
    let v0 = const_vals.get(&op0).map(String::as_str);
    let v1 = const_vals.get(&op1).map(String::as_str);
    let a_str = a.to_string();
    let b_str = b.to_string();
    let acc_str = acc.to_string();
    let sdot_matches_ab = (v0 == Some(a_str.as_str()) && v1 == Some(b_str.as_str()))
        || (v0 == Some(b_str.as_str()) && v1 == Some(a_str.as_str()));
    assert!(
        sdot_matches_ab,
        "OpSDot must multiply a={a} and b={b}, got ({op0}={v0:?}, {op1}={v1:?}):\n{text}"
    );

    let iadd_adds_acc = iadd_ops.iter().any(|(lhs, rhs)| {
        (lhs == &sdot_res && const_vals.get(rhs).map(String::as_str) == Some(acc_str.as_str()))
            || (rhs == &sdot_res
                && const_vals.get(lhs).map(String::as_str) == Some(acc_str.as_str()))
    });
    assert!(
        iadd_adds_acc,
        "OpIAdd must add OpSDot result {sdot_res} and acc={acc}:\n{text}"
    );
}

#[test]
fn amdgcn_gfx1151_dot4_and_s8_wmma_compile_to_sudot4_and_wmma_iu8() {
    let clang = require_amd_clang();
    let objdump = clang.parent().unwrap().join("llvm-objdump");
    assert!(
        objdump.exists(),
        "llvm-objdump not found next to POOT_AMD_CLANG ({})",
        clang.display()
    );
    let dir = out_dir("q8-1-amdgcn");
    let gfx1151 = CodegenTarget::AmdGcn(AmdArch::gfx1151());

    let dot_body = dot4_runtime_kernel("dot4_gfx1151");
    let dot_ir = emit_llvm_ir(&dot_body, gfx1151).expect("gfx1151 dot4 IR");
    assert!(dot_ir.contains("@llvm.amdgcn.sudot4("), "{dot_ir}");
    assert!(!dot_ir.contains("sdot4"), "{dot_ir}");

    // Pre-GFX11 dot1-insts target selects sdot4 instead of sudot4.
    let gfx90a_ir = emit_llvm_ir(&dot_body, CodegenTarget::AmdGcn(AmdArch::new("gfx90a", 64)))
        .expect("gfx90a dot4 IR");
    assert!(gfx90a_ir.contains("@llvm.amdgcn.sdot4("), "{gfx90a_ir}");
    assert!(!gfx90a_ir.contains("sudot4"), "{gfx90a_ir}");

    let dot_hsaco = poot_codegen::artifact_path(&dir, "dot4_gfx1151", gfx1151);
    compile(&dot_body, gfx1151, &dot_hsaco).expect("gfx1151 dot4 compile");
    let dot_dis = Command::new(&objdump)
        .args(["-d"])
        .arg(&dot_hsaco)
        .output()
        .expect("llvm-objdump dot4");
    assert!(dot_dis.status.success());
    let dot_isa = String::from_utf8_lossy(&dot_dis.stdout);
    assert!(
        dot_isa.contains("v_dot4_i32_iu8") || dot_isa.contains("v_dot4_i32_i8"),
        "{dot_isa}"
    );
    assert!(!dot_isa.contains("sdot4"), "{dot_isa}");

    let wmma_body = s8_wmma_kernel("s8_wmma_gfx1151", LaneMap::Rdna3);
    let wmma_ir = emit_llvm_ir(&wmma_body, gfx1151).expect("gfx1151 S8 WMMA IR");
    assert!(
        wmma_ir.contains("@llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32("),
        "{wmma_ir}"
    );
    assert!(
        wmma_ir.contains("load <4 x i32>, ptr addrspace(3)") && wmma_ir.contains("align 16"),
        "{wmma_ir}"
    );

    let wmma_hsaco = poot_codegen::artifact_path(&dir, "s8_wmma_gfx1151", gfx1151);
    compile(&wmma_body, gfx1151, &wmma_hsaco).expect("gfx1151 S8 WMMA compile");
    let wmma_dis = Command::new(&objdump)
        .args(["-d"])
        .arg(&wmma_hsaco)
        .output()
        .expect("llvm-objdump wmma");
    assert!(wmma_dis.status.success());
    let wmma_isa = String::from_utf8_lossy(&wmma_dis.stdout);
    assert!(wmma_isa.contains("v_wmma_i32_16x16x16_iu8"), "{wmma_isa}");
    assert!(
        wmma_isa.contains("ds_load_b128") || wmma_isa.contains("ds_read_b128"),
        "expected 128-bit LDS vector load in gfx1151 ISA:\n{wmma_isa}"
    );
}

#[test]
fn unsupported_targets_refuse_dot4_and_s8_wmma_with_typed_errors() {
    let dot_body = dot4_distinct_constants_kernel("dot4_refusal", 1, 2, 3);
    for target in [
        CodegenTarget::AieCore,
        CodegenTarget::AmdGcn(AmdArch::new("gfx900", 64)),
    ] {
        let err = emit_llvm_ir(&dot_body, target).unwrap_err();
        assert!(
            matches!(
                err,
                EmitError::Unsupported(EmitRefusal::IntegerDotUnsupported { target: t }) if t == target
            ),
            "expected IntegerDotUnsupported for {target:?}, got {err:?}"
        );
    }

    let s8_rdna = s8_wmma_kernel("s8_refusal_rdna", LaneMap::Rdna3);
    for target in [
        CodegenTarget::SpirvVulkan,
        CodegenTarget::AmdGcn(AmdArch::new("gfx1151", 64)),
        CodegenTarget::AmdGcn(AmdArch::new("gfx1201", 32)),
        CodegenTarget::AmdGcn(AmdArch::new("gfx90a", 64)),
        CodegenTarget::AmdGcn(AmdArch::new("gfx942", 64)),
    ] {
        let err = emit_llvm_ir(&s8_rdna, target).unwrap_err();
        assert!(
            matches!(
                err,
                EmitError::Unsupported(EmitRefusal::IntMatrixUnsupported { target: t }) if t == target
            ),
            "expected IntMatrixUnsupported for {target:?}, got {err:?}"
        );
    }

    // Minimal no-LDS S8 fragment body so AieCore hits IntMatrixUnsupported rather than WorkgroupMemory.
    let mut s8_aie = Body::new(
        "s8_refusal_aie",
        0,
        vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::accumulator(WmmaDtype::S8, WmmaShape::M4N8K8)),
                mutable: true,
            },
        ],
        vec![BasicBlock {
            statements: vec![Statement::WmmaZero {
                dtype: WmmaDtype::S8,
                shape: WmmaShape::M4N8K8,
                dst: l(1),
            }],
            terminator: Terminator::Return,
        }],
    );
    s8_aie.workgroup_size = [1, 1, 1];
    let err_aie = emit_llvm_ir(&s8_aie, CodegenTarget::AieCore).unwrap_err();
    assert!(
        matches!(
            err_aie,
            EmitError::Unsupported(EmitRefusal::IntMatrixUnsupported {
                target: CodegenTarget::AieCore
            })
        ),
        "expected IntMatrixUnsupported for AieCore, got {err_aie:?}"
    );

    // Mismatched WmmaPackS8 lane maps are refused with WmmaPackLayout.
    let err_nv = emit_llvm_ir(&s8_rdna, CodegenTarget::Nvptx).unwrap_err();
    assert!(
        matches!(
            err_nv,
            EmitError::Unsupported(EmitRefusal::WmmaPackLayout {
                layout: LaneMap::Rdna3,
                target: CodegenTarget::Nvptx,
            })
        ),
        "expected WmmaPackLayout on NVPTX, got {err_nv:?}"
    );
    let s8_nv = s8_wmma_kernel("s8_refusal_nv", LaneMap::NvptxM16N8K16);
    let gfx1151 = CodegenTarget::AmdGcn(AmdArch::gfx1151());
    let err_amd = emit_llvm_ir(&s8_nv, gfx1151).unwrap_err();
    assert!(
        matches!(
            err_amd,
            EmitError::Unsupported(EmitRefusal::WmmaPackLayout {
                layout: LaneMap::NvptxM16N8K16,
                target: t,
            }) if t == gfx1151
        ),
        "expected WmmaPackLayout on gfx1151, got {err_amd:?}"
    );
}

#[test]
fn cdna_mfma_emits_and_compiles_wave64_bf16_and_f16_and_refuses_elem_idx_out_of_range() {
    use poot_kernel_ir::{FragmentMajor, FragmentRole};

    let gfx942 = CodegenTarget::AmdGcn(AmdArch::new("gfx942", 64));
    for (dtype, elem_ty, expected_intrin) in [
        (
            WmmaDtype::Bf16,
            Ty::BF16,
            "@llvm.amdgcn.mfma.f32.16x16x16bf16.1k(",
        ),
        (
            WmmaDtype::F16,
            Ty::F16,
            "@llvm.amdgcn.mfma.f32.16x16x16f16(",
        ),
    ] {
        let shape = WmmaShape::M16N16K16;
        let locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice(elem_ty.clone(), false),
                mutable: false,
            },
            LocalDecl {
                ty: slice(Ty::F32, true),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::F32,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::A,
                    dtype,
                    shape,
                    FragmentMajor::Row,
                )),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::B,
                    dtype,
                    shape,
                    FragmentMajor::Col,
                )),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::accumulator(dtype, shape)),
                mutable: true,
            },
        ];
        let mut body = Body::new(
            format!("cdna_mfma_{dtype:?}"),
            2,
            locals,
            vec![BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(l(3)),
                        Rvalue::Use(Operand::Const(Constant::Usize(0))),
                    ),
                    Statement::WmmaZero {
                        dtype,
                        shape,
                        dst: l(7),
                    },
                    Statement::WmmaLoad {
                        role: FragmentRole::Matrix(WmmaMat::A),
                        dtype,
                        shape,
                        tile: Place {
                            local: l(1),
                            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(3))],
                        },
                        stride: 16,
                        dst: l(5),
                    },
                    Statement::WmmaLoadLds {
                        role: FragmentRole::Matrix(WmmaMat::B),
                        dtype,
                        shape,
                        array: 0,
                        base: Operand::Const(Constant::Usize(0)),
                        major: FragmentMajor::Col,
                        stride: 24,
                        dst: l(6),
                    },
                    Statement::WmmaMma {
                        dtype,
                        shape,
                        a: l(5),
                        b: l(6),
                        c: l(7),
                        dst: l(7),
                    },
                    Statement::WmmaElemRead {
                        src: l(7),
                        idx: 3,
                        dst: l(4),
                    },
                    Statement::WmmaElemWrite {
                        dst: l(7),
                        idx: 3,
                        value: Operand::Copy(Place::local(l(4))),
                    },
                    Statement::WmmaStoreLds {
                        dtype,
                        shape,
                        array: 1,
                        base: Operand::Const(Constant::Usize(0)),
                        major: FragmentMajor::Row,
                        stride: 16,
                        src: l(7),
                    },
                    Statement::WmmaLoadLds {
                        role: FragmentRole::Accumulator,
                        dtype,
                        shape,
                        array: 1,
                        base: Operand::Const(Constant::Usize(0)),
                        major: FragmentMajor::Row,
                        stride: 16,
                        dst: l(7),
                    },
                    Statement::WmmaStore {
                        dtype,
                        shape,
                        tile: Place {
                            local: l(2),
                            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(3))],
                        },
                        stride: 16,
                        src: l(7),
                    },
                ],
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_size = [64, 1, 1];
        body.workgroup_locals
            .push(poot_kernel_ir::WorkgroupLocalDecl {
                elem_ty,
                len: 16 * 24,
            });
        body.workgroup_locals
            .push(poot_kernel_ir::WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: 256,
            });
        body.verify().unwrap();

        let ir = emit_llvm_ir(&body, gfx942).expect("gfx942 MFMA IR");
        assert!(ir.contains(expected_intrin), "{ir}");
        assert!(ir.contains("<2 x i32>"), "{ir}");
        assert!(ir.contains("<4 x float>"), "{ir}");
        assert!(ir.contains("and i32") && ir.contains(", 63"), "{ir}");

        if std::env::var_os("POOT_AMD_CLANG").is_some() {
            let dir = std::env::temp_dir().join("poot-codegen-cdna-mfma-test");
            std::fs::create_dir_all(&dir).unwrap();
            let out = dir.join(format!("cdna_mfma_{dtype:?}.hsaco"));
            compile(&body, gfx942, &out).expect("offline gfx942 HSACO compile");
            assert!(std::fs::metadata(&out).unwrap().len() > 0);
        }

        // Element index 4 (>= 4) is valid in target-independent Body::verify (< 8), runs on Rdna3
        // (<8 x float>), and is refused with FragmentElementIndex on wave64 CdnaMfma (<4 x float>).
        let mut bad_read = body.clone();
        bad_read.blocks[0].statements[5] = Statement::WmmaElemRead {
            src: l(7),
            idx: 4,
            dst: l(4),
        };
        let err = emit_llvm_ir(&bad_read, gfx942).unwrap_err();
        assert!(
            matches!(
                err,
                EmitError::Unsupported(EmitRefusal::FragmentElementIndex {
                    idx: 4,
                    elements: 4,
                    target: t,
                }) if t == gfx942
            ),
            "expected FragmentElementIndex on gfx942 read idx=4, got {err:?}"
        );
        let mut bad_write = body;
        bad_write.blocks[0].statements[6] = Statement::WmmaElemWrite {
            dst: l(7),
            idx: 4,
            value: Operand::Copy(Place::local(l(4))),
        };
        let err_w = emit_llvm_ir(&bad_write, gfx942).unwrap_err();
        assert!(
            matches!(
                err_w,
                EmitError::Unsupported(EmitRefusal::FragmentElementIndex {
                    idx: 4,
                    elements: 4,
                    target: t,
                }) if t == gfx942
            ),
            "expected FragmentElementIndex on gfx942 write idx=4, got {err_w:?}"
        );
    }
}
