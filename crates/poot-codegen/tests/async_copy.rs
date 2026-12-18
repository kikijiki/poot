//! Cross-backend tests for `Statement::AsyncCopyGlobalToLds`, `AsyncCommitGroup`, and `AsyncWaitGroup`
//! (POOT-150a):
//! - `CodegenSupport::async_global_to_lds` capability flag per target.
//! - NVPTX (`sm_80+`): LLVM IR omits `inbounds` on predicated global GEPs; compiled `.ptx` after `opt -O2`
//!   emits real `cp.async.cg.shared.global`, `cp.async.ca.shared.global`, `cp.async.commit_group`, and
//!   `cp.async.wait_group` with zero `call.uni`, and validates with offline `ptxas -v -arch=sm_80` via the
//!   local podman CUDA 13.2 image when available.
//! - `SpirvVulkan`: synchronous guarded fallback compiles cleanly and passes `spirv-val --target-env vulkan1.3`.
//! - `AmdGcn(gfx1151)`: synchronous guarded fallback compiles cleanly with zero `load_lds` instructions.
//! - `AieCore`: returns `EmitRefusal::AieCore(AieCoreGap::WorkgroupMemory)`.

use std::path::PathBuf;
use std::process::Command;

use poot_codegen::{
    AieCoreGap, CodegenTarget, EmitError, EmitRefusal, capability, compile, emit_llvm_ir,
};
use poot_kernel_ir::{
    AsyncCopyCache, BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, IndexBound, IndexWidth,
    Local, LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement, SwitchTargets, Terminator,
    Ty, WorkgroupLocalDecl,
};
use poot_test_util::toolchain::{require_amd_clang, require_tools};

const CUDA_IMAGE: &str = "docker.io/nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04";

fn l(index: u32) -> Local {
    Local { index }
}

fn copy(local: u32) -> Operand {
    Operand::Copy(Place::local(l(local)))
}

fn slice_ty(elem: Ty, mutable: bool) -> Ty {
    Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(elem))),
    }
}

fn elem_place(param: u32, idx_local: u32) -> Place {
    Place {
        local: l(param),
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(idx_local))],
    }
}

fn out_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join("poot-codegen-test").join(tag);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Multi-variant async copy kernel exercising `.cg` (16 B unpredicated + predicated), `.ca` (4 B + 8 B
/// unpredicated + 8 B predicated), `AsyncCommitGroup`, and `AsyncWaitGroup` (`max_pending = 1` and `0`).
///
/// `_1: &[f32]`, `_2: &mut [f32]`, `_3: tid`, `_4: len`, `_5: pred`, `_6: src_idx`, `_7: dst_idx`,
/// `_8: loaded`, `_9: dst_idx_b`, `_10: dst_idx_c`.
fn multi_mode_async_f32_kernel(name: &str) -> Body {
    let locals = vec![
        Ty::Unit,
        slice_ty(Ty::F32, false),
        slice_ty(Ty::F32, true),
        Ty::Usize,
        Ty::Usize,
        Ty::Bool,
        Ty::Usize,
        Ty::Usize,
        Ty::F32,
        Ty::Usize,
        Ty::Usize,
    ]
    .into_iter()
    .map(|ty| LocalDecl { ty, mutable: true })
    .collect();

    let blocks = vec![
        BasicBlock {
            statements: vec![],
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(l(3)),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 1 },
            },
        },
        BasicBlock {
            statements: vec![
                Statement::Assign(Place::local(l(4)), Rvalue::Len(Place::local(l(1)))),
                // src_idx = tid * 4 (16-byte aligned for f32)
                Statement::Assign(
                    Place::local(l(6)),
                    Rvalue::BinaryOp(BinOp::Mul, copy(3), Operand::Const(Constant::Usize(4))),
                ),
                Statement::Assign(
                    Place::local(l(5)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(6), copy(4)),
                ),
                // Group 0: unpredicated .cg 16B + unpredicated .ca 4B
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(6),
                    src: elem_place(1, 6),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: None,
                },
                Statement::Assign(
                    Place::local(l(7)),
                    Rvalue::BinaryOp(BinOp::Add, copy(6), Operand::Const(Constant::Usize(256))),
                ),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(7),
                    src: elem_place(1, 6),
                    bytes: 4,
                    cache: AsyncCopyCache::CacheAll,
                    predicate: None,
                },
                Statement::AsyncCommitGroup,
                // Group 1: predicated .cg 16B + predicated .ca 8B
                Statement::Assign(
                    Place::local(l(9)),
                    Rvalue::BinaryOp(BinOp::Add, copy(6), Operand::Const(Constant::Usize(512))),
                ),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(9),
                    src: elem_place(1, 6),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: Some(copy(5)),
                },
                Statement::Assign(
                    Place::local(l(10)),
                    Rvalue::BinaryOp(BinOp::Add, copy(6), Operand::Const(Constant::Usize(768))),
                ),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(10),
                    src: elem_place(1, 6),
                    bytes: 8,
                    cache: AsyncCopyCache::CacheAll,
                    predicate: Some(copy(5)),
                },
                Statement::AsyncCommitGroup,
                // Wait for Group 0 while Group 1 remains in flight, then drain Group 1.
                Statement::AsyncWaitGroup { max_pending: 1 },
            ],
            terminator: Terminator::Barrier {
                target: BlockId { index: 2 },
            },
        },
        BasicBlock {
            statements: vec![
                Statement::AsyncWaitGroup { max_pending: 0 },
                Statement::Assign(
                    Place::local(l(8)),
                    Rvalue::WorkgroupLocalRead {
                        array: 0,
                        idx: copy(6),
                    },
                ),
                Statement::Assign(elem_place(2, 6), Rvalue::Use(copy(8))),
                Statement::Assign(
                    Place::local(l(8)),
                    Rvalue::WorkgroupLocalRead {
                        array: 0,
                        idx: copy(9),
                    },
                ),
                Statement::Assign(elem_place(2, 3), Rvalue::Use(copy(8))),
            ],
            terminator: Terminator::Return,
        },
    ];
    let mut body = Body::new(name, 2, locals, blocks);
    body.workgroup_size = [64, 1, 1];
    body.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::F32,
        len: 1024,
    });
    body
}

/// Predicated packed `src_elem` (`F16` or `BF16`) -> `Ty::U32` LDS async copy kernel with a 2-stage loop.
fn packed_async_ring_kernel(name: &str, src_elem: Ty, lds_words: u32) -> Body {
    // _1: &[src_elem], _2: &mut [u32], _3: tid, _4: len, _5: iter, _6: src_idx, _7: dst_idx,
    // _8: pred, _9: cond, _10: val
    let locals = vec![
        Ty::Unit,
        slice_ty(src_elem, false),
        slice_ty(Ty::U32, true),
        Ty::Usize,
        Ty::Usize,
        Ty::Usize,
        Ty::Usize,
        Ty::Usize,
        Ty::Bool,
        Ty::Bool,
        Ty::U32,
    ]
    .into_iter()
    .map(|ty| LocalDecl { ty, mutable: true })
    .collect();

    let blocks = vec![
        BasicBlock {
            statements: vec![],
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(l(3)),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 1 },
            },
        },
        // bb1: prologue commits 2 groups
        BasicBlock {
            statements: vec![
                Statement::Assign(Place::local(l(4)), Rvalue::Len(Place::local(l(1)))),
                Statement::Assign(
                    Place::local(l(5)),
                    Rvalue::Use(Operand::Const(Constant::Usize(0))),
                ),
                Statement::Assign(
                    Place::local(l(6)),
                    Rvalue::BinaryOp(BinOp::Mul, copy(3), Operand::Const(Constant::Usize(8))),
                ),
                Statement::Assign(
                    Place::local(l(7)),
                    Rvalue::BinaryOp(BinOp::Mul, copy(3), Operand::Const(Constant::Usize(4))),
                ),
                Statement::Assign(
                    Place::local(l(8)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(6), copy(4)),
                ),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(7),
                    src: elem_place(1, 6),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: Some(copy(8)),
                },
                Statement::AsyncCommitGroup,
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(7),
                    src: elem_place(1, 6),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: Some(copy(8)),
                },
                Statement::AsyncCommitGroup,
            ],
            terminator: Terminator::Goto {
                target: BlockId { index: 2 },
            },
        },
        // bb2: loop header (wait(1) + barrier)
        BasicBlock {
            statements: vec![Statement::AsyncWaitGroup { max_pending: 1 }],
            terminator: Terminator::Barrier {
                target: BlockId { index: 3 },
            },
        },
        // bb3: consume LDS word, bump iter, branch
        BasicBlock {
            statements: vec![
                Statement::Assign(
                    Place::local(l(10)),
                    Rvalue::WorkgroupLocalRead {
                        array: 0,
                        idx: copy(7),
                    },
                ),
                Statement::Assign(elem_place(2, 7), Rvalue::Use(copy(10))),
                Statement::Assign(
                    Place::local(l(5)),
                    Rvalue::BinaryOp(BinOp::Add, copy(5), Operand::Const(Constant::Usize(1))),
                ),
                Statement::Assign(
                    Place::local(l(9)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(5), Operand::Const(Constant::Usize(4))),
                ),
            ],
            terminator: Terminator::SwitchInt {
                discr: copy(9),
                targets: SwitchTargets {
                    branches: vec![(0, BlockId { index: 5 })],
                    otherwise: BlockId { index: 4 },
                },
            },
        },
        // bb4: refill + commit, loop back
        BasicBlock {
            statements: vec![
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: copy(7),
                    src: elem_place(1, 6),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: Some(copy(8)),
                },
                Statement::AsyncCommitGroup,
            ],
            terminator: Terminator::Goto {
                target: BlockId { index: 2 },
            },
        },
        // bb5: drain before return
        BasicBlock {
            statements: vec![Statement::AsyncWaitGroup { max_pending: 0 }],
            terminator: Terminator::Return,
        },
    ];

    let mut body = Body::new(name, 2, locals, blocks);
    body.workgroup_size = [64, 1, 1];
    body.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::U32,
        len: lds_words,
    });
    body
}

#[test]
fn capability_reports_async_global_to_lds_only_on_nvptx() {
    assert!(capability(CodegenTarget::Nvptx).async_global_to_lds);
    assert!(!capability(CodegenTarget::SpirvVulkan).async_global_to_lds);
    assert!(
        !capability(CodegenTarget::AmdGcn(poot_target::AmdArch::gfx1151())).async_global_to_lds
    );
    assert!(!capability(CodegenTarget::AieCore).async_global_to_lds);
}

#[test]
fn nvptx_emits_real_cp_async_ptx_without_inbounds_on_predicated_gep() {
    require_tools(&["opt", "llc"]);
    let dir = out_dir("async-copy-nvptx");

    let body = multi_mode_async_f32_kernel("async_multi_nvptx");
    let ir = emit_llvm_ir(&body, CodegenTarget::Nvptx).expect("NVPTX IR emits");

    // Predicated GEPs must omit `inbounds` (2 predicated + 2 unpredicated copies).
    let non_inbounds_geps = ir
        .lines()
        .filter(|line| line.contains("= getelementptr float, ptr addrspace(1) %p1,"))
        .count();
    let inbounds_geps = ir
        .lines()
        .filter(|line| line.contains("= getelementptr inbounds float, ptr addrspace(1) %p1,"))
        .count();
    assert_eq!(
        non_inbounds_geps, 2,
        "predicated copies omit inbounds:\n{ir}"
    );
    assert_eq!(inbounds_geps, 2, "unpredicated copies keep inbounds:\n{ir}");
    assert!(ir.contains("select i1 "), "predicated zfill select:\n{ir}");

    let ptx_path = poot_codegen::artifact_path(&dir, "async_multi_nvptx", CodegenTarget::Nvptx);
    compile(&body, CodegenTarget::Nvptx, &ptx_path).expect("NVPTX compiles");
    let ptx = std::fs::read_to_string(&ptx_path).expect("readable ptx");

    assert!(
        ptx.contains("cp.async.cg.shared.global"),
        "missing .cg:\n{ptx}"
    );
    assert!(
        ptx.contains("cp.async.ca.shared.global"),
        "missing .ca:\n{ptx}"
    );
    assert!(
        ptx.contains("cp.async.commit_group;"),
        "missing commit_group:\n{ptx}"
    );
    assert!(
        ptx.contains("cp.async.wait_group"),
        "missing wait_group:\n{ptx}"
    );
    assert!(
        !ptx.contains("call.uni"),
        "unexpected unresolved intrinsic call.uni:\n{ptx}"
    );

    // Also compile a narrowed-index + dynamic-LDS (>48 KiB) packed BF16 -> U32 ring kernel.
    let mut ring = packed_async_ring_kernel("async_ring_bf16_dyn", Ty::BF16, 16_384);
    ring.index_width = IndexWidth::U32(IndexBound {
        scale: 1,
        slack: 65_536,
    });
    let ring_ptx_path =
        poot_codegen::artifact_path(&dir, "async_ring_bf16_dyn", CodegenTarget::Nvptx);
    compile(&ring, CodegenTarget::Nvptx, &ring_ptx_path).expect("NVPTX ring compiles");
    let ring_ptx = std::fs::read_to_string(&ring_ptx_path).expect("readable ring ptx");
    assert!(ring_ptx.contains("cp.async.cg.shared.global"), "{ring_ptx}");
    assert!(ring_ptx.contains("cp.async.commit_group;"), "{ring_ptx}");
    assert!(ring_ptx.contains("cp.async.wait_group"), "{ring_ptx}");
    assert!(!ring_ptx.contains("call.uni"), "{ring_ptx}");

    // Validate both PTX files offline with `ptxas -v -arch=sm_80` via local podman CUDA image if present.
    let has_cuda = Command::new("podman")
        .args(["image", "exists", CUDA_IMAGE])
        .status()
        .is_ok_and(|s| s.success());
    if has_cuda {
        for file in ["async_multi_nvptx.ptx", "async_ring_bf16_dyn.ptx"] {
            let out = Command::new("podman")
                .args([
                    "run",
                    "--rm",
                    "-v",
                    &format!("{}:/work:ro", dir.display()),
                    CUDA_IMAGE,
                    "ptxas",
                    "-v",
                    "-arch=sm_80",
                    "-o",
                    "/tmp/out.cubin",
                    &format!("/work/{file}"),
                ])
                .output()
                .expect("podman ptxas runs");
            assert!(
                out.status.success(),
                "ptxas failed on {file}:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn spirv_sync_fallback_passes_spirv_val() {
    require_tools(&["opt", "llc", "spirv-val"]);
    let dir = out_dir("async-copy-spirv");

    for body in [
        multi_mode_async_f32_kernel("async_multi_spirv"),
        packed_async_ring_kernel("async_ring_f16_spirv", Ty::F16, 256),
    ] {
        let ir = emit_llvm_ir(&body, CodegenTarget::SpirvVulkan).expect("SPIR-V IR emits");
        assert!(
            !ir.contains("cp.async"),
            "SPIR-V IR must not contain cp.async:\n{ir}"
        );
        let spv_path = poot_codegen::artifact_path(&dir, &body.name, CodegenTarget::SpirvVulkan);
        compile(&body, CodegenTarget::SpirvVulkan, &spv_path).expect("SPIR-V compiles");
        let val = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&spv_path)
            .output()
            .expect("spirv-val runs");
        assert!(
            val.status.success(),
            "spirv-val failed on {}:\n{}",
            body.name,
            String::from_utf8_lossy(&val.stderr)
        );
    }
}

#[test]
fn amdgcn_gfx1151_sync_fallback_compiles_with_zero_load_lds() {
    let clang = require_amd_clang();
    let objdump = clang.parent().unwrap().join("llvm-objdump");
    assert!(
        objdump.exists(),
        "llvm-objdump not found next to POOT_AMD_CLANG ({})",
        clang.display()
    );
    let dir = out_dir("async-copy-amdgcn");
    let target = CodegenTarget::AmdGcn(poot_target::AmdArch::gfx1151());

    for body in [
        multi_mode_async_f32_kernel("async_multi_amd"),
        packed_async_ring_kernel("async_ring_f16_amd", Ty::F16, 256),
        packed_async_ring_kernel("async_ring_bf16_amd", Ty::BF16, 256),
    ] {
        let ir = emit_llvm_ir(&body, target).expect("AMDGCN IR emits");
        assert!(
            !ir.contains("load.lds") && !ir.contains("load.to.lds") && !ir.contains("cp.async"),
            "AMDGCN IR must not emit direct-to-LDS intrinsics:\n{ir}"
        );
        let hsaco_path = poot_codegen::artifact_path(&dir, &body.name, target);
        compile(&body, target, &hsaco_path).expect("AMDGCN gfx1151 compiles");

        let disasm = Command::new(&objdump)
            .args(["-d"])
            .arg(&hsaco_path)
            .output()
            .expect("run llvm-objdump");
        assert!(
            disasm.status.success(),
            "llvm-objdump -d failed for {}: {}",
            hsaco_path.display(),
            String::from_utf8_lossy(&disasm.stderr)
        );
        let text = String::from_utf8_lossy(&disasm.stdout);
        assert!(
            !text.contains("load_lds"),
            "AMDGCN disassembly must contain zero load_lds instructions:\n{text}"
        );
    }
}

#[test]
fn aie_core_refuses_async_copy_as_workgroup_memory() {
    // Thread-index-free single-block bodies so AieCore reaches the async-copy statements directly.
    let make = |stmts: Vec<Statement>| {
        let locals = vec![Ty::Unit, slice_ty(Ty::F32, false), Ty::Usize]
            .into_iter()
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let mut all_stmts = vec![Statement::Assign(
            Place::local(l(2)),
            Rvalue::Use(Operand::Const(Constant::Usize(0))),
        )];
        all_stmts.extend(stmts);
        let mut body = Body::new(
            "async_aie",
            1,
            locals,
            vec![BasicBlock {
                statements: all_stmts,
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_size = [1, 1, 1];
        body.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: 16,
        });
        body
    };

    for body in [
        make(vec![
            Statement::AsyncCopyGlobalToLds {
                dst_array: 0,
                dst_idx: Operand::Const(Constant::Usize(0)),
                src: elem_place(1, 2),
                bytes: 16,
                cache: AsyncCopyCache::BypassL1,
                predicate: None,
            },
            Statement::AsyncCommitGroup,
            Statement::AsyncWaitGroup { max_pending: 0 },
        ]),
        make(vec![
            Statement::AsyncCommitGroup,
            Statement::AsyncWaitGroup { max_pending: 0 },
        ]),
        make(vec![Statement::AsyncWaitGroup { max_pending: 0 }]),
    ] {
        let err = emit_llvm_ir(&body, CodegenTarget::AieCore).unwrap_err();
        assert!(
            matches!(
                err,
                EmitError::Unsupported(EmitRefusal::AieCore(AieCoreGap::WorkgroupMemory))
            ),
            "expected AieCoreGap::WorkgroupMemory, got {err:?}"
        );
    }
}
