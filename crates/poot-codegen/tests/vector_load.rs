//! `Rvalue::VectorLoad` of integer lanes lowers on every vector-capable target from the alignment the emitter
//! proved. NVPTX and AMDGPU load `<lanes x i32>` through the param's own pointer, at the stamped alignment, next to
//! the scalar reads of the same param. SpirvVulkan declares a param that is only vector-loaded (with whole-vector
//! alignment) as a vector resource and reads any other param's lanes as scalars. The values each lowering reads are
//! checked on the devices (`u32x4_vector_load_matches_scalar_loads_on_*`); these rows pin the shape of the lowering.

use std::path::PathBuf;
use std::process::Command;

use poot_codegen::{CodegenTarget, compile, emit_llvm_ir};
use poot_kernel_ir::test_support::{u32_vector_load_kernel, u32_vector_load_mixed_kernel};
use poot_kernel_ir::{Body, Rvalue, Statement};
use poot_test_util::toolchain::{require_amd_clang, require_tools};

fn amd() -> CodegenTarget {
    CodegenTarget::AmdGcn(poot_target::AmdArch::gfx1151())
}

fn out_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("poot-codegen-test").join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ir(body: &Body, target: CodegenTarget) -> String {
    emit_llvm_ir(body, target).unwrap_or_else(|e| panic!("{target:?}: {e}"))
}

/// `body` with every vector load claiming `align_bytes`.
fn claiming(mut body: Body, align_bytes: u32) -> Body {
    for statement in body.blocks.iter_mut().flat_map(|b| &mut b.statements) {
        if let Statement::Assign(_, Rvalue::VectorLoad { align_bytes: a, .. }) = statement {
            *a = align_bytes;
        }
    }
    body
}

fn count(text: &str, needle: &str) -> usize {
    text.matches(needle).count()
}

/// The element pointers taken from the scalar `i32` resource bound for param 0 (`%h1`), one per scalar read of it.
fn scalar_input_reads(ir: &str) -> usize {
    count(
        ir,
        "VulkanBuffer_a0i32_12_0t(target(\"spirv.VulkanBuffer\", [0 x i32], 12, 0) %h1,",
    )
}

#[test]
fn nvptx_and_amdgcn_load_the_vector_through_the_params_pointer_at_the_proven_alignment() {
    for target in [CodegenTarget::Nvptx, amd()] {
        let wide = ir(&u32_vector_load_kernel(), target);
        assert_eq!(
            count(&wide, "load <4 x i32>, ptr addrspace(1)"),
            1,
            "{target:?}\n{wide}"
        );
        assert!(wide.contains(", align 16\n"), "{target:?}\n{wide}");

        // One param read three ways: a u32x4 (align 16), a u32x2 (align 8) and a scalar, all on `input`.
        let mixed = ir(&u32_vector_load_mixed_kernel(), target);
        assert_eq!(
            count(&mixed, "load <4 x i32>, ptr addrspace(1)"),
            1,
            "{mixed}"
        );
        assert_eq!(
            count(&mixed, "load <2 x i32>, ptr addrspace(1)"),
            1,
            "{mixed}"
        );
        assert!(
            mixed.contains("load <2 x i32>, ptr addrspace(1)"),
            "{mixed}"
        );
        assert_eq!(
            count(&mixed, "load i32, ptr addrspace(1)"),
            1,
            "the scalar read stays scalar\n{mixed}"
        );

        // A load that claims only the lane alignment is still a vector value, stamped with what it proved.
        let narrow = ir(&claiming(u32_vector_load_kernel(), 4), target);
        assert!(
            narrow.contains("load <4 x i32>, ptr addrspace(1)") && narrow.contains(", align 4\n"),
            "{target:?}\n{narrow}"
        );
    }
}

/// Mutation: lower `Rvalue::VectorLoad` on NVPTX with the lane alignment (`align 4`) in `emit_vector_load`; llc then
/// splits the vector into scalar loads and the `ld.global.v4` / `v2` counts go to zero.
#[test]
fn nvptx_issues_one_vector_instruction_per_aligned_vector_load() {
    require_tools(&["llc", "opt"]);
    let dir = out_dir("vector-load-nvptx");
    let ptx = |body: &Body, name: &str| {
        let out = poot_codegen::artifact_path(&dir, name, CodegenTarget::Nvptx);
        compile(body, CodegenTarget::Nvptx, &out).unwrap_or_else(|e| panic!("{name}: {e}"));
        std::fs::read_to_string(&out).unwrap()
    };
    let wide = ptx(&u32_vector_load_kernel(), "u32_vector_load");
    assert_eq!(count(&wide, "ld.global.v4.b32"), 1, "{wide}");
    // In `u32_vector_load_mixed_kernel`, the `v2` (`base + 2`) and scalar (`base + 1`) reads fall inside the
    // `v4` (`base`) read, so `opt -O2` GVN folds them into the single `ld.global.v4.b32`; a standalone 2-lane
    // aligned load (non-overlapping) proves `align 8` emits `ld.global.v2.b32`.
    let mixed = ptx(&u32_vector_load_mixed_kernel(), "u32_vector_load_mixed");
    assert_eq!(count(&mixed, "ld.global.v4.b32"), 1, "{mixed}");
    let mut v2_body = u32_vector_load_kernel();
    for local in &mut v2_body.locals {
        if let poot_kernel_ir::Ty::Vec { lanes, .. } = &mut local.ty {
            *lanes = 2;
        }
    }
    for block in &mut v2_body.blocks {
        block.statements.retain(|stmt| {
            !matches!(
                stmt,
                Statement::Assign(_, Rvalue::VectorExtract { lane, .. }) if *lane >= 2
            )
        });
        for stmt in &mut block.statements {
            if let Statement::Assign(_, Rvalue::VectorLoad { align_bytes, .. }) = stmt {
                *align_bytes = 8;
            }
        }
    }
    // Keep only the first two output stores in the 2-lane variant (the retained statements still write lanes 0..2).
    let mut kept_stores = 0usize;
    v2_body.blocks[1].statements.retain(|stmt| {
        if matches!(stmt, Statement::Assign(p, _) if !p.projection.is_empty()) {
            kept_stores += 1;
            return kept_stores <= 2;
        }
        true
    });
    let narrow = ptx(&v2_body, "u32_vector_load_v2");
    assert_eq!(count(&narrow, "ld.global.v2.b32"), 1, "{narrow}");
    // A weaker proof cannot become a vector instruction: the same body claiming the lane alignment loads scalars.
    let scalar = ptx(
        &claiming(u32_vector_load_kernel(), 4),
        "u32_vector_load_lane",
    );
    assert_eq!(count(&scalar, "ld.global.v4.b32"), 0, "{scalar}");
}

#[test]
fn spirv_binds_a_vector_only_param_as_a_vector_resource_and_reads_any_other_as_scalars() {
    let vector_resource = "[0 x <4 x i32>]";
    let wide = ir(&u32_vector_load_kernel(), CodegenTarget::SpirvVulkan);
    assert!(
        wide.contains(vector_resource) && wide.contains("lshr i32"),
        "a vector-only, whole-vector-aligned param is a vector resource read by group\n{wide}"
    );
    assert_eq!(
        count(&wide, "load <4 x i32>, ptr addrspace(11)"),
        1,
        "{wide}"
    );

    // The same param also read as a u32x2 and a scalar cannot be one vector resource: its lanes are scalar loads.
    let mixed = ir(&u32_vector_load_mixed_kernel(), CodegenTarget::SpirvVulkan);
    assert!(!mixed.contains(vector_resource), "{mixed}");
    assert!(!mixed.contains("[0 x <2 x i32>]"), "{mixed}");
    assert_eq!(
        scalar_input_reads(&mixed),
        4 + 2 + 1,
        "four + two lanes as scalars, plus the scalar read\n{mixed}"
    );

    // A load that proves less than a whole vector cannot divide into a group index either.
    let narrow = ir(
        &claiming(u32_vector_load_kernel(), 4),
        CodegenTarget::SpirvVulkan,
    );
    assert!(!narrow.contains(vector_resource), "{narrow}");
    assert_eq!(scalar_input_reads(&narrow), 4, "{narrow}");
}

#[test]
fn the_vulkan_modules_validate() {
    require_tools(&["llc", "opt", "spirv-val"]);
    let dir = out_dir("vector-load-spirv");
    for (body, name) in [
        (u32_vector_load_kernel(), "u32_vector_load"),
        (u32_vector_load_mixed_kernel(), "u32_vector_load_mixed"),
        (
            claiming(u32_vector_load_kernel(), 4),
            "u32_vector_load_lane",
        ),
    ] {
        let out = poot_codegen::artifact_path(&dir, name, CodegenTarget::SpirvVulkan);
        compile(&body, CodegenTarget::SpirvVulkan, &out).unwrap_or_else(|e| panic!("{name}: {e}"));
        let val = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            val.status.success(),
            "spirv-val failed for {name}:\n{}",
            String::from_utf8_lossy(&val.stderr)
        );
    }
}

#[test]
fn the_amdgcn_modules_compile() {
    require_amd_clang();
    let dir = out_dir("vector-load-amdgcn");
    let target = amd();
    for (body, name) in [
        (u32_vector_load_kernel(), "u32_vector_load"),
        (u32_vector_load_mixed_kernel(), "u32_vector_load_mixed"),
    ] {
        let out = poot_codegen::artifact_path(&dir, name, target);
        compile(&body, target, &out).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(std::fs::metadata(&out).unwrap().len() > 0);
    }
}

#[test]
fn the_aie_core_refuses_a_vector_load_by_name() {
    let error = emit_llvm_ir(&u32_vector_load_kernel(), CodegenTarget::AieCore).unwrap_err();
    let cause = std::error::Error::source(&error).expect("the refusal names its cause");
    assert!(cause.to_string().contains("Ty::Vec"), "{cause}");
}

/// A minimal verified `Statement::VectorStore` body: splats `input[i]` into a `<4 x f32>` vector and
/// writes vector group `i` of `output`.
fn f32_vector_store_kernel() -> Body {
    use poot_kernel_ir::{
        BasicBlock, BlockId, IndexAxis, Local, LocalDecl, Operand, Place, ProjectionElem,
        Terminator, Ty,
    };
    let slice = |mutable: bool| Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let vec4 = Ty::Vec {
        elem: Box::new(Ty::F32),
        lanes: 4,
    };
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice(false),
            mutable: false,
        }, // 1: input
        LocalDecl {
            ty: slice(true),
            mutable: true,
        }, // 2: output
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        }, // 3: idx
        LocalDecl {
            ty: Ty::F32,
            mutable: false,
        }, // 4: scalar
        LocalDecl {
            ty: vec4,
            mutable: false,
        }, // 5: vec
    ];
    let elem = |p: u32, idx: u32| Place {
        local: Local { index: p },
        projection: vec![
            ProjectionElem::Deref,
            ProjectionElem::Index(Local { index: idx }),
        ],
    };
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(Local { index: 3 }),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(Local { index: 4 }),
                Rvalue::Use(Operand::Copy(elem(1, 3))),
            ),
            Statement::Assign(
                Place::local(Local { index: 5 }),
                Rvalue::VectorSplat(Operand::Copy(Place::local(Local { index: 4 }))),
            ),
            Statement::VectorStore {
                place: elem(2, 3),
                value: Operand::Copy(Place::local(Local { index: 5 })),
            },
        ],
        terminator: Terminator::Return,
    };
    Body::new("f32_vector_store", 2, locals, vec![bb0, bb1])
}

/// POOT-1749 (P2-05): `vector_element_ptr` matches `CodegenTarget` exhaustively and emits an
/// `addrspace(1)` GEP for `AmdGcn` instead of falling through to `spirv_vector_group_ptr`.
///
/// Mutation: branch only on `CodegenTarget::Nvptx` in `vector_element_ptr` and fall through to
/// `spirv_vector_group_ptr`; `AmdGcn` emits `@llvm.spv.resource.getpointer` and this row goes red.
#[test]
fn amdgcn_vector_store_emits_addrspace_1_gep_and_compiles() {
    require_amd_clang();
    require_tools(&["llc", "opt", "spirv-val"]);
    let body = f32_vector_store_kernel();

    let amd_ir = ir(&body, amd());
    assert!(
        amd_ir.contains("getelementptr inbounds <4 x float>, ptr addrspace(1) %p2, i64"),
        "AMDGCN VectorStore must emit an addrspace(1) GEP\n{amd_ir}"
    );
    assert!(
        amd_ir.contains("store <4 x float>") && amd_ir.contains("ptr addrspace(1)"),
        "{amd_ir}"
    );
    assert!(
        !amd_ir.contains("@llvm.spv.resource.getpointer"),
        "AMDGCN must never emit SPIR-V intrinsics\n{amd_ir}"
    );

    let dir = out_dir("vector-store-amdgcn");
    let hsaco = poot_codegen::artifact_path(&dir, "f32_vector_store", amd());
    compile(&body, amd(), &hsaco).expect("AMDGCN VectorStore compiles to HSACO");
    assert!(std::fs::metadata(&hsaco).unwrap().len() > 0);

    let nvptx_ir = ir(&body, CodegenTarget::Nvptx);
    assert!(
        nvptx_ir.contains("getelementptr inbounds <4 x float>, ptr addrspace(1) %p2, i64"),
        "{nvptx_ir}"
    );

    let spv = poot_codegen::artifact_path(&dir, "f32_vector_store", CodegenTarget::SpirvVulkan);
    compile(&body, CodegenTarget::SpirvVulkan, &spv).expect("SPIR-V VectorStore compiles");
    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv)
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&val.stderr)
    );
}

/// POOT-1749 (P2-19): LDS (`addrspace(3)`) globals initialized with `undef` compile cleanly on
/// AMDGCN (`amd-clang`), NVPTX (`llc`), and SPIR-V (`llc` + `spirv-val` + `spirv-dis` with no
/// Workgroup initializer operand).
#[test]
fn lds_undef_lowers_cleanly_on_amdgcn_nvptx_and_spirv() {
    require_amd_clang();
    require_tools(&["llc", "opt", "spirv-val", "spirv-dis"]);
    let body = poot_kernel_ir::test_support::wg_sum("lds_undef_probe", 64);
    let dir = out_dir("lds-undef");

    let amd_out = poot_codegen::artifact_path(&dir, "lds_undef_probe", amd());
    compile(&body, amd(), &amd_out).expect("AMDGCN LDS undef compiles");
    assert!(std::fs::metadata(&amd_out).unwrap().len() > 0);

    let ptx_out = poot_codegen::artifact_path(&dir, "lds_undef_probe", CodegenTarget::Nvptx);
    compile(&body, CodegenTarget::Nvptx, &ptx_out).expect("NVPTX LDS undef compiles");
    let ptx = std::fs::read_to_string(&ptx_out).unwrap();
    assert!(ptx.contains(".shared"), "{ptx}");

    let spv_out = poot_codegen::artifact_path(&dir, "lds_undef_probe", CodegenTarget::SpirvVulkan);
    compile(&body, CodegenTarget::SpirvVulkan, &spv_out).expect("SPIR-V LDS undef compiles");
    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv_out)
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&val.stderr)
    );
    let dis = Command::new("spirv-dis").arg(&spv_out).output().unwrap();
    assert!(dis.status.success());
    let text = String::from_utf8_lossy(&dis.stdout);
    let wg_vars: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("OpVariable") && line.contains("Workgroup"))
        .collect();
    assert_eq!(wg_vars.len(), 1, "expected one Workgroup variable\n{text}");
    assert!(
        wg_vars[0].trim_end().ends_with("Workgroup"),
        "Workgroup OpVariable must carry no initializer operand: {}",
        wg_vars[0]
    );
}
