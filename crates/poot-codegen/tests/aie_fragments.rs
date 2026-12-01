//! The matrix fragments of the AIE core as the emitter writes them (POOT-1664): which targets lower the
//! AIE2p's 4x8x8 tile, what the AIE core refuses, and what its matrix unit reports. Model-free: IR text and
//! typed refusals, no Peano. The lowering runs on XDNA2 in `poot-npu`'s `aie_fragments` rows.

use poot_codegen::{
    AieCoreGap, CodegenError, CodegenTarget, EmitError, EmitRefusal, Toolchain, artifact_path,
    compile_with, emit_llvm_ir,
};
use poot_kernel_ir::test_support::wmma_tile_of;
use poot_kernel_ir::{
    AtomicOp, BasicBlock, BinOp, Body, Constant, FragmentMajor, FragmentRole, Local, LocalDecl,
    MathOp, Operand, Place, ProjectionElem, Rvalue, Statement, Terminator, Ty, UnOp,
    VerifyErrorKind, WmmaDtype, WmmaShape, WorkgroupLocalDecl,
};
use poot_target::{
    AieTargetId, AmdArch, FragmentConfig, FragmentDtype, FragmentLayout, FragmentShape,
    OperandNarrowing, Queried,
};

fn gpu_targets() -> [CodegenTarget; 3] {
    [
        CodegenTarget::SpirvVulkan,
        CodegenTarget::Nvptx,
        CodegenTarget::AmdGcn(AmdArch::gfx1151()),
    ]
}

fn aie_tile() -> Body {
    wmma_tile_of("aie_tile", WmmaDtype::Bf16, WmmaShape::M4N8K8)
}

fn refusal(body: &Body, target: CodegenTarget) -> EmitRefusal {
    match emit_llvm_ir(body, target) {
        Err(EmitError::Unsupported(refusal)) => refusal,
        other => panic!("{target:?}: expected an unsupported-construct refusal, got {other:?}"),
    }
}

/// POOT-1664 SC-003: every GPU target refuses the AIE2p's `M4N8K8` tile by shape, before any tool runs: the
/// refusal is what `compile_with` returns with no toolchain at all. The tile is lowered in both operand
/// dtypes; SPIR-V is asked in f16, since a bf16 tile's buffers are refused before its fragments.
///
/// Mutation: remove the shape check in `wmma_check_target`; the GPU targets emit their 16x16x16 intrinsics
/// over the 4x8x8 tile.
#[test]
fn every_gpu_target_refuses_the_aie_tile_by_shape_before_any_tool_runs() {
    let dir = std::env::temp_dir().join(format!("poot-aie-tile-gpu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let no_tools = Toolchain::from_env_with(|_| None);
    for target in gpu_targets() {
        for dtype in [WmmaDtype::F16, WmmaDtype::Bf16] {
            if target == CodegenTarget::SpirvVulkan && dtype == WmmaDtype::Bf16 {
                continue;
            }
            let body = wmma_tile_of("aie_tile_on_a_gpu", dtype, WmmaShape::M4N8K8);
            // A GPU body is a workgroup of lanes; the shape is refused whatever the verifier says of it.
            body.verify()
                .unwrap_or_else(|e| panic!("the tile is well formed: {e}"));
            let want = EmitRefusal::WmmaShape {
                shape: WmmaShape::M4N8K8,
                target,
            };
            assert_eq!(refusal(&body, target), want, "{dtype:?}");
            let out = artifact_path(&dir, "aie_tile", target);
            match compile_with(&body, target, &out, &no_tools) {
                Err(CodegenError::Emit(EmitError::Unsupported(got))) => assert_eq!(got, want),
                other => panic!("{target:?} {dtype:?}: no tool may be asked, got {other:?}"),
            }
            assert!(!out.exists(), "{target:?}: nothing is published");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// POOT-1665: a fragment load of the accumulator, which continues a running sum held in memory, lowers on the
/// AIE core to 32 f32 element loads; every GPU target refuses it by name, over its own tile.
///
/// Mutation: lower the GPU targets' accumulator load through their operand load (drop the
/// `FragmentRole::Accumulator` arm in `emit_wmma_load`); they emit an operand fragment from the f32 tile.
#[test]
fn an_accumulator_load_lowers_on_the_aie_core_and_is_refused_by_name_on_every_gpu() {
    let load_accumulator = |dtype, shape: WmmaShape| {
        let mut body = wmma_tile_of("carried", dtype, shape);
        // [idx0 = 0, zero, load a, load b, mma, store]: load the accumulator from the output tile instead.
        body.blocks[0].statements[1] = Statement::WmmaLoad {
            role: FragmentRole::Accumulator,
            dtype,
            shape,
            tile: Place {
                local: Local { index: 3 },
                projection: vec![
                    ProjectionElem::Deref,
                    ProjectionElem::Index(Local { index: 4 }),
                ],
            },
            stride: u32::from(shape.n),
            dst: Local { index: 7 },
        };
        body
    };
    let aie = emit_llvm_ir(
        &load_accumulator(WmmaDtype::Bf16, WmmaShape::M4N8K8),
        CodegenTarget::AieCore,
    )
    .unwrap();
    assert_eq!(aie.matches("load float, ptr").count(), 32, "{aie}");
    for target in gpu_targets() {
        let body = load_accumulator(WmmaDtype::F16, WmmaShape::M16N16K16);
        assert_eq!(
            refusal(&body, target),
            EmitRefusal::AccumulatorLoad { target },
            "{target:?}"
        );
    }
}

/// POOT-1664: the AIE core lowers its one tile as eight `vmac.f` multiply-accumulates over 32 lanes, one per
/// `k`, and never a GPU intrinsic; `poot-npu`'s device rows run what this emits.
///
/// Mutation: emit one multiply-accumulate fewer in `emit_wmma_mma_aie` (loop over `reduced - 1`).
#[test]
fn the_aie_core_lowers_its_tile_to_one_mac_per_k() {
    let ir = emit_llvm_ir(&aie_tile(), CodegenTarget::AieCore).unwrap();
    assert_eq!(
        ir.matches("call <32 x float> @llvm.aie2p.I512.I512.ACC1024.bf.mac.conf(")
            .count(),
        8,
        "{ir}"
    );
    for foreign in ["nvvm.wmma", "amdgcn.wmma", "CooperativeMatrix"] {
        assert!(!ir.contains(foreign), "{foreign}:\n{ir}");
    }
    // 32 elements of A, 64 of B, and 32 of the accumulator out.
    assert_eq!(ir.matches(" = load bfloat, ptr ").count(), 96, "{ir}");
    assert_eq!(ir.matches("store float ").count(), 32, "{ir}");
}

/// A fragment statement over an f32 tile in LDS: the AIE core has no workgroup memory.
fn lds_store(mut body: Body) -> Body {
    body.workgroup_locals = vec![WorkgroupLocalDecl {
        elem_ty: Ty::F32,
        len: 32,
    }];
    body.blocks[0].statements.push(Statement::WmmaStoreLds {
        dtype: WmmaDtype::Bf16,
        shape: WmmaShape::M4N8K8,
        array: 0,
        base: Operand::Const(Constant::Usize(0)),
        major: FragmentMajor::Row,
        stride: 8,
        src: Local { index: 7 },
    });
    body
}

/// A fragment load from an LDS tile of operands, the other LDS form.
fn lds_load(mut body: Body) -> Body {
    body.workgroup_locals = vec![WorkgroupLocalDecl {
        elem_ty: Ty::BF16,
        len: 32,
    }];
    body.blocks[0].statements.push(Statement::WmmaLoadLds {
        role: FragmentRole::Matrix(poot_kernel_ir::WmmaMat::A),
        dtype: WmmaDtype::Bf16,
        shape: WmmaShape::M4N8K8,
        array: 0,
        base: Operand::Const(Constant::Usize(0)),
        major: FragmentMajor::Row,
        stride: 8,
        dst: Local { index: 5 },
    });
    body
}

/// Every other fragment on the AIE core is a typed refusal: the GPUs' tile by shape, an f16 operand, and the
/// forms that stage a tile in workgroup memory.
///
/// Mutation: lower `(AieCore, F16)` as `(AieCore, Bf16)` in `wmma_check_target`.
#[test]
fn the_aie_core_refuses_every_other_fragment() {
    let gpu_tile = wmma_tile_of("gpu_tile", WmmaDtype::Bf16, WmmaShape::M16N16K16);
    assert_eq!(
        refusal(&gpu_tile, CodegenTarget::AieCore),
        EmitRefusal::WmmaShape {
            shape: WmmaShape::M16N16K16,
            target: CodegenTarget::AieCore,
        }
    );
    let f16 = wmma_tile_of("f16_tile", WmmaDtype::F16, WmmaShape::M4N8K8);
    assert_eq!(
        refusal(&f16, CodegenTarget::AieCore),
        EmitRefusal::AieCore(AieCoreGap::F16Fragments)
    );
    for body in [lds_store(aie_tile()), lds_load(aie_tile())] {
        assert_eq!(
            refusal(&body, CodegenTarget::AieCore),
            EmitRefusal::AieCore(AieCoreGap::WorkgroupMemory)
        );
    }
}

/// What a row computes from one bf16 value.
type Computation = fn(Operand) -> Rvalue;

/// One thread that loads `input[0]`, a bf16 value, and assigns `compute` of it to a local of type `out`,
/// which it stores to `output[0]`; a `Bool`, which is no buffer element, stays in its local.
fn bf16_element(compute: Computation, out: Ty) -> Body {
    let stored = if out == Ty::Bool {
        Ty::BF16
    } else {
        out.clone()
    };
    let slice = |mutable, element: Ty| Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(element))),
    };
    let local = |index| Place::local(Local { index });
    let element = |param| Place {
        local: Local { index: param },
        projection: vec![
            ProjectionElem::Deref,
            ProjectionElem::Index(Local { index: 3 }),
        ],
    };
    let mut statements = vec![
        Statement::Assign(local(3), Rvalue::Use(Operand::Const(Constant::Usize(0)))),
        Statement::Assign(local(4), Rvalue::Use(Operand::Copy(element(1)))),
        Statement::Assign(local(5), compute(Operand::Copy(local(4)))),
    ];
    if out != Ty::Bool {
        statements.push(Statement::Assign(
            element(2),
            Rvalue::Use(Operand::Copy(local(5))),
        ));
    }
    Body {
        name: "bf16_element".into(),
        param_count: 2,
        locals: [
            Ty::Unit,
            slice(false, Ty::BF16),
            slice(true, stored),
            Ty::Usize,
            Ty::BF16,
            out,
        ]
        .map(|ty| LocalDecl { ty, mutable: true })
        .into(),
        blocks: vec![BasicBlock {
            statements,
            terminator: Terminator::Return,
        }],
        workgroup_size: [1, 1, 1],
        workgroup_locals: Vec::new(),
        constant_tables: Vec::new(),
        index_width: Default::default(),
        unrolling: Default::default(),
    }
}

/// POOT-1664 (from the POOT-1663 review): no numerical contract covers scalar bf16 on the AIE core, so every
/// operator over a bf16 value there is refused by name, while converting, copying and selecting one lower.
/// The refusal is the AIE core's alone.
///
/// Mutation: drop the `refuse_aie_bf16_operator` call in `emit_rvalue`; every operator lowers.
#[test]
fn the_aie_core_refuses_every_operator_on_bf16_by_name() {
    let add: Computation = |v| Rvalue::BinaryOp(BinOp::Add, v.clone(), v);
    let operators: [(&str, Computation, Ty); 4] = [
        ("add", add, Ty::BF16),
        (
            "compare",
            |v| Rvalue::BinaryOp(BinOp::Lt, v.clone(), v),
            Ty::Bool,
        ),
        ("negate", |v| Rvalue::UnaryOp(UnOp::Neg, v), Ty::BF16),
        ("abs", |v| Rvalue::MathUnary(MathOp::Abs, v), Ty::BF16),
    ];
    for (name, compute, out) in operators {
        assert_eq!(
            refusal(&bf16_element(compute, out), CodegenTarget::AieCore),
            EmitRefusal::AieCore(AieCoreGap::Bf16Operator),
            "{name}"
        );
    }
    let computes_nothing: [(&str, Computation, Ty); 2] = [
        (
            "widen",
            |operand| Rvalue::Cast {
                to: Ty::F32,
                operand,
            },
            Ty::F32,
        ),
        ("copy", Rvalue::Use, Ty::BF16),
    ];
    for (name, compute, out) in computes_nothing {
        emit_llvm_ir(&bf16_element(compute, out), CodegenTarget::AieCore)
            .unwrap_or_else(|e| panic!("{name} computes nothing in bf16: {e}"));
    }
    emit_llvm_ir(&bf16_element(add, Ty::BF16), CodegenTarget::Nvptx)
        .expect("the refusal is the AIE core's");
}

/// An atomic over a bf16 element computes in bf16 too.
#[test]
fn the_aie_core_refuses_an_atomic_on_bf16_by_name() {
    let mut body = bf16_element(Rvalue::Use, Ty::BF16);
    let element = Place {
        local: Local { index: 2 },
        projection: vec![
            ProjectionElem::Deref,
            ProjectionElem::Index(Local { index: 3 }),
        ],
    };
    body.blocks[0].statements[2] = Statement::Assign(
        Place::local(Local { index: 5 }),
        Rvalue::GlobalAtomic {
            place: element,
            value: Operand::Copy(Place::local(Local { index: 4 })),
            op: AtomicOp::Add,
        },
    );
    assert_eq!(
        refusal(&body, CodegenTarget::AieCore),
        EmitRefusal::AieCore(AieCoreGap::Bf16Operator)
    );
}

/// POOT-1664 SC-004: the XDNA2 core's matrix unit is one bf16 4x8x8 config whose layout is `Opaque`, the
/// fragment its codegen lowers, and the verifier refuses an element access on that fragment with a typed
/// error.
///
/// Mutation: report `FragmentLayout::Declared` in `MatrixUnits::aie`; the config is not the one pinned here.
#[test]
fn the_aie_matrix_unit_is_one_opaque_bf16_tile_whose_elements_the_verifier_refuses_to_address() {
    let units = AieTargetId::Xdna2.matrix_units();
    let configs: Vec<&FragmentConfig> = units.iter().collect();
    assert_eq!(
        configs,
        [&FragmentConfig {
            dtype: FragmentDtype::Bf16,
            shape: FragmentShape::M4N8K8,
            layout: FragmentLayout::Opaque,
            subgroup: 1,
            waves: 1,
            contract: OperandNarrowing::of(FragmentDtype::Bf16),
            fma_rate: Queried::Unknown,
        }]
    );
    let FragmentShape { m, n, k } = configs[0].shape;
    let side = |extent: u32| u16::try_from(extent).unwrap();
    let shape = WmmaShape {
        m: side(m),
        n: side(n),
        k: side(k),
    };
    let mut body = wmma_tile_of("unit", WmmaDtype::Bf16, shape);
    emit_llvm_ir(&body, CodegenTarget::AieCore).expect("the core lowers the fragment it reports");
    body.locals.push(LocalDecl {
        ty: Ty::F32,
        mutable: true,
    });
    body.blocks[0].statements.push(Statement::WmmaElemRead {
        src: Local { index: 7 },
        idx: 0,
        dst: Local { index: 8 },
    });
    let refused = match emit_llvm_ir(&body, CodegenTarget::AieCore) {
        Err(EmitError::InvalidBody(error)) => error.kind,
        other => panic!("the verifier refuses the element access, got {other:?}"),
    };
    assert_eq!(refused, VerifyErrorKind::OpaqueFragmentElement { shape });
}
