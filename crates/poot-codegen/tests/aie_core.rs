//! The AIE core's ABI as the emitter writes it (POOT-1663): the rounding prologue every core runs first, and
//! BF16 as a type the core loads, converts to and stores. Model-free: IR text only, no Peano.

use poot_codegen::{AIE_CORE_PROLOGUE, CodegenTarget, emit_llvm_ir};
use poot_kernel_ir::{
    BasicBlock, Body, Local, LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement,
    Terminator, Ty,
};

/// `out[0] = input[0] as to`, the AIE core's sequential form (no thread index).
fn convert_first(input: Ty, to: Ty) -> Body {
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
    let copy = |place| Operand::Copy(place);
    Body {
        name: "convert_first".into(),
        param_count: 2,
        locals: [
            Ty::Unit,
            slice(false, input.clone()),
            slice(true, to.clone()),
            Ty::Usize,
            input,
            to.clone(),
        ]
        .map(|ty| LocalDecl { ty, mutable: true })
        .into(),
        blocks: vec![BasicBlock {
            statements: vec![
                Statement::Assign(
                    local(3),
                    Rvalue::Use(Operand::Const(poot_kernel_ir::Constant::Usize(0))),
                ),
                Statement::Assign(local(4), Rvalue::Use(copy(element(1)))),
                Statement::Assign(
                    local(5),
                    Rvalue::Cast {
                        to,
                        operand: copy(local(4)),
                    },
                ),
                Statement::Assign(element(2), Rvalue::Use(copy(local(5)))),
            ],
            terminator: Terminator::Return,
        }],
        workgroup_size: [1, 1, 1],
        workgroup_locals: Vec::new(),
        constant_tables: Vec::new(),
        index_width: Default::default(),
        unrolling: Default::default(),
    }
}

/// POOT-1663: every AIE core sets `conv_even` as its first instruction, whether or not it converts: the
/// core's rounding mode is what the previous body left, so a body that relied on it would compute from what
/// ran before it. No other target runs the line.
///
/// Mutation: drop the prologue line in `emit_entry`; the first instruction is the body's own. Mutation: emit
/// it only for a body with a BF16 type; the F32 row fails.
#[test]
fn every_aie_core_sets_its_rounding_mode_before_anything_else() {
    assert_eq!(
        AIE_CORE_PROLOGUE,
        "call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)"
    );
    for (input, to) in [(Ty::F32, Ty::BF16), (Ty::I32, Ty::F32), (Ty::F32, Ty::F32)] {
        let ir = emit_llvm_ir(&convert_first(input, to.clone()), CodegenTarget::AieCore).unwrap();
        let (_, entry) = ir.split_once("entry:\n").expect("an entry block");
        assert_eq!(
            entry.lines().next().map(str::trim),
            Some(AIE_CORE_PROLOGUE),
            "{to:?}:\n{ir}"
        );
        assert!(
            ir.contains("declare void @llvm.aie2p.set.ctrl.reg(i32, i32)"),
            "{ir}"
        );
    }
    for target in [CodegenTarget::Nvptx, CodegenTarget::SpirvVulkan] {
        let ir = emit_llvm_ir(&convert_first(Ty::I32, Ty::F32), target).unwrap();
        assert!(!ir.contains("llvm.aie2p"), "{target:?}:\n{ir}");
    }
}

/// POOT-1663: a `Cast F32 -> BF16` on the AIE core is LLVM's `fptrunc` to `bfloat` (round to nearest even
/// under the prologue's mode, as `poot-npu`'s device row measures), stored as two bytes.
///
/// Mutation: make `scalar_llty` refuse BF16 on `AieCore`; the emit is `Unsupported`.
#[test]
fn an_aie_core_narrows_to_bf16_with_fptrunc() {
    let ir = emit_llvm_ir(&convert_first(Ty::F32, Ty::BF16), CodegenTarget::AieCore).unwrap();
    assert_eq!(ir.matches(" = fptrunc float ").count(), 1, "{ir}");
    assert!(ir.contains(" to bfloat\n"), "{ir}");
    assert!(ir.contains("store bfloat "), "{ir}");
}
