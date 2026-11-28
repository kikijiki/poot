//! The core identity's ABI fields (POOT-1663). Model-free: identities are pure over their inputs, so no
//! tool runs.

use poot_kernel_ir::{BasicBlock, Body, LocalDecl, Terminator, Ty};
use poot_npu_artifacts::{AieBinding, AieShapeAbi};
use poot_target::{AieTargetId, ArgAccess, BufferStorage};

use super::{AieIdentity, AieToolIdentity, AieTools, CORE_ABI, CoreAbi};
use crate::test_support::single_tile_recipe;

/// A one-block body over one written F32 buffer: the identity fingerprints a body and does not read it.
fn body() -> Body {
    let out = Ty::Ref {
        mutable: true,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    Body {
        name: "poot_aie_kernel".into(),
        param_count: 1,
        locals: [Ty::Unit, out]
            .map(|ty| LocalDecl { ty, mutable: true })
            .into(),
        blocks: vec![BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return,
        }],
        workgroup_size: [1, 1, 1],
        workgroup_locals: Vec::new(),
        constant_tables: Vec::new(),
        index_width: Default::default(),
        unrolling: Default::default(),
    }
}

fn tools() -> AieTools {
    let tool = |version: &str| AieToolIdentity {
        path: String::new(),
        version: version.into(),
        content: 1,
    };
    AieTools {
        peano: tool("peano"),
        iron: tool("iron"),
    }
}

/// SC-003: the core identity names core ABI revision 2, the numerical contract of that revision and the
/// rounding prologue every core runs, so two otherwise equal bodies compiled under revisions 1 and 2 name
/// different cache entries.
///
/// Mutation: set `CORE_ABI_REVISION` to 1. The identity no longer names revision 2 and the two cache keys are
/// one. Mutation: drop the `prologue` field from the core text; the prologue assertion fails.
#[test]
fn the_core_identity_names_the_abi_revision_and_the_rounding_prologue() {
    let abi = AieShapeAbi::new(vec![
        AieBinding::new(0, BufferStorage::f32(), ArgAccess::Write, &[4], 4).unwrap(),
    ])
    .unwrap();
    let recipe = single_tile_recipe(AieTargetId::Xdna2, &abi);
    let body = body();
    let programs = [(&body).into()];
    let current = AieIdentity::new(&programs, &recipe, &tools());
    let first = AieIdentity::under(
        CoreAbi {
            revision: 1,
            ..CORE_ABI
        },
        &programs,
        &recipe,
        &tools(),
    );
    assert_ne!(
        current.cache_key(),
        first.cache_key(),
        "revisions 1 and 2 of one body name one cache entry"
    );
    assert_ne!(current.core_digest(), first.core_digest());
    for field in [
        "core-abi[1]=2\n",
        "numerics[19]=f32-scalar-aie2p-v2\n",
        "prologue[49]=call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)\n",
    ] {
        assert!(
            current.core.contains(field),
            "the core identity lacks {field:?}:\n{}",
            current.core
        );
    }
}
