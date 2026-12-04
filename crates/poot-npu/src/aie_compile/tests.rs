//! The core identity's ABI fields (POOT-1663) and the stack check on core objects (POOT-1665). Model-free:
//! identities are pure over their inputs, and the compiles run a scripted toolchain.

use poot_codegen::{CodegenTarget, KernelCache};
use poot_kernel_ir::{BasicBlock, Body, LocalDecl, Terminator, Ty};
use poot_npu_artifacts::{AieBinding, AieShapeAbi};
use poot_target::{AieTargetId, ArgAccess, BufferStorage};

use super::{
    AieCompileError, AieIdentity, AieToolIdentity, AieTools, CORE_ABI, CoreAbi, compile_aie,
    emit_core, tool_file,
};
use crate::test_support::{scripted_toolchain_with_stack, single_tile_recipe};

/// POOT-1700: a configured tool is a path with a directory. A bare name is no tool even where it names a file of
/// the working directory (this package's `Cargo.toml` here), because `Command` would run whatever `PATH` holds
/// under that name while the pin check hashed the file.
///
/// Mutation (observed red): drop the directory test of `tool_file`.
#[test]
fn a_bare_tool_name_names_no_file() {
    assert!(std::path::Path::new("Cargo.toml").is_file());
    assert_eq!(tool_file("Cargo.toml"), None);
    assert_eq!(tool_file("./Cargo.toml"), Some("./Cargo.toml".into()));
    assert_eq!(tool_file("./no-such-tool"), None);
}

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
    let current = AieIdentity::new(&programs, &recipe, &tools()).unwrap();
    let first = AieIdentity::under(
        CoreAbi {
            revision: 1,
            ..CORE_ABI
        },
        &emit_core,
        &programs,
        &recipe,
        &tools(),
    )
    .unwrap();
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

/// A core object is named by the IR it is compiled from, not only by the body (POOT-1692): the emitter is code
/// of this crate's dependencies (`poot-kernel-ir`, `poot-tensor`, `poot-target`), a change to it changes the
/// object and not the body, and the codegen source hash cannot see it. Two builds whose emitters differ present
/// the same body, tools and recipe; the identity must differ, and a refusal to emit is not an identity.
///
/// Mutation: leave the `ir` field out of the core text; the two emitters share one cache key.
#[test]
fn the_core_identity_names_the_ir_the_emitter_produced() {
    let abi = AieShapeAbi::new(vec![
        AieBinding::new(0, BufferStorage::f32(), ArgAccess::Write, &[4], 4).unwrap(),
    ])
    .unwrap();
    let recipe = single_tile_recipe(AieTargetId::Xdna2, &abi);
    let body = body();
    let programs = [(&body).into()];
    let under = |emit: &dyn Fn(&Body) -> Result<String, poot_codegen::EmitError>| {
        AieIdentity::under(CORE_ABI, emit, &programs, &recipe, &tools())
    };

    let current = under(&emit_core).unwrap();
    let again = under(&emit_core).unwrap();
    let other =
        under(&|body| Ok(format!("{}\n; another build's emitter", emit_core(body)?))).unwrap();

    assert_eq!(current, again, "the same emitter, the same identity");
    assert_ne!(
        current.cache_key(),
        other.cache_key(),
        "two emitters of one body name one cache entry"
    );
    assert_ne!(current.core_digest(), other.core_digest());
    assert!(current.core.contains("\nir["), "{}", current.core);
    let refused = poot_codegen::EmitError::UnremovedTrap;
    assert!(
        matches!(
            under(&|_| Err(poot_codegen::EmitError::UnremovedTrap)),
            Err(error) if error.to_string() == refused.to_string()
        ),
        "a body that does not emit has no identity"
    );
}

/// POOT-1665: a core object whose frames, with the deepest runtime routine it calls, are over what a core
/// leaves its kernel (1024 bytes of stack less 128 for the core's `main`) is refused before it is linked, as
/// is one that calls a routine whose stack nobody measured. At the budget it links. Model-free: the scripted
/// Peano writes an ELF object with the frame and calls each case names.
///
/// Mutation: drop the `check_core_stack` call in `core_object`: every refused case links.
#[test]
fn a_core_object_past_its_stack_is_refused_before_linking() {
    let abi = AieShapeAbi::new(vec![
        AieBinding::new(0, BufferStorage::f32(), ArgAccess::Write, &[4], 4).unwrap(),
    ])
    .unwrap();
    let recipe = single_tile_recipe(AieTargetId::Xdna2, &abi);
    let body = body();
    let compile = |name: &str, frame: u64, calls: &[&str]| {
        let dir = poot_test_util::unique_temp_path(format!("aie-stack-{name}"));
        std::fs::create_dir_all(&*dir).unwrap();
        let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
        let compiled = compile_aie(
            &[(&body).into()],
            &recipe,
            &scripted_toolchain_with_stack(&dir, true, frame, calls),
            &cache,
            std::num::NonZeroU64::new(1 << 20).unwrap(),
        );
        let linked = std::fs::read_dir(dir.join("cache"))
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .any(|e| e.file_name().to_string_lossy().ends_with(".aie"))
            })
            .unwrap_or(false);
        (compiled.map(|_| ()), linked)
    };
    let symbol = |error: &AieCompileError| match error {
        AieCompileError::CoreStack {
            frames, runtime, ..
        } => (*frames, *runtime),
        other => panic!("expected a stack refusal, got {other:?}"),
    };
    for (name, frame, calls) in [
        ("at", 896, &[][..]),
        ("at-with-a-call", 832, &["__mulsf3", "__gtsf2"][..]),
    ] {
        let (compiled, linked) = compile(name, frame, calls);
        assert!(compiled.is_ok() && linked, "{name}: {compiled:?}");
    }
    for (name, frame, calls, needs) in [
        ("past", 897, &[][..], (897, 0)),
        (
            "past-with-a-call",
            833,
            &["__mulsf3", "__gtsf2"][..],
            (833, 64),
        ),
        ("a-frame-past-a-byte-of-uleb128", 2176, &[][..], (2176, 0)),
    ] {
        let (compiled, linked) = compile(name, frame, calls);
        let error = compiled.expect_err(name);
        assert_eq!(symbol(&error), needs, "{name}");
        assert!(!linked, "{name}: a refused core was linked");
    }
    let (compiled, linked) = compile("an-unmeasured-routine", 64, &["memcpy"]);
    assert!(
        matches!(&compiled, Err(AieCompileError::CoreRoutine { routine, .. }) if routine == "memcpy"),
        "{compiled:?}"
    );
    assert!(!linked);
}
