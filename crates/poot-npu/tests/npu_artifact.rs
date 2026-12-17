//! POOT-664: the AIE artifact, shape ABI, cache identity and toolchain boundary, model-free.
//!
//! The Peano and IRON tools here are small shell scripts run through the real orchestration (resolution,
//! scratch, process, validation, publication). They prove the compiler's protocol handling and typed
//! failures. They are not machine code and not hardware. The one test that claims a Peano/IRON positive
//! compile, `a_real_peano_and_iron_toolchain_links_a_loadable_artifact`, is `#[ignore]`d and runs the pinned
//! Peano `llc` and the real `aie-link/poot-aie-link.py` driver under `nix develop .#npu` (POOT-1118); it is
//! compile-only, no hardware executes. So is `a_real_driver_refuses_an_llc_that_is_not_its_peanos`; both run in
//! `just test-npu-toolchain`. The "fake loader" is a host-side stand-in for the XDNA runtime's pre-XRT checks.

use std::num::NonZeroU64;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use poot_codegen::{CodegenTarget, KernelCache, Toolchain};
use poot_codegen::{KernelCode, check_element_schema};
use poot_npu::AieLinkRecipe;
use poot_npu::aie_kernel_handle;
use poot_npu::test_support::{aie_pin, scripted_iron_version, single_tile_recipe};
use poot_npu::{
    AieCompileError, AieIdentity, AiePinnedTool, AieStage, AieTileProgram, AieToolIdentity,
    AieTools, compile_aie, decode_bundle, encode_bundle,
};
use poot_npu_artifacts::AieAbiMismatch;
use poot_npu_artifacts::{
    AieArtifactError, AieBindError, AieBinding, AieBound, AieLinkedArtifact, AieShapeAbi,
    check_aie_bindings,
};
use poot_target::ArgAccess;
use poot_target::{AieElement, AieTargetId, BufferStorage, ElementKind, LogicalDType, TargetId};

const LIMIT: NonZeroU64 = NonZeroU64::new(1 << 20).unwrap();

fn limits() -> poot_kernelgen::BodyLimits {
    poot_kernelgen::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(4096).unwrap(),
        max_locals: std::num::NonZeroUsize::new(256).unwrap(),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("poot-npu-artifact-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn script(dir: &Path, name: &str, body: &str) -> String {
    // One file per distinct tool: a test that builds several tools must not overwrite an earlier one.
    static NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("{name}-{nonce}"));
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.to_string_lossy().into_owned()
}

/// A Peano stand-in: lists `aie2p` in `--version`, and "compiles" by writing an ELF object of a small frame
/// and the emitted IR (which names the kernel's symbol) to the `-o` path.
fn peano(dir: &Path, targets: &str) -> String {
    let object = dir.join("core.elf");
    std::fs::write(&object, poot_npu::test_support::stack_object(64, &[])).unwrap();
    script(
        dir,
        "peano-llc",
        &format!(
            r#"case "$1" in --version) echo "fake-peano 1 ({targets})"; exit 0;; esac
for arg; do case "$prev" in -o) out="$arg";; esac; case "$arg" in *.ll) ll="$arg";; esac; prev="$arg"; done
cat '{}' "$ll" > "$out""#,
            object.display()
        ),
    )
}

/// How an IRON stand-in behaves when asked to link.
enum Iron {
    Links,
    /// Writes the xclbin, then fails before the instruction stream: the half-built bundle case.
    FailsAfterFirstOutput,
    /// Exits 0 without writing the instruction stream.
    WritesNoInstructions,
    /// Writes an xclbin without the `xclbin2` magic.
    WritesGarbage,
}

/// An IRON stand-in beside the Peano stand-in at `llc`, whose content its version line states.
fn iron(dir: &Path, llc: &str, platforms: &str, mode: Iron) -> String {
    let link = match mode {
        Iron::Links => r#"printf 'xclbin2\0payload' > "$x"; printf 'IIII' > "$i""#,
        Iron::FailsAfterFirstOutput => r#"printf 'xclbin2\0payload' > "$x"; echo boom >&2; exit 3"#,
        Iron::WritesNoInstructions => r#"printf 'xclbin2\0payload' > "$x""#,
        Iron::WritesGarbage => r#"printf 'not an xclbin' > "$x"; printf 'IIII' > "$i""#,
    };
    let version = scripted_iron_version(llc, "fake-iron 7");
    script(
        dir,
        "iron-link",
        &format!(
            r#"case "$1" in --version) echo "{version}"; exit 0;; --platforms) echo "{platforms}"; exit 0;; esac
while [ $# -gt 0 ]; do case "$1" in --xclbin) x="$2";; --insts) i="$2";; esac; shift; done
{link}"#
        ),
    )
}

fn toolchain(peano: Option<String>, iron: Option<String>) -> Toolchain {
    Toolchain::from_env_with(move |name| match name {
        "POOT_AIE_LLC" => peano.clone(),
        "POOT_AIE_IRON" => iron.clone(),
        _ => None,
    })
}

/// A toolchain of the two stand-ins under `dir`: a Peano listing `aie2p`, and an IRON of `mode` listing
/// `platforms`.
fn stand_ins(dir: &Path, platforms: &str, mode: Iron) -> Toolchain {
    let llc = peano(dir, "aie2p");
    let link = iron(dir, &llc, platforms, mode);
    toolchain(Some(llc), Some(link))
}

/// The sequential schedule of the ordinary elementwise-binary request over `dims` (the request the GPU
/// planner builds; only the target's schedule differs).
fn schedule(op: poot_kernel_ir::BinOp, dims: &[u64]) -> poot_kernelgen::SerializedGenerated {
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let operand = || poot_kernelgen::ViewOperand {
        shape: shape.clone(),
        layout: poot_kernelgen::Layout::contiguous(&shape),
    };
    let leaf = |index| poot_kernelgen::FusedInput::Leaf(poot_kernelgen::LeafId::new(index));
    let request = poot_kernelgen::KernelRequest::Pointwise(poot_kernelgen::PointwiseSpec {
        out_shape: shape.clone(),
        numel: shape.iter().product(),
        leaves: vec![operand(), operand()],
        kernel: poot_kernelgen::FusedKernel::one_step(
            poot_kernelgen::FusedScalarOp::Binary(op),
            vec![poot_kernelgen::LeafTy::F32; 2],
            vec![leaf(0), leaf(1)],
        ),
        form: poot_kernelgen::PointwiseForm::Float {
            fold: poot_kernelgen::Fold {
                numel: shape.iter().product(),
                two_d: false,
                width: 256,
            },
        },
    });
    poot_kernelgen::serialized_schedule(&request, &limits()).unwrap()
}

/// The real sequential body the ordinary request generates over `dims`, and its shape ABI (the bindings
/// and proved access ranges come from the generator).
fn generated(n: u64, dims: &[u64]) -> (poot_kernel_ir::Body, AieShapeAbi) {
    assert_eq!(n, dims.iter().product::<u64>());
    let generated = schedule(poot_kernel_ir::BinOp::Add, dims);
    let bindings = generated
        .accesses
        .iter()
        .enumerate()
        .map(|(index, access)| {
            AieBinding::new(
                index,
                BufferStorage::f32(),
                if access.writes {
                    ArgAccess::Write
                } else {
                    ArgAccess::Read
                },
                dims,
                access.accessed,
            )
            .unwrap()
        })
        .collect();
    (generated.body, AieShapeAbi::new(bindings).unwrap())
}

fn entries(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default()
}

/// A host-side stand-in for the XDNA runtime's load boundary: the checks that must refuse before XRT is
/// reached, and a counter proving whether XRT would have been.
#[derive(Default)]
struct FakeLoader {
    xrt_loads: usize,
}

#[derive(Debug, PartialEq)]
enum LoadRefusal {
    Schema(poot_codegen::KernelArgError),
    Bind(AieBindError),
    NotAie,
}

impl FakeLoader {
    fn load(
        &mut self,
        kernel: &poot_codegen::CompiledKernel,
        bound: &[AieBound],
    ) -> Result<(), LoadRefusal> {
        let KernelCode::Aie(artifact) = kernel.code() else {
            return Err(LoadRefusal::NotAie);
        };
        let elements: Vec<ElementKind> = bound.iter().map(|b| b.storage.element()).collect();
        check_element_schema(kernel.args(), &elements).map_err(LoadRefusal::Schema)?;
        check_aie_bindings(artifact, bound).map_err(LoadRefusal::Bind)?;
        self.xrt_loads += 1;
        Ok(())
    }
}

fn bound<'a>(dims: &'a [u64], writable: bool) -> AieBound<'a> {
    AieBound {
        storage: BufferStorage::f32(),
        dims,
        writable,
    }
}

fn linked(dir: &Path, n: u64, dims: &[u64]) -> (poot_kernel_ir::Body, AieLinkedArtifact) {
    let (body, abi) = generated(n, dims);
    let tc = stand_ins(dir, "npu2", Iron::Links);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let compiled = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap();
    (body, compiled.artifact)
}

// ---- SC-001: ABI argument shape/order/storage through the real validator and a fake loader -----------

/// The ordinary handle carries the compiler-derived ABI: three ordered F32 buffers, the last written, the
/// core lengths the loop bound, entry and target from the artifact. Mutation: restore the `AieCore` panic in
/// `aie_kernel_handle` (return the old "no runtime CompiledKernel for AieCore" panic) and this fails.
#[test]
fn the_ordinary_handle_carries_the_compiler_derived_abi() {
    let dir = scratch("handle");
    let (_, artifact) = linked(&dir, 6, &[2, 3]);
    assert_eq!(artifact.abi().core_lengths(), vec![6, 6, 6]);

    let handle = aie_kernel_handle(artifact.clone());
    assert_eq!(handle.target(), TargetId::Aie(AieTargetId::Xdna2));
    assert_eq!(handle.entry_point(), "MLIR_AIE");
    assert!(!handle.has_trap());
    let args: Vec<_> = handle
        .args()
        .iter()
        .map(|a| (a.element(), a.access()))
        .collect();
    assert_eq!(
        args,
        vec![
            (ElementKind::F32, ArgAccess::Read),
            (ElementKind::F32, ArgAccess::Read),
            (ElementKind::F32, ArgAccess::Write)
        ]
    );
    let KernelCode::Aie(carried) = handle.code() else {
        panic!(
            "an AIE handle must carry the linked artifact, got {:?}",
            handle.code()
        );
    };
    assert_eq!(*carried, artifact);
}

/// The fake loader reaches "XRT" only for the exact bound shape; each malformed binding is refused first.
/// Mutation: drop a check in `check_aie_bindings` (the storage, writability or dims comparison); the
/// matching row below admits its malformed fixture and `xrt_loads` becomes non-zero.
#[test]
fn malformed_bindings_are_refused_before_the_loader_reaches_xrt() {
    let dir = scratch("loader");
    let (_, artifact) = linked(&dir, 6, &[2, 3]);
    let handle = aie_kernel_handle(artifact);
    let dims = [2u64, 3];
    let mut loader = FakeLoader::default();

    let good = [bound(&dims, false), bound(&dims, false), bound(&dims, true)];
    assert_eq!(loader.load(&handle, &good), Ok(()));
    assert_eq!(loader.xrt_loads, 1);

    let mut refused = FakeLoader::default();
    // Missing binding.
    assert_eq!(
        refused.load(&handle, &good[..2]),
        Err(LoadRefusal::Schema(poot_codegen::KernelArgError::Count {
            expected: 3,
            actual: 2
        }))
    );
    // Reordered: a read-only buffer where the kernel writes.
    let reordered = [bound(&dims, true), bound(&dims, false), bound(&dims, false)];
    assert_eq!(
        refused.load(&handle, &reordered),
        Err(LoadRefusal::Bind(AieBindError::ReadOnlyWritten {
            index: 2
        }))
    );
    // [3,2] in place of [2,3]: the same six words, a different shape.
    let transposed = [3u64, 2];
    let wrong_shape = [
        bound(&dims, false),
        bound(&transposed, false),
        bound(&dims, true),
    ];
    assert_eq!(
        refused.load(&handle, &wrong_shape),
        Err(LoadRefusal::Bind(AieBindError::Dims {
            index: 1,
            expected: dims.into(),
            actual: transposed.into(),
        }))
    );
    // F32 mirror: an I32 buffer holds the identical physical words and is still not an F32 binding.
    let mut mirror = good;
    mirror[0].storage = BufferStorage::i32();
    let result = refused.load(&handle, &mirror);
    assert!(
        matches!(
            result,
            Err(LoadRefusal::Schema(_))
                | Err(LoadRefusal::Bind(AieBindError::Storage { index: 0, .. }))
        ),
        "an I32 buffer must not bind to an F32 binding: {result:?}"
    );
    // Packed BF16: a different element width, refused by the schema.
    let mut packed = good;
    packed[1].storage = BufferStorage::bf16_packed();
    assert!(refused.load(&handle, &packed).is_err());
    assert_eq!(refused.xrt_loads, 0, "no malformed binding may reach XRT");
}

/// The artifact validator refuses what cannot be a loadable, self-consistent kernel. Mutation: delete one
/// check in `AieBinding::new` / `AieShapeAbi::new` / `AieLinkedArtifact::new`; its row below stops erroring.
#[test]
fn the_artifact_validator_refuses_inconsistent_abis_and_bundles() {
    let f32w = |dims: &[u64], accessed| {
        AieBinding::new(0, BufferStorage::f32(), ArgAccess::Write, dims, accessed)
    };
    assert_eq!(
        AieBinding::new(0, BufferStorage::bf16_packed(), ArgAccess::Read, &[4], 4),
        Err(AieArtifactError::Storage {
            index: 0,
            storage: BufferStorage::bf16_packed()
        })
    );
    assert_eq!(
        f32w(&[2, 0], 0),
        Err(AieArtifactError::ZeroDimension { index: 0 })
    );
    assert_eq!(
        f32w(&[u64::MAX, 2], 1),
        Err(AieArtifactError::ExtentOverflow { index: 0 })
    );
    assert_eq!(
        f32w(&[4], 5),
        Err(AieArtifactError::AccessOutOfRange {
            index: 0,
            accessed: 5,
            elements: 4
        })
    );
    let read = AieBinding::new(0, BufferStorage::f32(), ArgAccess::Read, &[4], 4).unwrap();
    assert_eq!(
        AieShapeAbi::new(vec![read.clone()]),
        Err(AieArtifactError::NoBindings),
        "a kernel that writes nothing has no output"
    );
    let abi = AieShapeAbi::new(vec![read, f32w(&[4], 4).unwrap()]).unwrap();
    let new = |xclbin: &[u8], insts: &[u8], entry: &str| {
        AieLinkedArtifact::new(
            xclbin.to_vec(),
            insts.to_vec(),
            entry,
            abi.clone(),
            AieTargetId::Xdna2,
            "tc",
            0,
        )
    };
    assert_eq!(new(b"xclbin2\0..", b"IIII", "k").map(|_| ()), Ok(()));
    assert_eq!(
        new(b"nope", b"IIII", "k"),
        Err(AieArtifactError::XclbinMagic)
    );
    assert_eq!(
        new(b"xclbin2\0..", b"III", "k"),
        Err(AieArtifactError::InstructionStream { bytes: 3 })
    );
    assert_eq!(
        new(b"xclbin2\0..", b"", "k"),
        Err(AieArtifactError::InstructionStream { bytes: 0 })
    );
    assert_eq!(
        new(b"xclbin2\0..", b"IIII", ""),
        Err(AieArtifactError::NoEntry)
    );
}

/// A serialized artifact round-trips exactly and re-validates on read: a truncated blob, trailing bytes and
/// a blob built for another target are refused, never loaded. Mutation: skip the target comparison or the
/// trailing-byte check in `from_bytes`.
#[test]
fn a_serialized_artifact_round_trips_and_rejects_corruption() {
    let dir = scratch("bytes");
    let (_, artifact) = linked(&dir, 6, &[2, 3]);
    let bytes = encode_bundle(&artifact);
    assert_eq!(decode_bundle(&bytes, AieTargetId::Xdna2).unwrap(), artifact);
    assert!(decode_bundle(&bytes[..bytes.len() - 1], AieTargetId::Xdna2).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(decode_bundle(&trailing, AieTargetId::Xdna2).is_err());
    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xff;
    assert!(decode_bundle(&bad_magic, AieTargetId::Xdna2).is_err());
}

/// A body and a recipe that do not describe one core never become an artifact: wrong port count, an I32 port
/// over an F32 body, a read port the body writes. The check runs before any tool does.
///
/// Mutation: delete the element or access comparison when validating a tile body; its row compiles instead.
#[test]
fn a_body_and_recipe_that_disagree_are_refused_before_any_tool_runs() {
    let dir = scratch("abi");
    let (body, _) = generated(4, &[4]);
    let read = |i, storage| AieBinding::new(i, storage, ArgAccess::Read, &[4], 4).unwrap();
    let write = |i, storage| AieBinding::new(i, storage, ArgAccess::Write, &[4], 4).unwrap();
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let tc = stand_ins(&dir, "npu2", Iron::Links);
    let refusal = |bindings| {
        let abi = AieShapeAbi::new(bindings).unwrap();
        match compile_aie(
            &[(&body).into()],
            &single_tile_recipe(AieTargetId::Xdna2, &abi),
            &tc,
            &cache,
            LIMIT,
        ) {
            Err(AieCompileError::Abi(mismatch)) => mismatch,
            other => panic!(
                "expected a body/recipe mismatch, got {:?}",
                other.map(|_| ())
            ),
        }
    };
    assert_eq!(
        refusal(vec![
            read(0, BufferStorage::f32()),
            write(1, BufferStorage::f32())
        ]),
        AieAbiMismatch::Count {
            tile: 0,
            body: 3,
            recipe: 2
        }
    );
    assert_eq!(
        refusal(vec![
            read(0, BufferStorage::f32()),
            read(1, BufferStorage::i32()),
            write(2, BufferStorage::f32()),
        ]),
        AieAbiMismatch::Element {
            tile: 0,
            port: 1,
            body: ElementKind::F32,
            fifo: ElementKind::I32
        }
    );
    // A written port the body only reads: the recipe is valid on its own, the body disagrees at port 0.
    assert_eq!(
        refusal(vec![
            write(0, BufferStorage::f32()),
            read(1, BufferStorage::f32()),
            write(2, BufferStorage::f32()),
        ]),
        AieAbiMismatch::Access {
            tile: 0,
            port: 0,
            body_writes: false,
            fifo_writes: true
        }
    );
    assert_nothing_published(&cache);
}

// ---- SC-001: cache identity across shapes and toolchains ------------------------------------------------

fn tool(version: &str, content: u64) -> AieToolIdentity {
    AieToolIdentity {
        path: "/opt/tool".into(),
        version: version.into(),
        content,
    }
}

fn tools(peano: AieToolIdentity, iron: AieToolIdentity) -> AieTools {
    AieTools { peano, iron }
}

fn identity(
    body: &poot_kernel_ir::Body,
    dims: &[u64],
    target: AieTargetId,
    t: &AieTools,
) -> AieIdentity {
    let n = dims.iter().product();
    let (_, abi) = generated(n, dims);
    let recipe = single_tile_recipe(target, &abi);
    AieIdentity::new(&[body.into()], &recipe, t).unwrap()
}

/// Same Body and the same element count under different dimensions, a different Peano or IRON build (version
/// line or bytes) and a different link ABI revision are all different artifacts; an unchanged schema reuses
/// its identity. Mutation: leave the dimensions out of `abi_canonical` (equal-numel regression), or the IRON
/// identity out of the link text; the matching assertion fails.
#[test]
fn the_cache_identity_sees_shape_toolchain_and_abi() {
    let (body, _) = generated(6, &[2, 3]);
    let base_tools = tools(tool("peano 1", 1), tool("iron 1", 2));
    let t = AieTargetId::Xdna2;
    let base = identity(&body, &[2, 3], t, &base_tools);

    // Unchanged schema: same identity (and independent of any data or address, which it never sees).
    assert_eq!(base, identity(&body, &[2, 3], t, &base_tools));

    let differs = |other: AieIdentity, what: &str| {
        assert_ne!(
            base.link_digest(),
            other.link_digest(),
            "{what} must change the link identity"
        );
    };
    differs(
        identity(&body, &[3, 2], t, &base_tools),
        "dimensions at equal numel",
    );
    differs(identity(&body, &[6], t, &base_tools), "rank at equal numel");
    differs(
        identity(
            &body,
            &[2, 3],
            t,
            &tools(tool("peano 2", 1), tool("iron 1", 2)),
        ),
        "the Peano version line",
    );
    differs(
        identity(
            &body,
            &[2, 3],
            t,
            &tools(tool("peano 1", 9), tool("iron 1", 2)),
        ),
        "the Peano binary's bytes under the same name",
    );
    differs(
        identity(
            &body,
            &[2, 3],
            t,
            &tools(tool("peano 1", 1), tool("iron 2", 2)),
        ),
        "the IRON version line",
    );
    differs(
        identity(
            &body,
            &[2, 3],
            t,
            &tools(tool("peano 1", 1), tool("iron 1", 8)),
        ),
        "the IRON driver's bytes",
    );

    // The Peano build is a core-object input; the IRON build is not.
    let iron_only = identity(
        &body,
        &[2, 3],
        t,
        &tools(tool("peano 1", 1), tool("iron 2", 2)),
    );
    assert_eq!(base.core_digest(), iron_only.core_digest());
    let peano_changed = identity(
        &body,
        &[2, 3],
        t,
        &tools(tool("peano 2", 1), tool("iron 1", 2)),
    );
    assert_ne!(base.core_digest(), peano_changed.core_digest());
}

/// A different Body (the op) is a different core object even at the same shape.
#[test]
fn a_different_body_is_a_different_core_identity() {
    let (add, _) = generated(6, &[2, 3]);
    let mul = schedule(poot_kernel_ir::BinOp::Mul, &[2, 3]).body;
    let t = tools(tool("peano 1", 1), tool("iron 1", 2));
    let a = identity(&add, &[2, 3], AieTargetId::Xdna2, &t);
    let m = identity(&mul, &[2, 3], AieTargetId::Xdna2, &t);
    assert_ne!(a.core_digest(), m.core_digest());
}

/// The shape of a two-tile region `out = (a op0 b) op1 c`: tile 0 reads host tensors `a` and `b` and feeds
/// tile 1 over an on-chip link, tile 1 reads the link and host tensor `c` and writes `out` to the host.
struct Chain2 {
    ops: [poot_kernel_ir::BinOp; 2],
    /// Which host binding each of `a`, `b`, `c` is: the order decides every arena offset.
    binding_of: [usize; 3],
    /// Whether tile 1 reads `(c, link)` rather than `(link, c)`.
    swap_second: bool,
    /// Whether tile 0 and tile 1 swap places in the recipe (the wiring follows them).
    swap_tiles: bool,
}

impl Chain2 {
    fn new(op0: poot_kernel_ir::BinOp, op1: poot_kernel_ir::BinOp) -> Self {
        Self {
            ops: [op0, op1],
            binding_of: [0, 1, 2],
            swap_second: false,
            swap_tiles: false,
        }
    }

    /// The bodies in tile order, and the recipe.
    fn build(&self, dims: &[u64]) -> (Vec<poot_kernel_ir::Body>, AieLinkRecipe) {
        use poot_npu::{AieFifo, AieTile, DmaWindow, FifoEnd};
        let elements: u64 = dims.iter().product();
        let binding = |i: usize, access| {
            AieBinding::new(i, BufferStorage::f32(), access, dims, elements).unwrap()
        };
        let abi = AieShapeAbi::new(vec![
            binding(0, ArgAccess::Read),
            binding(1, ArgAccess::Read),
            binding(2, ArgAccess::Read),
            binding(3, ArgAccess::Write),
        ])
        .unwrap();
        let [a, b, c] = self.binding_of;
        let (t0, t1) = if self.swap_tiles { (1, 0) } else { (0, 1) };
        let fifo = |producer, consumers| AieFifo {
            producer,
            consumers,
            depth: AieLinkRecipe::FIFO_DEPTH,
            elements,
            per_run: 1,
            element: AieElement::F32,
        };
        let host = |binding| FifoEnd::Host {
            binding,
            window: DmaWindow::whole(elements),
        };
        let (second_link, second_c) = if self.swap_second { (1, 0) } else { (0, 1) };
        let fifos = vec![
            fifo(host(a), vec![FifoEnd::Tile { tile: t0, port: 0 }]),
            fifo(host(b), vec![FifoEnd::Tile { tile: t0, port: 1 }]),
            fifo(
                host(c),
                vec![FifoEnd::Tile {
                    tile: t1,
                    port: second_c,
                }],
            ),
            fifo(
                FifoEnd::Tile { tile: t0, port: 2 },
                vec![FifoEnd::Tile {
                    tile: t1,
                    port: second_link,
                }],
            ),
            fifo(FifoEnd::Tile { tile: t1, port: 2 }, vec![host(3)]),
        ];
        let first = AieTile {
            ports: vec![0, 1, 3],
            steps: 1,
            scratch: Vec::new(),
        };
        let second = AieTile {
            ports: if self.swap_second {
                vec![2, 3, 4]
            } else {
                vec![3, 2, 4]
            },
            steps: 1,
            scratch: Vec::new(),
        };
        let tiles = if self.swap_tiles {
            vec![second, first]
        } else {
            vec![first, second]
        };
        let bodies = [
            schedule(self.ops[0], dims).body,
            schedule(self.ops[1], dims).body,
        ];
        let bodies = if self.swap_tiles {
            vec![bodies[1].clone(), bodies[0].clone()]
        } else {
            bodies.to_vec()
        };
        (
            bodies,
            AieLinkRecipe::new(AieTargetId::Xdna2, abi, tiles, fifos).unwrap(),
        )
    }

    fn identity(&self, dims: &[u64], t: &AieTools) -> AieIdentity {
        let (bodies, recipe) = self.build(dims);
        let programs: Vec<AieTileProgram<'_>> = bodies.iter().map(AieTileProgram::from).collect();
        AieIdentity::new(&programs, &recipe, t).unwrap()
    }
}

/// A region's cache identity sees every equation's body, which tile each runs on, how the tiles are wired
/// and where each tensor sits in the host arenas: a region that differs in any of them is a different
/// artifact, so a reordered chain can never be served another chain's xclbin. The core objects, which are
/// the same set of bodies, keep one core identity under a different placement.
///
/// Mutation: leave the `placed` lines out of the link text in `AieIdentity::new` and the tile and fifo
/// lines out of `AieLinkRecipe::canonical`; the reordered, rewired and re-laid-out rows share the base
/// digest.
#[test]
fn the_region_identity_sees_every_body_the_placement_the_wiring_and_the_offsets() {
    use poot_kernel_ir::BinOp::{Add, Mul, Sub};
    let t = tools(tool("peano 1", 1), tool("iron 1", 2));
    let dims = [2u64, 3];
    let base = Chain2::new(Add, Sub).identity(&dims, &t);
    assert_eq!(base, Chain2::new(Add, Sub).identity(&dims, &t), "stable");

    let differs = |other: AieIdentity, what: &str| {
        assert_ne!(
            base.link_digest(),
            other.link_digest(),
            "{what} must change the link identity"
        );
    };
    differs(
        Chain2::new(Add, Mul).identity(&dims, &t),
        "another body on the second tile",
    );
    differs(
        Chain2::new(Mul, Sub).identity(&dims, &t),
        "another body on the first tile",
    );
    let reordered = Chain2 {
        swap_tiles: true,
        ..Chain2::new(Add, Sub)
    };
    differs(
        reordered.identity(&dims, &t),
        "the same two bodies on swapped tiles",
    );
    assert_eq!(
        base.core_digest(),
        reordered.identity(&dims, &t).core_digest(),
        "the core objects are the same set of bodies wherever they sit"
    );
    differs(
        Chain2 {
            swap_second: true,
            ..Chain2::new(Add, Sub)
        }
        .identity(&dims, &t),
        "the second tile reading its operands the other way round (sub is not commutative)",
    );
    differs(
        Chain2 {
            binding_of: [2, 1, 0],
            ..Chain2::new(Add, Sub)
        }
        .identity(&dims, &t),
        "another host binding order (and so other arena offsets and FIFO ends) for the same tensors",
    );
    differs(
        Chain2::new(Add, Sub).identity(&[3, 2], &t),
        "the dimensions at equal element counts",
    );
}

/// A wiring that is not a region is a typed [`RecipeFault`] at construction, before any tool runs: a FIFO no
/// one reads, a host end that contradicts its binding or reaches outside it, a binding with no host end, a
/// result its windows do not drain exactly, a tile port wired to something other than the FIFO its tile
/// lists, and a stream rate a tile's program cannot take. Mutation: delete one check in `AieLinkRecipe::new`;
/// its row below builds a recipe.
#[test]
fn a_wiring_that_is_not_a_region_is_a_typed_fault_at_construction() {
    use poot_npu::{AieFifo, AieTile, DmaWindow, FifoEnd};
    use poot_npu_artifacts::RecipeFault;
    let dims = [2u64, 3];
    let binding = |i, access| AieBinding::new(i, BufferStorage::f32(), access, &dims, 6).unwrap();
    let abi = || {
        AieShapeAbi::new(vec![
            binding(0, ArgAccess::Read),
            binding(1, ArgAccess::Write),
        ])
        .unwrap()
    };
    let fifo = |producer, consumers| AieFifo {
        producer,
        consumers,
        depth: 2,
        elements: 6,
        per_run: 1,
        element: AieElement::F32,
    };
    let host = |binding| FifoEnd::Host {
        binding,
        window: DmaWindow::whole(6),
    };
    let tile = |port| FifoEnd::Tile { tile: 0, port };
    let good_fifos = || vec![fifo(host(0), vec![tile(0)]), fifo(tile(1), vec![host(1)])];
    let placed = |ports: Vec<usize>, steps| AieTile {
        ports,
        steps,
        scratch: Vec::new(),
    };
    let one_tile = || vec![placed(vec![0, 1], 1)];
    let build = |tiles: Vec<AieTile>, fifos: Vec<AieFifo>| {
        AieLinkRecipe::new(AieTargetId::Xdna2, abi(), tiles, fifos).map(|_| ())
    };
    let fault = |result: Result<(), AieAbiMismatch>| match result {
        Err(AieAbiMismatch::Recipe(fault)) => fault,
        other => panic!("expected a recipe fault, got {other:?}"),
    };
    assert_eq!(build(one_tile(), good_fifos()), Ok(()), "control");
    assert_eq!(fault(build(vec![], good_fifos())), RecipeFault::NoTiles);
    let mut empty = good_fifos();
    empty[0].depth = 0;
    assert_eq!(
        fault(build(one_tile(), empty)),
        RecipeFault::Empty { fifo: 0 }
    );
    let mut unread = good_fifos();
    unread[1].consumers.clear();
    assert_eq!(
        fault(build(one_tile(), unread)),
        RecipeFault::NoConsumer { fifo: 1 }
    );
    let mut unknown = good_fifos();
    unknown[0].producer = host(7);
    assert_eq!(
        fault(build(one_tile(), unknown)),
        RecipeFault::UnknownBinding {
            fifo: 0,
            binding: 7,
            bindings: 2
        }
    );
    // The host fills a written binding.
    let mut backwards = good_fifos();
    backwards[0].producer = host(1);
    backwards[1].consumers = vec![host(0)];
    assert_eq!(
        fault(build(one_tile(), backwards)),
        RecipeFault::HostDirection {
            fifo: 0,
            binding: 1,
            access: ArgAccess::Write
        }
    );
    let mut sized = good_fifos();
    sized[0].elements = 5;
    assert_eq!(
        fault(build(one_tile(), sized)),
        RecipeFault::HostElements {
            fifo: 0,
            binding: 0,
            elements: 5,
            element: AieElement::F32
        }
    );
    let mut outside = good_fifos();
    outside[0].producer = FifoEnd::Host {
        binding: 0,
        window: DmaWindow {
            offset: 1,
            ..DmaWindow::whole(6)
        },
    };
    assert_eq!(
        fault(build(one_tile(), outside)),
        RecipeFault::HostWindow {
            fifo: 0,
            binding: 0,
            elements: 6
        }
    );
    let mut twice = good_fifos();
    twice.push(fifo(tile(1), vec![host(1)]));
    assert_eq!(
        fault(build(one_tile(), twice)),
        RecipeFault::WrittenCoverage {
            binding: 1,
            moved: 12,
            elements: 6
        }
    );
    // The result drained in two halves, with one half's window dropped.
    let mut half = good_fifos();
    half[1].elements = 3;
    half[1].consumers = vec![FifoEnd::Host {
        binding: 1,
        window: DmaWindow::whole(3),
    }];
    assert_eq!(
        fault(build(one_tile(), half)),
        RecipeFault::WrittenCoverage {
            binding: 1,
            moved: 3,
            elements: 6
        }
    );
    // The result drained in two halves that are the same half: as many elements as it holds, and the other
    // half never written.
    let mut same_half = good_fifos();
    same_half[1].elements = 3;
    let first_half = FifoEnd::Host {
        binding: 1,
        window: DmaWindow::whole(3),
    };
    same_half[1].consumers = vec![first_half, first_half];
    assert_eq!(
        fault(build(one_tile(), same_half)),
        RecipeFault::WrittenOverlap {
            binding: 1,
            element: 0
        }
    );
    // One drain whose own loops come back to an element: rows `[0, 1, 2]` and `[2, 3, 4]` of six elements.
    let mut folded = good_fifos();
    folded[1].consumers = vec![FifoEnd::Host {
        binding: 1,
        window: DmaWindow {
            offset: 0,
            sizes: [1, 1, 2, 3],
            strides: [0, 0, 2, 1],
        },
    }];
    assert_eq!(
        fault(build(one_tile(), folded)),
        RecipeFault::WrittenOverlap {
            binding: 1,
            element: 2
        }
    );
    let mut never = good_fifos();
    never[1].consumers = vec![FifoEnd::Tile { tile: 0, port: 0 }];
    assert_eq!(
        fault(build(one_tile(), never)),
        RecipeFault::UnboundBinding { binding: 1 }
    );
    // A second FIFO of the read binding into the port the tile wires to the first FIFO's other end.
    let mut stray = good_fifos();
    stray.push(fifo(host(0), vec![tile(1)]));
    assert_eq!(
        fault(build(one_tile(), stray)),
        RecipeFault::StrayEnd {
            fifo: 2,
            tile: 0,
            port: 1
        }
    );
    // A port that moves a buffer count not matching steps, a streamed written port, and an inner zero stride.
    let streamed = |port_fifo: usize, per_run: u32| {
        let mut fifos = good_fifos();
        let fifo = &mut fifos[port_fifo];
        fifo.elements = 6 / u64::from(per_run);
        fifo.per_run = per_run;
        fifos
    };
    assert_eq!(
        build(vec![placed(vec![0, 1], 2)], streamed(0, 2)),
        Ok(()),
        "control: a streamed input under a held output"
    );
    assert_eq!(
        build(vec![placed(vec![0, 1], 2)], streamed(1, 2)),
        Ok(()),
        "a streamed written port matching the tile's steps"
    );
    assert_eq!(
        fault(build(vec![placed(vec![0, 1], 3)], streamed(0, 2))),
        RecipeFault::PortRate {
            tile: 0,
            port: 0,
            per_run: 2,
            steps: 3
        }
    );
    assert_eq!(
        fault(build(vec![placed(vec![0, 1], 3)], streamed(1, 2))),
        RecipeFault::PortRate {
            tile: 0,
            port: 1,
            per_run: 2,
            steps: 3
        }
    );
    let mut inner_zero = streamed(0, 2);
    inner_zero[0].producer = FifoEnd::Host {
        binding: 0,
        window: DmaWindow {
            offset: 0,
            sizes: [1, 2, 2, 3],
            strides: [0, 3, 0, 1],
        },
    };
    inner_zero[0].elements = 6;
    assert_eq!(
        fault(build(vec![placed(vec![0, 1], 2)], inner_zero)),
        RecipeFault::InnerZeroStride { fifo: 0 }
    );
    assert_eq!(
        fault(build(vec![placed(vec![0, 1], 2)], good_fifos())),
        RecipeFault::NothingStreamed { tile: 0, steps: 2 }
    );
    let mut missing_port = good_fifos();
    missing_port[0].consumers = vec![FifoEnd::Tile { tile: 0, port: 9 }];
    assert_eq!(
        fault(build(one_tile(), missing_port)),
        RecipeFault::UnknownPort {
            fifo: 0,
            tile: 0,
            port: 9
        }
    );
    // The tile lists FIFO 1 for port 0 but FIFO 0 names that port: port 0 is claimed by nobody.
    assert_eq!(
        fault(build(vec![placed(vec![1, 0], 1)], good_fifos())),
        RecipeFault::PortWiring {
            tile: 0,
            port: 0,
            ends: 0
        }
    );
    assert_eq!(
        fault(build(vec![placed(vec![0, 5], 1)], good_fifos())),
        RecipeFault::UnknownFifo {
            tile: 0,
            port: 1,
            fifo: 5
        }
    );
    let mut loopback = good_fifos();
    loopback[0].consumers.push(host(1));
    assert_eq!(
        fault(build(one_tile(), loopback)),
        RecipeFault::HostToHost { fifo: 0 }
    );
}

/// POOT-1283: whether two drains meet is decided from their loops, whatever the row count. A `[2^40, 2]`
/// result is drained one column at a time, each column a window of 2^40 one-element runs.
///
/// Mutation: decide the overlap by listing the runs of every drain and sorting them; the test does not
/// finish (run it under a memory cap).
#[test]
fn drains_of_any_number_of_rows_are_compared_without_listing_them() {
    use poot_npu::{AieFifo, AieTile, DmaWindow, FifoEnd};
    use poot_npu_artifacts::RecipeFault;
    const ROWS: u64 = 1 << 40;
    let abi = || {
        AieShapeAbi::new(vec![
            AieBinding::new(0, BufferStorage::f32(), ArgAccess::Read, &[1], 1).unwrap(),
            AieBinding::new(
                1,
                BufferStorage::f32(),
                ArgAccess::Write,
                &[ROWS, 2],
                2 * ROWS,
            )
            .unwrap(),
        ])
        .unwrap()
    };
    let build = |columns: [(u64, u64); 2]| {
        let fifo = |producer, consumer, elements| AieFifo {
            producer,
            consumers: vec![consumer],
            depth: 2,
            elements,
            per_run: 1,
            element: AieElement::F32,
        };
        let tile = |port| FifoEnd::Tile { tile: 0, port };
        let read = FifoEnd::Host {
            binding: 0,
            window: DmaWindow::whole(1),
        };
        let drain = |port, (offset, stride)| {
            let window = DmaWindow {
                offset,
                sizes: [1, 1, ROWS, 1],
                strides: [0, 0, stride, 1],
            };
            fifo(tile(port), FifoEnd::Host { binding: 1, window }, ROWS)
        };
        let fifos = vec![
            fifo(read, tile(0), 1),
            drain(1, columns[0]),
            drain(2, columns[1]),
        ];
        let tiles = vec![AieTile {
            ports: vec![0, 1, 2],
            steps: 1,
            scratch: Vec::new(),
        }];
        AieLinkRecipe::new(AieTargetId::Xdna2, abi(), tiles, fifos).map(|_| ())
    };
    assert_eq!(build([(0, 2), (1, 2)]), Ok(()), "the two columns");
    assert_eq!(
        build([(0, 2), (0, 2)]),
        Err(RecipeFault::WrittenOverlap {
            binding: 1,
            element: 0
        }
        .into())
    );
    // The second drain steps 1 element a row where the first steps 2: it starts in the second column and
    // is in the first one a row later.
    assert_eq!(
        build([(0, 2), (1, 1)]),
        Err(RecipeFault::WrittenOverlap {
            binding: 1,
            element: 2
        }
        .into())
    );
}

/// POOT-1666 SC-003: a tile-local scratch buffer has no FIFO and no host end, and a `last` body is refused
/// exactly when `steps == 1` (and `carried` is refused when `steps == 2` with a `last` body, leaving no middle
/// step). `AieIdentity` also distinguishes `(first, carried, None)` from `(first, None, last)` and
/// `(first, carried, last)`.
///
/// Mutations:
/// - Drop the `ScratchFifo` check in `AieLinkRecipe::new`: the FIFO-on-scratch rows return `UnknownPort`
///   instead of `ScratchFifo`.
/// - Drop the `program.last.is_some() && placed.steps == 1` check in `check_programs`: compiling a 1-step tile
///   with a `last` body succeeds instead of returning `AieAbiMismatch::LastBody`.
/// - Drop the `steps == 2 && program.last.is_some()` check in `check_programs`: compiling a 2-step tile with
///   both `carried` and `last` succeeds instead of returning `AieAbiMismatch::CarriedBody`.
#[test]
fn a_scratch_port_takes_no_fifo_and_a_last_body_needs_multiple_steps() {
    use poot_kernel_ir::{BasicBlock, Body, LocalDecl, Terminator, Ty};
    use poot_npu::{AieFifo, AieScratch, AieTile, DmaWindow, FifoEnd};
    use poot_npu_artifacts::RecipeFault;

    let dims = [2u64, 3];
    let binding = |i, access| AieBinding::new(i, BufferStorage::f32(), access, &dims, 6).unwrap();
    let abi = || {
        AieShapeAbi::new(vec![
            binding(0, ArgAccess::Read),
            binding(1, ArgAccess::Write),
        ])
        .unwrap()
    };
    let host = |b| FifoEnd::Host {
        binding: b,
        window: DmaWindow::whole(6),
    };
    let tile = |port| FifoEnd::Tile { tile: 0, port };
    let fifo = |producer, consumers, elements, per_run| AieFifo {
        producer,
        consumers,
        depth: 2,
        elements,
        per_run,
        element: AieElement::F32,
    };

    // Control: 2 FIFO ports (0, 1) plus 1 tile-local F32 scratch buffer (parameter slot 2).
    let tile_with_scratch = |steps| {
        vec![AieTile {
            ports: vec![0, 1],
            steps,
            scratch: vec![AieScratch {
                elements: 6,
                element: AieElement::F32,
            }],
        }]
    };
    let good_fifos = || {
        vec![
            fifo(host(0), vec![tile(0)], 6, 1),
            fifo(tile(1), vec![host(1)], 6, 1),
        ]
    };
    let recipe_1 = AieLinkRecipe::new(
        AieTargetId::Xdna2,
        abi(),
        tile_with_scratch(1),
        good_fifos(),
    )
    .unwrap();
    assert_eq!(recipe_1.tile_local_bytes(), 2 * (2 * 6 * 4) + 6 * 4);

    // 1. A host-fed FIFO targeting the tile's scratch slot (port 2) is refused with `ScratchFifo`.
    let mut host_to_scratch = good_fifos();
    host_to_scratch[0].consumers.push(tile(2));
    assert_eq!(
        AieLinkRecipe::new(
            AieTargetId::Xdna2,
            abi(),
            tile_with_scratch(1),
            host_to_scratch
        ),
        Err(RecipeFault::ScratchFifo {
            fifo: 0,
            tile: 0,
            port: 2,
        }
        .into())
    );

    // 2. A FIFO produced by the tile's scratch slot (port 2) and drained to the host is refused with `ScratchFifo`.
    let mut scratch_to_host = good_fifos();
    scratch_to_host.push(fifo(tile(2), vec![host(1)], 6, 1));
    assert_eq!(
        AieLinkRecipe::new(
            AieTargetId::Xdna2,
            abi(),
            tile_with_scratch(1),
            scratch_to_host
        ),
        Err(RecipeFault::ScratchFifo {
            fifo: 2,
            tile: 0,
            port: 2,
        }
        .into())
    );

    // 3. A tile-to-tile FIFO targeting the scratch slot (no host end) is also refused with `ScratchFifo`.
    let mut tile_to_scratch = good_fifos();
    tile_to_scratch.push(fifo(tile(1), vec![tile(2)], 6, 1));
    assert_eq!(
        AieLinkRecipe::new(
            AieTargetId::Xdna2,
            abi(),
            tile_with_scratch(1),
            tile_to_scratch
        ),
        Err(RecipeFault::ScratchFifo {
            fifo: 2,
            tile: 0,
            port: 2,
        }
        .into())
    );

    // 4. `AieTileProgram::last` validation and `AieIdentity` separation.
    let make_body = |name: &str| {
        let ro = Ty::Ref {
            mutable: false,
            pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
        };
        let rw = Ty::Ref {
            mutable: true,
            pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
        };
        Body {
            name: name.into(),
            param_count: 3,
            locals: [Ty::Unit, ro, rw.clone(), rw]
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
    };
    let first_body = make_body("poot_first");
    let carried_body = make_body("poot_carried");
    let last_body = make_body("poot_last");

    let dir = poot_test_util::unique_temp_path("aie-sc003");
    std::fs::create_dir_all(&*dir).unwrap();
    let tc = poot_npu::test_support::scripted_toolchain(&dir, true);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let limit = NonZeroU64::new(1 << 20).unwrap();

    // `steps == 1`: `last: Some` is refused with `AieAbiMismatch::LastBody`.
    let err = compile_aie(
        &[AieTileProgram {
            body: &first_body,
            carried: None,
            last: Some(&last_body),
        }],
        &recipe_1,
        &tc,
        &cache,
        limit,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            AieCompileError::Abi(AieAbiMismatch::LastBody { tile: 0, steps: 1 })
        ),
        "expected LastBody on steps == 1, got {err:?}"
    );

    // Build 2-step and 3-step recipes with streamed input and held output + scratch.
    let stepped_recipe = |steps: u32| {
        let fifos = vec![
            fifo(
                FifoEnd::Host {
                    binding: 0,
                    window: DmaWindow::whole(6),
                },
                vec![tile(0)],
                6 / u64::from(steps),
                steps,
            ),
            fifo(tile(1), vec![host(1)], 6, 1),
        ];
        AieLinkRecipe::new(AieTargetId::Xdna2, abi(), tile_with_scratch(steps), fifos).unwrap()
    };
    let recipe_2 = stepped_recipe(2);
    let recipe_3 = stepped_recipe(3);

    // `steps == 2`: `last: Some, carried: None` succeeds.
    compile_aie(
        &[AieTileProgram {
            body: &first_body,
            carried: None,
            last: Some(&last_body),
        }],
        &recipe_2,
        &tc,
        &cache,
        limit,
    )
    .expect("steps == 2 with first + last must compile");

    // `steps == 2`: `carried: Some, last: Some` is refused (no middle step for `carried`).
    let err2 = compile_aie(
        &[AieTileProgram {
            body: &first_body,
            carried: Some(&carried_body),
            last: Some(&last_body),
        }],
        &recipe_2,
        &tc,
        &cache,
        limit,
    )
    .unwrap_err();
    assert!(
        matches!(
            err2,
            AieCompileError::Abi(AieAbiMismatch::CarriedBody { tile: 0, steps: 2 })
        ),
        "expected CarriedBody on steps == 2 with last, got {err2:?}"
    );

    // `steps == 3`: `first + carried + last` succeeds.
    compile_aie(
        &[AieTileProgram {
            body: &first_body,
            carried: Some(&carried_body),
            last: Some(&last_body),
        }],
        &recipe_3,
        &tc,
        &cache,
        limit,
    )
    .expect("steps == 3 with first + carried + last must compile");

    // `AieIdentity` distinguishes `(first, Some(x), None)` from `(first, None, Some(x))`.
    let t = tools(tool("peano 1", 1), tool("iron 1", 2));
    let id_carried = AieIdentity::new(
        &[AieTileProgram {
            body: &first_body,
            carried: Some(&last_body),
            last: None,
        }],
        &recipe_3,
        &t,
    )
    .unwrap();
    let id_last = AieIdentity::new(
        &[AieTileProgram {
            body: &first_body,
            carried: None,
            last: Some(&last_body),
        }],
        &recipe_3,
        &t,
    )
    .unwrap();
    assert_ne!(
        id_carried.link_digest(),
        id_last.link_digest(),
        "carried vs last with the same body must produce distinct link identities"
    );
}

// ---- SC-003: unavailable toolchain, typed, nothing published ---------------------------------------------

fn assert_nothing_published(cache: &KernelCache) {
    assert_eq!(
        entries(
            cache
                .dir()
                .expect("the cache sits at an explicit directory")
        ),
        Vec::<String>::new(),
        "a failed AIE compile must leave no entry and no scratch in the cache"
    );
}

/// Each unavailable-toolchain case returns its named typed cause, at its stage, with an empty cache.
/// Mutation: replace a `ToolchainMissing`/`ToolchainUnsupportedTarget` return with a panic, or have the
/// resolver return a fabricated artifact; the `matches!` or the empty-cache assertion fails.
#[test]
fn an_unavailable_toolchain_is_a_typed_stage_cause_and_publishes_nothing() {
    let dir = scratch("toolchain");
    let (body, abi) = generated(6, &[2, 3]);
    let good_peano = peano(&dir, "aie2p");
    let good_iron = iron(&dir, &good_peano, "npu2", Iron::Links);
    let run = |tc: Toolchain, name: &str| {
        let cache = KernelCache::at(dir.join(format!("cache-{name}")), CodegenTarget::AieCore);
        let result = compile_aie(
            &[(&body).into()],
            &single_tile_recipe(AieTargetId::Xdna2, &abi),
            &tc,
            &cache,
            LIMIT,
        );
        assert_nothing_published(&cache);
        result.map(|_| ()).unwrap_err()
    };

    // Absent Peano (variable unset), absent IRON, and a configured path that names no file.
    assert!(matches!(
        run(toolchain(None, Some(good_iron.clone())), "no-peano"),
        AieCompileError::ToolchainMissing {
            stage: AieStage::Peano,
            variable: "POOT_AIE_LLC"
        }
    ));
    assert!(matches!(
        run(toolchain(Some(good_peano.clone()), None), "no-iron"),
        AieCompileError::ToolchainMissing {
            stage: AieStage::Iron,
            variable: "POOT_AIE_IRON"
        }
    ));
    assert!(matches!(
        run(
            toolchain(
                Some("/nonexistent/peano-llc".into()),
                Some(good_iron.clone())
            ),
            "bad-path"
        ),
        AieCompileError::ToolchainMissing {
            stage: AieStage::Peano,
            ..
        }
    ));
    // A Peano that lacks the `aie2p` backend (a system llc), and an IRON without the platform.
    assert!(matches!(
        run(
            toolchain(Some(peano(&dir, "x86 nvptx")), Some(good_iron.clone())),
            "no-aie2p"
        ),
        AieCompileError::ToolchainUnsupportedTarget {
            stage: AieStage::Peano,
            ..
        }
    ));
    assert!(matches!(
        run(
            toolchain(
                Some(good_peano.clone()),
                Some(iron(&dir, &good_peano, "npu1", Iron::Links))
            ),
            "no-platform"
        ),
        AieCompileError::ToolchainUnsupportedTarget {
            stage: AieStage::Iron,
            ..
        }
    ));
}

/// What a stand-in link driver runs: the release its mlir-aie distribution reports, the revision its Peano's
/// clang states and the file whose bytes its Peano's `llc` holds.
struct Under<'a> {
    mlir_aie: &'a str,
    revision: &'a str,
    llc: &'a str,
}

impl<'a> Under<'a> {
    /// The pinned mlir-aie and Peano, with the bytes of `llc`.
    fn pinned(llc: &'a str) -> Self {
        Self {
            mlir_aie: aie_pin("mlir-aie"),
            revision: aie_pin("peano"),
            llc,
        }
    }
}

/// A stand-in for the devshell's `poot-aie-link` wrapper over the driver script `driver`: `--version` and
/// `--platforms` are the script's own, run over a stand-in mlir-aie distribution and Peano (`under`: all of the
/// toolchain they read). A link appends a line to `ran` and writes the two outputs.
fn wrapped_driver(dir: &Path, driver: &Path, ran: &Path, under: Under<'_>) -> String {
    static NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tools = dir.join(format!("under-{nonce}"));
    let site = tools.join("site");
    let dist = site.join(format!("mlir_aie-{}.dist-info", under.mlir_aie));
    std::fs::create_dir_all(&dist).unwrap();
    std::fs::write(
        dist.join("METADATA"),
        format!(
            "Metadata-Version: 2.1\nName: mlir-aie\nVersion: {}\n",
            under.mlir_aie
        ),
    )
    .unwrap();
    let peano_dir = tools.join("peano");
    std::fs::create_dir_all(peano_dir.join("bin")).unwrap();
    let clang = peano_dir.join("bin/clang");
    std::fs::write(
        &clang,
        format!(
            "#!/bin/sh\necho 'clang version 21.0.0 (https://github.com/Xilinx/llvm-aie {})'\n",
            under.revision
        ),
    )
    .unwrap();
    std::fs::set_permissions(&clang, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::copy(under.llc, peano_dir.join("bin/llc")).unwrap();
    script(
        dir,
        "poot-aie-link",
        &format!(
            r#"case "$1" in --version|--platforms) PYTHONPATH='{}' PEANO_INSTALL_DIR='{}' exec python3 '{}' "$1";; esac
echo link >> '{}'
while [ $# -gt 0 ]; do case "$1" in --xclbin) x="$2";; --insts) i="$2";; esac; shift; done
printf 'xclbin2\0payload' > "$x"; printf 'IIII' > "$i""#,
            site.display(),
            peano_dir.display(),
            driver.display(),
            ran.display()
        ),
    )
}

/// POOT-1693: the compiler runs only the link driver it was built with. Three drivers: this checkout's
/// `aie-link/poot-aie-link.py`, answering `--version` itself; that script with one comment line more, as another
/// checkout may hold it; and one that states a number, as the driver did before it stated its content. The
/// first links. Each of the others is a typed refusal naming the binary's revision and the driver's, before
/// Peano compiles a core or the driver links: into an empty cache, and into one that already holds the entry a
/// binary with no check would have published under that driver's own key (the key names the driver, so the
/// entry this checkout's driver cached is never served to another).
///
/// Mutations: drop the `driver::check_revision` call in `resolve_aie_tools`: the other checkout's driver links
/// and the row fails on its `Ok`. Move the call into `compile_aie`'s build closure, after the cache read: the
/// entry already under the driver's key is served and the row fails on `Ok(false)`.
#[test]
fn a_link_driver_of_another_revision_is_refused_before_anything_is_built_or_served() {
    let dir = scratch("driver-revision");
    let (body, abi) = generated(6, &[2, 3]);
    let recipe = single_tile_recipe(AieTargetId::Xdna2, &abi);
    // Every core compile and every link appends a line here.
    let ran = dir.join("ran");
    let runs = || std::fs::read_to_string(&ran).unwrap_or_default();
    let logged_peano = logged_peano(&dir, &ran);
    let compile = |iron: String, cache: &str| {
        let cache = KernelCache::at(dir.join(cache), CodegenTarget::AieCore);
        let compiled = compile_aie(
            &[(&body).into()],
            &recipe,
            &toolchain(Some(logged_peano.clone()), Some(iron)),
            &cache,
            LIMIT,
        );
        (compiled, cache)
    };

    let own = poot_test_util::manifest_dir().join("aie-link/poot-aie-link.py");
    let own_source = std::fs::read(&own).unwrap();
    let mut other_source = own_source.clone();
    other_source.extend_from_slice(b"# another checkout's driver\n");
    let other = dir.join("poot-aie-link.py");
    std::fs::write(&other, &other_source).unwrap();
    let revision = |source: &[u8]| format!("{:016x}", poot_runtime_common::fnv1a_bytes(source));
    let (built_for, other_revision) = (revision(&own_source), revision(&other_source));
    assert_ne!(built_for, other_revision);

    let (linked, _) = compile(
        wrapped_driver(&dir, &own, &ran, Under::pinned(&logged_peano)),
        "cache-own",
    );
    let linked = linked.expect("this checkout's own driver links");
    assert!(linked.built, "an empty cache builds");
    assert_eq!(runs(), "compile\nlink\n");

    // What a binary with no check leaves behind after linking through `driver`: an artifact under the key that
    // names that driver, recording it as its toolchain.
    let seed_unchecked_entry = |driver: &str, cache: &str| {
        let tool = |path: &str| {
            let output = std::process::Command::new(path)
                .arg("--version")
                .output()
                .unwrap();
            AieToolIdentity {
                path: path.to_owned(),
                version: String::from_utf8(output.stdout)
                    .unwrap()
                    .lines()
                    .next()
                    .unwrap()
                    .to_owned(),
                content: poot_runtime_common::fnv1a_bytes(&std::fs::read(path).unwrap()),
            }
        };
        let tools = AieTools {
            peano: tool(&logged_peano),
            iron: tool(driver),
        };
        let recorded = format!(
            "peano={}@{:016x};iron={}@{:016x}",
            tools.peano.version, tools.peano.content, tools.iron.version, tools.iron.content
        );
        let artifact = AieLinkedArtifact::new(
            linked.artifact.xclbin().to_vec(),
            linked.artifact.instructions().to_vec(),
            linked.artifact.entry(),
            linked.artifact.abi().clone(),
            AieTargetId::Xdna2,
            &recorded,
            linked.artifact.tile_local_bytes(),
        )
        .unwrap();
        let key = AieIdentity::new(&[(&body).into()], &recipe, &tools)
            .unwrap()
            .cache_key();
        KernelCache::at(dir.join(cache), CodegenTarget::AieCore)
            .load_or_build(&key, LIMIT, || {
                Ok::<_, AieCompileError>(encode_bundle(&artifact))
            })
            .unwrap();
    };

    let numbered = script(
        &dir,
        "numbered-driver",
        r#"case "$1" in --version) echo "poot-aie-link 4; mlir-aie 1.4.2; peano clang version 21.0.0"; exit 0;; --platforms) echo npu2; exit 0;; esac
exit 1"#,
    );
    for (name, driver, stated) in [
        (
            "other-checkout",
            wrapped_driver(&dir, &other, &ran, Under::pinned(&logged_peano)),
            other_revision.as_str(),
        ),
        ("numbered", numbered, "4"),
    ] {
        for seeded in [false, true] {
            let cache_name = format!("cache-{name}-{seeded}");
            if seeded {
                seed_unchecked_entry(&driver, &cache_name);
            }
            let (compiled, cache) = compile(driver.clone(), &cache_name);
            let error = compiled.map(|c| c.built).expect_err(name);
            let AieCompileError::LinkDriverRevision {
                driver: named,
                built_with,
                version_line,
            } = &error
            else {
                panic!("{name}: expected the driver-revision refusal, got {error:?}");
            };
            assert_eq!(
                (named, built_with),
                (&driver, &built_for),
                "{name}: the refusal names the driver and the binary's revision"
            );
            assert!(
                version_line.starts_with(&format!("poot-aie-link {stated}; ")),
                "{name}: {version_line}"
            );
            let message = error.to_string();
            assert!(
                message.contains(&built_for) && message.contains(version_line.as_str()),
                "{name}: the message names both revisions: {message}"
            );
            assert_eq!(runs(), "compile\nlink\n", "{name}: nothing ran");
            if !seeded {
                assert_nothing_published(&cache);
            }
        }
    }
}

/// POOT-1738 F1: `compile_aie` must never reuse a process-global cached `AieTools` across calls when a
/// wrapper script at `$POOT_AIE_IRON` delegates to an underlying `poot-aie-link.py` that changed on disk
/// (leaving the wrapper's path, length, and mtime untouched).
///
/// Mutation: memoize `resolve_aie_tools` in a process-global map keyed by `(path, len, modified)` of the
/// wrapper; the second `compile_aie` returns `Ok` and this row goes red.
#[test]
fn rewriting_a_delegated_driver_script_between_compiles_is_refused_immediately() {
    let dir = scratch("delegated-driver-rewrite");
    let (body, abi) = generated(6, &[2, 3]);
    let recipe = single_tile_recipe(AieTargetId::Xdna2, &abi);
    let ran = dir.join("ran");
    let logged_peano = logged_peano(&dir, &ran);

    let own = poot_test_util::manifest_dir().join("aie-link/poot-aie-link.py");
    let own_source = std::fs::read(&own).unwrap();
    let driver_py = dir.join("poot-aie-link.py");
    std::fs::write(&driver_py, &own_source).unwrap();

    // The wrapper delegates `--version` and `--platforms` to `driver_py`. The wrapper file itself is never
    // modified after creation, so its `(path, len, mtime)` is identical on both calls.
    let wrapper = wrapped_driver(&dir, &driver_py, &ran, Under::pinned(&logged_peano));
    let tc = toolchain(Some(logged_peano), Some(wrapper.clone()));
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);

    let first = compile_aie(&[(&body).into()], &recipe, &tc, &cache, LIMIT)
        .expect("matching delegated driver links");
    assert!(first.built);

    // Mutate the delegated Python driver in place while keeping the wrapper untouched.
    let mut edited = own_source;
    edited.extend_from_slice(b"# mutated between calls\n");
    std::fs::write(&driver_py, &edited).unwrap();

    let error = compile_aie(&[(&body).into()], &recipe, &tc, &cache, LIMIT)
        .expect_err("mutated delegated driver must be refused without stale tool memoization");
    assert!(
        matches!(
            error,
            AieCompileError::LinkDriverRevision { ref driver, .. } if driver == &wrapper
        ),
        "expected LinkDriverRevision for {wrapper}, got {error:?}"
    );
}

/// The stand-in Peano under `dir` that appends `compile` to `ran` for every call but `--version`.
fn logged_peano(dir: &Path, ran: &Path) -> String {
    let llc = peano(dir, "aie2p");
    script(
        dir,
        "logged-peano",
        &format!(
            r#"case "$1" in --version) ;; *) echo compile >> '{}';; esac
exec '{llc}' "$@""#,
            ran.display()
        ),
    )
}

/// A compile that [`under_other_tools`] saw refused.
struct Refused {
    error: AieCompileError,
    /// What `$POOT_AIE_IRON` named.
    driver: String,
    /// What `$POOT_AIE_LLC` named.
    llc: String,
}

/// Compile with the logged stand-in Peano at `$POOT_AIE_LLC` and, at `$POOT_AIE_IRON`, this checkout's own link
/// driver run over mlir-aie `mlir_aie` and a Peano of `revision` whose `llc` holds `$POOT_AIE_LLC`'s bytes then
/// `appended`. The compile is refused with nothing compiled, linked or published.
fn under_other_tools(name: &str, mlir_aie: &str, revision: &str, appended: &[u8]) -> Refused {
    let dir = scratch(name);
    let (body, abi) = generated(6, &[2, 3]);
    let ran = dir.join("ran");
    let llc = logged_peano(&dir, &ran);
    let theirs = dir.join("the-drivers-llc");
    let mut bytes = std::fs::read(&llc).unwrap();
    bytes.extend_from_slice(appended);
    std::fs::write(&theirs, bytes).unwrap();
    let own = poot_test_util::manifest_dir().join("aie-link/poot-aie-link.py");
    let under = Under {
        mlir_aie,
        revision,
        llc: theirs.to_str().unwrap(),
    };
    let driver = wrapped_driver(&dir, &own, &ran, under);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &toolchain(Some(llc.clone()), Some(driver.clone())),
        &cache,
        LIMIT,
    )
    .map(|compiled| compiled.built)
    .expect_err(name);
    assert_eq!(
        std::fs::read_to_string(&ran).unwrap_or_default(),
        "",
        "{name}: nothing was compiled or linked"
    );
    assert_nothing_published(&cache);
    Refused { error, driver, llc }
}

/// The refusal of a driver that runs `tool` as `stated`.
fn assert_unpinned(refused: &Refused, tool: AiePinnedTool, key: &str, stated: &str) {
    let AieCompileError::UnpinnedTool {
        driver,
        tool: named,
        pinned,
        stated: said,
    } = &refused.error
    else {
        panic!(
            "expected the pinned-tool refusal of {tool}, got {:?}",
            refused.error
        );
    };
    assert_eq!(
        (driver, *named, *pinned, said.as_str()),
        (&refused.driver, tool, aie_pin(key), stated)
    );
    let message = refused.error.to_string();
    assert!(
        message.contains(&format!("{tool} {stated}")) && message.contains(aie_pin(key)),
        "the message names the tool, what the driver runs and the pin: {message}"
    );
}

/// POOT-1700: a link driver that is this checkout's own but runs another mlir-aie release than the pinned one is
/// refused by name before anything is compiled.
///
/// Mutation (observed red): drop `AiePinnedTool::MlirAie` from `pin::check_tools`: the compile links.
#[test]
fn another_mlir_aie_release_is_refused_before_anything_is_compiled() {
    let refused = under_other_tools("other-mlir-aie", "0.0.1", aie_pin("peano"), b"");
    assert_unpinned(&refused, AiePinnedTool::MlirAie, "mlir-aie", "0.0.1");
}

/// POOT-1700: the same for another Peano revision.
///
/// Mutation (observed red): drop `AiePinnedTool::Peano` from `pin::check_tools`: the compile links.
#[test]
fn another_peano_revision_is_refused_before_anything_is_compiled() {
    let other = "0123456789abcdef0123456789abcdef01234567";
    let refused = under_other_tools("other-peano", aie_pin("mlir-aie"), other, b"");
    assert_unpinned(&refused, AiePinnedTool::Peano, "peano", other);
}

/// POOT-1700: a `$POOT_AIE_LLC` that is not byte for byte the `llc` of the driver's Peano is refused by name
/// before anything is compiled, though the driver runs the pinned versions.
///
/// Mutation (observed red): drop the `llc` comparison of `pin::check_tools`: the compile links.
#[test]
fn an_llc_that_is_not_the_drivers_peanos_is_refused_before_anything_is_compiled() {
    let refused = under_other_tools(
        "other-llc",
        aie_pin("mlir-aie"),
        aie_pin("peano"),
        b"# another llc\n",
    );
    let AieCompileError::UnpinnedLlc {
        llc,
        content,
        driver,
        stated,
    } = &refused.error
    else {
        panic!("expected the llc refusal, got {:?}", refused.error);
    };
    let hash = |bytes: &[u8]| format!("{:016x}", poot_runtime_common::fnv1a_bytes(bytes));
    let mine = std::fs::read(&refused.llc).unwrap();
    let theirs = [mine.as_slice(), b"# another llc\n"].concat();
    assert_eq!(
        (llc, content, driver, stated),
        (&refused.llc, &hash(&mine), &refused.driver, &hash(&theirs))
    );
    let message = refused.error.to_string();
    assert!(
        message.contains("$POOT_AIE_LLC") && message.contains(&refused.llc),
        "the message names the llc: {message}"
    );
}

/// A link that fails after its first output (or writes garbage, or no second output) leaves no cache entry,
/// no scratch and no handle: the bundle is validated whole before one atomic publish.
#[test]
fn a_failed_link_leaves_no_half_published_bundle() {
    let dir = scratch("halflink");
    let (body, abi) = generated(6, &[2, 3]);
    let peano = peano(&dir, "aie2p");
    for (name, mode) in [
        ("fails", Iron::FailsAfterFirstOutput),
        ("no-insts", Iron::WritesNoInstructions),
        ("garbage", Iron::WritesGarbage),
    ] {
        let tc = toolchain(Some(peano.clone()), Some(iron(&dir, &peano, "npu2", mode)));
        let cache = KernelCache::at(dir.join(format!("cache-{name}")), CodegenTarget::AieCore);
        let error = compile_aie(
            &[(&body).into()],
            &single_tile_recipe(AieTargetId::Xdna2, &abi),
            &tc,
            &cache,
            LIMIT,
        )
        .map(|_| ())
        .unwrap_err();
        match (name, &error) {
            (
                "fails",
                AieCompileError::Tool {
                    stage: AieStage::Iron,
                    stderr,
                    ..
                },
            ) => {
                assert!(
                    stderr.contains("boom"),
                    "the driver's stderr is the cause: {stderr:?}"
                );
            }
            (
                "no-insts",
                AieCompileError::LinkOutput {
                    output: "instruction stream",
                },
            ) => {}
            ("garbage", AieCompileError::Artifact(AieArtifactError::XclbinMagic)) => {}
            other => panic!("unexpected cause for {name}: {other:?}"),
        }
        assert_nothing_published(&cache);
    }
}

/// With both tools present the pipeline publishes one validated entry; a second request for the same
/// schema is a verified hit (`built == false`), and a different shape is a different entry.
#[test]
fn a_linked_artifact_is_published_once_and_served_by_identity() {
    let dir = scratch("publish");
    let tc = stand_ins(&dir, "npu2", Iron::Links);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let (body, abi) = generated(6, &[2, 3]);
    let first = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap();
    assert!(first.built);
    assert_eq!(entries(cache.dir().unwrap()).len(), 1);
    let second = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap();
    assert!(!second.built, "an unchanged schema is a cache hit");
    assert_eq!(second.artifact, first.artifact);

    let (body_t, abi_t) = generated(6, &[3, 2]);
    let other = compile_aie(
        &[(&body_t).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi_t),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap();
    assert!(
        other.built,
        "equal element count, different dimensions: a different artifact"
    );
    assert_eq!(entries(cache.dir().unwrap()).len(), 2);
    assert_eq!(other.artifact.abi().bindings()[0].dims(), &[3, 2]);
}

/// The one row only a real toolchain can answer (SC-002): Peano compiles the ordinary sequential body and
/// the IRON driver links it, and the ordinary handle carries the artifact. Ignored, not skipped: a box
/// without `POOT_AIE_LLC` and `POOT_AIE_IRON` reports it as ignored and the row stays unverified. Run it with
/// `nix develop .#npu`, by exact name and `--run-ignored ignored-only`.
#[test]
#[ignore = "needs a real Peano llc (POOT_AIE_LLC) and the IRON link driver (POOT_AIE_IRON); unverified without them"]
fn a_real_peano_and_iron_toolchain_links_a_loadable_artifact() {
    let tc = Toolchain::from_env();
    let cache = KernelCache::at(scratch("real").join("cache"), CodegenTarget::AieCore);
    let (body, abi) = generated(6, &[2, 3]);
    let compiled = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap_or_else(|e| panic!("real AIE compile failed: {e}"));
    let handle = aie_kernel_handle(compiled.artifact);
    assert_eq!(handle.args().len(), 3);
}

/// POOT-1700, against the real tools: the pinned link driver beside an `llc` that is not its Peano's, here a
/// copy of that very `llc` with one byte appended, which still runs and lists `aie2p`. The refusal names it.
/// Run as the row above.
///
/// Mutation (observed red): drop the `llc` comparison of `pin::check_tools`: the copy compiles and links.
#[test]
#[ignore = "needs a real Peano llc (POOT_AIE_LLC) and the IRON link driver (POOT_AIE_IRON); unverified without them"]
fn a_real_driver_refuses_an_llc_that_is_not_its_peanos() {
    let real = Toolchain::from_env();
    let iron = real.aie_iron().expect("POOT_AIE_IRON").to_owned();
    let dir = scratch("real-llc");
    let copy = dir.join("llc");
    let mut bytes = std::fs::read(real.aie_llc().expect("POOT_AIE_LLC")).unwrap();
    bytes.push(0);
    std::fs::write(&copy, bytes).unwrap();
    std::fs::set_permissions(&copy, std::fs::Permissions::from_mode(0o755)).unwrap();
    let copy = copy.to_str().unwrap().to_owned();
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let (body, abi) = generated(6, &[2, 3]);
    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &toolchain(Some(copy.clone()), Some(iron)),
        &cache,
        LIMIT,
    )
    .map(|compiled| compiled.built)
    .expect_err("a changed llc");
    assert!(
        matches!(&error, AieCompileError::UnpinnedLlc { llc, .. } if *llc == copy),
        "got {error:?}"
    );
    assert_nothing_published(&cache);
}

/// A binding whose storage is not its element's own dense buffer cannot enter an ABI: the serialized form
/// records only the element, so a non-canonical logical dtype (here I8 carried in I32 words) would
/// round-trip as a different ABI. Mutation: relax the exact-storage comparison in `AieBinding::new`; the
/// I8-in-I32 binding is admitted and `Storage` is not returned.
#[test]
fn a_non_canonical_logical_dtype_is_refused_not_silently_rewritten() {
    let i8_words = BufferStorage::dense(ElementKind::I32, LogicalDType::I8);
    assert_eq!(
        AieBinding::new(0, i8_words, ArgAccess::Read, &[4], 4),
        Err(AieArtifactError::Storage {
            index: 0,
            storage: i8_words
        })
    );
    // The canonical I32 binding round-trips with its storage intact.
    let dir = scratch("dtype");
    let (_, artifact) = linked(&dir, 4, &[4]);
    let abi = AieShapeAbi::new(vec![
        AieBinding::new(0, BufferStorage::i32(), ArgAccess::Read, &[4], 4).unwrap(),
        AieBinding::new(1, BufferStorage::f32(), ArgAccess::Write, &[4], 4).unwrap(),
    ])
    .unwrap();
    let with_i32 = AieLinkedArtifact::new(
        artifact.xclbin().to_vec(),
        artifact.instructions().to_vec(),
        artifact.entry(),
        abi,
        AieTargetId::Xdna2,
        artifact.toolchain(),
        0,
    )
    .unwrap();
    let round = decode_bundle(&encode_bundle(&with_i32), AieTargetId::Xdna2).unwrap();
    assert_eq!(round, with_i32);
    assert_eq!(round.abi().bindings()[0].storage(), BufferStorage::i32());
}

/// A cache entry under this request's identity that describes another shape (a stale file, or a 64-bit
/// digest collision) is refused with a typed cause, never returned. Mutation: delete the post-load ABI
/// comparison in `compile_aie`; the stale entry is served and the `StaleEntry` assertion fails.
#[test]
fn a_stale_cache_entry_for_another_shape_is_refused() {
    let dir = scratch("stale");
    let tc = stand_ins(&dir, "npu2", Iron::Links);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let (body, abi) = generated(6, &[2, 3]);
    let first = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .unwrap();

    // The artifact of a different shape, planted under the [2,3] request's key.
    let (_, other_abi) = generated(6, &[3, 2]);
    let other = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &other_abi),
        &tc,
        &KernelCache::at(dir.join("other"), CodegenTarget::AieCore),
        LIMIT,
    )
    .unwrap();
    poot_codegen::test_support::plant_entry(
        &cache,
        &first.identity.cache_key(),
        &encode_bundle(&other.artifact),
    )
    .unwrap();

    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        matches!(
            error,
            AieCompileError::StaleEntry {
                property: "shape ABI"
            }
        ),
        "got {error:?}"
    );
}

/// A core object that does not name the body's symbol, or a body with no symbol to name, is a typed
/// `CoreObject` refusal and publishes nothing. Mutation: drop the `is_empty()` guard in
/// `build_object_plan`; the body compiles under the symbol its fingerprint alone names and the object is
/// accepted.
#[test]
fn a_body_with_no_symbol_is_a_typed_core_object_error() {
    let dir = scratch("emptysym");
    let tc = stand_ins(&dir, "npu2", Iron::Links);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let (mut body, abi) = generated(6, &[2, 3]);
    body.name.clear();
    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        matches!(&error, AieCompileError::CoreObject { symbol } if symbol.is_empty()),
        "got {error:?}"
    );
    assert_nothing_published(&cache);
}

/// A body that can trap is refused with the typed `Trap` cause, and nothing is published: the AIE ABI has no
/// error word, so a failed bounds check could not be reported (POOT-1120). This is what happened to the
/// MIR-imported sequential kernels (`pootc`'s former `*_lowers_to_aie2p` rows): rustc's slice indexing
/// leaves an `Assert`, which imports as a `Trap`, and the typed schedule takes only trap-free bodies such
/// as the generator's. Mutation: delete the `has_trap()` guard when validating a tile body; the compile links and
/// the `Trap` assertion fails.
#[test]
fn a_body_that_can_trap_is_refused_before_any_tool_runs_a_link() {
    let dir = scratch("trap");
    let tc = stand_ins(&dir, "npu2", Iron::Links);
    let cache = KernelCache::at(dir.join("cache"), CodegenTarget::AieCore);
    let (mut body, abi) = generated(6, &[2, 3]);
    let last = body.blocks.last_mut().unwrap();
    last.terminator = poot_kernel_ir::Terminator::Trap { code: 1 };
    assert!(body.has_trap());
    let error = compile_aie(
        &[(&body).into()],
        &single_tile_recipe(AieTargetId::Xdna2, &abi),
        &tc,
        &cache,
        LIMIT,
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        matches!(
            error,
            AieCompileError::Abi(AieAbiMismatch::Trap { tile: 0 })
        ),
        "got {error:?}"
    );
    assert_nothing_published(&cache);
}

/// POOT-1663 SC-002: the data movers transfer whole 4-byte units, two BF16 elements each, so a BF16 binding
/// with an odd innermost extent is a typed refusal when the ABI is built, before any tool runs: an even total
/// does not save it, and a scalar's one element is odd.
///
/// Mutation: drop the innermost-extent check in `AieBinding::new`; the `[4, 3]` and scalar rows return `Ok`.
#[test]
fn a_bf16_binding_with_an_odd_innermost_extent_is_refused_before_linking() {
    let new = |dims: &[u64]| AieBinding::new(1, BufferStorage::bf16(), ArgAccess::Read, dims, 1);
    for (dims, extent) in [(&[4u64, 3][..], 3), (&[3][..], 3), (&[][..], 1)] {
        assert_eq!(
            new(dims),
            Err(AieArtifactError::Granularity {
                index: 1,
                element: AieElement::Bf16,
                extent,
            }),
            "{dims:?}"
        );
    }
    for dims in [&[3u64, 4][..], &[2][..]] {
        assert_eq!(new(dims).unwrap().element(), AieElement::Bf16, "{dims:?}");
    }
    // A four-byte element is a whole transfer unit: any extent of it moves.
    for storage in [BufferStorage::f32(), BufferStorage::i32()] {
        assert!(AieBinding::new(0, storage, ArgAccess::Read, &[4, 3], 12).is_ok());
    }
}

/// POOT-1663 SC-002: a recipe moves BF16 in whole transfer units too. A shim window whose rows, row stride,
/// offset or innermost stride split a unit is refused although the binding it moves is admitted, and so is a
/// FIFO between two tiles, which has no window, whose buffers hold an odd number of elements.
///
/// Mutation: drop the `moves_whole_units` check in `AieLinkRecipe::new`; the window rows are admitted or
/// refused for another reason. Mutation: drop its check of the FIFO's own element count; the tile-to-tile row
/// is admitted.
#[test]
fn a_bf16_recipe_that_splits_a_transfer_unit_is_refused() {
    use poot_npu::{AieFifo, AieTile, DmaWindow, FifoEnd};
    use poot_npu_artifacts::RecipeFault;

    let binding = |i, access, dims: &[u64]| {
        AieBinding::new(i, BufferStorage::bf16(), access, dims, 12).unwrap()
    };
    let abi = AieShapeAbi::new(vec![
        binding(0, ArgAccess::Read, &[2, 6]),
        binding(1, ArgAccess::Write, &[12]),
    ])
    .unwrap();
    let fifo = |producer, consumers, elements, per_run| AieFifo {
        producer,
        consumers,
        depth: AieLinkRecipe::FIFO_DEPTH,
        elements,
        per_run,
        element: AieElement::Bf16,
    };
    let tile = |tile, port| FifoEnd::Tile { tile, port };
    let drain = FifoEnd::Host {
        binding: 1,
        window: DmaWindow::whole(12),
    };
    // One tile that copies binding 0, filled through `window`, into binding 1.
    let filled = |offset, sizes, strides| {
        let fill = FifoEnd::Host {
            binding: 0,
            window: DmaWindow {
                offset,
                sizes,
                strides,
            },
        };
        let elements = sizes.iter().product();
        AieLinkRecipe::new(
            AieTargetId::Xdna2,
            abi.clone(),
            vec![AieTile {
                ports: vec![0, 1],
                steps: 1,
                scratch: Vec::new(),
            }],
            vec![
                fifo(fill, vec![tile(0, 0)], elements, 1),
                fifo(tile(0, 1), vec![drain], 12, 1),
            ],
        )
    };
    let refused = |fifo| {
        Err(AieAbiMismatch::Recipe(RecipeFault::Granularity {
            fifo,
            element: AieElement::Bf16,
        }))
    };
    assert!(filled(0, [1, 1, 2, 6], [0, 0, 6, 1]).is_ok(), "control");
    for (what, offset, sizes, strides) in [
        ("rows of three", 0, [1, 1, 4, 3], [0, 0, 3, 1]),
        ("an odd row stride", 0, [1, 1, 2, 4], [0, 0, 5, 1]),
        ("an odd offset", 1, [1, 1, 1, 10], [0, 0, 0, 1]),
        ("a strided innermost loop", 0, [1, 1, 1, 6], [0, 0, 0, 2]),
    ] {
        assert_eq!(filled(offset, sizes, strides), refused(0), "{what}");
    }
    // Tile 0 hands tile 1 three elements a buffer: no window, so only the buffer's own count shows it.
    let linked = AieLinkRecipe::new(
        AieTargetId::Xdna2,
        abi.clone(),
        vec![
            AieTile {
                ports: vec![0, 1],
                steps: 1,
                scratch: Vec::new(),
            },
            AieTile {
                ports: vec![1, 2],
                steps: 1,
                scratch: Vec::new(),
            },
        ],
        vec![
            fifo(
                FifoEnd::Host {
                    binding: 0,
                    window: DmaWindow::whole(12),
                },
                vec![tile(0, 0)],
                12,
                1,
            ),
            fifo(tile(0, 1), vec![tile(1, 0)], 3, 1),
            fifo(tile(1, 1), vec![drain], 12, 1),
        ],
    );
    assert_eq!(linked, refused(1));
}

/// POOT-1663 SC-002: a BF16 binding is stored as BF16 end to end on the host side: it lays out in a BF16
/// arena of its own, at an offset counted in BF16 elements, and the cached bundle reads back as the same ABI.
///
/// Mutation: encode `AieElement::Bf16` with the I32 tag in `encode_bundle`; the bundle reads back with I32
/// bindings. Mutation: key the arenas by access alone in `AieShapeAbi::new`; the layout assertion fails.
#[test]
fn bf16_bindings_lay_out_in_their_own_arenas_and_survive_the_bundle() {
    let binding = |i, storage, access| AieBinding::new(i, storage, access, &[3, 4], 12).unwrap();
    let abi = AieShapeAbi::new(vec![
        binding(0, BufferStorage::bf16(), ArgAccess::Read),
        binding(1, BufferStorage::f32(), ArgAccess::Read),
        binding(2, BufferStorage::bf16(), ArgAccess::Read),
        binding(3, BufferStorage::bf16(), ArgAccess::Write),
    ])
    .unwrap();
    let arenas: Vec<_> = abi
        .arenas()
        .iter()
        .map(|a| (a.access(), a.element(), a.elements()))
        .collect();
    assert_eq!(
        arenas,
        [
            (ArgAccess::Read, AieElement::F32, 12),
            (ArgAccess::Read, AieElement::Bf16, 24),
            (ArgAccess::Write, AieElement::Bf16, 12),
        ]
    );
    let places: Vec<_> = abi
        .bindings()
        .iter()
        .map(|b| (b.arena(), b.offset()))
        .collect();
    assert_eq!(places, [(1, 0), (0, 0), (1, 12), (2, 0)]);
    let artifact = AieLinkedArtifact::new(
        b"xclbin2\0payload".to_vec(),
        b"IIII".to_vec(),
        "MLIR_AIE",
        abi,
        AieTargetId::Xdna2,
        "tc",
        0,
    )
    .unwrap();
    let round = decode_bundle(&encode_bundle(&artifact), AieTargetId::Xdna2).unwrap();
    assert_eq!(round, artifact);
    assert_eq!(round.abi().bindings()[2].storage(), BufferStorage::bf16());
}
