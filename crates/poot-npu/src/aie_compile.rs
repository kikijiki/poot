//! AIE compilation: the sequential `Body`s of one region to Peano core objects, a typed link recipe that
//! places them on compute tiles, and one loadable xclbin/instruction artifact (POOT-664, spec 1002,
//! POOT-1160).
//!
//! ```text
//! Bodies + AieLinkRecipe --check_tile--> Peano (one object per distinct Body) --stack check--> IRON
//!     --> AieLinkedArtifact
//! ```
//!
//! A region is a set of planned equations that run in one hardware context. Each equation's `Body` is a
//! tile program: one compute tile runs it once. An equation too large for one tile's memory is cut instead
//! (a contraction, POOT-1283): several tiles each run a part of it, and a tile streams its operands in
//! steps, running a first body once and a carried body for every later step. Every value the region touches is one object FIFO: a value
//! the region reads from the host streams in, a value the region returns streams out, and a value that only
//! other equations of the region read moves tile to tile and never reaches host memory. The recipe says
//! which tile reads and writes which FIFO; it is data, not a script. The host side of the artifact is the
//! recipe's [`AieShapeAbi`]: a handful of host arenas, each region value at a fixed offset inside one.
//!
//! The core objects are intermediates, never runnable modules. The linked artifact is the only thing
//! [`crate::aie_kernel_handle`] wraps, and the runtime (POOT-641) only loads it: it neither runs IRON nor
//! recognizes graphs.
//!
//! # Identity and publication
//!
//! Two canonical, length-tagged texts name an artifact ([`AieIdentity`]): the core objects' (every tile's
//! whole verified Body, target, numerical contract, core ABI revision and prologue, codegen source and the
//! Peano build)
//! and the link's (the core digest of every tile in tile order, the recipe with its wiring, every binding's
//! storage, dimensions, access and arena offset, the platform, the IRON build, flags, instruction format
//! and finalization policy). A shape, layout, wiring, placement order or tool change names a different
//! cache entry. Both tools are resolved and checked before any scratch exists, they work in a private
//! directory outside the cache ([`WorkDir`]), and the bundle is published as one cache entry after both link
//! outputs were read and validated, so a failure at any stage leaves no entry.
//!
//! # The IRON link driver protocol
//!
//! `$POOT_AIE_IRON` names an executable (the compiler does not embed Python):
//!
//! ```text
//! POOT_AIE_IRON --version     first stdout line: `poot-aie-link <driver revision>; mlir-aie <release>;
//!                             peano <revision>; llc <content>`, on one line
//! POOT_AIE_IRON --platforms   the platform names it can link for, one per line
//! POOT_AIE_IRON link --platform <name> --objects <dir> --recipe <recipe.txt> \
//!                    --xclbin <out> --insts <out>
//! ```
//!
//! The recipe file is [`AieLinkRecipe::canonical`] followed by one `object` line per tile naming that
//! tile's core object file inside `<dir>` and its entry symbol, and one `carried` line naming the object of
//! the later steps for a tile of several. Success is exit status 0 with both outputs
//! written.
//!
//! The compiler runs one driver, the one whose source it was built with: a driver whose version line states
//! another revision, or none, is [`AieCompileError::LinkDriverRevision`] before anything is compiled, linked
//! or served from the cache (`driver`, POOT-1693).
//!
//! The tools under the driver are held to `aie-toolchain.pin` at the same point: another mlir-aie release or
//! Peano revision than the pinned one is [`AieCompileError::UnpinnedTool`], and a `$POOT_AIE_LLC` that is not
//! byte for byte the `llc` of the driver's Peano is [`AieCompileError::UnpinnedLlc`]. The pin names versions,
//! not content, so a repackaged mlir-aie that reports the same version passes (`pin`, POOT-1700).
//!
//! The one implementation is `aie-link/poot-aie-link.py` (POOT-1118, POOT-1160): it builds the IRON program
//! the recipe describes, one worker per tile and one object FIFO per value, and links it with mlir-aie's
//! `aiecc`. The flake's `npu` devshell (`nix develop .#npu`) exports `POOT_AIE_IRON` as the wrapper of it
//! and `POOT_AIE_LLC` as the pinned Peano `llc`; anywhere else the variables are unset and the compile is
//! the typed [`AieCompileError::ToolchainMissing`]. The model-free tests exercise this orchestration
//! against scripted drivers, which prove the protocol handling and typed failures, not machine code; the
//! ignored `a_real_peano_and_iron_toolchain_links_a_loadable_artifact` row runs the real pair.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex};

use crate::aie_bundle::{decode_bundle, encode_bundle};
use crate::aie_recipe::{AieLinkRecipe, canonical_field};
use poot_codegen::{
    AIE_CORE_PROLOGUE, ArtifactTooLarge, CodegenError, CodegenTarget, EmitError, KernelCache,
    KernelId, KernelKey, Toolchain, WorkDir, codegen_source_hash, compile_with, try_arg_schema,
};
use poot_kernel_ir::Body;
use poot_npu_artifacts::{AieAbiMismatch, AieArtifactError, AieLinkedArtifact};
use poot_target::AieTargetId;

mod driver;
mod pin;
mod stack;
#[cfg(any(test, feature = "test-support"))]
pub(crate) use driver::revision_built_with;
pub use pin::AiePinnedTool;
#[cfg(any(test, feature = "test-support"))]
pub(crate) use pin::{AIE_TOOLCHAIN_PIN, pin_value};
pub(crate) use stack::CORE_STACK_BYTES;
use stack::check_core_stack;

/// What one tile of a region runs: its first-step body, an optional middle-step (`carried`) body, and an
/// optional final-step (`last`) body. Every body of one tile takes the same parameters.
#[derive(Clone, Copy, Debug)]
pub struct AieTileProgram<'a> {
    /// The body of the first step (of the only step, for a tile that runs one).
    pub body: &'a Body,
    /// The body of every middle step (`1 .. steps - 1` when `last` is `Some`, or `1 .. steps` when `last` is
    /// `None`) when it differs from `body`; `None` when those steps run `body` (or when there are none). Always
    /// `None` when [`crate::AieTile::steps`] is one, or two with a `last` body.
    pub carried: Option<&'a Body>,
    /// The body of the final step (`steps - 1`) when it differs from `body` / `carried` (for example,
    /// accumulating into an `F32` tile-local scratch buffer and narrowing once into a held `BF16` output port);
    /// `None` when the final step runs `carried` (or `body`). Always `None` when [`crate::AieTile::steps`] is one.
    pub last: Option<&'a Body>,
}

impl<'a> From<&'a Body> for AieTileProgram<'a> {
    /// A tile that runs `body` once.
    fn from(body: &'a Body) -> Self {
        Self {
            body,
            carried: None,
            last: None,
        }
    }
}

impl<'a> AieTileProgram<'a> {
    /// The program's bodies, first then carried then last.
    pub(crate) fn bodies(self) -> impl Iterator<Item = &'a Body> {
        std::iter::once(self.body)
            .chain(self.carried)
            .chain(self.last)
    }
}

/// The IR a core object is compiled from: what `compile_with` hands Peano for `body`, which carries its symbol as
/// its name.
fn emit_core(body: &Body) -> Result<String, EmitError> {
    poot_codegen::emit_llvm_ir(body, CodegenTarget::AieCore)
}

/// The 64-bit content fingerprint of a kernel `Body` (a hash of its `Debug` form): what names a body in an AIE
/// identity text.
fn body_fingerprint(body: &Body) -> u64 {
    poot_runtime_common::fnv1a_bytes(format!("{body:?}").as_bytes())
}

/// The kernel name inside every xclbin the IRON harness builds (`NPUKernel(..., kernel_name="MLIR_AIE")`).
const IRON_KERNEL_NAME: &str = "MLIR_AIE";
/// What the core computes: scalar F32 with the AIE2p unit's own rounding (not IEEE-RNE for add; see the
/// NPU notes), no fused contraction; every conversion of a float to BF16 rounds to nearest, ties to even
/// (an integer converts through F32 first, so one above 2^24 rounds twice). A matrix fragment's multiply is
/// the unit's own: bf16 products into f32 accumulators in `k` order, each add faithful and a subnormal result
/// flushed to zero. No scalar BF16 operator lowers. Part of the core identity.
const NUMERICAL_CONTRACT: &str = "f32-scalar-aie2p-v2";
/// The core object's ABI: interleaved `(ptr, u32 len)` pairs in binding order, each length in elements of a
/// buffer of F32, I32 or BF16 as stored ([`poot_target::AieElement`]), and [`AIE_CORE_PROLOGUE`] run on entry.
const CORE_ABI_REVISION: u32 = 2;

/// What every core object has whatever its body: the part of the core identity that no body names.
#[derive(Clone, Copy)]
struct CoreAbi {
    revision: u32,
    numerics: &'static str,
    prologue: &'static str,
}

/// The core ABI this compiler emits.
const CORE_ABI: CoreAbi = CoreAbi {
    revision: CORE_ABI_REVISION,
    numerics: NUMERICAL_CONTRACT,
    prologue: AIE_CORE_PROLOGUE,
};
/// The instruction stream format the driver emits.
const INSTRUCTION_FORMAT: &str = "npu-insts-v1";
/// Revision of what finalization (limits, resource accounting) requires of an artifact: 2 holds every core
/// object to its stack ([`stack`]).
const FINALIZATION_POLICY_REVISION: u32 = 2;
/// The driver's link flags that change its output.
const LINK_FLAGS: &str = "peano-no-xchesscc";

/// A stage of the AIE pipeline, for typed toolchain causes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AieStage {
    /// Peano's `llc`: the core object.
    Peano,
    /// The IRON link driver: the xclbin and instruction stream.
    Iron,
}

impl std::fmt::Display for AieStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AieStage::Peano => "Peano (core object)",
            AieStage::Iron => "IRON (link)",
        })
    }
}

/// A tile's body and the recipe do not describe the same region, or the recipe cannot be linked.
/// Why an AIE compilation produced no artifact. Every variant leaves nothing published.
#[derive(Debug, thiserror::Error)]
pub enum AieCompileError {
    /// The kernel body could not be emitted for the Peano stage.
    #[error(transparent)]
    Emit(#[from] EmitError),
    /// The body and shape ABI do not describe one kernel, or the ABI cannot be linked.
    #[error(transparent)]
    Abi(#[from] AieAbiMismatch),
    /// A required tool is not configured (`variable` unset) or not found/runnable at its configured path.
    #[error("the {stage} toolchain is unavailable: ${variable} is unset or names no runnable tool")]
    ToolchainMissing {
        /// Which stage's tool is missing.
        stage: AieStage,
        /// Name of the environment variable that should name the tool.
        variable: &'static str,
    },
    /// The configured IRON link driver is not the one this binary was built with: it can build another program
    /// than the recipe describes, which the NPU would run without a fault.
    #[error(
        "the IRON link driver {driver} is not the one this binary was built with: the binary was built with \
         driver revision {built_with}, and the driver's version line is `{version_line}`. $POOT_AIE_IRON comes \
         from the checkout the devshell was entered in: re-enter `nix develop .#npu` in the checkout that built \
         this binary, or rebuild the binary there"
    )]
    LinkDriverRevision {
        /// The driver `$POOT_AIE_IRON` names.
        driver: String,
        /// The revision of the driver this binary was built with.
        built_with: String,
        /// The first line of the driver's `--version`, which states the driver's revision.
        version_line: String,
    },
    /// The IRON link driver runs another mlir-aie release or Peano revision than the pinned one
    /// (`aie-toolchain.pin`).
    #[error(
        "the IRON link driver {driver} runs the {tool} {stated}, and this binary was built for {pinned} \
         (poot-npu's aie-toolchain.pin): re-enter `nix develop .#npu` in the checkout that built this binary, or \
         rebuild the binary there"
    )]
    UnpinnedTool {
        /// The driver `$POOT_AIE_IRON` names.
        driver: String,
        /// Which pinned tool differs.
        tool: AiePinnedTool,
        /// What the pin file names it by.
        pinned: &'static str,
        /// What the driver states, `none` if nothing.
        stated: String,
    },
    /// `$POOT_AIE_LLC` is not the `llc` of the Peano the IRON link driver runs, so nothing says it is of the
    /// pinned Peano revision.
    #[error(
        "$POOT_AIE_LLC names {llc} (content {content}), which is not the llc of the Peano the IRON link driver \
         {driver} runs (content {stated}): re-enter `nix develop .#npu`, which sets both"
    )]
    UnpinnedLlc {
        /// The `llc` `$POOT_AIE_LLC` names.
        llc: String,
        /// The hash of its bytes.
        content: String,
        /// The driver `$POOT_AIE_IRON` names.
        driver: String,
        /// The hash the driver states for its Peano's `llc`, `none` if nothing.
        stated: String,
    },
    /// The tool runs but does not support `target` (no `aie2p` backend, or no such platform).
    #[error("the {stage} toolchain does not support {target:?}")]
    ToolchainUnsupportedTarget {
        /// Which stage's tool lacks support.
        stage: AieStage,
        /// The AIE target the tool was asked to build for.
        target: AieTargetId,
    },
    /// A toolchain stage ran and exited unsuccessfully.
    #[error("{stage} failed (status {status}):\n{stderr}")]
    Tool {
        /// Which stage failed.
        stage: AieStage,
        /// The tool's exit status as the process library renders it (an exit code or the terminating signal).
        status: String,
        /// The tool's captured standard error.
        stderr: String,
    },
    /// The Peano output is not an ELF object defining the kernel symbol, with its frame sizes.
    #[error("the core object is not an ELF carrying the symbol `{symbol}` and its stack sizes")]
    CoreObject {
        /// The symbol the recipe names and the object was expected to define.
        symbol: String,
    },
    /// A core object's kernel needs more stack than the core leaves it: its frames and the deepest runtime
    /// routine it calls. A core past its stack overwrites a FIFO buffer without a fault.
    #[error(
        "the core object `{symbol}` needs {frames} bytes of stack and {runtime} more for the runtime routines \
         it calls, over the {budget} bytes a core leaves its kernel"
    )]
    CoreStack {
        /// The core object's entry symbol.
        symbol: String,
        /// The frames of the object's own functions.
        frames: u64,
        /// The deepest runtime routine it calls.
        runtime: u64,
        /// What a core leaves its kernel.
        budget: u64,
    },
    /// A core object calls a routine whose stack use nobody measured, so its stack cannot be bounded.
    #[error("the core object `{symbol}` calls `{routine}`, whose stack use is not measured")]
    CoreRoutine {
        /// The core object's entry symbol.
        symbol: String,
        /// The routine it calls.
        routine: String,
    },
    /// The IRON driver exited 0 but left one of its two output files unwritten.
    #[error("the IRON driver reported success but wrote no {output}")]
    LinkOutput {
        /// Which output is missing (the xclbin or the instruction stream).
        output: &'static str,
    },
    /// The linked bundle failed the artifact validator.
    #[error(transparent)]
    Artifact(#[from] AieArtifactError),
    /// The linked bundle exceeds the cache's artifact size limit.
    #[error(transparent)]
    TooLarge(#[from] ArtifactTooLarge),
    /// A cache entry under this identity describes a different kernel than the request (a stale or
    /// colliding entry): it is refused, never loaded.
    #[error("the cached artifact's {property} differs from the request")]
    StaleEntry {
        /// Which recorded property of the entry differs from the request.
        property: &'static str,
    },
    /// Reading, writing or publishing a file in the cache or scratch directory failed.
    #[error("io")]
    Io(#[from] std::io::Error),
}

/// A resolved tool: where it runs from, the first line of its `--version` and a hash of its bytes. The
/// path and version line alone cannot see a binary replaced under the same name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieToolIdentity {
    /// Filesystem path the tool was resolved to.
    pub path: String,
    /// First line of the tool's `--version` output.
    pub version: String,
    /// FNV-1a hash of the tool binary's bytes.
    pub content: u64,
}

/// The two tools an AIE compilation needs, resolved and checked against the target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieTools {
    /// The Peano `llc` that builds the core object.
    pub peano: AieToolIdentity,
    /// The IRON link driver that produces the xclbin and instruction stream.
    pub iron: AieToolIdentity,
}

impl AieTools {
    /// The identity text of the pair, as an artifact records it.
    fn canonical(&self) -> String {
        format!(
            "peano={}@{:016x};iron={}@{:016x}",
            self.peano.version, self.peano.content, self.iron.version, self.iron.content
        )
    }
}

/// FNV-1a of a tool's bytes, memoized per path for the process (a toolchain is not swapped under a
/// running process).
fn content_hash(path: &Path) -> std::io::Result<u64> {
    static HASHES: LazyLock<Mutex<HashMap<PathBuf, u64>>> = LazyLock::new(Mutex::default);
    let mut hashes = HASHES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&hash) = hashes.get(path) {
        return Ok(hash);
    }
    let hash = poot_runtime_common::fnv1a_bytes(&std::fs::read(path)?);
    hashes.insert(path.to_path_buf(), hash);
    Ok(hash)
}

/// Run `tool args..` and return its stdout, mapping "cannot run" to the stage's missing-toolchain cause.
fn query(
    stage: AieStage,
    variable: &'static str,
    path: &Path,
    args: &[&str],
) -> Result<String, AieCompileError> {
    let output = match Command::new(path).args(args).output() {
        Ok(output) => output,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            return Err(AieCompileError::ToolchainMissing { stage, variable });
        }
        Err(error) => return Err(error.into()),
    };
    if !output.status.success() {
        return Err(AieCompileError::Tool {
            stage,
            status: output.status.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The file the configured tool value `configured` names. A bare name is none, even of a file in the working
/// directory: `Command` searches `PATH` for it, so the program run would not be the file whose content was
/// hashed.
fn tool_file(configured: &str) -> Option<PathBuf> {
    let path = PathBuf::from(configured);
    let in_a_directory = path
        .parent()
        .is_some_and(|directory| !directory.as_os_str().is_empty());
    (in_a_directory && path.is_file()).then_some(path)
}

fn resolve_stage(
    stage: AieStage,
    variable: &'static str,
    target: AieTargetId,
    configured: Option<&str>,
    supports: impl Fn(&Path, &str) -> Result<bool, AieCompileError>,
) -> Result<AieToolIdentity, AieCompileError> {
    let missing = || AieCompileError::ToolchainMissing { stage, variable };
    // A configured tool is the path the toolchain exports (`$POOT_AIE_LLC`, `$POOT_AIE_IRON`); a value that names
    // no file is a missing toolchain.
    let path = configured.and_then(tool_file).ok_or_else(missing)?;
    let version = query(stage, variable, &path, &["--version"])?
        .lines()
        .next()
        .map(str::to_owned)
        .unwrap_or_default();
    if !supports(&path, &version)? {
        return Err(AieCompileError::ToolchainUnsupportedTarget { stage, target });
    }
    let content = content_hash(&path).map_err(|_| missing())?;
    Ok(AieToolIdentity {
        path: path.to_string_lossy().into_owned(),
        version,
        content,
    })
}

/// Resolve and check both tools `target` needs, before any scratch is written or entry published.
/// Peano must list `target`'s ISA among its backends; the IRON driver must be of the revision this binary was
/// built with, run the pinned mlir-aie and Peano with `$POOT_AIE_LLC` as that Peano's `llc` ([`pin`]), and list
/// `target`'s platform.
pub(crate) fn resolve_aie_tools(
    toolchain: &Toolchain,
    target: AieTargetId,
) -> Result<AieTools, AieCompileError> {
    let peano = resolve_stage(
        AieStage::Peano,
        "POOT_AIE_LLC",
        target,
        toolchain.aie_llc(),
        |path, _| {
            Ok(
                query(AieStage::Peano, "POOT_AIE_LLC", path, &["--version"])?
                    .contains(target.isa().march()),
            )
        },
    )?;
    let iron = resolve_stage(
        AieStage::Iron,
        "POOT_AIE_IRON",
        target,
        toolchain.aie_iron(),
        |path, version| {
            // Before anything else is asked of it: another revision's answers say nothing about this one.
            driver::check_revision(path, version)?;
            pin::check_tools(path, version, &peano)?;
            Ok(
                query(AieStage::Iron, "POOT_AIE_IRON", path, &["--platforms"])?
                    .lines()
                    .any(|line| line.trim() == target.platform().name()),
            )
        },
    )?;
    Ok(AieTools { peano, iron })
}

/// The content identity of one linked artifact (see the module doc): the text of the core object's and
/// the link's identities and their digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AieIdentity {
    core: String,
    link: String,
}

impl AieIdentity {
    /// The identity of linking `programs` (one per tile, in tile order) with `recipe` using `tools`. Pure
    /// over its inputs: it reads no environment and starts no process, so a test names exactly the
    /// dimension it varies. The core text names the distinct core objects and how they are built, down to the IR
    /// each is compiled from: a body is not that IR, because the emitter is code, and a change to it in any crate
    /// changes the object (POOT-1692). The link text places the objects: which body runs on which tile and how the
    /// tiles are wired. A body that does not emit has no identity, only the error.
    pub fn new(
        programs: &[AieTileProgram<'_>],
        recipe: &AieLinkRecipe,
        tools: &AieTools,
    ) -> Result<Self, EmitError> {
        Self::under(CORE_ABI, &emit_core, programs, recipe, tools)
    }

    /// [`AieIdentity::new`] for core objects of `core_abi`, whose IR `emit` produces from the body renamed to its
    /// symbol, as the object is compiled.
    fn under(
        core_abi: CoreAbi,
        emit: &dyn Fn(&Body) -> Result<String, EmitError>,
        programs: &[AieTileProgram<'_>],
        recipe: &AieLinkRecipe,
        tools: &AieTools,
    ) -> Result<Self, EmitError> {
        let target = recipe.target();
        let mut distinct: Vec<(u64, String, &Body)> = programs
            .iter()
            .enumerate()
            .flat_map(|(tile, program)| {
                program.bodies().map(move |body| {
                    (
                        body_fingerprint(body),
                        core_symbol(recipe, tile, body),
                        body,
                    )
                })
            })
            .collect();
        distinct.sort_unstable_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        distinct.dedup_by(|a, b| (a.0, &a.1) == (b.0, &b.1));
        let mut core = String::from("poot-aie-core-v4\n");
        for (fingerprint, symbol, body) in distinct {
            canonical_field(&mut core, "body", &format!("{fingerprint:016x}"));
            canonical_field(&mut core, "symbol", &symbol);
            let mut renamed = body.clone();
            renamed.name = symbol;
            let ir = emit(&renamed)?;
            canonical_field(&mut core, "ir", &blake3::hash(ir.as_bytes()).to_hex()[..32]);
        }
        canonical_field(&mut core, "isa", target.isa().march());
        canonical_field(&mut core, "numerics", core_abi.numerics);
        canonical_field(&mut core, "core-abi", &core_abi.revision.to_string());
        canonical_field(&mut core, "prologue", core_abi.prologue);
        canonical_field(&mut core, "codegen", codegen_source_hash());
        canonical_field(
            &mut core,
            "flags",
            &CodegenTarget::AieCore.llc_args().join(" "),
        );
        canonical_field(&mut core, "peano", &tools.peano.canonical());
        let mut link = String::from("poot-aie-link-v3\n");
        canonical_field(
            &mut link,
            "core",
            &format!("{:016x}", poot_runtime_common::fnv1a_bytes(core.as_bytes())),
        );
        for (tile, program) in programs.iter().enumerate() {
            let mut bodies = vec![format!("{:016x}", body_fingerprint(program.body))];
            if let Some(carried) = program.carried {
                bodies.push(format!("{:016x}", body_fingerprint(carried)));
            }
            let mut placed = format!("tile={tile};bodies={}", bodies.join(","));
            if let Some(last) = program.last {
                placed.push_str(&format!(";last={:016x}", body_fingerprint(last)));
            }
            canonical_field(&mut link, "placed", &placed);
        }
        link.push_str(&recipe.canonical());
        canonical_field(&mut link, "platform", target.platform().name());
        canonical_field(&mut link, "abi", &target.abi_revision().to_string());
        canonical_field(&mut link, "iron", &tools.iron.canonical());
        canonical_field(&mut link, "flags", LINK_FLAGS);
        canonical_field(&mut link, "insts", INSTRUCTION_FORMAT);
        canonical_field(&mut link, "stack", &CORE_STACK_BYTES.to_string());
        canonical_field(
            &mut link,
            "finalization",
            &FINALIZATION_POLICY_REVISION.to_string(),
        );
        Ok(Self { core, link })
    }

    /// FNV-1a digest of the core object's canonical identity text.
    pub fn core_digest(&self) -> u64 {
        poot_runtime_common::fnv1a_bytes(self.core.as_bytes())
    }

    /// FNV-1a digest of the link's canonical identity text.
    pub fn link_digest(&self) -> u64 {
        poot_runtime_common::fnv1a_bytes(self.link.as_bytes())
    }

    /// The cache entry this identity names.
    pub fn cache_key(&self) -> KernelKey {
        let (core, link) = (self.core_digest(), self.link_digest());
        let mut id = [0; 16];
        id[..8].copy_from_slice(&core.to_be_bytes());
        id[8..].copy_from_slice(&link.to_be_bytes());
        KernelKey::artifact(format!("a{core:016x}{link:016x}.aie"), KernelId::from(id))
    }
}

impl AieToolIdentity {
    fn canonical(&self) -> String {
        format!("{}@{:016x}", self.version, self.content)
    }
}

/// The compiled core objects of a region with the typed recipe they will be linked with. Not runnable.
#[derive(Clone, Debug)]
pub(crate) struct AieObjectPlan {
    /// The distinct core objects: the file name the driver finds each under, its entry symbol and bytes.
    pub objects: Vec<AieObject>,
    /// For each tile of the recipe, the indices of its objects in `objects`.
    pub tile_objects: Vec<TileObjects>,
    pub recipe: AieLinkRecipe,
}

/// The core objects one tile runs: its first step's, optional middle steps', and optional final step's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileObjects {
    pub first: usize,
    pub carried: Option<usize>,
    pub last: Option<usize>,
}

/// One compiled core object.
#[derive(Clone, Debug)]
pub(crate) struct AieObject {
    pub file: String,
    pub symbol: String,
    pub bytes: Vec<u8>,
}

/// Compile every distinct body of `programs` (one per tile of `recipe`) to an AIE core object and pair them
/// with the recipe. `scratch` is a private directory the caller owns and removes.
pub(crate) fn build_object_plan(
    programs: &[AieTileProgram<'_>],
    recipe: &AieLinkRecipe,
    toolchain: &Toolchain,
    scratch: &Path,
) -> Result<AieObjectPlan, AieCompileError> {
    check_programs(programs, recipe)?;
    let mut objects: Vec<AieObject> = Vec::new();
    let mut tile_objects = Vec::with_capacity(programs.len());
    for (tile, program) in programs.iter().enumerate() {
        let mut object = |body| core_object(body, recipe, tile, toolchain, scratch, &mut objects);
        let first = object(program.body)?;
        let carried = program.carried.map(&mut object).transpose()?;
        let last = program.last.map(&mut object).transpose()?;
        tile_objects.push(TileObjects {
            first,
            carried,
            last,
        });
    }
    Ok(AieObjectPlan {
        objects,
        tile_objects,
        recipe: recipe.clone(),
    })
}

/// The index in `objects` of the core object tile `tile` runs for `body`, compiling it unless an earlier tile
/// already did.
fn core_object(
    body: &Body,
    recipe: &AieLinkRecipe,
    tile: usize,
    toolchain: &Toolchain,
    scratch: &Path,
    objects: &mut Vec<AieObject>,
) -> Result<usize, AieCompileError> {
    let symbol = core_symbol(recipe, tile, body);
    if let Some(index) = objects.iter().position(|known| known.symbol == symbol) {
        return Ok(index);
    }
    // A body with no name has no symbol for a core object to define.
    if body.name.is_empty() {
        return Err(AieCompileError::CoreObject {
            symbol: String::new(),
        });
    }
    let file = format!("{symbol}.o");
    let out = scratch.join(&file);
    let mut core = body.clone();
    core.name = symbol.clone();
    compile_with(&core, CodegenTarget::AieCore, &out, toolchain).map_err(|error| match error {
        CodegenError::Emit(error) => AieCompileError::Emit(error),
        CodegenError::Io(error) => AieCompileError::Io(error),
        CodegenError::ToolchainMissing { variable, .. } => AieCompileError::ToolchainMissing {
            stage: AieStage::Peano,
            variable,
        },
        CodegenError::Llc { status, stderr, .. } => AieCompileError::Tool {
            stage: AieStage::Peano,
            status,
            stderr,
        },
        CodegenError::Opt { .. }
        | CodegenError::NoContraction(_)
        | CodegenError::ArtifactTooLarge(_)
        | CodegenError::NotAByteTarget(_) => {
            unreachable!(
                "only GPU opt, SPIR-V post-processing, and the byte-kernel cache raise this"
            )
        }
    })?;
    let bytes = std::fs::read(&out)?;
    // A smoke check, not a symbol-table lookup: an ELF whose bytes name the core symbol.
    if !bytes.starts_with(b"\x7fELF")
        || !bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes())
    {
        return Err(AieCompileError::CoreObject { symbol });
    }
    check_core_stack(&symbol, &bytes)?;
    objects.push(AieObject {
        file,
        symbol,
        bytes,
    });
    Ok(objects.len() - 1)
}

/// The entry symbol of the core object tile `tile` runs. Every core object of a region is linked into one
/// IRON module, where a kernel symbol is global and carries the argument types it was declared with. Two
/// distinct bodies of one generator share a name, and one body runs on tiles of different shapes (its lengths
/// are arguments), so the symbol names the body's fingerprint and the element counts of the tile's ports:
/// two tiles share an object exactly when they run the same body over the same shapes.
fn core_symbol(recipe: &AieLinkRecipe, tile: usize, body: &Body) -> String {
    let placed = &recipe.tiles()[tile];
    let sizes: Vec<String> = placed
        .ports
        .iter()
        .map(|&fifo| recipe.fifos()[fifo].elements.to_string())
        .chain(placed.scratch.iter().map(|s| format!("s{}", s.elements)))
        .collect();
    format!(
        "{}_{:016x}_{}",
        body.name,
        body_fingerprint(body),
        sizes.join("_")
    )
}

/// One program per tile, with no carried body on a one-step tile, each body the core its
/// tile's ports describe.
fn check_programs(
    programs: &[AieTileProgram<'_>],
    recipe: &AieLinkRecipe,
) -> Result<(), AieAbiMismatch> {
    if programs.len() != recipe.tiles().len() {
        return Err(AieAbiMismatch::BodyCount {
            tiles: recipe.tiles().len(),
            bodies: programs.len(),
        });
    }
    for (tile, (program, placed)) in programs.iter().zip(recipe.tiles()).enumerate() {
        if program.last.is_some() && placed.steps == 1 {
            return Err(AieAbiMismatch::LastBody {
                tile,
                steps: placed.steps,
            });
        }
        if program.carried.is_some()
            && (placed.steps == 1 || (placed.steps == 2 && program.last.is_some()))
        {
            return Err(AieAbiMismatch::CarriedBody {
                tile,
                steps: placed.steps,
            });
        }
        for body in program.bodies() {
            let args = try_arg_schema(body)
                .map_err(|index| AieAbiMismatch::Parameter { tile, index })?
                .iter()
                .map(|arg| (arg.element(), arg.access()))
                .collect::<Vec<_>>();
            recipe.check_tile(tile, body.has_trap(), &args)?;
        }
    }
    Ok(())
}

/// Link `plan` into a loadable artifact with the IRON driver. Both outputs are read and the bundle
/// validated before it is returned; a failure at any point returns an error and nothing else.
pub(crate) fn link_object(
    plan: &AieObjectPlan,
    tools: &AieTools,
    target: AieTargetId,
    scratch: &Path,
) -> Result<AieLinkedArtifact, AieCompileError> {
    let objects = scratch.join("objects");
    let recipe = scratch.join("recipe.txt");
    let xclbin = scratch.join("final.xclbin");
    let insts = scratch.join("insts.bin");
    std::fs::create_dir_all(&objects)?;
    for object in &plan.objects {
        std::fs::write(objects.join(&object.file), &object.bytes)?;
    }
    let mut text = plan.recipe.canonical();
    for (tile, objects) in plan.tile_objects.iter().enumerate() {
        for (tag, object) in [
            ("object", Some(objects.first)),
            ("carried", objects.carried),
            ("last", objects.last),
        ] {
            let Some(object) = object else { continue };
            let object = &plan.objects[object];
            canonical_field(
                &mut text,
                tag,
                &format!("tile={tile};file={};symbol={}", object.file, object.symbol),
            );
        }
    }
    std::fs::write(&recipe, text)?;
    let output = Command::new(&tools.iron.path)
        .args(["link", "--platform", target.platform().name()])
        .arg("--objects")
        .arg(&objects)
        .arg("--recipe")
        .arg(&recipe)
        .arg("--xclbin")
        .arg(&xclbin)
        .arg("--insts")
        .arg(&insts)
        .output()?;
    if !output.status.success() {
        return Err(AieCompileError::Tool {
            stage: AieStage::Iron,
            status: output.status.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    let read = |path: &Path, output: &'static str| {
        std::fs::read(path).map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => AieCompileError::LinkOutput { output },
            _ => AieCompileError::Io(error),
        })
    };
    let xclbin = read(&xclbin, "xclbin")?;
    let insts = read(&insts, "instruction stream")?;
    let tile_local = plan.recipe.tile_local_bytes();
    Ok(AieLinkedArtifact::new(
        xclbin,
        insts,
        IRON_KERNEL_NAME,
        plan.recipe.abi().clone(),
        target,
        &tools.canonical(),
        tile_local,
    )?)
}

/// A linked AIE artifact and whether this call built it.
#[derive(Debug)]
pub struct AieCompiled {
    /// The validated xclbin and instruction stream.
    pub artifact: AieLinkedArtifact,
    /// Whether this call ran the toolchain (`true`) or served the artifact from the cache (`false`).
    pub built: bool,
    /// The canonical core and link identities that name the cache entry.
    pub identity: AieIdentity,
}

/// Serve the artifact for `(programs, recipe)` from `cache` or build it using already-verified `tools`,
/// returning both the compiled artifact and its encoded bundle length in bytes (`built.bytes.len() as u64`,
/// matching what `KernelCache::load_or_build` checks against `max_artifact_bytes`).
pub(crate) fn compile_aie_with_tools(
    programs: &[AieTileProgram<'_>],
    recipe: &AieLinkRecipe,
    toolchain: &Toolchain,
    tools: &AieTools,
    cache: &KernelCache,
    max_artifact_bytes: NonZeroU64,
) -> Result<(AieCompiled, u64), AieCompileError> {
    let (abi, target) = (recipe.abi(), recipe.target());
    check_programs(programs, recipe)?;
    let identity = AieIdentity::new(programs, recipe, tools)?;
    let key = identity.cache_key();
    let built = cache.load_or_build(&key, max_artifact_bytes, || {
        let scratch = WorkDir::new()?;
        let plan = build_object_plan(programs, recipe, toolchain, scratch.path())?;
        Ok::<_, AieCompileError>(encode_bundle(&link_object(
            &plan,
            tools,
            target,
            scratch.path(),
        )?))
    })?;
    let bundle_bytes = built.bytes.len() as u64;
    let artifact = decode_bundle(&built.bytes, target)?;
    // The identity is a 64-bit digest pair: an entry that does not describe this request (a stale file or a
    // collision) is refused here, whether it was just built or served.
    if artifact.abi() != abi {
        return Err(AieCompileError::StaleEntry {
            property: "shape ABI",
        });
    }
    if artifact.toolchain() != tools.canonical() {
        return Err(AieCompileError::StaleEntry {
            property: "toolchain",
        });
    }
    Ok((
        AieCompiled {
            artifact,
            built: built.built,
            identity,
        },
        bundle_bytes,
    ))
}

/// The whole pipeline: resolve the tools, then serve the artifact for `(programs, recipe)` from `cache`
/// or build it (core objects, recipe, IRON link), publishing the validated bundle as one entry. `programs` are
/// one per tile of `recipe`, in tile order. Tool resolution comes first, so a missing or unsupported
/// toolchain fails before any scratch exists or any entry is written.
#[cfg(any(test, feature = "test-support"))]
pub fn compile_aie(
    programs: &[AieTileProgram<'_>],
    recipe: &AieLinkRecipe,
    toolchain: &Toolchain,
    cache: &KernelCache,
    max_artifact_bytes: NonZeroU64,
) -> Result<AieCompiled, AieCompileError> {
    let tools = resolve_aie_tools(toolchain, recipe.target())?;
    let (compiled, _bundle_bytes) = compile_aie_with_tools(
        programs,
        recipe,
        toolchain,
        &tools,
        cache,
        max_artifact_bytes,
    )?;
    Ok(compiled)
}

#[cfg(test)]
mod tests;
