//! poot-codegen: lower a [`poot_kernel_ir::Body`] to target code. The body is emitted as target-shaped
//! textual LLVM IR, then the selected toolchain produces SPIR-V for wgpu/raw Vulkan, PTX for NVIDIA,
//! HSACO for AMDGPU/ROCm, or an AIE core object for AMD XDNA2. [`CodegenTarget`] names all four paths; individual
//! IR operations can have narrower target support.
//!
//! # The NPU paths
//!
//! The AIE core is a [`CodegenTarget`] like the GPU ones: a sequential body compiled by Peano to a core object. The
//! recipe that places such cores on tiles, the IRON link that makes one loadable artifact and everything
//! about the Intel NPU's vendor graphs are the NPU's (`poot-npu`, `poot-npu-artifacts`): [`KernelCode`] only
//! carries their artifact types as the payload of its `Aie` and `Vpu` variants.
//!
//! The rustc-bearing MIR import (Stable MIR -> Body) is the separate `pootc` crate; this crate is the
//! rustc-free emit + llc half, host-testable with hand-built fixtures.
//!
//! # The process environment
//!
//! `environment.rs` is the one file of this crate that reads the process environment: the compiler's tools
//! (`POOT_LLC`, `POOT_OPT`, `POOT_AIE_LLC`, `POOT_AIE_IRON`, `POOT_AMD_CLANG`, `POOT_ROCM_DEVICE_LIBS`) and the
//! cache location
//! (`POOT_KERNEL_CACHE`, `POOT_KERNEL_CACHE_DIR`, `XDG_CACHE_HOME`, `HOME`). They resolve a tool's path or the
//! cache's place on the machine, never what a kernel computes: `epoch` folds the resolved tool and its version
//! into every cache key, so a different tool never serves another tool's artifact. Everything else takes them as
//! values ([`Toolchain`], [`CacheEnv`]) built from a lookup function, so a test presents an environment without
//! mutating the process's.

#![expect(
    unsafe_code,
    reason = "CompiledKernel has one sanctioned unsafe constructor; the compiler and the NPU lowering are its only callers (POOT-1207)"
)]

mod cache;
mod debranch;
mod emit;
mod environment;
mod handle;
mod kernel;
mod refusal;
mod source_hash;
mod spirv_postprocess;
mod structurize;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

use std::path::Path;
use std::process::Command;

pub use cache::{
    ArtifactTooLarge, CacheEnv, CachedArtifact, KernelCache, KernelId, KernelKey, WorkDir,
    epoch as kernel_cache_epoch, record_entry_use, verdict_compiler_dir, verdict_entry_name,
};
pub use emit::{AIE_CORE_PROLOGUE, emit_llvm_ir, nvptx_dynamic_shared_bytes};
pub use handle::{
    ArtifactMismatch, CompiledArtifact, NoBodyTarget, NotAByteTarget, compile_kernel,
    kernel_handle, try_arg_schema,
};
pub use kernel::{ArgSchema, CompiledKernel, KernelArgError, KernelCode, check_element_schema};
use poot_target::AmdArch;
pub use refusal::{AieCoreGap, EmitRefusal, PlaceAccess, StructurizeError};
pub use source_hash::codegen_source_hash;
pub use spirv_postprocess::NoContractionError;

/// A codegen backend target.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CodegenTarget {
    /// SPIR-V for Vulkan/wgpu (triple `spirv-unknown-vulkan1.3-compute`, carried in the IR text).
    SpirvVulkan,
    /// PTX for NVIDIA/cudarc (triple `nvptx64-nvidia-cuda`).
    Nvptx,
    /// AIE core machine code for the AMD XDNA2 NPU, via Peano (`llc --march=aie2p`). One AIE core runs a
    /// one-thread loop kernel (no SPMD thread-index, no workgroup barrier, no LDS); the IRON harness tiles
    /// the data and does host<->tile movement. The IR is plain scalar LLVM IR with flat `ptr` args (card 089 /
    /// spec 057), plus the aie2p vector intrinsics of its bf16 matrix fragment (POOT-1664). The triple/datalayout come from Peano via `--march`, not the IR text. Its identity is
    /// [`poot_target::AieTargetId::Xdna2`] (`TargetId::Aie`); the loadable artifact is linked by `poot-npu`.
    AieCore,
    /// HSACO for an AMD GPU (e.g. the Radeon 8060S, gfx1151) via the ROCm-flavored clang.
    /// `llc -filetype=obj` produces a relocatable without the `PT_AMDGPU_HSA_LOAD_*` program headers the
    /// HSA runtime's alt loader needs; `clang -target amdgcn-amd-amdhsa -mcpu=<gfx>` produces a loadable
    /// HSACO directly. No HIP/clr; the runtime talks to the device through HSA.
    ///
    /// Carries an [`AmdArch`] descriptor (gfx code + wavefront + tensor-core family, defined in
    /// `poot-target`, card 522 review) so codegen follows the detected device (spec 120). The payload is
    /// `Copy`, so `CodegenTarget` stays `Copy`.
    AmdGcn(AmdArch),
}

/// What this target's codegen can lower today, a query the planner reads instead of restating a
/// per-backend match by hand (card 522, R468-014, R469-022).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodegenSupport {
    /// A strided (non-row-major) value operand can be read directly by a kernel body, with no
    /// materialize copy first (spec 132's `compute_views`). The AIE core has no view-capable kernel
    /// bodies today (R469-022): strided reads there still materialize. NVPTX's kernel bodies for every
    /// layout-reading op kind (`operand_demand` in `poot-graph-plan/src/planner.rs`) are the same backend-neutral
    /// `poot-kernelgen` bodies wgpu/ROCm already read strided operands through, compiled for
    /// `CodegenTarget::Nvptx` like any other kernel; `false` here just meant PTX paid an extra materialize copy
    /// for no codegen reason (R-546-9, card 549).
    pub strided_views: bool,
    /// A kernel body may read one buffer param both with [`poot_kernel_ir::Rvalue::VectorLoad`] (into a `Ty::Vec`,
    /// then `Rvalue::VectorExtract`) and element by element, and the planner may rely on each vector load being one
    /// vector load. NVPTX loads `<lanes x elem>` through the param's own pointer (`ld.global.v4`), where the load's
    /// proven alignment covers the vector. SPIR-V binds a param that is only ever vector-loaded as a vector-typed
    /// resource; a param read both ways (spec 134 FR-004b's two-binding mechanism is not built) is declared scalar
    /// and its vector loads read the lanes as scalars: the same values, no vector instruction. AMDGPU lowers the
    /// load as NVPTX does (`global_load_dwordx4`) and is `false` all the same: its backend already merges
    /// dword-aligned scalar reads into `global_load_b128` (POOT-1390 ISA), and a planner that reads a Gemv's
    /// activation in groups on ROCm is a measured choice with its plan digests, not a side effect of the lowering.
    /// The AIE core has no vector types.
    pub mixed_vector_reads: bool,
    /// A body the planner narrowed (`poot_kernel_ir::IndexWidth::U32`) lowers its `usize` as i32 where the
    /// target's own index type is i64: NVPTX, where the 64-bit index math was about a quarter of the decode
    /// Gemv's instructions and narrowing it raised Q4_K/Q5_K/Q6_K 19-32% (POOT-1405). AMDGPU has no narrowed
    /// lowering: at its calibrated 32-element run i32 index math measured slower (Q4_K 193-199 -> 173-177 GB/s,
    /// POOT-1390). SPIR-V and the AIE core index in 32 bits already, so nothing narrows there.
    pub narrow_index: bool,
    /// [`poot_kernel_ir::Rvalue::SubgroupShuffleXor`] lowers: `shfl.sync.bfly` on NVPTX, `ds_bpermute` on AMDGPU
    /// (wave32 and wave64) and `OpGroupNonUniformShuffle` on SPIR-V. The AIE core runs one scalar core and has no
    /// subgroup to exchange within. Whether a *device* runs the shuffle is `DeviceCaps::subgroup`, which the planner
    /// reads next to this flag.
    pub subgroup_shuffle: bool,
    /// Native asynchronous global-to-LDS copy (`Statement::AsyncCopyGlobalToLds`, `AsyncCommitGroup`,
    /// `AsyncWaitGroup`) lowers directly to hardware instructions: `cp.async.{ca,cg}.shared.global` on NVPTX
    /// (`sm_80+`). SPIR-V and AMDGCN lower the same statements through a synchronous guarded load + LDS write
    /// fallback, and the AIE core refuses workgroup-local memory.
    pub async_global_to_lds: bool,
}

/// The capability query for `target`. See [`CodegenSupport`]'s fields for what each one means and why it
/// differs by target.
pub fn capability(target: CodegenTarget) -> CodegenSupport {
    match target {
        CodegenTarget::SpirvVulkan => CodegenSupport {
            strided_views: true,
            mixed_vector_reads: false,
            narrow_index: false,
            subgroup_shuffle: true,
            async_global_to_lds: false,
        },
        CodegenTarget::AmdGcn(_) => CodegenSupport {
            strided_views: true,
            mixed_vector_reads: false,
            narrow_index: false,
            subgroup_shuffle: true,
            async_global_to_lds: false,
        },
        CodegenTarget::Nvptx => CodegenSupport {
            strided_views: true,
            mixed_vector_reads: true,
            narrow_index: true,
            subgroup_shuffle: true,
            async_global_to_lds: true,
        },
        CodegenTarget::AieCore => CodegenSupport {
            strided_views: false,
            mixed_vector_reads: false,
            narrow_index: false,
            subgroup_shuffle: false,
            async_global_to_lds: false,
        },
    }
}

impl CodegenTarget {
    /// The `llc` arguments for this target (the triple for SPIR-V is carried in the IR `target triple`).
    pub fn llc_args(&self) -> Vec<String> {
        match self {
            // sm_80 (Ampere): bf16 tensor cores (wmma m16n16k16 bf16) need sm_80+ (spec 025). The driver
            // JITs sm_80 PTX for every pod GPU poot targets (RTX 3090/A5000 = sm_86, 4090 = sm_89).
            CodegenTarget::Nvptx => {
                vec!["-mtriple=nvptx64-nvidia-cuda".into(), "-mcpu=sm_80".into()]
            }
            CodegenTarget::SpirvVulkan => vec![
                "-O0".into(),
                "-filetype=obj".into(),
                // `--spirv-ext` does not accumulate across repeated occurrences (a later flag replaces the
                // earlier one; seen as workgroup_local_atomic_compiles_to_both_backends failing "requires
                // SPV_EXT_shader_atomic_float_add"), so all extensions ride one comma-separated flag. They
                // are inert unless the IR uses them: float atomic add, SPV_KHR_cooperative_matrix (card 154)
                // for `OpTypeCooperativeMatrixKHR` / `OpCooperativeMatrix{Load,Store,MulAdd}KHR`, and
                // SPV_KHR_integer_dot_product (POOT-1762) for `OpSDot` (`Dot4I8Signed`).
                "--spirv-ext=+SPV_EXT_shader_atomic_float_add,+SPV_KHR_cooperative_matrix,+SPV_KHR_integer_dot_product".into(),
            ],
            // Peano (llvm-aie) lowers scalar LLVM IR to the AIE2p core ISA. The IRON harness links the `.o`
            // by C symbol via `external_func(..., link_with=...)`. aie2p Peano is reported -O0-stable-only
            // (llvm-aie #315), but the scalar kernel lowers cleanly at -O1 (spec 057 open question). `llc`
            // here is the Peano binary (`$POOT_AIE_LLC` / `$POOT_LLC`), not the system llc.
            CodegenTarget::AieCore => vec![
                "--march=aie2p".into(),
                "-O1".into(),
                "--filetype=obj".into(),
                // The frames of the object's functions, which poot-npu holds to the core's stack.
                "--stack-size-section".into(),
            ],
            // AMDGPU: the AMD-flavored clang (`rocmPackages.rocm-toolchain`) with `-target
            // amdgcn-amd-amdhsa` and `-mcpu=<gfx>`; `-x ir` takes the textual IR from `emit_llvm_ir`. `-shared`
            // runs lld in the same invocation, which resolves R_AMDGPU_REL64 (wiring the kernel descriptor's
            // `kernel_code_entry_byte_offset` to the .text load address) and adds the `PT_AMDGPU_HSA_LOAD_*`
            // program headers the HSA alt loader needs. Bare `llc -filetype=obj` or `clang -c` yields a
            // relocatable that fails to load with HSA_STATUS_ERROR_INVALID_CODE_OBJECT. This is the flow
            // `hipcc` / `amdclang` use. Device libs (ockl, oclc_*) are auto-linked via
            // `--rocm-device-lib-path=<amdgcn/bitcode>` (see run_llc).
            CodegenTarget::AmdGcn(arch) => vec![
                // -O2 is the standard opt level for HSACO.
                "-target".into(),
                "amdgcn-amd-amdhsa".into(),
                format!("-mcpu={}", arch.mcpu()),
                "-O2".into(),
                "-x".into(),
                "ir".into(),
                "-shared".into(),
            ],
        }
    }
    /// The `opt` middle-end pass arguments run ahead of `llc` for this target, or `None` when the
    /// target invokes its own middle-end optimizer (`AmdGcn` uses `clang -O2`) or lowers directly (`AieCore`).
    ///
    /// `Nvptx` runs the full `default<O2>` pipeline. `SpirvVulkan` runs the CFG-preserving scalar/loop
    /// middle-end subset (`mem2reg`, `reassociate`, `bdce`, `dse`, `adce`, and `loop-mssa(licm)`), omitting:
    /// - `instcombine` / `sroa`: LLVM 22's `instcombine` rewrites `bitcast i32 -> float` + `store float` into
    ///   type-punned `store i32` on `[0 x float]` `spirv.VulkanBuffer` pointers, causing LLVM's
    ///   `SPIRVLegalizePointerCast::storeArrayFromVector` to SIGSEGV (`subgroup_shuffle_xor_f32`);
    /// - `instsimplify` / `loop-instsimplify` / `early-cse` / `sccp` / `gvn`: LLVM 22's `InstructionSimplify`
    ///   folds zero-index GEPs (`getelementptr [N x T], ptr addrspace(3) @lds, 0, 0`) back to the `[N x T]`
    ///   array pointer, which violates SPIR-V `OpCooperativeMatrixLoadKHR`'s scalar/vector pointer requirement,
    ///   crashes LLVM 22's `SPIRV legalize bitcast pass` inside `FunctionType::get` on bitcast/fence kernels,
    ///   and causes `gvn`/`early-cse` to miscompile cooperative-matrix loads across workgroup barriers;
    /// - `indvars`: narrows induction-variable expressions to `i8`, causing LLVM 22's SPIR-V backend to emit
    ///   width-mismatched `OpShiftLeftLogical %uchar %uint %uchar_4` (`qwen3_4b_q4k_gate_up_comb` `spirv-val`);
    /// - `slp-vectorizer` / `vector-combine`: vectorizing accesses on scalar `[0 x T]` `spirv.VulkanBuffer`
    ///   pointers hits the same `SPIRVLegalizePointerCast` crash;
    /// - `simplifycfg` / `jump-threading` / `loop-rotate` / `loop-deletion`: CFG-mutating passes break
    ///   `structurize.rs`'s structured SPIR-V CFG and convergent barrier placement (`loop-deletion` triggers
    ///   `Selection must be structured` under `POOT_VULKAN_VALIDATION=1` in expert-grouping kernels).
    pub fn opt_args(&self) -> Option<Vec<String>> {
        match self {
            CodegenTarget::Nvptx => Some(vec!["-passes=default<O2>".into()]),
            CodegenTarget::SpirvVulkan => Some(vec![
                "-passes=function(mem2reg,reassociate,bdce,dse,adce,loop-mssa(licm),dse,adce)"
                    .into(),
            ]),
            CodegenTarget::AieCore | CodegenTarget::AmdGcn(_) => None,
        }
    }

    fn output_ext(&self) -> &'static str {
        match self {
            CodegenTarget::Nvptx => "ptx",
            CodegenTarget::SpirvVulkan => "spv",
            CodegenTarget::AieCore => "o",
            // ELF (`e_machine = EM_AMDGPU`); `.hsaco` distinguishes it from the AIE `.o`.
            CodegenTarget::AmdGcn(_) => "hsaco",
        }
    }
}

/// Why a kernel body could not be emitted for a target. Raised before any external tool runs.
#[derive(Debug, thiserror::Error)]
pub enum EmitError {
    /// The body failed [`poot_kernel_ir::Body::verify`]: it is malformed, not merely unsupported on this target.
    #[error(transparent)]
    InvalidBody(#[from] poot_kernel_ir::VerifyError),
    /// The body uses a construct this target's emitter does not implement.
    #[error("unsupported in kernel codegen")]
    Unsupported(#[source] EmitRefusal),
    /// Control-flow structurization failed: an irreducible CFG, or a fixpoint that blew its block budget.
    /// Its own class rather than `Unsupported`, so a body the pass cannot structure reads as a structurizer
    /// failure and not as an unimplemented feature (card 461).
    #[error("control-flow structurization")]
    Structurize(#[source] StructurizeError),
    /// A trap terminator reached SPIR-V emission, which has no trap instruction: the pass that rewrites
    /// every trap into a fault bit left one behind (card 531c). A codegen bug, not a property of the body.
    #[error(
        "internal error: a Trap terminator reached SpirvVulkan emission; debranch_traps_for_spirv should \
         have removed every one (card 531c)"
    )]
    UnremovedTrap,
}

impl From<EmitRefusal> for EmitError {
    fn from(refusal: EmitRefusal) -> Self {
        Self::Unsupported(refusal)
    }
}

impl From<AieCoreGap> for EmitError {
    fn from(gap: AieCoreGap) -> Self {
        Self::Unsupported(EmitRefusal::AieCore(gap))
    }
}

/// Why compiling a kernel body to a loadable artifact failed.
#[derive(Debug, thiserror::Error)]
pub enum CodegenError {
    /// The body could not be emitted; no external tool ran.
    #[error(transparent)]
    Emit(#[from] EmitError),
    /// Reading or writing the temporary or cache files failed.
    #[error("io")]
    Io(#[from] std::io::Error),
    /// The toolchain that produces a loadable object for `target` is not configured. AMDGCN needs the AMD clang:
    /// a bare `llc` object has no HSA load headers, so the loader rejects it after `compile` would have reported
    /// success (R468-019). AIE needs Peano: the system llc has no `aie2p` target.
    #[error(
        "{target:?} codegen needs ${variable} (the AMD-flavored clang; the devshell sets it); a bare llc \
         object is rejected by the HSA loader (AIE: Peano, which the system llc cannot stand in for)"
    )]
    ToolchainMissing {
        /// The target the toolchain was required for.
        target: CodegenTarget,
        /// Name of the environment variable that should name the tool.
        variable: &'static str,
    },
    /// `opt` ran and exited unsuccessfully.
    #[error("opt failed for {target:?} (status {status}):\n{stderr}")]
    Opt {
        /// The target `opt` was optimizing for.
        target: CodegenTarget,
        /// `opt`'s exit status as the process library renders it.
        status: String,
        /// `opt`'s captured standard error.
        stderr: String,
    },
    /// `llc` ran and exited unsuccessfully.
    #[error("llc failed for {target:?} (status {status}):\n{stderr}")]
    Llc {
        /// The target `llc` was compiling for.
        target: CodegenTarget,
        /// `llc`'s exit status as the process library renders it (an exit code or the terminating signal).
        status: String,
        /// `llc`'s captured standard error.
        stderr: String,
    },
    /// `spirv_postprocess::fix_no_contraction` could not place the `Rvalue::BinaryOpNoContract` markers
    /// (card 628): a malformed module, not a malformed body (that fails at `body.verify()` earlier) - loud
    /// rather than a silently-unprotected compiled kernel.
    #[error("SPIR-V no-contraction decoration")]
    NoContraction(#[from] spirv_postprocess::NoContractionError),
    /// The compiled artifact is longer than the caller's `max_artifact_bytes`; nothing was loaded or
    /// published.
    #[error(transparent)]
    ArtifactTooLarge(#[from] cache::ArtifactTooLarge),
    /// The cache is for a target whose kernel is not a byte artifact.
    #[error(transparent)]
    NotAByteTarget(#[from] NotAByteTarget),
}

/// Emit + `llc` a body to a target artifact written at `out`. Returns the emitted LLVM IR (for debugging
/// and golden tests). The tools come from `POOT_LLC` (SPIR-V, PTX), `POOT_AIE_LLC` (the AIE core's Peano,
/// with no fallback to the system llc, which cannot lower `aie2p`), and
/// `POOT_AMD_CLANG` with `POOT_ROCM_DEVICE_LIBS` (AMDGCN, which has no fallback).
pub fn compile(
    body: &poot_kernel_ir::Body,
    target: CodegenTarget,
    out: &Path,
) -> Result<String, CodegenError> {
    compile_with(body, target, out, &Toolchain::from_env())
}

/// The external tools [`compile`] shells out to, resolved from the environment once per compile.
#[derive(Clone, Debug)]
pub struct Toolchain {
    /// `$POOT_LLC` or `llc` on PATH: lowers SPIR-V and PTX.
    llc: String,
    /// `$POOT_OPT`, sibling `opt` beside `$POOT_LLC` (following symlinks), or `opt` on PATH: runs middle-end `-O2` passes
    /// ahead of `llc` for NVPTX and SPIR-V.
    opt: String,
    /// `$POOT_AIE_LLC`: Peano, a separate llc fork from the system LLVM. There is no fallback: the system
    /// llc cannot lower `aie2p`, so an unset variable is a typed missing-toolchain error.
    aie_llc: Option<String>,
    /// `$POOT_AIE_IRON`: the IRON link driver that turns a core object and a typed link recipe into an
    /// xclbin and instruction stream (the protocol is `poot-npu`'s). No fallback.
    aie_iron: Option<String>,
    /// `$POOT_AMD_CLANG`: the AMD-flavored clang that links the HSACO and adds the `PT_AMDGPU_HSA_LOAD_*` program
    /// headers the HSA loader needs. There is no fallback: a bare llc object is rejected at load with
    /// `HSA_STATUS_ERROR_INVALID_CODE_OBJECT` (card 106b).
    amd_clang: Option<String>,
    /// `$POOT_ROCM_DEVICE_LIBS`: the `amdgcn/bitcode` directory holding ockl and the oclc libraries.
    rocm_device_libs: Option<String>,
}

/// Find `opt` alongside `llc`, falling back to `llc`'s canonical target directory when `llc` is a symlink.
fn sibling_opt_beside_llc(llc: &str) -> Option<String> {
    let llc_path = Path::new(llc);
    if !llc_path.parent()?.as_os_str().is_empty() {
        let sibling = llc_path.with_file_name("opt");
        if sibling.is_file() {
            return Some(sibling.to_string_lossy().into_owned());
        }
    }
    let canonical_opt = std::fs::canonicalize(llc_path).ok()?.with_file_name("opt");
    canonical_opt
        .is_file()
        .then(|| canonical_opt.to_string_lossy().into_owned())
}

impl Toolchain {
    /// The toolchain the process environment describes.
    pub fn from_env() -> Self {
        Self::from_env_with(environment::lookup)
    }

    /// The toolchain `lookup` describes: the environment lookup is injected so tests can present an environment
    /// without mutating the process's.
    pub fn from_env_with(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let llc = lookup("POOT_LLC").unwrap_or_else(|| "llc".to_string());
        let opt = lookup("POOT_OPT")
            .filter(|s| !s.is_empty())
            .or_else(|| sibling_opt_beside_llc(&llc))
            .unwrap_or_else(|| "opt".to_string());
        Toolchain {
            aie_llc: lookup("POOT_AIE_LLC"),
            aie_iron: lookup("POOT_AIE_IRON"),
            llc,
            opt,
            amd_clang: lookup("POOT_AMD_CLANG"),
            rocm_device_libs: lookup("POOT_ROCM_DEVICE_LIBS"),
        }
    }

    /// The `opt` binary for middle-end optimization passes.
    pub(crate) fn opt_binary(&self) -> &str {
        &self.opt
    }

    /// `$POOT_AIE_LLC`, the Peano `llc`, when set.
    pub fn aie_llc(&self) -> Option<&str> {
        self.aie_llc.as_deref()
    }

    /// `$POOT_AIE_IRON`, the IRON link driver, when set.
    pub fn aie_iron(&self) -> Option<&str> {
        self.aie_iron.as_deref()
    }

    /// The one binary that lowers `target`, or [`CodegenError::ToolchainMissing`] when it is not configured.
    fn binary(&self, target: CodegenTarget) -> Result<&str, CodegenError> {
        match target {
            // AIE core uses Peano (llvm-aie), a separate llc fork from the system LLVM that lowers SPIR-V/PTX
            // (a manylinux binary run via an FHS wrapper on NixOS). The system llc has no `aie2p` backend, so
            // there is no fallback.
            CodegenTarget::AieCore => {
                self.aie_llc
                    .as_deref()
                    .ok_or(CodegenError::ToolchainMissing {
                        target,
                        variable: "POOT_AIE_LLC",
                    })
            }
            CodegenTarget::AmdGcn(_) => {
                self.amd_clang
                    .as_deref()
                    .ok_or(CodegenError::ToolchainMissing {
                        target,
                        variable: "POOT_AMD_CLANG",
                    })
            }
            CodegenTarget::Nvptx | CodegenTarget::SpirvVulkan => Ok(&self.llc),
        }
    }
}

/// [`compile`] with an explicit `toolchain` instead of the process environment's.
pub fn compile_with(
    body: &poot_kernel_ir::Body,
    target: CodegenTarget,
    out: &Path,
    toolchain: &Toolchain,
) -> Result<String, CodegenError> {
    let ir = emit::emit_llvm_ir(body, target)?;
    lower(&ir, target, out, toolchain)?;
    Ok(ir)
}

/// Everything [`compile_with`] does after emission: the tool lowers `ir` to the artifact for `target`, and the
/// SPIR-V post-processing fixes it up. What an artifact is a function of is `ir`, `target`, the tool and this
/// function, so a cache that keys on `ir` ([`KernelCache`]) is keyed on everything emission ran.
fn lower(
    ir: &str,
    target: CodegenTarget,
    out: &Path,
    toolchain: &Toolchain,
) -> Result<(), CodegenError> {
    // The `.ll` scratch and the object llc writes must be unique across all concurrent compiles in this
    // process. `out` is content-addressed (same `body`+arch -> same `out`), so two threads compiling the
    // same body would otherwise race on a half-written intermediate/object and publish a corrupt artifact
    // (CUDA_ERROR_INVALID_IMAGE / HSA_STATUS_ERROR_INVALID_CODE_OBJECT). Tensor-parallel serving hits this,
    // with per-rank threads compiling the same kernels at once. So write unique per-compile scratch, then
    // atomically rename onto `out`. Identical bodies give identical bytes, so the last writer winning is
    // safe.
    static COMPILE_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nonce = COMPILE_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (ll_path, tmp_out) = compile_scratch_paths(out, std::process::id(), nonce);

    // Resolve the tool before writing anything, so a missing toolchain leaves no scratch behind.
    let opt_args = target.opt_args();
    let opt_path = opt_args.as_ref().map(|_| ll_path.with_extension("opt.bc"));
    let llc_input = opt_path.as_deref().unwrap_or(&ll_path);
    let tool = tool_command(target, toolchain, llc_input, &tmp_out)?;
    std::fs::write(&ll_path, ir)?;
    if let (Some(opt_args), Some(opt_out)) = (opt_args, opt_path.as_deref()) {
        let mut opt_cmd = Command::new(toolchain.opt_binary());
        opt_cmd.args(opt_args).arg(&ll_path).arg("-o").arg(opt_out);
        let opt_res = run_opt(opt_cmd, target);
        let _ = std::fs::remove_file(&ll_path);
        if let Err(e) = opt_res {
            let _ = std::fs::remove_file(opt_out);
            let _ = std::fs::remove_file(&tmp_out);
            return Err(e);
        }
    }
    let llc_res = run_tool(tool, target);
    // Always drop scratch files so they do not accumulate.
    let _ = std::fs::remove_file(&ll_path);
    if let Some(opt_out) = opt_path.as_deref() {
        let _ = std::fs::remove_file(opt_out);
    }
    if let Err(e) = llc_res {
        let _ = std::fs::remove_file(&tmp_out);
        return Err(e);
    }
    if target == CodegenTarget::SpirvVulkan
        && let Err(e) = fixup_spirv_barriers(&tmp_out)
    {
        let _ = std::fs::remove_file(&tmp_out);
        return Err(e);
    }
    // Atomic publish onto the content-addressed path (same directory, so the rename is atomic).
    std::fs::rename(&tmp_out, out)?;
    Ok(())
}

/// Derive unique per-compile scratch paths (the `.ll` and the temp object llc writes) next to the
/// content-addressed `out`. `out`'s file name is kept as a prefix; the `{pid}.{nonce}` suffix makes them
/// unique across concurrent compiles (see the nonce in [`compile`]). Both live in `out`'s parent so the
/// final rename is same-filesystem and atomic. Pure, so uniqueness is unit-testable without a toolchain.
fn compile_scratch_paths(
    out: &Path,
    pid: u32,
    nonce: u64,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let parent = out.parent().unwrap_or_else(|| Path::new("."));
    let stem = out
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kernel".to_string());
    let uniq = format!("{stem}.{pid}.{nonce}");
    (
        parent.join(format!("{uniq}.ll")),
        parent.join(format!("{uniq}.tmp")),
    )
}

/// Read the emitted `.spv`, apply the [`spirv_postprocess`] fixes, and write it back: workgroup-barrier
/// memory semantics (SequentiallyConsistent -> AcquireRelease | WorkgroupMemory, as Vulkan requires),
/// `Statement::Fence` `OpMemoryBarrier` semantics (the storage-class bit LLVM's generic `fence` lowering
/// omits; spec 138 Phase 2), relaxed `OpAtomic*` memory semantics (stripping Vulkan storage-class bits
/// that LLVM 23 attaches to `monotonic` atomics, violating `VUID-StandaloneSpirv-MemorySemantics-10871`),
/// the coopmat builtin-call rewrite (card 154: LLVM's Vulkan-mode
/// `__spirv_CooperativeMatrix{Load,Store,MulAdd}KHR`/`__spirv_CompositeConstruct` stub calls become real
/// instructions), the mandatory `PackedVectorFormat4x8Bit` operand on scalar-i32 `OpSDot` instructions
/// (POOT-1762), and the `NoContraction` decoration (card 628: the marker calls `emit::emit_llvm_ir` wraps each
/// `Rvalue::BinaryOpNoContract` in - see `spirv_postprocess::fix_no_contraction`). No-op for a module with none of these.
fn fixup_spirv_barriers(spv_path: &Path) -> Result<(), CodegenError> {
    let bytes = std::fs::read(spv_path)?;
    // SPIR-V is a stream of little-endian 32-bit words.
    if bytes.len() % 4 != 0 {
        return Ok(()); // not a word-aligned SPIR-V blob; leave it
    }
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let fixed = spirv_postprocess::fix_barrier_semantics(words);
    let fixed = spirv_postprocess::fix_fence_semantics(fixed);
    let fixed = spirv_postprocess::fix_relaxed_atomic_semantics(fixed);
    let fixed = spirv_postprocess::fix_coopmat_calls(fixed);
    let fixed = spirv_postprocess::fix_sdot_packed_format(fixed);
    let fixed = spirv_postprocess::fix_no_contraction(fixed)?;
    let mut out = Vec::with_capacity(fixed.len() * 4);
    for w in fixed {
        out.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(spv_path, out)?;
    Ok(())
}

/// The command that lowers `ll` to `out` for `target`. AMDGCN has exactly one toolchain: the AMD-flavored clang
/// (`$POOT_AMD_CLANG`), which calls llc and adds the `PT_AMDGPU_HSA_LOAD_*` program headers. A bare llc object
/// fails to load with HSA_STATUS_ERROR_INVALID_CODE_OBJECT (card 106b), so a missing clang is an error and not a
/// silent fallback to an object that cannot run.
fn tool_command(
    target: CodegenTarget,
    toolchain: &Toolchain,
    ll: &Path,
    out: &Path,
) -> Result<Command, CodegenError> {
    let mut cmd = Command::new(toolchain.binary(target)?);
    cmd.args(target.llc_args());
    // AMDGCN: auto-link device libs via `--rocm-device-lib-path=<amdgcn/bitcode>` (POOT_ROCM_DEVICE_LIBS, set by
    // the flake's shellHook). Not `--rocm-path`, which expects the parent of `amdgcn/`.
    if let (CodegenTarget::AmdGcn(_), Some(libs)) = (target, &toolchain.rocm_device_libs) {
        cmd.arg(format!("--rocm-device-lib-path={libs}"));
    }
    cmd.arg(ll).arg("-o").arg(out);
    Ok(cmd)
}

fn run_opt(mut tool: Command, target: CodegenTarget) -> Result<(), CodegenError> {
    let output = tool.output()?;
    if !output.status.success() {
        return Err(CodegenError::Opt {
            target,
            status: output.status.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(())
}

fn run_tool(mut tool: Command, target: CodegenTarget) -> Result<(), CodegenError> {
    let output = tool.output()?;
    if !output.status.success() {
        return Err(CodegenError::Llc {
            target,
            status: output.status.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(())
}

/// The NVPTX fixtures `ptx-check` accepts as compile-only: poot-kernelgen's tests stage them (into
/// `poot_test_util::ptx_stage_dir`) to prove their NVPTX lowers, and no device case runs them. One list for both sides,
/// so the staging tests and `ptx-check` cannot drift: a required `ptx-check` run fails when any is not staged.
pub const NVPTX_COMPILE_ONLY_FIXTURES: &[&str] = &[
    "array_sum_probe",
    "fused_pw",
    "rms_par",
    "rmsnorm",
    "rsum",
    "softmax",
    "wg_sum",
];

/// Convenience: a default artifact path next to `dir` named `<kernel>.<ext>`.
pub fn artifact_path(dir: &Path, kernel: &str, target: CodegenTarget) -> std::path::PathBuf {
    dir.join(format!("{kernel}.{}", target.output_ext()))
}

#[cfg(test)]
mod arch_tests {
    use super::*;

    // `parse_gfx`/tensor-core classification now live in `poot-target` (card 522 review), with their own
    // tests there; this module keeps only what's codegen's own behavior.

    #[test]
    fn arch_threads_mcpu_into_llc_args() {
        // FR-001: the `-mcpu` string follows the threaded arch, not a constant.
        let arch = AmdArch::from_isa_name("amdgcn-amd-amdhsa--gfx1100", 32).unwrap();
        assert_eq!(arch.mcpu(), "gfx1100");
        assert_eq!(arch.wave, 32);
        let args = CodegenTarget::AmdGcn(arch).llc_args();
        assert!(
            args.iter().any(|a| a == "-mcpu=gfx1100"),
            "llc args must carry -mcpu=gfx1100, got {args:?}"
        );
        assert!(
            args.iter().all(|a| a != "-mcpu=gfx1151"),
            "no hardcoded gfx1151 must leak: {args:?}"
        );
    }

    /// R468-019: without the AMD-flavored clang, AMDGCN `compile` ran a bare llc and reported success for an
    /// object the HSA loader rejects. It must be a typed error, with nothing written.
    #[test]
    fn amdgcn_compile_without_the_amd_clang_is_a_typed_toolchain_error() {
        let dir = std::env::temp_dir().join(format!("poot-amd-toolchain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        let out = artifact_path(&dir, "add", target);
        // An environment with no variables set at all: the seam that maps the environment into the toolchain
        // decides that AMDGCN has no tool.
        let toolchain = Toolchain::from_env_with(|_| None);
        let result = compile_with(
            &poot_kernel_ir::fixtures::add_kernel(),
            target,
            &out,
            &toolchain,
        );
        let Err(err) = result else {
            panic!("compile succeeded without POOT_AMD_CLANG")
        };
        let CodegenError::ToolchainMissing {
            target: t,
            variable,
        } = &err
        else {
            panic!("expected ToolchainMissing, got {err:?}")
        };
        assert_eq!((*t, *variable), (target, "POOT_AMD_CLANG"));
        let message = err.to_string();
        assert!(
            !message.contains('\n') && !message.contains('\\'),
            "the message must read as one plain sentence: {message:?}"
        );
        assert!(message.contains("$POOT_AMD_CLANG"), "{message}");
        assert!(
            !out.exists(),
            "an object was published without the toolchain"
        );
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "scratch left behind"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The environment seam maps each variable to its tool: `POOT_AMD_CLANG` selects the AMDGCN binary,
    /// `POOT_AIE_LLC` the AIE one, and SPIR-V/PTX keep their llc default. Unset, neither AMDGCN nor AIE has a
    /// fallback.
    #[test]
    fn toolchain_maps_the_environment_to_one_binary_per_target() {
        let env = |name: &str| match name {
            "POOT_AMD_CLANG" => Some("/opt/amd/clang".to_string()),
            "POOT_AIE_LLC" => Some("/opt/peano/llc".to_string()),
            _ => None,
        };
        let toolchain = Toolchain::from_env_with(env);
        let binary = |target| toolchain.binary(target).unwrap().to_string();
        assert_eq!(
            binary(CodegenTarget::AmdGcn(AmdArch::gfx1151())),
            "/opt/amd/clang"
        );
        assert_eq!(binary(CodegenTarget::AieCore), "/opt/peano/llc");
        assert_eq!(binary(CodegenTarget::SpirvVulkan), "llc");
        assert_eq!(binary(CodegenTarget::Nvptx), "llc");

        let bare = Toolchain::from_env_with(|_| None);
        assert!(matches!(
            bare.binary(CodegenTarget::AieCore),
            Err(CodegenError::ToolchainMissing {
                target: CodegenTarget::AieCore,
                variable: "POOT_AIE_LLC"
            })
        ));
    }

    #[test]
    fn from_isa_name_rejects_empty() {
        assert!(AmdArch::from_isa_name("", 32).is_err());
    }

    #[test]
    fn scratch_paths_are_unique_per_nonce_and_distinct_from_out() {
        // Card 227: two compiles of the same content-addressed `out` must get different scratch, or they
        // race on a shared `.ll`/temp.
        let out = Path::new("/tmp/poot/k0123456789abcdef.hsaco");
        let (ll_a, tmp_a) = compile_scratch_paths(out, 4242, 0);
        let (ll_b, tmp_b) = compile_scratch_paths(out, 4242, 1);
        // Same nonce -> deterministic (a retry reuses its own scratch).
        assert_eq!(
            compile_scratch_paths(out, 4242, 0),
            (ll_a.clone(), tmp_a.clone())
        );
        // Different nonce -> every path differs, so concurrent compiles never collide.
        assert_ne!(ll_a, ll_b);
        assert_ne!(tmp_a, tmp_b);
        // The `.ll` and temp object of a single compile also differ from each other.
        assert_ne!(ll_a, tmp_a);
        // Neither scratch path equals the shared `out` (the atomic-rename target).
        for p in [&ll_a, &tmp_a, &ll_b, &tmp_b] {
            assert_ne!(
                *p,
                out.to_path_buf(),
                "scratch path aliased the shared output"
            );
        }
        // Scratch lives next to `out` so the publish rename is same-filesystem (atomic).
        assert_eq!(ll_a.parent(), out.parent());
        assert_eq!(tmp_a.parent(), out.parent());
        // `out`'s file name is kept as a prefix.
        assert!(
            ll_a.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("k0123456789abcdef.hsaco"),
            "scratch should keep the output name as a prefix: {ll_a:?}"
        );
    }

    #[test]
    fn scratch_paths_handle_an_out_with_no_parent() {
        // A bare filename (no parent dir) yields scratch in the current dir.
        let (ll, tmp) = compile_scratch_paths(Path::new("kernel.ptx"), 7, 3);
        assert_eq!(ll, Path::new("kernel.ptx.7.3.ll"));
        assert_eq!(tmp, Path::new("kernel.ptx.7.3.tmp"));
    }

    #[cfg(unix)]
    #[test]
    fn toolchain_resolves_opt_beside_symlinked_llc() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "poot-codegen-opt-symlink-{}-{nanos}",
            std::process::id()
        ));
        let real_dir = root.join("real");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();

        let real_llc = real_dir.join("llc");
        let real_opt = real_dir.join("opt");
        let sym_llc = bin_dir.join("llc");
        std::fs::write(&real_llc, b"#!/bin/sh\n").unwrap();
        std::fs::write(&real_opt, b"#!/bin/sh\n").unwrap();
        std::os::unix::fs::symlink(&real_llc, &sym_llc).unwrap();

        let sym_str = sym_llc.to_string_lossy().into_owned();
        let toolchain = Toolchain::from_env_with(|name| match name {
            "POOT_LLC" => Some(sym_str.clone()),
            _ => None,
        });
        let expected_opt = std::fs::canonicalize(&real_opt)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(toolchain.opt_binary(), expected_opt);

        std::fs::remove_dir_all(&root).unwrap();
    }
}
