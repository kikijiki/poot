//! The one place a [`CompiledKernel`] is built (ADR-0102 amendment): every
//! runtime dispatch, launch, load and replay entry point takes a `&CompiledKernel` instead of raw kernel
//! bytes, and this crate is the only caller of its `unsafe` constructor for a byte artifact (an NPU region's
//! validated artifact is wrapped by `poot-npu`). The bytes reach [`kernel_handle`]
//! only inside a [`CompiledArtifact`], the sealed token [`compile_kernel`] and
//! [`crate::KernelCache::load_or_compile`] return: it carries the [`KernelId`] of the body and target it was
//! compiled for, and nothing outside this crate can build one from bytes. [`kernel_handle`] refuses a token
//! of another body, then derives the entry point, the trap flag and the argument schema straight from
//! `body`, so the schema cannot drift from what the emitter actually compiled.

use std::path::Path;
use std::sync::Arc;

use poot_kernel_ir::{Body, Ty};
use poot_target::{AieTargetId, ArgAccess, Backend, ElementKind, TargetId};

use crate::{
    ArgSchema, CodegenError, CodegenTarget, CompiledKernel, KernelCode, KernelId, compile,
};

/// The native [`ElementKind`] a kernel buffer parameter's slice element type lowers to, or `None` for a
/// type no runtime buffer carries. Every buffer parameter emitted for wgpu/Vulkan/ROCm/PTX dispatch is one
/// of the four named here.
fn element_kind_of(ty: &Ty) -> Option<ElementKind> {
    match ty {
        Ty::F32 => Some(ElementKind::F32),
        // A packed-word buffer's native representation carries i32 and u32 payloads identically (both
        // 4-byte words the runtime copies and binds the same way; only the kernel body's own typed GEP
        // distinguishes signed from unsigned reads). See `poot_wgpu_runtime::KernelBuffer::read_only_u32`.
        Ty::I32 | Ty::U32 => Some(ElementKind::I32),
        Ty::BF16 => Some(ElementKind::Bf16),
        Ty::F16 => Some(ElementKind::F16),
        _ => None,
    }
}

/// Derive the argument schema straight from `body`'s parameters, in binding order: every kernel
/// dispatched through the runtimes' `CompiledKernel` entry points takes only buffer-slice parameters
/// (`&[T]`/`&mut [T]`), inputs first and (for these entry points) a single output last. `Err(index)` names
/// the first parameter that is not a buffer slice of a runtime-representable element type.
pub fn try_arg_schema(body: &Body) -> Result<Box<[ArgSchema]>, usize> {
    body.params()
        .enumerate()
        .map(|(index, local)| {
            let Ty::Ref { mutable, pointee } = body.local_ty(local) else {
                return Err(index);
            };
            let Ty::Slice(elem) = pointee.as_ref() else {
                return Err(index);
            };
            let element = element_kind_of(elem).ok_or(index)?;
            Ok(ArgSchema::new(
                element,
                if *mutable {
                    ArgAccess::Write
                } else {
                    ArgAccess::Read
                },
            ))
        })
        .collect()
}

/// [`try_arg_schema`] for the GPU targets, whose bodies this crate's own emitter produced: a parameter
/// that is not a runtime buffer slice is a codegen bug, not a caller error.
fn arg_schema(body: &Body) -> Box<[ArgSchema]> {
    try_arg_schema(body).unwrap_or_else(|index| {
        panic!(
            "kernel parameter {index} is not a buffer slice of a runtime-representable element type: {:?} \
             (poot-codegen only ever emits F32/I32/U32/BF16/F16 buffer parameters)",
            body.params().nth(index).map(|l| body.local_ty(l))
        )
    })
}

/// A target with no byte-artifact kernel handle: an AIE core's kernel is a linked artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0:?} has no byte-artifact kernel handle")]
pub struct NotAByteTarget(pub CodegenTarget);

/// The backends whose kernel is an artifact the compiler's tools wrote as bytes (SPIR-V, PTX, HSACO). An AIE
/// kernel is not one: it is a validated linked artifact, built by [`aie_kernel_handle`], so [`kernel_handle`]
/// takes a [`CompiledArtifact`] and a byte artifact can never be presented as an AIE kernel.
impl TryFrom<CodegenTarget> for Backend {
    type Error = NotAByteTarget;

    fn try_from(target: CodegenTarget) -> Result<Self, NotAByteTarget> {
        match target {
            CodegenTarget::SpirvVulkan => Ok(Backend::SpirvVulkan),
            CodegenTarget::Nvptx => Ok(Backend::Nvptx),
            CodegenTarget::AmdGcn(arch) => Ok(Backend::AmdGcn(arch)),
            CodegenTarget::AieCore => Err(NotAByteTarget(target)),
        }
    }
}

/// `backend`'s entry-point symbol for `body`: always `"main"` for SpirvVulkan (the emitter hardcodes it, see
/// `emit/core.rs`), else `body.name` (the AMDGCN `.kd` symbol and the PTX `.visible .entry` name both come
/// from it).
fn entry_point(backend: Backend, body: &Body) -> Box<str> {
    match backend {
        Backend::SpirvVulkan => "main".into(),
        Backend::Nvptx | Backend::AmdGcn(_) => body.name.clone().into_boxed_str(),
    }
}

fn kernel_code(backend: Backend, bytes: &[u8]) -> KernelCode {
    match backend {
        Backend::SpirvVulkan => KernelCode::spirv_from_le_bytes(bytes),
        Backend::Nvptx => {
            let text = std::str::from_utf8(bytes)
                .expect("PTX codegen output is not valid UTF-8 (a toolchain regression)");
            KernelCode::Ptx(text.into())
        }
        Backend::AmdGcn(_) => KernelCode::Hsaco(bytes.into()),
    }
}

/// The reverse mapping, total and lossless: every [`Backend`] a device capability descriptor or a planned
/// `CodegenTarget` names has exactly one codegen [`CodegenTarget`]. The executor engine uses this to pick which `CodegenTarget`
/// to compile a program's bodies for from the device's own backend, instead of writing its own copy.
impl From<Backend> for CodegenTarget {
    fn from(backend: Backend) -> CodegenTarget {
        match backend {
            Backend::SpirvVulkan => CodegenTarget::SpirvVulkan,
            Backend::Nvptx => CodegenTarget::Nvptx,
            Backend::AmdGcn(arch) => CodegenTarget::AmdGcn(arch),
        }
    }
}

/// The codegen [`CodegenTarget`] of an AIE target (a closed enum, so no id is dropped): the one the planner keys an AIE
/// core's kernel digest by.
impl From<AieTargetId> for CodegenTarget {
    fn from(target: AieTargetId) -> CodegenTarget {
        match target {
            AieTargetId::Xdna2 => CodegenTarget::AieCore,
        }
    }
}

/// A target identity with no codegen [`CodegenTarget`]: an NPU's artifacts are regions its own crate builds (an AMD
/// core object is compiled for a region, not for a dispatch; an Intel NPU compiles a graph the vendor lowers),
/// not a kernel `Body` per dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "{0:?} compiles no per-dispatch kernel bodies: its artifacts are regions its own crate builds"
)]
pub struct NoBodyTarget(pub TargetId);

/// The codegen [`CodegenTarget`] of a target identity whose dispatches are kernel bodies: a GPU backend. An NPU is
/// the typed [`NoBodyTarget`].
impl TryFrom<TargetId> for CodegenTarget {
    type Error = NoBodyTarget;

    fn try_from(target: TargetId) -> Result<CodegenTarget, NoBodyTarget> {
        match target {
            TargetId::Gpu(backend) => Ok(backend.into()),
            TargetId::Aie(_) | TargetId::Vpu(_) => Err(NoBodyTarget(target)),
        }
    }
}

/// A compiled byte artifact (SPIR-V, PTX or an HSACO image) sealed to the kernel it was compiled from. Only
/// this crate builds one, from the compiler's own output ([`compile_kernel`]) or from a cache entry that
/// proved it was stored for this kernel ([`crate::KernelCache::load_or_compile`]); its fields are private
/// and [`kernel_handle`] is the only consumer. Cloning shares the bytes.
#[derive(Clone, Debug)]
pub struct CompiledArtifact {
    id: KernelId,
    target: Backend,
    bytes: Arc<[u8]>,
    built: bool,
}

impl CompiledArtifact {
    pub(crate) fn new(id: KernelId, target: Backend, bytes: Vec<u8>, built: bool) -> Self {
        Self {
            id,
            target,
            bytes: bytes.into(),
            built,
        }
    }

    /// The content id of the body and target this artifact was compiled for.
    pub fn id(&self) -> KernelId {
        self.id
    }

    /// The target this artifact was compiled for.
    pub fn target(&self) -> Backend {
        self.target
    }

    /// The artifact's length in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the artifact is empty (a compiler that produced nothing).
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// `true` when producing this artifact ran the compiler, `false` when a verified cache entry served it.
    pub fn built(&self) -> bool {
        self.built
    }
}

/// Compile `body` for `target` into `out` and return the sealed artifact read back from it. The one entry
/// for a caller that compiles without a [`crate::KernelCache`]; `out`'s directory must exist.
pub fn compile_kernel(
    body: &Body,
    target: Backend,
    out: &Path,
) -> Result<CompiledArtifact, CodegenError> {
    let codegen = CodegenTarget::from(target);
    compile(body, codegen, out)?;
    let bytes = std::fs::read(out)?;
    Ok(CompiledArtifact::new(
        KernelId::of(body, codegen),
        target,
        bytes,
        true,
    ))
}

/// A [`CompiledArtifact`] was presented with a body other than the one it was compiled from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "artifact {artifact} was compiled from another body or target than the one presented ({body})"
)]
pub struct ArtifactMismatch {
    /// The id the artifact carries.
    pub artifact: KernelId,
    /// The id of the body and target the handle was requested for.
    pub body: KernelId,
}

/// Build the dispatchable [`CompiledKernel`] for `body` from the sealed `artifact` compiled for it. This
/// is the one place in the workspace that calls [`CompiledKernel::new`] for a byte artifact (an NPU artifact is
/// not bytes, and `poot-npu` wraps its own); every field it
/// fills is read straight from `body`, so the handle's schema can never drift from what the emitter
/// actually compiled. An artifact compiled from a different body (or for a different target) is an
/// [`ArtifactMismatch`], never a handle.
///
/// There is no way to pass raw bytes:
///
/// ```compile_fail
/// use poot_codegen::kernel_handle;
/// use poot_target::Backend;
///
/// fn raw_bytes(body: &poot_kernel_ir::Body) {
///     let _ = kernel_handle(body, Backend::SpirvVulkan, vec![0u8; 4]);
/// }
/// ```
///
/// # Panics
///
/// Panics if `body`'s parameters are not all buffer-slice references with a runtime-representable element
/// type - every body this crate's own emitter compiles for wgpu/Vulkan/ROCm/PTX dispatch has that shape,
/// so a body that does not is a codegen bug, not a caller error.
pub fn kernel_handle(
    body: &Body,
    artifact: &CompiledArtifact,
) -> Result<CompiledKernel, ArtifactMismatch> {
    let gpu = artifact.target;
    let expected = KernelId::of(body, gpu.into());
    if artifact.id != expected {
        return Err(ArtifactMismatch {
            artifact: artifact.id,
            body: expected,
        });
    }
    let entry_point = entry_point(gpu, body);
    let args = arg_schema(body);
    let has_trap = body.has_trap();
    let code = kernel_code(gpu, &artifact.bytes);
    let dynamic_shared_bytes = match gpu {
        Backend::Nvptx => crate::nvptx_dynamic_shared_bytes(body),
        Backend::SpirvVulkan | Backend::AmdGcn(_) => 0,
    };
    // SAFETY: `artifact` is only constructible inside this crate, from the compiler's output for a body and
    // target or from a cache entry whose recorded id matched, and it carries the id of that body and
    // target; the id was just checked equal to `body`'s on that target, so `code` is the artifact compiled
    // from this exact `body`. `entry_point`, `args`, `has_trap`, `index_width` and `dynamic_shared_bytes`
    // are read straight from that same `body`, so they describe the compiled code exactly, not a
    // caller-guessed shape.
    Ok(unsafe {
        CompiledKernel::new(TargetId::Gpu(gpu), entry_point, code, args, has_trap)
            .with_index_width(body.index_width)
            .with_dynamic_shared_bytes(dynamic_shared_bytes)
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::KernelArgError;
    use crate::KernelCache;
    use poot_kernel_ir::fixtures::add_kernel;

    /// The sealed artifact a cache hands out for `body` when `bytes` were stored under its key: the same
    /// path every production handle takes (`load_or_compile`), served from the cache so no toolchain is
    /// needed.
    fn cached_artifact(name: &str, body: &Body, target: Backend, bytes: &[u8]) -> CompiledArtifact {
        let dir =
            std::env::temp_dir().join(format!("poot-handle-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = KernelCache::at(&dir, target.into());
        cache
            .store(&cache.key(body).expect("the body emits"), bytes)
            .unwrap();
        let artifact = cache
            .load_or_compile(body, NonZeroU64::new(1 << 20).unwrap())
            .expect("a stored entry is a hit");
        assert!(!artifact.built(), "the artifact must come from the cache");
        let _ = std::fs::remove_dir_all(&dir);
        artifact
    }

    #[test]
    fn add_kernel_schema_is_two_reads_and_one_write_of_f32() {
        let body = add_kernel();
        let artifact = cached_artifact("schema", &body, Backend::SpirvVulkan, &[0u8; 4]);
        let handle = kernel_handle(&body, &artifact).unwrap();
        assert_eq!(handle.entry_point(), "main");
        assert_eq!(handle.target(), TargetId::Gpu(Backend::SpirvVulkan));
        let args = handle.args();
        assert_eq!(args.len(), 3, "two inputs + one output");
        assert_eq!(args[0].element(), ElementKind::F32);
        assert_eq!(args[0].access(), ArgAccess::Read);
        assert_eq!(args[1].element(), ElementKind::F32);
        assert_eq!(args[1].access(), ArgAccess::Read);
        assert_eq!(args[2].element(), ElementKind::F32);
        assert_eq!(args[2].access(), ArgAccess::Write);
    }

    #[test]
    fn ptx_and_rocm_entry_points_are_the_body_name_not_main() {
        let body = add_kernel();
        let ptx_artifact = cached_artifact("ptx", &body, Backend::Nvptx, b"// ptx text");
        let ptx = kernel_handle(&body, &ptx_artifact).unwrap();
        assert_eq!(ptx.entry_point(), body.name);
        let rocm_target = Backend::AmdGcn(crate::AmdArch::gfx1151());
        let rocm_artifact = cached_artifact("rocm", &body, rocm_target, &[0u8; 4]);
        let rocm = kernel_handle(&body, &rocm_artifact).unwrap();
        assert_eq!(rocm.entry_point(), body.name);
    }

    #[test]
    fn schema_mismatch_from_a_wrong_element_kind_is_reported_by_index() {
        let body = add_kernel();
        let artifact = cached_artifact("elements", &body, Backend::SpirvVulkan, &[0u8; 4]);
        let handle = kernel_handle(&body, &artifact).unwrap();
        // F32 and I32 share a 4-byte native word and are schema-compatible by design (see
        // `crate::kernel::element_kinds_compatible`); Bf16's 2-byte word is a genuine
        // width mismatch against this kernel's F32 schema.
        let wrong = [ElementKind::F32, ElementKind::Bf16, ElementKind::F32];
        assert_eq!(
            crate::check_element_schema(handle.args(), &wrong),
            Err(KernelArgError::ElementKind {
                index: 1,
                expected: ElementKind::F32,
                actual: ElementKind::Bf16,
            })
        );
    }

    /// SC-002: an artifact compiled from body A cannot build a handle for body B, nor for the same body on
    /// another target.
    #[test]
    fn an_artifact_of_another_body_or_target_builds_no_handle() {
        let body_a = add_kernel();
        let mut body_b = add_kernel();
        body_b.name = "another_kernel".to_string();
        let artifact = cached_artifact("mismatch", &body_a, Backend::SpirvVulkan, &[0u8; 4]);

        let wrong_body = kernel_handle(&body_b, &artifact).unwrap_err();
        assert_eq!(wrong_body.artifact, artifact.id());
        assert_ne!(wrong_body.body, artifact.id());

        let nvptx = cached_artifact("mismatch-ptx", &body_a, Backend::Nvptx, b"// ptx text");
        assert_ne!(nvptx.id(), artifact.id(), "the target is part of the id");
        assert!(kernel_handle(&body_a, &nvptx).is_ok());
    }

    /// A byte artifact can never be presented as an AIE kernel: the byte-handle constructor takes
    /// [`Backend`], and the AIE core target does not convert to it.
    #[test]
    fn the_aie_core_target_is_not_a_byte_artifact_target() {
        assert_eq!(
            Backend::try_from(CodegenTarget::AieCore),
            Err(NotAByteTarget(CodegenTarget::AieCore))
        );
        assert_eq!(Backend::try_from(CodegenTarget::Nvptx), Ok(Backend::Nvptx));
    }

    #[test]
    #[should_panic(expected = "must be a whole number of 4-byte words")]
    fn spirv_artifact_bytes_must_be_word_aligned() {
        let body = add_kernel();
        let artifact = cached_artifact("misaligned", &body, Backend::SpirvVulkan, &[0u8; 5]);
        let _ = kernel_handle(&body, &artifact);
    }
}
