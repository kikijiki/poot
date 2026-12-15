//! [`CompiledKernel`]: the one kernel handle every runtime dispatch takes, produced only by
//! `poot-codegen` (card 608, ADR-0102 amendment). Before this type, wgpu's `dispatch`/`dispatch_dev`/
//! `launch`/`submit_dispatches`/`build_cached_dispatch`, ROCm's `load_hsaco`, and PTX's `dispatch_dev`/
//! `dispatch_cooperative` took raw kernel bytes (SPIR-V words, an HSACO ELF, or PTX text) with no
//! argument-schema check; only raw Vulkan's `SpirvKernel` (card 516b) recorded even a buffer count. Any
//! safe caller could hand a dispatch call arbitrary bytes, or the wrong number or native format of
//! buffers, and make the device read or write out of bounds.
//!
//! `CompiledKernel`'s fields are private and its only constructor is `unsafe`
//! ([`CompiledKernel::new`]). `poot-codegen` defines the type and is the one production caller of that
//! constructor (an `unsafe` block stating the invariant), so safe code outside the compiler cannot mint a
//! handle:
//!
//! ```compile_fail,E0133
//! fn from_any_bytes(code: poot_codegen::KernelCode) -> poot_codegen::CompiledKernel {
//!     poot_codegen::CompiledKernel::new(
//!         poot_target::TargetId::Gpu(poot_target::Backend::SpirvVulkan),
//!         "main",
//!         code,
//!         Vec::new(),
//!         false,
//!     )
//! }
//! ```
//!
//! Every dispatch, launch, load and replay entry point card 608 touches takes a `&CompiledKernel` and
//! checks the bound buffers' count and native element kind against [`CompiledKernel::args`] in release
//! builds, returning a typed error on a mismatch.

use poot_npu_artifacts::{AieLinkedArtifact, VpuGraphArtifact};
use poot_target::{ArgAccess, ElementKind, TargetId};

/// One kernel argument's contract: the native word format the compiled code reads or writes there, and
/// whether the kernel writes it back. poot's kernel ABI takes no bare scalars: every argument binds a
/// whole device buffer, one schema entry per data buffer in binding order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ArgSchema {
    element: ElementKind,
    access: ArgAccess,
}

impl ArgSchema {
    /// A schema entry for an argument of native `element` kind accessed as `access`.
    pub const fn new(element: ElementKind, access: ArgAccess) -> Self {
        Self { element, access }
    }

    /// The native word format the compiled code reads or writes.
    pub const fn element(&self) -> ElementKind {
        self.element
    }

    /// Whether the kernel writes the argument back.
    pub const fn access(&self) -> ArgAccess {
        self.access
    }
}

/// The compiled machine code for one target, in the form its runtime loads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelCode {
    /// SPIR-V words (wgpu's `create_shader_module_passthrough`, `poot-vulkan-runtime`'s
    /// `create_shader_module`). Decoded from the little-endian artifact bytes once, here, instead of by
    /// every dispatch call site.
    SpirvWords(Box<[u32]>),
    /// PTX module text (`cuModuleLoadData` accepts the textual image directly).
    Ptx(Box<str>),
    /// An HSACO ELF (`hsa_code_object_reader_create_from_memory`).
    Hsaco(Box<[u8]>),
    /// A linked AIE xclbin plus its instruction stream, validated against its shape ABI at construction.
    Aie(AieLinkedArtifact),
    /// OpenVINO IR plus its argument ABI, for the Intel NPU's vendor graph compiler.
    Vpu(VpuGraphArtifact),
}

impl KernelCode {
    /// Decode little-endian SPIR-V bytes into [`KernelCode::SpirvWords`]: the one decode every SPIR-V
    /// caller uses, instead of each repeating the `chunks_exact(4)` conversion.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is not a whole number of 4-byte words: every real SPIR-V module is, so this
    /// signals a caller passing something other than compiled SPIR-V.
    pub fn spirv_from_le_bytes(bytes: &[u8]) -> Self {
        assert!(
            bytes.len().is_multiple_of(4),
            "SPIR-V bytes must be a whole number of 4-byte words, got {}",
            bytes.len()
        );
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        KernelCode::SpirvWords(words.into_boxed_slice())
    }
}

/// A kernel a runtime may dispatch: the target it was compiled for, its entry point, its argument
/// schema, and whether its body can trap (an `Assert`/`Unreachable` reserves one more error-word binding
/// the runtime zeroes before dispatch and checks after). See the module doc for the soundness contract.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    target: TargetId,
    entry_point: Box<str>,
    code: KernelCode,
    args: Box<[ArgSchema]>,
    has_trap: bool,
    index_width: poot_kernel_ir::IndexWidth,
    dynamic_shared_bytes: u32,
}

impl CompiledKernel {
    /// Wrap compiled kernel code as a dispatchable handle.
    ///
    /// # Safety
    ///
    /// Only `poot_codegen::kernel_handle` calls this, over a sealed `CompiledArtifact` whose content id
    /// matches the body it is given. `code` must be machine code `poot-codegen` compiled for `target` from a
    /// [`poot_kernel_ir::Body`](https://docs.rs/poot-kernel-ir) that passed `Body::verify`, whose entry
    /// point is `entry_point`, whose parameters are exactly `args` in binding order (each argument's
    /// native element kind and whether the kernel writes it), and whose `has_trap` equals
    /// `Body::has_trap()` for that body. Every access the code makes to argument `i` must stay within
    /// the bound buffer's element count at dispatch time (the codegen-side half of that contract; the
    /// other half is `poot_executor::Engine`'s, which refuses a dispatch whose asserted length exceeds
    /// the capacity the device reports for the buffer bound to it, before any device sees the dispatch,
    /// so a runtime may trust the lengths it is handed).
    pub unsafe fn new(
        target: TargetId,
        entry_point: impl Into<Box<str>>,
        code: KernelCode,
        args: impl Into<Box<[ArgSchema]>>,
        has_trap: bool,
    ) -> Self {
        CompiledKernel {
            target,
            entry_point: entry_point.into(),
            code,
            args: args.into(),
            has_trap,
            index_width: poot_kernel_ir::IndexWidth::Native,
            dynamic_shared_bytes: 0,
        }
    }

    /// This kernel with the index width its body was compiled at (POOT-1405).
    ///
    /// # Safety
    ///
    /// `index_width` must be the `Body::index_width` of the body `code` was compiled from (the same contract as
    /// [`Self::new`]): a runtime trusts it to refuse a binding whose lengths a narrowed kernel's 32-bit index
    /// math cannot reach.
    pub unsafe fn with_index_width(mut self, index_width: poot_kernel_ir::IndexWidth) -> Self {
        self.index_width = index_width;
        self
    }

    /// This kernel with the dynamic shared-memory byte count its compiled code expects at launch
    /// (`0` for static `.shared` / non-NVPTX targets, or the 16-byte-aligned `@__poot_dyn_lds` size when
    /// NVPTX exceeds the 48 KiB static shared-memory ceiling).
    ///
    /// # Safety
    ///
    /// `bytes` must match the dynamic shared-memory size `code` was compiled to index (`nvptx_dynamic_shared_bytes`
    /// of the body `code` came from): passing a smaller count would make the kernel index past its dynamic shared
    /// allocation on the device.
    pub unsafe fn with_dynamic_shared_bytes(mut self, bytes: u32) -> Self {
        self.dynamic_shared_bytes = bytes;
        self
    }

    /// The target this kernel was compiled for.
    pub fn target(&self) -> TargetId {
        self.target
    }

    /// The entry-point name the runtime launches.
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// The compiled code, in the form the target's runtime loads.
    pub fn code(&self) -> &KernelCode {
        &self.code
    }

    /// This kernel's argument schema, one entry per data buffer it binds, in binding order.
    pub fn args(&self) -> &[ArgSchema] {
        &self.args
    }

    /// Whether this kernel's body can trap (see the struct doc): when true, dispatch must bind one more
    /// reserved error-word binding after the data buffers.
    pub fn has_trap(&self) -> bool {
        self.has_trap
    }

    /// The width this kernel's index math runs at: under [`poot_kernel_ir::IndexWidth::U32`] a runtime binds it
    /// only to lengths its [`poot_kernel_ir::IndexBound`] keeps within [`poot_kernel_ir::IndexBound::U32_LIMIT`].
    pub fn index_width(&self) -> poot_kernel_ir::IndexWidth {
        self.index_width
    }

    /// Dynamic shared-memory bytes the runtime must pass to launch this kernel (`0` when static `.shared` or a
    /// non-NVPTX target is used; `> 49_152` on NVPTX when opt-in dynamic shared memory is required).
    pub fn dynamic_shared_bytes(&self) -> u32 {
        self.dynamic_shared_bytes
    }
}

/// A dispatch's bound buffers did not meet a [`CompiledKernel`]'s argument schema (card 608, SC-002): the
/// one error every runtime's schema check returns, before any submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelArgError {
    /// The caller bound a different number of buffers than the schema declares.
    Count {
        /// Buffers the schema declares.
        expected: usize,
        /// Buffers the dispatch bound.
        actual: usize,
    },
    /// Argument `index`'s bound buffer has a different native element kind than the schema declares.
    ElementKind {
        /// The argument position.
        index: usize,
        /// The element kind the schema declares.
        expected: ElementKind,
        /// The element kind of the bound buffer.
        actual: ElementKind,
    },
}

impl std::fmt::Display for KernelArgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelArgError::Count { expected, actual } => write!(
                f,
                "kernel argument count mismatch: schema declares {expected}, dispatch bound {actual}"
            ),
            KernelArgError::ElementKind {
                index,
                expected,
                actual,
            } => write!(
                f,
                "kernel argument {index} element-kind mismatch: schema declares {expected}, bound buffer is {actual}"
            ),
        }
    }
}

impl std::error::Error for KernelArgError {}

/// Whether a bound buffer's native element kind meets an argument's schema entry: exact agreement, or
/// the same native word width. `poot`'s movement kernels (slice, reshape-materialize, gather, scatter,
/// `dynamic_update_slice`, concat) are dtype-generic at a fixed word width by design - a slice op moves
/// 4-byte words whether the logical payload is F32 or exact-I32 bits, and the runtime's own buffer
/// storage (a separate, narrower contract; see `poot_target::BufferStorage`) already carries the
/// caller's real logical dtype where that distinction matters. What a kernel dispatch itself can be
/// unsound about is a narrower buffer than the kernel's per-thread indexing assumes (BF16/F16's 2-byte
/// word bound to an F32/I32 4-byte argument, or vice versa) - a real out-of-bounds risk this check must
/// catch; same-width words never are.
fn element_kinds_compatible(expected: ElementKind, actual: ElementKind) -> bool {
    expected == actual || expected.byte_width() == actual.byte_width()
}

/// Check `elements` (one native [`ElementKind`] per bound buffer, in binding order) against an argument
/// `schema`: the one release-build check every dispatch, launch, load and replay entry point named in card
/// 608 runs before any submission. Shared so no runtime re-derives its own count/element comparison.
///
/// A caller holding a `CompiledKernel` passes `kernel.args()`; ROCm's `KernelHandle`/`HsacoModule` carry the
/// schema copied out of the `CompiledKernel` `load_hsaco` received, since a ROCm dispatch's kernarg segment is one
/// opaque byte blob by the time it reaches `RocmContext::dispatch`, with no `CompiledKernel` to ask.
pub fn check_element_schema(
    schema: &[ArgSchema],
    elements: &[ElementKind],
) -> Result<(), KernelArgError> {
    if elements.len() != schema.len() {
        return Err(KernelArgError::Count {
            expected: schema.len(),
            actual: elements.len(),
        });
    }
    for (index, (arg, &actual)) in schema.iter().zip(elements).enumerate() {
        if !element_kinds_compatible(arg.element(), actual) {
            return Err(KernelArgError::ElementKind {
                index,
                expected: arg.element(),
                actual,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(kinds: &[ElementKind]) -> Box<[ArgSchema]> {
        kinds
            .iter()
            .map(|&element| ArgSchema::new(element, ArgAccess::Read))
            .collect()
    }

    #[test]
    fn matching_elements_pass() {
        let schema = schema(&[ElementKind::F32, ElementKind::I32]);
        assert_eq!(
            check_element_schema(&schema, &[ElementKind::F32, ElementKind::I32]),
            Ok(())
        );
    }

    #[test]
    fn fewer_buffers_than_schema_is_a_count_error() {
        let schema = schema(&[ElementKind::F32, ElementKind::F32]);
        assert_eq!(
            check_element_schema(&schema, &[ElementKind::F32]),
            Err(KernelArgError::Count {
                expected: 2,
                actual: 1
            })
        );
    }

    /// A movement kernel typed `Slice<f32>` generically (poot's slice/reshape/concat/scatter bodies)
    /// still accepts an I32-tagged buffer, and vice versa: same 4-byte native word, no OOB risk. Only a
    /// different WIDTH is a schema violation (see `wrong_element_kind_is_reported_at_its_index`).
    #[test]
    fn same_width_f32_and_i32_are_interchangeable() {
        let schema = schema(&[ElementKind::F32, ElementKind::I32]);
        assert_eq!(
            check_element_schema(&schema, &[ElementKind::I32, ElementKind::F32]),
            Ok(())
        );
    }

    #[test]
    fn wrong_element_kind_is_reported_at_its_index() {
        let schema = schema(&[ElementKind::F32, ElementKind::I32]);
        assert_eq!(
            check_element_schema(&schema, &[ElementKind::F32, ElementKind::Bf16]),
            Err(KernelArgError::ElementKind {
                index: 1,
                expected: ElementKind::I32,
                actual: ElementKind::Bf16,
            })
        );
    }
}
