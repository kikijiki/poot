//! Why a verified kernel body cannot be emitted for a target: each refused construct is a variant that
//! holds what was asked for, so a caller matches the construct instead of searching the message.

use poot_kernel_ir::{BinOp, LaneMap, MathOp, ProjectionElem, Ty, WmmaDtype, WmmaShape};
use poot_target::AmdArch;

use crate::CodegenTarget;

/// A construct in a verified body that the target's emitter does not lower.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum EmitRefusal {
    /// A construct the AIE core has no counterpart for.
    #[error(transparent)]
    AieCore(#[from] AieCoreGap),
    /// A vector type on the AIE core, which has none.
    #[error(
        "Ty::Vec{{elem={elem:?}, lanes={lanes}}} on AieCore: vector codegen lowers on SpirvVulkan, NVPTX \
         and AMDGCN only (spec 134 P1)"
    )]
    VectorOnAieCore {
        /// The lane type.
        elem: Ty,
        /// The lane count.
        lanes: u32,
    },
    /// A body narrowed to a 32-bit index width on a target with no narrowed lowering.
    #[error("a 32-bit index width on {target:?}: narrowed index math lowers on NVPTX only")]
    NarrowIndex {
        /// The target asked to emit the body.
        target: CodegenTarget,
    },
    /// An overloaded LLVM intrinsic has no name for a scalar type.
    #[error("no overloaded-intrinsic suffix for the LLVM type `{llty}`")]
    IntrinsicOverload {
        /// The LLVM type's spelling.
        llty: String,
    },
    /// bf16 arithmetic or a bf16 buffer on SPIR-V.
    #[error("bf16 compute is NVPTX-only (SPIR-V needs SPV_KHR_bfloat16, unsupported on the Arc)")]
    Bf16OnSpirv,
    /// A type with no scalar LLVM lowering.
    #[error("scalar type {ty:?}")]
    ScalarType {
        /// The type.
        ty: Ty,
    },
    /// A param that is a reference to something other than a slice.
    #[error("param is &{pointee:?}, expected &[_]")]
    ParamPointee {
        /// What the param refers to.
        pointee: Ty,
    },
    /// A param that is no reference.
    #[error("param type {ty:?}, expected a slice ref")]
    ParamType {
        /// The param's type.
        ty: Ty,
    },
    /// A fixed-size private array on SPIR-V.
    #[error(
        "private array local _{local} ([{len} x _]): the LLVM SPIR-V backend crashes on a \
         dynamically-indexed private array (poot-legacy spec-076); this kernel is NVPTX-only"
    )]
    PrivateArrayOnSpirv {
        /// The local's index.
        local: usize,
        /// The array's length.
        len: u32,
    },
    /// `Len` of a local that is no param, so no length is bound for it.
    #[error("Len of a non-param")]
    LenOfNonParam,
    /// A place whose projection the access does not lower.
    #[error("{access} {projection:?}")]
    Projection {
        /// Which access took the place.
        access: PlaceAccess,
        /// The place's projection.
        projection: Vec<ProjectionElem>,
    },
    /// A vector rvalue whose destination is not a vector.
    #[error("{op} requires a Ty::Vec destination local")]
    VectorDestination {
        /// The rvalue.
        op: &'static str,
    },
    /// A vector extract of a scalar.
    #[error("VectorExtract requires a Ty::Vec operand")]
    VectorExtractOperand,
    /// A SPIR-V buffer of an element type it cannot declare.
    #[error("{} element {ty:?}", if *.vector { "vector buffer" } else { "slice" })]
    BufferElement {
        /// Whether the buffer holds vectors, and the type is their lane type.
        vector: bool,
        /// The element type.
        ty: Ty,
    },
    /// A subgroup exchange of a type it does not carry.
    #[error("SubgroupShuffleXor of a {ty:?}: the exchange carries F32, I32 and U32")]
    SubgroupShuffleType {
        /// The operand's type.
        ty: Ty,
    },
    /// Compare-exchange on SPIR-V.
    #[error(
        "compare-exchange on SpirvVulkan: LLVM 22's SPIR-V backend crashes lowering `cmpxchg` \
         (SPIRVLegalizePointerCast has no handler for the auto-generated `llvm.spv.cmpxchg` intrinsic's \
         ptrcast use) - no valid lowering exists on this toolchain (spec 138 Phase 0 probe); CAS is \
         NVPTX/AMDGCN-only for now"
    )]
    CompareExchangeOnSpirv,
    /// Compare-exchange on a float.
    #[error(
        "{}compare-exchange on {element:?}: CAS is integer-only (LLVM `cmpxchg` rejects float; Vulkan \
         has no float OpAtomicCompareExchange)",
        if *.workgroup { "workgroup " } else { "" }
    )]
    FloatCompareExchange {
        /// Whether the exchange is on workgroup memory.
        workgroup: bool,
        /// The element type.
        element: Ty,
    },
    /// A reinterpretation of low bits on a target with no 16-bit integer.
    #[error("FromLowBits to {to:?} on {target:?}: no 16-bit integer to reinterpret")]
    FromLowBits {
        /// The type reinterpreted to.
        to: Ty,
        /// The target.
        target: CodegenTarget,
    },
    /// An FP8 encode of other than an F32 into its U32 byte carrier.
    #[error("Fp8Encode requires F32 -> U32 byte carrier, got {source_type:?} -> {destination:?}")]
    Fp8EncodeTypes {
        /// The operand's type.
        source_type: Ty,
        /// The destination's type.
        destination: Ty,
    },
    /// A math function with no lowering.
    #[error("transcendental {op:?} (not needed yet)")]
    Transcendental {
        /// The function.
        op: MathOp,
    },
    /// A min or max of vectors.
    #[error(
        "BinOp::{op:?} on a Ty::Vec operand ({llty}): only elementwise Add/Sub/Mul/etc are wired for \
         vectors this increment, not the Min/Max intrinsic path"
    )]
    VectorBinOp {
        /// The operation.
        op: BinOp,
        /// The operand's LLVM type.
        llty: String,
    },
    /// BF16 cooperative-matrix fragments on SPIR-V.
    #[error(
        "SPIR-V/Vulkan cooperative-matrix has no BF16 fragment support (RADV has no \
         VK_KHR_shader_bfloat16 - config 13 is f16xf16->f32); use F16 operands"
    )]
    Bf16FragmentOnSpirv,
    /// A matrix tile shape the target's matrix unit does not have.
    #[error(
        "matrix-fragment shape {shape:?} does not lower on {target:?}: the GPU targets lower \
         WmmaShape::M16N16K16 and the AIE core WmmaShape::M4N8K8"
    )]
    WmmaShape {
        /// The shape asked for.
        shape: WmmaShape,
        /// The target asked to emit it.
        target: CodegenTarget,
    },
    /// A fragment load whose dtype is not the element type of what it loads from.
    #[error(
        "WmmaLoad dtype {dtype:?} does not match the fragment source's element type {element:?} \
         (expected {expected:?}); a mismatched dtype silently reinterprets bits instead of converting \
         them"
    )]
    FragmentElement {
        /// The load's dtype.
        dtype: WmmaDtype,
        /// The element type of the tile or array.
        element: Ty,
        /// The element type the dtype reads.
        expected: Ty,
    },
    /// A `WmmaLoad` of the accumulator on a GPU target.
    #[error(
        "WmmaLoad of an accumulator is lowered for the AIE core only: on {target:?} reload an accumulator \
         from workgroup memory (WmmaLoadLds)"
    )]
    AccumulatorLoad {
        /// The target asked to emit it.
        target: CodegenTarget,
    },
    /// An accumulator tile staged in an LDS array that is not f32.
    #[error("an accumulator fragment tile in LDS must be f32, array {array} holds {element:?}")]
    AccumulatorArray {
        /// The workgroup array.
        array: u8,
        /// Its element type.
        element: Ty,
    },
    /// An AMD GPU without the 16x16x16 matrix unit the tensor-core lowering targets.
    #[error(
        "matrix-core codegen unsupported for AMD target {} (wave {}); only RDNA3/3.5 (gfx11xx, wave32) \
         WMMA and CDNA3 (gfx942, wave64) MFMA 16x16x16 are implemented",
        .arch.mcpu(),
        .arch.wave
    )]
    AmdMatrixUnit {
        /// The GPU's architecture.
        arch: AmdArch,
    },
    /// An accumulator element access (`WmmaElemRead` / `WmmaElemWrite`) whose element index exceeds the
    /// target's per-lane accumulator element count (`4` on wave64 CDNA MFMA).
    #[error(
        "fragment element index {idx} is out of range for {target:?} (a lane holds {elements} accumulator elements)"
    )]
    FragmentElementIndex {
        /// The requested element index.
        idx: u8,
        /// Per-lane accumulator elements on `target`.
        elements: u8,
        /// The target asked to emit it.
        target: CodegenTarget,
    },
    /// Element access to a fragment whose layout the target does not declare.
    #[error(
        "{op} needs a declared accumulator layout (AMDGCN gfx11); {target:?} fragments are opaque: \
         stage the accumulator through WmmaStoreLds / an accumulator WmmaLoadLds instead"
    )]
    OpaqueFragmentLayout {
        /// The statement that names an element of the fragment.
        op: &'static str,
        /// The target.
        target: CodegenTarget,
    },
    /// 4-way signed 8-bit dot-accumulate (`Rvalue::Dot4I8Signed`) on a target without dot4 lowering.
    #[error(
        "Dot4I8Signed is unsupported on {target:?}: requires NVPTX (sm_61+), SPIR-V Vulkan \
         (SPV_KHR_integer_dot_product), or an AMD arch with integer dot4 instructions"
    )]
    IntegerDotUnsupported {
        /// The target asked to emit it.
        target: CodegenTarget,
    },
    /// 16x16x16 signed 8-bit matrix-fragment ops (`WmmaDtype::S8`) on a target without an int8 matrix unit.
    #[error(
        "WmmaDtype::S8 matrix fragments are unsupported on {target:?}: requires NVPTX (sm_80+) \
         or AMDGCN GFX11 wave32"
    )]
    IntMatrixUnsupported {
        /// The target asked to emit it.
        target: CodegenTarget,
    },
    /// `WmmaPackS8` lane map does not match the target's int8 matrix register layout.
    #[error("WmmaPackS8 layout {layout:?} does not match target {target:?}")]
    WmmaPackLayout {
        /// The layout named by the statement.
        layout: LaneMap,
        /// The target asked to emit it.
        target: CodegenTarget,
    },
}

/// What the AIE core lacks: it is one core running a sequential loop over a tile, and the IRON harness
/// does the tiling and data movement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AieCoreGap {
    /// Workgroup-local memory.
    #[error(
        "workgroup-local (LDS) memory on AIE-core: a single AIE core has no shared workgroup memory; tile \
         staging is the IRON harness's L1/L2 ObjectFifo job, not the kernel's"
    )]
    WorkgroupMemory,
    /// Module-level constant tables.
    #[error(
        "constant tables on AIE-core: a single AIE core reads its operands from the tile's L1 buffers, \
         not from module constants"
    )]
    ConstantTables,
    /// A memory fence.
    #[error(
        "memory fence on AIE-core: a single AIE core has no other core to fence against (the kernel must \
         be a sequential loop; data movement is the IRON harness's job)"
    )]
    MemoryFence,
    /// A workgroup barrier.
    #[error(
        "workgroup Barrier on AIE-core: a single AIE core has no workgroup to synchronize (the kernel \
         must be a sequential loop; data movement is the IRON harness's job)"
    )]
    Barrier,
    /// An assert or unreachable trap.
    #[error("Assert/Unreachable trap on AIE-core: not in the AIE-core PoC subset")]
    Trap,
    /// A subgroup exchange.
    #[error("SubgroupShuffleXor on the AIE core: one core has no subgroup to exchange within")]
    Subgroup,
    /// A thread index.
    #[error(
        "thread_index on AIE-core: a single AIE core has no SPMD dispatch id; author the kernel as a \
         sequential loop over the tile (the IRON harness handles tiling + data movement)"
    )]
    ThreadIndex,
    /// Compare-exchange.
    #[error(
        "compare-exchange on AIE-core: a single AIE core has no other CTA to CAS against (the kernel must \
         be a sequential loop; data movement is the IRON harness's job)"
    )]
    CompareExchange,
    /// An add that must not be contracted.
    #[error("BinaryOpNoContract on AieCore: card 628 wires SpirvVulkan/AmdGcn/Nvptx only")]
    NoContractBinaryOp,
    /// A fused multiply-add.
    #[error("MulAdd on AieCore: the fused multiply-add is lowered for the GPU targets only")]
    MulAdd,
    /// An f16 matrix fragment.
    #[error("an f16 matrix fragment on AIE-core: the AIE2p matrix multiply takes bf16 operands")]
    F16Fragments,
    /// An operator that computes with a bf16 value.
    #[error(
        "an operator on a bf16 value on AIE-core: no numerical contract covers scalar bf16 on the core, \
         which loads, stores and converts bf16 and multiplies it in a matrix fragment; convert the operand \
         to f32"
    )]
    Bf16Operator,
}

/// An access that lowers only some place projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceAccess {
    /// An element of a private array local.
    PrivateArray,
    /// An element of a slice param.
    SliceElement,
    /// The elements of a vector load or store.
    Vector,
    /// A cooperative-matrix tile.
    CoopmatTile,
}

impl std::fmt::Display for PlaceAccess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::PrivateArray => "array projection",
            Self::SliceElement => "projection",
            Self::Vector => "vector projection",
            Self::CoopmatTile => "coopmat tile projection",
        })
    }
}

/// Why control-flow structurization failed on a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StructurizeError {
    /// A loop with more than one entry.
    #[error(
        "irreducible control flow (a loop with multiple entries) cannot be structurized for SPIR-V; the \
         kernel subset should only produce reducible CFGs"
    )]
    Irreducible,
    /// The pass kept adding blocks past its budget without reaching a structured body.
    #[error(
        "selection structurization did not converge: the body grew from {entry_blocks} to {blocks} blocks \
         (budget {block_budget})"
    )]
    NotConverged {
        /// The body's block count when the pass started.
        entry_blocks: usize,
        /// Its block count when the pass gave up.
        blocks: usize,
        /// The ceiling it passed.
        block_budget: usize,
    },
}
