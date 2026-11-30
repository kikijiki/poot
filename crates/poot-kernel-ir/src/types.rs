//! Locals, blocks, types, places and the lane and alignment constants.

use super::FragmentTy;

// --- identifiers --------------------------------------------------------------------------------

ir_node! {
    /// A MIR local. `_0` is the return place, `_1..=param_count` are the params in order, the rest are
    /// temporaries.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub struct Local {
        /// Position in [`Body::locals`](crate::Body::locals).
        pub index: u32,
    }
}

ir_node! {
    /// A basic block, by position in [`Body::blocks`](crate::Body::blocks).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub struct BlockId {
        /// Position in [`Body::blocks`](crate::Body::blocks).
        pub index: u32,
    }
}

// --- types --------------------------------------------------------------------------------------

ir_node! {
    /// The tiny type lattice poot lowers. The u8/i8/u16/i16/u64/i64 widths are out of subset and rejected at import.
    #[derive(Clone, PartialEq, Eq, Debug, Hash)]
    pub enum Ty {
        /// The zero-sized unit type, the return type of a kernel.
        Unit,
        /// A boolean.
        Bool,
        /// The index type: a slice length or element index.
        Usize,
        /// IEEE binary16 float.
        F16,
        /// bfloat16 (LLVM `bfloat`, spec 024). Arithmetic widens to f32 and accumulates in f32, narrowing to bf16 on store.
        BF16,
        /// IEEE binary32 float.
        F32,
        /// IEEE binary64 float.
        F64,
        /// Signed 32-bit integer.
        I32,
        /// Unsigned 32-bit integer.
        U32,
        /// A reference to `pointee`; a kernel buffer parameter is a reference to a [`Ty::Slice`].
        Ref {
            /// Whether the reference is `&mut`.
            mutable: bool,
            /// The referenced type.
            pointee: Box<Ty>,
        },
        /// A slice of the element type; the buffer a kernel parameter binds.
        Slice(Box<Ty>),
        /// A fixed-size private (per-thread) array, e.g. flash attention's `o[head_dim]` accumulator.
        /// Lowers to an `alloca [len x elem]` on NVPTX; the LLVM SPIR-V backend crashes on a
        /// dynamically-indexed private array (poot-legacy spec-076), so SpirvVulkan rejects it.
        Array {
            /// The element type.
            elem: Box<Ty>,
            /// The fixed element count.
            len: u32,
        },
        /// A fixed-lane SIMD vector (spec 134 P1): `lanes` is 2 or 4, `elem` a scalar numeric type.
        /// Backend-neutral (no wave width baked in). `poot-codegen` lowers it to LLVM `<lanes x elem>` on
        /// SpirvVulkan and NVPTX (AMDGCN and the AIE core emit a named `Unsupported` diagnostic, see
        /// emit.rs). `Rvalue::VectorLoad`/`Statement::VectorStore` read/write a scalar-element slice
        /// `lanes` elements at a time; `Rvalue::VectorExtract` reads one lane.
        Vec {
            /// The scalar element type.
            elem: Box<Ty>,
            /// The lane count, 2 or 4.
            lanes: u32,
        },
        /// A subgroup-collective matrix fragment (spec 025/154, cards 530/663): one opaque value spread across
        /// the lanes of a [`COLLECTIVE_LANES`]-lane group, never a scalar. The declared type is the
        /// fragment's whole identity (role, operand dtype, tile); the verifier checks every producer and
        /// consumer against it, and codegen allocates the local from it.
        Fragment(FragmentTy),
    }
}

/// The byte alignment every buffer an executor binds to a kernel parameter starts at (POOT-1405): an executor binds
/// a buffer at its allocation base, never at an offset into it, so this is a floor every native allocator meets
/// (`cuMemAlloc` returns 256-byte aligned memory). A kernel relies on it: an [`Rvalue::VectorLoad`](crate::Rvalue::VectorLoad) that proves its
/// element index is a multiple of its `align_bytes` is stamped with that alignment, at most this one. An executor
/// whose binding would break it refuses the dispatch (the PTX runtime's kernel-argument packing).
pub const BUFFER_PARAM_ALIGN: u64 = 16;

/// The lane count of a collective scope: one 32-lane subgroup (an NVPTX warp, a gfx11 wave32, a Vulkan
/// subgroup of size 32), or half of a wider one. Every `Wmma*` statement over a
/// [`FragmentHolder::Subgroup`](crate::FragmentHolder::Subgroup) fragment and every
/// [`Rvalue::SubgroupShuffleXor`](crate::Rvalue::SubgroupShuffleXor) is executed by all of these lanes together or by none; the verifier proves
/// it (`Body::verify`'s collective-participation check).
pub const COLLECTIVE_LANES: u32 = 32;

impl Ty {
    /// Whether the type is a float scalar, or a vector of one.
    pub fn is_float(&self) -> bool {
        match self {
            Ty::F16 | Ty::BF16 | Ty::F32 | Ty::F64 => true,
            Ty::Vec { elem, .. } => elem.is_float(),
            _ => false,
        }
    }
    /// The bytes one buffer element of this scalar type occupies, `None` for a type no buffer holds.
    pub fn buffer_element_bytes(&self) -> Option<u32> {
        match self {
            Ty::F16 | Ty::BF16 => Some(2),
            Ty::F32 | Ty::I32 | Ty::U32 => Some(4),
            Ty::F64 => Some(8),
            _ => None,
        }
    }
    /// Whether the type is a signed integer scalar, or a vector of one.
    pub fn is_signed_int(&self) -> bool {
        match self {
            Ty::I32 => true,
            Ty::Vec { elem, .. } => elem.is_signed_int(),
            _ => false,
        }
    }
}

// --- places, operands, constants ----------------------------------------------------------------

ir_node! {
    /// A projection step off a base local: a deref or an index by another local. `(*c)[i]` is
    /// `[Deref, Index(i)]`.
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub enum ProjectionElem {
        /// Dereference the reference or slice the place currently names.
        Deref,
        /// Index the array or slice by the value of a local.
        Index(Local),
    }
}

ir_node! {
    /// A memory location: a local plus a projection.
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct Place {
        /// The base local.
        pub local: Local,
        /// The projection steps applied to the base, in order.
        pub projection: Vec<ProjectionElem>,
    }
}

impl Place {
    /// The place naming `local` itself, with no projection.
    pub fn local(local: Local) -> Self {
        Place {
            local,
            projection: Vec::new(),
        }
    }
}

ir_node! {
    /// A scalar constant.
    #[derive(Clone, PartialEq, Debug)]
    pub enum Constant {
        /// A boolean.
        Bool(bool),
        /// An index-sized unsigned integer.
        Usize(u64),
        /// A signed 32-bit integer.
        I32(i32),
        /// An unsigned 32-bit integer.
        U32(u32),
        /// A 32-bit float.
        F32(f32),
        /// A 64-bit float.
        F64(f64),
    }
}

ir_node! {
    /// A value read: a place or a constant.
    #[derive(Clone, PartialEq, Debug)]
    pub enum Operand {
        /// Read the place, leaving it valid.
        Copy(Place),
        /// Read the place, which is dead afterwards.
        Move(Place),
        /// A constant.
        Const(Constant),
    }
}

// --- operators ----------------------------------------------------------------------------------
