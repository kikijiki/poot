//! Index axes, terminators, declarations and the [`Body`].

use super::{BlockId, Local, Operand, Place, Statement, Ty};

ir_node! {
    /// A dispatch-id axis. The only "call" in the subset is `thread_index*()`, hence a dedicated terminator.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum IndexAxis {
        /// The global thread id, x.
        X,
        /// The global thread id, y.
        Y,
        /// The global thread id, z.
        Z,
        /// The thread id within its workgroup, x.
        LocalX,
        /// The thread id within its workgroup, y.
        LocalY,
        /// The thread id within its workgroup, z.
        LocalZ,
        /// The workgroup id, x.
        GroupX,
        /// The workgroup id, y.
        GroupY,
        /// The workgroup id, z.
        GroupZ,
    }
}

ir_node! {
    /// The branches of a [`Terminator::SwitchInt`].
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct SwitchTargets {
        /// `(value, target)` pairs.
        pub branches: Vec<(u128, BlockId)>,
        /// The block taken when no branch value matches.
        pub otherwise: BlockId,
    }
}

ir_node! {
    /// How control leaves a basic block.
    #[derive(Clone, PartialEq, Debug)]
    pub enum Terminator {
        /// Unconditional jump.
        Goto {
            /// The block jumped to.
            target: BlockId,
        },
        /// Branch on an integer or boolean value.
        SwitchInt {
            /// The value switched on.
            discr: Operand,
            /// The branches and the fall-through block.
            targets: SwitchTargets,
        },
        /// Write the dispatch id for `dim` into `destination`, then go to `target`.
        ThreadIndexCall {
            /// Where the dispatch id is written.
            destination: Place,
            /// Which dispatch-id axis.
            dim: IndexAxis,
            /// The block continued in.
            target: BlockId,
        },
        /// Workgroup barrier, then `target`.
        Barrier {
            /// The block continued in once every lane arrived.
            target: BlockId,
        },
        /// Return from the kernel.
        Return,
        /// An unrecoverable kernel-subset fault (a failed `Assert` or a reached `Unreachable`): the device
        /// aborts instead of continuing with whatever the kernel had computed so far (card 531c).
        /// No successors. `code` is a body-local, 1-based id naming which trap site this is (assigned in
        /// program order by the importer; 0 is reserved to mean "no fault" in the SpirvVulkan error word
        /// below, so a real code is never 0). `codegen` lowers this to a real device trap on ROCm/PTX; on
        /// SpirvVulkan, which has no compute trap instruction, it atomically writes `code` to a reserved
        /// per-dispatch error-word buffer and returns, and the executor (`poot-wgpu-runtime`/`poot-wgpu-device`) checks
        /// that word at its existing sync point and turns a nonzero value into a typed fault naming the
        /// kernel and this code (card 531c decision 3).
        Trap {
            /// The body-local, 1-based id of this trap site.
            code: u32,
        },
    }
}

// --- the body -----------------------------------------------------------------------------------

ir_node! {
    /// A local's declared type and mutability.
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct LocalDecl {
        /// The local's type.
        pub ty: Ty,
        /// Whether the local is declared `mut`.
        pub mutable: bool,
    }
}

ir_node! {
    /// A workgroup-local (LDS) array. Element type is part of the declaration (an f32 tile and a u32
    /// scratch cannot share one array).
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct WorkgroupLocalDecl {
        /// The element type.
        pub elem_ty: Ty,
        /// The element count.
        pub len: u32,
    }
}

ir_node! {
    /// A constant table: read-only `u32` words fixed at kernel-generation time, readable by any
    /// thread at a dynamic index ([`Rvalue::ConstantTableRead`](crate::Rvalue::ConstantTableRead)). The value tables of the packed
    /// formats are the use: the lattice grids (`IQ2_XS`, `IQ3_XXS`, `IQ3_S`) and the 16-entry codebook
    /// (`IQ4_NL`, `IQ4_XS`), where one cached load replaces a select tree over immediates. They are the
    /// same for every launch, so they belong to the kernel and not to a buffer the launch binds.
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct ConstantTableDecl {
        /// The table's words.
        pub words: Vec<u32>,
    }
}

ir_node! {
    /// A straight-line run of statements ending in one terminator.
    #[derive(Clone, PartialEq, Debug)]
    pub struct BasicBlock {
        /// The straight-line statements, in order.
        pub statements: Vec<Statement>,
        /// How control leaves the block.
        pub terminator: Terminator,
    }
}

ir_node! {
    /// The bound a body's builder proves for every [`Ty::Usize`] value the body forms (POOT-1405): each is
    /// below `scale * n + slack`, where `n` is the largest element count bound to any of the body's params. A
    /// builder states it only for a body whose indices are formed from its launch, its metadata and its
    /// buffers' lengths, never from values it reads out of a buffer.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub struct IndexBound {
        /// Index units per element of the longest param (e.g. 2 for packed 16-bit elements, 1 for word-addressed
        /// packed sources and f32).
        pub scale: u32,
        /// The overshoot past `scale * n` the body's own loop structure adds (a run that starts past the end).
        pub slack: u32,
    }
}

impl IndexBound {
    /// The largest index a 32-bit [`IndexWidth::U32`] body may form: a signed 32-bit GEP index stays
    /// non-negative below it.
    pub const U32_LIMIT: u64 = i32::MAX as u64;

    /// Whether every index stays within [`Self::U32_LIMIT`] when the longest param bound holds `elems`
    /// elements.
    pub fn fits_u32(self, elems: u64) -> bool {
        u64::from(self.scale)
            .checked_mul(elems)
            .and_then(|scaled| scaled.checked_add(u64::from(self.slack)))
            .is_some_and(|max| max <= Self::U32_LIMIT)
    }
}

ir_node! {
    /// The integer width [`Ty::Usize`] lowers to in one body (POOT-1405).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
    pub enum IndexWidth {
        /// The target's own index type: 64-bit on NVPTX and AMDGPU, 32-bit on SPIR-V and the AIE core.
        #[default]
        Native,
        /// 32-bit index math, planned for a dispatch whose bound lengths the planner proved keep every index
        /// within [`IndexBound::U32_LIMIT`] under the body's bound. A runtime refuses a binding that breaks
        /// it (`poot_codegen::CompiledKernel::index_width`).
        U32(IndexBound),
    }
}

ir_node! {
    /// Who unrolls the loops of one body (POOT-1428).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
    pub enum Unrolling {
        /// The target's backend unrolls as it sees fit.
        #[default]
        Backend,
        /// The generator unrolled the body's loops to what its register tiles hold, so the backend must not
        /// unroll them again: a second unrolling hoists the operand loads of every copy ahead of the FMAs and
        /// takes a register-tiled body past the register file (spills in the hot loops).
        Generator,
    }
}

ir_node! {
    /// One lowered `#[kernel]` function.
    #[derive(Clone, PartialEq, Debug)]
    pub struct Body {
        /// The kernel function's name.
        pub name: String,
        /// Number of kernel parameters (locals `_1..=param_count`).
        pub param_count: u32,
        /// Every local, indexed by [`Local::index`]; `_0` is the return place.
        pub locals: Vec<LocalDecl>,
        /// Every basic block, indexed by [`BlockId::index`]; block 0 is the entry.
        pub blocks: Vec<BasicBlock>,
        /// Workgroup shape (x, y, z); defaults to (64, 1, 1).
        pub workgroup_size: [u32; 3],
        /// The workgroup-local (LDS) arrays.
        pub workgroup_locals: Vec<WorkgroupLocalDecl>,
        /// The constant tables.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        pub constant_tables: Vec<ConstantTableDecl>,
        /// The width [`Ty::Usize`] lowers to; [`IndexWidth::Native`] unless the planner narrowed this
        /// dispatch.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "IndexWidth::is_native")
        )]
        pub index_width: IndexWidth,
        /// Who unrolls the body's loops: the backend unless the generator did it already.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Unrolling::is_backend")
        )]
        pub unrolling: Unrolling,
    }
}

impl Unrolling {
    /// Whether this is the backend's own choice: a body serializes its unrolling only when the generator owns
    /// it, so every other body keeps its serialized form.
    #[cfg(feature = "serde")]
    fn is_backend(&self) -> bool {
        *self == Unrolling::Backend
    }
}

impl IndexWidth {
    /// Whether this is the target's own index type: a body serializes its width only when narrowed, so every
    /// native body keeps its serialized form.
    #[cfg(feature = "serde")]
    fn is_native(&self) -> bool {
        *self == IndexWidth::Native
    }
}

impl Body {
    /// A body with the default 64x1x1 workgroup and no LDS.
    pub fn new(
        name: impl Into<String>,
        param_count: u32,
        locals: Vec<LocalDecl>,
        blocks: Vec<BasicBlock>,
    ) -> Self {
        Body {
            name: name.into(),
            param_count,
            locals,
            blocks,
            workgroup_size: [64, 1, 1],
            workgroup_locals: Vec::new(),
            constant_tables: Vec::new(),
            index_width: IndexWidth::Native,
            unrolling: Unrolling::Backend,
        }
    }

    /// The parameter locals, in order (`_1..=param_count`).
    pub fn params(&self) -> impl Iterator<Item = Local> + '_ {
        (1..=self.param_count).map(|i| Local { index: i })
    }

    /// The declared type of `l`.
    pub fn local_ty(&self, l: Local) -> &Ty {
        &self.locals[l.index as usize].ty
    }

    /// Whether any block ends in a [`Terminator::Trap`] (a failed `Assert` or a reached `Unreachable`
    /// somewhere in the body). SpirvVulkan codegen and the runtime consult this to decide whether the
    /// kernel needs the reserved per-dispatch error-word buffer (card 531c).
    pub fn has_trap(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| matches!(b.terminator, Terminator::Trap { .. }))
    }
}
