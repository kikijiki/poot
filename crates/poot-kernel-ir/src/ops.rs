//! Operands, constants and the scalar operators.

ir_node! {
    /// Binary operators. Signedness (sdiv/udiv, etc.) is taken from the operand `Ty` at emit time.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub enum BinOp {
        /// Addition.
        Add,
        /// Subtraction.
        Sub,
        /// Multiplication.
        Mul,
        /// Division.
        Div,
        /// Remainder.
        Rem,
        /// Bitwise and.
        BitAnd,
        /// Bitwise or.
        BitOr,
        /// Bitwise exclusive or.
        BitXor,
        /// Left shift.
        Shl,
        /// Right shift (arithmetic for signed operands).
        Shr,
        /// The smaller operand.
        Min,
        /// The larger operand.
        Max,
        /// Less than.
        Lt,
        /// Less than or equal.
        Le,
        /// Greater than.
        Gt,
        /// Greater than or equal.
        Ge,
        /// Equal.
        Eq,
        /// Not equal.
        Ne,
    }
}

ir_node! {
    /// Unary operators.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub enum UnOp {
        /// Arithmetic negation.
        Neg,
        /// Logical not on a `Bool`, bitwise not on an integer.
        Not,
    }
}

ir_node! {
    /// Float math ops that lower to LLVM intrinsics. The transcendentals (exp/sin/cos) are split per
    /// backend in `poot-codegen` (NVPTX approx intrinsics vs SPIR-V GLSL.std.450); the IR stays abstract.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum MathOp {
        /// Square root.
        Sqrt,
        /// Absolute value.
        Abs,
        /// Round toward negative infinity.
        Floor,
        /// Round toward positive infinity.
        Ceil,
        /// Round toward zero.
        Trunc,
        /// Round to nearest, ties away from zero.
        Round,
        /// Natural exponential.
        Exp,
        /// Natural logarithm.
        Log,
        /// Sine.
        Sin,
        /// Cosine.
        Cos,
    }
}

ir_node! {
    /// Logical FP8 format carried by format-aware conversion rvalues (spec 149). Names byte semantics only;
    /// target instructions and physical packing stay below this IR.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub enum Fp8Format {
        /// OCP E4M3FN: 4 exponent bits, 3 mantissa bits, finite-only.
        E4M3Fn,
    }
}

ir_node! {
    /// Read-modify-write operations of an atomic.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum AtomicOp {
        /// Atomic add.
        Add,
    }
}

ir_node! {
    /// The scope a [`Statement::Fence`](crate::Statement::Fence) orders memory for (spec 138). `Workgroup` makes LDS and global
    /// stores visible to the calling thread's workgroup (like `Terminator::Barrier`'s scope, without the
    /// execution sync). `Device` makes global memory visible to every workgroup (a producer CTA's plain
    /// global store is otherwise only guaranteed L1-local).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum MemoryScope {
        /// Visible to the calling thread's workgroup.
        Workgroup,
        /// Visible to every workgroup on the device.
        Device,
    }
}

ir_node! {
    /// The ordering a [`Statement::Fence`](crate::Statement::Fence) establishes (spec 138). Only acquire/release are exposed:
    /// RMW/CAS atomics stay `monotonic` and a fence pairs with them, and Vulkan forbids
    /// `SequentiallyConsistent` (same reason `fix_barrier_semantics` strips it from the workgroup barrier).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum MemoryOrdering {
        /// Later accesses may not move before the fence.
        // dead-pub: awaits POOT-1070: acquire fence ordering awaits cooperative-launch cross-block sync (ADR-0042)
        Acquire,
        /// Earlier accesses may not move after the fence.
        // dead-pub: awaits POOT-1070: release fence ordering awaits cooperative-launch cross-block sync (ADR-0042)
        Release,
        /// Both acquire and release.
        // dead-pub: awaits POOT-1070: acquire-release fence ordering awaits cooperative-launch cross-block sync (ADR-0042)
        AcqRel,
    }
}

// --- rvalues ------------------------------------------------------------------------------------
