//! The instruction set: the right-hand side of an assignment.

use super::{AtomicOp, BinOp, Fp8Format, MathOp, Operand, Place, Ty, UnOp};

ir_node! {
    /// The instruction set (the right-hand side of an `Assign`), limited to the supported kernel subset.
    #[derive(Clone, PartialEq, Debug)]
    pub enum Rvalue {
        /// The operand itself.
        Use(Operand),
        /// `op` applied to two operands of one type.
        BinaryOp(BinOp, Operand, Operand),
        /// A float `Add`/`Sub`/`Mul` marked to forbid fused multiply-add contraction with any op it
        /// produces or consumes (card 628; dquant.md section 7, R1). A backend compiler
        /// contracts `fmul`+`fadd`/`fsub` into an FMA by default on some paths (NVPTX's downstream `ptxas`
        /// `-fmad`, RADV/ACO's SPIR-V contraction), which changes rounding and breaks bit-exact decode
        /// against the 541 CPU oracle for the min formats (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K). Every backend's
        /// codegen honours this marker: SPIR-V decorates the result `NoContraction`, AMDGCN and NVPTX lower
        /// it as an LLVM constrained floating-point intrinsic under `strictfp` (contraction- and
        /// reassociation-immune regardless of the backend's own default). `op` is `Add`, `Sub` or `Mul`
        /// only, and the operand type must be float (`Body::verify`). Opt-in per instruction: an ordinary
        /// `Rvalue::BinaryOp` keeps today's contraction-eligible codegen (no across-the-board performance
        /// change) - only the packed-dequant decode formula (dquant.md 3.3) opts in.
        BinaryOpNoContract(BinOp, Operand, Operand),
        /// `a * b + c` with one rounding: a fused multiply-add, on every backend (the interpreter's
        /// `f32::mul_add`). A body that wants the fused accumulate states it here, so it does not depend on a
        /// backend contracting an `fmul` feeding an `fadd` (AMDGCN never does). The three operands and the
        /// result are `F32`.
        MulAdd(Operand, Operand, Operand),
        /// 4-way signed 8-bit integer dot-product accumulate (`dp4a` / `sudot4` / `SPV_KHR_integer_dot_product`):
        /// `acc.wrapping_add(sum_{i=0..4} (a_byte_i as i8 as i32) * (b_byte_i as i8 as i32))`.
        /// `a` and `b` are `Ty::U32` (4 packed little-endian signed bytes each), `acc` is `Ty::I32`, and the
        /// result is `Ty::I32`.
        Dot4I8Signed {
            /// First packed 4x`i8` operand (`Ty::U32`).
            a: Operand,
            /// Second packed 4x`i8` operand (`Ty::U32`).
            b: Operand,
            /// Running accumulator (`Ty::I32`).
            acc: Operand,
        },
        /// `op` applied to one operand.
        UnaryOp(UnOp, Operand),
        /// A float math function of one operand.
        MathUnary(MathOp, Operand),
        /// Slice length (`c.len()`), mirrors MIR `Rvalue::Len`.
        Len(Place),
        /// Value-converting numeric cast.
        Cast {
            /// The type converted to.
            to: Ty,
            /// The value converted.
            operand: Operand,
        },
        /// The `F32` operand, which holds a value of the two-byte float `to` (`F16` or `BF16`) widened to f32,
        /// as that `to` value: an exact narrowing that never rounds, unlike a [`Rvalue::Cast`] to `to`, which
        /// rounds to nearest even and so lowers to a rounding sequence on a target without a native rounding
        /// conversion (the AMDGCN bf16 cast). A producer narrows this way a value it has rounded itself (the
        /// operand rounding of `poot-kernelgen`'s `precision` module), so the value is rounded once. A NaN is a
        /// value of `to` only with its payload in the bits `to` keeps (the canonical quiet NaN `0x7fc0_0000` is).
        /// An operand that is not a `to` value is a kernel bug: the interpreter faults on it, a device keeps
        /// some nearby bits.
        Narrow {
            /// The two-byte float type narrowed to.
            to: Ty,
            /// The `F32` value narrowed.
            operand: Operand,
        },
        /// The two-byte float `to` (`F16` or `BF16`) whose bits are the low 16 bits of the `U32` operand, whose
        /// high 16 bits are zero: an element of a packed word (POOT-1458). No value conversion: a following `Cast`
        /// to f32 widens it, which a target with a native conversion lowers to one instruction. A target without
        /// a 16-bit type to reinterpret into (SPIR-V) refuses it in codegen; the interpreter decodes the bits.
        FromLowBits {
            /// The two-byte float type reinterpreted as.
            to: Ty,
            /// The `U32` word whose low half is reinterpreted.
            operand: Operand,
        },
        /// Pack two two-byte floats of one type (`F16` or `BF16`) into one `U32` word (`low` in bits `0..16`,
        /// `high` in bits `16..32`), with no value conversion in codegen (the `f32`-backed reference interpreter
        /// re-encodes via `f32_to_f16` / `f32_to_bf16`, quieting signaling NaNs). Used to stage pairs of narrow
        /// operands into a shared `U32` workgroup-local array so an `Opaque` fragment's `F32` scratch can alias
        /// the dead operand storage after the `K` loop without pointer bitcasts or `Int16` capability on SPIR-V.
        PackHalves {
            /// The two-byte float placed in bits `0..16`.
            low: Operand,
            /// The two-byte float placed in bits `16..32`.
            high: Operand,
        },
        /// Bit reinterpret (`f32::from_bits`), no value conversion.
        Bitcast {
            /// The type reinterpreted as.
            to: Ty,
            /// The value reinterpreted.
            operand: Operand,
        },
        /// `if condition { if_true } else { if_false }` over a scalar of any type, as a hardware select: the
        /// chosen operand moves to the result bit for bit and the other is never read as a number, so a NaN
        /// payload, an infinity or `-0.0` passes through (or stays out) unchanged at every width, including
        /// the two-byte floats that have no integer type here to mask through. `condition` is a `Bool`; the
        /// two branches have one scalar type, which is the result's.
        Select {
            /// The `Bool` that picks the branch.
            condition: Operand,
            /// The result when `condition` holds.
            if_true: Operand,
            /// The result when `condition` does not hold.
            if_false: Operand,
        },
        /// Encode an f32 to the low 8 bits of a `U32` byte carrier using `format` semantics. Packed-word
        /// lane insertion happens outside this rvalue. FP8 is never a scalar `Ty`.
        Fp8Encode {
            /// The FP8 format encoded to.
            format: Fp8Format,
            /// The f32 value encoded.
            operand: Operand,
        },
        /// Read element `idx` of workgroup-local (LDS) array `array`.
        WorkgroupLocalRead {
            /// The element index.
            idx: Operand,
            /// Which workgroup-local array.
            array: u8,
        },
        /// Read word `idx` of constant table `table` ([`Body::constant_tables`](crate::Body::constant_tables)): a `U32`. The table
        /// is read-only and the same for every thread, so the result depends only on `idx`.
        ///
        /// `idx` must be below the table's length: the load is an `inbounds` GEP, so an out-of-range
        /// dynamic index is undefined behaviour (poison), not a clamped or zero read. The producer
        /// guarantees the bound.
        ConstantTableRead {
            /// The word index.
            idx: Operand,
            /// Which constant table.
            table: u8,
        },
        /// Atomic on workgroup-local array `array` at `idx`.
        // dead-pub: awaits POOT-144: workgroup-local atomic awaits two-level subgroup reduction compaction (spec POOT-134 FR-006)
        WorkgroupLocalAtomic {
            /// The element index.
            idx: Operand,
            /// The operand of the atomic.
            value: Operand,
            /// The atomic operation.
            op: AtomicOp,
            /// Which workgroup-local array.
            array: u8,
        },
        /// Atomic on a global slice element.
        GlobalAtomic {
            /// The slice element operated on.
            place: Place,
            /// The operand of the atomic.
            value: Operand,
            /// The atomic operation.
            op: AtomicOp,
        },
        /// Compare-and-swap on workgroup-local (LDS) array `array` at `idx`: replace the cell with `desired`
        /// if it holds `expected`, returning the old value (spec 138). Separate from `AtomicOp` because CAS
        /// takes two value operands. Integer-only in codegen (LLVM `cmpxchg` rejects float; Vulkan has no
        /// float `OpAtomicCompareExchange`).
        // dead-pub: awaits POOT-1070: workgroup compare-exchange awaits cooperative-launch cross-block sync (ADR-0042)
        WorkgroupLocalCompareExchange {
            /// The element index.
            idx: Operand,
            /// The value the cell must hold for the swap to happen.
            expected: Operand,
            /// The value stored on a match.
            desired: Operand,
            /// Which workgroup-local array.
            array: u8,
        },
        /// Compare-and-swap on a global slice element: replace `place` with `desired` if it holds
        /// `expected`, returning the old value (spec 138). Integer-only in codegen (see `WorkgroupLocalCompareExchange`).
        // dead-pub: awaits POOT-1070: global compare-exchange awaits cooperative-launch cross-block sync (ADR-0042)
        GlobalCompareExchange {
            /// The slice element operated on.
            place: Place,
            /// The value the element must hold for the swap to happen.
            expected: Operand,
            /// The value stored on a match.
            desired: Operand,
        },
        /// Load `lanes` contiguous elements of a scalar-element slice as one `Ty::Vec` value (spec 134,
        /// FR-001). `place` must project a slice-typed local at `[Deref, Index(i)]`; `i` is the **element**
        /// index of the first lane (elements `[i, i+lanes)`). `lanes`/`elem` come from the destination
        /// local's declared `Ty::Vec`. `align_bytes` is the alignment the emitter proved for the load's byte
        /// address: `i * size_of(elem)` is a multiple of it, and the buffer itself starts on
        /// [`BUFFER_PARAM_ALIGN`](crate::BUFFER_PARAM_ALIGN). The verifier bounds it (a power of two, from the element size up to
        /// [`BUFFER_PARAM_ALIGN`](crate::BUFFER_PARAM_ALIGN)); the interpreter faults a load whose index breaks it, so a wrong proof is a
        /// test failure, not a device fault. Codegen stamps it on the load: a load as wide as its alignment is
        /// one vector instruction, a narrower proof keeps a vector value but is no wider than that
        /// alignment allows. Whether one param may also be read element by element, with the load still one
        /// vector load, is the target's `poot_codegen::CodegenSupport::mixed_vector_reads`; where it is absent
        /// codegen reads the lanes as scalars, with the same values.
        VectorLoad {
            /// The slice element group loaded.
            place: Place,
            /// The alignment, in bytes, of the load's address.
            align_bytes: u32,
        },
        /// Broadcast a scalar operand to every lane of the destination's declared `Ty::Vec` type.
        VectorSplat(Operand),
        /// Lane `lane` of a `Ty::Vec` operand, a scalar of its element type (spec 134 FR-002: the lane is a
        /// constant, below the vector's lane count).
        VectorExtract {
            /// The vector read.
            vector: Operand,
            /// The lane read.
            lane: u32,
        },
        /// `value` as held by the lane whose `LocalX` is this lane's `LocalX ^ mask`: a subgroup-collective
        /// butterfly exchange of a scalar `F32`, `I32` or `U32`, which is also the result's type. `mask` is a
        /// constant below [`COLLECTIVE_LANES`](crate::COLLECTIVE_LANES), so the lanes that exchange always sit in one aligned run of
        /// [`COLLECTIVE_LANES`](crate::COLLECTIVE_LANES) consecutive `LocalX`. Every lane of that run executes the shuffle together or
        /// none does (the verifier proves it, like a `Wmma*` statement), and the node carries no subgroup
        /// size.
        SubgroupShuffleXor {
            /// The value this lane contributes.
            value: Operand,
            /// The lane distance exchanged, below [`COLLECTIVE_LANES`](crate::COLLECTIVE_LANES).
            mask: u32,
        },
    }
}

// --- statements + terminators -------------------------------------------------------------------
