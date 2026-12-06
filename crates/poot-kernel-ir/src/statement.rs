//! Statements and what each one reads and defines.

use super::{
    FragmentMajor, FragmentRole, Local, MemoryOrdering, MemoryScope, Operand, Place, Rvalue,
    WmmaDtype, WmmaShape, verify,
};

ir_node! {
    /// A non-branching instruction of a basic block.
    #[derive(Clone, PartialEq, Debug)]
    pub enum Statement {
        /// Evaluate the rvalue and store it to the place.
        Assign(Place, Rvalue),
        /// The local's storage begins here.
        StorageLive(Local),
        /// The local's storage ends here.
        StorageDead(Local),
        /// Store `value` to element `idx` of workgroup-local array `array`.
        WorkgroupLocalWrite {
            /// The element index.
            idx: Operand,
            /// The value stored.
            value: Operand,
            /// Which workgroup-local array.
            array: u8,
        },
        /// Store a `Ty::Vec` operand as `lanes` contiguous elements of a scalar-element slice at `place`'s
        /// vector-group index (elements `[i*lanes, i*lanes+lanes)`), naturally aligned like any buffer group.
        /// Unlike [`Rvalue::VectorLoad`] the index counts groups, not elements. `lanes`/`elem` come from
        /// `value`'s type.
        // dead-pub: awaits POOT-144: vector slice store awaits a production vector consumer (spec POOT-134 P1)
        VectorStore {
            /// The slice element group stored to.
            place: Place,
            /// The `Ty::Vec` value stored.
            value: Operand,
        },
        /// Matrix-fragment load (spec 025/154, card 530), executed by the fragment's holder
        /// ([`crate::FragmentHolder`]): one target-neutral op, lowered per target by `poot_codegen::emit`
        /// (AMDGCN/NVPTX WMMA, SPIR-V cooperative matrix, the AIE2p vector registers). `dst`
        /// is a fragment local declared with `role` over `dtype` and `shape` (an `A`/`B` operand row-major,
        /// or the accumulator); the verifier rejects any other declaration. An operand tile holds `dtype`
        /// elements, an accumulator tile f32, which is how a running sum kept in memory continues (the AIE
        /// core's carried contraction run; GPU targets reload an accumulator from workgroup memory with
        /// [`Statement::WmmaLoadLds`] and refuse this role). `tile` is the address of the tile's first element,
        /// a slice element or, for a one-core fragment, a private array element; `stride` the row stride in
        /// elements.
        WmmaLoad {
            /// Which fragment `dst` is.
            role: FragmentRole,
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// The place of the tile's first element.
            tile: Place,
            /// The row stride, in elements.
            stride: u32,
            /// The fragment local filled.
            dst: Local,
        },
        /// `dst = a * b + c` (fused). `a`/`b` are declared A/B fragments of `dtype`, `c`/`dst` the f32
        /// accumulator fragment of that `dtype` (every target implemented today only has an f32-accumulate
        /// WMMA/coopmat instruction for `dtype`). `c` and `dst` may be one local: the in-place accumulation of
        /// a K-loop, which every target carries across the back-edge in the fragment's variable.
        WmmaMma {
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// The `A` fragment.
            a: Local,
            /// The `B` fragment.
            b: Local,
            /// The accumulator added to the product.
            c: Local,
            /// The accumulator fragment written.
            dst: Local,
        },
        /// Store the f32 accumulator fragment `src` to a slice tile.
        WmmaStore {
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// The slice element place of the tile's first element.
            tile: Place,
            /// The row stride, in elements.
            stride: u32,
            /// The accumulator fragment stored.
            src: Local,
        },
        /// Seed a zero-valued f32 accumulator fragment (card 154, extended to every target by card 530): a
        /// fragment value has no addressable components a scalar `Assign` could zero lane by lane, so
        /// every target seeds it through one op. Lowers to `OpCompositeConstruct` on SPIR-V (extended by
        /// `SPV_KHR_cooperative_matrix` to broadcast a scalar into every component) and a zero vector/struct
        /// constant on AMDGCN/NVPTX (no device instruction; the fragment register group starts as literal
        /// zero bits).
        WmmaZero {
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// The accumulator fragment zeroed.
            dst: Local,
        },
        /// Load a fragment from a workgroup-local (LDS) `array`: the LDS analog of `WmmaLoad`, with the tile's
        /// first element at index `base` and tile layout `major` (the fragment-IR contract of POOT-1432).
        /// `role` selects an `A`/`B` operand (the array holds `dtype`) or the f32 accumulator (the array holds
        /// f32; a `Opaque` target reloads a scaled accumulator this way). For an `A`/`B` role `dst` is declared
        /// with `major` as its layout, which the multiply is specialised on.
        WmmaLoadLds {
            /// Which fragment `dst` is.
            role: FragmentRole,
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// Which workgroup-local array.
            array: u8,
            /// The array index of the tile's first element.
            base: Operand,
            /// The tile's memory layout.
            major: FragmentMajor,
            /// The stride between rows (`Row`) or columns (`Col`), in elements.
            stride: u32,
            /// The fragment local filled.
            dst: Local,
        },
        /// Store the f32 accumulator fragment `src` to a workgroup-local (LDS) `array` of f32, the tile's first
        /// element at index `base`, with tile layout `major`. The epilogue and the `Opaque`-layout element
        /// access stage an accumulator in LDS this way.
        WmmaStoreLds {
            /// The operand element dtype.
            dtype: WmmaDtype,
            /// The tile shape.
            shape: WmmaShape,
            /// Which workgroup-local array.
            array: u8,
            /// The array index of the tile's first element.
            base: Operand,
            /// The tile's memory layout.
            major: FragmentMajor,
            /// The stride between rows (`Row`) or columns (`Col`), in elements.
            stride: u32,
            /// The accumulator fragment stored.
            src: Local,
        },
        /// `dst = accumulator element `idx` of this lane` under the declared [`accumulator_map`](crate::accumulator_map): a per-lane
        /// register read, so it is not collective. Only targets that publish the map lower it (AMDGCN gfx11);
        /// the others refuse it with a typed error, and the verifier refuses it on a shape the map does not
        /// describe (a one-core fragment's registers have no per-lane address).
        WmmaElemRead {
            /// The accumulator fragment read.
            src: Local,
            /// The element, in `0..accumulator_map::ELEMENTS_PER_LANE`.
            idx: u8,
            /// The f32 local written.
            dst: Local,
        },
        /// Overwrite accumulator element `idx` of this lane (under the declared [`accumulator_map`](crate::accumulator_map)) with the
        /// f32 `value`, so a softmax or epilogue runs on the fragment in place. Per-lane, not collective.
        WmmaElemWrite {
            /// The accumulator fragment updated.
            dst: Local,
            /// The element, in `0..accumulator_map::ELEMENTS_PER_LANE`.
            idx: u8,
            /// The f32 value stored.
            value: Operand,
        },
        /// A scoped memory-ordering fence with no control-flow effect (spec 138), hence a `Statement`.
        /// Lowers to one LLVM `fence` scoped by `scope`/`ordering`; see `emit_statement`'s
        /// `Statement::Fence` arm for the per-target syncscope mapping. AieCore rejects it by name (one AIE
        /// core has nothing to fence against, like Barrier/CAS).
        // dead-pub: awaits POOT-1070: scoped memory fence awaits cooperative-launch cross-block sync (ADR-0042)
        Fence {
            /// How far the fence's effects are visible.
            scope: MemoryScope,
            /// The ordering established.
            ordering: MemoryOrdering,
        },
        /// An instruction-scheduling boundary: the target compiler keeps every instruction of the statements
        /// before it ahead of every instruction of the statements after it in its schedule. It orders issue
        /// only: it is not a memory fence (no access becomes visible earlier), not a barrier (no lane waits)
        /// and changes no value, so it may sit anywhere, under divergent control flow included. A schedule
        /// states with it an order the compiler's own latency and register heuristics would undo, such as the
        /// next round's loads issued ahead of the current round's multiplies (`poot-kernelgen`'s pipelined
        /// contraction). AMDGCN lowers it to `llvm.amdgcn.sched.barrier(0)`; a target whose compiler takes no
        /// such order (NVPTX's `ptxas`, a SPIR-V driver, the AIE core) and the interpreter run it as nothing.
        SchedulingBoundary,
    }
}

impl Statement {
    /// Every local this statement reads: its operands, the base and indexes of the places it reads or writes
    /// through, and the fragments it consumes (an in-place element write reads its accumulator).
    pub fn for_each_read(&self, mut f: impl FnMut(Local)) {
        verify::stmt_uses(self, &mut f);
    }

    /// Every local this statement defines as a whole: the bare local an `Assign` writes, or the fragment a
    /// `Wmma*` statement fills. A store through a projection defines none.
    pub fn for_each_def(&self, mut f: impl FnMut(Local)) {
        verify::stmt_defs(self, &mut f);
    }
}

// --- verification -------------------------------------------------------------------------------
