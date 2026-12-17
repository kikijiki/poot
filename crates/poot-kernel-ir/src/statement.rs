//! Statements and what each one reads and defines.

use super::{
    FragmentMajor, FragmentRole, LaneMap, Local, MemoryOrdering, MemoryScope, Operand, Place,
    ProjectionElem, Rvalue, Terminator, WmmaDtype, WmmaMat, WmmaShape,
};

ir_node! {
    /// Cache-level hint for [`Statement::AsyncCopyGlobalToLds`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum AsyncCopyCache {
        /// Cache at all levels (`.ca` on NVPTX: L1 + L2; legal for 4, 8, and 16-byte copies).
        CacheAll,
        /// Bypass L1 and cache in L2/global only (`.cg` on NVPTX; legal only for 16-byte copies).
        BypassL1,
    }
}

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
        /// Pack per-lane `Ty::U32` (`s8x4`) words unpacked in registers directly into a `WmmaDtype::S8`
        /// `16x16x16` matrix fragment following `layout` (`2` words for [`LaneMap::NvptxM16N8K16`], `4` words
        /// for [`LaneMap::Rdna3`]). Collective over the 32-lane subgroup.
        WmmaPackS8 {
            /// Whether this builds an `A` or `B` operand fragment.
            which: WmmaMat,
            /// Hardware register lane map the per-lane `words` follow.
            layout: LaneMap,
            /// Per-lane packed signed-byte words (`Ty::U32`).
            words: Box<[Operand]>,
            /// The `WmmaDtype::S8` `M16N16K16` matrix fragment written.
            dst: Local,
        },
        /// Store the accumulator fragment `src` to a workgroup-local (LDS) `array`, the tile's first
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
        /// Asynchronously copy `bytes` (`4`, `8`, or `16`) contiguous bytes from global slice element
        /// `src` into workgroup-local array `dst_array` at element `dst_idx`.
        ///
        /// When `predicate` is `Some(cond)` (`Ty::Bool`) and `cond` evaluates to `false`, `src` is not
        /// dereferenced (its index may lie past `Len(src.local)`) and `bytes` zero bytes are written to
        /// `dst_array[dst_idx .. dst_idx + dst_elems]`. Both global source and LDS destination byte
        /// addresses must be `bytes`-aligned.
        AsyncCopyGlobalToLds {
            /// Destination workgroup-local array index.
            dst_array: u8,
            /// Destination element index in `dst_array` (`Ty::Usize`).
            dst_idx: Operand,
            /// Indexed global slice element source (`[Deref, Index(idx)]` on a param buffer).
            src: Place,
            /// Transfer width in bytes (`4`, `8`, or `16`).
            bytes: u8,
            /// Cache policy hint (`.ca` or `.cg`).
            cache: AsyncCopyCache,
            /// Optional `Ty::Bool` predicate; `false` skips the global read and zero-fills LDS.
            predicate: Option<Operand>,
        },
        /// Commit all prior uncommitted [`Statement::AsyncCopyGlobalToLds`] operations issued by this lane
        /// into a new ordered waitable group (an empty group if none were issued since the last commit).
        AsyncCommitGroup,
        /// Block this lane until at most `max_pending` committed async-copy groups issued by this lane
        /// remain incomplete (`0` drains every committed group of this lane; workgroup-wide visibility
        /// across lanes still requires [`Terminator::Barrier`](crate::Terminator::Barrier)).
        AsyncWaitGroup {
            /// Maximum number of committed groups permitted to remain in flight after the wait.
            max_pending: u8,
        },
    }
}

impl Statement {
    /// Every local this statement reads: its operands, the base and indexes of the places it reads or writes
    /// through, and the fragments it consumes (an in-place element write reads its accumulator).
    pub fn for_each_read(&self, mut f: impl FnMut(Local)) {
        stmt_uses(self, &mut f);
    }

    /// Every local this statement defines as a whole: the bare local an `Assign` writes, or the fragment a
    /// `Wmma*` statement fills. A store through a projection defines none.
    pub fn for_each_def(&self, mut f: impl FnMut(Local)) {
        stmt_defs(self, &mut f);
    }
}

/// Locals a place reads: the base and every index. Writing through a projection reads them too.
fn place_reads(place: &Place, f: &mut dyn FnMut(Local)) {
    f(place.local);
    for elem in &place.projection {
        if let ProjectionElem::Index(i) = elem {
            f(*i);
        }
    }
}

fn operand_reads(op: &Operand, f: &mut dyn FnMut(Local)) {
    if let Operand::Copy(p) | Operand::Move(p) = op {
        place_reads(p, f);
    }
}

/// The locals a place assignment defines: only a bare local, never an element.
fn place_def(place: &Place, f: &mut dyn FnMut(Local)) {
    if place.projection.is_empty() {
        f(place.local);
    }
}

pub(crate) fn stmt_defs(stmt: &Statement, f: &mut dyn FnMut(Local)) {
    match stmt {
        Statement::Assign(place, _) => place_def(place, f),
        Statement::WmmaLoad { dst, .. }
        | Statement::WmmaMma { dst, .. }
        | Statement::WmmaZero { dst, .. }
        | Statement::WmmaLoadLds { dst, .. }
        | Statement::WmmaPackS8 { dst, .. }
        | Statement::WmmaElemRead { dst, .. } => f(*dst),
        _ => {}
    }
}

pub(crate) fn terminator_defs(term: &Terminator, f: &mut dyn FnMut(Local)) {
    if let Terminator::ThreadIndexCall { destination, .. } = term {
        place_def(destination, f);
    }
}

fn rvalue_reads(rvalue: &Rvalue, f: &mut dyn FnMut(Local)) {
    match rvalue {
        Rvalue::Use(a)
        | Rvalue::UnaryOp(_, a)
        | Rvalue::MathUnary(_, a)
        | Rvalue::VectorSplat(a)
        | Rvalue::VectorExtract { vector: a, .. }
        | Rvalue::SubgroupShuffleXor { value: a, .. } => operand_reads(a, f),
        Rvalue::Cast { operand, .. }
        | Rvalue::Narrow { operand, .. }
        | Rvalue::FromLowBits { operand, .. }
        | Rvalue::Bitcast { operand, .. }
        | Rvalue::Fp8Encode { operand, .. } => operand_reads(operand, f),
        Rvalue::BinaryOp(_, a, b)
        | Rvalue::BinaryOpNoContract(_, a, b)
        | Rvalue::PackHalves { low: a, high: b } => {
            operand_reads(a, f);
            operand_reads(b, f);
        }
        Rvalue::MulAdd(a, b, c) | Rvalue::Dot4I8Signed { a, b, acc: c } => {
            operand_reads(a, f);
            operand_reads(b, f);
            operand_reads(c, f);
        }
        Rvalue::Select {
            condition,
            if_true,
            if_false,
        } => {
            operand_reads(condition, f);
            operand_reads(if_true, f);
            operand_reads(if_false, f);
        }
        Rvalue::Len(place) | Rvalue::VectorLoad { place, .. } => place_reads(place, f),
        Rvalue::WorkgroupLocalRead { idx, .. } | Rvalue::ConstantTableRead { idx, .. } => {
            operand_reads(idx, f)
        }
        Rvalue::WorkgroupLocalAtomic { idx, value, .. } => {
            operand_reads(idx, f);
            operand_reads(value, f);
        }
        Rvalue::GlobalAtomic { place, value, .. } => {
            place_reads(place, f);
            operand_reads(value, f);
        }
        Rvalue::WorkgroupLocalCompareExchange {
            idx,
            expected,
            desired,
            ..
        } => {
            operand_reads(idx, f);
            operand_reads(expected, f);
            operand_reads(desired, f);
        }
        Rvalue::GlobalCompareExchange {
            place,
            expected,
            desired,
        } => {
            place_reads(place, f);
            operand_reads(expected, f);
            operand_reads(desired, f);
        }
    }
}

pub(crate) fn stmt_uses(stmt: &Statement, f: &mut dyn FnMut(Local)) {
    match stmt {
        Statement::Assign(place, rvalue) => {
            // Storing to a bare local reads nothing; storing to an element reads the base and index.
            if !place.projection.is_empty() {
                place_reads(place, f);
            }
            rvalue_reads(rvalue, f);
        }
        Statement::StorageLive(_)
        | Statement::StorageDead(_)
        | Statement::Fence { .. }
        | Statement::SchedulingBoundary
        | Statement::AsyncCommitGroup
        | Statement::AsyncWaitGroup { .. } => {}
        Statement::AsyncCopyGlobalToLds {
            dst_idx,
            src,
            predicate,
            ..
        } => {
            operand_reads(dst_idx, f);
            place_reads(src, f);
            if let Some(pred) = predicate {
                operand_reads(pred, f);
            }
        }
        Statement::WorkgroupLocalWrite { idx, value, .. } => {
            operand_reads(idx, f);
            operand_reads(value, f);
        }
        Statement::VectorStore { place, value } => {
            place_reads(place, f);
            operand_reads(value, f);
        }
        Statement::WmmaLoad { tile, .. } => place_reads(tile, f),
        Statement::WmmaMma { a, b, c, .. } => {
            f(*a);
            f(*b);
            f(*c);
        }
        Statement::WmmaStore { tile, src, .. } => {
            place_reads(tile, f);
            f(*src);
        }
        Statement::WmmaStoreLds { base, src, .. } => {
            operand_reads(base, f);
            f(*src);
        }
        Statement::WmmaLoadLds { base, .. } => operand_reads(base, f),
        Statement::WmmaPackS8 { words, .. } => {
            for word in words {
                operand_reads(word, f);
            }
        }
        Statement::WmmaElemRead { src, .. } => f(*src),
        Statement::WmmaElemWrite { dst, value, .. } => {
            f(*dst);
            operand_reads(value, f);
        }
        Statement::WmmaZero { .. } => {}
    }
}

pub(crate) fn terminator_uses(term: &Terminator, f: &mut dyn FnMut(Local)) {
    match term {
        Terminator::SwitchInt { discr, .. } => operand_reads(discr, f),
        Terminator::ThreadIndexCall { destination, .. } => {
            if !destination.projection.is_empty() {
                place_reads(destination, f);
            }
        }
        Terminator::Goto { .. }
        | Terminator::Barrier { .. }
        | Terminator::Return
        | Terminator::Trap { .. } => {}
    }
}
