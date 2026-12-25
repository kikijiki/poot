//! [`Body::verify`](super::Body::verify): the well-formedness contract every consumer of a [`Body`]
//! relies on. A body that passes has declared locals and workgroup arrays, existing branch targets, places of
//! the shapes codegen lowers, operands whose types agree with the rvalue and the place they feed, stores only
//! through mutable buffer bindings, and no local read on a path where it was never assigned.

use super::statement::{stmt_defs, stmt_uses, terminator_defs, terminator_uses};
use super::{
    AsyncCopyCache, BasicBlock, BinOp, BlockId, Body, COLLECTIVE_LANES, Constant,
    ConstantTableDecl, FragmentHolder, FragmentRole, FragmentTy, IndexAxis, LaneMap, Local,
    Operand, Place, ProjectionElem, Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaMat,
    WmmaShape, WorkgroupLocalDecl, accumulator_map,
};
use std::collections::HashSet;
use std::fmt;

/// Where in the body a violation sits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Site {
    /// The signature: params, locals, blocks, workgroup shape.
    Signature,
    /// A statement of a block.
    Statement {
        /// The block.
        block: BlockId,
        /// The statement's position in the block.
        index: usize,
    },
    /// The terminator of a block.
    Terminator {
        /// The block.
        block: BlockId,
    },
}

#[derive(Clone, PartialEq, Debug, thiserror::Error)]
/// What is wrong with the body.
pub enum VerifyErrorKind {
    /// The body has no blocks, so there is no entry.
    #[error("the body has no blocks")]
    NoBlocks,
    /// `param_count` needs `_0` plus one local per param.
    #[error("param_count {param_count} needs {} locals (_0 and the params), found {locals}", u64::from(*param_count) + 1)]
    ParamsExceedLocals {
        /// The declared parameter count.
        param_count: u32,
        /// The locals the body declares.
        locals: usize,
    },
    /// A kernel param must bind a buffer: `&[T]` or `&mut [T]`.
    #[error("param _{} has type {ty:?}, expected a buffer binding (&[T] or &mut [T])", local.index)]
    ParamNotBuffer {
        /// The parameter local.
        local: Local,
        /// Its declared type.
        ty: Ty,
    },
    #[error("workgroup size {size:?} has a zero dimension")]
    /// The workgroup shape has a zero dimension.
    ZeroWorkgroupDim {
        /// The declared shape.
        size: [u32; 3],
    },
    #[error("local _{} is not declared", .0.index)]
    /// A statement names a local the body does not declare.
    UndeclaredLocal(Local),
    #[error("workgroup-local array {0} is not declared")]
    /// A statement names a workgroup-local array the body does not declare.
    UndeclaredWorkgroupArray(u8),
    #[error("constant table {0} is not declared")]
    /// A statement names a constant table the body does not declare.
    UndeclaredConstantTable(u8),
    #[error("constant table {table} has {len} words; index {index} is outside it")]
    /// A constant-table read with a constant index past the table's end.
    ConstantTableIndex {
        /// The table read.
        table: u8,
        /// The table's word count.
        len: usize,
        /// The constant index.
        index: u64,
    },
    #[error("block bb{} does not exist", .0.index)]
    /// A terminator names a block the body does not have.
    UndefinedBlock(BlockId),
    /// A place projection codegen cannot lower: only `[]`, `[Index]` on a private array, and
    /// `[Deref, Index]` on a param buffer are places.
    #[error("malformed place {place:?}: {reason}")]
    MalformedPlace {
        /// The offending place.
        place: Place,
        /// Why it is not lowerable.
        reason: &'static str,
    },
    /// The local is read on a path from the entry that has not assigned it.
    #[error("local _{} is read before it is assigned on some path", .0.index)]
    UseBeforeDefinition(Local),
    #[error("{what}: expected {expected:?}, found {found:?}")]
    /// An operand's type disagrees with what its use requires.
    TypeMismatch {
        /// The operation or operand checked.
        what: &'static str,
        /// The type the use requires.
        expected: Ty,
        /// The type found.
        found: Ty,
    },
    /// The operand type is outside what the operation accepts (a float shift amount, a `Ref` cast).
    #[error("{what}: operand type {found:?} is not accepted")]
    InvalidOperandType {
        /// The operation or operand checked.
        what: &'static str,
        /// The type found.
        found: Ty,
    },
    /// A [`Rvalue::VectorExtract`] lane at or past the vector's lane count.
    #[error("vector extract of lane {lane} from a {lanes}-lane vector")]
    VectorLaneOutOfRange {
        /// The lane read.
        lane: u32,
        /// The vector's lane count.
        lanes: u32,
    },
    /// A store or atomic through a `&[T]` binding (the buffer is read-only).
    #[error("write through the read-only buffer binding _{}", param.index)]
    WriteThroughSharedBuffer {
        /// The read-only buffer parameter.
        param: Local,
    },
    /// A matrix-fragment op's `shape` is not one any matrix unit has: it has no [`FragmentHolder`]. This is
    /// the IR-level half of the check (which target lowers which shape is `poot_codegen::emit`'s
    /// `wmma_check_target`), so a malformed shape is caught before any codegen sees it, matching every other
    /// well-formedness check here.
    #[error(
        "matrix-fragment shape {shape:?} is not implemented (the matrix units are WmmaShape::M16N16K16 and \
         WmmaShape::M4N8K8)"
    )]
    UnsupportedWmmaShape {
        /// The shape the op carries.
        shape: WmmaShape,
    },
    /// An op over a fragment one core holds ([`FragmentHolder::Core`]) in a body of more than one thread: the
    /// target of such a fragment has no SPMD lanes, so its body is one thread, which executes the op alone.
    #[error(
        "a {shape:?} fragment is held by one core with no lanes, but the body's workgroup is {workgroup:?}, \
         not [1, 1, 1]"
    )]
    OneCoreFragmentLanes {
        /// The shape the op carries.
        shape: WmmaShape,
        /// The body's workgroup shape.
        workgroup: [u32; 3],
    },
    /// A fragment element access ([`Statement::WmmaElemRead`], [`Statement::WmmaElemWrite`]) on a shape whose
    /// accumulator has no per-lane element map ([`accumulator_map`] describes the subgroup-held 16x16 tile
    /// alone): the fragment's registers cannot be addressed, so the schedule stores the accumulator.
    #[error(
        "the accumulator of a {shape:?} fragment has no per-lane element map: its elements are reached by \
         storing it"
    )]
    OpaqueFragmentElement {
        /// The accumulator fragment's shape.
        shape: WmmaShape,
    },
    /// A matrix-fragment op's local is not declared as the fragment type the op needs (cards 530/663): the
    /// role (A, B or accumulator), operand dtype and tile are all part of the declared [`Ty::Fragment`], so
    /// a swapped A/B, an accumulator where a matrix belongs, a dtype or tile that disagrees with the
    /// operation, or a scalar-typed local all land here.
    #[error("fragment _{}: expected {expected:?}, declared {found:?}", local.index)]
    FragmentTypeMismatch {
        /// The fragment local.
        local: Local,
        /// The fragment type the op needs.
        expected: FragmentTy,
        /// The type the local is declared as.
        found: Ty,
    },
    /// A [`Rvalue::SubgroupShuffleXor`] mask at or past [`COLLECTIVE_LANES`]: the exchange would leave the
    /// aligned run of lanes that execute it together.
    #[error("subgroup shuffle mask {mask} is not below {COLLECTIVE_LANES}")]
    ShuffleMaskOutOfRange {
        /// The mask the shuffle names.
        mask: u32,
    },
    /// A [`Rvalue::VectorLoad`] `align_bytes` that is not a power of two between the element size and
    /// [`BUFFER_PARAM_ALIGN`](crate::BUFFER_PARAM_ALIGN): no buffer binding can back the claim.
    #[error(
        "vector load alignment {align_bytes} is not a power of two from {elem_bytes} up to {}",
        crate::BUFFER_PARAM_ALIGN
    )]
    VectorLoadAlignment {
        /// The alignment the load claims.
        align_bytes: u32,
        /// The bytes of one lane.
        elem_bytes: u32,
    },
    /// A fragment element access names an element a lane does not hold
    /// (`accumulator_map::ELEMENTS_PER_LANE` per lane).
    #[error(
        "fragment element {idx} is out of range (a lane holds {} accumulator elements)",
        accumulator_map::ELEMENTS_PER_LANE
    )]
    FragmentElementOutOfRange {
        /// The element index the access names.
        idx: u8,
    },
    /// A collective op (a matrix-fragment op or a [`Rvalue::SubgroupShuffleXor`]) is reachable under control
    /// flow that can split its collective subgroup (card 663): `branch` switches on a value that can differ between lanes of one
    /// [`COLLECTIVE_LANES`]-lane group, and a path from it reaches the op before the arms
    /// reconverge. A collective op executed by only some lanes of its subgroup is undefined on every
    /// target. Selecting a whole subgroup (`lane / 32 == 0`, `lane < 32`) is uniform at this scope and
    /// accepted.
    #[error(
            "bb{} branches on a value that can differ between lanes of one subgroup: the collective op at \
             bb{} is reachable before the branch's arms reconverge{}",
            branch.index,
            op.index,
            reconverge_desc(*reconverge)
        )]
    DivergentCollectiveParticipation {
        /// The divergent branch's block.
        branch: BlockId,
        /// The block holding the collective op.
        op: BlockId,
        /// The branch's reconvergence block, if its arms reunite.
        reconverge: Option<BlockId>,
    },
    /// `Rvalue::BinaryOpNoContract`'s `op` is not `Add`, `Sub` or `Mul` (card 628): the no-contraction
    /// marker exists for the packed-dequant formula's multiply-add/-sub chain only, and every backend's
    /// codegen lowering (constrained intrinsic, SPIR-V decoration) assumes one of those three ops.
    #[error(
        "BinaryOpNoContract op {op:?} is not implemented (only Add, Sub and Mul carry the no-contraction marker)"
    )]
    UnsupportedNoContractOp {
        /// The operator that was marked.
        op: BinOp,
    },
    /// A `SwitchInt` whose discriminant can differ between lanes of the same workgroup reaches a
    /// [`Terminator::Barrier`] before its arms are guaranteed to reconverge (card 618, hardened by
    /// its review): real hardware runs a barrier in lockstep, so a workgroup whose lanes disagree on
    /// this branch can park some lanes at `barrier` while sending others past it, or into a
    /// different one, before every lane is back at the same program point. `reconverge` is the
    /// branch's immediate post-dominator - the nearest block every arm is guaranteed to reach - or
    /// `None` when no such block exists before the body's exit (the arms never provably reunite at
    /// all, so any barrier reachable from any arm is already unsafe).
    #[error(
            "bb{} branches on a value that can differ between lanes: the barrier at bb{} is reachable \
             before the branch's arms are guaranteed to reconverge{}",
            branch.index,
            barrier.index,
            reconverge_desc(*reconverge)
        )]
    DivergentBarrierReachability {
        /// The divergent branch's block.
        branch: BlockId,
        /// The block holding the barrier.
        barrier: BlockId,
        /// The branch's reconvergence block, if its arms reunite.
        reconverge: Option<BlockId>,
    },
    /// [`Statement::WmmaPackS8`] word count disagrees with its [`LaneMap`].
    #[error("WmmaPackS8 for {layout:?} expects {expected} u32 words, found {found}")]
    WmmaPackWordCount {
        /// The declared hardware lane map.
        layout: LaneMap,
        /// Words required by `layout`.
        expected: usize,
        /// Words supplied.
        found: usize,
    },
    /// [`Statement::AsyncCopyGlobalToLds`] `bytes` is not `4`, `8`, or `16`.
    #[error("async global-to-LDS copy width {bytes} bytes is invalid (expected 4, 8, or 16)")]
    InvalidAsyncCopyBytes {
        /// Transfer width in bytes.
        bytes: u8,
    },
    /// [`Statement::AsyncCopyGlobalToLds`] cache policy is illegal for its width (`BypassL1` needs `16` bytes).
    #[error("async global-to-LDS cache policy {cache:?} is invalid for {bytes}-byte copy")]
    InvalidAsyncCopyCache {
        /// Cache policy.
        cache: AsyncCopyCache,
        /// Transfer width in bytes.
        bytes: u8,
    },
    /// [`Statement::AsyncCopyGlobalToLds`] source is not an indexed global slice parameter.
    #[error("invalid async copy source {place:?}: {reason}")]
    InvalidAsyncCopySource {
        /// Offending source place.
        place: Place,
        /// Why the place cannot be copied asynchronously.
        reason: &'static str,
    },
    /// [`Statement::AsyncCopyGlobalToLds`] element types are incompatible or do not divide `bytes`.
    #[error("incompatible async copy element types {src_elem:?} -> {dst_elem:?} for {bytes} bytes")]
    InvalidAsyncCopyElementTypes {
        /// Source slice element type.
        src_elem: Ty,
        /// Destination workgroup-local element type.
        dst_elem: Ty,
        /// Transfer width in bytes.
        bytes: u8,
    },
    /// [`Statement::AsyncCommitGroup`] or [`Statement::AsyncWaitGroup`] without workgroup-local memory.
    #[error("async copy group operation requires at least one workgroup-local array")]
    AsyncGroupWithoutWorkgroupMemory,
    /// [`Statement::AsyncWaitGroup`] reached with an uncommitted async copy.
    #[error("uncommitted async global-to-LDS copy before AsyncWaitGroup")]
    UncommittedAsyncCopyBeforeWait,
    /// [`Terminator::Barrier`] reached with an uncommitted async copy.
    #[error("uncommitted async global-to-LDS copy at Barrier")]
    UncommittedAsyncCopyAtBarrier,
    /// [`Terminator::Return`] reached with uncommitted async copies or undrained committed groups.
    #[error("undrained async copy at Return (uncommitted={uncommitted}, pending={pending})")]
    UndrainedAsyncCopyAtReturn {
        /// Whether an async copy was issued without a commit.
        uncommitted: bool,
        /// Upper bound on committed groups still in flight.
        pending: u8,
    },
}

/// Describes [`VerifyErrorKind::DivergentBarrierReachability`]'s `reconverge` field.
fn reconverge_desc(reconverge: Option<BlockId>) -> String {
    match reconverge {
        Some(b) => format!(" (at bb{})", b.index),
        None => " (they never provably reconverge)".to_string(),
    }
}

/// A typed verification failure: what is wrong and where.
#[derive(Clone, PartialEq, Debug, thiserror::Error)]
#[error("invalid kernel body at {site}: {kind}")]
pub struct VerifyError {
    /// Where the violation sits.
    pub site: Site,
    /// What the violation is.
    pub kind: VerifyErrorKind,
}

impl fmt::Display for Site {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Site::Signature => write!(f, "signature"),
            Site::Statement { block, index } => {
                write!(f, "bb{} statement {index}", block.index)
            }
            Site::Terminator { block } => write!(f, "bb{} terminator", block.index),
        }
    }
}

type Check<T> = Result<T, VerifyErrorKind>;

fn is_scalar(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Bool | Ty::Usize | Ty::F16 | Ty::BF16 | Ty::F32 | Ty::F64 | Ty::I32 | Ty::U32
    )
}

fn is_integer(ty: &Ty) -> bool {
    matches!(ty, Ty::Usize | Ty::I32 | Ty::U32)
}

fn expect_ty(what: &'static str, expected: &Ty, found: &Ty) -> Check<()> {
    if expected == found {
        Ok(())
    } else {
        Err(VerifyErrorKind::TypeMismatch {
            what,
            expected: expected.clone(),
            found: found.clone(),
        })
    }
}

/// The buffer a global place addresses: the element type and whether stores are allowed.
struct Element {
    ty: Ty,
    /// `Some(param)` for a buffer binding (`false` = read-only); `None` for a private array.
    binding: Option<(Local, bool)>,
}

impl Body {
    /// Check the body is well-formed before any backend sees it. Returns the first violation.
    ///
    /// Barrier uniformity (every thread of the workgroup reaching the same barrier) and collective
    /// fragment participation (every lane of a subgroup reaching the same matrix op) are decided by
    /// [`Self::verify_divergent_control`]: a static divergence analysis independent of launch shape
    /// and input values (cards 618, 663). Fragment roles, dtypes and tiles are the declared
    /// [`Ty::Fragment`] of every producer and consumer, checked statement by statement.
    pub fn verify(&self) -> Result<(), VerifyError> {
        let at = |site| move |kind| VerifyError { site, kind };
        self.verify_signature().map_err(at(Site::Signature))?;
        for (b, block) in self.blocks.iter().enumerate() {
            let block_id = BlockId { index: b as u32 };
            for (index, stmt) in block.statements.iter().enumerate() {
                self.verify_statement(stmt).map_err(at(Site::Statement {
                    block: block_id,
                    index,
                }))?;
            }
            self.verify_terminator(&block.terminator)
                .map_err(at(Site::Terminator { block: block_id }))?;
        }
        self.verify_definitions()?;
        self.verify_divergent_control()
    }

    fn verify_signature(&self) -> Check<()> {
        if self.blocks.is_empty() {
            return Err(VerifyErrorKind::NoBlocks);
        }
        if self.locals.len() <= self.param_count as usize {
            return Err(VerifyErrorKind::ParamsExceedLocals {
                param_count: self.param_count,
                locals: self.locals.len(),
            });
        }
        if self.workgroup_size.contains(&0) {
            return Err(VerifyErrorKind::ZeroWorkgroupDim {
                size: self.workgroup_size,
            });
        }
        for param in self.params() {
            let ty = self.local_ty(param);
            let is_buffer = matches!(
                ty,
                Ty::Ref { pointee, .. } if matches!(**pointee, Ty::Slice(_))
            );
            if !is_buffer {
                return Err(VerifyErrorKind::ParamNotBuffer {
                    local: param,
                    ty: ty.clone(),
                });
            }
        }
        Ok(())
    }

    fn declared(&self, l: Local) -> Check<&Ty> {
        self.locals
            .get(l.index as usize)
            .map(|d| &d.ty)
            .ok_or(VerifyErrorKind::UndeclaredLocal(l))
    }

    fn block_exists(&self, b: BlockId) -> Check<()> {
        if (b.index as usize) < self.blocks.len() {
            Ok(())
        } else {
            Err(VerifyErrorKind::UndefinedBlock(b))
        }
    }

    fn workgroup_array(&self, array: u8) -> Check<&WorkgroupLocalDecl> {
        self.workgroup_locals
            .get(array as usize)
            .ok_or(VerifyErrorKind::UndeclaredWorkgroupArray(array))
    }

    fn constant_table(&self, table: u8) -> Check<&ConstantTableDecl> {
        self.constant_tables
            .get(table as usize)
            .ok_or(VerifyErrorKind::UndeclaredConstantTable(table))
    }

    fn is_param(&self, l: Local) -> bool {
        l.index >= 1 && l.index <= self.param_count
    }

    /// The element a place addresses. A bare local is not an element (`None`).
    fn element(&self, place: &Place) -> Check<Option<Element>> {
        let base = self.declared(place.local)?;
        let malformed = |reason| VerifyErrorKind::MalformedPlace {
            place: place.clone(),
            reason,
        };
        let index_local =
            |i: Local| -> Check<()> { expect_ty("place index", &Ty::Usize, self.declared(i)?) };
        match place.projection.as_slice() {
            [] => Ok(None),
            [ProjectionElem::Index(i)] => {
                index_local(*i)?;
                match base {
                    Ty::Array { elem, .. } => Ok(Some(Element {
                        ty: (**elem).clone(),
                        binding: None,
                    })),
                    _ => Err(malformed("[Index] needs a private array local")),
                }
            }
            [ProjectionElem::Deref, ProjectionElem::Index(i)] => {
                index_local(*i)?;
                if !self.is_param(place.local) {
                    return Err(malformed("[Deref, Index] needs a param buffer"));
                }
                match base {
                    Ty::Ref { mutable, pointee } => match &**pointee {
                        Ty::Slice(elem) => Ok(Some(Element {
                            ty: (**elem).clone(),
                            binding: Some((place.local, *mutable)),
                        })),
                        _ => Err(malformed("[Deref, Index] needs a slice reference")),
                    },
                    _ => Err(malformed("[Deref, Index] needs a slice reference")),
                }
            }
            _ => Err(malformed("only [], [Index] and [Deref, Index] are places")),
        }
    }

    fn place_ty(&self, place: &Place) -> Check<Ty> {
        match self.element(place)? {
            Some(element) => Ok(element.ty),
            None => Ok(self.declared(place.local)?.clone()),
        }
    }

    /// The element of a place a store or atomic writes: it must be an element, and a buffer
    /// element must sit behind a `&mut` binding.
    fn writable_element(&self, place: &Place) -> Check<Element> {
        let element = self
            .element(place)?
            .ok_or_else(|| VerifyErrorKind::MalformedPlace {
                place: place.clone(),
                reason: "expected a buffer or array element",
            })?;
        self.require_writable(&element)?;
        Ok(element)
    }

    fn require_writable(&self, element: &Element) -> Check<()> {
        match element.binding {
            Some((param, false)) => Err(VerifyErrorKind::WriteThroughSharedBuffer { param }),
            _ => Ok(()),
        }
    }

    fn operand_ty(&self, op: &Operand) -> Check<Ty> {
        match op {
            Operand::Const(c) => Ok(match c {
                Constant::Bool(_) => Ty::Bool,
                Constant::Usize(_) => Ty::Usize,
                Constant::I32(_) => Ty::I32,
                Constant::U32(_) => Ty::U32,
                Constant::F32(_) => Ty::F32,
                Constant::F64(_) => Ty::F64,
            }),
            Operand::Copy(place) | Operand::Move(place) => self.place_ty(place),
        }
    }

    fn scalar_operand_ty(&self, what: &'static str, op: &Operand) -> Check<Ty> {
        let ty = self.operand_ty(op)?;
        if is_scalar(&ty) {
            Ok(ty)
        } else {
            Err(VerifyErrorKind::InvalidOperandType { what, found: ty })
        }
    }

    fn verify_statement(&self, stmt: &Statement) -> Check<()> {
        match stmt {
            Statement::Assign(place, rvalue) => {
                let dest = self.place_ty(place)?;
                // A fragment is produced and consumed by the `Wmma*` statements only: a plain assignment
                // would move a collective value outside the participation check.
                if matches!(dest, Ty::Fragment(_)) {
                    return Err(VerifyErrorKind::InvalidOperandType {
                        what: "assignment destination",
                        found: dest,
                    });
                }
                if let Some(element) = self.element(place)? {
                    self.require_writable(&element)?;
                }
                let value = self.rvalue_ty(rvalue, &dest)?;
                expect_ty("assigned value", &dest, &value)
            }
            Statement::StorageLive(l) | Statement::StorageDead(l) => self.declared(*l).map(|_| ()),
            Statement::WorkgroupLocalWrite { idx, value, array } => {
                let decl = self.workgroup_array(*array)?;
                expect_ty("workgroup array index", &Ty::Usize, &self.operand_ty(idx)?)?;
                expect_ty(
                    "workgroup array store",
                    &decl.elem_ty,
                    &self.operand_ty(value)?,
                )
            }
            Statement::VectorStore { place, value } => {
                let element = self.writable_element(place)?;
                match self.operand_ty(value)? {
                    Ty::Vec { elem, .. } => expect_ty("vector store lane", &element.ty, &elem),
                    other => Err(VerifyErrorKind::InvalidOperandType {
                        what: "vector store value",
                        found: other,
                    }),
                }
            }
            Statement::WmmaLoad {
                role,
                dtype,
                shape,
                tile,
                dst,
                ..
            } => {
                self.check_wmma_shape(*shape)?;
                let element = self.fragment_tile(*shape, tile)?;
                let expected = match role {
                    FragmentRole::Matrix(which) => {
                        if *dtype == WmmaDtype::S8 {
                            expect_ty("S8 fragment matrix tile", &Ty::U32, &element.ty)?;
                        }
                        FragmentTy::matrix(*which, *dtype, *shape)
                    }
                    FragmentRole::Accumulator => {
                        expect_ty(
                            "fragment accumulator tile",
                            &dtype.accumulator_ty(),
                            &element.ty,
                        )?;
                        FragmentTy::accumulator(*dtype, *shape)
                    }
                };
                self.expect_fragment(*dst, expected)
            }
            Statement::WmmaMma {
                dtype,
                shape,
                a,
                b,
                c,
                dst,
            } => {
                self.check_wmma_shape(*shape)?;
                self.expect_operand_fragment(*a, WmmaMat::A, *dtype, *shape)?;
                self.expect_operand_fragment(*b, WmmaMat::B, *dtype, *shape)?;
                let accumulator = FragmentTy::accumulator(*dtype, *shape);
                self.expect_fragment(*c, accumulator)?;
                self.expect_fragment(*dst, accumulator)
            }
            Statement::WmmaStore {
                dtype,
                shape,
                tile,
                src,
                ..
            } => {
                self.check_wmma_shape(*shape)?;
                let element = self.writable_element(tile)?;
                expect_ty("fragment store tile", &dtype.accumulator_ty(), &element.ty)?;
                self.expect_fragment(*src, FragmentTy::accumulator(*dtype, *shape))
            }
            Statement::WmmaZero { dtype, shape, dst } => {
                self.check_wmma_shape(*shape)?;
                self.expect_fragment(*dst, FragmentTy::accumulator(*dtype, *shape))
            }
            Statement::WmmaLoadLds {
                role,
                dtype,
                shape,
                array,
                base,
                major,
                stride,
                dst,
            } => {
                self.check_wmma_shape(*shape)?;
                let lds_ty = self.workgroup_array(*array)?.elem_ty.clone();
                match role {
                    FragmentRole::Matrix(_) => match dtype {
                        WmmaDtype::S8 => {
                            expect_ty("S8 fragment matrix LDS array element", &Ty::U32, &lds_ty)?;
                        }
                        WmmaDtype::F16 | WmmaDtype::Bf16 => {
                            let want = match dtype {
                                WmmaDtype::F16 => Ty::F16,
                                WmmaDtype::Bf16 => Ty::BF16,
                                WmmaDtype::S8 => unreachable!(),
                            };
                            if lds_ty == Ty::U32 {
                                if stride % 2 != 0 {
                                    return Err(VerifyErrorKind::InvalidOperandType {
                                        what: "packed U32 fragment LDS load requires an even stride",
                                        found: Ty::U32,
                                    });
                                }
                            } else if lds_ty != want {
                                return Err(VerifyErrorKind::TypeMismatch {
                                    what: "fragment matrix LDS array element",
                                    expected: want,
                                    found: lds_ty,
                                });
                            }
                        }
                    },
                    FragmentRole::Accumulator => {
                        let acc_ty = dtype.accumulator_ty();
                        if lds_ty != acc_ty && lds_ty != Ty::U32 {
                            return Err(VerifyErrorKind::TypeMismatch {
                                what: "fragment accumulator LDS array element",
                                expected: acc_ty,
                                found: lds_ty,
                            });
                        }
                    }
                }
                expect_ty("fragment tile base", &Ty::Usize, &self.operand_ty(base)?)?;
                let expected = match role {
                    FragmentRole::Matrix(which) => {
                        FragmentTy::matrix_major(*which, *dtype, *shape, *major)
                    }
                    FragmentRole::Accumulator => FragmentTy::accumulator(*dtype, *shape),
                };
                self.expect_fragment(*dst, expected)
            }
            Statement::WmmaPackS8 {
                which,
                layout,
                words,
                dst,
            } => {
                let expected = match layout {
                    LaneMap::CdnaMfma => 1,
                    LaneMap::NvptxM16N8K16 => 2,
                    LaneMap::Rdna3 => 4,
                };
                if words.len() != expected {
                    return Err(VerifyErrorKind::WmmaPackWordCount {
                        layout: *layout,
                        expected,
                        found: words.len(),
                    });
                }
                for word in words {
                    expect_ty("WmmaPackS8 word", &Ty::U32, &self.operand_ty(word)?)?;
                }
                self.expect_operand_fragment(*dst, *which, WmmaDtype::S8, WmmaShape::M16N16K16)
            }
            Statement::WmmaStoreLds {
                dtype,
                shape,
                array,
                base,
                src,
                ..
            } => {
                self.check_wmma_shape(*shape)?;
                let lds_ty = self.workgroup_array(*array)?.elem_ty.clone();
                let acc_ty = dtype.accumulator_ty();
                if lds_ty != acc_ty && lds_ty != Ty::U32 {
                    return Err(VerifyErrorKind::TypeMismatch {
                        what: "fragment accumulator LDS array element",
                        expected: acc_ty,
                        found: lds_ty,
                    });
                }
                expect_ty("fragment tile base", &Ty::Usize, &self.operand_ty(base)?)?;
                self.expect_fragment(*src, FragmentTy::accumulator(*dtype, *shape))
            }
            Statement::WmmaElemRead { src, idx, dst } => {
                let dtype = self.check_accumulator_element(*src, *idx)?;
                expect_ty(
                    "fragment element",
                    &dtype.accumulator_ty(),
                    self.declared(*dst)?,
                )
            }
            Statement::WmmaElemWrite { dst, idx, value } => {
                let dtype = self.check_accumulator_element(*dst, *idx)?;
                expect_ty(
                    "fragment element",
                    &dtype.accumulator_ty(),
                    &self.operand_ty(value)?,
                )
            }
            Statement::Fence { .. } | Statement::SchedulingBoundary => Ok(()),
            Statement::AsyncCopyGlobalToLds {
                dst_array,
                dst_idx,
                src,
                bytes,
                cache,
                predicate,
            } => {
                self.verify_async_copy(*dst_array, dst_idx, src, *bytes, *cache, predicate.as_ref())
            }
            Statement::AsyncCommitGroup | Statement::AsyncWaitGroup { .. } => {
                if self.workgroup_locals.is_empty() {
                    return Err(VerifyErrorKind::AsyncGroupWithoutWorkgroupMemory);
                }
                Ok(())
            }
        }
    }

    fn verify_async_copy(
        &self,
        dst_array: u8,
        dst_idx: &Operand,
        src: &Place,
        bytes: u8,
        cache: AsyncCopyCache,
        predicate: Option<&Operand>,
    ) -> Check<()> {
        if !matches!(bytes, 4 | 8 | 16) {
            return Err(VerifyErrorKind::InvalidAsyncCopyBytes { bytes });
        }
        if cache == AsyncCopyCache::BypassL1 && bytes != 16 {
            return Err(VerifyErrorKind::InvalidAsyncCopyCache { cache, bytes });
        }
        let dst_elem = self.workgroup_array(dst_array)?.elem_ty.clone();
        expect_ty(
            "async copy destination index",
            &Ty::Usize,
            &self.operand_ty(dst_idx)?,
        )?;
        if let Some(pred) = predicate {
            expect_ty("async copy predicate", &Ty::Bool, &self.operand_ty(pred)?)?;
        }
        let base = self.declared(src.local)?;
        let bad_src = |reason| VerifyErrorKind::InvalidAsyncCopySource {
            place: src.clone(),
            reason,
        };
        let [ProjectionElem::Deref, ProjectionElem::Index(idx)] = src.projection.as_slice() else {
            return Err(bad_src(
                "source must be a [Deref, Index] global slice parameter",
            ));
        };
        expect_ty("place index", &Ty::Usize, self.declared(*idx)?)?;
        if !self.is_param(src.local) {
            return Err(bad_src(
                "source must be a kernel buffer parameter, not a local",
            ));
        }
        let Ty::Ref { pointee, .. } = base else {
            return Err(bad_src("source parameter must be a slice reference"));
        };
        let Ty::Slice(src_elem) = &**pointee else {
            return Err(bad_src("source parameter must be a slice reference"));
        };
        let compatible = matches!(
            (src_elem.buffer_element_bytes(), dst_elem.buffer_element_bytes()),
            (Some(ws), Some(wd))
                if u32::from(bytes).is_multiple_of(ws)
                    && u32::from(bytes).is_multiple_of(wd)
                    && (dst_elem == **src_elem || (dst_elem == Ty::U32 && matches!(**src_elem, Ty::F16 | Ty::BF16)))
        );
        if !compatible {
            return Err(VerifyErrorKind::InvalidAsyncCopyElementTypes {
                src_elem: (**src_elem).clone(),
                dst_elem,
                bytes,
            });
        }
        Ok(())
    }

    /// `l` must be declared exactly as `expected`: the fragment type is the whole role/dtype/tile contract
    /// (see [`Ty::Fragment`]), checked at every producer and consumer.
    fn expect_fragment(&self, l: Local, expected: FragmentTy) -> Check<()> {
        let found = self.declared(l)?;
        if *found == Ty::Fragment(expected) {
            Ok(())
        } else {
            Err(VerifyErrorKind::FragmentTypeMismatch {
                local: l,
                expected,
                found: found.clone(),
            })
        }
    }

    /// `l` must be declared as the `which` operand fragment of `dtype` and `shape`, in either layout: the
    /// multiply accepts a row- or column-loaded operand (NVPTX specialises on it, the others do not).
    fn expect_operand_fragment(
        &self,
        l: Local,
        which: WmmaMat,
        dtype: WmmaDtype,
        shape: WmmaShape,
    ) -> Check<()> {
        let found = self.declared(l)?;
        match found {
            Ty::Fragment(f)
                if f.role == FragmentRole::Matrix(which)
                    && f.dtype == dtype
                    && f.shape == shape =>
            {
                Ok(())
            }
            _ => Err(VerifyErrorKind::FragmentTypeMismatch {
                local: l,
                expected: FragmentTy::matrix(which, dtype, shape),
                found: found.clone(),
            }),
        }
    }

    /// `l` must be an accumulator fragment of the shape [`accumulator_map`] describes, and `idx` one of its
    /// per-lane elements. Returns the fragment's [`WmmaDtype`].
    fn check_accumulator_element(&self, l: Local, idx: u8) -> Check<WmmaDtype> {
        let dtype = match self.declared(l)? {
            Ty::Fragment(f) if f.role == FragmentRole::Accumulator => {
                if f.shape != accumulator_map::SHAPE {
                    return Err(VerifyErrorKind::OpaqueFragmentElement { shape: f.shape });
                }
                f.dtype
            }
            other => {
                return Err(VerifyErrorKind::InvalidOperandType {
                    what: "fragment element access",
                    found: other.clone(),
                });
            }
        };
        if u32::from(idx) < accumulator_map::ELEMENTS_PER_LANE {
            Ok(dtype)
        } else {
            Err(VerifyErrorKind::FragmentElementOutOfRange { idx })
        }
    }

    /// The element a fragment load's `tile` names: a buffer element, or, for a one-core fragment, an element
    /// of a private array (where a core stages operands it converts). A subgroup's matrix unit loads from
    /// buffers, and from workgroup memory through [`Statement::WmmaLoadLds`].
    fn fragment_tile(&self, shape: WmmaShape, tile: &Place) -> Check<Element> {
        let malformed = |reason| VerifyErrorKind::MalformedPlace {
            place: tile.clone(),
            reason,
        };
        let element = self
            .element(tile)?
            .ok_or_else(|| malformed("expected a buffer or array element"))?;
        if element.binding.is_none() && shape.holder() != Some(FragmentHolder::Core) {
            return Err(malformed("a subgroup's fragment tile is a buffer element"));
        }
        Ok(element)
    }

    /// A shape no matrix unit has is malformed at the IR level, the same way an out-of-range local or a
    /// type-mismatched operand is. A shape one core holds belongs to a one-thread body.
    fn check_wmma_shape(&self, shape: WmmaShape) -> Check<()> {
        match shape.holder() {
            None => Err(VerifyErrorKind::UnsupportedWmmaShape { shape }),
            Some(FragmentHolder::Core) if self.workgroup_size != [1, 1, 1] => {
                Err(VerifyErrorKind::OneCoreFragmentLanes {
                    shape,
                    workgroup: self.workgroup_size,
                })
            }
            Some(FragmentHolder::Core | FragmentHolder::Subgroup) => Ok(()),
        }
    }

    /// The type an rvalue produces, after checking its operands. `dest` is the assigned place's type,
    /// which the vector rvalues take their shape from.
    fn rvalue_ty(&self, rvalue: &Rvalue, dest: &Ty) -> Check<Ty> {
        match rvalue {
            Rvalue::Use(op) => self.operand_ty(op),
            Rvalue::BinaryOp(op, a, b) => {
                let ta = self.operand_ty(a)?;
                let tb = self.operand_ty(b)?;
                match op {
                    BinOp::Shl | BinOp::Shr => {
                        for (what, ty) in [("shifted value", &ta), ("shift amount", &tb)] {
                            if !is_integer(ty) {
                                return Err(VerifyErrorKind::InvalidOperandType {
                                    what,
                                    found: ty.clone(),
                                });
                            }
                        }
                        Ok(ta)
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                        expect_ty("comparison operands", &ta, &tb)?;
                        Ok(Ty::Bool)
                    }
                    _ => {
                        expect_ty("binary operands", &ta, &tb)?;
                        Ok(ta)
                    }
                }
            }
            Rvalue::BinaryOpNoContract(op, a, b) => {
                if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                    return Err(VerifyErrorKind::UnsupportedNoContractOp { op: *op });
                }
                let ta = self.operand_ty(a)?;
                let tb = self.operand_ty(b)?;
                expect_ty("no-contract binary operands", &ta, &tb)?;
                if !ta.is_float() {
                    return Err(VerifyErrorKind::InvalidOperandType {
                        what: "no-contract binary operand",
                        found: ta,
                    });
                }
                Ok(ta)
            }
            Rvalue::MulAdd(a, b, c) => {
                for operand in [a, b, c] {
                    expect_ty("multiply-add operand", &Ty::F32, &self.operand_ty(operand)?)?;
                }
                Ok(Ty::F32)
            }
            Rvalue::Dot4I8Signed { a, b, acc } => {
                expect_ty("dot4_i8_signed operand a", &Ty::U32, &self.operand_ty(a)?)?;
                expect_ty("dot4_i8_signed operand b", &Ty::U32, &self.operand_ty(b)?)?;
                expect_ty(
                    "dot4_i8_signed accumulator",
                    &Ty::I32,
                    &self.operand_ty(acc)?,
                )?;
                Ok(Ty::I32)
            }
            Rvalue::UnaryOp(_, a) => self.operand_ty(a),
            Rvalue::MathUnary(_, a) => {
                let ty = self.operand_ty(a)?;
                if ty.is_float() {
                    Ok(ty)
                } else {
                    Err(VerifyErrorKind::InvalidOperandType {
                        what: "float math operand",
                        found: ty,
                    })
                }
            }
            Rvalue::Len(place) => {
                let ty = self.declared(place.local)?;
                let is_buffer = self.is_param(place.local)
                    && matches!(ty, Ty::Ref { pointee, .. } if matches!(**pointee, Ty::Slice(_)));
                // MIR spells the slice length `Len(*param)`; the bare param is accepted too.
                let is_whole_buffer =
                    matches!(place.projection.as_slice(), [] | [ProjectionElem::Deref]);
                if is_whole_buffer && is_buffer {
                    Ok(Ty::Usize)
                } else {
                    Err(VerifyErrorKind::MalformedPlace {
                        place: place.clone(),
                        reason: "Len needs a buffer param, optionally dereferenced",
                    })
                }
            }
            Rvalue::Cast { to, operand } => {
                self.scalar_operand_ty("cast operand", operand)?;
                if is_scalar(to) {
                    Ok(to.clone())
                } else {
                    Err(VerifyErrorKind::InvalidOperandType {
                        what: "cast target",
                        found: to.clone(),
                    })
                }
            }
            Rvalue::Narrow { to, operand } => {
                expect_ty("narrow operand", &Ty::F32, &self.operand_ty(operand)?)?;
                if matches!(to, Ty::F16 | Ty::BF16) {
                    Ok(to.clone())
                } else {
                    Err(VerifyErrorKind::InvalidOperandType {
                        what: "narrow target",
                        found: to.clone(),
                    })
                }
            }
            Rvalue::FromLowBits { to, operand } => {
                expect_ty("low-bits operand", &Ty::U32, &self.operand_ty(operand)?)?;
                if matches!(to, Ty::F16 | Ty::BF16) {
                    Ok(to.clone())
                } else {
                    Err(VerifyErrorKind::InvalidOperandType {
                        what: "low-bits target",
                        found: to.clone(),
                    })
                }
            }
            Rvalue::PackHalves { low, high } => {
                let low_ty = self.operand_ty(low)?;
                if !matches!(low_ty, Ty::F16 | Ty::BF16) {
                    return Err(VerifyErrorKind::InvalidOperandType {
                        what: "pack-halves operand",
                        found: low_ty,
                    });
                }
                expect_ty("pack-halves high", &low_ty, &self.operand_ty(high)?)?;
                Ok(Ty::U32)
            }
            Rvalue::Bitcast { to, operand } => {
                self.scalar_operand_ty("bitcast operand", operand)?;
                if is_scalar(to) {
                    Ok(to.clone())
                } else {
                    Err(VerifyErrorKind::InvalidOperandType {
                        what: "bitcast target",
                        found: to.clone(),
                    })
                }
            }
            Rvalue::Select {
                condition,
                if_true,
                if_false,
            } => {
                expect_ty("select condition", &Ty::Bool, &self.operand_ty(condition)?)?;
                let branch = self.scalar_operand_ty("select branch", if_true)?;
                expect_ty("select branch", &branch, &self.operand_ty(if_false)?)?;
                Ok(branch)
            }
            Rvalue::Fp8Encode { operand, .. } => {
                expect_ty("fp8 encode operand", &Ty::F32, &self.operand_ty(operand)?)?;
                Ok(Ty::U32)
            }
            Rvalue::WorkgroupLocalRead { idx, array } => {
                let decl = self.workgroup_array(*array)?;
                expect_ty("workgroup array index", &Ty::Usize, &self.operand_ty(idx)?)?;
                Ok(decl.elem_ty.clone())
            }
            Rvalue::ConstantTableRead { idx, table } => {
                let decl = self.constant_table(*table)?;
                expect_ty("constant table index", &Ty::Usize, &self.operand_ty(idx)?)?;
                if let Operand::Const(Constant::Usize(index)) = idx
                    && *index >= decl.words.len() as u64
                {
                    return Err(VerifyErrorKind::ConstantTableIndex {
                        table: *table,
                        len: decl.words.len(),
                        index: *index,
                    });
                }
                Ok(Ty::U32)
            }
            Rvalue::WorkgroupLocalAtomic {
                idx, value, array, ..
            } => {
                let decl = self.workgroup_array(*array)?;
                expect_ty("workgroup array index", &Ty::Usize, &self.operand_ty(idx)?)?;
                expect_ty("atomic operand", &decl.elem_ty, &self.operand_ty(value)?)?;
                Ok(decl.elem_ty.clone())
            }
            Rvalue::GlobalAtomic { place, value, .. } => {
                let element = self.writable_element(place)?;
                expect_ty("atomic operand", &element.ty, &self.operand_ty(value)?)?;
                Ok(element.ty)
            }
            Rvalue::WorkgroupLocalCompareExchange {
                idx,
                expected,
                desired,
                array,
            } => {
                let decl = self.workgroup_array(*array)?;
                expect_ty("workgroup array index", &Ty::Usize, &self.operand_ty(idx)?)?;
                expect_ty("expected value", &decl.elem_ty, &self.operand_ty(expected)?)?;
                expect_ty("desired value", &decl.elem_ty, &self.operand_ty(desired)?)?;
                Ok(decl.elem_ty.clone())
            }
            Rvalue::GlobalCompareExchange {
                place,
                expected,
                desired,
            } => {
                let element = self.writable_element(place)?;
                expect_ty("expected value", &element.ty, &self.operand_ty(expected)?)?;
                expect_ty("desired value", &element.ty, &self.operand_ty(desired)?)?;
                Ok(element.ty)
            }
            Rvalue::VectorLoad { place, align_bytes } => {
                let element =
                    self.element(place)?
                        .ok_or_else(|| VerifyErrorKind::MalformedPlace {
                            place: place.clone(),
                            reason: "VectorLoad needs a buffer element",
                        })?;
                match dest {
                    Ty::Vec { elem, .. } => {
                        expect_ty("vector load lane", &element.ty, elem)?;
                        let elem_bytes = elem.buffer_element_bytes().ok_or_else(|| {
                            VerifyErrorKind::InvalidOperandType {
                                what: "vector load lane",
                                found: (**elem).clone(),
                            }
                        })?;
                        if !align_bytes.is_power_of_two()
                            || *align_bytes < elem_bytes
                            || u64::from(*align_bytes) > crate::BUFFER_PARAM_ALIGN
                        {
                            return Err(VerifyErrorKind::VectorLoadAlignment {
                                align_bytes: *align_bytes,
                                elem_bytes,
                            });
                        }
                        Ok(dest.clone())
                    }
                    other => Err(VerifyErrorKind::InvalidOperandType {
                        what: "vector load destination",
                        found: other.clone(),
                    }),
                }
            }
            Rvalue::VectorSplat(op) => match dest {
                Ty::Vec { elem, .. } => {
                    expect_ty("splat operand", elem, &self.operand_ty(op)?)?;
                    Ok(dest.clone())
                }
                other => Err(VerifyErrorKind::InvalidOperandType {
                    what: "splat destination",
                    found: other.clone(),
                }),
            },
            Rvalue::VectorExtract { vector, lane } => match self.operand_ty(vector)? {
                Ty::Vec { elem, lanes } if *lane < lanes => Ok(*elem),
                Ty::Vec { lanes, .. } => {
                    Err(VerifyErrorKind::VectorLaneOutOfRange { lane: *lane, lanes })
                }
                other => Err(VerifyErrorKind::InvalidOperandType {
                    what: "vector extract operand",
                    found: other,
                }),
            },
            Rvalue::SubgroupShuffleXor { value, mask } => {
                if *mask >= COLLECTIVE_LANES {
                    return Err(VerifyErrorKind::ShuffleMaskOutOfRange { mask: *mask });
                }
                match self.operand_ty(value)? {
                    ty @ (Ty::F32 | Ty::I32 | Ty::U32) => Ok(ty),
                    other => Err(VerifyErrorKind::InvalidOperandType {
                        what: "subgroup shuffle operand",
                        found: other,
                    }),
                }
            }
        }
    }

    fn verify_terminator(&self, term: &Terminator) -> Check<()> {
        match term {
            Terminator::Goto { target } | Terminator::Barrier { target } => {
                self.block_exists(*target)
            }
            Terminator::SwitchInt { discr, targets } => {
                let ty = self.operand_ty(discr)?;
                if ty != Ty::Bool && !is_integer(&ty) {
                    return Err(VerifyErrorKind::InvalidOperandType {
                        what: "switch discriminant",
                        found: ty,
                    });
                }
                for (_, target) in &targets.branches {
                    self.block_exists(*target)?;
                }
                self.block_exists(targets.otherwise)
            }
            Terminator::ThreadIndexCall {
                destination,
                target,
                ..
            } => {
                expect_ty(
                    "thread index destination",
                    &Ty::Usize,
                    &self.place_ty(destination)?,
                )?;
                self.block_exists(*target)
            }
            Terminator::Return | Terminator::Trap { .. } => Ok(()),
        }
    }

    /// Every local read is assigned on every path from the entry to the read (forward must-analysis).
    /// Params are bound at entry and private arrays are filled element by element, so both count as
    /// defined from the start. Blocks the entry cannot reach are not checked.
    fn verify_definitions(&self) -> Result<(), VerifyError> {
        let n = self.locals.len();
        let mut entry_state = vec![false; n];
        for (i, decl) in self.locals.iter().enumerate() {
            entry_state[i] =
                self.is_param(Local { index: i as u32 }) || matches!(decl.ty, Ty::Array { .. });
        }
        // `state_in[b]`: locals assigned on every path into `b`; `None` until a path reaches it.
        let mut state_in: Vec<Option<Vec<bool>>> = vec![None; self.blocks.len()];
        state_in[0] = Some(entry_state);
        let mut work = vec![0usize];
        while let Some(b) = work.pop() {
            let mut state = state_in[b].clone().expect("queued blocks have a state");
            for stmt in &self.blocks[b].statements {
                stmt_defs(stmt, &mut |l| state[l.index as usize] = true);
            }
            terminator_defs(&self.blocks[b].terminator, &mut |l| {
                state[l.index as usize] = true
            });
            for succ in successors(&self.blocks[b].terminator) {
                let s = succ.index as usize;
                let merged = match &state_in[s] {
                    None => state.clone(),
                    Some(prev) => prev.iter().zip(&state).map(|(p, q)| *p && *q).collect(),
                };
                if state_in[s].as_ref() != Some(&merged) {
                    state_in[s] = Some(merged);
                    work.push(s);
                }
            }
        }
        for (b, block) in self.blocks.iter().enumerate() {
            let Some(mut state) = state_in[b].clone() else {
                continue;
            };
            let block_id = BlockId { index: b as u32 };
            for (index, stmt) in block.statements.iter().enumerate() {
                let mut undefined = None;
                stmt_uses(stmt, &mut |l| {
                    if !state[l.index as usize] {
                        undefined.get_or_insert(l);
                    }
                });
                if let Some(l) = undefined {
                    return Err(VerifyError {
                        site: Site::Statement {
                            block: block_id,
                            index,
                        },
                        kind: VerifyErrorKind::UseBeforeDefinition(l),
                    });
                }
                stmt_defs(stmt, &mut |l| state[l.index as usize] = true);
            }
            let mut undefined = None;
            terminator_uses(&block.terminator, &mut |l| {
                if !state[l.index as usize] {
                    undefined.get_or_insert(l);
                }
            });
            if let Some(l) = undefined {
                return Err(VerifyError {
                    site: Site::Terminator { block: block_id },
                    kind: VerifyErrorKind::UseBeforeDefinition(l),
                });
            }
        }
        Ok(())
    }

    /// The static counterpart to `interp`'s dynamic lockstep check (card 618, hardened by its
    /// review): reject a `SwitchInt` whose discriminant can differ between lanes of one workgroup
    /// unless every [`Terminator::Barrier`] reachable from it sits at or after its immediate
    /// post-dominator - the reconvergence point every arm is guaranteed (not merely able) to reach.
    /// Runs after [`Self::verify_definitions`], so every local read here is already known to be
    /// assigned on every path that reaches it.
    fn verify_divergent_control(&self) -> Result<(), VerifyError> {
        let ipdom = post_dominators(&self.blocks);
        // `state_in[b]`: for every local, the [`FlowState`] guaranteed to hold on every path into
        // `b` (the same forward must/may-analysis shape as `verify_definitions`, tracking both
        // the lane class and a possibly-racing buffer write instead of definite assignment).
        let mut state_in: Vec<Option<FlowState>> = vec![None; self.blocks.len()];
        state_in[0] = Some(FlowState::entry(self.locals.len(), self.workgroup_size));
        let mut work = vec![0usize];
        while let Some(b) = work.pop() {
            let mut flow = state_in[b].clone().expect("queued blocks have a state");
            flow.apply_block(&self.blocks[b]);
            for succ in successors(&self.blocks[b].terminator) {
                let s = succ.index as usize;
                let merged = match &state_in[s] {
                    None => flow.clone(),
                    Some(prev) => prev.merge(&flow),
                };
                if state_in[s].as_ref() != Some(&merged) {
                    state_in[s] = Some(merged);
                    work.push(s);
                }
            }
        }
        for (b, block) in self.blocks.iter().enumerate() {
            let Some(mut flow) = state_in[b].clone() else {
                continue; // unreachable from the entry block; nothing to check.
            };
            let block_id = BlockId { index: b as u32 };
            for (index, stmt) in block.statements.iter().enumerate() {
                if matches!(stmt, Statement::AsyncWaitGroup { .. }) && flow.uncommitted_async_copy {
                    return Err(VerifyError {
                        site: Site::Statement {
                            block: block_id,
                            index,
                        },
                        kind: VerifyErrorKind::UncommittedAsyncCopyBeforeWait,
                    });
                }
                flow.apply_statement(stmt);
            }
            let at_terminator = |kind| VerifyError {
                site: Site::Terminator { block: block_id },
                kind,
            };
            if matches!(block.terminator, Terminator::Barrier { .. }) && flow.uncommitted_async_copy
            {
                return Err(at_terminator(
                    VerifyErrorKind::UncommittedAsyncCopyAtBarrier,
                ));
            }
            if matches!(block.terminator, Terminator::Return)
                && (flow.uncommitted_async_copy || flow.pending_async_groups > 0)
            {
                return Err(at_terminator(VerifyErrorKind::UndrainedAsyncCopyAtReturn {
                    uncommitted: flow.uncommitted_async_copy,
                    pending: flow.pending_async_groups,
                }));
            }
            let Terminator::SwitchInt { discr, .. } = &block.terminator else {
                continue;
            };
            let class = operand_class(discr, &flow);
            if class == LaneClass::Uniform {
                continue;
            }
            let reconverge = ipdom[b];
            if let Some(barrier) = self.block_before(block_id, reconverge, |block| {
                matches!(block.terminator, Terminator::Barrier { .. })
            }) {
                return Err(at_terminator(
                    VerifyErrorKind::DivergentBarrierReachability {
                        branch: block_id,
                        barrier,
                        reconverge,
                    },
                ));
            }
            // A condition constant across each collective subgroup selects whole subgroups; only a
            // lane-varying one can split a fragment op's participants.
            if class.splits_subgroup()
                && let Some(op) = self.block_before(block_id, reconverge, |block| {
                    block.statements.iter().any(is_collective_op)
                })
            {
                return Err(at_terminator(
                    VerifyErrorKind::DivergentCollectiveParticipation {
                        branch: block_id,
                        op,
                        reconverge,
                    },
                ));
            }
        }
        Ok(())
    }

    /// The first block satisfying `wanted` that is reachable from `branch`'s own arms without first
    /// reaching `reconverge` (its immediate post-dominator): such a block sits strictly
    /// before the point every arm is guaranteed to reach, so some lanes could stop there while
    /// others take a different arm past it, or to a different block, before ever reconverging -
    /// unsafe regardless of what happens at or after `reconverge` itself (even a barrier there is
    /// fine: every arm is guaranteed to reach that exact block). `reconverge: None` (no block
    /// post-dominates every arm) searches unbounded: with no guaranteed reunion at all, any
    /// reachable block is already unprovable.
    fn block_before(
        &self,
        branch: BlockId,
        reconverge: Option<BlockId>,
        wanted: impl Fn(&BasicBlock) -> bool,
    ) -> Option<BlockId> {
        let mut visited = HashSet::new();
        let mut work = successors(&self.blocks[branch.index as usize].terminator);
        while let Some(b) = work.pop() {
            if Some(b) == reconverge || !visited.insert(b) {
                continue;
            }
            let block = &self.blocks[b.index as usize];
            if wanted(block) {
                return Some(b);
            }
            work.extend(successors(&block.terminator));
        }
        None
    }
}

/// How a value varies across the lanes of one workgroup, for [`Body::verify_divergent_control`]'s forward
/// dataflow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LaneClass {
    /// The same for every lane of the workgroup.
    Uniform,
    /// The same for every lane of one [`COLLECTIVE_LANES`]-lane subgroup, possibly different
    /// between subgroups (a warp selector such as `lane / 32`).
    Subgroup,
    /// The lane's own thread index along the contiguous (X) axis, or that index taken modulo a multiple
    /// of the subgroup size: each aligned subgroup holds 32 consecutive values starting at a multiple of
    /// 32. Only tracked when the workgroup's X extent is a multiple of the subgroup size, so a subgroup
    /// never straddles a row of the workgroup.
    Lane,
    /// Anything else: may differ between any two lanes.
    Varying,
}

impl LaneClass {
    /// The class of a local assigned `self` on one path and `other` on another.
    fn join(self, other: LaneClass) -> LaneClass {
        match (self, other) {
            (a, b) if a == b => a,
            (
                LaneClass::Uniform | LaneClass::Subgroup,
                LaneClass::Uniform | LaneClass::Subgroup,
            ) => LaneClass::Subgroup,
            _ => LaneClass::Varying,
        }
    }

    /// Whether a branch on this class can send lanes of one collective subgroup different ways.
    fn splits_subgroup(self) -> bool {
        matches!(self, LaneClass::Lane | LaneClass::Varying)
    }

    /// The class of a value computed from `self` by an operation this analysis does not model: a lane
    /// index loses its structure, every constant-per-group class survives.
    fn opaque(self) -> LaneClass {
        match self {
            LaneClass::Lane => LaneClass::Varying,
            other => other,
        }
    }
}

/// A local's classification for [`Body::verify_divergent_control`]'s forward dataflow: how its value varies
/// across lanes (`class`), and whether a write to it (only meaningful for a buffer param local) may have
/// happened on some path from the entry without an intervening barrier washing it out (`racy`) - card 618:
/// a scalar load at a uniform index is uniform only when no unsynchronized write to the same buffer can
/// race it.
#[derive(Clone, PartialEq, Debug)]
struct FlowState {
    class: Vec<LaneClass>,
    racy: Vec<bool>,
    /// Whether a subgroup's lanes are consecutive X indices (the workgroup's X extent is a multiple of
    /// [`COLLECTIVE_LANES`]): the precondition for any [`LaneClass::Lane`]/[`LaneClass::Subgroup`]
    /// reading of a thread index.
    subgroups_follow_x: bool,
    /// Whether an [`Statement::AsyncCopyGlobalToLds`] was issued on some path without a later commit.
    uncommitted_async_copy: bool,
    /// Upper bound on committed async-copy groups still in flight on some path into this point.
    pending_async_groups: u8,
}

impl FlowState {
    /// The state at the body's entry: every local uniform (params and never-yet-defined temporaries
    /// alike - a temporary is always overwritten by a uniform-or-not statement before any real use,
    /// already guaranteed by [`Body::verify_definitions`]), nothing yet written.
    fn entry(n: usize, workgroup_size: [u32; 3]) -> Self {
        FlowState {
            class: vec![LaneClass::Uniform; n],
            racy: vec![false; n],
            subgroups_follow_x: workgroup_size[0].is_multiple_of(COLLECTIVE_LANES),
            uncommitted_async_copy: false,
            pending_async_groups: 0,
        }
    }

    /// The meet of two paths into the same block: the join of the classes (a local can be varying via
    /// either path), racy where either does (a write on either path can still race a read here).
    fn merge(&self, other: &FlowState) -> FlowState {
        FlowState {
            class: self
                .class
                .iter()
                .zip(&other.class)
                .map(|(a, b)| a.join(*b))
                .collect(),
            racy: self
                .racy
                .iter()
                .zip(&other.racy)
                .map(|(a, b)| *a || *b)
                .collect(),
            subgroups_follow_x: self.subgroups_follow_x,
            uncommitted_async_copy: self.uncommitted_async_copy || other.uncommitted_async_copy,
            pending_async_groups: self.pending_async_groups.max(other.pending_async_groups),
        }
    }

    /// Apply every statement of `block`, then its `ThreadIndexCall`/`Barrier` terminator effect,
    /// updating `self` in place to the state as of leaving `block` (before any successor is chosen).
    fn apply_block(&mut self, block: &BasicBlock) {
        for stmt in &block.statements {
            self.apply_statement(stmt);
        }
        apply_thread_index_class(&block.terminator, self);
        if matches!(block.terminator, Terminator::Barrier { .. }) {
            // Every lane's writes before the barrier are visible to every lane's reads after it
            // (the same contract `interp`'s module doc describes), so nothing is racy anymore.
            self.racy.iter_mut().for_each(|r| *r = false);
        }
    }

    /// Apply one statement: update the local it defines (if any), then record the buffer it writes
    /// (if any) - in that order, so the definition sees the racy state as of *before* this
    /// statement's own write.
    fn apply_statement(&mut self, stmt: &Statement) {
        if let Some((idx, class)) = stmt_class(stmt, self) {
            self.class[idx] = class;
        }
        if let Some(written) = stmt_writes_buffer(stmt) {
            self.racy[written.index as usize] = true;
        }
        match stmt {
            Statement::AsyncCopyGlobalToLds { .. } => self.uncommitted_async_copy = true,
            Statement::AsyncCommitGroup => {
                self.uncommitted_async_copy = false;
                self.pending_async_groups = self.pending_async_groups.saturating_add(1);
            }
            Statement::AsyncWaitGroup { max_pending } => {
                self.pending_async_groups = self.pending_async_groups.min(*max_pending);
            }
            _ => {}
        }
    }
}

/// A statement that every lane of a collective subgroup must execute together: a subgroup shuffle, or a
/// `Wmma*` op over a fragment a subgroup holds. An op over a one-core fragment
/// ([`FragmentHolder::Core`]) has no participants: its body is one thread.
pub(crate) fn is_collective_op(stmt: &Statement) -> bool {
    match stmt {
        Statement::Assign(_, Rvalue::SubgroupShuffleXor { .. }) => true,
        Statement::WmmaLoad { shape, .. }
        | Statement::WmmaMma { shape, .. }
        | Statement::WmmaStore { shape, .. }
        | Statement::WmmaZero { shape, .. }
        | Statement::WmmaLoadLds { shape, .. }
        | Statement::WmmaStoreLds { shape, .. } => shape.holder() == Some(FragmentHolder::Subgroup),
        Statement::WmmaPackS8 { .. } => true,
        _ => false,
    }
}

/// The immediate post-dominator of every block: the nearest block every path from it - through the
/// real control-flow graph, a `Barrier`'s own target included - is guaranteed to reach, treating
/// every `Return` as flowing into one shared virtual exit (the standard way to make post-dominance
/// well-defined over a CFG with more than one exit; card 618). `None` for a
/// block that cannot reach that exit at all (every path from it loops forever): its arms' safety
/// cannot be proven to reconverge, so [`Body::block_before`] then searches unbounded instead of
/// stopping at a (non-existent) reconvergence point.
fn post_dominators(blocks: &[BasicBlock]) -> Vec<Option<BlockId>> {
    let n = blocks.len();
    let exit = n;
    let total = n + 1;
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (b, block) in blocks.iter().enumerate() {
        succ[b] = match &block.terminator {
            Terminator::Return => vec![exit],
            other => successors(other)
                .into_iter()
                .map(|t| t.index as usize)
                .collect(),
        };
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); total];
    for (u, targets) in succ.iter().enumerate() {
        for &v in targets {
            preds[v].push(u);
        }
    }
    // Postorder DFS from `exit` walking backward (adjacency = `preds`): reversed, this gives the
    // standard dominance algorithm's traversal order, `exit` first (rpo 0 = closest to the root).
    let mut reaches_exit = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit, 0)];
    reaches_exit[exit] = true;
    while let Some(top) = stack.last_mut() {
        let (node, idx) = *top;
        if idx < preds[node].len() {
            top.1 += 1;
            let child = preds[node][idx];
            if !reaches_exit[child] {
                reaches_exit[child] = true;
                stack.push((child, 0));
            }
        } else {
            postorder.push(node);
            stack.pop();
        }
    }
    let mut rpo = vec![usize::MAX; total];
    for (i, &node) in postorder.iter().rev().enumerate() {
        rpo[node] = i;
    }
    let order: Vec<usize> = postorder
        .iter()
        .rev()
        .copied()
        .filter(|&x| x != exit)
        .collect();
    let mut idom: Vec<Option<usize>> = vec![None; total];
    idom[exit] = Some(exit);
    let mut changed = true;
    while changed {
        changed = false;
        for &node in &order {
            let mut new_idom: Option<usize> = None;
            for &p in &succ[node] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(cur, p, &idom, &rpo),
                });
            }
            if let Some(ni) = new_idom
                && idom[node] != Some(ni)
            {
                idom[node] = Some(ni);
                changed = true;
            }
        }
    }
    (0..n)
        .map(|b| {
            idom[b]
                .filter(|&d| d != exit)
                .map(|d| BlockId { index: d as u32 })
        })
        .collect()
}

/// The nearest common ancestor of `a`/`b` in the (partially built) post-dominator tree: walk the
/// finger with the larger `rpo` number up its `idom` chain until both fingers meet (Cooper, Harvey
/// and Kennedy's `Intersect`; `rpo` numbers a node's dominators as strictly smaller, so "larger rpo"
/// means "further from the root").
fn intersect(mut a: usize, mut b: usize, idom: &[Option<usize>], rpo: &[usize]) -> usize {
    while a != b {
        while rpo[a] > rpo[b] {
            a = idom[a].expect("a processed node has an idom");
        }
        while rpo[b] > rpo[a] {
            b = idom[b].expect("a processed node has an idom");
        }
    }
    a
}

/// `Some((local index, class))` when `stmt` defines a scalar local's value directly: a bare-local
/// `Assign` (mirrors [`stmt_defs`]). `None` otherwise: a store through a place defines no local, and a
/// matrix-fragment op's `dst` is a `Ty::Fragment` the verifier never lets a branch read.
fn stmt_class(stmt: &Statement, flow: &FlowState) -> Option<(usize, LaneClass)> {
    match stmt {
        Statement::Assign(place, rvalue) if place.projection.is_empty() => {
            Some((place.local.index as usize, rvalue_class(rvalue, flow)))
        }
        // A lane's own accumulator element: it differs between any two lanes.
        Statement::WmmaElemRead { dst, .. } => Some((dst.index as usize, LaneClass::Varying)),
        _ => None,
    }
}

/// The buffer `stmt` writes to, if any (mirrors [`stmt_uses`]'s write-through-a-place case, plus the
/// two rvalues that write as a side effect of computing their result): a plain store through a place
/// (`place.projection` non-empty - a bare-local `Assign` defines a local instead, never a store), a
/// vector or matrix-fragment store, or a global atomic/compare-exchange's target. Feeds
/// [`FlowState::racy`] (card 618); a workgroup-local (LDS) write is not a buffer and
/// is irrelevant here (an LDS read is unconditionally thread-varying regardless of racy state).
fn stmt_writes_buffer(stmt: &Statement) -> Option<Local> {
    match stmt {
        Statement::Assign(place, rvalue) => {
            if !place.projection.is_empty() {
                return Some(place.local);
            }
            match rvalue {
                Rvalue::GlobalAtomic { place, .. }
                | Rvalue::GlobalCompareExchange { place, .. } => Some(place.local),
                _ => None,
            }
        }
        Statement::VectorStore { place, .. } => Some(place.local),
        Statement::WmmaStore { tile, .. } => Some(tile.local),
        _ => None,
    }
}

/// A `ThreadIndexCall` sets its destination's class: `GroupX`/`GroupY`/`GroupZ` (the workgroup index)
/// are the same for every lane of one workgroup. The X dispatch/local id is a [`LaneClass::Lane`] and the
/// Y/Z ids are constant within a subgroup when subgroups follow X; otherwise every id varies lane to lane
/// by construction.
fn apply_thread_index_class(term: &Terminator, flow: &mut FlowState) {
    if let Terminator::ThreadIndexCall {
        destination, dim, ..
    } = term
        && destination.projection.is_empty()
    {
        flow.class[destination.local.index as usize] = match (dim, flow.subgroups_follow_x) {
            (IndexAxis::GroupX | IndexAxis::GroupY | IndexAxis::GroupZ, _) => LaneClass::Uniform,
            (IndexAxis::X | IndexAxis::LocalX, true) => LaneClass::Lane,
            (IndexAxis::Y | IndexAxis::Z | IndexAxis::LocalY | IndexAxis::LocalZ, true) => {
                LaneClass::Subgroup
            }
            (_, false) => LaneClass::Varying,
        };
    }
}

/// An [`Rvalue`]'s class: constants and [`Rvalue::Len`] (a buffer's length, the same for every lane) are
/// uniform; a workgroup-local or atomic/compare-exchange read is conservatively lane-varying (its
/// index, ordering or contents may differ per lane, and this analysis does not track them precisely
/// enough to prove otherwise); an operation of constant-per-group operands is constant per group.
fn rvalue_class(rvalue: &Rvalue, flow: &FlowState) -> LaneClass {
    match rvalue {
        Rvalue::Use(op) => operand_class(op, flow),
        Rvalue::UnaryOp(_, op)
        | Rvalue::MathUnary(_, op)
        | Rvalue::VectorSplat(op)
        | Rvalue::VectorExtract { vector: op, .. } => operand_class(op, flow).opaque(),
        Rvalue::BinaryOp(op, a, b) => binary_class(*op, a, b, flow),
        Rvalue::BinaryOpNoContract(_, a, b) => operand_class(a, flow)
            .opaque()
            .join(operand_class(b, flow).opaque()),
        Rvalue::MulAdd(a, b, c) | Rvalue::Dot4I8Signed { a, b, acc: c } => operand_class(a, flow)
            .opaque()
            .join(operand_class(b, flow).opaque())
            .join(operand_class(c, flow).opaque()),
        Rvalue::Cast { operand, .. }
        | Rvalue::Narrow { operand, .. }
        | Rvalue::FromLowBits { operand, .. }
        | Rvalue::Bitcast { operand, .. }
        | Rvalue::Fp8Encode { operand, .. } => operand_class(operand, flow).opaque(),
        Rvalue::PackHalves { low, high } => operand_class(low, flow)
            .opaque()
            .join(operand_class(high, flow).opaque()),
        Rvalue::Select {
            condition,
            if_true,
            if_false,
        } => operand_class(condition, flow)
            .opaque()
            .join(operand_class(if_true, flow).opaque())
            .join(operand_class(if_false, flow).opaque()),
        Rvalue::Len(_) => LaneClass::Uniform,
        Rvalue::ConstantTableRead { idx, .. } => operand_class(idx, flow).opaque(),
        Rvalue::WorkgroupLocalRead { .. }
        | Rvalue::WorkgroupLocalAtomic { .. }
        | Rvalue::GlobalAtomic { .. }
        | Rvalue::WorkgroupLocalCompareExchange { .. }
        | Rvalue::GlobalCompareExchange { .. }
        | Rvalue::VectorLoad { .. } => LaneClass::Varying,
        // Each lane receives its partner's value, so the result differs between lanes of one subgroup
        // whatever the operand's class.
        Rvalue::SubgroupShuffleXor { .. } => LaneClass::Varying,
    }
}

/// A binary operation's class. Two constant-per-group operands give a constant-per-group result (the
/// coarser of the two). A [`LaneClass::Lane`] operand keeps structure only against a positive constant
/// multiple of the subgroup size `c`: `lane / c` and `lane < c` (or `lane >= c`) select the same value for
/// every lane of an aligned subgroup, and `lane % c` is again a lane index. Everything else with a lane
/// operand is varying.
fn binary_class(op: BinOp, a: &Operand, b: &Operand, flow: &FlowState) -> LaneClass {
    let (ca, cb) = (operand_class(a, flow), operand_class(b, flow));
    match (ca, cb) {
        (LaneClass::Uniform | LaneClass::Subgroup, LaneClass::Uniform | LaneClass::Subgroup) => {
            ca.join(cb)
        }
        (LaneClass::Lane, _) if is_subgroup_multiple(b) => match op {
            BinOp::Div | BinOp::Lt | BinOp::Ge => LaneClass::Subgroup,
            BinOp::Rem => LaneClass::Lane,
            _ => LaneClass::Varying,
        },
        // `c > lane` is `lane < c`; `c <= lane` is `lane >= c`.
        (_, LaneClass::Lane) if is_subgroup_multiple(a) => match op {
            BinOp::Gt | BinOp::Le => LaneClass::Subgroup,
            _ => LaneClass::Varying,
        },
        _ => LaneClass::Varying,
    }
}

/// A positive integer constant that is a multiple of [`COLLECTIVE_LANES`].
fn is_subgroup_multiple(op: &Operand) -> bool {
    let value = match op {
        Operand::Const(Constant::Usize(v)) => *v,
        Operand::Const(Constant::U32(v)) => u64::from(*v),
        Operand::Const(Constant::I32(v)) if *v > 0 => *v as u64,
        _ => return false,
    };
    value > 0 && value.is_multiple_of(u64::from(COLLECTIVE_LANES))
}

fn operand_class(op: &Operand, flow: &FlowState) -> LaneClass {
    match op {
        Operand::Const(_) => LaneClass::Uniform,
        Operand::Copy(place) | Operand::Move(place) => place_class(place, flow),
    }
}

/// A bare local's class comes from `flow.class`; reading through any projection (a buffer or
/// private array element) is lane-varying unless it is a `[Deref, Index]` element of a shared
/// buffer (`element()`'s `binding: Some(..)`) at an index that is constant per group *and* the buffer is
/// not `flow.racy` (card 618): with both, every lane of the group addresses the same memory with no
/// unsynchronized write racing the read, so every lane reads back the same value (the "scalar load"
/// every real GPU compiler's uniformity analysis makes - `offsets[expert]` with a `GroupX`-derived
/// `expert`, from the grouped-dequant-gemm kernel, and no store to `offsets` anywhere in the body, is
/// exactly this). A private array's `[Index]` element is never uniform this way even at a uniform,
/// race-free index: it is per-thread storage, so different lanes can hold different contents at the
/// same index.
fn place_class(place: &Place, flow: &FlowState) -> LaneClass {
    match place.projection.as_slice() {
        [] => flow.class[place.local.index as usize],
        [ProjectionElem::Deref, ProjectionElem::Index(i)] => match flow.class[i.index as usize] {
            class @ (LaneClass::Uniform | LaneClass::Subgroup)
                if !flow.racy[place.local.index as usize] =>
            {
                class
            }
            _ => LaneClass::Varying,
        },
        _ => LaneClass::Varying,
    }
}

fn successors(term: &Terminator) -> Vec<BlockId> {
    match term {
        Terminator::Goto { target }
        | Terminator::Barrier { target }
        | Terminator::ThreadIndexCall { target, .. } => vec![*target],
        Terminator::SwitchInt { targets, .. } => targets
            .branches
            .iter()
            .map(|(_, b)| *b)
            .chain([targets.otherwise])
            .collect(),
        Terminator::Return | Terminator::Trap { .. } => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LocalDecl, SwitchTargets};

    fn l(index: u32) -> Local {
        Local { index }
    }

    fn slice_ty(elem: Ty, mutable: bool) -> Ty {
        Ty::Ref {
            mutable,
            pointee: Box::new(Ty::Slice(Box::new(elem))),
        }
    }

    fn src_elem(param: u32, idx_local: u32) -> Place {
        Place {
            local: l(param),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(idx_local))],
        }
    }

    /// Minimal valid async-copy kernel: `_1: &[src_ty]`, `_2: usize = 0`, `_3: bool = true`, LDS[0]: `[dst_ty; 32]`.
    fn base_async_body(src_ty: Ty, dst_ty: Ty, extra_stmts: Vec<Statement>) -> Body {
        let locals = vec![Ty::Unit, slice_ty(src_ty, false), Ty::Usize, Ty::Bool]
            .into_iter()
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let mut stmts = vec![
            Statement::Assign(
                Place::local(l(2)),
                Rvalue::Use(Operand::Const(Constant::Usize(0))),
            ),
            Statement::Assign(
                Place::local(l(3)),
                Rvalue::Use(Operand::Const(Constant::Bool(true))),
            ),
        ];
        stmts.extend(extra_stmts);
        let mut body = Body::new(
            "async_verify",
            1,
            locals,
            vec![BasicBlock {
                statements: stmts,
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: dst_ty,
            len: 32,
        });
        body
    }

    #[test]
    fn valid_async_copy_forms_and_two_stage_loop_verify() {
        for (src_ty, dst_ty, bytes, cache, pred) in [
            (Ty::F32, Ty::F32, 4, AsyncCopyCache::CacheAll, None),
            (Ty::F32, Ty::F32, 8, AsyncCopyCache::CacheAll, None),
            (Ty::F32, Ty::F32, 16, AsyncCopyCache::CacheAll, None),
            (
                Ty::F32,
                Ty::F32,
                16,
                AsyncCopyCache::BypassL1,
                Some(Operand::Copy(Place::local(l(3)))),
            ),
            (Ty::F64, Ty::F64, 8, AsyncCopyCache::CacheAll, None),
            (Ty::F64, Ty::F64, 16, AsyncCopyCache::BypassL1, None),
            (Ty::F16, Ty::U32, 4, AsyncCopyCache::CacheAll, None),
            (
                Ty::F16,
                Ty::U32,
                16,
                AsyncCopyCache::BypassL1,
                Some(Operand::Copy(Place::local(l(3)))),
            ),
            (Ty::BF16, Ty::U32, 8, AsyncCopyCache::CacheAll, None),
            (Ty::BF16, Ty::U32, 16, AsyncCopyCache::BypassL1, None),
        ] {
            let body = base_async_body(
                src_ty.clone(),
                dst_ty.clone(),
                vec![
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Const(Constant::Usize(0)),
                        src: src_elem(1, 2),
                        bytes,
                        cache,
                        predicate: pred,
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
            );
            body.verify()
                .unwrap_or_else(|e| panic!("{src_ty:?}->{dst_ty:?} {bytes}B {cache:?}: {e}"));
        }

        // 2-stage pipelined loop: prologue commits 2 groups; loop waits(1), barrier, issues + commits;
        // exit drains with wait(0) before return.
        let locals = vec![Ty::Unit, slice_ty(Ty::F16, false), Ty::Usize, Ty::Bool]
            .into_iter()
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let copy = || Statement::AsyncCopyGlobalToLds {
            dst_array: 0,
            dst_idx: Operand::Const(Constant::Usize(0)),
            src: src_elem(1, 2),
            bytes: 16,
            cache: AsyncCopyCache::BypassL1,
            predicate: Some(Operand::Copy(Place::local(l(3)))),
        };
        let blocks = vec![
            // bb0: prologue (pending = 2)
            BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(l(2)),
                        Rvalue::Use(Operand::Const(Constant::Usize(0))),
                    ),
                    Statement::Assign(
                        Place::local(l(3)),
                        Rvalue::Use(Operand::Const(Constant::Bool(true))),
                    ),
                    copy(),
                    Statement::AsyncCommitGroup,
                    copy(),
                    Statement::AsyncCommitGroup,
                ],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            },
            // bb1: loop header (wait(1) -> pending = 1, then barrier)
            BasicBlock {
                statements: vec![Statement::AsyncWaitGroup { max_pending: 1 }],
                terminator: Terminator::Barrier {
                    target: BlockId { index: 2 },
                },
            },
            // bb2: branch to continue loop or exit
            BasicBlock {
                statements: vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(
                        BinOp::Add,
                        Operand::Copy(Place::local(l(2))),
                        Operand::Const(Constant::Usize(8)),
                    ),
                )],
                terminator: Terminator::SwitchInt {
                    discr: Operand::Copy(Place::local(l(3))),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 4 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            },
            // bb3: refill stage + commit (pending = 2), back-edge to bb1
            BasicBlock {
                statements: vec![copy(), Statement::AsyncCommitGroup],
                terminator: Terminator::Goto {
                    target: BlockId { index: 1 },
                },
            },
            // bb4: drain remaining group before return
            BasicBlock {
                statements: vec![Statement::AsyncWaitGroup { max_pending: 0 }],
                terminator: Terminator::Return,
            },
        ];
        let mut ring = Body::new("async_ring_verify", 1, locals, blocks);
        ring.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 64,
        });
        ring.verify().expect("2-stage async ring verifies");
    }

    #[test]
    fn invalid_async_copy_width_cache_source_and_types_are_rejected() {
        // Bad bytes (not in {4, 8, 16})
        for bytes in [0u8, 2, 12, 32] {
            let body = base_async_body(
                Ty::F32,
                Ty::F32,
                vec![
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Const(Constant::Usize(0)),
                        src: src_elem(1, 2),
                        bytes,
                        cache: AsyncCopyCache::CacheAll,
                        predicate: None,
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
            );
            assert_eq!(
                body.verify().unwrap_err().kind,
                VerifyErrorKind::InvalidAsyncCopyBytes { bytes }
            );
        }

        // BypassL1 forbidden for 4 and 8 bytes
        for bytes in [4u8, 8] {
            let body = base_async_body(
                Ty::F32,
                Ty::F32,
                vec![
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Const(Constant::Usize(0)),
                        src: src_elem(1, 2),
                        bytes,
                        cache: AsyncCopyCache::BypassL1,
                        predicate: None,
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
            );
            assert_eq!(
                body.verify().unwrap_err().kind,
                VerifyErrorKind::InvalidAsyncCopyCache {
                    cache: AsyncCopyCache::BypassL1,
                    bytes,
                }
            );
        }

        // Local-alloca private array source rejected
        let mut alloca_body = base_async_body(Ty::F32, Ty::F32, vec![]);
        alloca_body.locals.push(LocalDecl {
            ty: Ty::Array {
                elem: Box::new(Ty::F32),
                len: 8,
            },
            mutable: true,
        });
        alloca_body.blocks[0].statements.extend([
            Statement::AsyncCopyGlobalToLds {
                dst_array: 0,
                dst_idx: Operand::Const(Constant::Usize(0)),
                src: Place {
                    local: l(4),
                    projection: vec![ProjectionElem::Index(l(2))],
                },
                bytes: 16,
                cache: AsyncCopyCache::BypassL1,
                predicate: None,
            },
            Statement::AsyncCommitGroup,
            Statement::AsyncWaitGroup { max_pending: 0 },
        ]);
        assert!(matches!(
            alloca_body.verify().unwrap_err().kind,
            VerifyErrorKind::InvalidAsyncCopySource { .. }
        ));

        // Incompatible element types and non-dividing width
        for (src_ty, dst_ty, bytes) in [
            (Ty::F32, Ty::U32, 16),
            (Ty::F32, Ty::F16, 16),
            (Ty::U32, Ty::F16, 16),
            (Ty::F64, Ty::F64, 4),
        ] {
            let body = base_async_body(
                src_ty.clone(),
                dst_ty.clone(),
                vec![
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Const(Constant::Usize(0)),
                        src: src_elem(1, 2),
                        bytes,
                        cache: AsyncCopyCache::CacheAll,
                        predicate: None,
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
            );
            assert_eq!(
                body.verify().unwrap_err().kind,
                VerifyErrorKind::InvalidAsyncCopyElementTypes {
                    src_elem: src_ty,
                    dst_elem: dst_ty,
                    bytes,
                }
            );
        }

        // Out-of-range dst_array
        let bad_arr = base_async_body(
            Ty::F32,
            Ty::F32,
            vec![
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 1,
                    dst_idx: Operand::Const(Constant::Usize(0)),
                    src: src_elem(1, 2),
                    bytes: 4,
                    cache: AsyncCopyCache::CacheAll,
                    predicate: None,
                },
                Statement::AsyncCommitGroup,
                Statement::AsyncWaitGroup { max_pending: 0 },
            ],
        );
        assert_eq!(
            bad_arr.verify().unwrap_err().kind,
            VerifyErrorKind::UndeclaredWorkgroupArray(1)
        );

        // Commit/wait without workgroup_locals
        for stmt in [
            Statement::AsyncCommitGroup,
            Statement::AsyncWaitGroup { max_pending: 0 },
        ] {
            let mut body = base_async_body(Ty::F32, Ty::F32, vec![stmt]);
            body.workgroup_locals.clear();
            assert_eq!(
                body.verify().unwrap_err().kind,
                VerifyErrorKind::AsyncGroupWithoutWorkgroupMemory
            );
        }
    }

    #[test]
    fn uncommitted_or_undrained_async_copies_are_rejected() {
        let copy = Statement::AsyncCopyGlobalToLds {
            dst_array: 0,
            dst_idx: Operand::Const(Constant::Usize(0)),
            src: src_elem(1, 2),
            bytes: 16,
            cache: AsyncCopyCache::BypassL1,
            predicate: None,
        };

        // Uncommitted at AsyncWaitGroup
        let at_wait = base_async_body(
            Ty::F32,
            Ty::F32,
            vec![copy.clone(), Statement::AsyncWaitGroup { max_pending: 0 }],
        );
        assert_eq!(
            at_wait.verify().unwrap_err().kind,
            VerifyErrorKind::UncommittedAsyncCopyBeforeWait
        );

        // Uncommitted at Barrier
        let mut at_barrier = base_async_body(Ty::F32, Ty::F32, vec![copy.clone()]);
        at_barrier.blocks[0].terminator = Terminator::Barrier {
            target: BlockId { index: 1 },
        };
        at_barrier.blocks.push(BasicBlock {
            statements: vec![
                Statement::AsyncCommitGroup,
                Statement::AsyncWaitGroup { max_pending: 0 },
            ],
            terminator: Terminator::Return,
        });
        assert_eq!(
            at_barrier.verify().unwrap_err().kind,
            VerifyErrorKind::UncommittedAsyncCopyAtBarrier
        );

        // Uncommitted at Return
        let uncommitted_ret = base_async_body(Ty::F32, Ty::F32, vec![copy.clone()]);
        assert_eq!(
            uncommitted_ret.verify().unwrap_err().kind,
            VerifyErrorKind::UndrainedAsyncCopyAtReturn {
                uncommitted: true,
                pending: 0,
            }
        );

        // Committed but undrained (pending = 1) at Return
        let undrained_ret = base_async_body(
            Ty::F32,
            Ty::F32,
            vec![copy.clone(), Statement::AsyncCommitGroup],
        );
        assert_eq!(
            undrained_ret.verify().unwrap_err().kind,
            VerifyErrorKind::UndrainedAsyncCopyAtReturn {
                uncommitted: false,
                pending: 1,
            }
        );

        // Committed and waited only to max_pending = 1 before Return
        let partial_wait_ret = base_async_body(
            Ty::F32,
            Ty::F32,
            vec![
                copy,
                Statement::AsyncCommitGroup,
                Statement::AsyncWaitGroup { max_pending: 1 },
            ],
        );
        assert_eq!(
            partial_wait_ret.verify().unwrap_err().kind,
            VerifyErrorKind::UndrainedAsyncCopyAtReturn {
                uncommitted: false,
                pending: 1,
            }
        );
    }

    #[test]
    fn async_copy_uses_are_tracked_for_definite_assignment() {
        // Undefined predicate local `_3` must be caught by `verify_definitions`.
        let locals = vec![Ty::Unit, slice_ty(Ty::F32, false), Ty::Usize, Ty::Bool]
            .into_iter()
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let mut body = Body::new(
            "async_undef_pred",
            1,
            locals,
            vec![BasicBlock {
                statements: vec![
                    Statement::Assign(
                        Place::local(l(2)),
                        Rvalue::Use(Operand::Const(Constant::Usize(0))),
                    ),
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Const(Constant::Usize(0)),
                        src: src_elem(1, 2),
                        bytes: 16,
                        cache: AsyncCopyCache::BypassL1,
                        predicate: Some(Operand::Copy(Place::local(l(3)))),
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: 16,
        });
        assert_eq!(
            body.verify().unwrap_err().kind,
            VerifyErrorKind::UseBeforeDefinition(l(3))
        );
    }
}
