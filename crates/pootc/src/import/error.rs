//! Why a kernel's Stable MIR does not import.
//!
//! A rustc value (a type, a projection, a statement) is held as its `Debug` rendering, taken while the
//! compiler's context is live: the value itself cannot be printed outside it.

use poot_kernel_ir as kir;

/// Why one `#[kernel]` item has no [`kir::Body`].
#[derive(Debug, thiserror::Error)]
pub(crate) enum ImportError {
    /// The kernel uses something outside the supported subset.
    #[error("unsupported in kernel: {0}")]
    Unsupported(#[from] OutsideSubset),
    /// The kernel's `for` loop is not in a shape the counter-loop rewrite reads.
    #[error("for-loop: {0}")]
    ForLoop(#[from] ForLoopShape),
    /// The item has no MIR body.
    #[error("item has no MIR body")]
    NoMirBody,
    /// rustc could not type a callee.
    #[error("callee type: {0}")]
    CalleeType(#[source] rustc_public::Error),
    /// rustc could not read a constant.
    #[error("{constant} constant read failed: {source}")]
    ConstantRead {
        /// The constant's type.
        constant: &'static str,
        /// rustc's error.
        #[source]
        source: rustc_public::Error,
    },
    /// A float constant's allocation is not as wide as its type.
    #[error("{constant} const is {len} bytes, not {expected}")]
    ConstantWidth {
        /// The constant's type.
        constant: &'static str,
        /// The allocation's length.
        len: usize,
        /// The type's width.
        expected: usize,
    },
    /// A declared workgroup extent or array length is past `u32`.
    #[error("{declaration} {value} does not fit a u32")]
    DeclarationTooLarge {
        /// What was declared.
        declaration: &'static str,
        /// The value.
        value: u64,
    },
    /// A `wg_read`/`wg_write` call with no array id.
    #[error("an LDS access without an array id")]
    LdsAccessWithoutArray,
    /// A call the importer replaces has no block to return to.
    #[error("diverging {call}")]
    Diverging {
        /// The call.
        call: &'static str,
    },
    /// A math intrinsic call with no argument.
    #[error("math intrinsic call has no argument")]
    MathWithoutArgument,
    /// The importer assigned no trap code, or reserved no trap block, for a terminator that traps: an
    /// importer bug.
    #[error("internal error: {terminator} terminator with no trap {missing} assigned")]
    NoTrap {
        /// The MIR terminator.
        terminator: &'static str,
        /// What is missing.
        missing: &'static str,
    },
}

/// A construct outside the kernel subset.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OutsideSubset {
    #[error("type {found}")]
    Type { found: String },
    #[error("place projection {found}")]
    PlaceProjection { found: String },
    #[error("operand {found}")]
    Operand { found: String },
    #[error("non-literal constant kind {found}")]
    ConstantKind { found: String },
    #[error("constant of type {found}")]
    ConstantType { found: String },
    #[error("binary op {found}")]
    BinaryOp { found: String },
    #[error(
        "for-loop: only `for k in a..b` (exclusive), `for k in a..=b` (inclusive), and `for x in slice` \
         are supported - `.rev()`/`.step_by()` are not in the subset yet"
    )]
    Iterator,
    #[error("PtrMetadata of a non-place operand")]
    PtrMetadataOperand,
    #[error("rvalue {found}")]
    Rvalue { found: String },
    #[error("statement {found}")]
    Statement { found: String },
    #[error("terminator {found}")]
    Terminator { found: String },
    #[error(
        "call to `{callee}` (only the thread/local/group index intrinsics, unary float-math like \
         `x.sqrt()`, `x.max()`/`x.min()`, the LDS intrinsics \
         `workgroup_barrier()`/`wg_read()`/`wg_write()`, `atomic_add(buffer, index, value)`, and \
         `no_contract_add(a, b)` are allowed in a kernel)"
    )]
    Call { callee: String },
    #[error(
        "{needed_by} needs a declared workgroup shape: add `workgroup(..)` to the kernel's `#[kernel(..)]`"
    )]
    UndeclaredWorkgroup { needed_by: &'static str },
    #[error("{declaration} must be a constant")]
    NotConstant { declaration: &'static str },
    #[error("a workgroup extent of 0")]
    ZeroWorkgroupExtent,
    #[error("the workgroup shape is declared twice")]
    WorkgroupDeclaredTwice,
    #[error("an LDS intrinsic call that is not a direct function call")]
    IndirectLdsCall,
    #[error("an LDS intrinsic call without an element type")]
    UntypedLdsCall,
    #[error("workgroup-local array element type {element:?} (f32, u32 or i32)")]
    LdsElement { element: kir::Ty },
    #[error(
        "workgroup-local array {array} is used but not declared (declare it with `lds(T, len)`, in \
         array-id order; {declared} declared)"
    )]
    UndeclaredLdsArray { array: u8, declared: usize },
    #[error("workgroup-local array {array} is declared {declared:?} but accessed as {accessed:?}")]
    LdsAccessType {
        array: u8,
        declared: kir::Ty,
        accessed: kir::Ty,
    },
    #[error("LDS array id (the first arg of wg_read/wg_write) must be a constant 0..255")]
    LdsArrayId,
    #[error("atomic_add: the buffer arg must be a slice parameter (a place, not a value)")]
    AtomicAddBuffer,
    #[error(
        "atomic_add: the index arg must be a `usize` local (bind it with `let`), not a literal"
    )]
    AtomicAddIndex,
}

/// What in a `for` loop's MIR the counter-loop rewrite cannot follow.
#[derive(Clone, Copy, Debug, thiserror::Error)]
pub(crate) enum ForLoopShape {
    #[error("diverging Iterator::next")]
    DivergingNext,
    #[error("expected switchInt after Iterator::next")]
    NoSwitch,
    #[error("unexpected switchInt shape (want None=0, Some=1)")]
    SwitchTargets,
    #[error("couldn't find the loop variable (Some-arm Downcast)")]
    NoLoopVariable,
    #[error("next has no self arg")]
    NoSelfArgument,
    #[error("next self arg is not a place")]
    SelfNotAPlace,
    #[error("couldn't trace next back to its into_iter")]
    UntracedIterator,
}
