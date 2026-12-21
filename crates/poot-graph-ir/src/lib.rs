//! poot-graph-ir: a backend-neutral, flat-SSA, primitive tensor-op graph IR plus a tracer.
//!
//! The graph is the program: a model forward is traced once, run with type-only [`Traced`] handles, into
//! a [`Graph`] of [`OpKind`] operations. Model blocks (attention, norms, RoPE, MoE routing) are built
//! from these primitives as compositions: the generic algebra under [`ops`], a family's blocks above this
//! crate. Every value carries a host-computed [`TensorType`]
//! ([`OpKind::infer`] is the single source of truth) and no data. Plain host Rust: no GPU, no LLVM. Design
//! lineage: jaxpr / DynamicJaxprTrace.

pub mod analysis;
mod budget;
mod builder;
#[cfg(test)]
mod builder_budget_tests;
/// A constant table defined outside the IR, as a graph names it.
mod computed_table;
/// Composite ops defined by their decomposition into primitives (Card 556, ADR-0101 tier 1).
#[cfg(any(test, feature = "test-support"))]
pub mod decompose;
mod error;
mod graph;
/// The canonical in-graph index-bounds guard and its validation witness (card 372c).
mod index_guard;
mod op;
#[cfg(test)]
mod operand_dtype_tests;
pub mod ops;
/// Graph constant names and source types of a packed linear: the `{linear_id}.packed_weight_source` /
/// `{linear_id}.packed_scale_source` spelling and the scale byte width each carrier is shaped by.
mod packed_source;
/// The declared narrowing of the ops that multiply two float operands, and the driver policy that selects it.
mod precision;
/// The interval analysis of I32 values and the declared slot ranges it starts from (POOT-726).
mod range;
/// The checked forward write map of an in-place row write.
mod slot_map;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod types;
mod weight_ref;

pub use budget::{AllocationSite, Attempted, BudgetResource, TraceBudgetExceeded, TraceLimits};
pub use builder::{Builder, Outputs, Resumed, ScanResult, Traced};
pub use computed_table::{ConstTable, TableConst};
pub use error::{BuilderError, GraphValidationError, Requirement, ShapeError};
pub use graph::{
    Atom, BoundaryId, ComputedConst, EditError, Eqn, Export, Graph, GraphEdit, LayerIndex,
    LayerTagError, OwnedSlot, Slot, SlotKey, StatePolicy, StateRole, StateRows, Storage,
    ValidationId, ValidationPacketError, ValidationPacketLayout, ValueId, ValueMeta, ValueTable,
    WitnessLedger,
};
pub use index_guard::{GuardValues, IndexGuardEmitError, IndexGuardError, emit_index_guard};
pub use op::{
    AttentionAttrs, BlockTopKAttrs, ContractionHead, ContractionRows, ElementwiseBinOp,
    ElementwiseUnOp, ExpertGrouping, ExpertRows, FusedOp, FusedOperand, FusedRegion, FusedStep,
    KeyLayout, KvBound, LaneId, LocalId, MASKED_LOGIT, MAX_SIBLINGS, MIN_SIBLINGS, MaskOperand,
    OpClass, OpKind, RedOp, RowRegion, RowStep, SampleRule, ScanAttrs, ScanFamily, ScanLayout,
    ScanOutput, ScanQkRepeat, SelectedAttentionAttrs, SiblingKind, SiblingOutput, SinkOperand,
    StableRankAttrs, gumbel_noise, random_uniform_at,
};
pub use packed_source::{PackedSourceName, packed_source_type, packed_stack_source_type};
pub use precision::{
    ActivationQuant, FragmentDtype, MatmulPrecision, OperandPrecision, q8_1_row_words,
};
pub use range::{IndexRange, RangeFacts, ValueBound, value_ranges};
pub use slot_map::{ForwardSlotMap, SlotMapError};
pub use types::{DTypeClass, DTypeClassExt, Operands, Scalar, TensorType};
pub use weight_ref::WeightRef;

#[cfg(any(test, feature = "test-support"))]
pub use {
    graph::{ExecutionValidationFailure, MAX_VALIDATION_PACKET_BYTES, RenameError},
    op::{BlockTopKLayout, SelectedAttentionLayout, hash32},
    packed_source::packed_source_constants,
};
