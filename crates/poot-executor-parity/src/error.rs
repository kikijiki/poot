//! Why a parity row failed: either a call into the code under test (or into building its fixture) failed,
//! and the cause is its own typed error, or everything ran and a check of the row does not hold.

use poot_executor::ExecError;
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::{BuilderError, EditError, OperandPrecision, SlotMapError, Storage};
use poot_graph_plan::multi_device::topology::DeviceId;
use poot_graph_plan::{Capability, CompileError, PlanError, staged::StagedCompileError};
use poot_tensor::{CarrierError, DType, HostViewLengthError};
use poot_test_util::ToleranceExceeded;

use crate::Policy;

/// A parity row's failure. `at` says which row, step or call it was.
#[derive(Debug, thiserror::Error)]
pub enum ParityError {
    /// A call failed.
    #[error("{at}: {source}")]
    Call {
        /// The row and the call.
        at: String,
        /// What the call returned.
        #[source]
        source: Box<CallError>,
    },
    /// The calls succeeded and the row's check does not hold.
    #[error("{at}: {source}")]
    Check {
        /// The row, and the step or case.
        at: String,
        /// What does not hold.
        #[source]
        source: Box<RowCheck>,
    },
}

impl ParityError {
    /// The capability the planner refused, when the failure is a compile the planner refused: what a row
    /// that expects a typed refusal matches.
    pub fn refused_capability(&self) -> Option<&Capability> {
        let Self::Call { source, .. } = self else {
            return None;
        };
        let CallError::Compile(compile) = &**source else {
            return None;
        };
        match &**compile {
            StagedCompileError::Refused(refusal) => Some(&refusal.missing),
            StagedCompileError::Compile(CompileError::Plan(plan)) => match &**plan {
                PlanError::Refused(refusal) => Some(&refusal.missing),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The typed error of a call a parity row makes.
#[derive(Debug, thiserror::Error)]
pub enum CallError {
    /// The executor.
    #[error(transparent)]
    Exec(#[from] ExecError),
    /// The compile.
    #[error(transparent)]
    Compile(Box<StagedCompileError>),
    /// The graph builder.
    #[error(transparent)]
    Build(#[from] BuilderError),
    /// A graph edit.
    #[error(transparent)]
    Edit(#[from] EditError),
    /// A weight's bytes.
    #[error(transparent)]
    Weight(#[from] poot_quant::weights::DenseWeightError),
    /// A weight store's keys.
    #[error(transparent)]
    DuplicateWeight(#[from] poot_quant::weights::DuplicateWeightKey),
    /// A slot map.
    #[error(transparent)]
    SlotMap(#[from] SlotMapError),
    /// A host tensor's bytes.
    #[error(transparent)]
    Carrier(#[from] CarrierError),
    /// A host view over bytes of another length.
    #[error(transparent)]
    HostView(#[from] HostViewLengthError),
}

impl From<StagedCompileError> for CallError {
    fn from(error: StagedCompileError) -> Self {
        Self::Compile(Box::new(error))
    }
}

/// Puts the row and the call on a failed call's error.
pub(crate) trait CallContext<T> {
    fn at(self, at: impl FnOnce() -> String) -> Result<T, ParityError>;
}

impl<T, E: Into<CallError>> CallContext<T> for Result<T, E> {
    fn at(self, at: impl FnOnce() -> String) -> Result<T, ParityError> {
        self.map_err(|error| ParityError::Call {
            at: at(),
            source: Box::new(error.into()),
        })
    }
}

/// How one step's output differs from the oracle's.
#[derive(Debug, thiserror::Error)]
pub enum StepDifference {
    /// Another dtype or shape.
    #[error("{got_dtype} {got_shape:?} vs the oracle's {want_dtype} {want_shape:?}")]
    Type {
        /// The device output's dtype.
        got_dtype: DType,
        /// The device output's shape.
        got_shape: Vec<usize>,
        /// The oracle's dtype.
        want_dtype: DType,
        /// The oracle's shape.
        want_shape: Vec<usize>,
    },
    /// One of the two does not read as f32.
    #[error("the output does not read as f32")]
    Unreadable,
    /// The oracle's output is too close to zero for the comparison to see a wrong device.
    #[error(
        "the oracle's largest element is {signal}, not above the {class:?} signal floor {floor}: the \
         fixture cannot show a wrong device"
    )]
    NoSignal {
        /// The oracle's largest magnitude.
        signal: f32,
        /// The program's class.
        class: Tier2Class,
        /// The magnitude the class needs.
        floor: f32,
    },
    /// An element is further from the oracle's than the class allows.
    #[error("{worst} outside the {class:?} tolerance {tolerance}")]
    OffTolerance {
        /// The worst element.
        worst: ToleranceExceeded,
        /// The program's class.
        class: Tier2Class,
        /// The class's tolerance.
        tolerance: f32,
    },
}

/// What a parity row requires and did not get.
#[derive(Debug, thiserror::Error)]
pub enum RowCheck {
    /// A step's output is not the oracle's.
    #[error(transparent)]
    Differs(#[from] StepDifference),
    /// A write map's graph input declares no pool range.
    #[error("declares no pool range")]
    WriteMapWithoutPool,
    /// A write map's fixture value is not I32.
    #[error("is not I32")]
    WriteMapNotI32,
    /// The device reports no timestamps.
    #[error("the device reports no timestamps")]
    NoTimestamps,
    /// The profile states no host cost per replay, or did not count every replay call.
    #[error("the profile does not report the host cost of every replay: {replay:?}")]
    NoReplayHostCost {
        /// What the window's replay counter holds.
        replay: poot_profile::ReplayTiming,
    },
    /// The device's measurement has no span.
    #[error("no device span")]
    NoDeviceSpan,
    /// A fixture with no step to time.
    #[error("no step")]
    NoStep,
    /// A replay's output is not the recording's.
    #[error("not bit-identical to the first pass (first differing byte {first_byte} of {len})")]
    ReplayBytes {
        /// The first byte that differs.
        first_byte: usize,
        /// The output's length in bytes.
        len: usize,
    },
    /// A replayed live length's output is not the recording's.
    #[error("not bit-identical to the first pass")]
    ReplayDiffers,
    /// No attention reads the paged pools through the slot map.
    #[error("no attention reads the pools through the slot map: {ops:?}")]
    NotPaged {
        /// The planned ops.
        ops: Vec<String>,
    },
    /// The plan materializes the gathered view of the paged pools.
    #[error("the plan still materializes the gathered view ({movement}): {ops:?}")]
    GatherMaterialized {
        /// The movement op.
        movement: String,
        /// The planned ops.
        ops: Vec<String>,
    },
    /// The live decode did not plan the split attention.
    #[error(
        "the live decode planned (dispatches, scratch) = {planned:?}, not the split plan (2, 1)"
    )]
    NotSplitPlan {
        /// Dispatches and scratch buffers of the attention.
        planned: (usize, usize),
    },
    /// An output of another length than the oracle's.
    #[error("{got} elements against the oracle's {want}")]
    Length {
        /// The device's element count.
        got: usize,
        /// The oracle's.
        want: usize,
    },
    /// An output further from the oracle than the row's absolute tolerance.
    #[error("worst absolute error {worst} against the oracle exceeds {tolerance}")]
    AbsoluteError {
        /// The worst element's error.
        worst: f32,
        /// The tolerance.
        tolerance: f32,
    },
    /// The attention the row reads was not generated.
    #[error("the live decode did not plan a generated attention")]
    NotGeneratedAttention,
    /// A generated attention whose schedule is not split-KV.
    #[error("the live decode did not plan the split plan: {spec:?}")]
    NotSplitSchedule {
        /// The planned attention.
        spec: Box<poot_kernelgen::AttentionSpec>,
    },
    /// No attention equation.
    #[error("no attention equation")]
    NoAttention,
    /// A program with no stage.
    #[error("no stage")]
    NoStage,
    /// Two capacities that were to plan different grids did not.
    #[error(
        "the two capacities must plan different grids, the larger the wider: {small_grid} splits at \
         {small_capacity} keys, {large_grid} at {large_capacity}"
    )]
    GridsNotWider {
        /// The splits at the small capacity.
        small_grid: usize,
        /// The small capacity.
        small_capacity: usize,
        /// The splits at the large capacity.
        large_grid: usize,
        /// The large capacity.
        large_capacity: usize,
    },
    /// A non-finite element in an output that must be finite.
    #[error("a non-finite output")]
    NonFinite,
    /// The same live prefix gave other bits under another capacity.
    #[error(
        "the output at capacity {large_capacity} ({large_grid} splits) is not bit-identical to capacity \
         {small_capacity} ({small_grid} splits)"
    )]
    CapacityDependent {
        /// The splits at the small capacity.
        small_grid: usize,
        /// The small capacity.
        small_capacity: usize,
        /// The splits at the large capacity.
        large_grid: usize,
        /// The large capacity.
        large_capacity: usize,
    },
    /// A live decode that planned no attention dispatch.
    #[error("the live decode planned no attention dispatch")]
    NoAttentionDispatch,
    /// A graph const the fixture holds no tensor for.
    #[error("no tensor for const {name}")]
    MissingTensor {
        /// The const's name.
        name: String,
    },
    /// A graph input of a storage the fixture does not bind.
    #[error("unexpected input storage {storage:?}")]
    UnexpectedInput {
        /// The input's storage.
        storage: Storage,
    },
    /// A const input with no name.
    #[error("a const without a name")]
    UnnamedConst,
    /// A slot input with no key.
    #[error("a slot without a key")]
    UnkeyedSlot,
    /// A pipeline stage that did not plan its split attention on its own device.
    #[error(
        "each stage must plan its one attention as the split plan (2, 1) on its device: {planned:?}"
    )]
    StagePlans {
        /// Each stage's device, with the dispatches and scratch buffers of its attention.
        planned: Vec<(DeviceId, Option<(usize, usize)>)>,
    },
    /// A pipeline graph without the position slot it was built with.
    #[error("the pipeline reads no Slot::Pos")]
    NoPositionSlot,
    /// A fixture with a late input that compiled to one stage.
    #[error("the fixture is cut into two stages by its late input")]
    NotCutByLateInput,
    /// A device built with timing reported no measurement.
    #[error("a timing-enabled device must report Measured")]
    NotMeasured,
    /// Dispatch times that do not each name a plan step.
    #[error("the step's {rows} dispatch times must each name a plan step, found {buckets}")]
    UnnamedDispatches {
        /// The device's dispatch rows.
        rows: usize,
        /// The report's buckets, as printed.
        buckets: String,
    },
    /// An executable that computed with another's constants.
    #[error("the executable did not compute its own constants (got {got:?}, want {want:?})")]
    ForeignConstants {
        /// The first elements of the device's output.
        got: Vec<f32>,
        /// The oracle's.
        want: Vec<f32>,
    },
    /// Other operand precisions than the row narrows to.
    #[error("expected {expected} f16 operations, found {found:?}")]
    OperandPrecisions {
        /// How many f16 operations the program must hold.
        expected: usize,
        /// The precisions it holds.
        found: Vec<OperandPrecision>,
    },
    /// An overflow past f16's range that reached the output as finite values.
    #[error("the overflow reached the output as finite values")]
    OverflowStayedFinite,
    /// A program that narrows no operand under the policy the row is about.
    #[error("no equation of the program compiled under {policy:?} reads narrowed operands")]
    NothingNarrowed {
        /// The policy.
        policy: Policy,
    },
    /// An attention planned with a kernel that is no generated attention.
    #[error("not a generated attention: {choice}")]
    NotAttentionKernel {
        /// The planner's choice, as printed.
        choice: String,
    },
    /// A fragment attention that was planned with another schedule.
    #[error("the planner picked {schedule:?}, not fragments")]
    NotFragmentSchedule {
        /// The planned schedule.
        schedule: Box<poot_kernelgen::AttentionSchedule>,
    },
    /// A range detector that let an overflow pass.
    #[error("the detector let a step past f16's range pass")]
    DetectorPassed,
    /// A detector fault that does not name what it must.
    #[error("the fault does not name {names:?}: {fault}")]
    FaultDoesNotName {
        /// The parts the fault's message must hold.
        names: Vec<String>,
        /// The fault.
        #[source]
        fault: Box<ParityError>,
    },
    /// A fused block with no more side outputs than its reference.
    #[error("{fused} side outputs fused, {reference} in the reference")]
    SideOutputs {
        /// The fused block's.
        fused: usize,
        /// The reference's.
        reference: usize,
    },
    /// A fused block that launches no fewer kernels than its reference.
    #[error("{fused} launches fused, {reference} in the reference")]
    Launches {
        /// The fused block's.
        fused: usize,
        /// The reference's.
        reference: usize,
    },
    /// A fused element whose bits are not the reference's.
    #[error("element {element}: {fused} fused, {reference} in the reference")]
    FusedElement {
        /// The element's index.
        element: usize,
        /// The fused value.
        fused: f32,
        /// The reference's.
        reference: f32,
    },
    /// A select output that is not F32.
    #[error("{who} is not F32")]
    SelectNotF32 {
        /// The oracle or the device.
        who: &'static str,
    },
    /// A select whose words are not the ones it defines.
    #[error("{who} words {got:#010x?}, want {want:#010x?}")]
    SelectWords {
        /// The oracle or the device.
        who: &'static str,
        /// The output words.
        got: Vec<u32>,
        /// The words the select defines.
        want: Vec<u32>,
    },
    /// A select case that was not lowered the way the case says.
    #[error("(plain Select eqns, fused regions holding a Select) is {found:?}, want {want:?}")]
    SelectLowering {
        /// The counts planned.
        found: (usize, usize),
        /// The counts the case names.
        want: (usize, usize),
    },
    /// A state output of another dtype than the state's.
    #[error("the output is not {expected}")]
    OutputDtype {
        /// The state's dtype.
        expected: DType,
    },
    /// A carried state pool that is not what the host model holds.
    #[error("slots {slots:?} live {live:?}: device {got:?} != oracle {want:?}")]
    StateDiverged {
        /// The pool rows the step's rows continue.
        slots: Vec<usize>,
        /// Which step rows commit.
        live: Vec<bool>,
        /// The device's output.
        got: Vec<i32>,
        /// The host model's.
        want: Vec<i32>,
    },
    /// A reset of a row outside the pool that was not refused as one.
    #[error("must be a StateRow refusal, got {got}")]
    RowNotRefused {
        /// What the reset returned, as printed.
        got: String,
    },
}

impl RowCheck {
    /// The failure of this check at `at`.
    pub(crate) fn at(self, at: impl Into<String>) -> ParityError {
        ParityError::Check {
            at: at.into(),
            source: Box::new(self),
        }
    }
}
