//! The contract's errors (dexec 3.5: `Fault` is kernel asserts only). Core review CR30
//! adds the failure-lifecycle distinction: an executable that may hold dirty state after a failure
//! needs a full reset before its next step (`NeedsReset`), and a device that failed to clean up after
//! an aborted transaction can never be reused (`Poisoned`).

use crate::device::ShareError;
use poot_graph_ir::{BoundaryId, SlotKey, ValidationPacketError, ValueId};
use poot_graph_plan::multi_device::HomeMismatch;
use poot_graph_plan::staged::SyncId;
use poot_graph_plan::{Target, multi_device::topology::DeviceId, staged::StageId};
use poot_target::{BufferStorage, ShareMechanism};
use poot_tensor::DType;

/// Why an [`crate::Executor`] call failed. A failure that may have left an executable's state dirty is reported as [`ExecError::NeedsReset`] on the next step; a device that cannot clean up after an abort is [`ExecError::Poisoned`] for good.
#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    /// Loading weights, an entry or a kernel failed; see [`DeviceLoadError`].
    #[error(transparent)]
    Load(Box<DeviceLoadError>),
    /// A step input or state reset did not match what the entry declares; see [`BindError`].
    #[error(transparent)]
    Bind(Box<BindError>),
    /// A kernel assert or unreachable fired (Card 531c). Never a device-level failure; raised only
    /// from `Device::synchronize` reading the staged fault words.
    #[error("kernel `{kernel}` trapped (assert/unreachable code {code})")]
    Fault {
        /// The plan key of the kernel that trapped.
        kernel: String,
        /// The assert or unreachable code the kernel staged.
        code: u32,
    },
    /// The validated session's planted packet failed before any output readback (R472-006, ADR-0101
    /// decision 2's validated session).
    #[error(transparent)]
    Validation(Box<ValidationPacketError>),
    /// A dispatch asserted a length its buffer cannot hold; see [`DispatchError`]. Raised by the engine before
    /// any device sees the dispatch.
    #[error(transparent)]
    Dispatch(Box<DispatchError>),
    /// The backend device reported a failure; see [`DeviceError`].
    #[error(transparent)]
    Device(Box<DeviceError>),
    /// A step output's bytes did not form a host tensor of the declared dtype and shape.
    #[error(transparent)]
    Carrier(#[from] poot_tensor::CarrierError),
    /// The executable's state may be dirty after a prior failure; `step` refuses until a complete
    /// `reset_state(All)` restores it (core review CR30).
    #[error("executable {0:?} needs a complete reset before its next step")]
    NeedsReset(crate::ExecutableId),
    /// The device could not establish a reusable state after an aborted transaction; no further work
    /// can run on it, and resetting an executable cannot clear this (core review CR30).
    #[error("the device is poisoned and cannot accept further work")]
    Poisoned,
    /// The host that served a sync point refused it (an expert id outside the table, a pool too
    /// small for the step). The step did not complete: the executable needs a reset.
    #[error("host sync refused: {0}")]
    Host(Box<dyn std::error::Error + Send + Sync>),
    /// A step reached a sync point and the host handed in [`crate::NoSync`].
    #[error("sync point {point:?} needs a host: the step was run with NoSync")]
    NoHostSync {
        /// The sync point the step reached.
        point: poot_graph_plan::staged::SyncId,
    },
    /// A coordinator refused a multi-device program or device before any device work.
    #[error(transparent)]
    Coordinator(Box<crate::CoordinatorError>),
    /// A chained step was refused before any device work; see [`ChainError`].
    #[error(transparent)]
    Chain(Box<ChainError>),
    /// A stage of the program was compiled for a device this engine does not drive.
    #[error("stage {stage:?} is placed on {program:?}; this engine drives {engine:?}")]
    Placement {
        /// The stage whose placement is refused.
        stage: StageId,
        /// The device the stage was compiled for.
        program: DeviceId,
        /// The device this engine drives.
        engine: DeviceId,
    },
    /// A planned residency, or a program run over one, was refused; see [`HomeError`].
    #[error(transparent)]
    Home(Box<HomeError>),
}

/// Why an executor refused a residency plan at [`crate::Executor::load_weights`], or an entry over the
/// executable's homes at [`crate::Executor::add_entry`]. A refusal of an entry is raised before any
/// device work of it.
#[derive(Debug, thiserror::Error)]
pub enum HomeError {
    /// The plan places a home on a device the executor does not drive.
    #[error("state {state} has a home on {device:?}, which this executor does not drive")]
    ForeignDevice {
        /// The state's name.
        state: String,
        /// The device.
        device: DeviceId,
    },
    /// The plan shares a home through a mechanism one of its devices does not declare for its side of
    /// it, or between devices that do not both allocate from the host's memory.
    #[error(
        "state {state} is planned shared through {mechanism:?}, which {device:?} does not declare for \
         that"
    )]
    Mechanism {
        /// The state's name.
        state: String,
        /// The device whose topology does not allow it.
        device: DeviceId,
        /// The mechanism.
        mechanism: ShareMechanism,
    },
    /// A device failed to export or import a shared home.
    #[error("device {device:?} did not share the home of state {state}: {source}")]
    Share {
        /// The state's name.
        state: String,
        /// The device.
        device: DeviceId,
        /// What the device answered.
        #[source]
        source: ShareError,
    },
    /// A device exported another handle than the home: another mechanism, or fewer bytes.
    #[error(
        "device {device:?} exported state {state} as {got:?}; the home is {need} bytes through \
         {mechanism:?}"
    )]
    Handle {
        /// The state's name.
        state: String,
        /// The exporting device.
        device: DeviceId,
        /// The planned mechanism.
        mechanism: ShareMechanism,
        /// The home's bytes.
        need: u64,
        /// The handle's mechanism and bytes.
        got: (ShareMechanism, u64),
    },
    /// A stage declares a state the plan gives its device no home of, or in another form than the home.
    #[error(transparent)]
    Mismatch(#[from] HomeMismatch),
    /// Two stages of one entry on distinct devices bind one shared home and one of them writes it. A
    /// step orders only the stages a transfer connects, so such a program has no defined result.
    #[error(
        "stages on {first:?} and {second:?} bind the shared home of state {state} within one step, \
         and one writes it"
    )]
    SharedInStep {
        /// The state's name.
        state: String,
        /// The device of the earlier stage.
        first: DeviceId,
        /// The device of the later one.
        second: DeviceId,
    },
    /// An entry of an executable loaded without a plan declares a state on a device that does not hold
    /// it while another device does: a second home, which starts zeroed and misses every write the
    /// first has taken. A state two devices hold needs a residency plan, which allocates its homes at
    /// load.
    #[error(
        "state {state} is held on {held:?}; an entry cannot add a second home of it on {device:?} \
         without a residency plan"
    )]
    SecondHome {
        /// The state's name.
        state: String,
        /// A device that holds it.
        held: DeviceId,
        /// The device the entry declares it on.
        device: DeviceId,
    },
}

impl From<HomeError> for ExecError {
    fn from(error: HomeError) -> Self {
        ExecError::Home(Box::new(error))
    }
}

impl From<DeviceLoadError> for ExecError {
    fn from(error: DeviceLoadError) -> Self {
        ExecError::Load(Box::new(error))
    }
}

/// Why a chained step was refused. Raised before any device work.
#[derive(Debug, thiserror::Error)]
pub enum ChainError {
    /// A chain has at least one step.
    #[error("a chained step has no steps")]
    Empty,
    /// Two steps of a chain name one entry, which would share its input buffers across steps.
    #[error("entry {0:?} is named by two steps of one chain")]
    RepeatedEntry(crate::EntryId),
    /// A step of the chain pauses for the host (a pooled-expert sync point, a late input) or reads its
    /// tokens on the host (a hosted gather), so the next step cannot follow on the device.
    #[error("entry {0:?} needs the host between its stages and cannot be chained")]
    NeedsHost(crate::EntryId),
    /// The entry exports no value under the picked-token boundary, or has no slot for the fed token.
    #[error("entry {entry:?} has no {what}")]
    NoFeed {
        /// The entry.
        entry: crate::EntryId,
        /// What is missing.
        what: &'static str,
    },
    /// The picked token and the slot it feeds do not share a lane or an extent, so a device copy cannot
    /// move one into the other.
    #[error("entry {entry:?}: the picked token ({picked:?}) cannot feed the slot ({slot:?})")]
    FeedLanes {
        /// The entry.
        entry: crate::EntryId,
        /// The picked token's storage and element count.
        picked: (BufferStorage, usize),
        /// The fed slot's storage and element count.
        slot: (BufferStorage, usize),
    },
    /// The executor runs one device program at a time and cannot order one step's device work after
    /// another's without the host.
    #[error("this executor does not chain steps")]
    Unsupported,
}

impl From<ChainError> for ExecError {
    fn from(error: ChainError) -> Self {
        ExecError::Chain(Box::new(error))
    }
}

impl From<BindError> for ExecError {
    fn from(error: BindError) -> Self {
        ExecError::Bind(Box::new(error))
    }
}

impl From<ValidationPacketError> for ExecError {
    fn from(error: ValidationPacketError) -> Self {
        ExecError::Validation(Box::new(error))
    }
}

impl From<DispatchError> for ExecError {
    fn from(error: DispatchError) -> Self {
        ExecError::Dispatch(Box::new(error))
    }
}

impl From<DeviceError> for ExecError {
    fn from(error: DeviceError) -> Self {
        ExecError::Device(Box::new(error))
    }
}

/// Why the engine refused a dispatch before handing it to the device. The one check every backend shares:
/// a kernel trusts the element length it is published, so no length may exceed the buffer bound to it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DispatchError {
    /// An argument's asserted element count exceeds the capacity of the buffer bound to it.
    #[error(
        "dispatch argument {arg} asserts {elems} elements from byte offset {offset} but its buffer holds {capacity} (the output is the last argument)"
    )]
    ArgExceedsBuffer {
        /// The argument's position: the inputs in kernel parameter order, then the output.
        arg: usize,
        /// The byte offset the argument is bound at ([`crate::Arg::offset`]).
        offset: u64,
        /// The element count the dispatch asserted for the argument.
        elems: usize,
        /// The element capacity of the bound buffer ([`crate::Device::buffer_elems`]).
        capacity: usize,
    },
}

/// Why a program does not run on the device the engine drives.
#[derive(Debug, thiserror::Error)]
pub enum TargetMismatch {
    /// The program was compiled for a different target than the device's.
    #[error("program was compiled for {program:?}, the device is {device:?}")]
    Program {
        /// The target the program was compiled for.
        program: Box<Target>,
        /// The target of the device.
        device: Box<Target>,
    },
    /// The state-commit copy kernel launches a thread grid, which the device does not have.
    #[error("a kernel state copy needs a thread grid, which {device:?} does not have")]
    NoThreadGrid {
        /// The target of the device.
        device: Box<Target>,
    },
    /// The program has regions and the device has no region loader.
    #[error("the program has regions, and the device {device:?} loads none")]
    NoRegionLoader {
        /// The target of the device.
        device: Box<Target>,
    },
}

/// Which of a stage's values a [`PlanInvalid::Unmaterialized`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueUse {
    /// An operand of an equation or a region.
    Operand,
    /// The next value of a carried state.
    StateOutput,
    /// The stage's primary output.
    Output,
    /// A validation packet source.
    ValidationSource,
    /// A side output, which its region's dispatch writes.
    SideOutput,
}

/// An invariant of a compiled program the engine found broken while loading it. [`poot_graph_plan::compile`]
/// establishes every one, so each names a defect in the program, not a missing capability.
#[derive(Debug, thiserror::Error)]
pub enum PlanInvalid {
    /// A computed constant of the program has no exact value: typing refuses such a constant before a graph
    /// holds it.
    #[error("computed constant: {0}")]
    ComputedConstant(poot_graph_ir::error::ShapeError),
    /// A value needs a buffer of a storage with no element lane
    /// ([`poot_target::BufferStorage::device_elems`]): compile refuses such a value.
    #[error("a buffer of storage {storage} has no element lane")]
    NoElementLane {
        /// The planned storage.
        storage: BufferStorage,
    },
    /// A value is read, committed or returned before any step placed it in a buffer.
    #[error("{value} is used as {usage:?} before anything materializes it")]
    Unmaterialized {
        /// The value.
        value: ValueId,
        /// What read it.
        usage: ValueUse,
    },
    /// A computed value or a scratch buffer has no arena slot in the buffer plan.
    #[error("the buffer plan gave equation {eqn} no arena slot for {what:?}")]
    NoArenaSlot {
        /// The equation's output.
        eqn: ValueId,
        /// The buffer: the output, or a scratch.
        what: poot_graph_plan::Sink,
    },
    /// A dispatch binds an operand its equation does not have.
    #[error("a dispatch of equation {eqn} binds operand {operand}, which the equation lacks")]
    UnboundOperand {
        /// The equation's output.
        eqn: ValueId,
        /// The operand index.
        operand: usize,
    },
    /// A dispatch binds a scratch buffer its plan does not declare.
    #[error("a dispatch of equation {eqn} binds the undeclared scratch {scratch:?}")]
    UndeclaredScratch {
        /// The equation's output.
        eqn: ValueId,
        /// The scratch.
        scratch: poot_graph_plan::ScratchId,
    },
    /// A dispatch writes a different number of side outputs than its region projects.
    #[error(
        "a dispatch of equation {eqn} writes {written} side outputs, but its region projects {projected}"
    )]
    SideOutputCount {
        /// The equation's output.
        eqn: ValueId,
        /// Side outputs the dispatch writes.
        written: usize,
        /// Side outputs the graph projects from the region.
        projected: usize,
    },
    /// A graph-artifact equation belongs to no region.
    #[error("equation {eqn} is a graph node outside any region")]
    GraphNodeOutsideRegion {
        /// The equation's output.
        eqn: ValueId,
    },
    /// A region returns no value.
    #[error("the region of equations {first}..{end} returns no value")]
    RegionReturnsNothing {
        /// The region's first equation index.
        first: usize,
        /// One past its last equation index.
        end: usize,
    },
    /// A program for a GPU target has a region: [`poot_graph_plan::compile`] gives such a target per-equation
    /// kernels.
    #[error("the program has regions, and {target:?} runs per-equation kernels")]
    RegionOnGpu {
        /// The program's target, which is the device's.
        target: Box<Target>,
    },
    /// A program for an NPU target dispatches an equation outside every region.
    #[error("the program has per-equation kernels, and the NPU {target:?} runs only regions")]
    KernelsOnNpu {
        /// The program's target, which is the device's.
        target: Box<Target>,
    },
    /// A pooled F16 table is planned in the packed-F16 lane, which only a const holds: the pool replaces a
    /// table's const with a slot.
    #[error("pooled table {name} is planned in the packed-F16 lane")]
    PooledPackedF16 {
        /// The table's name.
        name: String,
    },
    /// A pool map slot is planned in a lane that cannot hold its I32 words.
    #[error("a pool map slot of storage {storage} cannot hold I32 words")]
    PoolMapLane {
        /// The slot's planned storage.
        storage: BufferStorage,
    },
}

/// Which rows or columns of a stored source a view asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceCut {
    /// A run of rows.
    RowRange,
    /// Rows in a given order.
    RowOrder,
    /// A run of columns.
    ColumnRange,
}

/// What a valid program asks for that the engine does not implement.
#[derive(Debug, thiserror::Error)]
pub enum UnsupportedProgram {
    /// A weight view cuts rows or columns out of a packed source stored planar, which has no byte range
    /// for that cut.
    #[error("weight {name}: a {cut:?} cut of a planar packed source")]
    PlanarSourceCut {
        /// The const's name.
        name: String,
        /// The cut.
        cut: SourceCut,
    },
    /// A weight declares that its values are finite in bf16, which no bind check reads.
    #[error("weight {name}: a bf16 finiteness bound")]
    Bf16FiniteBound {
        /// The const's name.
        name: String,
    },
    /// A packed weight source declares a bound on its values, which a check cannot read from packed bytes.
    #[error("weight {name}: a declared value bound on a packed source")]
    BoundOnPackedSource {
        /// The const's name.
        name: String,
    },
    /// A graph input with device storage, which the executor binds to nothing.
    #[error("{value} is a graph input with device storage")]
    DeviceStorageInput {
        /// The input.
        value: ValueId,
    },
    /// A cross-device transfer of more bytes than this host can address.
    #[error("a transfer of {bytes} bytes is past the host's address space")]
    TransferTooLarge {
        /// The transfer's size.
        bytes: u64,
    },
    /// The host asked for a tensor of an output whose lane is packed or mirrored.
    #[error("a host tensor of an output in a packed or mirrored lane")]
    PackedHostOutput,
    /// A write of rows into a carried state whose lane the host cannot encode.
    #[error("state {name}: the host cannot encode rows in storage {storage}")]
    StateRowLane {
        /// The state's name.
        name: String,
        /// The state's storage.
        storage: BufferStorage,
    },
}

/// What a carried state was declared as. Two entries of one executable that name one state share its buffer,
/// so they must agree on all of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateSchema {
    /// The state's shape and dtype.
    pub aval: poot_graph_ir::TensorType,
    /// The role its graph traced it with, which decides its reset, rollback and row policy.
    pub role: poot_graph_ir::StateRole,
    /// Its device storage.
    pub storage: BufferStorage,
}

impl std::fmt::Display for StateSchema {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {:?} in {}", self.aval, self.role, self.storage)
    }
}

/// Why weights, an entry or a kernel could not be loaded onto a device. Every variant is raised before the failed load publishes anything an entry could run.
#[derive(Debug, thiserror::Error)]
pub enum DeviceLoadError {
    /// A checkpoint file mapped under the executable's weight store changed after it was loaded
    /// (ADR-0103 amendment: the identity check at each bind batch). Nothing was uploaded from it.
    #[error(transparent)]
    SourceChanged(#[from] poot_quant::SourceChanged),
    /// The program and the device the engine drives do not fit each other; see [`TargetMismatch`].
    #[error(transparent)]
    TargetMismatch(#[from] TargetMismatch),
    /// The program breaks an invariant [`poot_graph_plan::compile`] establishes: a defect of whatever built
    /// it, never something a caller's model or inputs can cause. See [`PlanInvalid`].
    #[error("invalid program: {0}")]
    PlanInvalid(#[from] PlanInvalid),
    /// A valid program asks for something the engine does not implement; see [`UnsupportedProgram`].
    #[error("unsupported: {0}")]
    Unsupported(#[from] UnsupportedProgram),
    /// A view's plan binds its root at a byte offset that is not inside it: not a whole number of the root's
    /// elements, or past its end. The planner's split never produces one; the engine checks it where it reads the
    /// plan, before any device sees an argument at that offset.
    #[error(
        "a view binds its root at byte {bound}, which is not inside its root of {root_elems} elements of {element_bytes} bytes"
    )]
    ViewOutsideRoot {
        /// The planned byte offset.
        bound: u64,
        /// Bytes of one native element of the root's storage.
        element_bytes: usize,
        /// Native elements the root holds.
        root_elems: usize,
    },
    /// A buffer the engine must allocate is larger than the device's single-buffer limit
    /// ([`poot_target::DeviceCaps::max_buffer_bytes`], this backend's own figure): refused before the
    /// driver sees the request.
    #[error(
        "a {bytes}-byte {role:?} buffer exceeds the {backend} device's {limit}-byte single-buffer limit"
    )]
    BufferExceedsDeviceLimit {
        /// The backend whose limit applies.
        backend: &'static str,
        /// What the buffer is for.
        role: poot_runtime_common::BufferRole,
        /// The requested size in bytes.
        bytes: u64,
        /// The device's `max_buffer_bytes`.
        limit: u64,
    },
    /// A graph const its executable's weight map binds no weight to: a name that is no mapped
    /// `WeightId::const_name` (even when a store key equals it).
    #[error("const {value} ({name}) is bound to no weight")]
    Unbound {
        /// The const value with no weight.
        value: ValueId,
        /// The name the weight map was asked for.
        name: String,
    },
    /// The device's region loader refused a region: a toolchain stage, the ABI or limit check, or the artifact
    /// validator, as the loader's own typed cause.
    #[error("kernel {key}: {source}")]
    Region {
        /// The region.
        key: String,
        /// The loader's typed cause.
        source: crate::device::RegionLoadError,
    },
    /// The program has no kernel-body compiler for its target, but a per-equation kernel was asked for.
    #[error("target {target:?} compiles no per-equation kernel bodies")]
    NoKernelBodies {
        /// The target.
        target: poot_target::TargetId,
    },
    /// A graph const carries no name, so no weight can be bound to it.
    #[error("const {value} has no name to bind by")]
    UnnamedConst {
        /// The unnamed const value.
        value: ValueId,
    },
    /// A slot input carries no structured slot key, so no step input can be bound to it.
    #[error("slot {value} has no structured slot key")]
    UnkeyedSlot {
        /// The slot value without a key.
        value: ValueId,
    },
    /// A hosted-rows slot is declared by a stage but by no hosted gather site of the program.
    #[error("hosted rows slot {key:?} belongs to no hosted gather site of the program")]
    HostedUndeclared {
        /// The undeclared slot's key.
        key: poot_graph_ir::SlotKey,
    },
    /// A stored weight's format cannot be loaded into the lane the plan chose for it.
    #[error("weight {name}: stored {stored} cannot load as planned {planned}")]
    WeightFormat {
        /// The weight's name.
        name: String,
        /// Description of the stored format.
        stored: String,
        /// The device lane the plan chose.
        planned: BufferStorage,
    },
    /// A weight's bytes could not be read from its checkpoint file: the file was truncated or replaced
    /// after it was mapped.
    #[error("weight {name}: {source}")]
    WeightRead {
        /// The weight's name.
        name: String,
        /// The failed read.
        source: poot_quant::ReadError,
    },
    /// A stored value of a weight failed its payload's content check as the upload read it (ADR-0103
    /// decision 4, amendment of 2026-10-27): the weight is not uploaded or bound.
    #[error("weight {name}: {source}")]
    WeightContent {
        /// The weight's name.
        name: String,
        /// The refused value.
        source: poot_quant::PackedWeightError,
    },
    /// Card 1007: a packed-F16 weight holds an infinity or NaN, which the generated bodies' in-register
    /// binary16 decode does not represent (its domain is the finite values).
    #[error(
        "weight {name}: element {index} is the non-finite F16 {bits:#06x}; a packed-F16 weight must be finite"
    )]
    NonFiniteF16Weight {
        /// The weight's name.
        name: String,
        /// Element index of the offending value.
        index: usize,
        /// The raw binary16 bits of the offending value.
        bits: u16,
    },
    /// POOT-1458: a BF16 weight whose reader the planner narrows to f16 (the weight declares
    /// [`poot_graph_ir::ValueBound::FiniteIn`]) holds a value f16 cannot hold: an infinity or NaN, or one that
    /// rounds past 65504. A weight's range is fixed, so it is refused at bind (the ADR-0116 constant rule), never
    /// scaled at run time.
    #[error(
        "weight {name}: element {index} is the BF16 {bits:#06x}, past the f16 range its contractions multiply in"
    )]
    WeightPastF16Range {
        /// The weight's name.
        name: String,
        /// Element index of the offending value.
        index: usize,
        /// The raw bfloat16 bits of the offending value.
        bits: u16,
    },
    /// Card 1008: a tracer declares the dtype its loader stores; a stored and declared dtype that differ are
    /// refused at load, never converted on upload.
    #[error("weight {name}: stored as {stored} but the graph declares {declared}")]
    WeightDtype {
        /// The weight's name.
        name: String,
        /// The dtype the store holds.
        stored: DType,
        /// The dtype the graph declares.
        declared: DType,
    },
    /// A weight table holds a word outside the range its graph declares
    /// ([`poot_graph_ir::Builder::constant_ranged`]): the graph's consumers rely on the declaration
    /// (a gathered word's cast to F32 was proven exact from it), so the weight is not uploaded.
    #[error("weight {name}: word {value} at index {index} is outside its declared range {range}")]
    WeightRange {
        /// The weight's name.
        name: String,
        /// Element index of the offending word.
        index: usize,
        /// The offending word.
        value: i32,
        /// The range the graph declares for the weight.
        range: poot_graph_ir::IndexRange,
    },
    /// A stored weight's shape differs from the shape the graph declares for it.
    #[error("weight {name}: stored shape {stored:?}, graph declares {declared:?}")]
    WeightShape {
        /// The weight's name.
        name: String,
        /// The shape the store holds.
        stored: Vec<usize>,
        /// The shape the graph declares.
        declared: Vec<usize>,
    },
    /// Card 546a's contract binds a packed store entry by (store key, `SourceRole`); naming for an
    /// arbitrary role mapping is Card 642's. A packed entry with no such binding yet is refused by name.
    #[error("const {value} ({name}): packed weight has no bound role")]
    UnboundPackedRole {
        /// The const value.
        value: ValueId,
        /// The const's name.
        name: String,
    },
    /// The executable's weight map does not stand against its store, or a rank's share of a weight could
    /// not be cut from it.
    #[error("weight map: {0}")]
    WeightMap(#[from] poot_weights::WeightMapError),
    /// A kernel could not be compiled for the target.
    #[error("kernel {key}: {source}")]
    Codegen {
        /// The plan key of the kernel.
        key: String,
        /// The compile failure.
        source: poot_codegen::CodegenError,
    },
    /// A compiled artifact was presented for a body it was not compiled from.
    #[error("kernel {key}: {source}")]
    KernelArtifact {
        /// The plan key of the kernel.
        key: String,
        /// The mismatch.
        source: poot_codegen::ArtifactMismatch,
    },
    /// An executable, entry or stage handle names nothing this engine holds (unloaded, removed, or from another engine).
    #[error("unknown executable, entry, or stage handle")]
    UnknownHandle,
    /// Two stages declare the same slot key with a different aval or storage; they would share one
    /// host-written buffer.
    #[error("slot {key} is declared with different avals or storages by two stages")]
    SlotConflict {
        /// The slot key declared twice.
        key: SlotKey,
    },
    /// A link names a boundary its producing stage never exported.
    #[error("boundary {id:?} is read by stage {stage:?} but exported by no earlier stage")]
    BoundaryUnresolved {
        /// The boundary that has no producer.
        id: BoundaryId,
        /// The stage that reads it.
        stage: StageId,
    },
    /// An exported value is a view of carried state read before the stage's commit: a later stage
    /// would see the committed value, not the one the uncut graph reads.
    #[error("boundary {id:?} is a view of carried-state input {state}, which the stage commits")]
    BoundaryAliasesState {
        /// The exported boundary.
        id: BoundaryId,
        /// The carried-state input it views.
        state: ValueId,
    },
    /// An export names a value no equation of its stage produced.
    #[error("boundary {id:?} names a value its stage never materializes")]
    ExportUnmaterialized {
        /// The boundary whose value is never produced.
        id: BoundaryId,
    },
    /// A pooled slot or map no sync point of the program declares, or one no stage reads: the
    /// engine could not say which stored table it pages or in which lane.
    #[error("pool slot {key} is declared by no sync point of the program, or read by no stage")]
    PoolUndeclared {
        /// The pooled slot or map key.
        key: SlotKey,
    },
    /// A sync point reads a value the engine cannot hand a host as I32 expert ids.
    #[error("sync point {point:?} reads boundary {id:?}, which is not a plain I32 value")]
    SyncReadLane {
        /// The sync point that reads the value.
        point: SyncId,
        /// The boundary it reads.
        id: BoundaryId,
    },
    /// A pooled table whose experts do not fall on whole device words of its lane cannot be refilled
    /// one row at a time.
    #[error("pooled table {name}: {experts} experts do not fill whole device words of {planned:?}")]
    PoolRowAlignment {
        /// The pooled table's name.
        name: String,
        /// Number of experts the table's elements must divide into evenly.
        experts: usize,
        /// The device lane the plan chose.
        planned: BufferStorage,
    },
}

/// Why a step's inputs or a state reset did not match what the entry declares. Raised before anything dispatches or any state is zeroed.
#[derive(Debug, thiserror::Error)]
pub enum BindError {
    /// The entry declares a slot the step did not bind.
    #[error("no input for slot {key}")]
    Missing {
        /// The unbound slot.
        key: SlotKey,
    },
    /// The step bound an input that is no slot of the entry.
    #[error("input {key} names no slot of this entry")]
    Unknown {
        /// The unknown input key.
        key: SlotKey,
    },
    /// The step bound the same slot more than once.
    #[error("slot {key} bound twice")]
    Duplicate {
        /// The slot bound twice.
        key: SlotKey,
    },
    /// A bound input's declared shape differs from the slot's aval.
    #[error("slot {key}: expected shape {expected:?}, got {got:?}")]
    Shape {
        /// The slot.
        key: SlotKey,
        /// The shape the slot declares.
        expected: Vec<usize>,
        /// The shape the caller declared.
        got: Vec<usize>,
    },
    /// A bound input's element count differs from the slot's.
    #[error("slot {key}: expected element count {expected}, got {got}")]
    ElementCount {
        /// The slot.
        key: SlotKey,
        /// The element count the slot declares.
        expected: usize,
        /// The element count of the bound view.
        got: usize,
    },
    /// A bound input's dtype lane differs from the slot's.
    #[error("slot {key}: expected {expected:?}, got {got:?}")]
    Lane {
        /// The slot.
        key: SlotKey,
        /// The dtype the slot declares.
        expected: DType,
        /// The dtype of the bound view.
        got: DType,
    },
    /// A slot's planned device storage is packed or non-native, so it cannot take the caller's
    /// host bytes verbatim.
    #[error("slot {key}: planned storage {storage} does not hold host {dtype:?} bytes verbatim")]
    Storage {
        /// The slot.
        key: SlotKey,
        /// The dtype the slot and bound view share.
        dtype: DType,
        /// The device storage the plan chose for the slot.
        storage: BufferStorage,
    },
    /// A step input holds a word outside the range its slot declares (POOT-726: `Token` in
    /// `[0, vocab)`, `Pos` in `[0, capacity)`). The graph's consumers rely on the declaration (an
    /// `I32 -> F32` cast of the slot was proven exact from it), so nothing dispatches.
    #[error("slot {key}: word {value} at index {index} is outside its declared range {range}")]
    Range {
        /// The slot.
        key: SlotKey,
        /// Element index of the offending word.
        index: usize,
        /// The offending word.
        value: i32,
        /// The range the slot declares.
        range: poot_graph_ir::IndexRange,
    },
    /// A write-map slot was bound from a raw view. Its words are slot indices the kernel stores through,
    /// so only a checked [`poot_graph_ir::ForwardSlotMap`] binds it.
    #[error("slot {key}: a write map binds only as a checked ForwardSlotMap")]
    UncheckedWriteMap {
        /// The write-map slot.
        key: SlotKey,
    },
    /// A checked write map was bound to a slot that is not a write-map slot.
    #[error("slot {key}: a ForwardSlotMap binds only a write-map slot")]
    NotAWriteMap {
        /// The slot the map was bound to.
        key: SlotKey,
    },
    /// `reset_state(Row(row))` named a row outside the carried state's leading axis, or the state
    /// is not a whole number of equal rows.
    #[error("state {name}: cannot reset row {row} of its {rows} leading rows")]
    StateRow {
        /// The carried state's name.
        name: String,
        /// The row the reset named.
        row: usize,
        /// Rows on the state's leading axis.
        rows: usize,
    },
    /// A step's late inputs returned a different number of values than keys.
    #[error("late inputs named {keys} slots and built {values} values")]
    LateValues {
        /// Keys the late inputs named.
        keys: usize,
        /// Values they built.
        values: usize,
    },
    /// `write_state_range` named a carried state the executable does not hold.
    #[error("no carried state is named {name}")]
    UnknownState {
        /// The name the write gave.
        name: String,
    },
    /// `write_state_range` was given values of another dtype than the state's, or a range that does not fit
    /// inside one row of it.
    #[error(
        "state {name}: a row holds {row_len} {expected:?} elements, got {got_len} {got:?} from element {from}"
    )]
    StateRowValues {
        /// The carried state's name.
        name: String,
        /// The state's dtype.
        expected: poot_tensor::DType,
        /// Elements in one row of the state.
        row_len: usize,
        /// The first element the write named.
        from: usize,
        /// The dtype the write carried.
        got: poot_tensor::DType,
        /// Elements the write carried.
        got_len: usize,
    },
    /// `write_state_range` carried a word outside the range the state declares: a block table names only
    /// blocks of its pool, and the attention kernel reads the pool by it unchecked.
    #[error(
        "state {name}: word {word} at element {at} of the write is outside the declared range {range}"
    )]
    StateWordOutOfRange {
        /// The carried state's name.
        name: String,
        /// The index of the word in the write.
        at: usize,
        /// The word.
        word: i32,
        /// The range the state declares.
        range: poot_graph_ir::IndexRange,
    },
    /// A hosted gather's id is not a row of its table: the step names a row the checkpoint does not hold.
    #[error("hosted table {name}: id {id} is not one of its {rows} rows")]
    HostedRowOutOfRange {
        /// The table's carrier name.
        name: String,
        /// The offending id.
        id: i32,
        /// Rows in the table.
        rows: usize,
    },
    /// A sync wrote pool rows outside the table's pool (`first_row + len > pool_rows`).
    #[error("pooled table {table}: rows {first_row}..{end} are outside its {pool_rows} pool rows")]
    RowRange {
        /// The pooled table's name.
        table: String,
        /// First row the sync wrote.
        first_row: usize,
        /// One past the last row the sync wrote.
        end: usize,
        /// Rows in the table's pool.
        pool_rows: usize,
    },
    /// A sync named an expert the table does not hold, or a table the site does not have.
    #[error("pooled table {table}: expert {expert} is not one of its {experts}")]
    ExpertRange {
        /// The pooled table's name.
        table: String,
        /// The expert index the sync named.
        expert: usize,
        /// Experts the table holds.
        experts: usize,
    },
    /// A sync's map is not `[E]`.
    #[error("pool map {key}: {got} entries for {experts} experts")]
    MapLength {
        /// The pool map slot.
        key: SlotKey,
        /// Entries the sync supplied.
        got: usize,
        /// Entries the map must have, one per expert.
        experts: usize,
    },
    /// A carried state this executable already holds is declared differently by the entry: its aval, its
    /// role or its storage.
    #[error("state {name}: existing {expected}, entry declares {got}")]
    StateSchema {
        /// The state's name.
        name: String,
        /// What the existing state was declared as.
        expected: Box<StateSchema>,
        /// What the entry declares.
        got: Box<StateSchema>,
    },
}

/// A backend device failure, tagged with the backend that raised it.
#[derive(Debug, thiserror::Error)]
#[error("{backend} device: {source}")]
pub struct DeviceError {
    /// The backend's name.
    pub backend: &'static str,
    /// The backend's own error.
    pub source: Box<dyn std::error::Error + Send + Sync>,
}
