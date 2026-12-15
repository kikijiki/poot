//! Types shared by the planner: [`Plan`], [`PlanError`], [`Dispatch`]. `Backend`
//! moved to `poot-target` (card 522 review): callers import it from there directly.
//! Re-exported at the crate root.

use crate::device_validation::DeviceWitnessRejection;
use poot_graph_ir::{TensorType, ValidationId, ValueId, ValueTable};
use poot_target::TargetId;
use poot_tensor::DType;

use crate::{KernelChoice, Refusal, StorageGap};
use poot_kernel_ir::Body;
use std::collections::HashMap;
use std::sync::Arc;

/// Why the planner produced no [`Plan`] for an equation or a graph.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// The planner built dispatches whose bindings are not a valid [`DispatchPlan`].
    #[error("invalid dispatch plan")]
    InvalidDispatchPlan(#[from] DispatchPlanError),
    /// The planner cannot lower one equation for the target (ADR-0104 decision 2). Boxed so a `Result`
    /// carrying a `PlanError` stays small.
    #[error(transparent)]
    Refused(Box<Refusal>),
    /// A carried state no equation reads or computes cannot be stored in the home a planned residency gives it:
    /// there is no equation for a [`Refusal`] to name. A state some equation touches is refused with
    /// [`crate::Capability::StateStorage`].
    #[error(
        "state {state}, which no equation touches, cannot be stored in the form of its home on device {device:?}"
    )]
    UntouchedStateStorage {
        /// The state's name.
        state: String,
        /// The device whose home it is.
        device: crate::multi_device::DeviceId,
    },
    /// The graph holds a value no device buffer of the target can hold. The check is graph-wide, so it
    /// names a value, not an equation: [`crate::compile`] is the only admission point, and no executor
    /// refuses a value's storage again.
    #[error("{value} ({dtype}) has no device storage on {target:?}: {gap}")]
    UnrepresentableValue {
        /// The value that cannot be represented.
        value: ValueId,
        /// Its dtype.
        dtype: DType,
        /// The target the graph was compiled for.
        target: TargetId,
        /// Why no device buffer holds the value.
        gap: StorageGap,
    },
    /// Two equations planned the same kernel key with different bodies. The key names the kernel, and a plan
    /// holds one body per key ([`SharedBodies`]), so one of the two equations would run the other's kernel: a
    /// planner bug, refused instead of planned.
    #[error(
        "the equations defining {first} and {second} plan kernel key {key} with different bodies"
    )]
    KernelKeyCollision {
        /// The key both dispatches carry.
        key: String,
        /// The value defined by the equation that planned the key first.
        first: ValueId,
        /// The value defined by the equation whose body differs.
        second: ValueId,
    },
    /// The target is an NPU and the compile was given no lowering for it: the NPU crate's
    /// [`NpuLowering`](crate::NpuLowering) is an explicit argument of [`CompileOptions`](crate::CompileOptions).
    #[error("{target:?} is an NPU target and the compile was given no NPU lowering")]
    NpuLoweringMissing {
        /// The NPU the program was to be compiled for.
        target: poot_target::TargetId,
    },
    /// The program is a model step of a width the NPU was not configured to prepare. Each NPU step width prepares
    /// its own static artifacts, so the compile refuses any other before it plans anything.
    #[error("a step of width {width} is not one of the widths the NPU prepares: {configured:?}")]
    StepWidth {
        /// The step's width: its position slot's element count.
        width: usize,
        /// The widths the device is configured for.
        configured: poot_target::StepWidths,
    },
    /// A carried state's next value does not have the state's own shape and dtype, so it cannot be
    /// committed over it.
    #[error("state {state_input} <- {state_output} has mismatched types: {input} <- {output}")]
    StateShape {
        /// The state's graph input.
        state_input: ValueId,
        /// The value holding the state's next contents.
        state_output: ValueId,
        /// The state input's type.
        input: Box<TensorType>,
        /// The next value's type.
        output: Box<TensorType>,
    },
    /// A KV cache state's stored head stride camps on a device whose DRAM channel data says so, and no typed
    /// exemption applies: the planner's stored extent (`legalize`) could have fixed it with one more position
    /// (POOT-1229).
    #[error(
        "KV cache state {state} stores a {stride_bytes}-byte head stride that camps on the device's DRAM channels, \
         and no exemption applies"
    )]
    KvHeadStrideCamps {
        /// The cache's state input.
        state: ValueId,
        /// The stored bytes between two heads of one position.
        stride_bytes: usize,
    },
    /// A device executor admits only witness heads whose computation is exact on the device.
    #[error("validation {id:?} {value} is not a canonical device witness: {reason}")]
    ValidationWitnessNotCanonical {
        /// The validation's id.
        id: ValidationId,
        /// The graph value the validation reads.
        value: ValueId,
        /// Why the value is not a canonical device witness.
        reason: DeviceWitnessRejection,
    },
    /// A `ScatterUpdate` writes only the rows its slot map names, into the buffer of its base: the kernel
    /// never copies the rest. Its output must therefore be donated to the base's own state buffer, which
    /// needs the base to be a carried state whose old value nothing else reads. The graph is refused
    /// instead of leaving its unnamed rows uninitialized.
    #[error(
        "{value} is a ScatterUpdate whose output is not donated to its base's state buffer: the kernel writes only the rows its slot map names, so its base must be a carried state whose old value nothing else reads"
    )]
    ScatterNotInPlace {
        /// The scatter's output value.
        value: ValueId,
    },
}

/// One kernel launch of a [`Plan::Dispatches`] plan.
///
/// The kernel's params are `[reads.., meta?, side writes.., write]`: one per [`Binding::reads`] entry in order,
/// then the launch's metadata buffer when [`Launch::meta`] is non-empty, then the equation's side outputs a
/// multi-output region writes ([`Binding::side_writes`]), then the last written buffer. `binding` and
/// `choice` are private and the rest is `pub(crate)`: a dispatch is built only by the planner, and a
/// [`DispatchPlan`] validates its bindings against the kernel body and launch before any other crate sees
/// it. Outside this crate the fields read through accessors. Nothing resizes a launch after it is built: its
/// request declared the launch, and `finalize` refuses a dispatch whose body or key is not the choice's.
#[derive(Clone, Debug)]
pub struct Dispatch {
    /// Shared between the dispatches of one graph that run the same kernel ([`SharedBodies`]): a generated body
    /// is megabytes of statements, and a model repeats each kernel in every layer.
    pub(crate) body: Arc<Body>,
    pub(crate) key: String,
    /// A human-readable name for the kernel (family, form and, for a contraction, its shape):
    /// display only, carried into the per-dispatch timing so device time can be read per shape.
    pub(crate) label: String,
    pub(crate) launch: Launch,
    binding: Binding,
    choice: KernelChoice,
    /// The planner's watchdog cost of this dispatch ([`Dispatch::work`]); `None` until the equation's plan
    /// assigns it ([`DispatchPlan::apportion_work`]).
    work: Option<u64>,
}

impl Dispatch {
    pub(crate) fn new(
        body: Body,
        key: String,
        label: String,
        launch: Launch,
        binding: Binding,
        choice: KernelChoice,
    ) -> Self {
        Self {
            body: Arc::new(body),
            key,
            label,
            launch,
            binding,
            choice,
            work: None,
        }
    }

    /// The planner-computed watchdog cost of this dispatch, in the unit `FlushPolicy` bounds: the equation's
    /// output element count apportioned over its dispatches by the threads each launches
    /// ([`DispatchPlan::apportion_work`]). The contracted dimension is not in it, so a long-`K` contraction
    /// weighs the same as a short one of equal output.
    ///
    /// # Panics
    ///
    /// If the dispatch never went through an equation's plan: a zero cost would silently disable the
    /// executor's watchdog split, so a dispatch with no assigned cost is refused loudly instead.
    pub fn work(&self) -> u64 {
        self.work
            .expect("a dispatch's work is assigned when its equation is planned")
    }

    /// The kernel body.
    pub fn body(&self) -> &Body {
        &self.body
    }

    /// The kernel's cache key.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The kernel's display label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The launch geometry and metadata.
    pub fn launch(&self) -> &Launch {
        &self.launch
    }

    /// The threads the launch's grid holds.
    fn threads(&self) -> u128 {
        self.launch
            .grid
            .iter()
            .map(|&extent| u128::from(extent))
            .product()
    }

    /// [`Program::shrink_first_launch_by_one_workgroup`]: the grid, `by` threads smaller on x.
    #[cfg(feature = "test-support")]
    pub(crate) fn shrink_grid_x(&mut self, by: u32) {
        self.launch.grid[0] -= by;
    }

    /// This dispatch under another binding: a planner stage that reads or writes a scratch, and
    /// [`Program::rebind_dispatches`].
    pub(crate) fn with_binding(self, binding: Binding) -> Self {
        Self { binding, ..self }
    }

    /// Rebind this dispatch's 1-word runtime chunk metadata (`DeltaChunkSpec::chunk_meta`) while
    /// sharing its `Arc<Body>` and cache key (the body reads `meta[0]` dynamically and is identical
    /// across chunk indices).
    pub(crate) fn with_delta_chunk_meta(mut self, chunk: u32) -> Self {
        debug_assert_eq!(self.launch.meta.len(), 1);
        self.launch.meta[0] = chunk;
        if let KernelChoice::Generated(poot_kernelgen::KernelRequest::DeltaChunk(spec)) =
            &mut self.choice
        {
            debug_assert!(spec.chunk_meta.is_some());
            spec.chunk_meta = Some(chunk);
        }
        self
    }

    /// Which buffers this dispatch reads and writes.
    pub fn binding(&self) -> &Binding {
        &self.binding
    }

    /// The kernel the planner chose for this dispatch.
    pub fn choice(&self) -> &KernelChoice {
        &self.choice
    }
}

/// A plan-local scratch buffer: an intermediate that lives for one equation. The id indexes the scratch
/// buffers its [`DispatchPlan`] declares.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ScratchId(u32);

impl ScratchId {
    /// The scratch with the given index among the plan's declarations.
    pub fn new(index: u32) -> Self {
        Self(index)
    }

    /// The scratch's index among the plan's declarations.
    pub fn index(self) -> u32 {
        self.0
    }
}

/// What a [`DispatchPlan`] declares of one scratch buffer: the storage its elements have and how many
/// device elements it holds. Contents are undefined when the equation starts (arena slots are not zeroed
/// between occupants), so the plan writes a scratch before any read of it ([`DispatchPlan::new`]).
///
/// A scratch buffer is never an export and lives for exactly its equation: the buffer plan colors it with
/// birth and death at that equation's index (POOT-ADR-0115, `BufferKey::Scratch`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScratchDecl {
    storage: poot_target::BufferStorage,
    elems: usize,
}

impl ScratchDecl {
    /// A scratch of `elems` native device elements of `storage`.
    pub fn new(storage: poot_target::BufferStorage, elems: usize) -> Self {
        Self { storage, elems }
    }

    /// The storage lane the scratch lives in.
    pub fn storage(&self) -> poot_target::BufferStorage {
        self.storage
    }

    /// The native device-element count (the unit `Device::allocate` takes), not a logical `numel`.
    pub fn elems(&self) -> usize {
        self.elems
    }

    /// The buffer's size in bytes.
    pub fn bytes(&self) -> u64 {
        self.elems as u64 * self.storage.element().byte_width() as u64
    }
}

/// Where one data param of a dispatch reads from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    /// The equation's value operand `i` (its position among [`value_ids`](crate::value_ids)).
    Operand(usize),
    /// A scratch buffer an earlier dispatch of the same plan wrote.
    Scratch(ScratchId),
}

/// Where a dispatch writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sink {
    /// The equation's output buffer.
    Out,
    /// A scratch buffer of the same plan.
    Scratch(ScratchId),
}

/// The explicit buffer binding of one [`Dispatch`]: its data reads in param order, its side writes and output
/// write, and any trailing AIE tile-local mutable scratch parameters (which have no host buffer).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Binding {
    reads: Vec<Source>,
    side_writes: usize,
    write: Sink,
    tile_scratch: usize,
}

impl Binding {
    /// A binding that reads `reads` in param order and writes `write`.
    pub fn new(reads: Vec<Source>, write: Sink) -> Self {
        Self {
            reads,
            side_writes: 0,
            write,
            tile_scratch: 0,
        }
    }

    /// The binding of a dispatch over an equation of `arity` value operands: every operand in order,
    /// writing the equation's output.
    pub fn eqn(arity: usize) -> Self {
        Self::new((0..arity).map(Source::Operand).collect(), Sink::Out)
    }

    /// [`Binding::eqn`] for a multi-output region (POOT-1456): every operand in order, then each of its
    /// `side_writes` side outputs, then the equation's output.
    pub(crate) fn eqn_with_side_writes(arity: usize, side_writes: usize) -> Self {
        Self {
            side_writes,
            ..Self::eqn(arity)
        }
    }

    /// Attach `tile_scratch` trailing tile-local mutable scratch parameters (AIE `aie.buffer`s with no host
    /// binding) after the output parameter.
    pub(crate) fn with_tile_scratch(mut self, tile_scratch: usize) -> Self {
        self.tile_scratch = tile_scratch;
        self
    }

    /// The data reads, in param order.
    pub fn reads(&self) -> &[Source] {
        &self.reads
    }

    /// How many side outputs of the equation the dispatch writes: params after the reads and the metadata
    /// buffer, side output `k` at the `k`-th, each the buffer of the equation's [`poot_graph_ir::OpKind::SideOutput`]
    /// `{ index: k }`. Zero for every equation but a multi-output region.
    pub fn side_writes(&self) -> usize {
        self.side_writes
    }

    /// The last write.
    pub fn write(&self) -> Sink {
        self.write
    }

    /// How many trailing tile-local mutable scratch parameters follow the output parameter (AIE cores only;
    /// zero on every GPU dispatch).
    pub(crate) fn tile_scratch(&self) -> usize {
        self.tile_scratch
    }
}

/// Why a set of dispatches is not a [`DispatchPlan`]. Each variant names the dispatch by its index.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DispatchPlanError {
    /// The plan has no dispatch.
    #[error("a dispatch plan needs at least one dispatch")]
    Empty,
    /// A dispatch's key is not the digest of its choice: its launch was reshaped after the request declared it.
    #[error("dispatch {dispatch} has key {key}, but its choice names {expected}")]
    KeyNotChoice {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The key the dispatch carries.
        key: String,
        /// The key its choice digests to.
        expected: String,
    },
    /// An elementwise dispatch's body is not at the workgroup width its choice declared.
    #[error(
        "dispatch {dispatch} runs at workgroup width {actual}, but its choice declared {declared}"
    )]
    WorkgroupNotDeclared {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The workgroup X extent the choice declared before the body was generated.
        declared: u32,
        /// The workgroup X extent the body carries.
        actual: u32,
    },
    /// A dispatch binds a different number of params than its kernel has.
    #[error(
        "dispatch {dispatch} binds {bound} params (reads, metadata, write) but its kernel has {params}"
    )]
    ParamCount {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// Params the binding supplies (reads, metadata, write).
        bound: usize,
        /// Params the kernel declares.
        params: usize,
    },
    /// A scratch is declared in a raw-byte lane, which the executors cannot allocate as an intermediate.
    #[error(
        "scratch {scratch:?} is declared in a raw-byte lane, which the executors cannot allocate as an intermediate"
    )]
    ScratchRawBytes {
        /// The scratch.
        scratch: ScratchId,
    },
    /// A scratch declares no elements.
    #[error("scratch {scratch:?} declares no elements")]
    ScratchEmpty {
        /// The scratch.
        scratch: ScratchId,
    },
    /// A dispatch binds a scratch the plan does not declare.
    #[error("dispatch {dispatch} binds scratch {scratch:?}, but the plan declares {declared}")]
    ScratchOutOfRange {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The scratch it binds.
        scratch: ScratchId,
        /// Number of scratch buffers the plan declares.
        declared: usize,
    },
    /// A dispatch reads a scratch no earlier dispatch wrote.
    #[error("dispatch {dispatch} reads scratch {scratch:?} that no earlier dispatch wrote")]
    ScratchReadBeforeWrite {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The scratch it reads.
        scratch: ScratchId,
    },
    /// A dispatch reads and writes the same scratch.
    #[error("dispatch {dispatch} both reads and writes scratch {scratch:?}")]
    ScratchReadAndWritten {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The scratch it reads and writes.
        scratch: ScratchId,
    },
    /// A dispatch writes side outputs but not the equation's output: the region's kernel writes them together.
    #[error("dispatch {dispatch} writes side outputs but not the equation's output")]
    SideWritesWithoutOutput {
        /// Index of the dispatch within the plan.
        dispatch: usize,
    },
    /// A param's mutability disagrees with whether its binding writes it.
    #[error(
        "dispatch {dispatch} param {param} is {}, but its binding {}",
        if *kernel_mutable { "mutable" } else { "read-only" },
        if *kernel_mutable { "reads it" } else { "writes it" }
    )]
    MutabilityMismatch {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// Index of the param among the dispatch's params.
        param: usize,
        /// Whether the kernel declares the param mutable.
        kernel_mutable: bool,
    },
    /// A dispatch reads an operand after an earlier dispatch wrote the output.
    #[error(
        "dispatch {dispatch} reads operand {operand} after an earlier dispatch wrote the output; a plan with scratch reads every operand before its first output write"
    )]
    OperandReadAfterOutWrite {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// Index of the operand.
        operand: usize,
    },
    /// A dispatch reads an operand the equation does not have.
    #[error("dispatch {dispatch} reads operand {operand} but the equation has {operands}")]
    OperandOutOfRange {
        /// Index of the dispatch within the plan.
        dispatch: usize,
        /// The operand index it reads.
        operand: usize,
        /// Number of value operands the equation has.
        operands: usize,
    },
}

/// The ordered dispatches of one equation, validated against their bindings.
///
/// **Dispatches run in order.** Dispatch `i + 1` observes every write of dispatch `i` (POOT-ADR-0115).
/// The split plans the planner emits today (GEMM tile ranges, scatter and GEMV watchdog splits, the scan
/// row split) write disjoint output ranges and do not depend on the order; a plan with scratch does.
///
/// Fields are private: [`DispatchPlan::new`] is the only constructor, so a plan an executor receives has
/// in-range scratch ids, no read of an unwritten scratch, kernel param mutability matching the bindings,
/// and (with scratch) every operand read before the first output write.
#[derive(Clone, Debug)]
pub struct DispatchPlan {
    dispatches: Vec<Dispatch>,
    scratch: Vec<ScratchDecl>,
}

/// The bodies of one graph's plan, one per kernel key: a dispatch planned later for a key already seen drops its own
/// copy of the body for the first one. Planning generates a body per equation (every layer's projections again), and
/// the key names the kernel a body is, so the plan holds each distinct kernel once instead of once per equation.
#[derive(Default)]
pub(crate) struct SharedBodies(HashMap<String, (Arc<Body>, ValueId)>);

impl SharedBodies {
    /// Point `dispatch`, planned by the equation defining `eqn`, at the body this graph already holds for its key,
    /// or record its own.
    ///
    /// # Errors
    ///
    /// [`PlanError::KernelKeyCollision`] when the held body differs from `dispatch`'s.
    pub(crate) fn share(&mut self, dispatch: &mut Dispatch, eqn: ValueId) -> Result<(), PlanError> {
        match self.0.get(&dispatch.key) {
            Some((shared, first)) => {
                if !Arc::ptr_eq(shared, &dispatch.body) && **shared != *dispatch.body {
                    return Err(PlanError::KernelKeyCollision {
                        key: dispatch.key.clone(),
                        first: *first,
                        second: eqn,
                    });
                }
                dispatch.body = Arc::clone(shared);
            }
            None => {
                self.0
                    .insert(dispatch.key.clone(), (Arc::clone(&dispatch.body), eqn));
            }
        }
        Ok(())
    }
}

impl DispatchPlan {
    /// Validate `dispatches`, which bind among the declared `scratch` buffers.
    pub fn new(
        dispatches: Vec<Dispatch>,
        scratch: Vec<ScratchDecl>,
    ) -> Result<Self, DispatchPlanError> {
        if dispatches.is_empty() {
            return Err(DispatchPlanError::Empty);
        }
        for (index, decl) in scratch.iter().enumerate() {
            let id = ScratchId::new(index as u32);
            if decl.elems == 0 {
                return Err(DispatchPlanError::ScratchEmpty { scratch: id });
            }
            if decl.storage.element() == poot_target::ElementKind::RawBytes {
                return Err(DispatchPlanError::ScratchRawBytes { scratch: id });
            }
        }
        let mut written = vec![false; scratch.len()];
        let mut out_written = false;
        for (index, dispatch) in dispatches.iter().enumerate() {
            let Binding {
                reads,
                side_writes,
                write,
                tile_scratch,
            } = &dispatch.binding;
            let meta = usize::from(!dispatch.launch.meta.is_empty());
            let bound = reads.len() + meta + side_writes + 1 + tile_scratch;
            let params: Vec<_> = dispatch.body.params().collect();
            if params.len() != bound {
                return Err(DispatchPlanError::ParamCount {
                    dispatch: index,
                    bound,
                    params: params.len(),
                });
            }
            let mutable = |param: usize| {
                matches!(
                    dispatch.body.local_ty(params[param]),
                    poot_kernel_ir::Ty::Ref { mutable: true, .. }
                )
            };
            let scratch_slot = |id: ScratchId| {
                if id.index() as usize >= scratch.len() {
                    Err(DispatchPlanError::ScratchOutOfRange {
                        dispatch: index,
                        scratch: id,
                        declared: scratch.len(),
                    })
                } else {
                    Ok(id.index() as usize)
                }
            };
            for (param, source) in reads.iter().enumerate() {
                if mutable(param) {
                    return Err(DispatchPlanError::MutabilityMismatch {
                        dispatch: index,
                        param,
                        kernel_mutable: true,
                    });
                }
                match *source {
                    Source::Operand(operand) => {
                        if !scratch.is_empty() && out_written {
                            return Err(DispatchPlanError::OperandReadAfterOutWrite {
                                dispatch: index,
                                operand,
                            });
                        }
                    }
                    Source::Scratch(id) => {
                        if !written[scratch_slot(id)?] {
                            return Err(DispatchPlanError::ScratchReadBeforeWrite {
                                dispatch: index,
                                scratch: id,
                            });
                        }
                    }
                }
            }
            if meta == 1 && mutable(reads.len()) {
                return Err(DispatchPlanError::MutabilityMismatch {
                    dispatch: index,
                    param: reads.len(),
                    kernel_mutable: true,
                });
            }
            for param in reads.len() + meta..bound {
                if !mutable(param) {
                    return Err(DispatchPlanError::MutabilityMismatch {
                        dispatch: index,
                        param,
                        kernel_mutable: false,
                    });
                }
            }
            // A side output is written with the output, by the dispatch that computes them both.
            if *side_writes > 0 && *write != Sink::Out {
                return Err(DispatchPlanError::SideWritesWithoutOutput { dispatch: index });
            }
            match *write {
                Sink::Out => out_written = true,
                Sink::Scratch(id) => {
                    let slot = scratch_slot(id)?;
                    if reads.contains(&Source::Scratch(id)) {
                        return Err(DispatchPlanError::ScratchReadAndWritten {
                            dispatch: index,
                            scratch: id,
                        });
                    }
                    written[slot] = true;
                }
            }
        }
        Ok(Self {
            dispatches,
            scratch,
        })
    }

    /// The scratch buffers the plan declares, indexed by [`ScratchId`].
    pub fn scratch(&self) -> &[ScratchDecl] {
        &self.scratch
    }

    /// The one dispatch of a plan that launches exactly one kernel.
    pub fn single(&self) -> Option<&Dispatch> {
        match self.dispatches.as_slice() {
            [dispatch] => Some(dispatch),
            _ => None,
        }
    }

    /// Set every dispatch's [`Dispatch::work`] from `total`, the equation's output element count, in proportion
    /// to the threads each dispatch launches, so a chunked plan's last, smaller chunk weighs less than a full
    /// one. A plan whose dispatches launch no threads splits `total` evenly.
    pub(crate) fn apportion_work(&mut self, total: u64) {
        let launched: u128 = self.dispatches.iter().map(Dispatch::threads).sum();
        let count = self.dispatches.len() as u128;
        for dispatch in &mut self.dispatches {
            let share = (u128::from(total) * dispatch.threads())
                .checked_div(launched)
                .unwrap_or(u128::from(total) / count);
            dispatch.work = Some(u64::try_from(share).expect("a share of a u64 total fits a u64"));
        }
    }

    /// The threads every dispatch of the plan launches, summed (saturating at `u64::MAX`).
    pub(crate) fn launched_threads(&self) -> u64 {
        let launched: u128 = self.dispatches.iter().map(Dispatch::threads).sum();
        u64::try_from(launched).unwrap_or(u64::MAX)
    }

    /// Share every dispatch's body through `bodies`; `eqn` is the value the planning equation defines.
    pub(crate) fn share_bodies(
        &mut self,
        bodies: &mut SharedBodies,
        eqn: ValueId,
    ) -> Result<(), PlanError> {
        self.dispatches
            .iter_mut()
            .try_for_each(|dispatch| bodies.share(dispatch, eqn))
    }
}

/// The shape of one launch: the total thread count and the optional metadata buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    /// The total thread count (`[x, y, z]`); the executor divides it by `body.workgroup_size` to get the
    /// dispatch's workgroup counts. The planner sets it once, alongside the kernel choice that shapes it
    /// (card 525); no executor recomputes it.
    pub grid: [u32; 3],
    /// One read-only `u32` metadata buffer bound between the eqn's data inputs and the output (param
    /// order `[data inputs.., meta, out]`); empty binds none. An imported shape-generic kernel gets its
    /// dims this way instead of baked consts (card 044: batched decode GEMV takes `dims = [B]`).
    pub meta: Vec<u32>,
}

/// Read-only: a validated plan's dispatches are indexed, iterated and counted as a slice.
impl std::ops::Deref for DispatchPlan {
    type Target = [Dispatch];

    fn deref(&self) -> &[Dispatch] {
        &self.dispatches
    }
}

/// How to execute one eqn (independent of host vs device buffers, and of the backend).
#[derive(Debug)]
pub enum Plan {
    /// Dispatch these kernels in order, each over the buffers its own [`Binding`] names. Never empty. A
    /// plan holds several dispatches when one launch cannot cover the output: a tiled GEMM split into
    /// disjoint sub-2^15 tile ranges (the RADV 2^15-workgroup miscompile), a scatter / decode GEMV split
    /// to stay under the device watchdog, or a scan split by rows. Those write disjoint output ranges; the
    /// order of dispatches is nonetheless part of the contract (see [`DispatchPlan`]).
    Dispatches(DispatchPlan),
    /// The output aliases the given input value's buffer (reshape).
    Alias(ValueId),
    /// The output is a view of `src`'s buffer (spec 132, POOT-1566): no dispatch, like [`Plan::Alias`], but with
    /// its own (possibly non-row-major) `strides` and a position in the root. Emitted only where every consumer
    /// reads it: a consumer of layouts, or a flat reader of a dense view whose root the executor binds at the view's
    /// own start (`operand_demand`); see `compute_views`. A Reshape of a dense value lowers to `Plan::Alias`; this
    /// variant is for Transpose/Slice/Broadcast and a Reshape of a view.
    ///
    /// The view's position in its root's buffer is split once ([`ViewBinding`](crate::ViewBinding)): the executor
    /// binds the root `bound` bytes in, and every consumer bakes the residual `offset`.
    View {
        /// The value whose buffer the view reads.
        src: ValueId,
        /// Byte offset at which the executor binds the root buffer for every reader of this view: a multiple of
        /// the target's binding alignment, from the root's first byte.
        bound: u64,
        /// Element strides of the view, per output axis.
        strides: Vec<usize>,
        /// Element offset of the view's first element past `bound` (what the root's binding leaves of the view's
        /// own offset; zero for a view that starts on the alignment).
        offset: usize,
    },
    /// The equation lowers to a node of the target's graph artifact (an Intel NPU's vendor-compiled graph) and
    /// launches nothing of its own: the program's one region ([`ArtifactGranularity::Graph`](crate::ArtifactGranularity))
    /// runs it with the rest of the graph.
    Graph,
    /// The output is a side output of the multi-output region whose result is `region` (POOT-1456): that
    /// equation's dispatch writes it, into a buffer of its own that is live from that equation on. No dispatch.
    SideOutput {
        /// The result of the region whose kernel writes this value.
        region: ValueId,
    },
}

/// Which [`Plan`] variant an equation planned as, without its payload. Executors name it when a walk
/// cannot run the plan it was given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanKind {
    /// The equation plans as one or more kernel dispatches.
    Dispatches,
    /// The output aliases an input's buffer.
    Alias,
    /// The output is a strided view of a source buffer.
    View,
    /// The equation is a node of the target's graph artifact.
    Graph,
    /// The output is a side output another equation's dispatch writes.
    SideOutput,
}

impl Plan {
    /// The one dispatch of a plan that launches exactly one kernel; `None` for a split plan and for a
    /// plan with no launch.
    pub fn single(&self) -> Option<&Dispatch> {
        match self {
            Plan::Dispatches(dispatches) => dispatches.single(),
            _ => None,
        }
    }

    /// Share the bodies of the plan's dispatches through `bodies`; a plan with no launch has none.
    pub(crate) fn share_bodies(
        &mut self,
        bodies: &mut SharedBodies,
        eqn: ValueId,
    ) -> Result<(), PlanError> {
        match self {
            Plan::Dispatches(dispatches) => dispatches.share_bodies(bodies, eqn),
            _ => Ok(()),
        }
    }

    /// Every kernel launch the plan makes, in order; empty for a plan with no launch.
    pub fn dispatches(&self) -> &[Dispatch] {
        match self {
            Plan::Dispatches(dispatches) => dispatches,
            _ => &[],
        }
    }

    /// The value whose buffer this plan's output shares (an alias or a strided view); `None` when the plan
    /// materializes its output.
    pub(crate) fn aliased_source(&self) -> Option<ValueId> {
        match self {
            Plan::Alias(source) | Plan::View { src: source, .. } => Some(*source),
            Plan::Dispatches(_) | Plan::Graph | Plan::SideOutput { .. } => None,
        }
    }

    /// Which variant of [`Plan`] this is, without its payload.
    pub fn kind(&self) -> PlanKind {
        match self {
            Plan::Dispatches(_) => PlanKind::Dispatches,
            Plan::Alias(_) => PlanKind::Alias,
            Plan::View { .. } => PlanKind::View,
            Plan::Graph => PlanKind::Graph,
            Plan::SideOutput { .. } => PlanKind::SideOutput,
        }
    }
}

/// How [`ValueStorage`] packs its dtype into a device buffer (card 526).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StorageKind {
    /// One buffer element per value element, at `dtype`'s natural width (f32/i32 four bytes,
    /// bf16/f16 native two bytes).
    Dense(DeviceDType),
    /// BF16 checkpoint bytes packed two elements per device `u32` word; the consuming kernel widens
    /// each pair in-register instead of reading two natively-stored two-byte elements (card 380's
    /// `DenseContraction`, card 381's `DenseRowGather`, and the decode GEMV weight lane). Always BF16
    /// (see [`ValueStorage::dtype`]).
    Bf16Packed,
    /// F16 values packed two elements per device `u32` word, which every backend's generated body decodes
    /// in-register: an F16 `DenseContraction` weight or `DenseRowGather` table, the checkpoint's binary16 bytes
    /// (Card 1007).
    F16Packed,
    /// E4M3FN checkpoint bytes packed four elements per device `u32` word, each row of the last axis
    /// padded to a whole word (POOT-1060): a `DenseRowGather` table, which every backend's imported
    /// `PackedE4m3RowGather` body decodes in-register. Always E4M3FN.
    E4m3Packed,
}

/// One planned value's physical storage (card 526): the dtype its device buffer holds and whether it is
/// packed. For a const the dtype is the declared one (Card 1011), so a binder reads this instead of
/// re-deriving storage from graph shape or a local heuristic (R469-004).
///
/// The record's one private field is `poot_target::BufferStorage` (card 527): the same leaf-crate
/// vocabulary every runtime's buffer handle carries, so a binder comparing an allocated buffer's own
/// storage against the plan's record compares like with like, without either crate depending on the
/// other (`poot-target` cannot depend on `poot-graph-ir`, which already depends on it; the conversion
/// from this crate's `DType`-keyed [`StorageKind`] happens once, at `ValueStorage::new`).
///
/// The private field also means an external crate cannot construct a `ValueStorage` the planner never
/// decided (R484-015): see the `compile_fail` example below.
///
/// ```compile_fail,E0451
/// let _ = poot_graph_plan::ValueStorage { storage: poot_target::BufferStorage::f32() };
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ValueStorage {
    storage: poot_target::BufferStorage,
}

impl ValueStorage {
    pub(crate) fn new(kind: StorageKind) -> Self {
        let storage = match kind {
            StorageKind::Dense(dtype) => {
                poot_target::BufferStorage::dense(dtype.element(), dtype.logical())
            }
            StorageKind::Bf16Packed => poot_target::BufferStorage::bf16_packed(),
            StorageKind::F16Packed => poot_target::BufferStorage::f16_packed(),
            StorageKind::E4m3Packed => poot_target::BufferStorage::e4m3_packed(),
        };
        Self { storage }
    }

    /// This record in the leaf-crate vocabulary a buffer handle's storage contract shares (card 527): every binder reads this at bind time and compares it against the handle it uploaded
    /// through, returning a typed mismatch when they disagree - the check that actually closes
    /// R484-001/R471-009, as opposed to a check a test can only reach by forging a handle's field.
    pub fn buffer_storage(&self) -> poot_target::BufferStorage {
        self.storage
    }

    /// The dtype a binder uploads: `Dense`'s own dtype, or the packed dtype (`BF16`, `F16` or `E4M3FN`) for a
    /// packed value (still checkpoint bytes, just packed several elements per device word).
    pub fn dtype(&self) -> DType {
        logical_to_dtype(self.storage.dtype())
    }
}

/// A dtype a graph value can have in a device buffer: the [`DType`]s with a device storage record. A
/// checkpoint header can carry the others (`Bool`, `U8`, `I64`, `F64`, `E8M0`, ...), but no device buffer
/// holds them, so [`DeviceDType::of`] is the one place they are turned away. A dense I8 or E4M3FN storage
/// exists as a record, but has no element lane ([`poot_target::BufferStorage::device_elems`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DeviceDType {
    F32,
    Bf16,
    F16,
    I32,
    I8,
    E4m3Fn,
}

impl DeviceDType {
    /// Total over [`DType`]: `None` for a checkpoint-storage-only dtype.
    pub(crate) fn of(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F32 => Some(Self::F32),
            DType::BF16 => Some(Self::Bf16),
            DType::F16 => Some(Self::F16),
            DType::I32 => Some(Self::I32),
            DType::I8 => Some(Self::I8),
            DType::E4M3FN => Some(Self::E4m3Fn),
            DType::Bool
            | DType::U8
            | DType::I16
            | DType::U16
            | DType::U32
            | DType::I64
            | DType::U64
            | DType::F64
            | DType::E8M0 => None,
        }
    }

    /// The native device-word representation of a dense value of this dtype.
    fn element(self) -> poot_target::ElementKind {
        match self {
            Self::F32 => poot_target::ElementKind::F32,
            Self::Bf16 => poot_target::ElementKind::Bf16,
            Self::F16 => poot_target::ElementKind::F16,
            Self::I32 => poot_target::ElementKind::I32,
            Self::I8 | Self::E4m3Fn => poot_target::ElementKind::RawBytes,
        }
    }

    /// The same dtype in the leaf-crate vocabulary.
    fn logical(self) -> poot_target::LogicalDType {
        match self {
            Self::F32 => poot_target::LogicalDType::F32,
            Self::Bf16 => poot_target::LogicalDType::Bf16,
            Self::F16 => poot_target::LogicalDType::F16,
            Self::I32 => poot_target::LogicalDType::I32,
            Self::I8 => poot_target::LogicalDType::I8,
            Self::E4m3Fn => poot_target::LogicalDType::E4M3FN,
        }
    }
}

/// The graph dtype of a [`ValueStorage`] record's logical dtype. `RawBytes` never appears in a [`ValueStorage`] (the plan only
/// ever builds one from a [`StorageKind`], never from an opaque runtime-side word buffer), so it has no
/// `DType` counterpart to return.
fn logical_to_dtype(logical: poot_target::LogicalDType) -> DType {
    match logical {
        poot_target::LogicalDType::F32 => DType::F32,
        poot_target::LogicalDType::Bf16 => DType::BF16,
        poot_target::LogicalDType::F16 => DType::F16,
        poot_target::LogicalDType::I32 => DType::I32,
        poot_target::LogicalDType::I8 => DType::I8,
        poot_target::LogicalDType::E4M3FN => DType::E4M3FN,
        poot_target::LogicalDType::RawBytes => {
            unreachable!(
                "ValueStorage is only ever built from a StorageKind, which never produces RawBytes"
            )
        }
    }
}

/// Every value's [`ValueStorage`] for one graph on one backend (card 526), computed once from the compiled plans
/// (`storage_analysis::value_storage_of_plans`). Replaces each binder's separate re-derivation of the same
/// dtype/layout predicates (R469-004).
#[derive(Debug)]
pub struct GraphStorage {
    values: ValueTable<ValueStorage>,
}

impl GraphStorage {
    pub(crate) fn new(values: ValueTable<ValueStorage>) -> Self {
        Self { values }
    }

    /// The storage planned for value `id`. Panics on an out-of-range id, like
    /// [`poot_graph_ir::Graph::aval`]: every graph value has a storage entry, computed for the whole
    /// graph at once.
    pub fn storage(&self, id: ValueId) -> ValueStorage {
        self.values[id]
    }
}

#[cfg(test)]
mod tests {
    use poot_kernel_ir::{BasicBlock, LocalDecl, Terminator, Ty};

    use super::*;
    use crate::NoDispatch;

    /// A kernel whose params are the given mutabilities, in order (`true` is `&mut [f32]`).
    fn body(params: &[bool]) -> Body {
        let slice = |mutable| LocalDecl {
            ty: Ty::Ref {
                mutable,
                pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
            },
            mutable: false,
        };
        let locals = std::iter::once(LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        })
        .chain(params.iter().map(|&mutable| slice(mutable)))
        .collect();
        Body::new(
            "k",
            params.len() as u32,
            locals,
            vec![BasicBlock {
                statements: vec![],
                terminator: Terminator::Return,
            }],
        )
    }

    /// A dispatch of a two-read kernel `[a, b, out]` with the given binding.
    fn dispatch(reads: [Source; 2], write: Sink) -> Dispatch {
        dispatch_of(
            body(&[false, false, true]),
            Binding::new(reads.to_vec(), write),
        )
    }

    fn dispatch_of(body: Body, binding: Binding) -> Dispatch {
        Dispatch::new(
            body,
            "k".into(),
            "k".into(),
            Launch {
                grid: [1, 1, 1],
                meta: Vec::new(),
            },
            binding,
            KernelChoice::NoDispatch(NoDispatch::Alias),
        )
    }

    const SCRATCH: ScratchId = ScratchId(0);

    /// `n` one-element f32 scratch declarations.
    fn decls(n: usize) -> Vec<ScratchDecl> {
        vec![ScratchDecl::new(poot_target::BufferStorage::f32(), 1); n]
    }

    fn error_of(dispatches: Vec<Dispatch>, scratch: usize) -> DispatchPlanError {
        DispatchPlan::new(dispatches, decls(scratch)).expect_err("the plan must be refused")
    }

    #[test]
    fn a_plan_with_no_dispatch_is_refused() {
        assert_eq!(error_of(Vec::new(), 0), DispatchPlanError::Empty);
    }

    #[test]
    fn split_plans_and_a_scratch_pipeline_are_accepted() {
        let eqn = || dispatch([Source::Operand(0), Source::Operand(1)], Sink::Out);
        let plan = DispatchPlan::new(vec![eqn(), eqn()], Vec::new())
            .expect("two disjoint-range dispatches");
        assert_eq!(plan.len(), 2);
        // Stage one writes the scratch from the operands; stage two reads it and writes the output.
        let plan = DispatchPlan::new(
            vec![
                dispatch(
                    [Source::Operand(0), Source::Operand(1)],
                    Sink::Scratch(SCRATCH),
                ),
                dispatch([Source::Scratch(SCRATCH), Source::Operand(0)], Sink::Out),
            ],
            decls(1),
        )
        .expect("a scratch written before it is read");
        assert_eq!(plan.scratch(), decls(1).as_slice());
    }

    /// A scratch of no elements or in a raw-byte lane is not a buffer an executor can hand a kernel.
    #[test]
    fn an_empty_or_raw_byte_scratch_is_refused() {
        let writes = || {
            vec![dispatch(
                [Source::Operand(0), Source::Operand(1)],
                Sink::Out,
            )]
        };
        let empty = ScratchDecl::new(poot_target::BufferStorage::f32(), 0);
        assert_eq!(
            DispatchPlan::new(writes(), vec![empty]).expect_err("an empty scratch"),
            DispatchPlanError::ScratchEmpty { scratch: SCRATCH }
        );
        let raw = ScratchDecl::new(poot_target::BufferStorage::raw_bytes(), 4);
        assert_eq!(
            DispatchPlan::new(writes(), vec![raw]).expect_err("a raw-byte scratch"),
            DispatchPlanError::ScratchRawBytes { scratch: SCRATCH }
        );
    }

    #[test]
    fn a_scratch_id_beyond_the_declared_buffers_is_refused() {
        let error = error_of(
            vec![dispatch(
                [Source::Operand(0), Source::Scratch(SCRATCH)],
                Sink::Out,
            )],
            0,
        );
        assert_eq!(
            error,
            DispatchPlanError::ScratchOutOfRange {
                dispatch: 0,
                scratch: SCRATCH,
                declared: 0,
            }
        );
    }

    #[test]
    fn a_scratch_read_before_any_write_is_refused() {
        let error = error_of(
            vec![
                dispatch([Source::Scratch(SCRATCH), Source::Operand(0)], Sink::Out),
                dispatch(
                    [Source::Operand(0), Source::Operand(1)],
                    Sink::Scratch(SCRATCH),
                ),
            ],
            1,
        );
        assert_eq!(
            error,
            DispatchPlanError::ScratchReadBeforeWrite {
                dispatch: 0,
                scratch: SCRATCH,
            }
        );
    }

    #[test]
    fn a_dispatch_that_reads_and_writes_one_scratch_is_refused() {
        let error = error_of(
            vec![
                dispatch(
                    [Source::Operand(0), Source::Operand(1)],
                    Sink::Scratch(SCRATCH),
                ),
                dispatch(
                    [Source::Scratch(SCRATCH), Source::Operand(1)],
                    Sink::Scratch(SCRATCH),
                ),
            ],
            1,
        );
        assert_eq!(
            error,
            DispatchPlanError::ScratchReadAndWritten {
                dispatch: 1,
                scratch: SCRATCH,
            }
        );
    }

    #[test]
    fn kernel_param_mutability_must_match_the_binding() {
        let reads = || vec![Source::Operand(0), Source::Operand(1)];
        // The kernel writes its first param, which the binding reads.
        let writes_a_read =
            dispatch_of(body(&[true, false, true]), Binding::new(reads(), Sink::Out));
        assert_eq!(
            error_of(vec![writes_a_read], 0),
            DispatchPlanError::MutabilityMismatch {
                dispatch: 0,
                param: 0,
                kernel_mutable: true,
            }
        );
        // The kernel's last param is read-only, but the binding writes it.
        let reads_its_write = dispatch_of(
            body(&[false, false, false]),
            Binding::new(reads(), Sink::Out),
        );
        assert_eq!(
            error_of(vec![reads_its_write], 0),
            DispatchPlanError::MutabilityMismatch {
                dispatch: 0,
                param: 2,
                kernel_mutable: false,
            }
        );
    }

    #[test]
    fn a_binding_must_cover_the_kernels_params() {
        let two_reads_for_a_one_read_kernel = dispatch_of(
            body(&[false, true]),
            Binding::new(vec![Source::Operand(0), Source::Operand(1)], Sink::Out),
        );
        assert_eq!(
            error_of(vec![two_reads_for_a_one_read_kernel], 0),
            DispatchPlanError::ParamCount {
                dispatch: 0,
                bound: 3,
                params: 2,
            }
        );
    }

    /// A donated output shares an operand's buffer, so once a plan with scratch has written `Out` an
    /// operand read would see the overwritten bytes. Without scratch the split plans' ranges are disjoint
    /// and the rule does not apply.
    #[test]
    fn an_operand_read_after_the_output_write_is_refused_in_a_plan_with_scratch() {
        let write_out = || dispatch([Source::Operand(0), Source::Operand(1)], Sink::Out);
        let write_scratch = || {
            dispatch(
                [Source::Operand(0), Source::Operand(1)],
                Sink::Scratch(SCRATCH),
            )
        };
        let error = error_of(vec![write_scratch(), write_out(), write_out()], 1);
        assert_eq!(
            error,
            DispatchPlanError::OperandReadAfterOutWrite {
                dispatch: 2,
                operand: 0,
            }
        );
        DispatchPlan::new(vec![write_out(), write_out()], Vec::new())
            .expect("disjoint-range splits read their operands after the first output write");
    }

    /// The one field of [`ValueStorage`] is private: the planner is the only constructor.
    #[test]
    fn value_storage_dtype_and_packed() {
        let dense = ValueStorage::new(StorageKind::Dense(DeviceDType::F32));
        assert_eq!(dense.dtype(), DType::F32);
        assert_eq!(
            dense.buffer_storage().layout(),
            poot_target::StorageLayout::Dense
        );

        let packed = ValueStorage::new(StorageKind::Bf16Packed);
        assert_eq!(packed.dtype(), DType::BF16);
        assert_eq!(
            packed.buffer_storage().layout(),
            poot_target::StorageLayout::Bf16Packed
        );

        let packed_f16 = ValueStorage::new(StorageKind::F16Packed);
        assert_eq!(packed_f16.dtype(), DType::F16);
        assert_eq!(
            packed_f16.buffer_storage(),
            poot_target::BufferStorage::f16_packed()
        );
    }

    /// Card 527: `ValueStorage`'s private field is `poot_target::BufferStorage` (this crate's own
    /// `DType`-keyed [`StorageKind`] is converted once, in `ValueStorage::new`), the same leaf-crate
    /// vocabulary every runtime's buffer handle carries. `dtype()`/`buffer_storage().layout()`
    /// round-trip through it without loss, and a packed record shares its element kind with a
    /// same-width dense record while differing in dtype and layout - the same-element,
    /// different-meaning case R484-001 describes.
    #[test]
    fn value_storage_internal_representation_is_buffer_storage() {
        let dense_f32 = ValueStorage::new(StorageKind::Dense(DeviceDType::F32));
        assert_eq!(dense_f32.storage, poot_target::BufferStorage::f32());

        let dense_i8 = ValueStorage::new(StorageKind::Dense(DeviceDType::I8));
        assert_eq!(dense_i8.dtype(), DType::I8);
        assert_eq!(
            dense_i8.storage,
            poot_target::BufferStorage::dense(
                poot_target::ElementKind::RawBytes,
                poot_target::LogicalDType::I8
            )
        );

        let packed = ValueStorage::new(StorageKind::Bf16Packed);
        assert_eq!(
            packed.storage.layout(),
            poot_target::StorageLayout::Bf16Packed
        );
        assert_eq!(packed.storage.dtype(), poot_target::LogicalDType::Bf16);
        // Canonical packed element (review F2) is I32, the word every executor's packed-BF16 upload
        // actually uses - same element kind as a dense I32 record, only dtype/layout distinguish them.
        let dense_i32 = ValueStorage::new(StorageKind::Dense(DeviceDType::I32));
        assert_eq!(packed.storage.element(), dense_i32.storage.element());
        assert_ne!(packed.storage, dense_i32.storage);
    }

    impl DispatchPlan {
        /// The dispatches by value, for a test that takes a plan apart.
        pub(crate) fn into_dispatches(self) -> Vec<Dispatch> {
            self.dispatches
        }
    }
}
