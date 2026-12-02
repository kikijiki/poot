//! The staged handoff: the program that brings the state rows one device's homes hold to another device's homes
//! (ADR-0118 decision 6). The planner builds it because it owns both homes' stored forms.
//!
//! [`compile_handoff`] builds one graph over every state the two devices hold in two homes, cuts it once and
//! compiles it like any other staged program:
//!
//! - the first stage, on the writer's device, gathers the selected rows of each state's home there;
//! - one [`crate::staged::Transfer`] per state carries those rows, in the writer's stored form;
//! - the second stage, on the reader's device, converts them to the reader's stored form with ordinary graph
//!   equations and writes them into its home. Only the reader's states change.
//!
//! A conversion never rounds. It drops or zero-fills the positions a home stores past the state's declared
//! extent, and widens a two-byte float to f32. Any other dtype pair is refused before a stage is compiled, and
//! so is a stage whose device compile would add inexact arithmetic to the copy.
//!
//! # What a run binds
//!
//! A run names the rows it moves by index, not by contents. Each [`HandoffIndex`] the program moves has two I32
//! inputs of the entry's count of that index ([`HandoffCapacity`]): the rows to read
//! ([`HandoffIndex::read_key`]) and the write map of the rows to write ([`HandoffIndex::write_key`]). Row `i`
//! of the transfer is read from row `read[i]` of every state of that index and written to row `write[i]`, so a
//! caller binds the same row id in both. An entry past the rows a run moves is padding: its write map word is
//! [`poot_graph_ir::ForwardSlotMap::PADDING`], which writes nothing, and its read word is any row of the state.

use std::num::NonZeroUsize;

use poot_graph_ir::analysis::{NumericsDelta, NumericsProperty};
use poot_graph_ir::{
    Builder, BuilderError, ForwardSlotMap, Graph, IndexRange, Outputs, Slot, SlotKey, StateRole,
    StateRows, TensorType, TraceLimits, Traced,
};
use poot_tensor::{DType, HostTensor};

use crate::CompileOptions;
use crate::multi_device::{DeviceId, Home, ResidencyPlan, StateHomes};
use crate::passes::{CutSite, GraphBudget, StageAssignment, split_stages};
use crate::staged::{Placement, StagedCompileError, StagedProgram, TargetSet, compile_split};

#[cfg(test)]
mod tests;

/// The two ways a handoff names rows: each state's leading axis is one of them, as its role says
/// ([`poot_graph_ir::StatePolicy::rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandoffIndex {
    /// A sequence's row of a state with one row per sequence: a contiguous cache, a recurrent state, a
    /// sampler history.
    Rows,
    /// A slot of a paged KV pool: the slots a sequence's block table lists.
    PoolSlots,
}

impl HandoffIndex {
    fn of(role: StateRole) -> Self {
        match role.policy().rows {
            StateRows::PoolSlots => Self::PoolSlots,
            StateRows::StepRows | StateRows::PoolSeqs => Self::Rows,
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::Rows => "handoff_rows",
            Self::PoolSlots => "handoff_pool_slots",
        }
    }

    /// The input that names the row each transferred row is read from: I32, one word per transferred row, each
    /// a row of the state.
    pub fn read_key(self) -> SlotKey {
        SlotKey::new(Slot::Activation, Some(self.tag()))
    }

    /// The input that names the row each transferred row is written to: a [`Slot::WriteMap`], so a row named
    /// twice or outside the state is refused where it is bound.
    pub fn write_key(self) -> SlotKey {
        SlotKey::new(Slot::WriteMap, Some(self.tag()))
    }
}

/// Why the rows a run names cannot be bound to a handoff program.
#[derive(Debug, thiserror::Error)]
pub enum HandoffRowsError {
    /// More rows than the program's entry moves in one run.
    #[error("{ids} rows named for a {index:?} index of {count}")]
    TooMany {
        /// The index.
        index: HandoffIndex,
        /// Rows named.
        ids: usize,
        /// The entry's count of the index.
        count: usize,
    },
    /// A row is outside the state, or named twice.
    #[error(transparent)]
    Rows(#[from] poot_graph_ir::SlotMapError),
}

/// The rows one run of a handoff program moves, as the two index words it binds: built from one list of row
/// ids, so row `i` of the transfer is read from and written to the same row of every state of the index.
/// Nothing else builds the words, so a caller cannot bind a read of one row to a write of another.
pub struct HandoffRows {
    index: HandoffIndex,
    read: HostTensor,
    write: ForwardSlotMap,
}

impl HandoffRows {
    /// The words that move `ids`, in order, through an entry of `count` rows of `index`, over states of
    /// `extent` rows. Words past `ids` are padding: they write nothing and read row `ids[0]` (any row serves).
    ///
    /// # Errors
    ///
    /// [`HandoffRowsError`]: more ids than `count`, an id outside `0..extent`, or an id named twice.
    pub fn new(
        index: HandoffIndex,
        count: NonZeroUsize,
        extent: usize,
        ids: &[usize],
    ) -> Result<Self, HandoffRowsError> {
        if ids.len() > count.get() {
            return Err(HandoffRowsError::TooMany {
                index,
                ids: ids.len(),
                count: count.get(),
            });
        }
        let word = |id: usize| i32::try_from(id).unwrap_or(i32::MAX);
        let pad = ids.first().copied().unwrap_or(0);
        let mut read: Vec<i32> = ids.iter().map(|&id| word(id)).collect();
        read.resize(count.get(), word(pad));
        let mut write: Vec<i32> = ids.iter().map(|&id| word(id)).collect();
        write.resize(count.get(), ForwardSlotMap::PADDING);
        Ok(Self {
            index,
            read: HostTensor::i32(vec![count.get()], read),
            write: ForwardSlotMap::new(write, extent)?,
        })
    }

    /// The index the words belong to.
    pub fn index(&self) -> HandoffIndex {
        self.index
    }

    /// The words of [`HandoffIndex::read_key`].
    pub fn read(&self) -> &HostTensor {
        &self.read
    }

    /// The write map of [`HandoffIndex::write_key`].
    pub fn write(&self) -> &ForwardSlotMap {
        &self.write
    }
}

/// How many rows one run of a handoff program moves, padding included. A program is compiled for these counts,
/// and its transfers carry this many rows however many of them a run names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoffCapacity {
    /// The count of [`HandoffIndex::Rows`].
    pub rows: NonZeroUsize,
    /// The count of [`HandoffIndex::PoolSlots`]; `None` where the step layout has no paged pool.
    pub pool_slots: Option<NonZeroUsize>,
}

impl HandoffCapacity {
    fn of(self, index: HandoffIndex) -> Option<NonZeroUsize> {
        match index {
            HandoffIndex::Rows => Some(self.rows),
            HandoffIndex::PoolSlots => self.pool_slots,
        }
    }
}

/// Why no handoff program moves state rows between two devices.
#[derive(Debug, thiserror::Error)]
pub enum HandoffError {
    /// Every state a program writes has one home for both devices (or the two are one device), so there are no
    /// rows to move.
    #[error(
        "devices {from:?} and {to:?} hold no state in two homes, so there is nothing to hand off"
    )]
    SharedHome {
        /// The device the rows would be read on.
        from: DeviceId,
        /// The device they would be written on.
        to: DeviceId,
    },
    /// A state has no leading axis, or no row along it, so no index selects rows of it.
    #[error("state {state} has no rows to hand off")]
    NoRowAxis {
        /// The state's name.
        state: String,
    },
    /// Two states one index names rows of have different row counts, so a row id means no one row.
    #[error(
        "state {state} has {found} {index:?} rows where another state of the handoff has {expected}: one \
         index names the rows of both"
    )]
    IndexExtent {
        /// The index both are named by.
        index: HandoffIndex,
        /// The state's name.
        state: String,
        /// Its row count.
        found: usize,
        /// The row count of the first state the index names.
        expected: usize,
    },
    /// The handoff moves a paged pool and the capacity states no slot count.
    #[error("the handoff moves paged pool {state} and its capacity states no pool slot count")]
    NoPoolSlotCapacity {
        /// The pool's name.
        state: String,
    },
    /// The two homes of a state store dtypes with no exact conversion from the writer's to the reader's.
    #[error(
        "state {state} is stored as {from} by the writer and {to} by the reader: {from} to {to} is not exact"
    )]
    InexactConversion {
        /// The state's name.
        state: String,
        /// The dtype of the home the rows are read from.
        from: DType,
        /// The dtype of the home they are written to.
        to: DType,
    },
    /// The device's compile of its stage added arithmetic that does not keep every bit of the rows (a device
    /// that narrows what it computes).
    #[error(
        "device {device:?} compiles its stage of the handoff with {produced:?} arithmetic, not an exact copy"
    )]
    InexactStage {
        /// The stage's device.
        device: DeviceId,
        /// The strongest numerical property of what the compile added.
        produced: NumericsProperty,
    },
    /// The graph builder refused an equation of the handoff graph.
    #[error(transparent)]
    Build(#[from] BuilderError),
}

/// One state the handoff moves: its home on the writer's device and its home on the reader's.
struct Move<'p> {
    state: &'p StateHomes,
    source: &'p Home,
    destination: &'p Home,
}

/// The program that copies state rows from the homes device `from` reaches to the homes device `to` reaches, for
/// every state of `plan` the two hold in two homes: two stages, `from` then `to`, with one transfer per state.
/// A state only the host writes is not moved ([`poot_graph_ir::StatePolicy::host_written`]). `targets` and
/// `options` are the ones the plan's entries compile under.
///
/// Each transfer carries `capacity` rows of the state in the stored form of the home on `from`, over the route a
/// staged copy takes between the two devices. The route may go through host memory: unlike a stage cut of a
/// model, a handoff does not need the devices to copy to one another.
///
/// # Errors
///
/// [`StagedCompileError::Handoff`] ([`HandoffError`]), [`StagedCompileError::NoStateHome`] for a device the plan
/// gives no home, or what compiling and admitting any staged program refuses.
pub fn compile_handoff(
    plan: &ResidencyPlan,
    from: DeviceId,
    to: DeviceId,
    capacity: HandoffCapacity,
    targets: &TargetSet,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let moves = moves(plan, from, to)?;
    let limits = GraphBudget::of(&options.limits).trace_limits();
    let graph = handoff_graph(&moves, capacity, limits)?;
    // One gather per moved state comes first: the cut falls right after them.
    let cut = [CutSite::Before(moves.len())];
    let split = split_stages(&graph, &StageAssignment::from_sites(&graph, &cut)?)?;
    let placement = Placement::on(targets, vec![from, to], Vec::new())?;
    // The adapter rewrite and the late-input cut are the model graph's; this graph has neither.
    let stage_options = CompileOptions {
        lora: None,
        late: None,
        ..options.clone()
    };
    let program = compile_split(&split, &placement, targets, Some(plan), &stage_options)?;
    for ((_, device, compiled), stage) in program.stages().zip(&split.stages) {
        let produced = NumericsDelta::between(&stage.graph, compiled.graph()).produced;
        if produced != NumericsProperty::Exact {
            return Err(HandoffError::InexactStage { device, produced }.into());
        }
    }
    Ok(program)
}

/// The states of `plan` that devices `from` and `to` hold in two homes, in the plan's state order.
fn moves(
    plan: &ResidencyPlan,
    from: DeviceId,
    to: DeviceId,
) -> Result<Vec<Move<'_>>, StagedCompileError> {
    let mut moves = Vec::new();
    for state in plan.states() {
        let home = |device| {
            plan.home_on(&state.name, device)
                .ok_or_else(|| StagedCompileError::NoStateHome {
                    state: state.name.clone(),
                    device,
                })
        };
        let (source, destination) = (home(from)?, home(to)?);
        if source.id != destination.id && !state.role.policy().host_written {
            moves.push(Move {
                state,
                source,
                destination,
            });
        }
    }
    if moves.is_empty() {
        return Err(HandoffError::SharedHome { from, to }.into());
    }
    Ok(moves)
}

/// The row count of one index and the two inputs that name its rows.
struct IndexInputs {
    index: HandoffIndex,
    extent: usize,
    read: Traced,
    write: Traced,
}

/// The uncut handoff graph: the gathers of every move, then each move's conversion and write. Both homes of a
/// state keep its name, by which each device's executable finds its own buffer; the cut gives each stage one of
/// the two. The source is carried unchanged and the destination takes the written rows.
fn handoff_graph(
    moves: &[Move<'_>],
    capacity: HandoffCapacity,
    limits: TraceLimits,
) -> Result<Graph, HandoffError> {
    let b = Builder::new(limits);
    let mut indices: Vec<IndexInputs> = Vec::new();
    let mut gathered = Vec::with_capacity(moves.len());
    for moved in moves {
        let name = &moved.state.name;
        let index = HandoffIndex::of(moved.state.role);
        let rows = moved.source.stored.aval.shape.first();
        let Some((extent, range)) =
            rows.and_then(|&extent| Some((extent, IndexRange::below(extent)?)))
        else {
            return Err(HandoffError::NoRowAxis {
                state: name.clone(),
            });
        };
        let known = indices.iter().position(|inputs| inputs.index == index);
        let at = match known {
            Some(at) => at,
            None => {
                let count = capacity
                    .of(index)
                    .ok_or_else(|| HandoffError::NoPoolSlotCapacity {
                        state: name.clone(),
                    })?;
                indices.push(index_inputs(&b, index, count, extent, range)?);
                indices.len() - 1
            }
        };
        let inputs = &indices[at];
        if inputs.extent != extent {
            return Err(HandoffError::IndexExtent {
                index,
                state: name.clone(),
                found: extent,
                expected: inputs.extent,
            });
        }
        let source = b.state_input(name, moved.source.stored.aval.clone(), moved.state.role)?;
        gathered.push((source, b.gather(source, 0, inputs.read)?, inputs.write));
    }
    let mut pairs = Vec::with_capacity(2 * moves.len());
    let mut last = None;
    for (moved, (source, rows, write)) in moves.iter().zip(gathered) {
        let converted = convert(&b, rows, moved)?;
        let destination = b.state_input(
            &moved.state.name,
            moved.destination.stored.aval.clone(),
            moved.state.role,
        )?;
        let written = b.scatter_update(destination, converted, write)?;
        pairs.push((source, source));
        pairs.push((destination, written));
        last = Some(written);
    }
    let last = last.expect("a handoff moves at least one state");
    Ok(b.finish(Outputs::new(last).with_state(&pairs))?)
}

/// The two inputs of `index`: `count` rows of states of `extent` rows, which `range` spans.
fn index_inputs(
    b: &Builder,
    index: HandoffIndex,
    count: NonZeroUsize,
    extent: usize,
    range: IndexRange,
) -> Result<IndexInputs, BuilderError> {
    let tag = index.tag();
    let aval = TensorType::new(vec![count.get()], DType::I32);
    let read = b.slot_named_ranged(Slot::Activation, tag, aval, range)?;
    let write = b.write_map(tag, count.get(), extent)?;
    Ok(IndexInputs {
        index,
        extent,
        read,
        write,
    })
}

/// Whether every value of `from` is one value of `to`, bit for bit in what it denotes.
fn converts_exactly(from: DType, to: DType) -> bool {
    from == to || (matches!(from, DType::F16 | DType::BF16) && to == DType::F32)
}

/// `rows`, read in the writer's stored form, in the reader's: ordinary equations of the reading stage. An axis
/// the two homes store differently keeps the declared extent's elements and is filled with zeros to the reader's
/// extent: the elements past the declared extent are ones no step writes and every reader hides.
fn convert(b: &Builder, rows: Traced, moved: &Move<'_>) -> Result<Traced, HandoffError> {
    let declared = &moved.state.declared;
    let (from, to) = (&moved.source.stored.aval, &moved.destination.stored.aval);
    if !converts_exactly(from.dtype, to.dtype) {
        return Err(HandoffError::InexactConversion {
            state: moved.state.name.clone(),
            from: from.dtype,
            to: to.dtype,
        });
    }
    let differing = (1..from.shape.len()).filter(|&axis| from.shape[axis] != to.shape[axis]);
    let mut converted = rows;
    for axis in differing.clone() {
        if from.shape[axis] > declared.shape[axis] {
            converted = b.slice(converted, axis, 0, declared.shape[axis])?;
        }
    }
    if from.dtype != to.dtype {
        converted = b.cast(converted, to.dtype)?;
    }
    for axis in differing {
        let mut fill = b.aval(converted)?.shape;
        if to.shape[axis] > fill[axis] {
            fill[axis] = to.shape[axis] - fill[axis];
            let zeros = zeros(b, to.dtype, fill)?;
            converted = b.concat(axis, &[converted, zeros])?;
        }
    }
    Ok(converted)
}

/// A float tensor of `shape` holding positive zero in `dtype`.
fn zeros(b: &Builder, dtype: DType, shape: Vec<usize>) -> Result<Traced, BuilderError> {
    // The one-element range is `[0.0]`, and zero is itself in every float dtype.
    let mut zero = b.reshape(b.iota(1)?, vec![1; shape.len()])?;
    if dtype != DType::F32 {
        zero = b.cast(zero, dtype)?;
    }
    b.broadcast(zero, shape)
}
