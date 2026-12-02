//! Loading one entry: the borrowed components a load writes into ([`EntryLoader`]), the buffers its
//! stages share while they load ([`EntryBuild`]), and the entry they leave.

mod arena;
mod inputs;
mod pools;
mod stage;
mod steps;

pub(crate) use inputs::SharedBytes;
pub(in crate::engine) use inputs::new_shared_bytes;

use crate::binder::BoundSlot;
use crate::device::Device;
use crate::engine::alloc::allocate_native;
use crate::engine::kernels::KernelTable;
use crate::engine::load::pools::entry_hosted;
use crate::engine::program::{
    Entry, ExportBuf, HostedSlot, ImportBuffer, Loaded, Loc, OutgoingLoad, StageRun, ValidationLoad,
};
use crate::engine::residency::WeightResidency;
use crate::error::ExecError;
use poot_graph_ir::{BoundaryId, SlotKey};
use poot_graph_plan::staged::{Link, StageId, StagedProgram, SyncPoint, Transfer};
use poot_graph_plan::{HostedGather, Program};
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use poot_tensor::DType;
use std::collections::HashMap;

/// An entry while its stages load: the buffers they share and what each has exported so far.
pub(super) struct EntryBuild<D: Device> {
    pub(super) locals: Vec<D::Buffer>,
    /// The entry's arena buffers, as allocated (untyped bytes, or an export's own storage).
    pub(super) arena_slots: Vec<D::Buffer>,
    /// The typed views [`Loc::Arena`] names, made on first use by [`StageArena::bind`](crate::engine::load::arena::StageArena::bind).
    pub(super) arena: Vec<D::Buffer>,
    /// The index in `arena` of the view of each arena buffer as each storage.
    pub(super) arena_views: HashMap<(usize, BufferStorage), usize>,
    /// Which of `arena_slots`' buffers each stage's buffer-plan slots live in.
    pub(super) arena_plan: poot_graph_plan::EntryArena,
    pub(super) slots: Vec<BoundSlot>,
    /// The hosted gather slots the loaded stages declared so far, one per [`HOSTED_ROWS`](poot_graph_plan::HOSTED_ROWS) key.
    pub(super) hosted_slots: Vec<HostedSlot>,
    /// Each exported boundary's location and element count, by the stage that produced it.
    pub(super) exported: HashMap<BoundaryId, (Loc, usize)>,
    /// The lane each exported boundary was planned in.
    pub(super) export_lanes: HashMap<BoundaryId, BufferStorage>,
    pub(super) stages: Vec<StageRun<D>>,
    pub(super) validations: Vec<ValidationLoad>,
    /// The latest loaded stage's output: read location, bytes and host form.
    pub(super) output: Option<OutputLoad>,
    /// Each pooled table's and map's index in [`Loaded::resident`], by the slot key a stage declares.
    pub(super) pooled: HashMap<SlotKey, usize>,
    /// The buffer each transfer into one of the part's stages delivers to.
    pub(super) imports: Vec<ImportBuffer>,
    /// Each transfer out of one of the part's stages: where the value it carries lives.
    pub(super) outgoing: Vec<OutgoingLoad>,
}

/// A stage's primary output as the host reads it.
pub(super) struct OutputLoad {
    pub(super) loc: Loc,
    pub(super) bytes: usize,
    pub(super) host: Option<(DType, Vec<usize>)>,
}

/// The stages of one entry that one engine loads, and how their boundaries reach them: the whole
/// program for a standalone engine, one device's share of it for a coordinator's engine. A boundary read
/// from a stage of the part is bound through a link (a shared buffer) or a transfer (a buffer the
/// engine owns and a peer's row writes); the part names every link and transfer of the program, and the
/// engine uses those that touch its stages.
pub(crate) struct EntryPart<'a> {
    pub(crate) stages: Vec<(StageId, &'a Program)>,
    pub(crate) links: &'a [Link],
    pub(crate) transfers: &'a [Transfer],
    pub(crate) sync_points: &'a [SyncPoint],
    /// The program's hosted gather sites.
    pub(crate) hosted: &'a [HostedGather],
    /// The stage after which a step binds its late inputs ([`StagedProgram::late_after`]).
    pub(crate) late: Option<StageId>,
}

impl<'a> EntryPart<'a> {
    /// Every stage of `program`.
    pub(in crate::engine) fn whole(program: &'a StagedProgram) -> Self {
        Self {
            stages: program
                .stages()
                .map(|(stage, _, program)| (stage, program))
                .collect(),
            links: program.links(),
            transfers: program.transfers(),
            sync_points: program.sync_points(),
            hosted: program.hosted(),
            late: program.late_after(),
        }
    }
}

/// One entry's load: the engine components it writes into, borrowed for the load.
pub(super) struct EntryLoader<'a, D: Device> {
    pub(super) device: &'a mut D,
    pub(super) kernels: &'a mut KernelTable<D>,
    pub(super) residency: &'a mut WeightResidency<D>,
    /// The executable the entry belongs to: its weights, carried state and resident buffers grow as the
    /// stages declare them.
    pub(super) loaded: &'a mut Loaded<D>,
}

impl<D: Device> EntryLoader<'_, D> {
    /// Loads every stage of `program` in order into one entry. A stage's boundary inputs bind the
    /// buffers earlier stages exported, so the whole entry shares one `locals`/`arena` pair.
    pub(super) fn load_entry(&mut self, part: &EntryPart<'_>) -> Result<Entry<D>, ExecError> {
        let mut build = EntryBuild {
            locals: Vec::new(),
            arena_slots: Vec::new(),
            arena: Vec::new(),
            arena_views: HashMap::new(),
            arena_plan: poot_graph_plan::EntryArena::plan(
                part.stages.iter().map(|&(_, stage)| stage.buffer_plan()),
            ),
            slots: Vec::new(),
            hosted_slots: Vec::new(),
            exported: HashMap::new(),
            export_lanes: HashMap::new(),
            stages: Vec::new(),
            validations: Vec::new(),
            output: None,
            pooled: HashMap::new(),
            imports: Vec::new(),
            outgoing: Vec::new(),
        };
        self.load_pools(part, &mut build)?;
        // One buffer per shared arena buffer, allocated up front: the stages share the buffers of values
        // that are dead between them.
        for (index, &(storage, elems)) in build.arena_plan.buffers().iter().enumerate() {
            // Review F3: `elems` is already the buffer's native device-element count - never route it
            // through [`allocate`], which would apply `BufferStorage::device_elems` to it a second
            // time and under-allocate a packed buffer by half.
            let buffer = allocate_native(
                self.device,
                &format!("activation slot {index}"),
                BufferRole::Activation,
                storage,
                elems,
            )?;
            build.arena_slots.push(buffer);
        }
        for &(id, stage) in &part.stages {
            self.load_stage(id, stage, part, &mut build)?;
        }
        let hosted = entry_hosted(part, &build)?;
        let syncs = self.entry_syncs(part, &build, &hosted)?;
        let EntryBuild {
            locals,
            arena_slots,
            arena,
            slots,
            hosted_slots,
            exported,
            export_lanes,
            stages,
            validations,
            output,
            imports,
            outgoing,
            ..
        } = build;
        let exports = exported
            .into_iter()
            .map(|(id, (loc, elems))| ExportBuf {
                id,
                loc,
                elems,
                storage: export_lanes[&id],
            })
            .collect();
        let OutputLoad {
            loc: output,
            bytes: output_bytes,
            host: output_host,
        } = output.expect("a staged program has at least one stage");
        Ok(Entry {
            stages,
            replays: 0,
            locals,
            arena,
            _arena_slots: arena_slots,
            slot_bound: Vec::with_capacity(slots.len()),
            slots,
            hosted_slots,
            hosted,
            output,
            output_bytes,
            output_host,
            validations,
            syncs,
            late_after: part
                .late
                .and_then(|late| part.stages.iter().position(|&(id, _)| id == late)),
            exports,
            imports,
            outgoing,
        })
    }
}
