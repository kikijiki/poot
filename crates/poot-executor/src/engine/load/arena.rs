//! Where a stage's values go: the entry arena as the stage binds it, and each computed value's place in it.

use crate::device::Device;
use crate::engine::device_error;
use crate::engine::program::Loc;
use crate::error::{DeviceLoadError, ExecError, PlanInvalid, ValueUse};
use poot_graph_ir::{ValueId, ValueTable};
use poot_graph_plan::Sink;
use poot_target::BufferStorage;
use std::collections::HashMap;

/// The entry arena as one stage binds it while it loads (POOT-1450): the buffer each of the stage's
/// buffer-plan slots lives in, and the typed views of the entry's buffers made so far.
pub(super) struct StageArena<'a, D: Device> {
    /// The entry's arena buffers as allocated.
    pub(super) slots: &'a [D::Buffer],
    /// The entry's shared arena buffer each of this stage's buffer-plan slots lives in.
    pub(super) stage_buffers: &'a [usize],
    pub(super) views: &'a mut Vec<D::Buffer>,
    pub(super) made: &'a mut HashMap<(usize, BufferStorage), usize>,
}

impl<D: Device> StageArena<'_, D> {
    /// Where a value or scratch of `storage` in the stage's `slot` is bound: the view of the slot's buffer
    /// as `storage`, made by the device on first use. The storage contract is the device's own check of
    /// the view against the buffer ([`Device::view`]), so a refused view is the device's typed error,
    /// before anything runs.
    pub(super) fn bind(
        &mut self,
        device: &D,
        slot: poot_graph_plan::ArenaSlotId,
        storage: BufferStorage,
    ) -> Result<Loc, ExecError> {
        let buffer = self.stage_buffers[slot.index()];
        if let Some(&view) = self.made.get(&(buffer, storage)) {
            return Ok(Loc::Arena(view));
        }
        let view = device
            .view(&self.slots[buffer], storage)
            .map_err(device_error(device.backend_name()))?;
        self.views.push(view);
        let index = self.views.len() - 1;
        self.made.insert((buffer, storage), index);
        Ok(Loc::Arena(index))
    }
}

/// Where `value` was placed by an earlier input or step, which `usage` reads.
pub(super) fn materialized(
    values: &ValueTable<Option<(Loc, usize)>>,
    value: ValueId,
    usage: ValueUse,
) -> Result<(Loc, usize), DeviceLoadError> {
    values[value].ok_or_else(|| PlanInvalid::Unmaterialized { value, usage }.into())
}

/// The output location for one computed equation: the paired state input's buffer when
/// `commit_plan` donates this output in place, or the view of its arena slot as its own `storage`
/// otherwise (Card 547b, POOT-1450).
pub(super) struct OutLocArgs<'a> {
    pub(super) out: ValueId,
    pub(super) storage: BufferStorage,
    pub(super) commit_plan: &'a poot_graph_plan::state_commit::StateCommitPlan,
    pub(super) buffer_plan: &'a poot_graph_plan::BufferPlan,
}

pub(super) fn out_loc<D: Device>(
    args: OutLocArgs<'_>,
    values: &ValueTable<Option<(Loc, usize)>>,
    device: &D,
    arena: &mut StageArena<'_, D>,
) -> Result<Loc, ExecError> {
    if let Some(&state_input) = args.commit_plan.inplace.get(&args.out) {
        return Ok(values[state_input].expect("state bound").0);
    }
    let slot = args.buffer_plan.slot(args.out).ok_or_else(|| {
        DeviceLoadError::from(PlanInvalid::NoArenaSlot {
            eqn: args.out,
            what: Sink::Out,
        })
    })?;
    arena.bind(device, slot, args.storage)
}
