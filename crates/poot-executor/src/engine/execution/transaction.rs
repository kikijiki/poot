//! The one recording transaction: begin, walk a stage, finish, and abort exactly once on any failure.

use crate::device::{Arg, Device, DeviceDispatch};
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::Execution;
use crate::engine::program::{Bound, Held, StageRun, resolve};
use crate::error::{DispatchError, ExecError};
use crate::{EntryId, ExecutableId};
use poot_graph_plan::staged::TransferId;

/// A value a stage hands to a transfer: the buffer it lives in (never the whole of an arena slot's
/// capacity: `bytes` is the transfer's own length) and the transfer that carries it.
pub(crate) struct Outgoing<'a, D: Device> {
    pub(crate) transfer_id: TransferId,
    pub(crate) buffer: &'a D::Buffer,
    pub(crate) bytes: usize,
}

/// What a coordinator records after a stage's own walk, inside the stage's one recording transaction:
/// the copies of the stage's exported values into the consuming devices' import buffers. There is one
/// recording model: the engine's own [`StageSeams`] is [`NoSeams`], the same transaction with nothing
/// after the walk.
pub(crate) trait StageSeams<D: Device> {
    fn after_walk(&mut self, device: &mut D, outgoing: &[Outgoing<'_, D>]) -> Result<(), D::Error>;
}

/// A stage that sends nothing.
pub(super) struct NoSeams;

impl<D: Device> StageSeams<D> for NoSeams {
    fn after_walk(
        &mut self,
        _device: &mut D,
        _outgoing: &[Outgoing<'_, D>],
    ) -> Result<(), D::Error> {
        Ok(())
    }
}

/// The one length check every backend shares: no argument of a dispatch may assert more native elements, from the
/// offset it is bound at, than the buffer bound to it holds ([`Device::buffer_elems`]), because a kernel trusts the
/// length it is published. Arguments are numbered as the device sees them, the inputs then the output. `starts` is
/// each argument's offset in native elements ([`Offset::elems`](crate::engine::program::Offset::elems)), in the same order.
fn check_arg_lengths<D: Device>(
    device: &D,
    inputs: &[Arg<'_, D>],
    output: &Arg<'_, D>,
    starts: impl Iterator<Item = usize>,
) -> Result<(), DispatchError> {
    for (arg, (bound, start)) in inputs
        .iter()
        .chain(std::iter::once(output))
        .zip(starts)
        .enumerate()
    {
        let capacity = device.buffer_elems(bound.buffer);
        if start.saturating_add(bound.elems) > capacity {
            return Err(DispatchError::ArgExceedsBuffer {
                arg,
                offset: bound.offset,
                elems: bound.elems,
                capacity,
            });
        }
    }
    Ok(())
}

impl<D: Device> Execution<D> {
    /// Walk one stage into the device: the acquire of every shared home the stage binds, every dispatch,
    /// the state commit, then the publish of every shared home it wrote. Each dispatch's asserted
    /// lengths are checked against the buffers bound to them first ([`check_arg_lengths`]), so no device
    /// is handed a length its buffer cannot hold.
    fn walk(
        device: &mut D,
        kernels: &[D::Kernel],
        stage: &StageRun<D>,
        buffers: (&[D::Buffer], &[D::Buffer]),
        held: &Held<'_, D>,
    ) -> Result<(), ExecError> {
        let (locals, arena) = buffers;
        let at = |loc| resolve::<D>(loc, locals, arena, held);
        let on_device = device_error(device.backend_name());
        for &home in &stage.acquires {
            device
                .acquire(&held.state[home].buffer)
                .map_err(&on_device)?;
        }
        let mut next_inline = 0;
        for (step_idx, step) in stage.steps.iter().enumerate() {
            while let Some(inline) = stage.inline_commits.get(next_inline)
                && inline.at_step == step_idx
            {
                let commit = inline.commit;
                device
                    .copy(at(commit.src), commit.src_offset, at(commit.dst))
                    .map_err(&on_device)?;
                next_inline += 1;
            }
            let arg = |bound: &Bound| Arg {
                buffer: at(bound.loc),
                offset: bound.offset.bytes,
                elems: bound.elems,
            };
            let inputs: Vec<Arg<'_, D>> = step.inputs.iter().map(arg).collect();
            let output = arg(&step.output);
            let starts = step
                .inputs
                .iter()
                .chain(std::iter::once(&step.output))
                .map(|bound| bound.offset.elems);
            check_arg_lengths(device, &inputs, &output, starts)?;
            device
                .dispatch(DeviceDispatch {
                    kernel: &kernels[step.kernel],
                    inputs: &inputs,
                    output,
                    launch: step.launch,
                    work: step.work,
                })
                .map_err(&on_device)?;
        }
        while let Some(inline) = stage.inline_commits.get(next_inline) {
            let commit = inline.commit;
            device
                .copy(at(commit.src), commit.src_offset, at(commit.dst))
                .map_err(&on_device)?;
            next_inline += 1;
        }
        // The two-phase commit: the primary output is snapshotted now, after every
        // dispatch has computed its final value but before any commit copy overwrites the buffer it
        // aliases; the commits themselves run as a simultaneous assignment immediately after.
        if let Some(preserve) = stage.preserve_output {
            device
                .copy(at(stage.output), 0, at(preserve))
                .map_err(&on_device)?;
        }
        for commit in &stage.commits {
            device
                .copy(at(commit.src), commit.src_offset, at(commit.dst))
                .map_err(&on_device)?;
        }
        for &home in &stage.publishes {
            device
                .publish(&held.state[home].buffer)
                .map_err(&on_device)?;
        }
        Ok(())
    }

    /// Run `entry`'s transaction (begin, walk, finish) as one scoped unit: on any failure, abort
    /// exactly once (core review CR30). The walk records and executes nothing, so no failure here
    /// leaves the executable in need of a reset.
    pub(in crate::engine) fn run_transaction(
        &mut self,
        executables: &mut Executables<D>,
        kernels: &[D::Kernel],
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
        seams: &mut dyn StageSeams<D>,
    ) -> Result<D::Recording, ExecError> {
        let _span = tracing::debug_span!(
            "engine.record",
            ?exe,
            entry = entry.raw(),
            stage = stage_idx,
        )
        .entered();
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let error = device_error(label);
        if let Err(e) = self.device.begin() {
            self.abort_after_failure(executables, exe, false);
            return Err(error(e));
        }
        let device = &mut self.device;
        // CR30: an unknown handle after a successful `begin` still leaves an
        // open recording, so it must abort the same way a walk/finish failure does, not bypass
        // `abort_after_failure` through an early `?`.
        let loaded = match executables.get(exe) {
            Ok(loaded) => loaded,
            Err(unknown) => {
                self.abort_after_failure(executables, exe, false);
                return Err(unknown.into());
            }
        };
        let held = Held::of(loaded);
        let e = match loaded.entries.get(entry) {
            Ok(e) => e,
            Err(unknown) => {
                self.abort_after_failure(executables, exe, false);
                return Err(unknown.into());
            }
        };
        let stage = &e.stages[stage_idx];
        let buffers = (e.locals.as_slice(), e.arena.as_slice());
        if let Err(walk_err) = Self::walk(device, kernels, stage, buffers, &held) {
            self.abort_after_failure(executables, exe, false);
            return Err(walk_err);
        }
        let outgoing: Vec<Outgoing<'_, D>> = e
            .outgoing
            .iter()
            .filter(|out| out.stage == stage_idx)
            .map(|out| Outgoing {
                transfer_id: out.transfer_id,
                buffer: resolve::<D>(out.loc, buffers.0, buffers.1, &held),
                bytes: out.bytes,
            })
            .collect();
        // The seams run inside the one transaction: a failure aborts it exactly as a failed dispatch
        // does, and the recording the walk makes is the only one the stage has.
        if let Err(seam_err) = seams.after_walk(device, &outgoing) {
            self.abort_after_failure(executables, exe, false);
            return Err(error(seam_err));
        }
        match self.device.finish() {
            Ok(recording) => Ok(recording),
            Err(finish_err) => {
                self.abort_after_failure(executables, exe, false);
                Err(error(finish_err))
            }
        }
    }

    /// Call `Device::abort` exactly once; poison the engine if it fails, and mark the executable
    /// `NeedsReset` when the failed transaction may have mutated state (core review CR30). The caller
    /// answers with the error that failed the step, so the abort's own error is logged here: it can be the
    /// only report of what the device did.
    pub(super) fn abort_after_failure(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        may_have_mutated_state: bool,
    ) {
        if let Err(error) = self.device.abort() {
            tracing::error!(
                %error,
                "the device could not abort a failed step, so the engine is poisoned"
            );
            self.poisoned = true;
        }
        if may_have_mutated_state {
            executables.mark_needs_reset(exe);
        }
    }

    /// Record every stage of `entry` that is not recorded yet; see [`Self::enqueue`] for the contract.
    pub(in crate::engine) fn record_if_needed(
        &mut self,
        executables: &mut Executables<D>,
        kernels: &[D::Kernel],
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<(), ExecError> {
        let stage_count = {
            let e = executables.entry(exe, entry)?;
            if e.stages.iter().any(|stage| stage.recording.is_some()) {
                0
            } else {
                e.stages.len()
            }
        };
        if stage_count > 0 {
            let mut recorded = Vec::with_capacity(stage_count);
            for stage_idx in 0..stage_count {
                recorded.push(self.run_transaction(
                    executables,
                    kernels,
                    exe,
                    entry,
                    stage_idx,
                    &mut NoSeams,
                )?);
            }
            executables.publish_recordings(exe, entry, recorded)?;
        }
        Ok(())
    }
}
