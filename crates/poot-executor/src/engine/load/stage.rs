//! Loading one stage: its inputs, its dispatches, then what the step does after them - state commits,
//! exports to other stages, the output and the validation sources.

use crate::binder::LocalBuffer;
use crate::device::Device;
use crate::engine::alloc::{allocate, element_count};
use crate::engine::load::arena::{StageArena, materialized};
use crate::engine::load::steps::StageSteps;
use crate::engine::load::{EntryBuild, EntryLoader, EntryPart, OutputLoad};
use crate::engine::program::{Commit, Loc, Offset, OutgoingLoad, StageRun, ValidationLoad};
use crate::error::{DeviceLoadError, ExecError, TargetMismatch, UnsupportedProgram, ValueUse};
use poot_graph_ir::{ValueId, ValueTable};
use poot_graph_plan::Program;
use poot_graph_plan::staged::StageId;
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use poot_tensor::DType;

/// The planned lane of value `id`.
pub(super) fn storage_of(program: &Program, id: ValueId) -> BufferStorage {
    program.storage().storage(id).buffer_storage()
}

/// Card 547b: every locally-computed value's dispatch length is derived from
/// its own declared shape - never the bound buffer's capacity (an arena slot's buffer is
/// sized to its largest occupant, which may exceed this value's own need). A graph input
/// (state, const, slot) instead carries the exact elems its own allocation used (alongside each
/// input's `Loc`): a packed-source const's uploaded word count is not a
/// function of its declared `TensorType` alone, so this formula must never be applied to one.
pub(super) fn elems_of(program: &Program, id: ValueId) -> Result<usize, ExecError> {
    Ok(element_count(
        storage_of(program, id),
        &program.graph().aval(id).shape,
    )?)
}

impl<D: Device> EntryLoader<'_, D> {
    pub(super) fn load_stage(
        &mut self,
        stage: StageId,
        program: &Program,
        part: &EntryPart<'_>,
        build: &mut EntryBuild<D>,
    ) -> Result<(), ExecError> {
        let device_target = self.device.target();
        if *program.target() != device_target {
            return Err(DeviceLoadError::from(TargetMismatch::Program {
                program: Box::new(*program.target()),
                device: Box::new(device_target),
            })
            .into());
        }
        let g = program.graph();
        let mut values: ValueTable<Option<(Loc, usize)>> =
            ValueTable::filled(g.values().len(), None);
        self.stage_inputs(stage, program, part, build, &mut values)?;

        let EntryBuild {
            locals,
            arena_slots,
            arena,
            arena_views,
            arena_plan,
            exported,
            export_lanes,
            stages,
            validations,
            output: entry_output,
            outgoing,
            ..
        } = &mut *build;
        // Card 547b: one buffer per arena slot of the program's buffer plan (`Program::buffer_plan`) - never
        // one buffer per computed value. `load_entry` allocated the entry's shared buffers (POOT-1433); this
        // stage's slots live in the ones `arena_plan` assigned them.
        let mut stage_arena = StageArena {
            slots: arena_slots,
            stage_buffers: arena_plan.stage_buffers(stages.len()),
            views: arena,
            made: arena_views,
        };
        let mut offsets: ValueTable<Offset> =
            ValueTable::filled(g.values().len(), Offset::default());
        let StageSteps {
            steps,
            inline_commits,
        } = self.stage_steps(program, locals, &mut stage_arena, &mut values, &mut offsets)?;
        let commit_plan = program.state_commit();
        let inline_committed: std::collections::HashSet<ValueId> = commit_plan
            .copies
            .iter()
            .filter(|copy| copy.after_eqn.is_some())
            .map(|copy| copy.state_input)
            .collect();

        // The epilogue state commit: every non-identity edge neither donated at its producer nor
        // committed inline once its state input died is an explicit copy after the step's dispatches.
        // `preserve_output` snapshots the primary output first when it aliases a destination the
        // epilogue copies would otherwise overwrite before it is read.
        let mut commits = Vec::new();
        for (state_input, state_output) in g.state() {
            if inline_committed.contains(&state_input) {
                continue;
            }
            let dst = values[state_input].expect("state bound").0;
            let src = materialized(&values, state_output, ValueUse::StateOutput)?.0;
            if src == dst {
                continue;
            }
            commits.push(Commit {
                src,
                src_offset: offsets[state_output].bytes,
                dst,
            });
        }

        // Exports: the buffer each boundary value lives in, handed to the stages that read it. The
        // buffer plan gave every export root a slot of its own, so no later equation reuses it.
        // `compile_staged` refuses a boundary that views carried state; the check here is the
        // invariant for a program assembled some other way.
        if let Some((id, state)) = program.export_aliasing_state() {
            return Err(DeviceLoadError::BoundaryAliasesState { id, state }.into());
        }
        for export in g.exports() {
            let placed = values[export.value]
                .ok_or(DeviceLoadError::ExportUnmaterialized { id: export.id })?;
            exported.insert(export.id, placed);
            export_lanes.insert(export.id, storage_of(program, export.value));
            for transfer in part
                .transfers
                .iter()
                .filter(|transfer| transfer.from == stage && transfer.id == export.id)
            {
                outgoing.push(OutgoingLoad {
                    transfer_id: transfer.transfer_id,
                    stage: stages.len(),
                    loc: placed.0,
                    bytes: usize::try_from(transfer.bytes).map_err(|_| {
                        DeviceLoadError::from(UnsupportedProgram::TransferTooLarge {
                            bytes: transfer.bytes,
                        })
                    })?,
                });
            }
        }

        let output = materialized(&values, g.result(), ValueUse::Output)?.0;
        let preserve_output = if commit_plan.preserve_output {
            let (buf, _bytes, _elems) = allocate(
                self.device,
                &format!("stage {stage:?} preserved output"),
                BufferRole::Output,
                storage_of(program, g.result()),
                &g.aval(g.result()).shape,
            )?;
            Some(Loc::Local(LocalBuffer::push(locals, buf)))
        } else {
            None
        };
        let output_bytes =
            elems_of(program, g.result())? * storage_of(program, g.result()).element().byte_width();
        let output_host = host_dtype(storage_of(program, g.result()))
            .map(|dtype| (dtype, g.aval(g.result()).shape.clone()));

        let validation_layout = program.validation().layout.clone();
        let mut validation_sources = Vec::new();
        for source in &program.validation().sources {
            let loc = materialized(&values, source.value, ValueUse::ValidationSource)?.0;
            validation_sources.push((loc, source.lane_count));
        }

        // The shared homes the stage binds, acquired by its recording, and those among them whose next
        // value is not the value it read, published by it.
        let mut acquires = Vec::new();
        let mut publishes = Vec::new();
        for (state_input, state_output) in g.state() {
            if let Some((Loc::State(index), _)) = values[state_input]
                && self.loaded.state[index].shared
            {
                acquires.push(index);
                if state_output != state_input {
                    publishes.push(index);
                }
            }
        }

        stages.push(StageRun {
            id: stage,
            recording: None,
            recordings: 0,
            replays: 0,
            steps,
            inline_commits,
            acquires,
            publishes,
            commits,
            output,
            preserve_output,
        });
        validations.push(ValidationLoad {
            layout: validation_layout,
            sources: validation_sources,
        });
        // The last stage loaded is the final one: its output is the entry's.
        *entry_output = Some(OutputLoad {
            loc: preserve_output.unwrap_or(output),
            bytes: output_bytes,
            host: output_host,
        });
        Ok(())
    }
}

/// The host dtype of a dense, natural-width output lane (`F32`, `I32`, `BF16`, `F16`); `None` for a
/// packed or mirrored lane, whose bytes are not a tensor of the declared dtype.
fn host_dtype(storage: BufferStorage) -> Option<DType> {
    [
        (BufferStorage::f32(), DType::F32),
        (BufferStorage::i32(), DType::I32),
        (BufferStorage::bf16(), DType::BF16),
        (BufferStorage::f16(), DType::F16),
    ]
    .into_iter()
    .find_map(|(lane, dtype)| (lane == storage).then_some(dtype))
}
