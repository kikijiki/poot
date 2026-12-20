//! Lowering a stage's equations to the dispatches its recording walks: regions, views, scratch and the
//! kernel of each dispatch.

use crate::binder::LocalBuffer;
use crate::device::{Device, LaunchKind};
use crate::engine::alloc::allocate_native;
use crate::engine::device_error;
use crate::engine::load::EntryLoader;
use crate::engine::load::arena::{OutLocArgs, StageArena, materialized, out_loc};
use crate::engine::load::stage::{elems_of, storage_of};
use crate::engine::program::{Bound, Commit, InlineCommit, LoadedStep, Loc, Offset};
use crate::error::{DeviceLoadError, ExecError, PlanInvalid, ValueUse};
use poot_graph_ir::{Atom, Eqn, OpKind, ValueId, ValueTable};
use poot_graph_plan::{Plan, Program, Sink, Source, Target, region_member_work, value_ids};
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use std::collections::HashMap;

pub(super) struct StageSteps {
    pub(super) steps: Vec<LoadedStep>,
    pub(super) inline_commits: Vec<InlineCommit>,
}

impl<D: Device> EntryLoader<'_, D> {
    /// The dispatches and inline state-commit copies of `program`'s equations, with each computed value
    /// placed in `values` and each view's window in `offsets`.
    pub(super) fn stage_steps(
        &mut self,
        program: &Program,
        locals: &mut Vec<D::Buffer>,
        stage_arena: &mut StageArena<'_, D>,
        values: &mut ValueTable<Option<(Loc, usize)>>,
        offsets: &mut ValueTable<Offset>,
    ) -> Result<StageSteps, ExecError> {
        let g = program.graph();
        let buffer_plan = program.buffer_plan();
        // Donation: a state update written straight into its state buffer. Every backend donates
        // unconditionally when the state-commit plan says so.
        let commit_plan = program.state_commit();
        let mut inline_by_eqn: Vec<Vec<(ValueId, ValueId)>> = vec![Vec::new(); g.eqns().len()];
        for copy in &commit_plan.copies {
            if let Some(after_eqn) = copy.after_eqn {
                inline_by_eqn[after_eqn].push((copy.state_input, copy.state_output));
            }
        }
        let mut inline_commits: Vec<InlineCommit> = Vec::new();

        let max_artifact_bytes = program.limits().max_artifact_bytes;
        self.kernels.ensure_copy_kernel(self.device)?;
        // The region each equation belongs to, if any.
        let mut region_of: Vec<Option<usize>> = vec![None; g.eqns().len()];
        for (index, region) in program.regions().iter().enumerate() {
            for member in region.members() {
                region_of[member] = Some(index);
            }
        }
        // The side outputs of each multi-output region, by the region's result, in side-output order (POOT-1456):
        // the buffers its dispatch writes between its reads and its output.
        let mut side_outputs: HashMap<ValueId, Vec<(usize, ValueId)>> = HashMap::new();
        for eqn in g.eqns() {
            if let (OpKind::SideOutput { index, .. }, [Atom::Value(region)]) =
                (&eqn.op, eqn.inputs.as_slice())
            {
                side_outputs
                    .entry(*region)
                    .or_default()
                    .push((*index, eqn.out));
            }
        }
        for sides in side_outputs.values_mut() {
            sides.sort_unstable();
        }
        let mut steps = Vec::new();
        // Where a view's window starts in its root's buffer is `offsets`; the root a view reads is here. Both
        // are set where a `Plan::View` binds, carried through an alias, and zero for every value that owns
        // its buffer.
        let mut view_roots: ValueTable<Option<ValueId>> =
            ValueTable::filled(g.values().len(), None);
        for (eqn_index, (eqn, plan)) in program.planned().enumerate() {
            let operand = |values: &ValueTable<Option<(Loc, usize)>>,
                           v: ValueId|
             -> Result<(Loc, usize), ExecError> {
                Ok(materialized(values, v, ValueUse::Operand)?)
            };
            // Card 547b: each operand's own `(Loc, elems)` pair, exactly as it was recorded when
            // that value was bound or computed above - never re-derived here, so a packed-source
            // const's own uploaded word count is carried through unchanged - with the offset a view of
            // it binds at.
            let operands_with_elems = |values: &ValueTable<Option<(Loc, usize)>>,
                                       offsets: &ValueTable<Offset>,
                                       eqn: &Eqn|
             -> Result<Vec<Bound>, ExecError> {
                value_ids(eqn)
                    .into_iter()
                    .map(|v| {
                        let (loc, elems) = operand(values, v)?;
                        Ok(Bound {
                            loc,
                            offset: offsets[v],
                            elems,
                        })
                    })
                    .collect()
            };
            // A region runs as one invocation, at the position of its last equation: its other equations
            // materialize nothing here, and every value it returns is placed when its step is built.
            if let Some(region) = region_of[eqn_index].map(|region| &program.regions()[region]) {
                if eqn_index + 1 != region.members().end {
                    continue;
                }
                let (kernel, launch) = match self.device.target() {
                    Target::Npu(_) => self.kernels.region_kernel(
                        self.device,
                        program,
                        region,
                        max_artifact_bytes,
                    )?,
                    target @ Target::Gpu { .. } => {
                        return Err(DeviceLoadError::from(PlanInvalid::RegionOnGpu {
                            target: Box::new(target),
                        })
                        .into());
                    }
                };
                // The region's bindings, in the order its shape ABI declares them: what it reads, then what
                // it returns. The dispatch's `output` is the last one; the others returned ride in `inputs`
                // after the reads, and the artifact's ABI says which of the arguments the region writes.
                let mut args = Vec::with_capacity(region.reads().len() + region.writes().len());
                for &read in region.reads() {
                    args.push(Bound::whole(operand(values, read)?));
                }
                for &write in region.writes() {
                    let loc = out_loc(
                        OutLocArgs {
                            out: write,
                            storage: storage_of(program, write),
                            commit_plan,
                            buffer_plan,
                        },
                        values,
                        &*self.device,
                        stage_arena,
                    )?;
                    let placed = (loc, elems_of(program, write)?);
                    values[write] = Some(placed);
                    args.push(Bound::whole(placed));
                }
                let output = args.pop().ok_or_else(|| {
                    DeviceLoadError::from(PlanInvalid::RegionReturnsNothing {
                        first: region.members().start,
                        end: region.members().end,
                    })
                })?;
                let work = region
                    .members()
                    .map(|member| region_member_work(g, &g.eqns()[member]))
                    .sum();
                let members = region.members();
                steps.push(LoadedStep {
                    kernel,
                    inputs: args,
                    output,
                    launch,
                    work,
                    kind_name: "region",
                    label: format!("region[{}..{}]", members.start, members.end),
                });
            } else {
                match plan {
                    Plan::Alias(source) => {
                        values[eqn.out] = Some(operand(values, *source)?);
                        offsets[eqn.out] = offsets[*source];
                        view_roots[eqn.out] = view_roots[*source];
                    }
                    Plan::View {
                        src,
                        bound,
                        strides,
                        offset,
                    } => {
                        // The plan's layout is over the root's buffer from its first element, whatever chain of views
                        // led here: bind the root, not the value the view was cut from.
                        let root = view_roots[*src].unwrap_or(*src);
                        let (loc, root_elems) = operand(values, root)?;
                        let at = view_offset(storage_of(program, root), root_elems, *bound)?;
                        // A reader of layouts indexes the root up to the end of its buffer; a dense view with no
                        // residual offset is read like a materialized value of its own length.
                        let shape = &g.aval(eqn.out).shape;
                        let elems =
                            if *offset == 0 && poot_graph_plan::is_dense_view(strides, shape) {
                                elems_of(program, eqn.out)?
                            } else {
                                root_elems - at.elems
                            };
                        values[eqn.out] = Some((loc, elems));
                        offsets[eqn.out] = at;
                        view_roots[eqn.out] = Some(root);
                    }
                    // `package` puts every node of a graph artifact in the program's one region, and the
                    // walk above handled it.
                    Plan::Graph => {
                        return Err(DeviceLoadError::from(PlanInvalid::GraphNodeOutsideRegion {
                            eqn: eqn.out,
                        })
                        .into());
                    }
                    // The region's dispatch placed this buffer and writes it.
                    Plan::SideOutput { .. } => {
                        materialized(values, eqn.out, ValueUse::SideOutput)?;
                    }
                    Plan::Dispatches(dispatches) => {
                        let output_loc = out_loc(
                            OutLocArgs {
                                out: eqn.out,
                                storage: storage_of(program, eqn.out),
                                commit_plan,
                                buffer_plan,
                            },
                            values,
                            &*self.device,
                            stage_arena,
                        )?;
                        let output = (output_loc, elems_of(program, eqn.out)?);
                        let operands = operands_with_elems(values, offsets, eqn)?;
                        // A multi-output region's side outputs: placed here, where its dispatch writes them, and named by
                        // their projections after it (POOT-1456).
                        let mut sides = Vec::new();
                        for &(_, side) in side_outputs.get(&eqn.out).into_iter().flatten() {
                            let loc = out_loc(
                                OutLocArgs {
                                    out: side,
                                    storage: storage_of(program, side),
                                    commit_plan,
                                    buffer_plan,
                                },
                                values,
                                &*self.device,
                                stage_arena,
                            )?;
                            let placed = (loc, elems_of(program, side)?);
                            values[side] = Some(placed);
                            sides.push(Bound::whole(placed));
                        }
                        // A scratch buffer is an arena slot of this equation's own index, bound through the view
                        // of its slot as its declared storage; its element count is the declared one, never the
                        // slot's capacity (the slot is shared with other layers' scratch and values).
                        let mut scratch = Vec::with_capacity(dispatches.scratch().len());
                        for (index, decl) in dispatches.scratch().iter().enumerate() {
                            let id = poot_graph_plan::ScratchId::new(index as u32);
                            let slot =
                                buffer_plan.scratch_slot(eqn_index, id).ok_or_else(|| {
                                    DeviceLoadError::from(PlanInvalid::NoArenaSlot {
                                        eqn: eqn.out,
                                        what: Sink::Scratch(id),
                                    })
                                })?;
                            let loc = stage_arena.bind(self.device, slot, decl.storage())?;
                            scratch.push((loc, decl.elems()));
                        }
                        let scratch_of =
                            |id: poot_graph_plan::ScratchId| -> Result<(Loc, usize), ExecError> {
                                scratch.get(id.index() as usize).copied().ok_or_else(|| {
                                    DeviceLoadError::from(PlanInvalid::UndeclaredScratch {
                                        eqn: eqn.out,
                                        scratch: id,
                                    })
                                    .into()
                                })
                            };
                        for dispatch in dispatches.iter() {
                            let (body, launch) = (dispatch.body(), dispatch.launch());
                            let (kernel, launch_kind) = match self.device.target() {
                                Target::Gpu { .. } => (
                                    self.kernels.kernel(
                                        self.device,
                                        dispatch.key(),
                                        body,
                                        max_artifact_bytes,
                                    )?,
                                    LaunchKind::Grid {
                                        threads: launch.grid,
                                        workgroup: body.workgroup_size,
                                    },
                                ),
                                // `package` puts every dispatching equation of an NPU program in a region, and
                                // the walk above handled those.
                                target @ Target::Npu(_) => {
                                    return Err(DeviceLoadError::from(PlanInvalid::KernelsOnNpu {
                                        target: Box::new(target),
                                    })
                                    .into());
                                }
                            };
                            let binding = dispatch.binding();
                            let output = Bound::whole(match binding.write() {
                                Sink::Out => output,
                                Sink::Scratch(id) => scratch_of(id)?,
                            });
                            let mut inputs = Vec::with_capacity(binding.reads().len() + 1);
                            for source in binding.reads() {
                                inputs.push(match *source {
                                    Source::Operand(operand) => {
                                        *operands.get(operand).ok_or_else(|| {
                                            DeviceLoadError::from(PlanInvalid::UnboundOperand {
                                                eqn: eqn.out,
                                                operand,
                                            })
                                        })?
                                    }
                                    Source::Scratch(id) => Bound::whole(scratch_of(id)?),
                                });
                            }
                            if !launch.meta.is_empty() {
                                let meta_loc = self.meta_buffer(&launch.meta, locals)?;
                                inputs.push(Bound::whole((meta_loc, launch.meta.len())));
                            }
                            // The side writes ride after the reads and the metadata, before the output, as the kernel
                            // declares them.
                            if binding.side_writes() > 0 {
                                if binding.side_writes() != sides.len() {
                                    return Err(DeviceLoadError::from(
                                        PlanInvalid::SideOutputCount {
                                            eqn: eqn.out,
                                            written: binding.side_writes(),
                                            projected: sides.len(),
                                        },
                                    )
                                    .into());
                                }
                                inputs.extend(sides.iter().copied());
                            }
                            steps.push(LoadedStep {
                                kernel,
                                inputs,
                                output,
                                launch: launch_kind,
                                work: dispatch.work(),
                                kind_name: eqn.op.kind_name(),
                                label: dispatch.label().to_string(),
                            });
                        }
                        values[eqn.out] = Some(output);
                    }
                }
            }
            for &(state_input, state_output) in &inline_by_eqn[eqn_index] {
                let dst = values[state_input].expect("state bound").0;
                let src = materialized(values, state_output, ValueUse::StateOutput)?.0;
                if src != dst {
                    inline_commits.push(InlineCommit {
                        at_step: steps.len(),
                        commit: Commit {
                            src,
                            src_offset: offsets[state_output].bytes,
                            dst,
                        },
                    });
                }
            }
        }
        Ok(StageSteps {
            steps,
            inline_commits,
        })
    }

    fn meta_buffer(&mut self, meta: &[u32], locals: &mut Vec<D::Buffer>) -> Result<Loc, ExecError> {
        let label = self.device.backend_name();
        let storage = BufferStorage::dense(
            poot_target::ElementKind::I32,
            poot_target::LogicalDType::RawBytes,
        );
        // Not [`allocate`]: a meta buffer's "elements" are already native words (the plan's own
        // dims/length metadata), never a logical value `device_elems` lane-encodes.
        let elems = meta.len().max(1);
        let buffer = allocate_native(
            self.device,
            "plan metadata",
            BufferRole::Meta,
            storage,
            elems,
        )?;
        crate::device::write_slice(self.device, &buffer, 0, bytemuck::cast_slice(meta))
            .map_err(device_error(label))?;
        Ok(Loc::Local(LocalBuffer::push(locals, buffer)))
    }
}

/// A plan's `bound` (bytes into a view's root, [`poot_graph_plan::Plan::View`]) as an [`Offset`]: the bytes, and the
/// same position in native elements of the root's `storage`. A bound that is not a whole number of those elements, or
/// lies past the root's `root_elems`, is refused.
fn view_offset(
    storage: BufferStorage,
    root_elems: usize,
    bound: u64,
) -> Result<Offset, DeviceLoadError> {
    let element_bytes = storage.element().byte_width();
    let outside = || DeviceLoadError::ViewOutsideRoot {
        bound,
        element_bytes,
        root_elems,
    };
    let width = element_bytes as u64;
    if !bound.is_multiple_of(width) {
        return Err(outside());
    }
    let elems = usize::try_from(bound / width).map_err(|_| outside())?;
    if elems > root_elems {
        return Err(outside());
    }
    Ok(Offset {
        bytes: bound,
        elems,
    })
}
