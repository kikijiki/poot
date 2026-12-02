//! Placing a stage's graph inputs: carried state, weights, computed constants, hosted rows, pool tables,
//! stage boundaries and the slots the host writes.

use crate::binder::{self, BoundSlot, LocalBuffer};
use crate::device::Device;
use crate::engine::alloc::{allocate, allocate_native};
use crate::engine::device_error;
use crate::engine::load::stage::{elems_of, storage_of};
use crate::engine::load::{EntryBuild, EntryLoader, EntryPart};
use crate::engine::program::{Held, HostedSlot, ImportBuffer, Loaded, Loc, StateBuffer, resolve};
use crate::engine::residency::{ConstUpload, NewUploads, WeightResidency};
use crate::error::{
    BindError, DeviceLoadError, ExecError, PlanInvalid, StateSchema, UnsupportedProgram,
};
use poot_graph_ir::{Graph, Slot, StateRole, Storage, TensorType, ValueId, ValueTable};
use poot_graph_plan::staged::StageId;
use poot_graph_plan::{HOSTED_ROWS, Program};
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use std::collections::{HashMap, HashSet};

/// Where each const of `g` that is one chunk of a stacked group lies in the group.
fn const_chunks(g: &Graph) -> Result<HashMap<ValueId, binder::Chunk>, DeviceLoadError> {
    binder::chunks(g.inputs().iter().filter_map(|&id| {
        let meta = g.meta(id);
        (meta.storage == Storage::Const)
            .then(|| Some((id, meta.weight()?, meta.aval.shape.as_slice())))
            .flatten()
    }))
}

/// The bytes a load would newly allocate of what executables and entries share, on one device.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SharedBytes {
    /// Weight uploads no executable of the engine holds yet.
    pub(crate) weights: u64,
    /// Carried states the executable does not hold yet: none where its homes are allocated.
    pub(crate) state: u64,
}

/// [`SharedBytes`] of loading `part` into `loaded`, each upload and state counted once: what the walk
/// of [`EntryLoader::stage_inputs`] would allocate for the part's consts and states.
pub(in crate::engine) fn new_shared_bytes<D: Device>(
    loaded: &Loaded<D>,
    residency: &WeightResidency<D>,
    part: &EntryPart<'_>,
) -> Result<SharedBytes, ExecError> {
    let mut uploads = NewUploads::default();
    let mut states = HashSet::new();
    let mut state_bytes = 0u64;
    for &(_, program) in &part.stages {
        let g = program.graph();
        let chunks = const_chunks(g)?;
        for &id in g.inputs() {
            let meta = g.meta(id);
            let storage = storage_of(program, id);
            let named = || {
                meta.name()
                    .ok_or(DeviceLoadError::UnnamedConst { value: id })
            };
            match meta.storage {
                Storage::Const => {
                    let name = named()?;
                    let request = ConstUpload {
                        value: id,
                        name: &name,
                        meta,
                        chunk: chunks.get(&id),
                        storage,
                    };
                    residency.count_new(&loaded.binder, request, &mut uploads)?;
                }
                Storage::State => {
                    let name = named()?.into_owned();
                    let held = loaded.state.iter().any(|state| state.name == name);
                    if !held && states.insert(name) {
                        let elems = elems_of(program, id)?.max(1) as u64;
                        let width = storage.element().byte_width() as u64;
                        state_bytes = state_bytes.saturating_add(elems.saturating_mul(width));
                    }
                }
                Storage::Computed(_) | Storage::Slot(_) | Storage::Device => {}
            }
        }
    }
    Ok(SharedBytes {
        weights: uploads.bytes,
        state: state_bytes,
    })
}

impl<D: Device> EntryLoader<'_, D> {
    /// Place every input of `program`'s graph in the entry's buffers, allocating or sharing what the
    /// earlier stages of the entry have not, and record where each is in `values`.
    pub(super) fn stage_inputs(
        &mut self,
        stage: StageId,
        program: &Program,
        part: &EntryPart<'_>,
        build: &mut EntryBuild<D>,
        values: &mut ValueTable<Option<(Loc, usize)>>,
    ) -> Result<(), ExecError> {
        let EntryBuild {
            locals,
            arena,
            slots,
            hosted_slots,
            exported,
            pooled,
            imports,
            ..
        } = build;
        let links = part.links;
        let g = program.graph();
        let label = self.device.backend_name();

        macro_rules! push_local {
            ($name:expr, $role:expr, $storage:expr, $shape:expr) => {{
                let (buffer, _bytes, elems) =
                    allocate(self.device, $name, $role, $storage, $shape)?;
                (Loc::Local(LocalBuffer::push(locals, buffer)), elems)
            }};
        }

        let chunks = const_chunks(g)?;
        for &id in g.inputs() {
            let meta = g.meta(id);
            let storage = storage_of(program, id);
            let (loc, elems) = match meta.storage {
                Storage::State => {
                    let name = meta
                        .name()
                        .ok_or(DeviceLoadError::UnnamedConst { value: id })?
                        .into_owned();
                    let role = g
                        .state_role(id)
                        .expect("a validated graph gives every state input a role");
                    let (idx, elems) =
                        self.state_buffer(name, meta.aval.clone(), role, meta.range(), storage)?;
                    (Loc::State(idx), elems)
                }
                Storage::Const => {
                    let name = meta
                        .name()
                        .ok_or(DeviceLoadError::UnnamedConst { value: id })?;
                    let (idx, elems) = self.weight_buffer(ConstUpload {
                        value: id,
                        name: &name,
                        meta,
                        chunk: chunks.get(&id),
                        storage,
                    })?;
                    (Loc::Weight(idx), elems)
                }
                Storage::Computed(computed) => {
                    let tensor = computed.tensor().map_err(|error| {
                        DeviceLoadError::from(PlanInvalid::ComputedConstant(error))
                    })?;
                    let dtype = tensor.dtype();
                    let bytes: Vec<u8> = match (tensor.as_f32(), tensor.as_i32()) {
                        (Some(words), _) => words.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        (_, Some(words)) => words.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        (None, None) => {
                            unreachable!("a computed constant materializes as F32 or I32")
                        }
                    };
                    if !crate::lanes::lane_holds_host(dtype, storage) {
                        return Err(DeviceLoadError::WeightFormat {
                            name: format!("computed {id}"),
                            stored: format!("{dtype:?}"),
                            planned: storage,
                        }
                        .into());
                    }
                    let (loc, elems) = push_local!(
                        &format!("computed constant {id}"),
                        BufferRole::Input,
                        storage,
                        &meta.aval.shape
                    );
                    crate::device::write_slice(
                        self.device,
                        resolve::<D>(loc, locals, arena, &Held::none()),
                        0,
                        &bytes,
                    )
                    .map_err(device_error(label))?;
                    (loc, elems)
                }
                Storage::Slot(Slot::Owned(role)) if role == HOSTED_ROWS => {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(DeviceLoadError::UnkeyedSlot { value: id })?;
                    if let Some(shared) = hosted_slots.iter().find(|slot| slot.key == key) {
                        // Another stage of the entry reads the same rows: one buffer.
                        (Loc::Local(shared.buffer), shared.elems)
                    } else {
                        // The program's site names the carrier the host copies the rows from.
                        let source = part
                            .hosted
                            .iter()
                            .flat_map(|site| &site.rows)
                            .find(|rows| rows.slot == key)
                            .map(|rows| rows.source.as_str())
                            .ok_or_else(|| DeviceLoadError::HostedUndeclared {
                                key: key.clone(),
                            })?;
                        let table = self
                            .loaded
                            .binder
                            .hosted_table(id, source, &meta.aval, storage)?;
                        self.loaded.binder.release_hosted(&table);
                        let name = format!("hosted rows {source}");
                        let (buffer, elems, storage) = match table.packed_words(&meta.aval) {
                            // A packed carrier is `u32` words whatever the slot's declared I8 type.
                            Some(words) => {
                                let buffer = allocate_native(
                                    self.device,
                                    &name,
                                    BufferRole::Input,
                                    BufferStorage::i32(),
                                    words,
                                )?;
                                (
                                    LocalBuffer::push(locals, buffer),
                                    words,
                                    BufferStorage::i32(),
                                )
                            }
                            None => {
                                let (buffer, _bytes, elems) = allocate(
                                    self.device,
                                    &name,
                                    BufferRole::Input,
                                    storage,
                                    &meta.aval.shape,
                                )?;
                                (LocalBuffer::push(locals, buffer), elems, storage)
                            }
                        };
                        hosted_slots.push(HostedSlot {
                            key,
                            table,
                            storage,
                            buffer,
                            elems,
                        });
                        (Loc::Local(buffer), elems)
                    }
                }
                Storage::Slot(Slot::Owned(role))
                    if role == poot_graph_plan::EXPERT_POOL
                        || role == poot_graph_plan::EXPERT_POOL_MAP =>
                {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(DeviceLoadError::UnkeyedSlot { value: id })?;
                    let &index = pooled
                        .get(&key)
                        .ok_or(DeviceLoadError::PoolUndeclared { key })?;
                    (Loc::Resident(index), self.loaded.resident[index].elems)
                }
                Storage::Slot(_) => {
                    let key = meta
                        .slot_key()
                        .cloned()
                        .ok_or(DeviceLoadError::UnkeyedSlot { value: id })?;
                    if let Some(link) = links
                        .iter()
                        .find(|link| link.to == stage && link.id.slot_key() == key)
                    {
                        // A boundary: the producing stage's buffer, bound with no copy.
                        *exported
                            .get(&link.id)
                            .ok_or(DeviceLoadError::BoundaryUnresolved { id: link.id, stage })?
                    } else if let Some(transfer) = part
                        .transfers
                        .iter()
                        .find(|transfer| transfer.to == stage && transfer.id.slot_key() == key)
                    {
                        // A boundary produced on another device: a buffer of this device the
                        // transfer's row writes, in the storage both sides agreed on.
                        if transfer.storage != storage || transfer.aval != meta.aval {
                            return Err(DeviceLoadError::SlotConflict { key }.into());
                        }
                        let (loc, elems) = push_local!(
                            &format!("import {key:?}"),
                            BufferRole::Staging,
                            storage,
                            &meta.aval.shape
                        );
                        let Loc::Local(buffer) = loc else {
                            unreachable!("push_local! always returns Loc::Local")
                        };
                        imports.push(ImportBuffer {
                            transfer_id: transfer.transfer_id,
                            buffer,
                        });
                        (loc, elems)
                    } else if let Some(shared) = slots.iter().find(|slot| slot.key == key) {
                        // The same slot declared by an earlier stage: one host-written buffer.
                        if shared.aval != meta.aval
                            || shared.storage != storage
                            || shared.range != meta.range()
                        {
                            return Err(DeviceLoadError::SlotConflict { key }.into());
                        }
                        (Loc::Local(shared.buffer), elems_of(program, id)?)
                    } else {
                        let (loc, elems) = push_local!(
                            &format!("input slot {key:?}"),
                            BufferRole::Input,
                            storage,
                            &meta.aval.shape
                        );
                        let Loc::Local(buffer) = loc else {
                            unreachable!("push_local! always returns Loc::Local")
                        };
                        slots.push(BoundSlot {
                            key,
                            aval: meta.aval.clone(),
                            storage,
                            buffer,
                            range: meta.range(),
                        });
                        (loc, elems)
                    }
                }
                Storage::Device => {
                    return Err(
                        DeviceLoadError::from(UnsupportedProgram::DeviceStorageInput { value: id })
                            .into(),
                    );
                }
            };
            values[id] = Some((loc, elems));
        }
        Ok(())
    }

    /// The executable's state buffer for (name, aval, role, storage), allocated zeroed on first
    /// declaration. The same name with another aval, role or storage is a typed refusal
    /// ([`BindError::StateSchema`]): the role decides how the buffer is reset and rolled back. Returns `(index, elems)`: a state buffer is never arena-shared, so
    /// `elems` is always this buffer's exact native device-element count (Card 547b).
    fn state_buffer(
        &mut self,
        name: String,
        aval: TensorType,
        role: StateRole,
        range: Option<poot_graph_ir::IndexRange>,
        storage: BufferStorage,
    ) -> Result<(usize, usize), ExecError> {
        if let Some((index, existing)) = self
            .loaded
            .state
            .iter()
            .enumerate()
            .find(|(_, s)| s.name == name)
        {
            let expected = StateSchema {
                aval: existing.aval.clone(),
                role: existing.role,
                storage: existing.storage,
            };
            let got = StateSchema {
                aval,
                role,
                storage,
            };
            if expected != got {
                return Err(BindError::StateSchema {
                    name,
                    expected: Box::new(expected),
                    got: Box::new(got),
                }
                .into());
            }
            return Ok((index, existing.elems));
        }
        let (buffer, bytes, elems) =
            allocate(self.device, &name, BufferRole::State, storage, &aval.shape)?;
        let state = &mut self.loaded.state;
        state.push(StateBuffer {
            name,
            aval,
            role,
            range,
            storage,
            bytes,
            elems,
            buffer,
            shared: false,
        });
        Ok((state.len() - 1, elems))
    }

    /// The executable's reference to the upload of the const `request` names ([`WeightResidency::upload`](crate::engine::residency::WeightResidency::upload)),
    /// as `(index, elems)` in [`Loaded::weights`](crate::engine::program::Loaded::weights).
    fn weight_buffer(&mut self, request: ConstUpload<'_>) -> Result<(usize, usize), ExecError> {
        let resident = self
            .residency
            .upload(self.device, &self.loaded.binder, request)?;
        let elems = resident.elems;
        self.loaded.weights.push(resident);
        Ok((self.loaded.weights.len() - 1, elems))
    }
}
