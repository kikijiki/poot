//! Binding a step's inputs to its entry's slots.

use crate::binder::{self};
use crate::device::Device;
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::{Execution, host_write};
use crate::engine::program::gather_hosted;
use crate::error::{BindError, ExecError};
use crate::hosted_residency::ResolvedHostedResidency;
use crate::{EntryId, ExecutableId, LateInputs, StepInputs};
use poot_graph_ir::{Slot, SlotKey};
use poot_graph_plan::IndexSource;
use poot_tensor::DType;

impl<D: Device> Execution<D> {
    /// Match each input to exactly one slot (by `SlotKey`), check shape/count/dtype, write it. A hosted
    /// gather whose ids are a step input is filled from that input, which the entry accepts for it even when
    /// hosting dropped the slot itself.
    pub(in crate::engine) fn bind(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &[SlotKey],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            device, counters, ..
        } = self;
        let loaded = executables.get_mut(exe)?;
        let e = loaded.entries.get_mut(entry)?;
        // A late slot is bound by the caller's `LateInputs` after the stages before the late point; a
        // step that also binds it here has bound it twice.
        let seen = &mut e.slot_bound;
        seen.clear();
        seen.extend(e.slots.iter().map(|slot| late.contains(&slot.key)));
        // CR30: validate every StepInput before writing any of them, so a later
        // input's refusal cannot leave an earlier input's write already on the device.
        // The step inputs a hosted gather reads its ids from: bound here as ordinary inputs when another
        // equation reads them too, and always read for the gather.
        let mut step_ids: Vec<(&SlotKey, Option<&crate::StepValue<'_>>)> = e
            .hosted
            .iter()
            .filter_map(|site| match &site.index {
                IndexSource::Step(key) => Some((key, None)),
                IndexSource::Device(_) => None,
            })
            .collect();
        for (key, value) in inputs.iter() {
            let feeds_hosted = step_ids.iter_mut().find(|(step_key, _)| *step_key == key);
            if let Some((_, taken)) = feeds_hosted
                && taken.replace(value).is_some()
            {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let feeds_hosted = step_ids.iter().any(|(step_key, _)| *step_key == key);
            let Some(index) = e.slots.iter().position(|slot| &slot.key == key) else {
                if feeds_hosted {
                    continue;
                }
                return Err(BindError::Unknown { key: key.clone() }.into());
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let slot = &e.slots[index];
            if key.role() == Slot::WriteMap {
                return Err(BindError::UncheckedWriteMap { key: key.clone() }.into());
            }
            binder::check_input(slot, value.shape, value.view)?;
        }
        for (key, map) in inputs.write_maps() {
            let Some(index) = e.slots.iter().position(|slot| &slot.key == key) else {
                return Err(BindError::Unknown { key: key.clone() }.into());
            };
            if std::mem::replace(&mut seen[index], true) {
                return Err(BindError::Duplicate { key: key.clone() }.into());
            }
            let slot = &e.slots[index];
            if key.role() != Slot::WriteMap {
                return Err(BindError::NotAWriteMap { key: key.clone() }.into());
            }
            // The map's own constructor refused a repeated or out-of-pool slot. The slot's declared range
            // is still checked: a map checked against a larger pool than the graph's must not bind.
            let words = map.as_slice();
            let shape = [words.len()];
            let view =
                poot_tensor::HostView::new(DType::I32, words.len(), bytemuck::cast_slice(words))
                    .expect("an i32 slice is a whole number of words");
            binder::check_input(slot, &shape, view)?;
        }
        if let Some(missing) = seen.iter().position(|bound| !bound) {
            return Err(BindError::Missing {
                key: e.slots[missing].key.clone(),
            }
            .into());
        }
        // ADR-0103: in `Resident` mode, check every hosted table's mapped checkpoint file once per step
        // (deduplicated per mapped file via `StoredBytes::same_region`) before any bind-time or sync-time
        // row gather of the step reads the mapping.
        if e.hosted_mode == ResolvedHostedResidency::Resident && !e.hosted_slots.is_empty() {
            loaded
                .binder
                .check_hosted_sources(e.hosted_slots.iter().map(|slot| &slot.table))?;
        }
        let (mut hosted_rows, mut hosted_bytes) = (0u64, 0u64);
        let mut hosted_writes = Vec::new();
        for site in &e.hosted {
            let IndexSource::Step(key) = &site.index else {
                continue;
            };
            let value = step_ids
                .iter()
                .find_map(|(step_key, value)| (*step_key == key).then_some(*value))
                .flatten()
                .ok_or_else(|| BindError::Missing { key: key.clone() })?;
            if value.view.dtype() != DType::I32 {
                return Err(BindError::Lane {
                    key: key.clone(),
                    expected: DType::I32,
                    got: value.view.dtype(),
                }
                .into());
            }
            let ids: Vec<i32> = value
                .view
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            if ids.len() != site.ids {
                return Err(BindError::ElementCount {
                    key: key.clone(),
                    expected: site.ids,
                    got: ids.len(),
                }
                .into());
            }
            let gathered = gather_hosted(&loaded.binder, e, site, &ids)?;
            hosted_rows += ids.len() as u64;
            hosted_bytes += gathered
                .iter()
                .map(|(_, bytes)| bytes.len() as u64)
                .sum::<u64>();
            hosted_writes.extend(gathered);
        }
        // Everything is checked and every hosted row read: write, from the caller's own bytes.
        let slot_of = |key: &SlotKey| e.slots.iter().find(|slot| &slot.key == key);
        let values = inputs
            .iter()
            .filter_map(|(key, value)| Some((slot_of(key)?, value.view.bytes())));
        let maps = inputs.write_maps().filter_map(|(key, map)| {
            Some((
                slot_of(key)?,
                bytemuck::cast_slice::<i32, u8>(map.as_slice()),
            ))
        });
        let on_device = device_error(label);
        for (slot, bytes) in values.chain(maps) {
            host_write(
                device,
                &mut counters.host_write_bytes,
                slot.buffer.of(&e.locals),
                bytes,
            )
            .map_err(&on_device)?;
        }
        for (buffer, bytes) in hosted_writes {
            host_write(
                device,
                &mut counters.host_write_bytes,
                buffer.of(&e.locals),
                &bytes,
            )
            .map_err(&on_device)?;
        }
        counters.hosted.rows += hosted_rows;
        counters.hosted.bytes += hosted_bytes;
        Ok(())
    }

    /// Ask `late` for its values and write each into its slot, validated like any bound input: every key
    /// must be a slot of the entry and the values must be exactly the keys, one each.
    pub(super) fn bind_late(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        late: &mut dyn LateInputs,
    ) -> Result<(), ExecError> {
        if late.keys().is_empty() {
            return Ok(());
        }
        let values = late.build()?;
        let keys = late.keys();
        if values.len() != keys.len() {
            return Err(BindError::LateValues {
                keys: keys.len(),
                values: values.len(),
            }
            .into());
        }
        let label = self.device.backend_name();
        let Self {
            device, counters, ..
        } = self;
        let loaded = executables.get(exe)?;
        let e = loaded.entries.get(entry)?;
        let mut writes = Vec::with_capacity(values.len());
        for (key, value) in keys.iter().zip(&values) {
            let slot = e
                .slots
                .iter()
                .find(|slot| &slot.key == key)
                .ok_or_else(|| BindError::Unknown { key: key.clone() })?;
            let bytes = binder::check_input(slot, value.shape(), value.view())?;
            writes.push((slot.buffer, bytes));
        }
        for (buffer, bytes) in writes {
            host_write(
                device,
                &mut counters.host_write_bytes,
                buffer.of(&e.locals),
                bytes,
            )
            .map_err(device_error(label))?;
        }
        Ok(())
    }
}
