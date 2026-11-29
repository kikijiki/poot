//! The host's access to an executable between steps: its output, and its carried state.

use crate::device::Device;
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::Execution;
use crate::engine::program::{Held, StateBuffer, resolve};
use crate::error::{BindError, DeviceLoadError, ExecError, UnsupportedProgram};
use crate::{EntryId, ExecutableId, StateScope};

impl<D: Device> Execution<D> {
    pub(in crate::engine) fn read_output(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            device, counters, ..
        } = self;
        let loaded = executables.get(exe)?;
        let e = loaded.entries.get(entry)?;
        counters.output_read_bytes += e.output_bytes as u64;
        // When the output aliases a commit destination (`preserve_output`), the commit copy has
        // already overwritten it for the next step; the snapshot taken before that copy is the
        // real answer.
        let buffer = resolve::<D>(e.output, &e.locals, &e.arena, &Held::of(loaded));
        device
            .read(buffer, &mut out[..e.output_bytes])
            .map_err(device_error(label))
    }

    pub(in crate::engine) fn reset_state(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        scope: StateScope,
    ) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let device = &mut self.device;
        let loaded = executables.get_mut(exe)?;
        match scope {
            StateScope::All => {
                for state in &loaded.state {
                    device
                        .write_with(&state.buffer, 0, state.bytes, &mut |_, out| out.fill(0))
                        .map_err(device_error(label))?;
                }
                // A resident pool is carried state too: a host that resets its own residency
                // bookkeeping with this call must not find rows it believes are gone.
                for resident in &loaded.resident {
                    device
                        .write_with(&resident.buffer, 0, resident.bytes, &mut |_, out| {
                            out.fill(0)
                        })
                        .map_err(device_error(label))?;
                }
                loaded.needs_reset = false;
            }
            StateScope::Row(row) => {
                // A value whose stale entries every reader hides by position (a KV cache, the
                // paged pool with no row axis included) needs no clearing for a new sequence:
                // zeroing it costs the capacity, not the prompt.
                let rowed = |state: &&StateBuffer<D>| !state.role.policy().stale_hidden;
                // Check every buffer before writing any: a refused reset leaves the state as it was.
                let mut rows = Vec::new();
                for state in loaded.state.iter().filter(rowed) {
                    let leading = state.aval.shape.first().copied().unwrap_or(0);
                    let bytes = state.bytes.checked_div(leading).unwrap_or(0);
                    if row >= leading || bytes * leading != state.bytes {
                        return Err(BindError::StateRow {
                            name: state.name.clone(),
                            row,
                            rows: leading,
                        }
                        .into());
                    }
                    rows.push((&state.buffer, row * bytes, bytes));
                }
                for (buffer, offset, bytes) in rows {
                    device
                        .write_with(buffer, offset, bytes, &mut |_, out| out.fill(0))
                        .map_err(device_error(label))?;
                }
                // The other rows may be mid-failure: only `All` clears `needs_reset`.
            }
        }
        Ok(())
    }

    pub(in crate::engine) fn write_state_range(
        &mut self,
        executables: &mut Executables<D>,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.check_not_poisoned()?;
        let label = self.device.backend_name();
        let Self {
            device, counters, ..
        } = self;
        let loaded = executables.get_mut(exe)?;
        let state = loaded
            .state
            .iter()
            .find(|state| state.name == name)
            .ok_or_else(|| BindError::UnknownState {
                name: name.to_string(),
            })?;
        let rows = state.aval.shape.first().copied().unwrap_or(0);
        if row >= rows {
            return Err(BindError::StateRow {
                name: name.to_string(),
                row,
                rows,
            }
            .into());
        }
        let row_elems = state.aval.numel() / rows;
        if values.dtype() != state.aval.dtype
            || from
                .checked_add(values.elems())
                .is_none_or(|end| end > row_elems)
        {
            return Err(BindError::StateRowValues {
                name: name.to_string(),
                expected: state.aval.dtype,
                row_len: row_elems,
                from,
                got: values.dtype(),
                got_len: values.elems(),
            }
            .into());
        }
        // A state that declares a range is read unchecked by a kernel that stands on it: no word outside it
        // reaches the device.
        if let Some(range) = state.range {
            let words = values
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| i32::from_le_bytes(*word));
            for (at, word) in words.enumerate() {
                if !range.contains(word) {
                    return Err(BindError::StateWordOutOfRange {
                        name: name.to_string(),
                        at,
                        word,
                        range,
                    }
                    .into());
                }
            }
        }
        if !crate::lanes::lane_holds_host(state.aval.dtype, state.storage) {
            return Err(DeviceLoadError::from(UnsupportedProgram::StateRowLane {
                name: state.name.clone(),
                storage: state.storage,
            })
            .into());
        }
        let row_bytes = state.bytes / rows;
        let elem_bytes = row_bytes / row_elems;
        if values.bytes().len() != values.elems() * elem_bytes {
            return Err(BindError::StateRow {
                name: name.to_string(),
                row,
                rows,
            }
            .into());
        }
        crate::device::write_slice(
            device,
            &state.buffer,
            row * row_bytes + from * elem_bytes,
            values.bytes(),
        )
        .map_err(device_error(label))?;
        counters.host_write_bytes += values.bytes().len() as u64;
        Ok(())
    }
}
