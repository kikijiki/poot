//! The homes of a planned residency on one engine's device (ADR-0118 decision 4): each is allocated,
//! and where two devices address one it is exported by one and imported by the others, when the
//! executable is loaded. So every home exists, zeroed, before any entry is added and before any host
//! write, and a state a later entry declares is the allocation those writes reached.

use crate::ExecutableId;
use crate::device::{Device, SharedMemory};
use crate::engine::Engine;
use crate::engine::alloc::{allocate, element_count};
use crate::engine::program::StateBuffer;
use crate::error::{ExecError, HomeError};
use poot_graph_plan::multi_device::{Home, StateHomes};
use poot_runtime_common::BufferRole;
use poot_target::ShareMechanism;

impl<D: Device> Engine<D> {
    /// Allocate `home` of `state`, zeroed, as a carried state of `exe` on this engine's device.
    pub(crate) fn allocate_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
    ) -> Result<(), ExecError> {
        let loaded = self.executables.get_mut(exe)?;
        let storage = home.stored.storage;
        let (buffer, bytes, elems) = allocate(
            self.execution.device_mut(),
            &state.name,
            BufferRole::State,
            storage,
            &home.stored.aval.shape,
        )?;
        loaded.state.push(StateBuffer {
            name: state.name.clone(),
            aval: home.stored.aval.clone(),
            role: state.role,
            range: state.range,
            storage,
            bytes,
            elems,
            buffer,
            shared: false,
        });
        Ok(())
    }

    /// A handle to the home of state `name` this engine allocated, through `mechanism`, for another
    /// device to import. The home is shared from here on: its recordings acquire and publish it.
    pub(crate) fn export_home(
        &mut self,
        exe: ExecutableId,
        name: &str,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ExecError> {
        let device = self.id;
        let loaded = self.executables.get_mut(exe)?;
        let state = loaded
            .state
            .iter_mut()
            .find(|state| state.name == name)
            .expect("a home is allocated before it is exported");
        let memory = self
            .execution
            .device_mut()
            .export(&state.buffer, mechanism)
            .map_err(|source| HomeError::Share {
                state: name.to_string(),
                device,
                source,
            })?;
        let need = state.bytes as u64;
        if memory.mechanism() != mechanism || memory.bytes() < need {
            return Err(HomeError::Handle {
                state: name.to_string(),
                device,
                mechanism,
                need,
                got: (memory.mechanism(), memory.bytes()),
            }
            .into());
        }
        state.shared = true;
        Ok(memory)
    }

    /// Import `memory`, the handle another engine exported for `home` of `state`, as a carried state of
    /// `exe` on this engine's device. Nothing is allocated.
    pub(crate) fn import_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
        memory: &SharedMemory,
    ) -> Result<(), ExecError> {
        let device = self.id;
        let loaded = self.executables.get_mut(exe)?;
        let storage = home.stored.storage;
        let elems = element_count(storage, &home.stored.aval.shape)?.max(1);
        let buffer = self
            .execution
            .device_mut()
            .import(memory, storage, elems)
            .map_err(|source| HomeError::Share {
                state: state.name.clone(),
                device,
                source,
            })?;
        loaded.state.push(StateBuffer {
            name: state.name.clone(),
            aval: home.stored.aval.clone(),
            role: state.role,
            range: state.range,
            storage,
            bytes: elems * storage.element().byte_width(),
            elems,
            buffer,
            shared: true,
        });
        Ok(())
    }
}
