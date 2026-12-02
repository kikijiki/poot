//! One device of a coordinator behind the object-safe [`Part`]: the engine that drives it, whatever the
//! device's type. Everything typed by the device - its buffers, recordings and events - stays behind
//! this trait; what the coordinator holds of them it holds type-erased and hands back to a part of the
//! same kind. The one blanket implementation is [`Engine`]'s.

use std::any::Any;
use std::time::Duration;

use poot_graph_ir::SlotKey;
use poot_graph_plan::multi_device::{Home, StateHomes};
use poot_graph_plan::staged::TransferId;
use poot_graph_plan::{CompileLimits, DeviceFacts, Target};
use poot_profile::ReplayTiming;
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot};
use poot_target::{MemoryTopology, ShareMechanism};

use crate::device::{
    Device, DeviceTime, MemoryBound, NativeCounters, Peering, SharedMemory, SupportBound,
};
use crate::engine::{Engine, EntryPart, Outgoing, SharedBytes, StageSeams, device_error};
use crate::error::ExecError;
use crate::{EntryId, ExecutableId, Executor, OutputSource, StepInputs};

/// A device's own error, behind the part.
pub(super) type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// A peer copy out of a stage being recorded: the transfer, and the consuming part, of the producer's
/// kind, with its entry, whose import buffer the copy writes.
pub(super) struct PeerSend<'a> {
    pub(super) transfer_id: TransferId,
    pub(super) peer: &'a dyn Part,
    pub(super) exe: ExecutableId,
    pub(super) entry: EntryId,
}

/// What a coordinator asks of one of its devices' engines, beyond the executor contract the engine
/// implements for its own device.
pub(super) trait Part: Executor + OutputSource {
    /// The part as its own type: two parts are of one kind exactly when these have one type.
    fn as_any(&self) -> &dyn Any;

    fn backend_name(&self) -> &'static str;
    fn target(&self) -> Target;
    fn memory_topology(&self) -> MemoryTopology;
    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)>;
    fn memory_bound(&self) -> MemoryBound;
    fn host_free_memory_bytes(&self) -> Option<u64>;
    fn measures_device_time(&self) -> bool;
    fn device_time(&self) -> DeviceTime;
    fn plan_for(&mut self, facts: DeviceFacts);
    fn device_facts(&self, limits: CompileLimits) -> DeviceFacts;

    /// Whether the device's kind has collectives ([`Device::peering`]).
    fn has_collectives(&self) -> bool;
    /// The collectives runtime's counters; all zero for a kind without collectives, which creates no
    /// event and counts no native graph.
    fn native_counters(&self) -> NativeCounters;
    /// The bound of each native object of the kind's collectives; zero for a kind without them.
    fn support_bound(&self) -> SupportBound;
    /// Open the peer route to `peer`, a part of this part's kind with collectives.
    fn open_route(&mut self, peer: &dyn Part) -> Result<(), BoxError>;
    /// A new event of the kind's collectives.
    fn create_event(&mut self) -> Result<Box<dyn Any>, ExecError>;
    /// Record `event`, one a part of this kind created, between replays of `exe`.
    fn record_event(&mut self, exe: ExecutableId, event: &dyn Any) -> Result<(), ExecError>;
    /// Wait for `event` between replays of `exe`.
    fn wait_event(&mut self, exe: ExecutableId, event: &dyn Any) -> Result<(), ExecError>;

    fn new_shared_bytes(
        &self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<SharedBytes, ExecError>;
    fn allocate_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
    ) -> Result<(), ExecError>;
    fn export_home(
        &mut self,
        exe: ExecutableId,
        name: &str,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ExecError>;
    fn import_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
        memory: &SharedMemory,
    ) -> Result<(), ExecError>;

    fn add_part(&mut self, exe: ExecutableId, part: &EntryPart<'_>) -> Result<EntryId, ExecError>;
    /// Whether the entry has the buffer transfer `transfer_id` delivers into.
    fn check_import(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
    ) -> Result<(), ExecError>;
    fn takes_input(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        key: &SlotKey,
    ) -> Result<bool, ExecError>;
    fn bind_inputs(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
    ) -> Result<(), ExecError>;
    fn stage_dispatches(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<usize, ExecError>;
    fn stage_dispatch_names(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<Vec<(&'static str, String)>, ExecError>;
    /// Record a stage as one transaction that ends in `sends`, and hand the recording back
    /// unpublished.
    fn record_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
        sends: &[PeerSend<'_>],
    ) -> Result<Box<dyn Any>, ExecError>;
    /// Publish recordings this part made, one per stage of the entry, in stage order.
    fn publish_recordings(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        recordings: Vec<Box<dyn Any>>,
    ) -> Result<(), ExecError>;
    fn begin_replays(&mut self, exe: ExecutableId) -> Result<(), ExecError>;
    fn replay_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<ReplayTiming, ExecError>;
    fn count_replay(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError>;
    /// [`Engine::host_wait`]: the wait, and the host time it took.
    fn host_wait(&mut self, exe: ExecutableId) -> Result<Duration, ExecError>;
    fn read_export(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        out: &mut [u8],
    ) -> Result<(), ExecError>;
    fn write_import(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        bytes: &[u8],
    ) -> Result<(), ExecError>;
    fn check_state_write(
        &self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError>;
    fn complete_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError>;
    fn quiesce(&mut self) -> Result<(), ExecError>;
    fn require_reset(&mut self, exe: ExecutableId);
    fn is_poisoned(&self) -> bool;
}

/// `part` as an engine of kind `D`: what a peer route, admitted only between two parts of one kind,
/// finds its consumer by.
fn engine_of<D: Device + 'static>(part: &dyn Part) -> &Engine<D> {
    part.as_any()
        .downcast_ref()
        .expect("a peer route is admitted only between two parts of one kind")
}

/// The collectives of `D`, for an operation the coordinator asks only of a kind it admitted a peer
/// route between.
fn collectives_of<D: Device>() -> Peering<D> {
    D::peering().expect("a peer route is admitted only between devices with collectives")
}

/// The copies recorded after one stage's walk: each outgoing value into its consumer's import buffer.
struct PeerCopies<'a, D: Device> {
    copies: Vec<(TransferId, &'a D::Buffer)>,
}

impl<D: Device> StageSeams<D> for PeerCopies<'_, D> {
    fn after_walk(&mut self, device: &mut D, outgoing: &[Outgoing<'_, D>]) -> Result<(), D::Error> {
        for &(transfer_id, destination) in &self.copies {
            let source = outgoing
                .iter()
                .find(|out| out.transfer_id == transfer_id)
                .expect("the engine loaded an outgoing value for every transfer of the stage");
            (collectives_of::<D>().peer_copy)(device, source.buffer, destination, source.bytes)?;
        }
        Ok(())
    }
}

impl<D: Device + 'static> Part for Engine<D> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn backend_name(&self) -> &'static str {
        self.device().backend_name()
    }

    fn target(&self) -> Target {
        self.device().target()
    }

    fn memory_topology(&self) -> MemoryTopology {
        self.device().memory_topology()
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.device().memory()
    }

    fn memory_bound(&self) -> MemoryBound {
        self.device().memory_bound()
    }

    fn host_free_memory_bytes(&self) -> Option<u64> {
        self.device().host_free_memory_bytes()
    }

    fn measures_device_time(&self) -> bool {
        self.device().measures_device_time()
    }

    fn device_time(&self) -> DeviceTime {
        self.device().device_time()
    }

    fn plan_for(&mut self, facts: DeviceFacts) {
        Engine::plan_for(self, facts);
    }

    fn device_facts(&self, limits: CompileLimits) -> DeviceFacts {
        Engine::device_facts(self, limits)
    }

    fn has_collectives(&self) -> bool {
        D::peering().is_some()
    }

    fn native_counters(&self) -> NativeCounters {
        D::peering().map_or_else(NativeCounters::default, |peering| {
            (peering.native_counters)(self.device())
        })
    }

    fn support_bound(&self) -> SupportBound {
        D::peering().map_or_else(SupportBound::default, |peering| {
            (peering.support_bound)(self.device())
        })
    }

    fn open_route(&mut self, peer: &dyn Part) -> Result<(), BoxError> {
        let peer = engine_of::<D>(peer);
        (collectives_of::<D>().open_route)(self.device_mut(), peer.device())
            .map_err(|error| Box::new(error) as BoxError)
    }

    fn create_event(&mut self) -> Result<Box<dyn Any>, ExecError> {
        let backend = self.device().backend_name();
        (collectives_of::<D>().create_event)(self.device_mut()).map_err(device_error(backend))
    }

    fn record_event(&mut self, exe: ExecutableId, event: &dyn Any) -> Result<(), ExecError> {
        let record = collectives_of::<D>().record_event;
        self.between_replays(exe, |device| record(device, event))
    }

    fn wait_event(&mut self, exe: ExecutableId, event: &dyn Any) -> Result<(), ExecError> {
        let wait = collectives_of::<D>().wait_event;
        self.between_replays(exe, |device| wait(device, event))
    }

    fn new_shared_bytes(
        &self,
        exe: ExecutableId,
        part: &EntryPart<'_>,
    ) -> Result<SharedBytes, ExecError> {
        Engine::new_shared_bytes(self, exe, part)
    }

    fn allocate_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
    ) -> Result<(), ExecError> {
        Engine::allocate_home(self, exe, state, home)
    }

    fn export_home(
        &mut self,
        exe: ExecutableId,
        name: &str,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ExecError> {
        Engine::export_home(self, exe, name, mechanism)
    }

    fn import_home(
        &mut self,
        exe: ExecutableId,
        state: &StateHomes,
        home: &Home,
        memory: &SharedMemory,
    ) -> Result<(), ExecError> {
        Engine::import_home(self, exe, state, home, memory)
    }

    fn add_part(&mut self, exe: ExecutableId, part: &EntryPart<'_>) -> Result<EntryId, ExecError> {
        Engine::add_part(self, exe, part)
    }

    fn check_import(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
    ) -> Result<(), ExecError> {
        self.import_buffer(exe, entry, transfer_id).map(drop)
    }

    fn takes_input(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        key: &SlotKey,
    ) -> Result<bool, ExecError> {
        Engine::takes_input(self, exe, entry, key)
    }

    fn bind_inputs(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
    ) -> Result<(), ExecError> {
        Engine::bind_inputs(self, exe, entry, inputs)
    }

    fn stage_dispatches(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<usize, ExecError> {
        Engine::stage_dispatches(self, exe, entry, stage_idx)
    }

    fn stage_dispatch_names(
        &self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<Vec<(&'static str, String)>, ExecError> {
        Engine::stage_dispatch_names(self, exe, entry, stage_idx)
    }

    fn record_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
        sends: &[PeerSend<'_>],
    ) -> Result<Box<dyn Any>, ExecError> {
        let copies = sends
            .iter()
            .map(|send| {
                let destination = engine_of::<D>(send.peer).import_buffer(
                    send.exe,
                    send.entry,
                    send.transfer_id,
                )?;
                Ok((send.transfer_id, destination))
            })
            .collect::<Result<_, ExecError>>()?;
        let mut seams = PeerCopies::<D> { copies };
        let recording = Engine::record_stage(self, exe, entry, stage_idx, &mut seams)?;
        Ok(Box::new(recording))
    }

    fn publish_recordings(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        recordings: Vec<Box<dyn Any>>,
    ) -> Result<(), ExecError> {
        let recordings = recordings
            .into_iter()
            .map(|recording| {
                *recording
                    .downcast::<D::Recording>()
                    .unwrap_or_else(|_| unreachable!("a part publishes its own recordings"))
            })
            .collect();
        Engine::publish_recordings(self, exe, entry, recordings)
    }

    fn begin_replays(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        Engine::begin_replays(self, exe)
    }

    fn replay_stage(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        stage_idx: usize,
    ) -> Result<ReplayTiming, ExecError> {
        Engine::replay_stage(self, exe, entry, stage_idx)
    }

    fn count_replay(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        Engine::count_replay(self, exe, entry)
    }

    fn host_wait(&mut self, exe: ExecutableId) -> Result<Duration, ExecError> {
        Engine::host_wait(self, exe)
    }

    fn read_export(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        out: &mut [u8],
    ) -> Result<(), ExecError> {
        Engine::read_export(self, exe, entry, transfer_id, out)
    }

    fn write_import(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        transfer_id: TransferId,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        Engine::write_import(self, exe, entry, transfer_id, bytes)
    }

    fn check_state_write(
        &self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        Engine::check_state_write(self, exe, name, row, from, values)
    }

    fn complete_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        Engine::complete_entry(self, exe, entry)
    }

    fn quiesce(&mut self) -> Result<(), ExecError> {
        Engine::quiesce(self)
    }

    fn require_reset(&mut self, exe: ExecutableId) {
        Engine::require_reset(self, exe);
    }

    fn is_poisoned(&self) -> bool {
        Engine::is_poisoned(self)
    }
}
