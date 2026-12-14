use std::cell::RefCell;
use std::sync::Arc;

use cudarc::driver::sys;

use super::buffer::PtxBuffer;
#[cfg(not(test))]
use super::driver::CudaDriver;
use super::error::PtxError;
use super::owner::{OwnerCounters, PtxOwner};

/// An instantiated, replayable CUDA graph (the captured dispatch sequence). [`PtxGraphExec::launch`] re-issues
/// the recorded sequence with one host call (`cuGraphLaunch`, G3c). Replays use the device addresses recorded
/// at capture, so refresh per-token scalar slots in place (via [`PtxContext::update_f32`]) before each launch.
///
/// The graph owns a handle to every buffer a captured dispatch referenced, so no replay can reach freed device
/// memory: dropping the caller's handles leaves the allocations alive until the graph drops.
///
/// [`PtxContext::update_f32`]: crate::PtxContext::update_f32
pub struct PtxGraphExec {
    pub(crate) exec: sys::CUgraphExec,
    pub(crate) graph: sys::CUgraph,
    pub(crate) owner: Arc<PtxOwner>,
    /// The places one launch takes in the stream's queue ([`crate::stream::launch_places`]).
    pub(crate) places: u64,
    /// Released after `Drop` destroys the graph that records their addresses.
    #[expect(
        dead_code,
        reason = "owned so every captured buffer outlives the graph that records its address"
    )]
    captured: Vec<PtxBuffer>,
    /// The events a device-timed capture recorded between its dispatches ([`CaptureRetention::mark`]): the
    /// one at the start of the capture, then one after each dispatch. Empty for an untimed capture. Shared
    /// with the [`PtxSpan`] of every launch, so a span read after the graph dropped still names live events.
    pub(crate) marks: Vec<Arc<PtxEvent>>,
}

// SAFETY: `owner` is `Send + Sync` (see its doc) and `captured` is `Vec<PtxBuffer>`, `Send`
// automatically now that `PtxBuffer` is `Arc`-backed. `exec`/`graph` are plain graph addresses;
// every method that touches them (`launch`, `synchronize`, `Drop`) scopes `owner`'s context
// current on the calling thread first, so moving a `PtxGraphExec` to another thread (R471-010) is
// sound the same way moving a `PtxContext` is (see the crate doc).
unsafe impl Send for PtxGraphExec {}

impl PtxGraphExec {
    /// Replay the captured graph on its stream with a single host call. The originating context is current only
    /// for this call; the calling thread's prior state is restored. Does not sync.
    pub fn launch(&self) -> Result<(), PtxError> {
        self.owner.with_current(|driver| {
            driver.launch_graph(self.exec, self.owner.stream.enqueue(self.places))
        })?;
        OwnerCounters::bump(&self.owner.counters.graph_launches);
        Ok(())
    }

    /// Wait for this graph's originating stream. Usable even when the graph outlives its `PtxContext` handle
    /// (the graph retains the stream and primary context). Like [`Self::launch`], it scopes the originating
    /// context and restores the prior thread state.
    pub fn synchronize(&self) -> Result<(), PtxError> {
        self.owner
            .with_current(|driver| self.owner.stream.synchronize(driver))
    }
}

impl Drop for PtxGraphExec {
    fn drop(&mut self) {
        if let Ok(_guard) = self.owner.current_guard() {
            if !self.exec.is_null() {
                self.owner.driver.destroy_graph_exec(self.exec);
            }
            if !self.graph.is_null() {
                self.owner.driver.destroy_graph(self.graph);
            }
        }
    }
}

pub(crate) struct GraphConstruction {
    pub(crate) graph: sys::CUgraph,
    pub(crate) exec: sys::CUgraphExec,
    pub(crate) owner: Arc<PtxOwner>,
    captured: Vec<PtxBuffer>,
}

impl GraphConstruction {
    pub(crate) fn finish(mut self, places: u64) -> PtxGraphExec {
        let graph = std::mem::replace(&mut self.graph, std::ptr::null_mut());
        let exec = std::mem::replace(&mut self.exec, std::ptr::null_mut());
        PtxGraphExec {
            exec,
            graph,
            owner: Arc::clone(&self.owner),
            places,
            captured: std::mem::take(&mut self.captured),
            marks: Vec::new(),
        }
    }
}

impl Drop for GraphConstruction {
    fn drop(&mut self) {
        if self.exec.is_null() && self.graph.is_null() {
            return;
        }
        if let Ok(_guard) = self.owner.current_guard() {
            if !self.exec.is_null() {
                self.owner.driver.destroy_graph_exec(self.exec);
            }
            if !self.graph.is_null() {
                self.owner.driver.destroy_graph(self.graph);
            }
        }
    }
}

/// Instantiate `graph`, handing it the buffers its capture referenced (see [`CaptureRetention`]).
/// `instantiate` returns the places one launch of the graph takes in a stream's queue ([`PtxGraphExec::places`]).
pub(crate) fn instantiate_graph(
    owner: Arc<PtxOwner>,
    graph: sys::CUgraph,
    captured: Vec<PtxBuffer>,
    instantiate: impl FnOnce(&mut sys::CUgraphExec) -> Result<u64, PtxError>,
) -> Result<PtxGraphExec, PtxError> {
    let mut construction = GraphConstruction {
        graph,
        exec: std::ptr::null_mut(),
        owner,
        captured,
    };
    let places = instantiate(&mut construction.exec)?;
    OwnerCounters::bump(&construction.owner.counters.graph_instantiations);
    Ok(construction.finish(places))
}

/// What an open stream capture has recorded device addresses of. A captured graph replays those raw
/// addresses, so every dispatch or copy recorded during the capture retains its buffers, and
/// `end_capture` moves them into the [`PtxGraphExec`]. `None` means no capture is open.
#[derive(Default)]
pub(crate) struct CaptureRetention {
    buffers: RefCell<Option<Vec<PtxBuffer>>>,
    marks: RefCell<Vec<Arc<PtxEvent>>>,
}

impl CaptureRetention {
    /// Start recording; called once the driver has opened the capture.
    pub(crate) fn begin(&self) {
        *self.buffers.borrow_mut() = Some(Vec::new());
        self.marks.borrow_mut().clear();
    }

    pub(crate) fn is_open(&self) -> bool {
        self.buffers.borrow().is_some()
    }

    /// Keep `event`, recorded on the capturing stream, as the next mark of the graph being captured.
    pub(crate) fn mark(&self, event: PtxEvent) {
        self.marks.borrow_mut().push(Arc::new(event));
    }

    /// The marks the capture recorded, in capture order.
    pub(crate) fn take_marks(&self) -> Vec<Arc<PtxEvent>> {
        std::mem::take(&mut *self.marks.borrow_mut())
    }

    /// Keep `buffer` alive for the graph being captured. A no-op when no capture is open.
    pub(crate) fn retain(&self, buffer: &PtxBuffer) {
        if let Some(retained) = self.buffers.borrow_mut().as_mut() {
            retained.push(buffer.clone());
        }
    }

    /// Stop recording and return what the capture retained.
    pub(crate) fn finish(&self) -> Vec<PtxBuffer> {
        self.buffers.borrow_mut().take().unwrap_or_default()
    }
}

pub(crate) struct ModuleConstruction {
    module: sys::CUmodule,
    owner: Arc<PtxOwner>,
}

impl ModuleConstruction {
    pub(crate) fn new(module: sys::CUmodule, owner: Arc<PtxOwner>) -> Self {
        Self { module, owner }
    }

    pub(crate) fn finish(mut self) {
        let module = std::mem::replace(&mut self.module, std::ptr::null_mut());
        self.owner
            .modules
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(module);
        OwnerCounters::bump(&self.owner.counters.modules);
    }
}

impl Drop for ModuleConstruction {
    fn drop(&mut self) {
        if !self.module.is_null()
            && let Ok(_guard) = self.owner.current_guard()
        {
            self.owner.driver.unload_module(self.module);
        }
    }
}

pub(crate) struct PtxEvent {
    pub(crate) event: sys::CUevent,
    pub(crate) owner: Arc<PtxOwner>,
}

// SAFETY: `event` is a plain driver handle (an address, never dereferenced by Rust) and `owner` is
// `Send + Sync` (see its doc). CUDA events are usable from any thread (record and wait name the event
// by handle and take the stream's own context), and `Drop` scopes the owning context current first.
unsafe impl Send for PtxEvent {}
// SAFETY: as above; no method of `PtxEvent` mutates anything, so a shared reference is a copy of the handle.
unsafe impl Sync for PtxEvent {}

impl PtxEvent {
    pub(crate) fn new(event: sys::CUevent, owner: Arc<PtxOwner>) -> Self {
        OwnerCounters::bump(&owner.counters.events);
        Self { event, owner }
    }
}

/// A CUDA event that orders work between two streams, possibly on two devices: one context records it
/// after the graph it just launched ([`crate::PtxContext::record_sync_event`]) and another's stream waits
/// on it before the graph it launches next ([`crate::PtxContext::wait_sync_event`]). Both calls are
/// stream-ordered at the host call, so a wait always names the record the host enqueued before it. It
/// belongs to the context that created it.
#[derive(Clone)]
pub struct PtxSyncEvent {
    pub(crate) event: Arc<PtxEvent>,
}

impl Drop for PtxEvent {
    fn drop(&mut self) {
        if !self.event.is_null()
            && let Ok(_guard) = self.owner.current_guard()
        {
            self.owner.driver.destroy_event(self.event);
        }
    }
}

/// A device-timed span around one [`PtxGraphExec`] launch (Card 552 SC-006), returned by
/// [`crate::PtxContext::launch_timed`]: two owned CUDA events, read by
/// [`crate::PtxContext::spans_elapsed`]. Opaque to callers outside this crate; it exists only to be
/// handed back to `spans_elapsed`.
pub struct PtxSpan {
    pub(crate) start: PtxEvent,
    pub(crate) stop: PtxEvent,
    /// The launched graph's dispatch marks ([`PtxGraphExec::marks`]); empty when it was captured untimed.
    pub(crate) marks: Vec<Arc<PtxEvent>>,
}

pub(crate) fn create_event_pair(
    owner: Arc<PtxOwner>,
    mut create: impl FnMut() -> Result<sys::CUevent, PtxError>,
) -> Result<(PtxEvent, PtxEvent), PtxError> {
    let start = PtxEvent::new(create()?, Arc::clone(&owner));
    let stop = PtxEvent::new(create()?, owner);
    Ok((start, stop))
}
