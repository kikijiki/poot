//! A context's stream, and the count of the places in the driver's launch queue that its commands take (POOT-1707,
//! POOT-1728).
//!
//! The CUDA driver takes a limited number of commands from a stream. A call that adds one past that depth waits
//! inside the driver for the device to finish earlier ones, and nothing says that it waited. The runtime never
//! waits to keep a stream short of that depth. It counts the places its commands take since the stream was last
//! proven drained, and while more than [`QUEUED_PLACE_BOUND`] are counted it says it cannot tell what its calls
//! have blocked ([`crate::PtxContext::blocked_time`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cudarc::driver::{DriverError, sys};

#[cfg(not(test))]
use super::driver::CudaDriver;
use super::driver::driver_handle;

/// The most places counted on a stream at which no call is taken to have waited inside the driver: one short of the
/// depth at which the next call waits.
///
/// A place is what one command takes in the queue of a stream; the driver documents no depth. Measured on an RTX 2000
/// Ada (`sm_89`) and an RTX A4000 (`sm_86`) under driver 595.112.07 (CUDA 13.2), with the stream held by a kernel
/// that waits for the host and items of one kind put on it until a call was held, the same on both:
///
/// - The first call to wait came when a call would have ended it at 1022 places: 1021 items stood behind the held
///   kernel. A kernel launch outside a graph, an event record, a device-to-device copy on one GPU, a pinned
///   host-to-device copy and a memory set take one place each. A wait for an event takes none, completed or
///   pending, though poot counts one for each wait it enqueues (an over-count, which only produces more unknowns).
///   A kernel with sixteen parameters takes one. Assumed, not measured: that a peer (cross-device) copy takes no
///   more than the copies that were probed here.
/// - A graph of only kernels and copies takes one place for its launch, however many nodes it holds (up to 600
///   kernels and 300 copies measured): such a graph was held only when 1021 launches stood behind the held kernel.
/// - A graph that holds an event record or memory set node enqueues per node: one place for every node that is not a
///   copy, measured exact at 2, 3, 5, 9, 17 and 33 non-copy nodes: the launches that stood behind the held kernel
///   were 510, 340, 204, 113, 60, 15, 3 and 1 for a graph of one kernel beside 1, 2, 4, 8, 16, 64, 256 and 600
///   event record nodes, and 340, 113, 30, 7 and 1 for poot's timed capture of 1, 4, 16, 64 and 300 dispatches.
///   Such a graph that also holds copies takes one place more: poot's timed recording of 8 dispatches with commit
///   copies (8 kernels, 9 records, 8 copies, so 17 non-copy nodes) was held on its 57th launch, 18 places a
///   launch; its timed replay, with the two event records around it, on its 52nd, 20 places. The extra place is
///   per launch, not per copy: the eight copies stood as eight isolated nodes and still added one place together
///   (a place per copy would have held the graph on its 41st launch, not the 57th).
/// - Streams do not share the queue: two streams each took 1021 items, and three streams of kernel launches took
///   1021 each (totals of 2042 and 3063). One case was not exact: three streams taking event records round robin
///   were held at 2623 to 2629 items in total, about 876 each. poot drives one stream per context.
///
/// The bound is 1021 because a call whose count ends at 1022 has crossed the measured depth: with the count equal to
/// what the driver queues, no call it states a figure for has waited. A queue that reaches 1021 is not yet one the
/// driver held; the call that would end it at 1022 is held, and the device states nothing for that call. The bound
/// holds a decode step's recording: without device timing the recording is one place, whatever its layers. With
/// device timing each launch carries a mark, so the first step after the load of a 28-layer recording of 17
/// launches a layer queues 966 places: the graph's 953, the two records around the replay, the step's input write
/// (a copy and its record), the allocations' zeroing memset and the load's unwaited ring slots, which is
/// 2 + 2 + 1 + 8 = thirteen places beside the graph. At 18 launches a layer the same step measured 1022, one
/// over, and stated nothing. A recording whose first step queues past this (a 36-layer timed decode step: its
/// 1297 graph nodes and the same 13 places, 1310) is stated as unknown: the driver could have held a launch that
/// large, and some do hold it (a launch of a 600-dispatch timed recording, 1203 places, waited 21.8 ms of its
/// 144.9 ms run on an RTX 2000 Ada).
pub const QUEUED_PLACE_BOUND: u64 = 1021;

/// The places one launch of the graph with `nodes` takes in the queue. A graph that holds no event record and no
/// memory set node is enqueued as one item: one place, however many kernels and copies it holds (measured to 600
/// kernels and 300 copies). A graph that holds a record or memory set node enqueues per node: one place for each
/// node that is not a copy (measured exact at 2, 3, 5, 9, 17 and 33 non-copy nodes), plus one place more when the
/// graph also holds a copy. That extra place is per launch, not per copy: the measured graph held eight copies and
/// cost 18, one above its 17 non-copy nodes, where a place per copy would cost 25 and be held 16 launches sooner.
/// Of the kinds a capture never produces, none were measured, and each is counted as one: a count that over gives
/// up a statement of the host cost.
pub(crate) fn launch_places(nodes: &[sys::CUgraphNodeType]) -> u64 {
    use sys::CUgraphNodeType::{
        CU_GRAPH_NODE_TYPE_EVENT_RECORD, CU_GRAPH_NODE_TYPE_MEMCPY, CU_GRAPH_NODE_TYPE_MEMSET,
    };
    let syncs = nodes.iter().any(|kind| {
        matches!(
            kind,
            CU_GRAPH_NODE_TYPE_EVENT_RECORD | CU_GRAPH_NODE_TYPE_MEMSET
        )
    });
    if !syncs {
        return 1;
    }
    let copies = nodes
        .iter()
        .any(|kind| matches!(kind, CU_GRAPH_NODE_TYPE_MEMCPY));
    let non_copy = nodes
        .iter()
        .filter(|kind| !matches!(kind, CU_GRAPH_NODE_TYPE_MEMCPY))
        .count() as u64;
    // The graph's copies add one place together (measured at eight isolated copies), not one each.
    non_copy + copies as u64
}

/// How many places had been counted on a stream at a moment: a stand-in for "everything put on the stream so far".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamMark(u64);

/// A context's stream. The handle is given out by what a call does with it, so that every command put on the
/// stream is counted.
pub(crate) struct CommandStream {
    handle: sys::CUstream,
    /// The places put on the stream since it was created. At least as many as the driver has been handed while one
    /// thread drives the stream, as the engine does: a call is counted before the driver gets it.
    counted: AtomicU64,
    /// The places proven finished: all that were counted by this total have left the driver's queue. It only rises.
    /// A synchronize proves everything counted when it began; an event the stream recorded proves everything
    /// counted when it was recorded, which a host wait for that event proves finished
    /// ([`CommandStream::finished_through`]). A synchronize on a second thread (a graph handed to one) could count
    /// a place the driver has not got yet as finished.
    finished: AtomicU64,
}

impl CommandStream {
    pub(crate) fn new(handle: sys::CUstream) -> Self {
        Self {
            handle,
            counted: AtomicU64::new(0),
            finished: AtomicU64::new(0),
        }
    }

    /// The handle for a call that puts `places` on the stream now.
    pub(crate) fn enqueue(&self, places: u64) -> sys::CUstream {
        self.counted.fetch_add(places, Ordering::Relaxed);
        self.handle
    }

    /// Everything counted so far. Take it just after counting an event record: the event then completes only once
    /// every place up to the mark has finished.
    pub(crate) fn mark(&self) -> StreamMark {
        StreamMark(self.counted.load(Ordering::Relaxed))
    }

    /// The handle for a call that puts nothing on the stream: opening or closing a capture, recording into an
    /// open one, synchronizing the stream, destroying it.
    pub(crate) fn handle(&self) -> sys::CUstream {
        self.handle
    }

    /// Everything up to `mark` is finished: the host has waited for an event recorded at it.
    pub(crate) fn finished_through(&self, mark: StreamMark) {
        self.finished.fetch_max(mark.0, Ordering::Relaxed);
    }

    /// Wait for everything on the stream, and take what it held out of the count. The stream's context must be
    /// current.
    pub(crate) fn synchronize(
        &self,
        driver: driver_handle::DriverRef<'_>,
    ) -> Result<(), DriverError> {
        let held = self.mark();
        driver.synchronize_stream(self.handle)?;
        self.finished_through(held);
        Ok(())
    }

    /// The places counted and not proven finished.
    fn queued(&self) -> u64 {
        // `finished` is read first: it never passes `counted`, which only rises, so the difference cannot wrap.
        let finished = self.finished.load(Ordering::Relaxed);
        self.counted.load(Ordering::Relaxed) - finished
    }

    /// See [`crate::PtxContext::blocked_time`].
    pub(crate) fn blocked_time(&self) -> Option<Duration> {
        (self.queued() <= QUEUED_PLACE_BOUND).then_some(Duration::ZERO)
    }
}
