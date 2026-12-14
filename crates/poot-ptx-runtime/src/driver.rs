use std::ffi::c_void;

use cudarc::driver::{DriverError, result, sys};

/// The driver calls behind every PTX handle's cleanup and graph replay, and behind what the count of a stream's
/// places it counts ([`crate::QUEUED_PLACE_BOUND`]: a capture and the kinds of its graph's nodes, memsets,
/// uploads, event records and waits), behind a trait so tests can record them with no GPU. Crate contract: each
/// handle argument is a live handle the calling [`PtxOwner`] or one of its children created and has not yet
/// destroyed, each destroy runs at most once per handle, and handle-taking calls run with the owning context
/// current.
///
/// Architectural cost note (R2-C3-010): this trait has one production impl ([`DriverCleanup`]) and one test
/// double (`MockCleanup` in `tests.rs`) that exercises CUDA context-activation restoration, device-fault
/// poisoning, stream queue accounting, and teardown without an NVIDIA GPU. In non-test builds,
/// [`driver_handle::Handle`] aliases the zero-sized [`DriverCleanup`] and [`driver_handle::DriverRef`]
/// aliases `&DriverCleanup`, eliminating `Arc` and `dyn` dispatch completely; `Arc<dyn CudaDriver>` exists
/// only under `#[cfg(test)]`.
///
/// [`PtxOwner`]: crate::owner::PtxOwner
pub(crate) trait CudaDriver: Send + Sync {
    fn get_current(&self) -> Result<Option<sys::CUcontext>, DriverError>;
    fn set_current(&self, ctx: Option<sys::CUcontext>) -> Result<(), DriverError>;
    fn free(&self, ptr: sys::CUdeviceptr);
    fn unload_module(&self, module: sys::CUmodule);
    fn destroy_stream(&self, stream: sys::CUstream);
    fn release_primary(&self, device: sys::CUdevice);
    fn destroy_event(&self, event: sys::CUevent);
    fn destroy_graph_exec(&self, exec: sys::CUgraphExec);
    fn destroy_graph(&self, graph: sys::CUgraph);
    fn launch_graph(
        &self,
        exec: sys::CUgraphExec,
        stream: sys::CUstream,
    ) -> Result<(), DriverError>;
    fn synchronize_stream(&self, stream: sys::CUstream) -> Result<(), DriverError>;
    /// Open a thread-local capture on `stream`.
    fn begin_capture(&self, stream: sys::CUstream) -> Result<(), DriverError>;
    /// Close the capture open on `stream` and return its graph.
    fn end_capture(&self, stream: sys::CUstream) -> Result<sys::CUgraph, DriverError>;
    /// Instantiate `graph` into `exec`.
    fn instantiate_graph(
        &self,
        graph: sys::CUgraph,
        exec: &mut sys::CUgraphExec,
    ) -> Result<(), DriverError>;
    /// The kind of each node `graph` holds.
    fn graph_node_types(
        &self,
        graph: sys::CUgraph,
    ) -> Result<Vec<sys::CUgraphNodeType>, DriverError>;
    /// `bytes` of uninitialized device memory.
    fn malloc(&self, bytes: usize) -> Result<sys::CUdeviceptr, DriverError>;
    /// Zero `bytes` at `ptr`, ordered on `stream`.
    ///
    /// # Safety
    /// `ptr..ptr + bytes` must be a live device allocation of the current context.
    unsafe fn memset_zero(
        &self,
        ptr: sys::CUdeviceptr,
        bytes: usize,
        stream: sys::CUstream,
    ) -> Result<(), DriverError>;
    /// `bytes` of pinned host memory, freed by [`Self::free_host`].
    fn malloc_host(&self, bytes: usize) -> Result<*mut c_void, DriverError>;
    /// Free pinned host memory.
    ///
    /// # Safety
    /// `host` must come from [`Self::malloc_host`], be read by no copy any more and be freed once.
    unsafe fn free_host(&self, host: *mut c_void);
    /// Copy `src` to the device address `dst`, ordered on `stream`; the copy may still be running on return.
    ///
    /// # Safety
    /// `dst` must start a live device allocation of at least `src.len()` bytes, and `src` must be pinned host
    /// memory that stays valid and unchanged until the copy completes.
    unsafe fn copy_to_device(
        &self,
        dst: sys::CUdeviceptr,
        src: &[u8],
        stream: sys::CUstream,
    ) -> Result<(), DriverError>;
    fn create_event(&self, flags: sys::CUevent_flags) -> Result<sys::CUevent, DriverError>;
    /// Record `event` on `stream`.
    fn record_event(&self, event: sys::CUevent, stream: sys::CUstream) -> Result<(), DriverError>;
    /// Make `stream` wait for the latest record of `event`.
    fn wait_event(&self, stream: sys::CUstream, event: sys::CUevent) -> Result<(), DriverError>;
    /// Wait on the host for the latest record of `event`.
    fn synchronize_event(&self, event: sys::CUevent) -> Result<(), DriverError>;
}

#[derive(Clone)]
pub(crate) struct DriverCleanup;

impl CudaDriver for DriverCleanup {
    fn get_current(&self) -> Result<Option<sys::CUcontext>, DriverError> {
        result::ctx::get_current()
    }

    fn set_current(&self, ctx: Option<sys::CUcontext>) -> Result<(), DriverError> {
        // SAFETY: `ctx` is null (unbind) or a context a caller observed current or retained, per the trait
        // contract.
        unsafe { result::ctx::set_current(ctx.unwrap_or(std::ptr::null_mut())) }
    }

    fn free(&self, ptr: sys::CUdeviceptr) {
        // SAFETY: `ptr` is a live allocation of the current context, freed once (trait contract).
        unsafe {
            let _ = result::free_sync(ptr);
        }
    }

    fn unload_module(&self, module: sys::CUmodule) {
        // SAFETY: `module` is a live module of the current context, unloaded once (trait contract).
        unsafe {
            let _ = result::module::unload(module);
        }
    }

    fn destroy_stream(&self, stream: sys::CUstream) {
        // SAFETY: `stream` is the owner's live stream, destroyed once (trait contract).
        unsafe {
            let _ = result::stream::destroy(stream);
        }
    }

    fn release_primary(&self, device: sys::CUdevice) {
        // SAFETY: balances the one primary-context retain the owner took on `device` (trait contract).
        unsafe {
            let _ = result::primary_ctx::release(device);
        }
    }

    fn destroy_event(&self, event: sys::CUevent) {
        // SAFETY: `event` is a live event of the current context, destroyed once (trait contract).
        unsafe {
            let _ = result::event::destroy(event);
        }
    }

    fn destroy_graph_exec(&self, exec: sys::CUgraphExec) {
        // SAFETY: `exec` is a live executable graph, destroyed once (trait contract).
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec).result();
        }
    }

    fn destroy_graph(&self, graph: sys::CUgraph) {
        // SAFETY: `graph` is a live graph, destroyed once (trait contract).
        unsafe {
            let _ = sys::cuGraphDestroy(graph).result();
        }
    }

    fn launch_graph(
        &self,
        exec: sys::CUgraphExec,
        stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        // SAFETY: `exec` and `stream` are live handles of the current context (trait contract), and the
        // executable graph owns every buffer it addresses.
        unsafe { sys::cuGraphLaunch(exec, stream) }.result()
    }

    fn synchronize_stream(&self, stream: sys::CUstream) -> Result<(), DriverError> {
        // SAFETY: `stream` is the owner's live stream (trait contract).
        unsafe { result::stream::synchronize(stream) }
    }

    fn begin_capture(&self, stream: sys::CUstream) -> Result<(), DriverError> {
        // SAFETY: `stream` is the owner's live stream (trait contract), and thread-local mode confines the
        // capture to this thread.
        unsafe {
            result::stream::begin_capture(
                stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        }
    }

    fn end_capture(&self, stream: sys::CUstream) -> Result<sys::CUgraph, DriverError> {
        // SAFETY: `stream` is the owner's live stream (trait contract); ending a capture takes no host memory.
        unsafe { result::stream::end_capture(stream) }
    }

    fn instantiate_graph(
        &self,
        graph: sys::CUgraph,
        exec: &mut sys::CUgraphExec,
    ) -> Result<(), DriverError> {
        // SAFETY: `exec` is a valid out-pointer and `graph` is a live graph (trait contract).
        unsafe { sys::cuGraphInstantiateWithFlags(exec, graph, 0) }.result()
    }

    fn graph_node_types(
        &self,
        graph: sys::CUgraph,
    ) -> Result<Vec<sys::CUgraphNodeType>, DriverError> {
        let mut count = 0usize;
        // SAFETY: `graph` is a live graph (trait contract); a null node array asks for the count alone.
        unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }.result()?;
        // A graph of no nodes (a probe entry whose capture recorded no dispatch) ends here: handing the driver the
        // empty array's dangling pointer is CUDA_ERROR_INVALID_VALUE (measured on driver 595.112.07, where it broke
        // every row that reads a state back through a probe step).
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut nodes = vec![std::ptr::null_mut(); count];
        // SAFETY: `nodes` has room for the `count` nodes the driver reported, and the graph is not changed between
        // the two calls (it is not yet instantiated into a replayable graph that anything else holds).
        unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }.result()?;
        nodes.truncate(count);
        nodes
            .into_iter()
            .map(|node| {
                let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
                // SAFETY: `node` is a node the driver just listed for the live graph.
                unsafe { sys::cuGraphNodeGetType(node, &mut kind) }.result()?;
                Ok(kind)
            })
            .collect()
    }

    fn malloc(&self, bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
        // SAFETY: the returned memory is uninitialized; each caller passes it to `allocate_owned`, whose
        // initializer writes all `bytes` (upload copy or memset) before the buffer is returned.
        unsafe { result::malloc_sync(bytes) }
    }

    unsafe fn memset_zero(
        &self,
        ptr: sys::CUdeviceptr,
        bytes: usize,
        stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        // SAFETY: the range is a live allocation (method contract) and `stream` the owner's live stream.
        unsafe { result::memset_d8_async(ptr, 0, bytes, stream) }
    }

    fn malloc_host(&self, bytes: usize) -> Result<*mut c_void, DriverError> {
        // SAFETY: a plain pinned allocation in the current context.
        unsafe { result::malloc_host(bytes, 0) }
    }

    unsafe fn free_host(&self, host: *mut c_void) {
        // SAFETY: the method contract.
        let _ = unsafe { result::free_host(host) };
    }

    unsafe fn copy_to_device(
        &self,
        dst: sys::CUdeviceptr,
        src: &[u8],
        stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        // SAFETY: the method contract, and `stream` is the owner's live stream (trait contract).
        unsafe { result::memcpy_htod_async(dst, src, stream) }
    }

    fn create_event(&self, flags: sys::CUevent_flags) -> Result<sys::CUevent, DriverError> {
        result::event::create(flags)
    }

    fn record_event(&self, event: sys::CUevent, stream: sys::CUstream) -> Result<(), DriverError> {
        // SAFETY: `event` and `stream` are live handles (trait contract).
        unsafe { result::event::record(event, stream) }
    }

    fn wait_event(&self, stream: sys::CUstream, event: sys::CUevent) -> Result<(), DriverError> {
        // SAFETY: `stream` and `event` are live handles (trait contract).
        unsafe {
            result::stream::wait_event(
                stream,
                event,
                sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
        }
    }

    fn synchronize_event(&self, event: sys::CUevent) -> Result<(), DriverError> {
        // SAFETY: `event` is a live handle (trait contract).
        unsafe { result::event::synchronize(event) }
    }
}

#[cfg(not(test))]
pub(crate) mod driver_handle {
    pub(crate) type Handle = super::DriverCleanup;
    pub(crate) type DriverRef<'a> = &'a super::DriverCleanup;

    pub(crate) fn native() -> Handle {
        super::DriverCleanup
    }

    pub(crate) fn as_driver(handle: &Handle) -> DriverRef<'_> {
        handle
    }
}

#[cfg(test)]
pub(crate) mod driver_handle {
    use std::sync::Arc;

    pub(crate) type Handle = Arc<dyn super::CudaDriver>;
    pub(crate) type DriverRef<'a> = &'a dyn super::CudaDriver;

    pub(crate) fn native() -> Handle {
        Arc::new(super::DriverCleanup)
    }

    pub(crate) fn as_driver(handle: &Handle) -> DriverRef<'_> {
        handle.as_ref()
    }
}
