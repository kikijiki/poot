use std::ffi::{CString, c_void};
use std::ptr::{NonNull, null_mut};
use std::rc::Rc;

use crate::buffer::L0HostBuffer;
use crate::error::{L0Error, check};
use crate::ffi::{
    CommandQueueDesc, ContextDesc, DeviceProperties, ExternalMemoryExportDesc, Funcs, GraphTable,
    Handle, HostMemAllocDesc, Loader, QueueGroupProperties, ZE_INIT_FLAG_VPU_ONLY,
    ZE_QUEUE_GROUP_FLAG_COMPUTE,
};

/// Cache-line alignment for allocations.
pub(crate) const ALLOC_ALIGNMENT: usize = 64;

/// The device the driver's compiler builds graphs for, as `zeDeviceGetProperties` states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilerDevice {
    /// The PCI device id.
    pub device_id: u32,
    /// The hardware revision.
    pub revision: u32,
    /// The compute tiles the device has.
    pub tiles: u32,
}

/// What a context owns. Dropping the last [`L0Context`] handle destroys the queue and context; the loader
/// library, the last field, closes after that.
struct Inner {
    device: Handle,
    context: Handle,
    queue: Handle,
    /// The command queue group (ordinal) the queue was created on; command lists must use the same one.
    ordinal: u32,
    /// The PCI vendor id the device reports (`0x8086` for Intel).
    vendor_id: u32,
    /// What the compiler is told to build for ([`L0Context::compiler_device`]).
    compiler_device: CompilerDevice,
    /// The time spent waiting on the queue ([`L0Context::blocked_time`]).
    blocked: std::cell::Cell<std::time::Duration>,
    /// The driver's graph extension table. The driver owns it for as long as the loader stays loaded, which is
    /// as long as `loader` below.
    graph: NonNull<GraphTable>,
    loader: Loader,
}

/// A Level Zero NPU (VPU) device with a context and a compute queue. A handle is cheap to clone: every buffer,
/// graph and recording keeps one, so the queue and context outlive them.
#[derive(Clone)]
pub struct L0Context(Rc<Inner>);

impl L0Context {
    /// `dlopen` the loader, initialize Level Zero for the VPU drivers and open the first device of the first
    /// driver that has one, with the `ZE_extension_graph` extension.
    pub fn open() -> Result<Self, L0Error> {
        let loader = Loader::load()?;
        let funcs = &loader.funcs;
        // SAFETY: plain Level Zero initialization; the flag selects the VPU drivers.
        check("zeInit", unsafe { (funcs.init)(ZE_INIT_FLAG_VPU_ONLY) })?;

        let (driver, device) = first_device(funcs)?;
        let graph = graph_table(funcs, driver)?;
        let mut properties = DeviceProperties::new();
        // SAFETY: `device` is a live handle and `properties` is a correctly sized, typed structure.
        check("zeDeviceGetProperties", unsafe {
            (funcs.device_get_properties)(device, &mut properties)
        })?;
        tracing::info!(
            vendor_id = properties.vendor_id,
            device_id = properties.device_id,
            "Level Zero device"
        );
        let ordinal = compute_queue_group(funcs, device)?;

        let context_desc = ContextDesc::new();
        let mut context = null_mut();
        // SAFETY: `driver` is a live handle and `context_desc` outlives the call.
        check("zeContextCreate", unsafe {
            (funcs.context_create)(driver, &context_desc, &mut context)
        })?;
        let queue_desc = CommandQueueDesc::asynchronous(ordinal);
        let mut queue = null_mut();
        // SAFETY: `context` and `device` are live and `queue_desc` outlives the call.
        let created = check("zeCommandQueueCreate", unsafe {
            (funcs.command_queue_create)(context, device, &queue_desc, &mut queue)
        });
        if let Err(error) = created {
            // SAFETY: `context` was created above and nothing else refers to it.
            unsafe { (funcs.context_destroy)(context) };
            return Err(error);
        }
        Ok(L0Context(Rc::new(Inner {
            device,
            context,
            queue,
            ordinal,
            vendor_id: properties.vendor_id,
            compiler_device: CompilerDevice {
                device_id: properties.device_id,
                revision: properties.subdevice_id,
                tiles: properties.num_slices,
            },
            blocked: std::cell::Cell::new(std::time::Duration::ZERO),
            graph,
            loader,
        })))
    }

    /// The host time spent waiting for the queue to drain since the context opened. A monotonic total, for a
    /// caller that takes the difference across a call.
    pub fn blocked_time(&self) -> std::time::Duration {
        self.0.blocked.get()
    }

    /// Count one queue wait of `elapsed` into [`Self::blocked_time`].
    pub(crate) fn record_blocked(&self, elapsed: std::time::Duration) {
        self.0.blocked.set(self.0.blocked.get() + elapsed);
    }

    /// Whether `other` is a handle to this same context.
    pub(crate) fn same(&self, other: &L0Context) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// The graph extension's entry points.
    pub(crate) fn graph_table(&self) -> &GraphTable {
        // SAFETY: the table pointer came from the driver of this context's loader, which is loaded until the
        // last handle drops; the table is not written after the driver builds it.
        unsafe { self.0.graph.as_ref() }
    }

    /// Allocate `len` bytes of host memory the device can address (`zeMemAllocHost`), zero-initialized by the
    /// driver's page allocator. Every allocation can be exported ([`L0HostBuffer::export_dma_buf`]): the
    /// driver exports only one allocated so.
    ///
    /// # Errors
    ///
    /// - [`L0Error::ZeroSizeAllocation`] when `len == 0`.
    /// - [`L0Error::NullAllocation`] if the driver reports success with a null pointer.
    /// - [`L0Error::Driver`] when `zeMemAllocHost` returns a non-success status.
    pub fn alloc_host(&self, len: usize) -> Result<L0HostBuffer, L0Error> {
        let export = ExternalMemoryExportDesc::dma_buf();
        let desc = HostMemAllocDesc::exportable(&export);
        let ptr = alloc_host_raw(len, |bytes, out| {
            // SAFETY: the context is live, and `desc` and the `export` it chains outlive the call.
            unsafe {
                (self.funcs().mem_alloc_host)(self.0.context, &desc, bytes, ALLOC_ALIGNMENT, out)
            }
        })?;
        Ok(L0HostBuffer::new(self.clone(), ptr, len))
    }

    /// The PCI vendor id the device reports: `0x8086` for an Intel device.
    pub fn vendor_id(&self) -> u32 {
        self.0.vendor_id
    }

    /// What the driver's compiler is told to build a graph for.
    pub fn compiler_device(&self) -> CompilerDevice {
        self.0.compiler_device
    }

    pub(crate) fn funcs(&self) -> &Funcs {
        &self.0.loader.funcs
    }

    pub(crate) fn handle(&self) -> Handle {
        self.0.context
    }

    pub(crate) fn device(&self) -> Handle {
        self.0.device
    }

    pub(crate) fn queue(&self) -> Handle {
        self.0.queue
    }

    pub(crate) fn ordinal(&self) -> u32 {
        self.0.ordinal
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the queue and context were created in `new` and are destroyed exactly once, here, after every
        // buffer, graph and recording that holds the context is gone; the loader closes after this returns.
        let queue = unsafe { (self.loader.funcs.command_queue_destroy)(self.queue) };
        if let Err(error) = check("zeCommandQueueDestroy", queue) {
            tracing::warn!(%error, "leaking a Level Zero command queue");
        }
        // SAFETY: as above; the queue is gone, so nothing in the context is in flight.
        let context = unsafe { (self.loader.funcs.context_destroy)(self.context) };
        if let Err(error) = check("zeContextDestroy", context) {
            tracing::warn!(%error, "leaking a Level Zero context");
        }
    }
}

/// The first device of the first driver that has one.
fn first_device(funcs: &Funcs) -> Result<(Handle, Handle), L0Error> {
    let mut n_drivers = 0u32;
    // SAFETY: a null handle array asks for the count only.
    check("zeDriverGet", unsafe {
        (funcs.driver_get)(&mut n_drivers, null_mut())
    })?;
    let mut drivers = vec![null_mut(); n_drivers as usize];
    // SAFETY: `drivers` has room for `n_drivers` handles.
    check("zeDriverGet", unsafe {
        (funcs.driver_get)(&mut n_drivers, drivers.as_mut_ptr())
    })?;
    for &driver in &drivers[..n_drivers as usize] {
        let mut n_devices = 0u32;
        // SAFETY: `driver` is a live handle; a null array asks for the count only.
        check("zeDeviceGet", unsafe {
            (funcs.device_get)(driver, &mut n_devices, null_mut())
        })?;
        if n_devices == 0 {
            continue;
        }
        let mut devices = vec![null_mut(); n_devices as usize];
        // SAFETY: `devices` has room for `n_devices` handles.
        check("zeDeviceGet", unsafe {
            (funcs.device_get)(driver, &mut n_devices, devices.as_mut_ptr())
        })?;
        return Ok((driver, devices[0]));
    }
    Err(L0Error::NoDevice)
}

/// The ordinal of the first command queue group that has compute queues.
fn compute_queue_group(funcs: &Funcs, device: Handle) -> Result<u32, L0Error> {
    let mut count = 0u32;
    // SAFETY: `device` is a live handle; a null array asks for the count only.
    check("zeDeviceGetCommandQueueGroupProperties", unsafe {
        (funcs.device_get_queue_group_properties)(device, &mut count, null_mut())
    })?;
    let mut groups: Vec<_> = (0..count).map(|_| QueueGroupProperties::new()).collect();
    // SAFETY: `groups` holds `count` typed structures.
    check("zeDeviceGetCommandQueueGroupProperties", unsafe {
        (funcs.device_get_queue_group_properties)(device, &mut count, groups.as_mut_ptr())
    })?;
    groups
        .iter()
        .position(|group| group.flags & ZE_QUEUE_GROUP_FLAG_COMPUTE != 0 && group.num_queues > 0)
        .map(|ordinal| ordinal as u32)
        .ok_or(L0Error::NoComputeQueue)
}

/// The driver's `ZE_extension_graph` table.
fn graph_table(funcs: &Funcs, driver: Handle) -> Result<NonNull<GraphTable>, L0Error> {
    let name = CString::new("ZE_extension_graph").expect("a literal has no interior NUL");
    let mut table: *mut c_void = null_mut();
    // SAFETY: `driver` is a live handle, `name` is NUL-terminated and outlives the call, and `table` receives
    // the driver's table pointer.
    check("zeDriverGetExtensionFunctionAddress", unsafe {
        (funcs.driver_get_extension_function_address)(driver, name.as_ptr(), &mut table)
    })?;
    NonNull::new(table.cast()).ok_or(L0Error::MissingExtension {
        extension: "ZE_extension_graph",
    })
}

/// Validate `len` and `zeMemAllocHost`'s returned pointer so [`L0HostBuffer`] always holds a
/// non-null pointer and never passes null to `slice::from_raw_parts(_mut)`.
fn alloc_host_raw(
    len: usize,
    alloc: impl FnOnce(usize, &mut *mut c_void) -> u32,
) -> Result<NonNull<c_void>, L0Error> {
    if len == 0 {
        return Err(L0Error::ZeroSizeAllocation);
    }
    let mut ptr: *mut c_void = null_mut();
    let result = alloc(len, &mut ptr);
    check("zeMemAllocHost", result)?;
    NonNull::new(ptr).ok_or(L0Error::NullAllocation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::ZE_RESULT_SUCCESS;

    /// POOT-1748 (P2-09, SC-002): `alloc_host(0)` is rejected before touching `zeMemAllocHost`,
    /// and a driver returning `ZE_RESULT_SUCCESS` with a null pointer is rejected with
    /// `L0Error::NullAllocation` instead of constructing a null `L0HostBuffer`.
    ///
    /// Mutation 1: remove `if len == 0` in `alloc_host_raw`; `alloc_host_raw(0, ..)` invokes the
    /// FFI closure and fails the `called == 0` / `ZeroSizeAllocation` assertions.
    /// Mutation 2: accept null pointers without `NonNull::new`; the null-pointer row fails.
    #[test]
    fn alloc_host_rejects_zero_length_and_null_driver_pointers() {
        let mut called = 0usize;
        let zero = alloc_host_raw(0, |_len, out| {
            called += 1;
            *out = NonNull::<u8>::dangling().as_ptr().cast();
            ZE_RESULT_SUCCESS
        });
        assert!(
            matches!(zero, Err(L0Error::ZeroSizeAllocation)),
            "expected ZeroSizeAllocation, got {zero:?}"
        );
        assert_eq!(called, 0, "len == 0 must be refused before zeMemAllocHost");

        let null_ptr = alloc_host_raw(64, |_len, out| {
            *out = null_mut();
            ZE_RESULT_SUCCESS
        });
        assert!(
            matches!(null_ptr, Err(L0Error::NullAllocation)),
            "expected NullAllocation, got {null_ptr:?}"
        );

        let driver_err = alloc_host_raw(64, |_len, _out| 0x7800_0001);
        assert!(
            matches!(
                driver_err,
                Err(L0Error::Driver {
                    call: "zeMemAllocHost",
                    result: 0x7800_0001
                })
            ),
            "expected Driver error, got {driver_err:?}"
        );

        let mut backing = [0u8; 64];
        let valid = alloc_host_raw(backing.len(), |_len, out| {
            *out = backing.as_mut_ptr().cast();
            ZE_RESULT_SUCCESS
        })
        .expect("non-zero allocation returning non-null pointer succeeds");
        assert_eq!(valid.as_ptr(), backing.as_mut_ptr().cast());
    }
}
