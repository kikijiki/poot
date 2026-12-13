use crate::bindings::{
    HSA_AMD_GPU_HW_EXCEPTION_EVENT, HSA_AMD_GPU_MEMORY_ERROR_EVENT, HSA_AMD_GPU_MEMORY_FAULT_EVENT,
    HSA_QUEUE_FEATURE_KERNEL_DISPATCH, HSA_QUEUE_TYPE_MULTI, HSA_STATUS_SUCCESS, hsa_amd_event_t,
    hsa_queue_t, hsa_status_t,
};
use crate::context::{DevicePoison, PoisonState};
use crate::{DeviceFault, HsaStatus, QueueViolation, RocmError, bindings, ffi};
use std::ffi::c_void;
use std::sync::{Mutex, Weak};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueRequest {
    pub(crate) queue_type: u32,
    pub(crate) size: u32,
}

/// Extends `hsa_queue_t`'s opaque struct (a 0-sized struct in bindings.rs) with the fields read at
/// dispatch time; the HSA spec pins the layout (Programmer's Reference Manual v1.2):
///   offset  0: type           (u32)
///   offset  4: features       (u32)
///   offset  8: base_address   (*mut c_void)
///   offset 16: doorbell_signal (hsa_signal_t = {u64})
///   offset 24: size           (u32)
///   offset 28: reserved1       (u32)
///   offset 32: id             (u64)
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct QueueLayout {
    pub r#type: u32,
    pub features: u32,
    pub base_address: *mut c_void,
    pub doorbell_signal: bindings::hsa_signal_t,
    pub size: u32,
    pub reserved1: u32,
    pub id: u64,
}

/// Refuse a process launched with `HSA_ALLOCATE_QUEUE_DEV_MEM` set to anything. ROCr's ordinary queue
/// creator allocates the packet ring in host-coherent system memory only while the variable is unset;
/// [`crate::publication`] has no ordering for a ring in device memory. `launched_with` is what the
/// process edge reported ([`crate::RocmContextOptions::device_ring_override`]).
pub(crate) fn refuse_device_memory_ring(launched_with: Option<bool>) -> Result<(), RocmError> {
    match launched_with {
        None => Ok(()),
        Some(_) => Err(RocmError::DeviceMemoryRing),
    }
}

pub(crate) fn queue_request(agent_max_queue_size: u32) -> QueueRequest {
    QueueRequest {
        queue_type: HSA_QUEUE_TYPE_MULTI,
        size: agent_max_queue_size,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueProperties {
    pub(crate) queue_type: u32,
    pub(crate) features: u32,
    pub(crate) size: u32,
}

impl From<&QueueLayout> for QueueProperties {
    fn from(queue: &QueueLayout) -> Self {
        Self {
            queue_type: queue.r#type,
            features: queue.features,
            size: queue.size,
        }
    }
}

pub(crate) fn validate_created_queue(
    request: QueueRequest,
    actual: QueueProperties,
) -> Result<(), RocmError> {
    if actual.queue_type != request.queue_type {
        return Err(RocmError::QueueContract(QueueViolation::Type {
            requested: request.queue_type,
            returned: actual.queue_type,
        }));
    }
    if actual.features & HSA_QUEUE_FEATURE_KERNEL_DISPATCH == 0 {
        return Err(RocmError::QueueContract(QueueViolation::NoKernelDispatch {
            features: actual.features,
        }));
    }
    if actual.size == 0 || !actual.size.is_power_of_two() {
        return Err(RocmError::QueueContract(QueueViolation::Size {
            size: actual.size,
        }));
    }
    Ok(())
}

pub(crate) fn take_queue_reference(queue: &mut *mut hsa_queue_t) -> Option<*mut hsa_queue_t> {
    if queue.is_null() {
        None
    } else {
        Some(std::mem::replace(queue, std::ptr::null_mut()))
    }
}

pub(crate) fn destroy_queue_reference<R>(
    queue: &mut *mut hsa_queue_t,
    destroy: impl FnOnce(*mut hsa_queue_t) -> R,
) -> Option<R> {
    take_queue_reference(queue).map(destroy)
}

/// RAII guard destroying a newly created HSA queue on any early return before ownership transfers
/// to [`crate::RocmContext`].
///
/// Declare this guard AFTER [`crate::context::TimeoutLeaks`] in `new_with_options`: Rust drops
/// locals in reverse declaration order, so an early `?` destroys the live queue BEFORE
/// `TimeoutLeaks::drop` releases `callback_data`'s `Arc<PoisonState>`.
pub(crate) struct QueueInitGuard<F: FnOnce(*mut hsa_queue_t)> {
    queue: *mut hsa_queue_t,
    destroy: Option<F>,
}

impl<F: FnOnce(*mut hsa_queue_t)> QueueInitGuard<F> {
    pub(crate) fn new(queue: *mut hsa_queue_t, destroy: F) -> Self {
        Self {
            queue,
            destroy: Some(destroy),
        }
    }

    /// The guarded queue pointer.
    pub(crate) fn as_ptr(&self) -> *mut hsa_queue_t {
        self.queue
    }

    /// Disarm the guard and transfer ownership of the queue pointer to the caller.
    pub(crate) fn into_raw(mut self) -> *mut hsa_queue_t {
        self.destroy = None;
        take_queue_reference(&mut self.queue).unwrap_or(std::ptr::null_mut())
    }
}

impl<F: FnOnce(*mut hsa_queue_t)> Drop for QueueInitGuard<F> {
    fn drop(&mut self) {
        if let Some(destroy) = self.destroy.take() {
            let _ = destroy_queue_reference(&mut self.queue, destroy);
        }
    }
}

/// The `hsa_queue_create` error callback: ROCr inactivates the queue after an asynchronous error and
/// calls this instead of its default handler, which prints and aborts the process. `data` is the
/// queue's [`DevicePoison::queue_callback_data`].
pub(crate) unsafe extern "C" fn queue_error_callback(
    status: hsa_status_t,
    _queue: *mut hsa_queue_t,
    data: *mut c_void,
) {
    if data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `data` is non-null and is the pointer `queue_callback_data` produced for this
        // queue; the context keeps it alive for as long as the queue can still call back (see
        // `TimeoutLeaks`).
        let state = unsafe { PoisonState::from_callback_data(data) };
        state.lose(DeviceFault::QueueError(HsaStatus { code: status }));
    }));
}

/// The contexts a system event can concern: each live context's GPU agent and its poison state.
static LIVE_CONTEXTS: Mutex<Vec<(u64, Weak<PoisonState>)>> = Mutex::new(Vec::new());

/// Whether this process's one HSA system event handler is installed.
static HANDLER_INSTALLED: Mutex<bool> = Mutex::new(false);

/// Make `poison` receive the faults of the GPU `agent` and ensure the process's one HSA system event
/// handler is installed. Without a handler ROCr aborts the process on a GPU memory fault.
pub(crate) fn watch_agent_faults(
    funcs: &ffi::Funcs,
    agent: bindings::hsa_agent_t,
    poison: &DevicePoison,
) -> Result<(), RocmError> {
    {
        let mut live = LIVE_CONTEXTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        live.retain(|(_, state)| state.strong_count() > 0);
        live.push((agent.handle, poison.downgrade()));
    }
    install_once(&HANDLER_INSTALLED, || {
        // SAFETY: `system_event_handler` matches the callback type and stays valid as long as the library
        // is loaded; the data pointer is unused.
        unsafe {
            (funcs.hsa_amd_register_system_event_handler)(
                system_event_handler,
                std::ptr::null_mut(),
            )
        }
    })
}

/// Run `register` unless `installed` says an earlier call succeeded, and record its success.
///
/// HSA reports a second registration as the generic `HSA_STATUS_ERROR`, which a real first-registration failure
/// shares, so the status cannot say which it is. This crate is the only registrant and its one handler serves every
/// context: the lock makes the first call the only one that registers, and a failure is reported (and retried by
/// the next context) rather than read as "already installed".
fn install_once(
    installed: &Mutex<bool>,
    register: impl FnOnce() -> hsa_status_t,
) -> Result<(), RocmError> {
    let mut installed = installed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if *installed {
        return Ok(());
    }
    let status = register();
    if status == HSA_STATUS_SUCCESS {
        *installed = true;
        Ok(())
    } else {
        Err(RocmError::Driver(HsaStatus { code: status }))
    }
}

/// The system event handler: a GPU fault or reset loses every context on the agent it names.
unsafe extern "C" fn system_event_handler(
    event: *const hsa_amd_event_t,
    _data: *mut c_void,
) -> hsa_status_t {
    if event.is_null() {
        return HSA_STATUS_SUCCESS;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `event` is non-null; HSA passes a valid event that lives for the duration of the
        // call.
        let event = unsafe { &*event };
        // SAFETY: the union member read is the one `event_type` selects.
        let (agent, fault) = unsafe {
            match event.event_type {
                HSA_AMD_GPU_MEMORY_FAULT_EVENT => {
                    let info = event.payload.memory_fault;
                    (
                        info.agent.handle,
                        DeviceFault::MemoryFault {
                            address: info.virtual_address,
                            reason_mask: info.fault_reason_mask,
                        },
                    )
                }
                HSA_AMD_GPU_HW_EXCEPTION_EVENT => {
                    let info = event.payload.hw_exception;
                    (
                        info.agent.handle,
                        DeviceFault::HardwareException {
                            reset_cause: info.reset_cause,
                        },
                    )
                }
                HSA_AMD_GPU_MEMORY_ERROR_EVENT => {
                    let info = event.payload.memory_error;
                    (
                        info.agent.handle,
                        DeviceFault::MemoryError {
                            address: info.virtual_address,
                            reason_mask: info.error_reason_mask,
                        },
                    )
                }
                _ => return,
            }
        };
        let live = LIVE_CONTEXTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (watched, state) in live.iter() {
            if *watched == agent
                && let Some(state) = state.upgrade()
            {
                state.lose(fault);
            }
        }
    }));
    HSA_STATUS_SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failed first registration is an error, not "already installed": the handler stays absent, so the next
    /// context registers again; once one succeeds no further call registers.
    ///
    /// Mutation: accept `0x1000` (`HSA_STATUS_ERROR`) as success in [`install_once`]; the first call returns `Ok`
    /// with no handler installed and this row sees it.
    #[test]
    fn a_failed_first_registration_is_reported_and_retried() {
        let installed = Mutex::new(false);
        let mut calls = 0;
        let mut register = |status| {
            calls += 1;
            status
        };
        assert!(
            install_once(&installed, || register(0x1000)).is_err(),
            "a generic HSA error on the first registration is a failure"
        );
        assert!(install_once(&installed, || register(HSA_STATUS_SUCCESS)).is_ok());
        assert!(install_once(&installed, || register(0x1000)).is_ok());
        assert_eq!(calls, 2, "no registration after the first success");
    }

    /// POOT-1748 (P2-26): the HSA C callbacks guard against null pointers instead of dereferencing
    /// them across the FFI boundary.
    ///
    /// Mutation: remove the `if data.is_null()` / `if event.is_null()` checks; dereferencing null
    /// crashes this test with SIGSEGV.
    #[test]
    fn hsa_callbacks_ignore_null_pointers_safely() {
        // SAFETY: testing the explicit null-pointer defensive paths in both callbacks.
        unsafe {
            queue_error_callback(0x1000, std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(
                system_event_handler(std::ptr::null(), std::ptr::null_mut()),
                HSA_STATUS_SUCCESS
            );
        }
    }
}
