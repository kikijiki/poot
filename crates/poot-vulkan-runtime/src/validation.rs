//! The Khronos validation layer as a pass/fail signal. `POOT_VULKAN_VALIDATION=1` is a test-harness
//! switch (the `device-vulkan` lane sets it): the instance then REQUIRES `VK_LAYER_KHRONOS_validation`
//! and `VK_EXT_debug_utils` (an unavailable layer is [`VulkanError::ValidationUnavailable`], never a
//! silent pass), a messenger counts every warning and error the layer reports, and dropping the last
//! owner of the device panics if the count is not zero. Execution is otherwise unchanged.

use ash::vk;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Raw `Arc::into_raw` token handed to the Vulkan debug-utils messenger as `pUserData`.
///
/// Reclaimed with `Arc::from_raw` ONLY after `destroy_debug_utils_messenger` completes (or if
/// messenger creation fails). Using `Arc::into_raw` instead of taking a pointer to a `Box` and
/// moving the `Box` eliminates the Stacked Borrows pointer-then-move provenance hazard, and keeps
/// the counter alive if a poisoned device leaks the messenger without calling `destroy`.
struct CallbackUserData(*const AtomicU64);

// SAFETY: the pointer came from `Arc::into_raw` on `Arc<AtomicU64>`, which is `Send + Sync`,
// accessed only via atomic operations in `on_message` and reclaimed at most once after messenger
// destruction.
unsafe impl Send for CallbackUserData {}
// SAFETY: same as `Send`.
unsafe impl Sync for CallbackUserData {}

impl CallbackUserData {
    fn from_arc(count: &Arc<AtomicU64>) -> Self {
        Self(Arc::into_raw(Arc::clone(count)))
    }

    fn as_void_ptr(&self) -> *mut std::ffi::c_void {
        self.0.cast_mut().cast()
    }

    /// Reclaim the `Arc` reference created by [`Self::from_arc`].
    ///
    /// # Safety
    ///
    /// No callback may dereference this pointer again (messenger creation failed or
    /// `destroy_debug_utils_messenger` has already completed).
    unsafe fn reclaim(self) {
        // SAFETY: caller contract; `self.0` came from `Arc::into_raw` once.
        unsafe { drop(Arc::from_raw(self.0)) };
    }
}

/// The messages the layer reported (warnings and errors), shared with the native callback.
pub(crate) struct Validation {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    /// Shared counter readable before and after [`Self::destroy`].
    count: Arc<AtomicU64>,
    /// Owned `Arc::into_raw` reference held by the live messenger; reclaimed in [`Self::destroy`].
    callback_user_data: Option<CallbackUserData>,
}

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if severity.intersects(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        ) {
            if !user_data.is_null() {
                // SAFETY: `user_data` is the `Arc::into_raw` `AtomicU64` created in
                // `Validation::start` and kept alive until after `destroy_debug_utils_messenger`.
                unsafe { &*user_data.cast::<AtomicU64>() }.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: the layer passes a valid callback-data struct for the duration of the call.
            let message = unsafe { data.as_ref() }
                .and_then(|d| unsafe { d.message_as_c_str() })
                .map(|m| m.to_string_lossy().into_owned())
                .unwrap_or_default();
            // Fallible write instead of `eprintln!` so a broken stderr pipe cannot panic across FFI.
            let _ = writeln!(
                std::io::stderr(),
                "Vulkan validation {severity:?}: {message}"
            );
        }
    }));
    vk::FALSE
}

/// Whether the harness asked for validation.
pub(crate) fn requested() -> bool {
    std::env::var_os("POOT_VULKAN_VALIDATION").is_some()
}

impl Validation {
    /// Start counting this instance's layer messages.
    ///
    /// # Safety
    ///
    /// `instance` must be a live instance created with `VK_EXT_debug_utils` enabled, and the returned
    /// value must be [`Validation::destroy`]ed before the instance is.
    pub(crate) unsafe fn start(
        entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> Result<Self, vk::Result> {
        let loader = ash::ext::debug_utils::Instance::new(entry, instance);
        let count = Arc::new(AtomicU64::new(0));
        let callback_user_data = CallbackUserData::from_arc(&count);
        let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(on_message))
            .user_data(callback_user_data.as_void_ptr());
        // SAFETY: the caller's contract; `info` and the callback outlive the call, and
        // `callback_user_data` keeps its own `Arc` reference alive until `Self::destroy` (or the
        // error branch below).
        let messenger = match unsafe { loader.create_debug_utils_messenger(&info, None) } {
            Ok(messenger) => messenger,
            Err(error) => {
                // SAFETY: creation failed, so no messenger holds `callback_user_data`.
                unsafe { callback_user_data.reclaim() };
                return Err(error);
            }
        };
        Ok(Validation {
            loader,
            messenger,
            count,
            callback_user_data: Some(callback_user_data),
        })
    }

    pub(crate) fn messages(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    /// Stop the messenger; the count stays readable.
    ///
    /// # Safety
    ///
    /// The instance the messenger belongs to must still be alive.
    pub(crate) unsafe fn destroy(&mut self) {
        if self.messenger != vk::DebugUtilsMessengerEXT::null() {
            // SAFETY: the caller's contract; the messenger is destroyed once (it is nulled after).
            unsafe {
                self.loader
                    .destroy_debug_utils_messenger(self.messenger, None);
            }
            self.messenger = vk::DebugUtilsMessengerEXT::null();
        }
        if let Some(callback_user_data) = self.callback_user_data.take() {
            // SAFETY: the messenger was just destroyed above, so no callback can invoke
            // `on_message` with this pointer again.
            unsafe { callback_user_data.reclaim() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// POOT-1748 (P2-08, SC-003): `CallbackUserData` holds its own `Arc::into_raw` reference
    /// across moves of `count`, stays valid for `on_message` invocations (including null
    /// `user_data` / null `data` without panicking), and drops the refcount cleanly on `reclaim`.
    ///
    /// Mutation: do not clone `count` in `CallbackUserData::from_arc` (or omit the null guard in
    /// `on_message`); strong_count fails (or null `user_data` SIGSEGVs) and this row goes red.
    #[test]
    fn validation_user_data_provenance_and_callback_safety() {
        let count = Arc::new(AtomicU64::new(0));
        let token = CallbackUserData::from_arc(&count);
        assert_eq!(
            Arc::strong_count(&count),
            2,
            "CallbackUserData must hold its own Arc refcount"
        );

        // Move `count` into a new container to exercise provenance across moves.
        let moved = Box::new(count);
        let msg = c"synthetic validation message";
        let cb_data = vk::DebugUtilsMessengerCallbackDataEXT::default().message(msg);

        // SAFETY: `token` holds a live `Arc::into_raw` pointer; `cb_data` lives for the call.
        let ret = unsafe {
            on_message(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                &cb_data,
                token.as_void_ptr(),
            )
        };
        assert_eq!(ret, vk::FALSE);
        assert_eq!(moved.load(Ordering::Relaxed), 1);

        // Null `user_data` and null `data` must be handled safely without dereferencing null.
        // SAFETY: testing explicit null-pointer defensive paths in `on_message`.
        let null_ret = unsafe {
            on_message(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(null_ret, vk::FALSE);
        assert_eq!(moved.load(Ordering::Relaxed), 1);

        // Reclaim after messenger destruction drops strong_count back to 1 while `moved` stays readable.
        // SAFETY: no further callbacks will use `token`.
        unsafe { token.reclaim() };
        assert_eq!(Arc::strong_count(&moved), 1);
        assert_eq!(moved.load(Ordering::Relaxed), 1);
    }
}
