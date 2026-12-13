//! The XRT FFI boundary: the one module of this crate with `unsafe`. It wraps the C++ shim
//! (`xrt_shim.cpp`) in five RAII handles, [`XrtDevice`], [`XrtBo`], [`XrtRegisteredKernel`],
//! [`XrtActiveContext`] and [`XrtRun`], each freed exactly once on drop, and turns every shim failure into
//! the typed [`XrtError`] carrying XRT's own message.
//!
//! None of the handles is `Send` or `Sync`: a device and everything it allocated live on one thread, which is
//! what makes the unsynchronized view [`XrtBo`] gives of its mapping sound.
//!
//! XRT's objects are reference-counted: a hardware context keeps the device it was opened on alive, so no
//! drop order between these wrappers can leave a dangling reference.

use std::cell::Cell;
use std::ffi::{CString, c_char, c_int, c_void};
use std::os::fd::{AsRawFd, BorrowedFd};
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::Duration;

/// The length of the error buffer every shim call is given (NUL included); the shim truncates its message to the
/// `err_len` it is passed.
const ERR_LEN: usize = 512;

unsafe extern "C" {
    fn poot_xrt_device_open(index: u32, err: *mut c_char, err_len: usize) -> *mut c_void;
    fn poot_xrt_device_free(handle: *mut c_void);
    fn poot_xrt_bo_alloc(
        device: *mut c_void,
        bytes: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn poot_xrt_bo_import_dmabuf(
        device: *mut c_void,
        fd: c_int,
        offset: usize,
        bytes: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn poot_xrt_bo_free(handle: *mut c_void);
    fn poot_xrt_bo_map(handle: *mut c_void) -> *mut c_void;
    fn poot_xrt_bo_sync(
        handle: *mut c_void,
        to_device: i32,
        size: usize,
        offset: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn poot_xrt_wait_probe_open(index: u32, err: *mut c_char, err_len: usize) -> *mut c_void;
    fn poot_xrt_wait_probe_step(
        handle: *mut c_void,
        timeout_ns: u64,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn poot_xrt_wait_probe_free(handle: *mut c_void);
    fn poot_xrt_kernel_register(
        device: *mut c_void,
        xclbin: *const u8,
        xclbin_bytes: usize,
        name: *const c_char,
        instructions: *const u8,
        instruction_bytes: usize,
        arg_count: *mut u32,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn poot_xrt_kernel_unregister(handle: *mut c_void);
    fn poot_xrt_active_open(
        device: *mut c_void,
        registered_kernel: *mut c_void,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn poot_xrt_active_free(handle: *mut c_void);
    fn poot_xrt_run_new(
        active: *mut c_void,
        bos: *const *mut c_void,
        n: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void;
    fn poot_xrt_run_free(handle: *mut c_void);
    fn poot_xrt_run_start_and_wait(
        active: *mut c_void,
        run: *mut c_void,
        timeout_us: u64,
        waited_ns: *mut u64,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
}

/// An XRT call failed. The text is XRT's own (the exception's `what()`), prefixed by the shim with the
/// operation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{xrt}")]
pub struct XrtError {
    /// XRT's own text, or the shim's note when the call never reached XRT.
    xrt: String,
}

impl XrtError {
    fn from_buffer(buffer: &[u8; ERR_LEN]) -> Self {
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(ERR_LEN);
        Self {
            xrt: String::from_utf8_lossy(&buffer[..end]).into_owned(),
        }
    }

    fn new(message: impl Into<String>) -> Self {
        Self {
            xrt: message.into(),
        }
    }
}

/// An open XDNA device (`xrt::device`).
pub(crate) struct XrtDevice {
    handle: NonNull<c_void>,
    /// Run objects built over this device's kernels, counted by [`XrtRun::new`].
    #[cfg(any(test, feature = "test-support"))]
    runs_built: Rc<Cell<u64>>,
}

impl XrtDevice {
    /// Open the NPU at `index` (0 is `/dev/accel/accel0`).
    pub(crate) fn open(index: u32) -> Result<Self, XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `err` is a writable buffer of the length it is passed with, as the shim requires.
        let handle = unsafe { poot_xrt_device_open(index, err.as_mut_ptr().cast(), err.len()) };
        NonNull::new(handle)
            .map(|handle| Self {
                handle,
                #[cfg(any(test, feature = "test-support"))]
                runs_built: Rc::default(),
            })
            .ok_or_else(|| XrtError::from_buffer(&err))
    }

    /// How many run objects have been built over this device's kernels.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn runs_built(&self) -> u64 {
        self.runs_built.get()
    }

    /// A zero-filled host-mapped buffer object of `bytes` bytes.
    pub(crate) fn alloc(&self, bytes: usize) -> Result<XrtBo, XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `self.handle` is a live device handle; `err` is an `ERR_LEN`-byte buffer.
        let handle = unsafe {
            poot_xrt_bo_alloc(
                self.handle.as_ptr(),
                bytes,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| XrtError::from_buffer(&err))?;
        // SAFETY: `handle` is a live buffer object; its mapping stays valid until it is freed.
        let map = unsafe { poot_xrt_bo_map(handle.as_ptr()) }.cast::<u8>();
        match NonNull::new(map) {
            Some(map) => Ok(XrtBo {
                handle,
                map: HostMap::new(map, bytes),
            }),
            None => {
                // SAFETY: `handle` was just allocated and is not used again.
                unsafe { poot_xrt_bo_free(handle.as_ptr()) };
                Err(XrtError::new(
                    "bo alloc: the buffer object has no host mapping",
                ))
            }
        }
    }

    /// Import `[offset, offset + bytes)` of a foreign dma-buf descriptor with no copy. Does not close `fd`.
    pub(crate) fn import_dma_buf(
        &self,
        fd: BorrowedFd<'_>,
        offset: usize,
        bytes: usize,
    ) -> Result<XrtBo, XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `self.handle` is a live device handle, `fd` is a live borrowed descriptor for the call,
        // and `err` is writable for `ERR_LEN` bytes.
        let handle = unsafe {
            poot_xrt_bo_import_dmabuf(
                self.handle.as_ptr(),
                fd.as_raw_fd(),
                offset,
                bytes,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| XrtError::from_buffer(&err))?;
        // SAFETY: `handle` is a live imported buffer object; its mapping stays valid until it is freed.
        let map = unsafe { poot_xrt_bo_map(handle.as_ptr()) }.cast::<u8>();
        match NonNull::new(map) {
            Some(map) => Ok(XrtBo {
                handle,
                map: HostMap::new(map, bytes),
            }),
            None => {
                // SAFETY: `handle` was just created and is not used again.
                unsafe { poot_xrt_bo_free(handle.as_ptr()) };
                Err(XrtError::new(
                    "dmabuf import: the buffer object has no host mapping",
                ))
            }
        }
    }

    /// Parse and register `xclbin`, check that it declares `name`, and retain `instructions`. Opens no
    /// `xrt::hw_context` slot.
    pub(crate) fn register_kernel(
        &self,
        xclbin: &[u8],
        name: &str,
        instructions: &[u8],
    ) -> Result<XrtRegisteredKernel, XrtError> {
        let name_c = CString::new(name)
            .map_err(|_| XrtError::new("kernel load: the kernel name holds a NUL byte"))?;
        let mut err = [0u8; ERR_LEN];
        let mut arg_count = 0u32;
        // SAFETY: the pointers and lengths describe live slices; `name_c` is NUL-terminated; `arg_count`
        // and `err` are writable for what the shim writes.
        let handle = unsafe {
            poot_xrt_kernel_register(
                self.handle.as_ptr(),
                xclbin.as_ptr(),
                xclbin.len(),
                name_c.as_ptr(),
                instructions.as_ptr(),
                instructions.len(),
                &mut arg_count,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        NonNull::new(handle)
            .map(|handle| XrtRegisteredKernel { handle, arg_count })
            .ok_or_else(|| XrtError::from_buffer(&err))
    }

    /// Open one hardware context and upload the instruction stream for a registered kernel.
    pub(crate) fn open_context(
        &self,
        registered: &XrtRegisteredKernel,
    ) -> Result<XrtActiveContext, XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: both `self.handle` and `registered.handle` are live handles; `err` is writable for its
        // length.
        let handle = unsafe {
            poot_xrt_active_open(
                self.handle.as_ptr(),
                registered.handle.as_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        NonNull::new(handle)
            .map(|handle| XrtActiveContext {
                handle,
                #[cfg(any(test, feature = "test-support"))]
                runs_built: Rc::clone(&self.runs_built),
            })
            .ok_or_else(|| XrtError::from_buffer(&err))
    }
}

impl Drop for XrtDevice {
    fn drop(&mut self) {
        // SAFETY: the handle came from `poot_xrt_device_open` and is freed exactly once, here.
        unsafe { poot_xrt_device_free(self.handle.as_ptr()) };
    }
}

/// Borrow-guarded host view of an [`XrtBo`]'s mapped bytes (`!Send`, `!Sync`). Enforces at
/// runtime that no re-entrant `write`, `read`, or copy overlaps an active `&mut [u8]` slice handed
/// to a `write` closure, even when [`XrtBo`] is shared through `Rc` (`XdnaBuffer`).
struct HostMap {
    ptr: NonNull<u8>,
    len: usize,
    writing: Cell<bool>,
}

struct HostMapWriteLock<'a>(&'a Cell<bool>);

impl Drop for HostMapWriteLock<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

impl HostMap {
    fn new(ptr: NonNull<u8>, len: usize) -> Self {
        Self {
            ptr,
            len,
            writing: Cell::new(false),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn write(&self, range: std::ops::Range<usize>, fill: impl FnOnce(&mut [u8])) {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "range outside the buffer"
        );
        assert!(
            !self.writing.replace(true),
            "re-entrant write to XrtBo host mapping"
        );
        let _lock = HostMapWriteLock(&self.writing);
        // SAFETY: the range is inside the mapping, which holds at least `len` bytes and lives as
        // long as `self`. `HostMap` is `!Send + !Sync`, so this is the only thread that can reach
        // the mapping, and `writing` + `_lock` prevent any re-entrant `write`, `read`, or copy
        // from aliasing this `&mut [u8]` while `fill` runs.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(range.start), range.len())
        };
        fill(bytes);
    }

    fn read(&self, offset: usize, out: &mut [u8]) {
        assert!(
            !self.writing.get(),
            "re-entrant read of XrtBo host mapping while a write is active"
        );
        assert!(
            offset <= self.len && out.len() <= self.len - offset,
            "range outside the buffer"
        );
        // SAFETY: `writing` is false so no `&mut [u8]` into `self.ptr` exists; `out` is a distinct
        // host allocation, so the ranges cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.as_ptr().add(offset),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }

    fn copy_from(&self, src: &HostMap) {
        assert!(
            !self.writing.get() && !src.writing.get(),
            "re-entrant copy on XrtBo host mapping while a write is active"
        );
        assert_eq!(
            self.len, src.len,
            "copy between buffers of different lengths"
        );
        // SAFETY: neither mapping has an active `&mut [u8]` borrow; both hold `len` bytes; `copy`
        // handles `src` and `self` being the same buffer.
        unsafe { std::ptr::copy(src.ptr.as_ptr(), self.ptr.as_ptr(), self.len) };
    }

    fn copy_range_from(&self, offset: usize, src: &HostMap, src_offset: usize, len: usize) {
        assert!(
            !self.writing.get() && !src.writing.get(),
            "re-entrant range copy on XrtBo host mapping while a write is active"
        );
        assert!(
            offset <= self.len && len <= self.len - offset,
            "destination range outside the buffer"
        );
        assert!(
            src_offset <= src.len && len <= src.len - src_offset,
            "source range outside the buffer"
        );
        // SAFETY: neither mapping has an active `&mut [u8]` borrow; both ranges are inside their
        // live mappings; `copy` handles overlap.
        unsafe {
            std::ptr::copy(
                src.ptr.as_ptr().add(src_offset),
                self.ptr.as_ptr().add(offset),
                len,
            );
        }
    }
}

/// One host-mapped buffer object. The mapping is the buffer's host view: the device reads and writes the same
/// pages, and [`XrtBo::sync_to_device`] / [`XrtBo::sync_from_device`] make each side's writes visible to the
/// other.
pub(crate) struct XrtBo {
    handle: NonNull<c_void>,
    map: HostMap,
}

impl XrtBo {
    /// The buffer's logical length in bytes (what `allocate` was asked for).
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Hand `fill` the mapping's `range` to write. The caller syncs the range to the device afterwards.
    /// `range` must lie inside the buffer, and `fill` must not re-entrantly access this buffer's
    /// mapping (enforced at runtime by [`HostMap`]'s borrow lock).
    pub(crate) fn write(&self, range: std::ops::Range<usize>, fill: impl FnOnce(&mut [u8])) {
        self.map.write(range, fill);
    }

    /// Copy the mapping's `offset..offset + out.len()` into `out`. The range must lie inside the buffer.
    pub(crate) fn read(&self, offset: usize, out: &mut [u8]) {
        self.map.read(offset, out);
    }

    /// Copy the whole of `src` over this buffer's mapping. Both are `len` bytes long.
    pub(crate) fn copy_from(&self, src: &XrtBo) {
        self.map.copy_from(&src.map);
    }

    /// Copy `len` bytes of `src`'s mapping, from `src_offset`, over this buffer's mapping from `offset`.
    /// Both ranges must lie inside their buffers; the two buffers may be the same one only if the ranges do
    /// not overlap meaningfully (the copy is a `memmove`, so overlap is safe, not useful).
    pub(crate) fn copy_range_from(
        &self,
        offset: usize,
        src: &XrtBo,
        src_offset: usize,
        len: usize,
    ) {
        self.map.copy_range_from(offset, &src.map, src_offset, len);
    }

    /// Make the host's writes to `offset..offset + size` visible to the device.
    pub(crate) fn sync_to_device(&self, offset: usize, size: usize) -> Result<(), XrtError> {
        self.sync(true, offset, size)
    }

    /// Make the device's writes to `offset..offset + size` visible to the host.
    pub(crate) fn sync_from_device(&self, offset: usize, size: usize) -> Result<(), XrtError> {
        self.sync(false, offset, size)
    }

    fn sync(&self, to_device: bool, offset: usize, size: usize) -> Result<(), XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `handle` is live; the C++ shim bounds-checks `[offset, offset + size)` against the slice's
        // `bo->size` before forwarding `bo->offset + offset` to XRT.
        let status = unsafe {
            poot_xrt_bo_sync(
                self.handle.as_ptr(),
                i32::from(to_device),
                size,
                offset,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(XrtError::from_buffer(&err))
        }
    }
}

impl Drop for XrtBo {
    fn drop(&mut self) {
        // SAFETY: the handle came from `poot_xrt_bo_alloc` or `poot_xrt_bo_import_dmabuf` and is freed
        // exactly once, here.
        unsafe { poot_xrt_bo_free(self.handle.as_ptr()) };
    }
}

/// Minimal `amdxdna` hardware context for timing an empty command submission + timeline syncobj wait at open.
pub(crate) struct XrtWaitProbe {
    handle: NonNull<c_void>,
}

impl XrtWaitProbe {
    pub(crate) fn open(index: u32) -> Result<Self, XrtError> {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `err` is writable for `ERR_LEN` bytes.
        let handle = unsafe { poot_xrt_wait_probe_open(index, err.as_mut_ptr().cast(), err.len()) };
        NonNull::new(handle)
            .map(|handle| Self { handle })
            .ok_or_else(|| XrtError::from_buffer(&err))
    }

    pub(crate) fn step(&self, timeout: Duration) -> Result<(), XrtError> {
        let mut err = [0u8; ERR_LEN];
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: `self.handle` is live and `err` is writable for `ERR_LEN` bytes.
        let status = unsafe {
            poot_xrt_wait_probe_step(
                self.handle.as_ptr(),
                timeout_ns,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(XrtError::from_buffer(&err))
        }
    }
}

impl Drop for XrtWaitProbe {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from `poot_xrt_wait_probe_open` and is freed exactly once, here.
        unsafe { poot_xrt_wait_probe_free(self.handle.as_ptr()) };
    }
}

/// A registered kernel: its parsed and registered xclbin, kernel name, instruction bytes and declared
/// argument count. Holds no `xrt::hw_context` slot.
pub(crate) struct XrtRegisteredKernel {
    handle: NonNull<c_void>,
    arg_count: u32,
}

impl XrtRegisteredKernel {
    /// The number of arguments the xclbin declares for this kernel (opcode, instruction buffer, its length
    /// and the data buffers).
    pub(crate) fn arg_count(&self) -> u32 {
        self.arg_count
    }
}

impl Drop for XrtRegisteredKernel {
    fn drop(&mut self) {
        // SAFETY: the handle came from `poot_xrt_kernel_register` and is freed exactly once, here.
        unsafe { poot_xrt_kernel_unregister(self.handle.as_ptr()) };
    }
}

/// One resident hardware context (`xrt::hw_context`), its kernel handle and its uploaded instruction buffer.
/// Dropping it releases the hardware context synchronously (unless a timed-out run wedged it).
pub(crate) struct XrtActiveContext {
    handle: NonNull<c_void>,
    #[cfg(any(test, feature = "test-support"))]
    runs_built: Rc<Cell<u64>>,
}

impl Drop for XrtActiveContext {
    fn drop(&mut self) {
        // SAFETY: the handle came from `poot_xrt_active_open` and is freed exactly once, here.
        unsafe { poot_xrt_active_free(self.handle.as_ptr()) };
    }
}

/// One run object (`xrt::run`) of an active hardware context over fixed buffers (argument slots 3.., in
/// order): its arguments are set once, here, and every [`XrtRun::start_and_wait`] runs it again. It shares
/// its active context so the context cannot be freed while a run handle exists; owning slots drop all run
/// handles before releasing the context so `AMDXDNA_DESTROY_HWCTX` runs synchronously on eviction.
pub(crate) struct XrtRun {
    handle: NonNull<c_void>,
    active: Rc<XrtActiveContext>,
}

impl XrtRun {
    pub(crate) fn new(active: Rc<XrtActiveContext>, buffers: &[&XrtBo]) -> Result<Self, XrtError> {
        let handles: Vec<*mut c_void> = buffers.iter().map(|bo| bo.handle.as_ptr()).collect();
        let mut err = [0u8; ERR_LEN];
        // SAFETY: the active context handle is live; `handles` holds live buffer handles for the length it
        // is passed with, and the shim takes its own reference to each buffer.
        let handle = unsafe {
            poot_xrt_run_new(
                active.handle.as_ptr(),
                handles.as_ptr(),
                handles.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| XrtError::from_buffer(&err))?;
        #[cfg(any(test, feature = "test-support"))]
        active.runs_built.set(active.runs_built.get() + 1);
        Ok(Self { handle, active })
    }

    /// Run once and wait up to `timeout_us` microseconds for a successful completion. A timeout and a
    /// non-success completion are both errors that mark the run object abandoned: any later call on it is
    /// refused by the shim before starting, and the device that owns it is poisoned. `blocked` is increased
    /// by the time the call waited for the started command (zero when refused before starting), whatever the
    /// outcome.
    pub(crate) fn start_and_wait(
        &self,
        timeout_us: u64,
        blocked: &mut Duration,
    ) -> Result<(), XrtError> {
        let mut err = [0u8; ERR_LEN];
        let mut waited_ns = 0u64;
        // SAFETY: both handles are live and the run was built from this active context. The handle is not
        // `Sync` and this call returns only when its wait has ended, so no second start overlaps this one; a
        // run the shim abandoned in flight is covered by the copy it leaks. `waited_ns` is a valid
        // out-pointer.
        let status = unsafe {
            poot_xrt_run_start_and_wait(
                self.active.handle.as_ptr(),
                self.handle.as_ptr(),
                timeout_us,
                &mut waited_ns,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        *blocked += Duration::from_nanos(waited_ns);
        if status == 0 {
            Ok(())
        } else {
            Err(XrtError::from_buffer(&err))
        }
    }
}

impl Drop for XrtRun {
    fn drop(&mut self) {
        // SAFETY: the handle came from `poot_xrt_run_new` and is freed exactly once, here, before this
        // value's share of the active context is released.
        unsafe { poot_xrt_run_free(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn poot_xrt_test_zero_mapped_bo(
            map: *mut c_void,
            size: usize,
            err: *mut c_char,
            err_len: usize,
        ) -> i32;
        fn poot_xrt_test_check_timeout_us(timeout_us: u64, err: *mut c_char, err_len: usize)
        -> i32;
        fn poot_xrt_test_check_u32_len(
            len: usize,
            out: *mut u32,
            err: *mut c_char,
            err_len: usize,
        ) -> i32;
    }

    /// A failing XRT call hands its message back through the buffer the call was given, bounded by the length it was
    /// passed: opening a device index no NPU has reports the shim's `device open:` text.
    ///
    /// Mutation: pass `0` instead of `err.len()` in [`XrtDevice::open`]; the shim writes no message and this row sees
    /// an empty one.
    #[test]
    fn a_missing_device_reports_the_shims_message_through_the_buffer() {
        let error = XrtDevice::open(u32::MAX)
            .err()
            .expect("no NPU has index u32::MAX");
        let message = error.to_string();
        assert!(message.starts_with("device open: "), "got {message:?}");
        assert!(message.len() < ERR_LEN, "got {} bytes", message.len());
    }

    /// POOT-1729: an [`XrtRun`] whose start missed its deadline is marked abandoned by the C++ shim, and any
    /// second [`XrtRun::start_and_wait`] on that handle is deterministically refused before `xrt::run::start`
    /// with zero wait time, independent of `XdnaDevice`'s own poison flag. A fresh context on `/dev/accel/accel0`
    /// afterwards runs the same linked kernel bit-exact.
    ///
    /// Mutation: omit the `if (r->abandoned)` guard at the top of `poot_xrt_run_start_and_wait`; the second
    /// start reaches `xrt::run::start` instead of returning `"kernel run: cannot restart an abandoned XRT run"`.
    #[test]
    fn an_abandoned_run_is_refused_before_it_starts_again() {
        use std::fs::File;
        use std::num::{NonZeroU64, NonZeroUsize};

        use poot_codegen::{CodegenTarget, KernelCache, Toolchain};
        use poot_kernelgen::{
            BodyLimits, Fold, FusedInput, FusedKernel, FusedScalarOp, KernelRequest, Layout,
            LeafId, LeafTy, PointwiseForm, PointwiseSpec, ViewOperand,
        };
        use poot_npu_artifacts::{AieBinding, AieShapeAbi};
        use poot_runtime_common::DeviceBackend;
        use poot_runtime_common::device_skip::{fail_if_required, open_or_skip};
        use poot_target::{AieTargetId, ArgAccess, BufferStorage};

        const N: usize = 6;

        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open("/tmp/poot-npu.lock")
            .expect("open the NPU lock file");
        lock.lock().expect("take the NPU lock");

        let get = |name: &str| std::env::var(name).ok();
        for variable in ["POOT_AIE_LLC", "POOT_AIE_IRON"] {
            if get(variable).is_none() {
                let missing = format!("${variable} is unset (run under `nix develop .#npu`)");
                let reason = fail_if_required(DeviceBackend::Npu, get, missing);
                eprintln!("POOT-SKIP: NPU toolchain unavailable: {reason}");
                return;
            }
        }
        let Some(device) = open_or_skip(DeviceBackend::Npu, XrtDevice::open(0)) else {
            return;
        };

        let shape = vec![N];
        let operand = || ViewOperand {
            shape: shape.clone(),
            layout: Layout::contiguous(&shape),
        };
        let leaf = |index| FusedInput::Leaf(LeafId::new(index));
        let request = KernelRequest::Pointwise(PointwiseSpec {
            out_shape: shape.clone(),
            numel: N,
            leaves: vec![operand(), operand()],
            kernel: FusedKernel::one_step(
                FusedScalarOp::Binary(poot_kernel_ir::BinOp::Add),
                vec![LeafTy::F32; 2],
                vec![leaf(0), leaf(1)],
            ),
            form: PointwiseForm::Float {
                fold: Fold {
                    numel: N,
                    two_d: false,
                    width: 256,
                },
            },
        });
        let limits = BodyLimits {
            max_instructions: NonZeroUsize::new(4096).unwrap(),
            max_locals: NonZeroUsize::new(256).unwrap(),
        };
        let generated = poot_kernelgen::serialized_schedule(&request, &limits).unwrap();
        let bindings = generated
            .accesses
            .iter()
            .enumerate()
            .map(|(index, access_info)| {
                let access = if access_info.writes {
                    ArgAccess::Write
                } else {
                    ArgAccess::Read
                };
                AieBinding::new(
                    index,
                    BufferStorage::f32(),
                    access,
                    &[N as u64],
                    access_info.accessed,
                )
                .unwrap()
            })
            .collect();
        let abi = AieShapeAbi::new(bindings).unwrap();
        let dir = poot_test_util::unique_temp_path("npu-xrt-abandoned-run");
        std::fs::create_dir_all(&*dir).unwrap();
        let compiled = crate::compile_aie(
            &[(&generated.body).into()],
            &crate::test_support::single_tile_recipe(AieTargetId::Xdna2, &abi),
            &Toolchain::from_env(),
            &KernelCache::at(dir.join("cache"), CodegenTarget::AieCore),
            NonZeroU64::new(1 << 24).unwrap(),
        )
        .unwrap_or_else(|e| panic!("the real Peano and IRON toolchain links the add: {e}"));
        assert!(
            compiled.artifact.instructions().len() >= 4,
            "a linked artifact has an instruction stream"
        );

        let registered = device
            .register_kernel(
                compiled.artifact.xclbin(),
                "MLIR_AIE",
                compiled.artifact.instructions(),
            )
            .expect("register linked add");

        let alloc_arenas = |dev: &XrtDevice| -> Vec<XrtBo> {
            let arenas: Vec<XrtBo> = abi
                .arenas()
                .iter()
                .map(|arena| {
                    let bytes = arena.elements() as usize * arena.element().byte_width();
                    dev.alloc(bytes).expect("allocate arena")
                })
                .collect();
            let input_bytes: Vec<u8> = (0..N)
                .map(|i| (i + 1) as f32)
                .chain((0..N).map(|i| 10.0 * (i + 1) as f32))
                .flat_map(f32::to_le_bytes)
                .collect();
            arenas[0].write(0..input_bytes.len(), |dst| {
                dst.copy_from_slice(&input_bytes)
            });
            arenas[0]
                .sync_to_device(0, input_bytes.len())
                .expect("sync read arena");
            arenas
        };

        let abandoned_arenas = alloc_arenas(&device);
        let abandoned_refs: Vec<&XrtBo> = abandoned_arenas.iter().collect();
        let active = Rc::new(device.open_context(&registered).expect("open hw_context"));
        let run = XrtRun::new(Rc::clone(&active), &abandoned_refs).expect("build XrtRun");

        let mut first_blocked = Duration::ZERO;
        let first_err = run
            .start_and_wait(1, &mut first_blocked)
            .expect_err("1 us deadline misses completion");
        assert_eq!(first_err.to_string(), "kernel run: timed out after 1 us");
        assert!(
            !first_blocked.is_zero(),
            "the timed-out start recorded its wait: {first_blocked:?}"
        );

        // Let the short 6-element stream (~30 us) finish on `/dev/accel/accel0` before touching the run again.
        std::thread::sleep(Duration::from_millis(20));

        let mut second_blocked = Duration::ZERO;
        let second_err = run
            .start_and_wait(5_000_000, &mut second_blocked)
            .expect_err("an abandoned XrtRun must be refused before starting again");
        assert_eq!(
            second_err.to_string(),
            "kernel run: cannot restart an abandoned XRT run"
        );
        assert!(
            second_blocked.is_zero(),
            "refused before r->run.start(), so waited_ns must be zero: {second_blocked:?}"
        );

        // A fresh context on the same NPU runs the kernel bit-exact afterwards.
        let healthy_arenas = alloc_arenas(&device);
        let healthy_refs: Vec<&XrtBo> = healthy_arenas.iter().collect();
        let healthy_active = Rc::new(
            device
                .open_context(&registered)
                .expect("open fresh hw_context"),
        );
        let healthy_run = XrtRun::new(healthy_active, &healthy_refs).expect("build fresh XrtRun");
        let mut healthy_blocked = Duration::ZERO;
        healthy_run
            .start_and_wait(5_000_000, &mut healthy_blocked)
            .expect("fresh run completes cleanly");
        assert!(!healthy_blocked.is_zero());
        healthy_arenas[1]
            .sync_from_device(0, N * 4)
            .expect("sync output arena");
        let mut out_bytes = [0u8; N * 4];
        healthy_arenas[1].read(0, &mut out_bytes);
        let got: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let want: Vec<f32> = (0..N).map(|i| 11.0 * (i + 1) as f32).collect();
        assert_eq!(got, want);
    }

    /// POOT-1748 (P2-02, SC-001): `XrtBo`'s host mapping borrow lock refuses re-entrant `write`,
    /// `read`, and `copy_from` while a `write` closure holds `&mut [u8]`, and releases the lock on
    /// panic unwind so later writes succeed.
    ///
    /// Mutation: remove the `self.writing.replace(true)` check in `HostMap::write`; re-entrant
    /// `map.write` succeeds without panicking (aliasing `&mut [u8]`) and this row goes red.
    #[test]
    fn xrt_bo_host_map_refuses_reentrant_aliasing_and_recovers_after_panic() {
        let mut backing = [0u8; 16];
        let map = HostMap::new(NonNull::new(backing.as_mut_ptr()).unwrap(), backing.len());

        let mut other_backing = [0x5Au8; 16];
        let other = HostMap::new(
            NonNull::new(other_backing.as_mut_ptr()).unwrap(),
            other_backing.len(),
        );

        let mut reentrant_write_panicked = false;
        let mut reentrant_read_panicked = false;
        let mut reentrant_copy_panicked = false;

        map.write(0..16, |dst| {
            reentrant_write_panicked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    map.write(0..16, |inner| inner.fill(0x11));
                }))
                .is_err();
            reentrant_read_panicked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut tmp = [0u8; 4];
                    map.read(0, &mut tmp);
                }))
                .is_err();
            reentrant_copy_panicked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    map.copy_from(&other);
                }))
                .is_err();
            dst.fill(0x33);
        });

        assert!(
            reentrant_write_panicked,
            "re-entrant write must be refused by the borrow lock"
        );
        assert!(
            reentrant_read_panicked,
            "re-entrant read during write must be refused by the borrow lock"
        );
        assert!(
            reentrant_copy_panicked,
            "re-entrant copy_from during write must be refused by the borrow lock"
        );

        let mut read_back = [0u8; 16];
        map.read(0, &mut read_back);
        assert_eq!(read_back, [0x33; 16]);

        // Unwinding from `fill` must reset the borrow lock so subsequent writes succeed.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map.write(0..16, |_| panic!("simulated fill panic"));
        }));
        assert!(unwound.is_err());

        map.write(0..16, |dst| dst.fill(0x77));
        map.read(0, &mut read_back);
        assert_eq!(read_back, [0x77; 16]);
    }

    /// POOT-1748 (P2-03, SC-002): `poot_xrt_bo_alloc`'s `zero_mapped_bo` checks `map == nullptr`
    /// and returns a typed error before `std::memset`, while zeroing valid buffers normally.
    ///
    /// Mutation: remove `if (map == nullptr)` in `zero_mapped_bo` (`xrt_shim.cpp`); passing null
    /// with size 1 dereferences null inside `std::memset` (SIGSEGV) and this row goes red.
    #[test]
    fn poot_xrt_bo_alloc_null_map_is_rejected_before_memset() {
        let mut err = [0u8; ERR_LEN];
        // SAFETY: `err` is writable for `ERR_LEN` bytes; testing explicit null-map rejection.
        let status = unsafe {
            poot_xrt_test_zero_mapped_bo(
                std::ptr::null_mut(),
                1,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        assert_ne!(status, 0, "null map must be rejected before memset");
        let msg = XrtError::from_buffer(&err).to_string();
        assert!(
            msg.contains("no host mapping"),
            "expected null-map message, got {msg:?}"
        );

        // Positive control: a non-null buffer is zeroed cleanly.
        let mut buf = [0xAAu8; 8];
        // SAFETY: `buf` is writable for `buf.len()` bytes and `err` for `ERR_LEN` bytes.
        let status = unsafe {
            poot_xrt_test_zero_mapped_bo(
                buf.as_mut_ptr().cast(),
                buf.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        assert_eq!(status, 0);
        assert_eq!(buf, [0u8; 8]);
    }

    /// POOT-1748 (P2-10, SC-002): `xrt_shim.cpp` bounds-checks `timeout_us > INT64_MAX`, `u32`
    /// length narrowing (`arg_count` / `instruction_bytes`), and `int` run argument count before
    /// any narrowing `static_cast`.
    ///
    /// Mutation: remove the `timeout_us > max_us` / `len > UINT32_MAX` / `n > max_int - 3` checks
    /// in `xrt_shim.cpp`; overflow inputs are accepted (returning 0 or wrapping) and this row goes red.
    #[test]
    fn xrt_shim_rejects_timeout_and_length_narrowing_overflows() {
        let mut err = [0u8; ERR_LEN];
        let max_signed = i64::MAX as u64;

        // 1. Timeout bounds: INT64_MAX accepted, INT64_MAX + 1 and u64::MAX rejected.
        // SAFETY: `err` is writable for `ERR_LEN` bytes.
        let ok = unsafe {
            poot_xrt_test_check_timeout_us(max_signed, err.as_mut_ptr().cast(), err.len())
        };
        assert_eq!(ok, 0, "INT64_MAX timeout_us must be accepted");

        for bad_timeout in [max_signed + 1, u64::MAX] {
            let mut waited_ns = 123u64;
            // SAFETY: `checked_timeout_us` runs before dereferencing `active`/`run`, and `waited_ns`
            // / `err` are valid writable buffers.
            let status = unsafe {
                poot_xrt_run_start_and_wait(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    bad_timeout,
                    &mut waited_ns,
                    err.as_mut_ptr().cast(),
                    err.len(),
                )
            };
            assert_ne!(status, 0, "timeout_us={bad_timeout} must be rejected");
            assert_eq!(waited_ns, 0);
            let msg = XrtError::from_buffer(&err).to_string();
            assert!(
                msg.contains("INT64_MAX"),
                "timeout_us={bad_timeout}: unexpected error {msg:?}"
            );
        }

        // 2. u32 vector-length narrowing (`arg_count` / `instruction_bytes`).
        let mut out = 0u32;
        // SAFETY: `out` and `err` are valid writable buffers for this test call.
        let ok = unsafe {
            poot_xrt_test_check_u32_len(
                u32::MAX as usize,
                &mut out,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        assert_eq!(ok, 0);
        assert_eq!(out, u32::MAX);

        if usize::BITS > 32 {
            let over = (u32::MAX as usize) + 1;
            // SAFETY: `out` and `err` are valid writable buffers for this test call.
            let bad = unsafe {
                poot_xrt_test_check_u32_len(over, &mut out, err.as_mut_ptr().cast(), err.len())
            };
            assert_ne!(bad, 0, "length {over} > u32::MAX must be rejected");
            let msg = XrtError::from_buffer(&err).to_string();
            assert!(
                msg.contains("UINT32_MAX"),
                "unexpected u32 overflow message: {msg:?}"
            );
        }

        // 3. `poot_xrt_run_new` argument index overflow (`3 + i` narrowing to `int`).
        let over_args = (i32::MAX as usize) - 2;
        // SAFETY: `checked_run_arg_count` runs before dereferencing `active`/`bos`; `err` is valid.
        let handle = unsafe {
            poot_xrt_run_new(
                std::ptr::null_mut(),
                std::ptr::null(),
                over_args,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        assert!(
            handle.is_null(),
            "run buffer count {over_args} overflowing int must be rejected"
        );
        let msg = XrtError::from_buffer(&err).to_string();
        assert!(
            msg.contains("overflows int argument index"),
            "unexpected run arg overflow message: {msg:?}"
        );
    }
}
