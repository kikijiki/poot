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

#[cfg(any(test, feature = "test-support"))]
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
                map,
                len: bytes,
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
                map,
                len: bytes,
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

/// One host-mapped buffer object. The mapping is the buffer's host view: the device reads and writes the same
/// pages, and [`XrtBo::sync_to_device`] / [`XrtBo::sync_from_device`] make each side's writes visible to the
/// other.
pub(crate) struct XrtBo {
    handle: NonNull<c_void>,
    map: NonNull<u8>,
    len: usize,
}

impl XrtBo {
    /// The buffer's logical length in bytes (what `allocate` was asked for).
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Hand `fill` the mapping's `range` to write. The caller syncs the range to the device afterwards.
    /// `range` must lie inside the buffer.
    pub(crate) fn write(&self, range: std::ops::Range<usize>, fill: impl FnOnce(&mut [u8])) {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "range outside the buffer"
        );
        // SAFETY: the range is inside the mapping, which holds at least `len` bytes and lives as long as
        // `self`. The handles are not `Sync`, so this is the only thread that can reach the mapping, and no
        // slice of it is alive across this call: every accessor here creates one for its own duration.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(self.map.as_ptr().add(range.start), range.len())
        };
        fill(bytes);
    }

    /// Copy the mapping's `offset..offset + out.len()` into `out`. The range must lie inside the buffer.
    pub(crate) fn read(&self, offset: usize, out: &mut [u8]) {
        assert!(
            offset <= self.len && out.len() <= self.len - offset,
            "range outside the buffer"
        );
        // SAFETY: as for `write`; `out` is a distinct host allocation, so the ranges cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.map.as_ptr().add(offset),
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }

    /// Copy the whole of `src` over this buffer's mapping. Both are `len` bytes long.
    pub(crate) fn copy_from(&self, src: &XrtBo) {
        assert_eq!(
            self.len, src.len,
            "copy between buffers of different lengths"
        );
        // SAFETY: both mappings hold `len` bytes; `copy` handles `src` and `self` being the same buffer.
        unsafe { std::ptr::copy(src.map.as_ptr(), self.map.as_ptr(), self.len) };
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
        assert!(
            offset <= self.len && len <= self.len - offset,
            "destination range outside the buffer"
        );
        assert!(
            src_offset <= src.len && len <= src.len - src_offset,
            "source range outside the buffer"
        );
        // SAFETY: both ranges are inside their mappings, which live as long as the buffers; `copy` handles
        // overlap, so `src` and `self` being the same buffer is sound.
        unsafe {
            std::ptr::copy(
                src.map.as_ptr().add(src_offset),
                self.map.as_ptr().add(offset),
                len,
            );
        }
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
        use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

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
        let _ = NonZeroU32::new((compiled.artifact.instructions().len() / 4) as u32)
            .expect("a linked artifact has an instruction stream");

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
}
