use crate::PacketBlock;
use crate::aql::{AqlRingWriter, LiveAqlChunkSink};
use crate::context::{
    Abandoned, DevicePoison, DeviceTiming, Held, PendingSubmission, WaitFailure, ticks_to_duration,
};
use crate::error::check;
use crate::owner::ResourceOwner;
use crate::{DispatchSpan, RocmBuffer, RocmContext, RocmError, bindings, ffi, publication};
use object::read::elf::ElfFile;
use object::{LittleEndian, Object, ObjectSection, ObjectSymbol};
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use std::ffi::c_void;
use std::sync::Arc;

/// How long [`RocmContext::wait_completion_bounded`] polls a completion signal before it falls back to
/// blocked waits. Covers a decode step's replay (~7ms for a 924-packet granite MoE step) and every
/// small readback.
const COMPLETION_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_millis(50);

/// How [`await_below_one`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Awaited {
    /// The signal reached 0.
    Completed,
    /// The signal turned negative: `hsa_ext_amd.h` specifies that `hsa_amd_memory_async_copy`
    /// reports an asynchronous error by setting `completion_signal` to a negative number.
    SignaledError(i64),
    /// The timeout elapsed first.
    TimedOut,
    /// The device reported a fault, so the signal will not drop.
    DeviceLost,
}

/// The wait policy of [`RocmContext::wait_completion_bounded`], over the signal's two reads: polls
/// `load` (a relaxed signal load) for `spin_window`, then repeats `blocked` (a bounded blocked wait that
/// returns the signal value) until the signal reaches 0 ([`Awaited::Completed`]), turns negative
/// ([`Awaited::SignaledError`]), `device_lost` reports a fault ([`Awaited::DeviceLost`]) or
/// `timeout` elapses ([`Awaited::TimedOut`]). The spin window is clamped by `timeout`, so a zero
/// timeout never spins.
/// A signal that drops inside the window never reaches `blocked`, which on this stack sleeps its whole
/// hint even for a finished signal.
pub(crate) fn await_below_one(
    timeout: std::time::Duration,
    spin_window: std::time::Duration,
    mut load: impl FnMut() -> i64,
    mut blocked: impl FnMut() -> i64,
    device_lost: impl Fn() -> bool,
) -> Awaited {
    let start = std::time::Instant::now();
    let spin_window = spin_window.min(timeout);
    while start.elapsed() < spin_window {
        let value = load();
        if value == 0 {
            // Pairs with the device's release store of the signal: what the packet or copy wrote is
            // visible to the caller's reads.
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            return Awaited::Completed;
        }
        if value < 0 {
            return Awaited::SignaledError(value);
        }
        if device_lost() {
            return Awaited::DeviceLost;
        }
        std::hint::spin_loop();
    }
    loop {
        let value = blocked();
        if value == 0 {
            return Awaited::Completed;
        }
        if value < 0 {
            return Awaited::SignaledError(value);
        }
        if device_lost() {
            return Awaited::DeviceLost;
        }
        if start.elapsed() >= timeout {
            return Awaited::TimedOut;
        }
    }
}

/// Walk the HSACO ELF and return (name, file offset) for every `.kd` (kernel descriptor) symbol.
/// Used by `load_hsaco` to patch `kernel_code_properties` bit 3 (ENABLE_SGPR_KERNARG_SEGMENT_PTR) of
/// every kernel before the runtime copies the HSACO bytes.
pub(crate) fn find_kd_offsets(hsaco: &[u8]) -> Vec<(String, usize)> {
    let Ok(elf): Result<ElfFile<object::elf::FileHeader64<LittleEndian>, &'_ [u8]>, _> =
        ElfFile::parse(hsaco)
    else {
        return Vec::new();
    };
    elf.symbols()
        .filter_map(|s| {
            let name = s.name().ok()?.to_string();
            if !name.ends_with(".kd") {
                return None;
            }
            let section_idx = s.section_index()?;
            let section = elf.section_by_index(section_idx).ok()?;
            let (sec_off, sec_len) = section.file_range()?;
            let sym_rel = s.address().checked_sub(section.address())?;
            if sym_rel >= sec_len {
                return None;
            }
            let file_off = usize::try_from(sec_off.checked_add(sym_rel)?).ok()?;
            Some((name, file_off))
        })
        .collect()
}

pub(crate) fn kernel_symbol_matches(discovered: &str, requested: &str) -> bool {
    discovered == requested
        || discovered.strip_suffix(".kd") == Some(requested)
        || requested.strip_suffix(".kd") == Some(discovered)
}

/// Hardware VGPR allocation granularity encoded in the granulated workitem VGPR count of an AMDHSA
/// kernel descriptor: `8` on wave32 and on unified architectural+accumulator VGPR CDNA2/CDNA3/CDNA4 ISAs
/// (`gfx90a`, `gfx94*`, `gfx95*`), `4` on older wave64 ISAs.
pub(crate) fn kd_vgpr_granule(isa_name: &str, wavefront: u32) -> u32 {
    if wavefront == 32 {
        return 8;
    }
    let unified_agpr = poot_target::AmdArch::from_isa_name(isa_name, wavefront).is_ok_and(|arch| {
        let mcpu = arch.mcpu();
        mcpu == "gfx90a" || mcpu.starts_with("gfx94") || mcpu.starts_with("gfx95")
    });
    if unified_agpr { 8 } else { 4 }
}

#[cfg(test)]
mod vgpr_granule_tests {
    use super::kd_vgpr_granule;

    #[test]
    fn kd_vgpr_granule_matches_amdgpu_isa_rules() {
        assert_eq!(kd_vgpr_granule("amdgcn-amd-amdhsa--gfx1151", 32), 8);
        assert_eq!(kd_vgpr_granule("amdgcn-amd-amdhsa--gfx942", 64), 8);
        assert_eq!(
            kd_vgpr_granule("amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-", 64),
            8
        );
        assert_eq!(kd_vgpr_granule("amdgcn-amd-amdhsa--gfx950", 64), 8);
        assert_eq!(kd_vgpr_granule("amdgcn-amd-amdhsa--gfx908", 64), 4);
        assert_eq!(kd_vgpr_granule("amdgcn-amd-amdhsa--gfx906", 64), 4);
    }
}

/// A loaded HSACO + the kernel handle needed to dispatch it. The executable owns the runtime-allocated
/// kernel_object handle and the loaded code object; drop destroys the executable, unless a timed-out
/// wait on the creating runtime means a hung packet may still run its code.
pub struct HsacoModule {
    /// The HSA executable that owns the loaded code object + kernel_object handle.
    pub(crate) exec: bindings::hsa_executable_t,
    /// Runtime-allocated `kernel_object` handle (from `HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT`).
    /// Goes in the AQL packet's `kernel_object` field.
    pub(crate) kernel_object: u64,
    /// Kernarg buffer size in bytes (from the kernel descriptor).
    pub kernarg_size: u32,
    /// Group segment (LDS) size in bytes (from the kernel descriptor).
    pub group_segment_size: u32,
    /// Private segment (scratch) size in bytes per work-item (from the kernel descriptor).
    pub private_segment_size: u32,
    /// Hardware-allocated VGPR count per work-item, read from the `.kd` kernel descriptor
    /// (`None` if no `.kd` descriptor was found).
    pub(crate) vgpr_count: Option<u32>,
    /// Exact KERNEL symbol selected while loading this single-kernel module.
    pub(crate) kernel_symbol: String,
    /// The originating initialized HSA runtime and executable-destruction authority.
    pub(crate) owner: Arc<dyn ResourceOwner>,
    /// Set once a timed-out submission of the originating runtime may still run this code object.
    pub(crate) poison: DevicePoison,
    /// The argument schema copied from the [`poot_codegen::CompiledKernel`] `load_hsaco` loaded
    /// this module from (card 608): `lookup_kernel` carries it into
    /// [`KernelHandle`], the only place this crate can still check a dispatch's bound buffers against it,
    /// since a ROCm kernarg is one opaque byte blob by the time it reaches [`RocmContext::dispatch`].
    pub(crate) args: Arc<[poot_codegen::ArgSchema]>,
}

impl std::fmt::Debug for HsacoModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HsacoModule")
            .field("exec", &format_args!("0x{:x}", self.exec.handle))
            .field("kernel_object", &format_args!("0x{:x}", self.kernel_object))
            .field("kernarg_size", &self.kernarg_size)
            .field("group_segment_size", &self.group_segment_size)
            .field("private_segment_size", &self.private_segment_size)
            .field("kernel_symbol", &self.kernel_symbol)
            .finish()
    }
}

impl Drop for HsacoModule {
    fn drop(&mut self) {
        if self.exec.handle != 0 && !self.poison.is_poisoned() {
            self.owner.destroy_executable(self.exec);
        }
    }
}

/// Resources acquired while constructing one [`HsacoModule`]. Until `finish` moves the executable
/// into the returned module, every early return drops this value and unwinds all handles: no packet
/// can reference an executable that was never returned.
pub(crate) struct ModuleConstruction {
    pub(crate) owner: Arc<dyn ResourceOwner>,
    pub(crate) poison: DevicePoison,
    pub(crate) reader: Option<bindings::hsa_code_object_reader_t>,
    pub(crate) executable: Option<bindings::hsa_executable_t>,
}

/// Kernel descriptor metadata queried from a loaded HSACO executable symbol and its `.kd` entry.
pub(crate) struct KernelDescriptorInfo {
    pub(crate) kernel_object: u64,
    pub(crate) kernarg_size: u32,
    pub(crate) group_segment_size: u32,
    pub(crate) private_segment_size: u32,
    pub(crate) vgpr_count: Option<u32>,
}

impl ModuleConstruction {
    pub(crate) fn new(owner: Arc<dyn ResourceOwner>, poison: DevicePoison) -> Self {
        Self {
            owner,
            poison,
            reader: None,
            executable: None,
        }
    }

    pub(crate) fn finish(
        mut self,
        info: KernelDescriptorInfo,
        kernel_symbol: String,
        args: Arc<[poot_codegen::ArgSchema]>,
    ) -> HsacoModule {
        let exec = self
            .executable
            .take()
            .expect("module construction finished without an executable");
        HsacoModule {
            exec,
            kernel_object: info.kernel_object,
            kernarg_size: info.kernarg_size,
            group_segment_size: info.group_segment_size,
            private_segment_size: info.private_segment_size,
            vgpr_count: info.vgpr_count,
            kernel_symbol,
            owner: Arc::clone(&self.owner),
            poison: self.poison.clone(),
            args,
        }
    }
}

impl Drop for ModuleConstruction {
    fn drop(&mut self) {
        if let Some(executable) = self.executable.take() {
            self.owner.destroy_executable(executable);
        }
        if let Some(reader) = self.reader.take() {
            self.owner.destroy_reader(reader);
        }
    }
}

/// Context passed to `for_each_cb` (the `hsa_executable_iterate_symbols` callback), carrying the
/// `hsa_executable_symbol_get_info` function pointer used to query each symbol's kind and name.
pub(crate) struct LookupCtx {
    pub(crate) funcs: *const ffi::Funcs,
    pub(crate) data: *mut c_void,
}

/// Iterate-symbols callback. Records the first KERNEL-kind symbol name (and the first with a `.kd`
/// suffix if present). One kernel is loaded per HSACO, so the first match is the only one.
///
/// # Safety
///
/// `data` must point to a live [`LookupCtx`] whose `funcs` table is live and whose `data` points to
/// an `(Option<String>, Option<String>)` nothing else accesses during the call.
unsafe extern "C" fn for_each_cb(
    _exec: bindings::hsa_executable_t,
    sym: bindings::hsa_executable_symbol_t,
    data: *mut c_void,
) -> bindings::hsa_status_t {
    // SAFETY: `data` is the live `LookupCtx` `load_hsaco` passed (function contract).
    let ctx = unsafe { &*(data as *const LookupCtx) };
    let mut kind: u32 = 0;
    // SAFETY: `ctx.funcs` is live; `HSA_EXECUTABLE_SYMBOL_INFO_TYPE` writes a 4-byte enum into `kind`.
    let s = unsafe {
        ((*ctx.funcs).hsa_executable_symbol_get_info)(
            sym,
            bindings::HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
            &mut kind as *mut u32 as *mut c_void,
        )
    };
    if s != bindings::HSA_STATUS_SUCCESS {
        return s;
    }
    if kind == bindings::HSA_SYMBOL_KIND_KERNEL {
        tracing::trace!("for_each_cb: found KERNEL, querying name");
        let mut name_length: u32 = 0;
        // SAFETY: `ctx.funcs` is live; NAME_LENGTH writes a `uint32_t` into `name_length`.
        let s1 = unsafe {
            ((*ctx.funcs).hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH,
                &mut name_length as *mut u32 as *mut c_void,
            )
        };
        if s1 != bindings::HSA_STATUS_SUCCESS {
            return s1;
        }
        // The name is `name_length` bytes; the extra zero byte terminates it.
        let mut name_buf = vec![0u8; name_length as usize + 1];
        // SAFETY: `ctx.funcs` is live; NAME writes `name_length` bytes into `name_buf`, which holds one
        // more.
        let s2 = unsafe {
            ((*ctx.funcs).hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_NAME,
                name_buf.as_mut_ptr() as *mut c_void,
            )
        };
        if s2 == bindings::HSA_STATUS_SUCCESS {
            let nul = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();
            tracing::trace!(?name, "for_each_cb: symbol name");
            // SAFETY: `ctx.data` points to the name pair only this callback accesses (function contract).
            let state = unsafe { &mut *(ctx.data as *mut (Option<String>, Option<String>)) };
            if state.0.is_none() {
                state.0 = Some(name.clone());
            }
            if name.ends_with(".kd") && state.1.is_none() {
                state.1 = Some(name);
            }
        } else {
            tracing::trace!(
                status = format_args!("0x{s2:x}"),
                "for_each_cb: name query failed"
            );
        }
    } else {
        tracing::trace!(kind, "for_each_cb: skipping non-KERNEL symbol");
    }
    bindings::HSA_STATUS_SUCCESS
}

impl RocmContext {
    /// Load a poot-emitted HSACO blob through the standard HSA Foundation API:
    /// `hsa_executable_load_agent_code_object` with a `hsa_code_object_reader_t` (the V4 code-object
    /// flow; the legacy `hsa_executable_load_code_object` does not accept V4 readers).
    ///
    /// The kernel symbol in V4 code objects is `<kernel>.kd` (e.g. `add.kd`); the runtime allocates the
    /// `kernel_object` handle when the code object loads, and it is queried via
    /// `hsa_executable_symbol_get_info(..., KERNEL_OBJECT, ...)`.
    ///
    /// The returned `HsacoModule` owns the `hsa_executable_t`; `Drop` destroys it.
    ///
    /// `kernel` must be a compiler-produced [`poot_codegen::CompiledKernel`] (card 608): the only
    /// safe way to reach this call with kernel bytes at all, since a `CompiledKernel`'s only constructor
    /// is `unsafe` and `poot-codegen` is its one caller (see the crate doc for the compile-fail proof).
    /// Returns [`RocmError::WrongKernelTarget`] if `kernel` was compiled for another backend.
    pub fn load_hsaco(
        &self,
        kernel: &poot_codegen::CompiledKernel,
    ) -> Result<Arc<HsacoModule>, RocmError> {
        let poot_codegen::KernelCode::Hsaco(hsaco) = kernel.code() else {
            return Err(RocmError::WrongKernelTarget {
                actual: kernel.target(),
            });
        };
        let mut construction =
            ModuleConstruction::new(self.resource_owner(), self.timeouts.device_poison());
        // 0. Ensure `kernel_code_properties.ENABLE_SGPR_KERNARG_SEGMENT_PTR` (bit 3) is set for every
        // kernel. LLVM 22 for gfx1151/AMDHSA already sets it (observed `kernel_code_properties = 0x0408`:
        // bit 3 = KERNARG, bit 10 = WAVEFRONT_SIZE32), so this patch is a safety net for compiler drift.
        //
        // Kernel descriptor layout (64-byte, Code Object V3, AMDHSAKernelDescriptor.h):
        //   +48: compute_pgm_rsrc1 (u32)
        //   +52: compute_pgm_rsrc2 (u32)  (TGID_X_EN at bit 7, USER_SGPR_COUNT at bits 1-5)
        //   +56: kernel_code_properties (u16)  (ENABLE_SGPR_KERNARG_SEGMENT_PTR at bit 3)
        //
        // kernel_code_properties is at +56, not +52: patching +52 corrupts
        // compute_pgm_rsrc2.USER_SGPR_COUNT, so workgroup_id_x reads as 0 in multi-workgroup dispatches.
        // LLVM sets TGID_X_EN itself; do not touch it.
        let mut patched = hsaco.to_vec();
        let kd_offsets = find_kd_offsets(&patched);
        if kd_offsets.is_empty() {
            tracing::warn!("no .kd symbols found for properties-patch pass; dispatch may fail");
        } else {
            for (_name, kd_off) in &kd_offsets {
                let props_off = kd_off + 56; // kernel_code_properties, NOT compute_pgm_rsrc2 (+52)
                if patched.len() >= props_off + 2 {
                    let props = u16::from_le_bytes([patched[props_off], patched[props_off + 1]]);
                    const ENABLE_SGPR_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
                    let new_props = props | ENABLE_SGPR_KERNARG_SEGMENT_PTR;
                    patched[props_off] = (new_props & 0xff) as u8;
                    patched[props_off + 1] = (new_props >> 8) as u8;
                    tracing::trace!(
                        kd_off = format_args!("0x{kd_off:x}"),
                        props = format_args!("{props:#06x}"),
                        new_props = format_args!("{new_props:#06x}"),
                        "patched kd kernel_code_properties",
                    );
                }
            }
        }
        // 1. Wrap the HSACO bytes in a code-object reader.
        let mut reader = bindings::hsa_code_object_reader_t { handle: 0 };
        // SAFETY: `patched` outlives the reader, which `construction` destroys before returning.
        unsafe {
            check((self.hsa.funcs.hsa_code_object_reader_create_from_memory)(
                patched.as_ptr() as *const c_void,
                patched.len(),
                &mut reader,
            ))?;
        }
        construction.reader = Some(reader);
        // 2. Create an executable (unfrozen) on the GPU agent.
        let mut exec = bindings::hsa_executable_t { handle: 0 };
        // SAFETY: null options are allowed; `exec` is a valid out-pointer.
        unsafe {
            check((self.hsa.funcs.hsa_executable_create_alt)(
                bindings::HSA_PROFILE_FULL,
                bindings::HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                std::ptr::null(),
                &mut exec,
            ))?;
        }
        construction.executable = Some(exec);
        // 3. Load the code object. The runtime allocates its own kernel_object handle for the kernel
        // descriptor; queried below.
        // SAFETY: `exec` and `reader` are live handles just created; null options and a null
        // loaded-code-object out-pointer are allowed.
        unsafe {
            check((self.hsa.funcs.hsa_executable_load_agent_code_object)(
                exec,
                self.gpu_agent,
                reader,
                std::ptr::null(),
                std::ptr::null_mut(),
            ))?;
        }
        // 4. Freeze the executable so further lookups + dispatches are valid.
        // SAFETY: `exec` is live; null options are allowed.
        unsafe {
            check((self.hsa.funcs.hsa_executable_freeze)(
                exec,
                std::ptr::null(),
            ))?;
        }
        // 5. Discover the kernel symbol name: one kernel per module, so take the first KERNEL-kind symbol
        // (preferring the `.kd`-suffixed one).
        let mut state: (Option<String>, Option<String>) = (None, None);
        let ctx = LookupCtx {
            funcs: &self.hsa.funcs,
            data: &mut state as *mut _ as *mut c_void,
        };
        let cb: bindings::hsa_executable_iterate_symbols_cb_t = Some(for_each_cb);
        // SAFETY: the iteration is synchronous, and `ctx` (with the table and `state` it points to)
        // outlives it, meeting `for_each_cb`'s contract.
        unsafe {
            check((self.hsa.funcs.hsa_executable_iterate_symbols)(
                exec,
                cb,
                &ctx as *const _ as *mut c_void,
            ))?;
        }
        let sym_name = state.1.or(state.0).ok_or(RocmError::NoKernelSymbol)?;
        tracing::trace!(?sym_name, "load_hsaco: found kernel symbol");
        // 6. Look up the kernel symbol by name.
        let mut sym = bindings::hsa_executable_symbol_t { handle: 0 };
        let agent = self.gpu_agent;
        let cname = std::ffi::CString::new(sym_name.as_bytes()).unwrap();
        // SAFETY: `exec` is live and frozen; `cname` is NUL-terminated; `agent` and `sym` are valid
        // for the call.
        unsafe {
            check((self.hsa.funcs.hsa_executable_get_symbol_by_name)(
                exec,
                cname.as_ptr(),
                &agent,
                &mut sym,
            ))?;
        }
        // 7. Query the kernel_object handle (runtime-allocated; what we put in AQL packets).
        let mut kernel_object: u64 = 0;
        let mut kernarg_size: u32 = 0;
        let mut group_segment_size: u32 = 0;
        let mut private_segment_size: u32 = 0;
        // SAFETY: `sym` is a live kernel symbol; KERNEL_OBJECT writes a `uint64_t` and the three
        // segment-size attributes a `uint32_t` each, into locals of those types.
        unsafe {
            check((self.hsa.funcs.hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                &mut kernel_object as *mut u64 as *mut c_void,
            ))?;
            check((self.hsa.funcs.hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                &mut kernarg_size as *mut u32 as *mut c_void,
            ))?;
            check((self.hsa.funcs.hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                &mut group_segment_size as *mut u32 as *mut c_void,
            ))?;
            check((self.hsa.funcs.hsa_executable_symbol_get_info)(
                sym,
                bindings::HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                &mut private_segment_size as *mut u32 as *mut c_void,
            ))?;
        }
        tracing::info!(
            "load_hsaco: {} bytes, kernel={} kernel_object=0x{:x} kernarg={} group={} private={}",
            hsaco.len(),
            sym_name,
            kernel_object,
            kernarg_size,
            group_segment_size,
            private_segment_size,
        );
        // 8. Read allocated VGPRs from the selected kernel's `.kd` descriptor (compute_pgm_rsrc1
        // at offset +48, bits 0..=5 = GRANULATED_WORKITEM_VGPR_COUNT; granule is 8 on wave32 and on
        // unified-AGPR CDNA2/3/4 ISAs, and 4 on older wave64 ISAs).
        let vgpr_count = kd_offsets
            .iter()
            .find(|(name, _)| kernel_symbol_matches(name, &sym_name))
            .or_else(|| kd_offsets.first())
            .and_then(|(_, kd_off)| {
                let rsrc1_off = kd_off + 48;
                let bytes: [u8; 4] = patched.get(rsrc1_off..rsrc1_off + 4)?.try_into().ok()?;
                let rsrc1 = u32::from_le_bytes(bytes);
                let granulated = rsrc1 & 0x3f;
                let granule = kd_vgpr_granule(&self.isa_name, self.wavefront);
                Some((granulated + 1) * granule)
            });
        // 9. Transfer the executable to the module. Dropping `construction` destroys the reader; the
        // executable is owned by the returned module.
        Ok(Arc::new(construction.finish(
            KernelDescriptorInfo {
                kernel_object,
                kernarg_size,
                group_segment_size,
                private_segment_size,
                vgpr_count,
            },
            sym_name,
            Arc::from(kernel.args()),
        )))
    }

    /// Look up a kernel symbol in a loaded module. `HsacoModule` already holds the runtime-allocated
    /// `kernel_object` handle (`HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT`), so this is constant-time.
    pub fn lookup_kernel(
        &self,
        module: &Arc<HsacoModule>,
        kernel: &str,
    ) -> Result<KernelHandle, RocmError> {
        if !kernel_symbol_matches(&module.kernel_symbol, kernel) {
            return Err(RocmError::KernelSymbolMismatch {
                loaded: module.kernel_symbol.clone(),
                requested: kernel.to_string(),
            });
        }
        // The runtime allocated `kernel_object` for the exact symbol at load; after the identity check
        // above, the handle shares the module, so the code object lives as long as any handle does.
        Ok(KernelHandle {
            module: Arc::clone(module),
        })
    }

    /// Shared bounded completion wait for `dispatch`, an enqueued block and `dma_copy`. Polls
    /// `hsa_signal_wait_scacquire` in short chunks (not one `timeout_hint = u64::MAX` wait) so a lost
    /// completion signal surfaces as `QueueWaitTimeout` instead of an infinite host spin.
    ///
    /// The per-attempt `timeout_hint` is 1ms, not 1s: on gfx1151 this stack does not return from
    /// `hsa_signal_wait_scacquire` when the signal drops mid-wait - it sleeps the full hint
    /// (measured ~1.00-1.08s per wait with a 1s hint, for both `BLOCKED` and `ACTIVE`). Captured
    /// olmo2 decode then measured ~2.3s/token (replay wait + argmax wait) vs ~0.44 tok/s reported.
    /// A 1ms hint bounds the wake latency; the wall-clock loop below still enforces
    /// [`RocmContext::wait_timeout`] across attempts.
    ///
    /// Because this stack's blocked wait costs the full hint even for a signal that has already
    /// dropped (~1.05ms measured per 4-byte readback), the first [`COMPLETION_SPIN_WINDOW`] polls the
    /// signal instead (the same busy-wait `synchronize` uses): a small DMA readback completes in
    /// microseconds, and one blocked wait each made a granite-3.0-1b-a400m decode step (72
    /// validation-lane reads) cost ~75ms of sleeping. A wait that outlasts the window falls back to
    /// the blocked wait, so a long replay does not hold a core.
    ///
    /// The signal is released only on proven completion: on success (signal value below 1) it is
    /// destroyed and `held` is handed back, so the caller may read and then drop it. When the wait
    /// gives up, the signal and `held` move to the context's leak list, because the packet or copy
    /// may still use them, and the runtime is poisoned, so no allocation or code object of it is
    /// released (see [`DevicePoison`]). The error is [`RocmContext::give_up`]'s: a lost device, or
    /// `Err(RocmError::QueueWaitTimeout(effective_timeout, tag))`. The bound is the typed
    /// [`RocmContextOptions::wait_timeout`] this context was constructed with (Card 548).
    pub(crate) fn wait_completion_bounded(
        &self,
        completion: bindings::hsa_signal_t,
        tag: &'static str,
        held: Held,
    ) -> Result<Held, RocmError> {
        if let Err(failure) = self.await_signal(completion) {
            return Err(self.give_up(
                failure,
                tag,
                [Abandoned {
                    signal: completion,
                    held,
                }],
            ));
        }
        // SAFETY: the packet or copy has completed, so nothing uses `completion` any more; it is
        // destroyed once.
        unsafe {
            let _ = (self.hsa.funcs.hsa_signal_destroy)(completion);
        }
        Ok(held)
    }

    /// Wait for `completion` to reach 0, under the context's bound. A negative value is reported
    /// as [`WaitFailure::SignaledError`] (`hsa_ext_amd.h`'s asynchronous error contract). The signal
    /// is left as it is: the caller destroys it on success, or abandons it with what it covers.
    pub(crate) fn await_signal(
        &self,
        completion: bindings::hsa_signal_t,
    ) -> Result<(), WaitFailure> {
        let started = std::time::Instant::now();
        let awaited = await_below_one(
            self.wait_timeout,
            COMPLETION_SPIN_WINDOW,
            // SAFETY: `completion` is a live signal this context created and has not destroyed.
            || unsafe { (self.hsa.funcs.hsa_signal_load_relaxed)(completion) },
            // SAFETY: as above.
            || unsafe {
                (self.hsa.funcs.hsa_signal_wait_scacquire)(
                    completion,
                    bindings::HSA_SIGNAL_CONDITION_LT,
                    1,
                    // 1ms per-attempt timeout_hint: this stack sleeps the full hint before
                    // re-reading the signal, so a long hint is a fixed latency per dispatch.
                    1_000_000,
                    bindings::HSA_WAIT_STATE_BLOCKED,
                )
            },
            || self.timeouts.fault().is_some(),
        );
        self.record_blocked(started.elapsed());
        match awaited {
            Awaited::Completed => Ok(()),
            Awaited::SignaledError(value) => Err(WaitFailure::SignaledError(value)),
            Awaited::TimedOut => Err(WaitFailure::TimedOut),
            Awaited::DeviceLost => Err(self
                .timeouts
                .fault()
                .map_or(WaitFailure::TimedOut, WaitFailure::Lost)),
        }
    }

    /// Dispatch a single kernel and wait on its completion signal. `kernarg` was built by
    /// [`Self::bind_kernarg`] (the `(ptr, i64 len, ptr, i64 len, ...)` sequence for slice-bearing
    /// kernels). `grid_x * grid_y * grid_z` work-items in `block_x * block_y * block_z` blocks (the
    /// workgroup size; 64 or 128 for gfx1151).
    ///
    /// The packet goes through the same publisher as a replayed graph (a one-packet batch), the one
    /// place that writes the body with an `INVALID` header and release-stores the header last. If the
    /// wait times out the context is poisoned, and the kernarg allocation, the data allocations it
    /// points at and the kernel's code object stay alive whatever the caller does with its own
    /// handles (see [`Self::wait_completion_bounded`]).
    ///
    /// `elements` is `kernarg`'s packed buffers' native element kinds, in kernarg slot order, checked with
    /// the geometry before any submission, as [`Self::prepare_dispatch`] checks them.
    pub fn dispatch(
        &self,
        kernel: &KernelHandle,
        kernarg: &BoundKernarg,
        elements: &[poot_target::ElementKind],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<(), RocmError> {
        let prepared = self.prepare("dispatch", kernel, kernarg, elements, grid, block)?;
        self.enqueue(&PacketBlock::new([prepared]), "dispatch")?;
        self.complete_pending("dispatch")
    }

    /// Enqueue `block` with a single doorbell ring per chunk, without waiting for it. Its packets are copied
    /// into the ring, then the doorbell rung once; the CP processes them in order (BARRIER bit set). Only the
    /// last packet has a completion signal (on a context built with
    /// [`RocmContextOptions::device_timing`] every packet has its own); otherwise earlier ones use
    /// `HSA_SIGNAL_INVALID`. The batch is complete only after [`Self::synchronize`] (or any call that
    /// synchronizes first, like [`Self::read_bytes`]) returns: until then the batch holds the block, and so
    /// each dispatch's code object, kernarg and every data buffer it binds, whatever the caller does with its
    /// own handles, and enqueues of later batches order after this one behind the barrier. The block was
    /// checked when it was prepared ([`Self::prepare_dispatch`]); nothing is checked per dispatch here.
    ///
    /// When the batch exceeds half the queue size it is dispatched in chunks, spinning on `read_index`
    /// until each fits. Returns the number of physical AQL batch submissions (doorbell rings), which
    /// exceeds one when the block does not fit in a single chunk.
    pub fn enqueue_block(&self, block: &PacketBlock) -> Result<usize, RocmError> {
        if block.is_empty() {
            return Ok(0);
        }
        self.enqueue(block, "enqueue_block")
    }

    /// Publish the packets of `block` (not empty) through the queue's publication contract and record the
    /// last packet's completion signal as pending; [`Self::complete_pending`] waits on it through
    /// `wait_completion_bounded`, so a lost signal surfaces as `QueueWaitTimeout` instead of an
    /// infinite host spin (the card-188 batched-serve hang, likely the card-186 gemma4-MoE hang).
    /// Returns the number of physical submissions.
    ///
    /// A poisoned context is refused before the queue is touched. Once the publisher has reserved ring
    /// slots, a failure (the queue-space wait timing out) can leave packets in flight and a slot reserved but
    /// never published, so it leaks the completion signal like a timed-out completion wait and poisons the
    /// context.
    fn enqueue(&self, block: &PacketBlock, tag: &'static str) -> Result<usize, RocmError> {
        self.ensure_no_active_host_write(tag)?;
        self.ensure_not_poisoned(tag)?;
        // The packets read what upload copies wrote: every copy in flight lands before any is published.
        self.drain_uploads(tag)?;

        // Create a completion signal for the last packet, initialised to 1; the packet decrements it.
        // A timed context also gives every earlier packet its own, so the profiler can report each
        // dispatch's start and end.
        let timed_packets = if self.device_timing.is_some() {
            block.len() - 1
        } else {
            0
        };
        let mut dispatch_signals = Vec::with_capacity(timed_packets);
        for _ in 0..timed_packets {
            match self.create_signal() {
                Ok(signal) => dispatch_signals.push(signal),
                Err(error) => {
                    self.destroy_unpublished(&dispatch_signals);
                    return Err(error);
                }
            }
        }
        let completion = match self.create_signal() {
            Ok(signal) => signal,
            Err(error) => {
                self.destroy_unpublished(&dispatch_signals);
                return Err(error);
            }
        };

        let q = self.queue_layout();
        let queue_size = q.size as u64;
        let ring = q.base_address as *mut bindings::hsa_kernel_dispatch_packet_t;

        let mut publisher = LiveAqlChunkSink {
            context: self,
            queue: self.queue,
            doorbell: q.doorbell_signal,
            writer: AqlRingWriter {
                packets: block.packets(),
                completion,
                dispatch_signals: &dispatch_signals,
                ring,
            },
        };
        let published = publication::publish_chunks(block.len(), queue_size, &mut publisher);
        let batch = PendingSubmission {
            signal: completion,
            held: Held {
                staging: None,
                shared_staging: None,
                block: Some(block.clone()),
                dispatch_signals,
            },
        };
        match published {
            Ok(physical_submissions) => {
                self.lock_pending().push(batch);
                Ok(physical_submissions)
            }
            // Earlier chunks may be running and read what the whole batch holds, so all of it is
            // abandoned, and a loss reports all of it.
            Err(failure) => Err(self.give_up(failure, "upload back-pressure", [batch.into()])),
        }
    }

    /// Dispatch a single cooperative kernel on the agent's `HSA_QUEUE_TYPE_COOPERATIVE` queue and
    /// wait for completion (POOT-1070, spec POOT-1069). Checks the driver-witnessed co-residency
    /// capacity (`cooperative_occupancy`) before touching any queue and refuses with
    /// [`RocmError::CooperativeUnsupported`], [`RocmError::CooperativeInvalidGeometry`], or
    /// [`RocmError::CooperativeExceedsCoResidency`] whenever co-residency cannot be guaranteed.
    ///
    /// `grid` is in workgroups (not work-items); `workgroup` is in work-items per workgroup.
    pub fn dispatch_cooperative(
        &self,
        kernel: &KernelHandle,
        kernarg: &BoundKernarg,
        elements: &[poot_target::ElementKind],
        grid: [u32; 3],
        workgroup: [u32; 3],
    ) -> Result<(), RocmError> {
        self.ensure_no_active_host_write("dispatch_cooperative")?;
        self.ensure_not_poisoned("dispatch_cooperative")?;
        if grid.contains(&0) || workgroup.contains(&0) {
            return Err(RocmError::CooperativeInvalidGeometry { grid, workgroup });
        }
        let (compute_units, blocks_per_cu) = self.cooperative_occupancy(kernel, workgroup)?;
        let requested_blocks = u64::from(grid[0])
            .saturating_mul(u64::from(grid[1]))
            .saturating_mul(u64::from(grid[2]));
        let max_blocks = compute_units.saturating_mul(blocks_per_cu);
        if max_blocks == 0 || requested_blocks > u64::from(max_blocks) {
            return Err(RocmError::CooperativeExceedsCoResidency {
                requested_blocks,
                max_blocks,
                compute_units,
                blocks_per_cu,
            });
        }
        let (Some(gx), Some(gy), Some(gz)) = (
            grid[0].checked_mul(workgroup[0]),
            grid[1].checked_mul(workgroup[1]),
            grid[2].checked_mul(workgroup[2]),
        ) else {
            return Err(RocmError::CooperativeInvalidGeometry { grid, workgroup });
        };
        let prepared = self.prepare(
            "dispatch_cooperative",
            kernel,
            kernarg,
            elements,
            (gx, gy, gz),
            (workgroup[0], workgroup[1], workgroup[2]),
        )?;
        // Order after any prior ordinary dispatches and staged uploads.
        self.complete_pending("dispatch_cooperative")?;
        self.drain_uploads("dispatch_cooperative")?;

        let coop_queue = self.get_or_create_cooperative_queue()?;
        let completion = self.create_signal()?;
        let block = PacketBlock::new([prepared]);
        // SAFETY: `coop_queue` is the live validated cooperative queue owned by `self`.
        let q = unsafe { &*(coop_queue as *const crate::queue::QueueLayout) };
        let queue_size = u64::from(q.size);
        let ring = q.base_address as *mut bindings::hsa_kernel_dispatch_packet_t;
        let mut publisher = LiveAqlChunkSink {
            context: self,
            queue: coop_queue,
            doorbell: q.doorbell_signal,
            writer: AqlRingWriter {
                packets: block.packets(),
                completion,
                dispatch_signals: &[],
                ring,
            },
        };
        let published = publication::publish_chunks(block.len(), queue_size, &mut publisher);
        let held = Held {
            staging: None,
            shared_staging: None,
            block: Some(block),
            dispatch_signals: Vec::new(),
        };
        if let Err(failure) = published {
            return Err(self.give_up(
                failure,
                "dispatch_cooperative",
                [Abandoned {
                    signal: completion,
                    held,
                }],
            ));
        }
        self.batch_waits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Err(failure) = self.await_signal(completion) {
            return Err(self.give_up(
                failure,
                "dispatch_cooperative",
                [Abandoned {
                    signal: completion,
                    held,
                }],
            ));
        }
        self.release_completed_batch(completion, &held)
    }

    /// Wait for every enqueued batch (the replays since the last completion) with one bounded wait
    /// on the newest batch's completion signal, then release them all. Every packet carries the
    /// BARRIER bit, so the newest batch's last packet completing proves every earlier packet did,
    /// and the earlier batches' signals need no wait of their own. `tag` names the caller in a
    /// timeout.
    ///
    /// When the wait gives up, every pending batch moves to the leak list with the poison, like a lone
    /// batch of [`Self::wait_completion_bounded`], and only then is the error built.
    pub(crate) fn complete_pending(&self, tag: &'static str) -> Result<(), RocmError> {
        let mut batches = std::mem::take(&mut *self.lock_pending());
        let Some(newest) = batches.pop() else {
            return Ok(());
        };
        self.batch_waits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let waited = self.await_signal(newest.signal);
        let batches = batches.into_iter().chain([newest]);
        if let Err(failure) = waited {
            return Err(self.give_up(failure, tag, batches.map(Abandoned::from)));
        }
        // The newest batch completed behind a barrier, so every earlier packet completed and
        // nothing uses any of these signals once their times are read.
        let mut result = Ok(());
        for batch in batches {
            let released = self.release_completed_batch(batch.signal, &batch.held);
            result = result.and(released);
        }
        result
    }

    fn create_signal(&self) -> Result<bindings::hsa_signal_t, RocmError> {
        let mut signal = bindings::hsa_signal_t { handle: 0 };
        // SAFETY: zero consumers with a null list is allowed; `signal` is a valid out-pointer.
        unsafe {
            check((self.hsa.funcs.hsa_signal_create)(
                1,
                0,
                std::ptr::null(),
                &mut signal,
            ))?;
        }
        Ok(signal)
    }

    /// Destroy signals no packet was ever published with.
    fn destroy_unpublished(&self, signals: &[bindings::hsa_signal_t]) {
        for &signal in signals {
            // SAFETY: no published packet references `signal`; destroyed once.
            unsafe {
                let _ = (self.hsa.funcs.hsa_signal_destroy)(signal);
            }
        }
    }

    /// Release a completed batch's signals: on a timed context first record each packet's device span
    /// (in packet order), then destroy every signal even if a read failed, returning the first failure.
    fn release_completed_batch(
        &self,
        final_signal: bindings::hsa_signal_t,
        held: &Held,
    ) -> Result<(), RocmError> {
        let mut result = Ok(());
        for &signal in held.dispatch_signals.iter().chain([&final_signal]) {
            if let Some(timing) = &self.device_timing {
                match self.read_dispatch_span(timing, signal) {
                    Ok(span) => timing
                        .spans
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(span),
                    Err(error) => result = result.and(Err(error)),
                }
            }
            // SAFETY: the packet carrying `signal` has completed, so nothing uses it; destroyed once.
            unsafe {
                let _ = (self.hsa.funcs.hsa_signal_destroy)(signal);
            }
        }
        result
    }

    fn read_dispatch_span(
        &self,
        timing: &DeviceTiming,
        signal: bindings::hsa_signal_t,
    ) -> Result<DispatchSpan, RocmError> {
        let mut time = bindings::hsa_amd_profiling_dispatch_time_t::default();
        // SAFETY: `signal` completed a packet dispatched on the profiled queue and is still live;
        // `time` is a valid out-pointer.
        unsafe {
            check((self.hsa.funcs.hsa_amd_profiling_get_dispatch_time)(
                self.gpu_agent,
                signal,
                &mut time,
            ))?;
        }
        Ok(DispatchSpan {
            start: ticks_to_duration(time.start, timing.ticks_per_second),
            end: ticks_to_duration(time.end, timing.ticks_per_second),
        })
    }

    /// The device spans of every dispatch completed since the last [`Self::clear_dispatch_spans`], in
    /// submission order. Empty on an untimed context. A batch's spans are recorded when
    /// [`Self::synchronize`] completes it, so read them after that.
    pub fn dispatch_spans(&self) -> Vec<DispatchSpan> {
        self.device_timing.as_ref().map_or_else(Vec::new, |timing| {
            timing
                .spans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        })
    }

    /// Forget the recorded dispatch spans (a new step starts).
    pub fn clear_dispatch_spans(&self) {
        if let Some(timing) = &self.device_timing {
            timing
                .spans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
    }

    /// The count of times the host has waited on the completion signal of enqueued kernel batches:
    /// one per [`Self::synchronize`] (or [`Self::dispatch`]) that had work to complete. Counted at
    /// the signal wait, so an enqueue that blocked on its own batch would show here whatever the
    /// caller does. The handle outlives the context's owner, so a test can read it while an engine
    /// owns the device. DMA transfers' own waits are not batches and are not counted.
    pub fn batch_waits(&self) -> Arc<std::sync::atomic::AtomicU64> {
        Arc::clone(&self.batch_waits)
    }

    /// The host time spent blocked in the context's waits since it opened: every wait on a completion or
    /// copy signal, and every wait for room in the queue. A monotonic total, for a caller that takes the
    /// difference across a call.
    pub fn blocked_time(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(
            self.blocked_nanos
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Count one wait of `elapsed` into [`Self::blocked_time`].
    pub(crate) fn record_blocked(&self, elapsed: std::time::Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.blocked_nanos
            .fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether replays of this context time their packets: it was opened with
    /// [`RocmContextOptions::device_timing`].
    pub fn measures_device_time(&self) -> bool {
        self.device_timing.is_some()
    }
}

/// A kernel of a loaded [`HsacoModule`]: shares the module, so the code object its packets name by
/// address lives as long as any handle (or recording holding one) does.
///
/// The only constructor is [`RocmContext::lookup_kernel`], which takes a genuinely loaded module, so
/// safe code cannot forge a `kernel_object` that points an AQL packet at an arbitrary address. The handle
/// also carries the argument schema `load_hsaco` copied from the `CompiledKernel` it loaded (card 608),
/// so [`RocmContext::prepare_dispatch`] can check a dispatch's bound buffers before it is encoded, even
/// though a ROCm kernarg is one opaque byte blob by then.
///
/// ```compile_fail,E0451
/// fn forge(module: std::sync::Arc<poot_rocm_runtime::HsacoModule>) -> poot_rocm_runtime::KernelHandle {
///     poot_rocm_runtime::KernelHandle { module }
/// }
/// ```
///
/// The raw code-object address is not readable from outside the crate:
///
/// ```compile_fail,E0624
/// fn raw(kernel: &poot_rocm_runtime::KernelHandle) -> u64 {
///     kernel.kernel_object()
/// }
/// ```
#[derive(Clone, Debug)]
pub struct KernelHandle {
    module: Arc<HsacoModule>,
}

impl KernelHandle {
    /// The AQL packet's `kernel_object` field.
    pub(crate) fn kernel_object(&self) -> u64 {
        self.module.kernel_object
    }

    /// The kernel symbol the module was loaded for.
    pub(crate) fn symbol(&self) -> &str {
        &self.module.kernel_symbol
    }

    /// The kernarg buffer's required byte capacity.
    pub fn kernarg_size(&self) -> u32 {
        self.module.kernarg_size
    }

    /// The AQL packet's `group_segment_size` field.
    pub fn group_segment_size(&self) -> u32 {
        self.module.group_segment_size
    }

    /// The AQL packet's `private_segment_size` field.
    pub fn private_segment_size(&self) -> u32 {
        self.module.private_segment_size
    }

    /// Hardware-allocated VGPR count per work-item from the `.kd` descriptor, if present.
    pub(crate) fn vgpr_count(&self) -> Option<u32> {
        self.module.vgpr_count
    }

    /// This kernel's argument schema, one entry per data buffer it binds, in binding order (card 608):
    /// copied from the `CompiledKernel` `load_hsaco` loaded it from.
    pub fn args(&self) -> &[poot_codegen::ArgSchema] {
        &self.module.args
    }
}

/// A kernarg segment together with the data buffers whose device addresses it holds. The packet reads
/// both until its batch completes, so a recording owns this value (the PTX model): dropping the caller's
/// own handle to a bound buffer cannot free memory a recorded dispatch still addresses. Built only by
/// [`RocmContext::bind_kernarg`], the one place a buffer's address is written into a kernarg.
///
/// ```compile_fail,E0451
/// fn forge(kernarg: poot_rocm_runtime::RocmBuffer) -> poot_rocm_runtime::BoundKernarg {
///     poot_rocm_runtime::BoundKernarg { kernarg, buffers: Vec::new().into(), written: Vec::new().into() }
/// }
/// ```
#[derive(Clone)]
pub struct BoundKernarg {
    kernarg: RocmBuffer,
    /// Keeps each bound allocation alive for the kernarg's lifetime; read only to report a lost device
    /// ([`crate::InFlightReport`]).
    buffers: Arc<[RocmBuffer]>,
    /// The bytes written into the head of `kernarg`, which a lost device's report compares it with.
    written: Arc<[u8]>,
}

impl std::fmt::Debug for BoundKernarg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundKernarg")
            .field(
                "kernarg_ptr",
                &format_args!("0x{:x}", self.kernarg.device_ptr()),
            )
            .field("buffers", &self.buffers.len())
            .finish()
    }
}

impl BoundKernarg {
    pub(crate) fn kernarg(&self) -> &RocmBuffer {
        &self.kernarg
    }

    pub(crate) fn buffers(&self) -> &[RocmBuffer] {
        &self.buffers
    }

    pub(crate) fn written(&self) -> &[u8] {
        &self.written
    }
}

/// One kernel parameter of a dispatch: a window of `buffer` that starts `offset` bytes in and holds `len` elements in
/// the kernel body's own unit. The kernarg carries the address of the window's first byte; the recording keeps the
/// whole buffer alive.
#[derive(Clone, Copy)]
pub struct KernargSlot<'a> {
    /// The buffer the kernel reads or writes.
    pub buffer: &'a RocmBuffer,
    /// Byte offset of the window in `buffer`. The bound address must keep the device's binding alignment
    /// ([`poot_target::RAW_POINTER_BINDING_ALIGN`]), else [`RocmContext::bind_kernarg`] refuses.
    pub offset: u64,
    /// The length the kernel is told, in its own unit.
    pub len: u64,
}

impl<'a> KernargSlot<'a> {
    /// A window from the buffer's base.
    pub fn at_base(buffer: &'a RocmBuffer, len: u64) -> Self {
        Self {
            buffer,
            offset: 0,
            len,
        }
    }

    /// The device address of the window's first byte.
    fn address(&self) -> u64 {
        self.buffer.device_ptr() + self.offset
    }
}

impl RocmContext {
    /// Allocate a zeroed kernarg buffer of `size` bytes from the fine-grained kernarg-capable pool; it is
    /// freed when its last [`RocmBuffer`] handle drops and initialized through the context's selected
    /// host-write or DMA strategy.
    ///
    /// Crate-private: a kernarg's contents are device addresses, so safe code outside the crate builds
    /// one only through [`Self::bind_kernarg`], which keeps the addressed buffers alive with it.
    ///
    /// ```compile_fail,E0624
    /// fn raw(ctx: &poot_rocm_runtime::RocmContext) {
    ///     let _ = ctx.allocate_kernarg(16);
    /// }
    /// ```
    pub(crate) fn allocate_kernarg(&self, size: usize) -> Result<RocmBuffer, RocmError> {
        self.allocate_zeroed(
            "allocate_kernarg",
            size,
            BufferStorage::raw_bytes(),
            BufferRole::Meta,
        )
    }

    /// Build `kernel`'s kernarg segment from flat `(device pointer, length)` pairs, one per entry of
    /// `buffers` in the kernel's declared parameter order (the output last), where each pointer is the slot's
    /// window address (its buffer's plus its offset) and each length is in the kernel body's own unit. A window
    /// off the device's binding alignment is refused ([`RocmError::MisalignedBinding`]): the kernels read aligned
    /// groups of a parameter on that guarantee. The result owns the kernarg allocation and a clone of every bound
    /// buffer, so a recording of it keeps the data alive until it drops and its last batch completes.
    pub fn bind_kernarg(
        &self,
        kernel: &KernelHandle,
        buffers: &[KernargSlot<'_>],
    ) -> Result<BoundKernarg, RocmError> {
        // The alignment this runtime reports as `DeviceCaps::storage_offset_align`.
        let alignment = poot_target::RAW_POINTER_BINDING_ALIGN.get();
        if let Some((slot, bound)) = buffers
            .iter()
            .enumerate()
            .find(|(_, bound)| !bound.address().is_multiple_of(alignment))
        {
            return Err(RocmError::MisalignedBinding {
                op: "bind_kernarg",
                slot,
                address: bound.address(),
                alignment,
            });
        }
        let segment = kernel.kernarg_size() as usize;
        let required = buffers
            .len()
            .checked_mul(16)
            .filter(|&required| required <= segment)
            .ok_or(RocmError::KernargSlotsExceedSegment {
                op: "bind_kernarg",
                slots: buffers.len(),
                segment,
            })?;
        let kernarg = self.allocate_kernarg(segment)?;
        let mut bytes = vec![0u8; required];
        for (slot, bound) in buffers.iter().enumerate() {
            let at = slot * 16;
            bytes[at..at + 8].copy_from_slice(&bound.address().to_le_bytes());
            bytes[at + 8..at + 16].copy_from_slice(&bound.len.to_le_bytes());
        }
        self.write_raw_bytes(&kernarg, 0, &bytes)?;
        Ok(BoundKernarg {
            kernarg,
            buffers: buffers.iter().map(|bound| bound.buffer.clone()).collect(),
            written: bytes.into(),
        })
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl KernelHandle {
        /// A synthetic handle for tests that exercise AQL packet building or kernarg validation without a
        /// real HSA load. Not `pub`: production code only ever gets one from
        /// [`RocmContext::lookup_kernel`].
        pub(crate) fn for_test(
            kernel_object: u64,
            kernarg_size: u32,
            group_segment_size: u32,
            private_segment_size: u32,
            args: &[poot_codegen::ArgSchema],
        ) -> Self {
            let mut construction =
                ModuleConstruction::new(Arc::new(NoopOwner), DevicePoison::default());
            construction.executable = Some(bindings::hsa_executable_t { handle: 0 });
            KernelHandle {
                module: Arc::new(construction.finish(
                    KernelDescriptorInfo {
                        kernel_object,
                        kernarg_size,
                        group_segment_size,
                        private_segment_size,
                        vgpr_count: Some(32),
                    },
                    "kernel.kd".into(),
                    Arc::from(args),
                )),
            }
        }
    }

    /// An owner for synthetic modules: nothing was created, so nothing is released.
    struct NoopOwner;

    impl ResourceOwner for NoopOwner {
        fn free_memory(&self, _ptr: *mut c_void) -> bool {
            true
        }
        fn destroy_reader(&self, _reader: bindings::hsa_code_object_reader_t) {}
        fn destroy_executable(&self, _executable: bindings::hsa_executable_t) {}
    }
}
