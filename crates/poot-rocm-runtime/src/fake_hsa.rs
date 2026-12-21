//! Deterministic model-free fake HSA runtime for unit tests and device-layer fault injection:
//! exercises real `RocmContext` allocation, zeroing, upload ring, DMA download, queue drain and
//! quarantine/poison paths without requiring a GPU or `libhsa-runtime64.so.1`, and without sleeps
//! or timing races.

use crate::RocmContext;
use crate::bindings;
use crate::context::{TimeoutLeaks, UploadStrategy, memory_domain_for_agent};
use crate::discovery::AgentLimits;
use crate::ffi::{Funcs, Hsa};
use crate::owner::HsaRuntimeOwner;
use poot_runtime_common::MemoryCounters;
use poot_target::MemoryDomain;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

static SERIALIZE: Mutex<()> = Mutex::new(());
static STATE: Mutex<Option<FakeState>> = Mutex::new(None);

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "additional plans are used by poot-rocm-runtime unit tests"
    )
)]
pub(crate) enum CopyPlan {
    /// Defer copying `src -> dst` and decrementing the signal to `0` until the signal has been
    /// polled `polls` times.
    Deferred { polls: usize },
    /// Leave the copy signal permanently at `1`, never completing on poll.
    NeverCompletes,
    /// Return `HSA_STATUS_SUCCESS` synchronously, then set the completion signal to the
    /// negative `signal_value` on poll `polls` without completing the copy.
    AsyncError { polls: usize, signal_value: i64 },
    /// Return `status != HSA_STATUS_SUCCESS` synchronously from `hsa_amd_memory_async_copy`.
    SyncError { status: bindings::hsa_status_t },
}

struct PendingCopy {
    dst: usize,
    src: usize,
    size: usize,
    signal: u64,
    polls_remaining: usize,
    never_completes: bool,
    /// `None` => copy bytes and set signal to `0`; `Some(v)` => set signal to `v` (negative error).
    async_error: Option<i64>,
}

struct FakeSignal {
    value: i64,
}

/// Static 64-byte dummy backing for fake `hsa_queue_t` pointers so `&*ctx.queue` is always
/// aligned and valid without touching hardware.
static FAKE_QUEUE_STORAGE: [u64; 8] = [0; 8];

pub(crate) struct FakeState {
    next_signal: u64,
    signals: HashMap<u64, FakeSignal>,
    pub(crate) destroyed_signals: Vec<u64>,
    /// Pool allocations backed by 16-byte-aligned `Vec<u128>` initialized dirty (`0xA5`), paired
    /// with the logical allocation byte length.
    allocations: HashMap<usize, (Vec<u128>, usize)>,
    pub(crate) allocated_ptrs: Vec<usize>,
    pub(crate) freed_ptrs: Vec<usize>,
    locked_ptrs: HashSet<usize>,
    pub(crate) lock_calls: usize,
    pub(crate) unlocked_ptrs: Vec<usize>,
    pub(crate) destroyed_queues: Vec<usize>,
    pending_copies: Vec<PendingCopy>,
    copy_plans: VecDeque<CopyPlan>,
    default_plan: CopyPlan,
    pub(crate) copy_calls: usize,
    pub(crate) queue_read_polls: usize,
    on_queue_read_poll: Option<(u32, usize)>,
    on_signal_poll: Option<(u32, usize)>,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "inspection helpers are used by poot-rocm-runtime unit tests"
    )
)]
impl FakeState {
    fn new(default_plan: CopyPlan) -> Self {
        Self {
            next_signal: 1,
            signals: HashMap::new(),
            destroyed_signals: Vec::new(),
            allocations: HashMap::new(),
            allocated_ptrs: Vec::new(),
            freed_ptrs: Vec::new(),
            locked_ptrs: HashSet::new(),
            lock_calls: 0,
            unlocked_ptrs: Vec::new(),
            destroyed_queues: Vec::new(),
            pending_copies: Vec::new(),
            copy_plans: VecDeque::new(),
            default_plan,
            copy_calls: 0,
            queue_read_polls: 0,
            on_queue_read_poll: None,
            on_signal_poll: None,
        }
    }

    pub(crate) fn pending_copy_count(&self) -> usize {
        self.pending_copies.len()
    }

    pub(crate) fn locked_count(&self) -> usize {
        self.locked_ptrs.len()
    }

    pub(crate) fn allocation_bytes(&self, ptr: usize) -> Option<&[u8]> {
        self.allocations.get(&ptr).map(|(backing, len)| {
            // SAFETY: `backing` has at least `*len` bytes of initialized `u128` storage.
            unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), *len) }
        })
    }

    pub(crate) fn create_signal(&mut self, initial_value: i64) -> bindings::hsa_signal_t {
        let handle = self.next_signal;
        self.next_signal += 1;
        self.signals.insert(
            handle,
            FakeSignal {
                value: initial_value,
            },
        );
        bindings::hsa_signal_t { handle }
    }

    /// Arm a one-shot `queue_error_callback` invocation inside `fake_queue_load_read_index`.
    pub(crate) fn inject_queue_fault_on_read_poll(
        &mut self,
        status: u32,
        callback_data: *mut c_void,
    ) {
        self.on_queue_read_poll = Some((status, callback_data as usize));
    }

    /// Arm a one-shot `queue_error_callback` invocation inside the next signal poll.
    pub(crate) fn inject_queue_fault_on_signal_poll(
        &mut self,
        status: u32,
        callback_data: *mut c_void,
    ) {
        self.on_signal_poll = Some((status, callback_data as usize));
    }
}

pub(crate) struct FakeSession {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl FakeSession {
    pub(crate) fn start(default_plan: CopyPlan, plans: impl IntoIterator<Item = CopyPlan>) -> Self {
        let lock = SERIALIZE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut state = FakeState::new(default_plan);
        state.copy_plans.extend(plans);
        *STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(state);
        Self { _lock: lock }
    }

    pub(crate) fn with_state<R>(&self, f: impl FnOnce(&mut FakeState) -> R) -> R {
        let mut guard = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(guard.as_mut().expect("fake HSA session is active"))
    }

    pub(crate) fn context(&self, memory_domain: MemoryDomain) -> RocmContext {
        let upload_strategy = match memory_domain {
            MemoryDomain::Host => UploadStrategy::HostWrite,
            MemoryDomain::Local => UploadStrategy::Dma,
        };
        self.context_with(memory_domain == MemoryDomain::Host, upload_strategy)
    }

    pub(crate) fn context_with(
        &self,
        unified_memory: bool,
        upload_strategy: UploadStrategy,
    ) -> RocmContext {
        let queue_ptr = (&raw const FAKE_QUEUE_STORAGE as *const bindings::hsa_queue_t).cast_mut();
        RocmContext {
            hsa: Arc::new(HsaRuntimeOwner {
                hsa: Hsa::from_fake_funcs(fake_funcs()),
                memory: MemoryCounters::new(),
                uploads_in_flight: Mutex::default(),
            }),
            gpu_agent: bindings::hsa_agent_t { handle: 1 },
            isa_name: "amdgcn-amd-amdhsa--gfx1151".to_string(),
            wavefront: 32,
            fine_pool: bindings::hsa_amd_memory_pool_t { handle: 1 },
            coarse_pool: bindings::hsa_amd_memory_pool_t { handle: 2 },
            memory_domain: memory_domain_for_agent(unified_memory),
            upload_strategy,
            pci_address: poot_target::Queried::Unknown,
            queue: queue_ptr,
            cooperative_queue: std::cell::Cell::new(std::ptr::null_mut()),
            vram_total_bytes: 1 << 30,
            unified_memory,
            compute_units: Some(40),
            cooperative_queues: true,
            cooperative_compute_units: Some(40),
            max_waves_per_cu: Some(32),
            simds_per_cu: Some(2),
            limits: AgentLimits {
                workgroup_max_dim: [1024, 1024, 1024],
                workgroup_max_size: 1024,
                grid_max_dim: [u32::MAX, u32::MAX, u32::MAX],
                group_segment_bytes: 65_536,
            },
            timeouts: TimeoutLeaks::default(),
            pending: Mutex::default(),
            upload_ring: Mutex::default(),
            zero_source: Mutex::default(),
            batch_waits: Arc::default(),
            dispatch_checks: std::sync::atomic::AtomicU64::new(0),
            blocked_nanos: std::sync::atomic::AtomicU64::new(0),
            wait_timeout: std::time::Duration::from_secs(2),
            device_timing: None,
            links: None,
            active_host_writes: std::cell::Cell::new(0),
        }
    }
}

impl Drop for FakeSession {
    fn drop(&mut self) {
        *STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

fn poll_signal(signal: bindings::hsa_signal_t) -> i64 {
    let (value, injected_fault) = {
        let mut guard = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.as_mut() else {
            return 0;
        };
        let injected = state.on_signal_poll.take();
        let mut completed = Vec::new();
        for (idx, copy) in state.pending_copies.iter_mut().enumerate() {
            if copy.signal == signal.handle && !copy.never_completes {
                if copy.polls_remaining > 0 {
                    copy.polls_remaining -= 1;
                }
                if copy.polls_remaining == 0 {
                    completed.push(idx);
                }
            }
        }
        for idx in completed.into_iter().rev() {
            let copy = state.pending_copies.remove(idx);
            if let Some(err_val) = copy.async_error {
                if let Some(sig) = state.signals.get_mut(&copy.signal) {
                    sig.value = err_val;
                }
            } else {
                // SAFETY: `copy.src` and `copy.dst` come from live fake pool / staging allocations
                // of at least `copy.size` bytes and do not overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        copy.src as *const u8,
                        copy.dst as *mut u8,
                        copy.size,
                    );
                }
                if let Some(sig) = state.signals.get_mut(&copy.signal) {
                    sig.value -= 1;
                }
            }
        }
        let value = state.signals.get(&signal.handle).map_or(0, |s| s.value);
        (value, injected)
    };
    if let Some((status, callback_data)) = injected_fault {
        // SAFETY: `callback_data` came from `TimeoutLeaks::arm_queue_callback` for the live test context.
        unsafe {
            crate::queue::queue_error_callback(
                status,
                std::ptr::null_mut(),
                callback_data as *mut c_void,
            );
        }
    }
    value
}

unsafe extern "C" fn fake_shut_down() -> bindings::hsa_status_t {
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_signal_create(
    initial_value: bindings::hsa_signal_value_t,
    _num_consumers: u32,
    _consumers: *const bindings::hsa_agent_t,
    signal: *mut bindings::hsa_signal_t,
) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = guard.as_mut().expect("fake HSA session active");
    let created = state.create_signal(initial_value);
    // SAFETY: `signal` is a valid out-pointer from `dma_copy_begin`.
    unsafe { *signal = created };
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_signal_destroy(signal: bindings::hsa_signal_t) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(state) = guard.as_mut() {
        state.destroyed_signals.push(signal.handle);
        state.signals.remove(&signal.handle);
    }
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_signal_load_relaxed(
    signal: bindings::hsa_signal_t,
) -> bindings::hsa_signal_value_t {
    poll_signal(signal)
}

unsafe extern "C" fn fake_signal_wait_scacquire(
    signal: bindings::hsa_signal_t,
    _condition: u32,
    _compare_value: bindings::hsa_signal_value_t,
    _timeout_hint: u64,
    _wait_state_hint: u32,
) -> bindings::hsa_signal_value_t {
    poll_signal(signal)
}

unsafe extern "C" fn fake_pool_allocate(
    _pool: bindings::hsa_amd_memory_pool_t,
    size: usize,
    _flags: u32,
    ptr: *mut *mut c_void,
) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = guard.as_mut().expect("fake HSA session active");
    // 16-byte-aligned backing filled with non-zero bytes so binding alignment and incomplete
    // zero-fills are both checked faithfully.
    let len = size.max(4);
    let words = len.div_ceil(16);
    let mut buf = vec![u128::from_ne_bytes([0xA5u8; 16]); words];
    let raw = buf.as_mut_ptr() as usize;
    state.allocations.insert(raw, (buf, len));
    state.allocated_ptrs.push(raw);
    // SAFETY: `ptr` is a valid out-pointer from `pool_alloc`.
    unsafe { *ptr = raw as *mut c_void };
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_pool_free(ptr: *mut c_void) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(state) = guard.as_mut() {
        let raw = ptr as usize;
        state.freed_ptrs.push(raw);
        state.allocations.remove(&raw);
    }
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_memory_lock(
    host_ptr: *mut c_void,
    _size: usize,
    _agents: *mut bindings::hsa_agent_t,
    _num_agent: std::ffi::c_int,
    agent_ptr: *mut *mut c_void,
) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = guard.as_mut().expect("fake HSA session active");
    state.lock_calls += 1;
    state.locked_ptrs.insert(host_ptr as usize);
    // SAFETY: `agent_ptr` is a valid out-pointer from `dma_staging`.
    unsafe { *agent_ptr = host_ptr };
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_memory_unlock(host_ptr: *mut c_void) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(state) = guard.as_mut() {
        state.unlocked_ptrs.push(host_ptr as usize);
        state.locked_ptrs.remove(&(host_ptr as usize));
    }
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_async_copy(
    dst: *mut c_void,
    _dst_agent: bindings::hsa_agent_t,
    src: *const c_void,
    _src_agent: bindings::hsa_agent_t,
    size: usize,
    _num_dep_signals: u32,
    _dep_signals: *const bindings::hsa_signal_t,
    completion_signal: bindings::hsa_signal_t,
) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let state = guard.as_mut().expect("fake HSA session active");
    state.copy_calls += 1;
    let plan = state.copy_plans.pop_front().unwrap_or(state.default_plan);
    match plan {
        CopyPlan::SyncError { status } => status,
        CopyPlan::Deferred { polls } => {
            state.pending_copies.push(PendingCopy {
                dst: dst as usize,
                src: src as usize,
                size,
                signal: completion_signal.handle,
                polls_remaining: polls,
                never_completes: false,
                async_error: None,
            });
            bindings::HSA_STATUS_SUCCESS
        }
        CopyPlan::NeverCompletes => {
            state.pending_copies.push(PendingCopy {
                dst: dst as usize,
                src: src as usize,
                size,
                signal: completion_signal.handle,
                polls_remaining: 0,
                never_completes: true,
                async_error: None,
            });
            bindings::HSA_STATUS_SUCCESS
        }
        CopyPlan::AsyncError {
            polls,
            signal_value,
        } => {
            state.pending_copies.push(PendingCopy {
                dst: dst as usize,
                src: src as usize,
                size,
                signal: completion_signal.handle,
                polls_remaining: polls,
                never_completes: false,
                async_error: Some(signal_value),
            });
            bindings::HSA_STATUS_SUCCESS
        }
    }
}

unsafe extern "C" fn fake_queue_destroy(
    queue: *mut bindings::hsa_queue_t,
) -> bindings::hsa_status_t {
    let mut guard = STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(state) = guard.as_mut() {
        state.destroyed_queues.push(queue as usize);
    }
    bindings::HSA_STATUS_SUCCESS
}

unsafe extern "C" fn fake_queue_load_read_index(_queue: *const bindings::hsa_queue_t) -> u64 {
    let injected = {
        let mut guard = STATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(state) = guard.as_mut() {
            state.queue_read_polls += 1;
            state.on_queue_read_poll.take()
        } else {
            None
        }
    };
    if let Some((status, callback_data)) = injected {
        // SAFETY: `callback_data` came from `TimeoutLeaks::arm_queue_callback` for the live test context.
        unsafe {
            crate::queue::queue_error_callback(
                status,
                std::ptr::null_mut(),
                callback_data as *mut c_void,
            );
        }
    }
    0
}

unsafe extern "C" fn fake_queue_add_write_index(
    _queue: *const bindings::hsa_queue_t,
    _value: u64,
) -> u64 {
    0
}

unsafe extern "C" fn fake_signal_store_release(
    _signal: bindings::hsa_signal_t,
    _value: bindings::hsa_signal_value_t,
) {
    unreachable!("unexpected fake_signal_store_release")
}

macro_rules! unused_fn {
    ($name:ident, $ret:ty $(, $arg:ident : $ty:ty)*) => {
        unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
            unreachable!(concat!("unexpected fake HSA call: ", stringify!($name)))
        }
    };
}

unused_fn!(unused_init, bindings::hsa_status_t);
unused_fn!(
    unused_iterate_agents,
    bindings::hsa_status_t,
    _cb: Option<unsafe extern "C" fn(bindings::hsa_agent_t, *mut c_void) -> bindings::hsa_status_t>,
    _data: *mut c_void
);
unused_fn!(
    unused_agent_get_info,
    bindings::hsa_status_t,
    _a: bindings::hsa_agent_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_agent_iterate_regions,
    bindings::hsa_status_t,
    _a: bindings::hsa_agent_t,
    _cb: Option<bindings::HsaRegionIterateCb>,
    _data: *mut c_void
);
unused_fn!(
    unused_region_get_info,
    bindings::hsa_status_t,
    _r: bindings::hsa_region_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_isa_get_info_alt,
    bindings::hsa_status_t,
    _isa: bindings::hsa_isa_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_system_get_info,
    bindings::hsa_status_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_profiling_set,
    bindings::hsa_status_t,
    _q: *mut bindings::hsa_queue_t,
    _en: std::ffi::c_int
);
unused_fn!(
    unused_profiling_get,
    bindings::hsa_status_t,
    _a: bindings::hsa_agent_t,
    _s: bindings::hsa_signal_t,
    _t: *mut bindings::hsa_amd_profiling_dispatch_time_t
);
unused_fn!(
    unused_queue_create,
    bindings::hsa_status_t,
    _a: bindings::hsa_agent_t,
    _sz: u32,
    _ty: bindings::hsa_queue_type32_t,
    _cb: Option<unsafe extern "C" fn(bindings::hsa_status_t, *mut bindings::hsa_queue_t, *mut c_void)>,
    _data: *mut c_void,
    _priv_sz: u32,
    _grp_sz: u32,
    _out: *mut *mut bindings::hsa_queue_t
);
unused_fn!(
    unused_iterate_pools,
    bindings::hsa_status_t,
    _a: bindings::hsa_agent_t,
    _cb: Option<unsafe extern "C" fn(bindings::hsa_amd_memory_pool_t, *mut c_void) -> bindings::hsa_status_t>,
    _data: *mut c_void
);
unused_fn!(
    unused_pool_get_info,
    bindings::hsa_status_t,
    _p: bindings::hsa_amd_memory_pool_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_reg_sys_event,
    bindings::hsa_status_t,
    _cb: bindings::HsaAmdSystemEventCb,
    _data: *mut c_void
);
unused_fn!(
    unused_reader_create,
    bindings::hsa_status_t,
    _p: *const c_void,
    _sz: usize,
    _out: *mut bindings::hsa_code_object_reader_t
);
unused_fn!(
    unused_reader_destroy,
    bindings::hsa_status_t,
    _r: bindings::hsa_code_object_reader_t
);
unused_fn!(
    unused_exec_create,
    bindings::hsa_status_t,
    _prof: bindings::hsa_profile_t,
    _rm: bindings::hsa_default_float_rounding_mode_t,
    _opt: *const std::ffi::c_char,
    _out: *mut bindings::hsa_executable_t
);
unused_fn!(
    unused_exec_load,
    bindings::hsa_status_t,
    _e: bindings::hsa_executable_t,
    _a: bindings::hsa_agent_t,
    _r: bindings::hsa_code_object_reader_t,
    _opt: *const std::ffi::c_char,
    _out: *mut bindings::hsa_loaded_code_object_t
);
unused_fn!(
    unused_exec_freeze,
    bindings::hsa_status_t,
    _e: bindings::hsa_executable_t,
    _opt: *const std::ffi::c_char
);
unused_fn!(
    unused_exec_destroy,
    bindings::hsa_status_t,
    _e: bindings::hsa_executable_t
);
unused_fn!(
    unused_exec_get_sym,
    bindings::hsa_status_t,
    _e: bindings::hsa_executable_t,
    _name: *const std::ffi::c_char,
    _a: *const bindings::hsa_agent_t,
    _out: *mut bindings::hsa_executable_symbol_t
);
unused_fn!(
    unused_sym_get_info,
    bindings::hsa_status_t,
    _s: bindings::hsa_executable_symbol_t,
    _attr: u32,
    _val: *mut c_void
);
unused_fn!(
    unused_exec_iter_syms,
    bindings::hsa_status_t,
    _e: bindings::hsa_executable_t,
    _cb: bindings::hsa_executable_iterate_symbols_cb_t,
    _data: *mut c_void
);
unused_fn!(
    unused_export_dmabuf,
    bindings::hsa_status_t,
    _ptr: *const c_void,
    _size: usize,
    _dmabuf: *mut std::ffi::c_int,
    _offset: *mut u64
);

fn fake_funcs() -> Funcs {
    Funcs {
        hsa_init: unused_init,
        hsa_shut_down: fake_shut_down,
        hsa_iterate_agents: unused_iterate_agents,
        hsa_agent_get_info: unused_agent_get_info,
        hsa_agent_iterate_regions: unused_agent_iterate_regions,
        hsa_region_get_info: unused_region_get_info,
        hsa_isa_get_info_alt: unused_isa_get_info_alt,
        hsa_system_get_info: unused_system_get_info,
        hsa_amd_profiling_set_profiler_enabled: unused_profiling_set,
        hsa_amd_profiling_get_dispatch_time: unused_profiling_get,
        hsa_signal_create: fake_signal_create,
        hsa_signal_destroy: fake_signal_destroy,
        hsa_signal_store_release: fake_signal_store_release,
        hsa_signal_load_relaxed: fake_signal_load_relaxed,
        hsa_signal_wait_scacquire: fake_signal_wait_scacquire,
        hsa_queue_create: unused_queue_create,
        hsa_queue_destroy: fake_queue_destroy,
        hsa_queue_load_read_index_scacquire: fake_queue_load_read_index,
        hsa_queue_load_read_index_relaxed: fake_queue_load_read_index,
        hsa_queue_add_write_index_relaxed: fake_queue_add_write_index,
        hsa_queue_add_write_index_acq_rel: fake_queue_add_write_index,
        hsa_amd_agent_iterate_memory_pools: unused_iterate_pools,
        hsa_amd_memory_pool_get_info: unused_pool_get_info,
        hsa_amd_memory_pool_allocate: fake_pool_allocate,
        hsa_amd_memory_pool_free: fake_pool_free,
        hsa_amd_memory_async_copy: fake_async_copy,
        hsa_amd_memory_lock: fake_memory_lock,
        hsa_amd_memory_unlock: fake_memory_unlock,
        hsa_amd_portable_export_dmabuf: unused_export_dmabuf,
        hsa_amd_register_system_event_handler: unused_reg_sys_event,
        hsa_code_object_reader_create_from_memory: unused_reader_create,
        hsa_code_object_reader_destroy: unused_reader_destroy,
        hsa_executable_create_alt: unused_exec_create,
        hsa_executable_load_agent_code_object: unused_exec_load,
        hsa_executable_freeze: unused_exec_freeze,
        hsa_executable_destroy: unused_exec_destroy,
        hsa_executable_get_symbol_by_name: unused_exec_get_sym,
        hsa_executable_symbol_get_info: unused_sym_get_info,
        hsa_executable_iterate_symbols: unused_exec_iter_syms,
    }
}
