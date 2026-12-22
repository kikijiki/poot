//! `WgpuDevice`: the wgpu implementation of the executor contract's [`poot_executor::Device`] (Card
//! 546a, ADR-0003).
//!
//! A recording is the ADR-0003 re-encode list: every dispatch's pipeline, length buffer and bind
//! group are built once while recording, the dispatches are cut into runs there, and `replay` re-encodes
//! them into one submit per run. `begin` always opens a recording and never submits (`WgpuDevice` is a
//! general `Device` impl a caller may drive directly, outside the contract -
//! `poot-llm/tests/wgpu_executor_contract.rs`'s SC-015 fault-probe row does exactly that); recording never
//! touches the device (wgpu's `build_cached_dispatch` only resolves metadata), so
//! `begin`/`dispatch`/`copy`/`finish` failing can never have mutated device state, and `abort` only needs to
//! drop the attempted recording's buffered metadata.

use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, Device, DeviceDispatch, DeviceTime, DispatchDeviceTime, FlushPolicy, LaunchKind,
    MeasuredDeviceTime, ShareError, SharedMemory,
};
use poot_graph_plan::Target;
use poot_runtime_common::{BufferRole, DeviceIdentity};
use poot_target::{Backend, BufferStorage, ShareMechanism, TargetId};
use poot_wgpu_runtime::{
    CachedDispatch, CachedDispatchRequest, Ownership, WgpuBuffer, WgpuContext, WgpuContextOptions,
    WgpuError, WgpuKernelArg,
};
use std::num::NonZeroUsize;
use std::os::fd::AsFd;
use std::rc::Rc;

/// One loaded kernel: its compiled code and the plan key the pipeline cache and labels use.
pub struct WgpuKernel {
    key: String,
    kernel: CompiledKernel,
}

/// How many submits one replay keeps queued on a device with a watchdog budget: the device runs one while
/// the next waits behind it, so the host never leaves the queue empty between runs, and no more than this
/// much work is ever queued behind the display watchdog.
const IN_FLIGHT_SUBMITS: usize = 2;

enum Recorded {
    /// Consecutive dispatches, already cut into the runs `replay` submits: one run where the device has no
    /// watchdog budget, else a new one wherever the next dispatch would pass a [`FlushPolicy`] bound.
    Dispatches(Vec<Run>),
    Copy {
        src: WgpuBuffer,
        src_offset: u64,
        dst: WgpuBuffer,
    },
}

/// The dispatches of one `queue.submit`, and the planner-owned watchdog work they sum to.
struct Run {
    dispatches: Vec<CachedDispatch>,
    work: u64,
}

/// A recorded step.
#[derive(Default)]
pub struct WgpuRecording {
    items: Vec<Recorded>,
    /// The imported buffers the step binds, each once: taken from the other drivers of their memory before
    /// the step's submits and given back after the last (POOT-1279). Held, they keep the exporters'
    /// allocations while the recording lives.
    imported: Vec<WgpuBuffer>,
}

/// The wgpu [`Device`]: owns one [`WgpuContext`], buffers each step as a re-encode list of cached dispatches
/// and submits it on `replay`. Single-threaded like the contract; see the module docs for the recording
/// model.
pub struct WgpuDevice {
    ctx: WgpuContext,
    /// How a long run of dispatches is cut into submits; `None` on a device with no watchdog budget, whose
    /// stage is one submit. Derived from the context's caps once, at open.
    flush: Option<FlushPolicy>,
    /// The open step's recording so far; `Some` between `begin` and `finish`.
    open: Option<WgpuRecording>,
}

impl WgpuDevice {
    /// A device in counters-only mode: replays request no timestamps and [`Device::device_time`] is
    /// `Unknown`. Fails with the runtime's adapter or device-init error when no adapter can be opened.
    pub fn new() -> Result<Self, WgpuError> {
        Self::new_with_options(WgpuContextOptions::default())
    }

    /// [`Self::new`] with explicit runtime [`WgpuContextOptions`]: the bound on every wait for the device.
    pub fn new_with_options(options: WgpuContextOptions) -> Result<Self, WgpuError> {
        Self::from_context(WgpuContext::new_with_options(options)?)
    }

    /// Like [`Self::new`], but every replay requests per-dispatch timestamps (Card 552), so
    /// [`Device::device_time`] is `Measured` on an adapter with `TIMESTAMP_QUERY` (see
    /// [`Self::has_device_timestamps`]). `max_in_flight_queries` bounds the un-drained readback resources.
    pub fn new_with_device_timing(max_in_flight_queries: NonZeroUsize) -> Result<Self, WgpuError> {
        Self::from_context(WgpuContext::new_with_device_timing(
            max_in_flight_queries.get(),
        )?)
    }

    fn from_context(ctx: WgpuContext) -> Result<Self, WgpuError> {
        let flush = FlushPolicy::of(&ctx.device_caps());
        Ok(Self {
            ctx,
            flush,
            open: None,
        })
    }

    /// Whether the adapter can timestamp dispatches. A device built by [`Self::new_with_device_timing`]
    /// on an adapter that cannot reports `DeviceTime::Unknown`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_device_timestamps(&self) -> bool {
        self.ctx.timestamps_available()
    }

    /// Re-derive the flush policy as if the device reported `caps`: the production derivation
    /// ([`FlushPolicy::of`]) over a descriptor the test chooses, so a device without a watchdog budget can be
    /// driven on hardware that has one.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_flush_caps(mut self, caps: &poot_target::DeviceCaps) -> Self {
        self.flush = FlushPolicy::of(caps);
        self
    }

    /// Diagnostic counters of the underlying context (bind groups, pipelines, submits).
    pub fn context(&self) -> &WgpuContext {
        &self.ctx
    }

    fn submit(&self, item: &Recorded) -> Result<(), WgpuError> {
        match item {
            Recorded::Dispatches(runs) => self.submit_runs(runs),
            Recorded::Copy {
                src,
                src_offset,
                dst,
            } => self.ctx.copy_words_into(dst, src, *src_offset),
        }
    }

    /// Submit `runs`, one `submit_cached` each. A device with no watchdog budget recorded one run. On a device
    /// with one, at most [`IN_FLIGHT_SUBMITS`] of the runs are in flight, so queued work stays bounded
    /// (SC-008): before a run would exceed the window, the host waits for the oldest. The device always has
    /// the next run queued while it executes the previous one; draining the queue after every run left it idle
    /// for the host's whole encode-and-submit turnaround, once per run (POOT-1435). A long prefill still issues
    /// as several real submits there, never one past-watchdog submission.
    ///
    /// Card 552: always the one `submit_cached` method - whether it requests per-dispatch
    /// timestamps is `WgpuContext::device_timing`'s own decision, and the dispatch-index each run's
    /// records start at is `WgpuContext`'s own running counter (reset once per step by
    /// `WgpuContext::discard_device_timing`, called from `Self::begin_step` below), not a parameter this
    /// loop threads through.
    fn submit_runs(&self, runs: &[Run]) -> Result<(), WgpuError> {
        if self.flush.is_none() {
            return runs
                .iter()
                .try_for_each(|run| self.ctx.submit_cached(&run.dispatches).map(drop));
        }
        let mut in_flight = std::collections::VecDeque::with_capacity(IN_FLIGHT_SUBMITS);
        for run in runs {
            if in_flight.len() == IN_FLIGHT_SUBMITS {
                let oldest = in_flight.pop_front().expect("a full window has an oldest");
                self.ctx.wait_submission(&oldest)?;
            }
            in_flight.push_back(self.ctx.submit_cached(&run.dispatches)?);
        }
        Ok(())
    }

    /// Record one dispatch of watchdog weight `work` into the open step, in the last run unless adding it
    /// there would pass a bound of the flush policy.
    fn push_dispatch(&mut self, dispatch: CachedDispatch, work: u64) {
        let flush = self.flush;
        let items = &mut self
            .open
            .as_mut()
            .expect("dispatch outside begin/finish")
            .items;
        if !matches!(items.last(), Some(Recorded::Dispatches(_))) {
            items.push(Recorded::Dispatches(Vec::new()));
        }
        let Some(Recorded::Dispatches(runs)) = items.last_mut() else {
            unreachable!("the last item is a dispatch list, pushed above if it was not");
        };
        let fits = runs.last().is_some_and(|run| {
            !flush.is_some_and(|policy| policy.must_cut(run.dispatches.len(), run.work, work))
        });
        if !fits {
            runs.push(Run {
                dispatches: Vec::new(),
                work: 0,
            });
        }
        let run = runs.last_mut().expect("a run holds this dispatch");
        run.dispatches.push(dispatch);
        run.work += work;
    }
}

impl Device for WgpuDevice {
    type Buffer = WgpuBuffer;
    type Kernel = WgpuKernel;
    type Recording = WgpuRecording;
    type Error = WgpuError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        self.ctx.memory_topology()
    }

    fn unified_memory(&self) -> bool {
        self.ctx.memory_topology().domain == poot_target::MemoryDomain::Host
    }

    /// A buffer over the dma-buf another device exported, bound with no copy ([`WgpuContext::import_dma_buf`]).
    fn import(
        &mut self,
        memory: &SharedMemory,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<WgpuBuffer, ShareError> {
        match memory {
            SharedMemory::DmaBuf(dma_buf) => self
                .ctx
                .import_dma_buf(
                    dma_buf.fd.as_fd(),
                    dma_buf.offset,
                    dma_buf.bytes,
                    storage,
                    elems,
                    Rc::clone(&dma_buf.exporter),
                )
                .map_err(|error| match error {
                    WgpuError::NoDmaBufImport => ShareError::Unsupported(ShareMechanism::DmaBuf),
                    other => ShareError::Device(Box::new(other)),
                }),
            SharedMemory::Recorded { .. } => Err(ShareError::NoMemory),
        }
    }

    /// Note that the open recording binds the imported buffer `buffer`: its replay takes it from the other
    /// drivers of the memory before its work and gives it back after it, whether it wrote the buffer or not,
    /// so this device needs no [`Device::publish`].
    fn acquire(&mut self, buffer: &WgpuBuffer) -> Result<(), WgpuError> {
        let open = self.open.as_mut().expect("acquire outside begin/finish");
        if buffer.is_imported() && !open.imported.iter().any(|held| held.id() == buffer.id()) {
            open.imported.push(buffer.clone());
        }
        Ok(())
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "wgpu"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: self.ctx.device_caps(),
        }
    }

    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.ctx.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.ctx.vram_free_bytes()
    }

    fn identity(&self) -> Option<DeviceIdentity> {
        Some(self.ctx.identity())
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<WgpuBuffer, WgpuError> {
        self.ctx.alloc_storage(role, storage, elems)
    }

    fn view(&self, buffer: &WgpuBuffer, storage: BufferStorage) -> Result<WgpuBuffer, WgpuError> {
        buffer.view(storage)
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        buffer.elem_count()
    }

    fn load_kernel(&mut self, key: &str, kernel: CompiledKernel) -> Result<WgpuKernel, WgpuError> {
        Ok(WgpuKernel {
            key: key.to_string(),
            kernel,
        })
    }

    fn begin(&mut self) -> Result<(), WgpuError> {
        // Always opens a recording (see the module doc): the
        // contract's own restriction to Replay is enforced at `Engine::add_entry`, not here.
        assert!(self.open.is_none(), "begin inside an open step");
        self.open = Some(WgpuRecording::default());
        Ok(())
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), WgpuError> {
        // A thread-grid device: an AIE or NPU invocation has no grid to run, and its kernel was never loadable here.
        let (threads, workgroup) = match d.launch {
            LaunchKind::Grid { threads, workgroup } => (threads, workgroup),
            LaunchKind::Aie(invocation) => {
                return Err(WgpuError::WrongKernelTarget {
                    actual: TargetId::Aie(invocation.target()),
                });
            }
            LaunchKind::VpuGraph(invocation) => {
                return Err(WgpuError::WrongKernelTarget {
                    actual: TargetId::Vpu(invocation.target()),
                });
            }
        };
        // Card 547b: each argument's own logical element count from the plan, never the bound buffer's
        // capacity, and the byte offset the plan bound it at.
        fn binding<'a>(a: &Arg<'a, WgpuDevice>) -> WgpuKernelArg<'a> {
            WgpuKernelArg {
                buffer: a.buffer,
                offset: a.offset,
                elems: a.elems,
            }
        }
        let inputs: Vec<WgpuKernelArg<'_>> = d.inputs.iter().map(binding).collect();
        // The plan key is both what the dispatch is reported under and what its pipeline is cached under.
        let request = CachedDispatchRequest {
            label: &d.kernel.key,
            key: &d.kernel.key,
            kernel: &d.kernel.kernel,
            workgroup,
            threads,
        };
        let cached = self
            .ctx
            .build_cached_dispatch(request, &inputs, binding(&d.output))?;
        self.push_dispatch(cached, d.work);
        Ok(())
    }

    fn copy(
        &mut self,
        src: &WgpuBuffer,
        src_offset: u64,
        dst: &WgpuBuffer,
    ) -> Result<(), WgpuError> {
        // Refused at record time, like every device: a copy that does not fit never reaches a replay.
        self.ctx.copy_bytes(dst, src, src_offset)?;
        self.open
            .as_mut()
            .expect("copy outside begin/finish")
            .items
            .push(Recorded::Copy {
                src: src.clone(),
                src_offset,
                dst: dst.clone(),
            });
        Ok(())
    }

    fn finish(&mut self) -> Result<WgpuRecording, WgpuError> {
        Ok(self.open.take().expect("finish without begin"))
    }

    /// Card 552: discards any leftover pending/accumulated device timing from a previous
    /// step - one that failed after registering some but before `device_time()` ever drained it -
    /// before this step's replays register anything new. `Engine::step` calls this once per step,
    /// ahead of the first of its per-stage replays, which then accumulate into one step's timing.
    fn begin_step(&mut self) -> Result<(), WgpuError> {
        self.ctx.discard_device_timing();
        Ok(())
    }

    /// Every pipeline, binding and run was built while recording. wgpu cannot resubmit a command buffer, so
    /// this still encodes each dispatch into a new one: its host cost grows with the dispatches. A recording
    /// over imported buffers takes them ahead of its first submit and gives them back ahead of the next
    /// submission after its last, which [`Device::synchronize`] makes where nothing else does.
    fn replay(&mut self, recording: &WgpuRecording) -> Result<(), WgpuError> {
        self.ctx
            .transfer_ownership(&recording.imported, Ownership::Acquire)?;
        recording
            .items
            .iter()
            .try_for_each(|item| self.submit(item))?;
        self.ctx
            .transfer_ownership(&recording.imported, Ownership::Release)
    }

    fn blocked_time(&self) -> Option<std::time::Duration> {
        Some(self.ctx.blocked_time())
    }

    fn measures_device_time(&self) -> bool {
        self.ctx.measures_device_time()
    }

    fn write_with(
        &mut self,
        dst: &WgpuBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), WgpuError> {
        self.ctx.write_with(dst, offset, len, fill)
    }

    fn read(&mut self, src: &WgpuBuffer, out: &mut [u8]) -> Result<(), WgpuError> {
        self.ctx.read_bytes(src, out)
    }

    fn synchronize(&mut self) -> Result<(), WgpuError> {
        self.ctx.flush_faults_and_wait()
    }

    /// Card 552: drains whatever `replay` registered this step (called strictly after
    /// `synchronize` in `Engine::step`, so every pending readback this drains is already mapped -
    /// no extra synchronization here). `Unknown` in counters-only mode (`device_timing` off) or
    /// when the step's replay dispatched nothing timed.
    ///
    /// A timing range wgpu refuses to view is a [`WgpuError`] the contract has no place to carry
    /// (`DeviceTime` is not fallible), and `drain_device_timing` has already poisoned the context by
    /// then: the step reports no timing here, and its next device call reports the fault as `Poisoned`.
    fn device_time(&self) -> DeviceTime {
        match self.ctx.drain_device_timing() {
            Ok(None) | Err(_) => DeviceTime::Unknown,
            Ok(Some(result)) => DeviceTime::Measured(MeasuredDeviceTime {
                sum_of_dispatch_durations: Some(result.sum),
                device_span: Some(result.span),
                dispatches: result
                    .per_dispatch
                    .into_iter()
                    .map(|(index, duration)| DispatchDeviceTime { index, duration })
                    .collect(),
            }),
        }
    }

    fn abort(&mut self) -> Result<(), WgpuError> {
        // Recording never touches the device (see the module doc); an eager walk's already-submitted
        // dispatches cannot be undone, but wgpu raises no device-level "unrecoverable" signal at this
        // granularity, so dropping the attempted recording's buffered metadata is always a safe,
        // reusable state. `begin` panics (not errors) on a double-open, so `self.open` is the only
        // state abort must clear.
        self.open = None;
        // Card 552: defense in depth alongside `begin_step`'s own discard - a failed replay
        // (e.g. a mid-chunk submit error) reaches here too, and this guarantees no pending timing
        // survives into whatever runs next even if a future caller ever drives `replay` without
        // going through `Engine::step`.
        self.ctx.discard_device_timing();
        Ok(())
    }

    fn classify_fault(&self, error: &WgpuError) -> Option<(String, u32)> {
        match error {
            WgpuError::KernelAssertFailed { kernel, code } => Some((kernel.clone(), *code)),
            _ => None,
        }
    }
}
