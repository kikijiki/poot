//! `VulkanDevice`: the raw-Vulkan implementation of the executor contract's [`poot_executor::Device`]
//! (Card 553, ADR-0102 decision 3, ADR-0043), over [`poot_vulkan_runtime`]'s native command-buffer
//! record and replay.
//!
//! A recording is a [`VulkanGraph`]: `begin` opens a [`RecordingGraph`]; `dispatch` and `copy` each append
//! one command (a pipeline bind, a descriptor bind and `vkCmdDispatch`, or `vkCmdCopyBuffer`, behind a
//! memory barrier) and never submit; `finish` closes it. `replay` is the one method that touches the
//! queue: it resubmits the recorded command buffers verbatim, keeping a bounded window of them pending and
//! fence-waiting the rest before it returns, so by the time `replay` returns `Ok` the work is done
//! (`synchronize` only raises the replay's staged kernel fault).
//!
//! On a device with a watchdog budget a long recording is cut into several command buffers by the planner's
//! `DeviceDispatch::work` weight ([`FlushPolicy`], the bounds `WgpuDevice` flushes on), so a replay is several
//! submissions, never one past-watchdog submission, with the next already queued behind the one running. A
//! device with no budget records a stage as one command buffer.
//!
//! `copy` is `vkCmdCopyBuffer` in the same command stream, ordered by the barrier every command carries.

use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, Device, DeviceDispatch, DeviceTime, DispatchDeviceTime, FlushPolicy, LaunchKind,
    MeasuredDeviceTime,
};
use poot_graph_plan::Target;
use poot_runtime_common::{BufferRole, DeviceIdentity, MemoryCounterSnapshot};
use poot_target::{Backend, BufferStorage, TargetId};
use poot_vulkan_runtime::{
    GraphDeviceTime, GraphTiming, KernelFault, Pipeline, RecordingGraph, VulkanBuffer,
    VulkanContext, VulkanContextOptions, VulkanError, VulkanGraph, VulkanKernelArg,
};
use std::sync::Arc;

use crate::error::VulkanGpuError;

/// Add one replay's measured time to the step's: durations sum, the spans of successive submissions
/// add (the gap between them is not device time), and each dispatch keeps its place in the step.
fn accumulate_time(step: &mut DeviceTime, replay: GraphDeviceTime) {
    let measured = match step {
        DeviceTime::Measured(measured) => measured,
        DeviceTime::Unknown => {
            *step = DeviceTime::Measured(MeasuredDeviceTime {
                sum_of_dispatch_durations: Some(std::time::Duration::ZERO),
                device_span: Some(std::time::Duration::ZERO),
                dispatches: Vec::new(),
            });
            let DeviceTime::Measured(measured) = step else {
                unreachable!("just set")
            };
            measured
        }
    };
    let earlier = measured.dispatches.len();
    measured.sum_of_dispatch_durations = measured
        .sum_of_dispatch_durations
        .map(|sum| sum + replay.sum_of_dispatch_durations);
    measured.device_span = measured.device_span.map(|span| span + replay.device_span);
    measured
        .dispatches
        .extend(replay.dispatches.into_iter().map(|d| DispatchDeviceTime {
            index: earlier + d.index,
            duration: d.duration,
        }));
}

/// One loaded kernel: the plan key it is cached and labelled under, and its pipeline.
pub struct VulkanKernel {
    key: String,
    pipeline: Arc<Pipeline>,
}

/// The step being recorded between `begin` and `finish`, and how much it holds since its last cut.
struct OpenStep {
    graph: RecordingGraph,
    commands_since_cut: usize,
    work_since_cut: u64,
}

impl OpenStep {
    /// Whether adding a command of `work` would push the open command buffer past the flush policy's bounds.
    fn would_overflow(&self, policy: Option<FlushPolicy>, work: u64) -> bool {
        policy.is_some_and(|policy| {
            policy.must_cut(self.commands_since_cut, self.work_since_cut, work)
        })
    }
}

/// The raw-Vulkan [`Device`]: owns one [`VulkanContext`], records each step as a [`VulkanGraph`] of command
/// buffers and replays it with a bounded window of submissions in flight. Single-threaded like the contract;
/// see the module docs for how a recording is cut into submissions.
pub struct VulkanDevice {
    ctx: VulkanContext,
    /// How a long recording is cut into command buffers; `None` on a device with no watchdog budget. Derived
    /// from the context's caps once, at open.
    flush: Option<FlushPolicy>,
    timing: GraphTiming,
    /// The open step's recording so far; `Some` between `begin` and `finish`.
    open: Option<OpenStep>,
    /// The last replay's kernel assert, raised by the next `synchronize`.
    fault: Option<KernelFault>,
    /// The last replay's device time; `Unknown` until a timed replay measured it.
    time: DeviceTime,
}

impl VulkanDevice {
    /// A device in counters-only mode: replays write no timestamps and [`Device::device_time`] is
    /// `Unknown` (Card 552: the counters-only path asks nothing extra of the device).
    pub fn new() -> Result<Self, VulkanGpuError> {
        Self::new_with_options(VulkanContextOptions::default())
    }

    /// [`Self::new`] with explicit runtime [`VulkanContextOptions`]: the bound on every fence wait.
    pub fn new_with_options(options: VulkanContextOptions) -> Result<Self, VulkanGpuError> {
        Self::with_timing(GraphTiming::Off, options)
    }

    /// Like [`Self::new`], but every replay writes per-dispatch timestamps, so [`Device::device_time`] is
    /// `Measured`; fails with `TimestampsUnavailable` on a queue that cannot timestamp.
    pub fn new_with_device_timing() -> Result<Self, VulkanGpuError> {
        Self::with_timing(GraphTiming::PerDispatch, VulkanContextOptions::default())
    }

    fn with_timing(
        timing: GraphTiming,
        options: VulkanContextOptions,
    ) -> Result<Self, VulkanGpuError> {
        let ctx = VulkanContext::new_with_options(options)?;
        if timing == GraphTiming::PerDispatch && !ctx.timestamps_supported() {
            return Err(poot_vulkan_runtime::VulkanError::TimestampsUnavailable.into());
        }
        let flush = FlushPolicy::of(&ctx.device_caps());
        Ok(Self {
            ctx,
            flush,
            timing,
            open: None,
            fault: None,
            time: DeviceTime::Unknown,
        })
    }

    /// Borrow the underlying context (diagnostic probes: device name, recording counters).
    pub fn context(&self) -> &VulkanContext {
        &self.ctx
    }

    /// Cut the open command buffer first if `work` would overflow it, then account for one command.
    fn make_room(&mut self, op: &'static str, work: u64) -> Result<(), VulkanGpuError> {
        let step = self
            .open
            .as_mut()
            .ok_or(VulkanGpuError::NotRecording { op })?;
        if step.would_overflow(self.flush, work) {
            self.ctx.cut_graph(&mut step.graph)?;
            step.commands_since_cut = 0;
            step.work_since_cut = 0;
        }
        Ok(())
    }
}

impl Device for VulkanDevice {
    type Buffer = VulkanBuffer;
    type Kernel = VulkanKernel;
    type Recording = VulkanGraph;
    type Error = VulkanGpuError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        self.ctx.memory_topology()
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "vulkan"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: self.ctx.device_caps(),
        }
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.ctx.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.ctx.free_memory_bytes()
    }

    fn identity(&self) -> Option<DeviceIdentity> {
        Some(self.ctx.identity())
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<VulkanBuffer, VulkanGpuError> {
        // A zero-element value still owns one element: a Vulkan buffer holds at least one byte.
        Ok(self.ctx.alloc_storage(role, storage, elems.max(1))?)
    }

    fn view(
        &self,
        buffer: &VulkanBuffer,
        storage: BufferStorage,
    ) -> Result<VulkanBuffer, VulkanGpuError> {
        Ok(buffer.view(storage)?)
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        buffer.byte_len() / buffer.element().byte_width()
    }

    fn load_kernel(
        &mut self,
        key: &str,
        kernel: CompiledKernel,
    ) -> Result<VulkanKernel, VulkanGpuError> {
        Ok(VulkanKernel {
            key: key.to_string(),
            pipeline: self.ctx.pipeline(key, &kernel)?,
        })
    }

    fn begin(&mut self) -> Result<(), VulkanGpuError> {
        // Always opens a recording (see the module doc). Recording never
        // submits, so a failed begin/dispatch/copy/finish can never have mutated device state.
        if self.open.is_some() {
            return Err(VulkanGpuError::AlreadyRecording);
        }
        let graph = self.ctx.begin_graph(self.timing)?;
        self.open = Some(OpenStep {
            graph,
            commands_since_cut: 0,
            work_since_cut: 0,
        });
        Ok(())
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), VulkanGpuError> {
        // A thread-grid device: an AIE or NPU invocation has no grid to run, and its kernel was never loadable here.
        let (threads, workgroup) = match d.launch {
            LaunchKind::Grid { threads, workgroup } => (threads, workgroup),
            LaunchKind::Aie(invocation) => {
                return Err(VulkanError::WrongKernelTarget {
                    actual: TargetId::Aie(invocation.target()),
                }
                .into());
            }
            LaunchKind::VpuGraph(invocation) => {
                return Err(VulkanError::WrongKernelTarget {
                    actual: TargetId::Vpu(invocation.target()),
                }
                .into());
            }
        };
        self.make_room("dispatch", d.work)?;
        // Each argument's own element count from the plan, never the bound buffer's capacity (an arena
        // slot's buffer is sized to its largest occupant; Card 547b). The output is last.
        let args: Vec<VulkanKernelArg<'_>> = d
            .inputs
            .iter()
            .chain(std::iter::once(&d.output))
            .map(|a: &Arg<'_, Self>| VulkanKernelArg {
                buffer: a.buffer,
                offset: a.offset,
                elems: a.elems,
            })
            .collect();
        let step = self
            .open
            .as_mut()
            .ok_or(VulkanGpuError::NotRecording { op: "dispatch" })?;
        self.ctx.record_dispatch(
            &mut step.graph,
            &d.kernel.key,
            &d.kernel.pipeline,
            workgroup,
            threads,
            &args,
        )?;
        step.commands_since_cut += 1;
        step.work_since_cut += d.work;
        Ok(())
    }

    fn copy(
        &mut self,
        src: &VulkanBuffer,
        src_offset: u64,
        dst: &VulkanBuffer,
    ) -> Result<(), VulkanGpuError> {
        self.make_room("copy", 0)?;
        let step = self
            .open
            .as_mut()
            .ok_or(VulkanGpuError::NotRecording { op: "copy" })?;
        self.ctx
            .record_copy(&mut step.graph, src, src_offset, dst)?;
        step.commands_since_cut += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<VulkanGraph, VulkanGpuError> {
        let step = self
            .open
            .take()
            .ok_or(VulkanGpuError::NotRecording { op: "finish" })?;
        Ok(self.ctx.end_graph(step.graph)?)
    }

    fn begin_step(&mut self) -> Result<(), VulkanGpuError> {
        // The previous step's staged fault and timing are stale; the replays of this step accumulate.
        self.fault = None;
        self.time = DeviceTime::Unknown;
        Ok(())
    }

    fn replay(&mut self, recording: &VulkanGraph) -> Result<(), VulkanGpuError> {
        let replay = recording.replay()?;
        // The first trap of the step is the one reported: later stages ran on state it left.
        if self.fault.is_none() {
            self.fault = replay.fault;
        }
        if let Some(time) = replay.time {
            accumulate_time(&mut self.time, time);
        }
        Ok(())
    }

    fn write_with(
        &mut self,
        dst: &VulkanBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), VulkanGpuError> {
        Ok(dst.write_with(offset, len, fill)?)
    }

    fn read(&mut self, src: &VulkanBuffer, out: &mut [u8]) -> Result<(), VulkanGpuError> {
        Ok(src.read_bytes(out)?)
    }

    fn synchronize(&mut self) -> Result<(), VulkanGpuError> {
        // `replay` already fence-waited every submission (see the module doc). What is left to raise
        // is the replay's kernel assert, at the point the contract classifies faults.
        match self.fault.take() {
            Some(KernelFault { kernel, code }) => Err(VulkanGpuError::Fault { kernel, code }),
            None => Ok(()),
        }
    }

    fn device_time(&self) -> DeviceTime {
        self.time.clone()
    }

    fn abort(&mut self) -> Result<(), VulkanGpuError> {
        // Recording never submits (see the module doc): dropping the attempted recording is the whole
        // cleanup. `self.open` is the only Rust-level state abort must clear, plus whatever the failed step
        // staged.
        self.open = None;
        self.fault = None;
        self.time = DeviceTime::Unknown;
        // CR30: a lost submission already poisoned the device, and no later submission can run. Reporting
        // that here is what lets `Engine` set its own `poisoned` flag instead of re-attempting (and
        // re-failing) every later call.
        if self.ctx.is_poisoned() {
            return Err(poot_vulkan_runtime::VulkanError::Poisoned { op: "abort" }.into());
        }
        Ok(())
    }

    fn classify_fault(&self, error: &VulkanGpuError) -> Option<(String, u32)> {
        match error {
            VulkanGpuError::Fault { kernel, code } => Some((kernel.clone(), *code)),
            VulkanGpuError::Runtime(_)
            | VulkanGpuError::AlreadyRecording
            | VulkanGpuError::NotRecording { .. } => None,
        }
    }
}
