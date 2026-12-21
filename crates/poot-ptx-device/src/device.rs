//! `PtxDevice`: the PTX implementation of the executor contract's [`poot_executor::Device`] (Card
//! 549, mirroring `poot_wgpu_device::WgpuDevice`, ADR-0003).
//!
//! A recording is a CUDA graph (G3c): `begin` opens a stream capture
//! ([`PtxContext::begin_capture`]), `dispatch`/`copy` enqueue onto the capturing stream (recorded,
//! not run - `PtxContext::dispatch_dev` already records during an open capture), `finish` ends the
//! capture into a replayable [`PtxGraphExec`] (via [`PtxContext::end_capture`]), and `replay` is one
//! `cuGraphLaunch` ([`PtxContext::launch_timed`]). `begin` always opens a capture and never submits.
//!
//! `Device::copy` is a native device-to-device copy node recorded into the same capture
//! ([`PtxContext::copy_buffer`], `cuMemcpyDtoDAsync` on the capturing stream), ordered like any dispatch
//! and byte-exact for any length and element kind: the device generates no kernel.

use crate::register_oracle::PtxKernelRegisters;
use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, CooperativeDispatch, CooperativeError, CooperativeGridLimit, Device, DeviceDispatch,
    DeviceTime, DispatchDeviceTime, GroupSupport, LaunchKind, MeasuredDeviceTime, TimingOptions,
};
use poot_graph_plan::Target;
use poot_ptx_runtime::{PtxBinding, PtxBuffer, PtxContext, PtxError, PtxGraphExec, PtxSpan};
use poot_runtime_common::{BufferRole, DeviceIdentity};
use poot_target::{Backend, BufferStorage, TargetId};

use crate::PtxGpuError;

/// One loaded kernel: its compiled code. The native function cache keys on the PTX text hash and entry
/// name, so the plan key [`poot_executor::Device::load_kernel`] passes is not kept.
pub struct PtxKernel {
    compiled: CompiledKernel,
}

/// A recorded step: the captured CUDA graph `replay` launches.
pub struct PtxRecording {
    exec: PtxGraphExec,
}

/// The NVIDIA/PTX implementation of [`poot_executor::Device`]: owns one [`PtxContext`] (one CUDA
/// context on one GPU), records a step as a CUDA graph and replays it. A multi-device program holds
/// one per GPU.
pub struct PtxDevice {
    ctx: PtxContext,
    /// This device's CUDA driver as the engine's compile feedback (POOT-1505): what a kernel allocates, asked of the
    /// compiler that will run the plan.
    registers: std::sync::Arc<PtxKernelRegisters>,
    /// The open step's device-timed spans (Card 552 SC-006), one per [`Self::replay`] since
    /// [`Self::begin_step`], read by [`Self::device_time`]; empty when this device was not built with
    /// [`PtxContext::new_with_device_timing`], or no step has replayed yet.
    pending_spans: Vec<PtxSpan>,
}

impl PtxDevice {
    /// A device on the default GPU, with no device timing; see [`Self::open`] for a chosen ordinal.
    pub fn new() -> Result<Self, PtxGpuError> {
        Self::with_context(PtxContext::new()?)
    }

    /// Like [`Self::new`], but every graph replay is bracketed by a CUDA event pair, so
    /// [`Device::device_time`] is `Measured` (the device span), and the graphs it captures carry a CUDA event
    /// after each dispatch, so each dispatch has its own duration. The events serialize nothing the capture
    /// did not already order, but they cost a node each: a timed device is diagnostic, not throughput evidence.
    pub fn new_with_device_timing() -> Result<Self, PtxGpuError> {
        Self::with_context(PtxContext::new_with_device_timing()?)
    }

    /// A device on GPU `ordinal`: one of the devices a [`poot_executor::Coordinator`] drives. Several
    /// may live on one host thread.
    pub fn open(ordinal: usize) -> Result<Self, PtxGpuError> {
        Self::with_context(PtxContext::open(ordinal)?)
    }

    /// [`Self::open`] with the device timing of [`Self::new_with_device_timing`].
    pub fn open_with_device_timing(ordinal: usize) -> Result<Self, PtxGpuError> {
        Self::with_context(PtxContext::open_with_device_timing(ordinal)?)
    }

    /// The device a group of `timing` opens on GPU `ordinal`: timed when the group retains detail.
    fn open_ranked(ordinal: usize, timing: &TimingOptions) -> Result<Self, PtxGpuError> {
        match timing {
            TimingOptions::CountersOnly => Self::open(ordinal),
            TimingOptions::Detailed(_) => Self::open_with_device_timing(ordinal),
        }
    }

    fn with_context(ctx: PtxContext) -> Result<Self, PtxGpuError> {
        let registers = std::sync::Arc::new(PtxKernelRegisters::new(&ctx)?);
        Ok(Self {
            ctx,
            registers,
            pending_spans: Vec::new(),
        })
    }

    /// Diagnostic access to the underlying context (e.g. `profiler()`).
    pub fn context(&self) -> &PtxContext {
        &self.ctx
    }
}

impl Device for PtxDevice {
    type Buffer = PtxBuffer;
    type Kernel = PtxKernel;
    type Recording = PtxRecording;
    type Error = PtxGpuError;

    /// CUDA devices copy to one another ([`crate::multi_device`]).
    fn group_support() -> Option<GroupSupport<Self>> {
        Some(GroupSupport::collectives(Self::open_ranked))
    }

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_runtime_common::host_memory::memory_topology(self.ctx.memory_domain())
            .at_pci(self.ctx.pci_address())
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "ptx"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: self.ctx.device_caps(),
        }
    }

    fn kernel_registers(&self) -> Option<std::sync::Arc<dyn poot_executor::KernelRegisters>> {
        Some(self.registers.clone())
    }

    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.ctx.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.ctx.vram_free_bytes()
    }

    fn identity(&self) -> Option<DeviceIdentity> {
        self.ctx.identity()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<PtxBuffer, PtxGpuError> {
        Ok(self.ctx.alloc_storage(role, storage, elems)?)
    }

    fn view(&self, buffer: &PtxBuffer, storage: BufferStorage) -> Result<PtxBuffer, PtxGpuError> {
        Ok(buffer.view(storage)?)
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        buffer.elem_count()
    }

    fn load_kernel(
        &mut self,
        _key: &str,
        kernel: CompiledKernel,
    ) -> Result<PtxKernel, PtxGpuError> {
        Ok(PtxKernel { compiled: kernel })
    }

    fn begin(&mut self) -> Result<(), PtxGpuError> {
        // Always opens a capture (see the module doc).
        Ok(self.ctx.begin_capture()?)
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), PtxGpuError> {
        // A thread-grid device: an AIE or NPU invocation has no grid to run, and its kernel was never loadable here.
        let (threads, workgroup) = match d.launch {
            LaunchKind::Grid { threads, workgroup } => (threads, workgroup),
            LaunchKind::Aie(invocation) => {
                return Err(PtxError::WrongKernelTarget {
                    actual: TargetId::Aie(invocation.target()),
                }
                .into());
            }
            LaunchKind::VpuGraph(invocation) => {
                return Err(PtxError::WrongKernelTarget {
                    actual: TargetId::Vpu(invocation.target()),
                }
                .into());
            }
        };
        // Card 547b: every argument's own logical element count from the plan, never
        // the bound buffer's capacity (an arena slot's buffer is sized to its largest occupant,
        // which can exceed this particular dispatch's operand).
        fn binding<'a>(a: &Arg<'a, PtxDevice>) -> PtxBinding<'a> {
            PtxBinding {
                buffer: a.buffer,
                offset: a.offset,
                elems: a.elems,
            }
        }
        let ins: Vec<PtxBinding<'_>> = d.inputs.iter().map(binding).collect();
        Ok(self.ctx.dispatch_dev(
            &d.kernel.compiled,
            workgroup,
            threads,
            &ins,
            binding(&d.output),
        )?)
    }

    fn copy(
        &mut self,
        src: &PtxBuffer,
        src_offset: u64,
        dst: &PtxBuffer,
    ) -> Result<(), PtxGpuError> {
        Ok(self.ctx.copy_buffer(src, src_offset, dst)?)
    }

    fn finish(&mut self) -> Result<PtxRecording, PtxGpuError> {
        let exec = self.ctx.end_capture()?;
        Ok(PtxRecording { exec })
    }

    fn begin_step(&mut self) -> Result<(), PtxGpuError> {
        self.pending_spans.clear();
        Ok(())
    }

    /// One graph launch, whatever the graph holds: the host cost does not grow with the dispatches. A timed
    /// device also records an event pair around the launch.
    fn replay(&mut self, recording: &PtxRecording) -> Result<(), PtxGpuError> {
        self.pending_spans
            .extend(self.ctx.launch_timed(&recording.exec)?);
        Ok(())
    }

    /// A replay launches a graph and returns: it waits on nothing of its own, so the total is zero. The CUDA
    /// driver holds a call on a full queue without saying so, so `None` while more than
    /// [`poot_ptx_runtime::QUEUED_PLACE_BOUND`] places of its launch queue (a launch, an event record or memory set
    /// node of a graph, a stream operation each) are counted since the last synchronize
    /// ([`PtxContext::blocked_time`]).
    fn blocked_time(&self) -> Option<std::time::Duration> {
        self.ctx.blocked_time()
    }

    fn measures_device_time(&self) -> bool {
        self.ctx.measures_device_time()
    }

    fn write_with(
        &mut self,
        dst: &PtxBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), PtxGpuError> {
        Ok(self.ctx.write_with(dst, offset, len, fill)?)
    }

    fn read(&mut self, src: &PtxBuffer, out: &mut [u8]) -> Result<(), PtxGpuError> {
        Ok(self.ctx.read_bytes(src, out)?)
    }

    fn synchronize(&mut self) -> Result<(), PtxGpuError> {
        Ok(self.ctx.synchronize()?)
    }

    /// Card 552: the window [`Self::replay`] bracketed around the step's `cuGraphLaunch`es (first
    /// stage's start to last stage's end), read once the caller has synchronized (`Engine::step`
    /// always does, strictly before calling this). `Unknown` when this device was not built with
    /// [`PtxContext::new_with_device_timing`] (SC-006: never a fabricated host-wall measurement), or
    /// if reading the event pair fails.
    fn device_time(&self) -> DeviceTime {
        let Ok(Some(span)) = self.ctx.spans_elapsed(&self.pending_spans) else {
            return DeviceTime::Unknown;
        };
        let mut durations = Vec::new();
        for pending in &self.pending_spans {
            match self.ctx.dispatch_durations(pending) {
                Ok(read) => durations.extend(read),
                Err(_) => return DeviceTime::Unknown,
            }
        }
        DeviceTime::Measured(MeasuredDeviceTime {
            sum_of_dispatch_durations: Some(durations.iter().sum()),
            device_span: Some(span),
            dispatches: durations
                .into_iter()
                .enumerate()
                .map(|(index, duration)| DispatchDeviceTime { index, duration })
                .collect(),
        })
    }

    fn abort(&mut self) -> Result<(), PtxGpuError> {
        self.ctx.abort_capture();
        // Defense in depth, as `WgpuDevice::abort`'s identical comment explains: a failed replay
        // (e.g. a mid-launch error) reaches here too, and this guarantees no pending span survives
        // into whatever runs next.
        self.pending_spans.clear();
        // A lost device can never run work again. Reporting that here, rather than succeeding, lets
        // the engine poison itself and refuse every later call instead of re-failing each one.
        Ok(self.ctx.ensure_healthy()?)
    }

    fn cooperative_grid_limit(
        &self,
        kernel: &PtxKernel,
        workgroup: [u32; 3],
    ) -> Result<CooperativeGridLimit, CooperativeError> {
        let (compute_units, blocks_per_cu) = self
            .ctx
            .cooperative_occupancy(&kernel.compiled, workgroup)
            .map_err(|error| map_ptx_coop_error(self.backend_name(), error))?;
        Ok(CooperativeGridLimit::new(compute_units, blocks_per_cu))
    }

    fn dispatch_cooperative(
        &mut self,
        d: CooperativeDispatch<'_, Self>,
    ) -> Result<(), CooperativeError> {
        let limit = self.cooperative_grid_limit(d.kernel, d.workgroup)?;
        limit.admits(d.grid, d.workgroup)?;
        fn binding<'a>(a: &Arg<'a, PtxDevice>) -> PtxBinding<'a> {
            PtxBinding {
                buffer: a.buffer,
                offset: a.offset,
                elems: a.elems,
            }
        }
        let ins: Vec<PtxBinding<'_>> = d.inputs.iter().map(binding).collect();
        let span = self
            .ctx
            .dispatch_cooperative(
                &d.kernel.compiled,
                d.grid,
                d.workgroup,
                &ins,
                binding(&d.output),
            )
            .map_err(|error| map_ptx_coop_error(self.backend_name(), error))?;
        self.pending_spans.extend(span);
        Ok(())
    }
}

fn map_ptx_coop_error(backend: &'static str, error: PtxError) -> CooperativeError {
    match error {
        PtxError::CooperativeUnsupported => CooperativeError::Unsupported { backend },
        PtxError::CooperativeInvalidGeometry { grid, workgroup } => {
            CooperativeError::InvalidGeometry { grid, workgroup }
        }
        PtxError::CooperativeExceedsCoResidency {
            requested_blocks,
            max_blocks,
            compute_units,
            blocks_per_cu,
        } => CooperativeError::ExceedsCoResidency {
            requested_blocks,
            max_blocks,
            compute_units,
            blocks_per_cu,
        },
        PtxError::CaptureOpen { .. } => CooperativeError::RecordingOpen { backend },
        other => CooperativeError::Device(Box::new(PtxGpuError::from(other))),
    }
}
