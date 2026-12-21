//! `RocmDevice`: the ROCm/HSA implementation of the executor contract's [`poot_executor::Device`]
//! (Card 548, ADR-0003), over [`poot_rocm_runtime`]'s AQL record/replay primitives.
//!
//! A recording is a [`PacketBlock`] of AQL packets. `begin` opens one; `dispatch`/`copy` each build a
//! kernarg buffer, check the dispatch and encode its packet ([`RocmContext::prepare_dispatch`]), never
//! touching the queue (no HSA dispatch, no wait); `finish` hands the block to the caller as a
//! [`RocmRecording`]. `replay` is the one method that submits to hardware: it copies the block into the
//! queue ([`RocmContext::enqueue_block`]), checking nothing per dispatch, rings the doorbell once per chunk
//! and returns without waiting. A step's stages enqueue back to back (each batch orders after the last
//! behind the AQL barrier), and `synchronize` is the one host wait, on the newest batch's completion
//! signal.
//!
//! `Device::copy` has no native ROCm primitive to record into the same AQL stream (HSA's async-copy
//! engine is a separate queue with its own signal, not an AQL packet this recording's BARRIER-ordered
//! replay could sequence against), so it dispatches the engine's copy kernel instead
//! ([`CopyMechanism::Kernel`]): one thread per `u32` word, dtype-agnostic, so every copy is sized by the
//! buffers' byte capacity (`byte_capacity / 4` words) and never by their logical element count. The
//! runtime allocates whole words, so a buffer of an odd number of bytes owns the word its last byte is in
//! and a word copy covers it. The device compiles nothing: the engine owns the kernel and hands it over
//! through [`Device::copy_mechanism`].

use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, CooperativeDispatch, CooperativeError, CooperativeGridLimit, CopyKernel, CopyKernelSink,
    CopyMechanism, Device, DeviceDispatch, DeviceTime, DispatchDeviceTime, DmaBuf, LaunchKind,
    MeasuredDeviceTime, ShareError, SharedMemory,
};
use poot_graph_plan::Target;
use poot_rocm_runtime::{
    BoundKernarg, DispatchSpan, KernargSlot, KernelHandle, PacketBlock, PreparedDispatch,
    RocmBuffer, RocmContext, RocmContextOptions, RocmError,
};
use poot_runtime_common::{BufferRole, DeviceIdentity, MemoryCounterSnapshot};
use poot_target::{AmdArch, Backend, BufferStorage, ElementKind, ShareMechanism, TargetId};

use crate::error::RocmGpuError;

/// One loaded kernel: its handle shares the HSA executable, so the code object stays loaded for as
/// long as any handle (or recording holding one) does.
pub struct RocmKernel {
    kernel: KernelHandle,
}

/// The open recording: each dispatch checked and encoded as it is recorded, with, per packet, whether it is
/// one of the engine's buffer copies (state commits, output snapshots) rather than a dispatch of a plan step:
/// the copy kernel runs on the same queue but is not a step the engine labels.
#[derive(Default)]
struct OpenRecording {
    packets: Vec<PreparedDispatch>,
    copies: Vec<bool>,
}

impl OpenRecording {
    fn push(&mut self, packet: PreparedDispatch, is_copy: bool) {
        self.packets.push(packet);
        self.copies.push(is_copy);
    }
}

/// A recorded step: the packet block built between `begin` and `finish`, which `replay` copies into the
/// context's queue. A recording owns what it addresses: the block keeps each code object loaded and each
/// kernarg segment, with every data buffer whose device address it holds, so none can be freed while the
/// recording (or a batch it enqueued) lives.
pub struct RocmRecording {
    block: PacketBlock,
    /// `copies[i]` is whether packet `i` is a buffer copy.
    copies: Box<[bool]>,
}

/// The ROCm (HSA/AQL) implementation of [`poot_executor::Device`]: owns one [`RocmContext`], records a
/// step as a list of captured AQL dispatch packets and replays it. A multi-device program holds one
/// per GPU.
pub struct RocmDevice {
    ctx: RocmContext,
    arch: AmdArch,
    /// The open step's recording so far; `Some` between `begin` and `finish` (mirrors
    /// `poot_wgpu_device::WgpuDevice`).
    open: Option<OpenRecording>,
    /// The engine's copy kernel and its compiled workgroup shape (see the module doc), once
    /// the engine has loaded it ([`Device::copy_mechanism`]): `Device::copy` takes no kernel or launch shape, so this
    /// is the only place either is known.
    copy: Option<CopyLaunch>,
    /// For each packet replayed since [`Device::begin_step`], whether it is a buffer copy: the HSA profiler
    /// reports one span per packet, and the engine's per-dispatch labels cover the plan steps only.
    replayed_copies: Vec<bool>,
}

/// The loaded copy kernel and the workgroup shape it was compiled for.
struct CopyLaunch {
    kernel: RocmKernel,
    workgroup: [u32; 3],
}

/// Receives the engine's copy kernel into the device's copy slot ([`Device::copy_mechanism`]).
struct CopyLoader<'a> {
    ctx: &'a RocmContext,
    slot: &'a mut Option<CopyLaunch>,
}

impl CopyKernelSink<RocmGpuError> for CopyLoader<'_> {
    fn load(&mut self, copy: CopyKernel) -> Result<(), RocmGpuError> {
        let module = self.ctx.load_hsaco(copy.kernel())?;
        let kernel = self
            .ctx
            .lookup_kernel(&module, copy.kernel().entry_point())?;
        *self.slot = Some(CopyLaunch {
            kernel: RocmKernel { kernel },
            workgroup: copy.workgroup(),
        });
        Ok(())
    }
}

impl RocmDevice {
    /// A device on the default GPU, with no device timing; see [`Self::new_with_device_timing`].
    pub fn new() -> Result<Self, RocmGpuError> {
        Self::from_context(RocmContext::new()?)
    }

    /// Like [`Self::new`], but the queue's profiler is on and every replayed dispatch carries its own
    /// completion signal, so [`Device::device_time`] is `Measured` from the dispatches' HSA
    /// timestamps. The per-packet signals cost one create, read and destroy per dispatch, so a timed
    /// device is diagnostic, not throughput evidence.
    pub fn new_with_device_timing() -> Result<Self, RocmGpuError> {
        Self::from_context(RocmContext::new_with_options(RocmContextOptions {
            device_timing: true,
            ..RocmContextOptions::default()
        })?)
    }

    /// A device on the default GPU for a process that was launched with `device_ring_override` in
    /// `HSA_ALLOCATE_QUEUE_DEV_MEM` (see `RocmContextOptions::device_ring_override`); `device_timing` is as in
    /// [`Self::new_with_device_timing`]. The production open path: the process edge reports the launch, the
    /// library never reads the environment.
    pub fn open(
        device_timing: bool,
        device_ring_override: Option<bool>,
    ) -> Result<Self, RocmGpuError> {
        Self::from_context(RocmContext::new_with_options(RocmContextOptions {
            device_timing,
            device_ring_override,
            ..RocmContextOptions::default()
        })?)
    }

    /// A device over an already-opened `ctx`: derives the GPU architecture from the context's ISA name.
    ///
    /// # Errors
    ///
    /// [`RocmGpuError::Arch`] when the ISA name carries no `gfx` code: kernels are compiled for the
    /// architecture the GPU reports, never for an assumed one.
    pub fn from_context(ctx: RocmContext) -> Result<Self, RocmGpuError> {
        let arch = AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront())?;
        Ok(Self {
            ctx,
            arch,
            open: None,
            copy: None,
            replayed_copies: Vec::new(),
        })
    }

    /// Borrow the underlying context (diagnostic probes: VRAM queries, device caps).
    pub fn context(&self) -> &RocmContext {
        &self.ctx
    }

    /// The open recording, or [`RocmGpuError::NotRecording`] for `op`.
    fn recording(&mut self, op: &'static str) -> Result<&mut OpenRecording, RocmGpuError> {
        self.open.as_mut().ok_or(RocmGpuError::NotRecording { op })
    }

    /// Bind one kernarg of flat `(ptr: u64, len: u64)` pairs, `[in0, in1, ..., out]` (the
    /// output last; a launch metadata buffer is already the last entry of `inputs` by the
    /// time `Execution::walk` calls `dispatch`, so there is no separate meta slot to carry here - mirrors
    /// `poot-wgpu-device`'s single flat kernarg layout, ROCm's own flavor of "one dispatch, one buffer").
    /// `len`'s unit is the kernel body's own: a generated kernel's typed slice parameters (`&[f32]`,
    /// `&[i32]`, ...) take the buffer's logical element count (`RocmBuffer::elem_count`), but
    /// the copy kernel's `&[u32]` parameters take the buffer's u32 WORD count instead - never the same
    /// number for an element narrower than 4 bytes (bf16/f16/i8: `elem_count` over-reports by
    /// 2x/4x; `poot-target::ElementKind` has no element wider than 4 bytes today, so there is no
    /// under-report case to name). Callers pass each buffer's length explicitly so this one writer
    /// serves both without silently assuming every element is 4 bytes wide; `copy` computes the
    /// copy-specific one. The result owns a clone of every bound buffer.
    fn bind_kernarg(
        &self,
        kernel: &KernelHandle,
        in_bufs: &[KernargSlot<'_>],
        out_buf: KernargSlot<'_>,
    ) -> Result<BoundKernarg, RocmGpuError> {
        let slots: Vec<KernargSlot<'_>> = in_bufs.iter().copied().chain([out_buf]).collect();
        Ok(self.ctx.bind_kernarg(kernel, &slots)?)
    }
}

/// `grid[i] = ceil(threads[i] / workgroup[i]) * workgroup[i]`, `block[i] = workgroup[i]`: every AQL
/// dispatch here is padded up to a whole number of workgroups per dimension across all 3 dims. Every kernel body this crate
/// dispatches carries its own `i < len` tail guard, so padded threads never read or write past a
/// buffer's real length.
fn padded_launch(threads: [u32; 3], workgroup: [u32; 3]) -> ((u32, u32, u32), (u32, u32, u32)) {
    let dim = |i: usize| {
        let wg = workgroup[i].max(1);
        threads[i].max(1).div_ceil(wg).saturating_mul(wg)
    };
    (
        (dim(0), dim(1), dim(2)),
        (
            workgroup[0].max(1),
            workgroup[1].max(1),
            workgroup[2].max(1),
        ),
    )
}

impl Device for RocmDevice {
    type Buffer = RocmBuffer;
    type Kernel = RocmKernel;
    type Recording = RocmRecording;
    type Error = RocmGpuError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        self.ctx.memory_topology()
    }

    fn export(
        &mut self,
        buffer: &Self::Buffer,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        if !self.memory_topology().share.export.contains(&mechanism) {
            return Err(ShareError::Unsupported(mechanism));
        }
        match mechanism {
            ShareMechanism::DmaBuf => {
                let (fd, offset) = self
                    .ctx
                    .export_dma_buf(buffer)
                    .map_err(|error| ShareError::Device(Box::new(RocmGpuError::from(error))))?;
                Ok(SharedMemory::DmaBuf(DmaBuf {
                    fd,
                    offset,
                    bytes: buffer.byte_capacity() as u64,
                    exporter: std::rc::Rc::new(buffer.clone()),
                }))
            }
        }
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, RocmGpuError> {
        CopyMechanism::Kernel(Box::new(CopyLoader {
            ctx: &self.ctx,
            slot: &mut self.copy,
        }))
    }

    fn backend_name(&self) -> &'static str {
        "rocm"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::AmdGcn(self.arch),
            caps: self.ctx.device_caps(),
        }
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.ctx.memory()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        self.ctx.vram_free_bytes()
    }

    fn unified_memory(&self) -> bool {
        self.ctx.is_unified_memory()
    }

    fn identity(&self) -> Option<DeviceIdentity> {
        self.ctx.identity()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<RocmBuffer, RocmGpuError> {
        Ok(self.ctx.allocate(role, storage, elems)?)
    }

    fn view(
        &self,
        buffer: &RocmBuffer,
        storage: BufferStorage,
    ) -> Result<RocmBuffer, RocmGpuError> {
        Ok(buffer.view(storage)?)
    }

    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        buffer.elem_count()
    }

    fn load_kernel(
        &mut self,
        _key: &str,
        kernel: CompiledKernel,
    ) -> Result<RocmKernel, RocmGpuError> {
        let module = self.ctx.load_hsaco(&kernel)?;
        let handle = self.ctx.lookup_kernel(&module, kernel.entry_point())?;
        Ok(RocmKernel { kernel: handle })
    }

    fn begin(&mut self) -> Result<(), RocmGpuError> {
        // Always opens a recording (see the module doc, mirroring `WgpuDevice::begin`). Recording never touches the device (building a kernarg
        // buffer is a host write into host-visible kernarg memory, not a dispatch), so a failed
        // begin/dispatch/copy/finish can never have mutated device state.
        if self.open.is_some() {
            return Err(RocmGpuError::AlreadyRecording);
        }
        self.open = Some(OpenRecording::default());
        Ok(())
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), RocmGpuError> {
        self.recording("dispatch")?;
        // A thread-grid device: an AIE or NPU invocation has no grid to run, and its kernel was never loadable here.
        let (threads, workgroup) = match d.launch {
            LaunchKind::Grid { threads, workgroup } => (threads, workgroup),
            LaunchKind::Aie(invocation) => {
                return Err(RocmError::WrongKernelTarget {
                    actual: TargetId::Aie(invocation.target()),
                }
                .into());
            }
            LaunchKind::VpuGraph(invocation) => {
                return Err(RocmError::WrongKernelTarget {
                    actual: TargetId::Vpu(invocation.target()),
                }
                .into());
            }
        };
        let in_bufs: Vec<&RocmBuffer> = d.inputs.iter().map(|a: &Arg<'_, Self>| a.buffer).collect();
        // Card 547b: each argument's own logical element count from the plan, never
        // the bound buffer's `elem_count()` (an arena slot's buffer is sized to its largest
        // occupant, which can exceed this particular dispatch's operand).
        fn slot<'a>(a: &Arg<'a, RocmDevice>) -> KernargSlot<'a> {
            KernargSlot {
                buffer: a.buffer,
                offset: a.offset,
                len: a.elems as u64,
            }
        }
        let in_slots: Vec<KernargSlot<'_>> = d.inputs.iter().map(slot).collect();
        let kernarg = self.bind_kernarg(&d.kernel.kernel, &in_slots, slot(&d.output))?;
        let mut elements: Vec<ElementKind> = in_bufs.iter().map(|b| b.element()).collect();
        elements.push(d.output.buffer.element());
        let (grid, block) = padded_launch(threads, workgroup);
        let packet =
            self.ctx
                .prepare_dispatch(&d.kernel.kernel, &kernarg, &elements, grid, block)?;
        self.recording("dispatch")?.push(packet, false);
        Ok(())
    }

    fn copy(
        &mut self,
        src: &RocmBuffer,
        src_offset: u64,
        dst: &RocmBuffer,
    ) -> Result<(), RocmGpuError> {
        self.recording("copy")?;
        let (src_bytes, dst_bytes) = (src.byte_capacity(), dst.byte_capacity());
        if src_offset.saturating_add(dst_bytes as u64) > src_bytes as u64 {
            return Err(RocmGpuError::CopyWindow {
                src: src_bytes,
                src_offset,
                dst: dst_bytes,
            });
        }
        // The copy kernel moves whole words and the runtime allocates them, so the last word of an odd-width
        // buffer is owned; a buffer that is not word-sized would be written past its end.
        if !dst_bytes.is_multiple_of(4) {
            return Err(RocmGpuError::CopyNotWordAligned { bytes: dst_bytes });
        }
        let copy = self.copy.as_ref().ok_or(RocmGpuError::CopyKernelMissing)?;
        let words = dst_bytes / 4;
        let threads = u32::try_from(words).map_err(|_| RocmGpuError::CopyTooLarge { words })?;
        let words = words as u64;
        let kernarg = self.bind_kernarg(
            &copy.kernel.kernel,
            &[KernargSlot {
                buffer: src,
                offset: src_offset,
                len: words,
            }],
            KernargSlot::at_base(dst, words),
        )?;
        let (grid, block) = padded_launch([threads, 1, 1], copy.workgroup);
        let packet = self.ctx.prepare_dispatch(
            &copy.kernel.kernel,
            &kernarg,
            &[ElementKind::I32, ElementKind::I32],
            grid,
            block,
        )?;
        self.recording("copy")?.push(packet, true);
        Ok(())
    }

    fn finish(&mut self) -> Result<RocmRecording, RocmGpuError> {
        let open = self
            .open
            .take()
            .ok_or(RocmGpuError::NotRecording { op: "finish" })?;
        Ok(RocmRecording {
            block: PacketBlock::new(open.packets),
            copies: open.copies.into_boxed_slice(),
        })
    }

    fn begin_step(&mut self) -> Result<(), RocmGpuError> {
        self.ctx.clear_dispatch_spans();
        self.replayed_copies.clear();
        Ok(())
    }

    /// The block's packets are copied into the queue: nothing is checked or built per dispatch, and the host
    /// cost grows with the dispatches only by that copy.
    fn replay(&mut self, recording: &RocmRecording) -> Result<(), RocmGpuError> {
        self.ctx.enqueue_block(&recording.block)?;
        self.replayed_copies.extend_from_slice(&recording.copies);
        Ok(())
    }

    fn blocked_time(&self) -> Option<std::time::Duration> {
        Some(self.ctx.blocked_time())
    }

    fn measures_device_time(&self) -> bool {
        self.ctx.measures_device_time()
    }

    fn write_with(
        &mut self,
        dst: &RocmBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), RocmGpuError> {
        Ok(self.ctx.write_with(dst, offset, len, fill)?)
    }

    fn read(&mut self, src: &RocmBuffer, out: &mut [u8]) -> Result<(), RocmGpuError> {
        Ok(self.ctx.read_bytes(src, out)?)
    }

    fn synchronize(&mut self) -> Result<(), RocmGpuError> {
        // The step's one host wait (the module doc): it completes every batch `replay` enqueued, and
        // a timeout surfaces here, classified the way a replay failure is (CR30: abort, mark
        // NeedsReset).
        Ok(self.ctx.synchronize()?)
    }

    /// The dispatches the step's `synchronize` completed, from the HSA profiler's start/end ticks
    /// (POOT-1079). `Unknown` for a device not built with [`Self::new_with_device_timing`], or a step
    /// that completed no dispatch - never host wall, never a fabricated zero (Card 552).
    fn device_time(&self) -> DeviceTime {
        measured(&self.ctx.dispatch_spans(), &self.replayed_copies)
    }

    fn abort(&mut self) -> Result<(), RocmGpuError> {
        // Recording never touches the device (see the module doc). Batches an earlier stage of the
        // failed step enqueued are still in flight and read its buffers, so abort completes them
        // before the engine releases anything. `self.open` is the only other Rust-level state abort must
        // clear.
        self.open = None;
        self.replayed_copies.clear();
        self.ctx.clear_dispatch_spans();
        // The drain's error or post-drain poison check is the answer: a fault can land right as a
        // drain catches up, and failing the abort makes `Engine` set its own `poisoned` flag and
        // refuse every later call at once (CR30).
        Ok(self.ctx.abort_drain()?)
    }

    fn cooperative_grid_limit(
        &self,
        kernel: &RocmKernel,
        workgroup: [u32; 3],
    ) -> Result<CooperativeGridLimit, CooperativeError> {
        let (compute_units, blocks_per_cu) = self
            .ctx
            .cooperative_occupancy(&kernel.kernel, workgroup)
            .map_err(|error| map_rocm_coop_error(self.backend_name(), error))?;
        Ok(CooperativeGridLimit::new(compute_units, blocks_per_cu))
    }

    fn dispatch_cooperative(
        &mut self,
        d: CooperativeDispatch<'_, Self>,
    ) -> Result<(), CooperativeError> {
        if self.open.is_some() {
            return Err(CooperativeError::RecordingOpen {
                backend: self.backend_name(),
            });
        }
        let limit = self.cooperative_grid_limit(d.kernel, d.workgroup)?;
        limit.admits(d.grid, d.workgroup)?;
        fn slot<'a>(a: &Arg<'a, RocmDevice>) -> KernargSlot<'a> {
            KernargSlot {
                buffer: a.buffer,
                offset: a.offset,
                len: a.elems as u64,
            }
        }
        let in_slots: Vec<KernargSlot<'_>> = d.inputs.iter().map(slot).collect();
        let kernarg = self
            .bind_kernarg(&d.kernel.kernel, &in_slots, slot(&d.output))
            .map_err(|error| CooperativeError::Device(Box::new(error)))?;
        let mut elements: Vec<ElementKind> = d.inputs.iter().map(|a| a.buffer.element()).collect();
        elements.push(d.output.buffer.element());
        self.ctx
            .dispatch_cooperative(&d.kernel.kernel, &kernarg, &elements, d.grid, d.workgroup)
            .map_err(|error| map_rocm_coop_error(self.backend_name(), error))?;
        self.replayed_copies.push(false);
        Ok(())
    }
}

fn map_rocm_coop_error(backend: &'static str, error: RocmError) -> CooperativeError {
    match error {
        RocmError::CooperativeUnsupported => CooperativeError::Unsupported { backend },
        RocmError::CooperativeInvalidGeometry { grid, workgroup } => {
            CooperativeError::InvalidGeometry { grid, workgroup }
        }
        RocmError::CooperativeExceedsCoResidency {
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
        other => CooperativeError::Device(Box::new(RocmGpuError::from(other))),
    }
}

/// A step's device time from its packets' spans: `Unknown` for none, else the first start to the last end over every
/// packet, and, over the packets that are plan-step dispatches (`copies[i]` false), their summed durations and each
/// duration indexed by the dispatch's order among the dispatches. A buffer copy runs on the same queue and has a span
/// of its own, but the engine labels dispatches by their order among the plan's steps, so a copy takes no index.
fn measured(spans: &[DispatchSpan], copies: &[bool]) -> DeviceTime {
    let (Some(start), Some(end)) = (
        spans.iter().map(|span| span.start).min(),
        spans.iter().map(|span| span.end).max(),
    ) else {
        return DeviceTime::Unknown;
    };
    let dispatches: Vec<DispatchDeviceTime> = spans
        .iter()
        .zip(copies.iter().chain(std::iter::repeat(&false)))
        .filter(|(_, is_copy)| !**is_copy)
        .enumerate()
        .map(|(index, (span, _))| DispatchDeviceTime {
            index,
            duration: span.duration(),
        })
        .collect();
    DeviceTime::Measured(MeasuredDeviceTime {
        sum_of_dispatch_durations: Some(dispatches.iter().map(|d| d.duration).sum()),
        device_span: Some(end.saturating_sub(start)),
        dispatches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn span(start_us: u64, end_us: u64) -> DispatchSpan {
        DispatchSpan {
            start: Duration::from_micros(start_us),
            end: Duration::from_micros(end_us),
        }
    }

    /// A buffer copy has a span of its own on the queue, but the engine labels dispatches by their order among the
    /// plan's steps: the copies around and between them take no index, and their time is outside the dispatch sum
    /// (the span still covers them). Before this every label after a stage's commit copies was three packets off on a
    /// real model (POOT-1568: the 'slow combine reduce' was another kernel's time).
    ///
    /// Mutation: drop the `.filter(|(_, is_copy)| !**is_copy)` in [`measured`]; the copies get indices 0 and 3 and
    /// the sum includes them, so the index assertion goes red (observed: left `[(0, 5µs), (1, 10µs), (2, 20µs), (3, 7µs)]`).
    #[test]
    fn copies_take_no_dispatch_index_and_no_dispatch_time() {
        let spans = [span(0, 5), span(6, 16), span(17, 37), span(38, 45)];
        let copies = [true, false, false, true];
        let DeviceTime::Measured(m) = measured(&spans, &copies) else {
            panic!("four spans are a measured step");
        };
        let dispatches: Vec<(usize, Duration)> =
            m.dispatches.iter().map(|d| (d.index, d.duration)).collect();
        assert_eq!(
            dispatches,
            [
                (0, Duration::from_micros(10)),
                (1, Duration::from_micros(20))
            ],
            "the two dispatches, indexed among themselves"
        );
        assert_eq!(m.sum_of_dispatch_durations, Some(Duration::from_micros(30)));
        assert_eq!(m.device_span, Some(Duration::from_micros(45)));
    }
}
