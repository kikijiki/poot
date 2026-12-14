#[cfg(not(test))]
use crate::driver::ResourceDispatch;
use crate::graph::{
    GraphCore, GraphTiming, META_CHUNK_BYTES, MetaArena, MetaBlock, RecordingGraph,
    TIMESTAMP_CAPACITY, Timestamps, TrapSlot, VulkanGraph, allocate_and_begin,
    create_graph_resources,
};
use crate::hazards::{BufferRange, HazardTracker};
use crate::{Pipeline, VulkanBuffer, VulkanContext, VulkanError};
use ash::vk;
use poot_codegen::CompiledKernel;
use poot_runtime_common::BufferRole;
use poot_target::{ArgAccess, BufferStorage, ElementKind, LogicalDType};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Descriptor sets a pool is created for. A pool that runs out of sets or descriptors is replaced
/// rather than grown, so a graph of thousands of dispatches needs a few dozen pools, not one per
/// dispatch.
const SETS_PER_POOL: u32 = 256;
/// Descriptors a pool reserves per set; a kernel binding more still fits while the pool has room.
const DESCRIPTORS_PER_SET: u32 = 12;

/// One kernel argument of a dispatch: the buffer, and the element count the kernel is told it holds.
///
/// The count is the plan's own, not the buffer's capacity: an arena slot's buffer is sized to its
/// largest occupant, and a smaller value sharing it must not let a kernel read or write past its own
/// operand (Card 547b; Card 546a F8). The runtime refuses a count beyond the buffer's capacity
/// ([`VulkanError::ArgExceedsBuffer`]); the executor bounds it first on the device path
/// (`poot_executor::DispatchError::ArgExceedsBuffer`).
#[derive(Clone, Copy)]
pub struct VulkanKernelArg<'a> {
    /// The buffer the kernel reads or writes; it must belong to the same [`VulkanContext`] as the dispatch.
    pub buffer: &'a VulkanBuffer,
    /// Byte offset of the window in `buffer`, a multiple of the device's `minStorageBufferOffsetAlignment`, else the
    /// dispatch is refused. Fixed when the dispatch is recorded.
    pub offset: u64,
    /// Element count the kernel is told the window holds, in the argument schema's element kind. It must be at most the
    /// buffer's capacity from `offset` on, else the dispatch is refused.
    pub elems: usize,
}

impl VulkanContext {
    /// Begin recording a new graph (spec 133 P2 slice 2a, FR-008 step 2): allocate a command pool,
    /// the first command buffer and its fences, then `vkBeginCommandBuffer` without `ONE_TIME_SUBMIT` (the
    /// buffers are submitted many times). `SIMULTANEOUS_USE` is not needed because a
    /// replay submits each command buffer once and fence-waits all of them before returning, so a command
    /// buffer is never pending twice. Each
    /// following [`VulkanContext::record_dispatch`] or [`VulkanContext::record_copy`] records one command; call
    /// [`VulkanContext::end_graph`] to finish and obtain the replayable [`VulkanGraph`].
    ///
    /// [`GraphTiming::PerDispatch`] adds a timestamp query pool, reset at the start of the first command
    /// buffer, and is refused with [`VulkanError::TimestampsUnavailable`] on a queue family that
    /// writes none.
    pub fn begin_graph(&self, timing: GraphTiming) -> Result<RecordingGraph, VulkanError> {
        self.owner.check_live("begin_graph")?;
        if timing == GraphTiming::PerDispatch && !self.timestamps_supported() {
            return Err(VulkanError::TimestampsUnavailable);
        }
        let resources = create_graph_resources(&self.owner, self.queue_family_index)?;
        let mut core = GraphCore {
            command_pool: resources.command_pool,
            segments: vec![resources.command_buffer],
            fences: resources.fences,
            desc_pools: Vec::new(),
            held: Vec::new(),
            pipelines: Vec::new(),
            meta: MetaArena::default(),
            traps: Vec::new(),
            dispatch_count: 0,
            commands_in_segment: 0,
            hazards: HazardTracker::default(),
            barrier_count: 0,
            timestamps: None,
            owner: Arc::clone(&self.owner),
        };
        if timing == GraphTiming::PerDispatch {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(TIMESTAMP_CAPACITY);
            // SAFETY: `self.device` is valid; `info` outlives the call.
            let pool = unsafe { self.device.create_query_pool(&info, None)? };
            core.timestamps = Some(Timestamps {
                pool,
                written: 0,
                overflowed: false,
                period_ns: self.timestamp_period_ns,
                valid_mask: self.timestamp_valid_mask,
                spans: Vec::new(),
            });
            // SAFETY: the first command buffer is recording (just begun) and outside a render pass;
            // the pool is new and holds `TIMESTAMP_CAPACITY` queries, all reset here before any write.
            unsafe {
                self.device
                    .cmd_reset_query_pool(core.segments[0], pool, 0, TIMESTAMP_CAPACITY);
            }
        }
        Ok(RecordingGraph { core })
    }

    /// Whether this context's queue family writes device timestamps at all.
    pub fn timestamps_supported(&self) -> bool {
        self.timestamp_period_ns > 0.0 && self.timestamp_valid_mask != 0
    }

    /// The cached pipeline for `key`, built from `kernel` on a miss. A hit is returned only for the
    /// same kernel: a key reused for a kernel with different code, argument schema or trap shape is
    /// refused ([`VulkanError::PipelineKeyConflict`]), so a key can never silently dispatch another
    /// body's pipeline.
    pub fn pipeline(
        &mut self,
        key: &str,
        kernel: &CompiledKernel,
    ) -> Result<Arc<Pipeline>, VulkanError> {
        self.owner.check_live("pipeline")?;
        if let Some(cached) = self.pipeline_cache.get(key) {
            if !cached.shape.matches(kernel)? {
                return Err(VulkanError::PipelineKeyConflict {
                    key: key.to_string(),
                });
            }
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(self.build_pipeline(kernel)?);
        self.pipeline_cache
            .insert(key.to_string(), Arc::clone(&built));
        self.pipeline_builds += 1;
        Ok(built)
    }

    /// Record one dispatch of `pipeline` into `graph`'s open command buffer (spec 133 P2 slice 2a,
    /// FR-007): `args` are the kernel's data buffers, inputs first then the single output last, each
    /// with the element count the kernel is told it holds (see [`VulkanKernelArg`]). The grid is
    /// `ceil(threads / wg)` per axis and must fit the device's per-axis count limits (else
    /// [`VulkanError::GridCap`]; a grid is never folded); `wg` must match the
    /// module's `LocalSize`.
    ///
    /// Allocates the dispatch's descriptor set (from the graph's pools, kept for the graph's lifetime
    /// since the command buffers are replayed) and its length block, inserts a pipeline barrier only when
    /// a bound byte range has a RAW/WAR/WAW hazard against pending commands or at the start of segment >= 2,
    /// and records the pipeline bind, descriptor bind and `vkCmdDispatch`. Never
    /// submits. Every bound buffer and the pipeline are retained by the graph. `key` names the kernel
    /// in a [`KernelFault`].
    ///
    /// The graph, the pipeline and every buffer must belong to this context's device, and `args` must
    /// match the kernel's argument schema (else [`VulkanError::ForeignObject`] /
    /// [`VulkanError::KernelArgs`]).
    pub fn record_dispatch(
        &self,
        graph: &mut RecordingGraph,
        key: &str,
        pipeline: &Arc<Pipeline>,
        wg: [u32; 3],
        threads: [u32; 3],
        args: &[VulkanKernelArg<'_>],
    ) -> Result<(), VulkanError> {
        self.owner.check_live("record_dispatch")?;
        if !Arc::ptr_eq(&graph.core.owner, &self.owner) {
            return Err(VulkanError::ForeignObject { object: "graph" });
        }
        if !Arc::ptr_eq(&pipeline.owner, &self.owner) {
            return Err(VulkanError::ForeignObject { object: "pipeline" });
        }
        let groups = self.check_bindings(&pipeline.shape.args, wg, threads, args)?;

        let n = args.len();
        let mut lengths = kernel_length_bytes(args.iter().map(|a| a.elems))?;
        lengths.extend_from_slice(&crate::util::x_extent(groups, wg).to_le_bytes());
        let lengths_block = graph.core.reserve_meta(self, lengths.len())?;
        let offset = lengths_block.offset;
        {
            let queue = self.owner.lock_queue();
            lengths_block.chunk.write_with_at(
                &queue,
                "record_dispatch",
                offset,
                lengths.len(),
                &mut |range, out| {
                    out.copy_from_slice(&lengths[range.start - offset..range.end - offset])
                },
            )?;
        }
        let trap_block = if pipeline.shape.has_trap {
            let block = graph.core.reserve_meta(self, 4)?;
            Some(block)
        } else {
            None
        };
        let desc_set = graph.core.allocate_set(self, pipeline.dsl)?;

        let mut buffer_infos: Vec<vk::DescriptorBufferInfo> = args
            .iter()
            .map(|a| {
                debug_assert!(
                    a.offset < a.buffer.byte_len() as u64,
                    "check_bindings guarantees offset < buffer byte_len (VUID-VkDescriptorBufferInfo-offset-00340)"
                );
                let raw_bytes =
                    (a.elems as u64).saturating_mul(a.buffer.element().byte_width() as u64);
                let range = if raw_bytes > 0 {
                    raw_bytes
                } else {
                    vk::WHOLE_SIZE
                };
                vk::DescriptorBufferInfo::default()
                    .buffer(a.buffer.vk_buffer())
                    .offset(a.offset)
                    .range(range)
            })
            .collect();
        buffer_infos.push(
            vk::DescriptorBufferInfo::default()
                .buffer(lengths_block.chunk.vk_buffer())
                .offset(lengths_block.offset as vk::DeviceSize)
                .range(lengths_block.len as vk::DeviceSize),
        );
        if let Some(block) = &trap_block {
            buffer_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(block.chunk.vk_buffer())
                    .offset(block.offset as vk::DeviceSize)
                    .range(block.len as vk::DeviceSize),
            );
        }
        debug_assert_eq!(
            buffer_infos.len(),
            n + 1 + usize::from(pipeline.shape.has_trap)
        );
        let writes: Vec<vk::WriteDescriptorSet> = buffer_infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        // SAFETY: `writes` (and what they borrow) outlive the call; `self.device` is valid and owns
        // `desc_set` and every bound buffer (`check_bindings` checked their owner); no copies.
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let mut arg_reads = Vec::with_capacity(n);
        let mut arg_writes = Vec::with_capacity(n);
        for ((arg, info), schema) in args
            .iter()
            .zip(&buffer_infos[..n])
            .zip(pipeline.shape.args.iter())
        {
            let span = BufferRange::from_descriptor(
                info.buffer,
                arg.buffer.byte_len() as u64,
                info.offset,
                info.range,
            );
            match schema.access() {
                ArgAccess::Read => arg_reads.push(span),
                ArgAccess::Write => arg_writes.push(span),
            }
        }

        let core = &mut graph.core;
        let command_buffer = *core.segments.last().expect("a graph has a segment");
        core.barrier_before_command(
            self,
            command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            &arg_reads,
            &arg_writes,
        );
        let timed = core.timestamp_before(self, command_buffer);
        // SAFETY: `command_buffer` is recording: a `RecordingGraph` exists only between `begin_graph`
        // and the `end_graph` that consumes it, and it belongs to this device. `pipeline.pipeline`,
        // `desc_set` and `pipeline.pipeline_layout` are all valid children of this device and
        // layout-compatible (the descriptor set was allocated from `pipeline.dsl`, the same layout
        // `pipeline.pipeline_layout` was built from).
        unsafe {
            self.device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            self.device
                .cmd_dispatch(command_buffer, groups[0], groups[1], groups[2]);
        }
        if let Some(start) = timed {
            core.timestamp_after(self, command_buffer, start);
        }
        core.held.extend(args.iter().map(|a| a.buffer.clone()));
        core.pipelines.push(Arc::clone(pipeline));
        if let Some(block) = trap_block {
            core.traps.push(TrapSlot {
                kernel: key.to_string(),
                chunk: block.chunk,
                offset: block.offset,
            });
        }
        core.dispatch_count += 1;
        core.commands_in_segment += 1;
        Ok(())
    }

    /// Record a copy that fills all of `dst` from `src` starting `src_offset` bytes in (`vkCmdCopyBuffer`),
    /// ordered against earlier and later commands by exact byte-range hazard tracking (and cross-segment barriers).
    /// Both buffers must belong to this device and the window must end inside `src` ([`VulkanError::CopyWindow`]).
    pub fn record_copy(
        &self,
        graph: &mut RecordingGraph,
        src: &VulkanBuffer,
        src_offset: u64,
        dst: &VulkanBuffer,
    ) -> Result<(), VulkanError> {
        self.owner.check_live("record_copy")?;
        if !Arc::ptr_eq(&graph.core.owner, &self.owner) {
            return Err(VulkanError::ForeignObject { object: "graph" });
        }
        if !src.belongs_to(&self.owner) || !dst.belongs_to(&self.owner) {
            return Err(VulkanError::ForeignObject { object: "buffer" });
        }
        if src_offset.saturating_add(dst.byte_len() as u64) > src.byte_len() as u64 {
            return Err(VulkanError::CopyWindow {
                src: src.byte_len(),
                src_offset,
                dst: dst.byte_len(),
            });
        }
        // The same `VkBuffer` as source and destination would overlap, which `vkCmdCopyBuffer` forbids.
        if src.vk_buffer() == dst.vk_buffer() {
            return Err(VulkanError::CopyOntoItself);
        }
        let core = &mut graph.core;
        let command_buffer = *core.segments.last().expect("a graph has a segment");
        let copy_bytes = dst.byte_len() as u64;
        let reads = [BufferRange::new(src.vk_buffer(), src_offset, copy_bytes)];
        let writes = [BufferRange::new(dst.vk_buffer(), 0, copy_bytes)];
        core.barrier_before_command(
            self,
            command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            &reads,
            &writes,
        );
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(0)
            .size(dst.byte_len() as vk::DeviceSize);
        // SAFETY: `command_buffer` is recording (see `record_dispatch`); both buffers are distinct
        // children of this device created with TRANSFER_SRC | TRANSFER_DST usage, and the region covers
        // all of `dst` and the window of `src` from `src_offset` (checked above).
        unsafe {
            self.device.cmd_copy_buffer(
                command_buffer,
                src.vk_buffer(),
                dst.vk_buffer(),
                &[region],
            );
        }
        core.held.push(src.clone());
        core.held.push(dst.clone());
        core.commands_in_segment += 1;
        Ok(())
    }

    /// End the graph's open command buffer and start a new one, so a replay submits the commands
    /// before and after as two submissions, a bounded window of them pending at once (the
    /// display watchdog bounds one submission's duration, so a caller cuts long graphs by the work it
    /// records). The next command carries a barrier against everything before the cut. A no-op while
    /// the open command buffer is empty.
    pub fn cut_graph(&self, graph: &mut RecordingGraph) -> Result<(), VulkanError> {
        self.owner.check_live("cut_graph")?;
        if !Arc::ptr_eq(&graph.core.owner, &self.owner) {
            return Err(VulkanError::ForeignObject { object: "graph" });
        }
        let core = &mut graph.core;
        if core.commands_in_segment == 0 {
            return Ok(());
        }
        let open = *core.segments.last().expect("a graph has a segment");
        // SAFETY: `open` is recording (see `record_dispatch`) and belongs to this device.
        unsafe {
            self.owner
                .dispatch
                .end_command_buffer(&self.owner.device, open)?
        };
        let next = allocate_and_begin(&self.owner, core.command_pool)?;
        core.segments.push(next);
        core.commands_in_segment = 0;
        core.hazards.clear();
        Ok(())
    }

    /// Finish recording `graph` with `vkEndCommandBuffer` (spec 133 FR-008 step 2) and return the
    /// replayable [`VulkanGraph`]. Consuming the recording graph is what stops any further
    /// [`VulkanContext::record_dispatch`] from targeting it. Increments [`VulkanContext::graphs_recorded`]. A graph
    /// from another context is refused with [`VulkanError::ForeignObject`].
    pub fn end_graph(&self, graph: RecordingGraph) -> Result<VulkanGraph, VulkanError> {
        if !Arc::ptr_eq(&graph.core.owner, &self.owner) {
            return Err(VulkanError::ForeignObject { object: "graph" });
        }
        self.owner.check_live("end_graph")?;
        let open = *graph.core.segments.last().expect("a graph has a segment");
        // SAFETY: the last command buffer is recording (a `RecordingGraph` is consumed here, so it was
        // opened by `begin_graph` or a cut and never ended), and it belongs to this context's device.
        unsafe {
            self.owner
                .dispatch
                .end_command_buffer(&self.owner.device, open)?;
        }
        self.graphs_recorded.fetch_add(1, Ordering::Relaxed);
        Ok(VulkanGraph::finished(graph))
    }
}

impl GraphCore {
    /// A meta block of `len` bytes, aligned for a descriptor offset, from the arena's last chunk (a
    /// new chunk when it does not fit).
    fn reserve_meta(&mut self, ctx: &VulkanContext, len: usize) -> Result<MetaBlock, VulkanError> {
        let align = (ctx.device_caps.storage_offset_align.get() as usize).max(4);
        let stride = len.next_multiple_of(align);
        debug_assert!(stride <= META_CHUNK_BYTES);
        let fits = !self.meta.chunks.is_empty() && self.meta.used + stride <= META_CHUNK_BYTES;
        if !fits {
            let chunk = ctx.alloc_storage(
                BufferRole::Meta,
                BufferStorage::dense(ElementKind::RawBytes, LogicalDType::RawBytes),
                META_CHUNK_BYTES,
            )?;
            self.meta.chunks.push(chunk);
            self.meta.used = 0;
        }
        let offset = self.meta.used;
        self.meta.used += stride;
        Ok(MetaBlock {
            chunk: self.meta.chunks.last().expect("a chunk exists").clone(),
            offset,
            len,
        })
    }

    /// A descriptor set of `layout` from the current pool, replacing the pool when it is exhausted.
    fn allocate_set(
        &mut self,
        ctx: &VulkanContext,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, VulkanError> {
        let layouts = [layout];
        if let Some(&pool) = self.desc_pools.last() {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            // SAFETY: `pool` and `layout` are valid children of this device; `info` outlives the call.
            match unsafe { ctx.device.allocate_descriptor_sets(&info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {}
                Err(e) => return Err(e.into()),
            }
        }
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(SETS_PER_POOL * DESCRIPTORS_PER_SET)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(SETS_PER_POOL)
            .pool_sizes(&sizes);
        // SAFETY: `pool_info` outlives the call; `ctx.device` is valid.
        let pool = unsafe { ctx.device.create_descriptor_pool(&pool_info, None)? };
        // The pool is owned by the graph from here, destroyed with it even if the allocation fails.
        self.desc_pools.push(pool);
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` was just created and is empty; `layout` is a valid child of this device.
        Ok(unsafe { ctx.device.allocate_descriptor_sets(&info)? }[0])
    }

    /// Emit a pipeline barrier before an incoming command only when its byte ranges conflict
    /// (RAW/WAR/WAW) with unsynchronized pending accesses, or when it is the first command of
    /// segment >= 2 (`IN_FLIGHT_SUBMITS = 2`, since earlier submissions may still be running).
    fn barrier_before_command(
        &mut self,
        ctx: &VulkanContext,
        command_buffer: vk::CommandBuffer,
        dst_stage: vk::PipelineStageFlags,
        reads: &[BufferRange],
        writes: &[BufferRange],
    ) {
        let segment_boundary = self.commands_in_segment == 0 && self.segments.len() > 1;
        let Some(planned) =
            self.hazards
                .prepare_command(dst_stage, reads, writes, segment_boundary)
        else {
            return;
        };
        let memory_barrier = vk::MemoryBarrier::default()
            .src_access_mask(planned.src_access)
            .dst_access_mask(planned.dst_access);
        let memory_barriers = if planned.src_access.is_empty() && planned.dst_access.is_empty() {
            &[][..]
        } else {
            std::slice::from_ref(&memory_barrier)
        };
        // SAFETY: `command_buffer` is recording (a `RecordingGraph` exists only between `begin_graph`
        // and the `end_graph` that consumes it) and belongs to this device.
        unsafe {
            ctx.device.cmd_pipeline_barrier(
                command_buffer,
                planned.src_stage,
                planned.dst_stage,
                vk::DependencyFlags::empty(),
                memory_barriers,
                &[],
                &[],
            );
        }
        self.barrier_count += 1;
    }

    /// Write the start timestamp of a dispatch about to be recorded, returning its query index; `None`
    /// for an untimed graph or once the pool is full (which marks the graph's time unknown).
    ///
    /// The stamp is `TOP_OF_PIPE`, written by the command processor in command order before the dispatch
    /// launches. A stage-limited stamp (`COMPUTE_SHADER`, `BOTTOM_OF_PIPE`) is an event the dispatch does not
    /// wait for, and on RADV under GPU sharing it can complete after the dispatch has run: the dispatch then
    /// reads a few ticks (POOT-1464). The end stamp stays
    /// `COMPUTE_SHADER`: it must wait for the dispatch.
    fn timestamp_before(
        &mut self,
        ctx: &VulkanContext,
        command_buffer: vk::CommandBuffer,
    ) -> Option<u32> {
        let ts = self.timestamps.as_mut()?;
        if ts.overflowed || ts.written + 2 > TIMESTAMP_CAPACITY {
            ts.overflowed = true;
            return None;
        }
        let start = ts.written;
        ts.written += 1;
        // SAFETY: `command_buffer` is recording; `start` is a reset query of this graph's own pool.
        unsafe {
            ctx.device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                ts.pool,
                start,
            );
        }
        Some(start)
    }

    /// Write the end timestamp of the dispatch whose start was `start`.
    fn timestamp_after(
        &mut self,
        ctx: &VulkanContext,
        command_buffer: vk::CommandBuffer,
        start: u32,
    ) {
        let ts = self
            .timestamps
            .as_mut()
            .expect("a start index exists only for a timed graph");
        let end = ts.written;
        ts.written += 1;
        ts.spans.push((start, end));
        // SAFETY: `command_buffer` is recording; `end` is a reset query of this graph's own pool,
        // reserved by the capacity check in `timestamp_before`.
        unsafe {
            ctx.device.cmd_write_timestamp(
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                ts.pool,
                end,
            );
        }
    }
}

/// The little-endian `u32` lengths the SPIR-V kernel ABI reads, one per argument. A count past `u32::MAX`
/// is a typed [`VulkanError::KernelLengthTooLarge`], never a truncated length the kernel would trust as
/// its bound.
fn kernel_length_bytes(lens: impl IntoIterator<Item = usize>) -> Result<Vec<u8>, VulkanError> {
    let mut bytes = Vec::new();
    for elems in lens {
        let len = poot_runtime_common::kernel_len_u32(elems)
            .map_err(|_| VulkanError::KernelLengthTooLarge { elems })?;
        bytes.extend_from_slice(&len.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod length_tests {
    use super::*;

    /// POOT-1317: the lengths a Vulkan dispatch publishes are the `u32` the SPIR-V ABI reads; one past
    /// `u32::MAX` is refused with its count instead of wrapping to 0.
    ///
    /// Mutation: build the length with `elems as u32`; the oversize count wraps to 0 and the second
    /// assertion goes red.
    #[test]
    fn kernel_lengths_past_u32_are_a_typed_refusal() {
        assert_eq!(
            kernel_length_bytes([1, u32::MAX as usize]).unwrap(),
            [1, 0, 0, 0, 255, 255, 255, 255]
        );
        let past = u32::MAX as usize + 1;
        assert!(matches!(
            kernel_length_bytes([4, past]),
            Err(VulkanError::KernelLengthTooLarge { elems }) if elems == past
        ));
    }
}
