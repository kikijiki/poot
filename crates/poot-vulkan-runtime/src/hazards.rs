//! Exact RAW/WAR/WAW hazard tracking for recorded Vulkan graphs (`POOT-1752`).
//!
//! Tracks pending `(vk::Buffer, start..end)` read and write spans per destination pipeline stage
//! (`COMPUTE_SHADER` vs `TRANSFER`) inside a [`crate::RecordingGraph`], so consecutive independent
//! commands emit no barrier while any overlapping RAW, WAR, or WAW access emits a barrier with tight
//! source/destination stage and access masks.

use ash::vk;
use std::collections::HashMap;

/// A half-open byte range `[start, end)` within one `VkBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferRange {
    pub(crate) buffer: vk::Buffer,
    pub(crate) start: u64,
    pub(crate) end: u64,
}

impl BufferRange {
    /// Byte span `[offset, offset + len)` in `buffer`.
    pub(crate) fn new(buffer: vk::Buffer, offset: u64, len: u64) -> Self {
        Self {
            buffer,
            start: offset,
            end: offset.saturating_add(len),
        }
    }

    /// Resolve a descriptor binding's byte span in `buffer`, handling `vk::WHOLE_SIZE` by extending
    /// to `buffer_byte_len`.
    pub(crate) fn from_descriptor(
        buffer: vk::Buffer,
        buffer_byte_len: u64,
        offset: u64,
        range: vk::DeviceSize,
    ) -> Self {
        let limit = buffer_byte_len.max(offset);
        let end = if range == vk::WHOLE_SIZE {
            limit
        } else {
            offset.saturating_add(range).min(limit)
        };
        Self {
            buffer,
            start: offset,
            end,
        }
    }

    /// Whether this span covers zero bytes.
    pub(crate) fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Parameters of one `vkCmdPipelineBarrier` to record before an incoming command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlannedBarrier {
    pub(crate) src_stage: vk::PipelineStageFlags,
    pub(crate) dst_stage: vk::PipelineStageFlags,
    pub(crate) src_access: vk::AccessFlags,
    pub(crate) dst_access: vk::AccessFlags,
}

impl PlannedBarrier {
    /// Full barrier for the first command of segment >= 2 (`IN_FLIGHT_SUBMITS = 2`), ordering the
    /// new segment after every compute or transfer command in earlier submissions.
    pub(crate) fn full_segment_boundary() -> Self {
        let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let accesses = writes | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        Self {
            src_stage: stages,
            dst_stage: stages,
            src_access: writes,
            dst_access: accesses,
        }
    }
}

/// One pending read or write span on a known `VkBuffer`, tagged with the stage that performed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingSpan {
    start: u64,
    end: u64,
    stage: vk::PipelineStageFlags,
}

impl PendingSpan {
    fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start < end && start < self.end
    }
}

/// Pending accesses not yet synchronized with one destination stage (`COMPUTE_SHADER` or `TRANSFER`).
#[derive(Default)]
struct StagePending {
    reads: HashMap<vk::Buffer, Vec<PendingSpan>>,
    writes: HashMap<vk::Buffer, Vec<PendingSpan>>,
}

impl StagePending {
    fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    fn clear_src_stages(&mut self, src_stage: vk::PipelineStageFlags) {
        let retain = |map: &mut HashMap<vk::Buffer, Vec<PendingSpan>>| {
            map.retain(|_, spans| {
                spans.retain(|s| !src_stage.contains(s.stage));
                !spans.is_empty()
            });
        };
        retain(&mut self.reads);
        retain(&mut self.writes);
    }

    fn record_spans(
        map: &mut HashMap<vk::Buffer, Vec<PendingSpan>>,
        stage: vk::PipelineStageFlags,
        ranges: &[BufferRange],
    ) {
        for r in ranges {
            if r.is_empty() {
                continue;
            }
            let spans = map.entry(r.buffer).or_default();
            if spans
                .iter()
                .any(|s| s.stage == stage && s.start <= r.start && s.end >= r.end)
            {
                continue;
            }
            spans.push(PendingSpan {
                start: r.start,
                end: r.end,
                stage,
            });
        }
    }

    fn record(
        &mut self,
        stage: vk::PipelineStageFlags,
        reads: &[BufferRange],
        writes: &[BufferRange],
    ) {
        Self::record_spans(&mut self.reads, stage, reads);
        Self::record_spans(&mut self.writes, stage, writes);
    }

    /// Return the union of prior source stages that have a RAW, WAW, or WAR byte-range conflict
    /// with an incoming command's `reads` and `writes`.
    fn hazard_src_stages(
        &self,
        reads: &[BufferRange],
        writes: &[BufferRange],
    ) -> vk::PipelineStageFlags {
        let mut stages = vk::PipelineStageFlags::empty();
        // RAW: incoming read overlaps pending write.
        for r in reads {
            if r.is_empty() {
                continue;
            }
            if let Some(pws) = self.writes.get(&r.buffer) {
                for pw in pws {
                    if pw.overlaps(r.start, r.end) {
                        stages |= pw.stage;
                    }
                }
            }
        }
        // WAW (and potential read-modify-write RAW) + WAR: incoming write overlaps pending write or read.
        for w in writes {
            if w.is_empty() {
                continue;
            }
            if let Some(pws) = self.writes.get(&w.buffer) {
                for pw in pws {
                    if pw.overlaps(w.start, w.end) {
                        stages |= pw.stage;
                    }
                }
            }
            if let Some(prs) = self.reads.get(&w.buffer) {
                for pr in prs {
                    if pr.overlaps(w.start, w.end) {
                        stages |= pr.stage;
                    }
                }
            }
        }
        stages
    }

    /// Subset of `src_stage` that currently has at least one pending write in this destination bucket.
    fn pending_write_stages(&self, src_stage: vk::PipelineStageFlags) -> vk::PipelineStageFlags {
        let mut write_stages = vk::PipelineStageFlags::empty();
        for pws in self.writes.values() {
            for pw in pws {
                if src_stage.contains(pw.stage) {
                    write_stages |= pw.stage;
                }
            }
            if write_stages == src_stage {
                break;
            }
        }
        write_stages
    }
}

/// Tracks unsynchronized reads and writes within the currently open command-buffer segment.
///
/// Separate buckets per destination stage (`for_compute`, `for_transfer`) keep a tight
/// `COMPUTE_SHADER -> COMPUTE_SHADER` barrier from discarding prior compute writes that have not
/// yet been made visible to a later `TRANSFER` command (and vice versa).
#[derive(Default)]
pub(crate) struct HazardTracker {
    for_compute: StagePending,
    for_transfer: StagePending,
}

impl HazardTracker {
    /// Drop all pending state (called on `cut_graph` and when finishing a graph).
    pub(crate) fn clear(&mut self) {
        self.for_compute.clear();
        self.for_transfer.clear();
    }

    /// Decide whether a barrier is needed before an incoming command at `dst_stage`, update pending
    /// state for any emitted barrier, and record the incoming command's spans.
    pub(crate) fn prepare_command(
        &mut self,
        dst_stage: vk::PipelineStageFlags,
        reads: &[BufferRange],
        writes: &[BufferRange],
        segment_boundary: bool,
    ) -> Option<PlannedBarrier> {
        debug_assert!(
            dst_stage == vk::PipelineStageFlags::COMPUTE_SHADER
                || dst_stage == vk::PipelineStageFlags::TRANSFER
        );
        let barrier = if segment_boundary {
            self.clear();
            Some(PlannedBarrier::full_segment_boundary())
        } else {
            let planned = self.plan_barrier(dst_stage, reads, writes);
            if let Some(b) = planned {
                self.apply_barrier(b.src_stage, b.dst_stage);
            }
            planned
        };
        self.record(dst_stage, reads, writes);
        barrier
    }

    fn plan_barrier(
        &self,
        dst_stage: vk::PipelineStageFlags,
        reads: &[BufferRange],
        writes: &[BufferRange],
    ) -> Option<PlannedBarrier> {
        let pending = if dst_stage == vk::PipelineStageFlags::COMPUTE_SHADER {
            &self.for_compute
        } else {
            &self.for_transfer
        };
        let src_stage = pending.hazard_src_stages(reads, writes);
        if src_stage.is_empty() {
            return None;
        }
        let write_stages = pending.pending_write_stages(src_stage);
        let mut src_access = vk::AccessFlags::empty();
        if write_stages.contains(vk::PipelineStageFlags::COMPUTE_SHADER) {
            src_access |= vk::AccessFlags::SHADER_WRITE;
        }
        if write_stages.contains(vk::PipelineStageFlags::TRANSFER) {
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        let dst_access = if src_access.is_empty() {
            vk::AccessFlags::empty()
        } else if dst_stage == vk::PipelineStageFlags::COMPUTE_SHADER {
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
        } else {
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE
        };
        Some(PlannedBarrier {
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        })
    }

    fn apply_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
    ) {
        if dst_stage.contains(vk::PipelineStageFlags::COMPUTE_SHADER) {
            self.for_compute.clear_src_stages(src_stage);
        }
        if dst_stage.contains(vk::PipelineStageFlags::TRANSFER) {
            self.for_transfer.clear_src_stages(src_stage);
        }
    }

    fn record(
        &mut self,
        stage: vk::PipelineStageFlags,
        reads: &[BufferRange],
        writes: &[BufferRange],
    ) {
        self.for_compute.record(stage, reads, writes);
        self.for_transfer.record(stage, reads, writes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn buf(raw: u64) -> vk::Buffer {
        vk::Buffer::from_raw(raw)
    }

    #[test]
    fn independent_reads_and_disjoint_writes_emit_no_barrier_and_raw_emits_tight_compute() {
        let mut tracker = HazardTracker::default();
        let shared_in = BufferRange::new(buf(1), 0, 256);
        let out_a = BufferRange::new(buf(2), 0, 256);
        let out_b = BufferRange::new(buf(3), 0, 256);
        let out_c = BufferRange::new(buf(4), 0, 256);

        assert_eq!(
            tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[shared_in],
                &[out_a],
                false,
            ),
            None
        );
        assert_eq!(
            tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[shared_in],
                &[out_b],
                false,
            ),
            None
        );
        let barrier = tracker.prepare_command(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            &[out_a],
            &[out_c],
            false,
        );
        assert_eq!(
            barrier,
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                src_access: vk::AccessFlags::SHADER_WRITE,
                dst_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            })
        );
        // `out_b` was already synchronized with `COMPUTE_SHADER` by the barrier above.
        assert_eq!(
            tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[out_b],
                &[BufferRange::new(buf(5), 0, 256)],
                false,
            ),
            None
        );
    }

    #[test]
    fn arena_byte_ranges_separate_disjoint_views_and_catch_war_waw_and_whole_size() {
        let arena = buf(10);
        let lo = BufferRange::new(arena, 0, 256);
        let hi = BufferRange::new(arena, 256, 256);
        let overlap = BufferRange::new(arena, 128, 256);
        let whole = BufferRange::from_descriptor(arena, 1024, 0, vk::WHOLE_SIZE);
        assert_eq!(whole, BufferRange::new(arena, 0, 1024));

        // Disjoint writes on one VkBuffer emit no barrier.
        let mut tracker = HazardTracker::default();
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[lo], false),
            None
        );
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[hi], false),
            None
        );
        // Overlapping WAW across [128, 384) emits a barrier.
        assert!(
            tracker
                .prepare_command(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[],
                    &[overlap],
                    false,
                )
                .is_some()
        );

        // WAR on overlapping byte range emits a barrier; disjoint range emits none.
        let mut war_tracker = HazardTracker::default();
        assert_eq!(
            war_tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[hi], &[], false),
            None
        );
        assert_eq!(
            war_tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[lo], false),
            None
        );
        // Unrelated pending write to `lo` promotes this WAR barrier to a memory barrier covering
        // `SHADER_WRITE -> SHADER_READ | SHADER_WRITE`.
        assert_eq!(
            war_tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[hi], false),
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                src_access: vk::AccessFlags::SHADER_WRITE,
                dst_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            })
        );

        // Pure WAR against a read-only prior span with no pending writes emits an execution barrier.
        let mut pure_war_tracker = HazardTracker::default();
        assert_eq!(
            pure_war_tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[hi],
                &[],
                false,
            ),
            None
        );
        assert_eq!(
            pure_war_tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[],
                &[hi],
                false,
            ),
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                src_access: vk::AccessFlags::empty(),
                dst_access: vk::AccessFlags::empty(),
            })
        );

        // WHOLE_SIZE at offset 0 covers the entire buffer and conflicts with non-zero offset views.
        let mut whole_tracker = HazardTracker::default();
        assert_eq!(
            whole_tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[],
                &[whole],
                false,
            ),
            None
        );
        assert!(
            whole_tracker
                .prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[hi], &[], false)
                .is_some()
        );
    }

    #[test]
    fn compute_barrier_preserves_unsynced_compute_writes_for_later_transfer() {
        let mut tracker = HazardTracker::default();
        let a = BufferRange::new(buf(1), 0, 64);
        let b = BufferRange::new(buf(2), 0, 64);
        let c = BufferRange::new(buf(3), 0, 64);
        let dst = BufferRange::new(buf(4), 0, 64);

        // Cmd 1 writes a and b in COMPUTE.
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[a, b], false),
            None
        );
        // Cmd 2 reads a in COMPUTE -> emits COMPUTE -> COMPUTE barrier only.
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[a], &[c], false),
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                src_access: vk::AccessFlags::SHADER_WRITE,
                dst_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            })
        );
        // Cmd 3 copies b in TRANSFER -> must still emit COMPUTE -> TRANSFER barrier!
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::TRANSFER, &[b], &[dst], false),
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags::TRANSFER,
                src_access: vk::AccessFlags::SHADER_WRITE,
                dst_access: vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            })
        );
        // Cmd 4 reads dst in COMPUTE -> emits TRANSFER -> COMPUTE barrier.
        assert_eq!(
            tracker.prepare_command(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[dst],
                &[BufferRange::new(buf(5), 0, 64)],
                false,
            ),
            Some(PlannedBarrier {
                src_stage: vk::PipelineStageFlags::TRANSFER,
                dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
                src_access: vk::AccessFlags::TRANSFER_WRITE,
                dst_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            })
        );
    }

    #[test]
    fn segment_boundary_emits_full_barrier_and_resets_prior_state() {
        let mut tracker = HazardTracker::default();
        let a = BufferRange::new(buf(1), 0, 64);
        let b = BufferRange::new(buf(2), 0, 64);
        let c = BufferRange::new(buf(3), 0, 64);

        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[a], false),
            None
        );
        tracker.clear();
        // First command of segment >= 2 emits a full barrier even on disjoint buffers.
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[b], true),
            Some(PlannedBarrier::full_segment_boundary())
        );
        // Reading `a` (from segment 1) later in segment 2 needs no extra barrier.
        assert_eq!(
            tracker.prepare_command(vk::PipelineStageFlags::COMPUTE_SHADER, &[a], &[c], false),
            None
        );
    }
}
