//! What a lost device left unproven. A kernel reaches its data through the addresses in its kernarg segment,
//! which the kernel log's fault report does not name. So the report a loss carries lists, for the dispatches in
//! batches not proven complete, their kernels, which of their bound buffers cover the faulting page, and which
//! of their segments differ, as the host reads them now, from what [`crate::RocmContext::bind_kernarg`] wrote.
//!
//! These are observations, not a cause. A segment that differs does not show who changed it: a host overwrite
//! or reuse and a device store into it look the same. A segment that does not differ does not show that the
//! bound values were right (the comparison is with the bytes bound, wrong ones included), that nothing
//! overwrote and restored it, or what the device read.
//!
//! Every buffer a listed dispatch binds is alive, because the dispatch holds it, so a fault in a freed
//! allocation matches no [`InFlightReport::bound_fault_page`] entry. DMA upload copies are not listed.

use crate::buffer::Pool;
use crate::hsaco::{BoundKernarg, KernelHandle};
use crate::{DeviceFault, RocmContext, UploadStrategy};
use std::collections::BTreeSet;
use std::fmt;

/// The granule a GPU memory fault reports its address in.
const FAULT_PAGE_BYTES: u64 = 4096;

/// The most entries a report lists under each heading, so a long replay's report stays readable.
const LISTED: usize = 8;

/// The dispatches of the batches not proven complete when the report was built.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InFlightReport {
    /// Their number. It includes packets that had finished inside such a batch and, for a batch whose
    /// publication failed, packets never published: the device does not say which had started or finished.
    pub dispatches: usize,
    /// The kernels those dispatches run.
    pub kernels: BTreeSet<String>,
    /// Dispatches whose kernarg segment the host cannot read (a pool in device memory).
    pub unread_kernargs: usize,
    /// Kernarg segments that differ from what was bound, each segment once, the first [`LISTED`] of them.
    pub changed_kernargs: Vec<ChangedKernarg>,
    /// Differing segments past the first [`LISTED`].
    pub unlisted_changed_kernargs: usize,
    /// Bound buffers on the faulting page, each `(kernel, slot, buffer)` once, the first [`LISTED`] of them.
    /// Empty when the fault has no address.
    pub bound_fault_page: Vec<FaultPageBinding>,
    /// Bindings of the faulting page past the first [`LISTED`].
    pub unlisted_fault_page_bindings: usize,
}

/// An [`InFlightReport`] being built, and what it has counted so far. The sets stay here: they grow with the
/// replay, and the report's `Debug` text, which an `unwrap` panic prints, is bounded by [`LISTED`].
#[derive(Default)]
pub(crate) struct InFlightBuilder {
    report: InFlightReport,
    /// The segments already counted: replays of one recording share their segments.
    changed_seen: BTreeSet<u64>,
    /// The `(kernel, slot, buffer address)` bindings already counted.
    fault_page_seen: BTreeSet<(String, usize, u64)>,
}

/// A kernarg segment that differs from what was bound: the first 8-byte word that differs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedKernarg {
    /// The kernel of the dispatch.
    pub kernel: String,
    /// The segment's device address.
    pub kernarg: u64,
    /// Byte offset of the word in the segment.
    pub offset: usize,
    /// The word [`crate::RocmContext::bind_kernarg`] wrote.
    pub wrote: u64,
    /// The word the host reads in the segment as the report is built.
    pub holds: u64,
}

/// A bound buffer that covers part of the faulting page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultPageBinding {
    /// The kernel of the dispatch.
    pub kernel: String,
    /// The kernarg slot (inputs in order, the output last).
    pub slot: usize,
    /// The buffer's base device address.
    pub buffer: u64,
    /// The buffer's byte capacity.
    pub bytes: usize,
}

/// The first 8-byte word of `holds` that differs from `wrote`, as `(byte offset, wrote, holds)`. Both are
/// whole words of one length.
fn first_changed_word(wrote: &[u8], holds: &[u8]) -> Option<(usize, u64, u64)> {
    wrote
        .as_chunks::<8>()
        .0
        .iter()
        .zip(holds.as_chunks::<8>().0)
        .enumerate()
        .find(|(_, (wrote, holds))| wrote != holds)
        .map(|(word, (&wrote, &holds))| {
            (
                word * 8,
                u64::from_le_bytes(wrote),
                u64::from_le_bytes(holds),
            )
        })
}

impl InFlightBuilder {
    /// The report of the dispatches recorded.
    pub(crate) fn finish(self) -> InFlightReport {
        self.report
    }

    /// Add one dispatch of a batch of `ctx` not proven complete. When `fault` carries a memory
    /// address, also record every bound buffer covering the faulting page; when `fault` is `None`
    /// (for example a timeout seen at context drop), `bound_fault_page` stays empty while dispatch
    /// counts, kernels and readable kernarg diffs are still collected.
    pub(crate) fn record(
        &mut self,
        ctx: &RocmContext,
        fault: Option<DeviceFault>,
        kernel: &KernelHandle,
        bound: &BoundKernarg,
    ) {
        let name = kernel.symbol();
        self.report.dispatches += 1;
        self.report.kernels.insert(name.to_owned());
        let segment = bound.kernarg();
        if segment.pool() == Pool::Fine && ctx.upload_strategy() == UploadStrategy::HostWrite {
            let words = segment.alloc.as_ptr() as *const u64;
            let holds: Vec<u8> = (0..bound.written().len() / 8)
                .flat_map(|word| {
                    // SAFETY: `HostWrite` means the fine pool is host-visible. `bound` holds the
                    // segment, whose allocation is page-aligned and holds at least `written().len()`
                    // bytes, so every word is in bounds and aligned. A lost device is not proven
                    // stopped and may be writing the segment, so no reference to it is formed: each
                    // word is copied out by one volatile read.
                    unsafe { words.add(word).read_volatile() }.to_ne_bytes()
                })
                .collect();
            if let Some((offset, wrote, holds)) = first_changed_word(bound.written(), &holds) {
                self.add_changed_kernarg(ChangedKernarg {
                    kernel: name.to_owned(),
                    kernarg: segment.device_ptr(),
                    offset,
                    wrote,
                    holds,
                });
            }
        } else {
            self.report.unread_kernargs += 1;
        }
        let Some(
            DeviceFault::MemoryFault { address, .. } | DeviceFault::MemoryError { address, .. },
        ) = fault
        else {
            return;
        };
        let page = address - address % FAULT_PAGE_BYTES;
        for (slot, buffer) in bound.buffers().iter().enumerate() {
            let base = buffer.device_ptr();
            let end = base.saturating_add(buffer.byte_capacity() as u64);
            if base < page.saturating_add(FAULT_PAGE_BYTES) && page < end {
                self.add_fault_page_binding(FaultPageBinding {
                    kernel: name.to_owned(),
                    slot,
                    buffer: base,
                    bytes: buffer.byte_capacity(),
                });
            }
        }
    }

    /// List a differing segment once, or count it once the list is full.
    fn add_changed_kernarg(&mut self, changed: ChangedKernarg) {
        if !self.changed_seen.insert(changed.kernarg) {
            return;
        }
        if self.report.changed_kernargs.len() < LISTED {
            self.report.changed_kernargs.push(changed);
        } else {
            self.report.unlisted_changed_kernargs += 1;
        }
    }

    /// List a binding of the faulting page once, or count it once the list is full.
    fn add_fault_page_binding(&mut self, binding: FaultPageBinding) {
        let seen = (binding.kernel.clone(), binding.slot, binding.buffer);
        if !self.fault_page_seen.insert(seen) {
            return;
        }
        if self.report.bound_fault_page.len() < LISTED {
            self.report.bound_fault_page.push(binding);
        } else {
            self.report.unlisted_fault_page_bindings += 1;
        }
    }
}

impl fmt::Display for InFlightReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} dispatches not proven complete, kernels {:?}",
            self.dispatches, self.kernels
        )?;
        if self.unread_kernargs > 0 {
            write!(f, ", {} kernargs unreadable", self.unread_kernargs)?;
        }
        // Said only of segments that were compared: with none, it would claim nothing.
        if self.changed_kernargs.is_empty() && self.dispatches > self.unread_kernargs {
            write!(f, ", no readable kernarg differs from what was bound")?;
        }
        for c in &self.changed_kernargs {
            write!(
                f,
                "; kernarg {:#x} of `{}` differs at byte {}: bound {:#x}, holds {:#x}",
                c.kernarg, c.kernel, c.offset, c.wrote, c.holds
            )?;
        }
        if self.unlisted_changed_kernargs > 0 {
            write!(
                f,
                "; {} more differing kernarg segments not listed",
                self.unlisted_changed_kernargs
            )?;
        }
        for b in &self.bound_fault_page {
            write!(
                f,
                "; the fault page is in slot {} of `{}` (buffer {:#x}, {} bytes)",
                b.slot, b.kernel, b.buffer, b.bytes
            )?;
        }
        if self.unlisted_fault_page_bindings > 0 {
            write!(
                f,
                "; {} more bindings of the fault page not listed",
                self.unlisted_fault_page_bindings
            )?;
        }
        Ok(())
    }
}
