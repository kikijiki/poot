//! The packet block: a graph's dispatches, checked and encoded into AQL packets once, which every replay
//! copies into the queue ([`crate::RocmContext::enqueue_block`]).

use crate::aql::{DispatchGeometry, kernel_dispatch_packet};
use crate::bindings;
use crate::hsaco::{BoundKernarg, KernelHandle};
use crate::{RocmContext, RocmError};
use poot_target::ElementKind;
use std::rc::Rc;
use std::sync::atomic::Ordering;

/// One kernel dispatch checked against its kernel and encoded as the AQL packet the queue takes: what a
/// [`PacketBlock`] is built from. Only [`RocmContext::prepare_dispatch`] (and the one-dispatch path over the
/// same check) builds one, so no dispatch reaches the queue unchecked.
#[derive(Clone)]
pub struct PreparedDispatch {
    /// The packet, header `INVALID` and no completion signal.
    packet: bindings::hsa_kernel_dispatch_packet_t,
    /// What the packet addresses: the kernel's code object, and the kernarg segment with its buffers.
    kernel: KernelHandle,
    kernarg: BoundKernarg,
}

/// A graph's packets in submission order, with everything they address. Cloning shares the block, so an
/// enqueued batch keeps all of it alive without copying any of it. It stays on its context's thread, like
/// the queue it is copied into.
#[derive(Clone)]
pub struct PacketBlock {
    inner: Rc<Block>,
}

struct Block {
    /// Contiguous, so a replay's copy into the ring reads nothing else.
    packets: Box<[bindings::hsa_kernel_dispatch_packet_t]>,
    /// `held[i]` is what `packets[i]` addresses.
    held: Box<[(KernelHandle, BoundKernarg)]>,
}

impl PacketBlock {
    /// The block of `dispatches`, in submission order.
    pub fn new(dispatches: impl IntoIterator<Item = PreparedDispatch>) -> Self {
        let (packets, held): (Vec<_>, Vec<_>) = dispatches
            .into_iter()
            .map(|dispatch| (dispatch.packet, (dispatch.kernel, dispatch.kernarg)))
            .unzip();
        Self {
            inner: Rc::new(Block {
                packets: packets.into_boxed_slice(),
                held: held.into_boxed_slice(),
            }),
        }
    }

    /// Dispatches in the block.
    pub fn len(&self) -> usize {
        self.inner.packets.len()
    }

    /// Whether the block holds no dispatch.
    pub fn is_empty(&self) -> bool {
        self.inner.packets.is_empty()
    }

    pub(crate) fn packets(&self) -> &[bindings::hsa_kernel_dispatch_packet_t] {
        &self.inner.packets
    }

    /// Each dispatch's kernel and bound kernarg, in submission order.
    pub(crate) fn held(&self) -> &[(KernelHandle, BoundKernarg)] {
        &self.inner.held
    }
}

impl RocmContext {
    /// Check one dispatch and encode its AQL packet, for a [`PacketBlock`]: `kernarg` was bound to `kernel`
    /// ([`Self::bind_kernarg`]), `elements` are the native element kinds of its packed buffers in kernarg
    /// slot order (card 608, SC-002: a ROCm kernarg is one opaque byte blob, so the caller that flattened it
    /// is the one that still knows what each slot is), and `grid` work-items run in workgroups of `block`.
    /// Nothing is submitted. This is the one place a dispatch is checked: a replay of the block checks
    /// nothing per dispatch.
    ///
    /// # Errors
    ///
    /// [`RocmError::KernelArgs`] when `elements` does not meet the kernel's schema, and
    /// [`RocmError::InvalidDispatchGeometry`] for a geometry no packet can carry.
    pub fn prepare_dispatch(
        &self,
        kernel: &KernelHandle,
        kernarg: &BoundKernarg,
        elements: &[ElementKind],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<PreparedDispatch, RocmError> {
        self.prepare("prepare_dispatch", kernel, kernarg, elements, grid, block)
    }

    /// [`Self::prepare_dispatch`] for the entry point `op`, which a refusal names.
    pub(crate) fn prepare(
        &self,
        op: &'static str,
        kernel: &KernelHandle,
        kernarg: &BoundKernarg,
        elements: &[ElementKind],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<PreparedDispatch, RocmError> {
        let geometry = self.check_dispatch(op, kernel, elements, grid, block)?;
        Ok(PreparedDispatch {
            packet: kernel_dispatch_packet(kernel, kernarg.kernarg().alloc.as_ptr(), geometry),
            kernel: kernel.clone(),
            kernarg: kernarg.clone(),
        })
    }

    /// The per-dispatch checks, counted ([`Self::dispatch_checks`]).
    fn check_dispatch(
        &self,
        op: &'static str,
        kernel: &KernelHandle,
        elements: &[ElementKind],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
    ) -> Result<DispatchGeometry, RocmError> {
        self.dispatch_checks.fetch_add(1, Ordering::Relaxed);
        poot_codegen::check_element_schema(kernel.args(), elements)?;
        DispatchGeometry::new(grid, block).map_err(|violation| RocmError::InvalidDispatchGeometry {
            op,
            kernel: kernel.symbol().to_owned(),
            grid,
            block,
            violation,
        })
    }

    /// How many dispatches this context has checked: one for each [`Self::prepare_dispatch`] and
    /// [`Self::dispatch`]. A replay of a [`PacketBlock`] adds none.
    pub fn dispatch_checks(&self) -> u64 {
        self.dispatch_checks.load(Ordering::Relaxed)
    }
}
