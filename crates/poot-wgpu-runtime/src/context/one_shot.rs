//! Test support (ADR-0113): one dispatch outside an executor, for the kernel-level tests of this crate,
//! `poot-kernelgen` and `pootc`. Both entry points are a one-dispatch recording on the executor's own path
//! ([`WgpuContext::build_cached_dispatch`] then [`WgpuContext::submit_cached`]), so a kernel test runs the pipeline,
//! bind-group, length-buffer and error-word code a served step runs.

use crate::{CachedDispatchRequest, WgpuBuffer, WgpuContext, WgpuError, WgpuKernelArg};
use poot_codegen::CompiledKernel;
use poot_runtime_common::BufferRole;
use poot_target::{BufferStorage, ElementKind, LogicalDType};

/// A host kernel buffer of [`WgpuContext::dispatch`] (test support): raw bytes + native element kind (for the length buffer and the schema check, card
/// 608) + whether the kernel writes it (writable buffers are read back into its bytes after dispatch).
///
/// `bytes` and the element count are private, with no setter for either (card 608, SC-004): the only way
/// to build one is through a constructor below, whose element kind and count both come from the same
/// slice, and the only later mutation ([`Self::overwrite_after_readback`]) copies into the existing byte
/// length without resizing, so a `KernelBuffer`'s recorded element count can never desync from its
/// storage.
pub struct KernelBuffer {
    bytes: Vec<u8>,
    element: ElementKind,
    writable: bool,
}

impl KernelBuffer {
    fn new(bytes: Vec<u8>, element: ElementKind, writable: bool) -> Self {
        KernelBuffer {
            bytes,
            element,
            writable,
        }
    }

    /// A read-only buffer holding a copy of `data`, for a kernel param the body declares as `Slice<f32>`.
    pub fn read_only_f32(data: &[f32]) -> Self {
        Self::new(bytemuck::cast_slice(data).to_vec(), ElementKind::F32, false)
    }
    /// A read-only buffer of exact i32 bytes, for a kernel param the body declares as `Slice<i32>` (e.g.
    /// a `PackedDequant`/`PackedContraction` carrier or an index buffer). The wgpu storage buffer is just
    /// bytes; the SPIR-V declares the i32 interpretation.
    pub fn read_only_i32(data: &[i32]) -> Self {
        Self::new(bytemuck::cast_slice(data).to_vec(), ElementKind::I32, false)
    }
    /// A read-only buffer of u32 bytes, for a kernel param the body declares as `Slice<u32>`, e.g. a
    /// shape-generic kernel's runtime dimensions (`dims: &[u32]`). Same native representation as the i32
    /// form (card 608: both are [`ElementKind::I32`], the one 4-byte native word).
    pub fn read_only_u32(data: &[u32]) -> Self {
        Self::new(bytemuck::cast_slice(data).to_vec(), ElementKind::I32, false)
    }
    /// A writable, zero-filled buffer of `len` f32 elements, read back into this buffer after the
    /// dispatch.
    pub fn write_f32(len: usize) -> Self {
        Self::new(vec![0u8; len * 4], ElementKind::F32, true)
    }
    /// A writable buffer of `len` exact i32 words, for a kernel whose declared output is `&mut [i32]`
    /// (card 551a: `SampleToken`'s `(token, non_finite_index)` pair).
    pub fn write_i32(len: usize) -> Self {
        Self::new(vec![0u8; len * 4], ElementKind::I32, true)
    }
    /// Read this buffer's bytes as f32 elements (the [`Self::write_f32`] counterpart).
    pub fn as_f32(&self) -> &[f32] {
        bytemuck::cast_slice(&self.bytes)
    }
    /// Read this buffer's bytes as exact i32 words (the [`Self::write_i32`] counterpart).
    pub fn as_i32(&self) -> &[i32] {
        bytemuck::cast_slice(&self.bytes)
    }
    /// Raw bytes, for a native element kind (F16) with no matching Rust scalar type in this crate.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The native element kind a dispatch's schema check compares against (card 608).
    pub(crate) fn element(&self) -> ElementKind {
        self.element
    }

    pub(crate) fn elem_count(&self) -> usize {
        self.bytes.len() / self.element.byte_width()
    }

    pub(crate) fn writable(&self) -> bool {
        self.writable
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Overwrite this buffer's bytes with a device readback of the same length (never resizes, so the
    /// recorded element count stays in sync with the storage, card 608 SC-004). Panics if `data`'s length
    /// differs: a mismatched readback is a caller bug in the dispatch it is called from, not a value this
    /// type should silently accept.
    pub(crate) fn overwrite_after_readback(&mut self, data: &[u8]) {
        assert_eq!(
            data.len(),
            self.bytes.len(),
            "KernelBuffer readback length must match its own byte length"
        );
        self.bytes.copy_from_slice(data);
    }
}

/// `buffer::check_device_args` for the host-buffer [`WgpuContext::dispatch`], whose `buffers` are already in
/// binding order (inputs then the single output).
fn check_kernel_buffer_args(
    kernel: &CompiledKernel,
    buffers: &[KernelBuffer],
) -> Result<(), WgpuError> {
    let elements: Vec<ElementKind> = buffers.iter().map(KernelBuffer::element).collect();
    poot_codegen::check_element_schema(kernel.args(), &elements)?;
    Ok(())
}

impl WgpuContext {
    /// Record `kernel` over the whole of `ins` and `out` and submit it once, without a host sync: a kernel
    /// assert it fires is raised at the next call that already syncs with the device. `key` names the cached
    /// pipeline.
    ///
    /// # Errors
    ///
    /// Whatever [`WgpuContext::build_cached_dispatch`] refuses, or the submission fails with.
    pub fn submit_once(
        &self,
        key: &str,
        kernel: &CompiledKernel,
        wg: [u32; 3],
        threads: [u32; 3],
        ins: &[&WgpuBuffer],
        out: &WgpuBuffer,
    ) -> Result<(), WgpuError> {
        let ins: Vec<WgpuKernelArg<'_>> = ins
            .iter()
            .map(|&buffer| WgpuKernelArg::at_base(buffer, buffer.elem_count()))
            .collect();
        // A one-shot dispatch is reported under its cache key.
        let request = CachedDispatchRequest {
            label: key,
            key,
            kernel,
            workgroup: wg,
            threads,
        };
        let recorded = self.build_cached_dispatch(
            request,
            &ins,
            WgpuKernelArg::at_base(out, out.elem_count()),
        )?;
        self.submit_cached(&[&recorded])?;
        Ok(())
    }

    /// Run `kernel` once over host buffers, in binding order: upload every buffer, submit one recording,
    /// wait, and read each writable buffer back into its bytes. A kernel assert that fired is
    /// [`WgpuError::KernelAssertFailed`] naming `label`.
    ///
    /// # Errors
    ///
    /// A buffer list that does not match the kernel's argument schema, an allocation the device refuses, or
    /// whatever the recording, its submission or the readback fails with.
    pub fn dispatch(
        &self,
        label: &str,
        kernel: &CompiledKernel,
        wg: [u32; 3],
        threads: [u32; 3],
        buffers: &mut [KernelBuffer],
    ) -> Result<(), WgpuError> {
        check_kernel_buffer_args(kernel, buffers)?;
        let device_buffers = buffers
            .iter()
            .map(|host| {
                let storage = match host.element() {
                    ElementKind::F32 => BufferStorage::f32(),
                    element => BufferStorage::dense(element, LogicalDType::RawBytes),
                };
                let buffer =
                    self.alloc_storage(BufferRole::Activation, storage, host.elem_count())?;
                // A queue write takes whole 4-byte words; `alloc_storage` pads the same way.
                let mut bytes = host.bytes().to_vec();
                bytes.resize(bytes.len().next_multiple_of(4), 0);
                self.queue.write_buffer(&buffer.buf, 0, &bytes);
                self.record_upload_transfer(host.bytes().len());
                Ok(buffer)
            })
            .collect::<Result<Vec<_>, WgpuError>>()?;
        let (out, ins) = device_buffers
            .split_last()
            .expect("the schema check admitted the kernel's output buffer");
        let ins: Vec<&WgpuBuffer> = ins.iter().collect();
        self.submit_once(label, kernel, wg, threads, &ins, out)?;
        self.flush_faults_and_wait()?;
        for (host, device) in buffers.iter_mut().zip(&device_buffers) {
            if host.writable() {
                let mut bytes = vec![0u8; host.bytes().len()];
                self.read_bytes(device, &mut bytes)?;
                host.overwrite_after_readback(&bytes);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod in_place {
    use super::*;

    impl KernelBuffer {
        /// A writable f32 buffer pre-populated with `data` (read back into it after dispatch), for a kernel
        /// that both reads and writes the same binding in place.
        pub(crate) fn read_write_f32(data: &[f32]) -> Self {
            Self::new(bytemuck::cast_slice(data).to_vec(), ElementKind::F32, true)
        }
    }
}

#[cfg(test)]
mod kernel_buffer_tests {
    use super::*;

    /// Card 608 SC-004: every constructor's recorded element count matches its byte storage divided by
    /// its own native element width. `KernelBuffer` has no `elem_count` field to desync at all (card 608
    /// review): the count is computed from `bytes.len()` and `element` on every call, so the mutation
    /// SC-004 names ("expose a setter that writes the count alone") cannot even be expressed against this
    /// representation - there is no field for such a setter to write.
    #[test]
    fn elem_count_is_always_derived_from_bytes_len_and_element_width() {
        let cases: Vec<KernelBuffer> = vec![
            KernelBuffer::read_only_f32(&[1.0, 2.0, 3.0]),
            KernelBuffer::read_only_i32(&[1, 2]),
            KernelBuffer::read_only_u32(&[1, 2, 3, 4]),
            KernelBuffer::write_f32(5),
            KernelBuffer::write_i32(5),
            KernelBuffer::read_write_f32(&[1.0, 2.0]),
        ];
        for kb in &cases {
            assert_eq!(
                kb.elem_count() * kb.element().byte_width(),
                kb.bytes().len(),
                "elem_count * element width must equal the byte storage exactly"
            );
        }
    }

    /// The only post-construction mutation, `overwrite_after_readback`, is length-preserving: it panics
    /// rather than silently resizing (and thus desyncing) the recorded count.
    #[test]
    #[should_panic(expected = "KernelBuffer readback length must match its own byte length")]
    fn overwrite_after_readback_refuses_a_length_change() {
        let mut kb = KernelBuffer::write_f32(4);
        kb.overwrite_after_readback(&[0u8; 8]); // 2 elements' worth of bytes, not 4
    }

    #[test]
    fn overwrite_after_readback_keeps_elem_count_in_sync() {
        let mut kb = KernelBuffer::write_f32(3);
        kb.overwrite_after_readback(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0]));
        assert_eq!(kb.elem_count(), 3);
        assert_eq!(kb.as_f32(), &[1.0, 2.0, 3.0]);
    }
}

/// Validate a copy against this buffer's full storage contract (card 527, R484-001/R471-009): a release
/// check on element kind, logical dtype and layout together, not element kind alone (which a packed or
/// widened value can share with a buffer of a different logical meaning; see
/// [`poot_target::BufferStorage`]). A caller that legitimately changes what a reused buffer holds (e.g.
/// a slot cache hit whose lane flips between two uploads of one buffer) retags it first via
/// [`WgpuBuffer::with_storage`], so the check here only ever catches a genuine mismatch.
pub(super) fn checked_storage(
    op: &'static str,
    buf: &WgpuBuffer,
    expected: BufferStorage,
) -> Result<(), WgpuError> {
    let actual = buf.storage();
    if actual != expected {
        return Err(WgpuError::RepresentationMismatch {
            op,
            expected,
            actual,
        });
    }
    Ok(())
}

impl WgpuContext {
    /// Overwrite an existing device buffer's contents in place: no new `wgpu::Buffer`, just a queued
    /// `write_buffer` (ordered before any command buffer submitted afterward on this queue). `buf` must
    /// have been created with `COPY_DST` (see `upload_u32_writable`); writing into a plain
    /// [`WgpuContext::upload_f32`] buffer panics in wgpu validation. `data.len()` must equal `buf.elem_count`
    /// (the caller size-guards this; see `bind_resident`'s per-slot-kind numel check).
    ///
    /// A release check on `buf`'s storage (card 527, R471-009): a caller that legitimately changes what
    /// a reused buffer holds (a slot cache hit whose lane flips) retags it first with
    /// [`WgpuBuffer::with_storage`], so this only ever refuses a genuine mismatch.
    pub fn write_f32(&self, buf: &WgpuBuffer, data: &[f32]) -> Result<(), WgpuError> {
        checked_storage("write_f32", buf, BufferStorage::f32())?;
        debug_assert_eq!(
            buf.elem_count,
            data.len(),
            "write_f32: buffer/data length mismatch"
        );
        self.queue
            .write_buffer(&buf.buf, 0, bytemuck::cast_slice(data));
        self.record_upload_transfer(std::mem::size_of_val(data));
        Ok(())
    }
}
