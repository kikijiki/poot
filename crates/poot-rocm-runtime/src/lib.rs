//! Device-resident dispatch of poot-emitted AMDGPU kernels via the raw HSA Foundation runtime
//! (`libhsa-runtime64.so.1`) on the Strix Halo iGPU (Radeon 8060S, gfx1151). The AMD analogue of
//! `poot-ptx-runtime`. The library is loaded with `dlopen` and each entry point resolved with `dlsym`,
//! so the crate builds without ROCm installed (spec 063 FR-001, FR-004).
//!
//! - [`RocmContext::new`]: `hsa_init`, iterate agents, pick the first GPU, walk pools, create one ordinary
//!   queue.
//! - [`RocmContext::allocate_f32`] / [`RocmContext::upload_f32`] / [`RocmContext::download_f32`]: f32
//!   device buffers. On Strix Halo the GPU agent's extended-scope fine-grained pool is host-visible,
//!   so fine-pool upload/download are a `ptr::copy_nonoverlapping` into/out of a GPU-visible allocation.
//! - [`RocmContext::synchronize`]: drain pending upload copies, await pending AQL completion signals,
//!   and wait for the queue's read index to reach its write index.
//! - HSACO loading and dispatch: an AQL packet is written, the doorbell rung, and a per-launch
//!   completion signal awaited. See the crate-private `ffi::Funcs` for the function pointers.
//!
//! Safety: no safe public item can cause undefined behavior, and every `unsafe` block states the invariant it
//! relies on in a `SAFETY:` comment (denied below).
//!
//! [`RocmContext::load_hsaco`] takes a [`CompiledKernel`] (card 608), not raw HSACO bytes: its only
//! constructor is `unsafe`, called only by `poot-codegen`, so safe code here cannot mint one.
//!
//! ```compile_fail,E0133
//! fn from_any_bytes(bytes: &[u8]) -> poot_codegen::CompiledKernel {
//!     poot_codegen::CompiledKernel::new(
//!         poot_target::TargetId::Gpu(poot_target::Backend::AmdGcn(poot_target::AmdArch::gfx1151())),
//!         "add",
//!         poot_codegen::KernelCode::Hsaco(bytes.to_vec().into_boxed_slice()),
//!         Vec::new(),
//!         false,
//!     )
//! }
//! ```
//!
//! ```compile_fail,E0451
//! fn forge(code: poot_codegen::KernelCode) -> poot_codegen::CompiledKernel {
//!     poot_codegen::CompiledKernel {
//!         target: poot_target::TargetId::Gpu(poot_target::Backend::AmdGcn(poot_target::AmdArch::gfx1151())),
//!         entry_point: "add".into(),
//!         code,
//!         args: Vec::new().into(),
//!         has_trap: false,
//!         index_width: poot_kernel_ir::IndexWidth::Native,
//!         dynamic_shared_bytes: 0,
//!     }
//! }
//! ```

#![expect(unsafe_code, reason = "raw HSA FFI and device memory")]

mod bindings;

mod ffi;

mod publication;

mod aql;
mod block;
mod buffer;
mod context;
mod discovery;
mod error;
mod external;
mod host_memory;
mod hsaco;
mod in_flight;
mod owner;
mod queue;
mod transfer;
mod upload;

pub use aql::{DispatchAxis, DispatchGeometryViolation};
pub use block::{PacketBlock, PreparedDispatch};
pub use buffer::RocmBuffer;
pub use context::{DispatchSpan, RocmContext, RocmContextOptions, UploadStrategy};
pub use error::{DeviceFault, HsaStatus, MissingAgentResource, QueueViolation, RocmError};
pub use hsaco::{BoundKernarg, HsacoModule, KernargSlot, KernelHandle};
pub use in_flight::{ChangedKernarg, FaultPageBinding, InFlightReport};

#[cfg(test)]
mod fake_hsa;

#[cfg(test)]
mod tests;
