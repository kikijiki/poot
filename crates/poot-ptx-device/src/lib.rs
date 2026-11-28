//! NVIDIA/PTX execution (Card 549): [`device::PtxDevice`] implements the
//! shared [`poot_executor::Device`] contract over CUDA graph record/replay
//! ([`poot_ptx_runtime::PtxContext::begin_capture`]/`end_capture`), exactly as `poot_wgpu_device`'s
//! `WgpuDevice` does for wgpu. The one generic [`poot_executor::Engine`] owns planning, binding, state
//! sharing and the two-phase state commit; this crate contributes only the backend mechanism (kernel
//! loading/dispatch, a native recorded buffer copy, device-timed replay) plus what a device adds to join a
//! multi-device program ([`multi_device`]: `Collectives` over capture-scoped sync events, peer copies
//! and a recorded add, driven by [`poot_executor::Coordinator`]).

pub mod device;
pub mod multi_device;
pub mod register_oracle;

pub use device::{PtxDevice, PtxKernel, PtxRecording};
pub use register_oracle::PtxKernelRegisters;

/// An error enum never carries another poot error enum by value (spec 384). Every cause below is boxed, so
/// this type's size does not depend on the cause-chain depth. `thiserror` cannot box a `#[from]` field, so each boxed cause has a hand-written `From`
/// below and existing `?` keeps working.
#[derive(Debug, thiserror::Error)]
pub enum PtxGpuError {
    /// The PTX runtime (CUDA driver, buffer or capture layer) failed.
    #[error("ptx runtime: {0}")]
    Ptx(#[source] Box<poot_ptx_runtime::PtxError>),
    /// Generating or compiling a kernel for the `Nvptx` target failed.
    #[error("codegen: {0}")]
    Codegen(#[source] Box<poot_codegen::CompileError>),
}

impl From<poot_ptx_runtime::PtxError> for PtxGpuError {
    fn from(error: poot_ptx_runtime::PtxError) -> Self {
        PtxGpuError::Ptx(Box::new(error))
    }
}

impl From<poot_codegen::CompileError> for PtxGpuError {
    fn from(error: poot_codegen::CompileError) -> Self {
        PtxGpuError::Codegen(Box::new(error))
    }
}
