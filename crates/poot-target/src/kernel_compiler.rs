//! [`KernelCompiler`]: the compiler that turns a generated kernel into a device's machine code, as the runtime that
//! loads it reports it (POOT-1505). A plan made with compile feedback (whether a candidate tiling spills, asked of
//! this compiler) is a function of it, so it is part of what names the plan. It is a reported fact, not a fitted or
//! chosen value.

/// The CUDA driver's PTX JIT (poot loads PTX with `cuModuleLoadData`, no JIT options), the one compiler a device
/// answers compile feedback from: the CUDA release the driver reports and the compute capability it compiles for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct KernelCompiler {
    /// `cuDriverGetVersion`'s value, `1000 * major + 10 * minor` (13020 for CUDA 13.2).
    pub release: u32,
    /// The device's compute capability, `(major, minor)`.
    pub compute_capability: (u32, u32),
}

impl KernelCompiler {
    /// Whether this compiler compiles the kernels of a `backend` device: the JIT compiles PTX only. A register verdict
    /// from it is about kernels only such a device runs (POOT-1505).
    pub const fn compiles_for(self, backend: crate::Backend) -> bool {
        matches!(backend, crate::Backend::Nvptx)
    }
}
