//! poot-kernel-ir: the MIR-mirroring leaf-kernel IR. A `Body` is the slice of Rust MIR that poot lowers
//! for one `#[kernel]` function: locals, basic blocks of statements + a terminator, a workgroup shape,
//! and any workgroup-local (LDS) arrays. Anything outside the supported subset is rejected at import and
//! never represented here.
//!
//! This is the target-independent layer: no rustc or device dependency,
//! unit-tests on stable Rust. `poot-codegen` consumes it for SPIR-V, PTX, AMDGPU, and AIE core targets,
//! with named target-specific rejections where an operation is unsupported. The GPU grid is not in the IR
//! (it is a host-side launch argument); only the workgroup shape is.
//!
//! See `poot-codegen` for the data-model rationale and the per-backend lowering constraints.

pub mod fixtures;
#[cfg(any(test, feature = "test-support"))]
pub mod interp;
pub mod naming;
pub mod serialize;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

/// Derives `Serialize`/`Deserialize` only when the `serde` feature is on.
macro_rules! ir_node {
    ($(#[$m:meta])* $vis:vis enum $name:ident { $($body:tt)* }) => {
        $(#[$m])*
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        $vis enum $name { $($body)* }
    };
    ($(#[$m:meta])* $vis:vis struct $name:ident { $($body:tt)* }) => {
        $(#[$m])*
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        $vis struct $name { $($body)* }
    };
}

mod body;
mod ops;
mod rvalue;
mod statement;
mod types;
mod verify;
mod wmma;

pub use body::*;
pub use ops::*;
pub use poot_target::LaneMap;
pub use rvalue::*;
pub use statement::*;
pub use types::*;
pub use verify::{Site, VerifyError, VerifyErrorKind};
pub use wmma::*;

#[cfg(test)]
mod tests;
