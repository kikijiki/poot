//! Packed-payload and safetensors fixtures with no production caller, for the loader, planner, executor and
//! device tests above this crate (card 671: dead under the strict dead-pub rule, a test reference is never a
//! use). Retained here because every submodule accesses `crate::` private/internal layout helpers and is
//! consumed by lower-rank crates (`poot-graph-ir`, `poot-kernel-ir`, `poot-eval`) below `poot-executor-parity`.

pub mod encode;
pub mod formats;
pub mod packed;
pub mod plan;
pub mod safetensors;
pub mod synthetic;
