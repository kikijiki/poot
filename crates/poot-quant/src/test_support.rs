//! Packed-payload and safetensors fixtures with no production caller, for the loader, planner, executor and
//! device tests above this crate (card 671: dead under the strict dead-pub rule, a test reference is never a
//! use).

pub mod encode;
pub mod formats;
pub mod packed;
pub mod plan;
pub mod safetensors;
pub mod synthetic;
