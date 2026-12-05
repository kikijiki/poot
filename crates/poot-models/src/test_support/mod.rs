//! Fixtures built through the shipped tracers, for the tests, benches and examples of every crate above the
//! tracers (ADR-0113: a fixture lives in the crate that owns what it exercises; `poot-executor-parity` sits
//! below this crate and holds only the model-free parity machinery). The whole tree is behind the one gate on
//! `mod test_support`; a production source file of this crate holds no fixture.

pub mod dense;
pub mod families;
pub mod family_fixtures;
pub mod flash_next;
pub mod qwen4_35b_a3b;
pub mod real_dims;
pub mod vlm;
pub mod weight_map;
