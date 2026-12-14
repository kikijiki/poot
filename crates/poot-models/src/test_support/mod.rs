//! Fixtures built through the shipped tracers, for the tests, benches and examples of every crate above the
//! tracers (ADR-0113: a fixture lives in the crate that owns what it exercises; `poot-executor-parity` sits
//! below this crate and holds only the model-free parity machinery, while pure-public model rows such as
//! `qwen4_35b_a3b` live in dev-only `poot-model-rows`). The remaining modules here use `crate::` internal
//! model/config types or are consumed by `poot-models`' own unit/integration tests. The whole tree is behind
//! the one gate on `mod test_support`; a production source file of this crate holds no fixture.

pub mod dense;
pub mod families;
pub mod family_fixtures;
pub mod flash_next;
pub mod real_dims;
pub mod vlm;
pub mod weight_map;
