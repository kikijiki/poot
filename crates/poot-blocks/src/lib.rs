//! poot-blocks: the model-family and sampler blocks more than the models need, each a composition over
//! the graph IR's primitives.
//!
//! # Admission rule
//!
//! A block lives here only when a crate ranked **below** `poot-models` has to consume it: the CPU oracle, the
//! planner, the executor, the device crates or the dev-only executor parity fixtures. A block with no such
//! consumer belongs in `poot-models`' components. Either way it has one definition, consumers import it from
//! the crate that holds it, and neither crate re-exports the other's.
//!
//! - The generic algebra, and every body a composite decomposes into, stays in `poot-graph-ir`'s `ops`.
//! - Nothing here names a model family as a checkpoint or architecture: no config type, weight-name table or
//!   tracer. Those are `poot-models`'.
//! - The crate depends on `poot-graph-ir` and what lies below it, and holds no backend vocabulary.

pub mod alibi;
pub mod conv;
#[cfg(any(test, feature = "test-support"))]
pub mod moe;
#[cfg(any(test, feature = "test-support"))]
pub mod recurrence;
pub mod sampling;
