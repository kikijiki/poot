//! poot-eval: a CPU eager reference executor for the graph IR.
//!
//! Evaluates a traced [`Graph`] on the host at f32: the reference of the oracle stack
//! (graph-architecture.md section 5, stage 1: decomposition correctness). It is not a fast path. It
//! lets primitive decompositions be checked against independent direct computations and GPU executors
//! be checked for bit-identity against it.
//!
//! One evaluator walk ([`eval`]): bind, evaluate every equation in order, gate, publish.
//! Floating-point values are carried in their declared [`DType`] (`F32`, `BF16`, `F16`, `E4M3FN`), and
//! integer indices (token, position, gather/scatter offsets) are exact `I32` words. [`Value`] is the typed
//! carrier for host tensors and packed weight components.

#![expect(
    unsafe_code,
    reason = "operand storage is filled element by element and then assumed initialised"
)]

pub mod fp8;
pub mod observer;
mod weight_store;

pub use weight_store::{MaterializeError, materialize_dense};

pub use ops::precision::round_to_fragment;

use std::borrow::Cow;

use poot_graph_ir::PackedSourceName;
use poot_quant::{PackedComponentRef, PackedStackComponentRef};

pub(crate) use geometry::{broadcast_flat, gather_source_flat, strides, unravel};

mod error;
mod geometry;
mod operand;
mod ops;
mod resolve;
#[cfg(any(test, feature = "test-support"))]
mod routing;
mod value;
mod walk;

pub use error::{CastFault, CastOperand, EvalError, GroupingFault, SlotRangeFault};
pub use ops::index_rule::{IndexFault, IndexFaultKind, IndexValue};
#[cfg(any(test, feature = "test-support"))]
pub use ops::movement::apply_movement;
pub use ops::sampling::{top_p_threshold, top_p_token_mass};
#[cfg(any(test, feature = "test-support"))]
pub use routing::{top_k_gate, top_k_ids, top_k_mask};
pub use value::{PackedEvalError, Value};
pub use walk::{EvalOptions, Evaluation, eval};

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
#[cfg(test)]
mod tests;
