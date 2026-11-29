//! The primitive op set and its host-side shape/dtype inference (the `abstract_eval` analog).
//!
//! Attention, RMSNorm, RoPE, and SwiGLU are not here: they are compositions of these primitives (see
//! [`crate::ops`]). Each variant carries its by-value params (the jaxpr eqn `params`); tensor operands are passed
//! separately to `infer`.

use poot_quant::PackedWeight;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};

use crate::error::{FusedOperandReason, ScanReason, ShapeError};
use crate::precision::OperandPrecision;
use crate::types::{
    DType, DTypeClass, DTypeClassExt, Operands, Scalar, TensorType, broadcast_shapes,
};

mod attention;
mod contraction;
mod fused;
mod infer;
mod kind;
mod rank;
mod scalar;
mod scan;
mod selected_attention;

pub use attention::*;
pub use contraction::*;
pub use fused::*;
pub(crate) use infer::*;
pub use kind::*;
pub use rank::*;
pub use scalar::*;
pub use scan::*;
pub use selected_attention::*;

#[cfg(test)]
mod tests;
