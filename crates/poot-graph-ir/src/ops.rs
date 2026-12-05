//! High-level op decompositions over the primitives: the generic algebra a model is authored against,
//! and the bodies the composites decompose into. Each has one definition shared by the tracer, the
//! oracle and every lowering (the `jax.nn` -> `lax` analog). A block a model family composes from them
//! lives above this crate, in `poot-blocks` or in `poot-models`' components.

use crate::builder::{Builder, Traced};

use crate::error::{BuilderError, Requirement};

use crate::op::{ElementwiseBinOp, ElementwiseUnOp, RedOp};

use crate::types::{DType, Scalar};

/// The last axis of `shape`, or the typed refusal that `operation` needs an axis to read.
pub fn last_axis(operation: &'static str, shape: &[usize]) -> Result<usize, BuilderError> {
    shape.last().copied().ok_or(BuilderError::Requirement {
        operation,
        requirement: Requirement::Scalar,
    })
}

mod activation;
mod attention;
mod block_top_k;
mod linear;
mod norm;
mod prefill;
mod rank;
mod rope;
#[cfg(any(test, feature = "test-support"))]
mod scan;
mod selected_attention;

#[cfg(any(test, feature = "test-support"))]
pub use activation::decay_mask_from_cumlog;
#[cfg(any(test, feature = "test-support"))]
pub use activation::decay_mask_from_gates;
pub use activation::{geglu, gelu, gelu_erf, relu, sigmoid, silu, softcap, softplus, swiglu, tanh};
pub(crate) use attention::attention_over_keys;
pub use attention::{
    AttentionKeys, LiveAttention, MaskedAttention, attention, attention_live, attention_masked,
    attention_softcap, masked_attention, paged_view, repeat_kv, repeat_kv_tiled,
};
pub use block_top_k::block_top_k_packed;
pub use linear::linear;
pub use norm::{layernorm, layernorm_no_bias, rmsnorm, rmsnorm_no_weight};
pub use prefill::{MASK_HIDDEN, alibi_mask_from_pos, causal_mask_from_pos, softmax};
#[cfg(any(test, feature = "test-support"))]
pub use prefill::{attention_prefill, attention_prefill_softcap, rope_prefill};
pub use rank::{
    canonical_router_scores, stable_descending_rank, stable_descending_rank_masked, top_k_keep_mask,
};
pub use rope::{
    SectionRows, SectionedRope, rope, rope_partial, rope_sectioned, rope_sectioned_interleaved,
    rope_sectioned_partial,
};
#[cfg(any(test, feature = "test-support"))]
pub use rope::{rope_batched, rope_sectioned_batched};
#[cfg(any(test, feature = "test-support"))]
pub use scan::{
    DeltaRuleInputs, SsdInputs, cumulative_log_decay_scan, delta_rule_chunked,
    linear_attention_prefill, lower_triangle, scan_delta_rule_packed, scan_kda_packed,
    scan_ssd_packed, ssd_chunk, unit_lower_triangular_inverse,
};
pub use selected_attention::{BlockSelectedAttention, selected_attention, selected_block_mask};

#[cfg(test)]
mod tests;
