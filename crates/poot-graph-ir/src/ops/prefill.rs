#[cfg(any(test, feature = "test-support"))]
use super::repeat_kv;
use super::{
    Builder, BuilderError, DType, ElementwiseBinOp, ElementwiseUnOp, RedOp, Requirement, Scalar,
    Traced,
};
#[cfg(any(test, feature = "test-support"))]
use super::{rope_partial, softcap};

// --- prefill variants (process the whole prompt in one forward; causal mask + per-position RoPE) ---

/// RoPE for a full sequence `x[.., L, D]` at positions `0..L`. cos/sin are `[max_pos, D]`; rows `0..L`
/// are sliced and broadcast over the head/batch axes.
#[cfg(any(test, feature = "test-support"))]
pub fn rope_prefill(
    b: &Builder,
    x: Traced,
    cos_table: Traced,
    sin_table: Traced,
    seq_len: usize,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let d = super::last_axis("rope", &shape)?;
    let last = shape.len() - 1;
    let rot = super::last_axis("rope", &b.aval(cos_table)?.shape)?;
    let cos = b.slice(cos_table, 0, 0, seq_len)?; // [L, rot]
    let sin = b.slice(sin_table, 0, 0, seq_len)?;
    rope_partial(b, x, cos, sin, d, rot, last)
}

/// Prefill attention over a full sequence: `q[1,Hq,L,D]`, `k`/`v[1,Hkv,L,D]`, additive causal `mask`
/// (`[1,1,L,L]`, 0 on/below the diagonal, large-negative above) added before softmax. Returns
/// `[1,Hq,L,D]`.
#[cfg(any(test, feature = "test-support"))]
pub fn attention_prefill(
    b: &Builder,
    q: Traced,
    k: Traced,
    v: Traced,
    n_rep: usize,
    scale: f32,
    mask: Traced,
) -> Result<Traced, BuilderError> {
    attention_prefill_softcap(b, q, k, v, n_rep, scale, mask, None)
}

/// [`attention_prefill`] with optional Gemma2/Grok attention-logit softcapping. `Some(c)` applies
/// `c * tanh(scores / c)` ([`softcap`]) to the scaled `Q K^T` scores BEFORE the causal mask and softmax;
/// `None` is byte-identical to [`attention_prefill`] (no extra eqns). One definition.
#[expect(
    clippy::too_many_arguments,
    reason = "the test-support prefill oracle in `MaskedAttention::new`'s argument order plus the softcap; eight arguments of distinct types"
)]
#[cfg(any(test, feature = "test-support"))]
pub fn attention_prefill_softcap(
    b: &Builder,
    q: Traced,
    k: Traced,
    v: Traced,
    n_rep: usize,
    scale: f32,
    mask: Traced,
    attn_logit_softcap: Option<f32>,
) -> Result<Traced, BuilderError> {
    let k = repeat_kv(b, k, n_rep)?;
    let v = repeat_kv(b, v, n_rep)?;
    let kt = b.transpose(k, vec![0, 1, 3, 2])?; // [1,Hq,D,L]
    let scores = b.matmul(q, kt)?; // [1,Hq,L,L]
    let scores = b.binary_scalar(ElementwiseBinOp::Mul, scores, Scalar::F32(scale))?;
    let scores = match attn_logit_softcap {
        Some(c) => softcap(b, scores, c)?,
        None => scores,
    };
    let scores = b.binary(ElementwiseBinOp::Add, scores, mask)?; // causal mask, broadcast over Hq
    let last = b.aval(scores)?.rank() - 1;
    let m = b.reduce(RedOp::Max, scores, last, true)?;
    let shifted = b.binary(ElementwiseBinOp::Sub, scores, m)?;
    let e = b.unary(ElementwiseUnOp::Exp, shifted)?;
    let denom = b.reduce(RedOp::Sum, e, last, true)?;
    let p = b.binary(ElementwiseBinOp::Div, e, denom)?;
    b.matmul(p, v) // [1,Hq,L,D]
}

/// Two-pass softmax over the LAST axis of `x` (card 099a reference): `exp(x - max) / sum(exp(x - max))`.
pub fn softmax(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let last = b.aval(x)?.rank() - 1;
    let m = b.reduce(RedOp::Max, x, last, true)?; // [.., 1]
    let e = b.unary(ElementwiseUnOp::Exp, b.binary(ElementwiseBinOp::Sub, x, m)?)?; // [.., W]
    let denom = b.reduce(RedOp::Sum, e, last, true)?; // [.., 1]
    b.binary(ElementwiseBinOp::Div, e, denom)
}

/// The additive value that hides a key from a query. Every attention mask in the workspace adds this
/// to a score (a causal or sliding-window mask, an ALiBi bias, a padding mask, the selection a sparse
/// attention drops): softmax flushes it to an exact-zero weight because `exp(MASK_HIDDEN - row_max)`
/// underflows to `0.0f32` for any row maximum a real score produces, and it is finite, so summing two
/// masks or adding it to a score cannot overflow or turn into a NaN.
pub const MASK_HIDDEN: f32 = -1.0e9;

/// In-graph additive causal/sliding-window attention mask from absolute positions (Card 550): `pos` is `[rows, tokens]` I32 absolute positions (`Slot::Pos`); `cap` is the key axis length
/// (the prompt length `L` for a one-shot prefill that starts at position 0, or a persistent cache's
/// capacity for decode/chunked continuation). Returns `[rows, 1, tokens, cap]` f32, broadcast over
/// heads: `0.0` where key `j` is visible to query `(r, i)` (`j <= pos[r,i]`, and `pos[r,i] - j < window`
/// when `window` is given), [`MASK_HIDDEN`] elsewhere. Softmax flushes the value to an exact-zero weight
/// (`exp(mask - row_max)` underflows to `0.0f32` for any row max a real attention score produces; see
/// `causal_mask_from_pos_prefill_shape_matches_visibility_pattern_and_flushes_either_magnitude` in
/// `poot-eval`'s test suite for the numeric proof), so the value is not load-bearing beyond "large
/// enough to underflow `exp` after the row max is subtracted".
///
/// Column `j`'s absolute key position is `j` itself (`iota(cap)`): every caller of this helper either
/// starts a one-shot prefill at position 0 (so `cap = L` and column `j` IS position `j`) or reads a
/// persistent `[.., cap, ..]` KV cache written at its absolute position (so column `j` holds the token
/// written at position `j`). A `Cast(I32 -> F32)` plus a signed `Ge` compare against `iota(cap)`, not a
/// gather: `pos` is cast once to F32 ([`Builder::cast`] lowers `I32 -> F32` on every backend) and
/// compared against `iota(cap)` ([`Builder::iota`], card 558a) with [`ElementwiseBinOp::Ge`].
pub fn causal_mask_from_pos(
    b: &Builder,
    pos: Traced,
    cap: usize,
    window: Option<usize>,
) -> Result<Traced, BuilderError> {
    let (visible, ..) = mask_visibility(b, pos, cap, window)?;
    let bias = b.binary_scalar(ElementwiseBinOp::Sub, visible, Scalar::F32(1.0))?; // 0.0 visible, -1.0 masked
    b.binary_scalar(ElementwiseBinOp::Mul, bias, Scalar::F32(-MASK_HIDDEN)) // 0.0 visible, MASK_HIDDEN masked
}

/// [`causal_mask_from_pos`] plus a per-head ALiBi (Press et al.) linear-distance bias, for the
/// architectures whose attention bias replaces rotary position embedding (BLOOM, MPT; spec 254).
/// `slopes` is the model's fixed `[n_heads]` per-head slope constant (a per-model, not per-call, value:
/// a pure function of `n_heads` that the driver still binds as a named constant, same as `rope.cos`).
/// Returns `[rows, n_heads, tokens, cap]`: masked pairs keep the plain causal bias unmodified (the
/// ALiBi term is multiplied by `visible` before it is added, so it is exactly `0.0` wherever the causal
/// term is [`MASK_HIDDEN`]); visible pairs add `-slope[h] * (pos[r,i] - j)`.
pub fn alibi_mask_from_pos(
    b: &Builder,
    pos: Traced,
    cap: usize,
    window: Option<usize>,
    slopes: Traced,
    n_heads: usize,
) -> Result<Traced, BuilderError> {
    let (visible, pos_col, keys_row) = mask_visibility(b, pos, cap, window)?;
    let base = b.binary_scalar(
        ElementwiseBinOp::Mul,
        b.binary_scalar(ElementwiseBinOp::Sub, visible, Scalar::F32(1.0))?,
        Scalar::F32(-MASK_HIDDEN),
    )?; // [rows,1,tokens,cap]: 0.0 visible, MASK_HIDDEN masked
    let distance = b.binary(ElementwiseBinOp::Sub, pos_col, keys_row)?; // [rows,1,tokens,cap] = pos[r,i] - j
    let neg_slopes = b.reshape(
        b.unary(ElementwiseUnOp::Neg, slopes)?,
        vec![1, n_heads, 1, 1],
    )?;
    let term = b.binary(ElementwiseBinOp::Mul, neg_slopes, distance)?; // [rows,n_heads,tokens,cap]
    let term = b.binary(ElementwiseBinOp::Mul, term, visible)?; // zeroed wherever masked
    b.binary(ElementwiseBinOp::Add, base, term) // base broadcasts over the n_heads axis
}

/// Shared visibility core of [`causal_mask_from_pos`]/[`alibi_mask_from_pos`]: `1.0`/`0.0` visibility
/// plus the two broadcast-ready operands the ALiBi variant also needs (the query's absolute position,
/// reshaped to broadcast over `cap`, and the key axis's absolute positions). All `[rows, 1, tokens, cap]`
/// or broadcastable to it.
fn mask_visibility(
    b: &Builder,
    pos: Traced,
    cap: usize,
    window: Option<usize>,
) -> Result<(Traced, Traced, Traced), BuilderError> {
    let pos_shape = b.aval(pos)?.shape;
    if pos_shape.len() != 2 {
        return Err(BuilderError::Requirement {
            operation: "causal_mask_from_pos",
            requirement: Requirement::MinRank {
                at_least: 2,
                found: pos_shape,
            },
        });
    }
    let (rows, tokens) = (pos_shape[0], pos_shape[1]);
    let pos_f = b.cast(pos, DType::F32)?; // [rows, tokens]
    let pos_col = b.reshape(pos_f, vec![rows, 1, tokens, 1])?; // query abs pos, broadcasts over cap
    let keys = b.iota(cap)?; // [cap] f32: 0..cap-1
    let keys_row = b.reshape(keys, vec![1, 1, 1, cap])?; // key abs pos, broadcasts over rows/tokens
    let visible = b.binary(ElementwiseBinOp::Ge, pos_col, keys_row)?; // [rows,1,tokens,cap]: j <= pos
    let visible = match window {
        None => visible,
        Some(w) => {
            // also require pos - j < w, i.e. j > pos - w, i.e. j >= pos - (w - 1).
            let lower_bound =
                b.binary_scalar(ElementwiseBinOp::Sub, pos_col, Scalar::F32((w - 1) as f32))?;
            let in_window = b.binary(ElementwiseBinOp::Ge, keys_row, lower_bound)?;
            b.binary(ElementwiseBinOp::Mul, visible, in_window)?
        }
    };
    Ok((visible, pos_col, keys_row))
}
