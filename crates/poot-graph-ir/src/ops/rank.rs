//! Stable descending ranking over the last axis, composed from primitives: the order
//! [`crate::OpKind::StableRank`] is defined by, and the mask of its first `k` positions.

use super::{Builder, BuilderError, ElementwiseBinOp, RedOp, Requirement, Scalar, Traced};

/// Canonicalize router scores before ranking or weighting. Every finite `f32` is unchanged, NaN and
/// negative infinity become `f32::MIN`, and positive infinity becomes `f32::MAX`. `ElementwiseBinOp::Max` has
/// max-number semantics in the eager evaluator and LLVM lowering, so this stays backend-neutral and makes
/// every score participating in the route finite.
pub fn canonical_router_scores(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let lower = b.binary_scalar(ElementwiseBinOp::Max, x, Scalar::F32(f32::MIN))?;
    let neg = b.binary_scalar(ElementwiseBinOp::Mul, lower, Scalar::F32(-1.0))?;
    let neg_capped = b.binary_scalar(ElementwiseBinOp::Max, neg, Scalar::F32(f32::MIN))?;
    b.binary_scalar(ElementwiseBinOp::Mul, neg_capped, Scalar::F32(-1.0))
}

/// Stable descending rank along the trailing axis, expressed only with primitive graph operations.
/// `rank[..,i]` counts scores strictly greater than score `i`, plus equal scores at lower expert indices.
/// The result is therefore a permutation of `0..E` for every row, including tied and canonicalized
/// non-finite inputs. An `iota` range (card 558a) supplies the index tie-break.
pub fn stable_descending_rank(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let e = super::last_axis("stable_descending_rank", &shape)?;
    if e == 0 {
        return Err(BuilderError::Requirement {
            operation: "stable_descending_rank",
            requirement: Requirement::NoExperts,
        });
    }
    let last = shape.len() - 1;
    let scores = canonical_router_scores(b, x)?;

    // Pairwise scores: P[..,i,j] = score_i, Q[..,i,j] = score_j.
    let mut pair_shape = shape.clone();
    pair_shape.push(e); // [.., E, E]
    let mut p_shape = shape.clone();
    p_shape.push(1); // [.., E, 1]
    let p = b.broadcast(b.reshape(scores, p_shape.clone())?, pair_shape.clone())?;
    let mut q_shape = shape.clone();
    q_shape[last] = 1;
    q_shape.push(e); // [.., 1, E]
    let q = b.broadcast(b.reshape(scores, q_shape.clone())?, pair_shape.clone())?;

    // q > p = (q >= p) and not (p >= q). Equality is both comparisons true.
    let pgeq = b.binary(ElementwiseBinOp::Ge, p, q)?;
    let qgep = b.binary(ElementwiseBinOp::Ge, q, p)?;
    let not_pgeq = b.binary_scalar(ElementwiseBinOp::Mul, pgeq, Scalar::F32(-1.0))?;
    let not_pgeq = b.binary_scalar(ElementwiseBinOp::Add, not_pgeq, Scalar::F32(1.0))?;
    let greater = b.binary(ElementwiseBinOp::Mul, qgep, not_pgeq)?;
    let equal = b.binary(ElementwiseBinOp::Mul, pgeq, qgep)?;

    // On equal scores, expert j precedes expert i iff j < i. Indices are exact, finite, and distinct.
    // Card 558a: compute the range with `iota` (no bound named-constant range). The F32 iota is rank
    // arithmetic (it is compared with the F32 rank counts), never an index: an index operand is I32.
    let iota = b.iota(e)?;
    let mut iota_shape = vec![1usize; shape.len()];
    iota_shape[last] = e;
    let iota = b.broadcast(b.reshape(iota, iota_shape)?, shape)?;
    let i_idx = b.broadcast(b.reshape(iota, p_shape)?, pair_shape.clone())?;
    let j_idx = b.broadcast(b.reshape(iota, q_shape)?, pair_shape)?;
    let jgei = b.binary(ElementwiseBinOp::Ge, j_idx, i_idx)?;
    let j_lt_i = b.binary_scalar(ElementwiseBinOp::Mul, jgei, Scalar::F32(-1.0))?;
    let j_lt_i = b.binary_scalar(ElementwiseBinOp::Add, j_lt_i, Scalar::F32(1.0))?;
    let earlier_equal = b.binary(ElementwiseBinOp::Mul, equal, j_lt_i)?;
    let precedes = b.binary(ElementwiseBinOp::Add, greater, earlier_equal)?;
    b.reduce(RedOp::Sum, precedes, last + 1, false)
}

/// Stable descending rank restricted by an eligibility of the same shape. An entry is eligible when
/// `eligible >= 1.0` (a NaN is not), so the class is one comparison and every value of the operand has a
/// meaning; an exact `0.0`/`1.0` mask is its own class. Eligible entries always precede ineligible entries, then
/// canonical score descending and lower index break ties within each class. The result remains a permutation
/// of `0..E`; this is the group-limited MoE equivalent of setting excluded softmax probabilities to zero,
/// without relying on an additive sentinel that can collide with `f32::MIN`.
pub fn stable_descending_rank_masked(
    b: &Builder,
    x: Traced,
    eligible: Traced,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let eligible_shape = b.aval(eligible)?.shape;
    if eligible_shape != shape {
        return Err(BuilderError::Requirement {
            operation: "stable_descending_rank_masked",
            requirement: Requirement::ShapesMatch {
                left: shape,
                right: eligible_shape,
            },
        });
    }
    let e = super::last_axis("stable_descending_rank_masked", &shape)?;
    if e == 0 {
        return Err(BuilderError::Requirement {
            operation: "stable_descending_rank_masked",
            requirement: Requirement::NoExperts,
        });
    }
    let last = shape.len() - 1;
    let scores = canonical_router_scores(b, x)?;
    let eligible = b.binary_scalar(ElementwiseBinOp::Ge, eligible, Scalar::F32(1.0))?;

    let mut pair_shape = shape.clone();
    pair_shape.push(e);
    let mut p_shape = shape.clone();
    p_shape.push(1);
    let mut q_shape = shape.clone();
    q_shape[last] = 1;
    q_shape.push(e);

    let p = b.broadcast(b.reshape(scores, p_shape.clone())?, pair_shape.clone())?;
    let q = b.broadcast(b.reshape(scores, q_shape.clone())?, pair_shape.clone())?;
    let pgeq = b.binary(ElementwiseBinOp::Ge, p, q)?;
    let qgep = b.binary(ElementwiseBinOp::Ge, q, p)?;
    let not_pgeq = b.binary_scalar(ElementwiseBinOp::Mul, pgeq, Scalar::F32(-1.0))?;
    let not_pgeq = b.binary_scalar(ElementwiseBinOp::Add, not_pgeq, Scalar::F32(1.0))?;
    let greater = b.binary(ElementwiseBinOp::Mul, qgep, not_pgeq)?;
    let equal = b.binary(ElementwiseBinOp::Mul, pgeq, qgep)?;

    // Card 558a: computed via `iota`, not a bound named-constant range - see `stable_descending_rank`.
    let iota = b.iota(e)?;
    let mut iota_shape = vec![1usize; shape.len()];
    iota_shape[last] = e;
    let iota = b.broadcast(b.reshape(iota, iota_shape)?, shape.clone())?;
    let i_idx = b.broadcast(b.reshape(iota, p_shape.clone())?, pair_shape.clone())?;
    let j_idx = b.broadcast(b.reshape(iota, q_shape.clone())?, pair_shape.clone())?;
    let jgei = b.binary(ElementwiseBinOp::Ge, j_idx, i_idx)?;
    let j_lt_i = b.binary_scalar(ElementwiseBinOp::Mul, jgei, Scalar::F32(-1.0))?;
    let j_lt_i = b.binary_scalar(ElementwiseBinOp::Add, j_lt_i, Scalar::F32(1.0))?;
    let earlier_equal = b.binary(ElementwiseBinOp::Mul, equal, j_lt_i)?;
    let score_precedes = b.binary(ElementwiseBinOp::Add, greater, earlier_equal)?;

    let p_keep = b.broadcast(b.reshape(eligible, p_shape)?, pair_shape.clone())?;
    let q_keep = b.broadcast(b.reshape(eligible, q_shape)?, pair_shape)?;
    let pgeq = b.binary(ElementwiseBinOp::Ge, p_keep, q_keep)?;
    let qgep = b.binary(ElementwiseBinOp::Ge, q_keep, p_keep)?;
    let same_class = b.binary(ElementwiseBinOp::Mul, pgeq, qgep)?;
    let not_p_keep = b.binary_scalar(ElementwiseBinOp::Mul, p_keep, Scalar::F32(-1.0))?;
    let not_p_keep = b.binary_scalar(ElementwiseBinOp::Add, not_p_keep, Scalar::F32(1.0))?;
    let eligible_precedes = b.binary(ElementwiseBinOp::Mul, q_keep, not_p_keep)?;
    let within_class = b.binary(ElementwiseBinOp::Mul, same_class, score_precedes)?;
    let precedes = b.binary(ElementwiseBinOp::Add, eligible_precedes, within_class)?;
    b.reduce(RedOp::Sum, precedes, last + 1, false)
}

/// Exact `0.0`/`1.0` mask for the first `k` positions of a stable rank tensor.
pub fn top_k_keep_mask(b: &Builder, rank: Traced, k: usize) -> Result<Traced, BuilderError> {
    let rge = b.binary_scalar(ElementwiseBinOp::Ge, rank, Scalar::F32(k as f32))?;
    let keep = b.binary_scalar(ElementwiseBinOp::Mul, rge, Scalar::F32(-1.0))?;
    b.binary_scalar(ElementwiseBinOp::Add, keep, Scalar::F32(1.0))
}
