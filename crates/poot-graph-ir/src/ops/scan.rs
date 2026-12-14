//! The packed definitions of the [`crate::OpKind::Scan`] composites and the chunk forms they are built
//! from: what the decomposition of each [`ScanFamily`](crate::ScanFamily) evaluates.

use super::{
    Builder, BuilderError, ElementwiseBinOp, ElementwiseUnOp, Requirement, Scalar, Traced,
    repeat_kv, repeat_kv_tiled,
};

/// Build a data-dependent decay-causal mask for gated linear attention from per-step gates.
pub fn decay_mask_from_gates(
    b: &Builder,
    gates: Traced,
    tril: Traced,
    h: usize,
    l: usize,
) -> Result<Traced, BuilderError> {
    let lg = b.unary(ElementwiseUnOp::Log, gates)?;
    let lg_col = b.reshape(lg, vec![1, h, l, 1])?;
    let cumlog = b.matmul(tril, lg_col)?;
    decay_mask_from_cumlog(b, cumlog, tril, h, l)
}

/// The decay mask of a prefix sum of log gates already formed: `exp(cumlog[t] - cumlog[j])` on and
/// below the diagonal and `0` above.
pub fn decay_mask_from_cumlog(
    b: &Builder,
    cumlog: Traced,
    tril: Traced,
    h: usize,
    l: usize,
) -> Result<Traced, BuilderError> {
    let cum_row = b.reshape(cumlog, vec![1, h, 1, l])?;
    let diff = b.binary(ElementwiseBinOp::Sub, cumlog, cum_row)?;
    let diff = b.binary(ElementwiseBinOp::Mul, diff, tril)?;
    let prod = b.unary(ElementwiseUnOp::Exp, diff)?;
    b.binary(ElementwiseBinOp::Mul, prod, tril)
}

/// Prefill (whole-prompt) linear attention (card 038), the parallel quadratic form of the decode
/// recurrence `poot_blocks::recurrence::gated_linear_attention_step`. The recurrence `o_t = q_t @ sum_{j<=t} decay^(t-j) k_j^T v_j`
/// equals `o_t = sum_{j<=t} decay^(t-j) (q_t . k_j) v_j`, a causal, decay-weighted `(Q K^T) V` with no
/// softmax:
///
/// ```text
/// o = (mask (.) (Q @ K^T)) @ V        mask[t,j] = decay^(t-j) for j <= t, else 0  (multiplicative)
/// ```
///
/// `q[1,Hq,L,D_k]`, `k`/`v[1,Hkv,L,D_k|D_v]` (GQA), `mask` (the caller precomputes the lower-triangular
/// decay weights: 1 on the diagonal, `decay^(t-j)` below, 0 above). Returns `[1,Hq,L,D_v]`. Pure
/// primitive composition (two matmuls + a masked multiply). O(L^2) but fully parallel: one graph, no
/// scan.
///
/// The mask absorbs the gate, so per-head data-dependent gating is also covered: pass a per-head
/// `mask[1,Hq,L,L]` whose entries are the cumulative per-head gate product
/// `mask[h,t,j] = prod_{j<i<=t} g_h[i]` (bounded in `[0,1]` for decay gates, so numerically stable).
/// Per-channel gating (the GLA gate inside `D_k`) does not reduce to a scalar `(h,t,j)` mask and needs
/// a chunked scan.
pub fn linear_attention_prefill(
    b: &Builder,
    q: Traced,
    k: Traced,
    v: Traced,
    n_rep: usize,
    mask: Traced,
) -> Result<Traced, BuilderError> {
    let k = repeat_kv(b, k, n_rep)?;
    let v = repeat_kv(b, v, n_rep)?;
    let kt = b.transpose(k, vec![0, 1, 3, 2])?; // [1,Hq,D_k,L]
    let scores = b.matmul(q, kt)?; // [1,Hq,L,L] = Q K^T
    let weighted = b.binary(ElementwiseBinOp::Mul, scores, mask)?; // multiplicative decay-causal mask, broadcast over Hq
    b.matmul(weighted, v) // [1,Hq,L,D_v]
}

/// Unit-lower-triangular `[C,C]` matrix inverse `T = (I + attn)^{-1}` (spec 139, FR-003 / SC-003): the
/// UT-transform that decouples the delta-rule's state-dependent intra-chunk correction (see
/// `delta_rule_chunked`, card 153 P2). `attn` is `[.., C, C]`, strictly lower-triangular (zero
/// diagonal, e.g. `tril(diag(beta).K.K^T, -1)`), so `M = I + attn` is unit-lower-triangular,
/// `det(M) = 1`, invertible without pivoting. Leading `..` dims are an arbitrary batch (e.g.
/// `[1,H,n_chunks]`); the inverse is over the last two axes only.
///
/// Uses block-recursive halving (spec 139 review C6; forward substitution is `C`-deep sequential and
/// would blow up the dispatch count). Partition `M` into 2x2 blocks of `[C/2,C/2]`:
///
/// ```text
/// M = [[A, 0],      M^{-1} = [[A^{-1},              0     ],
///      [B, D]]                [-D^{-1} @ B @ A^{-1}, D^{-1}]]
/// ```
///
/// `A`/`D` are the unit-lower-triangular diagonal blocks (recurse), `B` is the off-diagonal coupling
/// block (read directly from `attn`, since the identity contributes nothing off-diagonal). Recursing
/// on `A`/`D` halves `C` per level down to `1x1`, whose inverse is `[1]` (a strictly-lower `attn` has
/// a structurally zero diagonal), built as `zeros_like(attn_block) + 1` (`Sub` of the block with
/// itself for an exact zero of the right batch shape, then `+1`), no host constant. `C` must be a
/// power of two (asserted); the recursion unrolls at trace time, so `C=64` is 6 levels of matmuls,
/// not an IR-level loop.
///
/// Composes from `Slice` (partition into `A`/`B`/`D`), `MatMul` (`B@A^{-1}` then `D^{-1}@(B@A^{-1})`),
/// `Neg`, `Sub` (the zero trick), and `Concat` (the top-right block is zero, so
/// `out = concat_rows(concat_cols(A_inv, zeros), concat_cols(neg_DBA, D_inv))`). No new `OpKind`
/// (FR-002/FR-003).
pub fn unit_lower_triangular_inverse(b: &Builder, attn: Traced) -> Result<Traced, BuilderError> {
    let shape = b.aval(attn)?.shape;
    let rank = shape.len();
    if rank < 2 {
        return Err(BuilderError::Requirement {
            operation: "unit_lower_triangular_inverse",
            requirement: Requirement::MinRank {
                at_least: 2,
                found: shape,
            },
        });
    }
    let c = shape[rank - 1];
    if shape[rank - 2] != c {
        return Err(BuilderError::Requirement {
            operation: "unit_lower_triangular_inverse",
            requirement: Requirement::SquareTrailingAxes { found: shape },
        });
    }
    ut_inverse_neumann_doubling(b, attn, c, rank)
}

/// Lean UT-transform via Neumann-series doubling (spec 139 P1, the default). `M = I + N` with
/// `N = attn` strictly lower-triangular is nilpotent (`N^C = 0` for a `[.., C, C]` block), so its
/// inverse is the finite Neumann series `T = M^{-1} = sum_{i=0}^{C-1} (-N)^i`, exact rather than
/// truncated. Instead of summing `C` terms one at a time, double the partial sum each step: with
/// `S_k = sum_{i<k} (-N)^i` and `P_k = (-N)^k`,
/// ```text
/// S_{2k} = S_k + P_k @ S_k      (split the sum: the top half factors as (-N)^k times the bottom half)
/// P_{2k} = P_k @ P_k
/// ```
///
/// After `log2(C)` doublings `S_C = T` exactly. This is `~3*log2(C)` matmuls versus block-recursive
/// halving's `~C` (`947` eqns at `C=64`); at `C=64` it emits ~45 eqns, the ~20x dispatch-count cut
/// the chunked-GDN prefill needs (card 158). Composes only from `MatMul`, `Neg`, `Add`, and
/// [`identity_like`] (no new `OpKind`, no host constant).
///
/// The first level is folded: `S_2 = I + P_1 @ I = I + P_1` (an `Add`, not a `MatMul`), and the last
/// level's `P_C` is never needed, so both are skipped.
pub(crate) fn ut_inverse_neumann_doubling(
    b: &Builder,
    attn: Traced,
    c: usize,
    rank: usize,
) -> Result<Traced, BuilderError> {
    if c == 1 {
        // a strictly-lower 1x1 block is structurally [0], so M = [1] and T = [1]. zero-of-the-right-batch
        // -shape via attn - attn, then + 1 (the same host-constant-free trick as identity_like's seed).
        let zero = b.binary(ElementwiseBinOp::Sub, attn, attn)?;
        return b.binary_scalar(ElementwiseBinOp::Add, zero, Scalar::F32(1.0));
    }
    if c & (c - 1) != 0 {
        return Err(BuilderError::Requirement {
            operation: "unit_lower_triangular_inverse",
            requirement: Requirement::PowerOfTwo { size: c },
        });
    }
    let ident = identity_like(b, attn, c, rank)?; // I of the same [.., C, C] shape/dtype as attn
    let p1 = b.unary(ElementwiseUnOp::Neg, attn)?; // P_1 = (-N)^1 = -attn
    // level 1 folded: S_2 = I + P_1 @ I = I + P_1; P_2 = P_1 @ P_1.
    let mut s = b.binary(ElementwiseBinOp::Add, ident, p1)?; // S_2
    let mut p = b.matmul(p1, p1)?; // P_2
    let mut k = 2usize;
    while k < c {
        let ps = b.matmul(p, s)?; // P_k @ S_k
        s = b.binary(ElementwiseBinOp::Add, s, ps)?; // S_{2k} = S_k + P_k @ S_k
        k *= 2;
        if k < c {
            p = b.matmul(p, p)?; // P_{2k} = P_k @ P_k (unused at the last level, so skipped there)
        }
    }
    Ok(s) // S_C = T
}

/// Build a `[.., c, c]` identity matrix with the same batch dims and dtype as `like` (a `[.., C, C]`
/// tensor), with no host constant. Seeds a `[.., 1, 1]` one-block (slice `like` to a single cell,
/// subtract it from itself for an exact zero, `+ 1`), then grows it by `log2(c)` levels of
/// block-diagonal doubling: each level places the current `[.., s, s]` identity on both diagonal
/// corners of a `[.., 2s, 2s]` block with zero off-diagonal blocks (`zeros = ident - ident`),
/// assembled by two column-concats and one row-concat. `c` must be a power of two. ~`4*log2(c) + 4`
/// eqns (28 at `c=64`).
pub(crate) fn identity_like(
    b: &Builder,
    like: Traced,
    c: usize,
    rank: usize,
) -> Result<Traced, BuilderError> {
    let (ax0, ax1) = (rank - 2, rank - 1);
    // [.., 1, 1] one-block seed: reuse `like`'s batch shape/dtype, no external data.
    let cell = b.slice(b.slice(like, ax0, 0, 1)?, ax1, 0, 1)?; // [.., 1, 1]
    let zero1 = b.binary(ElementwiseBinOp::Sub, cell, cell)?; // exact 0
    let mut ident = b.binary_scalar(ElementwiseBinOp::Add, zero1, Scalar::F32(1.0))?; // I_1 = [1]
    let mut s = 1usize;
    while s < c {
        let zeros = b.binary(ElementwiseBinOp::Sub, ident, ident)?; // [.., s, s] zero block
        let top = b.concat(ax1, &[ident, zeros])?; // [.., s, 2s]
        let bottom = b.concat(ax1, &[zeros, ident])?; // [.., s, 2s]
        ident = b.concat(ax0, &[top, bottom])?; // [.., 2s, 2s]
        s *= 2;
    }
    Ok(ident)
}

/// Zero-pad `x` along `axis` by `pad` positions (FR-005 / spec 139 review C9). There is no `Pad`
/// primitive, so this builds an exact zero block via the sub-self trick (as in
/// [`unit_lower_triangular_inverse`]'s base case): slice one position of `x`, subtract it from
/// itself, and [`Builder::broadcast`] the size-1 axis up to `pad`. Concat appends it after `x`. A
/// no-op when `pad == 0`.
pub(crate) fn zero_pad_seq(
    b: &Builder,
    x: Traced,
    axis: usize,
    pad: usize,
) -> Result<Traced, BuilderError> {
    if pad == 0 {
        return Ok(x);
    }
    let one = b.slice(x, axis, 0, 1)?; // [..,1,..] - reuses x's own shape/dtype, no external data needed
    let zero = b.binary(ElementwiseBinOp::Sub, one, one)?; // exact zero, same shape as `one`
    let mut target = b.aval(one)?.shape;
    target[axis] = pad;
    let zero_pad = b.broadcast(zero, target)?; // [..,pad,..]
    b.concat(axis, &[x, zero_pad])
}

/// Numerically stable within-chunk cumulative log-decay `G_i = cumsum(g)[i]` (i = 0..C-1), computed by
/// a Hillis-Steele doubling additive scan instead of a single `tril_incl @ g` matmul (card 158).
///
/// The real Qwen3-Next `g = softplus(dt)*ssm_a` reaches per-step magnitudes up to ~-92 (`ssm_a` down
/// to ~-72 on the real 35B checkpoint, `probe_qwen3next_real_g_range_layer0`), so the cumulative sum
/// over a C=64 chunk reaches `|G_i|` ~5900. Linear summation accumulates rounding error that grows
/// with the running-sum magnitude (roughly with chunk length squared). The doubling scan needs only
/// `ceil(log2(C))` rounds, so accumulated rounding is `O(log2(C))` additions deep instead of `O(C)`.
///
/// This stays in log space rather than computing a per-position decay from the chunk start and
/// dividing ratios (`A_i/A_j`): a single large-decay step makes `A_i` underflow to exact `0.0f32`, and
/// every later ratio, including the diagonal `A_i/A_i` (which must be exactly `1`), collapses to
/// `0/0`, irrecoverably losing the chunk-start-referenced magnitude (this regressed
/// `debug_gdn_prefill_chunked_single_head_varied_decay`, error ~1e-2 to ~35). In log space `G_i`
/// stays finite and `G_i - G_j` is a direct subtraction, so nearby `i`,`j` (including `i == j`,
/// giving exactly `0`) recover the correct local difference, which `delta_rule_chunked` relies on
/// for its masked-diagonal and state-carry terms. This function only tightens the precision of `G_i`;
/// `delta_rule_chunked` keeps its subtract-then-mask-then-exp-once structure.
pub fn cumulative_log_decay_scan(
    b: &Builder,
    g: Traced,
    chunk: usize,
) -> Result<Traced, BuilderError> {
    let axis = 2; // the C (position) axis, matching delta_rule_chunked's [1,H_v,C,1] convention
    let mut x = g;
    let mut d = 1usize;
    while d < chunk {
        // shifted[i] = x[i-d] for i>=d, else 0.0 (the sum identity - a no-op addend).
        let keep = b.slice(x, axis, 0, chunk - d)?; // [..,C-d,..]
        let one_slice = b.slice(x, axis, 0, 1)?; // reuses x's shape/dtype, no external data needed
        let zero = b.binary(ElementwiseBinOp::Sub, one_slice, one_slice)?; // exact 0, same shape as `one_slice`
        let mut pad_shape = b.aval(zero)?.shape;
        pad_shape[axis] = d;
        let pad = b.broadcast(zero, pad_shape)?; // [..,d,..] of exact 0.0
        let shifted = b.concat(axis, &[pad, keep])?; // [..,C,..]
        x = b.binary(ElementwiseBinOp::Add, x, shifted)?;
        d *= 2;
    }
    Ok(x)
}

/// The six operands the gated-delta-net scan forms read ([`delta_rule_chunked`], [`scan_delta_rule_packed`]); all are
/// the same graph value type, so they are named here rather than read by position.
#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleInputs {
    /// `[1,H_k,L,D]`, L2-normed, UNSCALED.
    pub q: Traced,
    /// `[1,H_k,L,D]`, L2-normed.
    pub k: Traced,
    /// `[1,H_v,L,D]`.
    pub v: Traced,
    /// `[1,H_v,L,1]`, already log-domain (negative).
    pub g: Traced,
    /// `[1,H_v,L,1]`, in (0,1).
    pub beta: Traced,
    /// The carried state, `[1,H_v,D,D]`.
    pub s_in: Traced,
}

/// Chunked prefill for Qwen3-Next's Gated-DeltaNet (GDN) delta-rule recurrence (spec 139 / card 153
/// P2). Reproduces `poot_blocks::recurrence::delta_rule_step`'s per-position recurrence over all `L` positions; that
/// decode op is the llama.cpp-validated oracle (`gdn_prefill_chunked_matches_decode_recurrence`,
/// spec 139 SC-001/002). Unlike an additive GLA, the delta
/// rule's `- k_t @ S_{t-1}` correction couples every position in a chunk to the running state, so the
/// intra-chunk term needs the UT-transform ([`unit_lower_triangular_inverse`], P1). Only the outer
/// chunk-loop/state-carry shape is the usual one.
///
/// Derivation (matches `delta_rule_step`'s recurrence
/// `S_i = decay_i*(I - beta_i k_i k_i^T) @ S_{i-1} + beta_i k_i^T v_i`, unrolled and solved in closed
/// form via the UT-transform; cross-checked against llama.cpp `build_delta_net_chunking`'s GDA branch
/// in `delta-net-base.cpp`). Per chunk of `C` positions (local index `i`, `A_i = exp(G_i)` the
/// within-chunk cumulative decay through position `i` inclusive, `G_i = cumsum(g)[i]`, S3; `g` is
/// already log-domain, so no `Log` call):
/// ```text
/// attn        = tril_strict (.) ( beta_row (.) (decay_ratio_incl (.) (K @ K^T)) )   # 3rd product folds
///               decay_ratio_incl[i,j] = exp(G_i - G_j) for j<=i, else 0             # decays into K@K^T
/// T           = unit_lower_triangular_inverse(attn)                                 # the UT-transform (P1)
/// v_pseudo    = T @ (beta (.) V)                                                    # 1st product (B1)
/// k_cumdecay  = T @ (beta (.) A (.) K)                                              # T folded once (assoc.)
/// v_new       = v_pseudo - k_cumdecay @ S_chunk_in                                  # 2nd product (B1)
/// o_chunk     = (decay_ratio_incl (.) (Q @ K^T)) @ v_new + (Q (.) A) @ S_chunk_in    # 3rd product (output,
///                                                                                    #  S2 diag-inclusive)
/// S_chunk_out = S_chunk_in * exp(g_last) + (K (.) exp(g_last - G))^T @ v_new         # gated state carry
/// ```
///
/// `beta_row` means `beta_i` scales row `i` (the position receiving the correction, not the
/// contributing column); this follows directly from `delta_rule_step`'s recurrence and matches
/// llama.cpp's per-row `k_b = k*beta` scaling.
///
/// S2 (two masks): `tril_strict` (`[1,1,C,C]`, strictly lower, zero diagonal) feeds the solve's
/// `attn`; the same `decay_ratio_incl` (lower-triangular including the diagonal, via `tril_incl`)
/// feeds the intra-chunk output score mask (`o_p` attends to itself, the post-update state). Swapping
/// them is an invisible bug (spec 139 "internal correctness" note).
///
/// `q`/`k` are `[1,H_k,L,D]` (L2-normed, unscaled; the `1/sqrt(D)` query scale is applied inside, S4);
/// `v`/`g`/`beta` are `[1,H_v,L,1|D]` (`g`/`beta` `[1,H_v,L,1]`, already the log-domain forget-gate
/// arg and delta weight); `s_in` is `[1,H_v,D,D]`. `q`/`k` are repeated `H_k -> H_v` via
/// [`repeat_kv_tiled`] inside this fn (FR-004: `h -> h % H_kv`, not the blocked [`repeat_kv`]; card
/// 140's tiled-vs-blocked landmine). `tril_incl`/`tril_strict` are `[1,1,C,C]` caller-supplied consts
/// at the static chunk size `C` (the `Iota` primitive of card 558a is F32-only and ranges over a
/// single axis; it does not displace these two hand-built 2-D triangular tables). `L` is zero-padded
/// to `ceil(L/C)*C`
/// (FR-005, [`zero_pad_seq`]) and the output truncated back to `L`; the padded tail is inert (zero
/// `k`/`v`/`beta` never contribute, zero `g` never changes cumulative decay). Returns
/// `(o [1,H_v,L,D], s_out [1,H_v,D,D])`.
pub fn delta_rule_chunked(
    b: &Builder,
    inputs: DeltaRuleInputs,
    tril_incl: Traced,   // [1,1,C,C] lower-triangular ones INCLUDING the diagonal
    tril_strict: Traced, // [1,1,C,C] STRICTLY lower-triangular ones (zero diagonal)
    chunk: usize,
) -> Result<(Traced, Traced), BuilderError> {
    let DeltaRuleInputs {
        q,
        k,
        v,
        g,
        beta,
        s_in,
    } = inputs;
    let qshape = b.aval(q)?.shape;
    let (h_k, l, d) = (qshape[1], qshape[2], qshape[3]);
    let h_v = b.aval(v)?.shape[1];
    if h_k == 0 || h_v % h_k != 0 {
        return Err(BuilderError::Requirement {
            operation: "delta_rule_chunked",
            requirement: Requirement::Multiple {
                value: h_v,
                of: h_k,
            },
        });
    }
    let n_rep = h_v / h_k;

    // FR-004: tiled GQA repeat q/k from H_k to H_v (NOT the blocked repeat_kv, card 140).
    let q = repeat_kv_tiled(b, q, n_rep)?; // [1,H_v,L,D]
    let k = repeat_kv_tiled(b, k, n_rep)?; // [1,H_v,L,D]

    // S4: the query scale lives INSIDE this fn (the oracle applies it internally too).
    let q = b.binary_scalar(
        ElementwiseBinOp::Mul,
        q,
        Scalar::F32(1.0 / (d as f32).sqrt()),
    )?;

    // FR-005: zero-pad every per-position input to a whole number of chunks.
    let n_chunks = l.div_ceil(chunk);
    let lp = n_chunks * chunk;
    let pad = lp - l;
    let q = zero_pad_seq(b, q, 2, pad)?;
    let k = zero_pad_seq(b, k, 2, pad)?;
    let v = zero_pad_seq(b, v, 2, pad)?;
    let g = zero_pad_seq(b, g, 2, pad)?;
    let beta = zero_pad_seq(b, beta, 2, pad)?;

    let mut s_state = s_in; // carried per-chunk state [1,H_v,D,D]
    let mut outs: Vec<Traced> = Vec::with_capacity(n_chunks);
    for r in 0..n_chunks {
        let (lo, hi) = (r * chunk, (r + 1) * chunk);
        let qr = b.slice(q, 2, lo, hi)?; // [1,H_v,C,D]
        let kr = b.slice(k, 2, lo, hi)?; // [1,H_v,C,D]
        let vr = b.slice(v, 2, lo, hi)?; // [1,H_v,C,D]
        let gr = b.slice(g, 2, lo, hi)?; // [1,H_v,C,1] already log-domain
        let br = b.slice(beta, 2, lo, hi)?; // [1,H_v,C,1]

        // S3 (card 158 fix): within-chunk cumulative log-decay G_i = cumsum(g)[i] via the Hillis-Steele
        // additive scan (see `cumulative_log_decay_scan` for why it stays in log space).
        let cumlog = cumulative_log_decay_scan(b, gr, chunk)?; // [1,H_v,C,1] = G_i
        let cum_row = b.reshape(cumlog, vec![1, h_v, 1, chunk])?; // [1,H_v,1,C] = G_j (same values, moved axis)
        let diff = b.binary(ElementwiseBinOp::Sub, cumlog, cum_row)?; // diff[i,j] = G_i - G_j (exactly 0 on the diagonal)
        // Mask the exponent additively before exp, not the result after. In the upper triangle (i<j)
        // diff = G_i - G_j is positive and grows with the chunk's cumulative magnitude; past ~88,
        // exp(diff) overflows to +Inf and a post-exp mask multiply gives Inf * 0.0 = NaN, poisoning the
        // chunk and the carried GDN state. A large negative bias strictly above the diagonal drives
        // those entries to exp(-inf)=0, leaving the retained lower/diag entries (diff <= 0, exp in
        // (0,1]) untouched. `tril_incl` is 1 on/below the diagonal and 0 above, so
        // `(tril_incl - 1) * 1e30` is 0 on/below and -1e30 above.
        let upper_bias = b.binary_scalar(
            ElementwiseBinOp::Mul,
            b.binary_scalar(ElementwiseBinOp::Add, tril_incl, Scalar::F32(-1.0))?,
            Scalar::F32(1.0e30),
        )?;
        let diff_masked = b.binary(ElementwiseBinOp::Add, diff, upper_bias)?;
        let ratio = b.unary(ElementwiseUnOp::Exp, diff_masked)?; // exp(G_i - G_j) on/below diag, 0 strictly above
        let decay_incl = b.binary(ElementwiseBinOp::Mul, ratio, tril_incl)?; // S2: lower-incl-diag (the OUTPUT mask)
        let decay_strict = b.binary(ElementwiseBinOp::Mul, decay_incl, tril_strict)?; // S2: strictly-lower (the SOLVE mask)
        let a_cum = b.unary(ElementwiseUnOp::Exp, cumlog)?; // [1,H_v,C,1] = A_i = exp(G_i)

        // B1 product 1/3: attn = tril_strict (.) (beta_row (.) (decay (.) (K @ K^T))).
        let krt = b.transpose(kr, vec![0, 1, 3, 2])?; // [1,H_v,D,C]
        let kk = b.matmul(kr, krt)?; // [1,H_v,C,C] = K @ K^T
        let kk_decayed = b.binary(ElementwiseBinOp::Mul, kk, decay_strict)?; // decays folded, already strictly masked
        let attn = b.binary(ElementwiseBinOp::Mul, kk_decayed, br)?; // beta on the ROW index (broadcast over columns)
        let t = unit_lower_triangular_inverse(b, attn)?; // [1,H_v,C,C] the UT-transform

        // B1 product 2/3: v_pseudo = T @ (beta (.) V); k_cumdecay = T @ (beta (.) A (.) K) (T folded once,
        // valid by matmul associativity: T@(k_cumdecay_raw@S) == (T@k_cumdecay_raw)@S).
        let bv = b.binary(ElementwiseBinOp::Mul, vr, br)?; // [1,H_v,C,D]
        let v_pseudo = b.matmul(t, bv)?; // [1,H_v,C,D]
        let kg_raw = b.binary(
            ElementwiseBinOp::Mul,
            b.binary(ElementwiseBinOp::Mul, kr, br)?,
            a_cum,
        )?; // beta*A*K, [1,H_v,C,D]
        let k_cumdecay = b.matmul(t, kg_raw)?; // [1,H_v,C,D]
        let kcd_s = b.matmul(k_cumdecay, s_state)?; // [1,H_v,C,D]
        let v_new = b.binary(ElementwiseBinOp::Sub, v_pseudo, kcd_s)?; // B1 product 3 input: the inter-chunk correction

        // B1 product 3/3 (the output term): intra-chunk (post-update, diag-inclusive) + inter-chunk (S2).
        let q_scores = b.matmul(qr, krt)?; // [1,H_v,C,C] = Q @ K^T
        let masked_scores = b.binary(ElementwiseBinOp::Mul, q_scores, decay_incl)?; // S2: diag-INCLUSIVE
        let intra_out = b.matmul(masked_scores, v_new)?; // [1,H_v,C,D]
        let q_scaled_a = b.binary(ElementwiseBinOp::Mul, qr, a_cum)?; // Q (.) A, [1,H_v,C,D]
        let inter_out = b.matmul(q_scaled_a, s_state)?; // [1,H_v,C,D]
        let o_chunk = b.binary(ElementwiseBinOp::Add, intra_out, inter_out)?;
        outs.push(o_chunk);

        // Gated state carry: S_out = S_in*exp(g_last) + k_gdiff^T @ v_new, k_gdiff = K (.) exp(g_last - G).
        let g_last = b.slice(cumlog, 2, chunk - 1, chunk)?; // [1,H_v,1,1] = G_{C-1}, the chunk's total log-decay
        let g_last_exp = b.unary(ElementwiseUnOp::Exp, g_last)?; // [1,H_v,1,1], broadcasts over s_state's [1,H_v,D,D]
        let g_diff = b.binary(ElementwiseBinOp::Sub, g_last, cumlog)?; // [1,H_v,C,1] = g_last - G_i, broadcast g_last over C
        let k_gdiff = b.binary(
            ElementwiseBinOp::Mul,
            kr,
            b.unary(ElementwiseUnOp::Exp, g_diff)?,
        )?; // [1,H_v,C,D]
        let k_gdiff_t = b.transpose(k_gdiff, vec![0, 1, 3, 2])?; // [1,H_v,D,C]
        let kgv = b.matmul(k_gdiff_t, v_new)?; // [1,H_v,D,D]
        s_state = b.binary(
            ElementwiseBinOp::Add,
            b.binary(ElementwiseBinOp::Mul, s_state, g_last_exp)?,
            kgv,
        )?;
    }

    let o_full = b.concat(2, &outs)?; // [1,H_v,Lp,D]
    let o = b.slice(o_full, 2, 0, l)?; // FR-005: truncate the padded tail back to L
    Ok((o, s_state))
}

/// The packed definition of `OpKind::Scan` over [`ScanFamily::DeltaRule`](crate::ScanFamily): the result is
/// `concat(o, s_out)` along the sequence axis, `[1, H, L + D, D]` (one value, so the single-result `Eqn` and
/// `Decomposition` carry it; `crate::ScanLayout` names the rows). The chain is [`delta_rule_chunked`]
/// itself with its triangular tables computed in-graph, so there is one semantic definition.
pub fn scan_delta_rule_packed(
    b: &Builder,
    inputs: DeltaRuleInputs,
    chunk: usize,
) -> Result<Traced, BuilderError> {
    let (o, s_out) = delta_rule_chunked(
        b,
        inputs,
        lower_triangle(b, chunk, 0.0)?,
        lower_triangle(b, chunk, 1.0)?,
        chunk,
    )?;
    b.concat(2, &[o, s_out])
}

/// The packed definition of `OpKind::Scan` over [`ScanFamily::Kda`](crate::ScanFamily): the token-by-token
/// recurrence, `concat(o, s_out)` along the sequence axis, `[1, H, L + D, D]`. Per token `t` (`q`, `k`, `v`
/// `[1,H,1,D]` slices, `beta` `[1,H,1,1]`): row `i` of the state decays by `exp(g[t, i])`, then
/// `S += k^T (beta * (v - k S))`, and `o_t = q S`.
pub fn scan_kda_packed(
    b: &Builder,
    q: Traced,
    k: Traced,
    v: Traced,
    g: Traced,
    beta: Traced,
    s_in: Traced,
) -> Result<Traced, BuilderError> {
    let len = b.aval(q)?.shape[2];
    let mut state = s_in;
    let mut outs = Vec::with_capacity(len);
    for t in 0..len {
        let at = |y: Traced| b.slice(y, 2, t, t + 1); // [1, H, 1, ..]
        let (q, k, v) = (at(q)?, at(k)?, at(v)?);
        // Row `i` of the state, the key channel, decays by `exp(g[i])`.
        let decay = b.transpose(b.unary(ElementwiseUnOp::Exp, at(g)?)?, vec![0, 1, 3, 2])?; // [1, H, D, 1]
        state = b.binary(ElementwiseBinOp::Mul, state, decay)?;
        let read = b.matmul(k, state)?; // [1, H, 1, D]
        let delta = b.binary(
            ElementwiseBinOp::Mul,
            at(beta)?,
            b.binary(ElementwiseBinOp::Sub, v, read)?,
        )?;
        state = b.binary(
            ElementwiseBinOp::Add,
            state,
            b.matmul(b.transpose(k, vec![0, 1, 3, 2])?, delta)?,
        )?;
        outs.push(b.matmul(q, state)?);
    }
    let o = if len == 1 {
        outs[0]
    } else {
        b.concat(2, &outs)?
    };
    b.concat(2, &[o, state])
}

/// The lower triangle (`row >= col + shift`, as F32 ones) as `[1, 1, c, c]`, computed from `Iota`.
pub fn lower_triangle(b: &Builder, c: usize, shift: f32) -> Result<Traced, BuilderError> {
    let ramp = b.iota(c)?;
    let row = b.broadcast(b.reshape(ramp, vec![c, 1])?, vec![c, c])?;
    let col = b.broadcast(b.reshape(ramp, vec![1, c])?, vec![c, c])?;
    let col = b.binary_scalar(ElementwiseBinOp::Add, col, Scalar::F32(shift))?;
    b.reshape(b.binary(ElementwiseBinOp::Ge, row, col)?, vec![1, 1, c, c])
}

/// The seven operands every Mamba2 / SSD form reads (`poot_blocks::recurrence::ssd_step`, [`ssd_chunk`],
/// [`scan_ssd_packed`]); all are the same graph value type, so they are named here rather than read by position.
/// Shapes are those of `poot_blocks::recurrence::ssd_step` (`L = 1`) or [`ssd_chunk`] (`L` positions).
#[derive(Clone, Copy, Debug)]
pub struct SsdInputs {
    /// The input (the value), `[1,Hq,L,P]`.
    pub x: Traced,
    /// The input-dependent SSM `B`, `[1,Hq,L,N]`.
    pub b_in: Traced,
    /// The input-dependent SSM `C`, `[1,Hq,L,N]`.
    pub c_in: Traced,
    /// The input-dependent timestep, `[1,Hq,L,1]`.
    pub delta: Traced,
    /// The learned per-head `A`, `[1,Hq,1,1]`.
    pub a_param: Traced,
    /// The learned per-head `D` skip, `[1,Hq,1,1]`.
    pub d_skip: Traced,
    /// The carried SSM state, `[1,Hq,N,P]`.
    pub h_in: Traced,
}

/// Mamba2 / SSD over a chunk of `L` positions continuing a carried state `h_in`: the whole-chunk twin
/// of `poot_blocks::recurrence::ssd_step` (`L = 1` is one decode step), a wrapper over [`decay_mask_from_cumlog`] +
/// [`linear_attention_prefill`]. The plain (non-per-channel) prefill primitives suffice because
/// Mamba2's gate `Abar_t = exp(Delta_t * A)` is a per-head scalar (one per head per position), unlike
/// Qwen3-Next's Gated-DeltaNet, whose gate is per state cell and needs the chunked UT-transform
/// (`delta_rule_chunked`).
///
/// ```text
/// Abar_t = exp(Delta_t (.) A)             // [1,Hq,L,1] per-head, per-position scalar gate
/// Bbar_t = Delta_t (.) B_t                // [1,Hq,L,N]
/// mask   = decay_mask_from_cumlog(G, tril)        // [1,Hq,L,L], G = prefix sum of Delta A; mask[t,j] = prod_{j<k<=t} Abar_k
/// P_t    = prod_{k<=t} Abar_k             // the carried state's decay up to t (the prefix sum of the log gates)
/// o_t    = sum_{j<=t} mask[t,j] (C_t . Bbar_j) x_j  +  P_t (C_t @ h_in)
/// y      = o + D (.) x                    // residual skip, same as the decode form
/// ```
///
/// The final state needs no sequential scan: unrolling from `h_{-1} = h_in` gives
/// `h_{L-1} = P_{L-1} h_in + sum_j (prod_{k=j+1}^{L-1} Abar_k) Bbar_j^T x_j`, and the weight
/// `prod_{j<k<=L-1} Abar_k` is exactly the mask's last row (`t = L-1`). So `h_out` is one more
/// weighted-outer-product matmul reusing that row, plus the decayed seed. A zero `h_in` is a fresh
/// start.
///
/// `x[1,Hq,L,P]` (input / value), `b_in`/`c_in[1,Hq,L,N]` (input-dependent SSM B/C, already broadcast
/// to `Hq` heads by the caller via [`repeat_kv`], as in `poot_blocks::recurrence::ssd_step`), `delta`
/// (`[1,Hq,L,1]`), `a_param`/`d_skip[1,Hq,1,1]` (learned per-head A / D), `h_in[1,Hq,N,P]` (carried
/// SSM state), `tril[1,Hq,L,L]` (lower-triangular ones including the diagonal, per-head-broadcast, as
/// [`decay_mask_from_cumlog`] expects). Returns `(y[1,Hq,L,P], h_out[1,Hq,N,P])`.
pub fn ssd_chunk(
    b: &Builder,
    inputs: SsdInputs,
    tril: Traced,
) -> Result<(Traced, Traced), BuilderError> {
    let SsdInputs {
        x,
        b_in,
        c_in,
        delta,
        a_param,
        d_skip,
        h_in,
    } = inputs;
    let shape = b.aval(x)?.shape;
    let (hq, l) = (shape[1], shape[2]);

    let log_gate = b.binary(ElementwiseBinOp::Mul, delta, a_param)?; // log Abar = Delta * A [1,Hq,L,1]
    let b_bar = b.binary(ElementwiseBinOp::Mul, delta, b_in)?; // Delta * B [1,Hq,L,N]

    // One prefix sum of the log gates serves the mask and the seed decay, with no exp/log round
    // trip: a very negative `Delta * A` stays finite here instead of reaching `log(0) = -inf`.
    let cumlog = b.matmul(tril, log_gate)?; // [1,Hq,L,1]
    let mask = decay_mask_from_cumlog(b, cumlog, tril, hq, l)?; // [1,Hq,L,L]

    let y_lin = linear_attention_prefill(b, c_in, b_bar, x, 1, mask)?; // [1,Hq,L,P]

    // P_t = exp(prefix sum of the log gates): the decay the seed state has suffered by position t.
    let seed_decay = b.unary(ElementwiseUnOp::Exp, cumlog)?; // [1,Hq,L,1]
    let from_seed = b.binary(ElementwiseBinOp::Mul, b.matmul(c_in, h_in)?, seed_decay)?; // [1,Hq,L,P]
    let skip = b.binary(ElementwiseBinOp::Mul, d_skip, x)?; // D * x [1,Hq,L,P], d_skip broadcasts over L
    let y = b.binary(
        ElementwiseBinOp::Add,
        b.binary(ElementwiseBinOp::Add, y_lin, from_seed)?,
        skip,
    )?;

    // h_out = P_{L-1} h_in + sum_j weight_j * Bbar_j^T x_j, weight_j = mask's own last row (t=L-1).
    let weight_row = b.slice(mask, 2, l - 1, l)?; // [1,Hq,1,L]
    let weight_col = b.reshape(weight_row, vec![1, hq, l, 1])?; // same L-major order, now column-shaped
    let weighted_b = b.binary(ElementwiseBinOp::Mul, b_bar, weight_col)?; // [1,Hq,L,N], broadcast over N
    let weighted_b_t = b.transpose(weighted_b, vec![0, 1, 3, 2])?; // [1,Hq,N,L]
    let seeded = b.binary(
        ElementwiseBinOp::Mul,
        h_in,
        b.slice(seed_decay, 2, l - 1, l)?,
    )?; // [1,Hq,N,P]
    let h_out = b.binary(ElementwiseBinOp::Add, b.matmul(weighted_b_t, x)?, seeded)?; // [1,Hq,N,P]

    Ok((y, h_out))
}

/// The packed definition of `OpKind::Scan` over [`ScanFamily::Ssd`](crate::ScanFamily): the sequence cut into
/// chunks of `chunk` positions (the last one shorter when `L % chunk != 0`), each run through
/// [`ssd_chunk`] seeded with the previous chunk's final state, and the result
/// `concat(y, h_out)` along the sequence axis, `[1, Hq, L + N, P]`. A sequence of at most one chunk is
/// exactly `ssd_chunk`; a longer one is the same recurrence with the O(L^2) mask bounded to
/// `chunk^2`.
pub fn scan_ssd_packed(
    b: &Builder,
    inputs: SsdInputs,
    chunk: usize,
) -> Result<Traced, BuilderError> {
    let SsdInputs {
        x,
        b_in,
        c_in,
        delta,
        a_param,
        d_skip,
        h_in,
    } = inputs;
    let shape = b.aval(x)?.shape;
    let (hq, l) = (shape[1], shape[2]);
    let mut state = h_in;
    let mut ys = Vec::with_capacity(l.div_ceil(chunk));
    for start in (0..l).step_by(chunk) {
        let end = (start + chunk).min(l);
        let len = end - start;
        let part = |t: Traced| b.slice(t, 2, start, end);
        let (x_part, b_part, c_part, delta_part) =
            (part(x)?, part(b_in)?, part(c_in)?, part(delta)?);
        let tril = b.broadcast(super::lower_triangle(b, len, 0.0)?, vec![1, hq, len, len])?;
        let (y, next) = ssd_chunk(
            b,
            SsdInputs {
                x: x_part,
                b_in: b_part,
                c_in: c_part,
                delta: delta_part,
                a_param,
                d_skip,
                h_in: state,
            },
            tril,
        )?;
        ys.push(y);
        state = next;
    }
    ys.push(state);
    b.concat(2, &ys)
}
