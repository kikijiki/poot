//! The token-by-token forms of the carried recurrences: gated linear attention, the selective
//! state-space (SSD) step and the delta rule. They are the sequential references the
//! [`ScanFamily`](poot_graph_ir::ScanFamily) composites are tested against.

use poot_graph_ir::ops::SsdInputs;
use poot_graph_ir::ops::repeat_kv;
use poot_graph_ir::{Builder, BuilderError, ElementwiseBinOp, ElementwiseUnOp, Scalar, Traced};

/// Gated linear-attention decode (card 038), the decode step of linear attention (Qwen3.5 /
/// MiniMax-style recurrence): each head carries a fixed-size recurrent state matrix
/// `S [1, Hq, D_k, D_v]` (the running sum of outer products), so decode is O(1) in sequence length, with
/// a data-dependent per-key-channel decay (the GLA / gated-delta-net form of hybrid models); the
/// caller computes the gate `g_t` from the token. `gate[1,Hq,D_k,1]` decays each row `a` of the state
/// by `g_t[a]` (broadcast over `D_v`):
///
/// ```text
/// S_t = g_t * S_{t-1} + k_t^T v_t          (g_t broadcasts [D_k,1] over [D_k,D_v])
/// o_t = q_t @ S_t
/// ```
///
/// `q[1,Hq,1,D_k]`, `k`/`v[1,Hkv,1,D_k|D_v]` (GQA via `repeat_kv`), `s_in[1,Hq,D_k,D_v]`. Returns
/// `(o[1,Hq,1,D_v], s_out[1,Hq,D_k,D_v])`; the caller wires `s_out` back as the carried state
/// (`finish_with_state`), like the KV cache. Pure primitive composition.
pub fn gated_linear_attention_step(
    b: &Builder,
    q: Traced,
    k: Traced,
    v: Traced,
    n_rep: usize,
    gate: Traced,
    s_in: Traced,
) -> Result<(Traced, Traced), BuilderError> {
    let k = repeat_kv(b, k, n_rep)?; // [1,Hq,1,D_k]
    let v = repeat_kv(b, v, n_rep)?; // [1,Hq,1,D_v]
    let kt = b.transpose(k, vec![0, 1, 3, 2])?; // [1,Hq,D_k,1]
    let kv = b.matmul(kt, v)?; // outer product [1,Hq,D_k,D_v]
    let s_gated = b.binary(ElementwiseBinOp::Mul, s_in, gate)?; // gate [1,Hq,D_k,1] broadcasts over D_v
    let s_out = b.binary(ElementwiseBinOp::Add, s_gated, kv)?; // S_t = g_t*S + k^T v
    let o = b.matmul(q, s_out)?; // q @ S_t -> [1,Hq,1,D_v]
    Ok((o, s_out))
}

/// Mamba2 / SSD decode step (card 038): a selective SSM step is a gated linear-attention step, so
/// this is a thin discretization wrapper over [`gated_linear_attention_step`]. Mamba2's per-head
/// recurrence `h_t = Abar_t * h_{t-1} + Bbar_t^T x_t`, `y_t = C_t @ h_t + D * x_t` with
/// `Abar = exp(Delta * A)`, `Bbar = Delta * B` maps onto gated linear attention with query `C`, key
/// `Bbar`, value `x`, and per-head scalar gate `Abar` (broadcast over the state):
///
/// ```text
/// Abar = exp(Delta (.) A)        // [1,Hq,1,1] per-head gate
/// Bbar = Delta (.) B             // [1,Hq,1,N]
/// (o, h_out) = gated_linear_attention(q=C, k=Bbar, v=x, gate=Abar, h_in)
/// y = o + D (.) x                // residual skip
/// ```
///
/// `x[1,Hq,1,P]` (input / value, P = head dim), `b_in`/`c_in[1,Hq,1,N]` (input-dependent SSM B/C, N =
/// state dim), `delta[1,Hq,1,1]` (input-dependent timestep), `a_param`/`d_skip[1,Hq,1,1]` (learned
/// per-head A / D), `h_in[1,Hq,N,P]` (carried SSM state). Returns `(y[1,Hq,1,P], h_out[1,Hq,N,P])`.
/// Pure primitive composition; the SSM block for nemotron_h / Mamba2 hybrid layers.
pub fn ssd_step(b: &Builder, inputs: SsdInputs) -> Result<(Traced, Traced), BuilderError> {
    let SsdInputs {
        x,
        b_in,
        c_in,
        delta,
        a_param,
        d_skip,
        h_in,
    } = inputs;
    let a_bar = b.unary(
        ElementwiseUnOp::Exp,
        b.binary(ElementwiseBinOp::Mul, delta, a_param)?,
    )?; // exp(Delta * A) [1,Hq,1,1]
    let b_bar = b.binary(ElementwiseBinOp::Mul, delta, b_in)?; // Delta * B [1,Hq,1,N]
    let (o, h_out) = gated_linear_attention_step(b, c_in, b_bar, x, 1, a_bar, h_in)?;
    let skip = b.binary(ElementwiseBinOp::Mul, d_skip, x)?; // D * x [1,Hq,1,P]
    let y = b.binary(ElementwiseBinOp::Add, o, skip)?;
    Ok((y, h_out))
}

/// Gated delta-net decode step (card 135c): the per-token recurrence of Qwen3-Next (qwen35moe) hybrid
/// linear-attention layers. The state is a per-head \[D,D\] matrix updated by the delta rule with a
/// scalar per-head forget gate. Source: `build_delta_net_autoregressive` in llama.cpp
/// `delta-net-base.cpp`.
///
/// Per head h, given forget-gate arg `g_h` (scalar, negative in practice so `exp(g_h) in (0,1)`),
/// delta-rule weight `beta_h` (scalar in (0,1)), and L2-normed q_h/k_h/v_h (caller normalizes):
///
/// ```text
/// q      = q * (1/sqrt(D))              # scale
/// decay  = exp(g)                       # per-head scalar gate in (0,1)
/// S      = S * decay                    # forget: scale down the whole D x D state
/// kv     = k @ S                        # [D]  = S^T k  (k treated as a 1-row matrix)
/// delta  = beta * (v - kv)              # [D]  delta-rule correction
/// S      = S + outer(k, delta)          # rank-1 update: S[i,j] += k[i]*delta[j]
/// o      = q @ S                        # [D]  = S^T q
/// ```
///
/// `q`/`k`/`v[1,H,1,D]`, `g`/`beta[1,H,1,1]` (scalar per head), `s_in[1,H,D,D]` (recurrent
/// state). Returns `(o[1,H,1,D], s_out[1,H,D,D])`. Wire `s_out` back as the carried state via
/// `finish_with_state`. Pure primitive composition; no new IR primitive. Since POOT-1240 no model traces it: the
/// decode step is the length-1 [`ScanFamily::DeltaRule`](poot_graph_ir::ScanFamily) scan, and this single-token chain is
/// the sequential reference the tests compare that scan against.
///
/// Qwen3-Next repeats q/k from H_k=16 to H_v=32 heads before this call (forward-pass doc sec 3.3);
/// all inputs are at the V-head count.
pub fn delta_rule_step(
    b: &Builder,
    q: Traced,    // [1, H, 1, D]  L2-normed query (caller normalizes)
    k: Traced,    // [1, H, 1, D]  L2-normed key (caller normalizes)
    v: Traced,    // [1, H, 1, D]  value
    g: Traced,    // [1, H, 1, 1]  forget-gate arg (exp(g) gives the per-head decay in (0,1))
    beta: Traced, // [1, H, 1, 1]  delta-rule weight in (0,1)
    s_in: Traced, // [1, H, D, D]  recurrent state (carried across decode steps)
) -> Result<(Traced, Traced), BuilderError> {
    let d = b.aval(q)?.shape[3];
    // 1. Scale query by 1/sqrt(D).
    let q_scaled = b.binary_scalar(
        ElementwiseBinOp::Mul,
        q,
        Scalar::F32(1.0 / (d as f32).sqrt()),
    )?; // [1,H,1,D]
    // 2. Per-head scalar decay = exp(g); g is negative in the model so decay is in (0,1).
    let decay = b.unary(ElementwiseUnOp::Exp, g)?; // [1,H,1,1]
    // 3. Forget: decay the whole D x D state. decay [1,H,1,1] broadcasts over [1,H,D,D].
    let s_decayed = b.binary(ElementwiseBinOp::Mul, s_in, decay)?; // [1,H,D,D]
    // 4. kv = k @ S  (equivalent to S^T k, treating k as a 1-row matrix).
    //    [1,H,1,D] @ [1,H,D,D] = [1,H,1,D].
    let kv = b.matmul(k, s_decayed)?; // [1,H,1,D]
    // 5. Delta-rule correction: beta * (v - S^T k).
    let residual = b.binary(ElementwiseBinOp::Sub, v, kv)?; // [1,H,1,D]
    let delta = b.binary(ElementwiseBinOp::Mul, beta, residual)?; // [1,H,1,D]
    // 6. Rank-1 outer-product update outer(k, delta) = k^col @ delta^row.
    //    k_col = transpose(k, [0,1,3,2]) = [1,H,D,1]; outer = [1,H,D,1] @ [1,H,1,D] = [1,H,D,D].
    let k_col = b.transpose(k, vec![0, 1, 3, 2])?; // [1,H,D,1]
    let outer = b.matmul(k_col, delta)?; // [1,H,D,D]
    // 7. New state.
    let s_out = b.binary(ElementwiseBinOp::Add, s_decayed, outer)?; // [1,H,D,D]
    // 8. Output: q_scaled @ S_new  (equivalent to S_new^T q, since q @ S = S^T q as a vector).
    let o = b.matmul(q_scaled, s_out)?; // [1,H,1,D]
    Ok((o, s_out))
}
