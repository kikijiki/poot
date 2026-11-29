//! The causal depthwise conv1d: one body over a carried window, and the zero-window and one-token forms.

use poot_graph_ir::error::Requirement;
#[cfg(any(test, feature = "test-support"))]
use poot_graph_ir::ops::last_axis;
use poot_graph_ir::{Builder, BuilderError, ElementwiseBinOp, Traced};
#[cfg(any(test, feature = "test-support"))]
use poot_graph_ir::{RedOp, Scalar};

/// Decode step of a depthwise causal conv1d (card 038: the short conv before Mamba's SSM). Per
/// channel, `out[c] = sum_k w[k][c] * window[k][c]`, where `window` is the last `K-1` inputs (the
/// carried conv cache) plus the current token; the cache shifts in the new token each step. `x[B,1,C]`,
/// `w[K,C]` (per-channel kernel, shared across the batch), `cache[B,K-1,C]` (zero-initialized).
/// Returns `(out[B,1,C], new_cache[B,K-1,C])`; the caller carries `new_cache` as State. `B >= 1` is
/// read off `x`; rows are independent (as in [`delta_rule_step`]). Pure primitive composition
/// (concat, broadcast multiply, reduce, slice); Mamba's bias + SiLU are the caller's. `k` is the
/// kernel size.
#[cfg(any(test, feature = "test-support"))]
pub fn causal_conv1d_decode(
    b: &Builder,
    x: Traced,
    w: Traced,
    cache: Traced,
    k: usize,
) -> Result<(Traced, Traced), BuilderError> {
    let x_shape = b.aval(x)?.shape;
    let batch = x_shape[0];
    let c = last_axis("causal_conv1d", &x_shape)?;
    let window = b.concat(1, &[cache, x])?; // [B, K, C] = last K-1 inputs ++ current
    // sum the length-K window per channel. Reduce over the LAST axis (move K there): a non-last-axis reduce
    // is unreliable, so transpose [B,K,C] -> [B,C,K], multiply by the (transposed) kernel, reduce axis 2.
    let window_t = b.transpose(window, vec![0, 2, 1])?; // [B, C, K]
    let wk = b.transpose(b.reshape(w, vec![1, k, c])?, vec![0, 2, 1])?; // [1, C, K], broadcasts over B
    let weighted = b.binary(ElementwiseBinOp::Mul, wk, window_t)?; // [B, C, K]
    let summed = b.reduce(RedOp::Sum, weighted, 2, true)?; // [B, C, 1]
    let out = b.reshape(summed, vec![batch, 1, c])?; // [B, 1, C]
    let new_cache = b.slice(window, 1, 1, k)?; // drop the oldest -> [B,K-1,C]
    Ok((out, new_cache))
}

/// Batched causal depthwise conv1d over a chunk of `L` positions that starts from zeros: the
/// zero-window case of [`causal_conv1d_windowed`] at dilation 1 (`x[B,L,C]`, `w[K,C]`, `out[B,L,C]`).
///
/// `out[t,c] = sum_{j=0..K-1} w[j,c] * x[t-(K-1)+j,c]`, with `x[<0,c] = 0`, matching
/// [`causal_conv1d_decode`] per position (`causal_conv1d_prefill_matches_decode`). No bias, no
/// activation; the caller applies SiLU (e.g. the Gated DeltaNet mixer).
#[cfg(any(test, feature = "test-support"))]
pub fn causal_conv1d_prefill(
    b: &Builder,
    x: Traced,
    w: Traced,
    k: usize,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(x)?.shape;
    let (batch, l, c) = (shape[0], shape[1], shape[2]);
    let pad = k - 1;
    // The zero window is `x`'s own first time-slice times 0, broadcast, rather than a host constant
    // (there is no `Pad` primitive).
    let x_ext = if pad == 0 {
        x
    } else {
        let first = b.slice(x, 1, 0, 1)?; // [B, 1, C]
        let zero_slice = b.binary_scalar(ElementwiseBinOp::Mul, first, Scalar::F32(0.0))?; // [B, 1, C] zeros
        let zeros = b.broadcast(zero_slice, vec![batch, pad, c])?; // [B, pad, C]
        b.concat(1, &[zeros, x])?
    };
    conv_taps(b, x_ext, w, l, k, 1)
}

/// The causal depthwise conv continuing a carried `window` `[B,(K-1)*dilation,C]` (the previous
/// inputs, oldest first): `out[t,c] = sum_{j=0..K-1} w[j,c] * x_ext[t + j*dilation, c]` over
/// `x_ext = window ++ x`, `x[B,L,C]`, `w[K,C]`. Returns `(out[B,L,C], next_window)`, the last
/// `(K-1)*dilation` inputs of `x_ext`. `L = 1` is one decode step, so one body serves every phase
/// and a chunk continues the previous one exactly. Needs `(K-1)*dilation >= 1` for a window to carry.
pub fn causal_conv1d_windowed(
    b: &Builder,
    x: Traced,
    w: Traced,
    window: Traced,
    k: usize,
    dilation: usize,
) -> Result<(Traced, Traced), BuilderError> {
    let shape = b.aval(x)?.shape;
    let (batch, l, c) = (shape[0], shape[1], shape[2]);
    let pad = (k - 1) * dilation;
    let window_shape = b.aval(window)?.shape;
    if window_shape != [batch, pad, c] {
        return Err(BuilderError::Requirement {
            operation: "causal_conv1d_windowed",
            requirement: Requirement::WindowShape {
                expected: vec![batch, pad, c],
                found: window_shape,
            },
        });
    }
    let x_ext = b.concat(1, &[window, x])?;
    let out = conv_taps(b, x_ext, w, l, k, dilation)?;
    Ok((out, b.slice(x_ext, 1, l, pad + l)?))
}

/// The `K` taps over the extended input `x_ext[B, (K-1)*dilation + L, C]` (a static constant,
/// unrolled at trace time).
fn conv_taps(
    b: &Builder,
    x_ext: Traced,
    w: Traced,
    l: usize,
    k: usize,
    dilation: usize,
) -> Result<Traced, BuilderError> {
    if dilation == 0 {
        return Err(BuilderError::Requirement {
            operation: "causal_conv1d",
            requirement: Requirement::AtLeastOne { what: "dilation" },
        });
    }
    let c = b.aval(x_ext)?.shape[2];
    let mut acc: Option<Traced> = None;
    for j in 0..k {
        let off = j * dilation;
        let tap = b.slice(x_ext, 1, off, off + l)?; // [B, L, C] = x_ext[j*dilation ..][..L]
        let wj = b.reshape(b.slice(w, 0, j, j + 1)?, vec![1, 1, c])?; // [1, 1, C] = w[j, :]
        let term = b.binary(ElementwiseBinOp::Mul, tap, wj)?; // broadcast wj over B and L
        acc = Some(match acc {
            None => term,
            Some(prev) => b.binary(ElementwiseBinOp::Add, prev, term)?,
        });
    }
    acc.ok_or(BuilderError::Requirement {
        operation: "causal_conv1d",
        requirement: Requirement::AtLeastOne {
            what: "kernel width",
        },
    })
}
