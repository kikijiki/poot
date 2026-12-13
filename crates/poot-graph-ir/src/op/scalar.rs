//! The scalar operator tables (unary, binary, reduction, sampling rules) and their pinned scalar semantics.

/// Unary primitives. The transcendentals are `Exp`, `Log`, `Sqrt`, `Recip`, `Tanh` and `Erf`; every
/// activation (`silu`, `gelu`, `gelu_erf`, `sigmoid`, `softplus`) is an [`crate::ops`] composition over them,
/// so none has a variant here:
///
/// ```compile_fail,E0599
/// let _ = poot_graph_ir::ElementwiseUnOp::Silu;
/// ```
///
/// ```compile_fail,E0599
/// let _ = poot_graph_ir::ElementwiseUnOp::Gelu;
/// ```
///
/// ```compile_fail,E0599
/// let _ = poot_graph_ir::ElementwiseUnOp::GeluErf;
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ElementwiseUnOp {
    /// Negation, `-x`.
    Neg,
    /// Natural exponential, `e^x`.
    Exp,
    /// Natural log (a primitive IR op). Needed by softplus (`log(1+exp(x))`, Mamba's Delta) and log-space cumulative
    /// products. NVPTX uses the hardware `lg2.approx` scaled by `ln(2)`, like Exp.
    Log,
    /// Square root.
    Sqrt,
    /// Reciprocal, `1 / x`.
    Recip,
    /// Hyperbolic tangent (a primitive IR op, `libm::tanhf` on the oracle). Devices expand it in the stable
    /// `exp(x - |x|)` form, so `tanh(+-inf)` and `tanh(+-100)` are exactly `+-1`. Logit softcap
    /// ([`crate::ops::softcap`]) and the transcendental half of the activation set build on it.
    ///
    /// Accuracy: the device form `sign(x) * (1 - t) / (1 + t)` cancels in `1 - t` for `|x| << 1`, so its
    /// relative error grows as `|x|` shrinks (a few percent at `|x| = 1e-6`, where the absolute error is
    /// still about `3e-8`). Large `|x|` is exact. Consumers see an absolute error bound near zero, not a
    /// relative one.
    Tanh,
    /// Error function (a primitive IR op, `libm::erff` on the oracle). Devices expand it with an abs-folded
    /// Abramowitz-Stegun 7.1.26 polynomial (about 1.5e-7 max abs error). Exact GELU
    /// ([`crate::ops::gelu_erf`]) is a composition over it.
    Erf,
    /// Bitwise complement of I32 storage bits. Float tensors reject this form; it has no legacy f32 meaning.
    Not,
}

/// A binary elementwise primitive; operands broadcast numpy-style and share one dtype.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ElementwiseBinOp {
    /// Addition.
    Add,
    /// Subtraction, `a - b`.
    Sub,
    /// Multiplication.
    Mul,
    /// Division, `a / b`.
    Div,
    /// Elementwise maximum. On floats it is max-number: a NaN operand is ignored and the other operand is the
    /// result, NaN only when both are NaN. This is `llvm.maxnum`, which the LLVM-based lowerings emit, and
    /// [`crate::ops::canonical_router_scores`] relies on it to turn NaN scores into numbers. Integer `Max` is the
    /// plain signed maximum.
    Max,
    /// Elementwise `a >= b -> 1.0` else `0.0` (the comparison/indicator primitive). Output dtype follows the
    /// operands like the arithmetic ops. All other comparisons derive from it: `gt(a,b) = 1 - ge(b,a)`,
    /// `lt(a,b) = gt(b,a)`, `eq(a,b) = ge(a,b) * ge(b,a)`. Enables masking / ReLU (`x * ge(x,0)`) and the on-device
    /// MoE top-k gate (card 061).
    Ge,
    /// Elementwise unsigned comparison of I32 storage bit patterns: `(a as u32) >= (b as u32)`, returning I32 1 or
    /// 0. The integer counterpart needed by multi-limb counters. Invalid for float dtypes; signed I32 comparison
    /// is [`ElementwiseBinOp::Ge`].
    GeU,
    /// Elementwise unsigned remainder of I32 storage bit patterns: `(a as u32) % (b as u32)`, returning the
    /// I32 bit pattern of the u32 result. Invalid for float dtypes. Division by a zero divisor has no
    /// defined value: the CPU oracle rejects it with a typed error, and a graph that can produce a zero
    /// divisor is the caller's bug (hash moduli are fixed nonzero primes).
    RemU,
    /// Bitwise AND of I32 storage bits. Float tensors reject this form.
    And,
    /// Bitwise OR of I32 storage bits. Float tensors reject this form.
    Or,
    /// Bitwise XOR of I32 storage bits. Float tensors reject this form.
    Xor,
    /// Shift left of I32 storage bits. The shift amount is taken modulo 32. Float tensors reject this form.
    Shl,
    /// Logical (zero-fill) shift right of I32 storage bits. The shift amount is taken modulo 32. Float
    /// tensors reject this form.
    Shr,
}

/// The combiner of a last-axis style reduction ([`OpKind::Reduce`](crate::OpKind::Reduce), [`OpKind::AllReduce`](crate::OpKind::AllReduce)).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum RedOp {
    /// Sum of the reduced elements.
    Sum,
    /// Maximum of the reduced elements, with the float max-number rule of [`ElementwiseBinOp::Max`]: NaN elements are
    /// ignored, so a row of only NaN reduces to the identity, negative infinity.
    Max,
}

/// Which sampler [`OpKind::SampleToken`](crate::OpKind::SampleToken) runs, each a wider superset of the last (card 551a, R472-007,
/// deval.md section 8). Every rule maximizes `logits[i]*inv_temp + noise_scale*noise[i]` (two roundings,
/// no fused multiply-add) over the kept index set, ties to the lowest index, after a shared row-max /
/// non-finite pass over the raw logits (R-551a-2). `noise_scale` is 0 for `Greedy` (no operand reads
/// `noise`/`params` at all) and 1 for the Gumbel-family rules (where it rides in `params`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum SampleRule {
    /// `token = min { i : logits[i] == max(logits) }`. Operands: `logits` only.
    Greedy,
    /// Temperature + min-p via the Gumbel-max trick. Operands: `logits`, `noise`, `params = [inv_temp,
    /// floor_offset, noise_scale]`. The kept set is `logits[i] >= max(logits) + floor_offset`.
    Gumbel,
    /// [`SampleRule::Gumbel`] plus a top-k value-threshold floor (an exact-integer bisection, tier 1).
    /// Operands: `logits`, `noise`, `params` (as `Gumbel`), `top_k`.
    GumbelTopK,
    /// [`SampleRule::GumbelTopK`] plus a top-p (nucleus) floor (an `exp`-dependent integer-mass
    /// bisection, tier 2 on the noise/membership boundary). Operands: `logits`, `noise`, `params =
    /// [inv_temp, floor_offset, noise_scale, top_p]` (one extra column versus the other rules), `top_k`.
    GumbelTopKTopP,
}

impl SampleRule {
    /// The rule a temperature draw's `top_k`/`top_p` knobs select (`top_k == 0` and `top_p >= 1.0` mean
    /// "disabled"; min-p rides in every Gumbel-family rule's `params`). The one classification the
    /// device suffix, the host sampler and the oracle's operand lists all read, so a request cannot be
    /// a different rule on two paths.
    pub const fn for_truncation(top_k: usize, top_p: f32) -> Self {
        if top_p < 1.0 {
            Self::GumbelTopKTopP
        } else if top_k > 0 {
            Self::GumbelTopK
        } else {
            Self::Gumbel
        }
    }

    /// Whether the rule truncates to the `top_k` largest logits (it declares the `top_k` operand).
    pub const fn has_top_k(self) -> bool {
        matches!(self, Self::GumbelTopK | Self::GumbelTopKTopP)
    }

    /// Whether the rule truncates to the top-p nucleus (it carries the fourth `params` column).
    pub const fn has_top_p(self) -> bool {
        matches!(self, Self::GumbelTopKTopP)
    }

    /// The number of `params` columns the rule reads: `[inv_temp, floor_offset, noise_scale]`, plus
    /// `top_p` for [`SampleRule::GumbelTopKTopP`]. `Greedy` reads no `params` operand.
    pub const fn params_cols(self) -> usize {
        match self {
            Self::Greedy => 0,
            Self::Gumbel | Self::GumbelTopK => 3,
            Self::GumbelTopKTopP => 4,
        }
    }
}

/// The integer hash `RandomUniform` and its CPU oracle both compute (murmur3's `fmix32` finalizer,
/// mixed with the position via an odd golden-ratio multiplier): deterministic, counter-based, no RNG
/// state. A pure `fn` (not a graph composition - `OpKind::RandomUniform` is one primitive, not built
/// from smaller ops), so this is the one place the formula is written; the oracle's counterpart in
/// `poot-eval` calls it by value.
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "shared with random_uniform_at and re-exported at root under test-support for poot-eval"
    )
)]
pub const fn hash32(seed: u32, idx: u32) -> u32 {
    let mut x = seed ^ idx.wrapping_mul(0x9E3779B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EBCA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2AE35);
    x ^= x >> 16;
    x
}

/// The finite stand-in a caller writes for a token it excluded from the row (a guided-decoding mask).
/// `SampleToken` flags a non-finite logit, so a masked token cannot be `-inf`; it is the lowest finite
/// f32 instead, and the bisection floor ignores it so top-k and top-p search the real logits only.
pub const MASKED_LOGIT: f32 = f32::MIN;

/// The `RandomUniform` value at column `idx` under `seed`: `u = (2 * (hash32(seed, idx) >> 9) + 1) *
/// 2^-24`, an exact I32->F32 conversion and a power-of-two multiply, always in `[2^-24, 1 - 2^-24]`. The
/// one definition of the per-element noise coordinate, read by the host sampler (the device kernels and
/// the oracle compute the same value; tier 1, ADR-0101). The coordinate is the column alone, so a seed
/// draws the same noise whichever row of a batch it rides in.
pub fn random_uniform_at(seed: u32, idx: u32) -> f32 {
    let mantissa = (hash32(seed, idx) >> 9) as i32;
    (2.0f32 * (mantissa as f32) + 1.0f32) * 5.9604645e-8f32
}

/// Standard Gumbel(0,1) noise from a uniform `u` in `(0, 1)`: `-ln(-ln(u))`, the scalar form of
/// the graph composition the sampler suffix draws through (`poot_blocks::sampling::gumbel`; tier 2 against a
/// device `log`, ADR-0114).
pub fn gumbel_noise(u: f32) -> f32 {
    -(-u.ln()).ln()
}
