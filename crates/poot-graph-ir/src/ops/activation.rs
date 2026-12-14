use super::{Builder, BuilderError, ElementwiseBinOp, ElementwiseUnOp, Scalar, Traced};

/// Softplus: `ln(1 + exp(x))`, the positive activation Mamba applies to its timestep
/// (`Delta = softplus(dt_proj + dt_bias)`). Overflows in `exp` for very large `x`; Mamba's
/// pre-activation is small.
pub fn softplus(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let e = b.unary(ElementwiseUnOp::Exp, x)?;
    let one_plus = b.binary_scalar(ElementwiseBinOp::Add, e, Scalar::F32(1.0))?;
    b.unary(ElementwiseUnOp::Log, one_plus)
}

/// ReLU: `max(x, 0)`, as `ElementwiseBinOp::Max` against the scalar literal `0.0` (one op instead of
/// `x * ge(x,0)`). Used by DeepSeek-V3.2's Lightning Indexer score (`crate::deepseek32`, arXiv
/// 2512.02556 eq. 1: `I_t,s = sum_j w_j * ReLU(q_j . k_s)`). Pure primitive composition.
pub fn relu(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    b.binary_scalar(ElementwiseBinOp::Max, x, Scalar::F32(0.0))
}

/// Sigmoid: `1 / (1 + exp(-x))` - elementwise logistic function. Used as a gate (Qwen3-Next shared-expert
/// gate, gated attention output) and as a smooth non-linearity. Pure primitive composition (neg, exp, add,
/// recip); no new IR op needed.
pub fn sigmoid(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let neg_x = b.unary(ElementwiseUnOp::Neg, x)?;
    let e = b.unary(ElementwiseUnOp::Exp, neg_x)?;
    let one_plus = b.binary_scalar(ElementwiseBinOp::Add, e, Scalar::F32(1.0))?;
    b.unary(ElementwiseUnOp::Recip, one_plus)
}

/// Hyperbolic tangent: the [`ElementwiseUnOp::Tanh`] primitive.
pub fn tanh(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    b.unary(ElementwiseUnOp::Tanh, x)
}

/// Logit softcapping (Gemma2 / Grok): `softcap(x, c) = c * tanh(x / c)`, a smooth clamp of each logit
/// into `(-c, c)`. Applied to the attention scores (before softmax) and the final output logits
/// (before sampling). Composition over [`tanh`]; no new IR primitive. As `c -> inf` it approaches the
/// identity, so a large cap is a no-op on modest logits.
pub fn softcap(b: &Builder, x: Traced, cap: f32) -> Result<Traced, BuilderError> {
    let scaled = b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(1.0 / cap))?; // x / c
    let t = tanh(b, scaled)?;
    b.binary_scalar(ElementwiseBinOp::Mul, t, Scalar::F32(cap)) // c * tanh(x / c)
}

/// SiLU / swish: `x / (1 + exp(-x))`. Written as the single division rather than `x * sigmoid(x)`
/// (which rounds twice); this is the form every device fuses and the oracle's historical bits.
pub fn silu(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let e = b.unary(ElementwiseUnOp::Exp, b.unary(ElementwiseUnOp::Neg, x)?)?;
    let den = b.binary_scalar(ElementwiseBinOp::Add, e, Scalar::F32(1.0))?;
    b.binary(ElementwiseBinOp::Div, x, den)
}

/// GELU, tanh approximation (`gelu_pytorch_tanh`): `0.5 * x * (1 + tanh(z))` with
/// `z = sqrt(2/pi) * (x + 0.044715 * x^3)`, written in its sigmoid form `x / (1 + exp(-2z))` (the same
/// value, one rounding fewer than going through [`tanh`]). The cube keeps the oracle's association,
/// `((0.044715 * x) * x) * x`.
pub fn gelu(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let cubic = b.binary(
        ElementwiseBinOp::Mul,
        b.binary(
            ElementwiseBinOp::Mul,
            b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.044715))?,
            x,
        )?,
        x,
    )?;
    let z = b.binary_scalar(
        ElementwiseBinOp::Mul,
        b.binary(ElementwiseBinOp::Add, x, cubic)?,
        Scalar::F32(c),
    )?;
    let e = b.unary(
        ElementwiseUnOp::Exp,
        b.binary_scalar(ElementwiseBinOp::Mul, z, Scalar::F32(-2.0))?,
    )?;
    let den = b.binary_scalar(ElementwiseBinOp::Add, e, Scalar::F32(1.0))?;
    b.binary(ElementwiseBinOp::Div, x, den)
}

/// GELU, exact erf form (HF `hidden_act: "gelu"`): `0.5 * x * (1 + erf(x / sqrt(2)))` over the
/// [`ElementwiseUnOp::Erf`] primitive.
pub fn gelu_erf(b: &Builder, x: Traced) -> Result<Traced, BuilderError> {
    let erf = b.unary(
        ElementwiseUnOp::Erf,
        b.binary_scalar(
            ElementwiseBinOp::Mul,
            x,
            Scalar::F32(std::f32::consts::FRAC_1_SQRT_2),
        )?,
    )?;
    let one_plus = b.binary_scalar(ElementwiseBinOp::Add, erf, Scalar::F32(1.0))?;
    b.binary(
        ElementwiseBinOp::Mul,
        b.binary_scalar(ElementwiseBinOp::Mul, x, Scalar::F32(0.5))?,
        one_plus,
    )
}

/// SwiGLU activation: `silu(gate) * up` (the matmuls are the caller's; this is the pointwise core).
pub fn swiglu(b: &Builder, gate: Traced, up: Traced) -> Result<Traced, BuilderError> {
    let g = silu(b, gate)?;
    b.binary(ElementwiseBinOp::Mul, g, up)
}

/// GeGLU activation: `gelu(gate) * up` (Gemma's MLP core; the gelu-tanh approximation). Same shape as
/// [`swiglu`] with gelu in place of silu.
pub fn geglu(b: &Builder, gate: Traced, up: Traced) -> Result<Traced, BuilderError> {
    let g = gelu(b, gate)?;
    b.binary(ElementwiseBinOp::Mul, g, up)
}
