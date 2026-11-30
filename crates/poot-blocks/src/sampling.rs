//! The sampler suffix (card 551a, R472-007, deval.md section 8): the Gumbel-noise composition and
//! [`sample_head`], what a driver appends after a graph's raw logits.
//!
//! Everything a request can ask of its sampler runs in that suffix (POOT-1268): per-sequence token counts
//! and logit bias kept on the device, the repetition, presence and frequency penalties, a guided-decoding
//! mask, the draw, and the top-n logprobs of the adjusted distribution. All of it is composed from the
//! primitives below and the one [`OpKind::SampleToken`](poot_graph_ir::OpKind::SampleToken) draw, so it lowers on every backend without a
//! kernel of its own. The exact host sampler stays the reference the suffix is held to.

use std::num::NonZeroUsize;

use poot_graph_ir::error::Requirement;
use poot_graph_ir::op::{MASKED_LOGIT, SampleRule};
use poot_graph_ir::ops::last_axis;
use poot_graph_ir::{
    Builder, BuilderError, ElementwiseBinOp, ElementwiseUnOp, IndexRange, OwnedSlot, RedOp, Scalar,
    Slot, SlotKey, StateRole, TensorType, Traced,
};
use poot_tensor::DType;

/// Standard Gumbel(0,1) noise from a uniform `u` in `(0, 1)` (deval.md section 8.1): `-log(-log(u))`,
/// an ordinary composition of [`ElementwiseUnOp::Log`] and [`ElementwiseUnOp::Neg`] that `fuse` folds into the rest of the
/// sampler suffix's elementwise kernel. Device-versus-oracle agreement on this transform is tier 2
/// (ADR-0101): exact only when both sides are handed the identical `u`.
pub fn gumbel(b: &Builder, u: Traced) -> Result<Traced, BuilderError> {
    let neg_log_u = b.unary(ElementwiseUnOp::Neg, b.unary(ElementwiseUnOp::Log, u)?)?;
    b.unary(
        ElementwiseUnOp::Neg,
        b.unary(ElementwiseUnOp::Log, neg_log_u)?,
    )
}

/// How far a head adjusts the logits before the draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Adjust {
    /// The raw logits.
    None,
    /// The repetition, presence and frequency penalties and the logit bias, read from the per-sequence
    /// history the head keeps on the device ([`HISTORY_STATE`]).
    History,
    /// [`Adjust::History`] and a guided-decoding mask, a `[rows, vocab]` input the host builds each step.
    Guided,
}

/// What a sampler suffix computes besides the draw. One compiled head per distinct spec: a request whose
/// knobs a head covers runs it, a row that needs less binds the neutral value of each input. Ordered by the
/// draw, then the adjustment, then the alternatives: the cheapest head first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SampleSpec {
    /// The draw. A step mixing rows of different rules runs the widest one; a row's own knobs turn the
    /// truncations it does not use off.
    pub rule: SampleRule,
    /// What the head applies to the logits before the draw; any adjustment reads and updates the
    /// device-resident sequence history ([`HISTORY_STATE`]).
    pub adjust: Adjust,
    /// Top-n logprobs of the adjusted distribution beside the token (`Some(0)`: the drawn token's
    /// logprob only). The result is then the F32 record [`LogprobRecord`] describes.
    pub logprobs: Option<usize>,
}

impl SampleSpec {
    /// The plain draw of `rule`: no adjustment, no logprobs.
    pub const fn draw(rule: SampleRule) -> Self {
        Self {
            rule,
            adjust: Adjust::None,
            logprobs: None,
        }
    }

    /// The same head with the penalties and the logit bias applied.
    #[must_use]
    pub const fn adjusted(self) -> Self {
        Self {
            adjust: Adjust::History,
            ..self
        }
    }

    /// The same head with the penalties, the logit bias and a guided-decoding mask applied.
    #[must_use]
    pub const fn guided(self) -> Self {
        Self {
            adjust: Adjust::Guided,
            ..self
        }
    }

    /// The same head with top-`n` logprobs.
    #[must_use]
    pub const fn with_logprobs(self, n: usize) -> Self {
        Self {
            logprobs: Some(n),
            ..self
        }
    }
}

/// The name of the carried per-sequence history state an adjusted head declares: `[pool_rows,
/// HISTORY_CHANNELS, vocab]` F32, one channel per [`HistoryChannel`]. Every entry that declares it shares
/// one buffer, because the executor shares carried state by name and aval.
pub const HISTORY_STATE: &str = "sampler.history";

/// One per-token channel of a sequence's history row, in the row's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryChannel {
    /// Non-zero for a token of the prompt. The repetition penalty reads it beside the generated counts;
    /// the presence and frequency penalties do not (OpenAI penalizes generated tokens).
    Prompt,
    /// How many times the token was generated.
    Generated,
    /// The additive logit bias.
    Bias,
}

/// The channels of a history row.
pub const HISTORY_CHANNELS: usize = 3;

impl HistoryChannel {
    /// The channel's position in a history row.
    pub const fn index(self) -> usize {
        match self {
            Self::Prompt => 0,
            Self::Generated => 1,
            Self::Bias => 2,
        }
    }
}

/// The sampler suffix's per-step slot role: the inputs [`sample_head`] declares and the driver binds, told
/// apart by [`SamplerInput`]. The suffix is the only code that declares them, so the role is defined here
/// rather than registered by the IR.
pub const SAMPLER: OwnedSlot = OwnedSlot::new("sampler", false, admits_sampler_input);

fn admits_sampler_input(aval: &TensorType, tag: Option<&str>) -> Option<&'static str> {
    match tag.and_then(SamplerInput::from_tag) {
        Some(input) => (aval.dtype != input.dtype()).then(|| {
            if input.dtype() == DType::I32 {
                "an I32 tensor"
            } else {
                "an F32 tensor"
            }
        }),
        None => Some("one of the sampler inputs by tag"),
    }
}

/// One input of the sampler suffix: the typed form of the tag its [`SAMPLER`] slot carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerInput {
    /// Per-row I32 noise state for `RandomUniform`.
    Seed,
    /// The per-row F32 `[inv_temp, floor_offset, noise_scale]` table (plus `top_p` for
    /// [`SampleRule::GumbelTopKTopP`]).
    Params,
    /// The per-row I32 threshold of the two `TopK` rules.
    TopK,
    /// The `[rows, 3]` F32 `(repetition, presence, frequency)` penalty slot. The neutral row is `(1, 0, 0)`.
    Penalty,
    /// The `[rows, vocab]` F32 additive guided-decoding mask of an [`Adjust::Guided`] head: `0` for an allowed
    /// token, [`MASKED_LOGIT`] for an excluded one. The neutral row is all zeros.
    Mask,
    /// The `[rows]` I32 slot naming the history pool row each step row reads.
    HistoryRead,
}

impl SamplerInput {
    /// The tag the input's slot is told apart by.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Params => "params",
            Self::TopK => "top_k",
            Self::Penalty => "penalty",
            Self::Mask => "mask",
            Self::HistoryRead => "history_read",
        }
    }

    /// The input a tag names, `None` for a tag no sampler input has.
    pub fn from_tag(tag: &str) -> Option<Self> {
        [
            Self::Seed,
            Self::Params,
            Self::TopK,
            Self::Penalty,
            Self::Mask,
            Self::HistoryRead,
        ]
        .into_iter()
        .find(|input| input.tag() == tag)
    }

    /// The dtype the input is declared in.
    pub const fn dtype(self) -> DType {
        match self {
            Self::Seed | Self::TopK | Self::HistoryRead => DType::I32,
            Self::Params | Self::Penalty | Self::Mask => DType::F32,
        }
    }

    /// The key the input's slot is bound by.
    pub fn key(self) -> SlotKey {
        SlotKey::new(Slot::Owned(SAMPLER), Some(self.tag()))
    }

    /// The input a sampler slot key names, `None` for any other key.
    pub fn of(key: &SlotKey) -> Option<Self> {
        (key.role() == Slot::Owned(SAMPLER))
            .then(|| key.tag().and_then(Self::from_tag))
            .flatten()
    }

    /// Declare the input at `aval`.
    ///
    /// # Errors
    ///
    /// [`BuilderError::SlotType`] when `aval` is not the input's dtype.
    pub fn declare(self, b: &Builder, aval: TensorType) -> Result<Traced, BuilderError> {
        b.slot_named(Slot::Owned(SAMPLER), self.tag(), aval)
    }
}

/// Tag of the `[rows]` forward write map naming the history pool row each step row writes, `-1` for a
/// row whose draw is not kept (a prefill chunk, a masked row).
pub const HISTORY_WRITE_TAG: &str = "history_write";

/// The layout of the F32 record a head with logprobs publishes, per row:
/// `[token, non_finite_index, chosen_logprob, (alternative_token, alternative_logprob) x n]`.
/// Token ids and indices ride as exact F32 integers (a vocabulary is below 2^24, which the greedy pick
/// already requires). The alternatives are the `n` highest adjusted logits, most probable first, the
/// lower index first on a tie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogprobRecord {
    /// The alternatives per row.
    pub n: usize,
}

impl LogprobRecord {
    /// Columns before the alternatives: token, non-finite index, the drawn token's logprob.
    pub const HEADER: usize = 3;

    /// F32 words per row.
    pub const fn width(self) -> usize {
        Self::HEADER + 2 * self.n
    }
}

/// A finished sampler suffix (card 551a, R-551a-3/R-551a-4): the result, plus the [`SAMPLER`] inputs
/// this call declared (`None` for [`SampleRule::Greedy`], which reads only `logits`). A caller binds
/// `seed`/`params`/`top_k` by their [`SlotKey`] name (`"sampler.seed"`, `"sampler.params"`,
/// `"sampler.top_k"`); the driver wires that through its binder instead of exposing these fields.
pub struct SampleHead {
    /// The result: `[.., 2]` I32 `(token, non_finite)`, or the F32 [`LogprobRecord`] of a head with
    /// logprobs.
    pub out: Traced,
    /// The `sampler.seed` input; `None` for greedy sampling.
    pub seed: Option<Traced>,
    /// The `sampler.params` input; `None` for greedy sampling.
    pub params: Option<Traced>,
    /// The `sampler.top_k` input; only the two top-k rules declare it.
    pub top_k: Option<Traced>,
    /// The history state pair `(input, updated)` an adjusted head carries.
    pub history: Option<(Traced, Traced)>,
}

/// Append a sampling suffix after `logits` (`[rows, V]` F32 when the spec adjusts or records logprobs,
/// `[.., V]` otherwise): the graph suffix L7 asks for, so every backend samples the same way instead of a
/// per-backend fused entry point (R472-007). `spec.rule` selects the draw's operand set (see
/// [`SampleRule`]). `Greedy` needs nothing else. Every other rule declares one [`SAMPLER`] input per
/// tag it needs (R-551a-4: `seed` always, `params` always, `top_k` for the two `TopK` rules), builds the
/// `RandomUniform` noise over `logits`' shape from `seed`, and transforms it with [`gumbel`];
/// `sample_token` then maximizes `logits[i]*inv_temp + noise_scale*noise[i]` inside the kept set
/// (deval.md section 8.1).
///
/// An adjusted head (`spec.adjust`) first turns the raw logits into the adjusted ones the host sampler
/// draws from, in the host's order: the bias, the repetition penalty of the prompt's and the generated
/// tokens, the presence and frequency penalties of the generated ones, then the guided-decoding mask when
/// the head has one. A NaN or infinity in the raw row survives every step (the mask is added, never
/// selected), so the draw's non-finite flag still names it. The history pool `[pool_rows,
/// HISTORY_CHANNELS, V]` supplies the counts and the bias, and the head writes it back with the drawn
/// token added to the generated counts of the rows its write map names. `pool_rows` is required exactly
/// when the spec adjusts.
///
/// One call declares at most one occurrence of each tag, so a graph with more than one sampler suffix
/// (none does today) would need distinct tags - out of scope here.
pub fn sample_head(
    b: &Builder,
    logits: Traced,
    spec: SampleSpec,
    pool_rows: Option<NonZeroUsize>,
) -> Result<SampleHead, BuilderError> {
    let SampleSpec {
        rule,
        adjust,
        logprobs,
    } = spec;
    let mut shape = b.aval(logits)?.shape;
    // The adjustment and the logprobs are per step row: they take one position per row, `[rows, V]` or
    // the `[rows, 1, V]` a last-position decode step publishes.
    let logits = if adjust != Adjust::None || logprobs.is_some() {
        match *shape.as_slice() {
            [rows, 1, vocab] => {
                shape = vec![rows, vocab];
                b.reshape(logits, shape.clone())?
            }
            [_, _] => logits,
            _ => {
                return Err(BuilderError::Requirement {
                    operation: "sample_head",
                    requirement: Requirement::Rank {
                        expected: 2,
                        found: shape,
                    },
                });
            }
        }
    } else {
        logits
    };
    let rank = shape.len();
    let leading = shape[..rank - 1].to_vec();
    let vocab = last_axis("sample_head", &shape)?;

    let (z, history) = if adjust != Adjust::None {
        let pool_rows = pool_rows.ok_or(BuilderError::Requirement {
            operation: "sample_head",
            requirement: Requirement::AtLeastOne { what: "pool rows" },
        })?;
        let adjusted = adjust_logits(b, logits, pool_rows.get(), adjust == Adjust::Guided)?;
        (adjusted.logits, Some(adjusted))
    } else {
        (logits, None)
    };

    let mut seed = None;
    let mut params = None;
    let mut top_k = None;
    let token_pair = if matches!(rule, SampleRule::Greedy) {
        b.sample_token(rule, z, None, None, None)?
    } else {
        let seed_in =
            SamplerInput::Seed.declare(b, TensorType::new(leading.clone(), DType::I32))?;
        let mut params_shape = leading.clone();
        params_shape.push(rule.params_cols());
        let params_in =
            SamplerInput::Params.declare(b, TensorType::new(params_shape, DType::F32))?;
        let top_k_in = if rule.has_top_k() {
            Some(SamplerInput::TopK.declare(b, TensorType::new(leading.clone(), DType::I32))?)
        } else {
            None
        };
        let u = b.random_uniform(seed_in, vocab)?; // [leading.., vocab] == logits' shape
        let noise = gumbel(b, u)?;
        seed = Some(seed_in);
        params = Some(params_in);
        top_k = top_k_in;
        b.sample_token(rule, z, Some(noise), Some(params_in), top_k_in)?
    };

    let history = match history {
        Some(adjusted) => Some(adjusted.carry(b, token_pair)?),
        None => None,
    };
    let out = match logprobs {
        None => token_pair,
        Some(n) => logprob_record(b, z, token_pair, params, n)?,
    };
    Ok(SampleHead {
        out,
        seed,
        params,
        top_k,
        history,
    })
}

/// The inputs and intermediates of an adjusted head between the adjustment and the history update.
struct Adjusted {
    logits: Traced,
    pool: Traced,
    prompt: Traced,
    generated: Traced,
    bias: Traced,
    write: Traced,
}

/// The adjusted logits of an adjusted head, in the host sampler's order (`Sampler::adjust`, then the
/// guided mask): `x = raw + bias`; for a token of the prompt or one generated, `x` divided by the
/// repetition penalty when positive and multiplied when not; then minus the presence penalty for a
/// generated token and the frequency penalty times its generated count; finally plus the mask. A row with
/// neutral inputs (`(1, 0, 0)`, a zero bias row, a zero mask) is its raw logits exactly.
fn adjust_logits(
    b: &Builder,
    raw: Traced,
    pool_rows: usize,
    guided: bool,
) -> Result<Adjusted, BuilderError> {
    let shape = b.aval(raw)?.shape;
    let (rows, vocab) = (shape[0], shape[1]);
    let pool = b.state_input(
        HISTORY_STATE,
        TensorType::new(vec![pool_rows, HISTORY_CHANNELS, vocab], DType::F32),
        StateRole::Sampler,
    )?;
    let read = b.slot_named_ranged(
        Slot::Owned(SAMPLER),
        SamplerInput::HistoryRead.tag(),
        TensorType::new(vec![rows], DType::I32),
        IndexRange::below(pool_rows).expect("a pool has rows"),
    )?;
    let write = b.write_map(HISTORY_WRITE_TAG, rows, pool_rows)?;
    let penalty = SamplerInput::Penalty.declare(b, TensorType::new(vec![rows, 3], DType::F32))?;
    let mask = if guided {
        Some(SamplerInput::Mask.declare(b, TensorType::new(vec![rows, vocab], DType::F32))?)
    } else {
        None
    };

    let history = b.gather(pool, 0, read)?; // [rows, HISTORY_CHANNELS, vocab]
    let channel = |channel: HistoryChannel| -> Result<Traced, BuilderError> {
        let index = channel.index();
        b.reshape(b.slice(history, 1, index, index + 1)?, vec![rows, vocab])
    };
    let prompt = channel(HistoryChannel::Prompt)?;
    let generated = channel(HistoryChannel::Generated)?;
    let bias = channel(HistoryChannel::Bias)?;
    let column = |index: usize| -> Result<Traced, BuilderError> {
        b.broadcast(b.slice(penalty, 1, index, index + 1)?, vec![rows, vocab])
    };
    let (repetition, presence, frequency) = (column(0)?, column(1)?, column(2)?);

    let biased = b.binary(ElementwiseBinOp::Add, raw, bias)?;
    // 1.0 / 0.0: in the prompt or generated, and generated.
    let occurrences = b.binary(ElementwiseBinOp::Add, prompt, generated)?;
    let seen = b.binary_scalar(ElementwiseBinOp::Ge, occurrences, Scalar::F32(1.0))?;
    let produced = b.binary_scalar(ElementwiseBinOp::Ge, generated, Scalar::F32(1.0))?;
    let positive = b.binary_scalar(ElementwiseBinOp::Ge, biased, Scalar::F32(0.0))?;
    let penalized = blend(
        b,
        positive,
        b.binary(ElementwiseBinOp::Div, biased, repetition)?,
        b.binary(ElementwiseBinOp::Mul, biased, repetition)?,
    )?;
    let repeated = blend(b, seen, penalized, biased)?;
    let presented = b.binary(
        ElementwiseBinOp::Sub,
        repeated,
        b.binary(ElementwiseBinOp::Mul, presence, produced)?,
    )?;
    let counted = b.binary(
        ElementwiseBinOp::Sub,
        presented,
        b.binary(ElementwiseBinOp::Mul, frequency, generated)?,
    )?;
    let logits = match mask {
        Some(mask) => b.binary(ElementwiseBinOp::Add, counted, mask)?,
        None => counted,
    };
    Ok(Adjusted {
        logits,
        pool,
        prompt,
        generated,
        bias,
        write,
    })
}

impl Adjusted {
    /// Add the drawn token (`token_pair[.., 0]`) to the generated counts of the rows the write map names
    /// and carry the pool: the prompt and bias channels pass through, every other pool row is untouched.
    fn carry(self, b: &Builder, token_pair: Traced) -> Result<(Traced, Traced), BuilderError> {
        let shape = b.aval(self.generated)?.shape;
        let (rows, vocab) = (shape[0], shape[1]);
        let token = b.cast(
            b.reshape(b.slice(token_pair, 1, 0, 1)?, vec![rows, 1])?,
            DType::F32,
        )?;
        let hit = one_hot(b, token, vocab)?;
        let generated = b.binary(ElementwiseBinOp::Add, self.generated, hit)?;
        let as_channel = |value: Traced| b.reshape(value, vec![rows, 1, vocab]);
        // In `HistoryChannel` order.
        let next = b.concat(
            1,
            &[
                as_channel(self.prompt)?,
                as_channel(generated)?,
                as_channel(self.bias)?,
            ],
        )?;
        let updated = b.scatter_update(self.pool, next, self.write)?;
        Ok((self.pool, updated))
    }
}

/// `flag * if_true + (1 - flag) * if_false` for an exact `1.0` / `0.0` `flag` (a [`ElementwiseBinOp::Ge`] result): the
/// F32 select. An operand of the branch `flag` rejects must be finite or the product is NaN, which only
/// ever happens in a row that already carries a non-finite raw logit, and that row's fault is reported
/// from the raw value. (A float-to-integer cast has no lowering, so `Select`'s integer condition is not
/// reachable from a float comparison.)
fn blend(
    b: &Builder,
    flag: Traced,
    if_true: Traced,
    if_false: Traced,
) -> Result<Traced, BuilderError> {
    let complement = b.binary_scalar(
        ElementwiseBinOp::Add,
        b.binary_scalar(ElementwiseBinOp::Mul, flag, Scalar::F32(-1.0))?,
        Scalar::F32(1.0),
    )?;
    b.binary(
        ElementwiseBinOp::Add,
        b.binary(ElementwiseBinOp::Mul, flag, if_true)?,
        b.binary(ElementwiseBinOp::Mul, complement, if_false)?,
    )
}

/// `[rows, vocab]` F32 with `1.0` at each row's `token` (`[rows, 1]` F32, an exact integer) and `0.0`
/// elsewhere.
fn one_hot(b: &Builder, token: Traced, vocab: usize) -> Result<Traced, BuilderError> {
    let rows = b.aval(token)?.shape[0];
    let index = b.broadcast(
        b.reshape(b.iota(vocab)?, vec![1, vocab])?,
        vec![rows, vocab],
    )?;
    let token = b.broadcast(token, vec![rows, vocab])?;
    b.binary(
        ElementwiseBinOp::Mul,
        b.binary(ElementwiseBinOp::Ge, index, token)?,
        b.binary(ElementwiseBinOp::Ge, token, index)?,
    )
}

/// A `[rows, vocab]` F32 tensor of `value`.
fn splat(b: &Builder, value: f32, rows: usize, vocab: usize) -> Result<Traced, BuilderError> {
    let zero = b.binary_scalar(ElementwiseBinOp::Mul, b.iota(vocab)?, Scalar::F32(0.0))?;
    let filled = b.binary_scalar(ElementwiseBinOp::Add, zero, Scalar::F32(value))?;
    b.broadcast(b.reshape(filled, vec![1, vocab])?, vec![rows, vocab])
}

/// The F32 [`LogprobRecord`] of `n` alternatives over the adjusted logits `z` (`[rows, V]`), after the
/// draw `token_pair`. The logprob of token `i` is the natural-log softmax of `z` at the draw's
/// temperature: `(z[i] - max) * inv_temp - ln(sum exp((z - max) * inv_temp))`, `inv_temp` the row's
/// `params` column 0 (1 for a greedy suffix, whose host reference reports temperature 1). The
/// alternatives are `n` greedy picks of the not yet taken logits, so the order is the greedy rule's:
/// largest first, the lower index on a tie.
fn logprob_record(
    b: &Builder,
    z: Traced,
    token_pair: Traced,
    params: Option<Traced>,
    n: usize,
) -> Result<Traced, BuilderError> {
    let shape = b.aval(z)?.shape;
    let (rows, vocab) = (shape[0], shape[1]);
    let max = b.reduce(RedOp::Max, z, 1, true)?;
    let centered = b.binary(
        ElementwiseBinOp::Sub,
        z,
        b.broadcast(max, vec![rows, vocab])?,
    )?;
    let scaled = match params {
        Some(params) => b.binary(
            ElementwiseBinOp::Mul,
            centered,
            b.broadcast(b.slice(params, 1, 0, 1)?, vec![rows, vocab])?,
        )?,
        None => centered,
    };
    let lse = b.unary(
        ElementwiseUnOp::Log,
        b.reduce(RedOp::Sum, b.unary(ElementwiseUnOp::Exp, scaled)?, 1, true)?,
    )?;
    // A masked token's logprob is below the finite range: clamp it so the one-hot sum below is finite.
    let logprob = b.binary_scalar(
        ElementwiseBinOp::Max,
        b.binary(
            ElementwiseBinOp::Sub,
            scaled,
            b.broadcast(lse, vec![rows, vocab])?,
        )?,
        Scalar::F32(f32::MIN),
    )?;
    let at = |token: Traced| -> Result<Traced, BuilderError> {
        // `token` is `[rows, 1]` F32.
        b.reduce(
            RedOp::Sum,
            b.binary(ElementwiseBinOp::Mul, logprob, one_hot(b, token, vocab)?)?,
            1,
            true,
        )
    };
    let column =
        |value: Traced| -> Result<Traced, BuilderError> { b.reshape(value, vec![rows, 1]) };
    let drawn = b.cast(b.slice(token_pair, 1, 0, 1)?, DType::F32)?;
    let flag = b.cast(b.slice(token_pair, 1, 1, 2)?, DType::F32)?;

    let mut parts = vec![drawn, flag, at(drawn)?];
    let masked = splat(b, MASKED_LOGIT, rows, vocab)?;
    let mut remaining = z;
    for _ in 0..n {
        let top = b.sample_token(SampleRule::Greedy, remaining, None, None, None)?;
        let top = b.cast(b.slice(top, 1, 0, 1)?, DType::F32)?;
        parts.push(top);
        parts.push(at(top)?);
        remaining = blend(b, one_hot(b, top, vocab)?, masked, remaining)?;
    }
    let parts = parts
        .into_iter()
        .map(column)
        .collect::<Result<Vec<_>, _>>()?;
    b.concat(1, &parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sampler input is told apart by tag: an unknown tag is refused as "not a sampler input" at any dtype,
    /// which is a different refusal from a known tag at the wrong dtype.
    ///
    /// Mutation: make the unknown-tag arm of `SlotKey::admits` accept (`None`); the unknown-tag rows go red.
    #[test]
    fn an_unknown_sampler_tag_is_refused_apart_from_a_wrong_dtype() {
        let unknown = SlotKey::new(Slot::Owned(SAMPLER), Some("bogus"));
        let wrong_dtype = SlotKey::new(Slot::Owned(SAMPLER), Some("seed"));
        let untagged = SlotKey::new(Slot::Owned(SAMPLER), None);
        for aval in [
            TensorType::f32(vec![2]),
            TensorType::new(vec![2], DType::I32),
        ] {
            for key in [&unknown, &untagged] {
                let error = key.admits(&aval).expect_err("not a sampler input");
                assert_eq!(
                    error.expected, "one of the sampler inputs by tag",
                    "{key} {aval}"
                );
                assert_eq!(error.actual, aval);
            }
        }
        let error = wrong_dtype
            .admits(&TensorType::f32(vec![2]))
            .expect_err("seed is I32");
        assert_eq!(error.expected, "an I32 tensor");
        assert_eq!(error.tag.as_deref(), Some("seed"));
        assert!(
            wrong_dtype
                .admits(&TensorType::new(vec![2], DType::I32))
                .is_ok()
        );
        let b = Builder::for_tests();
        assert!(matches!(
            b.slot_named(Slot::Owned(SAMPLER), "bogus", TensorType::f32(vec![2])),
            Err(BuilderError::SlotType(e)) if e.expected == "one of the sampler inputs by tag"
        ));
    }
}
