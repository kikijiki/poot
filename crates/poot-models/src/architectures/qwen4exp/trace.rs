//! Qwen4Exp's body: one function over a step, for a prompt, a chunk and one token alike.
//!
//! ```text
//! x = widen(embed(tokens))                                   // `streams` copies of the hidden state
//! for each layer:
//!     x += ple(x)                                            // the layers `ple_layer_ids` names
//!     x  = inject(x, mixer(input(x)))                        // GDN, or QSA attention
//!     x  = inject(x, moe(input(x)))
//! logits = head(collapse(x))
//! ```
//!
//! Every block calls its shared component: `components::gdn`, `components::attention` under the
//! QSA mask ([`qsa_select`](super::qsa::qsa_select)), `components::moe` and `components::ple`; the
//! gated residual around them is the family's own ([`gated_residual`](super::gated_residual)).

use poot_graph_ir::{Builder, ElementwiseBinOp, Traced};
use poot_weights::{HyperSite, MtpRole, WeightId, WeightMap, WeightRole};

use super::LayerKind;
use super::config::{Layout, Qwen4ExpParams};
use super::gated_residual::{self, HyperWeights};
use super::qsa::{QsaWeights, qsa_select};
use crate::components::attention::{AttentionWeights, attention_selecting};
use crate::components::embed::Embedding;
use crate::components::gdn::{GdnWeights, gdn};
use crate::components::head::Head;
use crate::components::linear::{Weight, WeightError, linear};
use crate::components::moe::{self, MoeWeights};
use crate::components::norm::norm;
use crate::components::ple::{PleParams, PleWeights, grouped_norm, ple};
use crate::components::standard::Step;
use crate::model::{LogitRows, TraceError, WiringError};

/// A full-attention layer's mixer: the gated GQA attention and the indexer that narrows it.
#[derive(Debug)]
struct Full {
    attention: AttentionWeights,
    qsa: QsaWeights,
}

#[derive(Debug)]
enum Mixer {
    Gdn(Box<GdnWeights>),
    Full(Box<Full>),
}

#[derive(Debug)]
struct Layer {
    ple: Option<PleWeights>,
    attn_gate: HyperWeights,
    mlp_gate: HyperWeights,
    mixer: Mixer,
    moe: MoeWeights,
}

/// How the MTP block fuses the normed token embedding and each stream's normed trunk residual:
/// one concatenated `[width, 2 * width]` weight (GGUF `nextn.eh_proj`), or two `[width, width]`
/// projections added together (HF `mtp.fc_embedding` and `mtp.fc_hidden`).
#[derive(Debug)]
enum EhProj {
    Fused(Weight),
    Split { embed: Weight, hidden: Weight },
}

/// The single QSA multi-token-prediction block after the trunk.
#[derive(Debug)]
struct MtpWeights {
    index: usize,
    enorm: Weight,
    hnorm: Weight,
    eh_proj: EhProj,
    layer: Layer,
    collapse: HyperWeights,
}

/// Every weight the body reads, shape-checked against the config.
#[derive(Debug)]
pub(super) struct Weights {
    embed: Embedding,
    head: Head,
    collapse: HyperWeights,
    layers: Vec<Layer>,
    mtp: Option<MtpWeights>,
}

impl Weights {
    pub(super) fn new(map: &WeightMap, p: &Qwen4ExpParams) -> Result<Self, WeightError> {
        let gate = |site: HyperSite, layer: Option<usize>, inject: bool| {
            HyperWeights::new(
                map,
                |role| {
                    let role = WeightRole::Hyper(site, role);
                    match layer {
                        Some(l) => WeightId::layer(l, role),
                        None => WeightId::model(role),
                    }
                },
                &p.hyper,
                inject,
            )
        };
        let build_layer = |l: usize, kind: LayerKind, ple_params: Option<&PleParams>| {
            let mixer = match kind {
                LayerKind::LinearAttention => {
                    Mixer::Gdn(Box::new(GdnWeights::new(map, l, p.width, &p.gdn)?))
                }
                LayerKind::FullAttention => Mixer::Full(Box::new(Full {
                    attention: AttentionWeights::new(map, l, p.width, &p.attention)?,
                    qsa: QsaWeights::new(map, l, p.width, &p.qsa)?,
                })),
            };
            Ok::<_, WeightError>(Layer {
                ple: ple_params
                    .map(|ple| PleWeights::new(map, l, ple))
                    .transpose()?,
                attn_gate: gate(HyperSite::Attn, Some(l), true)?,
                mlp_gate: gate(HyperSite::Mlp, Some(l), true)?,
                mixer,
                moe: MoeWeights::new(map, l, &p.moe)?,
            })
        };
        let layers = p
            .kinds
            .iter()
            .enumerate()
            .map(|(l, &kind)| build_layer(l, kind, p.ple[l].as_ref()))
            .collect::<Result<Vec<_>, WeightError>>()?;
        let mtp = p
            .mtp
            .then(|| {
                let l = p.kinds.len();
                let w = |role, shape: &[usize]| {
                    Weight::new(map, WeightId::layer(l, WeightRole::Mtp(role)), shape)
                };
                let eh_proj = match p.layout {
                    Layout::Gguf => EhProj::Fused(w(MtpRole::EhProj, &[p.width, 2 * p.width])?),
                    Layout::Hf => EhProj::Split {
                        embed: w(MtpRole::FcEmbed, &[p.width, p.width])?,
                        hidden: w(MtpRole::FcHidden, &[p.width, p.width])?,
                    },
                };
                Ok::<_, WeightError>(MtpWeights {
                    index: l,
                    enorm: w(MtpRole::ENorm, &[p.width])?,
                    hnorm: w(MtpRole::HNorm, &[p.hyper.stream_width()])?,
                    eh_proj,
                    layer: build_layer(l, LayerKind::FullAttention, None)?,
                    collapse: gate(HyperSite::Final, Some(l), false)?,
                })
            })
            .transpose()?;
        Ok(Self {
            embed: Embedding::new(map, p.vocab, p.width)?,
            head: Head::new(map, p.vocab, p.width)?,
            collapse: gate(HyperSite::Final, None, false)?,
            layers,
            mtp,
        })
    }

    pub(super) fn has_draft(&self) -> bool {
        self.mtp.is_some()
    }
}

fn trace_layer(
    b: &Builder,
    step: &Step,
    l: usize,
    mut x: Traced,
    layer: &Layer,
    ple_params: Option<&PleParams>,
    p: &Qwen4ExpParams,
) -> Result<Traced, TraceError> {
    let hyper = &p.hyper;
    let _scope = b.layer_scope(l);
    // The PLE reads the raw multi-stream state, before the layer's first gate.
    if let (Some(weights), Some(params)) = (&layer.ple, ple_params) {
        x = b.binary(
            ElementwiseBinOp::Add,
            x,
            ple(b, step, l, x, weights, params)?,
        )?;
    }
    let (input, weights) = gated_residual::input(b, x, &layer.attn_gate, hyper)?;
    let mixed = match &layer.mixer {
        Mixer::Gdn(gdn_weights) => gdn(b, step, l, input, gdn_weights, &p.gdn)?,
        Mixer::Full(full) => {
            attention_selecting(b, step, l, input, &full.attention, &p.attention, &|b| {
                qsa_select(b, step, l, input, &full.qsa, &p.qsa)
            })?
        }
    };
    x = gated_residual::inject(b, x, mixed, weights)?;
    let (input, weights) = gated_residual::input(b, x, &layer.mlp_gate, hyper)?;
    let routed = moe::moe(b, step, l, input, None, &layer.moe, &p.moe)?;
    gated_residual::inject(b, x, routed, weights)
}

/// The step's logits: `[rows, tokens, vocab]`, or the last token's under [`LogitRows::Last`].
/// When the step requests a hidden-state carry, the pre-collapse multi-stream residual `[rows,
/// tokens, streams * width]` is carried for the MTP `draft` program.
pub(super) fn trace_step(
    b: &Builder,
    step: &Step,
    w: &Weights,
    p: &Qwen4ExpParams,
) -> Result<Traced, TraceError> {
    let hyper = &p.hyper;
    let mut emb = w.embed.embed(b, step.tokens())?;
    if let Some(embeds) = step.embeds() {
        emb = embeds.scatter(b, emb)?;
    }
    let mut x = hyper.widen(b, emb)?;
    for (l, layer) in w.layers.iter().enumerate() {
        x = trace_layer(b, step, l, x, layer, p.ple[l].as_ref(), p)?;
    }
    step.carry_hidden(b, x)?;
    let tokens = step.shape().tokens.get();
    if step.shape().logits == LogitRows::Last && tokens > 1 {
        x = b.slice(x, 1, tokens - 1, tokens)?;
    }
    w.head
        .logits(b, gated_residual::collapse(b, x, &w.collapse, hyper)?)
}

/// The MTP `draft` program's logits (`None` when the checkpoint stores no MTP block).
///
/// Matches `llama.cpp`'s `llama_model_qwen4exp::graph_mtp`: each Hyper-Connection stream `s`
/// normalizes its own `width` slice of the carried multi-stream residual (`hnorm`), fuses it with
/// the normalized next-token embedding (`enorm`) through `eh_proj`, runs one QSA + MoE block,
/// recycles the block's multi-stream residual into column 0 of the carry for chained draft steps,
/// collapses the streams through `gated_residual::collapse` and projects through the shared output head.
pub(super) fn trace_mtp(
    b: &Builder,
    step: &Step,
    w: &Weights,
    p: &Qwen4ExpParams,
) -> Result<Option<Traced>, TraceError> {
    let Some(mtp) = &w.mtp else {
        return Ok(None);
    };
    let shape = step.shape();
    let (rows, tokens) = (shape.rows.get(), shape.tokens.get());
    let (width, streams, stream_width) = (p.width, p.hyper.streams(), p.hyper.stream_width());
    let norm_params = p.hyper.norm();
    let carry = step
        .hidden_carry(b, stream_width)?
        .ok_or(TraceError::Wiring(WiringError::MissingHiddenCarry))?;
    let hidden = step.carried_hidden(b, &carry)?;
    let h_norm = grouped_norm(b, hidden, &mtp.hnorm, streams, norm_params)?;
    let e_norm = norm(b, w.embed.embed(b, step.tokens())?, &mtp.enorm, norm_params)?;
    let x = match &mtp.eh_proj {
        EhProj::Fused(eh_proj) => {
            let e_wide = b.broadcast(
                b.reshape(e_norm, vec![rows, tokens, 1, width])?,
                vec![rows, tokens, streams, width],
            )?;
            let h_grouped = b.reshape(h_norm, vec![rows, tokens, streams, width])?;
            let joined = b.reshape(
                b.concat(3, &[e_wide, h_grouped])?,
                vec![rows, tokens * streams, 2 * width],
            )?;
            b.reshape(
                linear(b, joined, eh_proj, None)?,
                vec![rows, tokens, stream_width],
            )?
        }
        EhProj::Split { embed, hidden } => {
            let e_proj = p.hyper.widen(b, linear(b, e_norm, embed, None)?)?;
            let h_proj = b.reshape(
                linear(
                    b,
                    b.reshape(h_norm, vec![rows, tokens * streams, width])?,
                    hidden,
                    None,
                )?,
                vec![rows, tokens, stream_width],
            )?;
            b.binary(ElementwiseBinOp::Add, e_proj, h_proj)?
        }
    };
    let mut x = trace_layer(b, step, mtp.index, x, &mtp.layer, None, p)?;
    step.carry_last_hidden(b, &carry, x)?;
    if shape.logits == LogitRows::Last && tokens > 1 {
        x = b.slice(x, 1, tokens - 1, tokens)?;
    }
    let collapsed = gated_residual::collapse(b, x, &mtp.collapse, &p.hyper)?;
    Ok(Some(w.head.logits(b, collapsed)?))
}
