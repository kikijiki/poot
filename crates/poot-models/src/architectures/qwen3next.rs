//! Qwen3-Next (HF `qwen3_next`; GGUF `qwen3next` and `qwen35moe`) behind [`Model`]: a hybrid stack
//! whose mixer is a Gated DeltaNet linear-attention layer ([`gdn`]) on most layers and gated full
//! attention (`components::attention` with the output gate) on every `full_attention_interval`-th,
//! each followed by the same routed mixture of experts with a sigmoid-gated shared expert ([`moe`]).
//!
//! The body is `standard_stack` over `standard_layer`: `x += mixer(norm(x)); x += moe(norm(x))`. The
//! step carries the attention layers' KV caches and, for each GDN layer, its conv window and its
//! state matrices, so a prompt prefilled in chunks continues exactly where the previous chunk stopped
//! and one token is a decode step.
//!
//! The checkpoint formats spell the layer differently (see `components::gdn_names`): an HF checkpoint
//! stores the fused `in_proj_qkvz`/`in_proj_ba`, `A_log`, value heads grouped by key head and
//! zero-centered norms (`1 + w`); a `qwen3next` GGUF keeps grouped value heads and grouped `ssm_ba`
//! (with either split `attn_qkv` + `attn_gate` or legacy `ssm_in`), `ssm_a` already negative and
//! norms with the one folded in; a `qwen35moe` GGUF stores one projection per quantity with tiled
//! value heads. All build the same graph.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_graph_ir::{Builder, Graph};
use poot_quant::weights::WeightStore;
use poot_weights::{AttnRole, ExpertProj, NormRole, WeightMap, WeightRole};

use crate::components::attention::{AttentionParams, AttentionWeights, QkNorm, attention};
use crate::components::dims::{ConfigField, DenseDims, DenseSpec, Fields, dense_keys};
use crate::components::gdn::{GdnParams, GdnWeights, gdn};
use crate::components::gdn_names::{GdnTable, nextn_field, trunk_layers};
use crate::components::linear::WeightError;
use crate::components::moe::{self, MoeParams, MoeWeights};
use crate::components::norm::NormParams;
use crate::components::router::RouterKind;
use crate::components::standard::{
    BlockInput, LayerNorms, LayerParams, StackParams, StackWeights, Step, decoder_program,
    standard_layer, standard_stack,
};
use crate::io::{ModelSchema, StateSpec};
use crate::model::{ConfigReason, FamilyKey, Model, ModelConfig, ModelError, StepSpec, TraceError};
use crate::names::{ExpertNames, MoeNames, SharedNames, TensorRows, linear_key, map_moe_layer};
use crate::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};

/// Qwen3-Next's [`FamilyKey`].
pub(crate) const FAMILY: FamilyKey = FamilyKey::new("qwen3next");

pub(crate) const ENTRY: FamilyEntry = FamilyEntry {
    family: FAMILY,
    keys: &[
        (ConfigSource::HfModelType, "qwen3_next"),
        (ConfigSource::GgufArchitecture, "qwen35moe"),
        (ConfigSource::GgufArchitecture, "qwen3next"),
    ],
    build,
};

/// Config keys for one GGUF architecture prefix (`qwen35moe.*` or `qwen3next.*`) paired with HF's
/// `Qwen3NextConfig` keys and defaults. The class declares no `eos_token_id`: a checkpoint names it.
/// A GGUF must name its RoPE base (`gguf_theta: None`).
#[derive(Clone, Copy)]
struct Keys {
    spec: DenseSpec,
    expert_inter: ConfigField,
    shared_inter: ConfigField,
    experts: ConfigField,
    top_k: ConfigField,
    norm_topk_prob: ConfigField,
    key_heads: ConfigField,
    value_heads: ConfigField,
    key_head_dim: ConfigField,
    conv_kernel: ConfigField,
    inner_size: ConfigField,
    interval: ConfigField,
    recurrent_layers: &'static str,
    rotary_dim: ConfigField,
    nextn_layers: ConfigField,
}

macro_rules! qwen3next_keys {
    ($arch:literal) => {
        Keys {
            spec: DenseSpec {
                family: FAMILY,
                gguf: dense_keys!($arch),
                hf_theta: 10_000.0,
                gguf_theta: None,
                eps: 1e-6,
                eos: None,
            },
            expert_inter: ConfigField::new(
                "moe_intermediate_size",
                concat!($arch, ".expert_feed_forward_length"),
            ),
            shared_inter: ConfigField::new(
                "shared_expert_intermediate_size",
                concat!($arch, ".expert_shared_feed_forward_length"),
            ),
            experts: ConfigField::new("num_experts", concat!($arch, ".expert_count")),
            top_k: ConfigField::new("num_experts_per_tok", concat!($arch, ".expert_used_count")),
            norm_topk_prob: ConfigField::new(
                "norm_topk_prob",
                concat!($arch, ".expert_weights_norm"),
            ),
            key_heads: ConfigField::new("linear_num_key_heads", concat!($arch, ".ssm.group_count")),
            value_heads: ConfigField::new(
                "linear_num_value_heads",
                concat!($arch, ".ssm.time_step_rank"),
            ),
            key_head_dim: ConfigField::new(
                "linear_key_head_dim",
                concat!($arch, ".ssm.state_size"),
            ),
            conv_kernel: ConfigField::new(
                "linear_conv_kernel_dim",
                concat!($arch, ".ssm.conv_kernel"),
            ),
            inner_size: ConfigField::new("", concat!($arch, ".ssm.inner_size")),
            interval: ConfigField::new(
                "full_attention_interval",
                concat!($arch, ".full_attention_interval"),
            ),
            recurrent_layers: concat!($arch, ".attention.recurrent_layers"),
            rotary_dim: ConfigField::new("", concat!($arch, ".rope.dimension_count")),
            nextn_layers: nextn_field!($arch),
        }
    };
}

const QWEN35MOE_KEYS: Keys = qwen3next_keys!("qwen35moe");
const QWEN3NEXT_KEYS: Keys = qwen3next_keys!("qwen3next");
const VALUE_HEAD_DIM: ConfigField = ConfigField::hf("linear_value_head_dim");

fn keys_of(raw: &RawConfig<'_>) -> &'static Keys {
    match raw {
        RawConfig::Gguf(gguf) if gguf.architecture() == Some("qwen3next") => &QWEN3NEXT_KEYS,
        RawConfig::Gguf(_) | RawConfig::HfJson { .. } => &QWEN35MOE_KEYS,
    }
}

/// One layer's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    /// Gated DeltaNet linear attention.
    LinearAttention,
    /// Gated full attention.
    FullAttention,
}

/// Qwen3-Next's typed config: every value checked once, here, so tracing cannot fail on it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Qwen3NextParams {
    vocab: usize,
    width: usize,
    max_positions: usize,
    kinds: Vec<LayerKind>,
    layer: LayerParams,
    stack: StackParams,
    attention: AttentionParams,
    gdn: GdnParams,
    moe: MoeParams,
    head_required: bool,
    eos: BTreeSet<u32>,
    bos: Option<u32>,
}

impl Qwen3NextParams {
    /// Reads the typed config from an HF `config.json` or a GGUF index (`qwen3next` or
    /// `qwen35moe`); a field the family cannot serve is a typed [`ModelError::Config`] naming it.
    pub(crate) fn from_raw(raw: &RawConfig<'_>) -> Result<Self, ModelError> {
        let fields = Fields::new(raw, FAMILY);
        let keys = keys_of(raw);
        let dims = DenseDims::read_with_inter(&fields, &keys.spec, keys.expert_inter)?;
        let layers = trunk_layers(&fields, keys.nextn_layers, dims.layers)?;
        let table = names_of(raw).gdn;
        let hf = matches!(raw, RawConfig::HfJson { .. });
        if hf {
            for unsupported in ["attention_bias", "use_sliding_window"] {
                if fields.flag(ConfigField::hf(unsupported), false)? {
                    return Err(fields.error(unsupported, ConfigReason::Unsupported));
                }
            }
            // Every layer routes: a dense fallback layer has no tensors this family maps.
            if fields
                .opt_u64(ConfigField::hf("decoder_sparse_step"))?
                .unwrap_or(1)
                != 1
            {
                return Err(fields.error("decoder_sparse_step", ConfigReason::Unsupported));
            }
            if let RawConfig::HfJson { config, .. } = raw {
                match config.get("mlp_only_layers").filter(|v| !v.is_null()) {
                    None => {}
                    Some(layers) => match layers.as_array() {
                        Some(layers) if layers.is_empty() => {}
                        Some(_) => {
                            return Err(fields.error("mlp_only_layers", ConfigReason::Unsupported));
                        }
                        None => {
                            return Err(fields.error("mlp_only_layers", ConfigReason::WrongType));
                        }
                    },
                }
            }
        }
        // The residual-stream and projection norms: HF stores `(1 + w)`, a GGUF folds the one in.
        let eps = dims.eps;
        let norm = NormParams::of(table.convention.norm_fold.norm_kind(), eps)
            .map_err(|e| e.for_family(FAMILY))?;
        let rotary = match raw {
            RawConfig::HfJson { .. } => {
                let factor = fields.float(ConfigField::hf("partial_rotary_factor"), 0.25)?;
                if !(factor.is_finite() && factor > 0.0 && factor <= 1.0) {
                    return Err(
                        fields.error("partial_rotary_factor", ConfigReason::NotFinitePositive)
                    );
                }
                ((dims.head_dim as f32 * factor) as usize).max(1)
            }
            RawConfig::Gguf(_) => match fields.opt_u64(keys.rotary_dim)? {
                Some(n) => usize::try_from(n).map_err(|_| {
                    fields.error(fields.key(keys.rotary_dim), ConfigReason::WrongType)
                })?,
                None => dims.head_dim,
            },
        };
        let attention = AttentionParams::new(
            dims.heads,
            dims.kv_heads,
            dims.head_dim,
            false,
            dims.rope(&fields, &keys.spec, rotary)?,
        )
        .and_then(|a| a.with_output_gate())
        .map_err(|e| e.for_family(FAMILY))?
        .with_qk_norm(QkNorm::PerHead(norm));

        // The GDN's key and value heads share one width.
        let head_dim = fields.count(keys.key_head_dim, None)?;
        if let Some(value_dim) = fields.opt_u64(VALUE_HEAD_DIM)?
            && value_dim as usize != head_dim
        {
            return Err(fields.error("linear_value_head_dim", ConfigReason::Unsupported));
        }
        let (key_heads, value_heads) = (
            fields.count(keys.key_heads, None)?,
            fields.count(keys.value_heads, None)?,
        );
        if let Some(inner) = fields.opt_u64(keys.inner_size)?
            && inner as usize != value_heads * head_dim
        {
            return Err(fields.error(fields.key(keys.inner_size), ConfigReason::Unsupported));
        }
        let gdn = table
            .params(
                key_heads,
                value_heads,
                head_dim,
                fields.count(keys.conv_kernel, None)?,
                NormParams::new(eps).map_err(|e| e.for_family(FAMILY))?,
            )
            .map_err(|e| e.for_family(FAMILY))?;

        // HF's class default renormalizes the selected routes; llama.cpp's graph always does.
        let renormalize = fields.flag(keys.norm_topk_prob, true)?;
        let moe = MoeParams::new(
            FAMILY,
            dims.width,
            dims.inter,
            fields.count(keys.experts, None)?,
            fields.count(keys.top_k, None)?,
            RouterKind::SoftmaxTopK { renormalize },
        )?
        .with_shared(fields.count(keys.shared_inter, None)?)
        .and_then(|m| m.with_shared_gate())
        .map_err(|e| e.for_family(FAMILY))?;

        Ok(Self {
            kinds: layer_kinds(&fields, keys, layers, dims.layers)?,
            layer: LayerParams::new(norm),
            stack: StackParams::new(norm),
            attention,
            gdn,
            moe,
            vocab: dims.vocab,
            width: dims.width,
            max_positions: dims.max_positions,
            head_required: dims.head_required,
            eos: dims.eos,
            bos: dims.bos,
        })
    }
}

/// Which layers are full attention: HF names them in `layer_types` (`"full_attention"` or
/// `"linear_attention"` per layer), a GGUF may name `<arch>.attention.recurrent_layers` (booleans
/// over the trunk or all blocks), and otherwise `full_attention_interval` (default 4) makes layer
/// `i` full attention iff `(i + 1)` is a multiple of the interval.
fn layer_kinds(
    fields: &Fields<'_>,
    keys: &Keys,
    layers: usize,
    total_blocks: usize,
) -> Result<Vec<LayerKind>, ModelError> {
    if let RawConfig::HfJson { config, .. } = fields.raw()
        && let Some(types) = config.get("layer_types").filter(|v| !v.is_null())
    {
        let wrong = || fields.error("layer_types", ConfigReason::WrongType);
        let types = types.as_array().ok_or_else(wrong)?;
        if types.len() != layers {
            return Err(fields.error("layer_types", ConfigReason::Length { expected: layers }));
        }
        return types
            .iter()
            .map(|t| match t.as_str().ok_or_else(wrong)? {
                "full_attention" => Ok(LayerKind::FullAttention),
                "linear_attention" => Ok(LayerKind::LinearAttention),
                _ => Err(fields.error("layer_types", ConfigReason::Unsupported)),
            })
            .collect();
    }
    if let RawConfig::Gguf(gguf) = fields.raw()
        && let Some(recurrent) = gguf.get(keys.recurrent_layers)
    {
        let wrong = || fields.error(keys.recurrent_layers, ConfigReason::WrongType);
        let arr = recurrent.as_array().ok_or_else(wrong)?;
        if arr.len() != layers && arr.len() != total_blocks {
            return Err(fields.error(
                keys.recurrent_layers,
                ConfigReason::Length {
                    expected: total_blocks,
                },
            ));
        }
        return arr[..layers]
            .iter()
            .map(|elem| match elem.as_bool().ok_or_else(wrong)? {
                true => Ok(LayerKind::LinearAttention),
                false => Ok(LayerKind::FullAttention),
            })
            .collect();
    }
    let interval = match fields.opt_u64(keys.interval)? {
        None => 4,
        Some(0) => return Err(fields.error(fields.key(keys.interval), ConfigReason::Zero)),
        Some(n) => usize::try_from(n)
            .map_err(|_| fields.error(fields.key(keys.interval), ConfigReason::WrongType))?,
    };
    Ok((0..layers)
        .map(|l| {
            if (l + 1).is_multiple_of(interval) {
                LayerKind::FullAttention
            } else {
                LayerKind::LinearAttention
            }
        })
        .collect())
}

/// A checkpoint format's tensor names: the layer prefix and, per tensor, its suffix (`linear`
/// stems also read the packed loader's bare linear id, see [`Names::linear`]).
struct Names {
    prefix: &'static str,
    embed: &'static str,
    final_norm: &'static str,
    head: &'static str,
    attn_norm: &'static str,
    ffn_norm: &'static str,
    attention: AttentionNames,
    gdn: GdnTable,
    moe: MoeNames,
}

struct AttentionNames {
    q: &'static str,
    k: &'static str,
    v: &'static str,
    o: &'static str,
    q_norm: &'static str,
    k_norm: &'static str,
}

const HF_NAMES: Names = Names {
    prefix: "model.layers.",
    embed: "model.embed_tokens.weight",
    final_norm: "model.norm.weight",
    head: "lm_head",
    attn_norm: ".input_layernorm.weight",
    ffn_norm: ".post_attention_layernorm.weight",
    attention: AttentionNames {
        q: ".self_attn.q_proj",
        k: ".self_attn.k_proj",
        v: ".self_attn.v_proj",
        o: ".self_attn.o_proj",
        q_norm: ".self_attn.q_norm.weight",
        k_norm: ".self_attn.k_norm.weight",
    },
    gdn: GdnTable::HF_FUSED,
    moe: MoeNames {
        prefix: "model.layers.",
        router: ".mlp.gate",
        router_bias: None,
        latent: None,
        shared: Some(SharedNames {
            gate: Some(".mlp.shared_expert.gate_proj"),
            up: ".mlp.shared_expert.up_proj",
            down: ".mlp.shared_expert.down_proj",
            scalar_gate: Some(".mlp.shared_expert_gate"),
        }),
        experts: &[
            ExpertNames {
                proj: ExpertProj::Gate,
                stack: None,
                each: Some((".mlp.experts.", ".gate_proj.weight")),
                bias: None,
            },
            ExpertNames {
                proj: ExpertProj::Up,
                stack: None,
                each: Some((".mlp.experts.", ".up_proj.weight")),
                bias: None,
            },
            ExpertNames {
                proj: ExpertProj::Down,
                stack: None,
                each: Some((".mlp.experts.", ".down_proj.weight")),
                bias: None,
            },
        ],
    },
};

const GGUF_EXPERTS: &[ExpertNames] = &[
    ExpertNames {
        proj: ExpertProj::Gate,
        stack: Some(".ffn_gate_exps.weight"),
        each: None,
        bias: None,
    },
    ExpertNames {
        proj: ExpertProj::Up,
        stack: Some(".ffn_up_exps.weight"),
        each: None,
        bias: None,
    },
    ExpertNames {
        proj: ExpertProj::Down,
        stack: Some(".ffn_down_exps.weight"),
        each: None,
        bias: None,
    },
];

const fn gguf_names(gdn: GdnTable) -> Names {
    Names {
        prefix: "blk.",
        embed: "token_embd.weight",
        final_norm: "output_norm.weight",
        head: "output",
        attn_norm: ".attn_norm.weight",
        ffn_norm: ".post_attention_norm.weight",
        attention: AttentionNames {
            q: ".attn_q",
            k: ".attn_k",
            v: ".attn_v",
            o: ".attn_output",
            q_norm: ".attn_q_norm.weight",
            k_norm: ".attn_k_norm.weight",
        },
        gdn,
        moe: MoeNames {
            prefix: "blk.",
            router: ".ffn_gate_inp",
            router_bias: None,
            latent: None,
            shared: Some(SharedNames {
                gate: Some(".ffn_gate_shexp"),
                up: ".ffn_up_shexp",
                down: ".ffn_down_shexp",
                scalar_gate: Some(".ffn_gate_inp_shexp"),
            }),
            experts: GGUF_EXPERTS,
        },
    }
}

const GGUF_QWEN35MOE_NAMES: Names = gguf_names(GdnTable::GGUF);
const GGUF_QWEN3NEXT_NAMES: Names = gguf_names(GdnTable::GGUF_QWEN3NEXT);

/// The weight map of a checkpoint: the model-level weights and, per layer, the two norms, the
/// mixer's weights its kind names and the routed block.
fn weights_of(
    p: &Qwen3NextParams,
    store: &WeightStore,
    names: &Names,
) -> Result<WeightMap, ModelError> {
    let mut rows = TensorRows::new(FAMILY, store);
    rows.tensor(WeightRole::Embed, None, names.embed.to_string())?;
    rows.tensor(WeightRole::FinalNorm, None, names.final_norm.to_string())?;
    rows.head(names.embed, names.head, p.head_required)?;

    // The stored key of a linear: `{stem}.weight`, or the bare stem a packed loader names it.
    let linear = |stem: &str| linear_key(store, stem);
    for (l, kind) in p.kinds.iter().enumerate() {
        let layer = |suffix: &str| format!("{}{l}{suffix}", names.prefix);
        let at = Some(l);
        rows.tensor(WeightRole::Norm(NormRole::Attn), at, layer(names.attn_norm))?;
        rows.tensor(WeightRole::Norm(NormRole::Ffn), at, layer(names.ffn_norm))?;
        match kind {
            LayerKind::FullAttention => {
                let a = &names.attention;
                for (role, stem) in [
                    (AttnRole::Q, a.q),
                    (AttnRole::K, a.k),
                    (AttnRole::V, a.v),
                    (AttnRole::O, a.o),
                ] {
                    rows.linear(WeightRole::Attn(role), at, &layer(stem))?;
                }
                rows.tensor(WeightRole::Attn(AttnRole::QNorm), at, layer(a.q_norm))?;
                rows.tensor(WeightRole::Attn(AttnRole::KNorm), at, layer(a.k_norm))?;
            }
            LayerKind::LinearAttention => {
                let mapped = names
                    .gdn
                    .map_layer(&mut rows.map, store, &p.gdn, l, &layer, &linear);
                mapped.map_err(|source| rows.error(source))?;
            }
        }
    }
    for l in 0..p.kinds.len() {
        let mapped = map_moe_layer(&mut rows.map, store, &names.moe, l, p.moe.experts());
        mapped.map_err(|source| rows.error(source))?;
    }
    Ok(rows.finish())
}

#[derive(Debug)]
enum Mixer {
    Gdn(Box<GdnWeights>),
    Attention(Box<AttentionWeights>),
}

#[derive(Debug)]
struct Layer {
    norms: LayerNorms,
    mixer: Mixer,
    moe: MoeWeights,
}

/// The built Qwen3-Next model: config, name-resolved weights and the hybrid GDN / full-attention
/// layer stack with its routed experts. Owns its weights; holds no per-request state.
#[derive(Debug)]
pub(crate) struct Qwen3Next {
    params: Qwen3NextParams,
    weights: WeightMap,
    stack: StackWeights,
    layers: Vec<Layer>,
    config: ModelConfig,
    schema: ModelSchema,
}

/// The tensor names of the checkpoint format `raw` comes from.
fn names_of(raw: &RawConfig<'_>) -> &'static Names {
    match raw {
        RawConfig::HfJson { .. } => &HF_NAMES,
        RawConfig::Gguf(gguf) if gguf.architecture() == Some("qwen3next") => &GGUF_QWEN3NEXT_NAMES,
        RawConfig::Gguf(_) => &GGUF_QWEN35MOE_NAMES,
    }
}

fn build(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    let p = Qwen3NextParams::from_raw(raw)?;
    let weights = weights_of(&p, store, names_of(raw))?;
    let weight_error = |e: WeightError| e.for_family(FAMILY);
    let stack = StackWeights::new(&weights, p.vocab, p.width).map_err(weight_error)?;
    let layers =
        p.kinds
            .iter()
            .enumerate()
            .map(|(l, kind)| {
                let mixer =
                    match kind {
                        LayerKind::LinearAttention => {
                            Mixer::Gdn(Box::new(GdnWeights::new(&weights, l, p.width, &p.gdn)?))
                        }
                        LayerKind::FullAttention => Mixer::Attention(Box::new(
                            AttentionWeights::new(&weights, l, p.width, &p.attention)?,
                        )),
                    };
                Ok(Layer {
                    norms: LayerNorms::new(&weights, l, p.width)?,
                    mixer,
                    moe: MoeWeights::new(&weights, l, &p.moe)?,
                })
            })
            .collect::<Result<Vec<_>, WeightError>>()
            .map_err(weight_error)?;
    let mut step = decoder_program(p.vocab);
    if p.kinds.contains(&LayerKind::LinearAttention) {
        step = step.carrying(StateSpec::recurrent("gdn"));
    }
    let schema = ModelSchema::builder().step(step).build_for(FAMILY)?;
    let config = ModelConfig {
        family: FAMILY,
        vocab: p.vocab,
        max_positions: p.max_positions,
        eos: p.eos.clone(),
        bos: p.bos,
        prompt_bos: None,
        prefill_granule: NonZeroUsize::MIN,
        kv_dtype: None,
        chat: ChatFormat::ChatML,
        tool_codec: Some(Arc::new(HermesToolCodec)),
    };
    Ok(ModelParts::new(Box::new(Qwen3Next {
        params: p,
        weights,
        stack,
        layers,
        config,
        schema,
    })))
}

impl Model for Qwen3Next {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    fn weights(&self) -> &WeightMap {
        &self.weights
    }

    fn trace_into(&self, spec: &StepSpec, b: Builder) -> Result<Graph, TraceError> {
        let p = &self.params;
        let shape = spec.shape;
        let step = Step::new(&b, shape)?;
        let logits = standard_stack(
            &b,
            &step,
            &self.stack,
            &p.stack,
            p.kinds.len(),
            |b, l, x| {
                let layer = &self.layers[l];
                standard_layer(
                    b,
                    x,
                    &layer.norms,
                    &p.layer,
                    |b, h| match &layer.mixer {
                        Mixer::Gdn(w) => gdn(b, &step, l, h, w, &p.gdn),
                        Mixer::Attention(w) => attention(b, &step, l, h, w, &p.attention),
                    },
                    |b, BlockInput { block: h, .. }| {
                        moe::moe(b, &step, l, h, None, &layer.moe, &p.moe)
                    },
                )
            },
        )?;
        Ok(step.finish(b, logits)?)
    }
}

#[cfg(test)]
mod tests {
    use crate::registry::Fixture;
    use crate::test_support::families::qwen3next::*;
    use poot_load::gguf::GgufValue;
    use poot_weights::HandleFormat;
    use serde_json::json;

    use super::*;
    use crate::components::gdn_names::converter::{
        HfProjections, LayerDims, layer_metadata, nextn_key, plus_one, write_layer,
        write_nextn_block, write_qwen3next_layer,
    };
    use crate::components::standard::oracle::run_step;
    use crate::components::testing::{
        CAP, GGML_F32, assert_chunked_prefill_equals_decode, assert_missing_weight_is_named,
        build as built, close, close_all, decoded, f32_entry, gguf_tensor, greedy_tokens,
        q8_0_store, read_back_owned, step_shape, values,
    };
    use crate::model::LogitRows;
    use crate::registry::Registry;

    fn model_of(config: &serde_json::Value, store: &WeightStore) -> Box<dyn Model> {
        let raw = RawConfig::HfJson {
            config,
            generation: None,
            preprocessor: None,
        };
        built(&ENTRY, &raw, store)
    }

    /// SC-006 (F2): prefill of six tokens equals two prefills of three equals prefill of three then
    /// three decode steps equals six decode steps, at every logit and every carried state element
    /// (the attention cache, every GDN layer's conv window and state matrices). Mutation: ignore the
    /// carried conv window in a continued chunk (today's zero pad); the second chunk goes red at the
    /// first GDN layer.
    #[test]
    fn chunked_prefill_continuing_from_the_carried_state_equals_token_by_token_decode() {
        let fx = fixture();
        assert_chunked_prefill_equals_decode(&*model_of(&fx.config, &fx.store), &fx.store);
    }

    /// The step carries the two caches of the attention layer and the conv window and state
    /// matrices of each GDN layer: the state of three GDN layers then one attention layer is eight
    /// values, in layer order.
    #[test]
    fn the_step_carries_each_layers_own_state() {
        let fx = fixture();
        let model = model_of(&fx.config, &fx.store);
        let g = model
            .trace(
                &StepSpec::step(step_shape(1, CAP, LogitRows::Last)),
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .unwrap();
        let names: Vec<String> = g
            .state()
            .map(|(input, _)| g.meta(input).name().unwrap().into_owned())
            .collect();
        assert_eq!(
            names,
            [
                "gdn.l0.conv",
                "gdn.l0.ssm",
                "gdn.l1.conv",
                "gdn.l1.ssm",
                "gdn.l2.conv",
                "gdn.l2.ssm",
                "kv.l3.k",
                "kv.l3.v",
            ]
        );
    }

    /// SC-007 (F6): a store missing one required tensor, of any layer kind and of every role a layer
    /// reads, fails `Registry::build` with the typed missing-weight error naming it, before any
    /// trace. Mutation: discard the error of `map.map` in `weights_of`; red.
    #[test]
    fn a_missing_required_tensor_is_named_before_any_trace() {
        let registry = Registry::builtin().unwrap();
        let fx = fixture();
        for removed in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.post_attention_layernorm.weight",
            "model.layers.0.linear_attn.in_proj_qkvz.weight",
            "model.layers.1.linear_attn.in_proj_ba.weight",
            "model.layers.2.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.1.linear_attn.A_log",
            "model.layers.2.linear_attn.norm.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.3.self_attn.q_norm.weight",
            "model.layers.3.self_attn.k_norm.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.2.mlp.experts.3.down_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.3.mlp.shared_expert_gate.weight",
        ] {
            assert_missing_weight_is_named(&registry, &fx, removed);
        }
    }

    /// The BF16 store and its Q8_0 copy trace through the one body and equal the same body over the
    /// store decoded to F32 (prefill and a decode step). The fused GDN projections and the
    /// experts stay dense: a random Q8_0 payload has wild block scales, which overflow the
    /// recurrence's decay in both the packed and the decoded run.
    #[test]
    fn bf16_and_q8_0_stores_trace_through_the_one_body() {
        let fx = fixture();
        let packable = |key: &str| {
            (key.contains("self_attn.") || key.contains("shared_expert."))
                && key.ends_with("_proj.weight")
                && fx
                    .store
                    .get(key)
                    .is_some_and(|e| e.shape().len() == 2 && e.shape()[1] % 32 == 0)
        };
        let prompt = [3, 17, 40, 8];
        for (label, store) in [
            ("bf16", fx.store.clone()),
            ("q8_0", q8_0_store(&fx.store, packable)),
        ] {
            let model = model_of(&fx.config, &store);
            let packed = model
                .weights()
                .iter()
                .filter(|(_, _, h)| matches!(h.format, HandleFormat::Packed(_)))
                .count();
            assert_eq!(packed > 0, label == "q8_0", "{label}: {packed} packed");
            let reference_store = decoded(&store);
            let reference = model_of(&fx.config, &reference_store);
            let (got, state) = run_step(&*model, &store, CAP, &prompt, 0, &[]);
            let (want, want_state) = run_step(&*reference, &reference_store, CAP, &prompt, 0, &[]);
            close(&got, &want);
            close_all(&state, &want_state);
            let (got, _) = run_step(&*model, &store, CAP, &[5], 4, &state);
            let (want, _) = run_step(&*reference, &reference_store, CAP, &[5], 4, &want_state);
            close(&got, &want);
        }
    }

    /// The fixture's 24 greedy tokens after the 7-token prompt, recorded from the CPU oracle over
    /// the BF16 store (the GDN and attention components are pinned against f64 references in their
    /// own modules). Mutation: swap the carried conv window for zeros in a continued step (the
    /// decode steps); the tokens change.
    #[test]
    fn the_fixture_generates_the_recorded_tokens() {
        const RECORDED: [u32; 24] = [
            20, 2, 20, 3, 6, 27, 25, 17, 18, 24, 20, 18, 45, 34, 45, 5, 45, 12, 35, 40, 5, 46, 35,
            29,
        ];
        let fx = fixture();
        let model = model_of(&fx.config, &fx.store);
        let got = greedy_tokens(&*model, &fx.store, &[3, 17, 40, 8, 25, 11, 2], 24, 32);
        assert_eq!(got, RECORDED);
    }

    fn config_error_of(config: &serde_json::Value) -> (&'static str, ConfigReason) {
        let raw = RawConfig::HfJson {
            config,
            generation: None,
            preprocessor: None,
        };
        match (ENTRY.build)(&raw, &fixture().store) {
            Err(ModelError::Config { field, reason, .. }) => (field, reason),
            other => panic!("{config}: expected a config error, got {other:?}"),
        }
    }

    /// A config the family cannot trace is a typed error naming the field, never a panic.
    #[test]
    fn a_config_qwen3next_cannot_trace_is_a_typed_error_naming_the_field() {
        let cases: &[(&str, serde_json::Value, &str, ConfigReason)] = &[
            (
                "linear_num_value_heads",
                json!(3),
                "linear_num_value_heads",
                ConfigReason::NotDivisible { by: 2 },
            ),
            (
                "linear_num_key_heads",
                json!(0),
                "linear_num_key_heads",
                ConfigReason::Zero,
            ),
            (
                "linear_conv_kernel_dim",
                json!(1),
                "conv_kernel",
                ConfigReason::Zero,
            ),
            (
                "linear_value_head_dim",
                json!(4),
                "linear_value_head_dim",
                ConfigReason::Unsupported,
            ),
            (
                "attention_bias",
                json!(true),
                "attention_bias",
                ConfigReason::Unsupported,
            ),
            (
                "decoder_sparse_step",
                json!(2),
                "decoder_sparse_step",
                ConfigReason::Unsupported,
            ),
            (
                "mlp_only_layers",
                json!([0]),
                "mlp_only_layers",
                ConfigReason::Unsupported,
            ),
            (
                "layer_types",
                json!(["full_attention"]),
                "layer_types",
                ConfigReason::Length { expected: 4 },
            ),
            (
                "layer_types",
                json!([
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "sliding"
                ]),
                "layer_types",
                ConfigReason::Unsupported,
            ),
            (
                "full_attention_interval",
                json!(0),
                "full_attention_interval",
                ConfigReason::Zero,
            ),
            (
                "num_experts_per_tok",
                json!(5),
                "top_k",
                ConfigReason::Exceeds { max: 4 },
            ),
            (
                "partial_rotary_factor",
                json!(1.5),
                "partial_rotary_factor",
                ConfigReason::NotFinitePositive,
            ),
        ];
        for (key, value, field, reason) in cases {
            let mut config = fixture_config();
            config[*key] = value.clone();
            assert_eq!(
                config_error_of(&config),
                (*field, *reason),
                "{key} = {value}"
            );
        }
    }

    /// An explicit `layer_types` list and the interval name the same schedule when they agree, and
    /// the list wins when they differ: three linear layers then one full here, one full first there.
    #[test]
    fn layer_types_name_the_schedule_and_the_interval_is_its_default() {
        let fx = fixture();
        let kinds = |config: &serde_json::Value| {
            Qwen3NextParams::from_raw(&RawConfig::HfJson {
                config,
                generation: None,
                preprocessor: None,
            })
            .unwrap()
            .kinds
        };
        use LayerKind::{FullAttention as F, LinearAttention as L};
        assert_eq!(kinds(&fx.config), [L, L, L, F]);
        let mut config = fx.config.clone();
        config["full_attention_interval"] = json!(2);
        assert_eq!(kinds(&config), [L, F, L, F]);
        config["layer_types"] = json!([
            "full_attention",
            "linear_attention",
            "linear_attention",
            "full_attention"
        ]);
        assert_eq!(kinds(&config), [F, L, L, F]);
    }

    /// The registry resolves HF `qwen3_next` and both GGUF spellings (`qwen35moe`, `qwen3next`) to
    /// this family.
    #[test]
    fn the_family_is_keyed_by_the_hf_model_type_and_the_gguf_architecture() {
        assert_eq!(
            ENTRY.keys,
            &[
                (ConfigSource::HfModelType, "qwen3_next"),
                (ConfigSource::GgufArchitecture, "qwen35moe"),
                (ConfigSource::GgufArchitecture, "qwen3next"),
            ]
        );
    }

    // ---- the GGUF spelling ---------------------------------------------------------------------

    /// The GGUF checkpoint llama.cpp's converter writes for the HF `fixture`: separate projections
    /// (the fused `in_proj_qkvz` and `in_proj_ba` taken apart), every per-value-head tensor
    /// reordered from HF's grouped order to tiled, `ssm_a = -exp(A_log)`, the norms with their one
    /// folded in (the GDN's gated norm has none), the experts stacked and, when `nextn` is set, the
    /// extra block the file appends for multi-token prediction. Written from the converter's rules
    /// (`components::gdn_names::converter`), independently of the family's own GGUF reader.
    /// A GGUF tensor as the reader takes it: name, dims, GGML type and bytes.
    type GgufTensor = (String, Vec<u64>, u32, Vec<u8>);

    fn gguf_of(fx: &Fixture, nextn: bool) -> (Vec<(String, GgufValue)>, Vec<GgufTensor>) {
        let n = |f: &str| crate::registry::Fixture::count(&fx.config, f);
        let gdn = LayerDims {
            width: n("hidden_size"),
            key_heads: n("linear_num_key_heads"),
            value_heads: n("linear_num_value_heads"),
            head_dim: n("linear_key_head_dim"),
            kernel: n("linear_conv_kernel_dim"),
        };
        let w = gdn.width;
        let experts = n("num_experts");
        let layers = n("num_hidden_layers");
        let vals = |key: &str| values(fx.store.get(key).unwrap_or_else(|| panic!("{key}")));
        let mut tensors: Vec<GgufTensor> = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| {
            assert_eq!(data.len(), shape.iter().product::<usize>(), "{name}");
            tensors.push(gguf_tensor(&name, &f32_entry(shape, &data)));
        };
        let vocab = n("vocab_size");
        put(
            "token_embd.weight".into(),
            vec![vocab, w],
            vals("model.embed_tokens.weight"),
        );
        put(
            "output_norm.weight".into(),
            vec![w],
            plus_one(vals("model.norm.weight")),
        );
        put(
            "output.weight".into(),
            vec![vocab, w],
            vals("lm_head.weight"),
        );
        for l in 0..layers {
            let hf = |s: &str| format!("model.layers.{l}.{s}");
            let gg = |s: &str| format!("blk.{l}.{s}");
            put(
                gg("attn_norm.weight"),
                vec![w],
                plus_one(vals(&hf("input_layernorm.weight"))),
            );
            put(
                gg("post_attention_norm.weight"),
                vec![w],
                plus_one(vals(&hf("post_attention_layernorm.weight"))),
            );
            if fx.store.contains(&hf("self_attn.q_proj.weight")) {
                let (heads, kv, d) = (
                    n("num_attention_heads"),
                    n("num_key_value_heads"),
                    n("head_dim"),
                );
                put(
                    gg("attn_q.weight"),
                    vec![2 * heads * d, w],
                    vals(&hf("self_attn.q_proj.weight")),
                );
                put(
                    gg("attn_k.weight"),
                    vec![kv * d, w],
                    vals(&hf("self_attn.k_proj.weight")),
                );
                put(
                    gg("attn_v.weight"),
                    vec![kv * d, w],
                    vals(&hf("self_attn.v_proj.weight")),
                );
                put(
                    gg("attn_output.weight"),
                    vec![w, heads * d],
                    vals(&hf("self_attn.o_proj.weight")),
                );
                put(
                    gg("attn_q_norm.weight"),
                    vec![d],
                    plus_one(vals(&hf("self_attn.q_norm.weight"))),
                );
                put(
                    gg("attn_k_norm.weight"),
                    vec![d],
                    plus_one(vals(&hf("self_attn.k_norm.weight"))),
                );
            } else {
                write_layer(
                    gdn,
                    HfProjections::Fused,
                    &|suffix| vals(&hf(&format!("linear_attn.{suffix}"))),
                    &gg,
                    &mut put,
                );
            }
            let (inter, shared) = (
                n("moe_intermediate_size"),
                n("shared_expert_intermediate_size"),
            );
            put(
                gg("ffn_gate_inp.weight"),
                vec![experts, w],
                vals(&hf("mlp.gate.weight")),
            );
            for (proj, name, out, k) in [
                ("gate_proj", "ffn_gate_exps.weight", inter, w),
                ("up_proj", "ffn_up_exps.weight", inter, w),
                ("down_proj", "ffn_down_exps.weight", w, inter),
            ] {
                let stack: Vec<f32> = (0..experts)
                    .flat_map(|e| vals(&hf(&format!("mlp.experts.{e}.{proj}.weight"))))
                    .collect();
                put(gg(name), vec![experts, out, k], stack);
            }
            put(
                gg("ffn_gate_shexp.weight"),
                vec![shared, w],
                vals(&hf("mlp.shared_expert.gate_proj.weight")),
            );
            put(
                gg("ffn_up_shexp.weight"),
                vec![shared, w],
                vals(&hf("mlp.shared_expert.up_proj.weight")),
            );
            put(
                gg("ffn_down_shexp.weight"),
                vec![w, shared],
                vals(&hf("mlp.shared_expert.down_proj.weight")),
            );
            put(
                gg("ffn_gate_inp_shexp.weight"),
                vec![w],
                vals(&hf("mlp.shared_expert_gate.weight")),
            );
        }
        if nextn {
            write_nextn_block(w, layers, &mut put);
        }
        let u = |v: usize| GgufValue::U32(v as u32);
        let mut kvs = vec![
            (
                "general.architecture".to_string(),
                GgufValue::Str("qwen35moe".into()),
            ),
            ("qwen35moe.embedding_length".to_string(), u(w)),
            (
                "qwen35moe.block_count".to_string(),
                u(layers + usize::from(nextn)),
            ),
            (
                "qwen35moe.attention.head_count".to_string(),
                u(n("num_attention_heads")),
            ),
            (
                "qwen35moe.attention.head_count_kv".to_string(),
                u(n("num_key_value_heads")),
            ),
            (
                "qwen35moe.attention.key_length".to_string(),
                u(n("head_dim")),
            ),
            (
                "qwen35moe.attention.layer_norm_rms_epsilon".to_string(),
                GgufValue::F32(fx.config["rms_norm_eps"].as_f64().unwrap() as f32),
            ),
            (
                "qwen35moe.context_length".to_string(),
                u(n("max_position_embeddings")),
            ),
            (
                "qwen35moe.rope.freq_base".to_string(),
                GgufValue::F32(fx.config["rope_theta"].as_f64().unwrap() as f32),
            ),
            (
                "qwen35moe.rope.dimension_count".to_string(),
                u(
                    (n("head_dim") as f64 * fx.config["partial_rotary_factor"].as_f64().unwrap())
                        as usize,
                ),
            ),
            ("qwen35moe.expert_count".to_string(), u(experts)),
            (
                "qwen35moe.expert_used_count".to_string(),
                u(n("num_experts_per_tok")),
            ),
            (
                "qwen35moe.expert_feed_forward_length".to_string(),
                u(n("moe_intermediate_size")),
            ),
            (
                "qwen35moe.expert_shared_feed_forward_length".to_string(),
                u(n("shared_expert_intermediate_size")),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::Array(
                    (0..vocab)
                        .map(|t| GgufValue::Str(format!("t{t}")))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_string(),
                u(n("eos_token_id")),
            ),
        ];
        kvs.extend(layer_metadata("qwen35moe", gdn, nextn));
        (kvs, tensors)
    }

    /// SC-005's checkpoint half: the GGUF the converter writes for the HF fixture (tiled value
    /// heads, separate projections, `ssm_a`, folded norms, stacked experts, a flat shared gate)
    /// resolves through the registry to this family and gives the same logits and carried state as
    /// the HF model, prefill and decode, at every position, with and without the appended
    /// multi-token-prediction block. Mutations: read the GGUF with `GdnHeadOrder::Grouped`, the value
    /// heads pair with the wrong key heads and the logits differ; drop the `trunk_layers` call from
    /// `Qwen3NextParams::from_raw`, the nextn block is traced as a fifth layer and the weight map
    /// names tensors the file lacks.
    #[test]
    fn the_gguf_spelling_of_the_fixture_equals_the_hf_model() {
        let fx = fixture();
        let hf = model_of(&fx.config, &fx.store);
        let prompt = [3, 17, 40, 8, 25, 9];
        let (want, want_state) = run_step(&*hf, &fx.store, CAP, &prompt, 0, &[]);
        let (want_decode, _) = run_step(&*hf, &fx.store, CAP, &[5], 6, &want_state);
        for nextn in [false, true] {
            let (kvs, tensors) = gguf_of(&fx, nextn);
            assert!(tensors.iter().all(|(_, _, ty, _)| *ty == GGML_F32));
            let (index, store) = read_back_owned(&kvs, &tensors);
            let registry = Registry::builtin().unwrap();
            let raw = RawConfig::Gguf(&index);
            assert_eq!(registry.resolve(&raw).unwrap().family, FAMILY);
            let gguf = registry.build(&raw, &store).unwrap();
            let (got, state) = run_step(&*gguf.model, &store, CAP, &prompt, 0, &[]);
            close(&got, &want);
            // The carried tensors differ in value-head order, so only the logits and the attention
            // cache are comparable: the cache is the last two state values.
            let kv = want_state.len() - 2;
            close_all(&state[kv..], &want_state[kv..]);
            let (got, _) = run_step(&*gguf.model, &store, CAP, &[5], 6, &state);
            close(&got, &want_decode);
        }
    }

    /// SC-002: a GGUF that appends a multi-token-prediction block (`nextn_predict_layers = 1`) has
    /// that block left out of the trunk: the stack is the fixture's four layers, not the five
    /// `block_count` states, and a count that leaves no layer is a typed refusal naming the key.
    /// Mutation: take `dims.layers` as the stack depth in `Qwen3NextParams::from_raw`.
    #[test]
    fn a_gguf_nextn_block_is_left_out_of_the_trunk() {
        let fx = fixture();
        let (kvs, tensors) = gguf_of(&fx, true);
        let (index, _) = read_back_owned(&kvs, &tensors);
        let p = Qwen3NextParams::from_raw(&RawConfig::Gguf(&index)).unwrap();
        assert_eq!(p.kinds.len(), 4);
        assert_eq!(p.kinds.last(), Some(&LayerKind::FullAttention));

        let (mut kvs, tensors) = gguf_of(&fx, true);
        for (key, value) in &mut kvs {
            if *key == nextn_key("qwen35moe") {
                *value = GgufValue::U32(5);
            }
        }
        let (index, _) = read_back_owned(&kvs, &tensors);
        let err = Qwen3NextParams::from_raw(&RawConfig::Gguf(&index)).unwrap_err();
        assert!(
            matches!(
                err,
                ModelError::Config {
                    field,
                    reason: ConfigReason::Exceeds { max: 5 },
                    ..
                } if field == nextn_key("qwen35moe")
            ),
            "{err}"
        );
    }

    /// SC-003: a GGUF header without `rope.freq_base` is refused as `Missing`, naming the key; it
    /// has no default base. Mutation: set `SPEC.gguf_theta` to `Some(10_000_000.0)`.
    #[test]
    fn a_gguf_without_a_rope_base_is_refused() {
        let fx = fixture();
        let (mut kvs, tensors) = gguf_of(&fx, false);
        kvs.retain(|(key, _)| key != "qwen35moe.rope.freq_base");
        let (index, _) = read_back_owned(&kvs, &tensors);
        let err = Qwen3NextParams::from_raw(&RawConfig::Gguf(&index)).unwrap_err();
        assert!(
            matches!(
                err,
                ModelError::Config {
                    field: "qwen35moe.rope.freq_base",
                    reason: ConfigReason::Missing,
                    ..
                }
            ),
            "{err}"
        );
    }

    fn qwen3next_gguf_of(
        fx: &Fixture,
        legacy_ssm_in: bool,
        nextn: bool,
    ) -> (Vec<(String, GgufValue)>, Vec<GgufTensor>) {
        let n = |f: &str| crate::registry::Fixture::count(&fx.config, f);
        let gdn = LayerDims {
            width: n("hidden_size"),
            key_heads: n("linear_num_key_heads"),
            value_heads: n("linear_num_value_heads"),
            head_dim: n("linear_key_head_dim"),
            kernel: n("linear_conv_kernel_dim"),
        };
        let w = gdn.width;
        let experts = n("num_experts");
        let layers = n("num_hidden_layers");
        let vals = |key: &str| values(fx.store.get(key).unwrap_or_else(|| panic!("{key}")));
        let mut tensors: Vec<GgufTensor> = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| {
            assert_eq!(data.len(), shape.iter().product::<usize>(), "{name}");
            tensors.push(gguf_tensor(&name, &f32_entry(shape, &data)));
        };
        let vocab = n("vocab_size");
        put(
            "token_embd.weight".into(),
            vec![vocab, w],
            vals("model.embed_tokens.weight"),
        );
        put(
            "output_norm.weight".into(),
            vec![w],
            plus_one(vals("model.norm.weight")),
        );
        put(
            "output.weight".into(),
            vec![vocab, w],
            vals("lm_head.weight"),
        );
        for l in 0..layers {
            let hf = |s: &str| format!("model.layers.{l}.{s}");
            let gg = |s: &str| format!("blk.{l}.{s}");
            put(
                gg("attn_norm.weight"),
                vec![w],
                plus_one(vals(&hf("input_layernorm.weight"))),
            );
            put(
                gg("post_attention_norm.weight"),
                vec![w],
                plus_one(vals(&hf("post_attention_layernorm.weight"))),
            );
            if fx.store.contains(&hf("self_attn.q_proj.weight")) {
                let (heads, kv, d) = (
                    n("num_attention_heads"),
                    n("num_key_value_heads"),
                    n("head_dim"),
                );
                put(
                    gg("attn_q.weight"),
                    vec![2 * heads * d, w],
                    vals(&hf("self_attn.q_proj.weight")),
                );
                put(
                    gg("attn_k.weight"),
                    vec![kv * d, w],
                    vals(&hf("self_attn.k_proj.weight")),
                );
                put(
                    gg("attn_v.weight"),
                    vec![kv * d, w],
                    vals(&hf("self_attn.v_proj.weight")),
                );
                put(
                    gg("attn_output.weight"),
                    vec![w, heads * d],
                    vals(&hf("self_attn.o_proj.weight")),
                );
                put(
                    gg("attn_q_norm.weight"),
                    vec![d],
                    plus_one(vals(&hf("self_attn.q_norm.weight"))),
                );
                put(
                    gg("attn_k_norm.weight"),
                    vec![d],
                    plus_one(vals(&hf("self_attn.k_norm.weight"))),
                );
            } else {
                write_qwen3next_layer(
                    gdn,
                    legacy_ssm_in,
                    &|suffix| vals(&hf(&format!("linear_attn.{suffix}"))),
                    &gg,
                    &mut put,
                );
            }
            let (inter, shared) = (
                n("moe_intermediate_size"),
                n("shared_expert_intermediate_size"),
            );
            put(
                gg("ffn_gate_inp.weight"),
                vec![experts, w],
                vals(&hf("mlp.gate.weight")),
            );
            for (proj, name, out, k) in [
                ("gate_proj", "ffn_gate_exps.weight", inter, w),
                ("up_proj", "ffn_up_exps.weight", inter, w),
                ("down_proj", "ffn_down_exps.weight", w, inter),
            ] {
                let stack: Vec<f32> = (0..experts)
                    .flat_map(|e| vals(&hf(&format!("mlp.experts.{e}.{proj}.weight"))))
                    .collect();
                put(gg(name), vec![experts, out, k], stack);
            }
            put(
                gg("ffn_gate_shexp.weight"),
                vec![shared, w],
                vals(&hf("mlp.shared_expert.gate_proj.weight")),
            );
            put(
                gg("ffn_up_shexp.weight"),
                vec![shared, w],
                vals(&hf("mlp.shared_expert.up_proj.weight")),
            );
            put(
                gg("ffn_down_shexp.weight"),
                vec![w, shared],
                vals(&hf("mlp.shared_expert.down_proj.weight")),
            );
            put(
                gg("ffn_gate_inp_shexp.weight"),
                vec![w],
                vals(&hf("mlp.shared_expert_gate.weight")),
            );
        }
        if nextn {
            write_nextn_block(w, layers, &mut put);
        }
        let u = |v: usize| GgufValue::U32(v as u32);
        let mut kvs = vec![
            (
                "general.architecture".to_string(),
                GgufValue::Str("qwen3next".into()),
            ),
            ("qwen3next.embedding_length".to_string(), u(w)),
            (
                "qwen3next.block_count".to_string(),
                u(layers + usize::from(nextn)),
            ),
            (
                "qwen3next.attention.head_count".to_string(),
                u(n("num_attention_heads")),
            ),
            (
                "qwen3next.attention.head_count_kv".to_string(),
                u(n("num_key_value_heads")),
            ),
            (
                "qwen3next.attention.key_length".to_string(),
                u(n("head_dim")),
            ),
            (
                "qwen3next.attention.layer_norm_rms_epsilon".to_string(),
                GgufValue::F32(fx.config["rms_norm_eps"].as_f64().unwrap() as f32),
            ),
            (
                "qwen3next.context_length".to_string(),
                u(n("max_position_embeddings")),
            ),
            (
                "qwen3next.rope.freq_base".to_string(),
                GgufValue::F32(fx.config["rope_theta"].as_f64().unwrap() as f32),
            ),
            (
                "qwen3next.rope.dimension_count".to_string(),
                u(
                    (n("head_dim") as f64 * fx.config["partial_rotary_factor"].as_f64().unwrap())
                        as usize,
                ),
            ),
            ("qwen3next.expert_count".to_string(), u(experts)),
            (
                "qwen3next.expert_used_count".to_string(),
                u(n("num_experts_per_tok")),
            ),
            (
                "qwen3next.expert_feed_forward_length".to_string(),
                u(n("moe_intermediate_size")),
            ),
            (
                "qwen3next.expert_shared_feed_forward_length".to_string(),
                u(n("shared_expert_intermediate_size")),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::Array(
                    (0..vocab)
                        .map(|t| GgufValue::Str(format!("t{t}")))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_string(),
                u(n("eos_token_id")),
            ),
        ];
        kvs.extend(layer_metadata("qwen3next", gdn, nextn));
        match fx
            .config
            .get("full_attention_interval")
            .and_then(|v| v.as_u64())
        {
            Some(interval) => {
                for (k, v) in &mut kvs {
                    if k == "qwen3next.full_attention_interval" {
                        *v = u(interval as usize);
                    }
                }
            }
            // Official Qwen and Unsloth `qwen3next` GGUFs omit `qwen3next.full_attention_interval`,
            // relying on the default interval of 4; drop it when `!nextn` to exercise the default.
            None if !nextn => {
                kvs.retain(|(k, _)| k != "qwen3next.full_attention_interval");
            }
            None => {}
        }
        (kvs, tensors)
    }

    /// Both published `general.architecture = "qwen3next"` GGUF layouts (split `attn_qkv` +
    /// `attn_gate` + `ssm_ba`, and official Qwen's legacy `ssm_in` + `ssm_ba`) resolve to
    /// `qwen3next` and match the HF `qwen3_next` model at every logit and every carried GDN and KV
    /// state tensor across prefill and decode, with and without a trailing MTP block or
    /// `qwen3next.attention.recurrent_layers`.
    #[test]
    fn qwen3next_gguf_split_and_legacy_ssm_in_equal_the_hf_model() {
        let fx = fixture();
        let hf = model_of(&fx.config, &fx.store);
        let prompt = [3, 17, 40, 8, 25, 9];
        let (want, want_state) = run_step(&*hf, &fx.store, CAP, &prompt, 0, &[]);
        let (want_decode, want_decode_state) = run_step(&*hf, &fx.store, CAP, &[5], 6, &want_state);
        for legacy_ssm_in in [false, true] {
            for nextn in [false, true] {
                let (mut kvs, tensors) = qwen3next_gguf_of(&fx, legacy_ssm_in, nextn);
                if nextn {
                    kvs.push((
                        "qwen3next.attention.recurrent_layers".into(),
                        GgufValue::Array(vec![
                            GgufValue::Bool(true),
                            GgufValue::Bool(true),
                            GgufValue::Bool(true),
                            GgufValue::Bool(false),
                            GgufValue::Bool(false),
                        ]),
                    ));
                }
                let (index, store) = read_back_owned(&kvs, &tensors);
                let registry = Registry::builtin().unwrap();
                let raw = RawConfig::Gguf(&index);
                assert_eq!(registry.resolve(&raw).unwrap().family, FAMILY);
                let gguf = registry.build(&raw, &store).unwrap();
                let (got, state) = run_step(&*gguf.model, &store, CAP, &prompt, 0, &[]);
                close(&got, &want);
                // Because `qwen3next` GGUF preserves grouped V-head order, every GDN conv/SSM state
                // and KV cache tensor equals the HF model's state directly.
                close_all(&state, &want_state);
                let (got_decode, decode_state) =
                    run_step(&*gguf.model, &store, CAP, &[5], 6, &state);
                close(&got_decode, &want_decode);
                close_all(&decode_state, &want_decode_state);
            }
        }
    }

    /// Serialized `general.architecture = "qwen3next"` GGUFs carrying 3-D `Q4_K` and `Q5_K`
    /// stacked routed experts (`ffn_{gate,up}_exps.weight`), `Q6_K` `ffn_down_exps.weight` and
    /// `output.weight`, `Q4_K`/`Q5_K` `token_embd.weight` and GDN/attention projections (both
    /// split and legacy `ssm_in` forms), and `F16` `ffn_gate_inp_shexp.weight` round-trip through
    /// `write_gguf` -> `GgufIndex::parse` -> `read_gguf`, keep weights packed without widening,
    /// and match decoded F32 across prefill and decode.
    #[test]
    fn serialized_qwen3next_gguf_with_3d_q4_k_and_q5_k_experts_loads_and_matches_decoded_f32() {
        use poot_quant::{SourceRole, WeightFormat};
        use poot_tensor::float::f32_to_f16;

        const GGML_F16: u32 = 1;
        const GGML_Q4_K: u32 = 12;
        const GGML_Q5_K: u32 = 13;
        const GGML_Q6_K: u32 = 14;

        let cfg = json!({
            "model_type": "qwen3_next",
            "vocab_size": 32,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 256,
            "norm_topk_prob": true,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "tie_word_embeddings": false,
            "eos_token_id": 31,
        });
        let fx = Fixture::bf16(cfg.clone(), hf_shapes(&cfg));

        let tame_kquant = |fmt: WeightFormat, mut bytes: Vec<u8>| -> Vec<u8> {
            let d = f32_to_f16(0.0002).to_le_bytes();
            let dmin = f32_to_f16(0.0015).to_le_bytes();
            match fmt {
                WeightFormat::Q4_K => {
                    for blk in bytes.chunks_mut(144) {
                        blk[0..2].copy_from_slice(&d);
                        blk[2..4].copy_from_slice(&dmin);
                    }
                }
                WeightFormat::Q5_K => {
                    for blk in bytes.chunks_mut(176) {
                        blk[0..2].copy_from_slice(&d);
                        blk[2..4].copy_from_slice(&dmin);
                    }
                }
                WeightFormat::Q6_K => {
                    for blk in bytes.chunks_mut(210) {
                        blk[208..210].copy_from_slice(&d);
                    }
                }
                _ => unreachable!(),
            }
            bytes
        };

        for (label, legacy_ssm_in, main_fmt, main_ggml) in [
            ("q4_k_split", false, WeightFormat::Q4_K, GGML_Q4_K),
            ("q4_k_legacy", true, WeightFormat::Q4_K, GGML_Q4_K),
            ("q5_k_split", false, WeightFormat::Q5_K, GGML_Q5_K),
            ("q5_k_legacy", true, WeightFormat::Q5_K, GGML_Q5_K),
        ] {
            let (kvs, f32_tensors) = qwen3next_gguf_of(&fx, legacy_ssm_in, false);
            let (_, dense_store) = read_back_owned(&kvs, &f32_tensors);
            let mut raw_tensors: Vec<GgufTensor> = Vec::new();
            let mut seed = 500u64;
            for (key, entry) in dense_store.iter() {
                let s = key.as_str();
                let shape = entry.shape();
                let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
                if s.ends_with("_exps.weight") {
                    let (experts, out_d, in_d) = (shape[0], shape[1], shape[2]);
                    let (fmt, ggml_ty) = if s.contains("down_exps") {
                        (WeightFormat::Q6_K, GGML_Q6_K)
                    } else {
                        (main_fmt, main_ggml)
                    };
                    let mut stacked = Vec::new();
                    for _ in 0..experts {
                        seed += 1;
                        let payload = poot_quant::test_support::packed::random_payload(
                            fmt,
                            [out_d, in_d],
                            seed,
                        );
                        stacked.extend_from_slice(&tame_kquant(
                            fmt,
                            payload.bytes(SourceRole::Blocks).to_vec(),
                        ));
                    }
                    raw_tensors.push((s.to_string(), dims, ggml_ty, stacked));
                } else if s.ends_with("ffn_gate_inp_shexp.weight") {
                    let f16_bytes: Vec<u8> = values(entry)
                        .into_iter()
                        .flat_map(|v| f32_to_f16(v).to_le_bytes())
                        .collect();
                    raw_tensors.push((s.to_string(), dims, GGML_F16, f16_bytes));
                } else if shape.len() == 2
                    && shape[1].is_multiple_of(256)
                    && !s.ends_with("ffn_gate_inp.weight")
                    && !s.ends_with("conv1d.weight")
                {
                    let (fmt, ggml_ty) = if s == "output.weight" || s.contains("down_shexp") {
                        (WeightFormat::Q6_K, GGML_Q6_K)
                    } else {
                        (main_fmt, main_ggml)
                    };
                    seed += 1;
                    let payload = poot_quant::test_support::packed::random_payload(
                        fmt,
                        [shape[0], shape[1]],
                        seed,
                    );
                    raw_tensors.push((
                        s.to_string(),
                        dims,
                        ggml_ty,
                        tame_kquant(fmt, payload.bytes(SourceRole::Blocks).to_vec()),
                    ));
                } else {
                    let bytes: Vec<u8> = values(entry)
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect();
                    raw_tensors.push((s.to_string(), dims, GGML_F32, bytes));
                }
            }
            let (parsed_idx, loaded_store) = read_back_owned(&kvs, &raw_tensors);
            let raw = RawConfig::Gguf(&parsed_idx);
            let packed_model = built(&ENTRY, &raw, &loaded_store);
            let packed_count = packed_model
                .weights()
                .iter()
                .filter(|(_, _, h)| matches!(h.format, HandleFormat::Packed(_)))
                .count();
            assert!(
                packed_count >= 12,
                "{label}: expected packed experts + projections, got {packed_count}"
            );
            let ref_store = decoded(&loaded_store);
            let ref_model = built(&ENTRY, &raw, &ref_store);
            let (got, state) = run_step(&*packed_model, &loaded_store, CAP, &[1, 7, 13], 0, &[]);
            let (want, want_state) = run_step(&*ref_model, &ref_store, CAP, &[1, 7, 13], 0, &[]);
            close(&got, &want);
            close_all(&state, &want_state);
            let (got_dec, _) = run_step(&*packed_model, &loaded_store, CAP, &[4], 3, &state);
            let (want_dec, _) = run_step(&*ref_model, &ref_store, CAP, &[4], 3, &want_state);
            close(&got_dec, &want_dec);
        }
    }

    /// Real-dimension `Qwen3-Next-80B-A3B` (`width = 2048`, `512` routed experts top-`10`,
    /// `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, GDN `16/32` heads
    /// `hd = 128`, gated GQA `16/2` heads `hd = 256` `rotary = 64`) compiles cleanly to PTX over
    /// packed `Q4_K` + `Q6_K` and `Q5_K` + `Q6_K` weights across decode and prefill.
    #[test]
    fn qwen3_next_80b_a3b_q4_k_m_and_q5_k_m_real_dims_compile_on_ptx_real_dims() {
        use poot_graph_plan::{
            CompileLimits, CompileOptions, Target, WeightFormats, bind_packed_weights,
        };
        use poot_quant::weights::WeightEntry;
        use poot_quant::{PackedPayload, PackedWeight, SourceRole, StoredBytes, WeightFormat};
        use poot_target::Backend;

        let cfg = json!({
            "model_type": "qwen3_next",
            "vocab_size": 1024,
            "hidden_size": 2048,
            "intermediate_size": 5120,
            "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "norm_topk_prob": true,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "tie_word_embeddings": false,
            "eos_token_id": 1023,
        });
        let base_fx = Fixture::zeroed_bf16(cfg.clone(), hf_shapes(&cfg));
        let ptx = Target::Gpu {
            backend: Backend::Nvptx,
            caps: poot_test_util::device_caps::default_caps_for(Backend::Nvptx),
        };
        let options = CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

        let zero_packed = |fmt: WeightFormat, shape: [usize; 2]| -> WeightEntry {
            let weight = PackedWeight::try_new(fmt, shape).unwrap();
            let bytes = StoredBytes::from(vec![0u8; weight.source_bytes(SourceRole::Blocks)]);
            WeightEntry::Packed(Arc::new(
                PackedPayload::try_new(weight, [(SourceRole::Blocks, bytes)]).unwrap(),
            ))
        };

        for main_fmt in [WeightFormat::Q4_K, WeightFormat::Q5_K] {
            let embed_entry = zero_packed(main_fmt, [1024, 2048]);
            let head_entry = zero_packed(WeightFormat::Q6_K, [1024, 2048]);
            let gate_up_exp = zero_packed(main_fmt, [512, 2048]);
            let down_exp = zero_packed(WeightFormat::Q6_K, [2048, 512]);
            let mut builder = WeightStore::builder();
            for (key, entry) in base_fx.store.iter() {
                let s = key.as_str();
                let replaced = if s == "model.embed_tokens.weight" {
                    embed_entry.clone()
                } else if s == "lm_head.weight" {
                    head_entry.clone()
                } else if s.contains(".mlp.experts.")
                    && (s.ends_with(".gate_proj.weight") || s.ends_with(".up_proj.weight"))
                {
                    gate_up_exp.clone()
                } else if s.contains(".mlp.experts.") && s.ends_with(".down_proj.weight") {
                    down_exp.clone()
                } else {
                    entry.clone()
                };
                builder.insert(key.clone(), replaced).unwrap();
            }
            let store = builder.build();
            let model = model_of(&cfg, &store);
            let formats = WeightFormats::from_weight_map(model.weights());
            for tokens in [1usize, 64] {
                let g = model
                    .trace(
                        &StepSpec::step(step_shape(tokens, 256, LogitRows::Last)),
                        poot_graph_ir::TraceLimits::for_tests(),
                    )
                    .unwrap();
                let bound = bind_packed_weights(&g, &formats).unwrap();
                let staged =
                    poot_graph_plan::test_support::compile_single(&bound, ptx, &options).unwrap();
                assert!(staged.stages().count() >= 1);
            }
        }
    }
}
