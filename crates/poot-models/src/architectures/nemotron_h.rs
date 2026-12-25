//! Nemotron-H and Nemotron-3 (`nemotron_h` / `nemotron_h_moe`) behind [`Model`].
//!
//! Each layer is exactly one of four mixers, not a mixer and a feed-forward pair:
//! `x += mixer(rmsnorm(x))`. On Hugging Face checkpoints (`model_type: "nemotron_h"`),
//! `hybrid_override_pattern` (or `layers_block_type`) gives one mixer per layer:
//! - `'M'` (`"mamba"`): a Mamba2 SSM ([`mamba2`]) with per-group gated RMSNorm.
//! - `'*'` (`"attention"`): grouped-query softmax attention with no positional embedding.
//! - `'-'` (`"mlp"`): a plain squared-ReLU MLP (`relu2`, no gate).
//! - `'E'` (`"moe"`): a routed squared-ReLU Mixture-of-Experts block ([`moe`]) with a sigmoid
//!   selection-biased top-k router, optional latent MoE bottleneck projections
//!   (`moe_latent_size`, Nemotron-3 Super), and an optional full-width squared-ReLU shared expert.
//!
//! GGUF checkpoints (`general.architecture` of `"nemotron_h"` or `"nemotron_h_moe"`) classify each
//! trunk layer from the per-layer `attention.head_count_kv` and `feed_forward_length` arrays and
//! build the identical graph.
//!
//! A step carries the attention layers' KV caches and, for each Mamba2 layer, its conv window and
//! SSM state, so a prompt prefilled in chunks continues exactly where the previous chunk stopped
//! and one token is a decode step.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_graph_ir::{Builder, ElementwiseBinOp, Graph};
use poot_load::gguf::GgufIndex;
use poot_quant::weights::WeightStore;
use poot_weights::{AttnRole, ExpertProj, FfnRole, NormRole, WeightId, WeightMap, WeightRole};

use crate::components::attention::{AttentionParams, AttentionWeights, attention};
use crate::components::dims::{ConfigField, Fields};
use crate::components::ffn::{PlainMlpWeights, relu2_mlp};
use crate::components::gdn_names::{nextn_field, trunk_layers};
use crate::components::linear::{Weight, WeightError};
use crate::components::mamba2::{Mamba2Decay, Mamba2Params, Mamba2Table, Mamba2Weights, mamba2};
use crate::components::moe::{MoeParams, MoeWeights, moe};
use crate::components::norm::{NormParams, norm};
use crate::components::router::{RouterBias, RouterKind, SigmoidTopK};
use crate::components::standard::{
    StackParams, StackWeights, Step, decoder_program, standard_stack,
};
use crate::io::{ModelSchema, StateSpec};
use crate::model::{ConfigReason, FamilyKey, Model, ModelConfig, ModelError, StepSpec, TraceError};
use crate::names::{ExpertNames, MoeNames, SharedNames, TensorRows, map_moe_layer};
use crate::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};

/// Nemotron-H's [`FamilyKey`].
pub(crate) const FAMILY: FamilyKey = FamilyKey::new("nemotron_h");

pub(crate) const ENTRY: FamilyEntry = FamilyEntry {
    family: FAMILY,
    keys: &[
        (ConfigSource::HfModelType, "nemotron_h"),
        (ConfigSource::GgufArchitecture, "nemotron_h"),
        (ConfigSource::GgufArchitecture, "nemotron_h_moe"),
    ],
    build,
};

/// One layer's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    /// `'M'` / `"mamba"`: a Mamba2 SSM.
    Mamba,
    /// `'*'` / `"attention"`: grouped-query softmax attention with no positional embedding.
    Attention,
    /// `'-'` / `"mlp"`: a plain squared-ReLU MLP.
    Mlp,
    /// `'E'` / `"moe"`: a routed squared-ReLU MoE (with optional latent MoE and shared expert).
    Moe,
}

/// The layer kinds `pattern` names, one per layer. A character other than `M`, `*`, `-` or `E`,
/// or a pattern whose length is not `layers`, is refused.
fn parse_pattern(
    fields: &Fields<'_>,
    pattern: &str,
    layers: Option<usize>,
) -> Result<Vec<LayerKind>, ModelError> {
    const KEY: &str = "hybrid_override_pattern";
    let kinds = pattern
        .chars()
        .map(|c| match c {
            'M' => Ok(LayerKind::Mamba),
            '*' => Ok(LayerKind::Attention),
            '-' => Ok(LayerKind::Mlp),
            'E' => Ok(LayerKind::Moe),
            _ => Err(fields.error(KEY, ConfigReason::Unsupported)),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(layers) = layers
        && kinds.len() != layers
    {
        return Err(fields.error(KEY, ConfigReason::Length { expected: layers }));
    }
    if kinds.is_empty() {
        return Err(fields.error(KEY, ConfigReason::Zero));
    }
    Ok(kinds)
}

fn parse_block_types(
    fields: &Fields<'_>,
    list: &serde_json::Value,
    layers: Option<usize>,
) -> Result<Vec<LayerKind>, ModelError> {
    const KEY: &str = "layers_block_type";
    let arr = list
        .as_array()
        .ok_or(fields.error(KEY, ConfigReason::WrongType))?;
    if let Some(layers) = layers
        && arr.len() != layers
    {
        return Err(fields.error(KEY, ConfigReason::Length { expected: layers }));
    }
    if arr.is_empty() {
        return Err(fields.error(KEY, ConfigReason::Zero));
    }
    arr.iter()
        .map(|item| match item.as_str() {
            Some("mamba") => Ok(LayerKind::Mamba),
            Some("attention") => Ok(LayerKind::Attention),
            Some("mlp") => Ok(LayerKind::Mlp),
            Some("moe") => Ok(LayerKind::Moe),
            Some(_) => Err(fields.error(KEY, ConfigReason::Unsupported)),
            None => Err(fields.error(KEY, ConfigReason::WrongType)),
        })
        .collect()
}

struct GgufKeys {
    layers: &'static str,
    nextn: ConfigField,
    width: &'static str,
    max_positions: &'static str,
    inter: &'static str,
    heads: &'static str,
    kv_heads: &'static str,
    key_length: &'static str,
    value_length: &'static str,
    rms_eps: &'static str,
    ln_eps: &'static str,
    ssm_conv: &'static str,
    ssm_inner: &'static str,
    ssm_state: &'static str,
    ssm_heads: &'static str,
    ssm_groups: &'static str,
    experts: &'static str,
    top_k: &'static str,
    expert_inter: &'static str,
    shared_count: &'static str,
    shared_inter: &'static str,
    weights_norm: &'static str,
    weights_scale: &'static str,
    n_group: &'static str,
    topk_group: &'static str,
    latent: &'static str,
}

macro_rules! nemotron_gguf_keys {
    ($arch:literal) => {
        GgufKeys {
            layers: concat!($arch, ".block_count"),
            nextn: nextn_field!($arch),
            width: concat!($arch, ".embedding_length"),
            max_positions: concat!($arch, ".context_length"),
            inter: concat!($arch, ".feed_forward_length"),
            heads: concat!($arch, ".attention.head_count"),
            kv_heads: concat!($arch, ".attention.head_count_kv"),
            key_length: concat!($arch, ".attention.key_length"),
            value_length: concat!($arch, ".attention.value_length"),
            rms_eps: concat!($arch, ".attention.layer_norm_rms_epsilon"),
            ln_eps: concat!($arch, ".attention.layer_norm_epsilon"),
            ssm_conv: concat!($arch, ".ssm.conv_kernel"),
            ssm_inner: concat!($arch, ".ssm.inner_size"),
            ssm_state: concat!($arch, ".ssm.state_size"),
            ssm_heads: concat!($arch, ".ssm.time_step_rank"),
            ssm_groups: concat!($arch, ".ssm.group_count"),
            experts: concat!($arch, ".expert_count"),
            top_k: concat!($arch, ".expert_used_count"),
            expert_inter: concat!($arch, ".expert_feed_forward_length"),
            shared_count: concat!($arch, ".expert_shared_count"),
            shared_inter: concat!($arch, ".expert_shared_feed_forward_length"),
            weights_norm: concat!($arch, ".expert_weights_norm"),
            weights_scale: concat!($arch, ".expert_weights_scale"),
            n_group: concat!($arch, ".expert_group_count"),
            topk_group: concat!($arch, ".expert_group_used_count"),
            latent: concat!($arch, ".moe_latent_size"),
        }
    };
}

const GGUF_DENSE: GgufKeys = nemotron_gguf_keys!("nemotron_h");
const GGUF_MOE_KEYS: GgufKeys = nemotron_gguf_keys!("nemotron_h_moe");

/// Reads a GGUF integer metadata value that may be a scalar (broadcast across `trunk` layers) or a
/// per-layer array of length `trunk` or `total_blocks` (cropping any trailing MTP blocks).
fn gguf_layer_u64(
    gguf: &GgufIndex,
    fields: &Fields<'_>,
    key: &'static str,
    trunk: usize,
    total_blocks: usize,
    required: bool,
) -> Result<Option<Vec<usize>>, ModelError> {
    let Some(val) = gguf.get(key) else {
        return if required {
            Err(fields.error(key, ConfigReason::Missing))
        } else {
            Ok(None)
        };
    };
    if let Some(n) = val.as_u64() {
        let n = usize::try_from(n).map_err(|_| fields.error(key, ConfigReason::WrongType))?;
        return Ok(Some(vec![n; trunk]));
    }
    let arr = val
        .as_array()
        .ok_or(fields.error(key, ConfigReason::WrongType))?;
    if arr.len() != trunk && arr.len() != total_blocks {
        return Err(fields.error(
            key,
            ConfigReason::Length {
                expected: total_blocks,
            },
        ));
    }
    let out = arr[..trunk]
        .iter()
        .map(|elem| {
            elem.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(fields.error(key, ConfigReason::WrongType))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(out))
}

struct MoeSpec {
    width: usize,
    moe_inter: usize,
    experts: usize,
    top_k: usize,
    latent: Option<usize>,
    shared_inter: Option<usize>,
    renormalize: bool,
    routed_scale: f32,
    n_group: usize,
    topk_group: usize,
    topk_group_key: &'static str,
}

fn build_moe_params(fields: &Fields<'_>, spec: MoeSpec) -> Result<MoeParams, ModelError> {
    let as_config = |e: crate::components::standard::ParamError| e.for_family(FAMILY);
    let mut moe = MoeParams::new(
        FAMILY,
        spec.width,
        spec.moe_inter,
        spec.experts,
        spec.top_k,
        RouterKind::SigmoidBiasedTopK(SigmoidTopK::new().with_renormalize(spec.renormalize)),
    )?
    .with_relu2()
    .and_then(|m| m.with_router_bias(RouterBias::SelectionOnly))
    .map_err(as_config)?;
    if let Some(lat) = spec.latent {
        moe = moe.with_latent(lat).map_err(as_config)?;
    }
    if let Some(shared) = spec.shared_inter {
        moe = moe.with_shared(shared).map_err(as_config)?;
    }
    if spec.topk_group > spec.n_group {
        return Err(fields.error(
            spec.topk_group_key,
            ConfigReason::Exceeds { max: spec.n_group },
        ));
    }
    if spec.n_group > 1 {
        moe = moe
            .with_group_limit(spec.n_group, spec.topk_group)
            .map_err(as_config)?;
    }
    if spec.routed_scale != 1.0 {
        moe = moe
            .with_routed_scale(spec.routed_scale)
            .map_err(as_config)?;
    } else if !(spec.routed_scale.is_finite() && spec.routed_scale > 0.0) {
        return Err(fields.error("routed_scaling_factor", ConfigReason::NotFinitePositive));
    }
    Ok(moe)
}

/// Nemotron-H's typed config: every value checked once, here, so tracing cannot fail on it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NemotronHConfig {
    vocab: usize,
    width: usize,
    mlp_inter: usize,
    max_positions: usize,
    kinds: Vec<LayerKind>,
    norm: NormParams,
    mamba: Mamba2Params,
    attention: AttentionParams,
    moe: Option<MoeParams>,
    stack: StackParams,
    head_required: bool,
    eos: BTreeSet<u32>,
    bos: Option<u32>,
}

impl NemotronHConfig {
    /// Reads the typed config from an HF `config.json` (`nemotron_h`) or a GGUF index
    /// (`nemotron_h` or `nemotron_h_moe`).
    pub(crate) fn from_raw(raw: &RawConfig<'_>) -> Result<Self, ModelError> {
        match raw {
            RawConfig::HfJson { config, .. } => Self::from_hf(raw, config),
            RawConfig::Gguf(gguf) => Self::from_gguf(raw, gguf),
        }
    }

    fn from_hf(raw: &RawConfig<'_>, config: &serde_json::Value) -> Result<Self, ModelError> {
        let fields = Fields::new(raw, FAMILY);
        let count = |key: &'static str| fields.count(ConfigField::hf(key), None);
        let width = count("hidden_size")?;
        let explicit_layers = match fields.opt_u64(ConfigField::hf("num_hidden_layers"))? {
            Some(0) => return Err(fields.error("num_hidden_layers", ConfigReason::Zero)),
            Some(n) => Some(
                usize::try_from(n)
                    .map_err(|_| fields.error("num_hidden_layers", ConfigReason::WrongType))?,
            ),
            None => None,
        };
        let kinds = if let Some(list) = config.get("layers_block_type").filter(|v| !v.is_null()) {
            parse_block_types(&fields, list, explicit_layers)?
        } else {
            if explicit_layers.is_none() {
                return Err(fields.error("num_hidden_layers", ConfigReason::Missing));
            }
            let pattern = config
                .get("hybrid_override_pattern")
                .ok_or(fields.error("hybrid_override_pattern", ConfigReason::Missing))?
                .as_str()
                .ok_or(fields.error("hybrid_override_pattern", ConfigReason::WrongType))?;
            parse_pattern(&fields, pattern, explicit_layers)?
        };

        for (key, expected) in [("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu")] {
            if let Some(v) = config.get(key).filter(|v| !v.is_null()) {
                let act = v
                    .as_str()
                    .ok_or(fields.error(key, ConfigReason::WrongType))?;
                if act != expected {
                    return Err(fields.error(key, ConfigReason::Unsupported));
                }
            }
        }
        if config.get("sliding_window").is_some_and(|v| !v.is_null()) {
            return Err(fields.error("sliding_window", ConfigReason::Unsupported));
        }

        // `rms_norm_eps`, `norm_eps`, and `layer_norm_epsilon` all spell the single RMSNorm eps.
        let eps = match fields.opt_f32(ConfigField::hf("rms_norm_eps"))? {
            Some(eps) => eps,
            None => match fields.opt_f32(ConfigField::hf("norm_eps"))? {
                Some(eps) => eps,
                None => fields.float(ConfigField::hf("layer_norm_epsilon"), 1e-5)?,
            },
        };
        let norm = NormParams::new(eps).map_err(|e| e.for_family(FAMILY))?;
        let use_conv_bias = fields.flag(ConfigField::hf("use_conv_bias"), true)?;
        let mamba = Mamba2Params::new(
            count("mamba_num_heads")?,
            count("mamba_head_dim")?,
            count("ssm_state_size")?,
            count("n_groups")?,
            count("conv_kernel")?,
            norm,
        )
        .map_err(|e| e.for_family(FAMILY))?
        .with_conv_bias(use_conv_bias);

        let attn_heads = count("num_attention_heads")?;
        let kv_heads = fields.count(ConfigField::hf("num_key_value_heads"), None)?;
        let head_dim = match fields.opt_u64(ConfigField::hf("attention_head_dim"))? {
            Some(0) => return Err(fields.error("attention_head_dim", ConfigReason::Zero)),
            Some(d) => usize::try_from(d)
                .map_err(|_| fields.error("attention_head_dim", ConfigReason::WrongType))?,
            None => match fields.opt_u64(ConfigField::hf("head_dim"))? {
                Some(0) => return Err(fields.error("head_dim", ConfigReason::Zero)),
                Some(d) => usize::try_from(d)
                    .map_err(|_| fields.error("head_dim", ConfigReason::WrongType))?,
                None => {
                    if !width.is_multiple_of(attn_heads) {
                        return Err(fields
                            .error("hidden_size", ConfigReason::NotDivisible { by: attn_heads }));
                    }
                    width / attn_heads
                }
            },
        };
        let attention = AttentionParams::nope(attn_heads, kv_heads, head_dim, false)
            .map_err(|e| e.for_family(FAMILY))?;

        for unsupported in ["use_bias", "mamba_proj_bias", "attention_bias", "mlp_bias"] {
            if fields.flag(ConfigField::hf(unsupported), false)? {
                return Err(fields.error(unsupported, ConfigReason::Unsupported));
            }
        }

        let mlp_inter = if kinds.contains(&LayerKind::Mlp) {
            count("intermediate_size")?
        } else {
            match fields.opt_u64(ConfigField::hf("intermediate_size"))? {
                Some(0) => return Err(fields.error("intermediate_size", ConfigReason::Zero)),
                Some(n) => usize::try_from(n)
                    .map_err(|_| fields.error("intermediate_size", ConfigReason::WrongType))?,
                None => 0,
            }
        };

        let moe = if kinds.contains(&LayerKind::Moe) {
            let experts = count("n_routed_experts")?;
            let top_k = count("num_experts_per_tok")?;
            let moe_inter = count("moe_intermediate_size")?;
            let latent = match fields.opt_u64(ConfigField::hf("moe_latent_size"))? {
                Some(0) => return Err(fields.error("moe_latent_size", ConfigReason::Zero)),
                Some(n) => Some(
                    usize::try_from(n)
                        .map_err(|_| fields.error("moe_latent_size", ConfigReason::WrongType))?,
                ),
                None => None,
            };
            let shared_count = match fields.opt_u64(ConfigField::hf("n_shared_experts"))? {
                Some(n) => usize::try_from(n)
                    .map_err(|_| fields.error("n_shared_experts", ConfigReason::WrongType))?,
                None => 1,
            };
            let shared_inter = if shared_count > 0 {
                Some(count("moe_shared_expert_intermediate_size")?)
            } else {
                None
            };
            let renormalize = fields.flag(ConfigField::hf("norm_topk_prob"), true)?;
            let routed_scale = fields.float(ConfigField::hf("routed_scaling_factor"), 1.0)?;
            let n_group = fields.count(ConfigField::hf("n_group"), Some(1))?;
            let topk_group = fields.count(ConfigField::hf("topk_group"), Some(1))?;
            Some(build_moe_params(
                &fields,
                MoeSpec {
                    width,
                    moe_inter,
                    experts,
                    top_k,
                    latent,
                    shared_inter,
                    renormalize,
                    routed_scale,
                    n_group,
                    topk_group,
                    topk_group_key: "topk_group",
                },
            )?)
        } else {
            None
        };

        let max_positions = count("max_position_embeddings")?;
        if u32::try_from(max_positions).is_err() {
            return Err(fields.error(
                "max_position_embeddings",
                ConfigReason::Exceeds {
                    max: u32::MAX as usize,
                },
            ));
        }
        let tied = match config.get("tie_word_embeddings").filter(|v| !v.is_null()) {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or(fields.error("tie_word_embeddings", ConfigReason::WrongType))?,
        };
        Ok(Self {
            vocab: fields.vocab()?,
            width,
            mlp_inter,
            max_positions,
            kinds,
            norm,
            mamba,
            attention,
            moe,
            stack: StackParams::new(norm),
            head_required: !tied,
            eos: fields.eos(Some(2))?,
            bos: fields.bos()?.or(Some(1)),
        })
    }

    fn from_gguf(raw: &RawConfig<'_>, gguf: &GgufIndex) -> Result<Self, ModelError> {
        let fields = Fields::new(raw, FAMILY);
        let k = match gguf.architecture() {
            Some("nemotron_h") => &GGUF_DENSE,
            Some("nemotron_h_moe") => &GGUF_MOE_KEYS,
            _ => return Err(fields.error("general.architecture", ConfigReason::Unsupported)),
        };
        let gg = |key: &'static str| ConfigField::new("", key);
        let count = |key: &'static str| fields.count(gg(key), None);
        let opt_usize = |key: &'static str| -> Result<Option<usize>, ModelError> {
            fields
                .opt_u64(gg(key))?
                .map(|n| usize::try_from(n).map_err(|_| fields.error(key, ConfigReason::WrongType)))
                .transpose()
        };

        let width = count(k.width)?;
        let total_blocks = count(k.layers)?;
        let layers = trunk_layers(&fields, k.nextn, total_blocks)?;
        let max_positions = count(k.max_positions)?;
        if u32::try_from(max_positions).is_err() {
            return Err(fields.error(
                k.max_positions,
                ConfigReason::Exceeds {
                    max: u32::MAX as usize,
                },
            ));
        }

        let eps = match fields.opt_f32(gg(k.rms_eps))? {
            Some(eps) => eps,
            None => fields.float(gg(k.ln_eps), 1e-5)?,
        };
        let norm = NormParams::new(eps).map_err(|e| e.for_family(FAMILY))?;

        let m_heads = count(k.ssm_heads)?;
        let m_inner = count(k.ssm_inner)?;
        if !m_inner.is_multiple_of(m_heads) {
            return Err(fields.error(k.ssm_inner, ConfigReason::NotDivisible { by: m_heads }));
        }
        let mamba = Mamba2Params::new(
            m_heads,
            m_inner / m_heads,
            count(k.ssm_state)?,
            count(k.ssm_groups)?,
            count(k.ssm_conv)?,
            norm,
        )
        .map_err(|e| e.for_family(FAMILY))?
        .with_decay(Mamba2Decay::Negated)
        .with_conv_bias(false);

        let kv_arr =
            gguf_layer_u64(gguf, &fields, k.kv_heads, layers, total_blocks, true)?.unwrap();
        let ff_arr = gguf_layer_u64(gguf, &fields, k.inter, layers, total_blocks, true)?.unwrap();
        let heads_arr =
            gguf_layer_u64(gguf, &fields, k.heads, layers, total_blocks, true)?.unwrap();
        let experts = opt_usize(k.experts)?.unwrap_or(0);

        let mut kinds = Vec::with_capacity(layers);
        for i in 0..layers {
            let kind = match (kv_arr[i], ff_arr[i]) {
                (0, 0) => LayerKind::Mamba,
                (kv, 0) if kv > 0 => LayerKind::Attention,
                (0, ff) if ff > 0 => {
                    if experts > 0 {
                        LayerKind::Moe
                    } else {
                        LayerKind::Mlp
                    }
                }
                _ => return Err(fields.error(k.kv_heads, ConfigReason::Unsupported)),
            };
            kinds.push(kind);
        }

        let mut attn_pair: Option<(usize, usize)> = None;
        for (i, &kind) in kinds.iter().enumerate() {
            if kind == LayerKind::Attention {
                let h = heads_arr[i];
                let kv = kv_arr[i];
                if h == 0 {
                    return Err(fields.error(k.heads, ConfigReason::Zero));
                }
                match attn_pair {
                    None => attn_pair = Some((h, kv)),
                    Some(prev) if prev == (h, kv) => {}
                    Some(_) => return Err(fields.error(k.kv_heads, ConfigReason::Unsupported)),
                }
            }
        }
        let (attn_heads, kv_heads) = attn_pair.unwrap_or_else(|| {
            let h = heads_arr.iter().copied().find(|&h| h > 0).unwrap_or(1);
            (h, h)
        });
        let head_dim = match opt_usize(k.key_length)? {
            Some(0) => return Err(fields.error(k.key_length, ConfigReason::Zero)),
            Some(d) => d,
            None => {
                if !width.is_multiple_of(attn_heads) {
                    return Err(
                        fields.error(k.width, ConfigReason::NotDivisible { by: attn_heads })
                    );
                }
                width / attn_heads
            }
        };
        if let Some(val_len) = opt_usize(k.value_length)?
            && val_len != head_dim
        {
            return Err(fields.error(k.value_length, ConfigReason::Unsupported));
        }
        let attention = AttentionParams::nope(attn_heads, kv_heads, head_dim, false)
            .map_err(|e| e.for_family(FAMILY))?;

        let mut mlp_inter = 0;
        for (i, &kind) in kinds.iter().enumerate() {
            if kind == LayerKind::Mlp {
                if mlp_inter == 0 {
                    mlp_inter = ff_arr[i];
                } else if mlp_inter != ff_arr[i] {
                    return Err(fields.error(k.inter, ConfigReason::Unsupported));
                }
            }
        }

        let moe = if kinds.contains(&LayerKind::Moe) {
            let top_k_arr =
                gguf_layer_u64(gguf, &fields, k.top_k, layers, total_blocks, true)?.unwrap();
            let exp_ff_arr =
                gguf_layer_u64(gguf, &fields, k.expert_inter, layers, total_blocks, false)?;
            let mut uniform_top_k: Option<usize> = None;
            let mut uniform_inter: Option<usize> = None;
            for (i, &kind) in kinds.iter().enumerate() {
                if kind != LayerKind::Moe {
                    continue;
                }
                let tk = top_k_arr[i];
                if tk == 0 {
                    return Err(fields.error(k.top_k, ConfigReason::Zero));
                }
                match uniform_top_k {
                    None => uniform_top_k = Some(tk),
                    Some(prev) if prev == tk => {}
                    Some(_) => return Err(fields.error(k.top_k, ConfigReason::Unsupported)),
                }
                let ei = match &exp_ff_arr {
                    Some(arr) if arr[i] > 0 => arr[i],
                    _ => {
                        if !ff_arr[i].is_multiple_of(tk) {
                            return Err(
                                fields.error(k.inter, ConfigReason::NotDivisible { by: tk })
                            );
                        }
                        ff_arr[i] / tk
                    }
                };
                if ei == 0 {
                    return Err(fields.error(k.expert_inter, ConfigReason::Zero));
                }
                match uniform_inter {
                    None => uniform_inter = Some(ei),
                    Some(prev) if prev == ei => {}
                    Some(_) => return Err(fields.error(k.expert_inter, ConfigReason::Unsupported)),
                }
            }
            let latent = opt_usize(k.latent)?.filter(|&n| n > 0);
            let shared_count = opt_usize(k.shared_count)?;
            let shared_inter_val = opt_usize(k.shared_inter)?;
            let shared_inter = match (shared_count, shared_inter_val) {
                (Some(0), _) => None,
                (Some(_), Some(0) | None) => {
                    return Err(fields.error(
                        k.shared_inter,
                        if shared_inter_val == Some(0) {
                            ConfigReason::Zero
                        } else {
                            ConfigReason::Missing
                        },
                    ));
                }
                (Some(_), Some(inter)) => Some(inter),
                (None, Some(inter)) if inter > 0 => Some(inter),
                (None, _) => None,
            };
            let renormalize = fields.flag(gg(k.weights_norm), true)?;
            let routed_scale = fields.float(gg(k.weights_scale), 1.0)?;
            let n_group = fields.count(gg(k.n_group), Some(1))?;
            let topk_group = fields.count(gg(k.topk_group), Some(1))?;
            Some(build_moe_params(
                &fields,
                MoeSpec {
                    width,
                    moe_inter: uniform_inter.unwrap(),
                    experts,
                    top_k: uniform_top_k.unwrap(),
                    latent,
                    shared_inter,
                    renormalize,
                    routed_scale,
                    n_group,
                    topk_group,
                    topk_group_key: k.topk_group,
                },
            )?)
        } else {
            None
        };

        Ok(Self {
            vocab: fields.vocab()?,
            width,
            mlp_inter,
            max_positions,
            kinds,
            norm,
            mamba,
            attention,
            moe,
            stack: StackParams::new(norm),
            head_required: false,
            eos: fields.eos(Some(2))?,
            bos: fields.bos()?.or(Some(1)),
        })
    }
}

const HF_EXPERTS: &[ExpertNames] = &[
    ExpertNames {
        proj: ExpertProj::Up,
        stack: None,
        each: Some((".mixer.experts.", ".up_proj.weight")),
        bias: None,
    },
    ExpertNames {
        proj: ExpertProj::Down,
        stack: None,
        each: Some((".mixer.experts.", ".down_proj.weight")),
        bias: None,
    },
];

const GGUF_EXPERTS: &[ExpertNames] = &[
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

fn moe_names(source: ConfigSource, latent: bool, shared: bool) -> MoeNames {
    match source {
        ConfigSource::HfModelType => MoeNames {
            prefix: "backbone.layers.",
            router: ".mixer.gate",
            router_bias: Some(".mixer.gate.e_score_correction_bias"),
            latent: latent.then_some((".mixer.fc1_latent_proj", ".mixer.fc2_latent_proj")),
            shared: shared.then_some(SharedNames {
                gate: None,
                up: ".mixer.shared_experts.up_proj",
                down: ".mixer.shared_experts.down_proj",
                scalar_gate: None,
            }),
            experts: HF_EXPERTS,
        },
        ConfigSource::GgufArchitecture => MoeNames {
            prefix: "blk.",
            router: ".ffn_gate_inp",
            router_bias: Some(".exp_probs_b.bias"),
            latent: latent.then_some((".ffn_latent_down", ".ffn_latent_up")),
            shared: shared.then_some(SharedNames {
                gate: None,
                up: ".ffn_up_shexp",
                down: ".ffn_down_shexp",
                scalar_gate: None,
            }),
            experts: GGUF_EXPERTS,
        },
    }
}

/// The weight map of an HF or GGUF Nemotron-H / Nemotron-3 checkpoint.
fn weights_of(
    p: &NemotronHConfig,
    source: ConfigSource,
    store: &WeightStore,
) -> Result<WeightMap, ModelError> {
    let mut rows = TensorRows::new(FAMILY, store);
    let (embed, final_norm, head, prefix, layer_norm, mamba_table, attn_stems, mlp_stems) =
        match source {
            ConfigSource::HfModelType => (
                "backbone.embeddings.weight",
                "backbone.norm_f.weight",
                "lm_head",
                "backbone.layers.",
                ".norm.weight",
                &Mamba2Table::HF,
                [
                    ".mixer.q_proj",
                    ".mixer.k_proj",
                    ".mixer.v_proj",
                    ".mixer.o_proj",
                ],
                [".mixer.up_proj", ".mixer.down_proj"],
            ),
            ConfigSource::GgufArchitecture => (
                "token_embd.weight",
                "output_norm.weight",
                "output",
                "blk.",
                ".attn_norm.weight",
                &Mamba2Table::GGUF,
                [".attn_q", ".attn_k", ".attn_v", ".attn_output"],
                [".ffn_up", ".ffn_down"],
            ),
        };

    rows.tensor(WeightRole::Embed, None, embed.into())?;
    rows.tensor(WeightRole::FinalNorm, None, final_norm.into())?;
    rows.head(embed, head, p.head_required)?;

    for (l, kind) in p.kinds.iter().enumerate() {
        let at = Some(l);
        if source == ConfigSource::GgufArchitecture {
            for bias_suffix in [
                ".attn_q.bias",
                ".attn_k.bias",
                ".attn_v.bias",
                ".attn_output.bias",
                ".ffn_up.bias",
                ".ffn_down.bias",
            ] {
                if store.contains(&format!("{prefix}{l}{bias_suffix}")) {
                    return Err(ModelError::Config {
                        family: FAMILY,
                        field: "use_bias",
                        reason: ConfigReason::Unsupported,
                    });
                }
            }
        }
        rows.tensor(
            WeightRole::Norm(NormRole::Attn),
            at,
            format!("{prefix}{l}{layer_norm}"),
        )?;
        match kind {
            LayerKind::Mamba => {
                mamba_table.map_layer(&mut rows, store, &p.mamba, prefix, l)?;
            }
            LayerKind::Attention => {
                for (role, stem) in [
                    (AttnRole::Q, attn_stems[0]),
                    (AttnRole::K, attn_stems[1]),
                    (AttnRole::V, attn_stems[2]),
                    (AttnRole::O, attn_stems[3]),
                ] {
                    rows.linear(WeightRole::Attn(role), at, &format!("{prefix}{l}{stem}"))?;
                }
            }
            LayerKind::Mlp => {
                for (role, stem) in [(FfnRole::Up, mlp_stems[0]), (FfnRole::Down, mlp_stems[1])] {
                    rows.linear(WeightRole::Ffn(role), at, &format!("{prefix}{l}{stem}"))?;
                }
            }
            LayerKind::Moe => {
                let moe_p = p
                    .moe
                    .as_ref()
                    .expect("MoE params exist when LayerKind::Moe exists");
                let names = moe_names(source, moe_p.latent().is_some(), moe_p.has_shared());
                map_moe_layer(&mut rows.map, store, &names, l, moe_p.experts())
                    .map_err(|err| rows.error(err))?;
            }
        }
    }
    Ok(rows.finish())
}

#[derive(Debug)]
enum Mixer {
    Mamba(Box<Mamba2Weights>),
    Attention(Box<AttentionWeights>),
    Mlp(Box<PlainMlpWeights>),
    Moe(Box<MoeWeights>),
}

#[derive(Debug)]
struct Layer {
    norm: Weight,
    mixer: Mixer,
}

/// The built Nemotron-H / Nemotron-3 model: config, name-resolved weights, the stack-level tensors
/// and one Mamba2 / attention / MLP / MoE layer each. Owns its weights; holds no per-request state.
#[derive(Debug)]
pub(crate) struct NemotronH {
    params: NemotronHConfig,
    weights: WeightMap,
    stack: StackWeights,
    layers: Vec<Layer>,
    config: ModelConfig,
    schema: ModelSchema,
}

fn build(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    let p = NemotronHConfig::from_raw(raw)?;
    let weights = weights_of(&p, raw.source(), store)?;
    let weight_error = |e: WeightError| e.for_family(FAMILY);
    let stack = StackWeights::new(&weights, p.vocab, p.width).map_err(weight_error)?;
    let layers = p
        .kinds
        .iter()
        .enumerate()
        .map(|(l, kind)| {
            let mixer = match kind {
                LayerKind::Mamba => Mixer::Mamba(Box::new(Mamba2Weights::new(
                    &weights, l, p.width, &p.mamba,
                )?)),
                LayerKind::Attention => Mixer::Attention(Box::new(AttentionWeights::new(
                    &weights,
                    l,
                    p.width,
                    &p.attention,
                )?)),
                LayerKind::Mlp => Mixer::Mlp(Box::new(PlainMlpWeights::new(
                    &weights,
                    l,
                    p.width,
                    p.mlp_inter,
                    false,
                )?)),
                LayerKind::Moe => Mixer::Moe(Box::new(MoeWeights::new(
                    &weights,
                    l,
                    p.moe.as_ref().expect("MoE params exist"),
                )?)),
            };
            Ok(Layer {
                norm: Weight::new(
                    &weights,
                    WeightId::layer(l, WeightRole::Norm(NormRole::Attn)),
                    &[p.width],
                )?,
                mixer,
            })
        })
        .collect::<Result<Vec<_>, WeightError>>()
        .map_err(weight_error)?;
    let mut step = decoder_program(p.vocab);
    if p.kinds.contains(&LayerKind::Mamba) {
        step = step.carrying(StateSpec::recurrent("mamba2"));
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
    Ok(ModelParts::new(Box::new(NemotronH {
        params: p,
        weights,
        stack,
        layers,
        config,
        schema,
    })))
}

impl Model for NemotronH {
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
                let h = norm(b, x, &layer.norm, p.norm)?;
                let y = match &layer.mixer {
                    Mixer::Mamba(w) => mamba2(b, &step, l, h, w, &p.mamba)?,
                    Mixer::Attention(w) => attention(b, &step, l, h, w, &p.attention)?,
                    Mixer::Mlp(w) => relu2_mlp(b, h, w)?,
                    Mixer::Moe(w) => {
                        moe(b, &step, l, h, None, w, p.moe.as_ref().expect("MoE params"))?
                    }
                };
                Ok::<_, TraceError>(b.binary(ElementwiseBinOp::Add, x, y)?)
            },
        )?;
        Ok(step.finish(b, logits)?)
    }
}

#[cfg(test)]
mod tests {
    use crate::test_support::families::nemotron_h::*;
    use poot_graph_ir::Slot;
    use poot_graph_plan::{WeightFormats, bind_packed_weights};
    use poot_load::gguf::GgufValue;
    use poot_weights::HandleFormat;
    use serde_json::json;

    use super::*;
    use crate::components::standard::oracle::{eval, run_step};
    use crate::components::testing::{
        CAP, GGML_F32, GGML_Q8_0, assert_chunked_prefill_equals_decode,
        assert_missing_weight_is_named, build, close, close_all, decoded, f32_entry, gguf_tensor,
        greedy_tokens, q8_0_store, read_back_owned, step_shape, values,
    };
    use crate::model::{LogitRows, StepShape};
    use crate::registry::{Fixture, Registry};

    fn gguf_of_hf(fx: &Fixture, append_nextn: bool) -> (GgufIndex, WeightStore) {
        let c = &fx.config;
        let n = |f: &str| Fixture::count(c, f);
        let opt = |f: &str| c.get(f).and_then(|v| v.as_u64()).map(|v| v as usize);
        let chars: Vec<char> = c["hybrid_override_pattern"]
            .as_str()
            .unwrap()
            .chars()
            .collect();
        let has_moe = chars.contains(&'E');
        let arch = if has_moe {
            "nemotron_h_moe"
        } else {
            "nemotron_h"
        };

        let (vocab, w) = (n("vocab_size"), n("hidden_size"));
        let inter = opt("intermediate_size").unwrap_or(0);
        let (m_heads, m_hd, state, groups, kernel) = (
            n("mamba_num_heads"),
            n("mamba_head_dim"),
            n("ssm_state_size"),
            n("n_groups"),
            n("conv_kernel"),
        );
        let inner = m_heads * m_hd;
        let conv = inner + 2 * groups * state;
        let aq = n("num_attention_heads");
        let akv = n("num_key_value_heads");
        let ad = opt("attention_head_dim")
            .or_else(|| opt("head_dim"))
            .unwrap_or(w / aq);
        let eps = c
            .get("rms_norm_eps")
            .or_else(|| c.get("norm_eps"))
            .or_else(|| c.get("layer_norm_epsilon"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;

        let moe_inter = opt("moe_intermediate_size").unwrap_or(0);
        let mut ff_arr: Vec<GgufValue> = chars
            .iter()
            .map(|ch| match ch {
                '-' => GgufValue::U32(inter as u32),
                'E' => GgufValue::U32(moe_inter as u32),
                _ => GgufValue::U32(0),
            })
            .collect();
        let mut kv_arr: Vec<GgufValue> = chars
            .iter()
            .map(|ch| match ch {
                '*' => GgufValue::U32(akv as u32),
                _ => GgufValue::U32(0),
            })
            .collect();
        let trunk = chars.len();
        let total_blocks = if append_nextn {
            ff_arr.push(GgufValue::U32(moe_inter.max(inter).max(1) as u32));
            kv_arr.push(GgufValue::U32(akv as u32));
            trunk + 1
        } else {
            trunk
        };

        let tokens = (0..vocab)
            .map(|i| GgufValue::Str(format!("tok{i}")))
            .collect();
        let u = |v: usize| GgufValue::U32(v as u32);
        let mut kvs: Vec<(String, GgufValue)> = vec![
            ("general.architecture".into(), GgufValue::Str(arch.into())),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
            (
                "tokenizer.ggml.eos_token_id".into(),
                u(opt("eos_token_id").unwrap_or(2)),
            ),
            (
                "tokenizer.ggml.bos_token_id".into(),
                u(opt("bos_token_id").unwrap_or(1)),
            ),
            (format!("{arch}.block_count"), u(total_blocks)),
            (
                format!("{arch}.context_length"),
                u(n("max_position_embeddings")),
            ),
            (format!("{arch}.embedding_length"), u(w)),
            (
                format!("{arch}.feed_forward_length"),
                GgufValue::Array(ff_arr),
            ),
            (format!("{arch}.attention.head_count"), u(aq)),
            (
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Array(kv_arr),
            ),
            (format!("{arch}.attention.key_length"), u(ad)),
            (format!("{arch}.attention.value_length"), u(ad)),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                GgufValue::F32(eps),
            ),
            (format!("{arch}.ssm.conv_kernel"), u(kernel)),
            (format!("{arch}.ssm.state_size"), u(state)),
            (format!("{arch}.ssm.group_count"), u(groups)),
            (format!("{arch}.ssm.inner_size"), u(inner)),
            (format!("{arch}.ssm.time_step_rank"), u(m_heads)),
        ];
        if append_nextn {
            kvs.push((
                crate::components::gdn_names::converter::nextn_key(arch),
                u(1),
            ));
        }
        if has_moe {
            let experts = n("n_routed_experts");
            let top_k = n("num_experts_per_tok");
            let shared_count = opt("n_shared_experts").unwrap_or(1);
            let shared_inter = opt("moe_shared_expert_intermediate_size").unwrap_or(0);
            let scale = c
                .get("routed_scaling_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let norm_topk = c
                .get("norm_topk_prob")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let n_group = opt("n_group").unwrap_or(1);
            let topk_group = opt("topk_group").unwrap_or(1);
            kvs.extend([
                (format!("{arch}.expert_count"), u(experts)),
                (format!("{arch}.expert_used_count"), u(top_k)),
                (format!("{arch}.expert_feed_forward_length"), u(moe_inter)),
                (format!("{arch}.expert_shared_count"), u(shared_count)),
                (
                    format!("{arch}.expert_shared_feed_forward_length"),
                    u(shared_inter),
                ),
                (
                    format!("{arch}.expert_weights_norm"),
                    GgufValue::Bool(norm_topk),
                ),
                (
                    format!("{arch}.expert_weights_scale"),
                    GgufValue::F32(scale),
                ),
                (format!("{arch}.expert_group_count"), u(n_group)),
                (format!("{arch}.expert_group_used_count"), u(topk_group)),
            ]);
            if let Some(lat) = opt("moe_latent_size") {
                kvs.push((format!("{arch}.moe_latent_size"), u(lat)));
            }
        }

        let read = |key: &str| values(fx.store.get(key).unwrap_or_else(|| panic!("missing {key}")));
        let mut store = WeightStore::builder();
        let mut put = |key: String, shape: Vec<usize>, vals: Vec<f32>| {
            store.insert(key, f32_entry(shape, &vals)).unwrap();
        };
        let copy_to =
            |put: &mut dyn FnMut(String, Vec<usize>, Vec<f32>), dst: String, src: &str| {
                let entry = fx.store.get(src).unwrap_or_else(|| panic!("missing {src}"));
                put(dst, entry.shape(), values(entry));
            };

        copy_to(
            &mut put,
            "token_embd.weight".into(),
            "backbone.embeddings.weight",
        );
        copy_to(
            &mut put,
            "output_norm.weight".into(),
            "backbone.norm_f.weight",
        );
        if fx.store.contains("lm_head.weight") {
            copy_to(&mut put, "output.weight".into(), "lm_head.weight");
        }

        for (l, ch) in chars.iter().enumerate() {
            let hf = |s: &str| format!("backbone.layers.{l}.{s}");
            let gg = |s: &str| format!("blk.{l}.{s}");
            copy_to(&mut put, gg("attn_norm.weight"), &hf("norm.weight"));
            match ch {
                'M' => {
                    copy_to(&mut put, gg("ssm_in.weight"), &hf("mixer.in_proj.weight"));
                    put(
                        gg("ssm_conv1d.weight"),
                        vec![conv, kernel],
                        read(&hf("mixer.conv1d.weight")),
                    );
                    if fx.store.contains(&hf("mixer.conv1d.bias")) {
                        copy_to(&mut put, gg("ssm_conv1d.bias"), &hf("mixer.conv1d.bias"));
                    }
                    copy_to(&mut put, gg("ssm_dt.bias"), &hf("mixer.dt_bias"));
                    let neg_a: Vec<f32> = read(&hf("mixer.A_log"))
                        .into_iter()
                        .map(|a| -a.exp())
                        .collect();
                    put(gg("ssm_a"), vec![m_heads, 1], neg_a);
                    put(gg("ssm_d"), vec![m_heads, 1], read(&hf("mixer.D")));
                    put(
                        gg("ssm_norm.weight"),
                        vec![groups, inner / groups],
                        read(&hf("mixer.norm.weight")),
                    );
                    copy_to(&mut put, gg("ssm_out.weight"), &hf("mixer.out_proj.weight"));
                }
                '*' => {
                    copy_to(&mut put, gg("attn_q.weight"), &hf("mixer.q_proj.weight"));
                    copy_to(&mut put, gg("attn_k.weight"), &hf("mixer.k_proj.weight"));
                    copy_to(&mut put, gg("attn_v.weight"), &hf("mixer.v_proj.weight"));
                    copy_to(
                        &mut put,
                        gg("attn_output.weight"),
                        &hf("mixer.o_proj.weight"),
                    );
                }
                'E' => {
                    let experts = n("n_routed_experts");
                    let latent = opt("moe_latent_size");
                    let expert_w = latent.unwrap_or(w);
                    copy_to(
                        &mut put,
                        gg("ffn_gate_inp.weight"),
                        &hf("mixer.gate.weight"),
                    );
                    copy_to(
                        &mut put,
                        gg("exp_probs_b.bias"),
                        &hf("mixer.gate.e_score_correction_bias"),
                    );
                    if latent.is_some() {
                        copy_to(
                            &mut put,
                            gg("ffn_latent_down.weight"),
                            &hf("mixer.fc1_latent_proj.weight"),
                        );
                        copy_to(
                            &mut put,
                            gg("ffn_latent_up.weight"),
                            &hf("mixer.fc2_latent_proj.weight"),
                        );
                    }
                    let up_stack: Vec<f32> = (0..experts)
                        .flat_map(|e| read(&hf(&format!("mixer.experts.{e}.up_proj.weight"))))
                        .collect();
                    let down_stack: Vec<f32> = (0..experts)
                        .flat_map(|e| read(&hf(&format!("mixer.experts.{e}.down_proj.weight"))))
                        .collect();
                    put(
                        gg("ffn_up_exps.weight"),
                        vec![experts, moe_inter, expert_w],
                        up_stack,
                    );
                    put(
                        gg("ffn_down_exps.weight"),
                        vec![experts, expert_w, moe_inter],
                        down_stack,
                    );
                    if opt("n_shared_experts").unwrap_or(1) > 0 {
                        copy_to(
                            &mut put,
                            gg("ffn_up_shexp.weight"),
                            &hf("mixer.shared_experts.up_proj.weight"),
                        );
                        copy_to(
                            &mut put,
                            gg("ffn_down_shexp.weight"),
                            &hf("mixer.shared_experts.down_proj.weight"),
                        );
                    }
                }
                _ => {
                    copy_to(&mut put, gg("ffn_up.weight"), &hf("mixer.up_proj.weight"));
                    copy_to(
                        &mut put,
                        gg("ffn_down.weight"),
                        &hf("mixer.down_proj.weight"),
                    );
                }
            }
        }

        if append_nextn {
            crate::components::gdn_names::converter::write_nextn_block(w, trunk, &mut put);
        }

        let built_store = store.build();
        let tensors: Vec<_> = built_store
            .iter()
            .map(|(k, entry)| gguf_tensor(k.as_str(), entry))
            .collect();
        read_back_owned(&kvs, &tensors)
    }

    fn model_of(config: &serde_json::Value, store: &WeightStore) -> Box<dyn Model> {
        let raw = RawConfig::HfJson {
            config,
            generation: None,
            preprocessor: None,
        };
        build(&ENTRY, &raw, store)
    }

    /// Independent f64 full-stack reference for a Nemotron-H / Nemotron-3 checkpoint (`M`, `*`,
    /// `-`, and `E` including latent MoE, shared `relu2` expert, sigmoid selection-biased
    /// group-limited router, and per-group gated Mamba2 RMSNorm).
    fn f64_reference_logits(fx: &Fixture, prompt: &[i32]) -> Vec<f32> {
        let c = &fx.config;
        let n = |f: &str| Fixture::count(c, f);
        let opt = |f: &str| c.get(f).and_then(|v| v.as_u64()).map(|v| v as usize);
        let vocab = n("vocab_size");
        let w = n("hidden_size");
        let eps = c
            .get("rms_norm_eps")
            .or_else(|| c.get("norm_eps"))
            .or_else(|| c.get("layer_norm_epsilon"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5);
        let read = |key: &str| -> Vec<f64> {
            values(fx.store.get(key).unwrap_or_else(|| panic!("missing {key}")))
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let rmsnorm = |x: &[f64], scale: &[f64]| -> Vec<f64> {
            let d = scale.len();
            let ms = x.iter().map(|v| v * v).sum::<f64>() / d as f64;
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(scale).map(|(v, s)| v * inv * s).collect()
        };
        let matvec = |weight: &[f64], out_d: usize, in_d: usize, x: &[f64]| -> Vec<f64> {
            (0..out_d)
                .map(|o| {
                    weight[o * in_d..(o + 1) * in_d]
                        .iter()
                        .zip(x)
                        .map(|(wv, xv)| wv * xv)
                        .sum()
                })
                .collect()
        };
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let relu2 = |v: f64| {
            let r = v.max(0.0);
            r * r
        };

        let emb = read("backbone.embeddings.weight");
        let t_len = prompt.len();
        let mut xs: Vec<Vec<f64>> = prompt
            .iter()
            .map(|&tok| {
                let row = tok as usize;
                emb[row * w..(row + 1) * w].to_vec()
            })
            .collect();

        let pattern = c["hybrid_override_pattern"].as_str().unwrap();
        let (m_heads, m_hd, m_state, m_groups, kernel) = (
            n("mamba_num_heads"),
            n("mamba_head_dim"),
            n("ssm_state_size"),
            n("n_groups"),
            n("conv_kernel"),
        );
        let inner = m_heads * m_hd;
        let conv_ch = inner + 2 * m_groups * m_state;
        let (aq, akv) = (n("num_attention_heads"), n("num_key_value_heads"));
        let ad = opt("attention_head_dim")
            .or_else(|| opt("head_dim"))
            .unwrap_or(w / aq);

        for (l, kind) in pattern.chars().enumerate() {
            let k = |s: &str| format!("backbone.layers.{l}.{s}");
            let ln_w = read(&k("norm.weight"));
            let hs: Vec<Vec<f64>> = xs.iter().map(|x| rmsnorm(x, &ln_w)).collect();
            let ys: Vec<Vec<f64>> = match kind {
                'M' => {
                    let in_proj = read(&k("mixer.in_proj.weight"));
                    let conv_w = read(&k("mixer.conv1d.weight"));
                    let conv_b = if fx.store.contains(&k("mixer.conv1d.bias")) {
                        read(&k("mixer.conv1d.bias"))
                    } else {
                        vec![0.0; conv_ch]
                    };
                    let dt_bias = read(&k("mixer.dt_bias"));
                    let a_log = read(&k("mixer.A_log"));
                    let d_skip = read(&k("mixer.D"));
                    let norm_w = read(&k("mixer.norm.weight"));
                    let out_proj = read(&k("mixer.out_proj.weight"));
                    let total_in = inner + conv_ch + m_heads;

                    let mut zs = Vec::with_capacity(t_len);
                    let mut xbcs = Vec::with_capacity(t_len);
                    let mut dts = Vec::with_capacity(t_len);
                    for h in &hs {
                        let proj = matvec(&in_proj, total_in, w, h);
                        zs.push(proj[0..inner].to_vec());
                        xbcs.push(proj[inner..inner + conv_ch].to_vec());
                        dts.push(proj[inner + conv_ch..total_in].to_vec());
                    }
                    let mut ssm = vec![0.0f64; m_heads * m_state * m_hd];
                    let mut outs = Vec::with_capacity(t_len);
                    let group_w = inner / m_groups;
                    let heads_per_group = m_heads / m_groups;
                    for t in 0..t_len {
                        let mut conv_act = vec![0.0f64; conv_ch];
                        for ch in 0..conv_ch {
                            let mut acc = conv_b[ch];
                            for tap in 0..kernel {
                                let src_t = (t + 1).checked_sub(kernel - tap);
                                if let Some(st) = src_t {
                                    acc += xbcs[st][ch] * conv_w[ch * kernel + tap];
                                }
                            }
                            conv_act[ch] = silu(acc);
                        }
                        let x_part = &conv_act[0..inner];
                        let b_part = &conv_act[inner..inner + m_groups * m_state];
                        let c_part = &conv_act[inner + m_groups * m_state..conv_ch];
                        let mut y_tok = vec![0.0f64; inner];
                        for head in 0..m_heads {
                            let grp = head / heads_per_group;
                            let b_vec = &b_part[grp * m_state..(grp + 1) * m_state];
                            let c_vec = &c_part[grp * m_state..(grp + 1) * m_state];
                            let raw_dt = dts[t][head] + dt_bias[head];
                            let delta = if raw_dt > 20.0 {
                                raw_dt
                            } else {
                                (1.0 + raw_dt.exp()).ln()
                            };
                            let decay = (delta * (-a_log[head].exp())).exp();
                            for d in 0..m_hd {
                                let x_val = x_part[head * m_hd + d];
                                let mut acc = d_skip[head] * x_val;
                                for s in 0..m_state {
                                    let idx = (head * m_state + s) * m_hd + d;
                                    ssm[idx] = decay * ssm[idx] + delta * b_vec[s] * x_val;
                                    acc += c_vec[s] * ssm[idx];
                                }
                                y_tok[head * m_hd + d] = acc * silu(zs[t][head * m_hd + d]);
                            }
                        }
                        let mut normed = Vec::with_capacity(inner);
                        for grp in 0..m_groups {
                            let slice = &y_tok[grp * group_w..(grp + 1) * group_w];
                            let scale = &norm_w[grp * group_w..(grp + 1) * group_w];
                            normed.extend(rmsnorm(slice, scale));
                        }
                        outs.push(matvec(&out_proj, w, inner, &normed));
                    }
                    outs
                }
                '*' => {
                    let wq = read(&k("mixer.q_proj.weight"));
                    let wk = read(&k("mixer.k_proj.weight"));
                    let wv = read(&k("mixer.v_proj.weight"));
                    let wo = read(&k("mixer.o_proj.weight"));
                    let qs: Vec<Vec<f64>> = hs.iter().map(|h| matvec(&wq, aq * ad, w, h)).collect();
                    let ks: Vec<Vec<f64>> =
                        hs.iter().map(|h| matvec(&wk, akv * ad, w, h)).collect();
                    let vs: Vec<Vec<f64>> =
                        hs.iter().map(|h| matvec(&wv, akv * ad, w, h)).collect();
                    let scale = 1.0 / (ad as f64).sqrt();
                    let rep = aq / akv;
                    (0..t_len)
                        .map(|t| {
                            let mut ctx = vec![0.0f64; aq * ad];
                            for head in 0..aq {
                                let kv_h = head / rep;
                                let q = &qs[t][head * ad..(head + 1) * ad];
                                let scores: Vec<f64> = (0..=t)
                                    .map(|j| {
                                        let kj = &ks[j][kv_h * ad..(kv_h + 1) * ad];
                                        q.iter().zip(kj).map(|(a, b)| a * b).sum::<f64>() * scale
                                    })
                                    .collect();
                                let max_s =
                                    scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                let exps: Vec<f64> =
                                    scores.iter().map(|s| (s - max_s).exp()).collect();
                                let sum_e: f64 = exps.iter().sum();
                                for (j, e_val) in exps.into_iter().enumerate() {
                                    let prob = e_val / sum_e;
                                    let vj = &vs[j][kv_h * ad..(kv_h + 1) * ad];
                                    for d in 0..ad {
                                        ctx[head * ad + d] += prob * vj[d];
                                    }
                                }
                            }
                            matvec(&wo, w, aq * ad, &ctx)
                        })
                        .collect()
                }
                '-' => {
                    let inter = n("intermediate_size");
                    let up = read(&k("mixer.up_proj.weight"));
                    let down = read(&k("mixer.down_proj.weight"));
                    hs.iter()
                        .map(|h| {
                            let u: Vec<f64> =
                                matvec(&up, inter, w, h).into_iter().map(relu2).collect();
                            matvec(&down, w, inter, &u)
                        })
                        .collect()
                }
                'E' => {
                    let experts = n("n_routed_experts");
                    let top_k = n("num_experts_per_tok");
                    let moe_inter = n("moe_intermediate_size");
                    let latent = opt("moe_latent_size");
                    let expert_w = latent.unwrap_or(w);
                    let n_group = opt("n_group").unwrap_or(1);
                    let topk_group = opt("topk_group").unwrap_or(1);
                    let norm_topk = c
                        .get("norm_topk_prob")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let routed_scale = c
                        .get("routed_scaling_factor")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0);
                    let router_w = read(&k("mixer.gate.weight"));
                    let router_b = read(&k("mixer.gate.e_score_correction_bias"));
                    let lat_down = latent.map(|_| read(&k("mixer.fc1_latent_proj.weight")));
                    let lat_up = latent.map(|_| read(&k("mixer.fc2_latent_proj.weight")));
                    let exp_up: Vec<Vec<f64>> = (0..experts)
                        .map(|e| read(&k(&format!("mixer.experts.{e}.up_proj.weight"))))
                        .collect();
                    let exp_down: Vec<Vec<f64>> = (0..experts)
                        .map(|e| read(&k(&format!("mixer.experts.{e}.down_proj.weight"))))
                        .collect();
                    let shared = (opt("n_shared_experts").unwrap_or(1) > 0).then(|| {
                        (
                            n("moe_shared_expert_intermediate_size"),
                            read(&k("mixer.shared_experts.up_proj.weight")),
                            read(&k("mixer.shared_experts.down_proj.weight")),
                        )
                    });

                    hs.iter()
                        .map(|h| {
                            let logits = matvec(&router_w, experts, w, h);
                            let scores: Vec<f64> =
                                logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                            let mut choice: Vec<f64> =
                                scores.iter().zip(&router_b).map(|(s, b)| s + b).collect();
                            if n_group > 1 {
                                let g_size = experts / n_group;
                                let mut g_scores: Vec<(usize, f64)> = (0..n_group)
                                    .map(|g| {
                                        let mut vals =
                                            choice[g * g_size..(g + 1) * g_size].to_vec();
                                        vals.sort_by(|a, b| b.total_cmp(a));
                                        (g, vals[0] + vals[1])
                                    })
                                    .collect();
                                g_scores.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                let mut keep_group = vec![false; n_group];
                                for &(g, _) in &g_scores[..topk_group] {
                                    keep_group[g] = true;
                                }
                                for (e, val) in choice.iter_mut().enumerate() {
                                    if !keep_group[e / g_size] {
                                        *val = f64::NEG_INFINITY;
                                    }
                                }
                            }
                            let mut order: Vec<usize> = (0..experts).collect();
                            order.sort_by(|&a, &b| {
                                choice[b].total_cmp(&choice[a]).then_with(|| a.cmp(&b))
                            });
                            let selected = &order[..top_k];
                            let mut weights: Vec<f64> =
                                selected.iter().map(|&e| scores[e]).collect();
                            if norm_topk {
                                let denom: f64 = weights.iter().sum::<f64>() + 1e-20;
                                for wt in &mut weights {
                                    *wt /= denom;
                                }
                            }
                            for wt in &mut weights {
                                *wt *= routed_scale;
                            }

                            let expert_in = match &lat_down {
                                Some(ld) => matvec(ld, expert_w, w, h),
                                None => h.clone(),
                            };
                            let mut acc_routed = vec![0.0f64; expert_w];
                            for (&e, &wt) in selected.iter().zip(&weights) {
                                let u: Vec<f64> =
                                    matvec(&exp_up[e], moe_inter, expert_w, &expert_in)
                                        .into_iter()
                                        .map(relu2)
                                        .collect();
                                let d = matvec(&exp_down[e], expert_w, moe_inter, &u);
                                for (dst, dv) in acc_routed.iter_mut().zip(d) {
                                    *dst += wt * dv;
                                }
                            }
                            let mut out = match &lat_up {
                                Some(lu) => matvec(lu, w, expert_w, &acc_routed),
                                None => acc_routed,
                            };
                            if let Some((sh_inter, sh_up, sh_down)) = &shared {
                                let su: Vec<f64> = matvec(sh_up, *sh_inter, w, h)
                                    .into_iter()
                                    .map(relu2)
                                    .collect();
                                let sd = matvec(sh_down, w, *sh_inter, &su);
                                for (dst, sv) in out.iter_mut().zip(sd) {
                                    *dst += sv;
                                }
                            }
                            out
                        })
                        .collect()
                }
                other => panic!("unknown layer kind {other}"),
            };
            for (x, y) in xs.iter_mut().zip(ys) {
                for (xv, yv) in x.iter_mut().zip(y) {
                    *xv += yv;
                }
            }
        }

        let norm_f = read("backbone.norm_f.weight");
        let head = if fx.store.contains("lm_head.weight") {
            read("lm_head.weight")
        } else {
            emb
        };
        xs.into_iter()
            .flat_map(|x| {
                let normed = rmsnorm(&x, &norm_f);
                matvec(&head, vocab, w, &normed)
                    .into_iter()
                    .map(|v| v as f32)
            })
            .collect()
    }

    /// Prefill of six tokens equals two prefills of three equals prefill of three then
    /// three decode steps equals six decode steps, at every logit and every carried state element,
    /// across dense (`M*M-`), non-latent MoE (`MEM*`), and latent MoE (`MEM*` with `moe_latent_size`).
    #[test]
    fn chunked_prefill_continuing_from_the_carried_state_equals_token_by_token_decode() {
        for fx in [fixture(), moe_fixture(), latent_moe_fixture()] {
            assert_chunked_prefill_equals_decode(&*model_of(&fx.config, &fx.store), &fx.store);
        }
    }

    /// Dense, non-latent MoE, and latent MoE full-stack models match the
    /// independent f64 reference across multi-token prefill.
    #[test]
    fn dense_moe_and_latent_moe_match_independent_f64_reference() {
        let prompt = [3, 17, 40, 8, 25];
        for (label, fx) in [
            ("dense", fixture()),
            ("nemotron_h_moe", moe_fixture()),
            ("latent_moe", latent_moe_fixture()),
        ] {
            let model = model_of(&fx.config, &fx.store);
            let shape = StepShape::new(
                NonZeroUsize::MIN,
                NonZeroUsize::new(prompt.len()).unwrap(),
                NonZeroUsize::new(CAP).unwrap(),
            )
            .with_logits(LogitRows::All);
            let g = model
                .trace(
                    &StepSpec::step(shape),
                    poot_graph_ir::TraceLimits::for_tests(),
                )
                .unwrap();
            let g =
                bind_packed_weights(&g, &WeightFormats::from_weight_map(model.weights())).unwrap();
            let zeros: Vec<Vec<f32>> = g
                .state()
                .map(|(si, _)| vec![0.0; g.aval(si).numel()])
                .collect();
            let state_refs: Vec<&[f32]> = zeros.iter().map(Vec::as_slice).collect();
            let pos: Vec<i32> = (0..prompt.len() as i32).collect();
            let (got, _) = eval(
                &g,
                &fx.store,
                model.weights(),
                &[],
                &[(Slot::Token, &prompt), (Slot::Pos, &pos)],
                &state_refs,
            );
            let want = f64_reference_logits(&fx, &prompt);
            assert_eq!(got.len(), want.len(), "{label}");
            let max_diff = poot_test_util::max_abs_error(&got, &want);
            assert!(
                max_diff < 5e-4,
                "{label}: max abs diff vs f64 reference is {max_diff}"
            );
        }
    }

    /// HF and GGUF representations (`nemotron_h` and `nemotron_h_moe`, including trailing MTP
    /// blocks ignored by trunk tracing) build identical logits and states over the same logical
    /// weights.
    #[test]
    fn gguf_equals_the_hf_body_for_dense_moe_and_latent_moe() {
        let prompt = [3, 17, 40, 8];
        for (label, fx, append_nextn) in [
            ("dense", fixture(), false),
            ("nemotron_h_moe", moe_fixture(), false),
            ("latent_moe_with_mtp", latent_moe_fixture(), true),
        ] {
            let hf_model = model_of(&fx.config, &fx.store);
            let (gguf, gguf_store) = gguf_of_hf(&fx, append_nextn);
            let gguf_model = Registry::builtin()
                .unwrap()
                .build(&RawConfig::Gguf(&gguf), &gguf_store)
                .unwrap_or_else(|e| panic!("{label}: {e}"))
                .model;
            let (hf_logits, hf_state) = run_step(&*hf_model, &fx.store, CAP, &prompt, 0, &[]);
            let (gg_logits, gg_state) = run_step(&*gguf_model, &gguf_store, CAP, &prompt, 0, &[]);
            close(&gg_logits, &hf_logits);
            close_all(&gg_state, &hf_state);
            let (hf_dec, _) = run_step(&*hf_model, &fx.store, CAP, &[11], 4, &hf_state);
            let (gg_dec, _) = run_step(&*gguf_model, &gguf_store, CAP, &[11], 4, &gg_state);
            close(&gg_dec, &hf_dec);
        }
    }

    /// Real serialized GGUF container round-trip through `write_gguf` + `GgufIndex::parse` +
    /// `read_gguf` with 3-D quantized `Q4_K` and `Q8_0` stacked routed experts
    /// (`blk.{l}.ffn_{up,down}_exps.weight`), quantized `ffn_latent_{down,up}.weight`, and
    /// quantized attention/SSM/shared-expert projections.
    #[test]
    fn serialized_gguf_with_3d_q4_k_and_q8_0_experts_loads_and_matches_decoded_f32() {
        use poot_quant::{SourceRole, WeightFormat};

        const GGML_Q4_K: u32 = 12;

        // `Q4_K` super-blocks have `K` divisible by 256, so use hidden_size = 256 and
        // moe_latent_size = 256 (`moe_intermediate_size = 256`) to pack every 2-D and 3-D tensor.
        let cfg = json!({
            "model_type": "nemotron_h",
            "vocab_size": 32,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 3,
            "hybrid_override_pattern": "ME*",
            "mamba_num_heads": 8,
            "mamba_head_dim": 32,
            "ssm_state_size": 16,
            "n_groups": 2,
            "conv_kernel": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 256,
            "moe_latent_size": 256,
            "n_shared_experts": 1,
            "moe_shared_expert_intermediate_size": 256,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": true,
            "n_group": 2,
            "topk_group": 1,
            "norm_eps": 1e-5,
            "max_position_embeddings": 32,
            "tie_word_embeddings": true,
            "eos_token_id": 2,
        });
        let fx = Fixture::bf16(cfg.clone(), hf_shapes(&cfg));
        let (_, dense_gguf_store) = gguf_of_hf(&fx, false);

        let arch = "nemotron_h_moe";
        let u = |v: u32| GgufValue::U32(v);
        let tokens = (0..32).map(|i| GgufValue::Str(format!("t{i}"))).collect();
        let kvs: Vec<(String, GgufValue)> = vec![
            ("general.architecture".into(), GgufValue::Str(arch.into())),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
            ("tokenizer.ggml.eos_token_id".into(), u(2)),
            ("tokenizer.ggml.bos_token_id".into(), u(1)),
            (format!("{arch}.block_count"), u(3)),
            (format!("{arch}.context_length"), u(32)),
            (format!("{arch}.embedding_length"), u(256)),
            (
                format!("{arch}.feed_forward_length"),
                GgufValue::Array(vec![u(0), u(256), u(0)]),
            ),
            (format!("{arch}.attention.head_count"), u(4)),
            (
                format!("{arch}.attention.head_count_kv"),
                GgufValue::Array(vec![u(0), u(0), u(2)]),
            ),
            (format!("{arch}.attention.key_length"), u(64)),
            (format!("{arch}.attention.value_length"), u(64)),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                GgufValue::F32(1e-5),
            ),
            (format!("{arch}.ssm.conv_kernel"), u(4)),
            (format!("{arch}.ssm.state_size"), u(16)),
            (format!("{arch}.ssm.group_count"), u(2)),
            (format!("{arch}.ssm.inner_size"), u(256)),
            (format!("{arch}.ssm.time_step_rank"), u(8)),
            (format!("{arch}.expert_count"), u(4)),
            (format!("{arch}.expert_used_count"), u(2)),
            (format!("{arch}.expert_feed_forward_length"), u(256)),
            (format!("{arch}.expert_shared_count"), u(1)),
            (format!("{arch}.expert_shared_feed_forward_length"), u(256)),
            (format!("{arch}.expert_weights_norm"), GgufValue::Bool(true)),
            (format!("{arch}.expert_weights_scale"), GgufValue::F32(2.5)),
            (format!("{arch}.expert_group_count"), u(2)),
            (format!("{arch}.expert_group_used_count"), u(1)),
            (format!("{arch}.moe_latent_size"), u(256)),
        ];

        const GGML_Q5_0: u32 = 6;
        for (fmt_label, format, ggml_ty) in [
            ("q8_0", WeightFormat::Q8_0, GGML_Q8_0),
            ("q4_k", WeightFormat::Q4_K, GGML_Q4_K),
            ("q5_0", WeightFormat::Q5_0, GGML_Q5_0),
        ] {
            let mut raw_tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
            let mut seed = 100u64;
            for (key, entry) in dense_gguf_store.iter() {
                let s = key.as_str();
                let shape = entry.shape();
                let dims: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
                if s.ends_with("_exps.weight") {
                    let (experts, out_d, in_d) = (shape[0], shape[1], shape[2]);
                    let mut stacked_blocks = Vec::new();
                    for _ in 0..experts {
                        seed += 1;
                        let payload = poot_quant::test_support::packed::random_payload(
                            format,
                            [out_d, in_d],
                            seed,
                        );
                        stacked_blocks.extend_from_slice(payload.bytes(SourceRole::Blocks));
                    }
                    raw_tensors.push((s.to_string(), dims, ggml_ty, stacked_blocks));
                } else if (s == "token_embd.weight" || s.ends_with("in.weight"))
                    && format == WeightFormat::Q5_0
                    && shape.len() == 2
                {
                    let payload = poot_quant::test_support::encode::encode(
                        format,
                        shape[0],
                        shape[1],
                        &values(entry),
                    )
                    .unwrap();
                    raw_tensors.push((
                        s.to_string(),
                        dims,
                        ggml_ty,
                        payload.bytes(SourceRole::Blocks).to_vec(),
                    ));
                } else if (s.contains(".ffn_latent_")
                    || s.contains("_shexp.weight")
                    || s.contains(".attn_q.")
                    || s.contains(".attn_k.")
                    || s.contains(".attn_v.")
                    || s.contains(".attn_output."))
                    && shape.len() == 2
                {
                    seed += 1;
                    let payload = poot_quant::test_support::packed::random_payload(
                        format,
                        [shape[0], shape[1]],
                        seed,
                    );
                    raw_tensors.push((
                        s.to_string(),
                        dims,
                        ggml_ty,
                        payload.bytes(SourceRole::Blocks).to_vec(),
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
            let packed_model = build(&ENTRY, &raw, &loaded_store);
            let packed_count = packed_model
                .weights()
                .iter()
                .filter(|(_, _, h)| matches!(h.format, HandleFormat::Packed(_)))
                .count();
            assert!(
                packed_count >= 10,
                "{fmt_label}: expected packed 3-D experts + projections, got {packed_count}"
            );
            let ref_store = decoded(&loaded_store);
            let ref_model = build(&ENTRY, &raw, &ref_store);
            let (got, state) = run_step(&*packed_model, &loaded_store, CAP, &[1, 5, 9], 0, &[]);
            let (want, want_state) = run_step(&*ref_model, &ref_store, CAP, &[1, 5, 9], 0, &[]);
            close(&got, &want);
            close_all(&state, &want_state);
        }
    }

    /// The step carries the two caches of the attention layer and the conv window and SSM state of
    /// each Mamba2 layer, none for the MLP or MoE layers: the state of `M*M-` or `MEM*` is six values.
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
                "mamba2.l0.conv",
                "mamba2.l0.ssm",
                "kv.l1.k",
                "kv.l1.v",
                "mamba2.l2.conv",
                "mamba2.l2.ssm"
            ]
        );

        let moe_fx = latent_moe_fixture();
        let moe_model = model_of(&moe_fx.config, &moe_fx.store);
        let g_moe = moe_model
            .trace(
                &StepSpec::step(step_shape(1, CAP, LogitRows::Last)),
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .unwrap();
        let moe_names: Vec<String> = g_moe
            .state()
            .map(|(input, _)| g_moe.meta(input).name().unwrap().into_owned())
            .collect();
        assert_eq!(
            moe_names,
            [
                "mamba2.l0.conv",
                "mamba2.l0.ssm",
                "mamba2.l2.conv",
                "mamba2.l2.ssm",
                "kv.l3.k",
                "kv.l3.v",
            ]
        );
    }

    /// The `rows` of a step fold into the SSD op's head axis and the MoE router's flattened token
    /// axis without mixing their states: two rows with different prompts give each row's logits and
    /// state of the same prompt traced alone.
    #[test]
    fn two_rows_do_not_share_state() {
        for fx in [fixture(), latent_moe_fixture()] {
            let model = model_of(&fx.config, &fx.store);
            let prompts: [[i32; 3]; 2] = [[3, 17, 40], [8, 25, 11]];
            let single: Vec<_> = prompts
                .iter()
                .map(|p| run_step(&*model, &fx.store, CAP, p, 0, &[]))
                .collect();

            let shape = StepShape::new(
                std::num::NonZeroUsize::new(2).unwrap(),
                std::num::NonZeroUsize::new(3).unwrap(),
                std::num::NonZeroUsize::new(CAP).unwrap(),
            )
            .with_logits(LogitRows::All);
            let g = model
                .trace(
                    &StepSpec::step(shape),
                    poot_graph_ir::TraceLimits::for_tests(),
                )
                .unwrap();
            let g =
                bind_packed_weights(&g, &WeightFormats::from_weight_map(model.weights())).unwrap();
            let zeros: Vec<Vec<f32>> = g
                .state()
                .map(|(si, _)| vec![0.0; g.aval(si).numel()])
                .collect();
            let state: Vec<&[f32]> = zeros.iter().map(Vec::as_slice).collect();
            let tokens: Vec<i32> = prompts.concat();
            let pos: Vec<i32> = vec![0, 1, 2, 0, 1, 2];
            let (logits, states) = eval(
                &g,
                &fx.store,
                model.weights(),
                &[],
                &[(Slot::Token, &tokens), (Slot::Pos, &pos)],
                &state,
            );
            let vocab = model.config().vocab;
            for (row, (want, want_state)) in single.iter().enumerate() {
                close(&logits[row * 3 * vocab..(row + 1) * 3 * vocab], want);
                for (i, state) in states.iter().enumerate() {
                    let per_row = state.len() / 2;
                    close(&state[row * per_row..(row + 1) * per_row], &want_state[i]);
                }
            }
        }
    }

    /// The base, non-latent MoE, and latent MoE fixtures' 24 greedy tokens after
    /// the 7-token prompt match the independent f64 reference, with a safe top-2 logit margin at
    /// every step so GPU backends cannot flip an argmax.
    #[test]
    fn the_fixture_generates_the_tokens_the_runner_recorded() {
        const BASE_RECORDED: [u32; 24] = [
            30, 27, 29, 28, 22, 16, 19, 38, 37, 29, 32, 16, 35, 29, 31, 1, 25, 38, 36, 32, 35, 29,
            14, 27,
        ];
        const MOE_RECORDED: [u32; 24] = [
            20, 39, 19, 38, 45, 8, 31, 30, 45, 11, 31, 41, 12, 9, 29, 36, 7, 33, 44, 26, 6, 13, 20,
            6,
        ];
        const LATENT_MOE_RECORDED: [u32; 24] = [
            5, 3, 5, 19, 5, 24, 5, 46, 42, 36, 24, 5, 24, 46, 8, 10, 46, 38, 31, 36, 19, 16, 19, 0,
        ];
        let prompt = [3, 17, 40, 8, 25, 11, 2];
        let check_and_margin = |label: &str, fx: &Fixture, want: [u32; 24]| {
            let model = model_of(&fx.config, &fx.store);
            let got = greedy_tokens(&*model, &fx.store, &prompt, 24, 32);
            let vocab = model.config().vocab;
            let mut seq = prompt.to_vec();
            let mut min_margin = f32::INFINITY;
            for (step, &got_tok) in got.iter().enumerate() {
                let all_logits = f64_reference_logits(fx, &seq);
                let last = &all_logits[(seq.len() - 1) * vocab..];
                let mut sorted: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_margin = min_margin.min(sorted[0].1 - sorted[1].1);
                assert_eq!(
                    got_tok, sorted[0].0 as u32,
                    "{label} step {step}: oracle got {got_tok}, f64 ref got {}",
                    sorted[0].0
                );
                seq.push(sorted[0].0 as i32);
            }
            assert!(
                min_margin > 1e-3,
                "{label}: min top-2 logit margin {min_margin} is too narrow for cross-backend greedy parity"
            );
            assert_eq!(got, want, "{label}");
        };

        check_and_margin("nemotron_h", &fixture(), BASE_RECORDED);
        check_and_margin("nemotron_h/nemotron_h_moe", &moe_fixture(), MOE_RECORDED);
        check_and_margin(
            "nemotron_h/latent_moe",
            &latent_moe_fixture(),
            LATENT_MOE_RECORDED,
        );
    }

    /// Full published `NVIDIA-Nemotron-3-Nano-30B-A3B` (52 layers) and
    /// `NVIDIA-Nemotron-3-Super-120B-A12B` (88 trunk layers + 1 MTP) configs validate cleanly, and
    /// 3-layer `"ME*"` zero-weight models at their exact real hidden/expert/latent/Mamba2/GQA
    /// dimensions compile cleanly across all four GPU reference targets (`wgpu`, `Vulkan`, `ROCm`,
    /// `PTX`), reporting a typed `OversizedConstant` buffer-limit refusal only where a 2.82 GB
    /// 512-expert BF16 stack exceeds RADV/wgpu's 1.34 GB single-buffer binding limit.
    #[test]
    fn nemotron_3_nano_30b_and_super_120b_real_dims_compile_across_reference_targets_real_dims() {
        use poot_graph_plan::staged::StagedCompileError;
        use poot_graph_plan::{CompileError, CompileLimits, CompileOptions, LegalizeError, Target};
        use poot_target::{AmdArch, Backend};

        let nano_full = json!({
            "model_type": "nemotron_h",
            "vocab_size": 131072,
            "hidden_size": 2688,
            "intermediate_size": 1856,
            "num_hidden_layers": 52,
            "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "mamba_hidden_act": "silu",
            "use_conv_bias": true,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mlp_hidden_act": "relu2",
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856,
            "n_shared_experts": 1,
            "moe_shared_expert_intermediate_size": 3712,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1,
            "norm_eps": 1e-5,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "eos_token_id": 2
        });
        let super_full = json!({
            "model_type": "nemotron_h",
            "vocab_size": 131072,
            "hidden_size": 4096,
            "intermediate_size": 2688,
            "num_hidden_layers": 88,
            "hybrid_override_pattern": "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME",
            "mamba_num_heads": 128,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "mamba_hidden_act": "silu",
            "use_conv_bias": true,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mlp_hidden_act": "relu2",
            "n_routed_experts": 512,
            "num_experts_per_tok": 22,
            "moe_intermediate_size": 2688,
            "moe_latent_size": 1024,
            "n_shared_experts": 1,
            "moe_shared_expert_intermediate_size": 5376,
            "routed_scaling_factor": 5.0,
            "norm_topk_prob": true,
            "n_group": 1,
            "topk_group": 1,
            "num_nextn_predict_layers": 1,
            "mtp_hybrid_override_pattern": "*E",
            "norm_eps": 1e-5,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "eos_token_id": 2
        });

        let nano_parsed = NemotronHConfig::from_raw(&RawConfig::HfJson {
            config: &nano_full,
            generation: None,
            preprocessor: None,
        })
        .unwrap();
        assert_eq!(nano_parsed.kinds.len(), 52);
        assert_eq!(nano_parsed.moe.unwrap().latent(), None);

        let super_parsed = NemotronHConfig::from_raw(&RawConfig::HfJson {
            config: &super_full,
            generation: None,
            preprocessor: None,
        })
        .unwrap();
        assert_eq!(super_parsed.kinds.len(), 88);
        assert_eq!(super_parsed.moe.unwrap().latent(), Some(1024));

        let targets = [
            (
                "wgpu",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan),
                },
            ),
            (
                "Vulkan",
                Target::Gpu {
                    backend: Backend::SpirvVulkan,
                    caps: poot_test_util::device_caps::vulkan_rdna3_igpu(),
                },
            ),
            (
                "ROCm",
                Target::Gpu {
                    backend: Backend::AmdGcn(AmdArch::gfx1151()),
                    caps: poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(
                        AmdArch::gfx1151(),
                    )),
                },
            ),
            (
                "PTX",
                Target::Gpu {
                    backend: Backend::Nvptx,
                    caps: poot_test_util::device_caps::default_caps_for(Backend::Nvptx),
                },
            ),
        ];
        let options = CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);

        for (model_label, base_cfg) in [
            ("Nemotron-3-Nano-30B-A3B", nano_full),
            ("Nemotron-3-Super-120B-A12B", super_full),
        ] {
            let mut cfg = base_cfg;
            cfg["num_hidden_layers"] = json!(3);
            cfg["hybrid_override_pattern"] = json!("ME*");
            cfg["vocab_size"] = json!(1024);
            let fx = Fixture::zeroed_bf16(cfg.clone(), hf_shapes(&cfg));
            let model = model_of(&fx.config, &fx.store);
            for tokens in [1usize, 64] {
                let g = model
                    .trace(
                        &StepSpec::step(step_shape(tokens, 256, LogitRows::Last)),
                        poot_graph_ir::TraceLimits::for_tests(),
                    )
                    .unwrap();
                for (target_name, target) in &targets {
                    match poot_graph_plan::test_support::compile_single(&g, *target, &options) {
                        Ok(staged) => {
                            assert!(staged.stages().count() >= 1);
                        }
                        Err(StagedCompileError::Compile(CompileError::Legalize(err)))
                            if matches!(err.as_ref(), LegalizeError::OversizedConstant { .. })
                                && matches!(*target_name, "wgpu" | "Vulkan")
                                && model_label == "Nemotron-3-Super-120B-A12B" => {}
                        Err(other) => {
                            panic!("{model_label} tokens={tokens} on {target_name}: {other}")
                        }
                    }
                }
            }
        }
    }

    /// A store missing one required tensor, of any layer kind (including latent MoE
    /// `fc1_latent_proj` / `fc2_latent_proj`, router bias, routed experts, and shared experts),
    /// fails `Registry::build` with the typed missing-weight error naming it, before any trace.
    #[test]
    fn a_missing_required_tensor_is_named_before_any_trace() {
        let registry = Registry::builtin().unwrap();
        let fx = fixture();
        for removed in [
            "backbone.layers.0.mixer.in_proj.weight",
            "backbone.layers.0.mixer.A_log",
            "backbone.layers.2.mixer.conv1d.bias",
            "backbone.layers.2.mixer.out_proj.weight",
            "backbone.layers.1.mixer.k_proj.weight",
            "backbone.layers.3.mixer.down_proj.weight",
            "backbone.layers.1.norm.weight",
            "backbone.norm_f.weight",
            "backbone.embeddings.weight",
            "lm_head.weight",
        ] {
            assert_missing_weight_is_named(&registry, &fx, removed);
        }

        let latent_fx = latent_moe_fixture();
        for removed in [
            "backbone.layers.1.mixer.gate.weight",
            "backbone.layers.1.mixer.gate.e_score_correction_bias",
            "backbone.layers.1.mixer.fc1_latent_proj.weight",
            "backbone.layers.1.mixer.fc2_latent_proj.weight",
            "backbone.layers.1.mixer.experts.3.up_proj.weight",
            "backbone.layers.1.mixer.experts.2.down_proj.weight",
            "backbone.layers.1.mixer.shared_experts.up_proj.weight",
            "backbone.layers.1.mixer.shared_experts.down_proj.weight",
        ] {
            assert_missing_weight_is_named(&registry, &latent_fx, removed);
        }
    }

    /// The BF16 store and its Q8_0 copy trace through the one body and equal the same body over the
    /// store decoded to F32 across both dense and latent MoE checkpoints.
    #[test]
    fn bf16_and_q8_0_stores_trace_through_the_one_body() {
        for fx in [fixture(), latent_moe_fixture()] {
            let packable = |key: &str| {
                (key.ends_with("_proj.weight") || key.ends_with("gate.weight"))
                    && !key.contains("in_proj")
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
                let (want, want_state) =
                    run_step(&*reference, &reference_store, CAP, &prompt, 0, &[]);
                close(&got, &want);
                close_all(&state, &want_state);
                let (got, _) = run_step(&*model, &store, CAP, &[5], 4, &state);
                let (want, _) = run_step(&*reference, &reference_store, CAP, &[5], 4, &want_state);
                close(&got, &want);
            }
        }
    }

    fn config_error_of(config: &serde_json::Value) -> (&'static str, ConfigReason) {
        let raw = RawConfig::HfJson {
            config,
            generation: None,
            preprocessor: None,
        };
        match build_model(&raw, &fixture().store) {
            Err(ModelError::Config { field, reason, .. }) => (field, reason),
            other => panic!("{config}: expected a config error, got {other:?}"),
        }
    }

    fn build_model(raw: &RawConfig<'_>, store: &WeightStore) -> Result<Box<dyn Model>, ModelError> {
        (ENTRY.build)(raw, store).map(|parts| parts.model)
    }

    /// A pattern character the family does not know, a pattern whose length is not the layer
    /// count, invalid activations, `moe_latent_size == 0`, or invalid group routing bounds are
    /// typed config errors naming the field.
    #[test]
    fn a_config_nemotron_h_cannot_trace_is_a_typed_error_naming_the_field() {
        let cases: &[(&str, serde_json::Value, &str, ConfigReason)] = &[
            (
                "hybrid_override_pattern",
                json!("M*X-"),
                "hybrid_override_pattern",
                ConfigReason::Unsupported,
            ),
            (
                "hybrid_override_pattern",
                json!("M*M"),
                "hybrid_override_pattern",
                ConfigReason::Length { expected: 4 },
            ),
            (
                "hybrid_override_pattern",
                json!(7),
                "hybrid_override_pattern",
                ConfigReason::WrongType,
            ),
            (
                "mlp_hidden_act",
                json!("silu"),
                "mlp_hidden_act",
                ConfigReason::Unsupported,
            ),
            (
                "mamba_hidden_act",
                json!("gelu"),
                "mamba_hidden_act",
                ConfigReason::Unsupported,
            ),
            (
                "n_groups",
                json!(3),
                "mamba_num_heads",
                ConfigReason::NotDivisible { by: 3 },
            ),
            ("conv_kernel", json!(1), "conv_kernel", ConfigReason::Zero),
            (
                "use_bias",
                json!(true),
                "use_bias",
                ConfigReason::Unsupported,
            ),
            (
                "mamba_num_heads",
                json!(0),
                "mamba_num_heads",
                ConfigReason::Zero,
            ),
            (
                "num_key_value_heads",
                json!(3),
                "heads",
                ConfigReason::NotDivisible { by: 3 },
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

        let moe_cases: &[(&str, serde_json::Value, &str, ConfigReason)] = &[
            (
                "moe_latent_size",
                json!(0),
                "moe_latent_size",
                ConfigReason::Zero,
            ),
            (
                "topk_group",
                json!(3),
                "topk_group",
                ConfigReason::Exceeds { max: 2 },
            ),
            (
                "n_group",
                json!(3),
                "n_routed_experts",
                ConfigReason::NotDivisible { by: 3 },
            ),
            (
                "routed_scaling_factor",
                json!(0.0),
                "routed_scaling_factor",
                ConfigReason::NotFinitePositive,
            ),
        ];
        for (key, value, field, reason) in moe_cases {
            let mut config = moe_fixture().config;
            config[*key] = value.clone();
            assert_eq!(
                config_error_of(&config),
                (*field, *reason),
                "moe {key} = {value}"
            );
        }

        let mut config = fixture_config();
        config
            .as_object_mut()
            .unwrap()
            .remove("max_position_embeddings");
        assert_eq!(
            config_error_of(&config),
            ("max_position_embeddings", ConfigReason::Missing)
        );
    }

    /// The family registers HF `nemotron_h` and GGUF `nemotron_h` / `nemotron_h_moe`.
    #[test]
    fn the_family_registers_hf_and_gguf_nemotron_h_and_nemotron_h_moe_keys() {
        assert_eq!(
            ENTRY.keys,
            &[
                (ConfigSource::HfModelType, "nemotron_h"),
                (ConfigSource::GgufArchitecture, "nemotron_h"),
                (ConfigSource::GgufArchitecture, "nemotron_h_moe"),
            ]
        );
    }
}
