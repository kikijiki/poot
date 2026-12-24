//! MiniMax-M2: a standard pre-norm block with GQA attention, RMSNorm over the
//! whole Q and K projections before a partial RoPE (`QkNorm::Projection`), whose feed-forward
//! routes every layer through a mixture of experts. The router is
//! [`RouterKind::SigmoidBiasedTopK`]: sigmoid scores, the `top_k` of score plus the
//! `e_score_correction_bias` (selection only), and the weights of the selected experts taken from
//! the unbiased scores and divided by their sum. There is no group limit, shared expert or routed
//! scaling factor.
//!
//! Every dimension comes from the checkpoint's config: a fine-tune with fewer layers or experts is
//! the same family. The checkpoint's quantization (FP8 blocks) is the loader's business; the
//! family names its tensors and reads them as stored.

use poot_quant::weights::WeightStore;
use poot_weights::{ExpertProj, WeightMap};

use crate::components::attention::{AttentionParams, QkNorm};
use crate::components::dims::{ConfigField, DenseDims, DenseSpec, Fields, dense_keys};
use crate::components::moe::MoeParams;
use crate::components::router::{RouterBias, RouterKind, SigmoidTopK};
use crate::model::{ConfigReason, FamilyKey, ModelError};
use crate::names::{ExpertNames, HF_BASE, HF_QK_NORM, MoeNames};
use crate::registry::{ConfigSource, FamilyEntry, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};
use std::sync::Arc;

use crate::components::standard_family::{
    Mlp, StandardFamily, StandardParams, entry, weights_with_experts,
};

pub(crate) const FAMILY: FamilyKey = FamilyKey::new("minimax_m2");

pub(crate) const ENTRY: FamilyEntry = entry::<MiniMaxM2>();

/// MiniMax-M2's config facts: the released config states `rms_norm_eps` and `rope_theta`, so these
/// defaults only serve a config that omits them (HF's `MiniMaxM2Config`). The family is HF-only;
/// the GGUF keys are never read.
const SPEC: DenseSpec = DenseSpec {
    family: FAMILY,
    gguf: dense_keys!("minimax-m2"),
    hf_theta: 5_000_000.0,
    gguf_theta: Some(5_000_000.0),
    eps: 1e-6,
    eos: None,
};

const EXPERTS: ConfigField = ConfigField::hf("num_local_experts");
const TOP_K: ConfigField = ConfigField::hf("num_experts_per_tok");
const ROTARY: ConfigField = ConfigField::hf("rotary_dim");

const HF_MOE: MoeNames = MoeNames {
    prefix: "model.layers.",
    router: ".block_sparse_moe.gate",
    router_bias: Some(".block_sparse_moe.e_score_correction_bias"),
    latent: None,
    experts: &[
        ExpertNames {
            proj: ExpertProj::Gate,
            stack: None,
            each: Some((".block_sparse_moe.experts.", ".w1.weight")),
            bias: None,
        },
        ExpertNames {
            proj: ExpertProj::Up,
            stack: None,
            each: Some((".block_sparse_moe.experts.", ".w3.weight")),
            bias: None,
        },
        ExpertNames {
            proj: ExpertProj::Down,
            stack: None,
            each: Some((".block_sparse_moe.experts.", ".w2.weight")),
            bias: None,
        },
    ],

    shared: None,
};

/// MiniMax-M2: every layer routes through a sigmoid top-k mixture of experts.
pub(crate) struct MiniMaxM2;

impl StandardFamily for MiniMaxM2 {
    const FAMILY: FamilyKey = FAMILY;
    const KEYS: &'static [(ConfigSource, &'static str)] =
        &[(ConfigSource::HfModelType, "minimax_m2")];

    fn configure(raw: &RawConfig<'_>) -> Result<StandardParams, ModelError> {
        // The family is HF-only: a GGUF never names it, so any other source is refused.
        let RawConfig::HfJson { config, .. } = raw else {
            return Err(ModelError::Config {
                family: FAMILY,
                field: "general.architecture",
                reason: ConfigReason::Unsupported,
            });
        };
        let fields = Fields::new(raw, FAMILY);
        let param = |e: crate::components::standard::ParamError| e.for_family(FAMILY);
        // `intermediate_size` is the per-expert width: every layer routes.
        let dims = DenseDims::read(&fields, &SPEC)?;
        // The router and the block this family traces: refuse a config that asks for another.
        let scoring = config.get("scoring_func").filter(|v| !v.is_null());
        if scoring.is_some_and(|v| v.as_str() != Some("sigmoid")) {
            return Err(fields.error("scoring_func", ConfigReason::Unsupported));
        }
        for field in ["use_routing_bias", "use_qk_norm"] {
            if !fields.flag(ConfigField::hf(field), true)? {
                return Err(fields.error(field, ConfigReason::Unsupported));
            }
        }
        if fields
            .opt_u64(ConfigField::hf("shared_intermediate_size"))?
            .is_some_and(|n| n != 0)
        {
            return Err(fields.error("shared_intermediate_size", ConfigReason::Unsupported));
        }
        let norm = dims.norm(&fields, &SPEC)?;
        let rotary = fields.count(ROTARY, None)?;
        let rope = dims.rope(&fields, &SPEC, rotary)?;
        let attention = AttentionParams::new(dims.heads, dims.kv_heads, dims.head_dim, false, rope)
            .map_err(param)?
            .with_qk_norm(QkNorm::Projection(norm));
        let moe = MoeParams::new(
            FAMILY,
            dims.width,
            dims.inter,
            fields.count(EXPERTS, None)?,
            fields.count(TOP_K, None)?,
            RouterKind::SigmoidBiasedTopK(SigmoidTopK::new()),
        )?
        .with_router_bias(RouterBias::SelectionOnly)
        .map_err(param)?;
        Ok(StandardParams {
            mlp: vec![Mlp::Routed(moe); dims.layers],
            ..StandardParams::dense(
                &dims,
                norm,
                attention,
                ChatFormat::ChatML,
                Some(Arc::new(HermesToolCodec)),
            )
        })
    }

    fn weights(
        _raw: &RawConfig<'_>,
        store: &WeightStore,
        params: &mut StandardParams,
    ) -> Result<WeightMap, ModelError> {
        weights_with_experts(FAMILY, store, &[HF_BASE, HF_QK_NORM], &HF_MOE, params)
    }
}

#[cfg(test)]
mod tests;
