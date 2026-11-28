//! The synthetic checkpoint fixtures of `architectures/deepseek3.rs`.

use super::deepseek2::hf_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny V3 with a low-rank query, sigmoid routing with a selection bias,
/// `noaux_tc` group limiting, one shared expert and a renormalized, scaled gate.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v3",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "q_lora_rank": 8,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "n_group": 4,
        "topk_group": 2,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 16,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        },
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config, true, false);
    Fixture::bf16(config, shapes)
}
