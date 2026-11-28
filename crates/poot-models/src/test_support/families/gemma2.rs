//! The synthetic checkpoint fixtures of `architectures/gemma2.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied Gemma 2 with four layers (sliding, global, sliding,
/// global), a 3-key window, softcaps small enough to bite and a query scalar that is not the head
/// width; projection widths are multiples of 32 (so a Q8_0 copy is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma2",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "sliding_window": 3,
        "query_pre_attn_scalar": 20.0,
        "attn_logit_softcapping": 5.0,
        "final_logit_softcapping": 3.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let h = config["hidden_size"].as_u64().unwrap() as usize;
    let mut shapes = hf_base_shapes(&config, false);
    for l in 0..config["num_hidden_layers"].as_u64().unwrap() {
        for tensor in ["pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            shapes.push((format!("model.layers.{l}.{tensor}.weight"), vec![h]));
        }
    }
    Fixture::bf16(config, shapes)
}
