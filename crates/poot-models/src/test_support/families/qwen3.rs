//! The synthetic checkpoint fixtures of `architectures/qwen3.rs`.

use crate::{names::hf_base_shapes, registry::Fixture};

/// The fixture's config: a tiny untied qwen3 with `head_dim` 32 (above `64 / 4`), projection widths
/// that are multiples of 32 (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let mut shapes = hf_base_shapes(&config, false);
    let d = config["head_dim"].as_u64().unwrap() as usize;
    for l in 0..config["num_hidden_layers"].as_u64().unwrap() {
        shapes.push((format!("model.layers.{l}.self_attn.q_norm.weight"), vec![d]));
        shapes.push((format!("model.layers.{l}.self_attn.k_norm.weight"), vec![d]));
    }
    Fixture::bf16(config, shapes)
}
