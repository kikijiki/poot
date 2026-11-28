//! The synthetic checkpoint fixtures of `architectures/olmo2.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied OLMo 2 whose projection widths are multiples of 32 (so a
/// Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "olmo2",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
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
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let d = n("hidden_size") / n("num_attention_heads");
    let (q, kv) = (n("num_attention_heads") * d, n("num_key_value_heads") * d);
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(key, _)| !key.ends_with("input_layernorm.weight"))
        .collect();
    for l in 0..n("num_hidden_layers") {
        shapes.push((
            format!("model.layers.{l}.post_feedforward_layernorm.weight"),
            vec![n("hidden_size")],
        ));
        shapes.push((format!("model.layers.{l}.self_attn.q_norm.weight"), vec![q]));
        shapes.push((
            format!("model.layers.{l}.self_attn.k_norm.weight"),
            vec![kv],
        ));
    }
    Fixture::bf16(config, shapes)
}
