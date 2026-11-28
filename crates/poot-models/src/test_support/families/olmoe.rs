//! The synthetic checkpoint fixtures of `architectures/olmoe.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied OLMoE (plain MHA, no renormalization) whose projection
/// widths are multiples of 32 (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "olmoe",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": false,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (h, experts, inter) = (n("hidden_size"), n("num_experts"), n("intermediate_size"));
    let heads = n("num_attention_heads");
    let (q, kv) = (h, h / heads * n("num_key_value_heads"));
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(name, _)| !name.contains(".mlp."))
        .collect();
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.push((k("self_attn.q_norm.weight"), vec![q]));
        shapes.push((k("self_attn.k_norm.weight"), vec![kv]));
        shapes.push((k("mlp.gate.weight"), vec![experts, h]));
        for e in 0..experts {
            for (proj, shape) in [
                ("gate_proj", [inter, h]),
                ("up_proj", [inter, h]),
                ("down_proj", [h, inter]),
            ] {
                shapes.push((k(&format!("mlp.experts.{e}.{proj}.weight")), shape.to_vec()));
            }
        }
    }
    Fixture::bf16(config, shapes)
}
