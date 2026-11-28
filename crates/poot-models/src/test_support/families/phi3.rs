//! The synthetic checkpoint fixtures of `architectures/phi3.rs`.

use crate::registry::Fixture;

/// The fixture's config: a tiny untied phi3 rotating half of each head, whose projection widths are
/// multiples of 32 (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "phi3",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

/// The tensors of a phi3 checkpoint with `config`'s HF dims, by HF name: `hf_base_shapes` with
/// each layer's separate projections replaced by the fused `qkv_proj` and `gate_up_proj`.
pub(crate) fn fixture_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (h, inter, heads) = (
        n("hidden_size"),
        n("intermediate_size"),
        n("num_attention_heads"),
    );
    let d = h / heads;
    let (q, kv) = (heads * d, n("num_key_value_heads") * d);
    let mut shapes = crate::names::hf_base_shapes(config, false);
    shapes.retain(|(key, _)| {
        !["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
            .iter()
            .any(|part| key.contains(part))
    });
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.push((k("self_attn.qkv_proj.weight"), vec![q + 2 * kv, h]));
        shapes.push((k("mlp.gate_up_proj.weight"), vec![2 * inter, h]));
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = fixture_shapes(&config);
    Fixture::bf16(config, shapes)
}
