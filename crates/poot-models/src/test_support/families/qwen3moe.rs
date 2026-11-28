//! The synthetic checkpoint fixtures of `architectures/qwen3moe.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied qwen3-MoE of two layers, the first dense and the second
/// routed (`decoder_sparse_step` 2), with `head_dim` 32 and projection widths that are multiples
/// of 32 (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_moe",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "moe_intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": true,
        "decoder_sparse_step": 2,
        "mlp_only_layers": [],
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
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (h, d) = (n("hidden_size"), n("head_dim"));
    let (experts, inter) = (n("num_experts"), n("moe_intermediate_size"));
    let sparse = sparse_flags(&config);
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(name, _)| {
            let layer = name
                .strip_prefix("model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|l| l.parse::<usize>().ok());
            !(name.contains(".mlp.") && layer.is_some_and(|l| sparse[l]))
        })
        .collect();
    for (l, &routed) in sparse.iter().enumerate() {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.push((k("self_attn.q_norm.weight"), vec![d]));
        shapes.push((k("self_attn.k_norm.weight"), vec![d]));
        if routed {
            shapes.push((k("mlp.gate.weight"), vec![experts, h]));
            for e in 0..experts {
                shapes.push((
                    k(&format!("mlp.experts.{e}.gate_proj.weight")),
                    vec![inter, h],
                ));
                shapes.push((
                    k(&format!("mlp.experts.{e}.up_proj.weight")),
                    vec![inter, h],
                ));
                shapes.push((
                    k(&format!("mlp.experts.{e}.down_proj.weight")),
                    vec![h, inter],
                ));
            }
        }
    }
    Fixture::bf16(config, shapes)
}

/// Which layers of a fixture `config` route, by the HF rule.
pub(crate) fn sparse_flags(config: &serde_json::Value) -> Vec<bool> {
    let step = config["decoder_sparse_step"].as_u64().unwrap() as usize;
    (0..config["num_hidden_layers"].as_u64().unwrap() as usize)
        .map(|l| (l + 1).is_multiple_of(step))
        .collect()
}
