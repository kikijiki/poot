//! The synthetic checkpoint fixtures of `architectures/gpt_oss.rs`.

use crate::registry::Fixture;

/// The fixture's config: a tiny gpt-oss of two layers (sliding then full, a window of 3 keys that
/// a five-token prompt exceeds), 8 experts of which 2 route, biases everywhere, `head_dim` 32 and
/// tied embeddings off. Widths are multiples of 32 so a Q8_0 copy of the expert stacks is valid.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gpt_oss",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 3,
        "swiglu_limit": 7.0,
        "attention_bias": true,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "rope_theta": 150000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (h, d, inter, experts) = (
        n("hidden_size"),
        n("head_dim"),
        n("intermediate_size"),
        n("num_local_experts"),
    );
    let (q, kv) = (n("num_attention_heads") * d, n("num_key_value_heads") * d);
    let mut shapes = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![n("vocab_size"), h],
        ),
        ("model.norm.weight".to_string(), vec![h]),
        ("lm_head.weight".to_string(), vec![n("vocab_size"), h]),
    ];
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.extend([
            (k("input_layernorm.weight"), vec![h]),
            (k("post_attention_layernorm.weight"), vec![h]),
            (k("self_attn.q_proj.weight"), vec![q, h]),
            (k("self_attn.q_proj.bias"), vec![q]),
            (k("self_attn.k_proj.weight"), vec![kv, h]),
            (k("self_attn.k_proj.bias"), vec![kv]),
            (k("self_attn.v_proj.weight"), vec![kv, h]),
            (k("self_attn.v_proj.bias"), vec![kv]),
            (k("self_attn.o_proj.weight"), vec![h, q]),
            (k("self_attn.o_proj.bias"), vec![h]),
            (k("self_attn.sinks"), vec![n("num_attention_heads")]),
            (k("mlp.router.weight"), vec![experts, h]),
            (k("mlp.router.bias"), vec![experts]),
            (k("mlp.experts.gate_up_proj"), vec![experts, h, 2 * inter]),
            (k("mlp.experts.gate_up_proj_bias"), vec![experts, 2 * inter]),
            (k("mlp.experts.down_proj"), vec![experts, inter, h]),
            (k("mlp.experts.down_proj_bias"), vec![experts, h]),
        ]);
    }
    Fixture::bf16(config, shapes)
}
