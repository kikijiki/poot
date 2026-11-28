//! The synthetic checkpoint fixtures of `architectures/qwen3next.rs`.

use crate::registry::Fixture;

/// The fixture's config: a four-layer hybrid (three GDN layers, then gated attention) over four
/// routed experts and a gated shared expert. Projection widths are multiples of 32 where a Q8_0 copy
/// needs them.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_next",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "norm_topk_prob": true,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

/// The tensors of a Qwen3-Next checkpoint of `config`, by HF name.
pub(crate) fn hf_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, w) = (n("vocab_size"), n("hidden_size"));
    let (heads, kv, hd) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("head_dim"),
    );
    let (hk, hv, d, kernel) = (
        n("linear_num_key_heads"),
        n("linear_num_value_heads"),
        n("linear_key_head_dim"),
        n("linear_conv_kernel_dim"),
    );
    let (key_dim, value_dim) = (hk * d, hv * d);
    let conv = 2 * key_dim + value_dim;
    let (experts, inter, shared) = (
        n("num_experts"),
        n("moe_intermediate_size"),
        n("shared_expert_intermediate_size"),
    );
    let layers = n("num_hidden_layers");
    let interval = config["full_attention_interval"].as_u64().unwrap_or(4) as usize;
    let mut shapes = vec![
        ("model.embed_tokens.weight".to_string(), vec![vocab, w]),
        ("model.norm.weight".to_string(), vec![w]),
        ("lm_head.weight".to_string(), vec![vocab, w]),
    ];
    for l in 0..layers {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.push((k("input_layernorm.weight"), vec![w]));
        shapes.push((k("post_attention_layernorm.weight"), vec![w]));
        if (l + 1).is_multiple_of(interval) {
            shapes.extend([
                (k("self_attn.q_proj.weight"), vec![2 * heads * hd, w]),
                (k("self_attn.k_proj.weight"), vec![kv * hd, w]),
                (k("self_attn.v_proj.weight"), vec![kv * hd, w]),
                (k("self_attn.o_proj.weight"), vec![w, heads * hd]),
                (k("self_attn.q_norm.weight"), vec![hd]),
                (k("self_attn.k_norm.weight"), vec![hd]),
            ]);
        } else {
            shapes.extend([
                (
                    k("linear_attn.in_proj_qkvz.weight"),
                    vec![conv + value_dim, w],
                ),
                (k("linear_attn.in_proj_ba.weight"), vec![2 * hv, w]),
                (k("linear_attn.conv1d.weight"), vec![conv, 1, kernel]),
                (k("linear_attn.dt_bias"), vec![hv]),
                (k("linear_attn.A_log"), vec![hv]),
                (k("linear_attn.norm.weight"), vec![d]),
                (k("linear_attn.out_proj.weight"), vec![w, value_dim]),
            ]);
        }
        shapes.push((k("mlp.gate.weight"), vec![experts, w]));
        for e in 0..experts {
            shapes.extend([
                (
                    k(&format!("mlp.experts.{e}.gate_proj.weight")),
                    vec![inter, w],
                ),
                (
                    k(&format!("mlp.experts.{e}.up_proj.weight")),
                    vec![inter, w],
                ),
                (
                    k(&format!("mlp.experts.{e}.down_proj.weight")),
                    vec![w, inter],
                ),
            ]);
        }
        shapes.extend([
            (k("mlp.shared_expert.gate_proj.weight"), vec![shared, w]),
            (k("mlp.shared_expert.up_proj.weight"), vec![shared, w]),
            (k("mlp.shared_expert.down_proj.weight"), vec![w, shared]),
            (k("mlp.shared_expert_gate.weight"), vec![1, w]),
        ]);
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config);
    Fixture::bf16(config, shapes)
}
