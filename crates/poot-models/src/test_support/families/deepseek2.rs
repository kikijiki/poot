//! The synthetic checkpoint fixtures of `architectures/deepseek2.rs`.

use crate::registry::Fixture;

/// The fixture's config: a tiny V2 with a low-rank query, YaRN with `mscale`, group-limited
/// routing and two shared experts, whose widths are multiples of 32 where a Q8_0 copy needs them.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v2",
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
        "n_shared_experts": 2,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "n_group": 4,
        "topk_group": 2,
        "topk_method": "group_limited_greedy",
        "scoring_func": "softmax",
        "routed_scaling_factor": 2.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 16,
            "mscale": 0.707,
            "mscale_all_dim": 0.707
        },
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

/// The tensors of an HF DeepSeek MLA checkpoint of `config` (`bias` adds the V3 selection bias,
/// `indexer` the V3.2 indexer's weights), by HF name.
pub(crate) fn hf_shapes(
    config: &serde_json::Value,
    bias: bool,
    indexer: bool,
) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, w) = (n("vocab_size"), n("hidden_size"));
    let (heads, nope, rope, v) = (
        n("num_attention_heads"),
        n("qk_nope_head_dim"),
        n("qk_rope_head_dim"),
        n("v_head_dim"),
    );
    let (kv_rank, q_rank) = (n("kv_lora_rank"), n("q_lora_rank"));
    let qk = nope + rope;
    let (experts, moe_inter, dense_inter) = (
        n("n_routed_experts"),
        n("moe_intermediate_size"),
        n("intermediate_size"),
    );
    let shared = moe_inter * n("n_shared_experts");
    let mut shapes = vec![
        ("model.embed_tokens.weight".to_string(), vec![vocab, w]),
        ("model.norm.weight".to_string(), vec![w]),
        ("lm_head.weight".to_string(), vec![vocab, w]),
    ];
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.extend([
            (k("input_layernorm.weight"), vec![w]),
            (k("post_attention_layernorm.weight"), vec![w]),
            (k("self_attn.q_a_proj.weight"), vec![q_rank, w]),
            (k("self_attn.q_a_layernorm.weight"), vec![q_rank]),
            (k("self_attn.q_b_proj.weight"), vec![heads * qk, q_rank]),
            (
                k("self_attn.kv_a_proj_with_mqa.weight"),
                vec![kv_rank + rope, w],
            ),
            (k("self_attn.kv_a_layernorm.weight"), vec![kv_rank]),
            (
                k("self_attn.kv_b_proj.weight"),
                vec![heads * (nope + v), kv_rank],
            ),
            (k("self_attn.o_proj.weight"), vec![w, heads * v]),
        ]);
        if indexer {
            let (hi, di) = (n("index_n_heads"), n("index_head_dim"));
            shapes.extend([
                (k("self_attn.indexer.wq_b.weight"), vec![hi * di, q_rank]),
                (k("self_attn.indexer.wk.weight"), vec![di, w]),
                (k("self_attn.indexer.k_norm.weight"), vec![di]),
                (k("self_attn.indexer.k_norm.bias"), vec![di]),
                (k("self_attn.indexer.weights_proj.weight"), vec![hi, w]),
            ]);
        }
        if l < n("first_k_dense_replace") {
            shapes.extend([
                (k("mlp.gate_proj.weight"), vec![dense_inter, w]),
                (k("mlp.up_proj.weight"), vec![dense_inter, w]),
                (k("mlp.down_proj.weight"), vec![w, dense_inter]),
            ]);
            continue;
        }
        shapes.push((k("mlp.gate.weight"), vec![experts, w]));
        if bias {
            shapes.push((k("mlp.gate.e_score_correction_bias"), vec![experts]));
        }
        shapes.extend([
            (k("mlp.shared_experts.gate_proj.weight"), vec![shared, w]),
            (k("mlp.shared_experts.up_proj.weight"), vec![shared, w]),
            (k("mlp.shared_experts.down_proj.weight"), vec![w, shared]),
        ]);
        for e in 0..experts {
            for (proj, shape) in [
                ("gate_proj", [moe_inter, w]),
                ("up_proj", [moe_inter, w]),
                ("down_proj", [w, moe_inter]),
            ] {
                shapes.push((k(&format!("mlp.experts.{e}.{proj}.weight")), shape.to_vec()));
            }
        }
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config, false, false);
    Fixture::bf16(config, shapes)
}
