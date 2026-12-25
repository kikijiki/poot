//! The synthetic checkpoint fixtures of `architectures/qwen3next.rs`.

use crate::registry::Fixture;

const CONFIG_JSON: &str = r#"{"model_type":"qwen3_next","vocab_size":48,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"partial_rotary_factor":0.5,"rope_theta":10000.0,"rms_norm_eps":1e-6,"max_position_embeddings":64,"linear_conv_kernel_dim":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_num_key_heads":2,"linear_num_value_heads":4,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"norm_topk_prob":true,"decoder_sparse_step":1,"mlp_only_layers":[],"tie_word_embeddings":false,"eos_token_id":47}"#;

/// Four-layer hybrid (three GDN layers, then gated attention) over four routed and one gated shared expert.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::from_str(CONFIG_JSON).unwrap()
}

/// The tensors of a Qwen3-Next checkpoint of `config`, by HF name.
pub(crate) fn hf_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| Fixture::count(config, f);
    let (vocab, w) = (n("vocab_size"), n("hidden_size"));
    let (heads, kv, hd) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("head_dim"),
    );
    let (hk, hv) = (n("linear_num_key_heads"), n("linear_num_value_heads"));
    let (d, kernel) = (n("linear_key_head_dim"), n("linear_conv_kernel_dim"));
    let (key_dim, value_dim) = (hk * d, hv * d);
    let conv = 2 * key_dim + value_dim;
    let (experts, inter, shared) = (
        n("num_experts"),
        n("moe_intermediate_size"),
        n("shared_expert_intermediate_size"),
    );
    let interval = config["full_attention_interval"].as_u64().unwrap_or(4) as usize;
    let mut s = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, w]),
        ("model.norm.weight".into(), vec![w]),
        ("lm_head.weight".into(), vec![vocab, w]),
    ];
    for l in 0..n("num_hidden_layers") {
        let mut p =
            |k: &str, dims: &[usize]| s.push((format!("model.layers.{l}.{k}"), dims.to_vec()));
        p("input_layernorm.weight", &[w]);
        p("post_attention_layernorm.weight", &[w]);
        if (l + 1).is_multiple_of(interval) {
            p("self_attn.q_proj.weight", &[2 * heads * hd, w]);
            p("self_attn.k_proj.weight", &[kv * hd, w]);
            p("self_attn.v_proj.weight", &[kv * hd, w]);
            p("self_attn.o_proj.weight", &[w, heads * hd]);
            p("self_attn.q_norm.weight", &[hd]);
            p("self_attn.k_norm.weight", &[hd]);
        } else {
            p("linear_attn.in_proj_qkvz.weight", &[conv + value_dim, w]);
            p("linear_attn.in_proj_ba.weight", &[2 * hv, w]);
            p("linear_attn.conv1d.weight", &[conv, 1, kernel]);
            p("linear_attn.dt_bias", &[hv]);
            p("linear_attn.A_log", &[hv]);
            p("linear_attn.norm.weight", &[d]);
            p("linear_attn.out_proj.weight", &[w, value_dim]);
        }
        p("mlp.gate.weight", &[experts, w]);
        for e in 0..experts {
            p(&format!("mlp.experts.{e}.gate_proj.weight"), &[inter, w]);
            p(&format!("mlp.experts.{e}.up_proj.weight"), &[inter, w]);
            p(&format!("mlp.experts.{e}.down_proj.weight"), &[w, inter]);
        }
        p("mlp.shared_expert.gate_proj.weight", &[shared, w]);
        p("mlp.shared_expert.up_proj.weight", &[shared, w]);
        p("mlp.shared_expert.down_proj.weight", &[w, shared]);
        p("mlp.shared_expert_gate.weight", &[1, w]);
    }
    s
}

pub(crate) fn fixture() -> Fixture {
    let c = fixture_config();
    Fixture::bf16(c.clone(), hf_shapes(&c))
}
