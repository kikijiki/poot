//! The synthetic checkpoint fixtures of `architectures/gemma3.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied Gemma 3 with three layers (local, global, local under
/// pattern 2), a 3-key window, distinct global and local bases and a query scalar that is not the
/// head width; projection widths are multiples of 32 (so a Q8_0 copy is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma3_text",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "rope_local_base_freq": 100.0,
        "sliding_window": 3,
        "sliding_window_pattern": 2,
        "query_pre_attn_scalar": 20.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

/// The `[out, in]` (or `[n]`) shape of every tensor of a Gemma 3 checkpoint with `config`'s dims
/// by its HF name.
pub(crate) fn fixture_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (h, d) = (n("hidden_size"), n("head_dim"));
    let mut shapes = hf_base_shapes(config, false);
    for l in 0..n("num_hidden_layers") {
        for tensor in ["pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            shapes.push((format!("model.layers.{l}.{tensor}.weight"), vec![h]));
        }
        for tensor in ["q_norm", "k_norm"] {
            shapes.push((
                format!("model.layers.{l}.self_attn.{tensor}.weight"),
                vec![d],
            ));
        }
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = fixture_shapes(&config);
    Fixture::bf16(config, shapes)
}
