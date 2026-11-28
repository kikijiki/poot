//! The synthetic checkpoint fixtures of `architectures/bloom.rs`.

use crate::registry::Fixture;

/// The fixture's config: a tiny BLOOM whose projection widths are multiples of 32 (so a Q8_0 copy
/// of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "bloom",
        "vocab_size": 48,
        "hidden_size": 64,
        "n_head": 4,
        "n_layer": 2,
        "layer_norm_epsilon": 1e-5,
        "seq_length": 64,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

/// The shape of every tensor a BLOOM checkpoint with `config`'s dims carries, by HF name.
pub(crate) fn fixture_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, h) = (n("vocab_size"), n("hidden_size"));
    let inter = 4 * h;
    let mut shapes = vec![
        (
            "transformer.word_embeddings.weight".to_string(),
            vec![vocab, h],
        ),
        (
            "transformer.word_embeddings_layernorm.weight".to_string(),
            vec![h],
        ),
        (
            "transformer.word_embeddings_layernorm.bias".to_string(),
            vec![h],
        ),
        ("transformer.ln_f.weight".to_string(), vec![h]),
        ("transformer.ln_f.bias".to_string(), vec![h]),
        // BLOOM ties its head; an explicit one keeps the fixture's greedy decode from echoing.
        ("lm_head.weight".to_string(), vec![vocab, h]),
    ];
    for l in 0..n("n_layer") {
        let k = |s: &str| format!("transformer.h.{l}.{s}");
        shapes.extend([
            (k("input_layernorm.weight"), vec![h]),
            (k("input_layernorm.bias"), vec![h]),
            (k("post_attention_layernorm.weight"), vec![h]),
            (k("post_attention_layernorm.bias"), vec![h]),
            (k("self_attention.query_key_value.weight"), vec![3 * h, h]),
            (k("self_attention.query_key_value.bias"), vec![3 * h]),
            (k("self_attention.dense.weight"), vec![h, h]),
            (k("self_attention.dense.bias"), vec![h]),
            (k("mlp.dense_h_to_4h.weight"), vec![inter, h]),
            (k("mlp.dense_h_to_4h.bias"), vec![inter]),
            (k("mlp.dense_4h_to_h.weight"), vec![h, inter]),
            (k("mlp.dense_4h_to_h.bias"), vec![h]),
        ]);
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = fixture_shapes(&config);
    Fixture::bf16(config, shapes)
}
