//! The synthetic checkpoint fixtures of `architectures/bert.rs`.

use crate::registry::Fixture;

/// The fixture's config: a two-layer BERT with a 64-wide, four-head encoder.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "bert",
        "architectures": ["BertModel"],
        "vocab_size": 48,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 16,
        "type_vocab_size": 2,
        "layer_norm_eps": 1e-12,
        "hidden_act": "gelu",
    })
}

/// The shape of every tensor of a BERT checkpoint with `config`'s dims whose encoder names start
/// with `prefix`.
pub(crate) fn encoder_shapes(
    config: &serde_json::Value,
    prefix: &str,
) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, w, inter) = (n("vocab_size"), n("hidden_size"), n("intermediate_size"));
    let (positions, types) = (n("max_position_embeddings"), n("type_vocab_size"));
    let name = |s: &str| format!("{prefix}{s}");
    let mut shapes = vec![
        (name("embeddings.word_embeddings.weight"), vec![vocab, w]),
        (
            name("embeddings.position_embeddings.weight"),
            vec![positions, w],
        ),
        (
            name("embeddings.token_type_embeddings.weight"),
            vec![types, w],
        ),
        (name("embeddings.LayerNorm.weight"), vec![w]),
        (name("embeddings.LayerNorm.bias"), vec![w]),
    ];
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| name(&format!("encoder.layer.{l}.{s}"));
        for proj in ["query", "key", "value"] {
            shapes.push((k(&format!("attention.self.{proj}.weight")), vec![w, w]));
            shapes.push((k(&format!("attention.self.{proj}.bias")), vec![w]));
        }
        shapes.extend([
            (k("attention.output.dense.weight"), vec![w, w]),
            (k("attention.output.dense.bias"), vec![w]),
            (k("attention.output.LayerNorm.weight"), vec![w]),
            (k("attention.output.LayerNorm.bias"), vec![w]),
            (k("intermediate.dense.weight"), vec![inter, w]),
            (k("intermediate.dense.bias"), vec![inter]),
            (k("output.dense.weight"), vec![w, inter]),
            (k("output.dense.bias"), vec![w]),
            (k("output.LayerNorm.weight"), vec![w]),
            (k("output.LayerNorm.bias"), vec![w]),
        ]);
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = encoder_shapes(&config, "");
    Fixture::bf16(config, shapes)
}

/// The cross-encoder fixture: a `bert.`-prefixed encoder, the pooler and a one-logit classifier.
pub(crate) fn cross_encoder_fixture() -> Fixture {
    let mut config = fixture_config();
    config["architectures"] = serde_json::json!(["BertForSequenceClassification"]);
    config["id2label"] = serde_json::json!({"0": "LABEL_0"});
    let w = 32;
    let mut shapes = encoder_shapes(&config, "bert.");
    shapes.extend([
        ("bert.pooler.dense.weight".to_string(), vec![w, w]),
        ("bert.pooler.dense.bias".to_string(), vec![w]),
        ("classifier.weight".to_string(), vec![1, w]),
        ("classifier.bias".to_string(), vec![1]),
    ]);
    Fixture::bf16(config, shapes)
}
