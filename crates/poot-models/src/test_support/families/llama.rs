//! The synthetic checkpoint fixtures of `architectures/llama.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied llama whose projection widths are multiples of 32 (so a
/// Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "llama",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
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
    let shapes = hf_base_shapes(&config, false);
    Fixture::bf16(config, shapes)
}

/// How many experts the Mixtral fixture holds.
pub(crate) const FIXTURE_EXPERTS: usize = 4;

pub(crate) fn mixtral_config() -> serde_json::Value {
    let mut config = fixture_config();
    config["model_type"] = serde_json::json!("mixtral");
    config["intermediate_size"] = serde_json::json!(64);
    config["num_local_experts"] = serde_json::json!(FIXTURE_EXPERTS);
    config["num_experts_per_tok"] = serde_json::json!(2);
    config
}

/// A tiny untied Mixtral: every layer routes, `intermediate_size` is each expert's width.
pub(crate) fn mixtral_fixture() -> Fixture {
    let config = mixtral_config();
    let h = 64;
    let inter = 64;
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(name, _)| !name.contains(".mlp."))
        .collect();
    for l in 0..2 {
        let k = |s: &str| format!("model.layers.{l}.block_sparse_moe.{s}");
        shapes.push((k("gate.weight"), vec![FIXTURE_EXPERTS, h]));
        for e in 0..FIXTURE_EXPERTS {
            shapes.push((k(&format!("experts.{e}.w1.weight")), vec![inter, h]));
            shapes.push((k(&format!("experts.{e}.w3.weight")), vec![inter, h]));
            shapes.push((k(&format!("experts.{e}.w2.weight")), vec![h, inter]));
        }
    }
    Fixture::bf16(config, shapes)
}
