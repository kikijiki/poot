//! The synthetic checkpoint fixtures of `architectures/qwen2/model.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied qwen2 whose projection widths are multiples of 32 (so a
/// Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen2",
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

/// The Qwen2.5-VL text tower's fixture config: the qwen2 fixture with the released config's keys
/// (`model_type`, `rope_scaling` naming `mrope` and its sections over the 8 rotary pairs).
pub(crate) fn vl_fixture_config() -> serde_json::Value {
    let mut config = fixture_config();
    config["model_type"] = "qwen2_5_vl".into();
    config["rope_scaling"] = serde_json::json!({"type": "mrope", "mrope_section": [2, 3, 3]});
    config
}

pub(crate) fn vl_fixture() -> Fixture {
    let config = vl_fixture_config();
    let shapes = hf_base_shapes(&config, true);
    Fixture::bf16(config, shapes)
}

/// A tiny deterministic BF16 qwen2 checkpoint (its row of the fixture table).
pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_base_shapes(&config, true);
    Fixture::bf16(config, shapes)
}
