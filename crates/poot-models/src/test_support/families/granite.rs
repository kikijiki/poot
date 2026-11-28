//! The synthetic checkpoint fixtures of `architectures/granite.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;

/// The fixture's config: a tiny untied granite with non-trivial multipliers, whose projection widths
/// are multiples of 32 (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "granite",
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
        "embedding_multiplier": 2.0,
        "attention_multiplier": 0.2,
        "residual_multiplier": 0.5,
        "logits_scaling": 2.0,
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_base_shapes(&config, false);
    Fixture::bf16(config, shapes)
}

/// The shape of the `granitemoe` fixture.
pub(crate) const FIXTURE_EXPERTS: usize = 4;

pub(crate) const FIXTURE_WIDTH: usize = 64;

pub(crate) const FIXTURE_INTER: usize = 64;

pub(crate) fn moe_config() -> serde_json::Value {
    let mut config = fixture_config();
    config["model_type"] = serde_json::json!("granitemoe");
    config["intermediate_size"] = serde_json::json!(FIXTURE_INTER);
    config["num_local_experts"] = serde_json::json!(FIXTURE_EXPERTS);
    config["num_experts_per_tok"] = serde_json::json!(2);
    config
}

/// A tiny untied granitemoe: every layer routes; HF stores the experts fused, `input_linear`
/// `[experts, 2 * inter, width]` (gate rows then up rows) and `output_linear` `[experts, width,
/// inter]`.
pub(crate) fn moe_fixture() -> Fixture {
    let config = moe_config();
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(name, _)| !name.contains(".mlp."))
        .collect();
    for l in 0..2 {
        let k = |s: &str| format!("model.layers.{l}.block_sparse_moe.{s}");
        shapes.push((
            k("router.layer.weight"),
            vec![FIXTURE_EXPERTS, FIXTURE_WIDTH],
        ));
        shapes.push((
            k("input_linear.weight"),
            vec![FIXTURE_EXPERTS, 2 * FIXTURE_INTER, FIXTURE_WIDTH],
        ));
        shapes.push((
            k("output_linear.weight"),
            vec![FIXTURE_EXPERTS, FIXTURE_WIDTH, FIXTURE_INTER],
        ));
    }
    Fixture::bf16(config, shapes)
}
