//! The synthetic checkpoint fixtures of `multimodal/idefics3/mod.rs`.

use crate::multimodal::idefics3::TEXT_PREFIX;
use crate::names::hf_base_shapes;
use crate::registry::Fixture;
use crate::test_support::families::idefics3_tower as tower;
use poot_quant::weights::WeightKey;
use poot_quant::weights::WeightStore;

/// The fixture's tokenizer-facing facts: a 48-word vocabulary whose id 42 is `<image>`.
pub(crate) const FIXTURE_VOCAB: usize = 48;

pub(crate) const FIXTURE_IMAGE_TOKEN: usize = 42;

/// A tiny SmolVLM: the tower fixture's 8-pixel frames (16 patches, 4 visual tokens after a 2x2 pixel shuffle)
/// beside a 24-wide llama text tower, in one checkpoint's names.
pub(crate) fn fixture() -> Fixture {
    let vision = tower::fixture();
    let mut vision_config = vision.config.clone();
    let scale = vision_config
        .as_object_mut()
        .and_then(|config| config.remove("scale_factor"))
        .expect("the tower fixture names its scale factor");
    vision_config
        .as_object_mut()
        .and_then(|config| config.remove("text_hidden_size"));
    let text_config = serde_json::json!({
        "model_type": "llama",
        "vocab_size": FIXTURE_VOCAB,
        "hidden_size": 24,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": FIXTURE_VOCAB - 1,
    });
    let text = Fixture::bf16(text_config.clone(), hf_base_shapes(&text_config, true));
    let mut store = WeightStore::builder();
    for (key, entry) in vision.store.iter() {
        store
            .insert(key.clone(), entry.clone())
            .expect("the tower's keys are unique");
    }
    for (key, entry) in text.store.iter() {
        let name = key.as_str();
        let name = name
            .strip_prefix("model.")
            .map_or_else(|| name.to_string(), |rest| format!("{TEXT_PREFIX}{rest}"));
        store
            .insert(WeightKey::new(name), entry.clone())
            .expect("the text tower's keys are unique");
    }
    Fixture {
        config: serde_json::json!({
            "model_type": "idefics3",
            "vision_config": vision_config,
            "text_config": text_config,
            "scale_factor": scale,
            "image_token_id": FIXTURE_IMAGE_TOKEN,
        }),
        generation: None,
        preprocessor: Some(serde_json::json!({
            "size": { "longest_edge": 16 },
            "rescale_factor": 1.0 / 255.0,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        })),
        store: store.build(),
    }
}
