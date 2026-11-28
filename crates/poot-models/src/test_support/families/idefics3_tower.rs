//! The synthetic checkpoint fixtures of `multimodal/idefics3/tower.rs`.

use crate::registry::Fixture;

/// The fixture's `vision_config` plus the two facts the family reads from the top level: 8-pixel
/// frames of 2-pixel patches (16 patches), a 2x2 pixel shuffle (4 visual tokens) and a 24-wide text tower.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 32,
        "image_size": 8,
        "patch_size": 2,
        "num_channels": 3,
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh",
        "scale_factor": 2,
        "text_hidden_size": 24,
    })
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (w, inter, c, patch) = (
        n("hidden_size"),
        n("intermediate_size"),
        n("num_channels"),
        n("patch_size"),
    );
    let (patches, scale, text) = (
        (n("image_size") / patch).pow(2),
        n("scale_factor"),
        n("text_hidden_size"),
    );
    let mut shapes = vec![
        (
            "model.vision_model.embeddings.patch_embedding.weight".to_string(),
            vec![w, c, patch, patch],
        ),
        (
            "model.vision_model.embeddings.patch_embedding.bias".to_string(),
            vec![w],
        ),
        (
            "model.vision_model.embeddings.position_embedding.weight".to_string(),
            vec![patches, w],
        ),
        (
            "model.vision_model.post_layernorm.weight".to_string(),
            vec![w],
        ),
        (
            "model.vision_model.post_layernorm.bias".to_string(),
            vec![w],
        ),
        (
            "model.connector.modality_projection.proj.weight".to_string(),
            vec![text, w * scale * scale],
        ),
    ];
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.vision_model.encoder.layers.{l}.{s}");
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            shapes.push((k(&format!("self_attn.{proj}.weight")), vec![w, w]));
            shapes.push((k(&format!("self_attn.{proj}.bias")), vec![w]));
        }
        shapes.extend([
            (k("layer_norm1.weight"), vec![w]),
            (k("layer_norm1.bias"), vec![w]),
            (k("layer_norm2.weight"), vec![w]),
            (k("layer_norm2.bias"), vec![w]),
            (k("mlp.fc1.weight"), vec![inter, w]),
            (k("mlp.fc1.bias"), vec![inter]),
            (k("mlp.fc2.weight"), vec![w, inter]),
            (k("mlp.fc2.bias"), vec![w]),
        ]);
    }
    Fixture::bf16(config, shapes)
}
