//! The synthetic checkpoint fixtures of `multimodal/qwen_vl/tower.rs`.

use crate::registry::Fixture;

/// The fixture's `vision_config`; see [`fixture`].
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "depth": 4,
        "hidden_act": "silu",
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_heads": 2,
        "in_chans": 3,
        "out_hidden_size": 64,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "window_size": 8,
        "fullatt_block_indexes": [1, 3],
    })
}

/// A tiny tower: 16-wide blocks of two 8-wide heads over 2-pixel patches that merge 2 x 2 into
/// 64-wide rows (the width of the qwen2 fixture's text tower), windows of 2 x 2 cells, and blocks 1
/// and 3 attending over the whole frame.
pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (w, inter, c, t, patch) = (
        n("hidden_size"),
        n("intermediate_size"),
        n("in_chans"),
        n("temporal_patch_size"),
        n("patch_size"),
    );
    let merged = w * n("spatial_merge_size").pow(2);
    let out = n("out_hidden_size");
    let mut shapes = vec![
        (
            "visual.patch_embed.proj.weight".to_string(),
            vec![w, c, t, patch, patch],
        ),
        ("visual.merger.ln_q.weight".to_string(), vec![w]),
        (
            "visual.merger.mlp.0.weight".to_string(),
            vec![merged, merged],
        ),
        ("visual.merger.mlp.0.bias".to_string(), vec![merged]),
        ("visual.merger.mlp.2.weight".to_string(), vec![out, merged]),
        ("visual.merger.mlp.2.bias".to_string(), vec![out]),
    ];
    for l in 0..n("depth") {
        let k = |s: &str| format!("visual.blocks.{l}.{s}");
        shapes.extend([
            (k("norm1.weight"), vec![w]),
            (k("norm2.weight"), vec![w]),
            (k("attn.qkv.weight"), vec![3 * w, w]),
            (k("attn.qkv.bias"), vec![3 * w]),
            (k("attn.proj.weight"), vec![w, w]),
            (k("attn.proj.bias"), vec![w]),
            (k("mlp.gate_proj.weight"), vec![inter, w]),
            (k("mlp.gate_proj.bias"), vec![inter]),
            (k("mlp.up_proj.weight"), vec![inter, w]),
            (k("mlp.up_proj.bias"), vec![inter]),
            (k("mlp.down_proj.weight"), vec![w, inter]),
            (k("mlp.down_proj.bias"), vec![w]),
        ]);
    }
    Fixture::bf16(config, shapes)
}
