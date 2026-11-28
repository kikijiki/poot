//! The synthetic checkpoint fixtures of `architectures/mpt.rs`.

use crate::registry::Fixture;

/// The fixture's config: a tiny MPT whose projection widths are multiples of 32 (so a Q8_0 copy of
/// its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "mpt",
        "vocab_size": 48,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "expansion_ratio": 2,
        "max_seq_len": 64,
        "layer_norm_epsilon": 1e-5,
        "no_bias": true,
        "attn_config": { "alibi": true },
        "eos_token_id": 47,
        "bos_token_id": 1,
    })
}

/// The `[out, in]` (or `[n]`) shape of every tensor an MPT checkpoint with `config`'s dims carries.
pub(crate) fn fixture_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, h) = (n("vocab_size"), n("d_model"));
    let inter = h * n("expansion_ratio");
    let mut shapes = vec![
        ("transformer.wte.weight".to_string(), vec![vocab, h]),
        ("transformer.norm_f.weight".to_string(), vec![h]),
        // MPT ties its head; an explicit one keeps the fixture's greedy decode from echoing.
        ("lm_head.weight".to_string(), vec![vocab, h]),
    ];
    for l in 0..n("n_layers") {
        let k = |s: &str| format!("transformer.blocks.{l}.{s}");
        shapes.extend([
            (k("norm_1.weight"), vec![h]),
            (k("norm_2.weight"), vec![h]),
            (k("attn.Wqkv.weight"), vec![3 * h, h]),
            (k("attn.out_proj.weight"), vec![h, h]),
            (k("ffn.up_proj.weight"), vec![inter, h]),
            (k("ffn.down_proj.weight"), vec![h, inter]),
        ]);
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = fixture_shapes(&config);
    Fixture::bf16(config, shapes)
}
