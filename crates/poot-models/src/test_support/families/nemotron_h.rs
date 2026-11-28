//! The synthetic checkpoint fixtures of `architectures/nemotron_h.rs`.

use crate::registry::Fixture;

/// The fixture's config: a four-layer hybrid (`M*M-`) whose Mamba2 mixer has 4 heads of 8 over 2
/// groups, so widths are multiples of 32 where a Q8_0 copy needs them.
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "nemotron_h",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "hybrid_override_pattern": "M*M-",
        "mamba_num_heads": 4,
        "mamba_head_dim": 8,
        "ssm_state_size": 4,
        "n_groups": 2,
        "conv_kernel": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "attention_head_dim": 8,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 64,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

/// The tensors of a Nemotron-H checkpoint of `config`, by HF name.
pub(crate) fn hf_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(config, f);
    let (vocab, w, inter) = (n("vocab_size"), n("hidden_size"), n("intermediate_size"));
    let (heads, hd, state, groups, kernel) = (
        n("mamba_num_heads"),
        n("mamba_head_dim"),
        n("ssm_state_size"),
        n("n_groups"),
        n("conv_kernel"),
    );
    let inner = heads * hd;
    let conv = inner + 2 * groups * state;
    let (aq, akv, ad) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("attention_head_dim"),
    );
    let mut shapes = vec![
        ("backbone.embeddings.weight".to_string(), vec![vocab, w]),
        ("backbone.norm_f.weight".to_string(), vec![w]),
        ("lm_head.weight".to_string(), vec![vocab, w]),
    ];
    for (l, c) in config["hybrid_override_pattern"]
        .as_str()
        .unwrap()
        .chars()
        .enumerate()
    {
        let k = |s: &str| format!("backbone.layers.{l}.{s}");
        shapes.push((k("norm.weight"), vec![w]));
        match c {
            'M' => shapes.extend([
                (k("mixer.in_proj.weight"), vec![inner + conv + heads, w]),
                (k("mixer.conv1d.weight"), vec![conv, 1, kernel]),
                (k("mixer.conv1d.bias"), vec![conv]),
                (k("mixer.dt_bias"), vec![heads]),
                (k("mixer.A_log"), vec![heads]),
                (k("mixer.D"), vec![heads]),
                (k("mixer.norm.weight"), vec![inner]),
                (k("mixer.out_proj.weight"), vec![w, inner]),
            ]),
            '*' => shapes.extend([
                (k("mixer.q_proj.weight"), vec![aq * ad, w]),
                (k("mixer.k_proj.weight"), vec![akv * ad, w]),
                (k("mixer.v_proj.weight"), vec![akv * ad, w]),
                (k("mixer.o_proj.weight"), vec![w, aq * ad]),
            ]),
            _ => shapes.extend([
                (k("mixer.up_proj.weight"), vec![inter, w]),
                (k("mixer.down_proj.weight"), vec![w, inter]),
            ]),
        }
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config);
    Fixture::bf16(config, shapes)
}
