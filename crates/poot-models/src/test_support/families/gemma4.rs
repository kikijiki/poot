//! The synthetic checkpoint fixtures of `architectures/gemma4.rs`.

use crate::architectures::gemma4::LAYERS;
use crate::registry::Fixture;
use poot_quant::weights::DenseWeight;
use poot_quant::weights::WeightEntry;
use poot_quant::weights::WeightStore;
use poot_tensor::DType;

/// The text tower's tensor prefix in an HF `gemma4` checkpoint.
pub(crate) const TOWER: &str = "model.language_model.";

/// The fixture's config: a tiny dense Gemma 4 with four layers (local, global, local, global): a
/// 3-key window, global heads twice as wide with one KV head that is also V, a quarter of the
/// global head's frequency pairs rotating, and the final softcap.
pub(crate) fn fixture_config(moe: bool) -> serde_json::Value {
    let mut config = serde_json::json!({
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "eos_token_id": [47, 46],
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": 48,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 32,
            "attention_k_eq_v": true,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ],
            "sliding_window": 3,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "enable_moe_block": false,
            "tie_word_embeddings": false,
            "bos_token_id": 1,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional"
                },
                "sliding_attention": {
                    "rope_theta": 100.0,
                    "rope_type": "default"
                }
            }
        }
    });
    if moe {
        config["text_config"]["enable_moe_block"] = true.into();
        config["text_config"]["num_experts"] = 8.into();
        config["text_config"]["top_k_experts"] = 2.into();
        config["text_config"]["moe_intermediate_size"] = 16.into();
    }
    config
}

/// The shape of every tensor of a Gemma 4 text tower with `config`'s dims by its HF name.
pub(crate) fn fixture_shapes(config: &serde_json::Value) -> Vec<(String, Vec<usize>)> {
    let text = &config["text_config"];
    let n = |f: &str| crate::registry::Fixture::count(text, f);
    let (vocab, h, inter, heads) = (
        n("vocab_size"),
        n("hidden_size"),
        n("intermediate_size"),
        n("num_attention_heads"),
    );
    let mut shapes = vec![
        (format!("{TOWER}embed_tokens.weight"), vec![vocab, h]),
        (format!("{TOWER}norm.weight"), vec![h]),
        ("lm_head.weight".to_string(), vec![vocab, h]),
    ];
    for (l, kind) in text["layer_types"].as_array().unwrap().iter().enumerate() {
        let global = kind == "full_attention";
        let (d, kv) = if global {
            (n("global_head_dim"), n("num_global_key_value_heads"))
        } else {
            (n("head_dim"), n("num_key_value_heads"))
        };
        let k = |s: &str| format!("{LAYERS}{l}.{s}");
        shapes.extend([
            (k("input_layernorm.weight"), vec![h]),
            (k("post_attention_layernorm.weight"), vec![h]),
            (k("pre_feedforward_layernorm.weight"), vec![h]),
            (k("post_feedforward_layernorm.weight"), vec![h]),
            (k("layer_scalar"), vec![1]),
            (k("self_attn.q_proj.weight"), vec![heads * d, h]),
            (k("self_attn.k_proj.weight"), vec![kv * d, h]),
            (k("self_attn.o_proj.weight"), vec![h, heads * d]),
            (k("self_attn.q_norm.weight"), vec![d]),
            (k("self_attn.k_norm.weight"), vec![d]),
            (k("mlp.gate_proj.weight"), vec![inter, h]),
            (k("mlp.up_proj.weight"), vec![inter, h]),
            (k("mlp.down_proj.weight"), vec![h, inter]),
        ]);
        if !(global && text["attention_k_eq_v"] == true) {
            shapes.push((k("self_attn.v_proj.weight"), vec![kv * d, h]));
        }
        if text["enable_moe_block"] == true {
            let (experts, inter) = (n("num_experts"), n("moe_intermediate_size"));
            shapes.extend([
                (k("pre_feedforward_layernorm_2.weight"), vec![h]),
                (k("post_feedforward_layernorm_1.weight"), vec![h]),
                (k("post_feedforward_layernorm_2.weight"), vec![h]),
                (k("router.proj.weight"), vec![experts, h]),
                (k("router.scale"), vec![h]),
                (k("router.per_expert_scale"), vec![experts]),
                (k("experts.gate_up_proj"), vec![experts, 2 * inter, h]),
                (k("experts.down_proj"), vec![experts, h, inter]),
            ]);
        }
    }
    shapes
}

/// The fixture of `config`. The scales a layer multiplies by (the layer scalar, the router's
/// input scale, the per-expert scale) hold values near one: random values centred on zero would
/// silence their layer or flip its sign.
pub(crate) fn fixture_of(config: serde_json::Value) -> Fixture {
    let shapes = fixture_shapes(&config);
    let fx = Fixture::bf16(config, shapes);
    let mut store = WeightStore::builder();
    for (key, entry) in fx.store.iter() {
        let name = key.as_str();
        let is_scale = [".layer_scalar", ".router.scale", ".router.per_expert_scale"]
            .iter()
            .any(|suffix| name.ends_with(suffix));
        let entry = if is_scale {
            let layer: usize = name[LAYERS.len()..]
                .split('.')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let n: usize = entry.shape().iter().product();
            let bytes: Vec<u8> = (0..n)
                .flat_map(|i| {
                    let value = 0.8 + 0.4 * ((i * 7 + layer * 3) % 11) as f32 / 11.0;
                    ((value.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::BF16, entry.shape(), bytes.into())
                    .expect("bf16 values of the entry's shape"),
            )
        } else {
            entry.clone()
        };
        store
            .insert(key.clone(), entry)
            .expect("fixture keys are unique");
    }
    Fixture {
        store: store.build(),
        ..fx
    }
}

pub(crate) fn fixture() -> Fixture {
    fixture_of(fixture_config(false))
}

/// The same tower with eight routed experts beside every layer's dense feed-forward.
pub(crate) fn moe_fixture() -> Fixture {
    fixture_of(fixture_config(true))
}
