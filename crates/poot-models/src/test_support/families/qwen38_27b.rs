//! The synthetic checkpoint fixtures of `architectures/qwen38_27b.rs`.

use crate::architectures::qwen38_27b::WRAPPER_TYPE;
use crate::registry::Fixture;
use poot_quant::PackedPayload;
use poot_quant::PackedWeight;
use poot_quant::PlanarRole;
use poot_quant::SourceRole;
use poot_quant::format::ScaleEncoding;
use poot_quant::format::WeightFormat;
use poot_quant::weights::WeightEntry;
use poot_quant::weights::WeightStore;
use std::sync::Arc;

/// The fixture's text config: a four-layer hybrid (three GDN layers, then gated attention) over a
/// dense feed-forward, GQA on both mixers (`value / key` heads 2 for the GDN, `heads / kv_heads` 2 for
/// the attention), a partial rotation and the driver fixtures' 48-word vocabulary. Projection widths are multiples of 32 where a Q8_0 copy needs them.
pub(crate) fn fixture_text_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "qwen3_5_text",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "attn_output_gate": true,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.5,
        },
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

/// The multimodal wrapper of [`fixture_text_config`]: the text tower under `text_config`, the token ids
/// and the head tie on the wrapper.
pub(crate) fn fixture_config() -> serde_json::Value {
    let mut text = fixture_text_config();
    let object = text.as_object_mut().unwrap();
    object.insert("model_type".into(), WRAPPER_TYPE.into());
    let mut wrapper = serde_json::Map::new();
    for key in ["eos_token_id", "tie_word_embeddings"] {
        wrapper.insert(key.into(), object.remove(key).unwrap());
    }
    wrapper.insert("model_type".into(), WRAPPER_TYPE.into());
    wrapper.insert("text_config".into(), text);
    serde_json::Value::Object(wrapper)
}

/// The tensors of a Qwen3.5 text tower of `text`'s dims under `root` (`model.language_model` or
/// `model`), by HF name, and its `lm_head.weight`.
pub(crate) fn hf_shapes(text: &serde_json::Value, root: &str) -> Vec<(String, Vec<usize>)> {
    let n = |f: &str| crate::registry::Fixture::count(text, f);
    let (vocab, w, inter) = (n("vocab_size"), n("hidden_size"), n("intermediate_size"));
    let (heads, kv, hd) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("head_dim"),
    );
    let (hk, hv, d, kernel) = (
        n("linear_num_key_heads"),
        n("linear_num_value_heads"),
        n("linear_key_head_dim"),
        n("linear_conv_kernel_dim"),
    );
    let (key_dim, value_dim) = (hk * d, hv * d);
    let conv = 2 * key_dim + value_dim;
    let mut shapes = vec![
        (format!("{root}.embed_tokens.weight"), vec![vocab, w]),
        (format!("{root}.norm.weight"), vec![w]),
        ("lm_head.weight".to_string(), vec![vocab, w]),
    ];
    for (l, kind) in text["layer_types"].as_array().unwrap().iter().enumerate() {
        let k = |s: &str| format!("{root}.layers.{l}.{s}");
        shapes.push((k("input_layernorm.weight"), vec![w]));
        shapes.push((k("post_attention_layernorm.weight"), vec![w]));
        if kind == "full_attention" {
            shapes.extend([
                (k("self_attn.q_proj.weight"), vec![2 * heads * hd, w]),
                (k("self_attn.k_proj.weight"), vec![kv * hd, w]),
                (k("self_attn.v_proj.weight"), vec![kv * hd, w]),
                (k("self_attn.o_proj.weight"), vec![w, heads * hd]),
                (k("self_attn.q_norm.weight"), vec![hd]),
                (k("self_attn.k_norm.weight"), vec![hd]),
            ]);
        } else {
            shapes.extend([
                (k("linear_attn.in_proj_qkv.weight"), vec![conv, w]),
                (k("linear_attn.in_proj_z.weight"), vec![value_dim, w]),
                (k("linear_attn.in_proj_b.weight"), vec![hv, w]),
                (k("linear_attn.in_proj_a.weight"), vec![hv, w]),
                (k("linear_attn.conv1d.weight"), vec![conv, 1, kernel]),
                (k("linear_attn.dt_bias"), vec![hv]),
                (k("linear_attn.A_log"), vec![hv]),
                (k("linear_attn.norm.weight"), vec![d]),
                (k("linear_attn.out_proj.weight"), vec![w, value_dim]),
            ]);
        }
        shapes.extend([
            (k("mlp.gate_proj.weight"), vec![inter, w]),
            (k("mlp.up_proj.weight"), vec![inter, w]),
            (k("mlp.down_proj.weight"), vec![w, inter]),
        ]);
    }
    shapes
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config["text_config"], "model.language_model");
    Fixture::bf16(config, shapes)
}

/// The text-only checkpoint (`qwen3_5_text`): the same tower stored under `model.`.
pub(crate) fn fixture_text() -> Fixture {
    let config = fixture_text_config();
    let shapes = hf_shapes(&config, "model");
    Fixture::bf16(config, shapes)
}

/// Finite E4M3FN codes with mixed signs and magnitudes.
pub(crate) const E4M3_CODES: [u8; 9] = [0x00, 0x20, 0x28, 0x2c, 0x30, 0x34, 0xa4, 0xa8, 0xb0];

/// SplitMix64 finalizer: spreads a seed so neighboring inputs give unrelated outputs.
pub(crate) fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A packed `E4m3Block128` payload of `shape` whose codes and scale come from `stem`: seeding by
/// the checkpoint name gives same-shaped projections (`k_proj`/`v_proj`, `gate_proj`/`up_proj`)
/// different weights, so a projection bound under the wrong name changes the logits.
pub(crate) fn fp8_payload(stem: &str, shape: [usize; 2]) -> PackedPayload {
    let seed = stem.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    let codes = (0..shape[0] * shape[1])
        .map(|element| E4M3_CODES[(mix64(seed ^ element as u64) % 9) as usize])
        .collect::<Vec<u8>>();
    let scale = [0.75f32, 1.25][(mix64(seed) % 2) as usize];
    let descriptor = PackedWeight::try_new(
        WeightFormat::E4m3Block128 {
            scale: ScaleEncoding::Bf16,
        },
        shape,
    )
    .unwrap();
    let bf16 = ((scale.to_bits() >> 16) as u16).to_le_bytes();
    let scale_bytes = descriptor.source_bytes(SourceRole::Planar(PlanarRole::Scale));
    let scales = bf16
        .iter()
        .copied()
        .cycle()
        .take(scale_bytes)
        .collect::<Vec<u8>>();
    PackedPayload::try_new(
        descriptor,
        [
            (SourceRole::Planar(PlanarRole::Codes), codes.into()),
            (SourceRole::Planar(PlanarRole::Scale), scales.into()),
        ],
    )
    .unwrap()
}

/// Whether `key` is one of the checkpoint's quantized linears: the FP8 checkpoint quantizes every
/// text projection and keeps the small GDN gates (`in_proj_a`, `in_proj_b`), the norms, the
/// embedding and the head dense.
pub(crate) fn is_fp8_linear(key: &str) -> bool {
    [
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    .iter()
    .any(|stem| key.ends_with(&format!(".{stem}.weight")))
}

/// `fx`'s store with its quantized linears replaced by packed FP8 payloads under their `.weight` keys, as
/// the loader publishes them.
pub(crate) fn fp8_store(fx: &Fixture) -> WeightStore {
    let mut out = WeightStore::builder();
    for (key, entry) in fx.store.iter() {
        if is_fp8_linear(key.as_str()) {
            let stem = key.as_str().strip_suffix(".weight").unwrap();
            let [rows, k] = entry.shape()[..] else {
                panic!("{key} is not a matrix")
            };
            out.insert(
                key.clone(),
                WeightEntry::Packed(Arc::new(fp8_payload(stem, [rows, k]))),
            )
            .unwrap();
        } else {
            out.insert(key.clone(), entry.clone()).unwrap();
        }
    }
    out.build()
}

/// The fixture as the FP8 checkpoint stores it (`Qwen/Qwen3.8-27B-FP8`): every text projection a packed
/// `E4m3Block128` payload under its `.weight` key, the rest BF16.
pub(crate) fn fixture_fp8() -> Fixture {
    let mut fx = fixture();
    fx.store = fp8_store(&fx);
    fx
}

/// A fine-tune of the fixture's architecture with other counts than any pinned release: two layers
/// (one GDN, one attention), other widths and head counts. It ships no manifest and is the same family.
pub(crate) fn finetune_fixture() -> Fixture {
    let mut config = fixture_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for (key, value) in [
        ("num_hidden_layers", serde_json::json!(2)),
        (
            "layer_types",
            serde_json::json!(["linear_attention", "full_attention"]),
        ),
        ("hidden_size", serde_json::json!(48)),
        ("intermediate_size", serde_json::json!(80)),
        ("num_attention_heads", serde_json::json!(6)),
        ("num_key_value_heads", serde_json::json!(3)),
        ("linear_num_key_heads", serde_json::json!(1)),
        ("linear_num_value_heads", serde_json::json!(3)),
    ] {
        text.insert(key.to_string(), value);
    }
    let shapes = hf_shapes(&config["text_config"], "model.language_model");
    Fixture::bf16(config, shapes)
}
