//! The synthetic checkpoint fixtures of `architectures/minimax_m2.rs`.

use crate::names::hf_base_shapes;
use crate::registry::Fixture;
use poot_quant::weights::WeightStore;
use poot_quant::weights::{DenseWeight, WeightEntry};

/// The fixture's config: a tiny untied MiniMax-M2 with grouped-query heads (4 over 2), a partial
/// RoPE (8 of 16 dims) and 8 experts of which 2 route, whose projection widths are multiples of 32
/// (so a Q8_0 copy of its store is a valid checkpoint too).
pub(crate) fn fixture_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "minimax_m2",
        "vocab_size": 48,
        "hidden_size": 64,
        "intermediate_size": 32,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rotary_dim": 8,
        "scoring_func": "sigmoid",
        "use_routing_bias": true,
        "use_qk_norm": true,
        "shared_intermediate_size": 0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 5000000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 47,
    })
}

pub(crate) fn fixture() -> Fixture {
    fixture_of(fixture_config())
}

/// A fine-tune of the fixture's architecture with other counts than any pinned release: one layer,
/// four experts of which three route, four key-value heads and a RoPE as wide as the head. It
/// ships no manifest and is the same family.
pub(crate) fn finetune_fixture() -> Fixture {
    let mut config = fixture_config();
    config["num_hidden_layers"] = serde_json::json!(1);
    config["num_local_experts"] = serde_json::json!(4);
    config["num_experts_per_tok"] = serde_json::json!(3);
    config["num_key_value_heads"] = serde_json::json!(4);
    config["rotary_dim"] = serde_json::json!(16);
    fixture_of(config)
}

/// A BF16 checkpoint of `config`'s dimensions, one tensor per name the family reads.
pub(crate) fn fixture_of(config: serde_json::Value) -> Fixture {
    let n = |f: &str| crate::registry::Fixture::count(&config, f);
    let (h, experts, inter) = (
        n("hidden_size"),
        n("num_local_experts"),
        n("intermediate_size"),
    );
    let d = n("head_dim");
    let (q, kv) = (n("num_attention_heads") * d, n("num_key_value_heads") * d);
    let mut shapes: Vec<_> = hf_base_shapes(&config, false)
        .into_iter()
        .filter(|(name, _)| !name.contains(".mlp."))
        .collect();
    for l in 0..n("num_hidden_layers") {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        shapes.push((k("self_attn.q_norm.weight"), vec![q]));
        shapes.push((k("self_attn.k_norm.weight"), vec![kv]));
        shapes.push((k("block_sparse_moe.gate.weight"), vec![experts, h]));
        shapes.push((k("block_sparse_moe.e_score_correction_bias"), vec![experts]));
        for e in 0..experts {
            for (proj, shape) in [("w1", [inter, h]), ("w3", [inter, h]), ("w2", [h, inter])] {
                shapes.push((
                    k(&format!("block_sparse_moe.experts.{e}.{proj}.weight")),
                    shape.to_vec(),
                ));
            }
        }
    }
    let mut fixture = Fixture::bf16(config, shapes);
    fixture.store = with_scaled_head(&fixture.store);
    fixture
}

/// The head's power-of-two scale: exact in BF16, and it spreads the logits so a greedy decode's
/// top-two margins stay far above the f32 rounding difference between a device and a reference.
pub(crate) const HEAD_SCALE: u16 = 3;

/// `store` with the `lm_head.weight` entries' BF16 exponent raised by [`HEAD_SCALE`] (a multiply by
/// `2^HEAD_SCALE`, exact for every normal value).
pub(crate) fn with_scaled_head(store: &WeightStore) -> WeightStore {
    let mut out = WeightStore::builder();
    for (key, entry) in store.iter() {
        let entry = match entry {
            WeightEntry::Dense(dense) if key.as_str() == "lm_head.weight" => {
                let bytes: Vec<u8> = dense
                    .bytes()
                    .as_slice()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|&b| {
                        let bits = u16::from_le_bytes(b);
                        let scaled = (f32::from_bits(u32::from(bits) << 16)
                            * f32::from(1u16 << HEAD_SCALE))
                        .to_bits()
                            >> 16;
                        (scaled as u16).to_le_bytes()
                    })
                    .collect();
                WeightEntry::Dense(
                    DenseWeight::try_new(dense.dtype(), dense.shape().to_vec(), bytes.into())
                        .expect("the scaled head keeps its shape"),
                )
            }
            other => other.clone(),
        };
        out.insert(key.clone(), entry).expect("keys are unique");
    }
    out.build()
}
