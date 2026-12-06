//! The registered qwen2 fixture as a checkpoint the server loads, and PEFT adapters over it: what the
//! device rows and the LoRA rows over the fixture device serve.

use super::*;

/// The registered qwen2 fixture as an HF checkpoint directory (config, a word-level tokenizer over its
/// 48-token vocabulary, safetensors), loaded the way the server loads one.
fn qwen2_dir() -> (std::path::PathBuf, poot_models::registry::Fixture) {
    let registry = Registry::builtin().expect("shipped families register disjoint keys");
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.family.as_str() == "qwen2")
        .expect("the qwen2 family is registered");
    let fixture = poot_models::test_support::family_fixtures::base(entry.family);
    let vocab: String = (0..48)
        .map(|i| format!("\"w{i}\":{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let tokenizer = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"w0"}}}}"#
    );
    let dir = std::env::temp_dir().join(format!("poot_serve_qwen2_{}", unique_fixture_suffix()));
    std::fs::create_dir_all(&dir).expect("create the checkpoint directory");
    std::fs::write(dir.join("config.json"), fixture.config.to_string()).expect("write config");
    std::fs::write(dir.join("tokenizer.json"), tokenizer).expect("write tokenizer");
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
    (dir, fixture)
}

/// [`qwen2_dir`] loaded, its directory removed.
pub(crate) fn qwen2() -> (Arc<ModelHandle>, poot_models::registry::Fixture) {
    let (dir, fixture) = qwen2_dir();
    let handle = load_handle(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    (handle, fixture)
}

/// The registered qwen2 fixture with its output head tied to `model.embed_tokens.weight` (no separate
/// `lm_head.weight`), so its decode program runs on the device alone and supports chained decode.
pub(crate) fn tied_qwen2() -> (Arc<ModelHandle>, poot_models::registry::Fixture) {
    let registry = Registry::builtin().expect("shipped families register disjoint keys");
    let entry = registry
        .entries()
        .iter()
        .find(|entry| entry.family.as_str() == "qwen2")
        .expect("the qwen2 family is registered");
    let fixture = poot_models::test_support::family_fixtures::base(entry.family);
    let mut config = fixture.config.clone();
    config["tie_word_embeddings"] = serde_json::json!(true);
    let mut store = poot_quant::weights::WeightStore::builder();
    for (key, value) in fixture.store.iter() {
        if key.as_str() != "lm_head.weight" {
            store
                .insert(key.as_str(), value.clone())
                .expect("unique key");
        }
    }
    let tied_store = store.build();
    let vocab: String = (0..48)
        .map(|i| format!("\"w{i}\":{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let tokenizer = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"w0"}}}}"#
    );
    let dir =
        std::env::temp_dir().join(format!("poot_serve_tied_qwen2_{}", unique_fixture_suffix()));
    std::fs::create_dir_all(&dir).expect("create the checkpoint directory");
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
    std::fs::write(dir.join("tokenizer.json"), tokenizer).expect("write tokenizer");
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &tied_store);
    let handle = load_handle(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    (handle, fixture)
}

/// `n` values of a seeded stream in `[-0.5, 0.5)`.
pub(crate) fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// A PEFT adapter directory over every projection of every layer of the fixture, rank 2, `alpha` scaled:
/// `adapter_config.json` and `adapter_model.safetensors` with `lora_A` `[r, in]` and `lora_B` `[out, r]`.
pub(crate) fn write_adapter(
    fixture: &poot_models::registry::Fixture,
    seed: u64,
    alpha: f32,
) -> std::path::PathBuf {
    use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
    use poot_tensor::DType;
    const RANK: usize = 2;
    let mut adapter = WeightStore::builder();
    let mut targets = std::collections::BTreeSet::new();
    for (index, (key, entry)) in fixture.store.iter().enumerate() {
        let name = key.as_str();
        let Some(module) = name.strip_suffix(".weight") else {
            continue;
        };
        if !module.starts_with("model.layers.") || !module.ends_with("_proj") {
            continue;
        }
        let WeightEntry::Dense(dense) = entry else {
            continue;
        };
        let &[out_dim, in_dim] = dense.shape() else {
            continue;
        };
        targets.insert(
            module
                .rsplit('.')
                .next()
                .expect("a module name")
                .to_string(),
        );
        let f32_entry = |shape: Vec<usize>, values: Vec<f32>| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, shape, bytes.into()).expect("dense"),
            )
        };
        let s = seed + index as u64;
        adapter
            .insert(
                format!("base_model.model.{module}.lora_A.weight"),
                f32_entry(vec![RANK, in_dim], fill(RANK * in_dim, s)),
            )
            .expect("unique key");
        adapter
            .insert(
                format!("base_model.model.{module}.lora_B.weight"),
                f32_entry(vec![out_dim, RANK], fill(out_dim * RANK, s + 1000)),
            )
            .expect("unique key");
    }
    let dir = std::env::temp_dir().join(format!("poot_serve_adapter_{}", unique_fixture_suffix()));
    std::fs::create_dir_all(&dir).expect("create the adapter directory");
    let config = serde_json::json!({
        "r": RANK, "lora_alpha": alpha, "target_modules": targets, "use_rslora": false,
    });
    std::fs::write(dir.join("adapter_config.json"), config.to_string()).expect("write config");
    poot_quant::test_support::safetensors::write(
        &dir.join("adapter_model.safetensors"),
        &adapter.build(),
    );
    dir
}
