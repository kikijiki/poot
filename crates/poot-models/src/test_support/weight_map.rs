//! Card 564's fixtures: qwen2's one body (Card 732) behind [`Model`], over BF16 or Q8_0 fixture stores, bound
//! through the weight map, and its traced step graph. The rows that run them on an executor are
//! `poot_model_rows::weight_map_rows`.

use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::model::{LogitRows, Model, StepShape, StepSpec};
use crate::registry::{RawConfig, Registry};
use poot_graph_ir::Graph;
use poot_graph_plan::{WeightFormats, bind_packed_weights};
use poot_quant::format::WeightFormat;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey, WeightStore};
use poot_quant::{PackedPayload, StoredBytes};
use poot_tensor::DType;
use poot_weights::{AttnRole, FfnRole, WeightMap, WeightRole, WeightView};

/// A qwen2 checkpoint's dimensions.
#[derive(Clone, Copy, Debug)]
pub struct Qwen2Dims {
    /// Vocabulary size (embedding rows).
    pub vocab: usize,
    /// Hidden width.
    pub hidden: usize,
    /// Feed-forward width.
    pub inter: usize,
    /// Layer count.
    pub layers: usize,
    /// Query head count.
    pub heads: usize,
    /// Key/value head count.
    pub kv_heads: usize,
}

/// A tiny qwen2 whose Q and K projections share one shape (so swapping their views binds) and
/// whose projection widths are multiples of 32 (so a Q8_0 copy is a valid checkpoint).
pub const DIMS: Qwen2Dims = Qwen2Dims {
    vocab: 48,
    hidden: 64,
    inter: 96,
    layers: 2,
    heads: 4,
    kv_heads: 4,
};

/// How a fixture store holds its projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projections {
    /// Dense BF16 projections.
    Bf16,
    /// Packed Q8_0 projections.
    Q8_0,
}

/// A model, the store it was built over, and its weight map.
#[derive(Debug)]
pub struct MappedModel {
    /// The built model.
    pub model: Box<dyn Model>,
    /// The store the model was built over.
    pub store: Arc<WeightStore>,
    /// The model's weight map over that store.
    pub map: Arc<WeightMap>,
}

/// Deterministic values in `[-0.5, 0.5)`.
pub fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// `values` as a dense F32 or BF16 stored tensor of `shape`.
pub fn dense_entry(dtype: DType, shape: Vec<usize>, values: &[f32]) -> WeightEntry {
    let bytes: Vec<u8> = match dtype {
        DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        other => panic!("fixture weights are F32 or BF16, not {other:?}"),
    };
    WeightEntry::Dense(DenseWeight::try_new(dtype, shape, StoredBytes::from(bytes)).unwrap())
}

/// A qwen2 checkpoint of `dims` in HF names: norms near 1, everything else small and centred, the
/// head untied, the embedding stored as `embed`, the projections as `projections`; built into its
/// `Model` through the shipped registry.
pub fn qwen2(dims: Qwen2Dims, projections: Projections, embed: DType) -> MappedModel {
    let Qwen2Dims {
        vocab,
        hidden: h,
        inter,
        layers,
        heads,
        kv_heads,
    } = dims;
    let d = h / heads;
    let (q, kv) = (heads * d, kv_heads * d);
    let mut tensors: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, h]),
        ("model.norm.weight".into(), vec![h]),
        ("lm_head.weight".into(), vec![vocab, h]),
    ];
    for l in 0..layers {
        let k = |s: &str| format!("model.layers.{l}.{s}");
        tensors.extend([
            (k("input_layernorm.weight"), vec![h]),
            (k("post_attention_layernorm.weight"), vec![h]),
            (k("self_attn.q_proj.weight"), vec![q, h]),
            (k("self_attn.k_proj.weight"), vec![kv, h]),
            (k("self_attn.v_proj.weight"), vec![kv, h]),
            (k("self_attn.o_proj.weight"), vec![h, q]),
            (k("self_attn.q_proj.bias"), vec![q]),
            (k("self_attn.k_proj.bias"), vec![kv]),
            (k("self_attn.v_proj.bias"), vec![kv]),
            (k("mlp.gate_proj.weight"), vec![inter, h]),
            (k("mlp.up_proj.weight"), vec![inter, h]),
            (k("mlp.down_proj.weight"), vec![h, inter]),
        ]);
    }
    let mut store = WeightStore::builder();
    for (seed, (key, shape)) in tensors.into_iter().enumerate() {
        let seed = seed as u64 + 1;
        let n: usize = shape.iter().product();
        let entry = if key.ends_with("_proj.weight") && projections == Projections::Q8_0 {
            WeightEntry::Packed(Arc::new(poot_quant::test_support::packed::random_payload(
                WeightFormat::Q8_0,
                [shape[0], shape[1]],
                seed,
            )))
        } else if key.ends_with("norm.weight") {
            let values: Vec<f32> = random(n, seed).iter().map(|u| 1.0 + 0.2 * u).collect();
            dense_entry(DType::BF16, shape, &values)
        } else {
            let values: Vec<f32> = random(n, seed).iter().map(|u| 0.5 * u).collect();
            let dtype = if key == "model.embed_tokens.weight" {
                embed
            } else {
                DType::BF16
            };
            dense_entry(dtype, shape, &values)
        };
        store.insert(key, entry).unwrap();
    }
    let store = store.build();
    let config = serde_json::json!({
        "model_type": "qwen2",
        "vocab_size": vocab,
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "eos_token_id": vocab - 1,
        "bos_token_id": 1,
    });
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let model = Registry::builtin()
        .unwrap()
        .build(&raw, &store)
        .unwrap_or_else(|e| panic!("{e}"))
        .model;
    let map = Arc::new(model.weights().clone());
    MappedModel {
        model,
        store: Arc::new(store),
        map,
    }
}

/// `entry`'s leading-axis rows `rows`, as a store entry of its own.
fn rows_of(entry: &WeightEntry, rows: std::ops::Range<usize>) -> WeightEntry {
    match entry {
        WeightEntry::Dense(d) => {
            let row_bytes = d.bytes().len() / d.shape()[0];
            let mut shape = d.shape().to_vec();
            shape[0] = rows.len();
            let bytes = &d.bytes().as_slice()[rows.start * row_bytes..rows.end * row_bytes];
            WeightEntry::Dense(
                DenseWeight::try_new(d.dtype(), shape, StoredBytes::from(bytes.to_vec())).unwrap(),
            )
        }
        WeightEntry::Packed(p) => {
            let rows: Vec<usize> = rows.collect();
            WeightEntry::Packed(Arc::new(PackedPayload::gather_rows(&[p], &rows).unwrap()))
        }
    }
}

/// `parts` stacked along the leading axis, as one store entry.
fn stacked(parts: &[&WeightEntry]) -> WeightEntry {
    match parts[0] {
        WeightEntry::Dense(first) => {
            let mut shape = first.shape().to_vec();
            shape[0] = 0;
            let mut bytes = Vec::new();
            for part in parts {
                let WeightEntry::Dense(d) = part else {
                    panic!("mixed parts")
                };
                shape[0] += d.shape()[0];
                bytes.extend_from_slice(d.bytes().as_slice());
            }
            WeightEntry::Dense(
                DenseWeight::try_new(first.dtype(), shape, StoredBytes::from(bytes)).unwrap(),
            )
        }
        WeightEntry::Packed(_) => {
            let payloads: Vec<&PackedPayload> = parts
                .iter()
                .map(|part| match part {
                    WeightEntry::Packed(p) => p.as_ref(),
                    WeightEntry::Dense(_) => panic!("mixed parts"),
                })
                .collect();
            WeightEntry::Packed(Arc::new(PackedPayload::concat_rows(&payloads).unwrap()))
        }
    }
}

/// `m`'s weights re-stored the way a fused checkpoint holds them: each layer's Q, K and V in one
/// `[q + 2 kv, hidden]` entry viewed by `RowRange`, and its gate projection as two half-row
/// entries viewed by a two-part `RowStack`. The separately stored entries are gone from the store,
/// so the views are the only way to reach those bytes. Every handle equals `m`'s.
pub fn fused(m: &MappedModel) -> (Arc<WeightStore>, Arc<WeightMap>) {
    let stored = |view: &WeightView| -> WeightKey {
        let WeightView::Stored(key) = view else {
            panic!("a family map stores each weight whole")
        };
        key.clone()
    };
    let mut replaced: Vec<WeightKey> = Vec::new();
    let mut added: Vec<(String, WeightEntry)> = Vec::new();
    let mut views: Vec<(poot_weights::WeightId, WeightView)> = Vec::new();
    for (id, view, _) in m.map.iter() {
        let layer = id.layer;
        let view = match (layer, id.role) {
            (Some(l), WeightRole::Attn(AttnRole::Q)) => {
                let keys = [AttnRole::Q, AttnRole::K, AttnRole::V].map(|role| {
                    let other = poot_weights::WeightId::layer(l, WeightRole::Attn(role));
                    stored(m.map.view(other).unwrap())
                });
                let entries: Vec<&WeightEntry> = keys
                    .iter()
                    .map(|k| m.store.get(k.as_str()).unwrap())
                    .collect();
                let fused_key = format!("model.layers.{l}.self_attn.qkv_proj");
                added.push((fused_key.clone(), stacked(&entries)));
                replaced.extend(keys);
                let rows = entries[0].shape()[0];
                WeightView::RowRange {
                    key: fused_key.into(),
                    rows: 0..rows,
                }
            }
            (Some(l), WeightRole::Attn(role @ (AttnRole::K | AttnRole::V))) => {
                let row_count = |role| {
                    let other = poot_weights::WeightId::layer(l, WeightRole::Attn(role));
                    m.map.handle(other).unwrap().shape[0]
                };
                let (q, k) = (row_count(AttnRole::Q), row_count(AttnRole::K));
                let start = if role == AttnRole::K { q } else { q + k };
                WeightView::RowRange {
                    key: format!("model.layers.{l}.self_attn.qkv_proj").into(),
                    rows: start..start + row_count(role),
                }
            }
            (Some(l), WeightRole::Ffn(FfnRole::Gate)) => {
                let key = stored(view);
                let entry = m.store.get(key.as_str()).unwrap();
                let half = entry.shape()[0] / 2;
                let parts = [0..half, half..entry.shape()[0]];
                let keys: Vec<WeightKey> = (0..2)
                    .map(|i| WeightKey::from(format!("model.layers.{l}.mlp.gate_proj.part{i}")))
                    .collect();
                for (k, rows) in keys.iter().zip(parts) {
                    added.push((k.as_str().to_string(), rows_of(entry, rows)));
                }
                replaced.push(key);
                WeightView::RowStack(keys)
            }
            _ => view.clone(),
        };
        views.push((id, view));
    }
    let mut store = WeightStore::builder();
    for (key, entry) in m.store.iter() {
        if !replaced.contains(key) {
            store.insert(key.clone(), entry.clone()).unwrap();
        }
    }
    for (key, entry) in added {
        store.insert(key, entry).unwrap();
    }
    let store = store.build();
    let mut map = WeightMap::builder(&store);
    for (id, view) in views {
        map.map(id, view).unwrap();
    }
    let map = map.build();
    for (id, _, handle) in m.map.iter() {
        assert_eq!(
            map.handle(id),
            Some(handle),
            "{id}: the fused view's handle"
        );
    }
    (Arc::new(store), Arc::new(map))
}

/// `model`'s graph for a `step` program of `tokens` new tokens over a cache of `capacity`, logits at
/// every token, its packed weights bound from `map`.
pub fn trace(model: &dyn Model, map: &WeightMap, tokens: usize, capacity: usize) -> Graph {
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(tokens).unwrap(),
        NonZeroUsize::new(capacity).unwrap(),
    )
    .with_logits(LogitRows::All);
    let g = model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    bind_packed_weights(&g, &WeightFormats::from_weight_map(map)).unwrap()
}

/// The cache capacity every fixture step traces with.
pub const CAPACITY: usize = 8;
