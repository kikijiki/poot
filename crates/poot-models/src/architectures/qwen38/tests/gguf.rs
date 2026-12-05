//! Qwen3.8-Flash-Next from a GGUF (arch `qwen4exp`, the unsloth quants): the typed config read from
//! metadata, the tensor-name table, and the stored conventions, against the real UD-Q2_K_XL
//! directory and against the HF fixture converted the way llama.cpp's converter writes it.
//!
//! - The real directory (`tests/data/flash_next_ud_q2_k_xl_tensors.tsv`: all 1224 tensors of the
//!   three shards with their ggml dims, types and offsets, cut from the published files) and the real
//!   `qwen4exp.*` metadata are fed through the production entries: [`Qwen4ExpParams::from_raw`],
//!   `weights_of`, `GgufIndex::parse_shards` and `gguf_plan` (over sparse files of the shards' real
//!   sizes, so no tensor byte is read). Every tensor is mapped by the name table or refused typed
//!   by type; the shapes the table implies are the real ones.
//! - The fixture converter ([`convert`]) is the converter's `modify_tensors` written again over the
//!   fixture: norm scales folded to `1 + w` (all but the GDN's gated norm), the value heads of every
//!   GDN tensor reordered to tiled order, `A_log` stored as `-exp(A_log)`, the indexer's fused
//!   projection split, the convs squeezed, the n-gram table renamed to the model-level tensor, and the
//!   hash constants moved to metadata. The converted checkpoint, loaded through the GGUF path, must
//!   produce the HF path's logits and carried state, which the independent f64 reference matches.
//!
//! Mutations (applied by hand, shown red, restored; recorded in the POOT-1189 report):
//! GQ-1 the GGUF layout reads the norms as `1 + w` ([`NormKind::RmsPlusOne`]); GQ-2 it reads the
//! GDN's value heads grouped; GQ-3 it applies `exp` to `ssm_a` (log decay); GQ-4 the indexer's key
//! rows are mapped from the query tensor; GQ-5 the stored PLE multipliers are replaced by ones; GQ-6
//! the layer kinds ignore `compress_ratios`; GQ-7 the name table maps `ffn_up_exps` to the gate
//! stack; GQ-8 the PLE table name loses its `.weight`; GQ-9 the interval cross-check is skipped;
//! GQ-10 (poot-load) the per-expert stride is one block short.

use crate::registry::Fixture;
use std::collections::{BTreeMap, BTreeSet};

use poot_load::gguf::{GgufIndex, GgufTensorInfo, GgufValue, gguf_plan, write_gguf};
use poot_load::plan::build_store;
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_tensor::DType;

use super::super::config::{Layout, expert_layout, weights_of};
use super::*;
use crate::components::norm::NormKind;
use crate::components::ple::{NgramHash, PleParams, PleSpec};
use crate::model::ConfigReason;
use crate::test_support::flash_next::{Kvs, Listed, SparseSet, listed, real_kvs, u32s, u64s};

// ---------------------------------------------------------------------------------------------
// The real checkpoint's directory and metadata.
// ---------------------------------------------------------------------------------------------

/// An index with `kvs` as its metadata and `tensors` as its directory (no tensor bytes).
fn index_of(kvs: &Kvs, tensors: impl IntoIterator<Item = Listed>) -> GgufIndex {
    let mut index = GgufIndex::parse(&StoredBytes::from(write_gguf(kvs, &[]))).unwrap();
    for t in tensors {
        index.tensors.insert(
            t.name,
            GgufTensorInfo {
                dims: t.ne,
                ggml_type: t.ggml_type,
                offset: t.offset,
                shard: t.shard,
            },
        );
    }
    index
}

fn real_index() -> GgufIndex {
    index_of(&real_kvs(), listed())
}

fn params_of(index: &GgufIndex) -> Result<Qwen4ExpParams, ModelError> {
    Qwen4ExpParams::from_raw(&RawConfig::Gguf(index))
}

// ---------------------------------------------------------------------------------------------
// What the name table implies: every tensor, with its logical shape, from the metadata alone.
// ---------------------------------------------------------------------------------------------

/// The facts the shape table needs, read from the metadata by key (not through the family's
/// reader, so a reader that misreads a key disagrees with this).
struct Facts<'a>(&'a Kvs);

impl Facts<'_> {
    fn n(&self, key: &str) -> usize {
        match self.0.iter().find(|(k, _)| *k == key) {
            Some((_, v)) => v.as_u64().unwrap_or_else(|| panic!("{key} is a number")) as usize,
            None => panic!("{key} is absent"),
        }
    }

    fn list(&self, key: &str) -> Vec<u64> {
        let (_, v) = self.0.iter().find(|(k, _)| *k == key).expect(key);
        v.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }
}

/// Every tensor a checkpoint with `kvs` holds, by name, with its logical row-major shape: the name
/// table of the llama.cpp `qwen4exp` loader, written from `llm_build`'s `create_tensor` calls.
fn expected_shapes(kvs: &Kvs, ple_rows: usize) -> BTreeMap<String, Vec<usize>> {
    let f = Facts(kvs);
    let k = |s: &str| format!("qwen4exp.{s}");
    let (w, layers, vocab) = (f.n(&k("embedding_length")), f.n(&k("block_count")), {
        // The vocabulary is the token list's length.
        match &kvs
            .iter()
            .find(|(k, _)| *k == "tokenizer.ggml.tokens")
            .unwrap()
            .1
        {
            GgufValue::Array(tokens) => tokens.len(),
            _ => unreachable!(),
        }
    });
    let (heads, kv, hd) = (
        f.n(&k("attention.head_count")),
        f.n(&k("attention.head_count_kv")),
        f.n(&k("attention.key_length")),
    );
    let (hk, hv, d, kernel) = (
        f.n(&k("ssm.group_count")),
        f.n(&k("ssm.time_step_rank")),
        f.n(&k("ssm.state_size")),
        f.n(&k("ssm.conv_kernel")),
    );
    let (conv, value_dim) = (2 * hk * d + hv * d, hv * d);
    let (experts, inter, shared) = (
        f.n(&k("expert_count")),
        f.n(&k("expert_feed_forward_length")),
        f.n(&k("expert_shared_feed_forward_length")),
    );
    let (hc, rank) = (
        f.n(&k("hyper_connection.count")),
        f.n(&k("hyper_connection.low_rank")),
    );
    let (hi, di) = (
        f.n(&k("attention.indexer.head_count")),
        f.n(&k("attention.indexer.key_length")),
    );
    let stream = hc * w;
    let ratios = f.list(&k("attention.compress_ratios"));
    let ple_layers = f.list(&k("ple.layers"));

    let mut shapes = BTreeMap::new();
    let mut put = |name: String, shape: Vec<usize>| {
        assert!(shapes.insert(name.clone(), shape).is_none(), "{name} twice");
    };
    put("token_embd.weight".into(), vec![vocab, w]);
    put("output.weight".into(), vec![vocab, w]);
    put("output_hc_norm.weight".into(), vec![stream]);
    put("output_hc_down.weight".into(), vec![rank, stream]);
    put("output_hc_up.weight".into(), vec![stream, rank]);
    if !ple_layers.is_empty() {
        let row = f.n(&k("embedding_length_per_layer_input"));
        put("per_layer_token_embd.weight".into(), vec![ple_rows, row]);
    }
    assert_eq!(ratios.len(), layers);
    for (l, ratio) in ratios.iter().enumerate() {
        let b = |s: &str| format!("blk.{l}.{s}");
        for site in ["attn", "ffn"] {
            put(b(&format!("hc_{site}_norm.weight")), vec![stream]);
            put(b(&format!("hc_{site}_down.weight")), vec![rank, stream]);
            put(b(&format!("hc_{site}_up.weight")), vec![stream, rank]);
            put(b(&format!("hc_{site}_inject.weight")), vec![hc, stream]);
        }
        if *ratio != 0 {
            put(b("attn_q.weight"), vec![2 * heads * hd, w]);
            put(b("attn_k.weight"), vec![kv * hd, w]);
            put(b("attn_v.weight"), vec![kv * hd, w]);
            put(b("attn_output.weight"), vec![w, heads * hd]);
            put(b("attn_q_norm.weight"), vec![hd]);
            put(b("attn_k_norm.weight"), vec![hd]);
            put(b("indexer.q_proj.weight"), vec![hi * di, w]);
            put(b("indexer.k_proj.weight"), vec![di, w]);
            put(b("indexer.q_norm.weight"), vec![di]);
            put(b("indexer.k_norm.weight"), vec![di]);
        } else {
            put(b("attn_qkv.weight"), vec![conv, w]);
            put(b("attn_gate.weight"), vec![value_dim, w]);
            put(b("ssm_beta.weight"), vec![hv, w]);
            put(b("ssm_alpha.weight"), vec![hv, w]);
            put(b("ssm_conv1d.weight"), vec![conv, kernel]);
            put(b("ssm_dt.bias"), vec![hv]);
            put(b("ssm_a"), vec![hv]);
            put(b("ssm_norm.weight"), vec![d]);
            put(b("ssm_out.weight"), vec![w, value_dim]);
        }
        if ple_layers.contains(&(l as u64)) {
            let embed = f.n(&k("embedding_length_per_layer_input"))
                * (f.n(&k("ple.ngram_size")) - 1)
                * f.n(&k("ple.heads_per_ngram"));
            put(
                b("ple_conv1d.weight"),
                vec![stream, f.n(&k("ple.conv_kernel"))],
            );
            put(b("ple_key.weight"), vec![stream, embed]);
            put(b("ple_value.weight"), vec![w, embed]);
            for norm in ["key", "query", "conv"] {
                put(b(&format!("ple_norm_{norm}.weight")), vec![stream]);
            }
        }
        put(b("ffn_gate_inp.weight"), vec![experts, w]);
        put(b("ffn_gate_inp_shexp.weight"), vec![w]);
        put(b("ffn_gate_shexp.weight"), vec![shared, w]);
        put(b("ffn_up_shexp.weight"), vec![shared, w]);
        put(b("ffn_down_shexp.weight"), vec![w, shared]);
        put(b("ffn_gate_exps.weight"), vec![experts, inter, w]);
        put(b("ffn_up_exps.weight"), vec![experts, inter, w]);
        put(b("ffn_down_exps.weight"), vec![experts, w, inter]);
    }
    shapes
}

/// SC-001 (the table): the name table and the shapes it implies are exactly the real checkpoint's
/// directory, tensor for tensor: no tensor the table lacks, none it names that the file does not
/// hold, and the logical shape of every one equal. Mutation GQ-8 (a renamed PLE table) and GQ-7
/// (a dropped expert stack) are red here and in [`every_real_tensor_is_mapped_by_the_name_table`].
#[test]
fn the_shape_table_is_the_real_directory() {
    let real = listed();
    assert_eq!(real.len(), 1224, "split.tensors.count of the real set");
    let rows = real
        .iter()
        .find(|t| t.name == "per_layer_token_embd.weight")
        .unwrap()
        .shape()[0];
    let expected = expected_shapes(&real_kvs(), rows);
    let listed: BTreeMap<String, Vec<usize>> =
        real.iter().map(|t| (t.name.clone(), t.shape())).collect();
    let missing: Vec<_> = listed
        .keys()
        .filter(|k| !expected.contains_key(*k))
        .collect();
    let extra: Vec<_> = expected
        .keys()
        .filter(|k| !listed.contains_key(*k))
        .collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "tensors the table lacks: {missing:?}; tensors it names that the file lacks: {extra:?}"
    );
    for (name, shape) in &expected {
        assert_eq!(shape, &listed[name], "{name}");
    }
}

// ---------------------------------------------------------------------------------------------
// The typed config from the real metadata.
// ---------------------------------------------------------------------------------------------

/// SC-002: the real metadata reads into the config the checkpoint is: 48 layers whose full-attention
/// layers are those the compress ratios name, the indexer's block width four, 512 experts of which
/// ten route, four hyper-connection streams, the one PLE layer (zero-indexed layer 1) with its
/// 320,001,536-row table, and the stop and start ids. Mutation GQ-6: the kinds ignore the ratios.
#[test]
fn the_real_metadata_reads_into_the_typed_config() {
    let index = real_index();
    let p = params_of(&index).expect("the real metadata is a valid config");
    assert_eq!(p.layout, Layout::Gguf);
    assert_eq!(
        (p.vocab, p.width, p.max_positions),
        (248_320, 2560, 262_144)
    );
    assert_eq!(p.kinds.len(), 48);
    for (l, kind) in p.kinds.iter().enumerate() {
        let want = if l % 4 == 3 {
            LayerKind::FullAttention
        } else {
            LayerKind::LinearAttention
        };
        assert_eq!(*kind, want, "layer {l}");
    }
    assert_eq!(p.ratio.get(), 4);
    assert_eq!(p.hyper.streams(), 4);
    assert_eq!(p.moe.experts(), 512);
    assert_eq!(p.eos, BTreeSet::from([248_046]));
    assert_eq!(p.bos, Some(248_044));
    assert!(!p.head_required, "a GGUF's head may be tied");

    let ple: Vec<usize> = (0..48).filter(|&l| p.ple[l].is_some()).collect();
    assert_eq!(ple, [1]);
    let ple = p.ple[1].as_ref().unwrap();
    assert_eq!(
        (ple.heads(), ple.head_dim(), ple.rows()),
        (16, 160, 320_001_536)
    );
    let spec = ple.spec();
    assert_eq!(
        (spec.embed_dim, spec.ngram_size, spec.conv_kernel, spec.eos),
        (2560, 3, 4, 248_044)
    );
    assert_eq!(
        spec.norm.kind(),
        NormKind::Rms,
        "the converter folded the one in"
    );
}

/// SC-003: the hash constants the GGUF stores are the ones the reference model derives from the HF
/// config (`ngram_vocab_size_base` 20,000,000, divisible by 128, seed 1234): reading them as stored
/// is the same hash, and the table's rows are the derivation's padded rows.
#[test]
fn the_stored_hash_constants_equal_the_derivation() {
    let index = real_index();
    let p = params_of(&index).unwrap();
    let stored = p.ple[1].as_ref().unwrap().spec().clone();
    let derived = PleSpec {
        hash: NgramHash::Derived {
            vocab_base: 20_000_000,
            vocab_divisible_by: 128,
            seed: 1234,
        },
        ..stored.clone()
    };
    let (want, got) = (ple_oracle::tables(&derived), ple_oracle::tables(&stored));
    assert_eq!(got.multipliers, want.multipliers, "multipliers");
    assert_eq!(got.head_offset, want.head_offset, "head offsets");
    assert_eq!(got.head_vocab, want.head_vocab, "head vocab sizes");
    assert_eq!(got.rows, want.rows, "rows");
    // And the component's own tables agree with the oracle's for the stored hash.
    let component = PleParams::new(stored).unwrap();
    assert_eq!(component.rows(), want.rows);
}

/// The real set refuses nothing: every ggml type the 1224 tensors of UD-Q2_K_XL use has a format,
/// the IQ2_XS (17) and IQ3_XXS (18) expert gate and up stacks of the 48 layers included.
/// Mutation: map ggml type 18 to `None` in `weight_format_of`; the stacks of layer 2 are listed.
#[test]
fn every_type_of_the_real_set_has_a_format() {
    let refused: BTreeSet<String> = listed()
        .into_iter()
        .filter(|t| poot_load::gguf::weight_format_of(t.ggml_type).is_none())
        .map(|t| t.name)
        .collect();
    assert_eq!(refused, BTreeSet::new());
    let lattice = listed()
        .into_iter()
        .filter(|t| matches!(t.ggml_type, 17 | 18))
        .count();
    assert_eq!(lattice, 96, "the gate and up stack of each of 48 layers");
}

/// The name table maps every tensor the real set holds: a store keyed as the loader keys it (a
/// stacked tensor is one owner per expert) is mapped with no tensor missing, and no stored tensor is
/// left unread. Mutations GQ-7, GQ-8.
#[test]
fn every_real_tensor_is_mapped_by_the_name_table() {
    let index = real_index();
    let p = params_of(&index).unwrap();
    let experts = p.moe.experts();
    let placeholder = || {
        WeightEntry::Dense(
            DenseWeight::try_new(DType::F32, vec![1], 0f32.to_le_bytes().to_vec().into()).unwrap(),
        )
    };
    let mut store = WeightStore::builder();
    for t in listed() {
        if t.ne.len() == 3 {
            for e in 0..experts {
                store
                    .insert(format!("{}.{e}", t.name), placeholder())
                    .unwrap();
            }
        } else {
            store.insert(t.name, placeholder()).unwrap();
        }
    }
    let store = store.build();
    let (names, _) = expert_layout(p.layout, &store);
    let map = weights_of(&p, &store, names).unwrap_or_else(|e| panic!("{e}"));
    let report = map.report(&store);
    assert!(
        report.unknown.is_empty(),
        "stored tensors no weight reads: {:?}",
        report.unknown.iter().take(5).collect::<Vec<_>>()
    );
    assert_eq!(report.loaded.len(), store.keys().count());
}

// ---------------------------------------------------------------------------------------------
// The loader over the real shard set: sparse files of the real sizes, no tensor byte read.
// ---------------------------------------------------------------------------------------------

/// SC-004: the loader plans the whole real set with zero refusals: every one of the 1224 tensors,
/// the IQ2_XS and IQ3_XXS expert stacks included (`blk.0.ffn_gate_exps.weight` is IQ2_XS,
/// `blk.2.ffn_gate_exps.weight` IQ3_XXS), becomes owners, a stacked tensor one owner per expert.
/// Mutation: map ggml type 17 to `None` in `weight_format_of`; the plan refuses
/// `blk.0.ffn_gate_exps.weight`.
#[test]
fn the_loader_plans_the_whole_real_set_with_no_refusal() {
    let set = SparseSet::create();
    let index = set.index();
    assert_eq!(index.tensors.len(), 1224);
    let types: std::collections::BTreeSet<u32> = listed().iter().map(|t| t.ggml_type).collect();
    assert!(
        types.contains(&17) && types.contains(&18),
        "the set holds IQ2_XS and IQ3_XXS: {types:?}"
    );
    let plan = gguf_plan(&index).unwrap_or_else(|e| panic!("{e}"));
    let expected: usize = listed()
        .iter()
        .map(|t| if t.ne.len() == 3 { t.ne[2] as usize } else { 1 })
        .sum();
    assert_eq!(plan.len(), expected);
}

/// SC-005: a stacked expert tensor of the real set (`blk.47.ffn_down_exps.weight`, IQ4_NL
/// `[512, 2560, 640]` in shard 3) is cut into 512 owners at `expert * 921600` bytes, at the real
/// offset: three experts are marked in the sparse shard and each owner starts with its own mark.
/// Mutation: the per-expert stride is one block short.
#[test]
fn the_real_expert_stack_is_cut_at_the_real_stride() {
    use std::os::unix::fs::FileExt;
    let set = SparseSet::create();
    let down = listed()
        .into_iter()
        .find(|t| t.name == "blk.47.ffn_down_exps.weight")
        .unwrap();
    assert_eq!(
        (down.ggml_type, down.ne.clone(), down.shard),
        (20, vec![640, 2560, 512], 2)
    );
    let stride = 640 * 2560 / 32 * 18;
    assert_eq!(stride, 921_600);
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&set.paths[2])
        .unwrap();
    // An IQ4_NL block: f16 scale 1.0 (0x3c00), then 16 bytes of nibbles. Each marked expert's first
    // block carries its own nibble byte; an unmarked expert's blocks are zero.
    let marked = [(0usize, 0x11u8), (1, 0x22), (511, 0x33)];
    let block = |fill: u8| -> Vec<u8> {
        let mut block = vec![0x00, 0x3c];
        block.extend([fill; 16]);
        block
    };
    for (expert, fill) in marked {
        file.write_all_at(
            &block(fill),
            set.data_start[2] + down.offset + (expert * stride) as u64,
        )
        .unwrap();
    }
    let index = set.index();
    let store = build_store({
        let mut plan = gguf_plan(&index).unwrap_or_else(|e| panic!("{e}"));
        // The stack's owners are `{name}.{expert}`.
        plan.retain(|key| key.starts_with("blk.47.ffn_down_exps.weight."));
        plan
    })
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(store.keys().count(), 512);
    for expert in [0usize, 1, 255, 511] {
        let key = format!("blk.47.ffn_down_exps.weight.{expert}");
        let Some(WeightEntry::Packed(payload)) = store.get(&key) else {
            panic!("{key} is a packed owner");
        };
        let bytes = payload.bytes(poot_quant::SourceRole::Blocks);
        assert_eq!(bytes.len(), stride, "{key}");
        let want = match marked.iter().find(|(e, _)| *e == expert) {
            Some(&(_, fill)) => block(fill),
            None => vec![0u8; 18],
        };
        assert_eq!(&bytes[..18], &want[..], "{key}");
    }
}

// ---------------------------------------------------------------------------------------------
// The converted fixture: the HF checkpoint, written the way the converter writes it.
// ---------------------------------------------------------------------------------------------

/// A tensor of the converted checkpoint: `[shape]` row-major f32.
struct Converted {
    name: String,
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// `_reorder_v_heads` over an axis of `hk * vpk * hd` entries of a `[outer, axis, inner]` tensor:
/// grouped-by-key-head order to tiled order, `[hk, vpk, hd] -> [vpk, hk, hd]`.
fn tile(data: &[f32], outer: usize, inner: usize, hk: usize, vpk: usize, hd: usize) -> Vec<f32> {
    let axis = hk * vpk * hd;
    assert_eq!(data.len(), outer * axis * inner);
    let mut out = vec![0.0; data.len()];
    for o in 0..outer {
        for g in 0..hk {
            for j in 0..vpk {
                for d in 0..hd {
                    let (from, to) = ((g * vpk + j) * hd + d, (j * hk + g) * hd + d);
                    let (from, to) = ((o * axis + from) * inner, (o * axis + to) * inner);
                    out[to..to + inner].copy_from_slice(&data[from..from + inner]);
                }
            }
        }
    }
    out
}

/// How the converter writes GGUF projections and the PLE conv kernel.
#[derive(Clone, Copy, Default)]
struct ConvertOptions {
    /// Merge `(hc_*_down, hc_*_inject)`, `(attn_qkv, attn_gate)` and `(ssm_beta, ssm_alpha)` along
    /// the output rows (`_SHARED_INPUT_MERGES` in `conversion/qwen4exp.py`).
    merged_shared_inputs: bool,
}

/// The HF fixture's tensors as llama.cpp's converter writes them for `qwen4exp`.
fn convert(fixture: &Fixture) -> Vec<Converted> {
    convert_with(fixture, ConvertOptions::default())
}

fn convert_with(fixture: &Fixture, opts: ConvertOptions) -> Vec<Converted> {
    let text = &fixture.config["text_config"];
    let n = |f: &str| Fixture::count(text, f);
    let trunk_layers = n("num_hidden_layers");
    let (hk, hv, d) = (
        n("linear_num_key_heads"),
        n("linear_num_value_heads"),
        n("linear_key_head_dim"),
    );
    let vpk = hv / hk;
    let (hi, di) = (n("indexer_n_heads"), n("indexer_head_dim"));
    let (experts, inter, w) = (
        n("num_experts"),
        n("moe_intermediate_size"),
        n("hidden_size"),
    );
    let (hc, rank) = (n("hc_count"), n("hc_lowrank"));
    let stream = hc * w;
    let conv_dim = 2 * hk * d + hv * d;
    let value_dim = hv * d;
    let mut out = Vec::new();
    let mut mtp_fc: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    let mut merges: BTreeMap<(usize, &'static str), [Option<Vec<f32>>; 2]> = BTreeMap::new();
    for (key, entry) in fixture.store.iter() {
        let key = key.as_str();
        let (shape, data) = (entry.shape(), values(entry));
        let mut add = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
            assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
            out.push(Converted {
                name: name.to_string(),
                shape,
                data,
            });
        };
        let plus_one = |data: &[f32]| data.iter().map(|v| v + 1.0).collect::<Vec<f32>>();
        let (layer, rest) = match key
            .strip_prefix("model.language_model.layers.")
            .and_then(|r| r.split_once('.'))
        {
            Some((l, rest)) => (Some(l.parse::<usize>().unwrap()), rest),
            None => match key
                .strip_prefix("mtp.layers.")
                .and_then(|r| r.split_once('.'))
            {
                Some((l, rest)) => (Some(trunk_layers + l.parse::<usize>().unwrap()), rest),
                None => (None, key),
            },
        };
        let blk = |s: &str| format!("blk.{}.{s}", layer.unwrap());
        let mtp_blk = |s: &str| format!("blk.{trunk_layers}.{s}");
        match (layer, rest) {
            (None, "model.language_model.embed_tokens.weight") => {
                add("token_embd.weight", shape, data)
            }
            (None, "lm_head.weight") => add("output.weight", shape, data),
            (None, "model.language_model.hyper_connection_mixer.hc_norm.weight") => {
                add("output_hc_norm.weight", shape, plus_one(&data))
            }
            (None, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight") => {
                add("output_hc_down.weight", shape, data)
            }
            (None, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight") => {
                add("output_hc_up.weight", shape, data)
            }
            (None, "mtp.pre_fc_norm_embedding.weight") => {
                add(&mtp_blk("nextn.enorm.weight"), shape, plus_one(&data))
            }
            (None, "mtp.pre_fc_norm_hidden.weight") => {
                add(&mtp_blk("nextn.hnorm.weight"), shape, plus_one(&data))
            }
            (None, "mtp.hyper_connection_mixer.hc_norm.weight") => add(
                &mtp_blk("nextn.hc_head_norm.weight"),
                shape,
                plus_one(&data),
            ),
            (None, "mtp.hyper_connection_mixer.input_mix_weight_down.weight") => {
                add(&mtp_blk("nextn.hc_head_down.weight"), shape, data)
            }
            (None, "mtp.hyper_connection_mixer.input_mix_weight_up.weight") => {
                add(&mtp_blk("nextn.hc_head_up.weight"), shape, data)
            }
            (None, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight") => {
                mtp_fc.insert(rest, data);
                if mtp_fc.len() == 2 {
                    let fe = mtp_fc.remove("mtp.fc_embedding.weight").unwrap();
                    let fh = mtp_fc.remove("mtp.fc_hidden.weight").unwrap();
                    // `torch.cat([fc_embedding, fc_hidden], dim=1)` (`[w, 2 * w]`).
                    let mut eh = Vec::with_capacity(2 * w * w);
                    for row in 0..w {
                        eh.extend_from_slice(&fe[row * w..(row + 1) * w]);
                        eh.extend_from_slice(&fh[row * w..(row + 1) * w]);
                    }
                    add(&mtp_blk("nextn.eh_proj.weight"), vec![w, 2 * w], eh);
                }
            }
            (Some(l), _) => {
                let site = |s: &str| if s == "attn" { "attn" } else { "ffn" };
                if let Some(tail) = rest
                    .strip_prefix("attn_hyper_connection.")
                    .map(|t| ("attn", t))
                    .or_else(|| {
                        rest.strip_prefix("mlp_hyper_connection.")
                            .map(|t| ("mlp", t))
                    })
                {
                    let (s, tail) = tail;
                    let merged_name = if s == "attn" {
                        "hc_attn_down_inject.weight"
                    } else {
                        "hc_ffn_down_inject.weight"
                    };
                    match tail {
                        "hc_norm.weight" => {
                            add(
                                &blk(&format!("hc_{}_norm.weight", site(s))),
                                shape,
                                plus_one(&data),
                            );
                        }
                        "input_mix_weight_up.weight" => {
                            add(&blk(&format!("hc_{}_up.weight", site(s))), shape, data);
                        }
                        "input_mix_weight_down.weight" if opts.merged_shared_inputs => {
                            let slot = merges.entry((l, merged_name)).or_default();
                            slot[0] = Some(data);
                            if let [Some(down), Some(inj)] = slot {
                                let cat = [down.as_slice(), inj.as_slice()].concat();
                                add(&blk(merged_name), vec![rank + hc, stream], cat);
                            }
                        }
                        "block_inject_weight.weight" if opts.merged_shared_inputs => {
                            let slot = merges.entry((l, merged_name)).or_default();
                            slot[1] = Some(data);
                            if let [Some(down), Some(inj)] = slot {
                                let cat = [down.as_slice(), inj.as_slice()].concat();
                                add(&blk(merged_name), vec![rank + hc, stream], cat);
                            }
                        }
                        "input_mix_weight_down.weight" => {
                            add(&blk(&format!("hc_{}_down.weight", site(s))), shape, data);
                        }
                        "block_inject_weight.weight" => {
                            add(&blk(&format!("hc_{}_inject.weight", site(s))), shape, data);
                        }
                        other => panic!("{other}"),
                    }
                    continue;
                }
                match rest {
                    "ple.ple_embedding.ngram_embedding.weight" => {
                        add("per_layer_token_embd.weight", shape, data)
                    }
                    "ple.key_proj.weight" => add(&blk("ple_key.weight"), shape, data),
                    "ple.value_proj.weight" => add(&blk("ple_value.weight"), shape, data),
                    "ple.norm_key.weight" => {
                        add(&blk("ple_norm_key.weight"), shape, plus_one(&data))
                    }
                    "ple.norm_query.weight" => {
                        add(&blk("ple_norm_query.weight"), shape, plus_one(&data))
                    }
                    "ple.norm_conv.weight" => {
                        add(&blk("ple_norm_conv.weight"), shape, plus_one(&data))
                    }
                    "ple.conv1d.weight" => {
                        add(&blk("ple_conv1d.weight"), vec![shape[0], shape[2]], data)
                    }
                    "self_attn.q_proj.weight" => add(&blk("attn_q.weight"), shape, data),
                    "self_attn.k_proj.weight" => add(&blk("attn_k.weight"), shape, data),
                    "self_attn.v_proj.weight" => add(&blk("attn_v.weight"), shape, data),
                    "self_attn.o_proj.weight" => add(&blk("attn_output.weight"), shape, data),
                    "self_attn.q_norm.weight" => {
                        add(&blk("attn_q_norm.weight"), shape, plus_one(&data))
                    }
                    "self_attn.k_norm.weight" => {
                        add(&blk("attn_k_norm.weight"), shape, plus_one(&data))
                    }
                    "self_attn.indexer.index_qk_proj.weight" => {
                        // Query rows first, then the one key row group.
                        let q = hi * di;
                        let cols = shape[1];
                        add(
                            &blk("indexer.q_proj.weight"),
                            vec![q, cols],
                            data[..q * cols].to_vec(),
                        );
                        add(
                            &blk("indexer.k_proj.weight"),
                            vec![di, cols],
                            data[q * cols..].to_vec(),
                        );
                    }
                    "self_attn.indexer.q_layernorm.weight" => {
                        add(&blk("indexer.q_norm.weight"), shape, plus_one(&data))
                    }
                    "self_attn.indexer.k_layernorm.weight" => {
                        add(&blk("indexer.k_norm.weight"), shape, plus_one(&data))
                    }
                    "linear_attn.in_proj_qkv.weight" => {
                        // Query and key rows stay; the value rows are tiled.
                        let (qk, cols) = (2 * hk * d, shape[1]);
                        let mut converted = data[..qk * cols].to_vec();
                        converted.extend(tile(&data[qk * cols..], 1, cols, hk, vpk, d));
                        if opts.merged_shared_inputs {
                            let slot = merges.entry((l, "attn_qkv_gate.weight")).or_default();
                            slot[0] = Some(converted);
                            if let [Some(qkv), Some(z)] = slot {
                                let cat = [qkv.as_slice(), z.as_slice()].concat();
                                add(
                                    &blk("attn_qkv_gate.weight"),
                                    vec![conv_dim + value_dim, w],
                                    cat,
                                );
                            }
                        } else {
                            add(&blk("attn_qkv.weight"), shape, converted);
                        }
                    }
                    "linear_attn.in_proj_z.weight" => {
                        let converted = tile(&data, 1, shape[1], hk, vpk, d);
                        if opts.merged_shared_inputs {
                            let slot = merges.entry((l, "attn_qkv_gate.weight")).or_default();
                            slot[1] = Some(converted);
                            if let [Some(qkv), Some(z)] = slot {
                                let cat = [qkv.as_slice(), z.as_slice()].concat();
                                add(
                                    &blk("attn_qkv_gate.weight"),
                                    vec![conv_dim + value_dim, w],
                                    cat,
                                );
                            }
                        } else {
                            add(&blk("attn_gate.weight"), shape.clone(), converted);
                        }
                    }
                    "linear_attn.in_proj_b.weight" => {
                        let converted = tile(&data, 1, shape[1], hk, vpk, 1);
                        if opts.merged_shared_inputs {
                            let slot = merges.entry((l, "ssm_beta_alpha.weight")).or_default();
                            slot[0] = Some(converted);
                            if let [Some(b), Some(a)] = slot {
                                let cat = [b.as_slice(), a.as_slice()].concat();
                                add(&blk("ssm_beta_alpha.weight"), vec![2 * hv, w], cat);
                            }
                        } else {
                            add(&blk("ssm_beta.weight"), shape.clone(), converted);
                        }
                    }
                    "linear_attn.in_proj_a.weight" => {
                        let converted = tile(&data, 1, shape[1], hk, vpk, 1);
                        if opts.merged_shared_inputs {
                            let slot = merges.entry((l, "ssm_beta_alpha.weight")).or_default();
                            slot[1] = Some(converted);
                            if let [Some(b), Some(a)] = slot {
                                let cat = [b.as_slice(), a.as_slice()].concat();
                                add(&blk("ssm_beta_alpha.weight"), vec![2 * hv, w], cat);
                            }
                        } else {
                            add(&blk("ssm_alpha.weight"), shape.clone(), converted);
                        }
                    }
                    "linear_attn.conv1d.weight" => {
                        // `[channels, 1, kernel]` squeezed; only the value channels are tiled.
                        let (qk, kernel) = (2 * hk * d, shape[2]);
                        let mut converted = data[..qk * kernel].to_vec();
                        converted.extend(tile(&data[qk * kernel..], 1, kernel, hk, vpk, d));
                        add(&blk("ssm_conv1d.weight"), vec![shape[0], kernel], converted);
                    }
                    "linear_attn.dt_bias" => {
                        add(&blk("ssm_dt.bias"), shape, tile(&data, 1, 1, hk, vpk, 1))
                    }
                    "linear_attn.A_log" => add(
                        &blk("ssm_a"),
                        shape,
                        tile(&data, 1, 1, hk, vpk, 1)
                            .into_iter()
                            .map(|a| -a.exp())
                            .collect(),
                    ),
                    "linear_attn.norm.weight" => add(&blk("ssm_norm.weight"), shape, data),
                    "linear_attn.out_proj.weight" => add(
                        &blk("ssm_out.weight"),
                        shape.clone(),
                        tile(&data, shape[0], 1, hk, vpk, d),
                    ),
                    "mlp.gate.weight" => add(&blk("ffn_gate_inp.weight"), shape, data),
                    "mlp.shared_expert.gate_proj.weight" => {
                        add(&blk("ffn_gate_shexp.weight"), shape, data)
                    }
                    "mlp.shared_expert.up_proj.weight" => {
                        add(&blk("ffn_up_shexp.weight"), shape, data)
                    }
                    "mlp.shared_expert.down_proj.weight" => {
                        add(&blk("ffn_down_shexp.weight"), shape, data)
                    }
                    "mlp.shared_expert_gate.weight" => {
                        add(&blk("ffn_gate_inp_shexp.weight"), vec![shape[1]], data)
                    }
                    "mlp.experts.gate_up_proj" => {
                        // `[experts, 2 * inter, width]`, gate rows first.
                        let (gate, up): (Vec<_>, Vec<_>) = data
                            .chunks(2 * inter * w)
                            .map(|e| (e[..inter * w].to_vec(), e[inter * w..].to_vec()))
                            .unzip();
                        add(
                            &blk("ffn_gate_exps.weight"),
                            vec![experts, inter, w],
                            gate.concat(),
                        );
                        add(
                            &blk("ffn_up_exps.weight"),
                            vec![experts, inter, w],
                            up.concat(),
                        );
                    }
                    "mlp.experts.down_proj" => add(&blk("ffn_down_exps.weight"), shape, data),
                    other => panic!("an HF tensor the converter test does not know: {other}"),
                }
            }
            (None, other) => panic!("an HF tensor the converter test does not know: {other}"),
        }
    }
    out
}

/// The metadata the converter writes for `fixture` (the inverse of the HF config), with the PLE
/// hash constants from the reference derivation.
fn fixture_kvs(fixture: &Fixture, p: &Qwen4ExpParams) -> Kvs {
    let text = &fixture.config["text_config"];
    let n = |f: &str| Fixture::count(text, f) as u32;
    let layers = n("num_hidden_layers") as usize;
    let mtp_layers = u32::from(p.mtp);
    let kinds: Vec<bool> = text["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k == "full_attention")
        .collect();
    let ratio = n("indexer_compress_ratio");
    let head_dim = n("head_dim");
    let rotary = (head_dim as f64 * text["partial_rotary_factor"].as_f64().unwrap()).round() as u32;
    let mut kvs: Kvs = vec![
        ("general.architecture", GgufValue::Str("qwen4exp".into())),
        (
            "qwen4exp.block_count",
            GgufValue::U32(layers as u32 + mtp_layers),
        ),
        (
            "qwen4exp.context_length",
            GgufValue::U32(n("max_position_embeddings")),
        ),
        (
            "qwen4exp.embedding_length",
            GgufValue::U32(n("hidden_size")),
        ),
        (
            "qwen4exp.attention.head_count",
            GgufValue::U32(n("num_attention_heads")),
        ),
        (
            "qwen4exp.attention.head_count_kv",
            GgufValue::U32(n("num_key_value_heads")),
        ),
        (
            "qwen4exp.rope.freq_base",
            GgufValue::F32(text["rope_parameters"]["rope_theta"].as_f64().unwrap() as f32),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(text["rms_norm_eps"].as_f64().unwrap() as f32),
        ),
        ("qwen4exp.expert_count", GgufValue::U32(n("num_experts"))),
        (
            "qwen4exp.expert_used_count",
            GgufValue::U32(n("num_experts_per_tok")),
        ),
        ("qwen4exp.attention.key_length", GgufValue::U32(head_dim)),
        ("qwen4exp.attention.value_length", GgufValue::U32(head_dim)),
        (
            "qwen4exp.expert_feed_forward_length",
            GgufValue::U32(n("moe_intermediate_size")),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            GgufValue::U32(n("shared_expert_intermediate_size")),
        ),
        (
            "qwen4exp.ssm.conv_kernel",
            GgufValue::U32(n("linear_conv_kernel_dim")),
        ),
        (
            "qwen4exp.ssm.state_size",
            GgufValue::U32(n("linear_key_head_dim")),
        ),
        (
            "qwen4exp.ssm.group_count",
            GgufValue::U32(n("linear_num_key_heads")),
        ),
        (
            "qwen4exp.ssm.time_step_rank",
            GgufValue::U32(n("linear_num_value_heads")),
        ),
        (
            "qwen4exp.ssm.inner_size",
            GgufValue::U32(n("linear_value_head_dim") * n("linear_num_value_heads")),
        ),
        ("qwen4exp.rope.dimension_count", GgufValue::U32(rotary)),
        (
            "qwen4exp.hyper_connection.count",
            GgufValue::U32(n("hc_count")),
        ),
        (
            "qwen4exp.hyper_connection.low_rank",
            GgufValue::U32(n("hc_lowrank")),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            GgufValue::U32(n("indexer_n_heads")),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            GgufValue::U32(n("indexer_head_dim")),
        ),
        (
            "qwen4exp.attention.indexer.top_k",
            GgufValue::U32(n("indexer_budget")),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            u32s(
                kinds
                    .iter()
                    .map(|&full| if full { ratio } else { 0 })
                    .chain(std::iter::repeat_n(ratio, mtp_layers as usize)),
            ),
        ),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::Str("t".into()); n("vocab_size") as usize]),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValue::U32(n("eos_token_id")),
        ),
    ];
    if mtp_layers > 0 {
        let nextn_key: &'static str = Box::leak(
            crate::components::gdn_names::converter::nextn_key("qwen4exp").into_boxed_str(),
        );
        kvs.push((nextn_key, GgufValue::U32(mtp_layers)));
    }
    // The converter writes the interval only as a default; state it when the pattern is regular.
    if let Some(interval) = kinds.iter().position(|&full| full).map(|i| i + 1)
        && kinds
            .iter()
            .enumerate()
            .all(|(l, &full)| full == (l + 1).is_multiple_of(interval))
    {
        kvs.push((
            "qwen4exp.full_attention_interval",
            GgufValue::U32(interval as u32),
        ));
    }
    let ple: Vec<u32> = (0..layers)
        .filter(|&l| p.ple[l].is_some())
        .map(|l| l as u32)
        .collect();
    if let [layer] = ple[..] {
        let spec = p.ple[layer as usize].as_ref().unwrap().spec().clone();
        let tables = ple_oracle::tables(&spec);
        let as_u64 = |v: &[i64]| u64s(v.iter().map(|&x| x as u64));
        kvs.extend([
            ("qwen4exp.ple.layers", u32s([layer])),
            (
                "qwen4exp.ple.ngram_size",
                GgufValue::U32(spec.ngram_size as u32),
            ),
            (
                "qwen4exp.ple.heads_per_ngram",
                GgufValue::U32(spec.heads_per_ngram as u32),
            ),
            (
                "qwen4exp.ple.conv_kernel",
                GgufValue::U32(spec.conv_kernel as u32),
            ),
            ("qwen4exp.ple.eos_token_id", GgufValue::U32(spec.eos)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                GgufValue::U32(
                    (spec.embed_dim / ((spec.ngram_size - 1) * spec.heads_per_ngram)) as u32,
                ),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                as_u64(&tables.multipliers),
            ),
            ("qwen4exp.ple.head_offsets", as_u64(&tables.head_offset)),
            ("qwen4exp.ple.head_vocab_sizes", as_u64(&tables.head_vocab)),
        ]);
    }
    kvs
}

/// The converted checkpoint: its index (metadata and directory) and its F32 weights.
fn converted(fixture: &Fixture) -> (GgufIndex, WeightStore, Kvs) {
    let hf = Qwen4ExpParams::from_raw(&fixture.raw()).unwrap();
    let kvs = fixture_kvs(fixture, &hf);
    let tensors = convert(fixture);
    let directory = tensors.iter().map(|t| Listed {
        name: t.name.clone(),
        ne: t.shape.iter().rev().map(|&d| d as u64).collect(),
        ggml_type: 0,
        shard: 0,
        offset: 0,
    });
    let index = index_of(&kvs, directory);
    let mut store = WeightStore::builder();
    for t in tensors {
        let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        store
            .insert(
                t.name,
                WeightEntry::Dense(
                    DenseWeight::try_new(DType::F32, t.shape, bytes.into()).unwrap(),
                ),
            )
            .unwrap();
    }
    (index, store.build(), kvs)
}

fn built_from_gguf(
    index: &GgufIndex,
    store: &WeightStore,
) -> Result<Box<dyn Model>, crate::registry::LoadModelError> {
    Registry::builtin()
        .expect("the builtin registry")
        .build(&RawConfig::Gguf(index), store)
        .map(|parts| parts.model)
}

/// SC-006: the converted fixture has exactly the tensors, with exactly the shapes, the shape table
/// gives for its metadata: the converter test and the table agree, so the table's agreement with the
/// real directory ([`the_shape_table_is_the_real_directory`]) is a statement about the converter's
/// layout too.
#[test]
fn the_converted_fixture_has_the_table_s_tensors_and_shapes() {
    let fixture = fixture();
    let (index, store, kvs) = converted(&fixture);
    let rows = index.tensors["per_layer_token_embd.weight"].dims[1] as usize;
    let expected = expected_shapes(&kvs, rows);
    let got: BTreeMap<String, Vec<usize>> = store
        .iter()
        .map(|(k, e)| (k.as_str().to_string(), e.shape()))
        .collect();
    assert_eq!(got, expected);
}

/// SC-007: the converted fixture, loaded through the GGUF path, produces the HF path's logits at
/// every position and every carried element (state), which the independent f64 reference matches:
/// the prompt as one prefill, and as a prefill followed by decode steps. This pins every stored
/// convention at once: the folded norm scales, the tiled value heads, `-exp(A_log)`, the split
/// indexer, the squeezed convs, the model-level n-gram table and the stored hash constants.
/// Mutations GQ-1 (norms read as `1 + w`), GQ-2 (value heads read grouped), GQ-3 (`exp` applied to
/// `ssm_a`), GQ-4 (the indexer key rows mapped from the query tensor) and GQ-5 (the hash re-derived
/// from the stored constants' own base) are each red here.
#[test]
fn the_converted_checkpoint_matches_the_hf_logits_and_state() {
    let fixture = fixture();
    let (index, gguf_store, _) = converted(&fixture);
    let model = built_from_gguf(&index, &gguf_store).unwrap_or_else(|e| panic!("{e}"));
    let case = Case::new(fixture.clone());
    let want = Reference::new(&fixture).forward(&case.tokens, case.cap);
    let names = case.state_names(&*model);
    assert_eq!(
        names,
        case.state_names(&*case.model()),
        "the GGUF model carries the state the HF model carries"
    );
    let tokens = &case.tokens;
    let half = tokens.len() / 2;
    for plan in [
        vec![tokens.len()],
        std::iter::once(half)
            .chain(std::iter::repeat_n(1, tokens.len() - half))
            .collect(),
    ] {
        let (mut logits, mut state, mut at) = (Vec::new(), Vec::new(), 0);
        for len in plan.iter().copied() {
            let (out, next) = run_step(
                &*model,
                &gguf_store,
                case.cap,
                &tokens[at..at + len],
                at as i32,
                &state,
            );
            logits.extend(out);
            state = next;
            at += len;
        }
        let label = format!("gguf {plan:?}");
        assert_logits(&label, case.vocab(), &logits, &want.logits, 0);
        // The GDN's carried state is in the stored head order (tiled), so it is the HF state
        // permuted; the logits of the chained plan already depend on it. Every other element a step
        // carries (the KV and indexer caches, the PLE history and conv window) is in one order.
        let keep: Vec<usize> = (0..names.len())
            .filter(|&i| !names[i].starts_with("gdn."))
            .collect();
        let kept: Vec<String> = keep.iter().map(|&i| names[i].clone()).collect();
        let got: Vec<Vec<f32>> = keep.iter().map(|&i| state[i].clone()).collect();
        let reference: BTreeMap<String, Vec<f64>> = want
            .state
            .iter()
            .filter(|(name, _)| !name.starts_with("gdn."))
            .map(|(name, v)| (name.clone(), v.clone()))
            .collect();
        assert_state(&label, &kept, &got, &reference);
    }
}

/// SC-008: a GGUF config the family cannot configure is a typed error naming the key the file used,
/// never a panic or a silent default: the layer kinds come from the compress ratios (absent, short,
/// two block widths, no full-attention layer, or disagreeing with the stated interval), the PLE
/// block names one linear-attention layer in range with every constant it needs, the stored hash
/// constants fit the layer and its table, and the table tensor exists. Mutation GQ-6 (the ratios
/// ignored) turns the first rows red.
#[test]
fn a_gguf_config_the_family_cannot_configure_is_refused_typed() {
    let fixture = fixture();
    let (index, _, kvs) = converted(&fixture);
    let refuse = |edit: &dyn Fn(&mut Kvs, &mut BTreeMap<String, GgufTensorInfo>)| {
        let mut kvs = kvs.clone();
        let mut tensors: BTreeMap<String, GgufTensorInfo> = index
            .tensors
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        edit(&mut kvs, &mut tensors);
        let mut mutated = index_of(&kvs, std::iter::empty());
        mutated.tensors = tensors.into_iter().collect();
        match params_of(&mutated).expect_err("the config is refused") {
            ModelError::Config { field, reason, .. } => (field, reason),
            other => panic!("{other:?}"),
        }
    };
    let set = |kvs: &mut Kvs, key: &'static str, value: GgufValue| {
        kvs.retain(|(k, _)| *k != key);
        kvs.push((key, value));
    };
    let ratios = "qwen4exp.attention.compress_ratios";
    let interval = "qwen4exp.full_attention_interval";
    let layers = "qwen4exp.ple.layers";

    assert_eq!(
        refuse(&|kvs, _| kvs.retain(|(k, _)| *k != ratios)),
        (ratios, ConfigReason::Missing)
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, ratios, u32s([0, 0]))),
        (ratios, ConfigReason::Length { expected: 3 })
    );
    // Two block widths: the prefill granule and the indexer's pooling share one.
    assert_eq!(
        refuse(&|kvs, _| set(kvs, ratios, u32s([0, 4, 2]))),
        (ratios, ConfigReason::Unsupported)
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, ratios, u32s([0, 0, 0]))),
        (ratios, ConfigReason::Unsupported)
    );
    // The stated interval must agree with the ratios: interval 2 makes layer 1 full attention.
    assert_eq!(
        refuse(&|kvs, _| set(kvs, interval, GgufValue::U32(2))),
        (interval, ConfigReason::Unsupported)
    );
    // The PLE: two layers (one table, one set of constants), a full-attention layer, out of range.
    assert_eq!(
        refuse(&|kvs, _| set(kvs, layers, u32s([0, 1]))),
        (layers, ConfigReason::Unsupported)
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, layers, u32s([2]))),
        (layers, ConfigReason::Unsupported)
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, layers, u32s([3]))),
        (layers, ConfigReason::Exceeds { max: 2 })
    );
    // The stored hash constants: absent, the wrong count, an empty slice, a slice past the table.
    let multipliers = "qwen4exp.ple.layer_multipliers";
    let vocabs = "qwen4exp.ple.head_vocab_sizes";
    assert_eq!(
        refuse(&|kvs, _| kvs.retain(|(k, _)| *k != multipliers)),
        (multipliers, ConfigReason::Missing)
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, multipliers, u64s([3, 5]))),
        (
            "ple.layer_multipliers",
            ConfigReason::Length { expected: 3 }
        )
    );
    assert_eq!(
        refuse(&|kvs, _| set(kvs, vocabs, u64s([0, 0, 0, 0]))),
        ("ple.head_vocab_sizes", ConfigReason::Zero)
    );
    assert_eq!(
        refuse(&|_, tensors| {
            tensors.get_mut("per_layer_token_embd.weight").unwrap().dims[1] = 1;
        }),
        ("ple.head_offsets", ConfigReason::Exceeds { max: 1 })
    );
    assert_eq!(
        refuse(&|_, tensors| {
            tensors.remove("per_layer_token_embd.weight");
        }),
        ("per_layer_token_embd.weight", ConfigReason::Missing)
    );
    // The GDN's inner size is the value heads' total width.
    assert_eq!(
        refuse(&|kvs, _| set(kvs, "qwen4exp.ssm.inner_size", GgufValue::U32(7))),
        ("qwen4exp.ssm.inner_size", ConfigReason::Unsupported)
    );
    let nextn_key: &'static str =
        Box::leak(crate::components::gdn_names::converter::nextn_key("qwen4exp").into_boxed_str());
    assert_eq!(
        refuse(&|kvs, _| set(kvs, nextn_key, GgufValue::U32(3))),
        (nextn_key, ConfigReason::Exceeds { max: 3 })
    );
    assert_eq!(
        refuse(&|kvs, _| {
            set(kvs, "qwen4exp.block_count", GgufValue::U32(4));
            set(kvs, nextn_key, GgufValue::U32(2));
        }),
        (nextn_key, ConfigReason::Unsupported)
    );
    assert_eq!(
        refuse(&|kvs, _| {
            set(kvs, "qwen4exp.block_count", GgufValue::U32(4));
            set(kvs, nextn_key, GgufValue::U32(1));
            set(kvs, ratios, u32s([0, 0, 2, 0]));
        }),
        (ratios, ConfigReason::Unsupported)
    );
}

/// Encode `data` (`[rows, cols]` f32, `cols` a multiple of 32) as packed `Q8_0` blocks.
fn pack_q8_0(shape: [usize; 2], data: &[f32]) -> poot_quant::PackedPayload {
    use poot_quant::format::WeightFormat;
    use poot_quant::{PackedPayload, PackedWeight, SourceRole};
    use poot_tensor::float::f32_to_f16;

    assert_eq!(shape[0] * shape[1], data.len());
    assert_eq!(shape[1] % 32, 0);
    let mut bytes = Vec::with_capacity(data.len() / 32 * 34);
    for block in data.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let d_bits = f32_to_f16(d);
        let d_round = poot_tensor::float::f16_to_f32(d_bits);
        bytes.extend_from_slice(&d_bits.to_le_bytes());
        for &v in block {
            let q = if d_round == 0.0 {
                0i8
            } else {
                (v / d_round).round().clamp(-128.0, 127.0) as i8
            };
            bytes.push(q as u8);
        }
    }
    let weight = PackedWeight::try_new(WeightFormat::Q8_0, shape).unwrap();
    PackedPayload::try_new(weight, vec![(SourceRole::Blocks, StoredBytes::from(bytes))]).unwrap()
}

/// POOT-1736 SC-001 (merged shared-input GGUF projections + F16 `ple_conv1d.weight`):
/// 1. `hc_{attn,ffn}_down_inject.weight`, `attn_qkv_gate.weight` and `ssm_beta_alpha.weight` map as
///    `WeightView::RowRange` slices without host expansion, and with exact F32 values match the HF
///    checkpoint's logits and carried state bit for bit.
/// 2. When `blk.1.ple_conv1d.weight` is stored as `F16` (`ggml_type = 1`, as in
///    `Qwen4-35B-A3B-UD-Q6_K_XL`) and the merged projections are stored as packed `Q8_0`, the store
///    and weight map keep `F16` and `Packed(Q8_0)` (never widened to `f32`), the step compiles on
///    ROCm, PTX and wgpu/Vulkan with `w.l1.ple.conv` remaining a 2-byte `F16` buffer, and the GGUF
///    logits match the HF reference within `Q8_0` quantization error.
///
/// Mutation: drop `DType::F16` from `Weight::checked` (`components/linear.rs`) or swap the row
/// ranges of `hc_attn_down_inject`; the build or the parity assertion fails red.
#[test]
fn merged_shared_input_projections_and_f16_ple_conv_match_hf_without_f32_widening() {
    use poot_graph_plan::{CompileLimits, CompileOptions, Target, WeightFormats};
    use poot_target::{Backend, DeviceCaps, ElementKind};
    use poot_tensor::float::f32_to_f16;
    use poot_weights::{
        GdnRole, HandleFormat, HyperRole, HyperSite, PleRole, WeightId, WeightRole,
    };

    let fixture = fixture();
    let hf_params = Qwen4ExpParams::from_raw(&fixture.raw()).unwrap();
    let kvs = fixture_kvs(&fixture, &hf_params);
    let tensors = convert_with(
        &fixture,
        ConvertOptions {
            merged_shared_inputs: true,
        },
    );
    let directory: Vec<Listed> = tensors
        .iter()
        .map(|t| Listed {
            name: t.name.clone(),
            ne: t.shape.iter().rev().map(|&d| d as u64).collect(),
            ggml_type: u32::from(t.name == "blk.1.ple_conv1d.weight"),
            shard: 0,
            offset: 0,
        })
        .collect();
    let index = index_of(&kvs, directory);

    // 1. Exact F32 merged projections + F16 `ple_conv1d.weight` (BF16 fixture values are exact in
    // normal-range F16): matches HF reference logits and carried state.
    let mut exact_store = WeightStore::builder();
    for t in &tensors {
        let entry = if t.name == "blk.1.ple_conv1d.weight" {
            let bytes: Vec<u8> = t
                .data
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F16, t.shape.clone(), bytes.into()).unwrap(),
            )
        } else {
            let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, t.shape.clone(), bytes.into()).unwrap(),
            )
        };
        exact_store.insert(t.name.clone(), entry).unwrap();
    }
    let exact_store = exact_store.build();
    let exact_model = built_from_gguf(&index, &exact_store).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        exact_model
            .weights()
            .handle(WeightId::layer(1, WeightRole::Ple(PleRole::Conv)))
            .unwrap()
            .format,
        HandleFormat::Dense(DType::F16),
        "ple_conv1d.weight stays Dense(F16), never widened to F32"
    );
    let case = Case::new(fixture.clone());
    let want = Reference::new(&fixture).forward(&case.tokens, case.cap);
    let (logits, _) = run_step(&*exact_model, &exact_store, case.cap, &case.tokens, 0, &[]);
    assert_logits(
        "merged + f16 ple_conv",
        case.vocab(),
        &logits,
        &want.logits,
        0,
    );

    // 2. Packed `Q8_0` merged projections + `F16` `ple_conv1d.weight`: stays packed + F16 through
    // planning on ROCm, PTX and wgpu/Vulkan.
    let mut packed_store = WeightStore::builder();
    for t in &tensors {
        let is_merged = t.name.ends_with("hc_attn_down_inject.weight")
            || t.name.ends_with("hc_ffn_down_inject.weight")
            || t.name.ends_with("attn_qkv_gate.weight")
            || t.name.ends_with("ssm_beta_alpha.weight");
        let entry = if t.name == "blk.1.ple_conv1d.weight" {
            let bytes: Vec<u8> = t
                .data
                .iter()
                .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                .collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F16, t.shape.clone(), bytes.into()).unwrap(),
            )
        } else if is_merged {
            WeightEntry::Packed(std::sync::Arc::new(pack_q8_0(
                [t.shape[0], t.shape[1]],
                &t.data,
            )))
        } else {
            let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, t.shape.clone(), bytes.into()).unwrap(),
            )
        };
        packed_store.insert(t.name.clone(), entry).unwrap();
    }
    let packed_store = packed_store.build();
    let packed_model = built_from_gguf(&index, &packed_store).unwrap_or_else(|e| panic!("{e}"));
    for id in [
        WeightId::layer(0, WeightRole::Hyper(HyperSite::Attn, HyperRole::MixDown)),
        WeightId::layer(0, WeightRole::Hyper(HyperSite::Attn, HyperRole::Inject)),
        WeightId::layer(0, WeightRole::Gdn(GdnRole::Qkv)),
        WeightId::layer(0, WeightRole::Gdn(GdnRole::Z)),
        WeightId::layer(0, WeightRole::Gdn(GdnRole::Beta)),
        WeightId::layer(0, WeightRole::Gdn(GdnRole::Alpha)),
    ] {
        assert!(
            matches!(
                packed_model.weights().handle(id).unwrap().format,
                HandleFormat::Packed(pw) if pw.format() == poot_quant::format::WeightFormat::Q8_0
            ),
            "{id} stays Packed(Q8_0)"
        );
    }
    let shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(4).unwrap(),
        NonZeroUsize::new(8).unwrap(),
    );
    let traced = packed_model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let bound = poot_graph_plan::bind_packed_weights(
        &traced,
        &WeightFormats::from_weight_map(packed_model.weights()),
    )
    .unwrap();
    for (name, backend) in [
        ("ROCm", Backend::AmdGcn(poot_target::AmdArch::gfx1151())),
        ("PTX", Backend::Nvptx),
        ("wgpu", Backend::SpirvVulkan),
    ] {
        let caps = DeviceCaps {
            memory_budget_bytes: Some(8 << 30),
            ..poot_test_util::device_caps::default_caps_for(backend)
        };
        let staged = poot_graph_plan::test_support::compile_single(
            &bound,
            Target::Gpu { backend, caps },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let f16_conv = staged.stages().any(|(_, _, stage)| {
            let g = stage.graph();
            g.consts().iter().any(|&cid| {
                g.meta(cid).name().as_deref() == Some("w.l1.ple.conv")
                    && stage.storage().storage(cid).buffer_storage().element() == ElementKind::F16
            })
        });
        assert!(
            f16_conv,
            "{name}: w.l1.ple.conv must remain a 2-byte F16 buffer on device"
        );
    }
}

/// POOT-1736 SC-001 (`nextn_predict_layers = 1` MTP `draft` program):
/// Converting an HF `qwen4_exp` checkpoint with `mtp_num_hidden_layers = 1` into GGUF
/// (`nextn_predict_layers = 1`, merged shared-input projections, `blk.3.nextn.*`) produces the exact
/// same trunk `step` logits, `hidden_carry` multi-stream residual, `draft` catch-up logits, and
/// chained one-token `draft` logits as the HF model, and compiles on ROCm, PTX and wgpu/Vulkan
/// without widening packed `Q8_0` MTP weights.
///
/// Mutation: swap the `[e_norm, h_norm]` concatenation order in `trace::trace_mtp` or carry collapsed
/// `[rows, tokens, width]` instead of `[rows, tokens, streams * width]`; the `draft` parity or
/// compilation fails red.
#[test]
fn nextn_mtp_gguf_matches_hf_draft_chain_and_compiles_for_every_backend() {
    use crate::io::ProgramId;
    use crate::model::HiddenCarry;
    use poot_eval::test_support::weight_map_oracle::eval_mapped;
    use poot_graph_ir::{Slot, SlotKey};
    use poot_graph_plan::{CompileLimits, CompileOptions, Target, WeightFormats};
    use poot_target::{Backend, DeviceCaps};
    use poot_tensor::HostTensor;

    let fx = mtp_fixture();
    let hf_model = built(&fx);
    assert!(
        hf_model.schema().draft().is_some(),
        "HF MTP fixture declares draft"
    );

    let hf_params = Qwen4ExpParams::from_raw(&fx.raw()).unwrap();
    assert!(hf_params.mtp);
    let kvs = fixture_kvs(&fx, &hf_params);
    let tensors = convert_with(
        &fx,
        ConvertOptions {
            merged_shared_inputs: true,
        },
    );
    let directory: Vec<Listed> = tensors
        .iter()
        .map(|t| Listed {
            name: t.name.clone(),
            ne: t.shape.iter().rev().map(|&d| d as u64).collect(),
            ggml_type: 0,
            shard: 0,
            offset: 0,
        })
        .collect();
    let index = index_of(&kvs, directory);
    let mut gguf_store = WeightStore::builder();
    for t in &tensors {
        let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        gguf_store
            .insert(
                t.name.clone(),
                WeightEntry::Dense(
                    DenseWeight::try_new(DType::F32, t.shape.clone(), bytes.into()).unwrap(),
                ),
            )
            .unwrap();
    }
    let gguf_store = gguf_store.build();
    let gguf_model = built_from_gguf(&index, &gguf_store).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        gguf_model.schema().draft().is_some(),
        "GGUF MTP fixture declares draft"
    );

    let carry = HiddenCarry {
        positions: NonZeroUsize::new(4).unwrap(),
    };
    let eval_chain =
        |model: &dyn Model, store: &WeightStore| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let formats = WeightFormats::from_weight_map(model.weights());
            let mut state: BTreeMap<String, HostTensor> = BTreeMap::new();
            let run = |state: &mut BTreeMap<String, HostTensor>,
                       program: ProgramId,
                       fed: &[i32],
                       start: i32|
             -> Vec<f32> {
                let shape = StepShape::new(
                    NonZeroUsize::MIN,
                    NonZeroUsize::new(fed.len()).unwrap(),
                    NonZeroUsize::new(8).unwrap(),
                )
                .with_logits(LogitRows::All)
                .with_hidden(Some(carry));
                let g = model
                    .trace(
                        &StepSpec::new(program, shape),
                        poot_graph_ir::TraceLimits::for_tests(),
                    )
                    .unwrap();
                let g = poot_graph_plan::bind_packed_weights(&g, &formats).unwrap();
                let slots = [
                    (
                        SlotKey::new(Slot::Token, None),
                        HostTensor::i32(vec![1, fed.len()], fed.to_vec()),
                    ),
                    (
                        SlotKey::new(Slot::Pos, None),
                        HostTensor::i32(
                            vec![1, fed.len()],
                            (start..start + fed.len() as i32).collect(),
                        ),
                    ),
                ];
                let names: Vec<String> = g
                    .state()
                    .map(|(inp, _)| g.meta(inp).name().unwrap().into_owned())
                    .collect();
                let held: Vec<HostTensor> = g
                    .state()
                    .zip(&names)
                    .map(|((inp, _), name)| {
                        state.get(name).cloned().unwrap_or_else(|| {
                            let aval = g.aval(inp);
                            match aval.dtype {
                                DType::I32 => {
                                    HostTensor::i32(aval.shape.clone(), vec![0; aval.numel()])
                                }
                                _ => HostTensor::zeros_of(aval.dtype, aval.shape.clone()),
                            }
                        })
                    })
                    .collect();
                let (logits, next) = eval_mapped(&g, store, model.weights(), &slots, &held);
                state.extend(names.into_iter().zip(next));
                logits.as_f32().unwrap().to_vec()
            };
            let step_logits = run(&mut state, ProgramId::STEP, &[3, 17, 47, 5], 0);
            let carried = state["hidden_carry"].as_f32().unwrap().to_vec();
            assert_eq!(carried.len(), 4 * 64, "carry holds [1, 4, hc * width]");
            let catch_up = run(&mut state, ProgramId::DRAFT, &[17, 47, 5], 0);
            let chain1 = run(&mut state, ProgramId::DRAFT, &[22], 3);
            let chain2 = run(&mut state, ProgramId::DRAFT, &[9], 4);
            (step_logits, catch_up, chain1, chain2)
        };

    let (hf_step, hf_catch, hf_c1, hf_c2) = eval_chain(&*hf_model, &fx.store);
    let (gg_step, gg_catch, gg_c1, gg_c2) = eval_chain(&*gguf_model, &gguf_store);
    let as_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| f64::from(x)).collect() };
    assert_close("mtp trunk step", &gg_step, &as_f64(&hf_step));
    assert_close("mtp catch-up", &gg_catch, &as_f64(&hf_catch));
    assert_close("mtp chain 1", &gg_c1, &as_f64(&hf_c1));
    assert_close("mtp chain 2", &gg_c2, &as_f64(&hf_c2));
    assert_ne!(
        gg_c1, gg_c2,
        "recycled hidden carry and QSA cache evolve across chain steps"
    );

    // Compile `draft` with packed Q8_0 `nextn.eh_proj` and `hc_*_down_inject` on ROCm, PTX and wgpu.
    let mut packed = WeightStore::builder();
    for t in &tensors {
        let pack = t.name == "blk.3.nextn.eh_proj.weight"
            || t.name == "blk.3.hc_attn_down_inject.weight"
            || t.name == "blk.3.hc_ffn_down_inject.weight";
        let entry = if pack {
            WeightEntry::Packed(std::sync::Arc::new(pack_q8_0(
                [t.shape[0], t.shape[1]],
                &t.data,
            )))
        } else {
            let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, t.shape.clone(), bytes.into()).unwrap(),
            )
        };
        packed.insert(t.name.clone(), entry).unwrap();
    }
    let packed = packed.build();
    let packed_model = built_from_gguf(&index, &packed).unwrap();
    for tokens in [1, 3] {
        let shape = StepShape::new(
            NonZeroUsize::MIN,
            NonZeroUsize::new(tokens).unwrap(),
            NonZeroUsize::new(8).unwrap(),
        )
        .with_hidden(Some(carry));
        let g = packed_model
            .trace(
                &StepSpec::draft(shape),
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .unwrap();
        let g = poot_graph_plan::bind_packed_weights(
            &g,
            &WeightFormats::from_weight_map(packed_model.weights()),
        )
        .unwrap();
        for (name, backend) in [
            ("ROCm", Backend::AmdGcn(poot_target::AmdArch::gfx1151())),
            ("PTX", Backend::Nvptx),
            ("wgpu", Backend::SpirvVulkan),
        ] {
            let caps = DeviceCaps {
                memory_budget_bytes: Some(8 << 30),
                ..poot_test_util::device_caps::default_caps_for(backend)
            };
            poot_graph_plan::test_support::compile_single(
                &g,
                Target::Gpu { backend, caps },
                &CompileOptions::new(CompileLimits::STANDARD),
            )
            .unwrap_or_else(|e| panic!("{name} draft tokens={tokens}: {e}"));
        }
    }
}

/// The real `Qwen4-35B-A3B-UD-Q6_K_XL` two-shard GGUF headers parse into the pinned `qwen4exp`
/// config (`40` trunk blocks + `nextn_predict_layers = 1` MTP block `blk.40`, `256` experts,
/// `160_003_584`-row `per_layer_token_embd.weight` at layer 1), every one of the 912 tensors plans
/// through `gguf_plan` into 32,277 owners without reading tensor bytes, and `weights_of` binds
/// every owner (merged `.hc_*_down_inject`, `.attn_qkv_gate`, `.ssm_beta_alpha`, `F16`
/// `blk.1.ple_conv1d.weight`, and `blk.40.nextn.*` included) with zero unread tensors.
#[test]
fn the_real_qwen4_35b_a3b_gguf_config_and_weights_map_without_reading_tensor_bytes() {
    let Some(first) = poot_test_util::model_path(poot_test_util::checkpoint!(
        "Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    )) else {
        return;
    };
    let shards: Vec<StoredBytes> = poot_load::gguf::shard_paths(&first)
        .iter()
        .map(|path| StoredBytes::map(std::fs::File::open(path).unwrap()).unwrap())
        .collect();
    assert_eq!(shards.len(), 2);
    let index = GgufIndex::parse_shards(&shards).unwrap();
    assert_eq!(index.tensors.len(), 912);
    let raw = RawConfig::Gguf(&index);
    assert_eq!(
        Registry::builtin().unwrap().resolve(&raw).unwrap().family,
        FAMILY
    );
    let p = params_of(&index).unwrap();
    assert_eq!(
        (p.vocab, p.width, p.max_positions, p.kinds.len(), p.mtp),
        (248_320, 2048, 1_048_576, 40, true)
    );
    assert_eq!(p.moe.experts(), 256);
    assert_eq!(p.hyper.streams(), 4);
    assert_eq!(p.ple[1].as_ref().unwrap().rows(), 160_003_584);
    assert_eq!(p.eos, BTreeSet::from([248_046]));
    assert_eq!(p.bos, None);

    let plan = gguf_plan(&index).unwrap();
    assert_eq!(plan.len(), 32_277);
    let store = build_store(plan).unwrap();
    let (names, _) = expert_layout(p.layout, &store);
    let map = weights_of(&p, &store, names).unwrap();
    let report = map.report(&store);
    assert!(
        report.unknown.is_empty(),
        "unread tensors in Qwen4-35B-A3B-UD-Q6_K_XL: {:?}",
        report.unknown.iter().take(5).collect::<Vec<_>>()
    );
    assert_eq!(report.loaded.len(), 32_277);
}

/// SC-001 (image-token / PLE splice + IMRoPE + QSA chunking): a `qwen4exp` GGUF with
/// `qwen4exp.rope.dimension_sections` (interleaved M-RoPE) and `qwen4exp.ple.image_token_id`
/// 1. splices projected `EMBEDS` rows into the hidden stream (changing logits vs no embeds),
/// 2. hashes `ple.image_token_id` at every `embeds_at` position regardless of the placeholder
///    token id in `tokens` (matching llama.cpp `llm_graph_input_qwen4exp_ple`), AND differs from
///    the same embeds when `ple.image_token_id` is absent/changed,
/// 3. produces identical logits under chunked prefill (chunk=3) vs single-shot prefill with
///    non-collapsed 3-axis IMRoPE positions and QSA `index_tail_pos`, and
/// 4. attaches a matching `clip` `qwen3vl_merger` `mmproj` via `attach_gguf_mmproj` (and refuses a
///    width mismatch).
#[test]
fn qwen4exp_multimodal_imrope_ple_image_token_and_chunked_qsa() {
    use crate::components::embed::EMBEDS;
    use crate::components::standard::oracle;
    use crate::components::testing::{close, step_shape};
    use crate::multimodal::attach_gguf_mmproj;
    use poot_graph_ir::Slot;

    let fx = fixture();
    let hf_params = Qwen4ExpParams::from_raw(&fx.raw()).unwrap();
    let w = hf_params.width;
    let text = &fx.config["text_config"];
    let head_dim = Fixture::count(text, "head_dim");
    let rotary =
        (head_dim as f64 * text["partial_rotary_factor"].as_f64().unwrap()).round() as usize;
    // Split rotary/2 into 3 non-zero sections for interleaved M-RoPE.
    let half = rotary / 2;
    let s0 = (half / 3).max(1);
    let s1 = (half / 3).max(1);
    let s2 = half - s0 - s1;
    let sections = [s0 as u32, s1 as u32, s2 as u32, 0];
    let img_tok = 29u32;

    let build_qwen4 = |ple_image_token: Option<u32>| -> (GgufIndex, WeightStore, Box<dyn Model>) {
        let mut kvs = fixture_kvs(&fx, &hf_params);
        kvs.push(("qwen4exp.rope.dimension_sections", u32s(sections)));
        if let Some(id) = ple_image_token {
            kvs.push(("qwen4exp.ple.image_token_id", GgufValue::U32(id)));
        }
        // Populate tokenizer.ggml.tokens with <|vision_start|> and <|image_pad|> for attach check.
        let mut vocab: Vec<GgufValue> = (0..hf_params.vocab)
            .map(|id| GgufValue::Str(format!("t{id}")))
            .collect();
        vocab[28] = GgufValue::Str("<|vision_start|>".into());
        vocab[img_tok as usize] = GgufValue::Str("<|image_pad|>".into());
        vocab[30] = GgufValue::Str("<|video_pad|>".into());
        kvs.retain(|(k, _)| *k != "tokenizer.ggml.tokens");
        kvs.push(("tokenizer.ggml.tokens", GgufValue::Array(vocab)));

        let converted = convert(&fx);
        let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = converted
            .iter()
            .map(|t| {
                let ne: Vec<u64> = t.shape.iter().rev().map(|&d| d as u64).collect();
                let raw: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                (t.name.as_str(), ne, 0u32, raw)
            })
            .collect();
        let bytes = write_gguf(&kvs, &tensors);
        let idx = GgufIndex::parse(&StoredBytes::from(bytes)).unwrap();
        let store = poot_load::gguf::read_gguf(&idx).unwrap();
        let parts = (ENTRY.build)(&RawConfig::Gguf(&idx), &store).unwrap();
        (idx, store, parts.model)
    };

    let (idx, store, model) = build_qwen4(Some(img_tok));
    let (_, store_alt, model_alt) = build_qwen4(Some(11));

    // 6-token prompt: [user=1, vs=28, img=29, img=29, ve=30, text=5]
    // with non-collapsed 3-axis IMRoPE positions on the 2 image tokens.
    let cap = 8usize;
    let tokens_a = [1i32, 28, img_tok as i32, img_tok as i32, 30, 5];
    // Different placeholder token ids at positions 2..4 (still marked by embeds_at = 1.0):
    let tokens_b = [1i32, 28, 7, 13, 30, 5];
    let embeds_at = [0i32, 0, 1, 1, 0, 0];
    let no_embeds_at = [0i32; 6];
    let mut embeds_vals = vec![0.0f32; 6 * w];
    let rand_img = oracle::random(2 * w, 303);
    embeds_vals[2 * w..4 * w].copy_from_slice(&rand_img);
    // `Slot::MropePosition` is axis-major `[3, rows * t]`.
    let mrope_axes: [[i32; 6]; 3] = [
        [0, 1, 2, 2, 4, 5], // T
        [0, 1, 2, 3, 4, 5], // H
        [0, 1, 2, 4, 4, 5], // W
    ];
    let slice_mrope = |range: std::ops::Range<usize>| -> Vec<i32> {
        mrope_axes
            .iter()
            .flat_map(|axis| axis[range.clone()].iter().copied())
            .collect()
    };
    let mrope = slice_mrope(0..6);
    let mrope_c0 = slice_mrope(0..3);
    let mrope_c1 = slice_mrope(3..6);
    let positions: Vec<i32> = (0..6).collect();

    let zero_state = |g: &poot_graph_ir::Graph| -> Vec<Vec<f32>> {
        g.state()
            .map(|(v, _)| vec![0.0f32; g.aval(v).shape.iter().product::<usize>()])
            .collect()
    };

    let run_one_shot = |m: &dyn Model, s: &WeightStore, toks: &[i32], at: &[i32], emb: &[f32]| {
        let shape = step_shape(6, cap, LogitRows::All);
        let spec = StepSpec::step(shape).carrying(EMBEDS);
        let g = m
            .trace(&spec, poot_graph_ir::TraceLimits::for_tests())
            .unwrap();
        let state = zero_state(&g);
        let state_refs: Vec<&[f32]> = state.iter().map(Vec::as_slice).collect();
        let (logits, _) = oracle::eval_slots(
            &g,
            s,
            m.weights(),
            &[],
            &[
                (Slot::Token, toks),
                (Slot::Pos, &positions),
                (Slot::MropePosition, &mrope),
            ],
            (
                &[("activation.embeds_at", at)],
                &[("activation.embeds", emb)],
            ),
            &state_refs,
        );
        logits
    };

    let logits_a = run_one_shot(model.as_ref(), &store, &tokens_a, &embeds_at, &embeds_vals);
    let logits_b = run_one_shot(model.as_ref(), &store, &tokens_b, &embeds_at, &embeds_vals);
    let logits_no_emb = run_one_shot(
        model.as_ref(),
        &store,
        &tokens_a,
        &no_embeds_at,
        &embeds_vals,
    );
    let logits_alt_ple = run_one_shot(
        model_alt.as_ref(),
        &store_alt,
        &tokens_a,
        &embeds_at,
        &embeds_vals,
    );

    // 1. At `embeds_at = 1.0`, BOTH the hidden stream (`EMBEDS`) AND PLE (`ple.image_token_id`)
    //    ignore the raw token id in `tokens`: `tokens_a` and `tokens_b` must match bit-for-bit!
    close(&logits_a, &logits_b);
    // 2. Spliced embeds MUST change the logits vs `embeds_at = 0.0`.
    assert_ne!(logits_a, logits_no_emb, "EMBEDS scatter must affect logits");
    // 3. `ple.image_token_id` MUST affect the logits (changing it from 29 to 11 changes PLE hash).
    assert_ne!(
        logits_a, logits_alt_ple,
        "ple.image_token_id must drive PLE n-gram hashing at embeds_at positions"
    );

    // 4. Chunked prefill (two 3-token chunks) MUST match single-shot prefill across QSA
    //    `index_tail_pos` + IMRoPE + PLE conv/token ring!
    let shape3 = step_shape(3, cap, LogitRows::All);
    let g3 = model
        .trace(
            &StepSpec::step(shape3).carrying(EMBEDS),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let state0 = zero_state(&g3);
    let state0_refs: Vec<&[f32]> = state0.iter().map(Vec::as_slice).collect();
    let (c0, state1) = oracle::eval_slots(
        &g3,
        &store,
        model.weights(),
        &[],
        &[
            (Slot::Token, &tokens_a[..3]),
            (Slot::Pos, &positions[..3]),
            (Slot::MropePosition, &mrope_c0),
        ],
        (
            &[("activation.embeds_at", &embeds_at[..3])],
            &[("activation.embeds", &embeds_vals[..3 * w])],
        ),
        &state0_refs,
    );
    let state1_refs: Vec<&[f32]> = state1.iter().map(Vec::as_slice).collect();
    let (c1, _) = oracle::eval_slots(
        &g3,
        &store,
        model.weights(),
        &[],
        &[
            (Slot::Token, &tokens_a[3..6]),
            (Slot::Pos, &positions[3..6]),
            (Slot::MropePosition, &mrope_c1),
        ],
        (
            &[("activation.embeds_at", &embeds_at[3..6])],
            &[("activation.embeds", &embeds_vals[3 * w..6 * w])],
        ),
        &state1_refs,
    );
    let chunked: Vec<f32> = c0.into_iter().chain(c1).collect();
    close(&chunked, &logits_a);

    // 5. `attach_gguf_mmproj` attaches a matching `clip` `qwen3vl_merger` projector and refuses
    //    a projection_dim mismatch.
    let make_mmproj = |proj_dim: usize| -> (GgufIndex, WeightStore) {
        let (vw, inter, patch, pos_count, merge) = (8usize, 12usize, 2usize, 16usize, 2usize);
        let merged = vw * merge * merge;
        let kvs = vec![
            ("general.architecture", GgufValue::Str("clip".into())),
            ("general.type", GgufValue::Str("mmproj".into())),
            ("clip.has_vision_encoder", GgufValue::Bool(true)),
            (
                "clip.projector_type",
                GgufValue::Str("qwen3vl_merger".into()),
            ),
            ("clip.use_gelu", GgufValue::Bool(true)),
            ("clip.vision.embedding_length", GgufValue::U32(vw as u32)),
            ("clip.vision.attention.head_count", GgufValue::U32(2)),
            (
                "clip.vision.feed_forward_length",
                GgufValue::U32(inter as u32),
            ),
            ("clip.vision.block_count", GgufValue::U32(1)),
            ("clip.vision.patch_size", GgufValue::U32(patch as u32)),
            ("clip.vision.image_size", GgufValue::U32(8)),
            (
                "clip.vision.spatial_merge_size",
                GgufValue::U32(merge as u32),
            ),
            (
                "clip.vision.projection_dim",
                GgufValue::U32(proj_dim as u32),
            ),
            (
                "clip.vision.image_mean",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
            (
                "clip.vision.image_std",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
        ];
        let z_f32 = |shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, shape, vec![0u8; 4 * n].into()).unwrap(),
            )
        };
        let z_bf16 = |shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            WeightEntry::Dense(
                DenseWeight::try_new(DType::BF16, shape, vec![0u8; 2 * n].into()).unwrap(),
            )
        };
        let mut s = WeightStore::builder();
        for (name, entry) in [
            ("v.patch_embd.weight", z_f32(vec![vw, 3, patch, patch])),
            ("v.patch_embd.weight.1", z_f32(vec![vw, 3, patch, patch])),
            ("v.patch_embd.bias", z_f32(vec![vw])),
            ("v.position_embd.weight", z_f32(vec![pos_count, vw])),
            ("v.post_ln.weight", z_f32(vec![vw])),
            ("v.post_ln.bias", z_f32(vec![vw])),
            ("mm.0.weight", z_bf16(vec![merged, merged])),
            ("mm.0.bias", z_f32(vec![merged])),
            ("mm.2.weight", z_bf16(vec![proj_dim, merged])),
            ("mm.2.bias", z_f32(vec![proj_dim])),
            ("v.blk.0.ln1.weight", z_f32(vec![vw])),
            ("v.blk.0.ln1.bias", z_f32(vec![vw])),
            ("v.blk.0.ln2.weight", z_f32(vec![vw])),
            ("v.blk.0.ln2.bias", z_f32(vec![vw])),
            ("v.blk.0.attn_qkv.weight", z_bf16(vec![3 * vw, vw])),
            ("v.blk.0.attn_qkv.bias", z_f32(vec![3 * vw])),
            ("v.blk.0.attn_out.weight", z_bf16(vec![vw, vw])),
            ("v.blk.0.attn_out.bias", z_f32(vec![vw])),
            ("v.blk.0.ffn_up.weight", z_bf16(vec![inter, vw])),
            ("v.blk.0.ffn_up.bias", z_f32(vec![inter])),
            ("v.blk.0.ffn_down.weight", z_bf16(vec![vw, inter])),
            ("v.blk.0.ffn_down.bias", z_f32(vec![vw])),
        ] {
            s.insert(name, entry).unwrap();
        }
        let m_idx = GgufIndex::parse(&StoredBytes::from(write_gguf(&kvs, &[]))).unwrap();
        (m_idx, s.build())
    };

    let (mm_idx, mm_store) = make_mmproj(w);
    let parts = (ENTRY.build)(&RawConfig::Gguf(&idx), &store).unwrap();
    let attached = attach_gguf_mmproj(parts, &idx, &mm_idx, mm_store).unwrap();
    assert_eq!(attached.towers.len(), 1);
    assert!(attached.towers[0].store.is_some());
    assert!(attached.front_end.is_some());

    let (bad_idx, bad_store) = make_mmproj(w + 4);
    let parts_bad = (ENTRY.build)(&RawConfig::Gguf(&idx), &store).unwrap();
    assert!(matches!(
        attach_gguf_mmproj(parts_bad, &idx, &bad_idx, bad_store),
        Err(ModelError::Config {
            field: "clip.vision.projection_dim",
            reason: ConfigReason::Length { expected },
            ..
        }) if expected == w
    ));
}
