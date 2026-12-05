//! Qwen4-35B-A3B UD-Q6_K_XL as published (`unsloth/Qwen4-35B-A3B-GGUF`): the real tensor directory
//! of its two GGUF shards (`tests/data/qwen4_35b_a3b_ud_q6_k_xl_tensors.tsv`, 912 tensors), the real
//! `qwen4exp.*` metadata (`block_count = 41`, `nextn_predict_layers = 1`, merged shared-input
//! projections, `F16` `blk.1.ple_conv1d.weight`, and `20.27 GiB` `Q8_0` `per_layer_token_embd.weight`
//! `[160_003_584, 128]`), and the shard set as sparse files of the real data sizes. A test that loads
//! or plans the checkpoint reads zero tensor bytes.

use poot_load::gguf::{GgufIndex, GgufValue};
use poot_quant::StoredBytes;

use super::flash_next::{Kvs, Listed, u32s, u64s};

/// The directory file: comment lines carry each shard's data size, the rest one tensor per line.
const DIRECTORY: &str = include_str!("../../tests/data/qwen4_35b_a3b_ud_q6_k_xl_tensors.tsv");

/// Every tensor of the real `Qwen4-35B-A3B-UD-Q6_K_XL` directory, in file order.
pub fn listed() -> Vec<Listed> {
    DIRECTORY
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<&str> = line.split('\t').collect();
            Listed {
                name: c[0].to_string(),
                ne: c[1].split(',').map(|d| d.parse().unwrap()).collect(),
                ggml_type: c[2].parse().unwrap(),
                shard: c[3].parse().unwrap(),
                offset: c[4].parse().unwrap(),
            }
        })
        .collect()
}

/// The data bytes of shard `shard` (the file size minus its header), from the directory's comments.
fn shard_data_bytes(shard: usize) -> u64 {
    DIRECTORY
        .lines()
        .find_map(|l| {
            let c: Vec<&str> = l.strip_prefix('#')?.split('\t').collect();
            (c[0] == "shard" && c[1].parse::<usize>().ok()? == shard).then(|| c[2].parse().unwrap())
        })
        .expect("the shard's size is listed")
}

/// The `qwen4exp.*` and tokenizer metadata of the real first shard (`Qwen4-35B-A3B-UD-Q6_K_XL`).
pub fn real_kvs() -> Kvs {
    let n = |v: u32| GgufValue::U32(v);
    vec![
        ("general.architecture", GgufValue::Str("qwen4exp".into())),
        ("qwen4exp.block_count", n(41)),
        ("qwen4exp.nextn_predict_layers", n(1)),
        ("qwen4exp.context_length", n(1_048_576)),
        ("qwen4exp.embedding_length", n(2048)),
        ("qwen4exp.attention.head_count", n(16)),
        ("qwen4exp.attention.head_count_kv", n(2)),
        ("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        ),
        ("qwen4exp.expert_count", n(256)),
        ("qwen4exp.expert_used_count", n(8)),
        ("qwen4exp.attention.key_length", n(256)),
        ("qwen4exp.attention.value_length", n(256)),
        ("qwen4exp.expert_feed_forward_length", n(512)),
        ("qwen4exp.expert_shared_feed_forward_length", n(512)),
        ("qwen4exp.ssm.conv_kernel", n(4)),
        ("qwen4exp.ssm.state_size", n(128)),
        ("qwen4exp.ssm.group_count", n(16)),
        ("qwen4exp.ssm.time_step_rank", n(32)),
        ("qwen4exp.ssm.inner_size", n(4096)),
        ("qwen4exp.full_attention_interval", n(4)),
        ("qwen4exp.rope.dimension_count", n(64)),
        (
            "qwen4exp.rope.dimension_sections",
            u32s([11, 11, 10, 0]),
        ),
        ("qwen4exp.hyper_connection.count", n(4)),
        ("qwen4exp.hyper_connection.low_rank", n(256)),
        ("qwen4exp.attention.indexer.head_count", n(4)),
        ("qwen4exp.attention.indexer.key_length", n(128)),
        ("qwen4exp.attention.indexer.top_k", n(2048)),
        (
            "qwen4exp.attention.compress_ratios",
            u32s((0..40).map(|l| if l % 4 == 3 { 4 } else { 0 }).chain([4])),
        ),
        ("qwen4exp.ple.layers", u32s([1])),
        ("qwen4exp.ple.ngram_size", n(3)),
        ("qwen4exp.ple.heads_per_ngram", n(8)),
        ("qwen4exp.ple.conv_kernel", n(4)),
        ("qwen4exp.ple.eos_token_id", n(248_044)),
        ("qwen4exp.ple.image_token_id", n(248_056)),
        ("qwen4exp.embedding_length_per_layer_input", n(128)),
        (
            "qwen4exp.ple.layer_multipliers",
            u64s([23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
        ),
        (
            "qwen4exp.ple.head_offsets",
            u64s([
                0,
                10_000_019,
                20_000_098,
                30_000_201,
                40_000_322,
                50_000_461,
                60_000_602,
                70_000_771,
                80_000_960,
                90_001_183,
                100_001_412,
                110_001_659,
                120_001_912,
                130_002_173,
                140_002_444,
                150_002_747,
            ]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes",
            u64s([
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ]),
        ),
        ("tokenizer.ggml.model", GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre", GgufValue::Str("qwen4".into())),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                (0..248_320)
                    .map(|id| GgufValue::Str(format!("t{id}")))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::Str("t1 t2".into())]),
        ),
        ("tokenizer.ggml.eos_token_id", n(248_046)),
        ("tokenizer.ggml.padding_token_id", n(248_044)),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(false)),
        ("tokenizer.ggml.add_eos_token", GgufValue::Bool(false)),
        (
            "tokenizer.chat_template",
            GgufValue::Str(
                "{%- for m in messages -%}\
                {%- if m.get('role') in ('system', 'user') -%}\
                    {{- '<|im_start|>' + m.get('role') + '\\n' + m.get('content') + '<|im_end|>\\n' -}}\
                {%- elif m.get('role') == 'assistant' -%}\
                    {{- '<|im_start|>assistant\\n' -}}\
                    {%- generation -%}\
                    {{- '<think></think>' + m.get('content') + '<|im_end|>' -}}\
                    {%- endgeneration -%}\
                    {{- '\\n' -}}\
                {%- endif -%}\
                {%- endfor -%}\
                {%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- endif -%}"
                    .into(),
            ),
        ),
    ]
}

fn header(kvs: &Kvs, tensors: &[&Listed]) -> Vec<u8> {
    fn gstr(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    fn scalar(out: &mut Vec<u8>, v: &GgufValue) {
        match v {
            GgufValue::U32(x) => out.extend(x.to_le_bytes()),
            GgufValue::U64(x) => out.extend(x.to_le_bytes()),
            GgufValue::F32(x) => out.extend(x.to_le_bytes()),
            GgufValue::Bool(x) => out.push(u8::from(*x)),
            GgufValue::Str(s) => gstr(out, s),
            other => panic!("{other:?}"),
        }
    }
    let tag = |v: &GgufValue| -> u32 {
        match v {
            GgufValue::U32(_) => 4,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::Str(_) => 8,
            GgufValue::U64(_) => 10,
            other => panic!("{other:?}"),
        }
    };
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for (key, value) in kvs {
        gstr(&mut out, key);
        match value {
            GgufValue::Array(items) => {
                out.extend(9u32.to_le_bytes());
                out.extend(tag(&items[0]).to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                items.iter().for_each(|i| scalar(&mut out, i));
            }
            other => {
                out.extend(tag(other).to_le_bytes());
                scalar(&mut out, other);
            }
        }
    }
    for t in tensors {
        gstr(&mut out, &t.name);
        out.extend((t.ne.len() as u32).to_le_bytes());
        t.ne.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.ggml_type.to_le_bytes());
        out.extend(t.offset.to_le_bytes());
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    out
}

/// The two shards of `Qwen4-35B-A3B-UD-Q6_K_XL` as sparse files: the real 912-tensor directory,
/// every tensor's range inside a file of the shard's real data size, and zero tensor bytes written.
pub struct SparseSet {
    /// The two shard files, in set order.
    pub paths: Vec<std::path::PathBuf>,
    /// Where each shard's data section starts.
    pub data_start: Vec<u64>,
    _dir: poot_test_util::UniqueTempPath,
}

impl SparseSet {
    /// Write the two sparse shards.
    pub fn create() -> Self {
        use std::os::unix::fs::FileExt;
        let dir = poot_test_util::unique_temp_path("qwen4-35b-a3b-shards");
        std::fs::create_dir_all(std::path::Path::new(&*dir).parent().unwrap()).unwrap();
        let root = std::path::Path::new(&*dir).parent().unwrap().to_path_buf();
        let real = listed();
        let split = |no: u32| {
            [
                ("split.no", GgufValue::U32(no)),
                ("split.count", GgufValue::U32(2)),
                ("split.tensors.count", GgufValue::U32(912)),
            ]
        };
        let (mut paths, mut data_start) = (Vec::new(), Vec::new());
        for shard in 0..2 {
            let mut kvs: Kvs = if shard == 0 { real_kvs() } else { Vec::new() };
            kvs.extend(split(shard as u32));
            let mine: Vec<&Listed> = real.iter().filter(|t| t.shard == shard).collect();
            let head = header(&kvs, &mine);
            let path = root.join(format!(
                "Qwen4-35B-A3B-UD-Q6_K_XL-0000{}-of-00002.gguf",
                shard + 1
            ));
            let file = std::fs::File::create(&path).unwrap();
            file.write_all_at(&head, 0).unwrap();
            let data = shard_data_bytes(shard);
            file.set_len(head.len() as u64 + data).unwrap();
            data_start.push(head.len() as u64);
            paths.push(path);
        }
        Self {
            paths,
            data_start,
            _dir: dir,
        }
    }

    /// The shard set parsed as one index.
    pub fn index(&self) -> GgufIndex {
        let files: Vec<StoredBytes> = self
            .paths
            .iter()
            .map(|p| StoredBytes::map(std::fs::File::open(p).unwrap()).unwrap())
            .collect();
        GgufIndex::parse_shards(&files).unwrap()
    }
}
