//! Header-only whole-file plans of every Qwen4 GGUF under the models directory.
//!
//! The file set is found by scanning `POOT_MODELS_DIR`: every `.gguf` (a split set once, by its first
//! shard) under a directory whose name contains `qwen4`, models and `mmproj` projectors alike, so a file
//! added to the directory is planned without a test edit. Each file is mapped, its header parsed, and
//! **every** tensor planned through `gguf_plan` (what `poot-llm`'s driver loads a
//! GGUF with). No tensor is decoded and no name map narrows the file, so a ggml type with no
//! `WeightFormat` refuses the plan naming its tensor.
//!
//! Without `POOT_MODELS_DIR` the rows skip with a printed SKIP line, so they hold only where a lane sets
//! `POOT_REQUIRE_MODELS=1`, which turns the skip into a failure (as does a models directory that holds
//! no Qwen4 GGUF). Both rows are in the `checkpoint-large` lane of `scripts/required-checkpoint-cases.txt`
//! (`just test-checkpoint-large`), which sets the variable.

use std::path::{Path, PathBuf};

use poot_load::CheckpointLoadError;
use poot_load::gguf::{GgufIndex, gguf_plan, shard_paths, weight_format_of};
use poot_load::plan::build_store;
use poot_quant::format::WeightFormat;
use poot_quant::weights::WeightEntry;
use poot_quant::{SourceRole, StoredBytes};
use poot_tensor::DType;
use poot_test_util::{MODELS_DIR_VARIABLE, REQUIRE_MODELS_VARIABLE, checkpoint, model_path};

fn collect_ggufs(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_ggufs(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "gguf") {
            // A split set is planned once, from its first shard.
            files.push(shard_paths(&path).swap_remove(0));
        }
    }
}

/// The first shard of every Qwen4 GGUF set under the models directory, or `None` after reporting a
/// skip when the directory is unset.
fn local_qwen4_files() -> Option<Vec<PathBuf>> {
    let required = std::env::var(REQUIRE_MODELS_VARIABLE).as_deref() == Ok("1");
    let Some(models) = std::env::var(MODELS_DIR_VARIABLE)
        .ok()
        .filter(|dir| !dir.is_empty())
    else {
        assert!(
            !required,
            "{MODELS_DIR_VARIABLE} is unset but {REQUIRE_MODELS_VARIABLE}=1"
        );
        eprintln!("POOT-SKIP: the Qwen4 GGUF files need {MODELS_DIR_VARIABLE}, which is unset");
        return None;
    };
    let mut files = Vec::new();
    for directory in std::fs::read_dir(&models).unwrap() {
        let directory = directory.unwrap().path();
        let named = directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.to_lowercase().contains("qwen4"));
        if !named || !directory.is_dir() {
            continue;
        }
        collect_ggufs(&directory, &mut files);
    }
    files.sort();
    files.dedup();
    assert!(
        !(required && files.is_empty()),
        "{REQUIRE_MODELS_VARIABLE}=1 but {models} holds no Qwen4 GGUF"
    );
    if files.is_empty() {
        eprintln!("POOT-SKIP: no Qwen4 GGUF under {models}");
        return None;
    }
    Some(files)
}

/// The header index of the file or split set starting at `first`.
fn open(first: &Path) -> GgufIndex {
    let shards: Vec<StoredBytes> = shard_paths(first)
        .iter()
        .map(|path| StoredBytes::map(std::fs::File::open(path).unwrap()).unwrap())
        .collect();
    GgufIndex::parse_shards(&shards).unwrap()
}

#[test]
fn every_tensor_of_every_local_qwen4_gguf_maps_to_a_format() {
    let Some(files) = local_qwen4_files() else {
        return;
    };
    for file in &files {
        let index = open(file);
        let plan = gguf_plan(&index).unwrap_or_else(|e| match e {
            CheckpointLoadError::UnsupportedGgufType { tensor, ggml_type } => panic!(
                "{}: tensor {tensor} has ggml type {ggml_type}, which has no format",
                file.display()
            ),
            other => panic!("{}: {other}", file.display()),
        });
        // A rank-3 packed MoE tensor (`[K, out, E]`) plans one owner per expert; every other tensor is one owner.
        let expected: usize = index
            .tensors
            .values()
            .map(|t| {
                let format = weight_format_of(t.ggml_type).expect("admitted by gguf_plan");
                if format.descriptor().has_scale() && t.dims.len() == 3 {
                    t.dims[2] as usize
                } else {
                    1
                }
            })
            .sum();
        assert_eq!(plan.len(), expected, "{}", file.display());
    }
}

/// The `Qwen4-35B-A3B-UD-Q6_K_XL` two-shard set's 20.27 GiB `Q8_0` `per_layer_token_embd.weight` in shard 2
/// and its single `F16` `blk.1.ple_conv1d.weight` in shard 1 plan from their mapped shard bytes with no
/// widening to `f32` and zero tensor bytes decoded.
#[test]
fn the_qwen4_35b_a3b_engram_and_f16_ple_conv_plan_from_the_real_shards() {
    let Some(path) = model_path(checkpoint!(
        "Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    )) else {
        return;
    };
    let index = open(&path);
    assert_eq!(index.tensors.len(), 912);
    assert_eq!(index.tensors["per_layer_token_embd.weight"].ggml_type, 8);
    assert_eq!(index.tensors["per_layer_token_embd.weight"].shard, 1);
    assert_eq!(index.tensors["blk.1.ple_conv1d.weight"].ggml_type, 1);
    let mut plan = gguf_plan(&index).unwrap_or_else(|e| panic!("{e}"));
    plan.retain(|key| key == "per_layer_token_embd.weight" || key == "blk.1.ple_conv1d.weight");
    let store = build_store(plan).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(store.len(), 2);
    let WeightEntry::Packed(engram) = store
        .get("per_layer_token_embd.weight")
        .expect("engram owner")
    else {
        panic!("per_layer_token_embd.weight is not a packed owner");
    };
    assert_eq!(engram.weight().format(), WeightFormat::Q8_0);
    assert_eq!(engram.weight().shape(), [160_003_584, 128]);
    assert_eq!(engram.bytes(SourceRole::Blocks).len(), 21_760_487_424);

    let WeightEntry::Dense(conv) = store
        .get("blk.1.ple_conv1d.weight")
        .expect("ple_conv1d owner")
    else {
        panic!("blk.1.ple_conv1d.weight is not a dense owner");
    };
    assert_eq!(conv.dtype(), DType::F16);
    assert_eq!(conv.shape(), [8192, 4]);
    assert_eq!(conv.bytes().len(), 65_536);
}
