//! Fixtures of the loader that tests above this crate read (ADR-0113).

/// `tests/data/flash_next_dequant_samples.tsv`: for one real tensor of each ggml type the Flash-Next checkpoint
/// stores, runs of consecutive blocks cut from the published shards and the values llama.cpp's gguf-py decodes them
/// to. Comment lines apart, the columns are tensor, ggml type id, byte offset, block bytes (hex) and the decoded
/// little-endian f32 values (hex).
pub const FLASH_NEXT_DEQUANT_SAMPLES: &str =
    include_str!("../tests/data/flash_next_dequant_samples.tsv");
