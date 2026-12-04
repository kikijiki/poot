//! Dependency-light loading of safetensors and GGUF weights into a `WeightStore` (every tensor's bytes as
//! stored, quantized tensors packed) and of an HF `config.json`. A dense entry widens to f32 through
//! `poot_quant::weights::DenseWeight::decode_f32`.

pub mod gguf;
pub mod lora;
pub mod packed_safetensors;

// New split modules
pub mod config;
pub mod dtype;
pub mod error;
pub mod plan;
pub mod safetensors;
#[cfg(feature = "test-support")]
pub mod test_support;

// Re-export main types from each module for convenience
pub use config::{QuantConfig, QuantKind, QuantScheme};
pub use error::{CheckpointLoadError, GgufSplitError};

// Re-export helper functions from dtype for internal use
pub(crate) use dtype::{checked_header_end, parse_dtype, tensor_fault};

#[cfg(test)]
mod tests;
