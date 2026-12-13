//! Resolving a checkpoint's `quantization_config` into a supported [`QuantScheme`], or a typed refusal.
//!
//! The serde shape of the block lives in [`quant`]; model hyperparameters are not read here.

use super::CheckpointLoadError;
use crate::error::QuantConfigFault;
mod quant;
pub(crate) use quant::{QuantConfig, QuantKind, QuantScheme};

impl QuantConfig {
    /// The quantization scheme this block names: GPTQ 4-bit sym/no act-order, AWQ 4-bit GEMM (specs
    /// 019-020) or compressed-tensors float-quantized FP8. Errors on unsupported variants.
    pub(crate) fn scheme(&self) -> Result<QuantScheme, CheckpointLoadError> {
        let group_size = self.group_size.unwrap_or(128);
        match self.quant_method.as_str() {
            "gptq" => {
                if self.bits != Some(4) || self.desc_act == Some(true) || self.sym == Some(false) {
                    return Err(QuantConfigFault::Gptq {
                        bits: self.bits,
                        desc_act: self.desc_act,
                        sym: self.sym,
                    }
                    .into());
                }
                if let Some(format) = self.checkpoint_format.as_deref().filter(|f| *f != "gptq") {
                    return Err(CheckpointLoadError::UnsupportedQuantConfig {
                        field: "checkpoint_format",
                        value: format.to_string(),
                    });
                }
                Ok(QuantScheme {
                    kind: QuantKind::Gptq,
                    group_size,
                })
            }
            "awq" => {
                if self.bits != Some(4) || self.version.as_deref() != Some("gemm") {
                    return Err(QuantConfigFault::Awq {
                        bits: self.bits,
                        version: self.version.clone(),
                    }
                    .into());
                }
                if self.zero_point == Some(false) {
                    return Err(CheckpointLoadError::UnsupportedQuantConfig {
                        field: "zero_point",
                        value: "false".to_string(),
                    });
                }
                Ok(QuantScheme {
                    kind: QuantKind::Awq,
                    group_size,
                })
            }
            "compressed-tensors" => {
                if self.format.as_deref() != Some("float-quantized") {
                    return Err(QuantConfigFault::CompressedTensorsFormat {
                        format: self.format.clone(),
                    }
                    .into());
                }
                Ok(QuantScheme {
                    kind: QuantKind::Fp8,
                    group_size,
                })
            }
            // HF `quant_method: "fp8"` (Qwen3.5-FP8, DeepSeek-V3): E4M3 weights with one `weight_scale_inv`
            // per 128x128 block, the one block `poot_quant`'s `E4m3Block128` describes.
            "fp8" => {
                if self.weight_block_size != Some([128, 128]) {
                    return Err(QuantConfigFault::Fp8BlockSize(self.weight_block_size).into());
                }
                Ok(QuantScheme {
                    kind: QuantKind::Fp8,
                    group_size,
                })
            }
            // HF `quant_method: "mxfp4"` (openai/gpt-oss-20b): `_blocks` and `_scales` tensors; the block of
            // 32 is the format descriptor's, so the config carries nothing else to validate.
            "mxfp4" => Ok(QuantScheme {
                kind: QuantKind::Mxfp4,
                group_size,
            }),
            other => Err(QuantConfigFault::Method {
                method: other.to_string(),
            }
            .into()),
        }
    }
}

/// The quantization scheme of an HF checkpoint whose raw `config.json` is `config`, `None` when it has
/// no `quantization_config`: read without parsing a family's config, so any family's loader packs its
/// quantized linears the same way.
pub fn quant_scheme(
    config: &serde_json::Value,
) -> Result<Option<QuantScheme>, CheckpointLoadError> {
    config
        .get("quantization_config")
        .map(|block| {
            serde_json::from_value::<QuantConfig>(block.clone())
                .map_err(QuantConfigFault::Parse)?
                .scheme()
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scheme_of(block: serde_json::Value) -> Result<QuantScheme, CheckpointLoadError> {
        // Through the production entry: a whole `config.json` with a `quantization_config` block.
        quant_scheme(&serde_json::json!({"quantization_config": block}))
            .map(|scheme| scheme.expect("the block names a scheme"))
    }

    fn refused(result: Result<QuantScheme, CheckpointLoadError>, field: &str, value: &str) {
        match result {
            Err(CheckpointLoadError::UnsupportedQuantConfig { field: f, value: v }) => {
                assert_eq!((f, v.as_str()), (field, value));
            }
            other => panic!("expected a refusal naming {field} = {value}, got {other:?}"),
        }
    }

    /// POOT-1196 SC-001: a GPTQModel `gptq_v2` checkpoint is refused by field and value; v1 (named or
    /// absent) loads.
    #[test]
    fn gptq_v2_is_refused_by_checkpoint_format() {
        let block = |extra: serde_json::Value| {
            let mut block = serde_json::json!({"quant_method": "gptq", "bits": 4, "sym": true});
            block
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            block
        };
        refused(
            scheme_of(block(serde_json::json!({"checkpoint_format": "gptq_v2"}))),
            "checkpoint_format",
            "gptq_v2",
        );
        scheme_of(block(serde_json::json!({"checkpoint_format": "gptq"}))).expect("v1 named");
        scheme_of(block(serde_json::json!({}))).expect("v1 by absence");
    }

    /// POOT-1196 SC-002: AWQ without zero points is refused by name; with them (or by default) it loads.
    #[test]
    fn awq_without_zero_points_is_refused() {
        let block = |zero_point: serde_json::Value| serde_json::json!({"quant_method": "awq", "bits": 4, "version": "gemm", "zero_point": zero_point});
        refused(scheme_of(block(false.into())), "zero_point", "false");
        scheme_of(block(true.into())).expect("zero_point true");
        scheme_of(serde_json::json!({"quant_method": "awq", "bits": 4, "version": "gemm"}))
            .expect("zero_point absent");
    }
}
