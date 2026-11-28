//! DeepSeek-V4 behind [`Model`] (arXiv 2606.19348): a decoder whose residual stream is `hc_mult`
//! parallel streams per token, mixed around every block by manifold-constrained hyper-connections
//! ([`crate::components::mhc`]), with three kinds of attention layer chosen by the checkpoint's
//! `compress_ratios` schedule:
//!
//! - **sliding**: the local window over a carried cache ([`sliding`]);
//! - **HCA** (heavily compressed attention): the window plus every complete window of a
//!   non-overlapping compression of the layer's keys ([`hca`]);
//! - **CSA** (compressed sparse attention): the window plus the best `index_topk` entries of an
//!   overlapping compression, selected per query token by a lightning indexer ([`csa`]).
//!
//! The attention core is not MLA: a low-rank query, one key-value head read as both key and value,
//! partial interleaved RoPE on the trailing `qk_rope_head_dim` dims of each head (undone on the
//! output), per-head attention sinks and a grouped low-rank output projection. Every layer routes
//! through a mixture of experts with the square-root-softplus score; the first `num_hash_layers`
//! layers take their experts from a token-to-experts table ([`moe`]).
//!
//! One body traces every phase. The window caches and the raw histories the compressors pool carry
//! the position axis like an attention cache, and the compressed entries are recomputed from them,
//! so a prefill chunk continues from the positions already written and one token is a decode step.
//! Every dimension, count and the schedule is the checkpoint's: a fine-tune with fewer layers or
//! experts or other compression rates is the same family, and the checkpoint's packed experts and
//! projections are read as stored.

use poot_graph_ir::{Builder, Graph};
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;
use std::sync::Arc;

use crate::components::standard::{Step, decoder_program};
use crate::io::ModelSchema;
use crate::model::{FamilyKey, Model, ModelConfig, ModelError, ShapeReason, StepSpec, TraceError};
use crate::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};

mod config;
mod csa;
mod hca;
mod moe;
mod names;
mod sliding;
mod stack;

#[cfg(test)]
mod tests;

pub(crate) use config::DeepseekV4Config;

pub(crate) const FAMILY: FamilyKey = FamilyKey::new("deepseek4");

pub(crate) const ENTRY: FamilyEntry = FamilyEntry {
    family: FAMILY,
    keys: &[(ConfigSource::HfModelType, "deepseek_v4")],
    build,
};

#[derive(Debug)]
pub(crate) struct DeepseekV4 {
    params: DeepseekV4Config,
    weights: WeightMap,
    tower: stack::Tower,
    config: ModelConfig,
    schema: ModelSchema,
}

fn build(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    let p = DeepseekV4Config::from_raw(raw)?;
    let weights = names::weights_of(&p, store)?;
    let tower = stack::Tower::new(&weights, &p).map_err(|e| e.for_family(FAMILY))?;
    let schema = ModelSchema::builder()
        .step(decoder_program(p.vocab))
        .build_for(FAMILY)?;
    let config = ModelConfig {
        family: FAMILY,
        vocab: p.vocab,
        max_positions: p.max_positions,
        eos: p.eos.clone(),
        bos: p.bos,
        prompt_bos: None,
        prefill_granule: p.granule,
        kv_dtype: Some(crate::components::attention::CONTRACTION_READ_KV),
        chat: ChatFormat::ChatML,
        tool_codec: Some(Arc::new(HermesToolCodec)),
    };
    Ok(ModelParts::new(Box::new(DeepseekV4 {
        params: p,
        weights,
        tower,
        config,
        schema,
    })))
}

impl Model for DeepseekV4 {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    fn weights(&self) -> &WeightMap {
        &self.weights
    }

    fn trace_into(&self, spec: &StepSpec, b: Builder) -> Result<Graph, TraceError> {
        let p = &self.params;
        let shape = spec.shape;
        let granule = p.granule.get();
        if !shape.is_decode() && !shape.tokens.get().is_multiple_of(granule) {
            return Err(TraceError::ShapeUnsupported {
                family: FAMILY,
                shape,
                reason: ShapeReason::Granule { granule },
            });
        }
        let step = Step::new(&b, shape)?;
        let logits = self.tower.trace(&b, &step, p)?;
        Ok(step.finish(b, logits)?)
    }
}
