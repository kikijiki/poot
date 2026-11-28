//! GLM-5.3-Flash behind [`Model`]: a decoder whose residual stream is `hc_mult` parallel streams per
//! token, mixed around every block by manifold-constrained hyper-connections
//! ([`crate::components::mhc`]), with two kinds of token mixer chosen per layer by the checkpoint's
//! `layer_types`:
//!
//! - **KDA** (Kimi Delta Attention, `linear_attention`): a gated delta rule over a carried matrix
//!   state with a decay per key channel ([`crate::components::kda`]);
//! - **DSA** (`deepseek_sparse_attention`): latent attention without rotary embedding whose queries
//!   read the positions a pooled indexer keeps ([`crate::components::dsa::pooled_dsa`]).
//!
//! Each layer's feed-forward is a dense gated block or, past the leading dense layers, a shared
//! expert plus routed experts chosen by the sigmoid router with a selection-only bias
//! ([`crate::components::moe`]); both gate with the clamped SwiGLU.
//!
//! One body traces every step shape. The mixers carry their conv windows, matrix states and caches, so a
//! prefill chunk continues from the positions already written and one token is a decode step. Every
//! dimension, count and the schedule is the checkpoint's: a fine-tune with fewer layers or experts
//! is the same family.
//!
//! The checkpoint's multi-token-prediction layer is traced by the `draft` program ([`mtp`]): a DSA block
//! over the hidden-state carry and a host token. A checkpoint that stores no such layer, or more than
//! one (the reference cycles them by draft step, which a step shape does not name), refuses the
//! program typed.

use poot_graph_ir::{Builder, Graph};
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;
use std::sync::Arc;

use crate::components::standard::{Step, decoder_program, draft_program};
use crate::io::{ModelSchema, ProgramId, StateSpec};
use crate::model::{FamilyKey, Model, ModelConfig, ModelError, StepSpec, TraceError};
use crate::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};

mod config;
mod mtp;
mod names;
mod stack;

#[cfg(test)]
mod tests;

pub use config::{Ffn, Glm53Config, LayerKind, Mixer};

/// GLM-5.3-Flash's [`FamilyKey`].
pub const FAMILY: FamilyKey = FamilyKey::new("glm53_flash");

pub(crate) const ENTRY: FamilyEntry = FamilyEntry {
    family: FAMILY,
    keys: &[(ConfigSource::HfModelType, "glm5_next")],
    build,
};

/// The built GLM-5.3-Flash model: config, name-resolved weights, the layer tower and the routed
/// experts. Owns its weights; holds no per-request state.
#[derive(Debug)]
pub struct Glm53Flash {
    params: Glm53Config,
    weights: WeightMap,
    tower: stack::Tower,
    config: ModelConfig,
    schema: ModelSchema,
}

fn build(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    let p = Glm53Config::from_raw(raw)?;
    let weights = names::weights_of(&p, store)?;
    let tower = stack::Tower::new(&weights, &p).map_err(|e| e.for_family(FAMILY))?;
    let mut schema =
        ModelSchema::builder().step(decoder_program(p.vocab).carrying(StateSpec::recurrent("kda")));
    if tower.has_draft(&p) {
        schema = schema.draft(draft_program(p.vocab));
    }
    let schema = schema.build_for(FAMILY)?;
    let config = ModelConfig {
        family: FAMILY,
        vocab: p.vocab,
        max_positions: p.max_positions,
        eos: p.eos.clone(),
        bos: p.bos,
        prompt_bos: None,
        prefill_granule: std::num::NonZeroUsize::MIN,
        kv_dtype: Some(crate::components::attention::CONTRACTION_READ_KV),
        chat: ChatFormat::ChatML,
        tool_codec: Some(Arc::new(HermesToolCodec)),
    };
    Ok(ModelParts::new(Box::new(Glm53Flash {
        params: p,
        weights,
        tower,
        config,
        schema,
    })))
}

impl Model for Glm53Flash {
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
        let draft = spec.program == ProgramId::DRAFT;
        let step = Step::new(&b, shape)?;
        let logits = if draft {
            self.tower
                .trace_mtp(&b, &step, p)?
                .ok_or(TraceError::ProgramUnsupported {
                    family: FAMILY,
                    program: spec.program,
                })?
        } else {
            self.tower.trace(&b, &step, p)?
        };
        Ok(step.finish(b, logits)?)
    }
}
