//! Qwen3.8-Flash-Next (HF `qwen4_exp`, GGUF `qwen4exp`) behind [`Model`]: a hybrid stack whose mixer is a Gated
//! DeltaNet linear-attention layer ([`gdn`](crate::components::gdn)) on most layers and gated
//! attention narrowed by a block indexer (QSA, [`qsa`]) on the rest, each followed by the routed
//! mixture of experts with a sigmoid-gated shared expert ([`moe`](crate::components::moe)). The
//! residual is `hc_count` parallel streams gated by Hyper-Connections ([`gated_residual`]), and the
//! layers `ple_layer_ids` names start with the per-layer n-gram embedding
//! ([`ple`](crate::components::ple)).
//!
//! The model is its config ([`config`]: typed, checked once, nothing pinned to a shipped checkpoint),
//! its weight-name table per format (also in [`config`]) and one body ([`trace`]). A step carries the QSA layers'
//! KV caches and indexer block keys, each GDN layer's conv window and state matrices, and each PLE layer's
//! n-gram history and conv window, so a prompt prefilled in chunks continues exactly where the
//! previous chunk stopped and one token is a decode step. The cache capacity is a multiple of
//! `indexer_compress_ratio`; the incremental block-key cache (`index_blocks` + `index_tail`) pools any
//! step width at any block residue. When the checkpoint appends a `nextn` MTP block, the `draft`
//! program runs it over the trunk's carried multi-stream residual.
//!
//! Storage stays as stored: the routed experts are dense stacks or packed per-expert weights (E4M3
//! in the official release, K-quant and IQ4 blocks in a GGUF), the BF16 owners are never widened per
//! step.

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::Arc;

use poot_graph_ir::{Builder, Graph, StateRole};
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;

use crate::components::embed::{EMBEDS, embeds_input};
use crate::components::linear::WeightError;
use crate::components::rope::{MROPE, mrope_input};
use crate::components::standard::{Step, decoder_program, draft_program};
use crate::io::{Fill, ModelSchema, Presence, ProgramId, StateSpec};
use crate::model::{
    ConfigReason, FamilyKey, Model, ModelConfig, ModelError, ShapeReason, StepSpec, TraceError,
};
use crate::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig};
use poot_text::{ChatFormat, HermesToolCodec};

mod config;
mod gated_residual;
mod qsa;
mod trace;

pub(crate) use config::Qwen4ExpParams;

#[cfg(test)]
mod tests;

pub(crate) const FAMILY: FamilyKey = FamilyKey::new("qwen4exp");

pub(crate) const ENTRY: FamilyEntry = FamilyEntry {
    family: FAMILY,
    keys: &[
        (ConfigSource::HfModelType, "qwen4_exp"),
        (ConfigSource::GgufArchitecture, "qwen4exp"),
    ],
    build,
};

/// One layer's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerKind {
    /// Gated DeltaNet linear attention.
    LinearAttention,
    /// Gated attention under the QSA block selection.
    FullAttention,
}

#[derive(Debug)]
pub(crate) struct Qwen4Exp {
    params: Qwen4ExpParams,
    weights: WeightMap,
    body: trace::Weights,
    config: ModelConfig,
    schema: ModelSchema,
}

fn build(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    let mut p = Qwen4ExpParams::from_raw(raw)?;
    let (names, gate_up) = config::expert_layout(p.layout, store);
    p.moe = p.moe.with_gate_up(gate_up);
    let weights = config::weights_of(&p, store, names)?;
    let body = trace::Weights::new(&weights, &p).map_err(|e: WeightError| e.for_family(FAMILY))?;
    let ratio = u32::try_from(p.ratio.get())
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or(ModelError::Config {
            family: FAMILY,
            field: "indexer_compress_ratio",
            reason: ConfigReason::Exceeds {
                max: u32::MAX as usize,
            },
        })?;
    let sectioned = p.attention.is_sectioned();
    let mut step = decoder_program(p.vocab).reading(EMBEDS, Presence::Optional);
    if sectioned {
        step = step.reading(MROPE, Presence::Defaulted(Fill::Positions));
    }
    if p.kinds.contains(&LayerKind::LinearAttention) {
        step = step.carrying(StateSpec::recurrent("gdn"));
    }
    if p.kinds.contains(&LayerKind::FullAttention) {
        step = step
            .carrying(StateSpec::recurrent("index_tail"))
            .carrying(StateSpec::new(
                "index_blocks",
                StateRole::Blocked { axis: 2, ratio },
            ));
        if sectioned {
            step = step.carrying(StateSpec::recurrent("index_tail_pos"));
        }
    }
    let mut schema = ModelSchema::builder().input(embeds_input(p.width));
    if sectioned {
        schema = schema.input(mrope_input());
    }
    schema = schema.step(step);
    if body.has_draft() {
        let mut draft = draft_program(p.vocab)
            .carrying(StateSpec::recurrent("index_tail"))
            .carrying(StateSpec::new(
                "index_blocks",
                StateRole::Blocked { axis: 2, ratio },
            ));
        if sectioned {
            draft = draft
                .reading(MROPE, Presence::Defaulted(Fill::Positions))
                .carrying(StateSpec::recurrent("index_tail_pos"));
        }
        schema = schema.draft(draft);
    }
    let schema = schema.build_for(FAMILY)?;
    let config = ModelConfig {
        family: FAMILY,
        vocab: p.vocab,
        max_positions: p.max_positions,
        eos: p.eos.clone(),
        bos: p.bos,
        prompt_bos: None,
        prefill_granule: NonZeroUsize::MIN,
        kv_dtype: None,
        chat: ChatFormat::ChatML,
        tool_codec: Some(Arc::new(HermesToolCodec)),
    };
    Ok(ModelParts::new(Box::new(Qwen4Exp {
        params: p,
        weights,
        body,
        config,
        schema,
    })))
}

impl Model for Qwen4Exp {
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
        if draft && !self.body.has_draft() {
            return Err(TraceError::ProgramUnsupported {
                family: FAMILY,
                program: spec.program,
            });
        }
        // The indexer's block-key cache holds `capacity / ratio` whole blocks.
        let granule = p.ratio.get();
        if !shape.capacity.get().is_multiple_of(granule) {
            return Err(TraceError::ShapeUnsupported {
                family: FAMILY,
                shape,
                reason: ShapeReason::Granule { granule },
            });
        }
        let mut step = Step::new(&b, shape)?;
        if !draft && spec.carried.contains(&EMBEDS) {
            step = step.with_embeds(&b, p.width)?;
        }
        if p.attention.is_sectioned() {
            step = step.with_mrope(&b)?;
        }
        let logits = if draft {
            trace::trace_mtp(&b, &step, &self.body, p)?.ok_or(TraceError::ProgramUnsupported {
                family: FAMILY,
                program: spec.program,
            })?
        } else {
            trace::trace_step(&b, &step, &self.body, p)?
        };
        Ok(step.finish(b, logits)?)
    }
}
