//! GGUF sidecar multimodal projector (`mmproj`) attachment: validates a GGUF `clip` projector
//! against the served text model's [`ModelSchema`] (never by family name) and attaches its vision
//! tower and front end to [`ModelParts`].

use poot_load::gguf::{GgufIndex, GgufValue};
use poot_quant::weights::WeightStore;

use self::front::ClipQwen3VlFrontEnd;
use self::tower::FAMILY;
use crate::components::embed::EMBEDS;
use crate::components::rope::MROPE;
use crate::io::Per;
use crate::model::{ConfigReason, ModelError};
use crate::multimodal::front_end::TowerId;
use crate::multimodal::mrope::MropeSpecialTokenIds;
use crate::registry::ModelParts;

pub(crate) mod front;
pub(crate) mod tower;

/// The vision tower's name in the model container.
pub(crate) const VISION: TowerId = TowerId::new("vision");

fn cfg_err(field: &'static str, reason: ConfigReason) -> ModelError {
    ModelError::Config {
        family: FAMILY,
        field,
        reason,
    }
}

/// Find the token id for `piece` in `tokenizer.ggml.tokens`.
fn find_gguf_token(index: &GgufIndex, piece: &str) -> Option<u32> {
    let GgufValue::Array(tokens) = index.get("tokenizer.ggml.tokens")? else {
        return None;
    };
    tokens.iter().enumerate().find_map(|(id, val)| {
        (val.as_str() == Some(piece))
            .then(|| u32::try_from(id).ok())
            .flatten()
    })
}

/// Attach a GGUF `mmproj` vision projector (`general.architecture = "clip"`,
/// `clip.projector_type = "qwen3vl_merger"`) to a text decoder's [`ModelParts`].
///
/// Compatibility is verified solely from the text model's [`ModelSchema`] (`EMBEDS` width must
/// match `clip.vision.projection_dim`, and `MROPE` presence controls sectioned position assembly)
/// and the text GGUF's vocabulary tokens — no text-model family is named here.
pub fn attach_gguf_mmproj(
    parts: ModelParts,
    text_index: &GgufIndex,
    mmproj_index: &GgufIndex,
    mmproj_store: WeightStore,
) -> Result<ModelParts, ModelError> {
    if parts.front_end.is_some() {
        return Err(cfg_err("mmproj", ConfigReason::Unsupported));
    }
    let arch = mmproj_index
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| cfg_err("general.architecture", ConfigReason::Missing))?;
    if arch != "clip" {
        return Err(cfg_err("general.architecture", ConfigReason::Unsupported));
    }
    if let Some(kind) = mmproj_index.get("general.type").and_then(GgufValue::as_str)
        && kind != "mmproj"
    {
        return Err(cfg_err("general.type", ConfigReason::Unsupported));
    }
    if mmproj_index
        .get("clip.has_vision_encoder")
        .and_then(GgufValue::as_bool)
        != Some(true)
    {
        return Err(cfg_err(
            "clip.has_vision_encoder",
            ConfigReason::Unsupported,
        ));
    }
    let projector = mmproj_index
        .get("clip.projector_type")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| cfg_err("clip.projector_type", ConfigReason::Missing))?;
    if projector != "qwen3vl_merger" {
        return Err(cfg_err("clip.projector_type", ConfigReason::Unsupported));
    }

    let (params, tower) = tower::build(mmproj_index, &mmproj_store)?;

    // Verify the served text model accepts `EMBEDS` of `params.out_width()`.
    let schema = parts.model.schema();
    let step = schema
        .step()
        .ok_or_else(|| cfg_err("clip.vision.projection_dim", ConfigReason::Unsupported))?;
    if !step.reads().iter().any(|(id, _)| *id == EMBEDS) {
        return Err(cfg_err(
            "clip.vision.projection_dim",
            ConfigReason::Unsupported,
        ));
    }
    let embeds_width = schema
        .input(EMBEDS)
        .and_then(|input| match input.form().per() {
            Per::Token { width, .. } => Some(*width),
            Per::Row { .. } => None,
        })
        .ok_or_else(|| cfg_err("clip.vision.projection_dim", ConfigReason::Unsupported))?;
    if embeds_width != params.out_width() {
        return Err(cfg_err(
            "clip.vision.projection_dim",
            ConfigReason::Length {
                expected: embeds_width,
            },
        ));
    }
    let uses_mrope = step.reads().iter().any(|(id, _)| *id == MROPE);

    // Resolve the visual marker token ids from the text checkpoint's vocabulary.
    let image = find_gguf_token(text_index, "<|image_pad|>")
        .ok_or_else(|| cfg_err("tokenizer.ggml.tokens.<|image_pad|>", ConfigReason::Missing))?;
    let vision_start = find_gguf_token(text_index, "<|vision_start|>").ok_or_else(|| {
        cfg_err(
            "tokenizer.ggml.tokens.<|vision_start|>",
            ConfigReason::Missing,
        )
    })?;
    let video = find_gguf_token(text_index, "<|video_pad|>").unwrap_or_else(|| {
        // Still-image-only front end: pick a sentinel id distinct from `vision_start` and `image`
        // when the text vocabulary omits `<|video_pad|>`.
        (0..=u32::MAX)
            .rev()
            .find(|&id| id != vision_start && id != image)
            .expect("distinct sentinel token id")
    });
    let special_tokens =
        MropeSpecialTokenIds::try_new(vision_start, image, video).map_err(|source| {
            ModelError::FrontEnd {
                family: FAMILY,
                source: Box::new(source),
            }
        })?;

    Ok(parts
        .with_tower_store(VISION, tower, mmproj_store)
        .with_front_end(Box::new(ClipQwen3VlFrontEnd::new(
            params,
            special_tokens,
            uses_mrope,
        ))))
}
