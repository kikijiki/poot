//! The GGUF `clip` vision tower with the `qwen3vl_merger` projector behind [`Model`]: dual temporal
//! patch embeddings (summed for still images), bilinear `align_corners` interpolated learned
//! position embeddings, full bidirectional LayerNorm transformer blocks with 2-D Vision RoPE and
//! plain GELU MLP, post-LayerNorm, and a `merge x merge` spatial-merge two-layer GELU projector.
//!
//! One step is `rows` images of the same patch count (`patches`, a multiple of `merge^2`); each
//! returns the `patches / merge^2` projected rows the text model splices at its image placeholders
//! (`EMBEDS`). Every 2-D linear projection (`attn_qkv`, `attn_out`, `ffn_up`, `ffn_down`, `mm.0`,
//! `mm.2`) stays in its stored dtype (BF16 in `mmproj-BF16.gguf`) with zero widening.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_graph_ir::{
    Builder, ElementwiseBinOp, ElementwiseUnOp, Graph, RedOp, Slot, SlotKey, TensorType, Traced,
    ops,
};
use poot_load::gguf::{GgufIndex, GgufValue};
use poot_quant::weights::WeightStore;
use poot_tensor::{DType, HostTensor};
use poot_text::{ChatFormat, HermesToolCodec};
use poot_weights::{AttnRole, FfnRole, NormRole, WeightId, WeightMap, WeightRole};

use crate::components::ffn::{Gelu, PlainMlpWeights, plain_mlp};
use crate::components::linear::{Weight, WeightError, linear};
use crate::components::norm::{NormKind, NormParams, NormWeights, norm_with};
use crate::components::rope_table::{RopeFlavor, RopeSpec, RopeTable};
use crate::io::{
    InputId, InputValue, ModelSchema, PadValue, Per, Presence as RequestPresence, ProgramId,
    ProgramSpec, RequestForm, RequestInput, RequestInputs,
};
use crate::model::{
    ConfigReason, FamilyKey, Model, ModelConfig, ModelError, ModelOutput, ShapeReason, StepSpec,
    TraceError,
};
use crate::multimodal::idefics3::tower::{PIXELS, PIXELS_TAG};
use crate::multimodal::qwen_vl::tower::{GridError, MAX_PATCHES, POS_H, POS_W};
use crate::names::{NameRow, Presence, TensorSource, family_weights};

/// The GGUF `clip` `qwen3vl_merger` vision tower's [`FamilyKey`].
pub(super) const FAMILY: FamilyKey = FamilyKey::new("clip_qwen3vl_vision");

/// Bilinear interpolation source indices (`[rows, patches, 4]` I32) into `v.position_embd.weight`.
pub(crate) const POS_IDX: InputId = InputId::new("pos_idx");
/// Bilinear interpolation weights (`[rows, patches, 4]` F32) matching [`POS_IDX`].
pub(crate) const POS_WEIGHT: InputId = InputId::new("pos_weight");

const POS_H_TAG: &str = "pos_h";
const POS_W_TAG: &str = "pos_w";
const POS_IDX_TAG: &str = "pos_idx";
const POS_WEIGHT_TAG: &str = "pos_weight";

/// The base of the vision tower's 2-D rotary frequencies (`GGML_ROPE_TYPE_VISION`, `freq_base = 10000`).
const ROTARY_THETA: f32 = 10_000.0;

fn patch_input(id: InputId, tag: &str, dtype: DType, trailing: Vec<usize>) -> RequestInput {
    let pad = match dtype {
        DType::I32 => PadValue::I32(0),
        _ => PadValue::F32(0.0),
    };
    RequestInput::new(
        id,
        SlotKey::new(Slot::Activation, Some(tag)),
        RequestForm::new(
            dtype,
            Per::Row {
                trailing,
                padded: true,
                valid: None,
            },
            pad,
        ),
    )
}

const fn tensor(role: WeightRole, name: &'static str) -> NameRow {
    NameRow {
        role,
        source: TensorSource::Tensor(name),
        presence: Presence::Required,
    }
}

const fn linear_tensor(role: WeightRole, stem: &'static str) -> NameRow {
    NameRow {
        role,
        source: TensorSource::Linear(stem),
        presence: Presence::Required,
    }
}

const fn layer_linear(role: WeightRole, stem: &'static str) -> NameRow {
    NameRow {
        role,
        source: TensorSource::LayerLinear {
            prefix: "v.blk.",
            stem,
        },
        presence: Presence::Required,
    }
}

const fn layer_tensor(role: WeightRole, suffix: &'static str) -> NameRow {
    NameRow {
        role,
        source: TensorSource::LayerTensor {
            prefix: "v.blk.",
            suffix,
        },
        presence: Presence::Required,
    }
}

const GGUF_ROWS: &[NameRow] = &[
    tensor(WeightRole::Patch, "v.patch_embd.weight"),
    tensor(WeightRole::PatchTemporal, "v.patch_embd.weight.1"),
    tensor(WeightRole::PatchBias, "v.patch_embd.bias"),
    tensor(WeightRole::PosEmbed, "v.position_embd.weight"),
    tensor(WeightRole::FinalNorm, "v.post_ln.weight"),
    tensor(WeightRole::FinalNormBias, "v.post_ln.bias"),
    linear_tensor(WeightRole::Connector, "mm.0"),
    tensor(WeightRole::ConnectorBias, "mm.0.bias"),
    linear_tensor(WeightRole::ConnectorOut, "mm.2"),
    tensor(WeightRole::ConnectorOutBias, "mm.2.bias"),
    layer_tensor(WeightRole::Norm(NormRole::Attn), ".ln1.weight"),
    layer_tensor(WeightRole::Norm(NormRole::AttnBias), ".ln1.bias"),
    layer_tensor(WeightRole::Norm(NormRole::Ffn), ".ln2.weight"),
    layer_tensor(WeightRole::Norm(NormRole::FfnBias), ".ln2.bias"),
    layer_linear(WeightRole::Attn(AttnRole::Qkv), ".attn_qkv"),
    layer_tensor(WeightRole::Attn(AttnRole::QkvBias), ".attn_qkv.bias"),
    layer_linear(WeightRole::Attn(AttnRole::O), ".attn_out"),
    layer_tensor(WeightRole::Attn(AttnRole::OBias), ".attn_out.bias"),
    layer_linear(WeightRole::Ffn(FfnRole::Up), ".ffn_up"),
    layer_tensor(WeightRole::Ffn(FfnRole::UpBias), ".ffn_up.bias"),
    layer_linear(WeightRole::Ffn(FfnRole::Down), ".ffn_down"),
    layer_tensor(WeightRole::Ffn(FfnRole::DownBias), ".ffn_down.bias"),
];

fn cfg_err(field: &'static str, reason: ConfigReason) -> ModelError {
    ModelError::Config {
        family: FAMILY,
        field,
        reason,
    }
}

fn req_usize(gguf: &GgufIndex, key: &'static str) -> Result<usize, ModelError> {
    let raw = gguf
        .get(key)
        .ok_or_else(|| cfg_err(key, ConfigReason::Missing))?;
    let val = raw
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| cfg_err(key, ConfigReason::WrongType))?;
    if val == 0 {
        return Err(cfg_err(key, ConfigReason::Zero));
    }
    Ok(val)
}

fn opt_usize(gguf: &GgufIndex, key: &'static str) -> Result<Option<usize>, ModelError> {
    let Some(raw) = gguf.get(key) else {
        return Ok(None);
    };
    let val = raw
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| cfg_err(key, ConfigReason::WrongType))?;
    if val == 0 {
        return Err(cfg_err(key, ConfigReason::Zero));
    }
    Ok(Some(val))
}

fn req_f32_triple(gguf: &GgufIndex, key: &'static str) -> Result<[f32; 3], ModelError> {
    let raw = gguf
        .get(key)
        .ok_or_else(|| cfg_err(key, ConfigReason::Missing))?;
    let GgufValue::Array(items) = raw else {
        return Err(cfg_err(key, ConfigReason::WrongType));
    };
    if items.len() != 3 {
        return Err(cfg_err(key, ConfigReason::Length { expected: 3 }));
    }
    let mut out = [0.0f32; 3];
    for (dst, item) in out.iter_mut().zip(items) {
        let v = item
            .as_f32()
            .ok_or_else(|| cfg_err(key, ConfigReason::WrongType))?;
        if !v.is_finite() {
            return Err(cfg_err(key, ConfigReason::NotFinitePositive));
        }
        *dst = v;
    }
    Ok(out)
}

/// Validated parameters of a GGUF `clip` `qwen3vl_merger` vision tower.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClipQwen3VlParams {
    pub(crate) width: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) inter: usize,
    pub(crate) layers: usize,
    pub(crate) patch_size: usize,
    pub(crate) image_size: usize,
    pub(crate) pos_grid: usize,
    pub(crate) merge: usize,
    pub(crate) out_width: usize,
    pub(crate) norm: NormParams,
    pub(crate) image_mean: [f32; 3],
    pub(crate) image_std: [f32; 3],
    pub(crate) min_pixels: usize,
    pub(crate) max_pixels: usize,
}

impl ClipQwen3VlParams {
    /// Parse and validate `clip.vision.*` metadata from a GGUF `mmproj` index.
    pub(crate) fn from_gguf(gguf: &GgufIndex) -> Result<Self, ModelError> {
        let width = req_usize(gguf, "clip.vision.embedding_length")?;
        let heads = req_usize(gguf, "clip.vision.attention.head_count")?;
        if !width.is_multiple_of(heads) {
            return Err(cfg_err(
                "clip.vision.attention.head_count",
                ConfigReason::NotDivisible { by: heads },
            ));
        }
        let head_dim = width / heads;
        if !head_dim.is_multiple_of(4) {
            return Err(cfg_err(
                "clip.vision.attention.head_count",
                ConfigReason::NotDivisible { by: 4 * heads },
            ));
        }
        let inter = req_usize(gguf, "clip.vision.feed_forward_length")?;
        let layers = req_usize(gguf, "clip.vision.block_count")?;
        let patch_size = req_usize(gguf, "clip.vision.patch_size")?;
        let image_size = req_usize(gguf, "clip.vision.image_size")?;
        if !image_size.is_multiple_of(patch_size) {
            return Err(cfg_err(
                "clip.vision.image_size",
                ConfigReason::NotDivisible { by: patch_size },
            ));
        }
        let pos_grid = image_size / patch_size;
        let merge = opt_usize(gguf, "clip.vision.spatial_merge_size")?.unwrap_or(2);
        let out_width = req_usize(gguf, "clip.vision.projection_dim")?;

        let eps = gguf
            .get("clip.vision.attention.layer_norm_epsilon")
            .map(|v| {
                v.as_f32().ok_or_else(|| {
                    cfg_err(
                        "clip.vision.attention.layer_norm_epsilon",
                        ConfigReason::WrongType,
                    )
                })
            })
            .transpose()?
            .unwrap_or(1e-6);
        let norm = NormParams::of(NormKind::Layer, eps).map_err(|e| e.for_family(FAMILY))?;

        // Refuse unsupported activation or deepstack configurations loudly rather than silently mis-computing.
        if gguf.get("clip.use_silu").and_then(GgufValue::as_bool) == Some(true) {
            return Err(cfg_err("clip.use_silu", ConfigReason::Unsupported));
        }
        if gguf.get("clip.use_gelu").and_then(GgufValue::as_bool) == Some(false) {
            return Err(cfg_err("clip.use_gelu", ConfigReason::Unsupported));
        }
        if let Some(deepstack) = gguf.get("clip.vision.is_deepstack_layers") {
            let GgufValue::Array(flags) = deepstack else {
                return Err(cfg_err(
                    "clip.vision.is_deepstack_layers",
                    ConfigReason::WrongType,
                ));
            };
            for flag in flags {
                match flag.as_bool() {
                    Some(false) => {}
                    Some(true) => {
                        return Err(cfg_err(
                            "clip.vision.is_deepstack_layers",
                            ConfigReason::Unsupported,
                        ));
                    }
                    None => {
                        return Err(cfg_err(
                            "clip.vision.is_deepstack_layers",
                            ConfigReason::WrongType,
                        ));
                    }
                }
            }
        }

        let image_mean = req_f32_triple(gguf, "clip.vision.image_mean")?;
        let image_std = req_f32_triple(gguf, "clip.vision.image_std")?;
        if image_std.iter().any(|&s| !(s.is_finite() && s > 0.0)) {
            return Err(cfg_err(
                "clip.vision.image_std",
                ConfigReason::NotFinitePositive,
            ));
        }

        // Defaults match llama.cpp `mtmd_model.cpp` for `PROJECTOR_TYPE_QWEN3VL`:
        // min = 8 merged cells, max capped at `MAX_PATCHES * patch_size^2` (one tower step).
        let cell_pixels = (patch_size * merge)
            .checked_mul(patch_size * merge)
            .ok_or_else(|| cfg_err("clip.vision.patch_size", ConfigReason::Unsupported))?;
        let tower_cap_pixels = MAX_PATCHES
            .checked_mul(patch_size * patch_size)
            .ok_or_else(|| cfg_err("clip.vision.patch_size", ConfigReason::Unsupported))?;
        let min_pixels = opt_usize(gguf, "clip.vision.image_min_pixels")?
            .unwrap_or(8 * cell_pixels)
            .min(tower_cap_pixels);
        let max_pixels = opt_usize(gguf, "clip.vision.image_max_pixels")?
            .unwrap_or(tower_cap_pixels)
            .min(tower_cap_pixels);
        if min_pixels > max_pixels {
            return Err(cfg_err(
                "clip.vision.image_min_pixels",
                ConfigReason::Exceeds { max: max_pixels },
            ));
        }

        Ok(Self {
            width,
            heads,
            head_dim,
            inter,
            layers,
            patch_size,
            image_size,
            pos_grid,
            merge,
            out_width,
            norm,
            image_mean,
            image_std,
            min_pixels,
            max_pixels,
        })
    }

    /// Values per flattened RGB patch: `3 * patch_size^2`.
    pub(crate) fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Patches merged into one projected output token: `merge^2`.
    pub(crate) fn merge_unit(&self) -> usize {
        self.merge * self.merge
    }

    /// Projected output width (must match the text decoder's `EMBEDS` width).
    pub(crate) fn out_width(&self) -> usize {
        self.out_width
    }

    /// Grid geometry and bilinear position-embedding lookup tables for a `[1, h, w]` patch grid.
    pub(crate) fn geometry(
        &self,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<PatchGeometry, GridError> {
        PatchGeometry::new(grid_h, grid_w, self.merge, self.pos_grid)
    }
}

/// Per-image grid metadata in merge-cell-major order `(ty, tx, dy, dx)`:
/// 2-D rotary coordinates `(pos_h, pos_w)` and 4-corner `align_corners=true` bilinear
/// interpolation indices and weights into the `[pos_grid * pos_grid, width]` learned position
/// embedding table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PatchGeometry {
    pos_h: Vec<i32>,
    pos_w: Vec<i32>,
    pos_idx: Vec<i32>,
    pos_weight: Vec<f32>,
}

impl PatchGeometry {
    pub(crate) fn new(
        grid_h: usize,
        grid_w: usize,
        merge: usize,
        pos_grid: usize,
    ) -> Result<Self, GridError> {
        if grid_h == 0 || grid_w == 0 {
            return Err(GridError::Zero([1, grid_h, grid_w]));
        }
        if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
            return Err(GridError::NotMergeable {
                grid: [1, grid_h, grid_w],
                merge,
            });
        }
        let patches = grid_h * grid_w;
        let mut pos_h = Vec::with_capacity(patches);
        let mut pos_w = Vec::with_capacity(patches);
        let mut pos_idx = Vec::with_capacity(patches * 4);
        let mut pos_weight = Vec::with_capacity(patches * 4);

        let cells_h = grid_h / merge;
        let cells_w = grid_w / merge;
        let s = pos_grid;
        let s_max = (s - 1) as f64;
        let denom_h = (grid_h - 1) as f64;
        let denom_w = (grid_w - 1) as f64;

        for ty in 0..cells_h {
            for tx in 0..cells_w {
                for dy in 0..merge {
                    for dx in 0..merge {
                        let y = ty * merge + dy;
                        let x = tx * merge + dx;
                        pos_h.push(y as i32);
                        pos_w.push(x as i32);

                        // Exact `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS`:
                        let fy = if grid_h > 1 {
                            (y as f64) * s_max / denom_h
                        } else {
                            0.0
                        };
                        let fx = if grid_w > 1 {
                            (x as f64) * s_max / denom_w
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(s - 1);
                        let y1 = (y0 + 1).min(s - 1);
                        let wy = fy - (y0 as f64);
                        let x0 = (fx.floor() as usize).min(s - 1);
                        let x1 = (x0 + 1).min(s - 1);
                        let wx = fx - (x0 as f64);

                        pos_idx.push((y0 * s + x0) as i32);
                        pos_idx.push((y0 * s + x1) as i32);
                        pos_idx.push((y1 * s + x0) as i32);
                        pos_idx.push((y1 * s + x1) as i32);

                        pos_weight.push(((1.0 - wy) * (1.0 - wx)) as f32);
                        pos_weight.push(((1.0 - wy) * wx) as f32);
                        pos_weight.push((wy * (1.0 - wx)) as f32);
                        pos_weight.push((wy * wx) as f32);
                    }
                }
            }
        }
        Ok(Self {
            pos_h,
            pos_w,
            pos_idx,
            pos_weight,
        })
    }

    pub(crate) fn patches(&self) -> usize {
        self.pos_h.len()
    }

    /// Assemble the five request inputs for one image encode row.
    pub(crate) fn inputs(&self, pixels: HostTensor) -> RequestInputs {
        let patches = self.patches();
        RequestInputs::none()
            .with(PIXELS, InputValue::Row(pixels))
            .with(
                POS_H,
                InputValue::Row(HostTensor::i32(vec![patches], self.pos_h.clone())),
            )
            .with(
                POS_W,
                InputValue::Row(HostTensor::i32(vec![patches], self.pos_w.clone())),
            )
            .with(
                POS_IDX,
                InputValue::Row(HostTensor::i32(vec![patches, 4], self.pos_idx.clone())),
            )
            .with(
                POS_WEIGHT,
                InputValue::Row(HostTensor::f32(vec![patches, 4], self.pos_weight.clone())),
            )
    }
}

#[derive(Debug)]
struct Block {
    norm_attn: NormWeights,
    norm_ffn: NormWeights,
    qkv: Weight,
    qkv_bias: Weight,
    proj: Weight,
    proj_bias: Weight,
    mlp: PlainMlpWeights,
}

/// Built GGUF `clip` `qwen3vl_merger` vision tower.
#[derive(Debug)]
pub(crate) struct ClipQwen3VlVision {
    params: ClipQwen3VlParams,
    weights: WeightMap,
    patch0: Weight,
    patch1: Weight,
    patch_bias: Weight,
    pos_embed: Weight,
    post_ln: NormWeights,
    merger_up: Weight,
    merger_up_bias: Weight,
    merger_out: Weight,
    merger_out_bias: Weight,
    blocks: Vec<Block>,
    config: ModelConfig,
    schema: ModelSchema,
}

/// Build the `clip` `qwen3vl_merger` vision tower over its `mmproj` store.
pub(crate) fn build(
    mmproj_index: &GgufIndex,
    store: &WeightStore,
) -> Result<(ClipQwen3VlParams, Box<dyn Model>), ModelError> {
    let p = ClipQwen3VlParams::from_gguf(mmproj_index)?;
    if store.contains("v.pre_ln.weight") {
        return Err(cfg_err("v.pre_ln.weight", ConfigReason::Unsupported));
    }
    if store.contains("v.class_embd") {
        return Err(cfg_err("v.class_embd", ConfigReason::Unsupported));
    }
    let weights = family_weights(FAMILY, store, &[GGUF_ROWS], p.layers, false)?;
    let weight_error = |e: WeightError| e.for_family(FAMILY);
    let (w, inter) = (p.width, p.inter);
    let merged = w * p.merge_unit();
    let model_weight = |role, shape: &[usize]| Weight::new(&weights, WeightId::model(role), shape);
    let blocks = (0..p.layers)
        .map(|l| {
            let layer =
                |role, shape: &[usize]| Weight::new(&weights, WeightId::layer(l, role), shape);
            Ok(Block {
                norm_attn: NormWeights {
                    scale: layer(WeightRole::Norm(NormRole::Attn), &[w])?,
                    bias: Some(layer(WeightRole::Norm(NormRole::AttnBias), &[w])?),
                },
                norm_ffn: NormWeights {
                    scale: layer(WeightRole::Norm(NormRole::Ffn), &[w])?,
                    bias: Some(layer(WeightRole::Norm(NormRole::FfnBias), &[w])?),
                },
                qkv: layer(WeightRole::Attn(AttnRole::Qkv), &[3 * w, w])?,
                qkv_bias: layer(WeightRole::Attn(AttnRole::QkvBias), &[3 * w])?,
                proj: layer(WeightRole::Attn(AttnRole::O), &[w, w])?,
                proj_bias: layer(WeightRole::Attn(AttnRole::OBias), &[w])?,
                mlp: PlainMlpWeights::new(&weights, l, w, inter, true)?,
            })
        })
        .collect::<Result<Vec<_>, WeightError>>()
        .map_err(weight_error)?;
    let pos_count = p.pos_grid * p.pos_grid;
    let rest = || -> Result<_, WeightError> {
        Ok((
            model_weight(WeightRole::Patch, &[w, 3, p.patch_size, p.patch_size])?,
            model_weight(
                WeightRole::PatchTemporal,
                &[w, 3, p.patch_size, p.patch_size],
            )?,
            model_weight(WeightRole::PatchBias, &[w])?,
            Weight::lookup_table(
                &weights,
                WeightId::model(WeightRole::PosEmbed),
                &[pos_count, w],
            )?,
            NormWeights {
                scale: model_weight(WeightRole::FinalNorm, &[w])?,
                bias: Some(model_weight(WeightRole::FinalNormBias, &[w])?),
            },
            model_weight(WeightRole::Connector, &[merged, merged])?,
            model_weight(WeightRole::ConnectorBias, &[merged])?,
            model_weight(WeightRole::ConnectorOut, &[p.out_width, merged])?,
            model_weight(WeightRole::ConnectorOutBias, &[p.out_width])?,
        ))
    };
    let (
        patch0,
        patch1,
        patch_bias,
        pos_embed,
        post_ln,
        merger_up,
        merger_up_bias,
        merger_out,
        merger_out_bias,
    ) = rest().map_err(weight_error)?;

    let schema = ModelSchema::builder()
        .input(patch_input(
            PIXELS,
            PIXELS_TAG,
            DType::F32,
            vec![p.patch_dim()],
        ))
        .input(patch_input(POS_H, POS_H_TAG, DType::I32, vec![]))
        .input(patch_input(POS_W, POS_W_TAG, DType::I32, vec![]))
        .input(patch_input(POS_IDX, POS_IDX_TAG, DType::I32, vec![4]))
        .input(patch_input(POS_WEIGHT, POS_WEIGHT_TAG, DType::F32, vec![4]))
        .encode(
            [PIXELS, POS_H, POS_W, POS_IDX, POS_WEIGHT]
                .into_iter()
                .fold(
                    ProgramSpec::new(
                        ProgramId::ENCODE,
                        ModelOutput::Hidden { width: p.out_width },
                    ),
                    |program, input| program.reading(input, RequestPresence::Required),
                ),
        )
        .build_for(FAMILY)?;
    let config = ModelConfig {
        family: FAMILY,
        vocab: 0,
        max_positions: MAX_PATCHES,
        eos: BTreeSet::new(),
        bos: None,
        prompt_bos: None,
        prefill_granule: NonZeroUsize::MIN,
        kv_dtype: None,
        chat: ChatFormat::ChatML,
        tool_codec: Some(Arc::new(HermesToolCodec)),
    };
    let params = p.clone();
    Ok((
        params,
        Box::new(ClipQwen3VlVision {
            params: p,
            weights,
            patch0,
            patch1,
            patch_bias,
            pos_embed,
            post_ln,
            merger_up,
            merger_up_bias,
            merger_out,
            merger_out_bias,
            blocks,
            config,
            schema,
        }),
    ))
}

fn rank_error(operation: &'static str, expected: usize, found: Vec<usize>) -> TraceError {
    poot_graph_ir::BuilderError::Requirement {
        operation,
        requirement: poot_graph_ir::Requirement::Rank { expected, found },
    }
    .into()
}

/// Half-split 2-D rotary application (`GGML_ROPE_TYPE_VISION` / `rotate_half`).
fn rotate(b: &Builder, x: Traced, cos: Traced, sin: Traced) -> Result<Traced, TraceError> {
    let d = b.aval(x)?.shape[3];
    let half = d / 2;
    let (x1, x2) = (b.slice(x, 3, 0, half)?, b.slice(x, 3, half, d)?);
    let rotated = b.concat(3, &[b.unary(ElementwiseUnOp::Neg, x2)?, x1])?;
    Ok(b.binary(
        ElementwiseBinOp::Add,
        b.binary(ElementwiseBinOp::Mul, x, cos)?,
        b.binary(ElementwiseBinOp::Mul, rotated, sin)?,
    )?)
}

impl ClipQwen3VlVision {
    /// Cos/sin tables `[rows, 1, patches, head_dim]` matching `GGML_ROPE_TYPE_VISION` with
    /// `mrope_sections = [d_head/4, d_head/4, d_head/4, d_head/4]` and `freq_base = 10000`.
    fn rotary(
        &self,
        b: &Builder,
        pos_h: Traced,
        pos_w: Traced,
    ) -> Result<(Traced, Traced), TraceError> {
        let p = &self.params;
        let pos_shape = b.aval(pos_h)?.shape;
        let [rows, patches] = pos_shape[..] else {
            return Err(rank_error("rotary", 2, pos_shape));
        };
        let quarter = p.head_dim / 4;
        let spec = RopeSpec::new(p.head_dim / 2, ROTARY_THETA, &RopeFlavor::Plain)?;
        let table = |which| {
            let full = b.computed(spec.computed(which, patches))?;
            let axis =
                |pos| Ok::<_, TraceError>(b.slice(b.gather(full, 0, pos)?, 2, 0, quarter)?);
            let (h, w) = (axis(pos_h)?, axis(pos_w)?);
            Ok::<_, TraceError>(b.reshape(
                b.concat(2, &[h, w, h, w])?,
                vec![rows, 1, patches, p.head_dim],
            )?)
        };
        Ok((table(RopeTable::Cos)?, table(RopeTable::Sin)?))
    }

    fn attention(
        &self,
        b: &Builder,
        block: &Block,
        x: Traced,
        (cos, sin): (Traced, Traced),
    ) -> Result<Traced, TraceError> {
        let p = &self.params;
        let x_shape = b.aval(x)?.shape;
        let [rows, patches, w] = x_shape[..] else {
            return Err(rank_error("attention", 3, x_shape));
        };
        let qkv = linear(b, x, &block.qkv, Some(&block.qkv_bias))?;
        let part = |i: usize| {
            let part = b.slice(qkv, 2, i * w, (i + 1) * w)?;
            let split = b.reshape(part, vec![rows, patches, p.heads, p.head_dim])?;
            Ok::<_, TraceError>(b.transpose(split, vec![0, 2, 1, 3])?)
        };
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let (q, k) = (rotate(b, q, cos, sin)?, rotate(b, k, cos, sin)?);
        let scale = 1.0 / (p.head_dim as f32).sqrt();
        let out = ops::attention(b, q, k, v, 1, scale)?;
        let merged = b.reshape(b.transpose(out, vec![0, 2, 1, 3])?, vec![rows, patches, w])?;
        linear(b, merged, &block.proj, Some(&block.proj_bias))
    }
}

impl Model for ClipQwen3VlVision {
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
        let refuse = |reason| {
            Err(TraceError::ShapeUnsupported {
                family: FAMILY,
                shape,
                reason,
            })
        };
        let patches = shape.tokens.get();
        if patches > MAX_PATCHES {
            return refuse(ShapeReason::CapacityAboveMax { max: MAX_PATCHES });
        }
        if !patches.is_multiple_of(p.merge_unit()) {
            return refuse(ShapeReason::Granule {
                granule: p.merge_unit(),
            });
        }
        let rows = shape.rows.get();
        let w = p.width;
        let slot =
            |tag, ty: TensorType| Ok::<_, TraceError>(b.slot_named(Slot::Activation, tag, ty)?);
        let pixels = slot(
            PIXELS_TAG,
            TensorType::f32(vec![rows, patches, p.patch_dim()]),
        )?;
        let pos_h = slot(POS_H_TAG, TensorType::new(vec![rows, patches], DType::I32))?;
        let pos_w = slot(POS_W_TAG, TensorType::new(vec![rows, patches], DType::I32))?;
        let pos_idx = slot(
            POS_IDX_TAG,
            TensorType::new(vec![rows, patches, 4], DType::I32),
        )?;
        let pos_weight = slot(POS_WEIGHT_TAG, TensorType::f32(vec![rows, patches, 4]))?;
        let rotary = self.rotary(&b, pos_h, pos_w)?;

        // Still-image temporal-merge patch embedding: conv_2d(patch0, img) + conv_2d(patch1, img) + bias.
        // Flattened patch dim matches the [w, 3, patch_size, patch_size] row-major weight layout.
        let k0 = b.reshape(self.patch0.declare_f32(&b)?, vec![w, p.patch_dim()])?;
        let k1 = b.reshape(self.patch1.declare_f32(&b)?, vec![w, p.patch_dim()])?;
        let x0 = b.matmul(pixels, b.transpose(k0, vec![1, 0])?)?;
        let x1 = b.matmul(pixels, b.transpose(k1, vec![1, 0])?)?;
        let mut x = b.binary(ElementwiseBinOp::Add, x0, x1)?;
        let bias = b.broadcast(self.patch_bias.declare_f32(&b)?, vec![rows, patches, w])?;
        x = b.binary(ElementwiseBinOp::Add, x, bias)?;

        // Bilinear align_corners learned position embedding gathered from `v.position_embd.weight`.
        let pos_table = self.pos_embed.declare(&b)?;
        let gathered = b.gather(pos_table, 0, pos_idx)?;
        let gathered = if b.aval(gathered)?.dtype == DType::F32 {
            gathered
        } else {
            b.cast(gathered, DType::F32)?
        };
        let weights = b.broadcast(
            b.reshape(pos_weight, vec![rows, patches, 4, 1])?,
            vec![rows, patches, 4, w],
        )?;
        let pos = b.reduce(
            RedOp::Sum,
            b.binary(ElementwiseBinOp::Mul, gathered, weights)?,
            2,
            false,
        )?;
        x = b.binary(ElementwiseBinOp::Add, x, pos)?;

        for (l, block) in self.blocks.iter().enumerate() {
            let _scope = b.layer_scope(l);
            let attn = self.attention(
                &b,
                block,
                norm_with(&b, x, &block.norm_attn, p.norm)?,
                rotary,
            )?;
            x = b.binary(ElementwiseBinOp::Add, x, attn)?;
            let h = norm_with(&b, x, &block.norm_ffn, p.norm)?;
            let ffn = plain_mlp(&b, h, &block.mlp, Gelu::Tanh)?;
            x = b.binary(ElementwiseBinOp::Add, x, ffn)?;
        }

        // Post-LN + qwen3vl_merger spatial-merge=merge^2 projector:
        // patches are already in merge-cell-major order `(ty, tx, dy, dx)`, so grouping every
        // `merge^2` consecutive patches concatenates each cell's features in row-major `(dy, dx)`.
        let normed = norm_with(&b, x, &self.post_ln, p.norm)?;
        let cells = b.reshape(
            normed,
            vec![rows, patches / p.merge_unit(), w * p.merge_unit()],
        )?;
        let up = linear(&b, cells, &self.merger_up, Some(&self.merger_up_bias))?;
        let out = linear(
            &b,
            ops::gelu(&b, up)?,
            &self.merger_out,
            Some(&self.merger_out_bias),
        )?;
        Ok(b.finish(out)?)
    }
}

#[cfg(test)]
mod tests {
    use poot_graph_ir::{Atom, OpKind, TraceLimits};
    use poot_load::gguf::{GgufIndex, GgufValue, write_gguf};
    use poot_quant::StoredBytes;
    use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
    use poot_tensor::DType;
    use poot_weights::HandleFormat;

    use super::*;
    use crate::components::standard::oracle::{self, assert_matches_f64};
    use crate::components::testing::values;
    use crate::model::{LogitRows, StepShape, StepSpec};

    fn make_f32_weight(shape: Vec<usize>, seed: &mut u32, is_norm: bool) -> WeightEntry {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(4 * n);
        for _ in 0..n {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            let u = (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let v = if is_norm { 1.0 + 0.15 * u } else { 0.4 * u };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        WeightEntry::Dense(DenseWeight::try_new(DType::F32, shape, bytes.into()).unwrap())
    }

    fn make_bf16_weight(shape: Vec<usize>, seed: &mut u32) -> WeightEntry {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(2 * n);
        for _ in 0..n {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            let u = (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let v = 0.4 * u;
            bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
        WeightEntry::Dense(DenseWeight::try_new(DType::BF16, shape, bytes.into()).unwrap())
    }

    fn tiny_mmproj_kvs(layers: usize) -> Vec<(&'static str, GgufValue)> {
        vec![
            ("general.architecture", GgufValue::Str("clip".into())),
            ("general.type", GgufValue::Str("mmproj".into())),
            ("clip.has_vision_encoder", GgufValue::Bool(true)),
            (
                "clip.projector_type",
                GgufValue::Str("qwen3vl_merger".into()),
            ),
            ("clip.use_gelu", GgufValue::Bool(true)),
            ("clip.vision.embedding_length", GgufValue::U32(8)),
            ("clip.vision.attention.head_count", GgufValue::U32(2)),
            ("clip.vision.feed_forward_length", GgufValue::U32(12)),
            ("clip.vision.block_count", GgufValue::U32(layers as u32)),
            ("clip.vision.patch_size", GgufValue::U32(2)),
            ("clip.vision.image_size", GgufValue::U32(8)), // pos_grid = 4x4 = 16
            ("clip.vision.spatial_merge_size", GgufValue::U32(2)),
            ("clip.vision.projection_dim", GgufValue::U32(12)),
            (
                "clip.vision.attention.layer_norm_epsilon",
                GgufValue::F32(1e-6),
            ),
            (
                "clip.vision.image_mean",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
            (
                "clip.vision.image_std",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
            (
                "clip.vision.is_deepstack_layers",
                GgufValue::Array(vec![GgufValue::Bool(false); layers]),
            ),
        ]
    }

    fn tiny_mmproj_store(layers: usize) -> WeightStore {
        let (w, inter, patch, pos_count, merge, out_w) =
            (8usize, 12usize, 2usize, 16usize, 2usize, 12usize);
        let merged = w * merge * merge;
        let mut seed = 0x51a7_9c3du32;
        let mut store = WeightStore::builder();
        let mut entries: Vec<(String, WeightEntry)> = vec![
            (
                "v.patch_embd.weight".into(),
                make_f32_weight(vec![w, 3, patch, patch], &mut seed, false),
            ),
            (
                "v.patch_embd.weight.1".into(),
                make_f32_weight(vec![w, 3, patch, patch], &mut seed, false),
            ),
            (
                "v.patch_embd.bias".into(),
                make_f32_weight(vec![w], &mut seed, false),
            ),
            (
                "v.position_embd.weight".into(),
                make_f32_weight(vec![pos_count, w], &mut seed, false),
            ),
            (
                "v.post_ln.weight".into(),
                make_f32_weight(vec![w], &mut seed, true),
            ),
            (
                "v.post_ln.bias".into(),
                make_f32_weight(vec![w], &mut seed, false),
            ),
            (
                "mm.0.weight".into(),
                make_bf16_weight(vec![merged, merged], &mut seed),
            ),
            (
                "mm.0.bias".into(),
                make_f32_weight(vec![merged], &mut seed, false),
            ),
            (
                "mm.2.weight".into(),
                make_bf16_weight(vec![out_w, merged], &mut seed),
            ),
            (
                "mm.2.bias".into(),
                make_f32_weight(vec![out_w], &mut seed, false),
            ),
        ];
        for l in 0..layers {
            entries.push((
                format!("v.blk.{l}.ln1.weight"),
                make_f32_weight(vec![w], &mut seed, true),
            ));
            entries.push((
                format!("v.blk.{l}.ln1.bias"),
                make_f32_weight(vec![w], &mut seed, false),
            ));
            entries.push((
                format!("v.blk.{l}.ln2.weight"),
                make_f32_weight(vec![w], &mut seed, true),
            ));
            entries.push((
                format!("v.blk.{l}.ln2.bias"),
                make_f32_weight(vec![w], &mut seed, false),
            ));
            entries.push((
                format!("v.blk.{l}.attn_qkv.weight"),
                make_bf16_weight(vec![3 * w, w], &mut seed),
            ));
            entries.push((
                format!("v.blk.{l}.attn_qkv.bias"),
                make_f32_weight(vec![3 * w], &mut seed, false),
            ));
            entries.push((
                format!("v.blk.{l}.attn_out.weight"),
                make_bf16_weight(vec![w, w], &mut seed),
            ));
            entries.push((
                format!("v.blk.{l}.attn_out.bias"),
                make_f32_weight(vec![w], &mut seed, false),
            ));
            entries.push((
                format!("v.blk.{l}.ffn_up.weight"),
                make_bf16_weight(vec![inter, w], &mut seed),
            ));
            entries.push((
                format!("v.blk.{l}.ffn_up.bias"),
                make_f32_weight(vec![inter], &mut seed, false),
            ));
            entries.push((
                format!("v.blk.{l}.ffn_down.weight"),
                make_bf16_weight(vec![w, inter], &mut seed),
            ));
            entries.push((
                format!("v.blk.{l}.ffn_down.bias"),
                make_f32_weight(vec![w], &mut seed, false),
            ));
        }
        for (name, entry) in entries {
            store.insert(name, entry).unwrap();
        }
        store.build()
    }

    fn get_f64(store: &WeightStore, name: &str) -> Vec<f64> {
        values(store.get(name).unwrap_or_else(|| panic!("{name}")))
            .into_iter()
            .map(f64::from)
            .collect()
    }

    fn dense_f64(x: &[f64], w: &[f64], bias: &[f64]) -> Vec<f64> {
        let (out, k) = (bias.len(), w.len() / bias.len());
        x.chunks(k)
            .flat_map(|row| {
                (0..out).map(move |o| bias[o] + (0..k).map(|i| row[i] * w[o * k + i]).sum::<f64>())
            })
            .collect()
    }

    fn layernorm_f64(x: &[f64], width: usize, scale: &[f64], bias: &[f64], eps: f64) -> Vec<f64> {
        x.chunks(width)
            .flat_map(|row| {
                let mean = row.iter().sum::<f64>() / width as f64;
                let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / width as f64;
                let inv = 1.0 / (var + eps).sqrt();
                row.iter()
                    .enumerate()
                    .map(move |(i, &v)| (v - mean) * inv * scale[i] + bias[i])
            })
            .collect()
    }

    fn gelu_tanh_f64(x: f64) -> f64 {
        let k = (2.0f64 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
    }

    fn rotate_2d_f64(vec: &mut [f64], pos_h: usize, pos_w: usize, head_dim: usize) {
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let mut out = vec![0.0f64; head_dim];
        for i in 0..half {
            let (axis_pos, k) = if i < quarter {
                (pos_h, i)
            } else {
                (pos_w, i - quarter)
            };
            let inv_freq = 10_000.0f64.powf(-(2.0 * k as f64) / (half as f64));
            let (s, c) = (axis_pos as f64 * inv_freq).sin_cos();
            out[i] = vec[i] * c - vec[i + half] * s;
            out[i + half] = vec[i + half] * c + vec[i] * s;
        }
        vec.copy_from_slice(&out);
    }

    /// SC-001: the `clip` `qwen3vl_merger` vision tower loads BF16 projections with zero widening
    /// (both in `WeightMap` and in the traced `Graph`), maps every tensor with zero unread entries,
    /// and matches an independent f64 reference on a non-native `6x4` patch grid (exercising both
    /// 2x2 spatial merge ordering and bilinear `align_corners=true` pos_embed interpolation).
    #[test]
    fn clip_qwen3vl_tower_matches_f64_reference_and_keeps_bf16_weights_unwidened() {
        let layers = 2usize;
        let kvs = tiny_mmproj_kvs(layers);
        let index = GgufIndex::parse(&StoredBytes::from(write_gguf(&kvs, &[]))).unwrap();
        let store = tiny_mmproj_store(layers);
        let (params, model) = build(&index, &store).unwrap();

        // Every tensor accounted for, zero unread.
        let report = model.weights().report(&store);
        assert!(report.unknown.is_empty(), "unread: {:?}", report.unknown);
        assert_eq!(report.loaded.len(), 10 + layers * 12);

        // Zero BF16 -> F32 weight widening in WeightMap.
        for l in 0..layers {
            for role in [
                WeightRole::Attn(AttnRole::Qkv),
                WeightRole::Attn(AttnRole::O),
                WeightRole::Ffn(FfnRole::Up),
                WeightRole::Ffn(FfnRole::Down),
            ] {
                let h = model.weights().handle(WeightId::layer(l, role)).unwrap();
                assert_eq!(
                    h.format,
                    HandleFormat::Dense(DType::BF16),
                    "layer {l} {role:?} must stay BF16"
                );
            }
        }
        for role in [WeightRole::Connector, WeightRole::ConnectorOut] {
            let h = model.weights().handle(WeightId::model(role)).unwrap();
            assert_eq!(
                h.format,
                HandleFormat::Dense(DType::BF16),
                "model {role:?} must stay BF16"
            );
        }

        // Non-native 6x4 patch grid -> 24 patches -> 6 merged tokens (source pos_grid is 4x4).
        let (grid_h, grid_w) = (6usize, 4usize);
        let geom = params.geometry(grid_h, grid_w).unwrap();
        let patches = geom.patches();
        assert_eq!(patches, 24);
        let shape = StepShape::new(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(patches).unwrap(),
            NonZeroUsize::new(patches).unwrap(),
        )
        .with_logits(LogitRows::All);
        let graph = model
            .trace(&StepSpec::encode(shape), TraceLimits::for_tests())
            .unwrap();

        // Zero BF16 -> F32 Cast on any BF16 projection weight in the traced graph.
        let bf16_weight_ids: std::collections::HashSet<_> = graph
            .consts()
            .iter()
            .copied()
            .filter(|&v| graph.aval(v).dtype == DType::BF16)
            .collect();
        assert_eq!(
            bf16_weight_ids.len(),
            layers * 4 + 2,
            "all 2-D projections must be declared BF16 in the traced graph"
        );
        for eqn in graph.eqns() {
            if matches!(eqn.op, OpKind::Cast { .. }) {
                for input in &eqn.inputs {
                    if let Atom::Value(vid) = input {
                        assert!(
                            !bf16_weight_ids.contains(vid),
                            "BF16 projection weight {vid:?} must not be widened via Cast"
                        );
                    }
                }
            }
        }

        // Evaluate the traced graph on deterministic patches.
        let pixels = oracle::random(patches * params.patch_dim(), 101);
        let (got, _) = oracle::eval_slots(
            &graph,
            &store,
            model.weights(),
            &[],
            &[],
            (
                &[
                    ("activation.pos_h", &geom.pos_h),
                    ("activation.pos_w", &geom.pos_w),
                    ("activation.pos_idx", &geom.pos_idx),
                ],
                &[
                    ("activation.pixels", &pixels),
                    ("activation.pos_weight", &geom.pos_weight),
                ],
            ),
            &[],
        );

        // Independent f64 reference following llama.cpp `qwen3vl.cpp`.
        let w = params.width;
        let heads = params.heads;
        let hd = params.head_dim;
        let eps = f64::from(params.norm.eps());
        let p0 = get_f64(&store, "v.patch_embd.weight");
        let p1 = get_f64(&store, "v.patch_embd.weight.1");
        let pb = get_f64(&store, "v.patch_embd.bias");
        let pos_table = get_f64(&store, "v.position_embd.weight");

        // Dual patch conv + bias + bilinear align_corners pos_embed in merge-cell-major order.
        let pixels_f64: Vec<f64> = pixels.iter().map(|&v| f64::from(v)).collect();
        let x0 = dense_f64(&pixels_f64, &p0, &vec![0.0; w]);
        let x1 = dense_f64(&pixels_f64, &p1, &pb);
        let mut x: Vec<f64> = x0.iter().zip(&x1).map(|(a, b)| a + b).collect();

        let s = params.pos_grid;
        let mut patch_coords = Vec::with_capacity(patches);
        for ty in 0..grid_h / params.merge {
            for tx in 0..grid_w / params.merge {
                for dy in 0..params.merge {
                    for dx in 0..params.merge {
                        patch_coords.push((ty * params.merge + dy, tx * params.merge + dx));
                    }
                }
            }
        }
        for (p_idx, &(y, gx)) in patch_coords.iter().enumerate() {
            let fy = (y as f64) * ((s - 1) as f64) / ((grid_h - 1) as f64);
            let fx = (gx as f64) * ((s - 1) as f64) / ((grid_w - 1) as f64);
            let y0 = (fy.floor() as usize).min(s - 1);
            let y1 = (y0 + 1).min(s - 1);
            let wy = fy - y0 as f64;
            let x0 = (fx.floor() as usize).min(s - 1);
            let x1 = (x0 + 1).min(s - 1);
            let wx = fx - x0 as f64;
            let corners = [
                (y0 * s + x0, (1.0 - wy) * (1.0 - wx)),
                (y0 * s + x1, (1.0 - wy) * wx),
                (y1 * s + x0, wy * (1.0 - wx)),
                (y1 * s + x1, wy * wx),
            ];
            for d in 0..w {
                let mut pe = 0.0;
                for (row, wt) in corners {
                    pe += wt * pos_table[row * w + d];
                }
                x[p_idx * w + d] += pe;
            }
        }

        for l in 0..layers {
            let ln1 = layernorm_f64(
                &x,
                w,
                &get_f64(&store, &format!("v.blk.{l}.ln1.weight")),
                &get_f64(&store, &format!("v.blk.{l}.ln1.bias")),
                eps,
            );
            let qkv = dense_f64(
                &ln1,
                &get_f64(&store, &format!("v.blk.{l}.attn_qkv.weight")),
                &get_f64(&store, &format!("v.blk.{l}.attn_qkv.bias")),
            );
            let mut q = vec![vec![0.0f64; hd]; heads * patches];
            let mut k = vec![vec![0.0f64; hd]; heads * patches];
            let mut v = vec![vec![0.0f64; hd]; heads * patches];
            for p_idx in 0..patches {
                let (py, px) = patch_coords[p_idx];
                let row = &qkv[p_idx * 3 * w..(p_idx + 1) * 3 * w];
                for h in 0..heads {
                    q[h * patches + p_idx].copy_from_slice(&row[h * hd..(h + 1) * hd]);
                    k[h * patches + p_idx].copy_from_slice(&row[w + h * hd..w + (h + 1) * hd]);
                    v[h * patches + p_idx]
                        .copy_from_slice(&row[2 * w + h * hd..2 * w + (h + 1) * hd]);
                    rotate_2d_f64(&mut q[h * patches + p_idx], py, px, hd);
                    rotate_2d_f64(&mut k[h * patches + p_idx], py, px, hd);
                }
            }
            let scale = 1.0 / (hd as f64).sqrt();
            let mut attn_cat = vec![0.0f64; patches * w];
            for h in 0..heads {
                for qi in 0..patches {
                    let mut scores = vec![0.0f64; patches];
                    let mut max_s = f64::NEG_INFINITY;
                    for ki in 0..patches {
                        let dot: f64 = (0..hd)
                            .map(|d| q[h * patches + qi][d] * k[h * patches + ki][d])
                            .sum();
                        scores[ki] = dot * scale;
                        max_s = max_s.max(scores[ki]);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let val: f64 = (0..patches)
                            .map(|ki| (exps[ki] / denom) * v[h * patches + ki][d])
                            .sum();
                        attn_cat[qi * w + h * hd + d] = val;
                    }
                }
            }
            let attn_out = dense_f64(
                &attn_cat,
                &get_f64(&store, &format!("v.blk.{l}.attn_out.weight")),
                &get_f64(&store, &format!("v.blk.{l}.attn_out.bias")),
            );
            for (dst, src) in x.iter_mut().zip(&attn_out) {
                *dst += src;
            }
            let ln2 = layernorm_f64(
                &x,
                w,
                &get_f64(&store, &format!("v.blk.{l}.ln2.weight")),
                &get_f64(&store, &format!("v.blk.{l}.ln2.bias")),
                eps,
            );
            let up: Vec<f64> = dense_f64(
                &ln2,
                &get_f64(&store, &format!("v.blk.{l}.ffn_up.weight")),
                &get_f64(&store, &format!("v.blk.{l}.ffn_up.bias")),
            )
            .into_iter()
            .map(gelu_tanh_f64)
            .collect();
            let down = dense_f64(
                &up,
                &get_f64(&store, &format!("v.blk.{l}.ffn_down.weight")),
                &get_f64(&store, &format!("v.blk.{l}.ffn_down.bias")),
            );
            for (dst, src) in x.iter_mut().zip(&down) {
                *dst += src;
            }
        }
        let normed = layernorm_f64(
            &x,
            w,
            &get_f64(&store, "v.post_ln.weight"),
            &get_f64(&store, "v.post_ln.bias"),
            eps,
        );
        let mm0: Vec<f64> = dense_f64(
            &normed,
            &get_f64(&store, "mm.0.weight"),
            &get_f64(&store, "mm.0.bias"),
        )
        .into_iter()
        .map(gelu_tanh_f64)
        .collect();
        let want = dense_f64(
            &mm0,
            &get_f64(&store, "mm.2.weight"),
            &get_f64(&store, "mm.2.bias"),
        );

        assert_eq!(got.len(), (patches / 4) * params.out_width);
        assert_matches_f64(&got, &want, 1e-4);
    }

    #[test]
    fn clip_qwen3vl_parses_real_mmproj_metadata_and_refuses_unsupported_configs() {
        // Exact metadata of Qwen4-35B-A3B `mmproj-BF16.gguf`.
        let real_kvs = vec![
            ("general.architecture", GgufValue::Str("clip".into())),
            ("general.type", GgufValue::Str("mmproj".into())),
            ("clip.has_vision_encoder", GgufValue::Bool(true)),
            (
                "clip.projector_type",
                GgufValue::Str("qwen3vl_merger".into()),
            ),
            ("clip.use_gelu", GgufValue::Bool(true)),
            ("clip.vision.projection_dim", GgufValue::U32(2048)),
            ("clip.vision.image_size", GgufValue::U32(768)),
            ("clip.vision.patch_size", GgufValue::U32(16)),
            ("clip.vision.embedding_length", GgufValue::U32(1152)),
            ("clip.vision.feed_forward_length", GgufValue::U32(4304)),
            ("clip.vision.block_count", GgufValue::U32(27)),
            ("clip.vision.attention.head_count", GgufValue::U32(16)),
            ("clip.vision.spatial_merge_size", GgufValue::U32(2)),
            (
                "clip.vision.attention.layer_norm_epsilon",
                GgufValue::F32(1e-6),
            ),
            (
                "clip.vision.image_mean",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
            (
                "clip.vision.image_std",
                GgufValue::Array(vec![GgufValue::F32(0.5); 3]),
            ),
            (
                "clip.vision.is_deepstack_layers",
                GgufValue::Array(vec![GgufValue::Bool(false); 27]),
            ),
        ];
        let idx = GgufIndex::parse(&StoredBytes::from(write_gguf(&real_kvs, &[]))).unwrap();
        let p = ClipQwen3VlParams::from_gguf(&idx).unwrap();
        assert_eq!(
            (
                p.width,
                p.heads,
                p.head_dim,
                p.inter,
                p.layers,
                p.pos_grid,
                p.merge,
                p.out_width
            ),
            (1152, 16, 72, 4304, 27, 48, 2, 2048)
        );

        // Deepstack layer = true must be refused loudly.
        let mut deepstack_kvs = tiny_mmproj_kvs(2);
        deepstack_kvs.pop();
        deepstack_kvs.push((
            "clip.vision.is_deepstack_layers",
            GgufValue::Array(vec![GgufValue::Bool(true), GgufValue::Bool(false)]),
        ));
        let bad = GgufIndex::parse(&StoredBytes::from(write_gguf(&deepstack_kvs, &[]))).unwrap();
        assert!(matches!(
            ClipQwen3VlParams::from_gguf(&bad),
            Err(ModelError::Config {
                field: "clip.vision.is_deepstack_layers",
                reason: ConfigReason::Unsupported,
                ..
            })
        ));
    }
}
