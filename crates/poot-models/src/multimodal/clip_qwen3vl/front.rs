//! Front end for GGUF `clip` `qwen3vl_merger` sidecar vision towers: smart-resizes images to
//! multiples of `patch_size * merge_size`, extracts RGB patches in merge-cell-major order, encodes
//! them on the vision tower, renders the conversation through the checkpoint's chat template, and
//! produces the text model's `EMBEDS` (and `MROPE` when the text model declares it).

use image::imageops::FilterType;
use poot_tensor::HostTensor;
use poot_text::{TextCodec, TextError};

use super::VISION;
use super::tower::{ClipQwen3VlParams, PatchGeometry};
use crate::io::ValueError;
use crate::multimodal::front_end::{
    ChatTurn, FrontEnd, FrontEndError, Image, Media, MediaRefusal, Prepared, TowerError, Towers,
    TurnMediaError, check_turn_media, prompt_inputs,
};
use crate::multimodal::mrope::{
    MropeConfigMetadata, MropeGrid, MropePositionAssemblyError, MropeSpanError,
    MropeSpecialTokenIds, MropeTemporalPatchSize, MropeVisualKind, Qwen25VlMropePositionInput,
    assemble_qwen2_5_vl_mrope_positions, discover_mrope_spans,
};
use crate::multimodal::qwen_vl::tower::{GridError, MAX_PATCHES};

/// Maximum images one request may carry.
const MAX_MEDIA_ITEMS: usize = 64;
/// Maximum source or resized pixels per image (matches `qwen_vl::processor::MAX_IMAGE_PIXELS`).
const MAX_IMAGE_PIXELS: usize = 33_554_432;

#[derive(Debug, thiserror::Error)]
enum ClipQwen3VlError {
    #[error(transparent)]
    Turns(#[from] TurnMediaError),
    #[error("request has {actual} images, exceeding the {limit}-item cap")]
    TooManyMediaItems { actual: usize, limit: usize },
    #[error("GGUF clip qwen3vl_merger front end supports still images only, not video")]
    VideoUnsupported,
    #[error("image {height}x{width} has an edge below smart-resize factor {factor}")]
    EdgeBelowFactor {
        height: usize,
        width: usize,
        factor: usize,
    },
    #[error("image {height}x{width} has an aspect ratio above the supported maximum 200")]
    AspectRatioTooLarge { height: usize, width: usize },
    #[error("image {height}x{width} has {pixels} pixels, exceeding the {limit}-pixel cap")]
    TooManyPixels {
        height: usize,
        width: usize,
        pixels: usize,
        limit: usize,
    },
    #[error("image preprocessing arithmetic overflow")]
    Overflow,
    #[error("image grid {grid:?} has {patches} patches; the tower takes at most {MAX_PATCHES}")]
    TooManyPatches { grid: [usize; 3], patches: usize },
    #[error("image grid {grid:?}: {source}")]
    Grid {
        grid: [usize; 3],
        #[source]
        source: GridError,
    },
    #[error("the tokenizer has no token for the image placeholder id {id}")]
    NoMarkerToken { id: u32 },
    #[error("the chat template printed {marks} image marks for {media} images")]
    MediaMarks { marks: usize, media: usize },
    #[error(transparent)]
    Spans(#[from] MropeSpanError),
    #[error(transparent)]
    Positions(#[from] MropePositionAssemblyError),
    #[error(
        "the prompt holds {placeholders} image placeholders but the tower produced {rows} rows"
    )]
    Placeholders { placeholders: usize, rows: usize },
    #[error(transparent)]
    Values(#[from] ValueError),
    #[error(transparent)]
    Text(#[from] TextError),
    #[error(transparent)]
    Tower(#[from] TowerError),
}

impl From<ClipQwen3VlError> for FrontEndError {
    fn from(error: ClipQwen3VlError) -> Self {
        match error {
            ClipQwen3VlError::Tower(tower) => tower.into(),
            ClipQwen3VlError::Turns(turns) => turns.into(),
            refused @ ClipQwen3VlError::TooManyPatches { .. } => {
                MediaRefusal::TowerStep(Box::new(refused)).into()
            }
            refused @ (ClipQwen3VlError::TooManyMediaItems { .. }
            | ClipQwen3VlError::VideoUnsupported
            | ClipQwen3VlError::EdgeBelowFactor { .. }
            | ClipQwen3VlError::AspectRatioTooLarge { .. }
            | ClipQwen3VlError::TooManyPixels { .. }
            | ClipQwen3VlError::Grid { .. }) => MediaRefusal::Unservable(Box::new(refused)).into(),
            other => FrontEndError::Failed(Box::new(other)),
        }
    }
}

/// Front end pairing a `clip` `qwen3vl_merger` vision tower with a text decoder.
#[derive(Debug)]
pub(super) struct ClipQwen3VlFrontEnd {
    params: ClipQwen3VlParams,
    special_tokens: MropeSpecialTokenIds,
    uses_mrope: bool,
}

impl ClipQwen3VlFrontEnd {
    pub(super) fn new(
        params: ClipQwen3VlParams,
        special_tokens: MropeSpecialTokenIds,
        uses_mrope: bool,
    ) -> Self {
        Self {
            params,
            special_tokens,
            uses_mrope,
        }
    }

    fn preprocess_image(
        &self,
        image: &Image,
    ) -> Result<(MropeGrid, PatchGeometry, HostTensor), ClipQwen3VlError> {
        let p = &self.params;
        let (src_h, src_w) = (image.height(), image.width());
        let src_pixels = src_h.checked_mul(src_w).ok_or(ClipQwen3VlError::Overflow)?;
        if src_pixels > MAX_IMAGE_PIXELS {
            return Err(ClipQwen3VlError::TooManyPixels {
                height: src_h,
                width: src_w,
                pixels: src_pixels,
                limit: MAX_IMAGE_PIXELS,
            });
        }
        let factor = p.patch_size * p.merge;
        let (resized_h, resized_w) =
            smart_resize(src_h, src_w, factor, p.min_pixels, p.max_pixels)?;
        let out_pixels = resized_h
            .checked_mul(resized_w)
            .ok_or(ClipQwen3VlError::Overflow)?;
        if out_pixels > MAX_IMAGE_PIXELS {
            return Err(ClipQwen3VlError::TooManyPixels {
                height: resized_h,
                width: resized_w,
                pixels: out_pixels,
                limit: MAX_IMAGE_PIXELS,
            });
        }

        let grid_h = resized_h / p.patch_size;
        let grid_w = resized_w / p.patch_size;
        let grid = MropeGrid::new(1, grid_h, grid_w);
        let geometry = p
            .geometry(grid_h, grid_w)
            .map_err(|source| ClipQwen3VlError::Grid {
                grid: [1, grid_h, grid_w],
                source,
            })?;
        if geometry.patches() > MAX_PATCHES {
            return Err(ClipQwen3VlError::TooManyPatches {
                grid: [1, grid_h, grid_w],
                patches: geometry.patches(),
            });
        }

        let resized_buf;
        let rgb: &[u8] = if (resized_h, resized_w) == (src_h, src_w) {
            image.rgb()
        } else {
            let source = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(
                src_w as u32,
                src_h as u32,
                image.rgb(),
            )
            .expect("validated Image dimensions match its RGB payload");
            resized_buf = image::imageops::resize(
                &source,
                resized_w as u32,
                resized_h as u32,
                FilterType::CatmullRom,
            )
            .into_raw();
            &resized_buf
        };

        let patch_dim = p.patch_dim();
        let mut data = Vec::with_capacity(geometry.patches() * patch_dim);
        let cells_h = grid_h / p.merge;
        let cells_w = grid_w / p.merge;
        // Merge-cell-major `(ty, tx, dy, dx)`, each patch flattened `[c, py, px]` matching
        // `v.patch_embd.weight` shape `[width, 3, patch_size, patch_size]`.
        for ty in 0..cells_h {
            for tx in 0..cells_w {
                for dy in 0..p.merge {
                    for dx in 0..p.merge {
                        let base_y = (ty * p.merge + dy) * p.patch_size;
                        let base_x = (tx * p.merge + dx) * p.patch_size;
                        for c in 0..3 {
                            let mean = p.image_mean[c];
                            let inv_std = 1.0 / p.image_std[c];
                            for py in 0..p.patch_size {
                                let row_off = (base_y + py) * resized_w;
                                for px in 0..p.patch_size {
                                    let byte = rgb[(row_off + base_x + px) * 3 + c];
                                    data.push((f32::from(byte) * (1.0 / 255.0) - mean) * inv_std);
                                }
                            }
                        }
                    }
                }
            }
        }
        let pixels = HostTensor::f32(vec![geometry.patches(), patch_dim], data);
        Ok((grid, geometry, pixels))
    }

    fn prepare_media(
        &self,
        turns: &[ChatTurn<'_>],
        media: &mut [Media<'_>],
        towers: &mut dyn Towers,
        text: &TextCodec,
    ) -> Result<Prepared, ClipQwen3VlError> {
        check_turn_media(turns, media.len())?;
        if media.len() > MAX_MEDIA_ITEMS {
            return Err(ClipQwen3VlError::TooManyMediaItems {
                actual: media.len(),
                limit: MAX_MEDIA_ITEMS,
            });
        }
        let mut images = Vec::with_capacity(media.len());
        for item in media.iter() {
            match item {
                Media::Image(img) => images.push(*img),
                Media::Video(_) => return Err(ClipQwen3VlError::VideoUnsupported),
            }
        }

        let mut grids = Vec::with_capacity(images.len());
        let mut geometries = Vec::with_capacity(images.len());
        let mut pixel_batches = Vec::with_capacity(images.len());
        for img in &images {
            let (grid, geometry, pixels) = self.preprocess_image(img)?;
            grids.push(grid);
            geometries.push(geometry);
            pixel_batches.push(pixels);
        }

        let image_pad = text
            .decode(&[self.special_tokens.image])
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or(ClipQwen3VlError::NoMarkerToken {
                id: self.special_tokens.image,
            })?;

        let messages: Vec<serde_json::Value> = turns
            .iter()
            .map(|turn| {
                let mut content: Vec<serde_json::Value> = (0..turn.media)
                    .map(|_| serde_json::json!({ "type": "image" }))
                    .collect();
                content.push(serde_json::json!({ "type": "text", "text": turn.text }));
                serde_json::json!({ "role": turn.role, "content": content })
            })
            .collect();
        let rendered = text.render_template_chat(&serde_json::Value::Array(messages))?;
        let blocks = grids
            .iter()
            .map(|grid| {
                let tokens = grid
                    .merged_token_count(self.params.merge, MropeVisualKind::Image)
                    .map_err(|source| {
                        ClipQwen3VlError::Positions(MropePositionAssemblyError::Position(source))
                    })?;
                Ok(image_pad.repeat(tokens))
            })
            .collect::<Result<Vec<String>, ClipQwen3VlError>>()?;
        let rendered = rendered
            .replace_marks(&image_pad, &blocks)
            .map_err(|marks| ClipQwen3VlError::MediaMarks {
                marks,
                media: blocks.len(),
            })?;
        let prompt = text.encode_chat(&rendered)?;

        let mrope = if self.uses_mrope {
            let _spans =
                discover_mrope_spans(&prompt, self.special_tokens, &grids, &[], self.params.merge)?;
            let meta = MropeConfigMetadata::from_ids(self.special_tokens);
            let temporal_patch_size = MropeTemporalPatchSize::new(2).expect("nonzero");
            Some(assemble_qwen2_5_vl_mrope_positions(
                Qwen25VlMropePositionInput {
                    tokens: &prompt,
                    special_tokens: self.special_tokens,
                    image_grids: &grids,
                    video_grids: &[],
                    spatial_merge_size: self.params.merge,
                    temporal_patch_size,
                    fps: None,
                    config: &meta,
                },
            )?)
        } else {
            None
        };

        let mut rows = Vec::new();
        for (geometry, pixels) in geometries.iter().zip(pixel_batches) {
            rows.extend(towers.encode(VISION, &geometry.inputs(pixels))?);
        }

        let positions: Vec<usize> = prompt
            .iter()
            .enumerate()
            .filter(|&(_, &tok)| tok == self.special_tokens.image)
            .map(|(pos, _)| pos)
            .collect();
        let width = self.params.out_width();
        if positions.len() * width != rows.len() {
            return Err(ClipQwen3VlError::Placeholders {
                placeholders: positions.len(),
                rows: rows.len() / width,
            });
        }
        let inputs = prompt_inputs(width, positions, rows, mrope.as_ref())?;
        Ok(Prepared { prompt, inputs })
    }
}

impl FrontEnd for ClipQwen3VlFrontEnd {
    fn prepare(
        &self,
        turns: &[ChatTurn<'_>],
        media: &mut [Media<'_>],
        towers: &mut dyn Towers,
        text: &TextCodec,
    ) -> Result<Prepared, FrontEndError> {
        Ok(self.prepare_media(turns, media, towers, text)?)
    }
}

/// Smart-resize matching `llama.cpp` `mtmd_image_preprocessor_qwen3vl::smart_resize`:
/// aligns both sides to multiples of `factor = patch_size * merge_size` with ties-to-even rounding,
/// clamping total pixels to `[min_pixels, max_pixels]`.
fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ClipQwen3VlError> {
    if height < factor || width < factor {
        return Err(ClipQwen3VlError::EdgeBelowFactor {
            height,
            width,
            factor,
        });
    }
    let short = height.min(width);
    let long = height.max(width);
    if long > short.saturating_mul(200) {
        return Err(ClipQwen3VlError::AspectRatioTooLarge { height, width });
    }
    let pixels = height
        .checked_mul(width)
        .ok_or(ClipQwen3VlError::Overflow)?;
    let mut h_bar = round_div_ties_even(height, factor)?
        .checked_mul(factor)
        .ok_or(ClipQwen3VlError::Overflow)?;
    let mut w_bar = round_div_ties_even(width, factor)?
        .checked_mul(factor)
        .ok_or(ClipQwen3VlError::Overflow)?;
    let rounded = h_bar.checked_mul(w_bar).ok_or(ClipQwen3VlError::Overflow)?;
    if rounded > max_pixels {
        let beta = (pixels as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / factor as f64).floor() as usize)
            .max(1)
            .checked_mul(factor)
            .ok_or(ClipQwen3VlError::Overflow)?;
        w_bar = ((width as f64 / beta / factor as f64).floor() as usize)
            .max(1)
            .checked_mul(factor)
            .ok_or(ClipQwen3VlError::Overflow)?;
    } else if rounded < min_pixels {
        let beta = (min_pixels as f64 / pixels as f64).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize)
            .max(1)
            .checked_mul(factor)
            .ok_or(ClipQwen3VlError::Overflow)?;
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize)
            .max(1)
            .checked_mul(factor)
            .ok_or(ClipQwen3VlError::Overflow)?;
    }
    Ok((h_bar.max(factor), w_bar.max(factor)))
}

fn round_div_ties_even(value: usize, divisor: usize) -> Result<usize, ClipQwen3VlError> {
    let q = value / divisor;
    let r = value % divisor;
    let doubled = r.checked_mul(2).ok_or(ClipQwen3VlError::Overflow)?;
    if doubled < divisor || (doubled == divisor && q.is_multiple_of(2)) {
        Ok(q)
    } else {
        q.checked_add(1).ok_or(ClipQwen3VlError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use poot_text::ChatFormat;

    use super::*;
    use crate::components::embed::EMBEDS;
    use crate::components::norm::{NormKind, NormParams};
    use crate::components::rope::MROPE;
    use crate::io::{Fill, InputValue, RequestInputs, Support};
    use crate::multimodal::front_end::{FrameSource, TowerId, Video, VideoMetadata};
    use crate::multimodal::idefics3::tower::PIXELS;

    const USER: u32 = 2;
    const HELLO: u32 = 4;
    const VISION_START: u32 = 40;
    const IMAGE: u32 = 41;
    const VIDEO: u32 = 42;
    const VISION_END: u32 = 43;
    const WIDTH: usize = 12;

    fn test_params() -> ClipQwen3VlParams {
        ClipQwen3VlParams {
            width: 8,
            heads: 2,
            head_dim: 4,
            inter: 12,
            layers: 1,
            patch_size: 2,
            image_size: 8,
            pos_grid: 4,
            merge: 2,
            out_width: WIDTH,
            norm: NormParams::of(NormKind::Layer, 1e-6).unwrap(),
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 16,
            max_pixels: 4096 * 4,
        }
    }

    fn test_codec() -> TextCodec {
        let mut vocab: HashMap<String, u32> = (0..48u32).map(|id| (format!("t{id}"), id)).collect();
        let markers = [
            ("<|vision_start|>", VISION_START),
            ("<|image_pad|>", IMAGE),
            ("<|video_pad|>", VIDEO),
            ("<|vision_end|>", VISION_END),
            ("<|im_end|>", 47),
        ];
        for (word, id) in [("user", USER), ("hello", HELLO)]
            .into_iter()
            .chain(markers)
        {
            vocab.retain(|_, v| *v != id);
            vocab.insert(word.to_string(), id);
        }
        let added: Vec<serde_json::Value> = markers
            .iter()
            .map(|&(word, id)| {
                serde_json::json!({
                    "id": id, "content": word, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                })
            })
            .collect();
        let dir = poot_test_util::unique_temp_path("clip_qwen3vl_front_codec");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
                "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
                "post_processor": null, "decoder": null,
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({ "chat_template": poot_test_util::qwen_vl::CHAT_TEMPLATE })
                .to_string(),
        )
        .unwrap();
        let files = poot_text::HfTextFiles {
            tokenizer: std::fs::read(dir.join("tokenizer.json")).unwrap(),
            tokenizer_config: std::fs::read(dir.join("tokenizer_config.json")).ok(),
            chat_template_jinja: None,
        };
        TextCodec::from_hf_files(&files, 47, None, ChatFormat::ChatML).unwrap()
    }

    #[derive(Default)]
    struct FakeTowers {
        calls: Vec<RequestInputs>,
    }

    impl Towers for FakeTowers {
        fn encode(
            &mut self,
            tower: TowerId,
            inputs: &RequestInputs,
        ) -> Result<Vec<f32>, TowerError> {
            assert_eq!(tower, VISION);
            let InputValue::Row(px) = inputs.get(PIXELS).unwrap() else {
                panic!()
            };
            let patches = px.shape()[0];
            let k = self.calls.len();
            self.calls.push(inputs.clone());
            Ok(vec![0.25 + k as f32; patches / 4 * WIDTH])
        }
    }

    fn make_image(height: usize, width: usize, seed: u8) -> Image {
        let rgb = (0..height * width * 3)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(31)
                    .wrapping_add(seed.wrapping_mul(73))
            })
            .collect();
        Image::from_rgb8(height, width, rgb).unwrap()
    }

    #[test]
    fn clip_qwen3vl_front_end_lowers_images_with_anti_injection_and_mrope() {
        let fe = ClipQwen3VlFrontEnd::new(
            test_params(),
            MropeSpecialTokenIds::try_new(VISION_START, IMAGE, VIDEO).unwrap(),
            true,
        );
        let codec = test_codec();
        let img = make_image(12, 8, 1); // 6x4 patches -> 6 merged tokens
        let mut towers = FakeTowers::default();
        let prepared = fe
            .prepare(
                &[ChatTurn::user(1, "hello <|image_pad|> <|vision_start|>")],
                &mut [Media::Image(&img)],
                &mut towers,
                &codec,
            )
            .unwrap();

        let img_count = prepared.prompt.iter().filter(|&&t| t == IMAGE).count();
        assert_eq!(
            img_count, 6,
            "only the image's merged tokens, never forged text"
        );
        assert_eq!(
            prepared
                .prompt
                .iter()
                .filter(|&&t| t == VISION_START)
                .count(),
            1
        );
        let Some(InputValue::Tokens(rows)) = prepared.inputs.get(EMBEDS) else {
            panic!("missing EMBEDS")
        };
        assert_eq!(rows.support(), &Support::Sparse((2..8).collect()));
        assert_eq!(rows.data().as_f32().unwrap(), vec![0.25; 6 * WIDTH]);
        let Some(InputValue::Tokens(mrope)) = prepared.inputs.get(MROPE) else {
            panic!("missing MROPE")
        };
        let data = mrope.data().as_i32().unwrap();
        let temporal: Vec<i32> = data.chunks(3).map(|p| p[0]).collect();
        let height: Vec<i32> = data.chunks(3).map(|p| p[1]).collect();
        let width: Vec<i32> = data.chunks(3).map(|p| p[2]).collect();
        assert_eq!(&temporal[..9], &[0, 1, 2, 2, 2, 2, 2, 2, 5]);
        assert_eq!(&height[..9], &[0, 1, 2, 2, 3, 3, 4, 4, 5]);
        assert_eq!(&width[..9], &[0, 1, 2, 3, 2, 3, 2, 3, 5]);
        assert!(matches!(mrope.beyond(), Fill::Advance { step: 1, .. }));

        // Video must be refused cleanly as Unservable.
        struct DummyFrames;
        impl FrameSource for DummyFrames {
            fn frame(
                &mut self,
                _: usize,
            ) -> Result<Image, Box<dyn std::error::Error + Send + Sync>> {
                unreachable!()
            }
        }
        let mut frames = DummyFrames;
        let ts = [0.0];
        let err = fe
            .prepare(
                &[ChatTurn::user(1, "hello")],
                &mut [Media::Video(Video {
                    metadata: VideoMetadata {
                        duration_seconds: 1.0,
                        source_frames_per_second: 1.0,
                        frame_count: 1,
                        frame_timestamps_seconds: &ts,
                    },
                    frames: &mut frames,
                })],
                &mut towers,
                &codec,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            FrontEndError::Refused(MediaRefusal::Unservable(_))
        ));
    }
}
