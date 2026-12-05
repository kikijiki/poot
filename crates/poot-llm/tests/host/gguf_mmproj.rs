//! SC-001 host integration tests for GGUF sidecar `mmproj` (`clip` `qwen3vl_merger`) loading
//! through `ModelHandle::load(..., LoadOptions { mmproj: Some(...) })`:
//! - directory checkpoint + `mmproj` refused with `ModelLoadError::MmprojRequiresGguf`,
//! - BF16 projection weights stay `DType::BF16` in the sidecar store and `WeightMap` with zero
//!   widening,
//! - the traced vision tower compiles cleanly on ROCm, PTX, and wgpu through the single graph
//!   pipeline (`compile_single`),
//! - `FrontEnd::prepare` encodes two visually distinct PNG images through the real traced vision
//!   tower graph and produces distinct text-decoder logits.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_graph_ir::{Slot, SlotKey, TraceLimits};
use poot_graph_plan::{CompileLimits, CompileOptions, Target};
use poot_llm::decode_image;
use poot_llm::driver::error::{DriverError, ModelLoadError};
use poot_llm::driver::{LoadOptions, ModelHandle};
use poot_load::gguf::{GgufIndex, GgufValue, read_gguf, write_gguf};
use poot_models::components::embed::EMBEDS;
use poot_models::io::{InputValue, RequestInputs};
use poot_models::model::{LogitRows, Model, StepShape, StepSpec};
use poot_models::multimodal::attach_gguf_mmproj;
use poot_models::multimodal::front_end::{ChatTurn, Media, TowerError, TowerId, Towers};
use poot_models::registry::{RawConfig, Registry};
use poot_quant::StoredBytes;
use poot_quant::weights::{WeightEntry, WeightStore};
use poot_target::{AmdArch, Backend, DeviceCaps};
use poot_tensor::{DType, HostTensor};
use poot_weights::{AttnRole, FfnRole, HandleFormat, WeightId, WeightRole};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_BF16: u32 = 30;

fn gguf_f32<'a>(name: &'a str, shape: &[usize], data: &[f32]) -> (&'a str, Vec<u64>, u32, Vec<u8>) {
    let ne: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    (name, ne, GGML_TYPE_F32, raw)
}

fn gguf_bf16<'a>(
    name: &'a str,
    shape: &[usize],
    data: &[f32],
) -> (&'a str, Vec<u64>, u32, Vec<u8>) {
    let ne: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
    let raw: Vec<u8> = data
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    (name, ne, GGML_TYPE_BF16, raw)
}

fn rand_vec(seed: &mut u32, n: usize, is_norm: bool) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            let u = (*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            if is_norm { 1.0 + 0.15 * u } else { 0.4 * u }
        })
        .collect()
}

/// Write a tiny synthetic `clip` `qwen3vl_merger` GGUF with BF16 2-D projections (matching real
/// `mmproj-BF16.gguf` dtypes) and F32 norms/biases/patch/pos_embed.
fn write_tiny_mmproj(dir: &Path, out_width: usize) -> PathBuf {
    let (w, inter, patch, pos_count, merge) = (8usize, 12usize, 2usize, 16usize, 2usize);
    let merged = w * merge * merge;
    let mut seed = 0x71c3_2a19u32;
    let kvs = vec![
        ("general.architecture", GgufValue::Str("clip".into())),
        ("general.type", GgufValue::Str("mmproj".into())),
        ("clip.has_vision_encoder", GgufValue::Bool(true)),
        (
            "clip.projector_type",
            GgufValue::Str("qwen3vl_merger".into()),
        ),
        ("clip.use_gelu", GgufValue::Bool(true)),
        ("clip.vision.embedding_length", GgufValue::U32(w as u32)),
        ("clip.vision.attention.head_count", GgufValue::U32(2)),
        (
            "clip.vision.feed_forward_length",
            GgufValue::U32(inter as u32),
        ),
        ("clip.vision.block_count", GgufValue::U32(1)),
        ("clip.vision.patch_size", GgufValue::U32(patch as u32)),
        ("clip.vision.image_size", GgufValue::U32(8)),
        (
            "clip.vision.spatial_merge_size",
            GgufValue::U32(merge as u32),
        ),
        (
            "clip.vision.projection_dim",
            GgufValue::U32(out_width as u32),
        ),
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
        ("clip.vision.image_min_pixels", GgufValue::U32(16)),
        ("clip.vision.image_max_pixels", GgufValue::U32(4096)),
    ];
    let tensors = vec![
        gguf_f32(
            "v.patch_embd.weight",
            &[w, 3, patch, patch],
            &rand_vec(&mut seed, w * 3 * patch * patch, false),
        ),
        gguf_f32(
            "v.patch_embd.weight.1",
            &[w, 3, patch, patch],
            &rand_vec(&mut seed, w * 3 * patch * patch, false),
        ),
        gguf_f32("v.patch_embd.bias", &[w], &rand_vec(&mut seed, w, false)),
        gguf_f32(
            "v.position_embd.weight",
            &[pos_count, w],
            &rand_vec(&mut seed, pos_count * w, false),
        ),
        gguf_f32("v.post_ln.weight", &[w], &rand_vec(&mut seed, w, true)),
        gguf_f32("v.post_ln.bias", &[w], &rand_vec(&mut seed, w, false)),
        gguf_bf16(
            "mm.0.weight",
            &[merged, merged],
            &rand_vec(&mut seed, merged * merged, false),
        ),
        gguf_f32("mm.0.bias", &[merged], &rand_vec(&mut seed, merged, false)),
        gguf_bf16(
            "mm.2.weight",
            &[out_width, merged],
            &rand_vec(&mut seed, out_width * merged, false),
        ),
        gguf_f32(
            "mm.2.bias",
            &[out_width],
            &rand_vec(&mut seed, out_width, false),
        ),
        gguf_f32("v.blk.0.ln1.weight", &[w], &rand_vec(&mut seed, w, true)),
        gguf_f32("v.blk.0.ln1.bias", &[w], &rand_vec(&mut seed, w, false)),
        gguf_f32("v.blk.0.ln2.weight", &[w], &rand_vec(&mut seed, w, true)),
        gguf_f32("v.blk.0.ln2.bias", &[w], &rand_vec(&mut seed, w, false)),
        gguf_bf16(
            "v.blk.0.attn_qkv.weight",
            &[3 * w, w],
            &rand_vec(&mut seed, 3 * w * w, false),
        ),
        gguf_f32(
            "v.blk.0.attn_qkv.bias",
            &[3 * w],
            &rand_vec(&mut seed, 3 * w, false),
        ),
        gguf_bf16(
            "v.blk.0.attn_out.weight",
            &[w, w],
            &rand_vec(&mut seed, w * w, false),
        ),
        gguf_f32(
            "v.blk.0.attn_out.bias",
            &[w],
            &rand_vec(&mut seed, w, false),
        ),
        gguf_bf16(
            "v.blk.0.ffn_up.weight",
            &[inter, w],
            &rand_vec(&mut seed, inter * w, false),
        ),
        gguf_f32(
            "v.blk.0.ffn_up.bias",
            &[inter],
            &rand_vec(&mut seed, inter, false),
        ),
        gguf_bf16(
            "v.blk.0.ffn_down.weight",
            &[w, inter],
            &rand_vec(&mut seed, w * inter, false),
        ),
        gguf_f32(
            "v.blk.0.ffn_down.bias",
            &[w],
            &rand_vec(&mut seed, w, false),
        ),
    ];
    let path = dir.join("mmproj.gguf");
    std::fs::write(&path, write_gguf(&kvs, &tensors)).unwrap();
    path
}

fn write_tiny_text_gguf(dir: &Path, width: usize) -> PathBuf {
    let (vocab, heads, kv, hd, inter, layers) = (48usize, 2usize, 1usize, 8usize, 16usize, 1usize);
    assert_eq!(heads * hd, width);
    let mut seed = 0x3f2a_1105u32;
    let mut tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| GgufValue::Str(format!("t{i}")))
        .collect();
    tokens[1] = GgufValue::Str("a".into());
    tokens[2] = GgufValue::Str("b".into());
    tokens[40] = GgufValue::Str("<|vision_start|>".into());
    tokens[41] = GgufValue::Str("<|image_pad|>".into());
    tokens[42] = GgufValue::Str("<|video_pad|>".into());
    tokens[43] = GgufValue::Str("<|vision_end|>".into());
    tokens[47] = GgufValue::Str("<|im_end|>".into());
    let mut token_types = vec![GgufValue::I32(1); vocab];
    for i in [40, 41, 42, 43, 47] {
        token_types[i] = GgufValue::I32(3);
    }
    let kvs = vec![
        ("general.architecture", GgufValue::Str("qwen2".into())),
        ("qwen2.block_count", GgufValue::U32(layers as u32)),
        ("qwen2.context_length", GgufValue::U32(64)),
        ("qwen2.embedding_length", GgufValue::U32(width as u32)),
        ("qwen2.feed_forward_length", GgufValue::U32(inter as u32)),
        ("qwen2.attention.head_count", GgufValue::U32(heads as u32)),
        ("qwen2.attention.head_count_kv", GgufValue::U32(kv as u32)),
        ("qwen2.attention.key_length", GgufValue::U32(hd as u32)),
        ("qwen2.attention.value_length", GgufValue::U32(hd as u32)),
        (
            "qwen2.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        ),
        ("qwen2.rope.freq_base", GgufValue::F32(10_000.0)),
        ("tokenizer.ggml.model", GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre", GgufValue::Str("qwen2".into())),
        ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
        ("tokenizer.ggml.token_type", GgufValue::Array(token_types)),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::Str("a b".into())]),
        ),
        ("tokenizer.ggml.eos_token_id", GgufValue::U32(47)),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(false)),
        (
            "tokenizer.chat_template",
            GgufValue::Str(
                "{%- for m in messages -%}\
                 {%- for item in m.content -%}\
                   {%- if item.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>\
                   {%- else -%}{{ item.text }}\
                   {%- endif -%}\
                 {%- endfor -%}\
                 {%- endfor -%}"
                    .into(),
            ),
        ),
    ];
    let tensors = vec![
        gguf_f32(
            "token_embd.weight",
            &[vocab, width],
            &rand_vec(&mut seed, vocab * width, false),
        ),
        gguf_f32(
            "output_norm.weight",
            &[width],
            &rand_vec(&mut seed, width, true),
        ),
        gguf_f32(
            "output.weight",
            &[vocab, width],
            &rand_vec(&mut seed, vocab * width, false),
        ),
        gguf_f32(
            "blk.0.attn_norm.weight",
            &[width],
            &rand_vec(&mut seed, width, true),
        ),
        gguf_f32(
            "blk.0.ffn_norm.weight",
            &[width],
            &rand_vec(&mut seed, width, true),
        ),
        gguf_f32(
            "blk.0.attn_q.weight",
            &[heads * hd, width],
            &rand_vec(&mut seed, heads * hd * width, false),
        ),
        gguf_f32(
            "blk.0.attn_q.bias",
            &[heads * hd],
            &rand_vec(&mut seed, heads * hd, false),
        ),
        gguf_f32(
            "blk.0.attn_k.weight",
            &[kv * hd, width],
            &rand_vec(&mut seed, kv * hd * width, false),
        ),
        gguf_f32(
            "blk.0.attn_k.bias",
            &[kv * hd],
            &rand_vec(&mut seed, kv * hd, false),
        ),
        gguf_f32(
            "blk.0.attn_v.weight",
            &[kv * hd, width],
            &rand_vec(&mut seed, kv * hd * width, false),
        ),
        gguf_f32(
            "blk.0.attn_v.bias",
            &[kv * hd],
            &rand_vec(&mut seed, kv * hd, false),
        ),
        gguf_f32(
            "blk.0.attn_output.weight",
            &[width, heads * hd],
            &rand_vec(&mut seed, width * heads * hd, false),
        ),
        gguf_f32(
            "blk.0.ffn_gate.weight",
            &[inter, width],
            &rand_vec(&mut seed, inter * width, false),
        ),
        gguf_f32(
            "blk.0.ffn_up.weight",
            &[inter, width],
            &rand_vec(&mut seed, inter * width, false),
        ),
        gguf_f32(
            "blk.0.ffn_down.weight",
            &[width, inter],
            &rand_vec(&mut seed, width * inter, false),
        ),
    ];
    let path = dir.join("model.gguf");
    std::fs::write(&path, write_gguf(&kvs, &tensors)).unwrap();
    path
}

fn encode_png(height: u32, width: u32, rgb: [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([
            rgb[0].wrapping_add((x * 13) as u8),
            rgb[1].wrapping_add((y * 17) as u8),
            rgb[2],
        ])
    });
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut cursor, image::ImageFormat::Png)
        .unwrap();
    out
}

/// CPU-oracle `Towers` adapter that traces and evaluates the attached vision tower directly.
struct OracleTowers<'a> {
    id: TowerId,
    model: &'a dyn Model,
    store: &'a WeightStore,
}

impl Towers for OracleTowers<'_> {
    fn encode(
        &mut self,
        tower_id: TowerId,
        inputs: &RequestInputs,
    ) -> Result<Vec<f32>, TowerError> {
        assert_eq!(tower_id, self.id);
        let schema = self.model.schema();
        let mut patches = None;
        let mut slots = Vec::new();
        for (id, value) in inputs.iter() {
            let input_spec = schema.input(id).expect("declared tower input");
            let InputValue::Row(tensor) = value else {
                panic!("expected per-row tower input for {id}");
            };
            patches.get_or_insert(tensor.shape()[0]);
            let mut batched_shape = vec![1usize];
            batched_shape.extend_from_slice(tensor.shape());
            let batched = match tensor.dtype() {
                DType::F32 => HostTensor::f32(batched_shape, tensor.as_f32().unwrap().to_vec()),
                DType::I32 => HostTensor::i32(batched_shape, tensor.as_i32().unwrap().to_vec()),
                other => panic!("{other:?}"),
            };
            slots.push((input_spec.slot().clone(), batched));
        }
        let patches = patches.expect("non-empty tower inputs");
        let shape = StepShape::new(
            NonZeroUsize::MIN,
            NonZeroUsize::new(patches).unwrap(),
            NonZeroUsize::new(patches).unwrap(),
        )
        .with_logits(LogitRows::All);
        let graph = self
            .model
            .trace(&StepSpec::encode(shape), TraceLimits::for_tests())
            .unwrap();
        let (out, _) = eval_mapped(&graph, self.store, self.model.weights(), &slots, &[]);
        Ok(out.as_f32().unwrap().to_vec())
    }
}

#[test]
fn gguf_mmproj_loads_plans_and_encodes_distinct_images_end_to_end() {
    let dir = poot_test_util::unique_temp_path("gguf_mmproj_host");
    std::fs::create_dir_all(&dir).unwrap();
    let registry = Registry::builtin().unwrap();

    // Directory + mmproj must be refused loudly with MmprojRequiresGguf.
    let err = ModelHandle::load(
        &dir,
        &registry,
        &LoadOptions {
            mmproj: Some(dir.join("mmproj.gguf")),
            ..LoadOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, DriverError::Load(ModelLoadError::MmprojRequiresGguf)),
        "expected MmprojRequiresGguf, got {err:?}"
    );

    let width = 16usize;
    let text_path = write_tiny_text_gguf(&dir, width);
    let mmproj_path = write_tiny_mmproj(&dir, width);

    // 1. Load through production `ModelHandle::load` with `LoadOptions::mmproj`.
    let handle = Arc::new(
        ModelHandle::load(
            &text_path,
            &registry,
            &LoadOptions {
                mmproj: Some(mmproj_path.clone()),
                ..LoadOptions::default()
            },
        )
        .unwrap(),
    );
    assert!(handle.front_end().is_some());
    assert_eq!(handle.towers().len(), 1);
    let (_, tower_handle) = &handle.towers()[0];
    for key in [
        "v.blk.0.attn_qkv.weight",
        "v.blk.0.attn_out.weight",
        "v.blk.0.ffn_up.weight",
        "v.blk.0.ffn_down.weight",
        "mm.0.weight",
        "mm.2.weight",
    ] {
        let WeightEntry::Dense(dense) = tower_handle.store().get(key).expect(key) else {
            panic!("expected dense BF16 for {key}")
        };
        assert_eq!(dense.dtype(), DType::BF16, "{key} must stay BF16");
    }

    // 2. Build `ModelParts` over the same GGUF files to verify WeightMap dtypes, single-pipeline
    //    compilation across ROCm/PTX/wgpu, and full end-to-end oracle evaluation.
    let text_bytes = StoredBytes::from(std::fs::read(&text_path).unwrap());
    let mmproj_bytes = StoredBytes::from(std::fs::read(&mmproj_path).unwrap());
    let text_index = GgufIndex::parse(&text_bytes).unwrap();
    let mmproj_index = GgufIndex::parse(&mmproj_bytes).unwrap();
    let text_store = read_gguf(&text_index).unwrap();
    let mmproj_store = read_gguf(&mmproj_index).unwrap();
    let parts = registry
        .build(&RawConfig::Gguf(&text_index), &text_store)
        .unwrap();
    let parts = attach_gguf_mmproj(parts, &text_index, &mmproj_index, mmproj_store).unwrap();
    let tower = &parts.towers[0];
    let tower_store = tower.store.as_ref().expect("sidecar store");
    for id in [
        WeightId::layer(0, WeightRole::Attn(AttnRole::Qkv)),
        WeightId::layer(0, WeightRole::Attn(AttnRole::O)),
        WeightId::layer(0, WeightRole::Ffn(FfnRole::Up)),
        WeightId::layer(0, WeightRole::Ffn(FfnRole::Down)),
        WeightId::model(WeightRole::Connector),
        WeightId::model(WeightRole::ConnectorOut),
    ] {
        assert_eq!(
            tower.model.weights().handle(id).unwrap().format,
            HandleFormat::Dense(DType::BF16),
            "{id:?} must remain BF16"
        );
    }

    let tower_shape = StepShape::new(
        NonZeroUsize::MIN,
        NonZeroUsize::new(16).unwrap(),
        NonZeroUsize::new(16).unwrap(),
    )
    .with_logits(LogitRows::All);
    let tower_graph = tower
        .model
        .trace(&StepSpec::encode(tower_shape), TraceLimits::for_tests())
        .unwrap();
    for (name, backend) in [
        ("ROCm", Backend::AmdGcn(AmdArch::gfx1151())),
        ("PTX", Backend::Nvptx),
        ("wgpu", Backend::SpirvVulkan),
    ] {
        let caps = DeviceCaps {
            memory_budget_bytes: Some(8 << 30),
            ..poot_test_util::device_caps::default_caps_for(backend)
        };
        poot_graph_plan::test_support::compile_single(
            &tower_graph,
            Target::Gpu { backend, caps },
            &CompileOptions::new(CompileLimits::STANDARD),
        )
        .unwrap_or_else(|e| panic!("{name} vision tower compile failed: {e}"));
    }

    // 3. Encode two visually distinct PNG images through the real front end + traced vision tower.
    let img_red = decode_image(&encode_png(8, 8, [240, 10, 10])).unwrap();
    let img_blue = decode_image(&encode_png(8, 8, [10, 10, 240])).unwrap();
    let mut towers = OracleTowers {
        id: tower.id,
        model: tower.model.as_ref(),
        store: tower_store,
    };
    let fe = handle.front_end().unwrap();
    let prep_red = fe
        .prepare(
            &[ChatTurn::user(1, "ab")],
            &mut [Media::Image(&img_red)],
            &mut towers,
            handle.text(),
        )
        .unwrap();
    let prep_blue = fe
        .prepare(
            &[ChatTurn::user(1, "ab")],
            &mut [Media::Image(&img_blue)],
            &mut towers,
            handle.text(),
        )
        .unwrap();
    assert_eq!(prep_red.prompt, prep_blue.prompt);

    let eval_prompt = |prep: &poot_models::multimodal::front_end::Prepared| -> Vec<f32> {
        let n = prep.prompt.len();
        let cap = 32usize;
        let shape = StepShape::new(
            NonZeroUsize::MIN,
            NonZeroUsize::new(n).unwrap(),
            NonZeroUsize::new(cap).unwrap(),
        )
        .with_logits(LogitRows::Last);
        let graph = parts
            .model
            .trace(
                &StepSpec::step(shape).carrying(EMBEDS),
                TraceLimits::for_tests(),
            )
            .unwrap();
        let InputValue::Tokens(tok_vals) = prep.inputs.get(EMBEDS).unwrap() else {
            panic!("missing EMBEDS")
        };
        let mut embeds = vec![0.0f32; n * width];
        let mut embeds_at = vec![0i32; n];
        let rows = tok_vals.data().as_f32().unwrap();
        let poot_models::io::Support::Sparse(positions) = tok_vals.support() else {
            panic!("expected sparse EMBEDS support")
        };
        for (i, &pos) in positions.iter().enumerate() {
            embeds[pos * width..(pos + 1) * width]
                .copy_from_slice(&rows[i * width..(i + 1) * width]);
            embeds_at[pos] = 1;
        }
        let ids: Vec<i32> = prep.prompt.iter().map(|&t| t as i32).collect();
        let pos: Vec<i32> = (0..n as i32).collect();
        let slots = vec![
            (
                SlotKey::new(Slot::Token, None),
                HostTensor::i32(vec![1, n], ids),
            ),
            (
                SlotKey::new(Slot::Pos, None),
                HostTensor::i32(vec![1, n], pos),
            ),
            (
                SlotKey::new(Slot::Activation, Some("embeds")),
                HostTensor::f32(vec![1, n, width], embeds),
            ),
            (
                SlotKey::new(Slot::Activation, Some("embeds_at")),
                HostTensor::i32(vec![1, n], embeds_at),
            ),
        ];
        let state: Vec<HostTensor> = graph
            .state()
            .map(|(v, _)| HostTensor::zeros_of(graph.aval(v).dtype, graph.aval(v).shape.clone()))
            .collect();
        let (logits, _) = eval_mapped(&graph, &text_store, parts.model.weights(), &slots, &state);
        logits.as_f32().unwrap().to_vec()
    };
    let logits_red = eval_prompt(&prep_red);
    let logits_blue = eval_prompt(&prep_blue);
    assert_ne!(
        logits_red, logits_blue,
        "visually distinct images must produce distinct text-decoder logits"
    );
}
