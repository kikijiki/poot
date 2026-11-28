//! The synthetic checkpoint fixtures of `multimodal/qwen_vl/mod.rs`.

use crate::registry::Fixture;
use crate::test_support::families::qwen_vl_tower as tower;
use crate::test_support::families::qwen2::vl_fixture_config;
use poot_quant::weights::WeightStore;

/// The marker ids of the fixture's 48-word vocabulary.
pub(crate) const FIXTURE_VISION_START: u32 = 40;

pub(crate) const FIXTURE_IMAGE: u32 = 41;

pub(crate) const FIXTURE_VIDEO: u32 = 42;

/// A tiny Qwen2.5-VL: the qwen2 text fixture beside the tower fixture (2-pixel patches that merge 2 x 2
/// into rows of the text tower's width), one set of weights.
pub(crate) fn fixture() -> Fixture {
    let text = crate::test_support::families::qwen2::vl_fixture();
    let vision = tower::fixture();
    let mut store = WeightStore::builder();
    for (key, entry) in text.store.iter().chain(vision.store.iter()) {
        store
            .insert(key.clone(), entry.clone())
            .expect("the text and tower keys are disjoint");
    }
    let mut config = vl_fixture_config();
    let mut vision_config = vision.config;
    vision_config["tokens_per_second"] = 2.into();
    config["vision_config"] = vision_config;
    config["vision_start_token_id"] = FIXTURE_VISION_START.into();
    config["image_token_id"] = FIXTURE_IMAGE.into();
    config["video_token_id"] = FIXTURE_VIDEO.into();
    Fixture {
        config,
        generation: None,
        preprocessor: Some(serde_json::json!({
            "do_resize": false,
            "min_pixels": 1,
            "max_pixels": 4096,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "merge_size": 2,
        })),
        store: store.build(),
    }
}
