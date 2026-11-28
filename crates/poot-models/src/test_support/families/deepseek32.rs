//! The synthetic checkpoint fixtures of `architectures/deepseek32.rs`.

use super::deepseek2::hf_shapes;
use crate::registry::Fixture;

/// The fixture's config: the V3 fixture plus an indexer of 2 heads of 16 dims keeping 3 positions
/// (fewer than the longest prompt the rows trace, so the selection drops positions).
pub(crate) fn fixture_config() -> serde_json::Value {
    let mut config = super::deepseek3::fixture_config();
    config["model_type"] = serde_json::json!("deepseek_v32");
    config["index_n_heads"] = serde_json::json!(2);
    config["index_head_dim"] = serde_json::json!(16);
    config["index_topk"] = serde_json::json!(3);
    config
}

pub(crate) fn fixture() -> Fixture {
    let config = fixture_config();
    let shapes = hf_shapes(&config, true, true);
    Fixture::bf16(config, shapes)
}
