//! POOT-1038 acceptance on ROCm, kept as the standing proof that a routed-expert prefill needs no guard: the
//! qwen4exp routed-expert prefill compiles through the full pipeline and completes on the live device, with
//! the CPU oracle's logits. The backend-parameterized body lives in
//! `poot_model_rows::routed_prefill_unguarded`.

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_executor::{Device, Engine};
use poot_model_rows::routed_prefill_unguarded::assert_routed_prefill_unguarded;
use poot_rocm_device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

/// The prefill runs every pass and plans tiled contractions (the router's among them), completes within the
/// deadline and matches the CPU oracle.
#[test]
fn routed_prefill_unguarded_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    assert_routed_prefill_unguarded(&mut engine, target, "rocm", &eval_mapped);
}
