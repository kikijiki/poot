//! The traced-model rows of the wgpu parity table (SC-002): thin callers into
//! `poot_model_rows::parity_fixtures`. The model-free table is `poot-wgpu-device`'s `src/tests/parity.rs`.

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine};
use poot_model_rows::parity_fixtures;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_wgpu_device::WgpuDevice;

#[test]
fn parity_table_matches_the_oracle_on_wgpu() {
    let Some(device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    parity_fixtures::assert_qwen2_parity_table(&mut engine, target, |f, run| {
        run(&mut oracle_for(&f.graph, &f.store));
    });
}

#[test]
fn softcapped_qwen2_matches_the_oracle_on_wgpu() {
    let Some(device) = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    parity_fixtures::assert_softcapped_qwen2_parity(&mut engine, target, |f, run| {
        run(&mut oracle_for(&f.graph, &f.store));
    });
}
