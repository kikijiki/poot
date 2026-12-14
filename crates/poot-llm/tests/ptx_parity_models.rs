//! The traced-model rows of the PTX parity table (Card 557 SC-004): thin callers into
//! `poot_model_rows::parity_fixtures`. The model-free table is `poot-ptx-device/tests/parity.rs`.

use poot_eval::test_support::weight_map_oracle::oracle_for;
use poot_executor::{Device, Engine};
use poot_model_rows::parity_fixtures;
use poot_ptx_device::PtxDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

#[test]
fn parity_table_matches_the_oracle_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    parity_fixtures::assert_qwen2_parity_table(&mut engine, target, |f, run| {
        run(&mut oracle_for(&f.graph, &f.store));
    });
}

#[test]
fn softcapped_qwen2_matches_the_oracle_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut engine = Engine::new(device);
    parity_fixtures::assert_softcapped_qwen2_parity(&mut engine, target, |f, run| {
        run(&mut oracle_for(&f.graph, &f.store));
    });
}
