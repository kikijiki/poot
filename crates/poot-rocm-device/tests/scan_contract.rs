//! The scan contract rows on ROCm: `poot_executor_parity::scan`.

use poot_executor::{Device, Engine, Executor};
use poot_executor_parity::scan::{check_delta_rule_cases, check_long_scans, check_ssd_cases};
use poot_graph_plan::Target;
use poot_rocm_device::device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

fn open() -> Option<(Box<dyn Executor>, Target)> {
    let device = open_or_skip(DeviceBackend::Rocm, RocmDevice::new())?;
    let target = device.target();
    Some((Box::new(Engine::new(device)), target))
}

#[test]
fn delta_rule_scan_matches_the_oracle_on_rocm() {
    let Some((mut exec, target)) = open() else {
        return;
    };
    check_delta_rule_cases(&mut *exec, target);
}

#[test]
fn ssd_scan_matches_the_oracle_on_rocm() {
    let Some((mut exec, target)) = open() else {
        return;
    };
    check_ssd_cases(&mut *exec, target);
}

#[test]
fn long_scan_agrees_with_the_oracle_and_with_stepped_pieces_on_rocm() {
    let Some((mut exec, target)) = open() else {
        return;
    };
    check_long_scans(&mut *exec, target);
}
