//! The scan contract rows on ROCm: `poot_executor_parity::scan`.

use poot_executor::{Device, Engine, Executor};
use poot_executor_parity::scan::{
    check_delta_rule_cases, check_delta_rule_chunked_sc001, check_long_scans, check_ssd_cases,
};
use poot_graph_plan::Target;
use poot_rocm_device::RocmDevice;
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

/// POOT-1761 SC-001 (ROCm): chunkwise `C = 64` UT/WY `FragmentTiled` `OpKind::Scan(DeltaRule)`
/// prefill at `L in {64, 100, 512, 1024, 2048}` (`D = 128, H_k = 16, H_v = 48` and small dims)
/// matches token-by-token `delta_rule_step` and streaming `ScanKernel::DeltaRule` within `1e-4`.
#[test]
fn chunkwise_delta_rule_scan_matches_reference_on_rocm() {
    let Some((mut exec, target)) = open() else {
        return;
    };
    check_delta_rule_chunked_sc001(&mut *exec, target);
}
