//! The scan schedule regimes on wgpu: `poot_executor_parity::scan_schedule`.

use poot_executor::{Device, Engine, Executor};
use poot_executor_parity::scan_schedule::check_schedule_regimes;
use poot_graph_plan::Target;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_wgpu_device::device::WgpuDevice;

fn open() -> Option<(Box<dyn Executor>, Target)> {
    let device = open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())?;
    let target = device.target();
    Some((Box::new(Engine::new(device)), target))
}

#[test]
fn scan_schedules_match_the_oracle_in_every_regime_on_wgpu() {
    let Some((mut exec, target)) = open() else {
        return;
    };
    check_schedule_regimes(&mut *exec, target);
}
