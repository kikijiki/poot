//! `calibrate-launch` on the wgpu device (see `poot_performance_bank::calibrate`); run it through
//! `scripts/calibrate-launch wgpu`, which holds the GPU lock and runs one process per shape.

use poot_performance_bank::calibrate;

fn main() -> std::process::ExitCode {
    let device = || {
        poot_wgpu_device::device::WgpuDevice::new_with_device_timing(
            std::num::NonZeroUsize::new(64).expect("nonzero"),
        )
        .map_err(|e| e.to_string())
    };
    match calibrate::run("wgpu", device) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("calibrate_launch: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
