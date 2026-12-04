//! `calibrate-launch` on the NVIDIA PTX device (see `poot_performance_bank::calibrate`); run it through
//! `scripts/calibrate-launch ptx`, which holds the GPU lock and runs one process per measurement. On a machine with no
//! NVIDIA GPU, `scripts/ptx-pod-lane --calibrate` runs it on a RunPod pod.

use poot_performance_bank::calibrate;

fn main() -> std::process::ExitCode {
    let device = || poot_ptx_device::PtxDevice::new_with_device_timing().map_err(|e| e.to_string());
    match calibrate::run("ptx", device) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("calibrate_launch: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
