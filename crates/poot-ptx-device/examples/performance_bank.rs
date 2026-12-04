//! The performance bank's NVIDIA PTX runner: measures one case of `benchmarks/performance-bank/cases.json`
//! through the executor contract on this backend and writes the raw receipt. The measurement, the
//! fixtures and the reference are shared in `poot_performance_bank::runner`; this file only opens the
//! two devices (one without device timing for wall time, one with it for device time). Run it through `python3 benchmarks/harness/performance_bank.py record`, which names the device and
//! driver, completes the receipt's identity from the case definition and hashes the binary.
//!
//! Needs real NVIDIA PTX hardware: without it the run fails and no receipt is written (a missing receipt is
//! missing coverage, never a skipped pass).

use poot_performance_bank::runner;

fn main() -> std::process::ExitCode {
    // Wall time is measured on a device without timestamps and device time on one with them: the
    // per-dispatch timestamp work must not land in the wall numbers.
    let devices = (
        poot_ptx_device::PtxDevice::new(),
        poot_ptx_device::PtxDevice::new_with_device_timing(),
    );
    let (wall_device, timed_device) = match devices {
        (Ok(wall), Ok(timed)) => (wall, timed),
        (Err(error), _) | (_, Err(error)) => {
            eprintln!("performance_bank: no NVIDIA PTX device ({error}); nothing was measured");
            return std::process::ExitCode::FAILURE;
        }
    };
    let hardware = runner::Hardware {
        device: std::env::var("POOT_BANK_DEVICE").ok(),
        driver: std::env::var("POOT_BANK_DRIVER").ok(),
    };
    match runner::run("ptx", hardware, wall_device, timed_device) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("performance_bank: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
