//! POOT-135: live ROCm device execution of Mixtral-shaped routed-expert MoE graphs with packed
//! `Q4_K` and `Q5_K` expert weights against the independent dequant oracle (`poot-eval` and
//! `poot-quant`'s `PackedPayload::decode_row` f64 reference), including real top-k router
//! selection (repeated experts and zero-token experts), repeat dispatch across varying inputs on
//! one compiled plan, and wrong-expert / wrong-scale mutation checks.

use poot_executor::{Device, Engine, Executor};
use poot_executor_parity::mixtral_kquant::{
    MixtralKquantReport, assert_mixtral_kquant_decode_parity, assert_mixtral_kquant_prefill_parity,
};
use poot_quant::WeightFormat;
use poot_rocm_device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

fn log_report(label: &str, report: MixtralKquantReport) {
    eprintln!(
        "{label}: eval_max_abs={:.3e} eval_max_rel={:.3e} f64_max_abs={:.3e} f64_max_rel={:.3e}",
        report.max_abs_err, report.max_rel_err, report.max_f64_abs_err, report.max_f64_rel_err
    );
}

#[test]
fn mixtral_q4_k_decode_matches_dequant_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let report = assert_mixtral_kquant_decode_parity(exec.as_mut(), target, WeightFormat::Q4_K);
    log_report("rocm mixtral Q4_K decode", report);
}

#[test]
fn mixtral_q4_k_prefill_matches_dequant_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let report = assert_mixtral_kquant_prefill_parity(exec.as_mut(), target, WeightFormat::Q4_K);
    log_report("rocm mixtral Q4_K prefill", report);
}

#[test]
fn mixtral_q5_k_decode_matches_dequant_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let report = assert_mixtral_kquant_decode_parity(exec.as_mut(), target, WeightFormat::Q5_K);
    log_report("rocm mixtral Q5_K decode", report);
}

#[test]
fn mixtral_q5_k_prefill_matches_dequant_oracle_on_rocm() {
    let Some(device) = open_or_skip(DeviceBackend::Rocm, RocmDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    let report = assert_mixtral_kquant_prefill_parity(exec.as_mut(), target, WeightFormat::Q5_K);
    log_report("rocm mixtral Q5_K prefill", report);
}
