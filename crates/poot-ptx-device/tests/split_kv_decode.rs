//! POOT-1113 on PTX (POOT-1124): the split-KV decode attention through the executor contract.
//!
//! One fixture serves every backend: [`poot_executor_parity::attention`] holds the low-head live decode
//! (2 query rows over a 1024-key cache of one key/value head), its live lengths and its tolerance, and
//! the wgpu, ROCm and Vulkan device rows call the same two helpers. The planner must pick the split plan
//! on the device's own caps; a device that plans the streaming schedule fails the row with the planned
//! launch counts rather than passing on the wrong kernel.

use poot_executor::{Device, Engine, Executor};
use poot_ptx_device::PtxDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;

/// The split-KV decode stepped at live lengths 1024, 5, 400, 1, 1024 over one executable matches the CPU
/// oracle's evaluation of each length within `SPLIT_KV_DEVICE_TOLERANCE`. The scratch slot is stale from
/// the previous step at every step but the first (length 5 needs one share of the eight splits), so a
/// combine that read past the splits its row published reads the first step's partials.
///
/// Mutation: in `poot-kernelgen`'s `attention_combine_body`, loop to `splits` instead of the published
/// count; the length-5, length-400 and length-1 steps go red. Dropping one split's partial in the combine
/// (`count` starting at 1) goes red on every step.
#[test]
fn split_kv_decode_matches_the_oracle_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_matches_the_oracle(
        exec.as_mut(),
        target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1549 row 14: the grouped-query decode of the Qwen3.8-27B attention shape (`n_rep = 6`, `dk = dv = 256`) and
/// of the qwen2.5 shape (`n_rep = 7`, `dk = 64`), an `f32` attention over a 512-key cache stepped at live lengths
/// 512, 77 and 1, matches the CPU oracle's evaluation of each length within `SPLIT_KV_DEVICE_TOLERANCE` on every query
/// head of every group.
/// Mutation: in `emit_heads` (`poot-kernelgen`'s `attention/clustered.rs`), load the query row at
/// `row - r * lq` (every head of a group reads the group's first head's query); the `n_rep = 6` case goes red
/// against the oracle (worst error 0.038 on ROCm).
#[test]
fn gqa_decode_matches_the_oracle_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_gqa_decode_matches_the_oracle(exec.as_mut(), target)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The split-KV decode stepped through its live lengths twice over one entry: the second pass replays
/// the captured two-launch plan as a CUDA graph, and every step's output equals the first pass's bit for
/// bit (the first pass's first step is the recording step's own execution).
///
/// This row guards pass-to-pass consistency of the captured plan, not the kernel: a fault that is the same on
/// every pass (the dropped-split mutations of the row above) leaves it green, and the row above is the one that
/// goes red for those.
///
/// Mutation: in `PtxDevice::replay`, count each recording's replays and launch nothing past the fifth (the first
/// pass's launches); the second pass differs from the first at the length-5 step ("split-KV replay of live
/// length 5 is not bit-identical to the first pass"). The count is per recording, so another row's replays in
/// the same process cannot consume it.
#[test]
fn split_kv_decode_replay_equals_the_recording_step_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_replays_bit_identically(
        exec.as_mut(),
        target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A paged decode attention reads the K and V pools in place through the `[B, Lk]` read map: the plan holds one
/// attention over the pools (no gather, no transpose), and two steps with different scattered maps over the
/// same pools match the CPU oracle's evaluation of the gathered views, the second as a pure replay.
///
/// Mutation: in `emit_key_addresses` (`poot-kernelgen`'s `attention/clustered.rs`), address a paged key by the position instead of the slot it
/// names (`read[b * lk + t]` becomes `t` in `KeyRows::Paged`); both steps go red against the oracle.
#[test]
fn paged_attention_reads_the_pools_in_place_and_matches_the_oracle_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_paged_attention_matches_the_oracle(
        exec.as_mut(),
        target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

/// POOT-1400: the split-KV decode over the same live prefix of a 256-key and of a 4096-key cache gives
/// bit-identical outputs, though the two plan different grids: the live length alone partitions the keys. The
/// keys past the length are NaN in both caches.
///
/// Mutation: in `emit_share` (`poot-kernelgen`'s `attention/clustered.rs`), cut the shares from the capacity (`per = ceil(lk / splits)`,
/// every split published); the 129-key step differs in bits between the two capacities.
#[test]
fn split_kv_decode_is_capacity_independent_on_ptx() {
    let Some(device) = open_or_skip(DeviceBackend::Ptx, PtxDevice::new()) else {
        return;
    };
    let target = device.target();
    let mut exec: Box<dyn Executor> = Box::new(Engine::new(device));
    poot_executor_parity::attention::assert_split_kv_decode_is_capacity_independent(
        exec.as_mut(),
        target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
