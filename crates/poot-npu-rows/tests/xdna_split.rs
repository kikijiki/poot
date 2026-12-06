//! POOT-1282: the width split over AMD XDNA2 (`/dev/accel/accel0`, wide) and AMD ROCm (`gfx1151`, narrow),
//! producing tokens on Qwen2.5-0.5B-Instruct (its BF16 safetensors checkpoint) over contiguous BF16 KV with
//! a planned host-staged handoff.
//!
//! The prompts are 193 tokens and XDNA2 is configured for steps of 64 and 128 tokens. The wide device never
//! picks: XDNA2 runs the 128- and 64-token pieces, one staged handoff moves the 48 KV cache states from
//! XDNA2 to ROCm through host memory, and ROCm runs the prompt's last token (which picks the first new
//! token) and every one-token decode step. The tokens must equal the all-ROCm run's on both a prose prompt
//! and a counting prompt, and every element of ROCm's KV after the handoff must match the all-ROCm prefill's
//! KV head by head under the AIE tier-2 numerical contracts, with NaN or infinity failing.
//!
//! **Near ties.** Every token is ROCm's pick from its own logits over KV that XDNA2 computed under its
//! BF16 matrix-unit and AIE pointwise contracts, so a near tie could break either way. The token rows hold
//! exact tokens on their two pinned prompts and print ROCm's margin between its two largest logits at each
//! pick.
//!
//! ```text
//! POOT_MODELS_DIR=$HOME/models flock /tmp/poot-gpu.lock \
//!   nix develop .#npu -c cargo nextest run -p poot-npu-rows --features xdna --test xdna_split --test-threads=1 --no-capture
//! ```

#![cfg(feature = "xdna")]

mod common;

use std::cell::RefCell;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use common::{Counted, Seen};
use poot_executor::{Coordinator, CoordinatorDevice, Device, DeviceGroup, Engine, Executor};
use poot_graph_plan::multi_device::{DeviceId, Route};
use poot_llm::driver::placement::Placement;
use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, Driver, DriverOptions, GenerateRequest, Generation,
    HandoffStats, ModelHandle, Serving, WidthSplit, open_executor, open_split,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::model::KvDtype;
use poot_npu::{XdnaConfig, XdnaDevice};
use poot_rocm_device::device::RocmDevice;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::{fail_if_required, open_or_skip};
use poot_target::StepWidths;
use poot_tensor::float::bf16_to_f32;

/// Prompt length: a 128-token piece and a 64-token piece on XDNA2, and the last token on ROCm.
const PROMPT: usize = 193;
/// Generated tokens per request.
const NEW: usize = 32;
/// Contiguous cache capacity for SC-002 and SC-003.
const CAPACITY: usize = 256;
/// Largest prompt chunk width.
const CHUNK: usize = 128;
/// Minimum tokens per step that run on XDNA2 (`>= 2`; the wide device never picks).
const WIDE_FROM: usize = 2;
/// Qwen2.5-0.5B dimensions: 24 layers, 2 KV heads, head dim 64.
const LAYERS: usize = 24;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;

/// Tier-2 normwise tolerance of the handed-over BF16 KV cache, head by head over `0..PROMPT`:
/// `max |split - rocm| / max |rocm|` per head. Across 24 layers of AIE `vmac.f` (1-ULP non-RNE),
/// 2-ULP F32 add/sub, `exp`/`sqrt`, and BF16 KV rounding (1 ULP = `7.8125e-3`), this catches any
/// stale, zeroed, or shifted KV write while covering the declared AIE numerical contracts.
const KV_BOUND: f64 = 4.0e-2;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("nonzero")
}

fn widths() -> StepWidths {
    StepWidths::new([64, 128]).expect("powers of two")
}

fn options(capacity: usize) -> DriverOptions {
    DriverOptions {
        kv_dtype: Some(KvDtype::Bf16),
        ..DriverOptions::generation(nz(capacity), nz(CHUNK))
    }
}

fn stated_split() -> WidthSplit {
    WidthSplit {
        wide: BackendChoice::Xdna,
        wide_step_widths: widths(),
        wide_blob_cache: None,
        narrow: BackendChoice::Rocm,
        wide_from: nz(WIDE_FROM),
    }
}

fn check_toolchain() -> bool {
    let get = |name: &str| std::env::var(name).ok();
    for variable in ["POOT_AIE_LLC", "POOT_AIE_IRON"] {
        if get(variable).is_none() {
            let missing = format!("${variable} is unset (run under `nix develop .#npu`)");
            let reason = fail_if_required(DeviceBackend::Npu, get, missing);
            eprintln!("POOT-SKIP: NPU toolchain unavailable: {reason}");
            return false;
        }
    }
    true
}

fn open_stated(handle: &Arc<ModelHandle>, capacity: usize) -> Option<Driver<Serving>> {
    if !check_toolchain() {
        return None;
    }
    let split = stated_split();
    let (group, placement) = open_or_skip(DeviceBackend::Npu, open_split(&split))?;
    Some(
        Driver::placed(Arc::clone(handle), group, options(capacity), placement)
            .expect("the XDNA2+ROCm split opens")
            .serve(AdmittedKvLayout::Contiguous),
    )
}

fn xdna() -> Option<XdnaDevice> {
    if !check_toolchain() {
        return None;
    }
    let config = XdnaConfig {
        step_widths: widths(),
        ..XdnaConfig::default()
    };
    open_or_skip(DeviceBackend::Npu, XdnaDevice::open_with(config))
}

fn rocm() -> Option<RocmDevice> {
    open_or_skip(DeviceBackend::Rocm, RocmDevice::open(false, None))
}

fn counted_split(
    handle: &Arc<ModelHandle>,
    devices: (XdnaDevice, RocmDevice),
    seen: &Rc<RefCell<Seen>>,
    capacity: usize,
    keep: bool,
) -> Driver<Serving> {
    let (wide, narrow) = devices;
    let group: Box<dyn DeviceGroup> = Box::new(
        Coordinator::new(vec![
            CoordinatorDevice::new(DeviceId(0), Counted::new(wide, "xdna", seen, false)),
            CoordinatorDevice::new(DeviceId(1), Counted::new(narrow, "rocm", seen, keep)),
        ])
        .expect("the two devices form a coordinator"),
    );
    let placement = Placement::ByStepWidth {
        wide_from: nz(WIDE_FROM),
        wide: 0,
        narrow: 1,
    };
    Driver::placed(Arc::clone(handle), group, options(capacity), placement)
        .expect("the counted XDNA2+ROCm split opens")
        .serve(AdmittedKvLayout::Contiguous)
}

fn counted_whole(
    handle: &Arc<ModelHandle>,
    device: RocmDevice,
    seen: &Rc<RefCell<Seen>>,
    capacity: usize,
    keep: bool,
) -> Driver<Serving> {
    let executor: Box<dyn Executor> =
        Box::new(Engine::new(Counted::new(device, "rocm", seen, keep)));
    Driver::new(Arc::clone(handle), executor, options(capacity))
        .expect("the ROCm driver opens")
        .serve(AdmittedKvLayout::Contiguous)
}

fn generate(
    driver: &mut Driver<Serving>,
    prompt: &[u32],
    max_new: usize,
    sampler: Sampler,
) -> (Generation, Vec<Instant>) {
    let mut arrived = Vec::new();
    let generation = driver
        .generate(
            GenerateRequest {
                prompt: prompt.to_vec(),
                max_new,
                sampler,
                stops: Vec::new(),
                ignore_eos: true,
            },
            &mut |_: u32, _: &str| {
                arrived.push(Instant::now());
                GenerationControl::Continue(())
            },
        )
        .expect("the generation runs");
    (generation, arrived)
}

fn setup() -> Option<(File, RocmDevice, PathBuf, Arc<ModelHandle>)> {
    let path = common::bf16_checkpoint()?;
    let lock = common::xdna_lock();
    // ROCr on gfx1151 fails `hsa_init` with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` once an earlier
    // `RocmDevice` drops its refcount to zero via `hsa_shut_down`. Keep one bare `RocmDevice` alive
    // for the test process so sequential drivers (all-ROCm reference, `open_split`, `counted_split`)
    // release their own allocations while HSA stays initialized.
    let hsa_keepalive = rocm()?;
    let handle = common::load(&path);
    Some((lock, hsa_keepalive, path, handle))
}

fn expected_kv_bytes(capacity: usize) -> u64 {
    (2 * LAYERS * KV_HEADS * capacity * HEAD_DIM * 2) as u64
}

fn assert_staged_residency(driver: &Driver<Serving>, capacity: usize) {
    let report = driver.residency_report().expect("the homes are planned");
    println!("RECEIPT residency {report:?}");
    let kv_states: Vec<_> = report
        .states
        .iter()
        .filter(|state| state.name.starts_with("kv."))
        .collect();
    assert_eq!(kv_states.len(), 2 * LAYERS, "48 KV states across 24 layers");
    assert!(
        kv_states
            .iter()
            .all(|state| state.homes == 2 && state.staged_because.is_some()),
        "every KV state has two homes (staged): {report:?}"
    );
    assert!(
        report.shared.is_empty(),
        "no zero-copy shared home until POOT-1280: {report:?}"
    );
    assert_eq!(
        report.handoffs.len(),
        2,
        "both handoff directions prepared: {report:?}"
    );
    // Handoff carries all 48 KV states plus `sampler.history` (and ROCm's reverse handoff carries
    // ROCm's padded KV layout before XDNA2 slices it down).
    let min_kv_bytes = expected_kv_bytes(capacity);
    for handoff in &report.handoffs {
        assert_eq!(handoff.route, Route::HostStaged, "{handoff:?}");
        assert!(
            handoff.bytes_per_run >= min_kv_bytes,
            "handoff bytes {} below 48-state KV floor {min_kv_bytes}: {handoff:?}",
            handoff.bytes_per_run
        );
    }
    let wide_to_narrow = report
        .handoffs
        .iter()
        .find(|handoff| handoff.from == DeviceId(0) && handoff.to == DeviceId(1))
        .expect("XDNA2 -> ROCm handoff report");
    assert_eq!(
        driver.handoff_stats(),
        HandoffStats {
            runs: 1,
            rows: 1,
            blocks: 0,
            bytes: wide_to_narrow.bytes_per_run,
        }
    );
    assert!(
        driver.live_host_staging() > 0,
        "host-staged handoff holds host staging buffers"
    );
}

/// Run `prompt` on all-ROCm, then on the production `open_split` XDNA2+ROCm driver, asserting exact
/// greedy token match, staged residency, and one handoff run.
fn split_gives_the_all_rocm_tokens(handle: &Arc<ModelHandle>, prompt: &[u32]) -> Option<Vec<u32>> {
    let executor = open_or_skip(DeviceBackend::Rocm, open_executor(BackendChoice::Rocm))?;
    let mut whole = Driver::new(Arc::clone(handle), executor, options(CAPACITY))
        .expect("the ROCm driver opens")
        .serve(AdmittedKvLayout::Contiguous);
    assert_eq!(whole.kv_dtype(), KvDtype::Bf16, "BF16 KV cache");
    let reference = generate(&mut whole, prompt, NEW, Sampler::greedy())
        .0
        .tokens;
    let measured = generate(&mut whole, prompt, NEW, Sampler::greedy().with_logprobs(2)).0;
    assert_eq!(measured.tokens, reference, "the logprobs head picks alike");
    let margins: Vec<f32> = measured
        .logprobs
        .iter()
        .map(|record| record.top[0].1 - record.top[1].1)
        .collect();
    println!(
        "RECEIPT ROCm margins (top-1 minus top-2 logit) at each pick: first {:.4}, least {:.4}; {margins:.4?}",
        margins[0],
        margins.iter().copied().fold(f32::INFINITY, f32::min)
    );
    println!(
        "RECEIPT reference tokens {reference:?}: {:?} after {:?}",
        handle.text().decode(&reference).expect("the tokens decode"),
        handle
            .text()
            .decode(&prompt[PROMPT - 24..])
            .expect("the prompt's end decodes")
    );
    drop(whole);

    let mut opened = open_stated(handle, CAPACITY)?;
    let tokens = generate(&mut opened, prompt, NEW, Sampler::greedy())
        .0
        .tokens;
    assert_eq!(
        tokens, reference,
        "the XDNA2+ROCm split's tokens against the all-ROCm run's"
    );
    assert_staged_residency(&opened, CAPACITY);
    Some(reference)
}

/// SC-002 (prose): `open_split` over XDNA2 and ROCm with `Placement::ByStepWidth`, Qwen2.5-0.5B BF16,
/// greedy, a two-chunk prompt (128 + 64 on XDNA2, last token on ROCm) and 32 new tokens produces exactly
/// the all-ROCm tokens. Device counters prove: 2 wide prompt steps on XDNA2, 1 staged handoff entry
/// (1 XDNA2 gather replay + 1 ROCm scatter replay), and `NEW` (32) one-token steps on ROCm.
///
/// Mutation: scatter the handoff into the next row / drop the write (`HandoffRows::new` emits
/// `ForwardSlotMap::PADDING` or writes the wrong row in `crates/poot-llm/src/driver/residency.rs`);
/// ROCm decodes over zeroed KV, the tokens differ, and the row goes red.
#[test]
fn the_split_over_xdna2_and_rocm_gives_the_all_rocm_runs_tokens() {
    let Some((_lock, _hsa_keepalive, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);
    let Some(reference) = split_gives_the_all_rocm_tokens(&handle, &prompt) else {
        return;
    };

    let Some(devices) = xdna().zip(rocm()) else {
        return;
    };
    println!(
        "RECEIPT devices {:?}; {:?}",
        devices.0.identity(),
        devices.1.identity()
    );
    let seen = Rc::new(RefCell::new(Seen::default()));
    let mut counted = counted_split(&handle, devices, &seen, CAPACITY, false);
    let tokens = generate(&mut counted, &prompt, NEW, Sampler::greedy())
        .0
        .tokens;
    assert_eq!(tokens, reference, "the counted split's tokens");
    assert_staged_residency(&counted, CAPACITY);

    let seen = seen.borrow();
    // XDNA2: 2 prompt chunks (128, 64) + 1 handoff gather stage = 3 replays.
    // ROCm: 1 handoff scatter stage + NEW (32) one-token steps (last prompt token + 31 decodes) = 33 replays.
    assert_eq!(
        (seen.replays("xdna"), seen.replays("rocm")),
        (3, NEW + 1),
        "replays by device (2 prompt + 1 handoff on XDNA2, 1 handoff + {NEW} narrow steps on ROCm)"
    );
    // Handoff wall time: from the 3rd XDNA2 replay (handoff gather start) to the 1st ROCm synchronize
    // (handoff scatter completion).
    let handoff_start = seen
        .events
        .iter()
        .filter(|&&(d, what, _)| d == "xdna" && what == "replay")
        .nth(2)
        .map(|&(_, _, when)| when)
        .expect("handoff gather replay");
    let handoff_end = seen
        .events
        .iter()
        .find(|&&(d, what, _)| d == "rocm" && what == "synchronized")
        .map(|&(_, _, when)| when)
        .expect("handoff scatter synchronized");
    let report = counted.residency_report().expect("residency report");
    println!(
        "RECEIPT handoff entry (XDNA2->ROCm, cap {CAPACITY}): wall {:?}, bytes={}, route_cost_seconds={:?}",
        handoff_end.saturating_duration_since(handoff_start),
        report.handoffs[0].bytes_per_run,
        report.handoffs[0].seconds_per_run
    );
}

/// SC-002 (counting): a prompt (`1, 2, 3, ...`) whose continuation depends on exact KV row positions
/// produces the all-ROCm tokens identically through `open_split`, with one handoff run.
///
/// Mutation: same as SC-002 (corrupt the handoff scatter write or shift XDNA2 KV update position); red.
#[test]
fn the_split_over_xdna2_and_rocm_gives_the_all_rocm_runs_tokens_after_a_counting_prompt() {
    let Some((_lock, _hsa_keepalive, _, handle)) = setup() else {
        return;
    };
    let prompt = common::counting_prompt(&handle, PROMPT);
    split_gives_the_all_rocm_tokens(&handle, &prompt);
}

/// Decode one BF16 KV state's `0..PROMPT` positions to F32, head by head (`[1, KV_HEADS, stored_cap, HEAD_DIM]`,
/// where `stored_cap >= CAPACITY` accounts for any backend positional-axis padding such as ROCm's).
fn prompt_positions_bf16(bytes: &[u8]) -> Vec<Vec<f32>> {
    let words: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&word| bf16_to_f32(u16::from_le_bytes(word)))
        .collect();
    let stored_cap = words.len() / (KV_HEADS * HEAD_DIM);
    assert!(
        stored_cap >= CAPACITY && stored_cap * KV_HEADS * HEAD_DIM == words.len(),
        "unexpected BF16 KV state word count {}",
        words.len()
    );
    (0..KV_HEADS)
        .map(|head| {
            let from = head * stored_cap * HEAD_DIM;
            words[from..from + PROMPT * HEAD_DIM].to_vec()
        })
        .collect()
}

/// SC-003: after the staged handoff from XDNA2 to ROCm, every element of ROCm's 48 KV states over the
/// prompt positions matches the all-ROCm prefill's KV at tier 2 (head by head, bound `KV_BOUND`), with
/// NaN or infinity failing.
///
/// Mutation: same as SC-002 (scatter the handoff into the wrong row / drop the write); ROCm's KV stays
/// zeroed and fails normwise parity.
#[test]
fn rocm_reads_the_xdna2_prefills_kv_after_the_staged_handoff() {
    let Some((_lock, _hsa_keepalive, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);

    let Some(device) = rocm() else {
        return;
    };
    let whole_seen = Rc::new(RefCell::new(Seen::default()));
    let mut whole = counted_whole(&handle, device, &whole_seen, CAPACITY, true);
    assert_eq!(whole.kv_dtype(), KvDtype::Bf16, "the row reads BF16 states");
    generate(&mut whole, &prompt, 2, Sampler::greedy());
    drop(whole);

    let Some(devices) = xdna().zip(rocm()) else {
        return;
    };
    let split_seen = Rc::new(RefCell::new(Seen::default()));
    let mut split = counted_split(&handle, devices, &split_seen, CAPACITY, true);
    generate(&mut split, &prompt, 2, Sampler::greedy());
    assert_staged_residency(&split, CAPACITY);

    let min_bytes = KV_HEADS * CAPACITY * HEAD_DIM * 2;
    let caches = |seen: &Rc<RefCell<Seen>>| -> Vec<(String, Vec<u8>)> {
        seen.borrow()
            .states
            .iter()
            .filter(|(name, state)| name.starts_with("kv.") && state.len() >= min_bytes)
            .map(|(name, state)| (name.clone(), state.clone()))
            .collect()
    };
    let (want, got) = (caches(&whole_seen), caches(&split_seen));
    assert_eq!(want.len(), 2 * LAYERS, "a K and a V cache per layer");
    assert_eq!(got.len(), want.len());
    let mut worst = (0.0f64, String::new());
    for ((name, want), (other, got)) in want.iter().zip(&got) {
        assert_eq!(name, other);
        assert_eq!(want.len(), got.len(), "{name}: stored KV byte size differs");
        let heads = prompt_positions_bf16(want)
            .into_iter()
            .zip(prompt_positions_bf16(got));
        for (head, (want, got)) in heads.enumerate() {
            let scale = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            assert!(
                scale > 0.0,
                "{name} head {head}: the reference cache is empty"
            );
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    w.is_finite() && g.is_finite(),
                    "{name} head {head}: element {i} is {g} where the all-ROCm prefill holds {w}"
                );
            }
            let error = poot_test_util::check_close_normwise(&got, &want, KV_BOUND as f32)
                .unwrap_or_else(|far| panic!("{name} head {head}: {far} exceeds {KV_BOUND}"));
            let error = f64::from(error);
            if error > worst.0 {
                worst = (error, format!("{name} head {head}"));
            }
        }
    }
    println!(
        "RECEIPT SC-003 worst handed-over KV error {:.3e} ({}) over {} states, head by head (bound {KV_BOUND})",
        worst.0,
        worst.1,
        want.len()
    );
}

/// Recorded, not acceptance: unprofiled wall-clock cold and warm TTFT at 129 (1x128 XDNA2 + 1 ROCm),
/// 513 (4x128 XDNA2 + 1 ROCm), and 1025 (8x128 XDNA2 + 1 ROCm) prompt tokens in a 1088-position BF16
/// cache, comparing the XDNA2+ROCm width split against all-ROCm batched 128-token prefill, plus handoff
/// entry wall time and bytes vs `RouteCost`. Every request asserts exact token equality with all-ROCm.
/// Run in release under `/tmp/poot-gpu.lock` via `just test-xdna-ttft`.
#[test]
#[ignore = "a time-to-first-token receipt at 1088 positions: run in release under /tmp/poot-gpu.lock (just test-xdna-ttft)"]
fn the_xdna_splits_time_to_first_token_is_recorded_beside_the_all_rocm_runs() {
    const LONG_CAPACITY: usize = 1088;
    const ROCM_REQUESTS: usize = 4;
    // Request 0 measures first-request (cold entry preparation + run), request 1 measures warm replay.
    const SPLIT_REQUESTS: usize = 2;
    let Some((_lock, _hsa_keepalive, _, handle)) = setup() else {
        return;
    };
    for tokens in [129, 513, 1025] {
        let prompt = common::prompt(&handle, tokens);
        let Some(device) = rocm() else {
            return;
        };
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut whole = counted_whole(&handle, device, &seen, LONG_CAPACITY, false);
        let mut reference = Vec::new();
        for request in 0..ROCM_REQUESTS {
            let started = Instant::now();
            let (generation, at) = generate(&mut whole, &prompt, 3, Sampler::greedy());
            reference = generation.tokens;
            println!(
                "RECEIPT rocm prompt {tokens} request {request}: TTFT {:?}, second token +{:?}, third +{:?}",
                at[0] - started,
                at[1] - at[0],
                at[2] - at[1]
            );
        }
        drop(whole);

        let Some(devices) = xdna().zip(rocm()) else {
            return;
        };
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut split = counted_split(&handle, devices, &seen, LONG_CAPACITY, false);
        let opened = Instant::now();
        let mut entries = 0;
        split.observe_prepared_entries(move || {
            entries += 1;
            println!(
                "RECEIPT xdna-split prompt {tokens}: entry {entries} prepared at +{:?}",
                opened.elapsed()
            );
        });
        let expected_pieces = tokens / CHUNK;
        for request in 0..SPLIT_REQUESTS {
            let events_before = seen.borrow().events.len();
            let xdna_before = seen.borrow().replays("xdna");
            let handoffs_before = split.handoff_stats().runs;
            let started = Instant::now();
            let (generation, at) = generate(&mut split, &prompt, 3, Sampler::greedy());
            let handoffs_after = split.handoff_stats();
            assert_eq!(
                handoffs_after.runs - handoffs_before,
                1,
                "prompt {tokens} request {request}: one handoff per request"
            );
            assert_eq!(
                seen.borrow().replays("xdna") - xdna_before,
                expected_pieces + 1,
                "prompt {tokens} request {request}: {expected_pieces} prompt chunks + 1 handoff gather on XDNA2"
            );
            let req_events = &seen.borrow().events[events_before..];
            let handoff_start = req_events
                .iter()
                .filter(|&&(d, what, _)| d == "xdna" && what == "replay")
                .nth(expected_pieces)
                .map(|&(_, _, when)| when)
                .expect("handoff gather replay");
            let handoff_end = req_events
                .iter()
                .find(|&&(d, what, _)| d == "rocm" && what == "synchronized")
                .map(|&(_, _, when)| when)
                .expect("handoff scatter synchronized");
            let report = split.residency_report().expect("residency report");
            println!(
                "RECEIPT xdna-split prompt {tokens} request {request}: TTFT {:?}, handoff {:?} ({} bytes, route_cost {:?}), \
                 rocm pick after handoff {:?}, second token +{:?}, third +{:?}; tokens {:?} all-ROCm {reference:?}",
                at[0] - started,
                handoff_end.saturating_duration_since(handoff_start),
                report.handoffs[0].bytes_per_run,
                report.handoffs[0].seconds_per_run,
                at[0].saturating_duration_since(handoff_end),
                at[1] - at[0],
                at[2] - at[1],
                generation.tokens
            );
            assert_eq!(
                generation.tokens, reference,
                "prompt {tokens} request {request}: the split's tokens against the all-ROCm run's"
            );
        }
    }
}
