//! POOT-1710 and POOT-1711: the width split over the Intel NPU (wide) and the Intel Arc iGPU over wgpu
//! (narrow), producing tokens on Qwen2.5-0.5B-Instruct (its F16 GGUF) over contiguous KV, and its row buckets
//! over the paged pool a server prepares.
//!
//! The prompts are 193 tokens and the NPU is configured for steps of 64 and 128 tokens. The NPU never picks:
//! it runs the pieces of 128 and 64, and the iGPU the prompt's last token, which picks the first token, and every
//! decode step. The two devices share each state's one allocation, which the NPU exports and the iGPU imports
//! (POOT-1279), so no handoff runs. The tokens must be the all-iGPU run's exactly, on a prose prompt and on a
//! counting one, and the KV the iGPU reads after the NPU's prefill must be the all-iGPU prefill's within tier 2,
//! head by head.
//!
//! **Near ties.** Every token is the iGPU's pick from its own logits, over KV the NPU computed in FP16, so it can
//! differ from the all-iGPU run's where the two largest logits are closer than that error moves them. The token
//! rows hold exact tokens on their two pinned prompts, with no tie rule, and print the iGPU's margin between its
//! two largest logits at each pick; a third row prints the two runs' logprobs at the first pick.
//!
//! The rows need the NPU, a wgpu adapter and the checkpoint, and a box without them fails them in the lane.
//!
//! ```text
//! POOT_MODELS_DIR=$HOME/models nix develop .#npu-intel -c cargo nextest run -p poot-npu-rows --features vpu --test vpu_split --test-threads=1 --no-capture
//! ```

#![cfg(feature = "vpu")]

mod common;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::num::NonZeroUsize;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use common::{Counted, Seen};
use poot_executor::{Coordinator, CoordinatorDevice, Device, DeviceGroup, Engine, Executor};
use poot_graph_plan::multi_device::DeviceId;
use poot_graph_plan::staged::StagedCompileError;
use poot_graph_plan::test_support::compile_single;
use poot_graph_plan::{
    CompileError, CompileLimits, CompileOptions, PlanError, Target, WeightFormats,
    bind_packed_weights,
};
use poot_llm::driver::placement::Placement;
use poot_llm::driver::{
    AdapterRef, Admission, AdmittedKvLayout, BackendChoice, Driver, DriverOptions, EntrySuffix,
    GenerateRequest, Generation, HandoffStats, ModelHandle, PoolShape, RowWork, SeqRequest,
    Serving, ServingShapes, StepRow, Unprepared, Warm, WidthSplit, open_executor, open_split,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::model::{KV_BLOCK, KvDtype, KvLayout, StepShape, StepSpec};
use poot_npu::{VpuConfig, VpuDevice};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_target::StepWidths;
use poot_tensor::float::f16_to_f32;
use poot_wgpu_device::device::WgpuDevice;

/// The prompt's tokens: a piece of 128 and one of 64 on the NPU, and the last on the iGPU.
const PROMPT: usize = 193;
/// The tokens generated.
const NEW: usize = 32;
/// Cache positions.
const CAPACITY: usize = 256;
/// The prompt's largest piece.
const CHUNK: usize = 128;
/// The fewest tokens of a step the NPU runs: every prompt piece before the last token, no one-token step.
const WIDE_FROM: usize = 2;
/// Qwen2.5-0.5B: layers, key/value heads and the head width.
const LAYERS: usize = 24;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;

/// The tier 2 tolerance of the handed-over KV: `max |split - igpu| / max |igpu|` over one head's prompt
/// positions of one state. The bound is that of the whole-step row (`vpu_qwen_prompt`), which holds the NPU's KV
/// to the F32 oracle with one scale per state. Here each head has its own: one cache of this model carries an
/// activation in one head some thirty times the other's, behind which the whole other head could arrive as zeros.
const KV_BOUND: f64 = 4.0e-2;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("nonzero")
}

fn widths() -> StepWidths {
    StepWidths::new([64, 128]).expect("powers of two")
}

fn options(capacity: usize) -> DriverOptions {
    DriverOptions::generation(nz(capacity), nz(CHUNK))
}

/// A fresh blob cache directory, removed first: a row's vendor compiles are its own.
fn fresh_cache(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("poot-vpu-split-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A [`fresh_cache`] that is removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        Self(fresh_cache(name))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The width split as the binary states it, the NPU keeping its compiled graphs under `blob_cache`.
fn stated_split(blob_cache: &Path) -> WidthSplit {
    WidthSplit {
        wide: BackendChoice::Vpu,
        wide_step_widths: widths(),
        wide_blob_cache: Some(blob_cache.to_owned()),
        narrow: BackendChoice::Wgpu,
        wide_from: nz(WIDE_FROM),
    }
}

/// A driver over [`stated_split`] as the production opener makes it, or `None` (a printed SKIP) without the
/// devices.
fn open_stated(
    handle: &Arc<ModelHandle>,
    blob_cache: &Path,
    capacity: usize,
) -> Option<Driver<Serving>> {
    let split = stated_split(blob_cache);
    let (group, placement) = open_or_skip(DeviceBackend::IntelNpu, open_split(&split))?;
    Some(
        Driver::placed(Arc::clone(handle), group, options(capacity), placement)
            .expect("the split opens")
            .serve(AdmittedKvLayout::Contiguous),
    )
}

fn npu(cache: PathBuf) -> Option<VpuDevice> {
    npu_of(widths(), cache)
}

/// The NPU configured for steps of `widths`.
fn npu_of(widths: StepWidths, cache: PathBuf) -> Option<VpuDevice> {
    let config = VpuConfig {
        run_timeout: Duration::from_secs(120),
        cache_dir: Some(cache),
        step_widths: widths,
    };
    open_or_skip(DeviceBackend::IntelNpu, VpuDevice::open_with(config))
}

fn igpu() -> Option<WgpuDevice> {
    open_or_skip(DeviceBackend::Wgpu, WgpuDevice::new())
}

/// The split's coordinator over the two devices, each logging into `seen`, the iGPU keeping its states when
/// `keep` says so: what `open_split` assembles, with the devices counted, serving contiguous KV.
fn counted_split(
    handle: &Arc<ModelHandle>,
    devices: (VpuDevice, WgpuDevice),
    seen: &Rc<RefCell<Seen>>,
    capacity: usize,
    keep: bool,
) -> Driver<Serving> {
    counted_placed(handle, devices, seen, capacity, keep).serve(AdmittedKvLayout::Contiguous)
}

/// [`counted_split`] before a KV layout is admitted.
fn counted_placed(
    handle: &Arc<ModelHandle>,
    devices: (VpuDevice, WgpuDevice),
    seen: &Rc<RefCell<Seen>>,
    capacity: usize,
    keep: bool,
) -> Driver<Unprepared> {
    let (wide, narrow) = devices;
    let group: Box<dyn DeviceGroup> = Box::new(
        Coordinator::new(vec![
            CoordinatorDevice::new(DeviceId(0), Counted::new(wide, "npu", seen, false)),
            CoordinatorDevice::new(DeviceId(1), Counted::new(narrow, "igpu", seen, keep)),
        ])
        .expect("the two devices form a coordinator"),
    );
    let placement = Placement::ByStepWidth {
        wide_from: nz(WIDE_FROM),
        wide: 0,
        narrow: 1,
    };
    Driver::placed(Arc::clone(handle), group, options(capacity), placement)
        .expect("the split opens")
}

/// The all-iGPU driver over the iGPU counted into `seen`.
fn counted_whole(
    handle: &Arc<ModelHandle>,
    device: WgpuDevice,
    seen: &Rc<RefCell<Seen>>,
    capacity: usize,
    keep: bool,
) -> Driver<Serving> {
    let executor: Box<dyn Executor> =
        Box::new(Engine::new(Counted::new(device, "igpu", seen, keep)));
    Driver::new(Arc::clone(handle), executor, options(capacity))
        .expect("the iGPU driver opens")
        .serve(AdmittedKvLayout::Contiguous)
}

/// One generation of `max_new` tokens past the end-of-sequence token, with the instant each token arrived.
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

/// The checkpoint under the NPU lock, or `None` (a printed SKIP).
fn setup() -> Option<(File, PathBuf, Arc<ModelHandle>)> {
    let path = common::checkpoint()?;
    let lock = common::lock();
    let handle = common::load(&path);
    Some((lock, path, handle))
}

/// `prompt` generated by the iGPU alone, and then by the split the production opener makes (the typed split, as
/// the binary states it), which must give exactly the same tokens over shared homes, with no handoff entry
/// prepared and nothing staged: the all-iGPU run's tokens, or `None` (a printed SKIP) without a device. Prints
/// the tokens and the iGPU's margin between its two largest logits at each pick.
fn split_gives_the_all_igpu_tokens(handle: &Arc<ModelHandle>, prompt: &[u32]) -> Option<Vec<u32>> {
    let executor = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu))?;
    let mut whole = Driver::new(Arc::clone(handle), executor, options(CAPACITY))
        .expect("the iGPU driver opens")
        .serve(AdmittedKvLayout::Contiguous);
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
        "RECEIPT iGPU margins (top-1 minus top-2 logit) at each pick: first {:.4}, least {:.4}; {margins:.4?}",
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

    let cache = Scratch::new("opened");
    let mut opened = open_stated(handle, &cache.0, CAPACITY)?;
    let tokens = generate(&mut opened, prompt, NEW, Sampler::greedy())
        .0
        .tokens;
    assert_eq!(
        tokens, reference,
        "the split's tokens against the all-iGPU run's"
    );
    let report = opened.residency_report().expect("the homes are planned");
    println!("RECEIPT residency {report:?}");
    assert!(
        report.states.iter().all(|state| state.homes == 1),
        "every state is one shared home: {report:?}"
    );
    assert!(
        report.handoffs.is_empty(),
        "no handoff entry is prepared: {report:?}"
    );
    assert!(
        !report.shared.is_empty()
            && report
                .shared
                .iter()
                .all(|exchange| exchange.seconds_per_exchange.is_some()),
        "both directions of the shared homes are costed: {report:?}"
    );
    assert_eq!(opened.handoff_stats(), HandoffStats::default());
    assert_eq!(
        opened.live_host_staging(),
        0,
        "nothing stages through the host"
    );
    Some(reference)
}

/// SC-001: the split gives exactly the all-iGPU run's tokens, through the production opener and over the same
/// devices counted: the NPU replays the two prompt pieces before the last token, the iGPU that token's step,
/// which picks the first token, and every decode step (POOT-1711), and no handoff entry runs or stages. The prompt is prose whose continuation copies a paragraph it holds, so its tokens say little
/// about where the cache's rows sit: the counting row does.
///
/// Mutations, each red: leave `DmaBuf` out of the imports `WgpuContext::memory_topology` declares (each state
/// is staged, a handoff entry is prepared and runs); make `WgpuDevice::import` copy the dma-buf into a buffer
/// of its own once (the iGPU decodes from an empty cache and the tokens differ).
#[test]
fn the_split_over_the_intel_npu_and_the_igpu_gives_the_all_igpu_runs_tokens() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);
    let Some(reference) = split_gives_the_all_igpu_tokens(&handle, &prompt) else {
        return;
    };

    // The same devices counted, so the work of each is seen.
    let Some(devices) = npu(fresh_cache("tokens")).zip(igpu()) else {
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
    assert_eq!(counted.handoff_stats(), HandoffStats::default());
    assert_eq!(counted.live_host_staging(), 0);
    let seen = seen.borrow();
    assert_eq!(
        (seen.replays("npu"), seen.replays("igpu")),
        // The NPU: the pieces of 128 and 64. The iGPU: the prompt's last token, then the step of every token
        // after the first.
        (2, NEW),
        "replays by device"
    );
}

/// SC-001 on a prompt whose next token depends on where the cache's rows sit: a count written out, which the
/// split must continue exactly as the iGPU alone does.
///
/// Mutation: write every NPU prompt-step KV row one position late (`lower_update_slice` in
/// `poot-npu/src/vpu_ir/region.rs`: start the index range at 1 when it writes more than one row); the split's
/// tokens leave the all-iGPU run's. The prose row above stays green under it.
#[test]
fn the_split_gives_the_all_igpu_runs_tokens_after_a_counting_prompt() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let prompt = common::counting_prompt(&handle, PROMPT);
    split_gives_the_all_igpu_tokens(&handle, &prompt);
}

/// One start of the split as the binary makes it: the devices opened, a driver over them, and the first tokens
/// after `prompt`. The times are from before the open.
struct Start {
    tokens: Vec<u32>,
    opened: Duration,
    first_token: Duration,
    third_token: Duration,
}

impl std::fmt::Display for Start {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "opened at +{:?}, first token at +{:?}, third at +{:?}, tokens {:?}",
            self.opened, self.first_token, self.third_token, self.tokens
        )
    }
}

fn start(
    handle: &Arc<ModelHandle>,
    prompt: &[u32],
    blob_cache: &Path,
    capacity: usize,
) -> Option<Start> {
    let began = Instant::now();
    let mut driver = open_stated(handle, blob_cache, capacity)?;
    let opened = began.elapsed();
    let (generation, at) = generate(&mut driver, prompt, 3, Sampler::greedy());
    Some(Start {
        tokens: generation.tokens,
        opened,
        first_token: at[0] - began,
        third_token: at[2] - began,
    })
}

/// Every file of a blob cache with what writing it anew would change (its inode, length and modification time):
/// a compile writes its entry anew. Empty where there is no directory.
fn entries(cache: &Path) -> BTreeMap<String, (u64, u64, SystemTime)> {
    let Ok(files) = std::fs::read_dir(cache) else {
        return BTreeMap::new();
    };
    files
        .map(|file| {
            let file = file.expect("the cache lists");
            let meta = file.metadata().expect("an entry's metadata");
            (
                file.file_name().to_string_lossy().into_owned(),
                (meta.ino(), meta.len(), meta.modified().expect("an mtime")),
            )
        })
        .collect()
}

/// A second start of the same model compiles nothing on the NPU. The first start, through the production opener
/// over an empty blob cache, keeps what the NPU compiled; the second, over the same directory, gives the same
/// tokens and leaves every entry as it was, adding none, where a vendor compile writes one. Each start's time
/// to first token is printed, not held: the machine is shared. `just test-vpu-ttft` records two starts at 1088
/// positions.
///
/// Mutations, each red: open the NPU of the split without its cache (`vpu` in `poot-llm/src/driver/open.rs`
/// leaves `cache_dir` unset): the first start keeps nothing. Make `BlobCache::get` return `Ok(None)`: the
/// second start compiles and writes its entries anew.
#[test]
fn a_second_start_of_the_split_compiles_nothing_on_the_npu() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);
    let cache = Scratch::new("starts");
    let Some(first) = start(&handle, &prompt, &cache.0, CAPACITY) else {
        return;
    };
    let compiled = entries(&cache.0);
    assert!(
        !compiled.is_empty(),
        "the first start keeps what the NPU compiled"
    );
    let second = start(&handle, &prompt, &cache.0, CAPACITY).expect("the devices opened before");
    println!(
        "RECEIPT first start: {first}\nRECEIPT second start: {second}\nRECEIPT {} cache entries",
        compiled.len()
    );
    assert_eq!(second.tokens, first.tokens);
    assert_eq!(
        entries(&cache.0),
        compiled,
        "the second start loads every blob: a compile writes its entry anew"
    );
}

/// One F16 KV state's prompt positions as F32, head by head: `[1, heads, CAPACITY, head dim]`, positions
/// `0..PROMPT`.
fn prompt_positions(bytes: &[u8]) -> Vec<Vec<f32>> {
    let words: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&word| f16_to_f32(u16::from_le_bytes(word)))
        .collect();
    (0..KV_HEADS)
        .map(|head| {
            let from = head * CAPACITY * HEAD_DIM;
            words[from..from + PROMPT * HEAD_DIM].to_vec()
        })
        .collect()
}

/// SC-002: the KV the iGPU reads after the NPU's prefill, through the homes it imported, is the all-iGPU
/// prefill's at tier 2 (ADR-0101: a stated tolerance, a NaN or infinity where the reference is finite fails),
/// scaled head by head. Both runs decode one token after the prompt, and both caches are read from the iGPU
/// itself. The tokens are SC-001's.
///
/// Mutations, each red: as SC-001's copy at import (the iGPU's cache is empty); write every NPU prompt-step KV
/// row one position late (`lower_update_slice` in `poot-npu/src/vpu_ir/region.rs`: start the index range at 1
/// when it writes more than one row).
#[test]
fn the_igpu_reads_the_npu_prefills_kv_through_the_shared_homes() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);

    let Some(device) = igpu() else {
        return;
    };
    let whole_seen = Rc::new(RefCell::new(Seen::default()));
    let mut whole = counted_whole(&handle, device, &whole_seen, CAPACITY, true);
    assert_eq!(whole.kv_dtype(), KvDtype::F16, "the row reads F16 states");
    generate(&mut whole, &prompt, 2, Sampler::greedy());

    let Some(devices) = npu(fresh_cache("kv")).zip(igpu()) else {
        return;
    };
    let split_seen = Rc::new(RefCell::new(Seen::default()));
    let mut split = counted_split(&handle, devices, &split_seen, CAPACITY, true);
    generate(&mut split, &prompt, 2, Sampler::greedy());
    assert_eq!(split.handoff_stats(), HandoffStats::default());

    let bytes = KV_HEADS * CAPACITY * HEAD_DIM * 2;
    let caches = |seen: &Rc<RefCell<Seen>>| -> Vec<(String, Vec<u8>)> {
        seen.borrow()
            .states
            .iter()
            .filter(|(_, state)| state.len() == bytes)
            .map(|(name, state)| (name.clone(), state.clone()))
            .collect()
    };
    let (want, got) = (caches(&whole_seen), caches(&split_seen));
    assert_eq!(want.len(), 2 * LAYERS, "a K and a V cache per layer");
    assert_eq!(got.len(), want.len());
    let mut worst = (0.0f64, String::new());
    for ((name, want), (other, got)) in want.iter().zip(&got) {
        assert_eq!(name, other);
        let heads = prompt_positions(want)
            .into_iter()
            .zip(prompt_positions(got));
        for (head, (want, got)) in heads.enumerate() {
            let scale = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            assert!(
                scale > 0.0,
                "{name} head {head}: the reference cache is empty"
            );
            // Stricter than the shared bound: a cache holds no infinity either run may agree on.
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    w.is_finite() && g.is_finite(),
                    "{name} head {head}: element {i} is {g} where the all-iGPU prefill holds {w}"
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
        "RECEIPT worst shared KV error {:.3e} ({}) over {} states, head by head (bound {KV_BOUND})",
        worst.0,
        worst.1,
        want.len()
    );
}

/// SC-001's evidence at the first token, which the iGPU picks from its own logits over the KV the NPU wrote
/// (POOT-1711): the all-iGPU run and the split each generate one token with its two largest logprobs. The picks
/// must agree, and the receipt states both runs' figures.
///
/// Mutation: lower `RedOp::Sum` as `ReduceMax` in the NPU's `opset_op`; the NPU's attention and norms are wrong,
/// so is the KV the iGPU reads, and the pick differs.
#[test]
fn the_split_picks_the_igpus_first_token_over_the_npus_kv() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let prompt = common::prompt(&handle, PROMPT);
    let first = |driver: &mut Driver<Serving>| {
        let generation = generate(driver, &prompt, 1, Sampler::greedy().with_logprobs(2)).0;
        generation
            .logprobs
            .into_iter()
            .next()
            .expect("a record per token")
    };
    let Some(device) = igpu() else {
        return;
    };
    let seen = Rc::new(RefCell::new(Seen::default()));
    let on_igpu = first(&mut counted_whole(&handle, device, &seen, CAPACITY, false));
    let Some(devices) = npu(fresh_cache("first")).zip(igpu()) else {
        return;
    };
    let on_split = first(&mut counted_split(&handle, devices, &seen, CAPACITY, false));
    println!(
        "RECEIPT first pick: iGPU {} of {:?}; split {} of {:?}",
        on_igpu.token, on_igpu.top, on_split.token, on_split.top
    );
    assert_eq!(on_split.token, on_igpu.token, "the first token");
}

/// The two sequences of the row-bucket row, one slot of [`CAPACITY`] positions each in a paged pool, with the
/// two-row buckets a server of two rows prepares.
fn two_row_shapes() -> ServingShapes<'static> {
    static ROWS: [NonZeroUsize; 1] = [NonZeroUsize::MIN.saturating_add(1)];
    ServingShapes {
        layout: AdmittedKvLayout::Paged(PoolShape {
            blocks: nz(2 * CAPACITY / KV_BLOCK),
            max_seqs: nz(2),
        }),
        rows: &ROWS,
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

/// `prompts`, of one length, fed together to `driver`, each row to its prompt's end, then [`NEW`] tokens
/// decoded together: each row's tokens.
fn drive_two(driver: &mut Driver<Serving>, prompts: [&[u32]; 2]) -> [Vec<u32>; 2] {
    let seqs = prompts.map(|prompt| {
        match driver
            .open(SeqRequest::new(prompt, NEW, AdapterRef::Base))
            .expect("the sequence opens")
        {
            Admission::Opened { seq, .. } => seq,
            refused @ Admission::NoRoom { .. } => panic!("the pool has room: {refused:?}"),
        }
    });
    let mut samplers = [Sampler::greedy(), Sampler::greedy()];
    let mut tokens = [Vec::new(), Vec::new()];
    while tokens.iter().any(|row| row.len() < NEW) {
        let work = |row: usize| {
            if tokens[row].is_empty() {
                RowWork::Prefill {
                    upto: prompts[row].len(),
                }
            } else {
                RowWork::Decode { ahead: &[] }
            }
        };
        let (first, second) = (work(0), work(1));
        let [a, b] = &mut samplers;
        let results = driver
            .step(&mut [
                StepRow {
                    seq: seqs[0],
                    work: first,
                    sampler: a,
                },
                StepRow {
                    seq: seqs[1],
                    work: second,
                    sampler: b,
                },
            ])
            .expect("the step runs");
        for (row, result) in results.into_iter().enumerate() {
            if let Some(&token) = result.tokens.first() {
                driver
                    .commit(seqs[row], 1, &mut samplers[row])
                    .expect("the pick commits");
                tokens[row].push(token);
            }
        }
    }
    tokens
}

/// The planner's refusal of the paged step of `rows` rows of `tokens` tokens for the NPU `target`.
fn npu_refuses_step(path: &Path, target: Target, rows: usize, tokens: usize) -> PlanError {
    let (model, _) = common::model(path);
    let formats = WeightFormats::from_weight_map(model.weights());
    let shape = StepShape::new(nz(rows), nz(tokens), nz(CAPACITY))
        .with_kv_dtype(KvDtype::F16)
        .with_kv(KvLayout::Paged {
            pool_slots: nz(rows * CAPACITY),
            seqs: nz(rows),
        });
    let traced = model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(rows * tokens)),
        )
        .expect("the step traces");
    let traced = bind_packed_weights(&traced, &formats).expect("the weights bind");
    let options = CompileOptions {
        npu: Some(poot_npu::npu_lowering()),
        ..CompileOptions::new(CompileLimits::STANDARD)
    };
    match compile_single(&traced, target, &options) {
        Err(StagedCompileError::Compile(CompileError::Plan(refusal))) => *refusal,
        other => panic!("the NPU planned {rows} rows of {tokens} tokens: {other:?}"),
    }
}

/// POOT-1711 (the row-bucket filter of POOT-1281, against a real width refusal): the NPU compiles the widths it
/// is configured for, counted as rows times tokens, so configured for 64 alone it takes a 64-token piece of one
/// row and refuses the two-row one, a step of width 128, by name. A split prepared with a server's two-row
/// buckets over a paged pool prepares no two-row entry on the NPU: two sequences prefilling together run each
/// piece of 64 as two one-row replays on the NPU, and their last prompt tokens and every decode step as two-row
/// steps on the iGPU. Their tokens are the all-iGPU run's, driven the same way.
///
/// Mutation: prepare every named row bucket on the wide device (`ChunkPolicy::prepares` ignores the declared
/// widths); the NPU refuses the two-row piece of 64 as a step of width 128 and the split does not prepare.
#[test]
fn two_rows_run_on_the_npu_only_in_the_widths_it_compiles() {
    let Some((_lock, path, handle)) = setup() else {
        return;
    };
    let (prose, count) = (
        common::prompt(&handle, PROMPT),
        common::counting_prompt(&handle, PROMPT),
    );
    let Some(device) = igpu() else {
        return;
    };
    let seen = Rc::new(RefCell::new(Seen::default()));
    let whole: Box<dyn Executor> =
        Box::new(Engine::new(Counted::new(device, "igpu", &seen, false)));
    let mut whole = Driver::new(Arc::clone(&handle), whole, options(CAPACITY))
        .expect("the iGPU driver opens")
        .prepare(&two_row_shapes())
        .expect("the iGPU prepares");
    let reference = drive_two(&mut whole, [&prose, &count]);
    drop(whole);

    let alone = StepWidths::new([64]).expect("a power of two");
    let Some(devices) = npu_of(alone, fresh_cache("rows")).zip(igpu()) else {
        return;
    };
    let refusal = npu_refuses_step(&path, devices.0.target(), 2, 64);
    println!("RECEIPT the NPU's refusal of two rows of 64 tokens: {refusal}");
    assert!(
        matches!(
            &refusal,
            PlanError::StepWidth { width: 128, configured } if *configured == alone
        ),
        "{refusal:?}"
    );
    let seen = Rc::new(RefCell::new(Seen::default()));
    let mut split = counted_placed(&handle, devices, &seen, CAPACITY, false)
        .prepare(&two_row_shapes())
        .expect("the split prepares no width the NPU refuses");
    let got = drive_two(&mut split, [&prose, &count]);
    assert_eq!(
        got, reference,
        "the split's tokens against the all-iGPU run's"
    );
    assert_eq!(split.handoff_stats(), HandoffStats::default());
    let seen = seen.borrow();
    assert_eq!(
        (seen.replays("npu"), seen.replays("igpu")),
        // The NPU: three pieces of 64, each as two one-row entries. The iGPU: the two last prompt tokens
        // together, then each decode step of the two rows.
        (6, NEW),
        "replays by device"
    );
}

/// POOT-1735: configured for widths 64 and 128 (`--wide-step-widths 64,128`) with two-row buckets (`--rows 2`, as
/// when `poot-serve` memory fitting halves `--rows 4` to `2`) over a paged pool on Qwen2.5-0.5B-Instruct (14 query
/// heads, 2 KV heads), `2 * 64 = 128` is a declared width, so the NPU compiles and prepares the two-row 64-token
/// entry alongside its one-row entries of 64 and 128. Two 193-token sequences prefilling together run their
/// 128-token pieces as two one-row NPU replays (`2 * 128` is not declared), step their 64-token pieces together in
/// one two-row NPU replay (`2 * 64 = 128`), and run their last prompt tokens and decode steps together on the iGPU
/// over the shared paged pool, producing the all-iGPU run's tokens.
///
/// Mutation: lower `VpuOp::Add` with `auto_broadcast="numpy"` and no explicit `Broadcast` (`binary(e, &name,
/// "Add")` in `emit_vpu`); `prepare` aborts inside `vpux-compiler` 8.3 (`Got non broadcastable dimensions pair :
/// '28' and 4'`).
#[test]
fn two_rows_step_together_on_the_npu_when_their_product_is_a_declared_width() {
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let (prose, count) = (
        common::prompt(&handle, PROMPT),
        common::counting_prompt(&handle, PROMPT),
    );
    let Some(device) = igpu() else {
        return;
    };
    let seen = Rc::new(RefCell::new(Seen::default()));
    let whole: Box<dyn Executor> =
        Box::new(Engine::new(Counted::new(device, "igpu", &seen, false)));
    let mut whole = Driver::new(Arc::clone(&handle), whole, options(CAPACITY))
        .expect("the iGPU driver opens")
        .prepare(&two_row_shapes())
        .expect("the iGPU prepares");
    let reference = drive_two(&mut whole, [&prose, &count]);
    drop(whole);

    let Some(devices) = npu_of(widths(), fresh_cache("two-rows")).zip(igpu()) else {
        return;
    };
    let seen = Rc::new(RefCell::new(Seen::default()));
    let mut split = counted_placed(&handle, devices, &seen, CAPACITY, false)
        .prepare(&two_row_shapes())
        .expect("the two-row 64-token entry compiles on the NPU");
    let got = drive_two(&mut split, [&prose, &count]);
    assert_eq!(
        got, reference,
        "the split's tokens against the all-iGPU run's"
    );
    assert_eq!(split.handoff_stats(), HandoffStats::default());
    assert_eq!(
        split.live_host_staging(),
        0,
        "nothing stages through the host"
    );
    let seen = seen.borrow();
    assert_eq!(
        (seen.replays("npu"), seen.replays("igpu")),
        // The NPU: two one-row replays of 128 (`2 * 128` is not declared) and one two-row replay of 64 (`2 * 64 = 128`).
        // The iGPU: the two last prompt tokens together, then each decode step of the two rows.
        (3, NEW),
        "replays by device"
    );
}

/// Time to the first token at 129, 513 and 1025 prompt tokens, the split against the all-iGPU run with batched
/// prefill, unprofiled wall time on a shared machine, in one cache of 1088 positions: cold is a fresh driver's
/// first request, warm the requests after it. The NPU runs pieces of 128 and the iGPU the last token, whose step
/// picks the first token (POOT-1711): each split request's receipt states the time from the NPU's last completed
/// piece to the first token, which is that step. Every split driver shares one blob cache that starts empty, so
/// the first size's cold request pays the NPU's vendor compiles and the later sizes' load their blobs. The row holds
/// each split request to no handoff, the NPU to its prompt pieces, and the split's tokens to the all-iGPU run's,
/// so a figure is never recorded for a split that generates something else. `just test-vpu-ttft` runs it, in
/// release.
///
/// Mutations: as SC-001's first (each state is staged and a request runs a handoff). Write nothing into the
/// KV the NPU commits: the split's tokens after the first differ.
#[test]
#[ignore = "a time-to-first-token receipt: the NPU vendor compile at 1088 positions takes about ten minutes (just test-vpu-ttft)"]
fn the_splits_time_to_first_token_is_recorded_beside_the_all_igpu_runs() {
    const LONG_CAPACITY: usize = 1088;
    const REQUESTS: usize = 4;
    let Some((_lock, _, handle)) = setup() else {
        return;
    };
    let cache = fresh_cache("ttft");
    for tokens in [129, 513, 1025] {
        let prompt = common::prompt(&handle, tokens);
        let Some(device) = igpu() else {
            return;
        };
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut whole = counted_whole(&handle, device, &seen, LONG_CAPACITY, false);
        let mut reference = Vec::new();
        for request in 0..REQUESTS {
            let started = Instant::now();
            let (generation, at) = generate(&mut whole, &prompt, 3, Sampler::greedy());
            reference = generation.tokens;
            println!(
                "RECEIPT igpu prompt {tokens} request {request}: TTFT {:?}, second token +{:?}, third +{:?}",
                at[0] - started,
                at[1] - at[0],
                at[2] - at[1]
            );
        }
        drop(whole);

        let Some(devices) = npu(cache.clone()).zip(igpu()) else {
            return;
        };
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut split = counted_split(&handle, devices, &seen, LONG_CAPACITY, false);
        let opened = Instant::now();
        let mut entries = 0;
        split.observe_prepared_entries(move || {
            entries += 1;
            println!(
                "RECEIPT split prompt {tokens}: entry {entries} prepared at +{:?}",
                opened.elapsed()
            );
        });
        for request in 0..REQUESTS {
            let replays_before = seen.borrow().replays("npu");
            let started = Instant::now();
            let (generation, at) = generate(&mut split, &prompt, 3, Sampler::greedy());
            assert_eq!(split.handoff_stats(), HandoffStats::default());
            assert_eq!(
                seen.borrow().replays("npu") - replays_before,
                tokens / CHUNK
            );
            let last_piece = seen
                .borrow()
                .events
                .iter()
                .rev()
                .find(|&&(device, what, when)| {
                    device == "npu" && what == "synchronized" && when < at[0]
                })
                .map(|&(_, _, when)| when)
                .expect("the NPU completed its last piece before the first token");
            println!(
                "RECEIPT split prompt {tokens} request {request}: TTFT {:?}, of which the iGPU's one-token pick \
                 after the NPU's last piece {:?}, second token +{:?}, third +{:?}; tokens {:?} all-iGPU \
                 {reference:?}",
                at[0] - started,
                at[0] - last_piece,
                at[1] - at[0],
                at[2] - at[1],
                generation.tokens
            );
            assert_eq!(
                generation.tokens, reference,
                "prompt {tokens} request {request}: the split's tokens against the all-iGPU run's"
            );
        }
    }
}

/// Set in the processes the receipt below starts: the blob cache each start is made over.
const STARTS_CACHE: &str = "POOT_VPU_SPLIT_STARTS_CACHE";

/// Time to first token of the split's first and second starts at a 129-token prompt in a cache of 1088
/// positions, each start a process of its own, through the production opener, on a shared machine: the first
/// over an empty blob cache and an empty kernel cache, the second over what the first left. Each process loads
/// the model, then times from before the open, and after its figures holds its tokens to the all-iGPU run's.
/// The second start adds no blob and writes none anew. `just test-vpu-ttft` runs it, in release.
///
/// Mutation: as `a_second_start_of_the_split_compiles_nothing_on_the_npu`'s first.
#[test]
#[ignore = "a time-to-first-token receipt: the NPU vendor compile at 1088 positions takes about ten minutes (just test-vpu-ttft)"]
fn the_splits_first_and_second_starts_are_timed_at_1088_positions() {
    const ROW: &str = "the_splits_first_and_second_starts_are_timed_at_1088_positions";
    const LONG_CAPACITY: usize = 1088;
    if let Some(cache) = std::env::var_os(STARTS_CACHE) {
        let began = Instant::now();
        let (_lock, _, handle) = setup().expect("the checkpoint the row's first process found");
        println!("RECEIPT model loaded in {:?}", began.elapsed());
        let prompt = common::prompt(&handle, 129);
        let split = start(&handle, &prompt, Path::new(&cache), LONG_CAPACITY)
            .expect("the devices the row's first process opened");
        println!("RECEIPT split start: {split}");
        let device = igpu().expect("the iGPU the split ran on");
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut whole = counted_whole(&handle, device, &seen, LONG_CAPACITY, false);
        let reference = generate(&mut whole, &prompt, 3, Sampler::greedy()).0.tokens;
        assert_eq!(split.tokens, reference, "against the all-iGPU run's tokens");
        return;
    }
    if common::checkpoint().is_none() {
        return;
    }
    {
        let _lock = common::lock();
        if open_or_skip(DeviceBackend::IntelNpu, VpuDevice::open()).is_none() || igpu().is_none() {
            return;
        }
    }
    let scratch = Scratch::new("ttft-starts");
    let (blobs, kernels) = (scratch.0.join("npu"), scratch.0.join("kernels"));
    let run = || {
        let status = Command::new(std::env::current_exe().expect("this test binary"))
            .args([
                ROW,
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(STARTS_CACHE, &blobs)
            .env("POOT_KERNEL_CACHE_DIR", &kernels)
            .status()
            .expect("the start's process runs");
        assert!(status.success(), "the start's process: {status}");
    };
    println!("RECEIPT first start, every cache empty");
    run();
    let compiled = entries(&blobs);
    assert!(
        !compiled.is_empty(),
        "the first start keeps what the NPU compiled"
    );
    println!(
        "RECEIPT second start, over {} blobs of {} bytes",
        compiled.len(),
        compiled.values().map(|(_, len, _)| len).sum::<u64>()
    );
    run();
    assert_eq!(
        entries(&blobs),
        compiled,
        "the second start loads every blob: a compile writes its entry anew"
    );
}
