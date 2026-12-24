//! SC-002: a dense greedy decode through `Driver::generate` on `open_executor(Vulkan)` equals the wgpu run
//! of the same model token for token, and the tokens recorded for the fixture when the driver landed.
//!
//! The model is the qwen2 fixture the registry ships, written out as an HF checkpoint directory and
//! loaded through `ModelHandle::load` (the same path a downloaded checkpoint takes). Both drivers open
//! before either runs. A row skips when its device does not open (`POOT_REQUIRE_VULKAN=1` /
//! `POOT_REQUIRE_WGPU=1` turn that into a failure). Device rows run serially under `/tmp/poot-gpu.lock`.
//!
//! Mutation (SC-002): make `VulkanDevice::write_with` a no-op after the first step (the `Device::write_with` arm
//! in `poot-vulkan-device/src/device.rs`); the second token is computed from a stale input and the
//! tiny-fixture row goes red.

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

use poot_executor::Executor;
use poot_graph_plan::{CompileLimits, CompileOptions, Target};
use poot_llm::driver::placement::Placement;
use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, Driver, DriverOptions, GenerateRequest, ModelHandle,
    PreparedSetLimits, Serving, WidthSplit, open_executor, open_split, program_retention,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::registry::Registry;
use poot_quant::weights::WeightEntry;
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_target::{DeviceCaps, StepWidths};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

const VOCAB: usize = 48;
/// An end-of-sequence id outside the fixture's vocabulary, so no run ends early on a sampled token.
const NO_EOS: u32 = 999;
const PROMPT: [u32; 7] = [3, 17, 40, 8, 25, 11, 2];
/// The fixture's greedy tokens after `PROMPT`, recorded on the wgpu executor when the driver landed
/// (`poot-llm`'s `FIXTURE_GREEDY`).
const FIXTURE_GREEDY: [u32; 24] = [
    33, 37, 41, 3, 41, 46, 41, 3, 8, 37, 41, 32, 41, 32, 44, 3, 8, 37, 3, 41, 41, 41, 41, 17,
];
/// Qwen2.5-0.5B's 24 greedy tokens after "The capital of Germany is Berlin. The capital of France is".
const QWEN2_5_0_5B: [u32; 24] = [
    12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 6323, 374, 26194, 13, 576,
    6722, 315, 279, 3639, 4180, 374, 6515,
];
const QWEN2_5_0_5B_PROMPT: [u32; 12] = [
    785, 6722, 315, 9856, 374, 19846, 13, 576, 6722, 315, 9625, 374,
];

/// The fixture's tokenizer: 48 single-character words, so ids are the positions in this list.
fn fixture_tokenizer() -> Tokenizer {
    let mut words: Vec<String> = ('a'..='z').map(String::from).collect();
    words.extend(('0'..='9').map(String::from));
    words.extend((0..VOCAB - words.len()).map(|i| format!("p{i}")));
    let vocab: ahash::AHashMap<String, u32> = words
        .into_iter()
        .enumerate()
        .map(|(i, w)| (w, i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("a".to_string())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer
}

/// The registry's qwen2 fixture as an HF checkpoint directory: its config (with the unreachable
/// end-of-sequence id), one safetensors archive of its bf16 tensors and the fixture tokenizer.
fn fixture_checkpoint() -> poot_test_util::UniqueTempPath {
    let registry = Registry::builtin().unwrap();
    let fixture = poot_models::test_support::family_fixtures::base(registry.entries()[0].family);
    let mut config = fixture.config.clone();
    config["eos_token_id"] = serde_json::json!(NO_EOS);
    let dir = poot_test_util::unique_temp_path("poot_card553_qwen2_fixture");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (key, weight) in fixture.store.iter() {
        let WeightEntry::Dense(dense) = weight else {
            panic!("the fixture is dense")
        };
        let start = data.len();
        data.extend_from_slice(dense.bytes().as_slice());
        header.insert(
            key.as_str().to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": dense.shape(),
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut archive = (header.len() as u64).to_le_bytes().to_vec();
    archive.extend_from_slice(&header);
    archive.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), archive).unwrap();
    fixture_tokenizer()
        .save(dir.join("tokenizer.json"), false)
        .unwrap();
    dir
}

fn options(chunk: usize, capacity: usize) -> DriverOptions {
    let compile = CompileOptions::new(CompileLimits::STANDARD);
    let nz = |n| NonZeroUsize::new(n).unwrap();
    DriverOptions {
        kv_dtype: None,
        prefill: compile.clone(),
        decode: compile,
        capacity: nz(capacity),
        prefill_chunk: nz(chunk),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(64)),
        prepared: PreparedSetLimits {
            max_entries: nz(64),
            max_retained_bytes: NonZeroU64::new(1 << 32).unwrap(),
        },
        charge: program_retention,
        draft: poot_llm::driver::DraftPolicy::Off,
        hidden_window: None,
        // Design 6.4 (POOT-1438): this row compares raw Vulkan with wgpu and with tokens recorded under f32
        // semantics; pinned to the exact class so the row holds when the engine default narrows.
        matmul_precision: Some(poot_llm::driver::MatmulPrecision::Exact),
    }
}

fn driver(
    backend: DeviceBackend,
    choice: BackendChoice,
    handle: &Arc<ModelHandle>,
    chunk: usize,
) -> Option<Driver<Serving>> {
    let executor = open_or_skip(backend, open_executor(choice))?;
    Some(
        Driver::new(Arc::clone(handle), executor, options(chunk, 64))
            .unwrap()
            .serve(AdmittedKvLayout::Contiguous),
    )
}

fn greedy(driver: &mut Driver<Serving>, prompt: &[u32], max_new: usize) -> Vec<u32> {
    driver
        .generate(
            GenerateRequest {
                prompt: prompt.to_vec(),
                max_new,
                sampler: Sampler::greedy(),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap()
        .tokens
}

fn load(path: &Path) -> Arc<ModelHandle> {
    Arc::new(
        ModelHandle::load(
            path,
            &Registry::builtin().unwrap(),
            &poot_llm::driver::LoadOptions::default(),
        )
        .unwrap(),
    )
}

#[test]
fn tiny_fixture_greedy_decode_equals_wgpu_on_vulkan() {
    let dir = fixture_checkpoint();
    let handle = load(&dir);
    // Both executors open before either runs.
    let Some(mut vulkan) = driver(DeviceBackend::Vulkan, BackendChoice::Vulkan, &handle, 8) else {
        return;
    };
    let Some(mut wgpu) = driver(DeviceBackend::Wgpu, BackendChoice::Wgpu, &handle, 8) else {
        return;
    };
    let on_wgpu = greedy(&mut wgpu, &PROMPT, 24);
    let on_vulkan = greedy(&mut vulkan, &PROMPT, 24);
    assert_eq!(
        on_vulkan, on_wgpu,
        "raw Vulkan and wgpu generate the same tokens"
    );
    assert_eq!(
        on_vulkan, FIXTURE_GREEDY,
        "and the tokens recorded for the fixture"
    );
}

/// The capabilities of the GPU at `rank` of `executor`, without the memory budget, which moves between two
/// openings: what tells a raw Vulkan device from a wgpu one on the same GPU.
fn caps_at(executor: &dyn Executor, rank: usize) -> DeviceCaps {
    match executor.target_set().devices()[rank].1 {
        Target::Gpu { caps, .. } => DeviceCaps {
            memory_budget_bytes: None,
            ..caps
        },
        other => panic!("a GPU target: {other:?}"),
    }
}

/// POOT-1281 / POOT-1713 (R2): `open_split` opens the two named devices as ranks of one coordinator and places
/// them as named: the placement's wide rank holds the wide device and its narrow rank the narrow one. Over raw
/// Vulkan (wide) and wgpu (narrow) on one GPU (unified-memory or discrete, both reporting the same queried
/// [`poot_target::PciAddress`] so admission budgets them once against that physical GPU's pool), the prompt runs
/// on the wide rank, which hands its row to the narrow one once, and the tokens are the recorded ones.
///
/// Mutation: place the narrow rank wide in the split opener (`wide: NARROW, narrow: WIDE`); the wide rank holds
/// the wgpu device.
#[test]
fn open_split_places_the_named_devices_at_their_ranks() {
    let Some(vulkan) = open_or_skip(DeviceBackend::Vulkan, open_executor(BackendChoice::Vulkan))
    else {
        return;
    };
    let Some(wgpu) = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu)) else {
        return;
    };
    let (on_vulkan, on_wgpu) = (caps_at(&*vulkan, 0), caps_at(&*wgpu, 0));
    assert_ne!(
        on_vulkan, on_wgpu,
        "the capabilities tell the runtimes apart"
    );
    drop((vulkan, wgpu));

    let (group, placement) = open_split(&WidthSplit {
        wide: BackendChoice::Vulkan,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Wgpu,
        wide_from: NonZeroUsize::new(2).unwrap(),
    })
    .expect("both devices opened above");
    let Placement::ByStepWidth { wide, narrow, .. } = placement else {
        panic!("a width split: {placement:?}");
    };
    assert_eq!(caps_at(&*group, wide), on_vulkan, "the wide rank");
    assert_eq!(caps_at(&*group, narrow), on_wgpu, "the narrow rank");

    let handle = load(&fixture_checkpoint());
    let mut driver = Driver::placed(handle, group, options(8, 64), placement)
        .unwrap()
        .serve(AdmittedKvLayout::Contiguous);
    assert_eq!(greedy(&mut driver, &PROMPT, 24), FIXTURE_GREEDY);
    assert_eq!(
        driver.handoff_stats().runs,
        1,
        "the prompt ran on the wide rank and the decode steps on the narrow one"
    );
}

/// POOT-1690 (R2): raw Vulkan and wgpu opened via `open_split` on one unified-memory iGPU report the exact
/// same queried [`poot_target::PciAddress`], cap their combined [`poot_llm::driver::capacity::Budget::together`]
/// to that single GPU's pool rather than summing two `VK_EXT_memory_budget` heaps or growing to `MemAvailable`,
/// and `plan_residency` refuses separate homes that fit each API's budget and `MemTotal` individually when their
/// sum exceeds the shared GPU pool (`SharedDeviceCapacityExceeded`).
///
/// Mutation: leave `pci_address` as `Queried::Unknown` in `VulkanContext::memory_topology` or
/// `WgpuContext::memory_topology`, or omit `on_pci` in `admit_homes`; `plan_residency` admits both separate
/// homes past the single GPU's heap budget and this row goes red.
#[test]
fn open_split_bounds_two_apis_on_one_igpu_to_one_shared_pool() {
    use poot_graph_ir::{Builder, ElementwiseBinOp, Outputs, Scalar, StateRole, TensorType};
    use poot_graph_plan::multi_device::{
        AccountingError, DeviceId, ResidencyPlanError, plan_residency,
    };
    use poot_graph_plan::{CompileLimits, CompileOptions};
    use poot_llm::driver::capacity::{Budget, Observation, SUPPORT_RESERVE_BYTES};
    use poot_target::Queried;
    use poot_target::dram_channels::DramChannels;

    let Some(probe) = open_or_skip(DeviceBackend::Vulkan, open_executor(BackendChoice::Vulkan))
    else {
        return;
    };
    let adapter = probe
        .device_identity()
        .map(|id| id.adapter)
        .unwrap_or_default();
    if DramChannels::of_device_name(&adapter).is_none() {
        eprintln!("POOT-SKIP: {adapter} is not a known unified-memory iGPU");
        return;
    }
    drop(probe);
    if open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu)).is_none() {
        return;
    }

    let (group, _) = open_split(&WidthSplit {
        wide: BackendChoice::Vulkan,
        wide_step_widths: StepWidths::NONE,
        wide_blob_cache: None,
        narrow: BackendChoice::Wgpu,
        wide_from: NonZeroUsize::new(2).unwrap(),
    })
    .expect("both Vulkan and wgpu opened above");
    let targets = group.target_set();
    let (d0, d1) = (DeviceId(0), DeviceId(1));
    let (top0, top1) = (
        targets.topology(d0).expect("rank 0 topology"),
        targets.topology(d1).expect("rank 1 topology"),
    );
    let Queried::Known(pci) = top0.pci_address else {
        panic!("raw Vulkan reports its PCI bus info: {top0:?}");
    };
    assert_eq!(
        top1.pci_address,
        Queried::Known(pci),
        "raw Vulkan and wgpu on one iGPU report the same PCI address"
    );

    let obs = Observation::of(&*group);
    let budget = Budget::observed(&obs, SUPPORT_RESERVE_BYTES);
    let (b0, b1) = (
        targets.devices()[0].1.memory_budget_bytes().unwrap(),
        targets.devices()[1].1.memory_budget_bytes().unwrap(),
    );
    let usable = b0.max(b1);
    let together = budget.together(&[d0, d1]).expect("known live budgets");
    assert!(
        together <= usable.saturating_sub(2 * SUPPORT_RESERVE_BYTES),
        "together ({together}) must be bounded by the single GPU pool ({usable}) less two reserves"
    );

    const CHUNK_BYTES: u64 = 256 << 20;
    const CHUNK_ELEMS: usize = (CHUNK_BYTES / 4) as usize;
    let host_total = top0.host_memory_bytes.known().expect("Linux MemTotal");
    let chunks_per_device = (usable / 2 / CHUNK_BYTES) + 1;
    let per_device = chunks_per_device * CHUNK_BYTES;
    if per_device > b0.min(b1) || 2 * per_device > host_total {
        eprintln!(
            "POOT-SKIP: pool geometry ({b0}, {b1}, host {host_total}) leaves no window between GPU pool and MemTotal"
        );
        return;
    }

    let b = Builder::for_tests();
    let tok = b.constant("x", TensorType::f32(vec![1, 4])).unwrap();
    let out = b
        .binary_scalar(ElementwiseBinOp::Add, tok, Scalar::F32(1.0))
        .unwrap();
    let mut pairs = Vec::with_capacity(chunks_per_device as usize);
    for idx in 0..chunks_per_device {
        let name = format!("state.{idx}");
        let s = b
            .state_input(
                &name,
                TensorType::f32(vec![1, CHUNK_ELEMS]),
                StateRole::Recurrent,
            )
            .unwrap();
        pairs.push((s, s));
    }
    let graph = b.finish(Outputs::new(out).with_state(&pairs)).unwrap();
    let err = plan_residency(
        &graph,
        &targets,
        &[d0, d1],
        &CompileOptions::new(CompileLimits::STANDARD),
    )
    .expect_err("separate homes on one PCI iGPU exceed its shared pool");
    assert!(
        matches!(
            err,
            ResidencyPlanError::Capacity(AccountingError::SharedDeviceCapacityExceeded {
                pci: refused_pci,
                required,
                usable: refused_usable,
            }) if refused_pci == pci && required == 2 * per_device && refused_usable == usable
        ),
        "expected SharedDeviceCapacityExceeded on {pci}, got {err:?}"
    );
}

/// The prompt in chunks of 5 (two prefill entries and a decode entry share one executable) generates
/// the same tokens as the whole prompt at once.
#[test]
fn chunked_prefill_equals_the_whole_prompt_on_vulkan() {
    let dir = fixture_checkpoint();
    let handle = load(&dir);
    let Some(mut whole) = driver(DeviceBackend::Vulkan, BackendChoice::Vulkan, &handle, 8) else {
        return;
    };
    let Some(mut chunked) = driver(DeviceBackend::Vulkan, BackendChoice::Vulkan, &handle, 5) else {
        return;
    };
    assert_eq!(greedy(&mut whole, &PROMPT, 24), FIXTURE_GREEDY);
    assert_eq!(greedy(&mut chunked, &PROMPT, 24), FIXTURE_GREEDY);
}

/// POOT-1794 SC-001: paged `qwen4exp` (`StateRole::Blocked` `index_blocks` + `StateRole::Recurrent`
/// `index_tail` and `gdn`) on raw Vulkan matches single-row contiguous `Driver::generate`
/// token-for-token across 2-row batched multi-chunk prefill, mixed prefill/decode, batched decode,
/// and dirty sequence-slot reuse.
#[test]
fn paged_qwen4exp_matches_contiguous_on_vulkan() {
    use poot_llm::driver::{
        AdapterRef, Admission, EntrySuffix, PoolShape, PrefixOutcome, PrefixSkip, Release, RowWork,
        SeqRequest, ServingShapes, StepRow, Warm,
    };
    use poot_models::model::FamilyKey;

    let fixture = poot_models::test_support::family_fixtures::base(FamilyKey::new("qwen4exp"));
    let mut config = fixture.config.clone();
    config["eos_token_id"] = serde_json::json!(NO_EOS);
    if let Some(text) = config.get_mut("text_config") {
        text["eos_token_id"] = serde_json::json!(NO_EOS);
    }
    let dir = poot_test_util::unique_temp_path("poot_1794_qwen4exp_vulkan");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
    fixture_tokenizer()
        .save(dir.join("tokenizer.json"), false)
        .unwrap();

    let handle = load(&dir);
    let Some(mut solo) = driver(DeviceBackend::Vulkan, BackendChoice::Vulkan, &handle, 4) else {
        return;
    };
    let long_prompt: [u32; 13] = [3, 17, 40, 8, 25, 11, 2, 19, 31, 6, 14, 22, 9];
    let short_prompt: [u32; 5] = [11, 4, 29, 8, 19];
    let third_prompt: [u32; 3] = [25, 14, 6];
    let max_new = 12usize;
    let short_new = 3usize;

    let want_long = greedy(&mut solo, &long_prompt, max_new);
    let want_short = greedy(&mut solo, &short_prompt, short_new);
    let want_third = greedy(&mut solo, &third_prompt, max_new);
    let executor = solo.into_executor().unwrap();

    let nz = |n| NonZeroUsize::new(n).unwrap();
    let rows = [nz(1), nz(2)];
    let heads = [EntrySuffix::GREEDY];
    let mut paged = Driver::new(Arc::clone(&handle), executor, options(4, 64))
        .unwrap()
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Paged(PoolShape {
                blocks: nz(8),
                max_seqs: nz(2),
            }),
            rows: &rows,
            heads: &heads,
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap();

    struct SlotLane {
        seq: poot_llm::driver::SeqId,
        prompt_len: usize,
        prefilled: usize,
        max_new: usize,
        out: Vec<u32>,
        sampler: Sampler,
    }
    impl SlotLane {
        fn open(driver: &mut Driver<Serving>, prompt: &[u32], max_new: usize) -> Self {
            let Admission::Opened { seq, reused } = driver
                .open(SeqRequest::new(prompt, max_new, AdapterRef::Base))
                .unwrap()
            else {
                panic!("pool has room");
            };
            assert_eq!(reused, 0);
            Self {
                seq,
                prompt_len: prompt.len(),
                prefilled: 0,
                max_new,
                out: Vec::new(),
                sampler: Sampler::greedy(),
            }
        }
        fn done(&self) -> bool {
            self.out.len() >= self.max_new
        }
        fn work(&self) -> RowWork<'static> {
            if self.prefilled < self.prompt_len {
                RowWork::Prefill {
                    upto: self.prompt_len,
                }
            } else {
                RowWork::Decode { ahead: &[] }
            }
        }
    }

    let step_active = |driver: &mut Driver<Serving>, lanes: &mut [SlotLane], idx: &[usize]| {
        let mut step_rows: Vec<StepRow<'_>> = lanes
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| idx.contains(i))
            .map(|(_, l)| StepRow {
                seq: l.seq,
                work: l.work(),
                sampler: &mut l.sampler,
            })
            .collect();
        let results = driver.step(&mut step_rows).unwrap();
        drop(step_rows);
        for res in results {
            let lane = lanes.iter_mut().find(|l| l.seq == res.seq).unwrap();
            lane.prefilled += res.consumed;
            let kept = (lane.max_new - lane.out.len()).min(res.tokens.len());
            lane.out.extend_from_slice(&res.tokens[..kept]);
            driver.commit(lane.seq, kept, &mut lane.sampler).unwrap();
        }
    };

    let mut lanes = vec![
        SlotLane::open(&mut paged, &long_prompt, max_new),
        SlotLane::open(&mut paged, &short_prompt, short_new),
    ];
    while !lanes[1].done() {
        step_active(&mut paged, &mut lanes, &[0, 1]);
    }
    assert_eq!(lanes[1].out, want_short);
    assert_eq!(
        paged.release(lanes[1].seq, Release::Finished).unwrap(),
        PrefixOutcome::Skipped(PrefixSkip::RecurrentState)
    );
    assert!(!lanes[0].done() && lanes[0].prefilled > 0);

    lanes[1] = SlotLane::open(&mut paged, &third_prompt, max_new);
    while lanes.iter().any(|l| !l.done()) {
        let idx: Vec<usize> = (0..2).filter(|&i| !lanes[i].done()).collect();
        step_active(&mut paged, &mut lanes, &idx);
    }
    assert_eq!(lanes[0].out, want_long);
    assert_eq!(lanes[1].out, want_third);
    poot_test_util::lane_evidence::batched_decode(paged.stats().batched_decode_steps);
    for lane in &lanes {
        paged.release(lane.seq, Release::Finished).unwrap();
    }
}

/// Qwen2.5-0.5B (bf16 safetensors) generates the 24 recorded greedy tokens at the whole prompt and in
/// chunks of 5. Checkpoint-device row: needs `POOT_MODELS_DIR` with the model and at least 40Gi available.
#[test]
#[ignore = "loads the real qwen2.5-0.5b bf16 checkpoint onto the GPU; needs >= 40Gi available"]
fn qwen2_5_0_5b_greedy_tokens_equal_the_recorded_literals_on_vulkan() {
    let Some(path) = poot_test_util::model_path(poot_test_util::checkpoint!("qwen2.5-0.5b")) else {
        return;
    };
    let handle = load(&path);
    let Some(mut whole) = driver(
        DeviceBackend::Vulkan,
        BackendChoice::Vulkan,
        &handle,
        QWEN2_5_0_5B_PROMPT.len(),
    ) else {
        return;
    };
    let Some(mut chunked) = driver(DeviceBackend::Vulkan, BackendChoice::Vulkan, &handle, 5) else {
        return;
    };
    assert_eq!(greedy(&mut whole, &QWEN2_5_0_5B_PROMPT, 24), QWEN2_5_0_5B);
    assert_eq!(greedy(&mut chunked, &QWEN2_5_0_5B_PROMPT, 24), QWEN2_5_0_5B);
}
