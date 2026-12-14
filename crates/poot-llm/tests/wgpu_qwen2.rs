//! Runs tiny-config Qwen2 step graphs (`Model::trace` of the registry's qwen2 family) on the wgpu
//! executor through `Driver` (`Driver::new` + `Driver::prepare` + `Driver::generate` / `Driver::open` +
//! `Driver::step`) and checks full-vocabulary log-probabilities against the CPU eager reference. Skips
//! without a Vulkan adapter.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_graph_ir::{Graph, OpKind, Slot, SlotKey};
use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Target, compile};
use poot_llm::driver::{
    AdapterRef, Admission, AdmittedKvLayout, BackendChoice, Driver, DriverOptions, EntrySuffix,
    GenerateRequest, LoadOptions, ModelHandle, PoolShape, PreparedSetLimits, Release, RowWork,
    SeqRequest, Serving, ServingShapes, StepRow, Warm, open_executor, program_retention,
};
use poot_llm::{GenerationControl, Sampler, TokenLogprob};
use poot_models::model::{KV_BLOCK, LogitRows, StepShape, StepSpec};
use poot_models::registry::Registry;
use poot_models::test_support::dense::{Dense, Family, step};
use poot_models::test_support::weight_map::MappedModel;
use poot_quant::weights::{WeightEntry, WeightStore};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use poot_target::Backend;
use poot_tensor::{DType, HostTensor};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// The tiny qwen2 dimensions most tests trace: vocab 32, hidden 16, inter 32, 2 layers, 4 heads / 2 KV heads,
/// head_dim 4.
fn tiny() -> Dense {
    Dense::new(Family::Qwen2)
        .vocab(32)
        .dims(16, 32, 2)
        .heads(4, 2)
        .head_dim(4)
        .max_positions(64)
}

fn write_checkpoint(tag: &str, cfg: &Dense, store: &WeightStore) -> poot_test_util::UniqueTempPath {
    let dir = poot_test_util::unique_temp_path(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let mut config = cfg.config();
    config["eos_token_id"] = serde_json::json!(cfg.vocab + 10);
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (key, weight) in store.iter() {
        let WeightEntry::Dense(dense) = weight else {
            panic!("dense fixture");
        };
        let dtype_str = match dense.dtype() {
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            other => panic!("unexpected dtype {other:?}"),
        };
        let start = data.len();
        data.extend_from_slice(dense.bytes().as_slice());
        header.insert(
            key.as_str().to_string(),
            serde_json::json!({
                "dtype": dtype_str,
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

    let vocab_map: ahash::AHashMap<String, u32> = (0..cfg.vocab)
        .map(|i| (format!("t{i}"), i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab_map)
        .unk_token("t0".to_string())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
    dir
}

fn load_handle(
    tag: &str,
    cfg: &Dense,
) -> (
    Arc<ModelHandle>,
    MappedModel,
    poot_test_util::UniqueTempPath,
) {
    let mapped = cfg.f32_model();
    let dir = write_checkpoint(tag, cfg, &mapped.store);
    let handle = Arc::new(
        ModelHandle::load(&dir, &Registry::builtin().unwrap(), &LoadOptions::default()).unwrap(),
    );
    (handle, mapped, dir)
}

fn driver_options(capacity: usize, prefill_chunk: usize) -> DriverOptions {
    let compile = CompileOptions::new(CompileLimits::STANDARD);
    DriverOptions {
        kv_dtype: None,
        prefill: compile.clone(),
        decode: compile,
        capacity: nz(capacity),
        prefill_chunk: nz(prefill_chunk),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(capacity.max(64))),
        prepared: PreparedSetLimits {
            max_entries: nz(64),
            max_retained_bytes: NonZeroU64::new(1 << 32).unwrap(),
        },
        charge: program_retention,
        draft: poot_llm::driver::DraftPolicy::Off,
        hidden_window: None,
        matmul_precision: Some(poot_llm::driver::MatmulPrecision::Exact),
    }
}

fn open_wgpu_driver(
    handle: &Arc<ModelHandle>,
    capacity: usize,
    prefill_chunk: usize,
    layout: AdmittedKvLayout,
    rows: &[NonZeroUsize],
    vocab: usize,
) -> Option<(Driver<Serving>, Target)> {
    let executor = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu))?;
    let target = executor.target_set().devices()[0].1;
    let head = EntrySuffix::serving(&Sampler::greedy().with_logprobs(vocab));
    let heads = [head];
    let shapes = ServingShapes {
        layout,
        rows,
        heads: &heads,
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    };
    let driver = Driver::new(
        Arc::clone(handle),
        executor,
        driver_options(capacity, prefill_chunk),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap_or_else(|refused| panic!("Driver::prepare refused qwen2: {}", refused.error));
    Some((driver, target))
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    let lse = f64::from(max) + sum.ln();
    logits
        .iter()
        .map(|&v| (f64::from(v) - lse) as f32)
        .collect()
}

fn logprobs_by_token(record: &TokenLogprob, vocab: usize) -> Vec<f32> {
    assert_eq!(
        record.top.len(),
        vocab,
        "full vocab logprobs recorded ({} vs {vocab})",
        record.top.len()
    );
    let mut out = vec![f32::NAN; vocab];
    for &(token, lp) in &record.top {
        out[token as usize] = lp;
    }
    out
}

fn assert_logprobs_match_logits(got: &TokenLogprob, cpu_logits: &[f32], tol: f32, label: &str) {
    let want = log_softmax(cpu_logits);
    let got_vec = logprobs_by_token(got, want.len());
    for (token, (&g, &w)) in got_vec.iter().zip(&want).enumerate() {
        assert!(g.is_finite(), "{label}: token {token} non-finite: {g}");
        assert!(
            (g - w).abs() <= tol,
            "{label}: token {token} logprob {g} vs oracle {w} (diff {:.2e}, tol {tol:.2e})",
            (g - w).abs()
        );
    }
}

fn assert_logprobs_close(a: &TokenLogprob, b: &TokenLogprob, vocab: usize, tol: f32, label: &str) {
    let av = logprobs_by_token(a, vocab);
    let bv = logprobs_by_token(b, vocab);
    for (token, (&x, &y)) in av.iter().zip(&bv).enumerate() {
        assert!(
            x.is_finite() && y.is_finite() && (x - y).abs() <= tol,
            "{label}: token {token}: {x} vs {y} (diff {:.2e}, tol {tol:.2e})",
            (x - y).abs()
        );
    }
}

/// Evaluate one step of `mapped` on the CPU oracle with carried state.
fn oracle_step(
    mapped: &MappedModel,
    cap: usize,
    tokens: &[u32],
    start_pos: usize,
    state: &[HostTensor],
) -> (Vec<f32>, Vec<HostTensor>) {
    let n = tokens.len();
    let g = mapped
        .model
        .trace(
            &StepSpec::step(step(1, n, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let init_state: Vec<HostTensor> = if state.is_empty() {
        g.state()
            .map(|(si, _)| HostTensor::zeros_of(g.aval(si).dtype, g.aval(si).shape.clone()))
            .collect()
    } else {
        state.to_vec()
    };
    let slots = [
        (
            SlotKey::new(Slot::Token, None),
            HostTensor::i32(vec![1, n], tokens.iter().map(|&t| t as i32).collect()),
        ),
        (
            SlotKey::new(Slot::Pos, None),
            HostTensor::i32(
                vec![1, n],
                (start_pos as i32..(start_pos + n) as i32).collect(),
            ),
        ),
    ];
    let (out, next) = eval_mapped(&g, &mapped.store, &mapped.map, &slots, &init_state);
    (out.as_f32().unwrap().to_vec(), next)
}

/// Step the CPU oracle over `prompt` (one token at a time) then `generated` tokens, returning the oracle
/// logits at every generation position (`0..generated.len()`).
fn oracle_sequence_logits(
    mapped: &MappedModel,
    cap: usize,
    prompt: &[u32],
    generated: &[u32],
) -> Vec<Vec<f32>> {
    let mut state = Vec::new();
    let mut last_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (logits, next) = oracle_step(mapped, cap, &[tok], pos, &state);
        state = next;
        last_logits = logits;
    }
    let mut out = vec![last_logits];
    for (step_idx, &tok) in generated
        .iter()
        .take(generated.len().saturating_sub(1))
        .enumerate()
    {
        let (logits, next) = oracle_step(mapped, cap, &[tok], prompt.len() + step_idx, &state);
        state = next;
        out.push(logits);
    }
    out
}

/// Run a multi-step single-sequence generation on `Driver` and verify every position's full-vocab logprobs
/// against the CPU oracle.
fn assert_driver_sequence_matches_cpu(
    tag: &str,
    cfg: &Dense,
    layout: AdmittedKvLayout,
    cap: usize,
    prefill_chunk: usize,
    prompt: &[u32],
    max_new: usize,
) {
    let _gpu_guard = gpu_lock();
    let (handle, mapped, _dir) = load_handle(tag, cfg);
    let Some((mut driver, _)) =
        open_wgpu_driver(&handle, cap, prefill_chunk, layout, &[nz(1)], cfg.vocab)
    else {
        return;
    };
    let generated = driver
        .generate(
            GenerateRequest {
                prompt: prompt.to_vec(),
                max_new,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    assert_eq!(generated.tokens.len(), max_new, "{tag}: generated count");
    assert_eq!(generated.logprobs.len(), max_new, "{tag}: logprob count");

    let oracle = oracle_sequence_logits(&mapped, cap, prompt, &generated.tokens);
    for (i, (got, want)) in generated.logprobs.iter().zip(&oracle).enumerate() {
        assert_logprobs_match_logits(got, want, 1e-2, &format!("{tag} step {i}"));
    }
}

#[test]
fn qwen2_decode_gpu_matches_cpu() {
    assert_driver_sequence_matches_cpu(
        "poot_wgpu_qwen2_decode",
        &tiny(),
        AdmittedKvLayout::Contiguous,
        8,
        1,
        &[5],
        1,
    );
}

#[test]
fn flash_attention_pass_prefill_gpu_matches_cpu() {
    // card 038: `compile` rewrites a raw prefill trace's materialized attention into `OpKind::Attention`,
    // and the driver runs the prefill on wgpu matching the CPU oracle's full-vocab logprobs.
    let _gpu_guard = gpu_lock();
    let cfg = tiny();
    let (handle, mapped, _dir) = load_handle("poot_wgpu_qwen2_flash_prefill", &cfg);
    let tokens = [5u32, 9, 2, 14, 7, 1];
    let l = tokens.len();
    let cap = l + 1;
    let Some((mut driver, target)) = open_wgpu_driver(
        &handle,
        cap,
        l,
        AdmittedKvLayout::Contiguous,
        &[nz(1)],
        cfg.vocab,
    ) else {
        return;
    };

    // Confirm compile rewrites the square prefill attention into OpKind::Attention.
    let g = mapped
        .model
        .trace(
            &StepSpec::step(step(1, l, l, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let program = compile(
        &g,
        &target,
        &CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("prefill compiles");
    assert!(
        program
            .graph()
            .eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::Attention(_))),
        "compile must rewrite the prefill attention into OpKind::Attention"
    );

    let generated = driver
        .generate(
            GenerateRequest {
                prompt: tokens.to_vec(),
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    let (cpu_logits, _) = oracle_step(&mapped, cap, &tokens, 0, &[]);
    assert_logprobs_match_logits(
        &generated.logprobs[0],
        &cpu_logits,
        1e-2,
        "flash_attention pass prefill on GPU vs materialized on CPU",
    );
}

#[test]
fn prefill_runs_a_flash_fused_compiled_graph_and_matches_cpu() {
    // card 183/535b: 64-token prefill run through Driver on wgpu, compared against the CPU oracle.
    let _gpu_guard = gpu_lock();
    let n = 64usize;
    let cap = n + 1;
    let cfg = tiny().max_positions(128);
    let (handle, mapped, _dir) = load_handle("poot_wgpu_qwen2_prefill64", &cfg);
    let Some((mut driver, _)) = open_wgpu_driver(
        &handle,
        cap,
        n,
        AdmittedKvLayout::Contiguous,
        &[nz(1)],
        cfg.vocab,
    ) else {
        return;
    };
    let tokens: Vec<u32> = (0..n).map(|i| (i % cfg.vocab) as u32).collect();
    let generated = driver
        .generate(
            GenerateRequest {
                prompt: tokens.clone(),
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    let (cpu_logits, _) = oracle_step(&mapped, cap, &tokens, 0, &[]);
    assert_logprobs_match_logits(
        &generated.logprobs[0],
        &cpu_logits,
        1e-2,
        "prefill flash-fused GPU vs CPU",
    );
}

/// Prefill `prompt_len` tokens on both a paged `Driver` (with `pool_blocks` physical blocks, optionally
/// primed with a sacrificial sequence to force non-identity block allocation) and a contiguous `Driver`,
/// then decode `decode_steps` tokens so subsequent steps attend over the filled KV pool. Both runs must
/// produce identical tokens and matching full-vocab logprobs at every step.
fn assert_paged_prefill_matches_contiguous_driver(
    tag: &str,
    prompt_len: usize,
    pool_blocks: usize,
    prime_non_identity: bool,
) {
    let _gpu_guard = gpu_lock();
    let block = KV_BLOCK.get();
    let decode_steps = 4usize;
    let cap = (prompt_len + decode_steps).next_multiple_of(block);
    let cfg = tiny().max_positions(cap.max(64));
    let (handle, mapped, _dir) = load_handle(tag, &cfg);
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|j| ((j * 5 + 3) % cfg.vocab) as u32)
        .collect();

    // Contiguous run through Driver.
    let Some((mut cont_driver, _)) = open_wgpu_driver(
        &handle,
        cap,
        prompt_len,
        AdmittedKvLayout::Contiguous,
        &[nz(1)],
        cfg.vocab,
    ) else {
        return;
    };
    let cont = cont_driver
        .generate(
            GenerateRequest {
                prompt: prompt.clone(),
                max_new: decode_steps,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    drop(cont_driver);

    // Paged run through Driver.
    let paged_layout = AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(pool_blocks),
        max_seqs: nz(2),
    });
    let Some((mut paged_driver, _)) =
        open_wgpu_driver(&handle, cap, prompt_len, paged_layout, &[nz(1)], cfg.vocab)
    else {
        return;
    };
    if prime_non_identity {
        // Open and hold a sacrificial sequence occupying block 0 while our sequence allocates higher blocks.
        let Admission::Opened { seq: decoy, .. } = paged_driver
            .open(SeqRequest::new(&[1u32, 2, 3], 1, AdapterRef::Base))
            .unwrap()
        else {
            panic!("decoy sequence opens");
        };
        let Admission::Opened { seq, .. } = paged_driver
            .open(SeqRequest::new(&prompt, decode_steps, AdapterRef::Base))
            .unwrap()
        else {
            panic!("main sequence opens");
        };
        let mut sampler = Sampler::greedy().with_logprobs(cfg.vocab);
        let mut tokens: Vec<u32> = Vec::new();
        let mut logprobs = Vec::new();
        let mut prefilled = 0usize;
        while prefilled < prompt.len() {
            let mut rows = [StepRow {
                seq,
                work: RowWork::Prefill { upto: prompt.len() },
                sampler: &mut sampler,
            }];
            let res = paged_driver.step(&mut rows).unwrap().pop().unwrap();
            prefilled += res.consumed;
            let kept = res.tokens.len();
            tokens.extend(&res.tokens);
            logprobs.extend(res.logprobs);
            paged_driver.commit(seq, kept, &mut sampler).unwrap();
        }
        while tokens.len() < decode_steps {
            let mut rows = [StepRow {
                seq,
                work: RowWork::Decode { ahead: &[] },
                sampler: &mut sampler,
            }];
            let res = paged_driver.step(&mut rows).unwrap().pop().unwrap();
            let kept = res.tokens.len();
            tokens.extend(&res.tokens);
            logprobs.extend(res.logprobs);
            paged_driver.commit(seq, kept, &mut sampler).unwrap();
        }
        paged_driver.release(seq, Release::Finished).unwrap();
        paged_driver.release(decoy, Release::Finished).unwrap();
        assert_eq!(tokens, cont.tokens, "{tag}: paged vs contiguous tokens");
        for (i, (p, c)) in logprobs.iter().zip(&cont.logprobs).enumerate() {
            assert_logprobs_close(p, c, cfg.vocab, 1e-3, &format!("{tag} step {i}"));
        }
    } else {
        let paged = paged_driver
            .generate(
                GenerateRequest {
                    prompt: prompt.clone(),
                    max_new: decode_steps,
                    sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                    stops: Vec::new(),
                    ignore_eos: false,
                },
                &mut |_: u32, _: &str| GenerationControl::Continue(()),
            )
            .unwrap();
        assert_eq!(
            paged.tokens, cont.tokens,
            "{tag}: paged vs contiguous tokens"
        );
        for (i, (p, c)) in paged.logprobs.iter().zip(&cont.logprobs).enumerate() {
            assert_logprobs_close(p, c, cfg.vocab, 1e-3, &format!("{tag} step {i}"));
        }
    }

    // Also pin against the CPU oracle on the prefill step.
    let (cpu_logits, _) = oracle_step(&mapped, cap, &prompt, 0, &[]);
    assert_logprobs_match_logits(
        &cont.logprobs[0],
        &cpu_logits,
        1e-2,
        &format!("{tag} vs CPU"),
    );
}

#[test]
fn prefill_kv_paged_matches_contiguous() {
    // card 059: a paged prefill with 20 tokens crosses the first block boundary (KV_BLOCK=16) and matches
    // the contiguous prefill + decode across all tokens and logprobs.
    assert_paged_prefill_matches_contiguous_driver("poot_wgpu_qwen2_prefill_paged", 20, 2, false);
}

#[test]
fn prefill_kv_shared_pool_matches_contiguous() {
    // card 059: a paged prefill in a shared 5-block pool with non-identity block assignment matches
    // contiguous prefill + decode across all tokens and logprobs.
    assert_paged_prefill_matches_contiguous_driver(
        "poot_wgpu_qwen2_prefill_shared_pool",
        40,
        5,
        true,
    );
}

#[test]
fn qwen2_decode_gpu_resident_matches_cpu() {
    assert_driver_sequence_matches_cpu(
        "poot_wgpu_qwen2_decode_resident",
        &tiny(),
        AdmittedKvLayout::Contiguous,
        8,
        1,
        &[5, 9, 2],
        3,
    );
}

/// G5a: the compiled (fused) decode graph emits both `Fused` and `FusedRow` regions with fewer equations
/// than the raw trace, and runs on wgpu through `Driver` matching the un-fused CPU oracle.
#[test]
fn fused_decode_matches_unfused_on_gpu() {
    let _gpu_guard = gpu_lock();
    let cfg = tiny();
    let (handle, mapped, _dir) = load_handle("poot_wgpu_qwen2_fused_decode", &cfg);
    let cap = 8usize;
    let Some((mut driver, target)) = open_wgpu_driver(
        &handle,
        cap,
        1,
        AdmittedKvLayout::Contiguous,
        &[nz(1)],
        cfg.vocab,
    ) else {
        return;
    };

    let g = mapped
        .model
        .trace(
            &StepSpec::step(step(1, 1, cap, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let compiled = compile(
        &g,
        &target,
        &CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("compile tiny decode");
    let fg = compiled.graph();
    let n_fused = fg
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::Fused(_)))
        .count();
    let n_row = fg
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::FusedRow(_)))
        .count();
    assert!(n_fused > 0, "pointwise fusion should fire");
    assert!(n_row > 0, "reduction-rooted fusion should fire");
    assert!(
        fg.eqns().len() < g.eqns().len(),
        "fewer dispatches after compile: {} -> {}",
        g.eqns().len(),
        fg.eqns().len()
    );

    let generated = driver
        .generate(
            GenerateRequest {
                prompt: vec![5],
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    let (cpu_unfused, _) = oracle_step(&mapped, cap, &[5], 0, &[]);
    assert_logprobs_match_logits(
        &generated.logprobs[0],
        &cpu_unfused,
        1e-2,
        "fused decode on GPU vs unfused CPU",
    );
}

/// Paged decode graph (spec 045) runs through `Driver` on wgpu and matches the CPU reference.
#[test]
fn paged_decode_kv_gpu_matches_cpu() {
    let cap = KV_BLOCK.get();
    let layout = AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(2),
        max_seqs: nz(1),
    });
    assert_driver_sequence_matches_cpu(
        "poot_wgpu_qwen2_paged_decode",
        &tiny(),
        layout,
        cap,
        1,
        &[5],
        5,
    );
}

/// Run `batch` concurrent sequences for `n_steps` tokens each on a paged `Driver` (`pool_blocks` blocks,
/// `cap` positions per sequence) and verify every row at every step against the per-sequence CPU oracle.
fn assert_batched_paged_decode_matches_cpu(
    tag: &str,
    batch: usize,
    cap: usize,
    pool_blocks: usize,
    n_steps: usize,
    label: &str,
) {
    let _gpu_guard = gpu_lock();
    let cfg = tiny().max_positions(cap.max(64));
    let (handle, mapped, _dir) = load_handle(tag, &cfg);
    let layout = AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(pool_blocks),
        max_seqs: nz(batch),
    });
    let Some((mut driver, _)) =
        open_wgpu_driver(&handle, cap, 1, layout, &[nz(1), nz(batch)], cfg.vocab)
    else {
        return;
    };

    let prompts: Vec<Vec<u32>> = (0..batch)
        .map(|r| vec![((r * 7 + 2) % cfg.vocab) as u32])
        .collect();
    let mut seqs = Vec::with_capacity(batch);
    let mut samplers: Vec<Sampler> = (0..batch)
        .map(|_| Sampler::greedy().with_logprobs(cfg.vocab))
        .collect();
    let mut generated_tokens: Vec<Vec<u32>> = vec![Vec::new(); batch];
    let mut generated_logprobs: Vec<Vec<TokenLogprob>> = vec![Vec::new(); batch];

    for prompt in &prompts {
        let Admission::Opened { seq, .. } = driver
            .open(SeqRequest::new(prompt, n_steps, AdapterRef::Base))
            .unwrap()
        else {
            panic!("{label}: sequence opens");
        };
        seqs.push(seq);
    }

    // Step 0: prefill 1-token prompt for all rows in one batched step.
    {
        let mut rows: Vec<StepRow<'_>> = seqs
            .iter()
            .zip(&mut samplers)
            .map(|(&seq, sampler)| StepRow {
                seq,
                work: RowWork::Prefill { upto: 1 },
                sampler,
            })
            .collect();
        let results = driver.step(&mut rows).unwrap();
        for (r, res) in results.into_iter().enumerate() {
            let kept = res.tokens.len();
            generated_tokens[r].extend(&res.tokens);
            generated_logprobs[r].extend(res.logprobs);
            driver.commit(res.seq, kept, &mut samplers[r]).unwrap();
        }
    }

    // Steps 1..n_steps: batched decode across all rows.
    for _ in 1..n_steps {
        let mut rows: Vec<StepRow<'_>> = seqs
            .iter()
            .zip(&mut samplers)
            .map(|(&seq, sampler)| StepRow {
                seq,
                work: RowWork::Decode { ahead: &[] },
                sampler,
            })
            .collect();
        let results = driver.step(&mut rows).unwrap();
        for (r, res) in results.into_iter().enumerate() {
            let kept = res.tokens.len();
            generated_tokens[r].extend(&res.tokens);
            generated_logprobs[r].extend(res.logprobs);
            driver.commit(res.seq, kept, &mut samplers[r]).unwrap();
        }
    }
    for seq in seqs {
        driver.release(seq, Release::Finished).unwrap();
    }

    for r in 0..batch {
        let oracle = oracle_sequence_logits(&mapped, cap, &prompts[r], &generated_tokens[r]);
        for (s, (got, want)) in generated_logprobs[r].iter().zip(&oracle).enumerate() {
            assert_logprobs_match_logits(got, want, 1e-2, &format!("{label} row {r} step {s}"));
        }
    }
}

/// `batch` rows of a paged decode advancing 20 steps each (crossing block boundaries) through `Driver`.
#[test]
fn batched_paged_decode_gpu_matches_cpu() {
    let block = KV_BLOCK.get();
    assert_batched_paged_decode_matches_cpu(
        "poot_wgpu_qwen2_batched_paged",
        2,
        2 * block,
        4,
        20,
        "batched paged decode GPU",
    );
}

/// Shared-pool batched decode (card 046b): 2 rows share a 5-block pool (< 2 * 3 = 6 blocks of capacity),
/// stepping 20 tokens each through `Driver` and matching the CPU oracle.
#[test]
fn batched_shared_pool_decode_gpu_matches_cpu() {
    let block = KV_BLOCK.get();
    assert_batched_paged_decode_matches_cpu(
        "poot_wgpu_qwen2_batched_shared_pool",
        2,
        3 * block,
        5,
        20,
        "batched shared-pool decode GPU",
    );
}

/// G3d-3: the constant-shape masked decode graph runs device-resident through `Driver` with KV state
/// carried across steps and matches the CPU reference step for step.
#[test]
fn qwen2_masked_decode_gpu_matches_cpu() {
    assert_driver_sequence_matches_cpu(
        "poot_wgpu_qwen2_masked_decode",
        &tiny(),
        AdmittedKvLayout::Contiguous,
        8,
        1,
        &[5],
        5,
    );
}

/// POOT-1209: decode attention is bounded by the live length `pos + 1`. A 24-position cache stepped through
/// every position via `Driver` matches the CPU oracle at every step (first, middle, and last).
#[test]
fn qwen2_live_bound_decode_gpu_matches_cpu_at_the_first_a_middle_and_the_last_position() {
    const CAP: usize = 24;
    let cfg = Dense::new(Family::Qwen2)
        .vocab(32)
        .dims(16, 32, 2)
        .heads(4, 2)
        .head_dim(4)
        .max_positions(CAP);
    assert_driver_sequence_matches_cpu(
        "poot_wgpu_qwen2_live_bound",
        &cfg,
        AdmittedKvLayout::Contiguous,
        CAP,
        1,
        &[3],
        CAP - 1,
    );
}

/// The real Qwen2.5-0.5B architecture (24 layers, hidden 896, 14 heads over 2 key-value heads), its
/// vocabulary cut to 4096 (the vocabulary does not change the graph's structure). The checkpoint is
/// zeros: this row reads the graph, not its values.
fn real_dense() -> Dense {
    Dense::new(Family::Qwen2)
        .vocab(4096)
        .dims(896, 4864, 24)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(32768)
}

fn real_trace(dense: &Dense, shape: StepShape) -> Graph {
    dense
        .zeroed_model(DType::F32)
        .model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap()
}

/// G5 dispatch-reduction receipt on the real Qwen2.5-0.5B architecture (weights-free: dispatch count depends
/// only on graph structure). Counts the kernels that dispatch (Plan::Dispatches) after `compile` vs raw
/// and asserts a material reduction.
#[test]
fn fusion_dispatch_reduction_on_real_qwen2_config() {
    use poot_graph_ir::analysis::dispatch_count;

    let cap = 64;
    let raw = real_trace(&real_dense(), step(1, 1, cap, LogitRows::Last));
    let target = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan),
    };
    let program = compile(
        &raw,
        &target,
        &CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("real Qwen2.5-0.5B decode compiles");
    let fused = program.graph();

    let before = dispatch_count(&raw);
    let after = program
        .planned()
        .filter(|(_, plan)| matches!(plan, Plan::Dispatches(_)))
        .count();
    let n_fused = fused
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::Fused(_)))
        .count();
    let n_row = fused
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::FusedRow(_)))
        .count();
    eprintln!(
        "real Qwen2.5-0.5B decode dispatches/token: {before} -> {after} after compile \
         ({n_fused} Fused + {n_row} FusedRow regions)"
    );
    assert!(
        after < before,
        "compile must cut the real-model dispatch count: {before} -> {after}"
    );
    // sanity: reduction-rooted fusion fires on every layer's norms (24 layers).
    assert!(n_row >= 24, "expected >= 24 FusedRow regions, got {n_row}");

    let mut by_kind: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (eqn, plan) in program.planned() {
        if matches!(plan, Plan::Dispatches(_)) {
            let kind = eqn.op.name();
            let head = kind.split_whitespace().next().unwrap_or(&kind).to_string();
            *by_kind.entry(head).or_default() += 1;
        }
    }
    let mut v: Vec<_> = by_kind.into_iter().collect();
    v.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
    eprintln!("dispatching-eqn breakdown: {v:?}");
}

/// Card 550 SC-006 (wgpu leg): a chunked prefill starting at a NONZERO position (`[0..3)` then `[3..6)`
/// with `prefill_chunk = 3`) equals the same tokens stepped one token at a time (`prefill_chunk = 1`) on
/// real wgpu hardware through `Driver` over a paged KV pool.
#[test]
fn chunked_prefill_at_nonzero_start_matches_stepped_decode_gpu() {
    let _gpu_guard = gpu_lock();
    let cfg = tiny().dims(16, 24, 2);
    let (handle, _mapped, _dir) = load_handle("poot_wgpu_qwen2_chunked_nonzero", &cfg);
    let cap = KV_BLOCK.get();
    let layout = AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(3),
        max_seqs: nz(1),
    });
    let prompt = vec![5u32, 11, 3, 20, 8, 1];

    // Path A: prefill in two chunks of 3 (`[0..3)`, then `[3..6)` at nonzero start = 3).
    let Some((mut driver_chunk, _)) =
        open_wgpu_driver(&handle, cap, 3, layout, &[nz(1)], cfg.vocab)
    else {
        return;
    };
    let chunked = driver_chunk
        .generate(
            GenerateRequest {
                prompt: prompt.clone(),
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    drop(driver_chunk);

    // Path B: prefill 1 token at a time over `[0..6)`.
    let Some((mut driver_step, _)) = open_wgpu_driver(&handle, cap, 1, layout, &[nz(1)], cfg.vocab)
    else {
        return;
    };
    let stepped = driver_step
        .generate(
            GenerateRequest {
                prompt,
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();

    assert_eq!(
        chunked.tokens, stepped.tokens,
        "chunk prefill at nonzero start vs stepped decode (wgpu): tokens"
    );
    assert_logprobs_close(
        &chunked.logprobs[0],
        &stepped.logprobs[0],
        cfg.vocab,
        1e-3,
        "chunk prefill at nonzero start vs stepped decode (wgpu)",
    );
}
