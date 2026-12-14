//! Gemma2 attention-logit softcap and GeGLU fusion run end to end on a real GPU through `Driver`.
//!
//! No gemma2 checkpoint is available here, so these are synthetic probes: real Gemma2-2B attention dims
//! (`head_dim=256`, `hidden_size=2304`, 8 query heads / 4 kv heads, as `Dense::new(Family::Gemma2)` configures them), seeded
//! random weights, a small vocab (softcap and flash prefill do not touch lm_head) and 2 layers (1 global,
//! 1 SWA).
//!
//! Both rows load through `ModelHandle::load`, prepare through `Driver::prepare` (exercising the sampling
//! suffix, retention, and capacity paths), and compare full-vocabulary log-probabilities from the device
//! against the CPU oracle.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_graph_ir::{ElementwiseUnOp, FusedOp, FusedOperand, OpKind, Slot, SlotKey};
use poot_graph_plan::{CompileLimits, CompileOptions, KernelChoice, Target, compile};
use poot_kernelgen::{KernelRequest, ScoreTransform};
use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, Driver, DriverOptions, EntrySuffix, GenerateRequest,
    LoadOptions, ModelHandle, PreparedSetLimits, Serving, ServingShapes, Warm, open_executor,
    program_retention,
};
use poot_llm::{GenerationControl, Sampler, TokenLogprob};
use poot_models::model::{LogitRows, StepSpec};
use poot_models::registry::Registry;
use poot_models::test_support::dense::{Dense, Family, step};
use poot_models::test_support::weight_map::MappedModel;
use poot_quant::weights::{WeightEntry, WeightStore};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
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
    vocab: usize,
) -> Option<(Driver<Serving>, Target)> {
    let executor = open_or_skip(DeviceBackend::Wgpu, open_executor(BackendChoice::Wgpu))?;
    let target = executor.target_set().devices()[0].1;
    let head = EntrySuffix::serving(&Sampler::greedy().with_logprobs(vocab));
    let heads = [head];
    let rows = [nz(1)];
    let shapes = ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &rows,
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
    .unwrap_or_else(|refused| panic!("Driver::prepare refused gemma2: {}", refused.error));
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

fn assert_logprobs_match_logits(got: &TokenLogprob, cpu_logits: &[f32], tol: f32, label: &str) {
    let want = log_softmax(cpu_logits);
    assert_eq!(
        got.top.len(),
        want.len(),
        "{label}: full vocab logprobs recorded"
    );
    let mut worst = 0.0f32;
    for &(token, lp) in &got.top {
        assert!(
            lp.is_finite(),
            "{label}: token {token} logprob non-finite: {lp}"
        );
        let expected = want[token as usize];
        let diff = (lp - expected).abs();
        worst = worst.max(diff);
        assert!(
            diff <= tol,
            "{label}: token {token} logprob {lp} vs oracle {expected} (diff {diff:.2e}, tol {tol:.2e})"
        );
    }
    eprintln!(
        "{label}: max logprob diff = {worst:.2e} over {} tokens",
        want.len()
    );
}

fn oracle_step_logits(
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

/// Gemma2 attention-logit softcap (`Some(50.0)`, gemma2-2b's value) inside the generated attention
/// kernel on a GPU through `Driver`, compared to the CPU reference (materialized softcap, unoptimized graph).
#[test]
fn gemma2_softcap_flash_prefill_gpu_matches_cpu() {
    let _gpu_guard = gpu_lock();

    // Gemma 2 2B's real attention dims; the vocabulary (lm_head does not touch the kernel under test)
    // and the MLP width shrink for a fast probe.
    let cfg = Dense::new(Family::Gemma2)
        .vocab(256)
        .dims(2304, 256, 2) // 1 sliding-window + 1 global layer.
        .heads(8, 4)
        .head_dim(256)
        .max_positions(8192)
        .with("sliding_window", 4096)
        .with("attn_logit_softcapping", 50.0)
        .with("final_logit_softcapping", 30.0)
        .with("query_pre_attn_scalar", 256.0);
    assert_eq!(
        cfg.head_dim,
        Some(256),
        "gemma2-2b's real head_dim is the 256 this probe exists for"
    );

    let mapped = cfg.f32_model();
    let dir = write_checkpoint("poot_wgpu_gemma2_softcap", &cfg, &mapped.store);
    let handle = Arc::new(
        ModelHandle::load(&dir, &Registry::builtin().unwrap(), &LoadOptions::default()).unwrap(),
    );

    let n = 24usize;
    let cap = 25usize; // room for 24-token prefill + 1 generated token
    let Some((mut driver, target)) = open_wgpu_driver(&handle, cap, n, cfg.vocab) else {
        return;
    };

    // Confirm the softcap fusion and generated kernel contract fire on this graph.
    let g_prefill = mapped
        .model
        .trace(
            &StepSpec::step(step(1, n, n, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let program = compile(
        &g_prefill,
        &target,
        &CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("gemma2 prefill compiles");
    let opt = program.graph();
    let flash_eqns: Vec<&poot_graph_ir::Eqn> = opt
        .eqns()
        .iter()
        .filter(|e| matches!(e.op, OpKind::Attention(_)))
        .collect();
    assert_eq!(
        flash_eqns.len(),
        cfg.layers,
        "expected one fused flash-prefill op per layer"
    );
    for eqn in &flash_eqns {
        let OpKind::Attention(attrs) = &eqn.op else {
            unreachable!()
        };
        assert_eq!(
            attrs.softcap,
            Some(50.0),
            "fused flash op must carry the 50.0 softcap"
        );
        let KernelChoice::Generated(KernelRequest::Attention(spec)) = program.kernel_choice(eqn)
        else {
            panic!("expected a generated attention kernel for softcap prefill");
        };
        assert!(
            matches!(
                spec.score,
                ScoreTransform::ScaleSoftcap { cap_bits, .. } if cap_bits == 50.0f32.to_bits()
            ),
            "generated attention kernel must carry the 50.0 softcap score transform: {:?}",
            spec.score
        );
    }

    let tokens: Vec<u32> = (0..n)
        .map(|i| (i * 7 + 3) as u32 % cfg.vocab as u32)
        .collect();
    let (cpu_logits, _) = oracle_step_logits(&mapped, cap, &tokens, 0, &[]);

    let generated = driver
        .generate(
            GenerateRequest {
                prompt: tokens,
                max_new: 1,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    assert_eq!(generated.logprobs.len(), 1);
    assert_logprobs_match_logits(
        &generated.logprobs[0],
        &cpu_logits,
        1e-2,
        "gemma2 softcap flash prefill GPU vs CPU",
    );
}

/// Whether `region` carries the `Gelu` activation (decomposed by `ops::gelu_tanh` into
/// `x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`, where `tanh` expands via `Exp`).
fn carries_gelu(region: &poot_graph_ir::FusedRegion) -> bool {
    let has_exp = region
        .steps
        .iter()
        .any(|s| matches!(s.op, FusedOp::Unary(ElementwiseUnOp::Exp)));
    let has_coeff = region.steps.iter().any(|s| {
        s.inputs
            .contains(&FusedOperand::Lit(poot_graph_ir::Scalar::F32(0.044715)))
    });
    has_exp && has_coeff
}

/// Gemma2 GeGLU decode fusion (`Gelu(gate) * up` fused into one `Fused` region per layer) run through
/// `Driver` on real wgpu hardware and compared against the CPU oracle over multi-step carried KV state.
#[test]
fn gemma2_geglu_fused_decode_matches_unfused_and_cpu_on_gpu() {
    let _gpu_guard = gpu_lock();

    let cfg = Dense::new(Family::Gemma2)
        .vocab(64)
        .dims(64, 128, 4)
        .max_positions(32)
        .with("sliding_window", 4)
        .with("attn_logit_softcapping", 50.0)
        .with("final_logit_softcapping", 30.0)
        .with("query_pre_attn_scalar", serde_json::Value::Null);

    let mapped = cfg.f32_model();
    let dir = write_checkpoint("poot_wgpu_gemma2_geglu", &cfg, &mapped.store);
    let handle = Arc::new(
        ModelHandle::load(&dir, &Registry::builtin().unwrap(), &LoadOptions::default()).unwrap(),
    );

    let cap = 8usize;
    let Some((mut driver, target)) = open_wgpu_driver(&handle, cap, 1, cfg.vocab) else {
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
    .expect("compile gemma2 decode");
    let fg = compiled.graph();
    let geglu_region_count = fg
        .eqns()
        .iter()
        .filter(|e| match &e.op {
            OpKind::Fused(region)
            | OpKind::SiblingContraction {
                output: poot_graph_ir::SiblingOutput::Combined { region, .. },
                ..
            }
            | OpKind::ContractionEpilogue { region, .. } => carries_gelu(region),
            _ => false,
        })
        .count();
    assert_eq!(
        geglu_region_count,
        cfg.layers,
        "expected one Fused region carrying the GeGLU Gelu step per layer: {} eqns {:?}",
        fg.eqns().len(),
        fg.eqns().iter().map(|e| e.op.name()).collect::<Vec<_>>()
    );
    assert!(
        fg.eqns().len() < g.eqns().len(),
        "fewer dispatches after compile: {} -> {}",
        g.eqns().len(),
        fg.eqns().len()
    );

    // Run a 4-token prompt + 2 decode steps through Driver (real carried KV cache, GeGLU fused on GPU)
    // and compare every generated position's full-vocab logprobs against the CPU oracle.
    let prompt = vec![5u32, 11, 2, 17];
    let generated = driver
        .generate(
            GenerateRequest {
                prompt: prompt.clone(),
                max_new: 2,
                sampler: Sampler::greedy().with_logprobs(cfg.vocab),
                stops: Vec::new(),
                ignore_eos: false,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    assert_eq!(generated.tokens.len(), 2);
    assert_eq!(generated.logprobs.len(), 2);

    // Step the CPU oracle over the exact same sequence token by token.
    let mut cpu_state = Vec::new();
    let mut last_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (logits, next) = oracle_step_logits(&mapped, cap, &[tok], pos, &cpu_state);
        cpu_state = next;
        last_logits = logits;
    }
    assert_logprobs_match_logits(
        &generated.logprobs[0],
        &last_logits,
        1e-2,
        "gemma2 GeGLU step 0 GPU vs CPU",
    );
    let (step1_logits, _) = oracle_step_logits(
        &mapped,
        cap,
        &[generated.tokens[0]],
        prompt.len(),
        &cpu_state,
    );
    assert_logprobs_match_logits(
        &generated.logprobs[1],
        &step1_logits,
        1e-2,
        "gemma2 GeGLU step 1 GPU vs CPU",
    );
}
