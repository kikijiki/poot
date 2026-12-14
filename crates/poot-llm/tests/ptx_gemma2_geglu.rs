//! Card 536b (R481-007) SC-003, PTX half: Gemma2's GeGLU MLP (`Gelu(gate) * up`, `ops::geglu`) is
//! exactly the pointwise chain this card's fusion-legality fix newly admits into one region -
//! `is_fusable` refused `Gelu` before, so every GeGLU MLP paid for two dispatches (the `Gelu` and the
//! `Mul`) instead of one. Real device regression: compile the decode graph against the real PTX device
//! caps, confirm the compile actually carries a `Fused` region with the `Gelu` step per layer (so this
//! row proves the fix, not merely "fusion happens somewhere"), then run the compiled graph on PTX/NVIDIA
//! through `Driver` (`open_executor(BackendChoice::Ptx)` + `Driver::new` + `Driver::prepare` +
//! `Driver::generate`, real carried KV cache) and compare full-vocabulary log-probabilities against the
//! CPU oracle within tier 2. PTX twin of `poot-llm/tests/wgpu_gemma2.rs`'s
//! `gemma2_geglu_fused_decode_matches_unfused_and_cpu_on_gpu`.
//!
//! Skips cleanly with no NVIDIA GPU; `POOT_REQUIRE_PTX=1` (this crate's require/skip convention, see
//! `poot_runtime_common::device_skip::open_or_skip`) turns that skip into a failure instead.
//!
//! Mutation (recorded in the card's landing note, never left in the tree): drop `Exp` from
//! `poot_graph_plan::FUSABLE_FLOAT_UNARY_OPS` (`fuse.rs`) - the GeGLU region assertion on the
//! full compile below fails immediately (the GELU chain splits at its `exp`, so no
//! `Fused` region carries the whole GELU any more), before the device even runs.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_graph_ir::{ElementwiseUnOp, FusedOp, FusedOperand, OpKind, Slot, SlotKey};
use poot_graph_plan::{CompileLimits, CompileOptions, compile};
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

fn prepare_driver(
    handle: &Arc<ModelHandle>,
    executor: Box<dyn poot_executor::Executor>,
    capacity: usize,
    prefill_chunk: usize,
    vocab: usize,
) -> Driver<Serving> {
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
    Driver::new(
        Arc::clone(handle),
        executor,
        driver_options(capacity, prefill_chunk),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap_or_else(|refused| panic!("Driver::prepare refused gemma2 on PTX: {}", refused.error))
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

/// Does this fused region carry the tanh-approximate GELU (`ops::gelu`) of a GeGLU MLP: its `exp` step and
/// its `0.044715` cubic coefficient. Both are required, so splitting the chain at `exp` (a region that
/// keeps only the polynomial half) is not counted.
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

/// Count `Fused`, `ContractionEpilogue`, or `SiblingContraction` regions in `g` that carry the GeGLU GELU.
fn geglu_region_count(g: &poot_graph_ir::Graph) -> usize {
    use poot_graph_ir::SiblingOutput;
    g.eqns()
        .iter()
        .filter(|e| match &e.op {
            OpKind::Fused(region)
            | OpKind::ContractionEpilogue { region, .. }
            | OpKind::SiblingContraction {
                output: SiblingOutput::Combined { region, .. },
                ..
            } => carries_gelu(region),
            OpKind::SiblingContraction {
                output: SiblingOutput::Separate { epilogues },
                ..
            } => epilogues.iter().flatten().any(carries_gelu),
            _ => false,
        })
        .count()
}

#[test]
fn gemma2_geglu_fused_decode_matches_the_cpu_oracle_ptx() {
    let Some(executor) = open_or_skip(DeviceBackend::Ptx, open_executor(BackendChoice::Ptx)) else {
        return;
    };
    let target = executor.target_set().devices()[0].1;

    // A tiny Gemma 2 (4 layers, GeGLU, both logit softcaps, a 4-key window) traced for one decode
    // token over 8 cached positions by the registry's family.
    let layers = 4usize;
    let cap = 8usize;
    let cfg = Dense::new(Family::Gemma2)
        .vocab(64)
        .dims(64, 128, layers)
        .heads(4, 2)
        .head_dim(16)
        .max_positions(32)
        .with("sliding_window", 4)
        .with("attn_logit_softcapping", 50.0)
        .with("final_logit_softcapping", 30.0)
        .with("query_pre_attn_scalar", serde_json::Value::Null);

    let mapped = cfg.f32_model();
    let dir = write_checkpoint("poot_ptx_gemma2_geglu", &cfg, &mapped.store);
    let handle = Arc::new(
        ModelHandle::load(&dir, &Registry::builtin().unwrap(), &LoadOptions::default()).unwrap(),
    );

    // Card 522: compile against the real, measured PTX device target, never a default target.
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
    .expect("compile the gemma2 GeGLU decode graph, full pipeline");
    assert!(
        compiled.passes().any(|p| p == "fuse"),
        "the full pipeline must run fuse"
    );
    let fg = compiled.graph();
    let fused_geglu_count = geglu_region_count(fg);
    assert_eq!(
        fused_geglu_count,
        layers,
        "expected one Fused, ContractionEpilogue, or SiblingContraction region carrying the GeGLU Gelu step per layer: {} eqns {:?}",
        fg.eqns().len(),
        fg.eqns().iter().map(|e| e.op.name()).collect::<Vec<_>>()
    );
    assert!(
        fg.eqns().len() < g.eqns().len(),
        "fewer dispatches after compile: {} -> {}",
        g.eqns().len(),
        fg.eqns().len()
    );

    let mut driver = prepare_driver(&handle, executor, cap, 1, cfg.vocab);

    // Run a 4-token prompt + 2 decode steps through Driver (real carried KV cache, GeGLU fused on PTX)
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
        "gemma2_geglu_fused_decode_matches_the_cpu_oracle_ptx step 0 PTX vs CPU",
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
        "gemma2_geglu_fused_decode_matches_the_cpu_oracle_ptx step 1 PTX vs CPU",
    );
}
