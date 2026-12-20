//! candle baseline runner for the poot benchmark suite (suite contract, spec 112).
//!
//! candle's per-arch APIs differ slightly (Qwen2/Qwen3/Mistral share `ModelForCausalLM::new` +
//! `forward(&x, offset)` + `clear_kv_cache()`; Llama uses an explicit `Cache`), so `LoadedModel` loads
//! weights once onto the device, emits the observer memory marks (`load_end`, `warmup_end`), and resets
//! only the KV cache between iterations. Generates exactly `--gen-tokens` greedily on device (ignores
//! EOS) for comparable counts, times TTFT/decode with device synchronization around each iteration, and
//! prints one JSON line as the last stdout line. VRAM is measured externally by the harness observer. See
//! NOTES.md for the precision/arch support matrix (no GPTQ/AWQ, no SmolVLM/OLMoE/gpt-oss in 0.11.1).

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MARK_PREFIX: &str = "POOT_BENCH_MARK";
const LOAD_END: &str = "load_end";
const WARMUP_END: &str = "warmup_end";

fn mark_line(event: &str, unix_seconds: f64) -> String {
    format!("{MARK_PREFIX} {event} {unix_seconds:.6}")
}

fn mark(event: &str) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the system clock is after 1970")
        .as_secs_f64();
    eprintln!("{}", mark_line(event, now));
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

/// Minimum steady-state warm-up iterations when warm-up is enabled.
///
/// The first pass in a fresh CUDA process absorbs PTX JIT compilation, cuBLAS workspace setup, and GPU
/// clock ramp-up; a second warm-up pass exercises `clear_kv_cache` + allocator reuse before timing starts.
/// Explicit `--warmup 0` stays zero.
fn effective_warmup(requested: usize) -> usize {
    if requested == 0 {
        0
    } else {
        requested.max(2)
    }
}

/// Greedy token selection on device: computes argmax on the accelerator and reads back only the 4-byte
/// `u32` token ID (synchronizing the stream), avoiding a full-vocab D->H copy and host CPU scan on every
/// decode step.
fn greedy_next_token(logits: &Tensor) -> Result<u32> {
    Ok(logits.argmax(0)?.to_scalar::<u32>()?)
}

/// The dense arches this runner dispatches. Each shares the `new(&cfg, vb)` + `forward(&x, offset)` +
/// `clear_kv_cache()` shape except Llama (its own `Cache`), handled in [`LoadedModel`].
enum Arch {
    Qwen2,
    Qwen3,
    Mistral,
    Llama,
}

fn detect_arch(dir: &str) -> Result<Arch> {
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{dir}/config.json"))?)?;
    let arches = cfg["architectures"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(|s| s.as_str())
        .unwrap_or("");
    Ok(match arches {
        "Qwen2ForCausalLM" => Arch::Qwen2,
        "Qwen3ForCausalLM" => Arch::Qwen3,
        "MistralForCausalLM" => Arch::Mistral,
        "LlamaForCausalLM" => Arch::Llama,
        other => return Err(anyhow!("candle runner: unsupported arch {other:?}")),
    })
}

fn weight_files(dir: &str) -> Result<Vec<std::path::PathBuf>> {
    let idx = std::path::Path::new(dir).join("model.safetensors.index.json");
    if idx.exists() {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx)?)?;
        let mut files = std::collections::BTreeSet::new();
        for v in j["weight_map"].as_object().unwrap().values() {
            files.insert(v.as_str().unwrap().to_string());
        }
        Ok(files
            .into_iter()
            .map(|f| std::path::Path::new(dir).join(f))
            .collect())
    } else {
        Ok(vec![std::path::Path::new(dir).join("model.safetensors")])
    }
}

fn dtype_of(precision: &str) -> DType {
    match precision {
        "f16" | "fp16" => DType::F16,
        "f32" | "fp32" => DType::F32,
        _ => DType::BF16,
    }
}

struct LlamaState {
    model: candle_transformers::models::llama::Llama,
    cfg: candle_transformers::models::llama::Config,
    cache: candle_transformers::models::llama::Cache,
    dtype: DType,
    device: Device,
}

/// Resident model weights kept alive across all warm-up and timed iterations; only the KV cache resets
/// between passes so GPU memory allocations, cuBLAS handles, and weight residency stay steady.
enum LoadedModel {
    Qwen2(candle_transformers::models::qwen2::ModelForCausalLM),
    Qwen3(candle_transformers::models::qwen3::ModelForCausalLM),
    Mistral(candle_transformers::models::mistral::Model),
    Llama(Box<LlamaState>),
}

impl LoadedModel {
    fn load(arch: &Arch, dir: &str, device: &Device, dtype: DType) -> Result<Self> {
        let files = weight_files(dir)?;
        let cfg_bytes = std::fs::read(format!("{dir}/config.json"))?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, device)? };
        match arch {
            Arch::Qwen2 => {
                use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
                let cfg: Config = serde_json::from_slice(&cfg_bytes)?;
                Ok(Self::Qwen2(ModelForCausalLM::new(&cfg, vb)?))
            }
            Arch::Qwen3 => {
                use candle_transformers::models::qwen3::{Config, ModelForCausalLM};
                let cfg: Config = serde_json::from_slice(&cfg_bytes)?;
                Ok(Self::Qwen3(ModelForCausalLM::new(&cfg, vb)?))
            }
            Arch::Mistral => {
                use candle_transformers::models::mistral::{Config, Model};
                let cfg: Config = serde_json::from_slice(&cfg_bytes)?;
                Ok(Self::Mistral(Model::new(&cfg, vb)?))
            }
            Arch::Llama => {
                use candle_transformers::models::llama::{Cache, Llama, LlamaConfig};
                let lcfg: LlamaConfig = serde_json::from_slice(&cfg_bytes)?;
                let cfg = lcfg.into_config(false);
                let cache = Cache::new(true, dtype, &cfg, device)?;
                let model = Llama::load(vb, &cfg)?;
                Ok(Self::Llama(Box::new(LlamaState {
                    model,
                    cfg,
                    cache,
                    dtype,
                    device: device.clone(),
                })))
            }
        }
    }
}

trait StepModel {
    fn clear_kv_cache(&mut self) -> Result<()>;
    fn forward_logits(&mut self, input: &Tensor, offset: usize) -> Result<Tensor>;
}

impl StepModel for LoadedModel {
    fn clear_kv_cache(&mut self) -> Result<()> {
        match self {
            Self::Qwen2(m) => m.clear_kv_cache(),
            Self::Qwen3(m) => m.clear_kv_cache(),
            Self::Mistral(m) => m.clear_kv_cache(),
            Self::Llama(state) => {
                state.cache = candle_transformers::models::llama::Cache::new(
                    true,
                    state.dtype,
                    &state.cfg,
                    &state.device,
                )?;
            }
        }
        Ok(())
    }

    fn forward_logits(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        match self {
            Self::Qwen2(m) => Ok(m
                .forward(input, offset)?
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?),
            Self::Qwen3(m) => Ok(m
                .forward(input, offset)?
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?),
            Self::Mistral(m) => Ok(m
                .forward(input, offset)?
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?),
            Self::Llama(state) => Ok(state
                .model
                .forward(input, offset, &mut state.cache)?
                .squeeze(0)?
                .to_dtype(DType::F32)?),
        }
    }
}

/// Run prefill + exactly `gen_tokens` decode steps on an already-loaded model. Returns
/// `(ttft_ms, tpot_ms, e2e_ms, decode_tok_s)`. `prompt_tensor` is pre-uploaded `[1, prompt_len]`.
fn timed_generate(
    device: &Device,
    prompt_tensor: &Tensor,
    prompt_len: usize,
    gen_tokens: usize,
    model: &mut impl StepModel,
) -> Result<(f64, f64, f64, f64)> {
    model.clear_kv_cache()?;
    device.synchronize()?;
    let t0 = Instant::now();
    let mut t_first = None;
    let mut t_prev = t0;
    let mut tpots = Vec::with_capacity(gen_tokens.saturating_sub(1));
    let mut next_token: u32 = 0;
    for i in 0..gen_tokens {
        let logits = if i == 0 {
            model.forward_logits(prompt_tensor, 0)?
        } else {
            let step = Tensor::new(&[next_token], device)?.unsqueeze(0)?;
            model.forward_logits(&step, prompt_len + i - 1)?
        };
        next_token = greedy_next_token(&logits)?;
        let now = Instant::now();
        if i == 0 {
            t_first = Some(now);
        } else {
            tpots.push((now - t_prev).as_secs_f64() * 1000.0);
        }
        t_prev = now;
    }
    device.synchronize()?;
    let t_end = Instant::now();
    let first = t_first.ok_or_else(|| anyhow!("gen_tokens must be at least 1"))?;
    let ttft = (first - t0).as_secs_f64() * 1000.0;
    let e2e = (t_end - t0).as_secs_f64() * 1000.0;
    let tpot = if tpots.is_empty() {
        0.0
    } else {
        tpots.iter().sum::<f64>() / tpots.len() as f64
    };
    let decode = gen_tokens as f64 / (e2e / 1000.0);
    Ok((ttft, tpot, e2e, decode))
}

/// decode-curve (spec 115): prefill `prompt_tensor` (`[1, prompt_len]`), decode `osl` tokens, time each.
/// Returns raw `(ttft_ms, e2e_ms, per-token itl_ms)`. Clears the KV cache and synchronizes before `t0`.
fn timed_curve(
    device: &Device,
    prompt_tensor: &Tensor,
    prompt_len: usize,
    osl: usize,
    model: &mut impl StepModel,
) -> Result<(f64, f64, Vec<f64>)> {
    model.clear_kv_cache()?;
    device.synchronize()?;
    let t0 = Instant::now();
    let logits = model.forward_logits(prompt_tensor, 0)?;
    let mut next_token = greedy_next_token(&logits)?;
    let first = Instant::now();
    let ttft = (first - t0).as_secs_f64() * 1000.0;
    let mut itls = Vec::with_capacity(osl.saturating_sub(1));
    let mut t_prev = first;
    for step_idx in 0..osl.saturating_sub(1) {
        let step = Tensor::new(&[next_token], device)?.unsqueeze(0)?;
        let logits = model.forward_logits(&step, prompt_len + step_idx)?;
        next_token = greedy_next_token(&logits)?;
        let now = Instant::now();
        itls.push((now - t_prev).as_secs_f64() * 1000.0);
        t_prev = now;
    }
    device.synchronize()?;
    let e2e = (Instant::now() - t0).as_secs_f64() * 1000.0;
    Ok((ttft, e2e, itls))
}

/// Deterministic in-vocab token ids (LCG) for synthetic decode-curve prefill (tokenizer-neutral).
fn synth_ids(n: usize, vocab: u32) -> Vec<u32> {
    let mut s: u64 = 0x9E3779B97F4A7C15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32) % vocab.max(1)
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = flag(&args, "--model-dir").ok_or_else(|| anyhow!("--model-dir required"))?;
    let prompt_file =
        flag(&args, "--prompt-file").ok_or_else(|| anyhow!("--prompt-file required"))?;
    let gen_tokens: usize = flag(&args, "--gen-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let requested_warmup: usize = flag(&args, "--warmup")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let warmup = effective_warmup(requested_warmup);
    let iters: usize = flag(&args, "--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let precision = flag(&args, "--precision").unwrap_or_else(|| "bf16".to_string());

    let device = Device::new_cuda(0)?;
    let dtype = dtype_of(&precision);
    let arch = detect_arch(&dir)?;
    let mut model = LoadedModel::load(&arch, &dir, &device, dtype)?;
    device.synchronize()?;
    mark(LOAD_END);

    // decode-curve mode (spec 115): sweep ISL, decode OSL per point, emit raw per-token timing as curve JSON.
    let mode = flag(&args, "--mode").unwrap_or_else(|| "single".to_string());
    if mode == "decode-curve" {
        let osl: usize = flag(&args, "--osl")
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let isls: Vec<usize> = flag(&args, "--isl-list")
            .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![128usize, 512, 2048, 8192]);
        let synthetic = args.iter().any(|a| a == "--synthetic");
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{dir}/config.json"))?)?;
        let vocab = cfg["vocab_size"].as_u64().unwrap_or(32000) as u32;
        eprintln!(
            "candle decode-curve: osl={osl} isls={isls:?} synthetic={synthetic} vocab={vocab} warmup={warmup} iters={iters}"
        );
        let mut curve = Vec::new();
        for (index, &isl) in isls.iter().enumerate() {
            let ids: Vec<u32> = if synthetic {
                synth_ids(isl, vocab)
            } else {
                let tk = tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json"))
                    .map_err(|e| anyhow!("tokenizer: {e}"))?;
                let text = std::fs::read_to_string(&prompt_file).unwrap_or_default();
                let base = tk
                    .encode(text, true)
                    .map_err(|e| anyhow!("encode: {e}"))?
                    .get_ids()
                    .to_vec();
                let blen = base.len().max(1);
                (0..isl).map(|i| base[i % blen]).collect()
            };
            let prompt_tensor = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
            for _ in 0..warmup {
                timed_curve(&device, &prompt_tensor, ids.len(), osl, &mut model)?;
            }
            if index == 0 {
                mark(WARMUP_END);
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let (ttft, e2e, itls) =
                    timed_curve(&device, &prompt_tensor, ids.len(), osl, &mut model)?;
                samples.push(serde_json::json!({"ttft_ms": ttft, "e2e_ms": e2e, "itl_ms": itls}));
            }
            eprintln!("candle decode-curve: isl={isl} done ({iters} iters)");
            curve.push(
                serde_json::json!({"isl": isl, "prompt_tokens": ids.len(), "iters": samples}),
            );
        }
        let out = serde_json::json!({
            "framework": "candle",
            "backend": "cuda",
            "framework_version": "0.11.1",
            "precision": precision,
            "mode": "decode-curve",
            "osl": osl,
            "curve": curve,
        });
        println!("{}", serde_json::to_string(&out)?);
        return Ok(());
    }

    let prompt = std::fs::read_to_string(&prompt_file)?
        .trim_end()
        .to_string();

    let tk = tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer: {e}"))?;
    let prompt_ids: Vec<u32> = tk
        .encode(prompt, true)
        .map_err(|e| anyhow!("encode: {e}"))?
        .get_ids()
        .to_vec();
    let prompt_tensor = Tensor::new(prompt_ids.as_slice(), &device)?.unsqueeze(0)?;

    for w in 0..warmup {
        timed_generate(
            &device,
            &prompt_tensor,
            prompt_ids.len(),
            gen_tokens,
            &mut model,
        )?;
        eprintln!("candle: warmup {}/{warmup}", w + 1);
    }
    mark(WARMUP_END);

    let (mut ttfts, mut tpots, mut e2es, mut decs) = (vec![], vec![], vec![], vec![]);
    for it in 0..iters {
        let (ttft, tpot, e2e, decode) = timed_generate(
            &device,
            &prompt_tensor,
            prompt_ids.len(),
            gen_tokens,
            &mut model,
        )?;
        ttfts.push(ttft);
        tpots.push(tpot);
        e2es.push(e2e);
        decs.push(decode);
        eprintln!(
            "candle: iter {}/{iters}  TTFT {ttft:.0}ms  {decode:.1} tok/s",
            it + 1
        );
    }

    let median = |xs: &[f64]| {
        let mut v = xs.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let stdev = |xs: &[f64]| {
        if xs.len() < 2 {
            return 0.0;
        }
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
    };
    println!(
        "{{\"framework\":\"candle\",\"backend\":\"cuda\",\"framework_version\":\"0.11.1\",\"precision\":\"{}\",\
\"prompt_tokens\":{},\"gen_tokens\":{},\"iterations\":{},\"ttft_ms\":{:.3},\"tpot_ms\":{:.3},\
\"e2e_ms\":{:.3},\"decode_tok_s\":{:.3},\"ttft_ms_stdev\":{:.3},\"decode_tok_s_stdev\":{:.3}}}",
        precision,
        prompt_ids.len(),
        gen_tokens,
        iters,
        median(&ttfts),
        median(&tpots),
        median(&e2es),
        median(&decs),
        stdev(&ttfts),
        stdev(&decs),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_warmup_preserves_zero_and_enforces_steady_state_floor() {
        assert_eq!(effective_warmup(0), 0);
        assert_eq!(effective_warmup(1), 2);
        assert_eq!(effective_warmup(2), 2);
        assert_eq!(effective_warmup(5), 5);
    }

    #[test]
    fn greedy_next_token_selects_argmax_index() {
        let dev = Device::Cpu;
        let logits = Tensor::new(&[-1.5f32, 0.25, 4.75, 2.0], &dev).unwrap();
        assert_eq!(greedy_next_token(&logits).unwrap(), 2);
    }

    #[test]
    fn mark_line_matches_observer_protocol() {
        assert_eq!(
            mark_line(LOAD_END, 1730000000.5),
            "POOT_BENCH_MARK load_end 1730000000.500000"
        );
        assert_eq!(
            mark_line(WARMUP_END, 12.0),
            "POOT_BENCH_MARK warmup_end 12.000000"
        );
    }

    struct StubModel {
        dev: Device,
        clears: usize,
        seen: Vec<(usize, usize)>,
        shift: usize,
    }

    impl StepModel for StubModel {
        fn clear_kv_cache(&mut self) -> Result<()> {
            self.clears += 1;
            Ok(())
        }

        fn forward_logits(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
            let len = input.dims2()?.1;
            self.seen.push((len, offset));
            let mut scores = vec![0.0f32; 8];
            scores[(offset + self.shift) % 8] = 10.0;
            Ok(Tensor::new(scores.as_slice(), &self.dev)?)
        }
    }

    #[test]
    fn timed_curve_clears_kv_cache_and_advances_offsets() {
        let dev = Device::Cpu;
        let prompt = Tensor::new(&[10u32, 20, 30, 40], &dev)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mut model = StubModel {
            dev: dev.clone(),
            clears: 0,
            seen: Vec::new(),
            shift: 1,
        };
        let (ttft, e2e, itls) = timed_curve(&dev, &prompt, 4, 5, &mut model).unwrap();

        assert_eq!(model.clears, 1);
        assert_eq!(model.seen, vec![(4, 0), (1, 4), (1, 5), (1, 6), (1, 7)]);
        assert_eq!(itls.len(), 4);
        assert!(ttft.is_finite() && ttft >= 0.0);
        assert!(e2e.is_finite() && e2e >= ttft);
    }

    #[test]
    fn timed_generate_clears_kv_cache_and_produces_gen_tokens() {
        let dev = Device::Cpu;
        let prompt = Tensor::new(&[1u32, 2, 3], &dev)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let mut model = StubModel {
            dev: dev.clone(),
            clears: 0,
            seen: Vec::new(),
            shift: 2,
        };
        let (ttft, tpot, e2e, decode) = timed_generate(&dev, &prompt, 3, 4, &mut model).unwrap();

        assert_eq!(model.clears, 1);
        assert_eq!(model.seen, vec![(3, 0), (1, 3), (1, 4), (1, 5)]);
        assert!(ttft.is_finite() && ttft >= 0.0);
        assert!(tpot.is_finite() && tpot >= 0.0);
        assert!(e2e.is_finite() && e2e >= ttft);
        assert!(decode.is_finite() && decode > 0.0);
    }
}
