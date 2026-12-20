# candle runner notes (research 2026-06-12, candle 0.11.1)

> Status: snapshot. Updated 2026-12-18 against `benchmarks/docker/Dockerfile`
> (Ubuntu 24.04 / CUDA 13.2.1, llama.cpp v1.2.0, vLLM 0.35.0, transformers 5.27.1, candle 0.11.1,
> tokenizers 0.23.2, LLVM 23.1.8, runpodctl v3.2.0, Python 3.12 venvs). The image is the source of truth.

Rust peer. Pin published crates `=0.11.1` (candle-core / candle-nn / candle-transformers all on the SAME
version) + `tokenizers =0.23.2` (onig). Enable GPU with the `cuda` feature
(`candle-core/cuda` + candle-nn/cuda + candle-transformers/cuda). CUDA device is a runtime choice
(`Device::new_cuda(0)`), not a feature.

## Build needs nvcc (compiles .cu kernels) - like llama.cpp, unlike poot/vLLM

candle's `cuda` feature compiles CUDA C++ kernels at build time (`bindgen_cuda` on 0.11.x). A driver-only pod
cannot build it; use a CUDA 13.2.1 `-devel` image (`nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`) or install
the CUDA 13.2 toolkit (`--toolkit` only, driver already present). Set `CUDA_COMPUTE_CAP` to the pod GPU
(Ampere 80/86, Ada 89, Hopper 90, Blackwell 120) or the build guesses wrong. A pre-built binary can run on
a driver-only pod (host driver supporting CUDA 13.2, `min_cuda = 13.2`). Build on the pod, or build on a
toolkit host + scp the binary.

## Generation loop

`model.forward(&input, start_pos) -> [b,1,vocab]` (already narrows to last pos + applies lm_head). KV cache
internal; pass full prompt at step 0, 1 token after, advance via `start_pos`. `model.clear_kv_cache()`
between prompts (Llama recreates its `Cache` without reloading weights). Greedy selection runs
`logits.argmax(0)` on device and reads back only the 4-byte `u32` token id (avoiding a full-vocab D->H
copy and host CPU argmax loop per token). Load once: `VarBuilder::from_mmaped_safetensors(&paths, dtype,
&device)` (unsafe; handles sharded via the index.json file list).

## Timing / VRAM

Model weights are loaded once onto the GPU before warm-up and timed iterations; between passes only the KV
cache is cleared and `device.synchronize()` completes before `t0`. Prompt token tensors are uploaded once
per ISL outside the timed region. TTFT = Instant after `greedy_next_token()` at index 0 minus Instant before
first `forward()`. Per-token = consecutive post-argmax Instants for index>=1. `to_scalar::<u32>()` reads the
sampled token id to host (forces a sync) so the post-step Instant is accurate; still call
`device.synchronize()` at start + end. candle has no peak-VRAM API; poll NVML (`nvml-wrapper` crate,
`device.memory_info().used`, ~50-100ms, keep max). Run one engine per pod.

## Precision / arch gaps (confirmed from source)

- Precision: f32 / f16 / bf16 (DType, bf16 is the GPU default). GGUF k-quants supported
  (`quantized::gguf_file` + `ModelWeights::from_gguf`). **NO GPTQ, NO AWQ** (grep finds nothing).
- Arches SHIPPED: qwen2, qwen3, llama, mistral, mixtral, qwen2*moe, qwen3_moe, deepseek2,
  granitemoehybrid (+ quantized*\* variants).
- **NOT shipped (mark unsupported in the manifest):**
  - **SmolVLM / Idefics3** - candle's `smol` dir is SmolLM3 (text), not SmolVLM. VLM options that DO exist:
    LLaVA, Moondream, PaliGemma, Pixtral; Qwen3-VL only on git-main (not 0.10.2).
  - **OLMoE** - not in the MoE list (only mixtral/qwen\*\_moe/deepseek2/granitemoehybrid).
  - **gpt-oss** - not present.
- VLMs do NOT share the generic text `forward(input, offset)` loop; each needs its own image-preprocess
  runner. Out of scope for the text runner.

Runner: a small Rust bin in this dir (the loop above) emitting the suite JSON line; VRAM is left to the
harness external sampler. The quant baseline for candle is GGUF only, matched on bit-width with a caveat (as
for llama.cpp).

## Memory marks

The runner loads the model once and prints both `POOT_BENCH_MARK load_end` (after weights load and sync) and
`POOT_BENCH_MARK warmup_end` (after the first warm-up completes) on stderr so `harness/memory_phases.py`
cuts exact load vs inference memory peaks. It carries no `memory_classes` (candle reports no allocation
breakdown).
