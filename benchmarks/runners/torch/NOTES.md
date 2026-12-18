# torch + transformers runner notes (research 2026-06-12, transformers 5.27.1)

> Status: snapshot. Updated 2026-12-18 against `benchmarks/docker/Dockerfile`
> (Ubuntu 24.04 / CUDA 13.2.1, llama.cpp v1.2.0, vLLM 0.35.0, transformers 5.27.1, candle 0.11.1,
> tokenizers 0.23.2, LLVM 23.1.8, runpodctl v3.2.0, Python 3.12 venvs). The image is the source of truth;
> dated validation sections below keep their original environment notes.

The universal reference. Pinned at **transformers 5.27.1** (`torch 2.16.0+cu132`, `tokenizers 0.23.2`, Python 3.12 venv). Breaking changes introduced in **transformers v5.0.0** (2026-01-26) that still apply to the runner:

- `torch_dtype=` -> `dtype=` (default `dtype="auto"` reads config); guard on `transformers.__version__`.
- `AutoModelForVision2Seq` REMOVED -> `AutoModelForImageTextToText` (the VLM class for SmolVLM/LLaVA).
- `load_in_4bit`/`load_in_8bit` booleans REMOVED -> `quantization_config=BitsAndBytesConfig(...)`.
- AutoGPTQ dead -> **GPTQModel** (`pip install gptqmodel --no-build-isolation`).

## Pinned install (main v5 env)

Do not reinstall torch if the pod base image already ships a CUDA 13.2 (`cu132`) torch (it breaks pods).
In the bench image (`/opt/tf-venv`, Python 3.12), install with `uv pip install --torch-backend=cu132`
(resolving `torch 2.16.0+cu132`, requires a host driver supporting CUDA 13.2 / `min_cuda = 13.2`):
`transformers==5.27.1 tokenizers==0.23.2 accelerate optimum safetensors pillow huggingface-hub bitsandbytes`
(plus `sentencepiece protobuf pyyaml tqdm` for `convert_hf_to_gguf.py`), and
`gptqmodel==5.8.0 --no-build-isolation`. Freeze a lockfile on the first good pod (`pip freeze`) for true
reproducibility; validate with `pip check`.

## AWQ needs a SEPARATE venv

`pip install autoawq` force-downgrades transformers to 4.47.1, so AWQ rows run in their own venv
(`/opt/awq-venv`, `autoawq==0.2.9` + `transformers==4.47.1`), where the runner uses `torch_dtype=` (4.47
API). AutoAWQ is in maintenance; the v5-native alternative is llm-compressor / compressed-tensors (needs
re-quant, not loading existing AWQ repos). Keep AWQ isolated so the rest of the matrix stays on v5.

## Timing (CUDA is async)

- `torch.cuda.synchronize(device)` BEFORE t0 (drain prior work) and before t_end.
- Warmup one generation, THEN `reset_peak_memory_stats()` so timing + VRAM reflect steady state.
- TTFT via `TextIteratorStreamer` in a background thread: timestamp the first yielded chunk minus the
  pre-generate timestamp. The streamer is fed after a device->host token copy (a sync), so the first yield
  is a real first-token signal.
- TPOT / decode tok/s over the decode-only window `t_end - first_token_time`, divided by `n_out - 1`
  (prefill cost excluded). Streamer token counts are approximate (text re-encode); exact counts need a
  `return_dict_in_generate=True` pass.

## VRAM - report all three, NVML is the headline

`torch.cuda.max_memory_allocated` (undercounts: no CUDA context ~300-600MB, no cuBLAS workspace, no frag) <
`max_memory_reserved` (torch slab) < **NVML per-PID `usedGpuMemory`** (true process footprint). NVML is the
only fair cross-engine number (poot has no torch allocator). Poll `pynvml`
(`nvmlDeviceGetComputeRunningProcesses`, filter PID) at ~50Hz, keep max. The suite's external sampler does
this uniformly; the torch numbers are diagnostics.

## Precision / arch

- dtype: pass EXPLICIT dtype to match poot (don't trust "auto"). For GPTQ/AWQ the quant weights are fixed by
  the checkpoint; `dtype=` controls the surrounding compute (embeds/norms/KV/accumulate) - record
  `actual_dtype` + `quant_method` per row.
- GPTQ: auto-detected from config `quant_method: gptq` (gptqmodel backend), no code change, point at the dir.
- AWQ: auto-detected `quant_method: awq` (autoawq, separate venv).
- OLMoE: plain `AutoModelForCausalLM`, bf16, loads anywhere.
- **gpt-oss: MXFP4 only on sm_90+ (H100/B100); on 3090/4090/Ada it falls back to bf16 at ~4x memory (20B
  ~40GB+).** That is not a 4-bit run; record the caveat rather than comparing poot-mxfp4 to torch-bf16.
  Native MXFP4 needs a Hopper pod.
- SmolVLM: `AutoModelForImageTextToText` + `AutoProcessor`, bf16, inputs via `processor.apply_chat_template`.

Runner: `run.py` in this dir - streamer TTFT, cuda.synchronize timing, NVML peak, JSON last line on stdout.
Keep the version guard for the AWQ venv.

## First-pod validation (2026-06-12, RTX 3090)

- **`apply_chat_template(return_tensors="pt")` returns a DICT in transformers v5** - wrap with
  `return_dict=True` and move every entry to device (the runner does this). Validated: 52 tok/s bf16 decode
  on Qwen2.5-0.5B, transformers 5.11.0.
- **`device_map={"":0}` needs `accelerate`** (`pip install accelerate`). Add it to whatever env runs this.
- When sharing the vLLM venv for this runner, the venv brought transformers 5.11.0 + torch 2.11.0 - works.
