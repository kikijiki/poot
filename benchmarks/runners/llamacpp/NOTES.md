# llama.cpp runner notes (research 2026-06-12, pin bumped to v1.2.0)

> Status: snapshot. Updated 2026-12-18 against `benchmarks/docker/Dockerfile`
> (Ubuntu 24.04 / CUDA 13.2.1, llama.cpp v1.2.0, vLLM 0.35.0, transformers 5.27.1, candle 0.11.1,
> tokenizers 0.23.2, LLVM 23.1.8, runpodctl v3.2.0, Python 3.12 venvs). The image is the source of truth;
> dated validation sections below keep their original environment notes.

llama.cpp moved from date-stamped `bNNNN` tags to semver releases (`v0.4.0`, 2026-09-04). Pin by tag: **`v1.2.0`** (earlier `v0.4.1` introduced `qwen4exp` from PR #27742 and the GDN normalization fix from PR #28068).

## Build needs the full CUDA toolkit (nvcc)

Unlike vLLM (prebuilt kernels) and poot/cudarc (dlopen the driver), llama.cpp compiles its own ggml CUDA
kernels with nvcc. So **build ON a `*-devel` pod** (e.g. `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`), not a
runtime/base image. cmake 3.21+, GCC 12+, host driver supporting CUDA 13.2 (`min_cuda = 13.2`).

```bash
export LLAMACPP_TAG=v1.2.0
git clone --depth 1 --branch "$LLAMACPP_TAG" https://github.com/ggml-org/llama.cpp.git && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"   # A100;A10/30xx;Ada/40xx;Hopper;Blackwell
cmake --build build --config Release -j"$(nproc)"
# build/bin/: llama-cli, llama-bench, llama-mtmd-cli, llama-quantize
```

(`-DLLAMA_CUBLAS=ON` is dead; use `-DGGML_CUDA=ON`. Always run with `-ngl 99` = all layers on GPU.)

## Metrics

- **llama-bench** (canonical, structured throughput). Separates pp (prefill) and tg (decode). `-o json`.
  A row with `n_prompt>0 && n_gen==0` -> pp tok/s = `avg_ts`; `n_gen>0 && n_prompt==0` -> tg tok/s =
  `avg_ts`. Keeps `samples_ts`/`stddev_ts`. **Excludes tokenization+sampling.** TTFT is NOT reported -
  derive `TTFT ~= n_prompt / pp_avg_ts` (a proxy, ignores tokenize + first-sample + launch).
  ```bash
  build/bin/llama-bench -m model-Q4_K_M.gguf -ngl 99 -p 512 -n 128 -r 5 -o json
  ```
- **llama-cli** (real e2e incl. measured TTFT proxy). Prints `llama_perf_context_print` to STDERR:
  `prompt eval time` -> TTFT proxy + prefill rate (`/ N tokens`); `eval time` -> decode (`/ N runs` +
  tok/s); `load time` (exclude); `total time` (e2e). Regex on the metric names. Use for measured TTFT.
- Use llama-bench JSON for throughput and llama-cli stderr for measured TTFT; do not mix them for one metric.

## Models: GGUF-only

Download a pre-quant GGUF (ggml-org / bartowski / unsloth) or convert:
`python convert_hf_to_gguf.py HF_DIR --outfile m-f16.gguf --outtype f16` then
`llama-quantize m-f16.gguf m-Q4_K_M.gguf Q4_K_M`. Decoder-only causal arches only.

- Qwen2/2.5/3 (+MoE), Llama, Mistral: fully supported.
- **gpt-oss: native MXFP4 GGUF** - load the published MXFP4 as the model's full-precision form (re-quantizing
  degrades the FFN). Native on Hopper/Blackwell; Ampere upcasts to bf16 at runtime. The best MoE baseline.
- OLMoE: converts but less proven on v1.2.0 - verify before relying; prefer gpt-oss as headline MoE.
- SmolVLM: supported via `libmtmd` / `llama-mtmd-cli`, needs model GGUF **+ an mmproj-\*.gguf** (vision
  projector). `llama-mtmd-cli -hf ggml-org/SmolVLM-Instruct-GGUF -ngl 99 --image x.jpg -p "..."`.
  **llama-bench does NOT benchmark the vision path** - VLM timing is stderr-only via llama-mtmd-cli.

## Precision matching = APPROXIMATE (k-quants, not GPTQ/AWQ)

llama.cpp quants are k-quants (`Q*_K_*`) / i-quants (`IQ*`), a different algorithm than GPTQ/AWQ. Match on
nominal bit-width, NOT algorithm:

- GPTQ-int4 -> closest `Q4_K_M` (~4.5bpw) - caveat: different quant algorithm, not bit-identical.
- AWQ-int4 -> `Q4_K_M` or `IQ4_NL`+imatrix - caveat: different algorithm.
- fp16/bf16 -> **`F16`/`BF16` GGUF directly** (no quantize step) - the fair full-precision anchor.

The suite runs a full-precision tier (F16/BF16 GGUF, comparable) and a 4-bit tier (Q4_K_M, labeled "k-quant,
algorithmically distinct from GPTQ/AWQ, matched on bit-width only"). Only bit-width parity is claimed.
gpt-oss MXFP4 is the one native match.

## VRAM

Report peak `nvidia-smi memory.used` during steady-state decode on a dedicated pod (the suite's external
sampler does this), cross-checked against llama.cpp's stderr buffer report (`CUDA0 model buffer size = ...`

- KV + compute). Always `-ngl 99`.

Runner: a `run.py` here wraps llama-bench (json) + llama-cli (stderr TTFT) and emits the suite JSON line.

## First-pod validation (2026-06-12, RTX 3090)

- **Use `llama-bench`, not `llama-cli`.** llama-cli enters interactive conversation mode for instruct
  models (prints `> ` prompts, loops on stdin EOF, hangs) even with `-no-cnv`. The runner uses
  `llama-bench -o json`; set `LLAMA_BENCH_BIN`. Validated: 456 tok/s f16 decode on Qwen2.5-0.5B.
- Build worked from the cuda12.4.1-devel image with `-DCMAKE_CUDA_ARCHITECTURES=86` (sm_86 = 3090).
- GGUF conversion: `python llama.cpp/convert_hf_to_gguf.py <hf_dir> --outfile m-f16.gguf --outtype f16`
  needs the `gguf` python pkg (ships in the vLLM venv). The runner finds the single .gguf in the model dir.

## Memory breakdown and marks

`llama-bench` prints no memory table, and loads, warms up and measures inside processes the runner cannot see into, so the
runner prints no `POOT_BENCH_MARK` lines and a row's load/inference split is the inferred one (`harness/memory_phases.py`;
the probe below runs first, so the last load the inference reads is still the measured one).

`memory_classes` comes from `probe_memory_classes`: one extra `llama-bench -v -r 1` of the deepest test of the run
(`-p 0 -n OSL -d MAX_ISL`), whose log lists every buffer llama.cpp allocates for that process: `load_tensors: <dev> model
buffer size`, `llama_kv_cache: <dev> KV buffer size` (`llama_memory_recurrent: ... RS buffer size` for state),
`sched_reserve: <dev> compute buffer size` (`llama_context:` in older builds). Device buffers are summed into weights, KV and
workspace; host buffers (`CPU*`, `*_Host`) are left out. Verified on llama.cpp 0.6.0 (Vulkan); the image's v0.4.1 log was not
available to check, so a build whose log lacks one of the three lines records a caveat and no breakdown. llama-cli's
`memory breakdown [MiB]` table (`common_memory_breakdown_print`, `-v`) has the same columns but is for llama-cli's own
context and batch (its compute buffer was 24 MiB against llama-bench's 77 MiB on Qwen3-0.6B), so it is not read.
