---
id: configuration
title: Configuration reference
sidebar_position: 13
---

# Configuration reference

The command-line options of `poot-serve`. Every setting is a flag: no environment variable selects a mode or a limit, and a value that does not parse stops startup. `POOT_MODELS_DIR` only locates the default model directory when no path is given. Batch size and context length are fitted to the device by the engine plan. See [Serving](./index.md) for what the server does.

## CLI

| Flag / argument | Default | Notes |
| --- | --- | --- |
| `MODEL` (positional) | `qwen2.5-0.5b` under `POOT_MODELS_DIR` | Safetensors directory or `.gguf` file. Without a path, `POOT_MODELS_DIR` must be set; otherwise startup fails. |
| `--mmproj FILE` | off | Sidecar GGUF multimodal projector (`clip` `qwen3vl_merger`) for a GGUF checkpoint. Refused for a directory checkpoint, whose own vision towers, when it has them, sit beside its text weights. See [Multimodal](./multimodal.md). |
| `ADDR` (positional) | `127.0.0.1:8080` | Bind address. |
| `--backend` | `auto` | `wgpu`, `rocm`, `ptx`, `vulkan`, `vpu`, `xdna` or `auto`. `auto` opens PTX if a CUDA device opens, else ROCm if an HSA GPU agent opens, else wgpu, never an NPU, and never falls back after a refusal. A backend whose device is absent is refused at startup, as is an NPU in a build without its feature. `vulkan` fits the workload to the free memory `VK_EXT_memory_budget` reports and is refused on a driver without it. See [Picking a backend](./choosing-a-backend.md). |
| `--wide-device DEVICE` | off | Experimental: split the model by step width over a second device. Prompt pieces of at least `--wide-from` tokens per row run on `DEVICE` (`wgpu`, `rocm`, `ptx`, `vulkan`, `vpu` or `xdna`; not `auto`); `--backend`'s device runs the narrower ones, each prompt's last token and every decode step, and does all the sampling. See [Width split](../architecture/npu.mdx#width-split). |
| `--wide-from TOKENS` | with `--wide-device` | The fewest tokens per row of a step the wide device runs. At least 2. |
| `--wide-step-widths W,...` | with `--wide-device vpu` or `xdna` | The step widths the NPU is configured for, rows times tokens, each a power of two. Only an NPU (`vpu` or `xdna`) takes them. |
| `--wide-blob-cache DIR` | with `--wide-device vpu` | The directory the Intel NPU keeps its compiled graphs in, so a later start loads them instead of compiling. It holds code the device runs, so it must be yours alone: absent, it is created with mode `0700`; a symlink, another user's directory or one that gives anyone else any permission stops startup, as does one that takes no new file. A graph unused for 30 days is compiled again. Only the Intel NPU takes it. See [Blob cache](../architecture/npu.mdx#blob-cache). |
| `--placement` | `single` | `single`, `pipeline:ORD,ORD,...` (one layer stage per GPU ordinal) or `tensor:ORD,ORD,...` (one tensor-parallel rank per ordinal). A group needs two or more distinct ordinals and a backend whose devices copy to one another (today `ptx`). See [Tensor parallelism](./tensor-parallelism.md). |
| `--draft-lookup NGRAM:K` | off | Speculate by prompt lookup: match the last `NGRAM` tokens against earlier text and propose up to `K`. |
| `--draft-model PATH:K` | off | Speculate with a draft model loaded from `PATH`, `K` tokens a round. Split at the last colon, so `PATH` may contain colons. |
| `--draft-mtp K` | off | Speculate with the served model's own multi-token-prediction layer, `K` tokens a round. |
| `--decode-chain-steps N` | off | Chain up to `N` plain decode steps on the device behind one host wait (`2` to `255`). Runs when every active row is decoding with no guided constraint and no logprobs; shrinks to remaining tokens and falls back to single-token decode automatically. Each chain step adds prepared entries per chainable head (and per LoRA adapter); a depth whose prepared entries exceed the engine's 256-entry cap is refused at startup. |
| `--chat-template JINJA` | off | Render chats through this jinja template instead of the model's own. |
| `--chat-template-file FILE` | off | Read the jinja chat template from `FILE`. |
| `--rows N` | `4` (decoder), `32` (encoder) | Concurrent sequences of a generative model, or texts per request of an embedding or reranking model. At least 1. |
| `--max-seq N` | `4096` | Positions per sequence, or tokens per text of an embedding or reranking model, capped at the model's own limit. At least 1. |
| `--prefill-chunk TOKENS` | auto (`<= 512` at `--rows > 1`, `<= 2048` at `--rows 1`, LLC/MoE-capped) | Widest prefill piece, in tokens, of a generative model: a positive multiple of the model's prefill granule, at most the effective `--max-seq` (after model and paged-granule alignment). Without it, the engine plan bounds concurrent decode tail latency at `512` tokens when `--rows > 1` (`2048` when `--rows 1`), caps the ceiling by the device's last-level cache and MoE sparsity when known, and halves the chunk down to `128` tokens before shrinking `--max-seq` or `--rows` when device memory is tight. Refused for encoder-only models. |
| `--expert-pool ROWS` | off | Page every routed expert table through a pool of `ROWS` resident rows per layer. |
| `--hosted-weights POLICY` | `auto` | How off-device hosted weight tables (such as large token or per-layer lookup tables) use host memory: `auto` (pre-populate clean file-backed pages in RAM when available host and cgroup memory cover the table, device allocations and safety headroom, else `stream`), `resident` (always pre-populate clean file-backed pages at load and gather rows from the mapping with no per-step file reads), or `stream` (drop the table's page cache at load and read only the touched rows per step by positional file reads). |
| `--low-ram` | off | Shorthand for `--hosted-weights stream`: keep off-device hosted weight tables out of resident host memory. Refused with `--hosted-weights resident` or `--hosted-weights auto`. |
| `--kv-dtype DTYPE` | model's preference, else `f16` | What the KV cache stores: `f16`, `bf16` or `f32` (the exact reference, twice the bytes). Attention computes in f32 either way. See [KV cache storage dtype](../architecture/attention.mdx#storage-dtype). |
| `--matmul-precision POLICY` | `narrow` | How contraction and attention operands are read: `exact` (as the graph declares them), `narrow` (rounded to the target's matrix-unit dtype on the ops a matrix unit runs faster than the exact schedule, accumulated in f32; decode GEMVs stay exact), or `q8_1` (opt-in Q8_1 quantized-activation integer contractions for eligible integer block-quantized weights on targets with int8 matrix units or integer dot product; decode GEMVs stay exact and other ops follow `narrow`). A target without the required hardware units runs `exact` whichever is asked; pass `exact` for the graph's own precision. See [Operand precision](../architecture/graph-ir.mdx#operand-precision). |
| `--check-ranges` | off | Debug aid for a `narrow` run: find where it leaves f16's range. Every operand rounded to f16 gets a check, and a step with an element beyond f16's range fails with a validation error naming the first operation, its layer and the operand (`f16_range.3.l17.attention.query`) instead of a non-finite logit. It costs a reduction per checked value and a readback per step, so leave it off when serving. See [Operand precision](../architecture/graph-ir.mdx#operand-precision). |

Refusals at startup:

- Any `--` option not listed here.
- More than one of the three draft flags.
- A draft flag for a model whose recurrent state advances in granules of more than one token, or for a draft model with recurrent state.
- `--draft-lookup` or `--draft-model` values that are not positive integers, a draft model that does not load, or a draft the target cannot verify (larger vocabulary, different token ids, fewer positions).
- `--mmproj` with a directory checkpoint, or a sidecar projector the model schema does not match.
- `--draft-mtp` for a model with no MTP layer, with adapters, over a device group (`--placement pipeline:` or `tensor:`), or under a width split (`--wide-device`). See [Speculative decoding](./speculative-decoding.md#what-is-refused).
- `--decode-chain-steps` outside `2..=255`, combined with any draft flag (`--draft-lookup`, `--draft-model`, `--draft-mtp`), over a device group (`--placement pipeline:` or `tensor:`) or width split (`--wide-device`), on an encoder-only model, on a model whose decode program is host-fed (separate untied embedding/output tables or hosted gather tables), or at a depth whose prepared entries exceed the engine's 256-entry cap.
- `--placement` groups on a backend whose devices do not copy to one another, and a GPU that cannot hold its share (the error names it).
- `--wide-device` with `--placement`, without `--wide-from`, with `--wide-from` below 2, or naming `auto`; `--wide-device vpu` without both `--wide-step-widths` and `--wide-blob-cache`, `--wide-device xdna` without `--wide-step-widths`, a blob cache directory that is not private to its owner or takes no new file, step widths for a device that is not an NPU, or a blob cache for a device other than the Intel NPU; a split over two devices that each have memory of their own when either reports no physical PCI address; a model either device of the split refuses; a draft model, `--draft-mtp`, an embedding request or a LoRA adapter under a split.
- `--chat-template` with a value that has no jinja syntax (poot has no built-in templates), a template that does not compile, or a vision-language checkpoint. A template that fails to render a conversation answers that request with an error, never another format.
- `--expert-pool` on a model with no routed experts, or `ROWS` outside the range from the experts one token selects (inclusive) to the model's expert count (exclusive).
- `--prefill-chunk` on an encoder-only model, with a value that is not a positive multiple of the model's prefill granule, or above the effective `--max-seq`.
- `--hosted-weights` with a value other than `auto`, `resident` or `stream`, or `--low-ram` combined with `--hosted-weights resident` or `--hosted-weights auto`.
- `--kv-dtype` with a value other than `f16`, `bf16` or `f32`, and `bf16` on `wgpu` or `vulkan` (SPIR-V has no bf16 type).
- `--matmul-precision` with a value other than `exact`, `narrow`, or `q8_1`.

When device memory is tight on a generative workload, the memory fit first halves the prefill chunk down to a floor of 128 tokens (clamped to `--max-seq` and aligned to the prefill granule), and only then halves `--max-seq` (to a floor of 128) and `--rows` until the workload fits. `/health` reports the `rows` and `max_seq` it settled on.

The listener opens once the model is prepared on the device, so a client gets connection refused while the server starts. Encode shapes are fitted and prepared before then, so a request never compiles or allocates on the device. A model that does not fit stops startup with the capacity error.

`/health` is then `200` with `"status": "serving"` and the `backend`, `rows` and `max_seq` the plan settled on.

Logging uses `RUST_LOG` (default `info`). Each tracing span it enables logs its duration when it closes; the driver's steps and the executor's compiles, recordings and replays are `debug` spans (`RUST_LOG=info,poot_llm=debug,poot_executor=debug`), so the default level logs none. `SIGINT`/`SIGTERM` stop accepting connections and drain in-flight requests.

```bash
cargo run -p poot-serve --release -- ~/models/bge-small-en 0.0.0.0:8080
```

## HTTP and administration

| Flag | Default | Purpose |
| --- | --- | --- |
| `--rate-limit-rpm N` | `0` (disabled) | Fixed 60 s window per peer IP on every POST. GETs are not limited. |
| `--lora-admin-key-file F` | unset | File holding the bearer token (one line) for `/v1/lora_adapters`, on loopback too; a file keeps the key out of `ps`. See [LoRA adapters](./lora-adapters.md). |
| `--max-connections N` | `4096` (`0` = unlimited) | Cap on simultaneous connection-handler threads. |
| `--max-pending-requests N` | `256` | Model requests admitted at once. One more gets `429` with `Retry-After`. At least `1`. |
| `--max-receiving-requests N` | `64` | Admitted requests reading their body at once. One more gets `429` with `Retry-After`. At least `1`. |
| `--max-queue-wait-secs N` | `60` | Seconds an admitted generation request may wait for the engine; then `503`. At least `1`. |
| `--stall-timeout-secs N` | `60` | Seconds the engine may have work with nothing completing before `/health` answers `503` `stalled`. Every completed step, encode step, LoRA operation and prepared entry counts, so this bounds one step, or one entry compile and add (plus reading and stacking an adapter before the first), not a whole operation. At least `1`. |
| `--max-body-mib N` | `4` | Largest request body, in MiB, of every route but a chat on a server that takes images. Larger gets `413`. |
| `--max-image-body-mib N` | `64` | Largest request body, in MiB, of a chat on a server that takes images. |
| `--request-timeout-secs N` | `30` | Seconds from accept for the whole request to arrive; slower gets `408`. At least `1`. |
| `--write-timeout-secs N` | `30` | Seconds one response write may take. At least `1`. |
| `--drain-timeout-secs N` | `30` (`1` to `86400`) | Shutdown drain time before in-flight requests are cancelled. |

Request headers are capped at 64 KiB. A POST must carry `Content-Type: application/json`, a `Content-Length`, and a `Host` that names the listener (`localhost`, its loopback address, or its bound address; a wildcard listener checks only the port). A request with `Transfer-Encoding`, a malformed or repeated `Content-Length`, or a body that is not UTF-8 gets a 4xx before it reaches the engine. The `/v1/lora_adapters` routes get the same `Host` check. poot does not validate API keys for inference.

## Device timing

By default the server keeps cumulative counters only. `--device-timing` asks the device for per-dispatch timestamps and keeps bounded detail. It changes how work is submitted, so a run with it is diagnostic and not throughput evidence. A device that cannot take timestamps (a wgpu adapter without timestamp queries, a raw Vulkan queue without them) stops startup with an error. Raw Vulkan times up to 4096 dispatches in each recorded stage; a step with a longer stage reports its device time as unknown.

| Flag | Default | Purpose |
| --- | --- | --- |
| `--device-timing` | off | Request device timestamps and retain bounded per-dispatch detail. |
| `--timing-max-steps N` | `4096` | Most steps whose detail is retained (`1` to `16384`). |
| `--timing-max-dispatch-records N` | `65536` | Most per-dispatch records across those steps (`1` to `262144`). |
| `--timing-max-in-flight-queries N` | `64` | Most timestamp queries in flight at once (`1` to `4096`). |
| `--timing-sample-every N` | `1` | Collect detail for one of every `N` steps. |

The bound flags need `--device-timing`; zero and values over a bound stop startup. `/metrics` reports `device_timing`: the step count, the host wall, the device time (`null` when unmeasured, never `0`), whether the detail is `complete`, `sampled`, `truncated` or `unavailable`, and whether collecting it perturbed submission. `/metrics/prometheus` carries the same figures; its device-time series is absent when the device time is unknown.
