---
id: api
title: OpenAI-compatible API
sidebar_position: 5
---

# OpenAI-compatible API

`poot-serve` is an OpenAI-compatible HTTP server. A slow request never blocks new ones. Completions and chat run on the engine thread's one scheduling loop ([Continuous batching](./continuous-batching.md)); embeddings, rerank and LoRA administration use the same queue and metrics.

```bash
cargo run -p poot-serve --release -- /path/to/model
```

```bash
curl -i http://localhost:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16}'
# HTTP/1.1 200 OK
# {"id":"cmpl-9f2c...","object":"text_completion","created":1790000000,"model":"...",
#  "choices":[{"index":0,"text":" Paris. ...","finish_reason":"length"}],
#  "usage":{...}}
```

`/health` answers:

- `200` with `"status": "serving"` once the engine plan is prepared, with the backend, decode rows and positions it settled on;
- `503` with `"status": "stalled"` once the engine has had work for `--stall-timeout-secs` (default 60) with nothing completing, with the same backend, rows and positions and `seconds_without_progress`. A device call that never returns reads this way. A completed step, encode step or LoRA operation counts, and so does each entry the driver prepares while serving (for a LoRA change, reading and stacking the adapter share the first entry's window). The answer is `serving` again once something completes;
- `503` with `"status": "draining"` while a shutdown lets in-flight requests finish;
- `503` with `"status": "dead"`, a `cause` (`panicked` or `fault`) and a `reason` once the engine thread has ended.

`engine_loaded` is true while the engine thread runs. `/metrics` is JSON; `/metrics/prometheus` is Prometheus text.

## Endpoints

| Endpoint | Notes |
| --- | --- |
| `POST /v1/completions` | `prompt`, `max_tokens`, `stream`, `stop`, `n`, `logprobs`, `ignore_eos`, sampling, guided fields, `lora_adapter`. |
| `POST /v1/chat/completions` | `messages`, `max_tokens` or `max_completion_tokens`, `logprobs`/`top_logprobs`, `tools`/`tool_choice`, `response_format`, plus the completions fields. |
| `POST /v1/embeddings`, `POST /v1/rerank` | See [Embeddings and reranking](./embeddings-and-reranking.md). |
| `GET /v1/models`, `GET /v1/models/{id}` | One served model; an unknown id is 404. |
| `GET /v1/identity` | What the server runs on: build (`build_sha`, `build_profile`, `build_features`, `rustc_version`), model `family`, stored weight `precision`, `adapter`, `driver_version`, `checkpoint_digest` and `compute_dtype`. Read once at startup; 404 on a placement over several devices. |
| `GET`/`POST`/`DELETE /v1/lora_adapters` | See [LoRA adapters](./lora-adapters.md). |
| `GET /health`, `GET /metrics`, `GET /metrics/prometheus` | Engine health and metrics. |

A request that is invalid on its face is a `400` before the engine is asked. Errors are OpenAI-shaped: `{"error": {"message", "type", "code"}}`. Over-limit requests get `429` with `Retry-After` when `--rate-limit-rpm` is set.

### Request fields

On the four model routes, a field of the request body, `stream_options` or `response_format` set to `null` is the same as an absent one. A top-level field the route does not support is a `400` naming it, for example `suffix`, `tools` on `/v1/completions`, or `dimensions` on `/v1/embeddings`; so is an unsupported field of `stream_options` (which takes `include_usage` and the `include_obfuscation` value below) or of `response_format`. Unknown keys inside a message or a content part are ignored, so a client can send a reply's message back as it came.

A key named twice in one JSON object, at any depth, is a `400`. A value of the wrong type is a `400` naming its field. An error repeats only the start of a long name or value, and names at most 8 unsupported fields.

Two string fields are accepted and change nothing: `model` (the server serves one model, whatever name is asked for) and `user`.

Some fields of OpenAI's API are accepted with one value only, the one that asks for what the server does anyway. Any other value is a `400` naming the field and the accepted value.

| Field | Route | Accepted value | What the server does |
| --- | --- | --- | --- |
| `parallel_tool_calls` | chat completions | `true` | Returns every tool call parsed from an unforced reply, streamed or not |
| `store` | chat completions | `false` | Keeps no completion to read back |
| `echo` | completions | `false` | Returns the generated text without the prompt |
| `best_of` | completions | the request's `n` after clamping (`1` by default) | Returns every candidate it generates |
| `stream_options.include_obfuscation` | completions and chat completions | `false` | Adds no padding field to stream chunks |
| `return_documents` | rerank | `false` | Returns each result's index and score without the document |

`prompt` is one string; an array of strings or of token ids is a `400`.

### Replies

Every completion and chat reply has its own `id` and a `created` time in Unix seconds. All chunks of a stream carry the same `id`, `created` and `model`.

The text is what the model generated, up to the stop marker: nothing is trimmed, so leading and trailing whitespace stays. A streamed reply's pieces join to exactly the text of the same reply not streamed.

A stream ends with a usage chunk (`usage`, plus a `timing` extension, with empty `choices`) only when the request sets `stream_options: {"include_usage": true}`.

`logprobs` has the chat shape (`content`) on `/v1/chat/completions` and OpenAI's legacy completions shape on `/v1/completions`: `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`.

### Refused and clamped

A request invalid on its face is a `400` before the engine is asked:

- malformed JSON, a duplicate key, a value of the wrong type, an unsupported field or value, an unknown `lora_adapter`;
- an invalid guided-decoding constraint, malformed `tools` entries or `tool_choice` values, or image input the served model cannot take;
- `n` above the engine's rows, `logprobs` on a stream, or `top_logprobs` without `logprobs: true`;
- more than 10,000 `logit_bias` entries, or a `logit_bias` key that is not a valid token id within the served model's vocabulary;
- a sampling float (`temperature`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` or a `logit_bias` value) outside finite `f32` range, or out-of-range sampling bounds (`temperature < 0`, `top_p` or `min_p` outside `[0, 1]`, `repetition_penalty <= 0`);
- a `stop` string over 1,024 bytes, or `stop` strings totalling over 4,096 bytes;
- `ignore_eos` together with `stop`, a guided-decoding field, a `response_format` that constrains the output, `tools` or `tool_choice`.

`ignore_eos: true` (vLLM's field) generates to `max_tokens` whatever the model samples: an end-of-sequence token is an ordinary generated token and a chat's turn-end markers end nothing. Absent or `false` is the default behaviour. A request that ends early at the engine's own position limit still finishes with `length`.

`max_tokens` above 32,768, `logprobs` above 20 and more than 16 `stop` strings are clamped, not refused. `n` is clamped to 128 first, then refused with a `400` when it is still above the engine's rows.

### Sampling

Sampling runs on the device: temperature, top-k, top-p, min-p, the repetition, presence and frequency penalties, `logit_bias`, a guided-decoding constraint and the top-n `logprobs`. Only token ids (and the logprob values asked for) come back. A request without `seed` draws one from the operating system; a request with a `seed` is reproducible.

`presence_penalty` and `frequency_penalty` count generated tokens only, as in OpenAI's API. `repetition_penalty` also counts the prompt's tokens, as in Hugging Face's.

### Control tokens

A control token spelled in a message (contents, system prompts, tool definitions, image-chat text) is plain text: it cannot open a turn. Only the chat template's own text carries control tokens.

- A chat template that fails to render the conversation (it raises, spends its instruction budget, or prints more than its output budget) is a `400` naming the template error.
- Not covered: a template that builds a control token's text out of a message by string surgery.
- Not covered: image chats, whose prompt is tokenized with control tokens parsed.

### Engine errors

| Class | Status |
| --- | --- |
| The engine refuses the request (empty or too long prompt, unknown adapter) | `400` |
| This prepared engine cannot serve it (a shape or retention limit) | `503` |
| A fault of the device or the driver | `500` |

On a stream the `200` is already sent, so the class is the `code` of the closing error event, which carries no finish reason, usage chunk or `[DONE]`.

## Checkpoints

The model is a safetensors directory or a **GGUF** checkpoint (one file, or a split set named by any of its `-0000N-of-0000M.gguf` shards).

- A causal decoder of a registered family is served if compiling its graph for the chosen backend succeeds. A refusal names the equation and the missing capability.
- An embedding encoder or cross-encoder serves `/v1/embeddings` and `/v1/rerank`. So does a decoder whose family has an embedding pass.
- A checkpoint whose family has a vision front end also takes images; see [Multimodal](./multimodal.md).

[Supported models and formats](../develop/supported-models.md) lists the registered families.

<!-- generated:served-families:begin -->

Families the server starts, from the engine plan over each registered family's fixture checkpoint on the reference SPIR-V target:

`bert`, `bloom`, `deepseek2`, `deepseek3`, `deepseek32`, `deepseek4`, `gemma2`, `gemma3`, `gemma4`, `glm53_flash`, `gpt_oss`, `granite`, `idefics3`, `llama`, `minimax_m2`, `mpt`, `nemotron_h`, `olmo2`, `olmoe`, `phi3`, `qwen2`, `qwen2_5_vl`, `qwen3`, `qwen35`, `qwen3moe`, `qwen3next`, `smollm3`

Families the engine plan refuses:

- `qwen4exp`: refuses the paged serving shape: `PagedBlockedState`

<!-- generated:served-families:end -->
