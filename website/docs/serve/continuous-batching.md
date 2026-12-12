---
id: continuous-batching
title: Continuous batching and concurrency
sidebar_position: 9
---

# Continuous batching and concurrency

`poot-serve` runs every generation request through one scheduling loop on its engine thread. The loop drives the driver's `step` on the backend the engine plan chose (`wgpu`, `rocm`, `ptx` or `vulkan`, or a `--wide-device` split); there is no second loop per backend. [Speculative decoding](./speculative-decoding.md) is a draft policy of the driver, not a branch of the loop.

Each iteration of the loop:

1. takes the jobs the connection threads queued (their prompts are already tokenized);
2. releases every request whose client stopped waiting, streaming or not;
3. opens waiting requests, oldest first, while a row and KV room remain;
4. steps the rows that have work: decoding rows, and prefill rows within a per-step token budget so long prompts cannot stall decoding ones;
5. commits the tokens each row picked, up to an end-of-sequence token, a stop string or `max_tokens`, and streams each kept token.

## Admission

The driver reserves a request's KV blocks for its whole `max_tokens` when it opens the sequence. A running request is never starved and nothing is preempted; a request that finds no room waits for a running one to finish.

The queue is strict FIFO. A request at the head that finds no KV room waits for a running request to finish and holds the smaller requests behind it. A sequence that cannot fit even an empty pool is refused with the pool's capacity error instead of waiting.

Batch composition changes between steps without compiling anything: every step runs on a prepared entry sized for the engine's row capacity. `/metrics` reports `engine_compiles`, which stays constant once the first request has been served, except when a LoRA load prepares a new adapter generation.

## Chained decode

With `--decode-chain-steps N` (`2` to `255`), the engine prepares `N` chained decode entries per row count, chainable sampling head (greedy, plain draw, and penalized/biased draw), and loaded LoRA adapter generation. Whenever every scheduled row in a step is decoding without a guided-decoding constraint or logprobs, and every row has at least two tokens left before `max_tokens`, the loop runs `min(N, min_remaining)` decode steps back to back on the device behind one host wait, then commits and streams tokens up to the first end-of-sequence token, stop string, or `max_tokens`. Steps with any prefilling row, guided constraint, logprobs request, or single remaining token fall back to ordinary single-token decode automatically.

Chained decode is off by default: it reduces host-sync overhead on backends where per-step waits dominate (such as `wgpu` or discrete GPUs), at the cost of per-step activation memory and `N`-token bursts on streaming responses. It requires a single-device generative model whose decode runs on the device alone (tied embeddings, no hosted gather tables) and cannot be combined with speculative decoding.

## Cancellation and prefix reuse

- **Cancellation:** a client that disconnects ends its request within one step, streaming or not. The engine releases the sequence and registers the prompt prefix it had filled.
- **Prefix reuse:** a finished request registers its prompt's whole blocks in the prefix cache, and a later request with the same prefix reuses them. A model with recurrent state registers nothing. `/metrics` reports `prefix_registered_tokens`, `prefix_skipped_releases` and `prefix_cache_hit_rate`.

## When the engine fails

- A step the driver refuses before running fails only the requests of that step; serving goes on.
- A step that may have been half applied (a device fault, a poisoned device) fails every request, and the engine is dead: `GET /health` answers `503` with `"status": "dead"`, the cause (`panicked` or `fault`) and the reason.
- A step that never returns (a hung device) leaves the engine thread alive. Once the engine has had work for `--stall-timeout-secs` with nothing completing, `GET /health` answers `503` with `"status": "stalled"`. The server does not restart itself: a supervisor that probes `/health` decides.
- During shutdown `/health` answers `503` with `"status": "draining"` while in-flight requests finish.

`--rows` and `--max-seq` set the requested row count and context length; the engine plan halves them if needed to fit the device ([Configuration](./configuration.md)).
