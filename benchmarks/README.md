# poot benchmark suite

Cross-framework LLM inference benchmarks: run the same model through poot and a set of baseline engines on
the same GPU, measure latency / throughput / VRAM / host memory with one uniform method, and store the
results so poot's performance can be tracked over time. The headline is a **context-degradation curve** -
how each engine's decode speed changes as the KV cache grows.

The harness measures single-stream decode (see "Single-stream only"); the point is a reproducible number
that shows where poot stands and whether an optimization moved it.

Baselines: **candle** (Rust peer), **PyTorch + HF transformers** (reference), **vLLM** (production
server), **llama.cpp** (GGUF/edge). Precision is matched per model where the baseline supports it; every
gap is recorded as a caveat in the results.

## Results + tracking progress over time

Every run is a snapshot under `results/<run-id>/` (`env.json` + `results.jsonl` + `report.md`),
and **`results/INDEX.md`** is the progress index. The committed sets are kept outside this repository (see "Where the results
live" below). The report tool renders the degradation curve
(decode tokens/s and TPOT vs context length, per engine). `bench compare --baseline <runs> --candidate
<runs>` decides whether a change moved a number: each side is 5 repeats of the same matrix (see "Compare two
builds"). The index is generated from the snapshots: regenerate it with `bench index` after each new run;
the harness tests fail when `results/INDEX.md` differs from what `bench index` writes.

A committed row states its build, profile, adapter, driver and checkpoint digest, and its precision is what the
loaded store holds (the identity contract); the harness tests accept only rows that carry it.

## Layout

```
benchmarks/
  manifest.toml        the model x framework x scenario matrix (what gets benchmarked; precision per cell)
  grid.toml            the standing grid: the cells the Performance page must show (machine, model, engine, scenario),
                       each verified, pending or not run with a reason (`just grid-check`, `--strict` at release)
  runners.toml         how the harness invokes each runner (argv templates, env-overridable binaries)
  prompts/             fixed prompt + image inputs (short.txt, long.txt, test-image.jpg)
  schema/              result.schema.json - the one record shape every row conforms to
  pyproject.toml       the harness deps (uv); requirements are light (pynvml, psutil) and degrade gracefully
  harness/
    bench.py           the orchestrator CLI: matrix / run / report / compare / index
    grid.py            the grid's completeness check against website/src/data/performance.json
    observer.py        the external sampler (uniform VRAM + RSS, cut into load and inference at the runners' marks) every runner is wrapped with
    memory_phases.py   the mark protocol, the exact split and the inferred split of a stored run
    fixtures/          a synthetic run snapshot for the hermetic `report` self-check
    tests/             the harness's own tests (`just test-bench-harness`, part of the model-free gate)
  runners/
    poot/              the poot runner: root-workspace crate `poot-bench-runner`, one measure loop over
                       the ptx, rocm, wgpu and vulkan backends
    candle/  torch/  vllm/  llamacpp/    one runner + a NOTES.md (pinned versions, gotchas) each
    serve/             the serve-throughput scenario: one stdlib load client and the runner that starts each
                       engine's server for a cell; its NOTES.md holds the prior art
  setup/               per-framework, pinned, on-pod install scripts (the "pull everything" part)
  docker/              the pre-baked image: Dockerfile (bakes the 5 engines, sm_80 + sm_86) + README
  flake.nix            a separate devshell with the image build/push tooling (podman, skopeo, gh, uv)
  justfile             image-build / image-smoke / harness commands (run in `nix develop`)
  results/             git-ignored recording root of a run: results/<date>-<gpu>-<sha>/{env.json,results.jsonl,report.md}
```

## Where the results live

The committed result sets are not part of this repository. One setting, `POOT_BENCH_RESULTS`, names the directory that
holds them, and every harness tool and the orchestrator resolve it the same way (`harness/results_root.py`):

- a run that records new sets (`bench run`, `bench index`, the orchestrator) writes to `$POOT_BENCH_RESULTS`, by default
  `benchmarks/results/` in this checkout (git-ignored), so a fresh sweep needs no setup;
- a tool that reads the committed baseline (`perf_page.py`, `performance_bank.py`, `bench compare-committed` and so `just bench-compare` and
  `just test-bench-harness`, and the harness tests) reads `$POOT_BENCH_RESULTS`, by default the archive: the first sibling
  directory of this repository that holds `projects/poot/benchmark-results`
  (`<repository parent>/*/projects/poot/benchmark-results`). `python3 benchmarks/harness/results_root.py` prints the path
  it resolved. The bank's receipts, registry and ceilings are the `performance-bank` directory beside that results root, so
  one archive checkout serves both.

A baseline that cannot be found fails with every lookup it tried; nothing falls back to an empty result. To compare fresh
sets with the baseline: `just bench-compare '' benchmarks/results/<run>-r1 ...`. To publish new sets, add the run
directories to the archive and regenerate `INDEX.md` and the Performance page (`just perf-page-regen`).

## The website's headline numbers

The limitations on the status page (`website/src/data/status.json`) state numbers against llama.cpp. `harness/headline_claims.py`
derives each of them from `website/src/data/performance.json` and fails `just test-bench-harness` when a stated number differs
(`--list` prints every derivation). The pairing rule, which the script's docstring also holds:

- Only `latest`, verified, single-stream points count (no superseded set, no serve-throughput point).
- A cell is `(hardware, backend pair, model, input length)`. The pairs are poot Vulkan with llama.cpp Vulkan, poot ROCm with
  llama.cpp ROCm, poot PTX with llama.cpp CUDA; a framework is never paired with another backend.
- Precision is not part of the cell: each engine runs the precision it supports (bf16 against f16, q4_k against q4_k_m, and on
  qwen4-35b-a3b-q6 poot q6_k against llama.cpp q6_k_xl). The list output names both.
- A side with several `latest` points is the median of their medians.
- Decode ratio is llama.cpp tok/s over poot tok/s; first-token ratio is poot ms over llama.cpp ms; memory ratio is poot peak VRAM
  over llama.cpp's, in the `inference` scope. Above 1 is poot behind.

A claim the data do not reproduce is declared in `known-claim-gaps.toml` with the number the data give; it passes only while the
data give that number, and an entry whose claim reproduces again fails, so the entry is deleted with the prose fix.

## The measurement contract (why the numbers are fair)

**Page cache.** Before every cell, whichever engine it is, the harness reads the model's whole weights set (every
shard of a split GGUF, every file of a checkpoint directory) to the end (`harness/page_cache.py`), so each engine
starts warm and the result does not depend on which engine ran before: llama.cpp's lazily mapped 27 GiB Flash-Next
embedding table measured 12.1 s to first token on a cache the streamed loader had left cold and 3.2 s on a warm one
(POOT-1510). The row records `page_cache` (state, files, bytes and the `major_faults` of the cell's process tree); a
set larger than the available memory is refused with a typed reason instead of run; `compare` marks a cell unverified
when a warm repeat took more than `UNEXPECTED_MAJOR_FAULTS` faults. A cold start would be its own labelled scenario.

**Host load.** A short measurement on the host's launch path is a CPU-contention measurement too: Flash-Next on llama.cpp
ROCm took 400 ms for 128 tokens on a quiet Strix Halo, 432 ms with 12 of 32 CPUs busy elsewhere and 545 ms with all
32, wherever the busy work ran (POOT-1523). Every supported cell therefore runs behind `harness/host_load.py`, for
every framework and backend: the host must be quiet before it starts (`bench.py quiet`, which a sweep runs before it
takes the device locks), and the CPU that user processes outside the cell's tree use is metered in 1 s windows
(kernel threads are the cell's own page-cache work and do not count). A window above 10% of the machine, which
is under half the 10% noise band at the measured 0.35% per point, discards the attempt and reruns the cell, at most 3
times; the row's `host_load` records the windows' mean and maximum, the load average and the number of discards with
their loads. A cell that never runs quiet is an error row. Pinning the process to cores does not help and is not done.

**Contention (POOT-1508).** The same meter records, per repeat, `MemAvailable` before and after the cell (`mem_available_before_bytes`, `mem_available_after_bytes`), the advisory lock holders of `/tmp/poot-gpu.lock` and `/tmp/poot-heavy.lock` before and after (`host_load.device_locks`), and who else used the GPU: `gpu_busy_percent` before and in
every window, the engine time each foreign process holds (`/proc/<pid>/fdinfo`, `drm-engine-*`), the top consumers by
process name in the first and last window, and every foreign process that started during the repeat. A window with a
foreign GPU share over 5% (half the 10% noise band at a slope of at most 1), a foreign CPU share over 10%, or a foreign
holder on a device lock makes the repeat `contended`; the names and the shares they held are in `host_load.contention`. A CPU-contended attempt is
discarded and rerun as above; a GPU-contended or lock-contended one is kept and marked, and `compare` reports the cell unverified naming the
repeat and the contender (it is not dropped or reweighted). The Performance page excludes such a cell likewise.

**Private runner.** `bench run` copies every repository-built runner once, before the first cell, and measures the copy:
other lanes rebuild the shared binary and kache can restore a stale build, which labelled rows `-dirty` with a second
checksum. Each row carries `binary_sha256` (the copy that ran) and `staged_sha256` (the digest recorded at staging);
publication refuses a row whose two differ and one whose `build_sha` ends in `-dirty`.

**Thermal start gate (POOT-1523).** Before every attempt of every cell (`harness/thermal.py`) the GPU and CPU must be at
or below their start limits, `throttle point - 22 C`: the throttle point is the driver's `temp1_crit` where hwmon reports
one and otherwise the temperature at which the Strix Halo shader clock was seen to fall (87 C GPU, 89 C CPU), giving 65 C and
67 C. The wait holds no lock; the harness takes the GPU and heavy locks (`--hold-locks`) only after it, re-checks the
temperatures under them, and an attempt that does not cool within `--thermal-timeout-s` is an error row with the
reason `thermal-never-cooled`. The row's `thermal` records the limits, the temperatures at the start, end and peak, the
shader clock range and `throttled`; `compare` reports a throttled cell unverified. A host with no sensors records
`available: false` and is not gated.

**Short passes.** A first-token pass under 2 s needs timed evidence for every framework (`harness/short_pass.py`): iterations spanning 20 s, or at least three flat to 10% of their median. The harness discards and reruns an attempt that has neither, and `bench short-passes` lists the committed points that predate the rule. llama.cpp's runner repeats a short pass for the window after discarding the suite's warm-up passes (its ROCm build stalls for seconds after loading while the kernel compacts memory; see `runners/llamacpp/run.py`).

The metric definitions follow MLPerf Inference, vLLM `bench serve`, NVIDIA GenAI-Perf, and Anyscale LLMPerf.

**Scenario `decode-curve`.** For each context length ISL in {128, 512, 2048, 8192, 16384, ...}, prefill
exactly ISL tokens, then decode a fixed small OSL (large enough for a >1s window and a stable per-token
rate). The curve of decode speed vs ISL is the result. (`decode-128` / `prefill-1k` remain as single-point scenarios.)

**Work-matched, tokenizer-neutral input.** Each engine is driven with exactly ISL _synthetic random
in-vocabulary tokens_ (no chat template), so every engine processes the identical token count. The same
text tokenizes to different counts per engine (a ~50% gap has been measured), so the suite fixes tokens, not text. Random tokens also defeat prefix caching, which is disabled anyway (it injects
order-dependent TTFT variance).

**Metrics, identical across runners, prefill separated from decode:**

- **TTFT** = request start to first generated token. The one-time prefill cost; grows with ISL.
- **ITL_i** = gap between decode token i-1 and i. Reported as p50 / p90 / p99.
- **TPOT** = mean ITL = (last token - first token) / (OSL - 1), prefill EXCLUDED and post-token cleanup
  EXCLUDED. (MLPerf/Anyscale convention; the `OSL-1` denominator is stated in output, not vLLM's historical
  `OSL`.)
- **Finish** = completion minus the last token's delivery: cleanup after the last token. It changes E2E and
  never TPOT. **E2E** = TTFT + sum(ITL) + finish for every request, checked per request from the raw,
  unrounded boundaries (rounding is for display only). Zero tokens: no TTFT or ITL, everything is finish. One
  token: TTFT and finish, no ITL. A request that stops before the requested length is an early stop; it
  cannot supply exact-work timing.
- **Steps** = executor steps a request cost. Prefill yields token 1 and each decode step one more, so a
  request that delivered N tokens cost at least N steps; fewer means a token was computed outside its
  request (hidden in warmup) and the request is refused.
- **Decode tokens/s (steady state)** = 1000 / median TPOT_ms, the headline decode number. Not
  `gen_tokens / e2e`, which folds the one-time prefill into the per-token rate.
- Report medians, not just means: a summary over fewer than 20 samples is the median with the observed range
  (min/max), because "p99" of five iterations is the largest sample, an interpolation and not a tail estimate;
  p90/p99 appear from 20 samples on (the token-weighted ITL stream has hundreds). Windows are kept >1s (sub-second windows are
  dominated by startup / CUDA-graph warmup / clock resolution). CUDA-async engines synchronize at the same
  points (after prefill for TTFT, around each decode token for ITL, after the last for e2e) or the
  per-token timing is wrong.

**Single stream, and serve.** Every scenario but one has one request in flight. The `serve-throughput` scenario is the
exception and is its own kind of cell (below): an engine's server under streaming requests at concurrency 1, 4 and 16.

Memory is NOT self-reported. The harness wraps each runner with `observer.py`, which samples total device
VRAM (NVML, else `nvidia-smi`; on an AMD device the amdgpu sysfs `mem_info_vram_used` + `mem_info_gtt_used`, with power from hwmon `power1_average`) and the host memory of the process tree (a /proc walk of the descendants: `VmRSS` split into `RssAnon`, the heap and staging buffers, and `RssFile`, a mapped checkpoint and libraries) at a fixed interval, keeps the
peaks, and stores the 1 Hz trace (`util_series`). The lifetime peaks (`peak_vram_bytes`, `peak_rss_bytes`, `peak_rss_anon_bytes`, `peak_rss_file_bytes`) include
loading the checkpoint (file-backed pages of the mapped file; staging buffers). What the
reports, `results/INDEX.md` and the Performance page chart is the **peak at inference**: the highest host and GPU memory after the
model is loaded and the warmup request has run (allocator, KV cache and kernels at steady state), with the **load peak** stated
beside it. The runners that load a model once (poot, transformers, vLLM) print two marks on stderr on their own wall clock,
`POOT_BENCH_MARK load_end <unix seconds>` when the model is loaded and `POOT_BENCH_MARK warmup_end <unix seconds>` when the first
warmup generation is done (`harness/memory_phases.py` defines the line). The observer keeps every sampler tick (50 ms by
default) with its wall-clock time and cuts it at those marks, so the load peak (everything up to `load_end`) and the inference peak
(everything after `warmup_end`) are exact: the result row's `memory_phases` holds the peaks of each part, with the host figure
split anonymous/file-backed and the device figure in VRAM+GTT. Two runners cannot mark: candle rebuilds the model in every request, and
llama-bench loads, warms up and measures inside processes the runner cannot see into. A stored run from before the marks, or
one of those two, has only the 1 Hz trace, and its split is inferred from it as before: the load ends at the
engine's recorded `preparation.open_ms`, else at the last fall of host RSS by a quarter of its peak (llama.cpp restarts per
context length, so the last load bounds the window), and the warmup adds the duration of the manifest's `warmup_iters` requests of
the first context length. A run with no boundary keeps its lifetime peak and is labelled "includes load".

The device memory is also stated **by buffer class**, from the engine itself (`memory_classes` in the row): poot counts its live
device buffers by role and reports each class's peak (`weights_bytes`; `kv_bytes`, the KV cache and recurrent state;
`workspace_bytes`, intermediate values, step inputs and outputs and metadata; `staging_bytes`, the buffers that bridge host
transfers), and the llama.cpp runner reads the same three columns of llama.cpp's memory breakdown (model, context, compute) from a
separate `llama-bench -v` run of the largest context, made before the measured invocations (`llama-bench` itself prints no table,
and `llama-cli`'s table is for its own batch size, whose compute buffer differs). A build whose log lacks any of the three
lines gives a caveat and no breakdown, never a partial one. The classes' peaks need not fall at the same moment, and the
engines count differently (poot's staging and llama.cpp's host-side buffers are outside the weights/KV/workspace columns),
so the page puts weights, KV and workspace side by side and does not sum them.
Self-reported numbers do not compare across engines (torch's
allocator, vLLM's KV pool, and llama.cpp's buffer report measure different things). The
assumption is **one engine per GPU, GPU otherwise idle**, so "peak device used minus the pre-launch
baseline" is the footprint. Run one cell at a time on a dedicated pod.

Each local cell runs in its own POSIX session. If the cell timeout expires or the observer is interrupted,
the observer sends `SIGTERM` to that session's process group, escalates to `SIGKILL` after a grace period,
and reaps the runner after final group signaling. Normal completion also closes the group before reaping its
leader. Sampling runs in a separately reaped worker session, so a blocked driver/tool call cannot leave a live
sampler or tool descendant behind. The observer uses a waitable `SIGCHLD` disposition while its leaders are
pinned, then restores the caller's. Timeout rows are labeled separately from runner failures, including when a
timed-out runner reports return code zero.

Recording rules (spec 112 FR-005/FR-007/FR-009): a framework that cannot run a model is recorded as
an explicit `unsupported` row with a reason (never silently skipped); a failed run is an `error` row (the
sweep continues). For poot there is no support list: the harness runs every poot cell, and when the runner
refuses a model (a typed planning refusal, ADR 0104) it reports `"status": "unsupported"` with the refusal's
own text, which becomes the row's `reason`. The other frameworks are external tools, so their known gaps
are `support = false` entries with a checked `reason` in `manifest.toml`. Any precision/format mismatch vs the matched target (llama.cpp k-quant vs GPTQ, vLLM
KV-pool VRAM, gpt-oss MXFP4 falling back to bf16 on non-Hopper) is a `caveat` on the row, never presented
as clean apples-to-apples.

Runner JSON is not trusted because the process exits zero. Before the harness creates an `ok` row, a
scenario-specific contract checks the requested framework and precision, finite timings, positive sample
counts, and the requested token workload. A degradation curve must contain every requested ISL exactly once,
with complete per-iteration samples for the requested OSL. Invalid or partial results become `error` rows
with bounded runner and observer diagnostics; manifest and runner caveats stay visible.

**Serve throughput** (`serve-throughput` in the manifest, `runners/serve/NOTES.md`). One cell is one engine's server at
one concurrency (1, 4 or 16): the runner starts the server with as many slots as the concurrency, the one load client sends
`warmup_requests` untimed and then `requests` timed streaming `/v1/completions`, closed loop (a finished request is replaced
at once, so exactly `concurrency` are in flight until the last is issued), and the harness aggregates the raw requests.

- **The workload is fixed and checked.** Every request has `prompt_tokens` in (the client sizes the prompt against the
  server's own token count, and a request the server counted differently fails) and exactly `output_tokens` out (the request
  sets `ignore_eos`; a request that generated fewer fails). Prompts differ between requests, so no server answers from a
  prefix cache.
- **One client times every engine.** TTFT is the first stream chunk that carries text, E2E the last, `tokens` the server's
  own usage count; TPOT is (E2E - TTFT) / (tokens - 1). The row's `timing_claim` is `client-stream` whatever the engine.
- **Aggregate throughput** (`output_tok_s`, the cell's headline) is the output tokens of all requests over the wall time from
  the first request's start to the last one's finish. TTFT, TPOT and E2E are stated as p50 and range, with p90 and p99 from
  20 requests on (the scenario times 32).
- **A failure is a failure.** Any failed request (HTTP error, an error event, no usage chunk, the wrong lengths) makes the
  cell an `error` row naming how many of the requests failed and the first error; no throughput is stated for the requests
  that happened to succeed. So is a server whose slots are fewer than the concurrency.
- **The concurrency is part of the cell.** A row states `concurrency`; `cell_key` ends with it, so a compare, the Performance
  page and the known-unverified list never merge two concurrencies. A serve cell is compared by `output_tok_s` and by the median
  TTFT and TPOT at its concurrency (`[performance] serve_*` in the manifest), with the same noise-band rules as every cell.
- **Identity.** A poot row names the server binary's build and, read from `GET /v1/identity` of the running server (the same
  type the bench runner states them with), the family, the stored precision, adapter, driver, checkpoint digest and compute
  dtype. An engine without a server to measure (candle, transformers) is an `unsupported` row with the scenario's reason.
- Not exercised: open-loop arrival at a request rate (Poisson), a latency bound or goodput. See the NOTES for why.

**Identity.** A poot result is attributable to one binary, one device and one checkpoint. The runner states
the commit it was built from (`build_sha`, `-dirty` when a build input differs from HEAD), the cargo profile
(`release` only: a debug runner refuses to measure), its features and the compiler, and, read from the opened
driver and not from the request, the adapter and driver version, a blake3 digest of the checkpoint's stored
weights and the dtype those weights are stored in (`precision`; a manifest precision the store does not hold
fails the cell) beside the dtype it computes in. These (but not the sha, which a comparison varies) are part of
a cell's comparable identity, with a `--diagnostic` run's `profiled` flag. A diagnostic run times the device and is stored
under `results/diagnostics/`, apart from the committed results; it is where time goes, never throughput. An
external tool's row names the version it reports (`framework_version`); the pod image's digest is
`image_digest` in `env.json`: the orchestrator pins the image tag to a digest, creates the pod from it and passes it to the sweep as
`POOT_BENCH_IMAGE_DIGEST` (`orchestrator exec` exports it to its setup and command, `pod/qwen38-27b/pod-sweep.sh` records it
in `env.txt`, and `pod/qwen38-27b/ingest.py` refuses a sweep without it). `bench compare-committed` exits 2 for a committed set from an NVIDIA host without one, apart from the sets
listed in `known-null-image-digest.txt` (recorded before the digest was captured; the list is closed). `harness/tests/test_benchmark_identity.py` holds every committed row to
this.

## Quick start

### See the matrix (no run, no deps)

```bash
cd benchmarks
python3 harness/bench.py matrix                 # every cell; support = no only where a tool's gap is known
python3 harness/bench.py matrix --model qwen2.5-0.5b
```

### Read committed results (pure stdlib, no GPU)

```bash
python3 harness/bench.py report results/<run-id>
python3 harness/bench.py index                  # regenerate results/INDEX.md
```

The report and index paths have no GPU or framework dependency - they run anywhere, including CI. The
bundled fixture exercises `report`:

```bash
python3 harness/bench.py report harness/fixtures/run-a
```

### Compare two builds

A speed change is only real if it clears the noise, so `compare` takes repeats, not single runs: at least
`min_trials` (manifest `[performance]`, 5) run directories per side, each a full run of the same matrix, all
of one binary per side. Run the matrix 5 times per build with distinct run ids, then:

`bench run` refuses a repeat on a host where neither `nvidia-smi` nor `rocminfo` lists a GPU (a pod whose GPU died
would otherwise write a set of errors and a CPU-fallback row); there is no CPU-only run.

```bash
for i in 1 2 3 4 5; do uv run bench run --framework poot --model qwen2.5-0.5b --run-id base-$i; done
# ... rebuild, then the same loop with --run-id cand-$i ...
python3 harness/bench.py compare --baseline results/base-{1..5} --candidate results/cand-{1..5}
```

`just bench-compare` runs this comparator over the committed results, the last committed set of each cell being the
baseline: with no argument it compares that set with itself, which fails unless the set is a verifiable baseline (the
model-free gate runs it), and `just bench-compare '' <candidate run directories>` judges fresh
repeats against it. `bench run --repeats 5` writes the five run directories.

A committed cell whose repeats stay unverified (a band over `max_uncertainty` that more repeats do not narrow) is
committed anyway only when `benchmarks/known-unverified.toml` lists it: the cell key, the widest pair and its band, the
repeat count (and `failed_repeats`), the reason and the follow-up card. `bench compare-committed` then reports it as
`known unverified` and passes; an unverified cell that is not listed is red as before, and a listed cell that now
verifies, whose measurement no longer matches the entry, or that has gone is a `stale exception` and fails. The list
applies to the committed set compared with itself, not to a candidate. The Performance page shows a listed cell's measured median muted and
labelled unverified, never ranked and never in a ratio, and `bench index` lists it in INDEX.md. Rows are never edited.

**Which points the Performance page shows as current.** For one (model, series, scenario) the newest set decides which
context lengths are current (`aggregate_hosts` in `harness/perf_page.py`). A point of an older set is current only at a
length the newest set measured (and then the newer value wins), or at a length `manifest.toml` declares for the scenario
that the newest set lacks, so an incomplete new set never blanks the page (`grid-check` still fails the incomplete cell).
Any other point of an older set, a legacy length the newest set does not measure and the manifest no longer lists, stays
a row of its own and is not drawn beside the newest set, which a different build measured. The rule drops points from the
current view only; no measured number is edited.

A cell is keyed by `(model, scenario, framework, backend, device, host CPU, GPU driver)`, and rows that state different workloads
(precision, prompt length, output length) are `incomparable`. The host CPU and driver come from the `env.json` of the
run directory a row was recorded in, so repeats recorded on two hosts of the same GPU (host-side launch overhead
makes time metrics differ between hosts) are two cells and never one band. A run directory that recorded no CPU or
driver is an unknown identity: its cell is distinct from every known one, never pooled with it. One comparator, `harness/performance_receipt.py`,
judges every required pair of a cell: the smallest-context headline and, for a decode-curve cell, TPOT and
TTFT at every context the baseline measured. The cell's verdict is the most serious pair, so a good headline
never hides a slower long-context token, a context the candidate did not run (`not run`) or a failed repeat
(`repeat failed`: a failed repeat is never dropped, however many others succeeded). Latency is worse when
higher, throughput worse when lower.

The uncertainty rule is bounded and declared in `manifest.toml` `[performance]`: the band is twice the larger
noise of the two sides, where a side's noise is 2.33 robust sigmas (its interquartile range divided by 1.349)
at the minimum repeat count and narrows as 1 / sqrt(n) with more repeats; a candidate further outside it is a
regression (or improvement); inside it the cell is within noise only if the band is narrower than the metric's
`max_uncertainty` and cannot hide a loss of its `practical_threshold`. A band too wide, too few repeats, or an
exhausted `max_trials` budget whose robust band is still too wide
is `unverified`, never success. The exit code is 1 for a regression, a failed or incomparable
cell or a non-finite sample, 2 when any cell is unverified, not run, refused or has no baseline, and 0 only
when every cell the baseline measured was compared without a regression: a partial comparison never passes.

Which timing a runner claims is declared once, in `harness/result_contract.py` (`timing_claim`): poot claims
`request-window` (every request reports its raw boundaries and steps, and TPOT is the mean inter-token gap); the
candle, transformers, vllm and llamacpp runners report `row-level` timing only (ttft, e2e and per-token gaps;
TPOT is `(e2e - ttft) / (osl - 1)`). Each stored row says which in `timing_claim`, and row-level rows compare on
the row-level identity subset only.

### Performance receipts and the bank

`harness/performance_receipt.py` also validates a _receipt_ (a record of one workload on one device with
every repeat): identity and preparation. Two records are compared only if they state the same workload
identity: checkpoint digest and token fixture, precision and layout, dimensions and lengths (prompt, live,
max context, requested and actual output), sampler and template, cache state and prepared set, timing
policy, and backend/device/driver. A field a record omits is a mismatch, never a wildcard. Profiled or
otherwise perturbed time is a diagnostic and cannot supply any speed metric.

Preparation is reported per layer (plan, entries, generated bodies, artifact builds and hits, runtime
pipelines, recordings, graph instantiations), as the work preparing the declared set cost and the work
repeating it added, under one of three labelled states: `cold-process-empty-artifacts`,
`cold-process-populated-artifacts`, `reused-prepared-driver`. Repeating the declared set must add no work to
any layer. A layer no producer counts is `null` (Unknown) and makes the receipt incomplete for it; the poot
runner counts plan, entries, artifact builds and recordings from the engine (and starting cache entries in
`POOT_KERNEL_CACHE_DIR` when the cache is enabled), and reports the rest as Unknown. Pass `--prepared-state`
to declare the state.

`performance-bank/` is the small bank's source: `cases.json` defines each case (shape, storage, numerics,
token fixture, cache condition, schedules) once, for the validator and for the backend runners
(`examples/performance_bank.rs` in `poot-wgpu-device`, `poot-rocm-device`, `poot-ptx-device`). The measured output
(`receipts.json`, `receipts/`, `ceilings/`) is not in this repository: it is the `performance-bank` directory beside the
results root of "Where the results live". `receipts.json` claims, per
case and backend, a verified baseline receipt or the case as missing/refused with its reason; planned cases
(packed decode, long recurrence, expert routing) stay explicit missing coverage until their producers land.

```bash
python3 harness/performance_bank.py                       # validate identities, claims and receipt files
python3 harness/performance_bank.py --stamp               # restamp identities after an intended case edit
python3 harness/performance_bank.py --compare BASE CAND   # compare two bank kernel receipts on device_us
flock /tmp/poot-gpu.lock python3 harness/performance_bank.py --record dense-decode-gemv wgpu \
    --wrap "poot-cargo nix develop -c"                    # measure on this device, register the receipt
```

Receipts are hardware measurements under `receipts/<backend>/` of that directory, kept apart from the
model-free fixtures in `harness/tests`. A receipt names the commit its binary was built from (the tree must be
clean), the device and driver, the realized plan, the observed workload, and an independent f64 reference.
A verified claim in `receipts.json` also states what it derives from its receipt: the repeats' `spread` and, for
a case with a FLOP model (`work_flop`: contractions, and attention over the keys its mask leaves visible), the
`tflop_per_s` of the median repeat; validation recomputes both. A receipt also carries a `device` cell beside the
wall `kernel` cell when the device reports timestamps: `device_us`, the sum of the step's dispatch durations on the
device clock, measured on a second engine over a device built with timing (so its per-dispatch timestamp work never
lands in the wall numbers). A claim then states `device_tflop_per_s` too, the same work over the median
`device_us`, which judges the kernel without the output readback; a device with no timestamps records no device
cell and states none. Bank kernel comparisons (`performance_bank.compare_kernel_receipts` / `--compare`) judge
`device_us` only and fail (`INVALID`) any kernel claim that lacks device time; wall time never stands in for device
time. Unmeasured cases (such as `packed-decode-gemv`) stay explicitly unmeasured and are not claimed covered by f32
request-level receipts.
The bank directory's `request-level/` receipts hold the poot runner's own decode-curve lines from the three preparation states on one device (qwen2.5-0.5b, wgpu): measurements, not claims, so `receipts.json` does not list them.
Hardware numbers are recorded with their noise: a baseline taken next to other GPU work shows it, and the
uncertainty rule above then calls a later comparison unverified instead of passing it.

**Hardware counters for a bank case (ROCm).** A device time says how long a kernel took, not why. `just profile-rocm-kernel
<case> [out dir]` runs one bank case on the local ROCm device under TheRock's `rocprofv3` (the devshell wraps it: it
needs the gcc runtime and TheRock's own HSA library on the path, see `flake.nix`), one profiler pass per counter group
(waves and busy cycles, VALU/SALU/LDS/memory instruction counts, LDS bank conflicts, occupancy, memory-unit busy, L2 and
memory traffic), and writes `<out>/<case>/summary.{md,json}` for the case's hot kernel (`scripts/profile-rocm-kernel`).
It takes `/tmp/poot-gpu.lock`. Counter passes serialize dispatches and perturb clocks, so they are a diagnostic like any
profiled time: they never supply a speed metric. gfx1151 offers no WMMA-busy, instruction-cache or `s_waitcnt` counters
and `--kernel-trace` crashes against the runtime's raw HSA queues; POOT-1443 records both and the
limiter each fragment-contraction cell shows.

### Run it (needs a GPU + the runners built/installed)

```bash
cd benchmarks && uv sync                        # harness venv (pynvml, psutil)
# Build/install the runners you want (see setup/ and runners/*/NOTES.md), then:
uv run bench run --model qwen2.5-0.5b --scenario decode-128 \
    --framework poot --models-dir /path/to/checkpoints   # or set POOT_MODELS_DIR
# Writes results/<date>-<gpu>-<sha>/{env.json, results.jsonl, report.md}
```

Filter with `--model`, `--framework`, `--scenario`; `--skip-unsupported` to omit the unsupported rows;
`--sample-interval-ms` for the memory sampler period. Each runner binary is found via its `bin_env`
(`POOT_BENCH_POOT_BIN`, `POOT_BENCH_CANDLE_BIN`, `POOT_BENCH_TORCH_PYTHON`, `POOT_BENCH_VLLM_PYTHON`,
`POOT_BENCH_LLAMACPP_PYTHON`, plus the llama.cpp binary env in its runner) so you don't edit `runners.toml`
to retarget a build.

### Backends and the local AMD box

The poot runner has four backends, chosen per run by `POOT_BENCH_BACKEND=ptx|rocm|wgpu|vulkan` (default `ptx`,
passed to the runner as `--backend`); the result row records the backend and the device it ran on, and a
compare never merges two of them. `ptx` needs NVIDIA hardware and libcuda. `rocm`, `wgpu` and `vulkan` (raw Vulkan, no wgpu) run on the AMD
dev box (Strix Halo: ROCm/HSA and Vulkan), where VRAM is shared host memory, so the memory numbers read
differently from a discrete GPU. On such a box:

```bash
just bench-record wgpu     # 5 repeats of qwen2.5-0.5b decode-128 through the release runner
just bench-record rocm     # the harness takes the device locks itself, after its waits (--hold-locks)
python3 benchmarks/harness/bench.py index          # regenerate results/INDEX.md, then move the run directories to the archive
POOT_BENCH_BACKEND=rocm uv run bench run --framework poot --model qwen2.5-0.5b --diagnostic   # where the time goes
```

Record on a quiet box: the other jobs of a shared machine move a repeat by tens of percent, and a set whose
repeats disagree that much is `unverified` and fails `just bench-compare`.

Run one GPU job at a time on that box; a cell that does not fit in memory should be recorded as an error, not
retried next to another job.

## Running the sweep on RunPod (pre-baked public image)

The headline numbers use NVIDIA hardware (RTX 3090 or similar). Installing on a pod is slow: a community pod's PyPI/cargo mirror can throttle to
~850 KB/s even when raw bandwidth is 32 MB/s, and rustup corrupts under concurrent installs / on overlayfs
(a first attempt spent ~90 minutes on installs). So the five engines are baked into a **pre-baked public
Docker image** and a pod boots ready in ~1 minute.

RunPod always pulls the container image from a registry; the container disk and any volume are separate
storage. The image is published **public on GHCR** (`ghcr.io/<owner>/poot-bench`): public packages have no
storage or egress bill, and the standard RunPod MCP `create-pod` pulls it via `imageName` with no
credential or network volume. The image holds only the benchmark tooling and public engine installs (no poot
binary). Build and push it from the bench devshell
(`nix develop ./benchmarks`): `just image-build-push` builds, smokes, and pushes locally (or
`just sweep-image --push` via the orchestrator); `just image-build` builds only, to validate the Dockerfile. There is no CI workflow that builds the image.
The one-time public-visibility flip and details are in [`docker/`](docker/).

**Baked:** a slim NVIDIA CUDA runtime base with its `/start.sh` SSH/`PUBLIC_KEY` machinery,
the five engines (llama.cpp for sm_80 and sm_86, candle as compute_80 PTX that runs on both), the harness venv, Vulkan loader/diagnostic tools for NVIDIA wgpu, and the
suite source. **Not baked:** the model weights (fetched at runtime on the pod; avoids CI disk limits and
model-redistribution licensing) and the poot binary (changes every version; scp'd fresh per run, then
`patchelf`'d). The `setup/*.sh` scripts remain the source of truth for
what the image installs.

**Running a sweep.** `create-pod` (standard MCP) with `imageName: ghcr.io/<owner>/poot-bench:latest`,
`gpuTypeIds: ["NVIDIA GeForce RTX 3090"]`, `ports: ["22/tcp"]`, `env: { PUBLIC_KEY: <pubkey> }`. SSH in,
fetch the eval models (HF -> pod, fast in-cluster), scp + `patchelf` the fresh poot binary, set the runner
env vars, and run `uv run bench run ...`.

- **Default: single pod, all engines sequentially.** Every engine runs on the same physical GPU. Record GPU
  UUID + enforced power limit once.
- **Optional: multi-pod fan-out** (faster wall-clock): one 3090 pod per engine, provisioned with concurrent
  `create-pod` calls (there is no bulk endpoint). Each pod records GPU UUID + power cap + a fixed
  **calibration micro-bench** to quantify cross-machine variance; the curve shape is reliable, absolute
  cross-engine tok/s at a given context carries a "different physical 3090s" caveat.

**Operational gotchas.**

- **Detach long runs with `tmux`, not `nohup`.** A poot cell at high context can run for hours; plain
  `nohup ./run-sweep.sh &` over SSH is flaky (the process can die when the session closes, and rapid
  `pkill`/relaunch leaves an orphaned `poot-bench-runner` with no observer). Run inside tmux:
  `apt-get update && apt-get install -y tmux` (the image clears apt lists), then
  `tmux new-session -d -s poot "bash /root/run-poot.sh"` where the script sets the env and redirects to a
  log. RunPod's own advice: <https://docs.runpod.io/tips-and-tricks/tmux>.
- **Get the SSH endpoint from `list-pods`, not `get-pod`.** This MCP often leaves `publicIp` blank on
  `get-pod`; `list-pods` surfaces `portMappings` (`{"22": <port>}`) + `publicIp` once the pod is RUNNING.
- **llama.cpp needs a GGUF in the model dir.** Convert on the pod (the safetensors checkpoint is what we
  scp): `uv pip install --python /opt/tf-venv/bin/python gguf sentencepiece`, then
  `/opt/tf-venv/bin/python /opt/llama.cpp/convert_hf_to_gguf.py <model_dir> --outtype f16 --outfile <model_dir>/<id>-f16.gguf`.
  The harness passes `--gguf <model_dir>` and expects exactly one `.gguf` there.
- **The suite is 1 warmup + 3 timed iterations per cell** (`[suite]` in `manifest.toml`). On the `ptx` backend
  one warmup may leave one-time CUDA module-load / PTX JIT in the timed runs (it read a fraction of the true tok/s
  at `warmup 1` before this suite change; not re-checked on a pod), so a pod run passes `--warmup 2` until a pod
  run shows otherwise; the AMD backends are unaffected. On a pod the runner runs its `ptx` backend (NVIDIA
  capture/replay) and needs libcuda (the pod driver) at runtime; the backend is
  `POOT_BENCH_BACKEND`. Per-call CUDA-graph capture lands in TTFT, not in decode tok/s.
- **Long-context or large-model cells can exceed the default cell timeout.** Raise `POOT_BENCH_CELL_TIMEOUT_S` when
  sweeping long contexts or 20B+ models, or narrow the scenario `isl` list when testing a subset.

**Budget:** confirm spend and tear pods down immediately. The image costs nothing to store (public GHCR);
once a clean baseline curve is committed, a poot-only re-run is a single ~30-40 min pod. The orchestrator
(`crates/poot-orchestrator`) drives the pod over SSH.

## Adding a model or framework

- **A model:** add a `[[model]]` block to `manifest.toml` with `hf_repo`, `local_dir`, `size_class`,
  `match_precision`, and a `frameworks.<fw>` entry per engine (`support` + `precision`, or `support=false`
  - `reason`, for the external engines; a `frameworks.poot` entry is `precision` and an optional `caveat`,
    never `support`). The harness enumerates it automatically. A pre-quantized model (a repo holding many GGUF
    quants) adds `hf_include` (the `hf download --include` patterns, so only the wanted files are fetched), optionally `hf_revision` (the repo commit to fetch, for a repo
    re-quantised in place: the result rows then carry it as `weights_revision`) and
    `weights_file` (relative to `local_dir`: the first shard of the split GGUF, which every runner is handed
    instead of the directory). poot's `precision` there is the dtype most of the file's bytes are stored in.
- **A scenario:** add a `[[scenario]]`. A single-point scenario takes a `prompt_file` + `gen_tokens`; a
  `decode-curve` scenario takes a context-length list (`isl`), a fixed `osl`, and the synthetic-token flag
  (see spec 115).
- **A framework:** add a runner under `runners/<fw>/` that honors the CLI + JSON contract above, a
  `[<fw>]` entry in `runners.toml`, a `setup/setup-<fw>.sh`, and the `frameworks.<fw>` entries in the
  manifest. Capture the version pins + gotchas in `runners/<fw>/NOTES.md`.

## Per-framework gotchas (full detail in each `runners/<fw>/NOTES.md`)

- **serve-throughput** - poot: `cargo build --release -p poot-serve` (`POOT_BENCH_SERVE_BIN`); vLLM: its OpenAI server from the
  engine's python, prefix caching off; llama.cpp: `llama-server` (`POOT_BENCH_LLAMA_SERVER_BIN`), `--parallel` slots over one
  context, prompt cache off. Each cell starts and stops its own server, so a cell's memory is that server's.
- **poot** - built with `cargo build --release -p poot-bench-runner` (a root-workspace member; GPU kernels are
  generated at runtime). One measure loop serves the `ptx`, `rocm`, `wgpu` and `vulkan` backends (`--backend`), all
  over the driver. Decode-curve contexts are prefilled in one batched
  forward and decoded with EOS ignored for a fixed token count. The runner takes only measurement flags, and
  its one output line is the result: it has no probe or receipt modes. A refused model is reported as an
  `unsupported` result carrying the refusal text.
- **candle** - no GPTQ/AWQ (GGUF k-quants only); no SmolVLM/OLMoE/gpt-oss in 0.10.2. Needs nvcc to build.
- **transformers v5** - AWQ needs a SEPARATE venv (autoawq pins transformers 4.47.1); gpt-oss MXFP4 is
  sm_90+ only (bf16 fallback elsewhere - record the caveat). NVML is the fair VRAM number.
- **vLLM 0.22.1** - offline `metrics` is `None` (TTFT via a prefill-only request); pre-allocated KV pool
  inflates VRAM - run at a low `gpu_memory_utilization` with `max_model_len` pinned, and keep the caveat.
- **llama.cpp v0.4.1** - GGUF-only, needs nvcc; k-quants are not GPTQ/AWQ (bit-width parity only); f16/bf16
  GGUF is the fair full-precision anchor; gpt-oss native MXFP4 GGUF is the one exact match; `-ngl 99`.
