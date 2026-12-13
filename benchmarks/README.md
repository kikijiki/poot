# poot benchmark suite

Cross-framework LLM inference benchmarks: the same model runs through poot and the baseline engines
(**candle**, **PyTorch + HF transformers**, **vLLM**, **llama.cpp**) on the same GPU, and latency, throughput,
VRAM and host memory are measured with one uniform method, so a gap between engines means something and a
change between two builds shows up as a number. Every scenario but the serve grid puts one request in flight,
because that is what makes a per-token rate comparable across engines. The headline is a
**context-degradation curve**: how each engine's decode speed changes as the KV cache grows.

## Layout

```
benchmarks/
  manifest.toml      the model x framework x scenario matrix (what gets benchmarked; precision per cell)
  grid.toml          the cells the Performance page must show, each verified, pending or not run with a reason
  runners.toml       how the harness invokes each runner (argv templates, env-overridable binaries)
  prompts/           fixed prompt and image inputs
  schema/            result.schema.json - the one record shape every row conforms to
  harness/           the orchestrator CLI (bench.py), the memory and host observer, the grid and page checks, tests
  runners/           poot plus one runner per baseline, and serve/ for the serve grid's single load client
  setup/             per-framework, pinned, on-pod install scripts
  docker/            the pre-baked image and its README
  justfile           image-build / image-smoke / harness commands (run in `nix develop`)
  results/           git-ignored recording root of a run: results/<date>-<gpu>-<sha>/
```

## Quick start

The `matrix`, `plan-cells`, `report` and `index` paths are pure stdlib and need no GPU, framework or model:

```bash
cd benchmarks
python3 harness/bench.py matrix                    # every cell; `support = no` only where a tool's gap is known
python3 harness/bench.py plan-cells --json         # missing or unverified (model, scenario, gpu_class) cells
python3 harness/bench.py report results/<run-id>   # the report tool's curve for one recorded run
```

A library run needs a GPU and the chosen runners built or installed:

```bash
uv sync                                             # harness venv (pynvml, psutil)
uv run bench run --model qwen2.5-0.5b --scenario decode-128 --framework poot \
    --models-dir /path/to/checkpoints               # or set POOT_MODELS_DIR
# writes results/<date>-<gpu>-<sha>/{env.json, results.jsonl, report.md}
```

The serve grid runs the same CLI on its own scenario: each cell starts one engine's OpenAI-compatible server
at concurrency 1, 4 or 16 and times streaming requests with the one shared client.

```bash
cargo build --release -p poot-serve
POOT_BENCH_SERVE_BIN=target/release/poot-serve \
    uv run bench run --scenario serve-throughput --framework poot --model qwen2.5-0.5b
```

Runner binaries are found through their env (`POOT_BENCH_POOT_BIN`, `POOT_BENCH_VLLM_PYTHON`, and so on), so a
build can be retargeted without editing `runners.toml`.

## Where the results live

The committed result sets are not part of this repository. One setting, `POOT_BENCH_RESULTS`, names the
directory that holds them, and every harness tool and the orchestrator resolve it the same way in
`harness/results_root.py` (which also prints the path it resolved). With no setting, a run writes to the
git-ignored `benchmarks/results/`.

## Full documentation

The matrix and manifest, the fairness contract, the performance bank, pod lanes and per-framework gotchas live in the
private project notes: Backstage `projects/poot/docs/benchmarks.md`.
