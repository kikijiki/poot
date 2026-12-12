# Qwen3.8-27B-FP8 on one NVIDIA pod

A card-scoped benchmark lane: one serial pod session (POOT-ADR-0092) that runs poot PTX against vLLM and llama.cpp
on a Qwen3.8-27B-FP8 checkpoint. Nothing here creates a pod on its own; only the orchestrator runs `launch.sh start`,
after the hourly price has been stated.

| file                                | where | what                                                                                                        |
| ----------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------- |
| `stage.sh`                          | local | release-builds the runner and `poot-serve`, patchelf's them, stages the oracle nextest archive and `ws.tar` |
| `launch.sh`                         | local | `print` the exact `exec` command, `start` it detached, `extract` the returned tarball                       |
| `pod-sweep.sh`                      | pod   | the whole sweep, detached on the pod, one directory of results                                              |
| `summarize.py`, `oracle_fixture.py` | pod   | flatten results to `summary.tsv`; turn the oracle row's receipts into the fixture                           |
| `ingest.py`                         | local | turn a sweep directory into a result snapshot under the results root                                        |
| `dry-run.sh`                        | local | the whole flow against mock engines, with no GPU, pod or network                                            |

## Run it

```
benchmarks/pod/qwen38-27b/stage.sh            # once
export RUNPOD_API_KEY=...                      # then, after stating the price:
export BUDGET_USD=...                          # required: the most this session may spend in total
benchmarks/pod/qwen38-27b/launch.sh print      # review
benchmarks/pod/qwen38-27b/launch.sh start
benchmarks/pod/qwen38-27b/launch.sh extract <exec-log> <out-dir>
```

`launch.sh start` prints the pod id into the exec log; the exec only returns at the end, so tail
`/root/results/progress.log` over SSH to watch it. The pod returns to the pool when the command exits, so extract at
once, or take a `hold` if you need interactive follow-up. The oracle fixture lands in the results directory and is
copied into `crates/poot-llm/tests/data/`.

`BUDGET_USD` is mandatory. `MAX_BURN_USD_PER_HOUR` (default 5) is the rate at which the spend guard latches a halt.

## What it measures

One matched grid: ISL 128/512/2048/8192, OSL 128, greedy, prefix cache off, one card.

- **poot PTX, batch 1**: the runner's `decode-curve`, plus `--roofline` and `--profile` passes.
- **batched decode**: `vllm bench serve` against each engine's OpenAI server at conc 1/4/16/32, 64 requests per cell.
- **peak memory**: `nvidia-smi` sampled per phase, never engine-reported.

poot runs the FP8 checkpoint, llama.cpp a 4.5-bit K-quant, and poot-serve plans 4 rows x 4096 positions, so its grid
is cut. None of those are matched comparisons, and a report must say so.

Everything lands in `/root/results`: `env.txt`, `versions-*.txt`, `commands.tsv`, `phases.tsv`, `summary.tsv`,
`raw/`, `logs/`. A failed phase is a recorded row, not an abort.

## Full documentation

Lane knobs, the exact grid and its caps, the oracle row, the caveats a report must carry, the dry-run checks, the
runtime and cost table, and the findings of the first two runs live in the private project notes:
Backstage `projects/poot/docs/benchmarks.md#pod-lanes`.
