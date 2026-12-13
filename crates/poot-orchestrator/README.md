# poot-orchestrator

poot benchmark sweeps on rented RunPod GPUs. One `poot-orchestrator scheduler` process owns a pool of pods, one per GPU
class, and does all pod work: it leases a pod to a job, sets it up, runs the sweep in `tmux` on the pod, gathers result
sets into `$POOT_BENCH_RESULTS` (default `benchmarks/results/`) and returns the pod to the pool or deletes it. The
client commands below submit work and inspect or clean up state; none of them creates a pod itself.

The CLI runs locally inside `nix develop`, which provides `cargo`, `pootc`, `ssh` and `scp`.

## State database

One SQLite database holds every plan, job, attempt, lease, pod, spend row and halt. It lives at
`$XDG_STATE_HOME/poot-orchestrator/state.db`, else `~/.local/state/poot-orchestrator/state.db`; `--state-db` /
`PBO_STATE_DB` overrides it, and `status` prints the resolved path, state id and pod prefix. There is one database per
machine, not per checkout, and it must not be deleted: it holds the owner prefix of every pod, the spend ledger and any
halt. A binary refuses a database of another schema version, so switching an older one to this build's schema is

```sh
RUNPOD_API_KEY=... cargo run -p poot-orchestrator --release -- state reset
```

Start no other orchestrator process (`scheduler`, `run`, `exec`, `halt`, ...) while the reset runs.

## Client commands

| Command           | What it does                                                                              |
| ----------------- | ----------------------------------------------------------------------------------------- |
| `plan`            | Compute missing/unverified manifest cells per GPU class (`-o <plan>.toml`, `--simulate`). |
| `run`             | Submit a sweep plan (`--models ...` or `--plan <plan>.toml`) and follow it to the end.    |
| `exec`            | Run one command on a pooled pod; the pod returns to `IDLE` afterwards.                    |
| `hold`            | Lease a pod interactively for `--for <dur>` and print its SSH endpoint and token.         |
| `release <lease>` | End a `hold` early by job id or lease token, returning the pod to `IDLE`.                 |
| `status`          | Print the state DB path, state id, pod prefix, jobs, attempts, leases and pods.           |
| `reap`            | Delete orphaned pods of this database's prefix (`--all`, `--list-foreign`).               |
| `reconcile`       | Periodic pass: record pods RunPod no longer lists, delete `reaping` ledger pods.          |
| `watchdog`        | Independent safety pass: delete owned pods past their deadline.                           |
| `halt`            | Latch (`--drain`, `--now`) or lift (`--clear <id>`) a halt that refuses new creates.      |

`run` and `exec` require `--budget-usd`, the most the plan may spend in total; there is no default and it never renews.
A per-plan burn limit comes from `--max-burn-usd-per-hour`, or else from `--max-price-per-hour` plus a small margin, so
at least one of the two must be given. `run` exits 0 only when every job of its plan is `done`.

## Start the scheduler

The systemd user units read the durable `RUNPOD_API_KEY` from the secrets environment file and execute
`~/.local/bin/poot-orchestrator-dash`:

```sh
systemctl --user enable --now poot-scheduler.service
systemctl --user enable --now poot-reconcile.timer poot-watchdog.timer
```

`scheduler --shadow` runs the same observe/decide loop read-only, logging planned actions without creating or deleting
anything. The dashboard (`serve`, default `http://127.0.0.1:8787`) is optional and read-only, with Overview, Queue,
Pool, Spend, Plan, Runs, Pods, Compare, Images and Serve tabs over `/api/state`.

## Plan and simulate a matrix sweep

`plan` reads `[[gpu_class]]` and per-model `gpu_classes` from `benchmarks/manifest.toml` via
`benchmarks/harness/bench.py plan-cells --json`, groups missing or unverified cells by GPU class, estimates hours and
price-capped USD per class, and optionally writes a plan file (`-o <plan>.toml`) or dry-runs the scheduler locally
against the loopback simulator (`--simulate`). Simulate mode never reads `RUNPOD_API_KEY` and never opens `state.db`.

```sh
# inspect missing/unverified cells across the manifest and write a plan file
cargo run -p poot-orchestrator --release -- plan -o <plan>.toml

# dry-run the schedule locally (no RunPod API key or state DB touched)
cargo run -p poot-orchestrator --release -- plan --scenario decode-curve --gpu-class rtx3090 --simulate

# submit a generated plan with explicit spend caps
RUNPOD_API_KEY=... cargo run -p poot-orchestrator --release -- run --plan <plan>.toml --budget-usd 5
```

## Run a sweep or an exec job

```sh
export RUNPOD_API_KEY=...

# every poot-supported model at HEAD, capped at 3 USD total
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0

# one model, five repeats, one GPU type
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0 \
  --models qwen2.5-0.5b --repeats 5 --gpu-types "NVIDIA GeForce RTX 3090"

# one command on a pooled pod
cargo run -p poot-orchestrator --release -- exec --budget-usd 3 --max-price-per-hour 1.0 \
  --cmd 'nvidia-smi -L'

# watch jobs, pods and spend
cargo run -p poot-orchestrator --release -- status
```

`run --dry-run` builds and validates the plan without touching RunPod. A `run` waits for capacity for as long as it
takes unless `--give-up-after-min` bounds the wait.

## Full documentation

State model, scheduler loop, leases and deadlines, spend and halts, failure taxonomy and pod lifecycle live in the
private project notes: Backstage `projects/poot/docs/crates/poot-orchestrator.md`.
