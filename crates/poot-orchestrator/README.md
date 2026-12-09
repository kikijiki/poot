# poot-orchestrator

poot benchmark sweeps on rented RunPod GPUs, run as jobs on a single-pod-per-GPU-class pool. `run` is a client
of that pool: it builds what the pool needs, commits one bench job per model and follows the jobs' logs, while the
`poot-orchestrator scheduler` service does the rest. End to end:

1. **build** the poot bench runner from a git ref (patchelf'd for a stock-glibc pod) and **pin** the bench image
   to a digest,
2. **submit** one `bench` job per selected model (the plan: models, GPU types, clouds, budget, repeats),
3. the scheduler **leases** a pool pod for a job (cycling the GPU types and both clouds, waiting for capacity for
   as long as it takes), **sets it up** (upload the binary and harness, `hf download` each model, convert GGUFs),
4. **sweeps** the decode-curve scenario per model, in `tmux` on the pod, streaming live progress into the job's log,
5. **gathers** the result sets back into the results root (`$POOT_BENCH_RESULTS`, by default the git-ignored
   `benchmarks/results/`; see `benchmarks/README.md`), each as soon as the harness finishes it, regenerate `results/INDEX.md`,
6. **tears the pod down** - always, even on failure - or back to `IDLE` for the pool's next job.

It is a CLI you run locally in `nix develop`, which provides `cargo`/`pootc` to build the runner and
`ssh`/`scp`.

## Spend guard

Every pod is created through one `SpendGuard` (the raw `POST /v2/pods` is private to the `runpod` module tree, so no
other path can rent a pod). `run` and `exec` need `--budget-usd`, the most the run may spend across the pods it creates
and the pods it takes over (see "A pod's limit"); there is no default and it never renews. They also need a per-plan
burn limit (`max_burn(self)`): `--max-burn-usd-per-hour`, or else it is derived as `--max-price-per-hour` plus 0.5 (a
plan has one live pod, so its dearest allowed pod plus storage margin is the most it should burn). Each invocation of `run` or `exec` persists one row in `budgets` (`plan_id`, `budget_usd`, `max_burn`, `created_at`)
and upserts its burn limit in `plan_limits`. A plan with neither burn flag is refused before anything is built or rented
(`--dry-run` rents nothing and needs neither). A pod has at least one GPU, and a pod the catalog prices at zero is not
rented.

Before each create the guard refuses when

- a halt is latched (`halt --drain --reason`, `halt --now --reason`, a 401 on any API call, a 402, 413 or 422 answer to
  a create, a created pod with no price, a breaker, a burn above the limit, a balance mismatch after a drain, a
  pod that could not be deleted, or a stale scheduler leader with `OwnerLiveness::Unknown`); only
  `halt --clear <id> --reason <text>` lifts one (see "Halts");
- the `(gpu, cloud)` candidate is inside a 24 h skip recorded in `denied_candidates` after an earlier 403
  (`CandidateDenied`);
- an earlier create of the same GPU class has no known outcome (see below);
- the catalog does not price the GPU, or the created pod reports no price (the pod is deleted and a halt latched);
- a breaker is spent (`2 * jobs + 2` creates per plan -- 4 for `exec` or a one-model `run`, `2 * models + 2` for a
  multi-model `run` -- or 4 creates per hour across the state database);
- the budget (read from `budgets` once recorded) cannot cover the pod's price over its maximum age (capped at 12 h), or
  `GET /v2/billing/balance` cannot be read (or omits / reports an unknown `billingMode`), or on a `PREPAID` account the
  balance minus what live pods and unresolved creates may still bill is below the reserve (10 minutes of gather and
  delete across every live pod and open intent, plus 1 USD; a `POSTPAID` account skips the balance floor while keeping
  budgets, breakers and burn limits);
- `GET /v2/account/limits` cannot be read, or `db_live_rate(self)` plus the new pod's price exceeds `max_burn(self)`,
  or `spendRate.current` already exceeds `effective_burn_limit(self)` (which latches a `burn` halt), or
  `spendRate.current` plus the new pod's price exceeds Runpod's `spendRate.limit` (when `spendRate.limit > 0`).

The class, breaker, budget, reserve and burn checks, the `budgets` insert (one per invocation), the `plan_limits`
upsert and the insert of the new create intent are one `BEGIN IMMEDIATE` transaction on the state database, so two
orchestrator processes on one database cannot both pass the same room. The network reads (catalog, balance, account
limits) happen before it, never inside it.

### A pod's limit

Every pod has its own limit, the instant it may live to, and every process judges the pod by it: the create records it
from its plan's **maximum pod age** (the longest the pod-side timer of that command can run, plus
`--provision-timeout-s`, capped at **12 hours**: for pool pods `max_age_at <= created_at + 12 h`, tightened per state by
the scheduler's deadline rules below; for `run` every model's repeats at `--sweep-timeout-s` plus 30 minutes, capped at
12 h), counted from the create, and never later than `created_at + 12 h`. A tick deletes a pod past its limit whatever
its own plan's maximum is, and the budget, reserve and `settle` figures count every pod and unresolved create up to its
own limit.

Pool pods are never adopted ad hoc: `exec`, `hold` and the bench jobs `run` commits acquire a fenced lease from
the pool scheduler (see "Pool scheduler"). Every lease grant, and every extension of a lease's deadline, is admitted
like spending: no halt is latched, the plan's budget covers what the extension gives it, the balance keeps the
reserve, and the plan's live rate with the pod stays within its `max_burn` (which the admission records in
`plan_limits`). An extension inside the pod's existing limit moves nothing and commits no new liability, so it
needs no budget or reserve room; one past it does, and is refused when the room is not there.

A refused admission changes nothing: the pod keeps the deadline it had and no new liability is committed. A create
refused by a latched halt, a spent breaker or the budget leaves the job `blocked` (design 4.2: visible, not failed,
and no longer asking for a create every tick) until a human clears the cause or `--give-up-after-min` ends it;
a lease refused by a halt leaves the job `queued` for the next tick. A pod past its own limit is never leased: it
is deleted instead.

Each pod records who holds it and over which span (`pod_holders`): the creating plan holds it from the create
until a lease takes it over, and every admitted lease or extension closes the previous holder's span at the handover
time and opens the new holder's span. Both per-plan budgets (a replacement create, a later extension) and `settle`
count pod spend by those holder spans, so a leased pod's spend while held counts against the active holder and
stops accruing against the previous one.

A pod's own removal timer is never armed for longer than is left of its limit. The limit (`expires_at`, unix seconds)
is stored explicitly on the create intent and on the ledger row, never reconstructed from `liability / rate`.

### Create intents

Runpod's create has no idempotency key, and a create that failed has rented a pod before. So every create first commits
a **create intent** with its liability (the price over the maximum pod age), and the pod is named after it:
`poot-orch-<state id>-i<intent id>`, never reused. Only an answer that proves the outcome closes the intent: a 201 with
a readable pod, or a refusal (400, 401, 402, 403, 413, 422, 429). A 5xx, a timeout, a transport error or an unreadable
201 is **ambiguous**: the intent stays open, its liability stays committed (and counts in `settle`), and no other create
of its GPU class is sent. Until the manifest names classes, a class is **the same `--gpu-types` set** (order, repeats
and the underscore spelling ignored): lists that only overlap (`A` and `A,B`) do not block each other, and a catalog
display name and its id are two classes. Only concurrent plans can meet that, because the scheduler resolves every
due open intent on every tick. A successful pod list read at least 120 s after the POST resolves it: a pod of its name
is **adopted** into the ledger - into the pool as `BOOTING` when `gpu_classes` knows the intent's class (invariant 2:
never between an open intent and a `pods` row), otherwise into the ledger alone - while two such lists at least 60 s
apart without it close the intent **absent**. If a pod carrying an `absent` intent's name appears on a later list
anyway, it enters the ledger as `reaping` too. `reconcile`, `reap` and `halt --now` delete every `reaping` pod at once.
A list that fails resolves nothing. The scheduler resolves due intents from the list it reads every tick (so no
second create of the class is sent while one is open), `reconcile`, `status` and `reap` resolve them from the lists
they read, and `reap` never takes a pod whose intent is open. Any exit over an open intent emits the `may be billing`
warning.

For any plan `P`, `db_live_rate(P)` is the sum of `price_per_hr` across live `ledger` pods (`deleted_at IS NULL`)
whose current open `pod_holders` holder is `P` (including an `IDLE` pool pod until leased or terminated), plus open
`create_intents` of `P`. The burn limit is enforced where pods are taken: before every create (`db_live_rate(self) <=
max_burn(self)`), on every lease grant and deadline extension, and by the scheduler on every tick, which reads
`GET /v2/account/limits` (`spendRate.current` includes storage and pods made elsewhere) and compares
`spendRate.current` against `effective_burn_limit(self) = max_burn(self) + sum_{P != self} min(db_live_rate(P),
max_burn(P))`, where any holder with no `plan_limits` entry defaults to `max_burn(P) = 0` (zero credit). Concurrent
plans that each stay within their own `max_burn` therefore do not halt one another, a crashed sibling exceeding its
own `max_burn(P)` gets credit capped at `max_burn(P)`, and untracked outside spend slack is never multiplied across
plans. Above either bound a `burn` halt is latched; the scheduler also resolves due intents, deletes pods past their
own limit, and stops live pods when a halt in force says so (see "Halts"). The intents, the ledger, the holder spans,
the plan budgets, the plan limits, the denied candidates and the halts live in the state database
(`create_intents`, `ledger`, `pod_holders`, `budgets`, `plan_limits`, `denied_candidates`, `halts`), so `halt` works
with no scheduler running.

After a plan drains on a `PREPAID` account, `settle` compares the balance fall with the ledger against a tolerance of
`max(0.10 USD, 10%)`. The client's `run` and the scheduler both make the check (`run` for a plan it follows, the
scheduler for a plan whose client is gone and whose jobs and pod are drained), and a plan is concluded once: the
scheduler skips a plan `run` already settled. Runpod posts pod charges to the balance in steps about every five minutes,
so a fall still short of `ledger - tolerance` (or a transient balance read failure) is polled every 15 s for up to 8
minutes until the step lands (`run` sleeps; the scheduler keeps its tick non-blocking and polls on later ticks); a fall
already above `ledger + tolerance` latches at once, while a balance that stays unreadable across the whole
window logs `spend not settled` without latching a false mismatch (`POSTPAID` accounts have no prepaid credit balance to
diff). It is account-wide: the baseline is the balance at the plan's first create (or admitted lease extension), recorded in `budgets`, compared against
holder spans and unresolved creates from then on, so pods or storage created or billed elsewhere in the window (another
orchestrator, the console, a volume), or a charge that still has not posted after the 8-minute window, can make the two
differ and latch a `mismatch` halt. Only `halt --clear <id> --reason <text>`, typed by a human, lifts it, and until then
live pods are deleted after the 10-minute gather window. The scheduler's pending posting window is in memory: a
scheduler restart starts that plan's wait again (the plan stays a candidate, so the check is deferred, never lost),
while a concluded plan is never re-read.

### Halts

Every halt refuses new creates, and every lease grant or deadline extension that would hold a pod past the limit
it already has, until a human clears it. What it
does to the pods already running depends on its kind:

| Kind                                                                 | Running pods                                 |
| -------------------------------------------------------------------- | -------------------------------------------- |
| `drain`, `teardown`, `leader-unknown`                                | left alone                                   |
| `burn`, `payment`, `key`, `contract`, `breaker`, `mismatch`, `price` | 10 minutes to gather, then every one deleted |
| `now`                                                                | every one deleted at once                    |

One halt of each kind is in force at a time, `teardown` one per `pod_id` (`halts.pod_id`) that could not be deleted: a
later latch of the same kind (or the same `pod_id` for `teardown`) neither adds to it nor moves its date, and no kind
hides another. While several are in force the strictest decides what happens to running pods, each stays on record, and
every refused create or refused extension (and `halt --clear` while other halts remain) names all active halts in force so
an older `drain` never hides a stuck `teardown` pod. `--drain` and `--now` require `--reason <text>`; `--clear <id>
--reason <text>` lifts only the named halt row and records why it was cleared (`halt --list` shows ids, kinds, set
reasons and clear reasons). Clearing a `payment` halt also requires `RUNPOD_API_KEY` and a live
`GET /v2/billing/balance` read confirming that the balance reserve is restored.

```sh
cargo run -p poot-orchestrator --release -- halt --drain --reason "pause after sweep"   # no more creates, running work finishes
cargo run -p poot-orchestrator --release -- halt --now --reason "abort everything"      # no more creates, delete every pod now
cargo run -p poot-orchestrator --release -- halt --list                                  # every halt id, when/why set, when/why cleared
cargo run -p poot-orchestrator --release -- halt --clear 1 --reason "topped up balance" # lift one halt by id
```

`halt --now` first sends a DELETE by id for every pod in `ledger` that has not had a confirmed DELETE
(`ledger.delete_confirmed = 0`), before it reads any list, and keeps each id until a DELETE of it succeeds (a 404
counts): a list omission (`status`, `reconcile`, or an earlier interrupted `halt --now` setting `deleted_at`) never
stands in for a confirmed DELETE, so rerunning `halt --now` after an interruption still deletes every unconfirmed pod of
this database. Until every ledger pod has `delete_confirmed = 1`, and while a delete, a ledger read or a later list
fails or a create has no known outcome, it does not succeed: it tries again every 15 s and deletes the pod when it
appears, deduplicating deleted pod ids across by-id and list passes so one pod is never counted twice. Only a first list
that fails ends it early, after those first deletes, with an error that names any pod not confirmed deleted.

## Schema changes: `state reset`

The state database has a schema version (`PRAGMA user_version`). A binary opens a fresh file or its own version, and
refuses every other, older or newer, without writing to it. There are no migrations, and the file must not be deleted:
it holds the owner prefix of every pod, the spend ledger and any halt. The one way to switch an older database is

```sh
export RUNPOD_API_KEY=...
cargo run -p poot-orchestrator --release -- state reset
```

**Start no other orchestrator process while it runs**: no `scheduler`, `run`, `exec`, `hold`, `release`, `status`,
`reap`, `reconcile`, `watchdog`, `halt` or `serve`, from any build. A build of the old schema that has opened the file
before the switch finishes after it by stamping its own version over the new tables. The reset stops the dashboard,
scheduler, reconcile and watchdog units, but it cannot stop a command typed by hand or started by another agent. It
reads the version again 1 s after the switch and fails if it changed; then stop every orchestrator process and run
`state reset` again (it carries the halts of both builds). Never delete the file, whatever an old build's error says.

That check does not close the window. A process that was already waiting for the database tries again within about
100 ms, and the check waits for its commit, so it is seen. One that reaches its stamp more than 1 s after the switch (suspended, swapped out, or slow between opening
the file and stamping it) is **not** seen: the reset reports success and the file is stamped afterwards. This build then
refuses the file, `halt` included, so it rents nothing. An old build run after that accepts it, creates empty
`spend_creates` and `spend_halt` tables, and **can rent past a carried halt**, with no ledger history behind its budget
and reserve checks. So make sure no old-build process is left, start none, and before relying on the switch run this
build's `halt --list`: it refuses a stamped file.

It refuses while Runpod lists a pod of this database, a create intent is open, a pod has been known for under a minute
(the list may not show it yet), a run's process is alive or a pool lease is active (`leases.state IN ('granted', 'active')`),
and it refuses a newer schema. What the database alone refuses is refused before Runpod is asked for its list.

A create of schema 4 that got no answer is resolved by the reset itself, because that build resolved one only from
inside a `run` or `exec`, which then went on to rent (its `reap` and `halt --now` leave the row). The create must be at
least 250 s old (120 s after the POST plus the 130 s schema-4 pre-POST margin before its catalog, balance and write-lock
reads), and two lists 60 s apart must not show a pod of its name; the reset waits between them without holding
the database. A listed one refuses the reset: delete the pod first, on the RunPod dashboard or with `reap --all` of the
build that made it.

Then it backs the file up beside
it (`state.db.bak-<UTC>`) and rebuilds it in place, carrying over the owner prefix, the latched halts and the create
numbering; run history, the ledger and the halt history stay only in the backup. When the database is the default one
under `$HOME/.local/state`, which the dashboard serves, it also stops `poot-reconcile.timer`, `poot-reconcile.service`,
`poot-watchdog.timer`, `poot-watchdog.service`, `poot-scheduler.service` and `poot-dashboard.service`, installs the
running binary as `~/.local/bin/poot-orchestrator-dash` and starts again what was running. Build a release binary from
the commit you want the dashboard and scheduler to run. Any other `--state-db` leaves the units and that copy alone.

## Resilience

- **Durable state.** Every job transition and every attempt is committed to a SQLite DB
  (`$XDG_STATE_HOME/poot-orchestrator/state.db`, else `~/.local/state/poot-orchestrator/state.db`; override
  with `--state-db` / `PBO_STATE_DB`, and `status` prints the resolved path, `state_id`, and pod prefix). If
  the scheduler - or the whole machine - dies, the restarted scheduler reads the state back, reattaches to a
  session that is still running (or requeues its job on the same pod) and continues the plan; a `run` client that
  dies leaves its plan to the scheduler (see "Run after a crash").
- **One state dir per machine, not per checkout.** `reap` can only terminate pods it can see, so a
  per-checkout DB would hide one checkout's pods from another checkout's reap. Progress logs sit next to
  it in `logs/`.
- **The sweep survives a crash.** It runs in `tmux` on the pod, so it keeps going while the orchestrator is
  down. On its next tick the scheduler finds the sessions a lease actually left (`exec-*`, `bench-dl-*`,
  `convert-*`, `sweep-*` of the attempt's token), reattaches to the one still running and keeps streaming its
  progress; one it cannot reattach to is requeued and its pod re-probed (scenario `k`).
- **A job always ends in a terminal state:** `done`, `failed` (an error waiting cannot fix, or its charged
  budget is spent) or `cancelled` (SIGINT/SIGTERM to `run`, `--give-up-after-min`); `blocked` is not terminal
  (a halt, a breaker or the budget refuses its create) but give-up ends it the same way. A plan ends when every
  job of it is terminal.
- **No dangling pods.** A create intent is committed before the pod is asked for, and the pod is taken into the
  pool in the same transaction that records the create's answer. The scheduler resolves open intents every tick,
  and every pod it holds is leased to a job, idling under its TTL or deleted; `reap` cleans up manually for this
  state database (any prefixed pod no job and no open intent records; `reap --all` force-deletes every pod
  carrying this database's prefix). If the machine dies and never comes back, every pod carries `poot-deadman`
  (`POOT_DEADLINE_UNIX` and `POOT_MAX_AGE_UNIX <= created_at + 12 h`) to self-delete; from another machine or a
  fresh state database, `reap --list-foreign` prints pods of another state id (without deleting them) so an
  operator can inspect or terminate them explicitly.

## Pool scheduler (schema 12)

`run`, `exec`, `hold`, and `release` run on a single-pod-per-GPU-class pool owned by one `poot-orchestrator scheduler`
process (`poot-scheduler.service`, schema 12: `pods` pool columns plus `scheduler`, `gpu_classes`, `jobs`,
`job_attempts`, `leases`, `operations`, `pod_events`, `backoff`, `budgets` (with the settle baseline), `halts` and
`host_keys`;
legacy `--keep`, `--keep-pod`, `--keep-warm`, `--reuse-pod`, `--pod-ttl`, `runs.warm_until` and the `runs` /
`model_runs` tables are deleted with zero shims, and `state reset` is what carries an older database over).

- **Pure `Observe -> Decide -> Act` loop.** Every 30 s tick the scheduler observes RunPod + SQLite + completed background
  transfers, computes pure actions in `decide()`, and executes them. Clients (`run`, `exec`, `hold`) never spawn the
  scheduler: they validate inputs, SHA-256 hash local uploads, pin the image digest, commit `gpu_classes` and `jobs`
  rows to SQLite, and follow the jobs' logs until completion (or, for `hold`, until the lease is granted).
- **Singleton leader election (`scheduler` table).** Only one scheduler may own a state database. A second scheduler
  while the holder is `Live` refuses to start. After 180 s without a heartbeat, a `Dead` holder is replaced - and takes
  over the leases its predecessor left, reattaching to a session that still runs or requeueing the job - while an
  `Unknown` holder (unreadable `/proc`, another host, or another PID namespace) refuses takeover and latches
  `HaltKind::LeaderUnknown` (`PodStop::Never`, refusing creates while leaving running pods to finish or expire via
  their pod-side dead-man deadline).
- **Shadow mode (`scheduler --shadow`).** Runs the Observe and Decide phases read-only against RunPod and SQLite,
  logging planned actions without acquiring leadership or issuing any `POST`/`DELETE` or pod SSH writes (rollout step 1).
- **Pod reuse and idle TTL.** A pool pod transitions `BOOTING -> IDLE -> LEASED -> IDLE -> TERMINATING -> TERMINATED`.
  Each pod holds at most one active lease (`leases_active_pod` partial unique index). When an `exec` finishes or a
  `hold` is released, the pod returns to `IDLE` for `idle_ttl_secs` (default 15 minutes) so a follow-up job on the same
  GPU class starts without re-provisioning or re-pulling the image. Once idle expires (or `max_age_at` is reached), the
  scheduler deletes it.
- **Probes and CUDA floor.** Fresh pool pods pass `gpu.minCudaVersion` (`major.minor`) in the RunPod create body, are
  verified against host CUDA once ready, and are probed over SSH for GPU/driver/CPU hardware (`hardware_json`), host
  key, and uplink speed before entering `IDLE`.
- **Host keys (discard on landing).** A probe failure or a host fault records the host's key - the data center, the
  `ssh.direct` host and the probed GPU name, driver and host CPU - in `host_keys` for 24 hours. A new pod that lands
  on a recorded key is discarded at its first probe: a `host_key_discard` pod event, an uncharged `Capacity` attempt
  for the job it was bought for and a class backoff. The pod is never excluded at create (v2 has no machine id or
  host filter), and the record expires on its own after 24 hours.
- **Background transfers and content-addressed cache.** Uploads run on a bounded 2-thread background worker pool so
  large uploads (e.g. 1.8 GB at 3 MB/s) never block scheduler ticks or lease heartbeats. Each uploaded file is staged to
  a unique temporary path, atomically renamed into `/workspace/cache/<sha256>`, and copied (`cp -f --reflink=auto` when
  supported) to its destination so `patchelf`/`chmod` never mutates the shared cache; a later job uploading the same
  SHA-256 hits the cache directly.
- **Several plans share the pool.** Jobs of different plans are submitted while the scheduler runs and are served
  from the same classes. Each plan keeps its own `budgets` row, holder spans and burn limit: a budget refusal blocks
  only that plan's jobs (and latches no halt - a budget is never a halt), while the halts a human or the account
  latches keep refusing every plan, as design 3 defines them.

### Per-state pod-side deadlines and safety layers

RunPod pods have no native lifetime and bill until deleted, so two independent layers enforce every pod's lifetime
(POOT-ADR-0121):

- **The pod's own dead-man watcher (`poot-deadman`).** Every pod carries `POOT_DEADLINE_UNIX` and immutable
  `POOT_MAX_AGE_UNIX` (`<= created_at + 12 h`) in its create-body `env`. The bench image's `/start.sh` starts
  `/usr/local/bin/poot-deadman` before `sshd`. Whenever a pool pod changes state, the scheduler updates both
  `ledger.expires_at` / `pods.deadline_at` and `/run/poot/deadline` on the pod:
  - `BOOTING`: `min(boot_deadline_at + 5 min, max_age_at)` (at creation)
  - `IDLE`: `min(now + idle_ttl + 5 min, max_age_at)`
  - `LEASED`: `min(granted_at + job_budget + 15 min, max_age_at)` for `exec`/`bench` (or
    `min(granted_at + hold_duration + 5 min, max_age_at)` for `hold`) -- never shortened to the lease heartbeat expiry
    window, so a healthy job running up to its budget is never killed by a lease-window deadline
    Every 30 s `poot-deadman` computes `min(file_deadline or POOT_DEADLINE_UNIX, POOT_MAX_AGE_UNIX)`; once reached, it
    calls `DELETE https://api.runpod.io/v2/pods/$RUNPOD_POD_ID` with the pod-injected key, falling back to pinned
    `/usr/local/bin/runpodctl` (v3.1.1) `remove pod` if v2 DELETE does not confirm deletion, retrying every 60 s.
- **This machine's safety passes (`reconcile` and `watchdog`).** `reconcile` deletes `reaping` ledger pods and records
  pods RunPod no longer lists as terminated. `watchdog` is an independent safety pass that lists pods once, runs
  `reconcile_listed`, and deletes ONLY pods this database can prove it created (carrying this database's
  `PodOwnerPrefix` or recorded in `ledger`; foreign pods are never touched) when (a) age exceeds `MAX_POD_AGE + 10 min`,
  (b) `state_meta['scheduler_heartbeat_unix']` is stale (`> 15 min`, or no live local holder owns the pod when no
  scheduler heartbeat exists) and the pod's recorded deadline (`ledger.expires_at`) has passed by `>= 10 min` (a fresh
  heartbeat `<= 15 min` suppresses rule (b)), or (c) a prefixed orphan has no active `pods` row (or is `reaping`), no
  open `create_intent`, and is older than `LISTING_GRACE_SECS`. A delete that fails, or that cannot be sent for lack of
  an API key, **latches a `teardown` spend halt** (or `key` halt on HTTP 401), refusing new creates without touching
  running pods until a human runs `halt --clear <id> --reason <text>`.

### Systemd user units

On this machine `poot-scheduler.service` runs the continuous pool scheduler, `poot-reconcile.timer` runs `reconcile`
every 10 minutes, and `poot-watchdog.timer` runs `watchdog` every 5 minutes, all reading the sops-nix durable
`RUNPOD_API_KEY` from `%t/secrets/poot-runpod-env` (mode `0600`, surviving reboots) and executing
`~/.local/bin/poot-orchestrator-dash`:

```ini
# ~/.config/systemd/user/poot-scheduler.service
[Unit]
Description=poot orchestrator: single-pod-per-class GPU pool scheduler
After=sops-nix.service

[Service]
Type=simple
WorkingDirectory=%h/dev/poot
EnvironmentFile=%t/secrets/poot-runpod-env
ExecStart=%h/.local/bin/poot-orchestrator-dash scheduler
Restart=on-failure
RestartSec=10
MemoryMax=1G

[Install]
WantedBy=default.target
```

```ini
# ~/.config/systemd/user/poot-watchdog.service
[Unit]
Description=poot orchestrator: independent safety watchdog for owned RunPod pods
After=sops-nix.service

[Service]
Type=oneshot
WorkingDirectory=%h/dev/poot
EnvironmentFile=%t/secrets/poot-runpod-env
ExecStart=%h/.local/bin/poot-orchestrator-dash watchdog
MemoryMax=512M
Nice=10
```

```ini
# ~/.config/systemd/user/poot-watchdog.timer
[Unit]
Description=poot orchestrator watchdog, every 5 minutes

[Timer]
OnBootSec=2min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
```

For rollout step 1 (read-only observation before enabling the active service):

```sh
export RUNPOD_API_KEY=...
cargo run -p poot-orchestrator --release -- scheduler --shadow
```

## Usage

```sh
export RUNPOD_API_KEY=...                      # a RunPod API key (pod create/terminate)

# full sweep of all poot-supported models at HEAD:
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0

# specific models / GPU / ref:
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0 --models qwen2.5-0.5b,qwen3-0.6b --gpu-types "NVIDIA GeForce RTX 3090"
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0 --git-ref v0.3.0          # builds that ref from a clean worktree

# five repeats of the matrix per model (`<run-id>-r1` .. `-r5` under the results root), the baseline `bench compare` wants:
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0 --models qwen2.5-0.5b --repeats 5

# build + validate config without touching RunPod:
cargo run -p poot-orchestrator --release -- run --budget-usd 3 --max-price-per-hour 1.0 --dry-run

# clean up orphaned pods of this state database's prefix (safe anytime); --all force-kills every pod of this state database;
# --list-foreign prints pods not owned by this state database (another state id or manual pods) and deletes nothing:
cargo run -p poot-orchestrator --release -- reap
cargo run -p poot-orchestrator --release -- reap --all
cargo run -p poot-orchestrator --release -- reap --list-foreign

# the periodic pass, safe for a timer: delete `reaping` ledger pods, then
# record pods RunPod no longer lists as terminated (a failed list records nothing). `reap` also cleans orphans; `status` only records:
cargo run -p poot-orchestrator --release -- reconcile

# independent safety watchdog pass (every 5 min via poot-watchdog.timer): reconcile list, then delete owned pods past
# max_age + 10 min, past deadline + 10 min when scheduler heartbeat is stale (> 15 min) or no live holder owns them,
# or aged prefixed orphans with no active pods row and no open intent (foreign pods are never touched):
cargo run -p poot-orchestrator --release -- watchdog

# state db path + state id / pod prefix, scheduler, runs, pool jobs/leases and live pods (reconciles first when RUNPOD_API_KEY is set):
cargo run -p poot-orchestrator --release -- status

# web dashboard (auto-refreshing runs + phases + per-model progress + live logs) at http://127.0.0.1:8787:
cargo run -p poot-orchestrator --release -- serve            # or: just sweep-ui
cargo run -p poot-orchestrator --release -- serve --addr 0.0.0.0:8787   # bind all interfaces

# build (+ smoke, then optionally push) the bench container image via podman, streaming progress to an observable log:
cargo run -p poot-orchestrator --release -- image --dockerfile docker/Dockerfile --tag latest --push   # or: just sweep-image ...

# tail a run/build log captured by the orchestrator (no name = list them):
cargo run -p poot-orchestrator --release -- logs image-latest.log --follow   # or: just sweep-logs ...

# run the continuous pool scheduler service (or --shadow for read-only observation):
cargo run -p poot-orchestrator --release -- scheduler
cargo run -p poot-orchestrator --release -- scheduler --shadow

# one-off job on the pool (returns pod to IDLE for 15-min TTL after command exits; uploads cached by SHA-256):
cargo run -p poot-orchestrator --release -- exec --budget-usd 3 --max-price-per-hour 1.0 --image ghcr.io/kikijiki/poot-bench:latest --bin <binary> --cmd '<args>'

# interactive hold lease on a pool pod (prints SSH endpoint and lease token), then release when done:
cargo run -p poot-orchestrator --release -- hold --budget-usd 3 --max-price-per-hour 1.0 --for 45m
cargo run -p poot-orchestrator --release -- release <lease-token>
```

`run` follows its plan until every job of it ends. SIGINT/SIGTERM cancels the plan's jobs (`cancelled`) instead of
leaving them running.

### Run after a crash

There is no resume: every `run` invocation mints a fresh plan id (`run-<epoch>-<pid>`), so it never picks up an
earlier one. After a **hard kill** (SIGKILL, power loss, a dead machine) nothing follows the plan anymore, but the
scheduler keeps working its jobs to the end and their result sets land - watch it with `status` or `serve`. To
submit the same cells again while that plan is still unfinished is **refused**, because it would buy the same work
and the same spend twice:

```text
an earlier run of the same request is unfinished: plan run-1765000000-1234 still has 2 of its 3 job(s) not
terminal - run-1765000000-1234-1 (queued), run-1765000000-1234-2 (running). Its cells (a, b, c) are part of
this request, and nothing follows that plan anymore (its client is gone; the scheduler keeps running its jobs
to the end, and their result sets land), so submitting these cells again would duplicate work and spend. Watch
it with `poot-orchestrator status` and run again once its jobs are terminal, or pass --allow-unfinished-plan to
submit anyway.
```

The refusal compares a **request** - everything that decides what the cells measure - and needs all of it to
match, plus at least one of your models to be among that plan's cells, plus at least one of that plan's jobs
still non-terminal (a plan whose jobs have all ended is not a duplicate of anything, and its finished jobs do
not hide it while others still run):

| compared                        | what it is in the command                                                                                                     |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| models, `--repeats`             | `--models`, `--repeats`                                                                                                       |
| the GPU class                   | `--image` (its digest), `--gpu-types`, `--cloud`, `--container-disk-gb`, `--min-cuda-version`, `--data-center`, the class env |
| the price cap                   | `--max-price-per-hour`                                                                                                        |
| the scenario                    | `--scenario`                                                                                                                  |
| the ref under test              | `--git-ref` with its short sha, exactly as each job's payload records it                                                      |
| the results root and model root | `POOT_BENCH_RESULTS`, `--network-volume-id`                                                                                   |
| `--extend-set`                  | the set id being extended (a fresh run and an extension of the same models never match)                                       |
| the sweep timeout               | `--sweep-timeout-s`                                                                                                           |

Not compared: `--budget-usd`, `--max-burn-usd-per-hour`, `--give-up-after-min`, `--ssh-key`,
`--provision-timeout-s`, and which binary is handed to the pod (`--poot-bin`, and local edits that do not move
`--git-ref`). The ref is compared as the payload records it, not as built bytes, so the answer is known before
anything is built; those flags bound what a run may spend, wait on or execute, not what it measures - the same
cells under a larger budget are still the same cells, and are refused the same way. Anything else that differs
is at your own risk: `--allow-unfinished-plan` submits anyway, and `--dry-run` is never refused.

The check itself runs before anything is built - only `git rev-parse` and the image pin (plus the CUDA-floor
lookup the class id needs) come first - so a refused `run` costs no release build, no scratch worktree and no
database row, and nothing is ever rented.

Key flags (see `run --help` for all): `--git-ref`, `--models`, `--scenario`, `--gpu-types` (tried in
order), `--cloud` (COMMUNITY/SECURE/ALL), `--image`, `--ssh-key`, `--repeats`, `--give-up-after-min`,
`--allow-unfinished-plan`, `--sweep-timeout-s`, `--poot-bin` (skip the build), `--dry-run`.

- `--give-up-after-min N` ends the wait for capacity after N minutes: every queued or blocked job of the plan is
  `cancelled`, naming the GPU types tried. Without it provisioning never gives up.
- `--allow-unfinished-plan` submits even though an unfinished plan of the same request is still in the pool (see
  "Run after a crash"). By default `run` refuses until that plan's jobs are terminal.
- `--extend-set <SET_ID>` adds repeats to the sets of an earlier run (its set id, `run-<epoch>-<pid>`, the prefix
  of the sets' pod-side names): pass a larger `--repeats` and the repeats already gathered are not run again.
  Every selected model must already have a gathered set of it. Use the same `--poot-bin` as the first run.
  The pod must have the sets' hardware: once it is up the run compares its GPU name, driver and host CPU model with
  the `env.json` of every set being extended, and on a mismatch ends and terminates the pod with one line saying
  what differs. TTFT and per-point times depend on the host CPU, so repeats from another host are another cell,
  not more repeats of this one.
- `--skip-repeats 1,2` is a `bench.py run` flag, not an orchestrator one: the orchestrator passes it so a
  replacement pod runs only the repeats whose sets are not yet local.

The `exec` subcommand submits an exec job to the pool scheduler: the scheduler leases an `IDLE` pod matching the full
requested pod shape (`image`, `gpu_types`, `gpu_count`, `clouds`, `container_disk_gb`, `min_cuda`, `data_centers`,
`env`, and known `cost_per_hr` within `--max-price-per-hour`; an `IDLE` pod whose class shape changed is terminated
instead of leased, and an explicit `--gpu-class` refuses overwriting an active class with a different shape), uploads
`--bin` (patchelf'd to the stock glibc loader) and repeatable `--upload local:remote` files in the background using the
`/workspace/cache/<sha256>` cache, runs optional `--setup` and required `--cmd`, streams captured output logs while
running and drains any remaining bytes on completion or `--max-cmd` timeout, and returns the pod to `IDLE` for its
15-minute idle TTL. Useful flags:
`--gpu-class <id>`, `--gpu-count N`, `--gpu-types`, `--cloud`, `--image`, `--min-cuda-version`, `--max-cmd <dur>`,
`--env KEY=VAL` (repeatable create-time container env; `exec` defaults `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`).
`hold --for <dur>` acquires an interactive lease and prints the pod's SSH command and lease token; `release <token>`
returns the pod to `IDLE`.

`exec` resolves `--image` (default `ghcr.io/kikijiki/poot-bench:latest`; a name with no registry host is
on Docker Hub) to a digest before submitting the job, and the pod runs the
digest reference, so a tag that moves mid-run cannot change the image. A refused or failed resolution stops
`exec` before any job is enqueued.

The `image` subcommand runs a no-GPU smoke check after a build, and before a push when `--push` is used. It
verifies the Vulkan loader (`libvulkan.so.1`), `vulkaninfo`, the transformer import, and the baked runner
binaries, so image failures are caught before paid pods use the tag.

## Provisioning

`run` and `exec` cycle through `--gpu-types` in order, each in COMMUNITY and then SECURE (`--cloud all`; RunPod
has no "any cloud" value, and COMMUNITY is the cheaper cloud for the same GPU, so it goes first). Every create
logs where the pod landed and what it bills (`pod X created: COMMUNITY 0.22 per hour`), and `status` and the
dashboard show each live pod's cloud and hourly price. `--max-price-per-hour USD` (optional) caps what a pod may bill per hour, for `run` and `exec` alike. Before a create the
GPU catalog (`GET /v2/catalog/gpus`, per-GPU price per cloud times `--gpu-count`) refuses an over-cap cloud without
creating anything, and skips a cloud that does not offer the GPU type; both are a capacity miss for that cloud, and
the wait line then reads `no price cap ... for any of ...`. The price of the created pod (`cost`, from the create answer, else
one read of the pod) is the backstop when the catalog is unreachable or omits the type: an over-cap pod is
deleted (the delete is retried with 2, 4, 8 s backoff, and a refused delete never aborts the run: it is logged
loudly, retried later and left for `reap`). A pod whose price RunPod never reports is deleted at once and latches a
`price` halt. A pool pod is leased only
when its full create shape matches the class and its recorded price is known and within the job's cap. The `--cloud all` order is fixed (COMMUNITY, then SECURE), not computed per GPU type. When a whole pass finds no capacity it waits 20 s, then 1.5x longer after every pass
up to 5 minutes, with up to 10% jitter, and tries again; the run's status reads
`provisioning (waiting for capacity, pass k)`. A refusal counts as waitable when it is RunPod's no-capacity 400 ("no instances available with the requested
specifications"), an HTTP 403 (`CandidateDenied`, which skips that `(gpu, cloud)` pair for 24 h in `denied_candidates`
and keeps trying remaining clouds and GPUs without failing the run merely because every cloud refused with 403), or an
HTTP 429 (`RateLimited`, which pauses the whole `RunPod` client for `Retry-After` seconds -- defaulting to 10 s and
capped at 300 s -- on both reads and creates without advancing class capacity backoff); so do an ambiguous create that
resolved absent and a pod that does not boot in time. HTTP 401 on any read, delete or create latches a `key` halt and
stops at once, as do 402 (`payment`) and 413/422 (`contract`). A 5xx or a transport error on create is an ambiguous
create (above). A per-candidate non-capacity refusal (such as an unknown GPU 400) tries the remaining clouds and GPUs in
the pass and fails the run only when every candidate across all requested GPUs and clouds failed for good.

**CUDA floor.** There is no CUDA filter by default. A pod's CUDA driver is the host's, while the CUDA toolkit is the
image's, so a floor only means "a host driver new enough for the image's CUDA". `--min-cuda-version V`
(`major.minor[.patch]`, compared as numbers, so 13.10 is newer than 13.9) is an optional explicit floor; without it
an image that declares what it needs through the label `org.poot.bench.min-cuda` (the poot bench image says 13.0)
sets the default floor for itself, and an image with no label has none. When set, the create body sends
`gpu.minCudaVersion` (`major.minor`), and the floor is also verified on the `cudaVersion` the pod reports right after
the create (again once the pod has a host, when the API had none yet). A pod below the floor is terminated at once,
logged, and counts as a capacity miss (a short pause, then the next attempt). Every create logs the pod's GPU and
reported CUDA version. A pod reporting no version is kept.

A host whose driver cannot run the image's CUDA is a pod fault, not a failed cell: when the runner or the pod-side
setup fails with "CUDA driver version is insufficient for CUDA runtime version", `cudaErrorInsufficientDriver`,
a `cuInit` failure, "no CUDA-capable device is detected" or the container hook's `unsatisfied condition: cuda>=`,
the pod is replaced (the attempt records `HostFault`, uncharged) and the failure counts neither as a failed cell
nor toward the three identical failures that skip a cell.

## Jobs, attempts and failures

`run`, `exec` and `hold` commit jobs; the scheduler leases a pod to a job and drives it (setup, sweep, gather).
Every attempt a job makes is a row in `job_attempts`: the pod it ran on, the host identity (GPU, driver, host CPU)
its first gathered repeat pinned, when it started and ended, how many repeats it gathered, the failure **cause**
and whether the failure was **charged** to the job's budget (design 6.3). `status`, the dashboard and the
scenario checker read those rows; nothing infers a failure from log text.

The causes are the outcome taxonomy (design 6.1/6.3): `Capacity` (a pass found no pod; costs nothing),
`BootFault` (no ssh endpoint by the boot deadline, or the pod exited or errored while booting), `Unhealthy` (a
pre-lease probe found no GPU, held VRAM, a short disk or a hopeless uplink), `HostFault` (the GPU is unusable:
driver markers, `gpu=None`, the GPU vanished mid-run), `PodLost` (the pod is gone or stopped), `SetupFault`
(model files missing after setup), `Transient` (a hiccup; the pod still answers), `BenchFlaky` /
`BenchDeterministic` (a repeat's own failure), `LocalFault` (this machine failed), `StaleBinary`, `Orphaned`,
`Cancelled` and `Retired`. How a job recovers:

- **Lost pod.** A pod RunPod no longer lists, or one stopped outside us, is deleted and recorded `PodLost`
  (uncharged), the lease ends and the job is requeued (`retry_wait`): the next attempt runs setup again on
  another pod and runs only the repeats not yet local (`--skip-repeats`).
- **Dead GPU.** Before a sweep starts and at every incremental gather the pod is probed (`nvidia-smi -L`, or
  `rocminfo`). A set whose `env.json` lists no GPU, or whose rows carry a CUDA host-fault marker (a CPU fallback
  is an error, never a result), is quarantined in `rejected/` and never gathered; the attempt records `HostFault`
  (uncharged), the pod is revoked and the job requeued, so the repeat count stays honest.
- **Missing model files.** A repeat in which nothing measured and a row says the model files are absent is a
  `SetupFault`; the setup runs again on the replacement pod after a backoff, and the job ends `failed` naming the
  model when the redo fails too.
- **Transient failure.** Any other failure first checks that the pod still answers; if it does, the attempt is
  retried on that pod after a pause, up to five times per step, before it is judged.
- **This machine failed (`LocalFault`).** The job is paused and its lease and pod kept for at most 30 minutes -
  the results may exist only on the pod, so the job log prints the pull command - with an `ALARM:` line. The
  hold then ends with the hard-stop order for that pod: the job ends `failed` with its uncharged `LocalFault`
  attempt and the pod is deleted. A latched halt ends the hold at once, and so does the budget: keeping the pod
  alive to the end of the hold is a deadline extension, which the `SpendGuard` admits or refuses like any other
  spend (design 6.3).
- **A repeat that keeps failing.** A repeat failure is _charged_: the same failure key on two distinct healthy
  hosts, or three times on one, is `BenchDeterministic` - the repeat is written as a complete set holding one
  `error` row (with an `env.json` note and a `report.md`) and the job ends `failed`, while other jobs continue -
  and anything less is `BenchFlaky`, retried after a pause on the same pod. At most three charged attempts per
  repeat and six per job: past either the job ends `failed` (`repeat budget exhausted ...`, `attempt budget
exhausted ...`). Pod-side faults are never charged, so a bad host cannot eat the job's budget.
- **Blocked.** A create refused by a latched halt, a spent breaker or the budget leaves the job `blocked`
  (design 4.2: visible rather than failed, and no longer asking for a create every tick); `--give-up-after-min`
  cancels it when the user bounded the wait.
- **Signals.** SIGINT or SIGTERM to `run` cancels every job of its plan (`cancelled`, exit 130) and exits; the
  scheduler then ends the lease and the pod returns to its idle TTL (or is deleted if its deadline passed).

Owner liveness (`ExecOwner`: hostname, boot id, pid namespace, pid and process start ticks) still decides
scheduler leadership, lease takeover, `reap`/`watchdog` protection and `state reset`'s `LiveRuns` refusal. There
is no run row anymore (schema 12): what a hard kill leaves behind is a plan of jobs the scheduler finishes, see
"Run after a crash" under Usage.

## Incremental gather

While a model sweeps, the orchestrator asks the pod about every two minutes which repeats are complete
(`env.json`, `results.jsonl` and `report.md` all non-empty; the harness writes `report.md` last) and copies
each one into a staging directory under `benchmarks/.orchestrator/`. A copy is checked with the harness's own
identity rule (`result_contract.committed_row_errors`); a set that fails it is moved to
`benchmarks/.orchestrator/rejected/` and reported, never left in `results/`. A set that passes is moved into
the results root under the name every committed set has, `<date>-<gpu>-<model>-<time>-r<N>`: the date and
time are when the set started, the GPU slug comes from the set's `env.json`, as `bench.py` names a run directory.
A pod lost mid-sweep therefore costs only the repeat in flight, a multi-model run has model A's sets local while
model B runs, and `bench index` accepts the sets as gathered. The perf page needs at least 5 repeats per set.

A set with no `ok` row (every cell errored) would break the harness rule that every indexed run measured
something, so it is gathered into `failed-results/<same name>/` beside the results root instead (git-ignored, never read by
`bench index`, the perf page or `compare-committed`); a set that mixes `ok` and `error` rows stays in `results/`,
where the harness handles error rows. A failed set counts as gathered, so it is not run again.

**Live results.** The scheduler's bench engine, not the `run` client, owns this: about every 20 s of a sweep it
reads the rows the pod has so far (the harness appends one per finished cell) and mirrors them, with `env.json`
once it exists, into `<committed name>.partial/` in the results root, replacing the previous copy. A `.partial`
directory is not a set: the harness tools skip it (`bench.PARTIAL_SUFFIX`), git ignores it, and it is removed
when the complete set is gathered. The engine also keeps the harness's latest `[progress]` line
(`isl N done (k/4)`, ETA) in `benchmarks/.orchestrator/progress/<run id>.txt`. The `run` client only tails the
job log files; `serve` only reads these files and the DB.

## Web dashboard

`serve` starts a read-only web UI (default `http://127.0.0.1:8787`) over the same SQLite state DB. It is a
React 19 + recharts single-page app (source in `ui/`, built by Vite into one inlined offline HTML) that polls
the API every few seconds. It only reads (WAL allows concurrent readers), so it is safe to run in a second
terminal during a `run`. The design, the audit of the previous UI and the screenshots are in `ui/design/`.

Views (`?view=`): **Overview** (what runs, what waits for capacity with pass, minutes waited and price cap, pods
with price/uptime/owner, the spend of the last 24 h and the burn rate, failures with their reasons and pod
replacements), **Runs** (a filterable list named by what each run ran, with a Summary, a live Log with search and
copy, Results as Table / Charts / Failures, and the Pod), **Pods**, **Compare** (decode curves of several runs
overlaid), **Images**, **Serve**. Every view has loading, empty and error states, a light and a dark theme,
keyboard navigation and a stacked layout on narrow screens. The page registry (`ui/src/pages.tsx`) is one record
per view: the scheduler views of POOT-1358 are further records, not a new shell.

Endpoints: `/` (page), `/api/state`, `/api/overview`, `/api/results?run=<id>`, `/api/logfiles`, `/api/log`,
`/api/serve-metrics`, `/healthz`; their fields are documented in the header of `src/web.rs`. `/api/state` only
ever gains fields (`scripts/status-board` reads it).

- A run's sets are found from the DB's recorded set ids, under the name they were gathered as, in `results/` or
  `failed-results/`, or as the `.partial` mirror of a set still being swept, which the Results tab shows while
  the run sweeps (marked partial, with its age and last cell). `/api/results` answers `{sets, reason}`: an exec
  run, or a run that ended before any set, says why it has none instead of an empty page, and an exec run has no
  Results tab.
- The pill of a run that ended its sweep is derived from its gathered rows: all cells ok is green `done`, some
  errors amber `done with errors (n of m cells failed)`, every cell errored red `done: all cells failed`. An
  `incomplete: <model valid/requested>` run is amber and says which models are short of sets.
- Pods are checked against RunPod's own list (read-only `GET /pods`, every 30 s on a background thread, needs
  `RUNPOD_API_KEY` in the environment of `serve`). A pod the DB calls live that RunPod does not list reads
  "missing at RunPod" and stops counting display uptime; one RunPod could not be asked about reads "unverified" with
  the reason. Spend (`spend_24h_usd`, `burn_usd_per_hr`, `billing_pods` on `/api/overview`, and `cost_usd` /
  `accrued_usd` on `/api/state`) is read from the `SpendGuard` ledger (`pod_holders`, `ledger`, `create_intents`), not
  from `pods`.
- A run waiting for capacity shows the last pass its log reported (`/api/state` `wait`).
- The view is kept in the URL (`?view=&run=&tab=&sub=&image=&cmp=`), so a reload, the back/forward buttons and a
  shared link keep it; unknown values fall back to the defaults.
- `just dashboard-check` (also run by `just test`) runs the UI unit and component tests (`npm test` in `ui/`,
  esbuild-bundled, `node --test`; no browser) and verifies `src/dashboard.html` matches a fresh build of `ui/`.
  `just dashboard-build` regenerates `src/dashboard.html`. `npm run build && CHROMIUM=<chromium> npm run screens -- <dir>`
  in `ui/` renders every view against the fixture API (`ui/src/fixtures.ts`, the same data the component tests use)
  with headless Chromium.

## Simulated world and OpenAPI contract checks (`dev`)

`src/sim/` ships in the binary and provides an isolated, virtual-time test world validated against a committed snapshot
of RunPod's public REST v2 OpenAPI 3.1 document (`tests/fixtures/runpod-v2-openapi.json`, fetched 2026-12-06,
sha256 `ee63b7d169e48cfdd7bc7caf28c0c595c07bea8e9507c73cea67cbee6aa8f180`).

- **In-process OpenAPI validation (`src/sim/openapi.rs`, `src/sim/mock_v2.rs`).** The loopback mock v2 service
  (`tiny_http` on `127.0.0.1:0`) serves the nine v2 operations the client uses (`POST /v2/pods`, `GET /v2/pods` with
  cursor pagination, `GET /v2/pods/{id}`, `GET /v2/pods/{id}/logs`, `DELETE /v2/pods/{id}`, `GET /v2/catalog/gpus`,
  `GET /v2/billing/balance`, `GET /v2/account/limits`, `GET /v2/billing/pods`). Every request received and every
  response emitted is validated
  against the committed OpenAPI snapshot (JSON Schema 2020-12, including `unevaluatedProperties: false`, required
  fields, and RFC 9457 problem documents). `SimWorld` maintains an independent billing model and ledger (compute while
  running, container disk while existing including `EXITED`) and enforces pod-side dead-man deadlines.
- **Simulate-mode isolation (`SimEnv`).** `SimEnv` has no API key field, never reads `RUNPOD_API_KEY`, never opens the
  host state database, and refuses any non-loopback base URL (`RunPod::with_sim_base`).
- **Virtual time and typed pod transport (`src/clock.rs`, `src/shell.rs`, `src/sim/clock.rs`, `src/sim/shell.rs`).**
  `Clock` exposes `now() -> Timestamp`, `monotonic() -> Tick`, `sleep_until(Tick)`, and `Deadline`. `SimClock` advances
  virtual time to `min(target, next_world_event)`, fails if a single `sleep_until` consumes 50 ms or more of real wall
  time, and prints its deterministic RNG seed on failure. `clippy.toml` bans direct `std::thread::sleep`,
  `std::time::Instant::now`, and `std::time::SystemTime::now` in pool, scheduler, shell, and simulator code.
  `PodShell` (`SshShell` in production, `SimShell` in simulation) executes typed `PodOp` commands while charging virtual
  time, and `BackgroundOpRunner` drives multi-tick `Upload` and `FetchSet` transfers without blocking ticks past 60 s.
- **Scenarios, per-tick invariants, and crash boundaries (`scenarios/`, `src/sim/scenario.rs`, `src/sim/checker.rs`,
  `src/sim/harness.rs`).** TOML scenarios under `scenarios/` cover capacity droughts (`a`), unpublished SSH endpoints
  (`b`), 35-minute image pulls (`e`), ghost pods (`p`), orchestrator restarts mid-plan (`k`), pool lease & reuse (`n`),
  hold/release leases (`j`), non-blocking 1.8 GB uploads with SHA-256 cache hits (`q`), two-scheduler leader
  election (`ab`), refused deletes that the pod's own deadline ends (`u`), a pod list failing for 45 minutes with
  creates blocked after 30 (`v`), a forced too-short lease deadline the checker must reject (`y`), a blocked upload
  that fails its attempt `Transient` (`z`), a lost key that latches `key` (`aa`), `halt --now` with the scheduler
  dead (`ac`), a boot-failure loop stopped by `breaker` (`ad`), two plans sharing one pool with their own budgets
  (`mp`), a recorded host key discarding the pod that lands on it (`hk`), and the bounded `LocalFault` hold
  (`lf-*`). Every tick checks invariants 1-8 (including per-state pod-side deadlines) plus end-of-scenario leak
  and independent-ledger assertions. Crash runs drop all in-memory state at each action boundary, reopen the on-disk
  SQLite DB against the same mock world, and recover across 8 seeds (`POOT_SIM_SEEDS` overrides the count).
- **Developer CLI commands:**
  - `poot-orchestrator dev openapi-drift [--url <URL> | --file <PATH>]`: read-only check (no API key) that fetches
    RunPod's live v2 OpenAPI document and reports structural drift on the nine used operations and their reachable
    schemas. Never runs inside `just test`.
  - `poot-orchestrator dev sim <SCENARIO_TOML> [--seed N] [--crash-matrix]`: runs a scenario TOML locally against the
    in-process mock inside `SimEnv` (never reads `RUNPOD_API_KEY` or touches host `state.db`).

## Design notes

- Runpod is reached via its REST v2 API (`https://api.runpod.io/v2`, Bearer auth; v1 was retired on 2026-11-15):
  pods, the GPU price catalog and list pagination all use it, and the agent-facing MCP is not available to a
  standalone program.
- The dashboard uses `tiny_http` (blocking, no tokio) to match the crate's synchronous design. The served
  page is `src/dashboard.html`, baked in with `include_str!`. It is the committed build output of the `ui/`
  React app (Vite + vite-plugin-singlefile); regenerate it after editing `ui/` with `just dashboard-build`
  (`just dashboard-check` in `just test` fails when `ui/` changes without rebuilding). The Rust crate itself
  has no Cargo build script.
- The decision logic (manifest parse, model selection, job admission and backoff, reap targeting) is pure and unit-tested
  (`cargo test`); the I/O wrappers (`db`, `runpod`, `ssh`) are thin.
- Part of the poot workspace. Run from the repo root as
  `cargo run -p poot-orchestrator [--release] -- <subcommand>`.

## Network-volume model cache (optional; currently unused)

Not used by default: the bench models are small (qwen3-0.6b downloads in ~15s on the pod), and a volume is
datacenter-locked while SECURE sm_86 stock floats between datacenters, so pinning to one DC fails to
provision whenever that DC is out of stock. It remains an option for large models, where the per-pod
download would dominate.

The per-pod `hf download` runs on the billed pod every run. Instead, keep the prepared weights on a RunPod
network volume (mounted at `/workspace`, ~$0.07/GB/month) and attach it at pod-create. Populate it once,
pod-less, over the RunPod **S3-compatible API** (`just volume-sync <vol> <dc> <models-dir> [model...]`,
which `aws s3 sync`s to `s3://<vol>/models/<id>/`; needs `RUNPOD_S3_ACCESS_KEY` + `RUNPOD_S3_SECRET_KEY`).
Then run with `--network-volume-id <id> --data-center <dc>`: setup skips the download for any model already
present and the sweep reads `/workspace/models`. Volumes are datacenter-locked, so the pod pins to that DC
and the chosen GPU types must have SECURE stock there (drop the flags to fall back to download-on-pod).

## Backlog

- **Submit without a terminal attached.** `scheduler`, `serve`, `reconcile` and `watchdog` already run as
  services over the same state database; what is missing is enqueueing a plan and following it from one of
  them instead of from a `run` process that must stay alive.

## Status

Unit tests pass (`cargo test`) and clippy is clean. Validated live against real RunPod pods: provision +
retry, SSH bring-up, binary/harness upload, model download, the tmux sweep, and teardown (no leaked pods
across many runs). S3 volume populate + attach verified. Not yet validated live: one fully green sweep
(`SWEEP_EXIT=0`) on the slim image + the volume; the scheduler's restart reattach is covered by scenario `k`.
