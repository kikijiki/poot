# poot-orchestrator

A local, resumable runner for poot benchmark sweeps on rented RunPod GPUs. It runs end to end:

1. **build** the poot bench runner from a git ref (patchelf'd for a stock-glibc pod),
2. **provision** a RunPod GPU pod (cycling the GPU types and both clouds, waiting for capacity for as long as it takes),
3. **set it up** (upload the binary, sync the current harness, `hf download` each model, convert GGUFs),
4. **sweep** the decode-curve scenario per model, in `tmux` on the pod, streaming live progress,
5. **gather** the result sets back into the results root (`$POOT_BENCH_RESULTS`, by default the git-ignored
   `benchmarks/results/`; see `benchmarks/README.md`), each as soon as the harness finishes it, regenerate `results/INDEX.md`,
6. **tear the pod down** - always, even on failure.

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
  kept-warm pod past its window that could not be deleted); only `halt --clear <id> --reason <text>` lifts one (see
  "Halts");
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
`--provision-timeout-s`, capped at **12 hours**: for `exec` that is `--pod-ttl`, else `--max-cmd` plus `--keep-warm`
plus 30 minutes, capped at 12 h; for `run` every model's repeats at `--sweep-timeout-s` plus 30 minutes, capped at
12 h), counted from the create, and never later than `created_at + 12 h`. A tick deletes a pod past its limit whatever
its own plan's maximum is, and the budget, reserve and `settle` figures count every pod and unresolved create up to its
own limit.

A process that takes over a pod another process left (an `exec` adopting a warm pod, `run` reusing one, a `run`
resuming a dead sweep and its pod, booting or up) takes it through one claim and holds it for its own maximum pod age
from then. If that is later than the pod's limit, the claim moves the limit, and it is admitted like spending: no halt
is latched, the claiming run's budget covers what the claim gives it, and the balance keeps the reserve. For a resumed
sweep that still holds its own pod, whose budget already counts the pod up to the limit, that is the time added; for
any other run it is the pod's price over the whole time from the claim. A claim inside the pod's existing limit moves
nothing and commits no new liability, so it needs no budget or reserve room at the takeover; every claim still requires
the claiming run's live rate with the pod to stay within its `max_burn` and records `max_burn` in `plan_limits`.

Running the same `run` command again therefore always asks for a later limit than the pod has: the pod's was counted
from its create, the resume counts from now. While a halt is latched such a resume is always refused, and a
`--budget-usd` that only just covered the first run may not cover it.

Each pod records who holds it and over which span (`pod_holders`): the creating run holds it from the create until
another claim takes it over, and every admitted claim closes the previous holder's span at the claim time and opens the
claiming run's span. Both per-run budgets (a replacement create, a later extension) and `settle` count pod spend by
those holder spans, so a claimed pod's spend while held counts against the claimant and stops accruing against the
previous holder.

A refused claim changes nothing. An `exec` goes on to the next candidate or rents a pod (under a halt that create is
refused too); a `run` passes over an idle pod it picked itself for the next one, and provisions when none is left;
`run --reuse-pod` fails; and a resume fails, leaving the dead run and its pod as they were, saying until when the pod
may live: the same command is refused again until the cause is gone, and rents nothing. A claim never moves a limit
earlier. A pod past its limit is not claimed (a resume deletes it and aborts its run, once it has taken the run: see
"Taking a run to end it"), nor is one the ledger holds no live create of. A claim that succeeds ends every other
unfinished run recording the pod, which only a gone process can have left: it is `aborted`, so it is neither resumed
onto the pod nor abandoned with it.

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
display name and its id are two classes. Only concurrent plans can meet that, because every start resolves all open
intents first. A successful pod list read at least 120 s after the POST resolves it:
a pod of its name is **adopted** into the ledger (becoming its run's pod when that run is still active with no other
live pod and its owner is not provably dead, or marked `reaping` when the run already ended, holds another live pod, or
died before arming a pod-side TTL); two such lists at least 60 s apart without it close it **absent**. If a pod carrying
an `absent` intent's name appears on a later list anyway, it enters the ledger as `reaping` too. `tick`, `reconcile`,
`reap` and `halt --now` delete every `reaping` pod at once. A list that fails resolves nothing. `run` and `exec` wait
for the resolution (`--give-up-after-min` bounds the wait and leaves the intent open; any exit over an open intent emits
the `may be billing` warning), and each start resolves every open intent before it does anything else. `tick`,
`reconcile`, `status` and `reap` resolve due intents from the lists they read, and `reap` never takes a pod whose intent
is open.

A background ticker calls the guard's `tick` every minute for the whole of `run` and `exec`, including while `--cmd` or a
setup download runs. For any plan `P`, `db_live_rate(P)` is the sum of `price_per_hr` across live `ledger` pods
(`deleted_at IS NULL`) whose current open `pod_holders` holder is `P` (including an idle kept-warm pod until claimed or
deleted), plus open `create_intents` of `P`. Each tick first requires `db_live_rate(self) <= max_burn(self)`, then reads
`GET /v2/account/limits` (`spendRate.current` includes storage and pods made elsewhere) and compares `spendRate.current`
against `effective_burn_limit(self) = max_burn(self) + sum_{P != self} min(db_live_rate(P), max_burn(P))`, where any
holder with no `plan_limits` entry defaults to `max_burn(P) = 0` (zero credit). Concurrent plans that each stay within
their own `max_burn` therefore do not halt one another, a crashed sibling exceeding its own `max_burn(P)` gets credit
capped at `max_burn(P)`, and untracked outside spend slack is never multiplied across plans. Above either bound the tick
latches a `burn` halt; it also resolves due intents, deletes pods past their own limit, and stops live pods when a halt
in force says so (see "Halts"). The intents, the ledger, the holder spans, the invocation budgets, the plan limits, the
denied candidates and the halts live in the state database (`create_intents`, `ledger`, `pod_holders`, `budgets`,
`plan_limits`, `denied_candidates`, `halts`), so `halt` works with no scheduler running.

After a run drains on a `PREPAID` account, `settle` compares the balance fall with the ledger against a tolerance of
`max(0.10 USD, 10%)`. Runpod posts pod charges to the balance in steps about every five minutes, so a fall still short
of `ledger - tolerance` (or a transient balance read failure) is polled every 15 s for up to 8 minutes until the step
lands; a fall already above `ledger + tolerance` latches at once, while a balance that stays unreadable across the whole
window logs `spend not settled` without latching a false mismatch (`POSTPAID` accounts have no prepaid credit balance to
diff). It is account-wide: the baseline is the balance at the run's first create or admitted pod claim, compared against
holder spans and unresolved creates from then on, so pods or storage created or billed elsewhere in the window (another
orchestrator, the console, a volume), or a charge that still has not posted after the 8-minute window, can make the two
differ and latch a `mismatch` halt. Only `halt --clear <id> --reason <text>`, typed by a human, lifts it, and until then
live pods are deleted after the 10-minute gather window.

### Halts

Every halt refuses new creates, and every claim that would move a pod's limit later, until a human clears it. What it
does to the pods already running depends on its kind:

| Kind                                                                 | Running pods                                 |
| -------------------------------------------------------------------- | -------------------------------------------- |
| `drain`, `teardown`                                                  | left alone                                   |
| `burn`, `payment`, `key`, `contract`, `breaker`, `mismatch`, `price` | 10 minutes to gather, then every one deleted |
| `now`                                                                | every one deleted at once                    |

One halt of each kind is in force at a time, `teardown` one per `pod_id` (`halts.pod_id`) that could not be deleted: a
later latch of the same kind (or the same `pod_id` for `teardown`) neither adds to it nor moves its date, and no kind
hides another. While several are in force the strictest decides what happens to running pods, each stays on record, and
every refused create or extending claim (and `halt --clear` while other halts remain) names all active halts in force so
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

**Start no other orchestrator process while it runs**: no `run`, `exec`, `status`, `reap`, `reconcile`, `halt` or
`serve`, from any build. A build of the old schema that has opened the file before the switch finishes after it by
stamping its own version over the new tables. The reset stops the dashboard's units, but it cannot stop a command typed
by hand or started by another agent. It reads the version again 1 s after the switch and fails if it changed; then stop
every orchestrator process and run `state reset` again (it carries the halts of both builds). Never delete the file,
whatever an old build's error says.

That check does not close the window. A process that was already waiting for the database tries again within about
100 ms, and the check waits for its commit, so it is seen. One that reaches its stamp more than 1 s after the switch (suspended, swapped out, or slow between opening
the file and stamping it) is **not** seen: the reset reports success and the file is stamped afterwards. This build then
refuses the file, `halt` included, so it rents nothing. An old build run after that accepts it, creates empty
`spend_creates` and `spend_halt` tables, and **can rent past a carried halt**, with no ledger history behind its budget
and reserve checks. So make sure no old-build process is left, start none, and before relying on the switch run this
build's `halt --list`: it refuses a stamped file.

It refuses while Runpod lists a pod of this database, a create intent is open, a pod has been known for under a minute
(the list may not show it yet) or a run's process is alive, and it refuses a newer schema. What the database alone
refuses is refused before Runpod is asked for its list.

A create of schema 4 that got no answer is resolved by the reset itself, because that build resolved one only from
inside a `run` or `exec`, which then went on to rent (its `reap` and `halt --now` leave the row). The create must be at
least 250 s old (120 s after the POST plus the 130 s schema-4 pre-POST margin before its catalog, balance and write-lock
reads), and two lists 60 s apart must not show a pod of its name; the reset waits between them without holding
the database. A listed one refuses the reset: delete the pod first, on the RunPod dashboard or with `reap --all` of the
build that made it.

Then it backs the file up beside
it (`state.db.bak-<UTC>`) and rebuilds it in place, carrying over the owner prefix, the latched halts and the create
numbering; run history, the ledger and the halt history stay only in the backup. When the database is the default one
under `$HOME/.local/state`, which the dashboard serves, it also stops `poot-reconcile.timer`, `poot-reconcile.service`
and `poot-dashboard.service`, installs the running binary as `~/.local/bin/poot-orchestrator-dash` and starts again what
was running. Build a release binary from the commit you want the dashboard to run. Any other `--state-db` leaves the
units and that copy alone.

## Resilience

- **Durable state.** Every phase transition and per-model flag is committed to a SQLite DB
  (`$XDG_STATE_HOME/poot-orchestrator/state.db`, else `~/.local/state/poot-orchestrator/state.db`; override
  with `--state-db` / `PBO_STATE_DB`, and `status` prints the resolved path). If the orchestrator - or the
  whole machine - dies, the next `run` reads the state back and continues.
- **One state dir per machine, not per checkout.** `reap` can only terminate pods it can see, so a
  per-checkout DB would hide one checkout's pods from another checkout's reap. Progress logs sit next to
  it in `logs/`.
- **The sweep survives a crash.** It runs in `tmux` on the pod, so it keeps going while the orchestrator is
  down. A resume takes the pod through the claim ("A pod's limit"), reattaches to the running session and keeps
  streaming progress.
- **A run always ends in a terminal state:** `done`, `failed` (an error waiting cannot fix), `cancelled`
  (SIGINT/SIGTERM, a panic, `--give-up-after-min`, `--max-replacements`) or `abandoned` (see "Zombie runs").
- **No dangling pods.** A create intent is committed before the pod is asked for, and the pod is made its
  run's in the same transaction that records the create's answer. Every `run` starts by resolving open
  intents and reaping orphans (any pod with this state database's prefix that no unfinished run records
  and no open intent names), and the pod is always torn down at the end. `reap` cleans up manually. If the
  machine dies and never comes back, the pod lives until the orchestrator runs again (RunPod on-demand pods
  have no native TTL); run `reap` from anywhere with the API key.

## Who may adopt or delete which pod

| Pod                                                                                        | Adopted by                                                                                                                                                                                                                                                                                                                                                                                                      | Deleted by                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A run's own pod (`poot-orch-<state id>-i<intent id>`)                                      | that run; once its process is gone, a rerun of its request (the resume claims it), or `run --reuse-pod` naming it, which aborts the dead run                                                                                                                                                                                                                                                                    | that run's teardown; `reap` once the run is terminal and its owner process is dead                                                                                                               |
| A pod of a live peer run or exec in the same state DB                                      | nobody                                                                                                                                                                                                                                                                                                                                                                                                          | nobody: `reap` and startup skip it (protected by its run row and live owner)                                                                                                                     |
| A pod another exec kept with `--keep-warm`, inside its window                              | a `run --reuse-pod` that names it, or a later `exec` with the same image, **by design**: `--keep-warm` is the owner's opt-in to sharing the pod once its job is finished (a running job's pod is never a candidate). The claim must be admitted ("A pod's limit"). Candidates are tried newest first; each needs RunPod to list it with an ssh endpoint and ssh to answer (up to 4 probes over about 4 minutes) | nobody                                                                                                                                                                                           |
| A kept-warm pod RunPod lists but cannot be reached (no ssh endpoint, or ssh never answers) | nobody                                                                                                                                                                                                                                                                                                                                                                                                          | nobody inside its window: left alone; one whose ssh did not answer is marked unresponsive and not probed again for 10 minutes, so it costs one probe round, not one per exec. Its window ends it |
| A kept-warm pod RunPod no longer lists                                                     | nobody                                                                                                                                                                                                                                                                                                                                                                                                          | no delete is issued: its record is closed                                                                                                                                                        |
| A kept-warm pod past its window                                                            | nobody                                                                                                                                                                                                                                                                                                                                                                                                          | its own timer, `reconcile`, `reap` or the next `exec` (see "The end of a keep-warm window")                                                                                                      |

Pods of another state DB (another owner prefix) are never touched. Reaping the orphans of a dead orchestrator is
right; a peer that is alive is not an orphan.

A pod `--keep-pod` released is recorded **idle**, and `reap` leaves it alone while it is. A later `run` of its image
takes the oldest idle pod it can, or the one `--reuse-pod` names. One it cannot take (over the price cap, unread,
publishing no ssh endpoint, refused the claim) stays recorded as it was. A `run` records a pod it picked itself as
terminated, which ends that protection, only when RunPod answers that the pod is gone: the read is a 404, or reports it
`TERMINATED`. A failed read says nothing of the pod, and a stopped one still exists. Such a pod stays idle until its
limit ends it ("A pod's limit") or a successful list no longer shows it.

## The end of a keep-warm window

Runpod pods have no native lifetime and a kept pod bills until somebody deletes it, so the end of a window needs no
session. Two independent things remove the pod (POOT-ADR-0121: the pod-side deadline and a watcher on this machine):

- **The pod's own dead-man watcher (`poot-deadman`).** Every pod created by `run` or `exec` carries
  `POOT_DEADLINE_UNIX` (boot deadline, capped by the command's limit) and immutable `POOT_MAX_AGE_UNIX` (12 h hard
  cap) in its create-body `env`. The bench image's `/start.sh` launches `/usr/local/bin/poot-deadman` before `sshd`,
  inheriting container stdout/stderr so every `[poot-deadman]` line is readable externally via
  `GET /v2/pods/{id}/logs`. Once SSH comes up, `ready_pod` atomically writes `/run/poot/deadline` (capped by
  `ledger.expires_at`). When `exec --keep-warm` finishes its command, it updates `/run/poot/deadline` to 5 minutes
  after the warm window (never later than the lifetime written at start). Every 30 s `poot-deadman` computes
  `min(file_deadline or POOT_DEADLINE_UNIX, POOT_MAX_AGE_UNIX)`; once reached, it calls
  `DELETE https://api.runpod.io/v2/pods/$RUNPOD_POD_ID` with the pod-injected key, falling back to pinned
  `/usr/local/bin/runpodctl` (v3.1.1) `remove pod` if v2 DELETE does not confirm deletion, retrying every 60 s. It
  works with this machine off or offline and covers boot from the container's first second. A pod whose deadline
  cannot be moved, or with no room for any window, is torn down at once and the `exec` fails.
- **This machine's pass (`reconcile` and `watchdog`).** `reconcile` deletes every pod whose keep-warm window has
  ended, and so do `reap` and the opening `reap` of every `run` and `exec`. `watchdog` is an independent safety pass
  that lists pods once, runs `reconcile_listed`, and deletes ONLY pods this database can prove it created (carrying
  this database's `PodOwnerPrefix` or recorded in `ledger`; foreign pods are never touched) when (a) age exceeds
  `MAX_POD_AGE + 10 min`, (b) `state_meta['scheduler_heartbeat_unix']` is stale (`> 15 min`, or no live local holder
  owns the pod when no scheduler heartbeat exists) and the pod's recorded deadline (`ledger.expires_at`) has passed
  by `>= 10 min` (a fresh heartbeat `<= 15 min` suppresses rule (b)), or (c) a prefixed orphan has no active `pods`
  row (or is `reaping`), no open `create_intent`, and is older than `LISTING_GRACE_SECS`. A delete that fails, or
  that cannot be sent for lack of an API key, **latches a `teardown` spend halt** (or `key` halt on HTTP 401),
  refusing new creates without touching running pods until a human runs `halt --clear <id> --reason <text>`.

On this machine `poot-reconcile.timer` runs `reconcile` every 10 minutes and `poot-watchdog.timer` runs `watchdog`
every 5 minutes, both reading the sops-nix durable `RUNPOD_API_KEY` from `%t/secrets/poot-runpod-env` (mode `0600`,
surviving reboots) and executing `~/.local/bin/poot-orchestrator-dash`:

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

A pod is taken off its window by one claim, made in one transaction: an `exec` that adopts it, or a `run --reuse-pod`
that names it. From then on no pass deletes it for that window and nobody else takes it, and the claimant holds it for
its own time (see "A pod's limit"). Nobody takes a pod whose window has ended, also when it ended while the pod was
being probed or read. The last line `exec` prints for a pod it keeps says until when it can be adopted and what removes
it, and when.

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

# clean up orphaned pods (safe anytime); --all force-kills every poot-bench-* pod:
cargo run -p poot-orchestrator --release -- reap
cargo run -p poot-orchestrator --release -- reap --all

# the periodic pass, safe for a timer: delete kept-warm pods past their window and un-TTL'd `reaping` ledger pods, then
# record pods RunPod no longer lists as terminated (a failed list records nothing). `reap` does all three; `status` only records:
cargo run -p poot-orchestrator --release -- reconcile

# independent safety watchdog pass (every 5 min via poot-watchdog.timer): reconcile list, then delete owned pods past
# max_age + 10 min, past deadline + 10 min when scheduler heartbeat is stale (> 15 min) or no live holder owns them,
# or aged prefixed orphans with no active pods row and no open intent (foreign pods are never touched):
cargo run -p poot-orchestrator --release -- watchdog

# what runs exist + their phase (reconciles first when RUNPOD_API_KEY is set):
cargo run -p poot-orchestrator --release -- status

# web dashboard (auto-refreshing runs + phases + per-model progress + live logs) at http://127.0.0.1:8787:
cargo run -p poot-orchestrator --release -- serve            # or: just sweep-ui
cargo run -p poot-orchestrator --release -- serve --addr 0.0.0.0:8787   # bind all interfaces

# build (+ smoke, then optionally push) the bench container image via podman, streaming progress to an observable log:
cargo run -p poot-orchestrator --release -- image --dockerfile docker/Dockerfile --tag latest --push   # or: just sweep-image ...

# tail a run/build log captured by the orchestrator (no name = list them):
cargo run -p poot-orchestrator --release -- logs image-latest.log --follow   # or: just sweep-logs ...

# one-off: rent an NVIDIA pod, scp a binary, run a command, tear down (PTX/CUDA verification, not a sweep):
cargo run -p poot-orchestrator --release -- exec --budget-usd 3 --max-price-per-hour 1.0 --image ghcr.io/kikijiki/poot-bench:latest --bin <binary> --cmd '<args>'
```

Fire it in the background and it will keep going; re-run the same `run` command after a crash to resume.

Key flags (see `run --help` for all): `--git-ref`, `--models`, `--scenario`, `--gpu-types` (tried in
order), `--cloud` (COMMUNITY/SECURE/ALL), `--image`, `--ssh-key`, `--repeats`, `--give-up-after-min`,
`--max-replacements`, `--reuse-pod`, `--sweep-timeout-s`, `--keep-pod` (release the pod to idle; a later
`run` with the same image adopts it, or `--reuse-pod` names it; `reap` leaves it alone, and its pod-side TTL or, past
its limit, the tick of any `run` or `exec` ends it), `--poot-bin` (skip the build), `--dry-run`.

- `--give-up-after-min N` ends the wait for capacity after N minutes: the run is `cancelled`, naming the GPU
  types tried. Without it provisioning never gives up.
- `--max-replacements N` ends the run as `cancelled` after N lost pods have been replaced. Without it
  replacements are unlimited.
- `--reuse-pod <ID>` runs on an existing pod of this state DB instead of provisioning. The pod must be alive, inside
  its limit and not driven by a live run, and a pod kept warm must still be inside its window (the run takes it off the
  window); if the run needs the pod longer than it had, the claim must be admitted (see "A pod's limit"). Upload and
  setup still run, but models already on its disk are not downloaded again. Teardown then follows the normal rules. A
  refusal closes the run it recorded (`failed`), so running the command again takes the pod or refuses again, and never
  provisions. A pod lost during the sweep is replaced like any other (`--max-replacements`).
- `--extend-set <SET_ID>` adds repeats to the sets of an earlier run (its set id, `run-<epoch>-<pid>`, the prefix
  of the sets' pod-side names): pass a larger `--repeats` and the repeats already gathered are not run again.
  Every selected model must already have a gathered set of it. Use the same `--poot-bin` as the first run.
  The pod must have the sets' hardware: once it is up the run compares its GPU name, driver and host CPU model with
  the `env.json` of every set being extended, and on a mismatch ends and terminates the pod with one line saying
  what differs. TTFT and per-point times depend on the host CPU, so repeats from another host are another cell,
  not more repeats of this one. A rented pod's host CPU cannot be chosen, so in practice only the pod the sets
  ran on (`--reuse-pod`, kept with `--keep-pod` on the first run) can extend them.
- `--skip-repeats 1,2` is a `bench.py run` flag, not an orchestrator one: the orchestrator passes it so a
  replacement pod runs only the repeats whose sets are not yet local.

The `exec` subcommand is a one-off pod runner that reuses the provision/teardown machinery of `run` but skips the
bench sweep: it rents an NVIDIA pod, optionally scp's a `--bin` (patchelf'd to the stock glibc loader) plus
repeatable `--upload local:remote` files, runs an optional `--setup` then the required `--cmd` (stdout/stderr
streamed back), and tears the pod down (or keeps it, see "The end of a keep-warm window"). It is the standard
on-demand path for PTX/CUDA verifications on real NVIDIA. Useful flags: `--gpu-count N` (multi-GPU, e.g.
tensor-parallel), `--keep-warm <minutes>` (the next `exec` with the same image adopts the warm pod, skipping
provision + the slow image pull), `--gpu-types`, `--cloud`, `--image`, `--min-cuda-version`, `--env KEY=VAL`
(repeatable create-time container env; `exec` also defaults `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` on
a fresh create). Warm adoption skips create-time env. Create-time caps are required for the NVIDIA Vulkan ICD path;
a later SC-003 pod receipt is still required to prove they unlock wgpu.

`exec` resolves `--image` (default `ghcr.io/kikijiki/poot-bench:latest`; a name with no registry host is
on Docker Hub) to a digest before it records the run or creates a pod, and the pod runs the
digest reference, so a tag that moves mid-run cannot change the image. A refused or failed resolution stops
`exec` before any pod exists.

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
loudly, retried later and left for `reap`). A pod whose price RunPod never reports is kept. An idle pod or
kept-warm `exec` pod is reused only when its recorded price is within the cap, and `--reuse-pod` of a dearer one is
refused. The `--cloud all` order is fixed (COMMUNITY, then SECURE), not computed per GPU type. When a whole pass finds no capacity it waits 20 s, then 1.5x longer after every pass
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
sets the default floor for itself, and an image with no label has none. RunPod's `allowedCudaVersions` enum stops
at 13.0 and would hide every newer host, so no list is sent: the floor is checked on the `cudaVersion` the pod
reports right after the create (again once the pod has a host, when the API had none yet). A pod below the floor is
terminated at once, logged, and counts as a capacity miss (a short pause, then the next attempt). Every create logs
the pod's GPU and reported CUDA version. A pod reporting no version is kept.

A host whose driver cannot run the image's CUDA is a pod fault, not a failed cell: when the runner or the pod-side
setup fails with "CUDA driver version is insufficient for CUDA runtime version", `cudaErrorInsufficientDriver`,
a `cuInit` failure, "no CUDA-capable device is detected" or the container hook's `unsatisfied condition: cuda>=`,
the pod is replaced (counting toward `--max-replacements`) and the failure counts neither as a failed cell nor
toward the three identical failures that skip a cell.

## Run ownership and resume

Every run records its owner (host, boot id, pid namespace, process id, process start time), so liveness is
decidable: a run is `live` while its owner process runs, `dead` once it is gone, `unknown` when it cannot be told
(another host, or another or unreadable pid namespace: a sandboxed peer's pid is invisible in `/proc` here, which
proves nothing).

`run` resolves the run it is asked for before it provisions anything:

- a **live** or **unknown** owner's run is never taken over and its pod is never reaped; a second `run` makes a
  new run of its own,
- a **dead** owner's unfinished run with the same request (ref, scenario, models, GPU types, image, repeats) is
  **resumed** within 24 hours: a recorded pod that is alive is claimed ("A pod's limit"; refused, the command fails
  and changes nothing) and reattached (setup and sweeps already done are skipped); one still booting is claimed and
  waited for (up to `--provision-timeout-s`, so no second pod is bought beside it), and deleted if it publishes no
  endpoint; one past its limit is deleted and its run aborted; one that is gone is replaced; and no pod yet means
  provision. When RunPod cannot be asked about the pod, the command fails and rents nothing, leaving the dead run and
  its pod alone until RunPod answers again (never starting a new run or buying a second pod beside a possibly live
  one). With `--reuse-pod` a resumed run takes the named pod or the command fails, and a dead run that holds another pod
  is left alone,
- a **cancelled**, **abandoned** or **failed** run of the same request within 24 hours lends its result set: the
  new run keeps the name `<set>-<model>-rN` of the old one, so the repeats of both are one set and the repeats
  already gathered are not run again.

One `run` invocation is one run row, however many times it waits or replaces a pod. Per-model
`setup_done` / `sweep_done` / `gathered` flags make every phase idempotent.

## Self-healing

`run` supervises its own attempts (provision if needed, set up, sweep, gather):

- **Lost pod.** A pod RunPod reports gone, or one unreachable over ssh for more than 10 minutes, is deleted, the
  run clears its pod, a replacement is provisioned, and only the repeats not yet local run
  (`--skip-repeats`). `--max-replacements` bounds this.
- **Dead GPU.** Before a sweep starts and at every incremental gather the pod is probed (`nvidia-smi -L`, or
  `rocminfo`). A set whose `env.json` lists no GPU, or whose rows carry a CUDA host-fault marker (a CPU fallback
  is an error, never a result), is quarantined in `rejected/` and never gathered, and the pass fails with a host
  fault: the pod is replaced (the dashboard reads "host fault, replaced") and the repeat count stays honest.
- **Missing model files.** A repeat in which nothing measured and a row says the model files are absent is a setup
  fault, quarantined the same way. A replacement pod sets every model up again; supervision sets the faulting model
  up once more on the same pod, then fails that model with the reason. A run whose models lack valid sets ends
  `incomplete: <model> <valid>/<requested>` (terminal, resumable, exit 1) and not `DONE`.
- **Transient failure.** Any other failure first checks that the pod still answers (waiting with backoff within
  the same 10 minutes); if it does, the attempt is retried on that pod after a pause.
- **A cell that keeps failing.** The same failure of the same cell (model, phase, error kind) three times in a
  row skips that repeat: the orchestrator writes it as a complete set holding one `error` row, with an `env.json`
  note and a `report.md`, and the run continues.
- **Pod-side crash.** `bench.py` turns an exception in one cell into that cell's `error` row; the sweep goes on.
- **Signals.** SIGINT and SIGTERM, and a panic or early return, finalize the run as `cancelled`: the pod `DELETE` is
  sent before any SQLite write (and `warn_unresolved_creates` is read-only) so a contending database writer cannot delay
  teardown by `busy_timeout`, then the pod is recorded terminated (or released with `--keep-pod`). A refused delete
  still ends the run `cancelled`, and `reap` takes the pod later.

## Zombie runs

`run` (after resolving its own run), `status` and `serve` mark an unfinished run `abandoned` ("owner exited
without finalizing") when its owner is dead and it has no pod, its pod is gone, or it is older than the 24-hour
resume window; in the last case its live pod is terminated too. A run whose owner is live, unknown or not
recorded, a dead-owner run with a live pod inside the window (still resumable), and a run whose pod RunPod
cannot be asked about are never touched. The dashboard greys `cancelled` and `abandoned` runs and shows the reason.

### Taking a run to end it

A run is read from the database, then RunPod is asked about its pod, and another process may resume the run or claim
the pod in between. So before it deletes a dead run's pod or closes the run, a process takes the run: a
compare-and-swap on the owner and pod it read, which fails if either changed or the run has finished. A run it cannot
take is left to whoever changed it, with its pod. This holds for abandoning, and for the abort of a sweep a `run` will
not resume (its pod gone or past its limit). While the delete is at RunPod the run is the deleting process's, which is
alive, so nothing claims the run or its pod; a refused delete hands the run back to the gone process it was taken from,
to be tried again. A `run` of the same request that starts during that delete sees a live owner, so it goes on to a
run of its own, which may rent, even if the delete is then refused.

`reap` takes each orphan pod before its delete too: in one transaction it checks again that no unfinished run holds the
pod and its record is not `idle`, and marks the record `reaping`, which refuses a concurrent claim while the delete is
at RunPod (and if the delete fails, until a later `reap` finishes it). A pod another process claimed since the
protection list was read is left alone.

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
where the harness handles error rows. A failed set counts as gathered, so a resume does not run it again.

**Live results.** About every 20 s of a sweep the run process reads the rows the pod has so far (the harness
appends one per finished cell) and mirrors them, with `env.json` once it exists, into
`<committed name>.partial/` in the results root, replacing the previous copy. A `.partial` directory is not a set:
the harness tools skip it (`bench.PARTIAL_SUFFIX`), git ignores it, and it is removed when the complete set is
gathered. The run process also keeps the harness's latest `[progress]` line (`isl N done (k/4)`, ETA) in
`benchmarks/.orchestrator/progress/<run id>.txt`. `serve` only reads these files and the DB.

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
- `npm test` in `ui/` runs the unit and component tests (esbuild-bundled, `node --test`; no browser).
  `npm run build && CHROMIUM=<chromium> npm run screens -- <dir>` renders every view against the fixture API
  (`ui/src/fixtures.ts`, the same data the component tests use) with headless Chromium.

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
  (`b`), 35-minute image pulls (`e`), ghost pods (`p`), and orchestrator restarts mid-plan (`k`). Every tick checks
  invariants 1-8 plus end-of-scenario leak and independent-ledger assertions. Crash runs drop all in-memory state at
  each action boundary, reopen the on-disk SQLite DB against the same mock world, and recover across 8 seeds
  (`POOT_SIM_SEEDS` overrides the count).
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
  React app (Vite + vite-plugin-singlefile); regenerate it after editing `ui/` with
  `cd ui && npm install && npm run build && cp dist/index.html ../src/dashboard.html`. There is no
  justfile recipe for this; the Rust crate itself has no build step.
- The decision logic (manifest parse, model selection, reap targeting, resume) is pure and unit-tested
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

- **Daemon/service mode.** The phase state machine + SQLite store already support it; a long-running mode
  could expose status + accept enqueued sweeps.

## Status

Unit tests pass (`cargo test`) and clippy is clean. Validated live against real RunPod pods: provision +
retry, SSH bring-up, binary/harness upload, model download, the tmux sweep, and teardown (no leaked pods
across many runs). S3 volume populate + attach verified. Not yet validated: one fully green sweep
(`SWEEP_EXIT=0`) plus the kill/restart reattach, on the slim image + the volume.
