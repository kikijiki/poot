//! Command-line schema.

use std::time::Duration;

use crate::cuda::CudaVersion;
use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::runpod::CloudType;

/// The longest `--max-cmd` `exec` (and `--for` `hold`) accepts.
pub(crate) const MAX_CMD_CEILING: Duration = Duration::from_secs(12 * 3600);

/// `--cloud`: which RunPod clouds provisioning may rent from. RunPod itself only knows
/// [`CloudType`]; `All` is a provisioning policy, not a wire value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CloudChoice {
    Secure,
    Community,
    /// Try COMMUNITY first, then SECURE. The order is fixed, not computed per GPU type: COMMUNITY hosts
    /// undercut SECURE for the GPUs this orchestrator rents (RTX 3090 0.22 against 0.50 per hour). A GPU type
    /// only one cloud offers is a capacity miss on the other cloud, never an error.
    All,
}

impl CloudChoice {
    /// The clouds to try for one create call, in order.
    pub(crate) fn tiers(self) -> &'static [CloudType] {
        match self {
            CloudChoice::Secure => &[CloudType::Secure],
            CloudChoice::Community => &[CloudType::Community],
            CloudChoice::All => &[CloudType::Community, CloudType::Secure],
        }
    }
}

impl std::fmt::Display for CloudChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CloudChoice::Secure => "SECURE",
            CloudChoice::Community => "COMMUNITY",
            CloudChoice::All => "ALL",
        })
    }
}

/// A CLI input error surfaced by clap's value parsers (typed, not `anyhow`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum CliError {
    #[error(
        "invalid data-center id {0:?}: must be non-empty and use only A-Z, 0-9, and '-' \
         (e.g. EU-RO-1)"
    )]
    DataCenter(String),
    #[error("invalid duration {0:?}: expected a whole number plus s, m or h (e.g. 90s, 30m, 2h)")]
    Duration(String),
    #[error("duration {0:?} must be longer than zero and at most 12h")]
    DurationRange(String),
    #[error(
        "invalid --max-price-per-hour {0:?}: expected a positive number of USD per hour (e.g. 0.50)"
    )]
    MaxPrice(String),
    #[error(
        "no burn limit: give --max-price-per-hour (the limit is that price plus {BURN_MARGIN_USD_PER_HOUR} USD per hour) \
         or --max-burn-usd-per-hour"
    )]
    NoBurnLimit,
    #[error("--reason must not be empty")]
    EmptyHaltReason,
}

/// Parse `--reason` on `halt`: non-empty after trimming whitespace.
pub(crate) fn parse_halt_reason(raw: &str) -> Result<String, CliError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::EmptyHaltReason);
    }
    Ok(trimmed.to_string())
}

/// What a plan may burn per hour beyond the most expensive pod it allows: storage and rounding.
pub(crate) const BURN_MARGIN_USD_PER_HOUR: f64 = 0.5;

/// Parse `--max-cmd`: a whole number of seconds, minutes or hours, above zero and at most
/// [`MAX_CMD_CEILING`].
pub(crate) fn parse_max_cmd(raw: &str) -> Result<Duration, CliError> {
    let raw = raw.trim();
    let split = raw
        .find(|c: char| !c.is_ascii_digit())
        .ok_or_else(|| CliError::Duration(raw.to_string()))?;
    let (digits, unit) = raw.split_at(split);
    let n: u64 = digits
        .parse()
        .map_err(|_| CliError::Duration(raw.to_string()))?;
    let secs = match unit {
        "s" => n,
        "m" => n.saturating_mul(60),
        "h" => n.saturating_mul(3600),
        _ => return Err(CliError::Duration(raw.to_string())),
    };
    let d = Duration::from_secs(secs);
    if d.is_zero() || d > MAX_CMD_CEILING {
        return Err(CliError::DurationRange(raw.to_string()));
    }
    Ok(d)
}

/// Parse one `--data-center` id: non-empty, uppercase letters, digits, and dashes only.
/// Accepts one value per occurrence; clap's `value_delimiter` also splits comma lists first.
pub(crate) fn parse_data_center_id(raw: &str) -> Result<String, CliError> {
    let id = raw.trim();
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(CliError::DataCenter(raw.to_string()));
    }
    Ok(id.to_string())
}

/// Parse `--max-price-per-hour`: a finite number above zero.
pub(crate) fn parse_max_price(raw: &str) -> Result<f64, CliError> {
    raw.trim()
        .parse::<f64>()
        .ok()
        .filter(|price| price.is_finite() && *price > 0.0)
        .ok_or_else(|| CliError::MaxPrice(raw.to_string()))
}

#[derive(Parser)]
#[command(
    name = "poot-orchestrator",
    version,
    about = "poot benchmark sweep jobs on a RunPod GPU pool"
)]
pub(crate) struct Cli {
    /// SQLite run-state DB (jobs, attempts, leases, spend; also read by `reap`). Default: $XDG_STATE_HOME/poot-orchestrator/state.db
    /// (else ~/.local/state/poot-orchestrator/state.db), shared by every git worktree.
    #[arg(long, global = true, env = "PBO_STATE_DB")]
    pub(crate) state_db: Option<String>,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
// The enum is built once from argv, so the size gap is harmless.
pub(crate) enum Command {
    /// Plan missing or unverified benchmark cells from the manifest (`bench.py plan-cells --json`),
    /// group into per-class jobs with time and spend estimates, optionally write `-o <plan>.toml` for
    /// `run --plan`, or run through the isolated loopback simulator (`--simulate [scenario]`). Never reads
    /// `RUNPOD_API_KEY`.
    Plan(PlanArgs),
    /// Submit a sweep plan to the pool and follow it: build the runner, pin the image, commit one bench job
    /// per model and follow their logs (the scheduler service leases the pods and runs the sweeps).
    Run(RunArgs),
    /// Run a benchmark scenario locally on this host (e.g. Strix Halo) under `/tmp/poot-gpu.lock`, recording
    /// attempts and streaming live phase, thermals, RSS, and rolling ETA to `state.db`, `status`, and `:8787`.
    /// Never reads `RUNPOD_API_KEY` or requires `--budget-usd`.
    Local(LocalArgs),
    /// Execute one persistent-server benchmark cell (`poot-serve`, `llama-server`, `vllm`) in Rust and print
    /// its runner JSON line on stdout (used by `benchmarks/runners.toml` `serve_cmd`).
    ServeCell(ServeCellArgs),
    /// Internal on-pod Rust worker invoked by `Detached::Sweep` for serving scenarios (zero Python runner scripts).
    #[command(hide = true)]
    BenchWorker(BenchWorkerArgs),
    /// Terminate orphaned pods of this state database's prefix not tied to an in-progress run, or list pods
    /// not owned by this state database (`--list-foreign`). Safe to run anytime.
    Reap(ReapArgs),
    /// The periodic pass, safe for a timer: record pods RunPod no longer lists as terminated and delete any
    /// ledger pod marked `reaping`. It deletes no other pod. A failed list records nothing.
    Reconcile,
    /// Independent safety timer pass (ADR-0121 section 4.5, SC-009): list pods once, run `reconcile_listed`, and
    /// delete ONLY pods this database can prove it created when (a) age exceeds max_age + 10 min, (b) the
    /// scheduler heartbeat is stale (> 15 min) or no live holder owns the pod and its recorded deadline has passed
    /// by >= 10 min, or (c) a prefixed pod has no active `pods` row (or is `reaping`), no open create intent, and
    /// is older than the listing grace. Foreign pods are never touched.
    Watchdog,
    /// Run the continuous pool scheduler service (Observe -> Decide -> Act). Pass `--shadow` to observe and log
    /// decisions without creating/deleting pods or writing the state DB.
    Scheduler(SchedulerArgs),
    /// Show the state DB path, state id and pod prefix, pool jobs, recent attempts with their cause, active
    /// leases, and live pods (first reconciling the DB with RunPod when an API key is set).
    Status,
    /// Serve a read-only web dashboard (runs + phases + per-model progress) over the state DB.
    Serve(ServeArgs),
    /// Build (and optionally push) the pre-baked bench container image via podman, streaming progress.
    Image(ImageArgs),
    /// Tail a run/build log from the shared state dir's logs/ (no name lists them).
    Logs(LogsArgs),
    /// Run a command on a pooled GPU pod (submitted to the pool scheduler; warm pods are reused across runs).
    Exec(ExecArgs),
    /// Lease an interactive pooled GPU pod for a bounded duration (`--for`), returning its SSH endpoint.
    Hold(HoldArgs),
    /// Release an active `hold` lease early so the scheduler re-probes and returns the pod to `IDLE`.
    Release(ReleaseArgs),
    /// Latch a halt in the state database: every create is refused until `--clear`. Works with no scheduler and no
    /// network (`--now` also deletes the pods, which needs `RUNPOD_API_KEY`). `--list` prints every halt.
    Halt(HaltArgs),
    /// Operations on the state database itself.
    State(StateArgs),
    /// Developer contract and simulator utilities (`openapi-drift`, `sim`). Never reads `RUNPOD_API_KEY` or the
    /// host state database.
    Dev(DevArgs),
}

#[derive(Args)]
pub(crate) struct DevArgs {
    #[command(subcommand)]
    pub(crate) command: DevCommand,
}

#[derive(Subcommand)]
pub(crate) enum DevCommand {
    /// Fetch RunPod's public REST v2 OpenAPI document (read-only, no API key) and report structural drift
    /// against the committed snapshot on the operations and schemas `poot-orchestrator` uses.
    OpenapiDrift(OpenapiDriftArgs),
    /// Run a simulated world scenario TOML locally against the in-process OpenAPI-validated v2 mock (never reads
    /// `RUNPOD_API_KEY`, never contacts any non-loopback host, and never touches the host state database).
    Sim(DevSimArgs),
}

#[derive(Args)]
pub(crate) struct OpenapiDriftArgs {
    /// URL to fetch the live RunPod REST v2 OpenAPI JSON from.
    #[arg(long, default_value = crate::sim::OPENAPI_SNAPSHOT_URL)]
    pub(crate) url: String,
    /// Compare against a local OpenAPI JSON file instead of fetching over the network.
    #[arg(long, value_name = "PATH")]
    pub(crate) file: Option<std::path::PathBuf>,
}

#[derive(Args)]
pub(crate) struct DevSimArgs {
    /// Path to a scenario TOML file (e.g. `crates/poot-orchestrator/scenarios/k-restart-mid-plan.toml`).
    #[arg(value_name = "SCENARIO_TOML")]
    pub(crate) scenario: std::path::PathBuf,
    /// Override the scenario's deterministic RNG seed.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Rerun the scenario crashing at every action boundary across 8 seeds (or `--seed` if specified).
    #[arg(long)]
    pub(crate) crash_matrix: bool,
}

#[derive(Args)]
pub(crate) struct StateArgs {
    #[command(subcommand)]
    pub(crate) command: StateCommand,
}

#[derive(Subcommand)]
pub(crate) enum StateCommand {
    /// Switch an older state database to this build's schema, the only way to change schema. No job history is
    /// carried over; the owner prefix, any latched halt and the create numbering are. Refused while Runpod
    /// lists an owned pod, a create intent is open or the old schema's run process is alive (needs
    /// `RUNPOD_API_KEY`). A
    /// create of schema 4 that got no answer is resolved here, by two lists a minute apart that do not show it.
    /// The old file is backed up beside it. Start no other orchestrator process, of any build, while it runs. For the machine's default database it also stops the dashboard
    /// units, installs this binary as the dashboard's copy and starts them again.
    Reset,
}

/// What a plan may spend. Mandatory: there is no default budget.
#[derive(Args, Debug, Clone, Copy)]
pub(crate) struct SpendArgs {
    /// the most this plan may spend in total (USD), counting every pod it creates at its price over the pod's
    /// maximum age and every lease extension over the span it gives (one past the pod's limit needs that room;
    /// one inside the pod's limit adds no new commitment, and its spend while held still counts against any later
    /// create or extension). It never renews: the next run needs its own budget.
    #[arg(long, value_name = "USD", value_parser = parse_usd)]
    pub(crate) budget_usd: f64,
    /// the most this plan itself may burn per hour (USD per hour), including storage and untracked spend outside
    /// this state database; without it the limit is `--max-price-per-hour` plus 0.5 (one of the two is required).
    /// Recorded in `plan_limits`: a create or lease extension that pushes this plan's own live rate past it is
    /// refused, and every create, lease admission and scheduler tick latches a `burn` halt when `spendRate.current` exceeds
    /// `max_burn(self) + sum_{P != self} min(db_live_rate(P), max_burn(P))` (unrecorded holders get zero credit, so
    /// concurrent plans within their own limits do not trip each other while outside-spend slack never sums).
    #[arg(long, value_name = "USD_PER_HOUR", value_parser = parse_usd)]
    pub(crate) max_burn_usd_per_hour: Option<f64>,
}

impl SpendArgs {
    /// The most this plan may burn per hour (including untracked outside spend) before the guard refuses a create
    /// or latches a `burn` halt: the explicit flag, else the plan's price cap (one live pod at a time) plus
    /// [`BURN_MARGIN_USD_PER_HOUR`]. Concurrent plans recorded in `plan_limits` add at most
    /// `min(db_live_rate(P), max_burn(P))` to the account-wide ceiling. A plan with neither flag has no per-pod
    /// bound to derive it from and is refused.
    pub(crate) fn max_burn(self, max_price_per_hour: Option<f64>) -> Result<f64, CliError> {
        self.max_burn_usd_per_hour
            .or(max_price_per_hour.map(|price| price + BURN_MARGIN_USD_PER_HOUR))
            .ok_or(CliError::NoBurnLimit)
    }
}

/// A positive, finite USD amount.
fn parse_usd(text: &str) -> Result<f64, UsdError> {
    let usd: f64 = text.parse().map_err(|source| UsdError::NotANumber {
        value: text.to_string(),
        source,
    })?;
    if usd.is_finite() && usd > 0.0 {
        Ok(usd)
    } else {
        Err(UsdError::NotPositive {
            value: text.to_string(),
        })
    }
}

/// Why a USD amount on the command line is refused.
#[derive(Debug, thiserror::Error)]
enum UsdError {
    #[error("{value:?} is not a number")]
    NotANumber {
        value: String,
        #[source]
        source: std::num::ParseFloatError,
    },
    #[error("{value:?} must be a positive amount of USD")]
    NotPositive { value: String },
}

/// `halt`: stop spending, durably.
#[derive(Args)]
#[command(group(clap::ArgGroup::new("mode").required(true).args(["drain", "now", "clear", "list"])))]
pub(crate) struct HaltArgs {
    /// stop every create, and every lease grant or deadline extension that would hold a pod past the limit it
    /// already has; pods that are running finish their work inside the gather window and tear down as usual.
    /// Requires `--reason`.
    #[arg(long, requires = "reason")]
    pub(crate) drain: bool,
    /// stop every create and delete every pod this state database owns, now (gathering is not waited for). Requires
    /// `--reason`.
    #[arg(long, requires = "reason")]
    pub(crate) now: bool,
    /// lift one latched halt by its id (see `halt --list`). Only a human does this, once the cause is understood;
    /// requires `--reason`, and clearing a `payment` halt requires a live balance read showing the reserve restored.
    #[arg(
        long,
        value_name = "ID",
        value_parser = clap::value_parser!(i64).range(1..),
        requires = "reason"
    )]
    pub(crate) clear: Option<i64>,
    /// print every halt ever latched: id, kind, when and why it was set, and when and why it was cleared.
    #[arg(long)]
    pub(crate) list: bool,
    /// why the halt is being latched or cleared (recorded in `halts`).
    #[arg(
        long,
        value_name = "TEXT",
        conflicts_with = "list",
        value_parser = parse_halt_reason
    )]
    pub(crate) reason: Option<String>,
}

#[derive(Args)]
pub(crate) struct SchedulerArgs {
    /// Read-only shadow mode: observe RunPod and the state DB and log planned decisions, without creating/deleting
    /// pods or writing the state DB (ADR-0121 section 9.6).
    #[arg(long)]
    pub(crate) shadow: bool,
    /// Reconcile loop tick cadence in seconds (default 30).
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) tick_secs: u64,
    /// Run one Observe -> Decide -> Act tick and exit cleanly.
    #[arg(long)]
    pub(crate) once: bool,
    /// Default SSH private key path for pool pods.
    #[arg(long, default_value = "~/.ssh/id_ed25519")]
    pub(crate) ssh_key: String,
}

#[derive(Args)]
pub(crate) struct HoldArgs {
    #[command(flatten)]
    pub(crate) spend: SpendArgs,
    /// How long to hold the pod lease (`30m`, `2h`; at most 12h).
    #[arg(long = "for", value_name = "DURATION", value_parser = parse_max_cmd)]
    pub(crate) duration: Duration,
    /// Named GPU pool class to share pods across invocations (optional; derived from the full pod shape when omitted).
    #[arg(long)]
    pub(crate) gpu_class: Option<String>,
    /// GPU types to try in order.
    #[arg(
        long,
        default_value = "NVIDIA L40S,NVIDIA A100 80GB PCIe,NVIDIA RTX A5000,NVIDIA GeForce RTX 4090"
    )]
    pub(crate) gpu_types: String,
    /// GPUs per pod, at least 1.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) gpu_count: u32,
    /// RunPod data-center ids to pin the pod to (`dataCenterIds`), e.g. EU-RO-1. Repeatable or comma-separated.
    #[arg(
        long = "data-center",
        value_name = "ID",
        value_delimiter = ',',
        value_parser = parse_data_center_id
    )]
    pub(crate) data_center: Vec<String>,
    /// Pod image, resolved to a digest before submitting the hold.
    #[arg(long, default_value = "ghcr.io/kikijiki/poot-bench:latest")]
    pub(crate) image: String,
    #[arg(long, value_enum, ignore_case = true, default_value_t = CloudChoice::Secure)]
    pub(crate) cloud: CloudChoice,
    /// Refuse a pod that bills more than this per hour (USD).
    #[arg(long, value_name = "USD", value_parser = parse_max_price)]
    pub(crate) max_price_per_hour: Option<f64>,
    /// Minimum host CUDA version (`major.minor[.patch]`).
    #[arg(long, value_name = "VERSION")]
    pub(crate) min_cuda_version: Option<CudaVersion>,
    #[arg(long, default_value_t = 30)]
    pub(crate) container_disk_gb: u32,
    #[arg(long, default_value = "~/.ssh/id_ed25519")]
    pub(crate) ssh_key: String,
    /// Stop waiting for capacity after this many minutes.
    #[arg(long, value_name = "MINUTES", value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) give_up_after_min: Option<u64>,
    /// Boot deadline cap in seconds for provisioning a fresh pod.
    #[arg(long, default_value_t = 1200)]
    pub(crate) provision_timeout_s: u64,
}

#[derive(Args)]
pub(crate) struct ReleaseArgs {
    /// Active hold job id (e.g. `hold-...`) or numeric lease token to release early.
    #[arg(value_name = "JOB_OR_LEASE")]
    pub(crate) target: String,
}

#[derive(Args)]
pub(crate) struct ExecArgs {
    #[command(flatten)]
    pub(crate) spend: SpendArgs,
    /// Named GPU pool class to share pods across invocations (optional; derived from the full pod shape when omitted).
    #[arg(long)]
    pub(crate) gpu_class: Option<String>,
    /// the command to run on the pod (its output streams while running and is drained on completion or `--max-cmd`).
    #[arg(long)]
    pub(crate) cmd: String,
    /// longest the setup and `--cmd` may run on the pod before the lease expires (`90s`, `30m`, `2h`; at most 12h).
    #[arg(long, default_value = "2h", value_parser = parse_max_cmd)]
    pub(crate) max_cmd: Duration,
    /// a local binary to upload to /root/ before running (patchelf'd to the stock glibc loader; cached by SHA-256).
    #[arg(long)]
    pub(crate) bin: Option<String>,
    /// extra files to upload before `--cmd`, each `local:remote` (repeatable; cached by SHA-256).
    #[arg(long = "upload", value_name = "LOCAL:REMOTE")]
    pub(crate) uploads: Vec<String>,
    /// a setup command run on the pod before `--cmd` (e.g. an `hf download`).
    #[arg(long)]
    pub(crate) setup: Option<String>,
    /// GPU types to try in order.
    #[arg(
        long,
        default_value = "NVIDIA L40S,NVIDIA A100 80GB PCIe,NVIDIA RTX A5000,NVIDIA GeForce RTX 4090"
    )]
    pub(crate) gpu_types: String,
    /// GPUs per pod, at least 1, for multi-GPU work (e.g. tensor-parallel: `--gpu-count 2`).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) gpu_count: u32,
    /// RunPod data-center ids to pin the pod to (`dataCenterIds`), e.g. EU-RO-1. Repeatable or
    /// comma-separated. Empty: no pin (RunPod picks any data center with stock).
    #[arg(
        long = "data-center",
        value_name = "ID",
        value_delimiter = ',',
        value_parser = parse_data_center_id
    )]
    pub(crate) data_center: Vec<String>,
    /// pod image, resolved to a digest before the pod is created; the pod runs that digest. The default is
    /// the poot bench image: ubuntu24.04 (glibc 2.39) so a nix-built poot binary runs without ABI
    /// patching, and it carries llc and libvulkan1, which the stock runpod/pytorch image does not.
    #[arg(long, default_value = "ghcr.io/kikijiki/poot-bench:latest")]
    pub(crate) image: String,
    #[arg(long, value_enum, ignore_case = true, default_value_t = CloudChoice::Secure)]
    pub(crate) cloud: CloudChoice,
    /// Refuse a pod that bills more than this per hour (USD). RunPod reports the price only on the created pod, so
    /// a pod above the cap is deleted at once and counts as a capacity miss for that cloud (`--cloud all` then
    /// tries the next one). Optional: no cap by default.
    #[arg(long, value_name = "USD", value_parser = parse_max_price)]
    pub(crate) max_price_per_hour: Option<f64>,
    /// Minimum host CUDA version, `major.minor[.patch]` compared as numbers (13.10 > 13.9). Sent via RunPod REST
    /// v2 `gpu.minCudaVersion` and also verified on the created pod's reported `cudaVersion`.
    #[arg(long, value_name = "VERSION")]
    pub(crate) min_cuda_version: Option<CudaVersion>,
    #[arg(long, default_value_t = 30)]
    pub(crate) container_disk_gb: u32,
    /// Create-time container env `KEY=VAL` (repeatable), merged into the RunPod create `env` with
    /// `PUBLIC_KEY`. A `NVIDIA_DRIVER_CAPABILITIES` key overrides the default, e.g.
    /// `--env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`
    #[arg(long = "env", value_name = "KEY=VAL")]
    pub(crate) env: Vec<String>,
    #[arg(long, default_value = "~/.ssh/id_ed25519")]
    pub(crate) ssh_key: String,
    /// stop waiting for capacity after this many minutes (default: wait for as long as it takes).
    #[arg(long, value_name = "MINUTES", value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) give_up_after_min: Option<u64>,
    /// seconds to wait for a pod's SSH endpoint. The poot-bench image is ~34 GB, so a cold pull on a slow host takes
    /// more than ten minutes.
    #[arg(long, default_value_t = 1200)]
    pub(crate) provision_timeout_s: u64,
}

#[derive(Args)]
pub(crate) struct ImageArgs {
    /// Dockerfile relative to benchmarks/ (the build context).
    #[arg(long, default_value = "docker/Dockerfile")]
    pub(crate) dockerfile: String,
    /// image tag to build, e.g. latest or slim.
    #[arg(long, default_value = "latest")]
    pub(crate) tag: String,
    /// GHCR owner (the image is ghcr.io/<owner>/poot-bench:<tag>).
    #[arg(long, default_value = "kikijiki", env = "GHCR_OWNER")]
    pub(crate) owner: String,
    /// push to GHCR after a successful build (needs `podman login ghcr.io`).
    #[arg(long)]
    pub(crate) push: bool,
    /// skip the build and only push an already-built local image (with --push).
    #[arg(long)]
    pub(crate) no_build: bool,
}

#[derive(Args)]
pub(crate) struct LogsArgs {
    /// log file name under the shared state dir's logs/ (e.g. run-123.log, image-slim.log). Omit to list.
    pub(crate) name: Option<String>,
    /// lines to show from the end.
    #[arg(long, default_value_t = 200)]
    pub(crate) tail: usize,
    /// keep printing new lines as they are appended.
    #[arg(long, short)]
    pub(crate) follow: bool,
}

#[derive(Args)]
pub(crate) struct ServeArgs {
    /// address to bind the dashboard. Localhost-only by default.
    #[arg(long, default_value = "127.0.0.1:8787")]
    pub(crate) addr: String,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct PlanArgs {
    /// Path to `benchmarks/manifest.toml` (defaults to `<repo>/benchmarks/manifest.toml`).
    #[arg(long, value_name = "PATH")]
    pub(crate) manifest: Option<std::path::PathBuf>,
    /// Results root to compare against (empty or absent means every required cell is missing).
    #[arg(long, value_name = "DIR")]
    pub(crate) results_dir: Option<std::path::PathBuf>,
    /// Verified repeats required per cell (default: manifest `[performance] min_trials`).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) repeats: Option<u32>,
    /// Filter to one scenario id (e.g. `decode-curve`).
    #[arg(long)]
    pub(crate) scenario: Option<String>,
    /// Filter to comma-separated model id(s).
    #[arg(long)]
    pub(crate) models: Option<String>,
    /// Filter to one `[[gpu_class]]` id from the manifest.
    #[arg(long)]
    pub(crate) gpu_class: Option<String>,
    /// Write the generated plan to a TOML file for `poot-orchestrator run --plan <PATH> --budget-usd <USD>`.
    #[arg(short = 'o', long = "output", value_name = "PATH")]
    pub(crate) output: Option<std::path::PathBuf>,
    /// Run the planned jobs through the isolated loopback simulator and print the schedule. Optionally pass
    /// a scenario TOML path or scenario id prefix (e.g. `a`, `b`, `k`) to overlay fault events. Never reads
    /// `RUNPOD_API_KEY` or touches the host state database.
    #[arg(long, num_args = 0..=1, default_missing_value = "", value_name = "SCENARIO")]
    pub(crate) simulate: Option<String>,
    /// Deterministic RNG seed for `--simulate`.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Emit the generated plan as JSON instead of a formatted table.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub(crate) spend: SpendArgs,
    /// Submit a plan file generated by `poot-orchestrator plan -o <PATH>` across all of its GPU classes.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with_all = ["models", "gpu_class", "extend_set"]
    )]
    pub(crate) plan: Option<std::path::PathBuf>,
    /// Named `[[gpu_class]]` from `benchmarks/manifest.toml` (supplies GPU types, clouds, image, disk,
    /// CUDA floor, price cap, idle TTL and max age).
    #[arg(long, value_name = "CLASS_ID")]
    pub(crate) gpu_class: Option<String>,
    /// git ref to benchmark (records the sha; a non-HEAD ref builds from a clean worktree).
    #[arg(long, default_value = "HEAD")]
    pub(crate) git_ref: String,
    /// comma-separated model ids (default: all poot-supported in manifest.toml).
    #[arg(long, visible_alias = "model")]
    pub(crate) models: Option<String>,
    #[arg(long, default_value = "decode-curve")]
    pub(crate) scenario: String,
    /// Optional explicit poot backend override (`ptx`, `vulkan`, `rocm`, `wgpu`).
    #[arg(long)]
    pub(crate) backend: Option<String>,
    /// Optional framework filter for single-cell or targeted sweeps (`poot`, `llamacpp`, `vllm`).
    #[arg(long)]
    pub(crate) framework: Option<String>,
    /// Optional single concurrency level filter for serving scenarios (e.g. `1` or `4`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) concurrency: Option<u32>,
    /// comma-separated RunPod GPU type ids to try in order. All are sm_86 (the bench image's CUDA arch)
    /// with 24 GB; RTX 3090 is primary for comparability, A5000 the SECURE-cloud fallback.
    #[arg(long, default_value = "NVIDIA GeForce RTX 3090,NVIDIA RTX A5000")]
    pub(crate) gpu_types: String,
    /// SECURE by default: COMMUNITY hosts time out mid-pull on the large image.
    #[arg(long, value_enum, ignore_case = true, default_value_t = CloudChoice::Secure)]
    pub(crate) cloud: CloudChoice,
    /// Refuse a pod that bills more than this per hour (USD). RunPod reports the price only on the created pod, so
    /// a pod above the cap is deleted at once and counts as a capacity miss for that cloud (`--cloud all` then
    /// tries the next one). Optional: no cap by default.
    #[arg(long, value_name = "USD", value_parser = parse_max_price)]
    pub(crate) max_price_per_hour: Option<f64>,
    #[arg(long, default_value = "ghcr.io/kikijiki/poot-bench:latest")]
    pub(crate) image: String,
    /// Minimum host CUDA version, `major.minor[.patch]` compared as numbers (13.10 > 13.9). Optional: with no
    /// value there is no CUDA filter. The driver, and so the host's CUDA version, is the host's, while the CUDA
    /// toolkit is the image's, so a floor only means "a host driver new enough for the image's CUDA"; an image
    /// that declares what it needs (label `org.poot.bench.min-cuda`) sets the default floor for itself. RunPod's
    /// `allowedCudaVersions` stops at 13.0, so the floor is checked on the pod's reported `cudaVersion` right
    /// after the create: a pod below it is terminated and the attempt continues.
    #[arg(long, value_name = "VERSION")]
    pub(crate) min_cuda_version: Option<CudaVersion>,
    #[arg(long, default_value_t = 40)]
    pub(crate) container_disk_gb: u32,
    /// RunPod network volume to mount at /workspace as the model-weight cache; setup fetches only
    /// missing models from /workspace/models/<id>. Populate it with `just volume-sync`.
    #[arg(long)]
    pub(crate) network_volume_id: Option<String>,
    /// Datacenter the volume lives in (e.g. US-IL-1); the pod is pinned here.
    #[arg(long)]
    pub(crate) data_center: Option<String>,
    /// SSH private key (its .pub is injected as the pod PUBLIC_KEY).
    #[arg(long, default_value = "~/.ssh/id_ed25519")]
    pub(crate) ssh_key: String,
    /// stop waiting for capacity after this many minutes and end the run as cancelled (default: wait for as long
    /// as it takes; a run only ends when it is done, cancelled, or hits an error waiting cannot fix).
    #[arg(long, value_name = "MINUTES", value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) give_up_after_min: Option<u64>,
    /// add repeats to the result sets of an earlier run, named by its set id (`run-<epoch>-<pid>`, the prefix of
    /// the set's pod-side name): use a larger `--repeats`; repeats 1..N already gathered are not run again and the
    /// new ones join the same sets. Every selected model must already have a gathered set of it. Run it with the
    /// same `--poot-bin` as the first run, or the sets mix binaries. The pod must have the sets' hardware (GPU name,
    /// driver and host CPU model, from their `env.json`): TTFT and per-point times depend on the host CPU, so
    /// repeats from another host are another cell. After the pod is up the run compares them, and on a mismatch
    /// ends and terminates the pod.
    #[arg(long, value_name = "SET_ID")]
    pub(crate) extend_set: Option<String>,
    /// seconds to wait for a pod's SSH endpoint. The poot-bench image is ~34 GB, so a cold pull takes minutes.
    #[arg(long, default_value_t = 600)]
    pub(crate) provision_timeout_s: u64,
    /// seconds to wait for one repeat of a model's sweep; the wait for the model is this times `--repeats`. It sizes
    /// the job's budget and the pod-side deadline while the job holds its pod (design 4.5, 7).
    #[arg(long, default_value_t = 4 * 3600)]
    pub(crate) sweep_timeout_s: u64,
    /// runs of the whole matrix per model, one results directory each. 1 records a snapshot; a
    /// `bench compare` baseline needs 5.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) repeats: u32,
    /// skip building the poot runner; use this prebuilt binary (for serving scenarios, a `poot-serve` path here is also accepted).
    #[arg(long)]
    pub(crate) poot_bin: Option<String>,
    /// skip building `poot-serve` for serving scenarios; upload this prebuilt `poot-serve` binary to the pod.
    #[arg(long)]
    pub(crate) poot_serve_bin: Option<String>,
    /// build + validate config, but do not touch RunPod.
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// submit even though an unfinished plan of the same request is already in the pool. The refusal compares
    /// the whole request: models, `--repeats`, the GPU class (image digest, GPU types, clouds, container disk,
    /// CUDA floor, data centers, env), `--max-price-per-hour`, `--scenario`, the ref under test (`--git-ref`
    /// with its short sha, as each job's payload records it), the results and model roots, `--extend-set` and
    /// `--sweep-timeout-s` - plus at least one of your models among that plan's cells and at least one of its
    /// jobs still non-terminal. `--budget-usd`, the burn limit and `--poot-bin` are not compared: they bound
    /// spend or select the binary, not the cells. The check runs before anything is built (after the image pin
    /// the class id needs), so a refused run costs no build. A hard-killed `run` leaves its jobs to the
    /// scheduler, which keeps running them with no client following, so a second submission of those cells
    /// would duplicate work and spend; by default `run` refuses until that plan's jobs are terminal (check
    /// `status`). `--dry-run` is never refused.
    #[arg(long)]
    pub(crate) allow_unfinished_plan: bool,
}

impl RunArgs {
    /// Model weights dir on the pod: the network volume when attached, else the container disk.
    pub(crate) fn models_root(&self) -> &'static str {
        if self.network_volume_id.is_some() {
            "/workspace/models"
        } else {
            "/root/models"
        }
    }
}

#[derive(Args)]
pub(crate) struct ReapArgs {
    /// terminate ALL pods with this state database's prefix, even ones tied to an in-progress run (force cleanup).
    #[arg(long)]
    pub(crate) all: bool,
    /// print pods listed at RunPod that do not carry this state database's prefix (another state id or manual
    /// pods), and delete nothing.
    #[arg(long, conflicts_with = "all")]
    pub(crate) list_foreign: bool,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct LocalArgs {
    /// Path to `benchmarks/manifest.toml` (defaults to `<repo>/benchmarks/manifest.toml`).
    #[arg(long, value_name = "PATH")]
    pub(crate) manifest: Option<std::path::PathBuf>,
    /// Model weights directory (defaults to `$POOT_MODELS_DIR` or manifest `models_dir`).
    #[arg(long, value_name = "DIR")]
    pub(crate) models_dir: Option<std::path::PathBuf>,
    /// Results root directory (defaults to `$POOT_BENCH_RESULTS` or `<repo>/benchmarks/results`).
    #[arg(long, value_name = "DIR")]
    pub(crate) results_dir: Option<std::path::PathBuf>,
    /// Comma-separated model id(s) to benchmark locally.
    #[arg(long, visible_alias = "model")]
    pub(crate) models: Option<String>,
    /// Scenario id from `manifest.toml` (`real-usage-serve`, `serve-throughput`, `decode-curve`, ...).
    #[arg(long, default_value = "real-usage-serve")]
    pub(crate) scenario: String,
    /// Backend for `poot` (`rocm`, `vulkan`, `wgpu`, `ptx`).
    #[arg(long, default_value = "rocm")]
    pub(crate) backend: String,
    /// Comma-separated framework filter (`poot`, `llamacpp`, `vllm`).
    #[arg(long)]
    pub(crate) framework: Option<String>,
    /// Optional single concurrency level filter for serving scenarios (`1` or `4`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) concurrency: Option<u32>,
    /// Number of repeats to run (1 records a snapshot; 5 for a verified compare band).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) repeats: u32,
    /// Optional override for timed request count on serving scenarios.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) requests: Option<u32>,
    /// Optional override for warmup request count on serving scenarios.
    #[arg(long)]
    pub(crate) warmup_requests: Option<u32>,
    /// Optional override for generated output tokens per request on serving scenarios (`>= 2`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..))]
    pub(crate) output_tokens: Option<u32>,
    /// Optional comma-separated prompt token lengths override for `real-usage-serve` (e.g. `512,1024,2048,4096`).
    #[arg(long, value_delimiter = ',')]
    pub(crate) prompt_lengths: Vec<u32>,
    /// Optional prebuilt `poot-bench-runner` (or `poot-serve` for serving scenarios).
    #[arg(long, value_name = "PATH")]
    pub(crate) poot_bin: Option<std::path::PathBuf>,
    /// Optional prebuilt `poot-serve` executable path.
    #[arg(long, value_name = "PATH")]
    pub(crate) poot_serve_bin: Option<std::path::PathBuf>,
    /// Optional `llama-server` executable path (defaults to `$LLAMA_SERVER_BIN` or `llama-server` on `PATH`).
    #[arg(long, value_name = "PATH")]
    pub(crate) llama_server_bin: Option<std::path::PathBuf>,
    /// Optional explicit run directory stem.
    #[arg(long)]
    pub(crate) run_id: Option<String>,
    /// Skip acquiring `/tmp/poot-gpu.lock` and `/tmp/poot-heavy.lock` (default: locks are acquired).
    #[arg(long)]
    pub(crate) no_hold_locks: bool,
    /// Thermal cooldown timeout in seconds before aborting with `thermal-never-cooled`.
    #[arg(long, default_value_t = 900)]
    pub(crate) thermal_timeout_s: u64,
    /// Quiet-host wait timeout in seconds before aborting.
    #[arg(long, default_value_t = 120)]
    pub(crate) quiet_wait_s: u64,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct ServeCellArgs {
    #[arg(long)]
    pub(crate) framework: String,
    #[arg(long)]
    pub(crate) server_bin: String,
    #[arg(long)]
    pub(crate) model_dir: std::path::PathBuf,
    #[arg(long)]
    pub(crate) precision: String,
    #[arg(long, default_value = "ptx")]
    pub(crate) backend: String,
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) concurrency: u32,
    #[arg(long)]
    pub(crate) prompt_tokens: Option<u32>,
    #[arg(long, value_delimiter = ',')]
    pub(crate) prompt_lengths: Vec<u32>,
    #[arg(long, default_value = "completions")]
    pub(crate) endpoint: String,
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..))]
    pub(crate) output_tokens: u32,
    #[arg(long)]
    pub(crate) warmup_requests: u32,
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) requests: u32,
    #[arg(long, default_value_t = 0.85)]
    pub(crate) gpu_mem_util: f64,
    #[arg(long)]
    pub(crate) override_tensor: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct BenchWorkerArgs {
    #[arg(long)]
    pub(crate) manifest: std::path::PathBuf,
    #[arg(long)]
    pub(crate) models_dir: std::path::PathBuf,
    #[arg(long)]
    pub(crate) results_dir: std::path::PathBuf,
    #[arg(long)]
    pub(crate) model: String,
    #[arg(long)]
    pub(crate) scenario: String,
    #[arg(long, default_value = "ptx")]
    pub(crate) backend: String,
    #[arg(long)]
    pub(crate) framework: Option<String>,
    #[arg(long)]
    pub(crate) concurrency: Option<u32>,
    #[arg(long)]
    pub(crate) run_id: String,
    #[arg(long, default_value_t = 1)]
    pub(crate) repeats: u32,
    #[arg(long)]
    pub(crate) skip_repeats: Option<String>,
    #[arg(long)]
    pub(crate) poot_serve_bin: Option<std::path::PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// A budget is mandatory and positive: `run` and `exec` refuse to parse without one. Removing `required` (an
    /// `Option` or a default) makes the first case parse and this red.
    #[test]
    fn a_budget_is_mandatory_and_positive() {
        for command in ["run", "exec"] {
            let extra: &[&str] = if command == "exec" {
                &["--cmd", "true"]
            } else {
                &[]
            };
            fn argv<'a>(command: &'a str, extra: &[&'a str], budget: &[&'a str]) -> Vec<&'a str> {
                ["poot-orchestrator", command]
                    .into_iter()
                    .chain(extra.iter().copied())
                    .chain(budget.iter().copied())
                    .collect()
            }
            let Err(err) = Cli::try_parse_from(argv(command, extra, &[])) else {
                panic!("{command} parsed without --budget-usd");
            };
            assert!(err.to_string().contains("--budget-usd"), "{err}");
            for bad in ["0", "-1", "nan", "inf", "x"] {
                assert!(
                    Cli::try_parse_from(argv(command, extra, &["--budget-usd", bad])).is_err(),
                    "{command} --budget-usd {bad}"
                );
            }
            assert!(Cli::try_parse_from(argv(command, extra, &["--budget-usd", "4.5"])).is_ok());
        }
    }

    /// The burn limit is explicit, or the price cap plus the margin; with neither the plan has no limit to derive and
    /// is refused. Mutation: default the limit to the budget and the last assertion is red.
    #[test]
    fn the_burn_limit_is_explicit_or_derived_from_the_price_cap() {
        let spend = |burn: Option<f64>| SpendArgs {
            budget_usd: 3.0,
            max_burn_usd_per_hour: burn,
        };
        assert_eq!(
            spend(Some(2.0)).max_burn(Some(1.0)),
            Ok(2.0),
            "explicit wins"
        );
        assert_eq!(
            spend(None).max_burn(Some(1.0)),
            Ok(1.0 + BURN_MARGIN_USD_PER_HOUR)
        );
        assert_eq!(spend(None).max_burn(None), Err(CliError::NoBurnLimit));
    }

    /// `halt` needs one mode, `--reason` on `--drain`, `--now`, and `--clear <id>`, and forbids `--reason` on
    /// `--list`.
    #[test]
    fn halt_takes_one_mode() {
        assert!(Cli::try_parse_from(["poot-orchestrator", "halt"]).is_err());
        assert!(
            Cli::try_parse_from([
                "poot-orchestrator",
                "halt",
                "--drain",
                "--now",
                "--reason",
                "x"
            ])
            .is_err()
        );
        for missing_reason in [
            &["poot-orchestrator", "halt", "--drain"][..],
            &["poot-orchestrator", "halt", "--now"],
            &["poot-orchestrator", "halt", "--clear", "1"],
            &["poot-orchestrator", "halt", "--clear", "--reason", "x"],
            &["poot-orchestrator", "halt", "--clear", "0", "--reason", "x"],
            &["poot-orchestrator", "halt", "--drain", "--reason", "   "],
            &["poot-orchestrator", "halt", "--list", "--reason", "x"],
        ] {
            assert!(
                Cli::try_parse_from(missing_reason).is_err(),
                "{missing_reason:?} must be rejected"
            );
        }
        assert!(Cli::try_parse_from(["poot-orchestrator", "halt", "--list"]).is_ok());
        assert!(
            Cli::try_parse_from(["poot-orchestrator", "halt", "--drain", "--reason", "pause"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from(["poot-orchestrator", "halt", "--now", "--reason", "stop"]).is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "poot-orchestrator",
                "halt",
                "--clear",
                "3",
                "--reason",
                "topped up"
            ])
            .is_ok()
        );
    }

    /// Valid ids pass; invalid ids surface the typed `CliError::DataCenter`.
    #[test]
    fn parse_data_center_id_accepts_and_rejects() {
        assert_eq!(parse_data_center_id("EU-RO-1").unwrap(), "EU-RO-1");
        assert_eq!(parse_data_center_id("US-CA-2").unwrap(), "US-CA-2");
        assert_eq!(parse_data_center_id(" A1 ").unwrap(), "A1");

        // Loose format: non-empty, only A-Z, 0-9, and '-'. Anything else is a typed error.
        for bad in [
            "", "   ", "eu-ro-1", "EU RO 1", "EU_RO_1", "EU-RO-1!", "EU;RO",
        ] {
            let err = parse_data_center_id(bad).unwrap_err();
            assert!(
                matches!(err, CliError::DataCenter(_)),
                "expected typed DataCenter error for {bad:?}, got {err:?}"
            );
            assert!(
                err.to_string().contains("data-center id"),
                "error message should name the flag: {err}"
            );
        }
    }

    /// `exec --data-center` is repeatable and accepts comma lists; absent means empty (no pin).
    #[test]
    fn exec_data_center_flag_is_repeatable_and_comma_list() {
        let absent = Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "true",
        ])
        .unwrap();
        match &absent.command {
            Command::Exec(a) => assert!(a.data_center.is_empty()),
            _ => panic!("expected exec"),
        }

        let multi = Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "true",
            "--data-center",
            "EU-RO-1",
            "--data-center",
            "US-CA-2,AP-IN-1",
        ])
        .unwrap();
        match &multi.command {
            Command::Exec(a) => assert_eq!(a.data_center, ["EU-RO-1", "US-CA-2", "AP-IN-1"]),
            _ => panic!("expected exec"),
        }

        // Invalid id fails at parse time with the typed error message.
        let bad = Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "true",
            "--data-center",
            "lower case",
        ]);
        let Err(err) = bad else {
            panic!("invalid data-center must fail parse");
        };
        assert!(
            err.to_string().contains("data-center id"),
            "parse error should carry the typed message: {err}"
        );
    }

    /// A pod has at least one GPU: `--gpu-count 0` is refused at parse time, so nothing is built or rented for it.
    /// Mutation: take the range off the value parser.
    #[test]
    fn exec_refuses_a_gpu_count_of_zero() {
        let parse = |count: &str| {
            Cli::try_parse_from([
                "poot-orchestrator",
                "exec",
                "--budget-usd",
                "5",
                "--cmd",
                "true",
                "--gpu-count",
                count,
            ])
        };
        let Err(err) = parse("0") else {
            panic!("--gpu-count 0 must be refused");
        };
        assert!(err.to_string().contains("--gpu-count"), "{err}");
        assert!(parse("1").is_ok());
    }

    /// POOT-1679: legacy `--keep`, `--keep-warm`, `--keep-pod`, `--reuse-pod`, and `--pod-ttl` are deleted with
    /// zero shims; `hold`, `release`, and `scheduler [--shadow]` parse cleanly.
    #[test]
    fn deleted_legacy_warm_flags_are_rejected_and_pool_commands_parse() {
        for rejected in [
            &[
                "poot-orchestrator",
                "exec",
                "--budget-usd",
                "5",
                "--cmd",
                "true",
                "--keep",
            ][..],
            &[
                "poot-orchestrator",
                "exec",
                "--budget-usd",
                "5",
                "--cmd",
                "true",
                "--keep-warm",
                "30",
            ],
            &[
                "poot-orchestrator",
                "exec",
                "--budget-usd",
                "5",
                "--cmd",
                "true",
                "--pod-ttl",
                "60",
            ],
            &[
                "poot-orchestrator",
                "run",
                "--budget-usd",
                "5",
                "--keep-pod",
            ],
            &[
                "poot-orchestrator",
                "run",
                "--budget-usd",
                "5",
                "--reuse-pod",
                "pod-1",
            ],
        ] {
            let err = match Cli::try_parse_from(rejected) {
                Ok(_) => panic!("{rejected:?} must be rejected"),
                Err(e) => e,
            };
            assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument, "{err}");
        }

        // `hold` requires `--budget-usd` and `--for`.
        assert!(Cli::try_parse_from(["poot-orchestrator", "hold", "--for", "30m"]).is_err());
        assert!(Cli::try_parse_from(["poot-orchestrator", "hold", "--budget-usd", "2"]).is_err());
        let Command::Hold(h) = Cli::try_parse_from([
            "poot-orchestrator",
            "hold",
            "--budget-usd",
            "2",
            "--for",
            "30m",
            "--gpu-class",
            "rtx4090",
        ])
        .unwrap()
        .command
        else {
            panic!("expected hold");
        };
        assert_eq!(h.duration, Duration::from_secs(1800));
        assert_eq!(h.gpu_class.as_deref(), Some("rtx4090"));

        let Command::Release(r) = Cli::try_parse_from(["poot-orchestrator", "release", "hold-123"])
            .unwrap()
            .command
        else {
            panic!("expected release");
        };
        assert_eq!(r.target, "hold-123");

        let Command::Scheduler(s) =
            Cli::try_parse_from(["poot-orchestrator", "scheduler", "--shadow", "--once"])
                .unwrap()
                .command
        else {
            panic!("expected scheduler");
        };
        assert!(s.shadow);
        assert!(s.once);
        assert_eq!(s.tick_secs, 30);
    }

    /// `--max-cmd` is mandatory in effect (2h default), parses s/m/h and refuses zero, junk and values
    /// above the ceiling.
    #[test]
    fn exec_max_cmd_parses_defaults_and_refuses() {
        assert_eq!(parse_max_cmd("2s").unwrap(), Duration::from_secs(2));
        assert_eq!(parse_max_cmd("30m").unwrap(), Duration::from_secs(1800));
        assert_eq!(parse_max_cmd("12h").unwrap(), MAX_CMD_CEILING);
        for bad in ["", "2", "s", "2d", "1.5h", "-1s", "2 s x"] {
            assert!(
                matches!(parse_max_cmd(bad), Err(CliError::Duration(_))),
                "{bad:?}"
            );
        }
        for bad in ["0s", "13h", "99999999999999999h"] {
            assert!(
                matches!(
                    parse_max_cmd(bad),
                    Err(CliError::DurationRange(_)) | Err(CliError::Duration(_))
                ),
                "{bad:?}"
            );
        }
        let Command::Exec(a) = Cli::try_parse_from([
            "poot-orchestrator",
            "exec",
            "--budget-usd",
            "5",
            "--cmd",
            "x",
        ])
        .unwrap()
        .command
        else {
            panic!("expected exec");
        };
        assert_eq!(a.max_cmd, Duration::from_secs(2 * 3600));
        assert!(
            Cli::try_parse_from([
                "poot-orchestrator",
                "exec",
                "--budget-usd",
                "5",
                "--cmd",
                "x",
                "--runpod-api-key",
                "k"
            ])
            .is_err()
        );
    }

    /// `reap --list-foreign` parses cleanly and conflicts with `reap --all` so a print-only flag can never
    /// combine with a force-delete flag.
    #[test]
    fn reap_list_foreign_parses_and_conflicts_with_all() {
        let parse = |argv: &[&str]| {
            let mut full = vec!["poot-orchestrator", "reap"];
            full.extend_from_slice(argv);
            Cli::try_parse_from(full)
        };
        let Command::Reap(plain) = parse(&[]).unwrap().command else {
            panic!("expected reap");
        };
        assert!(!plain.all && !plain.list_foreign);

        let Command::Reap(all) = parse(&["--all"]).unwrap().command else {
            panic!("expected reap --all");
        };
        assert!(all.all && !all.list_foreign);

        let Command::Reap(foreign) = parse(&["--list-foreign"]).unwrap().command else {
            panic!("expected reap --list-foreign");
        };
        assert!(!foreign.all && foreign.list_foreign);

        assert!(
            parse(&["--all", "--list-foreign"]).is_err(),
            "--all and --list-foreign must conflict"
        );
    }

    #[test]
    fn plan_and_run_plan_flags_parse_cleanly() {
        let Command::Plan(p) = Cli::try_parse_from([
            "poot-orchestrator",
            "plan",
            "--repeats",
            "5",
            "--scenario",
            "decode-curve",
            "--models",
            "qwen3-0.6b,qwen3-4b",
            "--gpu-class",
            "rtx3090",
            "-o",
            "out.toml",
            "--simulate",
        ])
        .unwrap()
        .command
        else {
            panic!("expected plan");
        };
        assert_eq!(p.repeats, Some(5));
        assert_eq!(p.scenario.as_deref(), Some("decode-curve"));
        assert_eq!(p.models.as_deref(), Some("qwen3-0.6b,qwen3-4b"));
        assert_eq!(p.gpu_class.as_deref(), Some("rtx3090"));
        assert_eq!(p.output.as_deref(), Some(std::path::Path::new("out.toml")));
        assert_eq!(p.simulate.as_deref(), Some(""));

        let Command::Plan(named) =
            Cli::try_parse_from(["poot-orchestrator", "plan", "--simulate=k", "--seed", "7"])
                .unwrap()
                .command
        else {
            panic!("expected plan --simulate=k");
        };
        assert_eq!(named.simulate.as_deref(), Some("k"));
        assert_eq!(named.seed, Some(7));

        let Command::Run(r) = Cli::try_parse_from([
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "5",
            "--plan",
            "out.toml",
        ])
        .unwrap()
        .command
        else {
            panic!("expected run --plan");
        };
        assert_eq!(r.plan.as_deref(), Some(std::path::Path::new("out.toml")));

        let Command::Run(rc) = Cli::try_parse_from([
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "5",
            "--gpu-class",
            "rtx3090",
        ])
        .unwrap()
        .command
        else {
            panic!("expected run --gpu-class");
        };
        assert_eq!(rc.gpu_class.as_deref(), Some("rtx3090"));

        assert!(
            Cli::try_parse_from([
                "poot-orchestrator",
                "run",
                "--budget-usd",
                "5",
                "--plan",
                "out.toml",
                "--gpu-class",
                "rtx3090",
            ])
            .is_err(),
            "--plan and --gpu-class must conflict"
        );
    }

    #[test]
    fn local_needs_no_budget_and_run_accepts_single_cell_and_prebuilt_flags() {
        let Command::Local(loc) = Cli::try_parse_from([
            "poot-orchestrator",
            "local",
            "--model",
            "qwen4-35b-a3b-q6",
            "--scenario",
            "real-usage-serve",
            "--backend",
            "rocm",
            "--framework",
            "poot,llamacpp",
            "--concurrency",
            "1",
            "--poot-serve-bin",
            "/tmp/poot-serve",
        ])
        .unwrap()
        .command
        else {
            panic!("expected local command");
        };
        assert_eq!(loc.models.as_deref(), Some("qwen4-35b-a3b-q6"));
        assert_eq!(loc.scenario, "real-usage-serve");
        assert_eq!(loc.backend, "rocm");
        assert_eq!(loc.framework.as_deref(), Some("poot,llamacpp"));
        assert_eq!(loc.concurrency, Some(1));

        let Command::Run(run_cell) = Cli::try_parse_from([
            "poot-orchestrator",
            "run",
            "--budget-usd",
            "4.0",
            "--max-price-per-hour",
            "1.5",
            "--model",
            "qwen4-35b-a3b-q6",
            "--scenario",
            "real-usage-serve",
            "--backend",
            "ptx",
            "--framework",
            "poot",
            "--concurrency",
            "1",
            "--poot-bin",
            "/tmp/poot-serve",
        ])
        .unwrap()
        .command
        else {
            panic!("expected run command");
        };
        assert_eq!(run_cell.models.as_deref(), Some("qwen4-35b-a3b-q6"));
        assert_eq!(run_cell.scenario, "real-usage-serve");
        assert_eq!(run_cell.backend.as_deref(), Some("ptx"));
        assert_eq!(run_cell.framework.as_deref(), Some("poot"));
        assert_eq!(run_cell.concurrency, Some(1));
        assert_eq!(run_cell.poot_bin.as_deref(), Some("/tmp/poot-serve"));
    }
}
