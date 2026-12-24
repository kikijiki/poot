//! The typed engine plan, computed once at startup (POOT-587, target L12).
//!
//! [`EnginePlan::build`] is the one place the server decides what it will run: it opens the executor the
//! operator's [`BackendChoice`] and [`PlacementSpec`] name (once; a model the resolved backend refuses
//! fails startup, and nothing retries another backend), places the model over its devices, fits the
//! workload to each device's memory by exact planned footprints ([`poot_llm::driver::capacity`]),
//! prepares the fitted shapes, checks the live allocations against the plan and a fresh budget, and only
//! then publishes [`EngineState::Serving`]. The gauges and `/health` read the plan; no handler asks a
//! family or a backend.
//!
//! One device or several is the same pipeline: the placement only changes how the executor is opened,
//! which [`Placement`] the driver is built with, and over how many devices the footprints are kept.

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant};

use poot_blocks::sampling::SampleSpec;
use poot_executor::{DeviceGroup, Executor, SharedKernelsMismatch};
use poot_graph_ir::SampleRule;
use poot_graph_plan::multi_device::DeviceSpec;
use poot_graph_plan::{
    Refusal, ShardRule, multi_device::topology::DeviceId, staged::DevicePlacement,
    staged::TargetSet,
};
use poot_llm::driver::MatmulPrecision;
use poot_llm::driver::block_table::BLOCK_SIZE;
use poot_llm::driver::capacity::{
    Budget, CandidateFit, CandidatePlanError, CapacityRefusal, EncodeNeed, FitError, Observation,
    Planner, SUPPORT_RESERVE_BYTES, prepare_encode, verify_prepared,
};
use poot_llm::driver::error::{DriverError, Unsupported};
use poot_llm::driver::placement::{BalanceError, LayerBytes, Placement, balance_layers};
use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, DraftPolicy, Driver, DriverCaps, DriverOptions, EncodeShapes,
    EntrySuffix, HostedResidency, ModelHandle, PlannedPrograms, PoolShape, PreparedSetLimits,
    Serving, ServingShapes, Warm,
};
use poot_models::io::ModelSchema;
use poot_models::model::KvDtype;
use poot_runtime_common::DeviceIdentity;
use poot_target::{Backend as TargetBackend, TargetId};

use crate::config::{
    DEFAULT_ENCODE_ROWS, DEFAULT_MAX_SEQ, DEFAULT_ROWS, DEFAULT_STALL_TIMEOUT_SECS, PlacementSpec,
};

/// The fewest positions per sequence the fit will offer.
const MIN_MAX_SEQ: usize = 128;
/// The floor to which the memory fit halves a generative candidate's prefill chunk (clamped to the
/// candidate's initial chunk and `max_seq`, aligned to `prefill_granule`) before shrinking
/// `max_seq` or `rows`.
const MIN_PREFILL_CHUNK_TOKENS: usize = 128;
/// Automatic prefill chunk ceiling when `rows == 1` (no concurrent decode stream to stall).
const SINGLE_ROW_PREFILL_CHUNK_CEILING: usize = 2048;
/// Automatic prefill chunk ceiling when `rows > 1` (bounds concurrent decode ITL tail latency).
const MULTI_ROW_PREFILL_CHUNK_CEILING: usize = 512;
/// Entries the driver may retain, and the host bytes their programs may retain. Every row count, prefill
/// piece and adapter generation exists once per sampling head ([`SERVING_HEADS`]).
const MAX_ENTRIES: usize = 256;
const MAX_RETAINED_BYTES: u64 = 1 << 32;

/// What the operator asked for. Absent fields take the defaults of [`crate::config`].
#[derive(Clone, Debug)]
pub(crate) struct EngineArgs {
    pub(crate) backend: BackendChoice,
    /// Which devices run the model, and how.
    pub(crate) placement: PlacementSpec,
    /// Rows to ask the fit for first; `None` takes the default of the workload the model's output asks for.
    pub(crate) rows: Option<NonZeroUsize>,
    pub(crate) max_seq: NonZeroUsize,
    /// Explicit widest prefill chunk requested by `--prefill-chunk`; `None` selects automatically.
    pub(crate) prefill_chunk: Option<NonZeroUsize>,
    /// How decode rows propose tokens to verify; `Off` serves one token a step.
    pub(crate) draft: DraftPolicy,
    /// Chained decode depth prepared for eligible decode batches (`ServingShapes::chain`); `None`
    /// prepares no chain.
    pub(crate) chain: Option<NonZeroUsize>,
    /// Prompts carry embedding rows (an image front end feeds the engine): the embedding-prefill
    /// entries are planned and prepared beside the token ones.
    pub(crate) embeds: bool,
    /// Pool rows per routed selection when experts are paged ([`Driver::with_expert_pool`]).
    pub(crate) expert_pool: Option<NonZeroUsize>,
    /// Residency policy for off-device `HOSTED_ROWS` weight tables ([`Driver::with_hosted_residency`]).
    pub(crate) hosted_residency: HostedResidency,
    /// The KV cache dtype the operator asked for ([`DriverOptions::kv_dtype`]); `None` takes the model's
    /// preference or the engine default.
    pub(crate) kv_dtype: Option<KvDtype>,
    /// The operand-precision policy the operator asked for ([`DriverOptions::matmul_precision`]); `None`
    /// takes the engine default.
    pub(crate) matmul_precision: Option<MatmulPrecision>,
    /// Whether every program compiles with the range detector ([`DriverOptions::with_range_check`]).
    pub(crate) check_ranges: bool,
}

impl EngineArgs {
    pub(crate) fn new(backend: BackendChoice, draft: DraftPolicy) -> Self {
        Self {
            backend,
            placement: PlacementSpec::Single,
            draft,
            chain: None,
            embeds: false,
            expert_pool: None,
            hosted_residency: HostedResidency::default(),
            kv_dtype: None,
            matmul_precision: None,
            check_ranges: false,
            rows: None,
            max_seq: DEFAULT_MAX_SEQ,
            prefill_chunk: None,
        }
    }

    /// Override the widest prefill chunk when `prefill_chunk` is `Some`.
    pub(crate) fn with_prefill_chunk(self, prefill_chunk: Option<NonZeroUsize>) -> Self {
        Self {
            prefill_chunk,
            ..self
        }
    }

    /// Store the KV cache as `kv_dtype` when it is `Some`.
    pub(crate) fn with_kv_dtype(self, kv_dtype: Option<KvDtype>) -> Self {
        Self { kv_dtype, ..self }
    }

    /// Compile every program under `matmul_precision` when it is `Some`.
    pub(crate) fn with_matmul_precision(self, matmul_precision: Option<MatmulPrecision>) -> Self {
        Self {
            matmul_precision,
            ..self
        }
    }

    /// Compile every program with the range detector when `check_ranges` is set.
    pub(crate) fn with_check_ranges(self, check_ranges: bool) -> Self {
        Self {
            check_ranges,
            ..self
        }
    }

    /// The rows and positions to ask the fit for first.
    pub(crate) fn with_shape(self, rows: Option<NonZeroUsize>, max_seq: NonZeroUsize) -> Self {
        Self {
            rows,
            max_seq,
            ..self
        }
    }

    pub(crate) fn with_expert_pool(self, expert_pool: Option<NonZeroUsize>) -> Self {
        Self {
            expert_pool,
            ..self
        }
    }

    pub(crate) fn with_hosted_residency(self, hosted_residency: HostedResidency) -> Self {
        Self {
            hosted_residency,
            ..self
        }
    }

    pub(crate) fn with_placement(self, placement: PlacementSpec) -> Self {
        Self { placement, ..self }
    }

    pub(crate) fn with_embeds(self) -> Self {
        Self {
            embeds: true,
            ..self
        }
    }

    /// Prepare chained decode entries of up to `chain` steps when `Some`.
    pub(crate) fn with_decode_chain_steps(self, chain: Option<NonZeroUsize>) -> Self {
        Self { chain, ..self }
    }
}

/// What the server runs the model for, by what its output is: a generative model decodes over a paged
/// pool and, when its family traces an embedding pass, also encodes token rows at the same fitted
/// shapes; an embedding or rerank model only encodes. Either way the shapes are fitted and prepared
/// before `Serving`; nothing compiles or allocates on the first request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Workload {
    /// Generation over a paged pool: the rows and positions the memory fit settled on. The same shapes
    /// carry the encode entries of a family that traces them.
    Generate {
        rows: NonZeroUsize,
        max_seq: NonZeroUsize,
    },
    /// Encoding: `rows` rows per step and every length up to `max_seq` tokens.
    Encode {
        rows: NonZeroUsize,
        max_seq: NonZeroUsize,
    },
}

impl Workload {
    /// The workload a model's programs ask for, at the shapes requested: a model that serves a sequence
    /// (has a `step` program) generates; one that only encodes does that.
    fn of(schema: &ModelSchema, rows: Option<NonZeroUsize>, max_seq: NonZeroUsize) -> Self {
        if schema.step().is_some() {
            Workload::Generate {
                rows: rows.unwrap_or(DEFAULT_ROWS),
                max_seq,
            }
        } else {
            Workload::Encode {
                rows: rows.unwrap_or(DEFAULT_ENCODE_ROWS),
                max_seq,
            }
        }
    }

    /// The same workload at the shapes the fit chose.
    fn fitted(self, candidate: &Candidate) -> Self {
        let (rows, max_seq) = (candidate.rows, candidate.max_seq);
        match self {
            Workload::Generate { .. } => Workload::Generate { rows, max_seq },
            Workload::Encode { .. } => Workload::Encode { rows, max_seq },
        }
    }

    fn rows(self) -> NonZeroUsize {
        match self {
            Workload::Generate { rows, .. } | Workload::Encode { rows, .. } => rows,
        }
    }

    fn max_seq(self) -> NonZeroUsize {
        match self {
            Workload::Generate { max_seq, .. } | Workload::Encode { max_seq, .. } => max_seq,
        }
    }
}

/// What the memory fit settled on for one device, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceBytes {
    pub(crate) device: DeviceId,
    /// Bytes the fitted plan allocates on the device.
    pub(crate) planned_bytes: u64,
    /// The device budget (less the reserve) the runtime reported when the device opened.
    pub(crate) discovered_bytes: Option<u64>,
    /// The same budget observed after prepare.
    pub(crate) available_bytes: Option<u64>,
}

/// What the memory fit settled on, in bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BudgetReport {
    /// Each device's own figures, in rank order: a budget is per device.
    pub(crate) devices: Vec<DeviceBytes>,
    /// What the devices may take together once prepared ([`Budget::together`]): the host's memory counted once,
    /// however many devices allocate from it.
    pub(crate) together_bytes: Option<u64>,
    /// The host staging the fitted plan holds between two devices that share no runtime; zero otherwise.
    pub(crate) planned_host_staging_bytes: u64,
    /// Bytes of the weight store every planned candidate read together: zero, because planning sizes
    /// weights and the one real read is the prepared driver's own (POOT-1066).
    pub(crate) planning_weight_bytes_read: u64,
    /// Kernels the planned candidates took through the kernel cache together: each distinct kernel once,
    /// however many candidates use it (POOT-1068).
    pub(crate) planning_kernels_resolved: u64,
}

/// The plan the server runs: computed once, read by the gauges and `/health`.
#[derive(Debug)]
pub(crate) struct EnginePlan {
    /// Each device's resolved target, in rank order.
    pub(crate) backends: Vec<TargetId>,
    /// The devices the model runs on, in rank order.
    pub(crate) devices: Vec<DeviceId>,
    /// How the model is placed over them.
    pub(crate) placement: Placement,
    pub(crate) model: String,
    pub(crate) workload: Workload,
    /// What `prepare` compiled.
    pub(crate) caps: DriverCaps,
    pub(crate) budget: BudgetReport,
    /// The adapter and driver of the device the model runs on, as its runtime reports them; `None` for a
    /// group of devices, which has no single one, and for an executor that cannot say.
    pub(crate) device: Option<DeviceIdentity>,
}

impl EnginePlan {
    /// The rows the engine serves: decode slots, or texts per encode step.
    pub(crate) fn rows(&self) -> usize {
        self.workload.rows().get()
    }

    /// The label the gauges and `/health` report for the resolved backends: one name for devices of one
    /// kind, and each distinct name joined by `+` for two.
    pub(crate) fn backend_label(&self) -> String {
        let mut labels: Vec<String> = Vec::new();
        for &target in &self.backends {
            let label = backend_label(target);
            if !labels.contains(&label) {
                labels.push(label);
            }
        }
        labels.join("+")
    }
}

/// The device budget the executor reports now, with the support reserve kept back on each device.
///
/// Read live at every admission: the figure the device queried when it opened (`DeviceCaps::
/// memory_budget_bytes`) is only a ceiling, because memory other processes took since is not in it.
pub(crate) fn device_budget(observation: &Observation) -> Budget {
    Budget::observed(observation, SUPPORT_RESERVE_BYTES)
}

fn backend_label(target: TargetId) -> String {
    match target {
        TargetId::Gpu(TargetBackend::Nvptx) => "nvptx".to_string(),
        TargetId::Gpu(TargetBackend::SpirvVulkan) => "spirv-vulkan".to_string(),
        TargetId::Gpu(TargetBackend::AmdGcn(arch)) => format!("amdgcn-{}", arch.mcpu()),
        TargetId::Aie(target) => target.canonical(),
        TargetId::Vpu(target) => target.canonical(),
    }
}

/// Why the engine thread is gone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Death {
    /// The thread panicked; the payload's message.
    Panicked(String),
    /// The loop stopped itself: the device or the driver's state can no longer be trusted.
    Fault(String),
}

impl Death {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Death::Panicked(_) => "panicked",
            Death::Fault(_) => "fault",
        }
    }

    pub(crate) fn reason(&self) -> &str {
        match self {
            Death::Panicked(reason) | Death::Fault(reason) => reason,
        }
    }
}

/// The lifecycle `/health` reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EngineState {
    Starting,
    Serving {
        backend: String,
        rows: usize,
        max_seq: usize,
    },
    /// Shutdown began: in-flight requests finish, nothing new is admitted.
    Draining,
    /// The engine thread ended and will not serve again.
    Dead(Death),
}

/// The engine's health, shared between startup and the engine loop, which write it, and the connection
/// threads, which read it: its lifecycle [`EngineState`], and how long the engine has had work with
/// nothing completing.
#[derive(Clone, Debug)]
pub(crate) struct EngineHealth {
    shared: Arc<HealthShared>,
    /// How long the engine may have work with nothing completing before it counts as stalled.
    stall_timeout: Duration,
}

#[derive(Debug)]
struct HealthShared {
    state: RwLock<EngineState>,
    /// When the engine last got something done, or took work on after having none; `None` while it has
    /// no work. A loop blocked in a device call cannot write, so only a reader's clock sees it age.
    waiting_since: Mutex<Option<Instant>>,
}

impl EngineHealth {
    pub(crate) fn starting() -> Self {
        Self::in_state(EngineState::Starting)
    }

    fn in_state(state: EngineState) -> Self {
        Self {
            shared: Arc::new(HealthShared {
                state: RwLock::new(state),
                waiting_since: Mutex::new(None),
            }),
            stall_timeout: Duration::from_secs(DEFAULT_STALL_TIMEOUT_SECS.get() as u64),
        }
    }

    /// Count the loop as stalled after `stall_timeout` with work and nothing completing.
    pub(crate) fn with_stall_timeout(mut self, stall_timeout: Duration) -> Self {
        self.stall_timeout = stall_timeout;
        self
    }

    pub(crate) fn state(&self) -> EngineState {
        self.shared
            .state
            .read()
            .expect("engine health lock")
            .clone()
    }

    fn set(&self, state: EngineState) {
        *self.shared.state.write().expect("engine health lock") = state;
    }

    /// `Serving` becomes `Draining`; a `Dead` or `Starting` engine stays as it is.
    pub(crate) fn begin_draining(&self) {
        let mut state = self.shared.state.write().expect("engine health lock");
        if matches!(*state, EngineState::Serving { .. }) {
            *state = EngineState::Draining;
        }
    }

    /// The engine thread ended: whatever the state was, the engine is `Dead`.
    pub(crate) fn die(&self, death: Death) {
        self.set(EngineState::Dead(death));
    }

    /// Whether an engine thread is accepting or finishing work.
    pub(crate) fn engine_loaded(&self) -> bool {
        matches!(
            self.state(),
            EngineState::Serving { .. } | EngineState::Draining
        )
    }

    /// The loop has work. The wait for a step starts now unless it already runs.
    pub(crate) fn work_pending(&self) {
        self.waiting_since().get_or_insert_with(Instant::now);
    }

    /// The engine got something done: a step, an encode step or an administration operation returned,
    /// whether it succeeded or was refused, or the driver added an entry while serving. A wait that runs
    /// starts again; with no work there is none to restart.
    pub(crate) fn progressed(&self) {
        if let Some(since) = self.waiting_since().as_mut() {
            *since = Instant::now();
        }
    }

    /// The loop has no work, so there is nothing to wait for.
    pub(crate) fn idle(&self) {
        *self.waiting_since() = None;
    }

    /// How long the engine has had work with nothing completing, once that reaches the stall timeout.
    pub(crate) fn stalled(&self) -> Option<Duration> {
        self.waiting_since()
            .map(|since| since.elapsed())
            .filter(|waited| *waited >= self.stall_timeout)
    }

    /// The lock holds one `Option<Instant>`, so a panic elsewhere leaves nothing half written.
    fn waiting_since(&self) -> MutexGuard<'_, Option<Instant>> {
        self.shared
            .waiting_since
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Publish `Serving` for `plan`. Called after `prepare` and the live accounting, never before.
    fn serving(&self, plan: &EnginePlan) {
        self.set(EngineState::Serving {
            backend: plan.backend_label(),
            rows: plan.rows(),
            max_seq: plan.workload.max_seq().get(),
        });
    }
}

/// Why the server cannot start. Every variant exits non-zero before the listener binds.
#[derive(Debug, thiserror::Error)]
pub(crate) enum StartupError {
    #[error("open the {choice} device")]
    Device {
        choice: BackendChoice,
        #[source]
        source: DriverError,
    },
    /// A width split did not open: one of its two devices, which the source names, or the options themselves.
    #[error("open the width split (--wide-device {wide}, --backend {narrow})")]
    Split {
        wide: BackendChoice,
        narrow: BackendChoice,
        #[source]
        source: DriverError,
    },
    /// The resolved backend cannot lower an op of the model. The planner's refusal, unflattened: it
    /// names the target, the op and the capability the target lacks.
    #[error("the {} target refuses the model: {refusal:?}", backend_label(refusal.target))]
    Unsupported { refusal: Box<Refusal> },
    /// No candidate of the declared shape domain fits the device memory.
    #[error("the workload does not fit the device memory")]
    Capacity(#[source] FitError<Candidate>),
    /// The prepared engine holds more than its plan, or more than the budget observed now.
    #[error("the prepared engine is not admitted")]
    Admission(#[source] CapacityRefusal),
    /// No layer pipeline over the devices holds the model's weights.
    #[error("the model has no balanced pipeline over the devices")]
    Pipeline(#[source] BalanceError),
    #[error(transparent)]
    Driver(DriverError),
    /// The planner's shared kernel table was bound to another backend than its planning engine's: a
    /// planner bug, never an operator error.
    #[error(transparent)]
    PlanningKernels(SharedKernelsMismatch),
    /// `--decode-chain-steps` was passed for an encoder-only model that serves no decode step.
    #[error("--decode-chain-steps applies to generative models; this checkpoint only encodes")]
    ChainOnEncoder,
    /// `--prefill-chunk` was passed for an encoder-only model that serves no prefill step.
    #[error("--prefill-chunk applies to generative models; this checkpoint only encodes")]
    PrefillChunkOnEncoder,
    /// `--prefill-chunk` exceeds the effective `--max-seq` after model and paged-granule alignment.
    #[error("--prefill-chunk ({chunk}) exceeds the effective --max-seq ({max_seq})")]
    PrefillChunkAboveMaxSeq { chunk: usize, max_seq: usize },
}

impl From<DriverError> for StartupError {
    fn from(error: DriverError) -> Self {
        match error {
            DriverError::Unsupported(Unsupported::Plan(refusal)) => Self::Unsupported { refusal },
            other => Self::Driver(other),
        }
    }
}

impl From<CandidatePlanError> for StartupError {
    fn from(error: CandidatePlanError) -> Self {
        match error {
            CandidatePlanError::Driver(error) => error.into(),
            CandidatePlanError::Footprint(error) => Self::Admission(error.into()),
            CandidatePlanError::SharedKernels(error) => Self::PlanningKernels(error),
        }
    }
}

/// One point of the declared search domain: the rows, positions and widest prefill chunk a
/// candidate plans for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub(crate) rows: NonZeroUsize,
    pub(crate) max_seq: NonZeroUsize,
    pub(crate) prefill_chunk: NonZeroUsize,
}

impl Candidate {
    fn pool(self) -> PoolShape {
        let blocks_per_seq = self.max_seq.get().div_ceil(BLOCK_SIZE);
        PoolShape {
            blocks: NonZeroUsize::new(self.rows.get() * blocks_per_seq).expect("nonzero"),
            max_seqs: self.rows,
        }
    }
}

/// Ascending power-of-two decode/verify row buckets up to `max_rows`, ending with `max_rows`
/// (`1 -> [1]`, `2 -> [1, 2]`, `4 -> [1, 2, 4]`, `6 -> [1, 2, 4, 6]`).
pub(crate) fn row_buckets(max_rows: NonZeroUsize) -> Vec<NonZeroUsize> {
    let limit = max_rows.get();
    let mut buckets = Vec::new();
    let mut r = 1usize;
    while r < limit {
        buckets.push(NonZeroUsize::new(r).expect("power of two is nonzero"));
        let Some(next) = r.checked_mul(2) else {
            break;
        };
        r = next;
    }
    buckets.push(max_rows);
    buckets
}

/// Align `tokens` down to a positive multiple of `granule` (at least `granule` when
/// `tokens < granule` so planning reports the driver's typed refusal rather than panicking).
fn align_chunk_down(tokens: usize, granule: NonZeroUsize) -> NonZeroUsize {
    let g = granule.get();
    NonZeroUsize::new((tokens / g).max(1) * g).expect("a granule multiple is nonzero")
}

/// Descending prefill chunk candidates for one generative `(rows, max_seq)` point: starts from
/// `explicit_chunk` when set, else the concurrency ceiling (`2048` at `rows == 1`, `512` at
/// `rows > 1`) capped by `auto_llc_cap` when known, clamped to `max_seq` and aligned down to
/// `prefill_granule`, then halved down to `MIN_PREFILL_CHUNK_TOKENS` (clamped to the initial chunk)
/// before `max_seq` or `rows` shrinks.
fn prefill_chunks_for(
    rows: NonZeroUsize,
    max_seq: NonZeroUsize,
    prefill_granule: NonZeroUsize,
    explicit_chunk: Option<NonZeroUsize>,
    auto_llc_cap: Option<NonZeroUsize>,
) -> Vec<NonZeroUsize> {
    let raw_top = match explicit_chunk {
        Some(chunk) => chunk.get(),
        None => {
            let concurrency_cap = if rows.get() == 1 {
                SINGLE_ROW_PREFILL_CHUNK_CEILING
            } else {
                MULTI_ROW_PREFILL_CHUNK_CEILING
            };
            auto_llc_cap.map_or(concurrency_cap, |llc| concurrency_cap.min(llc.get()))
        }
    };
    let top = align_chunk_down(raw_top.min(max_seq.get()), prefill_granule);
    let floor = align_chunk_down(MIN_PREFILL_CHUNK_TOKENS.min(top.get()), prefill_granule);
    let mut chunks = poot_llm::driver::capacity::chunk_candidates(top, prefill_granule);
    chunks.retain(|&c| c >= floor);
    if chunks.last().copied() != Some(floor) {
        chunks.push(floor);
    }
    chunks.dedup();
    chunks
}

/// Align `asked` to `granule` within `max_positions`: rounds `asked` up to the next multiple of
/// `granule`, clamped to the largest multiple of `granule` within `max_positions`. When
/// `max_positions < granule` (a checkpoint that holds not even one paged granule), returns
/// `asked.min(max_positions)` so planning reports the model's typed trace refusal.
fn align_paged_max_seq(
    asked: NonZeroUsize,
    max_positions: usize,
    granule: NonZeroUsize,
) -> NonZeroUsize {
    let g = granule.get();
    let ceiling = max_positions / g * g;
    if ceiling == 0 {
        return NonZeroUsize::new(asked.get().min(max_positions)).expect("a model has positions");
    }
    let clamped = asked.get().min(ceiling);
    let aligned = clamped.next_multiple_of(g).min(ceiling);
    NonZeroUsize::new(aligned).expect("ceiling is at least one granule")
}

/// The declared search domain, preferred first: for a generative workload, `prefill_chunk` halves
/// down to `MIN_PREFILL_CHUNK_TOKENS` within each `(rows, max_seq)` before `max_seq` halves down to
/// `MIN_MAX_SEQ` (aligned to `granule` whenever `max_seq` is), and only then do `rows` halve and
/// restart `max_seq`. Every candidate is checked on its own, so the order is a preference and not a
/// monotonicity claim.
fn domain(
    workload: Workload,
    granule: NonZeroUsize,
    prefill_granule: NonZeroUsize,
    explicit_chunk: Option<NonZeroUsize>,
    auto_llc_cap: Option<NonZeroUsize>,
) -> Vec<Candidate> {
    let (rows, max_seq) = (workload.rows(), workload.max_seq());
    let generative = matches!(workload, Workload::Generate { .. });
    let g = granule.get();
    let top = max_seq.get();
    let aligned = top >= g && top.is_multiple_of(g);
    let floor = if aligned {
        MIN_MAX_SEQ.next_multiple_of(g).min(top)
    } else {
        MIN_MAX_SEQ.min(top)
    };
    let mut candidates = Vec::new();
    let mut r = rows.get();
    loop {
        let rows_nz = NonZeroUsize::new(r).expect("nonzero");
        let mut s = top;
        loop {
            let seq_nz = NonZeroUsize::new(s).expect("nonzero");
            if generative {
                for prefill_chunk in prefill_chunks_for(
                    rows_nz,
                    seq_nz,
                    prefill_granule,
                    explicit_chunk,
                    auto_llc_cap,
                ) {
                    candidates.push(Candidate {
                        rows: rows_nz,
                        max_seq: seq_nz,
                        prefill_chunk,
                    });
                }
            } else {
                candidates.push(Candidate {
                    rows: rows_nz,
                    max_seq: seq_nz,
                    prefill_chunk: align_chunk_down(
                        MIN_PREFILL_CHUNK_TOKENS.min(seq_nz.get()),
                        prefill_granule,
                    ),
                });
            }
            if s <= floor {
                break;
            }
            s = if aligned {
                ((s / 2) / g * g).max(floor)
            } else {
                (s / 2).max(floor)
            };
        }
        if r == 1 {
            return candidates;
        }
        r = (r / 2).max(1);
    }
}

fn driver_options(
    handle: &ModelHandle,
    workload: Workload,
    prefill_chunk: NonZeroUsize,
    draft: DraftPolicy,
    kv_dtype: Option<KvDtype>,
    matmul_precision: Option<MatmulPrecision>,
) -> DriverOptions {
    let max_seq = workload.max_seq();
    let granule = handle.config().prefill_granule;
    let chunk = align_chunk_down(prefill_chunk.get().min(max_seq.get()), granule);
    DriverOptions {
        // An encode step carries every row's tokens at once: the limit covers the widest one, and a
        // generation workload's prefill chunk.
        trace: poot_llm::driver::serving_trace_limits(
            NonZeroUsize::new(match workload {
                Workload::Generate { rows, max_seq } => {
                    (rows.get() * max_seq.get()).max(chunk.get())
                }
                Workload::Encode { rows, max_seq } => rows.get() * max_seq.get(),
            })
            .expect("nonzero"),
        ),
        prepared: PreparedSetLimits {
            max_entries: NonZeroUsize::new(MAX_ENTRIES).expect("nonzero"),
            max_retained_bytes: NonZeroU64::new(MAX_RETAINED_BYTES).expect("nonzero"),
        },
        kv_dtype,
        matmul_precision,
        ..DriverOptions::generation(max_seq, chunk).with_draft(draft)
    }
}

/// The sampling heads a server prepares, each a rung a request climbs only as far as it needs: the
/// argmax, a plain draw, a draw with the penalties and bias applied from the device-resident history, a
/// draw that also masks to a guided-decoding constraint, and that draw with the OpenAI-bounded top-n
/// logprobs. A step runs the narrowest rung that serves all its rows. Every sampling rule runs on the
/// device, so there is no logits head to fall back to.
const SERVING_HEADS: [EntrySuffix; 5] = [
    EntrySuffix::GREEDY,
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP)),
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP).adjusted()),
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP).guided()),
    EntrySuffix::Sample(
        SampleSpec::draw(SampleRule::GumbelTopKTopP)
            .guided()
            .with_logprobs(crate::api::MAX_LOGPROBS),
    ),
];

/// The shapes a generation workload serves: every admitted prefill piece and the decode step, with the
/// [`SERVING_HEADS`], over the candidate's paged pool. `rows` are the candidate's decode/verify row
/// buckets ([`row_buckets`]), held by the caller so the shapes can borrow them.
fn shapes_of<'a>(
    candidate: &Candidate,
    rows: &'a [NonZeroUsize],
    chain: Option<NonZeroUsize>,
) -> ServingShapes<'a> {
    ServingShapes {
        layout: AdmittedKvLayout::Paged(candidate.pool()),
        rows,
        heads: &SERVING_HEADS,
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain,
    }
}

/// The token rows an encode workload prepares: the candidate's rows, every length up to its longest.
fn encode_shapes_of(candidate: &Candidate) -> EncodeShapes {
    EncodeShapes {
        rows: candidate.rows,
        max_len: candidate.max_seq,
    }
}

/// A started engine: the plan the gauges read and the driver the serving loop will run.
pub(crate) struct Started {
    pub(crate) plan: EnginePlan,
    pub(crate) driver: Driver<Serving>,
}

/// What an open produced. The variant is the placement the engine runs: a group is opened as the
/// pipeline or the tensor group it was asked to be, and the driver is built from the variant, so an
/// executor and a placement that disagree cannot be written down.
pub(crate) enum Opened {
    /// One device behind a boxed executor.
    One(Box<dyn Executor>),
    /// Several devices under one coordinator, run as a layer pipeline.
    Pipeline(Box<dyn DeviceGroup>),
    /// Several devices under one coordinator, run as a tensor-parallel group.
    Tensor(Box<dyn DeviceGroup>),
    /// Two devices under one coordinator, run as the width split the opener placed over them
    /// ([`poot_llm::driver::open_split`]).
    Split {
        group: Box<dyn DeviceGroup>,
        placement: Placement,
    },
}

/// An opened executor with the placement it runs, resolved: the one thing the driver is built from.
enum Launch {
    One(Box<dyn Executor>),
    Group(Box<dyn DeviceGroup>),
}

impl Launch {
    fn executor(&self) -> &dyn Executor {
        match self {
            Launch::One(executor) => &**executor,
            Launch::Group(group) => &**group,
        }
    }

    /// The serving driver, built from the programs planning compiled for the chosen candidate.
    fn driver(self, plan: PlannedPrograms) -> Result<Driver, DriverError> {
        match self {
            Launch::One(executor) => Driver::from_plan(executor, plan),
            Launch::Group(group) => Driver::placed_from_plan(group, plan),
        }
    }
}

/// The placement `opened` runs and the launch that builds its driver; a pipeline's cut is balanced over
/// the devices' budgets.
fn place(
    opened: Opened,
    handle: &ModelHandle,
    discovered: &Budget,
) -> Result<(Placement, Launch), StartupError> {
    match opened {
        Opened::One(executor) => Ok((Placement::Single, Launch::One(executor))),
        Opened::Split { group, placement } => Ok((placement, Launch::Group(group))),
        Opened::Tensor(group) => Ok((
            Placement::Tensor {
                rule: ShardRule::Megatron,
            },
            Launch::Group(group),
        )),
        Opened::Pipeline(group) => {
            let targets = group.target_set();
            let mut specs = Vec::with_capacity(targets.devices().len());
            for &(id, target) in targets.devices() {
                let usable_bytes = discovered.available(id).ok_or(StartupError::Admission(
                    CapacityRefusal::UnknownBudget { device: id },
                ))?;
                specs.push(DeviceSpec {
                    id,
                    target: target.id(),
                    usable_bytes,
                });
            }
            let bytes = LayerBytes::of(handle);
            match balance_layers(&bytes, &specs).map_err(StartupError::Pipeline)? {
                DevicePlacement::Pipeline { after_layers, .. } => {
                    Ok((Placement::Pipeline { after_layers }, Launch::Group(group)))
                }
                DevicePlacement::Single(_) | DevicePlacement::Tensor { .. } => {
                    unreachable!("a balance is a pipeline")
                }
            }
        }
    }
}

impl EnginePlan {
    /// Open the executor `args` name, place and fit the workload, prepare it, and publish `Serving`.
    ///
    /// `open` is called exactly once: the backend the operator named, or the one `Auto` resolves to in
    /// [`poot_llm::driver::open_executor`], over the devices `args.placement` names. A refusal on that
    /// backend is the startup error; no other backend is tried. `observe` reads the device budgets from
    /// the targets at each admission and again after prepare; [`device_budget`] reads the memory the
    /// targets report. `health` stays `Starting` until the prepared engine has been checked.
    pub(crate) fn build(
        args: &EngineArgs,
        handle: &Arc<ModelHandle>,
        open: impl FnOnce(&EngineArgs) -> Result<Opened, DriverError>,
        mut observe: impl FnMut(&Observation) -> Budget,
        health: &EngineHealth,
    ) -> Result<Started, StartupError> {
        let config = handle.config();
        let max_seq = if handle.schema().step().is_some() {
            align_paged_max_seq(
                args.max_seq,
                config.max_positions,
                handle.paged_capacity_granule(),
            )
        } else {
            NonZeroUsize::new(args.max_seq.get().min(config.max_positions))
                .expect("a model has positions")
        };
        let workload = Workload::of(handle.schema(), args.rows, max_seq);
        if matches!(workload, Workload::Encode { .. }) && args.chain.is_some() {
            return Err(StartupError::ChainOnEncoder);
        }
        if let Some(chunk) = args.prefill_chunk {
            if matches!(workload, Workload::Encode { .. }) {
                return Err(StartupError::PrefillChunkOnEncoder);
            }
            let granule = config.prefill_granule.get();
            if !chunk.get().is_multiple_of(granule) {
                return Err(StartupError::Driver(
                    poot_llm::driver::error::InvalidOptions::ChunkNotGranuleAligned {
                        chunk: chunk.get(),
                        granule,
                    }
                    .into(),
                ));
            }
            if chunk > max_seq {
                return Err(StartupError::PrefillChunkAboveMaxSeq {
                    chunk: chunk.get(),
                    max_seq: max_seq.get(),
                });
            }
        }
        let opened = open(args).map_err(|source| match &args.placement {
            PlacementSpec::Split(split) => StartupError::Split {
                wide: split.wide,
                narrow: split.narrow,
                source,
            },
            PlacementSpec::Single
            | PlacementSpec::Pipeline { .. }
            | PlacementSpec::Tensor { .. } => StartupError::Device {
                choice: args.backend,
                source,
            },
        })?;
        let opened_executor: &dyn Executor = match &opened {
            Opened::One(executor) => &**executor,
            Opened::Pipeline(group) | Opened::Tensor(group) | Opened::Split { group, .. } => {
                &**group
            }
        };
        let device = opened_executor.device_identity();
        let discovered = observe(&Observation::of(opened_executor));
        let (placement, launch) = place(opened, handle, &discovered)?;
        let targets = launch.executor().target_set();
        let devices: Vec<DeviceId> = targets.devices().iter().map(|&(id, _)| id).collect();
        let backends = targets
            .devices()
            .iter()
            .map(|(_, target)| target.id())
            .collect();
        let Fitted {
            candidate,
            driver,
            planned,
            planned_host_staging_bytes,
            planning_weight_bytes_read,
            planning_kernels_resolved,
        } = fit_and_prepare(
            args,
            handle,
            launch,
            &targets,
            &placement,
            workload,
            &mut observe,
        )?;
        // Both preparations publish the caps.
        let caps = driver
            .caps()
            .cloned()
            .expect("prepare and prepare_encode publish the caps");
        let observed = observe(&driver.observation());
        let workload = workload.fitted(&candidate);
        let budget = BudgetReport {
            together_bytes: observed.together(&devices),
            devices: planned
                .into_iter()
                .map(|(device, planned_bytes)| DeviceBytes {
                    device,
                    planned_bytes,
                    discovered_bytes: discovered.available(device),
                    available_bytes: observed.available(device),
                })
                .collect(),
            planned_host_staging_bytes,
            planning_weight_bytes_read,
            planning_kernels_resolved,
        };
        let plan = EnginePlan {
            backends,
            devices,
            placement,
            model: config.family.to_string(),
            workload,
            caps,
            budget,
            device,
        };
        health.serving(&plan);
        Ok(Started { plan, driver })
    }
}

/// The candidate the fit chose, prepared on the real executor.
struct Fitted {
    candidate: Candidate,
    driver: Driver<Serving>,
    /// The bytes the chosen plan allocates on each device, in rank order.
    planned: Vec<(DeviceId, u64)>,
    /// The host staging the chosen plan holds.
    planned_host_staging_bytes: u64,
    planning_weight_bytes_read: u64,
    planning_kernels_resolved: u64,
}

/// The request inputs the deployment serves beyond a token prompt: every carriable input of the
/// model's `step` program when a front end supplies them (`args.embeds`), none for a text-only server.
fn carried_inputs(args: &EngineArgs, handle: &ModelHandle) -> Vec<poot_models::io::InputId> {
    if args.embeds {
        handle.carriable_inputs()
    } else {
        Vec::new()
    }
}

/// Fit the workload to the devices, then prepare the chosen shapes on the real executor and check what
/// it allocated.
fn fit_and_prepare(
    args: &EngineArgs,
    handle: &Arc<ModelHandle>,
    launch: Launch,
    targets: &TargetSet,
    placement: &Placement,
    workload: Workload,
    observe: &mut impl FnMut(&Observation) -> Budget,
) -> Result<Fitted, StartupError> {
    // The planner plans with the real devices' compile facts and region loaders, so the fitted footprint and
    // kernels are the ones the served driver compiles (POOT-1505); the serving options compile under the standard
    // limits.
    let mut planner = Planner::for_executor(
        Arc::clone(handle),
        launch.executor(),
        placement.clone(),
        poot_graph_plan::CompileLimits::STANDARD,
    )?;
    if matches!(workload, Workload::Generate { .. }) {
        planner = planner.with_single_row_prefill();
    }
    if let Some(slots) = args.expert_pool {
        planner = planner.with_expert_pool(slots);
    }
    let mut planning_weight_bytes_read = 0u64;
    let mut planning_kernels_resolved = 0u64;
    let planning_started = Instant::now();
    let prefill_granule = handle.config().prefill_granule;
    let auto_llc_cap =
        if matches!(workload, Workload::Generate { .. }) && args.prefill_chunk.is_none() {
            let probe_ladder = prefill_chunks_for(
                NonZeroUsize::MIN,
                workload.max_seq(),
                prefill_granule,
                None,
                None,
            );
            if probe_ladder.len() > 1 {
                let probe_candidate = Candidate {
                    rows: workload.rows(),
                    max_seq: workload.max_seq(),
                    prefill_chunk: probe_ladder[0],
                };
                let probe_rows = row_buckets(probe_candidate.rows);
                let probe_opts = driver_options(
                    handle,
                    workload,
                    probe_candidate.prefill_chunk,
                    args.draft.clone(),
                    args.kv_dtype,
                    args.matmul_precision,
                )
                .with_range_check(args.check_ranges);
                let probe_shapes = shapes_of(&probe_candidate, &probe_rows, args.chain);
                let (capped, w_read, k_resolved) =
                    planner.cap_auto_prefill_chunks(&probe_opts, &probe_shapes, &probe_ladder)?;
                planning_weight_bytes_read += w_read;
                planning_kernels_resolved += k_resolved;
                capped.first().copied()
            } else {
                None
            }
        } else {
            None
        };
    // The programs of the candidate planned last: the search stops at the first candidate that fits, so the
    // chosen one is the last it planned, and each earlier candidate's are dropped as the next is planned.
    let mut compiled: Option<(Candidate, PlannedPrograms)> = None;
    let domain_granule = match workload {
        Workload::Generate { .. } => handle.paged_capacity_granule(),
        Workload::Encode { .. } => NonZeroUsize::MIN,
    };
    let search_domain = domain(
        workload,
        domain_granule,
        prefill_granule,
        args.prefill_chunk,
        auto_llc_cap,
    );
    let fit = poot_llm::driver::capacity::fit(
        &search_domain,
        |candidate| {
            let rows = row_buckets(candidate.rows);
            let carried = carried_inputs(args, handle);
            let options = driver_options(
                handle,
                workload.fitted(candidate),
                candidate.prefill_chunk,
                args.draft.clone(),
                args.kv_dtype,
                args.matmul_precision,
            )
            .with_range_check(args.check_ranges);
            let encode = encode_shapes_of(candidate);
            match workload {
                Workload::Generate { .. } => planner.plan_workload_keeping(
                    options,
                    Some((&shapes_of(candidate, &rows, args.chain), carried.as_slice())),
                    Some((&encode, EncodeNeed::IfTraced)),
                ),
                Workload::Encode { .. } => planner.plan_workload_keeping(
                    options,
                    None,
                    Some((&encode, EncodeNeed::Required)),
                ),
            }
            .map(|(planned, programs)| {
                planning_weight_bytes_read += planned.weight_bytes_read;
                planning_kernels_resolved += planned.kernels_resolved;
                compiled = Some((*candidate, programs));
                planned
            })
        },
        // One observation per admission, never the budget read once before the search.
        || observe(&Observation::of(launch.executor())),
    )
    .map_err(|error| match error {
        FitError::Plan(error) => error.into(),
        other => StartupError::Capacity(other),
    })?;
    let planning = planning_started.elapsed();
    let CandidateFit {
        chosen,
        footprint,
        ledger,
        ..
    } = fit;
    let devices: Vec<DeviceId> = targets.devices().iter().map(|&(id, _)| id).collect();
    let planned = devices
        .iter()
        .map(|&device| {
            footprint
                .device_bytes(device)
                .map(|bytes| (device, bytes))
                .map_err(|error| StartupError::Admission(error.into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The serving driver is built from what the chosen candidate's planning compiled: its own options, placement
    // and expert pool, and its programs, so no entry is compiled twice (POOT-1603).
    let (planned_for, plan) = compiled.expect("the fit planned the candidate it chose");
    debug_assert_eq!(
        planned_for, chosen,
        "the fit chose the candidate planned last"
    );
    let driver = launch
        .driver(plan)?
        .with_hosted_residency(args.hosted_residency);
    let rows = row_buckets(chosen.rows);
    let prepare_started = Instant::now();
    let driver = match workload {
        Workload::Generate { .. } => {
            let shapes = shapes_of(&chosen, &rows, args.chain);
            let mut driver = driver.prepare(&shapes).map_err(DriverError::from)?;
            let carried = carried_inputs(args, handle);
            if !carried.is_empty() {
                driver.prepare_carried(&shapes, &carried)?;
            }
            prepare_encode(
                &mut driver,
                &encode_shapes_of(&chosen),
                EncodeNeed::IfTraced,
            )?;
            driver
        }
        Workload::Encode { .. } => {
            // An encode workload opens no sequence: it serves the contiguous layout with nothing prepared
            // beyond its token rows.
            let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
            prepare_encode(
                &mut driver,
                &encode_shapes_of(&chosen),
                EncodeNeed::Required,
            )?;
            driver
        }
    };
    // Planning compiles each entry over recording devices; the real prepare adds the entries from those programs
    // and compiles none (POOT-1603), so the second phase is entry loading and weight upload alone.
    tracing::info!(
        planning_secs = planning.as_secs_f64(),
        prepare_secs = prepare_started.elapsed().as_secs_f64(),
        "engine startup phases"
    );
    verify_prepared(
        &footprint,
        &driver.live_device_bytes(),
        driver.live_host_staging(),
        &observe(&driver.observation()),
        &ledger,
    )
    .map_err(StartupError::Admission)?;
    Ok(Fitted {
        candidate: chosen,
        driver,
        planned,
        planned_host_staging_bytes: footprint.host_staging(),
        planning_weight_bytes_read,
        planning_kernels_resolved,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl EngineHealth {
        /// When the wait for a step that runs now began: what a row reads to see it restart.
        pub(crate) fn waiting_since_for_test(&self) -> Option<Instant> {
            *self.waiting_since()
        }

        /// The stall timeout the health was built with.
        pub(crate) fn stall_timeout_for_test(&self) -> Duration {
            self.stall_timeout
        }

        /// A health already `Serving`, for the routes that need an engine in the state they run in.
        pub(crate) fn serving_for_test(backend: &str, rows: usize, max_seq: usize) -> Self {
            Self::in_state(EngineState::Serving {
                backend: backend.to_string(),
                rows,
                max_seq,
            })
        }
    }
}
