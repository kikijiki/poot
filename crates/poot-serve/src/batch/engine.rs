//! The one serving loop: every iteration drains the job queue, releases cancelled requests, opens as
//! many waiting requests as the engine has rows and room for, steps the rows that have work and commits
//! what the step picked. It runs over [`ServeEngine`], the driver's serving surface, so the same loop
//! serves every backend and family the driver prepares, and a recording fake stands in for the driver in
//! the scheduling tests.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::{NonZeroU64, NonZeroUsize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use poot_llm::driver::error::{DriverError, FailureClass};
use poot_llm::driver::{
    AdapterRef, AdapterSet, AdapterSource, AdapterSpec, Admission, AdmittedKvLayout, Driver,
    EncodeRequest, Encoded, EntrySuffix, GenerationId, LoraIdx, ModelHandle, PoolShape,
    PrefixOutcome, Release, RowSpeculation, RowWork, SeqId, SeqRequest, Serving, ServingShapes,
    StepRow, Warm,
};
use poot_llm::{Sampler, TokenLogprob};
use poot_load::lora::LoraAdapter;
use poot_models::io::RequestInputs;
use poot_profile::TimingSnapshot;

use crate::batch::commit::{
    CommitError, SlotFate, commit_tokens, record_prefix_admission, record_prefix_outcome,
};
use crate::batch::schedule::schedule_prefill_admissions;
use crate::batch::slot::{Slot, reject_job};
use crate::engine_plan::{Death, EngineHealth};
use crate::metrics::Metrics;
use crate::types::{
    AccountedGenerationFailure, AdapterInfo, AdminError, AdminJob, AdminReply, AdminRequest,
    Completion, EncodeJob, EncodeReply, EncodeRow, EngineMsg, EngineView, Failure, FinishReason,
    GenEvent, Job, deliver_terminal,
};
use poot_text::TextError;

/// How long an idle loop waits for a job before it looks again.
const IDLE_POLL: Duration = Duration::from_millis(10);
/// The most encode and administration jobs one loop iteration runs before the step. Exclusive work runs
/// between steps, so a generation request waits at most this many jobs, plus the step in flight, however
/// many are queued; the rest run on the iterations after, each followed by a step.
pub(crate) const EXCLUSIVE_JOBS_PER_ITERATION: usize = 1;
/// The most often the executor's timing summary is published while the loop is stepping.
const TIMING_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);

/// Why an engine call failed. Its [`FailureClass`] says what the loop does: a [`FailureClass::Fault`] may
/// have left a step half applied or the device unusable, so the engine is not served from again; any other
/// class was refused before anything was applied, and only the requests the call names fail.
#[derive(Debug, thiserror::Error)]
pub(crate) enum EngineError {
    #[error(transparent)]
    Driver(#[from] DriverError),
    #[error("a step returned results that do not match its rows")]
    StepMismatch,
}

impl EngineError {
    pub(crate) fn class(&self) -> FailureClass {
        match self {
            EngineError::Driver(error) => error.class(),
            EngineError::StepMismatch => FailureClass::Fault,
        }
    }
}

/// The engine call the loop was making when it faulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EngineCall {
    Open,
    Step,
    Commit,
    Release,
    Encode,
}

impl std::fmt::Display for EngineCall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EngineCall::Open => "open a sequence",
            EngineCall::Step => "step",
            EngineCall::Commit => "commit",
            EngineCall::Release => "release",
            EngineCall::Encode => "encode",
        })
    }
}

/// The failure that ended the loop: the call, and why it failed.
#[derive(Debug, thiserror::Error)]
#[error("{call}: {cause}")]
pub(crate) struct EngineFault {
    pub(crate) call: EngineCall,
    pub(crate) cause: EngineError,
}

impl EngineFault {
    fn new(call: EngineCall, cause: EngineError) -> Self {
        Self { call, cause }
    }
}

/// What a sequence is asked to do in one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// Feed prompt tokens up to this position.
    Prefill { upto: usize },
    /// Feed the last committed token and pick the next.
    Decode,
    /// Chain `steps` decode steps on the device behind one host wait (at least two).
    Chain { steps: NonZeroUsize },
}

/// One row of a step: a sequence, its work and the sampler its pick goes through.
pub(crate) struct Row<'a, S> {
    pub(crate) seq: S,
    pub(crate) work: Work,
    pub(crate) sampler: &'a mut Sampler,
}

/// What a row produced: picks the caller has not committed yet.
#[derive(Debug)]
pub(crate) struct RowResult<S> {
    pub(crate) seq: S,
    /// Prompt tokens a prefill row consumed; zero for a decode row.
    pub(crate) consumed: usize,
    /// The picks: empty for a prefill row that has not reached the end of its prompt, else one or more.
    pub(crate) tokens: Vec<u32>,
    /// One record per token when the row's sampler records logprobs.
    pub(crate) logprobs: Vec<TokenLogprob>,
    /// What the driver's draft policy did for this row: the drafts it verified and kept, or why the row
    /// decoded one token. The loop counts it as reported.
    pub(crate) speculation: RowSpeculation,
}

/// The outcome of opening a sequence.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Opening<S> {
    /// `reused` leading prompt tokens are already resident.
    Opened { seq: S, reused: usize },
    /// The pool cannot hold the request now (`needed_blocks` more blocks), or every sequence slot is taken
    /// (`needed_blocks` is 0).
    NoRoom { needed_blocks: usize },
}

/// A request to open a sequence.
pub(crate) struct OpenRequest<'a> {
    pub(crate) prompt: &'a [u32],
    /// The most tokens that will be committed after the prompt: their KV blocks are reserved at open.
    pub(crate) max_new: usize,
    pub(crate) adapter: AdapterRef,
    /// The values a front end produced for the inputs the model declares (embedding rows standing in
    /// for prompt tokens, sectioned positions): the sequence matches and registers no prefix.
    pub(crate) inputs: &'a RequestInputs,
}

/// The driver's serving surface as the loop uses it, plus the text services a request needs.
///
/// Architectural cost note (R2-C3-010): one production impl ([`DriverEngine`]) and test doubles
/// (`RecordingEngine`, `Mismatch`) that exercise scheduling, cancellation, fault propagation, and
/// watchdog stall detection deterministically without a GPU. Every caller (`Scheduler<E>`, `run_engine<E>`,
/// `run_engine_thread<E>`, `commit_tokens<E>`) is statically monomorphized (zero `dyn` overhead).
pub(crate) trait ServeEngine {
    /// A sequence the engine has opened.
    type Seq: Copy + Eq + std::fmt::Debug;

    /// The most rows one step runs: the prepared capacity.
    fn rows(&self) -> usize;
    /// The positions a sequence may hold, prompt and generated tokens together.
    fn max_seq(&self) -> usize;
    /// The widest prefill piece one step feeds a row.
    fn widest_piece(&self) -> usize;
    /// Maximum chained decode steps prepared across all chainable heads and row counts (`None` when
    /// no chain is prepared or speculation owns decode steps).
    fn max_chain(&self) -> Option<NonZeroUsize> {
        None
    }
    /// The model's end-of-sequence tokens.
    fn eos(&self) -> &BTreeSet<u32>;
    /// The text of the generated tokens `tokens[gen_start..]` whole: the pieces [`Self::piece`] returns
    /// for them, joined.
    fn generated_text(&self, tokens: &[u32], gen_start: usize) -> Result<String, TextError>;
    /// The text the last token of `tokens` adds, `gen_start` being the first generated position.
    fn piece(&self, tokens: &[u32], gen_start: usize) -> Result<String, TextError>;
    fn open(&mut self, request: OpenRequest<'_>) -> Result<Opening<Self::Seq>, EngineError>;
    fn step(
        &mut self,
        rows: &mut [Row<'_, Self::Seq>],
    ) -> Result<Vec<RowResult<Self::Seq>>, EngineError>;
    /// Keep the first `kept` tokens of `seq`'s last result; the sampler sees those and no others.
    fn commit(
        &mut self,
        seq: Self::Seq,
        kept: usize,
        sampler: &mut Sampler,
    ) -> Result<(), EngineError>;
    fn release(&mut self, seq: Self::Seq, mode: Release) -> Result<PrefixOutcome, EngineError>;
    /// One `Encode` step over token rows. The loop calls it with no sequence open.
    fn encode(&mut self, rows: &[EncodeRow]) -> Result<Encoded, EngineError>;
    /// One LoRA administration operation. The loop calls it between steps, sequences open or not.
    fn admin(&mut self, request: AdminRequest) -> Result<AdminReply, AdminError>;
    /// `(free, total)` blocks of the paged KV pool.
    fn kv_blocks(&self) -> Option<(usize, usize)>;
    /// Device bytes the engine holds: its weights, KV pool and workspace.
    fn resident_bytes(&self) -> u64;
    /// Programs compiled so far: constant across steps once the prepared set is warm.
    fn compiles(&self) -> u64;
    /// The executor's timing snapshot, for an engine that runs on an executor. `None` publishes nothing.
    fn timing(&self) -> Option<TimingSnapshot> {
        None
    }

    /// Used over total blocks of the KV pool, 0 without one.
    fn kv_used_ratio(&self) -> f64 {
        match self.kv_blocks() {
            Some((free, total)) if total > 0 => (total - free.min(total)) as f64 / total as f64,
            _ => 0.0,
        }
    }
}

/// The adapters the engine has loaded and the generation that serves them together.
#[derive(Default)]
struct AdapterBook {
    /// Loaded adapters in index order: a request's index is its position here plus one.
    loaded: Vec<(String, LoraAdapter)>,
    /// The generation holding every loaded adapter, `None` when none is loaded.
    generation: Option<GenerationId>,
    /// Generations a newer one replaced that running requests still hold: dropped once they let go.
    retired: Vec<GenerationId>,
    /// The last source id issued: a reloaded set is never the one an old entry was built for.
    issued: u64,
}

impl AdapterBook {
    fn refs(&self) -> BTreeMap<String, AdapterRef> {
        let Some(generation) = self.generation else {
            return BTreeMap::new();
        };
        self.loaded
            .iter()
            .enumerate()
            .map(|(position, (name, _))| {
                let index = LoraIdx::new(position as u32 + 1).expect("one-based");
                (name.clone(), AdapterRef::Adapter { generation, index })
            })
            .collect()
    }

    fn infos(&self) -> Vec<AdapterInfo> {
        self.loaded
            .iter()
            .enumerate()
            .map(|(position, (name, _))| AdapterInfo {
                name: name.clone(),
                index: position as u32 + 1,
            })
            .collect()
    }
}

/// A prepared [`Driver`] and the loaded model it serves.
pub(crate) struct DriverEngine {
    driver: Driver<Serving>,
    handle: Arc<ModelHandle>,
    view: EngineView,
    adapters: AdapterBook,
}

impl DriverEngine {
    /// `health` hears from every entry the driver adds while it serves: one administration call
    /// prepares many, so the stall timeout bounds each entry (plus reading and stacking an adapter
    /// before the first) and not the whole call.
    pub(crate) fn new(
        mut driver: Driver<Serving>,
        handle: Arc<ModelHandle>,
        view: EngineView,
        health: &EngineHealth,
    ) -> Self {
        let progress = health.clone();
        driver.observe_prepared_entries(move || progress.progressed());
        Self {
            driver,
            handle,
            view,
            adapters: AdapterBook::default(),
        }
    }

    /// Log what a width split handed between its two devices while it served; nothing for any other
    /// placement.
    pub(crate) fn log_handoffs(&self) {
        if self.driver.residency_report().is_none() {
            return;
        }
        let stats = self.driver.handoff_stats();
        tracing::info!(
            runs = stats.runs,
            rows = stats.rows,
            blocks = stats.blocks,
            bytes = stats.bytes,
            "width split handoffs"
        );
    }

    fn caps(&self) -> &poot_llm::driver::DriverCaps {
        self.driver
            .caps()
            .expect("an engine is built over a prepared driver")
    }

    /// Publish what the driver serves now for the connection threads to read.
    fn publish(&self) {
        self.view.publish(self.caps().clone(), self.adapters.refs());
    }

    /// The driver's admitted shapes again, naming `generation`: the layout, row counts and heads the
    /// caps report, so entries for a new adapter set exist beside the ones already prepared.
    fn prepare_adapters(&mut self, generation: GenerationId) -> Result<(), DriverError> {
        let caps = self.caps().clone();
        let layout = match (caps.kv, NonZeroUsize::new(caps.kv_blocks)) {
            (poot_models::model::KvLayout::Paged { .. }, Some(blocks)) => {
                AdmittedKvLayout::Paged(PoolShape {
                    blocks,
                    max_seqs: caps.rows,
                })
            }
            _ => AdmittedKvLayout::Contiguous,
        };
        let mut heads: Vec<EntrySuffix> = caps
            .heads
            .suffix
            .iter()
            .map(|&rule| EntrySuffix::Sample(rule))
            .collect();
        if caps.heads.with_logits {
            heads.push(EntrySuffix::Logits);
        }
        self.driver.extend(&ServingShapes {
            layout,
            rows: &caps.row_counts,
            heads: &heads,
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[generation],
            chain: caps.chain,
        })?;
        Ok(())
    }

    /// Drop the retired generations no running request holds any more.
    fn reap_retired(&mut self) {
        let retired = std::mem::take(&mut self.adapters.retired);
        for generation in retired {
            if self.driver.unload_adapter_set(generation).is_err() {
                self.adapters.retired.push(generation);
            }
        }
    }

    /// Replace the loaded set with `loaded`: capture it as one new generation, prepare its entries and
    /// publish it, then drop the generation it replaces (or retire it while requests hold it).
    fn install(&mut self, loaded: Vec<(String, LoraAdapter)>) -> Result<(), AdminError> {
        let refuse = |error: DriverError| AdminError::Driver(Arc::new(error));
        let previous = self.adapters.generation;
        let new = if loaded.is_empty() {
            None
        } else {
            self.adapters.issued += 1;
            let set = AdapterSet::new(
                loaded
                    .iter()
                    .map(|(name, adapter)| AdapterSpec {
                        name: name.clone(),
                        shape: vec![adapter.config.r],
                    })
                    .collect(),
                AdapterSource(
                    NonZeroU64::new(self.adapters.issued).expect("the counter starts at one"),
                ),
            );
            let stacks: Vec<LoraAdapter> = loaded.iter().map(|(_, a)| a.clone()).collect();
            let generation = self
                .driver
                .capture_adapter_set(set, &stacks)
                .map_err(refuse)?;
            if let Err(error) = self.prepare_adapters(generation) {
                // Nothing serves the generation: drop it so a refused load leaves the engine as it was.
                // An unload that fails is retried by `reap_retired`, like any generation that outlives its set.
                if let Err(unload) = self.driver.unload_adapter_set(generation) {
                    tracing::warn!(%unload, "unload of a refused adapter generation failed; retrying");
                    self.adapters.retired.push(generation);
                }
                return Err(refuse(error));
            }
            Some(generation)
        };
        if let Some(old) = previous
            && let Err(error) = self.driver.unload_adapter_set(old)
        {
            if new.is_none() {
                // Nothing replaces it and a running request holds it: the unload did not happen.
                return Err(AdminError::Busy(Arc::new(error)));
            }
            self.adapters.retired.push(old);
        }
        self.adapters.loaded = loaded;
        self.adapters.generation = new;
        self.publish();
        Ok(())
    }
}

impl ServeEngine for DriverEngine {
    type Seq = SeqId;

    fn rows(&self) -> usize {
        self.caps().rows.get()
    }

    fn max_seq(&self) -> usize {
        self.caps().max_seq.get()
    }

    fn widest_piece(&self) -> usize {
        self.caps()
            .widths
            .iter()
            .map(|w| w.get())
            .max()
            .unwrap_or(1)
    }

    fn max_chain(&self) -> Option<NonZeroUsize> {
        self.caps()
            .chain
            .filter(|_| self.caps().speculation.is_none())
    }

    fn eos(&self) -> &BTreeSet<u32> {
        &self.handle.config().eos
    }

    fn generated_text(&self, tokens: &[u32], gen_start: usize) -> Result<String, TextError> {
        self.handle.text().generated_text(tokens, gen_start)
    }

    fn piece(&self, tokens: &[u32], gen_start: usize) -> Result<String, TextError> {
        self.handle.text().stream_piece(tokens, gen_start)
    }

    fn open(&mut self, request: OpenRequest<'_>) -> Result<Opening<SeqId>, EngineError> {
        let OpenRequest {
            prompt,
            max_new,
            adapter,
            inputs,
        } = request;
        let admission = self
            .driver
            .open(SeqRequest::new(prompt, max_new, adapter).with_inputs(inputs.clone()))?;
        Ok(match admission {
            Admission::Opened { seq, reused } => Opening::Opened { seq, reused },
            Admission::NoRoom { needed_blocks } => Opening::NoRoom { needed_blocks },
        })
    }

    fn step(&mut self, rows: &mut [Row<'_, SeqId>]) -> Result<Vec<RowResult<SeqId>>, EngineError> {
        let mut driver_rows: Vec<StepRow<'_>> = rows
            .iter_mut()
            .map(|row| StepRow {
                seq: row.seq,
                work: match row.work {
                    Work::Prefill { upto } => RowWork::Prefill { upto },
                    Work::Decode => RowWork::Decode { ahead: &[] },
                    Work::Chain { steps } => RowWork::Chain { steps },
                },
                sampler: &mut *row.sampler,
            })
            .collect();
        Ok(self
            .driver
            .step(&mut driver_rows)?
            .into_iter()
            .map(|result| RowResult {
                seq: result.seq,
                consumed: result.consumed,
                tokens: result.tokens,
                logprobs: result.logprobs,
                speculation: result.speculation,
            })
            .collect())
    }

    fn commit(
        &mut self,
        seq: SeqId,
        kept: usize,
        sampler: &mut Sampler,
    ) -> Result<(), EngineError> {
        Ok(self.driver.commit(seq, kept, sampler)?)
    }

    fn release(&mut self, seq: SeqId, mode: Release) -> Result<PrefixOutcome, EngineError> {
        Ok(self.driver.release(seq, mode)?)
    }

    fn encode(&mut self, rows: &[EncodeRow]) -> Result<Encoded, EngineError> {
        let inputs: Vec<RequestInputs> = rows
            .iter()
            .map(|row| poot_llm::encoders::segment_inputs(&row.types))
            .collect();
        let rows: Vec<poot_llm::driver::EncodeRow<'_>> = rows
            .iter()
            .zip(&inputs)
            .map(|(row, inputs)| poot_llm::driver::EncodeRow {
                tokens: Some(&row.ids),
                inputs,
            })
            .collect();
        Ok(self.driver.encode(&EncodeRequest { rows: &rows })?)
    }

    fn admin(&mut self, request: AdminRequest) -> Result<AdminReply, AdminError> {
        self.reap_retired();
        match request {
            AdminRequest::List => Ok(AdminReply::Adapters(self.adapters.infos())),
            AdminRequest::Load { .. } if self.caps().row_counts.is_empty() => {
                Err(AdminError::EncoderModel)
            }
            AdminRequest::Load { name, path } => {
                if self
                    .adapters
                    .loaded
                    .iter()
                    .any(|(loaded, _)| *loaded == name)
                {
                    return Err(AdminError::AlreadyLoaded { adapter: name });
                }
                let adapter = LoraAdapter::load(&path).map_err(|error| AdminError::Load {
                    path: path.clone(),
                    load: Arc::new(error),
                })?;
                let mut loaded = self.adapters.loaded.clone();
                loaded.push((name.clone(), adapter));
                self.install(loaded)?;
                let index = self.adapters.loaded.len() as u32;
                Ok(AdminReply::Loaded(AdapterInfo { name, index }))
            }
            AdminRequest::Unload { name } => {
                let Some(position) = self
                    .adapters
                    .loaded
                    .iter()
                    .position(|(loaded, _)| *loaded == name)
                else {
                    return Err(AdminError::NotFound { adapter: name });
                };
                let mut loaded = self.adapters.loaded.clone();
                loaded.remove(position);
                self.install(loaded)?;
                Ok(AdminReply::Unloaded(AdapterInfo {
                    name,
                    index: position as u32 + 1,
                }))
            }
        }
    }

    fn kv_blocks(&self) -> Option<(usize, usize)> {
        let free = self.driver.free_blocks()?;
        Some((free, self.caps().kv_blocks))
    }

    fn resident_bytes(&self) -> u64 {
        self.driver
            .live_role_bytes()
            .iter()
            .map(|&(_, bytes)| bytes)
            .sum()
    }

    fn compiles(&self) -> u64 {
        self.driver.stats().compiles
    }

    fn timing(&self) -> Option<TimingSnapshot> {
        Some(self.driver.executor_stats().timing)
    }
}

/// Why [`run_engine`] returned.
#[derive(Debug)]
pub(crate) enum Exit {
    /// Every sender is gone and every request finished.
    Shutdown,
    /// The engine's state cannot be trusted any more. Every request was failed; nothing was released.
    Fault(Arc<EngineFault>),
}

/// The loop's state: the requests that hold an engine sequence and those waiting for one, and the
/// encode and administration jobs that need the engine to themselves.
struct Scheduler<'a, E: ServeEngine> {
    engine: &'a mut E,
    metrics: &'a Metrics,
    /// Told when the loop has work and each time it completes a step, which is how `/health` sees a
    /// loop that stopped.
    health: &'a EngineHealth,
    rx: &'a Receiver<EngineMsg>,
    slots: Vec<Slot<E::Seq>>,
    waiting: VecDeque<Job>,
    encodes: VecDeque<EncodeJob>,
    admins: VecDeque<AdminJob>,
    closed: bool,
    /// The last exclusive job run was an encode: the next one prefers an administration job.
    last_was_encode: bool,
    /// Steps ran since the executor's timing was last published.
    timing_dirty: bool,
    /// When the executor's timing was last published.
    timing_published: Option<Instant>,
}

/// Serve `rx` over `engine` until every sender is gone and the work is done, or the engine faults.
pub(crate) fn run_engine<E: ServeEngine>(
    engine: &mut E,
    rx: &Receiver<EngineMsg>,
    metrics: &Metrics,
    health: &EngineHealth,
) -> Exit {
    let mut scheduler = Scheduler {
        engine,
        metrics,
        health,
        rx,
        slots: Vec::new(),
        waiting: VecDeque::new(),
        encodes: VecDeque::new(),
        admins: VecDeque::new(),
        closed: false,
        last_was_encode: false,
        timing_dirty: false,
        timing_published: None,
    };
    match scheduler.run() {
        Ok(()) => Exit::Shutdown,
        Err(fault) => {
            let fault = Arc::new(fault);
            scheduler.fail_everything(&fault);
            Exit::Fault(fault)
        }
    }
}

impl<E: ServeEngine> Scheduler<'_, E> {
    fn run(&mut self) -> Result<(), EngineFault> {
        // What the prepared engine already holds, before any request.
        self.refresh_gauges();
        loop {
            if self.idle() {
                self.health.idle();
            }
            self.intake();
            if self.closed && self.idle() {
                return Ok(());
            }
            if !self.idle() {
                self.health.work_pending();
            }
            self.release_cancelled()?;
            self.run_exclusive()?;
            // An encode job needs the engine empty (its cache would alias an open sequence's), so
            // nothing new opens while one waits. An administration job does not: it ran between steps.
            if self.encodes.is_empty() {
                self.admit()?;
            }
            if self.slots.is_empty() {
                // Idle: whatever the last steps measured is published before the loop blocks.
                self.publish_timing(true);
                continue;
            }
            self.step()?;
        }
    }

    /// No request is running, waiting or queued.
    fn idle(&self) -> bool {
        self.slots.is_empty()
            && self.waiting.is_empty()
            && self.encodes.is_empty()
            && self.admins.is_empty()
    }

    /// Move queued messages into their queues without blocking; block only when there is nothing else
    /// to do.
    fn intake(&mut self) {
        if self.idle() {
            match self.rx.recv_timeout(IDLE_POLL) {
                Ok(msg) => self.accept(msg),
                Err(RecvTimeoutError::Timeout) => return,
                Err(RecvTimeoutError::Disconnected) => {
                    self.closed = true;
                    return;
                }
            }
        }
        loop {
            match self.rx.try_recv() {
                Ok(msg) => self.accept(msg),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.closed = true;
                    return;
                }
            }
        }
    }

    fn accept(&mut self, msg: EngineMsg) {
        match msg {
            EngineMsg::Generate(job) => self.waiting.push_back(*job),
            EngineMsg::Encode(job) => self.encodes.push_back(job),
            EngineMsg::Admin(job) => self.admins.push_back(job),
        }
    }

    fn count_cancelled(&self) {
        self.metrics
            .requests_cancelled
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Release every request whose client stopped waiting, and drop waiting ones before they open.
    fn release_cancelled(&mut self) -> Result<(), EngineFault> {
        let before = self.waiting.len();
        self.waiting
            .retain(|job| !job.cancel.load(Ordering::SeqCst));
        for _ in self.waiting.len()..before {
            self.count_cancelled();
        }
        self.fail_overdue();
        let before = self.encodes.len();
        self.encodes
            .retain(|job| !job.cancel.load(Ordering::SeqCst));
        for _ in self.encodes.len()..before {
            self.count_cancelled();
        }
        while let Some(index) = self.slots.iter().position(Slot::cancelled) {
            let slot = self.slots.remove(index);
            self.finish(slot, SlotFate::Cancelled)?;
        }
        Ok(())
    }

    /// Fail the waiting requests the engine has not opened by their `start_by`, as unavailable: a request
    /// does not queue without bound behind a long-running one. Every expired job leaves `poot_queue_depth`
    /// before the first failure event is sent, so a multi-choice caller woken by choice 0 never observes
    /// sibling expired choices still queued.
    fn fail_overdue(&mut self) {
        let now = Instant::now();
        let (mut overdue, waiting): (VecDeque<Job>, VecDeque<Job>) =
            std::mem::take(&mut self.waiting)
                .into_iter()
                .partition(|job| now >= job.start_by);
        self.waiting = waiting;
        for job in &mut overdue {
            job.leave_queue();
        }
        for job in overdue {
            let waited_secs = job.submitted.elapsed().as_secs();
            reject_job(job, self.metrics, Failure::NotStarted { waited_secs });
        }
    }

    /// Run at most [`EXCLUSIVE_JOBS_PER_ITERATION`] queued jobs that need the engine to themselves, between
    /// steps. An encode step shares the cache of an open sequence, so it runs once none is open; an
    /// administration job runs whatever is open: the driver keeps a generation a running request holds
    /// until the request lets go.
    fn run_exclusive(&mut self) -> Result<(), EngineFault> {
        for _ in 0..EXCLUSIVE_JOBS_PER_ITERATION {
            let encode_ready = self.slots.is_empty() && !self.encodes.is_empty();
            let admin_ready = !self.admins.is_empty();
            // The two classes alternate when both wait, so a steady stream of one never starves the other.
            if encode_ready && !(admin_ready && self.last_was_encode) {
                let job = self.encodes.pop_front().expect("checked non-empty");
                self.last_was_encode = true;
                self.encode(job)?;
            } else if admin_ready {
                let job = self.admins.pop_front().expect("checked non-empty");
                self.last_was_encode = false;
                let outcome = self.engine.admin(job.request);
                self.health.progressed();
                // A loaded or unloaded adapter changes what the engine holds and has compiled.
                self.refresh_gauges();
                let _ = job.reply.send(outcome);
            } else {
                break;
            }
        }
        Ok(())
    }

    fn encode(&mut self, job: EncodeJob) -> Result<(), EngineFault> {
        let EncodeJob {
            rows,
            reply,
            cancel,
        } = job;
        let result = self.engine.encode(&rows);
        self.health.progressed();
        match result {
            Ok(encoded) => {
                self.stepped();
                deliver_terminal::<EncodeReply>(self.metrics, &reply, Ok(encoded));
                Ok(())
            }
            Err(error) if error.class() != FailureClass::Fault => {
                let failure =
                    AccountedGenerationFailure::new(self.metrics, Failure::refused(error));
                let _ = reply.send(Err(failure));
                Ok(())
            }
            Err(error) => {
                // The job goes back to the queue's head, so the fault fails it with the same cause as
                // every other request.
                self.encodes.push_front(EncodeJob {
                    rows,
                    reply,
                    cancel,
                });
                Err(EngineFault::new(EngineCall::Encode, error))
            }
        }
    }

    /// Open waiting requests, oldest first, while a row and KV room remain.
    ///
    /// Known limit: the queue is strictly first-in-first-out. A request at the front that finds no KV room
    /// waits for a running one to finish and blocks the smaller requests behind it, which could have opened.
    fn admit(&mut self) -> Result<(), EngineFault> {
        let max_seq = self.engine.max_seq();
        while self.slots.len() < self.engine.rows() {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let prompt_len = front.prompt.tokens().len();
            if prompt_len == 0 || prompt_len >= max_seq {
                let job = self.waiting.pop_front().expect("peeked above");
                let failure = Failure::PromptTooLong {
                    prompt: prompt_len,
                    max_seq,
                };
                reject_job(job, self.metrics, failure);
                continue;
            }
            // The KV cap shortens the generation, as `max_tokens` past the window always has.
            let max_new = front.max_new.min(max_seq - prompt_len);
            if max_new == 0 {
                let mut job = self.waiting.pop_front().expect("peeked above");
                job.leave_queue();
                let completion = Completion {
                    prompt_tokens: prompt_len,
                    tokens: Vec::new(),
                    text: String::new(),
                    logprobs: Vec::new(),
                    finish: FinishReason::Length,
                };
                GenEvent::deliver_done(self.metrics, &job.reply, completion);
                continue;
            }
            let request = OpenRequest {
                prompt: front.prompt.tokens(),
                max_new,
                adapter: front.lora_adapter,
                inputs: &front.prompt.inputs,
            };
            match self.engine.open(request) {
                Ok(Opening::Opened { seq, reused }) => {
                    let mut job = self.waiting.pop_front().expect("peeked above");
                    job.leave_queue();
                    self.metrics
                        .queue_wait
                        .observe(job.submitted.elapsed().as_secs_f64() * 1000.0);
                    record_prefix_admission(&self.metrics.cache, prompt_len, reused);
                    self.slots.push(Slot::new(seq, job, reused, max_new));
                }
                Ok(Opening::NoRoom { needed_blocks }) => {
                    if !self.slots.is_empty() {
                        // A running request frees its blocks when it ends: wait.
                        break;
                    }
                    // `open` may have evicted unreferenced cached prefixes before answering `NoRoom`.
                    self.refresh_gauges();
                    let job = self.waiting.pop_front().expect("peeked above");
                    reject_job(
                        job,
                        self.metrics,
                        Failure::KvPoolExhausted { needed_blocks },
                    );
                }
                Err(error) if error.class() != FailureClass::Fault => {
                    let job = self.waiting.pop_front().expect("peeked above");
                    reject_job(job, self.metrics, Failure::refused(error));
                }
                Err(error) => return Err(EngineFault::new(EngineCall::Open, error)),
            }
        }
        Ok(())
    }

    /// The chained decode depth for `order`, when chaining is prepared, every scheduled row is
    /// decoding with a chainable sampling head (no guided mask and no logprobs), and every row has
    /// at least two tokens left before `max_new`. Returns `None` otherwise so the step runs plain
    /// `Work::Prefill` / `Work::Decode`.
    fn chain_steps(&self, order: &[usize]) -> Option<NonZeroUsize> {
        let max_chain = self.engine.max_chain()?.get();
        if max_chain < 2 || order.is_empty() {
            return None;
        }
        let mut depth = max_chain;
        for &index in order {
            let slot = &self.slots[index];
            // A row that is not prefilling has always committed one pick: the prefill piece that ends
            // the prompt picks a token, and a prefix-cache hit still leaves one prompt token to run
            // (`BlockTable::match_prefix_for` never skips the whole prompt). `generated == 0` is defense
            // against that invariant breaking, not a reachable case.
            if slot.prefilling()
                || slot.generated == 0
                || slot.sampler.adjustment() == poot_blocks::sampling::Adjust::Guided
                || slot.sampler.logprob_count().is_some()
            {
                return None;
            }
            depth = depth.min(slot.max_new.saturating_sub(slot.generated));
            if depth < 2 {
                return None;
            }
        }
        NonZeroUsize::new(depth)
    }

    /// One step over the rows that have work, then the commit of what it picked.
    fn step(&mut self) -> Result<(), EngineFault> {
        let widest = self.engine.widest_piece();
        let decoding = self.slots.iter().filter(|s| !s.prefilling()).count();
        let pending: Vec<(usize, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.prefilling())
            .map(|(index, slot)| (index, (slot.prompt_len - slot.prefilled).min(widest)))
            .collect();
        let prefill = schedule_prefill_admissions(&pending, decoding, widest + self.engine.rows());
        let order: Vec<usize> = (0..self.slots.len())
            .filter(|index| !self.slots[*index].prefilling() || prefill.contains(index))
            .collect();
        let chain = self.chain_steps(&order);
        let results = {
            let mut rows: Vec<Row<'_, E::Seq>> = self
                .slots
                .iter_mut()
                .enumerate()
                .filter(|(index, _)| order.contains(index))
                .map(|(_, slot)| Row {
                    seq: slot.seq,
                    work: if let Some(steps) = chain {
                        Work::Chain { steps }
                    } else if slot.prefilling() {
                        Work::Prefill {
                            upto: slot.prompt_len,
                        }
                    } else {
                        Work::Decode
                    },
                    sampler: &mut slot.sampler,
                })
                .collect();
            self.engine.step(&mut rows)
        };
        self.health.progressed();
        let results = match results {
            Ok(results) => results,
            Err(error) if error.class() != FailureClass::Fault => {
                return self.fail_rows(&order, Failure::refused(error));
            }
            Err(error) => return Err(EngineFault::new(EngineCall::Step, error)),
        };
        let matches_rows = results.len() == order.len()
            && results
                .iter()
                .zip(&order)
                .all(|(result, &index)| result.seq == self.slots[index].seq);
        if !matches_rows {
            return Err(EngineFault::new(
                EngineCall::Step,
                EngineError::StepMismatch,
            ));
        }
        self.metrics
            .batch_size
            .store(self.slots.len() as u64, Ordering::Relaxed);
        let mut fates = Vec::new();
        for (result, &index) in results.iter().zip(&order) {
            let slot = &mut self.slots[index];
            slot.prefilled += result.consumed;
            self.metrics.speculative.record(result.speculation);
            self.metrics
                .prompt_tokens
                .fetch_add(result.consumed as u64, Ordering::Relaxed);
            let fate = if result.tokens.is_empty() {
                SlotFate::Continue
            } else {
                match commit_tokens(self.engine, self.metrics, slot, result) {
                    Ok(fate) => fate,
                    Err(CommitError::Engine(error)) if error.class() == FailureClass::Fault => {
                        return Err(EngineFault::new(EngineCall::Commit, error));
                    }
                    Err(CommitError::Engine(error)) => {
                        fates.push((index, Err(Failure::refused(error))));
                        continue;
                    }
                    Err(CommitError::Detokenize(error)) => {
                        fates.push((index, Err(Failure::Detokenize(Arc::new(error)))));
                        continue;
                    }
                }
            };
            if fate != SlotFate::Continue {
                fates.push((index, Ok(fate)));
            }
        }
        // Remove from the back so earlier indices stay valid.
        for (index, fate) in fates.into_iter().rev() {
            let slot = self.slots.remove(index);
            match fate {
                Ok(fate) => self.finish(slot, fate)?,
                Err(failure) => self.fail_slot(slot, failure)?,
            }
        }
        self.stepped();
        Ok(())
    }

    /// Fail the requests of a refused step; the engine is as it was, so it keeps serving the rest.
    fn fail_rows(&mut self, order: &[usize], failure: Failure) -> Result<(), EngineFault> {
        for &index in order.iter().rev() {
            let slot = self.slots.remove(index);
            self.fail_slot(slot, failure.clone())?;
        }
        Ok(())
    }

    /// End `slot` the way `fate` decided. A finished or cancelled request registers its filled prompt
    /// prefix; the terminal event goes out after the engine took the sequence back.
    fn finish(&mut self, slot: Slot<E::Seq>, fate: SlotFate) -> Result<(), EngineFault> {
        let outcome = match self.engine.release(slot.seq, Release::Finished) {
            Ok(outcome) => outcome,
            Err(error) => {
                // The fault fails this request with the rest: the client hears it, not a closed channel.
                self.slots.push(slot);
                return Err(EngineFault::new(EngineCall::Release, error));
            }
        };
        record_prefix_outcome(&self.metrics.cache, outcome);
        // Its row and blocks are back, between steps too: published before the client hears.
        self.refresh_gauges();
        tracing::debug!(generated = slot.generated, ?fate, ?outcome, "request done");
        match fate {
            SlotFate::Finished { reason } => {
                let (reply, completion) = slot.into_completion(reason);
                GenEvent::deliver_done(self.metrics, &reply, completion);
            }
            SlotFate::Cancelled => self.count_cancelled(),
            SlotFate::Continue => unreachable!("a continuing request is not finished"),
        }
        Ok(())
    }

    /// End `slot` with a failure. Its sequence did not run to an end, so it registers no prefix.
    fn fail_slot(&mut self, slot: Slot<E::Seq>, failure: Failure) -> Result<(), EngineFault> {
        let released = self.engine.release(slot.seq, Release::Preempted);
        // A refused step ends here with no completed step to publish what it gave back; a failed
        // release faults the loop, so no sequence holds a running slot once this event goes out.
        if released.is_ok() {
            self.refresh_gauges();
        } else {
            self.metrics.batch_size.store(0, Ordering::Relaxed);
        }
        // The client hears why its request failed even when the release failed too.
        let _ = slot.reply.send(GenEvent::failed(self.metrics, failure));
        released
            .map(drop)
            .map_err(|error| EngineFault::new(EngineCall::Release, error))
    }

    fn refresh_gauges(&mut self) {
        let cache = &self.metrics.cache;
        if let Some((free, total)) = self.engine.kv_blocks() {
            cache
                .kv_used_blocks
                .store((total - free.min(total)) as u64, Ordering::Relaxed);
        }
        cache
            .gpu_vram_used_bytes
            .store(self.engine.resident_bytes(), Ordering::Relaxed);
        cache
            .engine_compiles
            .store(self.engine.compiles(), Ordering::Relaxed);
        self.metrics
            .batch_size
            .store(self.slots.len() as u64, Ordering::Relaxed);
    }

    /// After a step of either kind: the gauges, and the executor's timing now has more to publish.
    fn stepped(&mut self) {
        self.refresh_gauges();
        self.timing_dirty = true;
        self.publish_timing(false);
    }

    /// Publish the executor's timing summary when steps ran since the last publish: at most once per
    /// [`TIMING_PUBLISH_INTERVAL`] while stepping, and always (`force`) once the loop goes idle. The
    /// summary is fixed-size, so a metrics reader that never comes retains nothing.
    fn publish_timing(&mut self, force: bool) {
        if !self.timing_dirty {
            return;
        }
        let due = self
            .timing_published
            .is_none_or(|at| at.elapsed() >= TIMING_PUBLISH_INTERVAL);
        if !(force || due) {
            return;
        }
        if let Some(snapshot) = self.engine.timing() {
            self.metrics.timing.publish(&snapshot);
        }
        self.timing_dirty = false;
        self.timing_published = Some(Instant::now());
    }

    /// The engine faulted: every request fails with the reason and nothing is released, because the
    /// device may still own the buffers a release would hand back. Unread channel messages are drained
    /// and every waiting job leaves `poot_queue_depth` before any failure event is sent, so a caller
    /// woken by choice 0 never observes doomed sibling jobs still queued.
    fn fail_everything(&mut self, fault: &Arc<EngineFault>) {
        let failure = Failure::Faulted(fault.clone());
        while let Ok(msg) = self.rx.try_recv() {
            self.accept(msg);
        }
        for job in &mut self.waiting {
            job.leave_queue();
        }
        let slots = std::mem::take(&mut self.slots);
        self.refresh_gauges();
        for slot in slots {
            let _ = slot
                .reply
                .send(GenEvent::failed(self.metrics, failure.clone()));
        }
        for job in std::mem::take(&mut self.waiting) {
            reject_job(job, self.metrics, failure.clone());
        }
        for job in std::mem::take(&mut self.encodes) {
            let failure = AccountedGenerationFailure::new(self.metrics, failure.clone());
            let _ = job.reply.send(Err(failure));
        }
        for job in std::mem::take(&mut self.admins) {
            let _ = job.reply.send(Err(AdminError::Faulted(fault.clone())));
        }
    }
}

/// Publishes the engine's death when the engine thread ends for any reason other than a clean shutdown.
/// The thread's last act: a guard that never ran leaves `/health` claiming a dead engine serves.
struct DeathGuard {
    health: EngineHealth,
    death: Option<Death>,
}

impl Drop for DeathGuard {
    fn drop(&mut self) {
        if let Some(death) = self.death.take() {
            self.health.die(death);
        }
    }
}

pub(crate) fn panic_reason(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|reason| (*reason).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "the engine thread panicked".to_string())
}

/// The engine thread's body: run the loop and publish how it ended. The engine is returned, not
/// dropped, so the caller decides when its device buffers go: after a fault they stay owned until the
/// process shuts down.
pub(crate) fn run_engine_thread<E: ServeEngine>(
    mut engine: E,
    rx: Receiver<EngineMsg>,
    metrics: &Metrics,
    health: &EngineHealth,
) -> E {
    let mut guard = DeathGuard {
        health: health.clone(),
        death: None,
    };
    match catch_unwind(AssertUnwindSafe(|| {
        run_engine(&mut engine, &rx, metrics, health)
    })) {
        Ok(Exit::Shutdown) => {}
        Ok(Exit::Fault(fault)) => {
            tracing::error!(%fault, "engine fault");
            // `/health` reports the text of the death; the requests carry the typed fault.
            guard.death = Some(Death::Fault(fault.to_string()));
        }
        Err(payload) => {
            metrics.batch_size.store(0, Ordering::Relaxed);
            let reason = panic_reason(payload.as_ref());
            tracing::error!(reason, "engine thread panicked");
            guard.death = Some(Death::Panicked(reason));
        }
    }
    drop(guard);
    engine
}

#[cfg(test)]
mod test_only {
    use super::DriverEngine;

    impl DriverEngine {
        pub(crate) fn chains(&self) -> u64 {
            self.driver.stats().chains
        }

        pub(crate) fn waits(&self) -> u64 {
            self.driver.executor_stats().waits
        }
    }
}
