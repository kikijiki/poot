//! Shared job, event, and engine-view types used across the server modules.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SendError, Sender};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use poot_llm::driver::error::{DriverError, FailureClass};
use poot_llm::driver::identity::RunIdentity;
use poot_llm::driver::{AdapterRef, DriverCaps, Encoded, ModelHandle};
use poot_llm::encoders::Pooling;
use poot_llm::{Sampler, TokenLogprob};
use poot_models::io::RequestInputs;
use poot_text::TextError;

use crate::batch::engine::{EngineError, EngineFault};
use crate::metrics::{Metrics, QueueTicket};
use crate::vision::ImageClient;

/// Global shutdown flag: set by the SIGINT/SIGTERM handler so the accept loop exits cleanly.
pub(crate) static SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// The prompt of a generation job, tokenized on the connection thread: its token ids and the values a
/// front end produced for the inputs its model declares (an image's embedding rows at the prompt's
/// placeholders, sectioned positions). A prompt that carries inputs is opened with them and no prefix
/// is matched or registered for it.
#[derive(Clone)]
pub(crate) struct PromptInput {
    pub(crate) tokens: Vec<u32>,
    pub(crate) inputs: RequestInputs,
}

impl PromptInput {
    /// A text prompt: token ids and no inputs.
    pub(crate) fn text(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            inputs: RequestInputs::none(),
        }
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// A generation job submitted to the engine: the spec plus a reply channel the engine streams events back on.
pub(crate) struct Job {
    pub(crate) prompt: PromptInput,
    pub(crate) max_new: usize,
    pub(crate) sampler: Sampler,
    /// stop sequences: the loop ends a request as soon as its generated text contains one, and the text
    /// it returns stops before the match.
    pub(crate) stop: Vec<String>,
    /// The request asked to ignore the model's end-of-sequence tokens (vLLM's `ignore_eos`): the request
    /// ends only at `max_new`, an end-of-sequence token is an ordinary generated token, and the request
    /// carries no stop string (the HTTP layer refuses one).
    pub(crate) ignore_eos: bool,
    /// stream token pieces as generated (SSE) vs only the final completion.
    pub(crate) stream: bool,
    pub(crate) reply: ChoiceReply,
    /// Enqueue time, for the queue-wait histogram (`now - submitted` at admit).
    pub(crate) submitted: Instant,
    /// The instant by which the engine must have opened the request; a job still waiting then is failed
    /// as unavailable (503) instead of queueing without bound.
    pub(crate) start_by: Instant,
    /// This request's adapter selection, resolved by the HTTP layer before enqueueing: the base weights
    /// or a captured adapter set's row. [`AdapterRef::Base`] means "no adapter".
    pub(crate) lora_adapter: AdapterRef,
    /// Set by the submitting connection when it stops waiting (its [`crate::lifecycle::JobGuard`] drops):
    /// the client disconnected or the drain expired. The engine releases the request at its next step
    /// boundary, streaming or not.
    pub(crate) cancel: Arc<AtomicBool>,
    /// Holds this job's [`QueueTicket`] from [`crate::lifecycle::submit`] until the engine opens a
    /// decode slot for it, rejects it, or drops it. `None` once [`Self::leave_queue`] has lowered
    /// `poot_queue_depth` (or in unit tests that build a standalone `Job` outside `submit`).
    pub(crate) queued: Option<QueueTicket>,
}

impl Job {
    /// Lower `poot_queue_depth` for this job before opening its slot or delivering its terminal event.
    /// Idempotent; dropping `Job` while still queued lowers the gauge through [`QueueTicket`]'s `Drop`.
    pub(crate) fn leave_queue(&mut self) {
        drop(self.queued.take());
    }
}

/// One token row of an encode job: its ids and each id's segment (empty for all zero).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncodeRow {
    pub(crate) ids: Vec<u32>,
    pub(crate) types: Vec<u32>,
}

/// An encode job: token rows run through one `Encode` step on the engine thread (embeddings, rerank).
/// Carries no [`QueueTicket`]: encode work never acquires a decode slot, runs one-shot synchronously
/// when polled, and is accounted in `poot_inflight_requests` and `poot_requests_total`.
pub(crate) struct EncodeJob {
    pub(crate) rows: Vec<EncodeRow>,
    pub(crate) reply: ReplySender<EncodeReply>,
    pub(crate) cancel: Arc<AtomicBool>,
}

/// What an encode job answers: the hidden states or scores, or the failure of the step.
pub(crate) type EncodeReply = Result<Encoded, AccountedGenerationFailure>;

/// The LoRA administration operations the engine thread carries out on the driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AdminRequest {
    List,
    Load { name: String, path: String },
    Unload { name: String },
}

/// One loaded adapter as `GET /v1/lora_adapters` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdapterInfo {
    pub(crate) name: String,
    pub(crate) index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AdminReply {
    Adapters(Vec<AdapterInfo>),
    Loaded(AdapterInfo),
    Unloaded(AdapterInfo),
}

/// Why an administration operation did not happen. Nothing was applied in any variant.
#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum AdminError {
    #[error("the served model is an encoder: it generates nothing to adapt")]
    EncoderModel,
    #[error("lora adapter {adapter:?} is already loaded")]
    AlreadyLoaded { adapter: String },
    #[error("load the adapter at {path:?}: {load}")]
    Load {
        path: String,
        load: Arc<poot_load::CheckpointLoadError>,
    },
    /// The driver refused to capture or prepare the adapter set: its class decides the status.
    #[error(transparent)]
    Driver(Arc<DriverError>),
    #[error("lora adapter {adapter:?} is not registered")]
    NotFound { adapter: String },
    /// The adapter is held by running requests, so the driver did not unload it.
    #[error(transparent)]
    Busy(Arc<DriverError>),
    #[error("the engine faulted: {0}")]
    Faulted(Arc<EngineFault>),
    #[error("engine thread is gone")]
    EngineUnavailable,
}

impl AdminError {
    pub(crate) fn status(&self) -> u16 {
        match self {
            AdminError::EncoderModel
            | AdminError::AlreadyLoaded { .. }
            | AdminError::Load { .. } => class_status(FailureClass::Request),
            AdminError::Driver(error) => class_status(error.class()),
            AdminError::Faulted(_) => class_status(FailureClass::Fault),
            AdminError::NotFound { .. } => 404,
            AdminError::Busy(_) => 409,
            AdminError::EngineUnavailable => 503,
        }
    }
}

/// An administration job: the operation and where its outcome goes.
pub(crate) struct AdminJob {
    pub(crate) request: AdminRequest,
    pub(crate) reply: Sender<Result<AdminReply, AdminError>>,
}

/// What a connection thread sends the engine thread. Every route that runs the model sends one of
/// these: the driver is `&mut`, not `Sync`, so the engine thread is the only place it is used.
pub(crate) enum EngineMsg {
    Generate(Box<Job>),
    Encode(EncodeJob),
    Admin(AdminJob),
}

/// The HTTP status a failure class is answered with: a request the driver refuses is the client's (400),
/// one this prepared engine cannot serve is the server's to refuse (503), a fault is a 500.
pub(crate) fn class_status(class: FailureClass) -> u16 {
    match class {
        FailureClass::Request => 400,
        FailureClass::Unsupported => 503,
        FailureClass::Step | FailureClass::Fault => 500,
    }
}

/// What the engine thread publishes for the connection threads to read: the caps the driver serves
/// now (an adapter load or a first encode changes them) and the loaded adapters' names.
#[derive(Clone, Debug)]
pub(crate) struct EngineView(Arc<RwLock<ViewState>>);

#[derive(Debug)]
struct ViewState {
    caps: DriverCaps,
    adapters: BTreeMap<String, AdapterRef>,
}

impl EngineView {
    pub(crate) fn new(caps: DriverCaps) -> Self {
        Self(Arc::new(RwLock::new(ViewState {
            caps,
            adapters: BTreeMap::new(),
        })))
    }

    pub(crate) fn caps(&self) -> DriverCaps {
        self.0.read().expect("engine view lock").caps.clone()
    }

    /// The adapter `name` selects, if it is loaded.
    pub(crate) fn adapter(&self, name: &str) -> Option<AdapterRef> {
        self.0
            .read()
            .expect("engine view lock")
            .adapters
            .get(name)
            .copied()
    }

    pub(crate) fn publish(&self, caps: DriverCaps, adapters: BTreeMap<String, AdapterRef>) {
        let mut state = self.0.write().expect("engine view lock");
        state.caps = caps;
        state.adapters = adapters;
    }
}

/// Engine-produced per-token data sent with each streamed token. Timing is measured inside the engine
/// (not client-side), so it is vendor-agnostic.
/// token_idx: 0-based position in the generated sequence (0 = first token after the prompt).
/// since_prev_ms: milliseconds since the previous emitted token (0.0 for the first token).
/// cumulative_ms: milliseconds since this request's first generated token.
/// kv_used_ratio: global KV block utilization at this step (used/total).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PerTokenInfo {
    pub(crate) token_idx: usize,
    pub(crate) since_prev_ms: f64,
    pub(crate) cumulative_ms: f64,
    pub(crate) kv_used_ratio: f64,
}

/// Why a generation ended, as the API reports it: `Eos` and `Stop` are OpenAI `"stop"`, `Length`
/// (`max_tokens`, or the positions the engine holds) is `"length"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinishReason {
    /// The model sampled one of its end-of-sequence tokens.
    Eos,
    /// A stop string appeared in the generated text.
    Stop,
    /// `max_new` tokens were generated, or the positions ran out.
    Length,
}

impl FinishReason {
    pub(crate) fn api_name(self) -> &'static str {
        match self {
            FinishReason::Eos | FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

/// A finished generation: what the request produced and why it ended.
#[derive(Debug)]
pub(crate) struct Completion {
    /// Tokens in the prompt, the shared prefix included.
    pub(crate) prompt_tokens: usize,
    /// The generated tokens, the one that completed a stop string among them and an end-of-sequence
    /// token not.
    pub(crate) tokens: Vec<u32>,
    /// The generated text, cut before a stop string.
    pub(crate) text: String,
    /// One record per generated token when the request's sampler records logprobs.
    pub(crate) logprobs: Vec<TokenLogprob>,
    pub(crate) finish: FinishReason,
}

/// What a connection thread holds of the engine: the loaded model for the request-side text services
/// (tokenization, token counts, chat rendering, guided constraints), the queue every route that runs the
/// model sends through, and the view the engine thread publishes.
pub(crate) struct Served {
    pub(crate) model: Arc<ModelHandle>,
    pub(crate) engine: Sender<EngineMsg>,
    pub(crate) view: EngineView,
    /// What the server runs on: its build, device, checkpoint digest and compute dtype, read once at startup
    /// and never changed. `None` for a placement over several devices, which has no single one.
    pub(crate) identity: Option<RunIdentity>,
    /// How a sentence vector is pooled from hidden states, as the checkpoint declares.
    pub(crate) pooling: Pooling,
    /// The image front end of a vision-language checkpoint; `None` serves text only.
    pub(crate) images: Option<ImageClient>,
    /// How long an admitted generation request may wait for the engine to open it.
    pub(crate) max_queue_wait: Duration,
}

/// A finished generation whose terminal outcome count has been published through [`deliver_terminal`].
/// The private inner field ensures production code cannot construct [`GenEvent::Done`] directly and
/// bypass [`GenEvent::deliver_done`].
#[derive(Debug)]
pub(crate) struct AccountedCompletion {
    completion: Completion,
}

impl AccountedCompletion {
    pub(crate) fn into_completion(self) -> Completion {
        self.completion
    }
}

impl Deref for AccountedCompletion {
    type Target = Completion;

    fn deref(&self) -> &Self::Target {
        &self.completion
    }
}

/// What the engine sends back per job: token pieces (streaming), then a terminal `Done` or `Failed`.
pub(crate) enum GenEvent {
    /// A generated token piece plus engine-produced per-token timing/state data. A piece the stop
    /// scanner holds back, or that completes a stop string, is not sent.
    Token(String, PerTokenInfo),
    Done(AccountedCompletion),
    Failed(AccountedGenerationFailure),
}

impl GenEvent {
    /// The only production constructor of a failure event. Building the `AccountedGenerationFailure`
    /// records the producer-side terminal error first, even if the receiver is gone.
    pub(crate) fn failed(metrics: &Metrics, cause: Failure) -> Self {
        GenEvent::Failed(AccountedGenerationFailure::new(metrics, cause))
    }

    /// The `GenEvent`-typed wrapper over [`deliver_terminal`]: build the `Done`, publish its outcome
    /// count, then deliver it, so a consumer that reads `Done` and then scrapes `/metrics` never sees
    /// a stale count. Every commit path calls this.
    pub(crate) fn deliver_done(
        metrics: &Metrics,
        reply: &ChoiceReply,
        completion: Completion,
    ) -> bool {
        deliver_terminal(
            metrics,
            reply,
            GenEvent::Done(AccountedCompletion { completion }),
        )
    }
}

/// Publish a terminal `Done`'s outcome count, then deliver it: the order [`GenEvent::failed`] uses for
/// failures, so a consumer that reads the event and then scrapes `/metrics` never sees a stale count.
/// Card 051's rule: delivered -> `requests_completed`, undelivered (the reply receiver is already gone)
/// -> `requests_cancelled`. Delivery is read from the channel first because the count has to exist
/// before the event can be observed; the one outcome that read can miss - a receiver dropped between it
/// and the send - cannot be retracted from a monotonic counter, so it stays a completion and is logged.
/// Returns whether the event was delivered. Every terminal success send in the server goes through this,
/// so the ordering and card 051's classification exist once instead of per call site.
pub(crate) fn deliver_terminal<T>(
    metrics: &Metrics,
    reply: &impl TerminalSink<T>,
    event: T,
) -> bool {
    let predicted = !reply.is_closed();
    metrics.record_terminal(predicted);
    terminal_delivery_probe::on_delivery(metrics);
    let delivered = reply.deliver(event);
    if predicted != delivered {
        tracing::debug!(
            predicted,
            "terminal delivery disagreed with the channel liveness check"
        );
    }
    delivered
}

/// Where a terminal event goes: a reply channel the engine can ask whether anyone still listens.
pub(crate) trait TerminalSink<T> {
    fn is_closed(&self) -> bool;
    fn deliver(&self, event: T) -> bool;
}

/// Sending half of a reply channel that tracks receiver liveness on stable Rust. Dropping the paired
/// [`ReplyReceiver`] flips `closed` with release ordering so [`TerminalSink::is_closed`] observes
/// disconnection without `#![feature(mpsc_is_disconnected)]`.
pub(crate) struct ReplySender<T> {
    tx: Sender<T>,
    closed: Arc<AtomicBool>,
}

impl<T> Clone for ReplySender<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            closed: Arc::clone(&self.closed),
        }
    }
}

impl<T> ReplySender<T> {
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub(crate) fn send(&self, value: T) -> Result<(), SendError<T>> {
        self.tx.send(value)
    }
}

/// Receiving half of a reply channel; dropping it marks its paired [`ReplySender`]s closed.
pub(crate) struct ReplyReceiver<T> {
    rx: Receiver<T>,
    closed: Arc<AtomicBool>,
}

impl<T> Drop for ReplyReceiver<T> {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

impl<T> Deref for ReplyReceiver<T> {
    type Target = Receiver<T>;

    fn deref(&self) -> &Self::Target {
        &self.rx
    }
}

/// Create a reply channel whose sender can query receiver liveness on stable Rust.
pub(crate) fn reply_channel<T>() -> (ReplySender<T>, ReplyReceiver<T>) {
    let (tx, rx) = mpsc::channel();
    let closed = Arc::new(AtomicBool::new(false));
    (
        ReplySender {
            tx,
            closed: Arc::clone(&closed),
        },
        ReplyReceiver { rx, closed },
    )
}

impl<T> TerminalSink<T> for ReplySender<T> {
    fn is_closed(&self) -> bool {
        ReplySender::is_closed(self)
    }

    fn deliver(&self, event: T) -> bool {
        self.send(event).is_ok()
    }
}

impl TerminalSink<GenEvent> for ChoiceReply {
    fn is_closed(&self) -> bool {
        self.replies.is_closed()
    }

    fn deliver(&self, event: GenEvent) -> bool {
        self.send(event).is_ok()
    }
}

/// The events of one request's choices, each tagged with its choice index: the one channel a handler
/// thread waits on, however many choices (`n`) the request has.
pub(crate) type ChoiceEvents = ReplyReceiver<(usize, GenEvent)>;

/// One choice's sending end of its request's [`ChoiceEvents`].
#[derive(Clone)]
pub(crate) struct ChoiceReply {
    index: usize,
    replies: ReplySender<(usize, GenEvent)>,
}

impl ChoiceReply {
    /// A channel for `choices` choices: the receiver, and the sending end of each choice in order.
    pub(crate) fn channel(choices: usize) -> (Vec<ChoiceReply>, ChoiceEvents) {
        let (replies, events) = reply_channel();
        let senders = (0..choices)
            .map(|index| ChoiceReply {
                index,
                replies: replies.clone(),
            })
            .collect();
        (senders, events)
    }

    pub(crate) fn send(&self, event: GenEvent) -> Result<(), SendError<GenEvent>> {
        self.replies
            .send((self.index, event))
            .map_err(|SendError((_, event))| SendError(event))
    }
}

/// Why a job the engine took did not complete. It carries the typed cause to the response, which asks it
/// for the [`FailureClass`] its status is answered with. A cause is shared because one refused step or
/// one fault fails many requests.
#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum Failure {
    #[error("the request waited {waited_secs} s for the engine and was not started")]
    NotStarted { waited_secs: u64 },
    #[error("a prompt of {prompt} tokens does not fit the engine's {max_seq} positions")]
    PromptTooLong { prompt: usize, max_seq: usize },
    #[error("the KV pool cannot hold the request: {needed_blocks} more blocks needed")]
    KvPoolExhausted { needed_blocks: usize },
    /// An engine call the loop made for this request was refused; the engine serves on.
    #[error(transparent)]
    Refused(Arc<EngineError>),
    /// The engine's state cannot be trusted any more: every request fails with the same fault.
    #[error("the engine faulted: {0}")]
    Faulted(Arc<EngineFault>),
    /// A generated token could not be turned into text: the request fails rather than lose it.
    #[error("detokenizing the generated tokens failed")]
    Detokenize(#[source] Arc<TextError>),
}

impl Failure {
    pub(crate) fn refused(error: EngineError) -> Self {
        Failure::Refused(Arc::new(error))
    }

    pub(crate) fn class(&self) -> FailureClass {
        match self {
            Failure::PromptTooLong { .. } => FailureClass::Request,
            Failure::NotStarted { .. } | Failure::KvPoolExhausted { .. } => {
                FailureClass::Unsupported
            }
            Failure::Refused(error) => error.class(),
            Failure::Faulted(_) => FailureClass::Fault,
            Failure::Detokenize(_) => FailureClass::Step,
        }
    }
}

/// A producer failure whose `requests_errored` increment already happened. The private field and sole
/// constructor keep uncounted failures out; the distinct type stops the response side counting it again.
#[derive(Debug)]
pub(crate) struct AccountedGenerationFailure {
    cause: Failure,
}

impl AccountedGenerationFailure {
    /// Count the failure, then build it: the count exists before the failure can be observed.
    pub(crate) fn new(metrics: &Metrics, cause: Failure) -> Self {
        metrics.record_terminal_failure();
        terminal_delivery_probe::on_failure(metrics);
        Self { cause }
    }

    pub(crate) fn class(&self) -> FailureClass {
        self.cause.class()
    }
}

impl std::fmt::Display for AccountedGenerationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.cause.fmt(f)
    }
}

impl std::error::Error for AccountedGenerationFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause.source()
    }
}

/// A generation submission's terminal outcome when it is not [`GenEvent::Done`]: transport loss, an
/// engine-reported failure, or client cancellation.
#[derive(Debug, thiserror::Error)]
pub(crate) enum GenerationError {
    #[error("engine thread is gone")]
    EngineUnavailable,
    #[error(transparent)]
    EngineFailed(AccountedGenerationFailure),
    #[error("generation reply channel closed before Done")]
    ReplyChannelClosed,
    #[error("generation cancelled by the client")]
    ClientCancelled,
    #[error("generation cancelled because server drain expired")]
    ServerDrainExpired,
}

impl GenerationError {
    /// Producer-side failures and client cancellation are counted by the producer. The two transport
    /// errors have no live producer, so the response side counts them.
    pub(crate) fn needs_response_error_metric(&self) -> bool {
        matches!(
            self,
            GenerationError::EngineUnavailable | GenerationError::ReplyChannelClosed
        )
    }

    /// The HTTP status of the failure: the response status when it is found before any header is
    /// written, else the status carried in an SSE error event after the 200 headers are sent. An
    /// engine failure is answered by its class: a refusal is the client's 400 or the server's 503, a
    /// fault is a 500.
    pub(crate) fn stream_status(&self) -> u16 {
        match self {
            GenerationError::EngineUnavailable
            | GenerationError::ReplyChannelClosed
            | GenerationError::ServerDrainExpired => 503,
            GenerationError::EngineFailed(failure) => class_status(failure.class()),
            GenerationError::ClientCancelled => 499,
        }
    }

    /// The OpenAI error `type` of [`Self::stream_status`].
    pub(crate) fn error_type(&self) -> &'static str {
        if self.stream_status() < 500 {
            "invalid_request_error"
        } else {
            "server_error"
        }
    }

    pub(crate) fn kind(&self) -> &'static str {
        match self {
            GenerationError::EngineUnavailable => "engine_unavailable",
            GenerationError::EngineFailed(_) => "engine_failed",
            GenerationError::ReplyChannelClosed => "reply_channel_closed",
            GenerationError::ClientCancelled => "client_cancelled",
            GenerationError::ServerDrainExpired => "server_drain_expired",
        }
    }
}

/// Zero-cost no-op probe in non-test builds: no thread-local hooks exist in served binaries.
#[cfg(not(test))]
mod terminal_delivery_probe {
    use crate::metrics::Metrics;

    #[inline(always)]
    pub(super) fn on_delivery(_metrics: &Metrics) {}

    #[inline(always)]
    pub(super) fn on_failure(_metrics: &Metrics) {}
}

/// Test-only record of what `/metrics` would report at the instant [`deliver_terminal`] publishes a
/// terminal outcome and sends its event. A consumer that reads the event and then scrapes `/metrics`
/// sees exactly this snapshot, so a test can assert the count was already published at delivery
/// instead of racing the delivering thread's next instruction; a path that bypasses `deliver_terminal`
/// records nothing and the test's `expect` fails. One slot per thread, installed by the test.
#[cfg(test)]
pub(crate) mod terminal_delivery_probe {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::Ordering;

    use super::{AccountedCompletion, Completion, GenEvent};
    use crate::metrics::Metrics;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Snapshot {
        pub(crate) completed: u64,
        pub(crate) cancelled: u64,
        pub(crate) errored: u64,
        pub(crate) queue_depth: u64,
        pub(crate) batch_size: u64,
        pub(crate) kv_used_blocks: u64,
    }

    thread_local! {
        static RECORDING: Cell<bool> = const { Cell::new(false) };
        static LAST: Cell<Option<Snapshot>> = const { Cell::new(None) };
        static FAILURES: RefCell<Vec<Snapshot>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn snapshot_of(metrics: &Metrics) -> Snapshot {
        Snapshot {
            completed: metrics.requests_completed.load(Ordering::Relaxed),
            cancelled: metrics.requests_cancelled.load(Ordering::Relaxed),
            errored: metrics.requests_errored.load(Ordering::Relaxed),
            queue_depth: metrics.queue_depth(),
            batch_size: metrics.batch_size.load(Ordering::Relaxed),
            kv_used_blocks: metrics.cache.kv_used_blocks.load(Ordering::Relaxed),
        }
    }

    pub(super) fn on_delivery(metrics: &Metrics) {
        if RECORDING.with(Cell::get) {
            LAST.with(|last| last.set(Some(snapshot_of(metrics))));
        }
    }

    pub(super) fn on_failure(metrics: &Metrics) {
        if RECORDING.with(Cell::get) {
            let snapshot = snapshot_of(metrics);
            FAILURES.with(|failures| failures.borrow_mut().push(snapshot));
        }
    }

    /// Construct a `GenEvent::Done` directly in mock-engine tests that do not run `run_engine`.
    pub(crate) fn done_for_test(completion: Completion) -> GenEvent {
        GenEvent::Done(AccountedCompletion { completion })
    }

    /// Record the outcome counters and queue depth at each terminal delivery the calling thread makes
    /// from now on, and drop any earlier snapshots, so a path that bypasses `deliver_terminal` yields
    /// `None` from [`at_delivery`] instead of a stale pass.
    pub(crate) fn reset() {
        RECORDING.with(|recording| recording.set(true));
        LAST.with(|last| last.set(None));
        FAILURES.with(|failures| failures.borrow_mut().clear());
    }

    /// The most recent snapshot the calling thread recorded at a terminal delivery.
    pub(crate) fn at_delivery() -> Option<Snapshot> {
        LAST.with(Cell::get)
    }

    /// Snapshots recorded in order at each [`super::AccountedGenerationFailure::new`] on this thread
    /// since [`reset`].
    pub(crate) fn failures() -> Vec<Snapshot> {
        FAILURES.with(|failures| failures.borrow().clone())
    }
}
