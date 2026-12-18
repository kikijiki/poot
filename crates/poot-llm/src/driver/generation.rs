//! The driver options, generation requests and results, timing and statistics.

use super::{
    CompileLimits, CompileOptions, DraftPolicy, FinishReason, GenerationControl, InvalidRequest,
    KvDtype, MatmulPrecision, NonZeroU64, NonZeroUsize, PassTiming, PositionAcceptance,
    PreparedSetLimits, ResidencyCounters, RetentionCharge, RollbackTiming, Sampler, SeqId,
    SpeculationStats, TokenLogprob, program_retention,
};

/// The finite trace limits of the workloads this crate serves, for a step of at most `max_tokens`
/// tokens. Measured on the 659 workload (a 0.5B-parameter model of 24 layers, ISL=570 prefill; POOT-733): the
/// graph holds 2,778 values and 2,389 equations, 776 bytes of scalar literals and about 0.95 MB of
/// owned storage, and a 64-layer tower of the same family 7,378 values and 6,349 equations; decode is
/// one value fewer. The values, equations and literal bytes below are 100x and more above the 24-layer
/// measurement so a deeper or recurrence-unrolled family still fits, and the owned-byte cap is 1 GiB.
/// Each is a hard cap on what one trace may build, not a target.
///
/// A caller with another workload states its own [`poot_graph_ir::TraceLimits`]; nothing here is
/// consulted unless a caller asks for it.
pub const fn serving_trace_limits(max_tokens: NonZeroUsize) -> poot_graph_ir::TraceLimits {
    poot_graph_ir::TraceLimits {
        max_tokens,
        max_values: NonZeroUsize::new(1 << 20).unwrap(),
        max_eqns: NonZeroUsize::new(1 << 20).unwrap(),
        max_literal_bytes: NonZeroU64::new(1 << 24).unwrap(),
        max_owned_bytes: NonZeroU64::new(1 << 30).unwrap(),
    }
}

/// Every choice the caller makes about a driver; there is no `Default`.
#[derive(Clone, Debug)]
pub struct DriverOptions {
    /// Compile options of the prefill programs.
    pub prefill: CompileOptions,
    /// Compile options of the decode programs, the one-token step included.
    pub decode: CompileOptions,
    /// The KV positions the driver's state holds. State is keyed by (name, aval) inside an executable,
    /// so one driver has one capacity; a request of more positions is refused. Capacity only sizes
    /// buffers: each step carries its live positions in `Slot::Pos` (the kernel-side live-length bound
    /// is Card 730's).
    pub capacity: NonZeroUsize,
    /// New tokens per full prefill step: a multiple of the model's prefill granule.
    pub prefill_chunk: NonZeroUsize,
    /// The finite limits every traced step runs under: `trace.max_tokens` is the most new tokens a
    /// traced step may carry (the limit the prefill chunk must fit), and the values, equations, literal
    /// bytes and owned storage a step's graph may hold bound its construction. A step that exceeds one
    /// is refused with the exact resource named, before the excess is built.
    pub trace: poot_graph_ir::TraceLimits,
    /// The bound on the prepared set: entry count and retained bytes.
    pub prepared: PreparedSetLimits,
    /// How a compiled program's retained host bytes are measured; [`program_retention`] is the
    /// standard measure.
    pub charge: RetentionCharge,
    /// How a decode row proposes tokens to verify ([`speculate`](crate::driver::speculate)).
    pub draft: DraftPolicy,
    /// The widest verify window the programs of a later step read the hidden-state carry over; `Some`
    /// makes every target program write the carry ([`StepShape::hidden`](poot_models::model::StepShape::hidden)), sized for the window or the
    /// widest prefill piece, whichever is larger. The draft policy that consumes the carry names its
    /// window ([`DraftPolicy::carry_window`]): a [`DraftPolicy::Mtp`] driver refuses options that
    /// name none or a narrower one. `None` writes none.
    pub hidden_window: Option<NonZeroUsize>,
    /// The KV cache dtype the user asked for, overriding the model's preference; `None` takes the model's
    /// preference or the engine default ([`KvDtype::resolve`]). One dtype per driver: state is keyed by
    /// (name, aval), so every program of the driver declares its caches in it.
    pub kv_dtype: Option<KvDtype>,
    /// How the programs of the driver read their contraction and attention operands: whether the planner may
    /// narrow them into the target's matrix units ([`MatmulPrecision`]). `None` takes the engine default
    /// ([`MatmulPrecision::DEFAULT`]). One policy per driver, like the KV dtype, so every program of it (prefill,
    /// decode, verify) rounds alike and a speculative verify window agrees with plain decode.
    pub matmul_precision: Option<MatmulPrecision>,
}

impl DriverOptions {
    /// The prepared entries a [`DriverOptions::generation`] driver may hold.
    const GENERATION_ENTRIES: usize = 64;
    /// The host bytes those entries may retain.
    const GENERATION_RETAINED_BYTES: u64 = 1 << 32;

    /// A replay driver of `capacity` positions that prefills in pieces of at most `prefill_chunk`, with
    /// no draft policy and the standard prepared-set bounds. The one place those constants live: a
    /// caller that needs other limits overrides the field it differs in.
    pub fn generation(capacity: NonZeroUsize, prefill_chunk: NonZeroUsize) -> Self {
        let compile = CompileOptions::new(CompileLimits::STANDARD);
        DriverOptions {
            prefill: compile.clone(),
            decode: compile,
            capacity,
            prefill_chunk,
            trace: serving_trace_limits(prefill_chunk),
            prepared: PreparedSetLimits {
                max_entries: NonZeroUsize::new(Self::GENERATION_ENTRIES).expect("nonzero"),
                max_retained_bytes: NonZeroU64::new(Self::GENERATION_RETAINED_BYTES)
                    .expect("nonzero"),
            },
            charge: program_retention,
            draft: DraftPolicy::Off,
            hidden_window: None,
            kv_dtype: None,
            matmul_precision: None,
        }
    }

    /// A tower or encoder of `positions` positions: an `encode` step is stateless and takes the whole
    /// extent, so the capacity and the prefill piece are both `positions`.
    pub fn tower(positions: NonZeroUsize) -> Self {
        Self::generation(positions, positions)
    }

    /// These options with `draft` as the draft policy and the hidden-state window it reads
    /// ([`DraftPolicy::carry_window`]).
    pub fn with_draft(self, draft: DraftPolicy) -> Self {
        DriverOptions {
            hidden_window: draft.carry_window(),
            draft,
            ..self
        }
    }

    /// These options with the range detector on or off for every program of the driver
    /// ([`CompileOptions::range_check`]): an f16-narrowed step that leaves f16's range is then a typed validation
    /// fault naming the first op and layer. Off, the programs are the ones compiled without the detector.
    pub fn with_range_check(mut self, on: bool) -> Self {
        self.prefill = self.prefill.with_range_check(on);
        self.decode = self.decode.with_range_check(on);
        self
    }
}

/// One sequence to generate. `sampler` carries its own knobs, penalty history, constraint and seed.
pub struct GenerateRequest {
    /// The prompt's token ids; must not be empty.
    pub prompt: Vec<u32>,
    /// The most new tokens to generate; the prompt plus this must fit the driver's capacity.
    pub max_new: usize,
    /// Picks each token; its knobs, penalty history, constraint and seed live here.
    pub sampler: Sampler,
    /// Stop strings: generation ends when the output contains one, and the returned text ends
    /// before it.
    pub stops: Vec<String>,
    /// Keep generating through the model's end-of-sequence token (it is then an ordinary token of the
    /// output): for fixed-length measurements. A request that ends on EOS leaves this off.
    pub ignore_eos: bool,
}

/// The sequence that carries a conversation between its turns ([`Driver::generate_turn`](crate::driver::Driver::generate_turn)): none until
/// the first turn opens it.
#[derive(Debug, Default)]
pub struct Conversation {
    pub(super) seq: Option<SeqId>,
}

impl GenerateRequest {
    /// The `max_new` of a run over a `prompt_tokens`-token prompt in a window of `max_positions`
    /// positions. `None` asks for the rest of the window, so the run ends at EOS, a stop string or the
    /// window's end; an explicit count must fit it. A prompt that leaves no position for a generated
    /// token, or a count that overruns the window, is [`InvalidRequest::Capacity`].
    pub fn max_new_within(
        prompt_tokens: usize,
        max_positions: usize,
        requested: Option<usize>,
    ) -> Result<usize, InvalidRequest> {
        if prompt_tokens == 0 {
            return Err(InvalidRequest::EmptyPrompt);
        }
        let room = max_positions.saturating_sub(prompt_tokens);
        match requested {
            Some(max_new) if max_new <= room => Ok(max_new),
            None if room > 0 => Ok(room),
            _ => Err(InvalidRequest::Capacity {
                prompt: prompt_tokens,
                max_new: requested.unwrap_or(1),
                max: max_positions,
            }),
        }
    }
}

/// One finished generation: its tokens, why it ended, and the optional logprobs and phase timing.
#[derive(Debug)]
pub struct Generation {
    /// The generated tokens, not including the end-of-sequence token that ended the run.
    pub tokens: Vec<u32>,
    /// Why generation ended.
    pub finish: FinishReason,
    /// One record per token, when the request's sampler recorded logprobs.
    pub logprobs: Vec<TokenLogprob>,
    /// What the executor measured for the prompt and for the tokens after the first; `Some` only on a
    /// driver built [`Driver::with_phase_timing`](crate::driver::Driver::with_phase_timing), because taking it snapshots the executor's timing.
    pub timing: Option<GenerationTiming>,
}

impl Generation {
    /// The generation of a request that asked for no token: nothing ran.
    pub(super) fn none_asked() -> Self {
        Self {
            tokens: Vec::new(),
            finish: FinishReason::MaxTokens,
            logprobs: Vec::new(),
            timing: None,
        }
    }
}

/// The work of one phase of a generation and the host wall time the executor measured for its steps
/// (`poot_profile::HostTiming::wall` summed over them: the engine's own clock, which excludes sampling,
/// detokenization and the sink).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseTiming {
    /// Tokens the phase covered.
    pub tokens: usize,
    /// Engine wall time of the phase's steps.
    pub wall: std::time::Duration,
    /// Weight and carried-state bytes the plan reads for this phase's steps ([`ReadTraffic`](poot_graph_plan::staged::ReadTraffic)): the
    /// engine's own count from the planned storage of each value a dispatch reads.
    pub bytes: u64,
}

impl PhaseTiming {
    /// Tokens per second of engine wall time; `None` when the executor measured no time.
    pub fn tokens_per_second(&self) -> Option<f64> {
        (!self.wall.is_zero()).then_some(self.tokens as f64 / self.wall.as_secs_f64())
    }

    /// Milliseconds of engine wall time per token; `None` for no tokens or no measured time.
    pub fn ms_per_token(&self) -> Option<f64> {
        (self.tokens > 0 && !self.wall.is_zero())
            .then_some(self.wall.as_secs_f64() * 1e3 / self.tokens as f64)
    }

    /// Bytes the plan reads per token of this phase; `None` for no tokens.
    pub fn bytes_per_token(&self) -> Option<f64> {
        (self.tokens > 0).then_some(self.bytes as f64 / self.tokens as f64)
    }

    /// The phase against `ceiling`: `None` unless both a time and a byte count were measured.
    pub fn roofline(&self, ceiling: poot_profile::Ceiling) -> Option<poot_profile::Roofline> {
        poot_profile::Roofline::of(self.bytes_per_token()?, self.ms_per_token()?, ceiling)
    }
}

impl std::ops::Add for PhaseTiming {
    type Output = Self;

    /// The work and engine time of two phases run one after the other.
    fn add(self, other: Self) -> Self {
        Self {
            tokens: self.tokens + other.tokens,
            wall: self.wall + other.wall,
            bytes: self.bytes.saturating_add(other.bytes),
        }
    }
}

impl std::ops::Sub for PhaseTiming {
    type Output = Self;

    /// The work between two readings of a running total (`later - earlier`).
    fn sub(self, earlier: Self) -> Self {
        Self {
            tokens: self.tokens.saturating_sub(earlier.tokens),
            wall: self.wall.saturating_sub(earlier.wall),
            bytes: self.bytes.saturating_sub(earlier.bytes),
        }
    }
}

/// The prefill and decode phases of one generation. Prefill ends with the step that yields the first
/// token, so the first token belongs to prefill and decode counts the tokens that follow it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationTiming {
    /// The prompt phase, ending with the step that yields the first token.
    pub prefill: PhaseTiming,
    /// The tokens after the first.
    pub decode: PhaseTiming,
    /// The decode phase against the device's pinned ceiling; `None` for a device without one, or a
    /// decode that took no measured time.
    pub decode_roofline: Option<poot_profile::Roofline>,
}

/// Receives each generated token with the text it adds. Any `FnMut(u32, &str) -> GenerationControl`
/// is one.
pub trait TokenSink {
    /// Receive one generated token `id` and the `text` it adds; `Break` ends generation, `Continue`
    /// goes on.
    fn token(&mut self, id: u32, text: &str) -> GenerationControl;
}

impl<F: FnMut(u32, &str) -> GenerationControl> TokenSink for F {
    fn token(&mut self, id: u32, text: &str) -> GenerationControl {
        self(id, text)
    }
}

/// What the driver has done, for the prepared-set and compile-once assertions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverStats {
    /// Programs compiled (cold preparations; a refused one counts, a warm replay never does).
    pub compiles: u64,
    /// Programs taken from a planning pass instead of compiled ([`PlannedPrograms`](crate::driver::programs::PlannedPrograms)).
    pub replayed: u64,
    /// The compiler each stage of every compiled program planned with (POOT-1505,
    /// [`poot_graph_plan::Program::register_feedback`]), in compile order: `None` for a stage the register model
    /// planned alone. A receipt reads it to say whether its plans had the device compiler's feedback.
    pub planned_with: Vec<(
        poot_graph_plan::multi_device::topology::DeviceId,
        Option<poot_target::KernelCompiler>,
    )>,
    /// Entries added to the executor.
    pub entries_added: u64,
    /// Steps run, of every kind; each step of a chain counts.
    pub steps: u64,
    /// Chained dispatches run ([`step::RowWork::Chain`](crate::driver::step::RowWork::Chain)): several steps for one host wait.
    pub chains: u64,
    /// Device steps in which the served model decoded two or more rows at once: rows that feed decode
    /// tokens, not a prompt piece, and pick. Each step of a chain counts. A recurrent model's rows that
    /// feed different widths run as separate steps, so they do not count together. A draft model's and an
    /// MTP layer's steps never count.
    pub batched_decode_steps: u64,
    /// Bytes the plan reads, summed over the steps run, split by whether the step's entry was a
    /// decode entry ([`ReadTraffic`](poot_graph_plan::staged::ReadTraffic)).
    pub decode_read_bytes: u64,
    /// Bytes the plan reads, summed over the prefill steps run.
    pub prefill_read_bytes: u64,
    /// Picks that took the host sampling path.
    pub host_picks: u64,
    /// What the draft policy did across the rows stepped.
    pub speculation: SpeculationStats,
    /// The same rounds by draft position: where in a round the drafts stop being kept.
    pub positions: PositionAcceptance,
    /// What a recurrent target's rollback cost the executor, on a driver built `with_phase_timing`.
    pub rollback: RollbackTiming,
    /// What the draft passes and the verify windows cost the executor, on a driver built
    /// `with_phase_timing`.
    pub passes: PassTiming,
    /// What the expert residency managers did, summed over the executables (zero without a pool).
    pub residency: ResidencyCounters,
}

/// Which entries [`Driver::prepare`](crate::driver::Driver::prepare) warms.
#[derive(Clone, Copy, Debug)]
pub enum Warm<'a> {
    /// Every token piece any prompt can plan to: the full chunk and the power-of-two multiples of the
    /// granule below it (the finite set the chunk plan admits).
    Admitted,
    /// Exactly the pieces these prompt lengths plan to.
    Prompts(&'a [usize]),
}
