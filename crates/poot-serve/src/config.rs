//! The typed serve configuration (POOT-590): every setting the process reads, parsed strictly once.
//!
//! The command line is the only input. There is no environment switch for any mode or limit: a flag that
//! is absent takes its documented default, and a value that does not parse is a startup error, never a
//! silent fallback to the default. The one environment read left in the binary, `POOT_MODELS_DIR`, only
//! locates the default model directory (`startup::model_dir_or_env`); it selects no mode.

use std::net::IpAddr;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use clap::parser::ValueSource;
use clap::{Arg, ArgAction, ArgMatches, Args, Command as ClapCommand, FromArgMatches, Parser};
use poot_executor::DetailedTiming;
use poot_llm::driver::error::InvalidOptions;
use poot_llm::driver::{
    BackendChoice, HostedResidency, LoadOptions, MatmulPrecision, UnknownBackend, WidthSplit,
};
use poot_models::model::{KvDtype, UnknownKvDtype};
use poot_target::{NotAPowerOfTwo, StepWidths};
use poot_text::ChatTemplateOverride;

use crate::admin::{AdminKey, LoraAdminPolicy};
use crate::lifecycle::{DrainTimeoutError, ServerDrainTimeout};

/// Connections served at once when `--max-connections` is not given.
const DEFAULT_MAX_CONNECTIONS: usize = 4096;
/// Model requests admitted at once (running or waiting for the engine) when `--max-pending-requests` is
/// not given.
const DEFAULT_MAX_PENDING_REQUESTS: NonZeroUsize = NonZeroUsize::new(256).unwrap();
/// How many admitted requests may still be receiving their body at once.
const DEFAULT_MAX_RECEIVING_REQUESTS: NonZeroUsize = NonZeroUsize::new(64).unwrap();
/// Seconds the engine may have work with nothing completing before `/health` answers `stalled`, when
/// `--stall-timeout-secs` is not given.
pub(crate) const DEFAULT_STALL_TIMEOUT_SECS: NonZeroUsize = NonZeroUsize::new(60).unwrap();
/// The request body cap of every route but a chat that may carry images, in MiB.
const DEFAULT_MAX_BODY_MIB: usize = 4;
/// The request body cap of a chat route on a server that takes images, in MiB: room for base64 images.
const DEFAULT_MAX_IMAGE_BODY_MIB: usize = 64;
/// The largest body cap a flag accepts, in MiB, so the byte count never overflows.
const MAX_BODY_MIB: usize = 1024;

/// Decode rows the server asks for before the memory fit reduces them.
pub(crate) const DEFAULT_ROWS: NonZeroUsize = NonZeroUsize::new(4).unwrap();
/// Texts per request an embedding or reranking model is fitted for before the memory fit reduces them.
/// An encoder holds activations only, no KV pool, so its rows are cheap; 32 covers a rerank of 31
/// documents and a query, where decode's 4 would refuse the common case.
pub(crate) const DEFAULT_ENCODE_ROWS: NonZeroUsize = NonZeroUsize::new(32).unwrap();
/// Positions per sequence (or tokens per encoded row) the server asks for before the memory fit reduces
/// them, and before the model's own limit caps them.
pub(crate) const DEFAULT_MAX_SEQ: NonZeroUsize = NonZeroUsize::new(4096).unwrap();

/// The most steps `--timing-max-steps` accepts. The engine thread copies the retained detail each time it
/// publishes (at most every 250 ms); these maxima keep that copy to a few milliseconds
/// (`tests::telemetry::publishing_the_largest_accepted_detail_stays_cheap`).
const MAX_TIMING_STEPS: usize = 1 << 14;
/// The most per-dispatch records `--timing-max-dispatch-records` accepts.
const MAX_TIMING_DISPATCH_RECORDS: usize = 1 << 18;
/// The most timestamp queries `--timing-max-in-flight-queries` accepts.
const MAX_TIMING_QUERIES: usize = 4096;
/// The largest sampling stride `--timing-sample-every` accepts.
const MAX_TIMING_SAMPLE_EVERY: u32 = 1 << 20;

/// How much device timing the server asks of its executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TelemetryConfig {
    /// Cumulative counters only: no device timestamp is requested, no per-dispatch detail is retained
    /// and no timestamp query is allocated or waited on. The default.
    CountersOnly,
    /// Bounded per-dispatch device timing. The bounds are finite and validated at parse time; the run
    /// perturbs submission grouping and is diagnostic, never throughput evidence.
    Detailed(DetailedTiming),
}

/// Prompt-lookup speculation: propose the `k` tokens that followed the latest earlier occurrence of the
/// last `ngram` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptLookup {
    pub(crate) ngram: NonZeroUsize,
    pub(crate) k: NonZeroUsize,
}

/// Speculation with a second model that proposes `k` tokens a round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DraftModel {
    pub(crate) path: String,
    pub(crate) k: NonZeroUsize,
}

/// CLI flags governing off-device hosted weight-table residency (`--hosted-weights` and `--low-ram`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostedWeightsArgs {
    residency: HostedResidency,
}

impl HostedWeightsArgs {
    pub(crate) const fn residency(self) -> HostedResidency {
        self.residency
    }
}

impl FromArgMatches for HostedWeightsArgs {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, clap::Error> {
        let explicit = (matches.value_source("hosted_weights") == Some(ValueSource::CommandLine))
            .then(|| {
                *matches
                    .get_one::<HostedResidency>("hosted_weights")
                    .expect("hosted_weights has a default value")
            });
        let low_ram = matches.get_flag("low_ram");
        HostedResidency::resolve_cli(explicit, low_ram)
            .map(|residency| Self { residency })
            .map_err(|err| clap::Error::raw(clap::error::ErrorKind::ArgumentConflict, err))
    }

    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl Args for HostedWeightsArgs {
    fn augment_args(cmd: ClapCommand) -> ClapCommand {
        cmd.arg(
            Arg::new("hosted_weights")
                .long("hosted-weights")
                .value_name("POLICY")
                .default_value("auto")
                .value_parser(clap::value_parser!(HostedResidency))
                .help("How off-device hosted weight tables use host memory: `auto` (pre-populate clean file-backed pages in RAM when host and cgroup memory headroom fit, else `stream`), `resident` (always pre-populate clean file-backed pages at load and gather rows from the mapping), or `stream` (drop the table's page cache at load and stream touched rows per step by positional file reads)"),
        )
        .arg(
            Arg::new("low_ram")
                .long("low-ram")
                .action(ArgAction::SetTrue)
                .help("Shorthand for `--hosted-weights stream`: keep off-device hosted weight tables out of resident host memory. Refused with `--hosted-weights resident` or `--hosted-weights auto`"),
        )
    }

    fn augment_args_for_update(cmd: ClapCommand) -> ClapCommand {
        Self::augment_args(cmd)
    }
}

/// Where the served model runs: the one default device of the backend, or a group of GPUs the operator
/// names by ordinal, in rank order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlacementSpec {
    /// The backend's own default device.
    Single,
    /// One pipeline stage per GPU, in this order: a layer cut balanced over their memory.
    Pipeline { ordinals: Vec<usize> },
    /// Every GPU is one rank of a tensor-parallel group.
    Tensor { ordinals: Vec<usize> },
    /// A width split over two devices: the wide one `--wide-device` names and `--backend`'s.
    Split(WidthSplit),
}

/// The command line, parsed into typed values. Every field's parser is strict.
#[derive(Debug, Parser)]
#[command(
    name = "poot-serve",
    about = "An OpenAI-compatible server over the poot driver"
)]
pub(crate) struct ServeConfig {
    /// Model directory or GGUF file; default: `qwen2.5-0.5b` under `POOT_MODELS_DIR`.
    pub(crate) model: Option<String>,
    /// Sidecar GGUF multimodal projector (`mmproj`) for a GGUF checkpoint. Refused for directory
    /// checkpoints, which bundle their vision towers beside their text weights.
    #[arg(long, value_name = "FILE")]
    pub(crate) mmproj: Option<PathBuf>,
    /// Listen address. A request's `Host` must name it: a loopback address accepts `localhost`, `127.0.0.1`
    /// and `[::1]`, a specific address only itself, and a wildcard address (`0.0.0.0`, `[::]`) checks only
    /// the port, since it cannot know which names reach the machine.
    #[arg(default_value = "127.0.0.1:8080")]
    pub(crate) addr: String,
    /// The device backend: wgpu, rocm, ptx, vulkan, vpu or xdna (an NPU, in a build with its feature), or auto
    /// (PTX if a CUDA device opens, else ROCm if an HSA GPU agent opens, else wgpu). A model the chosen
    /// backend refuses fails startup; no other backend is tried.
    #[arg(long, default_value_t = BackendChoice::Auto)]
    pub(crate) backend: BackendChoice,
    /// Where the model runs: `single` (the backend's default device), `pipeline:ORD,ORD,...` (one layer
    /// stage per GPU ordinal, in order) or `tensor:ORD,ORD,...` (one tensor-parallel rank per ordinal).
    /// A group needs at least two distinct ordinals and the ptx backend; a backend that cannot group
    /// fails startup.
    #[arg(long, default_value = "single", value_name = "PLACEMENT", value_parser = parse_placement)]
    pub(crate) placement: PlacementSpec,
    /// Split the model by step width over a second device (experimental): the prompt pieces of at least
    /// `--wide-from` tokens per row run on DEVICE, which never picks a token; `--backend`'s device runs
    /// everything narrower, each prompt's last token and every decode step among it, and does all the
    /// sampling. The two hand a sequence's KV across. DEVICE is wgpu, rocm, ptx, vulkan, vpu (an Intel NPU,
    /// in a build with the `vpu` feature, with `--wide-step-widths` and `--wide-blob-cache`) or xdna (an AMD
    /// XDNA2 NPU, in a build with the `xdna` feature, with `--wide-step-widths`); not `auto`. A split serves
    /// generation only: no embedding request, no draft model, no `--draft-mtp` and no adapter. A model either device refuses
    /// fails startup.
    #[arg(
        long,
        value_name = "DEVICE",
        value_parser = parse_wide_device,
        requires = "wide_from",
        requires_if("vpu", "wide_step_widths"),
        requires_if("vpu", "wide_blob_cache"),
        requires_if("xdna", "wide_step_widths"),
        conflicts_with = "placement"
    )]
    pub(crate) wide_device: Option<BackendChoice>,
    /// With `--wide-device`: the fewest tokens per row of a step the wide device runs. At least 2, so that
    /// a decode step is the narrow device's.
    #[arg(long, value_name = "TOKENS", value_parser = parse_wide_from, requires = "wide_device")]
    pub(crate) wide_from: Option<NonZeroUsize>,
    /// With `--wide-device vpu` or `--wide-device xdna`: the step widths the NPU is configured for, in tokens
    /// times rows, each a power of two (`64,128`). It prepares no other width.
    #[arg(
        long,
        value_name = "W,...",
        value_parser = parse_step_widths,
        requires = "wide_device"
    )]
    pub(crate) wide_step_widths: Option<StepWidths>,
    /// With `--wide-device vpu`: the directory the Intel NPU keeps its compiled graphs in, so a later start
    /// loads them instead of compiling again. An entry is loaded only for the same graph, options, device,
    /// driver and compiler. The directory holds code the device runs, so it must be the user's alone: it is
    /// created with mode 0700 if absent, and a symlink, another user's directory, one that gives anyone else
    /// any permission or one that takes no new file fails startup. An entry is removed 30 days after its last
    /// recorded use, so a start after a longer pause compiles again.
    #[arg(long, value_name = "DIR", requires = "wide_device")]
    pub(crate) wide_blob_cache: Option<PathBuf>,
    /// Rows the engine is fitted for: concurrent sequences of a generative model (default 4), texts per
    /// request of an embedding or rerank model (default 32; a generative model's embeddings take the
    /// same rows). The memory fit may reduce it. At least 1.
    #[arg(long, value_name = "N", value_parser = parse_rows)]
    pub(crate) rows: Option<NonZeroUsize>,
    /// Positions per sequence of a generative model, or tokens per text of an embedding or rerank model,
    /// before the model's own limit caps it. The memory fit may reduce it. At least 1.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_MAX_SEQ, value_parser = parse_max_seq)]
    pub(crate) max_seq: NonZeroUsize,
    /// Widest prefill piece, in tokens, of a generative model: a positive multiple of the model's prefill
    /// granule, at most the effective `--max-seq` (after model and paged-granule alignment). Without it,
    /// the engine plan picks a concurrency- and LLC-aware ceiling (up to 512 tokens at more than one row
    /// so concurrent decode tail latency stays bounded, up to 2048 tokens at one row, capped by the
    /// device's last-level cache and MoE sparsity when known) and halves it down to 128 tokens before
    /// reducing `--max-seq` or `--rows` when device memory is tight. Refused for encoder-only models.
    #[arg(long, value_name = "TOKENS", value_parser = parse_prefill_chunk)]
    pub(crate) prefill_chunk: Option<NonZeroUsize>,
    /// Speculate by prompt lookup: propose the K tokens that followed the latest earlier occurrence of
    /// the sequence's last NGRAM tokens, written `NGRAM:K` (split at the first colon). Exclusive with
    /// `--draft-model`.
    #[arg(
        long,
        value_name = "NGRAM:K",
        value_parser = parse_draft_lookup,
        conflicts_with_all = ["draft_model", "draft_mtp"]
    )]
    pub(crate) draft_lookup: Option<PromptLookup>,
    /// Speculate with a second model that proposes K tokens a round, written `PATH:K` (split at the last
    /// colon, so the path may contain colons). Its vocabulary must agree with the served model's.
    #[arg(
        long,
        value_name = "PATH:K",
        value_parser = parse_draft_model,
        conflicts_with = "draft_mtp"
    )]
    pub(crate) draft_model: Option<DraftModel>,
    /// Speculate with the served model's own multi-token-prediction layer, K tokens a round. There is
    /// no default K (1 is the usual start; 2 to 3 are worth measuring); a model with no such layer is
    /// refused at startup. Exclusive with `--draft-lookup` and `--draft-model`, and with adapters, a
    /// device group and a width split.
    #[arg(long, value_name = "K", value_parser = parse_draft_mtp)]
    pub(crate) draft_mtp: Option<NonZeroUsize>,
    /// Chain up to N plain decode steps on the device behind one host wait (2 to 255; off by default).
    /// Reduces per-step host sync overhead on tied, single-device generative models when every active
    /// row is decoding without guided decoding or logprobs; rows with guided decoding, logprobs,
    /// prefill work or one token left fall back to a single-token step automatically. Refused at
    /// startup on host-fed models, encoder-only models, multi-device placements, width splits and
    /// speculative decoding.
    #[arg(
        long,
        value_name = "N",
        value_parser = parse_decode_chain_steps,
        conflicts_with_all = ["draft_lookup", "draft_model", "draft_mtp", "wide_device"]
    )]
    pub(crate) decode_chain_steps: Option<NonZeroUsize>,
    /// Pages every routed expert table through a pool of ROWS resident rows per layer, instead of
    /// holding every expert on the device. At least the experts one token selects
    /// and below the model's expert count; a model with no routed experts is refused at startup.
    #[arg(long, value_name = "ROWS", value_parser = parse_expert_pool)]
    pub(crate) expert_pool: Option<NonZeroUsize>,
    #[command(flatten)]
    pub(crate) hosted_weights: HostedWeightsArgs,
    /// The dtype the KV cache stores: f16, bf16 or f32 (the exact reference, twice the bytes). Without it the
    /// model's own preference applies, else f16. Attention computes in f32 whichever is stored.
    #[arg(long, value_name = "DTYPE", value_parser = parse_kv_dtype)]
    pub(crate) kv_dtype: Option<KvDtype>,
    /// How contraction and attention operands are read: `exact` (as the graph declares them), `narrow` (a
    /// permission to round them to the target's matrix-unit dtype where the planner uses a matrix-unit schedule,
    /// accumulated in f32), or `q8_1` (opt-in Q8_1 quantized-activation integer contractions for eligible integer
    /// block-quantized weights, with other ops following `narrow`). Without it the engine default (`narrow`)
    /// applies. A target with no matrix unit runs `exact` unless `q8_1` integer dot product is available.
    #[arg(long, value_name = "POLICY", value_parser = parse_matmul_precision)]
    pub(crate) matmul_precision: Option<MatmulPrecision>,
    /// Debug aid: find where a narrowed run leaves f16's range. Every operand a `narrow` op rounds to
    /// f16 gets a witness, and a step with an element past f16's range fails with a validation fault naming the
    /// first op, its layer and the operand's role, instead of a non-finite logit. Costs a row reduction per
    /// watched value and a validation readback per step; off by default, when programs carry no witness.
    #[arg(long)]
    pub(crate) check_ranges: bool,
    /// Render chats through this jinja template instead of the model's own. A value with no jinja
    /// syntax names a built-in template, which poot lacks, and is refused.
    #[arg(long, value_name = "JINJA", conflicts_with = "chat_template_file")]
    pub(crate) chat_template: Option<String>,
    /// Render chats through the jinja template in this file instead of the model's own.
    #[arg(long, value_name = "FILE")]
    pub(crate) chat_template_file: Option<PathBuf>,
    /// Requests per minute allowed per client address on the model routes; 0 disables the limit.
    #[arg(long, value_name = "N", default_value_t = 0, value_parser = parse_count)]
    pub(crate) rate_limit_rpm: usize,
    /// Most simultaneous connections; 0 means unlimited.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_MAX_CONNECTIONS,
        value_parser = parse_count
    )]
    pub(crate) max_connections: usize,
    /// Most model requests admitted at once, running or waiting for the engine; one more is answered 429
    /// without its body being read. At least 1.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_MAX_PENDING_REQUESTS,
        value_parser = parse_pending_requests
    )]
    pub(crate) max_pending_requests: NonZeroUsize,
    /// Most admitted requests that may be reading their body at once; a request that would be one more is
    /// answered 429 before its body is read. Smaller than `--max-pending-requests` by default, so clients
    /// that send slowly cannot hold every slot while no work reaches the engine. At least 1.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_MAX_RECEIVING_REQUESTS,
        value_parser = parse_pending_requests
    )]
    pub(crate) max_receiving_requests: NonZeroUsize,
    /// Seconds an admitted generation request may wait for the engine to open it; a request still queued
    /// then is answered 503. At least 1.
    #[arg(
        long,
        value_name = "SECS",
        default_value = "60",
        value_parser = parse_positive_secs
    )]
    pub(crate) max_queue_wait_secs: Duration,
    /// Seconds the engine may have work with nothing completing before `/health` answers 503 `stalled`;
    /// it answers `serving` again once something does. A completed step, encode step or LoRA operation
    /// counts, and so does each entry the driver prepares while serving: this bounds one step, or one
    /// entry compile and add (plus reading and stacking an adapter before the first), not a whole
    /// operation. At least 1.
    #[arg(
        long,
        value_name = "SECS",
        default_value_t = DEFAULT_STALL_TIMEOUT_SECS,
        value_parser = parse_stall_timeout
    )]
    pub(crate) stall_timeout_secs: NonZeroUsize,
    /// Largest request body, in MiB, of every route but a chat on a server that takes images. A larger
    /// `Content-Length` is answered 413 before the body is read.
    #[arg(
        long,
        value_name = "MIB",
        default_value_t = DEFAULT_MAX_BODY_MIB,
        value_parser = parse_body_mib
    )]
    pub(crate) max_body_mib: usize,
    /// Largest request body, in MiB, of a chat on a server that takes images (a vision-language model).
    #[arg(
        long,
        value_name = "MIB",
        default_value_t = DEFAULT_MAX_IMAGE_BODY_MIB,
        value_parser = parse_body_mib
    )]
    pub(crate) max_image_body_mib: usize,
    /// Seconds from accept in which the whole request, head and body, must arrive; a client that is still
    /// sending then is answered 408 and closed. At least 1.
    #[arg(
        long,
        value_name = "SECS",
        default_value = "30",
        value_parser = parse_positive_secs
    )]
    pub(crate) request_timeout_secs: Duration,
    /// Seconds one response write (a whole response or one stream frame) may take before the connection
    /// closes, however slowly the reader drains it; at least 1.
    #[arg(
        long,
        value_name = "SECS",
        default_value = "30",
        value_parser = parse_positive_secs
    )]
    pub(crate) write_timeout_secs: Duration,
    /// Seconds in-flight requests get to finish after a shutdown signal; 1 to 86400.
    #[arg(
        long,
        value_name = "SECS",
        default_value = "30",
        value_parser = parse_drain_timeout
    )]
    pub(crate) drain_timeout_secs: ServerDrainTimeout,
    /// File holding the bearer key every `/v1/lora_adapters` request must present. The key is one
    /// RFC 6750 token on its own line; a file keeps it out of `ps`. Without it, administration is open
    /// on a loopback listener and disabled on any other.
    #[arg(long, value_name = "FILE", value_parser = AdminKey::from_file)]
    pub(crate) lora_admin_key_file: Option<AdminKey>,
    /// Request device-side timing from the executor and retain bounded per-dispatch detail. Diagnostic:
    /// it perturbs submission grouping. Off by default, when the server keeps cumulative counters only.
    #[arg(long)]
    pub(crate) device_timing: bool,
    /// With `--device-timing`: most timing steps retained (default 4096).
    #[arg(long, value_name = "N", requires = "device_timing", value_parser = parse_timing_steps)]
    pub(crate) timing_max_steps: Option<usize>,
    /// With `--device-timing`: most per-dispatch records retained across those steps (default 65536).
    #[arg(
        long,
        value_name = "N",
        requires = "device_timing",
        value_parser = parse_timing_dispatch_records
    )]
    pub(crate) timing_max_dispatch_records: Option<usize>,
    /// With `--device-timing`: most timestamp queries in flight at once (default 64).
    #[arg(
        long,
        value_name = "N",
        requires = "device_timing",
        value_parser = parse_timing_queries
    )]
    pub(crate) timing_max_in_flight_queries: Option<usize>,
    /// With `--device-timing`: collect detail for one of every N steps (default 1, every step).
    #[arg(
        long,
        value_name = "N",
        requires = "device_timing",
        value_parser = parse_timing_sample_every
    )]
    pub(crate) timing_sample_every: Option<u32>,
}

impl ServeConfig {
    /// Where the model runs: the width split `--wide-device` names beside `--backend`'s device, else what
    /// `--placement` says.
    pub(crate) fn placement_spec(&self) -> PlacementSpec {
        match (self.wide_device, self.wide_from) {
            (Some(wide), Some(wide_from)) => PlacementSpec::Split(WidthSplit {
                wide,
                wide_step_widths: self.wide_step_widths.unwrap_or(StepWidths::NONE),
                wide_blob_cache: self.wide_blob_cache.clone(),
                narrow: self.backend,
                wide_from,
            }),
            // The command line requires each of the two with the other.
            _ => self.placement.clone(),
        }
    }

    /// The load options the flags name: the chat template override and sidecar projector, when given.
    pub(crate) fn load_options(&self) -> LoadOptions {
        LoadOptions {
            chat_template: ChatTemplateOverride::from_flags(
                self.chat_template.clone(),
                self.chat_template_file.clone(),
            ),
            mmproj: self.mmproj.clone(),
            ..LoadOptions::default()
        }
    }

    /// The resolved off-device hosted weight-table residency policy (`--hosted-weights` / `--low-ram`).
    pub(crate) const fn hosted_residency(&self) -> HostedResidency {
        self.hosted_weights.residency()
    }

    /// The LoRA administration policy for a listener bound to `listener_ip`: the key `--lora-admin-key-file`
    /// named, else loopback-only access, else disabled.
    pub(crate) fn lora_admin_policy(
        &self,
        listener_ip: IpAddr,
    ) -> Result<LoraAdminPolicy, ConfigError> {
        LoraAdminPolicy::from_configured_key(
            listener_ip,
            self.lora_admin_key_file.as_ref().map(AdminKey::as_str),
        )
    }

    /// How long the engine may have work with nothing completing before `/health` calls it stalled.
    pub(crate) fn stall_timeout(&self) -> Duration {
        Duration::from_secs(self.stall_timeout_secs.get() as u64)
    }

    /// The timing the executor is opened with: counters only unless `--device-timing` is given.
    pub(crate) fn telemetry(&self) -> TelemetryConfig {
        if !self.device_timing {
            return TelemetryConfig::CountersOnly;
        }
        let default = DetailedTiming::default_diagnostic();
        TelemetryConfig::Detailed(DetailedTiming {
            sample_every: self.timing_sample_every.unwrap_or(default.sample_every),
            max_retained_steps: self.timing_max_steps.unwrap_or(default.max_retained_steps),
            max_retained_dispatch_records: self
                .timing_max_dispatch_records
                .unwrap_or(default.max_retained_dispatch_records),
            max_in_flight_queries: self
                .timing_max_in_flight_queries
                .unwrap_or(default.max_in_flight_queries),
        })
    }
}

/// Why a command-line value is refused. Each is a startup error.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ConfigError {
    #[error("{spec:?}: expected single, pipeline:ORD,ORD,... or tensor:ORD,ORD,...")]
    PlacementShape { spec: String },
    #[error("the GPU ordinal {raw:?} is not a whole number")]
    Ordinal { raw: String },
    #[error("GPU {ordinal} is named twice")]
    RepeatedGpu { ordinal: usize },
    #[error("a {kind} placement needs at least two GPUs, got {count}")]
    GroupTooSmall { kind: String, count: usize },
    #[error("unknown placement {kind:?}: expected single, pipeline or tensor")]
    UnknownPlacement { kind: String },
    #[error("must be a non-negative whole number, got {raw:?}")]
    Negative { raw: String },
    #[error("is too large, got {raw:?}")]
    TooLarge { raw: String },
    #[error("must be a whole number, got {raw:?}")]
    NotWhole { raw: String },
    #[error("must be greater than zero, got 0")]
    Zero,
    #[error("must be at most {max}, got {value}")]
    AboveMax { max: usize, value: usize },
    #[error(transparent)]
    DrainTimeout(#[from] DrainTimeoutError),
    #[error("{what} {raw:?} is not a positive integer")]
    NotPositive { what: &'static str, raw: String },
    #[error("{raw:?}: expected exact, narrow, or q8_1")]
    MatmulPrecision { raw: String },
    #[error(transparent)]
    KvDtype(#[from] UnknownKvDtype),
    #[error("{spec:?}: expected NGRAM:K")]
    DraftLookupShape { spec: String },
    #[error("{spec:?}: expected PATH:K")]
    DraftModelShape { spec: String },
    #[error("{spec:?}: the model path is empty")]
    EmptyDraftPath { spec: String },
    #[error("cannot read the key file {path:?}: {io}")]
    KeyFileUnreadable { path: String, io: std::io::Error },
    #[error("{path:?}: {refusal}")]
    KeyFile {
        path: String,
        refusal: Box<ConfigError>,
    },
    #[error("the LoRA admin key must be one non-empty RFC 6750 b64token")]
    KeyShape,
    #[error(transparent)]
    Backend(#[from] UnknownBackend),
    #[error("the wide device of a split is named: auto is not one")]
    AutoWideDevice,
    /// A split from one token, which the driver refuses too.
    #[error("{}", InvalidOptions::WideFromOne)]
    WideFromOne,
    #[error("a decode chain needs at least 2 steps, got 1")]
    ChainBelowTwo,
    #[error("{}", InvalidOptions::ChainTooLong)]
    ChainTooLong,
    #[error(transparent)]
    StepWidth(#[from] NotAPowerOfTwo),
}

/// The wide device of a width split: a backend by name, never `auto`.
fn parse_wide_device(raw: &str) -> Result<BackendChoice, ConfigError> {
    match raw.parse::<BackendChoice>()? {
        BackendChoice::Auto => Err(ConfigError::AutoWideDevice),
        named => Ok(named),
    }
}

fn parse_wide_from(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    let from = positive(raw, "the split's step width")?;
    if from == NonZeroUsize::MIN {
        return Err(ConfigError::WideFromOne);
    }
    Ok(from)
}

/// A comma list of step widths, each a power of two.
fn parse_step_widths(raw: &str) -> Result<StepWidths, ConfigError> {
    let widths = raw
        .split(',')
        .map(|width| positive(width, "a step width").map(NonZeroUsize::get))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(StepWidths::new(widths)?)
}

fn parse_placement(spec: &str) -> Result<PlacementSpec, ConfigError> {
    if spec == "single" {
        return Ok(PlacementSpec::Single);
    }
    let (kind, list) = spec
        .split_once(':')
        .ok_or_else(|| ConfigError::PlacementShape { spec: spec.into() })?;
    let mut ordinals = Vec::new();
    for raw in list.split(',') {
        let ordinal: usize = raw
            .trim()
            .parse()
            .map_err(|_| ConfigError::Ordinal { raw: raw.into() })?;
        if ordinals.contains(&ordinal) {
            return Err(ConfigError::RepeatedGpu { ordinal });
        }
        ordinals.push(ordinal);
    }
    if ordinals.len() < 2 {
        return Err(ConfigError::GroupTooSmall {
            kind: kind.into(),
            count: ordinals.len(),
        });
    }
    match kind {
        "pipeline" => Ok(PlacementSpec::Pipeline { ordinals }),
        "tensor" => Ok(PlacementSpec::Tensor { ordinals }),
        other => Err(ConfigError::UnknownPlacement { kind: other.into() }),
    }
}

/// A non-negative whole number. A sign, a fraction, text and an overflow each get their own refusal, so a
/// bad value is never read as some other number.
fn whole_number(raw: &str) -> Result<u64, ConfigError> {
    let value = raw.trim();
    if value.starts_with('-') {
        return Err(ConfigError::Negative { raw: raw.into() });
    }
    value.parse::<u64>().map_err(|error| match error.kind() {
        std::num::IntErrorKind::PosOverflow => ConfigError::TooLarge { raw: raw.into() },
        _ => ConfigError::NotWhole { raw: raw.into() },
    })
}

fn parse_count(raw: &str) -> Result<usize, ConfigError> {
    let value = whole_number(raw)?;
    usize::try_from(value).map_err(|_| ConfigError::TooLarge { raw: raw.into() })
}

fn parse_pending_requests(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the pending request count")
}

/// A body cap in MiB: positive, and small enough that the byte count is exact.
fn parse_body_mib(raw: &str) -> Result<usize, ConfigError> {
    bounded_count(raw, MAX_BODY_MIB)
}

fn parse_positive_secs(raw: &str) -> Result<Duration, ConfigError> {
    match whole_number(raw)? {
        0 => Err(ConfigError::Zero),
        secs => Ok(Duration::from_secs(secs)),
    }
}

fn parse_drain_timeout(raw: &str) -> Result<ServerDrainTimeout, ConfigError> {
    Ok(ServerDrainTimeout::from_secs(whole_number(raw)?)?)
}

/// A positive count no larger than `max`, for the timing bounds: zero would disable what the flag
/// bounds and an unbounded value would defeat the bound.
fn bounded_count(raw: &str, max: usize) -> Result<usize, ConfigError> {
    let value = parse_count(raw)?;
    match value {
        0 => Err(ConfigError::Zero),
        value if value > max => Err(ConfigError::AboveMax { max, value }),
        value => Ok(value),
    }
}

fn parse_timing_steps(raw: &str) -> Result<usize, ConfigError> {
    bounded_count(raw, MAX_TIMING_STEPS)
}

fn parse_timing_dispatch_records(raw: &str) -> Result<usize, ConfigError> {
    bounded_count(raw, MAX_TIMING_DISPATCH_RECORDS)
}

fn parse_timing_queries(raw: &str) -> Result<usize, ConfigError> {
    bounded_count(raw, MAX_TIMING_QUERIES)
}

fn parse_timing_sample_every(raw: &str) -> Result<u32, ConfigError> {
    let value = bounded_count(raw, MAX_TIMING_SAMPLE_EVERY as usize)?;
    Ok(u32::try_from(value).expect("bounded by u32"))
}

fn positive(text: &str, what: &'static str) -> Result<NonZeroUsize, ConfigError> {
    text.trim()
        .parse::<NonZeroUsize>()
        .map_err(|_| ConfigError::NotPositive {
            what,
            raw: text.into(),
        })
}

fn parse_stall_timeout(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the stall timeout")
}

fn parse_rows(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the row count")
}

fn parse_max_seq(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the position count")
}

fn parse_prefill_chunk(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the prefill chunk")
}

fn parse_expert_pool(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the pool row count")
}

fn parse_matmul_precision(raw: &str) -> Result<MatmulPrecision, ConfigError> {
    MatmulPrecision::parse(raw).ok_or_else(|| ConfigError::MatmulPrecision { raw: raw.into() })
}

fn parse_kv_dtype(raw: &str) -> Result<KvDtype, ConfigError> {
    Ok(raw.parse::<KvDtype>()?)
}

fn parse_draft_mtp(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    positive(raw, "the draft length")
}

fn parse_decode_chain_steps(raw: &str) -> Result<NonZeroUsize, ConfigError> {
    let steps = positive(raw, "the decode chain length")?;
    if steps.get() < 2 {
        return Err(ConfigError::ChainBelowTwo);
    }
    if steps.get() > usize::from(u8::MAX) {
        return Err(ConfigError::ChainTooLong);
    }
    Ok(steps)
}

fn parse_draft_lookup(spec: &str) -> Result<PromptLookup, ConfigError> {
    let (ngram, k) = spec
        .split_once(':')
        .ok_or_else(|| ConfigError::DraftLookupShape { spec: spec.into() })?;
    Ok(PromptLookup {
        ngram: positive(ngram, "the n-gram length")?,
        k: positive(k, "the draft length")?,
    })
}

fn parse_draft_model(spec: &str) -> Result<DraftModel, ConfigError> {
    let (path, k) = spec
        .rsplit_once(':')
        .ok_or_else(|| ConfigError::DraftModelShape { spec: spec.into() })?;
    if path.is_empty() {
        return Err(ConfigError::EmptyDraftPath { spec: spec.into() });
    }
    Ok(DraftModel {
        path: path.to_string(),
        k: positive(k, "the draft length")?,
    })
}
