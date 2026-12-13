//! OpenAI-compatible API types (request/response structs) and request-shaping helpers. Request bodies
//! are read by `body`'s rules.

use std::time::{SystemTime, UNIX_EPOCH};

use poot_llm::driver::{AdapterRef, DriverCaps};
use poot_llm::{Sampler, TokenLogprob};

use crate::modality::Modality;
use poot_text::{TextCodec, TextError};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};

use crate::types::{EngineView, GenerationError};
use crate::vision::VisionFault;

mod body;

pub(crate) use body::{Fields, FiniteF32, NAME_CHARS, RequestBody, clipped, parse_request};

/// Sampling knobs shared by `/v1/completions` and `/v1/chat/completions`. All optional; defaults are
/// greedy with no penalties.
pub(crate) struct SamplingParams {
    pub(crate) temperature: f32,
    pub(crate) top_k: usize,
    pub(crate) top_p: f32,
    /// The sampling seed. Absent, the request draws one from the OS ([`SamplingParams::resolve_seed`]);
    /// a given seed makes the request reproducible.
    pub(crate) seed: Option<u64>,
    pub(crate) min_p: f32,
    /// HF/CTRL multiplicative repetition penalty (1.0 = off).
    pub(crate) repetition_penalty: f32,
    pub(crate) presence_penalty: f32,
    pub(crate) frequency_penalty: f32,
    /// OpenAI `logit_bias`: token id (decoded from JSON string keys, per the OpenAI API) -> additive bias.
    pub(crate) logit_bias: std::collections::HashMap<u32, f32>,
}

/// Most `logit_bias` entries a request may carry: the bias is applied to the logits at every token on
/// the engine thread, so its size is paid per token.
pub(crate) const MAX_LOGIT_BIAS_ENTRIES: usize = 10_000;

/// Parse an OpenAI `logit_bias` key as an unsigned decimal `u32` token id (ASCII digits only).
fn parse_logit_bias_key(key: &str) -> Option<u32> {
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    key.parse::<u32>().ok()
}

impl SamplingParams {
    fn read(fields: &mut Fields) -> Result<Self, Refused> {
        let mut logit_bias = std::collections::HashMap::new();
        if let Some(raw_bias) = fields.take("logit_bias") {
            let serde_json::Value::Object(map) = raw_bias else {
                return Err(fields.wrong("logit_bias", "expected a map"));
            };
            let entries = map.len();
            if entries > MAX_LOGIT_BIAS_ENTRIES {
                return Err(Refused::invalid(format!(
                    "`logit_bias` has {entries} entries: the limit is {MAX_LOGIT_BIAS_ENTRIES}"
                )));
            }
            logit_bias.reserve(entries);
            for (key, value) in map {
                let id = parse_logit_bias_key(&key).ok_or_else(|| {
                    Refused::invalid(format!(
                        "`logit_bias` key {:?} is not a valid token id",
                        clipped(&key, NAME_CHARS)
                    ))
                })?;
                let FiniteF32(bias) =
                    serde_json::from_value(value).map_err(|e| fields.wrong("logit_bias", e))?;
                if logit_bias.insert(id, bias).is_some() {
                    return Err(Refused::invalid(format!(
                        "`logit_bias` has duplicate token id {id}"
                    )));
                }
            }
        }
        let temperature = fields.optional_f32("temperature")?.unwrap_or(0.0);
        if temperature < 0.0 {
            return Err(Refused::invalid(format!(
                "`temperature`: must be >= 0 (got {temperature})"
            )));
        }
        let top_k = fields.optional("top_k")?.unwrap_or(0);
        let top_p = fields.optional_f32("top_p")?.unwrap_or(1.0);
        if !(0.0..=1.0).contains(&top_p) {
            return Err(Refused::invalid(format!(
                "`top_p`: must be in [0, 1] (got {top_p})"
            )));
        }
        let seed = fields.optional("seed")?;
        let min_p = fields.optional_f32("min_p")?.unwrap_or(0.0);
        if !(0.0..=1.0).contains(&min_p) {
            return Err(Refused::invalid(format!(
                "`min_p`: must be in [0, 1] (got {min_p})"
            )));
        }
        let repetition_penalty = fields.optional_f32("repetition_penalty")?.unwrap_or(1.0);
        if repetition_penalty <= 0.0 {
            return Err(Refused::invalid(format!(
                "`repetition_penalty`: must be > 0 (got {repetition_penalty})"
            )));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            seed,
            min_p,
            repetition_penalty,
            presence_penalty: fields.optional_f32("presence_penalty")?.unwrap_or(0.0),
            frequency_penalty: fields.optional_f32("frequency_penalty")?.unwrap_or(0.0),
            logit_bias,
        })
    }

    /// Refuse a request whose sampling knobs exceed per-token caps or reference out-of-range
    /// vocabulary token ids.
    pub(crate) fn check(&self, vocab: usize) -> Result<(), Refused> {
        let entries = self.logit_bias.len();
        if entries > MAX_LOGIT_BIAS_ENTRIES {
            return Err(Refused::invalid(format!(
                "`logit_bias` has {entries} entries: the limit is {MAX_LOGIT_BIAS_ENTRIES}"
            )));
        }
        if let Some(&id) = self.logit_bias.keys().find(|&&id| id as usize >= vocab) {
            return Err(Refused::invalid(format!(
                "`logit_bias` token id {id} is out of range for vocabulary size {vocab}"
            )));
        }
        Ok(())
    }

    /// The seed of the request: the one it gave, else one drawn from the OS, so two unseeded requests
    /// sample differently. Draw once per request; its choices are offset from it.
    pub(crate) fn resolve_seed(&self) -> Result<u64, ApiError> {
        if let Some(seed) = self.seed {
            return Ok(seed);
        }
        Ok(u64::from_le_bytes(os_random()?))
    }
}

/// `N` bytes from the OS random source.
fn os_random<const N: usize>() -> Result<[u8; N], ApiError> {
    let mut bytes = [0u8; N];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| ApiError::RandomSource)?;
    Ok(bytes)
}

/// Build a sampler from the request's optional fields (default greedy). A positive temperature
/// enables the temperature/top-k/top-p/min-p draw; penalties and logit_bias apply on either path. The
/// caller seeds each choice's stream with [`Sampler::reseed`] from [`SamplingParams::resolve_seed`].
pub(crate) fn sampler_of(p: &SamplingParams) -> Sampler {
    let base = if p.temperature <= 0.0 {
        Sampler::greedy()
    } else {
        Sampler::new(p.temperature, p.top_k, p.top_p, 0)
    };
    base.with_penalties(
        p.repetition_penalty,
        p.presence_penalty,
        p.frequency_penalty,
    )
    .with_min_p(p.min_p)
    .with_logit_bias(p.logit_bias.clone())
}

/// Resolve a request's `lora_adapter` extension field (see [`CompletionReq::lora_adapter`]/
/// [`ChatReq::lora_adapter`]) at the HTTP layer, before the `Job` reaches the engine. `None` (absent or
/// `null`) is [`AdapterRef::Base`], so such a request behaves the same whether or not adapters are
/// loaded. A named adapter is a hard error unless the engine has loaded it: a typo must not silently
/// serve the un-adapted model, and a driver with no adapter generation (`caps.lora` is `None`) has
/// nothing to select from.
pub(crate) fn resolve_lora_adapter(
    view: &EngineView,
    name: &Option<String>,
) -> Result<AdapterRef, Refused> {
    let Some(name) = name.as_deref() else {
        return Ok(AdapterRef::Base);
    };
    let shown = clipped(name, NAME_CHARS);
    if view.caps().lora.is_none() {
        return Err(Refused::invalid(format!(
            "unknown lora_adapter {shown:?}: no adapter is loaded"
        )));
    }
    view.adapter(name).ok_or_else(|| {
        Refused::invalid(format!(
            "unknown lora_adapter {shown:?}: no loaded adapter has that name"
        ))
    })
}

/// The OpenAI chat `logprobs` object of the per-token records: a `content` array giving each token id its
/// surface bytes (the vocabulary piece, so a word-initial SentencePiece token keeps its leading
/// space) and the text of those bytes. Records are truncated to `limit` so they align with the returned
/// (possibly stop-trimmed) text.
pub(crate) fn chat_logprobs_json(
    text: &TextCodec,
    records: &[TokenLogprob],
    limit: usize,
) -> serde_json::Value {
    let entry = |id: u32, logprob: f32| -> serde_json::Value {
        let bytes = text.token_bytes(id);
        let piece = String::from_utf8_lossy(&bytes);
        serde_json::json!({ "token": piece, "logprob": logprob, "bytes": bytes })
    };
    let content: Vec<serde_json::Value> = records
        .iter()
        .take(limit)
        .map(|r| {
            let mut e = entry(r.token, r.logprob);
            let top: Vec<serde_json::Value> = r.top.iter().map(|&(id, lp)| entry(id, lp)).collect();
            e["top_logprobs"] = serde_json::Value::Array(top);
            e
        })
        .collect();
    serde_json::json!({ "content": content })
}

/// The `/v1/completions` `logprobs` object, OpenAI's legacy completions shape: parallel `tokens`,
/// `token_logprobs`, `top_logprobs` (a token-to-logprob map per token) and `text_offset`, the
/// characters of the tokens before each one. Token texts and truncation as in [`chat_logprobs_json`];
/// alternatives that spell the same text keep the more probable one.
pub(crate) fn completion_logprobs_json(
    text: &TextCodec,
    records: &[TokenLogprob],
    limit: usize,
) -> serde_json::Value {
    let piece = |id: u32| String::from_utf8_lossy(&text.token_bytes(id)).into_owned();
    let records = &records[..records.len().min(limit)];
    let tokens: Vec<String> = records.iter().map(|r| piece(r.token)).collect();
    let text_offset: Vec<usize> = tokens
        .iter()
        .scan(0, |at, token| {
            let start = *at;
            *at += token.chars().count();
            Some(start)
        })
        .collect();
    let token_logprobs: Vec<f32> = records.iter().map(|r| r.logprob).collect();
    let top_logprobs: Vec<serde_json::Map<String, serde_json::Value>> = records
        .iter()
        .map(|r| {
            let mut map = serde_json::Map::new();
            // Most probable first, so the first of two equal texts stays.
            for &(id, logprob) in &r.top {
                map.entry(piece(id))
                    .or_insert_with(|| serde_json::json!(logprob));
            }
            map
        })
        .collect();
    serde_json::json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

/// What kind of refusal a request met before it ran: it decides the OpenAI error `type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalKind {
    /// Valid JSON the server cannot serve as asked: a field out of range, a constraint that does not
    /// compile, an adapter that is not loaded.
    InvalidRequest,
    /// A content part nothing here can take. An explicit refusal, not a silent ignore: the part would
    /// otherwise be dropped and the model would answer a different request than the one sent.
    UnsupportedCapability,
}

/// A request refused before it runs: the client's to fix, so always a 400.
#[derive(Debug, thiserror::Error)]
#[error("{reason}")]
pub(crate) struct Refused {
    pub(crate) kind: RefusalKind,
    pub(crate) reason: String,
}

impl Refused {
    pub(crate) fn invalid(reason: impl std::fmt::Display) -> Self {
        Self {
            kind: RefusalKind::InvalidRequest,
            reason: reason.to_string(),
        }
    }

    /// A refusal whose cause chain is named once, in the message.
    pub(crate) fn invalid_cause(error: &(dyn std::error::Error + 'static)) -> Self {
        Self {
            kind: RefusalKind::InvalidRequest,
            reason: poot_runtime_common::error_chain(error),
        }
    }
}

/// Why a model route produced no response body. Every variant's HTTP status and OpenAI error `type` come
/// from the variant and the typed cause it carries ([`ApiError::status_and_type`]).
#[derive(Debug, thiserror::Error)]
pub(crate) enum ApiError {
    #[error(transparent)]
    Refused(#[from] Refused),
    /// The generation or encode job did not complete.
    #[error(transparent)]
    Generation(#[from] GenerationError),
    /// The vision thread could not lower the request's images.
    #[error("the image front end failed: {0}")]
    ImageFrontEnd(VisionFault),
    /// The text services failed on text the server produced.
    #[error(transparent)]
    Text(#[from] TextError),
    #[error("serializing the response")]
    Serialize(#[from] serde_json::Error),
    #[error("the OS random source failed")]
    RandomSource,
}

impl ApiError {
    pub(crate) fn status_and_type(&self) -> (u16, &'static str) {
        match self {
            ApiError::Refused(refused) => (
                400,
                match refused.kind {
                    RefusalKind::InvalidRequest => "invalid_request_error",
                    RefusalKind::UnsupportedCapability => "unsupported_capability",
                },
            ),
            ApiError::Generation(error) => (error.stream_status(), error.error_type()),
            ApiError::ImageFrontEnd(_) => (500, "image_front_end_error"),
            ApiError::Text(_) | ApiError::Serialize(_) | ApiError::RandomSource => {
                (500, "server_error")
            }
        }
    }
}

/// The modality an OpenAI content-part `type` needs a front end for. `None` for a part type this server
/// does not know.
fn part_modality(part_type: &str) -> Option<Modality> {
    match part_type {
        "image_url" | "image" | "input_image" => Some(Modality::Image),
        "video_url" | "video" | "input_video" => Some(Modality::Video),
        "input_audio" | "audio_url" | "audio" => Some(Modality::Audio),
        _ => None,
    }
}

/// Whether a content-part `type` names an image.
pub(crate) fn is_image_part(part_type: &str) -> bool {
    part_modality(part_type) == Some(Modality::Image)
}

/// Refuse a chat request that carries a content part nothing here can take, before any generation work.
/// An image needs the image front end of a vision-language checkpoint (`image_front_end`); the other
/// modalities and an unknown part type are refused for every model.
pub(crate) fn reject_unsupported_modality(
    image_front_end: bool,
    req: &ChatReq,
) -> Result<(), Refused> {
    for part_type in req.messages.iter().flat_map(|msg| &msg.non_text_parts) {
        let modality = part_modality(part_type);
        let missing = match modality {
            Some(Modality::Image) if image_front_end => continue,
            Some(Modality::Image) => "the loaded model has no image front end",
            Some(_) => "this server has no front end for it",
            None => "the part type is not one this server knows",
        };
        let input = modality.map_or("content", Modality::name);
        let shown = clipped(part_type, NAME_CHARS);
        return Err(Refused {
            kind: RefusalKind::UnsupportedCapability,
            reason: format!(
                "unsupported capability: {input} input (content part {shown:?}) is not supported by the loaded model: {missing}"
            ),
        });
    }
    Ok(())
}

/// Refuse `n` choices the engine has no rows to run at once: each choice is one job, and a request is
/// answered only when every choice is, so more choices than rows could never all be served together.
pub(crate) fn check_choices(n: usize, caps: &DriverCaps) -> Result<(), Refused> {
    if caps.row_counts.is_empty() {
        return Err(Refused::invalid(
            "this model serves embeddings and rerank only: it generates no text",
        ));
    }
    if n > caps.rows.get() {
        return Err(Refused::invalid(format!(
            "n = {n} choices exceed the engine's {} rows: each choice is one concurrent job",
            caps.rows
        )));
    }
    Ok(())
}

/// Most strings a `guided_choice` list may carry: each step narrows the live range across the
/// vocabulary, so keeping the sorted choice table small bounds step latency.
pub(crate) const MAX_GUIDED_CHOICES: usize = 1024;
/// Longest `guided_regex` pattern accepted, in bytes. The compiled automaton is bounded separately
/// (`poot-text`), so this only keeps the request itself small.
const MAX_GUIDED_PATTERN_BYTES: usize = 4096;
/// Longest `guided_grammar` (GBNF source) accepted, in bytes.
const MAX_GUIDED_GRAMMAR_BYTES: usize = 16 * 1024;
/// Longest `guided_json` / `response_format` schema accepted, in bytes of its JSON text.
const MAX_GUIDED_SCHEMA_BYTES: usize = 16 * 1024;

/// Refuse a guided-decoding input longer than its cap, before any compile work.
fn check_guided_len(field: &str, len: usize, max: usize) -> Result<(), Refused> {
    if len > max {
        return Err(Refused::invalid(format!(
            "{field} is {len} bytes long: the limit is {max}"
        )));
    }
    Ok(())
}

/// The fields of a request that constrain what is decoded, the same on both generation routes. All
/// optional; [`apply_guided`] ranks them.
#[derive(Default)]
pub(crate) struct Constraints {
    /// guided decoding (vLLM extension): the output is exactly one of these strings.
    pub(crate) guided_choice: Option<Vec<String>>,
    /// guided decoding (vLLM extension): the output matches this regex.
    pub(crate) guided_regex: Option<String>,
    /// guided decoding (vLLM extension): the output matches this GBNF context-free grammar.
    pub(crate) guided_grammar: Option<String>,
    /// guided decoding (vLLM extension): the output conforms to this JSON Schema.
    pub(crate) guided_json: Option<serde_json::Value>,
    /// OpenAI structured outputs: `{"type":"json_schema","json_schema":{"schema":{..}}}` enforces that
    /// schema (same constraint as `guided_json`); `{"type":"json_object"}` enforces well-formed JSON;
    /// `{"type":"text"}` is unconstrained. Lower precedence than the explicit `guided_*` fields.
    pub(crate) response_format: Option<ResponseFormat>,
}

impl Constraints {
    fn read(fields: &mut Fields) -> Result<Self, Refused> {
        Ok(Self {
            guided_choice: fields.optional("guided_choice")?,
            guided_regex: fields.optional("guided_regex")?,
            guided_grammar: fields.optional("guided_grammar")?,
            guided_json: fields
                .optional::<serde_json::Map<String, serde_json::Value>>("guided_json")?
                .map(serde_json::Value::Object),
            response_format: ResponseFormat::read(fields)?,
        })
    }

    /// Each constraint by name and whether it would shape the output: what `ignore_eos` contradicts. A
    /// `response_format` of plain text shapes nothing.
    fn shaping(&self) -> [(&'static str, bool); 5] {
        let constrains = self
            .response_format
            .as_ref()
            .is_some_and(|format| *format != ResponseFormat::Text);
        [
            ("`guided_choice`", self.guided_choice.is_some()),
            ("`guided_regex`", self.guided_regex.is_some()),
            ("`guided_grammar`", self.guided_grammar.is_some()),
            ("`guided_json`", self.guided_json.is_some()),
            ("`response_format`", constrains),
        ]
    }
}

/// Apply a request's decoding constraint to the sampler (specs 040 / 043 / 044). `forced`, the calls a
/// chat's `tool_choice` forces ([`resolve_forced_tools`]), comes first. Then `guided_choice` (a non-empty
/// string list) constrains output to one of those strings; `guided_regex` to a regex; `guided_grammar` to
/// a GBNF grammar; `guided_json` to a JSON Schema; OpenAI `response_format` (`{type: json_schema,
/// json_schema: {schema}}`) to the same JSON-Schema constraint, and `{type: json_object}` to a free-JSON
/// constraint. Precedence: forced tools, choice, regex, grammar, guided_json, then response_format.
pub(crate) fn apply_guided(
    sampler: Sampler,
    text: &poot_text::TextCodec,
    constraints: &Constraints,
    forced: Option<&[(String, serde_json::Value)]>,
) -> Result<Sampler, Refused> {
    let Constraints {
        guided_choice,
        guided_regex,
        guided_grammar,
        guided_json,
        response_format,
    } = constraints;
    // A constraint the text services cannot build is the client's: it is built from the request alone.
    let refuse = |error: TextError| Refused::invalid_cause(&error);
    // OpenAI `tool_choice` forcing (highest precedence): when the client requires a specific tool (or
    // any tool), the model's tool-call codec constrains the output to exactly one schema-conforming call
    // in its own markup. A model whose codec cannot be forced falls through to the model + template.
    if let Some(forced) = forced
        && let Some(constraint) = text.forced_tool_constraint(forced).map_err(refuse)?
    {
        return Ok(sampler.with_constraint(constraint));
    }
    if let Some(choices) = guided_choice.as_ref().filter(|c| !c.is_empty()) {
        if choices.len() > MAX_GUIDED_CHOICES {
            return Err(Refused::invalid(format!(
                "`guided_choice` has {} entries: the limit is {MAX_GUIDED_CHOICES}",
                choices.len()
            )));
        }
        return Ok(sampler.with_constraint(text.build_choice_constraint(choices).map_err(refuse)?));
    }
    if let Some(pattern) = guided_regex.as_ref().filter(|p| !p.is_empty()) {
        check_guided_len("guided_regex", pattern.len(), MAX_GUIDED_PATTERN_BYTES)?;
        return Ok(sampler.with_constraint(text.build_regex_constraint(pattern).map_err(refuse)?));
    }
    if let Some(gbnf) = guided_grammar.as_ref().filter(|g| !g.is_empty()) {
        check_guided_len("guided_grammar", gbnf.len(), MAX_GUIDED_GRAMMAR_BYTES)?;
        return Ok(sampler.with_constraint(text.build_grammar_constraint(gbnf).map_err(refuse)?));
    }
    if let Some(schema) = guided_json {
        check_guided_len(
            "guided_json",
            schema.to_string().len(),
            MAX_GUIDED_SCHEMA_BYTES,
        )?;
        return Ok(sampler.with_constraint(text.build_json_constraint(schema).map_err(refuse)?));
    }
    // OpenAI structured outputs (the standard field clients send, vs poot's `guided_json` extension).
    if let Some(rf) = response_format {
        match rf {
            ResponseFormat::JsonSchema(schema) => {
                check_guided_len(
                    "response_format schema",
                    schema.to_string().len(),
                    MAX_GUIDED_SCHEMA_BYTES,
                )?;
                return Ok(
                    sampler.with_constraint(text.build_json_constraint(schema).map_err(refuse)?)
                );
            }
            ResponseFormat::JsonObject => {
                return Ok(
                    sampler.with_constraint(text.build_json_object_constraint().map_err(refuse)?)
                );
            }
            ResponseFormat::Text => {}
        }
    }
    Ok(sampler)
}

/// What an OpenAI `response_format` object asks the sampler to enforce.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ResponseFormat {
    /// `{"type": "text"}`: no constraint.
    Text,
    /// `{"type": "json_object"}`: constrain to any well-formed JSON value of arbitrary depth (the
    /// pushdown acceptor; the regex/DFA engine cannot count brackets).
    JsonObject,
    /// `{"type": "json_schema", ...}`: constrain to this JSON Schema (a byte-DFA via `guided_json`).
    JsonSchema(serde_json::Value),
}

impl ResponseFormat {
    fn read(fields: &mut Fields) -> Result<Option<Self>, Refused> {
        let Some(mut rf) = fields.object("response_format")? else {
            return Ok(None);
        };
        let kind: String = rf.required("type")?;
        let out = match kind.as_str() {
            "text" => Self::Text,
            "json_object" => Self::JsonObject,
            "json_schema" => {
                let mut js = rf.object("json_schema")?.ok_or_else(|| {
                    Refused::invalid("missing field `response_format.json_schema`")
                })?;
                js.optional::<String>("name")?;
                js.optional::<String>("description")?;
                js.optional::<bool>("strict")?;
                let schema: serde_json::Map<String, serde_json::Value> = js.required("schema")?;
                js.finish()?;
                Self::JsonSchema(serde_json::Value::Object(schema))
            }
            other => {
                let shown = clipped(other, NAME_CHARS);
                return Err(Refused::invalid(format!(
                    "unknown response_format type {shown:?}"
                )));
            }
        };
        rf.finish()?;
        Ok(Some(out))
    }
}

/// Parsed OpenAI `tool_choice` mode.
enum ToolChoice<'a> {
    Unforced,
    Required,
    Named(&'a str),
}

/// Validate an OpenAI `tool_choice` value (`"auto"`, `"none"`, `"required"`, or
/// `{"type":"function","function":{"name":...}}`).
fn parse_tool_choice(choice: &serde_json::Value) -> Result<ToolChoice<'_>, Refused> {
    match choice {
        serde_json::Value::String(s) => match s.as_str() {
            "required" => Ok(ToolChoice::Required),
            "auto" | "none" => Ok(ToolChoice::Unforced),
            other => {
                let shown = clipped(other, NAME_CHARS);
                Err(Refused::invalid(format!("unknown tool_choice {shown:?}")))
            }
        },
        serde_json::Value::Object(obj) => {
            for (key, value) in obj {
                if !value.is_null() && key != "type" && key != "function" {
                    return Err(Refused::invalid(format!(
                        "unsupported field `tool_choice.{}`",
                        clipped(key, NAME_CHARS)
                    )));
                }
            }
            match obj.get("type") {
                Some(serde_json::Value::String(kind)) if kind == "function" => {}
                Some(serde_json::Value::String(other)) => {
                    return Err(Refused::invalid(format!(
                        "unsupported `tool_choice.type` {:?}: expected \"function\"",
                        clipped(other, NAME_CHARS)
                    )));
                }
                Some(_) => {
                    return Err(Refused::invalid("`tool_choice.type` must be \"function\""));
                }
                None => {
                    return Err(Refused::invalid(
                        "tool_choice object needs `type: \"function\"`",
                    ));
                }
            }
            let func = obj
                .get("function")
                .and_then(|f| f.as_object())
                .ok_or_else(|| Refused::invalid("tool_choice object needs a `function` object"))?;
            for (key, value) in func {
                if !value.is_null() && key != "name" {
                    return Err(Refused::invalid(format!(
                        "unsupported field `tool_choice.function.{}`",
                        clipped(key, NAME_CHARS)
                    )));
                }
            }
            let name = func
                .get("name")
                .and_then(|n| n.as_str())
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    Refused::invalid("tool_choice object needs a non-empty string `function.name`")
                })?;
            Ok(ToolChoice::Named(name))
        }
        _ => Err(Refused::invalid(
            "tool_choice must be a string or a function object",
        )),
    }
}

/// Validate one entry of the OpenAI `tools` array and return its `(name, parameters)` pair.
/// Accepts the wrapped `{"type":"function","function":{"name":..,"parameters":..}}` shape and
/// the bare `{"name":..,"parameters":..}` shape.
fn parse_tool_entry(
    index: usize,
    entry: &serde_json::Value,
) -> Result<(&str, serde_json::Value), Refused> {
    let obj = entry
        .as_object()
        .ok_or_else(|| Refused::invalid(format!("`tools[{index}]`: must be a JSON object")))?;
    let has_type = match obj.get("type") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::String(kind)) if kind == "function" => true,
        Some(serde_json::Value::String(other)) => {
            return Err(Refused::invalid(format!(
                "`tools[{index}].type`: unsupported tool type {:?} (expected \"function\")",
                clipped(other, NAME_CHARS)
            )));
        }
        Some(_) => {
            return Err(Refused::invalid(format!(
                "`tools[{index}].type`: must be \"function\""
            )));
        }
    };
    let func = match obj.get("function") {
        Some(value) => value.as_object().ok_or_else(|| {
            Refused::invalid(format!("`tools[{index}].function`: must be a JSON object"))
        })?,
        None if has_type => {
            return Err(Refused::invalid(format!(
                "`tools[{index}]`: missing field `function`"
            )));
        }
        None => obj,
    };
    let name = func
        .get("name")
        .and_then(|n| n.as_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            Refused::invalid(format!(
                "`tools[{index}]`: tool function needs a non-empty string `name`"
            ))
        })?;
    if let Some(description) = func.get("description")
        && !description.is_null()
        && !description.is_string()
    {
        return Err(Refused::invalid(format!(
            "`tools[{index}]`: `description` must be a string"
        )));
    }
    let params = match func.get("parameters") {
        None | Some(serde_json::Value::Null) => {
            serde_json::json!({ "type": "object", "properties": {} })
        }
        Some(value) if value.is_object() => value.clone(),
        Some(_) => {
            return Err(Refused::invalid(format!(
                "`tools[{index}]`: `parameters` must be a JSON object"
            )));
        }
    };
    Ok((name, params))
}

/// Resolve OpenAI `tool_choice` + `tools` into the `(name, parameter-schema)` list the reply is
/// forced to call, or `None` when no forcing applies (`"auto"`/`"none"`/absent). `"required"` forces
/// any one of the tools; `{"type":"function","function":{"name":X}}` forces that named tool. Errors
/// (client-side) when forcing is requested but no matching tool is provided, or when any `tools`
/// entry or `tool_choice` value is malformed. A `tools` entry is
/// `{"type":"function","function":{"name":..,"parameters":..}}`; a bare
/// `{"name":..,"parameters":..}` is also accepted.
pub(crate) fn resolve_forced_tools(
    tools: &Option<serde_json::Value>,
    tool_choice: &Option<serde_json::Value>,
) -> Result<Option<Vec<(String, serde_json::Value)>>, Refused> {
    let parsed_tools = match tools {
        Some(serde_json::Value::Array(arr)) => Some(
            arr.iter()
                .enumerate()
                .map(|(index, entry)| parse_tool_entry(index, entry))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Some(_) => {
            return Err(Refused::invalid("`tools` must be an array of tool objects"));
        }
        None => None,
    };
    let Some(choice) = tool_choice else {
        return Ok(None);
    };
    // Forcing mode: all tools (`"required"`) or one named function.
    let named: Option<&str> = match parse_tool_choice(choice)? {
        ToolChoice::Unforced => return Ok(None),
        ToolChoice::Required => None,
        ToolChoice::Named(name) => Some(name),
    };
    let entries = parsed_tools
        .filter(|entries| !entries.is_empty())
        .ok_or_else(|| {
            Refused::invalid("tool_choice forces a tool call but no tools were provided")
        })?;
    let mut out = Vec::new();
    for (name, params) in entries {
        if let Some(want) = named
            && name != want
        {
            continue;
        }
        out.push((name.to_string(), params));
    }
    if out.is_empty() {
        return Err(Refused::invalid(
            "tool_choice names a function that is not present in `tools`",
        ));
    }
    Ok(Some(out))
}

pub(crate) fn default_max() -> usize {
    64
}
/// Upper bound on requested generation length. An engine sizes a KV-cache allocation as
/// `prompt_len + max_new + 1` from the request, so an unbounded value is an allocation abort
/// (`max_tokens = 999999999999` asks for a multi-TB buffer) or, near `usize::MAX`, an overflow of that
/// arithmetic into an undersized buffer.
pub(crate) const MAX_NEW_TOKENS_CAP: usize = 32_768;

/// The one bound on a requested generation length: the request value, clamped to
/// [`MAX_NEW_TOKENS_CAP`]. Clamped, not rejected, like `clamp_n`. Both `ChatReq` and `CompletionReq`
/// resolve their `effective_max_tokens` through it, so the value handed to `submit` is bounded before
/// any engine sizes a KV allocation from it.
pub(crate) fn bound_max_tokens(requested: usize) -> usize {
    requested.min(MAX_NEW_TOKENS_CAP)
}

/// Upper bound on OpenAI `n` (card 224): the fan-out loop in `handle_completion`/`handle_chat`/
/// `stream_chat` runs `n` sequential generations and pre-sizes a `Vec` to `n`, so an unclamped `n`
/// is an unbounded-resource DoS.
pub(crate) const MAX_CHOICES: usize = 128;

/// Clamp OpenAI `n` to `[1, MAX_CHOICES]`. Clamped, not rejected, matching OpenAI's silent capping.
pub(crate) fn clamp_n(n: usize) -> usize {
    n.clamp(1, MAX_CHOICES)
}

/// Upper bound on `logprobs` / `top_logprobs` (card 224). The fields are documented "(0-20)" as in
/// OpenAI but were not enforced, and `record_logprobs` (poot-llm) allocates
/// `Vec::with_capacity(k + 2)` per generated token, so an unclamped `k` is a per-token allocation DoS.
pub(crate) const MAX_LOGPROBS: usize = 20;

/// Clamp `logprobs`/`top_logprobs` to `[0, MAX_LOGPROBS]` (OpenAI's own documented range).
pub(crate) fn clamp_logprobs(k: usize) -> usize {
    k.min(MAX_LOGPROBS)
}

/// Upper bound on client-supplied `stop` sequences. Each generated token runs an `O(stops * text)`
/// scan per active slot (the loop's `StopScanner`), so an unbounded `stop` array is a per-token CPU DoS: a ~64MB body of short strings
/// pins a worker doing millions of `contains` per token for up to `MAX_NEW_TOKENS_CAP` tokens. OpenAI
/// caps `stop` at 4; 16 leaves headroom. Truncated, not rejected, like `clamp_n`/`clamp_logprobs`.
pub(crate) const MAX_STOP_SEQUENCES: usize = 16;
/// Longest single `stop` string, in bytes; a longer one is a 400. The scan is `O(bytes)` per token.
pub(crate) const MAX_STOP_BYTES: usize = 1024;
/// Most bytes all of a request's kept `stop` strings may hold together; more is a 400.
pub(crate) const MAX_TOTAL_STOP_BYTES: usize = 4096;

/// OpenAI's `stop` is a string or an array of strings; accept either.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Stop {
    One(String),
    Many(Vec<String>),
}
impl Stop {
    /// The untrusted-input chokepoint for every `stop` consumer: truncate to `MAX_STOP_SEQUENCES` and
    /// refuse a string over `MAX_STOP_BYTES` or kept strings over `MAX_TOTAL_STOP_BYTES` here, so the
    /// per-token scan is bounded once at the boundary (engine-derived chat-template stops appended
    /// downstream are few and trusted).
    pub(crate) fn list(opt: &Option<Stop>) -> Result<Vec<String>, Refused> {
        let mut v = match opt {
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
            None => Vec::new(),
        };
        v.truncate(MAX_STOP_SEQUENCES);
        if let Some(long) = v.iter().find(|stop| stop.len() > MAX_STOP_BYTES) {
            return Err(Refused::invalid(format!(
                "a `stop` string is {} bytes long: the limit is {MAX_STOP_BYTES}",
                long.len()
            )));
        }
        let total: usize = v.iter().map(String::len).sum();
        if total > MAX_TOTAL_STOP_BYTES {
            return Err(Refused::invalid(format!(
                "`stop` strings total {total} bytes: the limit is {MAX_TOTAL_STOP_BYTES}"
            )));
        }
        Ok(v)
    }
}

/// OpenAI `stream_options`: opt-in streaming extras. The one supported option is `include_usage`,
/// which asks for a final usage chunk before `[DONE]`.
pub(crate) struct StreamOptions {
    pub(crate) include_usage: Option<bool>,
}

impl StreamOptions {
    fn read(fields: &mut Fields) -> Result<Option<Self>, Refused> {
        let Some(mut options) = fields.object("stream_options")? else {
            return Ok(None);
        };
        let include_usage = options.optional("include_usage")?;
        // No chunk carries OpenAI's random `obfuscation` padding.
        options.only("include_obfuscation", serde_json::json!(false))?;
        options.finish()?;
        Ok(Some(Self { include_usage }))
    }
}

/// Whether a stream ends with the usage chunk ([`stream_receipt`](crate::handlers::stream_receipt)):
/// only for `include_usage: true`, as in OpenAI's API.
pub(crate) fn wants_stream_usage(stream_options: &Option<StreamOptions>) -> bool {
    stream_options.as_ref().and_then(|o| o.include_usage) == Some(true)
}

pub(crate) struct CompletionReq {
    pub(crate) prompt: String,
    pub(crate) max_tokens: usize,
    pub(crate) stream: bool,
    /// OpenAI streaming extras ([`wants_stream_usage`]).
    pub(crate) stream_options: Option<StreamOptions>,
    pub(crate) sampling: SamplingParams,
    pub(crate) stop: Option<Stop>,
    /// vLLM's `ignore_eos`: generate to `max_tokens` whatever the model samples ([`check_ignore_eos`]). Absent
    /// or `false` is the request as it always was.
    pub(crate) ignore_eos: bool,
    /// legacy completions `logprobs`: when set, include that many top alternatives per token.
    pub(crate) logprobs: Option<usize>,
    pub(crate) constraints: Constraints,
    /// OpenAI `n`: how many independent completions to return (default 1).
    pub(crate) n: usize,
    /// poot extension (spec 248, epic 129 B8): select a loaded LoRA adapter by name. Resolved to an
    /// adapter selection by [`resolve_lora_adapter`] before the job reaches the engine; an unknown name
    /// is a 400, not a fallback to the un-adapted base (and no adapter is loaded yet). Absent or `null`
    /// means no adapter.
    pub(crate) lora_adapter: Option<String>,
}

impl RequestBody for CompletionReq {
    fn read(fields: &mut Fields) -> Result<Self, Refused> {
        let n = fields.optional("n")?.unwrap_or(1);
        // A completion's text is the generated text: the prompt is never echoed in front of it.
        fields.only("echo", serde_json::json!(false))?;
        // Every candidate generated is returned: there is no larger set the best are picked from.
        fields.only("best_of", serde_json::json!(clamp_n(n)))?;
        Ok(Self {
            prompt: fields.required("prompt")?,
            max_tokens: fields.optional("max_tokens")?.unwrap_or_else(default_max),
            stream: fields.optional("stream")?.unwrap_or(false),
            stream_options: StreamOptions::read(fields)?,
            sampling: SamplingParams::read(fields)?,
            stop: fields.optional("stop")?,
            ignore_eos: fields.optional("ignore_eos")?.unwrap_or(false),
            logprobs: fields.optional("logprobs")?,
            constraints: Constraints::read(fields)?,
            n,
            lora_adapter: fields.optional("lora_adapter")?,
        })
    }
}

pub(crate) struct ChatReq {
    pub(crate) messages: Vec<ChatMsg>,
    pub(crate) max_tokens: usize,
    /// OpenAI's newer chat field, superseding the deprecated `max_tokens` for chat completions. When
    /// present it wins; see [`ChatReq::effective_max_tokens`].
    pub(crate) max_completion_tokens: Option<usize>,
    pub(crate) stream: bool,
    /// OpenAI streaming extras ([`wants_stream_usage`]).
    pub(crate) stream_options: Option<StreamOptions>,
    pub(crate) sampling: SamplingParams,
    pub(crate) stop: Option<Stop>,
    /// vLLM's `ignore_eos`: generate to the token cap whatever the model samples ([`check_ignore_eos`]). Absent
    /// or `false` is the request as it always was.
    pub(crate) ignore_eos: bool,
    /// OpenAI chat `logprobs`: when true, return the chosen tokens' log-probabilities.
    pub(crate) logprobs: bool,
    /// OpenAI chat `top_logprobs` (0-20): how many alternatives to include per token (requires `logprobs`).
    pub(crate) top_logprobs: Option<usize>,
    pub(crate) constraints: Constraints,
    /// OpenAI `n`: how many independent completions to return (default 1).
    pub(crate) n: usize,
    /// OpenAI tool / function calling (spec 046): the function definitions the model may call, passed
    /// verbatim into the model's jinja `chat_template` (its tool-use branch renders the schemas and
    /// instruction). The model's tool-call output is parsed back into `message.tool_calls`.
    pub(crate) tools: Option<serde_json::Value>,
    /// OpenAI `tool_choice` ("auto" / "none" / "required" / a named function). For "required" or a named
    /// function on a model whose tool-call codec can be forced, generation is constrained to exactly one
    /// schema-conforming call in that codec's markup (see `resolve_forced_tools` / `apply_guided`);
    /// "auto"/"none" and a codec that cannot be forced leave the decision to the template + model.
    pub(crate) tool_choice: Option<serde_json::Value>,
    /// poot extension (spec 248, epic 129 B8): the same field and resolution path as
    /// [`CompletionReq::lora_adapter`], for chat completions.
    pub(crate) lora_adapter: Option<String>,
}

impl RequestBody for ChatReq {
    fn read(fields: &mut Fields) -> Result<Self, Refused> {
        // An unforced reply is not capped at one tool call (every call parsed from it is returned;
        // only a forced `tool_choice` constrains generation to a single call).
        fields.only("parallel_tool_calls", serde_json::json!(true))?;
        // No completion is kept once it is answered.
        fields.only("store", serde_json::json!(false))?;
        let messages = fields
            .required::<Vec<serde_json::Value>>("messages")?
            .into_iter()
            .enumerate()
            .map(|(index, message)| ChatMsg::read(&format!("messages[{index}]"), message))
            .collect::<Result<_, _>>()?;
        let logprobs = fields.optional("logprobs")?.unwrap_or(false);
        let top_logprobs = fields.optional("top_logprobs")?;
        if top_logprobs.is_some() && !logprobs {
            return Err(Refused::invalid("`top_logprobs` requires `logprobs: true`"));
        }
        let constraints = Constraints::read(fields)?;
        let n = fields.optional("n")?.unwrap_or(1);
        let tools = fields
            .optional::<Vec<serde_json::Value>>("tools")?
            .map(|entries| -> Result<serde_json::Value, Refused> {
                for (index, entry) in entries.iter().enumerate() {
                    parse_tool_entry(index, entry)?;
                }
                Ok(serde_json::Value::Array(entries))
            })
            .transpose()?;
        let tool_choice: Option<serde_json::Value> = fields.optional("tool_choice")?;
        if let Some(choice) = tool_choice.as_ref() {
            parse_tool_choice(choice)?;
        }
        Ok(Self {
            messages,
            max_tokens: fields.optional("max_tokens")?.unwrap_or_else(default_max),
            max_completion_tokens: fields.optional("max_completion_tokens")?,
            stream: fields.optional("stream")?.unwrap_or(false),
            stream_options: StreamOptions::read(fields)?,
            sampling: SamplingParams::read(fields)?,
            stop: fields.optional("stop")?,
            ignore_eos: fields.optional("ignore_eos")?.unwrap_or(false),
            logprobs,
            top_logprobs,
            constraints,
            n,
            tools,
            tool_choice,
            lora_adapter: fields.optional("lora_adapter")?,
        })
    }
}

/// A request's `ignore_eos` against the fields it cannot be combined with. A request that generates to its
/// token cap whatever the model samples has nothing for a stop string, a grammar or a tool call to end or
/// shape: each is refused by name, never silently dropped. Returns whether the request ignores EOS.
fn check_ignore_eos(ignore_eos: bool, present: &[(&'static str, bool)]) -> Result<bool, Refused> {
    if !ignore_eos {
        return Ok(false);
    }
    let conflicts: Vec<&str> = present
        .iter()
        .filter_map(|&(field, set)| set.then_some(field))
        .collect();
    if conflicts.is_empty() {
        return Ok(true);
    }
    Err(Refused::invalid(format!(
        "`ignore_eos` generates to the token cap and cannot be combined with {}",
        conflicts.join(", ")
    )))
}

impl CompletionReq {
    /// Whether the request generates to its token cap (`ignore_eos`), or the refusal of a request that
    /// asks for that beside a field it contradicts.
    pub(crate) fn ignores_eos(&self) -> Result<bool, Refused> {
        let mut shaping = vec![("`stop`", self.stop.is_some())];
        shaping.extend(self.constraints.shaping());
        check_ignore_eos(self.ignore_eos, &shaping)
    }

    /// The generation cap: `max_tokens` (else the default), bounded by [`bound_max_tokens`].
    pub(crate) fn effective_max_tokens(&self) -> usize {
        bound_max_tokens(self.max_tokens)
    }
}

impl ChatReq {
    /// As [`CompletionReq::ignores_eos`], with the tool fields a chat adds.
    pub(crate) fn ignores_eos(&self) -> Result<bool, Refused> {
        let mut shaping = vec![("`stop`", self.stop.is_some())];
        shaping.extend(self.constraints.shaping());
        shaping.extend([
            ("`tools`", self.tools.is_some()),
            ("`tool_choice`", self.tool_choice.is_some()),
        ]);
        check_ignore_eos(self.ignore_eos, &shaping)
    }

    /// The generation cap: `max_completion_tokens` (the current OpenAI field) wins over the deprecated
    /// `max_tokens` when both are sent; otherwise whichever was provided, else the default. Bounded by
    /// [`bound_max_tokens`].
    pub(crate) fn effective_max_tokens(&self) -> usize {
        bound_max_tokens(self.max_completion_tokens.unwrap_or(self.max_tokens))
    }
}

/// The model's tool calls in `text` as OpenAI `tool_calls` entries, parsed by the model's own codec;
/// empty when it has none or `text` carries no tool-call markup (the normal text reply).
pub(crate) fn parse_tool_calls(codec: &poot_text::TextCodec, text: &str) -> Vec<ToolCallOut> {
    codec
        .parse_tool_calls(text)
        .into_iter()
        .enumerate()
        .map(|(idx, call)| ToolCallOut {
            id: format!("call_{idx}"),
            kind: "function",
            function: ToolCallFn {
                name: call.name,
                arguments: call.arguments,
            },
        })
        .collect()
}

/// Build the OpenAI streaming `delta.tool_calls` array (spec 046 slice 2): each parsed call becomes
/// `{index, id, type, function:{name, arguments}}` with `index` its position in the stream's
/// tool-call list. The whole call (name + full arguments string) ships in one delta; argument
/// fragments are not streamed.
pub(crate) fn tool_call_stream_deltas(calls: &[ToolCallOut]) -> Vec<serde_json::Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            serde_json::json!({
                "index": i, "id": c.id, "type": c.kind,
                "function": { "name": c.function.name, "arguments": c.function.arguments },
            })
        })
        .collect()
}

/// OpenAI-shaped token accounting.
#[derive(Serialize)]
pub(crate) struct Usage {
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) total_tokens: usize,
}
impl Usage {
    pub(crate) fn new(prompt: usize, completion: usize) -> Self {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
        }
    }
}

/// One chat message, as the chat template takes it.
#[derive(Serialize)]
pub(crate) struct ChatMsg {
    pub(crate) role: String,
    // Optional so an assistant tool-call turn (`content: null`) and the full OpenAI message shape
    // round-trip (spec 046 multi-turn); serialized as `null` when absent, which templates treat as
    // falsy. A request may send the content-part array form (text parts joined; other part types
    // recorded in `non_text_parts` so a model without that front end can refuse them), so clients that
    // always send `content: [{type:text,...}]` do not 400.
    pub(crate) content: Option<String>,
    /// Non-text content-part `type` strings seen while flattening `content` (e.g. `image_url`).
    /// Empty for plain strings, null, and text-only arrays. Not re-serialized: templates and OpenAI
    /// round-trips see the flattened text form only.
    #[serde(skip_serializing)]
    pub(crate) non_text_parts: Vec<String>,
    /// The `url` of each image part that carries one (`image_url`, `input_image`), in order. Not
    /// re-serialized: the chat template sees the flattened text, and an image reaches the model through
    /// the image front end.
    #[serde(skip_serializing)]
    pub(crate) image_urls: Vec<String>,
    /// Assistant turn's prior tool calls (OpenAI history echo), passed to the template so it re-renders
    /// the `<tool_call>` markup for a multi-turn tool conversation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<serde_json::Value>,
    /// `role: "tool"` result messages (OpenAI `tool_call_id`) + the function name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
}

impl ChatMsg {
    /// The message `value` at `path` of the body. A key of a message that is none of these is ignored:
    /// clients echo a reply's own fields back (`refusal`, `annotations`).
    fn read(path: &str, value: serde_json::Value) -> Result<Self, Refused> {
        let mut fields = Fields::of_object(path, value)?;
        let role = fields.required("role")?;
        let content = fields.take("content").unwrap_or(serde_json::Value::Null);
        let FlatContent {
            text,
            non_text_parts,
            image_urls,
        } = flatten_chat_content(&content).map_err(|error| fields.wrong("content", error))?;
        Ok(Self {
            role,
            content: text,
            non_text_parts,
            image_urls,
            tool_calls: fields.optional("tool_calls")?,
            tool_call_id: fields.optional("tool_call_id")?,
            name: fields.optional("name")?,
        })
    }
}

/// Why a message's `content` value is refused.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ContentError {
    #[error("a content part needs a string `type`")]
    PartWithoutType,
    #[error("a `text` content part needs a string `text`")]
    TextPartWithoutText,
    #[error("`content` must be a string, an array of content parts, or null")]
    Shape,
}

/// A `content` value flattened: the text, the `type` of each non-text part and the image urls.
#[derive(Default)]
struct FlatContent {
    text: Option<String>,
    non_text_parts: Vec<String>,
    image_urls: Vec<String>,
}

/// Flatten one OpenAI `content` value to its [`FlatContent`]. Text parts are
/// concatenated; every non-`text` part's `type` string is recorded, and the `url` of each image part
/// (`image_url` as a string or as `{url}`). `null` (a tool-call turn) is no content; any other shape, a
/// part without a string `type`, or a `text` part without a string `text` is refused, never read as empty.
fn flatten_chat_content(v: &serde_json::Value) -> Result<FlatContent, ContentError> {
    match v {
        serde_json::Value::Null => Ok(FlatContent::default()),
        serde_json::Value::String(s) => Ok(FlatContent {
            text: Some(s.clone()),
            ..FlatContent::default()
        }),
        serde_json::Value::Array(parts) => {
            let mut text = String::new();
            let mut non_text_parts = Vec::new();
            let mut image_urls = Vec::new();
            for part in parts {
                let kind = part
                    .get("type")
                    .and_then(|t| t.as_str())
                    .ok_or(ContentError::PartWithoutType)?;
                if kind == "text" {
                    text.push_str(
                        part.get("text")
                            .and_then(|t| t.as_str())
                            .ok_or(ContentError::TextPartWithoutText)?,
                    );
                } else {
                    if is_image_part(kind) {
                        let url = part.get("image_url").and_then(|image| {
                            image.as_str().or_else(|| image.get("url")?.as_str())
                        });
                        image_urls.extend(url.map(str::to_string));
                    }
                    non_text_parts.push(kind.to_string());
                }
            }
            Ok(FlatContent {
                text: Some(text),
                non_text_parts,
                image_urls,
            })
        }
        _ => Err(ContentError::Shape),
    }
}

#[derive(Serialize)]
pub(crate) struct Choice {
    pub(crate) index: usize,
    pub(crate) text: String,
    pub(crate) finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logprobs: Option<serde_json::Value>,
}

/// The OpenAI `object` of a reply, and the prefix of its id.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ReplyKind {
    /// A completion, streamed or not: its chunks are completions too.
    Completion,
    /// A whole chat completion.
    Chat,
    /// A chunk of a streamed chat completion.
    ChatChunk,
}

impl ReplyKind {
    fn object(self) -> &'static str {
        match self {
            Self::Completion => "text_completion",
            Self::Chat => "chat.completion",
            Self::ChatChunk => "chat.completion.chunk",
        }
    }

    fn id_prefix(self) -> &'static str {
        match self {
            Self::Completion => "cmpl",
            Self::Chat | Self::ChatChunk => "chatcmpl",
        }
    }
}

/// What identifies one request's reply: the same on the whole body, or on every chunk of its stream.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ReplyId {
    id: String,
    object: &'static str,
    /// When the request was taken up, in Unix seconds.
    created: u64,
    model: String,
}

impl ReplyId {
    /// A new id for one request's reply of `kind` from `model`.
    pub(crate) fn new(kind: ReplyKind, model: &str) -> Result<Self, ApiError> {
        let random = u128::from_be_bytes(os_random()?);
        Ok(Self {
            id: format!("{}-{random:032x}", kind.id_prefix()),
            object: kind.object(),
            // A clock before 1970 has no Unix time: it reads as the epoch.
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs()),
            model: model.to_string(),
        })
    }

    /// One chunk of this reply's stream holding `choices`.
    pub(crate) fn chunk(&self, choices: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "id": self.id, "object": self.object, "created": self.created, "model": self.model,
            "choices": choices,
        })
    }
}

#[derive(Serialize)]
pub(crate) struct CompletionResp {
    #[serde(flatten)]
    pub(crate) reply: ReplyId,
    pub(crate) choices: Vec<Choice>,
    pub(crate) usage: Usage,
}
#[derive(Serialize)]
pub(crate) struct ChatChoice {
    pub(crate) index: usize,
    pub(crate) message: ChatRespMsg,
    pub(crate) finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logprobs: Option<serde_json::Value>,
}
#[derive(Serialize)]
pub(crate) struct ChatRespMsg {
    pub(crate) role: String,
    // OpenAI sends `content: null` on a tool-call turn, so this is always present (Some or null).
    pub(crate) content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ToolCallOut>>,
}
/// One OpenAI `tool_calls` entry (spec 046): `{id, type:"function", function:{name, arguments}}`,
/// where `arguments` is a JSON string (OpenAI serializes the args object as a string).
#[derive(Serialize)]
pub(crate) struct ToolCallOut {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    pub(crate) function: ToolCallFn,
}
#[derive(Serialize)]
pub(crate) struct ToolCallFn {
    pub(crate) name: String,
    pub(crate) arguments: String,
}
#[derive(Serialize)]
pub(crate) struct ChatResp {
    #[serde(flatten)]
    pub(crate) reply: ReplyId,
    pub(crate) choices: Vec<ChatChoice>,
    pub(crate) usage: Usage,
}
