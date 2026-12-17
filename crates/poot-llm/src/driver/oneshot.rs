//! One text prompt generated to the end of its context window: the shape of a command-line tool, as
//! opposed to a server's many concurrent requests. [`generate_text`] frames the prompt for the model
//! (its own chat template, or the raw text), sizes a driver to the model's window, and streams the text
//! through a sink.

use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_executor::Executor;

use crate::GenerationControl;
use crate::core::sampler::Sampler;
use crate::driver::error::{DriverError, InvalidRequest};
use crate::driver::stops::StopScanner;
use crate::driver::{
    AdmittedKvLayout, Conversation, Driver, DriverOptions, GenerateRequest, Generation,
    MatmulPrecision, ModelHandle, Serving,
};
use poot_text::{RenderedChat, Speaker, TextCodec, TextError};

/// Tokens per prefill step at most, a multiple of the model's prefill granule ([`driver_options`]).
const PREFILL_CHUNK: usize = 128;

/// How the next token is chosen: the sampling flags of a command line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 is greedy, the exact-token convention.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; 0 is off.
    pub top_k: usize,
    /// Nucleus mass kept; 1 is off.
    pub top_p: f32,
    /// Drop tokens below this fraction of the top probability; 0 is off.
    pub min_p: f32,
    /// The multiplicative repetition penalty over the prompt and the output; 1 is off.
    pub repeat_penalty: f32,
    /// The sampler seed; one seed gives one output.
    pub seed: u64,
}

impl Sampling {
    /// Greedy decoding: temperature 0, no truncation, no penalty.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        seed: 0,
    };

    fn sampler(&self) -> Sampler {
        Sampler::new(self.temperature, self.top_k, self.top_p, self.seed)
            .with_min_p(self.min_p)
            .with_penalties(self.repeat_penalty, 0.0, 0.0)
    }
}

/// What to generate from.
#[derive(Clone, Debug)]
pub struct TextRequest {
    /// The prompt text.
    pub prompt: String,
    /// A system turn ahead of the prompt; needs the chat template, so it is refused when the prompt is
    /// used as written.
    pub system: Option<String>,
    /// Use `prompt` as written even when the model ships a chat template.
    pub raw: bool,
    /// Stop strings beyond the chat template's own turn end.
    pub stops: Vec<String>,
    /// At most this many new tokens; `None` runs to EOS, a stop string or the end of the window.
    pub max_new: Option<usize>,
    /// The window, in positions, that the prompt and the new tokens must fit, and the capacity the
    /// driver is sized to; `None` is the model's `max_positions`.
    pub ctx: Option<usize>,
    /// How the next token is chosen.
    pub sampling: Sampling,
    /// Keep going through the model's end-of-sequence token.
    pub ignore_eos: bool,
    /// Operand-precision policy for contractions and attention (`None` uses [`MatmulPrecision::DEFAULT`]).
    pub matmul_precision: Option<MatmulPrecision>,
}

/// Why a one-shot generation failed before or while running.
#[derive(Debug, thiserror::Error)]
pub enum OneShotError {
    /// The prompt could not be tokenized.
    #[error("encoding the prompt")]
    Encode(#[source] TextError),
    /// The chat template given in place of the model's own failed to render the conversation.
    #[error("rendering the chat")]
    Render(#[source] TextError),
    /// A system prompt was given without a chat template to carry it.
    #[error(
        "a system prompt needs the model's chat template, and this prompt is used as written (the model ships no template, or the template was switched off)"
    )]
    SystemWithoutTemplate,
    /// A conversation was given for a model that ships no chat template.
    #[error(
        "a conversation needs the model's chat template, and this model ships none (a base model)"
    )]
    ConversationWithoutTemplate,
    /// The requested window is larger than the model's positions.
    #[error("a context of {asked} positions is not within the model's {max}")]
    Window {
        /// Positions requested.
        asked: usize,
        /// Positions the model has.
        max: usize,
    },
    /// The driver refused or failed the generation.
    #[error(transparent)]
    Driver(DriverError),
}

impl From<DriverError> for OneShotError {
    fn from(error: DriverError) -> Self {
        Self::Driver(error)
    }
}

impl From<InvalidRequest> for OneShotError {
    fn from(error: InvalidRequest) -> Self {
        Self::Driver(error.into())
    }
}

/// The text of a request that is encoded.
#[derive(Debug, PartialEq, Eq)]
enum Prompt {
    /// A rendered chat turn: its message contents are never parsed for control tokens.
    Chat(RenderedChat),
    /// The caller's own text, which the output continues.
    Raw(String),
}

impl Prompt {
    fn text(&self) -> &str {
        match self {
            Self::Chat(chat) => &chat.prompt,
            Self::Raw(text) => text,
        }
    }

    fn encode(&self, codec: &TextCodec) -> Result<Vec<u32>, TextError> {
        match self {
            Self::Chat(chat) => codec.encode_chat(chat),
            Self::Raw(text) => codec.encode(text),
        }
    }
}

/// A request as the model reads it.
#[derive(Debug, PartialEq, Eq)]
struct Framed {
    /// The text that is encoded.
    prompt: Prompt,
    /// Whether `prompt` is the caller's own text, which the output continues, rather than a chat turn.
    continued: bool,
    /// The chat template's turn-end markers: they end the run and never reach the sink.
    turn_ends: Vec<String>,
    /// The turn ends, then the caller's stops.
    stops: Vec<String>,
}

/// A model that ships a chat template answers `request.prompt` as a user turn of it; a base model, or
/// `request.raw`, continues the text.
fn frame(text: &TextCodec, request: &TextRequest) -> Result<Framed, OneShotError> {
    let chat = if request.raw {
        None
    } else {
        text.render_user_turn(request.system.as_deref(), &request.prompt)
            .map_err(OneShotError::Render)?
    };
    match (chat, &request.system) {
        (Some(rendered), _) => Ok(Framed {
            turn_ends: rendered.stops.clone(),
            stops: [rendered.stops.clone(), request.stops.clone()].concat(),
            prompt: Prompt::Chat(rendered),
            continued: false,
        }),
        (None, Some(_)) => Err(OneShotError::SystemWithoutTemplate),
        (None, None) => Ok(Framed {
            prompt: Prompt::Raw(request.prompt.clone()),
            continued: true,
            turn_ends: Vec::new(),
            stops: request.stops.clone(),
        }),
    }
}

/// A request sized to its model: the prompt framed and encoded, the tokens it may generate and the
/// capacity the driver needs.
struct Plan {
    framed: Framed,
    prompt: Vec<u32>,
    max_new: usize,
    capacity: NonZeroUsize,
}

fn plan(handle: &ModelHandle, request: &TextRequest) -> Result<Plan, OneShotError> {
    let framed = frame(handle.text(), request)?;
    let prompt = framed
        .prompt
        .encode(handle.text())
        .map_err(OneShotError::Encode)?;
    let max_positions = handle.config().max_positions;
    let window = request.ctx.unwrap_or(max_positions);
    if window > max_positions {
        return Err(InvalidRequest::Capacity {
            prompt: prompt.len(),
            max_new: request.max_new.unwrap_or(1),
            max: max_positions,
        }
        .into());
    }
    let max_new = GenerateRequest::max_new_within(prompt.len(), window, request.max_new)?;
    // An explicit window is the capacity asked for; otherwise only what the run can use, rounded up
    // to the model's capacity granule within `max_positions`.
    let capacity = request.ctx.unwrap_or_else(|| {
        let alignment = handle.capacity_granule().get();
        (prompt.len() + max_new)
            .next_multiple_of(alignment)
            .min(max_positions)
    });
    let capacity = NonZeroUsize::new(capacity).expect("the prompt is nonempty");
    Ok(Plan {
        framed,
        prompt,
        max_new,
        capacity,
    })
}

fn driver_options(
    capacity: NonZeroUsize,
    granule: NonZeroUsize,
    matmul_precision: Option<MatmulPrecision>,
) -> DriverOptions {
    // A step cannot carry more tokens than the driver has positions, and a conversation prepares every
    // admitted piece, the full chunk included: a window under the chunk shrinks it.
    let chunk = PREFILL_CHUNK.min(capacity.get()) / granule * granule.get();
    let chunk = NonZeroUsize::new(chunk).unwrap_or(granule);
    DriverOptions {
        matmul_precision,
        ..DriverOptions::generation(capacity, chunk)
    }
}

/// `request` generated on `executor`, each piece of text passed to `sink` as it is decoded. A run that
/// continues the caller's text begins by passing that text to `sink`, so the sink sees the whole
/// continued text; a chat answer is the model's reply alone. The prompt and the new tokens must fit the
/// window; one that does not is [`InvalidRequest::Capacity`], refused before the executor does any work.
pub fn generate_text(
    handle: &Arc<ModelHandle>,
    executor: Box<dyn Executor>,
    request: &TextRequest,
    sink: &mut dyn FnMut(&str),
) -> Result<Generation, OneShotError> {
    let Plan {
        framed,
        prompt,
        max_new,
        capacity,
    } = plan(handle, request)?;
    let mut driver = Driver::new(
        Arc::clone(handle),
        executor,
        driver_options(
            capacity,
            handle.config().prefill_granule,
            request.matmul_precision,
        ),
    )?
    .with_phase_timing()
    .serve(AdmittedKvLayout::Contiguous);
    if framed.continued {
        sink(framed.prompt.text());
    }
    // The driver hands the sink the piece that completes a stop string. A chat template's turn end is
    // markup, not reply, so it is cut out; a caller's own `-r` string stays in the text, as in llama-cli.
    let mut turn_ends = StopScanner::new(framed.turn_ends);
    let generation = driver.generate(
        GenerateRequest {
            prompt,
            max_new,
            sampler: request.sampling.sampler(),
            stops: framed.stops,
            ignore_eos: request.ignore_eos,
        },
        &mut |_: u32, piece: &str| {
            sink(&turn_ends.push(piece));
            GenerationControl::Continue(())
        },
    )?;
    sink(&turn_ends.finish());
    Ok(generation)
}

/// What a conversation keeps the same across its turns.
#[derive(Clone, Debug)]
pub struct ChatOptions {
    /// A system turn ahead of the conversation.
    pub system: Option<String>,
    /// Stop strings beyond the chat template's own turn end.
    pub stops: Vec<String>,
    /// At most this many new tokens per reply; `None` runs to EOS, a stop string or the end of the window.
    pub max_new: Option<usize>,
    /// The window, in positions, that the whole conversation must fit, and the capacity the driver is
    /// sized to; `None` is the model's `max_positions`.
    pub ctx: Option<usize>,
    /// The seed of turn `n` is `sampling.seed + n`: a seeded conversation repeats, and no two turns
    /// draw the same stream.
    pub sampling: Sampling,
    /// Keep going through the model's end-of-sequence token.
    pub ignore_eos: bool,
    /// Operand-precision policy for contractions and attention (`None` uses [`MatmulPrecision::DEFAULT`]).
    pub matmul_precision: Option<MatmulPrecision>,
}

/// A multi-turn conversation on one driver sequence. Each turn renders the whole conversation through
/// the model's chat template, so the context is what a single run of the concatenated rendered prompt
/// would read, and the sequence keeps the K/V of the leading run of it that did not change
/// ([`Driver::resume`]): a turn prefills its new tokens, not the history again.
pub struct ChatSession {
    handle: Arc<ModelHandle>,
    driver: Driver<Serving>,
    conversation: Conversation,
    options: ChatOptions,
    window: usize,
    /// The finished turns, alternating user and assistant.
    turns: Vec<(Speaker, String)>,
}

impl ChatSession {
    /// A conversation with `handle` on `executor`. A model that ships no chat template (a base model)
    /// cannot hold one, and a window above the model's own is refused, before any device work.
    pub fn new(
        handle: &Arc<ModelHandle>,
        executor: Box<dyn Executor>,
        options: ChatOptions,
    ) -> Result<Self, OneShotError> {
        if !handle.text().has_chat_template() {
            return Err(OneShotError::ConversationWithoutTemplate);
        }
        let max = handle.config().max_positions;
        let window = options.ctx.unwrap_or(max);
        let capacity = NonZeroUsize::new(window)
            .filter(|_| window <= max)
            .ok_or(OneShotError::Window { asked: window, max })?;
        let driver = Driver::new(
            Arc::clone(handle),
            executor,
            driver_options(
                capacity,
                handle.config().prefill_granule,
                options.matmul_precision,
            ),
        )?
        .with_phase_timing()
        .serve(AdmittedKvLayout::Contiguous);
        Ok(Self {
            handle: Arc::clone(handle),
            driver,
            conversation: Conversation::default(),
            options,
            window,
            turns: Vec::new(),
        })
    }

    /// `user` as the next user turn, answered by the model with each piece of the reply passed to `sink`
    /// as it is decoded. The template's turn end is markup and never reaches the sink; a caller's own
    /// stop string stays in the reply. A conversation that no longer fits the window is
    /// [`InvalidRequest::Capacity`], refused before the executor does any work, and the turn is not kept.
    pub fn say(
        &mut self,
        user: &str,
        sink: &mut dyn FnMut(&str),
    ) -> Result<Generation, OneShotError> {
        let text = self.handle.text();
        let mut turns: Vec<(Speaker, &str)> = self
            .turns
            .iter()
            .map(|(speaker, content)| (*speaker, content.as_str()))
            .collect();
        turns.push((Speaker::User, user));
        let rendered = text
            .render_turns(self.options.system.as_deref(), &turns)
            .map_err(OneShotError::Render)?
            .ok_or(OneShotError::ConversationWithoutTemplate)?;
        let prompt = text.encode_chat(&rendered).map_err(OneShotError::Encode)?;
        let max_new =
            GenerateRequest::max_new_within(prompt.len(), self.window, self.options.max_new)?;
        let sampling = Sampling {
            seed: self
                .options
                .sampling
                .seed
                .wrapping_add(self.turns.len() as u64 / 2),
            ..self.options.sampling
        };
        let mut turn_ends = StopScanner::new(rendered.stops.clone());
        let mut reply = String::new();
        let generation = self.driver.generate_turn(
            &mut self.conversation,
            GenerateRequest {
                prompt,
                max_new,
                sampler: sampling.sampler(),
                stops: [rendered.stops, self.options.stops.clone()].concat(),
                ignore_eos: self.options.ignore_eos,
            },
            &mut |_: u32, piece: &str| {
                let piece = turn_ends.push(piece);
                reply.push_str(&piece);
                sink(&piece);
                GenerationControl::Continue(())
            },
        )?;
        let tail = turn_ends.finish();
        reply.push_str(&tail);
        sink(&tail);
        self.turns.push((Speaker::User, user.to_string()));
        self.turns.push((Speaker::Assistant, reply));
        Ok(generation)
    }

    /// End the conversation and free its sequence.
    pub fn finish(mut self) -> Result<(), OneShotError> {
        self.driver
            .end_conversation(std::mem::take(&mut self.conversation))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use poot_blocks::sampling::Adjust;
    use poot_text::ChatFormat;
    use tokenizers::Tokenizer;
    use tokenizers::models::wordlevel::WordLevel;

    use super::*;
    use poot_text::ChatTemplate;

    const TEMPLATE: &str = "{% for m in messages %}[{{ m['role'] }}:{{ m['content'] }}]{% endfor %}{% if add_generation_prompt %}[assistant:{% endif %}";

    fn codec(template: Option<&str>) -> TextCodec {
        let model = WordLevel::builder()
            .vocab([("<unk>".to_string(), 0u32)].into_iter().collect())
            .unk_token("<unk>".to_string())
            .build()
            .expect("build wordlevel model");
        TextCodec::with_tokenizer(
            Tokenizer::new(model),
            None,
            0,
            ChatFormat::ChatML,
            ChatTemplate {
                template: template.map(str::to_string),
                bos_token: None,
                eos_token: None,
            },
        )
    }

    fn request(raw: bool) -> TextRequest {
        TextRequest {
            prompt: "Hi".into(),
            system: None,
            raw,
            stops: vec!["END".into()],
            max_new: None,
            ctx: None,
            sampling: Sampling::GREEDY,
            ignore_eos: false,
            matmul_precision: None,
        }
    }

    /// A model with a template is asked in its chat format, stopping at the template's turn end and
    /// then the caller's stops. Mutation: frame a templated model as raw text.
    #[test]
    fn a_templated_model_is_asked_as_a_chat_turn_with_the_callers_stops_after_its_own() {
        let framed = frame(&codec(Some(TEMPLATE)), &request(false)).unwrap();
        assert_eq!(framed.prompt.text(), "[user:Hi][assistant:");
        assert!(!framed.continued);
        assert_eq!(framed.stops.last().map(String::as_str), Some("END"));
        assert!(framed.stops.len() > 1, "{:?}", framed.stops);
    }

    /// `raw` forces the caller's text even for a templated model, and the template's turn end no longer
    /// applies. Mutation: ignore `raw`.
    #[test]
    fn raw_continues_the_text_of_a_templated_model_with_only_the_callers_stops() {
        let framed = frame(&codec(Some(TEMPLATE)), &request(true)).unwrap();
        assert_eq!(
            framed,
            Framed {
                prompt: Prompt::Raw("Hi".into()),
                continued: true,
                turn_ends: Vec::new(),
                stops: vec!["END".into()],
            }
        );
    }

    /// A base model (no template) continues the text without `raw`. Mutation: fall back to the family's
    /// hardcoded chat format for a model with no template.
    #[test]
    fn a_base_model_continues_the_text() {
        let framed = frame(&codec(None), &request(false)).unwrap();
        assert_eq!(
            framed,
            Framed {
                prompt: Prompt::Raw("Hi".into()),
                continued: true,
                turn_ends: Vec::new(),
                stops: vec!["END".into()],
            }
        );
    }

    /// A system prompt reaches the template, and is refused where there is no template to carry it
    /// (a base model, or `raw`) rather than dropped. Mutation: drop the refusal arm (the prompt runs
    /// without its system turn).
    #[test]
    fn a_system_prompt_is_framed_by_the_template_and_refused_without_one() {
        let with_system = |raw| TextRequest {
            system: Some("Be terse.".into()),
            ..request(raw)
        };
        let framed = frame(&codec(Some(TEMPLATE)), &with_system(false)).unwrap();
        assert_eq!(
            framed.prompt.text(),
            "[system:Be terse.][user:Hi][assistant:"
        );
        assert!(matches!(
            frame(&codec(None), &with_system(false)),
            Err(OneShotError::SystemWithoutTemplate)
        ));
        assert!(matches!(
            frame(&codec(Some(TEMPLATE)), &with_system(true)),
            Err(OneShotError::SystemWithoutTemplate)
        ));
    }

    /// The sampling flags reach the sampler: 0 is greedy (the exact-token convention), a positive
    /// temperature is not, and each knob lands in its own field. Mutations: map `temperature` to a
    /// constant 0; swap `top_k` and `top_p`; drop `min_p`; drop the repeat penalty.
    #[test]
    fn sampling_flags_reach_the_sampler() {
        assert!(Sampling::GREEDY.sampler().is_greedy());
        let flags = Sampling {
            temperature: 0.7,
            top_k: 11,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.3,
            seed: 5,
        };
        let sampler = flags.sampler();
        assert!(!sampler.is_greedy());
        assert_eq!(
            (
                sampler.temperature,
                sampler.top_k,
                sampler.top_p,
                sampler.min_p
            ),
            (0.7, 11, 0.9, 0.05)
        );
        assert_eq!(sampler.repetition_penalty, 1.3);
        // Without a penalty the same flags are a plain temperature draw the device can take.
        let plain = Sampling {
            repeat_penalty: 1.0,
            ..flags
        };
        assert_eq!(plain.sampler().adjustment(), Adjust::None);
        assert_eq!(sampler.adjustment(), Adjust::History);
    }

    /// The seed is the draw: one seed repeats its tokens and a different seed is another stream.
    /// Mutation: ignore `seed`.
    #[test]
    fn the_seed_decides_the_draw() {
        let draw = |seed| {
            let mut sampler = Sampling {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repeat_penalty: 1.0,
                seed,
            }
            .sampler();
            let flat = vec![0.0f32; 64];
            (0..16)
                .map(|_| sampler.pick(&flat).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(1), draw(1));
        assert_ne!(draw(1), draw(2));
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    use crate::driver::device_tests::{NO_EOS, Weights, handle};

    /// Seven one-character words of the fixture's vocabulary.
    const PROMPT: &str = "b c d e f g h";

    fn request(max_new: Option<usize>, ctx: Option<usize>) -> TextRequest {
        TextRequest {
            prompt: PROMPT.into(),
            system: None,
            raw: false,
            stops: Vec::new(),
            max_new,
            ctx,
            sampling: Sampling::GREEDY,
            ignore_eos: false,
            matmul_precision: None,
        }
    }

    /// With no `-n` and no `-c` a run is sized to the rest of the model's own window, and the driver
    /// needs only the positions the run can use. Mutation: size the run to the whole window, or leave
    /// the prompt out of the subtraction.
    #[test]
    fn the_default_run_takes_the_rest_of_the_models_window() {
        let handle = handle(Weights::Random, NO_EOS);
        let plan = plan(&handle, &request(None, None)).unwrap();
        assert_eq!(plan.prompt.len(), 7);
        assert_eq!(plan.max_new, handle.config().max_positions - 7);
        assert_eq!(plan.capacity.get(), handle.config().max_positions);
    }

    /// `-c` bounds the window and sizes the capacity; `-n` within it caps the run, and `-n` past it is
    /// the typed `Capacity` refusal before any device work. Mutations: ignore `ctx`; compare `<` where
    /// the bound is `<=`.
    #[test]
    fn a_context_size_bounds_the_run_and_an_overrun_is_a_typed_refusal() {
        let handle = handle(Weights::Random, NO_EOS);
        let sized = plan(&handle, &request(None, Some(16))).unwrap();
        assert_eq!((sized.max_new, sized.capacity.get()), (9, 16));
        let capped = plan(&handle, &request(Some(4), Some(16))).unwrap();
        assert_eq!((capped.max_new, capped.capacity.get()), (4, 16));
        let unsized_ = plan(&handle, &request(Some(4), None)).unwrap();
        assert_eq!((unsized_.max_new, unsized_.capacity.get()), (4, 11));
        let Err(OneShotError::Driver(DriverError::InvalidRequest(refused))) =
            plan(&handle, &request(Some(10), Some(16)))
        else {
            panic!("an overrun was not refused as a typed Capacity");
        };
        assert_eq!(
            refused,
            InvalidRequest::Capacity {
                prompt: 7,
                max_new: 10,
                max: 16
            }
        );
    }

    /// `-n` equal to the room left is the exact fit and runs; an empty room (the window is the prompt)
    /// with the default `-n` is the typed refusal. Mutations: `<` for `<=` in `max_new_within`'s
    /// explicit bound (the exact fit is refused); `room >= 0` for `room > 0` in its default arm (the
    /// empty room plans zero tokens).
    #[test]
    fn an_exact_fit_runs_and_an_empty_room_is_refused() {
        let handle = handle(Weights::Random, NO_EOS);
        let exact = plan(&handle, &request(Some(9), Some(16))).unwrap();
        assert_eq!((exact.max_new, exact.capacity.get()), (9, 16));
        let Err(OneShotError::Driver(DriverError::InvalidRequest(refused))) =
            plan(&handle, &request(None, Some(7)))
        else {
            panic!("an empty room was not refused as a typed Capacity");
        };
        assert_eq!(
            refused,
            InvalidRequest::Capacity {
                prompt: 7,
                max_new: 1,
                max: 7
            }
        );
    }

    /// A `-c` above the model's own window is the typed refusal, from the plan, before an executor
    /// opens. Mutation: drop the `window > max_positions` check (the plan succeeds).
    #[test]
    fn a_context_above_the_models_window_is_refused_in_the_plan() {
        let handle = handle(Weights::Random, NO_EOS);
        let max = handle.config().max_positions;
        let Err(OneShotError::Driver(DriverError::InvalidRequest(refused))) =
            plan(&handle, &request(None, Some(max + 1)))
        else {
            panic!("a context above max_positions was not refused");
        };
        assert_eq!(
            refused,
            InvalidRequest::Capacity {
                prompt: 7,
                max_new: 1,
                max
            }
        );
    }

    /// A family whose `prefill_granule` is 1 (or 6) and whose `step` schema carries a
    /// `StateRole::Blocked` state of ratio 4 rounds an unsized (`ctx: None`) capacity up to the
    /// least common multiple of both, so `(prompt + max_new) % 4 != 0` traces cleanly.
    #[test]
    fn an_unsized_run_rounds_capacity_to_the_blocked_state_granule() {
        use crate::driver::device_tests::fixture_text;
        use poot_graph_ir::{StateRole, TensorType};
        use poot_models::components::standard::Step;
        use poot_models::io::{ModelSchema, ProgramId, ProgramSpec, StateSpec};
        use poot_models::model::{
            FamilyKey, Model, ModelConfig, ModelOutput, ShapeReason, StepShape, StepSpec,
            TraceError,
        };
        use poot_models::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig, Registry};

        const BLOCKED_FAMILY: FamilyKey = FamilyKey::new("poot_fixture_blocked_toy");
        const VOCAB: usize = 64;
        const RATIO: usize = 4;

        #[derive(Debug)]
        struct BlockedToy {
            config: ModelConfig,
            schema: ModelSchema,
            weights: poot_weights::WeightMap,
        }

        impl Model for BlockedToy {
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn schema(&self) -> &ModelSchema {
                &self.schema
            }
            fn weights(&self) -> &poot_weights::WeightMap {
                &self.weights
            }
            fn trace_into(
                &self,
                spec: &StepSpec,
                b: poot_graph_ir::Builder,
            ) -> Result<poot_graph_ir::Graph, TraceError> {
                let shape = spec.shape;
                if !shape.capacity.get().is_multiple_of(RATIO) {
                    return Err(TraceError::ShapeUnsupported {
                        family: BLOCKED_FAMILY,
                        shape,
                        reason: ShapeReason::Granule { granule: RATIO },
                    });
                }
                let step = Step::new(&b, shape)?;
                let blocks = b.state_input(
                    "index_blocks",
                    TensorType::f32(vec![shape.rows.get(), 1, shape.capacity.get() / RATIO, 4]),
                    StateRole::Blocked {
                        axis: 2,
                        ratio: std::num::NonZeroU32::new(RATIO as u32).unwrap(),
                    },
                )?;
                step.carry(blocks, blocks);
                let tok = b
                    .guard_index_bounds(step.tokens(), VOCAB)
                    .expect("rank-2 I32 tokens")
                    .guarded;
                let seed = b.cast(tok, poot_tensor::DType::F32)?;
                let last = b.slice(seed, 1, shape.tokens.get() - 1, shape.tokens.get())?;
                let logits = b.broadcast(
                    b.reshape(last, vec![shape.rows.get(), 1, 1])?,
                    vec![shape.rows.get(), 1, VOCAB],
                )?;
                Ok(step.finish(b, logits)?)
            }
        }

        let make_handle = |prefill_granule: usize| -> ModelHandle {
            let registry = Registry::of(&[FamilyEntry {
                family: BLOCKED_FAMILY,
                keys: &[(ConfigSource::HfModelType, "poot_fixture_blocked_toy")],
                build: |raw, _| {
                    let RawConfig::HfJson { config, .. } = raw else {
                        panic!("HF json fixture");
                    };
                    let pg = config["prefill_granule"].as_u64().unwrap() as usize;
                    let step =
                        ProgramSpec::new(ProgramId::STEP, ModelOutput::Logits { vocab: VOCAB })
                            .carrying(StateSpec::new(
                                "index_blocks",
                                StateRole::Blocked {
                                    axis: 2,
                                    ratio: std::num::NonZeroU32::new(RATIO as u32).unwrap(),
                                },
                            ));
                    Ok(ModelParts::new(Box::new(BlockedToy {
                        schema: ModelSchema::builder()
                            .step(step)
                            .build_for(BLOCKED_FAMILY)?,
                        config: ModelConfig {
                            family: BLOCKED_FAMILY,
                            vocab: VOCAB,
                            max_positions: 128,
                            eos: std::collections::BTreeSet::new(),
                            bos: None,
                            prompt_bos: None,
                            prefill_granule: NonZeroUsize::new(pg).unwrap(),
                            kv_dtype: None,
                            chat: poot_text::ChatFormat::ChatML,
                            tool_codec: None,
                        },
                        weights: poot_weights::WeightMap::default(),
                    })))
                },
            }])
            .unwrap();
            let json = serde_json::json!({
                "model_type": "poot_fixture_blocked_toy",
                "prefill_granule": prefill_granule,
            });
            let raw = RawConfig::HfJson {
                config: &json,
                generation: None,
                preprocessor: None,
            };
            ModelHandle::from_checkpoint(
                &raw,
                poot_quant::weights::WeightStore::default(),
                &registry,
                |_| Ok(fixture_text()),
            )
            .unwrap()
        };

        // `prefill_granule == 1`, `Blocked { ratio: 4 }` -> `capacity_granule == 4`;
        // 7 prompt tokens + 4 new tokens = 11 (`11 % 4 != 0`), rounded up to 12.
        let blocked = make_handle(1);
        assert_eq!(blocked.config().prefill_granule.get(), 1);
        assert_eq!(blocked.capacity_granule().get(), 4);
        let planned = plan(&blocked, &request(Some(4), None)).unwrap();
        assert_eq!(
            (
                planned.prompt.len(),
                planned.max_new,
                planned.capacity.get()
            ),
            (7, 4, 12)
        );
        blocked
            .model()
            .trace(
                &StepSpec::step(StepShape::new(
                    NonZeroUsize::MIN,
                    NonZeroUsize::MIN,
                    planned.capacity,
                )),
                poot_graph_ir::TraceLimits::for_tests(),
            )
            .expect("rounded capacity traces");

        // `lcm(6, 4) == 12` (not `max(6, 4) == 6`): 7 prompt + 6 new = 13 rounds up to 24.
        let lcm_handle = make_handle(6);
        assert_eq!(lcm_handle.capacity_granule().get(), 12);
        let lcm_planned = plan(&lcm_handle, &request(Some(6), None)).unwrap();
        assert_eq!(
            (
                lcm_planned.prompt.len(),
                lcm_planned.max_new,
                lcm_planned.capacity.get()
            ),
            (7, 6, 24)
        );
    }
}
