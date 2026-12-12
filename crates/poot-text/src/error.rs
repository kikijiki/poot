//! The error of the text services ([`crate::TextCodec`]: tokenization, chat rendering and the guided
//! constraint builders), which need no model and no device. `poot-llm` wraps it in its own driver error.

/// The text services' result type.
pub type Result<T, E = TextError> = std::result::Result<T, E>;

/// The most characters of a caller string an error repeats.
pub(crate) const ECHO_CHARS: usize = 64;

/// `text` cut to its first `limit` characters, marked where it was cut.
pub(crate) fn clipped(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text.to_string(),
    }
}

/// Why a tokenizer, a chat template or a guided constraint could not be built or used.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
    /// A guided-decoding schema or a chat-template value did not parse as JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A chat template given in place of the checkpoint's own is unusable.
    #[error(transparent)]
    ChatTemplate(#[from] ChatTemplateError),
    /// A `guided_grammar` source is refused.
    #[error("guided_grammar")]
    Grammar(#[from] crate::grammar::GrammarError),
    /// A `guided_json` or tool-call schema is refused.
    #[error(transparent)]
    GuidedJson(#[from] GuidedJsonError),
    /// A forced tool call with no tool to force.
    #[error("tool_call: no tools to force")]
    NoToolToForce,
    /// The `tokenizers` library failed.
    #[error("{op}")]
    Tokenizer {
        /// What it was doing.
        op: TokenizerOp,
        /// The library's error.
        #[source]
        source: tokenizers::Error,
    },
    /// A `guided_choice` entry holds a byte the vocabulary has no token for on its own, so decoding
    /// could not be sure of finishing it.
    #[error("guided_choice {choice:?}: no token of this model spells the byte 0x{byte:02x} alone")]
    ChoiceNotSpellable {
        /// The choice, cut to its first characters.
        choice: String,
        /// The byte no token spells.
        byte: u8,
    },
    /// A `guided_choice` entry ends in `U+FFFD`, which the detokenizer holds back at a token boundary
    /// so the server would never emit it.
    #[error("guided_choice {choice:?}: a choice ending in U+FFFD cannot be emitted")]
    ChoiceEndsWithReplacement {
        /// The choice, cut to its first characters.
        choice: String,
    },
    /// The anchored DFA of a guided regex could not be built: the pattern does not parse, or its
    /// automaton passes the size limits.
    #[error("compile guided regex {pattern:?}")]
    GuidedRegex {
        /// The caller's pattern.
        pattern: String,
        /// The DFA builder's error.
        #[source]
        source: Box<regex_automata::dfa::dense::BuildError>,
    },
    /// A built guided DFA has no start state for an anchored search.
    #[error("guided regex start state")]
    GuidedRegexStart(#[source] regex_automata::MatchError),
    /// The checkpoint's `tokenizer_config.json` does not parse.
    #[error("tokenizer_config.json")]
    TokenizerConfig(#[source] serde_json::Error),
    /// The checkpoint's `chat_template.jinja` is not UTF-8.
    #[error("chat_template.jinja")]
    ChatTemplateFile(#[source] std::string::FromUtf8Error),
    /// A chat was asked of a template renderer, and the model ships no chat template.
    #[error("the model ships no chat template")]
    NoChatTemplate,
    /// A GGUF lacks a tokenizer key its vocabulary needs.
    #[error("gguf missing {key}")]
    GgufKeyMissing {
        /// The metadata key.
        key: &'static str,
    },
    /// A GGUF tokenizer key holds a value of another type than the key's.
    #[error("GGUF `{key}` is not {expected}")]
    GgufKeyType {
        /// The metadata key.
        key: String,
        /// What the key must hold.
        expected: &'static str,
    },
}

/// The step of the `tokenizers` library that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerOp {
    /// Reading `tokenizer.json`.
    Load,
    /// Encoding text.
    Encode,
    /// The normalizer.
    Normalize,
    /// The pre-tokenizer.
    PreTokenize,
    /// The model's tokenization of the pre-tokenized pieces.
    Tokenize,
    /// Decoding token ids.
    Decode,
    /// Building a GGUF vocabulary's split pre-tokenizer.
    Split,
    /// Building a GGUF's byte-level BPE.
    BuildBpe,
    /// Building a SentencePiece GGUF's vocabulary.
    BuildSpmVocabulary,
    /// Building the SentencePiece space replacement.
    Replace,
    /// Registering a GGUF's control/user-defined tokens as atomic added tokens.
    AddSpecialTokens,
}

impl TokenizerOp {
    /// A `map_err` argument: the library's error as the failure of this step.
    pub(crate) fn failed(self) -> impl FnOnce(tokenizers::Error) -> TextError {
        move |source| TextError::Tokenizer { op: self, source }
    }
}

impl std::fmt::Display for TokenizerOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Load => "load tokenizer",
            Self::Encode => "encode",
            Self::Normalize => "normalize",
            Self::PreTokenize => "pre-tokenize",
            Self::Tokenize => "tokenize",
            Self::Decode => "decode",
            Self::Split => "split",
            Self::BuildBpe => "build bpe",
            Self::BuildSpmVocabulary => "build spm vocabulary",
            Self::Replace => "replace",
            Self::AddSpecialTokens => "add special tokens",
        })
    }
}

/// Why a JSON schema does not compile to a guided regex.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GuidedJsonError {
    /// An integer's bounds hold no value.
    #[error("guided_json: integer minimum {minimum} > maximum {maximum}")]
    IntegerBounds {
        /// The inclusive lower bound.
        minimum: i64,
        /// The inclusive upper bound.
        maximum: i64,
    },
    /// A length or item count's bounds hold no value.
    #[error("guided_json: {keywords} min {minimum} > max {maximum}")]
    CountBounds {
        /// The two schema keywords.
        keywords: &'static str,
        /// The lower bound.
        minimum: u64,
        /// The upper bound.
        maximum: u64,
    },
    /// A `number` with range bounds, which a regex over its spellings does not express here.
    #[error(
        "guided_json: `number` range bounds (minimum/maximum) are not supported; use `integer` bounds or \
         omit them"
    )]
    NumberBounds,
    /// A `$ref` into another document.
    #[error("guided_json: only local \"#/...\" $ref is supported (no external/remote refs)")]
    RemoteRef,
    /// A `$ref` that points at nothing in the schema.
    #[error("guided_json: $ref {reference:?} does not resolve in the schema")]
    DanglingRef {
        /// The reference.
        reference: String,
    },
    /// A `$ref` that is reached again while it is being expanded.
    #[error("guided_json: recursive $ref {reference:?} is not expressible as a finite regex")]
    RecursiveRef {
        /// The reference.
        reference: String,
    },
    /// The schema's regex text passes the size bound.
    #[error("guided_json: the schema compiles to more than {limit} bytes of regex")]
    TooLarge {
        /// The bound, in bytes.
        limit: usize,
    },
    /// A `oneOf` or `anyOf` with no subschema.
    #[error("guided_json: oneOf/anyOf needs at least one subschema")]
    EmptyAlternation,
    /// A schema node with neither a type nor an enum.
    #[error("guided_json: each schema node needs a \"type\" (or \"enum\")")]
    UntypedNode,
    /// A `type` the compiler does not know.
    #[error("guided_json: unsupported type {name:?}")]
    UnsupportedType {
        /// The `type` value.
        name: String,
    },
    /// An array schema without `items`.
    #[error("guided_json: array needs \"items\"")]
    ArrayWithoutItems,
    /// An object schema without `properties`.
    #[error("guided_json: object needs \"properties\"")]
    ObjectWithoutProperties,
}

/// Why a chat template the caller supplied in place of the checkpoint's own is refused.
#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateError {
    /// The value is not jinja (it has no `{{`, `{%` or `{#`), so it names a built-in template; poot has
    /// none, only templates given as text or as a file.
    #[error(
        "`{name}` is not a jinja template, and poot has no built-in chat templates by name: pass the template text, or a template file"
    )]
    UnknownBuiltin {
        /// The value that was given as a template name.
        name: String,
    },
    /// The template file could not be read.
    #[error("chat template file {path}")]
    Unreadable {
        /// The template file that could not be read.
        path: std::path::PathBuf,
        /// The underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// The template does not compile.
    #[error("the chat template does not compile")]
    Invalid(#[source] minijinja::Error),
    /// The template compiled but failed to render a conversation. An override never falls back to the
    /// family's hardcoded format.
    #[error("the chat template failed to render the conversation")]
    Render(#[source] ChatRenderError),
}

/// Why a compiled chat template did not render a conversation.
#[derive(Debug, thiserror::Error)]
pub enum ChatRenderError {
    /// The template failed: `raise_exception`, an undefined access, an unknown filter.
    #[error(transparent)]
    Template(minijinja::Error),
    /// The template spent its instruction budget.
    #[error("the template spent its budget of {fuel} instructions")]
    OutOfFuel {
        /// The budget, in engine instructions.
        fuel: u64,
    },
    /// The template wrote more than its output budget.
    #[error("the template rendered more than its budget of {max_output} bytes")]
    OutputBudget {
        /// The budget, in bytes.
        max_output: usize,
    },
    /// No two private-use characters are left to mark the control tokens a client spelled.
    #[error("the conversation uses every private-use character")]
    NoMarkCharacters,
}
