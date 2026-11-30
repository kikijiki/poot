//! Text services of a checkpoint: tokenization, chat rendering and constrained decoding.
//!
//! A leaf crate (rank 0): it holds the tokenizer, the chat templates and the guided constraint builders, and
//! reads no model weights and opens no device. A GGUF's vocabulary reaches it as plain data
//! ([`GgufVocab`]); the checkpoint reader that fills it lives in `poot-llm`.

mod chat;
mod chat_format;
mod error;
pub mod grammar;
mod guided;
mod tokenize;
mod tool_call;

pub use chat::{ChatTemplateOverride, CheckedChatTemplate, RenderedChat, Speaker, chat_from_files};
pub use chat_format::ChatFormat;
pub use error::{
    ChatRenderError, ChatTemplateError, GuidedJsonError, Result, TextError, TokenizerOp,
};
pub use guided::{ChoicePrefix, Constraint, JsonAcceptor};
pub use tokenize::{ChatTemplate, EncoderTokens, GgufVocab, HfTextFiles, TextCodec};
pub use tool_call::{
    HermesToolCodec, LlamaToolCodec, MistralToolCodec, ParsedToolCall, ToolCallCodec,
};
