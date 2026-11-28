//! One module per family: the tiny synthetic checkpoint its rows trace (a config and the tensors it names).
//! They sit inside this crate because they spell the families' own tensor-name tables.

pub mod bert;
pub mod bloom;
pub mod deepseek2;
pub mod deepseek3;
pub mod deepseek32;
pub mod deepseek4;
pub mod gemma2;
pub mod gemma3;
pub mod gemma4;
pub mod glm53_flash;
pub mod gpt_oss;
pub mod granite;
pub mod idefics3;
pub mod idefics3_tower;
pub mod llama;
pub mod minimax_m2;
pub mod mpt;
pub mod nemotron_h;
pub mod olmo2;
pub mod olmoe;
pub mod phi3;
pub mod qwen2;
pub mod qwen3;
pub mod qwen38;
pub mod qwen38_27b;
pub mod qwen3moe;
pub mod qwen3next;
pub mod qwen_vl;
pub mod qwen_vl_tower;
pub mod smollm3;
