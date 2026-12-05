//! Load a model from a single GGUF file and generate greedily through the driver. The config, weights (kept
//! packed as stored) and tokenizer all come from the one `.gguf`; the family comes from its
//! `general.architecture` through the model registry (e.g. Qwen2.5, Llama-3.2, SmolLM2 across the common
//! quant types). The device is the first that opens: PTX, then ROCm, then wgpu.
//!
//! Run: `cargo run -p poot-llm --release --example gguf_generate -- /path/to/model.gguf ["a prompt"]`

use std::io::Write;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use poot_llm::driver::{
    AdmittedKvLayout, BackendChoice, Driver, DriverOptions, GenerateRequest, ModelHandle,
    open_executor,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::registry::Registry;

fn main() -> anyhow::Result<()> {
    poot_llm::driver::report_launch_environment(|name| std::env::var(name).ok());
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: gguf_generate <model.gguf> [prompt]");
        eprintln!("  e.g. a Qwen2.5 or Llama-3.2 instruct GGUF (Q4_K_M, Q8_0, ...)");
        return Ok(());
    };
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());

    // Everything (config + weights + tokenizer) is read from the GGUF.
    let handle = Arc::new(ModelHandle::load(
        Path::new(&path),
        &Registry::builtin()?,
        &poot_llm::driver::LoadOptions::default(),
    )?);
    let tokens = handle.text().encode(&prompt)?;
    let max_new = 32;
    let granule = handle.config().prefill_granule.get();
    let alignment = handle.capacity_granule().get();
    let chunk = NonZeroUsize::new(128usize.div_ceil(granule) * granule).expect("nonzero");
    let options = DriverOptions::generation(
        NonZeroUsize::new((tokens.len() + max_new).next_multiple_of(alignment)).expect("nonzero"),
        chunk,
    );
    let mut driver = Driver::new(
        Arc::clone(&handle),
        open_executor(BackendChoice::Auto)?,
        options,
    )?
    .serve(AdmittedKvLayout::Contiguous);

    print!("{prompt}");
    let _ = std::io::stdout().flush();
    // stream each new token as it is decoded.
    let generation = driver.generate(
        GenerateRequest {
            prompt: tokens,
            max_new,
            sampler: Sampler::greedy(),
            stops: Vec::new(),
            ignore_eos: false,
        },
        &mut |_: u32, piece: &str| {
            print!("{piece}");
            let _ = std::io::stdout().flush();
            GenerationControl::Continue(())
        },
    )?;
    println!();
    eprintln!("[{} tokens generated]", generation.tokens.len());
    Ok(())
}
