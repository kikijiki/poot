//! Dev-only executor rows over traced models. A backend's test binaries call these on their own `Executor`;
//! `poot-executor-parity` holds the rows that need no model, and ranks below `poot-models`.
//!
//! [`parity_fixtures`] is the qwen2-family table of the executor contract, [`pipeline`] the staged-pipeline
//! rows and [`weight_map_rows`] the rows over a mapped checkpoint. No module depends on `poot-eval`: a row that
//! compares with the CPU oracle takes it from the caller.

pub mod parity_fixtures;
pub mod pipeline;
pub mod qwen4_35b_a3b;
pub mod routed_prefill_unguarded;
pub mod weight_map_rows;

/// The options the rows compile with unless a row states its own: exact matmuls under the standard limits.
pub fn exact_options() -> poot_graph_plan::CompileOptions {
    poot_graph_plan::CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact)
}
