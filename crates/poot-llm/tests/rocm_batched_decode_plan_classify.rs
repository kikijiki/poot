//! CPU-only pre-check (no GPU, no checkpoint): classify every eqn of the qwen2 family's batched paged
//! decode graph via `plan_eqn` at `n_slots = 2`. Every eqn planning
//! (the planner has no host plan: an unplannable eqn is a typed refusal, Card 626) is what makes the
//! executor contract's capture-on-first-step default (Card 548: `Engine::step` records once, replays every step after) safe for this graph
//! on ROCm.
//!
//! Builds the graph with `Model::trace` of the qwen2 family (a paged decode step over a checkpoint of zeros) and classifies the fused equations of the graph `compile` plans.

use poot_graph_plan::{CompileLimits, CompileOptions, Plan, Target, compile};
use poot_llm::driver::block_table::BLOCK_SIZE;
use poot_models::model::{LogitRows, StepSpec};
use poot_models::test_support::dense::{Dense, Family, paged_step};
use poot_target::{AmdArch, Backend};
use poot_tensor::DType;

use std::collections::BTreeMap;

/// qwen2.5-0.5b dims (a BF16 checkpoint of zeros: only the traced graph is read).
fn qwen25_05b() -> Dense {
    Dense::new(Family::Qwen2)
        .vocab(151_936)
        .dims(896, 4864, 24)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(32_768)
}

fn plan_tag(p: &Plan) -> &'static str {
    match p {
        Plan::Dispatches(dispatches) => match &dispatches[..] {
            [dispatch] if dispatch.launch().meta.is_empty() => "Dispatch",
            [_] => "DispatchWithMeta",
            _ => "SplitDispatches",
        },
        Plan::Alias(_) => "Alias",
        Plan::View { .. } => "View",
        Plan::Graph => "Graph",
        Plan::SideOutput { .. } => "SideOutput",
    }
}

#[test]
fn rocm_batched_decode_plan_classify_qwen2_n_slots_2() {
    let n_slots = 2usize;
    // cap/pool_slots approximate `batch_engine_loop_rocm_runner`'s computation in
    // `crates/poot-serve/src/batch.rs`; exact values change tensor sizes, not which ops plan.
    let cap = 32;
    let num_blocks = (n_slots * cap).div_ceil(BLOCK_SIZE);
    let pool_slots = num_blocks * BLOCK_SIZE + 1;

    let m = qwen25_05b().zeroed_model(DType::BF16);
    let g = m
        .model
        .trace(
            &StepSpec::step(paged_step(n_slots, 1, cap, pool_slots, LogitRows::Last)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let backend = Backend::AmdGcn(AmdArch::gfx1151());
    let target = Target::Gpu {
        backend,
        caps: poot_test_util::device_caps::default_caps_for(backend),
    };
    let options = CompileOptions::new(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
    let program = compile(&g, &target, &options)
        .unwrap_or_else(|e| panic!("compile failed on batched paged decode: {e}"));
    let mut tally: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (_, plan) in program.planned() {
        *tally.entry(plan_tag(plan)).or_insert(0) += 1;
    }

    eprintln!(
        "rocm_batched_decode_plan_classify: n_slots={n_slots} total_eqns={} tally={tally:?}",
        program.graph().eqns().len()
    );
}
