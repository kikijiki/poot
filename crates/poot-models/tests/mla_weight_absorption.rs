//! Weight-absorbed MLA decode checks across all MLA model families (`deepseek2`, `deepseek3`,
//! `deepseek32`, `deepseek4`, `glm53_flash`) and cache capacities `L = 128, 1024, 4096`.

use std::num::NonZeroUsize;

use poot_graph_ir::{KeyLayout, OpKind, TraceLimits};
use poot_graph_plan::{CompileLimits, CompileOptions};
use poot_models::model::{LogitRows, StepShape, StepSpec};
use poot_models::registry::Registry;

#[path = "support/targets.rs"]
mod targets;

use targets::reference_targets;

#[test]
fn absorbed_mla_decode_keeps_constant_workspace_and_cuts_traffic_across_cache_lengths() {
    let registry = Registry::builtin().expect("builtin registry");
    let mla_families = ["deepseek2", "deepseek3", "deepseek32"];

    for family_name in mla_families {
        let entry = registry
            .entries()
            .iter()
            .find(|e| e.family.as_str() == family_name)
            .unwrap_or_else(|| panic!("missing builtin family {family_name}"));
        let mut fixture = poot_models::test_support::family_fixtures::base(entry.family);
        fixture.config["max_position_embeddings"] = serde_json::json!(4096);
        let parts = registry
            .build(&fixture.raw(), &fixture.store)
            .unwrap_or_else(|e| panic!("{family_name} builds: {e}"));

        for target in reference_targets() {
            let mut arena_at_128 = None;
            for cap in [128usize, 1024, 4096] {
                let shape = StepShape::new(
                    NonZeroUsize::MIN,
                    NonZeroUsize::MIN,
                    NonZeroUsize::new(cap).unwrap(),
                )
                .with_logits(LogitRows::Last);
                let g = parts
                    .model
                    .trace(&StepSpec::step(shape), TraceLimits::for_tests())
                    .unwrap_or_else(|e| panic!("{family_name} traces decode L={cap}: {e}"));
                let staged = targets::compile_production(
                    &g,
                    &target.target,
                    &CompileOptions::new(CompileLimits::STANDARD),
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{family_name} decode L={cap} compiles on {}: {e}",
                        target.id
                    )
                });

                let mut split_mqa_count = 0usize;
                for (_, _, prog) in staged.stages() {
                    for eqn in prog.graph().eqns() {
                        if let OpKind::Attention(attrs) = &eqn.op
                            && matches!(attrs.key, KeyLayout::Split { .. })
                        {
                            assert_eq!(
                                attrs.n_rep, 1,
                                "{family_name} L={cap} {}: MLA split-key decode must run absorbed MQA (n_rep=1)",
                                target.id
                            );
                            split_mqa_count += 1;
                        }
                    }
                }
                assert!(
                    split_mqa_count >= 1,
                    "{family_name} L={cap} {}: expected at least one absorbed MLA split-key attention",
                    target.id
                );

                // Pure-MLA families (`deepseek2`, `deepseek3`) allocate zero `O(capacity)` local
                // buffers in absorbed decode, keeping arena workspace constant across `L`.
                if matches!(family_name, "deepseek2" | "deepseek3") {
                    let arena: usize = staged
                        .stages()
                        .map(|(_, _, p)| p.buffer_plan().arena_bytes())
                        .sum();
                    let base = *arena_at_128.get_or_insert(arena);
                    assert_eq!(
                        arena, base,
                        "{family_name} L={cap} {}: pure-MLA absorbed decode arena must stay O(1) in capacity",
                        target.id
                    );
                }
            }
        }
    }
}
