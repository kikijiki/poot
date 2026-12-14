//! In-crate unit tests for individual graph passes, per-equation planning, and compile budgets.
//!
//! Moved from `tests/` so private pass functions (`crate::passes::*`) and per-equation planner entries
//! (`crate::planner::*`) stay crate-private without `feature = "test-support"` re-exports (R2-A2-004).

use poot_graph_ir::{Eqn, Graph};
use poot_target::{Backend, DeviceCaps};

use crate::{Plan, PlanError};

/// Unit-test helper: `crate::planner::test_only::plan_eqn` under [`crate::test_support::roomy_body_limits`].
fn plan_eqn_roomy(
    g: &Graph,
    eqn: &Eqn,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Plan, PlanError> {
    crate::planner::test_only::plan_eqn(
        g,
        eqn,
        backend,
        caps,
        &crate::test_support::roomy_body_limits(),
    )
}

mod cast_quant_norm_rope_fusion;
mod compile_budgets;
mod exact_i32_bitwise_fuse_preservation;
mod expert_grouping_plan;
mod f16_range;
mod fused_attention_rope_shape_proofs;
mod fusion_soundness;
mod fuzz_primitives_fusion;
mod generated_resources;
mod iota_fold;
mod layout_demand;
mod movement_softmax;
mod mrope_sectioned_rope_fusion;
mod narrow_activation_storage;
mod numerical_legality;
mod offset_binding;
mod refusal_coverage;
mod row_scale_fusion;
mod slice_of_concat;
