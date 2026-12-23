//! Graph-to-graph transforms: CSE, DCE, automatic fusion and dtype lowering (graph-architecture.md).
//! Kernel choice is not a transform: the planner records it (Card 557). [`crate::compile`] is their
//! only caller (card 626, SC-001): this module is private, so nothing outside this crate can name a
//! pass or sequence its own pipeline. Read-only graph analyses (`NumericsProperty`, `dispatch_count`,
//! `peak_transient_bytes`) stay public in [`poot_graph_ir::analysis`], since they rewrite nothing.
//!
//! [`packed_bind`]'s weight-carrier types (`bind_packed_weights`, `PackedConst`, `PackedLayout`,
//! `WeightFormats`) are not a `compile` pass - they bind a traced graph's packed-weight constants once,
//! at checkpoint load, before `compile` ever runs - so they are re-exported `pub` from the crate root
//! (`lib.rs`) rather than sealed with the rest of this module.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::analysis::{NumericalRewriteDecline, NumericalRewriteReason};
use poot_graph_ir::{Atom, EditError, Eqn, Graph, Storage, ValueId, ValueMeta};
use poot_graph_ir::{
    ContractionHead, ElementwiseBinOp, ElementwiseUnOp, FusedOp, FusedOperand, FusedRegion,
    FusedStep, OpKind, RedOp, RowRegion, RowStep,
};
use poot_graph_ir::{Scalar, TensorType};
use poot_tensor::DType;

mod attention_match;
mod budget;
mod cse_dce;
mod dtype;
pub(crate) mod dtype_widen;
pub(crate) mod fuse;
mod group_expert_rows;
mod guard_witness;
mod hosted_gather;
mod iota;
mod legalize;
mod lora;
mod narrow_storage;
mod operand_precision;
mod packed;
mod packed_bind;
mod pool;
mod prologue;
mod quantize_activations;
mod range_check;
mod routed_experts;
mod row_sink;
mod scan_split;
mod selection;
mod sharding;
mod sibling;
mod slice_concat;
pub(crate) mod stage_split;
mod unbroadcast_indexed;
mod unit_indexed_matmul;
mod widen;

/// `g` with its equations replaced by `eqns`, checked through the edit API: the one way a pass that
/// only rewrites equations produces its graph.
pub(crate) fn with_eqns(g: &Graph, eqns: Vec<Eqn>) -> Result<Graph, EditError> {
    let mut edit = g.edit();
    edit.set_eqns(eqns);
    edit.commit()
}

pub(crate) use attention_match::canonicalize_with_declines;
pub(crate) use budget::GraphBudget;
pub(crate) use dtype_widen::fold_narrow_attention_sinks;
pub(crate) use fuse::fuse_contraction_epilogues;
pub(crate) use group_expert_rows::{choose_grouped_block, group_expert_rows};
pub(crate) use guard_witness::first_unobserved_clamp;
pub use hosted_gather::{HOSTED_ROWS, HostedGather, IndexSource};
pub(crate) use hosted_gather::{HostedSite, host_gather_tables};
pub(crate) use legalize::{
    KvExtent, kv_extents, kv_storage, pad_kv_extents, refuse_oversized_constants,
};
pub use lora::{LORA_IDX, LoraPlan};
pub(crate) use lora::{LoraPassError, apply_lora};
pub(crate) use narrow_storage::store_narrowed_activations;
pub(crate) use operand_precision::{FragmentUnits, select_operand_precision};
pub(crate) use packed::{PackedDequantProductionError, reject_packed_dequant_escapes};
pub(crate) use packed::{recognize_packed_contractions, recognize_packed_row_gathers};
pub use packed_bind::{PackedBindError, WeightFormats, bind_packed_weights};
pub use pool::{EXPERT_POOL, EXPERT_POOL_MAP, PoolSite, PooledWeight, routed_step_demand};
pub(crate) use pool::{PoolError, pool_experts};
pub(crate) use prologue::fuse_contraction_prologues;
pub(crate) use quantize_activations::{quantize_activations, quantize_activations_in_edit};
pub(crate) use range_check::check_f16_ranges;
pub(crate) use row_sink::fuse_row_rotary_sinks;
pub(crate) use scan_split::optimize_scans;
pub(crate) use selection::{form_selection, fuse_stable_rank_top_k};
pub(crate) use sharding::expand_ranks;
pub use sharding::{ShardRule, shard};
pub(crate) use sibling::fuse_sibling_contractions;
pub(crate) use stage_split::{
    BoundaryDescriptor, CutSite, StageAssignment, StageSplit, StageSplitError, split_stages,
};
pub(crate) use unbroadcast_indexed::unbroadcast_indexed_activations;
pub(crate) use unit_indexed_matmul::fold_unit_indexed_matmuls;
pub(crate) use widen::{fuse_index_casts, fuse_widening_casts};

pub(crate) use {
    attention_match::{FusionDecline, flash_attention, rope_fusion},
    cse_dce::{cse, dce},
    dtype::{collapse_reshape_chains, elide_noop_transposes},
    fuse::{RowOutputs, fuse},
    iota::fold_iota,
    legalize::legalize,
    slice_concat::slice_of_concat,
};

#[cfg(test)]
pub(crate) mod test_only {
    use poot_graph_ir::{EditError, Graph, MatmulPrecision};

    use crate::compile::{CompileError, CompileLimits};
    use crate::passes::attention_match::canonicalize_with_declines;
    use crate::passes::dtype_widen::{fold_dense_bf16_row_gathers, fold_dense_contractions};
    use crate::passes::operand_precision::select_operand_precision;
    use crate::predicates::compute_views;
    use crate::{NpuHandle, Target};

    /// Canonicalize only proved identities.
    pub(crate) fn canonicalize(g: &Graph) -> Result<Graph, EditError> {
        Ok(canonicalize_with_declines(g)?.0)
    }

    /// `g` with every contraction and attention equation reading its operands as `policy` says on `target`.
    pub(crate) fn with_operand_precision(
        g: &Graph,
        target: &Target,
        policy: MatmulPrecision,
        npu: Option<&NpuHandle>,
    ) -> Result<Graph, CompileError> {
        let Some(units) = target.fragment_units() else {
            return Ok(g.clone());
        };
        let graph = match target {
            Target::Gpu { .. } => exposed_readers(g)?,
            Target::Npu(_) => g.clone(),
        };
        let limits = CompileLimits::STANDARD.body();
        let views = compute_views(&graph, target);
        let npu = npu.map(NpuHandle::lowering);
        select_operand_precision(
            &graph,
            policy,
            units,
            |graph, eqn| {
                if let Some(runs) = crate::compile::repeated_indexed_runs_on_matrix_unit(
                    graph, eqn, target, &views, &limits, None,
                ) {
                    return Ok(runs);
                }
                crate::planner::runs_on_matrix_unit(graph, eqn, target, &views, &limits, npu, None)
                    .map_err(CompileError::from)
            },
            |graph, eqn| {
                crate::planner::runs_quantized_activation(graph, eqn, target, &limits)
                    .map_err(CompileError::from)
            },
        )
    }

    fn exposed_readers(g: &Graph) -> Result<Graph, EditError> {
        let packed = crate::passes::recognize_packed_row_gathers(
            &crate::passes::recognize_packed_contractions(g)?,
        )?;
        fold_dense_bf16_row_gathers(&fold_dense_contractions(&packed)?)
    }
}

#[cfg(any(test, feature = "test-support"))]
pub use {
    attention_match::{AttentionDecline, FusionDeclineReason},
    legalize::LegalizeError,
    packed_bind::{PackedConst, PackedLayout},
    sharding::ShardError,
};
#[cfg(not(any(test, feature = "test-support")))]
pub(crate) use {legalize::LegalizeError, sharding::ShardError};

#[cfg(test)]
mod packed_dequant_eval_soundness;
#[cfg(test)]
mod stage_split_eval_soundness;
#[cfg(test)]
mod tests;

// The real-model integration of these transforms (cse/dce/fuse on the qwen2 decode graph) lives in
// `poot-models` (it needs a model tracer, which depends on `poot-graph-ir` - a dependency this crate
// must not add).
