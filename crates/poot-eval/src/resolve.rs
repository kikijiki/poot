//! `op_label`: a static per-`OpKind` label for `EvalError::Unsupported`.
//!
//! Card 555: this file used to also run a per-equation "admission preflight"
//! (`resolve`/`preflight`) ahead of `walk::eval`'s own evaluation loop. `infer` (`poot-graph-ir`)
//! already restricts every op's dtype combination - `Cast` included, since `infer` now refuses its nine
//! refused pairs into `infer` itself - to exactly what `walk::evaluate_equation` implements for it, so
//! that preflight's match had become a pure `Ok(())` over every `OpKind` variant: a check that cannot
//! fail is not a contract (rule 13 spirit), so it is deleted rather than kept as a vacuous pass. A new
//! `OpKind` variant that `walk::evaluate_equation` does not yet implement still fails loudly, just one
//! level down, the first time an equation of that shape is evaluated (`EvalError::Unsupported`), not
//! before the walk starts.

use poot_graph_ir::OpKind;

/// A static label for [`EvalError::Unsupported`], one per [`OpKind`] discriminant (never the dynamic,
/// allocating [`OpKind::name`]).
pub(crate) fn op_label(op: &OpKind) -> &'static str {
    match op {
        OpKind::Unary(_) => "unary",
        OpKind::Binary(_) => "binary",
        OpKind::Select => "select",
        OpKind::Reduce { .. } => "reduce",
        OpKind::Broadcast { .. } => "broadcast",
        OpKind::Cast { .. } => "cast",
        OpKind::Reshape { .. } => "reshape",
        OpKind::Transpose { .. } => "transpose",
        OpKind::Slice { .. } => "slice",
        OpKind::Concat { .. } => "concat",
        OpKind::Iota { .. } => "iota",
        OpKind::Gather { .. } => "gather",
        OpKind::ScatterUpdate => "scatter_update",
        OpKind::MatMul { .. } => "matmul",
        OpKind::PackedDequant { .. } => "packed_dequant",
        OpKind::PackedContraction { .. } => "packed_contraction",
        OpKind::PackedRowGather { .. } => "packed_row_gather",
        OpKind::DenseContraction { .. } => "dense_contraction",
        OpKind::GroupedDenseContraction { .. } => "grouped_dense_contraction",
        OpKind::DenseRowGather { .. } => "dense_row_gather",
        OpKind::ContractionEpilogue { .. } => "contraction_epilogue",
        OpKind::SiblingContraction { .. } => "sibling_contraction",
        OpKind::ArgTopK { .. } => "arg_top_k",
        OpKind::ExpertGroup { .. } => "expert_group",
        OpKind::IndexedMatMul { .. } => "indexed_matmul",
        OpKind::DynamicUpdateSlice { .. } => "dynamic_update_slice",
        OpKind::Fused(_) => "fused",
        OpKind::FusedRow(_) => "fused_row",
        OpKind::SideOutput { .. } => "side_output",
        OpKind::Attention(_) => "attention",
        OpKind::Rope { .. } => "rope",
        OpKind::Scan(_) => "scan",
        OpKind::BlockTopK(_) => "block_top_k",
        OpKind::StableRank(_) => "stable_rank",
        OpKind::SelectedAttention(_) => "selected_attention",
        OpKind::AllReduce { .. } => "all_reduce",
        OpKind::AllGather { .. } => "all_gather",
        OpKind::RandomUniform { .. } => "random_uniform",
        OpKind::SampleToken { .. } => "sample_token",
    }
}
