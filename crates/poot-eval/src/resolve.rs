//! `op_label`: a static per-`OpKind` label for `EvalError::Unsupported`.
//!
//! `poot-graph-ir`'s `infer` restricts every op's dtype combination to what `walk::evaluate_equation`
//! implements; any unimplemented `OpKind` fails with [`EvalError::Unsupported`] using the label here.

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
        OpKind::QuantizeActivationQ8_1 => "quantize_activation_q8_1",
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
