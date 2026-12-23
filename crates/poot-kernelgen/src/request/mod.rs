//! The one generation seam: [`generate()`] turns a [`KernelRequest`] into a kernel `Body` and its launch
//! shape for a target.
//!
//! A request is plain data: the planner picks the family, schedule and widths from shapes and
//! [`DeviceCaps`] (policy lives in `poot-graph-plan`), and the generator implements that selection. It
//! does not choose a performance policy. [`generate()`] is a pure function of `(request, caps)`, so
//! the request is the kernel's identity: the planner digests its typed fields (its `Hash`, an `f32` by its bit
//! pattern) into a plan key, and two requests that differ in any parameter are different kernels. How a request
//! prints is not part of that identity.
//!
//! The launch grid is derived here from the request, in threads (`[x, y, z]`; a caller divides by the
//! body's workgroup size to get dispatch counts), so a body and the grid that shapes it come out of one
//! function and cannot disagree.

use poot_kernel_ir::serialize::{Grid, serialize_grid};
use poot_kernel_ir::{BinOp, Body, MathOp, Rvalue, Statement, Ty, UnOp, WmmaDtype, WmmaShape};
use poot_target::{BufferStorage, DeviceCaps, ElementKind, RoundingConversions};

use crate::KernelGenError;
use crate::aie_row::row_contract;
use crate::attention::{
    AttentionCombineSpec, AttentionRows, AttentionSpec, attention_body, attention_combine_body,
};
use crate::block_top_k::{BlockTopKSpec, block_top_k_body};
use crate::contraction::{
    DenseTiledWeight, Epilogue, FragmentBlocks, FragmentOperand, GemvActivation, GemvPrologue,
    Schedule, SiblingGemvMode, SiblingGemvSpec, SiblingGemvWeights, SiblingTiledSpec,
    SiblingTiledWeights, StagedWeight, TiledExtents, TiledRead, dense_contraction,
    dense_tiled_contraction, fragment_tile_program, indexed_contraction,
    scalar_transposed_tile_program, sibling_contraction, sibling_tiled_contraction,
};
use crate::data_movement::{
    LaneStorage, MovementOp, MovementRead, MovementSpec, UpdateIndex, UpdateSliceAxisChunk,
    arg_top_k_dt, expert_group, expert_group_histogram, expert_group_lanes, expert_group_prefix,
    expert_group_scatter, gather_axis_chunk_body, movement_body, rope_dt, scatter_update_mask_body,
    scatter_update_place_body, update_slice_axis_mask_body, update_slice_axis_place_body,
    update_slice_mask_body, update_slice_merge_body, update_slice_place_body,
};
use crate::elementwise::{
    ELEMENTWISE_2D_WORKGROUP_SIZE, cast_bf16_to_f32, cast_f16_to_f32, cast_f32_to_bf16,
    cast_f32_to_f16, cast_i32_to_f32,
};
use crate::error::BodyStage;
use crate::fp8::{e4m3fn_packed_to_f32, f32_to_e4m3fn_packed};
use crate::fused::{
    FusedInput, FusedKernel, FusedScalarOp, LeafTy, RowGrid, RowKernel, fused_i32_views_grid,
    fused_i32_views_grid_pack, fused_row_parallel_views, fused_views, fused_views_vec4,
    pointwise_size, row_size,
};
use crate::gemv::attn_scores_v_gemv_lds;
use crate::greedy_pick::{greedy_pick_chunk_body, greedy_pick_whole_body};
use crate::helpers::{BodyBudget, BodyLimits, BodySize, Layout, WeightLayout};
use crate::matmul::{
    matmul_batched_accumulate_grid, matmul_batched_dt_grid, matmul_batched_epilogue_dt_grid,
};
use crate::packed::{
    PackedKernelSpec, PackedQ8_1Contraction, QuantizeActivationQ8_1Spec, SiblingQ8_1Spec,
    generate_packed_q8_1, generate_sibling_q8_1, packed_contraction_with_gemv_opts, packed_kernel,
    quantize_activation_q8_1_body,
};
use crate::reduce::reduce_last_dt;
use crate::scan::{DeltaChunkSpec, DeltaChunkStage, ScanSpec, delta_chunk_body, scan_body};
use crate::stable_rank::{StableRankSpec, stable_rank_body};
use poot_graph_ir::{FragmentDtype, OperandPrecision};
use poot_quant::WeightFormat;

mod aie_tiling;
mod contract;
mod generate;
mod serialized;
mod spec;

pub use aie_tiling::*;
pub use contract::*;
pub use generate::*;
pub use serialized::*;
pub use spec::*;

/// The entry-point name every generated body but the named ones below carries; the shared name the GPU
/// emitters look up.
const ENTRY: &str = "k";

fn product(shape: &[usize]) -> u64 {
    shape
        .iter()
        .fold(1u64, |n, &dim| n.saturating_mul(dim as u64))
}

#[cfg(test)]
mod tests;
