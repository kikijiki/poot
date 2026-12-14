//! Data movement: the one generator that copies elements between buffers by an index mapping
//! ([`movement_body`]), and the two index-extraction and rotation bodies that are not copies.

use crate::KernelGenError;
use crate::helpers::{
    Alloc, copy, elem, guard, ld, local, row_major_strides, slice_dtype, slice_f32,
};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty, UnOp,
};

mod aie;
mod builder;
mod expert_group;
mod generate;
mod rope;
mod spec;
mod topk;

pub(crate) use aie::{
    UpdateSliceAxisChunk, gather_axis_chunk_body, scatter_update_mask_body,
    scatter_update_place_body, update_slice_axis_mask_body, update_slice_axis_place_body,
    update_slice_mask_body, update_slice_merge_body, update_slice_place_body,
};
pub(crate) use builder::Cfg;
pub use expert_group::{EXPERT_GROUP_PARALLEL_MIN_ROWS, EXPERT_GROUP_TILE_ROWS};
pub(crate) use expert_group::{
    expert_group, expert_group_histogram, expert_group_lanes, expert_group_prefix,
    expert_group_prefix_lds_bytes, expert_group_scan_steps, expert_group_scatter,
};
pub(crate) use generate::{Buf, movement_body, read_lane, write_packed_word};
pub(crate) use rope::rope_dt;
pub use spec::{LaneStorage, MovementOp, MovementRead, MovementSpec, UnitWindow, UpdateIndex};
pub(crate) use spec::{Vec4ReadMode, layout_vec4_mode};
pub(crate) use topk::arg_top_k_dt;
