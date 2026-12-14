use std::collections::HashMap;

use poot_target::{BufferStorage, FragmentDtype, RoundingConversions};

use crate::KernelGenError;
use crate::emit::Emit;
use crate::helpers::{
    Alloc, BodySize, Layout, LdsCombine, LdsTree, TreeBlocks, WeightLane, copy, elem,
    emit_lds_tree_blocks_at, guard, ld, lds_tree_block_count, local, row_major_strides,
    slice_dtype, view_eff_strides,
};
use crate::precision::{fragment_ty, round_to_fragment, store_value, stored_ty};
use crate::request::RowSchedule;

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, COLLECTIVE_LANES, Constant, IndexAxis, Local, MathOp,
    Operand, Place, Rvalue, Statement, Terminator, Ty, UnOp, WorkgroupLocalDecl,
};

mod integer;
mod multi_row;
mod pointwise;
mod program;
mod row;
mod scalar;
mod view;

pub(crate) use integer::*;
pub(crate) use pointwise::*;
pub use program::*;
pub(crate) use row::*;
pub use scalar::*;
pub(crate) use view::*;

#[cfg(test)]
mod tests;
