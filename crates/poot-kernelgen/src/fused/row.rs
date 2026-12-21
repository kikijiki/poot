//! The row-parallel fused synthesizer.

use std::collections::HashMap;

use super::{
    Alloc, BasicBlock, BinOp, BlockId, Body, BufferStorage, COLLECTIVE_LANES, Constant, Emit,
    FloatOp, FusedInput, FusedScalarOp, IndexAxis, KernelGenError, Layout, LdsCombine, LdsTree,
    Local, Operand, Place, RoundingConversions, RowKernel, RowOp, RowReduce, RowSchedule, RowValue,
    Rvalue, Statement, Terminator, TreeBlocks, Ty, WeightLane, WorkgroupLocalDecl, copy, elem,
    emit_lds_tree_blocks_at, emit_scalar_op, guard, is_commutative_float_binop, ld,
    lds_tree_block_count, local, row_major_strides, slice_dtype, store_value, stored_ty,
    view_eff_strides,
};

/// Maximum total `f32` cache registers per lane across all register-cached input leaves, keeping
/// register pressure bounded on small register files while covering 1-2 cached leaves at up to 8
/// `Vec4` or scalar iterations per lane.
const MAX_CACHED_F32_REGS: usize = 32;

/// Byte alignment proven for `Vec4` row loads (four `f32` elements = 16 bytes).
const VEC4_ALIGN_BYTES: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowKind {
    Row,
    Scalar,
}

/// How a leaf is read at an output element: its effective stride per output dim and the element it starts at.
#[derive(Clone, Copy)]
pub(crate) struct LeafView<'a> {
    pub(crate) eff: &'a [usize],
    pub(crate) base: usize,
}

/// The output index space a flat output index is split over.
#[derive(Clone, Copy)]
pub(crate) struct OutputSpace<'a> {
    pub(crate) strides: &'a [usize],
    pub(crate) shape: &'a [usize],
}

/// The locals of one offset computation: the flat output index it reads and the leaf offset it writes.
#[derive(Clone, Copy)]
pub(crate) struct OffsetLocals {
    pub(crate) index: Local,
    pub(crate) offset: Local,
}

/// Whether a leaf with `leaf_shape`/`leaf_layout` and `storage` read against `row_shape` is
/// guaranteed contiguous along the last axis (`stride == 1`) and 16-byte (`4`-element) aligned at
/// every row start for `Vec4` loads (`Rvalue::VectorLoad { align_bytes: 16 }`).
///
/// Shared between `poot-graph-plan` (which decides [`RowSchedule::vec_width`]) and
/// [`fused_row_parallel_views`] (which emits the vector loads).
pub(crate) fn row_leaf_vec4_aligned(
    row_shape: &[usize],
    leaf_shape: &[usize],
    leaf_layout: &Layout,
    storage: BufferStorage,
) -> bool {
    if storage != BufferStorage::f32() || row_shape.is_empty() {
        return false;
    }
    let (eff, base) = view_eff_strides(row_shape, leaf_shape, leaf_layout);
    let last = row_shape.len() - 1;
    eff[last] == 1
        && base.is_multiple_of(RowSchedule::VEC4_WIDTH)
        && row_shape[..last]
            .iter()
            .enumerate()
            .all(|(d, &ext)| ext <= 1 || eff[d].is_multiple_of(RowSchedule::VEC4_WIDTH))
}

/// Compute a leaf's element offset from the linear output index: the offset starts at the leaf's layout base, then
/// for each output dim with a nonzero effective stride,
/// `offset += (index / out.strides[d] % out.shape[d]) * eff[d]`.
///
/// Fast-paths contiguous and broadcast-constant layouts with zero `Div`/`Rem`, and unravels
/// general strided layouts via running remainder (div, mul, sub) without `BinOp::Rem`.
pub(crate) fn emit_leaf_offset(
    leaf: LeafView<'_>,
    out: OutputSpace<'_>,
    locals: OffsetLocals,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) {
    let LeafView {
        eff: leaf_eff,
        base,
    } = leaf;
    let OutputSpace {
        strides: out_strides,
        shape: out_shape,
    } = out;
    let OffsetLocals {
        index: i_local,
        offset: off,
    } = locals;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    let all_zero = leaf_eff
        .iter()
        .enumerate()
        .all(|(d, &e)| out_shape[d] <= 1 || e == 0);
    if all_zero {
        stmts.push(Statement::Assign(Place::local(off), Rvalue::Use(cu(base))));
        return;
    }

    let is_contiguous = leaf_eff
        .iter()
        .enumerate()
        .all(|(d, &e)| out_shape[d] <= 1 || e == out_strides[d]);
    if is_contiguous {
        if base == 0 {
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(i_local))),
            ));
        } else {
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(i_local)), cu(base)),
            ));
        }
        return;
    }

    stmts.push(Statement::Assign(Place::local(off), Rvalue::Use(cu(base))));
    let active: Vec<usize> = (0..leaf_eff.len()).filter(|&d| out_shape[d] > 1).collect();
    let rem = al.add(Ty::Usize, true);
    stmts.push(Statement::Assign(
        Place::local(rem),
        Rvalue::Use(copy(Place::local(i_local))),
    ));
    for (pos, &d) in active.iter().enumerate() {
        let stride = out_strides[d];
        let coord = if stride == 1 {
            rem
        } else {
            let q = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(q),
                Rvalue::BinaryOp(BinOp::Div, copy(Place::local(rem)), cu(stride)),
            ));
            q
        };
        let e = leaf_eff[d];
        if e != 0 {
            let term = if e == 1 {
                coord
            } else {
                let t = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(t),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(coord)), cu(e)),
                ));
                t
            };
            let off_new = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(off)),
                    copy(Place::local(term)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
        if pos + 1 < active.len() {
            let prod = if stride == 1 {
                coord
            } else {
                let p = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(p),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(coord)), cu(stride)),
                ));
                p
            };
            let rem_new = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(rem_new),
                Rvalue::BinaryOp(
                    BinOp::Sub,
                    copy(Place::local(rem)),
                    copy(Place::local(prod)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(rem),
                Rvalue::Use(copy(Place::local(rem_new))),
            ));
        }
    }
}

/// The refusal of a row operand the f32 row synthesizer cannot read.
pub(super) fn foreign_row_operand(input: &FusedInput) -> KernelGenError {
    KernelGenError::ForeignToRegion {
        generator: "fused_row_parallel_views",
        what: format!("the I32 operand {input:?} in a float row region"),
    }
}

/// The lane each leaf of `k` is read through: its [`RowKernel::leaf_storage`] entry, which must exist for every
/// leaf and name a storage a generated body reads.
pub(super) fn row_lanes(
    generator: &'static str,
    k: &RowKernel,
) -> Result<Vec<WeightLane>, KernelGenError> {
    if k.leaf_storage.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator,
            what: "leaf storage count".to_string(),
            expected: k.n_leaves,
            actual: k.leaf_storage.len(),
        });
    }
    k.leaf_storage
        .iter()
        .map(|&storage| WeightLane::of(generator, storage))
        .collect()
}

/// leaf index j -> its parameter local (`_1..`).
pub(super) fn local_for_leaf(j: usize) -> Local {
    local((j + 1) as u32)
}

/// The launch and fast-path schedule of a parallel row body: the lanes of one row's workgroup, the
/// workgroups across the 2-D grid the rows are laid over, and the reduction/vector/cache schedule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowGrid {
    /// The lanes of one workgroup, `w`.
    pub(crate) width: usize,
    /// The workgroups across the grid.
    pub(crate) x_groups: usize,
    /// Fast-path schedule knobs (subgroup reduction, vector read width, register cache ceiling).
    pub(crate) schedule: RowSchedule,
}

/// Hoisted per-row base offset of a leaf (or output row), computed once in the prologue outside
/// every column loop.
#[derive(Clone, Copy)]
pub(crate) enum RowBase {
    /// Compile-time constant offset (e.g. `num_rows == 1` or 1-D broadcast weight `[n_cols]`).
    Const(usize),
    /// Runtime offset stored in a prologue local.
    Local(Local),
}

impl RowBase {
    /// Emit `row_base + col * col_stride` with zero `Div`/`Rem`.
    pub(crate) fn offset_at_col(
        self,
        col: Local,
        col_stride: usize,
        al: &mut Alloc,
        stmts: &mut Vec<Statement>,
    ) -> Local {
        let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
        if col_stride == 0 {
            return match self {
                Self::Const(b) => {
                    let off = al.add(Ty::Usize, false);
                    stmts.push(Statement::Assign(Place::local(off), Rvalue::Use(cu(b))));
                    off
                }
                Self::Local(rb) => rb,
            };
        }
        let col_term = if col_stride == 1 {
            col
        } else {
            let scaled = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(scaled),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(col)), cu(col_stride)),
            ));
            scaled
        };
        match self {
            Self::Const(0) => col_term,
            Self::Const(b) => {
                let off = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(off),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(col_term)), cu(b)),
                ));
                off
            }
            Self::Local(rb) => {
                let off = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(off),
                    Rvalue::BinaryOp(
                        BinOp::Add,
                        copy(Place::local(rb)),
                        copy(Place::local(col_term)),
                    ),
                ));
                off
            }
        }
    }
}

/// Precomputed per-leaf addressing inside [`fused_row_parallel_views`].
#[derive(Clone, Copy)]
pub(super) struct LeafAddr {
    pub(super) row_base: RowBase,
    pub(super) col_stride: usize,
    pub(super) vec4_aligned: bool,
}

/// Compute and emit the hoisted `row_base(row)` for one leaf in the kernel prologue.
pub(crate) fn emit_leaf_row_base(
    row: Local,
    out: OutputSpace<'_>,
    _n_cols: usize,
    leaf: LeafView<'_>,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> RowBase {
    let OutputSpace {
        shape: row_shape, ..
    } = out;
    let LeafView {
        eff: leaf_eff,
        base: leaf_base,
    } = leaf;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let last = row_shape.len() - 1;
    let outer_strides = row_major_strides(&row_shape[..last]);
    let active_outer: Vec<(usize, usize)> = (0..last)
        .filter(|&d| row_shape[d] > 1)
        .map(|d| (outer_strides[d], leaf_eff[d]))
        .collect();

    if active_outer.iter().all(|&(_, e)| e == 0) {
        return RowBase::Const(leaf_base);
    }

    // Fast linear row stride: `eff[d] == (out_strides[d] / n_cols) * row_stride` for all active
    // outer dims. Covers contiguous N-D tensors, 2-D slices, and broadcast leading axes with zero
    // `Div`/`Rem`.
    let candidate = active_outer.last().expect("non-empty active outer").1;
    if active_outer
        .iter()
        .all(|&(row_stride_d, e)| row_stride_d.checked_mul(candidate) == Some(e))
    {
        let term = if candidate == 1 {
            row
        } else {
            let t = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(t),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(row)), cu(candidate)),
            ));
            t
        };
        return if leaf_base == 0 {
            RowBase::Local(term)
        } else {
            let off = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(term)), cu(leaf_base)),
            ));
            RowBase::Local(off)
        };
    }

    // General strided/transposed outer dims: unravel `row` once in the prologue using running
    // remainder (div, mul, sub; zero `BinOp::Rem`).
    let off = al.add(Ty::Usize, true);
    let rem = al.add(Ty::Usize, true);
    stmts.push(Statement::Assign(
        Place::local(off),
        Rvalue::Use(cu(leaf_base)),
    ));
    stmts.push(Statement::Assign(
        Place::local(rem),
        Rvalue::Use(copy(Place::local(row))),
    ));
    for (pos, &(row_stride_d, e)) in active_outer.iter().enumerate() {
        let coord = if row_stride_d == 1 {
            rem
        } else {
            let q = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(q),
                Rvalue::BinaryOp(BinOp::Div, copy(Place::local(rem)), cu(row_stride_d)),
            ));
            q
        };
        if e != 0 {
            let term = if e == 1 {
                coord
            } else {
                let t = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(t),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(coord)), cu(e)),
                ));
                t
            };
            let off_new = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(off)),
                    copy(Place::local(term)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
        if pos + 1 < active_outer.len() {
            let prod = if row_stride_d == 1 {
                coord
            } else {
                let p = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(p),
                    Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(coord)), cu(row_stride_d)),
                ));
                p
            };
            let rem_new = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(rem_new),
                Rvalue::BinaryOp(
                    BinOp::Sub,
                    copy(Place::local(rem)),
                    copy(Place::local(prod)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(rem),
                Rvalue::Use(copy(Place::local(rem_new))),
            ));
        }
    }
    RowBase::Local(off)
}

/// Static evaluation context for the fast direct-stride / Vec4 / register-cached row emitter.
pub(super) struct FastRowCtx<'a> {
    pub(super) k: &'a RowKernel,
    pub(super) kind: &'a [RowKind],
    pub(super) leaf_addrs: &'a [LeafAddr],
    pub(super) lanes: &'a [WeightLane],
    pub(super) scalar_reg: &'a [Option<Local>],
    pub(super) conversions: RoundingConversions,
}

/// How leaf values are obtained (and optionally written to register cache) during one element
/// evaluation.
pub(super) enum LeafAccess<'a> {
    Scalar {
        col: Local,
        cache_write: &'a [Option<Local>],
        cache_read: &'a [Option<Local>],
    },
    Vec4Lane {
        col0: Local,
        lane_m: usize,
        group_leaves: &'a mut [Option<[Local; 4]>],
        cache_write: &'a [Option<[Local; 4]>],
        cache_read: &'a [Option<[Local; 4]>],
    },
}

/// Read-only context for [`emit_scalar_leaf_load`].
pub(super) struct ScalarLeafRead<'a> {
    pub(super) leaf_addrs: &'a [LeafAddr],
    pub(super) lanes: &'a [WeightLane],
    pub(super) conversions: RoundingConversions,
}

/// Emit one per-row scalar read of broadcast leaf `leaf` (`col_stride == 0`) into `dst`, widening through
/// `lanes[leaf]` (`f32`, `bf16_packed`, or `f16_packed`).
pub(super) fn emit_scalar_leaf_load(
    generator: &'static str,
    leaf: usize,
    read: ScalarLeafRead<'_>,
    dst: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Result<(), KernelGenError> {
    let Some(&addr) = read.leaf_addrs.get(leaf) else {
        return Err(KernelGenError::ExceedsBound {
            generator,
            what: "scalar leaf index".to_string(),
            value: leaf,
            bound: read.leaf_addrs.len().saturating_sub(1),
        });
    };
    if addr.col_stride != 0 {
        return Err(KernelGenError::Unsupported {
            request: generator,
            reason: "RowOp::ScalarLeaf requires a leaf broadcast along the reduction axis (col_stride == 0)",
        });
    }
    let off = match addr.row_base {
        RowBase::Const(b) => {
            let off = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(Operand::Const(Constant::Usize(b as u64))),
            ));
            off
        }
        RowBase::Local(rb) => rb,
    };
    stmts.extend(read.lanes[leaf].read(al, read.conversions, local_for_leaf(leaf), off, dst));
    Ok(())
}

fn emit_leaf_scalar_load(
    ctx: &FastRowCtx<'_>,
    leaf: usize,
    col: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Local {
    let addr = ctx.leaf_addrs[leaf];
    let off = addr.row_base.offset_at_col(col, addr.col_stride, al, stmts);
    let v = al.add(Ty::F32, false);
    stmts.extend(ctx.lanes[leaf].read(al, ctx.conversions, local_for_leaf(leaf), off, v));
    v
}

fn emit_leaf_vec4_load(
    ctx: &FastRowCtx<'_>,
    leaf: usize,
    col0: Local,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> [Local; 4] {
    let addr = ctx.leaf_addrs[leaf];
    if addr.vec4_aligned {
        let off0 = addr.row_base.offset_at_col(col0, 1, al, stmts);
        let vec_local = al.add(
            Ty::Vec {
                elem: Box::new(Ty::F32),
                lanes: RowSchedule::VEC4_WIDTH as u32,
            },
            false,
        );
        stmts.push(Statement::Assign(
            Place::local(vec_local),
            Rvalue::VectorLoad {
                place: elem(local_for_leaf(leaf), off0),
                align_bytes: VEC4_ALIGN_BYTES,
            },
        ));
        let mut lanes_out = [local(0); 4];
        for (m, slot) in lanes_out.iter_mut().enumerate() {
            let v = al.add(Ty::F32, false);
            stmts.push(Statement::Assign(
                Place::local(v),
                Rvalue::VectorExtract {
                    vector: copy(Place::local(vec_local)),
                    lane: m as u32,
                },
            ));
            *slot = v;
        }
        return lanes_out;
    }
    if addr.col_stride == 0 {
        let v = emit_leaf_scalar_load(ctx, leaf, col0, al, stmts);
        return [v, v, v, v];
    }
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let mut lanes_out = [local(0); 4];
    for (m, slot) in lanes_out.iter_mut().enumerate() {
        let col_m = if m == 0 {
            col0
        } else {
            let c = al.add(Ty::Usize, false);
            stmts.push(Statement::Assign(
                Place::local(c),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(col0)), cu(m)),
            ));
            c
        };
        *slot = emit_leaf_scalar_load(ctx, leaf, col_m, al, stmts);
    }
    lanes_out
}

pub(super) fn emit_fast_row_value(
    ctx: &FastRowCtx<'_>,
    slot: usize,
    access: &mut LeafAccess<'_>,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    memo: &mut HashMap<usize, Local>,
) -> Result<Local, KernelGenError> {
    if let Some(&l) = memo.get(&slot) {
        return Ok(l);
    }
    let n = ctx.k.n_leaves;
    let res = if slot < n {
        match access {
            LeafAccess::Scalar {
                col,
                cache_write,
                cache_read,
            } => {
                if let Some(reg) = cache_read[slot] {
                    reg
                } else {
                    let v = emit_leaf_scalar_load(ctx, slot, *col, al, stmts);
                    if let Some(dst) = cache_write[slot] {
                        stmts.push(Statement::Assign(
                            Place::local(dst),
                            Rvalue::Use(copy(Place::local(v))),
                        ));
                    }
                    v
                }
            }
            LeafAccess::Vec4Lane {
                col0,
                lane_m,
                group_leaves,
                cache_write,
                cache_read,
            } => {
                if let Some(regs) = cache_read[slot] {
                    regs[*lane_m]
                } else if let Some(regs) = group_leaves[slot] {
                    regs[*lane_m]
                } else {
                    let regs = emit_leaf_vec4_load(ctx, slot, *col0, al, stmts);
                    if let Some(dsts) = cache_write[slot] {
                        for m in 0..4 {
                            stmts.push(Statement::Assign(
                                Place::local(dsts[m]),
                                Rvalue::Use(copy(Place::local(regs[m]))),
                            ));
                        }
                    }
                    group_leaves[slot] = Some(regs);
                    regs[*lane_m]
                }
            }
        }
    } else if ctx.kind[slot] == RowKind::Scalar {
        ctx.scalar_reg[slot].expect("scalar value computed before use")
    } else {
        let RowOp::Pointwise { op, inputs } = &ctx.k.steps[slot - n] else {
            unreachable!("a Row-kind step must be Pointwise");
        };
        let mut step_inputs: std::borrow::Cow<'_, [FusedInput]> =
            std::borrow::Cow::Borrowed(inputs);
        if let FusedScalarOp::Binary(b) = *op
            && is_commutative_float_binop(b)
            && inputs.len() == 2
        {
            let key = |inp: &FusedInput| match *inp {
                FusedInput::Leaf(j) => (0u8, j.index(), 0u32),
                FusedInput::LeafLane { leaf, lane } => (1, leaf.index(), lane.index() as u32),
                FusedInput::Step(s) => (2, s.index(), 0),
                FusedInput::Lit(v) => (3, 0, v.to_bits()),
                FusedInput::LitI32(v) => (4, 0, v as u32),
            };
            if key(&inputs[0]) > key(&inputs[1]) {
                step_inputs = std::borrow::Cow::Owned(vec![inputs[1], inputs[0]]);
            }
        }
        let mut operands = Vec::with_capacity(step_inputs.len());
        for inp in step_inputs.iter() {
            operands.push(match inp {
                FusedInput::Leaf(j) => copy(Place::local(emit_fast_row_value(
                    ctx,
                    j.index(),
                    access,
                    al,
                    stmts,
                    memo,
                )?)),
                FusedInput::Step(s) => copy(Place::local(emit_fast_row_value(
                    ctx,
                    n + s.index(),
                    access,
                    al,
                    stmts,
                    memo,
                )?)),
                FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                    return Err(foreign_row_operand(inp));
                }
            });
        }
        let out = al.add(Ty::F32, false);
        emit_scalar_op(
            out,
            FloatOp::new(*op)?,
            &operands,
            ctx.conversions,
            al,
            stmts,
        );
        out
    };
    memo.insert(slot, res);
    Ok(res)
}

/// Collect the leaves transitively read by `slot` along `RowKind::Row` dependencies.
fn mark_used_leaves(k: &RowKernel, kind: &[RowKind], slot: usize, used: &mut [bool]) {
    let n = k.n_leaves;
    if slot < n {
        used[slot] = true;
        return;
    }
    if kind[slot] == RowKind::Scalar {
        return;
    }
    if let RowOp::Pointwise { inputs, .. } = &k.steps[slot - n] {
        for inp in inputs {
            match inp {
                FusedInput::Leaf(j) => used[j.index()] = true,
                FusedInput::Step(s) => mark_used_leaves(k, kind, n + s.index(), used),
                FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {}
            }
        }
    }
}

/// Register-cache storage allocated for reused input leaves across unrolled iterations.
enum LeafCache {
    None,
    Scalar {
        /// `per_iter[iter][leaf]`: cached f32 local when `leaf` is cached.
        per_iter: Vec<Vec<Option<Local>>>,
    },
    Vec4 {
        /// `per_iter[iter][leaf]`: four cached f32 locals for a Vec4 group.
        per_iter: Vec<Vec<Option<[Local; 4]>>>,
        /// `per_tail[tail_iter][leaf]`: cached f32 local for a tail element (`n_cols % 4 != 0`).
        per_tail: Vec<Vec<Option<Local>>>,
    },
}

/// Emit `if cond { then_stmts }` into `(blocks, pending)` so that subsequent statements in
/// `pending` land at the immediate post-dominator merge block.
fn emit_guarded(
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    cond: Local,
    then_stmts: Vec<Statement>,
) {
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let p = blocks.len();
    let then_id = bid(p + 1);
    let merge_id = bid(p + 2);
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: guard(cond, merge_id, then_id),
    });
    blocks.push(BasicBlock {
        statements: then_stmts,
        terminator: Terminator::Goto {
            target: BlockId { index: merge_id },
        },
    });
}

/// Parameters for one workgroup reduction combine across `width` lanes.
#[derive(Clone, Copy)]
struct ReduceCombine {
    width: usize,
    subgroup_reduce: bool,
    bop: BinOp,
    lane: Local,
    partial: Local,
    acc_reg: Local,
    has_later_reduction: bool,
}

/// Emit the reduction combine of per-lane `partial` across `width` lanes into `acc_reg`.
fn emit_reduction_combine(
    combine: ReduceCombine,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
) {
    let ReduceCombine {
        width: w,
        subgroup_reduce,
        bop,
        lane,
        partial,
        acc_reg,
        has_later_reduction,
    } = combine;
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    if w == 1 {
        // One lane owns the whole row: its partial is the reduction. No workgroup memory and no
        // barrier, so the body has no thread cooperation (a target that runs one scalar thread
        // serializes the grid, `poot_kernel_ir::serialize::serialize_grid`).
        pending.push(Statement::Assign(
            Place::local(acc_reg),
            Rvalue::Use(copy(Place::local(partial))),
        ));
        return;
    }

    if subgroup_reduce {
        let collective = COLLECTIVE_LANES as usize;
        // Level 1: butterfly xor shuffle within each aligned 32-lane subgroup.
        let mut mask = COLLECTIVE_LANES / 2;
        while mask > 0 {
            let partner = al.add(Ty::F32, false);
            let combined = al.add(Ty::F32, false);
            pending.push(Statement::Assign(
                Place::local(partner),
                Rvalue::SubgroupShuffleXor {
                    value: copy(Place::local(partial)),
                    mask,
                },
            ));
            pending.push(Statement::Assign(
                Place::local(combined),
                Rvalue::BinaryOp(
                    bop,
                    copy(Place::local(partial)),
                    copy(Place::local(partner)),
                ),
            ));
            pending.push(Statement::Assign(
                Place::local(partial),
                Rvalue::Use(copy(Place::local(combined))),
            ));
            mask /= 2;
        }
        let num_subgroups = w / collective;
        if num_subgroups == 1 {
            // Single subgroup: every lane holds the exact row reduction with zero LDS and zero barriers.
            pending.push(Statement::Assign(
                Place::local(acc_reg),
                Rvalue::Use(copy(Place::local(partial))),
            ));
            return;
        }
        // Level 2: lane 0 of each 32-lane subgroup writes its partial to LDS[sg], one barrier
        // synchronizes all subgroups, then every lane loads LDS[lane & (num_subgroups - 1)] and
        // completes a log2(num_subgroups) butterfly so every lane holds the identical reduction.
        let lane_in_sg = al.add(Ty::Usize, false);
        let is_leader = al.add(Ty::Bool, false);
        pending.push(Statement::Assign(
            Place::local(lane_in_sg),
            Rvalue::BinaryOp(BinOp::BitAnd, copy(Place::local(lane)), cu(collective - 1)),
        ));
        pending.push(Statement::Assign(
            Place::local(is_leader),
            Rvalue::BinaryOp(BinOp::Eq, copy(Place::local(lane_in_sg)), cu(0)),
        ));
        let sg_id = al.add(Ty::Usize, false);
        let write_stmts = vec![
            Statement::Assign(
                Place::local(sg_id),
                Rvalue::BinaryOp(
                    BinOp::Shr,
                    copy(Place::local(lane)),
                    cu(collective.trailing_zeros() as usize),
                ),
            ),
            Statement::WorkgroupLocalWrite {
                idx: copy(Place::local(sg_id)),
                value: copy(Place::local(partial)),
                array: 0,
            },
        ];
        emit_guarded(blocks, pending, is_leader, write_stmts);

        // Barrier #1: make all subgroup partials visible in LDS[0..num_subgroups].
        let combine_id = bid(blocks.len() + 1);
        blocks.push(BasicBlock {
            statements: std::mem::take(pending),
            terminator: Terminator::Barrier {
                target: BlockId { index: combine_id },
            },
        });

        let sg_read_idx = al.add(Ty::Usize, false);
        let sg_val = al.add(Ty::F32, true);
        pending.push(Statement::Assign(
            Place::local(sg_read_idx),
            Rvalue::BinaryOp(
                BinOp::BitAnd,
                copy(Place::local(lane)),
                cu(num_subgroups - 1),
            ),
        ));
        pending.push(Statement::Assign(
            Place::local(sg_val),
            Rvalue::WorkgroupLocalRead {
                idx: copy(Place::local(sg_read_idx)),
                array: 0,
            },
        ));
        let mut sg_mask = (num_subgroups as u32) / 2;
        while sg_mask > 0 {
            let partner = al.add(Ty::F32, false);
            let combined = al.add(Ty::F32, false);
            pending.push(Statement::Assign(
                Place::local(partner),
                Rvalue::SubgroupShuffleXor {
                    value: copy(Place::local(sg_val)),
                    mask: sg_mask,
                },
            ));
            pending.push(Statement::Assign(
                Place::local(combined),
                Rvalue::BinaryOp(bop, copy(Place::local(sg_val)), copy(Place::local(partner))),
            ));
            pending.push(Statement::Assign(
                Place::local(sg_val),
                Rvalue::Use(copy(Place::local(combined))),
            ));
            sg_mask /= 2;
        }
        pending.push(Statement::Assign(
            Place::local(acc_reg),
            Rvalue::Use(copy(Place::local(sg_val))),
        ));
        if has_later_reduction {
            // Barrier #2: ensure all lanes have read LDS before the next reduction overwrites it.
            let next_id = bid(blocks.len() + 1);
            blocks.push(BasicBlock {
                statements: std::mem::take(pending),
                terminator: Terminator::Barrier {
                    target: BlockId { index: next_id },
                },
            });
        }
        return;
    }

    // Portable LDS log2-tree fallback (no subgroup shuffles).
    let round_start = bid(blocks.len() + 1);
    pending.push(Statement::WorkgroupLocalWrite {
        idx: copy(Place::local(lane)),
        value: copy(Place::local(partial)),
        array: 0,
    });
    blocks.push(BasicBlock {
        statements: std::mem::take(pending),
        terminator: Terminator::Barrier {
            target: BlockId { index: round_start },
        },
    });
    let final_branch = round_start + lds_tree_block_count(w);
    emit_lds_tree_blocks_at(
        al,
        blocks,
        LdsTree { lane, width: w },
        LdsCombine { array: 0, op: bop },
        TreeBlocks {
            round_start,
            final_branch,
        },
    );
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign(
            Place::local(acc_reg),
            Rvalue::WorkgroupLocalRead {
                idx: cu(0),
                array: 0,
            },
        )],
        terminator: Terminator::Barrier {
            target: BlockId {
                index: final_branch + 1,
            },
        },
    });
}

/// Geometry of one row pass (Reduce or Output) over `n_groups` (Vec4 groups or scalar columns)
/// plus an optional `tail_len` scalar tail (`n_cols % 4`).
#[derive(Clone, Copy)]
struct RowPassGeom {
    width: usize,
    n_groups: usize,
    use_vec4: bool,
    tail_start: usize,
    tail_len: usize,
    tail_iters: usize,
    lane: Local,
    cmp: Local,
}

/// Emit one pass over a row (unrolled register-cached iterations or strided loop, plus any
/// non-multiple-of-4 scalar tail). `writes_cache` is true only on Reduce pass 0.
#[expect(
    clippy::too_many_arguments,
    reason = "shared pass walker parameterized over scalar and Vec4 element callbacks"
)]
fn emit_row_pass<FS, FV>(
    geom: RowPassGeom,
    leaf_cache: &LeafCache,
    writes_cache: bool,
    n_leaves: usize,
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    pending: &mut Vec<Statement>,
    mut on_scalar: FS,
    mut on_vec4: FV,
) -> Result<(), KernelGenError>
where
    FS: FnMut(
        Local,
        &[Option<Local>],
        &[Option<Local>],
        &mut Alloc,
        &mut Vec<Statement>,
    ) -> Result<(), KernelGenError>,
    FV: FnMut(
        Local,
        &[Option<[Local; 4]>],
        &[Option<[Local; 4]>],
        &mut Alloc,
        &mut Vec<Statement>,
    ) -> Result<(), KernelGenError>,
{
    let RowPassGeom {
        width: w,
        n_groups,
        use_vec4,
        tail_start,
        tail_len,
        tail_iters,
        lane,
        cmp,
    } = geom;
    let bid = |body_idx: usize| (4 + body_idx) as u32;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    let empty_scalar: Vec<Option<Local>> = vec![None; n_leaves];
    let empty_vec4: Vec<Option<[Local; 4]>> = vec![None; n_leaves];

    let lane_plus = |offset: usize, al: &mut Alloc, pending: &mut Vec<Statement>| -> Local {
        if offset == 0 {
            lane
        } else {
            let v = al.add(Ty::Usize, false);
            pending.push(Statement::Assign(
                Place::local(v),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(lane)), cu(offset)),
            ));
            v
        }
    };

    let emit_tail_iters = |tail_caches: Option<&[Vec<Option<Local>>]>,
                           al: &mut Alloc,
                           blocks: &mut Vec<BasicBlock>,
                           pending: &mut Vec<Statement>,
                           on_scalar: &mut FS|
     -> Result<(), KernelGenError> {
        let count = tail_caches.map_or(tail_iters, |c| c.len());
        for t in 0..count {
            let tail_off = lane_plus(t * w, al, pending);
            let (cw, cr) = match tail_caches {
                Some(caches) if writes_cache => (caches[t].as_slice(), empty_scalar.as_slice()),
                Some(caches) => (empty_scalar.as_slice(), caches[t].as_slice()),
                None => (empty_scalar.as_slice(), empty_scalar.as_slice()),
            };
            let mut emit_one = |al: &mut Alloc, stmts: &mut Vec<Statement>| {
                let col = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(col),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(tail_off)), cu(tail_start)),
                ));
                on_scalar(col, cw, cr, al, stmts)
            };
            if (t + 1) * w <= tail_len {
                emit_one(al, pending)?;
            } else {
                pending.push(Statement::Assign(
                    Place::local(cmp),
                    Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(tail_off)), cu(tail_len)),
                ));
                let mut then_stmts = Vec::new();
                emit_one(al, &mut then_stmts)?;
                emit_guarded(blocks, pending, cmp, then_stmts);
            }
        }
        Ok(())
    };

    match leaf_cache {
        LeafCache::Scalar { per_iter } => {
            for (iter, iter_regs) in per_iter.iter().enumerate() {
                let col = lane_plus(iter * w, al, pending);
                let (cw, cr) = if writes_cache {
                    (iter_regs.as_slice(), empty_scalar.as_slice())
                } else {
                    (empty_scalar.as_slice(), iter_regs.as_slice())
                };
                if (iter + 1) * w <= n_groups {
                    on_scalar(col, cw, cr, al, pending)?;
                } else {
                    pending.push(Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(col)), cu(n_groups)),
                    ));
                    let mut then_stmts = Vec::new();
                    on_scalar(col, cw, cr, al, &mut then_stmts)?;
                    emit_guarded(blocks, pending, cmp, then_stmts);
                }
            }
        }
        LeafCache::Vec4 { per_iter, per_tail } => {
            for (iter, iter_regs) in per_iter.iter().enumerate() {
                let g = lane_plus(iter * w, al, pending);
                let (cw, cr) = if writes_cache {
                    (iter_regs.as_slice(), empty_vec4.as_slice())
                } else {
                    (empty_vec4.as_slice(), iter_regs.as_slice())
                };
                if (iter + 1) * w <= n_groups {
                    on_vec4(g, cw, cr, al, pending)?;
                } else {
                    pending.push(Statement::Assign(
                        Place::local(cmp),
                        Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(g)), cu(n_groups)),
                    ));
                    let mut then_stmts = Vec::new();
                    on_vec4(g, cw, cr, al, &mut then_stmts)?;
                    emit_guarded(blocks, pending, cmp, then_stmts);
                }
            }
            emit_tail_iters(Some(per_tail), al, blocks, pending, &mut on_scalar)?;
        }
        LeafCache::None => {
            let idx_var = al.add(Ty::Usize, true);
            let idx_new = al.add(Ty::Usize, false);
            let pre = blocks.len();
            let mut pre_stmts = std::mem::take(pending);
            pre_stmts.push(Statement::Assign(
                Place::local(idx_var),
                Rvalue::Use(copy(Place::local(lane))),
            ));
            blocks.push(BasicBlock {
                statements: pre_stmts,
                terminator: Terminator::Goto {
                    target: BlockId {
                        index: bid(pre + 1),
                    },
                },
            });
            blocks.push(BasicBlock {
                statements: vec![Statement::Assign(
                    Place::local(cmp),
                    Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(idx_var)), cu(n_groups)),
                )],
                terminator: guard(cmp, bid(pre + 3), bid(pre + 2)),
            });
            let mut body_stmts = Vec::new();
            if use_vec4 {
                on_vec4(idx_var, &empty_vec4, &empty_vec4, al, &mut body_stmts)?;
            } else {
                on_scalar(idx_var, &empty_scalar, &empty_scalar, al, &mut body_stmts)?;
            }
            body_stmts.push(Statement::Assign(
                Place::local(idx_new),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(idx_var)), cu(w)),
            ));
            body_stmts.push(Statement::Assign(
                Place::local(idx_var),
                Rvalue::Use(copy(Place::local(idx_new))),
            ));
            blocks.push(BasicBlock {
                statements: body_stmts,
                terminator: Terminator::Goto {
                    target: BlockId {
                        index: bid(pre + 1),
                    },
                },
            });
            if use_vec4 && tail_len > 0 {
                emit_tail_iters(None, al, blocks, pending, &mut on_scalar)?;
            }
        }
    }
    Ok(())
}

/// The parallel twin of [`fused_row`]: one workgroup of `w` lanes per output row.
///
/// Supports direct row-base + column-stride indexing (zero 64-bit `Div`/`Rem` for contiguous and
/// broadcast leaves), two-level `Rvalue::SubgroupShuffleXor` + small LDS combine (`<= 2` barriers
/// per reduction, with clean LDS tree fallback when `schedule.subgroup_reduce == false`), aligned
/// `Vec4` loads (`schedule.vec_width == 4`) with exact non-multiple-of-4 tails, and unrolled
/// register-caching of reused input leaves across reduce -> output passes when
/// `iters_per_lane <= schedule.cache_max_iters`.
///
/// Launch `num_rows * w` threads with workgroup `[w,1,1]` (row = `GroupY * x_groups + GroupX`,
/// LocalX = lane): the `num_rows` workgroups are laid over a 2-D `[x_groups, y_groups]` grid so a
/// row count above the target's X grid cap still launches.
pub(crate) fn fused_row_parallel_views(
    name: &str,
    row_shape: &[usize],
    leaf_shapes: &[&[usize]],
    leaf_layouts: &[Layout],
    k: &RowKernel,
    grid: RowGrid,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let RowGrid {
        width: w,
        x_groups,
        schedule,
    } = grid;
    if leaf_shapes.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_parallel_views",
            what: "leaf shape count".to_string(),
            expected: k.n_leaves,
            actual: leaf_shapes.len(),
        });
    }
    if leaf_layouts.len() != k.n_leaves {
        return Err(KernelGenError::CountMismatch {
            generator: "fused_row_parallel_views",
            what: "leaf layout count".to_string(),
            expected: k.n_leaves,
            actual: leaf_layouts.len(),
        });
    }
    if w < 1 {
        return Err(KernelGenError::BelowMinimum {
            generator: "fused_row_parallel_views",
            what: "workgroup width".to_string(),
            value: w,
            min: 1,
        });
    }
    if schedule.multi_row {
        return super::multi_row::fused_row_multi_row(
            name,
            row_shape,
            leaf_shapes,
            leaf_layouts,
            k,
            grid,
            conversions,
        );
    }
    if schedule.vec_width != 1 && schedule.vec_width != RowSchedule::VEC4_WIDTH {
        return Err(KernelGenError::Unsupported {
            request: "fused_row_parallel_views",
            reason: "row vector read width must be 1 (scalar) or 4 (Vec4)",
        });
    }
    let collective = COLLECTIVE_LANES as usize;
    let max_subgroup_width = collective * collective;
    if schedule.subgroup_reduce
        && (w < collective || w > max_subgroup_width || !w.is_power_of_two())
    {
        return Err(KernelGenError::Unsupported {
            request: "fused_row_parallel_views",
            reason: "subgroup row reduction requires a power-of-two width in 32..=1024",
        });
    }
    let lanes = row_lanes("fused_row_parallel_views", k)?;
    let n = k.n_leaves;
    let n_cols = k.n_cols;
    let out_numel: usize = row_shape.iter().product::<usize>().max(1);
    let num_rows = out_numel / n_cols.max(1);
    let out_strides = row_major_strides(row_shape);
    let (leaf_eff, leaf_base): (Vec<Vec<usize>>, Vec<usize>) = leaf_shapes
        .iter()
        .zip(leaf_layouts.iter())
        .map(|(s, layout)| view_eff_strides(row_shape, s, layout))
        .unzip();

    // classify each region-local as Row (per-element) or Scalar (per-row) - identical to fused_row.
    let total = n + k.steps.len();
    let kind = k.kinds();

    // params: leaves are locals 1..=n, then one per written value: the side outputs, then the output.
    let writes: Vec<RowValue> = k.writes().collect();
    for &value in &writes {
        if let RowValue::Step(step) = value
            && step.index() >= k.steps.len()
        {
            return Err(KernelGenError::ExceedsBound {
                generator: "fused_row_parallel_views",
                what: "written step".to_string(),
                value: step.index(),
                bound: k.steps.len().saturating_sub(1),
            });
        }
    }
    let mut locals = vec![ld(Ty::Unit, false)];
    for lane in &lanes {
        locals.push(lane.param());
    }
    for &value in &writes {
        locals.push(ld(slice_dtype(stored_ty(k.store_of(value)), true), true));
    }
    let mut al = Alloc::new(locals);
    let write_local = |idx: usize| local((n + 1 + idx) as u32);
    let row = al.add(Ty::Usize, false);
    let gx = al.add(Ty::Usize, false);
    let gy = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let cmp = al.add(Ty::Bool, false);
    let partial = al.add(Ty::F32, true);
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));

    // a scalar register per reduction / per Scalar pointwise step (every lane holds the broadcast value).
    let mut scalar_reg: Vec<Option<Local>> = vec![None; total];
    for s in 0..k.steps.len() {
        let id = n + s;
        if kind[id] == RowKind::Scalar {
            scalar_reg[id] = Some(al.add(Ty::F32, true));
        }
    }

    let scalar_operand =
        |inp: &FusedInput, scalar_reg: &[Option<Local>]| -> Result<Operand, KernelGenError> {
            Ok(match inp {
                FusedInput::Step(s) => copy(Place::local(
                    scalar_reg[n + s.index()].expect("scalar ready"),
                )),
                FusedInput::Lit(c) => Operand::Const(Constant::F32(*c)),
                FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                    return Err(foreign_row_operand(inp));
                }
                FusedInput::Leaf(_) => unreachable!("a scalar step cannot take a row leaf operand"),
            })
        };

    // body blocks start at absolute id 4 (bb0 gx=GroupX, bb1 gy=GroupY, bb2 lane=LocalX, bb3 row + num_rows guard).
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut pending: Vec<Statement> = Vec::new();
    let bid = |body_idx: usize| (4 + body_idx) as u32;

    // Hoist per-row base offsets for every leaf and for the output row into the prologue (once per
    // workgroup, zero per-column Div/Rem).
    let last = row_shape.len() - 1;
    let out_row_base = if num_rows <= 1 {
        RowBase::Const(0)
    } else {
        let rb = al.add(Ty::Usize, false);
        pending.push(Statement::Assign(
            Place::local(rb),
            Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(row)), cu(n_cols)),
        ));
        RowBase::Local(rb)
    };
    let mut leaf_addrs = Vec::with_capacity(n);
    for j in 0..n {
        let row_base = emit_leaf_row_base(
            row,
            OutputSpace {
                strides: &out_strides,
                shape: row_shape,
            },
            n_cols,
            LeafView {
                eff: &leaf_eff[j],
                base: leaf_base[j],
            },
            &mut al,
            &mut pending,
        );
        let col_stride = if n_cols <= 1 { 0 } else { leaf_eff[j][last] };
        let vec4_aligned = row_leaf_vec4_aligned(
            row_shape,
            leaf_shapes[j],
            &leaf_layouts[j],
            k.leaf_storage[j],
        );
        leaf_addrs.push(LeafAddr {
            row_base,
            col_stride,
            vec4_aligned,
        });
    }

    let numbered = || writes.iter().copied().enumerate();
    let scalar_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Scalar)
        .collect();
    let row_writes: Vec<(usize, RowValue)> = numbered()
        .filter(|&(_, value)| kind[k.slot(value)] == RowKind::Row)
        .collect();

    let reduce_indices: Vec<usize> = k
        .steps
        .iter()
        .enumerate()
        .filter_map(|(s, step)| matches!(step, RowOp::Reduce { .. }).then_some(s))
        .collect();
    let has_any_reduction = !reduce_indices.is_empty();

    let use_vec4 = schedule.vec_width == RowSchedule::VEC4_WIDTH
        && n_cols >= RowSchedule::VEC4_WIDTH
        && leaf_addrs.iter().any(|a| a.vec4_aligned);
    let n_vec_groups = n_cols / RowSchedule::VEC4_WIDTH;
    let tail_start = n_vec_groups * RowSchedule::VEC4_WIDTH;
    let tail_len = n_cols - tail_start;
    let n_groups = if use_vec4 { n_vec_groups } else { n_cols };
    let iters_per_lane = n_groups.div_ceil(w);
    let tail_iters = if use_vec4 && tail_len > 0 {
        tail_len.div_ceil(w)
    } else {
        0
    };

    // Determine reused input leaves eligible for register-caching across reduce pass 0 -> later
    // reduce / output passes.
    let mut cached_leaf_flags = vec![false; n];
    if schedule.cache_max_iters > 0
        && !reduce_indices.is_empty()
        && iters_per_lane > 0
        && iters_per_lane <= schedule.cache_max_iters
        && (reduce_indices.len() >= 2 || !row_writes.is_empty())
    {
        let mut pass0_leaves = vec![false; n];
        if let RowOp::Reduce { input, .. } = &k.steps[reduce_indices[0]] {
            match input {
                FusedInput::Leaf(jx) => pass0_leaves[jx.index()] = true,
                FusedInput::Step(st) => {
                    mark_used_leaves(k, &kind, n + st.index(), &mut pass0_leaves);
                }
                _ => {}
            }
        }
        let mut later_leaves = vec![false; n];
        for &rs in &reduce_indices[1..] {
            if let RowOp::Reduce { input, .. } = &k.steps[rs] {
                match input {
                    FusedInput::Leaf(jx) => later_leaves[jx.index()] = true,
                    FusedInput::Step(st) => {
                        mark_used_leaves(k, &kind, n + st.index(), &mut later_leaves);
                    }
                    _ => {}
                }
            }
        }
        for &(_, val) in &row_writes {
            mark_used_leaves(k, &kind, k.slot(val), &mut later_leaves);
        }
        let regs_per_leaf = if use_vec4 {
            iters_per_lane * RowSchedule::VEC4_WIDTH + tail_iters
        } else {
            iters_per_lane
        };
        let mut total_cached_regs = 0usize;
        for j in 0..n {
            if pass0_leaves[j]
                && later_leaves[j]
                && leaf_addrs[j].col_stride != 0
                && total_cached_regs + regs_per_leaf <= MAX_CACHED_F32_REGS
            {
                cached_leaf_flags[j] = true;
                total_cached_regs += regs_per_leaf;
            }
        }
    }

    let any_cached = cached_leaf_flags.iter().any(|&c| c);
    let leaf_cache = if !any_cached {
        LeafCache::None
    } else if use_vec4 {
        let mut per_iter = Vec::with_capacity(iters_per_lane);
        for iter in 0..iters_per_lane {
            let conditional = (iter + 1) * w > n_groups;
            let mut row_regs = vec![None; n];
            for j in 0..n {
                if cached_leaf_flags[j] {
                    let regs = [
                        al.add(Ty::F32, true),
                        al.add(Ty::F32, true),
                        al.add(Ty::F32, true),
                        al.add(Ty::F32, true),
                    ];
                    if conditional {
                        for r in regs {
                            pending.push(Statement::Assign(
                                Place::local(r),
                                Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                            ));
                        }
                    }
                    row_regs[j] = Some(regs);
                }
            }
            per_iter.push(row_regs);
        }
        let mut per_tail = Vec::with_capacity(tail_iters);
        for t in 0..tail_iters {
            let conditional = (t + 1) * w > tail_len;
            let mut tail_regs = vec![None; n];
            for j in 0..n {
                if cached_leaf_flags[j] {
                    let r = al.add(Ty::F32, true);
                    if conditional {
                        pending.push(Statement::Assign(
                            Place::local(r),
                            Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                        ));
                    }
                    tail_regs[j] = Some(r);
                }
            }
            per_tail.push(tail_regs);
        }
        LeafCache::Vec4 { per_iter, per_tail }
    } else {
        let mut per_iter = Vec::with_capacity(iters_per_lane);
        for iter in 0..iters_per_lane {
            let conditional = (iter + 1) * w > n_groups;
            let mut row_regs = vec![None; n];
            for j in 0..n {
                if cached_leaf_flags[j] {
                    let r = al.add(Ty::F32, true);
                    if conditional {
                        pending.push(Statement::Assign(
                            Place::local(r),
                            Rvalue::Use(Operand::Const(Constant::F32(0.0))),
                        ));
                    }
                    row_regs[j] = Some(r);
                }
            }
            per_iter.push(row_regs);
        }
        LeafCache::Scalar { per_iter }
    };

    let empty_scalar_cache: Vec<Option<Local>> = vec![None; n];
    let empty_vec4_cache: Vec<Option<[Local; 4]>> = vec![None; n];
    let pass_geom = RowPassGeom {
        width: w,
        n_groups,
        use_vec4,
        tail_start,
        tail_len,
        tail_iters,
        lane,
        cmp,
    };

    // Helper: emit a single scalar element evaluation and accumulation into `partial`.
    let emit_reduce_scalar_elem = |ctx: &FastRowCtx<'_>,
                                   input_slot: usize,
                                   bop: BinOp,
                                   col: Local,
                                   cache_write: &[Option<Local>],
                                   cache_read: &[Option<Local>],
                                   al: &mut Alloc,
                                   stmts: &mut Vec<Statement>|
     -> Result<(), KernelGenError> {
        let mut memo = HashMap::new();
        let mut access = LeafAccess::Scalar {
            col,
            cache_write,
            cache_read,
        };
        let in_local = emit_fast_row_value(ctx, input_slot, &mut access, al, stmts, &mut memo)?;
        let part_new = al.add(Ty::F32, false);
        stmts.push(Statement::Assign(
            Place::local(part_new),
            Rvalue::BinaryOp(
                bop,
                copy(Place::local(partial)),
                copy(Place::local(in_local)),
            ),
        ));
        stmts.push(Statement::Assign(
            Place::local(partial),
            Rvalue::Use(copy(Place::local(part_new))),
        ));
        Ok(())
    };

    // Helper: emit a Vec4 group evaluation (4 lanes) and accumulation into `partial`.
    let emit_reduce_vec4_group = |ctx: &FastRowCtx<'_>,
                                  input_slot: usize,
                                  bop: BinOp,
                                  group_idx: Local,
                                  cache_write: &[Option<[Local; 4]>],
                                  cache_read: &[Option<[Local; 4]>],
                                  al: &mut Alloc,
                                  stmts: &mut Vec<Statement>|
     -> Result<(), KernelGenError> {
        let col0 = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(col0),
            Rvalue::BinaryOp(BinOp::Shl, copy(Place::local(group_idx)), cu(2)),
        ));
        let mut group_leaves: Vec<Option<[Local; 4]>> = vec![None; n];
        for lane_m in 0..RowSchedule::VEC4_WIDTH {
            let mut memo = HashMap::new();
            let mut access = LeafAccess::Vec4Lane {
                col0,
                lane_m,
                group_leaves: &mut group_leaves,
                cache_write,
                cache_read,
            };
            let in_local = emit_fast_row_value(ctx, input_slot, &mut access, al, stmts, &mut memo)?;
            let part_new = al.add(Ty::F32, false);
            stmts.push(Statement::Assign(
                Place::local(part_new),
                Rvalue::BinaryOp(
                    bop,
                    copy(Place::local(partial)),
                    copy(Place::local(in_local)),
                ),
            ));
            stmts.push(Statement::Assign(
                Place::local(partial),
                Rvalue::Use(copy(Place::local(part_new))),
            ));
        }
        Ok(())
    };

    // Helper: emit output stores for one scalar column `col`.
    let emit_write_scalar_elem = |ctx: &FastRowCtx<'_>,
                                  col: Local,
                                  cache_read: &[Option<Local>],
                                  al: &mut Alloc,
                                  stmts: &mut Vec<Statement>|
     -> Result<(), KernelGenError> {
        let mut memo = HashMap::new();
        let mut access = LeafAccess::Scalar {
            col,
            cache_write: &empty_scalar_cache,
            cache_read,
        };
        let out_idx = out_row_base.offset_at_col(col, 1, al, stmts);
        for &(param, value) in &row_writes {
            let computed =
                emit_fast_row_value(ctx, k.slot(value), &mut access, al, stmts, &mut memo)?;
            let mut e = Emit::new(al);
            let stored = store_value(&mut e, k.store_of(value), computed);
            stmts.extend(e.take());
            stmts.push(Statement::Assign(
                elem(write_local(param), out_idx),
                Rvalue::Use(copy(Place::local(stored))),
            ));
        }
        Ok(())
    };

    // Helper: emit output stores for one Vec4 group `group_idx` (4 elements at `col0..col0+4`).
    let emit_write_vec4_group = |ctx: &FastRowCtx<'_>,
                                 group_idx: Local,
                                 cache_read: &[Option<[Local; 4]>],
                                 al: &mut Alloc,
                                 stmts: &mut Vec<Statement>|
     -> Result<(), KernelGenError> {
        let col0 = al.add(Ty::Usize, false);
        stmts.push(Statement::Assign(
            Place::local(col0),
            Rvalue::BinaryOp(BinOp::Shl, copy(Place::local(group_idx)), cu(2)),
        ));
        let out_base_col = out_row_base.offset_at_col(col0, 1, al, stmts);
        let mut group_leaves: Vec<Option<[Local; 4]>> = vec![None; n];
        for lane_m in 0..RowSchedule::VEC4_WIDTH {
            let mut memo = HashMap::new();
            let mut access = LeafAccess::Vec4Lane {
                col0,
                lane_m,
                group_leaves: &mut group_leaves,
                cache_write: &empty_vec4_cache,
                cache_read,
            };
            let out_idx = if lane_m == 0 {
                out_base_col
            } else {
                let idx = al.add(Ty::Usize, false);
                stmts.push(Statement::Assign(
                    Place::local(idx),
                    Rvalue::BinaryOp(BinOp::Add, copy(Place::local(out_base_col)), cu(lane_m)),
                ));
                idx
            };
            for &(param, value) in &row_writes {
                let computed =
                    emit_fast_row_value(ctx, k.slot(value), &mut access, al, stmts, &mut memo)?;
                let mut e = Emit::new(al);
                let stored = store_value(&mut e, k.store_of(value), computed);
                stmts.extend(e.take());
                stmts.push(Statement::Assign(
                    elem(write_local(param), out_idx),
                    Rvalue::Use(copy(Place::local(stored))),
                ));
            }
        }
        Ok(())
    };

    let mut reduce_seen = 0usize;
    let total_reductions = reduce_indices.len();

    for (s, step) in k.steps.iter().enumerate() {
        match step {
            RowOp::Pointwise { op, inputs } if kind[n + s] == RowKind::Scalar => {
                // a per-row scalar op: straight-line on every lane (reads broadcast scalars only).
                let operands = inputs
                    .iter()
                    .map(|i| scalar_operand(i, &scalar_reg))
                    .collect::<Result<Vec<Operand>, _>>()?;
                let dst = scalar_reg[n + s].unwrap();
                emit_scalar_op(
                    dst,
                    FloatOp::new(*op)?,
                    &operands,
                    conversions,
                    &mut al,
                    &mut pending,
                );
            }
            RowOp::Pointwise { .. } => { /* a Map: recomputed on demand */ }
            RowOp::ScalarLeaf { leaf } => {
                let dst = scalar_reg[n + s].unwrap();
                emit_scalar_leaf_load(
                    "fused_row_parallel_views",
                    leaf.index(),
                    ScalarLeafRead {
                        leaf_addrs: &leaf_addrs,
                        lanes: &lanes,
                        conversions,
                    },
                    dst,
                    &mut al,
                    &mut pending,
                )?;
            }
            RowOp::Reduce { op, input } => {
                let (init, bop) = match op {
                    RowReduce::Sum => (0.0f32, BinOp::Add),
                    RowReduce::Max => (f32::NEG_INFINITY, BinOp::Max),
                };
                let input_slot = match input {
                    FusedInput::Leaf(jx) => jx.index(),
                    FusedInput::Step(st) => n + st.index(),
                    FusedInput::Lit(_) | FusedInput::LitI32(_) | FusedInput::LeafLane { .. } => {
                        return Err(KernelGenError::ForeignToRegion {
                            generator: "fused_row_parallel_views",
                            what: format!("a reduction of {input:?}"),
                        });
                    }
                };
                let is_first_reduce = reduce_seen == 0;
                reduce_seen += 1;
                let has_later_reduction = reduce_seen < total_reductions;
                let acc_reg = scalar_reg[n + s].unwrap();

                pending.push(Statement::Assign(
                    Place::local(partial),
                    Rvalue::Use(Operand::Const(Constant::F32(init))),
                ));

                let rctx = FastRowCtx {
                    k,
                    kind: &kind,
                    leaf_addrs: &leaf_addrs,
                    lanes: &lanes,
                    scalar_reg: &scalar_reg,
                    conversions,
                };

                emit_row_pass(
                    pass_geom,
                    &leaf_cache,
                    is_first_reduce,
                    n,
                    &mut al,
                    &mut blocks,
                    &mut pending,
                    |col, cw, cr, al, stmts| {
                        emit_reduce_scalar_elem(&rctx, input_slot, bop, col, cw, cr, al, stmts)
                    },
                    |g, cw, cr, al, stmts| {
                        emit_reduce_vec4_group(&rctx, input_slot, bop, g, cw, cr, al, stmts)
                    },
                )?;

                emit_reduction_combine(
                    ReduceCombine {
                        width: w,
                        subgroup_reduce: schedule.subgroup_reduce,
                        bop,
                        lane,
                        partial,
                        acc_reg,
                        has_later_reduction,
                    },
                    &mut al,
                    &mut blocks,
                    &mut pending,
                );
            }
        }
    }

    // The output pass writes every written value (POOT-1456). A written per-row scalar is stored
    // once per row, by lane 0, at the row's index (every lane holds it); then the lanes walk the
    // row, writing each written row value at its element (reusing register-cached leaves).
    if !scalar_writes.is_empty() {
        pending.push(Statement::Assign(
            Place::local(cmp),
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(lane)), cu(1)),
        ));
        let mut stores = Vec::new();
        for &(param, value) in &scalar_writes {
            let register = scalar_reg[k.slot(value)].expect("a per-row scalar has its register");
            let mut e = Emit::new(&mut al);
            let stored = store_value(&mut e, k.store_of(value), register);
            stores.extend(e.take());
            stores.push(Statement::Assign(
                elem(write_local(param), row),
                Rvalue::Use(copy(Place::local(stored))),
            ));
        }
        emit_guarded(&mut blocks, &mut pending, cmp, stores);
    }

    if !row_writes.is_empty() {
        let rctx = FastRowCtx {
            k,
            kind: &kind,
            leaf_addrs: &leaf_addrs,
            lanes: &lanes,
            scalar_reg: &scalar_reg,
            conversions,
        };
        emit_row_pass(
            pass_geom,
            &leaf_cache,
            false,
            n,
            &mut al,
            &mut blocks,
            &mut pending,
            |col, _, cr, al, stmts| emit_write_scalar_elem(&rctx, col, cr, al, stmts),
            |g, _, cr, al, stmts| emit_write_vec4_group(&rctx, g, cr, al, stmts),
        )?;
    }

    // Flush any remaining straight-line statements into a block jumping to the shared exit block.
    if !pending.is_empty() || blocks.is_empty() {
        let next_id = bid(blocks.len() + 1);
        blocks.push(BasicBlock {
            statements: std::mem::take(&mut pending),
            terminator: Terminator::Goto {
                target: BlockId { index: next_id },
            },
        });
    }

    // exit block + prologue (bb0 gx=GroupX, bb1 gy=GroupY, bb2 lane=LocalX, bb3 row=gy*x_groups+gx and the
    // num_rows guard).
    let exit_id = bid(blocks.len());
    let thread_index = |destination: Local, dim: IndexAxis, target: u32| BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(destination),
            dim,
            target: BlockId { index: target },
        },
    };
    let bb0 = thread_index(gx, IndexAxis::GroupX, 1);
    let bb1 = thread_index(gy, IndexAxis::GroupY, 2);
    let bb2 = thread_index(lane, IndexAxis::LocalX, 3);
    let bb3 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(row),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(gy)), cu(x_groups)),
            ),
            Statement::Assign(
                Place::local(row),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(row)), copy(Place::local(gx))),
            ),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(row)), cu(num_rows)),
            ),
        ],
        terminator: guard(cmp, exit_id, bid(0)),
    };
    let mut all = vec![bb0, bb1, bb2, bb3];
    all.append(&mut blocks);
    all.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    let mut body = Body::new(name, (n + writes.len()) as u32, al.locals, all);
    body.workgroup_size = [w as u32, 1, 1];
    if has_any_reduction {
        if schedule.subgroup_reduce {
            let num_subgroups = w / collective;
            if num_subgroups > 1 {
                body.workgroup_locals = vec![WorkgroupLocalDecl {
                    elem_ty: Ty::F32,
                    len: num_subgroups as u32,
                }];
            }
        } else if w > 1 {
            body.workgroup_locals = vec![WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: w as u32,
            }];
        }
    }
    Ok(body)
}
