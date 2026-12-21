//! Row-kernel leaf addressing and offset hoisting helpers.

use super::{
    Alloc, BinOp, BufferStorage, Constant, Layout, Local, Operand, Place, RowSchedule, Rvalue,
    Statement, Ty, copy, row_major_strides, view_eff_strides,
};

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
/// [`super::fused_row_parallel_views`] (which emits the vector loads).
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

/// Precomputed per-leaf addressing inside row emitters.
#[derive(Clone, Copy)]
pub(crate) struct LeafAddr {
    pub(crate) row_base: RowBase,
    pub(crate) col_stride: usize,
    pub(crate) vec4_aligned: bool,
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
