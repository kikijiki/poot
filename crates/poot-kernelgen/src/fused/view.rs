//! Leaf view offsets and the body-size estimates of the fused synthesizers.

use super::{
    Alloc, BinOp, BodySize, BufferStorage, Constant, FusedInput, FusedKernel, FusedScalarOp,
    LeafTy, Local, Operand, Place, RowKernel, RowOp, RowSchedule, Rvalue, Statement, Ty, copy,
    lds_tree_block_count,
};

/// What reading one leaf at its broadcast offset adds, over `rank` output axes: the offset init, five
/// statements per strided axis and the load; the offset and value registers, and four index temporaries
/// per axis where the emitter allocates them per read.
pub(super) fn leaf_read_size(rank: usize) -> BodySize {
    BodySize {
        instructions: rank.saturating_mul(5).saturating_add(2),
        locals: rank.saturating_mul(4).saturating_add(2),
    }
}

/// What decoding one element of a packed 16-bit leaf adds over a plain load: the word index, the half select,
/// the shift and mask, and the widening (the binary16 decode is the larger of the two lanes).
pub(super) const PACKED_LANE_READ: BodySize = BodySize {
    instructions: 32,
    locals: 32,
};

/// The scratch locals [`emit_view_offset`] reuses across the leaves of one body.
pub(super) struct OffsetScratch {
    rem: Local,
    div: Local,
    md: Local,
    term: Local,
    off_new: Local,
}

impl OffsetScratch {
    pub(super) fn new(al: &mut Alloc) -> Self {
        Self {
            rem: al.add(Ty::Usize, false),
            div: al.add(Ty::Usize, false),
            md: al.add(Ty::Usize, false),
            term: al.add(Ty::Usize, false),
            off_new: al.add(Ty::Usize, false),
        }
    }
}

/// Emit `off = base + sum over d of coord_d * eff[d]` for the output element `i`: where a leaf is read in a
/// body whose output has row-major `out_strides`, and `eff` is the leaf's effective strides (zero on a broadcast
/// axis, see [`view_eff_strides`](crate::view_eff_strides)). A leaf that is not broadcast and not strided differently from the output
/// reads at `i + base`. Otherwise the output coordinates are unraveled by a running remainder (div, mul, sub),
/// never `urem`: NVPTX software-emulates the i64 remainder and miscompiles it for a large dividend, which
/// corrupted broadcast reads at large `N` (prefill garbled at n=864; power-of-2 dims lower to AND and were safe).
pub(super) fn emit_view_offset(
    scratch: &OffsetScratch,
    out_strides: &[usize],
    eff: &[usize],
    base: usize,
    i: Local,
    off: Local,
    body: &mut Vec<Statement>,
) {
    let OffsetScratch {
        rem,
        div,
        md,
        term,
        off_new,
    } = *scratch;
    let cu = |x: usize| Operand::Const(Constant::Usize(x as u64));
    body.push(Statement::Assign(Place::local(off), Rvalue::Use(cu(base))));
    if eff == out_strides {
        if base == 0 {
            body.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(i))),
            ));
        } else {
            body.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(i)), copy(Place::local(off))),
            ));
            body.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
        return;
    }
    body.push(Statement::Assign(
        Place::local(rem),
        Rvalue::Use(copy(Place::local(i))),
    ));
    for (d, &stride) in eff.iter().enumerate() {
        body.push(Statement::Assign(
            Place::local(div),
            Rvalue::BinaryOp(BinOp::Div, copy(Place::local(rem)), cu(out_strides[d])),
        ));
        if stride != 0 {
            body.push(Statement::Assign(
                Place::local(term),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(div)), cu(stride)),
            ));
            body.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(off)),
                    copy(Place::local(term)),
                ),
            ));
            body.push(Statement::Assign(
                Place::local(off),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
        if d + 1 < eff.len() {
            body.push(Statement::Assign(
                Place::local(md),
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(div)), cu(out_strides[d])),
            ));
            body.push(Statement::Assign(
                Place::local(off_new),
                Rvalue::BinaryOp(BinOp::Sub, copy(Place::local(rem)), copy(Place::local(md))),
            ));
            body.push(Statement::Assign(
                Place::local(rem),
                Rvalue::Use(copy(Place::local(off_new))),
            ));
        }
    }
}

/// A checked upper bound on the body [`fused_views`](crate::fused_views), [`fused_views_vec4`](crate::fused_views_vec4),
/// and [`fused_i32_views_grid_pack`](crate::fused_i32_views_grid_pack) build for `k` over an output of
/// `rank` axes and a `pack_lanes`-wide packed store (or 4-element `vec4` form). Computed from the
/// recipe alone, so a caller can refuse a region before any statement is built;
/// `pointwise_size_bounds_every_ops_generated_body` holds it at or above what the generators emit.
pub(crate) fn pointwise_size(
    k: &FusedKernel,
    rank: usize,
    pack_lanes: usize,
    vec4: bool,
) -> BodySize {
    const FIXED: BodySize = BodySize {
        instructions: 32,
        // The thread index, length, guard and index scratch, the packed store offset and the 2-D grid
        // fold registers, with the output parameter.
        locals: 24,
    };
    let lane_refs = k
        .steps
        .iter()
        .flat_map(|step| &step.inputs)
        .chain(std::iter::once(&k.output))
        .filter(|input| matches!(input, FusedInput::LeafLane { .. }))
        .count()
        .saturating_add(pack_lanes);
    let read = leaf_read_size(rank);
    let params = BodySize {
        instructions: 0,
        locals: k.n_leaves(),
    };
    // A two-byte float region widens each value operand of a step and narrows its result.
    let narrow = k
        .leaf_tys
        .iter()
        .any(|leaf| matches!(leaf, LeafTy::BF16 | LeafTy::F16));
    let steps = k.steps.iter().fold(BodySize::default(), |sum, step| {
        let widening = if narrow {
            let casts = step.inputs.len().saturating_add(1);
            BodySize {
                instructions: casts,
                locals: casts,
            }
        } else {
            BodySize::default()
        };
        sum.plus(step.op.step_size()).plus(widening)
    });
    // `fused_views_vec4` splats each `Lit` operand, each `Recip` constant `1.0`, and worst-case
    // inner-broadcast leaves (`Vec4ReadMode::Splat` adds a scalar load + `VectorSplat`).
    let vec4_extra = if vec4 {
        let lit_splats = k
            .steps
            .iter()
            .flat_map(|step| &step.inputs)
            .chain(std::iter::once(&k.output))
            .filter(|input| matches!(input, FusedInput::Lit(_)))
            .count();
        let recip_splats = k
            .steps
            .iter()
            .filter(|step| matches!(step.op, FusedScalarOp::Recip))
            .count();
        let extra = lit_splats
            .saturating_add(recip_splats)
            .saturating_add(k.n_leaves());
        BodySize {
            instructions: extra,
            locals: extra,
        }
    } else {
        BodySize::default()
    };
    FIXED
        .plus(params)
        .plus(read.times(k.n_leaves().saturating_add(lane_refs)))
        .plus(steps)
        .plus(vec4_extra)
        .plus(BodySize {
            instructions: pack_lanes.saturating_mul(3),
            locals: 0,
        })
}

/// A checked upper bound on the body [`fused_row_parallel_views`](crate::fused_row_parallel_views) builds for `k` over an output of
/// `rank` axes at workgroup width `w` and `schedule`: the hoisted row-base prologue, straight-line
/// scalar steps, per-reduction combine (subgroup butterfly or LDS tree), and unrolled/vectorized
/// element evaluations across every pass.
pub(crate) fn row_size(k: &RowKernel, rank: usize, w: usize, schedule: RowSchedule) -> BodySize {
    const FIXED: BodySize = BodySize {
        instructions: 40,
        locals: 24,
    };
    let reductions = k
        .steps
        .iter()
        .filter(|step| matches!(step, RowOp::Reduce { .. }))
        .count();
    let chain = k
        .steps
        .iter()
        .fold(BodySize::default(), |sum, step| match step {
            RowOp::Pointwise { op, .. } => sum.plus(op.step_size()),
            RowOp::Reduce { .. } => sum,
            RowOp::ScalarLeaf { .. } => sum.plus(PACKED_LANE_READ).plus(BodySize {
                instructions: 4,
                locals: 4,
            }),
        });
    let packed_leaves = k
        .leaf_storage
        .iter()
        .filter(|&&storage| storage != BufferStorage::f32())
        .count();
    let vec_width = if schedule.multi_row {
        1
    } else {
        schedule.vec_width.max(1)
    };
    let has_vec4 = vec_width == RowSchedule::VEC4_WIDTH && k.n_cols >= RowSchedule::VEC4_WIDTH;
    let n_groups = if has_vec4 {
        k.n_cols / RowSchedule::VEC4_WIDTH
    } else {
        k.n_cols
    };
    let iters = n_groups.div_ceil(w.max(1));
    let unrolled_groups = if !schedule.multi_row
        && schedule.cache_max_iters > 0
        && reductions >= 1
        && iters > 0
        && iters <= schedule.cache_max_iters
    {
        iters
    } else {
        1
    };
    let tail_elems = if has_vec4 && !k.n_cols.is_multiple_of(RowSchedule::VEC4_WIDTH) {
        (k.n_cols % RowSchedule::VEC4_WIDTH).div_ceil(w.max(1))
    } else {
        0
    };
    let elems_per_pass = unrolled_groups
        .saturating_mul(if has_vec4 { RowSchedule::VEC4_WIDTH } else { 1 })
        .saturating_add(tail_elems);
    // Prologue hoists one row-base computation per leaf (at most 7 instructions and 5 locals per
    // outer axis) plus optional cache register pre-initialization.
    let prologue = BodySize {
        instructions: rank.saturating_mul(7).saturating_add(4),
        locals: rank.saturating_mul(5).saturating_add(2),
    }
    .times(k.n_leaves)
    .plus(BodySize {
        instructions: k.n_leaves.saturating_mul(elems_per_pass),
        locals: k.n_leaves.saturating_mul(elems_per_pass),
    });
    // Per evaluated element: leaf read (scalar or vector lane extract + optional cache write),
    // packed decode, pointwise chain, and per-element accumulation/store bookkeeping.
    let per_elem = BodySize {
        instructions: 6,
        locals: 5,
    }
    .times(k.n_leaves)
    .plus(PACKED_LANE_READ.times(packed_leaves))
    .plus(chain)
    .plus(BodySize {
        instructions: 10,
        locals: 6,
    });
    let pass = per_elem.times(elems_per_pass).plus(BodySize {
        instructions: unrolled_groups
            .saturating_add(tail_elems)
            .saturating_mul(8)
            .saturating_add(10),
        locals: unrolled_groups
            .saturating_add(tail_elems)
            .saturating_mul(4)
            .saturating_add(4),
    });
    let reduction = if schedule.multi_row {
        BodySize {
            instructions: 4,
            locals: 2,
        }
    } else if schedule.subgroup_reduce {
        // Up to 5 level-1 + 5 level-2 butterfly shuffles (3 stmts, 2 locals each) plus leader
        // LDS write/read and index bit ops.
        BodySize {
            instructions: 44,
            locals: 30,
        }
    } else {
        BodySize {
            instructions: lds_tree_block_count(w)
                .max(1)
                .saturating_mul(6)
                .saturating_add(8) as usize,
            locals: 5,
        }
    };
    let write = BodySize {
        instructions: 12,
        locals: 4,
    };
    let extra_writes = k.side_outputs.len().saturating_mul(elems_per_pass)
        + usize::from(k.writes_per_row_scalar(k.output));
    FIXED
        .plus(BodySize {
            instructions: 0,
            locals: k.n_leaves.saturating_add(k.steps.len()),
        })
        .plus(prologue)
        .plus(chain)
        .plus(pass.times(reductions.saturating_add(1)))
        .plus(reduction.times(reductions))
        .plus(write.times(extra_writes))
}
