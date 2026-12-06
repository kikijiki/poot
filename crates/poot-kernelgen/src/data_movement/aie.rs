//! Serialized single-core AIE tile programs for tiled movements that need either a tile-local step cursor
//! (`GatherCut::Axis`) or a multi-tile pipeline to stay within `tile_input_channels = 2` (runtime-index
//! `DynamicUpdateSlice`).
//!
//! Every body here is already one scalar thread (`workgroup_size = [1, 1, 1]`) with no grid to serialize,
//! uses only AIE-supported element types (`F32`, `I32`, `BF16`), and contains no BF16 arithmetic operators.

use poot_kernel_ir::{BinOp, Body, Constant, Local, Operand, Place, Rvalue, Ty};

use super::builder::Cfg;
use crate::emit::{copy, cu};
use crate::helpers::{elem, ld, local, slice_dtype};

fn ci32(v: i32) -> Operand {
    Operand::Const(Constant::I32(v))
}

/// Zero bit-pattern scalar of `ty` (`+0.0` for F32/BF16, `0` for I32).
fn zero_of(cfg: &mut Cfg, ty: &Ty) -> Local {
    match ty {
        Ty::F32 => cfg.let_(Ty::F32, Rvalue::Use(Operand::Const(Constant::F32(0.0)))),
        Ty::I32 => cfg.let_(Ty::I32, Rvalue::Use(ci32(0))),
        Ty::BF16 => cfg.let_(
            Ty::BF16,
            Rvalue::Cast {
                to: Ty::BF16,
                operand: Operand::Const(Constant::F32(0.0)),
            },
        ),
        other => unreachable!("unsupported AIE movement element type: {other:?}"),
    }
}

/// One step of an axis-streamed gather (`GatherCut::Axis`):
/// parameters `(table_chunk: &[T], index: &[i32], out: &mut [T], cursor: &mut [i32])`.
///
/// The tile holds `index` (`[index_numel]`) and `out` (`[tile_o, index_numel, tile_i]`) across all steps,
/// streaming `[tile_o, chunk_v, tile_i]` chunks of the table. Step 0 (`carried = false`) starts at row 0;
/// each carried step reads `cursor[0]`, copies any index landing in `[base, base + chunk_v)`, and writes
/// `cursor[0] = base + chunk_v`.
pub(crate) fn gather_axis_chunk_body(
    name: &str,
    elem_ty: &Ty,
    tile_o: usize,
    chunk_v: usize,
    tile_i: usize,
    index_numel: usize,
    carried: bool,
) -> Option<Body> {
    let chunk_i32 = i32::try_from(chunk_v).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(elem_ty.clone(), true), true),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (table, index, out, cursor) = (local(1), local(2), local(3), local(4));
    let mut cfg = Cfg::new(params);
    let zero_u = cfg.usize_const(0);
    let base = if carried {
        cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(cursor, zero_u))))
    } else {
        cfg.let_(Ty::I32, Rvalue::Use(ci32(0)))
    };
    let limit = cfg.bin(Ty::I32, BinOp::Add, copy(base), ci32(chunk_i32));

    let pos = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(pos), cu(index_numel)),
        |cfg| {
            let idx = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(index, pos))));
            let ge = cfg.bin(Ty::Bool, BinOp::Ge, copy(idx), copy(base));
            let lt = cfg.bin(Ty::Bool, BinOp::Lt, copy(idx), copy(limit));
            let hit = cfg.both(ge, lt);
            cfg.if_then(hit, |cfg| {
                let rel_i32 = cfg.bin(Ty::I32, BinOp::Sub, copy(idx), copy(base));
                let rel = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: copy(rel_i32),
                    },
                );
                let src_row_in_slab = cfg.bin(Ty::Usize, BinOp::Mul, copy(rel), cu(tile_i));
                let dst_row_in_slab = cfg.bin(Ty::Usize, BinOp::Mul, copy(pos), cu(tile_i));
                if tile_o == 1 {
                    let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    cfg.while_(
                        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(tile_i)),
                        |cfg| {
                            let src =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(src_row_in_slab), copy(c));
                            let dst =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(dst_row_in_slab), copy(c));
                            let val = cfg.let_(
                                elem_ty.clone(),
                                Rvalue::Use(Operand::Copy(elem(table, src))),
                            );
                            cfg.assign(elem(out, dst), Rvalue::Use(copy(val)));
                            let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                            cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                        },
                    );
                } else {
                    let o = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    let table_slab = chunk_v * tile_i;
                    let out_slab = index_numel * tile_i;
                    cfg.while_(
                        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(o), cu(tile_o)),
                        |cfg| {
                            let src_o = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(table_slab));
                            let src_base =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(src_o), copy(src_row_in_slab));
                            let dst_o = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(out_slab));
                            let dst_base =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(dst_o), copy(dst_row_in_slab));
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(tile_i)),
                                |cfg| {
                                    let src =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(src_base), copy(c));
                                    let dst =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(dst_base), copy(c));
                                    let val = cfg.let_(
                                        elem_ty.clone(),
                                        Rvalue::Use(Operand::Copy(elem(table, src))),
                                    );
                                    cfg.assign(elem(out, dst), Rvalue::Use(copy(val)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                            let next_o = cfg.bin(Ty::Usize, BinOp::Add, copy(o), cu(1));
                            cfg.assign(Place::local(o), Rvalue::Use(copy(next_o)));
                        },
                    );
                }
            });
            let next_pos = cfg.bin(Ty::Usize, BinOp::Add, copy(pos), cu(1));
            cfg.assign(Place::local(pos), Rvalue::Use(copy(next_pos)));
        },
    );
    cfg.assign(elem(cursor, zero_u), Rvalue::Use(copy(limit)));
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 0 of a 3-tile runtime-index `DynamicUpdateSlice`: mask the base chunk by writing all-zero bits
/// inside `[start, start + extent)` and keeping `base` unchanged outside.
/// Parameters: `(base: &[T], index: &[i32], masked: &mut [T])`.
pub(crate) fn update_slice_mask_body(
    name: &str,
    elem_ty: &Ty,
    chunk_outer: usize,
    axis_len: usize,
    extent: usize,
    chunk_inner: usize,
) -> Option<Body> {
    let extent_i32 = i32::try_from(extent).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(elem_ty.clone(), true), true),
    ];
    let (base, index, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let zero_u = cfg.usize_const(0);
    let start_i32 = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(index, zero_u))));
    let end_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(start_i32), ci32(extent_i32));
    let zero = zero_of(&mut cfg, elem_ty);

    let o = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(o), cu(chunk_outer)),
        |cfg| {
            let o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(axis_len * chunk_inner));
            let a = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(a), cu(axis_len)),
                |cfg| {
                    let a_i32 = cfg.let_(
                        Ty::I32,
                        Rvalue::Cast {
                            to: Ty::I32,
                            operand: copy(a),
                        },
                    );
                    let ge = cfg.bin(Ty::Bool, BinOp::Ge, copy(a_i32), copy(start_i32));
                    let lt = cfg.bin(Ty::Bool, BinOp::Lt, copy(a_i32), copy(end_i32));
                    let inside = cfg.both(ge, lt);
                    let a_off = cfg.bin(Ty::Usize, BinOp::Mul, copy(a), cu(chunk_inner));
                    let row_base = cfg.bin(Ty::Usize, BinOp::Add, copy(o_base), copy(a_off));
                    cfg.if_else(
                        inside,
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let idx =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                                    cfg.assign(elem(out, idx), Rvalue::Use(copy(zero)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let idx =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                                    let val = cfg.let_(
                                        elem_ty.clone(),
                                        Rvalue::Use(Operand::Copy(elem(base, idx))),
                                    );
                                    cfg.assign(elem(out, idx), Rvalue::Use(copy(val)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                    );
                    let next_a = cfg.bin(Ty::Usize, BinOp::Add, copy(a), cu(1));
                    cfg.assign(Place::local(a), Rvalue::Use(copy(next_a)));
                },
            );
            let next_o = cfg.bin(Ty::Usize, BinOp::Add, copy(o), cu(1));
            cfg.assign(Place::local(o), Rvalue::Use(copy(next_o)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 1 of a 3-tile runtime-index `DynamicUpdateSlice`: place `update` (narrowing `update_ty -> out_ty`
/// when they differ) into `[start, start + extent)` and write all-zero bits outside.
/// Parameters: `(update: &[U], index: &[i32], placed: &mut [T])`.
pub(crate) fn update_slice_place_body(
    name: &str,
    out_ty: &Ty,
    update_ty: &Ty,
    chunk_outer: usize,
    axis_len: usize,
    extent: usize,
    chunk_inner: usize,
) -> Option<Body> {
    let extent_i32 = i32::try_from(extent).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(update_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(out_ty.clone(), true), true),
    ];
    let (update, index, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let zero_u = cfg.usize_const(0);
    let start_i32 = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(index, zero_u))));
    let end_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(start_i32), ci32(extent_i32));
    let zero = zero_of(&mut cfg, out_ty);

    let o = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(o), cu(chunk_outer)),
        |cfg| {
            let out_o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(axis_len * chunk_inner));
            let upd_o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(extent * chunk_inner));
            let a = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(a), cu(axis_len)),
                |cfg| {
                    let a_i32 = cfg.let_(
                        Ty::I32,
                        Rvalue::Cast {
                            to: Ty::I32,
                            operand: copy(a),
                        },
                    );
                    let ge = cfg.bin(Ty::Bool, BinOp::Ge, copy(a_i32), copy(start_i32));
                    let lt = cfg.bin(Ty::Bool, BinOp::Lt, copy(a_i32), copy(end_i32));
                    let inside = cfg.both(ge, lt);
                    let a_off = cfg.bin(Ty::Usize, BinOp::Mul, copy(a), cu(chunk_inner));
                    let out_row = cfg.bin(Ty::Usize, BinOp::Add, copy(out_o_base), copy(a_off));
                    cfg.if_else(
                        inside,
                        |cfg| {
                            let rel_i32 =
                                cfg.bin(Ty::I32, BinOp::Sub, copy(a_i32), copy(start_i32));
                            let rel = cfg.let_(
                                Ty::Usize,
                                Rvalue::Cast {
                                    to: Ty::Usize,
                                    operand: copy(rel_i32),
                                },
                            );
                            let upd_a_off =
                                cfg.bin(Ty::Usize, BinOp::Mul, copy(rel), cu(chunk_inner));
                            let upd_row =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(upd_o_base), copy(upd_a_off));
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let src =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(upd_row), copy(c));
                                    let dst =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(out_row), copy(c));
                                    let raw = cfg.let_(
                                        update_ty.clone(),
                                        Rvalue::Use(Operand::Copy(elem(update, src))),
                                    );
                                    let val = if update_ty == out_ty {
                                        raw
                                    } else {
                                        cfg.let_(
                                            out_ty.clone(),
                                            Rvalue::Cast {
                                                to: out_ty.clone(),
                                                operand: copy(raw),
                                            },
                                        )
                                    };
                                    cfg.assign(elem(out, dst), Rvalue::Use(copy(val)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let dst =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(out_row), copy(c));
                                    cfg.assign(elem(out, dst), Rvalue::Use(copy(zero)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                    );
                    let next_a = cfg.bin(Ty::Usize, BinOp::Add, copy(a), cu(1));
                    cfg.assign(Place::local(a), Rvalue::Use(copy(next_a)));
                },
            );
            let next_o = cfg.bin(Ty::Usize, BinOp::Add, copy(o), cu(1));
            cfg.assign(Place::local(o), Rvalue::Use(copy(next_o)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 2 of a 3-tile runtime-index `DynamicUpdateSlice`: bit-exact merge of the masked base `t0` and
/// the placed update `t1` (at every element at least one of `t0` and `t1` has all-zero bits, so bitwise OR
/// on `I32`/`F32` and `ab != 0 ? a : b` on `BF16` preserve `-0.0`, infinities, subnormals and NaNs
/// bit-for-bit).
/// Parameters: `(t0: &[T], t1: &[T], out: &mut [T])`.
pub(crate) fn update_slice_merge_body(name: &str, elem_ty: &Ty, numel: usize) -> Body {
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(elem_ty.clone(), true), true),
    ];
    let (t0, t1, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let i = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(i), cu(numel)),
        |cfg| {
            let a = cfg.let_(elem_ty.clone(), Rvalue::Use(Operand::Copy(elem(t0, i))));
            let b = cfg.let_(elem_ty.clone(), Rvalue::Use(Operand::Copy(elem(t1, i))));
            let merged = match elem_ty {
                Ty::I32 => cfg.bin(Ty::I32, BinOp::BitOr, copy(a), copy(b)),
                Ty::F32 => {
                    let ab = cfg.let_(
                        Ty::U32,
                        Rvalue::Bitcast {
                            to: Ty::U32,
                            operand: copy(a),
                        },
                    );
                    let bb = cfg.let_(
                        Ty::U32,
                        Rvalue::Bitcast {
                            to: Ty::U32,
                            operand: copy(b),
                        },
                    );
                    let or = cfg.bin(Ty::U32, BinOp::BitOr, copy(ab), copy(bb));
                    cfg.let_(
                        Ty::F32,
                        Rvalue::Bitcast {
                            to: Ty::F32,
                            operand: copy(or),
                        },
                    )
                }
                Ty::BF16 => {
                    let af = cfg.let_(
                        Ty::F32,
                        Rvalue::Cast {
                            to: Ty::F32,
                            operand: copy(a),
                        },
                    );
                    let ab = cfg.let_(
                        Ty::U32,
                        Rvalue::Bitcast {
                            to: Ty::U32,
                            operand: copy(af),
                        },
                    );
                    let nz = cfg.bin(
                        Ty::Bool,
                        BinOp::Ne,
                        copy(ab),
                        Operand::Const(Constant::U32(0)),
                    );
                    cfg.let_(
                        Ty::BF16,
                        Rvalue::Select {
                            condition: copy(nz),
                            if_true: copy(a),
                            if_false: copy(b),
                        },
                    )
                }
                other => unreachable!("unsupported AIE merge element type: {other:?}"),
            };
            cfg.assign(elem(out, i), Rvalue::Use(copy(merged)));
            let next_i = cfg.bin(Ty::Usize, BinOp::Add, copy(i), cu(1));
            cfg.assign(Place::local(i), Rvalue::Use(copy(next_i)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    body
}

/// Shape of one axis-streamed runtime-index `DynamicUpdateSlice` chunk.
#[derive(Clone, Copy)]
pub(crate) struct UpdateSliceAxisChunk {
    pub(crate) chunk_outer: usize,
    pub(crate) chunk_axis: usize,
    pub(crate) extent: usize,
    pub(crate) chunk_inner: usize,
}

/// Role 0 of a 3-tile axis-streamed runtime-index `DynamicUpdateSlice`: mask the current axis chunk
/// `[a_base, a_base + chunk_axis)` of `base`, zeroing rows inside `[start, start + extent)` and keeping
/// `base` outside, advancing `cursor[0] = a_base + chunk_axis`.
/// Parameters: `(base: &[T], index: &[i32], masked: &mut [T], cursor: &mut [i32])`.
pub(crate) fn update_slice_axis_mask_body(
    name: &str,
    elem_ty: &Ty,
    chunk: UpdateSliceAxisChunk,
    carried: bool,
) -> Option<Body> {
    let UpdateSliceAxisChunk {
        chunk_outer,
        chunk_axis,
        extent,
        chunk_inner,
    } = chunk;
    let extent_i32 = i32::try_from(extent).ok()?;
    let chunk_axis_i32 = i32::try_from(chunk_axis).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(elem_ty.clone(), true), true),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (base, index, out, cursor) = (local(1), local(2), local(3), local(4));
    let mut cfg = Cfg::new(params);
    let zero_u = cfg.usize_const(0);
    let a_base = if carried {
        cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(cursor, zero_u))))
    } else {
        cfg.let_(Ty::I32, Rvalue::Use(ci32(0)))
    };
    let start_i32 = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(index, zero_u))));
    let end_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(start_i32), ci32(extent_i32));
    let zero = zero_of(&mut cfg, elem_ty);

    let o = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(o), cu(chunk_outer)),
        |cfg| {
            let o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(chunk_axis * chunk_inner));
            let a = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(a), cu(chunk_axis)),
                |cfg| {
                    let a_local_i32 = cfg.let_(
                        Ty::I32,
                        Rvalue::Cast {
                            to: Ty::I32,
                            operand: copy(a),
                        },
                    );
                    let a_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(a_base), copy(a_local_i32));
                    let ge = cfg.bin(Ty::Bool, BinOp::Ge, copy(a_i32), copy(start_i32));
                    let lt = cfg.bin(Ty::Bool, BinOp::Lt, copy(a_i32), copy(end_i32));
                    let inside = cfg.both(ge, lt);
                    let a_off = cfg.bin(Ty::Usize, BinOp::Mul, copy(a), cu(chunk_inner));
                    let row_base = cfg.bin(Ty::Usize, BinOp::Add, copy(o_base), copy(a_off));
                    cfg.if_else(
                        inside,
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let idx =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                                    cfg.assign(elem(out, idx), Rvalue::Use(copy(zero)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let idx =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                                    let val = cfg.let_(
                                        elem_ty.clone(),
                                        Rvalue::Use(Operand::Copy(elem(base, idx))),
                                    );
                                    cfg.assign(elem(out, idx), Rvalue::Use(copy(val)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                    );
                    let next_a = cfg.bin(Ty::Usize, BinOp::Add, copy(a), cu(1));
                    cfg.assign(Place::local(a), Rvalue::Use(copy(next_a)));
                },
            );
            let next_o = cfg.bin(Ty::Usize, BinOp::Add, copy(o), cu(1));
            cfg.assign(Place::local(o), Rvalue::Use(copy(next_o)));
        },
    );
    let next_base = cfg.bin(Ty::I32, BinOp::Add, copy(a_base), ci32(chunk_axis_i32));
    cfg.assign(elem(cursor, zero_u), Rvalue::Use(copy(next_base)));
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 1 of a 3-tile axis-streamed runtime-index `DynamicUpdateSlice`: place `update` (held across all
/// axis steps, narrowing `update_ty -> out_ty` when they differ) into rows of `[a_base, a_base + chunk_axis)`
/// that fall inside `[start, start + extent)`, zeroing outside, and advance `cursor[0] = a_base + chunk_axis`.
/// Parameters: `(update: &[U], index: &[i32], placed: &mut [T], cursor: &mut [i32])`.
pub(crate) fn update_slice_axis_place_body(
    name: &str,
    out_ty: &Ty,
    update_ty: &Ty,
    chunk: UpdateSliceAxisChunk,
    carried: bool,
) -> Option<Body> {
    let UpdateSliceAxisChunk {
        chunk_outer,
        chunk_axis,
        extent,
        chunk_inner,
    } = chunk;
    let extent_i32 = i32::try_from(extent).ok()?;
    let chunk_axis_i32 = i32::try_from(chunk_axis).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(update_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(out_ty.clone(), true), true),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (update, index, out, cursor) = (local(1), local(2), local(3), local(4));
    let mut cfg = Cfg::new(params);
    let zero_u = cfg.usize_const(0);
    let a_base = if carried {
        cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(cursor, zero_u))))
    } else {
        cfg.let_(Ty::I32, Rvalue::Use(ci32(0)))
    };
    let start_i32 = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(index, zero_u))));
    let end_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(start_i32), ci32(extent_i32));
    let zero = zero_of(&mut cfg, out_ty);

    let o = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(o), cu(chunk_outer)),
        |cfg| {
            let out_o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(chunk_axis * chunk_inner));
            let upd_o_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(o), cu(extent * chunk_inner));
            let a = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(a), cu(chunk_axis)),
                |cfg| {
                    let a_local_i32 = cfg.let_(
                        Ty::I32,
                        Rvalue::Cast {
                            to: Ty::I32,
                            operand: copy(a),
                        },
                    );
                    let a_i32 = cfg.bin(Ty::I32, BinOp::Add, copy(a_base), copy(a_local_i32));
                    let ge = cfg.bin(Ty::Bool, BinOp::Ge, copy(a_i32), copy(start_i32));
                    let lt = cfg.bin(Ty::Bool, BinOp::Lt, copy(a_i32), copy(end_i32));
                    let inside = cfg.both(ge, lt);
                    let a_off = cfg.bin(Ty::Usize, BinOp::Mul, copy(a), cu(chunk_inner));
                    let out_row = cfg.bin(Ty::Usize, BinOp::Add, copy(out_o_base), copy(a_off));
                    cfg.if_else(
                        inside,
                        |cfg| {
                            let rel_i32 =
                                cfg.bin(Ty::I32, BinOp::Sub, copy(a_i32), copy(start_i32));
                            let rel = cfg.let_(
                                Ty::Usize,
                                Rvalue::Cast {
                                    to: Ty::Usize,
                                    operand: copy(rel_i32),
                                },
                            );
                            let upd_a_off =
                                cfg.bin(Ty::Usize, BinOp::Mul, copy(rel), cu(chunk_inner));
                            let upd_row =
                                cfg.bin(Ty::Usize, BinOp::Add, copy(upd_o_base), copy(upd_a_off));
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let src =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(upd_row), copy(c));
                                    let dst =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(out_row), copy(c));
                                    let raw = cfg.let_(
                                        update_ty.clone(),
                                        Rvalue::Use(Operand::Copy(elem(update, src))),
                                    );
                                    let val = if update_ty == out_ty {
                                        raw
                                    } else {
                                        cfg.let_(
                                            out_ty.clone(),
                                            Rvalue::Cast {
                                                to: out_ty.clone(),
                                                operand: copy(raw),
                                            },
                                        )
                                    };
                                    cfg.assign(elem(out, dst), Rvalue::Use(copy(val)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                        |cfg| {
                            let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                            cfg.while_(
                                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                                |cfg| {
                                    let dst =
                                        cfg.bin(Ty::Usize, BinOp::Add, copy(out_row), copy(c));
                                    cfg.assign(elem(out, dst), Rvalue::Use(copy(zero)));
                                    let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                                    cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                                },
                            );
                        },
                    );
                    let next_a = cfg.bin(Ty::Usize, BinOp::Add, copy(a), cu(1));
                    cfg.assign(Place::local(a), Rvalue::Use(copy(next_a)));
                },
            );
            let next_o = cfg.bin(Ty::Usize, BinOp::Add, copy(o), cu(1));
            cfg.assign(Place::local(o), Rvalue::Use(copy(next_o)));
        },
    );
    let next_base = cfg.bin(Ty::I32, BinOp::Add, copy(a_base), ci32(chunk_axis_i32));
    cfg.assign(elem(cursor, zero_u), Rvalue::Use(copy(next_base)));
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 0 of a 3-tile `ScatterUpdate`: mask rows of `base[pool_rows, chunk_inner]` that appear in
/// `slots[n_rows]` to all-zero bits, keeping all other rows of `base` unchanged.
/// Parameters: `(base: &[T], slots: &[i32], masked: &mut [T])`.
pub(crate) fn scatter_update_mask_body(
    name: &str,
    elem_ty: &Ty,
    pool_rows: usize,
    n_rows: usize,
    chunk_inner: usize,
) -> Option<Body> {
    let _ = i32::try_from(pool_rows).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(elem_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(elem_ty.clone(), true), true),
    ];
    let (base, slots, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let zero = zero_of(&mut cfg, elem_ty);

    let r = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(r), cu(pool_rows)),
        |cfg| {
            let r_i32 = cfg.let_(
                Ty::I32,
                Rvalue::Cast {
                    to: Ty::I32,
                    operand: copy(r),
                },
            );
            let overwritten = cfg.var(Ty::Bool, Rvalue::Use(Operand::Const(Constant::Bool(false))));
            let t = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(t), cu(n_rows)),
                |cfg| {
                    let s = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(slots, t))));
                    let hit = cfg.bin(Ty::Bool, BinOp::Eq, copy(s), copy(r_i32));
                    cfg.if_then(hit, |cfg| {
                        cfg.assign(
                            Place::local(overwritten),
                            Rvalue::Use(Operand::Const(Constant::Bool(true))),
                        );
                    });
                    let next_t = cfg.bin(Ty::Usize, BinOp::Add, copy(t), cu(1));
                    cfg.assign(Place::local(t), Rvalue::Use(copy(next_t)));
                },
            );
            let row_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(r), cu(chunk_inner));
            cfg.if_else(
                overwritten,
                |cfg| {
                    let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    cfg.while_(
                        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                        |cfg| {
                            let idx = cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                            cfg.assign(elem(out, idx), Rvalue::Use(copy(zero)));
                            let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                            cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                        },
                    );
                },
                |cfg| {
                    let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                    cfg.while_(
                        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                        |cfg| {
                            let idx = cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(c));
                            let val = cfg
                                .let_(elem_ty.clone(), Rvalue::Use(Operand::Copy(elem(base, idx))));
                            cfg.assign(elem(out, idx), Rvalue::Use(copy(val)));
                            let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                            cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                        },
                    );
                },
            );
            let next_r = cfg.bin(Ty::Usize, BinOp::Add, copy(r), cu(1));
            cfg.assign(Place::local(r), Rvalue::Use(copy(next_r)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// Role 1 of a 3-tile `ScatterUpdate`: zero-fill `placed[pool_rows, chunk_inner]`, then for each
/// `t in 0..n_rows` where `0 <= slots[t] < pool_rows`, copy `src[t, :]` (narrowing `src_ty -> out_ty`
/// when they differ) into `placed[slots[t], :]`.
/// Parameters: `(src: &[U], slots: &[i32], placed: &mut [T])`.
pub(crate) fn scatter_update_place_body(
    name: &str,
    out_ty: &Ty,
    src_ty: &Ty,
    pool_rows: usize,
    n_rows: usize,
    chunk_inner: usize,
) -> Option<Body> {
    let pool_i32 = i32::try_from(pool_rows).ok()?;
    let total = pool_rows.checked_mul(chunk_inner)?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(src_ty.clone(), false), false),
        ld(slice_dtype(Ty::I32, false), false),
        ld(slice_dtype(out_ty.clone(), true), true),
    ];
    let (src, slots, out) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);
    let zero = zero_of(&mut cfg, out_ty);

    let z = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(z), cu(total)),
        |cfg| {
            cfg.assign(elem(out, z), Rvalue::Use(copy(zero)));
            let next_z = cfg.bin(Ty::Usize, BinOp::Add, copy(z), cu(1));
            cfg.assign(Place::local(z), Rvalue::Use(copy(next_z)));
        },
    );

    let t = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(t), cu(n_rows)),
        |cfg| {
            let s = cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(slots, t))));
            let ge0 = cfg.bin(Ty::Bool, BinOp::Ge, copy(s), ci32(0));
            let lt_pool = cfg.bin(Ty::Bool, BinOp::Lt, copy(s), ci32(pool_i32));
            let valid = cfg.both(ge0, lt_pool);
            cfg.if_then(valid, |cfg| {
                let dst_row_u = cfg.let_(
                    Ty::Usize,
                    Rvalue::Cast {
                        to: Ty::Usize,
                        operand: copy(s),
                    },
                );
                let dst_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(dst_row_u), cu(chunk_inner));
                let src_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(t), cu(chunk_inner));
                let c = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
                cfg.while_(
                    |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(c), cu(chunk_inner)),
                    |cfg| {
                        let s_idx = cfg.bin(Ty::Usize, BinOp::Add, copy(src_base), copy(c));
                        let d_idx = cfg.bin(Ty::Usize, BinOp::Add, copy(dst_base), copy(c));
                        let raw =
                            cfg.let_(src_ty.clone(), Rvalue::Use(Operand::Copy(elem(src, s_idx))));
                        let val = if src_ty == out_ty {
                            raw
                        } else {
                            cfg.let_(
                                out_ty.clone(),
                                Rvalue::Cast {
                                    to: out_ty.clone(),
                                    operand: copy(raw),
                                },
                            )
                        };
                        cfg.assign(elem(out, d_idx), Rvalue::Use(copy(val)));
                        let next_c = cfg.bin(Ty::Usize, BinOp::Add, copy(c), cu(1));
                        cfg.assign(Place::local(c), Rvalue::Use(copy(next_c)));
                    },
                );
            });
            let next_t = cfg.bin(Ty::Usize, BinOp::Add, copy(t), cu(1));
            cfg.assign(Place::local(t), Rvalue::Use(copy(next_t)));
        },
    );
    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}
