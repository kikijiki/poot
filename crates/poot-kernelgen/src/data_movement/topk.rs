use poot_kernel_ir::{BinOp, Body, Constant, IndexAxis, Operand, Place, Rvalue, Ty};

use crate::attention::{count_to, f32_array, lds_read, lds_write, local_op, ubin, uc};
use crate::data_movement::Cfg;
use crate::emit::cu;
use crate::helpers::{copy, elem, ld, slice_dtype, slice_f32};

/// Tile size staged in workgroup shared memory (`256 * 4 = 1 KiB`).
const LDS_TILE: usize = 256;

/// Workgroup-parallel batched argtop-k index extraction: `rank [rows, e] -> out [rows, k]`.
///
/// One workgroup of `wg` lanes processes one row over a 2-D grid `x_groups` workgroups wide. Each
/// chunk of up to `LDS_TILE` floats is loaded in coalesced parallel reads into workgroup memory,
/// then active target lanes `target in 0..k` scan the staged tile in ascending index order with
/// last-wins assignment (matching `poot_eval`'s scatter `out[rank[i]] = i`, defaulting to `0`).
/// Every barrier lies in workgroup-uniform control flow.
pub(crate) fn arg_top_k_dt(
    name: &str,
    e: usize,
    k: usize,
    rows: usize,
    wg: usize,
    x_groups: usize,
) -> Body {
    let wg = wg.max(1);
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_f32(false), false),          // 1: rank (f32)
        ld(slice_dtype(Ty::I32, true), true), // 2: out (i32)
    ];
    let (rank, out) = (
        poot_kernel_ir::Local { index: 1 },
        poot_kernel_ir::Local { index: 2 },
    );
    let mut c = Cfg::new(params);
    if rows == 0 || k == 0 || e == 0 {
        let mut body = c.finish(name);
        body.workgroup_size = [wg as u32, 1, 1];
        return body;
    }

    let tile = e.min(LDS_TILE);
    let needs_post_barrier = e > tile || k > wg;
    let group_x = c.index(IndexAxis::GroupX);
    let group_y = c.index(IndexAxis::GroupY);
    let lane = c.index(IndexAxis::LocalX);
    let row_offset = uc(&mut c, BinOp::Mul, group_y, x_groups);
    let row = ubin(&mut c, BinOp::Add, row_offset, group_x);
    let in_range = c.bin(Ty::Bool, BinOp::Lt, local_op(row), cu(rows));

    c.if_then(in_range, |c| {
        let row_base = uc(c, BinOp::Mul, row, e);
        let out_base = uc(c, BinOp::Mul, row, k);

        count_to(c, cu(0), cu(k), wg, |c, target_base| {
            let target = ubin(c, BinOp::Add, target_base, lane);
            let target_valid = c.bin(Ty::Bool, BinOp::Lt, local_op(target), cu(k));
            let rf = c.let_(
                Ty::F32,
                Rvalue::Cast {
                    to: Ty::F32,
                    operand: local_op(target),
                },
            );
            let acc = c.var(Ty::I32, Rvalue::Use(Operand::Const(Constant::I32(0))));

            count_to(c, cu(0), cu(e), tile, |c, base| {
                let rem = c.bin(Ty::Usize, BinOp::Sub, cu(e), local_op(base));
                let chunk_len = c.bin(Ty::Usize, BinOp::Min, local_op(rem), cu(tile));
                let chunk_src = ubin(c, BinOp::Add, row_base, base);

                count_to(c, local_op(lane), local_op(chunk_len), wg, |c, j| {
                    let src_idx = ubin(c, BinOp::Add, chunk_src, j);
                    let rv = c.let_(Ty::F32, Rvalue::Use(copy(elem(rank, src_idx))));
                    lds_write(c, 0, j, local_op(rv));
                });
                c.barrier();

                c.if_then(target_valid, |c| {
                    count_to(c, cu(0), local_op(chunk_len), 1, |c, j| {
                        let rv = lds_read(c, 0, j);
                        let eq = c.bin(Ty::Bool, BinOp::Eq, local_op(rv), local_op(rf));
                        c.if_then(eq, |c| {
                            let pos = ubin(c, BinOp::Add, base, j);
                            let pos_i32 = c.let_(
                                Ty::I32,
                                Rvalue::Cast {
                                    to: Ty::I32,
                                    operand: local_op(pos),
                                },
                            );
                            c.assign(Place::local(acc), Rvalue::Use(local_op(pos_i32)));
                        });
                    });
                });
                if needs_post_barrier {
                    c.barrier();
                }
            });

            c.if_then(target_valid, |c| {
                let out_idx = ubin(c, BinOp::Add, out_base, target);
                c.assign(elem(out, out_idx), Rvalue::Use(local_op(acc)));
            });
        });
    });

    let mut body = c.finish(name);
    body.workgroup_size = [wg as u32, 1, 1];
    body.workgroup_locals = vec![f32_array(tile)];
    body
}
