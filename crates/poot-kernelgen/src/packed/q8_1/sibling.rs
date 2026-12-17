//! `SiblingContraction` (`Separate` and `Combined`) body generator under
//! `OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1)` (POOT-1762, FR-004, FR-014).
//!
//! Stages compact raw packed weight blocks (`block.bytes.div_ceil(4)` words/block, funnel-shifted
//! when `block.bytes % 4 != 0`) and one 32-element `Q8_1` activation sub-block in LDS, unpacks
//! signed `s8x4` codes in registers, accumulates with `Rvalue::Dot4I8Signed`, and rescales per
//! `K_step = min(factor_run, 32)` before applying per-sibling or combined epilogues.

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Terminator, Ty, WorkgroupLocalDecl,
};
use poot_quant::WeightFormat;
use poot_target::RoundingConversions;

use super::lds::{
    Q8_1BlockInfo, RawWeightStage, emit_decode_subblock_factors, emit_stage_raw_weight_blocks,
    emit_unpack_s8x4_from_lds,
};
use super::quantize::emit_f16_bits_to_f32;
use crate::KernelGenError;
use crate::contraction::{Epilogue, SiblingGemvMode, emit_combined_epilogue, emit_epilogue};
use crate::emit::{Emit, bin, c32, copy, cu, emit_read_meta};
use crate::helpers::{Alloc, WeightLane, elem, guard, ld, local, slice_dtype, slice_f32};

/// Lanes (and columns) per workgroup for `SiblingQ8_1`.
pub(crate) const SIBLING_Q8_1_COLS: usize = 64;

const W_LDS: u8 = 0;
const A_CODES_LDS: u8 = 1;
const A_META_LDS: u8 = 2;

const META_K: usize = 0;

/// Generate a `SiblingQ8_1` kernel body for `format` and `mode` (`Separate` or `Combined`).
///
/// Param order matches `OpKind::SiblingContraction`:
/// - `Separate`: `(activation: &[i32], words_0..words_{S-1}, ep_leaves.., meta: &[u32], side_out_1..side_out_{S-1}, out_0)`
///   with `meta = [K, N_0, ..., N_{S-1}, wg_end_0, ..., wg_end_{S-1}]`.
/// - `Combined`: `(activation: &[i32], words_0..words_{S-1}, ep_leaves.., meta: &[u32], out)`
///   with `meta = [K, N]`.
pub(crate) fn sibling_q8_1_body(
    name: &str,
    format: WeightFormat,
    mode: &SiblingGemvMode,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let info = Q8_1BlockInfo::of(format)?;
    match mode {
        SiblingGemvMode::Separate { ns, epilogues } => {
            separate_body(name, &info, ns, epilogues, conversions)
        }
        SiblingGemvMode::Combined {
            siblings, epilogue, ..
        } => combined_body(name, &info, *siblings, epilogue, conversions),
    }
}

/// Cooperatively stage 1 row of `Q8_1` activation (`8` code words + `2` meta words) for
/// `q8_block = wb * n_sub + sub` into `A_CODES_LDS` and `A_META_LDS`.
fn stage_single_row_a(
    e: &mut Emit,
    activation: Local,
    b_blocks: Local,
    wb: Local,
    sub: Local,
    n_sub: usize,
    lane: Local,
) {
    let q8_block = {
        let base = if n_sub == 1 {
            wb
        } else {
            bin(e, Ty::Usize, BinOp::Mul, copy(wb), cu(n_sub))
        };
        bin(e, Ty::Usize, BinOp::Add, copy(base), copy(sub))
    };
    let code_slot = bin(e, Ty::Usize, BinOp::Min, copy(lane), cu(7));
    let code_idx = {
        let off = bin(e, Ty::Usize, BinOp::Mul, copy(q8_block), cu(8));
        bin(e, Ty::Usize, BinOp::Add, copy(off), copy(code_slot))
    };
    let code_i32 = e.let_(
        Ty::I32,
        Rvalue::Use(Operand::Copy(elem(activation, code_idx))),
    );
    let code_u32 = e.let_(
        Ty::U32,
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: copy(code_i32),
        },
    );
    e.write_lds(A_CODES_LDS, copy(code_slot), copy(code_u32));

    let meta_slot = bin(e, Ty::Usize, BinOp::Min, copy(lane), cu(1));
    let meta_idx = {
        let m_base = bin(e, Ty::Usize, BinOp::Mul, copy(b_blocks), cu(8));
        let off = bin(e, Ty::Usize, BinOp::Mul, copy(q8_block), cu(2));
        let b_off = bin(e, Ty::Usize, BinOp::Add, copy(m_base), copy(off));
        bin(e, Ty::Usize, BinOp::Add, copy(b_off), copy(meta_slot))
    };
    let meta_i32 = e.let_(
        Ty::I32,
        Rvalue::Use(Operand::Copy(elem(activation, meta_idx))),
    );
    let meta_u32 = e.let_(
        Ty::U32,
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: copy(meta_i32),
        },
    );
    e.write_lds(A_META_LDS, copy(meta_slot), copy(meta_u32));
}

/// Accumulate one 32-element `Q8_1` sub-block for this lane's column `lane` into `acc_f32`.
fn compute_single_col_subblock(
    e: &mut Emit,
    info: &Q8_1BlockInfo,
    acc_f32: Local,
    col_base_word: Local,
    sub: Local,
    conversions: RoundingConversions,
) {
    let sub_k0 = bin(e, Ty::Usize, BinOp::Mul, copy(sub), cu(32));
    let needs_min = info.min.is_some() || info.sub_min.is_some();
    let slices = 32 / info.k_step;
    let words_per_slice = info.k_step / 4;
    let meta0 = e.read_lds(Ty::U32, A_META_LDS, cu(0));
    let d_bits = bin(e, Ty::U32, BinOp::BitAnd, copy(meta0), c32(0xffff));
    let d_x = emit_f16_bits_to_f32(e, conversions, d_bits);

    for half in 0..slices {
        let local_k0 = if half == 0 {
            sub_k0
        } else {
            bin(
                e,
                Ty::Usize,
                BinOp::Add,
                copy(sub_k0),
                cu(half * info.k_step),
            )
        };
        let sum_x = if !needs_min {
            None
        } else if info.k_step == 32 {
            let s_bits = bin(e, Ty::U32, BinOp::Shr, copy(meta0), c32(16));
            Some(emit_f16_bits_to_f32(e, conversions, s_bits))
        } else {
            let meta1 = e.read_lds(Ty::U32, A_META_LDS, cu(1));
            let s_bits = if half == 0 {
                bin(e, Ty::U32, BinOp::BitAnd, copy(meta1), c32(0xffff))
            } else {
                bin(e, Ty::U32, BinOp::Shr, copy(meta1), c32(16))
            };
            Some(emit_f16_bits_to_f32(e, conversions, s_bits))
        };
        let wf = emit_decode_subblock_factors(e, info, W_LDS, col_base_word, local_k0, conversions);
        let mut acc_i32 = e.let_(Ty::I32, Rvalue::Use(Operand::Const(Constant::I32(0))));
        let word_base = half * words_per_slice;
        for w in 0..words_per_slice {
            let local_k = if w == 0 {
                local_k0
            } else {
                bin(e, Ty::Usize, BinOp::Add, copy(local_k0), cu(w * 4))
            };
            let a_word = e.read_lds(Ty::U32, A_CODES_LDS, cu(word_base + w));
            let b_word = emit_unpack_s8x4_from_lds(e, info, W_LDS, col_base_word, local_k);
            acc_i32 = e.let_(
                Ty::I32,
                Rvalue::Dot4I8Signed {
                    a: copy(a_word),
                    b: copy(b_word),
                    acc: copy(acc_i32),
                },
            );
        }
        let prod_scale = bin(e, Ty::F32, BinOp::Mul, copy(wf.scale_w), copy(d_x));
        let acc_as_f32 = e.let_(
            Ty::F32,
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(acc_i32),
            },
        );
        let mut updated = e.let_(
            Ty::F32,
            Rvalue::MulAdd(copy(prod_scale), copy(acc_as_f32), copy(acc_f32)),
        );
        if let (Some(mw), Some(sx)) = (wf.signed_min_w, sum_x) {
            updated = e.let_(Ty::F32, Rvalue::MulAdd(copy(mw), copy(sx), copy(updated)));
        }
        e.assign(Place::local(acc_f32), Rvalue::Use(copy(updated)));
    }
}

fn separate_body(
    name: &str,
    info: &Q8_1BlockInfo,
    ns: &[usize],
    epilogues: &[Option<Epilogue>],
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let siblings = ns.len();
    let n_sub = info.q8_subs_per_wblock();

    let mut leaf_lanes: Vec<Vec<Option<WeightLane>>> = Vec::with_capacity(siblings);
    let mut params = vec![ld(Ty::Unit, false), ld(slice_dtype(Ty::I32, false), false)];
    let mut weight_locals = Vec::with_capacity(siblings);
    for _ in 0..siblings {
        weight_locals.push(local(params.len() as u32));
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    let mut ep_leaf_locals: Vec<Vec<Local>> = Vec::with_capacity(siblings);
    for ep in epilogues {
        match ep {
            None => {
                leaf_lanes.push(Vec::new());
                ep_leaf_locals.push(Vec::new());
            }
            Some(ep) => {
                let lanes = ep.lanes("sibling_q8_1")?;
                let mut locals = Vec::with_capacity(lanes.len());
                for &lane in &lanes {
                    locals.push(local(params.len() as u32));
                    params.push(ep.leaf_param(lane));
                }
                leaf_lanes.push(lanes);
                ep_leaf_locals.push(locals);
            }
        }
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    // Match `SiblingGemvMode::Separate`: `side_out_1..side_out_{S-1}` precede the primary `out_0`.
    let side_outs_start = params.len() as u32;
    for _ in 1..siblings {
        params.push(ld(slice_f32(true), true));
    }
    let out_0 = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let mut out_locals = Vec::with_capacity(siblings);
    out_locals.push(out_0);
    for s in 1..siblings {
        out_locals.push(local(side_outs_start + (s - 1) as u32));
    }
    let n_inputs = (params.len() - 1) as u32;
    let activation = local(1);

    let mut al = Alloc::new(params);
    let gx = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let wb = al.add(Ty::Usize, true);
    let sub = al.add(Ty::Usize, true);
    let acc_f32 = al.add(Ty::F32, true);

    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gx),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 2 },
        },
    };

    let mut e = Emit::new(&mut al);
    let k = emit_read_meta(&mut e, metadata, META_K);
    let blocks_per_row = bin(
        &mut e,
        Ty::Usize,
        BinOp::Div,
        copy(k),
        cu(info.layout.values),
    );
    let b_blocks = bin(&mut e, Ty::Usize, BinOp::Div, copy(k), cu(32));
    let col_base_word = bin(
        &mut e,
        Ty::Usize,
        BinOp::Mul,
        copy(lane),
        cu(info.w_stride_words),
    );
    let zero_us = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
    let setup_stmts = e.take();

    // Dispatch workgroup `gx` uniformly to sibling `s` where `wg_start_s <= gx < wg_end_s`.
    // Each sibling gets its own uniform loop (zero divergence across siblings within one WG!).
    // Block layout:
    // 0, 1: gx, lane
    // 2: setup -> dispatch_0
    // For each sibling s:
    //   dispatch_s (gx < wg_end_s ? sib_init_s : dispatch_{s+1} / ret_bb)
    //   sib_init_s (wb = 0, acc = 0 -> wb_head_s)
    //   wb_head_s (wb < blocks_per_row ? stage_w_s : store_check_s)
    //   stage_w_s (stage W_s[wb], sub = 0 -> sub_head_s)
    //   sub_head_s (sub < n_sub ? stage_a_s : wb_next_s)
    //   stage_a_s (stage A[wb, sub], barrier -> compute_s)
    //   compute_s (dot4 + rescale, sub += 1, barrier -> sub_head_s)
    //   wb_next_s (wb += 1 -> wb_head_s)
    //   store_check_s (col < n_s ? store_s : ret_bb)
    //   store_s (epilogue + out_s[col] = val -> ret_bb)
    // ret_bb: Return
    const BLOCKS_PER_SIB: u32 = 10;
    let first_sib_bb: u32 = 3;
    let ret_bb = first_sib_bb + siblings as u32 * BLOCKS_PER_SIB;

    let bb2 = BasicBlock {
        statements: setup_stmts,
        terminator: Terminator::Goto {
            target: BlockId {
                index: first_sib_bb,
            },
        },
    };
    let mut blocks = vec![bb0, bb1, bb2];

    for s in 0..siblings {
        let base_bb = first_sib_bb + s as u32 * BLOCKS_PER_SIB;
        let next_dispatch = if s + 1 < siblings {
            base_bb + BLOCKS_PER_SIB
        } else {
            ret_bb
        };
        let sib_init_bb = base_bb + 1;
        let wb_head_bb = base_bb + 2;
        let stage_w_bb = base_bb + 3;
        let sub_head_bb = base_bb + 4;
        let stage_a_bb = base_bb + 5;
        let compute_bb = base_bb + 6;
        let wb_next_bb = base_bb + 7;
        let store_check_bb = base_bb + 8;
        let store_bb = base_bb + 9;

        // dispatch_s
        let mut e = Emit::new(&mut al);
        let wg_end = emit_read_meta(&mut e, metadata, 1 + siblings + s);
        let in_sib = bin(&mut e, Ty::Bool, BinOp::Lt, copy(gx), copy(wg_end));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(in_sib, next_dispatch, sib_init_bb),
        });

        // sib_init_s
        let mut e = Emit::new(&mut al);
        let n_s = emit_read_meta(&mut e, metadata, 1 + s);
        let wg_start = if s == 0 {
            zero_us
        } else {
            emit_read_meta(&mut e, metadata, 1 + siblings + s - 1)
        };
        let local_wg = bin(&mut e, Ty::Usize, BinOp::Sub, copy(gx), copy(wg_start));
        let col_base = bin(
            &mut e,
            Ty::Usize,
            BinOp::Mul,
            copy(local_wg),
            cu(SIBLING_Q8_1_COLS),
        );
        let max_w_row = bin(&mut e, Ty::Usize, BinOp::Sub, copy(n_s), cu(1));
        let words_s = weight_locals[s];
        let words_len = e.let_(Ty::Usize, Rvalue::Len(Place::local(words_s)));
        let last_word = bin(&mut e, Ty::Usize, BinOp::Sub, copy(words_len), cu(1));
        e.assign(Place::local(wb), Rvalue::Use(cu(0)));
        e.assign(
            Place::local(acc_f32),
            Rvalue::Use(Operand::Const(Constant::F32(0.0))),
        );
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: wb_head_bb },
            },
        });

        // wb_head_s
        let mut e = Emit::new(&mut al);
        let wb_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(wb), copy(blocks_per_row));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(wb_ok, store_check_bb, stage_w_bb),
        });

        // stage_w_s
        let mut e = Emit::new(&mut al);
        emit_stage_raw_weight_blocks(
            &mut e,
            &RawWeightStage {
                info,
                w_lds_array: W_LDS,
                words_buf: words_s,
                last_word_idx: last_word,
                slab_bytes: None,
                col_base,
                block_weight_row0: zero_us,
                max_weight_row: max_w_row,
                blocks_per_row,
                wb,
                lane,
                edge_n: SIBLING_Q8_1_COLS,
                workgroup_lanes: SIBLING_Q8_1_COLS,
            },
        );
        e.assign(Place::local(sub), Rvalue::Use(cu(0)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: sub_head_bb },
            },
        });

        // sub_head_s
        let mut e = Emit::new(&mut al);
        let sub_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(sub), cu(n_sub));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(sub_ok, wb_next_bb, stage_a_bb),
        });

        // stage_a_s
        let mut e = Emit::new(&mut al);
        stage_single_row_a(&mut e, activation, b_blocks, wb, sub, n_sub, lane);
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Barrier {
                target: BlockId { index: compute_bb },
            },
        });

        // compute_s
        let mut e = Emit::new(&mut al);
        compute_single_col_subblock(&mut e, info, acc_f32, col_base_word, sub, conversions);
        let next_sub = bin(&mut e, Ty::Usize, BinOp::Add, copy(sub), cu(1));
        e.assign(Place::local(sub), Rvalue::Use(copy(next_sub)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Barrier {
                target: BlockId { index: sub_head_bb },
            },
        });

        // wb_next_s
        let mut e = Emit::new(&mut al);
        let next_wb = bin(&mut e, Ty::Usize, BinOp::Add, copy(wb), cu(1));
        e.assign(Place::local(wb), Rvalue::Use(copy(next_wb)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: wb_head_bb },
            },
        });

        // store_check_s
        let mut e = Emit::new(&mut al);
        let col = bin(&mut e, Ty::Usize, BinOp::Add, copy(col_base), copy(lane));
        let col_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(col), copy(n_s));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(col_ok, ret_bb, store_bb),
        });

        // store_s
        let mut e = Emit::new(&mut al);
        let val = match &epilogues[s] {
            None => acc_f32,
            Some(ep) => emit_epilogue(
                &mut e,
                ep,
                conversions,
                col,
                &ep_leaf_locals[s],
                &leaf_lanes[s],
                acc_f32,
            ),
        };
        e.assign(elem(out_locals[s], col), Rvalue::Use(copy(val)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: ret_bb },
            },
        });
    }

    blocks.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    debug_assert_eq!(blocks.len() as u32 - 1, ret_bb);

    let mut body = Body::new(name, n_inputs, al.locals, blocks);
    body.workgroup_size = [SIBLING_Q8_1_COLS as u32, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (SIBLING_Q8_1_COLS * info.w_stride_words) as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 8,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 2,
        },
    ];
    Ok(body)
}

fn combined_body(
    name: &str,
    info: &Q8_1BlockInfo,
    siblings: usize,
    epilogue: &Epilogue,
    conversions: RoundingConversions,
) -> Result<Body, KernelGenError> {
    let n_sub = info.q8_subs_per_wblock();
    let lanes = epilogue.lanes("sibling_q8_1_combined")?;
    let mut params = vec![ld(Ty::Unit, false), ld(slice_dtype(Ty::I32, false), false)];
    let mut weight_locals = Vec::with_capacity(siblings);
    for _ in 0..siblings {
        weight_locals.push(local(params.len() as u32));
        params.push(ld(slice_dtype(Ty::U32, false), false));
    }
    let mut leaf_locals = Vec::with_capacity(lanes.len());
    for &lane in &lanes {
        leaf_locals.push(local(params.len() as u32));
        params.push(epilogue.leaf_param(lane));
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let out = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let n_inputs = (params.len() - 1) as u32;
    let activation = local(1);

    let mut al = Alloc::new(params);
    let gx = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);
    let wb = al.add(Ty::Usize, true);
    let sub = al.add(Ty::Usize, true);
    let accs: Vec<Local> = (0..siblings).map(|_| al.add(Ty::F32, true)).collect();

    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(gx),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(lane),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 2 },
        },
    };

    let mut e = Emit::new(&mut al);
    let k = emit_read_meta(&mut e, metadata, META_K);
    let n = emit_read_meta(&mut e, metadata, 1);
    let blocks_per_row = bin(
        &mut e,
        Ty::Usize,
        BinOp::Div,
        copy(k),
        cu(info.layout.values),
    );
    let b_blocks = bin(&mut e, Ty::Usize, BinOp::Div, copy(k), cu(32));
    let col_base = bin(
        &mut e,
        Ty::Usize,
        BinOp::Mul,
        copy(gx),
        cu(SIBLING_Q8_1_COLS),
    );
    let max_w_row = bin(&mut e, Ty::Usize, BinOp::Sub, copy(n), cu(1));
    let col_base_word = bin(
        &mut e,
        Ty::Usize,
        BinOp::Mul,
        copy(lane),
        cu(info.w_stride_words),
    );
    let zero_us = e.let_(Ty::Usize, Rvalue::Use(cu(0)));
    let last_words: Vec<Local> = weight_locals
        .iter()
        .map(|&w| {
            let len = e.let_(Ty::Usize, Rvalue::Len(Place::local(w)));
            bin(&mut e, Ty::Usize, BinOp::Sub, copy(len), cu(1))
        })
        .collect();
    e.assign(Place::local(wb), Rvalue::Use(cu(0)));
    for &acc in &accs {
        e.assign(
            Place::local(acc),
            Rvalue::Use(Operand::Const(Constant::F32(0.0))),
        );
    }
    let bb2 = BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: 3 },
        },
    };

    // For each wb, iterate siblings s = 0..siblings (sharing W_LDS one sibling at a time,
    // looping sub = 0..n_sub for each sibling):
    // 3: wb_head (wb < blocks_per_row ? sib_0_stage_w : store_check)
    // For each s in 0..siblings (4 blocks per sibling):
    //   stage_w_s (stage W_s[wb], sub = 0 -> sub_head_s)
    //   sub_head_s (sub < n_sub ? stage_a_s : next_sib_or_wb_next)
    //   stage_a_s (stage A[wb, sub], barrier -> compute_s)
    //   compute_s (dot4 + rescale into accs[s], sub += 1, barrier -> sub_head_s)
    // wb_next: wb += 1 -> wb_head
    // store_check: col < n ? store : ret
    // store: combined epilogue -> out[col] -> ret
    // ret: Return
    const WB_HEAD: u32 = 3;
    let sibs_start: u32 = 4;
    let wb_next_bb = sibs_start + siblings as u32 * 4;
    let store_check_bb = wb_next_bb + 1;
    let store_bb = store_check_bb + 1;
    let ret_bb = store_bb + 1;

    let mut e = Emit::new(&mut al);
    let wb_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(wb), copy(blocks_per_row));
    let bb3 = BasicBlock {
        statements: e.take(),
        terminator: guard(wb_ok, store_check_bb, sibs_start),
    };

    let mut blocks = vec![bb0, bb1, bb2, bb3];
    for s in 0..siblings {
        let s_base = sibs_start + s as u32 * 4;
        let sub_head_bb = s_base + 1;
        let stage_a_bb = s_base + 2;
        let compute_bb = s_base + 3;
        let after_s_bb = if s + 1 < siblings {
            s_base + 4
        } else {
            wb_next_bb
        };

        // stage_w_s
        let mut e = Emit::new(&mut al);
        emit_stage_raw_weight_blocks(
            &mut e,
            &RawWeightStage {
                info,
                w_lds_array: W_LDS,
                words_buf: weight_locals[s],
                last_word_idx: last_words[s],
                slab_bytes: None,
                col_base,
                block_weight_row0: zero_us,
                max_weight_row: max_w_row,
                blocks_per_row,
                wb,
                lane,
                edge_n: SIBLING_Q8_1_COLS,
                workgroup_lanes: SIBLING_Q8_1_COLS,
            },
        );
        e.assign(Place::local(sub), Rvalue::Use(cu(0)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: sub_head_bb },
            },
        });

        // sub_head_s
        let mut e = Emit::new(&mut al);
        let sub_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(sub), cu(n_sub));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: guard(sub_ok, after_s_bb, stage_a_bb),
        });

        // stage_a_s
        let mut e = Emit::new(&mut al);
        stage_single_row_a(&mut e, activation, b_blocks, wb, sub, n_sub, lane);
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Barrier {
                target: BlockId { index: compute_bb },
            },
        });

        // compute_s
        let mut e = Emit::new(&mut al);
        compute_single_col_subblock(&mut e, info, accs[s], col_base_word, sub, conversions);
        let next_sub = bin(&mut e, Ty::Usize, BinOp::Add, copy(sub), cu(1));
        e.assign(Place::local(sub), Rvalue::Use(copy(next_sub)));
        blocks.push(BasicBlock {
            statements: e.take(),
            terminator: Terminator::Barrier {
                target: BlockId { index: sub_head_bb },
            },
        });
    }

    // wb_next_bb
    let mut e = Emit::new(&mut al);
    let next_wb = bin(&mut e, Ty::Usize, BinOp::Add, copy(wb), cu(1));
    e.assign(Place::local(wb), Rvalue::Use(copy(next_wb)));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: WB_HEAD },
        },
    });

    // store_check_bb
    let mut e = Emit::new(&mut al);
    let col = bin(&mut e, Ty::Usize, BinOp::Add, copy(col_base), copy(lane));
    let col_ok = bin(&mut e, Ty::Bool, BinOp::Lt, copy(col), copy(n));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: guard(col_ok, ret_bb, store_bb),
    });

    // store_bb
    let mut e = Emit::new(&mut al);
    let val = emit_combined_epilogue(
        &mut e,
        epilogue,
        conversions,
        col,
        &leaf_locals,
        &lanes,
        &accs,
    );
    e.assign(elem(out, col), Rvalue::Use(copy(val)));
    blocks.push(BasicBlock {
        statements: e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: ret_bb },
        },
    });

    // ret_bb
    blocks.push(BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    });
    debug_assert_eq!(blocks.len() as u32 - 1, ret_bb);

    let mut body = Body::new(name, n_inputs, al.locals, blocks);
    body.workgroup_size = [SIBLING_Q8_1_COLS as u32, 1, 1];
    body.workgroup_locals = vec![
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: (SIBLING_Q8_1_COLS * info.w_stride_words) as u32,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 8,
        },
        WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 2,
        },
    ];
    Ok(body)
}
