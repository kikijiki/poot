//! Single-core serialized AIE tile programs for greedy `SampleToken` (`SampleRule::Greedy`) over
//! `[rows, vocab] F32 -> [rows, 2] I32` (POOT-1726).
//!
//! Both the uncut whole-tensor body ([`greedy_pick_whole_body`]) and the vocabulary-chunked body
//! ([`greedy_pick_chunk_body`]) implement the exact CPU oracle contract:
//! - Scan each row's logits in strictly ascending index order `0..vocab`.
//! - Classify finiteness and order finite `f32` values using IEEE-754 integer bit keys (zero float runtime
//!   calls, zero subnormal flushing, exact `-0.0 == +0.0` equality):
//!   `bits = bitcast<i32>(v)`, `mag = bits & 0x7FFF_FFFF`, `is_finite = mag < 0x7F80_0000`,
//!   `key = if bits < 0 { 0 - mag } else { mag }`.
//!   Every finite `f32` maps monotonically into `[-0x7F7F_FFFF, +0x7F7F_FFFF]`, strictly above `i32::MIN`.
//! - Keep the first (lowest-index) maximum via strict `key > best_key` starting from `best_key = i32::MIN`.
//! - Record the first (lowest-index) non-finite logit (`NaN`, `+inf`, `-inf`) in `bad_idx` (`-1` when all
//!   logits in the row are finite).
//! - Emit `[0, bad_idx]` when `bad_idx >= 0` or `best_idx < 0`, else `[best_idx, -1]`.

use poot_kernel_ir::{BinOp, Body, Constant, Local, Operand, Place, Rvalue, Ty};

use crate::data_movement::Cfg;
use crate::emit::{copy, cu};
use crate::helpers::{elem, ld, local, slice_dtype};

/// Number of `I32` words held in tile-local scratch across vocabulary-chunk steps:
/// `[cur_row, cur_base, best_key, best_idx, bad_idx]`.
pub const GREEDY_PICK_SCRATCH_WORDS: usize = 5;

/// Signed `i32` bitmask extracting IEEE-754 F32 exponent + mantissa (`0x7FFF_FFFF`).
const F32_MAG_MASK: i32 = 0x7FFF_FFFF;

/// Signed `i32` magnitude threshold for IEEE-754 F32 infinity/NaN (`0x7F80_0000`):
/// every finite F32 has `mag < F32_INF_MAG`, while `+-inf` and every `NaN` have `mag >= F32_INF_MAG`.
const F32_INF_MAG: i32 = 0x7F80_0000;

fn ci32(v: i32) -> Operand {
    Operand::Const(Constant::I32(v))
}

/// Emit one element update of the running greedy state `(best_key, best_idx, bad_idx)` for logit `v` at
/// column `global_idx`.
fn update_candidate(
    cfg: &mut Cfg,
    v: Local,
    global_idx: Local,
    best_key: Local,
    best_idx: Local,
    bad_idx: Local,
) {
    let bits = cfg.let_(
        Ty::I32,
        Rvalue::Bitcast {
            to: Ty::I32,
            operand: copy(v),
        },
    );
    let mag = cfg.bin(Ty::I32, BinOp::BitAnd, copy(bits), ci32(F32_MAG_MASK));
    let is_finite = cfg.bin(Ty::Bool, BinOp::Lt, copy(mag), ci32(F32_INF_MAG));
    cfg.if_else(
        is_finite,
        |cfg| {
            let is_neg = cfg.bin(Ty::Bool, BinOp::Lt, copy(bits), ci32(0));
            let neg_mag = cfg.bin(Ty::I32, BinOp::Sub, ci32(0), copy(mag));
            let key = cfg.let_(
                Ty::I32,
                Rvalue::Select {
                    condition: copy(is_neg),
                    if_true: copy(neg_mag),
                    if_false: copy(mag),
                },
            );
            let better = cfg.bin(Ty::Bool, BinOp::Gt, copy(key), copy(best_key));
            cfg.if_then(better, |cfg| {
                cfg.assign(Place::local(best_key), Rvalue::Use(copy(key)));
                cfg.assign(Place::local(best_idx), Rvalue::Use(copy(global_idx)));
            });
        },
        |cfg| {
            let first_bad = cfg.bin(Ty::Bool, BinOp::Lt, copy(bad_idx), ci32(0));
            cfg.if_then(first_bad, |cfg| {
                cfg.assign(Place::local(bad_idx), Rvalue::Use(copy(global_idx)));
            });
        },
    );
}

/// Emit the `[token, bad_idx]` pair write at `out[row * 2 .. row * 2 + 2]`.
fn write_row_pair(cfg: &mut Cfg, out: Local, row: Local, best_idx: Local, bad_idx: Local) {
    let has_bad = cfg.bin(Ty::Bool, BinOp::Ge, copy(bad_idx), ci32(0));
    let no_good = cfg.bin(Ty::Bool, BinOp::Lt, copy(best_idx), ci32(0));
    let force_zero = cfg.either(has_bad, no_good);
    let token = cfg.let_(
        Ty::I32,
        Rvalue::Select {
            condition: copy(force_zero),
            if_true: ci32(0),
            if_false: copy(best_idx),
        },
    );
    let out_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(row), cu(2));
    let out_flag = cfg.bin(Ty::Usize, BinOp::Add, copy(out_base), cu(1));
    cfg.assign(elem(out, out_base), Rvalue::Use(copy(token)));
    cfg.assign(elem(out, out_flag), Rvalue::Use(copy(bad_idx)));
}

/// Whole-row greedy pick on one AIE core: parameters `(logits: &[f32], out: &mut [i32])`.
///
/// Reduces each of `rows` rows of length `vocab` to `[token, non_finite_index]` in `out`. Returns `None`
/// if `vocab` does not fit in `i32`.
pub(crate) fn greedy_pick_whole_body(name: &str, rows: usize, vocab: usize) -> Option<Body> {
    let _ = i32::try_from(vocab).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::F32, false), false),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (logits, out) = (local(1), local(2));
    let mut cfg = Cfg::new(params);

    let r = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(r), cu(rows)),
        |cfg| {
            let row_base = cfg.bin(Ty::Usize, BinOp::Mul, copy(r), cu(vocab));
            let best_key = cfg.var(Ty::I32, Rvalue::Use(ci32(i32::MIN)));
            let best_idx = cfg.var(Ty::I32, Rvalue::Use(ci32(-1)));
            let bad_idx = cfg.var(Ty::I32, Rvalue::Use(ci32(-1)));

            let j = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
            cfg.while_(
                |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(j), cu(vocab)),
                |cfg| {
                    let pos = cfg.bin(Ty::Usize, BinOp::Add, copy(row_base), copy(j));
                    let v = cfg.let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(logits, pos))));
                    let j_i32 = cfg.let_(
                        Ty::I32,
                        Rvalue::Cast {
                            to: Ty::I32,
                            operand: copy(j),
                        },
                    );
                    update_candidate(cfg, v, j_i32, best_key, best_idx, bad_idx);
                    let next_j = cfg.bin(Ty::Usize, BinOp::Add, copy(j), cu(1));
                    cfg.assign(Place::local(j), Rvalue::Use(copy(next_j)));
                },
            );

            write_row_pair(cfg, out, r, best_idx, bad_idx);
            let next_r = cfg.bin(Ty::Usize, BinOp::Add, copy(r), cu(1));
            cfg.assign(Place::local(r), Rvalue::Use(copy(next_r)));
        },
    );

    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

/// One vocabulary-chunk step of a streamed greedy pick on one AIE core:
/// parameters `(logits_chunk: &[f32], out: &mut [i32], state: &mut [i32])`.
///
/// The tile holds `out` (`[rows_per_tile, 2]` I32) and `state` (`[5]` I32:
/// `[cur_row, cur_base, best_key, best_idx, bad_idx]`) across all steps, streaming contiguous `chunk_v`
/// chunks of `logits`. Step 0 (`carried = false`) initializes the running state from scratch so repeated
/// replays of one compiled artifact start cleanly; every carried step resumes from `state`. On the final
/// chunk of each row (`cur_base + chunk_v == vocab`), the core writes `[token, non_finite_index]` into
/// `out[cur_row * 2..]` and resets `state` for `cur_row + 1`.
pub(crate) fn greedy_pick_chunk_body(
    name: &str,
    vocab: usize,
    chunk_v: usize,
    carried: bool,
) -> Option<Body> {
    if chunk_v == 0 || !vocab.is_multiple_of(chunk_v) {
        return None;
    }
    let vocab_i32 = i32::try_from(vocab).ok()?;
    let chunk_i32 = i32::try_from(chunk_v).ok()?;
    let params = vec![
        ld(Ty::Unit, false),
        ld(slice_dtype(Ty::F32, false), false),
        ld(slice_dtype(Ty::I32, true), true),
        ld(slice_dtype(Ty::I32, true), true),
    ];
    let (logits, out, state) = (local(1), local(2), local(3));
    let mut cfg = Cfg::new(params);

    let s0 = cfg.usize_const(0);
    let s1 = cfg.usize_const(1);
    let s2 = cfg.usize_const(2);
    let s3 = cfg.usize_const(3);
    let s4 = cfg.usize_const(4);

    let (cur_row, cur_base, best_key, best_idx, bad_idx) = if carried {
        (
            cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(state, s0)))),
            cfg.let_(Ty::I32, Rvalue::Use(Operand::Copy(elem(state, s1)))),
            cfg.var(Ty::I32, Rvalue::Use(Operand::Copy(elem(state, s2)))),
            cfg.var(Ty::I32, Rvalue::Use(Operand::Copy(elem(state, s3)))),
            cfg.var(Ty::I32, Rvalue::Use(Operand::Copy(elem(state, s4)))),
        )
    } else {
        (
            cfg.let_(Ty::I32, Rvalue::Use(ci32(0))),
            cfg.let_(Ty::I32, Rvalue::Use(ci32(0))),
            cfg.var(Ty::I32, Rvalue::Use(ci32(i32::MIN))),
            cfg.var(Ty::I32, Rvalue::Use(ci32(-1))),
            cfg.var(Ty::I32, Rvalue::Use(ci32(-1))),
        )
    };

    let j = cfg.var(Ty::Usize, Rvalue::Use(cu(0)));
    cfg.while_(
        |cfg| cfg.bin(Ty::Bool, BinOp::Lt, copy(j), cu(chunk_v)),
        |cfg| {
            let v = cfg.let_(Ty::F32, Rvalue::Use(Operand::Copy(elem(logits, j))));
            let j_i32 = cfg.let_(
                Ty::I32,
                Rvalue::Cast {
                    to: Ty::I32,
                    operand: copy(j),
                },
            );
            let global_idx = cfg.bin(Ty::I32, BinOp::Add, copy(cur_base), copy(j_i32));
            update_candidate(cfg, v, global_idx, best_key, best_idx, bad_idx);
            let next_j = cfg.bin(Ty::Usize, BinOp::Add, copy(j), cu(1));
            cfg.assign(Place::local(j), Rvalue::Use(copy(next_j)));
        },
    );

    let next_base = cfg.bin(Ty::I32, BinOp::Add, copy(cur_base), ci32(chunk_i32));
    let row_done = cfg.bin(Ty::Bool, BinOp::Eq, copy(next_base), ci32(vocab_i32));
    cfg.if_else(
        row_done,
        |cfg| {
            let row_u = cfg.let_(
                Ty::Usize,
                Rvalue::Cast {
                    to: Ty::Usize,
                    operand: copy(cur_row),
                },
            );
            write_row_pair(cfg, out, row_u, best_idx, bad_idx);
            let next_row = cfg.bin(Ty::I32, BinOp::Add, copy(cur_row), ci32(1));
            cfg.assign(elem(state, s0), Rvalue::Use(copy(next_row)));
            cfg.assign(elem(state, s1), Rvalue::Use(ci32(0)));
            cfg.assign(elem(state, s2), Rvalue::Use(ci32(i32::MIN)));
            cfg.assign(elem(state, s3), Rvalue::Use(ci32(-1)));
            cfg.assign(elem(state, s4), Rvalue::Use(ci32(-1)));
        },
        |cfg| {
            cfg.assign(elem(state, s0), Rvalue::Use(copy(cur_row)));
            cfg.assign(elem(state, s1), Rvalue::Use(copy(next_base)));
            cfg.assign(elem(state, s2), Rvalue::Use(copy(best_key)));
            cfg.assign(elem(state, s3), Rvalue::Use(copy(best_idx)));
            cfg.assign(elem(state, s4), Rvalue::Use(copy(bad_idx)));
        },
    );

    let mut body = cfg.finish(name);
    body.workgroup_size = [1, 1, 1];
    Some(body)
}

#[cfg(test)]
mod tests {
    use poot_codegen::{CodegenTarget, emit_llvm_ir};
    use poot_kernel_ir::interp::{Buffer, run};

    use super::*;

    fn reference_greedy_pair(row: &[f32]) -> [i32; 2] {
        let mut best: Option<(usize, f32)> = None;
        let mut bad: Option<usize> = None;
        for (i, &v) in row.iter().enumerate() {
            if v.is_finite() {
                if best.is_none_or(|(_, b)| v > b) {
                    best = Some((i, v));
                }
            } else if bad.is_none() {
                bad = Some(i);
            }
        }
        match bad {
            Some(i) => [0, i as i32],
            None => [best.map_or(0, |(i, _)| i as i32), -1],
        }
    }

    fn run_whole(rows: &[Vec<f32>]) -> Vec<[i32; 2]> {
        let vocab = rows[0].len();
        let body = greedy_pick_whole_body("poot_aie_entry", rows.len(), vocab).unwrap();
        body.verify().expect("whole body verifies");
        emit_llvm_ir(&body, CodegenTarget::AieCore).expect("whole body emits for AIE");
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let mut bufs = vec![
            Buffer::from_f32s(&flat),
            Buffer::from_i32s(&vec![99; rows.len() * 2]),
        ];
        run(&body, [1, 1, 1], &mut bufs).expect("whole body interprets");
        let out = bufs[1].to_i32s().unwrap();
        out.as_chunks::<2>().0.to_vec()
    }

    fn run_chunked(rows: &[Vec<f32>], chunk_v: usize, dirty_scratch: [i32; 5]) -> Vec<[i32; 2]> {
        let vocab = rows[0].len();
        let first = greedy_pick_chunk_body("poot_aie_entry", vocab, chunk_v, false).unwrap();
        let carried = greedy_pick_chunk_body("poot_aie_entry", vocab, chunk_v, true).unwrap();
        first.verify().expect("first chunk body verifies");
        carried.verify().expect("carried chunk body verifies");
        emit_llvm_ir(&first, CodegenTarget::AieCore).expect("first chunk body emits for AIE");
        emit_llvm_ir(&carried, CodegenTarget::AieCore).expect("carried chunk body emits for AIE");
        let mut out = Buffer::from_i32s(&vec![99i32; rows.len() * 2]);
        let mut scratch = Buffer::from_i32s(&dirty_scratch);
        let mut step = 0usize;
        for row in rows {
            for chunk in row.chunks_exact(chunk_v) {
                let body = if step == 0 { &first } else { &carried };
                let mut bufs = vec![Buffer::from_f32s(chunk), out, scratch];
                run(body, [1, 1, 1], &mut bufs).expect("chunk body interprets");
                out = bufs.remove(1);
                scratch = bufs.remove(1);
                step += 1;
            }
        }
        let out = out.to_i32s().unwrap();
        out.as_chunks::<2>().0.to_vec()
    }

    /// Both the whole-row and chunked AIE greedy bodies match the oracle bit-for-bit across ties,
    /// chunk-boundary ties, signed zeros, subnormals, `f32::MIN`, `f32::MAX`, `NaN`, `+-inf`, all-NaN
    /// rows, and dirty scratch on replay.
    ///
    /// Mutation: change `BinOp::Gt` to `BinOp::Ge` in `update_candidate`; tie rows pick the later index.
    #[test]
    fn greedy_pick_whole_and_chunked_bodies_match_oracle_on_edge_cases() {
        let pos_sub = f32::from_bits(1);
        let neg_sub = f32::from_bits(0x8000_0001);
        let neg_nan = f32::from_bits(0xFFFF_FFFF);
        let rows = vec![
            // Tie across chunk boundary (indices 3 and 4, chunk_v = 4) and later tie at 11.
            vec![
                -1.0, 0.5, 1.0, 2.0, 2.0, 1.5, -3.0, 0.0, -2.0, 1.0, 0.5, 2.0,
            ],
            // Signed zeros: -0.0 at index 2 ties with +0.0 at index 5 -> 2 wins.
            vec![
                -1.0, -0.5, -0.0, -2.0, -3.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            ],
            // Subnormals and f32::MIN: smallest positive subnormal beats -0.0 and negative subnormal.
            vec![
                f32::MIN,
                neg_sub,
                -0.0,
                0.0,
                pos_sub,
                pos_sub,
                f32::MIN,
                -1.0,
                -2.0,
                -3.0,
                -4.0,
                -5.0,
            ],
            // All equal f32::MIN -> index 0 wins.
            vec![f32::MIN; 12],
            // +Inf in chunk 1 (index 5) before NaN in chunk 2 (index 9) -> (0, 5).
            vec![
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                f32::INFINITY,
                6.0,
                7.0,
                8.0,
                f32::NAN,
                9.0,
                10.0,
            ],
            // -Inf in last chunk (index 10) -> (0, 10).
            vec![
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                f32::MAX,
                f32::NEG_INFINITY,
                11.0,
            ],
            // Negative NaN at index 0 -> (0, 0).
            vec![
                neg_nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
            ],
            // All NaN -> (0, 0).
            vec![f32::NAN; 12],
        ];
        let want: Vec<[i32; 2]> = rows.iter().map(|r| reference_greedy_pair(r)).collect();
        assert_eq!(run_whole(&rows), want, "whole body");
        // Dirty scratch simulates leftovers from a previous invocation.
        assert_eq!(
            run_chunked(&rows, 4, [77, 88, 12345, 9, 3]),
            want,
            "chunked body (chunk_v=4)"
        );
        assert_eq!(
            run_chunked(&rows, 3, [-5, 999, i32::MAX, 4, 0]),
            want,
            "chunked body (chunk_v=3)"
        );
    }
}
